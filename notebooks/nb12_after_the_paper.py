# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook 12: The modern building blocks, taken apart
#
# Companion to [Chapter 12: After the paper: how the Transformer evolved](../tutorial/12_after_the_paper.md),
# sections 12.4 to 12.8. Every block comes from `code/07_modern_blocks.py` (`RMSNorm`, `SwiGLU`, `rope`,
# `GroupedQueryAttention`, `online_softmax_attention`, `ModernBlock`). This notebook copies none of them. It
# imports them, feeds them small inputs you can edit, and checks each block's key property with numbers.
#
# **What you can tinker with** (look for `# <- edit me`)
# - §12.4 RMSNorm against LayerNorm on a vector you type in, computed by hand and by the module
# - §12.5 SwiGLU: the SiLU gate as a curve, one gated unit by hand, the parameter count for any width
# - §12.6 RoPE: a 2-D vector rotated by its position (a picture), then the relative-position property as a table
# - §12.7 grouped-query attention: query heads, key/value heads, and the size of the KV cache
# - §12.8 online softmax: the running maximum and running sum printed chunk by chunk, against ordinary softmax
#
# **Run time:** about 5 seconds on a 4-thread laptop CPU. Everything stays on the CPU: the tensors here have
# at most a few thousand numbers.
#
# **How to read this notebook.** Each code cell has a text cell before it that says what the cell does, a
# *Say it aloud* line (the key expression in words you could speak), and a *Predict first* prompt. Write your
# prediction down before you run the cell. After the cell, *What to notice* points at the result.

# %% [markdown]
# ## 0. Set up
#
# The chapter's file is named `07_modern_blocks.py`. Python cannot write `import 07_modern_blocks`, because a
# name may not start with a digit. `load_module` (a helper in `nbhelpers.py`) imports the file by its path
# instead and returns it as the object `mb`. After that, `mb.RMSNorm` is the class defined in that file.
#
# *Say it aloud:* "`mb` is the modern-blocks file, loaded as a module."

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")
import math
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from nbhelpers import load_module

mb = load_module("07_modern_blocks.py")
torch.set_num_threads(4)
torch.manual_seed(0)
torch.set_grad_enabled(False)          # we only compute forward values here; no training, so no gradients
torch.set_printoptions(precision=4, sci_mode=False, linewidth=120)
T_START = time.time()
# %matplotlib inline
print("loaded:", [n for n in ("RMSNorm", "SwiGLU", "rope", "GroupedQueryAttention",
                              "online_softmax_attention", "ModernBlock") if hasattr(mb, n)])

# %% [markdown]
# ## 1. RMSNorm against LayerNorm (§12.4)
#
# Both take one token vector `x` and return a vector of a standard size. They differ in one step.
#
# - **LayerNorm:** subtract the mean of `x`, then divide by the standard deviation.
# - **RMSNorm:** do not subtract anything; divide by the *root mean square*: square every entry, take the
#   mean of the squares, take the square root.
#
# First by hand, on a vector you can edit.
#
# *Say it aloud:* "RMS of x is the square root of the mean of x squared."
#
# *Predict first:* the vector below has a mean that is not zero. Will the two outputs be equal?

# %%
x = torch.tensor([2.0, -1.0, 4.0, 3.0])                  # <- edit me: one token vector

mean = x.mean()
std = (x - mean).pow(2).mean().sqrt()                    # standard deviation (divide by d, as LayerNorm does)
rms = x.pow(2).mean().sqrt()                             # root mean square
by_hand_ln = (x - mean) / std
by_hand_rms = x / rms

print("x                 =", x.tolist())
print(f"mean(x)           = {mean:.4f}")
print(f"std(x)            = {std:.4f}")
print(f"x squared         = {x.pow(2).tolist()}  -> mean {x.pow(2).mean():.4f}  -> square root = RMS = {rms:.4f}")
print("LayerNorm by hand = (x - mean) / std =", by_hand_ln)
print("RMSNorm  by hand  = x / RMS          =", by_hand_rms)

# %% [markdown]
# **What to notice.** The two results differ, because the mean is not zero. LayerNorm's output has mean 0;
# RMSNorm's output keeps the sign pattern and the proportions of `x` exactly, since it only divides by one
# positive number.
#
# Now the modules. `mb.RMSNorm(d)` is the chapter's class; `nn.LayerNorm(d)` is PyTorch's.
#
# *Predict first:* what is the RMS of RMSNorm's *output*?

# %%
d = x.numel()
rmsnorm, layernorm = mb.RMSNorm(d), nn.LayerNorm(d)
y_rms, y_ln = rmsnorm(x), layernorm(x)
print("mb.RMSNorm(x)   =", y_rms, "| equals by hand:", torch.allclose(y_rms, by_hand_rms, atol=1e-5))
print("nn.LayerNorm(x) =", y_ln, "| equals by hand:", torch.allclose(y_ln, by_hand_ln, atol=1e-4))
print(f"RMS of the RMSNorm output  = {y_rms.pow(2).mean().sqrt():.4f}")
print(f"mean of the RMSNorm output = {y_rms.mean():+.4f}   mean of the LayerNorm output = {y_ln.mean():+.4f}")
print("learned numbers: RMSNorm", sum(p.numel() for p in rmsnorm.parameters()),
      "(a gain per dimension) | LayerNorm", sum(p.numel() for p in layernorm.parameters()),
      "(a gain and a bias per dimension)")

# %% [markdown]
# **What to notice.** The RMS of the output is 1: that is what "normalise" means here. RMSNorm stores half
# as many learned numbers as LayerNorm, because it has no bias.
#
# ### Two experiments: scale the vector, shift the vector
#
# *Say it aloud:* "Scaling multiplies every entry by the same number; shifting adds the same number to every entry."
#
# *Predict first:* which of the two normalisations ignores a scale? Which ignores a shift?

# %%
SCALE, SHIFT = 10.0, 5.0                                  # <- edit me
for name, x2 in [(f"x * {SCALE}", x * SCALE), (f"x + {SHIFT}", x + SHIFT)]:
    print(f"{name:8s} RMSNorm changes by {float((rmsnorm(x2) - y_rms).abs().max()):.4f}"
          f" | LayerNorm changes by {float((layernorm(x2) - y_ln).abs().max()):.4f}")

# %% [markdown]
# **What to notice.** Both ignore a scale. Only LayerNorm ignores a shift, because only LayerNorm subtracts
# the mean. RMSNorm gives that up and saves a subtraction; the chapter reports that it works as well in practice.

# %% [markdown]
# ## 2. SwiGLU (§12.5)
#
# The 2017 feed-forward network uses ReLU: `max(0, z)`. SwiGLU uses **SiLU** as a *gate*.
# `SiLU(z) = z * sigmoid(z)`, where `sigmoid(z) = 1 / (1 + e^-z)` is a number between 0 and 1.
#
# *Say it aloud:* "SiLU of z is z times sigmoid of z."
#
# *Predict first:* ReLU of a negative number is exactly 0. Is SiLU of a negative number exactly 0?

# %%
z = torch.linspace(-6, 6, 241)
z_points = torch.tensor([-4.0, -1.0, 0.0, 1.0, 4.0])     # <- edit me: inputs to print
for zi in z_points:
    sig = 1 / (1 + math.exp(-float(zi)))
    print(f"z = {float(zi):+.1f}: sigmoid = {sig:.4f}, SiLU = z * sigmoid = {float(zi) * sig:+.4f}"
          f"  (F.silu: {float(F.silu(zi)):+.4f}), ReLU = {float(F.relu(zi)):.1f}")
print(f"lowest point of SiLU on this grid: {float(F.silu(z).min()):.4f} at z = {float(z[F.silu(z).argmin()]):.2f}")

fig, ax = plt.subplots(figsize=(5.5, 3))
ax.plot(z, F.relu(z), label="ReLU(z) = max(0, z)")
ax.plot(z, F.silu(z), label="SiLU(z) = z * sigmoid(z)")
ax.axhline(0, color="gray", lw=0.5); ax.axvline(0, color="gray", lw=0.5)
ax.set(xlabel="z", ylim=(-1, 6), title="ReLU has a corner at 0; SiLU is smooth and dips below 0")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** SiLU is close to ReLU far from zero, but it is smooth, and for negative inputs it is
# slightly negative instead of exactly zero.
#
# ### One SwiGLU layer by hand
#
# The formula is `FFN(x) = W2( SiLU(x W1) * (x W3) )`. Two branches read the same `x`:
# `x W3` carries content ("up"), and `SiLU(x W1)` decides how much of it passes ("gate"). The `*` multiplies
# them entry by entry. Then `W2` maps back to width `d` ("down").
#
# *Say it aloud:* "The gate branch times the content branch, entry by entry, then down."
#
# *Predict first:* with `d = 4` and `d_ff = 3`, what are the shapes of the gate, the content, and the output?

# %%
D_SW, DFF_SW = 4, 3                                       # <- edit me
torch.manual_seed(0)
sw = mb.SwiGLU(D_SW, DFF_SW)
xs = torch.randn(D_SW)
gate = F.silu(sw.w1(xs))                                  # (d_ff,)
content = sw.w3(xs)                                       # (d_ff,)
out = sw.w2(gate * content)                               # (d,)
print("x       ", tuple(xs.shape), xs)
print("gate    ", tuple(gate.shape), gate, " = SiLU(x W1)")
print("content ", tuple(content.shape), content, " = x W3")
print("product ", tuple((gate * content).shape), gate * content)
print("output  ", tuple(out.shape), out, " = product W2")
print("equals sw(x):", torch.allclose(out, sw(xs)))

# %% [markdown]
# **What to notice.** Width goes `d -> d_ff -> d`, like the old feed-forward network. The difference is the
# product of two branches in the middle. That takes three matrices instead of two.
#
# ### Why `d_ff = 8d/3`
#
# Three matrices of size `d x d_ff` cost `3 * d * d_ff` weights. The ReLU network with `d_ff = 4d` costs
# `2 * d * 4d = 8 d^2`. Setting `3 * d * d_ff = 8 d^2` gives `d_ff = 8d/3`.
#
# *Predict first:* for `d = 512`, will the two counts be exactly equal?

# %%
D_BIG = 512                                               # <- edit me
dff = int(8 * D_BIG / 3)
swiglu_weights = sum(p.numel() for p in mb.SwiGLU(D_BIG, dff).parameters())
relu_weights = 2 * D_BIG * 4 * D_BIG
print(f"d = {D_BIG}: SwiGLU d_ff = int(8d/3) = {dff}")
print(f"SwiGLU weights  3 * d * d_ff = {swiglu_weights:,}")
print(f"ReLU FFN weights 2 * d * 4d  = {relu_weights:,}")
print(f"difference = {relu_weights - swiglu_weights:,} ({(relu_weights - swiglu_weights) / relu_weights:.4%})")

# %% [markdown]
# **What to notice.** These are the two counts §12.5 quotes from the demo. They are not exactly equal,
# because `8d/3` is not a whole number for `d = 512` and `int()` rounds it down.

# %% [markdown]
# ## 3. RoPE as a rotation you can see (§12.6)
#
# RoPE gives a vector its position by **rotating** it. Take a vector with two entries: it is an arrow in the
# plane. RoPE turns the arrow by an angle `position * theta`. Position 0: not turned. Position 1: turned by
# `theta`. Position 2: by `2 * theta`. And so on.
#
# `mb.rope(x)` expects `x` of shape `(T, d)`: row `p` is the vector at position `p`. We put the *same* arrow in
# every row, so every difference in the output comes from the position alone. With `d = 2` there is one pair
# of entries and its `theta` is 1 radian.
#
# *Say it aloud:* "The vector at position p is turned by p times theta."
#
# *Predict first:* does a rotation change the length of the arrow?

# %%
ARROW = torch.tensor([1.0, 0.5])                          # <- edit me: a 2-D vector
T_ROT = 6                                                 # <- edit me: how many positions to draw
rotated = mb.rope(ARROW.repeat(T_ROT, 1))                 # (T_ROT, 2)
angles = torch.atan2(rotated[:, 1], rotated[:, 0])
print("pos   rotated vector        length   angle (rad)   angle - angle at pos 0")
for p in range(T_ROT):
    turn = float((angles[p] - angles[0]) % (2 * math.pi))
    print(f"{p:3d}   {str([round(v, 3) for v in rotated[p].tolist()]):20s} {float(rotated[p].norm()):6.3f}"
          f"   {float(angles[p]):+8.3f}      {turn:6.3f}")

fig, ax = plt.subplots(figsize=(4, 4))
lim = float(ARROW.norm()) * 1.25
for p in range(T_ROT):
    ax.annotate("", xy=rotated[p].tolist(), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=plt.cm.viridis(p / max(T_ROT - 1, 1)), lw=2))
    ax.text(*(rotated[p] * 1.1).tolist(), f"pos {p}", ha="center", va="center", fontsize=8)
ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", title="the same vector at positions 0, 1, 2, ...")
ax.axhline(0, color="gray", lw=0.5); ax.axvline(0, color="gray", lw=0.5)
plt.show()

# %% [markdown]
# **What to notice.** The length never changes; only the direction does. The last column goes up by the same
# amount (`theta`, here 1 radian) at every step.
#
# ### Many pairs, many speeds
#
# A real vector has `d` entries. RoPE groups them into `d/2` pairs and rotates each pair at its own speed
# `theta_i = base^(-2i/d)`: the first pair fast, the last pair slowly. These are the same frequencies as the
# paper's sinusoidal encoding.
#
# *Predict first:* which pair turns the most between position 0 and position 1?

# %%
D_ROPE, BASE = 8, 10000.0                                 # <- edit me (D_ROPE even)
theta = BASE ** (-torch.arange(0, D_ROPE, 2, dtype=torch.float32) / D_ROPE)
print("theta_i (radians per position) for the", D_ROPE // 2, "pairs:", [f"{t:.4f}" for t in theta.tolist()])
ones = torch.ones(3, D_ROPE)
r = mb.rope(ones, base=BASE)
for i in range(D_ROPE // 2):
    a0 = math.atan2(float(r[0, 2 * i + 1]), float(r[0, 2 * i]))
    a1 = math.atan2(float(r[1, 2 * i + 1]), float(r[1, 2 * i]))
    print(f"pair {i} (entries {2 * i}, {2 * i + 1}): turned by {a1 - a0:.4f} rad from position 0 to 1")

# %% [markdown]
# **What to notice.** The measured turn of each pair equals its `theta_i`. Pair 0 turns fastest.
#
# ### The property that matters: the score depends only on the distance
#
# Attention compares a query at position `m` with a key at position `n` by a dot product. If both are rotated
# by their positions, the dot product depends only on `n - m`, not on `m` and `n` separately.
#
# We test it. One query vector `q` and one key vector `k` are placed at *every* position, rotated, and all
# scores `score[m, n] = rope(q)[m] . rope(k)[n]` are computed.
#
# *Say it aloud:* "Rotate q by m, rotate k by n, take the dot product: the result depends only on n minus m."
#
# *Predict first:* in the table `score[m, n]`, along which lines are the numbers equal: rows, columns, or diagonals?

# %%
D_Q, T_POS = 64, 20                                       # <- edit me
torch.manual_seed(1)
q, k = torch.randn(D_Q), torch.randn(D_Q)
rq, rk = mb.rope(q.repeat(T_POS, 1)), mb.rope(k.repeat(T_POS, 1))
score = rq @ rk.T                                         # (T_POS, T_POS): row m = query position, column n = key position

print(f"score(3, 7)   = {float(score[3, 7]):.5f}   (offset 4)")
print(f"score(10, 14) = {float(score[10, 14]):.5f}   (offset 4, other absolute positions)")
print(f"score(3, 8)   = {float(score[3, 8]):.5f}   (offset 5: a different number)")
worst = max(float((torch.diagonal(score, off) - torch.diagonal(score, off)[0]).abs().max())
            for off in range(-T_POS + 1, T_POS))
print(f"largest spread along any diagonal of the table: {worst:.1e}")
print(f"score without RoPE (q . k) = {float(q @ k):.5f} = score at offset 0: {float(score[0, 0]):.5f}")

fig, ax = plt.subplots(figsize=(4.6, 3.8))
im = ax.imshow(score.numpy(), cmap="RdBu")
ax.set(xlabel="key position n", ylabel="query position m", title="score[m, n] is constant along diagonals")
plt.colorbar(im, ax=ax, fraction=0.045)
plt.show()

# %% [markdown]
# **What to notice.** The picture is made of diagonal stripes. Along a diagonal, `n - m` is constant, and so
# is the score (up to float rounding, printed above). At offset 0 the two rotations cancel, and the score is
# the plain `q . k`.
#
# ### The chapter's exact number
#
# §12.6 quotes the demo's line `score(pos 3, pos 7) = score(pos 10, pos 14)`. The demo draws its `q` and `k`
# after some other random draws, so to get the same vectors we replay the same draws in the same order: seed
# 0, the RMSNorm demo input, the SwiGLU weights, then `q` and `k`.

# %%
torch.manual_seed(0)
_ = torch.randn(3, 16)                                    # the demo's RMSNorm input
_ = mb.SwiGLU(512, int(8 * 512 / 3))                      # the demo's SwiGLU (its weights use the random stream)
q_demo, k_demo = torch.randn(1, 64), torch.randn(1, 64)
rq_d, rk_d = mb.rope(q_demo.repeat(20, 1)), mb.rope(k_demo.repeat(20, 1))
print(f"RoPE: score(pos3, pos7) = {float(rq_d[3] @ rk_d[7]):.5f}, score(pos10, pos14) = {float(rq_d[10] @ rk_d[14]):.5f}")

# %% [markdown]
# **What to notice.** Compare this line with the number in §12.6. Running
# `OMP_NUM_THREADS=4 .venv/bin/python code/07_modern_blocks.py` in a terminal prints the same line.

# %% [markdown]
# ## 4. Grouped-query attention (§12.7)
#
# In ordinary multi-head attention every head has its own queries, keys and values. In **grouped-query
# attention** (GQA) there are fewer key/value heads than query heads, and several query heads *share* one
# key/value head.
#
# Why: during generation the model stores the keys and values of every past token (the KV cache). Fewer
# key/value heads means a smaller cache.
#
# We follow the tensors through the module's steps and print each shape.
#
# *Say it aloud:* "Eight query heads share two key-value heads: four query heads per group."
#
# *Predict first:* with `d = 64`, 8 query heads and 2 key/value heads, what is the shape of `k` before it is
# repeated? And after?

# %%
D_G, N_HEADS, N_KV = 64, 8, 2                             # <- edit me (N_HEADS divisible by N_KV, D_G by N_HEADS)
B_G, T_G = 2, 10
torch.manual_seed(0)
gqa = mb.GroupedQueryAttention(D_G, N_HEADS, N_KV)
xg = torch.randn(B_G, T_G, D_G)

qh = gqa.wq(xg).view(B_G, T_G, gqa.h, gqa.dk).transpose(1, 2)
kh = gqa.wk(xg).view(B_G, T_G, gqa.kv, gqa.dk).transpose(1, 2)
vh = gqa.wv(xg).view(B_G, T_G, gqa.kv, gqa.dk).transpose(1, 2)
rep = gqa.h // gqa.kv
k_rep = mb.rope(kh).repeat_interleave(rep, dim=1)
print("x                         ", tuple(xg.shape), "= (B, T, d)")
print("queries                   ", tuple(qh.shape), "= (B, query heads, T, d_k)")
print("keys (what is cached)     ", tuple(kh.shape), "= (B, KV heads, T, d_k)")
print("values (what is cached)   ", tuple(vh.shape))
print(f"keys repeated {rep}x per group", tuple(k_rep.shape), "-> now one key head per query head")
print("query heads 0 and 1 use the same keys:", torch.equal(k_rep[:, 0], k_rep[:, 1]),
      "| heads 0 and", rep, "do:", torch.equal(k_rep[:, 0], k_rep[:, rep]))
print("output                    ", tuple(gqa(xg).shape))

# %% [markdown]
# **What to notice.** The keys and values have only `N_KV` heads. `repeat_interleave` copies each one so that
# the shapes match the queries; no new information is created. Query heads inside one group read identical
# keys; heads in different groups do not.
#
# ### What it saves
#
# *Predict first:* by what factor does the KV cache shrink with 8 query heads and 2 key/value heads?

# %%
print(f"{'KV heads':>8s} {'K+V projection weights':>23s} {'cached numbers per token':>25s} {'cache vs MHA':>13s}")
for n_kv in [h for h in (1, 2, 4, 8, 16, 32) if N_HEADS % h == 0 and h <= N_HEADS]:
    g = mb.GroupedQueryAttention(D_G, N_HEADS, n_kv)
    proj = g.wk.weight.numel() + g.wv.weight.numel()
    cached = 2 * n_kv * g.dk                              # one key and one value vector of d_k per KV head
    label = "MHA" if n_kv == N_HEADS else ("MQA" if n_kv == 1 else "GQA")
    print(f"{n_kv:8d} {proj:23,d} {cached:25,d} {N_HEADS // n_kv:11d}x smaller  ({label})")

# %% [markdown]
# **What to notice.** The cache shrinks by `query heads / KV heads`. The row with as many KV heads as query
# heads is ordinary multi-head attention (MHA); the row with one KV head is multi-query attention (MQA). The
# row for 2 KV heads holds the two projection-weight counts and the factor the chapter's demo prints.

# %% [markdown]
# ## 5. Online softmax equals ordinary softmax (§12.8)
#
# Attention for one query computes `softmax(scores) @ V`: a weighted average of the value vectors.
# The ordinary way needs *all* scores at once. FlashAttention's idea is to read the keys in chunks and keep
# only three running quantities:
#
# - `m`: the largest score seen so far;
# - `l`: the sum of `exp(score - m)` so far (the softmax denominator, measured relative to `m`);
# - `acc`: the sum of `exp(score - m) * value` so far (the numerator).
#
# When a new chunk raises the maximum from `m` to `m_new`, the old sums were measured against the old `m`.
# Multiplying them by `exp(m - m_new)` re-expresses them against the new one. At the end, `acc / l` is the answer.
#
# First the ordinary computation, on a small example.
#
# *Say it aloud:* "Softmax of s at i is e to the s-i, divided by the sum of e to the s-j over all j."
#
# *Predict first:* will reading the keys 4 at a time instead of all at once change the result?

# %%
N_KEYS, D_ATT, D_VAL, CHUNK = 10, 16, 3, 4                # <- edit me
torch.manual_seed(0)
q1, K1, V1 = torch.randn(D_ATT), torch.randn(N_KEYS, D_ATT), torch.randn(N_KEYS, D_VAL)

s_all = K1 @ q1 / math.sqrt(D_ATT)                        # all scores at once: (N_KEYS,)
exact = torch.softmax(s_all, dim=0) @ V1                  # ordinary attention output: (D_VAL,)
print("scores  ", s_all)
print("weights ", torch.softmax(s_all, dim=0), " sum =", f"{float(torch.softmax(s_all, dim=0).sum()):.4f}")
print("ordinary softmax(scores) @ V =", exact)

# %% [markdown]
# Now the same thing chunk by chunk. The loop below is the body of `mb.online_softmax_attention`, written out
# so that it can print its running quantities. The last line calls the chapter's function itself.

# %%
m, l, acc = torch.tensor(-float("inf")), torch.tensor(0.0), torch.zeros(D_VAL)
print("chunk  keys      max in chunk   running m   rescale old by   running l")
for i in range(0, N_KEYS, CHUNK):
    s = K1[i:i + CHUNK] @ q1 / math.sqrt(D_ATT)           # scores of this chunk only
    m_new = torch.maximum(m, s.max())
    scale = torch.exp(m - m_new)                          # 1 if the maximum did not change
    p = torch.exp(s - m_new)
    l = l * scale + p.sum()
    acc = acc * scale + p @ V1[i:i + CHUNK]
    m = m_new
    print(f"{i // CHUNK:5d}  {i:2d}..{min(i + CHUNK, N_KEYS) - 1:2d}   {float(s.max()):+12.4f}   {float(m):+9.4f}"
          f"   {float(scale):14.4f}   {float(l):9.4f}")
by_loop = acc / l
by_function = mb.online_softmax_attention(q1, K1, V1, chunk=CHUNK)
print("\nonline, this loop     =", by_loop)
print("online, mb function   =", by_function)
print("ordinary              =", exact)
print(f"largest difference online vs ordinary: {float((by_function - exact).abs().max()):.1e}"
      f" | torch.allclose(atol=1e-5): {torch.allclose(by_function, exact, atol=1e-5)}")

# %% [markdown]
# **What to notice.** The running maximum only ever goes up. Whenever it goes up, "rescale old by" is below 1;
# otherwise it is exactly 1. (In the first chunk it prints 0: there is nothing old to rescale yet.) The final result matches ordinary attention to float rounding. No list of all
# scores was ever stored: only `m`, `l` and `acc`.

# %% [markdown]
# ## 6. The assembled modern block
#
# `mb.ModernBlock` puts the pieces together: RMSNorm before each sub-layer (pre-norm), grouped-query attention
# with RoPE inside, and a SwiGLU feed-forward network.
#
# *Predict first:* the block is causal (a token may only read earlier tokens). If you change token 7, which
# output positions change?

# %%
torch.manual_seed(0)
block = mb.ModernBlock(d=64, n_heads=8, n_kv_heads=2)     # <- edit me
xb = torch.randn(2, 10, 64)
yb = block(xb)
CHANGED = 7                                               # <- edit me: which token to disturb
xb2 = xb.clone()
xb2[:, CHANGED] += 1
change = (block(xb2) - yb).abs().amax(dim=(0, 2))         # largest change per position
print("ModernBlock:", tuple(xb.shape), "->", tuple(yb.shape))
print(f"largest output change per position after changing token {CHANGED}:")
print([f"{c:.3f}" for c in change.tolist()])
for name, module in block.named_children():
    print(f"{name:6s} {type(module).__name__:22s} {sum(p.numel() for p in module.parameters()):6,d} parameters")

# %% [markdown]
# **What to notice.** Positions before the changed token are untouched; the changed token and everything
# after it move. The shape is the same going in and coming out, so blocks can be stacked.

# %% [markdown]
# ## Try it
#
# Each exercise asks you to change something, predict, then run. The cell after each exercise is a worked
# answer that runs; try your own version first.
#
# **Try it 1.** Find a vector for which RMSNorm and LayerNorm give the same output. Predict what property the
# vector needs.

# %%
x_any = torch.tensor([2.0, -1.0, 4.0, 3.0])
x_zero_mean = x_any - x_any.mean()                        # subtract the mean first: now the mean is 0
for name, v in [("original ", x_any), ("zero-mean", x_zero_mean)]:
    diff = float((mb.RMSNorm(4)(v) - nn.LayerNorm(4)(v)).abs().max())
    print(f"{name}: mean {float(v.mean()):+.3f} -> largest difference RMSNorm vs LayerNorm = {diff:.5f}")

# %% [markdown]
# *Answer.* A vector whose mean is zero. Then "subtract the mean" does nothing, and the standard deviation
# equals the RMS. (Any difference left in the last digits comes from the two modules' different `eps` values.)
#
# **Try it 2.** RoPE and a shifted window. Put a query at position 2 and a key at position 5. Then move both
# 9 positions later. Predict: does the score change? Then move only the key. Predict again.

# %%
SHIFT_BOTH = 9                                            # <- edit me
print(f"score(2, 5)                         = {float(score[2, 5]):.5f}")
print(f"score(2 + {SHIFT_BOTH}, 5 + {SHIFT_BOTH}) = score({2 + SHIFT_BOTH}, {5 + SHIFT_BOTH})"
      f"        = {float(score[2 + SHIFT_BOTH, 5 + SHIFT_BOTH]):.5f}   (same offset)")
print(f"score(2, 5 + {SHIFT_BOTH}) = score(2, {5 + SHIFT_BOTH})             = {float(score[2, 5 + SHIFT_BOTH]):.5f}"
      f"   (offset {3 + SHIFT_BOTH})")

# %% [markdown]
# *Answer.* Moving both leaves the score unchanged, because the offset is still 3. Moving only the key
# changes the offset and so the score. A model with RoPE therefore sees "three tokens back" the same way
# anywhere in the text.
#
# **Try it 3.** Online softmax with different chunk sizes, including 1 (one key at a time) and a chunk larger
# than the number of keys. Predict: does any chunk size change the answer by more than rounding?

# %%
for chunk in (1, 2, 3, 5, N_KEYS, N_KEYS + 7):
    got = mb.online_softmax_attention(q1, K1, V1, chunk=chunk)
    print(f"chunk {chunk:3d}: largest difference from ordinary = {float((got - exact).abs().max()):.1e}")

# %% [markdown]
# *Answer.* No. Every chunk size gives the same result up to the last bits of a 32-bit float. The differences
# that remain come from adding the same numbers in a different order; the chapter's 🔬 experiment measures them.
#
# **Try it 4.** Why keep a running maximum at all? Make the scores huge (multiply `q` by 60) and compute the
# softmax the naive way, `exp(s) / sum(exp(s))`, without subtracting a maximum. Predict what happens.

# %%
q_big = q1 * 60.0                                         # <- edit me: how much to sharpen the scores
s_big = K1 @ q_big / math.sqrt(D_ATT)
naive = torch.exp(s_big) / torch.exp(s_big).sum()         # no maximum subtracted
print(f"largest score: {float(s_big.max()):.1f}  -> exp of it: {float(torch.exp(s_big.max()))}")
print("naive weights :", naive)
print("online result :", mb.online_softmax_attention(q_big, K1, V1, chunk=CHUNK))
print("torch.softmax :", torch.softmax(s_big, dim=0) @ V1)
print("value row of the top-scoring key:", V1[s_big.argmax()])

# %% [markdown]
# *Answer.* `exp` of a large score overflows to `inf`, and `inf / inf` is `nan` (not a number). Subtracting
# the maximum first makes the largest exponent `exp(0) = 1`, so nothing overflows. With scores this sharp,
# nearly all weight sits on one key, and the output is that key's value row.
#
# **Try it 5.** GQA at its two extremes. Build it with as many KV heads as query heads, and with one KV head.
# Predict the number of weights in the key projection `wk` in each case, for `d = 64` and 8 query heads.

# %%
for n_kv in (8, 1):
    g = mb.GroupedQueryAttention(64, 8, n_kv)
    print(f"KV heads {n_kv}: wk weight shape {tuple(g.wk.weight.shape)} = (KV heads * d_k, d)"
          f" -> {g.wk.weight.numel():,} weights; output shape {tuple(g(torch.randn(1, 5, 64)).shape)}")

# %% [markdown]
# *Answer.* The key projection maps `d` inputs to `KV heads * d_k` outputs, so its size is proportional to
# the number of KV heads. The output shape does not depend on it: the saving is invisible from outside.

# %%
print(f"total notebook run time: {time.time() - T_START:.1f} s")
