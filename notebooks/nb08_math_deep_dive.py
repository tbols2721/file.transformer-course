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
# # Notebook 8: The math deep dive, verified numerically
#
# Companion to [Chapter 8: The math, advanced](../tutorial/08_math_deep_dive.md).
# The chapter proves things with algebra; this notebook checks each proof with numbers, using the paper-faithful model in `code/transformer.py`.
#
# **What you can tinker with**
# - §8.2 why `sqrt(d_k)`: `d_k` and the sample size in the variance check
# - §8.3 the softmax Jacobian: the score vector `s`
# - §8.5 the attention backward formulas against autograd: shapes and the seed
# - §8.6 permutation equivariance: the permutation, with and without positional encodings
# - §8.7 the shift–rotation property of sinusoidal encodings: `d_model` and the shift `k`
# - §8.12 the exact parameter-count formula vs `count_parameters`: any configuration
#
# Everything runs in seconds on CPU.

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")

import math
import numpy as np
import torch
import matplotlib.pyplot as plt
from nbhelpers import load_module
from transformer import (Transformer, TransformerConfig, MultiHeadAttention, PositionalEncoding,
                         make_causal_mask, count_parameters)

attn_np = load_module("01_attention_numpy.py")
np.set_printoptions(precision=4, suppress=True)
torch.set_printoptions(precision=4, sci_mode=False)
# %matplotlib inline

# %% [markdown]
# ## 8.2 Why divide by sqrt(d_k)?
#
# If the entries of `q` and `k` are independent with mean 0 and variance 1, then `Var(q . k) = d_k` (a sum of `d_k` products with variance 1 each). Dividing by `sqrt(d_k)` brings the variance back to 1, whatever `d_k` is. Change `d_k` or `n_samples`.

# %%
d_k = 64                                 # <- edit me
n_samples = 20000                        # <- edit me

g = torch.Generator().manual_seed(0)
q = torch.randn(n_samples, d_k, generator=g)
k = torch.randn(n_samples, d_k, generator=g)
dots = (q * k).sum(-1)
print(f"d_k = {d_k}: Var(q . k) = {dots.var():.2f}  (theory {d_k});   "
      f"Var(q . k / sqrt(d_k)) = {(dots / math.sqrt(d_k)).var():.3f}  (theory 1)")

# %% [markdown]
# ## 8.3 The softmax Jacobian: `J = diag(p) - p p^T`
#
# Three checks on the same vector: the closed form, central differences, and `torch.autograd`. Also the two properties the chapter lists: `J 1 = 0` (shift invariance) and the vector–Jacobian product `p * (g - g.p)` that backprop actually uses.

# %%
s = np.array([2.0, 1.0, 0.1])            # <- edit me (the chapter's example gives p = [0.659, 0.242, 0.099])

p = attn_np.softmax(s)
J_formula = np.diag(p) - np.outer(p, p)

eps = 1e-6
J_numeric = np.zeros((len(s), len(s)))
for j in range(len(s)):
    e = np.zeros_like(s); e[j] = eps
    J_numeric[:, j] = (attn_np.softmax(s + e) - attn_np.softmax(s - e)) / (2 * eps)   # column j = d p / d s_j

J_autograd = torch.autograd.functional.jacobian(lambda t: torch.softmax(t, -1), torch.tensor(s)).numpy()

print("p =", p)
print("J (formula) =\n", J_formula)
print(f"max |formula - numeric|  = {np.abs(J_formula - J_numeric).max():.1e}")
print(f"max |formula - autograd| = {np.abs(J_formula - J_autograd).max():.1e}")
print("J @ 1 =", J_formula @ np.ones(len(s)), " (adding a constant to all scores changes nothing)")
print(f"diagonal p_i(1 - p_i) = {np.diag(J_formula)}  (each <= 1/4)")
g_up = np.array([1.0, -2.0, 0.5])        # <- an arbitrary upstream gradient dL/dp
print("J^T g =", J_formula.T @ g_up, "   p * (g - g.p) =", p * (g_up - g_up @ p), "  (the O(n) VJP)")

# %% [markdown]
# ## 8.5 Backprop through attention
#
# The chapter derives, for `S = Q K^T / sqrt(d_k)`, `A = softmax(S)`, `O = A V`:
#
# `dV = A^T dO`, `dA = dO V^T`, `dS = A * (dA - rowsum(dA * A))`, `dQ = dS K / sqrt(d_k)`, `dK = dS^T Q / sqrt(d_k)`.
#
# Below, autograd computes the same gradients from scratch, and the two agree to floating-point precision.

# %%
T, dk, dv = 5, 4, 3                      # <- edit me
torch.manual_seed(0)                     # <- edit me
Q, K, V = (torch.randn(T, d, dtype=torch.float64, requires_grad=True) for d in (dk, dk, dv))

S = Q @ K.T / math.sqrt(dk)
A = S.softmax(-1)
O = A @ V
dO = torch.randn_like(O)                 # upstream gradient dL/dO
O.backward(dO)

with torch.no_grad():
    dV = A.T @ dO
    dA = dO @ V.T
    dS = A * (dA - (dA * A).sum(-1, keepdim=True))
    dQ = dS @ K / math.sqrt(dk)
    dK = dS.T @ Q / math.sqrt(dk)
for name, ours, auto in [("dQ", dQ, Q.grad), ("dK", dK, K.grad), ("dV", dV, V.grad)]:
    print(f"{name}: max |formula - autograd| = {(ours - auto).abs().max():.1e}")

# %% [markdown]
# ## 8.6 Self-attention is permutation-equivariant (without positions)
#
# `SA(P X) = P SA(X)`: shuffle the input rows, and the output rows are shuffled the same way, nothing else changes. The model cannot tell "dog bites man" from "man bites dog". Adding the positional encoding breaks the symmetry, which is the point of §3.5 of the paper. (Dropout is off so the two runs are deterministic.)

# %%
n, d_model, n_heads = 6, 16, 4
torch.manual_seed(0)
mha = MultiHeadAttention(d_model, n_heads, dropout=0.0).eval()
pos = PositionalEncoding(d_model, dropout=0.0, max_len=n).eval()
x = torch.randn(1, n, d_model)                          # (B=1, n, d)
perm = torch.tensor([3, 0, 5, 1, 4, 2])                 # <- edit me (any permutation of range(n))

with torch.no_grad():
    y = mha(x, x, x)
    y_perm = mha(x[:, perm], x[:, perm], x[:, perm])
    print(f"no positions:   max |SA(PX) - P SA(X)| = {(y_perm - y[:, perm]).abs().max():.1e}  (equivariant)")

    xp, xpp = pos(x), pos(x[:, perm])                    # the SAME position pattern is added row by row
    z, z_perm = mha(xp, xp, xp), mha(xpp, xpp, xpp)
    print(f"with sinusoids: max |SA(P(X+PE)) - P SA(X+PE)| = {(z_perm - z[:, perm]).abs().max():.3f}  (not equivariant)")

    mask = make_causal_mask(n)
    c, c_perm = mha(x, x, x, mask), mha(x[:, perm], x[:, perm], x[:, perm], mask)
    print(f"causal mask:    max |...| = {(c_perm - c[:, perm]).abs().max():.3f}  (the mask also breaks the symmetry)")

# %% [markdown]
# ## 8.7 Sinusoidal encodings: `PE[pos + k] = M_k PE[pos]`
#
# `M_k` is block-diagonal with one 2x2 rotation per (sin, cos) pair, and does **not** depend on `pos`. The second plot shows the corollary: the dot product `PE[pos] . PE[pos + k]` depends only on `k`.

# %%
d_model, k, max_len = 32, 3, 100          # <- edit me

pe = PositionalEncoding(d_model, dropout=0.0, max_len=max_len).pe[0].numpy()   # (max_len, d_model)
M = np.zeros((d_model, d_model))
for i in range(d_model // 2):
    w = 10000 ** (-2 * i / d_model)
    c, s_ = np.cos(w * k), np.sin(w * k)
    M[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[c, s_], [-s_, c]]       # rotation R_i(k) of §8.7
err = np.abs(pe[k:] - pe[:-k] @ M.T).max()
print(f"max |PE[pos+{k}] - M_{k} PE[pos]| over all pos = {err:.1e}")
print(f"M_k is orthogonal: max |M^T M - I| = {np.abs(M.T @ M - np.eye(d_model)).max():.1e}")

offsets = np.arange(-20, 21)
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
for p0 in (20, 40, 60):                                  # three different starting positions
    ax[0].plot(offsets, [pe[p0] @ pe[p0 + o] for o in offsets], label=f"pos = {p0}")
ax[0].set(xlabel="offset k", ylabel="PE[pos] . PE[pos+k]", title="the dot-product profile is the same at every pos")
ax[0].legend(fontsize=8)
ax[1].imshow(M, cmap="RdBu", vmin=-1, vmax=1)
ax[1].set_title(f"M_{k}: block-diagonal rotations ({d_model}x{d_model})", fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 8.12 Counting parameters exactly
#
# From the chapter's table (each `Linear(in, out)` has `in*out + out` parameters, each LayerNorm `2d`):
#
# - encoder layer: `4d^2 + 2 d d_ff + d_ff + 9d`
# - decoder layer: `8d^2 + 2 d d_ff + d_ff + 15d`
# - shared embedding (tied with the output projection): `V d`
#
# `count_parameters` counts what PyTorch actually allocates. Edit the configuration; the two must agree exactly. The base model gives 63,082,496 (the paper says "65M"; the difference is the exact vocabulary size).

# %%
def formula(d, d_ff, n_layers, vocab, tied=True):
    enc = 4 * d * d + 2 * d * d_ff + d_ff + 9 * d
    dec = 8 * d * d + 2 * d * d_ff + d_ff + 15 * d
    emb = vocab * d if tied else 3 * vocab * d         # untied: src embedding + tgt embedding + output projection
    return n_layers * (enc + dec) + emb, enc, dec

configs = {
    "base (Table 3)": TransformerConfig(),
    "big (Table 3)": TransformerConfig.big(),
    "custom": TransformerConfig(src_vocab=1000, tgt_vocab=1000, d_model=64, n_layers=2,
                                n_heads=4, d_ff=256),                      # <- edit me
    "custom, untied": TransformerConfig(src_vocab=1000, tgt_vocab=1000, d_model=64, n_layers=2,
                                        n_heads=4, d_ff=256, share_embeddings=False),
}
print(f"{'config':18s} {'formula':>13s} {'count_parameters':>17s}  per enc layer / per dec layer")
for name, cfg in configs.items():
    total, enc, dec = formula(cfg.d_model, cfg.d_ff, cfg.n_layers, cfg.src_vocab, cfg.share_embeddings)
    counted = count_parameters(Transformer(cfg))
    print(f"{name:18s} {total:13,d} {counted:17,d}  {enc:,} / {dec:,}   {'OK' if total == counted else 'MISMATCH'}")

# %% [markdown]
# Where the parameters live in the base model, by module group (the embedding is shared three ways, so it is listed once):

# %%
model = Transformer(TransformerConfig())
groups = {}
for name, p in model.named_parameters():
    key = name.split(".")[0] if not name.startswith(("encoder", "decoder")) else ".".join(name.split(".")[:3])
    groups[key] = groups.get(key, 0) + p.numel()
for key, n in groups.items():
    print(f"{key:22s} {n:12,d}")
print(f"{'total':22s} {sum(groups.values()):12,d}")
