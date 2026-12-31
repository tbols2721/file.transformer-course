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
# # Notebook 00t-3: Multi-head attention, one line at a time
#
# Companion to [The Transformer, line by line 3: multi-head attention](../tutorial/00_transformer_line_by_line_3_multi_head_attention.md).
# The class under study is `MultiHeadAttention` in `code/transformer.py` (lines 72 to 109). The helpers come from
# `code/transformer_lbl/part3.py` and the shared tiny model from `code/transformer_lbl/common.py`. Nothing is copied.
#
# **What you can tinker with**
# - `SEED`: which random tiny model you study (the lesson uses 0)
# - `HEAD` and `POS`: which head and which query position the hand calculation follows
# - the input `x` itself: change one number and watch the split, the weights and the output move
# - the mask: un-pad the last position
# - the number of heads used to *read* the same 80 weights
#
# **Run time:** a few seconds on a laptop CPU. No file is written.

# %%
import sys
sys.path.insert(0, "../code/transformer_lbl")
sys.path.insert(0, "../code")

import math
import matplotlib.pyplot as plt
import torch

import common
import part3
from transformer import MultiHeadAttention, scaled_dot_product_attention

torch.set_printoptions(precision=4, sci_mode=False, linewidth=120)
# %matplotlib inline
print("torch", torch.__version__)

# %% [markdown]
# ## 1. The fixture: one module, one input, one mask
#
# The next cell builds the tiny model and takes out the encoder layer's self-attention module, the tensor `x` that
# reaches it, and the padding mask.
#
# **Say it aloud:** "x has shape one, four, four: one sentence, four positions, four numbers per position."
#
# **Predict first:** how many heads does the module have, and how long is one head's vector?

# %%
SEED = 0                                   # <- edit me (the lesson uses 0)
mha, x, mask = part3.fixture(SEED)
B, S, D = x.shape
H, Dk = mha.h, mha.d_k
print(f"B = {B}, S = {S}, D = {D}, H = {H}, Dk = {Dk}")
part3.show("x", x)
print("mask", tuple(mask.shape), mask.tolist())

# %% [markdown]
# **What to notice.** `Dk = D // H`. The mask has four axes, `(B, 1, 1, S)`, and its last entry is `False`: position 3
# is padding.

# %% [markdown]
# ## 2. Lines 88 to 91: a linear layer is `x @ A.T + b`
#
# The cell applies `mha.w_q` to `x` and repeats the computation with the layer's own `weight` and `bias`.
#
# **Say it aloud:** "y equals x times A transpose, plus b."
#
# **Predict first:** what is the shape of `mha.w_q.weight`, and of `mha.w_q(x)`?

# %%
with torch.no_grad():
    t = mha.w_q(x)
    by_formula = x @ mha.w_q.weight.T + mha.w_q.bias
print("weight", tuple(mha.w_q.weight.shape), " bias", tuple(mha.w_q.bias.shape), " output", tuple(t.shape))
print("largest difference between the layer and the formula:", (t - by_formula).abs().max().item())
part3.show("t = mha.w_q(x)", t)

# %% [markdown]
# **What to notice.** The layer changes the last axis only. Position 0's row of `t` depends on position 0's row of `x`
# and on nothing else. Each projected feature can use every input feature at that position. Splitting happens
# after this learned mixing, so a head is not restricted to a raw slice of the input.

# %% [markdown]
# ## 3. Line 98, operation 1: `view` regroups, it does not move
#
# The cell prints the 16 numbers of `t` in memory order, then the same numbers grouped as `(B, T, H, Dk)`.
#
# **Say it aloud:** "t viewed as B by T by h by d k."
#
# **Predict first:** memory slot 6 belongs to which position, which head and which slot of that head?

# %%
flat = t.flatten().tolist()
for i, value in enumerate(flat):
    p, c = divmod(i, D)
    print(f"slot {i:>2}: {value:+.4f}  position {p}, feature {c} -> head {c // Dk}, slot {c % Dk}")
viewed = t.view(B, S, H, Dk)
print("after view:", tuple(viewed.shape), " stride", viewed.stride(), " contiguous", viewed.is_contiguous())

# %% [markdown]
# **What to notice.** Slot 6 is position 1, feature 2, so head 1, slot 0. The view has the same memory order; only the
# grouping changed.

# %% [markdown]
# ## 4. Line 98, operation 2: `transpose(1, 2)` puts the head axis first
#
# **Say it aloud:** "then transposed on axes one and two."
#
# **Predict first:** the stride before is `(16, 4, 2, 1)`. What is it after swapping axes 1 and 2? Is the result
# contiguous?

# %%
split = viewed.transpose(1, 2)
print("after transpose:", tuple(split.shape), " stride", split.stride(), " contiguous", split.is_contiguous())
print("same memory as t:", split.data_ptr() == t.data_ptr())
print("equal to mha._split(t):", torch.equal(split, mha._split(t)))
for h in range(H):
    part3.show(f"head {h} (rows = positions)", split[0, h])

# %% [markdown]
# **What to notice.** The stride entries for axes 1 and 2 swapped. No number moved. Each head is now a matrix with one
# row per position, which is what the attention function needs.

# %% [markdown]
# ## 5. The tempting wrong split
#
# `t.view(B, H, T, Dk)` has the right shape and the wrong numbers.
#
# **Predict first:** in the wrong version, which positions end up in "head 0"?

# %%
wrong = t.view(B, H, S, Dk)
print("same shape:", wrong.shape == split.shape, "  same numbers:", torch.equal(wrong, split))
part3.show("right, head 0", split[0, 0])
part3.show("wrong, head 0", wrong[0, 0])

# %% [markdown]
# **What to notice.** The wrong head 0 holds the first eight memory slots: all features of positions 0 and 1. A correct
# shape is not evidence of a correct tensor.

# %% [markdown]
# ## 6. Lines 101 to 104: project, split, attend
#
# The cell runs the three projections and the attention function exactly as `forward` does, and prints a shape
# ledger.
#
# **Say it aloud:** "out and self dot attn get the two results of scaled dot product attention of q, k, v, mask and
# dropout."
#
# **Predict first:** the shapes of `q`, `attn` and `out`.

# %%
with torch.no_grad():
    q = mha._split(mha.w_q(x))
    k = mha._split(mha.w_k(x))
    v = mha._split(mha.w_v(x))
    out, attn = scaled_dot_product_attention(q, k, v, mask, mha.dropout)
for name, tensor in (("q", q), ("k", k), ("v", v), ("attn", attn), ("out", out)):
    print(f"{name:<5}{tuple(tensor.shape)}")
part3.show("attn", attn)

# %% [markdown]
# **What to notice.** `attn` is `(B, H, Tq, Tk)`. Every row sums to 1 and the padding column is 0 in both heads: the
# mask's head axis has length 1 and was broadcast to both. Each query here has allowed keys. A fully masked row
# instead gives uniform weights over forbidden keys: the implementation fills scores with a finite minimum.
# Keep an allowed key per query. A mask must broadcast to the score shape without expanding the score tensor.

# %% [markdown]
# ## 7. The two heads as pictures
#
# **Predict first:** will the two heat maps look alike?

# %%
labels = [str(i) for i in common.tiny_batch()[0][0].tolist()]
fig, axes = plt.subplots(1, H, figsize=(3.2 * H, 3.2))
for h, ax in enumerate(axes):
    ax.imshow(attn[0, h].numpy(), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(S), labels)
    ax.set_yticks(range(S), labels)
    ax.set_xlabel("key token id")
    ax.set_title(f"head {h}")
    for i in range(S):
        for j in range(S):
            ax.text(j, i, f"{attn[0, h, i, j]:.2f}", ha="center", va="center", fontsize=8)
axes[0].set_ylabel("query token id")
plt.tight_layout()
plt.show()
print("mean total-variation distance between the heads:", round(part3.head_distance(attn), 4))

# %% [markdown]
# **What to notice.** The heads differ because each has its own rows of `W_Q` and `W_K`. The model is untrained, so
# this is a difference of random weights, not of learned roles.

# %% [markdown]
# ## 8. Lines 105 to 107: merge the heads and project
#
# **Say it aloud:** "out transposed on axes one and two, made contiguous, then viewed as B by T by h times d k."
#
# **Predict first:** what happens if `.contiguous()` is left out?

# %%
moved = out.transpose(1, 2)
try:
    moved.view(B, S, H * Dk)
except RuntimeError as err:
    print("without contiguous -> RuntimeError:", err)
merged = moved.contiguous().view(B, S, H * Dk)
with torch.no_grad():
    y = mha.w_o(merged)
    print("equal to the module's own output:", torch.equal(y, mha(x, x, x, mask)))
part3.show("merged (head 0's two numbers, then head 1's)", merged)
part3.show("y", y)

# %% [markdown]
# **What to notice.** The error message names the cause: the view's size is not compatible with the tensor's stride.
# After the copy made by `.contiguous()` the view works, and the result equals `mha(x, x, x, mask)`.

# %% [markdown]
# ## 9. One head, one position, by hand
#
# The cell prints every multiplication for one head and one query position, then compares with the tensors.
# Printed arithmetic uses `≈` where operands or results are rounded to four decimals; computation keeps full
# precision between steps. In softmax, `e` is the exponential base and `math.exp(s)` evaluates `e` to the power `s`.
# The lesson's §3.10 explains this and gives a calculator-sized example.
#
# **Predict first:** which key position gets weight exactly 0?

# %%
HEAD = 0                                   # <- edit me: 0 or 1
POS = 0                                    # <- edit me: 0, 1, 2 or 3
result = part3.hand_trace(HEAD, POS) if SEED == 0 else None
if result is None:
    print("the printed hand trace uses seed 0; set SEED = 0 to see it")

# %% [markdown]
# **What to notice.** Steps 8 and 9 show the hand values next to the model's. They agree to about 1e-8, the gap between
# 64-bit and 32-bit arithmetic.

# %% [markdown]
# ## 10. A loop over separate heads equals the batched class
#
# `part3.per_head_loop` has no `view`, no head axis and no swap of head and time axes. It slices the weight rows
# of each head and attends in a Python loop. It still transposes weight and key matrices for matrix products.
#
# **Predict first:** how large is the largest difference between the loop and the class?

# %%
with torch.no_grad():
    batched = mha(x, x, x, mask)
    looped, per_head = part3.per_head_loop(mha, x, x, x, mask)
print("largest difference:", (looped - batched).abs().max().item())
print("allclose at 1e-6:", torch.allclose(looped, batched, atol=1e-6))

# %% [markdown]
# **What to notice.** The difference is float32 rounding. "One big projection, reshaped" and "H separate projections"
# are the same computation.

# %% [markdown]
# ## 11. Parameters do not depend on the number of heads
#
# **Predict first:** with D fixed, does the count go up, down or stay the same when H grows?

# %%
WIDTH = 8                                  # <- edit me: any width
for heads in [h for h in (1, 2, 4, 8) if WIDTH % h == 0]:
    module = MultiHeadAttention(WIDTH, heads)
    count = sum(p.numel() for p in module.parameters())
    print(f"D = {WIDTH}, H = {heads}, Dk = {module.d_k}: {count} parameters; formula 4*(D*D + D) = "
          f"{part3.mha_parameter_count(WIDTH)}")

# %% [markdown]
# **What to notice.** The count is the same in every row. H is not stored in any weight.

# %% [markdown]
# ## Try it 1: change one input number
#
# Change one entry of position 2 of `x`. **Predict:** which rows of the output change: only row 2, or all rows?

# %%
x_edit = x.clone()
x_edit[0, 2, 0] += 1.0                     # <- edit me: which entry, and by how much
with torch.no_grad():
    change = (mha(x_edit, x_edit, x_edit, mask) - mha(x, x, x, mask)).abs().max(dim=-1).values
print("largest change per output position:", [round(c, 4) for c in change[0].tolist()])

# %% [markdown]
# **Worked answer.** Every row changes. Position 2 is a key and a value for every query, so every position's weighted
# average moves. The linear layers alone would change only row 2; attention is what mixes positions.

# %% [markdown]
# ## Try it 2: change the padding position
#
# Now change position 3, the padding. **Predict:** which output rows change?

# %%
x_pad = x.clone()
x_pad[0, 3] += 5.0                         # <- edit me
with torch.no_grad():
    change = (mha(x_pad, x_pad, x_pad, mask) - mha(x, x, x, mask)).abs().max(dim=-1).values
print("largest change per output position:", [round(c, 4) for c in change[0].tolist()])

# %% [markdown]
# **Worked answer.** Only row 3 changes. No position reads the padding key (its weight is 0), so rows 0 to 2 are
# unchanged. Row 3 changes because the padding position still asks with its own query.

# %% [markdown]
# ## Try it 3: remove the mask
#
# **Predict:** with no mask, is column 3 of the attention weights still 0?

# %%
with torch.no_grad():
    mha(x, x, x, None)
    unmasked = mha.attn.clone()
    mha(x, x, x, mask)
print("column 3 without a mask, head 0:", [round(w, 4) for w in unmasked[0, 0, :, 3].tolist()])
print("column 3 with the mask,  head 0:", [round(w, 4) for w in mha.attn[0, 0, :, 3].tolist()])

# %% [markdown]
# **Worked answer.** No. Without the mask the padding key receives weight like any other key. The mask is the only
# thing that keeps padding out.

# %% [markdown]
# ## Try it 4: read the same weights with a different number of heads
#
# The cell copies the module and changes only `h` and `d_k`. **Predict:** does the code fail? Does the output change?

# %%
import copy

READ_AS = 1                                # <- edit me: 1, 2 or 4 (must divide D)
other = copy.deepcopy(mha)
other.h, other.d_k = READ_AS, D // READ_AS
with torch.no_grad():
    difference = (other(x, x, x, mask) - mha(x, x, x, mask)).abs().max().item()
print(f"same 80 weights read as {READ_AS} head(s): attention shape {tuple(other.attn.shape)}, "
      f"largest output change {difference:.4f}")

# %% [markdown]
# **Worked answer.** Nothing fails. The weights are the same, but both the grouping and the score divisor change:
# the new head width is `D // READ_AS`, and attention divides by its square root. The output differs unless
# `READ_AS` equals the module's own H, when the change is 0.

# %% [markdown]
# ## Try it 5: several seeds
#
# **Predict:** over ten seeds, is the head distance ever 0?

# %%
N_SEEDS = 10                               # <- edit me
experiment = part3.heads_experiment(N_SEEDS)
for row in experiment["rows"]:
    print(f"seed {row['seed']}: distance {row['tv_distance']:.4f}   control {row['control_tv_distance']:.4f}")
print(f"mean {experiment['mean']:.4f}, SD {experiment['sd']:.4f}, "
      f"range {experiment['min']:.4f} to {experiment['max']:.4f}")

# %% [markdown]
# **Worked answer.** The distance is above 0 for every seed, and the control (head 1 given head 0's query and key
# weights and biases) is 0 every time. The spread across seeds is large compared with the mean, so one seed alone would be a poor
# summary.
