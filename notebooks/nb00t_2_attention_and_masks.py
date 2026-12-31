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
# # Notebook 0t-2: Attention and masks, one line at a time
#
# Companion to [The Transformer, line by line 2: attention and masks](../tutorial/00_transformer_line_by_line_2_attention_and_masks.md).
# The functions come from `code/transformer.py` (`scaled_dot_product_attention`, `make_pad_mask`, `make_causal_mask`, `make_tgt_mask`) and from the lesson's script `code/transformer_lbl/part2.py`. Nothing is copied; this notebook feeds them numbers that you can change.
#
# **What you can tinker with**
# - which head, which query and which key you compute by hand
# - the head size `d_k` in the variance and saturation measurements
# - the fill value used for blocked scores (zero, a large negative number, the type's minimum, minus infinity)
# - the source tokens (put the padding somewhere else) and the target length of the causal mask
# - which decoder token you replace in the "can the past see the future?" experiment, and whether the mask is on
#
# Every value you can change is marked `# <- edit me`. Change it and re-run from that cell (`Shift+Enter`).
#
# **Run time:** a few seconds on a laptop CPU. Nothing is written to disk.
#
# **How to use each step.** Before each code cell: what it does in plain words, a **Say it aloud** line, and a **Predict first** prompt. Write the prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code and the tiny model
#
# We add `code/transformer_lbl/` to Python's search path. `part2.enc_call()` runs the section's shared tiny model once and hands back what the encoder's attention call received and returned.
#
# **Say it aloud:** "c equals part two dot enc call" means "run the tiny model and give me the recorded attention call".

# %%
import sys
sys.path.insert(0, "../code/transformer_lbl")   # part2.py and common.py live here
sys.path.insert(0, ".")

import math

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

import common
import part2
from transformer import (make_causal_mask, make_pad_mask, make_tgt_mask,
                         scaled_dot_product_attention)
# %matplotlib inline

torch.set_printoptions(precision=4, sci_mode=False)
c = part2.enc_call()
q, k, v, mask = c["q"], c["k"], c["v"], c["mask"]
print("source tokens:", common.tiny_batch()[0].tolist())
print("q", tuple(q.shape), " k", tuple(k.shape), " v", tuple(v.shape), " mask", tuple(mask.shape))
print("mask:", mask.tolist())

# %% [markdown]
# **What to notice.** The three tensors have the same four axes: batch, head, position, coordinate. The mask has length one on the head axis and on the query axis. The last source token is padding, and the last mask entry is `False`.

# %% [markdown]
# ## Step 1: one query against one key
#
# A score is a dot product: multiply matching coordinates, add the products.
#
# **Say it aloud:** `q[0, head, i]` is "sentence zero, this head, query number i".
#
# **Predict first:** look at the two printed vectors. Will the dot product be positive or negative?

# %%
head = 0    # <- edit me: 0 or 1
i = 0       # <- edit me: which query, 0..3
j = 1       # <- edit me: which key, 0..3

qi, kj = q[0, head, i].tolist(), k[0, head, j].tolist()
print("query:", [round(x, 4) for x in qi])
print("key:  ", [round(x, 4) for x in kj])
total = 0.0
for coord in range(len(qi)):
    product = qi[coord] * kj[coord]
    total += product
    print(f"coordinate {coord}: {qi[coord]:+.4f} * {kj[coord]:+.4f} ≈ {product:+.4f}")
print(f"dot product: {total:+.4f}    torch.dot: {torch.dot(q[0, head, i], k[0, head, j]).item():+.4f}")

# %% [markdown]
# **What to notice.** Each product is positive when the two coordinates have the same sign. Operands and results are displayed to four decimals; products use unrounded inputs. The loop computes in Python binary64, while `torch.dot` uses float32, so intermediate rounding can differ even when the displayed numbers agree.

# %% [markdown]
# ## Step 2: all scores at once, then the scaling
#
# `q @ k.transpose(-2, -1)` computes every query against every key. Entry `[i][j]` is the dot product of Step 1.
#
# **Say it aloud:** "scores equals q, matrix-multiplied by k with its last two axes transposed, divided by the square root of d k."
#
# **Predict first:** what are the shapes of `k.transpose(-2, -1)` and of `raw`?

# %%
d_k = q.size(-1)
kT = k.transpose(-2, -1)
raw = q @ kT
scores = raw / math.sqrt(d_k)
print("k", tuple(k.shape), "-> k.transpose(-2, -1)", tuple(kT.shape))
print("raw", tuple(raw.shape), "  d_k =", d_k, "  sqrt(d_k) =", round(math.sqrt(d_k), 6))
print("raw scores, this head:\n", raw[0, head])
print("entry from Step 1 found in the table:", abs(raw[0, head, i, j].item() - total) < 1e-6)
print("scaled scores, this head:\n", scores[0, head])

# %% [markdown]
# **What to notice.** The transpose exchanged only the last two axes. The table has one row per query and one column per key. The last column belongs to the padding key, and nothing so far treats it differently.

# %% [markdown]
# ## Step 3: why divide by the square root of d_k
#
# For vectors whose coordinates are independent with mean zero and variance one, the lesson derives that the dot product has variance `d_k`. Here we estimate it with sample variance. The mean is estimated from the same `n_samples` draws, so the deviations sum to zero. Dividing their squared sum by `n_samples - 1` corrects the downward bias from fitting the mean. This needs at least two samples.
#
# **Say it aloud:** "the variance of q dot k equals d k."
#
# **Predict first:** for `d_k = 64`, about what variance do you expect before the scaling, and after?

# %%
head_sizes = (1, 4, 16, 64, 256)   # <- edit me
n_samples = 20000                  # <- edit me

rows = part2.variance_table(dks=head_sizes, n=n_samples, seed=0)
for dk, mean, var, scaled_var in rows:
    print(f"d_k = {dk:4d}   variance of q.k = {var:8.2f}   variance after scaling = {scaled_var:.3f}")

fig, ax = plt.subplots(figsize=(4.5, 3))
ax.loglog([r[0] for r in rows], [r[2] for r in rows], "o-", label="measured variance of q.k")
ax.loglog([r[0] for r in rows], [r[0] for r in rows], "k--", label="d_k")
ax.loglog([r[0] for r in rows], [r[3] for r in rows], "s-", label="after dividing by sqrt(d_k)")
ax.set_xlabel("d_k"); ax.set_ylabel("variance"); ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# **What to notice.** The measured variance follows the dashed line `d_k`. After the scaling it stays near one for every head size. The numbers are samples: a smaller `n_samples` makes them scatter more.

# %% [markdown]
# ## Step 4: what unscaled scores do to the softmax
#
# One query against eight random keys. We record the largest weight in the row and the size of the softmax's derivative table (its Jacobian). Its Frobenius norm is the square root of the sum of the squared entries. The script takes this norm for each trial, then averages those norms.
#
# **Predict first:** as `d_k` grows, does the largest unscaled weight move toward one eighth or toward one?

# %%
for dk, max_w, jac, scaled_max_w, scaled_jac in part2.saturation_table(dks=(4, 64, 1024), trials=1000):
    print(f"d_k = {dk:4d}   unscaled: largest weight {max_w:.3f}, |Jacobian| {jac:.4f}"
          f"   scaled: largest weight {scaled_max_w:.3f}, |Jacobian| {scaled_jac:.4f}")

# %% [markdown]
# **What to notice.** Without the scaling, one key takes almost all the weight at large `d_k` and the derivative shrinks: the softmax is saturated. With the scaling both columns stay level.

# %% [markdown]
# ## Step 5: the mask and its fill value
#
# `scores.masked_fill(~mask, value)` replaces the scores of blocked keys. The file uses the most negative number of the tensor's type.
#
# **Say it aloud:** "scores dot masked fill of not mask, with the minimum of f-info of the d-type."
#
# **Predict first:** with `fill = 0.0`, is the padding key blocked?

# %%
fill = torch.finfo(scores.dtype).min   # <- edit me: try 0.0, -1e9, float("-inf")

filled = scores.masked_fill(~mask, fill)
weights = filled.softmax(dim=-1)
print("~mask:", (~mask).tolist())
print("scores after the fill, this head, query", i, ":", filled[0, head, i].tolist())
print("weights, this head:\n", weights[0, head])
print("row sums:", weights[0, head].sum(-1).tolist())
print("weight on the padding key, per query:", weights[0, head, :, 3].tolist())

# %% [markdown]
# **What to notice.** For these scores, the file's fill value makes the last column zero and each row still adds to one. Stable softmax exponentiates the fill minus the row maximum. The blocked weight is zero when that shifted exponential underflows. If an allowed score reaches the finite fill value, exclusion can fail; lesson L2.5 gives the float16 counterexample. Set `fill = 0.0` and re-run: the padding key receives weight, because zero is an ordinary score.

# %% [markdown]
# ## Step 6: a row with every key blocked
#
# The paper says "minus infinity". The file's comment says why it uses a finite number instead. This cell produces both outcomes.
#
# **Predict first:** what does the softmax of a row of four minus-infinities give?

# %%
all_blocked = torch.zeros(1, 1, 1, 4, dtype=torch.bool)
for name, value in [("-inf", float("-inf")), ("finfo.min", torch.finfo(scores.dtype).min)]:
    w = scores.masked_fill(~all_blocked, value).softmax(dim=-1)
    print(f"fill {name:<9} -> weights of query 0: {w[0, 0, 0].tolist()}")
print("in plain Python, -inf - (-inf) =", float("-inf") - float("-inf"))
_, w_file = scaled_dot_product_attention(q, k, v, all_blocked)
print("the file's function:", w_file[0, 0, 0].tolist())

# %% [markdown]
# **What to notice.** Minus infinity gives NaN for the fully blocked row; the type's minimum gives equal weights. Equal weights read every value, including blocked future values. Such a row is harmless only if excluded from both the loss and all later reads. The loss checks the target token, not the decoder input token. Input padding alone does not discard the output. Lesson L2.5 demonstrates this with a left-padded input. NaN also propagates through addition and multiplication; avoiding it alone does not establish causality.

# %% [markdown]
# ## Step 7: softmax by hand, and the overflow
#
# The softmax makes scores positive with the exponential and divides by their sum. Typed exactly like that, it overflows for large scores; subtracting the largest score first gives the same weights safely.
#
# **Predict first:** do `[1000, 999, 998]` and `[2, 1, 0]` get the same weights?

# %%
row_scores = [1000.0, 999.0, 998.0]   # <- edit me

try:
    print("naive: ", part2.softmax_naive(row_scores))
except OverflowError as error:
    print("naive:  OverflowError:", error)
print("stable:", [round(w, 4) for w in part2.softmax_stable(row_scores)])
shifted = [s - max(row_scores) for s in row_scores]
print("shifted scores:", shifted, "->", [round(w, 4) for w in part2.softmax_naive(shifted)])

# %% [markdown]
# **What to notice.** Only the differences between scores matter, so the shifted row gives the same weights without exponential overflow for these finite inputs. Infinite scores or NaNs still need separate handling.

# %% [markdown]
# ## Step 8: mix the values, and look at the weights
#
# With finite values, a valid softmax row and dropout inactive, `attn @ v` gives each query the weighted average of the value vectors, up to rounding. We compute one output by hand and compare it with the file's function. Active dropout can make the weights sum to something other than one; that weighted sum need not stay between the input values.
#
# **Say it aloud:** "return attn matrix-multiplied by v, and attn."
#
# **Predict first:** how much does the padding position's value contribute to the output?

# %%
out, attn = scaled_dot_product_attention(q, k, v, mask)
w = attn[0, head, i].tolist()
vals = v[0, head].tolist()
by_hand = [sum(w[n] * vals[n][coord] for n in range(4)) for coord in range(2)]
print("weights of query", i, ":", [round(x, 4) for x in w])
print("by hand:        ", [round(x, 4) for x in by_hand])
print("file's function:", [round(x, 4) for x in out[0, head, i].tolist()])
print("out", tuple(out.shape), " attn", tuple(attn.shape))

fig, axes = plt.subplots(1, 2, figsize=(7, 3))
for h, ax in enumerate(axes):
    ax.imshow(attn[0, h], cmap="Blues", vmin=0, vmax=1)
    for a in range(4):
        for b in range(4):
            ax.text(b, a, f"{attn[0, h, a, b]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title(f"head {h}: rows = queries, columns = keys", fontsize=9)
    ax.set_xlabel("key (column 3 is padding)")
plt.show()

# %% [markdown]
# **What to notice.** The hand computation equals the function's output. In both heat maps the last column is empty: no query reads the padding.

# %% [markdown]
# ## Step 9: three ways to compute the same attention
#
# The file's function, a triple loop in plain Python (`part2.attention_loops`), and PyTorch's built-in `F.scaled_dot_product_attention`.
#
# **Predict first:** how many values does the built-in return?

# %%
keep = mask.expand(1, 2, 4, 4)
loop_out, loop_w = part2.attention_loops(q[0, head].tolist(), k[0, head].tolist(),
                                         v[0, head].tolist(), keep[0, head].tolist())
builtin = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
print("largest difference, loops vs file:   ", f"{(torch.tensor(loop_out) - out[0, head]).abs().max().item():.1e}")
print("largest difference, built-in vs file:", f"{(builtin - out).abs().max().item():.1e}")
print("built-in returns a", type(builtin).__name__)

# %% [markdown]
# **What to notice.** The three agree to rounding on these inputs. The loop sets blocked exponentials directly to zero, so it does not reproduce the finite-fill counterexample from lesson L2.5. The built-in returns the output only; the file's function also returns the weights.

# %% [markdown]
# ## Step 10: build the masks
#
# `make_pad_mask` marks real tokens and inserts two axes. `make_causal_mask` builds a lower triangle. `make_tgt_mask` combines the two with `&`.
#
# **Say it aloud:** "tokens not equal to pad index, then unsqueeze at one, then unsqueeze at two."
#
# **Predict first:** what is the shape of `make_tgt_mask` for two sentences of three tokens?

# %%
src_tokens = torch.tensor([[3, 5, 4, 0]])               # <- edit me: 0 is padding
tgt_tokens = torch.tensor([[1, 6, 7], [1, 6, 0]])       # <- edit me

pad = make_pad_mask(src_tokens)
print("pad mask", tuple(pad.shape), pad.tolist())
T = tgt_tokens.size(1)
causal = make_causal_mask(T)
print("causal mask", tuple(causal.shape))
for row_index, row in enumerate(causal[0, 0].tolist()):
    allowed = [n for n, ok in enumerate(row) if ok]
    print(f"  position {row_index} may look at positions {allowed}")
tgt_mask = make_tgt_mask(tgt_tokens)
print("target mask", tuple(tgt_mask.shape))
for b in range(tgt_tokens.size(0)):
    print(" sentence", b, tgt_tokens[b].tolist())
    print(tgt_mask[b, 0].int())
print("broadcast of pad mask against (B, H, Tq, Tk) scores:",
      tuple(torch.broadcast_shapes(pad.shape, (src_tokens.size(0), 2, src_tokens.size(1), src_tokens.size(1)))))

# %% [markdown]
# **What to notice.** Each row of the triangle allows the positions up to and including its own. In a sentence that ends in padding, the padding column is zero in every row. The length-one axes of the masks are repeated to fit the scores.

# %% [markdown]
# ## Step 11: can the past see the future?
#
# Replace one decoder input token and compare the decoder output at every position with the unchanged run.
#
# **Predict first:** with the mask on, how large is the change at the positions before the replaced one?

# %%
position = 2       # <- edit me: which decoder position to change, 0..2
new_token = 5      # <- edit me: replacement token, 1..7
use_mask = True    # <- edit me: False removes the causal part

change = part2.future_experiment(seed=0, position=position, new_token=new_token, masked=use_mask)
for pos, d in enumerate(change):
    note = "(earlier)" if pos < position else "(changed position or later)"
    print(f"position {pos}: largest change {d:.6f} {note}")
print("earlier positions bit-identical:", all(d == 0.0 for d in change[:position]))

# %% [markdown]
# **What to notice.** For these inputs, with dropout inactive, every earlier position is unchanged in every bit. Each needed row has an allowed key, its blocked shifted exponentials underflow to zero, and its scores and values are finite. A fully blocked row does not satisfy these conditions. Set `use_mask = False` and re-run: earlier positions can move. The comparison covers the whole decoder path, so it can detect a leak outside attention if the intervention changes an earlier output; it cannot locate the leak or rule out untested ones.

# %% [markdown]
# ## Try it
#
# 1. In Step 5 set `fill = 0.0`. Predict the weight on the padding key for query 0, then run.
# 2. Compute the softmax over the wrong axis (`dim=-2`). Predict which sums equal one.
# 3. Count the multiplications in the score table for sentence lengths 4, 8 and 16 with `d_k = 2`. Predict the ratio between neighbours.
# 4. Use `torch.triu` instead of `torch.tril` and read the rows aloud.
#
# Worked answers follow; each one runs.

# %% [markdown]
# **Answer 1.** Zero is an ordinary score, so the padding key keeps a share of the weight.

# %%
w_zero = scores.masked_fill(~mask, 0.0).softmax(dim=-1)
print("weights of head 0, query 0 with fill 0.0:", [round(x, 4) for x in w_zero[0, 0, 0].tolist()])
print("padding key blocked:", w_zero[0, 0, 0, 3].item() == 0.0)

# %% [markdown]
# **Answer 2.** The columns add to one; the rows do not. All queries then compete for each key.

# %%
wrong = scores.masked_fill(~mask, torch.finfo(scores.dtype).min).softmax(dim=-2)
print("row sums:   ", [round(x, 4) for x in wrong[0, 0].sum(-1).tolist()])
print("column sums:", [round(x, 4) for x in wrong[0, 0].sum(-2).tolist()])

# %% [markdown]
# **Answer 3.** The count is length times length times `d_k`, so doubling the length multiplies it by four.

# %%
previous = None
for n in (4, 8, 16):
    counter = [0]
    vectors = [[1.0, 0.5]] * n
    part2.attention_loops(vectors, vectors, vectors, count=counter)
    ratio = "" if previous is None else f"   ratio to previous: {counter[0] / previous:.0f}"
    print(f"n = {n:2d}: {counter[0]} multiplications (n*n*2 = {n * n * 2}){ratio}")
    previous = counter[0]

# %% [markdown]
# **Answer 4.** The upper triangle lets each position read itself and the future, the opposite of the causal mask.

# %%
upper = torch.triu(torch.ones(3, 3, dtype=torch.bool))
for row_index, row in enumerate(upper.tolist()):
    print(f"position {row_index} may look at positions {[n for n, ok in enumerate(row) if ok]}")
print("equal to the causal mask:", torch.equal(upper, make_causal_mask(3)[0, 0]))
