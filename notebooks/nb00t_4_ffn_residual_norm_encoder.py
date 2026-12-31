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
# # Notebook 00t-4: feed-forward, residual, normalisation and the encoder, with editable numbers
#
# Companion to [The Transformer, line by line 4](../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md).
# The classes come from `code/transformer.py` (lines 110 to 175) and the helpers from
# `code/transformer_lbl/part4.py` and `common.py`; nothing is copied. The model is the section's
# shared tiny model: `d_model` 4, `d_ff` 8, 2 heads, 1 layer, post-LN, dropout 0.
#
# **What you can tinker with**
# - which position goes through the feed-forward network by hand (`POSITION`)
# - a vector of your own for layer normalisation, its `eps`, and a scale factor
# - the stand-in sublayer and input for the post-LN and pre-LN branches
# - the depth and seed of the stack whose activation scale is measured (plotted)
# - the seeds and depth of the gradient-norm comparison (plotted)
# - the permutation used in the equivariance test
#
# Every number in the "What to notice" cells is printed by the cell above it; edit a value marked
# `# <- edit me` and rerun from that cell. Run time: a few seconds on a CPU. Nothing is written to disk.

# %%
import sys
sys.path.insert(0, "../code/transformer_lbl")
sys.path.insert(0, "../code")
sys.path.insert(0, ".")

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

import common
import part4
from transformer import Encoder, EncoderLayer, PositionwiseFeedForward, SublayerConnection, make_pad_mask

torch.set_printoptions(precision=4, sci_mode=False)
# %matplotlib inline

t = part4.trace()            # every intermediate tensor of the tiny encoder layer
print("tensors in the trace:", [k for k in t if k not in ("model", "layer")])
print("x0 (the layer's input), shape", tuple(t["x0"].shape))
print(t["x0"])

# %% [markdown]
# **What to notice.** `x0` has shape `(B, S, D)`: one sentence, four positions, four numbers per position.
# The names in the trace are the lesson's: `a` is the attention output, `s1 = x0 + a`, `x1` the first
# sublayer's output, `h_pre` and `h` the hidden vector before and after ReLU, `f` the feed-forward output,
# `s2 = x1 + f`, `x2` the layer's output.

# %% [markdown]
# ## 1. One position through the feed-forward network
#
# The cell takes one position of `x1` and computes `w_2(relu(w_1(x)))` twice: with plain Python loops
# (`part4.ffn_by_hand`) and with the module.
#
# **Say it aloud:** "return w two of dropout of relu of w one of x".
#
# **Predict first:** the hidden vector has eight numbers. Roughly how many will the ReLU set to zero?

# %%
POSITION = 0          # <- edit me: 0, 1, 2 or 3

ffn = t["layer"].ffn
x = t["x1"][0, POSITION]
pre, hid, out = part4.ffn_by_hand(x, ffn.w_1.weight.detach(), ffn.w_1.bias.detach(),
                                  ffn.w_2.weight.detach(), ffn.w_2.bias.detach())
print("input x          :", [round(float(v), 4) for v in x])
print("pre  = x W1 + b1 :", [round(v, 4) for v in pre])
print("hid  = max(0,pre):", [round(v, 4) for v in hid])
print("units switched off by ReLU:", [j for j, v in enumerate(hid) if v == 0.0])
print("out by hand      :", [round(v, 4) for v in out])
print("out by the module:", [round(float(v), 4) for v in t["f"][0, POSITION]])
print("agree to 1e-6    :", torch.allclose(torch.tensor(out), t["f"][0, POSITION], atol=1e-6))

# %% [markdown]
# **What to notice.** The printed list of switched-off units changes when you change `POSITION`: the same
# weights, a different input, a different set of active units. That is what "non-linear" means in practice.

# %% [markdown]
# ## 2. Position-wise: wreck the neighbours
#
# The cell overwrites every position except one with a number of your choice and checks that the kept
# position's output does not move.
#
# **Predict first:** will the kept position's output change when its neighbours become 100?

# %%
KEEP = 0              # <- edit me: the position to keep
JUNK = 100.0          # <- edit me: what the other positions are overwritten with

with torch.no_grad():
    whole = ffn(t["x1"])
    wrecked = t["x1"].clone()
    for p in range(4):
        if p != KEEP:
            wrecked[0, p] = JUNK
    after = ffn(wrecked)
print("before:", whole[0, KEEP])
print("after :", after[0, KEEP])
print("kept position unchanged to 1e-6:", torch.allclose(whole[0, KEEP], after[0, KEEP], atol=1e-6))

# %% [markdown]
# **What to notice.** The printed check is `True` for any `JUNK`: the feed-forward network never looks at
# another position. Attention (Part 3) is the only place where positions exchange information.

# %% [markdown]
# ## 3. Without ReLU, two linear layers are one
#
# The cell builds the single matrix `M = w_2.weight @ w_1.weight` and bias `c`, and compares `x M^T + c`
# with the two-layer computation, with and without the ReLU.
#
# **Say it aloud:** "x W one W two plus b one W two plus b two".
#
# **Predict first:** which of the two differences printed below will be zero to rounding?

# %%
with torch.no_grad():
    x1 = t["x1"][0]
    M = ffn.w_2.weight @ ffn.w_1.weight
    c = ffn.w_2.weight @ ffn.w_1.bias + ffn.w_2.bias
    one_layer = x1 @ M.T + c
    diff_no_relu = (ffn.w_2(ffn.w_1(x1)) - one_layer).abs().max().item()
    diff_relu = (ffn(x1) - one_layer).abs().max().item()
print("M has shape", tuple(M.shape), "whatever d_ff is")
print(f"largest difference without ReLU: {diff_no_relu:.2e}")
print(f"largest difference with ReLU:    {diff_relu:.4f}")

# %% [markdown]
# **What to notice.** Without the ReLU the difference is rounding only; with it the difference is the
# second printed number. The hidden width buys nothing unless something non-linear sits in the middle.

# %% [markdown]
# ## 4. Layer normalisation by hand, on your vector
#
# The cell normalises a vector step by step (`part4.layer_norm_by_hand`) and compares with `nn.LayerNorm`.
#
# **Say it aloud:** "v minus mu, over the square root of sigma squared plus epsilon".
#
# **Predict first:** if you multiply the vector by `SCALE`, how does the result change?

# %%
V = [1.0, 2.0, 3.0, 6.0]      # <- edit me: any four numbers
SCALE = 10.0                  # <- edit me
EPS = 1e-5                    # <- edit me

r = part4.layer_norm_by_hand(V, eps=EPS)
print(f"mean {r['mean']:.4f}   variance (divide by {len(V)}) {r['var']:.4f}   sqrt(var + eps) {r['std']:.4f}")
print("by hand     :", [round(v, 4) for v in r["y"]])
ln = nn.LayerNorm(len(V), eps=EPS)
with torch.no_grad():
    print("nn.LayerNorm:", ln(torch.tensor([V]))[0])
    scaled = ln(torch.tensor([V]) * SCALE)[0]
    print(f"after multiplying the input by {SCALE}:", scaled)
    print("same to 1e-4:", torch.allclose(scaled, ln(torch.tensor([V]))[0], atol=1e-4))
    print("a constant vector:", ln(torch.full((1, len(V)), 5.0))[0])

# %% [markdown]
# **What to notice.** The hand result and the module agree. Positive rescaling approximately preserves the
# output only when both variances dominate `EPS`; the printed check tests the chosen input and tolerance.
# Try `SCALE = 0.001` or `EPS = 1.0` to see the limit. A constant vector gives zeros because `EPS` keeps
# division defined. A negative scale reverses the signs before gain and bias.

# %% [markdown]
# ## 5. Layer norm uses rows, batch norm uses columns
#
# The cell changes ONE example of a small batch and looks at what happens to example 0 under each normalisation.
#
# **Predict first:** which of the two will change example 0's output?

# %%
X = torch.tensor([[1.0, 2.0, 3.0, 6.0],
                  [0.0, 4.0, 4.0, 0.0],
                  [5.0, 0.0, -1.0, 2.0]])          # <- edit me: 3 examples, 4 features
NEW_ROW_2 = [50.0, -20.0, 7.0, 9.0]               # <- edit me

X2 = X.clone()
X2[2] = torch.tensor(NEW_ROW_2)
with torch.no_grad():
    ln4 = nn.LayerNorm(4)
    print("LayerNorm, example 0 before:", ln4(X)[0])
    print("LayerNorm, example 0 after :", ln4(X2)[0])
    print("BatchNorm, example 0 before:", nn.BatchNorm1d(4).train()(X)[0])
    print("BatchNorm, example 0 after :", nn.BatchNorm1d(4).train()(X2)[0])

# %% [markdown]
# **What to notice.** The two LayerNorm lines are equal; the two BatchNorm lines are not. A sentence's
# layer-normalised vectors do not depend on what else is in the batch.

# %% [markdown]
# ## 6. The two branches of `SublayerConnection`
#
# The cell runs the paper's post-LN branch (line 143) and the pre-LN branch (line 142) on your vector with
# a stand-in sublayer.
#
# **Say it aloud:** post-LN, "norm of x plus dropout of sublayer of x"; pre-LN, "x plus dropout of sublayer of norm of x".
#
# **Predict first:** which branch ends with LayerNorm? At gain 1 and bias 0, what happens to its variance
# when the vector entering that norm is constant, or its variance is small compared with epsilon?

# %%
X_IN = torch.tensor([[1.0, 2.0, 3.0, 6.0]])       # <- edit me


def sublayer(y):                                  # <- edit me: any function that keeps the shape
    return 2 * y


post = SublayerConnection(4, dropout=0.0, pre_norm=False)
pre_ln = SublayerConnection(4, dropout=0.0, pre_norm=True)
with torch.no_grad():
    y_post, y_pre = post(X_IN, sublayer), pre_ln(X_IN, sublayer)
print("post-LN:", y_post[0], f" mean {y_post.mean():.4f}  variance {y_post.var(unbiased=False):.4f}")
print("pre-LN :", y_pre[0], f" mean {y_pre.mean():.4f}  variance {y_pre.var(unbiased=False):.4f}")

# %% [markdown]
# **What to notice.** The post-LN branch always ends with LayerNorm, but unit variance is only an approximation
# when the variance entering the norm dominates epsilon and gain/bias remain 1/0. Try `return -y`: the sum
# becomes zero and so does its variance. The pre-LN output keeps the un-normalised `x` on its skip path.

# %% [markdown]
# ## 7. One entry through the whole layer
#
# The cell follows entry `[0, POS, FEATURE]` through residual, norm, feed-forward, residual, norm, using
# plain Python for the two normalisations, and compares with `model.encode`.
#
# **Predict first:** how many of position `POS`'s four features are needed to compute one output feature?

# %%
POS, FEATURE = 0, 0           # <- edit me

s1 = [float(a + b) for a, b in zip(t["x0"][0, POS], t["a"][0, POS])]
n1 = part4.layer_norm_by_hand(s1)
_, _, f_hand = part4.ffn_by_hand(n1["y"], ffn.w_1.weight.detach(), ffn.w_1.bias.detach(),
                                 ffn.w_2.weight.detach(), ffn.w_2.bias.detach())
s2 = [a + b for a, b in zip(n1["y"], f_hand)]
n2 = part4.layer_norm_by_hand(s2)
print(f"x0 {float(t['x0'][0, POS, FEATURE]):.4f} + attention {float(t['a'][0, POS, FEATURE]):.4f} = {s1[FEATURE]:.4f}")
print(f"norm 1 (mean {n1['mean']:.4f}, var {n1['var']:.4f}) -> {n1['y'][FEATURE]:.4f}")
print(f"+ feed-forward {f_hand[FEATURE]:.4f} = {s2[FEATURE]:.4f}")
print(f"norm 2 (mean {n2['mean']:.4f}, var {n2['var']:.4f}) -> {n2['y'][FEATURE]:.4f}")
print(f"model.encode(...)[0, {POS}, {FEATURE}] = {float(t['memory'][0, POS, FEATURE]):.4f}")

# %% [markdown]
# **What to notice.** The last two printed numbers agree. Each mean and variance used all four features of
# the position, so one output feature depends on all four.

# %% [markdown]
# ## 8. Activation scale through a deep stack, with and without normalisation
#
# The cell measures the root mean square of the activations after each layer of a deeper, wider post-LN
# encoder (`part4.scale_through_stack`), then again with every `SublayerConnection.norm` replaced by an identity.
#
# **Predict first:** without normalisation, is the last value about the same as the first, ten times larger,
# or hundreds of times larger?

# %%
DEPTH = 12            # <- edit me
SEED = 0              # <- edit me

with_norm = part4.scale_through_stack(SEED, DEPTH, with_norm=True)
without = part4.scale_through_stack(SEED, DEPTH, with_norm=False)
print("with LayerNorm:", [round(v, 3) for v in with_norm])
print("without       :", [round(v, 3) for v in without])
print(f"ratio last/first without normalisation: {without[-1] / without[0]:.1f}")

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(range(DEPTH + 1), with_norm, marker="o", label="with LayerNorm")
ax.plot(range(DEPTH + 1), without, marker="s", label="x + Sublayer(x) only")
ax.set_yscale("log")
ax.set_xlabel("layers passed")
ax.set_ylabel("RMS of activations (log scale)")
ax.set_title("Activation scale at initialisation")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** With normalisation the curve is flat after the first layer; without it the curve is a
# rising line on a log axis, which means the scale multiplies at each layer. The printed ratio is the size of
# the effect for your depth and seed.

# %% [markdown]
# ## 9. Gradient norms at initialisation, post-LN against pre-LN
#
# The cell measures the norm of the gradient of the loss with respect to each layer's `ffn.w_2.weight`
# (`part4.grad_norms`) for both variants and several seeds, and plots the decoder stack.
#
# **Predict first:** in which variant does the gradient grow from the first layer to the last?

# %%
SEEDS = [0, 1, 2]     # <- edit me
N_LAYERS = 6          # <- edit me

fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for ax, stack in zip(axes, ("decoder", "encoder")):
    for pre, style in ((False, "o-"), (True, "s--")):
        for seed in SEEDS:
            g = part4.grad_norms(seed, pre, N_LAYERS)[stack]
            ax.plot(range(1, N_LAYERS + 1), g, style, color="C1" if pre else "C0", alpha=0.7,
                    label=("pre-LN" if pre else "post-LN") if seed == SEEDS[0] else None)
            print(f"{stack:<8} {'pre-LN ' if pre else 'post-LN'} seed {seed}: last/first = {g[-1] / g[0]:.2f}")
    ax.set_title(f"{stack} stack")
    ax.set_xlabel("layer")
    ax.legend()
axes[0].set_ylabel("gradient norm of ffn.w_2.weight")
plt.show()

# %% [markdown]
# **What to notice.** Read the printed `last/first` ratios: in the decoder the post-LN ratios are well above
# 1 and the pre-LN ratios below 1; in the encoder the two variants are closer together. One seed is not
# enough to see this reliably, which is why the cell loops over `SEEDS`.

# %% [markdown]
# ## 10. `nn.ModuleList` against a plain list, and what `copy.deepcopy` does
#
# The cell builds the same two layers in a plain Python list and in an `nn.ModuleList`, counts the
# parameters PyTorch can find, then compares "copy one layer twice" with "build a new layer each time".
#
# **Predict first:** how many parameters will PyTorch find in the plain-list version?

# %%
class WithList(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(4, 4) for _ in range(2)]


class WithModuleList(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(2)])


for cls in (WithList, WithModuleList):
    print(f"{cls.__name__:<15} parameters found: {sum(p.numel() for p in cls().parameters())}")

cfg = common.tiny_config()
torch.manual_seed(0)
one = EncoderLayer(cfg)
clones = [copy.deepcopy(one) for _ in range(2)]
print("deep copies of ONE layer start equal:   ",
      torch.equal(clones[0].ffn.w_1.weight, clones[1].ffn.w_1.weight))
cfg.n_layers = 2
enc = Encoder(cfg)
print("layers built as in lines 165-166 equal: ",
      torch.equal(enc.layers[0].ffn.w_1.weight, enc.layers[1].ffn.w_1.weight))

# %% [markdown]
# **What to notice.** The plain list hides every parameter from PyTorch. Deep copies of one layer start with
# equal weights; the file's own line builds a fresh layer per repetition, so its layers start different.

# %% [markdown]
# ## 11. Permutation equivariance without positions
#
# The cell reorders the source tokens with your permutation and compares "encode, then reorder" with
# "reorder, then encode", once without the positional encoding and once with it.
#
# **Predict first:** in which case is the difference zero to rounding?

# %%
PERM = (2, 0, 3, 1)   # <- edit me: any ordering of 0, 1, 2, 3

e = part4.equivariance_errors(seed=0, perm=PERM)
print(f"without positions: largest difference {e['no_positions']:.2e}")
print(f"with positions   : largest difference {e['with_positions']:.4f}")

# %% [markdown]
# **What to notice.** Without positions the outputs are the same vectors in the new order; with positions
# they are different vectors. Try `PERM = (0, 1, 2, 3)`, the permutation that moves nothing: both differences
# are then zero, as they must be.

# %% [markdown]
# ## Try it
#
# 1. **Change the position.** Set `POSITION = 1` in section 1. Predict whether the same hidden units switch off, then rerun.
# 2. **A wider hidden layer.** Count the parameters of a feed-forward network with `d_model = 4`, `d_ff = 32` by the
#    formula `2*D*d_ff + d_ff + D`, then check.
# 3. **A sublayer that returns zeros.** What does each branch of `SublayerConnection` return for `x = [1, 2, 3, 6]`?
# 4. **The mask must move with the tokens.** Reuse the original mask for the permuted tokens and see equivariance fail.
#
# Worked answers follow; each one runs.

# %%
# Answer 1: the switched-off units for every position.
for p in range(4):
    _, hid_p, _ = part4.ffn_by_hand(t["x1"][0, p], ffn.w_1.weight.detach(), ffn.w_1.bias.detach(),
                                    ffn.w_2.weight.detach(), ffn.w_2.bias.detach())
    print(f"position {p}: units switched off {[j for j, v in enumerate(hid_p) if v == 0.0]}")

# %%
# Answer 2: formula against PyTorch.
D_, DFF_ = 4, 32
print("formula:", part4.ffn_count(D_, DFF_), "=", f"2*{D_}*{DFF_} + {DFF_} + {D_}")
print("counted:", sum(p.numel() for p in PositionwiseFeedForward(D_, DFF_).parameters()))

# %%
# Answer 3: a sublayer that returns zeros.
x_in = torch.tensor([[1.0, 2.0, 3.0, 6.0]])
with torch.no_grad():
    print("post-LN:", post(x_in, torch.zeros_like)[0], " = norm(x): the layer still normalises")
    print("pre-LN :", pre_ln(x_in, torch.zeros_like)[0], " = x itself: the layer is the identity")

# %%
# Answer 4: a mask that is not permuted with the tokens.
model = t["model"]
src = t["src"]
perm = [2, 0, 3, 1]
with torch.no_grad():
    y = model.encoder(model.src_embed(src), make_pad_mask(src))
    good = model.encoder(model.src_embed(src[:, perm]), make_pad_mask(src[:, perm]))
    bad = model.encoder(model.src_embed(src[:, perm]), make_pad_mask(src))
print(f"mask recomputed from the permuted tokens: largest difference {(good - y[:, perm]).abs().max():.2e}")
print(f"original mask reused:                     largest difference {(bad - y[:, perm]).abs().max():.4f}")

# %% [markdown]
# **What to notice in the answers.** The switched-off units differ by position (answer 1); the formula and
# PyTorch agree (answer 2); with a zero sublayer pre-LN is exactly the identity while post-LN still
# normalises (answer 3); and the padding mask is part of the input, so it must be reordered with the tokens
# (answer 4). Back to the lesson: [Part 4](../tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md).
