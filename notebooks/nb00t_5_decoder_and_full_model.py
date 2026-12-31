# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook 0T-5: the decoder and the full model, with editable numbers
#
# Companion to [The Transformer, line by line 5: The decoder and the full model](../tutorial/00_transformer_line_by_line_5_decoder_and_full_model.md).
# The classes come from `code/transformer.py`, the shared tiny model from `code/transformer_lbl/common.py` and the step-by-step helpers from `code/transformer_lbl/part5.py`; nothing is copied. This notebook feeds them numbers you can change.
#
# **What you can tinker with**
# - the whole target sentence, to see `tgt_in`, `tgt_out` and the visibility table change
# - the source sentence (move or add padding) and watch the cross-attention matrix
# - the head and target position of the attention row computed by hand
# - which mask the decoder uses (remove the causal mask, remove the source mask)
# - the position and token of the logit computed by hand
# - the matrix measured against its Xavier bound
# - the model sizes in the parameter count
#
# Run time: a few seconds on a CPU. Nothing is written to disk.

# %%
import dataclasses
import math
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from transformer import (Transformer, make_pad_mask, make_tgt_mask, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
from transformer_lbl import part5

torch.set_printoptions(precision=4, sci_mode=False)
# %matplotlib inline

model = tiny_model()
src, tgt_in, tgt_out = tiny_batch()
print("src    ", src.tolist(), tuple(src.shape))
print("tgt_in ", tgt_in.tolist(), tuple(tgt_in.shape))
print("tgt_out", tgt_out.tolist(), tuple(tgt_out.shape))

# %% [markdown]
# ## 1. The target shifted right
#
# The next cell cuts one whole target sentence into the decoder input and the labels, then prints which positions each prediction may see.
#
# **Say it aloud:** "`whole[:, :-1]`: every row, all columns but the last. `whole[:, 1:]`: every row, all columns but the first."
#
# **Predict first:** for a whole sentence of five tokens, how many prediction tasks are there?

# %%
whole = torch.tensor([[1, 6, 7, 2]])        # <- edit me: begin with 1 (<bos>), end with 2 (<eos>), ids 3..7 between

my_in, my_out = whole[:, :-1], whole[:, 1:]
mask = make_tgt_mask(my_in, 0)              # (B, 1, T, T)
print("decoder input:", my_in.tolist(), "  labels:", my_out.tolist())
print("number of prediction tasks:", my_in.size(1))
for t in range(my_in.size(1)):
    seen = [int(my_in[0, j]) for j in range(my_in.size(1)) if mask[0, 0, t, j]]
    print(f"position {t}: input {int(my_in[0, t])}, may see tokens {seen}, must predict {int(my_out[0, t])}")

# %% [markdown]
# **What to notice.** The label at position `t` is the input token at position `t + 1`. No row of "may see" contains its own label: that is the job of the shift and the mask together.

# %% [markdown]
# ## 2. Sublayer 1: masked self-attention
#
# `part5.unfolded` runs the model's own modules one step at a time and returns every intermediate tensor by name. The next cell prints the decoder's self-attention weights.
#
# **Say it aloud:** "`x = self.sub1(x, lambda y: self.self_attn(y, y, y, tgt_mask))`: x becomes sub-one of x and a function that takes y and returns self-attention of y, y, y and the target mask."
#
# **Predict first:** what is row 0 of the weights, in both heads?

# %%
s = part5.unfolded(model, src, tgt_in)
w_self = s["dec0_self_weights"]             # (B, H, T, T)
print("shape", tuple(w_self.shape), "= (B, H, T, T)")
print(w_self[0])
upper = torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1)
print("largest weight on a future position:", float(w_self[0][:, upper].max()))

# %% [markdown]
# **What to notice.** Everything above the diagonal is zero, and row 0 puts all its weight on position 0, the only position it may see.

# %% [markdown]
# ## 3. Sublayer 2: cross-attention over the source
#
# The query comes from the decoder; the keys and values are `memory`, the encoder output; the mask is the source padding mask.
# Keep at least one real source token. An all-pad source gives all-False mask rows and uniform attention, not zero weights. The tiny model supports at most 16 source positions. The next cell prints the `(T, S)` matrix of each head for a source sentence you choose, and draws it.
#
# **Say it aloud:** "`self.cross_attn(y, memory, memory, src_mask)`: cross-attention with query y, key memory, value memory, and the source mask."
#
# **Predict first:** which columns will be exactly zero for your source sentence?

# %%
my_src = torch.tensor([[3, 5, 4, 0]])       # <- edit me: 2–16 ids in 0..7; include a pad (0) and a real token

s_mine = part5.unfolded(model, my_src, tgt_in)
w_cross = s_mine["dec0_cross_weights"]      # (B, H, T, S)
print("shape", tuple(w_cross.shape), "= (B, H, T, S)")
print(w_cross[0])
pad_cols = (my_src[0] == 0)
print("padded columns:", pad_cols.tolist())
print("every weight on a padded column is exactly 0.0:", bool((w_cross[0][:, :, pad_cols] == 0).all()))
print("row sums:", w_cross[0].sum(-1).tolist())

fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
for h, ax in enumerate(axes):
    ax.imshow(w_cross[0, h], cmap="Blues", vmin=0, vmax=1)
    ax.set_title(f"head {h}")
    ax.set_xlabel("source position (token id)")
    ax.set_ylabel("target position")
    ax.set_xticks(range(my_src.size(1)), [str(int(i)) for i in my_src[0]])
    ax.set_yticks(range(tgt_in.size(1)))
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** Each row has one weight per *source* position and adds to one. The padded column is white in both heads: the test uses `==`, so the zeros are exact.

# %% [markdown]
# ## 4. One cross-attention row by hand
#
# The next cell recomputes one row with plain Python floats: dot products, division by the square root of `d_k`, the mask, the exponentials, the division by their sum.
#
# **Say it aloud:** "softmax of Q K-transpose over root d k: for each key, the dot product with the query, divided by the square root of d k; then e to each score, divided by the sum."
#
# **Predict first:** will the hand row and the model row agree to four decimals?

# %%
head = 0                                    # <- edit me: 0 or 1
t = 1                                       # <- edit me: 0, 1 or 2

lines, hand, model_row = part5.cross_row_by_hand(model, s, head=head, t=t)
print("\n".join(lines))

# %% [markdown]
# **What to notice.** The masked column's exponential is exactly zero, so it adds nothing to the sum. The remaining gap between the two rows comes only from rounding the inputs to four decimals.

# %% [markdown]
# ## 5. Remove a mask and see what leaks
#
# Two interventions. (a) Change the last decoder input token and compare the logits at each position, with and without the causal mask. (b) Replace the encoder output at the padded position with random numbers, with and without the source mask.
#
# **Predict first:** in (a), which positions change when the causal mask is in place?

# %%
use_causal_mask = True                      # <- edit me: False removes the causal mask
use_src_mask = True                         # <- edit me: False gives cross-attention an all-True mask

changed = tgt_in.clone()
changed[0, 2] = 5
tm = None if use_causal_mask else make_pad_mask(tgt_in, 0).expand(-1, -1, 3, -1)
a = part5.unfolded(model, src, tgt_in, tgt_mask=tm)["logits"]
b = part5.unfolded(model, src, changed, tgt_mask=tm)["logits"]
print("(a) largest logit change at positions 0, 1, 2:", (a - b).abs().amax(-1)[0].tolist())

torch.manual_seed(1)
poisoned = s["memory"].clone()
poisoned[0, 3] = torch.randn(4) * 5
cm = None if use_src_mask else torch.ones_like(s["src_mask"])
a = part5.unfolded(model, src, tgt_in, cross_mask=cm)["logits"]
b = part5.unfolded(model, src, tgt_in, cross_mask=cm, memory_override=poisoned)["logits"]
print("(b) largest logit change when memory[3] is replaced:", float((a - b).abs().max()),
      " exactly equal:", torch.equal(a, b))

# %% [markdown]
# **What to notice.** With both masks in place, positions 0 and 1 do not move at all in (a), and (b) is exactly equal. Set either switch to `False` and rerun: the zeros become clearly non-zero.

# %% [markdown]
# ## 6. Weight tying is object identity
#
# The two assignments `self.tgt_embed.lut.weight = self.src_embed.lut.weight` and `self.generator.weight = self.src_embed.lut.weight` make three names refer to one tensor.
#
# **Say it aloud:** "target-embed dot lut dot weight **is** source-embed dot lut dot weight." Say "is", not "is a copy of".
#
# **Predict first:** how many parameters does tying save in the tiny model?

# %%
share = True                                # <- edit me: False builds the untied model

torch.manual_seed(0)
m = Transformer(dataclasses.replace(tiny_config(), share_embeddings=share)).eval()
E = m.src_embed.lut.weight
print("tgt_embed.lut.weight is src_embed.lut.weight:", m.tgt_embed.lut.weight is E)
print("generator.weight     is src_embed.lut.weight:", m.generator.weight is E)
print("distinct ids among the three:", len({id(E), id(m.tgt_embed.lut.weight), id(m.generator.weight)}))
print("parameters:", count_parameters(m))
print("names that contain 'lut' or 'generator':",
      [n for n, _ in m.named_parameters() if "lut" in n or "generator" in n])

# %% [markdown]
# **What to notice.** With sharing, one object, one name in `named_parameters()`, and a smaller count. Without it, three objects. The difference in the count is two tables of `V x D` numbers.

# %% [markdown]
# ## 7. A gradient step through one name changes the others
#
# The next cell computes a cross-entropy loss on the tiny batch, takes one gradient-descent step written through `model.generator.weight`, and reads the result through `model.src_embed`.
#
# **Predict first:** will `src_embed.lut.weight[row]` change, although the step never names it?

# %%
row = 6                                     # <- edit me: 0..7
lr = 0.1                                    # <- edit me

m = tiny_model()
loss = F.cross_entropy(m(src, tgt_in).view(-1, 8), tgt_out.view(-1))
loss.backward()
before = m.src_embed.lut.weight[row].detach().clone()
with torch.no_grad():
    m.generator.weight -= lr * m.generator.weight.grad
print("loss:", float(loss.detach()))
print("src_embed row before:", before.tolist())
print("src_embed row after :", m.src_embed.lut.weight[row].detach().tolist())
print("tgt_embed row after :", m.tgt_embed.lut.weight[row].detach().tolist())

# %% [markdown]
# **What to notice.** The row changed, and both embedding names show the same new numbers. Nothing was synchronised: there is one table.

# %% [markdown]
# ## 8. A logit is a dot product with an embedding row
#
# With tying, the logit of token `v` at position `t` is the decoder output at `t` dotted with row `v` of the embedding table.
#
# **Say it aloud:** "logit t v equals d t dot E v: multiply entry by entry and add."
#
# **Predict first:** how many multiplications does one logit need here?

# %%
t = 0                                       # <- edit me: 0, 1 or 2
v = 6                                       # <- edit me: 0..7

lines, hand_logit = part5.logit_by_hand(model, s, t=t, v=v)
print("\n".join(lines))

# %% [markdown]
# **What to notice.** One multiplication per model dimension, then a sum. The generator has no bias, so nothing else is added.

# %% [markdown]
# ## 9. Xavier (Glorot) uniform: the bound, measured
#
# `nn.init.xavier_uniform_` draws from a uniform distribution between minus `a` and plus `a`, with `a` equal to the square root of six over fan-in plus fan-out.
#
# **Say it aloud:** "a equals root of six over n-in plus n-out."
#
# **Predict first:** is the bound of an `(8, 4)` matrix larger or smaller than that of a `(4, 4)` matrix?

# %%
name = "decoder.layers.0.cross_attn.w_q.weight"   # <- edit me: any matrix name printed below

twin = part5.untied_twin()                  # the model one line before tying: three separate (V, D) matrices
params = dict(twin.named_parameters())
print("matrices:", [n for n, p in params.items() if p.dim() > 1])
w = params[name].detach()
fan_out, fan_in = w.shape
bound = math.sqrt(6 / (fan_in + fan_out))
print(f"\n{name}: shape {tuple(w.shape)}, bound sqrt(6/{fan_in + fan_out}) = {bound:.4f}, largest |w| = {float(w.abs().max()):.4f}")
print("every entry inside the bound:", bool((w.abs() <= bound).all()))

# %% [markdown]
# **What to notice.** Try `src_embed.lut.weight`: it is *not* inside the bound, because embeddings get a normal distribution, not Xavier. Then try `generator.weight` in this untied twin: it is inside.

# %% [markdown]
# ## 10. Initialise first, tie second
#
# `_init_weights()` runs before the tying assignments. The next cell compares the tied model's output layer with the untied twin's three matrices.
#
# **Predict first:** after tying, is `generator.weight` an Xavier draw?

# %%
tied = tiny_model()
xavier_bound = math.sqrt(6 / (4 + 8))
print("Xavier bound for an (8, 4) matrix:", round(xavier_bound, 4))
print("twin generator.weight, largest |w|:", round(float(twin.generator.weight.detach().abs().max()), 4))
print("tied generator.weight, largest |w|:", round(float(tied.generator.weight.detach().abs().max()), 4))
print("tied generator equals the twin's src_embed table:", torch.equal(tied.generator.weight, twin.src_embed.lut.weight))
print("tied generator equals the twin's generator      :", torch.equal(tied.generator.weight, twin.generator.weight))

# %% [markdown]
# **What to notice.** The tied output layer holds the matrix that was drawn for `src_embed`. The Xavier draw made for the generator was discarded by the assignment.

# %% [markdown]
# ## 11. `forward`, unfolded, equals `forward`
#
# The next cell rebuilds the forward pass from the model's own parts, prints each shape, and compares with `model(src, tgt_in)` using `torch.equal`.
# This checks the same shape and exactly equal numerical entries, without a tolerance. It does not compare storage bits: signed zeros and equal values of different data types can compare equal.
#
# **Say it aloud:** "`self.generator(self.decode(tgt, memory, src_mask, tgt_mask))`: the generator of the decode of target, memory, source mask and target mask."
#
# **Predict first:** at which single step do `S` and `T` both appear in one shape?

# %%
enc, dec = model.encoder.layers[0], model.decoder.layers[0]
with torch.no_grad():
    src_mask = make_pad_mask(src, 0);                                  print("src_mask", tuple(src_mask.shape))
    tgt_mask = make_tgt_mask(tgt_in, 0);                               print("tgt_mask", tuple(tgt_mask.shape))
    x = model.pos_enc(model.src_embed(src));                           print("source embedded", tuple(x.shape))
    x = enc.sub1.norm(x + enc.self_attn(x, x, x, src_mask));           print("encoder sub1", tuple(x.shape))
    memory = enc.sub2.norm(x + enc.ffn(x));                            print("memory", tuple(memory.shape))
    y = model.pos_enc(model.tgt_embed(tgt_in));                        print("target embedded", tuple(y.shape))
    y = dec.sub1.norm(y + dec.self_attn(y, y, y, tgt_mask));           print("decoder sub1", tuple(y.shape))
    y = dec.sub2.norm(y + dec.cross_attn(y, memory, memory, src_mask)); print("decoder sub2", tuple(y.shape),
                                                                             " cross weights", tuple(dec.cross_attn.attn.shape))
    y = dec.sub3.norm(y + dec.ffn(y));                                 print("decoder sub3", tuple(y.shape))
    logits = model.generator(y);                                       print("logits", tuple(logits.shape))
    print("equal to model(src, tgt_in), exactly:", torch.equal(logits, model(src, tgt_in)))

# %% [markdown]
# **What to notice.** `S` and `T` meet only inside the cross-attention weights. The model dimension stays the same from the embeddings to the decoder output, and the last step exchanges it for the vocabulary size.

# %% [markdown]
# ## 12. From logits to a prediction
#
# `forward` returns logits. The next cell applies the softmax to one position by hand and reads off the untrained model's prediction.
#
# **Predict first:** the model is untrained; how close to uniform should the probabilities be?

# %%
t = 0                                       # <- edit me: 0, 1 or 2

print("row sums of the logits:", logits[0].sum(-1).tolist())
lines, probs = part5.softmax_by_hand(logits, t=t)
print("\n".join(lines))
best = max(range(len(probs)), key=lambda i: probs[i])
print(f"\nmost probable token at position {t}: {best} with probability {probs[best]:.4f}")
print(f"label: {int(tgt_out[0, t])} with probability {probs[int(tgt_out[0, t])]:.4f};  uniform would be {1 / len(probs):.4f}")

# %% [markdown]
# **What to notice.** The rows of the logits do not add to one; the probabilities do. The softmax, the loss and the shift are not in `forward`; the lesson's section 5.12 says where each lives.

# %% [markdown]
# ## 13. The parameter count, by arithmetic and by PyTorch
#
# **Predict first:** if you double `d_ff`, which rows change?

# %%
V, D, d_ff, n_layers = 8, 4, 8, 1           # <- edit me (D must be divisible by the 2 heads)

cfg = dataclasses.replace(tiny_config(), src_vocab=V, tgt_vocab=V, d_model=D, d_ff=d_ff, n_layers=n_layers)
m = Transformer(cfg)
attention = 4 * (D * D + D)
ffn = (D * d_ff + d_ff) + (d_ff * D + D)
norm = 2 * D
by_hand = V * D + n_layers * (attention + ffn + 2 * norm) + n_layers * (2 * attention + ffn + 3 * norm)
print("shared table      V x D                     =", V * D)
print("one attention     4 x (D x D + D)           =", attention)
print("one feed-forward  (D x d_ff + d_ff) + (d_ff x D + D) =", ffn)
print("one LayerNorm     2 x D                     =", norm)
print("encoder layer     attention + ffn + 2 norms =", attention + ffn + 2 * norm)
print("decoder layer     2 attentions + ffn + 3 norms =", 2 * attention + ffn + 3 * norm)
print("total by hand:", by_hand, "  count_parameters:", count_parameters(m), "  equal:", by_hand == count_parameters(m))

# %% [markdown]
# **What to notice.** The total by arithmetic equals PyTorch's count, and the shared table appears once.

# %% [markdown]
# ## Try it
#
# Four exercises. For each one: change the value, write your prediction, rerun, then read the worked answer cell.
#
# **Try it 1.** In section 3 set `my_src = torch.tensor([[3, 0, 0, 0]])`. Predict the whole cross-attention matrix before you run.

# %%
# Worked answer 1: only one real source position, so every row puts all its weight there.
w1 = part5.unfolded(model, torch.tensor([[3, 0, 0, 0]]), tgt_in)["dec0_cross_weights"]
print(w1[0])
print("column 0 is exactly 1 everywhere:", bool((w1[0][:, :, 0] == 1).all()))

# %% [markdown]
# **Try it 2.** Skip the decoder's sublayer 2 and feed two different source sentences. Predict the largest difference between the two sets of logits.

# %%
# Worked answer 2: without cross-attention the decoder never reads the source, so the logits are identical.
a = part5.unfolded(model, torch.tensor([[3, 5, 4, 0]]), tgt_in, skip_cross=True)["logits"]
b = part5.unfolded(model, torch.tensor([[7, 6, 3, 4]]), tgt_in, skip_cross=True)["logits"]
print("largest difference with sublayer 2 skipped:", float((a - b).abs().max()), " exactly equal:", torch.equal(a, b))
a = part5.unfolded(model, torch.tensor([[3, 5, 4, 0]]), tgt_in)["logits"]
b = part5.unfolded(model, torch.tensor([[7, 6, 3, 4]]), tgt_in)["logits"]
print("largest difference with the layer as written:", float((a - b).abs().max()))

# %% [markdown]
# **Try it 3.** Build a tied model with `src_vocab=8, tgt_vocab=10`. Predict the error type and message.

# %%
# Worked answer 3: the assertion on the shared vocabulary stops the build.
try:
    Transformer(dataclasses.replace(tiny_config(), tgt_vocab=10))
except AssertionError as e:
    print("AssertionError:", e)

# %% [markdown]
# **Try it 4.** Pass the whole target `[1, 6, 7, 2]` to `forward` instead of `tgt_in`. Predict the shape of the result and whether its first three positions equal the usual logits.

# %%
# Worked answer 4: four inputs give four predictions; the causal mask keeps the first three unchanged.
with torch.no_grad():
    unshifted = model(src, torch.tensor([[1, 6, 7, 2]]))
print("shape:", tuple(unshifted.shape), " labels have shape:", tuple(tgt_out.shape))
print("first three positions equal model(src, tgt_in):", torch.equal(unshifted[:, :3], logits))
