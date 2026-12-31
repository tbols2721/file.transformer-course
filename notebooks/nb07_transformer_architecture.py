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
# # Notebook 7: The Transformer architecture, one shape at a time
#
# Companion to [Chapter 7: The Transformer architecture, walked through the paper](../tutorial/07_transformer_architecture.md).
# Every class and function comes from `code/transformer.py` (`Transformer`, `TransformerConfig`, `make_pad_mask`,
# `make_causal_mask`, `make_tgt_mask`, `count_parameters`). This notebook copies none of them. It builds a tiny
# model, pushes one batch through it, and prints the shape of the data after every step.
#
# **What you can tinker with** (look for `# <- edit me`)
# - the architecture: `D_MODEL`, `N_HEADS`, `N_LAYERS`, `D_FF`, `VOCAB`
# - the batch: the token ids of two source sentences and two target sentences, including where the padding is
# - one encoder layer, executed line by line (project, split into heads, score, mask, softmax, merge, add & norm)
# - the full trip of §7.8: the shape after every sub-layer of every layer
# - the padding mask and the causal mask as heatmaps, and the attention weights they produce
# - the parameter count of §7.9, per component, against a formula you can evaluate for any configuration
#
# **Run time:** about 5 seconds on a 4-thread laptop CPU. Everything stays on the CPU: the model is tiny, and the
# one large model (the paper's base configuration) is only built and counted, never run.
#
# **How to read this notebook.** Each code cell has a text cell before it that says what the cell does, a
# *Say it aloud* line (the key expression in words you could speak), and a *Predict first* prompt. Write your
# prediction down before you run the cell. After the cell, *What to notice* points at the result.

# %% [markdown]
# ## 0. Set up
#
# This cell imports PyTorch and the chapter's code file. `sys.path.insert(0, "../code")` tells Python to look in
# the `code/` folder when it sees `from transformer import ...`. We fix the random seed so that every run prints
# the same numbers. `torch.set_grad_enabled(False)` tells PyTorch not to keep the bookkeeping it needs for training;
# this notebook only runs the model forward.
#
# *Say it aloud:* "From the file `transformer.py`, import the class `Transformer` and its helpers."

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")
import math
import time

import matplotlib.pyplot as plt
import torch

from transformer import (Transformer, TransformerConfig, count_parameters, make_causal_mask,
                         make_pad_mask, make_tgt_mask, scaled_dot_product_attention)

torch.set_num_threads(4)
torch.manual_seed(0)
torch.set_grad_enabled(False)          # we only look at shapes and values here; no training, so no gradients
torch.set_printoptions(precision=3, sci_mode=False, linewidth=120)
T_START = time.time()
# %matplotlib inline
print("torch", torch.__version__, "| device: cpu")

# %% [markdown]
# ## 1. The hyperparameters (§7.2), shrunk
#
# The paper's base model uses `d_model = 512`, 8 heads, 6 layers and `d_ff = 2048`. Those numbers are too big to
# print. We keep the same *structure* and shrink every number. A `TransformerConfig` is a small record that holds
# the numbers; `Transformer(cfg)` builds the network from it.
#
# - `D_MODEL`: the length of the vector that represents one token, everywhere between sub-layers.
# - `N_HEADS`: how many attention heads share that vector. Each head works with `D_MODEL / N_HEADS` numbers.
# - `N_LAYERS`: how many encoder layers, and also how many decoder layers.
# - `D_FF`: the inner width of the feed-forward network.
# - `VOCAB`: how many different token ids exist. Id 0 is reserved for padding.
#
# *Say it aloud:* "`d_k` equals `d_model` divided by the number of heads."
#
# *Predict first:* with `D_MODEL = 16` and `N_HEADS = 4`, how many numbers does one head work with?

# %%
D_MODEL, N_HEADS, N_LAYERS, D_FF, VOCAB = 16, 4, 2, 32, 20      # <- edit me (D_MODEL divisible by N_HEADS)
PAD = 0                                                         # the id that means "no token here"


def new_model(**overrides):
    """Build a fresh tiny Transformer. dropout=0 so that every run is exactly repeatable."""
    torch.manual_seed(0)
    kw = dict(src_vocab=VOCAB, tgt_vocab=VOCAB, d_model=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS,
              d_ff=D_FF, dropout=0.0, max_len=64, pad_idx=PAD)
    kw.update(overrides)
    return Transformer(TransformerConfig(**kw)).eval()


model = new_model()
D_K = D_MODEL // N_HEADS
print(f"d_model = {D_MODEL}, heads = {N_HEADS}, d_k = d_model / heads = {D_K}")
print(f"layers  = {N_LAYERS} encoder + {N_LAYERS} decoder, d_ff = {D_FF}, vocabulary = {VOCAB}")
print(f"parameters: {count_parameters(model):,}")

# %% [markdown]
# **What to notice.** The printed `d_k` answers the prediction. The whole model has only a few thousand
# parameters, so we can look inside it. Nothing about the structure differs from the paper's model.

# %% [markdown]
# ## 2. One batch of token ids
#
# A *batch* is several sentences stacked into one table of whole numbers. Row = sentence, column = position.
# Sentences have different lengths, but a table needs equal rows, so the short one is filled up with `PAD` (0).
#
# `src` is what the encoder reads. `tgt` is what the decoder reads: the target sentence *shifted right*, which
# means it starts with a begin-of-sentence id (here 1).
#
# *Say it aloud:* "`src` has shape B by S: B sentences, S positions each."
#
# *Predict first:* what are `B`, `S` and `T` for the tensors below?

# %%
src = torch.tensor([[5, 7, 9, 11, 13, 4],
                    [6, 8, 10, 0, 0, 0]])        # <- edit me: sentence 2 has 3 real tokens and 3 PAD
tgt = torch.tensor([[1, 12, 14, 3, 15],
                    [1, 16, 17, 0, 0]])          # <- edit me: starts with 1 (BOS); sentence 2 is padded
assert int(src.max()) < VOCAB and int(tgt.max()) < VOCAB, "every id must be smaller than VOCAB"
B, S = src.shape
T = tgt.shape[1]
print("src shape", tuple(src.shape), "= (B, S)   tgt shape", tuple(tgt.shape), "= (B, T)")
print(f"B = {B} sentences, S = {S} source positions, T = {T} target positions")
print("real (non-PAD) source tokens per sentence:", (src != PAD).sum(dim=1).tolist())

# %% [markdown]
# **What to notice.** The data is still only whole numbers. No vector exists yet. `S` and `T` are different on
# purpose: the source and the target of a translation rarely have the same length.

# %% [markdown]
# ## 3. Step 1 and 2: embedding, scaling, positional encoding (§7.3, §7.4)
#
# Three things happen to the ids before the first layer:
#
# 1. **Look up.** Each id selects one row of the embedding table. The table has `VOCAB` rows and `D_MODEL` columns.
# 2. **Scale.** The row is multiplied by `sqrt(D_MODEL)` (the paper's §3.4).
# 3. **Add position.** A fixed vector that depends only on the position (not on the token) is added.
#
# *Say it aloud:* "x equals the embedding of the token times the square root of d-model, plus the positional
# encoding of its position."
#
# *Predict first:* the ids have shape `(B, S)`. What shape does `x` have after the look-up?

# %%
table = model.src_embed.lut.weight                       # the embedding table, (VOCAB, D_MODEL)
looked_up = model.src_embed.lut(src)                     # pick rows: (B, S) -> (B, S, D_MODEL)
scaled = looked_up * math.sqrt(D_MODEL)                  # what Embeddings.forward does
pe = model.pos_enc.pe[0, :S]                             # (S, D_MODEL): one fixed vector per position
x = scaled + pe                                          # broadcasting adds the same pe to every sentence

print("embedding table      ", tuple(table.shape), "= (VOCAB, D_MODEL)")
print("ids                  ", tuple(src.shape))
print("after look-up        ", tuple(looked_up.shape), "= (B, S, D_MODEL)")
print("after * sqrt(d_model)", tuple(scaled.shape), f" (factor {math.sqrt(D_MODEL):.3f})")
print("positional encoding  ", tuple(pe.shape), "= (S, D_MODEL)")
print("x = scaled + pe      ", tuple(x.shape))
same = torch.allclose(x, model.pos_enc(model.src_embed(src)))
print("equals model.pos_enc(model.src_embed(src)):", same)

# %% [markdown]
# **What to notice.** One new axis of length `D_MODEL` appeared: each whole number became a vector. From here
# to the last layer the shape stays `(B, positions, D_MODEL)`. That constant width is what lets the paper add
# a sub-layer's output to its input (the residual connection) and stack layers.
#
# The picture below shows the positional encoding. Each row is one position; each column is one of the
# `D_MODEL` dimensions. Left columns change fast with position, right columns change slowly.

# %%
fig, ax = plt.subplots(figsize=(6.5, 2.6))
im = ax.imshow(model.pos_enc.pe[0, :32].numpy(), aspect="auto", cmap="RdBu", vmin=-1, vmax=1)
ax.set(xlabel="dimension (0 .. d_model-1)", ylabel="position", title="positional encoding PE[pos, dim]")
plt.colorbar(im, ax=ax, fraction=0.03)
plt.show()

# %% [markdown]
# ## 4. Step 3: one encoder layer, line by line (§7.5)
#
# An encoder layer has two sub-layers: **self-attention** and a **feed-forward network**. Each one is wrapped
# in "add & norm": `LayerNorm(x + Sublayer(x))`. First the attention sub-layer, in seven small steps.
#
# We need the padding mask first. It says which *keys* (columns) are real tokens. Its shape `(B, 1, 1, S)` has
# two axes of length 1, so that it *broadcasts* over heads and over queries.
#
# *Say it aloud:* "The scores are Q times K-transpose, divided by the square root of d-k."
#
# *Predict first:* after splitting into heads, the shape is `(B, heads, S, d_k)`. What is the shape of the
# scores `Q @ K^T`?

# %%
layer = model.encoder.layers[0]
mha = layer.self_attn
src_mask = make_pad_mask(src, PAD)

steps = []                                               # (name, tensor) pairs, printed at the end
q_flat, k_flat, v_flat = mha.w_q(x), mha.w_k(x), mha.w_v(x)
steps.append(("1  Q = x W^Q  (K, V alike)", q_flat))
q, k, v = mha._split(q_flat), mha._split(k_flat), mha._split(v_flat)
steps.append(("2  split into heads", q))
scores = q @ k.transpose(-2, -1) / math.sqrt(D_K)
steps.append(("3  scores = Q K^T / sqrt(d_k)", scores))
masked = scores.masked_fill(~src_mask, torch.finfo(scores.dtype).min)
steps.append(("4  PAD keys set to a huge negative", masked))
weights = masked.softmax(dim=-1)
steps.append(("5  weights = softmax over keys", weights))
per_head = weights @ v
steps.append(("6  weights @ V", per_head))
merged = per_head.transpose(1, 2).contiguous().view(B, S, D_MODEL)
steps.append(("7a merge heads (concatenate)", merged))
attn_out = mha.w_o(merged)
steps.append(("7b output projection W^O", attn_out))

print("src_mask shape", tuple(src_mask.shape), "= (B, 1, 1, S); sentence 2:", src_mask[1, 0, 0].int().tolist())
for name, t in steps:
    print(f"{name:36s} {tuple(t.shape)}")
print("\nmatches the module's own forward:", torch.allclose(attn_out, mha(x, x, x, src_mask), atol=1e-6))

# %% [markdown]
# **What to notice.** The scores have shape `(B, heads, S, S)`: for every sentence and every head, one number
# per (query position, key position) pair. This is the only place where a tensor grows with the *square* of
# the sentence length. After step 7 the shape is back to `(B, S, D_MODEL)`.
#
# Now look at the weights of sentence 2, head 0. Its last three tokens are padding.
#
# *Predict first:* which columns of this matrix are zero? What does each row sum to?

# %%
w = weights[1, 0]                                        # sentence 2, head 0: (S queries, S keys)
print("attention weights, sentence 2, head 0 (rows = query, columns = key):")
print(w)
print("row sums:", w.sum(dim=-1).tolist())
print("largest weight on a PAD key:", float(w[:, src[1] == PAD].max()))

# %% [markdown]
# **What to notice.** The columns of the padded positions are zero, and every row still sums to 1. The mask
# removes the padded *keys*. It does not remove the padded *queries*: rows 4 to 6 still hold numbers. Those
# rows are ignored later, because the loss skips padded positions.
#
# ### The rest of the layer: add & norm, feed-forward, add & norm
#
# *Say it aloud:* "The sub-layer's output is added to its input, and the sum is layer-normalised."
#
# *Predict first:* inside the feed-forward network the width changes. To what, and back to what?

# %%
after_sub1 = layer.sub1.norm(x + attn_out)               # add & norm (post-LN, as in the paper)
hidden = torch.relu(layer.ffn.w_1(after_sub1))           # expand to D_FF and apply ReLU
ffn_out = layer.ffn.w_2(hidden)                          # compress back to D_MODEL
after_sub2 = layer.sub2.norm(after_sub1 + ffn_out)       # add & norm again

for name, t in [("x (layer input)", x), ("add & norm 1", after_sub1), ("FFN inside (after W1, ReLU)", hidden),
                ("FFN output (after W2)", ffn_out), ("add & norm 2 = layer output", after_sub2)]:
    print(f"{name:30s} {tuple(t.shape)}")
print("\nmatches layer(x, src_mask):", torch.allclose(after_sub2, layer(x, src_mask), atol=1e-6))
print("share of ReLU outputs that are exactly zero:", f"{float((hidden == 0).float().mean()):.2f}")
tok = after_sub2[0, 0]
print(f"one token vector after LayerNorm: mean {float(tok.mean()):+.3f}, standard deviation {float(tok.std(unbiased=False)):.3f}")

# %% [markdown]
# **What to notice.** The width goes `D_MODEL -> D_FF -> D_MODEL`. Our line-by-line result equals what the
# layer computes itself, so nothing is hidden. After LayerNorm each token vector has mean 0 and standard
# deviation 1 (the layer's learned scale and shift start at 1 and 0).

# %% [markdown]
# ## 5. One complete trip, with shapes (§7.8)
#
# Now the whole model. We do not rewrite it. We attach a *forward hook* to every sub-module: a hook is a
# function that PyTorch calls each time a module finishes, with the module's output. Our hook only records the
# output shape. Then we run `model(src, tgt)` once and print the record.
#
# *Say it aloud:* "A hook lets me watch a module's output without changing the module."
#
# *Predict first:* the decoder's cross-attention takes its queries from the target (`T` positions) and its
# keys from the source (`S` positions). What is the shape of its output?

# %%
def trace_shapes(model, src, tgt):
    """Run the model once; return [(module name, output shape)] in execution order, and the logits."""
    record, handles = [], []
    wanted = ("src_embed", "tgt_embed", "pos_enc", "generator")
    for name, module in model.named_modules():
        leaf = name.split(".")[-1]
        if name in wanted or leaf in ("self_attn", "cross_attn", "ffn", "sub1", "sub2", "sub3"):
            handles.append(module.register_forward_hook(
                lambda m, inp, out, name=name: record.append((name, tuple(out.shape)))))
    with torch.no_grad():
        logits = model(src, tgt)
    for h in handles:
        h.remove()
    return record, logits


record, logits = trace_shapes(model, src, tgt)
print(f"{'src ids':34s} {tuple(src.shape)}")
print(f"{'tgt ids (shifted right)':34s} {tuple(tgt.shape)}")
for name, shape in record:
    print(f"{name:34s} {shape}")
print(f"{'logits':34s} {tuple(logits.shape)} = (B, T, VOCAB)")

# %% [markdown]
# **What to notice.** Read the list top to bottom; it is Figure 1 of the paper as text.
#
# - Everything on the encoder side has `S` positions. Everything on the decoder side has `T` positions.
# - `cross_attn` has output `(B, T, D_MODEL)`: one vector per *target* position, although it read the source.
# - `pos_enc` appears twice: once for the source, once for the target.
# - The last step, `generator`, changes the last axis from `D_MODEL` to `VOCAB`: one score per possible next token.
#
# The attention *weights* are not in the list, because they are not a module's output. Each attention module
# keeps its last weights in `.attn`. The next cell prints their shapes.

# %%
dec0 = model.decoder.layers[0]
print("encoder self-attention weights ", tuple(model.encoder.layers[0].self_attn.attn.shape), "= (B, heads, S, S)")
print("decoder masked self-attention  ", tuple(dec0.self_attn.attn.shape), "= (B, heads, T, T)")
print("decoder cross-attention        ", tuple(dec0.cross_attn.attn.shape), "= (B, heads, T, S)")

# %% [markdown]
# ## 6. The masks as pictures (§7.5, §7.6)
#
# Two different masks exist, and the decoder needs both at once.
#
# - The **padding mask** hides keys that are `PAD`. It depends on the data.
# - The **causal mask** hides keys that lie in the future: position `i` may look at positions `j <= i`. It
#   depends only on the length `T`.
# - `make_tgt_mask` combines them with a logical AND: a key is visible only if *both* masks allow it.
#
# *Say it aloud:* "Row i, column j is True when query i may look at key j."
#
# *Predict first:* the causal mask for `T = 5` is a 5 by 5 table. How many of its 25 entries are True?

# %%
causal = make_causal_mask(T)                             # (1, 1, T, T)
pad_t = make_pad_mask(tgt, PAD)                          # (B, 1, 1, T)
combined = make_tgt_mask(tgt, PAD)                       # (B, 1, T, T)
print("causal mask  ", tuple(causal.shape), " True entries:", int(causal.sum()), "of", T * T)
print("padding mask ", tuple(pad_t.shape), " sentence 2:", pad_t[1, 0, 0].int().tolist())
print("combined mask", tuple(combined.shape), " True entries per sentence:", combined.sum(dim=(1, 2, 3)).tolist())

fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
panels = [(causal[0, 0], "causal mask (same for every sentence)"),
          (pad_t[1, 0].expand(T, T), "padding mask, sentence 2"),
          (combined[1, 0], "combined = causal AND padding, sentence 2")]
for a, (m, title) in zip(ax, panels):
    a.imshow(m.int().numpy(), cmap="Blues", vmin=0, vmax=1)
    for i in range(T):
        for j in range(T):
            a.text(j, i, int(m[i, j]), ha="center", va="center", color="white" if m[i, j] else "black")
    a.set(xlabel="key position j", ylabel="query position i", xticks=range(T), yticks=range(T))
    a.set_title(title, fontsize=9)
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** The causal mask is the lower triangle: `T (T + 1) / 2` True entries. The padding mask
# removes whole *columns*. The combined mask is the triangle with those columns removed.
#
# The next picture shows what the masks do to real attention weights: the decoder's masked self-attention
# (left) and its cross-attention (right), for sentence 2, averaged over heads.

# %%
self_w = dec0.self_attn.attn[1].mean(dim=0)              # (T, T), mean over heads
cross_w = dec0.cross_attn.attn[1].mean(dim=0)            # (T, S)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
for a, m, title, xl in [(ax[0], self_w, "decoder self-attention (T x T)", "target key"),
                        (ax[1], cross_w, "cross-attention (T x S)", "source key")]:
    im = a.imshow(m.numpy(), cmap="Blues", vmin=0, vmax=1)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            a.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=8,
                   color="white" if m[i, j] > 0.5 else "black")
    a.set(xlabel=xl, ylabel="target query", title=title)
plt.tight_layout()
plt.show()
print("largest self-attention weight above the diagonal:", float(torch.triu(self_w, diagonal=1).max()))
print("largest cross-attention weight on a PAD source key:", float(cross_w[:, src[1] == PAD].max()))

# %% [markdown]
# **What to notice.** Left: nothing above the diagonal, so no target position reads a later one. Right: the
# columns of the padded source positions are empty. The model is untrained, so the remaining weights are close
# to uniform; training is what makes them selective.

# %% [markdown]
# ## 7. Where do the parameters live? (§7.9)
#
# A *parameter* is one learned number. `p.numel()` gives how many numbers a tensor holds. We sum them per
# component of the model.
#
# One trap: the paper *ties* three matrices (source embedding, target embedding, output projection). They are
# one tensor used in three places, so it must be counted once. `id(p)` identifies a tensor in memory; we skip
# a tensor we have already seen.
#
# *Say it aloud:* "A linear layer from n inputs to m outputs has n times m weights plus m biases."
#
# *Predict first:* which holds more parameters in one encoder layer, attention or the feed-forward network?

# %%
def count_by_component(model):
    """Parameters per top-level part, each tied tensor counted once (the first place it appears)."""
    seen, out = set(), {}
    for name, p in model.named_parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        top = name.split(".")[0]
        out[top] = out.get(top, 0) + p.numel()
    return out


def n_params(module):
    return sum(p.numel() for p in module.parameters())


parts = count_by_component(model)
for k_, v_ in parts.items():
    print(f"{k_:12s} {v_:8,d}")
print(f"{'sum':12s} {sum(parts.values()):8,d}   count_parameters(model) = {count_parameters(model):,}")

enc0 = model.encoder.layers[0]
print("\none encoder layer:")
print(f"  self-attention (4 linear layers) {n_params(enc0.self_attn):6,d}")
print(f"  feed-forward   (2 linear layers) {n_params(enc0.ffn):6,d}")
print(f"  two LayerNorms                   {n_params(enc0.sub1) + n_params(enc0.sub2):6,d}")
print(f"  total                            {n_params(enc0):6,d}")
print(f"one decoder layer                  {n_params(dec0):6,d}  (one more attention block and one more LayerNorm)")
print("\ntied: generator.weight is src_embed.lut.weight:", model.generator.weight is model.src_embed.lut.weight)

# %% [markdown]
# **What to notice.** `named_parameters()` lists the shared matrix under `src_embed` only, so `tgt_embed` and
# `generator` do not appear as separate rows. That is tying, visible in the count. Which of attention and
# feed-forward is larger depends on `D_FF`: in the paper `d_ff = 4 d_model`, here we chose `D_FF = 2 D_MODEL`.
# Exercise 1 below returns to this.
#
# ### The formula
#
# Now derive the count from the shapes instead of asking PyTorch. Write `d` for `d_model`.
#
# - one attention block: four linear layers `d -> d`, each `d*d` weights + `d` biases: `4 (d*d + d)`
# - one feed-forward block: `d*d_ff + d_ff` and `d_ff*d + d`
# - one LayerNorm: a scale and a shift per dimension: `2 d`
# - encoder layer = 1 attention + 1 feed-forward + 2 LayerNorms
# - decoder layer = 2 attention + 1 feed-forward + 3 LayerNorms
# - embedding: `V * d`, once if tied; three times (source, target, output) if not
#
# *Say it aloud:* "Total equals N times the encoder layer plus the decoder layer, plus the embedding table."
#
# *Predict first:* does the number of heads appear in the formula?

# %%
def formula(d, d_ff, n_layers, vocab, tied=True):
    attention = 4 * (d * d + d)
    ffn = (d * d_ff + d_ff) + (d_ff * d + d)
    layernorm = 2 * d
    enc_layer = attention + ffn + 2 * layernorm
    dec_layer = 2 * attention + ffn + 3 * layernorm
    embedding = vocab * d * (1 if tied else 3)
    return dict(attention=attention, ffn=ffn, layernorm=layernorm, enc_layer=enc_layer, dec_layer=dec_layer,
                embedding=embedding, encoder=n_layers * enc_layer, decoder=n_layers * dec_layer,
                total=n_layers * (enc_layer + dec_layer) + embedding)


f = formula(D_MODEL, D_FF, N_LAYERS, VOCAB)
for key in ("attention", "ffn", "layernorm", "enc_layer", "dec_layer", "embedding", "encoder", "decoder", "total"):
    print(f"{key:10s} {f[key]:8,d}")
print("\nformula total == count_parameters(model):", f["total"] == count_parameters(model))
print("formula encoder == counted encoder:", f["encoder"] == parts["encoder"],
      "| decoder:", f["decoder"] == parts["decoder"], "| embedding:", f["embedding"] == parts["src_embed"])

# %% [markdown]
# **What to notice.** The formula and PyTorch agree exactly, part by part. The number of heads is not in the
# formula: heads split the same `d x d` matrices into slices, they do not add any.
#
# ### The paper's base model
#
# The same formula with the paper's numbers, checked against the real thing: we build the base model once
# (only to count it) and print §7.9's table.
#
# *Predict first:* the paper's Table 3 says "65M". Will our count be above or below?

# %%
base_cfg = TransformerConfig()                           # the defaults are Table 3's base row, vocabulary 37,000
fb = formula(base_cfg.d_model, base_cfg.d_ff, base_cfg.n_layers, base_cfg.src_vocab)
base = Transformer(base_cfg)
counted = count_parameters(base)
print(f"d_model {base_cfg.d_model}, d_ff {base_cfg.d_ff}, layers {base_cfg.n_layers}, vocabulary {base_cfg.src_vocab:,}")
print(f"shared embedding / output matrix   {fb['embedding'] / 1e6:6.1f}M")
print(f"encoder: {base_cfg.n_layers} x (attention {fb['attention'] / 1e6:.2f}M + FFN {fb['ffn'] / 1e6:.2f}M + norms)"
      f" = {fb['encoder'] / 1e6:.1f}M")
print(f"decoder: {base_cfg.n_layers} x (2 x attention + FFN + norms) = {fb['decoder'] / 1e6:.1f}M")
print(f"formula total   {fb['total']:,}  = {fb['total'] / 1e6:.1f}M")
print(f"PyTorch counts  {counted:,}  -> equal: {fb['total'] == counted}")
print(f"FFN share of one encoder layer: {fb['ffn'] / fb['enc_layer']:.3f}")
print(f"gap to the paper's rounded 65M: {65 - fb['total'] / 1e6:.1f}M")
del base

# %% [markdown]
# **What to notice.** These are the rows of the table in §7.9. The count is below the paper's "65M"; the
# chapter says to treat the paper's figure as a round number. The feed-forward share printed above is the
# chapter's "FFN holds 2/3 of each encoder layer's parameters".

# %% [markdown]
# ## Try it
#
# Each exercise asks you to change something, predict, then run. The cell after each exercise is a worked
# answer that runs; try your own version first.
#
# **Try it 1.** Change the number of heads from 4 to 1, 2, 8 and 16. Predict: does the parameter count
# change? Does `d_k` change? Then set `d_ff = 4 * d_model` and predict the feed-forward share of a layer.

# %%
for h in (1, 2, 4, 8, 16):
    m = new_model(n_heads=h)
    print(f"heads {h:2d}: d_k = {D_MODEL // h:2d}, parameters = {count_parameters(m):,}")
f4 = formula(D_MODEL, 4 * D_MODEL, N_LAYERS, VOCAB)
print(f"with d_ff = 4 d_model = {4 * D_MODEL}: FFN share of an encoder layer = {f4['ffn'] / f4['enc_layer']:.3f}")

# %% [markdown]
# *Answer.* The count is identical for every head count; only `d_k` changes. Heads are a way to *use* the
# projection matrices, not extra matrices. With `d_ff = 4 d_model` the feed-forward network holds about two
# thirds of a layer, as in the paper's model.
#
# **Try it 2.** Untie the embeddings (`share_embeddings=False`). Predict how many parameters are added, in
# terms of `VOCAB` and `D_MODEL`.

# %%
untied = new_model(share_embeddings=False)
extra = count_parameters(untied) - count_parameters(model)
print(f"tied {count_parameters(model):,}  untied {count_parameters(untied):,}  difference {extra:,}")
print(f"2 * VOCAB * D_MODEL = {2 * VOCAB * D_MODEL:,}  -> equal: {extra == 2 * VOCAB * D_MODEL}")
print("formula(tied=False) agrees:", formula(D_MODEL, D_FF, N_LAYERS, VOCAB, tied=False)["total"] == count_parameters(untied))
print(f"for the base model the same difference is {2 * 37000 * 512 / 1e6:.1f}M")

# %% [markdown]
# *Answer.* Two more `VOCAB x D_MODEL` matrices: the target embedding and the output projection. For the
# base model that is the "~38M parameters" saved by tying that §7.3 mentions.
#
# **Try it 3.** Show that the decoder cannot see the future. Change the *last* target token of sentence 1
# and compare the logits at every position before and after. Predict: at which positions do the logits change?

# %%
tgt2 = tgt.clone()
tgt2[0, -1] = 9                                          # <- edit me: a different last token for sentence 1
with torch.no_grad():
    before, after = model(src, tgt), model(src, tgt2)
change = (before - after).abs().amax(dim=-1)[0]          # largest change per target position, sentence 1
print("last token of sentence 1:", int(tgt[0, -1]), "->", int(tgt2[0, -1]))
print("largest logit change at each target position:", [f"{c:.4f}" for c in change.tolist()])

# %% [markdown]
# *Answer.* Only the last position changes. Positions before it cannot attend to it (the causal mask), so
# their logits are identical. This is why one forward pass can train all `T` next-token predictions at once.
#
# **Try it 4.** Show that padding is invisible. Sentence 2 of `src` ends in three `PAD`s. Append two more
# `PAD` columns to the whole batch. Predict: do the logits change?

# %%
src_wide = torch.cat([src, torch.zeros(B, 2, dtype=torch.long)], dim=1)       # two extra PAD columns
with torch.no_grad():
    wide = model(src_wide, tgt)
print("src shape", tuple(src.shape), "-> wider", tuple(src_wide.shape))
print("largest change in any logit:", f"{float((wide - before).abs().max()):.2e}")

# %% [markdown]
# *Answer.* No change beyond rounding error. The padding mask removes padded source keys from every
# attention, so the real tokens never read them. This is what makes it safe to batch sentences of different
# lengths together.
#
# **Try it 5.** The paper's order is "post-LN" (`LayerNorm(x + Sublayer(x))`); modern models use "pre-LN"
# (§7.12). Build the model with `pre_norm=True`. Predict: do the shapes change? Does the parameter count?

# %%
pre = new_model(pre_norm=True)
rec_pre, _ = trace_shapes(pre, src, tgt)
print("same shapes at every step:", [s for _, s in rec_pre] == [s for _, s in record])
diff = count_parameters(pre) - count_parameters(model)
print(f"post-LN {count_parameters(model):,}  pre-LN {count_parameters(pre):,}  difference {diff}")
print(f"two final LayerNorms (encoder + decoder), 2 * d_model each = {2 * 2 * D_MODEL}")

# %% [markdown]
# *Answer.* The shapes are identical; only the order of operations inside each sub-layer changes. Pre-LN
# needs one extra LayerNorm at the end of the encoder and one at the end of the decoder, which is the whole
# difference in the count.

# %%
print(f"total notebook run time: {time.time() - T_START:.1f} s")
