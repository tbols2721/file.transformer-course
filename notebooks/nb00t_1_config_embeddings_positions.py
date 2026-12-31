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
# # Notebook 0T-1: configuration, embeddings and positions, with editable numbers
#
# Companion to [The Transformer, line by line 1: configuration, embeddings and positions](../tutorial/00_transformer_line_by_line_1_config_embeddings_positions.md).
# The classes come from `code/transformer.py` and the shared tiny model from `code/transformer_lbl/common.py`; nothing is copied. This notebook feeds them numbers you can change.
#
# **What you can tinker with**
# - the configuration fields (`V`, `D`, heads, layers) and what `TransformerConfig.big()` changes
# - the token ids that are looked up, and the one-hot product that gives the same rows
# - the width `D` in the "token length versus position length" measurement
# - the position and column of the table entry computed by hand
# - the offset `k` of the rotation that maps PE(pos) to PE(pos + k)
# - the dropout probability applied to the sum
# - the model sizes in the parameter count
#
# Run time: a few seconds on a CPU. Nothing is written to disk.

# %%
import math
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from dataclasses import fields, replace

from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch

torch.set_printoptions(precision=4, sci_mode=False)
# %matplotlib inline

# %% [markdown]
# ## 1. The configuration is a dataclass
#
# The next cell builds three configurations and prints every field side by side.
#
# **Say it aloud:** "`TransformerConfig.big()`: call the class method big on the class TransformerConfig."
#
# **Predict first:** which four fields differ between base and big?

# %%
base = TransformerConfig()
big = TransformerConfig.big()
mine = replace(tiny_config(), n_layers=1)        # <- edit me: change any field by name

print(f"{'field':<17}{'base':>7}{'big':>7}{'mine':>7}")
for f in fields(TransformerConfig):
    print(f"{f.name:<17}{getattr(base, f.name)!s:>7}{getattr(big, f.name)!s:>7}{getattr(mine, f.name)!s:>7}")
print("fields that differ between base and big:",
      [f.name for f in fields(TransformerConfig) if getattr(base, f.name) != getattr(big, f.name)])

# %% [markdown]
# **What to notice.** `big` changes the width, the heads, the feed-forward width and the dropout, and nothing else. `d_model / n_heads` is the same in both. `replace` makes a copy of a dataclass with some fields changed.

# %% [markdown]
# ## 2. A token id is a row number
#
# The cell prints the tiny model's embedding matrix and looks up a sentence of token ids.
#
# **Say it aloud:** "`model.src_embed.lut(ids)`: the lookup table of the source embedding, called on ids."
#
# **Predict first:** the ids have shape (1, 4). What is the shape of the result?

# %%
model = tiny_model()
W = model.src_embed.lut.weight.detach()          # (V, D)
ids = torch.tensor([[3, 5, 4, 0]])               # <- edit me: any ids from 0 to V - 1

rows = model.src_embed.lut(ids).detach()         # (B, S, D)
print("W, shape", tuple(W.shape))
print(W)
print("ids", ids.tolist(), "-> shape", tuple(rows.shape))
for s, v in enumerate(ids[0].tolist()):
    print(f"position {s}: id {v} -> row {v}:", rows[0, s], "| equals W[{}]:".format(v), torch.equal(rows[0, s], W[v]))

# %% [markdown]
# **What to notice.** Every output row is a copy of one row of `W`. The lookup adds one axis of length D at the end.

# %% [markdown]
# ## 3. The same lookup as a one-hot product
#
# The cell builds one-hot vectors for the same ids and multiplies them by `W`.
#
# **Say it aloud:** "`onehot @ W`: one-hot, matrix-multiplied by W."
#
# **Predict first:** how many of the V products in one output entry are non-zero?

# %%
onehot = torch.nn.functional.one_hot(ids, num_classes=W.shape[0]).float()   # (B, S, V)
print("one-hot of the first id:", onehot[0, 0].tolist())
product = onehot @ W                                                          # (B, S, D)
print("identical to the lookup:", torch.equal(product, rows))
v0 = ids[0, 0].item()
terms = [f"{int(onehot[0, 0, v])}*({W[v, 0]:.4f})" for v in range(W.shape[0])]
print("column 0 by hand:", " + ".join(terms), "=", f"{sum(float(onehot[0, 0, v]) * float(W[v, 0]) for v in range(W.shape[0])):.4f}")
print("W[first id, 0] =", f"{W[v0, 0]:.4f}")

# %% [markdown]
# **What to notice.** One term survives. The product does V multiplications to copy one number, which is why programs use the lookup.

# %% [markdown]
# ## 4. Scaling by the square root of `d_model`
#
# `Embeddings.forward` multiplies the looked-up rows by `math.sqrt(d_model)`. The cell shows the factor, then measures the variance before and after for a matrix size you choose.
#
# `E.var()` uses sample variance: sum the squared deviations from the sample mean and divide by n − 1, where n = V × D > 1. Estimating the mean from those same entries makes the deviations sum to zero, so the last deviation is fixed by the others. This denominator corrects the downward bias of dividing by n when estimating the source distribution variance. Use `E.var(correction=0)` for the variance of the finite list itself.
#
# **Say it aloud:** "`self.lut(x) * math.sqrt(self.d_model)`: the lookup of x, times the square root of d model."
#
# **Predict first:** the entries are drawn with standard deviation `D ** -0.5`. What variance do they have after the scaling?

# %%
x = model.src_embed(ids).detach()
print("factor:", math.sqrt(model.src_embed.d_model))
print("forward / lookup, entry by entry:", (x / rows).unique().tolist())

V_big, D_big = 37000, 512                        # <- edit me
torch.manual_seed(0)                             # <- edit me
E = torch.empty(V_big, D_big)
nn.init.normal_(E, mean=0.0, std=D_big ** -0.5)
print(f"1/D = {1 / D_big:.6f} | variance before = {E.var().item():.6f} | after = {(E * math.sqrt(D_big)).var().item():.4f}")

# %% [markdown]
# **What to notice.** Var(aX) = a² Var(X). With a² = D and Var(X) = 1/D the product is 1. A small matrix lands near 1, a large one very close.

# %% [markdown]
# ## 5. Token length against position length
#
# On a circle of radius 1, an angle θ measured counterclockwise from the positive horizontal axis gives coordinates (cos θ, sin θ). Radians measure signed arc length on that circle. Its equation x² + y² = 1 gives cos² θ + sin² θ = 1. The positional table stores sine first, cosine second: at angle 0 its pair is (0, 1).
#
# A positional row has D/2 such pairs, so its mathematical length is exactly sqrt(D/2); floating-point results have rounding error. The cell compares that with the average length of an embedding row, unscaled and scaled. The lesson draws the circle in §L1.7.
#
# **Predict first:** without the scaling, is the token row longer or shorter than the positional row for a wide model?

# %%
D_test = 512                                     # <- edit me (an even number)
torch.manual_seed(0)
emb = Embeddings(1000, D_test)
nn.init.normal_(emb.lut.weight, mean=0.0, std=D_test ** -0.5)
pe_rows = PositionalEncoding(D_test, 0.0, max_len=64).pe[0]
some_ids = torch.arange(1, 1000)
len_pe = pe_rows.norm(dim=-1).mean().item()
len_unscaled = emb.lut(some_ids).norm(dim=-1).mean().item()
len_scaled = emb(some_ids).norm(dim=-1).mean().item()
print(f"positional row length {len_pe:.3f} (sqrt(D/2) = {math.sqrt(D_test / 2):.3f})")
print(f"token row length: unscaled {len_unscaled:.3f} (ratio {len_unscaled / len_pe:.3f}) | scaled {len_scaled:.3f} (ratio {len_scaled / len_pe:.3f})")

# %% [markdown]
# **What to notice.** Unscaled, the token is a small fraction of the position signal; scaled, it is the larger part. The paper states the multiplication without a reason; this is a measurement of sizes.

# %% [markdown]
# ## 6. `padding_idx` and the gradient
#
# The cell sends the ids through the lookup, sums the output and asks for the gradient, with and without `padding_idx`.
#
# **Predict first:** id 0 is in the sentence. Does row 0 get a gradient?

# %%
for kwargs in ({"padding_idx": 0}, {}):
    table = nn.Embedding(8, 4, **kwargs)
    table(ids).sum().backward()
    print(f"{str(kwargs):<20} gradient row sums: {table.weight.grad.sum(dim=1).tolist()}")
print("tiny model's pad row (refilled by _init_weights):", W[0])

# %% [markdown]
# **What to notice.** With `padding_idx` the pad row gets no gradient from the lookup. In the tiny model the pad row is not zero, because the model's initialisation refills the whole matrix.

# %% [markdown]
# ## 7. The divisors: exp and log against the direct formula
#
# Line 234 of `transformer.py` computes `1 / 10000 ** (2i / D)` as `exp(2i * (-ln 10000 / D))`.
#
# **Say it aloud:** "torch exp of, a-range from zero to D in steps of two, times, minus log of ten thousand over D."
#
# **Predict first:** for D = 4, what are the two divisors?

# %%
D = 4                                            # <- edit me (an even number)
two_i = torch.arange(0, D, 2).float()
div = torch.exp(two_i * (-math.log(10000.0) / D))
direct = torch.tensor([1 / 10000 ** (2 * i / D) for i in range(D // 2)])
print("2i     :", two_i.tolist())
print("exp-log:", div.tolist())
print("direct :", direct.tolist())
print("largest difference:", f"{(div - direct).abs().max().item():.2e}")

# %% [markdown]
# **What to notice.** The formulas agree mathematically because a^b = exp(b ln a). Their floating-point calculations agree exactly at D = 4 here, but can differ by rounding at other widths.

# %% [markdown]
# ## 8. The table, built step by step, and one entry by hand
#
# The cell repeats lines 232 to 238 outside the class, compares the result with the module's buffer, and computes one entry with `math.sin` or `math.cos`. The `.float()` calls explicitly choose float32; integer positions would also promote when multiplied by floating-point `div`.
#
# **Predict first:** what is row 0 of the table, for any D?

# %%
L = 16                                           # <- edit me
pos = torch.arange(L).unsqueeze(1).float()       # (L, 1)
angles = pos * div                               # (L, D/2) by broadcasting
pe = torch.zeros(L, D)
pe[:, 0::2] = torch.sin(angles)
pe[:, 1::2] = torch.cos(angles)
module_pe = PositionalEncoding(D, 0.0, max_len=L).pe          # (1, L, D)
print("shapes:", tuple(pos.shape), tuple(div.shape), tuple(angles.shape), tuple(pe.shape), tuple(module_pe.shape))
print("same as the module's buffer:", torch.equal(pe, module_pe[0]))
print(pe[:6])

p, col = 3, 2                                    # <- edit me: position and column
i = col // 2
angle = p / 10000 ** (2 * i / D)
by_hand = math.sin(angle) if col % 2 == 0 else math.cos(angle)
print(f"pos {p}, column {col}: pair i = {i}, angle = {angle:g} rad, by hand {by_hand:.6f}, table {pe[p, col].item():.6f}")
print(f"computed sine/cosine: {by_hand:.12f}; stored result in float32: {torch.tensor(by_hand).item():.12f}; table: {pe[p, col].item():.12f}")

# %% [markdown]
# **What to notice.** Even columns hold sines, odd columns cosines of the same angle. Row 0 is 0, 1, 0, 1, …. At the default position and column, the last displayed decimal differs. The table rounds intermediate calculations, including the angle, before sine; storing only the final `math.sin` result in float32 does not explain this difference. Keep full precision until the final display.

# %% [markdown]
# ## 9. A picture of the table
#
# The cell draws a wider table as a heatmap and three of its columns as curves.
#
# **Predict first:** which columns change fastest along the position axis, the left ones or the right ones?

# %%
D_plot, L_plot = 32, 60                          # <- edit me
table = PositionalEncoding(D_plot, 0.0, max_len=L_plot).pe[0]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
im = axes[0].imshow(table.T, aspect="auto", cmap="RdBu", vmin=-1, vmax=1)
axes[0].set_xlabel("position"); axes[0].set_ylabel("column"); axes[0].set_title("PE table (rows of the picture are columns)")
fig.colorbar(im, ax=axes[0])
for c in (0, 4, 8):
    axes[1].plot(table[:, c], label=f"column {c}")
axes[1].set_xlabel("position"); axes[1].set_title("three sine columns"); axes[1].legend()
plt.tight_layout(); plt.show()
lam = [2 * math.pi * 10000 ** (2 * i / D_plot) for i in range(D_plot // 2)]
print(f"wavelengths: shortest {lam[0]:.3f}, longest {lam[-1]:.1f}, ratio between neighbours {lam[1] / lam[0]:.4f}")

# %% [markdown]
# **What to notice.** The first columns are fast waves; later columns are slower by a fixed ratio each. The longest wavelength stops one ratio step short of 10000 · 2π.

# %% [markdown]
# ## 10. A shift by k is a rotation
#
# The cell builds the matrix M with one 2 × 2 block `[[cos kω, sin kω], [−sin kω, cos kω]]` per pair and applies it to every row.
#
# **Say it aloud:** "`M @ pe[p]`: M, matrix-multiplied by row p of p e."
#
# **Predict first:** does M depend on the position p?

# %%
k = 3                                            # <- edit me: the offset
pe64 = pe.double()
M = torch.zeros(D, D, dtype=torch.float64)
for i in range(D // 2):
    w = 1 / 10000 ** (2 * i / D)
    c, s = math.cos(k * w), math.sin(k * w)
    M[2 * i, 2 * i], M[2 * i, 2 * i + 1], M[2 * i + 1, 2 * i], M[2 * i + 1, 2 * i + 1] = c, s, -s, c
print(M)
worst = max((M @ pe64[q] - pe64[q + k]).abs().max().item() for q in range(L - k))
print(f"largest |M @ PE(pos) - PE(pos + {k})| over all pos: {worst:.2e}")
print("M^T M is the identity:", torch.allclose(M.T @ M, torch.eye(D, dtype=torch.float64)))

# %% [markdown]
# **What to notice.** One matrix serves every position: it contains k and the frequencies only. In Cartesian coordinates (sin a, cos a), each block rotates clockwise by kω, or counterclockwise by −kω.
#
# M.T is the transpose (rows and columns exchanged); I is the identity matrix. Orthogonality means M.T @ M = I, which gives squared length (Mv).T @ (Mv) = v.T @ v. The determinant is the signed area or volume factor; for a 2 × 2 block [[a, b], [c, d]] it is ad − bc. Each block here has determinant cos²(kω) + sin²(kω) = 1, so it preserves orientation as well as length. The code checks orthogonality within floating-point tolerance; the algebra establishes it for every vector.

# %% [markdown]
# ## 11. A buffer is saved and moved, and not trained
#
# **Predict first:** how many parameters does `PositionalEncoding` have?

# %%
pos_enc = model.pos_enc
print("parameters:", [n for n, _ in pos_enc.named_parameters()])
print("buffers   :", [(n, tuple(b.shape)) for n, b in pos_enc.named_buffers()])
print("in the model's state_dict:", "pos_enc.pe" in model.state_dict(), "| requires_grad:", pos_enc.pe.requires_grad)

# %% [markdown]
# **What to notice.** No parameters, one buffer, present in the state dict, no gradient.

# %% [markdown]
# ## 12. The forward pass: slice, add, dropout
#
# **Say it aloud:** "self dot dropout of, x plus self dot p e, all of axis zero, axis one up to x dot size of one."
#
# **Predict first:** with dropout probability p, by what factor is a surviving entry multiplied?

# %%
p_drop = 0.5                                     # <- edit me: 0.0 to 0.9
torch.manual_seed(0)
x = tiny_model().src_embed(tiny_batch()[0]).detach()          # (1, 4, 4)
layer = PositionalEncoding(4, p_drop, max_len=16)
full = x + layer.pe[:, : x.size(1)]
layer.train()
dropped = layer(x)
layer.eval()
print("slice shape:", tuple(layer.pe[:, : x.size(1)].shape))
print("x + pe:"); print(full[0])
print("training mode:"); print(dropped[0])
print("evaluation mode equals x + pe:", torch.equal(layer(x), full))
kept = dropped != 0
print("survivors / (x + pe):", (dropped[kept] / full[kept]).unique().tolist() if kept.any() else "none survived")

# %% [markdown]
# **What to notice.** Dropout acts on the sum: a dropped entry loses its token part and its position part together. Survivors are multiplied by 1/(1 − p).

# %% [markdown]
# ## 13. Counting parameters
#
# The cell counts a model by the hand formula and with `count_parameters`.
#
# **Predict first:** if the three tied matrices were separate, how many parameters would be added?

# %%
def hand_count(V, D, F, N):
    mha = 4 * (D * D + D)                        # four linear layers D -> D
    ffn = (D * F + F) + (F * D + D)              # two linear layers
    ln = 2 * D                                   # weight and bias
    return V * D + N * (mha + ffn + 2 * ln) + N * (2 * mha + ffn + 3 * ln)


cfg = tiny_config()                              # <- edit me: e.g. replace(tiny_config(), n_layers=2)
m = Transformer(cfg)
print("by hand:", hand_count(cfg.src_vocab, cfg.d_model, cfg.d_ff, cfg.n_layers), "| count_parameters:", count_parameters(m))
untied = Transformer(replace(cfg, share_embeddings=False))
print("untied:", count_parameters(untied), "| extra:", count_parameters(untied) - count_parameters(m),
      "= 2 * V * D =", 2 * cfg.src_vocab * cfg.d_model)
n_base = count_parameters(Transformer(TransformerConfig()))
print(f"base model: {n_base:,} = hand count {hand_count(37000, 512, 2048, 6):,} -> printed as {n_base / 1e6:.1f}M")

# %% [markdown]
# **What to notice.** `model.parameters()` yields a shared matrix once, so tied weights are counted once. The base count is exact for this implementation; the paper's Table 3 reports a rounded, larger figure whose cause the lesson records as unresolved.

# %% [markdown]
# ## Try it
#
# 1. In section 8, set `D = 6` and predict the three divisors before you rerun sections 7 and 8.
# 2. In section 10, set `k = 0`. Predict M.
# 3. In section 13, predict the count for `n_layers=2`.
# 4. In section 5, set `D_test = 64`. Predict the two ratios' direction, then the scaled ratio's rough value.
#
# Worked answers follow; each one runs.

# %%
# Answer 1: the divisors for D = 6 are 10000 ** (0/6), 10000 ** (2/6), 10000 ** (4/6).
print("divisors for D = 6:", [round(10000 ** (2 * i / 6), 2) for i in range(3)])
print("first rows of the D = 6 table:")
print(PositionalEncoding(6, 0.0, max_len=3).pe[0])

# %%
# Answer 2: for k = 0 every block is [[1, 0], [0, 1]], so M is the identity.
M0 = torch.zeros(4, 4)
for i in range(2):
    w = 1 / 10000 ** (2 * i / 4)
    c, s = math.cos(0 * w), math.sin(0 * w)
    M0[2 * i, 2 * i], M0[2 * i, 2 * i + 1], M0[2 * i + 1, 2 * i], M0[2 * i + 1, 2 * i + 1] = c, s, -s, c
print("M for k = 0 is the identity:", torch.equal(M0, torch.eye(4)))

# %%
# Answer 3: the embedding is counted once; the layers double.
two_layers = replace(tiny_config(), n_layers=2)
print("hand:", hand_count(8, 4, 8, 2), "| model:", count_parameters(Transformer(two_layers)))

# %%
# Answer 4: the positional row has length sqrt(D/2); the scaled token row is close to sqrt(D).
torch.manual_seed(0)
e64 = Embeddings(1000, 64)
nn.init.normal_(e64.lut.weight, mean=0.0, std=64 ** -0.5)
pe_len = math.sqrt(64 / 2)
print(f"unscaled ratio {e64.lut(some_ids).norm(dim=-1).mean().item() / pe_len:.3f} | "
      f"scaled ratio {e64(some_ids).norm(dim=-1).mean().item() / pe_len:.3f} | sqrt(2) = {math.sqrt(2):.3f}")
