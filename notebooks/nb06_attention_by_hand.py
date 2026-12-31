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
# # Notebook 6: Attention by hand, with editable matrices
#
# Companion to [Chapter 6: Attention, intuitively and by hand](../tutorial/06_attention_intuition.md).
# The functions come from `code/01_attention_numpy.py` (the chapter's demo script); this notebook only feeds them numbers you can change.
#
# **What you can tinker with**
# - the three token vectors `X` and the projections `W^Q, W^K, W^V` of the §6.3 worked example (or set `Q`, `K`, `V` directly)
# - every intermediate matrix is printed: scores, scaled scores, weights, output
# - a **heatmap** of the attention weights with your own token labels
# - the **causal mask** toggle (§6.5): watch the upper triangle go to zero
# - multi-head attention (§6.6): `d_model`, number of heads `h`, and the input
#
# Everything is NumPy and runs instantly.

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")

import numpy as np
import matplotlib.pyplot as plt
from nbhelpers import load_module

attn = load_module("01_attention_numpy.py")
softmax = attn.softmax
scaled_dot_product_attention = attn.scaled_dot_product_attention
np.set_printoptions(precision=3, suppress=True)
# %matplotlib inline


def heatmap(ax, W, labels, title):
    """Rows = query (who is asking), columns = key (who is being looked at)."""
    ax.imshow(W, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel("key (looked at)"); ax.set_ylabel("query (asking)")
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            ax.text(j, i, f"{W[i, j]:.2f}", ha="center", va="center",
                    color="white" if W[i, j] > 0.5 else "black", fontsize=9)
    ax.set_title(title, fontsize=10)


# %% [markdown]
# ## 6.3 The worked example: three tokens, d_model = 4, d_k = 2
#
# These are exactly the chapter's matrices. Change any entry and re-run: the printed `Q, K, V`, scores, weights and output all update. (The chapter's result: token 1 pays 0.768 of its attention to token 2.)

# %%
tokens = ["tok1", "tok2", "tok3"]                                 # <- labels for the plots
X = np.array([[1, 0, 1, 0],
              [0, 1, 0, 1],
              [1, 1, 0, 0]], float)                               # <- token vectors (3 x 4)
WQ = np.array([[1, 0], [0, 1], [1, 0], [0, 0]], float)            # <- (4 x 2)
WK = np.array([[0, 1], [1, 0], [0, 0], [1, 0]], float)            # <- (4 x 2)
WV = np.array([[1, 0], [0, 1], [0, 0], [0, 1]], float)            # <- (4 x 2)

Q, K, V = X @ WQ, X @ WK, X @ WV
print("Q = X W^Q =\n", Q, "\nK = X W^K =\n", K, "\nV = X W^V =\n", V)
print("\nraw scores Q K^T (before scaling):\n", Q @ K.T)
print("\n--- scaled_dot_product_attention(Q, K, V, verbose=True) ---")
out, A = scaled_dot_product_attention(Q, K, V, verbose=True)

# %% [markdown]
# The same thing as a picture. Each row of the heatmap sums to 1.

# %%
fig, ax = plt.subplots(figsize=(3.6, 3.2))
heatmap(ax, A, tokens, "attention weights A = softmax(QK^T / sqrt(d_k))")
plt.show()

# %% [markdown]
# ### Experiment: change what a key advertises
#
# Token 1's query is `[2, 0]`; it attends most to whichever key has the largest first component. Below, token 3's key is overwritten so that it advertises `[3, 0]`. Watch token 1 switch its attention from token 2 to token 3. Try other values.

# %%
K2 = K.copy()
K2[2] = [3.0, 0.0]                      # <- edit me: what token 3 advertises
_, A2 = scaled_dot_product_attention(Q, K2, V)
print("new K row 3:", K2[2], "-> token 1's weights:", A2[0], "(were", A[0], ")")
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2))
heatmap(ax[0], A, tokens, "original K")
heatmap(ax[1], A2, tokens, "K with row 3 changed")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6.5 Toggle the causal mask
#
# In the decoder, token `i` may only look at tokens `j <= i`. The mask sets the forbidden scores to `-inf` **before** the softmax, so their weights are exactly 0 and the remaining weights still sum to 1. Flip `causal` and compare.

# %%
causal = True                           # <- toggle me

n = Q.shape[0]
mask = np.tril(np.ones((n, n), dtype=bool)) if causal else None
print("mask (True = may attend):\n", None if mask is None else mask.astype(int))
out_m, A_m = scaled_dot_product_attention(Q, K, V, mask=mask, verbose=True)

fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2))
heatmap(ax[0], A, tokens, "no mask")
heatmap(ax[1], A_m, tokens, f"causal = {causal}")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 6.6 Multi-head attention
#
# One big `d_model x d_model` projection per Q/K/V, reshaped into `h` heads of width `d_k = d_model / h` (that is what `attn.MultiHeadAttention` does, exactly like real code). Each head gets its own weight matrix and its own pattern; the outputs are concatenated and mixed by `W^O`. Change `d_model`, `h`, the sequence length `n` or the seed.

# %%
d_model, h, n = 8, 2, 5                 # <- edit me (d_model must be divisible by h)
seed = 0                                # <- edit me

attn.rng = np.random.default_rng(seed)  # the module's weights are drawn from this generator
x = attn.rng.normal(size=(n, d_model))
mha = attn.MultiHeadAttention(d_model, h)
y, W = mha(x, x)                        # self-attention: queries, keys and values all come from x
print(f"input {x.shape} -> output {y.shape}; attention weights {W.shape} = (heads, queries, keys)")
print("head widths d_k =", mha.d_k)

labels = [f"t{i}" for i in range(n)]
fig, ax = plt.subplots(1, h, figsize=(3.4 * h, 3.2))
for head in range(h):
    heatmap(np.atleast_1d(ax)[head], W[head], labels, f"head {head}")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Check that "reshape into heads" equals "separate small matrices".** Head `i` uses columns `i*d_k : (i+1)*d_k` of the big `W^Q` (and of `W^K`, `W^V`). Computing head 0 from those column slices gives the same weights as the reshaped version.

# %%
dk = mha.d_k
q0 = x @ mha.W_q[:, :dk]                # head 0's own (d_model x d_k) matrices
k0 = x @ mha.W_k[:, :dk]
v0 = x @ mha.W_v[:, :dk]
_, W0 = scaled_dot_product_attention(q0, k0, v0)
print("max |head-0 weights via slices - via reshape| =", np.abs(W0 - W[0]).max())

# %% [markdown]
# ## Bonus: the sinusoidal positional encoding (§6.4 → Chapter 7.4)
#
# Attention itself has no idea about order (Notebook 8 proves it), so the paper adds a position pattern to each token. Each column is a sine or cosine of the position at a different frequency; nearby positions look alike, far positions do not.

# %%
pe = attn.sinusoidal_positional_encoding(max_len=50, d_model=16)   # <- edit me
fig, ax = plt.subplots(figsize=(7, 3))
im = ax.imshow(pe.T, aspect="auto", cmap="RdBu")
ax.set(xlabel="position", ylabel="dimension", title="PE[pos, dim] (sin in even dims, cos in odd dims)")
plt.colorbar(im, ax=ax, fraction=0.03); plt.show()
print("dot(PE[10], PE[p]) for p = 5..15:", np.round(pe @ pe[10], 2)[5:16],
      "\n-> depends only on the distance |p - 10|")
