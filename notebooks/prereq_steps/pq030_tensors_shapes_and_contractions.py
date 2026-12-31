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
# # Prereq 030 workbench: tensors, shapes, broadcasting and contractions
#
# Companion to [lesson 030](../../prereq/lessons/03_linear_algebra/030_tensors_shapes_and_contractions.md). It follows the lesson's order: axes and shape, indexing, elementwise operations against the matrix product, reductions, the broadcasting rule, contractions, `einsum`, the dense layer, reshape against transpose, the attention head split, and one whole attention step.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line, and a **Predict first** prompt. Write the predicted shape on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: shapes, index choices, `einsum` strings, the numbers of positions, heads and features. Change one thing at a time and predict the new shape first.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy and Matplotlib. It writes only into a temporary folder.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries and loads the lesson's figure script by its file path, so that the pictures below are drawn by the same code that made the lesson's pictures.
#
# **Say it aloud:** "import numpy as n p" gives the NumPy library the short name `np`.
#
# **Predict first:** the cell prints the names of the figures the script draws. How many pictures did the lesson show?

# %%
import importlib.util
import itertools
import math
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f030.py"
spec = importlib.util.spec_from_file_location("f030", script)
f030 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f030)

figure_folder = Path(tempfile.mkdtemp(prefix="pq030_"))
figure_paths = {p.name: p for p in f030.make(figure_folder)}
# %matplotlib inline
print(sorted(figure_paths))


def show(name):
    """Display one of the lesson's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


def redraw(draw, name, **options):
    """Draw one of the lesson's figures again with your own numbers and display it."""
    path = figure_folder / name
    draw(plt, path, **options)
    display(Image(filename=str(path)))


# %% [markdown]
# **What to notice.** Seven names. `f030.make` drew all seven pictures into a temporary folder. `show(name)` displays one of them, and `redraw` calls one drawing function again with different numbers. The line `%matplotlib inline` comes after `make` on purpose: `make` switches Matplotlib to a file-only mode, and the magic switches it back so that later plots appear in the notebook.

# %% [markdown]
# ## Step 1: an array whose entries show their own indices
#
# The cell builds a three-axis array in which the entry at index `(i, j, k)` is `100·i + 10·j + k`, prints its shape, number of axes and number of entries, and reads one entry.
#
# **Say it aloud:** "T has shape two by three by four: three axes, of lengths two, three and four."
#
# **Predict first:** how many entries are there, and which index holds the number 123?

# %%
shape = (2, 3, 4)          # <- edit me: three lengths, each at most 9 so that the digits stay readable

T = np.array([[[100 * i + 10 * j + k for k in range(shape[2])]
               for j in range(shape[1])] for i in range(shape[0])])
print("shape", T.shape, " ndim", T.ndim, " size", T.size, " len", len(T))
print(T)
last = tuple(n - 1 for n in shape)
print("largest index:", last, " entry there:", T[last])

# %% [markdown]
# **What to notice.** The number of entries is the product of the lengths. `len(T)` is the length of axis 0 only. NumPy prints one grid per value of the first index, and the last axis runs across the page. The largest index is one less than the shape on every axis.

# %% [markdown]
# ## Step 2: the stacked-grid picture, drawn for your shape
#
# The cell draws the lesson's first figure, then draws it again for another shape.
#
# **Say it aloud:** "axis zero chooses the grid, axis one the row, axis two the column."
#
# **Predict first:** for shape `(3, 2, 4)`, how many grids are stacked, and how many rows does each have?

# %%
show("030_stacked_grids.png")
redraw(f030.fig_stacked_grids, "my_stacked_grids.png", shape=(3, 2, 4))          # <- edit me: try (2, 2, 5)

# %% [markdown]
# **What to notice.** Three grids of two rows and four columns. Each new axis is a stack of the previous kind of object, and the last two axes are always the rows and columns of one grid.

# %% [markdown]
# ## Step 3: what shape an index leaves behind
#
# The cell applies several index expressions to `T` and prints the shape of each result.
#
# **Say it aloud:** "an integer removes its axis; a colon keeps it; a slice keeps it with the number of positions selected."
#
# **Predict first:** the shapes of `T[0]`, `T[:, 1]`, `T[:, :, 2]`, `T[1, 2]` and `T[:, 1:2]` for the shape you chose in step 1.

# %%
for text, value in [("T[0]", T[0]), ("T[:, 1]", T[:, 1]), ("T[:, :, 2]", T[:, :, 2]),
                    ("T[1, 2]", T[1, 2]), ("T[:, 1:2]", T[:, 1:2]), ("T[..., -1]", T[..., -1])]:
    print(f"{text:<11} shape {value.shape}")
try:
    T[0, shape[1], 0]          # <- edit me: this index is one past the end of axis 1
except IndexError as e:
    print(type(e).__name__ + ":", e)

# %% [markdown]
# **What to notice.** `T[:, 1]` and `T[:, 1:2]` select the same numbers and have different shapes: the slice keeps an axis of length 1. `T[..., -1]` uses an ellipsis for "all the axes in front" and `-1` for the last position. The error message names the axis and its length.

# %% [markdown]
# ## Step 4: elementwise product against matrix product
#
# The cell computes both products of the same two matrices with loops, with NumPy operators and with `einsum`.
#
# **Say it aloud:** "A star B pairs equal positions. A at B pairs a row with a column and sums."
#
# **Predict first:** for `A = [[1, 2], [3, 4]]` and `B = [[5, 6], [7, 8]]`, the four entries of each product.

# %%
A = [[1, 2], [3, 4]]          # <- edit me
B = [[5, 6], [7, 8]]          # <- edit me

elementwise = [[A[i][j] * B[i][j] for j in range(2)] for i in range(2)]
matrix = [[sum(A[i][k] * B[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
An, Bn = np.array(A), np.array(B)
print("loops : elementwise", elementwise, " matrix", matrix)
print("NumPy : A * B", (An * Bn).tolist(), " A @ B", (An @ Bn).tolist())
print("einsum: 'ij,ij->ij'", np.einsum("ij,ij->ij", An, Bn).tolist(), " 'ik,kj->ij'", np.einsum("ik,kj->ij", An, Bn).tolist())

# %% [markdown]
# **What to notice.** Same shape, different numbers. The elementwise loops have two indices and no sum. The matrix-product loops have a third index `k` that is summed. In the `einsum` strings the difference is one letter: `k` is absent after the arrow.

# %% [markdown]
# ## Step 5: a reduction removes an axis
#
# The cell sums a `(B, D)` table over each axis, with and without `keepdims`, and then normalizes each row.
#
# **Say it aloud:** "sum over axis one: for each example, add up its features. The feature axis disappears."
#
# **Predict first:** for `X = [[1, 2, 3], [4, 5, 6]]`, the two sums and their shapes; and the shape with `keepdims=True`.

# %%
X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])          # <- edit me: try a 3-by-3 table

print("sum over axis 1:", X.sum(axis=1), " shape", X.sum(axis=1).shape)
print("sum over axis 0:", X.sum(axis=0), " shape", X.sum(axis=0).shape)
print("keepdims       :", X.sum(axis=1, keepdims=True).tolist(), " shape", X.sum(axis=1, keepdims=True).shape)
rows = X / X.sum(axis=1, keepdims=True)
print("each row divided by its total; row sums:", rows.sum(axis=1))
try:
    print("without keepdims, row sums:", (X / X.sum(axis=1)).sum(axis=1), " <- check these against 1")
except ValueError as e:
    print("without keepdims ->", type(e).__name__ + ":", e)
show("030_reduction.png")

# %% [markdown]
# **What to notice.** With the 2-by-3 table the version without `keepdims` raises an error. Change `X` to the lesson's table `[[1, 1, 2], [2, 2, 4], [1, 3, 4]]`: it runs, but the row sums are `0.625`, `1.25` and `1.125`. A square table with equal nonzero row totals would hide the mistake: both expressions would divide every entry by the same total. In the picture the arrows point along the axis that is summed.

# %% [markdown]
# ## Step 6: the broadcasting rule as a function
#
# The cell writes the rule in plain Python and compares it with NumPy on pairs of shapes.
#
# **Say it aloud:** "line the shapes up from the right; fill with ones on the left; each pair must be equal or contain a one."
#
# **Predict first:** the result for each pair in the list, or "incompatible".

# %%
def broadcast_shape(shape_a, shape_b):
    a, b = list(shape_a), list(shape_b)
    while len(a) < len(b):
        a.insert(0, 1)
    while len(b) < len(a):
        b.insert(0, 1)
    out = []
    for p, q in zip(a, b):
        if p == q or q == 1:
            out.append(p)
        elif p == 1:
            out.append(q)
        else:
            raise ValueError(f"lengths {p} and {q} are incompatible")
    return tuple(out)


pairs = [((2, 3, 4), (3, 1)), ((2, 3), (3,)), ((2, 3), (2,)), ((3, 1), (3,)),
         ((8, 1, 6, 1), (7, 1, 5)), ((3, 1, 1, 4), (3, 2, 3, 4))]          # <- edit me: add your own pairs
for a, b in pairs:
    try:
        mine = broadcast_shape(a, b)
    except ValueError as e:
        mine = "incompatible"
    try:
        theirs = np.broadcast_shapes(a, b)
    except ValueError as e:
        theirs = "incompatible"
    print(f"{str(a):<14} with {str(b):<13} -> {str(mine):<14} NumPy: {theirs}")

# %% [markdown]
# **What to notice.** The function and NumPy agree on every pair. `(3, 1)` with `(3,)` gives `(3, 3)`: both are stretched. The last pair is a padding mask `(B, 1, 1, Tk)` against attention scores `(B, H, Tq, Tk)`.

# %% [markdown]
# ## Step 7: what broadcasting computes, and the loss trap
#
# The cell adds a per-feature row and a per-example column to a table, then shows the `(N, 1)` minus `(N,)` trap.
#
# **Say it aloud:** "Y i j equals X i j plus b j: b has no row index, so it is reused for every row."
#
# **Predict first:** the shape of `y_pred - y_true` when `y_pred` is `(3, 1)` and `y_true` is `(3,)`, and the value of the mean squared difference when the numbers are equal.

# %%
X = np.array([[1, 2, 3], [4, 5, 6]])
b = np.array([10, 20, 30])            # <- edit me: one offset per feature, shape (3,)
c = np.array([100, 200])              # <- edit me: one offset per example, shape (2,)
print("X + b          :", (X + b).tolist())
print("X + c[:, None] :", (X + c[:, None]).tolist(), " c[:, None].shape =", c[:, None].shape)

y_pred = np.array([[1.0], [2.0], [3.0]])
y_true = np.array([1.0, 2.0, 3.0])
diff = y_pred - y_true
print("difference shape:", diff.shape, " mean square:", round(float((diff ** 2).mean()), 6))
print("repaired        :", (y_pred[:, 0] - y_true).shape, " mean square:", float(((y_pred[:, 0] - y_true) ** 2).mean()))
show("030_broadcasting.png")

# %% [markdown]
# **What to notice.** The difference has shape `(3, 3)` and a mean square of `1.333333` although the predictions equal the targets. The loss is one number in both versions, so only the shape of the difference reveals the error. The right panel of the picture shows this trap.

# %% [markdown]
# ## Step 8: a contraction, with the picture for your choice of row and column
#
# The cell computes one entry of a matrix product as a sum over the shared index, then the whole product, and highlights your chosen row and column.
#
# **Say it aloud:** "C i j is the sum over k of A i k times B k j. i and j are free; k is contracted."
#
# **Predict first:** for the row and column you choose, the three products and their sum.

# %%
i, j = 0, 1          # <- edit me: row of A (0 or 1) and column of B (0 or 1)

A = np.array([[1, 2, 3], [4, 5, 6]])
B = np.array([[1, 0], [0, 1], [2, -1]])
terms = [int(A[i, k] * B[k, j]) for k in range(3)]
print(f"C[{i}][{j}] =", " + ".join(str(t) for t in terms), "=", sum(terms))
print("shapes:", A.shape, "@", B.shape, "->", (A @ B).shape)
print("A @ B =", (A @ B).tolist())
redraw(f030.fig_contraction, "my_contraction.png", i=i, j=j)

# %% [markdown]
# **What to notice.** The inner lengths, 3 and 3, match and disappear from the result's shape. The highlighted row and column meet at the highlighted cell of `C`, and the number there is the sum you computed.

# %% [markdown]
# ## Step 9: read an einsum string, predict its shape, and compute it with loops
#
# The cell defines a shape predictor and a loop version of a two-operand `einsum`, and compares both with NumPy.
#
# **Say it aloud:** "each output letter must occur in an input and occur only once in the output. Keep those letters in that order; sum every other input letter."
#
# **Predict first:** the output shape for the string and operand shapes below.

# %%
spec_string = "bik,kj->bij"          # <- edit me: try "bik,kj->bj", "bik,kj->", "bik,kj->jib"
shape_1 = (2, 3, 4)                  # <- edit me
shape_2 = (4, 5)                     # <- edit me


def einsum_shape(spec, *shapes):
    inputs, output = spec.split("->")
    terms = inputs.split(",")
    if len(terms) != len(shapes):
        raise ValueError(f"{len(terms)} index groups but {len(shapes)} operands")
    length = {}
    for term, shp in zip(terms, shapes):
        if len(term) != len(shp):
            raise ValueError(f"'{term}' has {len(term)} letters but the operand has {len(shp)} axes")
        for letter, size in zip(term, shp):
            if length.setdefault(letter, size) != size:
                raise ValueError(f"letter '{letter}' has length {length[letter]} and length {size}")
    if len(output) != len(set(output)) or any(c not in length for c in output):
        raise ValueError("output labels must occur in the inputs and must be unique")
    return tuple(length[letter] for letter in output), length


def my_einsum(spec, P, Q):
    out_shape, length = einsum_shape(spec, P.shape, Q.shape)
    inputs, output = spec.split("->")
    term_p, term_q = inputs.split(",")
    letters = sorted(length)
    result = np.zeros(out_shape, dtype=np.result_type(P, Q))
    for values in itertools.product(*(range(length[ch]) for ch in letters)):
        at = dict(zip(letters, values))
        result[tuple(at[ch] for ch in output)] += P[tuple(at[ch] for ch in term_p)] * Q[tuple(at[ch] for ch in term_q)]
    return result


P = np.arange(math.prod(shape_1)).reshape(shape_1)
Q = np.arange(math.prod(shape_2)).reshape(shape_2)
try:
    predicted, lengths = einsum_shape(spec_string, shape_1, shape_2)
    summed = sorted(set(lengths) - set(spec_string.split("->")[1]))
    print("letter lengths:", lengths, " summed letters:", summed)
    print("predicted shape:", predicted, " NumPy shape:", np.einsum(spec_string, P, Q).shape)
    print("loops equal np.einsum:", np.array_equal(my_einsum(spec_string, P, Q), np.einsum(spec_string, P, Q)))
except ValueError as e:
    print(type(e).__name__ + ":", e)
show("030_einsum_string.png")

# %% [markdown]
# **What to notice.** After validating the output letters, the predicted shape comes from looking up their lengths; no arithmetic is needed. Removing `i` from the output adds it to the summed letters and removes its length from the shape. Change `shape_2` to `(3, 5)` and the predictor names the letter whose lengths disagree. With the original shapes, try `"bik,kj->bii"` or `"bik,kj->bz"`: the predictor rejects a repeated output letter or an output letter absent from the inputs. A repeated input letter, as in `"ii->i"` for a square matrix's diagonal, is allowed.

# %% [markdown]
# ## Step 10: every shape of a dense layer
#
# The cell computes `A = X Wᵀ + b` with loops, with `@` and with `einsum`, and counts the parameters.
#
# **Say it aloud:** "A i j is the sum over k of X i k times W j k, plus b j. The feature index is summed; the bias is reused for every example."
#
# **Predict first:** the shape of the result, its four entries for the lesson's numbers, and the number of parameters `H·D + H`.

# %%
X = np.array([[1, 2, 3], [4, 5, 6]])            # (B, D)   <- edit me: add a third example
W = np.array([[1, 0, -1], [2, 1, 0]])           # (H, D): row j holds hidden unit j's weights
bias = np.array([10, -1])                       # (H,)

n_examples, n_features = X.shape
n_hidden = W.shape[0]
by_loops = [[int(sum(X[i, k] * W[j, k] for k in range(n_features)) + bias[j]) for j in range(n_hidden)]
            for i in range(n_examples)]
print("loops :", by_loops)
print("X", X.shape, " W.T", W.T.shape, " X @ W.T + bias ->", (X @ W.T + bias).shape, (X @ W.T + bias).tolist())
print("einsum 'ik,jk->ij':", (np.einsum("ik,jk->ij", X, W) + bias).tolist())
print("parameters in W and bias:", W.size + bias.size, " (does not depend on the number of examples)")
try:
    X @ W
except ValueError as e:
    print("X @ W ->", type(e).__name__)

# %% [markdown]
# **What to notice.** The result has one row per example and one column per hidden unit. Adding an example adds a row to the result and no parameter. Without the transpose the inner lengths are 3 and 2, and the product is refused.

# %% [markdown]
# ## Step 11: reshape against transpose
#
# The cell reshapes and transposes the same table and compares shapes and values.
#
# **Say it aloud:** "reshape keeps the reading order and regroups; transpose makes each old row a column."
#
# **Predict first:** both results for `M = [[1, 2, 3], [4, 5, 6]]`. Do they have the same shape? The same values?

# %%
M = np.array([[1, 2, 3], [4, 5, 6]])          # <- edit me

R = M.reshape(M.shape[1], M.shape[0])
print("reshape  :", R.tolist(), " read in order:", R.reshape(-1).tolist())
print("transpose:", M.T.tolist(), " read in order:", M.T.reshape(-1).tolist())
print("same shape:", R.shape == M.T.shape, "  same values:", np.array_equal(R, M.T))
show("030_reshape_vs_transpose.png")

# %% [markdown]
# **What to notice.** Same shape, different values. The reshape leaves the reading order unchanged; the transpose changes it. A shape check passes for both.

# %% [markdown]
# ## Step 12: splitting features into attention heads
#
# The cell builds an input whose entries encode (position, feature), splits it into heads the correct way and the shortcut way, and prints one head from each.
#
# **Say it aloud:** "reshape D into H by D k, then move the head axis in front of the position axis."
#
# **Predict first:** with 2 positions and 4 features in 2 heads, which four numbers are in head 0 after the correct split? After the shortcut?

# %%
T_len, H, Dk = 2, 2, 2          # <- edit me: try T_len, H, Dk = 3, 2, 2
D = H * Dk

x = np.array([[[10 * (t + 1) + f for f in range(D)] for t in range(T_len)]])      # (1, T, D)
correct = x.reshape(1, T_len, H, Dk).transpose(0, 2, 1, 3)
shortcut = x.reshape(1, H, T_len, Dk)
print("x[0] =", x[0].tolist())
print("correct  head 0:", correct[0, 0].tolist(), " shape", correct.shape)
print("shortcut head 0:", shortcut[0, 0].tolist(), " shape", shortcut.shape)
print("same shape:", correct.shape == shortcut.shape, "  same values:", np.array_equal(correct, shortcut))
merged = correct.transpose(0, 2, 1, 3).reshape(1, T_len, D)
print("merge back equals x:", np.array_equal(merged, x))
show("030_head_split.png")

# %% [markdown]
# **What to notice.** The tens digit is one more than the position (the entry is `10·(t + 1) + f`) and the units digit is the feature. The correct head 0 holds units digits 0 and 1 for every position. The shortcut head 0 holds a run of the reading order, which mixes features of both heads. With `T_len = 3` the two results still have equal shapes.

# %% [markdown]
# ## Step 13: one attention step, and a plot of the weights
#
# The cell computes attention weights for one sentence with a padded last position, checks the batched code against `einsum`, and plots the weights of each head as a grid of numbers.
#
# Before exponentiating, the code subtracts the row maximum `m`. For a finite score, `exp(s_j - m) = exp(-m) * exp(s_j)`. The sum of these values has the same factor `exp(-m)`, so dividing by that sum cancels the factor in exact arithmetic. The code evaluates the shifted exponentials directly; each is at most 1. A padded score of `-inf` gives 0. The allowed padding choices leave a finite maximum in every row.
#
# **Say it aloud:** "scores at b, h, q, k: the dot product of query q with key k. Softmax over the last axis: each row of weights sums to one."
#
# **Predict first:** the shape of the scores for `B = 1`, `H = 2`, `T = 4`; and the weight that every query gives to the padded position.

# %%
seed = 3                      # <- edit me: another whole number gives other random vectors
padded_positions = 1          # <- edit me: 0, 1 or 2 padded positions at the end

B_, H_, T_, Dk_ = 1, 2, 4, 2
rng = np.random.default_rng(seed)
q = rng.normal(size=(B_, H_, T_, Dk_))
k = rng.normal(size=(B_, H_, T_, Dk_))
keep = np.arange(T_)[None, :] < T_ - padded_positions            # (B, T)
mask = keep[:, None, None, :]                                    # (B, 1, 1, T)

scores = q @ np.swapaxes(k, -2, -1) / math.sqrt(Dk_)
print("q", q.shape, " scores", scores.shape, " mask", mask.shape)
print("einsum gives the same scores:", bool(np.allclose(scores, np.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(Dk_))))
scores = np.where(mask, scores, -np.inf)
e = np.exp(scores - scores.max(axis=-1, keepdims=True))
attn = e / e.sum(axis=-1, keepdims=True)
print("row sums:", attn.sum(axis=-1).round(12).tolist())

fig, axes = plt.subplots(1, H_, figsize=(9.5, 4.2))
for h, ax in enumerate(axes):
    ax.imshow(attn[0, h], cmap="Greys", vmin=0, vmax=1)
    for qi in range(T_):
        for ki in range(T_):
            ax.text(ki, qi, f"{attn[0, h, qi, ki]:.2f}", ha="center", va="center",
                    color="white" if attn[0, h, qi, ki] > 0.55 else "black", fontsize=11)
    ax.set_title(f"head {h}: weights, shape (Tq, Tk) = ({T_}, {T_})")
    ax.set_xlabel("key position k")
    ax.set_ylabel("query position q")
    ax.set_xticks(range(T_))
    ax.set_yticks(range(T_))
fig.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** The scores have shape `(1, 2, 4, 4)`. Every row of each grid sums to 1, and the column of a padded key position is `0.00` in both heads: one `(B, 1, 1, T)` mask was reused for every head and every query. The numbers are written in the cells, so the plot does not depend on the shading.

# %% [markdown]
# ## Try it 1
#
# Predict the shape of each expression before running: `U + V`, `(U * V).sum(axis=0)`, `U @ np.swapaxes(V, -2, -1)`, with `U` of shape `(4, 1, 3)` and `V` of shape `(2, 3)`.
#
# **Worked answer.** `U + V`: `(4, 1, 3)` with `(1, 2, 3)` gives `(4, 2, 3)`. The product has that shape too; summing over axis 0 removes the 4: `(2, 3)`. `V` with its last two axes swapped is `(3, 2)`; `(1, 3)` with `(3, 2)` on the last two axes gives `(1, 2)`, and the leading 4 is carried: `(4, 1, 2)`.

# %%
U = np.zeros((4, 1, 3))
V = np.zeros((2, 3))
print((U + V).shape, (U * V).sum(axis=0).shape, (U @ np.swapaxes(V, -2, -1)).shape)

# %% [markdown]
# ## Try it 2
#
# Subtract from each **feature** of a `(3, 3)` table its mean over the examples, then subtract from each **example** its mean over the features. Which one needs `keepdims`?
#
# **Worked answer.** The mean over examples (axis 0) has shape `(3,)` and lines up with the last axis, the features: no `keepdims` needed. The mean over features (axis 1) must line up with the first axis, so it needs shape `(3, 1)`: use `keepdims=True`. Check: the column means of the first result and the row means of the second are all zero.

# %%
S = np.array([[1.0, 2.0, 6.0], [4.0, 5.0, 9.0], [7.0, 8.0, 3.0]])
by_feature = S - S.mean(axis=0)
by_example = S - S.mean(axis=1, keepdims=True)
print("column means after centering features:", by_feature.mean(axis=0).round(12).tolist())
print("row means after centering examples   :", by_example.mean(axis=1).round(12).tolist())
print("row means if keepdims is forgotten   :", (S - S.mean(axis=1)).mean(axis=1).round(6).tolist())

# %% [markdown]
# ## Try it 3
#
# Write an `einsum` string for "for each example, the dot product of its query vector with each of its key vectors", with queries of shape `(B, D)` and keys of shape `(B, K, D)`. Predict the output shape for `B = 2`, `K = 3`, `D = 4`.
#
# **Worked answer.** Index equation: `s_bk = Σ_d q_bd key_bkd`. String: `'bd,bkd->bk'`. Shape `(2, 3)`. The check compares with loops.

# %%
rng = np.random.default_rng(0)
queries = rng.integers(-2, 3, size=(2, 4))
keys = rng.integers(-2, 3, size=(2, 3, 4))
s = np.einsum("bd,bkd->bk", queries, keys)
loops = [[int(sum(queries[b, d] * keys[b, kk, d] for d in range(4))) for kk in range(3)] for b in range(2)]
print(s.shape, s.tolist(), " loops agree:", s.tolist() == loops)

# %% [markdown]
# ## Try it 4
#
# A `(2, 3, 4)` array `T` has entries `100·i + 10·j + k`. Where does the entry `123` go under `np.transpose(T, (2, 0, 1))`, and what is the new shape?
#
# **Worked answer.** New axis 0 is old axis 2, new axis 1 is old axis 0, new axis 2 is old axis 1. Shape `(4, 2, 3)`. The entry at old index `(i, j, k) = (1, 2, 3)` goes to new index `(k, i, j) = (3, 1, 2)`.

# %%
T = np.array([[[100 * i + 10 * j + k for k in range(4)] for j in range(3)] for i in range(2)])
P = np.transpose(T, (2, 0, 1))
print(P.shape, " P[3, 1, 2] =", P[3, 1, 2])
print("a reshape to (4, 2, 3) equals the transpose:", np.array_equal(T.reshape(4, 2, 3), P), "  its row [0, 0] is", T.reshape(4, 2, 3)[0, 0].tolist(), "against", P[0, 0].tolist())

# %% [markdown]
# ## Try it 5
#
# A dense layer maps `D = 4` features to `H = 6` hidden units and is applied to an input of shape `(B, T, D) = (5, 7, 4)`. Predict the output shape and the number of parameters. Then check that the layer applied to one position alone gives the same numbers.
#
# **Worked answer.** The layer replaces the last axis: `(5, 7, 6)`. Parameters: `6·4 + 6 = 30`, whatever `B` and `T` are.

# %%
rng = np.random.default_rng(1)
W6 = rng.normal(size=(6, 4))
b6 = rng.normal(size=6)
inp = rng.normal(size=(5, 7, 4))
out = inp @ W6.T + b6
print(out.shape, " parameters:", W6.size + b6.size, " one position alone agrees:", bool(np.allclose(out[2, 5], W6 @ inp[2, 5] + b6)))
