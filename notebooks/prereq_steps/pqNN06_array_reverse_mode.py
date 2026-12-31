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
# # Prereq NN06 workbench: array reverse mode
#
# Companion to [neural-network chapter 06](../../prereq/research/neural_networks/06_array_reverse_mode.md). It follows the chapter's order: the inner product and the seed, broadcasting and its reverse, sums and means, the matrix product, reshape and transpose, entrywise functions, a small array tape with shared parents, row lookup with repeats, the affine layer, the cost of forward mode against reverse mode, and gradient checks.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output shows.
#
# **What you can change.** Every value marked `# <- edit me`.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy and Matplotlib. It writes only into a temporary folder that it deletes at the end.

# %% [markdown]
# ## Step 0: set up and two helpers
#
# This cell imports the libraries, loads the chapter's figure script by its file path, draws the figures into a temporary folder, and defines two helpers. `unbroadcast(gradient, shape)` sums an output-shaped sensitivity down to a parent's shape (it mirrors `_unbroadcast` in `prereq/research/neural_networks/array_autodiff/engine.py`). `nudge(phi, X)` returns the slope of the scalar function `phi` with respect to every entry of `X` by moving one entry at a time; it uses no reverse rule, so it serves as the outside check.
#
# **Say it aloud:** "nudge moves one entry up by h and down by h, and divides the change of phi by two h."
#
# **Predict first:** how many figures does the chapter show?

# %%
import importlib.util
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fNN06.py"
spec = importlib.util.spec_from_file_location("fNN06", script)
fNN06 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fNN06)

figure_folder = Path(tempfile.mkdtemp(prefix="pqNN06_"))
figure_paths = {p.name: p for p in fNN06.make(figure_folder)}
# %matplotlib inline
print(len(figure_paths), "figures:", sorted(figure_paths))


def show(name):
    """Display one of the chapter's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


def unbroadcast(gradient, shape):
    """Sum an output-shaped sensitivity down to a parent of the given shape."""
    while gradient.ndim > len(shape):                    # axes that broadcasting added in front
        gradient = np.sum(gradient, axis=0)
    for axis, size in enumerate(shape):                  # axes of length one that were stretched
        if size == 1 and gradient.shape[axis] != 1:
            gradient = np.sum(gradient, axis=axis, keepdims=True)
    return np.array(gradient, dtype=np.float64)


def nudge(phi, X, h=1e-6):
    """Central-difference slope of the scalar phi with respect to every entry of X."""
    out = np.zeros_like(X, dtype=np.float64)
    for index in np.ndindex(*X.shape):
        E = np.zeros_like(X, dtype=np.float64)
        E[index] = h
        out[index] = (phi(X + E) - phi(X - E)) / (2 * h)
    return np.round(out, 6) + 0.0


# %% [markdown]
# **What to notice.** Eight figures were drawn. Every later cell that shows a figure reads it from this fresh set, so the pictures always match the script.

# %% [markdown]
# ## Step 1: the inner product and the seed
#
# The cell computes the Frobenius inner product `sum(U * V)` with loops and in one line, then applies four seeds to a map with three inputs and two outputs, `y0 = x0*x1`, `y1 = x1 + x2*x2`.
#
# **Say it aloud:** "the inner product of U and V is the sum over every position of U there times V there." "A seed gives one weight to each output."
#
# **Predict first:** at `x = (2, 3, -1)` the Jacobian is `[[3, 2, 0], [0, 1, -2]]`. What does the seed `(2, -1)` return?

# %%
U = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])      # <- edit me
V = np.array([[-1.0, 0.0, 2.0], [1.0, -2.0, 0.0]])    # <- edit me
total = 0.0
for i in range(U.shape[0]):
    for j in range(U.shape[1]):
        total = total + U[i, j] * V[i, j]
print("inner product, loops:", total, "  one line:", float(np.sum(U * V)))

x = np.array([2.0, 3.0, -1.0])                        # <- edit me


def vjp(x, g):
    bar = np.zeros(3)
    bar[0] += g[0] * x[1]          # y0 = x0*x1 uses x0 with slope x1
    bar[1] += g[0] * x[0]          # y0 uses x1 with slope x0
    bar[1] += g[1] * 1.0           # y1 = x1 + x2*x2 uses x1 with slope 1
    bar[2] += g[1] * 2.0 * x[2]    # y1 uses x2 with slope 2*x2
    return bar


for seed in ([1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, -1.0]):   # <- edit me
    print("seed", seed, "->", vjp(x, np.array(seed)).tolist())
show("NN06_seed_jacobian.png")

# %% [markdown]
# **What to notice.** The inner product is −1 both ways. Seed `(1, 0)` returns row 0 of the Jacobian, seed `(0, 1)` row 1, seed `(1, 1)` their sum, and seed `(2, −1)` returns `(6, 3, 2)`. One backward pass returns one weighted sum of rows; the function `vjp` never built the table.

# %% [markdown]
# ## Step 2: broadcasting forward, summing backward
#
# `Y = X + b` with `X` of shape `(2, 3)` and `b` of shape `(3,)`. The loop adds each output's sensitivity into the entry of `b` that the output read. The one-line form is `G.sum(axis=0)`.
#
# **Say it aloud:** "bar b equals G summed over axis zero: add the sensitivities of all the copies."
#
# **Predict first:** with `G = [[1, -1, 2], [0, 3, -2]]`, what is `bar_b`?

# %%
X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
b = np.array([10.0, 20.0, 30.0])
G = np.array([[1.0, -1.0, 2.0], [0.0, 3.0, -2.0]])    # <- edit me
bar_b = np.zeros(3)
for i in range(2):
    for j in range(3):
        bar_b[j] += G[i, j]                # output (i, j) read b[j]
print("loops   :", bar_b.tolist())
print("one line:", G.sum(axis=0).tolist())
print("helper  :", unbroadcast(G, b.shape).tolist())
print("nudged  :", nudge(lambda value: float(np.sum(G * (X + value))), b).tolist())
show("NN06_broadcast_and_reduce.png")

# %% [markdown]
# **What to notice.** All four lines print `[1.0, 2.0, 0.0]`: each entry is the sum of one column of `G`. In the figure's top row, the two hatched cells of `G` are the two uses of `b[1]`.

# %% [markdown]
# ## Step 3: the same example without the rule
#
# Three wrong rules: return `G` unchanged, keep one row, or average.
#
# **Say it aloud:** "a copy is reversed by a sum, not by a mean."
#
# **Predict first:** `b - 0.1 * G` with `b` of shape `(3,)` and `G` of shape `(2, 3)`: an error, or a result? Of which shape?

# %%
updated = b - 0.1 * G
print("b - 0.1 * G has shape", updated.shape, " (b had shape", b.shape, ")")
try:
    b_copy = b.copy()
    b_copy -= 0.1 * G
except ValueError as error:
    print("in-place update: ValueError:", error)
print("one row, G[0]    :", G[0].tolist())
print("mean, G.mean(0)  :", G.mean(axis=0).tolist())
print("sum,  G.sum(0)   :", G.sum(axis=0).tolist())

# %% [markdown]
# **What to notice.** No error on the first line: the "updated bias" silently has shape `(2, 3)`. Only the in-place form refuses. Keeping one row has the right shape and wrong values; the mean is half of the truth because there are two rows.

# %% [markdown]
# ## Step 4: sums and means, undone
#
# A sum over axes removes them. The reverse rule puts each removed axis back with length one (`np.expand_dims`), broadcasts to the input's shape, and for a mean divides by the number of entries in each group.
#
# **Say it aloud:** "every member receives its group's sensitivity; for a mean, divided by the count."
#
# **Predict first:** input shape `(2, 4, 3)`, reduced over axes `(0, 2)`. What is the output shape, and how many entries are in each group?

# %%
X3 = np.arange(24, dtype=np.float64).reshape(2, 4, 3)
axes = (0, 2)                                         # <- edit me: try (1,) or (0, 1)
Y = X3.sum(axis=axes)
seed = np.arange(1, Y.size + 1, dtype=np.float64).reshape(Y.shape) * 6.0
expanded = seed
for a in axes:
    expanded = np.expand_dims(expanded, a)
    print("expand_dims at axis", a, "-> shape", expanded.shape)
full = np.broadcast_to(expanded, X3.shape)
count = int(np.prod([X3.shape[a] for a in axes]))
print("output shape", Y.shape, "  entries per group:", count)
print("sum  rule equals nudged:", np.array_equal(full, nudge(lambda value: float(np.sum(seed * value.sum(axis=axes))), X3)))
print("mean rule equals nudged:", np.allclose(full / count, nudge(lambda value: float(np.sum(seed * value.mean(axis=axes))), X3), atol=1e-6))

# %% [markdown]
# **What to notice.** The output shape is `(4,)` and each group has 2 times 3 = 6 entries. The axes go back at positions 0 and 2, giving `(1, 4, 1)`, and both rules agree with nudging. In the figure of step 2, the bottom row shows this rule on a 2 by 3 array.

# %% [markdown]
# ## Step 5: the matrix product, entry by entry and in one line
#
# `C = A @ B`. The triple loop visits every product `A[i, l] * B[l, j]`, which reaches the scalar with weight `G[i, j]`.
#
# **Say it aloud:** "bar A equals G times B transpose: m by n, times n by k, gives m by k." "bar B equals A transpose times G: k by m, times m by n, gives k by n."
#
# **Predict first:** with `A = [[2, -1]]`, `B = [[1, 0, 2], [-1, 3, 1]]`, `G = [[1, -2, 3]]`, compute `bar_A[0, 0]` by hand.

# %%
A = np.array([[2.0, -1.0]])                           # <- edit me (keep the inner sizes equal)
B = np.array([[1.0, 0.0, 2.0], [-1.0, 3.0, 1.0]])
G = np.array([[1.0, -2.0, 3.0]])
m, k = A.shape
n = B.shape[1]
bar_A, bar_B = np.zeros((m, k)), np.zeros((k, n))
for i in range(m):
    for l in range(k):
        for j in range(n):
            bar_A[i, l] += G[i, j] * B[l, j]
            bar_B[l, j] += A[i, l] * G[i, j]
print("loops    bar_A:", bar_A.tolist(), "  bar_B:", bar_B.tolist())
print("one line bar_A:", (G @ B.T).tolist(), "  bar_B:", (A.T @ G).tolist())
print("nudged   bar_A:", nudge(lambda value: float(np.sum(G * (value @ B))), A).tolist(),
      "  bar_B:", nudge(lambda value: float(np.sum(G * (A @ value))), B).tolist())
show("NN06_matmul_shapes.png")
show("NN06_matmul_entries.png")

# %% [markdown]
# **What to notice.** `bar_A[0, 0] = 1·1 + (−2)·0 + 3·2 = 7`, and the three methods agree on `[[7, −4]]` and `[[2, −4, 6], [−1, 2, −3]]`. In the first figure the inner sizes always touch. The second figure shows one entry of the chapter's larger example.

# %% [markdown]
# ## Step 6: square matrices hide wrong formulas; reshape and transpose
#
# First, three wrong formulas on 2 by 2 arrays. Then the reverse rules of reshape (reshape back) and transpose (the inverse permutation, `np.argsort(axes)`).
#
# **Say it aloud:** "the reverse of a transpose with axes is a transpose with argsort of axes."
#
# **Predict first:** for `axes = (1, 2, 0)`, what is the inverse permutation?

# %%
A2 = np.array([[1.0, 2.0], [3.0, 4.0]])
B2 = np.array([[0.0, 1.0], [5.0, -1.0]])
G2 = np.array([[1.0, 0.0], [2.0, -1.0]])
print("nudged            :", nudge(lambda value: float(np.sum(G2 * (value @ B2))), A2).tolist())
print("G @ B.T (correct) :", (G2 @ B2.T).tolist())
print("B.T @ G (wrong)   :", (B2.T @ G2).tolist())
print("G @ B   (wrong)   :", (G2 @ B2).tolist())

T = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
axes = (1, 2, 0)                                      # <- edit me: any ordering of 0, 1, 2
Z = T.transpose(axes)
inverse = tuple(int(a) for a in np.argsort(axes))
GZ = np.arange(24, dtype=np.float64).reshape(Z.shape) * 0.5
bar_T = GZ.transpose(inverse)
print("Z shape", Z.shape, "  inverse permutation", inverse, "  bar_T shape", bar_T.shape)
print("adjoint identity:", float(np.sum(GZ * Z)), "=", float(np.sum(bar_T * T)))
Xr = np.arange(6, dtype=np.float64).reshape(2, 3)
Gr = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
print("reshape back:", Gr.reshape(Xr.shape).tolist())

# %% [markdown]
# **What to notice.** On square arrays the wrong formulas run and return other numbers; only `G @ B.T` equals the nudged answer. `argsort` returns the positions of the labels 0, 1 and 2 in `(1, 2, 0)`: `(2, 0, 1)`. Reading the current axes in that order restores original order `(0, 1, 2)`. Thus `bar_T` has the shape of `T`, and the two inner products are equal (1909).

# %% [markdown]
# ## Step 7: entrywise functions, a mean, and a shared bias
#
# The tanh rule multiplies entry by entry. Then a mean of binary losses over three examples, and the gradient of one bias added to all three logits.
#
# **Say it aloud:** "bar X equals G times one minus Y squared, entry by entry: no sum."
#
# **Predict first:** the three sensitivities of the logits already contain the factor 1/3. Is the bias gradient their sum or their mean?

# %%
X = np.array([[0.5, -1.0], [2.0, 0.0]])               # <- edit me
G = np.array([[1.0, 2.0], [-1.0, 0.5]])
Y = np.tanh(X)
print("tanh rule:", np.round(G * (1.0 - Y * Y), 6).tolist())
print("nudged   :", nudge(lambda value: float(np.sum(G * np.tanh(value))), X).tolist())

z = np.array([[2.0], [-1.0], [0.0]])
y = np.array([[1.0], [0.0], [1.0]])
N = z.shape[0]
bar_z = (1.0 / N) * (1.0 / (1.0 + np.exp(-z)) - y)


def mean_loss(shift):
    zz = z + shift
    return float(np.mean(np.maximum(zz, 0) - zz * y + np.log1p(np.exp(-np.abs(zz)))))


print("bar_z            :", np.round(bar_z.ravel(), 6).tolist())
print("bias: sum        :", round(float(bar_z.sum()), 6))
print("bias: mean       :", round(float(bar_z.mean()), 6), " (divides by N twice)")
print("bias: nudged     :", nudge(mean_loss, np.array([0.0])).tolist())

# %% [markdown]
# **What to notice.** The tanh rule agrees with nudging at all four entries. The bias gradient is the sum, −0.116754; the mean is three times too small.

# %% [markdown]
# ## Step 8: a small array tape, and a node used several times
#
# The class records each operation as (value, parent handles, pullback) and walks the records backward, adding each contribution into its parent's adjoint. The example is the chapter's fourth: `q = x*x`, `qq = q + q`, `total = qq + x`, `loss = sum(total)`.
#
# **Say it aloud:** "add the contribution into the parent's adjoint."
#
# **Predict first:** at `x = (1, -2)` the loss is the sum of `2x² + x`. What is its gradient?

# %%
class Tape:
    """A small array tape. Each record is (value, parent handles, pullback)."""

    def __init__(self):
        self.records = []

    def _append(self, value, parents=(), pullback=None):
        snapshot = np.array(value, dtype=np.float64)          # an owned copy
        snapshot.flags.writeable = False
        self.records.append((snapshot, parents, pullback))
        return len(self.records) - 1

    def leaf(self, value):
        return self._append(value)

    def value(self, node):
        return self.records[node][0].copy()

    def add(self, left, right):
        a, b = self.records[left][0], self.records[right][0]
        return self._append(a + b, (left, right), lambda g: (unbroadcast(g, a.shape), unbroadcast(g, b.shape)))

    def mul(self, left, right):
        a, b = self.records[left][0], self.records[right][0]
        return self._append(a * b, (left, right), lambda g: (unbroadcast(g * b, a.shape), unbroadcast(g * a, b.shape)))

    def matmul(self, left, right):
        a, b = self.records[left][0], self.records[right][0]
        return self._append(a @ b, (left, right), lambda g: (g @ b.T, a.T @ g))

    def sum(self, node):
        a = self.records[node][0]
        return self._append(a.sum(), (node,), lambda g: (np.broadcast_to(g, a.shape),))

    def backward(self, output, seed=1.0, overwrite=False):
        adjoints = [np.zeros_like(value) for value, _, _ in self.records]
        adjoints[output] = np.array(seed, dtype=np.float64)
        for index in range(len(self.records) - 1, -1, -1):
            value, parents, pullback = self.records[index]
            if parents:
                for parent, contribution in zip(parents, pullback(adjoints[index])):
                    if overwrite:
                        adjoints[parent] = np.array(contribution, dtype=np.float64)   # the planted bug
                    else:
                        adjoints[parent] = adjoints[parent] + contribution
        return adjoints


t = Tape()
source = np.array([1.0, -2.0])                        # <- edit me
x = t.leaf(source)
q = t.mul(x, x)
qq = t.add(q, q)
total = t.add(qq, x)
loss = t.sum(total)
expected = (4 * source + 1).tolist()
source[:] = 99.0                                      # the caller overwrites its own array
print("recorded input", t.value(x).tolist(), "  loss", t.value(loss).item())
print("gradient      ", t.backward(loss)[x].tolist(), "  expected 4x + 1 =", expected)
print("seed 2        ", t.backward(loss, seed=2.0)[x].tolist())
print("with overwrite", t.backward(loss, overwrite=True)[x].tolist(), " <- the control: wrong")

# %% [markdown]
# **What to notice.** The gradient is `4x + 1 = (5, −7)`. The tape kept its own copy of the input, so writing 99 into the caller's array changed nothing. Seed 2 doubles the result; a second call does not add to the first. With the planted bug (assignment in place of addition at every node) the result is `(1, −2)`. That is not the last contribution of the correct trace, `(2, −4)`: the bug first lets the second use of `q` overwrite the first, so `bar_q` stays `(1, 1)` in place of `(2, 2)`, and then each slot of `x * x` overwrites `bar_x` with `(1, 1) * (1, −2) = (1, −2)`.

# %% [markdown]
# ## Step 9: row lookup with a repeated index
#
# `Y = W[ids]` reads rows of a table. Its reverse rule adds each output row's sensitivity into the row it read: scatter-add, `np.add.at`.
#
# **Say it aloud:** "add G into bar W at the rows ids, once per occurrence."
#
# **Predict first:** with `ids = (2, 0, 2)` and `G` rows `(1, 10)`, `(2, 20)`, `(3, 30)`, what is row 2 of `bar_W`?

# %%
W = np.arange(8, dtype=np.float64).reshape(4, 2)
ids = np.array([2, 0, 2])                             # <- edit me
G = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
scatter = np.zeros_like(W)
np.add.at(scatter, ids, G)
buffered = np.zeros_like(W)
buffered[ids] += G
print("np.add.at     :", scatter.tolist())
print("bar[ids] += G :", buffered.tolist())
print("nudged        :", nudge(lambda value: float(np.sum(G * value[ids])), W).tolist())
show("NN06_scatter_add.png")

# %% [markdown]
# **What to notice.** Row 2 is `(1, 10) + (3, 30) = (4, 40)` with `np.add.at`, which agrees with nudging. The buffered `+=` keeps only `(3, 30)` and raises nothing. Rows that were never read keep zero.

# %% [markdown]
# ## Step 10: the affine layer, one rule per line
#
# `L = sum((X @ W.T + b − T)²) / (2N)` with N = 2, D = 3, H = 1: the chapter's third worked example.
#
# **Say it aloud:** "bar W equals G transpose times X; bar b equals G summed over the rows; bar X equals G times W; where G equals R over N."
#
# **Predict first:** the residuals are 0 and 12 and N = 2. What is `G`, and what is `bar_b`?

# %%
X = np.array([[1.0, 2.0, -1.0], [3.0, -2.0, 4.0]])
W = np.array([[2.0, -1.0, 1.0]])                      # <- edit me
b = np.array([[1.0]])
T = np.array([[0.0], [1.0]])
N = X.shape[0]


def layer_loss(W_value, b_value, X_value):
    R = X_value @ W_value.T + b_value - T
    return float(np.sum(R * R) / (2 * N))


R = X @ W.T + b - T
G = R / N                                             # (N, H)
bar_b = G.sum(axis=0, keepdims=True)                  # (1, H)
bar_W = G.T @ X                                       # (H, D)
bar_X = G @ W                                         # (N, D)
print("L", layer_loss(W, b, X), "  G", G.ravel().tolist())
print("bar_W", bar_W.tolist(), "  nudged", nudge(lambda v: layer_loss(v, b, X), W).tolist())
print("bar_b", bar_b.tolist(), "  nudged", nudge(lambda v: layer_loss(W, v, X), b).tolist())
print("bar_X", bar_X.tolist(), "  nudged", nudge(lambda v: layer_loss(W, b, v), X).tolist())
show("NN06_graph_shapes.png")

# %% [markdown]
# **What to notice.** `G = (0, 6)`, `bar_b = 6`, `bar_W = (18, −12, 24)` and `bar_X` has rows `(0, 0, 0)` and `(12, −6, 6)`, all confirmed by nudging. In the figure every backward label has the shape of the box it points at; only `b` needed a sum, because only `b` was broadcast.

# %% [markdown]
# ## Step 11: the cost of forward mode against reverse mode (a plot you can change)
#
# The figure script has a function `_costs(D, H, N)` that returns, for a two-layer network with a scalar loss: the number of parameters, the multiplications of one value pass, of reverse mode (all gradients), and of forward mode (all gradients). The cell plots them for a list of hidden widths.
#
# **Say it aloud:** "reverse mode costs a few value passes; forward mode costs one pass per parameter."
#
# **Predict first:** if the hidden width doubles, what happens to the ratio of forward-mode cost to reverse-mode cost?

# %%
D, N = 3, 5                                           # <- edit me
widths = [2, 4, 8, 16, 32, 64, 128]                   # <- edit me
rows = [fNN06._costs(D, H, N) for H in widths]
for H, (P, value, reverse, forward) in zip(widths, rows):
    print(f"H = {H:4d}  parameters = {P:5d}  value = {value:6d}  reverse = {reverse:7d}  forward = {forward:10d}"
          f"  reverse/value = {reverse / value:.2f}  forward/reverse = {forward / reverse:.1f}")
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.loglog([r[0] for r in rows], [r[1] for r in rows], "^:", color="#777777", label="one value pass")
ax.loglog([r[0] for r in rows], [r[2] for r in rows], "o-", color="#0072B2", label="reverse mode, all gradients")
ax.loglog([r[0] for r in rows], [r[3] for r in rows], "s--", color="#D55E00", label="forward mode, all gradients")
ax.set_xlabel("number of parameters")
ax.set_ylabel("scalar multiplications")
ax.set_title("One scalar loss: cost of all parameter derivatives")
ax.grid(True, color="#dddddd")
ax.legend()
plt.show()
plt.close(fig)

# %% [markdown]
# **What to notice.** The column `reverse/value` stays between 2.5 and 2.8 for every width. The column `forward/reverse` is close to the number of parameters, so it roughly doubles when the width doubles. On the plot the reverse line is approximately parallel to the value line and the forward line is steeper.

# %% [markdown]
# ## Step 12: which fixture catches which fault, and the dot-product test
#
# The cell plants two faults in the affine layer's gradient and compares with nudging on a batch of one and on a batch of three. Then it runs the dot-product test, `sum(G * J(H)) = sum(J*(G) * H)`, on a correct and a wrong matmul rule.
#
# **Say it aloud:** "a fixture detects a fault when the comparison fails with the fault planted."
#
# **Predict first:** which of "missing bias sum" and "double average" can a batch of one example detect?

# %%
def passes(actual, reference, atol=1e-8, rtol=1e-5):
    if actual.shape != reference.shape:
        return False
    if not (np.isfinite(actual).all() and np.isfinite(reference).all()):
        return False
    if not (np.isfinite(atol) and np.isfinite(rtol) and atol > 0 and rtol > 0):
        return False
    with np.errstate(over="ignore", invalid="ignore"):
        difference = np.abs(actual - reference)
        allowance = atol + rtol * np.maximum(np.abs(actual), np.abs(reference))
    return bool(np.all(np.isfinite(difference) & np.isfinite(allowance)
                       & (difference <= allowance)))


def audit(N, D, H, fault):
    X, T2 = rng.standard_normal((N, D)), rng.standard_normal((N, H))
    W2, b2 = rng.standard_normal((H, D)), rng.standard_normal((1, H))
    loss = lambda Wv, bv: float(np.sum((X @ Wv.T + bv - T2) ** 2) / (2 * N))
    G = (X @ W2.T + b2 - T2) / N
    bar_b, bar_W = G.sum(axis=0, keepdims=True), G.T @ X
    if fault == "missing bias sum":
        bar_b = G[:1]
    if fault == "double average":
        bar_W, bar_b = bar_W / N, bar_b / N
    ok = passes(bar_W, nudge(lambda v: loss(v, b2), W2), atol=1e-5) and passes(bar_b, nudge(lambda v: loss(W2, v), b2), atol=1e-5)
    return "passes" if ok else "DETECTED"


for fault in (None, "missing bias sum", "double average"):
    rng = np.random.default_rng(3)  # identical inputs for the baseline and each fault
    print(f"{str(fault):18s}  N = 1: {audit(1, 2, 3, fault):9s}  N = 3: {audit(3, 2, 4, fault)}")   # <- edit me: the sizes

H1, G1 = rng.standard_normal((2, 3)), rng.standard_normal((2, 3))
B1 = rng.standard_normal((3, 3))
left = float(np.sum(G1 * (H1 @ B1)))
print("dot-product test, G @ B.T:", abs(left - float(np.sum((G1 @ B1.T) * H1))) < 1e-12)
print("dot-product test, G @ B  :", abs(left - float(np.sum((G1 @ B1) * H1))) < 1e-12)
show("NN06_audit_matrix.png")

# %% [markdown]
# **What to notice.** Resetting the generator for each fault reuses the same numerical fixtures, including the no-fault baseline. The gate checks shapes, finite inputs, finite positive tolerances and finite comparison arithmetic. The correct code passes both fixtures. With one example both faults pass: one row is the whole batch, and dividing by 1 changes nothing. With three examples both are detected. The dot-product test accepts `G @ B.T` and rejects `G @ B` on a square `B`, where the shapes alone could not tell.

# %% [markdown]
# ## Try it 1: a column broadcast over the columns
#
# `Y = X + c` with `X` of shape `(2, 3)` and `c` of shape `(2, 1)`. With `G = [[1, -1, 2], [0, 3, -2]]`, find `bar_c` by hand, then run the cell.

# %%
X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
c = np.array([[10.0], [20.0]])
G = np.array([[1.0, -1.0, 2.0], [0.0, 3.0, -2.0]])
print("helper:", unbroadcast(G, c.shape).tolist(), "  one line:", G.sum(axis=1, keepdims=True).tolist())
print("nudged:", nudge(lambda value: float(np.sum(G * (X + value))), c).tolist())

# %% [markdown]
# **Worked answer.** `c[0]` is used by the three entries of row 0, so `bar_c[0] = 1 − 1 + 2 = 2`; `c[1]` by row 1, so `bar_c[1] = 0 + 3 − 2 = 1`. The stretched axis is axis 1, so the sum is over axis 1, and `keepdims=True` keeps the shape `(2, 1)`.

# %% [markdown]
# ## Try it 2: a mean over axis 0
#
# `Y = X.mean(axis=0)` with `X` of shape `(2, 3)` and seed `g = (3, 6, 9)`. Find `bar_X` by hand, then run the cell.

# %%
g = np.array([3.0, 6.0, 9.0])
bar_X = np.broadcast_to(np.expand_dims(g, 0), X.shape) / X.shape[0]
print("rule  :", bar_X.tolist())
print("nudged:", nudge(lambda value: float(np.sum(g * value.mean(axis=0))), X).tolist())

# %% [markdown]
# **Worked answer.** Each column's mean has 2 members, so each member receives its column's seed divided by 2: both rows are `(1.5, 3, 4.5)`.

# %% [markdown]
# ## Try it 3: a matrix product by hand
#
# `A = [[1], [2]]`, `B = [[3, -1]]`, `G = [[1, 0], [2, 1]]`. Find `bar_A` and `bar_B` by hand (say the shapes aloud), then run the cell.

# %%
A = np.array([[1.0], [2.0]])
B = np.array([[3.0, -1.0]])
G = np.array([[1.0, 0.0], [2.0, 1.0]])
print("bar_A = G @ B.T:", (G @ B.T).tolist(), "  bar_B = A.T @ G:", (A.T @ G).tolist())
print("phi:", float(np.sum(G * (A @ B))), "  sum(bar_A * A):", float(np.sum((G @ B.T) * A)), "  sum(bar_B * B):", float(np.sum((A.T @ G) * B)))

# %% [markdown]
# **Worked answer.** `bar_A`: "two by two, times two by one, gives two by one": `[[1·3 + 0·(−1)], [2·3 + 1·(−1)]] = [[3], [5]]`. `bar_B`: "one by two, times two by two, gives one by two": `[[1·1 + 2·2, 1·0 + 2·1]] = [[5, 2]]`. The three printed numbers are all 13: the map is linear in each operand, so pairing each gradient with its operand returns phi.

# %% [markdown]
# ## Try it 4: one row looked up three times
#
# With `ids = (1, 1, 1)` and the `G` below, what is `bar_W`? What does the buffered `+=` give?

# %%
W = np.arange(8, dtype=np.float64).reshape(4, 2)
ids = np.array([1, 1, 1])
G = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
scatter = np.zeros_like(W)
np.add.at(scatter, ids, G)
buffered = np.zeros_like(W)
buffered[ids] += G
print("np.add.at:", scatter.tolist())
print("buffered :", buffered.tolist())

# %% [markdown]
# **Worked answer.** Row 1 receives all three rows of `G`: `(1 + 2 + 3, 10 + 20 + 30) = (6, 60)`; every other row is zero. The buffered form keeps the last one only, `(3, 30)`.

# %% [markdown]
# ## Try it 5: a cube on the tape
#
# Record `loss = sum(x * x * x)` on the tape of step 8 at `x = (1, -2)`. Predict the gradient, then run the cell. How many contributions does `x` receive?

# %%
t = Tape()
x = t.leaf(np.array([1.0, -2.0]))
square = t.mul(x, x)
cube = t.mul(square, x)
loss = t.sum(cube)
print("loss", t.value(loss).item(), "  gradient", t.backward(loss)[x].tolist())

# %% [markdown]
# **Worked answer.** The loss is `1 + (−8) = −7`. The gradient is `3x² = (3, 12)`. `x` receives three contributions: one from the second slot of `cube` (the value of `square`, which is `x²`) and two from the two slots of `square` (each `x` times the sensitivity `x` of `square`): `x² + x² + x² = 3x²`.

# %% [markdown]
# ## Clean up
#
# The cell deletes the temporary folder that held the figure files.
#
# **Say it aloud:** "remove the tree at figure folder."
#
# **Predict first:** what does the cell print?

# %%
shutil.rmtree(figure_folder)
print("temporary folder removed:", not figure_folder.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote remains on disk.
