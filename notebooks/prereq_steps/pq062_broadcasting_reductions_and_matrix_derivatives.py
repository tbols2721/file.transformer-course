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
# # Prereq 062 workbench: broadcasting, reductions and matrix derivatives
#
# Companion to [lesson 062](../../prereq/lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: two arrays for an inner product, the steps of a gradient check, pairs of shapes to broadcast, the column and row of the broadcast picture, a source and target shape, a table and an axis to reduce, the shapes of a matrix product, the vectors of an outer product, softmax scores and a target class, and a learning rate. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports, the lesson's figure script, and the gradient checker
#
# This cell loads the tools, loads the lesson's figure script `code/prereq_steps/figures/f062.py` by its path, and defines `numeric_grad`, the central-difference check used in every later step.
#
# **Say it aloud:** "G at index is f with that entry raised by h, minus f with it lowered by h, over two h."
#
# **Predict first:** `numeric_grad` is applied to `f(X) = half the sum of squares` at `X = [[1, 2], [3, 4]]`. What array should it return?

# %%
import importlib.util
import math
import shutil
import tempfile
import warnings
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f062.py"
spec = importlib.util.spec_from_file_location("f062", script)
f062 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f062)

TMP = Path(tempfile.mkdtemp(prefix="pq062_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


def numeric_grad(f, X, h=1e-5):
    """Central-difference gradient of the number f(X) with respect to every entry of the float array X."""
    G = np.zeros_like(X)
    for index in np.ndindex(X.shape):
        old = X[index]
        X[index] = old + h
        up = f(X)
        X[index] = old - h
        down = f(X)
        X[index] = old
        G[index] = (up - down) / (2 * h)
    return G


X = np.array([[1.0, 2.0], [3.0, 4.0]])
print(numeric_grad(lambda X: 0.5 * np.sum(X * X), X).round(6))

# %% [markdown]
# **What to notice.** The gradient of half the sum of squares is `X` itself, and the result has the shape of `X`. `numeric_grad` changes one entry at a time and puts it back.

# %% [markdown]
# ## Step 1: the inner product of two arrays, and what a gradient predicts
#
# The cell computes the inner product of two arrays (entry by entry, then add), contrasts it with the matrix product, and compares the change in a loss with the gradient's prediction for a shrinking change.
#
# **Say it aloud:** "the inner product of U and V is the sum of the entrywise products: one number."
#
# **Predict first:** the inner product of `[[1, 2], [3, 4]]` and `[[5, 6], [7, 8]]`. Then: when the change shrinks by ten, by what factor does the remainder shrink?

# %%
U = np.array([[1.0, 2.0], [3.0, 4.0]])   # <- edit me
V = np.array([[5.0, 6.0], [7.0, 8.0]])   # <- edit me (same shape as U)
print("inner product np.sum(U * V):", np.sum(U * V))
print("matrix product U @ V (a different thing):", (U @ V).tolist())

loss = lambda X: 0.5 * np.sum(X * X)
X = np.array([[1.0, 2.0], [3.0, 4.0]])
G = X
D = np.array([[0.1, 0.0], [0.0, -0.2]])   # <- edit me: the direction of the change
for scale in [1.0, 0.1, 0.01]:
    dX = scale * D
    dL = loss(X + dX) - loss(X)
    predicted = np.sum(G * dX)
    print(f"scale {scale:5}: dL = {dL:+.8f} | <G, dX> = {predicted:+.8f} | remainder = {dL - predicted:.2e}")

# %% [markdown]
# **What to notice.** The inner product is one number (70 for the default arrays); the matrix product is a matrix. The remainder shrinks by 100 when the change shrinks by 10: it is second order, which is what the definition of the gradient requires.

# %% [markdown]
# ## Step 2: a gradient check has a best step
#
# The cell estimates one gradient entry with several steps `h`, then draws the lesson's error-against-step picture for the softmax cross-entropy loss with your scores. The plot uses the unshifted loss calculation of lesson snippet 062-26; keep edited scores moderate to avoid overflow.
#
# **Say it aloud:** "too large a step measures the slope over a wide interval; too small a step drowns in rounding."
#
# **Predict first:** which of `h = 1e-1, 1e-5, 1e-11, 1e-15` gives the worst estimate of a gradient entry whose true value is 4?

# %%
steps = [1e-1, 1e-5, 1e-11, 1e-15]   # <- edit me
X = np.array([[1.0, 2.0], [3.0, 4.0]])
for h in steps:
    estimate = numeric_grad(lambda X: 0.5 * np.sum(X * X), X, h=h)[1, 1]
    print(f"h = {h:.0e}: estimate = {estimate:.10f} | error = {abs(estimate - 4.0):.1e}")

scores = (2.0, 1.0, 0.0)   # <- edit me
target = 0                 # <- edit me: index of the correct class
show(f062._fd_error, z=scores, target=target)

# %% [markdown]
# **What to notice.** For the quadratic loss the central difference has no truncation error, so only rounding shows: the smallest step is the worst. In the picture (a loss that is not quadratic) the error first falls like `h²` and then rises like `1/h`; the best step is near `1e-5`.

# %% [markdown]
# ## Step 3: the broadcasting algorithm on your shapes
#
# The cell applies the rule by hand-style steps (right-align, pad with ones, compare column by column) and then asks NumPy.
#
# **Say it aloud:** "align from the right; each pair equal, or one of them one."
#
# **Predict first:** the result, or the failure, for each pair in the list.

# %%
pairs = [((2, 3), (3,)), ((2, 3), (2,)), ((2, 3), (2, 1)), ((2, 1, 3), (4, 3)), ((3, 1), (1, 4)),
         ((5,), ()), ((0, 3), (1, 3)), ((0, 3), (2, 3)), ((8, 1, 6, 1), (7, 1, 5)), ((2, 3, 4), (2, 3))]   # <- edit me


def broadcast_by_hand(a, b):
    size = max(len(a), len(b))
    pa, pb = (1,) * (size - len(a)) + tuple(a), (1,) * (size - len(b)) + tuple(b)
    result = []
    for x, y in zip(reversed(pa), reversed(pb)):
        if x == y or y == 1:
            result.insert(0, x)
        elif x == 1:
            result.insert(0, y)
        else:
            return pa, pb, f"fails at {x} with {y}"
    return pa, pb, tuple(result)


for a, b in pairs:
    pa, pb, mine = broadcast_by_hand(a, b)
    try:
        theirs = (np.zeros(a) + np.zeros(b)).shape
    except ValueError:
        theirs = "ValueError"
    print(f"{str(a):13s} {str(b):10s} padded {str(pa):13s} {str(pb):13s} -> by hand: {str(mine):20s} NumPy: {theirs}")

# %% [markdown]
# **What to notice.** Seven results and three failures, and the by-hand procedure agrees with NumPy on every one. `(0, 3)` with `(1, 3)` gives `(0, 3)`: the rule is not "take the larger length".

# %% [markdown]
# ## Step 4: what a broadcast addition computes
#
# The cell adds a column and a row and draws the lesson's picture for them.
#
# **Say it aloud:** "entry i, j of the result is a at i, zero plus b at zero, j."
#
# **Predict first:** the full result table for your column and row. How many times is each entry of the column used?

# %%
col = (10, 20, 30)   # <- edit me
row = (1, 2, 3, 4)   # <- edit me
a = np.array(col).reshape(-1, 1)
b = np.array(row).reshape(1, -1)
print("a.shape", a.shape, "| b.shape", b.shape, "| (a + b).shape", (a + b).shape)
print(a + b)
show(f062._broadcast_align, col=col, row=row)

# %% [markdown]
# **What to notice.** Dotted cells in the picture are reuses of a stored entry. Each entry of the column is used once per entry of the row, and the other way round. Those counts are what the reverse rule sums over.

# %% [markdown]
# ## Step 5: the source-index map, and how many times each stored entry is read
#
# The cell maps every target index back to its source index and counts the uses of each source entry.
#
# **Say it aloud:** "drop the leading numbers; on a source axis of length one use zero; otherwise keep the number."
#
# **Predict first:** for source `(3, 1)` and target `(2, 3, 4)`: the source index of target `(1, 2, 3)`, and the number of targets that read each source entry.

# %%
source_shape = (3, 1)       # <- edit me
target_shape = (2, 3, 4)    # <- edit me: must be a broadcast of the source
probe = (1, 2, 3)           # <- edit me: one target index


def source_index(source_shape, target_index):
    leading = len(target_index) - len(source_shape)
    return tuple(0 if d == 1 else target_index[leading + axis] for axis, d in enumerate(source_shape))


assert np.broadcast_shapes(source_shape, target_shape) == target_shape, "target is not a broadcast of source"
print("source index of", probe, "is", source_index(source_shape, probe))
uses = {}
for j in product(*(range(d) for d in target_shape)):
    uses[source_index(source_shape, j)] = uses.get(source_index(source_shape, j), 0) + 1
print("uses per source entry:", uses)

# %% [markdown]
# **What to notice.** Every source entry is read the same number of times: the product of the target lengths on the padded and stretched axes. The total of the counts is the number of target entries.

# %% [markdown]
# ## Step 6: broadcast forward, sum backward
#
# The cell computes the gradient of a broadcast operand by summing the upstream gradient over the axes along which it was reused, and checks it by finite differences.
#
# **Say it aloud:** "the gradient of a stored entry is the sum of the upstream gradients at every position that read it."
#
# **Predict first:** with `G = [[1, 2, 3], [4, 5, 6]]`, the gradient for a source of shape `(3,)`, of shape `(2, 1)`, and of shape `()`.

# %%
G = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])   # <- edit me
source_shapes = [(3,), (1, 3), (2, 1), ()]         # <- edit me


def unbroadcast(G, source_shape):
    leading = G.ndim - len(source_shape)
    G = G.sum(axis=tuple(range(leading)))
    stretched = tuple(axis for axis, d in enumerate(source_shape) if d == 1)
    return G.sum(axis=stretched, keepdims=True)


Xdata = np.arange(G.size, dtype=float).reshape(G.shape)
for shape in source_shapes:
    formula = unbroadcast(G, shape)
    start = np.full(shape, 0.5)
    numeric = numeric_grad(lambda s: np.sum(G * (Xdata + s)), start)
    print(f"source {str(shape):7s} gradient {str(formula.tolist()):26s} shape {str(formula.shape):7s} | "
          f"finite differences agree: {np.allclose(formula, numeric)}")

# %% [markdown]
# **What to notice.** The gradient always has the source's shape. A feature bias gets the column sums, a row bias the row sums, a scalar the total. A sum, never a mean.

# %% [markdown]
# ## Step 7: reductions: `axis` names the axis that disappears
#
# The cell sums a table over an axis with and without `keepdims`, draws the lesson's picture, and then runs the reverse rule (copy the gradient to every entry that was added in).
#
# **Say it aloud:** "X summed over axis zero: add down the rows; axis zero disappears; one number per column."
#
# **Predict first:** the values and the shape of the sum over your axis, with and without `keepdims`. Then the reverse of the sum for upstream gradient `10, 20, 30`.

# %%
table = ((1, 2, 3), (4, 5, 6))   # <- edit me
axis = 0                         # <- edit me: 0 or 1

X = np.array(table, dtype=float)
plain, kept = X.sum(axis=axis), X.sum(axis=axis, keepdims=True)
print("X.sum(axis=%d) =" % axis, plain.tolist(), "shape", plain.shape)
print("with keepdims  =", kept.tolist(), "shape", kept.shape)
show(f062._reductions, table=table)

upstream = 10.0 * np.arange(1, plain.size + 1)
back = np.broadcast_to(np.expand_dims(upstream, axis), X.shape)
print("upstream gradient of the sum:", upstream.tolist())
print("reverse of the sum:\n", back, sep="")
print("finite differences agree:", np.allclose(back, numeric_grad(lambda X: np.sum(upstream * X.sum(axis=axis)), X)))
print(f"reverse of the mean (divide by {X.shape[axis]}):\n{back / X.shape[axis]}")

# %% [markdown]
# **What to notice.** The arrows in the picture point along the axis that is named, and that axis is gone from the result. The reverse of a sum puts the deleted axis back (`np.expand_dims`) and broadcasts: every entry of a group receives the group's gradient. The mean divides by the group size.

# %% [markdown]
# ## Step 8: the `keepdims` bug on a square table
#
# The cell divides each row of a square table by "its row sum" with and without `keepdims`.
#
# **Say it aloud:** "without keepdims the row sums have shape three, and broadcasting lines them up with the columns."
#
# **Predict first:** after a correct normalisation every row sums to 1. Will the version without `keepdims` raise an error?

# %%
counts = np.array([[1.0, 1.0, 2.0], [10.0, 30.0, 60.0], [5.0, 0.0, 5.0]])   # <- edit me (keep it square to see the silent case)
wrong = counts / counts.sum(axis=1)
right = counts / counts.sum(axis=1, keepdims=True)
print("without keepdims, row sums:", wrong.sum(axis=1).round(4))
print("with keepdims, row sums:   ", right.sum(axis=1).round(4))

# %% [markdown]
# **What to notice.** No error, and the wrong rows do not sum to 1. Make the table non-square and the wrong line raises an error instead: square shapes hide broadcasting mistakes.

# %% [markdown]
# ## Step 9: the gradients of a matrix product
#
# The cell checks `G @ B.T` and `A.T @ G` against finite differences for shapes you choose.
# `rng.normal` uses the standard normal distribution: a bell-shaped normal law with mean 0 and standard deviation 1 (lesson 057). A finite sample need not have exactly those statistics.
#
# **Say it aloud:** "the gradient with respect to A is G times B transpose; with respect to B it is A transpose times G."
#
# **Predict first:** the shapes of the two gradients for your `m`, `k`, `n`.

# %%
m, k, n = 2, 3, 4   # <- edit me: keep them all different so a wrong formula cannot have the right shape
rng = np.random.default_rng(2)
A, B, G = rng.normal(size=(m, k)), rng.normal(size=(k, n)), rng.normal(size=(m, n))
grad_A, grad_B = G @ B.T, A.T @ G
print("grad_A shape", grad_A.shape, "| agrees:", np.allclose(grad_A, numeric_grad(lambda A: np.sum(G * (A @ B)), A)))
print("grad_B shape", grad_B.shape, "| agrees:", np.allclose(grad_B, numeric_grad(lambda B: np.sum(G * (A @ B)), B)))

# %% [markdown]
# **What to notice.** Each gradient has the shape of its matrix, and both agree with finite differences. With all three lengths different, any other order of factors would not even multiply.

# %% [markdown]
# ## Step 10: one example through a linear layer: the weight gradient is an outer product
#
# The cell computes the three gradients of `y = W x + b` for one example and draws the outer product.
# In the mathematical `g xᵀ`, `g` and `x` are columns. NumPy's one-axis arrays have no row/column orientation: `.T` leaves their shapes unchanged. `np.outer(g, x)` forms every pairwise product; `g[:, None] @ x[None, :]` does the same with explicit column and row axes. `g @ x.T` on one-axis arrays is a dot product if their lengths agree, and raises an error otherwise.
# Matrix rank counts independent column directions, or equivalently independent row directions (lesson 025). Independence means that only all-zero coefficients can make their weighted sum zero. Rank is not the number of array axes.
#
# **Say it aloud:** "the gradient of weight j, k is g j times x k."
#
# **Predict first:** the 2-by-3 weight gradient for `g = (10, -1)` and `x = (1, 2, 3)`; the input gradient `W.T @ g`.

# %%
g = (10, -1)      # <- edit me: the gradient arriving at the outputs
x = (1, 2, 3)     # <- edit me: the input
W = np.array([[1, 0, 2], [-1, 3, 1]])   # <- edit me: shape (len(g), len(x))
print("dW = outer(g, x) =", np.outer(g, x).tolist())
print("dx = W.T @ g     =", (W.T @ np.array(g)).tolist())
print("db = g           =", list(g))
gn, xn = np.array(g), np.array(x)
print("one-axis shapes: g", gn.shape, "x", xn.shape, "x.T", xn.T.shape)
print("explicit column @ row equals outer:", np.array_equal(gn[:, None] @ xn[None, :], np.outer(gn, xn)))
show(f062._outer_product, g=g, x=x)

# %% [markdown]
# **What to notice.** Every row of the weight gradient is a multiple of `x`: rank at most one. It is rank one when `g` and `x` are both nonzero, and rank zero when either is the zero vector. A zero in `x` makes a whole column of the weight gradient zero.

# %% [markdown]
# ## Step 11: a batch: sum of outer products, and the bias gradient over the batch axis
#
# The cell runs the lesson's two-example layer with a mean half-squared loss and checks all three gradients.
#
# **Say it aloud:** "dW is G transpose X; db is G summed over the batch axis; dX is G W; the one over N is inside G."
#
# **Predict first:** `G`, then `dW`, `db` and `dX` for the lesson's numbers. What does `G.mean(axis=0)` give for the bias, and why is it wrong?

# %%
X = np.array([[1.0, 2.0], [3.0, 4.0]])
W = np.array([[2.0, -1.0]])
b = np.array([1.0])
T = np.array([[0.0], [1.0]])
N = X.shape[0]
loss = lambda X, W, b: np.sum((X @ W.T + b - T) ** 2) / (2 * N)

G = (X @ W.T + b - T) / N
dW, db, dX = G.T @ X, G.sum(axis=0), G @ W
print("G =", G.ravel().tolist())
print("dW =", dW.tolist(), "| check:", numeric_grad(lambda W: loss(X, W, b), W).round(6).tolist())
print("db =", db.tolist(), "| check:", numeric_grad(lambda b: loss(X, W, b), b).round(6).tolist())
print("dX =", dX.tolist(), "| check:", numeric_grad(lambda X: loss(X, W, b), X).round(6).tolist())
print("G.mean(axis=0) =", G.mean(axis=0).tolist(), "(the 1/N applied twice)")

# %% [markdown]
# **What to notice.** `[[3.5, 5.0]]`, `[1.5]`, `[[1.0, -0.5], [2.0, -1.0]]`, each confirmed. The mean over the batch axis gives half the true bias gradient, because `G` already carries the loss's `1/N`.

# %% [markdown]
# ## Step 12: softmax with cross-entropy gives p − y
#
# The cell computes the probabilities, the loss and the gradient for your scores, checks the gradient, and draws the three bar charts.
#
# **Say it aloud:** "the gradient with respect to the scores is the probabilities minus the one-hot target."
#
# **Predict first:** the sign of each gradient entry, and the sum of the entries.

# %%
scores = (2.0, 1.0, 0.0)   # <- edit me
target = 0                 # <- edit me

z = np.array(scores)
p = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
y = np.zeros_like(z)
y[target] = 1.0
loss = lambda z: -z[target] + np.log(np.sum(np.exp(z)))
print("p      =", p.round(6).tolist(), "| loss =", round(float(loss(z)), 6))
print("p - y  =", (p - y).round(6).tolist(), "| sum =", round(float((p - y).sum()), 12) + 0.0)
print("check  =", numeric_grad(loss, z.copy()).round(6).tolist())
show(f062._softmax_bars, z=scores, target=target)

# %% [markdown]
# **What to notice.** Negative at the target class, positive elsewhere, summing to zero. Raise the target's score (for example to 6) and the whole gradient shrinks toward zero: a confident correct prediction asks for almost no change. With at least two classes and finite real scores, the exact gradient never reaches zero; floating-point rounding can produce a computed zero.

# %% [markdown]
# ## Step 13: a plot you can change: training with these gradients
#
# The cell trains a softmax classifier on six points with the hand-written gradients of Steps 11 and 12 and plots the loss for three learning rates.
#
# **Say it aloud:** "subtract the learning rate times the gradient, and repeat."
#
# **Predict first:** the loss at step 0 (all weights are zero and there are three classes). Which learning rate reaches the lowest loss after 60 steps?

# %%
learning_rates = [0.02, 0.1, 0.5]   # <- edit me
n_steps = 60                        # <- edit me

X = np.array([[2.0, 0.0], [3.0, 1.0], [0.0, 2.0], [1.0, 3.0], [-2.0, -1.0], [-3.0, -2.0]])
targets = np.array([0, 0, 1, 1, 2, 2])
N, K = X.shape[0], 3
Y = np.zeros((N, K))
Y[np.arange(N), targets] = 1.0

fig, ax = plt.subplots(figsize=(8.5, 4))
for lr, style in zip(learning_rates, ["-", "--", ":", "-."]):
    W, b, history = np.zeros((K, X.shape[1])), np.zeros(K), []
    for step in range(n_steps):
        Z = X @ W.T + b
        E = np.exp(Z - Z.max(axis=1, keepdims=True))
        P = E / E.sum(axis=1, keepdims=True)
        history.append(-np.mean(np.log(P[np.arange(N), targets])))
        G = (P - Y) / N
        W -= lr * (G.T @ X)
        b -= lr * G.sum(axis=0)
    ax.plot(history, linestyle=style, label=f"learning rate {lr}")
    print(f"learning rate {lr}: loss at step 0 = {history[0]:.6f}, at the last step = {history[-1]:.6f}")
ax.set_xlabel("gradient step")
ax.set_ylabel("mean cross-entropy loss")
ax.set_yscale("log")
ax.set_title("A softmax classifier trained with dW = G.T @ X and db = G.sum(axis=0)")
ax.legend()
plt.show()
print("log 3 =", round(math.log(3), 6))

# %% [markdown]
# **What to notice.** Every curve starts at `log 3`, the loss of a model that gives each of three classes probability one third. The loss falls for every learning rate, faster for the larger ones on this small problem: the hand-derived gradients point downhill.

# %% [markdown]
# ## Step 14: `(N, 1)` minus `(N,)`: a loss for a different problem
#
# The cell subtracts flat targets from column predictions, shows the shape of the residual, and applies the guard.
#
# **Say it aloud:** "N by one against N broadcasts to N by N: every prediction against every target."
#
# **Predict first:** the predictions equal the targets. What mean squared error does the unguarded line print?

# %%
predictions = np.array([[1.0], [2.0], [3.0]])   # <- edit me
targets = np.array([1.0, 2.0, 3.0])             # <- edit me
residual = predictions - targets
print("residual shape:", residual.shape, "| mean squared error:", round(float(np.mean(residual ** 2)), 6))
print("with targets[:, None]:", float(np.mean((predictions - targets[:, None]) ** 2)))
try:
    assert predictions.shape == targets.shape, f"shape mismatch: {predictions.shape} against {targets.shape}"
except AssertionError as e:
    print("guard:", e)

# %% [markdown]
# **What to notice.** A loss of `4/3` for perfect predictions, from nine comparisons where three were meant. The guard is one line.

# %% [markdown]
# ## Try it 1
#
# By hand: broadcast `(4, 1, 5)` with `(3, 1)`; `(6,)` with `(2, 1, 1)`; `(3, 2)` with `(3,)`. Then run.

# %%
for a, b in [((4, 1, 5), (3, 1)), ((6,), (2, 1, 1)), ((3, 2), (3,))]:
    try:
        print(a, b, "->", np.broadcast_shapes(a, b))
    except ValueError:
        print(a, b, "-> incompatible")
assert np.broadcast_shapes((4, 1, 5), (3, 1)) == (4, 3, 5)

# %% [markdown]
# **Worked answer.** Right-align and pad: `(4, 1, 5)` / `(1, 3, 1)` gives `(4, 3, 5)`. `(1, 1, 6)` / `(2, 1, 1)` gives `(2, 1, 6)`. `(3, 2)` / `(1, 3)`: the last column is 2 with 3, not equal and neither is 1, so it fails.

# %% [markdown]
# ## Try it 2
#
# `X = [[1, 0], [2, 1]]`, `W = [[1, 2], [0, -1]]`, `b = [0, 1]`, upstream `G = [[1, -1], [2, 0]]`. By hand: `Y`, `dW`, `db`, `dX`.

# %%
X = np.array([[1, 0], [2, 1]])
W = np.array([[1, 2], [0, -1]])
b = np.array([0, 1])
G = np.array([[1, -1], [2, 0]])
print("Y  =", (X @ W.T + b).tolist())
print("dW =", (G.T @ X).tolist(), "| db =", G.sum(axis=0).tolist(), "| dX =", (G @ W).tolist())
assert (G.T @ X).tolist() == [[5, 2], [-1, 0]]

# %% [markdown]
# **Worked answer.** `Y = [[1, 1], [4, 0]]`. `dW` is the sum of the outer products `[1, -1] ⊗ [1, 0]` and `[2, 0] ⊗ [2, 1]`: `[[5, 2], [-1, 0]]`. `db` is the column sums of `G`: `[3, -1]`. `dX = G W = [[1, 3], [2, 4]]`.

# %% [markdown]
# ## Try it 3
#
# A softmax gradient is coded as `G = P.copy(); G[targets] -= 1; G /= N`. What does `G[targets] -= 1` do, and what is the repair?

# %%
rng = np.random.default_rng(4)
N, K = 4, 3
Z = rng.normal(size=(N, K))
targets = np.array([2, 0, 2, 1])
E = np.exp(Z - Z.max(axis=1, keepdims=True))
P = E / E.sum(axis=1, keepdims=True)
wrong = P.copy()
wrong[targets] -= 1.0
wrong /= N
right = P.copy()
right[np.arange(N), targets] -= 1.0
right /= N
print("row sums, wrong:", wrong.sum(axis=1).round(6).tolist())
print("row sums, right:", np.abs(right.sum(axis=1)).round(6).tolist())
assert np.allclose(right.sum(axis=1), 0.0)

# %% [markdown]
# **Worked answer.** A single integer array indexes axis 0, so `G[targets]` selects whole rows numbered 2, 0, 2, 1 and lowers every entry of rows 0, 1 and 2 by one (row 2 once). Before division by `N = 4`, the wrong row sums are −2, −2, −2, 1; afterward they are −0.5, −0.5, −0.5, 0.25, as printed. The rows of a correct `(P − Y)/N` sum to zero. The repair pairs each row with its own target: `G[np.arange(N), targets] -= 1`, then divides once by `N`.

# %% [markdown]
# ## Try it 4
#
# `Y = X − X.mean(axis=1, keepdims=True)`. Given upstream gradient `R`, what is the gradient with respect to `X`? Derive it, then check.

# %%
X = np.array([[0.5, -1.0, 2.0], [1.5, 0.0, -0.5]])
R = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
formula = R - R.mean(axis=1, keepdims=True)
numeric = numeric_grad(lambda X: np.sum(R * (X - X.mean(axis=1, keepdims=True))), X)
print(formula)
print("finite differences agree:", np.allclose(formula, numeric))
assert np.allclose(formula, numeric)

# %% [markdown]
# **Worked answer.** `X` is used twice: directly (contribution `R`) and through the mean. The mean was broadcast back, so its gradient is `−R` summed over axis 1 (reverse of the broadcast), then divided by the row length and copied to every entry of the row (reverse of the mean): `−mean(R)` per row. Total: `R − R.mean(axis=1, keepdims=True)`.

# %% [markdown]
# ## Try it 5
#
# For softmax cross-entropy with scores `z = (1, 1, 1, 1)` and target class 2: the probabilities, the loss, the gradient. No calculator needed.

# %%
z = np.array([1.0, 1.0, 1.0, 1.0])
target = 2
p = np.exp(z) / np.exp(z).sum()
y = np.zeros_like(z)
y[target] = 1.0
print("p =", p.tolist(), "| loss =", round(float(-np.log(p[target])), 6), "= log 4 =", round(math.log(4), 6))
print("p - y =", (p - y).tolist())
assert np.allclose(p - y, [0.25, 0.25, -0.75, 0.25])

# %% [markdown]
# **Worked answer.** Equal scores give equal probabilities, `1/4` each. The loss is `−log(1/4) = log 4 ≈ 1.386294`. The gradient is `p − y = (0.25, 0.25, −0.75, 0.25)`: it sums to zero, and it is negative only at the target.

# %% [markdown]
# ## Clean up
#
# The cell removes the temporary folder that held the pictures.
#
# **Say it aloud:** "remove the tree at TMP."
#
# **Predict first:** after this cell, does the folder still exist?

# %%
shutil.rmtree(TMP)
print("temporary folder removed:", not TMP.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/07_scientific_python/062_broadcasting_reductions_and_matrix_derivatives.md) and work its "More practice, fully worked" problems on paper.
