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
# # Notebook 0m-2: Linear algebra, one picture and one printout at a time
#
# Companion to [Math Foundations 2: Linear algebra](../tutorial/00_math_foundations_2_linear_algebra.md).
# The lesson's examples live in `code/math/math2.py`: a dictionary `SNIPPETS` (the exact NumPy program printed in each numbered item) and `run_item(name)`, which runs one snippet and returns its variables and its printed output. This notebook imports that file (nothing is copied), runs the snippets for the items it covers, and then rebuilds each idea with numbers you can change, printing every intermediate value and drawing the 2-D cases.
#
# **What you can tinker with**
# - two vectors `u`, `v` and the coefficients of a linear combination (arrows plotted)
# - the vectors of a dot product: elementwise products, sum, lengths, cosine, angle
# - a vector's 1-, 2- and max-norms, drawn against the three "unit circles"
# - one token's features for LayerNorm and RMSNorm, step by step
# - the vectors of an orthogonal projection, with the right angle checked and drawn
# - a 2x2 matrix as a map of the plane: where the unit square goes, and its determinant as area
# - matrix shapes for `@` (what works, what fails, and the operation count)
# - the matrix and start vector of **power iteration**
# - the rank kept in a **low-rank** approximation (the LoRA idea), with the error and parameter count
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** about three seconds on a laptop CPU. Nothing is written to disk. (The lesson's matmul *timing* experiment, item 10 and its 🔬 Do section, measures your machine and writes files, so it stays in the lesson; this notebook counts operations instead.)
#
# **How to use each step.** Each code cell is preceded by what it does, a **Say it aloud** line, and a **Predict first** prompt: write the prediction on paper before running. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code
#
# `math2.py` defines its snippets and functions at import time and does nothing else; its timing benchmark only runs when called with `--benchmark`, which this notebook never does.
#
# **Say it aloud:** `env, text = m2.run_item("dot")` is "run the lesson's dot-product snippet; give me its variables and its printout".

# %%
import sys
sys.path.insert(0, "../code/math")
sys.path.insert(0, ".")

import numpy as np
import matplotlib.pyplot as plt
import math2 as m2
# %matplotlib inline

np.set_printoptions(precision=4, suppress=True)
print("snippets in the lesson:", len(m2.SNIPPETS))


def show_item(name):
    """Print a lesson snippet and its output; return the snippet's variables."""
    env, text = m2.run_item(name)
    print(f"--- item '{name}': the program ---")
    print(m2.SNIPPETS[name])
    print("--- what it prints ---")
    print(text, end="")
    return env


def arrows(ax, vecs, labels, colors=None, origin=(0, 0)):
    """Draw 2-D vectors as arrows from the origin."""
    for i, (v, lab) in enumerate(zip(vecs, labels)):
        c = (colors or [f"C{j}" for j in range(len(vecs))])[i]
        ax.annotate("", xy=(origin[0] + v[0], origin[1] + v[1]), xytext=origin,
                    arrowprops=dict(arrowstyle="->", color=c, lw=2))
        ax.text(origin[0] + v[0], origin[1] + v[1], f" {lab}", color=c, fontsize=9)
    pts = np.array([origin] + [np.add(origin, v) for v in vecs])
    m = np.abs(pts).max() + 1
    ax.set_xlim(-m, m); ax.set_ylim(-m, m); ax.set_aspect("equal")
    ax.axhline(0, color="gray", lw=.5); ax.axvline(0, color="gray", lw=.5); ax.grid(alpha=.3)


# %% [markdown]
# **What to notice.** One snippet per numbered item of the lesson. `show_item` is a helper defined here that calls the lesson's own `m2.run_item`.

# %% [markdown]
# ## Step 1 (item 1): a vector is an ordered list with a shape
#
# A NumPy array `x = np.array([2, -1, 3])` holds three numbers in order. Its **shape** `(3,)` says "one axis of length three". Adding an axis with `None` turns it into a column `(3, 1)` or a row `(1, 3)`: the same numbers, arranged differently.
#
# **Say it aloud:** `x[:, None]` is "all of x, with a new axis after it", a column.
#
# **Predict first:** what is `x[1]`? (Python counts from zero.)

# %%
_ = show_item("vectors")

# %% [markdown]
# **What to notice.** The first entry is `x[0]`, so `x[1]` is the *second* entry. Shapes are the first thing to check whenever linear-algebra code misbehaves.

# %% [markdown]
# ## Step 2 (items 2 and 3): adding vectors and scaling them, as arrows
#
# Vector addition adds matching entries; scalar multiplication multiplies every entry. A **linear combination** `a*u + b*v` does both. Geometrically, scaling stretches an arrow, and adding puts arrows head to tail.
#
# **Say it aloud:** `a*u + b*v` is "a times u plus b times v".
#
# **Predict first:** with `u = (2, 1)`, `v = (-1, 2)`, `a = 2`, `b = -1`, where does the result land?

# %%
u = np.array([2., 1.])                  # <- edit me
v = np.array([-1., 2.])                 # <- edit me
a, b = 2, -1                            # <- edit me

w = a * u + b * v
print(f"{a}*u = {a * u}")
print(f"{b}*v = {b * v}")
print(f"a*u + b*v = {a * u} + {b * v} = {w}")

fig, ax = plt.subplots(figsize=(4.2, 4.2))
arrows(ax, [u, v, w], ["u", "v", f"{a}u{b:+}v"])
ax.annotate("", xy=w, xytext=a * u, arrowprops=dict(arrowstyle="->", color="C1", lw=1, ls="--"))
ax.plot(*(a * u), "k.", ms=4)
ax.set_title("head to tail: go a*u, then b*v (dashed)", fontsize=10)
plt.tight_layout(); plt.show()
print()
_ = show_item("arithmetic")

# %% [markdown]
# **What to notice.** The dashed arrow is `b*v` drawn starting at the tip of `a*u`; its end is the combination. Every point of the plane is some combination of these two `u` and `v` (they **span** the plane) because they do not point along the same line.

# %% [markdown]
# ## Step 3 (item 4): the dot product, and cosine similarity
#
# The **dot product** `u @ v` multiplies matching entries and adds the products. Dividing by both lengths gives the **cosine** of the angle between the arrows: 1 for the same direction, 0 for perpendicular, -1 for opposite. Attention scores are dot products.
#
# **Say it aloud:** `u @ v` is "u dot v"; `np.linalg.norm(u)` is "the length of u".
#
# **Predict first:** for `u = (3, 4)` and `v = (4, 0)`, is the angle less than or more than 90 degrees?

# %%
u = np.array([3., 4.])                  # <- edit me
v = np.array([4., 0.])                  # <- edit me

prods = u * v
score = prods.sum()
nu, nv = np.linalg.norm(u), np.linalg.norm(v)
cosine = score / (nu * nv)
print(f"elementwise products u*v = {prods}   sum = u @ v = {score}")
print(f"lengths |u| = sqrt({u @ u}) = {nu:.4f},  |v| = sqrt({v @ v}) = {nv:.4f}")
print(f"cosine = {score} / ({nu:.4f} * {nv:.4f}) = {cosine:.4f}   angle = {np.degrees(np.arccos(np.clip(cosine, -1, 1))):.2f} degrees")
fig, ax = plt.subplots(figsize=(3.6, 3.6))
arrows(ax, [u, v], ["u", "v"]); ax.set_title(f"cosine {cosine:.3f}", fontsize=10)
plt.tight_layout(); plt.show()
print()
_ = show_item("dot")

# %% [markdown]
# **What to notice.** The dot product mixes two things: how long the arrows are and how aligned they are. Cosine removes the lengths. Double `u` and the dot product doubles but the cosine does not change.

# %% [markdown]
# ## Step 4 (item 5): three ways to measure size
#
# The **2-norm** is ordinary length `sqrt(x1**2 + x2**2)`. The **1-norm** adds absolute values (city-block distance). The **max-norm** takes the largest absolute entry. Dividing a vector by its 2-norm gives a **unit vector**: same direction, length one. The plot draws all points of size one under each norm.
#
# **Say it aloud:** `np.linalg.norm(x, ord=1)` is "the one-norm of x".
#
# **Predict first:** for `x = (3, -4)`, order the three sizes from smallest to largest.

# %%
x = np.array([3., -4.])                 # <- edit me

for p, name in [(1, "1-norm   |x1|+|x2|"), (2, "2-norm   sqrt(x1²+x2²)"), (np.inf, "max-norm max(|x1|,|x2|)")]:
    print(f"{name}: {np.linalg.norm(x, ord=p):.4f}")
unit = x / np.linalg.norm(x)
print("unit vector x/|x| =", unit, " its length:", np.linalg.norm(unit))

t = np.linspace(0, 2 * np.pi, 400)
fig, ax = plt.subplots(figsize=(3.8, 3.8))
ax.plot(np.cos(t), np.sin(t), label="2-norm = 1")
ax.plot([1, 0, -1, 0, 1], [0, 1, 0, -1, 0], label="1-norm = 1")
ax.plot([1, -1, -1, 1, 1], [1, 1, -1, -1, 1], label="max-norm = 1")
ax.annotate("", xy=unit, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="k", lw=2))
ax.set_aspect("equal"); ax.legend(fontsize=7, loc="lower left"); ax.grid(alpha=.3)
ax.set_title("'size one' under each norm; arrow = x/|x|", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** For any vector, max-norm ≤ 2-norm ≤ 1-norm. The arrow touches the circle, because a unit vector has 2-norm one, but it sits inside the 1-norm diamond only if it lies on an axis.

# %% [markdown]
# ## Step 5 (item 6): LayerNorm and RMSNorm on one token
#
# Transformers rescale each token's feature vector. **LayerNorm** subtracts the mean, then divides by the root-mean-square of what is left. **RMSNorm** skips the subtraction and divides the original vector by its root-mean-square. (Real layers add a tiny `epsilon` and learned scales; the lesson sets them aside, and so do we.)
#
# **Say it aloud:** `np.sqrt(np.mean(c**2))` is "the square root of the mean of c squared", the root-mean-square.
#
# **Predict first:** after LayerNorm, what is the mean of the features?

# %%
x = np.array([1., 3.])                  # <- edit me (one token's features; at least two that differ)

mean = x.mean()
centered = x - mean
rms_c = np.sqrt(np.mean(centered ** 2))
ln = centered / rms_c
rms_x = np.sqrt(np.mean(x ** 2))
rms = x / rms_x
print(f"mean = {mean:.4f};  centered = x - mean = {centered};  rms(centered) = {rms_c:.4f}")
print(f"LayerNorm = centered / {rms_c:.4f} = {ln}   (mean {ln.mean():.4f}, length {np.linalg.norm(ln):.4f})")
print(f"rms(x) = {rms_x:.4f};  RMSNorm = x / {rms_x:.4f} = {rms}   (mean {rms.mean():.4f}, length {np.linalg.norm(rms):.4f})")
print(f"sqrt(number of features) = {np.sqrt(len(x)):.4f}")
print()
_ = show_item("normalization")

# %% [markdown]
# **What to notice.** Both outputs have length `sqrt(d)`, where `d` is the number of features: dividing by a root-mean-square makes the mean of the squares one. Only LayerNorm also forces the mean to zero.

# %% [markdown]
# ## Step 6 (item 7): orthogonal projection, the closest point on a line
#
# To project `y` onto the line through `a`: the coefficient is `c = (a @ y) / (a @ a)`, the projection is `p = c * a`, and the **residual** `r = y - p` is what is left. The residual is perpendicular to `a`, so `a @ r` is zero.
#
# **Say it aloud:** `(a @ y) / (a @ a)` is "a dot y over a dot a".
#
# **Predict first:** for `a = (1, 2)` and `y = (4, 1)`, is `c` bigger or smaller than one?

# %%
a = np.array([1., 2.])                  # <- edit me (not the zero vector)
y = np.array([4., 1.])                  # <- edit me

c = (a @ y) / (a @ a)
p = c * a
r = y - p
print(f"c = {a @ y} / {a @ a} = {c:.4f}")
print(f"p = c*a = {p};  r = y - p = {r}")
print(f"a @ r = {a @ r:.2e}   (zero means perpendicular)")
fig, ax = plt.subplots(figsize=(4, 4))
arrows(ax, [a, y, p], ["a", "y", "p"], colors=["C0", "C1", "C2"])
ax.plot([p[0], y[0]], [p[1], y[1]], "r--", label="r = y - p")
s = np.linspace(-3, 3, 2); ax.plot(s * a[0] * 2, s * a[1] * 2, color="C0", lw=.5)
ax.legend(fontsize=8); ax.set_title("the residual meets the line at a right angle", fontsize=10)
plt.tight_layout(); plt.show()
print()
_ = show_item("projection")

# %% [markdown]
# **What to notice.** Of all points on the line, `p` is the closest to `y`: any other point on the line is farther, by Pythagoras, because the residual is perpendicular. Least squares in Chapter D is this idea with more columns.

# %% [markdown]
# ## Step 7 (item 9): matrix times vector, two ways
#
# `A @ x` can be read two ways. **Row view:** entry `i` is row `i` of `A` dotted with `x`. **Column view:** the result is a combination of `A`'s columns, weighted by the entries of `x`. Same numbers, two ways to think.
#
# **Say it aloud:** `A @ x` is "A times x"; `A[:, j]` is "column j of A".
#
# **Predict first:** `A` has shape `(2, 3)` and `x` shape `(3,)`. What shape is `A @ x`?

# %%
A = np.array([[1., 2., 0.],
              [-1., 0., 3.]])           # <- edit me
x = np.array([2., -1., 4.])             # <- edit me (length = number of columns of A)

print("row view:")
for i in range(A.shape[0]):
    print(f"  row {i} {A[i]} @ x = {A[i] @ x}")
print("column view:")
parts = [x[j] * A[:, j] for j in range(A.shape[1])]
for j in range(A.shape[1]):
    print(f"  x[{j}] * column {j} = {x[j]} * {A[:, j]} = {parts[j]}")
print("  sum of those =", sum(parts))
print("A @ x =", A @ x, " shape", (A @ x).shape)
print()
_ = show_item("matvec")

# %% [markdown]
# **What to notice.** The inner sizes must match: a `(2, 3)` matrix eats length-3 vectors and returns length-2 vectors. The column view is why "the outputs of `A` are combinations of its columns" (the column space, item 15).

# %% [markdown]
# ## Step 8 (items 8 and 19): a 2x2 matrix is a map of the plane
#
# A 2x2 matrix sends every point of the plane to a new point. Where the two basis arrows `(1, 0)` and `(0, 1)` land are the matrix's **columns**, and that fixes everything else. The unit square becomes a parallelogram whose signed area is the **determinant**.
#
# **Say it aloud:** `np.linalg.det(A)` is "the determinant of A", the area-scaling factor.
#
# **Predict first:** for `A = [[2, 1], [0, 3]]`, what is the parallelogram's area?

# %%
A = np.array([[2., 1.],
              [0., 3.]])                # <- edit me (try [[1, 2], [2, 4]] or [[0, -1], [1, 0]])

square = np.array([[0, 1, 1, 0, 0], [0, 0, 1, 1, 0]], float)
image = A @ square
det = np.linalg.det(A)
print("column 0 (where (1,0) lands):", A[:, 0], "  column 1 (where (0,1) lands):", A[:, 1])
print(f"determinant = {A[0, 0]}*{A[1, 1]} - {A[0, 1]}*{A[1, 0]} = {det:.4f}")
fig, ax = plt.subplots(figsize=(4.2, 4.2))
ax.fill(square[0], square[1], alpha=.3, label="unit square (area 1)")
ax.fill(image[0], image[1], alpha=.3, label=f"image (signed area {det:.2f})")
arrows(ax, [A[:, 0], A[:, 1]], ["A e1", "A e2"], colors=["C3", "C2"])
m = np.abs(image).max() + 1; ax.set_xlim(-m, m); ax.set_ylim(-m, m)
ax.legend(fontsize=7, loc="lower left"); plt.tight_layout(); plt.show()
print()
_ = show_item("determinant")

# %% [markdown]
# **What to notice.** Change `A` to `[[1, 2], [2, 4]]`: the columns lie on one line, the square flattens, and the determinant is zero, so the map cannot be undone (no inverse, item 13). A negative determinant means the map flips the plane over.

# %% [markdown]
# ## Step 9 (item 10): matrix times matrix, shapes and cost
#
# `A @ B` needs `A`'s column count to equal `B`'s row count: `(m, n) @ (n, p) -> (m, p)`. Each output entry is a row of `A` dotted with a column of `B`: `n` multiplications and `n - 1` additions, so roughly `2*m*n*p` floating-point operations in all. Order matters: `B @ A` can have a different shape or not exist.
#
# **Say it aloud:** "(m by n) at (n by p) gives (m by p); the inner n's must match and disappear."
#
# **Predict first:** with `A` of shape `(2, 3)` and `B` of shape `(3, 2)`, what are the shapes of `A @ B` and `B @ A`?

# %%
m, n, p = 2, 3, 2                       # <- edit me (A is m x n, B is n x p)
rng = np.random.default_rng(0)
A = rng.integers(-2, 3, size=(m, n)).astype(float)
B = rng.integers(-2, 3, size=(n, p)).astype(float)
C = A @ B
print("A =\n", A, "\nB =\n", B, "\nA @ B =\n", C, " shape", C.shape)
print(f"entry C[0,0] = row 0 of A {A[0]} @ column 0 of B {B[:, 0]} = {A[0] @ B[:, 0]}")
print(f"multiplications m*n*p = {m * n * p};  additions m*(n-1)*p = {m * (n - 1) * p};  the lesson's round count 2*m*n*p = {2 * m * n * p}")
try:
    print("B @ A has shape", (B @ A).shape)
except ValueError as e:
    print("B @ A is not defined:", e)
try:
    A @ A
except ValueError as e:
    print("A @ A fails too unless A is square:", str(e)[:70], "...")

# %% [markdown]
# **What to notice.** A shape error is information, not a disaster: read it and compare the inner sizes. The cost formula grows with the cube of the width for square matrices, which is why the lesson's timing experiment tests a `c * n**3` model.

# %% [markdown]
# ## Step 10 (item 20): power iteration finds the direction a matrix stretches most
#
# Multiply a start vector by `A` again and again, rescaling to length one each time. The vector turns towards the **eigenvector** with the largest-magnitude **eigenvalue**, the direction `A` only stretches without turning. `x @ A @ x` then estimates that eigenvalue.
#
# **Say it aloud:** `A @ v = lam * v` is "A times v equals lambda times v": v is an eigenvector, lambda its eigenvalue.
#
# **Predict first:** for `A = [[2, 1], [1, 2]]` starting from `(1, 0)`, which direction does the vector settle on?

# %%
A = np.array([[2., 1.],
              [1., 2.]])                # <- edit me (symmetric keeps the eigenvalues real)
x = np.array([1., 0.])                  # <- edit me (start vector, not zero)
steps = 6                               # <- edit me

hist = [x / np.linalg.norm(x)]
for s in range(1, steps + 1):
    x = A @ x
    x = x / np.linalg.norm(x)
    hist.append(x)
    print(f"step {s}: x = {x},  estimate x@A@x = {x @ A @ x:.6f}")
vals, vecs = np.linalg.eigh(A)
print("numpy eigh: eigenvalues", vals, "\n  eigenvectors (columns)\n", vecs)

fig, ax = plt.subplots(figsize=(4, 4))
for s, hv in enumerate(hist):
    ax.annotate("", xy=hv, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=plt.cm.viridis(s / steps), lw=1.5))
top = vecs[:, np.argmax(np.abs(vals))]
ax.plot([-top[0], top[0]], [-top[1], top[1]], "r--", label="top eigenvector")
ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_aspect("equal"); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_title("iterates, dark (start) to light (last)", fontsize=10)
plt.tight_layout(); plt.show()
print()
_ = show_item("eigen")

# %% [markdown]
# **What to notice.** Each multiplication stretches the component along the top eigenvector by the larger eigenvalue and the other component by the smaller one, so the ratio between them grows geometrically. The closer the two eigenvalues, the slower the convergence. (A start vector exactly perpendicular to the top eigenvector never turns: try `x = (1, -1)`.)

# %% [markdown]
# ## Step 11 (items 22 and 23): SVD and low-rank approximation (the LoRA idea)
#
# Any matrix `W` factors as `U @ diag(s) @ Vt`, with **singular values** `s` sorted from largest to smallest. Keeping only the top `r` of them gives the best rank-`r` approximation, and its squared (Frobenius) error equals the sum of the squared singular values that were dropped. A rank-`r` matrix can be stored as `(d_out x r)` times `(r x d_in)`: far fewer numbers than the full matrix. That is the storage idea behind LoRA.
#
# **Say it aloud:** `U[:, :r] @ np.diag(s[:r]) @ Vt[:r]` is "the first r columns of U, times the top r singular values, times the first r rows of V-transpose".
#
# **Predict first:** with a random `8 x 6` matrix, how does the error change as `r` goes from 1 to 6?

# %%
d_out, d_in, seed = 8, 6, 0             # <- edit me
r = 2                                   # <- edit me (kept rank, 1 <= r <= min(d_out, d_in))

W = np.random.default_rng(seed).normal(size=(d_out, d_in))
U, s, Vt = np.linalg.svd(W, full_matrices=False)
Wr = U[:, :r] @ np.diag(s[:r]) @ Vt[:r]
err = np.linalg.norm(W - Wr, "fro") ** 2
print("singular values:", s)
print(f"rank-{r} squared error = {err:.6f};  sum of dropped s**2 = {np.sum(s[r:] ** 2):.6f}")
print(f"numbers stored: full {W.size}  vs  factors {d_out * r} + {r * d_in} = {d_out * r + r * d_in}")
errs = [np.sum(s[k:] ** 2) / np.sum(s ** 2) for k in range(len(s) + 1)]
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
ax[0].bar(range(1, len(s) + 1), s); ax[0].set_xlabel("index"); ax[0].set_title("singular values", fontsize=10)
ax[1].plot(range(len(s) + 1), errs, "o-"); ax[1].axvline(r, color="r", ls="--", label=f"r = {r}")
ax[1].set_xlabel("kept rank r"); ax[1].set_ylabel("fraction of squared size lost"); ax[1].legend(); ax[1].set_title("error of the best rank-r approximation", fontsize=10)
plt.tight_layout(); plt.show()
print()
_ = show_item("low_rank")

# %% [markdown]
# **What to notice.** The two printed error numbers agree: dropping singular values costs exactly their squares. A random matrix spreads its size over all singular values, so low rank loses a lot; trained weight *updates* often concentrate in a few, which is why LoRA works there (Chapter 17's notebook measures this on GPT-2).

# %% [markdown]
# ## Step 12 (item 27): the attention equation is two contractions
#
# Attention computes scores `Q @ K.T / sqrt(d_k)`, turns each row into weights with softmax, and mixes the rows of `V` with those weights. `np.einsum('id,jd->ij', Q, K)` spells "for each query `i` and key `j`, sum over the shared feature index `d`".
#
# **Say it aloud:** `einsum('id,jd->ij')` is "multiply along d and sum it away, keep i and j".
#
# **Predict first:** if a query matches the first key exactly and is perpendicular to the second, which value row dominates its output?

# %%
env = show_item("contractions")
Q = np.array([[1., 0.], [0., 1.]])      # <- edit me (queries, one per row)
K = env["K"]; V = env["V"]
L = np.einsum('id,jd->ij', Q, K) / np.sqrt(Q.shape[1])
Aw = np.exp(L - L.max(axis=-1, keepdims=True)); Aw /= Aw.sum(axis=-1, keepdims=True)
print("\nwith your Q:\nscores\n", L, "\nweights (rows sum to 1)\n", Aw, "\noutput = weights @ V\n", Aw @ V)
print("einsum equals Q @ K.T / sqrt(d):", np.allclose(L, Q @ K.T / np.sqrt(Q.shape[1])))

# %% [markdown]
# **What to notice.** Each output row is a weighted average of `V`'s rows. Make the first query `[5, 0]` and its weight on the first key approaches one.

# %% [markdown]
# ## Step 13 (item 30): precision, where linear algebra meets the machine
#
# A float has a fixed number of significant bits. In float32, `2**24 + 1` cannot be stored, so adding one to `2**24` and subtracting `2**24` again gives zero. `eps` is the gap between 1 and the next representable number.
#
# **Say it aloud:** `np.finfo(np.float32).eps` is "machine epsilon for float32".
#
# **Predict first:** does the same thing happen in float64 at `2**24`?

# %%
_ = show_item("precision")
big = 24                                # <- edit me (try 53 for float64)
for dtype in (np.float32, np.float64):
    a_ = dtype(2 ** big)
    print(f"{dtype.__name__}: significant bits = {np.finfo(dtype).nmant + 1};  (2**{big} + 1) - 2**{big} = {float((a_ + dtype(1)) - a_)}")

# %% [markdown]
# **What to notice.** The printed significant-bit counts are the thresholds: with `b` significant bits, whole numbers are exact up to `2**b`, and above that adding one can be lost. So float64 needs a far larger `big` before the same thing happens. Mixed-precision training (Chapter 18 and later) has to keep this in mind.

# %% [markdown]
# ## Try it
#
# Predict on paper first, then change the marked number and re-run. Each exercise has a worked answer cell that runs.
#
# **Try it 1 (Step 3).** Set `u = (1, 1)` and `v = (1, -1)`. Predict the dot product and the angle.

# %%
u, v = np.array([1., 1.]), np.array([1., -1.])
cos_ = (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))
print("u @ v =", u @ v, "| angle", np.degrees(np.arccos(cos_)), "degrees: perpendicular")

# %% [markdown]
# **Try it 2 (Step 6).** Project `y = (3, 3)` onto `a = (1, 0)`. Predict `c`, `p` and `r` without a calculator.

# %%
a, y = np.array([1., 0.]), np.array([3., 3.])
c = (a @ y) / (a @ a)
print("c =", c, "| p =", c * a, "| r =", y - c * a, "| a @ r =", a @ (y - c * a))

# %% [markdown]
# **Try it 3 (Step 8).** Predict what `A = [[0, -1], [1, 0]]` does to the unit square, and its determinant.

# %%
A = np.array([[0., -1.], [1., 0.]])
print("(1,0) ->", A @ [1, 0], "| (0,1) ->", A @ [0, 1], "| det =", round(np.linalg.det(A), 6))
print("a quarter turn anticlockwise: area kept (det 1), no flip")

# %% [markdown]
# **Try it 4 (Step 10).** Predict what power iteration does with `A = [[3, 0], [0, 1]]` from `(1, 1)`, and how fast.

# %%
A, x = np.array([[3., 0.], [0., 1.]]), np.array([1., 1.])
for s_ in range(1, 5):
    x = A @ x; x = x / np.linalg.norm(x)
    print(f"step {s_}: x = {x}  (ratio of second to first entry = {x[1] / x[0]:.5f} = (1/3)**{s_} = {(1 / 3) ** s_:.5f})")

# %% [markdown]
# **Try it 5 (Step 11).** For a `768 x 768` weight matrix, how many numbers does a rank-8 factorisation store, and what fraction of the full matrix is that?

# %%
d, rr = 768, 8
print("full:", d * d, "| rank-8 factors:", d * rr + rr * d, "| fraction:", round((d * rr + rr * d) / (d * d), 5))
