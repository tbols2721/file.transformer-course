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
# # Prereq 028 workbench: symmetric matrices, quadratic forms and the SVD
#
# Companion to [lesson 028](../../prereq/lessons/03_linear_algebra/028_symmetric_matrices_and_svd.md). It follows the lesson's order: the symmetry identity, quadratic forms and their classification, the spectral decomposition, the SVD built by hand and by NumPy, the rank-one example and the shapes NumPy returns, the pseudoinverse, low-rank approximation, and the rank-under-noise experiment.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`. Change one thing at a time and predict the new output first.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy and Matplotlib. It writes only into a temporary folder that it deletes.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries and loads the lesson's figure script by its file path, so that the pictures below are drawn by the same code that made the lesson's pictures.
#
# **Say it aloud:** "import numpy as np" gives the NumPy library the short name `np`.
#
# **Predict first:** the cell prints the names of the figures the script can draw. How many did the lesson show?

# %%
import importlib.util
import math
import shutil
import tempfile
from fractions import Fraction as F
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f028.py"
spec = importlib.util.spec_from_file_location("f028", script)
f028 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f028)

figure_folder = Path(tempfile.mkdtemp(prefix="pq028_"))
figure_paths = {p.name: p for p in f028.make(figure_folder)}
# %matplotlib inline
np.set_printoptions(precision=6, suppress=True)
print(sorted(figure_paths))


def show(name):
    """Display one of the lesson's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


def matvec(M, x):
    """Matrix times vector with plain lists."""
    return [sum(M[i][j] * x[j] for j in range(len(x))) for i in range(len(M))]


def dot(u, v):
    """The dot product of two lists: multiply matching components, then add."""
    return sum(a * b for a, b in zip(u, v))


# %% [markdown]
# **What to notice.** Five names. `f028.make` drew all five pictures into a temporary folder, and `show(name)` displays one of them. The line `%matplotlib inline` comes after `make` on purpose: `make` switches Matplotlib to a file-only mode, and the magic switches it back so that later plots appear in the notebook. `np.set_printoptions` makes arrays print with six decimals and without scientific notation.

# %% [markdown]
# ## Step 1: moving a symmetric matrix across a dot product
#
# The cell computes `u·(Mv)` and `(Mu)·v` for one matrix and reports whether the matrix equals its transpose.
#
# **Say it aloud:** "u transpose S v equals S u, transposed, times v, when S is symmetric."
#
# **Predict first:** for `M = [[2, 1], [1, 2]]`, `u = (1, 2)`, `v = (3, −1)`, compute `Mv` and then `u·(Mv)` by hand. Will the second number be the same? What if you change `M` to `[[1, 2], [0, 1]]`?

# %%
M = [[2, 1], [1, 2]]     # <- edit me: try [[1, 2], [0, 1]]
u = [1, 2]               # <- edit me
v = [3, -1]              # <- edit me

symmetric = M == [list(row) for row in zip(*M)]
print("M equals its transpose:", symmetric)
print("M v =", matvec(M, v), "  u . (M v) =", dot(u, matvec(M, v)))
print("M u =", matvec(M, u), "  (M u) . v =", dot(matvec(M, u), v))

# %% [markdown]
# **What to notice.** For the symmetric matrix both numbers are 7. For `[[1, 2], [0, 1]]` they are −1 and 13. The matrix can cross the dot product unchanged only when it equals its transpose; in general it crosses as its transpose.

# %% [markdown]
# ## Step 2: a quadratic form, term by term
#
# The cell prints every term `x_i · S_ij · x_j` of the double sum and then the total.
#
# **Say it aloud:** "q of x equals x transpose S x: every product of two components, weighted by the matching entry of S, added up."
#
# **Predict first:** for `S = [[2, 1], [1, 2]]` and `x = (1, −1)` there are four terms. Write them down. What is their sum?

# %%
S = [[2, 1], [1, 2]]     # <- edit me: try [[1, 1], [1, 1]] and [[1, 0], [0, -1]]
x = [1, -1]              # <- edit me

total = 0
for i in range(2):
    for j in range(2):
        term = x[i] * S[i][j] * x[j]
        print(f"x{i + 1} * S[{i + 1}][{j + 1}] * x{j + 1} = {x[i]} * {S[i][j]} * {x[j]} = {term}")
        total += term
print("x^T S x =", total)
print("pattern a x1^2 + 2 b x1 x2 + d x2^2 =", S[0][0] * x[0] ** 2 + 2 * S[0][1] * x[0] * x[1] + S[1][1] * x[1] ** 2)

# %% [markdown]
# **What to notice.** The terms are `2, −1, −1, 2` and the sum is 2. The two off-diagonal cells give the same product `x₁x₂`, which is why the cross coefficient in the pattern is *twice* the off-diagonal entry. With `[[1, 1], [1, 1]]` the total at `(1, −1)` is 0 for a nonzero `x`: that matrix is positive semidefinite and not positive definite.

# %% [markdown]
# ## Step 3: the three shapes of a quadratic form
#
# The first cell shows the lesson's figure. The second draws the level curves of the quadratic form of a matrix you choose, and prints its eigenvalues and its class.
#
# **Say it aloud:** "positive definite: a bowl. Positive semidefinite and not definite: a trough. Indefinite: a saddle."
#
# **Predict first:** which of the three panels has closed curves? For `[[1, 2], [2, 1]]`, whose entries are all positive, which shape do you expect?

# %%
show("028_quadratic_forms.png")

# %%
S_plot = np.array([[1.0, 2.0], [2.0, 1.0]])     # <- edit me: keep it symmetric, e.g. [[2, -1], [-1, 2]]

assert np.allclose(S_plot, S_plot.T), "use a symmetric matrix"
values = np.linalg.eigvalsh(S_plot)
kind = "positive definite" if values[0] > 1e-12 else "positive semidefinite, not definite" if values[0] > -1e-12 else "indefinite or negative"
grid = np.linspace(-2.2, 2.2, 221)
X1, X2 = np.meshgrid(grid, grid)
Q = S_plot[0, 0] * X1 ** 2 + 2 * S_plot[0, 1] * X1 * X2 + S_plot[1, 1] * X2 ** 2
fig, ax = plt.subplots(figsize=(6.2, 5.6))
positive = ax.contour(X1, X2, Q, levels=[0.5, 2, 5, 9], colors="#0072B2", linestyles="solid")
ax.clabel(positive, fmt="q = %g", fontsize=9)
if Q.min() < -0.5:
    negative = ax.contour(X1, X2, Q, levels=[-9, -5, -2, -0.5], colors="#D55E00", linestyles="dashed")
    ax.clabel(negative, fmt="q = %g", fontsize=9)
ax.axhline(0, color="black", lw=0.8)
ax.axvline(0, color="black", lw=0.8)
ax.set_aspect("equal")
ax.set_xlabel("x₁")
ax.set_ylabel("x₂")
ax.set_title(f"level curves of xᵀSx; eigenvalues {np.round(values, 3)}: {kind}\nsolid blue: positive values, dashed red: negative values")
plt.show()
print("eigenvalues:", values, "->", kind)
print("value at (1, -1):", float(np.array([1.0, -1.0]) @ S_plot @ np.array([1.0, -1.0])))

# %% [markdown]
# **What to notice.** `[[1, 2], [2, 1]]` has eigenvalues −1 and 3, so it is indefinite: the plot shows hyperbolas, and the value at `(1, −1)` is −2. All entries of the matrix are positive, and the matrix is still not positive definite. Try `[[2, -1], [-1, 2]]`: negative entries, eigenvalues 1 and 3, closed ellipses.

# %% [markdown]
# ## Step 4: the spectral decomposition S = QΛQᵀ
#
# The cell asks NumPy for the eigenvalues and orthonormal eigenvectors of a symmetric matrix, checks `QᵀQ = I`, rebuilds `S` as a sum of outer products, and evaluates the quadratic form in both coordinate systems. Then it shows the lesson's picture.
#
# **Say it aloud:** "S equals Q lambda Q transpose: change to eigenvector coordinates, scale each by its eigenvalue, change back."
#
# **Predict first:** `np.linalg.eigh` returns eigenvalues in ascending order. For `S = [[2, 1], [1, 2]]`, which eigenvalue comes first? For `x = (2, 0)`, what is `xᵀSx`?

# %%
S = np.array([[2.0, 1.0], [1.0, 2.0]])     # <- edit me: keep it symmetric
x = np.array([2.0, 0.0])                   # <- edit me

eigenvalues, Q = np.linalg.eigh(S)
print("eigenvalues (ascending):", eigenvalues)
print("Q =")
print(Q)
print("Q.T @ Q == I:", np.allclose(Q.T @ Q, np.eye(2)))
pieces = [eigenvalues[i] * np.outer(Q[:, i], Q[:, i]) for i in range(2)]
for i in range(2):
    print(f"{eigenvalues[i]:.0f} * q{i + 1} q{i + 1}^T =")
    print(pieces[i])
print("sum of the pieces == S:", np.allclose(pieces[0] + pieces[1], S))
z = Q.T @ x
print("z = Q^T x =", z)
print("x^T S x =", float(x @ S @ x), "  sum of eigenvalue * z^2 =", round(float(np.sum(eigenvalues * z ** 2)), 10))

# %%
show("028_symmetric_circle.png")

# %% [markdown]
# **What to notice.** The eigenvalue 1 comes first, then 3, the opposite of the order used by hand. The first column of `Q` is `(−0.707, 0.707)`: a unit eigenvector for 1 with the sign the library chose. The two pieces are `[[0.5, −0.5], [−0.5, 0.5]]` and `[[1.5, 1.5], [1.5, 1.5]]`, and they add up to `S`. The form is 8 by both routes. In the picture, the circle of unit vectors becomes an ellipse whose axes lie on the eigenvector lines, with half-lengths 3 and 1.

# %% [markdown]
# ## Step 5: an SVD by hand, in exact steps
#
# The cell follows the lesson's construction for a 2-by-2 matrix: form `AᵀA`, find its eigenvalues with the quadratic formula, take square roots, and compute `u_i = Av_i/σ_i` for the hand-chosen `v_i`.
#
# **Say it aloud:** "A v-i equals sigma-i u-i: the unit input direction v-i goes to the unit output direction u-i, stretched by sigma-i."
#
# **Predict first:** for `A = [[3, 0], [4, 5]]` compute `AᵀA` by hand (dot products of columns). Its trace is the sum of the two eigenvalues. What is `|det A|`, and what must the product of the singular values be?

# %%
A = [[3, 0], [4, 5]]

G = [[sum(A[k][i] * A[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
trace = G[0][0] + G[1][1]
det = G[0][0] * G[1][1] - G[0][1] * G[1][0]
root = math.isqrt(trace * trace - 4 * det)
lam = [F(trace + root, 2), F(trace - root, 2)]
sigma = [math.sqrt(value) for value in lam]
print("A^T A =", G, " eigenvalues:", [str(value) for value in lam])
print("singular values:", [round(value, 6) for value in sigma], " product:", round(sigma[0] * sigma[1], 6))

s2 = 1 / math.sqrt(2)
V = [[s2, s2], [-s2, s2]]     # v1 = (1, 1)/sqrt 2, v2 = (-1, 1)/sqrt 2
U = []
for i in range(2):
    Av = matvec(A, V[i])
    U.append([Av[0] / sigma[i], Av[1] / sigma[i]])
    print(f"A v{i + 1} = {[round(c, 6) for c in Av]}  length {math.hypot(*Av):.6f}  u{i + 1} = {[round(c, 6) for c in U[i]]}")
print("u1 . u2 =", round(dot(U[0], U[1]), 12) + 0.0)
rebuilt = [[round(sum(sigma[i] * U[i][r] * V[i][c] for i in range(2)), 9) for c in range(2)] for r in range(2)]
print("sigma1 u1 v1^T + sigma2 u2 v2^T =", rebuilt)

# %% [markdown]
# **What to notice.** `AᵀA = [[25, 20], [20, 25]]` with eigenvalues 45 and 5, so the singular values are `3√5 ≈ 6.708204` and `√5 ≈ 2.236068`; their product is 15, which is `|det A|`. The length of each `Av_i` equals its singular value. `u₁ = (1, 3)/√10` and `u₂ = (−3, 1)/√10` are orthogonal, and the two outer products add up to `A`.

# %% [markdown]
# ## Step 6: NumPy's SVD, and what a matrix does to the unit circle
#
# The first cell calls `np.linalg.svd` and checks the output against Step 5. The second shows the lesson's four-panel picture. The third draws the image of the unit circle under a matrix you choose, with its singular directions.
#
# **Say it aloud:** "U, s, V-h equals SVD of A. s is a vector of singular values, largest first. V-h is V transpose: its rows are the right singular vectors."
#
# **Predict first:** what are the three shapes for a 2-by-2 matrix? Is `Vh[0]` a row or a column of `Vh`? In the third cell, with `[[2, 0], [0, 0.5]]`, what will the ellipse look like?

# %%
A = np.array([[3.0, 0.0], [4.0, 5.0]])
U, s, Vh = np.linalg.svd(A)
print("shapes:", U.shape, s.shape, Vh.shape)
print("s =", s, " s**2 =", s ** 2)
print("U @ np.diag(s) @ Vh == A:", np.allclose(U @ np.diag(s) @ Vh, A))
for i in range(2):
    print(f"A @ Vh[{i}] == s[{i}] * U[:, {i}]:", np.allclose(A @ Vh[i], s[i] * U[:, i]))
print("|U| =")
print(np.abs(U))
print("|Vh| =")
print(np.abs(Vh))

# %%
show("028_svd_unit_circle.png")

# %%
A_plot = np.array([[2.0, 0.0], [0.0, 0.5]])     # <- edit me: try [[3, 0], [4, 5]], [[1, 1], [1, 1]], [[0, 2], [0, 0]]

U, s, Vh = np.linalg.svd(A_plot)
angles = np.linspace(0.0, 2.0 * np.pi, 361)
circle = np.vstack([np.cos(angles), np.sin(angles)])
image = A_plot @ circle
limit = max(1.3, 1.15 * float(s[0]))
fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
axes[0].plot(circle[0], circle[1], color="#555555")
axes[1].plot(image[0], image[1], color="#555555")
styles = [("#0072B2", "solid"), ("#D55E00", "dashed")]
for i, (colour, style) in enumerate(styles):
    v = Vh[i]
    Av = A_plot @ v
    axes[0].plot([0, v[0]], [0, v[1]], color=colour, linestyle=style, lw=2.5, label=f"v{i + 1}")
    axes[1].plot([0, Av[0]], [0, Av[1]], color=colour, linestyle=style, lw=2.5, label=f"A v{i + 1}, length {s[i]:.3f}")
for ax, title in zip(axes, ["unit circle and the input directions v₁, v₂", "its image under A: half-axes σ₁u₁ and σ₂u₂"]):
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.grid(True, color="#dddddd")
    ax.set_xlabel("first component")
    ax.set_ylabel("second component")
    ax.set_title(title)
    ax.legend(loc="upper left")
plt.show()
print("singular values:", s)

# %% [markdown]
# **What to notice.** Absolute entries show magnitudes only; they cannot validate the paired signs. Use orthonormality and reconstruction checks within a stated tolerance. With repeated singular values, compare the whole group's contribution or subspace, not individual vectors. The shapes are `(2, 2)`, `(2,)`, `(2, 2)`. `s**2` is `[45, 5]`, the eigenvalues of `AᵀA` from Step 5. `Vh[i]` is a *row* of `Vh`, and `U[:, i]` a *column* of `U`; with those, `Av_i = σ_iu_i` holds. In your own plot, `[[2, 0], [0, 0.5]]` gives an ellipse along the axes with half-lengths 2 and 0.5. With `[[1, 1], [1, 1]]` the second singular value is 0 and the ellipse collapses to a line segment. With `[[0, 2], [0, 0]]` the eigenvalues are both 0 and the singular values are 2 and 0.

# %% [markdown]
# ## Step 7: the rank-one example and the shapes NumPy returns
#
# The cell computes the full and the thin SVD of the lesson's 3-by-2 matrix, builds the 3-by-2 `Σ` by hand, and shows the error raised by a common mistake.
#
# **Say it aloud:** "A equals two times u-one v-one transpose. One positive singular value: rank one."
#
# **Predict first:** the columns of `A = [[1, 1], [1, 1], [0, 0]]` are equal. What is the rank? What are the two singular values? With the default arguments, what is the shape of `U`?

# %%
A = np.array([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
U, s, Vh = np.linalg.svd(A)
print("full: U", U.shape, " s", s.shape, " Vh", Vh.shape, " s =", s + 0.0)
Sigma = np.zeros((3, 2))
Sigma[:2, :2] = np.diag(s)
print("U @ Sigma @ Vh == A:", np.allclose(U @ Sigma @ Vh, A))
Ut, st, Vht = np.linalg.svd(A, full_matrices=False)
print("thin: U", Ut.shape, " s", st.shape, " Vh", Vht.shape)
print("sigma1 * outer(u1, v1) == A:", np.allclose(s[0] * np.outer(U[:, 0], Vh[0]), A))
print("|u1| =", np.abs(U[:, 0]), " |v1| =", np.abs(Vh[0]))
try:
    U @ np.diag(s) @ Vh
except ValueError as error:
    print("ValueError:", str(error)[:60])

# %% [markdown]
# **What to notice.** The singular values are 2 and 0: rank one. The full `U` is 3-by-3 and `s` has 2 entries, so `U @ np.diag(s) @ Vh` fails with a shape error; the repair is the 3-by-2 `Sigma` built by hand, or `full_matrices=False`. To three decimal places, `|u₁| ≈ (0.707, 0.707, 0)` and `|v₁| ≈ (0.707, 0.707)`, matching the magnitudes of the hand vectors `(1, 1, 0)/√2` and `(1, 1)/√2`. Absolute values alone cannot check that their signs are paired correctly.

# %% [markdown]
# ## Step 8: the pseudoinverse and the shortest minimizer
#
# The cell computes `A⁺`, applies it to a target you choose, and then walks along the nullspace direction to show that the fitted output stays the same while the parameter vector gets longer. Then it shows the lesson's picture.
#
# **Say it aloud:** "theta star equals A plus y: the least-squares solution of smallest norm."
#
# **Predict first:** `A⁺ = [[1/4, 1/4, 0], [1/4, 1/4, 0]]`. For `y = (2, 4, 5)`, what is `θ*`? If you change the third target to 500, what happens to `θ*`, and what happens to the squared error?

# %%
A = np.array([[1.0, 1.0], [1.0, 1.0], [0.0, 0.0]])
y = np.array([2.0, 4.0, 5.0])     # <- edit me: change the third entry, then the first

A_plus = np.linalg.pinv(A)
theta = A_plus @ y
print("A+ =")
print(A_plus + 0.0)
print("theta* =", theta, "  fitted =", A @ theta + 0.0, "  squared error =", round(float(np.sum((y - A @ theta) ** 2)), 6))
print("  t    theta* + t(1, -1)     fitted           squared norm")
for t in [0.0, 0.5, 1.0, -2.0]:
    candidate = theta + t * np.array([1.0, -1.0])
    print(f"{t:5.1f}   {candidate}   {A @ candidate + 0.0}   {float(candidate @ candidate):.4f}")

# %%
show("028_pseudoinverse_choice.png")

# %% [markdown]
# **What to notice.** `θ* = (1.5, 1.5)`, fitted `(3, 3, 0)`, squared error 27. Every row of the table has the same fitted output; the squared norm is `4.5 + 2t²`, smallest at `t = 0`. Changing the third target changes only the squared error, because the third column of `A⁺` is zero. In the picture, the blue line is the set of all minimizers and the green dot is the one nearest the origin.

# %% [markdown]
# ## Step 9: a tiny singular value
#
# The cell changes one entry of `A` by a tiny amount, so that the columns are almost but not exactly dependent, and solves twice: reciprocating every singular value, and reciprocating only those above a threshold.
#
# **Say it aloud:** "one over a tiny singular value is a huge number."
#
# **Predict first:** the second singular value will be about half of `tiny`. Roughly how large will the parameters be if it is reciprocated?

# %%
tiny = 1e-10                  # <- edit me: try 1e-3 and 1e-6
threshold_factor = 1e-6       # <- edit me

A_near = np.array([[1.0, 1.0], [1.0, 1.0 + tiny], [0.0, 0.0]])
y = np.array([2.0, 4.0, 5.0])
U, s, Vh = np.linalg.svd(A_near, full_matrices=False)
print("singular values:", f"{s[0]:.4f}", f"{s[1]:.0e}")
naive = (Vh.T * (1.0 / s)) @ U.T @ y
print("all reciprocated: largest |theta| =", f"{np.max(np.abs(naive)):.0e}", " fitted =", np.round(A_near @ naive, 3) + 0.0)
keep = s > threshold_factor * s[0]
reciprocal = np.zeros_like(s)
reciprocal[keep] = 1.0 / s[keep]
kept = (Vh.T * reciprocal) @ U.T @ y
print("thresholded:      theta =", np.round(kept, 6), " fitted =", np.round(A_near @ kept, 3) + 0.0)

# %% [markdown]
# **What to notice.** The mask selects entries before division, so discarded zeros are never reciprocated. `np.where(condition, 1.0 / s, 0.0)` would compute every reciprocal first. The singular values print as `2.0000` and `5e-11`. Reciprocating both gives parameters of size `2e+10` and a fitted output that rounds to `(2, 4, 0)` at three decimal places. Thresholding gives parameters that round to `(1.5, 1.5)` at six decimal places and fitted output `(3, 3, 0)` at three decimal places. These rounded prints do not establish exact equality. A change of `1e-10` in one entry of the matrix moved the first answer by ten orders of magnitude. With `tiny = 1e-3` the second singular value (about `5e-4`) is above the threshold and both routes agree to the displayed precision, giving `θ ≈ (−1998, 2000)` to the nearest integer: still large, because the columns are still nearly dependent.

# %% [markdown]
# ## Step 10: low-rank approximation
#
# The first cell shows the lesson's picture. The second truncates the SVD of a random 6-by-4 matrix at a rank you choose and compares the error with the sum of the squares of the discarded singular values. It draws the singular values and marks the kept ones.
#
# **Say it aloud:** "the squared Frobenius error of A-k is the sum of the squares of the singular values that were dropped."
#
# **Predict first:** for singular values 5, 2, 1, what is the squared error after keeping one direction? In the second cell, will keeping the first `k` columns of `A` do better or worse than the truncated SVD?

# %%
show("028_low_rank_error.png")

# %%
k = 2                         # <- edit me: 0, 1, 2, 3 or 4
seed = 0                      # <- edit me

rng = np.random.default_rng(seed)
A = rng.normal(size=(6, 4))
U, s, Vh = np.linalg.svd(A, full_matrices=False)
A_k = (U[:, :k] * s[:k]) @ Vh[:k]
columns_only = A.copy()
columns_only[:, k:] = 0.0
print("singular values:", np.round(s, 4))
print("||A - A_k||_F^2 =", round(float(np.sum((A - A_k) ** 2)), 4), "  sum of discarded s^2 =", round(float(np.sum(s[k:] ** 2)), 4))
print("keeping the first k columns instead: squared error", round(float(np.sum((A - columns_only) ** 2)), 4))
fig, ax = plt.subplots(figsize=(6.5, 4.2))
positions = np.arange(1, len(s) + 1)
ax.bar(positions[:k], s[:k] ** 2, color="#0072B2", label="kept", hatch="//", edgecolor="black")
ax.bar(positions[k:], s[k:] ** 2, color="#E69F00", label="discarded (their sum is the squared error)", edgecolor="black")
ax.set_xticks(positions)
ax.set_xlabel("index i of the singular value")
ax.set_ylabel("σᵢ²")
ax.set_title(f"squared singular values of a random 6-by-4 matrix; rank kept k = {k}")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** For 5, 2, 1 the squared error after keeping one direction is `4 + 1 = 5`. In the second cell with `k = 2` the two printed numbers agree (`4.2476`), and keeping the first two columns is worse (`7.3195`). The orange bars are exactly the error. Change `k` and the split moves; change `seed` and the matrix changes, and the equality still holds.

# %% [markdown]
# ## Step 11: can the SVD see a rank-2 signal under noise?
#
# The cell builds a 20-by-15 matrix of exact rank 2 (singular values 10 and 6), adds noise of a size you choose, and reports the singular values, the rank that `np.linalg.matrix_rank` returns, and how far the rank-2 truncation is from the noiseless signal. It plots the singular values.
#
# **Say it aloud:** "exact rank counts every nonzero singular value; numerical rank counts those above a threshold. `matrix_rank` is a numerical rank: its default threshold is the largest singular value times max(m, n) times machine epsilon, about 4.4e-14 here for noise 0.1."
#
# **Predict first:** with noise 0.1, what rank will `matrix_rank` report with its default threshold? Will the plot still show a visible drop after the second singular value? What about noise 1.0?

# %%
noise_size = 0.1              # <- edit me: try 0.0, 0.01, 1.0

rng = np.random.default_rng(0)
U0, _ = np.linalg.qr(rng.normal(size=(20, 2)))
V0, _ = np.linalg.qr(rng.normal(size=(15, 2)))
signal = 10.0 * np.outer(U0[:, 0], V0[:, 0]) + 6.0 * np.outer(U0[:, 1], V0[:, 1])
W = signal + noise_size * rng.normal(size=(20, 15))
U, s, Vh = np.linalg.svd(W, full_matrices=False)
W2 = (U[:, :2] * s[:2]) @ Vh[:2]
print("first four singular values:", np.round(s[:4], 3))
print("matrix_rank (default threshold):", int(np.linalg.matrix_rank(W)), "  singular values above 1.5:", int(np.sum(s > 1.5)))
print("rank-2 truncation misses the signal by", f"{100 * float(np.linalg.norm(W2 - signal) / np.linalg.norm(signal)):.1f}%")
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot(np.arange(1, 16), s, marker="o", color="#0072B2")
ax.axhline(1.5, color="#D55E00", linestyle="dashed", label="threshold 1.5")
ax.set_xlabel("index i")
ax.set_ylabel("singular value σᵢ")
ax.set_title(f"singular values of signal + noise (noise size {noise_size})")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** With noise 0.1 `matrix_rank` reports 15, the largest possible (the noise is far above its default threshold of about 4.4e-14), although the plot shows two large singular values and then a clear drop; two values are above the threshold, and the rank-2 truncation misses the signal by 7.0 percent. With noise 1.0 the drop is gone, 14 values exceed the threshold, and the truncation misses the signal by about 83 percent. (The lesson's snippet draws its random numbers in a different order, so its percentages differ a little from these.) "The rank" of real data is a statement about a threshold.

# %% [markdown]
# ## Try it 1
#
# Classify `S = [[4, -2], [-2, 1]]` (exercise 2 of the lesson): write its quadratic form, find a nonzero `x` where the form is zero, and confirm with the eigenvalues.
#
# **Say it aloud:** "the form is a perfect square, so it is never negative, and it is zero on a whole line."
#
# **Predict first:** the form is `4x₁² − 4x₁x₂ + x₂²`. Which square is that? Which direction makes it zero?

# %%
S = np.array([[4.0, -2.0], [-2.0, 1.0]])
x = np.array([1.0, 2.0])
print("x^T S x at (1, 2):", float(x @ S @ x))
print("S @ (1, 2) =", S @ x)
print("eigenvalues:", np.linalg.eigvalsh(S) + 0.0)

# %% [markdown]
# **Worked answer.** `4x₁² − 4x₁x₂ + x₂² = (2x₁ − x₂)²`. It is zero when `x₂ = 2x₁`, for example at `(1, 2)`, and `S(1, 2) = (0, 0)`. The eigenvalues are 0 and 5 (trace 5, determinant 0): positive semidefinite, not positive definite.

# %% [markdown]
# ## Try it 2
#
# Find the singular values of `diag(−3, 2)` (exercise 3) and compare them with its eigenvalues.
#
# **Say it aloud:** "singular values are square roots of the eigenvalues of A transpose A, so they are never negative."
#
# **Predict first:** the eigenvalues are −3 and 2. What are the singular values, in the library's order?

# %%
D = np.diag([-3.0, 2.0])
U, s, Vh = np.linalg.svd(D)
print("eigenvalues:", np.linalg.eigvalsh(D))
print("singular values:", s)
print("D^T D =")
print(D.T @ D)
print("u1 =", U[:, 0] + 0.0, " v1 =", Vh[0] + 0.0, " D @ v1 =", D @ Vh[0] + 0.0)

# %% [markdown]
# **Worked answer.** `DᵀD = diag(9, 4)`, so the singular values are 3 and 2, largest first. The eigenvalue −3 has absolute value 3; its sign is carried by the singular vectors: `Dv₁ = 3u₁` holds with `u₁ = −v₁`. For a symmetric matrix the singular values are the absolute values of the eigenvalues.

# %% [markdown]
# ## Try it 3
#
# For the wide matrix `A = [1 1]` (exercise 4), find the minimum-norm solution of `Aθ = 4` and compare it with two other solutions.
#
# **Say it aloud:** "every theta with theta-one plus theta-two equal to four fits exactly; the pseudoinverse picks the shortest."
#
# **Predict first:** what is the only positive singular value? Which point of the line `θ₁ + θ₂ = 4` is nearest the origin?

# %%
A = np.array([[1.0, 1.0]])
target = np.array([4.0])
theta = np.linalg.pinv(A) @ target
print("singular values:", np.linalg.svd(A, compute_uv=False))
print("pinv(A) =", np.linalg.pinv(A).ravel())
print("theta* =", theta, " A @ theta* =", A @ theta)
for other in [np.array([4.0, 0.0]), np.array([5.0, -1.0])]:
    print("another solution", other, " A @ theta =", A @ other, " squared norm", float(other @ other), "against", round(float(theta @ theta), 10))

# %% [markdown]
# **Worked answer.** `AᵀA = [[1, 1], [1, 1]]` has eigenvalues 2 and 0, so the singular value is `√2 ≈ 1.414214`. `A⁺ = (1/2, 1/2)` as a column, and `θ* = (2, 2)` with squared norm 8. `(4, 0)` and `(5, −1)` also give `Aθ = 4`, with squared norms 16 and 26.

# %% [markdown]
# ## Try it 4
#
# Build the best rank-one approximation of `A = [[2, 2], [−1, 1]]` (problem 2 of the lesson's extra practice) and check its error against the theorem.
#
# **Say it aloud:** "keep the largest singular direction; the squared error is the square of the one that was dropped."
#
# **Predict first:** the singular values are `2√2` and `√2`. What is `A₁`? What is `‖A − A₁‖_F²`?

# %%
A = np.array([[2.0, 2.0], [-1.0, 1.0]])
U, s, Vh = np.linalg.svd(A)
A1 = s[0] * np.outer(U[:, 0], Vh[0])
print("singular values:", s)
print("A1 =")
print(np.round(A1, 10) + 0.0)
print("||A - A1||_F^2 =", round(float(np.sum((A - A1) ** 2)), 10), "  s[1]^2 =", round(float(s[1] ** 2), 10))
print("||A||_F^2 =", float(np.sum(A * A)), "  s[0]^2 + s[1]^2 =", round(float(np.sum(s ** 2)), 10))

# %% [markdown]
# **Worked answer.** `A₁ = [[2, 2], [0, 0]]`: the first row of `A`, which is the longer of its two orthogonal rows. The squared error is `(−1)² + 1² = 2 = σ₂²`, and `‖A‖_F² = 10 = 8 + 2`.

# %% [markdown]
# ## Try it 5
#
# A LoRA-style update: multiply a 6-by-2 matrix by a 2-by-8 matrix and inspect the singular values of the product. Then count trainable numbers.
#
# **Say it aloud:** "a product B A with r columns in B has rank at most r."
#
# **Predict first:** how many of the six singular values of the 6-by-8 product can be nonzero? For a 768-by-768 layer and `r = 8`, how many numbers do the factors hold, and how many does the full matrix hold?

# %%
r = 2                         # <- edit me: try 1, 3
rng = np.random.default_rng(0)
B = rng.normal(size=(6, r))
A = rng.normal(size=(r, 8))
s = np.linalg.svd(B @ A, compute_uv=False)
print("singular values of B @ A:", np.round(s, 4) + 0.0)
print("number above 1e-10:", int(np.sum(s > 1e-10)))
d = 768
rank = 8
print("768 x 768 full:", d * d, "  factors with r = 8:", rank * (d + d), "  ratio:", d * d / (rank * (d + d)))

# %% [markdown]
# **Worked answer.** Two singular values are nonzero (`5.6101` and `2.5527`) and four are zero: every column of `BA` is a combination of the two columns of `B`. The full 768-by-768 matrix holds 589,824 numbers and the two factors hold `8·(768 + 768) = 12,288`, a ratio of 48: the count in section 17.9 of the main tutorial.

# %% [markdown]
# ## Clean up
#
# The cell deletes the temporary folder that held the figure files.
#
# **Say it aloud:** "remove the tree at figure folder."
#
# **Predict first:** what does the cell print after the folder is gone?

# %%
shutil.rmtree(figure_folder)
print("temporary folder removed:", not figure_folder.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote remains on disk.
