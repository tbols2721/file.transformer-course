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
# # Prereq 027 workbench: orthogonality, least squares and QR
#
# Companion to [lesson 027](../../prereq/lessons/03_linear_algebra/027_orthogonality_least_squares_and_qr.md). It follows the lesson's order: orthogonality and Pythagoras, projection onto a line and onto a plane, the projection matrix, the normal equations, the three-observation line fit, Gram–Schmidt and QR, least squares through QR, and the floating-point experiment.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`. Change one thing at a time and predict the new output first.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy, SymPy and Matplotlib. It writes only into a temporary folder that it deletes.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries and loads the lesson's figure script by its file path, so that the pictures below are drawn by the same code that made the lesson's pictures.
#
# **Say it aloud:** "from fractions import Fraction as F" gives the exact rational type the short name `F`.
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
import sympy as sp
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f027.py"
spec = importlib.util.spec_from_file_location("f027", script)
f027 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f027)

figure_folder = Path(tempfile.mkdtemp(prefix="pq027_"))
figure_paths = {p.name: p for p in f027.make(figure_folder)}
# %matplotlib inline
print(sorted(figure_paths))


def show(name):
    """Display one of the lesson's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


def dot(u, v):
    """The dot product of two lists: multiply matching components, then add."""
    return sum(a * b for a, b in zip(u, v))


# %% [markdown]
# **What to notice.** Five names. `f027.make` drew all five pictures into a temporary folder. `show(name)` displays one of them. The line `%matplotlib inline` comes after `make` on purpose: `make` switches Matplotlib to a file-only mode, and the magic switches it back so that later plots appear in the notebook. The helper `dot` is used in most cells below.

# %% [markdown]
# ## Step 1: orthogonal vectors and the Pythagorean identity
#
# The cell computes `u·v`, then both sides of `‖u+v‖² = ‖u‖² + ‖v‖²`, and the difference between them.
#
# **Say it aloud:** "the squared norm of u plus v equals the squared norm of u plus the squared norm of v, when u and v are orthogonal."
#
# **Predict first:** for `u = (1, 2)` and `v = (2, −1)`, what is `u·v`? For `v = (1, 1)` what is the difference between the two sides?

# %%
u = [1, 2]        # <- edit me
v = [2, -1]       # <- edit me: try [1, 1]

d = dot(u, v)
total = [a + b for a, b in zip(u, v)]
left = dot(total, total)
right = dot(u, u) + dot(v, v)
print("u . v =", d, " orthogonal:", d == 0)
print("||u+v||^2 =", left)
print("||u||^2 + ||v||^2 =", right)
print("difference =", left - right, " and 2 (u . v) =", 2 * d)

# %% [markdown]
# **What to notice.** The difference always equals `2(u·v)`. It is zero exactly when the vectors are orthogonal. With `v = [1, 1]` the two sides are 13 and 7, and the difference 6 is `2·3`.

# %% [markdown]
# ## Step 2: project onto a line, and see that the projection is the closest point
#
# The cell projects `y` onto the line spanned by `a` with exact fractions, checks that the residual is orthogonal to `a`, and plots the vectors together with the squared distance to every point `t·a` of the line.
#
# **Say it aloud:** "p equals a-dot-y over a-dot-a, times a. e equals y minus p."
#
# **Predict first:** for `y = (3, 1)` and `a = (1, 1)`: the coefficient, `p`, `e`, and the smallest squared distance.

# %%
y = [3, 1]        # <- edit me
a = [1, 1]        # <- edit me: any nonzero direction

coefficient = F(dot(a, y), dot(a, a))
p = [coefficient * component for component in a]
e = [yi - pi for yi, pi in zip(y, p)]
print("coefficient (a.y)/(a.a) =", coefficient)
print("p =", [str(c) for c in p], " e =", [str(c) for c in e])
print("e . a =", dot(e, a), "  ||e||^2 =", dot(e, e))
print("Pythagoras:", dot(y, y), "=", dot(p, p), "+", dot(e, e))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ax = axes[0]
reach = max(abs(c) for c in y + [float(c) for c in p]) + 1.5
ax.plot([-reach * a[0], reach * a[0]], [-reach * a[1], reach * a[1]], color="grey", lw=1.2, label="the line span{a}")
ax.annotate("", xy=y, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#0072B2", lw=2.2))
ax.annotate("", xy=[float(c) for c in p], xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#009E73", lw=2.2))
ax.plot([float(p[0]), y[0]], [float(p[1]), y[1]], color="#D55E00", lw=2.2, linestyle="--", label="residual e (dashed)")
ax.text(y[0], y[1], "  y", color="#0072B2", fontsize=13)
ax.text(float(p[0]), float(p[1]), "  p", color="#009E73", fontsize=13)
ax.set_xlim(-reach, reach)
ax.set_ylim(-reach, reach)
ax.set_aspect("equal")
ax.grid(True, color="#dddddd")
ax.set_xlabel("first component")
ax.set_ylabel("second component")
ax.legend(loc="lower right")
ax.set_title("y, its projection p, and the residual")
ax = axes[1]
ts = np.linspace(float(coefficient) - 3, float(coefficient) + 3, 200)
distance_squared = [(y[0] - t * a[0]) ** 2 + (y[1] - t * a[1]) ** 2 for t in ts]
ax.plot(ts, distance_squared, color="#0072B2", lw=2.2, label="squared distance from y to t·a")
ax.axhline(float(dot(e, e)), color="#D55E00", linestyle="--", label="||e||² (dashed)")
ax.plot([float(coefficient)], [float(dot(e, e))], "o", color="#009E73", ms=10, label="minimum, at the coefficient")
ax.set_xlabel("t")
ax.set_ylabel("squared distance")
ax.grid(True, color="#dddddd")
ax.legend(loc="upper center")
ax.set_title("No point of the line is closer than p")
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** Coefficient 2, `p = (2, 2)`, `e = (1, −1)`, `e·a = 0`, and `10 = 8 + 2`. In the right plot the curve touches the dashed line `‖e‖²` at exactly one value of `t`, the coefficient. Change `y` or `a`: the plot redraws, and `e·a` stays 0. The next cell shows the lesson's own version of this picture.

# %% [markdown]
# ### The lesson's picture of Step 2
#
# The cell displays the lesson's figure for the line example.
#
# **Say it aloud:** "the residual meets the line at a right angle."
#
# **Predict first:** how long are the dotted segments from `y` to the other candidates `z = (1, 1)` and `z = (3, 3)`?

# %%
show("027_projection_line.png")

# %% [markdown]
# **What to notice.** Each dotted segment has length 2 (squared length 4 = 2 + 2 in the right panel), longer than the residual's length `√2`.

# %% [markdown]
# ## Step 3: project onto a plane with an orthogonal basis
#
# The cell checks that the basis vectors are orthogonal, adds one one-direction projection per basis vector, and checks the residual against every basis vector.
#
# **Say it aloud:** "p is the sum over the basis of a-j-dot-y over a-j-dot-a-j, times a-j. The formula needs an orthogonal basis."
#
# **Predict first:** for `y = (1, 2, 2)` and the basis `(1, 1, 1)`, `(−1, 0, 1)`: the two coefficients and `p`.

# %%
y = [1, 2, 2]                         # <- edit me
basis = [[1, 1, 1], [-1, 0, 1]]       # <- edit me: try the NON-orthogonal basis [[1, 1, 1], [0, 1, 2]]

print("basis is orthogonal:", dot(basis[0], basis[1]) == 0)
p = [F(0)] * len(y)
for a in basis:
    coefficient = F(dot(a, y), dot(a, a))
    print("direction", a, "coefficient", coefficient)
    p = [pi + coefficient * component for pi, component in zip(p, a)]
e = [yi - pi for yi, pi in zip(y, p)]
print("p =", [str(c) for c in p])
print("e =", [str(c) for c in e])
print("e . each basis vector:", [str(dot(e, a)) for a in basis])

# %% [markdown]
# **What to notice.** Coefficients `5/3` and `1/2`, `p = (7/6, 5/3, 13/6)`, `e = (−1/6, 1/3, −1/6)`, and both dot products are 0. With the non-orthogonal basis the first line prints `False`, the "projection" becomes `(5/3, 43/15, 61/15)` and the last line is no longer zeros: the formula was used outside its condition.

# %% [markdown]
# ## Step 4: the projection matrix, and QᵀQ against QQᵀ
#
# The cell builds `Q` with the orthonormal columns `(1, 1, 1)/√3` and `(−1, 0, 1)/√2` in NumPy and prints both products and the three tests of a projection matrix.
#
# **Say it aloud:** "Q transpose Q is the small identity. Q Q transpose is the projection matrix: symmetric, equal to its own square, with trace equal to the dimension."
#
# **Predict first:** the shapes of `Q.T @ Q` and `Q @ Q.T`, and the trace of `Q @ Q.T`.

# %%
np.set_printoptions(precision=4, suppress=True)
Q = np.column_stack([np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0), np.array([-1.0, 0.0, 1.0]) / np.sqrt(2.0)])
P = Q @ Q.T
print("Q.T @ Q, shape", (Q.T @ Q).shape)
print(Q.T @ Q)
print("P = Q @ Q.T, shape", P.shape)
print(P)
print("P symmetric:", np.allclose(P, P.T), " P @ P == P:", np.allclose(P @ P, P), " trace:", round(float(np.trace(P)), 10))
y = np.array([1.0, 2.0, 2.0])         # <- edit me
print("P @ y =", P @ y, " (7/6, 5/3, 13/6 =", np.array([7 / 6, 5 / 3, 13 / 6]), ")")

# %% [markdown]
# **What to notice.** `QᵀQ` is 2-by-2 and is the identity. `QQᵀ` is 3-by-3 with entries `5/6 ≈ 0.8333`, `1/3 ≈ 0.3333`, `−1/6 ≈ −0.1667`; it is not the identity. Its trace is 2, the dimension of the plane.

# %% [markdown]
# ### The lesson's picture of Step 4
#
# The cell displays the three grids `Q`, `QᵀQ` and `QQᵀ`.
#
# **Say it aloud:** "same Q, two products, two shapes."
#
# **Predict first:** which grid has only ones and zeros?

# %%
show("027_projection_matrix_shapes.png")

# %% [markdown]
# **What to notice.** Only the middle grid, `QᵀQ`. The right grid shows the fractions you computed by hand in the lesson.

# %% [markdown]
# ## Step 5: the normal equations for a line fit, in exact arithmetic
#
# The cell builds the design matrix from the inputs, forms `AᵀA` and `Aᵀy`, solves the 2-by-2 system by elimination, and checks `Aᵀr = 0`. It also prints two error summaries: `SSE`, the **sum of squared errors** `r·r = ‖r‖²`, and `MSE`, the **mean squared error** `SSE/m` for `m` observations.
#
# **Say it aloud:** "A transpose A theta equals A transpose y: the residual is orthogonal to every column."
#
# **Predict first:** for `x = 0, 1, 2` and `y = 1, 2, 2`: the four entries of `AᵀA`, the two of `Aᵀy`, then `α` and `β`.

# %%
x = [0, 1, 2]     # <- edit me (keep at least two different inputs)
y = [1, 2, 2]     # <- edit me

A = [[1, value] for value in x]
ones = [row[0] for row in A]
inputs = [row[1] for row in A]
G = [[dot(ones, ones), dot(ones, inputs)], [dot(inputs, ones), dot(inputs, inputs)]]
b = [dot(ones, y), dot(inputs, y)]
print("A^T A =", G, "  A^T y =", b)
multiplier = F(G[1][0], G[0][0])
beta = F(b[1] - multiplier * b[0]) / (G[1][1] - multiplier * G[0][1])
alpha = (b[0] - G[0][1] * beta) / G[0][0]
print("alpha =", alpha, " beta =", beta)
fitted = [alpha + beta * value for value in x]
r = [target - f for target, f in zip(y, fitted)]
print("fitted    =", [str(f) for f in fitted])
print("residuals =", [str(c) for c in r])
print("ones . r =", dot(ones, r), "  x . r =", dot(inputs, r), "  SSE =", dot(r, r), "  MSE =", dot(r, r) / len(y))

# %% [markdown]
# **What to notice.** `AᵀA = [[3, 3], [3, 5]]`, `Aᵀy = [5, 6]`, `α = 7/6`, `β = 1/2`, residuals `−1/6, 1/3, −1/6`, both dot products 0, `SSE = 1/6`, `MSE = 1/18`. Change one target: the parameters change and the two zeros remain, because the cell re-solves.

# %% [markdown]
# ## Step 6: the same fit with NumPy, and a plot that follows your data
#
# The cell calls `np.linalg.lstsq`, prints its four return values, and draws the points, the fitted line and the residuals.
#
# **Say it aloud:** "lstsq returns the solution, a residual-sums array that can be empty, the numerical rank, and the singular values."
#
# **Predict first:** what is the rank for the lesson's data? What would it be if all inputs were equal?

# %%
x = np.array([0.0, 1.0, 2.0])     # <- edit me: add points, move points
y = np.array([1.0, 2.0, 2.0])     # <- edit me

A = np.column_stack([np.ones(len(x)), x])
theta, residual_sums, rank, singular_values = np.linalg.lstsq(A, y)
fitted = A @ theta
r = y - fitted
print("theta =", theta, " residual_sums =", residual_sums, " rank =", rank)
print("SSE from r @ r =", float(r @ r))
print("largest |A.T @ r| below 1e-9:", bool(np.max(np.abs(A.T @ r)) < 1e-9))

fig, ax = plt.subplots(figsize=(7, 5))
grid = np.linspace(x.min() - 0.5, x.max() + 0.5, 50)
ax.plot(grid, theta[0] + theta[1] * grid, color="#009E73", lw=2.2, label="fitted line")
ax.plot(x, y, "o", color="#0072B2", ms=10, label="observed targets")
ax.plot(x, fitted, "D", color="#009E73", ms=7, label="fitted values")
for xi, yi, fi in zip(x, y, fitted):
    ax.plot([xi, xi], [fi, yi], color="#D55E00", lw=2.2, linestyle="--")
ax.plot([], [], color="#D55E00", lw=2.2, linestyle="--", label="residuals (dashed)")
ax.set_xlabel("input x")
ax.set_ylabel("target y")
ax.grid(True, color="#dddddd")
ax.legend()
ax.set_title(f"y-hat = {theta[0]:.4f} + {theta[1]:.4f} x,  SSE = {float(r @ r):.4f}")
plt.show()

# %% [markdown]
# **What to notice.** `theta` approximates `(7/6, 1/2)`; the displayed SSE `0.1667` approximates `1/6`; the rank is 2. The residual-sums array supplies the SSE only if the reported rank equals the number of columns and there are more rows than columns. Otherwise it is empty; compute `r @ r` directly. If every input were equal, the rank would be 1 and `lstsq` would return the shortest of infinitely many minimizers. The absolute-tolerance check is a diagnostic, whose interpretation depends on data scales and sensitivity. For `A = [10⁻¹⁴]`, `y = [1]`, `θ = [0]`, it passes despite loss 1 when the minimum is 0.

# %% [markdown]
# ### The lesson's picture of Step 6: two views of one fit
#
# The cell displays the data view and the column view side by side.
#
# **Say it aloud:** "three points and a line in the data view; one point and a plane in the column view."
#
# **Predict first:** in the right panel, how many points represent the three targets?

# %%
show("027_line_fit_two_views.png")

# %% [markdown]
# **What to notice.** One point, `y = (1, 2, 2)`. Each axis of the right panel is one observation. The dotted residual is the vector `(−1/6, 1/3, −1/6)`, the same three numbers as the three dashed gaps on the left.

# %% [markdown]
# ## Step 7: dependent columns
#
# The cell uses a design matrix with two equal columns, tries several parameter vectors, and asks `lstsq` which one it returns.
#
# **Say it aloud:** "the fitted output is unique; the parameters are not. They differ by nullspace vectors."
#
# **Predict first:** for `A = [[1, 1], [1, 1]]`, `y = (3, 1)`: the fitted output, and the parameter vector `lstsq` returns.

# %%
A = np.array([[1.0, 1.0], [1.0, 1.0]])
y = np.array([3.0, 1.0])              # <- edit me
for theta in [np.array([2.0, 0.0]), np.array([0.0, 2.0]), np.array([5.0, -3.0])]:   # <- edit me: any pair with sum 2
    r = y - A @ theta
    print("theta", theta, "fitted", A @ theta, "SSE", float(r @ r), "A.T @ r", A.T @ r)
theta, residual_sums, rank, _ = np.linalg.lstsq(A, y)
print("lstsq returns", np.round(theta, 12), "with rank", rank)
print("residual_sums =", residual_sums.tolist(), " direct SSE =", round(float((y - A @ theta) @ (y - A @ theta)), 12))
try:
    np.linalg.solve(A.T @ A, A.T @ y)
except np.linalg.LinAlgError as error:
    print("np.linalg.solve on the normal equations ->", type(error).__name__ + ":", error)

# %% [markdown]
# **What to notice.** Every listed `theta` gives fitted output `(2, 2)`, SSE 2 and `Aᵀr = 0`. `lstsq` returns `(1, 1)` to rounding, the shortest one, and reports rank 1. Its empty `residual_sums = []` supplies no SSE; the direct calculation gives 2. Solving the normal equations directly fails with `Singular matrix`.

# %% [markdown]
# ## Step 8: Gram–Schmidt, one column at a time
#
# The cell defines modified Gram–Schmidt with a second projection pass (reorthogonalization), runs it on the lesson's columns, and prints the computed factors. Each pass uses the current remainder and adds the removed coefficient to `R`. The second pass reduces components left by rounding.
#
# **Say it aloud:** "u-j equals a-j minus its projections onto the earlier q's; q-j equals u-j over its norm."
#
# **Predict first:** for `a₁ = (1, 1, 0)`, `a₂ = (1, 0, 1)`: `r₁₁`, `r₁₂`, `u₂`, `r₂₂`.

# %%
def gram_schmidt(columns, tolerance=1e-12):
    """Reorthogonalize; reject residual norms <= tolerance times original column norms."""
    n = len(columns)
    qs = []
    R = [[0.0] * n for _ in range(n)]
    for j, a in enumerate(columns):
        u = [float(value) for value in a]
        for _ in range(2):
            for i, q in enumerate(qs):
                correction = dot(q, u)
                R[i][j] += correction
                u = [uk - correction * qk for uk, qk in zip(u, q)]
        R[j][j] = math.sqrt(dot(u, u))
        if R[j][j] <= tolerance * math.sqrt(dot(a, a)):
            raise ValueError(f"column {j + 1} is numerically dependent at the chosen tolerance")
        qs.append([uk / R[j][j] for uk in u])
    return qs, R


columns = [[1, 1, 0], [1, 0, 1]]      # <- edit me: try [[3, 1], [1, 2]], or a dependent pair
qs, R = gram_schmidt(columns)
for j, q in enumerate(qs):
    print(f"q{j + 1} =", [round(value, 6) for value in q])
for row in R:
    print("R row:", [round(value, 6) for value in row])
print("q1.q2 =", round(dot(qs[0], qs[1]), 12) + 0.0)
eps_check = 1e-8
for label, test_columns in [
    ("third is the sum", [[1, eps_check, 0], [1, 0, eps_check], [2, eps_check, eps_check]]),
    ("independent but below tolerance", [[1, 0], [1, 1e-14]]),
]:
    try:
        gram_schmidt(test_columns)
        print(label, "-> accepted")
    except ValueError as error:
        print(label, "-> ValueError:", error)

# %% [markdown]
# **What to notice.** The six-decimal values approximate the hand factors: `r₁₁ ≈ 1.414214`, `r₁₂ ≈ 0.707107`, `r₂₂ ≈ 1.224745`, from `√2`, `1/√2`, `√(3/2)`. The computed `q₂` approximates `(1, −1, 2)/√6`. The last two checks both raise `ValueError`. The first has an exactly dependent third column. The second has independent columns, but its remainder is below the threshold. The test detects numerical dependence at the chosen tolerance; it does not prove exact dependence. Two passes repair the classical loop's failure on the first input, without guaranteeing accuracy for arbitrary inputs. Step 11 retains the classical loop to measure its loss of orthogonality.

# %% [markdown]
# ### The same steps with exact surds (SymPy), and the lesson's picture
#
# The cell repeats the calculation with SymPy so that `√2` stays exact, then shows the three-panel figure of the two-dimensional warm-up.
#
# **Say it aloud:** "SymPy writes one over root two as root two over two."
#
# **Predict first:** the exact value of `r₂₂²`.

# %%
a1, a2 = sp.Matrix([1, 1, 0]), sp.Matrix([1, 0, 1])
r11 = sp.sqrt(a1.dot(a1))
q1 = a1 / r11
r12 = q1.dot(a2)
u2 = a2 - r12 * q1
r22 = sp.sqrt(u2.dot(u2))
q2 = u2 / r22
print("r11 =", r11, " r12 =", r12, " r22 =", r22, " r22^2 =", r22 ** 2)
print("q1 =", list(q1), " q2 =", list(q2))
show("027_gram_schmidt_steps.png")

# %% [markdown]
# **What to notice.** `r22^2 = 3/2`. In the picture, the middle panel is the subtraction and the right panel is the normalization.

# %% [markdown]
# ## Step 9: NumPy's QR and the sign convention
#
# The cell compares `np.linalg.qr` with the hand factors and flips signs so that the diagonal of `R` is positive.
#
# **Say it aloud:** "Q R equals Q D times D R for any diagonal D of plus and minus ones."
#
# **Predict first:** will `Q @ R` equal `A` before the sign change? After it?

# %%
A = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])     # <- edit me
Q, R = np.linalg.qr(A)
print("diagonal of R from NumPy:", np.diag(R))
signs = np.sign(np.diag(R))
Q_hand, R_hand = Q * signs, signs[:, None] * R
print("R with a positive diagonal:")
print(R_hand)
print("Q @ R == A before:", np.allclose(Q @ R, A), " after:", np.allclose(Q_hand @ R_hand, A))
print("the projection Q Q^T is the same either way:", np.allclose(Q @ Q.T, Q_hand @ Q_hand.T))

# %% [markdown]
# **What to notice.** Both products equal `A`. The factors differ by signs; the projection `QQᵀ` does not. Compare factorizations through `QR` and `QQᵀ`, never entry by entry.

# %% [markdown]
# ## Step 10: least squares through QR
#
# The cell solves the line fit by `Rθ = Qᵀy` with back substitution written out.
#
# **Say it aloud:** "R theta equals Q transpose y; solve the last equation first."
#
# **Predict first:** the two components of `Qᵀy` up to sign, and `θ`.

# %%
A = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])     # <- edit me
y = np.array([1.0, 2.0, 2.0])                          # <- edit me
Q, R = np.linalg.qr(A)
c = Q.T @ y
beta = c[1] / R[1, 1]
alpha = (c[0] - R[0, 1] * beta) / R[0, 0]
print("|Q^T y| =", np.abs(c), " (5/sqrt(3), 1/sqrt(2) =", round(5 / math.sqrt(3), 4), round(1 / math.sqrt(2), 4), ")")
print("theta =", np.array([alpha, beta]))

# %% [markdown]
# **What to notice.** `|Qᵀy| ≈ (2.8868, 0.7071)` and `θ ≈ (1.1667, 0.5)` (four decimal places): the same answer to this precision as the normal equations, with no Gram matrix formed.

# %% [markdown]
# ## Step 11: three algorithms, one formula, three accuracies
#
# The cell runs classical Gram–Schmidt, modified Gram–Schmidt and NumPy's QR on three nearly parallel columns and measures the largest dot product between different computed `q` vectors.
#
# **Say it aloud:** "in exact arithmetic these agree; in floating point they do not."
#
# **Predict first:** for `eps = 1e-8`, which method keeps its columns orthogonal to rounding level? What does the stored `AᵀA` look like?

# %%
eps = 1e-8        # <- edit me: try 1e-4, 1e-6, 1e-10


def classical_gs(A):
    Q = np.zeros_like(A)
    for j in range(A.shape[1]):
        u = A[:, j].copy()
        for i in range(j):
            u = u - (Q[:, i] @ A[:, j]) * Q[:, i]
        Q[:, j] = u / np.linalg.norm(u)
    return Q


def modified_gs(A):
    Q = np.zeros_like(A)
    for j in range(A.shape[1]):
        u = A[:, j].copy()
        for i in range(j):
            u = u - (Q[:, i] @ u) * Q[:, i]
        Q[:, j] = u / np.linalg.norm(u)
    return Q


def worst_dot(Q):
    G = Q.T @ Q
    return float(np.max(np.abs(G - np.diag(np.diag(G)))))


A = np.array([[1.0, 1.0, 1.0], [eps, 0.0, 0.0], [0.0, eps, 0.0], [0.0, 0.0, eps]])
print(f"classical: {worst_dot(classical_gs(A)):.0e}   modified: {worst_dot(modified_gs(A)):.0e}   "
      f"np.linalg.qr below 1e-12: {worst_dot(np.linalg.qr(A)[0]) < 1e-12}")
print("rank of A:", np.linalg.matrix_rank(A), "  rank of the stored A^T A:", np.linalg.matrix_rank(A.T @ A))
show("027_orthogonality_loss.png")

# %% [markdown]
# **What to notice.** Classical Gram–Schmidt gives `5e-01`: two of its "orthonormal" columns are 60 degrees apart. Modified gives about `7e-09`. NumPy's Householder-based routine stays at rounding level. The stored `AᵀA` has rank 1 although `A` has rank 3: forming the product destroyed the information. The figure shows the same three methods over a range of `eps`.

# %% [markdown]
# ## Try it 1
#
# Project `y = (4, 0)` onto `span{(1, 1)}` (exercise 1 of the lesson). Give the projection, the residual and the squared error.
#
# **Say it aloud:** "coefficient a-dot-y over a-dot-a."
#
# **Predict first:** three answers.

# %%
y, a = [4, 0], [1, 1]
coefficient = F(dot(a, y), dot(a, a))
p = [coefficient * c for c in a]
e = [yi - pi for yi, pi in zip(y, p)]
print("p =", [str(c) for c in p], " e =", [str(c) for c in e], " squared error =", dot(e, e), " e.a =", dot(e, a))

# %% [markdown]
# **Worked answer.** `a·y = 4`, `a·a = 2`, coefficient 2, so `p = (2, 2)`, `e = (2, −2)`, squared error `4 + 4 = 8`, and `e·a = 0`.

# %% [markdown]
# ## Try it 2
#
# Fit a constant `θ` to the targets 1, 4, 7 with the normal equations (exercise 3). What familiar quantity is `θ`? Compute the SSE.
#
# **Say it aloud:** "one column of ones, so one normal equation: m theta equals the sum of the targets."
#
# **Predict first:** `θ` and the SSE.

# %%
targets = [1, 4, 7]
ones = [1] * len(targets)
theta = F(dot(ones, targets), dot(ones, ones))
r = [t - theta for t in targets]
print("theta =", theta, " residuals =", [str(c) for c in r], " sum =", sum(r), " SSE =", dot(r, r))

# %% [markdown]
# **Worked answer.** `AᵀA = 3`, `Aᵀy = 12`, so `θ = 4`: the mean of the targets. Residuals `−3, 0, 3` sum to zero (orthogonal to the column of ones) and the SSE is 18. The mean is the least-squares fit of a constant.

# %% [markdown]
# ## Try it 3
#
# Apply Gram–Schmidt to `(1, 0)` and `(1, 2)` (exercise 6). Give `Q` and `R`, and check `QR = A`.
#
# **Say it aloud:** "the first column is already a unit vector."
#
# **Predict first:** `Q` and `R`.

# %%
qs, R = gram_schmidt([[1, 0], [1, 2]])
print("q1 =", qs[0], " q2 =", qs[1])
print("R =", R)
Q_matrix = np.array(qs).T
print("Q @ R =")
print(Q_matrix @ np.array(R))

# %% [markdown]
# **Worked answer.** `q₁ = (1, 0)`. `r₁₂ = q₁·a₂ = 1`. `u₂ = (1, 2) − (1, 0) = (0, 2)`, norm 2, `q₂ = (0, 1)`. So `Q = I` and `R = [[1, 1], [0, 2]]`, and `QR` has columns `(1, 0)` and `(1, 2)`.

# %% [markdown]
# ## Try it 4
#
# For `A = [[1, 1], [1, 1]]` and `y = (2, 4)` (exercise 5): the fitted output, all parameter minimizers, and the one `np.linalg.lstsq` returns.
#
# **Say it aloud:** "the column space is the line through (1, 1)."
#
# **Predict first:** three answers.

# %%
A = np.array([[1.0, 1.0], [1.0, 1.0]])
y = np.array([2.0, 4.0])
theta, _, rank, _ = np.linalg.lstsq(A, y)
print("lstsq theta =", np.round(theta, 12), " rank =", rank, " fitted =", np.round(A @ theta, 12), " residual =", np.round(y - A @ theta, 12))
for t in [0.0, 1.0, 3.0]:
    candidate = np.array([3.0 - t, t])
    print("theta =", candidate, "fitted =", A @ candidate, "squared length of theta =", float(candidate @ candidate))

# %% [markdown]
# **Worked answer.** The column space is `span{(1, 1)}`, so the fitted output is the projection `(3, 3)` with residual `(−1, 1)` and SSE 2. Every `θ` with `θ₁ + θ₂ = 3` is a minimizer. `lstsq` returns `(1.5, 1.5)`, the shortest: squared length 4.5, against 9 for `(3, 0)` and 5 for `(2, 1)`.

# %% [markdown]
# ## Try it 5
#
# For a random 6-by-3 matrix `A`, build `H = A(AᵀA)⁻¹Aᵀ` and `P = QQᵀ` from `np.linalg.qr`. Check that they agree, that `H` is symmetric, that `H² = H`, and find its trace.
#
# **Say it aloud:** "the hat matrix is the projection onto the column space."
#
# **Predict first:** the trace.

# %%
rng = np.random.default_rng(0)
A = rng.normal(size=(6, 3))           # <- edit me: change the shape, keep more rows than columns
H = A @ np.linalg.solve(A.T @ A, A.T)
Q, _ = np.linalg.qr(A)
print("H == Q Q^T:", np.allclose(H, Q @ Q.T))
print("H symmetric:", np.allclose(H, H.T), "  H @ H == H:", np.allclose(H @ H, H))
print("trace of H:", round(float(np.trace(H)), 10))

# %% [markdown]
# **Worked answer.** All three checks print `True`, and the trace is 3: the number of independent columns, which is the dimension of the column space. The code uses `np.linalg.solve(A.T @ A, A.T)` and not `np.linalg.inv`; for this well-behaved random matrix forming `AᵀA` is harmless, and Step 11 showed when it is not.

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
