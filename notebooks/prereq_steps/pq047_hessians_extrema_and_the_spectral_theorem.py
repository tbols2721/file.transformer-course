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
# # Prereq 047 workbench: Hessians, extrema and the spectral theorem
#
# Companion to [lesson 047](../../prereq/lessons/05_calculus/047_hessians_extrema_and_the_spectral_theorem.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the function and point for a Hessian, the rectangle of the four-value quotient, the symmetric matrix drawn on the unit circle, the unit vector tested as an eigenvector, the direction of the Taylor increment, and the matrices of the shape pictures. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `sympy` differentiates by symbol. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f047.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "import numpy as np" makes the array library available under the short name np.
#
# **Predict first:** the lesson shows six figures. Which six ideas do they draw?

# %%
import importlib.util
import math
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f047.py"
spec = importlib.util.spec_from_file_location("f047", script)
f047 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f047)

TMP = Path(tempfile.mkdtemp(prefix="pq047_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


figure_names = ["rectangle_quotient", "sphere_max", "eigen_axes", "taylor_error", "three_shapes", "inconclusive"]
print([name for name in figure_names if hasattr(f047, "_" + name)])

# %% [markdown]
# **What to notice.** Six figure functions were found. `show(f047._sphere_max, S=...)` draws one of them with the matrix you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: a Hessian, entry by entry
#
# The cell differentiates a function of x and y twice with SymPy, in the order the definition states: entry (i, j) differentiates gradient component i with respect to variable j. Then it evaluates the table at a point.
#
# **Say it aloud:** "H sub f, entry i j, is the partial derivative with respect to x sub j of the partial derivative of f with respect to x sub i."
#
# **Predict first:** for `x**2 * y**3` at (1, 2), compute the four entries by hand before running. Are the two off-diagonal entries equal?

# %%
x, y = sympy.symbols("x y")
expression = x**2 * y**3      # <- edit me: any formula in x and y, for example 3*x**2 + 2*x*y + 3*y**2
point = {x: 1, y: 2}          # <- edit me

variables = [x, y]
gradient = [sympy.diff(expression, v) for v in variables]
hessian = sympy.Matrix(2, 2, lambda i, j: sympy.diff(gradient[i], variables[j]))
print("gradient:", gradient)
print("Hessian as formulas:", hessian.tolist())
print("gradient at the point:", [g.subs(point) for g in gradient])
print("Hessian at the point: ", hessian.subs(point).tolist())
print("symmetric:", hessian == hessian.T)

# %% [markdown]
# **What to notice.** The table at (1, 2) is `[[16, 24], [24, 12]]`, as in the lesson. The off-diagonal formulas are the same expression, `6*x*y**2`: the mixed partials agree because the function is C². Replace the expression with the lesson's quadratic and the table becomes `[[6, 2], [2, 6]]` at every point.

# %% [markdown]
# ## Step 2: the four-value quotient
#
# The cell computes `Q(h, k)` exactly for `x²y³` at (1, 2) on your rectangle, then on rectangles that shrink by halves, and draws the lesson's picture.
#
# **Say it aloud:** "Q of h and k is f at the far corner, minus f at the two side corners, plus f at the base corner, all divided by h times k."
#
# **Predict first:** the lesson's formula is `Q = (2a + h)(3b² + 3bk + k²)`. With a = 1, b = 2, what is the limit as h and k shrink? Will a negative k change the limit?

# %%
h0 = Fraction(1, 2)     # <- edit me: any nonzero fraction
k0 = Fraction(1)        # <- edit me: any nonzero fraction, negative is allowed


def g(u, v):
    return u**2 * v**3


def four_value_quotient(f, a, b, h, k):
    return (f(a + h, b + k) - f(a + h, b) - f(a, b + k) + f(a, b)) / (h * k)


a, b = Fraction(1), Fraction(2)
for halvings in range(7):
    h, k = h0 / 2**halvings, k0 / 2**halvings
    Q = four_value_quotient(g, a, b, h, k)
    print(f"h = {str(h):>6}, k = {str(k):>6}:  Q = {float(Q):10.6f}   formula agrees: {Q == (2 * a + h) * (3 * b * b + 3 * b * k + k * k)}")
show(f047._rectangle_quotient)

# %% [markdown]
# **What to notice.** The first line is 47.5 for the default rectangle, and the values move toward 24, the mixed partial `6xy²` at (1, 2). The exact comparison with the formula prints `True` on every line. The picture is the lesson's and uses the default rectangle.

# %% [markdown]
# ## Step 3: a function whose mixed partials differ
#
# The cell evaluates the four-value quotient of Peano's function at the origin on rectangles of three shapes.
#
# **Say it aloud:** "the quotient has no single limit, so the proof's last step has nothing to converge to."
#
# **Predict first:** at the origin `Q(h, k) = (h² − k²)/(h² + k²)`. What is it for k = h? For k = 3h?

# %%
shape = Fraction(3)     # <- edit me: the ratio k/h of the rectangle


def p(u, v):
    if u == 0 and v == 0:
        return Fraction(0)
    return u * v * (u * u - v * v) / (u * u + v * v)


zero = Fraction(0)
for power in (1, 3, 5):
    h = Fraction(1, 10**power)
    print(f"h = 1/{10**power}:  k = h gives {four_value_quotient(p, zero, zero, h, h)},"
          f"  k = {shape}h gives {four_value_quotient(p, zero, zero, h, shape * h)}")

# %% [markdown]
# **What to notice.** The square rectangle gives 0 at every size and the rectangle with k = 3h gives −4/5 at every size. Two routes into the origin give two different values, so Q has no limit there. The mixed partials of this function are not continuous at the origin, which is the hypothesis the theorem needs.

# %% [markdown]
# ## Step 4: extracting a convergent subsequence, one coordinate at a time
#
# The cell applies the two passes of the lesson to the sequence `((−1)^k, (−1)^⌊k/2⌋)`.
#
# **Say it aloud:** "the second pass chooses among the survivors of the first pass."
#
# **Predict first:** which indices below 24 survive both passes when the target is (1, 1)? When the target is (−1, 1)?

# %%
target = (1, 1)     # <- edit me: (1, 1), (-1, 1), (1, -1) or (-1, -1)


def term(k):
    return ((-1) ** k, (-1) ** (k // 2))


indices = list(range(24))
pass_1 = [k for k in indices if term(k)[0] == target[0]]
pass_2 = [k for k in pass_1 if term(k)[1] == target[1]]
print("pass 1 keeps", pass_1)
print("pass 2 keeps", pass_2)
print("terms kept:  ", [term(k) for k in pass_2])

# %% [markdown]
# **What to notice.** For the target (1, 1) the survivors are 0, 4, 8, …: every fourth term. Each of the four targets gives a different convergent subsequence. The theorem promises existence of one, not uniqueness.

# %% [markdown]
# ## Step 5: the quadratic form on the unit circle
#
# The cell draws `q(x) = xᵀSx` around the unit circle for your symmetric matrix and reports the largest and smallest sampled values.
#
# **Say it aloud:** "q of x equals x transpose S x; on the unit circle its largest value is attained at a specific direction."
#
# **Predict first:** for `[[6, 2], [2, 6]]` the lesson found `q = 6 + 2 sin(2θ)`. At which angle is q largest, and what is the entry bound Σ|S_ij|?

# %%
S = [[6, 2], [2, 6]]     # <- edit me: keep it symmetric, for example [[2, 4], [4, 2]]

S_array = np.array(S, dtype=float)
angles = np.radians(np.arange(0, 180, 0.5))
circle = np.stack([np.cos(angles), np.sin(angles)])
q_values = np.einsum("ik,ij,jk->k", circle, S_array, circle)
print("entry bound:", np.abs(S_array).sum())
print("largest sampled q: ", round(float(q_values.max()), 6), "at", float(np.degrees(angles[q_values.argmax()])), "degrees")
print("smallest sampled q:", round(float(q_values.min()), 6), "at", float(np.degrees(angles[q_values.argmin()])), "degrees")
show(f047._sphere_max, S=S)

# %% [markdown]
# **What to notice.** For the default matrix the largest value is 8 at 45 degrees and the smallest is 4 at 135 degrees; the entry bound 16 is true and loose. `np.einsum("ik,ij,jk->k", ...)` computes xᵀSx for every sampled x at once: it multiplies entry i of x, entry (i, j) of S and entry j of x and sums over i and j, separately for each sample k.

# %% [markdown]
# ## Step 6: is this unit vector an eigenvector? The residual test
#
# The cell takes the unit vector at your angle, computes `λ = vᵀSv` and the residual `Sv − λv`, and the slope of q along the sphere in the direction of the residual.
#
# **Say it aloud:** "the residual is what is left of S v after removing its part along v; it is zero exactly when v is an eigenvector."
#
# **Predict first:** for the default S, at which angles between 0 and 180 degrees is the residual zero?

# %%
angle_degrees = 0.0     # <- edit me: try 0, 30, 45, 135

theta = math.radians(angle_degrees)
v = np.array([math.cos(theta), math.sin(theta)])
lam = v @ S_array @ v
residual = S_array @ v - lam * v
print("v =", np.round(v, 6) + 0.0)
print("lambda = v^T S v =", round(float(lam), 6))
print("residual S v - lambda v =", np.round(residual, 6) + 0.0)
print("v . residual =", round(float(v @ residual), 12) + 0.0)
print("slope of q along the residual direction, 2 w^T S v =", round(float(2 * residual @ S_array @ v), 6) + 0.0)

# %% [markdown]
# **What to notice.** At 0 degrees λ = 6, the residual is (0, 2) and the slope is 8, twice the residual's squared length: q can still be increased, so (1, 0) is not a maximizer. At 45 and 135 degrees the residual and the slope are zero: those are the eigen-directions. The residual is always perpendicular to v.

# %% [markdown]
# ## Step 7: S = QΛQᵀ, and the eigenvectors as axes of the level curves
#
# The cell asks NumPy for the eigenvalues and eigenvectors of your matrix, checks the two identities, and draws the level curves with the eigen-directions.
#
# **Say it aloud:** "S equals Q, capital lambda, Q transpose: change to eigenvector coordinates, scale each by its eigenvalue, change back."
#
# **Predict first:** in which order does `np.linalg.eigh` return the eigenvalues 8 and 4?

# %%
eigenvalues, Q = np.linalg.eigh(S_array)
print("eigenvalues:", eigenvalues)
for i in range(2):
    column = Q[:, i] if Q[0, i] >= 0 else -Q[:, i]
    print(f"eigenvector {i}: {np.round(column, 6) + 0.0}   residual norm: {np.linalg.norm(S_array @ column - eigenvalues[i] * column):.1e}")
print("Q^T Q is the identity:", np.allclose(Q.T @ Q, np.eye(2)))
print("Q Lambda Q^T equals S:", np.allclose(Q @ np.diag(eigenvalues) @ Q.T, S_array))
show(f047._eigen_axes, S=S)

# %% [markdown]
# **What to notice.** Ascending order: 4 first, then 8. The columns of Q are unit vectors, perpendicular to each other, and each satisfies Sv = λv up to rounding. In the picture the ellipses are narrow along the eigenvector with the larger eigenvalue.

# %% [markdown]
# ## Step 8: first- and second-order Taylor models
#
# The cell builds both models of `x²y³` at (1, 2) for an increment in your direction and halves the increment five times.
#
# **Say it aloud:** "f at a plus h is about f at a, plus the gradient dotted with h, plus one half of h transpose H h."
#
# **Predict first:** when the increment is halved, by what factor does each model's error fall?

# %%
direction = (1.0, 1.0)     # <- edit me: any nonzero direction, for example (1.0, -2.0)

a_point = (Fraction(1), Fraction(2))
grad = (Fraction(16), Fraction(12))
H = ((Fraction(16), Fraction(24)), (Fraction(24), Fraction(12)))
d = (Fraction(direction[0]), Fraction(direction[1]))
previous = None
for halvings in range(6):
    step = (d[0] / 10 / 2**halvings, d[1] / 10 / 2**halvings)
    linear = grad[0] * step[0] + grad[1] * step[1]
    quadratic = sum(H[i][j] * step[i] * step[j] for i in range(2) for j in range(2)) / 2
    exact = g(a_point[0] + step[0], a_point[1] + step[1])
    errors = (exact - (8 + linear), exact - (8 + linear + quadratic))
    text = f"h = ({float(step[0]):+.5f}, {float(step[1]):+.5f})  errors {float(errors[0]):+.3e}, {float(errors[1]):+.3e}"
    if previous is not None and errors[0] != 0 and errors[1] != 0:
        text += f"   ratios {float(previous[0] / errors[0]):.2f}, {float(previous[1] / errors[1]):.2f}"
    print(text)
    previous = errors
show(f047._taylor_error, direction=direction)

# %% [markdown]
# **What to notice.** The first-order error falls by about 4 per halving and the second-order error by about 8. On the log-log plot these are slopes 2 and 3. The theorem promises only that the second-order error is small compared with ‖h‖²; the slope 3 appears because this function has continuous third derivatives.

# %% [markdown]
# ## Step 9: bowl, saddle, trough, and the Hessian test
#
# The cell classifies three matrices by the signs of their eigenvalues and draws the level curves of `(1/2)hᵀSh` for each, with the eigen-directions.
#
# **Say it aloud:** "all eigenvalues positive: strict local minimum. Mixed signs: saddle, even with a zero eigenvalue. A semidefinite Hessian with a zero eigenvalue: the test does not decide."
#
# **Predict first:** `[[2, 4], [4, 2]]` has positive diagonal entries. What does its determinant say?

# %%
shapes = [(((6, 2), (2, 6)), "bowl"),        # <- edit me: change any matrix (keep it symmetric)
          (((2, 4), (4, 2)), "saddle"),
          (((2, 2), (2, 2)), "trough")]


def classify(matrix, tolerance=1e-9):
    values = np.linalg.eigvalsh(np.array(matrix, dtype=float))
    positive = int(np.sum(values > tolerance))
    negative = int(np.sum(values < -tolerance))
    zero = len(values) - positive - negative
    if positive and negative:
        return values, "saddle point"
    if zero == 0:
        return values, "strict local minimum" if positive else "strict local maximum"
    if positive:
        return values, "not decided: minimum or saddle"
    if negative:
        return values, "not decided: maximum or saddle"
    return values, "not decided: anything"


for matrix, name in shapes:
    values, verdict = classify(matrix)
    determinant = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    print(f"{name:7s} {matrix}  determinant {determinant:4d}  eigenvalues {np.round(values, 4) + 0.0}  ->  {verdict}")
show(f047._three_shapes, matrices=[(matrix, f"{name}: {classify(matrix)[1]}") for matrix, name in shapes])

# %% [markdown]
# **What to notice.** Determinant −12 for the saddle: eigenvalues of opposite sign, although both diagonal entries are positive. Closed curves, crossing curves, parallel lines: the three second-order pictures. Change the trough to `((2, 2), (2, 2.5))` and it becomes a long narrow bowl: both eigenvalues are then positive, so the test proves a strict minimum. For the original semidefinite trough it gives no verdict.

# %% [markdown]
# ## Step 10: the same Hessian, two verdicts
#
# The cell draws `x⁴ + y²` and `−x⁴ + y²`, which share the Hessian diag(0, 2) at the origin, and samples each on a small ring.
#
# **Say it aloud:** "a zero eigenvalue is unresolved information, not a verdict."
#
# **Predict first:** on a ring of radius r, where is `−x⁴ + y²` negative?

# %%
radius = Fraction(1, 10)     # <- edit me

ring = [(radius, 0), (0, radius), (-radius, 0), (0, -radius),
        (radius * Fraction(3, 5), radius * Fraction(4, 5)), (radius * Fraction(-4, 5), radius * Fraction(3, 5))]
for name, f in (("x^4 + y^2 ", lambda u, v: u**4 + v**2), ("-x^4 + y^2", lambda u, v: -u**4 + v**2)):
    samples = [f(u, v) for u, v in ring]
    print(f"{name}: smallest on ring {min(samples)}, largest on ring {max(samples)}")
show(f047._inconclusive)

# %% [markdown]
# **What to notice.** The first function is positive at every sampled neighbour; the second is negative on the x-axis. In the right panel the hatched regions are where the second function is below its value at the origin.

# %% [markdown]
# ## Step 11: a plot you can change: any symmetric 2 × 2 matrix
#
# The cell draws level curves of `(1/2)hᵀSh` for the matrix you type, marks the eigen-directions, and writes the eigenvalues in the title. This plot is drawn here, not by the lesson's figure script, so every line of it is yours to change.
#
# **Say it aloud:** "the eigenvectors are the axes of the level curves; the eigenvalue signs say whether the curves close, cross or run parallel."
#
# **Predict first:** for `[[1, 3], [3, 1]]`, will the curves be ellipses or hyperbolas? Along which direction does the function fall?

# %%
my_S = np.array([[1.0, 3.0], [3.0, 1.0]])     # <- edit me: keep it symmetric

grid = np.linspace(-1.5, 1.5, 201)
X, Y = np.meshgrid(grid, grid)
F = 0.5 * (my_S[0, 0] * X**2 + 2 * my_S[0, 1] * X * Y + my_S[1, 1] * Y**2)
my_values, my_vectors = np.linalg.eigh(my_S)
fig, ax = plt.subplots(figsize=(6.2, 6.2))
contours = ax.contour(X, Y, F, levels=12, colors="black", linewidths=1)
ax.clabel(contours, fmt="%.2g", fontsize=8)
for i, (style, colour) in enumerate([("--", "#0072B2"), ("-", "#D55E00")]):
    vx, vy = my_vectors[:, i]
    ax.plot([0, vx], [0, vy], style, color=colour, linewidth=3, label=f"eigenvalue {my_values[i]:.3g}")
ax.plot([0], [0], "o", color="black")
ax.set_aspect("equal")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title(f"Level curves of ½ hᵀSh; eigenvalues {np.round(my_values, 3) + 0.0}")
ax.legend(loc="upper right")
plt.show()

# %% [markdown]
# **What to notice.** Eigenvalues −2 and 4: hyperbolas, a saddle. The dashed segment (eigenvalue −2) points along (1, −1), the direction in which the function falls. The solid segment (eigenvalue 4) points along (1, 1).

# %% [markdown]
# ## Try it 1
#
# Find the Hessian of `f(x, y) = x³y + 2xy² + 5y` at (1, 2) and decide whether (1, 2) is a critical point. (This is the lesson's exercise 1.)

# %%
f1 = x**3 * y + 2 * x * y**2 + 5 * y
grad1 = [sympy.diff(f1, v) for v in (x, y)]
hess1 = sympy.Matrix(2, 2, lambda i, j: sympy.diff(grad1[i], (x, y)[j]))
print("Hessian formulas:", hess1.tolist())
print("Hessian at (1, 2):", hess1.subs({x: 1, y: 2}).tolist())
print("gradient at (1, 2):", [gr.subs({x: 1, y: 2}) for gr in grad1])
assert hess1.subs({x: 1, y: 2}) == sympy.Matrix([[12, 11], [11, 4]])

# %% [markdown]
# **Worked answer.** `f_x = 3x²y + 2y²`, `f_y = x³ + 4xy + 5`. Then `f_xx = 6xy`, `f_xy = f_yx = 3x² + 4y`, `f_yy = 4x`. At (1, 2): `[[12, 11], [11, 4]]`. The gradient there is (14, 14), not zero, so the point is not critical and the Hessian test does not apply to it.

# %% [markdown]
# ## Try it 2
#
# Find the eigenvalues and orthonormal eigenvectors of `[[2, 1], [1, 2]]` by hand, then check with NumPy. Give the largest and smallest values of xᵀSx on the unit circle.

# %%
S2 = np.array([[2.0, 1.0], [1.0, 2.0]])
values2, vectors2 = np.linalg.eigh(S2)
print("eigenvalues:", values2)
print("eigenvectors in columns (signs may differ from yours):")
print(np.round(vectors2, 6))
assert np.allclose(values2, [1.0, 3.0])

# %% [markdown]
# **Worked answer.** `(2 − λ)² − 1 = 0` gives `2 − λ = ±1`, so λ = 1 or λ = 3. For λ = 3: v₂ = v₁, the unit vector (1, 1)/√2. For λ = 1: v₂ = −v₁, the unit vector (1, −1)/√2. On the unit circle the form is `3z₁² + z₂²` with `z₁² + z₂² = 1`: largest value 3, smallest value 1.

# %% [markdown]
# ## Try it 3
#
# Classify the origin for `x² + 4y²`, `−x² − 4y²`, `x² − y²` and `x² + 6xy + y²`.

# %%
for name, matrix in (("x^2 + 4y^2", ((2, 0), (0, 8))), ("-x^2 - 4y^2", ((-2, 0), (0, -8))),
                     ("x^2 - y^2", ((2, 0), (0, -2))), ("x^2 + 6xy + y^2", ((2, 6), (6, 2)))):
    values, verdict = classify(matrix)
    print(f"{name:16s} Hessian {matrix}  eigenvalues {np.round(values, 4) + 0.0}  ->  {verdict}")
assert classify(((2, 6), (6, 2)))[1] == "saddle point"

# %% [markdown]
# **Worked answer.** Hessians diag(2, 8), diag(−2, −8), diag(2, −2) and `[[2, 6], [6, 2]]`. The first is a strict local minimum, the second a strict local maximum, the third a saddle. The fourth has determinant 4 − 36 = −32 < 0, so it is a saddle even though both diagonal entries are positive; its eigenvalues are 8 and −4.

# %% [markdown]
# ## Try it 4
#
# For `f(x, y) = e^x + y²` write the second-order Taylor model at the origin and measure its error at h = (0.1, 0.1) and h = (0.05, 0.05). Can the Hessian test classify the origin?

# %%
def model(h1, h2):
    return 1 + h1 + 0.5 * h1**2 + h2**2


for size in (0.1, 0.05):
    exact_value = math.exp(size) + size**2
    print(f"h = ({size}, {size}):  exact {exact_value:.8f}  model {model(size, size):.8f}  error {exact_value - model(size, size):.3e}")
assert abs(math.exp(0.1) + 0.01 - model(0.1, 0.1)) < 2e-4

# %% [markdown]
# **Worked answer.** Value 1, gradient (1, 0), Hessian diag(1, 2). Model: `1 + h₁ + (1/2)h₁² + h₂²`. The error falls by about 8 when h is halved (it is close to h₁³/6). The gradient at the origin is (1, 0), not zero, so the origin is not a critical point and the test does not apply, even though the Hessian is positive definite.

# %% [markdown]
# ## Try it 5
#
# A squared-error loss has Hessian `XᵀX`. For `X = [[1, 1], [1, 2], [1, 3]]` compute the Hessian, its eigenvalues, and decide whether the loss has a strict minimum. Then make the second column equal to twice the first and repeat.

# %%
for label, X_data in (("independent columns", np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])),
                      ("second column = 2 x first", np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]]))):
    hessian_data = X_data.T @ X_data
    values, verdict = classify(hessian_data)
    print(f"{label}: H = {hessian_data.tolist()}  eigenvalues {np.round(values, 4) + 0.0}  ->  {verdict}")
assert classify(np.array([[3.0, 6.0], [6.0, 14.0]]))[1] == "strict local minimum"

# %% [markdown]
# **Worked answer.** First case: `H = [[3, 6], [6, 14]]`, determinant 42 − 36 = 6 > 0 and trace 17 > 0, so both eigenvalues are positive. Existence comes from `∇L(w) = Xᵀ(Xw − y) = 0`: since XᵀX is invertible, `w* = (XᵀX)⁻¹Xᵀy` exists for every target vector. For any nonzero d, expansion gives `L(w* + d) − L(w*) = (1/2)dᵀ(XᵀX)d > 0`, so w* is the unique global minimum. Second case: `H = [[3, 6], [6, 12]]`, determinant 0: one zero eigenvalue, direction (2, −1). The loss is constant along that direction. To find its smallest level, put `c = w₁ + 2w₂`. All three predictions equal c, so `L(c) = (1/2)Σ_i(c − y_i)²`, `L′(c) = 3c − (y₁ + y₂ + y₃)`, and `c* = (y₁ + y₂ + y₃)/3`. Completing the square gives `L(c) − L(c*) = (3/2)(c − c*)² ≥ 0`. Hence the minimizers form exactly the line `w₁ + 2w₂ = c*`; the Hessian test alone reports "not decided".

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/05_calculus/047_hessians_extrema_and_the_spectral_theorem.md) and work its "More practice, fully worked" section on paper.
