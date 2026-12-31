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
# # ML02 workbench: linear regression, residual geometry and QR
#
# Companion to [lesson ML02](../../prereq/research/machine_learning/lessons/ml02_linear_regression_with_qr.md). It follows the lesson's order: the design matrix, the normal equations for five points, the gradient and the bowl, the residual geometry, R², Gram–Schmidt and back-substitution, NumPy's QR and its signs, the conditioning experiment in float64 and float32, coordinate changes, and the rank-deficient design.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy, Matplotlib and SymPy. It writes only into a temporary folder that it deletes at the end.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries, loads the lesson's figure script by its file path and draws all its figures into a temporary folder.
#
# **Say it aloud:** "make draws every figure of the lesson into the folder it is given."
#
# **Predict first:** how many figures does the lesson show?

# %%
import importlib.util
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fML02.py"
spec = importlib.util.spec_from_file_location("fML02", script)
fML02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fML02)

figure_folder = Path(tempfile.mkdtemp(prefix="pqML02_"))
figure_paths = {p.name: p for p in fML02.make(figure_folder)}
# %matplotlib inline
print(len(figure_paths), "figures:", sorted(figure_paths))


def show(name):
    """Display one of the lesson's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))

# %% [markdown]
# **What to notice.** Six figures. `%matplotlib inline` comes after `make` because `make` switches Matplotlib to a file-only mode.

# %% [markdown]
# ## Step 1: the design matrix
#
# The cell builds A with a column of ones and the column x, and prints A θ for a coefficient vector.
#
# **Say it aloud:** "row i of A is one, x sub i; A theta is every row's prediction at once."
#
# **Predict first:** the shape of A and the five entries of A θ for θ = [1.4, 0.8].

# %%
x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])   # <- edit me
y = np.array([1.0, 3.0, 2.0, 5.0, 4.0])   # <- edit me
theta = np.array([1.4, 0.8])               # <- edit me: [intercept, slope]
A = np.column_stack([np.ones(len(x)), x])
print("A =\n", A)
print("shape", A.shape, "  A @ theta =", A @ theta)

# %% [markdown]
# **What to notice.** A is (5, 2) and A θ is (5,). The column of ones carries the intercept: every row gets `1 · a`.

# %% [markdown]
# ## Step 2: the normal equations, exactly
#
# The cell forms the four sums of AᵀA and Aᵀy with Fractions, solves the 2-by-2 system, and checks Aᵀr = 0.
#
# **Say it aloud:** "A transpose A theta equals A transpose y."
#
# **Predict first:** for the five points, b = ? and a = ?

# %%
xs = [Fraction(v).limit_denominator() for v in x]
ys = [Fraction(v).limit_denominator() for v in y]
m = len(xs)
S1, Sx, Sxx = m, sum(xs), sum(v * v for v in xs)
Sy, Sxy = sum(ys), sum(u * v for u, v in zip(xs, ys))
det = S1 * Sxx - Sx * Sx
b = (S1 * Sxy - Sx * Sy) / det
a = (Sy - Sx * b) / S1
r = [v - a - b * u for u, v in zip(xs, ys)]
print("A^T A =", [[str(S1), str(Sx)], [str(Sx), str(Sxx)]], " A^T y =", [str(Sy), str(Sxy)])
print("a =", a, " b =", b)
print("A^T r =", sum(r), sum(u * v for u, v in zip(xs, r)), "  SSE =", sum(v * v for v in r))

# %% [markdown]
# **What to notice.** For the default data, a = 7/5, b = 4/5, SSE = 18/5, and both entries of Aᵀr are exactly 0. Change one target in Step 1 and run both cells again: Aᵀr stays exactly 0 at the new fit.

# %% [markdown]
# ## Step 3: the fit and the bowl
#
# The cell plots the data, the fitted line, the residuals, and the SSE contours with the minimum.
#
# **Say it aloud:** "least squares makes the sum of the squared orange lengths as small as possible."
#
# **Predict first:** where is the lowest point of the bowl?

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
af, bf = float(a), float(b)
grid = np.linspace(x.min() - 0.5, x.max() + 0.5, 50)
ax1.plot(grid, af + bf * grid, color="#0072B2", label=f"fitted line {af:.3f} + {bf:.3f} x")
for xi, yi in zip(x, y):
    ax1.plot([xi, xi], [af + bf * xi, yi], color="#D55E00", linewidth=2)
ax1.scatter(x, y, color="black", zorder=3)
ax1.legend()
ax1.set_xlabel("x")
ax1.set_ylabel("y")
aa, bb = np.meshgrid(np.linspace(af - 2, af + 2, 201), np.linspace(bf - 1, bf + 1, 201))
sse = ((y[None, None, :] - aa[..., None] - bb[..., None] * x[None, None, :]) ** 2).sum(axis=-1)
ax2.contour(aa, bb, sse, levels=12, colors="grey")
ax2.plot(af, bf, "o", color="#0072B2", markersize=8)
ax2.set_xlabel("intercept a")
ax2.set_ylabel("slope b")
ax2.set_title("SSE(a, b)")
plt.show()

# %%
show("ML02_five_points.png")

# %% [markdown]
# **What to notice.** The blue dot is the solution of Step 2, at the centre of the nested ellipses. Make two x values in Step 1 nearly equal and all others equal to them: the ellipses stretch into a long valley.

# %% [markdown]
# ## Step 4: residual geometry and R²
#
# The cell fits the three-point fixture, prints the three dot products with the residual, and computes TSS, SSE and R².
#
# **Say it aloud:** "the residual is orthogonal to both columns; R squared is one minus S S E over T S S."
#
# **Predict first:** R² for the fixture.

# %%
x3, y3 = [0, 1, 2], [1, 2, 2]               # <- edit me
a3, b3 = Fraction(7, 6), Fraction(1, 2)
fit3 = [a3 + b3 * v for v in x3]
r3 = [v - f for v, f in zip(y3, fit3)]
print("ones . r =", sum(r3), "  x . r =", sum(u * v for u, v in zip(x3, r3)))
ybar = Fraction(sum(y3), len(y3))
tss = sum((v - ybar) ** 2 for v in y3)
sse3 = sum(v * v for v in r3)
print("TSS =", tss, " SSE =", sse3, " R^2 =", 1 - sse3 / tss)

# %%
show("ML02_residual_geometry.png")
show("ML02_r_squared.png")

# %% [markdown]
# **What to notice.** Both dot products are 0 and R² = 3/4. If you edit `y3`, the coefficients 7/6 and 1/2 are no longer the fit, the dot products stop being 0, and the R² printed is not that of a least-squares fit: the orthogonality test exposes it.

# %% [markdown]
# ## Step 5: Gram–Schmidt and back-substitution, exactly
#
# The cell runs Gram–Schmidt with SymPy on the fixture's columns, then solves R θ = Qᵀy from the last row up.
#
# **Say it aloud:** "subtract from a2 its shadow on q1, then rescale; solve the last equation first."
#
# **Predict first:** r11, r12 and r22.

# %%
a1, a2, yv = sp.Matrix([1, 1, 1]), sp.Matrix([0, 1, 2]), sp.Matrix([1, 2, 2])
r11 = sp.sqrt(a1.dot(a1))
q1 = a1 / r11
r12 = q1.dot(a2)
v2 = a2 - r12 * q1
r22 = sp.sqrt(v2.dot(v2))
q2 = v2 / r22
c1, c2 = q1.dot(yv), q2.dot(yv)
bs = sp.simplify(c2 / r22)
as_ = sp.simplify((c1 - r12 * bs) / r11)
print("r11 =", r11, " r12 =", r12, " r22 =", r22, " v2 =", list(v2))
print("Q^T y =", sp.nsimplify(c1), sp.nsimplify(c2), "  b =", bs, " a =", as_)

# %%
show("ML02_gram_schmidt.png")

# %% [markdown]
# **What to notice.** r11 = r12 = √3, r22 = √2, v2 = (−1, 0, 1); b = 1/2 and a = 7/6, the same as the normal equations.

# %% [markdown]
# ## Step 6: NumPy's QR and its signs
#
# The cell calls `np.linalg.qr`, prints R, and repairs the signs so that R has a positive diagonal.
#
# **Say it aloud:** "flip a column of Q and the matching row of R together."
#
# **Predict first:** will NumPy's R equal the hand R?

# %%
A3 = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
Q, R = np.linalg.qr(A3)
print("R from NumPy =\n", np.round(R, 6))
signs = np.sign(np.diag(R))
print("after the sign repair =\n", np.round(signs[:, None] * R, 6) + 0.0)
print("both factorizations reproduce A:", np.allclose(Q @ R, A3), np.allclose((Q * signs) @ (signs[:, None] * R), A3))

# %% [markdown]
# **What to notice.** NumPy's R is minus the hand R. The repaired R matches √3, √3, √2.

# %% [markdown]
# ## Step 7: the conditioning experiment
#
# The cell shifts the inputs by c, so that the column x becomes nearly parallel to the column of ones, and measures error from the intended coefficients [1,2] using the input/result storage dtype you choose. Generating targets and casting A and y can change their exact relation, so this includes input representation error as well as solver error.
#
# NumPy 2.5.4 computes QR and solves internally in float64 for these float32 inputs, then casts results back. The products `Ad.T @ Ad`, `Ad.T @ yd` and `Qd.T @ yd` use float32 arrays in that branch. A float32 curve therefore measures mixed precision. See primary source 12 in the lesson for the implementation evidence.
#
# **Say it aloud:** "forming A transpose A squares the condition number; storage dtype alone does not tell me computation precision."
#
# **Predict first:** with float32 arrays, at about which condition number do these normal equations lose every digit?

# %%
dtype = np.float32                              # <- edit me: np.float32 or np.float64
shifts = np.geomspace(1.0, 1e5, 21)             # <- edit me
theta_true = np.array([1.0, 2.0])
t = np.linspace(0.0, 1.0, 20)
kappas, err_ne, err_qr = [], [], []
for c in shifts:
    Ac = np.column_stack([np.ones(20), c + t])
    yc = Ac @ theta_true
    Ad, yd = Ac.astype(dtype), yc.astype(dtype)
    Qd, Rd = np.linalg.qr(Ad)
    for store, est in ((err_ne, np.linalg.solve(Ad.T @ Ad, Ad.T @ yd)), (err_qr, np.linalg.solve(Rd, Qd.T @ yd))):
        store.append(max(np.linalg.norm(est.astype(np.float64) - theta_true) / np.linalg.norm(theta_true), 1e-18))
    kappas.append(np.linalg.cond(Ac))
eps = float(np.finfo(dtype).eps)
fig, ax = plt.subplots(figsize=(7, 4.3))
ax.loglog(kappas, err_ne, "o-", color="#D55E00", label="normal equations")
ax.loglog(kappas, err_qr, "s-", color="#0072B2", label="QR")
ax.loglog(kappas, eps * np.array(kappas) ** 2, ":", color="#D55E00", label="eps * cond^2")
ax.loglog(kappas, eps * np.array(kappas), ":", color="#0072B2", label="eps * cond")
ax.axhline(1, color="grey")
ax.set_ylim(1e-18, 1e6)
ax.set_xlabel("cond(A)")
ax.set_ylabel("relative error")
ax.set_title(f"{np.dtype(dtype).name} input/result storage: eps = {eps:.2e}\nNumPy QR and solves compute in float64")
ax.legend()
plt.show()

# %%
show("ML02_conditioning.png")

# %% [markdown]
# **What to notice.** Compare the measured curves with the dotted guides: only the guides have fixed slopes 2 and 1. Their gaps from the measurements vary with the design and precision; changing to float64 need not shift every error by the same factor. These nearly consistent examples favor QR, but a nonzero residual can give least-squares coefficient sensitivity of order κ² even with QR. See ML02-22 for the explicit perturbation and ML02-23 for an exact check of the stored inputs.

# %% [markdown]
# ## Step 8: coordinate changes and the rank-deficient design
#
# The cell rewrites the fixture's line for u = k·x and s = x + h, checks the predictions, and then shows three solutions with equal SSE for x = [1, 1, 1].
#
# **Say it aloud:** "the coefficients changed; the fitted function did not."
#
# **Predict first:** the coefficients for u = 1000 x.

# %%
k, h = 1000, 10                                   # <- edit me
a0, b0 = Fraction(7, 6), Fraction(1, 2)
print("u = k x:   ", [str(a0), str(b0 / k)], [str(a0 + (b0 / k) * (k * v)) for v in (0, 1, 2)])
print("s = x + h: ", [str(a0 - h * b0), str(b0)], [str(a0 - h * b0 + b0 * (v + h)) for v in (0, 1, 2)])
Adep = np.ones((3, 2))
for th in ([5 / 3, 0.0], [2 / 3, 1.0], [0.0, 5 / 3]):
    print("x = [1, 1, 1], theta", np.round(th, 4), " SSE", round(float(np.sum((np.array([1.0, 2, 2]) - Adep @ np.array(th)) ** 2)), 4))

# %%
show("ML02_rank_deficient.png")

# %% [markdown]
# **What to notice.** The predictions are 7/6, 5/3, 13/6 in every coordinate system. For x = [1, 1, 1] three different θ give SSE 2/3: the fit is unique, the parameters are not.

# %% [markdown]
# ## Try it 1
#
# Fit x = [0, 1, 2, 3], y = [0, 1, 1, 2] (Problem 1 of the lesson) and give R².
#
# **Say it aloud:** "solve the normal equations, then one minus S S E over T S S."
#
# **Predict first:** is R² above or below 0.9?

# %%
xt, yt = np.array([0.0, 1, 2, 3]), np.array([0.0, 1, 1, 2])
At = np.column_stack([np.ones(4), xt])
th = np.linalg.solve(At.T @ At, At.T @ yt)
rt = yt - At @ th
print("theta =", th, " SSE =", round(rt @ rt, 12), " R^2 =", round(1 - (rt @ rt) / np.sum((yt - yt.mean()) ** 2), 12))

# %% [markdown]
# **Worked answer.** θ = [1/10, 3/5], SSE = 1/5, TSS = 2, R² = 9/10 exactly.

# %% [markdown]
# ## Try it 2
#
# Run classical Gram–Schmidt on the columns (1, 1, 1, 1) and (0, 1, 2, 3) and give R (Problem 2).
#
# **Say it aloud:** "r11 is the norm of a1; r12 is q1 dot a2; r22 is the norm of what is left."
#
# **Predict first:** r22.

# %%
b1, b2 = sp.Matrix([1, 1, 1, 1]), sp.Matrix([0, 1, 2, 3])
s11 = sp.sqrt(b1.dot(b1))
s12 = (b1 / s11).dot(b2)
s22 = sp.sqrt((b2 - s12 * b1 / s11).dot(b2 - s12 * b1 / s11))
print("R =", [[s11, s12], [0, s22]])

# %% [markdown]
# **Worked answer.** R = [[2, 3], [0, √5]]: ‖a1‖ = 2, q1 · a2 = 6/2 = 3, and a2 − 3 q1 = (−3/2, −1/2, 1/2, 3/2) has length √5.

# %% [markdown]
# ## Try it 3
#
# Leave out the column of ones for the fixture and compute training R² (Problem 7).
#
# **Say it aloud:** "slope is x dot y over x dot x."
#
# **Predict first:** the sign of R².

# %%
xf, yf = [0, 1, 2], [1, 2, 2]
slope = Fraction(sum(u * v for u, v in zip(xf, yf)), sum(u * u for u in xf))
sse_f = sum((v - slope * u) ** 2 for u, v in zip(xf, yf))
print("slope", slope, " SSE", sse_f, " R^2", 1 - sse_f / Fraction(2, 3))

# %% [markdown]
# **Worked answer.** Slope 6/5, SSE 9/5, R² = 1 − (9/5)/(2/3) = −17/10. Without a column of ones the fit can be worse than the mean even on its own rows.

# %% [markdown]
# ## Try it 4
#
# Show that the accepted solver's diagonal rule rejects the fixture when x is measured in a unit 10^20 times larger.
#
# **Say it aloud:** "reject when a diagonal entry of R over the largest entry of R is at most max of m and n times eps."
#
# **Predict first:** reject or accept at scale 1e-10?

# %%
for unit in (1.0, 1e-10, 1e-20):                  # <- edit me
    Au = np.column_stack([np.ones(3), unit * np.array([0.0, 1.0, 2.0])])
    Ru = np.linalg.qr(Au)[1]
    ratios = np.abs(np.diag(Ru)) / np.abs(Ru).max()
    print(f"unit {unit:.0e}: ratios {ratios[0]:.2e}, {ratios[1]:.2e}  reject: {bool(np.any(ratios <= 3 * np.finfo(np.float64).eps))}")

# %% [markdown]
# **Worked answer.** At 1e-10 the ratio is about 8e-11, above 6.7e-16: accepted. At 1e-20 it is about 8e-21: rejected, although the model is the same line in other units. The rule is scale-sensitive.

# %% [markdown]
# ## Try it 5
#
# Swap the intercept and slope of the fixture's fit when predicting (Exercise 10). At which inputs do the wrong predictions agree with the right ones?
#
# **Say it aloud:** "a plus b x equals b plus a x only where x is one."
#
# **Predict first:** how many of the three rows agree?

# %%
right = [Fraction(7, 6) + Fraction(1, 2) * v for v in (0, 1, 2)]
wrong = [Fraction(1, 2) + Fraction(7, 6) * v for v in (0, 1, 2)]
print([str(v) for v in right], [str(v) for v in wrong])

# %% [markdown]
# **Worked answer.** Only x = 1 agrees: `a + b·x − (b + a·x) = (a − b)(1 − x)`, which is zero only at x = 1 when a ≠ b. One test input can hide the mistake; two cannot.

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
