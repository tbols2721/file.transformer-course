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
# # Notebook pq067: Householder reflections, QR and least squares, step by step
#
# Companion to [lesson 067](../../prereq/lessons/08_deeper_linear_algebra/067_numerical_orthogonality_householder_qr_and_least_squares.md) of the prerequisite course. The notebook follows the lesson's order. It is a workbench: change the numbers, run the cell again, and see what moves.
#
# **What you can change**
# - the mirror's normal `v` and the vector `z` it reflects (plotted)
# - the vector `x` that a reflector sends to the first axis (plotted in two dimensions)
# - the small coordinate `t` of the cancellation experiment
# - the matrix `A` and the right-hand side `b` of the QR least-squares solve
# - the inputs and targets of the line fit (plotted)
# - the smallest ε of the orthogonality comparison (plotted)
# - the size, the seed and the largest condition number of the least-squares error experiment (plotted)
# - the ε of the flat-valley picture
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. Pictures are written only to a temporary folder that is deleted at the end.
#
# **How to use each step.** Before each code cell: what the cell does, a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: imports, and the lesson's figure script
#
# This cell loads the standard library pieces, NumPy and Matplotlib. It also loads the lesson's figure script `code/prereq_steps/figures/f067.py` by its path, so that the lesson's pictures are drawn again here by the same code, from your numbers.
#
# **Say it aloud:** "import numpy as n p" means "load the NumPy library and call it np".
#
# **Predict first:** this cell prints one line. Which library names do you expect in it?

# %%
import importlib.util
import math
import tempfile
from decimal import Decimal, getcontext
from fractions import Fraction as F
from pathlib import Path

import matplotlib.patches  # the lesson's grid figure needs this module loaded
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

spec = importlib.util.spec_from_file_location("f067", Path("../../code/prereq_steps/figures/f067.py"))
f067 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f067)

TMP = tempfile.TemporaryDirectory(prefix="pq067_")     # pictures go here, nowhere else
OUT = Path(TMP.name)


def show(draw, **settings):
    """Draw one of the lesson's figures into the temporary folder and display it."""
    display(Image(filename=str(draw(plt, OUT, **settings))))


np.set_printoptions(precision=6, suppress=True)
print("loaded: fractions, decimal, numpy, matplotlib, and the figure script f067")

# %% [markdown]
# **What to notice.** Nothing mathematical has happened yet. `show(...)` is a helper: it asks the figure script to draw one picture, with any settings you pass, and then displays the picture.

# %% [markdown]
# ## Step 1: reflect one vector in a mirror
#
# The cell reflects `z` in the mirror whose normal direction is `v`, with the formula `Hz = z − (2(v·z)/(v·v)) v`, in exact fractions. It also splits `z` into the part along `v` and the part in the mirror.
#
# **Say it aloud:** "H z equals z minus two times v-dot-z over v-dot-v, times v": measure how far z reaches along v, then subtract that reach twice.
#
# **Predict first:** for v = (1, 2) and z = (3, 1), compute v·z, v·v and the coefficient by hand. What is Hz? What is its squared length?

# %%
v = [F(1), F(2)]          # <- edit me: the mirror's normal direction (not zero)
z = [F(3), F(1)]          # <- edit me: the vector to reflect

v_dot_z = sum(a * b for a, b in zip(v, z))
v_dot_v = sum(a * a for a in v)
coefficient = 2 * v_dot_z / v_dot_v
Hz = [zi - coefficient * vi for zi, vi in zip(z, v)]
along = [v_dot_z / v_dot_v * vi for vi in v]
across = [zi - ai for zi, ai in zip(z, along)]

print("v.z =", v_dot_z, "  v.v =", v_dot_v, "  coefficient =", coefficient)
print("Hz =", [str(t) for t in Hz])
print("squared lengths: z", sum(t * t for t in z), "  Hz", sum(t * t for t in Hz))
print("part along v:", [str(t) for t in along], "  part in the mirror:", [str(t) for t in across])
show(f067.mirror, z=tuple(float(t) for t in z), v=tuple(float(t) for t in v))

# %% [markdown]
# **What to notice.** The two squared lengths are equal: a reflection never changes a length. `Hz` is "the part in the mirror minus the part along v". In the picture the dotted segment from z to Hz crosses the mirror at the orange square. Try `v = [F(0), F(1)]`: the mirror is the horizontal axis and the reflection flips the sign of the second coordinate only.

# %% [markdown]
# ## Step 2: the reflector as a matrix, and its three properties
#
# The cell builds `H = I − 2 v vᵀ/(vᵀv)` as a NumPy array and tests symmetry, `H H = I`, and length preservation.
#
# **Say it aloud:** "H transpose equals H; H squared equals the identity; so H transpose H equals the identity".
#
# **Predict first:** will `H @ H - I` be exactly the zero matrix in floating point? If not, how large do you expect its entries to be?

# %%
v_float = np.array([float(t) for t in v])
H = np.eye(len(v_float)) - 2.0 * np.outer(v_float, v_float) / (v_float @ v_float)
print("H =")
print(H)
print("symmetric:", np.allclose(H, H.T))
print("largest |H H - I| entry:", np.max(np.abs(H @ H - np.eye(len(v_float)))))
z_float = np.array([float(t) for t in z])
print("length of z:", np.linalg.norm(z_float), "  length of H z:", np.linalg.norm(H @ z_float))

# %% [markdown]
# **What to notice.** The entries of `H H − I` are zero or near `1e-16`: the identity `H² = I` holds exactly on paper and to rounding in floats. The two lengths agree to about 16 digits.

# %% [markdown]
# ## Step 3: the reflector that sends x to the first axis
#
# The cell defines `reflector(x)`, which returns the direction `v = x − αe₁` with the opposite-sign rule, and `apply(v, z)`, which applies the reflection without forming a matrix. It then reflects `x` and prints the steps.
#
# **Say it aloud:** "alpha is minus the sign of x-one, counting zero as positive, times the length of x; v is x with alpha subtracted from its first entry".
#
# **Predict first:** for x = (2, 2, 1): what are ρ, α and v? What is Hx?

# %%
def reflector(x):
    """Return (v, alpha) with H = I - 2 v v^T/(v^T v) and H x = alpha e1; (None, 0.0) for x = 0."""
    rho = math.sqrt(sum(t * t for t in x))
    if rho == 0.0:
        return None, 0.0
    s = 1.0 if x[0] >= 0 else -1.0
    v = list(x)
    v[0] = x[0] + s * rho
    return v, -s * rho


def apply(v, z):
    """H z = z - 2 v (v.z)/(v.v); the identity when v is None."""
    if v is None:
        return list(z)
    c = 2.0 * sum(a * b for a, b in zip(v, z)) / sum(a * a for a in v)
    return [zi - c * vi for zi, vi in zip(z, v)]


x = [2.0, 2.0, 1.0]       # <- edit me: try [-2, 2, 1], [0, 3, 4], [0, 0, 0], [5, 0, 0]
v3, alpha = reflector(x)
print("x =", x)
print("rho =", math.sqrt(sum(t * t for t in x)), "  alpha =", alpha, "  v =", v3)
print("H x =", apply(v3, x))

# %% [markdown]
# **What to notice.** For (2, 2, 1): ρ = 3, α = −3, v = (5, 2, 1), Hx = (−3, 0, 0). The first entry of v is 2 + 3, a sum. For the zero vector the function returns `None` and `apply` leaves the vector alone.

# %% [markdown]
# ## Step 4: the two possible mirrors for a vector in the plane
#
# The cell draws, for a two-dimensional `x`, the mirror for the target `−ρe₁` (left) and for `+ρe₁` (right).
#
# **Say it aloud:** "v is the arrow from the target to x; the mirror is perpendicular to v".
#
# **Predict first:** for x = (3, 4), what is v in each panel? Which one has the shorter v?

# %%
x_plane = (3.0, 4.0)      # <- edit me: try (4.9, 1.0), which is close to the positive first axis
show(f067.two_targets, x=x_plane)

# %% [markdown]
# **What to notice.** With x = (3, 4) the two normals are (8, 4) and (−2, 4). With x = (4.9, 1.0) the right-hand normal becomes very short: its first entry is 4.9 − 5.001, a difference of nearly equal numbers. That is the case the next step measures. (The panel titles and labels are written for x = (3, 4); the arrows follow your x.)

# %% [markdown]
# ## Step 5: cancellation in the same-sign coordinate
#
# For `x = (1, t)` the cell computes the same-sign first coordinate two ways, `1 − ρ` and `−t²/(1 + ρ)`, and compares both with a 60-digit reference.
#
# **Say it aloud:** "one minus the square root of one plus t squared" against "minus t squared over one plus the square root of one plus t squared": the same number, written with and without a subtraction of nearby values.
#
# **Predict first:** for t = 1e-6, the true value is about −t²/2 = −5e-13. The operand 1.0 is exact. Use about 1e-16 as the rounding-error scale of the computed norm; this is an estimate, not a bound for every call. What relative error do you expect from the direct subtraction?

# %%
t = 1e-6                  # <- edit me: try 1e-3, 1e-7, 1e-8, 2.0**-30
getcontext().prec = 60
rho = math.hypot(1.0, t)
direct = 1.0 - rho
rationalized = -(t * t) / (1.0 + rho)
td = Decimal(t)
reference = Decimal(1) - (Decimal(1) + td * td).sqrt()
print("direct       :", direct)
print("rationalized :", rationalized)
print("reference    :", float(reference))
print("relative error, direct      :", float(abs((Decimal(direct) - reference) / reference)))
print("relative error, rationalized:", float(abs((Decimal(rationalized) - reference) / reference)))
show(f067.cancellation)

# %% [markdown]
# **What to notice.** At t = 1e-6 the direct subtraction has a relative error near 1e-4 and the rationalized form near 1e-16. At t = 1e-8 the direct value is exactly 0.0: every digit is lost. The plot shows the whole range: the red curve climbs to 1, the blue one stays at the unit roundoff.

# %% [markdown]
# ## Step 6: QR by Householder reflections, every intermediate matrix printed
#
# This educational loop uses unscaled norms and squared reflector lengths. Its examples assume finite intermediates with no overflow or underflow; a computed zero norm need not mean an exactly zero vector.
#
# The cell defines `householder_qr(A)`, which applies one reflection per column and prints the matrix after each one. It returns the full `Q_f` and the triangular `B = Q_fᵀA`.
#
# **Say it aloud:** "step k reflects rows k to m so that column k becomes zero below the diagonal; Q full is H one times H two, and so on".
#
# **Predict first:** for A = [[2, −4], [2, 1], [1, 3]], what is the matrix after reflection 1? After reflection 2? (The first column is the vector of step 3.)

# %%
def householder_qr(A, verbose=True):
    B = np.array(A, dtype=np.float64)
    m, n = B.shape
    Qf = np.eye(m)
    for k in range(min(m, n)):
        xk = B[k:, k]
        rho_k = np.linalg.norm(xk)
        if rho_k == 0.0:
            continue
        s = 1.0 if xk[0] >= 0 else -1.0
        vk = xk.copy()
        vk[0] += s * rho_k
        beta = 2.0 / (vk @ vk)
        B[k:, :] -= beta * np.outer(vk, vk @ B[k:, :])
        Qf[:, k:] -= beta * np.outer(Qf[:, k:] @ vk, vk)
        B[k + 1:, k] = 0.0
        if verbose:
            print(f"after reflection {k + 1}:")
            print(B)
    return Qf, B


A = np.array([[2.0, -4.0],
              [2.0, 1.0],
              [1.0, 3.0]])     # <- edit me: moderately scaled matrix with independent columns, at least as many rows as columns
Qf, B = householder_qr(A)
n_cols = A.shape[1]
Q, R = Qf[:, :n_cols], B[:n_cols, :]
print("Q_f =")
print(Qf)
print("largest |Q R - A|  :", f"{np.max(np.abs(Q @ R - A)):.1e}")
print("largest |Q^T Q - I|:", f"{np.max(np.abs(Q.T @ Q - np.eye(n_cols))):.1e}")
R_numpy = np.linalg.qr(A, mode="r")
print("same R as np.linalg.qr:", np.allclose(R_numpy, R))

# %% [markdown]
# **What to notice.** After reflection 1 the first column is (−3, 0, 0). After reflection 2 the matrix is upper triangular with diagonal (−3, −5), and row 1 has not changed. `Q R` reproduces A and `QᵀQ` is the identity, both to rounding. NumPy's R is the same. If you change A, NumPy's R can differ from ours by the sign of whole rows; both are valid factorizations.

# %% [markdown]
# ## Step 7: the staircase picture for the hand example
#
# The cell draws the lesson's three grids: A, H₁A and H₂H₁A, in exact fractions.
#
# **Say it aloud:** "each reflection adds one column of zeros below the diagonal and leaves the earlier zeros alone".
#
# **Predict first:** how many hatched (zero) cells does each of the three grids have?

# %%
show(f067.qr_staircase)

# %% [markdown]
# **What to notice.** Zero, two and three hatched cells. The top row of the middle and right grids is the same: reflection 2 acts on rows 2 and 3 only.

# %% [markdown]
# ## Step 8: least squares through the triangular factor
#
# The cell solves `min ‖b − Aθ‖₂` with the factors of step 6: `c = Q_fᵀb`, then back substitution on `Rθ = c₁`. The remaining coordinates `c₂` are the residual that no θ can remove. It compares with `np.linalg.lstsq`.
#
# **Say it aloud:** "the squared misfit equals the squared length of c one minus R theta, plus the squared length of c two".
#
# **Predict first:** for b = (1, 2, 3), c is (−3, −2, 1). Solve −5θ₂ = −2 and −3θ₁ + θ₂ = −3 by hand. What is the smallest possible misfit?

# %%
b = np.array([1.0, 2.0, 3.0])     # <- edit me: one entry per row of A
c = Qf.T @ b
c1, c2 = c[:n_cols], c[n_cols:]
theta = np.zeros(n_cols)
for i in range(n_cols - 1, -1, -1):
    theta[i] = (c1[i] - R[i, i + 1:] @ theta[i + 1:]) / R[i, i]
residual = b - A @ theta
print("c =", c)
print("theta =", theta, "  (17/15 =", round(17 / 15, 6), ", 2/5 = 0.4)")
print("residual =", residual, "  length", round(float(np.linalg.norm(residual)), 12), "  ||c2|| =", round(float(np.linalg.norm(c2)), 12))
print("A^T residual =", A.T @ residual)
print("lstsq:", np.linalg.lstsq(A, b, rcond=None)[0])

# %% [markdown]
# **What to notice.** θ = (17/15, 2/5). The residual length equals `‖c₂‖ = 1`, and `Aᵀr` is zero to rounding: the residual is perpendicular to both columns. `lstsq` returns the same parameters. Change `b` to a combination of A's columns, for example `b = 2*A[:, 0] - A[:, 1]`, and the residual drops to rounding level.

# %% [markdown]
# ## Step 9: the line fit, drawn from your data
#
# The cell fits a line `a + s·input` to the points you give and draws the data, the line and the residuals.
#
# **Say it aloud:** "the design matrix has a column of ones for the intercept and a column of inputs for the slope".
#
# **Predict first:** for inputs 0, 1, 2 and targets 1, 2, 2 the fit is a = 7/6, s = 1/2. What are the three residuals, and what do they add to?

# %%
inputs = (0.0, 1.0, 2.0)          # <- edit me
targets = (1.0, 2.0, 2.0)         # <- edit me: one target per input
design = np.column_stack([np.ones(len(inputs)), inputs])
fit = np.linalg.lstsq(design, np.array(targets), rcond=None)[0]
fit_residuals = np.array(targets) - design @ fit
print("intercept, slope:", fit)
print("residuals:", fit_residuals, "  sum:", round(float(fit_residuals.sum()), 12))
print("sum of squares:", round(float(fit_residuals @ fit_residuals), 12), "  (1/6 =", round(1 / 6, 12), ")")
show(f067.line_fit, inputs=inputs, targets=targets)

# %% [markdown]
# **What to notice.** The residuals are −1/6, 1/3, −1/6. They add to zero because the column of ones is perpendicular to the residual. Move one target and run again: the line moves, and the residuals still add to zero.

# %% [markdown]
# ## Step 10: loss of orthogonality: classical Gram–Schmidt, modified Gram–Schmidt, Householder
#
# The cell builds the 4-by-3 matrix `A_ε = [[1, 1, 1], [ε, 0, 0], [0, ε, 0], [0, 0, ε]]`, factors it three ways and prints `‖QᵀQ − I‖` for each. Then it draws the defect against the condition number down to the smallest ε you choose. It uses `κ₂(A_ε) = √(3 + ε²)/ε`, derived in the lesson’s section “A nearly dependent family has an exact sensitivity calculation”.
#
# **Say it aloud:** "classical measures every component on the original column; modified measures each component on the current remainder".
#
# **Predict first:** for ε = 1e-8, where 1 + ε² rounds to 1: which method do you expect to keep `QᵀQ` closest to the identity? Guess the order of magnitude of each defect.

# %%
def cgs(M):
    rows, cols = M.shape
    Qc = np.zeros((rows, cols)); Rc = np.zeros((cols, cols))
    for j in range(cols):
        Rc[:j, j] = Qc[:, :j].T @ M[:, j]
        w = M[:, j] - Qc[:, :j] @ Rc[:j, j]
        Rc[j, j] = np.linalg.norm(w)
        Qc[:, j] = w / Rc[j, j]
    return Qc, Rc


def mgs(M):
    rows, cols = M.shape
    Qm = np.zeros((rows, cols)); Rm = np.zeros((cols, cols))
    for j in range(cols):
        w = M[:, j].copy()
        for i in range(j):
            Rm[i, j] = Qm[:, i] @ w
            w -= Rm[i, j] * Qm[:, i]
        Rm[j, j] = np.linalg.norm(w)
        Qm[:, j] = w / Rm[j, j]
    return Qm, Rm


def family(eps):
    return np.array([[1.0, 1.0, 1.0], [eps, 0, 0], [0, eps, 0], [0, 0, eps]])


def defect(Qx):
    return np.linalg.norm(Qx.T @ Qx - np.eye(Qx.shape[1]), "fro")


eps = 1e-8                        # <- edit me: try 1e-2, 1e-5
A_eps = family(eps)
print("kappa_2 =", f"{math.sqrt(3 + eps * eps) / eps:.2e}")
print("classical GS defect:", f"{defect(cgs(A_eps)[0]):.2e}")
print("modified GS defect :", f"{defect(mgs(A_eps)[0]):.2e}")
print("Householder defect :", f"{defect(np.linalg.qr(A_eps)[0]):.2e}")

smallest_power = 8                # <- edit me: the plot runs from eps = 10^-0.5 down to 10^-smallest_power
show(f067.orthogonality_loss, powers=tuple(range(2, 4 * smallest_power + 1)))

# %% [markdown]
# **What to notice.** At ε = 1e-8 the defects are about 0.71 (classical), 1e-8 (modified) and 4e-16 (Householder). In the plot the three curves follow the guide lines u·κ², u·κ and u. These are measurements on one family of matrices.

# %% [markdown]
# ## Step 11: what forming AᵀA does to the stored numbers
#
# The cell forms the Gram matrix `AᵀA` of `A_ε` in float64 and prints what is left of ε² on its diagonal, and the rank NumPy reports for A and for the stored `AᵀA`.
#
# **Say it aloud:** "the Gram matrix has diagonal one plus epsilon squared; its condition number is the square of A's".
#
# **Predict first:** for ε = 1e-8, what is the float value of 1 + ε²? What rank will the stored Gram matrix have?

# %%
gram = A_eps.T @ A_eps
print("diagonal of A^T A minus 1:", (np.diag(gram) - 1.0).tolist(), "  (exact value: eps^2 =", eps * eps, ")")
print("rank of A:", int(np.linalg.matrix_rank(A_eps)), "  rank of the stored A^T A:", int(np.linalg.matrix_rank(gram)))

# %% [markdown]
# **What to notice.** With ε = 1e-8 the diagonal excess is exactly 0.0 and the stored Gram matrix has rank 1, although A has rank 3. The information was lost when `AᵀA` was formed, before any solver ran. With ε = 1e-5 some of ε² survives, with only a few correct digits.

# %% [markdown]
# ## Step 12: least-squares error against the condition number (a plot you control)
#
# The cell repeats the lesson's experiment: random designs with chosen singular values, solved by QR, by the normal equations and by an explicit inverse, each compared with a float64-rounded version of the exact rational minimizer for the stored inputs. The plot title describes the exact elimination before rounding; the discrepancies include reference rounding. You choose the size and the seed.
#
# **Say it aloud:** "QR works on A, whose condition number is kappa; the normal equations work on A transpose A, whose condition number is kappa squared".
#
# **Predict first:** at κ = 1e6, how many correct digits do you expect from QR, and how many from the normal equations?

# %%
rows_m, cols_n, seed = 12, 3, 7   # <- edit me: try seed = 1, or rows_m, cols_n = 20, 4
show(f067.ls_error, seed=seed, m=rows_m, n=cols_n)

# %% [markdown]
# **What to notice.** The QR curve grows more slowly overall than the two Gram-matrix curves. The u·κ and u·κ² guides show scales, not exact errors or bounds. Individual points and rankings depend on the machine and seed; do not infer a fixed digit count from one plotted point. A gap in a curve means `np.linalg.solve` or `np.linalg.inv` raised `LinAlgError` for that matrix. Change the seed and compare both the growth rates and error magnitudes; one seed does not establish a universal slope.

# %% [markdown]
# ## Step 13: five measurements on one hard problem
#
# The cell solves one nearly dependent least-squares problem (ε from step 10, residual of length 1) through the three factorizations and prints reconstruction error, orthogonality defect, residual length, scaled stationarity and parameter error.
#
# **Say it aloud:** "reconstruction, orthogonality, residual, stationarity, parameter discrepancy: five different questions".
#
# **Predict first:** which of the five numbers will differ between the methods, and which will look the same?

# %%
def exact_least_squares(M, rhs):
    """Solve in exact fractions for stored inputs, then return float64-rounded components."""
    rows, cols = M.shape
    Mf = [[F(float(val)) for val in row] for row in M]
    rf = [F(float(val)) for val in rhs]
    T = [[sum(Mf[k][i] * Mf[k][j] for k in range(rows)) for j in range(cols)]
         + [sum(Mf[k][i] * rf[k] for k in range(rows))] for i in range(cols)]
    for k in range(cols):
        p = next(i for i in range(k, cols) if T[i][k] != 0)
        T[k], T[p] = T[p], T[k]
        T[k] = [val / T[k][k] for val in T[k]]
        for i in range(cols):
            if i != k:
                T[i] = [a - T[i][k] * cc for a, cc in zip(T[i], T[k])]
    return np.array([float(T[i][cols]) for i in range(cols)])


b_eps = A_eps @ np.array([1.0, -2.0, 3.0]) + np.array([-eps, 1.0, 1.0, 1.0]) / math.sqrt(3 + eps * eps)
reference = exact_least_squares(A_eps, b_eps)
print("method        reconstruct  orthogonality  residual   stationarity  parameter")
for name, factor in [("classical GS", cgs), ("modified GS ", mgs), ("Householder ", np.linalg.qr)]:
    Qx, Rx = factor(A_eps)
    th = np.linalg.solve(Rx, Qx.T @ b_eps)
    r = b_eps - A_eps @ th
    print(f"{name}   {np.linalg.norm(Qx @ Rx - A_eps, 'fro') / np.linalg.norm(A_eps, 'fro'):.1e}      "
          f"{defect(Qx):.1e}        {np.linalg.norm(r):.6f}   "
          f"{np.linalg.norm(A_eps.T @ r) / (np.linalg.norm(A_eps, 'fro') * np.linalg.norm(r)):.1e}       "
          f"{np.linalg.norm(th - reference) / np.linalg.norm(reference):.1e}")

# %% [markdown]
# **What to notice.** With ε = 1e-8: all three reconstruction errors are tiny, from about 8e-26 to 3e-24. The residuals agree to six decimals, and all three stationarity values are near 1e-16. The orthogonality defects and parameter errors differ sharply. Two parameter discrepancies are of order one, while the rounded residual and stationarity values are similar. The rational solve rounds its reference to float64 before comparison. Near dependence makes the unique minimizer sensitive; exact dependence can make it nonunique.

# %% [markdown]
# ## Step 14: equal residuals, unequal parameter errors
#
# The cell draws level curves of the residual for `A = diag(1, ε)` and marks two trial points with the same residual.
#
# **Say it aloud:** "the length of delta is at most the length of A delta divided by sigma min".
#
# **Predict first:** for ε = 0.1, how much taller than wide is each level curve?

# %%
valley_eps = 0.1                  # <- edit me: try 0.3 or 0.05
show(f067.flat_valley, eps=valley_eps)
print("sigma_min =", valley_eps, "  so a residual of", valley_eps, "allows a parameter error up to", valley_eps / valley_eps)

# %% [markdown]
# **What to notice.** The curves are 1/ε times as tall as wide. The red square and the orange triangle lie on the same curve, with parameter errors 1 and ε.

# %% [markdown]
# ## Step 15: a norm that overflows, and one that does not
#
# The cell computes the length of a vector with very large entries three ways: the naive sum of squares, the scaled formula, and `math.hypot`.
#
# **Say it aloud:** "rho equals s times the square root of the sum of the squares of x over s, where s is the largest magnitude".
#
# **Predict first:** the true length of (3e200, 4e200) is 5e200, a representable number. Which of the three computations returns it?

# %%
big = [3e200, 4e200]              # <- edit me: try [3e-200, 4e-200], where the squares underflow to zero
naive = math.sqrt(big[0] * big[0] + big[1] * big[1])
scale = max(abs(val) for val in big)
scaled = scale * math.sqrt(sum((val / scale) ** 2 for val in big))
print("naive      :", naive)
print("scaled     :", scaled)
print("math.hypot :", math.hypot(*big))

# %% [markdown]
# **What to notice.** The naive formula returns `inf`: the squares exceed the largest float although the answer does not. The scaled formula and `math.hypot` return 5e200 up to one rounding unit. With entries near 1e-200 the naive formula returns 0.0 for the same reason in the other direction.

# %% [markdown]
# ## Try it 1
#
# Build the opposite-sign reflector for x = (1, 2, 2) in exact fractions: print ρ², v, the matrix H, and Hx.

# %%
# Worked answer 1
x1 = [F(1), F(2), F(2)]
rho_sq = sum(val * val for val in x1)                    # 9, so rho = 3
v1 = [x1[0] + 3, x1[1], x1[2]]                           # x1[0] > 0: add rho
vv = sum(val * val for val in v1)
H1 = [[F(int(i == j)) - 2 * v1[i] * v1[j] / vv for j in range(3)] for i in range(3)]
print("rho^2 =", rho_sq, "  v =", [str(val) for val in v1], "  v.v =", vv)
for row in H1:
    print("   ", [str(val) for val in row])
print("H x =", [str(sum(H1[i][j] * x1[j] for j in range(3))) for i in range(3)])

# %% [markdown]
# **Answer 1.** ρ = 3, α = −3, v = (4, 2, 2), H = [[−1/3, −2/3, −2/3], [−2/3, 2/3, −1/3], [−2/3, −1/3, 2/3]], Hx = (−3, 0, 0).

# %% [markdown]
# ## Try it 2
#
# For the hand example, check numerically that `H₁H₂` rebuilds A from the triangular matrix and that `H₂H₁` does not.

# %%
# Worked answer 2
def embedded(size, k, vec):
    Hk = np.eye(size)
    Hk[k:, k:] -= 2.0 * np.outer(vec, vec) / (vec @ vec)
    return Hk


A_hand = np.array([[2.0, -4.0], [2.0, 1.0], [1.0, 3.0]])
H_one = embedded(3, 0, np.array([5.0, 2.0, 1.0]))
H_two = embedded(3, 1, np.array([8.0, 4.0]))
B_hand = H_two @ H_one @ A_hand
print("largest |(H1 H2) B - A|:", f"{np.max(np.abs(H_one @ H_two @ B_hand - A_hand)):.1e}")
print("largest |(H2 H1) B - A|:", f"{np.max(np.abs(H_two @ H_one @ B_hand - A_hand)):.1e}")

# %% [markdown]
# **Answer 2.** The first error is at rounding level; the second is about 6.7. The reflections come off in the reverse of the order they went on.

# %% [markdown]
# ## Try it 3
#
# Fit a quadratic `θ₀ + θ₁t + θ₂t²` to the five points t = 0, 1, 2, 3, 4 and y = 1.0, 2.7, 5.8, 6.6, 7.5 with `householder_qr` from step 6 and back substitution. Compare with `np.linalg.lstsq`.

# %%
# Worked answer 3
t_pts = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
y_pts = np.array([1.0, 2.7, 5.8, 6.6, 7.5])
V = np.column_stack([np.ones_like(t_pts), t_pts, t_pts ** 2])
Q3, B3 = householder_qr(V, verbose=False)
c3 = Q3.T @ y_pts
th3 = np.zeros(3)
for i in range(2, -1, -1):
    th3[i] = (c3[i] - B3[i, i + 1:3] @ th3[i + 1:]) / B3[i, i]
print("ours :", th3, "  residual length", round(float(np.linalg.norm(c3[3:])), 10))
print("lstsq:", np.linalg.lstsq(V, y_pts, rcond=None)[0])

# %% [markdown]
# **Answer 3.** Both give (0.782857, 2.804286, −0.278571), and the residual length is 0.8370014508.

# %% [markdown]
# ## Try it 4
#
# The lesson says a second modified Gram–Schmidt pass must **add** its coefficients to R. Write `mgs_twice`, and measure the orthogonality defect and the reconstruction error on `A_ε` with ε = 1e-8. Then overwrite R with the second-pass coefficients and measure the reconstruction error again.

# %%
# Worked answer 4
def mgs_twice(M, add=True):
    rows, cols = M.shape
    Q2 = np.zeros((rows, cols)); R2 = np.zeros((cols, cols))
    for j in range(cols):
        w = M[:, j].copy()
        for sweep in range(2):
            for i in range(j):
                coefficient_ij = Q2[:, i] @ w
                w -= coefficient_ij * Q2[:, i]
                if add or sweep == 0:
                    R2[i, j] += coefficient_ij          # first pass, and (correctly) the second pass too
                else:
                    R2[i, j] = coefficient_ij           # the mistake: overwrite with the small correction
        R2[j, j] = np.linalg.norm(w)
        Q2[:, j] = w / R2[j, j]
    return Q2, R2


A_small = family(1e-8)
for label, add in [("add (correct)  ", True), ("overwrite (bug)", False)]:
    Q2, R2 = mgs_twice(A_small, add=add)
    print(label, " defect", f"{defect(Q2):.1e}", "  reconstruction", f"{np.linalg.norm(Q2 @ R2 - A_small, 'fro'):.1e}")

# %% [markdown]
# **Answer 4.** With two passes the defect drops from about 1e-8 (one pass, step 10) to rounding level. With `+=` the reconstruction error is at rounding level too. With overwriting, Q is the same and the reconstruction error is of order 1: the first-pass coefficients were thrown away.

# %% [markdown]
# ## Try it 5
#
# Ridge regression is least squares with `√λ I` stacked under X. For three nearly identical features, print the condition number of the stacked matrix and of `XᵀX + λI` for λ = 1e-8, 1e-4, 1.

# %%
# Worked answer 5
rng = np.random.default_rng(3)
base = rng.standard_normal(40)
X = np.column_stack([base + 1e-7 * rng.standard_normal(40) for _ in range(3)])
print("kappa(X) =", f"{np.linalg.cond(X):.2e}")
for lam in [1e-8, 1e-4, 1.0]:
    stacked = np.vstack([X, math.sqrt(lam) * np.eye(3)])
    print(f"lambda = {lam:g}:  kappa(stacked) = {np.linalg.cond(stacked):.2e}"
          f"   kappa(X^T X + lambda I) = {np.linalg.cond(X.T @ X + lam * np.eye(3)):.2e}")

# %% [markdown]
# **Answer 5.** The stacked matrix has condition number √((σ_max² + λ)/(σ_min² + λ)), and the Gram form has its square. For X with d columns, σᵢ² must list all d eigenvalues of XᵀX, including zeros; pad the usual singular-value list with zeros when X is wide. A larger λ lowers both. The penalty improves the conditioning by changing the problem that is solved.

# %%
TMP.cleanup()
print("temporary folder removed")
