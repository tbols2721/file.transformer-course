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
# # Notebook pq068: elimination, partial pivoting and backward error, step by step
#
# Companion to [lesson 068](../../prereq/lessons/08_deeper_linear_algebra/068_numerical_elimination_pivoting_and_backward_error.md) of the prerequisite course. The notebook follows the lesson's order. It is a workbench: change the numbers, run the cell again, and see what moves.
#
# **What you can change**
# - the matrix `A` and right-hand side `b` of the elimination
# - the row order used to build a permutation
# - the pivot size δ of the two-equation system (plotted as two lines, and as an error curve)
# - the size n of the worst-case matrix `W_n`, and the seed of the random matrices (plotted)
# - the trial vector whose backward error, forward error and bound are computed
# - the largest size of the Hilbert systems (plotted)
# - the seed and size of the solve-against-inverse experiment (plotted)
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. Pictures are written only to a temporary folder that is deleted at the end.
#
# **How to use each step.** Before each code cell: what the cell does, a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: imports, and the lesson's figure script
#
# This cell loads the standard library pieces, NumPy and Matplotlib. It also loads the lesson's figure script `code/prereq_steps/figures/f068.py` by its path, so that the lesson's pictures are drawn again here by the same code, from your numbers.
#
# **Say it aloud:** "from fractions import Fraction as F" means "load the exact-fraction type and call it F".
#
# **Predict first:** this cell prints one line. Which library names do you expect in it?

# %%
import importlib.util
import tempfile
from fractions import Fraction as F
from pathlib import Path

import matplotlib.patches  # the lesson's grid figure needs this module loaded
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

spec = importlib.util.spec_from_file_location("f068", Path("../../code/prereq_steps/figures/f068.py"))
f068 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f068)

TMP = tempfile.TemporaryDirectory(prefix="pq068_")     # pictures go here, nowhere else
OUT = Path(TMP.name)


def show(draw, **settings):
    """Draw one of the lesson's figures into the temporary folder and display it."""
    display(Image(filename=str(draw(plt, OUT, **settings))))


np.set_printoptions(precision=6, suppress=True)
print("loaded: fractions, numpy, matplotlib, and the figure script f068")

# %% [markdown]
# **What to notice.** Nothing mathematical has happened yet. `show(...)` asks the figure script to draw one picture, with any settings you pass, and then displays it.

# %% [markdown]
# ## Step 1: elimination in exact fractions, every multiplier printed
#
# The cell eliminates below the diagonal, one column at a time, with no row exchanges. It prints each multiplier and the matrix after each step, then checks that L times U gives back A.
#
# **Say it aloud:** "the multiplier is the entry to remove, divided by the pivot; row i becomes row i minus the multiplier times the pivot row".
#
# **Predict first:** for A = [[2, 1, 1], [4, −6, 0], [−2, 9, 2]], what are the two multipliers of step 1? What is row 3 after step 1?

# %%
A = [[2, 1, 1],
     [4, -6, 0],
     [-2, 9, 2]]          # <- edit me: a square matrix whose pivots do not become zero
b = [3, 16, -14]          # <- edit me: one entry per row

n = len(A)
U = [[F(t) for t in row] for row in A]
L = [[F(int(i == j)) for j in range(n)] for i in range(n)]
for k in range(n - 1):
    for i in range(k + 1, n):
        L[i][k] = U[i][k] / U[k][k]
        print(f"step {k + 1}: multiplier for row {i + 1} = {U[i][k]} / {U[k][k]} = {L[i][k]}")
        U[i] = [U[i][j] - L[i][k] * U[k][j] for j in range(n)]
    print("   matrix now:", [[str(t) for t in row] for row in U])
print("L =", [[str(t) for t in row] for row in L])
product = [[sum(L[i][k] * U[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
print("L U equals A:", product == [[F(t) for t in row] for row in A])
show(f068.elimination_staircase)

# %% [markdown]
# **What to notice.** The multipliers are 2, −1 and −5/4, and each sits in L at the position of the zero it created. The picture shows the lesson's matrix (it does not follow an edited A). If you edit A so that a pivot becomes zero, the division raises `ZeroDivisionError`: that is the case the row exchanges of step 3 exist for.

# %% [markdown]
# ## Step 2: forward and back substitution
#
# The cell solves `L y = b` from the first row down, then `U x = y` from the last row up, printing each new unknown.
#
# **Say it aloud:** "each unknown equals the right-hand side, minus the part already known, divided by the diagonal entry".
#
# **Predict first:** with the L and U of step 1 and b = (3, 16, −14): what is y? What is x?

# %%
bf = [F(t) for t in b]
y = [F(0)] * n
for i in range(n):
    y[i] = bf[i] - sum(L[i][j] * y[j] for j in range(i))
    print(f"y_{i + 1} = {y[i]}")
x = [F(0)] * n
for i in range(n - 1, -1, -1):
    x[i] = (y[i] - sum(U[i][j] * x[j] for j in range(i + 1, n))) / U[i][i]
    print(f"x_{i + 1} = {x[i]}")
print("A x =", [str(sum(F(A[i][j]) * x[j] for j in range(n))) for i in range(n)], "  b =", b)

# %% [markdown]
# **What to notice.** y = (3, 10, 3/2) and x = (1, −2, 3). The last line substitutes x into the original equations: it must reproduce b.

# %% [markdown]
# ## Step 3: a row order as a list and as a matrix
#
# The cell builds the permutation matrix P from a list of row numbers and applies it to A and b two ways.
#
# **Say it aloud:** "entry i of P b is entry perm-i of b".
#
# **Predict first:** for perm = [1, 2, 0], what is P b when b = (3, 16, −14)?

# %%
perm = [1, 2, 0]          # <- edit me: any ordering of 0 .. n-1
A_np, b_np = np.array(A), np.array(b)
P = np.zeros((n, n), dtype=int)
for new_row, old_row in enumerate(perm):
    P[new_row, old_row] = 1
print("P =")
print(P)
print("P @ b =", P @ b_np, "   b[perm] =", b_np[perm])
print("P @ A equals A[perm]:", np.array_equal(P @ A_np, A_np[perm]))
print("P.T @ P is the identity:", np.array_equal(P.T @ P, np.eye(n, dtype=int)))

# %% [markdown]
# **What to notice.** `b[perm]` does the work of `P @ b` without building P. The transpose of P undoes it.

# %% [markdown]
# ## Step 4: partial pivoting, with the prefix exchange
#
# The cell factors `PA = LU` in fractions, choosing at each step the first row with the largest magnitude in the active column. When two rows change places, the multipliers already stored for them change places too.
#
# **Say it aloud:** "P A equals L U; each stored multiplier follows its own equation".
#
# **Predict first:** for the lesson's A, which row is the first pivot row? Which is the second? What is the final row order?

# %%
def lu_partial(M, move_prefix=True):
    size = len(M)
    Uf = [[F(t) for t in row] for row in M]
    Lf = [[F(int(i == j)) for j in range(size)] for i in range(size)]
    order = list(range(size))
    for k in range(size):
        p = max(range(k, size), key=lambda i: abs(Uf[i][k]))
        if Uf[p][k] == 0:
            raise ValueError("zero pivot column: the matrix is singular")
        if p != k:
            Uf[k], Uf[p] = Uf[p], Uf[k]
            order[k], order[p] = order[p], order[k]
            if move_prefix:
                for j in range(k):
                    Lf[k][j], Lf[p][j] = Lf[p][j], Lf[k][j]
        for i in range(k + 1, size):
            Lf[i][k] = Uf[i][k] / Uf[k][k]
            Uf[i] = [Uf[i][j] - Lf[i][k] * Uf[k][j] for j in range(size)]
    return order, Lf, Uf


move_prefix = True        # <- edit me: False leaves the stored multipliers behind (the bug)
order, Lp, Up = lu_partial(A, move_prefix)
print("row order (0-based):", order)
print("L =", [[str(t) for t in row] for row in Lp])
print("U =", [[str(t) for t in row] for row in Up])
LU = [[sum(Lp[i][k] * Up[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
print("L U equals the rows of A in that order:", LU == [[F(t) for t in A[i]] for i in order])
print("largest multiplier magnitude:", max(abs(Lp[i][j]) for i in range(n) for j in range(i)) if n > 1 else 0)

# %% [markdown]
# **What to notice.** Row order [1, 2, 0], every multiplier at most 1 in magnitude, and the product check is `True`. Set `move_prefix = False` and run again: the code still runs, and the check becomes `False`.

# %% [markdown]
# ## Step 5: the tiny pivot, traced in floating point
#
# The cell solves `δ·x₁ + x₂ = 1 + δ`, `x₁ + x₂ = 2` twice: once using the first equation as the pivot equation, once after exchanging the equations. It prints the multiplier and the second pivot of each route.
#
# **Say it aloud:** "without the exchange the multiplier is one over delta; with it the multiplier is delta".
#
# **Predict first:** the solution is (1, 1). For δ = 1e-20, what does float64 store for 1 − 1e20? What will the unpivoted route return for x₁?

# %%
delta = 1e-20             # <- edit me: try 1e-4, 1e-8, 1e-12, 1e-16


def solve_two(a, rhs, exchange):
    rows, c = [list(a[0]), list(a[1])], list(rhs)
    if exchange and abs(rows[1][0]) > abs(rows[0][0]):
        rows[0], rows[1] = rows[1], rows[0]
        c[0], c[1] = c[1], c[0]
    m = rows[1][0] / rows[0][0]
    u22 = rows[1][1] - m * rows[0][1]
    x2 = (c[1] - m * c[0]) / u22
    return [(c[0] - rows[0][1] * x2) / rows[0][0], x2], m, u22


a2 = [[delta, 1.0], [1.0, 1.0]]
b2 = [1.0 + delta, 2.0]
for label, exchange in [("no pivoting     ", False), ("partial pivoting", True)]:
    answer, m, u22 = solve_two(a2, b2, exchange)
    print(f"{label}: multiplier {m:.3g}   second pivot {u22:.6g}   x = {answer}")
show(f068.two_lines, delta=0.05)

# %% [markdown]
# **What to notice.** At δ = 1e-20 the unpivoted route returns (0, 1): the second pivot is −1e20, in which the "1" of the second equation has been rounded away. The pivoted route returns (1, 1). The picture (drawn with δ = 0.05 so the slope is visible) shows why: the nearly flat line fixes x₂ and says almost nothing about x₁.

# %% [markdown]
# ## Step 6: the error against the pivot size (a plot you control)
#
# The cell draws the error of both routes for δ = 10⁻¹ down to the smallest power you choose, measured against the exact solution of the stored system.
#
# **Say it aloud:** "the unpivoted error grows like u over delta".
#
# **Predict first:** at which δ will the unpivoted route have a largest coordinate error of order one? Does that mean every coordinate is inaccurate?

# %%
smallest_power = 20       # <- edit me: the plot runs from 10^-1 down to 10^-smallest_power
show(f068.tiny_pivot, powers=tuple(range(1, smallest_power + 1)))

# %% [markdown]
# **What to notice.** The red curve climbs along the guide u/δ and reaches 1 near δ = 1e-16, which is about u. The pivoted errors stay near rounding scale or below it; for sufficiently small δ they are far below u. Errors below 1e-18 are drawn at the plotting floor 1e-18, not at their actual heights.

# %% [markdown]
# ## Step 7: the growth factor of W_n and of random matrices
#
# The cell builds `W_n`, eliminates it in exact fractions, and prints the largest entry after every step. Then it draws the growth factor against n for `W_n` and for random matrices.
#
# **Say it aloud:** "rho is the largest entry that ever appears, divided by the largest entry at the start".
#
# **Predict first:** for n = 6, list the largest entry after each of the five steps.

# %%
size_w = 6                # <- edit me: try 4, 10
W = [[1 if (i == j or j == size_w - 1) else (-1 if i > j else 0) for j in range(size_w)] for i in range(size_w)]
Uw = [[F(t) for t in row] for row in W]
maxima = [max(abs(t) for row in Uw for t in row)]
for k in range(size_w - 1):
    p = max(range(k, size_w), key=lambda i: abs(Uw[i][k]))
    Uw[k], Uw[p] = Uw[p], Uw[k]
    for i in range(k + 1, size_w):
        m = Uw[i][k] / Uw[k][k]
        Uw[i] = [Uw[i][j] - m * Uw[k][j] for j in range(size_w)]
    maxima.append(max(abs(t) for row in Uw for t in row))
print("largest entry after each step:", [str(t) for t in maxima])
print("growth factor:", maxima[-1] / maxima[0], "   2^(n-1) =", 2 ** (size_w - 1))
print("condition number (infinity norm) of W_n, from NumPy:", round(float(np.linalg.cond(np.array(W, dtype=float), np.inf)), 6))

random_seed = 0           # <- edit me: a different seed draws different random matrices
show(f068.growth, seed=random_seed)

# %% [markdown]
# **What to notice.** The largest entry doubles at every step: 1, 2, 4, 8, 16, 32. The condition number is only 6. In the plot, random matrices stay within a few units while `W_n` follows 2^(n−1). Change the seed: the blue curve moves a little and stays near the bottom.

# %% [markdown]
# ## Step 8: backward error, forward error and condition number of one trial vector
#
# For a 2-by-2 system with known exact solution, the cell computes the residual of a trial vector, both backward errors, the condition number, the forward error and two bounds, all in exact fractions.
#
# **Say it aloud:** "forward error is at most kappa times the relative residual".
#
# **Predict first:** for A = [[1, 1], [1, 1.01]], b = (2, 2.01) and trial (2, 0): the residual is (0, 0.01). Is the trial vector close to the solution (1, 1)? What must the condition number be, roughly, for both facts to hold?

# %%
A2 = [[F(1), F(1)], [F(1), F(101, 100)]]
b2f = [F(2), F(201, 100)]
trial = [F(2), F(0)]      # <- edit me: try [F(1), F(1)], [F(3, 2), F(1, 2)], [F(0), F(2)]

det = A2[0][0] * A2[1][1] - A2[0][1] * A2[1][0]
inverse = [[A2[1][1] / det, -A2[0][1] / det], [-A2[1][0] / det, A2[0][0] / det]]
exact = [sum(inverse[i][j] * b2f[j] for j in range(2)) for i in range(2)]
vnorm = lambda v: max(abs(t) for t in v)
mnorm = lambda M: max(sum(abs(t) for t in row) for row in M)
r = [b2f[i] - sum(A2[i][j] * trial[j] for j in range(2)) for i in range(2)]
D = mnorm(A2) * vnorm(trial) + vnorm(b2f)
d = [sum(abs(A2[i][j]) * abs(trial[j]) for j in range(2)) + abs(b2f[i]) for i in range(2)]
eta_inf = vnorm(r) / D
eta_c = max(abs(r[i]) / d[i] if d[i] else F(0) for i in range(2))
kappa = mnorm(A2) * mnorm(inverse)
forward = vnorm([exact[i] - trial[i] for i in range(2)]) / vnorm(exact)
bound_residual = kappa * vnorm(r) / vnorm(b2f)
bound_eta = kappa * eta_inf * (1 + vnorm(trial) / vnorm(exact))
print("exact solution:", [str(t) for t in exact], "   residual:", [str(t) for t in r])
print("eta_inf =", eta_inf, "=", round(float(eta_inf), 6), "   eta_c =", eta_c, "=", round(float(eta_c), 6))
print("kappa_inf =", kappa, "=", float(kappa))
print("forward error =", forward, "=", round(float(forward), 6))
print("kappa * ||r||/||b|| =", round(float(bound_residual), 6), "   kappa * eta_inf * (1 + ||trial||/||x||) =", round(float(bound_eta), 6))
print("both bounds hold:", forward <= bound_residual and forward <= bound_eta)

# %% [markdown]
# **What to notice.** For the trial (2, 0): the backward error is 1/603, the forward error is 1 (100%), the condition number is 404.01, and both bounds equal 2.01. A small residual and a large error are compatible because κ is large. Try the trial (3/2, 1/2): the residual changes and the bounds still hold. They hold for every trial vector.

# %% [markdown]
# ## Step 9: one solver, harder and harder problems
#
# The cell draws, for Hilbert systems of growing size solved by `np.linalg.solve`, the backward error, the forward error and the bound against the condition number.
#
# **Say it aloud:** "the backward error stays near u; the forward error grows with kappa".
#
# **Predict first:** at κ = 1e12, what error scale does u·κ suggest? Does an upper-bound scale determine the actual error?

# %%
largest_n = 12            # <- edit me: try 8 or 10 (13 and above reach kappa > 1/u)
show(f068.error_triangle, n_max=largest_n)

# %% [markdown]
# **What to notice.** The blue curve stays near rounding scale: the solver satisfies the stored equations to working precision at every size. The red curve rises with κ and stays under the grey bound. The scale estimate 16 − log₁₀ κ describes possible digit loss, not the observed accuracy. Small backward error does not prove the forward error is unavoidable; the lesson compares with a once-rounded rational reference.

# %% [markdown]
# ## Step 10: solve against an explicit inverse
#
# The cell compares `np.linalg.solve(A, b)` with `np.linalg.inv(A) @ b` on one system, in exact arithmetic, and then draws both errors against the condition number.
#
# **Say it aloud:** "measure both backward errors, then compare each with the required tolerance".
#
# **Predict first:** at κ = 1e10, which route has the smaller backward error, and by roughly how many powers of ten?

# %%
experiment_seed, experiment_n, power = 11, 8, 10     # <- edit me: seed, size, and kappa = 10**power
rng = np.random.default_rng(experiment_seed)
Uo, _ = np.linalg.qr(rng.standard_normal((experiment_n, experiment_n)))
Vo, _ = np.linalg.qr(rng.standard_normal((experiment_n, experiment_n)))
Ae = Uo @ np.diag(np.logspace(0, -power, experiment_n)) @ Vo.T
be = Ae @ rng.standard_normal(experiment_n)
x_exact = f068._exact_solve(Ae, be)
for label, x_hat in [("solve  ", np.linalg.solve(Ae, be)), ("inv @ b", np.linalg.inv(Ae) @ be)]:
    eta, fwd, _ = f068._exact_errors(Ae, be, x_hat, x_exact)
    print(f"{label}: backward error {eta:.1e}   forward error {fwd:.1e}")
show(f068.solve_vs_inv, seed=experiment_seed, n=experiment_n)

# %% [markdown]
# **What to notice.** The backward error of `solve` is near 1e-17; that of the inverse route is many powers of ten larger. The forward errors are of similar size. The forward-error gap is smaller than the backward-error gap overall, but neither route must win every forward comparison. The plotted sweep uses powers 1 through 13 and fresh random draws; its point at the selected power is a different system from the single case printed above. Individual plotted values depend on the machine.
#
# The digits printed belong to the machine that runs this cell. Another processor may add the same products in another order, or with fused multiply-adds, so its rounding can differ. Conditioning can amplify those changes. The plots use target spectral condition numbers κ₂, while the reported errors use infinity norms. For those errors the bound needs κ∞ times the exact relative residual, or κ∞ times η∞ times (1 + ‖x̂‖∞/‖x‖∞). On 2026-12-08 the lesson's table (snippet 068-24) printed different digits in every row on an x86_64 and an aarch64 machine, and on the aarch64 machine the inverse route had the larger forward error in every row. What both machines agreed on is the comparison above: the backward errors differ by many powers of ten, the forward errors do not.

# %% [markdown]
# ## Try it 1
#
# Solve by elimination with partial pivoting, in fractions: x₁ + 2x₂ + x₃ = 0, 2x₁ + 2x₂ + 3x₃ = 3, −x₁ − 3x₂ = 2. Print the row order, L, U and x. Use `lu_partial` from step 4.

# %%
# Worked answer 1
A1 = [[1, 2, 1], [2, 2, 3], [-1, -3, 0]]
b1 = [F(0), F(3), F(2)]
order1, L1, U1 = lu_partial(A1)
y1 = [F(0)] * 3
for i in range(3):
    y1[i] = b1[order1[i]] - sum(L1[i][j] * y1[j] for j in range(i))
x1 = [F(0)] * 3
for i in range(2, -1, -1):
    x1[i] = (y1[i] - sum(U1[i][j] * x1[j] for j in range(i + 1, 3))) / U1[i][i]
print("row order:", order1)
print("L =", [[str(t) for t in row] for row in L1])
print("U =", [[str(t) for t in row] for row in U1])
print("x =", [str(t) for t in x1])

# %% [markdown]
# **Answer 1.** Row order [1, 2, 0]; L = [[1, 0, 0], [−1/2, 1, 0], [1/2, −1/2, 1]]; U = [[2, 2, 3], [0, −2, 3/2], [0, 0, 1/4]]; x = (1, −1, 1).

# %% [markdown]
# ## Try it 2
#
# The factors of the lesson's example satisfy `PA = LU` with row order [1, 2, 0]. Solve with the right-hand side passed three ways: `b` unpermuted, `b` scattered with `out[perm] = b`, and `b[perm]`. Print the residual of each answer in the original equations.

# %%
# Worked answer 2
Lf = np.array([[float(t) for t in row] for row in Lp])
Uf = np.array([[float(t) for t in row] for row in Up])
A_f, b_f = np.array(A, dtype=float), np.array(b, dtype=float)


def triangular(rhs):
    yy = np.zeros(len(rhs))
    for i in range(len(rhs)):
        yy[i] = rhs[i] - Lf[i, :i] @ yy[:i]
    xx = np.zeros(len(rhs))
    for i in range(len(rhs) - 1, -1, -1):
        xx[i] = (yy[i] - Uf[i, i + 1:] @ xx[i + 1:]) / Uf[i, i]
    return xx


scattered = np.zeros(len(b_f))
scattered[order] = b_f
for label, rhs in [("b unpermuted ", b_f), ("out[perm] = b", scattered), ("b[perm]      ", b_f[order])]:
    xx = triangular(rhs)
    print(f"{label}: x = {np.round(xx, 4).tolist()}   residual = {np.max(np.abs(b_f - A_f @ xx)):.1e}")

# %% [markdown]
# **Answer 2.** Only `b[perm]` gives (1, −2, 3) with a residual at rounding level (for the lesson's A, b and the correct factors of step 4). `out[perm] = b` applies the inverse permutation; it agrees with `b[perm]` only when the permutation is its own inverse.

# %% [markdown]
# ## Try it 3
#
# For A = diag(1, ε), b = (1, ε) and the trial vector (1, 0), compute η∞ and η_c for ε = 10⁻³, 10⁻⁶, 10⁻⁹. Then say which of the two changes when the second equation is divided by ε.

# %%
# Worked answer 3
for exponent in [3, 6, 9]:
    e = F(1, 10 ** exponent)
    for label, Am, bm in [("before scaling", [[F(1), F(0)], [F(0), e]], [F(1), e]),
                          ("after scaling ", [[F(1), F(0)], [F(0), F(1)]], [F(1), F(1)])]:
        t = [F(1), F(0)]
        rr = [bm[i] - sum(Am[i][j] * t[j] for j in range(2)) for i in range(2)]
        DD = mnorm(Am) * vnorm(t) + vnorm(bm)
        dd = [sum(abs(Am[i][j]) * abs(t[j]) for j in range(2)) + abs(bm[i]) for i in range(2)]
        print(f"eps = 1e-{exponent}  {label}:  eta_inf = {vnorm(rr) / DD}   eta_c = {max(abs(rr[i]) / dd[i] for i in range(2))}")

# %% [markdown]
# **Answer 3.** Before scaling η∞ = ε/2, which shrinks with ε; η_c = 1 in every case. After scaling η∞ = 1/2 and η_c is still 1. The componentwise measure does not depend on the units of each equation; the normwise one does.

# %% [markdown]
# ## Try it 4
#
# Multiply the first equation of the tiny-pivot system by 1/δ with δ = 1e-20, giving x₁ + 1e20·x₂ = 1e20, x₁ + x₂ = 2. Solve it with `np.linalg.solve`. Then divide each row by its largest magnitude and solve again.

# %%
# Worked answer 4
A_bad = np.array([[1.0, 1e20], [1.0, 1.0]])
b_bad = np.array([1e20, 2.0])
print("as given        :", np.linalg.solve(A_bad, b_bad).tolist(), "  kappa_inf =", f"{np.linalg.cond(A_bad, np.inf):.1e}")
scales = np.max(np.abs(A_bad), axis=1)
A_eq, b_eq = A_bad / scales[:, None], b_bad / scales
print("rows equilibrated:", np.linalg.solve(A_eq, b_eq).tolist(), "  kappa_inf =", f"{np.linalg.cond(A_eq, np.inf):.1f}")

# %% [markdown]
# **Answer 4.** As given the solver returns (0, 1): the two entries of column 1 tie, no exchange is made, and 1e20 swallows the second equation. After each row is divided by its largest entry the solver returns (1, 1). Partial pivoting compares within a column, so it depends on how the rows are scaled.

# %% [markdown]
# ## Try it 5
#
# Ridge regression solves `(XᵀX + λI) w = Xᵀy`. For three nearly identical features, print the condition number of that matrix and the weights from `np.linalg.solve`, for λ = 1e-10, 1e-6, 1e-2.

# %%
# Worked answer 5
rng5 = np.random.default_rng(4)
base = rng5.standard_normal(60)
X = np.column_stack([base + 1e-6 * rng5.standard_normal(60) for _ in range(3)])
target = X @ np.array([1.0, 0.0, 0.0]) + 0.1 * rng5.standard_normal(60)
for lam in [1e-10, 1e-6, 1e-2]:
    G = X.T @ X + lam * np.eye(3)
    w = np.linalg.solve(G, X.T @ target)
    print(f"lambda = {lam:g}:  kappa = {np.linalg.cond(G):.2e}   weights = {np.round(w, 3).tolist()}   sum = {w.sum():.3f}")

# %% [markdown]
# **Answer 5.** A small λ leaves a condition number near 1e12 and weights that are large and of opposite sign. A larger λ lowers the condition number and spreads the weight evenly over the three copies. The sum of the weights is about the same in every row: the data determine the sum and not the individual weights.

# %%
TMP.cleanup()
print("temporary folder removed")
