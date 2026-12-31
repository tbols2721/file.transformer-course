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
# # Notebook pq076: power, inverse and Rayleigh quotient iteration, step by step
#
# Companion to [lesson 076](../../prereq/lessons/08_deeper_linear_algebra/076_power_inverse_and_rayleigh_quotient_iteration.md) of the prerequisite course. The notebook follows the lesson's order. It is a workbench: change the numbers, run the cell again, and see what moves.
#
# **What you can change**
# - the 2 by 2 symmetric matrix `A`, the start vector and the number of steps of the hand table (and of the arrow picture)
# - the eigenvalues of the 3 by 3 example in the log-axis plot
# - the second eigenvalue of the tie and near-tie example
# - the turn angle of the "missing component" float experiment
# - the fixed shift of inverse iteration
# - the start of Rayleigh quotient iteration
# - the size and feature scales of the logistic-regression problem used for Hessian-vector products
# - the learning-rate factors of the stability plot
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. Only the standard library, NumPy, SymPy and Matplotlib are used. Pictures are written only to a temporary folder that is deleted at the end.
#
# **How to use each step.** Before each code cell: what the cell does, a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: imports, and the lesson's figure script
#
# This cell loads the standard library pieces, NumPy, SymPy and Matplotlib. It also loads the lesson's figure script `code/prereq_steps/figures/f076.py` by its path, so that the lesson's pictures are drawn again here by the same code, with your numbers.
#
# **Say it aloud:** "from fractions import Fraction" means "load the exact rational number type".
#
# **Predict first:** this cell prints one line. What will it say?

# %%
import importlib.util
import math
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display

spec = importlib.util.spec_from_file_location("f076", Path("../../code/prereq_steps/figures/f076.py"))
f076 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f076)

TMP = tempfile.TemporaryDirectory(prefix="pq076_")     # pictures go here, nowhere else
OUT = Path(TMP.name)


def show(draw, **settings):
    """Draw one of the lesson's figures into the temporary folder, with your settings, and display it."""
    display(Image(filename=str(draw(plt, OUT, **settings))))


def matvec(M, x):
    """Matrix times vector for lists: entry i is row i of M dotted with x."""
    return [sum(M[i][j] * x[j] for j in range(len(x))) for i in range(len(M))]


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


print("loaded: fractions, math, numpy, sympy, matplotlib, and the figure script f076")

# %% [markdown]
# **What to notice.** Nothing mathematical has happened yet. `show(...)` asks the figure script for one picture and displays it. `matvec` and `dot` are the two helpers of the lesson's exact snippets.

# %% [markdown]
# ## Step 1: the eigenpairs of the running matrix
#
# The cell asks SymPy for the exact eigenvalues and eigenvectors of a symmetric 2 by 2 matrix, and checks each pair by multiplying.
#
# **Say it aloud:** "A q equals lambda q": multiplying the eigenvector by the matrix gives the same vector scaled by the eigenvalue.
#
# **Predict first:** for `[[2, 1], [1, 2]]`, compute `A (1, 1)` and `A (1, -1)` by hand. What are the two eigenvalues? Do they add to the trace, 4?

# %%
A_entries = [[2, 1],
             [1, 2]]                    # <- edit me: keep it symmetric, e.g. [[3, 1], [1, 3]] or [[2, 3], [3, 2]]

A_sym = sp.Matrix(A_entries)
for eigenvalue, multiplicity, vectors in A_sym.eigenvects():
    for q in vectors:
        product = A_sym * q
        print(f"eigenvalue {eigenvalue}: eigenvector {list(q)}  A q = {list(product)}  "
              f"equals eigenvalue times q: {product == eigenvalue * q}")
print("trace:", A_sym.trace(), "  determinant:", A_sym.det())

# %% [markdown]
# **What to notice.** Two eigen-directions, perpendicular to each other. The eigenvalues add to the trace and multiply to the determinant. SymPy returns eigenvectors that are not unit length; any nonzero multiple of an eigenvector is an eigenvector. Try `[[2, 3], [3, 2]]`: one eigenvalue is negative, and the larger **size** still decides what power iteration finds.

# %% [markdown]
# ## Step 2: the hand table of power iteration, exact
#
# The cell repeats the lesson's four hand steps with exact fractions: multiply, then the Rayleigh quotient `x.(Ax)/(x.x)`. It keeps the whole-number direction and does not divide by a length, because the Rayleigh quotient and the angle do not depend on length. If x = u/s, its Rayleigh numerator and denominator both contain 1/s², which cancels. The error is measured by the tangent of the angle to the top eigenvector, computed from exact eigen-coordinates.
#
# **Say it aloud:** "rho of x equals x dot A x, over x dot x": the stretch factor of A measured along x.
#
# **Predict first:** from the start (1, 0), the first product is the first column of A. Write the next two directions by hand. By what factor should the tangent shrink per step?

# %%
start = [1, 0]                          # <- edit me: try [1, -1] (no top component), [3, 1], [0, 1]
steps = 5                               # <- edit me

pairs = []                              # (eigenvalue, eigenvector) sorted by size, largest first
for eigenvalue, multiplicity, vectors in A_sym.eigenvects():
    for q in vectors:
        pairs.append((sp.nsimplify(eigenvalue), [sp.nsimplify(v) for v in q]))
pairs.sort(key=lambda pair: -abs(pair[0]))
(top_value, top_vector), (other_value, other_vector) = pairs[0], pairs[1]
print(f"top eigenvalue {top_value} with direction {top_vector}; other eigenvalue {other_value}")
print(f"predicted shrink factor per step: |{other_value}| / |{top_value}| = {abs(other_value) / abs(top_value)}")
print()

x = [sp.Integer(v) for v in start]
print(" k  direction           Rayleigh quotient        tangent to the top direction")
for k in range(steps + 1):
    Ax = matvec(A_entries, x)
    rho = sp.Rational(dot(x, Ax), dot(x, x))
    wanted = dot(top_vector, x) / sp.sqrt(dot(top_vector, top_vector))
    unwanted = dot(other_vector, x) / sp.sqrt(dot(other_vector, other_vector))
    tangent = "undefined (no top component)" if wanted == 0 else sp.nsimplify(sp.Abs(unwanted / wanted))
    print(f"{k:2d}  {str(tuple(x)):<18}  {str(rho):>12} ≈ {float(rho):.6f}   {tangent}")
    x = Ax

# %% [markdown]
# **What to notice.** With the default numbers the directions are (1, 0), (2, 1), (5, 4), (14, 13), (41, 40), (122, 121); the Rayleigh quotients are 2, 14/5, 122/41, 1094/365, 9842/3281; the tangents are 1, 1/3, 1/9, 1/27, 1/81. The tangent is divided by 3, the ratio of the eigenvalues, at every step. Now set `start = [1, -1]`: the direction never changes, the Rayleigh quotient is 1 for ever, and the tangent is undefined. Exact arithmetic cannot create a missing component.

# %% [markdown]
# ## Step 3: the directions as arrows
#
# The cell draws the unit vectors `x_0, x_1, ...` as arrows, with the two eigen-directions as grey lines.
#
# **Say it aloud:** "x sub k plus one equals A x sub k, divided by its norm": multiply, then rescale to length one.
#
# **Predict first:** will any arrow pass beyond the dashed line of the top eigen-direction?

# %%
show(f076.power_directions,
     matrix=tuple(tuple(float(v) for v in row) for row in A_entries),
     start=tuple(float(v) for v in start) if start != [1, -1] else (1.0, 0.0),
     steps=4)                           # <- edit me: more steps crowd the labels near the dashed line

# %% [markdown]
# **What to notice.** The arrows turn toward the dashed line and bunch up against it: each remaining angle is about a third of the one before. For a matrix with a negative top eigenvalue, such as `[[-2, -1], [-1, -2]]`, the arrows flip to the opposite side at every step while the *line* they lie on still converges.

# %% [markdown]
# ## Step 4: the error on a log axis, with the predicted line (a plot you can change)
#
# The cell builds a symmetric 3 by 3 matrix with eigenvalues you choose, runs power iteration in floats, and plots the measured tangent against the bound `t_0 q^k`, where `q` is the ratio of the two largest eigenvalue sizes.
#
# **Say it aloud:** "t sub k is at most t zero times q to the k": under the normal-matrix, strict-gap and nonzero-overlap premises, each new tangent is at most q times the previous one.
#
# **Predict first:** with eigenvalues 5, 3, 1 the ratio is 3/5. With 5, 4.5, 1 it is 0.9. How many steps does each need to shrink the tangent by a factor of 1000? (Use ceil(log(1/1000)/log(q)) for this relative reduction. An absolute target tau instead uses ceil(log(tau/t_0)/log(q)) when t_0 > tau > 0 and 0 < q < 1.)

# %%
eigenvalues = [5.0, 3.0, 1.0]           # <- edit me: try [5.0, 4.5, 1.0], [5.0, -5.0, 1.0] (a tie), [0.5, 0.3, 0.1]
plot_steps = 25                         # <- edit me

Q = np.array([[2, -2, 1],
              [1, 2, 2],
              [2, 1, -2]]) / 3.0        # an orthogonal matrix: its columns are the eigenvectors
A3 = Q @ np.diag(eigenvalues) @ Q.T
order = np.argsort(-np.abs(eigenvalues))
top = Q[:, order[0]]
q_ratio = abs(eigenvalues[order[1]]) / abs(eigenvalues[order[0]])

x = np.array([1.0, 0.0, 0.0])
measured = []
for k in range(plot_steps + 1):
    cos_theta = abs(top @ x)
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta ** 2))
    measured.append(sin_theta / cos_theta)
    y = A3 @ x
    x = y / np.linalg.norm(y)

fig, ax = plt.subplots(figsize=(9, 5.5))
ks = np.arange(plot_steps + 1)
ax.semilogy(ks, measured[0] * q_ratio ** ks, "-", color="#555555", lw=1.8, label=f"bound t_0 q^k with q = {q_ratio:.3g}")
ax.semilogy(ks, measured, "s", color="#D55E00", ms=6, label="measured tangent")
ax.set_xlabel("step k")
ax.set_ylabel("tangent of the angle to the top eigenvector (log scale)")
ax.set_title(f"eigenvalues {eigenvalues}: bound log10-slope {math.log10(q_ratio):.3g}")
ax.grid(True, which="both", color="#dddddd", lw=0.6)
ax.legend()
fig.tight_layout()
path = OUT / "editable_error_plot.png"
fig.savefig(path, dpi=110)
plt.close(fig)
display(Image(filename=str(path)))
print(f"measured shrink factor over the last step: {measured[-1] / measured[-2]:.5f}   upper bound: {q_ratio:.5f}")

# %% [markdown]
# **What to notice.** On a log axis a constant factor per step is a straight line. The measured points start on the bound, fall below it while the smallest eigenvalue's component dies out, then run parallel to it. With `[5.0, 4.5, 1.0]` the line is nearly flat: a ratio of 0.9 needs about 66 steps for a factor of 1000. With the tie `[5.0, -5.0, 1.0]` the ratio is 1 and the tangent tends to a nonzero value; the third mode still decays. A tie removes the strict-gap guarantee. Repeated equal eigenvalues can instead give a limiting line set by the starting projection. With `[0.5, 0.3, 0.1]` every component shrinks, and the picture is the same as for 5, 3, 1: only the ratio matters.

# %% [markdown]
# ## Step 5: compare lines, not vectors
#
# The cell runs power iteration on a matrix whose top eigenvalue is negative. It prints the change between consecutive vectors (which depends on sign) and the distance between projectors (which does not).
#
# **Say it aloud:** "the Frobenius norm of x x transpose minus q q transpose equals root two times sine theta".
#
# **Predict first:** if the top eigenvalue is -3, what happens to the sign of `x_k` at every step? What value does `|x_k - x_(k-1)|` approach?

# %%
A_neg = np.array([[-2.0, -1.0],
                  [-1.0, -2.0]])        # <- edit me: change the signs back to see the difference
q1 = np.array([1.0, 1.0]) / math.sqrt(2.0)
x = np.array([1.0, 0.0])
previous = x
print(" k   x_k                      |x_k - x_(k-1)|   projector error   sqrt(2) sin(theta)")
for k in range(1, 8):
    y = A_neg @ x
    x = y / np.linalg.norm(y)
    cos_theta = abs(q1 @ x)
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta ** 2))
    projector_error = np.linalg.norm(np.outer(x, x) - np.outer(q1, q1))
    print(f"{k:2d}   ({x[0]:+.6f}, {x[1]:+.6f})   {np.linalg.norm(x - previous):.6f}          "
          f"{projector_error:.6f}          {math.sqrt(2.0) * sin_theta:.6f}")
    previous = x

# %% [markdown]
# **What to notice.** The vector flips sign every step, so `|x_k - x_(k-1)|` approaches 2 and a stopping test built on it never passes. The projector error falls by about 3 per step and equals `sqrt(2) sin(theta)` in every row. An error measure for eigenvectors must be blind to sign.

# %% [markdown]
# ## Step 6: a start with no top component, in exact arithmetic and in floats
#
# The cell starts power iteration exactly on the eigenvector of the *smaller* eigenvalue. In exact arithmetic nothing ever changes. With the default float example, rounding introduces a tiny component along the top eigenvector and the iteration eventually amplifies it. The direction and size of rounding errors depend on the operations; this is not a general guarantee.
#
# **Say it aloud:** "c one equals zero": the start contains none of the top eigenvector.
#
# **Predict first:** if rounding plants a component of size about 1e-15 and each step multiplies it by 3, after about how many steps does it reach size 1? (Solve 3^k = 1e15.)

# %%
turn = 0.3                              # <- edit me: the eigenvectors are turned by this many radians; try 0.0 and 1.0

x = [Fraction(1), Fraction(-1)]
for k in range(200):
    x = matvec([[2, 1], [1, 2]], x)
print("exact arithmetic after 200 steps:", [str(v) for v in x], " top component:", x[0] + x[1])

rhos, alongs = f076.missing_component_trace(steps=56, turn=turn)
print("floats:  k   Rayleigh quotient   size of the top component")
for k in range(0, 57, 8):
    print(f"       {k:3d}   {rhos[k]:.6f}            {alongs[k]:.1e}")
show(f076.failure_cases)

# %% [markdown]
# **What to notice.** Exact arithmetic stays on the eigenvalue 1 for ever. With `turn = 0.3` the float run sits at 1.000000 for about 30 steps and then jumps to 3. With `turn = 0.0` the matrix is diagonal, every float operation is exact, no component is ever planted, and the float run stays at 1 as well: rounding is not a reliable repair. Missing components can also remain zero while other entries round: on diag(3, 0.7, 0.2) from (0, 1, 1), every first product entry is zero and normalisation preserves it. Exact amplification ratios do not account for subsequent rounding errors. (The picture always shows the lesson's default, `turn = 0.3`.) The right panel shows the other failure: the occupied modes with eigenvalues 1 and -1 alternate between two lines. A repeated eigenvalue can instead preserve a line.

# %% [markdown]
# ## Step 7: a tie, and a near tie
#
# The cell runs power iteration on `diag(1, second)` from (1, 1)/sqrt(2) and prints the angle of the iterate.
#
# **Say it aloud:** "the moduli tie": two eigenvalues have the same size, so neither component wins.
#
# **Predict first:** for `second = -1.0`, what are the angles at steps 0, 1, 2, 3? For `second = -0.9`, by what factor does the tangent of the angle shrink per step?

# %%
second = -1.0                           # <- edit me: try -0.9, 0.9, -0.99, 1.0

x = np.array([1.0, 1.0]) / math.sqrt(2.0)
D2 = np.diag([1.0, second])
for k in range(7):
    rho = round(float(x @ D2 @ x), 4) + 0.0
    residual = float(np.linalg.norm(D2 @ x - rho * x))
    print(f"k={k}  angle {math.degrees(math.atan2(x[1], x[0])):+7.2f} degrees   Rayleigh quotient {rho:+.4f}   residual {residual:.4f}")
    y = D2 @ x
    x = y / np.linalg.norm(y)

# %% [markdown]
# **What to notice.** With `second = -1.0` the angle alternates +45, -45 for ever, the Rayleigh quotient is 0 (not an eigenvalue), and the residual stays at 1. With `-0.9` the swings shrink by the factor 0.9 per step. With `1.0` the matrix is the identity: every vector is an eigenvector and the residual is 0 from the start.

# %% [markdown]
# ## Step 8: the Rayleigh quotient's error is the square of the direction error
#
# For an orthonormal eigenbasis, x = sum_j c_j q_j and Ax = sum_j lambda_j c_j q_j. Thus x*Ax = sum_i sum_j conjugate(c_i) lambda_j c_j (q_i* q_j). Distinct indices give q_i* q_j = 0; equal indices give 1. The surviving sum is sum_j lambda_j |c_j|². Dividing by x*x = sum_j |c_j|² gives the weighted mean; unit x has weights summing to 1.
#
# The cell prints, with exact fractions, the tangent `t`, `sin^2 = t^2/(1+t^2)`, the eigenvalue error `3 - rho`, and the bound `2 sin^2`, for the running matrix. Then it draws the lesson's picture.
#
# **Say it aloud:** "the absolute value of rho minus lambda one is at most D times sine squared theta".
#
# **Predict first:** if the tangent is 1/9, what is `sin^2`? What is `3 - rho`?

# %%
x = [1, 0]
print(" k   tangent   sin^2      3 - rho    2 sin^2")
for k in range(6):
    Ax = matvec([[2, 1], [1, 2]], x)
    rho = Fraction(dot(x, Ax), dot(x, x))
    t = Fraction(abs(x[0] - x[1]), x[0] + x[1])
    sin2 = t * t / (1 + t * t)
    print(f"{k:2d}   {str(t):>7}   {str(sin2):>8}   {str(3 - rho):>8}   {str(2 * sin2):>8}")
    x = Ax
show(f076.rayleigh_squared, steps=8)

# %% [markdown]
# **What to notice.** The last two columns are identical: with one other eigenvalue the bound is an equality. The direction error falls by 3 per step; the eigenvalue error falls by 9. In the picture the red line approaches twice the steepness of the blue one. The dotted bound 2t² stays strictly above the red error 2t²/(1+t²) for nonzero t; at step 1 their gap is 2/9 - 1/5 = 1/45.

# %% [markdown]
# ## Step 9: inverse iteration with a fixed shift
#
# For equations a y1 + b y2 = p and c y1 + d y2 = r, d times the first minus b times the second gives (ad - bc)y1 = dp - br. Likewise a times the second minus c times the first gives (ad - bc)y2 = ar - cp. Division requires ad - bc nonzero. The cell uses these formulas to solve `(A - sigma I) y = x` exactly at each step and prints the tangent of the solution. It also prints the predicted ratio: distance from the shift to the closest eigenvalue over distance to the other.
#
# **Say it aloud:** "M y equals x, where M is A minus sigma times the identity": find the vector that the shifted matrix sends to x.
#
# **Predict first:** for `sigma = 11/4` the distances to 3 and to 1 are 1/4 and 7/4. What is the ratio? For `sigma = 3/2`, which eigenvalue is closer?

# %%
sigma = Fraction(11, 4)                 # <- edit me: try Fraction(29, 10), Fraction(3, 2), Fraction(5, 4), Fraction(3)


def solve2(M, x):
    """Solve a 2 by 2 system exactly by Cramer's rule."""
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    if det == 0:
        raise ZeroDivisionError("the shifted matrix is singular: the shift is an eigenvalue")
    return [(M[1][1] * x[0] - M[0][1] * x[1]) / det, (-M[1][0] * x[0] + M[0][0] * x[1]) / det]


M = [[2 - sigma, Fraction(1)], [Fraction(1), 2 - sigma]]
distances = sorted([abs(3 - sigma), abs(1 - sigma)])
try:
    x = [Fraction(1), Fraction(0)]
    print("distances from the shift to the eigenvalues:", [str(d) for d in distances],
          " predicted ratio:", distances[0] / distances[1])
    for k in range(1, 5):
        x = solve2(M, x)
        to_top = abs(x[0] - x[1]) / abs(x[0] + x[1])
        print(f"k={k}  tangent to the line through (1, 1): {to_top} ≈ {float(to_top):.3e}")
except ZeroDivisionError as e:
    print(type(e).__name__ + ":", e)

# %% [markdown]
# **What to notice.** With `11/4` the tangents are 1/7, 1/49, 1/343, 1/2401. With `29/10` the ratio is 1/19. With `3/2` the closer eigenvalue is 1, so the iteration converges to the *other* eigenvector and the printed tangent to (1, 1) grows: the shift chooses the target. With `Fraction(3)` the shifted matrix is singular and the solve is refused.

# %% [markdown]
# ## Step 10: what a shift near the eigenvalue does to the solve
#
# The cell moves the shift toward the eigenvalue 3 and prints the condition number `L/d`, the length of the solution, and the direction error of the solution.
#
# **Say it aloud:** "kappa two equals L over d": the largest distance from the shift to an eigenvalue over the smallest.
#
# **Predict first:** the condition number grows like 2/gap. Does the direction of the solution get worse or better as the gap shrinks?

# %%
gaps = [1e-1, 1e-4, 1e-8, 1e-12]        # <- edit me: try adding 1e-16
A_np = np.array([[2.0, 1.0], [1.0, 2.0]])
print("gap        L/d          np.linalg.cond   length of y   tangent of y")
for gap in gaps:
    M_np = A_np - (3.0 - gap) * np.eye(2)
    try:
        y = np.linalg.solve(M_np, np.array([1.0, 0.0]))
    except np.linalg.LinAlgError as e:      # a gap below about 2e-16 rounds 3.0 - gap to 3.0 exactly
        print(f"{gap:.0e}    3.0 - gap == 3.0 in floats: {3.0 - gap == 3.0};  {type(e).__name__}: {e}")
        continue
    print(f"{gap:.0e}    {abs(1.0 - (3.0 - gap)) / gap:.3e}    {np.linalg.cond(M_np):.3e}        "
          f"{np.linalg.norm(y):.3e}     {abs(y[0] - y[1]) / abs(y[0] + y[1]):.1e}")

# %% [markdown]
# **What to notice.** The condition number and the length of the solution grow without bound, and the direction of the solution gets *better*. This example improves the direction, but a large condition number remains a worst-case sensitivity warning: the solve magnifies everything most along the wanted eigenvector. If you add a gap of `1e-16`, the float `3.0 - 1e-16` is exactly `3.0` (floats just below 3 are about `4.4e-16` apart), the shifted matrix is exactly singular, and the solve raises `LinAlgError`; the `try`/`except` prints that instead of stopping the notebook. This is the hazard of the lesson's Idea 5. A failed solve after a failed residual gate must remain unresolved; the singular shift does not accept the current eigenvector.

# %% [markdown]
# ## Step 11: Rayleigh quotient iteration, exact
#
# A fixed shifted matrix M can be factored once as M = QR. Then My = x becomes QRy = x; multiplying by Q* gives Ry = Q*x because Q*Q = I. Solve this triangular system from its last row upward. The factors stay fixed when only x changes. If RQI changes the shift, it changes M, so the old Q and R cannot be reused unchanged.
#
# The cell uses the current Rayleigh quotient as the shift, solves, and repeats, with exact fractions.
#
# **Say it aloud:** "A minus rho k times the identity, times y, equals x k": an inverse-iteration step whose shift is the current eigenvalue estimate.
#
# **Predict first:** the start (3, 1) has tangent 1/2. If each step cubes the tangent, what are the next three tangents? What happens from the start (1, 0), whose tangent is 1?

# %%
rqi_start = [3, 1]                      # <- edit me: try [2, 1], [5, 1], [1, 0] (a cycle), [1, 1] (already exact)

x = [Fraction(v) for v in rqi_start]
for k in range(5):
    Ax = matvec([[2, 1], [1, 2]], x)
    rho = dot(x, Ax) / dot(x, x)
    residual = [Ax[0] - rho * x[0], Ax[1] - rho * x[1]]
    t = abs(x[0] - x[1]) / abs(x[0] + x[1]) if x[0] + x[1] != 0 else None
    print(f"k={k}  rho = {float(rho):.15f}  tangent = {t if t is None or t.denominator < 10**12 else f'{float(t):.3e}'}")
    if residual == [0, 0]:
        print("     the residual is exactly zero: an eigenpair; stop before solving a singular system")
        break
    x = solve2([[2 - rho, Fraction(1)], [Fraction(1), 2 - rho]], x)

# %% [markdown]
# **What to notice.** From (3, 1): 1/2, 1/8, 1/512, 1/134217728, then about 4e-25. Each tangent is the cube of the one before. From (1, 0) the tangent stays 1 and the shift stays 2 for ever: the start is outside the neighbourhood of the theorem. From (1, 1) the residual is zero at once and no solve is requested.

# %% [markdown]
# ## Step 12: the three methods on one plot
#
# The cell draws error against step for power iteration, inverse iteration with your fixed shift, and Rayleigh quotient iteration, from your start, in exact arithmetic.
#
# **Say it aloud:** "linear convergence is a straight line on a log axis; cubic convergence curves downward".
#
# **Predict first:** which of the three curves will cross the level 1e-16 first? After how many steps?

# %%
show(f076.three_methods,
     start=(3, 1),                      # <- edit me: (2, 1), (5, 1), (10, 9)
     shift=Fraction(11, 4),             # <- edit me: Fraction(29, 10) is closer to 3; Fraction(5, 2) is farther
     steps=8)

# %% [markdown]
# **What to notice.** Two straight lines (factor 1/3 and factor 1/7 per step with the default shift) and one curve. The exact-fraction curve passes below the machine-epsilon reference. That line marks spacing near 1, not a universal floor on direction error; a float run can land on an exact eigenline.

# %% [markdown]
# ## Step 13: the top Hessian eigenvalue from Hessian-vector products (NumPy only)
#
# The lesson does this with PyTorch on a tiny network. Here the same idea is done with NumPy on logistic regression. For a binary label y and score z = x·w, the observed-label probability is p^y (1-p)^(1-y). Its negative log is -y log(p) - (1-y) log(1-p). Since p = exp(z)/(1+exp(z)) and 1-p = 1/(1+exp(z)), the logarithms are z-log(1+exp(z)) and -log(1+exp(z)). Substitution gives -yz + [y+(1-y)]log(1+exp(z)), so the loss is ell = log(1 + exp(z)) - yz. Its first derivative in z is p - y and its second is p(1 - p), with p = 1/(1 + exp(-z)). The chain rule gives p(1 - p) x x transpose for one observation. Averaging gives the Hessian `H = X^T D X / n` with `D = diag(p_i (1 - p_i))`. The product `H v` is computed as `X^T (D (X v)) / n`; the matrix `H` is built only afterwards, to check the answer.
#
# **Say it aloud:** "H v without H": the Hessian is used only through its action on a vector.
#
# **Predict first:** the feature scales are 3, 2, 1, 0.5, 0.2. Which feature direction will dominate the top eigenvector? Will 10 products be enough for four correct digits of the eigenvalue?

# %%
n, d = 200, 5                           # <- edit me
scales = np.array([3.0, 2.0, 1.0, 0.5, 0.2])     # <- edit me: try [3.0, 2.9, 1.0, 0.5, 0.2] (a small gap)

rng = np.random.default_rng(1)
X = rng.standard_normal((n, d)) * scales
w = rng.standard_normal(d) * 0.1
p = 1.0 / (1.0 + np.exp(-(X @ w)))
weights = p * (1.0 - p)


def hessian_vector_product(v):
    return X.T @ (weights * (X @ v)) / n


v = rng.standard_normal(d)
v = v / np.linalg.norm(v)
estimates = []
for k in range(1, 31):
    Hv = hessian_vector_product(v)
    rho = float(v @ Hv)
    estimates.append(rho)
    if k in (1, 2, 5, 10, 20, 30):
        print(f"product {k:2d}: Rayleigh quotient {rho:.8f}   residual norm {np.linalg.norm(Hv - rho * v):.1e}")
    v = Hv / np.linalg.norm(Hv)

full = np.linalg.eigvalsh(X.T @ (weights[:, None] * X) / n)
print("largest eigenvalues of the full Hessian:", np.round(full[::-1][:3], 6))
print(f"ratio of the two largest: {full[-2] / full[-1]:.4f}    strict contraction bound for the quadratic model with H fixed at w, 2/lambda_max: {2 / full[-1]:.4f}")

# %% [markdown]
# **What to notice.** With the default scales the estimate has eight correct digits after 20 products, and the residual falls by about the printed ratio per product. With the scales `[3.0, 2.9, 1.0, 0.5, 0.2]` the ratio of the two largest eigenvalues rises from about 0.32 to about 0.67, and the residual after 30 products is about `7e-06` instead of `1e-14`: a smaller gap, slower convergence. The exact Rayleigh quotient never exceeds the true top eigenvalue, because it is a weighted mean of the eigenvalues. The printed contraction bound holds for a quadratic model with this H(w) fixed. Logistic loss is not quadratic: changing w changes the probabilities and the Hessian, so this local measurement supplies no global contraction bound.

# %% [markdown]
# ## Step 14: the top eigenvalue caps the learning rate
#
# The cell runs gradient descent on `f(w) = 1/2 w^T H w` with `H = [[2, 1], [1, 2]]` at several multiples of `2/lambda_max = 2/3`.
#
# **Say it aloud:** "zero less than eta times lambda less than two, for every eigenvalue": the contraction rule for a positive-definite quadratic. A zero mode stays fixed and a negative mode expands at every positive step.
#
# **Predict first:** at 0.9 of the cap, the top coordinate is multiplied by `1 - 3 * 0.6 = -0.8` each step. What is the multiplier at 1.05 of the cap? Does the loss fall or grow?

# %%
show(f076.lr_stability,
     factors=(0.9, 1.0, 1.05),          # <- edit me: up to four factors, e.g. (0.5, 0.9, 1.0, 1.2)
     steps=40)

# %% [markdown]
# **What to notice.** Below the cap the loss falls in a straight line on the log axis; at the cap it stalls (the top coordinate flips sign for ever); above the cap it grows. For this positive-definite quadratic the top Hessian eigenvalue decides. This whole-space contraction conclusion does not apply to the lesson's indefinite neural Hessian.

# %% [markdown]
# ## Try it 1
#
# For `A = [[3, 1], [1, 3]]` and the start (1, 0): predict the eigenvalues, the shrink factor, and the tangent after 10 steps. Then check.

# %%
# Worked answer 1
x = [1, 0]
for k in range(11):
    if k in (0, 1, 2, 10):
        Ax = matvec([[3, 1], [1, 3]], x)
        print(f"k={k:2d}  Rayleigh quotient {Fraction(dot(x, Ax), dot(x, x))}  tangent {Fraction(abs(x[0] - x[1]), x[0] + x[1])}")
    x = matvec([[3, 1], [1, 3]], x)

# %% [markdown]
# **Answer 1.** Eigenvalues 4 (direction (1, 1)) and 2 (direction (1, -1)). The shrink factor is 2/4 = 1/2, so the tangents are 1, 1/2, 1/4, ..., and after 10 steps 1/1024.

# %% [markdown]
# ## Try it 2
#
# Find a nonzero start for which exact power iteration on `[[2, 1], [1, 2]]` converges at once to an eigenpair that is *not* the top one. Show the residual is zero.

# %%
# Worked answer 2
x = [Fraction(1), Fraction(-1)]
Ax = matvec([[2, 1], [1, 2]], x)
rho = dot(x, Ax) / dot(x, x)
print("A x =", [str(v) for v in Ax], " Rayleigh quotient:", rho)
print("residual A x - rho x:", [str(a - rho * b) for a, b in zip(Ax, x)])

# %% [markdown]
# **Answer 2.** Any multiple of (1, -1). It is the eigenvector for eigenvalue 1, so the residual is exactly zero and the iteration never moves. A zero residual certifies an eigenpair, not the top eigenpair. Even nonzero top overlap is insufficient at a finite stop: on diag(3, 1), the unit vector along (1e-12, 1) has quotient near 1 and residual about 2e-12, below a gate of 1e-10. Random starts and repeated agreement do not certify which eigenvalue a finite stop returned.

# %% [markdown]
# ## Try it 3
#
# Choose a shift `sigma` between 1 and 3 so that inverse iteration on `[[2, 1], [1, 2]]` toward the eigenvalue 3 has ratio exactly 1/19. Check by running two steps.

# %%
# Worked answer 3: (3 - sigma) / (sigma - 1) = 1/19  gives  57 - 19 sigma = sigma - 1,  so sigma = 58/20 = 29/10
sigma3 = Fraction(29, 10)
x = [Fraction(1), Fraction(0)]
for k in range(1, 3):
    x = solve2([[2 - sigma3, Fraction(1)], [Fraction(1), 2 - sigma3]], x)
    print(f"k={k}  tangent {abs(x[0] - x[1]) / abs(x[0] + x[1])}")

# %% [markdown]
# **Answer 3.** `sigma = 29/10`. The distances are 1/10 and 19/10, and the tangents are 1/19 and 1/361.

# %% [markdown]
# ## Try it 4
#
# Estimate the spectral norm (largest singular value) of a random 5 by 3 matrix `W` with power iteration that uses only products with `W` and `W.T`. Compare with `np.linalg.svd`.

# %%
# Worked answer 4
rng4 = np.random.default_rng(4)
W = rng4.standard_normal((5, 3))
v = rng4.standard_normal(3)
v = v / np.linalg.norm(v)
for k in range(60):
    u = W @ v
    u = u / np.linalg.norm(u)
    v = W.T @ u
    sigma_estimate = np.linalg.norm(v)
    v = v / sigma_estimate
print(f"power iteration: {sigma_estimate:.8f}")
print("np.linalg.svd:  ", np.round(np.linalg.svd(W, compute_uv=False), 8))

# %% [markdown]
# **Answer 4.** The two products `W @ v` and `W.T @ u` together are one multiplication by `W^T W`, whose eigenvalues are the squared singular values. The estimate equals the first singular value; the speed is set by `(sigma_2 / sigma_1)^2`.

# %% [markdown]
# ## Try it 5
#
# With products only (no solve), find the *smallest* eigenvalue of the symmetric matrix `S = [[4, 1, 0], [1, 2, 1], [0, 1, -1]]`. Hint: first find the eigenvalue of largest size, `s`; then run power iteration on `S - s I`.

# %%
# Worked answer 5
S = np.array([[4.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, -1.0]])


def top_by_power(matrix, steps=400):
    x = np.ones(matrix.shape[0]) / math.sqrt(matrix.shape[0])
    for k in range(steps):
        y = matrix @ x
        x = y / np.linalg.norm(y)
    return float(x @ matrix @ x)


s = top_by_power(S)
shifted_top = top_by_power(S - s * np.eye(3))
print(f"largest in size: {s:.6f}")
print(f"largest in size of S - s I: {shifted_top:.6f}   so the other end of the spectrum is {shifted_top + s:.6f}")
print("np.linalg.eigvalsh:", np.round(np.linalg.eigvalsh(S), 6))

# %% [markdown]
# **Answer 5.** The eigenvalues of `S - s I` are `lambda_j - s`. With `s` equal to the largest eigenvalue they are all zero or negative, and the one of largest size belongs to the smallest `lambda_j`. Adding `s` back gives the smallest eigenvalue. Two power iterations give both ends of the spectrum.

# %%
TMP.cleanup()
print("temporary folder removed")
