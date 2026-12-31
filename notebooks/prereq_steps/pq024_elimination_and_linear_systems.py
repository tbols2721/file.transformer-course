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
# # Workbench for prereq lesson 024: elimination, linear systems and inverses
#
# Companion to [lesson 024](../../prereq/lessons/03_linear_algebra/024_elimination_and_linear_systems.md). It follows the lesson's order: a system as `Ax = b` and as an augmented matrix, the three row operations, elimination and back substitution one operation at a time, echelon forms, free variables and the three outcomes, the inverse by reducing `[A | I]`, singular matrices, and what changes in floating point.
#
# **How to use each step.** Before each code cell there is a description of what the cell does, a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the system that is eliminated, the two lines that are drawn, the matrix that is inverted, the right-hand side of the singular system, the small pivot, and the diagonal entry of the sensitive system.
#
# **Run time:** a few seconds. Nothing is written to disk. Only the standard library, NumPy and Matplotlib are used. All elimination is done with exact fractions unless a cell says "floats".

# %% [markdown]
# ## Step 0: set up
#
# The cell imports what is needed, loads the lesson's figure script `code/prereq_steps/figures/f024.py` by its path, and defines three small helpers used throughout: `show` prints an augmented matrix, `to_fractions` converts a table of numbers to exact fractions, and `display_figure` shows a figure made by the figure script. The script normally draws to files; the line `f024._plt = lambda: plt` makes it draw inside the notebook instead.
#
# **Say it aloud:** "from fractions import Fraction" is "load the exact-fraction type".
#
# **Predict first:** how many figures does the lesson have? The cell prints their names.

# %%
import importlib.util
from fractions import Fraction
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display

spec = importlib.util.spec_from_file_location("f024", Path("../../code/prereq_steps/figures/f024.py"))
f024 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f024)
f024._plt = lambda: plt      # draw in this notebook instead of switching to the file-only backend
# %matplotlib inline


def display_figure(fig):
    display(fig)
    plt.close(fig)


def to_fractions(rows):
    return [[Fraction(v) for v in row] for row in rows]


def show(label, M, split=None):
    """Print an augmented matrix; `split` is the number of columns before the bar (default: all but the last)."""
    split = len(M[0]) - 1 if split is None else split
    print(label)
    for row in M:
        print("   [" + " ".join(f"{str(v):>5}" for v in row[:split]) + " |" + " ".join(f"{str(v):>5}" for v in row[split:]) + " ]")


print([name for name, _ in f024.FIGURES])

# %% [markdown]
# **What to notice.** Six figure names. The helpers do no mathematics; they only convert and print.

# %% [markdown]
# ## Step 1: a system is `Ax = b`; a solution satisfies every row
#
# The cell stores the lesson's system, builds the augmented matrix, and tests two candidate vectors equation by equation.
#
# **Say it aloud:** "A x equals b: which input x does A send to b?"
#
# **Predict first:** the candidate (3, 1, 2) satisfies the first equation. Does it satisfy the second and the third?

# %%
A = [[1, 1, 1],
     [2, 3, 1],
     [1, -1, 2]]          # <- edit me
b = [6, 11, 5]            # <- edit me
candidates = [[1, 2, 3], [3, 1, 2]]   # <- edit me

augmented = [A[i] + [b[i]] for i in range(len(A))]
show("augmented matrix [A | b]", augmented)
for x in candidates:
    outputs = [sum(A[i][j] * x[j] for j in range(len(x))) for i in range(len(A))]
    print("candidate", x, "-> A x =", outputs, " each equation:", [outputs[i] == b[i] for i in range(len(b))])

# %% [markdown]
# **What to notice.** (1, 2, 3) makes all three rows true. (3, 1, 2) makes two rows true and the third false, so it is not a solution. The bar in the augmented matrix separates coefficients from right-hand sides; the last column is not an unknown.

# %% [markdown]
# ## Step 2: the three row operations, each with its inverse
#
# The cell defines the three operations as functions that return a new matrix, applies each to a small system, checks that the known solution survives, and undoes each operation.
#
# **Say it aloud:** "replace row two by row two minus three times row one."
#
# **Predict first:** after `R2 <- R2 - 3 R1` on `[1 2 | 4], [3 1 | 7]`, what is the new row 2? Which operation undoes it?

# %%
def swap(M, i, j):
    new = [row[:] for row in M]
    new[i], new[j] = new[j], new[i]
    return new


def scale(M, i, c):
    if c == 0:
        raise ValueError("a row may not be multiplied by zero")
    new = [row[:] for row in M]
    new[i] = [c * v for v in M[i]]
    return new


def replace(M, i, c, j):
    """R_i <- R_i + c R_j (rows counted from zero)."""
    new = [row[:] for row in M]
    new[i] = [M[i][k] + c * M[j][k] for k in range(len(M[i]))]
    return new


def solves(M, x):
    return all(sum(row[k] * x[k] for k in range(len(x))) == row[-1] for row in M)


small = to_fractions([(1, 2, 4), (3, 1, 7)])
solution = [2, 1]
multiple = -3             # <- edit me: the c in R2 <- R2 + c R1
after = replace(small, 1, multiple, 0)
show(f"after R2 <- R2 + ({multiple}) R1", after)
print("solution kept:", solves(after, solution), "  undone exactly:", replace(after, 1, -multiple, 0) == small)
print("swap undone by swap:", swap(swap(small, 0, 1), 0, 1) == small,
      "  scale by 2 undone by 1/2:", scale(scale(small, 0, 2), 0, Fraction(1, 2)) == small)
display_figure(f024.fig_row_picture())

# %% [markdown]
# **What to notice.** The new row 2 is `[0 -5 | -5]`; adding 3 times row 1 restores it. Every operation has an inverse of the same kind, which is why the solution set cannot change. In the picture the two lines turn from panel to panel and the star at (2, 1) never moves. Try `multiple = -1`: the solution is still kept, although no zero is produced. Any multiple is safe; the multiple −3 is the useful one.

# %% [markdown]
# ## Step 3: elimination and back substitution, every operation printed
#
# The cell runs Gaussian elimination with exact fractions on a square system, swapping when a pivot position holds zero, printing the matrix after each operation, then back-substitutes and checks the answer in the original equations.
#
# **Say it aloud:** "multiplier equals entry to remove divided by pivot; row becomes row minus multiplier times pivot row."
#
# **Predict first:** for the lesson's system, the three multipliers, in order.

# %%
system = [(1, 1, 1, 6),
          (2, 3, 1, 11),
          (1, -1, 2, 5)]      # <- edit me: try [(0, 2, 1, 7), (1, 1, 1, 6), (2, 1, -1, 1)], which needs a swap


def eliminate(rows, verbose=True):
    M = to_fractions(rows)
    n = len(M)
    if verbose:
        show("start", M)
    for col in range(n):
        candidates = [r for r in range(col, n) if M[r][col] != 0]
        if not candidates:
            raise ValueError(f"no pivot available in column {col + 1}")
        if candidates[0] != col:
            M[col], M[candidates[0]] = M[candidates[0]], M[col]
            if verbose:
                show(f"R{col + 1} <-> R{candidates[0] + 1}   (the pivot position held 0)", M)
        for r in range(col + 1, n):
            multiplier = M[r][col] / M[col][col]
            if multiplier != 0:
                M[r] = [M[r][k] - multiplier * M[col][k] for k in range(n + 1)]
                if verbose:
                    show(f"R{r + 1} <- R{r + 1} - ({multiplier}) R{col + 1}", M)
    return M


def back_substitute(M, verbose=True):
    n = len(M)
    x = [Fraction(0)] * n
    for i in range(n - 1, -1, -1):
        known = sum(M[i][k] * x[k] for k in range(i + 1, n))
        x[i] = (M[i][n] - known) / M[i][i]
        if verbose:
            print(f"row {i + 1}: ({M[i][n]} - {known}) / {M[i][i]} = {x[i]}")
    return x


echelon = eliminate(system)
x = back_substitute(echelon)
print("solution:", [str(v) for v in x])
print("checks in the original equations:", [sum(row[k] * x[k] for k in range(len(x))) == row[-1] for row in system])
display_figure(f024.fig_elimination_steps())

# %% [markdown]
# **What to notice.** The multipliers are 2, 1 and −2; subtracting −2 times a row is adding twice the row. Zeros appear below the pivots one column at a time, and the right-hand side changes with its row. Back substitution starts from the last row. The final check tests the candidate in every original row. Passing confirms this candidate; it does not certify every elimination step or prove that no other solutions were lost or gained. The figure shows the same four matrices for the lesson's system.

# %% [markdown]
# ## Step 4: reduced echelon form, pivots, and the outcome
#
# The cell reduces the coefficient columns, reports their pivot columns, and classifies the system: no solution, one solution, or infinitely many. For a consistent system the result is reduced row echelon form; an inconsistent system may still need reduction in the augmented column.
#
# **Say it aloud:** "a row of zeros with a nonzero right-hand side says zero equals one: no solution. A coefficient column without a pivot gives a free variable."
#
# **Predict first:** the outcome for each of the four systems in the cell.

# %%
def reduce_coefficients(rows):
    """Reduce coefficient columns; the augmented column may remain unreduced if inconsistent."""
    M = to_fractions(rows)
    n_rows, n_cols = len(M), len(M[0])
    pivot_columns, r = [], 0
    for c in range(n_cols - 1):
        candidates = [i for i in range(r, n_rows) if M[i][c] != 0]
        if not candidates:
            continue
        M[r], M[candidates[0]] = M[candidates[0]], M[r]
        M[r] = [v / M[r][c] for v in M[r]]
        for i in range(n_rows):
            if i != r and M[i][c] != 0:
                factor = M[i][c]
                M[i] = [M[i][k] - factor * M[r][k] for k in range(n_cols)]
        pivot_columns.append(c)
        r += 1
        if r == n_rows:
            break
    return M, pivot_columns


def classify(rows):
    M, pivot_columns = reduce_coefficients(rows)
    n = len(rows[0]) - 1
    if any(all(v == 0 for v in row[:-1]) and row[-1] != 0 for row in M):
        return M, "no solution (a row says 0 = nonzero)"
    free = [c + 1 for c in range(n) if c not in pivot_columns]
    if not free:
        return M, "exactly one solution"
    return M, f"infinitely many solutions; free columns {free}"


examples = {
    "x+2y-z=3, 2x+4y-2z=6": [(1, 2, -1, 3), (2, 4, -2, 6)],
    "x+2y-z=3, 2x+4y-2z=7": [(1, 2, -1, 3), (2, 4, -2, 7)],
    "x+y=3, 2x-y=0, 3x=3": [(1, 1, 3), (2, -1, 0), (3, 0, 3)],
    "your own": [(1, 1, 2), (2, 2, 4)],          # <- edit me
}
for name, rows in examples.items():
    M, verdict = classify(rows)
    show(f"{name}  ->  {verdict}", M)
display_figure(f024.fig_echelon())
display_figure(f024.fig_three_outcomes())

# %% [markdown]
# **What to notice.** Two equations in three unknowns gave "infinitely many" once and "no solution" once; three equations in two unknowns gave "exactly one". The count of equations does not decide the outcome; the coefficient pivots and the contradictory-row check do. The inconsistent result is not full reduced row echelon form: `[1 2 -1 | 3]` remains above `[0 0 0 | 1]`. Subtracting three times row 2 from row 1 would give `[1 2 -1 | 0]`, without changing the verdict. In the staircase figure the columns under a wide step have no pivot. In the three-outcomes figure the middle and right panels share a coefficient matrix and differ only in the right-hand side.

# %% [markdown]
# ## Step 5: a plot you can change: two lines and their common points
#
# The cell draws the two lines `a1 x + b1 y = c1` and `a2 x + b2 y = c2` and reports the outcome found by the routine of step 4. This plot is not one of the lesson's figures.
#
# **Say it aloud:** "a linear equation with a nonzero variable coefficient is a line; a solution must satisfy both equations."
#
# **Predict first:** with the numbers given, where do the lines cross? Then change `c2` so that the system has no solution, and predict the picture.

# %%
a1, b1, c1 = 1, 2, 4      # <- edit me: first line  a1 x + b1 y = c1
a2, b2, c2 = 3, 1, 7      # <- edit me: second line; try (2, 4, 8) and (2, 4, 9)

M, verdict = classify([(a1, b1, c1), (a2, b2, c2)])
fig, ax = plt.subplots(figsize=(6, 6))
lo, hi = -2.0, 6.0
for (a, bb, c), style, colour, label in (((a1, b1, c1), "-", "#0072B2", "row 1"), ((a2, b2, c2), "--", "#D55E00", "row 2")):
    if bb != 0:
        xs = np.array([lo, hi])
        ax.plot(xs, (c - a * xs) / bb, linestyle=style, color=colour, linewidth=2.2, label=f"{label}: {a}x + {bb}y = {c}")
    elif a != 0:
        ax.plot([c / a, c / a], [lo, hi], linestyle=style, color=colour, linewidth=2.2, label=f"{label}: {a}x = {c}")
if verdict == "exactly one solution":
    px, py = M[0][-1], M[1][-1]
    ax.plot([float(px)], [float(py)], marker="*", color="black", markersize=16, linestyle="none", label=f"solution ({px}, {py})")
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_aspect("equal")
ax.grid(True, color="#e6e6e6")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Two equations, two unknowns: " + verdict, fontsize=10)
ax.legend(loc="upper right", fontsize=9)
plt.show()
show("coefficient columns reduced", M)

# %% [markdown]
# **What to notice.** The star is at (2, 1) and the result reads `x = 2`, `y = 1`. If both variable coefficients of a row are zero, that equation describes the whole plane when its right-hand side is zero, and no points otherwise. The plot draws no line for such a row; read the classification to see its effect. With the second line `2x + 4y = 8` the two lines coincide and the result has a row `[0 0 | 0]`; with `2x + 4y = 9` they are parallel and the result has a row `[0 0 | 1]`.

# %% [markdown]
# ## Step 6: the inverse by reducing `[A | I]`
#
# The cell reduces a square matrix next to the identity, printing each operation, takes the right block as the candidate inverse, and verifies both products.
#
# **Say it aloud:** "A inverse times A equals the identity, and A times A inverse equals the identity."
#
# **Predict first:** for `[[1, 2], [3, 7]]`, the two operations and the inverse.

# %%
A_inv_demo = [[1, 2],
              [3, 7]]      # <- edit me: try [[2, 1], [5, 3]] or the singular [[1, 2], [2, 4]]


def inverse(A, verbose=True):
    n = len(A)
    M = [[Fraction(v) for v in A[i]] + [Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    if verbose:
        show("[A | I]", M, n)
    for col in range(n):
        candidates = [r for r in range(col, n) if M[r][col] != 0]
        if not candidates:
            raise ValueError(f"no pivot in column {col + 1}: the matrix is singular")
        if candidates[0] != col:
            M[col], M[candidates[0]] = M[candidates[0]], M[col]
            if verbose:
                show(f"R{col + 1} <-> R{candidates[0] + 1}", M, n)
        pivot = M[col][col]
        if pivot != 1:
            M[col] = [v / pivot for v in M[col]]
            if verbose:
                show(f"R{col + 1} <- (1/({pivot})) R{col + 1}", M, n)
        for r in range(n):
            if r != col and M[r][col] != 0:
                factor = M[r][col]
                M[r] = [M[r][k] - factor * M[col][k] for k in range(2 * n)]
                if verbose:
                    show(f"R{r + 1} <- R{r + 1} - ({factor}) R{col + 1}", M, n)
    return [row[n:] for row in M]


def matmul(P, Q):
    return [[sum(P[i][j] * Q[j][k] for j in range(len(Q))) for k in range(len(Q[0]))] for i in range(len(P))]


try:
    B = inverse(A_inv_demo)
    print("inverse:", [[str(v) for v in row] for row in B])
    print("A B:", [[str(v) for v in row] for row in matmul(A_inv_demo, B)], "  B A:", [[str(v) for v in row] for row in matmul(B, A_inv_demo)])
except ValueError as e:
    print("ValueError:", e)

# %% [markdown]
# **What to notice.** Two operations, `R2 <- R2 - 3 R1` and `R1 <- R1 - 2 R2`, turn the left block into the identity and the right block into `[[7, -2], [-3, 1]]`. Both products are the identity. Each column of the inverse is the solution of `A x = e_j`: the reduction solves those systems at the same time. With the singular matrix the routine stops: column 2 has no pivot.

# %% [markdown]
# ## Step 7: a singular matrix: two inputs, one output
#
# The cell takes the singular matrix `[[1, 2], [2, 4]]`, shows a nonzero vector that it sends to zero, shows two different inputs with the same output, classifies the system for a right-hand side you choose, and draws the lesson's figure.
#
# **Say it aloud:** "A v equals zero for a nonzero v, so x and x plus v have the same output."
#
# **Predict first:** for which right-hand sides `(b1, b2)` does `x + 2y = b1`, `2x + 4y = b2` have a solution?

# %%
S = [[1, 2],
     [2, 4]]
v = [-2, 1]
x0 = [1, 1]
rhs = [3, 6]              # <- edit me: try [3, 7]


def apply(M, x):
    return [sum(M[i][j] * x[j] for j in range(len(x))) for i in range(len(M))]


print("S v =", apply(S, v))
print("S x =", apply(S, x0), "   S (x + v) =", apply(S, [x0[0] + v[0], x0[1] + v[1]]))
M, verdict = classify([S[0] + [rhs[0]], S[1] + [rhs[1]]])
show(f"right-hand side {rhs}: {verdict}", M)
try:
    np.linalg.inv(np.array(S, dtype=float))
except np.linalg.LinAlgError as e:
    print("np.linalg.inv:", type(e).__name__, "-", e)
display_figure(f024.fig_invertible_vs_singular())

# %% [markdown]
# **What to notice.** `S v` is the zero vector, and the inputs (1, 1) and (−1, 2) both give (3, 6). The system has solutions only when `b2 = 2 b1`, and then it has infinitely many; otherwise none. It never has exactly one. In the figure the singular matrix puts all 25 points on one line; the invertible one keeps them apart.

# %% [markdown]
# ## Step 8: floats: a small pivot, and why library solvers swap rows
#
# The cell solves `eps x + y = 1`, `x + y = 2` in floating point twice: with the rows as given (tiny pivot) and with the rows swapped. Then it calls `np.linalg.solve`.
#
# **Say it aloud:** "partial pivoting: among the rows at or below the pivot position, put the one whose entry in this column is largest in absolute value into the pivot position."
#
# **Predict first:** the true solution is very close to (1, 1). What does the tiny pivot do to x?

# %%
eps = 1e-20               # <- edit me: try 1e-5, 1e-10, 1e-15, 1e-17


def solve_2x2_floats(rows):
    (a, b_, p), (c, d, q) = rows
    multiplier = c / a
    y = (q - multiplier * p) / (d - multiplier * b_)
    return (p - b_ * y) / a, y, multiplier


for label, rows in (("rows as given ", [(eps, 1.0, 1.0), (1.0, 1.0, 2.0)]), ("rows swapped  ", [(1.0, 1.0, 2.0), (eps, 1.0, 1.0)])):
    x_, y_, multiplier = solve_2x2_floats(rows)
    print(f"{label}: multiplier {multiplier:g}  ->  x = {x_}, y = {y_}")
print("np.linalg.solve:", np.linalg.solve(np.array([[eps, 1.0], [1.0, 1.0]]), np.array([1.0, 2.0])).tolist())

# %% [markdown]
# **What to notice.** With the tiny pivot the multiplier is 10²⁰ and the computed x is 0.0, which is wrong. With the rows swapped the multiplier is 10⁻²⁰ and the answer is (1.0, 1.0). `np.linalg.solve` gets the right answer from the badly ordered rows because it swaps rows itself. Try `eps = 1e-5`: both orders are then nearly right; the damage grows as the pivot shrinks.

# %% [markdown]
# ## Step 9: sensitivity, residual and error
#
# The cell uses the diagonal system `x1 = b1`, `d x2 = b2` with exact fractions: it changes `b2` slightly and measures the change in the solution; then it takes a wrong candidate and compares its residual with its error. The lesson's figure follows.
#
# **Say it aloud:** "the residual is A x hat minus b; the error is x hat minus x."
#
# **Predict first:** with `d = 1/1000`, by how much does `x2` change when `b2` changes by 1/1000?

# %%
d = Fraction(1, 1000)     # <- edit me: try Fraction(1, 10) or Fraction(1, 10**6)
change = Fraction(1, 1000)

b_vec = [Fraction(1), Fraction(1)]
x_true = [b_vec[0], b_vec[1] / d]
x_changed = [b_vec[0], (b_vec[1] + change) / d]
print("solution:", [str(t) for t in x_true], "  after changing b2 by", change, ":", [str(t) for t in x_changed])
print("amplification:", (x_changed[1] - x_true[1]) / change)
candidate = [x_true[0], x_true[1] + 1]
residual = [candidate[0] - b_vec[0], d * candidate[1] - b_vec[1]]
print("candidate off by 1 in x2: residual", [str(t) for t in residual], "  error", [str(candidate[i] - x_true[i]) for i in range(2)])
print("condition number from NumPy:", round(float(np.linalg.cond(np.diag([1.0, float(d)]))), 6))
display_figure(f024.fig_sensitivity(float(d), float(change)))

# %% [markdown]
# **What to notice.** The amplification is 1/d: 1000 for d = 1/1000. A candidate that is wrong by a whole unit has a residual of only d. The condition number reported by NumPy, 1000 for d = 1/1000, measures something related but different: it bounds the *relative* amplification (relative change in x divided by relative change in b). It equals the absolute amplification here only because, for d at most 1, this diagonal matrix stretches no vector by more than 1. For b = (1, 1) the relative amplification of this change is only about 1.414; for b = (1, 0) it reaches 1000 (the lesson's snippet 024-16 measures both). In the figure both panels use the same scale: the changes to b are an invisible dot, the changes to x a tall thin curve.

# %% [markdown]
# ## Step 10: the lesson's calculator program
#
# The cell runs the lesson's own program unchanged, then its boundary check: the second equation replaced by twice the first.
#
# **Say it aloud:** "r two becomes the list, for j from zero to three, of r two at j minus two times r one at j."
#
# **Predict first:** the five printed lines of the program. Then: what goes wrong in the boundary check, and at which line?

# %%
r1 = [Fraction(value) for value in (1, 1, 1, 6)]
r2 = [Fraction(value) for value in (2, 3, 1, 11)]
r3 = [Fraction(value) for value in (1, -1, 2, 5)]
r2 = [r2[j] - 2 * r1[j] for j in range(4)]
r3 = [r3[j] - r1[j] for j in range(4)]
r3 = [r3[j] + 2 * r2[j] for j in range(4)]
z = r3[3] / r3[2]
y = (r2[3] - r2[2] * z) / r2[1]
x = (r1[3] - r1[1] * y - r1[2] * z) / r1[0]
print(" ".join(str(value) for value in r3))
print(x, y, z)
print(x + y + z == 6)
print(2 * x + 3 * y + z == 11)
print(x - y + 2 * z == 5)

q1 = [Fraction(value) for value in (1, 1, 1, 6)]
q2 = [Fraction(value) for value in (2, 2, 2, 12)]
q2 = [q2[j] - 2 * q1[j] for j in range(4)]
print("boundary check, row 2 after the first operation:", [str(value) for value in q2])
try:
    print(q2[3] / q2[1])
except ZeroDivisionError as e:
    print("dividing by its pivot ->", type(e).__name__)
print("the general routine instead says:", classify([(1, 1, 1, 6), (2, 2, 2, 12), (1, -1, 2, 5)])[1])

# %% [markdown]
# **What to notice.** The program prints `0 0 -1 -3`, `1 2 3` and `True` three times. In the boundary check row 2 becomes all zeros and the hand-coded division fails; the general routine reports infinitely many solutions with column 3 free. A program written for one system encodes assumptions (nonzero pivots) that it does not check.

# %% [markdown]
# ## Try it 1
#
# Solve `2x + y = 5`, `x − y = 1` by hand, with the multiplier written as a fraction. The next cell is the worked answer.

# %%
answer_1 = back_substitute(eliminate([(2, 1, 5), (1, -1, 1)]))
print("solution:", [str(v) for v in answer_1])
assert answer_1 == [2, 1]

# %% [markdown]
# ## Try it 2
#
# Solve `2y + z = 7`, `x + y + z = 6`, `2x + y − z = 1`. The first pivot position holds a zero. Worked answer below.

# %%
answer_2 = back_substitute(eliminate([(0, 2, 1, 7), (1, 1, 1, 6), (2, 1, -1, 1)]))
print("solution:", [str(v) for v in answer_2])
assert answer_2 == [1, 2, 3]

# %% [markdown]
# ## Try it 3
#
# Describe all solutions of `x − y + 2z = 4`, `2x − 2y + 4z = 8` (exercise 3 of the lesson) and check your family on a grid of parameter values. Then change the last right-hand side to 9. Worked answer below.

# %%
M3, verdict3 = classify([(1, -1, 2, 4), (2, -2, 4, 8)])
show("right-hand sides 4, 8: " + verdict3, M3)
family_ok = all((4 + s - 2 * t) - s + 2 * t == 4 and 2 * (4 + s - 2 * t) - 2 * s + 4 * t == 8
                for s in range(-4, 5) for t in range(-4, 5))
print("(4 + s - 2t, s, t) solves both equations for whole s, t from -4 to 4:", family_ok)
M3b, verdict3b = classify([(1, -1, 2, 4), (2, -2, 4, 9)])
show("right-hand sides 4, 9: " + verdict3b, M3b)
assert family_ok and verdict3b.startswith("no solution")

# %% [markdown]
# ## Try it 4
#
# Find the inverse of `[[2, 1], [5, 3]]` by reducing `[A | I]` by hand, and use it to solve `A x = (1, 4)`. Worked answer below.

# %%
A4 = [[2, 1], [5, 3]]
B4 = inverse(A4)
x4 = matmul(B4, [[1], [4]])
print("inverse:", [[str(v) for v in row] for row in B4], "  solution:", [str(row[0]) for row in x4])
assert B4 == [[3, -1], [-5, 2]] and [row[0] for row in x4] == [-1, 3]

# %% [markdown]
# ## Try it 5
#
# For `A = [[1, 1], [1, 1 + eps]]` and `b = (2, 2 + eps)` the true solution is (1, 1). Compute the residual and the error of the wrong candidate (2, 0) for `eps = 10^-k`, k = 1 to 8. What happens to each as eps shrinks? Worked answer below.

# %%
rows5 = []
for k in range(1, 9):
    e = Fraction(1, 10 ** k)
    A5 = [[Fraction(1), Fraction(1)], [Fraction(1), 1 + e]]
    b5 = [Fraction(2), 2 + e]
    cand = [Fraction(2), Fraction(0)]
    res = max(abs(val - b5[i]) for i, val in enumerate(apply(A5, cand)))
    err = max(abs(cand[i] - 1) for i in range(2))
    rows5.append((k, res, err))
    print(f"eps = 1e-{k}:  largest residual component {float(res):.0e}   largest error component {err}")
assert all(res == Fraction(1, 10 ** k) and err == 1 for k, res, err in rows5)

# %% [markdown]
# **What to notice in the answers.** Try it 1: a fractional multiplier (1/2) is ordinary; exact fractions keep it exact. Try it 2: a zero in the pivot position asks for a swap, not for a conclusion. Try it 3: y and z are free; the family is `(4 + s − 2t, s, t)`; changing 8 to 9 produces `[0 0 0 | 1]` and no solution. Try it 4: the inverse is `[[3, −1], [−5, 2]]` and the solution is (−1, 3). Try it 5: the residual shrinks with eps while the error stays 1: a small residual does not prove a small error when the matrix is nearly singular.
#
# Back to the lesson: [024 Elimination linear systems and inverses](../../prereq/lessons/03_linear_algebra/024_elimination_and_linear_systems.md).
