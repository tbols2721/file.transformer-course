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
# # Notebook pq025: vector spaces, bases, rank and nullspace, step by step
#
# Companion to [lesson 025](../../prereq/lessons/03_linear_algebra/025_spaces_bases_rank_and_nullspace.md) of the prerequisite course. The notebook follows the lesson's order. It is a workbench: change the numbers, run the cell again, and see what moves.
#
# **What you can change**
# - the vectors `u`, `v` and the scalars `a`, `b` of a closure test, and the membership rule of the set
# - the target vector of a span test
# - the basis vectors `p`, `q` and the vector `x` whose coordinates are wanted (plotted)
# - the matrix that is row-reduced (pivots, rank, column-space basis, nullspace basis)
# - the row `(a1, a2)` of a one-row matrix and the right-hand sides `b` (the nullspace line and its translates, plotted)
# - the data matrix `X` and the parameter vector `theta` of the nonidentifiability example
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. Pictures are written only to a temporary folder that is deleted at the end.
#
# **How to use each step.** Before each code cell: what the cell does, a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: imports, and the lesson's figure script
#
# This cell loads the standard library pieces, NumPy, SymPy and Matplotlib. It also loads the lesson's figure script `code/prereq_steps/figures/f025.py` by its path, so that the lesson's pictures are drawn again here by the same code.
#
# **Say it aloud:** "import numpy as n p" means "load the NumPy library and call it np".
#
# **Predict first:** this cell prints one line. What do you expect a line that reports loaded tools to contain?

# %%
import importlib.util
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.patches  # the lesson's grid figure needs this module loaded
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display

spec = importlib.util.spec_from_file_location("f025", Path("../../code/prereq_steps/figures/f025.py"))
f025 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f025)

TMP = tempfile.TemporaryDirectory(prefix="pq025_")     # pictures go here, nowhere else
OUT = Path(TMP.name)


def show(draw):
    """Draw one of the lesson's figures into the temporary folder and display it."""
    display(Image(filename=str(draw(plt, OUT))))


print("loaded: fractions, numpy, sympy, matplotlib, and the figure script f025")

# %% [markdown]
# **What to notice.** Nothing mathematical has happened yet. `show(...)` is a helper: it asks the figure script to draw one picture and then displays the picture.

# %% [markdown]
# ## Step 1: test a set for closure under `a*u + b*v`
#
# The cell defines the membership rule of a set (here: the line y = 2x), takes two members `u`, `v` and two scalars `a`, `b`, forms the combination `a*u + b*v`, and tests whether the result is still a member.
#
# **Say it aloud:** "a u plus b v is in S": any weighted sum of two members is again a member.
#
# **Predict first:** with u = (1, 2), v = (3, 6), a = 2, b = −1, compute a·u + b·v by hand. Is its second component twice its first?

# %%
def in_set(p):
    """The membership rule. Edit the condition to test another set."""
    x, y = p
    return y == 2 * x          # <- edit me: try y == 2 * x + 1, or (x >= 0 and y >= 0)


u = (1, 2)                     # <- edit me
v = (3, 6)                     # <- edit me
a, b = 2, -1                   # <- edit me

w = (a * u[0] + b * v[0], a * u[1] + b * v[1])
print("zero in the set:", in_set((0, 0)))
print("u in the set:", in_set(u), "  v in the set:", in_set(v))
print("a*u + b*v =", w, "  in the set:", in_set(w))

# %% [markdown]
# **What to notice.** For the line y = 2x every line prints `True`. Now edit the rule to `y == 2 * x + 1` with u = (0, 1), v = (1, 3), a = b = 1: zero is not in the set and the sum leaves it. Then try the first quadrant, `(x >= 0 and y >= 0)`, with a = −1, b = 0: zero is in, sums stay in, and a negative scalar leaves. One passing case never proves a set is a subspace; one failing case proves it is not.

# %% [markdown]
# ## Step 2: the lesson's picture of three sets
#
# The cell draws the lesson's first figure: a subspace and two sets that each fail a different check.
#
# **Say it aloud:** "a subspace contains zero and is closed under linear combinations".
#
# **Predict first:** which of the three panels has no marker for "zero is in the set"?

# %%
show(f025.subspace_or_not)

# %% [markdown]
# **What to notice.** The middle panel misses the origin (red cross). The right panel contains the origin but the dotted arrow (−1)u leaves the shaded set.

# %% [markdown]
# ## Step 3: is a vector in the span of v1 and v2?
#
# For v1 = (1, 0, 1) and v2 = (0, 1, 1), a combination a·v1 + b·v2 equals (a, b, a + b). The cell reads a and b from the first two components of the target, rebuilds the combination, and compares all three components.
#
# **Say it aloud:** "w is in the span of v one and v two" means "some combination of v one and v two equals w".
#
# **Predict first:** is (2, −1, 1) in the span? Is (2, −1, 0)? Decide by testing whether the third component equals the sum of the first two.

# %%
v1 = (1, 0, 1)
v2 = (0, 1, 1)
target = (2, -1, 0)            # <- edit me: try (2, -1, 1), (5, 7, 12), (0, 0, 0)

a, b = target[0], target[1]
rebuilt = tuple(a * p + b * q for p, q in zip(v1, v2))
print("coefficients tried: a =", a, " b =", b)
print("a*v1 + b*v2 =", rebuilt)
print("target      =", target)
print("in the span:", rebuilt == tuple(target))

# %% [markdown]
# **What to notice.** Two components decide the coefficients; the third is a test that can fail. For (2, −1, 0) the rebuilt vector is (2, −1, 1), which differs from the target in the third component, so the answer is `False`.

# %% [markdown]
# ## Step 4: the span as a plane, and `A @ x` as a combination of columns
#
# The cell shows the lesson's 3-D picture of the span, then puts v1 and v2 into the columns of a NumPy array `A` and compares `A @ x` with the combination of columns.
#
# **Say it aloud:** "A at x" is "A times x": the combination of the columns of A with the entries of x as coefficients.
#
# **Predict first:** for x = (2, −1), what are the three entries of A @ x?

# %%
show(f025.span_plane)

A = np.array([[1, 0],
              [0, 1],
              [1, 1]])
x = np.array([2, -1])          # <- edit me
print("shape of A:", A.shape, "  shape of x:", x.shape)
print("A @ x                      =", A @ x)
print("x[0]*column 0 + x[1]*column 1 =", x[0] * A[:, 0] + x[1] * A[:, 1])

# %% [markdown]
# **What to notice.** The two printed arrays are equal for every `x` you try. The column space of `A` is the tinted plane in the picture: every `A @ x` lands on it.

# %% [markdown]
# ## Step 5: pairs are not enough for independence
#
# The cell tests each pair of vectors for "one is a multiple of the other", then evaluates one combination of all three.
#
# **Say it aloud:** "independent" means "the only combination that gives the zero vector has every coefficient zero".
#
# **Predict first:** for v1 = (1, 0, 1), v2 = (0, 1, 1), v3 = (1, 1, 2), what is v1 + v2 − v3?

# %%
vectors = [(1, 0, 1), (0, 1, 1), (1, 1, 2)]     # <- edit me: try (1, 2, 3), (4, 5, 6), (7, 8, 9)
coefficients = [1, 1, -1]                       # <- edit me: for the second list try 1, -2, 1


def is_multiple(s, t):
    return all(s[i] * t[j] == s[j] * t[i] for i in range(len(s)) for j in range(len(s)))


for i in range(3):
    for j in range(i + 1, 3):
        print(f"vectors {i + 1} and {j + 1}: one is a multiple of the other:",
              is_multiple(vectors[i], vectors[j]))
combo = tuple(sum(c * vec[k] for c, vec in zip(coefficients, vectors)) for k in range(3))
print("combination with coefficients", coefficients, "=", combo)

# %% [markdown]
# **What to notice.** Every pair test prints `False`, yet the combination is the zero vector with coefficients that are not all zero. The list is dependent. A pairwise test cannot see a relation that needs all three vectors.

# %% [markdown]
# ## Step 6: coordinates relative to a basis (a plot you can change)
#
# The cell solves `P @ c = x` for the coordinates `c` of `x` relative to the basis vectors `p`, `q` (the columns of `P`), and draws the two steps `c[0]*p` and `c[1]*q` that reach `x`.
#
# **Say it aloud:** "the coordinates of x relative to p, q" are "the coefficients that build x from p and q".
#
# **Predict first:** for p = (1, 1), q = (1, −1), x = (4, 2): solve u + v = 4 and u − v = 2 by hand.

# %%
p = np.array([1.0, 1.0])       # <- edit me
q = np.array([1.0, -1.0])      # <- edit me
x = np.array([4.0, 2.0])       # <- edit me

P = np.column_stack([p, q])    # p and q become the columns of P
c = np.linalg.solve(P, x)
print("coordinates of x relative to (p, q):", c)
print("check, c[0]*p + c[1]*q =", c[0] * p + c[1] * q)

fig, ax = plt.subplots(figsize=(6.5, 6))
step1 = c[0] * p
ax.annotate("", xy=p, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#009E73", lw=3.5))
ax.annotate("", xy=q, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#E69F00", lw=3.5))
ax.annotate("", xy=step1, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#009E73", lw=1.8, ls="--"))
ax.annotate("", xy=x, xytext=step1, arrowprops=dict(arrowstyle="-|>", color="#E69F00", lw=1.8, ls="--"))
ax.annotate("", xy=x, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="black", lw=2.5))
ax.annotate("p", xy=p, xytext=(-16, 4), textcoords="offset points", color="#009E73", fontsize=14)
ax.annotate("q", xy=q, xytext=(6, -12), textcoords="offset points", color="#8a5f00", fontsize=14)
ax.annotate("x", xy=x, xytext=(6, 4), textcoords="offset points", fontsize=14)
reach = 1.3 * max(np.abs(np.vstack([p, q, x, step1])).max(), 1.0)
ax.set_xlim(-reach, reach)
ax.set_ylim(-reach, reach)
ax.set_aspect("equal")
ax.axhline(0, color="black", lw=0.8)
ax.axvline(0, color="black", lw=0.8)
ax.grid(True, color="#dddddd")
ax.set_xlabel("first component")
ax.set_ylabel("second component")
ax.set_title(f"x = {c[0]:.3g} p + {c[1]:.3g} q   (solid: basis vectors, dashed: the two steps)")
plt.show()

# %% [markdown]
# **What to notice.** With the starting values the coordinates are (3, 1): three steps along p, then one along q. Change `p` and `q` to (1, 0) and (0, 1) and the coordinates become (4, 2), the components of x. The black arrow does not move when the basis changes; only the dashed route does. If you set `q` to a multiple of `p`, `np.linalg.solve` raises `LinAlgError: Singular matrix`: two dependent vectors are not a basis, so coordinates do not exist for most x.

# %% [markdown]
# ## Step 7: the lesson's picture of two bases
#
# The cell draws the lesson's figure of the vector (4, 2) in the standard basis and in the basis p, q.
#
# **Say it aloud:** "one vector, two bases, two coordinate lists".
#
# **Predict first:** on the diagonal grid of the right panel, how many grid steps along p and along q reach (4, 2)?

# %%
show(f025.basis_coordinates)

# %% [markdown]
# **What to notice.** Left: 4 and 2. Right: 3 and 1. The same black arrow in both.

# %% [markdown]
# ## Step 8: row-reduce a matrix; read off pivots, rank and a column-space basis
#
# The cell defines `rref` (reduced row echelon form with exact fractions, the lesson's snippet 025-07) and applies it to a matrix. It prints the reduced rows, the pivot columns, the rank and a basis of the column space taken from the original matrix.
#
# **Say it aloud:** "the rank of A" is "the number of pivot columns", which is "the dimension of the column space".
#
# **Predict first:** for the matrix with rows (1, 0, 1), (0, 1, 1), (1, 1, 2), which columns hold pivots?

# %%
def rref(rows):
    """Reduced row echelon form with exact arithmetic: (reduced rows, pivot column numbers)."""
    m = [[Fraction(value) for value in row] for row in rows]
    n_rows, n_cols = len(m), len(m[0])
    pivots = []
    r = 0
    for c in range(n_cols):
        if r == n_rows:
            break
        candidates = [i for i in range(r, n_rows) if m[i][c] != 0]
        if not candidates:
            continue
        i = candidates[0]
        m[r], m[i] = m[i], m[r]
        pivot = m[r][c]
        m[r] = [value / pivot for value in m[r]]
        for k in range(n_rows):
            if k != r and m[k][c] != 0:
                factor = m[k][c]
                m[k] = [s - factor * t for s, t in zip(m[k], m[r])]
        pivots.append(c)
        r += 1
    return m, pivots


M = [[1, 0, 1],                # <- edit me: any rectangular list of rows
     [0, 1, 1],
     [1, 1, 2]]

R, pivots = rref(M)
print("reduced form:")
for row in R:
    print("  ", " ".join(f"{str(value):>4}" for value in row))
print("pivot columns (counted from 0):", pivots)
print("rank:", len(pivots))
print("basis of the column space, from the ORIGINAL matrix:",
      [[row[c] for row in M] for c in pivots])

# %% [markdown]
# **What to notice.** Pivot columns 0 and 1, rank 2. The basis vectors (1, 0, 1) and (0, 1, 1) are columns of `M`, not of the reduced form. Try the matrix of the lesson's problem 2, `[[1, 2, 3], [2, 4, 6], [1, 1, 1]]`: the rank is again 2, and the basis is (1, 2, 1), (2, 4, 1).

# %% [markdown]
# ## Step 9: the lesson's picture of pivot columns
#
# The cell draws the original matrix and its reduced form side by side.
#
# **Say it aloud:** "take the pivot positions from the reduced form and the vectors from the original".
#
# **Predict first:** is (1, 0, 0), the first column of the reduced form, in the plane z = x + y?

# %%
show(f025.pivot_columns)
print("(1, 0, 0) in the plane z = x + y:", 0 == 1 + 0)

# %% [markdown]
# **What to notice.** `False`: a pivot column of the reduced form is not in the column space of the original matrix.

# %% [markdown]
# ## Step 10: a basis of the nullspace, and the count rank + nullity = n
#
# The cell builds one null vector per free column (set that free variable to 1, the other free variables to 0, and read the pivot variables from the reduced form). It multiplies the original matrix by each one, and compares the result with SymPy's `nullspace`.
#
# **Say it aloud:** "rank plus nullity equals n, the number of columns".
#
# **Predict first:** the 3-by-4 matrix below has pivots in columns one and three. How many vectors will the nullspace basis have?

# %%
def nullspace_basis(rows):
    R, pivots = rref(rows)
    n_cols = len(rows[0])
    free = [c for c in range(n_cols) if c not in pivots]
    basis = []
    for f in free:
        vec = [Fraction(0)] * n_cols
        vec[f] = Fraction(1)
        for row_number, piv in enumerate(pivots):
            vec[piv] = -R[row_number][f]
        basis.append(vec)
    return basis, pivots, free


M = [[1, 2, 0, 1],             # <- edit me
     [0, 0, 1, 1],
     [1, 2, 1, 2]]

basis, pivots, free = nullspace_basis(M)
print("pivot columns:", pivots, "  free columns:", free)
for vec in basis:
    image = [sum(s * t for s, t in zip(row, vec)) for row in M]
    print("null vector", [str(value) for value in vec], "  M times it:", [str(value) for value in image])
print("rank + nullity =", len(pivots), "+", len(basis), "=", len(pivots) + len(basis),
      "  columns n =", len(M[0]), "  rows m =", len(M))
print("SymPy nullspace:", [list(vec) for vec in sp.Matrix(M).nullspace()])

# %% [markdown]
# **What to notice.** Two free columns, two null vectors, and each is sent to (0, 0, 0) by the original matrix. The total 2 + 2 equals the number of columns, 4, not the number of rows, 3. SymPy returns the same two vectors.

# %% [markdown]
# ## Step 11: rank and nullity as stacked bars
#
# The cell draws the lesson's bar chart for five matrices.
#
# **Say it aloud:** "every column is a pivot column or a free column".
#
# **Predict first:** which of the five matrices has no hatched part?

# %%
show(f025.rank_nullity_bars)

# %% [markdown]
# **What to notice.** The identity matrix: rank 3, nullity 0. Every bar's height is the number of columns.

# %% [markdown]
# ## Step 12: solution sets are the nullspace moved over (a plot you can change)
#
# For a one-row matrix `[a1 a2]`, the cell draws the nullspace line a1·x + a2·y = 0 and the solution lines a1·x + a2·y = b for the right-hand sides you list. It also starts at one particular solution and adds the null vector twice.
#
# **Say it aloud:** "every solution is a particular solution plus a null vector".
#
# **Predict first:** for the row (1, 2), give one nonzero vector (x, y) with x + 2y = 0.

# %%
a1, a2 = 1.0, 2.0              # <- edit me: the row of the matrix (a2 must not be 0 for this plot)
right_sides = [4.0, -6.0]      # <- edit me

null_vec = np.array([-a2, a1])                     # a1*(-a2) + a2*a1 = 0
print("null vector:", null_vec, "  row times it:", a1 * null_vec[0] + a2 * null_vec[1])

fig, ax = plt.subplots(figsize=(7, 6.5))
xs = np.array([-7.0, 7.0])
ax.plot(xs, (0 - a1 * xs) / a2, color="#0072B2", lw=3, label="nullspace: row·(x, y) = 0")
styles = ["--", ":", "-."]
for k, b_value in enumerate(right_sides):
    ax.plot(xs, (b_value - a1 * xs) / a2, ls=styles[k % 3], lw=2.2, color="#E69F00" if k % 2 == 0 else "#009E73",
            label=f"solutions of row·(x, y) = {b_value:g}")
b0 = right_sides[0]
start = np.array([0.0, b0 / a2])                   # one particular solution for the first right-hand side
for k in range(3):
    point = start + k * null_vec
    ax.plot(*point, "s" if k == 0 else "o", color="black" if k == 0 else "#D55E00", ms=8)
    print(f"particular + {k} * null vector = {point},  row times it = {a1 * point[0] + a2 * point[1]:g}")
ax.plot(0, 0, "o", color="black", ms=7)
ax.set_xlim(-7, 7)
ax.set_ylim(-7, 7)
ax.set_aspect("equal")
ax.axhline(0, color="black", lw=0.8)
ax.axvline(0, color="black", lw=0.8)
ax.grid(True, color="#dddddd")
ax.set_xlabel("x (first component of the input)")
ax.set_ylabel("y (second component of the input)")
ax.set_title("Parallel lines: the nullspace and its translates")
ax.legend(loc="upper right", fontsize=9)
plt.show()

show(f025.solution_lines)

# %% [markdown]
# **What to notice.** All the lines are parallel. Only the solid one passes through the origin, so only it is a subspace. The three marked points all give the same output, the first right-hand side. The second picture is the lesson's version with the row (1, 2).

# %% [markdown]
# ## Step 13: nonidentifiable parameters
#
# The cell builds a data matrix `X` whose columns are dependent, moves a parameter vector along a null vector of `X`, and compares the predictions.
#
# **Say it aloud:** "X theta" is "the predictions"; "X v equals zero" means "changing the parameters by v changes no prediction".
#
# **Predict first:** with X rows (1, 1), (2, 2), (3, 3) and theta = (1, 2), what are the predictions? The cell then moves theta by 2 times the null vector (−1, 1), to (−1, 4). What are the predictions there?

# %%
X = np.array([[1.0, 1.0],      # <- edit me
              [2.0, 2.0],
              [3.0, 3.0]])
theta = np.array([1.0, 2.0])   # <- edit me
shift = 2.0                    # <- edit me

rank = int(np.linalg.matrix_rank(X))
print("rank:", rank, "  columns:", X.shape[1], "  nullity:", X.shape[1] - rank)
null_vectors = sp.Matrix(X.astype(int).tolist()).nullspace()
if null_vectors:
    v = np.array([float(entry) for entry in null_vectors[0]])
    print("a null vector v:", v, "  X @ v =", X @ v)
    print("theta          =", theta, "  predictions:", X @ theta)
    print("theta + shift*v =", theta + shift * v, "  predictions:", X @ (theta + shift * v))
else:
    print("the nullspace is {0}: the parameters are identifiable from the predictions")

# %% [markdown]
# **What to notice.** Two different parameter vectors give the predictions (3, 6, 9). Change the last row of `X` to (3, 4): the columns become independent, the rank becomes 2, and the cell reports that the parameters are identifiable. (The cell converts `X` to integers for SymPy, so keep whole-number entries.)

# %% [markdown]
# ## Try it 1
#
# Is the set of all (x, y, z) with x − 2y + z = 0 closed under `a*u + b*v`? Pick two members and two scalars and test. Then find a basis.

# %%
# Worked answer 1
def in_S(p):
    return p[0] - 2 * p[1] + p[2] == 0


u, v = (2, 1, 0), (-1, 0, 1)                 # two members: 2 - 2 + 0 = 0 and -1 - 0 + 1 = 0
print("u, v in S:", in_S(u), in_S(v))
for a, b in [(1, 1), (3, -2), (-5, 7)]:
    w = tuple(a * s + b * t for s, t in zip(u, v))
    print(f"a={a:>2}, b={b:>2}: a*u + b*v = {w}, in S: {in_S(w)}")
print("nullspace of the one-row matrix [1 -2 1]:", [list(vec) for vec in sp.Matrix([[1, -2, 1]]).nullspace()])

# %% [markdown]
# **Answer 1.** Every combination stays in S; the algebra in the lesson's problem 1 proves it for all a, b. S is the nullspace of the row (1, −2, 1), so a basis has 3 − 1 = 2 vectors: (2, 1, 0) and (−1, 0, 1).

# %% [markdown]
# ## Try it 2
#
# Are (1, 2, 3), (4, 5, 6), (7, 8, 9) independent? If not, find a relation.

# %%
# Worked answer 2
vectors = [(1, 2, 3), (4, 5, 6), (7, 8, 9)]
as_columns = [[vec[k] for vec in vectors] for k in range(3)]     # vectors become the columns
basis, pivots, free = nullspace_basis(as_columns)
print("pivot columns:", pivots, "  free columns:", free)
relation = [int(value) for value in basis[0]]
print("coefficients of a relation:", relation)
print("check:", tuple(sum(c * vec[k] for c, vec in zip(relation, vectors)) for k in range(3)))

# %% [markdown]
# **Answer 2.** Dependent. The free column gives the null vector (1, −2, 1), which is the relation v1 − 2·v2 + v3 = 0.

# %% [markdown]
# ## Try it 3
#
# Find the coordinates of (5, 1) relative to the basis (1, 1), (1, −1) (the lesson's exercise 4), with exact fractions.

# %%
# Worked answer 3
target = (Fraction(5), Fraction(1))
u_coord = (target[0] + target[1]) / 2        # add the equations u + v = 5 and u - v = 1
v_coord = (target[0] - target[1]) / 2        # subtract them
print("coordinates:", u_coord, v_coord)
print("check:", u_coord * 1 + v_coord * 1, u_coord * 1 + v_coord * (-1))

# %% [markdown]
# **Answer 3.** (3, 2): 3·(1, 1) + 2·(1, −1) = (5, 1).

# %% [markdown]
# ## Try it 4
#
# For the matrix with rows (1, 0, 1) and (0, 1, 1), write every solution of Ax = (−1, 4) (the lesson's exercise 7) and check five members of the family.

# %%
# Worked answer 4
A_rows = [[1, 0, 1], [0, 1, 1]]
particular = (-1, 4, 0)                      # set the free variable x3 to 0
null_vector = (-1, -1, 1)
for t in [0, 1, -2, 10, 0.5]:
    xt = tuple(s + t * w for s, w in zip(particular, null_vector))
    image = tuple(sum(c * e for c, e in zip(row, xt)) for row in A_rows)
    print(f"t = {t:>4}: x = {xt}, A x = {image}")

# %% [markdown]
# **Answer 4.** x = (−1 − t, 4 − t, t) for every real t. Every member gives the output (−1, 4).

# %% [markdown]
# ## Try it 5
#
# A data matrix has more columns (parameters) than rows (examples). Without computing anything, what can you say about its nullity? Then check on a random 3-by-5 matrix.

# %%
# Worked answer 5
rng = np.random.default_rng(1)
X_wide = rng.integers(-3, 4, size=(3, 5))
rank_wide = int(np.linalg.matrix_rank(X_wide))
print(X_wide)
print("rank:", rank_wide, "  columns:", X_wide.shape[1], "  nullity:", X_wide.shape[1] - rank_wide)
v = np.array([float(entry) for entry in sp.Matrix(X_wide.tolist()).nullspace()[0]])
print("one null vector:", v)
print("X_wide @ v:", X_wide @ v)

# %% [markdown]
# **Answer 5.** The rank is at most the number of rows, 3, so the nullity is at least 5 − 3 = 2. There are always parameter changes that no prediction on these examples can detect.

# %%
TMP.cleanup()
print("temporary folder removed")
