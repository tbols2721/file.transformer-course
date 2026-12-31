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
# # Notebook pq026: determinants, eigenvalues and changes of basis, step by step
#
# Companion to [lesson 026](../../prereq/lessons/03_linear_algebra/026_determinants_and_eigenvalues.md) of the prerequisite course. The notebook follows the lesson's order. It is a workbench: change the numbers, run the cell again, and see what moves.
#
# **What you can change**
# - the four entries of a 2-by-2 matrix: its determinant and the image of the unit square (plotted)
# - a 3-by-3 matrix for the two determinant methods (elimination and cofactor expansion)
# - two matrices for the product rule, and the size and scale of a matrix whose determinant underflows
# - the matrix whose eigenvalues are found, with a ring of input vectors and their outputs (plotted) and the characteristic polynomial (plotted)
# - the starting vector and the number of applications in the diagonalization route (plotted)
# - the learning rate of a repeated update
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. Pictures are written only to a temporary folder that is deleted at the end.
#
# **How to use each step.** Before each code cell: what the cell does, a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: imports, and the lesson's figure script
#
# This cell loads the standard library pieces, NumPy, SymPy and Matplotlib, and loads the lesson's figure script `code/prereq_steps/figures/f026.py` by its path, so that the lesson's pictures are drawn again here by the same code.
#
# **Say it aloud:** "from fractions import Fraction" means "load Python's exact fraction type".
#
# **Predict first:** this cell prints one line that reports what was loaded. Nothing else should appear.

# %%
import cmath
import importlib.util
import math
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display

spec = importlib.util.spec_from_file_location("f026", Path("../../code/prereq_steps/figures/f026.py"))
f026 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f026)

TMP = tempfile.TemporaryDirectory(prefix="pq026_")     # pictures go here, nowhere else
OUT = Path(TMP.name)


def show(draw):
    """Draw one of the lesson's figures into the temporary folder and display it."""
    display(Image(filename=str(draw(plt, OUT))))


print("loaded: cmath, math, fractions, numpy, sympy, matplotlib, and the figure script f026")

# %% [markdown]
# **What to notice.** `show(...)` is a helper used below: it asks the figure script to draw one picture and displays it.

# %% [markdown]
# ## Step 1: the 2-by-2 determinant and the image of the unit square (a plot you can change)
#
# The cell computes `a*d - b*c` for a matrix `[[a, b], [c, d]]`, computes the area of the parallelogram with edges column one and column two by a different formula, and draws that parallelogram.
#
# **Say it aloud:** "the determinant of A equals a d minus b c": main diagonal product minus other diagonal product.
#
# **Predict first:** for a, b, c, d = 2, 1, 0, 3, compute a·d − b·c. Then predict the sign if you swap the two rows.

# %%
a, b = 2, 1                    # <- edit me: first row
c, d = 0, 3                    # <- edit me: second row

det = a * d - b * c
col1, col2 = (a, c), (b, d)
corners = [(0, 0), col1, (col1[0] + col2[0], col1[1] + col2[1]), col2]
area = abs(sum(corners[i][0] * corners[(i + 1) % 4][1] - corners[(i + 1) % 4][0] * corners[i][1]
               for i in range(4))) / 2
print("det =", det, "   area of the parallelogram =", area)

fig, ax = plt.subplots(figsize=(6, 6))
ax.fill([p[0] for p in corners], [p[1] for p in corners], color="#0072B2", alpha=0.25,
        hatch="//" if det >= 0 else "\\\\", edgecolor="#0072B2")
ax.annotate("", xy=col1, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#009E73", lw=3))
ax.annotate("", xy=col2, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="#E69F00", lw=3, ls="--"))
reach = 1.25 * max(1.0, *(abs(v) for p in corners for v in p))
ax.set_xlim(-reach, reach)
ax.set_ylim(-reach, reach)
ax.set_aspect("equal")
ax.axhline(0, color="black", lw=0.8)
ax.axvline(0, color="black", lw=0.8)
ax.grid(True, color="#dddddd")
ax.set_xlabel("x (first component)")
ax.set_ylabel("y (second component)")
ax.set_title(f"image of the unit square: det = {det}, area = {area:g}\n"
             "solid arrow: first column, dashed arrow: second column")
plt.show()

# %% [markdown]
# **What to notice.** With the starting values, det = 6 and area = 6.0. Swap the rows (a, b = 0, 3 and c, d = 2, 1): det = −6, area still 6.0, and the hatching leans the other way to mark the reversed orientation. Try a, b, c, d = 1, 2, 2, 4: det = 0 and the region collapses to a line.

# %% [markdown]
# ## Step 2: the lesson's picture of area and orientation
#
# The cell draws the lesson's four-panel figure.
#
# **Say it aloud:** "the absolute value of the determinant is the area factor; the sign is the orientation".
#
# **Predict first:** which panel has a negative determinant, and which has determinant zero?

# %%
show(f026.area_and_orientation)

# %% [markdown]
# **What to notice.** Panel three (the reflection) has det −1; panel four (collinear columns) has det 0.

# %% [markdown]
# ## Step 3: a 3-by-3 determinant by two methods
#
# The cell computes the determinant by cofactor expansion along the first row and by elimination with exact fractions, and compares both with NumPy.
#
# **Say it aloud:** "expand along the first row: each entry times its sign times its minor".
#
# **Predict first:** for rows (1, 2, 0), (2, 5, 1), (0, 1, 3), the three minors are 14, 6 and 2. What is 1×14 − 2×6 + 0×2?

# %%
M = [[1, 2, 0],                # <- edit me
     [2, 5, 1],
     [0, 1, 3]]


def det2(m):
    return m[0][0] * m[1][1] - m[0][1] * m[1][0]


def det3_cofactor(m):
    total = 0
    for j in range(3):
        submatrix = [[m[i][k] for k in range(3) if k != j] for i in (1, 2)]   # its determinant is the minor
        total += (-1) ** j * m[0][j] * det2(submatrix)
    return total


def det_by_elimination(rows):
    m = [[Fraction(value) for value in row] for row in rows]
    n = len(m)
    sign = 1
    for col in range(n):
        candidates = [i for i in range(col, n) if m[i][col] != 0]
        if not candidates:
            return Fraction(0)
        if candidates[0] != col:
            m[col], m[candidates[0]] = m[candidates[0]], m[col]
            sign = -sign
        for i in range(col + 1, n):
            factor = m[i][col] / m[col][col]
            m[i] = [s - factor * t for s, t in zip(m[i], m[col])]
    product = Fraction(1)
    for i in range(n):
        product *= m[i][i]
    return sign * product


print("cofactor expansion:", det3_cofactor(M))
print("elimination:       ", det_by_elimination(M))
print("NumPy (rounded):   ", round(float(np.linalg.det(np.array(M, dtype=float))), 10))

# %% [markdown]
# **What to notice.** All three give 2. Try the lesson's problem 1, rows (2, 0, 1), (1, 3, 2), (1, 1, 2): the answer is 6. Try a matrix that needs a swap, rows (0, 1, 2), (1, 0, 3), (4, 5, 6): elimination flips the sign once, and the three methods still agree.

# %% [markdown]
# ## Step 4: the determinant is not linear in the whole matrix
#
# The cell compares det(kA) with k·det(A) and kⁿ·det(A), and det(A + B) with det(A) + det(B).
#
# **Say it aloud:** "scaling an n by n matrix by k multiplies the determinant by k to the n".
#
# **Predict first:** det([[2, 1], [0, 3]]) = 6. What is the determinant of twice that matrix?

# %%
A = np.array([[2, 1],
              [0, 3]])         # <- edit me
B = np.array([[1, 0],
              [0, 1]])         # <- edit me
k = 2                          # <- edit me


def det2_array(m):
    return int(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0])


print("det(A) =", det2_array(A), "  det(B) =", det2_array(B))
print(f"det({k}A) =", det2_array(k * A), f"  {k}*det(A) =", k * det2_array(A), f"  {k}^2*det(A) =", k**2 * det2_array(A))
print("det(A + B) =", det2_array(A + B), "  det(A) + det(B) =", det2_array(A) + det2_array(B))
print("det(A @ B) =", det2_array(A @ B), "  det(A)*det(B) =", det2_array(A) * det2_array(B))

# %% [markdown]
# **What to notice.** det(2A) = 24 = 2²·6, not 12. det(A + B) = 12, not 7. The rule that does hold for two matrices is the product rule, in the last line. These small integer-array products fit their fixed-width type. Larger edited entries can overflow before `int(...)` converts the result to a Python integer; conversion afterward cannot restore lost digits. Change `B` to `[[1, 2], [3, 4]]` and check the product rule again: −12 on both sides.

# %% [markdown]
# ## Step 5: a small determinant alone does not imply poor relative conditioning
#
# The cell builds `scale * I` of size n, prints its determinant, and solves a system with it. Then it shows the lesson's picture of two matrices with the same determinant.
#
# **Say it aloud:** "the size of the determinant (its absolute value) is the product of the stretch factors; worst-case relative sensitivity is about their ratio".
#
# **Predict first:** the determinant of 0.1·I of size 20 is 0.1 multiplied by itself 20 times. What power of ten is that? Is the matrix hard to invert?

# %%
n = 20                         # <- edit me: try 400
scale = 0.1                    # <- edit me

small = scale * np.eye(n)
print(f"det({scale} * I_{n}) = {np.linalg.det(small):.3e}")
solution = np.linalg.solve(small, np.ones(n))
print("solving (scale * I) x = ones: first entry of x =", solution[0],
      "  largest error:", float(np.abs(solution - 1 / scale).max()))

show(f026.same_det_different_shape)

# %% [markdown]
# **What to notice.** The determinant is about 10⁻²⁰ and the solve is exact: the matrix has condition number 1, so it is well conditioned for relative errors. It can still be close to a singular matrix in absolute distance: setting one diagonal entry to zero changes it by `scale` in that entry. With n = 400 the determinant prints as 0.000e+00, because 10⁻⁴⁰⁰ is below the smallest positive float, while the solve is still exact. In the picture both shapes have area 0.25·π; only the thin ellipse comes from a sensitive matrix.

# %% [markdown]
# ## Step 6: eigenvalues of a 2-by-2 matrix from trace and determinant
#
# The cell forms the characteristic polynomial λ² − (trace)λ + (det), solves it with the quadratic formula using complex square roots, and checks sum = trace and product = determinant.
#
# **Say it aloud:** "lambda is an eigenvalue exactly when the determinant of A minus lambda I is zero".
#
# **Predict first:** for [[2, 1], [1, 2]] the trace is 4 and the determinant is 3. Which two numbers have sum 4 and product 3?

# %%
E = [[2, 1],                   # <- edit me: try [[1, 1], [0, 1]], [[0, -1], [1, 0]], [[4, 1], [2, 3]]
     [1, 2]]

trace = E[0][0] + E[1][1]
det = E[0][0] * E[1][1] - E[0][1] * E[1][0]
disc = trace * trace - 4 * det
root = cmath.sqrt(disc)
lam1, lam2 = (trace + root) / 2, (trace - root) / 2
print(f"characteristic polynomial: lambda^2 - ({trace}) lambda + ({det});  discriminant = {disc}")
print("eigenvalues:", lam1, "and", lam2)
print("sum =", lam1 + lam2, " trace =", trace, ";  product =", lam1 * lam2, " det =", det)
for lam, multiplicity, basis in sp.Matrix(E).eigenvects():
    print(f"SymPy: eigenvalue {lam}, algebraic multiplicity {multiplicity}, eigenspace basis {[list(v) for v in basis]}")

# %% [markdown]
# **What to notice.** Eigenvalues 3 and 1 (printed as complex numbers with zero imaginary part, because `cmath.sqrt` always returns a complex number). SymPy gives the eigenvectors (−1, 1) and (1, 1). For the shear `[[1, 1], [0, 1]]` the discriminant is 0 and SymPy reports algebraic multiplicity 2 with a single basis vector. For the quarter turn `[[0, -1], [1, 0]]` the discriminant is −4 and the eigenvalues are ±i.

# %% [markdown]
# ## Step 7: which inputs keep their direction? (a plot you can change)
#
# The cell takes a ring of unit input vectors, applies the matrix to each, and draws input (dotted) and output (solid). An output is drawn in blue when it lies on the same line as its input, in red otherwise.
#
# **Say it aloud:** "A v equals lambda v": the output is on the same line as the input.
#
# **Predict first:** for [[2, 1], [1, 2]], which of the directions (1, 0), (1, 1), (0, 1), (−1, 1) keep their line?

# %%
G = np.array([[2.0, 1.0],      # <- edit me: try [[1, 1], [0, 1]] and [[0, -1], [1, 0]]
              [1.0, 2.0]])
number_of_inputs = 8           # <- edit me

fig, ax = plt.subplots(figsize=(6.8, 6.8))
kept = 0
for j in range(number_of_inputs):
    angle = 2 * math.pi * j / number_of_inputs
    v = np.array([math.cos(angle), math.sin(angle)])
    w = G @ v
    same_line = abs(v[0] * w[1] - v[1] * w[0]) < 1e-9
    kept += same_line
    ax.annotate("", xy=w, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="#0072B2" if same_line else "#D55E00", lw=2.4))
    ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color="black", lw=1.6, ls=":"))
reach = 1.2 * max(1.0, np.abs(np.linalg.eigvals(G)).max(), np.abs(G).sum(axis=1).max())
ax.set_xlim(-reach, reach)
ax.set_ylim(-reach, reach)
ax.set_aspect("equal")
ax.axhline(0, color="black", lw=0.8)
ax.axvline(0, color="black", lw=0.8)
ax.grid(True, color="#dddddd")
ax.set_xlabel("x (first component)")
ax.set_ylabel("y (second component)")
ax.set_title("dotted: input v (length 1);  solid blue: Av on the line of v;  solid red: Av turned")
plt.show()
print("inputs whose output stays on their own line:", int(kept), "of", number_of_inputs)

show(f026.eigen_directions)

# %% [markdown]
# **What to notice.** With 8 inputs, 4 keep their line: (1, 1), (−1, −1) with factor 3, and (−1, 1), (1, −1) with factor 1. For the shear only the two inputs along the x-axis keep their line. For the quarter turn none do. The second picture is the lesson's version.

# %% [markdown]
# ## Step 8: the characteristic polynomial as a curve (a plot you can change)
#
# The cell plots det(A − λI) = λ² − (trace)λ + (det) against λ for the matrices you list, and marks real roots.
#
# **Say it aloud:** "the real eigenvalues are where the curve meets zero".
#
# **Predict first:** how many times does the curve of [[2, 1], [1, 2]] meet zero? The curve of [[1, 1], [0, 1]]? The curve of [[0, −1], [1, 0]]?

# %%
matrices = {                   # <- edit me: add or change matrices
    "[[2, 1], [1, 2]]": [[2, 1], [1, 2]],
    "[[1, 1], [0, 1]]": [[1, 1], [0, 1]],
    "[[0, -1], [1, 0]]": [[0, -1], [1, 0]],
}

lam = np.linspace(-1.5, 4.5, 400)
styles = ["-", "--", ":", "-."]
colours = ["#0072B2", "#E69F00", "#D55E00", "#009E73"]
fig, ax = plt.subplots(figsize=(8.5, 5.5))
ax.axhline(0, color="black", lw=1)
for index, (name, m) in enumerate(matrices.items()):
    tr = m[0][0] + m[1][1]
    dt = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    ax.plot(lam, lam**2 - tr * lam + dt, ls=styles[index % 4], color=colours[index % 4], lw=2.4, label=name)
    disc = tr * tr - 4 * dt
    if disc >= 0:
        roots = sorted({(tr - math.sqrt(disc)) / 2, (tr + math.sqrt(disc)) / 2})
        ax.plot(roots, [0] * len(roots), "o", color=colours[index % 4], ms=9)
        print(f"{name}: real roots {roots}")
    else:
        print(f"{name}: no real root (discriminant {disc})")
ax.set_ylim(-2.5, 8)
ax.set_xlabel("λ (the candidate eigenvalue)")
ax.set_ylabel("det(A − λI)")
ax.set_title("Characteristic polynomials: real eigenvalues are the zeros")
ax.grid(True, color="#dddddd")
ax.legend()
plt.show()

show(f026.characteristic_polynomials)

# %% [markdown]
# **What to notice.** Two crossings (1 and 3); one touching point (a double root at 1); no meeting at all. The second picture is the lesson's version with labels.

# %% [markdown]
# ## Step 9: NumPy's `eig`: order, length, sign and type
#
# The cell calls `np.linalg.eig`, prints the type of the result, and tests each returned eigenpair with the equation Av = λv.
#
# **Say it aloud:** "column i of the eigenvector matrix belongs to eigenvalue i".
#
# **Predict first:** NumPy returns eigenvectors of length one. What is (1, 1) scaled to length one?

# %%
H = np.array([[2.0, 1.0],      # <- edit me
              [1.0, 2.0]])

values, vectors = np.linalg.eig(H)
print("dtype of the eigenvalues:", values.dtype, "  largest imaginary part:", float(np.abs(values.imag).max()))
for i in np.argsort(values.real):
    lam_i = values[i]
    v_i = vectors[:, i]
    residual = float(np.abs(H @ v_i - lam_i * v_i).max())
    print(f"lambda = {complex(round(lam_i.real, 8), round(lam_i.imag, 8))}   |entries of v| = {np.round(np.abs(v_i), 6)}"
          f"   length = {np.linalg.norm(v_i):.6f}   largest |Av - lambda v| = {residual:.1e}")
print("numerical rank of the eigenvector matrix (tolerance 1e-8):", int(np.linalg.matrix_rank(vectors, tol=1e-8)))

# %% [markdown]
# **What to notice.** The eigenvalue array has type `complex128` on this installation even though the imaginary parts are 0.0; check before taking `.real`. Each eigenvector has entries of size approximately 0.707107 (1/√2 before rounding) and length 1; the cell prints absolute values because the sign NumPy picks is arbitrary. The residuals are zero or of rounding size. The numerical rank is 2 at tolerance 1e-8, consistent with the exact eigenbasis proved in the lesson. Change `H` to the shear `[[1, 1], [0, 1]]`: the numerical rank drops to 1. This is a near-dependence test. The stored columns can still be exactly independent because of rounding: here their exact determinant is 2⁻⁵². The exact equation (J − I)v = 0, which requires v₂ = 0, proves that J has no eigenvector basis. A tolerance does not prove exact singularity.

# %% [markdown]
# ## Step 10: the diagonalization route (a plot you can change)
#
# For A = [[2, 1], [1, 2]] the cell changes a starting vector to eigenvector coordinates, scales them k times, changes back, and compares with k direct applications. It plots the points x, Ax, A²x, ... on a logarithmic scale for the two coordinates.
#
# **Say it aloud:** "A to the k equals P, D to the k, P inverse": change coordinates, scale, change back.
#
# **Predict first:** x = (4, 2) has eigenvector coordinates (3, 1). What are the coordinates after 2 applications? After 5?

# %%
x0 = (4, 2)                    # <- edit me
k_steps = 5                    # <- edit me

u, v = Fraction(x0[0] + x0[1], 2), Fraction(x0[0] - x0[1], 2)      # P_inv
print("eigenvector coordinates of x:", u, v)
print(f"after {k_steps} applications: coordinates", 3**k_steps * u, 1**k_steps * v,
      " -> vector (" + str(3**k_steps * u + v) + ", " + str(3**k_steps * u - v) + ")")

current = x0
along_11, along_1m1 = [abs(u)], [abs(v)]
for step in range(1, k_steps + 1):
    current = (2 * current[0] + current[1], current[0] + 2 * current[1])
    along_11.append(abs(Fraction(current[0] + current[1], 2)))
    along_1m1.append(abs(Fraction(current[0] - current[1], 2)))
print("direct route:", current)

fig, ax = plt.subplots(figsize=(7.5, 4.8))
steps = range(k_steps + 1)
if all(value > 0 for value in along_11):
    ax.semilogy(steps, [float(value) for value in along_11], "o-", color="#009E73", lw=2,
                label="|coordinate along (1, 1)|: ×3 per step")
if all(value > 0 for value in along_1m1):
    ax.semilogy(steps, [float(value) for value in along_1m1], "s--", color="#CC79A7", lw=2,
                label="|coordinate along (1, −1)|: ×1 per step")
ax.set_xlabel("number of applications of A")
ax.set_ylabel("size of the coordinate (logarithmic scale)")
ax.set_title("In eigenvector coordinates each application is a plain multiplication")
ax.grid(True, which="both", color="#dddddd")
ax.legend()
plt.show()

show(f026.eigenbasis_route)

# %% [markdown]
# **What to notice.** After 2 applications the coordinates are (27, 1) and the vector is (28, 26), as in the lesson. After 5 they are (729, 1). On the logarithmic axis the first coordinate is a straight rising line (equal factors per step) and the second is flat. Try x0 = (1, −1): the first coordinate is zero, so only the flat line is drawn and the vector never moves.

# %% [markdown]
# ## Step 11: the shear and the quarter turn
#
# The cell computes powers of J = [[1, 1], [0, 1]] and applies R = [[0, −1], [1, 0]] four times, then shows the lesson's picture.
#
# **Say it aloud:** "algebraic multiplicity two, geometric multiplicity one: not diagonalizable".
#
# **Predict first:** what is J⁵ applied to (0, 1)? What is R applied four times to (1, 0)?

# %%
J = np.array([[1, 1],
              [0, 1]])
R = np.array([[0, -1],
              [1, 0]])
k = 5                          # <- edit me

print(f"J^{k} =", np.linalg.matrix_power(J, k).tolist(), f"  J^{k} (0, 1) =", (np.linalg.matrix_power(J, k) @ np.array([0, 1])).tolist())
turned = np.array([1, 0])
for step in range(1, 5):
    turned = R @ turned
    print(f"R^{step} (1, 0) =", turned.tolist())

show(f026.shear_and_rotation)

# %% [markdown]
# **What to notice.** J^k has k in its top-right corner, so J^k(0, 1) = (k, 1): growth by one per step with both eigenvalues equal to 1. R returns (1, 0) to itself after four quarter turns and never keeps a real vector on its line.

# %% [markdown]
# ## Step 12: a repeated update and its learning rate
#
# The cell repeats w ← w − η·A·w with A = [[2, 1], [1, 2]] and prints the length of w. In eigenvector coordinates each step multiplies by (1 − 3η) and (1 − η).
#
# **Say it aloud:** "the update shrinks when every factor one minus eta lambda has size below one".
#
# **Predict first:** for which η is |1 − 3η| < 1? Will η = 0.7 shrink or grow?

# %%
eta = 0.7                      # <- edit me: try 0.1, 0.5, 0.6, 0.66, 0.67
w = np.array([4.0, 2.0])       # <- edit me

A_update = np.array([[2.0, 1.0], [1.0, 2.0]])
print(f"factors per step: (1 - 3 eta, 1 - eta) = ({1 - 3 * eta:+.2f}, {1 - eta:+.2f})")
lengths = [float(np.linalg.norm(w))]
for step in range(30):
    w = w - eta * (A_update @ w)
    lengths.append(float(np.linalg.norm(w)))
print("length of w after 0, 1, 10, 30 steps:", [f"{lengths[i]:.3e}" for i in (0, 1, 10, 30)])

fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.semilogy(range(31), lengths, "o-", color="#0072B2", ms=4)
ax.set_xlabel("step")
ax.set_ylabel("length of w (logarithmic scale)")
ax.set_title(f"w ← w − ηAw with η = {eta}")
ax.grid(True, which="both", color="#dddddd")
plt.show()

# %% [markdown]
# **What to notice.** With η = 0.7 the factor for the direction (1, 1) is −1.1, so the length grows about 10% per step after the other part has died out. For this fixed positive-definite quadratic, 0 < η < 2/3 makes w tend to zero from every start. The largest eigenvalue, 3, sets the upper limit. Negative curvature would invalidate that conclusion; η = 0 leaves w fixed.

# %% [markdown]
# ## Try it 1
#
# Compute det([[3, 2], [1, 4]]) and det([[1, 2], [2, 4]]) (the lesson's exercise 1). What do the answers say about the ranks?

# %%
# Worked answer 1
for name, m in [("[[3, 2], [1, 4]]", [[3, 2], [1, 4]]), ("[[1, 2], [2, 4]]", [[1, 2], [2, 4]])]:
    print(name, " det =", m[0][0] * m[1][1] - m[0][1] * m[1][0], "  rank =", sp.Matrix(m).rank())

# %% [markdown]
# **Answer 1.** 3×4 − 2×1 = 10 (nonzero: rank 2, invertible) and 1×4 − 2×2 = 0 (the columns are multiples: rank 1, singular).

# %% [markdown]
# ## Try it 2
#
# A 3-by-3 upper triangular matrix has diagonal 2, −1, 5 (the lesson's exercise 2). What is its determinant, and what is it after one row swap?

# %%
# Worked answer 2
T = [[2, 7, 1],
     [0, -1, 4],
     [0, 0, 5]]
swapped = [T[1], T[0], T[2]]
print("det(T) =", det_by_elimination(T), "  after swapping rows one and two:", det_by_elimination(swapped))

# %% [markdown]
# **Answer 2.** The product of the diagonal: 2 × (−1) × 5 = −10. One swap flips the sign: 10. The entries above the diagonal (7, 1, 4 here) do not matter.

# %% [markdown]
# ## Try it 3
#
# Find the eigenvalues and two independent eigenvectors of [[3, 1], [1, 3]] (the lesson's exercise 4), and check each pair.

# %%
# Worked answer 3
C = [[3, 1], [1, 3]]
tr, dt = C[0][0] + C[1][1], C[0][0] * C[1][1] - C[0][1] * C[1][0]
r = math.sqrt(tr * tr - 4 * dt)
print("eigenvalues:", (tr + r) / 2, (tr - r) / 2)
for lam_c, vec in [(4, (1, 1)), (2, (1, -1))]:
    image = (C[0][0] * vec[0] + C[0][1] * vec[1], C[1][0] * vec[0] + C[1][1] * vec[1])
    print(f"C {vec} = {image} = {lam_c} * {vec}:", image == (lam_c * vec[0], lam_c * vec[1]))

# %% [markdown]
# **Answer 3.** λ² − 6λ + 8 = (λ − 4)(λ − 2). Eigenvalue 4 with (1, 1); eigenvalue 2 with (1, −1). The two vectors are independent (neither is a multiple of the other).

# %% [markdown]
# ## Try it 4
#
# Is [[2, 1], [0, 2]] diagonalizable (the lesson's exercise 5)? Compare the algebraic and geometric multiplicities.

# %%
# Worked answer 4
K = sp.Matrix([[2, 1], [0, 2]])
for lam_k, algebraic, basis in K.eigenvects():
    print(f"eigenvalue {lam_k}: algebraic multiplicity {algebraic}, geometric multiplicity {len(basis)}, "
          f"eigenspace basis {[list(vec) for vec in basis]}")
print("nullity of K - 2I by rank-nullity:", 2 - (K - 2 * sp.eye(2)).rank())

# %% [markdown]
# **Answer 4.** Not diagonalizable. The only eigenvalue is 2, a double root. K − 2I = [[0, 1], [0, 0]] forces v₂ = 0, so the eigenspace is the line of (1, 0): one independent eigenvector where two are needed.

# %% [markdown]
# ## Try it 5
#
# For A = [[2, 1], [1, 2]] compute A³(1, 1) using the eigenvector relation (the lesson's exercise 6), then A³(1, 0) using eigenvector coordinates. Check both by direct multiplication.

# %%
# Worked answer 5
A3 = np.linalg.matrix_power(np.array([[2, 1], [1, 2]]), 3)
print("A^3 =", A3.tolist())
print("A^3 (1, 1) =", (A3 @ np.array([1, 1])).tolist(), "  prediction 3^3 * (1, 1) =", [27, 27])
half = Fraction(1, 2)                       # (1, 0) = 1/2 (1, 1) + 1/2 (1, -1)
prediction = (27 * half + half, 27 * half - half)
print("A^3 (1, 0) =", (A3 @ np.array([1, 0])).tolist(), "  prediction from coordinates (27/2, 1/2):", [int(p) for p in prediction])

# %% [markdown]
# **Answer 5.** (1, 1) is an eigenvector with eigenvalue 3, so A³(1, 1) = 27(1, 1) = (27, 27). (1, 0) has eigenvector coordinates (½, ½); after three applications they are (27/2, ½), which is the vector (14, 13).

# %%
TMP.cleanup()
print("temporary folder removed")
