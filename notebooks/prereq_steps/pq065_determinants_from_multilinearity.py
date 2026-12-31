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
# # Prereq 065 workbench: determinants from multilinearity
#
# Companion to [lesson 065](../../prereq/lessons/08_deeper_linear_algebra/065_determinants_from_multilinearity.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the permutation, the columns of a parallelogram, the 3-by-3 matrix, the third column of the box, the matrix of the density demonstration. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic, `permutations` lists every ordering, `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f065.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "from itertools import permutations" makes the name `permutations` available.
#
# **Predict first:** the cell prints the names of the figure functions it found. The lesson shows six pictures. How many drawing functions do you expect?

# %%
import importlib.util
import shutil
import tempfile
from fractions import Fraction
from itertools import permutations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f065.py"
spec = importlib.util.spec_from_file_location("f065", script)
f065 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f065)

TMP = Path(tempfile.mkdtemp(prefix="pq065_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


drawing = ["_inversions", "_parallelograms", "_column_rules", "_permutation_terms", "_flat_volume", "_change_of_variables"]
print([name.strip("_") for name in drawing if hasattr(f065, name)])

# %% [markdown]
# **What to notice.** Six drawing functions, one per picture. `show(f065._inversions, p=(3, 1, 4, 2))` draws one of them with the values you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: inversions and the sign of a permutation
#
# The cell lists every pair of positions of a permutation, says whether the pair is out of order, and counts. Then it draws the crossing diagram.
#
# **Say it aloud:** "the sign of p is minus one to the power of the inversion count of p."
#
# **Predict first:** for p = (3, 1, 4, 2), how many of the six pairs are out of order? What is the sign?

# %%
p = (3, 1, 4, 2)   # <- edit me: any ordering of 1..n, n up to 6 keeps the picture readable

count = 0
for j in range(len(p)):
    for k in range(j + 1, len(p)):
        out_of_order = p[j] > p[k]
        count += out_of_order
        print(f"positions {j + 1},{k + 1}: values {p[j]},{p[k]}  inversion? {out_of_order}")
print("inversions:", count, "  sign:", (-1) ** count)
show(f065._inversions, p=p)

# %% [markdown]
# **What to notice.** Each `True` line is one star in the picture: two lines cross exactly when the earlier position holds the larger value. Three crossings, sign −1. Try p = (4, 2, 3, 1): five crossings.

# %% [markdown]
# ## Step 2: every neighbour exchange changes the count by one
#
# The cell sorts the permutation by exchanging a neighbouring pair that is out of order (an adjacent descent), and prints the inversion count after each exchange.
#
# **Say it aloud:** "one adjacent exchange changes the inversion count by exactly one, so it flips the sign."
#
# **Predict first:** how many exchanges will it take to sort your p from Step 1?

# %%
def inversions(q):
    return sum(q[j] > q[k] for j in range(len(q)) for k in range(j + 1, len(q)))


def sign(q):
    return (-1) ** inversions(q)


row = list(p)
swaps = 0
print(row, "inversions", inversions(row))
while True:
    descent = next((r for r in range(len(row) - 1) if row[r] > row[r + 1]), None)
    if descent is None:
        break
    row[descent], row[descent + 1] = row[descent + 1], row[descent]
    swaps += 1
    print(row, "inversions", inversions(row))
print("exchanges used:", swaps, "  inversion count at the start:", inversions(p))

# %% [markdown]
# **What to notice.** The count falls by one on every line and the number of exchanges equals the starting inversion count. Any other way of sorting uses a number of exchanges with the same parity.

# %% [markdown]
# ## Step 3: the determinant of two columns is a signed area
#
# The cell computes `ad - bc` for two columns and draws the parallelogram for them, for the same columns in the other order, and for a flat pair.
#
# **Say it aloud:** "the determinant of the columns u and v is the signed area of the parallelogram they span."
#
# **Predict first:** for u = (3, 1) and v = (1, 2): the value? The value with the columns exchanged? Which panel will be drawn cross-hatched?

# %%
u = (3, 1)   # <- edit me: first column
v = (1, 2)   # <- edit me: second column


def det2(a1, a2):
    return a1[0] * a2[1] - a2[0] * a1[1]


print("det(u, v) =", det2(u, v), "  det(v, u) =", det2(v, u), "  det(u, 2u) =", det2(u, (2 * u[0], 2 * u[1])))
show(f065._parallelograms, cases=[(u, v), (v, u), (u, (2 * u[0], 2 * u[1]))])

# %% [markdown]
# **What to notice.** Same region, opposite sign when the columns are exchanged; zero when the second column is a multiple of the first. The size is an area. The sign is an orientation.

# %% [markdown]
# ## Step 4: the three defining properties, on your numbers
#
# The cell checks "linear in each column" (scaling and adding), "zero on equal columns" and "one on the identity" with exact fractions, then draws the three column operations.
#
# **Say it aloud:** "the determinant is linear in one column while the other column is held fixed."
#
# **Predict first:** with t = 5/2, what is det(t*u, v)? Is det(u + w, v) equal to det(u, v) + det(w, v)? Is det(2u, 2v) equal to 2 det(u, v)?

# %%
w = (1, -1)          # <- edit me: a third vector
t = Fraction(5, 2)   # <- edit me: a scale factor

add = lambda a, b: (a[0] + b[0], a[1] + b[1])
scale = lambda c, a: (c * a[0], c * a[1])
print("scaling one column:", det2(scale(t, u), v), "=", t * det2(u, v))
print("adding in one column:", det2(add(u, w), v), "=", det2(u, v) + det2(w, v))
print("equal columns:", det2(u, u), "  identity:", det2((1, 0), (0, 1)))
print("both columns doubled:", det2(scale(2, u), scale(2, v)), "  but 2*det(u, v) =", 2 * det2(u, v))
show(f065._column_rules, u=u, v=v, t=2, s=1)

# %% [markdown]
# **What to notice.** The first two lines show equal numbers on both sides: linear in one column. The last line shows that doubling both columns multiplies by four: the determinant is not linear in the whole matrix. In the picture: one side doubled gives double the signed area, a split side adds signed areas, and a shear keeps the area. The middle panel’s shaded shapes do not tile its outline. Fix its common side v = (1, 2), of length √5. Signed height in the perpendicular direction (2, −1)/√5 is (2*x[0] − x[1])/√5. For the displayed u = (3, 1), w = (1, −1), and u + w = (4, 0), those heights are 5/√5, 3/√5, and 8/√5. Multiplying by √5 gives areas 5, 3, and 8. Translating the dotted shape changes no area. For a negative scale t, signed area scales by t and ordinary area by |t|; signed heights on opposite sides of the fixed side can cancel.

# %% [markdown]
# ## Step 5: the signed permutation sum, term by term
#
# The cell lists the six terms of a 3-by-3 determinant: the permutation, its inversions, its sign, the three chosen entries and the running total. Then it draws the six selection patterns.
#
# **Say it aloud:** "choose one entry from every column with no row used twice, multiply, attach the sign of the choice, and add."
#
# **Predict first:** for the lesson's B, which two terms are zero, and why?

# %%
B = [[2, -1, 3],
     [1, 4, 0],
     [-2, 5, 1]]   # <- edit me: any 3-by-3 matrix of integers

total = 0
for q in permutations(range(3)):
    pairs = [(q[j] + 1, q[k] + 1) for j in range(3) for k in range(j + 1, 3) if q[j] > q[k]]
    s = (-1) ** len(pairs)
    factors = [B[q[j]][j] for j in range(3)]
    term = s * factors[0] * factors[1] * factors[2]
    total += term
    print(f"p = {tuple(r + 1 for r in q)}  inversions {pairs}  sign {s:+d}  factors {factors}  term {term:+d}  total {total}")
print("determinant:", total)
show(f065._permutation_terms, matrix=B)

# %% [markdown]
# **What to notice.** Every pattern uses each row and each column once. The two terms that pass through the 0 in row 2, column 3 vanish. The six terms add to 48 for the lesson's B.

# %% [markdown]
# ## Step 6: elimination with the row-operation rules
#
# The cell reduces the matrix to a triangle with exact fractions and prints every operation. Row additions do not change the determinant; each exchange flips its sign. If no pivot exists at zero-based column j, the first j + 1 columns have nonzero entries only in the first j rows. A permutation term cannot choose a distinct nonzero row for each of those columns, so every term is zero and the determinant is zero.
#
# **Say it aloud:** "the determinant is minus one to the number of exchanges, times the product of the pivots."
#
# **Predict first:** for B the first multiplier is (entry to clear) / (pivot) = 1/2. What are the three pivots at the end?

# %%
def eliminate(data, talk=True):
    a = [[Fraction(x) for x in r] for r in data]
    n = len(a)
    swaps = 0
    for j in range(n):
        pivot_row = next((i for i in range(j, n) if a[i][j] != 0), None)
        if pivot_row is None:
            if talk:
                print(f"no pivot in column {j + 1}: determinant 0")
            return Fraction(0)
        if pivot_row != j:
            a[j], a[pivot_row] = a[pivot_row], a[j]
            swaps += 1
            if talk:
                print(f"exchange rows {j + 1} and {pivot_row + 1}")
        for i in range(j + 1, n):
            factor = a[i][j] / a[j][j]
            a[i] = [a[i][k] - factor * a[j][k] for k in range(n)]
            if talk and factor != 0:
                print(f"row {i + 1} <- row {i + 1} - ({factor}) * row {j + 1}:  {[str(x) for x in a[i]]}")
    result = Fraction((-1) ** swaps)
    for i in range(n):
        result *= a[i][i]
    if talk:
        print("pivots:", [str(a[i][i]) for i in range(n)], " exchanges:", swaps, " determinant:", result)
    return result


det_by_elimination = eliminate(B)

# %% [markdown]
# **What to notice.** Pivots 2, 9/2 and 16/3; their product is 48; no exchange was needed. Put a 0 in the top-left corner of B and run again: an exchange appears and the sign is corrected.

# %% [markdown]
# ## Step 7: cofactor expansion along the first row
#
# The cell deletes row 1 and one column at a time, takes the 2-by-2 determinant of what is left, attaches the sign, and adds. The helper named `minor` returns the smaller matrix. Its determinant is the scalar minor; the checkerboard multiplier turns that minor into the cofactor.
#
# **Say it aloud:** "entry times cofactor, summed along a row; the cofactor is the signed determinant of what is left."
#
# **Predict first:** the three minors for B are 4, 1 and 13. What are the three contributions?

# %%
def minor(m, row, column):
    return [[x for j, x in enumerate(values) if j != column] for i, values in enumerate(m) if i != row]


def det_cofactors(m):
    if len(m) == 0:
        return Fraction(1)
    return sum(((-1) ** j * m[0][j] * det_cofactors(minor(m, 0, j)) for j in range(len(m))), Fraction(0))


for j in range(3):
    small = minor(B, 0, j)
    value = det_cofactors(small)
    print(f"entry {B[0][j]:>2}, sign {(-1) ** j:+d}, what is left {small}, minor {value}, contributes {(-1) ** j * B[0][j] * value}")
print("determinant:", det_cofactors(B))

# %% [markdown]
# **What to notice.** 8 + 1 + 39 = 48. Three routes (Steps 5, 6, 7) give one number, because only one function has the three defining properties.

# %% [markdown]
# ## Step 8: NumPy, floats, and the log-determinant
#
# The cell asks NumPy for the determinant of B and of a large scaled identity.
#
# **Say it aloud:** "slogdet returns the sign and the logarithm of the absolute value of the determinant."
#
# **Predict first:** will `np.linalg.det` return exactly 48.0? What is the determinant of 0.1 times the 500-by-500 identity, in exact arithmetic and in floats?

# %%
size = 500   # <- edit me: try 320 and 330 to find where the float determinant becomes 0.0

Bf = np.array(B, dtype=float)
print("det(B) in floats:", repr(float(np.linalg.det(Bf))), "  exact:", total)
small = 0.1 * np.eye(size)
sign_small, log_small = np.linalg.slogdet(small)
print(f"det(0.1 * I_{size}) in floats:", float(np.linalg.det(small)))
print("slogdet:", float(sign_small), float(log_small), "  size * log(0.1) =", float(size * np.log(0.1)))

# %% [markdown]
# **What to notice.** The float result is close to 48 and not equal to it: compare floats with a tolerance. For size = 500, the determinant of this scaled identity underflows to 0.0 although the matrix is invertible; its log-determinant is an ordinary number.

# %% [markdown]
# ## Step 9: dependent columns flatten the box
#
# The cell builds a matrix whose third column is a combination of the first two, checks its determinant, finds a nonzero vector that it sends to zero, and draws both boxes.
#
# **Say it aloud:** "determinant zero exactly when the columns are linearly dependent."
#
# **Predict first:** with third column `2*a1 - a2`, what is the determinant? Which vector x gives G x = 0?

# %%
a1, a2, a3 = (2, 1, -2), (-1, 4, 5), (3, 0, 1)
coefficients = (2, -1)   # <- edit me: the flat third column is coefficients[0]*a1 + coefficients[1]*a2

flat = tuple(coefficients[0] * x + coefficients[1] * y for x, y in zip(a1, a2))
G = [list(r) for r in zip(a1, a2, flat)]
x = (coefficients[0], coefficients[1], -1)
print("flat third column:", flat, "  det(G) =", det_cofactors(G))
print("G x for x =", x, ":", [sum(G[i][j] * x[j] for j in range(3)) for i in range(3)])
show(f065._flat_volume, columns=[a1, a2, a3], flat_third=flat)

# %% [markdown]
# **What to notice.** The determinant is 0 for every choice of coefficients, and G sends the nonzero vector x to zero, so G cannot have an inverse. In the right panel the box has no thickness.

# %% [markdown]
# ## Step 10: products, and the change of variables for a density
#
# The cell checks `det(AB) = det(A) det(B)` on two 2-by-2 matrices, then integrates the density of x = A z over a grid, with and without the log-determinant term, and draws the samples.
#
# **Say it aloud:** "log p of x equals log p of z minus the log of the absolute determinant of the Jacobian."
#
# **Predict first:** with det(A) = 3, what total probability does the formula without the term give?

# %%
A = np.array([[2.0, 1.0], [0.0, 1.5]])   # <- edit me: any invertible 2-by-2 matrix with entries of modest size
N = np.array([[1.0, 4.0], [-1.0, 3.0]])

print("det(A) det(N) =", round(float(np.linalg.det(A) * np.linalg.det(N)), 6), "  det(A N) =", round(float(np.linalg.det(A @ N)), 6))
A_inv = np.linalg.inv(A)
logabsdet = np.linalg.slogdet(A)[1]
step = 0.04
grid = np.arange(-20.0, 20.0, step) + step / 2
x1, x2 = np.meshgrid(grid, grid, indexing="ij")
z1 = A_inv[0, 0] * x1 + A_inv[0, 1] * x2
z2 = A_inv[1, 0] * x1 + A_inv[1, 1] * x2
log_base = -0.5 * (z1 ** 2 + z2 ** 2) - np.log(2 * np.pi)
print("total probability with the term:   ", round(float(np.exp(log_base - logabsdet).sum() * step * step), 4))
print("total probability without the term:", round(float(np.exp(log_base).sum() * step * step), 4))
show(f065._change_of_variables, matrix=A.tolist())

# %% [markdown]
# **What to notice.** With the term the total is 1. Without it the total is |det A|. In the picture the marked samples stay inside the image of the square, whose area is |det A| times larger.

# %% [markdown]
# ## Step 11: a plot the lesson does not have: the determinant is a straight line in one entry
#
# The cell changes one entry of B over a range of values and plots the determinant. Each term of the permutation sum contains at most one factor from that position, so the determinant is a first-degree function of that entry.
#
# **Say it aloud:** "with every other entry fixed, the determinant is a linear function of one entry plus a constant; its slope is that entry's cofactor."
#
# **Predict first:** for the entry in row 1, column 1 of the lesson's B, the cofactor is 4. Where does the line cross zero?

# %%
row_index, column_index = 0, 0   # <- edit me: zero-based position of the entry to vary

values = np.linspace(-12, 12, 49)
dets = []
for value in values:
    changed = [r[:] for r in B]
    changed[row_index][column_index] = Fraction(float(value))
    dets.append(float(det_cofactors(changed)))
cofactor = (-1) ** (row_index + column_index) * det_cofactors(minor(B, row_index, column_index))
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.plot(values, dets, color="#0072B2", linewidth=2, label="determinant as the entry varies")
ax.plot([B[row_index][column_index]], [float(det_cofactors(B))], marker="o", markersize=10, color="#D55E00",
        linestyle="none", label="the original matrix")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xlabel(f"value of the entry in row {row_index + 1}, column {column_index + 1}")
ax.set_ylabel("determinant")
ax.set_title(f"A straight line with slope {cofactor} (the cofactor of that entry)")
ax.grid(True, color="#dddddd")
ax.legend()
plt.show()
print("slope measured from the plot data:", round((dets[-1] - dets[0]) / float(values[-1] - values[0]), 6), "  cofactor:", cofactor)

# %% [markdown]
# **What to notice.** The graph is a straight line, and its slope equals the cofactor of the entry. The line crosses zero at one value of the entry: there the matrix is singular. Try row_index, column_index = 1, 2: the cofactor is −8 and the line falls.

# %% [markdown]
# ## Try it 1
#
# Find the sign of p = (2, 5, 1, 4, 3) by counting inversions by hand. Then run the answer cell.

# %%
answer_p = (2, 5, 1, 4, 3)
pairs = [(answer_p[j], answer_p[k]) for j in range(5) for k in range(j + 1, 5) if answer_p[j] > answer_p[k]]
print("out-of-order value pairs:", pairs)
print("inversions:", len(pairs), "  sign:", (-1) ** len(pairs))

# %% [markdown]
# **Worked answer.** Out of order: (2,1), (5,1), (5,4), (5,3), (4,3). Five inversions, so the sign is −1.

# %% [markdown]
# ## Try it 2
#
# The columns u = (2, 5) and v = (−3, 1) span a parallelogram. Find its area and orientation by hand.

# %%
print("det(u, v) =", det2((2, 5), (-3, 1)), "  det(v, u) =", det2((-3, 1), (2, 5)))

# %% [markdown]
# **Worked answer.** `2 × 1 − (−3) × 5 = 2 + 15 = 17`. The area is 17 and the sign is plus: the turn from u to v is counter-clockwise.

# %% [markdown]
# ## Try it 3
#
# Compute the determinant of `[[1, 2, 3], [4, 5, 6], [7, 8, 10]]` by elimination on paper. Then compare.

# %%
T = [[1, 2, 3], [4, 5, 6], [7, 8, 10]]
print("elimination:")
value = eliminate(T)
print("cofactors:", det_cofactors(T), "  NumPy:", repr(float(np.linalg.det(np.array(T, dtype=float)))))

# %% [markdown]
# **Worked answer.** `row 2 − 4 row 1 = (0, −3, −6)`; `row 3 − 7 row 1 = (0, −6, −11)`; `row 3 − 2 row 2 = (0, 0, 1)`. Pivots 1, −3, 1; no exchange; the determinant is −3. NumPy returns a float close to −3.

# %% [markdown]
# ## Try it 4
#
# A 4-by-4 matrix A has determinant 5. Without computing anything else, give the determinant of 2A, of A with rows 1 and 3 exchanged, of A with row 2 replaced by row 2 + 9 row 4, and of A transposed. The answer cell checks the four rules on a concrete matrix with determinant 5.

# %%
A4 = [[5, 1, 0, 2], [0, 1, 3, 0], [0, 0, 1, 4], [0, 0, 0, 1]]   # upper triangular: determinant 5 * 1 * 1 * 1
doubled = [[2 * e for e in r] for r in A4]
exchanged = [A4[2], A4[1], A4[0], A4[3]]
added = [A4[0], [A4[1][k] + 9 * A4[3][k] for k in range(4)], A4[2], A4[3]]
transposed = [list(c) for c in zip(*A4)]
for name, m in [("A", A4), ("2A", doubled), ("rows 1 and 3 exchanged", exchanged), ("row 2 + 9 row 4", added), ("transpose", transposed)]:
    print(f"{name}: {eliminate(m, talk=False)}")

# %% [markdown]
# **Worked answer.** `det(2A) = 2^4 × 5 = 80` (four columns each doubled). One exchange: −5. Adding a multiple of a different row: 5. Transpose: 5.

# %% [markdown]
# ## Try it 5
#
# A flow has two layers with Jacobian determinants 0.5 and −4 at some point. What is `log|det|` of the composition there? If the base log-density at z is −3.0, what is the log-density at x?

# %%
log_det_total = float(np.log(abs(0.5)) + np.log(abs(-4.0)))
print("sum of the log absolute determinants:", round(log_det_total, 6), "  log|0.5 * -4| =", round(float(np.log(abs(0.5 * -4.0))), 6))
print("log density at x:", round(-3.0 - log_det_total, 6))

# %% [markdown]
# **Worked answer.** `log 0.5 + log 4 = log 2 ≈ 0.693147` (the determinant of the composition is the product −2, and the absolute value drops the sign). The log-density is `−3.0 − 0.693147 = −3.693147`: the composed map doubles volume, so density halves.

# %% [markdown]
# ## Clean up
#
# The pictures were written to a temporary folder. This cell removes it.

# %%
shutil.rmtree(TMP)
print("temporary folder removed:", not TMP.exists())
