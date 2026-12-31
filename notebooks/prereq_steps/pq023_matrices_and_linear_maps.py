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
# # Workbench for prereq lesson 023: matrices, composition and linear maps
#
# Companion to [lesson 023](../../prereq/lessons/03_linear_algebra/023_matrices_and_linear_maps.md). It follows the lesson's order: entries and shapes, a matrix times a vector (by rows and by columns), linear against affine, the matrix product, order and identity, the transpose, a batch through a layer, and the lesson's own calculator program.
#
# **How to use each step.** Before each code cell there is a description of what the cell does, a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the matrix and the vector of the row and column views, the 2-by-2 matrix and the bias applied to the unit square, the two matrices whose order is compared, and the batch, weights and bias of a layer. Change one thing, predict, run again.
#
# **Run time:** a few seconds. Nothing is written to disk. Only the standard library, NumPy and Matplotlib are used.

# %% [markdown]
# ## Step 0: set up
#
# The cell imports NumPy and Matplotlib and loads the lesson's figure script, `code/prereq_steps/figures/f023.py`, by its path. That script has one function for each figure of the lesson; each takes the matrices as arguments, so the pictures can be redrawn with your numbers. The script normally draws to files; the line `f023._plt = lambda: plt` makes it draw inside the notebook instead.
#
# **Say it aloud:** "import numpy as np" is "load the NumPy library and call it np".
#
# **Predict first:** the cell prints the names of the figure functions. How many figures does the lesson have?

# %%
import importlib.util
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display

spec = importlib.util.spec_from_file_location("f023", Path("../../code/prereq_steps/figures/f023.py"))
f023 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f023)
f023._plt = lambda: plt      # draw in this notebook instead of switching to the file-only backend
# %matplotlib inline


def show(fig):
    """Display a figure made by the lesson's figure script, then release it."""
    display(fig)
    plt.close(fig)


print([name for name, _ in f023.FIGURES])

# %% [markdown]
# **What to notice.** Seven names, one for each picture in the lesson. `show(fig)` is a helper used below: it displays a figure and then closes it so that it is not drawn twice.

# %% [markdown]
# ## Step 1: a matrix, its shape, an entry
#
# The cell stores the lesson's matrix as a list of rows, reads its shape and one entry in plain Python, and then does the same with NumPy.
#
# **Say it aloud:** "A sub two three is the entry in row two, column three." In Python: "A at one, at two."
#
# **Predict first:** what do `len(A)` and `len(A[0])` print? Which Python indices reach the mathematical entry in row 2, column 3?

# %%
A = [[1, 2, 0],
     [-1, 0, 3]]          # <- edit me (keep every row the same length)
row, column = 2, 3        # <- edit me: a one-based address inside the matrix

m, n = len(A), len(A[0])
print("shape:", m, "by", n)
print(f"A_({row},{column}) = A[{row - 1}][{column - 1}] =", A[row - 1][column - 1])
print("column", column, "collected row by row:", [A[i][column - 1] for i in range(m)])

An = np.array(A)
print("NumPy shape:", An.shape, "  entry:", An[row - 1, column - 1], "  column:", An[:, column - 1])
show(f023.fig_entry_addresses(A, row, column))

# %% [markdown]
# **What to notice.** The shape is rows by columns, `2 by 3`. The mathematical address (2, 3) is the Python address `[1][2]`: each index is one less. The picture shows the same cell with both labellings. Change `row, column` to `1, 2` and run again; then try `3, 2` and read the error: there is no row 3.

# %% [markdown]
# ## Step 2: a matrix times a vector, by rows
#
# The cell computes `Ax` with two loops and prints every product, so that nothing is hidden.
#
# **Say it aloud:** "output i is the sum over j of A i j times x j": the dot product of row i with x.
#
# **Predict first:** with `x = (2, -1, 4)`, write the three products for each row and the two sums before you run.

# %%
A = [[1, 2, 0],
     [-1, 0, 3]]          # <- edit me
x = [2, -1, 4]            # <- edit me (one number for each column of A)

assert len(x) == len(A[0]), "the length of x must equal the number of columns of A"
y = []
for i in range(len(A)):
    products = [A[i][j] * x[j] for j in range(len(x))]
    y.append(sum(products))
    print(f"row {i + 1}: {A[i]} . {x} -> products {products} -> sum {sum(products)}")
print("Ax =", y)
print("NumPy:", np.array(A) @ np.array(x))

# %% [markdown]
# **What to notice.** There is one line for each row of A, so the output has as many components as A has rows. The length of x had to equal the number of columns. NumPy's `@` gives the same vector. Set one entry of A to zero and predict which product disappears.

# %% [markdown]
# ## Step 3: the same product by columns, with the picture
#
# The cell scales each column of A by the matching component of x and adds the scaled columns, then draws the lesson's figure for your A and x. The picture needs A to have two rows, so that the output is a point in the plane.
#
# **Say it aloud:** "A x equals x one times column one, plus x two times column two, and so on."
#
# **Predict first:** where does each of the three arrows end? Where is the star?

# %%
columns = [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]
running = [0] * len(A)
for j, col in enumerate(columns):
    scaled = [x[j] * c for c in col]
    running = [running[i] + scaled[i] for i in range(len(A))]
    print(f"{x[j]} times column {j + 1} {col} = {scaled}   running sum {running}")
print("Ax by columns =", running, "  equal to the row answer:", running == y)
show(f023.fig_row_and_column_views(A, x))

# %% [markdown]
# **What to notice.** The running sums are the corners of the walk in the right panel; the last one is the star, and it equals the row answer. Set `x = [1, 0, 0]` in the cell above and run both cells: the answer is the first column of A. A matrix's columns are its outputs for the standard basis vectors.

# %% [markdown]
# ## Step 4: linear against affine, on the unit square
#
# The cell takes a 2-by-2 matrix M and a bias b and draws three panels: the unit square, its image under `x -> Mx`, and its image under `x -> Mx + b`. It also tests additivity, one of the two defining equations of linearity, on one pair of vectors.
#
# **Say it aloud:** "T of u plus v equals T of u plus T of v" and "T of a u equals a times T of u".
#
# **Predict first:** where do the solid arrow (e1) and the dashed arrow (e2) end in the middle panel? Which of the two maps keeps the black dot on the + at the origin?

# %%
M = [[2, 1],
     [0, -1]]             # <- edit me: try [[0, -1], [1, 0]] (quarter turn) or [[1, 2], [2, 4]] (flattens)
b = [3, 1]                # <- edit me: try [0, 0]


def linear(v):
    return [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]]


def affine(v):
    out = linear(v)
    return [out[0] + b[0], out[1] + b[1]]


u, v, a = [1, 0], [0, 1], 3
for name, T in (("linear", linear), ("affine", affine)):
    both = T([u[0] + v[0], u[1] + v[1]])
    separate = [T(u)[0] + T(v)[0], T(u)[1] + T(v)[1]]
    print(f"{name}: T(u+v) = {both}   T(u)+T(v) = {separate}   additive here: {both == separate}"
          f"   T(0) = {T([0, 0])}")
show(f023.fig_unit_square_linear_affine(M, b))

# %% [markdown]
# **What to notice.** The linear map passes the additivity test and sends zero to zero. With the displayed nonzero bias, the affine map fails by exactly b: `T(u)+T(v)` contains the bias twice. If you set `b = [0, 0]`, the affine map is also linear and passes this check. In the middle panel the two arrows end at the columns of M. With `M = [[1, 2], [2, 4]]` the square is flattened onto a line: the two columns point the same way. Lesson 024 calls such a matrix singular.

# %% [markdown]
# ## Step 5: the matrix product, entry by entry
#
# The cell computes `AB` with three loops and prints, for every entry, the row of A, the column of B, the terms and the sum. Then it checks that `A(Bx)` equals `(AB)x`.
#
# **Say it aloud:** "the i k entry of A B is row i of A dotted with column k of B."
#
# **Predict first:** from the two shapes alone, what is the shape of AB? Then compute entry (2, 1) by hand.

# %%
A = [[1, 2, 0],
     [-1, 0, 3]]          # <- edit me
B = [[1, 0],
     [0, 1],
     [1, -1]]             # <- edit me (rows of B = columns of A)
x2 = [2, 1]               # <- edit me (one number for each column of B)

m, n, p = len(A), len(B), len(B[0])
assert len(A[0]) == n, "inner dimensions must match"
print(f"shapes: ({m}x{len(A[0])})({n}x{p}) -> ({m}x{p})")
AB = [[0] * p for _ in range(m)]
for i in range(m):
    for k in range(p):
        terms = [A[i][j] * B[j][k] for j in range(n)]
        AB[i][k] = sum(terms)
        print(f"entry ({i + 1},{k + 1}): {A[i]} . {[B[j][k] for j in range(n)]} -> {terms} -> {AB[i][k]}")
print("AB =", AB)
Bx = [sum(B[j][k] * x2[k] for k in range(p)) for j in range(n)]
ABx_two_steps = [sum(A[i][j] * Bx[j] for j in range(n)) for i in range(m)]
ABx_one_step = [sum(AB[i][k] * x2[k] for k in range(p)) for i in range(m)]
print("Bx =", Bx, "  A(Bx) =", ABx_two_steps, "  (AB)x =", ABx_one_step)
print("NumPy:", (np.array(A) @ np.array(B)).tolist())
show(f023.fig_product_entry(A, B, 2, 1))

# %% [markdown]
# **What to notice.** The shape was decided by the outer numbers before any arithmetic. Each entry used one row of A and one column of B, both of length n, the shared inner dimension. Applying B and then A to `x2` gave the same vector as applying AB once: that is what the product is for.

# %% [markdown]
# ## Step 6: order matters
#
# The cell multiplies two 2-by-2 matrices in both orders and draws what each order does to the unit square.
#
# **Say it aloud:** "D S means S first, then D." The factor next to the vector acts first.
#
# **Predict first:** D doubles the first coordinate; S adds the second coordinate to the first. Where does the corner (1, 1) go under "S then D"? Under "D then S"?

# %%
D = [[2, 0],
     [0, 1]]              # <- edit me
S = [[1, 1],
     [0, 1]]              # <- edit me: try [[3, 0], [0, 5]] and watch the two orders agree

Dn, Sn = np.array(D), np.array(S)
print("DS =", (Dn @ Sn).tolist(), "   SD =", (Sn @ Dn).tolist(), "   equal:", np.array_equal(Dn @ Sn, Sn @ Dn))
corner = np.array([1, 1])
print("S then D sends (1, 1) to", (Dn @ (Sn @ corner)).tolist(), "   D then S sends it to", (Sn @ (Dn @ corner)).tolist())
show(f023.fig_order_matters(D, S))

# %% [markdown]
# **What to notice.** The purple square marker (the image of the corner (1, 1)) ends at (4, 1) in the top row and at (3, 1) in the bottom row. With two diagonal matrices, such as `D` and `[[3, 0], [0, 5]]`, the two orders agree: each scales the coordinates separately. Commuting is the exception and has a reason when it happens.

# %% [markdown]
# ## Step 7: identity and grouping
#
# The cell checks `I_m A = A` and `A I_n = A` with the correct sizes, shows that the wrong size fails, and compares the two groupings of a triple product, in exact integers and in floats.
#
# **Say it aloud:** "A B, then times C, equals A times B C": grouping is free, order is not.
#
# **Predict first:** for the 2-by-3 matrix A, which identity goes on the left and which on the right? How many scalar multiplications would the direct row-column algorithm use for each grouping of `ABC` when C is 2-by-1?

# %%
An, Bn = np.array(A), np.array(B)
C = np.array([[1], [2]])                       # <- edit me (a 2-by-1 column)
I_left, I_right = np.eye(An.shape[0], dtype=int), np.eye(An.shape[1], dtype=int)
print("left identity size:", I_left.shape, "  right identity size:", I_right.shape)
print("I A == A:", np.array_equal(I_left @ An, An), "   A I == A:", np.array_equal(An @ I_right, An))
try:
    An @ I_left
except ValueError as e:
    print("A times the left identity ->", type(e).__name__)
print("(AB)C =", ((An @ Bn) @ C).ravel().tolist(), "   A(BC) =", (An @ (Bn @ C)).ravel().tolist())
m, n, p, q = An.shape[0], An.shape[1], Bn.shape[1], C.shape[1]
print("direct row-column multiplications: (AB)C costs", m * n * p + m * p * q, "   A(BC) costs", n * p * q + m * n * q)
print("floats:", (0.1 * 0.2) * 0.3, "against", 0.1 * (0.2 * 0.3))

# %% [markdown]
# **What to notice.** The identity's size depends on the side: 2-by-2 on the left of a 2-by-3 matrix, 3-by-3 on its right. The two groupings give the same exact answer. The direct row-column algorithm uses 16 against 12 scalar multiplications; these counts come from the shapes, not from measuring NumPy's implementation. Other algorithms can use different counts. In floating point the two groupings of 0.1 · 0.2 · 0.3 differ in the last digit, because each product is rounded.

# %% [markdown]
# ## Step 8: the transpose, the dot product and the outer product
#
# The cell transposes A, draws the lesson's figure, and computes `x^T y` and `x y^T` for two columns. It then shows the NumPy trap: `.T` does nothing to an array with one axis.
#
# **Say it aloud:** "A transpose"; "x transpose y is a number, x y transpose is a table."
#
# **Predict first:** the shape of `A.T`; the value of `x^T y` and the four entries of `x y^T` for x = (1, 2), y = (3, 4).

# %%
An = np.array(A)
print("A.T =", An.T.tolist(), "  shape", An.T.shape)
xc = np.array([[1], [2]])                      # <- edit me (a column, shape (2, 1))
yc = np.array([[3], [4]])                      # <- edit me
print("x^T y =", (xc.T @ yc).tolist(), "  shape", (xc.T @ yc).shape)
print("x y^T =", (xc @ yc.T).tolist(), "  shape", (xc @ yc.T).shape)
flat_x, flat_y = xc.ravel(), yc.ravel()
print("one-axis arrays: x.T.shape =", flat_x.T.shape, "  x @ y.T =", flat_x @ flat_y.T, "  np.outer:", np.outer(flat_x, flat_y).tolist())
print("(DS)^T =", (Dn @ Sn).T.tolist(), "   S^T D^T =", (Sn.T @ Dn.T).tolist(), "   D^T S^T =", (Dn.T @ Sn.T).tolist())
show(f023.fig_transpose(A, 2, 3))

# %% [markdown]
# **What to notice.** The shape reverses. With true columns (two axes) `x.T @ y` is a 1-by-1 table and `x @ y.T` is 2-by-2. With one-axis arrays both expressions give the number 11, because `.T` has nothing to swap; use `np.outer` for the table. The transpose of a product reverses the order: `(DS)^T` equals `S^T D^T`, not `D^T S^T`.

# %% [markdown]
# ## Step 9: a batch through one layer
#
# The cell stores examples as rows of X and neurons as rows of W, computes `X W^T + b`, draws the layout figure, and then shows the silent error of a bias stored as a column.
#
# **Say it aloud:** "X has one row for each example and one column for each feature; W has one row for each neuron."
#
# **Predict first:** the shape of `X @ W.T`. To which entries is `b[1]` added?

# %%
X = [[2, -1, 4],
     [1, 0, 2]]           # <- edit me: (examples, features)
W = [[1, 2, 0],
     [-1, 0, 3]]          # <- edit me: (neurons, features)
bias = [3, 1]             # <- edit me: one number for each neuron

Xn, Wn, bn = np.array(X), np.array(W), np.array(bias)
print("shapes:", Xn.shape, "@", Wn.T.shape, "->", (Xn @ Wn.T).shape)
print("right:\n", Xn @ Wn.T + bn)
if Xn.shape[0] == Wn.shape[0]:
    print("bias stored as a column, no error, wrong meaning:\n", Xn @ Wn.T + bn.reshape(-1, 1))
show(f023.fig_batch_layout(X, W, bias))

# %% [markdown]
# **What to notice.** Rows of the result are still examples; columns are neurons; the feature axis was summed. The bias is added down each column. Broadcasting aligns shapes from the right: each aligned pair must have equal lengths or include a length of 1, and missing leading axes count as length 1. Here `(2,)` aligns as `(1, 2)` against `(2, 2)`. When the number of examples happens to equal the number of neurons, a bias stored as a column broadcasts along rows and gives different numbers with no error. Add a third example to `X` and the wrong version can no longer be computed, which is why tests should use sizes that are all different.

# %% [markdown]
# ## Step 10: a plot you can change: any 2-by-2 matrix on a grid of points
#
# The cell applies a 2-by-2 matrix to a grid of points and to the unit square and draws before and after on the same axes. This is a new plot, not one of the lesson's figures.
#
# **Say it aloud:** "the columns of the matrix are where e one and e two land."
#
# **Predict first:** for `G = [[1, 1], [0, 1]]`, which points stay where they are?

# %%
G = np.array([[1.0, 1.0],
              [0.0, 1.0]])   # <- edit me: try [[0, -1], [1, 0]], [[2, 0], [0, 0.5]], [[1, 2], [2, 4]]
shift = np.array([0.0, 0.0])  # <- edit me: a nonzero shift makes the map affine

points = np.array([[i, j] for i in range(-2, 3) for j in range(-2, 3)], dtype=float)   # 25 points, one per row
moved = points @ G.T + shift                                                           # each row is G p + shift
square = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=float)
moved_square = square @ G.T + shift

fig, ax = plt.subplots(figsize=(6.5, 6.5))
ax.scatter(points[:, 0], points[:, 1], marker="o", facecolors="none", edgecolors="#555555", label="before")
ax.scatter(moved[:, 0], moved[:, 1], marker="x", color="#0072B2", label="after")
ax.plot(square[:, 0], square[:, 1], linestyle=":", color="#555555", label="unit square before")
ax.plot(moved_square[:, 0], moved_square[:, 1], linestyle="-", color="#D55E00", linewidth=2, label="unit square after")
ax.axhline(0, color="#bbbbbb", linewidth=0.8)
ax.axvline(0, color="#bbbbbb", linewidth=0.8)
ax.set_aspect("equal")
ax.set_xlabel("first coordinate")
ax.set_ylabel("second coordinate")
ax.set_title("A 2-by-2 matrix applied to a grid of points and to the unit square")
ax.legend(loc="upper left", fontsize=8)
plt.show()
print("e1 lands at", (G @ np.array([1.0, 0.0]) + shift).tolist(), "  e2 lands at", (G @ np.array([0.0, 1.0]) + shift).tolist())

# %% [markdown]
# **What to notice.** Evenly spaced points stay evenly spaced and stay on straight lines; the origin stays put unless `shift` is nonzero. For this G the points with second coordinate 0 do not move: G adds the second coordinate to the first, and theirs is zero. The line `points @ G.T` is the batch formula of step 9 with points as examples.

# %% [markdown]
# ## Step 11: the lesson's calculator program, unpacked
#
# The cell runs the lesson's three comprehensions and then the same three results with explicit loops.
#
# **Say it aloud:** "for each row i, the sum over j of A i j times x j."
#
# **Predict first:** in the `AB` comprehension, which index is summed and which two remain?

# %%
A = ((1, 2, 0), (-1, 0, 3))
B = ((1, 0), (0, 1), (1, -1))
x = (2, -1, 4)
Ax = tuple(sum(A[i][j] * x[j] for j in range(3)) for i in range(2))
AB = tuple(tuple(sum(A[i][j] * B[j][k] for j in range(3)) for k in range(2)) for i in range(2))
transpose = tuple(tuple(A[i][j] for i in range(2)) for j in range(3))
print(len(A), len(A[0]))
print(Ax)
print(AB)
print(transpose)

AB_loops = []
for i in range(2):
    row_entries = []
    for k in range(2):
        total = 0
        for j in range(3):
            total += A[i][j] * B[j][k]
        row_entries.append(total)
    AB_loops.append(tuple(row_entries))
print("with loops:", tuple(AB_loops), "  equal:", tuple(AB_loops) == AB)
print("zero vector:", tuple(sum(A[i][j] * 0 for j in range(3)) for i in range(2)))

# %% [markdown]
# **What to notice.** The output is the lesson's expected `2 3`, `(0, 10)`, `((1, 2), (2, -3))`, `((1, -1), (2, 0), (0, 3))`. The innermost `for`, attached to `sum`, is the summed index j; the outer two, i and k, are kept and become the row and the position within the row. The zero vector goes to zero, as it must under a linear map.

# %% [markdown]
# ## Try it 1
#
# Compute `Ax` by rows and by columns for `A = [[3, 0, -1], [2, 1, 4]]` and `x = (1, 2, -2)`. Do it on paper first. The next cell is the worked answer.

# %%
A1 = [[3, 0, -1], [2, 1, 4]]
x1 = [1, 2, -2]
by_rows = [sum(A1[i][j] * x1[j] for j in range(3)) for i in range(2)]
print("by rows: row 1 gives 3*1 + 0*2 + (-1)*(-2) = 5; row 2 gives 2*1 + 1*2 + 4*(-2) = -4 ->", by_rows)
by_columns = [0, 0]
for j in range(3):
    by_columns = [by_columns[i] + x1[j] * A1[i][j] for i in range(2)]
print("by columns: 1*(3, 2) + 2*(0, 1) + (-2)*(-1, 4) = (3, 2) + (0, 2) + (2, -8) ->", by_columns)
assert by_rows == by_columns == [5, -4]

# %% [markdown]
# ## Try it 2
#
# A sheet claims that `[[1, 2], [3, 4]]` times `[[5, 6], [7, 8]]` is `[[5, 12], [21, 32]]`. Name the error and give the correct product. Worked answer below.

# %%
M1, N1 = np.array([[1, 2], [3, 4]]), np.array([[5, 6], [7, 8]])
print("the sheet computed the entrywise product M * N:", (M1 * N1).tolist())
print("the matrix product M @ N, entry (1,1) = 1*5 + 2*7 = 19:", (M1 @ N1).tolist())
assert (M1 @ N1).tolist() == [[19, 22], [43, 50]]

# %% [markdown]
# ## Try it 3
#
# Two affine layers with nothing between them: `F(x) = A x + b` with `A = [[1, 2], [0, 1]]`, `b = (1, -1)`, then `G(y) = C y + d` with `C = [[2, 0], [1, 1]]`, `d = (0, 3)`. Find the single matrix and the single bias of the combined map and check them on 100 random integer inputs. Worked answer below.

# %%
A3, b3 = np.array([[1, 2], [0, 1]]), np.array([1, -1])
C3, d3 = np.array([[2, 0], [1, 1]]), np.array([0, 3])
M3, c3 = C3 @ A3, C3 @ b3 + d3
print("combined weight C A =", M3.tolist(), "   combined bias C b + d =", c3.tolist())
rng = np.random.default_rng(0)
inputs = rng.integers(-9, 10, size=(100, 2))
agree = all(np.array_equal(C3 @ (A3 @ v + b3) + d3, M3 @ v + c3) for v in inputs)
print("layer by layer equals the single affine map on 100 inputs:", agree)
assert agree and M3.tolist() == [[2, 4], [1, 3]] and c3.tolist() == [2, 3]

# %% [markdown]
# ## Try it 4
#
# Write the matrix R of a quarter turn anticlockwise from where it sends e1 and e2. Compute `R @ R` and the fourth power R⁴ = R R R R (a power of a square matrix is repeated matrix multiplication, not each entry raised to the power; `np.linalg.matrix_power(R, 4)` computes it). Does R commute with the reflection `H = [[1, 0], [0, -1]]`? Worked answer below.

# %%
R = np.array([[0, -1], [1, 0]])      # columns: e1 -> (0, 1), e2 -> (-1, 0)
H = np.array([[1, 0], [0, -1]])
print("R e1 =", (R @ np.array([1, 0])).tolist(), "  R e2 =", (R @ np.array([0, 1])).tolist())
print("R R =", (R @ R).tolist(), " (a half turn)   R^4 =", np.linalg.matrix_power(R, 4).tolist(), " (the identity)")
print("H R =", (H @ R).tolist(), "   R H =", (R @ H).tolist(), "   equal:", np.array_equal(H @ R, R @ H))
assert np.array_equal(np.linalg.matrix_power(R, 4), np.eye(2, dtype=int)) and not np.array_equal(H @ R, R @ H)

# %% [markdown]
# ## Try it 5
#
# Among all 2-by-2 matrices with entries -1, 0 or 1, what fraction of ordered pairs commute? Predict a number first. Then change the entry set to `(0, 1)` and predict again. Worked answer below.

# %%
entries = (-1, 0, 1)      # <- edit me: try (0, 1)


def mm(P, Q):
    return tuple(tuple(sum(P[i][j] * Q[j][k] for j in range(2)) for k in range(2)) for i in range(2))


all_matrices = [((a, b), (c, d)) for a, b, c, d in product(entries, repeat=4)]
count = sum(1 for P in all_matrices for Q in all_matrices if mm(P, Q) == mm(Q, P))
total_pairs = len(all_matrices) ** 2
print(f"{len(all_matrices)} matrices, {total_pairs} ordered pairs, {count} commute: fraction {Fraction(count, total_pairs)}"
      f" = {count / total_pairs:.4f}")
if entries == (-1, 0, 1):
    assert (len(all_matrices), count) == (81, 817)

# %% [markdown]
# **What to notice in the answers.** Try it 1: the row view and the column view regroup the same six products. Try it 2: an entrywise product never mixes a row with a column. Try it 3: two affine layers are one affine layer, with weight `C A` (the first layer on the right) and bias `C b + d` (the first bias passes through the second weight). Try it 4: reading a matrix from its columns; a rotation and a reflection do not commute. Try it 5: 817 of 6561 pairs, about one in eight; commuting is the exception.
#
# Back to the lesson: [023 Matrices composition and linear maps](../../prereq/lessons/03_linear_algebra/023_matrices_and_linear_maps.md).
