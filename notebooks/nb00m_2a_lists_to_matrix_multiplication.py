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
# # Notebook 0m-2A: From a Python list to matrix multiplication
#
# Companion to [Math Foundations 2A: From a list of numbers to matrix multiplication](../tutorial/00_math_foundations_2a_lists_to_matrix_multiplication.md).
# The lesson's code is `code/math/matmul_steps.py`. It holds two things: plain-Python helper functions (`dot`, `norm`, `cosine_similarity`, `shape_of`, `transpose`, `matvec`, `matmul`, `matmul_counting`, `identity`, `add_bias_rows`) and a dictionary `EXAMPLES` with the exact snippets printed in the lesson. This notebook imports that file (nothing is copied) and feeds its functions numbers you can change.
#
# **What you can tinker with**
# - the entries of every vector: `u`, `v` for adding and scaling, `a`, `b` for the dot product (each product and the running total are printed)
# - the two arrows whose dot product, lengths and cosine are drawn on a plane
# - the matrix `A` and the vector `x` of the matrix-times-vector example
# - the matrices `A` and `B` of the matrix product, and which entry `C[i][j]` is spelled out term by term
# - any pair of shapes for the shape rule, including pairs that do not fit
# - the bias vector that broadcasting adds to every row
# - the list of shapes whose multiplications are counted (plotted against `m*n*p`)
# - the weights, bias and inputs of a linear layer, and the query and key rows of an attention score table (drawn as a heatmap)
#
# Every value you can change is marked `# <- edit me`. Change it and re-run that cell (`Shift+Enter`).
#
# **Run time:** a few seconds on a laptop CPU. Nothing is written to disk.
#
# **How to use each step.** Before each code cell there is a plain-words description, a **Say it aloud** line (how to read the key expression out loud) and a **Predict first** prompt. Write your prediction on paper *before* you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code
#
# The lesson's file is in `code/math/`. We add that folder to Python's search path so `import matmul_steps` finds it. Importing only defines functions: it prints nothing and writes nothing.
#
# **Say it aloud:** "import matmul-steps as `ms`": "load the file `matmul_steps.py`, and let me reach what is inside it through the short name `ms`."

# %%
import sys
sys.path.insert(0, "../code/math")     # the lesson's script lives here

import math

import numpy as np
import matplotlib.pyplot as plt
import matmul_steps as ms
# %matplotlib inline

print("units in the lesson:", len(ms.EXAMPLES))
print("unit names:", ", ".join(ms.EXAMPLES))


def show_unit(name):
    """Print one of the lesson's snippets and, under it, exactly what it prints when run."""
    print("--- the lesson's snippet", repr(name))
    print(ms.EXAMPLES[name])
    print("--- what it prints")
    print(ms.run_unit(name), end="")


# %% [markdown]
# **What to notice.** `ms.EXAMPLES` is a dictionary: each name on the list is a key, and the value is the text of one small program from the lesson. `show_unit("dot")` prints that program and then runs it in a separate Python process, so you always see the lesson's own output next to the editable version below.

# %% [markdown]
# ## 2A.1 and 2A.2 A list of numbers is a vector; positions start at 0
#
# A **vector** here is nothing more than an ordered list of numbers. `len(v)` is how many entries it has. `v[0]` is the first entry, because Python counts positions from zero. `v[-1]` is the last entry. For a negative index, add `len(v)` once to get the offset from the start. If that offset is still negative, Python rejects it rather than counting from the end again.
#
# **Say it aloud:** `v[0]` is "v at zero" or "v sub zero". `len(v)` is "the length of v".
#
# **Predict first:** for the list below, what are `v[0]`, `v[-1]` and `v[len(v) - 1]`? What happens if you ask for `v[len(v)]`?

# %%
v = [3, 1, 4]                          # <- edit me: any list of numbers

print("v           =", v)
print("len(v)      =", len(v))
for i in range(len(v)):
    print(f"v[{i}] = {v[i]}    (the same entry counted from the end: v[{i - len(v)}] = {v[i - len(v)]})")
print("last entry  = v[len(v) - 1] =", v[len(v) - 1])
try:
    v[len(v)]
except IndexError as err:
    print(f"v[{len(v)}] -> IndexError: {err}")

# %% [markdown]
# **What to notice.** A list of length `n` has positions `0` to `n - 1`. Position `n` does not exist, and Python says so with `IndexError: list index out of range`. That one-off mistake is the most common indexing error you will make, so learn to read its message now.

# %% [markdown]
# ## 2A.3 Adding and scaling vectors
#
# To **add** two vectors, add the entries that sit at the same position. To **scale** a vector by a number `c`, multiply every entry by `c`. The lesson writes this four ways (index loop, `zip`, list comprehension, NumPy). Here the lesson's helper functions do the work, and we print each position so nothing is hidden.
#
# **Say it aloud:** `u[i] + v[i]` is "u at i plus v at i". `2 * u` on a NumPy array is "two times every entry of u".
#
# **Predict first:** write the sum and the scaled vector by hand. Then predict what plain Python prints for `u + v` when `u` and `v` are *lists* (it is not the sum).

# %%
u = [1, -2, 2]                         # <- edit me
v = [3, 0, -1]                         # <- edit me (keep the same length as u)
c = 2                                  # <- edit me: the scale factor

for i in range(len(u)):
    print(f"position {i}: {u[i]} + {v[i]} = {u[i] + v[i]}      {c} * {u[i]} = {c * u[i]}")
print("vector_add(u, v)   =", ms.vector_add(u, v))
print("vector_scale(c, u) =", ms.vector_scale(c, u))
print("NumPy: u + v =", (np.array(u) + np.array(v)).tolist(), "  c * u =", (c * np.array(u)).tolist())
print("plain lists: u + v =", u + v, " <- glued end to end, not added")

# %% [markdown]
# **What to notice.** For Python *lists*, `+` means "join the two lists". For NumPy *arrays of the same shape*, `+` means "add entry by entry". Different shapes can trigger repetition through broadcasting, as the next section shows. Check both type and shape before you trust a `+`.

# %% [markdown]
# ### Picture: adding two 2-entry vectors is walking one arrow, then the other
#
# A vector with two entries can be drawn as an arrow from `(0, 0)` to `(x, y)`. The lesson can only describe this; here it is drawn from your numbers.
#
# **Predict first:** where does the arrow for `p + q` end?

# %%
p = [3, 1]                             # <- edit me (two entries so it can be drawn)
q = [1, 2]                             # <- edit me
k = 2                                  # <- edit me: scale factor for the right-hand picture


def arrow(ax, start, end, colour, label):
    ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="-|>", color=colour, lw=2))
    ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2, label, color=colour, fontsize=10)


def frame(ax, points, title):
    xs = [0] + [pt[0] for pt in points]
    ys = [0] + [pt[1] for pt in points]
    ax.set_xlim(min(xs) - 1, max(xs) + 1)
    ax.set_ylim(min(ys) - 1, max(ys) + 1)
    ax.axhline(0, color="#999999", lw=0.6)
    ax.axvline(0, color="#999999", lw=0.6)
    ax.grid(True, lw=0.3, color="#dddddd")
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)


s = ms.vector_add(p, q)
kp = ms.vector_scale(k, p)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
arrow(ax[0], (0, 0), p, "#1f5fa8", f"p={p}")
arrow(ax[0], p, s, "#c2541b", f"q={q}")
arrow(ax[0], (0, 0), s, "#2a7f3f", f"p+q={s}")
frame(ax[0], [p, s], "add: walk p, then walk q")
arrow(ax[1], (0, 0), kp, "#c2541b", f"{k}*p={kp}")
arrow(ax[1], (0, 0), p, "#1f5fa8", f"p={p}")
frame(ax[1], [p, kp], "scale: same direction, length times |k|")
plt.tight_layout(); plt.show()
print("p + q =", s, "   k * p =", kp)

# %% [markdown]
# **What to notice.** The green arrow ends where you arrive after walking `p` and then `q`. Scaling keeps the arrow on the same line through the origin; a negative `k` flips it to point the other way.

# %% [markdown]
# ## 2A.4 Length mismatch: silent in `zip`, loud in the helper and in NumPy
#
# `zip(u, w)` pairs entries until the *shorter* list runs out and then stops without a word. The lesson's `check_same_length` refuses instead.
#
# **Say it aloud:** "zip u and w" is "walk both lists together, one pair at a time".
#
# **Predict first:** how many pairs does `zip` make from the two lists below? Which entry of `u` is silently dropped?

# %%
u = [1, -2, 2]                         # <- edit me
w = [10, 20]                           # <- edit me: make it the same length as u and see every error vanish

print("zip pairs:", list(zip(u, w)), "->", [a + b for a, b in zip(u, w)])
for label, attempt in (("ms.vector_add", lambda: ms.vector_add(u, w)),
                       ("zip(strict=True)", lambda: [a + b for a, b in zip(u, w, strict=True)]),
                       ("NumPy", lambda: np.array(u) + np.array(w))):
    try:
        print(f"{label}: {attempt()}")
    except ValueError as err:
        print(f"{label}: ValueError: {str(err).strip()}")

# %% [markdown]
# **What to notice.** For the lengths used here, three of the four ways tell you the entry counts differ; plain `zip` does not. Try `w = [10]`: NumPy repeats the single entry through broadcasting, while the helper and consumed strict `zip` still refuse. Use the helper or strict `zip` when vector addition requires equal entry counts; NumPy addition alone does not check that rule.
#
# An array **axis** is a direction along which an index varies. A vector array needs one index to select a number, so it has one axis. Its **shape** lists the axis sizes: `(3,)` means one axis with three entries. The comma makes it a one-item tuple.

# %% [markdown]
# ## 2A.5 The dot product: multiply matching entries, then add
#
# The **dot product** of two vectors of the same length is one number: multiply entry 0 by entry 0, entry 1 by entry 1, and so on, then add all the products.
#
# **Say it aloud:** `a · b` is "a dot b". The loop line `total = total + product` is "total becomes total plus product".
#
# **Predict first:** write the three products and the running total after each one.

# %%
a = [1, 2, 3]                          # <- edit me
b = [4, 5, 6]                          # <- edit me (same length as a)

total = 0
for i in range(ms.check_same_length(a, b)):
    product = a[i] * b[i]
    total = total + product
    print(f"i = {i}: {a[i]} * {b[i]} = {product:>4}   running total = {total}")
print("by the loop     :", total)
print("ms.dot(a, b)    :", ms.dot(a, b))
print("np.dot(a, b)    :", np.dot(a, b), "   a @ b:", np.array(a) @ np.array(b))

# %% [markdown]
# **What to notice.** Two lists go in, one number comes out. The loop, the lesson's `dot`, `np.dot` and the `@` operator all agree. Everything else in this notebook (matrix times vector, matrix times matrix, a linear layer, attention scores) is this one operation done many times.

# %% [markdown]
# ## 2A.6, 2A.7 and 2A.8 Sign of the dot product, length, and cosine similarity
#
# Three facts, one picture:
# - the **geometric length** (norm) of `v` is the square root of `v · v`; `len(v)` counts entries instead;
# - the **sign** of `a · b` says whether the arrows point broadly the same way (positive), at a right angle (zero) or broadly opposite ways (negative);
# - **cosine similarity** divides the dot product by both norms, which removes the effect of geometric length and leaves only direction. For nonzero vectors, it is between -1 and 1 in exact arithmetic. Floating-point rounding can put it slightly outside that interval.
#
# For the first pair, `a · a = 2*2 + 1*1 = 5` and `b · b = 4*4 + 2*2 = 20`. Their norms are `sqrt(5)` and `sqrt(20)`. Both entry counts are two. The decimal norms and cosines printed below are rounded to four places; angles are rounded to one place. The `max` and `min` inside `acos` keep the rounded cosine in its valid input interval before converting it to an angle.
#
# **Say it aloud:** `‖v‖` is "the norm of v" or "the length of v". `cos(a, b) = a·b / (‖a‖ ‖b‖)` is "cosine of a and b equals a dot b, over norm a times norm b".
#
# **Predict first:** for each `b` in the list, will `a · b` be positive, zero or negative? Which pairs have cosine exactly 1 or exactly -1?

# %%
a = [2, 1]                             # <- edit me (two entries so it can be drawn)
others = [[4, 2], [-1, 2], [-2, -1], [3, -1]]   # <- edit me: the vectors compared with a

print(f"a = {a}:  a·a = {ms.dot(a, a)},  norm = sqrt(a·a) ≈ {ms.norm(a):.4f}")
fig, axes = plt.subplots(1, len(others), figsize=(3.3 * len(others), 3.5))
for ax, b in zip(np.atleast_1d(axes), others):
    d, cos = ms.dot(a, b), ms.cosine_similarity(a, b)
    angle = math.degrees(math.acos(max(-1.0, min(1.0, cos))))
    print(f"b = {str(b):<9} a·b = {d:>4}   ‖b‖ = {ms.norm(b):.4f}   cosine = {cos:+.4f}   angle = {angle:6.1f} degrees")
    arrow(ax, (0, 0), b, "#c2541b", f"b={b}")
    arrow(ax, (0, 0), a, "#1f5fa8", f"a={a}")
    frame(ax, [a, b], f"a·b = {d}, cos = {cos:+.2f}")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Doubling `b` doubles the dot product but leaves the cosine unchanged: try replacing one `b` by twice itself. A zero dot product means a right angle between the arrows. The lesson's 3-4-5 example is `ms.norm([3, 4])`; the next cell runs the lesson's own snippets so you can compare.

# %%
show_unit("norm")
show_unit("cosine")

# %% [markdown]
# ### Picture: cosine similarity as you turn one arrow all the way round
#
# Keep `a` fixed and turn a second arrow of fixed length through a full circle. The dot product rises and falls; divided by the lengths it is exactly the cosine of the angle between them.

# %%
a = [3, 4]                             # <- edit me
length_b = 2.0                         # <- edit me: how long the turning arrow is

base = math.atan2(a[1], a[0])
angles = np.linspace(0, 360, 181)
dots = [ms.dot(a, [length_b * math.cos(base + math.radians(t)), length_b * math.sin(base + math.radians(t))])
        for t in angles]
cosines = [d / (ms.norm(a) * length_b) for d in dots]
fig, ax = plt.subplots(figsize=(7, 3))
ax.plot(angles, dots, label="dot product a·b")
ax.plot(angles, cosines, label="cosine similarity")
ax.axhline(0, color="#999999", lw=0.6)
ax.set(xlabel="angle between a and b (degrees)", xticks=range(0, 361, 45))
ax.legend(); plt.show()
print(f"largest sampled dot ≈ {max(dots):.3f};  ‖a‖ * ‖b‖ ≈ {ms.norm(a) * length_b:.3f};  "
      f"largest sampled cosine ≈ {max(cosines):.3f}, smallest ≈ {min(cosines):.3f}")

# %% [markdown]
# **What to notice.** Change `length_b`: the dot-product curve stretches, the cosine curve does not move. That is why similarity search uses the cosine when only direction should count. The printed extrema are rounded to three decimal places.

# %% [markdown]
# ## 2A.9, 2A.10 and 2A.11 A list of lists is a matrix; ragged lists; transpose
#
# A **matrix** is a list of rows, and every row is a list of the same length. Its **shape** is `(rows, columns)`. `A[i]` is row `i`; `A[i][j]` is the entry in row `i`, column `j`. A column has to be collected: `[row[j] for row in A]`. The **transpose** swaps the two positions: entry `[i][j]` moves to `[j][i]`, so rows become columns.
#
# A NumPy matrix needs two indices to select a number: axis 0 counts rows, and axis 1 counts columns. A vector shape `(3,)`, a row-matrix shape `(1, 3)` and a column-matrix shape `(3, 1)` hold the same entry count but differ in their axes. Keep at least one row and one column in this cell. Although `[[]]` has shape `(1, 0)`, the list helper transposes it to `[]`, losing the intended `(0, 1)` shape; a second helper call raises `ValueError`. NumPy retains the empty shape and can transpose it back.
#
# **Say it aloud:** `A[1][2]` is "A at one, two": row one, column two, both counted from zero. `A.T` is "A transpose".
#
# **Predict first:** what is the shape of `A`? Of its transpose? What does `shape_of` do if one row is shorter?

# %%
A = [[1, 2, 0],
     [-1, 0, 3]]                       # <- edit me: delete one number from a row to make it ragged
i, j = 1, 2                            # <- edit me: which entry to read

try:
    rows, cols = ms.shape_of(A)
    print("shape_of(A) =", (rows, cols), "-> rows =", rows, ", columns =", cols)
    print(f"row {i}: A[{i}] =", A[i])
    print(f"column {j}: [row[{j}] for row in A] =", [row[j] for row in A])
    print(f"entry A[{i}][{j}] =", A[i][j])
    T = ms.transpose(A)
    print("transpose(A) =", T, " shape", ms.shape_of(T))
    print(f"check: T[{j}][{i}] = {T[j][i]} equals A[{i}][{j}] = {A[i][j]}:", T[j][i] == A[i][j])
    print("reshape is NOT transpose:", np.array(A).reshape(cols, rows).tolist(), "vs", np.array(A).T.tolist())
except ValueError as err:
    print("ValueError:", err)

# %% [markdown]
# **What to notice.** `reshape` keeps the numbers in reading order and only moves the row breaks; transpose moves the numbers. They have the same shape and different contents. With a ragged list (rows of different lengths) the lesson's `shape_of` stops with a message naming the offending row, which is what you want before any arithmetic.

# %% [markdown]
# ## 2A.12 and 2A.13 Matrix times vector: one dot product per row
#
# `A @ x` takes each row of `A`, dots it with `x`, and collects the answers. So `A` must have as many **columns** as `x` has entries, and the result has as many entries as `A` has **rows**.
#
# **Say it aloud:** `y = A x` is "y equals A times x" or "A applied to x". `y[i]` is "row i of A, dot x".
#
# **Predict first:** compute each row's dot product by hand. Then predict the error if `x` loses its last entry.

# %%
A = [[1, 2, 0],
     [-1, 0, 3]]                       # <- edit me
x = [2, -1, 4]                         # <- edit me: remove an entry to see the shape error

print("shape of A:", ms.shape_of(A), "  length of x:", len(x))
try:
    y = ms.matvec(A, x)
    for i, row in enumerate(A):
        terms = " + ".join(f"({row[k]})*({x[k]})" for k in range(len(x)))
        print(f"y[{i}] = row {i} · x = {terms} = {y[i]}")
    print("matvec(A, x) =", y, "   NumPy A @ x =", (np.array(A) @ np.array(x)).tolist())
except ValueError as err:
    print("lesson helper -> ValueError:", err)
    try:
        np.array(A) @ np.array(x)
    except ValueError as err2:
        print("NumPy         -> ValueError:", err2)

# %% [markdown]
# **What to notice.** A matrix with shape `(m, n)` turns a vector of length `n` into a vector of length `m`. When the sizes do not fit, read NumPy's message for the two numbers it names: they are the column count of `A` and the length of `x`.

# %% [markdown]
# ## 2A.14 Matrix times matrix: entry `[i][j]` is row `i` of A dotted with column `j` of B
#
# `C = A @ B` is a table of dot products. To fill the cell in row `i`, column `j` of `C`: take row `i` of `A`, take column `j` of `B`, dot them.
#
# **Say it aloud:** `C[i][j] = sum over k of A[i][k] * B[k][j]` is "C i j equals the sum, over k, of A i k times B k j". The middle index `k` is the one that is "used up".
#
# **Predict first:** compute the whole product by hand, one cell at a time.

# %%
A = [[1, 2, 0],
     [0, 1, -1]]                       # <- edit me
B = [[1, 0],
     [0, 1],
     [2, 3]]                           # <- edit me (rows of B must equal columns of A)
hi_row, hi_col = 0, 1                  # <- edit me: the cell of C drawn in colour below

C = ms.matmul(A, B)
for i in range(len(C)):
    for j in range(len(C[0])):
        column = [row[j] for row in B]
        terms = " + ".join(f"({A[i][k]})*({column[k]})" for k in range(len(column)))
        print(f"C[{i}][{j}] = row {i} of A {A[i]} · column {j} of B {column} = {terms} = {C[i][j]}")
print("C =", C, "  shape", ms.shape_of(C))
print("NumPy agrees:", np.array_equal(np.array(C), np.array(A) @ np.array(B)))


def draw_matrix(ax, M, title, highlight):
    rows, cols = ms.shape_of(M)
    for r in range(rows):
        for col in range(cols):
            on = highlight(r, col)
            ax.add_patch(plt.Rectangle((col, rows - 1 - r), 1, 1, facecolor="#ffd9a8" if on else "white",
                                       edgecolor="#333333", lw=1))
            ax.text(col + 0.5, rows - 0.5 - r, str(M[r][col]), ha="center", va="center", fontsize=13,
                    fontweight="bold" if on else "normal")
    ax.set_xlim(-0.1, cols + 0.1); ax.set_ylim(-0.1, rows + 0.1)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=10)


fig, ax = plt.subplots(1, 3, figsize=(9.5, 3.2))
draw_matrix(ax[0], A, f"A {ms.shape_of(A)}: row {hi_row}", lambda r, col: r == hi_row)
draw_matrix(ax[1], B, f"B {ms.shape_of(B)}: column {hi_col}", lambda r, col: col == hi_col)
draw_matrix(ax[2], C, f"C = A @ B {ms.shape_of(C)}: C[{hi_row}][{hi_col}]", lambda r, col: (r, col) == (hi_row, hi_col))
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The coloured row of `A` and the coloured column of `B` have the same number of entries; that is the only requirement. The coloured cell of `C` sits where that row and that column "cross". Change `hi_row` and `hi_col` and watch the colours move together.

# %% [markdown]
# ## 2A.15 The shape rule: `(m, n) @ (n, p) -> (m, p)`
#
# Before you multiply, check shapes on paper: the two **inner** numbers must be equal, and the result takes the two **outer** numbers.
#
# **Say it aloud:** "m by n, times n by p, gives m by p."
#
# **Predict first:** for each pair below, say "fits, result is ..." or "does not fit, because ...".

# %%
pairs = [((2, 3), (3, 2)), ((3, 2), (2, 3)), ((5, 3), (3, 7)), ((2, 3), (2, 3)), ((4, 1), (1, 4))]   # <- edit me

for a_shape, b_shape in pairs:
    try:
        print(f"{a_shape} @ {b_shape} -> {ms.matmul_shape(a_shape, b_shape)}")
    except ValueError as err:
        print(f"{a_shape} @ {b_shape} -> ValueError: {err}")

# %% [markdown]
# **What to notice.** Two matrices of the *same* non-square shape cannot be multiplied, although they can be added. Swapping the order can change the result's shape, or turn a product that fits into one that does not.

# %% [markdown]
# ## 2A.16, 2A.17 and 2A.18 Order matters; `*` is not `@`; the identity matrix
#
# Three short facts about square matrices:
# - `A @ B` and `B @ A` are usually different matrices;
# - `A * B` on NumPy arrays multiplies entry by entry, which is a different operation from `A @ B`;
# - the **identity** matrix `I` (ones on the diagonal, zeros elsewhere) changes nothing: `I @ A` equals `A` and `A @ I` equals `A`.
#
# **Say it aloud:** `A @ B` is "A matmul B" or "A times B"; `A * B` is "A times B, elementwise". Say the word "elementwise" every time, so you never confuse the two.
#
# **Predict first:** compute `A @ B`, `B @ A` and `A * B` for the matrices below.

# %%
A = [[1, 2],
     [3, 4]]                           # <- edit me (keep both square and the same size)
B = [[0, 1],
     [1, 0]]                           # <- edit me

AB, BA = ms.matmul(A, B), ms.matmul(B, A)
print("A @ B =", AB)
print("B @ A =", BA)
print("same?  ", AB == BA)
print("A * B (elementwise, NumPy) =", (np.array(A) * np.array(B)).tolist())
I = ms.identity(len(A))
print("identity =", I)
print("I @ A == A:", ms.matmul(I, A) == A, "   A @ I == A:", ms.matmul(A, I) == A)

# %% [markdown]
# **What to notice.** With the lesson's `B`, multiplying on the right swaps the *columns* of `A` and multiplying on the left swaps its *rows*: the order decides which. Now set `B` to the identity `[[1, 0], [0, 1]]` and re-run: the two products become equal, because the identity commutes with everything.

# %% [markdown]
# ## 2A.19 Broadcasting: adding one bias vector to every row
#
# When a matrix of shape `(m, n)` is added to a vector of length `n`, NumPy adds the vector to **every row**. This is called broadcasting. The lesson's `add_bias_rows` does the same with a plain loop.
#
# **Say it aloud:** "X plus b, broadcast over the rows."
#
# **Predict first:** what is the result's shape? What is its first row?

# %%
X = [[1, 2, 3],
     [4, 5, 6]]                        # <- edit me
b = [10, 20, 30]                       # <- edit me (one number per column of X)

out = ms.add_bias_rows(X, b)
for row, new_row in zip(X, out):
    print(f"{row} + {b} = {new_row}")
Xa, ba = np.array(X), np.array(b)
print("NumPy shapes:", Xa.shape, "+", ba.shape, "->", (Xa + ba).shape, "  equal to the loop:", (Xa + ba).tolist() == out)
col = np.arange(1, len(b) + 1).reshape(-1, 1)
print("pitfall: a column", col.shape, "plus a row", ba.shape, "silently makes", (col + ba).shape)

# %% [markdown]
# **What to notice.** The last line is a common silent bug: a column of shape `(n, 1)` plus a vector of shape `(n,)` produces an `(n, n)` table instead of an error. Print shapes whenever you add arrays of different shapes.

# %% [markdown]
# ## 2A.20 and the Do block: counting multiplications
#
# The three nested loops of a matrix product multiply two numbers once per `(i, j, k)` triple. So an `(m, n) @ (n, p)` product costs `m * n * p` scalar multiplications. `ms.matmul_counting` returns the product **and** the count; `ms.experiment` prints the lesson's table.
#
# **Say it aloud:** "m times n times p multiplications."
#
# **Predict first:** for each `(m, n, p)` in the list, compute `m * n * p` before you run the cell.

# %%
shapes = [(2, 3, 2), (3, 2, 3), (1, 4, 1), (4, 1, 4), (4, 6, 4), (8, 12, 8)]   # <- edit me: (m, n, p) triples

print(ms.experiment(shapes), end="")

sizes = list(range(1, 21))             # <- edit me: square sizes n for the plot
counted = [ms.matmul_counting(ms.identity(n), ms.identity(n))[1] for n in sizes]
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].plot(sizes, counted, "o-", label="counted")
ax[0].plot(sizes, [n ** 3 for n in sizes], "--", label="n**3")
ax[0].set(xlabel="n (square n-by-n matrices)", ylabel="multiplications", title="linear axes")
ax[0].legend()
ax[1].loglog(sizes, counted, "o-")
ax[1].set(xlabel="n", title="log-log axes: a straight line of slope 3")
plt.tight_layout(); plt.show()
n0 = 5                                 # <- edit me: the size that is doubled
c_small = ms.matmul_counting(ms.identity(n0), ms.identity(n0))[1]
c_big = ms.matmul_counting(ms.identity(2 * n0), ms.identity(2 * n0))[1]
print(f"n = {n0}: {c_small} multiplications;  n = {2 * n0}: {c_big};  ratio = {c_big / c_small:g}")

# %% [markdown]
# **What to notice.** The counted column equals `m*n*p` on every line. The last line of the table shows that `(AB)C` and `A(BC)` give the same matrix but can cost different amounts of work: the grouping does not change the answer, only the bill. For square matrices, doubling the size multiplies the work by eight.

# %% [markdown]
# ## 2A.21 Where this shows up later: a linear layer
#
# A **linear layer** computes `y = W x + b`: a matrix times a vector, plus a bias vector. With a batch of inputs stacked as the rows of `X`, the same layer is `Y = X @ W.T + b` (one matrix product, then broadcasting).
#
# **Say it aloud:** "y equals W x plus b." For the batch: "Y equals X times W transpose, plus b."
#
# **Predict first:** `W` has shape (2, 3). How many numbers go in, how many come out? What is the shape of `Y` for a batch of four inputs?

# %%
W = [[0.5, -1.0, 2.0],
     [1.0, 0.0, -0.5]]                 # <- edit me: weights, shape (outputs, inputs)
b = [0.5, -1.0]                        # <- edit me: one bias per output
X = [[2.0, 1.0, 3.0],
     [1.0, 0.0, 0.0],
     [0.0, 2.0, -2.0],
     [1.0, 1.0, 1.0]]                  # <- edit me: one input per row

print("W shape", ms.shape_of(W), " X shape", ms.shape_of(X), " W.T shape", ms.shape_of(ms.transpose(W)))
print("one input at a time:")
for x in X:
    Wx = ms.matvec(W, x)
    print(f"  x = {x}:  W x = {Wx},  W x + b = {ms.vector_add(Wx, b)}")
Y = ms.add_bias_rows(ms.matmul(X, ms.transpose(W)), b)
print("whole batch, Y = X @ W.T + b, shape", ms.shape_of(Y))
for row in Y:
    print("  ", row)
print("NumPy agrees:", np.allclose(Y, np.array(X) @ np.array(W).T + np.array(b)))

# %% [markdown]
# **What to notice.** Row `r` of `Y` equals the single-input answer for row `r` of `X`. The batch form is not a new idea; it is the same dot products arranged so one `@` does them all. The lesson's `linear` and `batch` units check the same numbers against `torch.nn.Linear`; run `show_unit("linear")` in a new cell to see it (it starts PyTorch, so it takes a couple of seconds). In `show_unit("batch")`, `dtype=torch.float32` selects floating-point storage with 32 bits per entry. The conversion matches the NumPy arrays to the layer's weight type; `dtype` describes number storage, not shape.

# %% [markdown]
# ## 2A.22 Where this shows up later: attention scores
#
# Attention compares every **query** row with every **key** row using a dot product. Put the queries in the rows of `Q` and the keys in the rows of `K`; then the whole table of scores is `S = Q @ K.T`, and `S[i][j]` is "query `i` dot key `j`".
#
# **Say it aloud:** "S equals Q times K transpose." `S[i][j]`: "how well query i matches key j".
#
# **Predict first:** fill in the score table by hand. Which key does each query match best?

# %%
Q = [[1, 0],
     [0, 1],
     [1, 1]]                           # <- edit me: one query per row
K = [[1, 0],
     [1, 1],
     [-1, 2]]                          # <- edit me: one key per row (same width as Q)

S = ms.matmul(Q, ms.transpose(K))
for i, row in enumerate(S):
    best = max(range(len(row)), key=lambda j: row[j])
    print(f"query {i} {Q[i]}: scores {row}  -> best key is {best} {K[best]}")
print("shape of S:", ms.shape_of(S), "= (number of queries, number of keys)")

fig, ax = plt.subplots(figsize=(3.6, 3.2))
im = ax.imshow(S, cmap="RdBu", vmin=-max(map(abs, sum(S, []))) or -1, vmax=max(map(abs, sum(S, []))) or 1)
for i in range(len(S)):
    for j in range(len(S[0])):
        ax.text(j, i, f"{S[i][j]:g}", ha="center", va="center")
ax.set(xlabel="key j", ylabel="query i", xticks=range(len(K)), yticks=range(len(Q)), title="S = Q @ K.T")
plt.colorbar(im, ax=ax, fraction=0.046); plt.show()

# %% [markdown]
# **What to notice.** Each cell of the heatmap is one dot product, so its sign and size read exactly as in the arrow pictures above: large and positive means "points the same way". Chapter 6 turns each row of this table into weights that sum to 1; Notebook 6 (`nb06_attention_by_hand`) continues from here.

# %% [markdown]
# ## Try it
#
# Each exercise: change the values, **write your prediction first**, then run the answer cell below it.
#
# ### Try 1: make two vectors perpendicular
# Choose the missing entry `t` so that `[2, 1, t]` and `[1, 4, 2]` have dot product zero.

# %%
first, second_known = [2, 1], [1, 4, 2]            # <- edit me
# worked answer: the first two products are fixed; the third must cancel them.
fixed = ms.dot(first, second_known[:2])
t = -fixed / second_known[2]
print(f"the first two products add to {fixed}; so t * {second_known[2]} must be {-fixed}; t = {t}")
print("check: dot =", ms.dot(first + [t], second_known), "  cosine =", ms.cosine_similarity(first + [t], second_known))

# %% [markdown]
# ### Try 2: predict a shape through a chain
# A batch `X` of shape (4, 3) goes through `W1` of shape (5, 3) and then `W2` of shape (2, 5), each used as `X @ W.T`. Predict every intermediate shape.

# %%
x_shape, w1_shape, w2_shape = (4, 3), (5, 3), (2, 5)    # <- edit me
h_shape = ms.matmul_shape(x_shape, w1_shape[::-1])      # W1.T has the reversed shape
y_shape = ms.matmul_shape(h_shape, w2_shape[::-1])
print(f"X {x_shape} @ W1.T {w1_shape[::-1]} -> {h_shape};  then @ W2.T {w2_shape[::-1]} -> {y_shape}")
print("multiplications:", x_shape[0] * x_shape[1] * w1_shape[0], "+", h_shape[0] * h_shape[1] * w2_shape[0])

# %% [markdown]
# ### Try 3: find a matrix that commutes with `A`
# For `A = [[1, 2], [3, 4]]`, find a `B` other than the identity with `A @ B == B @ A`. Hint: try `A` itself, or `A @ A`, or a multiple of the identity.

# %%
A = [[1, 2], [3, 4]]                               # <- edit me
candidates = {"A itself": A, "A @ A": ms.matmul(A, A), "5 * identity": [[5, 0], [0, 5]], "swap [[0,1],[1,0]]": [[0, 1], [1, 0]]}
for name, B in candidates.items():
    print(f"{name:<20} A@B = {ms.matmul(A, B)}  B@A = {ms.matmul(B, A)}  commute: {ms.matmul(A, B) == ms.matmul(B, A)}")

# %% [markdown]
# ### Try 4: which grouping of a chain is cheaper?
# For `A` (10, 2), `B` (2, 10), `C` (10, 2), count the multiplications of `(A B) C` and of `A (B C)` by the shape rule, then let the counting function confirm.

# %%
sa, sb, sc = (10, 2), (2, 10), (10, 2)             # <- edit me
ones = lambda shape: [[1] * shape[1] for _ in range(shape[0])]
A, B, C = ones(sa), ones(sb), ones(sc)
AB, c1 = ms.matmul_counting(A, B); left, c2 = ms.matmul_counting(AB, C)
BC, c3 = ms.matmul_counting(B, C); right, c4 = ms.matmul_counting(A, BC)
print(f"(AB)C: {sa[0]}*{sa[1]}*{sb[1]} + {sa[0]}*{sb[1]}*{sc[1]} = {c1} + {c2} = {c1 + c2}")
print(f"A(BC): {sb[0]}*{sb[1]}*{sc[1]} + {sa[0]}*{sa[1]}*{sc[1]} = {c3} + {c4} = {c3 + c4}")
print("same result:", left == right)

# %% [markdown]
# ### Try 5: change one key and predict the new score column
# In the attention example, replace key 2 by `[2, -1]`. Only one column of `S` changes. Which one, and to what?

# %%
Q = [[1, 0], [0, 1], [1, 1]]
K_old = [[1, 0], [1, 1], [-1, 2]]
changed, new_key = 2, [2, -1]                      # <- edit me
K_new = [row[:] for row in K_old]; K_new[changed] = new_key
S_old, S_new = ms.matmul(Q, ms.transpose(K_old)), ms.matmul(Q, ms.transpose(K_new))
for i in range(len(Q)):
    print(f"query {i}: before {S_old[i]}  after {S_new[i]}")
print("columns that changed:", [j for j in range(len(K_old)) if any(S_old[i][j] != S_new[i][j] for i in range(len(Q)))])

# %% [markdown]
# **Where next.** Return to the lesson's "Check yourself" block and answer it without the notebook. Then continue with [Math Foundations 2: linear algebra](../tutorial/00_math_foundations_2_linear_algebra.md).
