# 023 Matrices composition and linear maps

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows the section down: how to say each formula aloud, how to think about it, the arithmetic by hand with no step skipped, the same calculation in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file and it prints the output shown under it.

Three things about the Python in this layer. First, the snippets use `for` loops before any library, so that every multiplication is visible. Second, they then repeat the calculation with **NumPy**, the Python library for arrays of numbers that every machine-learning codebase uses; the course studies NumPy in detail from lesson 061, and here each NumPy feature is explained at the place where it first appears. Third, Python counts positions from zero while the mathematics counts from one, and every snippet says which count it is using.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means (tuples, comprehensions, `try`/`except`, `itertools.product`, `all`).

## Prerequisites

Complete lessons 021–022. You need vectors, dot products, indexed sums, and function composition. Lessons 008 and 012 distinguished affine formulas and simultaneous equations. Here a matrix describes several weighted sums together. We will define multiplication from that action rather than from a rule to memorize without its meaning.

## Learning goals

Read matrix entries and shapes. Calculate matrix-vector and matrix-matrix products and explain their input/output dimensions. Distinguish linear maps from affine maps. Use identity matrices and transposes correctly. Translate a small batch of examples into consistent matrix shapes without treating a table's layout as self-explanatory.

## Rows and columns give an entry two addresses

An **m-by-n real matrix** is a rectangular array with m rows and n columns. We write `A∈ℝ^(m×n)`. Its entry `A_(i,j)` is in row i and column j; the row index comes first. Here m and n are positive integers, with mathematical indices starting at one. A matrix is **square** when m=n.

Consider:

```text
A = [ 1  2  0 ]
    [−1  0  3 ].
```

Its shape is 2-by-3. The entry A_(2,3) is three. Its second row is `(−1,0,3)`, and its second column is `(2,0)` written vertically. Row and column lengths differ because the matrix need not be square. Equality of matrices requires the same shape and equality of every corresponding entry.

Matrices of the same shape add entrywise. Multiplication by a scalar multiplies every entry. The zero matrix of a specified shape has zero in every position. These operations follow the vector pattern, but the two indices retain the row-and-column structure. Adding matrices of shapes 2-by-3 and 3-by-2 is undefined under ordinary matrix addition, even though both contain six numbers.

### Step by step: reading a matrix, its shape and its entries

This section defines five things: a matrix, its shape, an entry and its address, equality of matrices, and the two entrywise operations (addition and multiplication by a scalar). We take them one at a time.

#### The object and its shape

**Say it aloud.** `A∈ℝ^(m×n)` has two readings.

- Symbol by symbol: "A is in R m by n."
- By meaning: "A is a table of real numbers with m rows and n columns."

Say "m **by** n", not "m times n". The words "m times n" name one number, the count of entries. The shape is a pair of numbers in a fixed order: rows first, then columns. A 2-by-3 matrix and a 3-by-2 matrix both hold six numbers and they are different kinds of object.

**How to think about it.** Ask these questions in this order whenever a matrix appears.

1. *What kind of object is it?* A rectangular table of numbers. It is one object, in the same way that a vector is one object made of several components.
2. *What is its shape?* Count the rows (horizontal lines of numbers), then the columns (vertical lines of numbers). For the lesson's A the rows are `(1, 2, 0)` and `(−1, 0, 3)`: two rows. Each row holds three numbers: three columns. The shape is 2-by-3.
3. *What is fixed and what varies?* The shape is fixed. The entries are the data.
4. *What would break it?* Rows of different lengths. Then the object is not a rectangle and it is not a matrix.
5. *What is the smallest example?* A 1-by-1 matrix `[5]`: one row, one column, one entry.
6. *What is it not saying?* A table does not say what its rows and columns mean. The same 2-by-3 table can be two examples with three features each, or a map from three inputs to two outputs. The meaning comes from how the table is used. The last content section of this lesson returns to this.

#### An entry and its address

**Say it aloud.** `A_(i,j)` has two readings.

- Symbol by symbol: "A sub i j", or "A i j".
- By meaning: "the entry of A in row i, column j."

The row index always comes first. A way to remember the order: it is the order of the shape, "rows by columns". Do not say "A sub 2 3" while pointing at column 2, row 3; in a matrix that is not square that address may not even exist.

**By hand, every step.** Find `A_(2,3)` in

```text
A = [ 1  2  0 ]
    [−1  0  3 ].
```

1. The first index is 2, so go to row 2. Count rows from the top: row 1 is `(1, 2, 0)`, row 2 is `(−1, 0, 3)`. (Rule: the first index names the row.)
2. The second index is 3, so inside row 2 go to position 3. Count from the left: position 1 holds −1, position 2 holds 0, position 3 holds 3. (Rule: the second index names the column.)
3. So `A_(2,3) = 3`.
4. Check by a different route: go to the column first. Column 3 is the third number of every row, read downward: 0 from row 1 and 3 from row 2, so column 3 is `(0, 3)` written vertically. Its second number is 3. Both routes reach the same cell.

Now find `A_(3,2)`. Step 1 asks for row 3. The matrix has two rows. There is no row 3, so `A_(3,2)` does not exist. Swapping the two indices is not harmless.

List every entry with its address, so that no address is left to guess:

```text
A_(1,1) = 1    A_(1,2) = 2    A_(1,3) = 0
A_(2,1) = −1   A_(2,2) = 0    A_(2,3) = 3
```

**Picture.**

![The 2-by-3 matrix A drawn twice as a grid. In both, row 2 is shaded with stripes one way, column 3 with stripes the other way, and the cell where they cross, holding 3, has a heavy outline. The left grid is labelled row 1, row 2 and column 1 to column 3; the right grid is labelled with Python's A[0], A[1] and [0], [1], [2].](../../figures/023_entry_addresses.png)

Look first at the heavily outlined cell. It is the single cell that lies in the striped row and in the striped column; that is what "row 2, column 3" means. The left grid carries the mathematical labels, which start at one. The right grid is the same table with Python's labels, which start at zero. Conclude: `A_(2,3)` in mathematics and `A[1][2]` in Python name the same cell, and each Python index is one less than the mathematical index.

#### Equality, addition and scalar multiplication

**Say it aloud.** "A equals C" means: "A and C have the same shape, and every entry of A equals the entry of C at the same address." "A plus C" means: "the matrix whose entry at each address is the sum of the two entries at that address." "3A" is read "three A" or "three times A" and means: "every entry of A multiplied by three."

**How to think about it.** These are the vector rules of lesson 021 applied to a table. The question to ask before adding is the shape question: *do the two matrices have the same shape?* If not, stop: the sum is undefined. The lesson's warning is that a 2-by-3 and a 3-by-2 matrix cannot be added although both hold six numbers. The reason is that addition pairs entries by address, and address (2,3) exists in one and not in the other.

**By hand, every step.** Let

```text
A = [ 1  2  0 ]      C = [0  1   5]
    [−1  0  3 ],         [2  2  −3].
```

1. Shape check: A is 2-by-3 and C is 2-by-3. The shapes match, so A+C is defined and is 2-by-3.
2. Address (1,1): 1 + 0 = 1.
3. Address (1,2): 2 + 1 = 3.
4. Address (1,3): 0 + 5 = 5.
5. Address (2,1): −1 + 2 = 1.
6. Address (2,2): 0 + 2 = 2.
7. Address (2,3): 3 + (−3) = 0.
8. Result: `A + C = [[1, 3, 5], [1, 2, 0]]`.
9. Scalar multiple, one entry at a time: 3·1 = 3, 3·2 = 6, 3·0 = 0, 3·(−1) = −3, 3·0 = 0, 3·3 = 9. So `3A = [[3, 6, 0], [−3, 0, 9]]`.
10. Check by a different route: 3A must equal A+A+A. In address (2,1): −1 + (−1) + (−1) = −3, which matches step 9. In address (2,3): 3 + 3 + 3 = 9, which matches.

**In Python, line by line.** The first half uses only plain Python: a matrix is a list of rows, and each row is a list of numbers. The second half uses NumPy.

<!-- run:023-01 -->
```python
A = [[1, 2, 0],
     [-1, 0, 3]]
C = [[0, 1, 5],
     [2, 2, -3]]

m = len(A)        # number of rows
n = len(A[0])     # number of entries in the first row = number of columns
print("shape:", m, "by", n)
print("row 2 (Python A[1]):", A[1])
print("entry A_(2,3) (Python A[1][2]):", A[1][2])

column_3 = [A[i][2] for i in range(m)]
print("column 3:", column_3)

total = [[A[i][j] + C[i][j] for j in range(n)] for i in range(m)]
triple = [[3 * A[i][j] for j in range(n)] for i in range(m)]
print("A + C =", total)
print("3A    =", triple)

import numpy as np

An = np.array(A)
Cn = np.array(C)
print("NumPy shape:", An.shape)
print("NumPy entry An[1, 2]:", An[1, 2])
print("NumPy column An[:, 2]:", An[:, 2])
print(An + Cn)
print(3 * An)
```

<!-- out:023-01 -->
```text
shape: 2 by 3
row 2 (Python A[1]): [-1, 0, 3]
entry A_(2,3) (Python A[1][2]): 3
column 3: [0, 3]
A + C = [[1, 3, 5], [1, 2, 0]]
3A    = [[3, 6, 0], [-3, 0, 9]]
NumPy shape: (2, 3)
NumPy entry An[1, 2]: 3
NumPy column An[:, 2]: [0 3]
[[1 3 5]
 [1 2 0]]
[[ 3  6  0]
 [-3  0  9]]
```

- `A = [[1, 2, 0], [-1, 0, 3]]` makes a list that holds two lists. The outer list is the matrix; each inner list is a row. Say: "A is a list of two rows; each row is a list of three numbers."
- `m = len(A)` counts the items of the outer list, which are the rows. `m` holds 2.
- `n = len(A[0])` takes the first row, `A[0]`, and counts its items. `n` holds 3. This is the number of columns only because every row has the same length; the code does not check that.
- `A[1]` is the second row, because Python's first position is 0. Say: "A at one", and think "row two".
- `A[1][2]` is done in two steps: `A[1]` gives the row `[-1, 0, 3]`, then `[2]` takes its third item. It prints 3, the value found by hand.
- `column_3 = [A[i][2] for i in range(m)]` is a list comprehension: it builds a list by taking `A[i][2]` for `i` equal to 0 and then 1 (`range(2)` produces 0, 1). There is no stored column in a list of rows; a column has to be collected one row at a time.
- `total = [[... for j in range(n)] for i in range(m)]` has a comprehension inside a comprehension. The outer one walks the rows (`i` is 0, then 1). For each `i` the inner one walks the columns (`j` is 0, 1, 2) and adds the two entries at address `[i][j]`. The result is a new list of rows.
- `triple` uses the same pattern with `3 * A[i][j]`.
- `import numpy as np` loads the NumPy library and gives it the short name `np`. `np.array(A)` copies the list of rows into a NumPy **array**: a rectangular block of numbers that knows its shape.
- `An.shape` is the tuple `(2, 3)`: rows first, then columns, the same order as "2-by-3". A **tuple** is an ordered group of values written in round brackets; it is like a list, but it cannot be changed after it is made (page 000, section "Lists and tuples").
- `An[1, 2]` takes row index 1 and column index 2 in one pair of brackets. `An[:, 2]` means "every row (the colon), column index 2": NumPy can hand back a column directly. It prints the column as `[0 3]`, flat, because the result is a one-axis array of length 2. An **axis** of a NumPy array is one of its index slots. `An` needs two indices to reach an entry (row, then column), so it has two axes: axis 0 runs down the rows and axis 1 runs across the columns, and its shape lists one length for each axis, `(2, 3)`. `An[:, 2]` fixes the column, so only one index is left to choose: the result has one axis, of length 2, and NumPy prints it flat because one axis has no "down" or "across".
- `An + Cn` adds entry by entry, and `3 * An` multiplies every entry by 3. These two lines do what the nested comprehensions did.

**Common mistake.** Two mistakes look harmless and are not. The first is to use the mathematical indices in Python: `A[2][3]` for `A_(2,3)`. The second is to add two lists of rows with `+`. Run both:

<!-- run:023-02 -->
```python
A = [[1, 2, 0],
     [-1, 0, 3]]
C = [[0, 1, 5],
     [2, 2, -3]]

try:
    print(A[2][3])
except IndexError as e:
    print(type(e).__name__ + ":", e)

print("A[1][2] =", A[1][2], "  A[0][1] =", A[0][1], "  A[2-1][3-2] =", A[2-1][3-2])

wrong = A + C
print("A + C on lists:", wrong)
print("rows in the result:", len(wrong))
```

<!-- out:023-02 -->
```text
IndexError: list index out of range
A[1][2] = 3   A[0][1] = 2   A[2-1][3-2] = 0
A + C on lists: [[1, 2, 0], [-1, 0, 3], [0, 1, 5], [2, 2, -3]]
rows in the result: 4
```

The four-line block beginning with `try:` is the pattern that every error report in this layer uses. `try:` runs the indented line under it. If that line raises an `IndexError`, Python does not stop the program; it jumps to `except IndexError as e:`, and the name `e` then holds the error. `type(e).__name__` is the error's name, `IndexError`, and printing `e` gives its message, `list index out of range`. Say: "try this; if an index error happens, call it e and print its name and its message." Page 000, section "Errors: tracebacks, `try`, and `assert`", explains the pattern in full.

`A[2][3]` fails with `IndexError`: there is no row at position 2, because the rows sit at positions 0 and 1. That failure is loud, which is the lucky case. The unlucky case is a wrong address that still exists. Typing `A[0][1]` where `A[1][2]` was meant returns 2 instead of 3. Writing the conversion as `A[2-1][3-2]`, with the slip 3 − 2 where 3 − 1 was meant, asks for `A[1][1]` (because 2 − 1 = 1 and 3 − 2 = 1), which returns 0 instead of 3. Neither raises an error; the second output line shows all three values. The repair is a habit: write the conversion in a comment, `A_(2,3)` → `A[1][2]`, every time the two counts meet.

The second mistake prints a list with four rows. For Python lists, `+` means "join end to end", so `A + C` stacks the two rows of C under the two rows of A. No entry was added to any other entry. Notice it by checking the shape of every result: the sum of two 2-by-3 matrices must be 2-by-3, and this has four rows. The repair is the nested comprehension of the previous snippet, or NumPy arrays, where `+` does add entry by entry.

**Why a researcher cares.** Every learned weight in a neural network sits in an array whose shape is the first thing you read. In this repository, [`code/00_neural_net_torch.py`](../../../code/00_neural_net_torch.py) line 21 creates `nn.Linear(2, hidden)` with `hidden = 8`. PyTorch documents the weight of that layer as having shape `(out_features, in_features)`, here 8-by-2: eight rows, one per output, and two columns, one per input (source 5 in the Sources section; checked on this machine, where the weight's shape prints as `torch.Size([8, 2])`). Reading that shape in the wrong order gives a layer that maps 8 numbers to 2 instead of 2 to 8. [Math 2A](../../../tutorial/00_math_foundations_2a_lists_to_matrix_multiplication.md), section 2A.9, builds the same list-of-rows picture from the Python side. A shape error that raises an exception costs a minute. An index swapped inside a square matrix raises nothing and can cost a week of confusing results.

## A matrix acts on a column vector

For A of shape m-by-n and x in ℝ^n, define y=Ax by:

```text
y_i = Σ_{j=1}^n A_(i,j)x_j, i=1,...,m.
```

Each row computes one dot product with x. Therefore Ax has m components. The input length must match the number of columns, while the output length is the number of rows. In shape notation, `(m×n)(n×1)` produces `(m×1)`.

For the displayed A and x=(2,−1,4), the first output is `2−2+0=0`; the second is `−2+0+12=10`. Thus Ax=(0,10). Every input component can contribute to multiple outputs, and an entry equal to zero removes one particular contribution.

There is also a column view. Let A_:j mean column j. Then:

```text
Ax = x₁A_:1 + ... + x_n A_:n.
```

For the example, this is `2(1,−1)−(2,0)+4(0,3)=(0,10)`. Rows emphasize output equations; columns emphasize how each input component contributes an output vector. Both views describe the same operation. Lesson 025 will use the column view to investigate which output vectors are attainable.

### Step by step: a matrix times a vector, by rows and by columns

This section holds the central operation of the lesson. A matrix A takes a vector x and produces a new vector Ax. The section gives one definition (by rows) and one second way to see the same numbers (by columns). We do both slowly, on the lesson's own numbers.

#### The definition, read slowly

**Say it aloud.** The formula `y_i = Σ_{j=1}^n A_(i,j) x_j` has two readings.

- Symbol by symbol: "y sub i equals the sum, for j from one to n, of A sub i j times x sub j."
- By meaning: "output number i is the dot product of row i of A with the input vector x."

`Ax` is read "A x", or "A times x", or "A applied to x". The last reading is the one that carries the meaning: A is a machine and x is what goes in. Do not read `Ax` as "A and x multiplied entry by entry"; A and x do not even have the same shape.

**How to think about it.** Ask these questions before any arithmetic.

1. *What kinds of objects are these?* A is a matrix with m rows and n columns. x is a vector with n components. Ax is a vector with m components.
2. *Do the shapes fit?* The number of columns of A must equal the length of x. Here A is 2-by-3 and x has 3 components: they fit. If they did not, there would be nothing to compute.
3. *What shape is the answer?* The number of rows of A: 2. Write this down before computing. If the calculation then produces three numbers, something went wrong.
4. *Which index is added up and which is left?* In `Σ_j A_(i,j) x_j` the index j runs over 1, 2, …, n and disappears into the sum; it is called a **summed index** or a dummy index. The index i is not summed; it stays and names the output. There is one such sum for each i.
5. *What is the smallest example?* A 1-by-1 matrix `[a]` times a one-component vector `(x)` is the ordinary product `ax`. A 1-by-n matrix times x is one dot product, lesson 022's operation.
6. *What is it not saying?* It does not say that output i depends only on input i. Every input component can feed every output.

In the shape notation `(m×n)(n×1)` produces `(m×1)`, a column vector is treated as a matrix with one column. The two inner numbers (n and n) must match and then vanish; the two outer numbers (m and 1) give the result.

#### By rows

**By hand, every step.** Compute Ax for

```text
A = [ 1  2  0 ]      x = (2, −1, 4).
    [−1  0  3 ],
```

1. Shape check: A has 3 columns and x has 3 components. The product is defined and has 2 components, because A has 2 rows.
2. Output 1 uses row 1, which is `(1, 2, 0)`. Multiply matching positions (definition of the dot product):
   - position 1: 1 · 2 = 2
   - position 2: 2 · (−1) = −2
   - position 3: 0 · 4 = 0
3. Add the three products from left to right: 2 + (−2) = 0, then 0 + 0 = 0. Output 1 is 0.
4. Output 2 uses row 2, which is `(−1, 0, 3)`:
   - position 1: (−1) · 2 = −2
   - position 2: 0 · (−1) = 0
   - position 3: 3 · 4 = 12
5. Add: −2 + 0 = −2, then −2 + 12 = 10. Output 2 is 10.
6. Collect the outputs in order: `Ax = (0, 10)`.

The lesson's sentence "an entry equal to zero removes one particular contribution" is visible in steps 2 and 4: `A_(1,3) = 0` means that input 3 has no effect on output 1, and `A_(2,2) = 0` means that input 2 has no effect on output 2.

#### By columns

**Say it aloud.** `Ax = x₁A_:1 + ... + x_n A_:n` reads: "A x equals x one times column one of A, plus, and so on, plus x n times column n of A." By meaning: "each input component decides how much of its own column goes into the output." The symbol `A_:j` is read "column j of A"; the colon stands for "all rows".

**How to think about it.** In the row view you ask, for each output, "which inputs feed me and with what weights?" In the column view you ask, for each input, "what output vector does one unit of me produce?" The answer to the second question is column j. So x₁ = 2 means "two copies of column 1", x₂ = −1 means "minus one copy of column 2", and so on. The result is a weighted sum of vectors (lesson 021 called this adding scaled vectors).

A special case fixes the idea. Let e₁ = (1, 0, 0), e₂ = (0, 1, 0) and e₃ = (0, 0, 1). These are the **standard basis vectors** of ℝ³: e_j has a one in position j and zeros elsewhere. Then `Ae₁ = 1·A_:1 + 0·A_:2 + 0·A_:3 = A_:1`. In words: **column j of a matrix is the output for the input e_j.** To read what a matrix does, read its columns.

**By hand, every step.** The same Ax by columns. The columns of A are `A_:1 = (1, −1)`, `A_:2 = (2, 0)` and `A_:3 = (0, 3)`.

1. Scale column 1 by x₁ = 2 (scalar multiple, each component): 2·(1, −1) = (2·1, 2·(−1)) = (2, −2).
2. Scale column 2 by x₂ = −1: (−1)·(2, 0) = (−2, 0).
3. Scale column 3 by x₃ = 4: 4·(0, 3) = (0, 12).
4. Add the first two (vector addition, component by component): (2, −2) + (−2, 0) = (2 + (−2), −2 + 0) = (0, −2).
5. Add the third: (0, −2) + (0, 12) = (0 + 0, −2 + 12) = (0, 10).
6. Result: `Ax = (0, 10)`, the same vector as by rows. The two calculations used the same six products (2, −2, 0 in the first component; −2, 0, 12 in the second). The row view grouped them by output; the column view grouped them by input. That is why the answers must agree, and it is the check by a different route.

With general symbols, for a 2-by-2 matrix with rows `(a, b)` and `(c, d)` and the input `(x₁, x₂)`:

```text
by rows:     Ax = (a·x₁ + b·x₂,  c·x₁ + d·x₂)
by columns:  Ax = x₁·(a, c) + x₂·(b, d) = (x₁·a + x₂·b,  x₁·c + x₂·d)
```

The two lines contain the same four products.

**Picture.**

![Left: the grid of A, the column x and the column Ax, with the two dot products written out below. Right: three arrows drawn tip to tail in the plane, from (0,0) to (2,−2), then to (0,−2), then up to (0,10), which is marked with a star, and a dotted arrow straight from the start to the star.](../../figures/023_row_and_column_views.png)

Look first at the right panel. Its axes are the two output components. Start at the black dot at (0, 0). The solid arrow labelled step 1 is 2 × column 1 = (2, −2). From its tip, the dashed arrow labelled step 2 is −1 × column 2 = (−2, 0); it points left because the input −1 is negative. From there the dash-dot arrow labelled step 3 is 4 × column 3 = (0, 12), straight up. The walk ends at the star, (0, 10). The dotted arrow is the sum of the three. The left panel shows the row view: one dot product per row, written out. Conclude: the star and the two boxed numbers on the left are the same vector, reached by two groupings of the same products.

**In Python, line by line.** Plain Python first, with every product printed; then NumPy.

<!-- run:023-03 -->
```python
A = [[1, 2, 0],
     [-1, 0, 3]]
x = [2, -1, 4]
m, n = len(A), len(A[0])

print("ROW VIEW")
y = []
for i in range(m):
    total = 0
    for j in range(n):
        product = A[i][j] * x[j]
        total = total + product
        print(f"  i={i} j={j}: A[i][j]={A[i][j]:2d}  x[j]={x[j]:2d}  product={product:3d}  running total={total:3d}")
    y.append(total)
print("Ax by rows   :", y)

print("COLUMN VIEW")
result = [0, 0]
for j in range(n):
    column = [A[i][j] for i in range(m)]
    scaled = [x[j] * c for c in column]
    result = [result[i] + scaled[i] for i in range(m)]
    print(f"  j={j}: column={column}  times x[j]={x[j]:2d} gives {scaled}  running sum={result}")
print("Ax by columns:", result)

import numpy as np

An = np.array(A)
xn = np.array(x)
print("NumPy shapes:", An.shape, "@", xn.shape, "->", (An @ xn).shape)
print("A @ x =", An @ xn)
e1 = np.array([1, 0, 0])
print("A @ e1 =", An @ e1, "  first column of A:", An[:, 0])
```

<!-- out:023-03 -->
```text
ROW VIEW
  i=0 j=0: A[i][j]= 1  x[j]= 2  product=  2  running total=  2
  i=0 j=1: A[i][j]= 2  x[j]=-1  product= -2  running total=  0
  i=0 j=2: A[i][j]= 0  x[j]= 4  product=  0  running total=  0
  i=1 j=0: A[i][j]=-1  x[j]= 2  product= -2  running total= -2
  i=1 j=1: A[i][j]= 0  x[j]=-1  product=  0  running total= -2
  i=1 j=2: A[i][j]= 3  x[j]= 4  product= 12  running total= 10
Ax by rows   : [0, 10]
COLUMN VIEW
  j=0: column=[1, -1]  times x[j]= 2 gives [2, -2]  running sum=[2, -2]
  j=1: column=[2, 0]  times x[j]=-1 gives [-2, 0]  running sum=[0, -2]
  j=2: column=[0, 3]  times x[j]= 4 gives [0, 12]  running sum=[0, 10]
Ax by columns: [0, 10]
NumPy shapes: (2, 3) @ (3,) -> (2,)
A @ x = [ 0 10]
A @ e1 = [ 1 -1]   first column of A: [ 1 -1]
```

- `m, n = len(A), len(A[0])` sets two names in one line: `m` is 2 and `n` is 3.
- `y = []` starts an empty list that will collect the outputs.
- `for i in range(m):` runs its indented block twice, with `i` equal to 0 and then 1. Each pass computes one output. Say: "for each row".
- `total = 0` starts the sum for this row at zero. It must be inside the `i` loop: each output has its own sum.
- `for j in range(n):` runs three times for each `i`, with `j` equal to 0, 1, 2. Say: "for each position along the row". This loop is the Σ over j.
- `product = A[i][j] * x[j]` multiplies the row's entry at position `j` by the input's entry at the same position. `total = total + product` adds it to the running sum. The printed lines show the products 2, −2, 0 for the first row and −2, 0, 12 for the second: the numbers from the hand calculation.
- `y.append(total)` puts the finished sum at the end of `y`. After both passes `y` is `[0, 10]`.
- In the column view, `column = [A[i][j] for i in range(m)]` collects column `j` (first `[1, -1]`, then `[2, 0]`, then `[0, 3]`). `scaled` multiplies each of its numbers by `x[j]`. `result` adds the scaled column to the running sum, component by component. The running sums print as `[2, -2]`, `[0, -2]`, `[0, 10]`: the three corners of the walk in the picture.
- `An @ xn` is NumPy's matrix product. The symbol `@` is Python's operator for matrix multiplication. Say: "A at x" when reading code aloud, and think "A applied to x". The shapes print as `(2, 3) @ (3,) -> (2,)`: a 2-by-3 array times a length-3 array gives a length-2 array. `(3,)` is how Python writes a tuple with one item; it is the shape of a one-axis array.
- The last line checks the special case: `A @ e1` equals the first column of A.

**Common mistake.** Use `*` where `@` is meant, or give `@` an input of the wrong length.

<!-- run:023-04 -->
```python
import numpy as np

A = np.array([[1, 2, 0],
              [-1, 0, 3]])
x = np.array([2, -1, 4])

print("A @ x =", A @ x)
print("A * x =")
print(A * x)

short = np.array([2, -1])
try:
    print(A @ short)
except ValueError as e:
    print(type(e).__name__ + ":", e)
```

<!-- out:023-04 -->
```text
A @ x = [ 0 10]
A * x =
[[ 2 -2  0]
 [-2  0 12]]
ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 2 is different from 3)
```

`A * x` did not raise an error. It printed a 2-by-3 table, not a vector of length 2. For NumPy arrays `*` multiplies entry by entry, after applying **broadcasting** (source 3). Align the shapes from the right. Every aligned pair of lengths must be equal or include a length of 1; a missing leading axis counts as length 1. NumPy reuses entries along those length-1 axes to fit the other array. Here `(3,)` lines up as `(1, 3)` against `(2, 3)`: the trailing lengths match, and the leading 1 can expand to 2. Fewer axes alone do not guarantee compatibility: `(2,)` against `(2, 3)` fails because the trailing lengths 2 and 3 disagree and neither is 1. So `A * x` multiplied each row of A by x position by position and stopped there: it did the multiplications of the dot products and never added them. Compare its rows, `[2 -2 0]` and `[-2 0 12]`, with the products in the hand calculation. Notice the mistake by the shape: you predicted a result of length 2 and received a 2-by-3 table. The repair is `@`.

The second mistake is loud: a vector of length 2 does not fit a matrix with 3 columns, and NumPy raises `ValueError`. The message is long because it quotes NumPy's internal description of `@`; the useful part is at the end, `size 2 is different from 3`: the input has size 2 where the matrix needs size 3. Read an error message for those two numbers; they tell you which dimension is wrong.

**Why a researcher cares.** One layer of a neural network computes several weighted sums of the same input, which is a matrix times a vector, and then adds a bias. [Chapter 3](../../../tutorial/03_neural_networks_from_zero.md), section 3.3 "A layer = many neurons = one matrix multiply", builds a layer this way from three neurons. The line that does it in this repository's from-scratch network is line 39 of [`code/00_neural_net_numpy.py`](../../../code/00_neural_net_numpy.py): `z1 = X @ W1 + b1`. The row view tells you what one neuron computes. The column view tells you what one input feature contributes to all neurons at once, which is the view used when people ask what a feature "writes" into the next layer. If you can only do one of the two views, half of the papers on interpreting networks will read as noise.

## Linear means preserving two operations

A map T between real coordinate spaces is **linear** when it satisfies both conditions for every allowed u,v and real scalar a:

```text
T(u+v)=T(u)+T(v)
T(au)=aT(u).
```

The first condition is **additivity**; the second is **homogeneity**. A matrix map T(x)=Ax has both properties because each output is a sum of constant coefficients times input components. For example, distributing in output i gives `Σ_j A_(i,j)(u_j+v_j)=Σ_j A_(i,j)u_j+Σ_j A_(i,j)v_j`.

Every linear map sends zero to zero: homogeneity gives `T(0)=T(0u)=0T(u)=0`. This is a necessary condition, not a complete test. The real function T(t)=t² sends zero to zero but fails additivity: T(1+1)=4 while T(1)+T(1)=2. Testing a few inputs also cannot establish linearity over all real inputs.

A map `F(x)=Ax+b` is **affine**, where b is a fixed output vector. If b≠0, F(0)=b, so F is not linear in this precise sense. School algebra often calls y=mx+b a linear equation; linear algebra reserves “linear map” for the zero-offset rule. Keeping the convention explicit avoids a vocabulary conflict.

For example `F(x₁,x₂)=(2x₁+x₂+3,−x₂+1)` has matrix part `[[2,1],[0,−1]]` and bias (3,1). An affine map still takes line segments to line segments or points, but it does not generally preserve addition of position vectors. Translation by a fixed nonzero displacement is affine.

### Step by step: what "linear" demands, and how a bias breaks it

The section makes four claims: (1) the definition of a linear map, (2) every matrix map is linear, (3) every linear map sends zero to zero, but that test alone proves nothing, and (4) a map with a nonzero bias is affine, not linear. We slow down each one.

#### The definition

**Say it aloud.** `T(u+v)=T(u)+T(v)` reads, symbol by symbol, "T of u plus v equals T of u plus T of v." By meaning: "add first and then apply T, or apply T to each and then add: the result is the same." `T(au)=aT(u)` reads "T of a u equals a times T of u", and means "scale first and then apply T, or apply T and then scale: the result is the same."

Do not say "T is linear because its graph is a line." For a map between vectors there is no single graph to look at, and the school use of "linear" (a straight-line graph, such as y = mx + b) allows a shift that this definition forbids.

**How to think about it.**

1. *What kind of object is T?* A function, also called a map: a rule that takes each allowed input vector to one output vector. A matrix A gives such a rule, `T(x) = Ax`.
2. *What kind of statement is the definition?* A claim about **every** pair of inputs u, v and **every** real number a. The words "for every" are part of the definition.
3. *What does that mean for testing?* One failing example proves that a map is not linear. No number of passing examples proves that it is; a proof must work with unnamed u, v and a.
4. *What is the smallest example?* In one dimension, `T(t) = 3t`. Then T(u+v) = 3(u+v) = 3u + 3v = T(u) + T(v) by the distributive law.
5. *What is it not saying?* It does not say T keeps lengths or angles. A linear map may stretch, shear, flip or flatten.

#### Every matrix map is linear

**By hand, every step.** First with numbers. Take the lesson's A, and u = (1, 0, 2), v = (1, −1, 2), a = 3.

1. Add first: u + v = (1+1, 0+(−1), 2+2) = (2, −1, 4). This is the x of the previous section, so A(u+v) = (0, 10).
2. Apply A to u, by rows: output 1 is 1·1 + 2·0 + 0·2 = 1; output 2 is (−1)·1 + 0·0 + 3·2 = −1 + 0 + 6 = 5. So Au = (1, 5).
3. Apply A to v: output 1 is 1·1 + 2·(−1) + 0·2 = 1 − 2 + 0 = −1; output 2 is (−1)·1 + 0·(−1) + 3·2 = −1 + 0 + 6 = 5. So Av = (−1, 5).
4. Add the outputs: Au + Av = (1 + (−1), 5 + 5) = (0, 10).
5. Compare steps 1 and 4: both are (0, 10). Additivity holds for this pair.
6. Scale first: 3u = (3, 0, 6). A(3u): output 1 is 1·3 + 2·0 + 0·6 = 3; output 2 is (−1)·3 + 0·0 + 3·6 = −3 + 18 = 15. So A(3u) = (3, 15).
7. Scale after: 3·(Au) = 3·(1, 5) = (3, 15). Homogeneity holds for this u and this a.

That was one pair and one scalar: evidence, not proof. Now the proof, with what is assumed and what is to be shown written out.

*Assumed:* A is any m-by-n real matrix; u and v are any vectors in ℝ^n; a is any real number; T(x) = Ax. *To show:* T(u+v) = T(u) + T(v) and T(au) = aT(u). Two vectors are equal when every component is equal, so it is enough to compare component i for an arbitrary i.

1. `[T(u+v)]_i = Σ_j A_(i,j)(u+v)_j` — definition of the matrix-vector product, applied to the vector u+v.
2. `= Σ_j A_(i,j)(u_j + v_j)` — definition of vector addition: component j of u+v is u_j + v_j.
3. `= Σ_j (A_(i,j)u_j + A_(i,j)v_j)` — distributive law for real numbers, used once in each term of the sum.
4. `= Σ_j A_(i,j)u_j + Σ_j A_(i,j)v_j` — a finite sum can be reordered and regrouped (commutative and associative laws of addition): collect all the u terms, then all the v terms.
5. `= [T(u)]_i + [T(v)]_i` — definition of the matrix-vector product, read backwards, twice.

For homogeneity:

1. `[T(au)]_i = Σ_j A_(i,j)(a u_j)` — definition of the product and of a scalar multiple of a vector.
2. `= Σ_j a (A_(i,j) u_j)` — commutative and associative laws of multiplication: move a to the front of each term.
3. `= a Σ_j A_(i,j) u_j` — distributive law, read backwards: a common factor comes out of a sum.
4. `= a [T(u)]_i` — definition of the product.

Where was each hypothesis used? "The entries of A are constants" means that the same numbers `A_(i,j)` serve every input. Step 1 of the additivity chain writes T(u+v) with these numbers, and step 5 reads `Σ_j A_(i,j)u_j` as `[T(u)]_i` and `Σ_j A_(i,j)v_j` as `[T(v)]_i`. Step 5 is correct only because T applied to u, and T applied to v, use the same numbers as T applied to u+v. In the homogeneity chain the same use happens in step 4. Steps 2 and 3 do not need it: the distributive law holds for any coefficient. The example t² shows where the proof breaks. Write t² as c(t)·t, with a "coefficient" c(t) = t that depends on the input. Step 3 still holds: (u+v)(u+v) = (u+v)u + (u+v)v. Step 5 fails: (u+v)u = u² + vu, which is not u² = T(u); the two differ by uv. For homogeneity, (au)(au) = a·((au)u) = a·(a u²), which equals a·T(u) = a u² only when a is 0 or 1, or u = 0. "The sums are finite" was used in step 4 of additivity (reordering and regrouping the terms of a sum) and in step 3 of homogeneity (taking a common factor out of a sum: the distributive law gives this for two terms, and repeating it gives it for any finite number of terms).

#### Zero goes to zero, and why that is only a necessary condition

**Say it aloud.** `T(0)=T(0u)=0T(u)=0` reads: "T of the zero vector equals T of zero times u, which equals zero times T of u, which equals the zero vector." The first 0 is a vector with n components and the last 0 is a vector with m components; the 0 in "0u" is the number zero.

**By hand, every step.** The proof, one link at a time. Let u be any input vector.

1. `0 = 0u` — the zero vector equals the number 0 times any vector u, because each component is 0·u_j = 0.
2. `T(0) = T(0u)` — apply T to both sides of step 1; equal inputs give equal outputs.
3. `T(0u) = 0·T(u)` — homogeneity with a = 0. This is where linearity is used.
4. `0·T(u) = 0` — the number 0 times any vector is the zero vector.
5. So `T(0) = 0`.

The lesson calls this "a necessary condition, not a complete test". **Necessary** means: every linear map has the property, so a map without it is not linear. It does not mean that a map with the property is linear. The counterexample is T(t) = t²:

1. T(0) = 0² = 0. The zero test passes.
2. T(1+1) = T(2) = 2² = 4.
3. T(1) + T(1) = 1 + 1 = 2.
4. 4 ≠ 2, so additivity fails at u = v = 1, and T is not linear.

#### Affine maps

**Say it aloud.** `F(x)=Ax+b` reads "F of x equals A x plus b" and means "apply the matrix A, then shift the result by the fixed vector b." The vector b is called the **bias** or the offset. Say "affine" (stress on the second syllable: a-FINE) for a matrix map followed by a shift. In linear algebra do not call it linear unless b is the zero vector.

**How to think about it.** An affine map has two parts, and you should name both on sight: the matrix part (what multiplies the input) and the bias (what is added regardless of the input). To extract them from a formula such as `F(x₁,x₂)=(2x₁+x₂+3, −x₂+1)`: in each output, the coefficients of x₁ and x₂ give a row of the matrix, and the constant gives a component of b. Output 1 is `2x₁ + 1x₂ + 3`: row `(2, 1)`, constant 3. Output 2 is `0x₁ + (−1)x₂ + 1`: row `(0, −1)`, constant 1. Write the missing coefficient 0 in; do not leave a gap. So the matrix part is `[[2, 1], [0, −1]]` and b = (3, 1).

**By hand, every step.** Test F for additivity at u = (1, 0), v = (0, 1).

1. F(u) = F(1, 0) = (2·1 + 0 + 3, −0 + 1) = (5, 1).
2. F(v) = F(0, 1) = (2·0 + 1 + 3, −1 + 1) = (4, 0).
3. u + v = (1, 1), and F(u+v) = (2·1 + 1 + 3, −1 + 1) = (6, 0).
4. F(u) + F(v) = (5 + 4, 1 + 0) = (9, 1).
5. (6, 0) ≠ (9, 1): additivity fails, so F is not linear.
6. The size of the failure: (9, 1) − (6, 0) = (3, 1) = b. This is not an accident. F(u) + F(v) contains b twice (once from each call), while F(u+v) contains it once; the difference is one copy of b.
7. Check by a different route, the zero test: F(0, 0) = (0 + 0 + 3, −0 + 1) = (3, 1) = b ≠ 0. A linear map must send zero to zero, so F is not linear. Both routes agree.

#### Why an affine map preserves a segment

**Say it aloud.** `(1−t)u + tv`, with `0 ≤ t ≤ 1`, reads "one minus t times u, plus t times v; t lies between zero and one, including both ends." By meaning: "start at u and move the fraction t of the displacement toward v." This is the segment from u to v: `u + t(v−u) = (1−t)u + tv`. At t = 0 it is u; at t = 1 it is v.

**How to think about it.** Fix the endpoints u and v, the matrix A and the bias b. Only t varies. The claim concerns every point of the segment, so checking its two endpoints alone is not enough. The coefficients 1−t and t add to one; this is why the bias will appear once rather than twice.

**By hand, every step.** Let `F(x) = Ax + b`, with u and v in the input space.

1. `F((1−t)u + tv) = A((1−t)u + tv) + b` — definition of F.
2. `= (1−t)Au + tAv + b` — additivity and homogeneity of the matrix map, proved above.
3. `= (1−t)Au + tAv + (1−t)b + tb` — replace b by `(1−t+t)b = b`.
4. `= (1−t)(Au+b) + t(Av+b)` — group the terms and factor each coefficient.
5. `= (1−t)F(u) + tF(v)` — definition of F, read backwards.

As t runs from 0 to 1, the last expression traces the whole segment from F(u) to F(v). It is one point exactly when F(u) = F(v). Equivalently, `F(v)−F(u) = A(v−u) = 0`: the displacement between the endpoints is sent to zero. As an independent check, apply F to the other description of the input segment: `F(u+t(v−u)) = F(u) + tA(v−u)`. This gives the same output segment and the same collapse condition. The square in the picture below has four edges, each a segment to which this argument applies.

**Picture.**

![Three panels on the same axes. Left: the unit square with corners (0,0), (1,0), (1,1), (0,1), with a solid arrow along the bottom edge and a dashed arrow up the left edge. Middle: the slanted four-sided shape with corners (0,0), (2,0), (3,−1), (1,−1), whose two arrows from the origin end at (2,0) and (1,−1). Right: the same slanted shape moved so that its black corner dot sits at (3,1).](../../figures/023_unit_square_linear_affine.png)

**Moving picture.** [The columns move the plane](../../viz/pages/023_matrix_moves_the_plane.html) It moves the grid and unit square through M = [[2, 1], [0, −1]], the matrix part of this picture. The columns carry e₁ and e₂ to (2, 0) and (1, −1), so x = (1, 1) lands at (3, −1). Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, a motion slider, input sliders and choices for a rotation, a shear and a map onto a line, 2 questions to answer before you look, and a Python program that prints the same numbers. First multiply M by e₁, e₂ and (1, 1) by hand.

Look first at the left panel: the **unit square**, the square with corners (0,0), (1,0), (1,1) and (0,1). The solid arrow is e₁ = (1, 0) and the dashed arrow is e₂ = (0, 1). The black dot marks the corner at the origin, the purple square marker marks the far corner (1, 1), and the + marks the origin of the plane. In the middle panel every point of the square has been sent through `M = [[2, 1], [0, −1]]`. The solid arrow now ends at (2, 0), the first column of M; the dashed arrow ends at (1, −1), the second column of M. The square has become a **parallelogram** (a four-sided shape whose opposite sides are parallel), and the far corner went to (3, −1), which is column 1 plus column 2. The black dot is still on the +. In the right panel the bias b = (3, 1) has been added: the same parallelogram, moved 3 to the right and 1 up, and the black dot has left the +. Conclude three things: the columns of a 2-by-2 matrix are where the two edges of the unit square go; a linear map keeps the origin in place; a bias moves everything without changing the shape.

**In Python, line by line.** The snippet checks additivity and homogeneity for the matrix map on many integer inputs, then shows the two failures. It uses the standard library's `random` module with a fixed seed, so the run is the same every time.

<!-- run:023-05 -->
```python
import random

A = [[1, 2, 0],
     [-1, 0, 3]]


def T(x):
    """The matrix map x -> Ax, by rows."""
    return [sum(A[i][j] * x[j] for j in range(3)) for i in range(2)]


def add(p, q):
    return [p[k] + q[k] for k in range(len(p))]


def scale(a, p):
    return [a * value for value in p]


u, v, a = [1, 0, 2], [1, -1, 2], 3
print("T(u+v)    =", T(add(u, v)))
print("T(u)+T(v) =", add(T(u), T(v)))
print("T(3u)     =", T(scale(a, u)))
print("3T(u)     =", scale(a, T(u)))

random.seed(0)
failures = 0
for trial in range(1000):
    p = [random.randint(-9, 9) for _ in range(3)]
    q = [random.randint(-9, 9) for _ in range(3)]
    c = random.randint(-9, 9)
    if T(add(p, q)) != add(T(p), T(q)) or T(scale(c, p)) != scale(c, T(p)):
        failures += 1
print("failures in 1000 random integer trials:", failures)
print("T(zero vector) =", T([0, 0, 0]))


def square(t):
    return t * t


print("square(0) =", square(0), "  square(1+1) =", square(1 + 1), "  square(1)+square(1) =", square(1) + square(1))


def F(x):
    """An affine map: matrix part [[2, 1], [0, -1]], bias (3, 1)."""
    return [2 * x[0] + x[1] + 3, -x[1] + 1]


print("F(0,0)      =", F([0, 0]))
print("F(u+v)      =", F([1, 1]))
print("F(u)+F(v)   =", add(F([1, 0]), F([0, 1])))
```

<!-- out:023-05 -->
```text
T(u+v)    = [0, 10]
T(u)+T(v) = [0, 10]
T(3u)     = [3, 15]
3T(u)     = [3, 15]
failures in 1000 random integer trials: 0
T(zero vector) = [0, 0]
square(0) = 0   square(1+1) = 4   square(1)+square(1) = 2
F(0,0)      = [3, 1]
F(u+v)      = [6, 0]
F(u)+F(v)   = [9, 1]
```

- `def T(x):` defines a function named T. The line under it in triple quotes is a description for the reader. `return [...]` hands back the list of the two dot products. The comprehension inside is the same double loop as before, written in one line: for `i` in 0, 1 it sums `A[i][j] * x[j]` over `j` in 0, 1, 2.
- `add(p, q)` adds two lists component by component; `scale(a, p)` multiplies each component by `a`. Plain Python lists have no vector addition of their own (recall that `+` joins lists), so we write these two helpers.
- `u, v, a = [1, 0, 2], [1, -1, 2], 3` sets three names at once.
- The four `print` lines reproduce the hand calculation: `[0, 10]` twice and `[3, 15]` twice.
- `random.seed(0)` fixes the sequence of random numbers. `random.randint(-9, 9)` returns a whole number from −9 to 9, ends included. The loop builds 1000 random triples of p, q, c and counts the trials in which either equality fails. `!=` means "is not equal to". The count is 0. Say this result precisely: "no counterexample was found in 1000 trials." It is not a proof; the proof is the five-step chain above.
- `T([0, 0, 0])` prints `[0, 0]`: the matrix map sends the zero vector to the zero vector, as every linear map must.
- `square` passes the zero test and fails additivity: it prints 0, then 4 and 2.
- `F` is the affine example. It prints `F(0,0) = [3, 1]`, the bias, then `[6, 0]` and `[9, 1]`, the two unequal sides from the hand calculation.

**Common mistake.** "It sends zero to zero, so it is linear", checked in code as a single assertion. The function below passes that check and is not linear.

<!-- run:023-06 -->
```python
def relu(x):
    """Replace every negative component by zero; keep the others."""
    return [max(0, value) for value in x]


def add(p, q):
    return [p[k] + q[k] for k in range(len(p))]


zero = [0, 0]
print("relu(zero) == zero:", relu(zero) == zero)

u, v = [1, -2], [-1, 3]
print("relu(u+v)       =", relu(add(u, v)))
print("relu(u)+relu(v) =", add(relu(u), relu(v)))
print("relu(-1 * u)    =", relu([-1 * value for value in u]))
print("-1 * relu(u)    =", [-1 * value for value in relu(u)])
```

<!-- out:023-06 -->
```text
relu(zero) == zero: True
relu(u+v)       = [0, 1]
relu(u)+relu(v) = [1, 3]
relu(-1 * u)    = [0, 2]
-1 * relu(u)    = [-1, 0]
```

The zero test prints `True`. Additivity then fails: `relu(u+v)` is `[0, 1]` while `relu(u)+relu(v)` is `[1, 3]`. Homogeneity fails too, with the scalar −1: `[0, 2]` against `[-1, 0]`. Notice the mistake by asking which of the two defining equations you have checked and for which inputs; "zero goes to zero" is neither of them. The repair: to show a map is not linear, find one failing pair; to show it is linear, prove both equations for unnamed inputs, or show the map is `x → Ax` for a fixed matrix A. This function, called ReLU (rectified linear unit), is the nonlinear step placed between the layers of most neural networks.

**Why a researcher cares.** The layer that PyTorch calls `nn.Linear` computes `y = xAᵀ + b` (source 5): a matrix part and a bias. Two pieces of that formula are taught later in this lesson. `Aᵀ`, read "A transpose", is A with its rows and columns exchanged (section "Transpose exchanges input and output addresses"); the raised T is a label, not a power. And x is one example written as a row, on the left of the matrix, which is the layout of the section "A table of examples needs a declared layout". For fixed parameters it is an affine map, and it is linear exactly when its bias vector is zero. Setting `bias=False` guarantees this; an enabled bias whose entries are all zero also gives a linear map. The reason is the zero test: `F(0) = b`, so a nonzero b rules out linearity. If b is zero, the rule is a matrix map, whose linearity we proved above. The distinction has consequences. Two affine layers applied one after the other, with nothing between them, are equal to one affine layer; the Checkpoint of this lesson derives the formula, and [Chapter 3](../../../tutorial/03_neural_networks_from_zero.md), section 3.2 "Why we need the non-linear activation", shows the same collapse with numbers. That is the reason networks put a nonlinear function such as ReLU between layers. A researcher who forgets it can stack ten "linear" layers and wonder why the model behaves like one.

## Matrix multiplication represents composition

Suppose B maps ℝ^p to ℝ^n and A maps ℝ^n to ℝ^m. Then AB must map ℝ^p to ℝ^m, applying B first and A second. Expanding output i:

```text
[A(Bx)]_i = Σ_j A_(i,j)[Σ_k B_(j,k)x_k]
           = Σ_k [Σ_j A_(i,j)B_(j,k)]x_k.
```

Define `(AB)_(i,k)=Σ_j A_(i,j)B_(j,k)`. It is the dot product of row i of A with column k of B. The inner dimensions must agree: `(m×n)(n×p)` produces `(m×p)`. The outer dimensions give the result's shape; they need not match each other.

For the earlier A, choose:

```text
B = [1  0]
    [0  1]
    [1 −1].

AB = [1  2]
     [2 −3].
```

For x=(2,1), Bx=(2,1,1), then A(Bx)=(4,1). Multiplication by AB gives `(2+2,4−3)=(4,1)` too. This check illustrates the general derivation; the sum calculation above proves `A(Bx)=(AB)x` for every x of the required dimension.

### Step by step: the product of two matrices, entry by entry, column by column, row by row

The section does three things. It asks what single matrix does the job of "apply B, then apply A". It derives the formula for that matrix. It checks the formula on numbers. We go through the same three things slowly and add two more ways to see the product.

#### What question the product answers

**Say it aloud.** `AB` is read "A B". By meaning: "the one matrix that does what B does and then what A does." `A(Bx)` is read "A of B x", or "A applied to B applied to x". The formula `(AB)_(i,k)=Σ_j A_(i,j)B_(j,k)` reads, symbol by symbol, "the i k entry of A B equals the sum over j of A sub i j times B sub j k", and by meaning, "entry (i, k) of the product is the dot product of row i of A with column k of B."

Do not say "multiply the matrices entry by entry". That is a different operation with a different name (the entrywise or Hadamard product), defined for matrices of equal shape. NumPy's `*` also accepts unequal shapes when broadcasting can align them, as the preceding section explained.

**How to think about it.**

1. *What kind of object is AB?* A matrix. It represents the **composition** of two maps: the map "first B, then A". Composition of functions (lesson 008 introduced it for functions of numbers) means feeding the output of one function into the next.
2. *Which factor acts first?* The right one. In `A(Bx)` the vector x meets B first, because B is next to it. Read a product of matrices from right to left when you think of maps.
3. *Do the shapes fit?* The output of B must be an acceptable input for A. B produces vectors of length n (its number of rows). A accepts vectors of length n (its number of columns). So the number of **columns of A** must equal the number of **rows of B**. Write the two shapes side by side, `(m×n)(n×p)`: the two inner numbers must be equal.
4. *What shape is the answer?* The outer numbers: m-by-p. AB takes inputs of length p (what B takes) and gives outputs of length m (what A gives).
5. *Which index is summed?* j, the index of the shared middle dimension. The indices i and k are free: there is one sum for each pair (i, k).
6. *What is it not saying?* It does not say AB = BA. The next section is about that.

For the lesson's matrices: A is 2-by-3 and B is 3-by-2. Side by side: `(2×3)(3×2)`. Inner numbers 3 and 3 match. The result is 2-by-2. Decide this before computing any entry.

#### By entries

**By hand, every step.**

```text
A = [ 1  2  0 ]      B = [1   0]
    [−1  0  3 ],         [0   1]
                         [1  −1].
```

The rows of A are `(1, 2, 0)` and `(−1, 0, 3)`. The columns of B are `(1, 0, 1)` and `(0, 1, −1)`. There are 2 × 2 = 4 entries to compute, one for each pair of a row of A and a column of B.

1. Entry (1,1): row 1 of A with column 1 of B. Products: 1·1 = 1, 2·0 = 0, 0·1 = 0. Sum: 1 + 0 + 0 = 1.
2. Entry (1,2): row 1 of A with column 2 of B. Products: 1·0 = 0, 2·1 = 2, 0·(−1) = 0. Sum: 0 + 2 + 0 = 2.
3. Entry (2,1): row 2 of A with column 1 of B. Products: (−1)·1 = −1, 0·0 = 0, 3·1 = 3. Sum: −1 + 0 + 3 = 2.
4. Entry (2,2): row 2 of A with column 2 of B. Products: (−1)·0 = 0, 0·1 = 0, 3·(−1) = −3. Sum: 0 + 0 + (−3) = −3.
5. Place each number at its address:

```text
AB = [1   2]
     [2  −3].
```

Each entry cost three multiplications, because the shared dimension is 3. Four entries cost 4 × 3 = 12 multiplications. In general an (m×n)(n×p) product computed this way costs m·n·p multiplications.

#### By columns and by rows

**How to think about it.** The entry formula hides two larger patterns, and experienced people use them more often than the entry formula.

- *Column view:* column k of AB is A applied to column k of B. Reason: column k of B is what B does to e_k (previous section), and AB must then apply A to that.
- *Row view:* row i of AB is a weighted sum of the rows of B, with the weights taken from row i of A.

**By hand, every step.** Column view first.

1. Column 1 of B is (1, 0, 1). Apply A by rows: output 1 is 1·1 + 2·0 + 0·1 = 1; output 2 is (−1)·1 + 0·0 + 3·1 = 2. So column 1 of AB is (1, 2).
2. Column 2 of B is (0, 1, −1). Apply A: output 1 is 1·0 + 2·1 + 0·(−1) = 2; output 2 is (−1)·0 + 0·1 + 3·(−1) = −3. So column 2 of AB is (2, −3).
3. Set the two columns side by side: `AB = [[1, 2], [2, −3]]`. The same matrix as by entries.

Row view. The rows of B are (1, 0), (0, 1) and (1, −1).

4. Row 1 of A is (1, 2, 0), so row 1 of AB is 1·(1, 0) + 2·(0, 1) + 0·(1, −1) = (1, 0) + (0, 2) + (0, 0) = (1, 2).
5. Row 2 of A is (−1, 0, 3), so row 2 of AB is (−1)·(1, 0) + 0·(0, 1) + 3·(1, −1) = (−1, 0) + (0, 0) + (3, −3) = (2, −3).
6. Stack the rows: `[[1, 2], [2, −3]]`. Three routes, one matrix. That agreement is the check.

#### Why the formula is forced: the derivation, slowly

The lesson's two-line display moves fast. Here is each step. *Assumed:* B is n-by-p, A is m-by-n, x is any vector of length p. *To show:* there is one matrix, with entries `Σ_j A_(i,j)B_(j,k)`, that sends x to A(Bx).

1. `[A(Bx)]_i = Σ_j A_(i,j) (Bx)_j` — definition of the matrix-vector product, with the vector Bx as the input of A.
2. `(Bx)_j = Σ_k B_(j,k) x_k` — the same definition, for B and x. The summed index is called k here because j is already in use.
3. `[A(Bx)]_i = Σ_j A_(i,j) [Σ_k B_(j,k) x_k]` — substitute step 2 into step 1.
4. `= Σ_j Σ_k A_(i,j) B_(j,k) x_k` — distributive law: the factor `A_(i,j)` multiplies each term of the inner sum.
5. `= Σ_k Σ_j A_(i,j) B_(j,k) x_k` — the terms form a finite table with one row for each j and one column for each k. Adding the table row by row or column by column gives the same total (commutative and associative laws of addition).
6. `= Σ_k [Σ_j A_(i,j) B_(j,k)] x_k` — distributive law, read backwards: `x_k` does not depend on j, so it comes out of the inner sum.
7. The bracket in step 6 depends on i and k only. Name it `(AB)_(i,k)`. Then step 6 reads `[A(Bx)]_i = Σ_k (AB)_(i,k) x_k`, which is the definition of the matrix AB applied to x.

Step 5 is the one that looks like a trick. Here is its table for the lesson's numbers, with i = 1 and x = (2, 1). Each cell holds `A_(1,j) · B_(j,k) · x_k`:

```text
            k = 1          k = 2        row total
j = 1     1·1·2 = 2      1·0·1 = 0         2
j = 2     2·0·2 = 0      2·1·1 = 2         2
j = 3     0·1·2 = 0      0·(−1)·1 = 0      0
column
total         2              2             4
```

Adding the row totals (2 + 2 + 0) is step 4: it is A applied to Bx = (2, 1, 1), first output. Adding the column totals (2 + 2) is step 6: the first column total is `(AB)_(1,1)·x₁ = 1·2` and the second is `(AB)_(1,2)·x₂ = 2·1`. Both ways give 4.

**By hand, every step.** The lesson's check that A(Bx) = (AB)x for x = (2, 1), with nothing skipped.

1. Bx by rows: row (1, 0) gives 1·2 + 0·1 = 2; row (0, 1) gives 0·2 + 1·1 = 1; row (1, −1) gives 1·2 + (−1)·1 = 1. So Bx = (2, 1, 1).
2. A(Bx) by rows: row (1, 2, 0) gives 1·2 + 2·1 + 0·1 = 4; row (−1, 0, 3) gives (−1)·2 + 0·1 + 3·1 = 1. So A(Bx) = (4, 1).
3. (AB)x by rows: row (1, 2) gives 1·2 + 2·1 = 4; row (2, −3) gives 2·2 + (−3)·1 = 1. So (AB)x = (4, 1).
4. Steps 2 and 3 agree. One input is an illustration; steps 1 to 7 of the derivation are the proof for every x.

**Picture.**

![Three grids in a row: A with its second row striped, B with its first column striped the other way, and AB with its entry in row 2, column 1 outlined. Under them: (AB) entry (2,1) equals row 2 of A dot column 1 of B, which is (−1)(1) + (0)(0) + (3)(1) = 2, and the shape rule (2×3)(3×2) gives (2×2).](../../figures/023_product_entry.png)

Look first at the outlined cell of AB on the right: row 2, column 1. Its row number says which row of A to use (the striped row of the left grid). Its column number says which column of B to use (the striped column of the middle grid). The striped row and the striped column have the same length, 3; that is the inner dimension, and it is the reason the shapes must fit. Conclude: to fill any cell of a product, take the row of the left factor with the cell's row number and the column of the right factor with the cell's column number, and compute their dot product.

**In Python, line by line.** Three nested loops, with every term printed; then the column view; then NumPy.

<!-- run:023-07 -->
```python
A = [[1, 2, 0],
     [-1, 0, 3]]
B = [[1, 0],
     [0, 1],
     [1, -1]]
m, n, p = len(A), len(B), len(B[0])
print("shapes:", (m, len(A[0])), "times", (n, p), "->", (m, p))
assert len(A[0]) == n, "columns of A must equal rows of B"

AB = [[0 for k in range(p)] for i in range(m)]
for i in range(m):
    for k in range(p):
        terms = [A[i][j] * B[j][k] for j in range(n)]
        AB[i][k] = sum(terms)
        print(f"entry ({i + 1},{k + 1}): row {i + 1} of A {A[i]} . column {k + 1} of B {[B[j][k] for j in range(n)]}"
              f" -> terms {terms} -> sum {AB[i][k]}")
print("AB =", AB)


def matvec(M, v):
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]


for k in range(p):
    column = [B[j][k] for j in range(n)]
    print(f"A applied to column {k + 1} of B {column} =", matvec(A, column))

x = [2, 1]
Bx = matvec(B, x)
print("Bx =", Bx, "  A(Bx) =", matvec(A, Bx), "  (AB)x =", matvec(AB, x))

import numpy as np

An, Bn = np.array(A), np.array(B)
print("NumPy:", An.shape, "@", Bn.shape, "->", (An @ Bn).shape)
print(An @ Bn)
```

<!-- out:023-07 -->
```text
shapes: (2, 3) times (3, 2) -> (2, 2)
entry (1,1): row 1 of A [1, 2, 0] . column 1 of B [1, 0, 1] -> terms [1, 0, 0] -> sum 1
entry (1,2): row 1 of A [1, 2, 0] . column 2 of B [0, 1, -1] -> terms [0, 2, 0] -> sum 2
entry (2,1): row 2 of A [-1, 0, 3] . column 1 of B [1, 0, 1] -> terms [-1, 0, 3] -> sum 2
entry (2,2): row 2 of A [-1, 0, 3] . column 2 of B [0, 1, -1] -> terms [0, 0, -3] -> sum -3
AB = [[1, 2], [2, -3]]
A applied to column 1 of B [1, 0, 1] = [1, 2]
A applied to column 2 of B [0, 1, -1] = [2, -3]
Bx = [2, 1, 1]   A(Bx) = [4, 1]   (AB)x = [4, 1]
NumPy: (2, 3) @ (3, 2) -> (2, 2)
[[ 1  2]
 [ 2 -3]]
```

- `m, n, p = len(A), len(B), len(B[0])` sets `m` to 2 (rows of A), `n` to 3 (rows of B) and `p` to 2 (columns of B).
- `assert len(A[0]) == n, "..."` stops the program with the message if the number of columns of A is not the number of rows of B. `==` compares; it does not assign. This is the shape check, written as code, before any arithmetic.
- `AB = [[0 for k in range(p)] for i in range(m)]` builds an m-by-p table of zeros to be filled in.
- `for i in range(m):` and `for k in range(p):` walk over the cells of the result: the pairs (0,0), (0,1), (1,0), (1,1).
- `terms = [A[i][j] * B[j][k] for j in range(n)]` is the heart: for the fixed `i` and `k` it collects the three products as `j` runs over the shared dimension. Notice that `j` sits in the **second** position of `A[i][j]` and the **first** position of `B[j][k]`: the two inner indices.
- `AB[i][k] = sum(terms)` adds them and stores the result in cell `[i][k]`.
- The printed lines show, for each cell, the row, the column, the three terms and the sum: `[1, 0, 0]` gives 1, `[0, 2, 0]` gives 2, `[-1, 0, 3]` gives 2, `[0, 0, -3]` gives −3. The addresses are printed with `i + 1` and `k + 1`, so they match the mathematical, one-based addresses.
- `matvec(M, v)` is the matrix-vector product from the previous section as a function. The loop after it applies A to each column of B and prints `[1, 2]` and `[2, -3]`, the columns of AB.
- The line with `x = [2, 1]` prints `Bx = [2, 1, 1]`, `A(Bx) = [4, 1]` and `(AB)x = [4, 1]`.
- `An @ Bn` is the same product in NumPy. Its shape line reads `(2, 3) @ (3, 2) -> (2, 2)`.

**Common mistake.** Use `*` for a matrix product, or multiply in the other order without noticing.

<!-- run:023-08 -->
```python
import numpy as np

A = np.array([[1, 2, 0],
              [-1, 0, 3]])
B = np.array([[1, 0],
              [0, 1],
              [1, -1]])

try:
    print(A * B)
except ValueError as e:
    print(type(e).__name__ + ":", e)

D = np.array([[2, 0],
              [0, 1]])
S = np.array([[1, 1],
              [0, 1]])
print("D * S (entry by entry):")
print(D * S)
print("D @ S (matrix product):")
print(D @ S)

print("B @ A has shape", (B @ A).shape)
print(B @ A)

U = np.array([[2, 3]])
V = np.array([[4, 5], [6, 7]])
print("unequal shapes:", U.shape, V.shape)
print("U * V =", (U * V).tolist())
print("U @ V =", (U @ V).tolist())
try:
    print(A * np.array([2, -1]))
except ValueError as e:
    print(type(e).__name__ + ":", str(e).rstrip())
```

<!-- out:023-08 -->
```text
ValueError: operands could not be broadcast together with shapes (2,3) (3,2) 
D * S (entry by entry):
[[2 0]
 [0 1]]
D @ S (matrix product):
[[2 2]
 [0 1]]
B @ A has shape (3, 3)
[[ 1  2  0]
 [-1  0  3]
 [ 2  2 -3]]
unequal shapes: (1, 2) (2, 2)
U * V = [[8, 15], [12, 21]]
U @ V = [[26, 31]]
ValueError: operands could not be broadcast together with shapes (2,3) (2,)
```

`A * B` fails loudly, because a 2-by-3 and a 3-by-2 array cannot be matched entry by entry. `D * S` does not fail: the two arrays have the same shape, so NumPy multiplies matching entries and returns `[[2, 0], [0, 1]]`, while the matrix product `D @ S` is `[[2, 2], [0, 1]]`. No error and a wrong matrix: this is the dangerous case, and it can occur whenever the shapes are compatible for broadcasting, including unequal shapes. Equal shapes, common for square weight matrices, are one case. Notice it by computing one entry by hand: entry (1,2) of the product is 2·1 + 0·1 = 2, and `D * S` shows 0 there. The repair is `@` (or `np.matmul`). The lines with `B @ A` show that this product is defined too, and is a 3-by-3 matrix: it is not the same object as the 2-by-2 matrix AB.

The added example uses U of shape `(1, 2)` and V of shape `(2, 2)`. `U * V` reuses U's row: its rows are `(2·4, 3·5) = (8, 15)` and `(2·6, 3·7) = (12, 21)`. In contrast, `U @ V` gives one row, `(2·4 + 3·6, 2·5 + 3·7) = (26, 31)`. Both run, but they answer different questions. The final `try` block checks the earlier warning: `(2, 3)` and `(2,)` cannot broadcast. The rightmost lengths, 3 and 2, fail the rule.

**Why a researcher cares.** Attention is a Transformer operation that compares a request with candidate sources of information. A **query** is the vector representing what is being sought; a **key** is the vector representing what a candidate offers for matching. Their dot product is a numerical match score. The matrix Q stores one query per row; K stores one key per row. Here `n_q` counts queries, `n_k` counts keys, and `d_k` is the positive number of components in each query and key. Thus Q has shape `(n_q, d_k)`, K has shape `(n_k, d_k)`, and all pairwise dot products form a table of shape `(n_q, n_k)`. The code divides every score by `np.sqrt(d_k)`, the square root of that shared component count; this rescales scores without changing the table's shape. Lesson 022's investigation examines that scaling; this paragraph previews how the comparisons become one matrix product (source 6). In this repository that is line 43 of [`code/01_attention_numpy.py`](../../../code/01_attention_numpy.py): `scores = Q @ K.swapaxes(-1, -2) / np.sqrt(d_k)`, with the comment `(n_q, n_k) similarity`. `Q` has one row for each query and `K.swapaxes(-1, -2)` is K transposed (K with its rows and columns exchanged; the transpose is defined in the section "Transpose exchanges input and output addresses" below), with one column for each key, so entry (i, k) of the product is "row i of Q dotted with key k": this section's formula. [Chapter 6](../../../tutorial/06_attention_intuition.md), section 6.3, works one such table by hand, and the paper that introduced the Transformer writes it as `QKᵀ` (source 6). If you read `QKᵀ` as an entrywise product you cannot follow a single line of that paper.

## Order and identity need explicit shapes

Matrix multiplication is generally **not commutative**: AB need not equal BA. Often one order is not even defined. Even when both products are square and the same size, order can change the values. Let D double the first coordinate, and S add the second coordinate to the first:

```text
D = [2 0]      S = [1 1]
    [0 1]          [0 1].

DS = [2 2]     SD = [2 1]
     [0 1]          [0 1].
```

At x=(1,1), DSx=(4,1) whereas SDx=(3,1). The difference follows from the operations: adding before doubling also doubles the added contribution. Always read composition from the rightmost factor acting first.

The **identity matrix** I_n has ones on its main diagonal, entries with equal row and column indices, and zeros elsewhere. It satisfies I_n x=x for x in ℝ^n. For m-by-n A, the correct identities are `I_m A=A` and `A I_n=A`. The two identities may have different sizes.

Matrix multiplication is associative where shapes permit: `(AB)C=A(BC)`. Expanding either entry gives the same finite double sum. Parentheses can change the amount of arithmetic needed to compute the product, but not its exact real value. Floating-point rounding can make different evaluation orders yield slightly different stored results.

### Step by step: order, the identity matrix and grouping

Three facts are stated here. Order matters (AB is usually not BA). The identity matrix leaves things unchanged, and its size depends on the side it multiplies from. Grouping does not matter for the exact value (associativity). Each gets a full calculation.

#### Order

**Say it aloud.** "Matrix multiplication is not commutative" means "swapping the two factors can change the product." Read `DS` as "D S", and by meaning as "S first, then D". Read `DSx` as "D of S of x". Do not read `DS` from left to right as "D, then S"; the factor next to the input acts first.

**How to think about it.** Given two matrices and both orders, ask three questions in order.

1. *Is AB defined?* Inner dimensions of `(shape of A)(shape of B)`.
2. *Is BA defined?* Inner dimensions of `(shape of B)(shape of A)`.
3. *If both are defined, do they have the same shape?* Only when A is m-by-n and B is n-by-m with m = n, that is, when both are square of the same size. Only then is the question "are they equal?" even meaningful, and the usual answer is no.

For the lesson's A (2-by-3) and B (3-by-2): AB is 2-by-2 and BA is 3-by-3. Both exist and they cannot be equal, because matrices of different shapes are never equal.

**By hand, every step.** The lesson's D and S:

```text
D = [2 0]      S = [1 1]
    [0 1]          [0 1].
```

First read each as a map on (x₁, x₂). D: output 1 is 2x₁ + 0x₂ = 2x₁, output 2 is 0x₁ + 1x₂ = x₂. So D doubles the first coordinate. S: output 1 is x₁ + x₂, output 2 is x₂. So S adds the second coordinate to the first.

DS, entry by entry (rows of D: (2, 0), (0, 1); columns of S: (1, 0), (1, 1)):

1. (1,1): 2·1 + 0·0 = 2.
2. (1,2): 2·1 + 0·1 = 2.
3. (2,1): 0·1 + 1·0 = 0.
4. (2,2): 0·1 + 1·1 = 1.
5. `DS = [[2, 2], [0, 1]]`.

SD, entry by entry (rows of S: (1, 1), (0, 1); columns of D: (2, 0), (0, 1)):

6. (1,1): 1·2 + 1·0 = 2.
7. (1,2): 1·0 + 1·1 = 1.
8. (2,1): 0·2 + 1·0 = 0.
9. (2,2): 0·0 + 1·1 = 1.
10. `SD = [[2, 1], [0, 1]]`.

The two products differ in one entry, (1,2): 2 against 1. Check by following the input x = (1, 1) through the maps one at a time:

11. S first: S(1, 1) = (1 + 1, 1) = (2, 1). Then D: D(2, 1) = (2·2, 1) = (4, 1). The product DS gives the same: (2·1 + 2·1, 0·1 + 1·1) = (4, 1).
12. D first: D(1, 1) = (2, 1). Then S: S(2, 1) = (2 + 1, 1) = (3, 1). The product SD gives the same: (2·1 + 1·1, 0 + 1) = (3, 1).
13. In words: "add, then double" doubles the added amount too (1 + 1 = 2, doubled to 4). "Double, then add" doubles only the first coordinate (2) and then adds 1 (3).

**Picture.**

![Two rows of three panels. Top row: the unit square, then a slanted shape after S, then a longer slanted shape after D whose far corner is at (4,1). Bottom row: the unit square, then a 2-by-1 rectangle after D, then a slanted shape after S whose far corner is at (3,1).](../../figures/023_order_matters.png)

Read each row from left to right, as time. The top row applies S and then D; its last panel is the matrix DS. The bottom row applies D and then S; its last panel is SD. In every panel the solid arrow is where e₁ went, the dashed arrow is where e₂ went (the two columns of the matrix in the panel's title), and the purple square marker is where the corner (1, 1) went. Look at the last panel of each row: the purple marker is at (4, 1) on top and at (3, 1) below, and the dashed arrow ends at (2, 1) on top and at (1, 1) below. Conclude: the same two operations in the two orders give two different shapes, so DS ≠ SD.

#### The identity matrix

**Say it aloud.** `I_n` is read "I sub n" or "the n by n identity". `I_n x = x` means "the identity matrix leaves every vector unchanged." `I_m A = A` and `A I_n = A` read "I m times A equals A" and "A times I n equals A".

**How to think about it.** The identity is to matrix multiplication what 1 is to multiplication of numbers. The question to ask is *which size?* The shape rule answers it. For an m-by-n matrix A, a matrix on the left must have m columns, so the identity on the left is I_m. A matrix on the right must have n rows, so the identity on the right is I_n. For the 2-by-3 A these are I₂ on the left and I₃ on the right, two different matrices.

**By hand, every step.** I₂A, by entries. I₂ has rows (1, 0) and (0, 1). The columns of A are (1, −1), (2, 0), (0, 3).

1. Row 1 of I₂ with each column of A: 1·1 + 0·(−1) = 1; 1·2 + 0·0 = 2; 1·0 + 0·3 = 0. Row 1 of the product is (1, 2, 0): row 1 of A.
2. Row 2 of I₂ with each column: 0·1 + 1·(−1) = −1; 0·2 + 1·0 = 0; 0·0 + 1·3 = 3. Row 2 of the product is (−1, 0, 3): row 2 of A.
3. So I₂A = A. The pattern in the arithmetic: the row (1, 0) keeps the first component of each column and discards the second; the row (0, 1) does the opposite.
4. On the other side, I₂ cannot be used: `A I₂` has shapes `(2×3)(2×2)`, with inner numbers 3 and 2. It is undefined. The right identity is I₃, and `A I₃` has shapes `(2×3)(3×3)`, giving 2-by-3.

#### Grouping

**Say it aloud.** `(AB)C = A(BC)` reads "A B, then times C, equals A times B C" and means "in a chain of products, you may choose which neighbouring pair to multiply first; you may not change the left-to-right order of the factors." Associative (grouping is free) and commutative (order is free) are different properties. Matrix multiplication has the first and lacks the second.

**By hand, every step.** Take the lesson's A and B and let C be the 2-by-1 matrix with entries 1 and 2 (a column). Shapes: `(2×3)(3×2)(2×1)`; every neighbouring pair of inner numbers matches; the result is 2-by-1.

1. Left grouping, (AB)C. AB = [[1, 2], [2, −3]] from the previous section. Times C: 1·1 + 2·2 = 5 and 2·1 + (−3)·2 = −4. Result (5, −4).
2. Right grouping, A(BC). BC: 1·1 + 0·2 = 1; 0·1 + 1·2 = 2; 1·1 + (−1)·2 = −1. So BC = (1, 2, −1). Then A(BC): 1·1 + 2·2 + 0·(−1) = 5 and (−1)·1 + 0·2 + 3·(−1) = −4. Result (5, −4).
3. The two groupings agree.
4. Count the multiplications for the direct row-column algorithm (m·n·p for each product). Left grouping: AB costs 2·3·2 = 12, then (AB)C costs 2·2·1 = 4; total 16. Right grouping: BC costs 3·2·1 = 6, then A(BC) costs 2·3·1 = 6; total 12. Same answer, different amount of work. This is the lesson's sentence "parentheses can change the amount of arithmetic".

**By hand, every step.** One example agreeing is not a proof. The original text gives the proof in one sentence, "Expanding either entry gives the same finite double sum"; here are both expansions. *Assumed:* A is m-by-n, B is n-by-p, C is p-by-q. *To show:* for every row i and column l, entry (i, l) of (AB)C equals entry (i, l) of A(BC).

1. `[(AB)C]_(i,l) = Σ_{k=1}^p (AB)_(i,k) C_(k,l)` — definition of the product, for the matrices AB (m-by-p) and C; the shared index k runs over the p columns of AB.
2. `= Σ_{k=1}^p [Σ_{j=1}^n A_(i,j) B_(j,k)] C_(k,l)` — definition of the product again, for the entry `(AB)_(i,k)`.
3. `= Σ_{k=1}^p Σ_{j=1}^n A_(i,j) B_(j,k) C_(k,l)` — distributive law: `C_(k,l)` multiplies each term of the inner sum.
4. Now the other grouping. `[A(BC)]_(i,l) = Σ_{j=1}^n A_(i,j) (BC)_(j,l)` — definition of the product, for A and the n-by-q matrix BC.
5. `= Σ_{j=1}^n A_(i,j) [Σ_{k=1}^p B_(j,k) C_(k,l)]` — definition of the product, for the entry `(BC)_(j,l)`.
6. `= Σ_{j=1}^n Σ_{k=1}^p A_(i,j) B_(j,k) C_(k,l)` — distributive law: `A_(i,j)` multiplies each term of the inner sum.
7. Steps 3 and 6 add the same n·p numbers `A_(i,j) B_(j,k) C_(k,l)`, one for each pair (j, k). Put them in a table with one row for each j and one column for each k: step 3 adds the table column by column, step 6 row by row. A finite sum has the same total in any order (commutative and associative laws of addition; the same move as step 5 of the derivation in the previous section). So the two entries are equal, for every i and l, and `(AB)C = A(BC)`.
8. Check with the numbers above, i = 1 and l = 1 (row 1 of A is (1, 2, 0), C has entries 1 and 2). The six terms `A_(1,j) B_(j,k) C_(k,1)` are: j = 1: 1·1·1 = 1 and 1·0·2 = 0; j = 2: 2·0·1 = 0 and 2·1·2 = 4; j = 3: 0·1·1 = 0 and 0·(−1)·2 = 0. Their total is 1 + 0 + 0 + 4 + 0 + 0 = 5, the first entry found by both groupings in steps 1 and 2 above.

**In Python, line by line.**

<!-- run:023-09 -->
```python
import numpy as np

D = np.array([[2, 0], [0, 1]])
S = np.array([[1, 1], [0, 1]])
x = np.array([1, 1])
print("DS =", (D @ S).tolist(), "  SD =", (S @ D).tolist())
print("S first, then D:", D @ (S @ x), "   D first, then S:", S @ (D @ x))
print("DS equals SD in every entry?", np.array_equal(D @ S, S @ D))

A = np.array([[1, 2, 0], [-1, 0, 3]])
B = np.array([[1, 0], [0, 1], [1, -1]])
C = np.array([[1], [2]])
I2, I3 = np.eye(2, dtype=int), np.eye(3, dtype=int)
print("I2 =", I2.tolist())
print("I2 @ A equals A?", np.array_equal(I2 @ A, A), "   A @ I3 equals A?", np.array_equal(A @ I3, A))
try:
    A @ I2
except ValueError as e:
    print("A @ I2 ->", type(e).__name__)

left = (A @ B) @ C
right = A @ (B @ C)
print("(AB)C =", left.ravel().tolist(), "  A(BC) =", right.ravel().tolist())

a, b, c = np.array([[0.1]]), np.array([[0.2]]), np.array([[0.3]])
print("floats, (ab)c =", ((a @ b) @ c).item())
print("floats, a(bc) =", (a @ (b @ c)).item())
```

<!-- out:023-09 -->
```text
DS = [[2, 2], [0, 1]]   SD = [[2, 1], [0, 1]]
S first, then D: [4 1]    D first, then S: [3 1]
DS equals SD in every entry? False
I2 = [[1, 0], [0, 1]]
I2 @ A equals A? True    A @ I3 equals A? True
A @ I2 -> ValueError
(AB)C = [5, -4]   A(BC) = [5, -4]
floats, (ab)c = 0.006000000000000001
floats, a(bc) = 0.006
```

- `(D @ S).tolist()` computes the product and converts the array to a plain list of rows, which prints on one line.
- `D @ (S @ x)` applies S to x and then D to the result: `[4 1]`. `S @ (D @ x)` does it in the other order: `[3 1]`.
- `np.array_equal(P, Q)` returns `True` when the two arrays have the same shape and equal entries. It prints `False` here.
- `np.eye(2, dtype=int)` builds the 2-by-2 identity. The name is a pun on the letter I. `dtype=int` asks for whole-number entries; without it NumPy would store 1.0 and 0.0.
- `A @ I2` is inside `try:` because it fails: `(2, 3) @ (2, 2)` has inner numbers 3 and 2. The `except` line prints the name of the error, `ValueError`.
- `C = np.array([[1], [2]])` is a 2-by-1 array: two rows, each with one number. `left` and `right` are the two groupings. `.ravel()` flattens a 2-by-1 array to a one-axis array so that it prints as `[5, -4]`.
- The last three lines use 1-by-1 matrices holding the floats 0.1, 0.2, 0.3. `.item()` extracts the single number. The two groupings print different last digits. Exact real arithmetic is associative; floating-point arithmetic rounds after each product, and the two groupings round at different places. This is the lesson's final sentence in that paragraph, made visible. Lesson 063 studies rounding.

**Common mistake.** Reading a product left to right as the order of events. Suppose the task is "double the first coordinate, then add the second coordinate to the first", and the reader writes `D @ S` because D comes first in the sentence.

<!-- run:023-10 -->
```python
import numpy as np

D = np.array([[2, 0], [0, 1]])   # double the first coordinate
S = np.array([[1, 1], [0, 1]])   # add the second coordinate to the first
x = np.array([1, 1])

step_by_step = S @ (D @ x)       # the task: D first, then S
print("the task, one step at a time:", step_by_step)
print("written D @ S:", (D @ S) @ x, " matches the task?", np.array_equal((D @ S) @ x, step_by_step))
print("written S @ D:", (S @ D) @ x, " matches the task?", np.array_equal((S @ D) @ x, step_by_step))
```

<!-- out:023-10 -->
```text
the task, one step at a time: [3 1]
written D @ S: [4 1]  matches the task? False
written S @ D: [3 1]  matches the task? True
```

`D @ S` gives `[4 1]`, which is not the task's `[3 1]`. The matrix for "D first, then S" is `S @ D`: the first operation is written last, next to x. Notice the mistake by pushing one test vector through the steps one at a time, as the first line does, and comparing. The repair is to write the chain from the vector outward: start with x, put the first operation immediately to its left, the second to the left of that.

**Why a researcher cares.** A deep network is a long composition, and its layers are applied in a fixed order. When column vectors are used, layer 1 then layer 2 is written `W₂W₁x`, right to left. Many codebases, including this repository's [`code/00_neural_net_numpy.py`](../../../code/00_neural_net_numpy.py) (lines 39 and 41: `z1 = X @ W1 + b1`, then `logits = h @ W2 + b2`), store each example as a **row** and multiply with the matrix on the right. In column notation that row is xᵀ, and the stored weight matrices are the transposes of the column-convention ones: this repository's `W1` has shape `(in, out)` (line 24), which is the shape of W₁ᵀ when W₁ is `(out, in)`. The chain then reads left to right, `xᵀW₁ᵀW₂ᵀ`, and the code `x @ W1 @ W2` computes exactly that. It is the transpose of `W₂W₁x`: the transpose of a product is the product of the transposes in reverse order (next section), so `(W₂W₁x)ᵀ = xᵀW₁ᵀW₂ᵀ`. Shapes check it: with W₁ of shape h-by-d and W₂ of shape o-by-h, `(1×d)(d×h)(h×o)` gives 1-by-o, the transpose of the o-by-1 result of `(o×h)(h×d)(d×1)`. Writing `x W₁ W₂` with the column-convention matrices themselves would not even fit when the layers are rectangular. Both conventions are correct and compute the same numbers. A paper written in one convention and code written in the other is the most common source of "my reimplementation does not match" in this area. Associativity matters in practice too: the same chain computed in a different grouping costs a different amount, and in floating point returns slightly different numbers, which is one reason two correct implementations do not agree to the last digit.

## Transpose exchanges input and output addresses

The **transpose** Aᵀ exchanges rows and columns: `(Aᵀ)_(j,i)=A_(i,j)`. An m-by-n matrix becomes n-by-m. For the displayed 2-by-3 A:

```text
Aᵀ = [1 −1]
     [2  0]
     [0  3].
```

Transposing twice returns A. Transposition is not matrix inversion; it rearranges entries and is defined for rectangular matrices. If x and y are column vectors of the same length, `xᵀy` is their dot product, viewed as a one-entry matrix or scalar. The product `xyᵀ` is instead a matrix with entry x_i y_j, called an **outer product**.

For x=(1,2) and y=(3,4), `xᵀy=11`, while `xyᵀ=[[3,4],[6,8]]`. Different shapes force different output objects. Likewise, `(AB)ᵀ=BᵀAᵀ`: entry (k,i) on both sides equals `Σ_j A_(i,j)B_(j,k)`. The order reverses along with the addresses.

### Step by step: transpose, the dot product as a matrix product, and the outer product

The section defines the transpose, uses it to write the dot product and the outer product as matrix products, and states the rule for the transpose of a product. One step at a time.

#### The transpose

**Say it aloud.** `Aᵀ` is read "A transpose". `(Aᵀ)_(j,i)=A_(i,j)` reads "the j i entry of A transpose equals the i j entry of A" and means "the entry that sat in row i, column j now sits in row j, column i." Do not read `Aᵀ` as "A to the power T"; the raised T is a label, not an exponent. Do not confuse it with the inverse (next lesson): the transpose only moves entries, and every matrix has one.

**How to think about it.**

1. *What kind of object is Aᵀ?* A matrix with the shape reversed: m-by-n becomes n-by-m.
2. *How do I build it?* Row 1 of A, written downward, is column 1 of Aᵀ. Row 2 of A is column 2 of Aᵀ. And so on.
3. *What is the check?* Transposing twice must return A, and the entry at (i, j) must have moved to (j, i).
4. *What is it not?* It is not a rotation of the page, and it does not change any number.

**By hand, every step.** For the 2-by-3 A with rows (1, 2, 0) and (−1, 0, 3):

1. The result has shape 3-by-2 (reverse the shape).
2. Row 1 of A is (1, 2, 0). Write it as column 1 of Aᵀ: the entries 1, 2, 0 go to addresses (1,1), (2,1), (3,1).
3. Row 2 of A is (−1, 0, 3). Write it as column 2 of Aᵀ: the entries −1, 0, 3 go to addresses (1,2), (2,2), (3,2).
4. Read the rows of the result: row 1 is (1, −1), row 2 is (2, 0), row 3 is (0, 3). This is the lesson's display.
5. Check one address: `A_(2,3) = 3`, and `(Aᵀ)_(3,2)` is row 3, position 2 of the result, which is 3.
6. Check by transposing again: row 1 of Aᵀ, (1, −1), becomes column 1; row 2, (2, 0), becomes column 2; row 3, (0, 3), becomes column 3. The rows of that matrix are (1, 2, 0) and (−1, 0, 3): A again.

**Picture.**

![Two grids. Left: A, 2-by-3, with its first row striped and the entry 3 in row 2, column 3 outlined. Right: A transpose, 3-by-2, with its first column striped the other way and the entry 3 in row 3, column 2 outlined. An arrow labelled transpose points from the left grid to the right one.](../../figures/023_transpose.png)

Look first at the striped cells. On the left they form row 1 of A: 1, 2, 0 from left to right. On the right the same three numbers form column 1 of the transpose, from top to bottom. Then look at the outlined cell: the 3 moved from address (2, 3) to address (3, 2). Conclude: transposing swaps the two indices of every entry, which turns rows into columns and reverses the shape.

#### xᵀy and xyᵀ

**Say it aloud.** `xᵀy` is read "x transpose y" and means "the dot product of x and y, written as a matrix product." `xyᵀ` is read "x y transpose" and means "the table of every product of a component of x with a component of y", the **outer product**. The two expressions differ only in where the transpose sits, and one is a single number while the other is a matrix.

**How to think about it.** Do the shape bookkeeping; it decides everything. A column vector of length n is an n-by-1 matrix. Its transpose is a 1-by-n matrix, a row.

- `xᵀy`: shapes `(1×n)(n×1)`. The inner numbers match (n and n). The result is 1-by-1: one number.
- `xyᵀ`: shapes `(n×1)(1×n)`. The inner numbers match (1 and 1). The result is n-by-n. The vectors need not even have the same length here: for x of length m and y of length n, `xyᵀ` is m-by-n.

**By hand, every step.** x = (1, 2), y = (3, 4).

1. `xᵀy`: the row (1, 2) times the column (3, 4). One row, one column, one entry: 1·3 + 2·4 = 3 + 8 = 11.
2. `xyᵀ`: the column (1, 2) times the row (3, 4). The rows of the left factor are (1) and (2), each of length 1. The columns of the right factor are (3) and (4), each of length 1. Each entry is a dot product of two vectors of length 1, which is one multiplication:
   - (1,1): 1·3 = 3
   - (1,2): 1·4 = 4
   - (2,1): 2·3 = 6
   - (2,2): 2·4 = 8
3. So `xyᵀ = [[3, 4], [6, 8]]`. Entry (i, j) is x_i·y_j, as the lesson states.
4. A check that connects the two: the sum of the diagonal entries of `xyᵀ` is 3 + 8 = 11, which is `xᵀy`. (The diagonal entries are x₁y₁ and x₂y₂, the terms of the dot product.)

#### The transpose of a product

**Say it aloud.** `(AB)ᵀ=BᵀAᵀ` reads "A B, all transposed, equals B transpose times A transpose" and means "to transpose a product, transpose each factor and reverse their order."

**How to think about it.** The order must reverse for the shapes to fit at all. If A is m-by-n and B is n-by-p, then AB is m-by-p and (AB)ᵀ is p-by-m. Bᵀ is p-by-n and Aᵀ is n-by-m, so `BᵀAᵀ` has shapes `(p×n)(n×m)`: defined, and p-by-m. The other order, `AᵀBᵀ`, has shapes `(n×m)(p×n)`, which needs m = p and even then gives an n-by-n matrix, the wrong shape unless everything is square.

**By hand, every step.** The proof first, for one entry. *To show:* entry (k, i) of both sides is the same number.

1. `[(AB)ᵀ]_(k,i) = (AB)_(i,k)` — definition of the transpose.
2. `= Σ_j A_(i,j) B_(j,k)` — definition of the product.
3. `= Σ_j B_(j,k) A_(i,j)` — commutative law of multiplication for the two numbers in each term.
4. `= Σ_j (Bᵀ)_(k,j) (Aᵀ)_(j,i)` — definition of the transpose, used for each factor.
5. `= (BᵀAᵀ)_(k,i)` — definition of the product, for the matrices Bᵀ and Aᵀ: first index k, shared index j, last index i.

Now numbers, with the square matrices D and S, where the wrong order is also defined and can be compared.

6. DS = [[2, 2], [0, 1]], so (DS)ᵀ = [[2, 0], [2, 1]] (row (2, 2) becomes the first column; row (0, 1) becomes the second).
7. Sᵀ = [[1, 0], [1, 1]] and Dᵀ = [[2, 0], [0, 1]] (D is unchanged by transposing; a matrix with that property is called **symmetric**).
8. SᵀDᵀ: (1,1): 1·2 + 0·0 = 2; (1,2): 1·0 + 0·1 = 0; (2,1): 1·2 + 1·0 = 2; (2,2): 1·0 + 1·1 = 1. Result [[2, 0], [2, 1]]. Equal to step 6.
9. The wrong order, DᵀSᵀ: (1,1): 2·1 + 0·1 = 2; (1,2): 2·0 + 0·1 = 0; (2,1): 0·1 + 1·1 = 1; (2,2): 0·0 + 1·1 = 1. Result [[2, 0], [1, 1]]. Not equal to step 6: entry (2,1) is 1 where it should be 2.

For the lesson's A and B a coincidence hides the reversal: AB = [[1, 2], [2, −3]] happens to be symmetric, so (AB)ᵀ = AB. The rule still holds (BᵀAᵀ = [[1, 2], [2, −3]]), and the wrong order `AᵀBᵀ` is a 3-by-3 matrix, so it cannot be the answer. The snippet below prints all of these.

**In Python, line by line.**

<!-- run:023-11 -->
```python
A = [[1, 2, 0],
     [-1, 0, 3]]
m, n = len(A), len(A[0])
At = [[A[i][j] for i in range(m)] for j in range(n)]
print("A transpose (plain Python):", At)
print("A_(2,3) =", A[1][2], "  (A transpose)_(3,2) =", At[2][1])

import numpy as np

An = np.array(A)
print("shapes:", An.shape, "->", An.T.shape, "  transposed twice equals A?", np.array_equal(An.T.T, An))

x = np.array([[1], [2]])     # a column: shape (2, 1)
y = np.array([[3], [4]])
print("x.T @ y has shape", (x.T @ y).shape, "and value", (x.T @ y).tolist())
print("x @ y.T has shape", (x @ y.T).shape, "and value", (x @ y.T).tolist())

D = np.array([[2, 0], [0, 1]])
S = np.array([[1, 1], [0, 1]])
print("(DS).T    =", (D @ S).T.tolist())
print("S.T @ D.T =", (S.T @ D.T).tolist())
print("D.T @ S.T =", (D.T @ S.T).tolist(), " <- wrong order")

B = np.array([[1, 0], [0, 1], [1, -1]])
print("(AB).T    =", (An @ B).T.tolist(), "  B.T @ A.T =", (B.T @ An.T).tolist())
print("A.T @ B.T has shape", (An.T @ B.T).shape)
```

<!-- out:023-11 -->
```text
A transpose (plain Python): [[1, -1], [2, 0], [0, 3]]
A_(2,3) = 3   (A transpose)_(3,2) = 3
shapes: (2, 3) -> (3, 2)   transposed twice equals A? True
x.T @ y has shape (1, 1) and value [[11]]
x @ y.T has shape (2, 2) and value [[3, 4], [6, 8]]
(DS).T    = [[2, 0], [2, 1]]
S.T @ D.T = [[2, 0], [2, 1]]
D.T @ S.T = [[2, 0], [1, 1]]  <- wrong order
(AB).T    = [[1, 2], [2, -3]]   B.T @ A.T = [[1, 2], [2, -3]]
A.T @ B.T has shape (3, 3)
```

- `At = [[A[i][j] for i in range(m)] for j in range(n)]`: the **outer** comprehension now runs over `j`, the column index of A, and the inner one over `i`. So the first row built is `[A[0][0], A[1][0]]`, which is column 1 of A. Swapping which loop is outside is the whole transpose. Compare with the lesson's own `transpose = tuple(tuple(A[i][j] for i in range(2)) for j in range(3))`.
- `At[2][1]` is row 3, column 2 of the transpose in one-based counting. It prints 3, the same as `A[1][2]`.
- `An.T` is NumPy's transpose. `.T` is an attribute, not a function call: no brackets after it. Say: "A dot T", and think "A transpose".
- `x = np.array([[1], [2]])` has two pairs of square brackets on purpose. It is a 2-by-1 array, a true column. `x.T` is then 1-by-2.
- `x.T @ y` has shape `(1, 1)` and prints `[[11]]`: a matrix with one entry. `x @ y.T` has shape `(2, 2)` and prints `[[3, 4], [6, 8]]`.
- The three lines with D and S print step 6, step 8 and step 9 of the hand calculation.
- The last two lines show the rectangular case: `(AB).T` and `B.T @ A.T` are equal, and `A.T @ B.T` is 3-by-3.

**Common mistake.** In NumPy a one-axis array (shape `(n,)`) is neither a row nor a column, and `.T` does nothing to it. A reader who writes vectors as `np.array([1, 2])` and expects `x @ y.T` to be the outer product gets a number.

<!-- run:023-12 -->
```python
import numpy as np

x = np.array([1, 2])
y = np.array([3, 4])
print("x.shape:", x.shape, "  x.T.shape:", x.T.shape)
print("x.T @ y =", x.T @ y)
print("x @ y.T =", x @ y.T, " <- expected a 2-by-2 table")
print("np.outer(x, y) =", np.outer(x, y).tolist())
print("x[:, None] @ y[None, :] =", (x[:, None] @ y[None, :]).tolist())
print("shapes after indexing:", x[:, None].shape, y[None, :].shape)
```

<!-- out:023-12 -->
```text
x.shape: (2,)   x.T.shape: (2,)
x.T @ y = 11
x @ y.T = 11  <- expected a 2-by-2 table
np.outer(x, y) = [[3, 4], [6, 8]]
x[:, None] @ y[None, :] = [[3, 4], [6, 8]]
shapes after indexing: (2, 1) (1, 2)
```

Both `x.T @ y` and `x @ y.T` print 11. The transpose of an array with one axis has nothing to swap, so `x.T` is `x`, and `@` between two one-axis arrays is defined as their dot product (source 2). Notice the mistake by printing shapes: `x.T.shape` is `(2,)`, not `(1, 2)`. Two repairs: call `np.outer(x, y)`, which says what you mean; or give the arrays two axes. `x[:, None]` inserts a new axis of length 1 after the first, turning shape `(2,)` into `(2, 1)`, a column; `y[None, :]` makes shape `(1, 2)`, a row. Their product is the 2-by-2 table.

**Why a researcher cares.** This is a preview of network training (source 7). A **loss** is one number that measures prediction error. A **gradient** lists the local rates of change of that loss as individual inputs or parameters change, with the others held fixed. For a matrix, these rates can be stored at the corresponding matrix addresses. The **forward pass** computes predictions and the loss from the input. The **backward pass** calculates these rates from the loss back toward earlier layers. Here `h` holds the layer's inputs, `W2` its weights, and `logits` its output scores; `dlogits`, `dW2` and `dh` hold the loss gradients for those scores, weights and inputs. [Lesson 045](../05_calculus/045_multivariable_derivatives_and_jacobians.md) teaches the calculus behind these rates. For now, read "gradient flows backwards" as "calculate how an earlier quantity affects the loss."

Transposes appear wherever a formula written for column vectors meets code that stores examples in rows, and wherever gradients flow backwards. In [`code/00_neural_net_numpy.py`](../../../code/00_neural_net_numpy.py), line 51 computes the gradient of the loss with respect to a weight matrix as `dW2 = h.T @ dlogits`, and line 53 sends the gradient back through the layer with `dh = dlogits @ W2.T`. The forward pass multiplied by `W2`; the backward pass multiplies by `W2.T`. The first of those lines is a sum of outer products, one for each example. [Math 2A](../../../tutorial/00_math_foundations_2a_lists_to_matrix_multiplication.md), section 2A.11, covers the transpose from the Python side. A misplaced transpose on a square matrix raises no error; the usual symptom is a model that trains, but badly.

## A table of examples needs a declared layout

Suppose X contains N examples as rows and d features as columns, so its shape is N-by-d. Suppose W describes h neurons, each with d input weights, so W has shape h-by-d. The preactivation table without biases is `XWᵀ`, with shape N-by-h. Entry (i,j) sums the products of example i's features and neuron j's weights.

If hidden biases are b₁,...,b_h, add b_j to every entry in column j. This repeated addition is an explicit operation, not ordinary addition of an N-by-h matrix and an h-by-one matrix. Some array libraries provide automatic rules called broadcasting; a library accepting a shape does not by itself prove the intended examples and features were aligned.

The same single example written as a column uses Wx instead. These formulas agree on their individual weighted sums while storing examples differently. Write down each axis meaning before choosing where to transpose.

### Step by step: a batch of examples through one layer

Up to here a matrix acted on one vector. In practice many input vectors are processed at once, stacked in a table. This section says how the shapes then work, and warns that a shape that fits is not proof of a correct layout.

**Say it aloud.** `XWᵀ` is read "X W transpose" and means "the table whose entry in row i, column j is example i dotted with the weights of neuron j." State the layout as a sentence every time: "X has one **row** for each example and one **column** for each feature; W has one row for each neuron and one column for each feature."

A **batch** is a set of examples processed together. A **feature** is one measured number of an example. A **neuron** here means one weighted sum of the features. The **preactivation** is that weighted sum, before any nonlinear function is applied to it.

**How to think about it.**

1. *What does each axis mean?* Write it next to each shape. X: N-by-d = (examples, features). W: h-by-d = (neurons, features).
2. *Which axis should be summed?* Features: each neuron adds up weight × feature. So the feature axis must be the inner dimension of the product.
3. *Does XW fit?* `(N×d)(h×d)`: inner numbers d and h. Not in general. And if d = h it would fit and sum the wrong axis.
4. *What does fit?* Transpose W. `(N×d)(d×h)`: inner numbers d and d, the feature axis. The result is N-by-h = (examples, neurons). Each row is still one example.
5. *Where does the bias go?* There is one bias for each neuron, so b has length h and b_j belongs to column j of the result. The same b_j is added to every example's entry in that column.
6. *How does this relate to Wx for one example?* Row i of `XWᵀ` equals `W x⁽ⁱ⁾` written as a row, where x⁽ⁱ⁾ is example i as a column. The batch formula is the single-example formula, transposed and stacked.

**By hand, every step.** Take N = 2 examples, d = 3 features, h = 2 neurons, with numbers from earlier sections:

```text
X = [2  −1  4]   (example 1)       W = [ 1  2  0]   (neuron 1)      b = (3, 1)
    [1   0  2]   (example 2)           [−1  0  3]   (neuron 2)
```

1. Shapes: X is 2-by-3, W is 2-by-3, Wᵀ is 3-by-2. `(2×3)(3×2)` gives 2-by-2 = (examples, neurons).
2. The columns of Wᵀ are the rows of W: (1, 2, 0) for neuron 1 and (−1, 0, 3) for neuron 2.
3. Entry (1,1): example 1 with neuron 1: 2·1 + (−1)·2 + 4·0 = 2 − 2 + 0 = 0.
4. Entry (1,2): example 1 with neuron 2: 2·(−1) + (−1)·0 + 4·3 = −2 + 0 + 12 = 10.
5. Entry (2,1): example 2 with neuron 1: 1·1 + 0·2 + 2·0 = 1.
6. Entry (2,2): example 2 with neuron 2: 1·(−1) + 0·0 + 2·3 = −1 + 0 + 6 = 5.
7. `XWᵀ = [[0, 10], [1, 5]]`.
8. Add the bias, column by column. Column 1 gets b₁ = 3: 0 + 3 = 3 and 1 + 3 = 4. Column 2 gets b₂ = 1: 10 + 1 = 11 and 5 + 1 = 6. Result `[[3, 11], [4, 6]]`.
9. Check by the single-example route: example 1 as a column is x = (2, −1, 4), and Wx = (0, 10) from the second section. Then Wx + b = (0 + 3, 10 + 1) = (3, 11), which is row 1 of step 8. Example 2 is (1, 0, 2), the vector called u in the linearity section, where Au = (1, 5). Then (1 + 3, 5 + 1) = (4, 6), which is row 2.

**Picture.**

![Four grids in a row. X, 2-by-3, rows labelled example 1 and example 2, columns labelled feat. 1 to 3, first row striped. W transpose, 3-by-2, columns labelled neuron 1 and neuron 2, second column striped. Their product, 2-by-2, with the entry 10 in row 1, column 2 outlined. Then the result with bias, entries 3, 11, 4, 6, with a small grid above it holding the bias 3 and 1 over the two columns.](../../figures/023_batch_layout.png)

Look first at the labels around the grids: they are the declared layout. X's rows are examples and its columns are features. Wᵀ's columns are neurons, and its rows line up with features. The striped row (example 1) and the striped column (neuron 2) meet in the outlined entry of the product, 10. Follow the arrow to the last grid: the bias row above it has one number over each neuron column, and each number is added to every entry beneath it, so 10 becomes 11. Conclude: after the product the rows are still examples and the columns are neurons; the feature axis was the one summed away.

**In Python, line by line.** First with loops, then with NumPy and its broadcasting rule.

<!-- run:023-13 -->
```python
X = [[2, -1, 4],
     [1, 0, 2]]          # (examples, features) = (2, 3)
W = [[1, 2, 0],
     [-1, 0, 3]]         # (neurons, features)  = (2, 3)
b = [3, 1]               # one bias for each neuron
N, d, h = len(X), len(X[0]), len(W)

Z = [[0] * h for _ in range(N)]
for i in range(N):            # each example
    for j in range(h):        # each neuron
        Z[i][j] = sum(X[i][k] * W[j][k] for k in range(d))   # sum over features
print("X W^T          =", Z)
Y = [[Z[i][j] + b[j] for j in range(h)] for i in range(N)]
print("with the bias  =", Y)

import numpy as np

Xn, Wn, bn = np.array(X), np.array(W), np.array(b)
print("shapes:", Xn.shape, "@", Wn.T.shape, "->", (Xn @ Wn.T).shape, "  bias shape:", bn.shape)
print(Xn @ Wn.T + bn)
print("one example as a column, W @ x + b =", Wn @ Xn[0] + bn)
```

<!-- out:023-13 -->
```text
X W^T          = [[0, 10], [1, 5]]
with the bias  = [[3, 11], [4, 6]]
shapes: (2, 3) @ (3, 2) -> (2, 2)   bias shape: (2,)
[[ 3 11]
 [ 4  6]]
one example as a column, W @ x + b = [ 3 11]
```

- `N, d, h = len(X), len(X[0]), len(W)` sets `N` to 2 (examples), `d` to 3 (features) and `h` to 2 (neurons). The comments beside `X` and `W` are the declared layout; keep such comments in real code.
- `Z = [[0] * h for _ in range(N)]` builds an N-by-h table of zeros. `[0] * h` is a list of `h` zeros. The name `_` is a convention for a loop variable whose value is not used.
- The loops fill `Z[i][j]` with the sum over the feature index `k` of `X[i][k] * W[j][k]`. Look at where `k` sits: in the second position of both. That is `X` times the **transpose** of `W`; with `W[k][j]` it would be `X` times `W`.
- `Y` adds `b[j]` to the entry in column `j`, for every row `i`.
- `Xn @ Wn.T` is the product in NumPy; the printed shapes are `(2, 3) @ (3, 2) -> (2, 2)`.
- `Xn @ Wn.T + bn` adds an array of shape `(2,)` to an array of shape `(2, 2)`. NumPy allows this by **broadcasting**: it lines the shapes up from the right. Each aligned pair must have equal lengths or include a length of 1; a missing leading axis counts as length 1. Entries along length-1 axes are reused to fit the other array (source 3). Here `bn`, shape `(2,)`, is treated as one row and repeated for each row of the table. So `bn[j]` is added down column `j`, which is what the layout requires. The lesson's sentence "this repeated addition is an explicit operation" is about this: the mathematics adds an N-by-h matrix of repeated biases; the library builds the repetition for you.
- The last line treats example 1 alone, as a vector: `Wn @ Xn[0] + bn` prints `[ 3 11]`, the first row of the table.

**Common mistake.** Trusting that "no error" means "aligned". Here the batch has as many examples as the layer has neurons (N = h = 2), and the bias is stored as a column. Broadcasting accepts it and adds each bias along a **row**.

<!-- run:023-14 -->
```python
import numpy as np

X = np.array([[2, -1, 4], [1, 0, 2]])     # (examples, features)
W = np.array([[1, 2, 0], [-1, 0, 3]])     # (neurons, features)
b = np.array([3, 1])                      # shape (2,): one bias for each neuron
b_column = b.reshape(2, 1)                # shape (2, 1)

right = X @ W.T + b
wrong = X @ W.T + b_column
print("right (bias down each neuron column):")
print(right)
print("wrong (bias along each example row), no error raised:")
print(wrong)

try:
    print(X @ W)
except ValueError as e:
    print("X @ W ->", type(e).__name__)

X3 = np.array([[2, -1, 4], [1, 0, 2], [0, 1, 1]])   # now three examples
try:
    print(X3 @ W.T + b_column)
except ValueError as e:
    print("three examples with the column bias ->", type(e).__name__ + ":", e)
```

<!-- out:023-14 -->
```text
right (bias down each neuron column):
[[ 3 11]
 [ 4  6]]
wrong (bias along each example row), no error raised:
[[ 3 13]
 [ 2  6]]
X @ W -> ValueError
three examples with the column bias -> ValueError: operands could not be broadcast together with shapes (3,2) (2,1) 
```

The wrong table is `[[3, 13], [2, 6]]` where the right one is `[[3, 11], [4, 6]]`. In the wrong one, example 1 received bias 3 on both neurons and example 2 received bias 1 on both: the bias followed the example instead of the neuron. Nothing failed, because a `(2, 2)` table plus a `(2, 1)` column is a legal broadcast. The error appears only when the batch size changes to 3, and then the message complains about shapes `(3,2)` and `(2,1)`. Code like this passes a test with one batch size and breaks, or silently gives wrong numbers, with another. Notice it by testing with N, d and h all different (for example 5, 3, 2), so that no two axes can be confused, and by checking one entry off the diagonal (row number different from column number) against a hand calculation. On the diagonal the right and the wrong tables always agree (3 and 6 here): the wrong version adds the bias numbered by the row, the right one the bias numbered by the column, and on the diagonal those are the same number. The middle lines show the loud version of a layout error: `X @ W` without the transpose fails because the inner numbers are 3 and 2.

**Why a researcher cares.** PyTorch's `nn.Linear` documents its computation as `y = xAᵀ + b` with the weight stored as `(out_features, in_features)` (source 5): the formula of this section, with W called A. This repository's NumPy network stores the weight the other way, as `(in, out)`, and computes `X @ W1 + b1` with no transpose; its line 24 says so in a comment: `# (in, out) because we compute x @ W` ([`code/00_neural_net_numpy.py`](../../../code/00_neural_net_numpy.py)). [Math 2A](../../../tutorial/00_math_foundations_2a_lists_to_matrix_multiplication.md), sections 2A.19 and 2A.21, walks through the bias broadcast and a full linear layer. When you load weights saved by one convention into code that uses the other, a missing transpose is an error if the layer is rectangular, and a silent corruption if it is square. Checking the axis meanings, not only the shapes, is the habit that prevents it.

## Python calculator experiment

Predict every output. Nested tuples store rows. In `A[i][j]`, the first index selects a row and the second selects an entry within it. The product expression below creates each result entry with an explicit sum over the shared dimension. The fixed arrays are rectangular with compatible shapes; this block is a calculator example, not a general validated matrix library.

```python
A = ((1, 2, 0), (-1, 0, 3))
B = ((1, 0), (0, 1), (1, -1))
x = (2, -1, 4)
Ax = tuple(sum(A[i][j] * x[j] for j in range(3))
           for i in range(2))
AB = tuple(tuple(sum(A[i][j] * B[j][k] for j in range(3))
                 for k in range(2))
           for i in range(2))
transpose = tuple(tuple(A[i][j] for i in range(2))
                  for j in range(3))
print(len(A), len(A[0]))
print(Ax)
print(AB)
print(transpose)
```

Expect `2 3`, `(0, 10)`, `((1, 2), (2, -3))`, and `((1, -1), (2, 0), (0, 3))`. Explain aloud which index is summed and which indices remain. As a boundary check, predict Ax for the three-component zero vector: every output must be zero. A nonzero bias would change that check for an affine map.

### Step by step: the lesson's own program, one line at a time

The program above computes three things with comprehensions packed tightly: Ax, AB and the transpose. A comprehension is a loop written inside brackets. To read one, unpack it into the loop it stands for.

**Say it aloud.** Read `sum(A[i][j] * x[j] for j in range(3))` as "the sum, for j from zero to two, of A i j times x j." Read `tuple(... for i in range(2))` as "make a tuple with one item for i equal to zero and one for i equal to one." Then read the nested line from the outside in: "for each row i, the sum over j of A i j times x j."

**How to think about it.** For each comprehension ask: which index is in the innermost `for` attached to `sum`? That index is summed and disappears. Which indices belong to the outer `for` clauses? Those remain and become the positions of the result.

- `Ax`: `j` is summed; `i` remains. One index remains, so the result is a vector, with one item for each `i`: length 2.
- `AB`: `j` is summed; `i` and `k` remain. Two indices remain, so the result is a matrix. The outermost `for` is over `i`, so `i` numbers the rows; the middle `for` is over `k`, so `k` numbers the entries within a row.
- `transpose`: nothing is summed. The outer `for` is over `j` and the inner over `i`, so the result's rows are numbered by A's column index.

**In Python, line by line.** The same three results with the comprehensions unpacked into loops, and the boundary check the lesson asks for.

<!-- run:023-15 -->
```python
A = ((1, 2, 0), (-1, 0, 3))
B = ((1, 0), (0, 1), (1, -1))
x = (2, -1, 4)

Ax = []
for i in range(2):                 # i is kept: one output for each row
    total = 0
    for j in range(3):             # j is summed
        total += A[i][j] * x[j]
    Ax.append(total)
print("Ax =", tuple(Ax))

AB = []
for i in range(2):                 # i is kept: the row of the result
    row = []
    for k in range(2):             # k is kept: the position in that row
        total = 0
        for j in range(3):         # j is summed: the shared dimension
            total += A[i][j] * B[j][k]
        row.append(total)
    AB.append(tuple(row))
print("AB =", tuple(AB))

transpose = []
for j in range(3):                 # the outer loop is over A's columns
    transpose.append(tuple(A[i][j] for i in range(2)))
print("transpose =", tuple(transpose))

zero = (0, 0, 0)
print("A times the zero vector =", tuple(sum(A[i][j] * zero[j] for j in range(3)) for i in range(2)))
bias = (3, 1)
print("affine map at the zero vector =",
      tuple(sum(A[i][j] * zero[j] for j in range(3)) + bias[i] for i in range(2)))

import numpy as np

print("einsum ij,jk->ik =", np.einsum("ij,jk->ik", np.array(A), np.array(B)).tolist())
x, y = np.array([1, 2]), np.array([3, 4])
print("einsum i,i->i =", np.einsum("i,i->i", x, y).tolist())
print("einsum i,i-> =", np.einsum("i,i->", x, y))
```

<!-- out:023-15 -->
```text
Ax = (0, 10)
AB = ((1, 2), (2, -3))
transpose = ((1, -1), (2, 0), (0, 3))
A times the zero vector = (0, 0)
affine map at the zero vector = (3, 1)
einsum ij,jk->ik = [[1, 2], [2, -3]]
einsum i,i->i = [3, 8]
einsum i,i-> = 11
```

- `A = ((1, 2, 0), (-1, 0, 3))` uses round brackets: a tuple of tuples. A tuple is like a list, but it cannot be changed after it is made. Indexing works the same way: `A[1][2]` is 3.
- In the first block, `total += A[i][j] * x[j]` means `total = total + A[i][j] * x[j]`. After the inner loop finishes for `i = 0`, `total` is 0; for `i = 1`, it is 10. `tuple(Ax)` converts the list `[0, 10]` to the tuple `(0, 10)`, matching the lesson's expected output.
- In the second block there are three loops, one for each index of `Σ_j A_(i,j) B_(j,k)`. The innermost, over `j`, is the sum. `row.append(total)` puts one finished entry into the current row; `AB.append(tuple(row))` puts the finished row into the result. The output is `((1, 2), (2, -3))`.
- In the third block the loop is over `j`, and for each `j` the inner comprehension collects `A[0][j]` and `A[1][j]`, which is column `j` of A. Those columns become the rows of the result: `((1, -1), (2, 0), (0, 3))`.
- The lines with `zero` are the boundary check. A matrix map sends the zero vector to `(0, 0)`: every product has a zero factor. The affine map with bias (3, 1) sends it to `(3, 1)`, the bias. This is the zero test of the linearity section, run on the lesson's own A.
- The `einsum("ij,jk->ik", ...)` line is the same product in NumPy's index notation. In `np.einsum("ij,jk->ik", A, B)` the text before the arrow names the indices of each input (`ij` for A, `jk` for B), and the text after the arrow names the indices that are kept (`ik`). The index `j` appears in both inputs and not after the arrow, so it is summed (source 4). It prints `[[1, 2], [2, -3]]`.
- The final three lines test what the arrow changes. In `"i,i->i"`, i occurs in both inputs but is kept after the arrow: multiply matching components without summing, giving `[3, 8]`. In `"i,i->"`, no index is kept, so the products are added: 3 + 8 = 11. Say: "keep the labels after the arrow; sum the input labels absent from the output." Repetition alone does not decide summation in this explicit notation.

**Common mistake.** Swapping the two `for` clauses of a nested comprehension and expecting the same matrix. The outer `for` decides the rows of the result.

<!-- run:023-16 -->
```python
A = ((1, 2, 0), (-1, 0, 3))
B = ((1, 0), (0, 1), (1, -1))

AB = tuple(tuple(sum(A[i][j] * B[j][k] for j in range(3)) for k in range(2)) for i in range(2))
swapped = tuple(tuple(sum(A[i][j] * B[j][k] for j in range(3)) for i in range(2)) for k in range(2))
print("outer loop over i:", AB)
print("outer loop over k:", swapped)

D = ((2, 0), (0, 1))
S = ((1, 1), (0, 1))
DS = tuple(tuple(sum(D[i][j] * S[j][k] for j in range(2)) for k in range(2)) for i in range(2))
DS_swapped = tuple(tuple(sum(D[i][j] * S[j][k] for j in range(2)) for i in range(2)) for k in range(2))
print("DS, outer loop over i:", DS)
print("DS, outer loop over k:", DS_swapped)
```

<!-- out:023-16 -->
```text
outer loop over i: ((1, 2), (2, -3))
outer loop over k: ((1, 2), (2, -3))
DS, outer loop over i: ((2, 2), (0, 1))
DS, outer loop over k: ((2, 0), (2, 1))
```

For A and B the two versions print the same thing, `((1, 2), (2, -3))`, and a reader could conclude that the order of the `for` clauses does not matter. It does: the swapped version builds the **transpose** of the product, and AB happens to be symmetric, so its transpose looks the same. With D and S the difference shows: `((2, 2), (0, 1))` against `((2, 0), (2, 1))`. Two lessons in one: the outer `for` numbers the rows; and a test case with special structure (a symmetric answer) can hide a bug. Choose test matrices with no symmetry and with all dimensions different.

**Why a researcher cares.** The triple loop of this section directly implements the entry formula. Its three index ranges give m·n·p scalar multiplications for this algorithm. Other algorithms can compute the same product with a different count; the entry formula defines the answer, not the sequence of operations a library must use. The `einsum` line of the snippet names the kept indices `i`, `k` and the summed index `j` explicitly, and that notation is widely used for attention and other operations on arrays with more than two axes. Lesson 030 of this course studies such index sums under the name contraction, and [Math 2A](../../../tutorial/00_math_foundations_2a_lists_to_matrix_multiplication.md), section 2A.20, counts the multiplications. If you can say which index is summed and which are kept, you can read any such expression.

## Mental model

A matrix is a machine made of several weighted sums with declared input and output slots. Rows compute outputs, columns show individual input contributions, and matrix products connect compatible machines. A rectangular table can also be stored data, so the machine interpretation depends on how the application uses it. Shape agreement permits an operation; it does not establish the meanings of its axes.

## Speaking the language

Read `A∈ℝ^(m×n)` as “A is an m-by-n real matrix.” Read A_(i,j) as “entry in row i, column j.” Read ABx as “apply B to x, then apply A.” Read Aᵀ as “A transpose.” Say whether an expression produces a scalar, vector, or matrix before calculating it.

## Translation practice

“Output i is the weighted sum of the inputs” becomes `y_i=Σ_j A_(i,j)x_j`, and Python `sum(A[i][j] * x[j] for j in range(n))` with zero-based indices. Repair “matrix multiplication multiplies matching entries”: its entries are row-column sums, with a shared index. Repair “sending zero to zero proves linearity”: t² is a counterexample.

## Exercises

1. A has shape 3-by-4. What lengths must x and Ax have? What shape has Aᵀ?
2. Calculate Ax for `A=[[2,−1],[0,3]]` and x=(4,2), using both the row and column views.
3. Give A and b for `F(x₁,x₂)=(x₁+2x₂−4,3x₁+5)`. Is F linear?
4. Compute AB and BA for `A=[[1,1],[0,1]]`, `B=[[2,0],[0,3]]`.
5. If A is 2-by-3 and B is 3-by-4, give the shape of AB. Is BA defined?
6. For x=(2,−1), calculate xᵀx and xxᵀ. Explain their different output shapes.
7. Show by a concrete input that F(t)=t+1 fails additivity. State its matrix part and bias in one dimension.
8. A batch has ten examples and three features; four neurons each see every feature. Give shapes of X, W, Wᵀ, and XWᵀ. Explain how four biases enter the output table.

## Worked solutions

1. x has four components, Ax has three, and Aᵀ has shape 4-by-3. The input dimension matches A's columns.
2. Row calculations give `(8−2,6)=(6,6)`. Columns give `4(2,0)+2(−1,3)=(6,6)`.
3. `A=[[1,2],[3,0]]`, b=(−4,5). F is affine and not linear because F(0)=b≠0.
4. `AB=[[2,3],[0,3]]`, whereas `BA=[[2,2],[0,3]]`. Compatible square shapes do not make the products equal.
5. AB is 2-by-4. BA is undefined: B has four columns but A has two rows, so the shared dimensions do not match.
6. xᵀx=5, a scalar. `xxᵀ=[[4,−2],[−2,1]]`, a 2-by-2 matrix. The former sums over components; the latter keeps both component addresses.
7. At u=v=0, F(u+v)=1 but F(u)+F(v)=2. Its matrix part is the one-entry matrix [1] and its bias is one.
8. X is 10-by-3, W is 4-by-3, Wᵀ is 3-by-4, and XWᵀ is 10-by-4. Bias b_j is added to all ten entries of output column j.

## Checkpoint

Let A map ℝ³ to ℝ² and B map ℝ² to ℝ³. State shapes of A, B, AB, and BA, then explain why AB and BA cannot be equal matrices. The shapes are 2-by-3, 3-by-2, 2-by-2, and 3-by-3. Finally explain why F(x)=Ax+b and G(y)=Cy+d compose to `G(F(x))=(CA)x+(Cb+d)`, an affine map whose bias cannot generally be discarded.

[Previous lesson](022_dot_products_norms_and_projections.md) · [Next lesson](024_elimination_and_linear_systems.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

When a matrix, or an expression with matrices, appears in a paper or in code, ask these in order. Answer each in a full sentence before you compute.

1. **What is the shape of each object, and what does each axis mean?** "W is 4-by-3: four neurons, three input features."
2. **Is this table a map or stored data?** A weight matrix is a map. A batch is data. The arithmetic is the same; the meaning is not.
3. **For each product: do the inner dimensions match, and what is the output shape?** Write `(m×n)(n×p) → (m×p)` before any entry.
4. **Which index is summed and which are kept?** The summed index is the shared, inner one.
5. **Which factor acts first?** The one next to the vector. With column vectors that is the rightmost matrix.
6. **Is the map linear or affine?** Look for an added constant. Ask what happens to the zero vector.
7. **Does each multiplication sign mean a matrix product or an entrywise product?** In NumPy and PyTorch, `@` against `*`.
8. **Which convention is in use: columns (`Wx`) or rows (`xWᵀ`)?** Find every transpose and say why it is there.
9. **Would my test catch a swapped index?** Use dimensions that are all different and matrices with no symmetry.

### Where this lives in real systems

Each pointer below was opened and checked on 2026-12-08.

- A layer as "matrix times input plus bias": [Chapter 3](../../../tutorial/03_neural_networks_from_zero.md), section 3.3, and the line `z1 = X @ W1 + b1` (line 39) of [`code/00_neural_net_numpy.py`](../../../code/00_neural_net_numpy.py).
- The same layer in PyTorch: `nn.Linear(2, hidden)` on line 21 of [`code/00_neural_net_torch.py`](../../../code/00_neural_net_torch.py); the weight has shape `(out_features, in_features)` and the layer computes `y = xAᵀ + b` (source 5).
- Why layers without a nonlinear step collapse into one: [Chapter 3](../../../tutorial/03_neural_networks_from_zero.md), section 3.2.
- Attention scores as a matrix product `QKᵀ`: line 43 of [`code/01_attention_numpy.py`](../../../code/01_attention_numpy.py), and [Chapter 6](../../../tutorial/06_attention_intuition.md), section 6.3.
- Transposes in the backward pass: lines 51 and 53 of [`code/00_neural_net_numpy.py`](../../../code/00_neural_net_numpy.py).
- The same material built from Python lists upward, in smaller steps still: [Math 2A](../../../tutorial/00_math_foundations_2a_lists_to_matrix_multiplication.md), sections 2A.9 to 2A.22. The continuation (rank, column space, low-rank weight updates): [Chapter 17](../../../tutorial/17_linear_algebra_deeper.md), section 17.2 "A matrix is a map".

### A small investigation

**Question.** The lesson says AB "need not" equal BA. How rare is it for two matrices to commute? Take every 2-by-2 matrix whose entries are −1, 0 or 1, and every ordered pair of them.

**Prediction, written before running.** There are 3⁴ = 81 such matrices, so 81 × 81 = 6561 ordered pairs. Some pairs must commute: each matrix with itself (81 pairs), and the zero matrix and the identity with everything. Beyond those I expect few. My prediction: fewer than one pair in four commutes.

**Method.** Enumerate all 6561 ordered pairs with exact integer arithmetic and count the pairs with AB = BA. No sampling, so there is no randomness in the answer.

**Criterion, decided before running.** If the fraction is below 0.25 the prediction stands. If it is 0.25 or more the prediction is wrong and my picture of "commuting is rare" needs repair.

<!-- run:023-17 -->
```python
from itertools import product


def matmul(A, B):
    return tuple(tuple(sum(A[i][j] * B[j][k] for j in range(2)) for k in range(2)) for i in range(2))


matrices = [((a, b), (c, d)) for a, b, c, d in product((-1, 0, 1), repeat=4)]
pairs = [(A, B) for A in matrices for B in matrices]
commuting = [(A, B) for A, B in pairs if matmul(A, B) == matmul(B, A)]
print("matrices:", len(matrices), "  ordered pairs:", len(pairs))
print("commuting pairs:", len(commuting), "  fraction:", round(len(commuting) / len(pairs), 4))

with_itself = sum(1 for A, B in commuting if A == B)
print("of those, a matrix paired with itself:", with_itself)

commute_with_all = [A for A in matrices if all(matmul(A, B) == matmul(B, A) for B in matrices)]
print("matrices that commute with every matrix in the set:", commute_with_all)

diagonal = [M for M in matrices if M[0][1] == 0 and M[1][0] == 0]
print("diagonal matrices:", len(diagonal),
      "  all pairs of them commute:", all(matmul(A, B) == matmul(B, A) for A in diagonal for B in diagonal))
```

<!-- out:023-17 -->
```text
matrices: 81   ordered pairs: 6561
commuting pairs: 817   fraction: 0.1245
of those, a matrix paired with itself: 81
matrices that commute with every matrix in the set: [((-1, 0), (0, -1)), ((0, 0), (0, 0)), ((1, 0), (0, 1))]
diagonal matrices: 9   all pairs of them commute: True
```

Line by line, for the pieces of Python that are new in this snippet:

- `from itertools import product` takes the function `product` from the standard library's `itertools` module. It is not the matrix product. `product((-1, 0, 1), repeat=4)` supplies every ordered group of four values chosen from −1, 0, 1, repeats allowed: `(-1, -1, -1, -1)` first, then `(-1, -1, -1, 0)`, and so on, 3⁴ = 81 groups in all. It does the work of four nested `for` loops (page 000, section "Imports and the standard library the lessons use").
- `matrices = [((a, b), (c, d)) for a, b, c, d in product(...)]` unpacks each group of four into the names `a`, `b`, `c`, `d` and builds the matrix with rows `(a, b)` and `(c, d)`. Say: "the list of matrices a b, c d, for every choice of a, b, c, d."
- `pairs = [(A, B) for A in matrices for B in matrices]` has two `for` clauses; the first one is the outer loop. It makes 81 · 81 = 6561 ordered pairs, so (A, B) and (B, A) are both in the list.
- `commuting = [... if matmul(A, B) == matmul(B, A)]` keeps only the pairs for which the test after `if` is `True`. `==` between two tuples of tuples is `True` when every entry agrees.
- `sum(1 for A, B in commuting if A == B)` is a generator expression inside `sum`: it produces the number 1 for each commuting pair whose two matrices are the same, and `sum` adds those ones, so the result is a count, 81. Say: "the number of commuting pairs with A equal to B."
- `all(matmul(A, B) == matmul(B, A) for B in matrices)` is `True` when the comparison is `True` for every `B` in the list, and `False` as soon as one `B` fails. It is the code form of "for every B". The comprehension around it keeps each `A` that passes, and three do.
- `diagonal` keeps the matrices whose two entries off the diagonal, `M[0][1]` and `M[1][0]`, are zero; the last line checks every ordered pair of them with `all`.

**Result.** 817 of the 6561 ordered pairs commute: a fraction of 0.1245, about one pair in eight. The prediction (below one in four) stands. Of the 817, 81 are a matrix paired with itself. Exactly three matrices in the set commute with all the others: the zero matrix, the identity, and minus the identity, each of which is a number times the identity. All nine diagonal matrices commute with each other, which is one family of exceptions worth remembering: two diagonal matrices scale each coordinate separately, and two scalings of the same coordinate can be done in either order.

**What would have changed my mind.** A fraction of 0.25 or more. Note what the experiment does not show. It covers one small, special set (entries −1, 0, 1, with many zeros, and zeros make commuting more likely). It says nothing about 3-by-3 matrices or about matrices with other entries. The honest summary is: "in this set, about 12 % of ordered pairs commute; commuting is the exception and needs a reason."

### Say it in one minute

Speak this from memory, then in your own words.

"A matrix is a table of numbers with a shape, rows by columns, and an entry is addressed by its row and then its column. A matrix acts on a vector: each output is the dot product of one row with the input, so the input length must equal the number of columns and the output length is the number of rows. The same result is a weighted sum of the columns, with the input components as weights, so the columns show where the standard basis vectors go. A map is linear when adding or scaling before the map gives the same as after it; every matrix map is linear, and a linear map sends zero to zero. Adding a fixed bias gives an affine map, which is what a neural-network layer is. Multiplying two matrices composes their maps: the right one acts first, the inner dimensions must match, and entry i k is row i of the left factor dotted with column k of the right factor. Order matters, grouping does not. The transpose swaps rows and columns and reverses the order of a product. For a batch X stored with examples in rows, and weights W stored with one row per neuron, the layer is X times W transpose plus a bias for each column; if W is stored with one column per neuron, as in this repository's NumPy network, it is X times W with no transpose. A shape that fits does not prove the axes mean what I intended."

## More practice, fully worked

The problems go from routine to hard. Try each one on paper before reading its solution. The last snippet of this section checks every numerical answer.

**Problem 1 (by hand, routine).** Let `A = [[3, 0, −1], [2, 1, 4]]` and x = (1, 2, −2). Compute Ax by rows and again by columns.

*Solution.*

1. Shapes: A is 2-by-3, x has 3 components. Defined; the result has 2 components.
2. Row 1, (3, 0, −1): products 3·1 = 3, 0·2 = 0, (−1)·(−2) = 2. Sum: 3 + 0 = 3, then 3 + 2 = 5.
3. Row 2, (2, 1, 4): products 2·1 = 2, 1·2 = 2, 4·(−2) = −8. Sum: 2 + 2 = 4, then 4 + (−8) = −4.
4. By rows, Ax = (5, −4).
5. Columns of A: (3, 2), (0, 1), (−1, 4). Scale: 1·(3, 2) = (3, 2); 2·(0, 1) = (0, 2); (−2)·(−1, 4) = (2, −8).
6. Add: (3, 2) + (0, 2) = (3, 4); then (3, 4) + (2, −8) = (5, −4).
7. Both views give (5, −4).

**Problem 2 (by hand, routine).** Let `P = [[1, 2], [3, 4]]` and `Q = [[0, 1, 2], [1, 0, −1]]`. Compute PQ. Is QP defined?

*Solution.*

1. Shapes: `(2×2)(2×3)`. Inner numbers 2 and 2 match. PQ is 2-by-3.
2. Rows of P: (1, 2), (3, 4). Columns of Q: (0, 1), (1, 0), (2, −1).
3. (1,1): 1·0 + 2·1 = 2. (1,2): 1·1 + 2·0 = 1. (1,3): 1·2 + 2·(−1) = 0.
4. (2,1): 3·0 + 4·1 = 4. (2,2): 3·1 + 4·0 = 3. (2,3): 3·2 + 4·(−1) = 2.
5. `PQ = [[2, 1, 0], [4, 3, 2]]`.
6. Check with the column view on column 3: P applied to (2, −1) is 2·(1, 3) + (−1)·(2, 4) = (2, 6) + (−2, −4) = (0, 2). That is column 3 of step 5.
7. QP has shapes `(2×3)(2×2)`: inner numbers 3 and 2. Not defined.

**Problem 3 (find and repair the error).** A solution sheet says: "For `M = [[1, 2], [3, 4]]` and `N = [[5, 6], [7, 8]]`, the product is `MN = [[5, 12], [21, 32]]`." Find the error, name it, and give the correct product.

*Solution.*

1. Test one entry against the definition. Entry (1,1) should be row 1 of M with column 1 of N: 1·5 + 2·7 = 19. The sheet has 5.
2. The sheet's entries are 1·5, 2·6, 3·7, 4·8: each entry of M times the entry of N at the same address. That is the entrywise product, not the matrix product. In NumPy it is what `M * N` computes.
3. Correct product, entry by entry: (1,1): 1·5 + 2·7 = 5 + 14 = 19. (1,2): 1·6 + 2·8 = 6 + 16 = 22. (2,1): 3·5 + 4·7 = 15 + 28 = 43. (2,2): 3·6 + 4·8 = 18 + 32 = 50.
4. `MN = [[19, 22], [43, 50]]`.
5. Check by the column view: M applied to column 1 of N, (5, 7), is 5·(1, 3) + 7·(2, 4) = (5, 15) + (14, 28) = (19, 43). That is column 1 of step 4.
6. How to notice this kind of error without recomputing everything: the entrywise product never mixes rows with columns, so its (1,1) entry uses only the two (1,1) entries. For 2-by-2 matrices the true (1,1) entry is `M_(1,1)N_(1,1) + M_(1,2)N_(2,1)`, so the two differ exactly when `M_(1,2)N_(2,1)` is not zero. Here it is 2·7 = 14 (5 against 19), and one entry exposes the error. It need not: with the D and S of the order section, `D_(1,2)S_(2,1) = 0·0 = 0`, and `D * S` and `D @ S` both have 2 at (1,1); they differ only at (1,2) (0 against 2). So check two or three entries, not one, or check a whole column with the column view as in step 5.

**Problem 4 (explain aloud).** Explain to a colleague, without writing anything, why in the product AB the matrix B acts first, and why the number of columns of A must equal the number of rows of B.

*Model answer.* "AB is defined so that AB times x equals A times the vector Bx, for every x. The vector x stands to the right, so the matrix that touches it first is B: B takes x and produces Bx. Then A takes Bx. So reading from the vector outward, the order of events is B, then A, which is right to left on the page. For that to work, what B produces has to be something A accepts. B produces a vector with one component for each row of B. A accepts a vector with one component for each column of A, because each row of A is dotted with the input. So the number of rows of B has to equal the number of columns of A. Those are the two inner numbers when I write the shapes next to each other, m by n times n by p. The outer numbers, m and p, are what is left: AB takes inputs of length p and returns outputs of length m."

Things a good spoken answer contains: the defining property (AB)x = A(Bx); the phrase "next to the vector acts first"; the reason for the shape rule in terms of what one map outputs and the next accepts; and the resulting shape.

**Problem 5 (coding).** Write a plain-Python function `matmul(A, B)` for matrices stored as lists of rows. It must check that each input is rectangular and that the inner dimensions match, raise `ValueError` with a useful message otherwise, and return a new list of rows. Test it on a valid product, on a shape mismatch and on a ragged input.

*Solution.*

<!-- run:023-18 -->
```python
def shape(M):
    """Return (rows, columns) of a list of rows; raise ValueError if the rows have different lengths."""
    if len(M) == 0 or len(M[0]) == 0:
        raise ValueError("a matrix needs at least one row and one column")
    width = len(M[0])
    for index, row in enumerate(M):
        if len(row) != width:
            raise ValueError(f"row {index + 1} has {len(row)} entries; row 1 has {width}")
    return len(M), width


def matmul(A, B):
    """The matrix product AB: entry (i, k) is the sum over j of A[i][j] * B[j][k]."""
    m, n = shape(A)
    n2, p = shape(B)
    if n != n2:
        raise ValueError(f"inner dimensions differ: ({m}x{n})({n2}x{p})")
    return [[sum(A[i][j] * B[j][k] for j in range(n)) for k in range(p)] for i in range(m)]


A = [[1, 2, 0], [-1, 0, 3]]
B = [[1, 0], [0, 1], [1, -1]]
print("AB =", matmul(A, B))
print("BA =", matmul(B, A))

for left, right in ((A, A), ([[1, 2], [3]], B)):
    try:
        matmul(left, right)
    except ValueError as e:
        print("ValueError:", e)

identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
print("A times I3 equals A:", matmul(A, identity) == A)
```

<!-- out:023-18 -->
```text
AB = [[1, 2], [2, -3]]
BA = [[1, 2, 0], [-1, 0, 3], [2, 2, -3]]
ValueError: inner dimensions differ: (2x3)(2x3)
ValueError: row 2 has 1 entries; row 1 has 2
A times I3 equals A: True
```

Line by line. `shape(M)` takes the width of the first row and compares every other row with it; `enumerate(M)` yields each row together with its position, starting at 0, and the message reports the position plus one so that it reads in the mathematical count. `matmul` calls `shape` on both inputs, which also performs the rectangular check, and then compares the two inner numbers `n` and `n2`. Only after both checks pass does it compute, with the same triple pattern as in the lesson: `i` and `k` in the outer two `for` clauses (kept), `j` inside `sum` (summed). The tests print the 2-by-2 product AB, the 3-by-3 product BA, the message for `(2x3)(2x3)`, the message for the ragged matrix whose second row has one entry, and `True` for the identity check. The design choice to notice: the checks come first and say what is wrong in the vocabulary of the mathematics ("inner dimensions"), so that the error can be acted on.

**Problem 6 (connects to machine learning).** A network has two layers and no nonlinear function between them. Layer 1 is `F(x) = Ax + b` with `A = [[1, 2], [0, 1]]` and b = (1, −1). Layer 2 is `G(y) = Cy + d` with `C = [[2, 0], [1, 1]]` and d = (0, 3). (a) Compute G(F(x)) for x = (1, 1), one layer at a time. (b) Find one matrix M and one vector c with G(F(x)) = Mx + c for every x, and check it at x = (1, 1). (c) What does this say about stacking such layers?

*Solution.*

1. (a) Layer 1 at x = (1, 1): Ax = (1·1 + 2·1, 0·1 + 1·1) = (3, 1). Add b: (3 + 1, 1 + (−1)) = (4, 0). So F(x) = (4, 0).
2. Layer 2 at y = (4, 0): Cy = (2·4 + 0·0, 1·4 + 1·0) = (8, 4). Add d: (8 + 0, 4 + 3) = (8, 7). So G(F(x)) = (8, 7).
3. (b) Derive the general form. `G(F(x)) = C(Ax + b) + d` — substitute F(x) for y.
4. `= C(Ax) + Cb + d` — C is a matrix map, so it is additive: C(u + v) = Cu + Cv with u = Ax and v = b.
5. `= (CA)x + (Cb + d)` — C(Ax) = (CA)x by the definition of the matrix product. So M = CA and c = Cb + d.
6. Compute CA. Rows of C: (2, 0), (1, 1). Columns of A: (1, 0), (2, 1). (1,1): 2·1 + 0·0 = 2. (1,2): 2·2 + 0·1 = 4. (2,1): 1·1 + 1·0 = 1. (2,2): 1·2 + 1·1 = 3. So `M = [[2, 4], [1, 3]]`.
7. Compute Cb + d. Cb = (2·1 + 0·(−1), 1·1 + 1·(−1)) = (2, 0). Add d: (2 + 0, 0 + 3) = (2, 3). So c = (2, 3).
8. Check at x = (1, 1): Mx = (2·1 + 4·1, 1·1 + 3·1) = (6, 4). Add c: (6 + 2, 4 + 3) = (8, 7). Equal to step 2.
9. (c) The two layers together are one affine map, with weight CA and bias Cb + d. The second layer added no new kind of function: any number of affine layers in a row can be replaced by one. The order of the product is CA, not AC, because A acts first. The new bias is not b + d: the first bias passes through the second weight matrix. To gain anything from depth, a nonlinear function must sit between the layers ([Chapter 3](../../../tutorial/03_neural_networks_from_zero.md), section 3.2).

**Problem 7 (geometry, harder).** (a) Write the 2-by-2 matrix R that turns every vector a quarter turn anticlockwise, using the fact that its columns are the images of e₁ and e₂. (b) Compute R² = RR (R applied twice) and R⁴ = RRRR (R applied four times) and say what they do. A power of a square matrix means repeated matrix multiplication; it does not mean raising each entry to the power. (c) Let `H = [[1, 0], [0, −1]]`. Describe H in words and decide whether HR = RH.

*Solution.*

1. (a) A quarter turn anticlockwise takes e₁ = (1, 0), which points right, to the vector pointing up: (0, 1). It takes e₂ = (0, 1), which points up, to the vector pointing left: (−1, 0).
2. The columns of the matrix are those images, in order: column 1 is (0, 1) and column 2 is (−1, 0). So `R = [[0, −1], [1, 0]]`. (Read by rows: first row (0, −1), second row (1, 0).)
3. Check on another vector: R(1, 1) = (0·1 + (−1)·1, 1·1 + 0·1) = (−1, 1). The vector (1, 1) points up and to the right; (−1, 1) points up and to the left, a quarter turn on. Consistent.
4. (b) R² = RR. (1,1): 0·0 + (−1)·1 = −1. (1,2): 0·(−1) + (−1)·0 = 0. (2,1): 1·0 + 0·1 = 0. (2,2): 1·(−1) + 0·0 = −1. So `R² = [[−1, 0], [0, −1]]`, which sends (x₁, x₂) to (−x₁, −x₂): a half turn. That is what two quarter turns should be.
5. R⁴ = RRRR = (RR)(RR) = R²R², because grouping is free (associativity, section "Order and identity need explicit shapes"). (1,1): (−1)(−1) + 0·0 = 1. (1,2): (−1)·0 + 0·(−1) = 0. (2,1): 0·(−1) + (−1)·0 = 0. (2,2): 0·0 + (−1)(−1) = 1. So R⁴ = I₂: four quarter turns return every vector to where it started.
6. (c) H sends (x₁, x₂) to (x₁, −x₂): it keeps the first coordinate and flips the sign of the second. It is a reflection in the horizontal axis.
7. HR: rows of H (1, 0), (0, −1); columns of R (0, 1), (−1, 0). (1,1): 1·0 + 0·1 = 0. (1,2): 1·(−1) + 0·0 = −1. (2,1): 0·0 + (−1)·1 = −1. (2,2): 0·(−1) + (−1)·0 = 0. So `HR = [[0, −1], [−1, 0]]`.
8. RH: rows of R (0, −1), (1, 0); columns of H (1, 0), (0, −1). (1,1): 0·1 + (−1)·0 = 0. (1,2): 0·0 + (−1)(−1) = 1. (2,1): 1·1 + 0·0 = 1. (2,2): 1·0 + 0·(−1) = 0. So `RH = [[0, 1], [1, 0]]`.
9. HR ≠ RH. Check with e₁: turn then reflect, HR e₁ = column 1 of HR = (0, −1). Reflect then turn, RH e₁ = column 1 of RH = (0, 1). The two orders send e₁ to opposite points.

**Problem 8 (proof, hard).** Let T be any linear map from ℝ² to ℝ². Prove that T is a matrix map: there is a 2-by-2 matrix A with T(x) = Ax for every x, and its columns are T(e₁) and T(e₂). Then use this: if T(1, 0) = (3, 1) and T(0, 1) = (−2, 5), find T(4, −1).

*Solution.* *Assumed:* T satisfies additivity and homogeneity. *To show:* T(x) = Ax, where A has columns T(e₁) and T(e₂).

1. Any x = (x₁, x₂) can be written as `x = x₁e₁ + x₂e₂` — check: x₁(1, 0) + x₂(0, 1) = (x₁, 0) + (0, x₂) = (x₁, x₂).
2. `T(x) = T(x₁e₁ + x₂e₂)` — apply T to both sides of step 1.
3. `= T(x₁e₁) + T(x₂e₂)` — additivity, with u = x₁e₁ and v = x₂e₂.
4. `= x₁T(e₁) + x₂T(e₂)` — homogeneity, used twice, with a = x₁ and then a = x₂.
5. Let A be the matrix whose first column is the vector T(e₁) and whose second column is T(e₂). The column view says `Ax = x₁A_:1 + x₂A_:2 = x₁T(e₁) + x₂T(e₂)`.
6. Steps 4 and 5 give T(x) = Ax. The vector x was arbitrary, so this holds for every x.
7. Where each hypothesis was used: additivity in step 3, homogeneity in step 4. Without either the argument stops. For an affine map with a nonzero bias, step 3 already fails.
8. The numbers: A has columns (3, 1) and (−2, 5), so `A = [[3, −2], [1, 5]]`. Then T(4, −1) = 4·(3, 1) + (−1)·(−2, 5) = (12, 4) + (2, −5) = (14, −1).
9. Check by rows: (3·4 + (−2)(−1), 1·4 + 5·(−1)) = (12 + 2, 4 − 5) = (14, −1).

The meaning of this result: a linear map on ℝ² is completely described by four numbers, the images of the two standard basis vectors. Nothing about T is left once those are known. The same argument with n basis vectors shows that every linear map from ℝ^n to ℝ^m is given by an m-by-n matrix. This is why the lesson can treat "linear map" and "matrix" as two views of one thing.

**Checking every numerical answer above.**

<!-- run:023-19 -->
```python
import numpy as np

A = np.array([[3, 0, -1], [2, 1, 4]])
print("P1:", (A @ np.array([1, 2, -2])).tolist())

P = np.array([[1, 2], [3, 4]])
Q = np.array([[0, 1, 2], [1, 0, -1]])
print("P2:", (P @ Q).tolist())

M = np.array([[1, 2], [3, 4]])
N = np.array([[5, 6], [7, 8]])
print("P3: entrywise", (M * N).tolist(), "  matrix product", (M @ N).tolist())

A1, b1 = np.array([[1, 2], [0, 1]]), np.array([1, -1])
C, d = np.array([[2, 0], [1, 1]]), np.array([0, 3])
x = np.array([1, 1])
print("P6: layer by layer", (C @ (A1 @ x + b1) + d).tolist(),
      "  M =", (C @ A1).tolist(), "  c =", (C @ b1 + d).tolist(),
      "  Mx + c =", ((C @ A1) @ x + (C @ b1 + d)).tolist())

R = np.array([[0, -1], [1, 0]])
H = np.array([[1, 0], [0, -1]])
print("P7: R^2 =", (R @ R).tolist(), "  R^4 =", (R @ R @ R @ R).tolist())
print("P7: HR =", (H @ R).tolist(), "  RH =", (R @ H).tolist())

T = np.array([[3, -2], [1, 5]])
print("P8:", (T @ np.array([4, -1])).tolist())
```

<!-- out:023-19 -->
```text
P1: [5, -4]
P2: [[2, 1, 0], [4, 3, 2]]
P3: entrywise [[5, 12], [21, 32]]   matrix product [[19, 22], [43, 50]]
P6: layer by layer [8, 7]   M = [[2, 4], [1, 3]]   c = [2, 3]   Mx + c = [8, 7]
P7: R^2 = [[-1, 0], [0, -1]]   R^4 = [[1, 0], [0, 1]]
P7: HR = [[0, -1], [-1, 0]]   RH = [[0, 1], [1, 0]]
P8: [14, -1]
```

## Notebook

The companion notebook is the workbench for this lesson: [pq023_matrices_and_linear_maps.ipynb](../../../notebooks/prereq_steps/pq023_matrices_and_linear_maps.ipynb) (its source, in Jupytext percent format, is `pq023_matrices_and_linear_maps.py` beside it). It follows the lesson's order. Before each code cell it says what the cell does, gives a line to say aloud and asks for a prediction; after the cell it says what to notice. Every number you can change is marked `# <- edit me`: the matrix and the input vector of the row and column views, the 2-by-2 matrix and the bias applied to the unit square, the two matrices whose order is compared, and the batch, weights and bias of a layer. It redraws this lesson's figures from your numbers, and it ends with five "Try it" exercises, each with a worked answer cell that runs.

## Sources

**Primary sources**

All were opened on 2026-12-08. The mathematical statements of this lesson (the definitions, the linearity of matrix maps, the product formula, the transpose rule) are proved in the lesson itself; the sources below support the facts about software and about where the ideas are used.

1. Python Software Foundation, *The Python Tutorial*, section 5 "Data Structures" (Python 3.13): list comprehensions, nested list comprehensions (including the transposition example), tuples. <https://docs.python.org/3.13/tutorial/datastructures.html>. And *Built-in Types*, "Common Sequence Operations" (Python 3.13): `s + t` is concatenation, `s[i]` has origin 0, an out-of-range index raises `IndexError`. <https://docs.python.org/3.13/library/stdtypes.html>. Used in: the Step by step parts on entries and on the calculator program.
2. NumPy Developers, *NumPy v2.5 Manual*, `numpy.matmul`: the semantics of the `@` operator, 2-D arguments "are multiplied like conventional matrices", a 1-D argument is promoted and the added axis removed afterwards, `ValueError` when the last dimension of the first argument differs from the second-to-last of the second. <https://numpy.org/doc/stable/reference/generated/numpy.matmul.html>. Also `numpy.ndarray.T` (the transpose of a 1-D array is unchanged) <https://numpy.org/doc/stable/reference/generated/numpy.ndarray.T.html> and `numpy.outer` (`out[i, j] = a[i] * b[j]`) <https://numpy.org/doc/stable/reference/generated/numpy.outer.html>. Used in: every NumPy snippet.
3. NumPy Developers, *NumPy v2.5 Manual*, "Broadcasting": shapes are compared from the trailing dimension; two dimensions are compatible when they are equal or one of them is 1; otherwise `ValueError: operands could not be broadcast together`. <https://numpy.org/doc/stable/user/basics.broadcasting.html>. Used in: the batch section and the `A * x` mistake.
4. NumPy Developers, *NumPy v2.5 Manual*, `numpy.einsum`: in implicit mode, repeated labels are summed; in explicit mode, labels after `->` are retained and input labels absent from the output are summed; `'ij,jk'` is matrix multiplication. <https://numpy.org/doc/stable/reference/generated/numpy.einsum.html>. Used in: the calculator section.
5. PyTorch Contributors, *PyTorch documentation*, `torch.nn.Linear` (version 2.15 page): "Applies an affine linear transformation to the incoming data: y = xAᵀ + b"; weight of shape `(out_features, in_features)`; bias of shape `(out_features)`. <https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html>. The weight shape was also checked on this machine's installed PyTorch. Used in: the "Why a researcher cares" paragraphs on shapes, on affine maps and on batches.
6. A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, I. Polosukhin, "Attention Is All You Need", arXiv:1706.03762, submitted 12 June 2017, section 3.2.1, equation (1): `Attention(Q, K, V) = softmax(QKᵀ/√d_k)V`, with queries, keys and values "packed together" into matrices. <https://arxiv.org/abs/1706.03762>; full text: <https://arxiv.org/html/1706.03762v7>. Used in: the "Why a researcher cares" paragraph on the matrix product.

7. PyTorch Contributors, *Automatic Differentiation with torch.autograd*, sections "Computing Gradients" and "More on Computational Graphs": loss gradients and the roles of the forward and backward passes. <https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html>. Accessed 2026-12-08. Used in: the training preview in the transpose section.

**Secondary sources to expand with**

Each was opened on 2026-12-08 to confirm that it exists and covers what is said here.

- G. Strang, MIT OpenCourseWare 18.06 *Linear Algebra* (Spring 2010), video lectures. Lecture 3, "Multiplication and inverse matrices", gives several ways to multiply matrices (by entries, by columns, by rows); lecture 5 covers transposes. <https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/>
- G. Sanderson (3Blue1Brown), *Linear Algebra* series, chapter 3 "Linear transformations and matrices" and the lesson "Matrix multiplication as composition": animated versions of this lesson's unit-square pictures; the columns of a matrix as the landing places of the basis vectors; products read right to left. <https://www.3blue1brown.com/lessons/linear-transformations> and <https://www.3blue1brown.com/lessons/matrix-multiplication>
- M. P. Deisenroth, A. A. Faisal, C. S. Ong, *Mathematics for Machine Learning*, Cambridge University Press, 2020, chapter 2 "Linear Algebra": the same objects in the notation used by machine-learning papers; free PDF from the authors. <https://mml-book.github.io/>
- J. Hefferon, *Linear Algebra* (free textbook): proves every result, with many computational examples and a worked answer to every exercise; its chapter on linear maps and matrices is the full treatment of the result in Problem 8. <https://hefferon.net/linearalgebra/>

**Unverified**

Nothing. Every external statement in the added text is covered by a source above or by a run shown in the lesson.

[Previous lesson](022_dot_products_norms_and_projections.md) · [Next lesson](024_elimination_and_linear_systems.md) · [Course map](../../COURSE_MAP.md)
