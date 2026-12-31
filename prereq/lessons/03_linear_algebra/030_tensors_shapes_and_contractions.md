# 030 Tensors shapes broadcasting and contractions

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. After each section there is a "Step by step" part that slows the section down. For every operation it gives, in this order: the shape rule in words, how to say it aloud, a tiny case computed by hand entry by entry, the same case with nested Python loops, then with NumPy, then with `np.einsum`, with the shapes printed at each step. The aim is one skill: to predict the shape of an expression, and what each entry of the result means, before you run it. Run every snippet yourself and write your predicted shape on paper first. Each snippet is a complete program.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

A note on tools. The original text below says that an array library comes in a later lesson, and its own program uses plain Python lists. The step-by-step part of [lesson 021](021_vectors_and_shapes.md) has since introduced NumPy, so this layer uses both: plain lists and loops first, where every index is visible, and then the NumPy call that does the same thing. `np.einsum` is new here and is taught from nothing in the section on contractions.

## Prerequisites

Complete lessons 021–029. You need indexed sums, vectors, rectangular matrices, transpose, and matrix multiplication. This lesson develops the array conventions used in neural-network code using ordinary Python lists. A later scientific-computing lesson will introduce a numerical array library and verify its actual API behavior.

## Learning goals

Read array axes and shapes as part of an equation's meaning. Distinguish elementwise operations, contractions, and reshaping. Explain broadcasting through virtual expansion rather than guessed shapes. Derive a batched dense-layer expression and identify silent semantic shape errors.

## An array has axes as well as values

In machine-learning programming, a **tensor** commonly means a rectangular multidimensional numerical array. A scalar has zero axes; a vector one; a matrix two. A three-axis array might store batch, sequence-position, and feature axes. The **shape** lists the length of each axis in order. A shape `(2,3,4)` describes 24 entries indexed by triples `(i,j,k)` with `0≤i<2`, `0≤j<3`, and `0≤k<4` under zero-based indexing.

Mathematical tensors in geometry carry specified transformation laws under basis changes. The array usage here is a programming convention; knowing an array's shape alone does not establish those geometric transformation laws. Say which meaning you intend.

The number of axes is sometimes called tensor **rank** in programming, but that is distinct from matrix rank as the dimension of a column space. A 100-by-100 zero matrix has two axes and algebraic rank zero. We will say **number of axes** or **ndim** for the array property to reduce ambiguity.

Axes need semantic names. Shape `(B,T,D)` may mean B examples, T token positions, D features, but the same integers could describe images or measurements. A shape match does not prove that two arrays' axes have corresponding meanings. Record both the lengths and the labels.

### Step by step: axes, shape, number of entries and indexing

This part slows down four ideas: what an axis and a shape are and how to count entries, how to index and what shape an index leaves behind, why "rank" has two unrelated meanings, and why a shape does not tell you what the axes mean.

#### Idea 1: axis, shape and the number of entries

**Say it aloud.** Read the shape `(2,3,4)` as "two by three by four". Read it by meaning as "an array with three axes, of lengths two, three and four". Say "axis zero has length two, axis one has length three, axis two has length four". Read `0≤i<2` as "i is at least zero and less than two", so `i` is 0 or 1. Do not say "a three-dimensional array of dimension four": the word "dimension" is used both for the number of axes and for the length of one axis, and the sentence becomes unreadable. This layer says **axis** for a slot in the shape, **number of axes** for how many slots there are, and **length** for the size of one axis.

**How to think about it.** Ask these questions in order.

1. *What kind of object is this?* A rectangular block of numbers. "Rectangular" means every row has the same length, every grid has the same number of rows, and so on: no ragged edges.
2. *What is an axis?* One direction along which you can count through the block. A list of numbers has one. A table has two: down the rows and across the columns. A stack of tables has three: which table, which row, which column.
3. *What is the shape?* A tuple of whole numbers, one per axis, in a fixed order: the length of axis 0, then of axis 1, and so on. The order is part of the shape: `(2,3,4)` and `(4,3,2)` are different shapes.
4. *How many entries?* The product of the lengths. Each choice of an index along axis 0 can be combined with each choice along axis 1 and each along axis 2, so the counts multiply (the multiplication rule of lesson 019).
5. *What is the smallest example?* A scalar: zero axes, shape `()`, the empty tuple. Its number of entries is the product of no lengths, which is 1 by the same convention that makes an empty sum 0.
6. *What would break it?* A ragged nested list, such as `[[1, 2], [3]]`, has no shape: its "rows" have different lengths.
7. *What is it not saying?* The shape does not say what the numbers mean, and it does not say what any axis stands for.

**By hand, every step.** Count the entries of shape `(2,3,4)` and list the allowed indices.

1. Axis 0 has length 2. Its index `i` can be 0 or 1. (Zero-based indexing: a length `L` allows the indices `0, 1, ..., L−1`.)
2. Axis 1 has length 3. Its index `j` can be 0, 1 or 2.
3. Axis 2 has length 4. Its index `k` can be 0, 1, 2 or 3.
4. For one fixed `i` and one fixed `j` there are 4 entries, one per `k`.
5. For one fixed `i` there are 3 values of `j`, each with 4 entries: `3 × 4 = 12` entries.
6. There are 2 values of `i`, each with 12 entries: `2 × 12 = 24` entries.

Check by a different route: multiply in the other order, `(2 × 3) × 4 = 6 × 4 = 24`. Multiplication is associative, so the total does not depend on how the axes are grouped.

The largest index triple is `(1, 2, 3)`, not `(2, 3, 4)`. The shape gives lengths; the last valid index on each axis is one less.

**In Python, line by line.** Plain Python first. A three-axis array is a list of lists of lists. To make every entry show where it lives, the entry at index `(i, j, k)` is set to the number `100·i + 10·j + k`: its three digits are its three indices.

<!-- run:030-01 -->
```python
T = [[[100 * i + 10 * j + k for k in range(4)] for j in range(3)] for i in range(2)]

def shape_of(nested):
    """Shape of a rectangular nested list, found by walking down the first entries."""
    shape = []
    while isinstance(nested, list):
        shape.append(len(nested))
        if len(nested) == 0:          # an empty list has no first entry to step into
            break
        nested = nested[0]
    return tuple(shape)

print("shape:", shape_of(T))
print("number of axes:", len(shape_of(T)))
print("shape_of([]) =", shape_of([]), " shape_of([[]]) =", shape_of([[]]))
count = 0
for i in range(2):
    for j in range(3):
        for k in range(4):
            count = count + 1
print("entries counted by three loops:", count, " product of the lengths:", 2 * 3 * 4)

print("T[1][2][3] =", T[1][2][3])
print("T[0] =", T[0])
print("T[0][1] =", T[0][1])
print("shape of T[0]:", shape_of(T[0]), " shape of T[0][1]:", shape_of(T[0][1]), " shape of T[0][1][2]:", shape_of(T[0][1][2]))
try:
    T[2][0][0]
except IndexError as e:
    print("T[2][0][0] ->", type(e).__name__ + ":", e)
```
<!-- out:030-01 -->
```text
shape: (2, 3, 4)
number of axes: 3
shape_of([]) = (0,)  shape_of([[]]) = (1, 0)
entries counted by three loops: 24  product of the lengths: 24
T[1][2][3] = 123
T[0] = [[0, 1, 2, 3], [10, 11, 12, 13], [20, 21, 22, 23]]
T[0][1] = [10, 11, 12, 13]
shape of T[0]: (3, 4)  shape of T[0][1]: (4,)  shape of T[0][1][2]: ()
T[2][0][0] -> IndexError: list index out of range
```

- The first line builds `T` with three nested list comprehensions. Read it from the right: "for each `i` in 0, 1: build a list; inside it, for each `j` in 0, 1, 2: build a list; inside that, for each `k` in 0..3: the number `100*i + 10*j + k`." The outermost `for` (the one written last) is axis 0.
- `shape_of(nested)` finds the shape of a rectangular nested list. `isinstance(nested, list)` asks "is this still a list?". While it is, the function records its length with `shape.append(len(nested))` and steps down into its first entry with `nested = nested[0]`. For `T` it records 2, then 3, then 4, then reaches the number `0` and stops. It trusts that the list is rectangular: it looks only at first entries. The line `if len(nested) == 0: break` handles an axis of length 0: an empty list has no entry `nested[0]`, and without the check `shape_of([])` would raise `IndexError: list index out of range`. With it, `shape_of([])` is `(0,)` and `shape_of([[]])` is `(1, 0)`, as the third output line shows.
- `len(shape_of(T))` is the number of axes, 3.
- The three nested `for` loops visit every index triple once and add 1 each time: 24. The product `2 * 3 * 4` is 24 too.
- `T[1][2][3]` prints `123`. Say it as "T at one, then at two, then at three". Each pair of brackets removes one axis: `T[1]` is a list of 3 rows, `T[1][2]` is a list of 4 numbers, `T[1][2][3]` is one number.
- `T[0]` is the first grid (3 rows of 4). `T[0][1]` is its row 1: `[10, 11, 12, 13]`.
- The shapes of `T[0]`, `T[0][1]` and `T[0][1][2]` are `(3, 4)`, `(4,)` and `()`. Each index removed the first remaining axis. The shape `(4,)` is written with a comma because in Python `(4)` is the number 4 in parentheses and `(4,)` is a tuple with one entry.
- `T[2][0][0]` raises `IndexError: list index out of range`: axis 0 has length 2, so its only indices are 0 and 1.

Now NumPy. A NumPy array stores its shape, so there is nothing to walk down.

<!-- run:030-02 -->
```python
import numpy as np

T = np.array([[[100 * i + 10 * j + k for k in range(4)] for j in range(3)] for i in range(2)])
print("T.shape =", T.shape, " T.ndim =", T.ndim, " T.size =", T.size, " len(T) =", len(T))
print("T[1, 2, 3] =", T[1, 2, 3])
print(T)

print("T[0].shape       =", T[0].shape)
print("T[:, 1].shape    =", T[:, 1].shape)
print("T[:, :, 2].shape =", T[:, :, 2].shape)
print("T[1, 2].shape    =", T[1, 2].shape)
print("T[:, 1:2].shape  =", T[:, 1:2].shape)
print("T[:, 1] =")
print(T[:, 1])

scalar = np.array(7.0)
print("a scalar array: shape", scalar.shape, " ndim", scalar.ndim, " size", scalar.size)
```
<!-- out:030-02 -->
```text
T.shape = (2, 3, 4)  T.ndim = 3  T.size = 24  len(T) = 2
T[1, 2, 3] = 123
[[[  0   1   2   3]
  [ 10  11  12  13]
  [ 20  21  22  23]]

 [[100 101 102 103]
  [110 111 112 113]
  [120 121 122 123]]]
T[0].shape       = (3, 4)
T[:, 1].shape    = (2, 4)
T[:, :, 2].shape = (2, 3)
T[1, 2].shape    = (4,)
T[:, 1:2].shape  = (2, 1, 4)
T[:, 1] =
[[ 10  11  12  13]
 [110 111 112 113]]
a scalar array: shape ()  ndim 0  size 1
```

- `np.array(...)` converts the nested list into an array. `T.shape` is `(2, 3, 4)`. `T.ndim` is the number of axes, 3. `T.size` is the number of entries, 24. NumPy's guide for beginners defines these three attributes in these words: `ndim` is "the number of axes, or dimensions, of the array", `size` is "the total number of elements" and "the product of the elements of the array's shape" (primary source 1).
- `len(T)` is 2: `len` of an array is the length of axis 0 only. It is not the number of entries.
- `T[1, 2, 3]` puts all three indices in one pair of brackets, separated by commas. Say: "T at one, two, three." It is the same entry as `T[1][2][3]`.
- `print(T)` shows the array as two grids separated by a blank line. The first grid is `i = 0`; the second is `i = 1`. Inside a grid, each line is one `j`, and the numbers along it are `k = 0, 1, 2, 3`. NumPy always prints the last axis across the page.
- The next five lines are the indexing rule. A colon `:` means "keep this whole axis". An integer means "pick one position on this axis, and remove the axis". `T[0]` removes axis 0 and leaves `(3, 4)`. `T[:, 1]` keeps axis 0, removes axis 1 and leaves `(2, 4)`. `T[:, :, 2]` removes axis 2 and leaves `(2, 3)`. `T[1, 2]` removes two axes and leaves `(4,)`. Why two indices are allowed on a three-axis array: NumPy fills in a `:` for every axis at the end that you did not mention. So `T[0]` means `T[0, :, :]`, `T[:, 1]` means `T[:, 1, :]`, and `T[1, 2]` means `T[1, 2, :]` (primary source 11: "If the number of objects in the selection tuple is less than N, then `:` is assumed for any subsequent dimensions", where N is the number of axes).
- `T[:, 1:2]` uses a **slice**, `1:2`, which means "positions from 1 up to but not including 2". A slice keeps the axis, here with length 1. The result has shape `(2, 1, 4)`: three axes still. An integer index and a length-one slice select the same numbers and give different shapes.
- `T[:, 1]` prints the two rows `[ 10  11  12  13]` and `[110 111 112 113]`, one per line: row 1 of each of the two grids. (NumPy prints an array without commas and pads the numbers to equal width.)
- `np.array(7.0)` is a scalar array: shape `()`, zero axes, one entry.

The shape rule for indexing, in words: **start from the shape; delete the length of every axis that received an integer; replace the length of every axis that received a slice by the number of positions the slice selects; keep the rest.**

**Picture.** Look from left to right. The scalar is one cell with shape `()`. The vector is a row of three cells with one arrow, axis 0. The matrix has two arrows: axis 0 runs down the rows and axis 1 runs across the columns. Then look at the three-axis array on the right. It is drawn as two grids, one behind the other: the front grid is `i = 0` and the back grid is `i = 1` (only its top row and its two right-hand columns are visible). Axis 0 is the arrow that points from the front grid to the back grid. Axis 1 runs down the rows of a grid and axis 2 across its columns. Every cell shows the number `100·i + 10·j + k`, so the cell `123` is at index `(1, 2, 3)`: back grid, last row, last column. Conclude that each new axis is "a stack of the previous kind of object", and that the last two axes are always the rows and columns of one grid.

![A scalar, a vector, a matrix and a three-axis array of shape (2, 3, 4) drawn as two stacked grids, with an arrow for each axis and each cell labelled by its index digits](../../figures/030_stacked_grids.png)

**Common mistake.** Three related slips, all with real output below: treating `(3,)`, `(3,1)` and `(1,3)` as the same shape; passing a shape as separate numbers; and using a length as an index.

<!-- run:030-03 -->
```python
import numpy as np

a = np.array([1.0, 2.0, 3.0])
col = a.reshape(3, 1)
row = a.reshape(1, 3)
for name, arr in [("a  ", a), ("col", col), ("row", row)]:
    print(f"{name}: shape {str(arr.shape):<7} ndim {arr.ndim}  size {arr.size}  len {len(arr)}")
print("a + col has shape", (a + col).shape)

try:
    np.zeros(2, 3)
except TypeError as e:
    print("np.zeros(2, 3) ->", type(e).__name__ + ":", e)
print("np.zeros((2, 3)).shape =", np.zeros((2, 3)).shape)

T = np.zeros((2, 3, 4))
try:
    T[0, 3, 0]
except IndexError as e:
    print("T[0, 3, 0] ->", type(e).__name__ + ":", e)
```
<!-- out:030-03 -->
```text
a  : shape (3,)    ndim 1  size 3  len 3
col: shape (3, 1)  ndim 2  size 3  len 3
row: shape (1, 3)  ndim 2  size 3  len 1
a + col has shape (3, 3)
np.zeros(2, 3) -> TypeError: Cannot interpret '3' as a data type
np.zeros((2, 3)).shape = (2, 3)
T[0, 3, 0] -> IndexError: index 3 is out of bounds for axis 1 with size 3
```

- `a` has shape `(3,)`: one axis. `col = a.reshape(3, 1)` has shape `(3, 1)`: two axes, three rows of one. `row = a.reshape(1, 3)` has shape `(1, 3)`: two axes, one row of three. All three hold the same three numbers (`size 3`). Their `len` differs: 3, 3 and 1.
- `a + col` has shape `(3, 3)`: nine numbers. Adding a one-axis array to a column does not add entry to entry. The section on broadcasting explains the rule, and this is its most common trap.
- `np.zeros(2, 3)` raises `TypeError: Cannot interpret '3' as a data type`. The function takes the shape as one argument, a tuple; the second argument is the number type. The repair is the extra pair of parentheses: `np.zeros((2, 3))`.
- `T[0, 3, 0]` raises `IndexError: index 3 is out of bounds for axis 1 with size 3`. Axis 1 has length 3, so its last index is 2. The message names the axis and its length, which is everything needed to find the slip.

How to notice these: print `.shape` after every line while you write new array code. The repair for the first is to decide, and write down, whether a quantity has one axis or two.

#### Idea 2: "rank" means two different things

**Say it aloud.** "This array has two axes" or "its ndim is two". Do not say "rank two" for the number of axes in a text that also talks about matrix rank.

**How to think about it.** Matrix rank (lesson 025) is the dimension of the column space: a property of the numbers inside a two-axis array. The number of axes is a property of the container. The two are unrelated: you can change every number in a matrix, and so its matrix rank, without changing its number of axes.

**In Python, line by line.**

<!-- run:030-04 -->
```python
import numpy as np

Z = np.zeros((100, 100))
print("zero matrix: shape", Z.shape, " number of axes (ndim):", Z.ndim, " matrix rank:", int(np.linalg.matrix_rank(Z)))
I = np.eye(100)
print("identity   : shape", I.shape, " number of axes (ndim):", I.ndim, " matrix rank:", int(np.linalg.matrix_rank(I)))

tokens = np.zeros((2, 3, 4))      # (B, T, D): 2 sentences, 3 positions, 4 features
images = np.zeros((2, 3, 4))      # (channels, height, width): 2 colour channels, 3 rows, 4 columns
print("same shape:", tokens.shape == images.shape, " same meaning: no; the shape cannot tell")
```
<!-- out:030-04 -->
```text
zero matrix: shape (100, 100)  number of axes (ndim): 2  matrix rank: 0
identity   : shape (100, 100)  number of axes (ndim): 2  matrix rank: 100
same shape: True  same meaning: no; the shape cannot tell
```

- `np.zeros((100, 100))` is the 100-by-100 zero matrix. It has 2 axes and matrix rank 0.
- `np.eye(100)` is the 100-by-100 identity matrix. It has 2 axes and matrix rank 100.
- Same number of axes, matrix ranks 0 and 100. When a paper on low-rank adaptation says "rank 8", it means matrix rank. When a deep-learning library's documentation says "a rank-4 tensor", it means four axes.

#### Idea 3: a shape does not carry the meaning of its axes

**Say it aloud.** Read `(B,T,D)` as "batch by position by feature", or "B by T by D". The letters are names for lengths: `B` examples, `T` token positions, `D` features.

**How to think about it.**

1. *What does the shape record?* Three whole numbers.
2. *What does it not record?* Which axis is the batch, which is time, which is the feature. Those names live in comments, in variable names and in your head.
3. *Why does that matter?* Two arrays with equal shapes can be combined by every elementwise operation without an error, whatever their axes mean. The last two lines of snippet 030-04 build a `(2, 3, 4)` array meant as 2 sentences of 3 positions with 4 features, and a `(2, 3, 4)` array meant as 2 colour channels of an image with 3 rows and 4 columns. Their shapes are equal. Adding them would run. It would mean nothing.
4. *What is the habit?* Write the axis names beside the shape, as a comment, at every line that creates or changes an array. The main tutorial's code does this on almost every line.

**Why a researcher cares.** Every tensor in a Transformer has named axes, and the code is unreadable without them. [The Transformer, line by line 3, section 3.1](../../../tutorial/00_transformer_line_by_line_3_multi_head_attention.md) opens with a table of the shape letters (B batch size, T sequence length, D model width, H number of heads, Dk width of one head) before it reads a single line of code. In [code/transformer.py](../../../code/transformer.py), line 52, the docstring of the attention function states its inputs as shapes with axis names: `q: (B, H, Tq, Dk)   k: (B, H, Tk, Dk)   v: (B, H, Tk, Dk)`. Here `q`, `k` and `v` are the queries, keys and values of attention (the section on contractions computes with them), `Tq` is the number of query positions and `Tk` the number of key positions: two sequence lengths, which are equal when a sentence attends to itself and can differ when one sentence attends to another. A researcher who cannot say what each of those four axes is cannot check the next line. The typical failure when this is neglected is a result that is the right shape and the wrong quantity: an average over positions that was meant to be over examples.

## Elementwise operations preserve the chosen pairing

For equally shaped arrays A and B, an **elementwise** sum has entries `C_ij=A_ij+B_ij`. Elementwise product has entries `C_ij=A_ijB_ij`. No index is summed out. For A=[[1,2],[3,4]] and B=[[5,6],[7,8]], the elementwise product is [[5,12],[21,32]]. Matrix product AB is instead [[19,22],[43,50]].

A **reduction** aggregates entries over an axis, such as summing features in each row. For X of shape (B,D), reducing feature axis D yields one number per row, shape (B). Summing all entries yields a scalar. Some libraries offer an option to retain reduced axes at length one; `(B,1)` and `(B)` carry different axis structure even when they hold the same number of scalar values.

The word **batch** refers to a group of examples processed together. A batch axis is not automatically a dimension of each example's feature space. Summing over it changes the dataset aggregation, whereas summing over features changes the representation within each example.

### Step by step: elementwise operations, the matrix product beside them, and reductions

This part slows down three ideas: an elementwise operation and how it differs from the matrix product on the same two arrays, a reduction and which axis it removes, and why "sum over the batch" and "sum over the features" are different statements.

#### Idea 1: elementwise means same index in, same index out

**Say it aloud.** Read `C_ij = A_ij + B_ij` as "C sub i j equals A sub i j plus B sub i j". By meaning: "each entry of C is the sum of the two entries at the same position." Read `C_ij = A_ij B_ij` as "C i j equals A i j times B i j: the product of the entries at the same position". Say "A times B elementwise" or "the elementwise product". Do not say "A times B" alone for two matrices: a listener will assume the matrix product.

**How to think about it.**

1. *What kind of operation is it?* Two arrays of the same shape go in and one array of that shape comes out.
2. *What is the shape rule?* **The shapes must be equal, and the result has that shape.** (Broadcasting, in the next section, relaxes "equal" in one controlled way.)
3. *Which entries meet?* Entry `(i, j)` of `A` meets entry `(i, j)` of `B` and no other. That is "the chosen pairing" in the section's title.
4. *Is any index summed?* No. The indices on the left of the equation, `i` and `j`, are the same as the indices on the right. Compare the matrix product `C_ij = Σ_k A_ik B_kj`: there is an extra index `k` on the right, and it is summed.
5. *What is the test?* Look at the index equation. Every index that appears on both sides is kept. An index that appears only on the right, under a `Σ`, is summed away.

**By hand, every step.** `A = [[1, 2], [3, 4]]` and `B = [[5, 6], [7, 8]]`. Elementwise product first.

1. Position `(0,0)`: `1 × 5 = 5`. (Same position in both.)
2. Position `(0,1)`: `2 × 6 = 12`.
3. Position `(1,0)`: `3 × 7 = 21`.
4. Position `(1,1)`: `4 × 8 = 32`.
5. Result `[[5, 12], [21, 32]]`, shape `(2, 2)`.

Now the matrix product `AB`, with `C_ij = A_i0 B_0j + A_i1 B_1j`: row `i` of `A` with column `j` of `B`.

6. `C_00`: row 0 of `A` is `(1, 2)`; column 0 of `B` is `(5, 7)`. `1 × 5 + 2 × 7 = 5 + 14 = 19`.
7. `C_01`: row 0 of `A` with column 1 of `B`, `(6, 8)`. `1 × 6 + 2 × 8 = 6 + 16 = 22`.
8. `C_10`: row 1 of `A`, `(3, 4)`, with column 0 of `B`. `3 × 5 + 4 × 7 = 15 + 28 = 43`.
9. `C_11`: `3 × 6 + 4 × 8 = 18 + 32 = 50`.
10. Result `[[19, 22], [43, 50]]`, shape `(2, 2)`.

Both results have shape `(2, 2)` and they differ in every entry. Check the matrix product by a different route: the sum of all entries of `AB` equals (column sums of `A`) dotted with (row sums of `B`). Column sums of `A`: `(4, 6)`. Row sums of `B`: `(11, 15)`. `4 × 11 + 6 × 15 = 44 + 90 = 134`, and `19 + 22 + 43 + 50 = 134`.

**In Python, line by line.** Loops, then NumPy's two operators, then the two `einsum` strings. (`np.einsum` is taught in full in the section on contractions; here only notice that the two strings differ in their letters.)

<!-- run:030-05 -->
```python
import numpy as np

A = [[1, 2], [3, 4]]
B = [[5, 6], [7, 8]]

elementwise = [[A[i][j] * B[i][j] for j in range(2)] for i in range(2)]
print("elementwise product, loops:", elementwise)

matrix = [[0, 0], [0, 0]]
for i in range(2):
    for j in range(2):
        terms = [A[i][k] * B[k][j] for k in range(2)]
        matrix[i][j] = sum(terms)
        print(f"  matrix product entry ({i},{j}): {A[i][0]}*{B[0][j]} + {A[i][1]}*{B[1][j]} = {terms[0]} + {terms[1]} = {matrix[i][j]}")
print("matrix product, loops:", matrix)

An, Bn = np.array(A), np.array(B)
print("A * B =", (An * Bn).tolist(), " shape", (An * Bn).shape)
print("A @ B =", (An @ Bn).tolist(), " shape", (An @ Bn).shape)
print("einsum 'ij,ij->ij':", np.einsum("ij,ij->ij", An, Bn).tolist())
print("einsum 'ik,kj->ij':", np.einsum("ik,kj->ij", An, Bn).tolist())
print("A + B =", (An + Bn).tolist())
```
<!-- out:030-05 -->
```text
elementwise product, loops: [[5, 12], [21, 32]]
  matrix product entry (0,0): 1*5 + 2*7 = 5 + 14 = 19
  matrix product entry (0,1): 1*6 + 2*8 = 6 + 16 = 22
  matrix product entry (1,0): 3*5 + 4*7 = 15 + 28 = 43
  matrix product entry (1,1): 3*6 + 4*8 = 18 + 32 = 50
matrix product, loops: [[19, 22], [43, 50]]
A * B = [[5, 12], [21, 32]]  shape (2, 2)
A @ B = [[19, 22], [43, 50]]  shape (2, 2)
einsum 'ij,ij->ij': [[5, 12], [21, 32]]
einsum 'ik,kj->ij': [[19, 22], [43, 50]]
A + B = [[6, 8], [10, 12]]
```

- `elementwise = [[A[i][j] * B[i][j] for j in range(2)] for i in range(2)]`: both arrays are read at the same `[i][j]`. Two loops, no sum.
- The matrix-product loops have a third index: `terms = [A[i][k] * B[k][j] for k in range(2)]` builds the two products for one output position, and `sum(terms)` adds them. The `print` inside shows each sum as it is formed; the four lines match hand steps 6 to 9.
- `An * Bn` is NumPy's elementwise product. Say: "A star B." `An @ Bn` is the matrix product. Say: "A at B" or "A matmul B". The two characters are easy to confuse and give results of the same shape here, so the wrong one raises no error.
- `np.einsum("ij,ij->ij", An, Bn)`: both operands carry the letters `ij` and the result carries `ij`. No letter is missing after the arrow, so nothing is summed: the elementwise product.
- `np.einsum("ik,kj->ij", An, Bn)`: the letter `k` appears in both operands and not after the arrow, so it is summed: the matrix product.
- `An + Bn` is the elementwise sum, `[[6, 8], [10, 12]]`.

#### Idea 2: a reduction removes an axis

**Say it aloud.** "Sum over axis one" or "sum over the feature axis". By meaning: "for each example, add up its features." Read `X.sum(axis=1)` as "X dot sum, axis equals one". The axis you name is the axis that is summed over, and so the axis that disappears. Do not say "sum along the rows" or "sum the columns": half of your listeners will take each of those phrases in the opposite sense. Name the axis by its meaning or its number.

**How to think about it.**

1. *What kind of operation is it?* One array in, one array out, with fewer axes. Sum, mean, maximum and minimum are all reductions.
2. *What is the shape rule?* **Delete the length of the reduced axis from the shape.** For `X` of shape `(B, D)`: reducing axis 1 leaves `(B,)`; reducing axis 0 leaves `(D,)`; reducing both leaves `()`.
3. *How to read the result?* The result is indexed by the axes that remain. After summing over features, the result has one number per example.
4. *What does `keepdims=True` do?* It keeps the reduced axis with length 1: `(B, 1)` in place of `(B,)`. The numbers are the same; the shape differs, and the difference matters as soon as the result is combined with the original array (see the Common mistake below).
5. *What is the index equation?* `r_i = Σ_j X_ij`. The summed index `j` is absent from the left side.

**By hand, every step.** `X = [[1, 2, 3], [4, 5, 6]]`, shape `(B, D) = (2, 3)`.

1. Sum over axis 1 (features), example 0: `1 + 2 + 3 = 6`.
2. Example 1: `4 + 5 + 6 = 15`.
3. Result `(6, 15)`, shape `(2,)`: one number per example. The 3 has gone from the shape.
4. Sum over axis 0 (examples), feature 0: `1 + 4 = 5`.
5. Feature 1: `2 + 5 = 7`. Feature 2: `3 + 6 = 9`.
6. Result `(5, 7, 9)`, shape `(3,)`: one number per feature. The 2 has gone from the shape.
7. Sum over both axes: `1 + 2 + 3 + 4 + 5 + 6 = 21`, shape `()`.

Check by a different route: the total must be the same whichever axis is summed first. `6 + 15 = 21` and `5 + 7 + 9 = 21`.

**In Python, line by line.**

<!-- run:030-06 -->
```python
import numpy as np

X = [[1, 2, 3],
     [4, 5, 6]]          # shape (B, D) = (2, 3)

row_sums = []
for i in range(2):
    total = 0
    for j in range(3):
        total = total + X[i][j]
    row_sums.append(total)
col_sums = [sum(X[i][j] for i in range(2)) for j in range(3)]
everything = sum(X[i][j] for i in range(2) for j in range(3))
print("loops: sum over features j ->", row_sums, "  sum over examples i ->", col_sums, "  sum over both ->", everything)

Xn = np.array(X)
print("X.shape =", Xn.shape)
print("X.sum(axis=1) =", Xn.sum(axis=1), " shape", Xn.sum(axis=1).shape)
print("X.sum(axis=0) =", Xn.sum(axis=0), " shape", Xn.sum(axis=0).shape)
print("X.sum()       =", Xn.sum(), " shape", Xn.sum().shape)
kept = Xn.sum(axis=1, keepdims=True)
print("X.sum(axis=1, keepdims=True) =", kept.tolist(), " shape", kept.shape)
print("X.sum(axis=-1) is the same as axis=1 here:", (Xn.sum(axis=-1) == Xn.sum(axis=1)).all())
print("einsum 'bd->b':", np.einsum("bd->b", Xn), "  'bd->d':", np.einsum("bd->d", Xn), "  'bd->':", np.einsum("bd->", Xn))
print("mean over examples:", Xn.mean(axis=0), "  mean over features:", Xn.mean(axis=1))
```
<!-- out:030-06 -->
```text
loops: sum over features j -> [6, 15]   sum over examples i -> [5, 7, 9]   sum over both -> 21
X.shape = (2, 3)
X.sum(axis=1) = [ 6 15]  shape (2,)
X.sum(axis=0) = [5 7 9]  shape (3,)
X.sum()       = 21  shape ()
X.sum(axis=1, keepdims=True) = [[6], [15]]  shape (2, 1)
X.sum(axis=-1) is the same as axis=1 here: True
einsum 'bd->b': [ 6 15]   'bd->d': [5 7 9]   'bd->': 21
mean over examples: [2.5 3.5 4.5]   mean over features: [2. 5.]
```

- The first block uses loops. For `row_sums`, the outer loop is over examples `i` and the inner loop adds over features `j`: the inner, summed index is the one that disappears. `col_sums` does the same with a comprehension: for each feature `j`, add over examples `i`.
- `Xn.sum(axis=1)` prints `[ 6 15]` with shape `(2,)`. `Xn.sum(axis=0)` prints `[5 7 9]` with shape `(3,)`. `Xn.sum()` with no axis adds everything: `21`, shape `()`. NumPy's documentation states the rule: it returns "An array with the same shape as a, with the specified axis removed" (primary source 2).
- `Xn.sum(axis=1, keepdims=True)` prints `[[6], [15]]` with shape `(2, 1)`: a column. The same documentation: "the axes which are reduced are left in the result as dimensions with size one".
- `axis=-1` means "the last axis". For a two-axis array it is axis 1. Negative axis numbers count from the end: `-1` is the last, `-2` the one before it. Deep-learning code uses `-1` constantly, because the feature axis is last whether or not there are batch and position axes in front.
- The `einsum` strings say the same three things: `'bd->b'` keeps `b` and sums `d`; `'bd->d'` keeps `d` and sums `b`; `'bd->'` keeps nothing and sums both.
- The last line takes means: over examples `[2.5 3.5 4.5]` (one mean per feature) and over features `[2. 5.]` (one mean per example).

**Picture.** Start at the grid in the top left: `X` with its two example rows and three feature columns. Follow the horizontal arrows to the right: each row collapses to one number, 6 and 15. That is the sum over axis 1, and the result has one cell per example. Now follow the vertical arrows down: each column collapses to one number, 5, 7 and 9. That is the sum over axis 0, with one cell per feature. The cell in the corner is the sum of everything, 21. Conclude: the arrows point along the axis that is being summed, and that axis is the one missing from the result's shape.

![A two-by-three grid with horizontal arrows collapsing each row to its sum, vertical arrows collapsing each column to its sum, and one corner cell holding the total](../../figures/030_reduction.png)

**Common mistake.** Dividing each row by its total without `keepdims`. With this square array no error is raised, but four of the nine entries are wrong, and none of the rows sums to 1.

<!-- run:030-07 -->
```python
import numpy as np

X = np.array([[1.0, 1.0, 2.0],
              [2.0, 2.0, 4.0],
              [1.0, 3.0, 4.0]])          # square: B = D = 3
totals = X.sum(axis=1)
print("row totals:", totals, " shape", totals.shape)

wrong = X / totals
print("X / X.sum(axis=1), rows should sum to 1:", wrong.sum(axis=1))

right = X / X.sum(axis=1, keepdims=True)
print("with keepdims=True, rows sum to:", right.sum(axis=1))
print("entries that differ:", int(np.count_nonzero(wrong != right)), "of", X.size)

Y = np.ones((2, 3))
try:
    Y / Y.sum(axis=1)
except ValueError as e:
    print("with B = 2, D = 3 ->", type(e).__name__ + ":", e)
```
<!-- out:030-07 -->
```text
row totals: [4. 8. 8.]  shape (3,)
X / X.sum(axis=1), rows should sum to 1: [0.625 1.25  1.125]
with keepdims=True, rows sum to: [1. 1. 1.]
entries that differ: 4 of 9
with B = 2, D = 3 -> ValueError: operands could not be broadcast together with shapes (2,3) (2,) 
```

- `X` is 3-by-3 and the aim is to divide every row by its own total, so that each row sums to 1 (this is how counts are turned into proportions, and it is the last step of the softmax function used in attention, which first applies `exp` to every entry; see "Why a researcher cares" below).
- `totals = X.sum(axis=1)` is `[4. 8. 8.]` with shape `(3,)`: one total per row.
- `wrong = X / totals` runs. But a one-axis array of length 3 lines up with the **last** axis of `X` (the broadcasting rule of the next section), so column `j` was divided by the total of row `j`. The rows of the result sum to `0.625`, `1.25` and `1.125`, not to 1.
- `X.sum(axis=1, keepdims=True)` has shape `(3, 1)`: a column, which lines up with the rows. The rows now sum to `1. 1. 1.`.
- `np.count_nonzero(wrong != right)` counts the entries where the two results differ: four of nine. The other five agree by coincidence. If all row totals are equal and nonzero, dividing by either shape gives the same result everywhere; that input would hide the mistake.
- With a non-square array, `(2, 3)` divided by `(2,)`, the same line raises `ValueError: operands could not be broadcast together with shapes (2,3) (2,)`. The error is the lucky case.

How to notice: after any normalization, check the property you wanted (here: `rows.sum(axis=1)` is all ones). The repair is `keepdims=True` whenever the result of a reduction is combined with the array it came from.

#### Idea 3: the batch axis and the feature axis mean different things

**Say it aloud.** "Averaging over the batch axis summarizes the dataset. Averaging over the feature axis summarizes each example."

**How to think about it.** In `X` of shape `(B, D)`, row `i` is one example and column `j` is one feature. A mean over axis 0 answers "what is the typical value of feature `j` across the examples?" and gives `D` numbers. A mean over axis 1 answers "what is the average of this example's features?" and gives `B` numbers. Snippet 030-06 printed both: `[2.5 3.5 4.5]` and `[2. 5.]`. They have different shapes here, so they cannot be confused; when `B = D` they have the same shape and only the meaning differs. The first is the feature mean that lesson 029 subtracted before PCA. The second is what a normalization layer inside a Transformer computes: one mean per position, over that position's `D` features.

**Why a researcher cares.** The line that turns attention scores into attention weights ends with a reduction-and-divide over one named axis: in [code/transformer.py](../../../code/transformer.py), line 64, `attn = scores.softmax(dim=-1)`. The **softmax** first replaces every score `s` by `exp(s)`, which is always positive, and only then divides each value by the sum of the values along the named axis (the investigation near the end of this lesson writes it out in full). The `exp` step matters: dividing the raw scores by their sum fails for scores such as `(−1, 1)`, whose sum is 0, while the softmax gives `(e⁻¹, e¹)/(e⁻¹ + e¹) ≈ (0.119, 0.881)`. The scores have shape `(B, H, Tq, Tk)`, and `dim=-1` (PyTorch's word for `axis=-1`) is the key axis `Tk`: for each batch item, head and query position, the weights over the keys sum to 1. With `dim=-2` the code would run, give the same shape, and normalize over queries, which is a different model. The loss in the same file reduces over tokens with a mask (`loss[keep].mean()`, line 349). Reading or writing any of these lines is the skill of this section: say which axis is reduced, and say what the remaining axes index.

## Broadcasting describes repeated use without a mathematical sum

Many numerical libraries apply **broadcasting** by aligning shapes from the right. Aligned lengths are compatible when equal or when one length is one; missing leading axes are treated as length one. The result uses the common length when equal, and otherwise the non-singleton length. This also handles an empty length-zero axis aligned with a singleton: the resulting length is zero. Conceptually repeat entries along axes of length one, although an implementation need not allocate all those copies. These conventions match the [NumPy broadcasting guide](https://numpy.org/doc/stable/user/basics.broadcasting.html); consult the selected library before assuming identical behavior in a different API.

For X of shape `(B,D)` and a feature bias b of shape `(D)`, aligned shapes are `(B,D)` and `(1,D)`. The result is `(B,D)`, with `Y_ij=X_ij+b_j`. A per-example offset should instead have shape `(B,1)`, giving `Y_ij=X_ij+c_i`.

A dangerous case occurs when B=D. A length-B array added directly to a (B,D) matrix is aligned with the last axis and therefore acts as feature offsets, even if its values were intended to label examples. Shapes can accidentally fit while semantics are wrong. Use axis names, explicit singleton axes, and examples whose dimensions differ when testing.

Shapes `(2,3,4)` and `(3,1)` broadcast to `(2,3,4)`. Shapes `(2,3)` and `(2)` are incompatible because the rightmost lengths three and two disagree and neither is one. An explicit `(2,1)` second shape would work for row offsets.

### Step by step: the broadcasting rule, applied by hand before every run

This part slows down four ideas: the rule as a procedure you carry out on paper, what the result's entries are (the "virtual expansion"), how to say "one offset per example" in shapes, and the two silent traps.

#### Idea 1: the rule as a three-step procedure

**Say it aloud.** "Line the two shapes up from the right. Fill the missing places on the left with ones. Then each pair of lengths must be equal, or one of them must be one." Say the result as "the shapes `(2,3,4)` and `(3,1)` broadcast to `(2,3,4)`". Do not say "the smaller array is padded with zeros": nothing is filled with zeros; values are reused.

**How to think about it.**

1. *What kind of rule is it?* A rule about shapes only. It takes two shapes and gives either a result shape or "incompatible". It never looks at the numbers.
2. *When is it applied?* Whenever an elementwise operation (`+`, `−`, `*`, `/`, comparisons) meets two arrays whose shapes are not equal.
3. *Why from the right?* By convention the last axes are the "inner" ones (the features of one example). An array with fewer axes is assumed to describe those inner axes, and to be the same for every value of the outer ones.
4. *What does a length of 1 mean?* "I have only one value along this axis; use it for every position." That is the only kind of reuse allowed. A length of 2 is never stretched to 4.
5. *What is fixed and what varies?* The rule is fixed. NumPy's guide states it in two sentences: it "compares their shapes element-wise. It starts with the trailing (i.e. rightmost) dimension and works its way left", and two dimensions are compatible when "they are equal, or one of them is 1" (primary source 3).
6. *What is it not?* It is not a mathematical sum, and it is not the matrix product. The title of the section says so: "repeated use without a mathematical sum".

**By hand, every step.** The procedure, on the section's example `(2,3,4)` with `(3,1)`.

1. Write the shapes right-aligned, one under the other:

```text
(2, 3, 4)
(   3, 1)
```

2. Fill the empty place on the left with a 1: the second shape becomes `(1, 3, 1)`. (Missing leading axes are treated as length one.)
3. Compare the last pair: 4 with 1. One of them is 1, so they are compatible, and the result length is the other one: 4.
4. Compare the middle pair: 3 with 3. Equal. Result length 3.
5. Compare the first pair: 2 with 1. One of them is 1. Result length 2.
6. Result shape: `(2, 3, 4)`.

The section's failing example, `(2,3)` with `(2)`:

1. Right-align: `(2, 3)` over `(   2)`. Fill: `(1, 2)`.
2. Last pair: 3 with 2. Not equal, and neither is 1. Incompatible. Stop.

The repair the section gives, `(2,3)` with `(2,1)`: last pair 3 with 1, result 3; first pair 2 with 2, result 2. Result `(2, 3)`.

The section's empty case, a length-zero axis against a length-one axis: `(0, 3)` with `(1, 3)`. Last pair 3 with 3, result 3. First pair 0 with 1: one of them is 1, so the result is the other one, 0. Result `(0, 3)`: an array with no entries. The rule needs no special case for it.

**In Python, line by line.** The procedure written as a plain Python function that uses no NumPy, then checked against NumPy's own `np.broadcast_shapes`.

<!-- run:030-08 -->
```python
import numpy as np

def broadcast_shape(shape_a, shape_b, verbose=False):
    """The broadcast result shape of two shapes, or ValueError. Plain Python, no NumPy."""
    a, b = list(shape_a), list(shape_b)
    while len(a) < len(b):              # step 1: pad the shorter shape with ones on the left
        a.insert(0, 1)
    while len(b) < len(a):
        b.insert(0, 1)
    result = []
    for axis, (p, q) in enumerate(zip(a, b)):   # step 2: compare the aligned lengths
        if p == q:
            length, why = p, "equal"
        elif p == 1:
            length, why = q, "first is 1, reuse it"
        elif q == 1:
            length, why = p, "second is 1, reuse it"
        else:
            raise ValueError(f"axis {axis}: lengths {p} and {q} differ and neither is 1")
        if verbose:
            print(f"    axis {axis}: {p} with {q} -> {length}  ({why})")
        result.append(length)
    return tuple(result)

print("(2, 3, 4) with (3, 1):")
print("  result", broadcast_shape((2, 3, 4), (3, 1), verbose=True))

cases = [((5, 7), (7,)), ((5, 7), (5, 1)), ((2, 1, 4), (3, 4)), ((2, 3), (2,)),
         ((3,), (3, 1)), ((4, 1), (1, 6)), ((0, 3), (1, 3)), ((2, 3), ())]
for a, b in cases:
    try:
        mine = broadcast_shape(a, b)
    except ValueError as e:
        mine = "ValueError: " + str(e)
    try:
        numpy_says = np.broadcast_shapes(a, b)
    except ValueError:
        numpy_says = "ValueError"
    print(f"{str(a):<10} with {str(b):<7} -> {mine}   NumPy: {numpy_says}")
```
<!-- out:030-08 -->
```text
(2, 3, 4) with (3, 1):
    axis 0: 2 with 1 -> 2  (second is 1, reuse it)
    axis 1: 3 with 3 -> 3  (equal)
    axis 2: 4 with 1 -> 4  (second is 1, reuse it)
  result (2, 3, 4)
(5, 7)     with (7,)    -> (5, 7)   NumPy: (5, 7)
(5, 7)     with (5, 1)  -> (5, 7)   NumPy: (5, 7)
(2, 1, 4)  with (3, 4)  -> (2, 3, 4)   NumPy: (2, 3, 4)
(2, 3)     with (2,)    -> ValueError: axis 1: lengths 3 and 2 differ and neither is 1   NumPy: ValueError
(3,)       with (3, 1)  -> (3, 3)   NumPy: (3, 3)
(4, 1)     with (1, 6)  -> (4, 6)   NumPy: (4, 6)
(0, 3)     with (1, 3)  -> (0, 3)   NumPy: (0, 3)
(2, 3)     with ()      -> (2, 3)   NumPy: (2, 3)
```

- `def broadcast_shape(shape_a, shape_b, verbose=False):` takes two shapes as tuples. `verbose=False` is an optional argument: when it is `True` the function prints each comparison.
- `a, b = list(shape_a), list(shape_b)` copies the shapes into lists, because lists can be changed and tuples cannot.
- The two `while` loops are step 2 of the hand procedure: `a.insert(0, 1)` puts a 1 at the front of the shorter list until both have the same number of entries.
- `for axis, (p, q) in enumerate(zip(a, b)):` walks through the aligned pairs. `zip` pairs the entries; `enumerate` supplies the axis number. (The hand procedure goes right to left and this loop goes left to right; each pair is judged independently, so the order does not matter.)
- The `if` chain is the compatibility test: equal; or the first is 1; or the second is 1; otherwise `raise ValueError(...)` stops with a message that names the axis and the two lengths.
- The first printed block is the hand example, comparison by comparison, with the reason for each.
- The table then tries eight pairs and prints NumPy's answer beside the function's. They agree on every row. Row 4 is the incompatible pair; NumPy raises `ValueError` too. Row 5, `(3,)` with `(3, 1)`, gives `(3, 3)`: both shapes are stretched. Row 7 is the empty case. Row 8 pairs a shape with `()`, a scalar: the scalar is padded to `(1, 1)` and reused everywhere.

Predict each row of that table yourself before reading it. This is the exercise that builds the skill.

#### Idea 2: what the entries of the result are

**Say it aloud.** Read `Y_ij = X_ij + b_j` as "Y i j equals X i j plus b j". By meaning: "every row of X gets the same row b added to it." The index `i` is missing from `b_j`: that missing index is the reuse.

**How to think about it.** Broadcasting is defined by an index rule: **to read a stretched array at some index, use index 0 on every axis where its length is 1, and ignore the axes it does not have.** Nothing is summed. The number of entries of the result is the product of the result shape, which can be far larger than either input (row 5 of the table above: 3 and 3 entries in, 9 out). NumPy does not build the repeated copies in memory; its guide says so: "the stretching analogy is only conceptual" (primary source 3).

**By hand, every step.** `X = [[1, 2, 3], [4, 5, 6]]` of shape `(2, 3)` and `b = (10, 20, 30)` of shape `(3,)`.

1. Shapes: `(2, 3)` with `(3,)` → pad to `(1, 3)` → result `(2, 3)`. (Idea 1.)
2. `Y_00 = X_00 + b_0 = 1 + 10 = 11`.
3. `Y_01 = X_01 + b_1 = 2 + 20 = 22`.
4. `Y_02 = X_02 + b_2 = 3 + 30 = 33`.
5. `Y_10 = X_10 + b_0 = 4 + 10 = 14`. (The same `b_0` as in step 2: `b` has no row index.)
6. `Y_11 = 5 + 20 = 25`. `Y_12 = 6 + 30 = 36`.
7. Result `[[11, 22, 33], [14, 25, 36]]`.

Check by a different route: subtract the two rows of the result. `(14 − 11, 25 − 22, 36 − 33) = (3, 3, 3)`, the same as the difference of the rows of `X`, `(4 − 1, 5 − 2, 6 − 3)`. Adding the same `b` to both rows cannot change their difference.

**In Python, line by line.**

<!-- run:030-09 -->
```python
import numpy as np

X = [[1, 2, 3],
     [4, 5, 6]]          # shape (B, D) = (2, 3)
b = [10, 20, 30]         # shape (D,) = (3,): one offset per feature

Y = [[0, 0, 0], [0, 0, 0]]
for i in range(2):
    for j in range(3):
        Y[i][j] = X[i][j] + b[j]          # b has no i index: the same b[j] is used for every row i
print("loops:", Y)

Xn, bn = np.array(X), np.array(b)
print("shapes:", Xn.shape, "+", bn.shape, "->", (Xn + bn).shape)
print("NumPy :", (Xn + bn).tolist())

expanded = np.broadcast_to(bn, (2, 3))
print("b as NumPy treats it, virtually repeated:", expanded.tolist())
print("X + expanded gives the same array:", np.array_equal(Xn + expanded, Xn + bn))

b_row = bn.reshape(1, 3)
print("explicit (1, 3) version:", (Xn + b_row).tolist())
print("a plain number broadcasts to every entry:", (Xn + 100).tolist())
```
<!-- out:030-09 -->
```text
loops: [[11, 22, 33], [14, 25, 36]]
shapes: (2, 3) + (3,) -> (2, 3)
NumPy : [[11, 22, 33], [14, 25, 36]]
b as NumPy treats it, virtually repeated: [[10, 20, 30], [10, 20, 30]]
X + expanded gives the same array: True
explicit (1, 3) version: [[11, 22, 33], [14, 25, 36]]
a plain number broadcasts to every entry: [[101, 102, 103], [104, 105, 106]]
```

- The double loop writes the index equation directly: `Y[i][j] = X[i][j] + b[j]`. The index on `b` is `j` only.
- `Xn + bn` gives the same numbers, and the printed shapes are the rule applied: `(2, 3) + (3,) -> (2, 3)`.
- `np.broadcast_to(bn, (2, 3))` shows `b` as NumPy treats it: `[[10, 20, 30], [10, 20, 30]]`, the row repeated for both examples. Adding that explicit array gives the same result.
- `bn.reshape(1, 3)` makes the padding explicit: a `(1, 3)` array. Same result again.
- `Xn + 100`: a plain number has shape `()` and is reused for every entry.

**Picture.** Look at the left panel first. `X` is the 2-by-3 grid. `b` is the hatched row; the dashed row under it is the virtual copy that broadcasting supplies for the second example. Adding cell to cell gives the grid on the right of the equals sign. The text under the panel shows the alignment: `(2, 3)` over `(1, 3)`, and the 1 becoming a 2. The middle panel does the same for a column `c` of shape `(2, 1)`: the dashed columns are the virtual copies, one per feature. The right panel is the trap of Idea 4: a `(3, 1)` column minus a `(3,)` row. Both are stretched, and the result is a 3-by-3 table of every entry minus every entry. Conclude: a length of 1 is stretched along its own axis, and when each operand is short on a different axis, both stretch.

![Three panels of grids: a row added to every row of a table, a column added to every column, and a column minus a row giving a full three-by-three table](../../figures/030_broadcasting.png)

#### Idea 3: one offset per example needs shape (B, 1)

**Say it aloud.** "A per-feature offset has shape D. A per-example offset has shape B by one." Read `Y_ij = X_ij + c_i` as "Y i j equals X i j plus c i: the same c i across the whole of row i".

**How to think about it.** Right alignment pairs a one-axis array with the **last** axis. If the values are meant to go with the **first** axis, give the array a second axis of length 1 at the end, so that its shape is `(B, 1)`. Three spellings do it: `c[:, None]`, `c[:, np.newaxis]` (the same thing: `np.newaxis` is another name for `None`) and `c.reshape(B, 1)`. Read `c[:, None]` as "c, all of its axis, then a new axis of length one".

**By hand, every step.** `X = [[1, 2, 3], [4, 5, 6]]` and `c = (100, 200)`, one offset per example.

1. `(2, 3)` with `(2,)`: pad to `(1, 2)`; last pair 3 with 2: incompatible. An error.
2. Reshape `c` to `(2, 1)`: `[[100], [200]]`.
3. `(2, 3)` with `(2, 1)`: last pair 3 with 1 → 3; first pair 2 with 2 → 2. Result `(2, 3)`.
4. Row 0: `1 + 100, 2 + 100, 3 + 100 = 101, 102, 103`.
5. Row 1: `4 + 200, 5 + 200, 6 + 200 = 204, 205, 206`.

**In Python, line by line.**

<!-- run:030-10 -->
```python
import numpy as np

X = np.array([[1, 2, 3],
              [4, 5, 6]])            # (B, D) = (2, 3)
c = np.array([100, 200])             # one offset per example, shape (B,) = (2,)

try:
    X + c
except ValueError as e:
    print("X + c ->", type(e).__name__ + ":", e)

c_col = c[:, None]
print("c[:, None] has shape", c_col.shape, "and is", c_col.tolist())
print("X + c[:, None] =", (X + c_col).tolist())
print("same as reshape:", np.array_equal(c_col, c.reshape(2, 1)), " same as np.newaxis:", np.array_equal(c_col, c[:, np.newaxis]))

S = np.array([[1, 2],
              [3, 4]])               # square: B = D = 2
print("square case, S + c          =", (S + c).tolist(), " <- c used as FEATURE offsets")
print("square case, S + c[:, None] =", (S + c[:, None]).tolist(), " <- c used as EXAMPLE offsets")
```
<!-- out:030-10 -->
```text
X + c -> ValueError: operands could not be broadcast together with shapes (2,3) (2,) 
c[:, None] has shape (2, 1) and is [[100], [200]]
X + c[:, None] = [[101, 102, 103], [204, 205, 206]]
same as reshape: True  same as np.newaxis: True
square case, S + c          = [[101, 202], [103, 204]]  <- c used as FEATURE offsets
square case, S + c[:, None] = [[101, 102], [203, 204]]  <- c used as EXAMPLE offsets
```

- `X + c` raises `ValueError: operands could not be broadcast together with shapes (2,3) (2,)`. The message prints both shapes; apply the rule to them by hand and you find the failing pair, 3 with 2.
- `c[:, None]` has shape `(2, 1)` and prints as `[[100], [200]]`. The two comparisons confirm that `reshape(2, 1)` and `np.newaxis` give the same array.
- `X + c[:, None]` is the table from the hand calculation.
- The last two lines are the dangerous case of the section. `S` is 2-by-2, so `B = D = 2`. `S + c` runs: it gives `[[101, 202], [103, 204]]`, where 100 went to column 0 and 200 to column 1. The intended result, with 100 on row 0 and 200 on row 1, is `[[101, 102], [203, 204]]`. Two different tables, the same shape, no error.

#### Idea 4: the two silent traps

**How to think about it.** Broadcasting replaces a class of errors by a class of silent wrong answers. There are two patterns to know by sight.

- *Trap A: equal lengths, wrong axis.* When `B = D`, a length-`B` array meant as per-example values is used as per-feature values (the last two lines above).
- *Trap B: `(N, 1)` against `(N,)`.* Both stretch, and the result is `(N, N)`.

**Common mistake.** Trap B in a loss calculation. A model returns predictions with shape `(N, 1)`, a column; the targets were loaded with shape `(N,)`. The subtraction looks right.

<!-- run:030-11 -->
```python
import numpy as np

y_true = np.array([1.0, 2.0, 3.0])               # shape (3,): one target per example
y_pred = np.array([[1.0], [2.0], [3.0]])         # shape (3, 1): a model's output, one column

difference = y_pred - y_true
print("shape of y_pred - y_true:", difference.shape)
print(difference)
print("mean squared error, wrong:", round(float((difference**2).mean()), 6))

fixed = y_pred[:, 0] - y_true
print("shape after selecting the column:", fixed.shape)
print("mean squared error, right:", float((fixed**2).mean()))

assert y_pred[:, 0].shape == y_true.shape, "shapes must match exactly before subtracting"
print("the assert passed for the repaired version")
```
<!-- out:030-11 -->
```text
shape of y_pred - y_true: (3, 3)
[[ 0. -1. -2.]
 [ 1.  0. -1.]
 [ 2.  1.  0.]]
mean squared error, wrong: 1.333333
shape after selecting the column: (3,)
mean squared error, right: 0.0
the assert passed for the repaired version
```

- `y_pred - y_true` has shape `(3, 3)`. The printed table is every prediction minus every target. Its diagonal is zero (prediction `i` minus target `i`), and the six off-diagonal entries are differences between unrelated examples.
- The predictions here equal the targets exactly, so the true mean squared error is 0. The computed value is `1.333333`: the mean of the nine squared entries, `(0 + 1 + 4 + 1 + 0 + 1 + 4 + 1 + 0)/9 = 12/9`.
- `y_pred[:, 0]` selects the single column and has shape `(3,)`. The error is then `0.0`.
- The `assert` line is the guard: it stops the program with a message if the two shapes are not exactly equal. `assert condition, message` does nothing when the condition is true.

How to notice: the loss is a single number in both versions, so the shape of the loss does not reveal the error. The shape of the difference does: print it once. The repair is an explicit shape check before any subtraction of predictions and targets.

**Why a researcher cares.** Broadcasting is how one mask serves every head and every query. In [code/transformer.py](../../../code/transformer.py), lines 249 to 251, `make_pad_mask` turns a `(B, S)` table of token ids into a mask of shape `(B, 1, 1, S)` with two `unsqueeze` calls (PyTorch's way of inserting an axis of length 1), and line 53 documents that the mask is "broadcastable to (B, H, Tq, Tk)". Apply the rule: `(B, 1, 1, S)` against `(B, H, Tq, Tk)` with `S = Tk` gives `B` with `B`, 1 with `H`, 1 with `Tq`, `S` with `Tk`: the same row of key positions is reused for every head and every query position. Line 240 of the same file stores the positional encodings with shape `(1, L, D)`, so that one table is added to every sentence in a batch. [The Transformer, line by line 3, section 3.1](../../../tutorial/00_transformer_line_by_line_3_multi_head_attention.md) prints the mask of the tiny model: shape `(1, 1, 1, 4)`. A mask built with the 1s in the wrong places still broadcasts when lengths happen to agree, and the model then hides the wrong positions without any error.

## A contraction pairs and sums an index

A **contraction** multiplies entries with a shared index and sums over that index. Ordinary matrix multiplication is `C_ij=Σ_k A_ik B_kj`: if A is m-by-d and B is d-by-n, then C is m-by-n. The contracted index k disappears from the result; free indices i,j remain.

For batched matrices A of shape `(B,M,K)` and W of shape `(B,K,N)`, the intended batched product can be written `C_bij=Σ_k A_bik W_bkj`, shape `(B,M,N)`. The batch index b remains free; it is not summed. If W instead has shape `(K,N)` shared across examples, the equation is `C_bij=Σ_k A_bik W_kj`. Writing the indexed equation removes ambiguity about sharing.

Some array interfaces encode contractions with Einstein-style strings, for example `'bik,kj->bij'`. The left labels identify operand axes; repeated k is summed because it does not appear in the output; the right labels specify output order. The notation expresses the same indexed equation. A future library lesson will demonstrate the actual call, including validation of unsupported or mistaken labels.

The outer product of vectors u∈ℝᵐ and v∈ℝⁿ is `C_ij=u_i v_j`, shape (m,n), with no contracted index. Their dot product `Σ_i u_i v_i` is a scalar and requires equal lengths. “Multiply the vectors” is incomplete without saying which operation is intended.

### Step by step: contractions and `np.einsum`, one index at a time

This part slows down five ideas: free and contracted indices in the matrix product, a batch index that stays free, how to read and write an `einsum` string, the outer product and the dot product as the two extremes, and the attention score as a contraction over four-axis arrays.

#### Idea 1: free indices stay, the contracted index is summed

**Say it aloud.** Read `C_ij = Σ_k A_ik B_kj` as "C i j equals the sum over k of A i k times B k j". By meaning: "entry i j of the product is row i of A dotted with column j of B." Say "k is contracted" or "k is summed out"; say "i and j are free". Read "m-by-d times d-by-n gives m-by-n" and stress the two d's: "the inner lengths must match, and they disappear".

**How to think about it.**

1. *What kind of operation is it?* Two arrays in, one array out. Unlike an elementwise operation, one axis of each input is used up.
2. *What is the shape rule?* **Write the two shapes side by side. The two inner lengths (the last of the first, the first of the second) must be equal. Delete them. What remains is the shape of the result.** `(m, d)` and `(d, n)` give `(m, n)`.
3. *Which index is which?* An index that appears on the left of the equation is **free**: it survives and indexes the result. An index that appears only on the right, under the `Σ`, is **contracted**: it is summed over all of its values and the result has no such axis.
4. *How much work is it?* One multiplication for every combination of all the indices, free and contracted: `m · n · d` multiplications here.
5. *What must be true first?* The contracted index must have the same length in both arrays, because one `k` is used to read both.
6. *What is the smallest example?* The dot product of two vectors: no free index, one contracted index (Idea 4).

**By hand, every step.** `A = [[1, 2, 3], [4, 5, 6]]` has shape `(m, d) = (2, 3)`. `B = [[1, 0], [0, 1], [2, −1]]` has shape `(d, n) = (3, 2)`.

1. Shape first: `(2, 3)` and `(3, 2)`. Inner lengths 3 and 3 are equal. Delete them: the result has shape `(2, 2)`. Four entries, each a sum of three products.
2. `C_00`: `i = 0`, `j = 0`. Row 0 of `A` is `(1, 2, 3)`. Column 0 of `B` is `(1, 0, 2)`. `1·1 + 2·0 + 3·2 = 1 + 0 + 6 = 7`.
3. `C_01`: row 0 of `A` with column 1 of `B`, `(0, 1, −1)`. `1·0 + 2·1 + 3·(−1) = 0 + 2 − 3 = −1`.
4. `C_10`: row 1 of `A`, `(4, 5, 6)`, with column 0 of `B`. `4·1 + 5·0 + 6·2 = 4 + 0 + 12 = 16`.
5. `C_11`: `4·0 + 5·1 + 6·(−1) = 0 + 5 − 6 = −1`.
6. Result `C = [[7, −1], [16, −1]]`.

Check by a different route, the all-ones test: `C` times `(1, 1)` must equal `A` times (`B` times `(1, 1)`). `B(1, 1) = (1 + 0, 0 + 1, 2 − 1) = (1, 1, 1)`. `A(1, 1, 1) = (6, 15)`. And `C(1, 1) = (7 − 1, 16 − 1) = (6, 15)`. They agree.

**In Python, line by line.**

<!-- run:030-12 -->
```python
import numpy as np

A = [[1, 2, 3],
     [4, 5, 6]]          # shape (m, d) = (2, 3)
B = [[1, 0],
     [0, 1],
     [2, -1]]            # shape (d, n) = (3, 2)
m, d, n = 2, 3, 2

C = [[0] * n for _ in range(m)]
for i in range(m):                  # free index i: appears in the output
    for j in range(n):              # free index j: appears in the output
        total = 0
        parts = []
        for k in range(d):          # contracted index k: summed, absent from the output
            total = total + A[i][k] * B[k][j]
            parts.append(f"{A[i][k]}*{B[k][j]}")
        C[i][j] = total
        print(f"C[{i}][{j}] = " + " + ".join(parts) + f" = {total}")
print("loops :", C)

An, Bn = np.array(A), np.array(B)
print("shapes:", An.shape, "@", Bn.shape, "->", (An @ Bn).shape)
print("A @ B :", (An @ Bn).tolist())
print("einsum:", np.einsum("ik,kj->ij", An, Bn).tolist())
try:
    An @ An
except ValueError as e:
    print("A @ A ->", type(e).__name__ + ":", e)
```
<!-- out:030-12 -->
```text
C[0][0] = 1*1 + 2*0 + 3*2 = 7
C[0][1] = 1*0 + 2*1 + 3*-1 = -1
C[1][0] = 4*1 + 5*0 + 6*2 = 16
C[1][1] = 4*0 + 5*1 + 6*-1 = -1
loops : [[7, -1], [16, -1]]
shapes: (2, 3) @ (3, 2) -> (2, 2)
A @ B : [[7, -1], [16, -1]]
einsum: [[7, -1], [16, -1]]
A @ A -> ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 2 is different from 3)
```

- The three nested `for` loops are the index equation. The two outer loops run over the free indices `i` and `j`; each of their combinations produces one output entry. The inner loop runs over the contracted index `k` and accumulates `total`.
- `parts` collects the text of each product so that the `print` can show the sum; the four printed lines are hand steps 2 to 5.
- `An @ Bn` is the same contraction in NumPy. The line above it prints the shape rule: `(2, 3) @ (3, 2) -> (2, 2)`.
- `np.einsum("ik,kj->ij", An, Bn)` is the same contraction written with index letters (Idea 3).
- `An @ An` asks for `(2, 3)` times `(2, 3)`. The inner lengths are 3 and 2. NumPy raises `ValueError` and the end of its message is the useful part: `size 2 is different from 3`. The original lesson's translation practice makes this point in words: equal shapes do not make two non-square matrices multipliable.

**Picture.** Find the hatched row in `A` (row `i = 1`) and the dotted column in `B` (column `j = 0`). The small grey labels `k = 0, 1, 2` run along the row and down the column: they are the same `k`, and that is the pairing. Multiply the entries with the same `k` and add: the line under the grids writes it out, `4·1 + 5·0 + 6·2 = 16`. The cross-hatched cell of `C` is where that number goes: position `(1, 0)`, row index from `A`, column index from `B`. Conclude that the result has one cell for each (row of `A`, column of `B`) pair, and no trace of `k`.

![Matrix A with one row hatched, matrix B with one column dotted, and the product C with the matching cell cross-hatched, with the sum of three products written underneath](../../figures/030_contraction.png)

**Moving picture.** [Einsum: keep an index or sum it](../../viz/pages/030_einsum_index_picture.html) Watch the lesson’s A and B produce [[7, −1], [16, −1]], one output entry at a time. Compare this with an outer product, a column sum, a dot product and a transposed pairing. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, an einsum choice and sliders for the output entry and terms added, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute C[1, 0] by hand and name the free and summed indices.

#### Idea 2: a batch index stays free

**Say it aloud.** Read `C_bij = Σ_k A_bik W_bkj` as "C b i j equals the sum over k of A b i k times W b k j". By meaning: "for each example b separately, an ordinary matrix product." Read `C_bij = Σ_k A_bik W_kj` as "the same, with one W shared by every example": `W` has no `b`.

**How to think about it.**

1. *What changed from Idea 1?* Every array gained a leading index `b`. It appears on the left side, so it is free: nothing is summed over examples.
2. *What is the shape rule?* **The last two axes follow the matrix-product rule; the axes in front of them are carried through** (and broadcast against each other if they differ). `(B, M, K)` with `(B, K, N)` gives `(B, M, N)`. NumPy's documentation of `matmul` says an array with more than two axes "is treated as a stack of matrices residing in the last two indexes and broadcast accordingly" (primary source 4).
3. *What does "shared" look like in the indices?* `W_kj` has no `b`: the same numbers are used for every `b`. In shapes: `(B, M, K)` with `(K, N)` gives `(B, M, N)`. The batch axis of `W` is absent, and broadcasting supplies it.
4. *What is the mistake to fear?* Summing over `b` by accident, which mixes the examples of a batch together (Common mistake below).

**By hand, every step.** One entry of the batched product, to see that only one example is involved. `A` holds the numbers 0 to 11 in shape `(2, 2, 3)`, so `A[0] = [[0, 1, 2], [3, 4, 5]]`. `W` holds 0 to 11 minus 5 in shape `(2, 3, 2)`, so `W[0] = [[−5, −4], [−3, −2], [−1, 0]]`.

1. Shape: `(2, 2, 3)` with `(2, 3, 2)`. Leading axes 2 and 2 are carried. Last two: `(2, 3)` with `(3, 2)` → `(2, 2)`. Result `(2, 2, 2)`.
2. `C[0, 0, 0]`: `b = 0`, `i = 0`, `j = 0`. Row 0 of `A[0]` is `(0, 1, 2)`. Column 0 of `W[0]` is `(−5, −3, −1)`.
3. `0·(−5) + 1·(−3) + 2·(−1) = 0 − 3 − 2 = −5`.
4. `C[0, 1, 1]`: row 1 of `A[0]`, `(3, 4, 5)`, with column 1 of `W[0]`, `(−4, −2, 0)`. `3·(−4) + 4·(−2) + 5·0 = −12 − 8 + 0 = −20`.

No number from `A[1]` or `W[1]` was used. Each example is computed on its own.

**In Python, line by line.**

<!-- run:030-13 -->
```python
import numpy as np

A = np.arange(12).reshape(2, 2, 3)          # (B, M, K) = (2, 2, 3)
W = np.arange(12).reshape(2, 3, 2) - 5      # (B, K, N) = (2, 3, 2): one matrix per example
B_, M, K, N = 2, 2, 3, 2

C = np.zeros((B_, M, N), dtype=int)
for b in range(B_):                # free: kept
    for i in range(M):             # free: kept
        for j in range(N):         # free: kept
            for k in range(K):     # contracted: summed
                C[b, i, j] += A[b, i, k] * W[b, k, j]
print("loops, C.shape =", C.shape)
print(C.tolist())
print("A @ W                  :", (A @ W).tolist(), " shape", (A @ W).shape)
print("einsum 'bik,bkj->bij'  :", np.einsum("bik,bkj->bij", A, W).tolist())
print("example 0 alone, A[0] @ W[0]:", (A[0] @ W[0]).tolist())

shared = W[0]                               # (K, N) = (3, 2): one matrix shared by all examples
print("shared W: shapes", A.shape, "@", shared.shape, "->", (A @ shared).shape)
print("einsum 'bik,kj->bij' equals A @ shared:", np.array_equal(np.einsum("bik,kj->bij", A, shared), A @ shared))
```
<!-- out:030-13 -->
```text
loops, C.shape = (2, 2, 2)
[[[-5, -2], [-32, -20]], [[67, 88], [94, 124]]]
A @ W                  : [[[-5, -2], [-32, -20]], [[67, 88], [94, 124]]]  shape (2, 2, 2)
einsum 'bik,bkj->bij'  : [[[-5, -2], [-32, -20]], [[67, 88], [94, 124]]]
example 0 alone, A[0] @ W[0]: [[-5, -2], [-32, -20]]
shared W: shapes (2, 2, 3) @ (3, 2) -> (2, 2, 2)
einsum 'bik,kj->bij' equals A @ shared: True
```

- `np.arange(12).reshape(2, 2, 3)` makes the numbers 0 to 11 and arranges them in shape `(2, 2, 3)`. The variable is called `B_` with an underscore because `B` is already a common name for a matrix in this lesson.
- Four nested loops: three free indices `b`, `i`, `j` and the contracted `k`. `C[b, i, j] += ...` adds each product into its output entry.
- The result has shape `(2, 2, 2)`. Its entries `C[0][0][0] = −5` and `C[0][1][1] = −20` match the hand calculation.
- `A @ W` and `np.einsum("bik,bkj->bij", A, W)` give the same array. In the string, `b` appears in both operands **and** after the arrow: kept, not summed.
- `A[0] @ W[0]` is example 0 computed alone. It equals the first block of the batched result. This is the test that a batched operation is correct: it must agree with the unbatched one, example by example.
- `shared = W[0]` has shape `(3, 2)`. `A @ shared` has shape `(2, 2, 2)`: the one matrix was used for both examples. The string `'bik,kj->bij'` says so: the second operand has no `b`.

**Common mistake.** Dropping a letter from the output of an `einsum` string, and transposing by accident.

<!-- run:030-14 -->
```python
import numpy as np

A = np.arange(12).reshape(2, 2, 3)          # (B, M, K)
W = np.arange(12).reshape(2, 3, 2) - 5      # (B, K, N)

right = np.einsum("bik,bkj->bij", A, W)
wrong = np.einsum("bik,bkj->ij", A, W)
print("'bik,bkj->bij' shape:", right.shape)
print("'bik,bkj->ij'  shape:", wrong.shape, " <- the batch axis is gone")
print("the wrong result equals the sum of the right result over examples:", np.array_equal(wrong, right.sum(axis=0)))

P = np.array([[1, 2], [3, 4]])
Q = np.array([[0, 1], [2, 1]])
print("'ij,jk->ik' (P times Q)          :", np.einsum("ij,jk->ik", P, Q).tolist())
print("'ij,kj->ik' (P times Q transpose):", np.einsum("ij,kj->ik", P, Q).tolist())
print("P @ Q.T                          :", (P @ Q.T).tolist())
```
<!-- out:030-14 -->
```text
'bik,bkj->bij' shape: (2, 2, 2)
'bik,bkj->ij'  shape: (2, 2)  <- the batch axis is gone
the wrong result equals the sum of the right result over examples: True
'ij,jk->ik' (P times Q)          : [[4, 3], [8, 7]]
'ij,kj->ik' (P times Q transpose): [[2, 4], [4, 10]]
P @ Q.T                          : [[2, 4], [4, 10]]
```

- `'bik,bkj->ij'` has no `b` after the arrow. A letter absent from the output is summed, so this adds the per-example results together. The shape `(2, 2)` has lost its batch axis, and the next line confirms that the result equals the correct result summed over examples. In a training step this would feed every example the sum of all examples' activations. When later code expects `(B, M, N)` the error surfaces as a shape mismatch; when it broadcasts, it does not surface.
- `'ij,jk->ik'` and `'ij,kj->ik'` differ by the order of two letters in the second operand. The first is `P` times `Q`. The second reads `Q` with its indices swapped, so it is `P` times the transpose of `Q`, as the last line confirms. Results `[[4, 3], [8, 7]]` and `[[2, 4], [4, 10]]`: same shape, different numbers.

How to notice: read the string back as an index equation before running it, and say which letters are summed. The repair for the first is to list every letter you intend to keep after the arrow.

#### Idea 3: reading and writing an einsum string

**Say it aloud.** Read `np.einsum('bik,kj->bij', A, W)` as "einsum, b i k comma k j, arrow, b i j, of A and W". By meaning: "A has axes b, i, k. W has axes k, j. Keep b, i and j. Sum over k." Pronounce einsum as "ine-sum", short for Einstein summation.

**How to think about it.** An `einsum` string is the index equation with the names of the arrays and the `Σ` removed. `C_bij = Σ_k A_bik W_kj` becomes `'bik,kj->bij'`. To read any string, do these five steps on paper.

1. *Split at the arrow.* Left of `->`: one group of letters per operand, separated by commas. Right: the letters of the result.
2. *Give every letter a length.* The n-th letter of a group names the n-th axis of that operand, so it takes that axis's length. The number of letters in a group must equal the operand's number of axes.
3. *Check repeated letters.* A letter that appears in two groups must have the same length in both. A letter can also appear twice inside one group, as in `'ii->'` (the sum of the diagonal, Problem 7 below); then the two axes it names must have the same length. (One exception to know about: NumPy's `np.einsum` also accepts length 1 against any other length for a letter shared by two groups, and repeats the length-1 axis as in broadcasting. `np.einsum('ik,kj->ij', np.ones((2, 1)), np.ones((4, 5)))` runs and returns shape `(2, 5)`, as the last line of snippet 030-15 shows. This lesson treats a mismatch as an error, as `einsum_shape` below does, because in a contraction it is almost always a slip.)
4. *Check the output letters, then read off the shape.* Every output letter must occur in an input, and no output letter may occur twice. Repeated letters such as `ii` are allowed within an input, but not in the output. Once these checks pass, look up the lengths of the output letters in the order written.
5. *Find the summed letters.* Every letter that is on the left and not on the right is summed over all of its values.

Then the entry rule: **for each combination of output letters, multiply one entry from each operand, and add up over all values of the summed letters.**

NumPy's documentation describes the function as evaluating "the Einstein summation convention on the operands" (primary source 5). With the arrow (which NumPy calls explicit mode) the output letters are exactly what you write. Without the arrow, NumPy chooses the output for you (letters that appear once, in alphabetical order). This lesson always writes the arrow, so that the output shape is stated and never inferred.

**By hand, every step.** Predict the shape of `np.einsum('bik,kj->bj', T, V)` for `T` of shape `(2, 3, 4)` and `V` of shape `(4, 2)`.

1. Split: operands `bik` and `kj`; output `bj`.
2. Lengths from `T`: `b = 2`, `i = 3`, `k = 4`. From `V`: `k = 4`, `j = 2`.
3. Repeated letter `k`: 4 and 4. Equal.
4. Output letters `b`, `j` both occur in the inputs, and neither repeats in the output: shape `(2, 2)`.
5. Summed letters: `i` and `k` (on the left, absent on the right). Each output entry is a sum of `3 × 4 = 12` products.

Entry rule: `result[b, j] = Σ_i Σ_k T[b, i, k] · V[k, j]`.

**In Python, line by line.** The five steps as a function, `einsum_shape`, and the entry rule as a loop, `my_einsum`. Both are checked against NumPy.

<!-- run:030-15 -->
```python
import itertools
import numpy as np

def einsum_shape(spec, *shapes):
    """Predict the output shape of an einsum string from the operand shapes alone."""
    inputs, output = spec.split("->")
    terms = inputs.split(",")
    if len(terms) != len(shapes):
        raise ValueError(f"{len(terms)} index groups but {len(shapes)} operands")
    length = {}
    for term, shape in zip(terms, shapes):
        if len(term) != len(shape):
            raise ValueError(f"'{term}' has {len(term)} letters but the operand has {len(shape)} axes")
        for letter, size in zip(term, shape):
            if length.setdefault(letter, size) != size:
                raise ValueError(f"letter '{letter}' has length {length[letter]} and length {size}")
    if len(output) != len(set(output)) or any(c not in length for c in output):
        raise ValueError("output labels must occur in the inputs and must be unique")
    return tuple(length[letter] for letter in output), length

def my_einsum(spec, A, B):
    """A two-operand einsum written with loops: slow, and every step is visible."""
    shape, length = einsum_shape(spec, A.shape, B.shape)
    inputs, output = spec.split("->")
    term_a, term_b = inputs.split(",")
    letters = sorted(length)                                  # every index letter, free or summed
    result = np.zeros(shape, dtype=np.result_type(A, B))
    for values in itertools.product(*(range(length[c]) for c in letters)):
        at = dict(zip(letters, values))                       # one value for every letter
        a = A[tuple(at[c] for c in term_a)]
        b = B[tuple(at[c] for c in term_b)]
        result[tuple(at[c] for c in output)] += a * b         # letters absent from output are summed
    return result

A = np.arange(6).reshape(2, 3)
B = np.arange(12).reshape(3, 4)
print("predicted shape for 'ik,kj->ij':", einsum_shape("ik,kj->ij", A.shape, B.shape)[0])
print("letter lengths:", einsum_shape("ik,kj->ij", A.shape, B.shape)[1])
print("my_einsum equals np.einsum:", np.array_equal(my_einsum("ik,kj->ij", A, B), np.einsum("ik,kj->ij", A, B)))

for bad_spec in ("ik,kj->ii", "ik,kj->iz"):
    for name, run in [
        ("predictor", lambda: einsum_shape(bad_spec, A.shape, B.shape)),
        ("loops", lambda: my_einsum(bad_spec, A, B)),
        ("NumPy", lambda: np.einsum(bad_spec, A, B)),
    ]:
        try:
            run()
        except ValueError as e:
            print(bad_spec, name, "->", type(e).__name__ + ":", e)
M = np.array([[1, 2], [3, 4]])
print("repeated input label 'ii->i': predicted", einsum_shape("ii->i", M.shape)[0],
      "NumPy", np.einsum("ii->i", M).shape)
print("result_type for int64 and uint64:", np.result_type(np.array([1], dtype=np.int64), np.array([1], dtype=np.uint64)))

T = np.arange(24).reshape(2, 3, 4)
V = np.arange(8).reshape(4, 2)
for spec, x, y in [("bik,kj->bij", T, V), ("bik,kj->bj", T, V), ("bik,kj->", T, V),
                   ("ik,kj->ji", A, B), ("ij,ij->ij", A, A), ("ij,ij->", A, A)]:
    predicted = einsum_shape(spec, x.shape, y.shape)[0]
    actual = np.einsum(spec, x, y)
    print(f"{spec:<13} {str(x.shape):<10} {str(y.shape):<7} predicted {str(predicted):<10} "
          f"NumPy {str(actual.shape):<10} loops agree: {np.array_equal(my_einsum(spec, x, y), actual)}")

try:
    einsum_shape("ik,kj->ij", (2, 3), (4, 5))
except ValueError as e:
    print("shape predictor ->", type(e).__name__ + ":", e)
try:
    np.einsum("ik,kj->ij", np.zeros((2, 3)), np.zeros((4, 5)))
except ValueError as e:
    print("np.einsum       ->", type(e).__name__ + ":", e)
print("np.einsum with k of lengths 1 and 4 runs; shape:", np.einsum("ik,kj->ij", np.ones((2, 1)), np.ones((4, 5))).shape)
```
<!-- out:030-15 -->
```text
predicted shape for 'ik,kj->ij': (2, 4)
letter lengths: {'i': 2, 'k': 3, 'j': 4}
my_einsum equals np.einsum: True
ik,kj->ii predictor -> ValueError: output labels must occur in the inputs and must be unique
ik,kj->ii loops -> ValueError: output labels must occur in the inputs and must be unique
ik,kj->ii NumPy -> ValueError: einstein sum subscripts string includes output subscript 'i' multiple times
ik,kj->iz predictor -> ValueError: output labels must occur in the inputs and must be unique
ik,kj->iz loops -> ValueError: output labels must occur in the inputs and must be unique
ik,kj->iz NumPy -> ValueError: einstein sum subscripts string included output subscript 'z' which never appeared in an input
repeated input label 'ii->i': predicted (2,) NumPy (2,)
result_type for int64 and uint64: float64
bik,kj->bij   (2, 3, 4)  (4, 2)  predicted (2, 3, 2)  NumPy (2, 3, 2)  loops agree: True
bik,kj->bj    (2, 3, 4)  (4, 2)  predicted (2, 2)     NumPy (2, 2)     loops agree: True
bik,kj->      (2, 3, 4)  (4, 2)  predicted ()         NumPy ()         loops agree: True
ik,kj->ji     (2, 3)     (3, 4)  predicted (4, 2)     NumPy (4, 2)     loops agree: True
ij,ij->ij     (2, 3)     (2, 3)  predicted (2, 3)     NumPy (2, 3)     loops agree: True
ij,ij->       (2, 3)     (2, 3)  predicted ()         NumPy ()         loops agree: True
shape predictor -> ValueError: letter 'k' has length 3 and length 4
np.einsum       -> ValueError: operands could not be broadcast together with remapped shapes [original->remapped]: (2,3)->(2,newaxis,3) (4,5)->(5,4) 
np.einsum with k of lengths 1 and 4 runs; shape: (2, 5)
```

- `def einsum_shape(spec, *shapes):` has a starred parameter. The star collects every argument after `spec`, however many there are, into one tuple named `shapes`. So `einsum_shape("ik,kj->ij", (2, 3), (3, 4))` gives `shapes = ((2, 3), (3, 4))`, and the same function works for one operand or for three. Say "star shapes". In `my_einsum` the call `itertools.product(*(...))` uses the star the other way round: it unpacks a sequence into separate arguments.
- `inputs, output = spec.split("->")` is step 1: split at the arrow. `terms = inputs.split(",")` separates the groups.
- `length = {}` is a dictionary from letter to length. The loop over `zip(terms, shapes)` pairs each group with its operand's shape; the inner loop pairs each letter with one axis length. That is step 2.
- `length.setdefault(letter, size)` stores the length the first time a letter is seen and returns the stored length afterwards. If the stored length differs from the new one, the function raises `ValueError`: step 3.
- The next `if` is the validation in step 4. `set(output)` removes duplicate letters; if it is shorter than `output`, an output letter repeats. `any(c not in length for c in output)` asks whether any output letter is absent from the inputs. Either fault raises `ValueError` before allocation or computation. Then `tuple(length[letter] for letter in output)` reads off the shape.
- `my_einsum` is the entry rule. `letters = sorted(length)` lists every letter, free or summed. `itertools.product(*(range(length[c]) for c in letters))` generates every combination of values for all the letters: it is a set of nested `for` loops written in one line, one loop per letter. `at` maps each letter to its current value.
- `result = np.zeros(shape, dtype=np.result_type(A, B))` makes a zero-filled output array in the common type selected by NumPy's promotion rules. For the two default integer arrays here, that type is an integer type; without `dtype`, `np.zeros` would make floats. Two integer types do not always combine to an integer type: the printed `int64`/`uint64` example gives `float64`. These are signed and unsigned 64-bit integers; neither integer type covers the other's full range (primary source 12). The matching integer types here therefore agree with `np.einsum`, but do not generalize that shortcut to all integer arrays.
- `A[tuple(at[c] for c in term_a)]` reads the entry of `A` at the indices named by its letters; the same for `B`.
- `result[tuple(at[c] for c in output)] += a * b` adds the product into the output entry named by the output letters. A letter that is not in `output` does not select where the product goes, so all of its values land in the same entry: that is the sum. When the output has no letters (`'bik,kj->'`), the tuple is the empty tuple `()`, and `result[()]` is the single entry of the zero-axis array `result`, shape `()`: every product is added into it.
- The table tries six strings. The predicted shape, NumPy's shape and the loop's values agree on every row. Row 4, `'ik,kj->ji'`, has the output letters in the other order: the result is the transpose of the matrix product, shape `(4, 2)`. Rows 5 and 6 are the elementwise product and the sum of all its entries.
- Before that table, two invalid strings are tried by the predictor, the loop implementation and NumPy. Each `lambda` delays its call until `run()` inside the `try`. All three reject repeated output `ii` and unknown output `iz`. The separate check of `'ii->i'` keeps the diagonal of a square input and confirms that repeated input letters remain allowed.
- The last two lines give mismatched lengths for `k`. The predictor names the letter. NumPy's own message is `operands could not be broadcast together with remapped shapes ...`: it does not name the letter, so the hand check of step 3 is the faster way to find the slip. The word "broadcast" in that message is a clue to the very last line: when one of the two lengths of `k` is 1, NumPy broadcasts instead of raising, and the call runs with shape `(2, 5)`.

**Picture.** Read the boxes from left to right like the string itself. The first three boxes are the letters of the first operand, each with the length of the axis it names. After the comma come the letters of the second operand. The two dotted boxes are the same letter `k`: the dashed arrow says their lengths must match. After `->` come the letters of the result; `k` is not among them, and so `k` is summed. The five numbered lines under the boxes are the five steps of the reading procedure above, in the same order, applied to this one string, followed by the entry rule. The figure is a separate example from the hand calculation and from snippet 030-15: its second operand has shape `(4, 5)`, so `j = 5` and the result is `(2, 3, 5)`, while the hand calculation and the snippet use `V` of shape `(4, 2)`. Conclude that the output shape can be read off from the letters after the arrow with no arithmetic except looking up lengths.

![The einsum string bik,kj->bij drawn as labelled boxes, one per letter with its axis length, the repeated letter k dotted and joined by an arrow, and a five-step reading procedure underneath](../../figures/030_einsum_string.png)

#### Idea 4: outer product and dot product

**Say it aloud.** Read `C_ij = u_i v_j` as "C i j equals u i times v j": the outer product, "u outer v". Read `Σ_i u_i v_i` as "the sum over i of u i times v i": the dot product, "u dot v". Never say "multiply the vectors" without saying which.

**How to think about it.** Count the letters. The outer product has two different letters and both are free: nothing is summed and the result has **more** axes than either input, shape `(m, n)`, for any `m` and `n`. The dot product uses one letter twice and it is not in the output: one sum, and the result has **no** axes; it needs equal lengths. The elementwise product `u_i w_i` (same letter, kept) sits between them: shape `(m,)`.

**By hand, every step.** `u = (1, 2, 3)`, `v = (4, 5)`, `w = (1, 0, −1)`.

1. Outer product `u_i v_j`, shape `(3, 2)`. Row 0: `1·4, 1·5 = 4, 5`.
2. Row 1: `2·4, 2·5 = 8, 10`. Row 2: `3·4, 3·5 = 12, 15`.
3. Dot product of `u` and `w`: `1·1 + 2·0 + 3·(−1) = 1 + 0 − 3 = −2`. Shape `()`.
4. Elementwise product of `u` and `w`: `(1·1, 2·0, 3·(−1)) = (1, 0, −3)`. Shape `(3,)`. Its entries add to the dot product: `1 + 0 − 3 = −2`.
5. Dot product of `u` and `v`: lengths 3 and 2. Not defined.

**In Python, line by line.**

<!-- run:030-16 -->
```python
import numpy as np

u = [1, 2, 3]          # shape (3,)
v = [4, 5]             # shape (2,)

outer = [[u[i] * v[j] for j in range(2)] for i in range(3)]
print("outer product by loops, shape (3, 2):", outer)
un, vn = np.array(u), np.array(v)
print("einsum 'i,j->ij':", np.einsum("i,j->ij", un, vn).tolist(), " np.outer:", np.outer(un, vn).tolist())
print("broadcast form u[:, None] * v[None, :]:", (un[:, None] * vn[None, :]).tolist())

w = [1, 0, -1]         # shape (3,)
dot = 0
for i in range(3):
    dot = dot + u[i] * w[i]
print("dot product by a loop:", dot)
wn = np.array(w)
print("einsum 'i,i->':", np.einsum("i,i->", un, wn), " u @ w:", un @ wn, " shape", (un @ wn).shape)

try:
    np.einsum("i,i->", un, vn)
except ValueError as e:
    print("dot of lengths 3 and 2 ->", type(e).__name__ + ":", e)
print("u * w (elementwise):", (un * wn).tolist())
```
<!-- out:030-16 -->
```text
outer product by loops, shape (3, 2): [[4, 5], [8, 10], [12, 15]]
einsum 'i,j->ij': [[4, 5], [8, 10], [12, 15]]  np.outer: [[4, 5], [8, 10], [12, 15]]
broadcast form u[:, None] * v[None, :]: [[4, 5], [8, 10], [12, 15]]
dot product by a loop: -2
einsum 'i,i->': -2  u @ w: -2  shape ()
dot of lengths 3 and 2 -> ValueError: operands could not be broadcast together with remapped shapes [original->remapped]: (3,)->(3,) (2,)->(2,) 
u * w (elementwise): [1, 0, -3]
```

- The outer product by loops is a comprehension over two independent indices. `np.einsum("i,j->ij", un, vn)` and `np.outer` agree with it.
- `un[:, None] * vn[None, :]` is the outer product by broadcasting: shapes `(3, 1)` and `(1, 2)` give `(3, 2)`. An outer product **is** a broadcast elementwise product.
- The dot product by a loop is `−2`; `'i,i->'` and `un @ wn` agree, and the shape is `()`.
- `'i,i->'` with lengths 3 and 2 raises `ValueError`.
- `un * wn` is the elementwise product `[1, 0, -3]`.

#### Idea 5: the attention score is a contraction

**Say it aloud.** Read `scores[b, h, i, j] = Σ_d q[b, h, i, d] · k[b, h, j, d]` as "the score at batch b, head h, query position i, key position j is the dot product of query vector i with key vector j". Read the shape `(B, H, Tq, Tk)` as "batch by heads by query positions by key positions".

**How to think about it.** Attention compares every query position with every key position by a dot product, separately for each batch item and each head. In indices: `b` and `h` are carried, `i` and `j` are free, and the feature index `d` (of length `Dk`, the width of one head) is contracted. A note on letters: from here on `H` means the number of attention heads, as in the main tutorial. The next section of this lesson uses `H` for the number of hidden units of a dense layer. They are different things that share a letter; the context says which.

**By hand, every step.** Shapes only, for `B = 2`, `H = 2`, `Tq = 3`, `Tk = 4`, `Dk = 5`.

1. `q` has shape `(2, 2, 3, 5)`. `k` has shape `(2, 2, 4, 5)`.
2. `q @ k` would need the last axis of `q` (5) to equal the second-to-last of `k` (4). It does not.
3. Swap the last two axes of `k`: shape `(2, 2, 5, 4)`.
4. Now the last two axes are `(3, 5)` and `(5, 4)`: inner lengths 5 and 5 match. Delete them: `(3, 4)`.
5. Leading axes `(2, 2)` and `(2, 2)` are carried. Result `(2, 2, 3, 4) = (B, H, Tq, Tk)`.
6. Number of scores: `2 · 2 · 3 · 4 = 48`, each a sum of 5 products.

**In Python, line by line.**

<!-- run:030-17 -->
```python
import numpy as np

B, H, Tq, Tk, Dk = 2, 2, 3, 4, 5
rng = np.random.default_rng(0)
q = rng.integers(-2, 3, size=(B, H, Tq, Dk))        # queries: (batch, heads, query positions, width)
k = rng.integers(-2, 3, size=(B, H, Tk, Dk))        # keys:    (batch, heads, key positions, width)

k_t = np.swapaxes(k, -2, -1)
print("q", q.shape, "  k", k.shape, "  k with its last two axes swapped", k_t.shape)
scores = q @ k_t
print("q @ k_t ->", scores.shape, "= (B, H, Tq, Tk)")

same = np.einsum("bhqd,bhkd->bhqk", q, k)
print("einsum 'bhqd,bhkd->bhqk' gives the same array:", np.array_equal(scores, same))

b, h, i, j = 1, 0, 2, 3
by_hand = 0
for d in range(Dk):
    by_hand += q[b, h, i, d] * k[b, h, j, d]
print(f"one entry: scores[{b}, {h}, {i}, {j}] =", scores[b, h, i, j], " dot product of q[1, 0, 2] and k[1, 0, 3] =", by_hand)
print("q[1, 0, 2] =", q[b, h, i].tolist(), " k[1, 0, 3] =", k[b, h, j].tolist())
```
<!-- out:030-17 -->
```text
q (2, 2, 3, 5)   k (2, 2, 4, 5)   k with its last two axes swapped (2, 2, 5, 4)
q @ k_t -> (2, 2, 3, 4) = (B, H, Tq, Tk)
einsum 'bhqd,bhkd->bhqk' gives the same array: True
one entry: scores[1, 0, 2, 3] = 2  dot product of q[1, 0, 2] and k[1, 0, 3] = 2
q[1, 0, 2] = [0, -2, -2, -2, -2]  k[1, 0, 3] = [1, 1, -1, 1, -2]
```

- `np.random.default_rng(0)` makes a random number generator with the fixed seed 0, so the numbers are the same on every run. `rng.integers(-2, 3, size=...)` draws whole numbers from −2 to 2.
- `np.swapaxes(k, -2, -1)` swaps the last two axes of `k`: `(2, 2, 4, 5)` becomes `(2, 2, 5, 4)`.
- `q @ k_t` has shape `(2, 2, 3, 4)`, as predicted in hand step 5.
- `np.einsum("bhqd,bhkd->bhqk", q, k)` gives the same array with no swap: the letters say directly that `d` is shared and summed, `b` and `h` are carried, and the result is indexed by query `q` then key `k`. Watch the letters: inside the string, `q` and `k` are index letters (the query position and the key position, called `i` and `j` in the index equation above), while the arguments after the string, `q` and `k`, are the arrays. The same letter names two different things in one line; the string's letters could be renamed (`"bhid,bhjd->bhij"`) without changing the result.
- The loop computes one entry, `scores[1, 0, 2, 3]`, as a dot product over `d`. With the printed vectors: `0·1 + (−2)·1 + (−2)·(−1) + (−2)·1 + (−2)·(−2) = 0 − 2 + 2 − 2 + 4 = 2`.

**Why a researcher cares.** That snippet is one line of the Transformer. In [code/transformer.py](../../../code/transformer.py), line 57: `scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)       # (B, H, Tq, Tk)`. PyTorch's `k.transpose(-2, -1)` is NumPy's `np.swapaxes(k, -2, -1)`, and the trailing comment is the shape you derived. [Foundations: linear algebra](../../../tutorial/00_math_foundations_2_linear_algebra.md) writes the same contraction as `einsum('bhtd,bhsd->bhts', Q, K)`, and [code/17_efficient_attention.py](../../../code/17_efficient_attention.py) uses `torch.einsum` for its attention variants. Research papers state new attention mechanisms as index equations; being able to turn an index equation into an `einsum` string, and to check its shape by hand, is how such a paper becomes code. When this is neglected the typical failure is a contraction over the wrong axis that happens to have the right length: for example square attention (`Tq = Tk`) with queries and keys exchanged, which runs without complaint.

## Derive the shapes of a dense layer

Before reading the formulas, meet `φ`, pronounced "phi". It names an **activation function**, a rule applied separately to each number of the array. Read `φ(A_ij)` as "phi of A sub i j": apply that rule to entry `(i, j)`. The worked example below chooses ReLU, `φ(a) = max(a, 0)`, so `φ(−2) = 0` and `φ(3) = 3`. Applying the rule entry by entry keeps the shape.

Choose the mathematical convention of storing examples in rows: X has shape `(B,D)`, W has shape `(H,D)` with each hidden unit's input weights in a row, and b has shape `(H)`. Then:

```text
A = X Wᵀ + b              shape (B,H)
A_ij = Σ_{k=0}^{D−1} X_ik W_jk + b_j
H_values_ij = φ(A_ij)      shape (B,H).
```

The transpose converts W's shape to (D,H), making the contracted feature axis explicit. The bias is shared across batch rows. If output weights v have shape (H), one logit per example is `z_i=Σ_j H_values_ij v_j+c`, shape (B). The parameter count remains HD+H+H+1 regardless of B; processing more examples does not create more trainable weights.

As an optional preview after [neural-network chapter 02](../../research/neural_networks/02_gradients_and_backpropagation.md), a training loss averaged over B examples includes a factor 1/B exactly once. If per-example derivative signals δ_i already include that mean factor, do not divide their accumulated weight gradients again. The scalar backpropagation lab sums contributions then averages; a batched implementation must preserve that objective and convention. This derivative preview is not needed for this lesson's shape exercises; the full batched backward derivation remains future work.

### Step by step: every shape of a dense layer, and why the transpose is there

This part slows down four ideas: the preactivation `A = X Wᵀ + b` shape by shape, why `W` is transposed, the remaining shapes and the parameter count, and the optional `1/B` remark.

A note on letters first. In this section `H` is the number of hidden units, as in the original text. It is not the number of attention heads. `B` is the number of examples in a batch and `D` the number of input features.

#### Idea 1: the preactivation, one shape at a time

**Say it aloud.** Read `A = X Wᵀ + b` as "A equals X times W transpose, plus b". Read `A_ij = Σ_k X_ik W_jk + b_j` as "A i j equals the sum over k of X i k times W j k, plus b j". By meaning: "the value of hidden unit j for example i is the dot product of example i's features with unit j's weights, plus unit j's bias." A **dense layer** (also called a linear or fully connected layer) is this map. The **preactivation** is its result before the nonlinear function `φ` is applied.

**How to think about it.**

1. *What are the objects?* `X` of shape `(B, D)`: row `i` is example `i`. `W` of shape `(H, D)`: row `j` holds the `D` input weights of hidden unit `j`. `b` of shape `(H,)`: one bias per hidden unit.
2. *What must come out?* One number per (example, hidden unit) pair: shape `(B, H)`.
3. *Which index is summed?* The feature index `k`, of length `D`. It appears in both `X_ik` and `W_jk`, and not on the left.
4. *Which are free?* `i` (example) and `j` (hidden unit).
5. *Which operation is which?* The sum over `k` is a contraction (previous section). Adding `b_j` is a broadcast (the section before it): `b` has no example index `i`, so the same bias row is reused for every example.
6. *What varies and what is fixed?* `B` can change from call to call. `D` and `H` are fixed when the layer is created.

The shape rule in words: **a dense layer replaces the last axis, of length D, by an axis of length H, and leaves every other axis alone.**

**By hand, every step.** The section's numbers, used again in its program: `X = [[1, 2, 3], [4, 5, 6]]`, `W = [[1, 0, −1], [2, 1, 0]]`, `b = (10, −1)`. So `B = 2`, `D = 3`, `H = 2`.

1. Shapes: `X` is `(2, 3)`. `W` is `(2, 3)`. `Wᵀ` is `(3, 2)`.
2. `X Wᵀ`: `(2, 3)` with `(3, 2)`. Inner lengths 3 and 3 match. Result `(2, 2) = (B, H)`.
3. Adding `b`: `(2, 2)` with `(2,)` → pad to `(1, 2)` → result `(2, 2)`.
4. `A_00`: example 0 is `(1, 2, 3)`; unit 0's weights are `(1, 0, −1)`. `1·1 + 2·0 + 3·(−1) = 1 + 0 − 3 = −2`. Add `b_0 = 10`: `8`.
5. `A_01`: example 0 with unit 1's weights `(2, 1, 0)`. `1·2 + 2·1 + 3·0 = 2 + 2 + 0 = 4`. Add `b_1 = −1`: `3`.
6. `A_10`: example 1 is `(4, 5, 6)`; unit 0. `4·1 + 5·0 + 6·(−1) = 4 + 0 − 6 = −2`. Add 10: `8`.
7. `A_11`: example 1; unit 1. `4·2 + 5·1 + 6·0 = 8 + 5 + 0 = 13`. Add −1: `12`.
8. `A = [[8, 3], [8, 12]]`.

Check by a different route: unit 0 computes `x_0 − x_2 + 10`. For example 0: `1 − 3 + 10 = 8`. For example 1: `4 − 6 + 10 = 8`. Both examples give 8 because both have `x_0 − x_2 = −2`. Unit 1 computes `2x_0 + x_1 − 1`: `2 + 2 − 1 = 3` and `8 + 5 − 1 = 12`.

**In Python, line by line.**

<!-- run:030-18 -->
```python
import numpy as np

X = [[1, 2, 3], [4, 5, 6]]              # (B, D) = (2, 3): two examples, three features
W = [[1, 0, -1], [2, 1, 0]]             # (H, D) = (2, 3): row j holds hidden unit j's weights
bias = [10, -1]                         # (H,) = (2,): one bias per hidden unit
B, D, H = 2, 3, 2

A = [[0] * H for _ in range(B)]
for i in range(B):                      # free: which example
    for j in range(H):                  # free: which hidden unit
        terms = [X[i][k] * W[j][k] for k in range(D)]      # k is summed: which feature
        A[i][j] = sum(terms) + bias[j]
        print(f"A[{i}][{j}] = {' + '.join(str(t) for t in terms)} + ({bias[j]}) = {A[i][j]}")
print("loops:", A)

Xn, Wn, bn = np.array(X), np.array(W), np.array(bias)
print("X", Xn.shape, " W.T", Wn.T.shape, " X @ W.T", (Xn @ Wn.T).shape, " + bias", bn.shape, "->", (Xn @ Wn.T + bn).shape)
print("NumPy :", (Xn @ Wn.T + bn).tolist())
print("einsum:", (np.einsum("ik,jk->ij", Xn, Wn) + bn).tolist())

hidden = np.maximum(Xn @ Wn.T + bn, 0)             # phi = ReLU, applied to every entry
v, c = np.array([1, -1]), 5                        # output weights (H,), output bias: a number
z = hidden @ v + c
print("hidden", hidden.shape, " v", v.shape, " z = hidden @ v + c ->", z.shape, z.tolist())

for batch in (1, 100):
    print(f"B = {batch:>3}: parameters = H*D + H + H + 1 = {H * D + H + H + 1}")
```
<!-- out:030-18 -->
```text
A[0][0] = 1 + 0 + -3 + (10) = 8
A[0][1] = 2 + 2 + 0 + (-1) = 3
A[1][0] = 4 + 0 + -6 + (10) = 8
A[1][1] = 8 + 5 + 0 + (-1) = 12
loops: [[8, 3], [8, 12]]
X (2, 3)  W.T (3, 2)  X @ W.T (2, 2)  + bias (2,) -> (2, 2)
NumPy : [[8, 3], [8, 12]]
einsum: [[8, 3], [8, 12]]
hidden (2, 2)  v (2,)  z = hidden @ v + c -> (2,) [10, 1]
B =   1: parameters = H*D + H + H + 1 = 11
B = 100: parameters = H*D + H + H + 1 = 11
```

- The two outer loops run over the free indices: example `i` and hidden unit `j`. `terms` is the list of products over the summed feature index `k`. Note the indices: `X[i][k] * W[j][k]`. The summed index is the **second** index of both arrays.
- `A[i][j] = sum(terms) + bias[j]`: the bias is read at `j` only. That is the broadcast.
- The four printed lines are hand steps 4 to 7.
- The NumPy line prints every shape in the chain: `X (2, 3)`, `W.T (3, 2)`, `X @ W.T (2, 2)`, `+ bias (2,) -> (2, 2)`. `Wn.T` is the transpose.
- `np.einsum("ik,jk->ij", Xn, Wn)` needs no transpose. The letters say that `k` is the second axis of both arrays.
- `np.maximum(..., 0)` applies the function `φ(a) = max(a, 0)` to every entry. This function is called ReLU (rectified linear unit): it keeps positive numbers and replaces negative numbers by 0. It is elementwise, so the shape stays `(2, 2)`. Every preactivation here is positive, so the hidden values equal the preactivations.
- `z = hidden @ v + c`: `hidden` is `(2, 2) = (B, H)` and `v` is `(2,) = (H,)`. A matrix times a one-axis array contracts the last axis of the matrix: result `(2,) = (B,)`, one number per example. `c` is a plain number, reused for both. By hand: `z_0 = 8·1 + 3·(−1) + 5 = 10` and `z_1 = 8·1 + 12·(−1) + 5 = 1`. A **logit** is such an unnormalized score, one per example here.
- The last loop prints the parameter count for `B = 1` and `B = 100`: 11 both times (Idea 3).

#### Idea 2: why the transpose, and what happens without it

**Say it aloud.** "W is stored as hidden by input. The product needs input by hidden. The transpose supplies it."

**How to think about it.** `X` is `(B, D)` and `W` is `(H, D)`. The feature axis is the last axis of both. The matrix product contracts the last axis of the first with the **first** axis of the second, so `W` must be turned to `(D, H)`. The transpose changes no weight; it changes which index is read first. The index equation `Σ_k X_ik W_jk` never needed it: the transpose is a requirement of the notation `X Wᵀ`, not of the mathematics. The same layer is often written the other way round, with `W` stored as `(D, H)` and no transpose. Both are correct. A reader must find out which convention a given code base uses.

**Common mistake.** Leaving the transpose out. With `H ≠ D` it is an error; with `H = D` it is a different layer, silently. And: forgetting that a layer applies to the last axis whatever stands in front.

<!-- run:030-19 -->
```python
import numpy as np

X = np.array([[1, 2, 3], [4, 5, 6]])            # (B, D) = (2, 3)
W = np.array([[1, 0, -1], [2, 1, 0]])           # (H, D) = (2, 3)
try:
    X @ W
except ValueError as e:
    print("X @ W ->", type(e).__name__ + ":", e)

Xs = np.array([[1, 2], [3, 4]])                 # D = 2
Ws = np.array([[1, 0], [5, 1]])                 # H = 2, D = 2: square, so both products run
print("square W: X @ W.T =", (Xs @ Ws.T).tolist(), " X @ W =", (Xs @ Ws).tolist(), " <- both run, only one is the layer")

T3 = np.arange(12).reshape(2, 2, 3)             # (B, T, D) = (2, 2, 3): a sequence axis in the middle
out = T3 @ W.T
print("(B, T, D) input:", T3.shape, "@", W.T.shape, "->", out.shape)
print("same as einsum 'btk,jk->btj':", np.array_equal(out, np.einsum("btk,jk->btj", T3, W)))
print("position (b=1, t=0) alone:", (T3[1, 0] @ W.T).tolist(), " and out[1, 0] =", out[1, 0].tolist())
```
<!-- out:030-19 -->
```text
X @ W -> ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size 2 is different from 3)
square W: X @ W.T = [[1, 7], [3, 19]]  X @ W = [[11, 2], [23, 4]]  <- both run, only one is the layer
(B, T, D) input: (2, 2, 3) @ (3, 2) -> (2, 2, 2)
same as einsum 'btk,jk->btj': True
position (b=1, t=0) alone: [-2, 19]  and out[1, 0] = [-2, 19]
```

- `X @ W` is `(2, 3)` with `(2, 3)`: inner lengths 3 and 2. `ValueError`, ending `size 2 is different from 3`.
- With a square `W` (`H = D = 2`) both `Xs @ Ws.T` and `Xs @ Ws` run. They give `[[1, 7], [3, 19]]` and `[[11, 2], [23, 4]]`. Only the first is the layer defined by the index equation. No shape check can tell them apart.
- `T3` has shape `(B, T, D) = (2, 2, 3)`: a sequence axis sits between batch and features. `T3 @ W.T` has shape `(2, 2, 2) = (B, T, H)`: the layer was applied to every position of every example. The `einsum` string `'btk,jk->btj'` states it: `b` and `t` carried, `k` summed.
- The last line applies the layer to the single position `(b = 1, t = 0)` alone and gets the same two numbers as that position of the batched result. `T3[1, 0]` has shape `(3,)`, one axis, and it stands on the **left** of the `(3, 2)` matrix `W.T`. NumPy treats a one-axis array on the left as a row: it puts an axis of length 1 in front, `(1, 3)`, multiplies `(1, 3)` by `(3, 2)` to get `(1, 2)`, and removes the added axis again, leaving `(2,)` (primary source 4: "If the first argument is 1-D, it is promoted to a matrix by prepending a 1 to its dimensions. After matrix multiplication the prepended 1 is removed."). It is the mirror of the earlier case `hidden @ v`, where the one-axis array stood on the right and was treated as a column.

How to notice the silent case: test with `H ≠ D`. The original lesson's exercise 8 asks why tests should use unequal lengths; this is the answer in running form.

#### Idea 3: the remaining shapes and the parameter count

**Say it aloud.** Read `HD + H + H + 1` as "H times D, plus H, plus H, plus one". By meaning: "weights of the hidden layer, biases of the hidden layer, output weights, output bias."

**How to think about it.** A **parameter** is a number that training adjusts. Count them from the shapes: `W` is `(H, D)`, so `H·D` numbers; `b` is `(H,)`, so `H`; `v` is `(H,)`, so `H`; `c` is one number. No parameter has a batch axis. The batch size `B` appears in the shapes of `X`, `A`, the hidden values and `z` (the **activations**, which are computed, not learned) and in no parameter shape.

**By hand, every step.** With `D = 3` and `H = 2`:

1. `W`: `2 × 3 = 6` numbers.
2. `b`: 2. Running total 8.
3. `v`: 2. Running total 10.
4. `c`: 1. Total 11.
5. With `B = 1`: activations `A` has `1 × 2 = 2` entries. With `B = 100`: `100 × 2 = 200` entries. The parameter total stays 11.

Check against the original lesson's exercise 7 (`D = 4`, `H = 6`): `6·4 + 6 + 6 + 1 = 24 + 13 = 37`, the number given in its worked solution.

**Picture.** A shape ledger is a table with one line per computed quantity, giving its shape and its meaning. This is the ledger for the layer; the snippet above printed the same shapes.

```text
name      formula            shape     meaning of the axes                   has a batch axis?
X         (input)            (B, D)    example, feature                      yes
W         (parameter)        (H, D)    hidden unit, feature                  no
b         (parameter)        (H,)      hidden unit                           no
X Wᵀ      Σ_k X_ik W_jk      (B, H)    example, hidden unit   (k summed)     yes
A         X Wᵀ + b           (B, H)    example, hidden unit   (b reused)     yes
hidden    φ(A)               (B, H)    example, hidden unit   (elementwise)  yes
v         (parameter)        (H,)      hidden unit                           no
z         hidden·v + c       (B,)      example                (j summed)     yes
```

Read down the "shape" column: `D` disappears when `k` is summed and `H` disappears when `j` is summed. `B` is never summed: it runs from the first line to the last. This table checks the forward pass's shape compatibility before running code. To check its values and axis meanings, also compare the index equations with a numerical example: snippet 030-19 gave two products of shape `(2, 2)`, with entry `(0, 1)` equal to 7 in one and 2 in the other.

#### Idea 4: the optional remark about 1/B

**Say it aloud.** "Divide by the batch size once."

**How to think about it.** This paragraph of the original looks ahead to training and is not needed for the shape exercises. Its content is one fact about a reduction over the batch axis. A mean over `B` examples is a sum times `1/B`. If the per-example terms have already been multiplied by `1/B`, their plain sum is the mean, and dividing again gives a number `B` times too small.

**In Python, line by line.**

<!-- run:030-20 -->
```python
from fractions import Fraction as F

per_example = [F(3), F(5), F(10)]          # one number per example, B = 3
B = len(per_example)

mean_once = sum(per_example) / B
print("sum then divide once by B:", mean_once)

already_divided = [value / B for value in per_example]      # each term already carries the factor 1/B
print("terms that already include 1/B:", [str(t) for t in already_divided], " their sum:", sum(already_divided))

divided_twice = sum(already_divided) / B
print("dividing again by B:", divided_twice, " which is too small by the factor", mean_once / divided_twice)
```
<!-- out:030-20 -->
```text
sum then divide once by B: 6
terms that already include 1/B: ['1', '5/3', '10/3']  their sum: 6
dividing again by B: 2  which is too small by the factor 3
```

- `Fraction` is the exact-fraction type from Python's standard library; it keeps the arithmetic free of rounding.
- Three per-example numbers, 3, 5 and 10. Their mean is `18/3 = 6`.
- `already_divided` holds each number divided by 3. Their sum is already 6.
- Dividing that sum by `B` again gives 2: too small by the factor 3, which is `B`.

A gradient that is too small by a factor `B` does not raise an error. Under plain gradient descent, each step subtracts `η·g` from the parameter `w`, with learning rate `η` and gradient `g`. Dividing the gradient again acts like a learning rate divided by `B`: `w − η·(g/B) = w − (η/B)·g`.

Adam, the optimizer used in [code/transformer.py](../../../code/transformer.py), line 327, also tracks the gradient's size. Its step need not shrink by `1/B`. Here is a reproducible first-step example, with zero initial state, no weight decay and the same supplied gradient divided by `B` in the second calculation. This is an optional preview; [Chapter 18](../../../tutorial/18_optimization_deep_dive.md) derives the full update.

**By hand, every step.** Adam stores two running averages: `m` for the gradient and `v` for its square. The coefficients `β₁` and `β₂` ("beta one" and "beta two") control how much of each old average is kept. They satisfy `0 ≤ β₁, β₂ < 1`, so the divisors below are nonzero. At the first step, starting with `m = v = 0`:

1. Update the averages: `m = (1−β₁)g` and `v = (1−β₂)g²`.
2. Divide out the first-step factors: `m_hat = m/(1−β₁) = g` and `v_hat = v/(1−β₂) = g²`. These divisions correct for starting the averages at zero.
3. The amount subtracted from `w` is `η·m_hat/(√v_hat + ε) = η·g/(|g| + ε)`. Say "eta times g, divided by the absolute value of g plus epsilon". `ε` is a small positive constant in the denominator (primary source 14).
4. Replace `g` by `g/B`, with `B > 0`. The step becomes `η·(g/B)/(|g|/B + ε) = η·g/(|g| + Bε)`, by multiplying numerator and denominator by `B`. The factor cancels except in the epsilon term. When `B ≥ 1` and `Bε` is small compared with `|g|`, the two denominators are close relative to their size.

**In Python, line by line.** Use `g = 1`, `B = 32`, `η = 10⁻³`, `β₁ = 0.9`, `β₂ = 0.98` and `ε = 10⁻⁹`. Each call starts its averages at zero.

<!-- run:030-32 -->
```python
import math

beta1, beta2, epsilon = 0.9, 0.98, 1e-9
eta, g, B = 1e-3, 1.0, 32

def first_adam_step(gradient):
    m, v = 0.0, 0.0                  # fresh state for each comparison
    m = beta1 * m + (1 - beta1) * gradient
    v = beta2 * v + (1 - beta2) * gradient**2
    m_hat = m / (1 - beta1)          # first-step bias correction
    v_hat = v / (1 - beta2)
    return eta * m_hat / (math.sqrt(v_hat) + epsilon)

ordinary = first_adam_step(g)
scaled = first_adam_step(g / B)
print(f"g = {g}, g/B = {g / B}, initial m = v = 0")
print(f"Adam first steps: {ordinary:.12f}, {scaled:.12f}")
print(f"scaled / ordinary Adam step: {scaled / ordinary:.9f}")
print("scaled / ordinary gradient-descent step:", (eta * (g / B)) / (eta * g))
```
<!-- out:030-32 -->
```text
g = 1.0, g/B = 0.03125, initial m = v = 0
Adam first steps: 0.000999999999, 0.000999999968
scaled / ordinary Adam step: 0.999999969
scaled / ordinary gradient-descent step: 0.03125
```

- `first_adam_step` starts `m` and `v` at zero, updates them, and computes the two corrected averages. Its return value is the amount to subtract from `w`.
- `ordinary` uses `g`; `scaled` uses `g / B` with fresh state. The printed ratio is approximately `0.999999969`, rounded to nine decimal places. The gradient-descent ratio is exactly `1/32 = 0.03125`.
- This checks one update on a specified gradient. It does not show that the training trajectories agree. Scaling gradients partway through a run also leaves earlier values in Adam's averages, so this first-step cancellation does not apply unchanged.

**Why a researcher cares.** PyTorch's `nn.Linear` follows this section's convention exactly: [Linear algebra, deeper](../../../tutorial/17_linear_algebra_deeper.md), section 17.3, notes that "`nn.Linear` stores its weight as `(out, in)` and computes `x @ W.T`". The Transformer's feed-forward block is two such layers: in [code/transformer.py](../../../code/transformer.py), lines 118 and 119, `self.w_1 = nn.Linear(d_model, d_ff)` and `self.w_2 = nn.Linear(d_ff, d_model)`, and its docstring says "applied to each position separately", which is the `(B, T, D)` case of snippet 030-19: the layer acts on the last axis and carries the batch and position axes through. Parameter counts reported in papers are computed the way Idea 3 does it, from parameter shapes alone. A researcher who reads `W.weight` from a trained model and forgets the `(out, in)` convention analyses the transpose of the matrix they meant, and in a square layer nothing complains.

## Reshape preserves a chosen traversal while transpose permutes axes

A **reshape** changes the grouping of the same number of entries under a specified traversal order. Under row-wise traversal, [[1,2,3],[4,5,6]] reshaped from (2,3) to (3,2) becomes [[1,2],[3,4],[5,6]]. Its transpose is instead [[1,4],[2,5],[3,6]], formed by swapping which axis indexes rows and columns.

Both results have shape (3,2), but their entries differ. Reshaping is not a substitute for transpose merely because the desired shape matches. In numerical libraries, whether either operation creates a view or a copy depends on layout and API semantics. Here the lesson concerns the indexed values; the later memory and array tracks will inspect strides, contiguity, ownership, and actual allocations.

Python nested lists are not themselves a multidimensional numerical array: multiplying a list by an integer repeats references or entries according to Python sequence rules, and `+` concatenates lists. Explicit loops below implement mathematical operations. The Python collections track will explain aliasing before using nested mutable storage in more complex code.

### Step by step: reshape regroups, transpose re-indexes

This part slows down four ideas: reshape as "read in order, cut into new groups", transpose as "swap which index comes first", transposing an array with more than two axes, and the place where both are needed together: splitting a Transformer's features into attention heads.

#### Idea 1: reshape

**Say it aloud.** "Reshape M to three by two." By meaning: "read the entries of M in row-wise order and regroup them into three rows of two." Read `M.reshape(3, -1)` as "M reshape three, minus one", meaning "three rows, and work out the other length for me".

**How to think about it.**

1. *What kind of operation is it?* One array in, one array out, with the same entries in the same reading order.
2. *What is the reading order?* Row-wise: the last index changes fastest. For a `(2, 3)` array the order of indices is `(0,0), (0,1), (0,2), (1,0), (1,1), (1,2)`. NumPy calls this C order and describes it as "the last axis index changing fastest" (primary source 6).
3. *What is the shape rule?* **Every length of the new shape is a whole number, zero or more (apart from at most one `-1`, item 5), and the new shape must have the same product as the old shape.** `(2, 3)` can become `(3, 2)`, `(6,)`, `(1, 6)`, `(6, 1)` or `(1, 2, 3, 1)`; it cannot become `(4, 2)`. A shape such as `(-2, -3)` has product 6 and is still refused.
4. *What stays invariant?* The flat reading order. If you read the old array and the new array each in row-wise order, you get the same list.
5. *What does `-1` do?* At most one length may be written as `-1`; it is replaced by whatever makes the product come out right. That length is the number of entries divided by the product of the other lengths, so the division must come out exactly: `M.reshape(4, -1)` for six entries would need `6/4 = 1.5` and raises `ValueError`. (The product of the other lengths must also not be 0, or the division is undefined.)
6. *What is it not?* It does not move any entry relative to its neighbours in reading order. It cannot turn rows into columns.

**By hand, every step.** `M = [[1, 2, 3], [4, 5, 6]]`, reshaped to `(3, 2)`.

1. Product check: `2 × 3 = 6` and `3 × 2 = 6`. Allowed.
2. Read row by row: `1, 2, 3, 4, 5, 6`.
3. Cut into groups of 2 (the new last axis has length 2): `(1, 2)`, `(3, 4)`, `(5, 6)`.
4. Result `[[1, 2], [3, 4], [5, 6]]`.

Check: read the result row by row: `1, 2, 3, 4, 5, 6`. The same list as step 2.

#### Idea 2: transpose

**Say it aloud.** "M transpose." Read `Mᵀ_ji = M_ij` as "M transpose at j i equals M at i j". By meaning: "the entry that was in row i, column j is now in row j, column i."

**How to think about it.**

1. *What kind of operation is it?* One array in, one array out, with the same entries, each at a permuted index.
2. *What is the shape rule?* **The shape is permuted the same way as the indices.** `(2, 3)` becomes `(3, 2)`.
3. *What stays invariant?* Which entries share a row of the original: they now share a column. Meaning travels with the axis: if axis 0 was "example" before, "example" is axis 1 after.
4. *What changes?* The flat reading order.

**By hand, every step.** The same `M`.

1. New shape `(3, 2)`: three rows, two columns.
2. New row 0 is old column 0: `(M_00, M_10) = (1, 4)`.
3. New row 1 is old column 1: `(M_01, M_11) = (2, 5)`.
4. New row 2 is old column 2: `(M_02, M_12) = (3, 6)`.
5. Result `[[1, 4], [2, 5], [3, 6]]`.

Check: read the result row by row: `1, 4, 2, 5, 3, 6`. Not the list `1, 2, 3, 4, 5, 6`: the reading order changed, which a reshape can never do. Compare the two results entry by entry: `[[1, 2], [3, 4], [5, 6]]` against `[[1, 4], [2, 5], [3, 6]]`. Only the first entry and the last agree.

**In Python, line by line.**

<!-- run:030-21 -->
```python
import numpy as np

M = [[1, 2, 3],
     [4, 5, 6]]                    # shape (2, 3)

flat = [value for row in M for value in row]
print("read row by row:", flat)
reshaped = [flat[start:start + 2] for start in range(0, 6, 2)]
print("regrouped in twos (reshape to (3, 2)):", reshaped)

transposed = [[M[i][j] for i in range(2)] for j in range(3)]
print("transpose (entry [j][i] = M[i][j])   :", transposed)

Mn = np.array(M)
print("M.reshape(3, 2) =", Mn.reshape(3, 2).tolist(), " shape", Mn.reshape(3, 2).shape)
print("M.T             =", Mn.T.tolist(), " shape", Mn.T.shape)
print("same shape:", Mn.reshape(3, 2).shape == Mn.T.shape, "  same values:", np.array_equal(Mn.reshape(3, 2), Mn.T))
print("M.reshape(-1)    =", Mn.reshape(-1).tolist())
print("M.reshape(3, -1) has shape", Mn.reshape(3, -1).shape)
print("einsum 'ij->ji'  =", np.einsum("ij->ji", Mn).tolist())
try:
    Mn.reshape(4, 2)
except ValueError as e:
    print("M.reshape(4, 2) ->", type(e).__name__ + ":", e)
for bad_shape in [(4, -1), (-2, -3)]:
    try:
        Mn.reshape(bad_shape)
    except ValueError as e:
        print(f"M.reshape{bad_shape} ->", type(e).__name__ + ":", e)
```
<!-- out:030-21 -->
```text
read row by row: [1, 2, 3, 4, 5, 6]
regrouped in twos (reshape to (3, 2)): [[1, 2], [3, 4], [5, 6]]
transpose (entry [j][i] = M[i][j])   : [[1, 4], [2, 5], [3, 6]]
M.reshape(3, 2) = [[1, 2], [3, 4], [5, 6]]  shape (3, 2)
M.T             = [[1, 4], [2, 5], [3, 6]]  shape (3, 2)
same shape: True   same values: False
M.reshape(-1)    = [1, 2, 3, 4, 5, 6]
M.reshape(3, -1) has shape (3, 2)
einsum 'ij->ji'  = [[1, 4], [2, 5], [3, 6]]
M.reshape(4, 2) -> ValueError: cannot reshape array of size 6 into shape (4,2)
M.reshape(4, -1) -> ValueError: cannot reshape array of size 6 into shape (4,newaxis)
M.reshape(-2, -3) -> ValueError: can only specify one unknown dimension
```

- `flat = [value for row in M for value in row]` reads `M` row by row. Read the comprehension as "for each row in M, for each value in that row: the value".
- `flat[start:start + 2] for start in range(0, 6, 2)` cuts the flat list into pieces of length 2, starting at positions 0, 2 and 4. That is the reshape.
- `[[M[i][j] for i in range(2)] for j in range(3)]` is the transpose. The **outer** loop is over `j`, the old column index, so each new row collects one old column.
- `Mn.reshape(3, 2)` and `Mn.T` give the two results; the next line prints `same shape: True   same values: False`. That line is the section in one sentence.
- `Mn.reshape(-1)` flattens to one axis: `[1, 2, 3, 4, 5, 6]`. `Mn.reshape(3, -1)` has shape `(3, 2)`: NumPy worked out the 2.
- `np.einsum("ij->ji", Mn)` is the transpose written with letters: the output letters are the input letters in another order.
- `Mn.reshape(4, 2)` raises `ValueError: cannot reshape array of size 6 into shape (4,2)`: `4 × 2 = 8`, not 6.
- The last loop tries two more shapes. `(4, -1)` fails because 6 entries cannot be cut into 4 rows of a whole number of entries (NumPy prints the unknown length as `newaxis`). `(-2, -3)` has product 6 and still fails: NumPy reads every negative length as "unknown", and only one unknown is allowed.

**Picture.** Start at `M` on the left. Its row 0 is hatched and its row 1 is dotted; the patterns travel with the numbers. Follow the upper arrow to the reshape: the patterns show that the reading order `1 2 3 4 5 6` was kept and cut after every second number, so the middle row `(3, 4)` holds one number from each old row. Follow the lower arrow to the transpose: the hatched cells now form the left column and the dotted cells the right column. Each old row became a column. Conclude that the two results have one shape, and that the patterns, which stand for "which example a number came from", end up in different places.

![A two-by-three table with its two rows marked by different hatch patterns, an arrow to its reshape into three rows of two and an arrow to its transpose, showing where each marked cell lands](../../figures/030_reshape_vs_transpose.png)

**Common mistake.** Using reshape to "fix" a shape that needed a transpose. The original lesson states it: "Reshaping is not a substitute for transpose merely because the desired shape matches." The snippet above showed it for two axes. How to notice: a shape check passes, so you must check values. Use an array whose entries encode their own indices, such as `100·i + 10·j + k`, and look at where one known entry went. The repair is to ask which sentence you mean: "the same entries regrouped" (reshape) or "the same entries with the axes in another order" (transpose).

#### Idea 3: transposing an array with more than two axes

**Say it aloud.** Read `np.transpose(T, (0, 2, 1))` as "transpose T with axes zero, two, one". By meaning: "keep axis zero; the new axis one is the old axis two; the new axis two is the old axis one."

**How to think about it.** With more than two axes, "transpose" must say which axes go where. The tuple lists, for each new axis in turn, which old axis it is. NumPy's documentation: "The i-th axis of the returned array will correspond to the axis numbered axes[i] of the input" (primary source 7). The shape rule: **new_shape[n] = old_shape[axes[n]]**. The index rule for `(0, 2, 1)`: `P[i, k, j] = T[i, j, k]`. `np.swapaxes(T, 1, 2)` exchanges two named axes and is the same operation here. Plain `T.T` reverses all the axes, which is rarely what a batched computation needs.

**By hand, every step.** `T` has shape `(2, 3, 4)` with `T[i, j, k] = 100·i + 10·j + k`. Transpose with `(0, 2, 1)`.

1. New axis 0 is old axis 0: length 2.
2. New axis 1 is old axis 2: length 4.
3. New axis 2 is old axis 1: length 3.
4. New shape `(2, 4, 3)`.
5. Where is the entry `123`? It was at `T[1, 2, 3]`. In `P` the last two indices are exchanged: `P[1, 3, 2]`.
6. Row 0 of the first grid of `P`: `P[0, 0, j] = T[0, j, 0]` for `j = 0, 1, 2`, which is `0, 10, 20`: the old first **column**.

**In Python, line by line.**

<!-- run:030-22 -->
```python
import numpy as np

T = np.array([[[100 * i + 10 * j + k for k in range(4)] for j in range(3)] for i in range(2)])   # (2, 3, 4)

P = np.transpose(T, (0, 2, 1))
print("T.shape =", T.shape, "  np.transpose(T, (0, 2, 1)).shape =", P.shape)
print("P[1, 3, 2] =", P[1, 3, 2], "  T[1, 2, 3] =", T[1, 2, 3])

ok = True
for i in range(2):
    for j in range(3):
        for k in range(4):
            ok = ok and P[i, k, j] == T[i, j, k]
print("P[i, k, j] == T[i, j, k] for every index:", bool(ok))

print("np.swapaxes(T, 1, 2) is the same:", np.array_equal(np.swapaxes(T, 1, 2), P))
print("einsum 'ijk->ikj' is the same   :", np.array_equal(np.einsum("ijk->ikj", T), P))
print("T.reshape(2, 4, 3) has the same shape:", T.reshape(2, 4, 3).shape, " same values:", np.array_equal(T.reshape(2, 4, 3), P))
print("T.T reverses all axes:", T.T.shape)
print("P[0] =")
print(P[0])
print("T.reshape(2, 4, 3)[0] =")
print(T.reshape(2, 4, 3)[0])
```
<!-- out:030-22 -->
```text
T.shape = (2, 3, 4)   np.transpose(T, (0, 2, 1)).shape = (2, 4, 3)
P[1, 3, 2] = 123   T[1, 2, 3] = 123
P[i, k, j] == T[i, j, k] for every index: True
np.swapaxes(T, 1, 2) is the same: True
einsum 'ijk->ikj' is the same   : True
T.reshape(2, 4, 3) has the same shape: (2, 4, 3)  same values: False
T.T reverses all axes: (4, 3, 2)
P[0] =
[[ 0 10 20]
 [ 1 11 21]
 [ 2 12 22]
 [ 3 13 23]]
T.reshape(2, 4, 3)[0] =
[[ 0  1  2]
 [ 3 10 11]
 [12 13 20]
 [21 22 23]]
```

- `np.transpose(T, (0, 2, 1))` has shape `(2, 4, 3)`, as in hand step 4.
- `P[1, 3, 2]` and `T[1, 2, 3]` are both `123`: hand step 5.
- The triple loop checks the index rule `P[i, k, j] == T[i, j, k]` at all 24 indices.
- `np.swapaxes(T, 1, 2)` and `np.einsum("ijk->ikj", T)` give the same array. The `einsum` form writes the permutation as letters.
- `T.reshape(2, 4, 3)` has the same shape and different values. The two printed grids show the difference: `P[0]` has rows `0 10 20`, `1 11 21`, ... (old columns), while the reshape has rows `0 1 2`, `3 10 11`, ...: the reading order cut into threes, with a row such as `3 10 11` that mixes the end of one old row with the start of the next.
- `T.T` has shape `(4, 3, 2)`: all axes reversed.

#### Idea 4: splitting features into attention heads needs both

**Say it aloud.** "Reshape D into H by Dk, then move the head axis in front of the position axis." Read `(B, T, D) → (B, T, H, Dk) → (B, H, T, Dk)` as "batch, position, feature; becomes batch, position, head, head-feature; becomes batch, head, position, head-feature".

**How to think about it.** In this part `H` is again the number of attention heads, and `Dk = D / H` is the width of one head. This requires `H` to divide `D` exactly (`D % H == 0`): otherwise `D // H` rounds down, `H · Dk` is smaller than `D`, and the reshape to `(B, T, H, Dk)` raises `ValueError`. For example `D = 5`, `H = 2` gives `D // H = 2` and `H · Dk = 4 ≠ 5`. Multi-head attention treats the `D` features of each position as `H` consecutive groups of `Dk` features, one group per head.

1. *Which step is a regrouping?* Cutting the last axis `D` into `(H, Dk)`. Features that are neighbours stay neighbours: features `0 .. Dk−1` become head 0, the next `Dk` become head 1. Reshape does this, and it is correct **because** the features of one position are contiguous in reading order.
2. *Which step is a re-indexing?* Attention needs the head axis next to the batch axis, so that the last two axes are (position, head-feature) and the matrix product of the previous section acts on them. Moving the head axis from third place to second is a permutation of axes: a transpose.
3. *What is the tempting shortcut?* Reshape straight from `(B, T, D)` to `(B, H, T, Dk)`. The product of the lengths is the same, so it runs. It is wrong, because it cuts the reading order (position 0's features, then position 1's features, ...) into `H` groups of `T · Dk` numbers: with `H = T = 2`, "head 0" would be all of position 0.

**By hand, every step.** `B = 1`, `T = 2`, `D = 4`, `H = 2`, `Dk = 2`. `x[0] = [[10, 11, 12, 13], [20, 21, 22, 23]]`: the tens digit is one more than the position (1 for position 0, 2 for position 1; the entry is `10·(position + 1) + feature`), and the units digit is the feature, 0 to 3.

1. Reshape to `(B, T, H, Dk) = (1, 2, 2, 2)`. Reading order: `10, 11, 12, 13, 20, 21, 22, 23`. Cut into pairs: `(10, 11), (12, 13), (20, 21), (22, 23)`. Group the pairs in twos: position 0 holds `[(10, 11), (12, 13)]`; position 1 holds `[(20, 21), (22, 23)]`.
2. Within position 0: head 0 is `(10, 11)` (features 0, 1) and head 1 is `(12, 13)` (features 2, 3). Correct grouping, indexed `[position][head]`.
3. Transpose with `(0, 2, 1, 3)`: exchange the position and head axes. New index `[head][position]`. Head 0: position 0 gives `(10, 11)`, position 1 gives `(20, 21)`. Head 1: `(12, 13)` and `(22, 23)`.
4. Result: head 0 is `[[10, 11], [20, 21]]`; head 1 is `[[12, 13], [22, 23]]`. Every number in head 0 has units digit 0 or 1: its own two features, at both positions.
5. The shortcut, reshape straight to `(B, H, T, Dk)`: the same reading order cut into the same pairs, and the pairs grouped in twos are now labelled "head": "head 0" is `[[10, 11], [12, 13]]`. Its numbers all have tens digit 1: it is position 0, all four features. Wrong.

**In Python, line by line.**

<!-- run:030-23 -->
```python
import numpy as np

B, T, D, H = 1, 2, 4, 2
Dk = D // H
x = np.array([[[10, 11, 12, 13],            # position 0: features 0..3
               [20, 21, 22, 23]]])          # position 1: features 0..3
print("x.shape =", x.shape, "= (B, T, D)")

step1 = x.reshape(B, T, H, Dk)
print("after reshape(B, T, H, Dk):", step1.shape)
print(step1.tolist())
split = step1.transpose(0, 2, 1, 3)
print("after transpose(0, 2, 1, 3):", split.shape, "= (B, H, T, Dk)")
for h in range(H):
    print(f"  head {h}:", split[0, h].tolist())

wrong = x.reshape(B, H, T, Dk)
print("WRONG: reshape straight to (B, H, T, Dk):", wrong.shape)
for h in range(H):
    print(f"  head {h}:", wrong[0, h].tolist())
print("same shape:", wrong.shape == split.shape, "  same values:", np.array_equal(wrong, split))

merged = split.transpose(0, 2, 1, 3).reshape(B, T, H * Dk)
print("merge back: transpose then reshape ->", merged.shape, " equals x:", np.array_equal(merged, x))
```
<!-- out:030-23 -->
```text
x.shape = (1, 2, 4) = (B, T, D)
after reshape(B, T, H, Dk): (1, 2, 2, 2)
[[[[10, 11], [12, 13]], [[20, 21], [22, 23]]]]
after transpose(0, 2, 1, 3): (1, 2, 2, 2) = (B, H, T, Dk)
  head 0: [[10, 11], [20, 21]]
  head 1: [[12, 13], [22, 23]]
WRONG: reshape straight to (B, H, T, Dk): (1, 2, 2, 2)
  head 0: [[10, 11], [12, 13]]
  head 1: [[20, 21], [22, 23]]
same shape: True   same values: False
merge back: transpose then reshape -> (1, 2, 4)  equals x: True
```

- `Dk = D // H` is integer division: `4 // 2 = 2`.
- `x.reshape(B, T, H, Dk)` is hand step 1; the printed nested list shows position 0 as `[[10, 11], [12, 13]]`.
- `step1.transpose(0, 2, 1, 3)` is hand step 3. (An array's own `.transpose` method takes the axis order as separate numbers.) The two printed heads match hand step 4.
- `x.reshape(B, H, T, Dk)` is the shortcut. Its "head 0" is `[[10, 11], [12, 13]]`, as in hand step 5.
- `same shape: True   same values: False`.
- The last line undoes the split: transpose back to `(B, T, H, Dk)`, then reshape to `(B, T, H * Dk)`. The result equals `x`. Merging the heads is the two steps in reverse order, and the transpose must come first.

**Picture.** On the left is `x[0]`: two positions (rows) of four features (columns). The hatched columns are the features that belong to head 0, the dotted columns those of head 1. Follow the solid arrow: after reshape then transpose, head 0 is entirely hatched and head 1 entirely dotted; each head has both positions as its rows. Now follow the dashed arrow to the direct reshape: each "head" is half hatched and half dotted. It contains one whole position, not one head's features. The sentence at the bottom is the conclusion: the two results have the same shape, so only the values, or the index rule, can tell them apart.

![A two-by-four table of position features with head 0's columns hatched and head 1's dotted; the correct split gives two uniformly patterned head tables, the direct reshape gives two mixed tables of the same shape](../../figures/030_head_split.png)

**Why a researcher cares.** These two operations are lines 95 to 98 of [code/transformer.py](../../../code/transformer.py): the method `_split` reads `B, T, _ = x.shape` and returns `x.view(B, T, self.h, self.d_k).transpose(1, 2)`, with the comment `# (B, T, D) -> (B, H, T, Dk)`. PyTorch's `view` is a reshape and its `transpose(1, 2)` exchanges axes 1 and 2, the same as NumPy's `transpose(0, 2, 1, 3)` here. Line 106 merges the heads back with `out.transpose(1, 2).contiguous().view(B, T, self.h * self.d_k)`: transpose first, then reshape, as in the last line of the snippet. [The Transformer, line by line 3, section 3.8](../../../tutorial/00_transformer_line_by_line_3_multi_head_attention.md) walks through `_split` "one operation at a time" on a tiny model, and section 3.9 keeps a shape ledger for the whole forward pass. The shortcut reshape is an easy bug to write: it runs, every later shape is right, and nothing in the code complains. A shape assertion does not catch it. A value test on an index-encoded input, like the one above, does.

## Python calculation

Predict the dense output and the two different reorganizations. The example has two examples, three features, and two hidden units. The chosen arithmetic is integer-valued so the output can be checked exactly.

```python
X = [[1, 2, 3], [4, 5, 6]]
W = [[1, 0, -1], [2, 1, 0]]
bias = [10, -1]
output = [[sum(row[k] * weights[k] for k in range(3)) + offset
           for weights, offset in zip(W, bias)] for row in X]
transpose = [[X[i][j] for i in range(2)] for j in range(3)]
flat = [value for row in X for value in row]
reshaped = [flat[start:start+2] for start in range(0, 6, 2)]
print(output)
print(transpose)
print(reshaped)
```

Expect `[[8, 3], [8, 12]]`, `[[1, 4], [2, 5], [3, 6]]`, and `[[1, 2], [3, 4], [5, 6]]`. Each nested comprehension constructs the explicit coordinates in its stated order. The shape constants are deliberate for this small fixed example, not a reusable arbitrary-shape implementation. Try calculating just the second output by hand and explain its shared parameters.

### Step by step: the program, one comprehension at a time

This part slows down the lesson's program: how to read a nested comprehension as loops, how to predict each of the three printed results from shapes and indices before running, and how the NumPy and `einsum` forms say the same thing.

**Say it aloud.** Read `[[... for weights, offset in zip(W, bias)] for row in X]` from the right: "for each row of X: build a list; inside it, for each pair of a weights row and an offset: the dot product of the row with the weights, plus the offset." Say `zip(W, bias)` as "zip W and bias": it pairs the first row of `W` with the first bias, the second with the second.

**How to think about it.** Before running, write the ledger.

1. *What goes in?* `X` is `(B, D) = (2, 3)`. `W` is `(H, D) = (2, 3)`, with `H` hidden units here. `bias` is `(H,) = (2,)`.
2. *What comes out of `output`?* The outer loop is over rows of `X` (examples); the inner loop is over rows of `W` (hidden units). So `output[i][j]` is example `i`, unit `j`: shape `(B, H) = (2, 2)`.
3. *What is summed?* `k`, in `sum(row[k] * weights[k] for k in range(3))`: the feature index.
4. *What does `transpose` hold?* Its outer loop is over `j` (three old columns) and its inner loop over `i` (two old rows): shape `(3, 2)`, entry `[j][i] = X[i][j]`.
5. *What does `reshaped` hold?* The flat reading order cut into pieces of 2: shape `(3, 2)`.
6. *What would make me doubt it?* `B = H = 2` here, so an exchange of the two output axes would not show in the shape. The values will show it: the output is not symmetric.

**By hand, every step.** The original asks: "Try calculating just the second output by hand and explain its shared parameters." Take the second row of `output`, example 1, `x = (4, 5, 6)`.

1. Unit 0 has weights `(1, 0, −1)` and bias 10. `4·1 + 5·0 + 6·(−1) = 4 + 0 − 6 = −2`. Then `−2 + 10 = 8`.
2. Unit 1 has weights `(2, 1, 0)` and bias −1. `4·2 + 5·1 + 6·0 = 8 + 5 + 0 = 13`. Then `13 − 1 = 12`.
3. Second row of `output`: `[8, 12]`.
4. The shared parameters: the weights `(1, 0, −1)`, `(2, 1, 0)` and the biases `10, −1` used here are the same six weights and two biases that were used for example 0 (which gave `[8, 3]`). Only `x` changed. The index equation shows it: `W_jk` and `b_j` carry no example index `i`.
5. `transpose`: new row `j` is old column `j`: `(1, 4)`, `(2, 5)`, `(3, 6)`.
6. `reshaped`: `1, 2, 3, 4, 5, 6` cut in twos: `(1, 2)`, `(3, 4)`, `(5, 6)`.

**In Python, line by line.** The lesson's program, unchanged, followed by the same three results from NumPy.

<!-- run:030-24 -->
```python
import numpy as np

X = [[1, 2, 3], [4, 5, 6]]
W = [[1, 0, -1], [2, 1, 0]]
bias = [10, -1]
output = [[sum(row[k] * weights[k] for k in range(3)) + offset
           for weights, offset in zip(W, bias)] for row in X]
transpose = [[X[i][j] for i in range(2)] for j in range(3)]
flat = [value for row in X for value in row]
reshaped = [flat[start:start+2] for start in range(0, 6, 2)]
print(output)
print(transpose)
print(reshaped)

Xn, Wn, bn = np.array(X), np.array(W), np.array(bias)
print("NumPy output   :", (Xn @ Wn.T + bn).tolist(), " shape", (Xn @ Wn.T + bn).shape)
print("einsum output  :", (np.einsum("ik,jk->ij", Xn, Wn) + bn).tolist())
print("NumPy transpose:", Xn.T.tolist(), " shape", Xn.T.shape)
print("NumPy reshape  :", Xn.reshape(3, 2).tolist(), " shape", Xn.reshape(3, 2).shape)
print("second output by hand, example 1 and hidden unit 1:", 4 * 2 + 5 * 1 + 6 * 0 + (-1))
```
<!-- out:030-24 -->
```text
[[8, 3], [8, 12]]
[[1, 4], [2, 5], [3, 6]]
[[1, 2], [3, 4], [5, 6]]
NumPy output   : [[8, 3], [8, 12]]  shape (2, 2)
einsum output  : [[8, 3], [8, 12]]
NumPy transpose: [[1, 4], [2, 5], [3, 6]]  shape (3, 2)
NumPy reshape  : [[1, 2], [3, 4], [5, 6]]  shape (3, 2)
second output by hand, example 1 and hidden unit 1: 12
```

- Lines 1 to 3 after the import are the data.
- `output = [[sum(row[k] * weights[k] for k in range(3)) + offset for weights, offset in zip(W, bias)] for row in X]`: three nested loops in one expression. Outermost, written last: `for row in X` (free index, example). Middle: `for weights, offset in zip(W, bias)` (free index, hidden unit; the bias travels with its unit). Innermost: `for k in range(3)` inside `sum(...)` (the contracted index). The sum is finished before `+ offset` is applied, so the bias is added once per output entry, not once per feature.
- `transpose = [[X[i][j] for i in range(2)] for j in range(3)]`: outer loop over old columns.
- `flat` and `reshaped`: read row by row, cut in twos.
- The three `print` lines give `[[8, 3], [8, 12]]`, `[[1, 4], [2, 5], [3, 6]]` and `[[1, 2], [3, 4], [5, 6]]`, the values the lesson says to expect.
- The four NumPy lines repeat the results with shapes: `Xn @ Wn.T + bn` with shape `(2, 2)`; the `einsum` form `'ik,jk->ij'` plus the bias; `Xn.T` with shape `(3, 2)`; `Xn.reshape(3, 2)` with shape `(3, 2)`.
- The last line is hand step 2 as arithmetic: `12`.

The original text says that the constants `2`, `3` and `6` in the program are "deliberate for this small fixed example". The NumPy matrix-product and transpose forms take their lengths from the input arrays. The reshape still specifies its target shape as `(3, 2)`. NumPy can infer one target length written as `-1`: snippet 030-21 showed that `reshape(3, -1)` infers `6 / 3 = 2`, but the choice of three rows still has to be supplied (primary source 6).

**Common mistake.** Reading a nested comprehension from the left and concluding that the first `for` you meet is the outer loop. In `[[f(i, j) for i in range(2)] for j in range(3)]` the first `for` written, over `i`, is the **inner** loop, and the result has 3 rows of 2. How to notice: take `len` of the result and of its first entry, here 3 and 2, and compare with what you expected. A second slip in the same program: `[[0] * 2] * 2` looks like a 2-by-2 table of zeros and is one row object referred to twice, so that writing to one row changes both. The snippets of this layer build tables with `[[0] * n for _ in range(m)]`, which makes a new row each time. The original text's last paragraph before this section warns about exactly this, and [lesson 033](../04_python/033_collections_mutation_and_copying.md) is the lesson on mutation and copying.

**Why a researcher cares.** Loops and array expressions are two descriptions of one computation, and a careful researcher keeps both. The loop version is the definition: every index is visible and it can be checked by hand. The array version is what runs on real data. A way to trust a new array expression is the one this section used: run both on a tiny input with unequal axis lengths and compare the results entry by entry. The main tutorial reads the Transformer in the same spirit: [The Transformer, line by line 3](../../../tutorial/00_transformer_line_by_line_3_multi_head_attention.md), section 3.9, writes out the shape ledger of a tiny model, with the real tensors, for every line of the attention method.

## Mental model

Treat axes as named slots in an indexed equation. A free index appears in the output, a contracted index is summed, and a broadcast singleton is reused without summing. Shape arithmetic catches many errors, but semantic axis labels and hand examples catch cases where wrong axes happen to have equal lengths.

## Speaking the language

Read `(B,T,D)` as “batch by position by feature.” Say “sum over the feature index,” “keep the batch axis,” “broadcast the feature bias,” “transpose the weight axes,” and “reshape in row-wise order.” Distinguish matrix rank from number of axes, and storage order from mathematical index meaning.

## Translation practice

“Apply the same neuron to every example” becomes `a_i=Σ_k X_ik w_k+b` with i free. “Sum over all examples” instead contracts i. Repair “these matrices can be multiplied because their shapes are equal”: matrix multiplication needs matching inner dimensions; equal nonsquare shapes do not generally suffice.

## Exercises

1. How many entries does shape (4,3,2) contain? Give the allowed zero-based index ranges.
2. For X shape (5,7) and W shape (3,7), find the dense preactivation shape with feature bias shape (3).
3. Under the stated broadcasting convention, combine (2,1,4) and (3,4). Are they compatible?
4. Explain why a length-five per-example offset cannot simply be added to shape (5,7).
5. For A shape (B,M,K) and W shape (K,N), write the output shape and the indexed contraction.
6. Reshape [[1,2],[3,4],[5,6]] to (2,3) in row-wise order, then transpose the original. Compare results.
7. A layer has D=4,H=6 and one scalar output. How many parameters are needed at B=1 and B=100?
8. Why should tests use unequal batch and feature lengths when checking axis semantics?

## Worked solutions

1. Twenty-four entries. Indices range 0–3, 0–2, 0–1 in their respective axes.
2. XWᵀ is (5,3), and adding the shared length-three bias preserves that shape.
3. Align (2,1,4) with (1,3,4); result (2,3,4). Both differing axes involve a singleton.
4. Right alignment pairs five with the final length seven, incompatible. Shape (5,1) makes the intended row-wise reuse explicit.
5. Shape (B,M,N), `C_bij=Σ_k A_bik W_kj`. The batch index remains free and W is shared.
6. Reshape gives [[1,2,3],[4,5,6]]. Transpose gives [[1,3,5],[2,4,6]]. Same shape, different indexed values.
7. `4×6+6+6+1=37` in both cases. Batch size affects activations and work, not the number of shared parameters.
8. Equal lengths can let a mistaken axis alignment run successfully. Unequal lengths often expose the mismatch, while semantically labeled hand calculations verify the intended operation even when shapes match.

## Checkpoint

For a batch of B observations with D features and H hidden neurons, write every forward shape and the full indexed preactivation equation. Identify which indices are summed and which remain. Explain why replacing a transpose with a reshape can pass a shape check while computing the wrong model. Continue with the [Python foundations](../04_python/031_values_names_and_types.md) before implementing general reusable array code.

Complete the [linear-algebra assessment](../../assessments/03_linear_algebra.md) and [linear-algebra project](../../projects/03_linear_algebra/README.md) before treating this stage as a working foundation.

[Previous lesson](029_pca_conditioning_and_numerical_rank.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Ask these of every line of array code, your own or someone else's, before trusting it.

1. What is the shape of each input, and what does each axis **mean**? Write the names: `(B, T, D)`, not `(2, 3, 4)`.
2. What is the index equation? Which indices are on the left (free) and which only on the right (summed)?
3. What shape do I predict for the result, and what does one entry of it mean in words?
4. Is anything being broadcast? Which array is reused, along which axis, and did I intend that?
5. Is any axis reduced? Which one, and is `keepdims` needed for what comes next?
6. Could two axes have the same length here by coincidence? If so, a wrong axis would run without error; test with unequal lengths.
7. Is this a regrouping (reshape) or a re-indexing (transpose)? Would the other one give the same shape?
8. Does the batched result agree with the unbatched one, computed for one example alone?
9. Which numbers are parameters and which are activations? Does any parameter shape contain `B`? (It should not.)
10. What value test, on an input whose entries encode their indices, would expose a wrong axis?

### Where this lives in real systems

- **Attention scores.** [code/transformer.py](../../../code/transformer.py), line 57: `scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)`, with the comment `# (B, H, Tq, Tk)`. A batched contraction over the head-feature axis: "Step by step: contractions", Idea 5.
- **Head split and merge.** The same file, lines 95 to 98 (`_split`: `view` then `transpose(1, 2)`) and line 106 (`transpose(1, 2).contiguous().view(...)`). Reshape and transpose together: "Step by step: reshape regroups, transpose re-indexes", Idea 4.
- **Masks.** The same file, lines 249 to 251: `make_pad_mask` builds `(B, 1, 1, S)`; line 53 says the mask is "broadcastable to (B, H, Tq, Tk)". Broadcasting with deliberate length-one axes.
- **Positional encodings.** The same file, line 240: a buffer of shape `(1, L, D)` added to every sentence of a batch by broadcasting.
- **Dense layers.** The same file, lines 118 and 119: `nn.Linear(d_model, d_ff)` and back. The weight is stored `(out, in)` and applied to the last axis.
- **The walk-through.** [The Transformer, line by line 3](../../../tutorial/00_transformer_line_by_line_3_multi_head_attention.md): section 3.1 for the shape letters, section 3.8 for `_split` one operation at a time, section 3.9 for the full shape ledger of a tiny model (`q` of shape `(1, 2, 4, 2)`, attention weights of shape `(1, 2, 4, 4)`).
- **Einsum in the repository.** [Foundations: linear algebra](../../../tutorial/00_math_foundations_2_linear_algebra.md) writes attention as `'bhtd,bhsd->bhts'`; [code/17_efficient_attention.py](../../../code/17_efficient_attention.py) uses `torch.einsum` with an ellipsis for leading axes.
- **The original paper.** Vaswani and co-authors, "Attention Is All You Need" (primary source 10), is where the scaled dot-product and multi-head attention of those files come from.

### A small investigation

**Question.** The lesson claims that an index equation, a batched matrix product and an `einsum` string are three descriptions of one computation. Is that true for a whole multi-head attention step, with every axis of a different length? And does the shortcut reshape of "Idea 4" change the numbers, or only the layout?

Two terms first. The **softmax** of a list of numbers replaces each number `s_j` by `exp(s_j)` divided by the sum of `exp` over the list: the results are positive and add to 1. (For finite scores, the code subtracts the largest number before taking `exp`; the steps below show why the exact softmax is unchanged and why this prevents exponential overflow.) The **attention output** for a query position is the weighted average of the value vectors, with the softmax of that position's scores as the weights.

**By hand, every step.** For one row of finite real scores `s_j`, let `m = max_j s_j`, its largest score.

1. The exponential rule gives `exp(s_j − m) = exp(s_j)·exp(−m)`.
2. The factor `exp(−m)` is the same for every entry of the row. Distribute it out of the sum: `Σ_k exp(s_k − m) = exp(−m)·Σ_k exp(s_k)`.
3. Divide numerator by denominator: `exp(s_j − m) / Σ_k exp(s_k − m) = [exp(−m)·exp(s_j)] / [exp(−m)·Σ_k exp(s_k)]`.
4. In exact real arithmetic `exp(−m) > 0`, so cancel that nonzero factor. The result is `exp(s_j) / Σ_k exp(s_k)`, the original weight. Say: "subtracting the same number from every score leaves its softmax weight unchanged."
5. Since `s_j − m ≤ 0`, each shifted exponential is at most 1, and at least one is exactly `exp(0) = 1`. The code computes the shifted exponentials directly; it does not form the factor `exp(−m)`, which could overflow or underflow on its own. Floating-point rounding can still change the last digits of the weights.

**Prediction, written before running.** (1) The loop version and the two array versions agree to within rounding: largest difference below `1e-12`. (2) All `B · H · Tq = 2 · 4 · 3 = 24` rows of attention weights sum to 1. (3) The shortcut split gives an output of the same shape as the correct one, with values that differ by more than `0.1` somewhere.

**Method.** `B = 2` sentences, `Tq = 3` query positions, `Tk = 5` key positions, `H = 4` heads of width `Dk = 6`, so `D = H · Dk = 24` features: the five lengths 2, 3, 5, 4 and 6 are all different, so that an exchanged pair of axes changes a shape and cannot pass unnoticed. Queries, keys and values are cut from three different random inputs with a fixed seed: `x_q` of shape `(B, Tq, D)` and `x_k`, `x_v` of shape `(B, Tk, D)`. (Taking `q = k = v` from one input would make every score matrix symmetric, `scores[b, h, i, j] = scores[b, h, j, i]`, and then exchanging the query and key axes would change nothing.) Way 1 writes the three index equations as loops: `scores[b,h,i,j] = Σ_d q[b,h,i,d]·k[b,h,j,d] / √Dk`; the softmax over `j`; `out[b,h,i,d] = Σ_j attn[b,h,i,j]·v[b,h,j,d]`. Way 2 uses `@`. Way 3 uses `einsum`. The shortcut uses reshape in both directions: it splits with `reshape(B, H, T, Dk)` and merges with plain `reshape(B, Tq, D)`, which is the exact inverse of its split. Using its own inverse merge avoids adding a separate merge error. It does not make matching final values proof of a correct split: the attention computation can hide different intermediate arrays.

**Criterion, fixed before running.** The loop and array versions pass this numerical check if both comparison lines print `True` at the `1e-12` threshold. A shortcut difference above `0.1` supports prediction (3) on this input. Equal outputs on one input do not establish that the shortcut is only a different layout; compare the split arrays and their index rules too.

<!-- run:030-25 -->
```python
import math
import numpy as np

B, Tq, Tk, H, Dk = 2, 3, 5, 4, 6             # five different lengths, so that no two axes can be confused
D = H * Dk                                   # 24 features, cut into H = 4 heads of width Dk = 6
rng = np.random.default_rng(30)
x_q = rng.normal(size=(B, Tq, D))            # (batch, query positions, features)
x_k = rng.normal(size=(B, Tk, D))            # (batch, key positions, features)
x_v = rng.normal(size=(B, Tk, D))            # (batch, key positions, features)

def split(a):                                # (B, T, D) -> (B, H, T, Dk), for T = Tq or Tk
    return a.reshape(a.shape[0], a.shape[1], H, Dk).transpose(0, 2, 1, 3)

def softmax_last(s):                         # exponentials divided by their sum, over the last axis
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

q, k, v = split(x_q), split(x_k), split(x_v)

# Way 1: loops over every index, written from the index equations
scores1 = np.zeros((B, H, Tq, Tk))
for b in range(B):
    for h in range(H):
        for i in range(Tq):
            for j in range(Tk):
                scores1[b, h, i, j] = sum(q[b, h, i, d] * k[b, h, j, d] for d in range(Dk)) / math.sqrt(Dk)
attn1 = np.zeros((B, H, Tq, Tk))
for b in range(B):
    for h in range(H):
        for i in range(Tq):
            m = max(scores1[b, h, i])
            e = [math.exp(s - m) for s in scores1[b, h, i]]
            for j in range(Tk):
                attn1[b, h, i, j] = e[j] / sum(e)
out1 = np.zeros((B, H, Tq, Dk))
for b in range(B):
    for h in range(H):
        for i in range(Tq):
            for d in range(Dk):
                out1[b, h, i, d] = sum(attn1[b, h, i, j] * v[b, h, j, d] for j in range(Tk))

# Way 2: batched matrix products
attn2 = softmax_last(q @ np.swapaxes(k, -2, -1) / math.sqrt(Dk))
out2 = attn2 @ v

# Way 3: einsum
attn3 = softmax_last(np.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(Dk))
out3 = np.einsum("bhqk,bhkd->bhqd", attn3, v)

print("shapes: x_q", x_q.shape, " x_k", x_k.shape, " q", q.shape, " k", k.shape)
print("        scores", scores1.shape, " attention", attn2.shape, " out", out2.shape)
print("loops vs matmul, largest difference below 1e-12:", bool(np.abs(out1 - out2).max() < 1e-12))
print("loops vs einsum, largest difference below 1e-12:", bool(np.abs(out1 - out3).max() < 1e-12))
print("every row of attention weights sums to 1 (within 1e-12):", bool(np.abs(attn2.sum(axis=-1) - 1).max() < 1e-12))
print("number of rows checked:", attn2.sum(axis=-1).size)

merged = out2.transpose(0, 2, 1, 3).reshape(B, Tq, D)
print("merged output shape:", merged.shape)

def bad_split(a):                            # the shortcut: reshape straight to (B, H, T, Dk)
    return a.reshape(a.shape[0], H, a.shape[1], Dk)

bq, bk, bv = bad_split(x_q), bad_split(x_k), bad_split(x_v)
bad_attn = softmax_last(bq @ np.swapaxes(bk, -2, -1) / math.sqrt(Dk))
bad_out = (bad_attn @ bv).reshape(B, Tq, D)  # the shortcut's own merge: plain reshape, the exact inverse of bad_split
print("shortcut split and shortcut merge: same output shape:", bad_out.shape == merged.shape,
      "  differs from the correct output by more than 0.1 somewhere:", bool(np.abs(bad_out - merged).max() > 0.1))
```
<!-- out:030-25 -->
```text
shapes: x_q (2, 3, 24)  x_k (2, 5, 24)  q (2, 4, 3, 6)  k (2, 4, 5, 6)
        scores (2, 4, 3, 5)  attention (2, 4, 3, 5)  out (2, 4, 3, 6)
loops vs matmul, largest difference below 1e-12: True
loops vs einsum, largest difference below 1e-12: True
every row of attention weights sums to 1 (within 1e-12): True
number of rows checked: 24
merged output shape: (2, 3, 24)
shortcut split and shortcut merge: same output shape: True   differs from the correct output by more than 0.1 somewhere: True
```

**Real result.** The printed shapes are the ledger: `x_q (2, 3, 24)`, `x_k (2, 5, 24)`, `q (2, 4, 3, 6) = (B, H, Tq, Dk)`, `k (2, 4, 5, 6) = (B, H, Tk, Dk)`, scores and attention `(2, 4, 3, 5) = (B, H, Tq, Tk)`, output `(2, 4, 3, 6) = (B, H, Tq, Dk)`, merged `(2, 3, 24) = (B, Tq, D)`. Every length appears in one place only, so each shape can be read back to its axis names. Loops against matmul and loops against einsum: both `True`. All 24 rows of weights sum to 1. The shortcut, split and merged with reshape alone, gives the same output shape and an output that differs from the correct one by more than `0.1` somewhere. All three predictions held.

Two lines of the snippet are new compared with the earlier ones. `split(a)` reads the batch and position lengths from `a.shape[0]` and `a.shape[1]`, so that the same function splits `x_q` (3 positions) and `x_k` (5 positions). `bad_split(a)` is the shortcut of "Idea 4", written the same way.

**What would change my mind.** A difference above `1e-12` between the loop and array versions would fail this numerical check. I would compare intermediate values and consider rounding and value scale before concluding that an index equation is wrong. Equal shortcut outputs on this input would leave the test inconclusive: if all value vectors were zero, both outputs would be zero even with different query splits. Snippet 030-23 already exposes the split error directly with index-encoded values. One caution about what was not shown: the test used one random input and one set of lengths. It does not show that the two array forms are equally fast or use equal memory; that question is not about shapes and this lesson does not measure it.

### Say it in one minute

Say this aloud, from memory, in under a minute.

"An array has axes, and its shape lists their lengths in order. The shape does not say what the axes mean, so I name them: batch, position, feature. An elementwise operation pairs equal indices and keeps the shape. A reduction sums over one axis and removes it. Broadcasting lines shapes up from the right and reuses any axis of length one; it never sums, and it can run silently on the wrong axis when two lengths happen to be equal. A contraction multiplies along a shared index and sums it away: in the matrix product the inner lengths must match and disappear. An einsum string is the index equation in letters: letters after the arrow are kept, the others are summed. A dense layer replaces the last axis D by H, and its parameters have no batch axis. Reshape keeps the reading order and regroups; transpose permutes the axes; they can give the same shape and different values. Attention uses all of these: reshape and transpose to split heads, a contraction for the scores, a broadcast mask, a softmax over the last axis."

## More practice, fully worked

Work each problem on paper before reading its solution. Predict every shape before you look at any output.

### Problem 1 (by hand): sixteen shapes

`X` has shape `(5, 7)`, `W` has shape `(3, 7)`, `b` has shape `(3,)`, `T` has shape `(2, 3, 4)` and `c` has shape `(5,)`. Predict the shape of each expression, or "error": (1) `X @ W.T`; (2) `X @ W.T + b`; (3) `X.sum(axis=0)`; (4) `X.mean(axis=1, keepdims=True)`; (5) `X + c[:, None]`; (6) `T[:, 0]`; (7) `T[:, 0:1]`; (8) `T + np.zeros((3, 1))`; (9) `np.zeros((2, 1, 4)) + np.zeros((3, 4))`; (10) `np.swapaxes(T, 1, 2)`; (11) `T @ np.swapaxes(T, 1, 2)`; (12) `T.reshape(6, -1)`; (13) `np.einsum('bik,bjk->bij', T, T)`; (14) `np.einsum('bik->k', T)`; (15) `X + c`; (16) `X @ W`.

**Solution.**

1. `W.T` is `(7, 3)`. `(5, 7)` with `(7, 3)`: inner 7 and 7 match. `(5, 3)`.
2. `(5, 3)` with `(3,)` → `(1, 3)`. `(5, 3)`.
3. Axis 0 (length 5) is removed. `(7,)`.
4. Axis 1 is reduced and kept with length 1. `(5, 1)`.
5. `c[:, None]` is `(5, 1)`. `(5, 7)` with `(5, 1)`: 7 with 1 → 7; 5 with 5. `(5, 7)`.
6. An integer on axis 1 removes it. `(2, 4)`.
7. A slice of one position keeps the axis with length 1. `(2, 1, 4)`.
8. `(2, 3, 4)` with `(3, 1)` → `(1, 3, 1)`. `(2, 3, 4)`.
9. `(2, 1, 4)` with `(3, 4)` → `(1, 3, 4)`. 4 with 4; 1 with 3 → 3; 2 with 1 → 2. `(2, 3, 4)`. (This is the original lesson's exercise 3.)
10. Axes 1 and 2 exchanged. `(2, 4, 3)`.
11. `(2, 3, 4)` with `(2, 4, 3)`: leading 2 and 2 carried; `(3, 4)` with `(4, 3)` → `(3, 3)`. `(2, 3, 3)`.
12. 24 entries; `24 / 6 = 4`. `(6, 4)`.
13. Letters: `b = 2`, `i = 3`, `k = 4`, `j = 3` (from the second operand's second axis). Output `bij`. `(2, 3, 3)`. It is the same computation as (11).
14. Output `k` only; `b` and `i` are summed. `(4,)`.
15. `(5, 7)` with `(5,)` → `(1, 5)`: 7 with 5. Error. (The original lesson's exercise 4.)
16. `(5, 7)` with `(3, 7)`: inner 7 and 3. Error.

The check, by running all sixteen:

<!-- run:030-26 -->
```python
import numpy as np

X = np.zeros((5, 7))            # (B, D)
W = np.zeros((3, 7))            # (H, D)
b = np.zeros(3)                 # (H,)
T = np.zeros((2, 3, 4))
c = np.zeros(5)

cases = [
    ("X @ W.T",                      (5, 3),    lambda: X @ W.T),
    ("X @ W.T + b",                  (5, 3),    lambda: X @ W.T + b),
    ("X.sum(axis=0)",                (7,),      lambda: X.sum(axis=0)),
    ("X.mean(axis=1, keepdims=True)", (5, 1),   lambda: X.mean(axis=1, keepdims=True)),
    ("X + c[:, None]",               (5, 7),    lambda: X + c[:, None]),
    ("T[:, 0]",                      (2, 4),    lambda: T[:, 0]),
    ("T[:, 0:1]",                    (2, 1, 4), lambda: T[:, 0:1]),
    ("T + np.zeros((3, 1))",         (2, 3, 4), lambda: T + np.zeros((3, 1))),
    ("np.zeros((2, 1, 4)) + np.zeros((3, 4))", (2, 3, 4), lambda: np.zeros((2, 1, 4)) + np.zeros((3, 4))),
    ("np.swapaxes(T, 1, 2)",         (2, 4, 3), lambda: np.swapaxes(T, 1, 2)),
    ("T @ np.swapaxes(T, 1, 2)",     (2, 3, 3), lambda: T @ np.swapaxes(T, 1, 2)),
    ("T.reshape(6, -1)",             (6, 4),    lambda: T.reshape(6, -1)),
    ("np.einsum('bik,bjk->bij', T, T)", (2, 3, 3), lambda: np.einsum("bik,bjk->bij", T, T)),
    ("np.einsum('bik->k', T)",       (4,),      lambda: np.einsum("bik->k", T)),
    ("X + c",                        "error",   lambda: X + c),
    ("X @ W",                        "error",   lambda: X @ W),
]
right = 0
for text, predicted, run in cases:
    try:
        actual = run().shape
    except ValueError as e:
        actual = "error"
    right += predicted == actual
    print(f"{text:<40} predicted {str(predicted):<10} actual {str(actual):<10} {'ok' if predicted == actual else 'DIFFERENT'}")
print("predictions that matched:", right, "of", len(cases))
```
<!-- out:030-26 -->
```text
X @ W.T                                  predicted (5, 3)     actual (5, 3)     ok
X @ W.T + b                              predicted (5, 3)     actual (5, 3)     ok
X.sum(axis=0)                            predicted (7,)       actual (7,)       ok
X.mean(axis=1, keepdims=True)            predicted (5, 1)     actual (5, 1)     ok
X + c[:, None]                           predicted (5, 7)     actual (5, 7)     ok
T[:, 0]                                  predicted (2, 4)     actual (2, 4)     ok
T[:, 0:1]                                predicted (2, 1, 4)  actual (2, 1, 4)  ok
T + np.zeros((3, 1))                     predicted (2, 3, 4)  actual (2, 3, 4)  ok
np.zeros((2, 1, 4)) + np.zeros((3, 4))   predicted (2, 3, 4)  actual (2, 3, 4)  ok
np.swapaxes(T, 1, 2)                     predicted (2, 4, 3)  actual (2, 4, 3)  ok
T @ np.swapaxes(T, 1, 2)                 predicted (2, 3, 3)  actual (2, 3, 3)  ok
T.reshape(6, -1)                         predicted (6, 4)     actual (6, 4)     ok
np.einsum('bik,bjk->bij', T, T)          predicted (2, 3, 3)  actual (2, 3, 3)  ok
np.einsum('bik->k', T)                   predicted (4,)       actual (4,)       ok
X + c                                    predicted error      actual error      ok
X @ W                                    predicted error      actual error      ok
predictions that matched: 16 of 16
```

Each `lambda:` wraps an expression so that it is evaluated inside the `try`, where a `ValueError` can be caught and recorded as "error". All sixteen predictions match.

### Problem 2 (by hand): a table built by broadcasting, then reduced and contracted

`r = [[1], [2]]` has shape `(2, 1)` and `s = [[10, 20, 30]]` has shape `(1, 3)`. (a) Find the shape and every entry of `G = r + s`. (b) Sum `G` over axis 0, over axis 1, and over both. (c) With `w = (1, 0, −1)`, find `G @ w` and its shape.

**Solution.**

(a) Shapes `(2, 1)` and `(1, 3)`: last pair 1 with 3 → 3; first pair 2 with 1 → 2. Result `(2, 3)`; both arrays are stretched. Index rule: `G_ij = r_i0 + s_0j`. Row 0: `1 + 10, 1 + 20, 1 + 30 = 11, 21, 31`. Row 1: `2 + 10, 2 + 20, 2 + 30 = 12, 22, 32`.

(b) Over axis 0 (the two rows are added; shape `(3,)`): `11 + 12 = 23`, `21 + 22 = 43`, `31 + 32 = 63`. Over axis 1 (shape `(2,)`): `11 + 21 + 31 = 63`, `12 + 22 + 32 = 66`. Over both: `63 + 66 = 129`. Check by a different route: each `r` value appears 3 times and each `s` value 2 times, so the total is `3·(1 + 2) + 2·(10 + 20 + 30) = 9 + 120 = 129`.

(c) `(2, 3)` with `(3,)`: the last axis of `G` is contracted with `w`. Shape `(2,)`. Entry 0: `11·1 + 21·0 + 31·(−1) = 11 − 31 = −20`. Entry 1: `12 − 32 = −20`. The two entries are equal because the rows of `G` differ by a constant (1 in every column) and the entries of `w` add to 0.

<!-- run:030-27 -->
```python
import numpy as np

r = np.array([[1], [2]])                  # shape (2, 1)
s = np.array([[10, 20, 30]])              # shape (1, 3)

table = [[int(r[i][0] + s[0][j]) for j in range(3)] for i in range(2)]
print("loops        :", table)
G = r + s
print("r + s        :", G.tolist(), " shape", G.shape)
print("einsum cannot add; the product table 'ix,xj->ij' is", np.einsum("ix,xj->ij", r, s).tolist())

print("sum over axis 0:", G.sum(axis=0).tolist(), " shape", G.sum(axis=0).shape)
print("sum over axis 1:", G.sum(axis=1).tolist(), " shape", G.sum(axis=1).shape)
print("total:", G.sum(), "  check 3*(1+2) + 2*(10+20+30) =", 3 * (1 + 2) + 2 * (10 + 20 + 30))

w = np.array([1, 0, -1])                  # shape (3,)
print("G @ w:", (G @ w).tolist(), " shape", (G @ w).shape, "  einsum 'ij,j->i':", np.einsum("ij,j->i", G, w).tolist())
```
<!-- out:030-27 -->
```text
loops        : [[11, 21, 31], [12, 22, 32]]
r + s        : [[11, 21, 31], [12, 22, 32]]  shape (2, 3)
einsum cannot add; the product table 'ix,xj->ij' is [[10, 20, 30], [20, 40, 60]]
sum over axis 0: [23, 43, 63]  shape (3,)
sum over axis 1: [63, 66]  shape (2,)
total: 129   check 3*(1+2) + 2*(10+20+30) = 129
G @ w: [-20, -20]  shape (2,)   einsum 'ij,j->i': [-20, -20]
```

The third printed line is a reminder of what `einsum` is: it multiplies and sums. It has no way to add two operands; the string `'ix,xj->ij'` on these arrays gives the table of **products** `r_i · s_j`, `[[10, 20, 30], [20, 40, 60]]`, not the table of sums.

### Problem 3 (find and repair): a padding mask on the wrong axis

Attention scores have shape `(B, H, Tq, Tk) = (3, 2, 3, 4)`. A table `keep` of shape `(B, Tk) = (3, 4)` says, for each sentence, which key positions are real tokens (`True`) and which are padding (`False`): sentence 0 has no padding, sentence 1 has its last position padded, sentence 2 its last two. A colleague writes `np.where(keep, scores, -np.inf)` to block the padded keys. (`np.where(condition, a, b)` takes `a` where the condition is true and `b` elsewhere, with all three broadcast together; `-np.inf` is negative infinity, which the softmax turns into a weight of exactly 0, provided at least one score in the same row is finite. If every score of a row is `-np.inf`, the softmax computes `(-inf) - (-inf)`, which gives `nan` ("not a number", the floating-point value used here for an undefined subtraction; primary source 13), and the whole row of weights becomes `nan` (the last line of snippet 030-28 below shows it); [code/transformer.py](../../../code/transformer.py), lines 61 to 63, uses the most negative finite number instead of `-inf` for that reason. Here every sentence has at least one real token, so no row is fully blocked.) The line runs. Find the error from the shapes, say what was computed, and repair it.

**Solution.**

1. Apply the broadcasting rule to `(3, 4)` against `(3, 2, 3, 4)`. Pad on the left: `(1, 1, 3, 4)`.
2. Compare: 4 with 4 (equal); 3 with 3 (equal); 1 with 2; 1 with 3. Compatible. No error.
3. But which axis did the 3 of `keep` meet? The third axis of the scores: `Tq`, the query position. `keep`'s first axis means "sentence" and it was matched with "query position". It ran only because `B = Tq = 3`.
4. What was computed: for **every** sentence, query position 0 sees all keys, query position 1 has the last key blocked, query position 2 the last two. The padding pattern of sentence `i` was applied to query row `i` of all sentences.
5. Repair: put the sentence axis first and give the mask length-one axes for heads and queries: `keep[:, None, None, :]`, shape `(B, 1, 1, Tk) = (3, 1, 1, 4)`. Now `3` meets `B`, the two 1s are stretched over `H` and `Tq`, and `4` meets `Tk`.
6. Check by counting: sentence `n` should have `H · Tq · (number of padded keys)` blocked scores: `2·3·0 = 0`, `2·3·1 = 6`, `2·3·2 = 12`.

<!-- run:030-28 -->
```python
import numpy as np

B, H, Tq, Tk = 3, 2, 3, 4                              # B equals Tq on purpose
scores = np.zeros((B, H, Tq, Tk))
keep = np.array([[True, True, True, True],             # sentence 0: four real tokens
                 [True, True, True, False],            # sentence 1: last key position is padding
                 [True, True, False, False]])          # sentence 2: last two are padding
print("scores", scores.shape, "  keep", keep.shape)

wrong = np.where(keep, scores, -np.inf)                # (B, Tk) lines up with (Tq, Tk): no error
print("wrong mask result shape:", wrong.shape)
print("sentence 0, head 0 (should have nothing blocked):")
print(wrong[0, 0])

mask = keep[:, None, None, :]                          # (B, 1, 1, Tk)
right = np.where(mask, scores, -np.inf)
print("repaired mask shape:", mask.shape, "-> result", right.shape)
print("sentence 0, head 0:")
print(right[0, 0])
print("sentence 2, head 1:")
print(right[2, 1])
blocked = np.isinf(right)
print("blocked entries per sentence:", blocked.sum(axis=(1, 2, 3)).tolist(), " expected H*Tq*(padding count) =", [H * Tq * n for n in (0, 1, 2)])

row = np.array([-np.inf, -np.inf])                     # a row in which every key is blocked
with np.errstate(invalid="ignore"):                    # silence NumPy's warning about inf - inf
    e = np.exp(row - row.max())
    print("softmax of a fully blocked row:", (e / e.sum()).tolist())
```
<!-- out:030-28 -->
```text
scores (3, 2, 3, 4)   keep (3, 4)
wrong mask result shape: (3, 2, 3, 4)
sentence 0, head 0 (should have nothing blocked):
[[  0.   0.   0.   0.]
 [  0.   0.   0. -inf]
 [  0.   0. -inf -inf]]
repaired mask shape: (3, 1, 1, 4) -> result (3, 2, 3, 4)
sentence 0, head 0:
[[0. 0. 0. 0.]
 [0. 0. 0. 0.]
 [0. 0. 0. 0.]]
sentence 2, head 1:
[[  0.   0. -inf -inf]
 [  0.   0. -inf -inf]
 [  0.   0. -inf -inf]]
blocked entries per sentence: [0, 6, 12]  expected H*Tq*(padding count) = [0, 6, 12]
softmax of a fully blocked row: [nan, nan]
```

Two calls in the two lines that count the blocked entries are new. `np.isinf(right)` is an array of the same shape holding `True` where an entry is infinite (here: every blocked score) and `False` elsewhere; summed, `True` counts as 1 and `False` as 0. `.sum(axis=(1, 2, 3))` sums over axes 1, 2 and 3 at once (heads, queries, keys), so only axis 0 is left: one count per sentence, shape `(3,)`. A tuple of axes removes every axis it names, by the same rule as a single axis. The last block applies the softmax steps to a row whose two scores are both `-np.inf`: `row.max()` is `-inf`, `row - row.max()` is `nan` in both places, and the printed weights are `[nan, nan]`, not zeros. `np.errstate(invalid="ignore")` only stops NumPy from printing a warning about that subtraction.

The wrong version prints sentence 0, which has no padding, with three blocked entries arranged in a staircase: the fingerprint of a mask laid along the query axis. The repaired version prints no blocked entry for sentence 0, whole blocked columns for sentence 2, and the counts `[0, 6, 12]`. This shape, `(B, 1, 1, S)`, is the one that `make_pad_mask` builds in [code/transformer.py](../../../code/transformer.py), lines 249 to 251.

### Problem 4 (explain aloud): the checkpoint question

The checkpoint asks: "Explain why replacing a transpose with a reshape can pass a shape check while computing the wrong model." Explain it aloud, in about six sentences, to someone who knows what an array is and nothing else. Then compare with the model answer.

**Model answer.** "A shape only lists how many positions there are along each axis. Reshape and transpose can both produce a given shape, because both keep the number of entries. But they place the entries differently. Reshape reads the entries in row-wise order and cuts that list into new groups, so neighbours in the list stay neighbours. Transpose moves the entry at index i, j to index j, i, so each old row becomes a column. Take the two-by-three table with rows one-two-three and four-five-six: reshaping to three-by-two gives rows one-two, three-four, five-six; transposing gives one-four, two-five, three-six. A program that checks only the shape sees three-by-two both times. In a model, the axes have meanings such as example and feature; after the wrong operation a row that should hold one example's values holds a mixture of two examples, every later line runs, and the output is a number with the right shape and the wrong meaning."

A good answer contains four things: shape counts positions only; both operations preserve the count; the concrete example with different values; and the consequence that the code keeps running.

### Problem 5 (coding): predict the shape of a batched matrix product

Write `matmul_shape(a, b)` that takes two shapes, each with at least two axes, and returns the shape of `A @ B`, or raises `ValueError`. Use the rule from "Step by step: contractions", Idea 2: the last two axes follow the matrix-product rule and the leading axes are broadcast. Test it against NumPy on at least seven pairs, including pairs that must fail.

**Solution.** The function needs the broadcasting rule for the leading axes, so the first function below repeats `broadcast_shape` from snippet 030-08 in a shorter form.

<!-- run:030-29 -->
```python
import numpy as np

def broadcast_shape(a, b):
    a, b = list(a), list(b)
    while len(a) < len(b):
        a.insert(0, 1)
    while len(b) < len(a):
        b.insert(0, 1)
    out = []
    for p, q in zip(a, b):
        if p == q or q == 1:
            out.append(p)
        elif p == 1:
            out.append(q)
        else:
            raise ValueError(f"cannot broadcast lengths {p} and {q}")
    return tuple(out)

def matmul_shape(a, b):
    """Shape of A @ B for arrays with at least two axes each, from the shapes alone."""
    if len(a) < 2 or len(b) < 2:
        raise ValueError("this predictor needs at least two axes in each shape")
    if a[-1] != b[-2]:
        raise ValueError(f"inner lengths differ: {a[-1]} and {b[-2]}")
    return broadcast_shape(a[:-2], b[:-2]) + (a[-2], b[-1])

tests = [((2, 3), (3, 4)), ((5, 2, 3), (5, 3, 4)), ((5, 2, 3), (3, 4)), ((2, 2, 3, 5), (2, 2, 5, 4)),
         ((7, 1, 2, 3), (6, 3, 2)), ((2, 3), (2, 3)), ((5, 2, 3), (4, 3, 4))]
for a, b in tests:
    try:
        predicted = matmul_shape(a, b)
    except ValueError as e:
        predicted = "ValueError"
    try:
        actual = (np.zeros(a) @ np.zeros(b)).shape
    except ValueError as e:
        actual = "ValueError"
    print(f"{str(a):<13} @ {str(b):<13} predicted {str(predicted):<13} NumPy {str(actual):<13} agree: {predicted == actual}")
```
<!-- out:030-29 -->
```text
(2, 3)        @ (3, 4)        predicted (2, 4)        NumPy (2, 4)        agree: True
(5, 2, 3)     @ (5, 3, 4)     predicted (5, 2, 4)     NumPy (5, 2, 4)     agree: True
(5, 2, 3)     @ (3, 4)        predicted (5, 2, 4)     NumPy (5, 2, 4)     agree: True
(2, 2, 3, 5)  @ (2, 2, 5, 4)  predicted (2, 2, 3, 4)  NumPy (2, 2, 3, 4)  agree: True
(7, 1, 2, 3)  @ (6, 3, 2)     predicted (7, 6, 2, 2)  NumPy (7, 6, 2, 2)  agree: True
(2, 3)        @ (2, 3)        predicted ValueError    NumPy ValueError    agree: True
(5, 2, 3)     @ (4, 3, 4)     predicted ValueError    NumPy ValueError    agree: True
```

- `a[-1] != b[-2]` compares the last length of the first shape with the second-to-last of the second: the inner lengths.
- `a[:-2]` is the shape without its last two entries: the leading axes. `broadcast_shape(a[:-2], b[:-2])` combines them. For two-axis inputs both are the empty tuple and the result is the empty tuple.
- `+ (a[-2], b[-1])` appends the outer lengths. (For tuples, `+` joins them end to end.)
- Row 4 is the attention score shape, `(2, 2, 3, 5) @ (2, 2, 5, 4) -> (2, 2, 3, 4)`. Row 5 has leading axes `(7, 1)` and `(6,)`, which broadcast to `(7, 6)`. Row 6 fails on the inner lengths. Row 7 has matching inner lengths and leading axes 5 and 4, which cannot be broadcast. The predictor and NumPy agree on all seven.

### Problem 6 (ML connection): the shape ledger of one attention layer

A tiny model has `B = 1` sentence of `T = 4` positions, width `D = 4`, and `H = 2` heads, so `Dk = 2`. The last position is padding. Write the shape, with axis names, after each of these steps: the input `x`; a dense layer `x @ W_q.T` with `W_q` of shape `(D, D)`; the reshape to split the last axis; the transpose that moves the head axis; `k` with its last two axes swapped; the scores; the mask; the attention weights; `attention @ v`; the transpose back; the final reshape. How many scores does one head hold, and how many are there in total?

**Solution.**

1. `x`: `(1, 4, 4) = (B, T, D)`.
2. Dense layer on the last axis, `D → D`: `(1, 4, 4)`.
3. Reshape `D` into `(H, Dk)`: `(1, 4, 2, 2) = (B, T, H, Dk)`.
4. Transpose axes 1 and 2: `(1, 2, 4, 2) = (B, H, T, Dk)`. This is `q`; in self-attention `k` and `v` have the same shape.
5. `k` swapped: `(1, 2, 2, 4) = (B, H, Dk, T)`.
6. Scores: `(4, 2)` with `(2, 4)` on the last two axes → `(4, 4)`; leading `(1, 2)` carried: `(1, 2, 4, 4) = (B, H, Tq, Tk)`.
7. Mask: from `(B, T) = (1, 4)` to `(1, 1, 1, 4) = (B, 1, 1, Tk)`. Broadcast against the scores: `(1, 2, 4, 4)`.
8. Attention weights: softmax over the last axis keeps the shape: `(1, 2, 4, 4)`.
9. `attention @ v`: `(4, 4)` with `(4, 2)` → `(4, 2)`: `(1, 2, 4, 2) = (B, H, Tq, Dk)`.
10. Transpose back: `(1, 4, 2, 2) = (B, T, H, Dk)`.
11. Reshape: `(1, 4, 4) = (B, T, D)`. The layer returns the shape it was given.

One head holds `T · T = 16` scores; in total `B · H · T · T = 1 · 2 · 16 = 32`.

<!-- run:030-30 -->
```python
import math
import numpy as np

B, T, D, H = 1, 4, 4, 2                         # the tiny model of the main tutorial, part 3
Dk = D // H
rng = np.random.default_rng(3)
ledger = []

x = rng.normal(size=(B, T, D));                         ledger.append(("x", x.shape, "(B, T, D)"))
W_q = rng.normal(size=(D, D))                           # a dense layer's weight, stored (out, in)
proj = x @ W_q.T;                                       ledger.append(("x @ W_q.T", proj.shape, "(B, T, D)"))
step = proj.reshape(B, T, H, Dk);                       ledger.append(("reshape", step.shape, "(B, T, H, Dk)"))
q = step.transpose(0, 2, 1, 3);                         ledger.append(("transpose", q.shape, "(B, H, T, Dk)"))
k = v = q
k_t = np.swapaxes(k, -2, -1);                           ledger.append(("k swapped", k_t.shape, "(B, H, Dk, T)"))
scores = q @ k_t / math.sqrt(Dk);                       ledger.append(("scores", scores.shape, "(B, H, Tq, Tk)"))
keep = np.array([[True, True, True, False]])            # (B, T): the last token is padding
mask = keep[:, None, None, :];                          ledger.append(("mask", mask.shape, "(B, 1, 1, Tk)"))
scores = np.where(mask, scores, -np.inf);               ledger.append(("masked scores", scores.shape, "(B, H, Tq, Tk)"))
e = np.exp(scores - scores.max(axis=-1, keepdims=True))
attn = e / e.sum(axis=-1, keepdims=True);               ledger.append(("attention", attn.shape, "(B, H, Tq, Tk)"))
out = attn @ v;                                         ledger.append(("attention @ v", out.shape, "(B, H, Tq, Dk)"))
back = out.transpose(0, 2, 1, 3);                       ledger.append(("transpose back", back.shape, "(B, T, H, Dk)"))
merged = back.reshape(B, T, H * Dk);                    ledger.append(("reshape back", merged.shape, "(B, T, D)"))

for name, shape, meaning in ledger:
    print(f"{name:<15} {str(shape):<13} {meaning}")
print("weights on the padded key position are all zero:", bool((attn[..., -1] == 0).all()))
print("each row of weights sums to 1 (within 1e-12):", bool(np.abs(attn.sum(axis=-1) - 1).max() < 1e-12))
print("scores per head: T*T =", T * T, "  total scores: B*H*T*T =", B * H * T * T)
```
<!-- out:030-30 -->
```text
x               (1, 4, 4)     (B, T, D)
x @ W_q.T       (1, 4, 4)     (B, T, D)
reshape         (1, 4, 2, 2)  (B, T, H, Dk)
transpose       (1, 2, 4, 2)  (B, H, T, Dk)
k swapped       (1, 2, 2, 4)  (B, H, Dk, T)
scores          (1, 2, 4, 4)  (B, H, Tq, Tk)
mask            (1, 1, 1, 4)  (B, 1, 1, Tk)
masked scores   (1, 2, 4, 4)  (B, H, Tq, Tk)
attention       (1, 2, 4, 4)  (B, H, Tq, Tk)
attention @ v   (1, 2, 4, 2)  (B, H, Tq, Dk)
transpose back  (1, 4, 2, 2)  (B, T, H, Dk)
reshape back    (1, 4, 4)     (B, T, D)
weights on the padded key position are all zero: True
each row of weights sums to 1 (within 1e-12): True
scores per head: T*T = 16   total scores: B*H*T*T = 32
```

- Each line of the program computes one step and appends its name, shape and meaning to `ledger`; the loop at the end prints the table. (Two statements on one line are separated by a semicolon here, to keep each step beside its ledger entry.)
- The printed ledger matches the eleven hand steps. It also matches the ledger of the tiny model in [The Transformer, line by line 3, section 3.9](../../../tutorial/00_transformer_line_by_line_3_multi_head_attention.md): `q (1, 2, 4, 2) = (B, H, Tq, Dk)`, attention `(1, 2, 4, 4) = (B, H, Tq, Tk)`, mask `(1, 1, 1, 4)`.
- `attn[..., -1]` uses an ellipsis, `...`, which stands for "all the axes in front": it selects the last key position for every batch item, head and query. All of those weights are exactly 0: the padded position receives no attention.
- The numbers here are random; only the shapes and the two properties in the last lines are the point. The real layer has separate dense layers for queries, keys and values and one more after the merge.

### Problem 7 (by hand, then einsum): five strings

`M = [[1, 2], [3, 4]]`. `x = [[1, 0], [1, 1], [2, −1]]` and `y = [[1, 1], [0, 2], [1, −1]]` both have shape `(B, 2)` with `B = 3`. For each string give the index equation, the output shape and the values: (a) `'ii->'` on `M`; (b) `'ij->j'` on `M`; (c) `'bi,bj->bij'` on `x, y` (values for example 2 only); (d) `'bi,ij,bj->b'` on `x, M, y`; (e) `'bi,bi->b'` and `'bi,bi->'` on `x, y`.

**Solution.**

(a) The letter `i` is used twice on one operand and is absent from the output: `Σ_i M_ii`, the sum of the diagonal, called the trace. Shape `()`. `1 + 4 = 5`.

(b) `r_j = Σ_i M_ij`: the sum over axis 0. Shape `(2,)`. `1 + 3 = 4`, `2 + 4 = 6`.

(c) `C_bij = x_bi y_bj`: nothing is summed; one outer product per example. Shape `(3, 2, 2)`. Example 2: `x = (2, −1)`, `y = (1, −1)`: `[[2·1, 2·(−1)], [(−1)·1, (−1)·(−1)]] = [[2, −2], [−1, 1]]`.

(d) `r_b = Σ_i Σ_j x_bi M_ij y_bj`: for each example, the number `xᵀ M y`. Shape `(3,)`. Three operands are allowed: the entry rule multiplies one entry from each.
- `b = 0`: `x = (1, 0)`, so `xᵀM` is row 0 of `M`, `(1, 2)`. With `y = (1, 1)`: `1 + 2 = 3`.
- `b = 1`: `x = (1, 1)`, `xᵀM = (1 + 3, 2 + 4) = (4, 6)`. With `y = (0, 2)`: `0 + 12 = 12`.
- `b = 2`: `x = (2, −1)`, `xᵀM = (2 − 3, 4 − 4) = (−1, 0)`. With `y = (1, −1)`: `−1 + 0 = −1`.

(e) `'bi,bi->b'`: `r_b = Σ_i x_bi y_bi`, one dot product per example, shape `(3,)`: `1·1 + 0·1 = 1`; `1·0 + 1·2 = 2`; `2·1 + (−1)·(−1) = 3`. `'bi,bi->'`: `b` is summed too, shape `()`: `1 + 2 + 3 = 6`.

<!-- run:030-31 -->
```python
import numpy as np

M = np.array([[1, 2], [3, 4]])
x = np.array([[1, 0], [1, 1], [2, -1]])            # (B, 2) with B = 3
y = np.array([[1, 1], [0, 2], [1, -1]])            # (B, 2)

trace = int(sum(M[i][i] for i in range(2)))
print("(a) trace 'ii->'            loops:", trace, " einsum:", np.einsum("ii->", M), " shape", np.einsum("ii->", M).shape)

col = [int(sum(M[i][j] for i in range(2))) for j in range(2)]
print("(b) column sums 'ij->j'     loops:", col, " einsum:", np.einsum("ij->j", M).tolist())

outer = [[[x[b][i] * y[b][j] for j in range(2)] for i in range(2)] for b in range(3)]
print("(c) batched outer 'bi,bj->bij' shape:", np.einsum("bi,bj->bij", x, y).shape,
      " equals loops:", np.array_equal(np.array(outer), np.einsum("bi,bj->bij", x, y)))
print("    example 2:", np.einsum("bi,bj->bij", x, y)[2].tolist())

bil = [int(sum(x[b][i] * M[i][j] * y[b][j] for i in range(2) for j in range(2))) for b in range(3)]
print("(d) bilinear 'bi,ij,bj->b'  loops:", bil, " einsum:", np.einsum("bi,ij,bj->b", x, M, y).tolist())

print("(e) 'bi,bi->b' (one dot product per example):", np.einsum("bi,bi->b", x, y).tolist(),
      " and 'bi,bi->' (everything summed):", np.einsum("bi,bi->", x, y))
```
<!-- out:030-31 -->
```text
(a) trace 'ii->'            loops: 5  einsum: 5  shape ()
(b) column sums 'ij->j'     loops: [4, 6]  einsum: [4, 6]
(c) batched outer 'bi,bj->bij' shape: (3, 2, 2)  equals loops: True
    example 2: [[2, -2], [-1, 1]]
(d) bilinear 'bi,ij,bj->b'  loops: [3, 12, -1]  einsum: [3, 12, -1]
(e) 'bi,bi->b' (one dot product per example): [1, 2, 3]  and 'bi,bi->' (everything summed): 6
```

Every value matches the hand calculation. Part (e) is the dropped-letter lesson once more: one missing `b` after the arrow turns three per-example numbers into one number for the whole batch.

## Notebook

The companion notebook is [pq030_tensors_shapes_and_contractions.ipynb](../../../notebooks/prereq_steps/pq030_tensors_shapes_and_contractions.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the shape of the stacked-grid array, the pairs of shapes given to the broadcasting rule, the `einsum` string and its operand shapes, the row and column highlighted in the contraction picture, and the numbers of positions, heads and features in the head split. The figures are drawn live in the notebook, and it ends with five "Try it" tasks whose worked answers run.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page. The index equations of this lesson are derived in the lesson itself and checked by loops; the sources below support the statements about library behaviour and give places to read further.

**Primary sources**

1. NumPy Developers, "NumPy: the absolute basics for beginners", NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/absolute_beginners.html>, accessed 2026-12-08. States that `ndarray.ndim` "will tell you the number of axes, or dimensions, of the array", that `ndarray.size` "will tell you the total number of elements of the array" and is "the product of the elements of the array's shape", and that `ndarray.shape` is "a tuple of integers that indicate the number of elements stored along each dimension". Used in "Step by step: axes, shape, number of entries and indexing".
2. NumPy Developers, "`numpy.sum`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.sum.html>, accessed 2026-12-08. States that it returns "An array with the same shape as a, with the specified axis removed" and that with `keepdims` "the axes which are reduced are left in the result as dimensions with size one. With this option, the result will broadcast correctly against the input array." Used for reductions and for the `keepdims` repair.
3. NumPy Developers, "Broadcasting", NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/basics.broadcasting.html>, accessed 2026-12-08. States the rule ("It starts with the trailing (i.e. rightmost) dimension and works its way left. Two dimensions are compatible when they are equal, or one of them is 1."), that missing dimensions are assumed to have size one, the error "operands could not be broadcast together", and that "the stretching analogy is only conceptual". Used in "Step by step: the broadcasting rule".
4. NumPy Developers, "`numpy.matmul`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.matmul.html>, accessed 2026-12-08. States that an argument with more than two axes "is treated as a stack of matrices residing in the last two indexes and broadcast accordingly", that a `ValueError` is raised "If the last dimension of x1 is not the same size as the second-to-last dimension of x2", and that `@` is its operator form. Used for the batched product and for Problem 5.
5. NumPy Developers, "`numpy.einsum`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.einsum.html>, accessed 2026-12-08. States that it "Evaluates the Einstein summation convention on the operands", that a repeated label is summed, and describes the implicit mode (output labels in alphabetical order) and the explicit mode with `->`. The page was not found to state which error a length mismatch raises; the message quoted in this lesson comes from the lesson's own run (snippet 030-15).
6. NumPy Developers, "`numpy.reshape`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.reshape.html>, accessed 2026-12-08. Its summary line reads "Returns a reshaped ndarray without changing data"; it states, that one dimension can be `-1` and is then inferred, and that 'C' order means reading "with the last axis index changing fastest". Used in "Step by step: reshape regroups, transpose re-indexes".
7. NumPy Developers, "`numpy.transpose`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.transpose.html>, accessed 2026-12-08. States that "The i-th axis of the returned array will correspond to the axis numbered axes[i] of the input" and that by default the order of the axes is reversed. Used for transposes of arrays with more than two axes.
8. NumPy Developers, "`numpy.mean`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.mean.html>, accessed 2026-12-08. Same `axis` and `keepdims` wording as `numpy.sum`. Used in snippet 030-06.
9. NumPy Developers, "`numpy.broadcast_shapes`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.broadcast_shapes.html>, accessed 2026-12-08. States that it will "Broadcast the input shapes into a single shape" and raises `ValueError` when the shapes are incompatible. Used as the reference for the hand-written `broadcast_shape` in snippet 030-08.
10. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser and Illia Polosukhin, "Attention Is All You Need", arXiv:1706.03762, first version 12 June 2017, <https://arxiv.org/abs/1706.03762>, accessed 2026-12-08. The abstract page was opened: it gives the title, the authors and the date. It is cited as the origin of the attention layer; the formulas used in this lesson were taken from this repository's [code/transformer.py](../../../code/transformer.py), which was opened and is quoted by line number.
11. NumPy Developers, "Indexing on ndarrays", NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/basics.indexing.html>, accessed 2026-12-08. Section "Basic indexing", subsection "Slicing and striding": "If the number of objects in the selection tuple is less than *N*, then `:` is assumed for any subsequent dimensions." Used in "Step by step: axes, shape, number of entries and indexing", after snippet 030-02.

12. NumPy Developers, "Data type promotion in NumPy", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/arrays.promotion.html>, accessed 2026-12-08. States that "an operation involving `int64` and `uint64` gives `float64`". Used in the `np.result_type` explanation after snippet 030-15.
13. NumPy Developers, "Constants", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/constants.html#numpy.nan>, accessed 2026-12-08. Defines `nan` as "IEEE 754 floating point representation of Not a Number (NaN)." Used in Problem 3; snippet 030-28 shows its production and propagation for a fully blocked row.
14. PyTorch Contributors, "Adam", PyTorch 2.14 documentation, <https://docs.pytorch.org/docs/2.14/generated/torch.optim.Adam.html>, accessed 2026-12-08. The algorithm initializes `m₀` and `v₀` to zero, corrects the two averages, and divides the update by `√v_hat + ε`. The `eps` description says "term added to the denominator to improve numerical stability". Used for the optional first-step calculation in snippet 030-32.

**Secondary sources to expand with**

- Tim Rocktäschel, "Einsum is All you Need - Einstein Summation in Deep Learning", 30 April 2018, <https://rockt.ai/2018/04/30/einsum>: a tutorial article that works through `einsum` strings for transposes, sums, matrix products, batched products and an attention example; it calls `einsum` "your Swiss Army knife for all kinds of tensor operations". Read it after "Step by step: contractions" for more strings to practise on.
- Alexander Rush, "Tensor Considered Harmful", Harvard NLP, <https://nlp.seas.harvard.edu/NamedTensor> (the page shows no date): an essay arguing that unnamed axes are a source of bugs. It criticises "broadcasting based on absolute position" and proposes named dimensions. Read it for the argument behind the habit, taught in this lesson, of writing axis names beside every shape.

**Unverified**

- The statement that the original paper defines scaled dot-product attention and multi-head attention as implemented in `code/transformer.py` rests on the repository's code and tutorial, which were opened. The body of the paper was not opened today; only its abstract page was.
- The page for "Tensor Considered Harmful" carries no publication date; none is given here.
- No claim about speed or memory of `einsum` against `@` is made or measured in this lesson.

[Previous lesson](029_pca_conditioning_and_numerical_rank.md) · [Course map](../../COURSE_MAP.md)
