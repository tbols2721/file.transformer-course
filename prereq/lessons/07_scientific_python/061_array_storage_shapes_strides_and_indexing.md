# 061 Array storage shapes strides and indexing

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. The original text builds its own small model of an array out of a Python list. The added parts keep that model and then show the same idea in NumPy, the array library that research code uses, so that every rule is seen twice: once in a model small enough to read completely, and once in the real tool. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. Before you run a snippet, write down what you expect each line to print. The prediction is the exercise.

## Prerequisites

Use lesson 030's indexed arrays and the Python foundations: integers, tuples, lists, functions, loops, and mutation. The preceding lessons 059–060 develop Python interfaces, but this reference example needs no classes or numerical library. Integer division with remainder and finite products supply the mathematics. We distinguish logical numerical entries from a particular implementation's storage.

## Learning goals

Derive a row-major address from a shape and index, and prove that the address rule enumerates every entry exactly once. Handle scalars and empty axes explicitly. Explain reshaping, axis permutations, element strides, byte strides, shared storage, and copies without confusing equal shapes with equal values or independent ownership.

## A shape defines an index set before it defines storage

A **shape** is a tuple d=(d₀,…,dᵣ₋₁) of nonnegative integer axis lengths. Its number of axes is r. Its valid indices form the Cartesian product

```text
I(d) = {0,…,d₀−1} × ⋯ × {0,…,dᵣ₋₁−1}.
```

An array of this shape assigns a numerical value to each index in I(d). Its number of entries is P=∏ⱼdⱼ. Shape (2,3,4), for example, has 24 entries; index (1,2,3) is allowed, while (2,0,0) is not. The last allowed index in a nonempty axis is its length minus one. Our mathematical interface uses nonnegative indices; it does not silently apply Python's negative-index convention.

The empty shape `()` has zero axes but **one entry**. Its index set contains the single empty tuple (), and its size is the empty product one. It represents a scalar. Shape `(1,)` also contains one entry, but that entry has a one-component index. In Python, the comma distinguishes the one-element tuple `(1,)` from the parenthesized integer `(1)`.

By contrast, a shape with a zero-length axis, such as (2,0,3), has no valid indices and zero entries. There is no integer satisfying 0≤i<0. An empty array is not a scalar zero: one has no entries, while the other has one entry whose value is zero. Shapes (0,), (0,3), and (2,0,3) preserve different axis descriptions despite all being empty.

Some software calls the number of axes “rank.” Matrix rank means the dimension of a column space. A 5-by-5 zero matrix has two axes and matrix rank zero. We say **number of axes**, or ndim, for the shape property. Also attach meanings to axes: (example,feature) and (feature,example) are different arrangements even when their lengths happen to agree.

### Step by step: a shape, its index set, and the count of entries

This part takes the section above one idea at a time: what a shape is, which indices it allows, how many entries that makes, the two special cases (no axes, and an axis of length zero), and the word "rank".

Two words are used all the time below, so here they are first.

- An **axis** is one direction along which an array is indexed. A table has two axes: down the rows and across the columns. Axes are numbered from zero: axis 0, axis 1, and so on.
- An **index** is the tuple of whole numbers that picks one entry, one number per axis. In a table, index `(1, 2)` means "row 1, column 2", counting from zero.

#### Idea 1: a shape is a tuple of axis lengths

**Say it aloud.** Read `d = (2, 3, 4)` symbol by symbol as "d equals the tuple two, three, four". Read it by meaning as "an array with three axes; axis zero has length two, axis one has length three, axis two has length four", or in short "a two by three by four array". Read `d₀` as "d sub zero: the length of axis zero". Read `r` as "the number of axes". Do not say "a three by four by two array" for the same shape: the order of the lengths is part of the shape, and `(2, 3, 4)` and `(4, 3, 2)` are different shapes.

**How to think about it.** Ask these questions in order.

1. *What kind of object is a shape?* A tuple of whole numbers that are zero or larger. It is not an array and it holds no data. It is a description: how many axes, and how long each one is.
2. *What does it tell me?* Which indices are allowed. That is all. It says nothing yet about where the numbers are kept.
3. *What is fixed and what varies?* For one array, the shape is fixed. The index varies over all the allowed tuples.
4. *What is the smallest example?* Shape `(3,)`: one axis of length three, allowed indices `(0,)`, `(1,)`, `(2,)`.
5. *What is it not saying?* A shape does not say what the axes mean. `(32, 128)` could be 32 sentences of 128 tokens or 32 features of 128 examples. The meaning is something you must write down beside the shape.

#### Idea 2: the index set I(d) is every allowed combination

**Say it aloud.** Read `I(d) = {0,…,d₀−1} × ⋯ × {0,…,dᵣ₋₁−1}` symbol by symbol as "I of d equals the set zero through d sub zero minus one, cross, and so on, cross the set zero through d sub r minus one minus one". The sign `×` between sets is read "cross" and means the **Cartesian product**: the set of all tuples made by taking one element from each set in turn ([lesson 009](../02_algebra/009_sets_intervals_and_logic.md) defines sets and tuples). By meaning: "the allowed indices are all the tuples whose first number is a legal position on axis zero, whose second number is a legal position on axis one, and so on." Read `0 ≤ i < d` as "i is at least zero and less than d". Do not read the last allowed index as "d": on an axis of length 3 the allowed positions are 0, 1, 2, and position 3 does not exist.

**By hand, every step.** List the index set of shape `(2, 3)` and count it.

1. Axis 0 has length 2, so its allowed positions are 0 and 1. (Positions start at zero and stop one before the length.)
2. Axis 1 has length 3, so its allowed positions are 0, 1 and 2. (Same rule.)
3. Fix the axis-0 position at 0 and let the axis-1 position take each allowed value: `(0,0)`, `(0,1)`, `(0,2)`. (Definition of the Cartesian product: one element from each set.)
4. Fix the axis-0 position at 1 and do the same: `(1,0)`, `(1,1)`, `(1,2)`.
5. Count the tuples: 3 in step 3 plus 3 in step 4 is 6.
6. Count by the product rule instead: 2 choices for the first number times 3 choices for the second is `2 · 3 = 6`. (Counting rule for independent choices, [lesson 019](../02_algebra/019_counting_and_combinatorics.md).) The two counts agree.

Now count shape `(2, 3, 4)` without listing.

1. Write the product of the lengths: `P = 2 · 3 · 4`. (Definition `P = ∏ⱼ dⱼ`; the sign `∏` is read "the product over j of".)
2. Multiply the first two: `2 · 3 = 6`.
3. Multiply by the third: `6 · 4 = 24`. So there are 24 entries.
4. Check `(1, 2, 3)`: `1 < 2`, `2 < 3`, `3 < 4`, and none is negative, so it is allowed. Check `(2, 0, 0)`: the first number must be less than 2, and 2 is not less than 2, so it is not allowed.
5. Check the count by a second route: the largest allowed index is `(1, 2, 3)`, each number one less than its length. If the 24 entries are numbered 0 to 23 in order, the last one should be number 23. The next section shows that `(1, 2, 3)` is number `1·12 + 2·4 + 3·1 = 23`. The two routes agree.

**In Python, line by line.** Plain Python first: no array library, only the standard library's `itertools.product`, which builds a Cartesian product.

<!-- run:061-01 -->
```python
from itertools import product
from math import prod

shape = (2, 3)
ranges = [range(d) for d in shape]
print("ranges:", ranges)
indices = list(product(*ranges))
print("index set:", indices)
print("count by listing:", len(indices))
print("count by product:", prod(shape))

for shape in [(2, 3, 4), (), (1,), (0,), (2, 0, 3)]:
    indices = list(product(*(range(d) for d in shape)))
    print(shape, "axes:", len(shape), "entries:", prod(shape),
          "listed:", len(indices), "first few:", indices[:3])
```

<!-- out:061-01 -->
```text
ranges: [range(0, 2), range(0, 3)]
index set: [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
count by listing: 6
count by product: 6
(2, 3, 4) axes: 3 entries: 24 listed: 24 first few: [(0, 0, 0), (0, 0, 1), (0, 0, 2)]
() axes: 0 entries: 1 listed: 1 first few: [()]
(1,) axes: 1 entries: 1 listed: 1 first few: [(0,)]
(0,) axes: 1 entries: 0 listed: 0 first few: []
(2, 0, 3) axes: 3 entries: 0 listed: 0 first few: []
```

- `from itertools import product` makes the name `product` available. Say: "from itertools import product". `product(A, B)` yields every pair with first element from `A` and second from `B`, the last one changing fastest.
- `from math import prod` makes `prod` available. `prod` multiplies the numbers of a sequence together. `prod(())`, the product of nothing, is 1: the **empty product**. Multiplying by nothing leaves 1 for the same reason that adding nothing leaves 0.
- `shape = (2, 3)` binds the name `shape` to a tuple of two integers.
- `ranges = [range(d) for d in shape]` builds a list holding `range(2)` and `range(3)`. `range(d)` stands for the positions `0, 1, …, d−1`. Say: "ranges is the list of range of d, for each d in shape".
- `product(*ranges)` passes the two ranges as two separate arguments (the star unpacks the list), so it is `product(range(2), range(3))`. `list(...)` collects the six tuples. The printed order is the order of step 3 then step 4 above.
- `len(indices)` counts by listing; `prod(shape)` counts by multiplying. Both print 6.
- The loop repeats the count for five shapes. Read the last four lines of output slowly: they are the special cases of the next idea.

#### Idea 3: the scalar shape `()`, the shape `(1,)`, and shapes with a zero

**Say it aloud.** Read `()` as "the empty tuple" or "the empty shape". Say "shape empty-tuple has zero axes and one entry". Read `(1,)` as "the one-element tuple containing one". Read `(2, 0, 3)` as "two by zero by three: three axes, no entries". Do not say "an empty array is zero": an empty array has no entry at all, and a scalar zero has one entry whose value is 0.

**How to think about it.**

1. *How many entries does `()` have?* The count is the product of the lengths. There are no lengths. The product of nothing is 1. So there is one entry. Its index is the tuple with no numbers in it, `()`. The output of snippet 061-01 shows `listed: 1` and `first few: [()]`: the one index is the empty tuple.
2. *How is `(1,)` different?* It also has one entry, but that entry's index is `(0,)`, a tuple with one number. `()` has zero axes; `(1,)` has one axis. Code that asks "how many axes?" gets different answers.
3. *Why does one zero empty everything?* An index needs one legal number on every axis. On an axis of length 0 there is no legal number, because no whole number satisfies `0 ≤ i < 0`. So no index can be completed, however long the other axes are. The product agrees: `2 · 0 · 3 = 0`.
4. *What would break?* Treating `(0,)`, `(0, 3)` and `(2, 0, 3)` as "the same empty thing". They have different numbers of axes and different lengths, and operations in the next lesson (sums over an axis, broadcasting) give different results for them.
5. *What is the comma for?* In Python `(1)` is the integer 1 in parentheses. `(1,)` is a tuple. The comma makes the tuple, not the parentheses.

**In Python, line by line.** Now NumPy. NumPy is the array library used across this course's later code; `import numpy as np` loads it under the short name `np`. An **ndarray** ("n-dimensional array") is NumPy's array object. The NumPy manual ([The N-dimensional array](https://numpy.org/doc/stable/reference/arrays.ndarray.html), v2.5) defines it as "a (usually fixed-size) multidimensional container of items of the same type and size". Three attributes report what this section defines: `.shape` (the tuple of axis lengths), `.ndim` (the number of axes), and `.size` (the number of entries).

<!-- run:061-02 -->
```python
import numpy as np

for shape in [(2, 3, 4), (), (1,), (0,), (2, 0, 3)]:
    a = np.zeros(shape)
    print("shape", a.shape, "| ndim", a.ndim, "| size", a.size)

scalar = np.array(7.0)
one_long = np.array([7.0])
print("scalar: shape", scalar.shape, "value at index ():", scalar[()])
print("one_long: shape", one_long.shape, "value at index (0,):", one_long[(0,)])

print("type of (1):", type((1)).__name__, "| type of (1,):", type((1,)).__name__)
print("np.zeros((3)).shape:", np.zeros((3)).shape, "| np.zeros((3,)).shape:", np.zeros((3,)).shape)

z = np.zeros((5, 5))
print("zero matrix: ndim", z.ndim, "| matrix rank", int(np.linalg.matrix_rank(z)))
```

<!-- out:061-02 -->
```text
shape (2, 3, 4) | ndim 3 | size 24
shape () | ndim 0 | size 1
shape (1,) | ndim 1 | size 1
shape (0,) | ndim 1 | size 0
shape (2, 0, 3) | ndim 3 | size 0
scalar: shape () value at index (): 7.0
one_long: shape (1,) value at index (0,): 7.0
type of (1): int | type of (1,): tuple
np.zeros((3)).shape: (3,) | np.zeros((3,)).shape: (3,)
zero matrix: ndim 2 | matrix rank 0
```

- `np.zeros(shape)` builds an array of the given shape with every entry 0.0. Say: "a is np zeros of shape".
- `a.shape`, `a.ndim`, `a.size` are read aloud as "a dot shape", "a dot n-dim", "a dot size". Compare the five printed lines with the last five lines of snippet 061-01: `ndim` equals the number of axes and `size` equals the product, including `size 1` for `()` and `size 0` for the two shapes that contain a zero.
- `np.array(7.0)` builds an array with shape `()` from one number. `scalar[()]` indexes it with the empty tuple, the only allowed index, and returns the value. `np.array([7.0])` (note the square brackets) builds shape `(1,)`, whose entry is at index `(0,)`.
- The `type` line shows that `(1)` is an `int` and `(1,)` is a `tuple`. NumPy accepts a bare integer as a shape and treats it as a one-axis shape, so `np.zeros((3))` and `np.zeros((3,))` both give shape `(3,)`. That convenience hides the difference; write the comma anyway so the reader of your code sees a tuple.
- The last two lines build a 5-by-5 matrix of zeros. `z.ndim` is 2: it has two axes. `np.linalg.matrix_rank(z)` is 0: its columns span only the zero vector ([lesson 025](../03_linear_algebra/025_spaces_bases_rank_and_nullspace.md)). Two different properties, both sometimes called "rank".

**Common mistake.** Using an index equal to the axis length, or assuming the mathematics of this lesson accepts negative indices because Python does.

<!-- run:061-03 -->
```python
import numpy as np

a = np.arange(6).reshape(2, 3)
print(a)
try:
    print(a[2, 0])
except IndexError as e:
    print(type(e).__name__, "->", e)
try:
    print(a[0, 3])
except IndexError as e:
    print(type(e).__name__, "->", e)
print("a[-1, -1] =", a[-1, -1], "which NumPy reads as a[2-1, 3-1] = a[1, 2] =", a[1, 2])
```

<!-- out:061-03 -->
```text
[[0 1 2]
 [3 4 5]]
IndexError -> index 2 is out of bounds for axis 0 with size 2
IndexError -> index 3 is out of bounds for axis 1 with size 3
a[-1, -1] = 5 which NumPy reads as a[2-1, 3-1] = a[1, 2] = 5
```

`np.arange(6)` builds the one-axis array `0, 1, 2, 3, 4, 5`, and `.reshape(2, 3)` arranges it as two rows of three (reshape has its own section below). `a[2, 0]` asks for row 2 of an array whose rows are 0 and 1; NumPy raises `IndexError` and names the axis and its size. `a[0, 3]` asks for column 3 of columns 0, 1, 2 and fails the same way. The last line shows NumPy's extra convention: a negative index `-k` on an axis of length `n` means `n − k`. The lesson's formulas use only `0 ≤ i < d`. How to notice the mistake: the error message tells you the axis and its size; read both numbers. The repair: the last legal position on an axis of length `n` is `n − 1`, and when you translate a NumPy index into the formulas of this lesson, first replace each negative index `-k` by `n − k`.

**Why a researcher cares.** Every tensor in a Transformer is described by its shape and by what each axis means, and almost every line of model code carries that description in a comment. Open [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), lines 264 to 266: `def split_heads(x, H):  # (B, T, D) -> (B, H, T, Dk)`. `B` is the batch axis (which example), `T` the time axis (which token position), `D` the feature axis. [Chapter 15, section 15.8](../../../tutorial/15_backprop_by_hand.md) explains that line. Shapes such as `(B, T)` and `(T, B)` can have equal lengths when `B = T`, and then a mix-up raises no error at all: the program runs and computes the wrong thing. The habit that prevents it is the one this section asks for: say the number of axes, the length of each, and the meaning of each, every time.

## Derive row-major addresses by grouping the suffix axes

Choose **row-major order**: the last index changes fastest, then the preceding index, and so on. For a two-axis matrix, visit every entry of row zero before row one. For more axes the same rule orders tuples lexicographically, comparing the first differing coordinate.

Define the canonical **element strides**

```text
sⱼ = ∏ over k>j of dₖ,
offset(i) = Σⱼ iⱼ sⱼ.
```

A stride tells how much the flat element position changes when that coordinate increases by one with the others fixed. The final stride is one because its defining product is empty. For (2,3,4), strides are (12,4,1), so index (1,0,2) has offset 14. Offsets start at zero.

Here is a proof of both the formula and its one-to-one correspondence with flat positions. Assume first that all axis lengths are positive. With no axes there is one index (), assigned offset zero, so the claim holds. For shape (d₀,d₁,…), let M be the product of the suffix lengths. By induction the suffix indices have unique offsets q from zero through M−1. Each first coordinate i₀ selects one block of M entries. Its flat position is i₀M+q, deriving the leading stride M and the remaining suffix formula.

Conversely, for any integer t with 0≤t<d₀M, division with remainder gives a unique quotient i₀ and remainder q with t=i₀M+q, 0≤q<M, and 0≤i₀<d₀. The induction hypothesis recovers the suffix index uniquely from q. Every flat position therefore has exactly one index, and every index gives a position in range. This is a **mixed-radix representation**: each coordinate has its own allowed digit range.

For shape (2,3,4), invert offset 17 by dividing by twelve: first coordinate one, remainder five. Divide five by four: second coordinate one, remainder one. The final index is (1,1,1). Dividing an arbitrary out-of-range number is not a valid inverse-array lookup; check 0≤t<P first.

If some length is zero, both the logical index set and flat position set are empty. Their unique empty correspondence is still a bijection, but there is no actual index to encode or decode. Do not run the division algorithm through a zero suffix product. Canonical strides can still be recorded, for example (0,3,1) for shape (2,0,3), without making any storage access valid.

### Step by step: from an index to a flat position and back

This is the central calculation of the lesson. A computer keeps the entries of an array in one line, one after another. The section above gives the rule that turns an index such as `(1, 0, 2)` into a position in that line, and proves the rule never sends two indices to the same position. This part does the rule by hand, slowly, in both directions, then in Python, then in NumPy.

Words used below:

- The **flat buffer** is the one line of stored entries. Its places are numbered 0, 1, 2, … and such a number is a **flat position** (the original text also calls it an *offset*).
- A **suffix** of a tuple is its tail. The suffixes of `(2, 3, 4)` are `(3, 4)`, `(4,)` and `()`.

#### Idea 1: row-major order is "the last index changes fastest"

**Say it aloud.** "Row-major order: walk through the indices like the digits of a counter. The last number counts up first. When it runs out, it resets to zero and the number to its left goes up by one." For two axes: "finish all of row zero, then all of row one." Do not say "column by column" for row-major order; that is the other convention, column-major, which NumPy calls order `'F'` and which this lesson does not use.

**How to think about it.**

1. *What kind of object is an order?* A rule that puts the allowed indices in a line: first, second, third, and so on.
2. *What familiar thing behaves this way?* A car's distance counter, or the hours, minutes and seconds of a clock. The rightmost digit turns fastest. The difference from a decimal counter is that each place has its own number of digits: axis lengths `(2, 3, 4)` mean the first place has digits 0 to 1, the second 0 to 2, the third 0 to 3. The original text calls this a **mixed-radix representation**. ("Radix" is another word for the base of a number system; "mixed" because the base changes from place to place.) A clock is one: 24 hours, 60 minutes, 60 seconds.
3. *What is the smallest example?* Shape `(2, 3)`: the order is `(0,0), (0,1), (0,2), (1,0), (1,1), (1,2)`, the order snippet 061-01 printed.
4. *What is it not saying?* It does not say the array "has rows" in memory. In memory there is only the line. Rows are a way of reading the line.

#### Idea 2: a stride is how far the flat position moves when one index goes up by one

**Say it aloud.** Read `sⱼ = ∏ over k>j of dₖ` symbol by symbol as "s sub j equals the product, over k greater than j, of d sub k". By meaning: "the stride of axis j is the number of entries in one step along axis j, which is the product of the lengths of all the axes to its right." Read `offset(i) = Σⱼ iⱼ sⱼ` as "the offset of index i equals the sum over j of i sub j times s sub j": "multiply each index number by its axis's stride and add." Say "element stride" when the unit is entries and "byte stride" when the unit is bytes; do not say "stride" alone when both could be meant.

**How to think about it.**

1. *What kind of object is a stride?* A whole number, one per axis. Its unit here is "flat positions per step of the index".
2. *Why is the last stride 1?* Moving the last index by one moves to the neighbouring entry in the line. In the formula, there are no axes to the right of the last one, so its stride is a product of nothing, which is 1.
3. *Why is each earlier stride a product?* Raising the index on axis j by one must skip over every combination of the indices to its right. The number of such combinations is the product of those axes' lengths (the counting of the previous part).
4. *What is fixed and what varies?* These canonical row-major strides depend only on the shape. They are computed once. The index varies. A later view can use different strides.
5. *What would break it?* An index outside the shape. The formula is arithmetic and will produce a number for any input; the number is meaningful only for an allowed index. See the common mistake at the end of this part.

**By hand, every step.** Strides of shape `(2, 3, 4)`. Work from the right.

1. Axis 2 (the last): no axes to its right, so `s₂ = 1`. (Empty product.)
2. Axis 1: the axes to its right are axis 2, of length 4, so `s₁ = 4`. (Definition of `sⱼ`.)
3. Axis 0: the axes to its right are axes 1 and 2, of lengths 3 and 4, so `s₀ = 3 · 4 = 12`. (Definition of `sⱼ`.)
4. Result: strides `(12, 4, 1)`.
5. Shortcut that gives the same numbers: each stride is the stride to its right times the length to its right. `s₂ = 1`; `s₁ = s₂ · d₂ = 1 · 4 = 4`; `s₀ = s₁ · d₁ = 4 · 3 = 12`. This is the loop in the lesson's function `row_strides`.

Encode index `(1, 0, 2)`: find its flat position.

1. Write the formula with the strides in place: `offset = i₀ · 12 + i₁ · 4 + i₂ · 1`.
2. Substitute `i₀ = 1`, `i₁ = 0`, `i₂ = 2`: `offset = 1 · 12 + 0 · 4 + 2 · 1`.
3. Multiply each term: `12 + 0 + 2`.
4. Add: `14`.
5. Check by a different route, counting entries that come before `(1, 0, 2)` in row-major order. Every index that starts with 0 comes before: that is `3 · 4 = 12` indices. Among the indices that start with 1, those with second number less than 0 come before: none. Among those starting `(1, 0, …)`, those with third number less than 2 come before: `(1,0,0)` and `(1,0,1)`, two indices. Total before: `12 + 0 + 2 = 14`. An entry with 14 entries before it sits at position 14, because positions start at 0. The routes agree.

Decode flat position 17 in shape `(2, 3, 4)`: find its index. This is division with remainder ([lesson 002](../01_foundations/002_numbers_and_place_value.md)): for whole numbers `t` and `M > 0` there is exactly one pair, quotient `q` and remainder `r`, with `t = q · M + r` and `0 ≤ r < M`.

1. Check the position is in range first: `0 ≤ 17 < 24`. Yes. (The inverse only exists for positions `0` to `P − 1`.)
2. Divide by the first stride, 12: `17 = 1 · 12 + 5`. Quotient 1, remainder 5. The quotient is the first index number: `i₀ = 1`.
3. Divide the remainder by the second stride, 4: `5 = 1 · 4 + 1`. Quotient 1, remainder 1. So `i₁ = 1`.
4. Divide the remainder by the third stride, 1: `1 = 1 · 1 + 0`. Quotient 1, remainder 0. So `i₂ = 1`.
5. The index is `(1, 1, 1)`.
6. Check by encoding it again: `1 · 12 + 1 · 4 + 1 · 1 = 17`. It returns the position we started from.

**The proof, slowed down.** The original text proves that the offset rule is a **bijection** between the index set and the positions `0, …, P − 1`: every allowed index gets a position in that range, no two indices share a position, and every position in the range is used. (A bijection is a pairing with no one left over on either side and no sharing.) Here is the same proof with every step named. The symbols now follow the original proof: `r` counts axes, `q` is the suffix offset (the remainder), and `i₀` is the quotient. The division example above used `q` for its quotient and `r` for its remainder; those temporary names do not carry into this proof.

*What is to be shown.* For a shape whose lengths are all positive: (a) every allowed index has offset between 0 and `P − 1`; (b) every position `t` with `0 ≤ t < P` is the offset of exactly one allowed index.

*What may be assumed.* The lengths are positive whole numbers; division with remainder gives a unique quotient and remainder.

*Method.* **Induction on the number of axes**: prove the claim for zero axes, then prove that if it holds for any shape with `r − 1` axes it holds for any shape with `r` axes. Then it holds for 0, hence for 1, hence for 2, and so on for every number of axes ([lesson 010](../02_algebra/010_proofs_and_counterexamples.md) introduces induction).

1. *Base case, zero axes.* Shape `()`. There is one index, `()`. The sum `Σⱼ iⱼ sⱼ` has no terms, so the offset is 0. `P` is the empty product, 1. The positions are `{0}`. One index, one position, paired. The claim holds.
2. *Induction step, set-up.* Take a shape `(d₀, d₁, …, dᵣ₋₁)` with all lengths positive. Its suffix `(d₁, …, dᵣ₋₁)` has `r − 1` axes. Let `M = d₁ · … · dᵣ₋₁`, the number of entries of the suffix. Note that `M` is exactly the stride `s₀`, by the definition of `s₀`.
3. *Use of the induction hypothesis.* By the claim for `r − 1` axes, each suffix index `(i₁, …, iᵣ₋₁)` has an offset `q` with `0 ≤ q < M`, and each such `q` comes from exactly one suffix index. The strides of the suffix shape are the same numbers `s₁, …, sᵣ₋₁` as in the full shape, because each depends only on the lengths to its right.
4. *The formula splits.* For a full index, `offset = i₀ · s₀ + (i₁ s₁ + … + iᵣ₋₁ sᵣ₋₁) = i₀ · M + q`. (Split the first term from the sum; substitute `s₀ = M` and the name `q`.)
5. *Part (a), the range.* `i₀ ≥ 0` and `q ≥ 0` give `offset ≥ 0`. `i₀ ≤ d₀ − 1` and `q ≤ M − 1` give `offset ≤ (d₀ − 1) · M + M − 1 = d₀ · M − 1 = P − 1`. (Here the hypothesis `iⱼ < dⱼ` is used: without the bound on the index the offset could leave the range.)
6. *Part (b), existence.* Take `t` with `0 ≤ t < d₀ · M`. Divide by `M` (allowed: `M > 0` because all lengths are positive; this is where positivity is used): `t = i₀ · M + q` with `0 ≤ q < M`. Because `t < d₀ · M`, the quotient satisfies `i₀ < d₀`; because `t ≥ 0`, `i₀ ≥ 0`. By step 3, `q` is the offset of a suffix index. Put `i₀` in front of it: that full index has offset `t`.
7. *Part (b), uniqueness.* Suppose two allowed indices have the same offset `t`. By step 4 both give a way of writing `t = i₀ · M + q` with `0 ≤ q < M`. Division with remainder says there is only one such pair `(i₀, q)`. So the two indices have the same first number and the same suffix offset `q`. By step 3 the same `q` means the same suffix index. So the two indices are equal.
8. *Conclusion.* The claim holds for `r` axes. By induction it holds for every number of axes.

*What happens when a hypothesis is dropped.* If some length is 0, then `P = 0`: there are no indices and no positions, and the pairing of nothing with nothing is still a bijection, but step 6 would divide by an `M` that may be 0. That is why the original text says "Do not run the division algorithm through a zero suffix product". If the bound `iⱼ < dⱼ` is dropped, uniqueness fails: for shape `(2, 3)` the tuples `(0, 3)` and `(1, 0)` both give `3`.

**In Python, line by line.** Plain Python first. The two functions below are the hand procedure, with the intermediate values printed.

<!-- run:061-04 -->
```python
def row_strides(shape):
    strides = [0] * len(shape)
    step = 1
    for axis in range(len(shape) - 1, -1, -1):
        strides[axis] = step
        print(f"  axis {axis}: stride {step}, then step = {step} * {shape[axis]} = {step * shape[axis]}")
        step *= shape[axis]
    return tuple(strides)

def encode(index, strides):
    terms = [i * s for i, s in zip(index, strides)]
    print("  terms:", " + ".join(f"{i}*{s}" for i, s in zip(index, strides)), "=", terms)
    return sum(terms)

def decode(position, strides):
    index = []
    rest = position
    for s in strides:
        q, r = divmod(rest, s)
        print(f"  {rest} = {q} * {s} + {r}")
        index.append(q)
        rest = r
    return tuple(index)

shape = (2, 3, 4)
print("strides of", shape)
strides = row_strides(shape)
print("strides:", strides)
print("encode (1, 0, 2)")
print("flat position:", encode((1, 0, 2), strides))
print("decode 17")
print("index:", decode(17, strides))

size = 2 * 3 * 4
positions = [sum(i * s for i, s in zip((a, b, c), strides))
             for a in range(2) for b in range(3) for c in range(4)]
print("every index, in row-major order, gives positions:", positions == list(range(size)))
```

<!-- out:061-04 -->
```text
strides of (2, 3, 4)
  axis 2: stride 1, then step = 1 * 4 = 4
  axis 1: stride 4, then step = 4 * 3 = 12
  axis 0: stride 12, then step = 12 * 2 = 24
strides: (12, 4, 1)
encode (1, 0, 2)
  terms: 1*12 + 0*4 + 2*1 = [12, 0, 2]
flat position: 14
decode 17
  17 = 1 * 12 + 5
  5 = 1 * 4 + 1
  1 = 1 * 1 + 0
index: (1, 1, 1)
every index, in row-major order, gives positions: True
```

- `row_strides` starts with a list of zeros, one per axis, and `step = 1`. The loop `for axis in range(len(shape) - 1, -1, -1)` visits the axes from the last to the first: `range(2, -1, -1)` is `2, 1, 0`. Say: "for axis from the last down to zero". Each pass stores the current `step` as that axis's stride and then multiplies `step` by that axis's length, so the next axis to the left gets the product of everything to its right. The three printed lines are steps 1 to 3 of the hand calculation.
- `encode` builds the list of products with `zip(index, strides)`, which pairs the first index number with the first stride, and so on. `sum(terms)` adds them. Say: "the sum of i times s, for i and s paired from index and strides".
- `decode` uses `divmod(rest, s)`, which returns the quotient and the remainder together. Say: "q and r are the quotient and remainder of rest divided by s". The quotient is the next index number; the remainder is carried to the next axis. The three printed lines are steps 2 to 4 of the hand decoding.
- The last block is a small test of the bijection for this one shape: it encodes all 24 indices in row-major order and checks the result is exactly `0, 1, …, 23`. `True` means every position was produced once, in order. This checks one shape; the proof above covers all shapes.

Now NumPy. NumPy stores every array this way. The manual ([The N-dimensional array](https://numpy.org/doc/stable/reference/arrays.ndarray.html)) says an ndarray "consists of a contiguous one-dimensional segment of computer memory (owned by the array, or by some other object), combined with an indexing scheme that maps N integers into the location of an item in the block", and gives the same formula, in bytes: `n_offset = Σ s_k n_k`. A **byte** is the unit of computer memory; one entry of an array occupies a fixed number of bytes called its **item size** (`.itemsize`). NumPy's `.strides` are in bytes: the element stride times the item size.

Before the code, read `x[1, 0, :]` as "fix axis 0 at 1, fix axis 1 at 0, and take every position on axis 2". A bare colon `:` selects the whole axis in its current order. The slice section below explains starts, stops and steps.

<!-- run:061-05 -->
```python
import numpy as np

x = np.arange(24).reshape(2, 3, 4)
print("x[1, 0, 2] =", x[1, 0, 2])
print("np.ravel_multi_index((1, 0, 2), (2, 3, 4)) =", int(np.ravel_multi_index((1, 0, 2), (2, 3, 4))))
print("np.unravel_index(17, (2, 3, 4)) =", tuple(int(v) for v in np.unravel_index(17, (2, 3, 4))))

print("dtype:", x.dtype, "| itemsize:", x.itemsize, "bytes per entry")
print("byte strides:", x.strides)
print("element strides:", tuple(s // x.itemsize for s in x.strides))

y = x.astype(np.float32)
print("dtype:", y.dtype, "| itemsize:", y.itemsize, "| byte strides:", y.strides,
      "| element strides:", tuple(s // y.itemsize for s in y.strides))

print("flat buffer read in order:", x.ravel()[12:16], "= x[1, 0, :]:", x[1, 0, :])
```

<!-- out:061-05 -->
```text
x[1, 0, 2] = 14
np.ravel_multi_index((1, 0, 2), (2, 3, 4)) = 14
np.unravel_index(17, (2, 3, 4)) = (1, 1, 1)
dtype: int64 | itemsize: 8 bytes per entry
byte strides: (96, 32, 8)
element strides: (12, 4, 1)
dtype: float32 | itemsize: 4 | byte strides: (48, 16, 4) | element strides: (12, 4, 1)
flat buffer read in order: [12 13 14 15] = x[1, 0, :]: [12 13 14 15]
```

- `np.arange(24)` holds `0, 1, …, 23` on one axis, so the value stored at flat position `t` is `t` itself. That choice makes every lookup show its own flat position. `.reshape(2, 3, 4)` reads that line as shape `(2, 3, 4)`.
- `x[1, 0, 2]` prints 14: the entry at index `(1, 0, 2)` is the one at flat position 14, as computed by hand.
- `np.ravel_multi_index(index, shape)` is NumPy's `encode`; `np.unravel_index(position, shape)` is its `decode`. They print 14 and `(1, 1, 1)`. NumPy returns its own integer scalars. Directly printing `np.int64(14)` gives `14`; `repr(np.int64(14))` gives `np.int64(14)`, and a tuple containing it displays `(np.int64(14),)`. Converting the components returned by `np.unravel_index` to Python `int` makes the tuple display `(1, 1, 1)`. The outer `int(...)` around `np.ravel_multi_index` is unnecessary for this direct `print` call.
- `x.dtype` is the **data type** of the entries, here `int64`: whole numbers stored in 8 bytes each (lesson 064 studies data types). `x.itemsize` is 8.
- `x.strides` prints `(96, 32, 8)`: the element strides `(12, 4, 1)` times 8 bytes. Dividing by the item size recovers `(12, 4, 1)`. Say: "x dot strides, in bytes".
- `x.astype(np.float32)` makes a new array with 4-byte entries. Its byte strides are `(48, 16, 4)`; its element strides are again `(12, 4, 1)`. For these canonical row-major arrays, the element strides depend only on the shape; the byte strides also depend on the item size. A sliced or transposed view can have different strides at the same shape. This is the original text's warning "The unit matters".
- `x.ravel()` gives the entries as one line in row-major order. Positions 12 to 15 are the four entries of `x[1, 0, :]`, the row that starts at `1 · 12 + 0 · 4 = 12`.

**Picture.** Look first at the bottom strip: it is the flat buffer for shape `(2, 3, 4)`, 24 boxes numbered 0 to 23. That strip is the only thing that is stored. Above it is the same data read as a grid: two blocks (one per value of the first index number `i`), each with three rows (`j`) and four columns (`k`). The number inside each grid cell is the flat position its index refers to. The hatched orange cell is index `(1, 0, 2)` in the grid and position 14 in the strip: the same box, seen two ways. The three arrows under the strip are the strides: the long solid arrow is one step of `i` (12 positions), the dashed arrow is one step of `j` (4 positions), the short dotted arrow is one step of `k` (1 position). To reach the hatched box from position 0, take one `i` step, no `j` step and two `k` steps: `12 + 0 + 2 = 14`. Conclude that an index is a recipe of steps along the strip, and the strides are the step lengths.

![The flat buffer of 24 numbered boxes below a grid view of shape (2, 3, 4) in two blocks of three rows and four columns; index (1, 0, 2) is highlighted in both as flat position 14, and three arrows show strides 12, 4 and 1](../../figures/061_flat_and_grid.png)

**Common mistake.** Feeding the offset formula an index that is outside the shape and trusting the number it returns.

<!-- run:061-06 -->
```python
import numpy as np

shape, strides = (2, 3), (3, 1)
bad, good = (0, 3), (1, 0)
print("formula on", bad, "->", bad[0] * strides[0] + bad[1] * strides[1])
print("formula on", good, "->", good[0] * strides[0] + good[1] * strides[1])

a = np.arange(6).reshape(2, 3)
print("a[1, 0] =", a[1, 0])
try:
    print(a[0, 3])
except IndexError as e:
    print("a[0, 3] ->", type(e).__name__, "->", e)

print("byte stride used as element stride:", 1 * 24 + 0 * 8, "(there are only 6 entries)")
```

<!-- out:061-06 -->
```text
formula on (0, 3) -> 3
formula on (1, 0) -> 3
a[1, 0] = 3
a[0, 3] -> IndexError -> index 3 is out of bounds for axis 1 with size 3
byte stride used as element stride: 24 (there are only 6 entries)
```

The formula gives 3 for the illegal index `(0, 3)`, the same position as the legal index `(1, 0)`. The arithmetic "works": position 3 is inside the six-entry buffer. An unchecked lookup at that flat position would read the first entry of the next logical row. This is Exercise 11 of the lesson. NumPy checks each index number against its axis length before it computes anything and raises `IndexError`. C needs a separate distinction. With a flat declaration `int flat[6]`, subscript 3 is within its bounds. With `int a[2][3]`, the expression `a[0][3]` exceeds the first row's bounds. It has **undefined behavior**: the language guarantees no particular result, even though the arithmetic offset lies inside the enclosing array. The [C working draft, Annex J.2(46)](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n3220.pdf) explicitly includes this case. The last line shows the second version of the mistake: using NumPy's byte strides `(24, 8)` as if they were element strides gives position 24 in a buffer of 6 entries. How to notice: an offset must satisfy `0 ≤ offset < P`, and every index number must satisfy `0 ≤ iⱼ < dⱼ`; check both, because the first can pass while the second fails. The repair: validate the index against the shape first (the lesson's `offset` function does), and name the unit of every stride.

**Why a researcher cares.** Model code flattens axes all the time, and the flat position formula says which entry ends up where. In [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 150, the linear layer's backward pass does `X = self.x.reshape(-1, d_in)  # (N, D_in)   rows = tokens`: an input of shape `(B, T, D_in)` is read as `N = B · T` rows. By the formula with strides `(T · D_in, D_in, 1)`, the token at batch index `b` and time index `t` becomes row `n = b · T + t`. Line 362 does the same to the logits before the loss, and line 363 flattens the targets, so that row `n` of one matches entry `n` of the other. [Chapter 15, section 15.4](../../../tutorial/15_backprop_by_hand.md) states it as "all leading dims flattened into N = B·T rows". Flattening corresponding tensors in different orders can pair some rows with the wrong targets while preserving compatible shapes. For a `(2, 3)` table of distinct labels, the orders `[0, 1, 2, 3, 4, 5]` and `[0, 3, 1, 4, 2, 5]` disagree at four positions but agree at positions 0 and 5. A finite or decreasing loss does not rule out this error; neither outcome is guaranteed by the shape. Fixed uniform predictions give the same loss for either target order, with no decrease.

## Separate a logical view from its backing storage

For a simple storage model, keep a flat list of numbers and metadata consisting of a shape, a stride tuple, and a base offset o. A valid index i reads the list position

```text
address(i) = o + Σⱼ iⱼ sⱼ.
```

This **address** is an integer element position, not a machine address. The metadata is valid only if every allowed index maps inside the backing list. Bounds on individual coordinates are necessary; they do not by themselves validate an arbitrary choice of base and strides. The example below uses a complete canonical layout and its transpose, whose validity follows from the bijection just proved.

A layout is **row-major contiguous** here when its row-major logical traversal visits consecutive positions o,o+1,…,o+P−1. Canonical strides provide such a layout. They are not the only possible stride tuple with that behavior: changing a stride on an axis of length one changes no address. Empty layouts have no traversed entries, so their contiguity statement imposes no actual reads.

The backing Python list is only an inspectable reference model. A list holds references to Python objects; this lesson does not claim that its numeric values occupy adjacent fixed-width machine slots. In a separate fixed-width numerical buffer with w bytes per element, element offset t corresponds to a byte displacement wt, and element strides s correspond to byte strides ws. For eight-byte entries, shape (2,3) has canonical element strides (3,1) and byte strides (24,8). The unit matters.

General strided views may use negative strides to walk backward or zero strides to reuse an entry. They can also overlap: shape (2,2) with strides (1,1) maps both (0,1) and (1,0) to position one. Such a view cannot be treated as four independently writable storage cells. We will not implement a general writable overlapping-view interface here. The next lesson derives how repeated logical uses accumulate derivatives.

### Step by step: one buffer, many ways to read it

The section above adds one number to the model, the **base offset** `o`, and with it an array becomes four things: a flat buffer of numbers, and three pieces of **metadata** (data about the data): a shape, a tuple of strides, and a base offset. This part shows that slicing is nothing more than new metadata on the same buffer, computes the new metadata by hand, and then shows the bug that follows when this is forgotten.

Word used below: a **view** is an array (or, in the lesson's list model, a set of metadata) that reads an existing buffer instead of owning a buffer of its own. The NumPy manual ([Copies and views](https://numpy.org/doc/stable/user/basics.copies.html), v2.5) puts it this way: "It is possible to access the array differently by just changing certain metadata like stride and dtype without changing the data buffer. This creates a new way of looking at the data and these new arrays are called views. The data buffer remains the same, so any changes made to a view reflects in the original copy."

#### Idea 1: the address formula with a base offset

**Say it aloud.** Read `address(i) = o + Σⱼ iⱼ sⱼ` symbol by symbol as "the address of index i equals o plus the sum over j of i sub j times s sub j". By meaning: "start at the base offset, then take the steps the index asks for." Say "element position" for this address. Do not say "memory address": a memory address is a location in the machine's memory, it changes from run to run, and nothing in this lesson needs it.

**How to think about it.**

1. *What kind of object is a view?* Metadata: a shape (which indices are allowed), strides (how far each index step moves), and a base offset (where index `(0, …, 0)` sits). Plus a reference to a buffer that it does not own.
2. *What is fixed and what varies?* The buffer is shared and fixed in place. Different views of it have different metadata.
3. *What would break it?* Metadata that sends an allowed index outside the buffer. The shape bounds each index number, but only the combination of shape, strides and base decides whether every address lands inside. For a nonempty shape, the smallest address is `o + Σⱼ min(0, (dⱼ − 1)·sⱼ)` and the largest is `o + Σⱼ max(0, (dⱼ − 1)·sⱼ)`. To derive these bounds, fix one axis: `iⱼ` ranges from 0 to `dⱼ − 1`. If `sⱼ > 0`, the term `iⱼ·sⱼ` increases from 0 to `(dⱼ − 1)·sⱼ`; if `sⱼ < 0`, it decreases between those endpoints. If `sⱼ = 0`, both endpoints give 0. Thus its minimum is `min(0, (dⱼ − 1)·sⱼ)` and its maximum is `max(0, (dⱼ − 1)·sⱼ)`. Each coordinate can be chosen independently, so all the minimizing endpoints can be selected together, and so can all the maximizing endpoints. Add those terms and the base `o` to obtain the two formulas. In a buffer of length `L`, require both `minimum ≥ 0` and `maximum ≤ L − 1`. If an axis has length 0, no address is read. Shape `()` has one address, `o`, so it still needs the bounds check.
4. *What is the smallest example?* Buffer `[10, 20, 30, 40, 50, 60]`, base 1, shape `(2, 2)`, strides `(3, 1)`: worked next.
5. *What is it not saying?* A view is not a copy. Reading through it costs no copying. Writing through a writable view changes its selected storage entry; another view sees that change only if it includes that entry. Two views of one buffer can select disjoint entries.

**By hand, every step.** Buffer `[10, 20, 30, 40, 50, 60]` (positions 0 to 5), base offset `o = 1`, shape `(2, 2)`, strides `(3, 1)`. List the entries of the view. This is Exercise 7.

1. The allowed indices of shape `(2, 2)` in row-major order: `(0,0), (0,1), (1,0), (1,1)`. (Index set of the previous part.)
2. `address(0,0) = 1 + 0·3 + 0·1 = 1`. The buffer holds 20 at position 1.
3. `address(0,1) = 1 + 0·3 + 1·1 = 2`. The buffer holds 30.
4. `address(1,0) = 1 + 1·3 + 0·1 = 4`. The buffer holds 50.
5. `address(1,1) = 1 + 1·3 + 1·1 = 5`. The buffer holds 60.
6. The view's rows are `[20, 30]` and `[50, 60]`.
7. Validity check: all strides are positive, so the smallest address is the base, 1. The largest is `1 + (2−1)·3 + (2−1)·1 = 5`. Both lie between 0 and the last buffer position, 5. Every address is inside.
8. Contiguity check: the row-major walk visits positions `1, 2, 4, 5`. Position 3 is skipped, so the visited positions are not consecutive. The view is valid and is **not row-major contiguous**.

Checking just the maximum would miss a backward walk out of the buffer. With length 6, base 2, shape `(4,)` and stride `−1`, the addresses are `2, 1, 0, −1`. The maximum 2 is allowed; the minimum −1 is not. In this storage model, −1 is outside the buffer, even though Python list indexing would interpret it as the last entry.

#### Idea 2: a slice is new metadata, and you can compute it

A **slice** `start:stop:step` on one axis selects the positions `start, start + step, start + 2·step, …` that stay strictly below `stop` for a positive step or strictly above it for a negative step. The stop is excluded. The NumPy manual ([Indexing on ndarrays](https://numpy.org/doc/stable/user/basics.indexing.html), v2.5): "The basic slice syntax is `i:j:k` where *i* is the starting index, *j* is the stopping index, and *k* is the step". A missing step means 1; a zero step is invalid. With a positive step, omitted start and stop cover the axis from its beginning. With a negative step, they start at the last index and continue backward through index 0. To fill in defaults and handle negative or out-of-range bounds, use `slice(start, stop, step).indices(axis_length)`. Its three returned numbers can be passed directly to `range`. For example, `slice(None, None, -1).indices(5)` gives `(4, -1, -1)`: positions 4 through 0. The normalized stop −1 is a sentinel before position 0. It is not the same as writing an explicit `-1` stop in the original slice, which refers to the last entry.

**Say it aloud.** Read `a[1::2, ::3]` symbol by symbol as "a, sliced: on axis zero from one to the end in steps of two; on axis one from the start to the end in steps of three". By meaning: "every second row starting at row 1, and every third column starting at column 0". For the `(4, 6)` array below, those are rows 1 and 3, columns 0 and 3. Do not read `a[1::2]` as "a one to two": the 2 is after the second colon, so it is the step, and the stop is missing.

**How to think about it.** Take one axis with stride `s`, in a view with base `o`. After normalizing the slice bounds with `.indices`, the slice `start::step` on that axis says: the new view's position `j` on this axis is the old position `start + j · step`. Put that into the address formula:

```text
o + (start + j·step)·s  =  (o + start·s) + j·(step·s)
```

The right-hand side has the same form as an address formula with a new base `o + start·s` and a new stride `step·s`. So:

- new base offset = old base + `start` × old stride of that axis;
- new stride of that axis = `step` × old stride;
- new length of that axis = how many of `start, start + step, …` are below `stop` for a positive step, or above `stop` for a negative step. For an empty selection, there are no entries, so its base and strides cannot affect a value. These formulas give valid mathematical metadata; they need not match the unused metadata NumPy chooses. Problem 5 reproduces the measured NumPy choice for empty slices.

No number in the buffer was read or moved to obtain these. An integer index on an axis (such as the `2` in `a[2]`) is the same calculation with the axis then removed: the base moves by `2 × stride` and an array result has one axis fewer. If plain integer indices consume every axis, NumPy returns a scalar value instead of an array view.

**By hand, every step.** Let `a` have shape `(4, 6)`, base offset 0, strides `(6, 1)`, and hold the values 0 to 23 so that each value equals its own position. Find the metadata and the values of `a[1::2, ::3]`.

1. Axis 0, slice `1::2`: start 1, step 2, no stop, so stop is the length 4. Selected rows: 1, then `1 + 2 = 3`, then `3 + 2 = 5`, which is not below 4. Two rows: 1 and 3. New length 2.
2. Axis 0 base change: `start × stride = 1 × 6 = 6`. New base so far: `0 + 6 = 6`.
3. Axis 0 new stride: `step × stride = 2 × 6 = 12`.
4. Axis 1, slice `::3`: start 0, step 3, stop 6. Selected columns: 0, 3, then 6 which is not below 6. Two columns: 0 and 3. New length 2.
5. Axis 1 base change: `0 × 1 = 0`. Base stays 6.
6. Axis 1 new stride: `3 × 1 = 3`.
7. Metadata of the view: shape `(2, 2)`, base offset 6, strides `(12, 3)`.
8. Values, by the address formula: `(0,0) → 6`, `(0,1) → 6 + 3 = 9`, `(1,0) → 6 + 12 = 18`, `(1,1) → 6 + 12 + 3 = 21`. Rows `[6, 9]` and `[18, 21]`.
9. Check by the other route, picking from the table directly: row 1 of `a` is `6 … 11`, and its columns 0 and 3 are 6 and 9. Row 3 is `18 … 23`, and its columns 0 and 3 are 18 and 21. The two routes agree.

A negative step walks backward. For `a[::-1, 1:5:2]` on the same `a`: on axis 0 a step of −1 with no start begins at the last row, 3, and goes down to row 0, so the base moves by `3 × 6 = 18` and the stride becomes `−1 × 6 = −6`. On axis 1, `1:5:2` selects columns 1 and 3: the base moves by `1 × 1 = 1` and the stride becomes `2 × 1 = 2`. Metadata: shape `(4, 2)`, base `18 + 1 = 19`, strides `(−6, 2)`. First row: positions 19 and 21. Second row: `19 − 6 = 13` and 15. This is the original text's "negative strides to walk backward".

**In Python, line by line.** First the lesson's list model, extended with a base offset.

<!-- run:061-07 -->
```python
from itertools import product

def read_view(buffer, shape, strides, base):
    rows = []
    for index in product(*(range(d) for d in shape)):
        address = base + sum(i * s for i, s in zip(index, strides))
        rows.append((index, address, buffer[address]))
    return rows

buffer = [10, 20, 30, 40, 50, 60]
for index, address, value in read_view(buffer, (2, 2), (3, 1), 1):
    print("index", index, "-> address", address, "-> value", value)

buffer = list(range(24))
print("a[1::2, ::3]  :", [v for _, _, v in read_view(buffer, (2, 2), (12, 3), 6)])
print("a[::-1, 1:5:2]:", [v for _, _, v in read_view(buffer, (4, 2), (-6, 2), 19)])
```

<!-- out:061-07 -->
```text
index (0, 0) -> address 1 -> value 20
index (0, 1) -> address 2 -> value 30
index (1, 0) -> address 4 -> value 50
index (1, 1) -> address 5 -> value 60
a[1::2, ::3]  : [6, 9, 18, 21]
a[::-1, 1:5:2]: [19, 21, 13, 15, 7, 9, 1, 3]
```

- `read_view` takes the four parts of the model: the buffer and the three pieces of metadata. For every allowed index it computes `base + Σ i·s` and reads the buffer there. It returns the index, the address and the value so that all three can be printed.
- The first loop prints the four lines of the hand calculation for Exercise 7: addresses 1, 2, 4, 5.
- `list(range(24))` is a buffer whose value at each position is the position. The last two lines read it with the metadata computed by hand for the two slices. `[v for _, _, v in ...]` keeps only the value from each triple; the underscore is a conventional name for "a part I am not using".

Now NumPy, where slicing produces exactly this metadata. NumPy does not print a base offset directly. The helper `element_offset` below recovers it: `__array_interface__["data"][0]` is the machine address where an array's first entry is kept, a number that changes on every run, so the helper never prints it; it prints only the difference between the view's address and the base array's address, divided by the item size. That difference is the base offset in entries and is the same on every run. [`np.shares_memory(x, y)`](https://numpy.org/doc/stable/reference/generated/numpy.shares_memory.html) answers the question "can `x` and `y` reach at least one common entry of a buffer?" with `True` or `False`.

<!-- run:061-08 -->
```python
import numpy as np

def element_offset(view, whole):
    start_view = view.__array_interface__["data"][0]
    start_whole = whole.__array_interface__["data"][0]
    return (start_view - start_whole) // whole.itemsize

a = np.arange(24).reshape(4, 6)
print("a: shape", a.shape, "element strides", tuple(s // a.itemsize for s in a.strides))

for text, v in [("a[1::2, ::3]", a[1::2, ::3]),
                ("a[2]", a[2]),
                ("a[:, 4]", a[:, 4]),
                ("a[::-1, 1:5:2]", a[::-1, 1:5:2])]:
    print(text, "| shape", v.shape, "| base offset", element_offset(v, a),
          "| element strides", tuple(s // a.itemsize for s in v.strides),
          "| shares memory with a:", np.shares_memory(v, a))
    print("   values:", v.tolist())

v = a[1::2, ::3]
v[0, 1] = -1
print("after v[0, 1] = -1, a[1, 3] is", a[1, 3], "and a.ravel()[9] is", a.ravel()[9])

whole = np.arange(6)
left, right = whole[:3], whole[3:]
left[0] = 99
print("disjoint views: left", left.tolist(), "| right", right.tolist(),
      "| shares memory:", np.shares_memory(left, right))
```

<!-- out:061-08 -->
```text
a: shape (4, 6) element strides (6, 1)
a[1::2, ::3] | shape (2, 2) | base offset 6 | element strides (12, 3) | shares memory with a: True
   values: [[6, 9], [18, 21]]
a[2] | shape (6,) | base offset 12 | element strides (1,) | shares memory with a: True
   values: [12, 13, 14, 15, 16, 17]
a[:, 4] | shape (4,) | base offset 4 | element strides (6,) | shares memory with a: True
   values: [4, 10, 16, 22]
a[::-1, 1:5:2] | shape (4, 2) | base offset 19 | element strides (-6, 2) | shares memory with a: True
   values: [[19, 21], [13, 15], [7, 9], [1, 3]]
after v[0, 1] = -1, a[1, 3] is -1 and a.ravel()[9] is -1
disjoint views: left [99, 1, 2] | right [3, 4, 5] | shares memory: False
```

- `a` has element strides `(6, 1)`: one row is six entries.
- For each of four selections the loop prints the shape, the base offset, the element strides and whether the result shares memory with `a`. Predict all four before reading the output. `a[1::2, ::3]`: shape `(2, 2)`, base 6, strides `(12, 3)`, as computed by hand. `a[2]`: an integer on axis 0 moves the base by `2 × 6 = 12` and removes the axis, leaving shape `(6,)`, strides `(1,)`. `a[:, 4]`: an integer on axis 1 moves the base by `4 × 1 = 4` and removes that axis, leaving shape `(4,)` with stride 6: one column is every sixth entry. `a[::-1, 1:5:2]`: base 19, strides `(−6, 2)`.
- Each of the four selection summaries ends with `True`: all four results share the original buffer. Basic indexing uses slices and integers, and can also include `None` (or `np.newaxis`) to insert a length-1 axis and `...` to fill in omitted whole-axis slices. Its array results are views. A plain integer for every axis, such as `a[1, 2]` for a matrix, instead returns a NumPy scalar.
- The write to `v[0, 1]` goes through the view. `v[0, 1]` is address `6 + 0·12 + 1·3 = 9`, which is `a[1, 3]` because `9 = 1·6 + 3`. After the write, `a[1, 3]` is −1. The write went to the shared buffer.
- The final example splits `whole` into positions 0–2 and 3–5. Writing `left[0]` changes position 0 only. `right` still reads `[3, 4, 5]`, and `np.shares_memory(left, right)` is `False`: sharing an underlying buffer does not imply overlapping selections.

A zero stride reuses one entry for every position on an axis. NumPy produces such views itself:

<!-- run:061-09 -->
```python
import numpy as np

row = np.arange(3)
tall = np.broadcast_to(row, (2, 3))
print(tall)
print("element strides:", tuple(s // row.itemsize for s in tall.strides))
print("shares memory with row:", np.shares_memory(tall, row), "| writeable:", tall.flags.writeable)
try:
    tall[0, 0] = 99
except ValueError as e:
    print(type(e).__name__, "->", e)
```

<!-- out:061-09 -->
```text
[[0 1 2]
 [0 1 2]]
element strides: (0, 1)
shares memory with row: True | writeable: False
ValueError -> assignment destination is read-only
```

`np.broadcast_to(row, (2, 3))` presents the three entries of `row` as a 2-by-3 array without copying. Its strides are `(0, 1)`: moving down a row moves zero positions, so both rows are the same three boxes. Index `(0, 1)` and index `(1, 1)` have the same address. This is an overlapping view in the original text's sense, and NumPy marks it read-only: a write to `tall[0, 0]` would also change `tall[1, 0]`, so NumPy refuses with `ValueError: assignment destination is read-only`. The next lesson is about what such repeated use does to derivatives.

**Picture.** Look first at the grid at the top: `a = arange(24).reshape(4, 6)`, each cell showing its flat position. The hatched cells are the entries of the view `a[1::2, ::3]`: rows 1 and 3, columns 0 and 3. Now look at the strip below: the same four boxes, 6, 9, 18 and 21, are hatched in the flat buffer. The solid arrow from position 0 to position 6 is the base offset. The dotted arrow from 6 to 9 is the view's stride along its axis 1 (three positions). The dashed arrow from 6 to 18 is its stride along its axis 0 (twelve positions). Conclude that the view is fully described by one starting place and two step lengths, and that the four hatched boxes belong to `a`'s buffer: there is no second set of boxes.

![A 4 by 6 grid of flat positions with rows 1 and 3, columns 0 and 3 highlighted, above the 24-box flat buffer with positions 6, 9, 18 and 21 highlighted and arrows marking base offset 6, stride 3 and stride 12](../../figures/061_slice_view.png)

**Common mistake.** Taking a slice, modifying it in place, and not expecting the original to change. This is the most common bug in array code, and here it is for real: the intent is to centre a working copy of the first row of a data table, leaving the table alone. Here `.mean()` computes the arithmetic mean: add the entries and divide by their count. For `[0, 1, 2, 3]`, add `0 + 1 = 1`, then `1 + 2 = 3`, then `3 + 3 = 6`. Divide by the four entries: `6 / 4 = 1.5`. **Centering** subtracts that mean from each entry: `0 − 1.5 = −1.5`, `1 − 1.5 = −0.5`, `2 − 1.5 = 0.5`, and `3 − 1.5 = 1.5`. The four results add to zero. Say `first.mean()` as "the arithmetic mean of first's entries".

<!-- run:061-10 -->
```python
import numpy as np

data = np.arange(12, dtype=float).reshape(3, 4)
first = data[0]
first -= first.mean()
print("BUG   first:", first)
print("BUG   data row 0 was changed too:", data[0], "| shares memory:", np.shares_memory(first, data))

data = np.arange(12, dtype=float).reshape(3, 4)
first = data[0].copy()
first -= first.mean()
print("FIX 1 first:", first, "| data row 0:", data[0], "| shares memory:", np.shares_memory(first, data))

data = np.arange(12, dtype=float).reshape(3, 4)
first = data[0]
first = first - first.mean()
print("FIX 2 first:", first, "| data row 0:", data[0], "| shares memory:", np.shares_memory(first, data))
```

<!-- out:061-10 -->
```text
BUG   first: [-1.5 -0.5  0.5  1.5]
BUG   data row 0 was changed too: [-1.5 -0.5  0.5  1.5] | shares memory: True
FIX 1 first: [-1.5 -0.5  0.5  1.5] | data row 0: [0. 1. 2. 3.] | shares memory: False
FIX 2 first: [-1.5 -0.5  0.5  1.5] | data row 0: [0. 1. 2. 3.] | shares memory: False
```

`data[0]` is basic indexing, so `first` is a view of row 0. `first -= first.mean()` is an **in-place** operation: it writes the result into the entries `first` already refers to, and those are entries of `data`'s buffer. Row 0 of the table becomes `[-1.5, -0.5, 0.5, 1.5]`. No error, no warning. How to notice: `np.shares_memory(first, data)` prints `True` before the modification; any time you are about to use `-=`, `+=`, `*=`, `/=`, `x[...] = ...` or a function's `out=` argument on an array you did not create yourself, ask where its buffer came from. Two repairs. Fix 1: `.copy()` makes a new buffer, and the manual says of a copy, "Changes made to the copy do not reflect on the original array." Fix 2: write `first = first - first.mean()`. The right-hand side builds a new array, and the assignment **rebinds** the name `first` to it ([lesson 033](../04_python/033_collections_mutation_and_copying.md) separates rebinding from mutation). `x -= y` mutates; `x = x - y` rebinds. They look like the same statement and differ in exactly the way that matters here.

**Why a researcher cares.** Views are how model code touches part of a tensor without copying it, and deliberate writes through views are how gradients are accumulated. In [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 120, the learned positional encoding's forward pass reads `self.params["W"][: self.T][None]`: a slice (the first `T` rows) and then `[None]`, which adds an axis of length 1 at the front; both are views, and no row is copied. Line 124, the backward pass, does `self.grads["W"][: self.T] += dout.sum(axis=0)`: an in-place add through a slice, on purpose, so that the first `T` rows of the stored gradient are updated. [Chapter 15, section 15.3](../../../tutorial/15_backprop_by_hand.md) explains both lines. The same mechanism used by accident corrupts a dataset, a cached activation or a parameter: a normalisation written as `batch -= mean` on a slice of the training array changes the training array, and every later epoch trains on altered data. Results that change when the order of two "read-only" steps is swapped are the usual symptom.

## Reshape preserves traversal order

To **reshape** an array from d to e in row-major order, require equal sizes ∏dⱼ=∏eₖ. Enumerate the original logical entries in row-major order and assign that same sequence to the new row-major indices. This definition concerns values; it does not promise a particular allocation strategy.

For flat values [1,2,3,4,5,6], shape (2,3) means rows [1,2,3] and [4,5,6]. Reshaping to (3,2) gives rows [1,2], [3,4], [5,6]. A canonical contiguous layout can implement this reshape by retaining the same storage and base while replacing shape and canonical strides.

A noncontiguous view requires more care. First enumerate its logical entries in the chosen order. Assigning new canonical strides to its original buffer may enumerate a different sequence. Materializing the enumerated values in a new flat list always implements our reshape definition; some particular layouts also permit a suitable metadata-only representation. Whether an array library promises a view, a copy, or an error belongs to that library's contract.

Empty shapes can reshape to other empty shapes: (0,3) and (2,0,5) both contain zero entries. They cannot reshape to (), whose size is one. A scalar can reshape to (1,1), preserving its single value while changing its number of axes.

### Step by step: reshape reads the same line with new axis lengths

The section above defines reshape by one sentence: list the entries in row-major order, then hand out that same list to the indices of the new shape in row-major order. This part works that sentence by hand, shows when it costs nothing (new metadata, same buffer), and separates reshape from the operation it is most often confused with.

#### Idea 1: what reshape keeps and what it changes

**Say it aloud.** Read "reshape from d to e" as "read the same row-major sequence of entries with the axis lengths e instead of d". Read `∏dⱼ = ∏eₖ` as "the product of the old lengths equals the product of the new lengths": "the two shapes hold the same number of entries". Do not say "reshape turns rows into columns". It does not: it cuts the same sequence into pieces of a different length.

**How to think about it.**

1. *What kind of object is reshape?* A function from arrays of shape `d` to arrays of shape `e`. It changes which index names which entry. It changes no value.
2. *What is preserved?* The row-major sequence: the first entry stays first, the second stays second. Equivalently, each entry keeps its flat position when the layout is contiguous.
3. *What is the requirement?* Equal counts. Six entries can be `(6,)`, `(2, 3)`, `(3, 2)`, `(1, 6)`, `(6, 1)`, `(1, 2, 3)`, and so on. They cannot be `(4,)` or `(2, 2)`.
4. *What is the smallest example?* `[1, 2, 3, 4, 5, 6]` as `(2, 3)` then as `(3, 2)`, below.
5. *What is it not saying?* It does not promise whether the result shares the buffer. For a row-major contiguous array new strides are enough. For other views (a transpose, a stepped slice) the entries may have to be copied. The next part shows a case.

**By hand, every step.** Flat values `[1, 2, 3, 4, 5, 6]` at positions 0 to 5.

1. Shape `(2, 3)` has strides `(3, 1)`. Row 0 is positions 0, 1, 2: `[1, 2, 3]`. Row 1 is positions 3, 4, 5: `[4, 5, 6]`. (Address formula, base 0.)
2. Reshape to `(3, 2)`. Check the counts: `2 · 3 = 6` and `3 · 2 = 6`. Equal, so the reshape is allowed.
3. Shape `(3, 2)` has strides `(2, 1)`. (Last stride 1; first stride is the length to its right, 2.)
4. Row 0 is positions 0, 1: `[1, 2]`. Row 1 is positions `2, 3`: `[3, 4]`. Row 2 is positions `4, 5`: `[5, 6]`.
5. Where did one particular entry go? The value 4 sits at flat position 3. Under `(2, 3)`: `3 = 1·3 + 0`, index `(1, 0)`. Under `(3, 2)`: `3 = 1·2 + 1`, index `(1, 1)`. Same position, different index.
6. Check by the definition: the row-major reading of the result, row by row, is `1, 2, 3, 4, 5, 6`, the same sequence as before.

The empty and scalar cases, by counts.

1. `(0, 3)` to `(2, 0, 5)`: `0 · 3 = 0` and `2 · 0 · 5 = 0`. Equal. Allowed; the result has no entries.
2. `(0, 3)` to `()`: the empty shape has `1` entry (empty product). `0 ≠ 1`. Not allowed.
3. `()` to `(1, 1)`: `1` and `1 · 1 = 1`. Equal. Allowed; the one value now has index `(0, 0)`.

**In Python, line by line.** NumPy's `reshape` follows this definition. The manual ([`numpy.reshape`](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html), v2.5): "'C' means to read / write the elements using C-like index order, with the last axis index changing fastest, back to the first axis index changing slowest." ("C-like order" is NumPy's name for row-major order, after the C language.) About the result it says: "This will be a new view object if possible; otherwise, it will be a copy."

<!-- run:061-11 -->
```python
import numpy as np

flat = np.array([1, 2, 3, 4, 5, 6])
a = flat.reshape(2, 3)
b = a.reshape(3, 2)
print("a:\n", a, sep="")
print("b:\n", b, sep="")
print("element strides a:", tuple(s // a.itemsize for s in a.strides),
      "| b:", tuple(s // b.itemsize for s in b.strides))
print("b shares memory with flat:", np.shares_memory(b, flat))
b[1, 1] = 40
print("after b[1, 1] = 40: flat =", flat, "| a[1, 0] =", a[1, 0])

c = flat.reshape(3, -1)
print("reshape(3, -1) has shape", c.shape)
try:
    flat.reshape(4)
except ValueError as e:
    print(type(e).__name__, "->", e)

empty = np.zeros((0, 3))
print("(0, 3) -> (2, 0, 5):", empty.reshape(2, 0, 5).shape)
try:
    empty.reshape(())
except ValueError as e:
    print(type(e).__name__, "->", e)
print("() -> (1, 1):", np.array(7.0).reshape(1, 1), "shape", np.array(7.0).reshape(1, 1).shape)
```

<!-- out:061-11 -->
```text
a:
[[1 2 3]
 [4 5 6]]
b:
[[1 2]
 [3 4]
 [5 6]]
element strides a: (3, 1) | b: (2, 1)
b shares memory with flat: True
after b[1, 1] = 40: flat = [ 1  2  3 40  5  6] | a[1, 0] = 40
reshape(3, -1) has shape (3, 2)
ValueError -> cannot reshape array of size 6 into shape (4,)
(0, 3) -> (2, 0, 5): (2, 0, 5)
ValueError -> cannot reshape array of size 0 into shape ()
() -> (1, 1): [[7.]] shape (1, 1)
```

- `flat.reshape(2, 3)` reads the six entries as two rows of three; `a.reshape(3, 2)` reads them as three rows of two. The printed rows match steps 1 and 4.
- The strides line shows the only thing that changed besides the shape: `(3, 1)` became `(2, 1)`.
- `np.shares_memory(b, flat)` is `True`: `b` is a view of the original six boxes. So `b[1, 1] = 40` writes flat position `1·2 + 1 = 3`; `flat` now shows 40 in place of 4, and `a[1, 0]`, the `(2, 3)` name for position 3, shows 40 too. Three names, one buffer.
- `flat.reshape(3, -1)`: the manual says "One shape dimension can be -1. In this case, the value is inferred from the length of the array and remaining dimensions." Six entries and a first length of 3 force the second to be 2. Say: "reshape to three by whatever fits".
- `flat.reshape(4)` fails: six entries cannot be read as four. The message names both numbers.
- The last three results are the empty and scalar cases worked by hand, including the refusal to turn zero entries into the one entry of shape `()`.

**Common mistake.** Using reshape where a transpose is meant, because the resulting shape is the same. The next snippet uses `.T`: for a two-axis array, `table.T` is its matrix transpose, with rows and columns exchanged. Thus `table.T[j, i]` reads `table[i, j]`. The next section derives the stride rule. In the comparison below, `wrong == right` compares corresponding entries and returns a Boolean array of the same shape. `.all()` asks whether every comparison is `True`; one `False` makes the answer `False`. The outer `bool(...)` converts NumPy's Boolean scalar to a Python Boolean. Say the whole expression as "do the two arrays agree at every entry?"

<!-- run:061-12 -->
```python
import numpy as np

table = np.array([[1, 2, 3],
                  [4, 5, 6]])
print("table (2 examples, 3 features):\n", table, sep="")
wrong = table.reshape(3, 2)
right = table.T
print("reshape(3, 2):\n", wrong, sep="")
print("transpose:\n", right, sep="")
print("same shape:", wrong.shape == right.shape, "| same values:", bool((wrong == right).all()))
print("feature 0 of both examples should be [1 4]; reshape row 0:", wrong[0], "| transpose row 0:", right[0])
```

<!-- out:061-12 -->
```text
table (2 examples, 3 features):
[[1 2 3]
 [4 5 6]]
reshape(3, 2):
[[1 2]
 [3 4]
 [5 6]]
transpose:
[[1 4]
 [2 5]
 [3 6]]
same shape: True | same values: False
feature 0 of both examples should be [1 4]; reshape row 0: [1 2] | transpose row 0: [1 4]
```

The table has one example per row and one feature per column. The goal is one feature per row. `reshape(3, 2)` gives shape `(3, 2)` and so does the transpose, so a shape check passes for both. But reshape's row 0 is `[1, 2]`: two features of the first example. The transpose's row 0 is `[1, 4]`: feature 0 of both examples. How to notice: a shape check cannot see this; print a small case with distinct values and check one entry whose answer you know. The repair: to change which axis means what, use a transpose (next part); use reshape only to merge neighbouring axes into one or split one axis into neighbours.

**Why a researcher cares.** Reshape is used to merge and split axes, and the row-major rule says exactly which entries end up together. In [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), lines 362 and 363, the loss flattens logits of shape `(B, T, V)` to `(N, V)` with `logits.reshape(-1, V)` and targets of shape `(B, T)` to `(N,)` with `targets.reshape(-1)`. Because both are flattened in row-major order, row `n = b·T + t` of the logits lines up with entry `n` of the targets. Line 266 splits the feature axis: `x.reshape(B, T, H, D // H)` cuts each length-`D` feature vector into `H` consecutive pieces, one per attention head, and that is correct because the feature axis `D` occupies the slot being replaced by `(H, D // H)`. Any axis can be split in place into adjacent axes. For an input shaped `(B, D, T)`, splitting the middle axis instead gives `(B, H, D // H, T)`, with `new[b, h, k, t] = old[b, h·(D // H) + k, t]`. [Chapter 15, section 15.8](../../../tutorial/15_backprop_by_hand.md) calls these "index permutations". A reshape that merges two axes that are not neighbours in the stored order mixes entries from different examples into one row; the shapes come out right and the model trains on scrambled data.

## Transpose permutes axes and their strides

For r axes, let p=(p₀,…,pᵣ₋₁) be a permutation of 0,…,r−1: every old axis occurs exactly once. Define the transposed array B by giving its axis k the old axis pₖ. Thus its shape is eₖ=d_{pₖ}, and output index j corresponds to the unique old index i satisfying

```text
i_{pₖ}=jₖ for every k.
```

Substitute these identities into the address formula:

```text
o + Σₐ iₐ sₐ = o + Σₖ jₖ s_{pₖ}.
```

Therefore a transpose view retains the storage and base, and permutes strides to s′ₖ=s_{pₖ}. This proves its value semantics without moving entries. The inverse permutation restores the original axes. For p=(2,0,1), its inverse is (1,2,0), since that lists the positions of old axes zero, one, and two in p.

Transpose shape (2,3) with strides (3,1). The result has shape (3,2), strides (1,3), and row-major logical values [1,4,2,5,3,6] when the original storage is [1,2,3,4,5,6]. Its rows differ from the reshape's rows. The transpose is generally not row-major contiguous, although it remains a valid view. Degenerate dimensions can make a transpose contiguous; equalities must be checked from addresses rather than inferred from the operation's name.

### Step by step: transpose swaps which axis is which, without moving a number

The section above shows that a transpose needs no copying: keep the buffer and the base offset, and put the strides in a new order. This part does that by hand for two and three axes, then shows the consequence that causes real bugs: a transpose can change the strides so that a particular later reshape requires a copy. Whether it copies depends on the input strides and the requested shape and traversal order. We use the default row-major order, `order="C"`, throughout.

Word used below: a **permutation** of `0, 1, …, r−1` is a rearrangement that uses each of those numbers exactly once. `(2, 0, 1)` is a permutation of `0, 1, 2`. `(2, 2, 1)` is not.

#### Idea 1: the transpose rule

**Say it aloud.** Read `eₖ = d_{pₖ}` symbol by symbol as "e sub k equals d sub p sub k". By meaning: "the new axis number k is the old axis number p sub k, so it has that old axis's length." Read `s′ₖ = s_{pₖ}` as "s prime sub k equals s sub p sub k": "the new axis k also takes that old axis's stride." Read `i_{pₖ} = jₖ` as "the old index number on axis p sub k is the new index number on axis k". For two axes with `p = (1, 0)`, say "B at row j, column i is A at row i, column j". Do not say "transpose reverses the data": no entry moves; the axes are relabelled.

**How to think about it.**

1. *What kind of object is `p`?* A tuple that answers, for each new axis, "which old axis are you?" The NumPy manual ([`numpy.transpose`](https://numpy.org/doc/stable/reference/generated/numpy.transpose.html), v2.5) says the same about its `axes` argument: "The i-th axis of the returned array will correspond to the axis numbered `axes[i]` of the input."
2. *What changes and what stays?* Shape and strides are reordered by `p`. Buffer and base offset stay.
3. *Why the same reordering for both?* A stride belongs to an axis: it is the distance that axis's index step moves. When an axis is moved to a new place in the tuple, its length and its stride move with it.
4. *What is the smallest example?* Two axes, `p = (1, 0)`: the matrix transpose of [lesson 023](../03_linear_algebra/023_matrices_and_linear_maps.md).
5. *What is it not saying?* It does not say the result is contiguous. After the reordering, the last stride is usually no longer 1.

**By hand, every step.** Two axes first. Buffer `[1, 2, 3, 4, 5, 6]`, shape `(2, 3)`, strides `(3, 1)`, `p = (1, 0)`.

1. New shape: `e₀ = d_{p₀} = d₁ = 3` and `e₁ = d_{p₁} = d₀ = 2`. Shape `(3, 2)`.
2. New strides: `s′₀ = s₁ = 1` and `s′₁ = s₀ = 3`. Strides `(1, 3)`.
3. Read the result in row-major order with the address formula, base 0: `(0,0) → 0·1 + 0·3 = 0`; `(0,1) → 0 + 3 = 3`; `(1,0) → 1`; `(1,1) → 1 + 3 = 4`; `(2,0) → 2`; `(2,1) → 2 + 3 = 5`.
4. The values at positions `0, 3, 1, 4, 2, 5` are `1, 4, 2, 5, 3, 6`. Rows: `[1, 4]`, `[2, 5]`, `[3, 6]`.
5. Check by the meaning of transpose: the columns of the original, `[1, 4]`, `[2, 5]`, `[3, 6]`, should be the rows of the result. They are.
6. Contiguity: the walk visits `0, 3, 1, 4, 2, 5`. Not consecutive. The transpose is a valid view that is not row-major contiguous.

Three axes. Shape `(2, 3, 4)`, strides `(12, 4, 1)`, `p = (2, 0, 1)`. This is Exercise 5.

1. New shape: `(d₂, d₀, d₁) = (4, 2, 3)`. (Rule `eₖ = d_{pₖ}` with `p₀ = 2`, `p₁ = 0`, `p₂ = 1`.)
2. New strides: `(s₂, s₀, s₁) = (1, 12, 4)`. (Rule `s′ₖ = s_{pₖ}`.)
3. Flat position of new index `j = (3, 1, 2)`: `3·1 + 1·12 + 2·4`.
4. Multiply: `3 + 12 + 8`.
5. Add: `23`.
6. Which old index is that? Use `i_{pₖ} = jₖ`: `i₂ = j₀ = 3`, `i₀ = j₁ = 1`, `i₁ = j₂ = 2`. Old index `(1, 2, 3)`.
7. Check with the old strides: `1·12 + 2·4 + 3·1 = 12 + 8 + 3 = 23`. Same position by both routes.
8. The inverse permutation `q` undoes `p`: `q` lists, for each old axis, the place where it ended up. Old axis 0 is at place 1 of `p = (2, 0, 1)`; old axis 1 is at place 2; old axis 2 is at place 0. So `q = (1, 2, 0)`.
9. Check the inverse: transposing shape `(4, 2, 3)` by `q = (1, 2, 0)` gives `(2, 3, 4)`, the shape we started from.

**In Python, line by line.** The list model first.

<!-- run:061-13 -->
```python
from itertools import product

def read(buffer, shape, strides):
    return [buffer[sum(i * s for i, s in zip(index, strides))]
            for index in product(*(range(d) for d in shape))]

def transpose_metadata(shape, strides, p):
    return tuple(shape[k] for k in p), tuple(strides[k] for k in p)

def inverse(p):
    q = [0] * len(p)
    for place, old_axis in enumerate(p):
        q[old_axis] = place
    return tuple(q)

buffer = [1, 2, 3, 4, 5, 6]
shape, strides = transpose_metadata((2, 3), (3, 1), (1, 0))
print("2 axes: shape", shape, "strides", strides, "values in row-major order", read(buffer, shape, strides))

p = (2, 0, 1)
shape, strides = transpose_metadata((2, 3, 4), (12, 4, 1), p)
j = (3, 1, 2)
print("3 axes: shape", shape, "strides", strides)
print("new index", j, "-> flat position", sum(a * b for a, b in zip(j, strides)))
q = inverse(p)
print("inverse of", p, "is", q)
print("undo:", transpose_metadata(shape, strides, q))
```

<!-- out:061-13 -->
```text
2 axes: shape (3, 2) strides (1, 3) values in row-major order [1, 4, 2, 5, 3, 6]
3 axes: shape (4, 2, 3) strides (1, 12, 4)
new index (3, 1, 2) -> flat position 23
inverse of (2, 0, 1) is (1, 2, 0)
undo: ((2, 3, 4), (12, 4, 1))
```

- `read` is the address formula with base 0, applied to every index in row-major order.
- `transpose_metadata` builds the new shape and the new strides by the two rules: `shape[k] for k in p` walks through the old axis numbers stored in `p` and picks `shape[k]`. Here `k` is already an old axis number. For `p = (2, 0, 1)`, it picks `shape[2]`, `shape[0]`, `shape[1]`, giving `(4, 2, 3)`. Applying `p` again as `shape[p[k]]` would wrongly give `(3, 4, 2)`. Say: "the shape at k, for k in p". It never touches the buffer.
- `inverse` walks through `p` with `enumerate`, which yields each place together with the value at that place. If old axis `old_axis` sits at place `place`, then `q[old_axis] = place`. That is step 8 of the hand calculation.
- The output repeats the hand results: `(3, 2)` with strides `(1, 3)` and values `1, 4, 2, 5, 3, 6`; `(4, 2, 3)` with strides `(1, 12, 4)`; position 23; inverse `(1, 2, 0)`; and the undo restoring `(2, 3, 4)` and `(12, 4, 1)`.

Now NumPy. `a.T` reverses the order of all axes (for two axes: the matrix transpose). `a.transpose(p)` or `np.transpose(a, p)` applies a permutation. The manual: "*a* with its axes permuted. A view is returned whenever possible." The attribute `a.flags["C_CONTIGUOUS"]` is `True` when the array is row-major contiguous.

<!-- run:061-14 -->
```python
import numpy as np

flat = np.array([1, 2, 3, 4, 5, 6])
a = flat.reshape(2, 3)
t = a.T
print("t:\n", t, sep="")
print("element strides a:", tuple(s // 8 for s in a.strides), "| t:", tuple(s // 8 for s in t.strides))
print("t shares memory with flat:", np.shares_memory(t, flat))
print("row-major contiguous? a:", a.flags["C_CONTIGUOUS"], "| t:", t.flags["C_CONTIGUOUS"])

x = np.arange(24).reshape(2, 3, 4)
y = x.transpose(2, 0, 1)
print("y shape", y.shape, "| element strides", tuple(s // 8 for s in y.strides))
print("y[3, 1, 2] =", y[3, 1, 2], "= x[1, 2, 3] =", x[1, 2, 3])
q = tuple(int(v) for v in np.argsort((2, 0, 1)))
print("inverse permutation:", q, "| y.transpose(q) equals x:", bool((y.transpose(q) == x).all()))

t[0, 1] = 400
print("after t[0, 1] = 400: flat =", flat)
```

<!-- out:061-14 -->
```text
t:
[[1 4]
 [2 5]
 [3 6]]
element strides a: (3, 1) | t: (1, 3)
t shares memory with flat: True
row-major contiguous? a: True | t: False
y shape (4, 2, 3) | element strides (1, 12, 4)
y[3, 1, 2] = 23 = x[1, 2, 3] = 23
inverse permutation: (1, 2, 0) | y.transpose(q) equals x: True
after t[0, 1] = 400: flat = [  1   2   3 400   5   6]
```

- `a.T` has the rows `[1, 4]`, `[2, 5]`, `[3, 6]`, element strides `(1, 3)`, and shares memory with `flat`: nothing was copied. (The `// 8` converts byte strides to element strides; the entries are 8-byte integers.)
- The contiguity line prints `True` for `a` and `False` for `t`. That warns us to examine the requested reshape; it does not prove that every reshape will copy.
- `x.transpose(2, 0, 1)` gives shape `(4, 2, 3)` and element strides `(1, 12, 4)`. `y[3, 1, 2]` prints 23, the same entry as `x[1, 2, 3]`, as worked by hand. (`x` was built with `arange`, so each value equals its flat position.)
- `np.argsort(p)` returns, for each value `0, 1, 2`, the place where it occurs in `p`. For a permutation that is the inverse permutation. Transposing `y` by it gives back `x`.
- The last line writes through the transpose. `t[0, 1]` is position `0·1 + 1·3 = 3`, so `flat` shows 400 at position 3.

**Picture.** There are three strips, and each is the same six-box buffer. Look at the arrows: they show the order in which a view reads the boxes when it is walked in row-major order, and under each box is the read number. Top strip: the original array, shape `(2, 3)`, reads the boxes left to right. Middle strip: the reshape to `(3, 2)` also reads left to right; reshape keeps the walk. Bottom strip: the transpose reads boxes 0, 3, 1, 4, 2, 5, jumping forward three and back two. The line above each strip lists the jumps. Conclude two things: a transpose does not move the boxes, it changes the walk; and this walk has nonconstant jumps `+3, −2, +3, −2, +3`, so it cannot become one axis with one fixed stride. Flattening this transpose in row-major order must copy. A constant jump such as `+2` does allow a view reshape, as the next snippet shows. Adding a length-1 axis to a transpose can also preserve a view.

![Three copies of a six-box buffer with arrows showing the reading order: left to right for the array and for its reshape, and the order 0, 3, 1, 4, 2, 5 for its transpose](../../figures/061_transpose_walk.png)

**Moving picture.** [One buffer, many views](../../viz/pages/061_one_buffer_many_views.html) The buffer [1, 2, 3, 4, 5, 6] stays fixed while reshape and transpose change the view above it. The larger slice example selects positions 6, 9, 18 and 21; a write of 40 through the six-value reshape changes its shared buffer and leaves a copy unchanged. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, index and write-value sliders, an operation choice and write and reset buttons, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute the position of index (1, 1) with base 6 and strides (12, 3).

**Common mistake.** Assuming that every reshape of a transposed array is still a view, and writing through it. Here is the bug for real, followed by the two ways NumPy lets you find it.

The last checks use `.base`, the object supplying an array's borrowed storage (`None` if it owns its storage), and `np.isscalar`, which tests whether a result is a scalar value. Predict those checks too; the explanation below shows why `.base` alone cannot settle sharing with `a`.

<!-- run:061-15 -->
```python
import numpy as np

a = np.arange(6).reshape(2, 3)

by_rows = a.reshape(6)
by_rows[0] = 100
print("write through a.reshape(6):    a[0, 0] =", a[0, 0], "| shares memory:", np.shares_memory(by_rows, a))

a = np.arange(6).reshape(2, 3)
by_cols = a.T.reshape(6)
print("a.T.reshape(6) reads", by_cols)
by_cols[0] = 100
print("write through a.T.reshape(6):  a[0, 0] =", a[0, 0], "| shares memory:", np.shares_memory(by_cols, a))

try:
    np.reshape(a.T, 6, copy=False)
except ValueError as e:
    print("copy=False ->", type(e).__name__, "->", e)

try:
    a.T.view(np.int32)
except ValueError as e:
    print("view(np.int32) ->", type(e).__name__, "->", e)

fixed = np.ascontiguousarray(a.T)
print("ascontiguousarray(a.T): contiguous", fixed.flags["C_CONTIGUOUS"],
      "| element strides", tuple(s // 8 for s in fixed.strides), "| shares memory with a:", np.shares_memory(fixed, a))

stepped = np.arange(12)[::2]
recut = stepped.reshape(2, 3)
expanded = a.T.reshape(3, 1, 2)
print("stepped: contiguous", stepped.flags["C_CONTIGUOUS"], "| values", stepped.tolist())
print("stepped reshape: strides", tuple(s // recut.itemsize for s in recut.strides),
      "| shares memory:", np.shares_memory(recut, stepped))
print("transpose plus singleton: strides", tuple(s // expanded.itemsize for s in expanded.strides),
      "| shares memory:", np.shares_memory(expanded, a))
print("a.T.base is a:", a.T.base is a, "| transpose shares memory:", np.shares_memory(a.T, a))
print("by_cols.base exists:", by_cols.base is not None, "| shares memory:", np.shares_memory(by_cols, a))
print("integer per axis gives scalar:", np.isscalar(a[1, 2]))
print("None and ellipsis: shape", a[None, ...].shape, "| shares memory:", np.shares_memory(a[None, ...], a))
```

<!-- out:061-15 -->
```text
write through a.reshape(6):    a[0, 0] = 100 | shares memory: True
a.T.reshape(6) reads [0 3 1 4 2 5]
write through a.T.reshape(6):  a[0, 0] = 0 | shares memory: False
copy=False -> ValueError -> Unable to avoid creating a copy while reshaping.
view(np.int32) -> ValueError -> To change to a dtype of a different size, the last axis must be contiguous
ascontiguousarray(a.T): contiguous True | element strides (2, 1) | shares memory with a: False
stepped: contiguous False | values [0, 2, 4, 6, 8, 10]
stepped reshape: strides (6, 2) | shares memory: True
transpose plus singleton: strides (1, 6, 3) | shares memory: True
a.T.base is a: False | transpose shares memory: True
by_cols.base exists: True | shares memory: False
integer per axis gives scalar: True
None and ellipsis: shape (1, 2, 3) | shares memory: True
```

Line by line. `a.reshape(6)` is a view (the array is contiguous), so writing `by_rows[0] = 100` changes `a[0, 0]` to 100. Then the same thing with the transpose in between: `a.T.reshape(6)` must produce the sequence `0, 3, 1, 4, 2, 5` on one axis. A one-axis view can only start somewhere and step by a fixed amount, and no single step visits `0, 3, 1, 4, 2, 5`. NumPy therefore copies the six values into a new buffer, without saying so. The write `by_cols[0] = 100` goes to the copy. `a[0, 0]` is still 0 and `shares memory` is `False`. The code has the same form as the first case and behaves in the opposite way. The manual describes this case: "in some cases where the array becomes non-contiguous (perhaps after a ndarray.transpose operation), the reshaping cannot be done by modifying strides and requires a copy."

The next two cases are counterexamples to "noncontiguous means reshape copies". `stepped` visits `0, 2, 4, 6, 8, 10`, so a `(2, 3)` view needs element strides `(6, 2)`. The transpose can keep its `(3, 2)` axes and insert a length-1 axis: `.reshape(3, 1, 2)` shares storage too. Its printed element strides are `(1, 6, 3)` here; the middle stride never affects an address because that index is always 0.

How to notice. (1) Ask NumPy to refuse to copy: `np.reshape(a.T, 6, copy=False)`. The manual says of `copy`: "For `False` it raises a `ValueError` if a copy cannot be avoided." The error printed above is that refusal. (2) Check `np.shares_memory(result, original)` after any reshape whose result you intend to write through. The attribute `.base` names the object that supplies an array's borrowed storage; it is `None` if the array owns its storage. It need not name the immediate parent expression. The printed `a.T.base is a` is false even though the transpose shares storage with `a`. A reshape that copied can also return a view of an internal copy: `by_cols.base is not None` is true, yet `by_cols` shares no memory with `a`. Use `np.shares_memory` to answer the question about those two specific arrays. The second error in the output is "a transposed array that cannot be viewed" in another form: `.view(np.int32)` asks to reread the same bytes as 4-byte integers, which requires the last axis to be laid out consecutively, and for the transpose it is not.

The repair depends on the intent. If you want a writable alias of `a`, write through `a` or `a.T` directly (a basic slice of the transpose is a view; direct indexed assignment writes into it). If you want an independent, contiguous array with the transposed layout, say so: `np.ascontiguousarray(a.T)` or `a.T.copy()`. The `ascontiguousarray` output line shows the result for this transpose: contiguous, canonical strides `(2, 1)`, and no shared memory. In general, `ascontiguousarray` can return an already contiguous input unchanged; use `.copy()` when independence is required.

**Why a researcher cares.** Multi-head attention is a reshape, then a transpose, and on the way back a transpose, then a reshape. Open [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), lines 264 to 271. `split_heads` does `x.reshape(B, T, H, D // H).transpose(0, 2, 1, 3)`: split the feature axis into heads, then move the head axis in front of the time axis, giving `(B, H, T, Dk)`. For a contiguous `(B, T, D)` input, both steps are views. `merge_heads` does `x.transpose(0, 2, 1, 3).reshape(B, T, H * Dk)`: move the head axis back, then merge the last two axes. Whether this reshape copies depends on the incoming strides. Merging the result of `split_heads` directly can be a view because the second transpose restores the original layout. With a fresh contiguous `(B, H, T, Dk)` array and multiple heads and tokens, as in Problem 6, the merge copies. Both allocation outcomes can be correct: check which entries are grouped, then check sharing if a write depends on it. The order matters: `x.reshape(B, T, H * Dk)` without the transpose first would have the right shape and would hand each token a mixture of other tokens' head outputs. [Chapter 15, section 15.8](../../../tutorial/15_backprop_by_hand.md) derives the backward pass of this pair from the fact that both are bijections on indices. Problem 6 in "More practice" below runs the wrong order and shows the damage.

## Aliases share effects while copies preserve a snapshot

A **view** in this reference model is metadata referring to an existing backing list. Two views are **aliases** when they can access the same stored entry. Mutating that entry through either address affects what the other reads. Creating another tuple of metadata does not copy the numbers. Rebinding a name to another list, however, does not replace the list still referenced by an existing view.

A copy made by enumerating values into a fresh list owns an independent sequence of slots. For the immutable integer elements used here, later replacement of an original slot leaves the copy unchanged. A shallow list copy of mutable nested objects would still share those objects; copying slots and recursively copying object graphs are different operations.

### Step by step: who else can see this write?

For the nonempty array results below, ask whether the result is an **alias** of existing storage (a write to an overlapping entry is seen through both arrays), or a **copy** (a snapshot with its own storage). Indexing can also return a scalar, as seen above. This part first shows the distinction with plain Python lists, where it was introduced in [lesson 033](../04_python/033_collections_mutation_and_copying.md), then goes through the two remaining kinds of NumPy indexing, boolean masks and integer arrays, which copy on a read, and the bugs on each side.

#### Idea 1: alias, rebinding and copy with plain lists

**Say it aloud.** "Two names are aliases when they refer to the same storage: writing through one changes what the other reads." "A copy has its own storage: later writes to the original do not reach it." "Rebinding a name makes the name refer to something else; it changes no storage." Do not say "b equals a, so b is a copy of a": in Python `b = a` gives the same object a second name.

**How to think about it.**

1. *What kind of statement is `b = a`?* A binding of a name. No list is created.
2. *What kind of statement is `a[0] = 99`?* A mutation of the object that `a` refers to. Every name for that object sees it.
3. *What kind of statement is `a = [7, 8, 9]`?* A rebinding of the name `a`. The old list still exists if another name refers to it, and is unchanged.
4. *What does a copy copy?* One level. `list(a)` or `a.copy()` makes a new outer list whose slots refer to the same inner objects. For numbers that is enough, because numbers cannot be mutated. For a list of lists, the inner lists are still shared. This is the original text's "A shallow list copy of mutable nested objects would still share those objects".
5. *What question settles every case?* "Do these objects reach the entry I intend to change?" For the flat lists of numbers below, `x is y` tests whether both names refer to the same list. For NumPy arrays, `np.shares_memory(x, y)` tests whether their selections overlap at all. A `True` result does not say that every entry overlaps.

**In Python, line by line.**

<!-- run:061-16 -->
```python
a = [1, 2, 3]
alias = a
snapshot = list(a)
a[0] = 99
print("after a[0] = 99:  a =", a, "| alias =", alias, "| snapshot =", snapshot)
print("alias is a:", alias is a, "| snapshot is a:", snapshot is a)

a = [7, 8, 9]
print("after rebinding a: a =", a, "| alias =", alias)

nested = [[1, 2], [3, 4]]
shallow = list(nested)
nested[0][0] = 99
print("shallow copy of nested lists:", shallow, "| outer lists are the same object:", shallow is nested,
      "| inner lists are the same object:", shallow[0] is nested[0])
```

<!-- out:061-16 -->
```text
after a[0] = 99:  a = [99, 2, 3] | alias = [99, 2, 3] | snapshot = [1, 2, 3]
alias is a: True | snapshot is a: False
after rebinding a: a = [7, 8, 9] | alias = [99, 2, 3]
shallow copy of nested lists: [[99, 2], [3, 4]] | outer lists are the same object: False | inner lists are the same object: True
```

- `alias = a` gives the list a second name. `snapshot = list(a)` builds a new list with the same three numbers.
- `a[0] = 99` mutates the one list that `a` and `alias` share. The printed line shows 99 through both names and the old 1 in `snapshot`. `alias is a` is `True`: one object. `snapshot is a` is `False`: two objects.
- `a = [7, 8, 9]` rebinds `a` to a new list. `alias` still refers to the old list `[99, 2, 3]`. This is the original text's "Rebinding a name to another list, however, does not replace the list still referenced by an existing view".
- The last block copies a list of lists one level deep. The outer lists are different objects, but slot 0 of both refers to the same inner list, so the write `nested[0][0] = 99` shows up in `shallow`.

#### Idea 2: boolean masks and integer arrays use advanced indexing, which copies on a read

Two more ways to index a NumPy array. The manual ([Indexing on ndarrays](https://numpy.org/doc/stable/user/basics.indexing.html)) groups them as **advanced indexing**: it "is triggered when the selection object, *obj*, is a non-tuple sequence object, an ndarray (of data type integer or bool), or a tuple with at least one sequence object or ndarray (of data type integer or bool)."

- A **boolean mask** is an array of `True`/`False` values. A full-shape mask matches every axis of the array: `a[mask]` returns the selected entries on one axis, in row-major order. A mask can instead match only the leading axes, leaving all remaining axes intact. For a `(2, 3)` matrix, a row mask of shape `(2,)` such as `np.array([True, False])` selects the whole first row and returns shape `(1, 3)`. Both forms copy on a read.
- **Integer-array indexing** gives the positions to take as lists or arrays of integers. `a[[2, 0, 0]]` takes rows 2, 0 and 0 (a row may be taken twice). With one list per axis, `a[[0, 1], [2, 0]]` pairs them up: it takes the entries at `(0, 2)` and `(1, 0)`.

**Say it aloud.** Read `a[a > 2]` as "a where a is greater than two": "the entries of a for which the test is true, in row-major order". Read `a[[0, 1], [2, 0]]` as "a at rows zero, one paired with columns two, zero": "the entry at (0, 2) and the entry at (1, 0)". Do not read it as "rows 0 and 1, columns 2 and 0" in the sense of a 2-by-2 block; the lists are paired position by position, not crossed.

**How to think about it.**

1. *Which indexing syntax was used?* A basic slice produces an array view. A boolean mask or integer list/array uses advanced indexing, which copies on a read even if the selected positions happen to be evenly spaced. Strides explain whether a view could represent the selection; syntax decides whether NumPy actually returns one. The mask and flat slice below select identical values but have different sharing results.
2. *What shape does the result have?* For a full-shape mask: one axis, of length equal to the number of `True` values. For a mask matching leading axes: that count followed by the untouched trailing axis lengths. For two equal-length integer lists indexing both axes of a matrix: shape `(n,)`, where `n` is the list length. If the same lists index the first two axes of an array with more axes, the untouched trailing lengths follow that selection axis. For shape `(2, 3, 4)`, `a[[0, 1], [2, 0]]` has shape `(2, 4)`. For one integer list on axis 0 of length `n`: `n` rows, the other axes unchanged.
3. *Reading against writing.* `b = a[mask]` copies out. But `a[mask] = 0`, with the indexing on the left of `=`, is an assignment into `a`: it writes into `a`'s own buffer at the selected positions. Same brackets, different statement.
4. *What would break it?* A repeated index in an in-place update. `a[[1, 1]] += 1` reads `a[1]` twice, adds one to each copy, and writes both results back to the same place, so the entry goes up by one, not two.

**By hand, every step.** Let `a` be `arange(6).reshape(2, 3)`, rows `[0, 1, 2]` and `[3, 4, 5]`. Predict each result.

1. `a > 2` tests each entry: row 0 gives `False, False, False`; row 1 gives `True, True, True`. (Comparison applied entry by entry.)
2. `a[a > 2]`: walk the mask in row-major order and keep the entries at `True`: `3, 4, 5`. Shape `(3,)`.
3. `a[[1, 0, 1]]`: rows 1, 0, 1 in that order: `[3, 4, 5]`, `[0, 1, 2]`, `[3, 4, 5]`. Shape `(3, 3)`.
4. `a[[0, 1], [2, 0]]`: pair the lists: first pair `(0, 2)`, second pair `(1, 0)`. Entries: `a[0, 2] = 2` and `a[1, 0] = 3`. Result `[2, 3]`. Shape `(2,)`.
5. `a[:, [2, 0]]`: a slice on axis 0 (all rows) and a list on axis 1 (columns 2 then 0): rows `[2, 0]` and `[5, 3]`. Shape `(2, 2)`.
6. Check item 4 with flat positions: `(0, 2) → 0·3 + 2 = 2` and `(1, 0) → 1·3 + 0 = 3`; the buffer holds its own positions, so the values are 2 and 3.
7. Now use `cube = arange(24).reshape(2, 3, 4)`. The same pairs select `cube[0, 2, :]` and `cube[1, 0, :]`. Their starting positions are `0·12 + 2·4 = 8` and `1·12 + 0·4 = 12`. The final axis remains: the selected rows are `[8, 9, 10, 11]` and `[12, 13, 14, 15]`, giving shape `(2, 4)`.

**In Python, line by line.**

<!-- run:061-17 -->
```python
import numpy as np

a = np.arange(6).reshape(2, 3)
mask = a > 2
print("mask:\n", mask, sep="")
picks = [("a[mask]", a[mask]),
         ("a[[1, 0, 1]]", a[[1, 0, 1]]),
         ("a[[0, 1], [2, 0]]", a[[0, 1], [2, 0]]),
         ("a[:, [2, 0]]", a[:, [2, 0]]),
         ("a[:, 2:0:-2]  (stop excluded)", a[:, 2:0:-2]),
         ("a[:, 2::-2]  (same columns as the integer list)", a[:, 2::-2]),
         ("a[row_mask]", a[np.array([True, False])])]
for text, result in picks:
    print(text, "| shape", result.shape, "| values", result.tolist(),
          "| shares memory with a:", np.shares_memory(result, a))

cube = np.arange(24).reshape(2, 3, 4)
paired = cube[[0, 1], [2, 0]]
print("paired lists on three axes: shape", paired.shape, "| values", paired.tolist())

selected = a[mask]
selected[:] = 0
print("after selected[:] = 0:  a =", a.tolist())
a[mask] = 0
print("after a[mask] = 0:      a =", a.tolist())

grid = np.arange(20).reshape(4, 5)
regular_mask = grid[grid % 3 == 0]
regular_slice = grid.ravel()[::3]
print("regular positions:", regular_mask.tolist(), "| same values:", np.array_equal(regular_mask, regular_slice))
print("regular mask shares memory:", np.shares_memory(regular_mask, grid),
      "| regular slice shares memory:", np.shares_memory(regular_slice, grid))
```

<!-- out:061-17 -->
```text
mask:
[[False False False]
 [ True  True  True]]
a[mask] | shape (3,) | values [3, 4, 5] | shares memory with a: False
a[[1, 0, 1]] | shape (3, 3) | values [[3, 4, 5], [0, 1, 2], [3, 4, 5]] | shares memory with a: False
a[[0, 1], [2, 0]] | shape (2,) | values [2, 3] | shares memory with a: False
a[:, [2, 0]] | shape (2, 2) | values [[2, 0], [5, 3]] | shares memory with a: False
a[:, 2:0:-2]  (stop excluded) | shape (2, 1) | values [[2], [5]] | shares memory with a: True
a[:, 2::-2]  (same columns as the integer list) | shape (2, 2) | values [[2, 0], [5, 3]] | shares memory with a: True
a[row_mask] | shape (1, 3) | values [[0, 1, 2]] | shares memory with a: False
paired lists on three axes: shape (2, 4) | values [[8, 9, 10, 11], [12, 13, 14, 15]]
after selected[:] = 0:  a = [[0, 1, 2], [3, 4, 5]]
after a[mask] = 0:      a = [[0, 1, 2], [0, 0, 0]]
regular positions: [0, 3, 6, 9, 12, 15, 18] | same values: True
regular mask shares memory: False | regular slice shares memory: True
```

- `mask = a > 2` is an array of the same shape as `a` holding `True` or `False` in each place.
- The loop prints the four selections worked by hand, then two slices and a row mask. The first four and the row mask do not share storage with `a`; both slices do.
- `a[:, 2:0:-2]` excludes its stop 0, so it selects column 2 only: `[[2], [5]]`. Omitting the stop in `a[:, 2::-2]` includes column 0, giving `[[2, 0], [5, 3]]`, the same values as `a[:, [2, 0]]` but as a view.
- `a[np.array([True, False])]` keeps the first row and all three columns: shape `(1, 3)`. A row mask does not flatten the columns.
- The paired lists on `cube` consume its first two axes. The untouched length-4 axis remains, as worked in step 7.
- The final comparison uses a fresh 4-by-5 grid. Its mask selects `0, 3, 6, 9, 12, 15, 18`, exactly the values of `grid.ravel()[::3]`. The mask copies; the basic slice shares memory. Regular spacing alone does not predict allocation.
- `selected = a[mask]` copies three values out. `selected[:] = 0` sets every entry of that copy to zero (`[:]` means "all entries of this array, in place"). `a` is printed unchanged.
- `a[mask] = 0` is an assignment into `a`. Now `a`'s own entries greater than 2 are zero.

In-place updates with a repeated index:

<!-- run:061-18 -->
```python
import numpy as np

counts = np.zeros(5, dtype=int)
ids = np.array([1, 1, 3, 1])
counts[ids] += 1
print("counts[ids] += 1      ->", counts)

counts = np.zeros(5, dtype=int)
np.add.at(counts, ids, 1)
print("np.add.at(counts, ..) ->", counts)

counts = np.zeros(5, dtype=int)
for i in ids:
    counts[i] += 1
print("plain loop            ->", counts)
```

<!-- out:061-18 -->
```text
counts[ids] += 1      -> [0 1 0 1 0]
np.add.at(counts, ..) -> [0 3 0 1 0]
plain loop            -> [0 3 0 1 0]
```

- `counts[ids] += 1` is carried out as: read `counts[ids]` (a copy, `[0, 0, 0, 0]`), add one to each (`[1, 1, 1, 1]`), write the results back to positions 1, 1, 3, 1. Position 1 is written three times with the same value 1. The manual describes this exact surprise: "the value of the array at `x[1] + 1` is assigned to `x[1]` three times, rather than being incremented 3 times."
- `np.add.at(counts, ids, 1)` performs the additions one at a time on the array itself. The manual ([`numpy.ufunc.at`](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.at.html), v2.5): "results are accumulated for elements that are indexed more than once." Position 1 becomes 3.
- The plain loop is the reference: it does what the words "add one for every id" mean. It agrees with `np.add.at`.

**Picture.** Four copies of the same 4-by-5 array, each cell labelled with its flat position, with a different selection hatched in each. Left two panels (hatch `//`): a basic slice `a[1:3, 1:4]` and a stepped slice `a[::2, ::-2]`. Under each is its base offset and element strides; these basic slices return views. Right two panels (hatch `xx`): a boolean mask `a[a % 3 == 0]` and paired integer lists `a[[0, 3, 3], [1, 4, 0]]`. The mask selects flat positions `0, 3, 6, 9, 12, 15, 18`: a perfectly regular step of 3. A flat slice could describe that walk, but mask syntax still copies. The integer lists pick positions `1, 19, 15` in that order and copy too. Conclude: these basic slices give views; advanced indexing gives copies even when the positions happen to be regular.

![Four 4 by 5 grids of flat positions: a basic slice and a stepped slice marked as views with their offsets and strides, and a boolean mask and an integer-array selection marked as copies](../../figures/061_index_kinds.png)

**Common mistake.** The reverse of the view bug: modifying a selection that is a copy, and expecting the original to change. It is in snippet 061-17: `selected = a[mask]` followed by `selected[:] = 0` left `a` untouched. In real code this looks like `bad_rows = data[data[:, 0] < 0]` followed by `bad_rows *= -1`, with `data` then used as if it had been repaired. How to notice: `np.shares_memory(selected, a)` is `False`; or ask "is there a list, an integer array or a mask inside the brackets?" and if so, the result is a copy. The repair: assign through the original with the selection on the left of the equals sign, `a[mask] = 0` or `data[rows] *= -1`, and use `np.add.at` when positions can repeat.

**Why a researcher cares.** Embedding lookup and the cross-entropy loss are integer-array indexing, and both of the traps above occur in them. In [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 77, the embedding's forward pass is `self.params["W"][ids]`: integer-array indexing that copies one row of the table for every token id, giving shape `(B, T, D)`. Line 83, its backward pass, is `np.add.at(self.grads["W"], self.ids, dout)`: a token id that appears several times must receive the sum of all its gradients, and the comment above that line says plain `+=` would not do it. [Chapter 15, section 15.3](../../../tutorial/15_backprop_by_hand.md) calls this "The trap". Line 367 forms `shifted` by subtracting each row's largest logit (a score before conversion to probabilities). Line 368 selects one shifted logit per row with paired integer arrays, `shifted[np.arange(len(t)), safe_t]`. It negates that selected score and adds `np.log(np.exp(shifted).sum(-1))`, the logarithm of the row's sum of exponentials, to obtain the negative log-probability. Line 375 takes `self.p.copy()` before line 376 subtracts 1 at the target positions, so that the cached probabilities are not modified. A model whose rare tokens learn normally and whose frequent tokens learn too slowly is what the `+=` bug looks like from outside: the repeated ids each lost all but one of their gradient contributions.

## Mental model

Think of a shape as legal coordinates, and strides as a route from coordinates to storage positions. Reshape preserves a declared traversal; transpose changes which coordinate names each axis. This model explains value access and aliasing. It does not establish a library's allocation policy, alignment, memory ownership, element representation, or execution speed.

## Speaking the language

Read shape (2,3,4) as “two by three by four,” then name the three axis meanings. Read sⱼ as “element stride along axis j,” and state its unit. Say “one scalar entry indexed by the empty tuple,” “zero entries because an axis is empty,” “same backing list,” and “new list of copied integer values.” Repair “a two-axis array has matrix rank two”: the two uses of rank describe different properties.

## Translation practice

Translate the address formula into functions. `product` below enumerates the Cartesian product of the supplied ranges; with no ranges it yields the single empty tuple, and with an empty range it yields no tuples. The starred argument in `product(*(range(d) for d in shape))` unpacks the generated range objects into separate positional arguments. For shape `(2,3)`, this is `product(range(2), range(3))`; passing one generator without the star would instead give product one iterable of range objects. The ranges describe coordinates without constructing all coordinate tuples in advance. Predict every line before executing, especially which display changes after the write.

```python
from itertools import product

def row_strides(shape):
    if any(type(d) is not int or d < 0 for d in shape):
        raise ValueError("shape lengths must be nonnegative integers")
    strides = [0] * len(shape)
    step = 1
    for axis in range(len(shape) - 1, -1, -1):
        strides[axis] = step
        step *= shape[axis]
    return tuple(strides)

def offset(shape, strides, index):
    if len(index) != len(shape) or len(strides) != len(shape):
        raise ValueError("one index and stride per axis required")
    if any(type(i) is not int or not 0 <= i < d
           for i, d in zip(index, shape)):
        raise IndexError("index outside shape")
    return sum(i * s for i, s in zip(index, strides))

def logical_values(storage, shape, strides):
    return [storage[offset(shape, strides, index)]
            for index in product(*(range(d) for d in shape))]

storage = list(range(6))
shape = (2, 3)
strides = row_strides(shape)
trans_shape = (3, 2)
trans_strides = (strides[1], strides[0])
snapshot = logical_values(storage, trans_shape, trans_strides)
print("shape", shape, "strides", strides)
print("transpose", trans_shape, "strides", trans_strides)
print("row order", logical_values(storage, shape, strides))
print("transpose order", snapshot)
storage[offset(trans_shape, trans_strides, (1, 1))] = 99
print("after write", logical_values(storage, shape, strides))
print("copy", snapshot)
new_shape = (3, 2)
new_strides = row_strides(new_shape)
print("reshape rows", [[storage[offset(new_shape, new_strides, (i, j))]
                         for j in range(2)] for i in range(3)])
print("scalar", logical_values([7], (), ()))
print("empty", logical_values([], (2, 0, 3), row_strides((2, 0, 3))))
```

Expected output:

```text
shape (2, 3) strides (3, 1)
transpose (3, 2) strides (1, 3)
row order [0, 1, 2, 3, 4, 5]
transpose order [0, 3, 1, 4, 2, 5]
after write [0, 1, 2, 3, 99, 5]
copy [0, 3, 1, 4, 2, 5]
reshape rows [[0, 1], [2, 3], [99, 5]]
scalar [7]
empty []
```

The assignment replaces position four in the shared list. `snapshot` is a separately constructed list, so its displayed four remains four. The functions deliberately use base offset zero and previously justified layouts; `offset` is not a complete validator for arbitrary storage metadata. Explain why replacing transpose strides by canonical strides would change the values read, even though its shape remained (3,2).

### Step by step: the reference program, replayed in NumPy

The program above builds the lesson's model from a Python list and three functions. The snippet below produces the same nine facts with NumPy, so that each line of the reference program can be matched with the NumPy operation that does the same job. Predict the output from the reference program's expected output before running it.

<!-- run:061-19 -->
```python
import numpy as np

storage = np.arange(6)
a = storage.reshape(2, 3)
t = a.T
snapshot = t.reshape(6)
print("shape", a.shape, "strides", tuple(s // 8 for s in a.strides))
print("transpose", t.shape, "strides", tuple(s // 8 for s in t.strides))
print("row order", a.reshape(6).tolist())
print("transpose order", snapshot.tolist())
t[1, 1] = 99
print("after write", a.reshape(6).tolist())
print("copy", snapshot.tolist())
print("reshape rows", a.reshape(3, 2).tolist())
print("scalar", np.array(7).reshape(1).tolist())
print("empty", np.zeros((2, 0, 3), dtype=int).reshape(0).tolist())
print("snapshot shares memory with storage:", np.shares_memory(snapshot, storage))
```

<!-- out:061-19 -->
```text
shape (2, 3) strides (3, 1)
transpose (3, 2) strides (1, 3)
row order [0, 1, 2, 3, 4, 5]
transpose order [0, 3, 1, 4, 2, 5]
after write [0, 1, 2, 3, 99, 5]
copy [0, 3, 1, 4, 2, 5]
reshape rows [[0, 1], [2, 3], [99, 5]]
scalar [7]
empty []
snapshot shares memory with storage: False
```

- `storage.reshape(2, 3)` plays the part of `shape = (2, 3)` with `row_strides(shape)`; `a.T` plays the part of `trans_shape` and `trans_strides`. The first two printed lines equal the reference program's.
- `snapshot = t.reshape(6)` plays the part of `logical_values(storage, trans_shape, trans_strides)`: the transpose read in row-major order. Because this transpose's walk `0, 3, 1, 4, 2, 5` cannot be represented by one fixed stride, flattening it copies, which is what the reference program's list comprehension does too. The last printed line confirms it: `False`.
- `t[1, 1] = 99` is the write through the transposed view: address `1·1 + 1·3 = 4`. The "after write" line shows 99 at position 4 of the shared buffer, and the "copy" line shows the snapshot still holding 4.
- The answer to the question that closes the section: canonical strides for shape `(3, 2)` are `(2, 1)`, which read positions `0, 1, 2, 3, 4, 5` in order. That is the reshape (the "reshape rows" line), not the transpose, whose strides `(1, 3)` read positions `0, 3, 1, 4, 2, 5`. The shape is the same; the strides decide which entry each index means.

## Exercises

1. Give the number of axes and entries for (), (1,), (0,), and (2,0,3). Why are the first and third not interchangeable?
2. Find canonical strides for (2,3,4), encode index (1,0,2), and decode flat position 17.
3. Decode position four for shape (3,2). Explain why the quotient/remainder construction proves uniqueness, not just existence.
4. Starting with rows [1,2,3] and [4,5,6], give the (3,2) reshape and the transpose. State what each preserves.
5. Permute shape (2,3,4) by p=(2,0,1). Give new shape, strides, inverse permutation, and the old flat position of new index (3,1,2).
6. A fixed-width buffer has four-byte elements, base byte address 1000, and shape (3,5). Give canonical element and byte strides and the byte address of index (2,4).
7. A backing list is [10,20,30,40,50,60]. With base offset one, shape (2,2), and strides (3,1), list the logical rows. Is their row-major traversal contiguous?
8. For storage [0,1,2,3,4,5], mutate transpose index (1,0) to 42. Which original (2,3) index changes? Would a previously materialized integer snapshot change?
9. Can (0,3) reshape to (2,0,5), to (), or to (1,)? Justify by counts, including the empty product.
10. Show that shape (2,2) with strides (1,1) overlaps. Contrast shape (2,1) with strides (1,0): does that layout overlap or fail row-major contiguity?
11. Explain why the offset formula alone must not accept index (0,3) for shape (2,3), even though its computed flat position lies inside six-entry storage.
12. A function receives a transposed view and is required to return its row-major reshape as independent storage. Describe an algorithm that always preserves the requested values. What fact permits a metadata-only reshape for the original canonical contiguous input?

## Worked solutions

1. Respectively: zero axes and one entry; one axis and one entry; one axis and zero entries; three axes and zero entries. A scalar has the legal index (), while an empty axis supplies no legal coordinate.
2. Strides (12,4,1). The encoded position is 12+0+2=14. Dividing 17 successively by twelve and four gives index (1,1,1).
3. Four divided by two gives quotient two and remainder zero, hence (2,0). Division with remainder is unique; recursively unique suffix decoding therefore cannot produce a second index for the same position.
4. Reshape: [[1,2],[3,4],[5,6]]. Transpose: [[1,4],[2,5],[3,6]]. Reshape preserves row-major value sequence; transpose preserves values under swapping coordinate roles.
5. Shape (4,2,3), strides (1,12,4), inverse (1,2,0). The address is 3+12+8=23, corresponding to old index (1,2,3).
6. Element strides (5,1), byte strides (20,4). The element offset is 2·5+4=14, so the byte address is 1000+4·14=1056. Mixing these units would multiply by the element size incorrectly.
7. Positions 1,2,4,5 give [[20,30],[50,60]]. Position three is skipped, so traversal is not consecutive and is not row-major contiguous.
8. The transpose address is 1·1+0·3=1, which is original index (0,1). The original now reads 42 there. A previously materialized list of integer values keeps its old one.
9. The first reshape is valid because both sizes are zero. The other two sizes are one, including the empty-shape product, so neither is valid.
10. Indices (0,1) and (1,0) both address position one. For (2,1), only second coordinate zero is legal, so addresses are zero and one, distinct and consecutive. The noncanonical singleton stride does not affect any access.
11. Index (0,3) violates the last-axis bound. Its arithmetic offset three collides with valid index (1,0). Shape checking prevents an invalid coordinate from masquerading as another entry.
12. Enumerate the view's valid indices in row-major order, read their values using its actual metadata, and put them in a new list. Attach the requested equal-size shape and canonical strides. For an original contiguous input, its logical order already equals consecutive backing positions, so new canonical metadata can preserve that order without moving entries; independence of storage still requires copying when explicitly requested.

## Checkpoint

Prove the mixed-radix address bijection, including the separate scalar and empty cases. Given metadata, distinguish index validity, storage validity, contiguity, and aliasing. Compute a transpose's values and a reshape's values before executing either. The next lesson treats these logical maps as finite-dimensional functions and derives their reverse derivatives.

[Previous lesson](060_classes_methods_and_object_contracts.md) · [Next lesson](062_broadcasting_reductions_and_matrix_derivatives.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever an array is created from another array: by indexing, slicing, reshaping, transposing or passing it to a function.

1. **What is the shape, and what does each axis mean?** Say the number of axes, each length and each meaning aloud: "batch, time, feature".
2. **How many entries is that?** Multiply the lengths. Is any length 0 (no entries) or is the shape `()` (one entry)?
3. **Which entry does this index mean?** For a canonical row-major layout, derive strides from the right. For a view, use its actual strides and base; multiply and add. For a slice, compute the new base and strides.
4. **Is the result a scalar, a view or a copy?** Basic indexing uses slices, integers, `None`/`np.newaxis` and `...`; its array results are views. A plain integer per axis returns a scalar. Boolean masks and integer lists/arrays trigger advanced indexing and copy on a read. Transpose: view. With default row-major reshape, a contiguous input allows a view; a noncontiguous input may also allow one, depending on the target shape and strides. Use `np.reshape(..., copy=False)` to forbid copying, or `np.shares_memory` to test overlap with a particular input.
5. **Will anything be written in place?** Look for `+=`, `-=`, `*=`, `/=`, `x[...] = `, `out=`, `np.add.at`. For each, identify which other arrays include the entries being written.
6. **Can an index repeat?** If so, `+=` through integer indexing loses updates; use `np.add.at`.
7. **Does the order of entries matter to what comes next?** After a transpose, a reshape reads the new order. After a reshape, entries that were neighbours in the line stay neighbours; nothing else is promised.
8. **Did I test with values I can recognise?** Use `np.arange` data, or values that encode their own index, so that a wrong entry is visible. A shape check alone proves almost nothing.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **Row lookup by integer array, and its gradient with repeats.** [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 77: `return self.params["W"][ids]` (a copy of one table row per token). Line 83: `np.add.at(self.grads["W"], self.ids, dout)`. [Chapter 15, section 15.3](../../../tutorial/15_backprop_by_hand.md).
- **A view read and a view written.** Same file, line 120: `x + self.params["W"][: self.T][None]`; line 124: `self.grads["W"][: self.T] += dout.sum(axis=0)`.
- **Flattening leading axes into rows.** Same file, lines 150 and 151: `X = self.x.reshape(-1, d_in)` and `dY = dy.reshape(-1, d_out)`; lines 362 and 363 do the same to logits and targets; line 364 builds the mask of positions counted in the loss. [Chapter 15, section 15.4](../../../tutorial/15_backprop_by_hand.md).
- **Reshape then transpose, and back.** Same file, lines 264 to 271, `split_heads` and `merge_heads`. [Chapter 15, section 15.8](../../../tutorial/15_backprop_by_hand.md).
- **The same pair in PyTorch, with the contiguity step written out.** [code/transformer.py](../../../code/transformer.py), line 98: `x.view(B, T, self.h, self.d_k).transpose(1, 2)`; line 106: `out.transpose(1, 2).contiguous().view(B, T, self.h * self.d_k)`. [Chapter 9](../../../tutorial/09_build_it_yourself.md) explains that `.contiguous()` is needed there before `.view` after a transpose, and lists the error message that appears without it. PyTorch's own documentation was not opened for this lesson; the pointer is to this repository's code and chapter.
- **One shifted logit per row, and a copy before an in-place edit.** [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py), line 367 subtracts each row's maximum score; line 368 selects `shifted[np.arange(len(t)), safe_t]`, negates it and adds the log of the row's sum of exponentials to form a negative log-probability; lines 375 and 376: `dL = self.p.copy()` then `dL[np.arange(len(self.safe_t)), self.safe_t] -= 1.0`. [Chapter 15, section 15.9](../../../tutorial/15_backprop_by_hand.md).

### A small investigation

**Question.** After a transpose, when is the result still row-major contiguous, so that a later reshape can be a view?

**Prediction, written before running.** Starting from a canonical contiguous array, from the address formula: a view is row-major contiguous when its row-major walk visits consecutive positions. Axes of length 1 never move the walk (their index is always 0), so only the axes longer than 1 matter. If those axes appear in the transposed array in the same relative order as in the original, the walk is unchanged and the result is contiguous; if any two of them are swapped, the walk jumps and the result is not. A simpler rule to compare against: "contiguous only when the permutation is the identity (nothing reordered)". The simpler rule should be wrong for shapes that contain axes of length 1, for example shape `(1, 3)` transposed to `(3, 1)`.

**Method.** Every shape with one, two or three axes and each length in `{1, 2, 3}`, with every permutation of its axes: 183 cases. Count them by hand: one axis gives 3 shapes and one permutation, hence 3 cases. Two axes give `3² = 9` shapes and `2·1 = 2` permutations, hence `9·2 = 18` cases. Three axes give `3³ = 27` shapes and `3·2·1 = 6` permutations, hence `27·6 = 162` cases. Add `3 + 18 = 21`, then `21 + 162 = 183`. For each case, compute both predictions, ask NumPy for `flags["C_CONTIGUOUS"]`, and also check whether `reshape(-1)` of the transposed array shares memory with the original.

**Criterion, decided before running.** The first rule is accepted only if it agrees with NumPy in all 183 cases; one disagreement rejects it. The same for the claim "reshape is a view exactly when the transposed array is contiguous".

<!-- run:061-20 -->
```python
from itertools import permutations, product

import numpy as np

cases = rule_agrees = simple_rule_agrees = contiguous = reshape_is_view_iff_contiguous = 0
example = None
for r in (1, 2, 3):
    for shape in product((1, 2, 3), repeat=r):
        x = np.arange(int(np.prod(shape))).reshape(shape)
        for p in permutations(range(r)):
            y = x.transpose(p)
            long_axes = [axis for axis in p if shape[axis] > 1]
            rule = long_axes == sorted(long_axes)
            simple_rule = p == tuple(range(r))
            actual = bool(y.flags["C_CONTIGUOUS"])
            cases += 1
            contiguous += actual
            rule_agrees += rule == actual
            simple_rule_agrees += simple_rule == actual
            reshape_is_view_iff_contiguous += np.shares_memory(y.reshape(-1), x) == actual
            if example is None and actual and not simple_rule:
                example = (shape, p)

print("cases:", cases, "| contiguous after transpose:", contiguous)
print("rule 'long axes keep their order' agrees in", rule_agrees, "of", cases)
print("rule 'only the identity permutation' agrees in", simple_rule_agrees, "of", cases)
print("reshape(-1) is a view exactly when contiguous:", reshape_is_view_iff_contiguous, "of", cases)
print("first case where the simple rule fails: shape", example[0], "permutation", example[1])
```

<!-- out:061-20 -->
```text
cases: 183 | contiguous after transpose: 103
rule 'long axes keep their order' agrees in 183 of 183
rule 'only the identity permutation' agrees in 119 of 183
reshape(-1) is a view exactly when contiguous: 183 of 183
first case where the simple rule fails: shape (1, 1) permutation (1, 0)
```

**Result.** The rule "the axes longer than 1 keep their relative order" agrees with NumPy in all 183 cases. The simpler rule fails in the cases it was predicted to fail in, such as the one printed in the last line: an axis of length 1 can be moved anywhere without changing the walk. In all 183 cases `reshape(-1)` returned a view exactly when the transposed array was contiguous. **What would have changed my mind:** a single case of disagreement in the second or fourth printed line. **What this does not show:** the test covers one, two and three axes with lengths up to 3 and only whole-axis permutations of a contiguous array; it says nothing about slices with steps, and nothing about reshapes to shapes other than one flat axis, where NumPy can sometimes avoid a copy for a non-contiguous array (the manual says only "a view where possible"). The original text's sentence "Degenerate dimensions can make a transpose contiguous" is this result.

### Say it in one minute

"An array is one flat line of numbers plus three pieces of metadata: a shape, strides and a base offset. The shape says which indices are allowed; the number of entries is the product of the lengths, so the empty shape holds one entry and any zero length holds none. To find an entry, start at the base offset and add each index number times its axis's stride. For canonical row-major storage the last stride is one and each stride to the left is the product of the lengths to its right, which makes index-to-position a one-to-one pairing; going back is repeated division with remainder. Slicing, transposing and, for a contiguous array, reshaping change only the metadata, so the result is a view: it shares the buffer, and a write through a writable view is seen by every other view that includes the written storage entry. A transpose reorders shape and strides together. A later reshape may copy if its requested traversal cannot use the old storage through new strides. Boolean masks and integer arrays use advanced indexing, so they always copy when read even if their selected positions are regular, and an in-place add through repeated integer indices counts each index once unless I use np.add.at. Before I write in place I ask who else reads the entries I will change. I use np.shares_memory to test whether two selections overlap at all."

## More practice, fully worked

### Problem 1 (routine, by hand)

For shape `(3, 2, 5)`: find the row-major element strides, the flat position of index `(2, 1, 3)`, and the index of flat position 22.

**Solution.**

1. Last stride: `s₂ = 1`. (Empty product.)
2. `s₁ = s₂ · d₂ = 1 · 5 = 5`.
3. `s₀ = s₁ · d₁ = 5 · 2 = 10`. Strides `(10, 5, 1)`.
4. Position of `(2, 1, 3)`: `2 · 10 + 1 · 5 + 3 · 1`.
5. Multiply: `20 + 5 + 3`.
6. Add: `28`. The size is `3 · 2 · 5 = 30`, and `0 ≤ 28 < 30`, so the position is in range.
7. Decode 22. Range check: `0 ≤ 22 < 30`. Divide by 10: `22 = 2 · 10 + 2`, so `i₀ = 2`, remainder 2.
8. Divide by 5: `2 = 0 · 5 + 2`, so `i₁ = 0`, remainder 2.
9. Divide by 1: `2 = 2 · 1 + 0`, so `i₂ = 2`. Index `(2, 0, 2)`.
10. Check by encoding: `2 · 10 + 0 · 5 + 2 · 1 = 22`.

### Problem 2 (by hand: the metadata of a slice)

`a` has shape `(5, 8)`, base offset 0, element strides `(8, 1)`, and holds its own flat positions. Find the shape, base offset, strides and values of `a[1:5:3, 2::2]`.

**Solution.**

1. Axis 0, `1:5:3`: positions 1, then `1 + 3 = 4`, then 7 which is not below 5. Rows 1 and 4. Length 2.
2. Base change: `1 · 8 = 8`. New stride: `3 · 8 = 24`.
3. Axis 1, `2::2`: positions 2, 4, 6, then 8 which is not below the length 8. Columns 2, 4, 6. Length 3.
4. Base change: `2 · 1 = 2`. New stride: `2 · 1 = 2`.
5. Metadata: shape `(2, 3)`, base `8 + 2 = 10`, strides `(24, 2)`.
6. Values: row 0 is `10, 10 + 2, 10 + 4`, that is `[10, 12, 14]`. Row 1 starts at `10 + 24 = 34`: `[34, 36, 38]`.
7. Check from the table: row 1 of `a` starts at 8, so its columns 2, 4, 6 are 10, 12, 14. Row 4 starts at 32, so they are 34, 36, 38. Problem 5 checks the same case in NumPy.

### Problem 3 (find and repair the error)

A notebook contains this reasoning: "`x` is a float32 array of shape `(2, 3, 4)`. `x.strides` is `(48, 16, 4)`. So index `(1, 1, 1)` is at flat position `48 + 16 + 4 = 68`, and I can read it as `x.ravel()[68]`." Find the error, show what happens, and repair it.

**Solution.** The array has `2 · 3 · 4 = 24` entries, so a flat position must be below 24; 68 cannot be right. The error is a unit error: NumPy's `.strides` are in bytes, and `x.ravel()[...]` takes a position in entries. One float32 entry is 4 bytes. The repair is to divide by the item size: element strides `(12, 4, 1)`, position `12 + 4 + 1 = 17`. Equivalently, the byte offset 68 divided by 4 is 17.

<!-- run:061-21 -->
```python
import numpy as np

x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
byte_offset = sum(i * s for i, s in zip((1, 1, 1), x.strides))
print("byte strides", x.strides, "| byte offset", byte_offset, "| entries", x.size)
try:
    x.ravel()[byte_offset]
except IndexError as e:
    print(type(e).__name__, "->", e)
position = byte_offset // x.itemsize
print("element position", position, "| x.ravel()[position] =", x.ravel()[position], "| x[1, 1, 1] =", x[1, 1, 1])
```

<!-- out:061-21 -->
```text
byte strides (48, 16, 4) | byte offset 68 | entries 24
IndexError -> index 68 is out of bounds for axis 0 with size 24
element position 17 | x.ravel()[position] = 17.0 | x[1, 1, 1] = 17.0
```

### Problem 4 (explain aloud)

Explain to a colleague, in under a minute and without writing anything, why, for `a = np.arange(6).reshape(2, 3)`, `a.T` moves no data while `a.T.reshape(-1)` copies the whole array. Creating view metadata still has a cost.

**Model answer.** "An array is a flat buffer plus a shape and strides. The transpose keeps the buffer and swaps the order of the shape and the strides, so it is new metadata and no number moves: for a two by three array with strides three and one, the transpose is three by two with strides one and three. But now the row-major walk through the transpose visits buffer positions zero, three, one, four, two, five. Reshaping to one axis must present exactly that sequence, and a one-axis view can only start somewhere and take equal steps. No equal step produces zero, three, one, four, two, five, so NumPy has to write those values into a new buffer in that order. That is the copy. The consequence is that writing into the result does not change `a`. If I need to know, I check `np.shares_memory`, or I pass `copy=False` to `np.reshape` so that it raises an error instead of copying."

### Problem 5 (coding)

Write a function `slice_metadata(shape, strides, base, slices)` that returns the shape, element strides and base offset of the view produced by one slice per axis, without touching any data. Check it against NumPy for seven cases, including negative steps and empty selections. Assume one slice object and one integer element stride per axis, and a valid input view. Match the metadata observed in NumPy 2.5.4; unused metadata of an empty view is not a mathematical requirement.

**Solution.** Python's `slice` objects have a method `.indices(n)` that fills in missing parts for an axis of length `n` and returns `(start, stop, step)`; `range(start, stop, step)` then lists the selected positions, and `len` of that range is the new length. For a nonempty selection on an axis, the base moves by `start × stride` and that stride is multiplied by `step`, as derived in "Step by step: one buffer, many ways to read it". If that axis selects zero positions, the installed NumPy retains its old stride and adds nothing to the base for that axis. Other axes still contribute their own metadata. We reproduce that measured choice below; no entry is accessed in an empty result.

<!-- run:061-22 -->
```python
import numpy as np

def slice_metadata(shape, strides, base, slices):
    new_shape, new_strides = [], []
    for length, stride, sl in zip(shape, strides, slices):
        start, stop, step = sl.indices(length)
        count = len(range(start, stop, step))
        new_shape.append(count)
        new_strides.append(stride if count == 0 else step * stride)
        if count > 0:
            base += start * stride
    return tuple(new_shape), tuple(new_strides), base

def numpy_metadata(view, whole):
    offset = (view.__array_interface__["data"][0] - whole.__array_interface__["data"][0]) // whole.itemsize
    return view.shape, tuple(s // whole.itemsize for s in view.strides), offset

a = np.arange(40).reshape(5, 8)
cases = [(slice(1, 5, 3), slice(2, None, 2)),
         (slice(None, None, -2), slice(5, None)),
         (slice(4, 0, -2), slice(7, 2, -3)),
         (slice(2, 3), slice(None, None, 4)),
         (slice(2, 2, 3), slice(None)),
         (slice(None, None, -1), slice(6, 6, -2)),
         (slice(2, 2, -3), slice(3, 3, 2))]
for sl in cases:
    mine = slice_metadata(a.shape, (8, 1), 0, sl)
    theirs = numpy_metadata(a[sl], a)
    print(mine, "| matches NumPy:", mine == theirs, "| values:", a[sl].tolist())
```

<!-- out:061-22 -->
```text
((2, 3), (24, 2), 10) | matches NumPy: True | values: [[10, 12, 14], [34, 36, 38]]
((3, 3), (-16, 1), 37) | matches NumPy: True | values: [[37, 38, 39], [21, 22, 23], [5, 6, 7]]
((2, 2), (-16, -3), 39) | matches NumPy: True | values: [[39, 36], [23, 20]]
((1, 2), (8, 4), 16) | matches NumPy: True | values: [[16, 20]]
((0, 8), (8, 1), 0) | matches NumPy: True | values: []
((5, 0), (-8, 1), 32) | matches NumPy: True | values: [[], [], [], [], []]
((0, 0), (8, 1), 0) | matches NumPy: True | values: []
```

The first case is Problem 2: shape `(2, 3)`, strides `(24, 2)`, base 10, values as computed by hand. The second takes rows 4, 2, 0 and columns 5 to 7: base `4 · 8 + 5 · 1 = 37`, strides `(−2 · 8, 1) = (−16, 1)`. The last three cases select no rows, no columns, and neither, respectively. In the fifth case, the row slice `2:2:3` is empty: retaining row stride 8 matches NumPy, while multiplying it by 3 would give 24. Both strides describe the same empty selection, but only the former matches NumPy's recorded metadata here. The function agrees with NumPy on all seven cases. The `if count > 0` guard skips only an empty axis's base contribution; in the sixth case the nonempty reversed row selection still moves the base to `4·8 = 32`. These observations do not promise the same unused metadata in other versions.

### Problem 6 (connects to machine learning)

Attention output has shape `(B, H, T, Dk)`: batch, head, token position, feature within the head. It must be merged to `(B, T, H·Dk)` so that each token gets one vector made of its own `H` head outputs. With `B = 1`, `H = 2`, `T = 2`, `Dk = 3`, fill the array so that the entry for head `h`, token `t`, feature `k` is `100·h + 10·t + k`. Compare the correct merge, `x.transpose(0, 2, 1, 3).reshape(B, T, H * Dk)`, with the tempting shortcut `x.reshape(B, T, H * Dk)`.

**Solution.** Predict first. Token 0's merged vector should hold head 0's features for token 0 and then head 1's features for token 0: values `0, 1, 2, 100, 101, 102`. Every value in it should have tens digit 0 (token 0). The shortcut reshapes the stored order `(h, t, k)` directly: the first six entries of the buffer are head 0, token 0 (`0, 1, 2`) and head 0, token 1 (`10, 11, 12`). So the shortcut's "token 0" vector is `0, 1, 2, 10, 11, 12`: one head, two tokens. Right shape, wrong contents.

Before the code, `lambda row: expression` defines a small function of `row`, here saved as `tens`. For each value `v`, `int(v)` produces a Python integer. `// 10` removes the units digit; `% 10` keeps the last digit of that quotient, which is the original tens digit. For example, 103 gives `10 % 10 = 0`; 112 gives `11 % 10 = 1`. The braces `{... for v in row}` form a set of distinct digits, and `sorted` turns that set into a list in increasing order. Thus `tens` reports which token digits occur. This encoding works here because both token and feature indices are less than 10.

<!-- run:061-23 -->
```python
import numpy as np

B, H, T, Dk = 1, 2, 2, 3
x = np.zeros((B, H, T, Dk), dtype=int)
for h in range(H):
    for t in range(T):
        for k in range(Dk):
            x[0, h, t, k] = 100 * h + 10 * t + k

right = x.transpose(0, 2, 1, 3).reshape(B, T, H * Dk)
wrong = x.reshape(B, T, H * Dk)
print("same shape:", right.shape == wrong.shape, right.shape)
print("right, token 0:", right[0, 0].tolist(), "| token 1:", right[0, 1].tolist())
print("wrong, token 0:", wrong[0, 0].tolist(), "| token 1:", wrong[0, 1].tolist())
tens = lambda row: sorted({int(v) // 10 % 10 for v in row})
print("token digits present in 'token 0' vector -> right:", tens(right[0, 0]), "| wrong:", tens(wrong[0, 0]))
print("right shares memory with x:", np.shares_memory(right, x), "| wrong shares memory with x:", np.shares_memory(wrong, x))
```

<!-- out:061-23 -->
```text
same shape: True (1, 2, 6)
right, token 0: [0, 1, 2, 100, 101, 102] | token 1: [10, 11, 12, 110, 111, 112]
wrong, token 0: [0, 1, 2, 10, 11, 12] | token 1: [100, 101, 102, 110, 111, 112]
token digits present in 'token 0' vector -> right: [0] | wrong: [0, 1]
right shares memory with x: False | wrong shares memory with x: True
```

The correct merge gives token 0 the values `0, 1, 2, 100, 101, 102`: both heads, token 0 only. The shortcut gives it `0, 1, 2, 10, 11, 12`: head 0 only, tokens 0 and 1. In a model this means each position's vector contains another position's information, including, in a language model, positions that the causal mask was supposed to hide. Nothing fails: the shapes agree and training proceeds. The last line shows the memory side for this contiguous `x`: the correct merge copies and the shortcut is a view. A transpose followed by reshape does not always copy; this example does. "It did not copy" is not evidence of being right. The check that catches the bug is the one used here: fill the tensor with values that encode their own index and read one output row.

### Problem 7 (hard: an overlapping view, and what a write through it would mean)

In the list model, take buffer positions `0, 1, 2`, base offset 0, shape `(2, 2)` and strides `(1, 1)`. (a) Compute the address of every index. (b) Which indices share an address? (c) If a program adds 1 "to every entry of the view", index by index, what happens to the buffer? (d) State the general rule for shape `(n, m)` with strides `(1, 1)`.

**Solution.**

1. (a) `address(i, j) = 0 + i · 1 + j · 1 = i + j`. So `(0,0) → 0`, `(0,1) → 1`, `(1,0) → 1`, `(1,1) → 2`.
2. Validity: the smallest address is 0 and the largest is `(2−1)·1 + (2−1)·1 = 2`, the last position of the buffer. Both bounds hold, so the view is valid.
3. (b) `(0,1)` and `(1,0)` both have address 1. Four indices, three positions: the map from indices to positions is not one-to-one. This does not contradict the bijection proved earlier, which was about the canonical strides `(2, 1)`; these strides are not canonical.
4. (c) Adding 1 once per index performs four additions: one at position 0, two at position 1, one at position 2. The buffer changes by `[1, 2, 1]`, not by 1 everywhere. Seen through the view afterwards, entries `(0,1)` and `(1,0)` have each gone up by 2 although each was "incremented once".
5. (d) Assume `n, m ≥ 1`. With strides `(1, 1)`, `address(i, j) = i + j`. Position `t` is reached by pairs with `i + j = t`, `0 ≤ i ≤ n − 1`, `0 ≤ j ≤ m − 1`.
6. Substitute `j = t − i`: its bounds become `0 ≤ t − i ≤ m − 1`. The left inequality gives `i ≤ t`. The right gives `i ≥ t − m + 1`. Combine these with the bounds on `i`: `L = max(0, t − m + 1) ≤ i ≤ U = min(n − 1, t)`.
7. Each allowed integer `i` gives exactly one `j = t − i`. The inclusive interval from `L` to `U` holds `U − L + 1` integers when `L ≤ U`, and none otherwise. Thus the count is `max(0, U − L + 1)`.
8. The smallest reachable position is 0; the largest is `(n − 1) + (m − 1) = n + m − 2`. Every integer between them is reachable: choose `i = min(n − 1, t)` and `j = t − i`. There are `(n + m − 2) − 0 + 1 = n + m − 1` positions. For these positions the count is positive, so the code can omit the outer `max(0, ...)`. If `n` or `m` is zero, there are no legal indices or accessed positions; handle that empty case separately.
9. For `n = m = 2`, the counts are 1, 2, 1, matching step 4.

<!-- run:061-24 -->
```python
from itertools import product

buffer = [0, 0, 0]
shape, strides, base = (2, 2), (1, 1), 0
for index in product(*(range(d) for d in shape)):
    address = base + sum(i * s for i, s in zip(index, strides))
    buffer[address] += 1
    print("index", index, "-> address", address, "-> buffer", buffer)

n, m = 3, 4
counts = [0] * (n + m - 1)
for i in range(n):
    for j in range(m):
        counts[i + j] += 1
formula = [min(n - 1, t) - max(0, t - m + 1) + 1 for t in range(n + m - 1)]
print("shape (3, 4), strides (1, 1): uses per position", counts, "| formula", formula)
```

<!-- out:061-24 -->
```text
index (0, 0) -> address 0 -> buffer [1, 0, 0]
index (0, 1) -> address 1 -> buffer [1, 1, 0]
index (1, 0) -> address 1 -> buffer [1, 2, 0]
index (1, 1) -> address 2 -> buffer [1, 2, 1]
shape (3, 4), strides (1, 1): uses per position [1, 2, 3, 3, 2, 1] | formula [1, 2, 3, 3, 2, 1]
```

The trace shows the buffer reaching `[1, 2, 1]`. The second part counts uses per position for shape `(3, 4)` and compares the count with the formula derived in steps 6–8. This is why NumPy marks broadcast views read-only (snippet 061-09) and why the original text refuses to define writes through overlapping views. It is also the first appearance of the idea the next lesson is built on: when one stored number is used at several logical places, an effect "per logical place" adds up at the stored number.

## Notebook

The companion notebook is [pq061_array_storage_shapes_strides_and_indexing.ipynb](../../../notebooks/prereq_steps/pq061_array_storage_shapes_strides_and_indexing.ipynb). It follows this lesson in order: the index set and the count, strides and the encode and decode procedures, the metadata of slices, reshape, transpose and the reshapes that do or do not copy, and the view-or-copy question for every kind of indexing. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the shape and index whose flat position is drawn, the slice whose base offset and strides are drawn, the permutation of a transpose, and the mask and integer lists of a selection. It redraws this lesson's four figures from your numbers and ends with five "Try it" exercises with worked answer cells.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page. The pages are the "stable" NumPy manual, whose header on that date read "NumPy v2.5 Manual"; the NumPy installed here is 2.5.4.

**Primary sources**

1. NumPy Developers, "The N-dimensional array (`ndarray`)", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/arrays.ndarray.html>, accessed 2026-12-08. States that an ndarray is "a (usually fixed-size) multidimensional container of items of the same type and size", that it "consists of a contiguous one-dimensional segment of computer memory (owned by the array, or by some other object), combined with an indexing scheme that maps N integers into the location of an item in the block", the offset formula `n_offset = Σ s_k n_k` in bytes, the row-major stride formula `s_k = itemsize · ∏_{j>k} d_j`, and that "Different ndarrays can share the same data". Used in "Step by step: a shape, its index set, and the count of entries" and "Step by step: from an index to a flat position and back".
2. NumPy Developers, "`numpy.ndarray.strides`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.ndarray.strides.html>, accessed 2026-12-08. "Tuple of bytes to step in each dimension when traversing an array." Its example is shape `(2, 3, 4)` with 4-byte entries, strides `(48, 16, 4)` and offset 17 for index `(1, 1, 1)`. Used in snippet 061-05 and Problem 3.
3. NumPy Developers, "Copies and views", NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/basics.copies.html>, accessed 2026-12-08. Defines views and copies and the allocation rules for basic and advanced indexing. States that reshape "creates a view where possible or a copy otherwise"; says that only some noncontiguous cases require a copy, including some transposes. Its broad basic-indexing statement must be read with the scalar exception in source 4. Gives examples using `base`; snippet 061-15 shows why that attribute does not settle sharing with a particular input. Used in the step-by-step parts on views, reshape, transpose and aliases.
4. NumPy Developers, "Indexing on ndarrays", NumPy v2.5 Manual, <https://numpy.org/doc/stable/user/basics.indexing.html>, accessed 2026-12-08. States the slice syntax `i:j:k`, the meaning of negative indices and steps, what triggers advanced indexing, that "Advanced indexing always returns a copy of the data", the row-major order of boolean selection, and the repeated-index example where `x[np.array([1, 1, 3, 1])] += 1` increments position 1 once. Used in "Step by step: one buffer, many ways to read it" and "Step by step: who else can see this write?".
5. NumPy Developers, "`numpy.reshape`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.reshape.html>, accessed 2026-12-08. States the meaning of order `'C'`, the `-1` rule, the `copy` argument ("For `False` it raises a `ValueError` if a copy cannot be avoided") and "This will be a new view object if possible; otherwise, it will be a copy." Used in snippets 061-11 and 061-15.
6. NumPy Developers, "`numpy.transpose`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.transpose.html>, accessed 2026-12-08. "The i-th axis of the returned array will correspond to the axis numbered `axes[i]` of the input"; "A view is returned whenever possible." Used in "Step by step: transpose swaps which axis is which, without moving a number".
7. NumPy Developers, "`numpy.shares_memory`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.shares_memory.html>, accessed 2026-12-08. "Determine if two arrays share memory." The page warns that the exact test "can be exponentially slow for some inputs"; the arrays in this lesson are tiny. Used in every snippet that tests for a view.
8. NumPy Developers, "`numpy.ufunc.at`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.ufunc.at.html>, accessed 2026-12-08. "results are accumulated for elements that are indexed more than once. For example, `a[[0,0]] += 1` will only increment the first element once because of buffering, whereas `add.at(a, [0,0], 1)` will increment the first element twice." Used in snippet 061-18.

9. ISO/IEC JTC 1/SC 22/WG 14, *C working draft N3220*, §6.5.7 and Annex J.2(46), <https://www.open-std.org/jtc1/sc22/wg14/www/docs/n3220.pdf>, accessed 2026-12-08. Lists undefined behavior when an array subscript is out of range even though the enclosing object contains the computed location. Used in the row-major address common mistake.
10. NumPy Developers, "`numpy.mean`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.mean.html>, accessed 2026-12-08. Defines the arithmetic mean as the sum divided by the count. Used to derive the centering values in snippet 061-10.
11. NumPy Developers, "`numpy.all`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.all.html>, accessed 2026-12-08. Tests whether all array elements are true; lists `ndarray.all` as the equivalent method. Used for the entrywise comparison in snippet 061-12.

**Secondary sources to expand with**

- This repository, [Chapter 15, "Backprop by hand"](../../../tutorial/15_backprop_by_hand.md), sections 15.3, 15.4, 15.8 and 15.9, with [code/09_transformer_numpy_backprop.py](../../../code/09_transformer_numpy_backprop.py): every indexing, reshape and transpose pattern of this lesson inside a working Transformer written in NumPy.
- The NumPy manual pages listed above are worth reading in full after this lesson; "Copies and views" and "Indexing on ndarrays" are short and contain further examples of each rule.

**Unverified**

- Behaviour of PyTorch's `.view`, `.reshape` and `.contiguous()` is mentioned only through this repository's own code and Chapter 9; PyTorch's documentation was not opened for this lesson.
- The values NumPy records in `.strides` for arrays with zero entries were observed here (NumPy 2.5.4 reports `(0, 0, 0)` for shape `(2, 0, 3)`, where the lesson's canonical formula gives `(0, 3, 1)`) but no manual page stating a rule for that case was found. Problem 5 also checks the installed version's unused strides and base contributions for empty slices; those exact choices are observations, not a documented cross-version guarantee. No entry of such an array can be accessed, so no address depends on it.

[Previous lesson](060_classes_methods_and_object_contracts.md) · [Next lesson](062_broadcasting_reductions_and_matrix_derivatives.md) · [Course map](../../COURSE_MAP.md)
