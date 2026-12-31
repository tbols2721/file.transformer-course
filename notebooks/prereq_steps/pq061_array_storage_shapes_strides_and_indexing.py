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
# # Prereq 061 workbench: array storage, shapes, strides and indexing
#
# Companion to [lesson 061](../../prereq/lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: a shape and an index, a flat position to decode, the two slices of a view, a new shape for a reshape, the permutation of a transpose, a mask test and integer lists, and a list of repeated ids. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f061.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "import numpy as np" makes the library available under the short name `np`.
#
# **Predict first:** the cell prints the names of the figure functions it found. The lesson shows four figures; how many names do you expect?

# %%
import importlib.util
import shutil
import tempfile
from itertools import product
from math import prod
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f061.py"
spec = importlib.util.spec_from_file_location("f061", script)
f061 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f061)

TMP = Path(tempfile.mkdtemp(prefix="pq061_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


def element_strides(array):
    """NumPy's byte strides divided by the item size: strides counted in entries."""
    return tuple(s // array.itemsize for s in array.strides)


def element_offset(view, whole):
    """Base offset of a view inside `whole`, in entries. Only the difference of two addresses is used."""
    return (view.__array_interface__["data"][0] - whole.__array_interface__["data"][0]) // whole.itemsize


print(sorted(name.strip("_") for name in ("_flat_and_grid", "_slice_view", "_transpose_walk", "_index_kinds")
             if hasattr(f061, name)))

# %% [markdown]
# **What to notice.** Four figure functions. `show(f061._flat_and_grid, shape=(2, 3, 4), index=(1, 0, 2))` draws one of them with the numbers you give. The two helpers `element_strides` and `element_offset` turn NumPy's byte counts into counts of entries, the unit the lesson's formulas use.

# %% [markdown]
# ## Step 1: a shape, its index set, and the count
#
# The cell lists every allowed index of a shape and counts them two ways: by listing and by multiplying the lengths.
#
# **Say it aloud:** "the index set of shape two, three is every pair with first number below two and second number below three."
#
# **Predict first:** how many indices does your shape have? What is the first one and the last one? What do the shapes `()` and `(2, 0, 3)` give?

# %%
shape = (2, 3)   # <- edit me: try (2, 3, 4), (), (1,), (2, 0, 3)
indices = list(product(*(range(d) for d in shape)))
print("shape", shape, "| axes:", len(shape), "| count by product:", prod(shape), "| count by listing:", len(indices))
print("first indices:", indices[:6])
print("last index:", indices[-1] if indices else "there is none")
a = np.zeros(shape)
print("NumPy agrees: ndim", a.ndim, "| size", a.size)

# %% [markdown]
# **What to notice.** The two counts always agree. The last index has each number one below its axis length. With `()` there is exactly one index, the empty tuple. With a zero anywhere there is no index at all.

# %% [markdown]
# ## Step 2: strides, encode, decode
#
# The cell computes the row-major element strides of a shape, the flat position of one index (encode), and the index of one flat position (decode), printing every multiplication and division.
#
# **Say it aloud:** "for canonical row-major storage, the stride of an axis is the product of the lengths to its right"; "the flat position is the sum of index number times stride". A sliced or transposed view needs its actual strides and base instead.
#
# **Predict first:** for shape `(2, 3, 4)`: the strides, the position of `(1, 0, 2)`, and the index of position 17.

# %%
shape = (2, 3, 4)     # <- edit me (keep three axes so the picture below can be drawn)
index = (1, 0, 2)     # <- edit me: each number must be below its axis length
position = 17         # <- edit me: must be below the number of entries

strides = [0] * len(shape)
step = 1
for axis in range(len(shape) - 1, -1, -1):
    strides[axis] = step
    step *= shape[axis]
print("strides:", tuple(strides))

assert all(0 <= i < d for i, d in zip(index, shape)), "index outside the shape"
terms = [i * s for i, s in zip(index, strides)]
print("encode", index, ":", " + ".join(f"{i}*{s}" for i, s in zip(index, strides)), "=", sum(terms))

assert 0 <= position < prod(shape), "position outside the buffer"
rest, decoded = position, []
for s in strides:
    q, r = divmod(rest, s)
    print(f"  {rest} = {q} * {s} + {r}")
    decoded.append(q)
    rest = r
print("decode", position, ":", tuple(decoded))

x = np.arange(prod(shape)).reshape(shape)
print("NumPy: x[index] =", int(x[index]), "| unravel_index:", tuple(int(v) for v in np.unravel_index(position, shape)),
      "| byte strides", x.strides, "| element strides", element_strides(x))

# %% [markdown]
# **What to notice.** `x` was filled with `arange`, so the value at each flat position is the position itself; `x[index]` therefore prints the encoded position. NumPy's `.strides` are in bytes: each is the element stride times the item size.

# %% [markdown]
# ### The picture for your shape and index
#
# The cell draws the grid view above the flat buffer for the shape and index of the previous cell.
#
# **Say it aloud:** "the same box, seen in the grid and in the line."
#
# **Predict first:** which box of the bottom strip will be hatched?

# %%
show(f061._flat_and_grid, shape=shape, index=index)

# %% [markdown]
# **What to notice.** The hatched grid cell and the hatched box of the strip carry the same number. The three arrows are the three strides. Change `index` in the cell above, run both cells, and watch the box move by exactly the stride of the axis you changed.

# %% [markdown]
# ## Step 3: a slice is new metadata on the same buffer
#
# The cell takes `a = arange(24).reshape(4, 6)` and one slice per axis. It computes the view's shape, base offset and strides from the slice rule (base moves by start times stride; stride is multiplied by step) and compares them with what NumPy built.
# The method `.indices(length)` fills in missing bounds and normalizes them. A positive step keeps positions below the stop; a negative step keeps positions above it. The stop is excluded. An omitted start/stop with a negative step walks from the last position through position 0.
#
# **Say it aloud:** "`a[1::2, ::3]`: on axis zero from one in steps of two; on axis one from the start in steps of three."
#
# **Predict first:** the shape, the base offset, the two strides and the values of the view.

# %%
rows = (1, None, 2)   # <- edit me: (start, stop, step) for axis 0; None means "not given"; keep the step positive here
cols = (0, None, 3)   # <- edit me: (start, stop, step) for axis 1

a = np.arange(24).reshape(4, 6)
view = a[slice(*rows), slice(*cols)]

base, new_shape, new_strides = 0, [], []
for length, stride, parts in zip(a.shape, (6, 1), (rows, cols)):
    start, stop, step_ = slice(*parts).indices(length)
    count = len(range(start, stop, step_))
    new_shape.append(count)
    new_strides.append(stride if count == 0 else step_ * stride)
    contribution = start * stride if count > 0 else 0
    base += contribution
    print(f"axis: start {start}, stop {stop}, step {step_} -> {count} positions, base += {contribution}, stride {new_strides[-1]}")
print("by the rule : shape", tuple(new_shape), "| base offset", base, "| strides", tuple(new_strides))
print("NumPy built : shape", view.shape, "| base offset", element_offset(view, a), "| strides", element_strides(view))
print("values:", view.tolist(), "| shares memory with a:", np.shares_memory(view, a))
if view.size:
    show(f061._slice_view, rows=rows, cols=cols)
else:
    print("empty selection: no entries to draw")

# %% [markdown]
# **What to notice.** The rule and NumPy agree. For the default nonempty selection, `shares memory` is `True`: the view borrows its entries. In the picture the hatched boxes are evenly spaced along each axis. For an empty selection on an axis, NumPy 2.5.4 retains that axis's old stride and adds nothing to the base for it; the code reproduces this measured choice. Try `rows = (2, 2, 3)`: there are no entries to draw or overlap, so `shares memory` is `False` even though the empty result is still a view.

# %% [markdown]
# ## Step 4: the bug, a view modified by accident
#
# The cell takes row 0 of a table and subtracts its mean, three ways. `.mean()` adds all entries and divides by their count: `0 + 1 = 1`, `1 + 2 = 3`, `3 + 3 = 6`, then `6 / 4 = 1.5`. Centering subtracts 1.5 from each entry: `0 - 1.5 = -1.5`, `1 - 1.5 = -0.5`, `2 - 1.5 = 0.5`, `3 - 1.5 = 1.5`. These results add to zero.
#
# **Say it aloud:** "`x -= y` writes into x's own entries; `x = x - y` builds a new array and gives it the name x."
#
# **Predict first:** after each of the three versions, is row 0 of `data` changed?

# %%
for label in ("in place on the slice", "copy first", "rebind instead of in place"):
    data = np.arange(12, dtype=float).reshape(3, 4)
    if label == "in place on the slice":
        first = data[0]
        first -= first.mean()
    elif label == "copy first":
        first = data[0].copy()
        first -= first.mean()
    else:
        first = data[0]
        first = first - first.mean()
    print(f"{label:28s} first = {first} | data[0] = {data[0]} | shares memory: {np.shares_memory(first, data)}")

# %% [markdown]
# **What to notice.** Only the first version changes the table, and it does so without any message. The question to ask before every in-place operation: who else reads the entries I will change? Views of disjoint portions of one buffer do not see one another's writes; `np.shares_memory` tests overlap, not common buffer ownership.

# %% [markdown]
# ## Step 5: reshape keeps the row-major sequence
#
# The cell reshapes six values and shows that the flat reading is unchanged, that the result shares the buffer, and what happens when the counts do not match.
#
# **Say it aloud:** "reshape reads the same line with new axis lengths."
#
# **Predict first:** the rows of the reshaped array; the index at which the value 4 ends up; the error for a shape with the wrong count.

# %%
new_shape = (3, 2)   # <- edit me: try (6, 1), (1, 2, 3), (3, -1), and (4,) to see the refusal

flat = np.array([1, 2, 3, 4, 5, 6])
a = flat.reshape(2, 3)
try:
    b = a.reshape(new_shape)
    print(b)
    print("row-major reading:", b.reshape(-1).tolist(), "| element strides:", element_strides(b),
          "| shares memory with flat:", np.shares_memory(b, flat))
    print("the value 4 (flat position 3) has index", tuple(int(v) for v in np.unravel_index(3, b.shape)))
except ValueError as e:
    print(type(e).__name__, "->", e)

# %% [markdown]
# **What to notice.** Whatever the new shape, the row-major reading stays `1, 2, 3, 4, 5, 6` and the buffer is shared. Only the index of each entry changes.

# %% [markdown]
# ## Step 6: transpose reorders shape and strides together
#
# The cell transposes a three-axis array by a permutation, compares NumPy's shape and strides with the rule "new axis k is old axis p[k]", and reports contiguity and whether a flat reshape of the result is still a view.
#
# **Say it aloud:** "the new axis k is the old axis p sub k: it takes that axis's length and that axis's stride."
#
# **Predict first:** the new shape, the new strides, the inverse permutation, and whether the result is contiguous.
# In the check below, `y.transpose(q) == x` returns an array of entrywise Boolean comparisons. `.all()` asks whether every comparison is true. `bool(...)` converts that result to a Python Boolean. Say: "does undoing the permutation restore every entry?"

# %%
p = (2, 0, 1)   # <- edit me: any ordering of 0, 1, 2

x = np.arange(24).reshape(2, 3, 4)
y = x.transpose(p)
old_shape, old_strides = x.shape, element_strides(x)
print("by the rule: shape", tuple(old_shape[k] for k in p), "| strides", tuple(old_strides[k] for k in p))
print("NumPy built: shape", y.shape, "| strides", element_strides(y), "| shares memory:", np.shares_memory(y, x))
q = tuple(int(v) for v in np.argsort(p))
print("inverse permutation:", q, "| undo gives x:", bool((y.transpose(q) == x).all()))
flat = y.reshape(-1)
print("contiguous:", bool(y.flags["C_CONTIGUOUS"]), "| y.reshape(-1) shares memory with x:", np.shares_memory(flat, x))
try:
    np.reshape(y, -1, copy=False)
    print("np.reshape(y, -1, copy=False): allowed, a view")
except ValueError as e:
    print("np.reshape(y, -1, copy=False):", type(e).__name__, "->", e)

# %% [markdown]
# **What to notice.** The transpose always shares memory. With `p = (0, 1, 2)` (nothing moved) the result is contiguous and the flat reshape is a view; with any other ordering of these three axes it is not, the flat reshape silently copies, and `copy=False` turns that silent copy into an error.
# In `tuple(old_shape[k] for k in p)`, `k` takes the old axis numbers stored in `p`; it is already the old axis, so do not apply `p` a second time. This particular flat reshape does not establish a rule for every noncontiguous array or every target shape.

# %% [markdown]
# ### Noncontiguous arrays can reshape as views
#
# The cell reshapes a stepped slice and inserts a length-1 axis into a transpose. It also shows why `.base` cannot settle whether two particular arrays share memory. `.base` names the object providing borrowed storage, or is `None` when the array owns its storage. It can skip the immediate parent or refer to an internal copy.
#
# **Say it aloud:** "strides and the requested shape decide whether a reshape can keep the old storage."
#
# **Predict first:** which of the two reshapes shares memory? Does a non-`None` `.base` prove that `copied` shares storage with `matrix`?

# %%
stepped = np.arange(12)[::2]
recut = stepped.reshape(2, 3)
matrix = np.arange(6).reshape(2, 3)
expanded = matrix.T.reshape(3, 1, 2)
copied = matrix.T.reshape(-1)
print("stepped: contiguous", stepped.flags["C_CONTIGUOUS"], "| values", stepped.tolist())
print("recut: strides", element_strides(recut), "| shares", np.shares_memory(recut, stepped))
print("transpose with singleton: strides", element_strides(expanded), "| shares", np.shares_memory(expanded, matrix))
print("transpose base is matrix", matrix.T.base is matrix, "| shares", np.shares_memory(matrix.T, matrix))
print("copied base exists", copied.base is not None, "| shares", np.shares_memory(copied, matrix))
print("one integer per axis gives scalar", np.isscalar(matrix[1, 2]))
print("None and ellipsis", matrix[None, ...].shape, "| shares", np.shares_memory(matrix[None, ...], matrix))

# %% [markdown]
# **What to notice.** The constant step of 2 allows element strides `(6, 2)` for the first reshape. The transpose keeps its two axes and inserts a length-1 axis, so it also stays a view; the singleton stride does not affect an address. Neither input is row-major contiguous. The transpose skips its immediate parent in `.base`; `copied` has a base but shares no storage with `matrix`. Test the two arrays with `np.shares_memory`. A plain integer per axis gives a scalar; `None` inserts a length-1 axis and `...` fills the remaining axes with whole-axis slices, giving a view.

# %% [markdown]
# ### The walk through the buffer (the lesson's picture, and a plot you can change)
#
# The first picture is the lesson's: the reading order for an array, its reshape and its transpose. The second plot is yours to change: for the permutation `p` above it plots the flat position read at each step of the row-major walk through the transposed array.
#
# **Say it aloud:** "contiguous means the walk goes up by one at every step."
#
# **Predict first:** for `p = (2, 0, 1)`, what are the first five flat positions read? (Use the strides you found.)

# %%
show(f061._transpose_walk, shape=(2, 3))   # <- edit me: try (3, 4)

walk = y.reshape(-1)
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(range(walk.size), walk, marker="o", color="#D55E00", label=f"transpose by p = {p}")
ax.plot(range(walk.size), range(walk.size), linestyle="--", color="#0072B2", label="contiguous walk (position = step)")
ax.set_xlabel("step of the row-major walk through the view")
ax.set_ylabel("flat position read in the buffer")
ax.set_title("Compare this transposed view's walk with the contiguous walk")
ax.legend()
plt.show()
print("first positions read:", walk[:8].tolist())

# %% [markdown]
# **What to notice.** The dashed line is this array's contiguous walk. With `p = (2, 0, 1)`, the transposed view's line zigzags: moving within an axis uses its stride, while wrapping an axis also resets that coordinate. The nonconstant jumps cannot be the walk of a one-axis view. Set `p = (0, 1, 2)` and the two lines coincide. A constant jump other than 1 can still support a view reshape, as `stepped` showed.

# %% [markdown]
# ## Step 7: masks and integer arrays copy
#
# The cell selects entries several ways and asks, for each result, its shape and whether it shares memory with the original. A full-shape boolean mask returns one axis of selected entries; a mask matching only leading axes keeps the remaining axes. Two equal-length integer lists indexing both axes of a matrix return one axis of paired entries. Applied to the first two axes of a three-axis array, they retain its trailing axis. Then the cell compares writes and shows that even a regularly spaced mask selection copies.
#
# **Say it aloud:** "`a[mask]`: a where the mask is true, in row-major order"; "`a[[0, 1], [2, 0]]`: the entries at (0, 2) and (1, 0)".
#
# **Predict first:** the values and the view-or-copy answer of each selection; then the contents of `a` after each of the two writes.

# %%
a = np.arange(6).reshape(2, 3)
mask = a > 2                 # <- edit me: try a % 2 == 0
row_list = [1, 0, 1]         # <- edit me
pair_rows, pair_cols = [0, 1], [2, 0]   # <- edit me: two lists of equal length

for text, result in [("a[mask]", a[mask]), ("a[row_list]", a[row_list]),
                     ("a[pair_rows, pair_cols]", a[pair_rows, pair_cols]), ("a[:, 1:]", a[:, 1:]),
                     ("a[:, [2, 0]]", a[:, [2, 0]]), ("a[:, 2:0:-2]", a[:, 2:0:-2]),
                     ("a[:, 2::-2]", a[:, 2::-2]), ("a[row_mask]", a[np.array([True, False])])]:
    print(f"{text:24s} shape {str(result.shape):7s} values {result.tolist()} | shares memory with a: {np.shares_memory(result, a)}")

cube = np.arange(24).reshape(2, 3, 4)
paired = cube[[0, 1], [2, 0]]
print("paired lists on three axes: shape", paired.shape, "| values", paired.tolist())

selected = a[mask]
selected[:] = 0
print("after selected[:] = 0 :", a.tolist())
a[mask] = 0
print("after a[mask] = 0     :", a.tolist())
grid = np.arange(20).reshape(4, 5)
regular_mask, regular_slice = grid[grid % 3 == 0], grid.ravel()[::3]
print("regular positions", regular_mask.tolist(), "| equal values", np.array_equal(regular_mask, regular_slice))
print("mask shares", np.shares_memory(regular_mask, grid), "| slice shares", np.shares_memory(regular_slice, grid))
show(f061._index_kinds)

# %% [markdown]
# **What to notice.** The basic slices share memory; all mask and integer-array selections copy. `2:0:-2` excludes column 0, leaving only column 2. `2::-2` includes 0 and gives the same values as `[2, 0]`, with different sharing. The row mask selects one whole row, shape `(1, 3)`. Writing into `selected` changed nothing in `a`; the assignment `a[mask] = 0` did. The picture's mask selects flat positions spaced by 3. It still copies: syntax, not regularity, decides allocation. The flat slice selects those same values as a view.

# %% [markdown]
# ## Step 8: repeated indices
#
# The cell adds one "for every id" three ways.
#
# **Say it aloud:** "`counts[ids] += 1` reads, adds, and writes back; a repeated id is written several times with the same value."
#
# **Predict first:** the three printed arrays for `ids = [1, 1, 3, 1]`.

# %%
ids = np.array([1, 1, 3, 1])   # <- edit me

counts = np.zeros(5, dtype=int)
counts[ids] += 1
print("counts[ids] += 1 :", counts)
counts = np.zeros(5, dtype=int)
np.add.at(counts, ids, 1)
print("np.add.at        :", counts)
counts = np.zeros(5, dtype=int)
for i in ids:
    counts[i] += 1
print("plain loop       :", counts)

# %% [markdown]
# **What to notice.** The first line counts each distinct id once. `np.add.at` and the loop count every occurrence. An embedding table's gradient needs every occurrence.

# %% [markdown]
# ## Try it 1
#
# For shape `(3, 2, 5)`, find the strides, the flat position of `(2, 1, 3)` and the index of position 22. Work it on paper first.

# %%
shape = (3, 2, 5)
x = np.arange(prod(shape)).reshape(shape)
print("strides:", element_strides(x))
print("position of (2, 1, 3):", int(x[2, 1, 3]))
print("index of 22:", tuple(int(v) for v in np.unravel_index(22, shape)))
assert element_strides(x) == (10, 5, 1) and x[2, 1, 3] == 28

# %% [markdown]
# **Worked answer.** Strides from the right: 1, then `1·5 = 5`, then `5·2 = 10`. Position: `2·10 + 1·5 + 3·1 = 28`. Decode 22: `22 = 2·10 + 2`, `2 = 0·5 + 2`, `2 = 2·1 + 0`, so `(2, 0, 2)`.

# %% [markdown]
# ## Try it 2
#
# `a = arange(40).reshape(5, 8)`. Without running anything, give the shape, base offset, strides and values of `a[1:5:3, 2::2]`.

# %%
a = np.arange(40).reshape(5, 8)
v = a[1:5:3, 2::2]
print("shape", v.shape, "| base offset", element_offset(v, a), "| strides", element_strides(v))
print(v)
assert (v.shape, element_offset(v, a), element_strides(v)) == ((2, 3), 10, (24, 2))

# %% [markdown]
# **Worked answer.** Rows 1 and 4 (two rows); columns 2, 4, 6 (three columns). Base `1·8 + 2·1 = 10`. Strides `(3·8, 2·1) = (24, 2)`. Values `[10, 12, 14]` and `[34, 36, 38]`.

# %% [markdown]
# ## Try it 3
#
# For each expression, say "view" or "copy" before you run: `a[1]`, `a[:, ::-1]`, `a.T`, `a.reshape(3, 4)`, `a.T.reshape(12)`, `a[[0, 2]]`, `a[a > 5]`, `a.copy()`, where `a = arange(12).reshape(4, 3)`.

# %%
a = np.arange(12).reshape(4, 3)
answers = {"a[1]": a[1], "a[:, ::-1]": a[:, ::-1], "a.T": a.T, "a.reshape(3, 4)": a.reshape(3, 4),
           "a.T.reshape(12)": a.T.reshape(12), "a[[0, 2]]": a[[0, 2]], "a[a > 5]": a[a > 5], "a.copy()": a.copy()}
for text, result in answers.items():
    print(f"{text:16s} {'view' if np.shares_memory(result, a) else 'copy'}")
assert [np.shares_memory(r, a) for r in answers.values()] == [True, True, True, True, False, False, False, False]

# %% [markdown]
# **Worked answer.** These basic-indexing results are arrays, so they are views (`a[1]`, `a[:, ::-1]`). Plain integer indices consuming every axis would give a scalar. Transpose: view. This default reshape of a contiguous array: view. Flattening this transpose: copy, because the walk `0, 3, 6, 9, 1, …` has no single step. Other noncontiguous reshapes can stay views, as Step 6 showed. A list of integers or a mask in the brackets: copy. `.copy()`: copy.

# %% [markdown]
# ## Try it 4
#
# Attention output has shape `(B, H, T, Dk) = (1, 2, 2, 3)` with entry `100·h + 10·t + k`. Merge it to `(B, T, H·Dk)` correctly, and show what the shortcut `x.reshape(1, 2, 6)` gives for token 0.

# %%
B, H, T, Dk = 1, 2, 2, 3
x = np.array([[[[100 * h + 10 * t + k for k in range(Dk)] for t in range(T)] for h in range(H)]])
right = x.transpose(0, 2, 1, 3).reshape(B, T, H * Dk)
wrong = x.reshape(B, T, H * Dk)
print("right, token 0:", right[0, 0].tolist())
print("wrong, token 0:", wrong[0, 0].tolist())
assert right[0, 0].tolist() == [0, 1, 2, 100, 101, 102]

# %% [markdown]
# **Worked answer.** The head axis must be moved next to the feature axis before the two are merged: `transpose(0, 2, 1, 3)` gives `(B, T, H, Dk)`, and then the reshape glues each token's `H` pieces. The shortcut glues head 0's token 0 to head 0's token 1 (`0, 1, 2, 10, 11, 12`): same shape, wrong contents.

# %% [markdown]
# ## Try it 5
#
# A view has base offset 0, shape `(3, 4)` and strides `(1, 1)` on a buffer of six entries. How many indices read each buffer position? If one is added once per index, what does the buffer receive?
# For positive lengths `n, m`, addresses run from 0 to `(n - 1) + (m - 1) = n + m - 2`, inclusive: `n + m - 1` positions. This explains the buffer length in the code.

# %%
n, m = 3, 4
buffer = [0] * (n + m - 1)
for i in range(n):
    for j in range(m):
        buffer[0 + i * 1 + j * 1] += 1
print("additions received per position:", buffer, "| total:", sum(buffer), "=", n * m, "indices")
assert buffer == [1, 2, 3, 3, 2, 1]

# %% [markdown]
# **Worked answer.** The address is `i + j`, so position `t` is read by every pair with `i + j = t`: 1, 2, 3, 3, 2, 1 pairs for `t = 0, …, 5`. Twelve additions land on six positions. A stored number that is used at several logical places collects one contribution per use; lesson 062 builds its gradient rules on that.
# To count the pairs, substitute `j = t - i` into `0 <= j <= m - 1`: `t - m + 1 <= i <= t`. Combine with `0 <= i <= n - 1` to get `L = max(0, t - m + 1) <= i <= U = min(n - 1, t)`. There are `max(0, U - L + 1)` integers in that inclusive interval. Each gives one pair. If either axis is empty, no index reads storage; handle that case separately.

# %% [markdown]
# ## Clean up
#
# The cell removes the temporary folder that held the pictures.
#
# **Say it aloud:** "remove the tree at TMP."
#
# **Predict first:** after this cell, does the folder still exist?

# %%
shutil.rmtree(TMP)
print("temporary folder removed:", not TMP.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/07_scientific_python/061_array_storage_shapes_strides_and_indexing.md) and work its "More practice, fully worked" problems on paper.
