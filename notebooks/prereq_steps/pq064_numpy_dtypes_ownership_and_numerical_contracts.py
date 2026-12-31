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
# # Prereq 064 workbench: NumPy dtypes, ownership and numerical contracts
#
# Companion to [lesson 064](../../prereq/lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the values and dtype of the first array, the numbers cast to int8, the start and factor on the int8 circle, the dtypes in the promotion table, the pixels of the tiny image, the array of the in-place experiments, the index that makes a view or a copy, the view whose strides are traced, the targets of the broadcast loss, and the tolerances of the closeness test. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy and Matplotlib. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. The lesson's figures are drawn by `code/prereq_steps/figures/f064.py`; the cell loads that file by its path so that the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "import numpy as np" makes the module NumPy available under the short name `np`.
#
# **Predict first:** the cell prints the names of the figure functions it found. How many figures does the lesson show?

# %%
import importlib.util
import shutil
import struct
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f064.py"
spec = importlib.util.spec_from_file_location("f064", script)
f064 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f064)

TMP = Path(tempfile.mkdtemp(prefix="pq064_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print(sorted(name.strip("_") for name in dir(f064)
             if name.startswith("_") and not name.startswith("__") and callable(getattr(f064, name))
             and name != "_boxes"))

# %% [markdown]
# **What to notice.** Five figure functions. `show(f064._int8_wheel, start=120, factor=2)` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: an array's metadata
#
# The cell builds one small array and prints its shape, number of axes, number of entries, dtype, bytes per entry and total bytes.
#
# **Say it aloud:** "a dot dtype" is how each entry is stored; "a dot nbytes" is size times itemsize.
#
# **Predict first:** for the values and dtype below, compute `size` and `nbytes` by hand.

# %%
values = [[1, 2, 3], [4, 5, 6]]      # <- edit me
dtype = np.float32                   # <- edit me: np.int8, np.int64, np.float64, ...
a = np.array(values, dtype=dtype)
print("shape", a.shape, " ndim", a.ndim, " size", a.size)
print("dtype", a.dtype, " itemsize", a.itemsize, " nbytes", a.nbytes)
assert a.nbytes == a.size * a.itemsize

# %% [markdown]
# **What to notice.** Two rows of three entries: `size = 6`. float32 takes four bytes, so `nbytes = 24`. Change the dtype to `np.int8` and the total drops to 6 bytes while the printed values stay the same.

# %% [markdown]
# ## Step 2: a cast changes values
#
# The cell casts whole numbers to int8 in two ways: with the hand rule (remainder modulo 256, read as a signed byte) and with `astype`.
#
# **Say it aloud:** "n mod 256" is the remainder after dividing by 256.
#
# **Predict first:** apply the rule to each number in `numbers` on paper.

# %%
numbers = [240, 300, -129, 255, 128, 100]     # <- edit me


def wrap_int8(n):
    r = n % 256
    return r - 256 if r >= 128 else r


by_rule = [wrap_int8(n) for n in numbers]
by_numpy = np.array(numbers, dtype=np.int64).astype(np.int8).tolist()
print("numbers:", numbers)
print("rule   :", by_rule)
print("astype :", by_numpy)
assert by_rule == by_numpy
try:
    np.array(numbers, dtype=np.int64).astype(np.int8, casting="same_value")
    print("same_value: accepted")
except ValueError as error:
    print("same_value: ValueError:", error)

# %% [markdown]
# **What to notice.** `240 -> -16`, `300 -> 44`, `-129 -> 127`, `255 -> -1`, `128 -> -128`; `100` fits and stays. The default cast said nothing; `casting="same_value"` refused because at least one value would change. Make every number fit (between -128 and 127) and it accepts.

# %% [markdown]
# ## Step 3: integer overflow on the int8 circle
#
# The cell multiplies an int8 array by a small whole number and draws the lesson's circle for the same numbers.
#
# **Say it aloud:** "the result wraps" means the true result minus a whole number of 256s.
#
# **Predict first:** `start * factor` in whole numbers, then what int8 stores.

# %%
start, factor = 120, 2               # <- edit me (keep start between 0 and 127, factor 2 or 3)
stored = (np.array([start], dtype=np.int8) * factor).tolist()[0]
print("true result:", start * factor, " stored in int8:", stored, " rule:", wrap_int8(start * factor))
print("widened first:", (np.array([start], dtype=np.int8).astype(np.int64) * factor).tolist()[0])
show(f064._int8_wheel, start=start, factor=factor)
assert stored == wrap_int8(start * factor)

# %% [markdown]
# **What to notice.** `120 * 2 = 240`, stored as `240 - 256 = -16`. On the circle the dashed arc starts at 120, crosses the bar between 127 and -128, and stops at -16. Widening the operand before multiplying gives 240.

# %% [markdown]
# ## Step 4: promotion, predicted then run
#
# The cell prints the result dtype of several operations on a float32 array and on an int64 array, then draws the table of `np.result_type` for the dtypes you list.
#
# **Say it aloud:** "the result type of int thirty-two and float thirty-two" is their common promoted dtype. The operation's own rules also determine its output dtype.
#
# **Predict first:** the dtype of each of the six operations. Then compare `np.result_type(i64, 2)` with the dtypes of `i64 / 2` and `i64 == 2`.

# %%
f32 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
i64 = np.arange(3)
for label, result in [("f32 * 2.0", f32 * 2.0), ("f32 * np.float64(2.0)", f32 * np.float64(2.0)),
                      ("f32 / np.sqrt(2)", f32 / np.sqrt(2)), ("f32 + i64", f32 + i64),
                      ("i64 + 0.5", i64 + 0.5), ("i64 // 2", i64 // 2)]:
    print(f"{label:24s} -> {result.dtype}")
print("common dtype:", np.result_type(i64, 2), "division:", (i64 / 2).dtype,
      "comparison:", (i64 == 2).dtype)
names = ("int8", "uint8", "int32", "int64", "float32", "float64")     # <- edit me
show(f064._promotion_table, names=names)

# %% [markdown]
# **What to notice.** A Python float adapts to the array (`float32`). A NumPy float64 scalar, the result of `np.sqrt(2)`, and an int64 array do not: each gives `float64`. The common dtype for `i64` and 2 is int64, but division returns float64 and comparison returns bool. In the table, thick borders mark a common dtype different from both operands: `int8` with `uint8` gives `int16`; `int32` or `int64` with `float32` gives `float64`. int64 and float64 both use eight bytes, so the border does not mean a larger storage width.

# %% [markdown]
# ## Step 5: the pixel bug and its assertion
#
# The cell subtracts 128 from uint8 pixels the wrong way and the right way, and compares each with Python-integer arithmetic.
#
# **Say it aloud:** "image minus 128, entry by entry".
#
# **Predict first:** which pixels wrap, and to what?

# %%
pixels = [100, 200, 30, 250]         # <- edit me (whole numbers from 0 to 255)
image = np.array(pixels, dtype=np.uint8)
wrong = image - 128
right = image.astype(np.int16) - 128
reference = [p - 128 for p in pixels]
print("uint8 :", wrong.tolist(), " equals reference:", wrong.tolist() == reference)
print("int16 :", right.tolist(), " equals reference:", right.tolist() == reference)
try:
    assert wrong.tolist() == reference, "integer overflow"
except AssertionError as error:
    print("assertion caught the bug:", error)
assert right.tolist() == reference

# %% [markdown]
# **What to notice.** Pixels below 128 wrap: `100 -> 228`, `30 -> 158`. Printing a comparison does not stop execution. The `assert` on the uint8 result raises, and the demonstration catches that exception. The int16 version equals the Python-integer reference and passes its assertion. If you choose only pixels at least 128, both results pass because no difference is negative.

# %% [markdown]
# ## Step 6: in place or new
#
# The cell runs `a = a + 1` and `a += 1` on fresh copies of one array, each watched through a second name.
#
# **Say it aloud:** "a becomes a plus one" builds a new array; "a plus-equals one" writes into the old one.
#
# **Predict first:** what does the watcher show after each?

# %%
start_values = [1.0, 2.0, 3.0]       # <- edit me
a = np.array(start_values)
watcher = a
a = a + 1
print("a = a + 1 : watcher", watcher.tolist(), " same object:", a is watcher)
b = np.array(start_values)
watcher = b
b += 1
print("b += 1    : watcher", watcher.tolist(), " same object:", b is watcher)
counts = np.array([1, 2, 3])
counts[...] = counts + 0.5
print("int array assigned its values plus 0.5:", counts.tolist())
assert b is watcher and a is not watcher

# %% [markdown]
# **What to notice.** After `a = a + 1` the watcher still shows the old values. After `b += 1` it shows the new ones. The last line is the silent one: an integer array assigned `values + 0.5` keeps its old values, because the fraction is dropped when the result is stored.

# %% [markdown]
# ## Step 7: view or copy
#
# The cell indexes one array two ways, asks `np.shares_memory`, writes through each result and draws the lesson's memory picture.
#
# **Say it aloud:** "a slice is a view; an index list is a copy".
#
# **Predict first:** after both writes, which entries of `data` changed?

# %%
data = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
by_slice = data[:, 1:2]              # <- edit me: try data[0], data[::-1], data[:, ::2]
by_list = data[:, [1]]               # <- edit me: try data[[0]], data[data > 2]
print("slice shares:", np.shares_memory(by_slice, data), " list shares:", np.shares_memory(by_list, data))
by_slice[...] = -1.0
by_list[...] = -2.0
print("data after both writes:", data.tolist())
show(f064._view_copy)
assert np.shares_memory(by_slice, data) and not np.shares_memory(by_list, data)

# %% [markdown]
# **What to notice.** Only the write through the slice reached `data`: column 1 is now `-1.0`. The write of `-2.0` went into the copy's own buffer.

# %% [markdown]
# ## Step 8: strides and byte offsets
#
# The cell takes a view, computes the byte position of one of its entries from the view's start and strides, and decodes the eight bytes found there.
#
# **Say it aloud:** "offset equals start plus i times stride zero plus j times stride one".
#
# **Predict first:** the strides of your view, and the byte of entry `[i, j]`.

# %%
base = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
view = base[:, ::-1]                 # <- edit me: base.T, base[:, ::2], base[1:, 1:]
i, j = 1, 2                          # <- edit me (a legal index of the view)
raw = base.tobytes()
start_byte = view.__array_interface__["data"][0] - base.__array_interface__["data"][0]
offset = start_byte + i * view.strides[0] + j * view.strides[1]
decoded = struct.unpack("d", raw[offset:offset + 8])[0]
print("shape", view.shape, " strides", view.strides, " start byte", start_byte)
print(f"view[{i},{j}] is at byte {offset}; the bytes there decode to {decoded}; the view says {view[i, j]}")
show(f064._strides)
assert decoded == view[i, j]

# %% [markdown]
# **What to notice.** The reversed view has strides `(24, -8)` and starts at byte 16. Entry `[1, 2]` is at `16 + 24 - 16 = 24`, which holds `3.0`. No data moved to make the view; only the start and the strides changed.

# %% [markdown]
# ## Step 9: the broadcast loss
#
# The cell computes a mean squared error for perfect predictions of shape `(N, 1)` against targets of shape `(N,)`, with and without the shape check.
#
# **Say it aloud:** "stop here unless the two shapes are equal".
#
# **Predict first:** the wrong loss for your targets: the mean of `(t_i - t_j)**2` over all pairs.

# %%
targets = (1.0, 2.0, 3.0)            # <- edit me
target = np.array(targets)
prediction = target[:, None].copy()
wrong_loss = float(np.mean((prediction - target) ** 2))
right_loss = float(np.mean((prediction - target[:, None]) ** 2))
print("shapes", prediction.shape, target.shape, " residual shape", (prediction - target).shape)
print("wrong loss", wrong_loss, " right loss", right_loss)
try:
    assert prediction.shape == target.shape, f"shapes differ: {prediction.shape} and {target.shape}"
except AssertionError as error:
    print("the check:", error)
show(f064._broadcast_residual, target=targets)

# %% [markdown]
# **What to notice.** The wrong loss is `12/9 = 1.333...` for a perfect model; the right loss is `0.0`. The assertion names both shapes. In the picture, the crossed cells are comparisons between different examples. Try constant targets `(5.0, 5.0)`: both losses become zero, but the shape assertion still rejects the mismatch. A zero loss does not prove that targets align.

# %% [markdown]
# ## Step 10: an accumulator's dtype
#
# The cell sums 2^18 ones followed by 2^18 values of 0.1, all float32, with an entry-by-entry float32 running total and with a float64 accumulator.
#
# **Say it aloud:** "the accumulator is the variable that holds the running total".
#
# **Predict first:** the float32 gap at `2^18` is `2^-5 = 0.03125`. What does each added `0.1` become?

# %%
n = 512 * 512
terms = np.concatenate([np.ones(n, dtype=np.float32), np.full(n, 0.1, dtype=np.float32)])
running = np.cumsum(terms)[-1]
print("float32 running total / count:", running / np.float32(terms.size))
print("float64 accumulator          :", np.mean(terms, dtype=np.float64))
print("gap at 2**18 in float32      :", float(np.spacing(np.float32(2**18))))
assert float(running) == 2**18 + 2**18 * 0.09375

# %% [markdown]
# **What to notice.** Each `0.1` is rounded to `0.09375` (three gaps) when added to a total near `2^18`, so the float32 running mean is `0.546875` where the true mean is `0.55`. The float64 accumulator keeps the digits.

# %% [markdown]
# ## Step 11: finite checks and tolerances
#
# The cell applies the `isclose` inequality by hand and with NumPy, then tests two tiny vectors that differ by a factor of two.
#
# **Say it aloud:** "the difference is at most a-tol plus r-tol times the size of the reference".
#
# **Predict first:** with the defaults, are `1e-10` and `2e-10` "close"?

# %%
rtol, atol = 1e-05, 1e-08            # <- edit me: try atol = 0.0
computed = np.array([1e-10, -3e-10])
reference = np.array([2e-10, -6e-10])
allowance = atol + rtol * np.abs(reference)
print("differences:", np.abs(computed - reference).tolist())
print("allowances :", allowance.tolist())
print("by hand    :", (np.abs(computed - reference) <= allowance).tolist())
print("np.isclose :", np.isclose(computed, reference, rtol=rtol, atol=atol).tolist())
losses = np.array([0.9, 0.7, np.nan, 0.6])
print("all finite :", bool(np.isfinite(losses).all()), " positions not finite:", np.flatnonzero(~np.isfinite(losses)).tolist())

# %% [markdown]
# **What to notice.** With the default `atol = 1e-08` both entries pass although each computed value is half its reference: the allowance is a hundred times larger than the numbers. Set `atol = 0.0` and both fail. The finite check finds the NaN at position 2.

# %% [markdown]
# ## Try it 1
#
# By hand, find what is stored for uint8 `200 + 100`, for int8 `-100 - 100`, and for int16 `200 * 200`. Then run the cell.

# %%
r1 = (np.array([200], dtype=np.uint8) + np.uint8(100)).tolist()[0]
r2 = (np.array([-100], dtype=np.int8) - np.int8(100)).tolist()[0]
r3 = (np.array([200], dtype=np.int16) * np.int16(200)).tolist()[0]
print(r1, r2, r3)
assert (r1, r2, r3) == (44, 56, -25536)

# %% [markdown]
# **Worked answer.** `300 - 256 = 44`. `-200 + 256 = 56`. `40000` is at least `32768`, so `40000 - 65536 = -25536`.

# %% [markdown]
# ## Try it 2
#
# This is the lesson's practice problem 2. `x` is float32, `n` is int64, `p` is uint8. Predict the nine dtypes, then run the cell.

# %%
x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
n = np.array([1, 2, 3], dtype=np.int64)
p = np.array([1, 2, 3], dtype=np.uint8)
answers = [("x * 0.1", (x * 0.1).dtype), ("x * np.float64(0.1)", (x * np.float64(0.1)).dtype),
           ("x + n", (x + n).dtype), ("p + 1", (p + 1).dtype), ("p + n", (p + n).dtype),
           ("p / 2", (p / 2).dtype), ("x.mean()", x.mean().dtype), ("n.mean()", n.mean().dtype),
           ("p.sum()", p.sum().dtype)]
for label, found in answers:
    print(f"{label:22s} -> {found}")
assert [str(found) for _, found in answers] == ["float32", "float64", "float64", "uint8", "int64", "float64",
                                                 "float32", "float64", "uint64"]

# %% [markdown]
# **Worked answer.** Python numbers adapt to the array (`float32`, `uint8`). NumPy scalars and arrays do not (`float64`, `float64`, `int64`). True division gives `float64`. A float mean keeps its dtype; an integer mean is `float64`. A sum of a narrow unsigned integer is kept in `uint64`.

# %% [markdown]
# ## Try it 3
#
# `scale` should return its input multiplied by two and leave the input alone. Write the two assertions that prove it, and find out which of the two versions passes.

# %%
def scale_in_place(x):
    x *= 2
    return x


def scale_new(x):
    return x * 2


for function in (scale_in_place, scale_new):
    original = np.array([1.0, 2.0])
    saved = original.copy()
    result = function(original)
    unchanged = np.array_equal(original, saved)
    separate = not np.shares_memory(result, original)
    print(f"{function.__name__:15s} input unchanged: {unchanged}  result separate: {separate}")
assert unchanged and separate

# %% [markdown]
# **Worked answer.** The two assertions are `assert np.array_equal(original, saved)` with `saved` copied before the call, and `assert not np.shares_memory(result, original)`. The loop prints these conditions for both functions; the final `assert` checks them for the last function, `scale_new`. `scale_in_place` would fail both assertions; `scale_new` passes both.

# %% [markdown]
# ## Try it 4
#
# `m = np.arange(6, dtype=np.int16).reshape(2, 3)`. Predict the strides of `m`, of `m.T` and of `m[:, ::-1]`, and which of `m.T.reshape(-1)` and `m.reshape(-1)` shares memory with `m`.

# %%
m = np.arange(6, dtype=np.int16).reshape(2, 3)
print("m", m.strides, " m.T", m.T.strides, " m[:, ::-1]", m[:, ::-1].strides)
print("m.reshape(-1) shares:", np.shares_memory(m.reshape(-1), m), "  m.T.reshape(-1) shares:", np.shares_memory(m.T.reshape(-1), m))
assert (m.strides, m.T.strides, m[:, ::-1].strides) == ((6, 2), (2, 6), (6, -2))

# %% [markdown]
# **Worked answer.** int16 takes two bytes, and a row has three entries: strides `(6, 2)`. The transpose swaps them: `(2, 6)`. Reversing columns negates the column stride: `(6, -2)`. `m.reshape(-1)` walks the bytes with a constant step and is a view. `m.T.reshape(-1)` would need the jumps `+6, -4, +6, -4, +6`, so it is a copy.

# %% [markdown]
# ## Try it 5
#
# Centre each row of a square matrix. One of the two lines below is wrong. Predict which, and write a check that tells them apart.

# %%
S = np.array([[1.0, 2.0], [10.0, 20.0]])
first = S - S.mean(axis=1)
second = S - S.mean(axis=1, keepdims=True)
for name, result in (("without keepdims", first), ("with keepdims", second)):
    print(f"{name:17s} {result.tolist()}  row sums {result.sum(axis=1).tolist()}")
assert np.allclose(second.sum(axis=1), 0.0) and not np.allclose(first.sum(axis=1), 0.0)

# %% [markdown]
# **Worked answer.** Without `keepdims` the row means have shape `(2,)` and are lined up with the columns, so the rows are not centred: their sums are `-13.5` and `13.5`. With `keepdims=True` the means have shape `(2, 1)`, each row loses its own mean, and every row sums to zero. The check is that the row sums are zero.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md) and work its "More practice, fully worked" section on paper.
