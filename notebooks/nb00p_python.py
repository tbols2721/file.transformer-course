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
# # Notebook 0p-python: the Python tour, one small program at a time
#
# Companion to [Day 0 primer: Python](../tutorial/00_primer_python.md).
#
# The lesson's code is three files, and this notebook **imports** all three (nothing is copied):
#
# - `code/day0/python_tour.py` holds the lesson's short programs in a dictionary called `SECTIONS` (one program per name: `types`, `names`, `strings`, ...). The lesson runs them with `python_tour.py <name>`.
# - `code/day0/python_sum_bench.py` holds `measure(n, repeats)`, the lesson's stopwatch for "list sum versus NumPy sum".
# - `code/day0/python_attention_copy.py` holds `make_copy(source, destination)`, which writes an edited copy of `code/01_attention_numpy.py` with different widths `d_k`.
#
# **What you can tinker with**
# - which of the lesson's programs runs (by name), and your own edited version of each one
# - the output you predict for a program, compared line by line with what Python really prints
# - the list, the slice, the loop values, the default argument, the array and the bias in the small examples
# - the input sizes and the number of repeats of the list-versus-NumPy timing
# - the widths `d_k` in the edited copy of the attention demonstration
#
# Every value you can change is marked `# <- edit me`. Change it and re-run that cell (`Shift+Enter`).
#
# **Run time:** a few seconds on a laptop CPU. Nothing is written to the repository: the two sections of the lesson that save a file (`files`, `pathjson`) and the edited attention copy are pointed at a temporary folder that the last cell deletes.
#
# **How to use each step.** Before each code cell: what the cell does in plain words, a **Say it aloud** line for the key expression, and a **Predict first** prompt. Write your prediction down *before* you run the cell. After the cell, **What to notice** says what the output shows.

# %% [markdown]
# ## Step 0: import the lesson's three files and build one helper, `run`
#
# `sys.path` is the list of folders Python searches when it meets `import something`. We add the lesson's folder to it, then import the three files as modules. A **module** is a `.py` file that has been imported; its top-level names are reached with a dot, as in `tour.SECTIONS`.
#
# The helper `run` takes a program **as text**, prints it with line numbers, executes it, and prints what it printed. If you hand it a prediction, it compares your lines with the real ones. It executes the text exactly as the lesson's script does (`exec(compile(...))`), inside a temporary working folder.
#
# **Say it aloud:** `tour.SECTIONS["names"]` is "tour dot SECTIONS, at the key names": "look in the module tour, take its dictionary SECTIONS, and fetch the value stored under the key `names`".
#
# **Predict first:** the lesson's title says "the 20 things you will use every day". Will `len(tour.SECTIONS)` be exactly 20?

# %%
import sys
sys.dont_write_bytecode = True          # same effect as the lesson's `python -B`: leave no __pycache__ behind
sys.path.insert(0, "../code/day0")      # the lesson's scripts live here

import contextlib
import importlib.util
import io
import os
import tempfile
import textwrap
import traceback
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
# %matplotlib inline

import python_tour as tour
import python_sum_bench as bench
import python_attention_copy as attention_copy

REPO = Path("..").resolve()                                  # the repository root (this notebook runs in notebooks/)
TMP_HOLDER = tempfile.TemporaryDirectory(prefix="nb00p_python_")
TMP = Path(TMP_HOLDER.name)                                  # every file this notebook writes goes here


def compare(prediction, actual):
    """Print predicted and real output side by side; return how many lines agree."""
    guess = prediction.strip("\n").splitlines() if prediction.strip() else []
    real = actual.splitlines()
    width = max([len("you predicted")] + [len(g) for g in guess]) + 2
    print(f"{'line':<5} {'you predicted':<{width}} {'Python printed':<34} same?")
    same = 0
    for i in range(max(len(guess), len(real))):
        g = guess[i] if i < len(guess) else "(nothing)"
        r = real[i] if i < len(real) else "(nothing)"
        same += g == r
        print(f"{i + 1:<5} {g:<{width}} {r:<34} {'yes' if g == r else 'NO'}")
    print(f"agreement: {same} of {max(len(guess), len(real))} lines")
    return same


def run(program, prediction=None, show=True):
    """Execute a program given as text, the way python_tour.py does. Returns everything it printed."""
    source = textwrap.dedent(program).strip("\n")
    if show:
        print("THE PROGRAM")
        for number, line in enumerate(source.splitlines(), 1):
            print(f"{number:>2} | {line}")
    out = io.StringIO()
    with contextlib.chdir(TMP), contextlib.redirect_stdout(out):
        try:
            exec(compile(source, "<my_program>", "exec"), {"__name__": "__main__"})
        except Exception as error:                       # report the failure in one line instead of stopping the notebook
            line = traceback.extract_tb(error.__traceback__)[-1].lineno
            print(f"STOPPED on line {line} with {type(error).__name__}: {error}")
    printed = out.getvalue()
    if show:
        print("\nWHAT IT PRINTED")
        print(printed, end="" if printed.endswith("\n") or not printed else "\n")
    if prediction is not None:
        print("\nYOUR PREDICTION BESIDE THE REAL OUTPUT")
        compare(prediction, printed)
    return printed


print("number of programs in tour.SECTIONS:", len(tour.SECTIONS))
print("their names:", ", ".join(tour.SECTIONS))
print("type of SECTIONS:", type(tour.SECTIONS).__name__, "| type of one value:", type(tour.SECTIONS["names"]).__name__)

# %% [markdown]
# **What to notice.** `SECTIONS` is a `dict` whose values are `str`: each program is stored as plain text. The count is larger than 20 because a few of the lesson's 20 entries have two programs (for example `numpy` and `numpy_shapes`, `cli` and `cli_args`). Text only becomes a running program when something executes it; that is what `run` does.

# %% [markdown]
# ## 1. Values and types (lesson entry 1)
#
# A **value** is one piece of data (`3`, `0.5`, `True`, `None`, `"4"`). Every value has a **type**, and the type decides what an operator does. `+` between two `int` values adds; `+` between two `str` values glues them end to end. `/` always gives a `float`.
#
# **Say it aloud:** `type(count).__name__` is "the name of the type of count". `"4" + "2"` is "the string four concatenated with the string two".
#
# **Predict first:** the program's last line prints three things: `"4" + "2"`, `4 + 2`, and `4 / 2`. Write all three in `my_prediction`. (The stored prediction contains a common wrong answer.)

# %%
my_prediction = '''
int float
bool None
42 6 2
'''                                     # <- edit me: one printed line per line

printed = run(tour.SECTIONS["types"], my_prediction)

# %% [markdown]
# **What to notice.** `4 / 2` prints `2.0`, not `2`: true division returns a `float` even when the answer is whole. Use `//` when you want an `int` (floor division). `"4" + "2"` is the text `42`, not the number forty-two; you can see that only by its type.

# %% [markdown]
# ## 2. A name is a label on an object, not a box (lesson entry 2, the lesson's "one-command proof")
#
# `x = [1, 2]` builds one list object and **binds** the name `x` to it. `y = x` does **not** copy the list: it binds a second name to the *same* object. `y.append(3)` **mutates** (changes in place) that one object, so `x` shows the change too. `y = [9]` **rebinds** `y` to a brand-new list and leaves `x` alone.
#
# **Say it aloud:** `y = x` is "y is bound to the object x is bound to". `y is x` is "y and x are the same object" (same identity, not just equal contents).
#
# **Predict first:** two lines are printed. What is `x` after `y.append(3)`? What is `x` after `y = [9]`?

# %%
my_prediction = '''
[1, 2] True
[1, 2] [9]
'''                                     # <- edit me

printed = run(tour.SECTIONS["names"], my_prediction)

# %% [markdown]
# **What to notice.** The first line shows `[1, 2, 3]`: the append through `y` is visible through `x`, because there is one list with two names. The second line shows `x` unchanged by `y = [9]`: rebinding moves a label, it does not touch the object the label used to be on.
#
# The next cell shows the same thing with identities. `id(obj)` is a number that is different for every object alive at the same time. The cell prints `True`/`False` for "same object?" instead of the raw numbers, because the raw numbers change every run.
#
# **Predict first:** after `z = x.copy()`, is `z == x`? Is `z is x`?

# %%
x = [1, 2]                              # <- edit me
y = x                                   # a second name for the same list
z = x.copy()                            # a new list with equal contents

print("y is x :", y is x, "   id(y) == id(x):", id(y) == id(x))
print("z == x :", z == x, "   (equal contents)")
print("z is x :", z is x, "  (different objects)")
y.append(3)
print("after y.append(3):  x =", x, "  y =", y, "  z =", z)

# %% [markdown]
# **What to notice.** `==` asks "equal contents?"; `is` asks "the very same object?". The copy `z` is equal at first but is a different object, so the append does not reach it.

# %% [markdown]
# ## 3. Strings and f-strings (lesson entry 3)
#
# An **f-string** is a string with an `f` before the opening quote. Inside it, `{...}` is replaced by the value of the expression between the braces. After a colon you can give a **format specifier**: `.2f` means "fixed-point, two digits after the decimal point".
#
# **Say it aloud:** `f"loss={0.125:.2f}"` is "an f-string: the text loss equals, then zero point one two five formatted to two decimal places".
#
# **Predict first:** what does `f"{0.125:.2f}"` show: `0.12` or `0.13`?

# %%
printed = run(tour.SECTIONS["strings"])

value = 0.125                           # <- edit me (try 0.135, 2/3, 1234.5)
print()
for spec in (".2f", ".4f", "8.3f", ".1%", ".2e"):
    print(f"format spec {spec!r:>7} gives {format(value, spec)!r}")

# %% [markdown]
# **What to notice.** `0.125` formatted with `.2f` shows `0.12`. Python rounds the stored binary value, and `0.125` is stored exactly, so the tie goes to the even digit. Formatting changes only what is *displayed*; `value` keeps all its digits. The width in `8.3f` pads on the left with spaces, which is how the tables in this tutorial line up.

# %% [markdown]
# ## 4. Lists, dictionaries, tuples, sets, and slicing (lesson entries 4 and 5)
#
# - a **list** `[2, 2, 5]` is an ordered, changeable sequence;
# - a **dict** `{"width": 8}` maps keys to values;
# - a **tuple** `(3, 8)` is an ordered sequence that cannot be changed (shapes are tuples);
# - a **set** keeps each value once, in no promised order.
#
# Indexing counts from 0. A negative index counts from the end. A **slice** `values[start:stop:step]` takes items from `start` up to but **not including** `stop`.
#
# **Say it aloud:** `values[1:3]` is "values from index one up to but not including three". `values[::2]` is "every second item of values". `values[-1]` is "the last item of values".
#
# **Predict first:** with `values = [10, 20, 30, 40]`, write `values[1:3]` and `values[::2]`.

# %%
printed = run(tour.SECTIONS["collections"])
print()
printed = run(tour.SECTIONS["slices"])

# %% [markdown]
# **What to notice.** `values[1:3]` has two items (indices 1 and 2): the number of items in `a:b` is `b - a`. `copy = values[:]` makes a new list, so `copy[0] = 99` leaves `values` alone. Compare with section 2, where `y = x` made no copy.
#
# The next cell lets you try any slice and prints which indices it selects.
#
# **Predict first:** which indices does `[-3:]` select from a list of six items?

# %%
values = [10, 20, 30, 40, 50, 60]       # <- edit me
my_slice = slice(-3, None)              # <- edit me: slice(start, stop, step) is what values[start:stop:step] means

indices = list(range(len(values)))[my_slice]
print("values      :", values)
print("index       :", list(range(len(values))))
print("from the end:", [i - len(values) for i in range(len(values))])
print("the slice   :", my_slice)
print("selects indices", indices, "-> items", values[my_slice])

# %% [markdown]
# **What to notice.** `slice(-3, None)` is the object Python builds for `[-3:]`; `None` means "no bound on that side". The row "from the end" shows the negative index of every position.

# %% [markdown]
# ## 5. `if`, `for`, `while`: follow the running total (lesson entry 6)
#
# Indentation decides which lines belong to a loop or an `if`. A `for` loop binds its name to each item in turn and runs the indented block once per item. `total += value` means `total = total + value`.
#
# **Say it aloud:** `for value in (0, 4, -2, 3):` is "for each value in the tuple zero, four, minus two, three". `total += value` is "add value into total".
#
# **Predict first:** the lesson's program adds only the positive values. What is `total` at the end?

# %%
printed = run(tour.SECTIONS["control"])

items = (0, 4, -2, 3)                   # <- edit me
total = 0
print("\nthe same loop, printing every pass:")
print(f"{'pass':<5} {'value':>5} {'value > 0':>10} {'total after':>12}")
for number, value in enumerate(items, 1):
    if value > 0:
        total += value
    print(f"{number:<5} {value:>5} {str(value > 0):>10} {total:>12}")

# %% [markdown]
# **What to notice.** The table is a **trace**: one row per pass through the loop. Only the passes where the condition is `True` change `total`. When a loop surprises you, print a row per pass exactly like this.

# %% [markdown]
# ## 6. Functions, `return`, and the default-argument trap (lesson entry 7)
#
# `def` **defines** a function: it binds a name to the function and does not run the body. A **call** `remember("a")` runs the body. `return` hands a value back to the caller. A parameter with `=` has a **default**, used when the caller gives nothing.
#
# The lesson's gotcha: Python evaluates a default value **once, when `def` runs**, not on every call. A default list is therefore one list shared by all calls. The lesson's `remember` avoids the trap by using `None` as the default and building a fresh list inside.
#
# **Say it aloud:** `def remember(value, history=None):` is "define remember, taking value, and history which defaults to None".
#
# **Predict first:** the cell defines `trap(value, history=[])` and calls it twice with one argument. What does the second call return?

# %%
printed = run(tour.SECTIONS["functions"])


def trap(value, history=[]):            # the default list is built once, here
    history.append(value)
    return history


first = trap("a")
print("\ntrap('a') returned", first)
second = trap("b")                      # <- edit me: add more calls and watch the list grow
print("trap('b') returned", second)
print("same list both times?", first is second)
print("the default stored on the function:", trap.__defaults__)

# %% [markdown]
# **What to notice.** The lesson's `remember("b")` returns `['b']`; `trap("b")` returns `['a', 'b']`, because both calls appended to the one default list stored on the function (`trap.__defaults__`). The lesson's version also calls `.copy()` on a list the caller passes in, which is why `old` is still `['start']` afterwards: the function does not mutate its argument.

# %% [markdown]
# ## 7. Comprehensions, and the three-rows trap (lesson entry 9)
#
# A **list comprehension** builds a list in one expression: `[n * n for n in range(4)]`. `range(4)` produces `0, 1, 2, 3` (it stops *before* 4). An `if` at the end keeps only some items.
#
# **Say it aloud:** `[n * n for n in range(4)]` is "the list of n times n, for each n in range four".
#
# **Predict first:** the cell builds a grid two ways, `[[0, 0] for _ in range(3)]` and `[[0, 0]] * 3`, then sets entry `[0][1] = 9` in each. How many 9s appear in each grid?

# %%
printed = run(tour.SECTIONS["comprehensions"])

n_rows = 3                              # <- edit me
good = [[0, 0] for _ in range(n_rows)]  # the inner list is built once per pass: n_rows different lists
bad = [[0, 0]] * n_rows                 # one inner list, referred to n_rows times
good[0][1] = 9
bad[0][1] = 9
print("\ncomprehension:", good, " number of 9s:", sum(row.count(9) for row in good))
print("list * n     :", bad, " number of 9s:", sum(row.count(9) for row in bad))
print("rows of `bad` are the same object:", all(row is bad[0] for row in bad))

# %% [markdown]
# **What to notice.** This is section 2 again. `[[0, 0]] * 3` repeats a *reference* to one inner list, so one assignment shows up in every row. The comprehension runs `[0, 0]` afresh on each pass, giving separate rows.

# %% [markdown]
# ## 8. Classes and dataclasses (lesson entries 10 and 15)
#
# A **class** is a recipe for objects that carry their own data. `__init__` runs when you create one; `self` is the object being built or used; `self.value` is a piece of data stored on that object (an **attribute**). A **method** is a function defined inside the class and called with a dot. A **dataclass** writes `__init__` and a readable printout for you from a list of typed fields; this tutorial uses one for model configuration.
#
# **Say it aloud:** `counter = Counter(2)` is "counter is a new Counter starting at two". `counter.step()` is "call counter's step method".
#
# **Predict first:** `Counter(2)` then `print(counter.step(), counter.value)`: which two numbers?

# %%
printed = run(tour.SECTIONS["classes"])
print()
printed = run(tour.SECTIONS["dataclass"])

# %% [markdown]
# **What to notice.** `step()` both changes the object (`self.value += 1`) and returns the new value, so both printed numbers are the same. The dataclass prints itself as `Config(width=16, heads=2)`: the field you passed replaced its default, the other kept it.

# %% [markdown]
# ## 9. Exceptions, and reading a failure from the bottom up (lesson entries 12 and 19)
#
# When Python cannot carry out a step it **raises an exception**. `try:` marks the lines that may fail; `except ValueError as error:` runs only if that kind of exception was raised; `finally:` runs either way.
#
# The lesson's `traceback` section fails on purpose (it asks an empty dict for the key `"width"`). A real traceback lists the chain of calls, **most recent call last**: read the last line first (the exception's type and message), then the line just above it (where it happened). The helper `run` shows that last line in one sentence.
#
# **Say it aloud:** `except ValueError as error:` is "if a ValueError is raised, bind it to the name error and run this block".
#
# **Predict first:** which exception type does `read_width({})` raise: `ValueError`, `KeyError` or `IndexError`?

# %%
printed = run(tour.SECTIONS["exceptions"])
print()
printed = run(tour.SECTIONS["traceback"])

# %% [markdown]
# **What to notice.** `int("cat")` raised `ValueError`, the `except` block printed it, and `cleanup ran` appeared anyway. The second program had no `try`, so it stopped: a missing dictionary key is a `KeyError`, and the message is the missing key itself. The line number points inside `read_width`, where the lookup happened, not at the call on the last line.

# %% [markdown]
# ## 10. Files, `with`, `pathlib` and JSON (lesson entries 13 and 17)
#
# `Path("work/day0/python_note.txt")` describes a location; nothing exists until you write. `with path.open("w") as stream:` opens the file and **guarantees it is closed** when the indented block ends. JSON is a text format for nested lists and dictionaries; `json.dumps` turns Python data into text, `json.loads` turns text back into data.
#
# The lesson's two programs write under `work/day0` *relative to the folder they run from*. Here `run` executes them inside the temporary folder, so the repository's `work/` is not touched; the cell then lists what appeared.
#
# **Say it aloud:** `with path.open("w", encoding="utf-8") as stream:` is "with the file at path opened for writing as stream, do the block, then close it".
#
# **Predict first:** after `json.loads`, what is the type of the loaded object: `str`, `dict` or `list`?

# %%
printed = run(tour.SECTIONS["files"])
print()
printed = run(tour.SECTIONS["pathjson"])

print("\nfiles now in the temporary folder ($TMP):")
for path in sorted(p for p in TMP.rglob("*") if p.is_file()):
    print(f"  $TMP/{path.relative_to(TMP).as_posix():<34} {path.stat().st_size:>3} bytes  content: {path.read_text(encoding='utf-8')!r}")

# %% [markdown]
# **What to notice.** A JSON object (`{...}`) comes back as a Python `dict`. The file holds text (`{"width": 8}`), and the number `8` is an `int` again after loading. The byte counts are the lengths of the text, including the newline `\n` in the note.

# %% [markdown]
# ## 11. NumPy: shape, broadcasting, elementwise versus matrix product (lesson entry 18)
#
# A NumPy **array** is a grid of numbers of one type. Its **shape** is a tuple: `(2, 2)` means 2 rows and 2 columns. `x + bias` with shapes `(2, 2)` and `(2,)` **broadcasts**: the bias row is added to every row. `x * x` multiplies entry by entry; `x @ x.T` is the matrix product (rows of the left times columns of the right). `x.sum(axis=1)` adds along axis 1 (across each row), leaving one number per row.
#
# **Say it aloud:** `x @ x.T` is "x matmul x transpose". `x.sum(axis=1)` is "sum x along axis one".
#
# **Predict first:** with `x = [[1, 2], [3, 4]]`, what is the top-left entry of `x * x`? Of `x @ x.T`?

# %%
printed = run(tour.SECTIONS["numpy"])
print()
printed = run(tour.SECTIONS["numpy_shapes"], show=False)
print("numpy_shapes printed:\n" + printed)

# %% [markdown]
# **What to notice.** `x * x` has top-left `1.0` (1 times 1); `x @ x.T` has top-left `5.0` (1·1 + 2·2, the first row dotted with itself). Same symbols on the page, different operations. In `numpy_shapes`, `x[:, :1]` keeps the column axis (shape `(2, 1)`), and `keepdims=True` keeps the row means as a column so that subtracting them broadcasts across each row.
#
# The picture below shows broadcasting as three grids. Change `x` or `bias` and re-run.

# %%
x = np.array([[1., 2.], [3., 4.]])      # <- edit me: any (rows, 2) array
bias = np.array([10., 20.])             # <- edit me: length must equal the number of columns of x

stretched = np.broadcast_to(bias, x.shape)       # what NumPy behaves as if it built
grids = [("x  " + str(x.shape), x), ("bias " + str(bias.shape) + " repeated down the rows", stretched),
         ("x + bias  " + str((x + bias).shape), x + bias)]
fig, axes = plt.subplots(1, 3, figsize=(10, 2.6))
for ax, (title, grid) in zip(axes, grids):
    ax.imshow(grid, cmap="Blues", vmin=0, vmax=float((x + bias).max()) * 1.4)
    for (i, j), number in np.ndenumerate(grid):
        ax.text(j, i, f"{number:g}", ha="center", va="center", fontsize=13)
    ax.set_title(title, fontsize=10)
    ax.set_xticks(range(grid.shape[1])); ax.set_yticks(range(grid.shape[0]))
    ax.set_xlabel("column (axis 1)"); ax.set_ylabel("row (axis 0)")
fig.suptitle("Broadcasting: the (2,) bias is added to every row of the (2, 2) array", y=1.04)
plt.show()
print("x + bias =", (x + bias).tolist())

# %% [markdown]
# **What to notice.** The middle grid is never really built; NumPy behaves *as if* the bias had been copied down the rows. The rule: compare shapes from the right; two sizes are compatible if they are equal or one of them is 1 (or missing).

# %% [markdown]
# ## 12. Measure: Python list sum versus NumPy sum (lesson section 4)
#
# The lesson's question: for integers `0 … n−1` that already exist, how many times faster is `array.sum()` than `sum(values)`? The lesson's `bench.measure(n, repeats)` builds both containers **outside** the timed part, checks both sums against the exact formula `n(n−1)/2`, times each `repeats` times in alternating order, and returns every sample plus the **median** (the middle value when the samples are sorted).
#
# First one call, looked at closely.
#
# **Say it aloud:** `result["median_seconds"]["list"]` is "result at median seconds, at list": a dictionary inside a dictionary.
#
# **Predict first:** write down the list/NumPy ratio you expect for one million integers, and yes or no: "it exceeds 10".

# %%
n = 1_000_000                           # <- edit me
repeats = 7                             # <- edit me

result = bench.measure(n, repeats)
print("keys of the result:", ", ".join(result))
print(f"n = {result['n']:,}   exact sum n(n-1)/2 = {result['sum']:,}   dtype = {result['dtype']}")
for name, samples in result["samples_seconds"].items():
    print(f"{name:>5} samples (ms):", " ".join(f"{1000 * s:7.3f}" for s in samples),
          f" -> median {1000 * result['median_seconds'][name]:.3f} ms")
ratio = result["median_seconds"]["list"] / result["median_seconds"]["numpy"]
print(f"list / numpy ratio of medians = {ratio:.1f}   (exceeds 10: {ratio > 10})")

# %% [markdown]
# **What to notice.** Timings are measurements, so these numbers change from run to run and from machine to machine; that is why the lesson repeats the run three times and reports a range. Look at the two rows of samples: the list samples sit close together, while the NumPy samples are tiny, so the same absolute jitter moves them (and the ratio) proportionally more. The lesson's reference outputs (in its collapsed "Author's reference outputs" block) show the same thing: the list median barely moves between runs and the NumPy median does.
#
# Now the lesson's second variable, input size. The cell measures several sizes and plots both medians and the ratio.
#
# **Predict first:** if `n` is ten times larger, how many times longer should each sum take? Does the *ratio* change with `n`?

# %%
sizes = [1_000, 10_000, 100_000, 1_000_000]      # <- edit me
runs_per_size = 3                                # <- edit me: the lesson uses three runs to see the spread

rows = []
for size in sizes:
    measured = [bench.measure(size, 7)["median_seconds"] for _ in range(runs_per_size)]
    ratios = [m["list"] / m["numpy"] for m in measured]
    rows.append((size, np.median([m["list"] for m in measured]), np.median([m["numpy"] for m in measured]), ratios))

print(f"{'n':>10} {'list ms':>10} {'numpy ms':>10} {'ratios of the runs':>28} {'range':>14}")
for size, list_s, numpy_s, ratios in rows:
    print(f"{size:>10,} {1000 * list_s:>10.4f} {1000 * numpy_s:>10.4f} {'  '.join(f'{r:6.1f}' for r in ratios):>28}"
          f" {min(ratios):6.1f}-{max(ratios):<6.1f}")

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8))
left.loglog(sizes, [1000 * r[1] for r in rows], "o-", label="Python list: sum(values)")
left.loglog(sizes, [1000 * r[2] for r in rows], "s-", label="NumPy: array.sum()")
left.set_xlabel("n (number of integers)"); left.set_ylabel("median time (milliseconds)")
left.set_title("Time against size, both axes logarithmic"); left.legend(); left.grid(alpha=0.3, which="both")
for size, _, _, ratios in rows:
    right.plot([size] * len(ratios), ratios, "o", color="tab:green")
right.axhline(10, color="gray", linestyle="--", label="the lesson's threshold: 10")
right.set_xscale("log"); right.set_ylim(bottom=0)
right.set_xlabel("n (number of integers)"); right.set_ylabel("list time / NumPy time")
right.set_title("Ratio of medians, one dot per run"); right.legend(); right.grid(alpha=0.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** On the left, the list line is straight: ten times the integers costs about ten times the time ("linear in n"). The NumPy line is nearly flat at the small sizes and only then climbs at the same slope: for a short array the fixed cost of making the call at all is most of the time. The vertical gap between the lines is the ratio. On the right, the vertical scatter of the dots at one size is the run-to-run spread. The lesson's rule applies: if the ranges of two sizes overlap, the data do not show that size matters. Read the table's first and last columns to see how the ratio at the smallest size compares with the others on your machine.
#
# **What this does not show** (the lesson's words): the cost of *building* the list or the array, of converting between them, or of any operation other than a sum.

# %% [markdown]
# ## 13. Read real code and change one thing: the widths `d_k` (lesson section 3)
#
# The lesson has you run `code/01_attention_numpy.py`, then make an edited copy in which the widths `[4, 64, 512]` become `[8, 32, 128]`, and run the copy. The helper `attention_copy.make_copy(source, destination)` does the edit; the lesson writes the copy to `work/day0/attention_dk.py`. Here the destination is the temporary folder.
#
# The cell (1) makes the copy, (2) lists exactly which lines differ, (3) imports the original and the copy as two modules, and (4) calls `demo_why_scale()` in each, keeping the first three printed lines (the variance table).
#
# **Say it aloud:** `var(q.k)` is "the variance of q dot k": how spread out the dot product of two random vectors is. `q.k / sqrt(d_k)` is "q dot k divided by the square root of d k".
#
# **Predict first:** each entry of `q` and `k` is a random number with variance 1. For width `d_k = 32`, is the variance of the dot product near 1, near 32, or near 32² ?

# %%
source_file = REPO / "code" / "01_attention_numpy.py"
copy_file = TMP / "attention_dk.py"
edited_text = attention_copy.make_copy(source_file, copy_file)

original_lines = source_file.read_text(encoding="utf-8").splitlines()
edited_lines = edited_text.splitlines()
print(f"copy saved to $TMP/{copy_file.name}; lines in each file: {len(original_lines)} and {len(edited_lines)}")
for number, (before, after) in enumerate(zip(original_lines, edited_lines), 1):
    if before != after:
        print(f"  line {number}: {before.strip()!r}  ->  {after.strip()!r}")


def load(path, name):
    """Import the .py file at `path` as a module called `name` (its main guard keeps the demos from running)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def variance_table(module):
    """Call module.demo_why_scale() and return its variance lines as (d_k, var raw, var scaled)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        module.demo_why_scale()
    lines = [line for line in out.getvalue().splitlines() if line.startswith("d_k=")]
    table = []
    for line in lines:
        print("   ", line)
        parts = line.replace("=", " ").split()            # ['d_k', '4', 'var(q.k)', '3.99', 'var(q.k/sqrt(d_k))', '1.00']
        table.append((int(parts[1]), float(parts[3]), float(parts[5])))
    return table


print("\noriginal file, demo_why_scale():")
original_table = variance_table(load(source_file, "attention_original"))
print("edited copy, demo_why_scale():")
edited_table = variance_table(load(copy_file, "attention_edited"))

# %% [markdown]
# **What to notice.** Exactly two lines changed, both `for d_k in [...]` lines inside `demo_why_scale`; `make_copy` refuses to work if it does not find that text exactly twice. The printed tables are the ones in the lesson's recorded output (original widths, then the new widths). In both, the raw variance is close to the width `d_k` itself and the scaled variance stays close to 1.
#
# The plot puts the six rows on one picture.

# %%
both = sorted(original_table + edited_table)
widths = [row[0] for row in both]
fig, ax = plt.subplots(figsize=(7, 4))
ax.loglog(widths, [row[1] for row in both], "o-", label="var(q·k): grows with the width")
ax.loglog(widths, [row[2] for row in both], "s-", label="var(q·k / sqrt(d_k)): stays near 1")
ax.loglog(widths, widths, ":", color="gray", label="the line variance = d_k")
for d_k, raw, _ in both:
    ax.annotate(f"{raw:g}", (d_k, raw), textcoords="offset points", xytext=(-8, 8), fontsize=8)
ax.set_xticks(widths); ax.set_xticklabels([str(w) for w in widths]); ax.minorticks_off()
ax.set_xlabel("width d_k (number of entries in q and in k)"); ax.set_ylabel("variance over 10,000 random pairs")
ax.set_title("Why attention divides by sqrt(d_k): measured by the lesson's script")
ax.set_ylim(top=3 * max(row[1] for row in both))             # head room for the top label
ax.legend(); ax.grid(alpha=0.3)
plt.show()
print("largest distance of a scaled variance from 1:", f"{max(abs(row[2] - 1) for row in both):.2f}")

# %% [markdown]
# **What to notice.** The round markers lie on the dotted line: a dot product of `d_k` independent products, each of variance 1, has variance `d_k`. Dividing a quantity by `sqrt(d_k)` divides its variance by `d_k`, which brings every square marker back to about 1. As the lesson says, these measurements do not prove the rule (Chapter 8 §8.2 derives it); they show the scaling is not cosmetic.

# %% [markdown]
# ## Try it
#
# Four exercises. For each: change what it says, **predict**, then run the answer cell below it and compare.
#
# ### Try it 1: alias or copy?
# A function receives a list and appends to it. Does the caller's list change? Predict the two printed lines of the program in the next cell before running it.

# %%
exercise_1 = '''
def add_end(items):
    items.append("end")
    return items
mine = ["a"]
result = add_end(mine)
print(mine, result is mine)
safe = add_end(mine.copy())
print(mine, safe)
'''                                     # <- edit me

my_prediction = '''
['a'] False
['a'] ['a', 'end']
'''                                     # <- edit me: this stored prediction is the common wrong answer

printed = run(exercise_1, my_prediction)

# %% [markdown]
# **Worked answer.** Passing a list to a function binds the parameter `items` to the *same* list (section 2 again), so `append` changes the caller's list and `result is mine` is `True`. Passing `mine.copy()` protects the caller: the function appends to the copy.
#
# ### Try it 2: slices
# For `values = list(range(10))`, predict `values[2:8:3]`, `values[-2:]` and `values[::-1][:3]`.

# %%
values = list(range(10))                # <- edit me
answers = {"values[2:8:3]": values[2:8:3], "values[-2:]": values[-2:], "values[::-1][:3]": values[::-1][:3]}
for expression, answer in answers.items():
    print(f"{expression:<18} = {answer}")
print("number of items in values[2:8:3]:", len(range(2, 8, 3)), "(start 2, then 5; 8 is not reached)")

# %% [markdown]
# **Worked answer.** `[2:8:3]` starts at index 2 and steps by 3 while staying below 8. `[-2:]` is the last two items. `[::-1]` is the whole list reversed, and `[:3]` then takes its first three, which are the last three of the original in reverse order.
#
# ### Try it 3: the default-argument trap, fixed
# Rewrite `trap` from section 6 so that two one-argument calls return `['a']` and `['b']`. Predict what `fixed.__defaults__` shows.

# %%
def fixed(value, history=None):         # <- edit me: this is the lesson's pattern
    if history is None:
        history = []                    # a new list on every call that gives no history
    history.append(value)
    return history


print(fixed("a"), fixed("b"))
print("the default stored on the function:", fixed.__defaults__)
shared = []
fixed("x", shared); fixed("y", shared)
print("a list the caller passes in is still shared on purpose:", shared)

# %% [markdown]
# **Worked answer.** The stored default is `None`, which cannot be mutated, and the list is created inside the body, so it is created on every call. The lesson's `remember` goes one step further and copies a list the caller passes in.
#
# ### Try it 4: does the scaling hold at a width the lesson never tried?
# Pick your own widths. Predict the raw variance for each (it should be near the width) and run. This cell uses the original module's own random generator and the same two lines of arithmetic as `demo_why_scale`.

# %%
my_widths = [2, 16, 256]                # <- edit me
pairs = 10_000                          # <- edit me: fewer pairs gives a noisier estimate

attention = load(source_file, "attention_try_it")
print(f"{'d_k':>5} {'var(q.k)':>10} {'var(q.k/sqrt(d_k))':>20} {'raw / d_k':>10}")
for d_k in my_widths:
    q = attention.rng.normal(size=(pairs, d_k))      # (pairs, d_k)
    k = attention.rng.normal(size=(pairs, d_k))      # (pairs, d_k)
    dots = (q * k).sum(-1)                           # (pairs,)
    print(f"{d_k:>5} {dots.var():>10.2f} {(dots / np.sqrt(d_k)).var():>20.2f} {dots.var() / d_k:>10.3f}")

# %% [markdown]
# **Worked answer.** The last column stays near 1 for every width: the raw variance is the width, up to sampling noise. With fewer `pairs` the estimates wander further from the exact value; that wandering is the "variance source" the lesson asks you to name in every experiment.

# %% [markdown]
# ## Clean up
#
# Delete the temporary folder and confirm that nothing was left behind.

# %%
TMP_HOLDER.cleanup()
print("temporary folder still exists:", TMP.exists())
