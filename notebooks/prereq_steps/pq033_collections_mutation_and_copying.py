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
# # Prereq 033 workbench: collections, mutation and copying
#
# Companion to [lesson 033](../../prereq/lessons/04_python/033_collections_mutation_and_copying.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, as a small table of "which name refers to which object", then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the list and the slice bounds, the nested list that is copied three ways, the size of the grid, the names that are counted, the two sets, and the array, its slice and the update rule. Change one value, predict the new output, run again.
#
# **One rule for the whole notebook.** Identity is tested with `is`. No memory address is ever printed.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `copy` is the standard-library module with `copy.copy` and `copy.deepcopy`. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f033.py`; the cell loads that file by its path so the notebook can draw the same pictures from your values.
#
# **Say it aloud:** "import copy" makes the module named copy available. "import numpy as np" makes NumPy available under the short name np.
#
# **Predict first:** the cell prints the names of the figure functions it found. The lesson shows six figures. The script has one more function, for your own objects. How many names will print?

# %%
import copy
import importlib.util
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f033.py"
spec = importlib.util.spec_from_file_location("f033", script)
f033 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f033)

TMP = Path(tempfile.mkdtemp(prefix="pq033_"))
DRAWERS = ("_index_positions", "_rebind_vs_mutate", "_alias_shallow_deep", "_grid_rows", "_slice_list_vs_array",
           "_dict_counting", "_names_and_objects")


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print([name.strip("_") for name in DRAWERS if hasattr(f033, name)])

# %% [markdown]
# **What to notice.** Seven names. `show(f033._grid_rows, width=3)` draws one of them with the value you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: an index names one position
#
# The cell prints every item of a list with its index from the left and its index from the right, then draws the lesson's first figure for your list.
#
# **Say it aloud:** `values[k]` is "values at index k". `values[-1]` is "the last item of values".
#
# **Predict first:** for a list of five items, which negative index names the same item as index 1? Use the rule left index = length + right index.

# %%
values = [10, 20, 30, 40, 50]   # <- edit me: any list with at least two items
n = len(values)
for k in range(n):
    print(f"index {k} and index {k - n} both hold {values[k]}:", values[k] is values[k - n])
show(f033._index_positions, values=values, start=1, stop=min(4, n))   # <- edit me: start and stop of the shaded slice

# %% [markdown]
# **What to notice.** Every line ends in `True`: the two indexes reach one object. In the picture, the blue row starts at 0 and the red row starts at -1; no row has a number for "one past the end". The lower half shows a slice as two cuts at fence posts.

# %% [markdown]
# ## Step 2: an index that does not exist, and a tuple that is not a tuple
#
# The cell tries the smallest invalid index on each side and shows the difference between `(2)` and `(2,)`.
#
# **Say it aloud:** "try to read values at index n; except when an IndexError is raised, print its name and message."
#
# **Predict first:** what is the type of `(2)`? What is `len((2,))`?

# %%
for bad in (n, -n - 1):
    try:
        print(values[bad])
    except IndexError as error:
        print(f"values[{bad}] fails: {type(error).__name__} - {error}")

grouped = (2)
single = (2,)       # <- edit me: remove the comma and run again
print(type(grouped).__name__, type(single).__name__)
x, y = (2, 5)
x, y = y, x
print("after the swap:", x, y)

# %% [markdown]
# **What to notice.** Both out-of-range indexes raise `IndexError`. `(2)` is an `int`; the comma makes the tuple. The swap works because the right side `y, x` is built as a new tuple before either name is rebound.

# %% [markdown]
# ## Step 3: a slice selects indexes from start up to, not including, stop
#
# The cell builds a slice by a loop over `range(start, stop, step)` and compares it with Python's slice. Then it checks the splitting identity at every fence post.
#
# **Say it aloud:** `values[start:stop:step]` is "values from start up to but not including stop, in steps of step".
#
# **Predict first:** write the indexes the loop will visit. How many items will the slice have? For how many values of `k` will the identity be tested?

# %%
start, stop, step = 1, 4, 1     # <- edit me: keep 0 <= start <= stop <= len(values) and step >= 1
picked = []
for k in range(start, stop, step):
    picked.append(values[k])
    print(f"index {k}: item {values[k]}")
print("loop:", picked, " slice:", values[start:stop:step], " equal:", picked == values[start:stop:step])
print("the slice is a new list:", values[start:stop:step] is values, " full slice equal:", values[:] == values,
      " full slice identical:", values[:] is values)

results = [values[:k] + values[k:] == values for k in range(n + 1)]
print("split identity at every post:", results)
print("reversed:", values[::-1], " out-of-range slice:", values[20:30])

# %% [markdown]
# **What to notice.** The loop and the slice agree for the nonnegative bounds and positive step chosen here. Normalize negative slice bounds by adding the length before comparing start and stop. For a positive step, clip to 0 through the length. For a negative step, an omitted stop means past index 0; an explicit stop of -1 means the last index instead. Thus `values[::-1]` reverses the list, while `values[n-1:-1:-1]` is empty. A slice of a list is a new list even when it has every item: equal (`==`) and not identical (`is`). A full tuple or string slice may reuse its immutable object. The splitting identity is tested at `n + 1` posts and is `True` at each. The out-of-range slice shown is empty and raises no error; an individual out-of-range index raises an error.

# %% [markdown]
# ## Step 4: mutation changes the object; rebinding moves the name
#
# The cell keeps a second name, `watch`, on a list and applies one operation. It reports whether the two names still refer to one object.
#
# **Say it aloud:** `values.append(8)` is "values dot append of eight": change the list. `values = values + [8]` is "values is assigned values plus the list eight": build a new list, move the name.
#
# **Predict first:** after each of the three operations below, is `watch is work` true or false? What does `watch` print?

# %%
work = [10, 20, 30]
watch = work
work.append(8)
print("append:         same object:", watch is work, " watch =", watch)

work = [10, 20, 30]
watch = work
work[0] = 7
print("item assignment: same object:", watch is work, " watch =", watch)

work = [10, 20, 30]
watch = work
work = work + [8]               # <- edit me: change this line to  work += [8]  and predict again
print("work = work + [8]: same object:", watch is work, " watch =", watch, " work =", work)

show(f033._rebind_vs_mutate)

# %% [markdown]
# **What to notice.** `append` and item assignment keep the object: `watch` sees the change. `work = work + [8]` builds a new list: `watch` keeps the old contents. With `+=` the list is extended in place, and `watch` sees it. The picture shows both cases: one row of cells with two arrows, or two rows.

# %% [markdown]
# ## Step 5: `append` returns `None`
#
# The cell runs the classic bug and then the repair.
#
# **Say it aloud:** "values is assigned the value returned by values dot append of three", and that value is None.
#
# **Predict first:** what does `values` print after the buggy line? What error does the next `append` raise?

# %%
values_bug = [1, 2]
values_bug = values_bug.append(3)
print("after the buggy line:", values_bug)
try:
    values_bug.append(4)
except AttributeError as error:
    print(type(error).__name__, "-", error)

values_ok = [1, 2]
values_ok.append(3)
print("repaired:", values_ok)

# %% [markdown]
# **What to notice.** The name ends up bound to `None`, and the list with the right contents is unreachable. The message `'NoneType' object has no attribute 'append'` means "a name I believed was a list is `None`". The repair is this `append` call on its own line because it returns `None`. Other methods have useful results: `copy` returns a new list, and `pop` changes the list while returning the removed item. Check each method's effect and return value.

# %% [markdown]
# ## Step 6: two names for one list (the alias bug)
#
# The cell keeps "the raw scores" with a plain assignment, rescales the working scores in place, and looks at the raw scores. Then it repairs the bug with a copy.
#
# **Say it aloud:** `baseline = scores` is "baseline is assigned scores": a second name, not a second list.
#
# **Predict first:** what does `baseline` print in the first block? In the second?

# %%
scores = [2, 4, 6]              # <- edit me
baseline = scores
for k in range(len(scores)):
    scores[k] = scores[k] / 2
print("BUG   scores:", scores, " baseline:", baseline, " same object:", baseline is scores)

scores = [2, 4, 6]
baseline = scores.copy()
for k in range(len(scores)):
    scores[k] = scores[k] / 2
print("FIXED scores:", scores, " baseline:", baseline, " same object:", baseline is scores)

# %% [markdown]
# **What to notice.** In the first block both names print the halved list: there was only ever one list. No error is raised. In the second block the copy keeps the raw values. An exact match between two things that should differ is the signature of an alias.

# %% [markdown]
# ## Step 7: alias, shallow copy, deep copy
#
# The cell makes all three from one nested list, changes an inner list through each, and reports who sees the change. Then it draws your objects: one row of cells per distinct list object.
#
# **Say it aloud:** "a shallow copy is a new outer list whose positions refer to the same inner lists. For these numerical lists, a deep copy rebuilds the lists at every level; immutable numbers can still be shared."
#
# **Predict first:** fill this table before running. For each of alias, shallow and deep: is the outer list shared with `original`? Is inner list 0 shared? How many list objects will the picture show in total?

# %%
original = [[1], [2]]           # <- edit me: a list of lists
alias = original
shallow = original.copy()
deep = copy.deepcopy(original)

for label, other in (("alias", alias), ("shallow", shallow), ("deep", deep)):
    print(f"{label:8} outer shared: {other is original!s:5}  inner 0 shared: {other[0] is original[0]}")

show(f033._names_and_objects, bindings={"original": original, "alias": alias, "shallow": shallow, "deep": deep})

shallow[0].append(9)
shallow.append([3])
print("after shallow[0].append(9) and shallow.append([3]):")
print("  original:", original)
print("  alias:   ", alias)
print("  shallow: ", shallow)
print("  deep:    ", deep)

# %% [markdown]
# **What to notice.** The picture has one row per list object, found with `is`: `original` and `alias` point to one row; `shallow` has its own outer row whose dashed arrows end on the same inner lists; `deep` has its own outer row and its own inner lists. The appended 9 went into a shared inner list, so `original` and `alias` show it and `deep` does not. The appended row `[3]` went into `shallow`'s own outer list, so only `shallow` shows it. The lesson's three-panel figure is the same picture drawn panel by panel:

# %%
show(f033._alias_shallow_deep)

# %% [markdown]
# ## Step 8: the deep copy's memo keeps sharing that is inside the structure
#
# The cell deep-copies a list that holds one row twice.
#
# **Say it aloud:** "inside the copy, the two positions are still one object; between the copy and the original, no list is shared. Immutable integer items can still be shared safely."
#
# **Predict first:** three `is` tests are printed. Write True or False for each.

# %%
row = [0, 0]
shared = [row, row]
clone = copy.deepcopy(shared)
print("inside the original:", shared[0] is shared[1])
print("inside the clone:   ", clone[0] is clone[1])
print("across the copy:    ", clone[0] is shared[0])
clone[0][0] = 7
print("shared:", shared, " clone:", clone)

# %% [markdown]
# **What to notice.** `True`, `True`, `False`. A deep copy reproduces the structure faithfully, including a row that appears twice. It does not turn a shared row into separate rows.

# %% [markdown]
# ## Step 9: a grid built with `*` repeats one row
#
# The cell builds a grid two ways, writes one entry, and draws both.
#
# **Say it aloud:** `[[0] * width] * rows` is "one row, referenced rows times". `[[0] * width for unused in range(rows)]` is "a new row for each pass".
#
# **Predict first:** how many distinct row objects does each grid have? After `grid[0][0] = 7`, how many 7s does each grid print?
#
# **One new piece of syntax.** The cell defines a helper with `def`. Lesson 034 teaches function definitions. Here, read `def distinct_objects(items):` as "give the name distinct_objects to the indented block; calling it with a list runs the block and gives back the number after `return`". The block counts how many different objects the list refers to, comparing with `is` only.
#
# Inside `any(item is other for other in found)`, the `for` clause is a **generator expression**. It supplies one identity test at a time without building a list, so it needs no square brackets. `any` stops with `True` at the first true result. If all are false, or `found` is empty, it returns `False`. Read the line as "if item is not the same object as any object already found, keep it".

# %%
width, rows = 3, 2              # <- edit me
bad_grid = [[0] * width] * rows
good_grid = [[0] * width for unused in range(rows)]


def distinct_objects(items):
    """Count the distinct objects among items, using `is` only."""
    found = []
    for item in items:
        if not any(item is other for other in found):
            found.append(item)
    return len(found)


print("row objects: bad", distinct_objects(bad_grid), " good", distinct_objects(good_grid))
bad_grid[0][0] = 7
good_grid[0][0] = 7
print("bad: ", bad_grid)
print("good:", good_grid)
show(f033._grid_rows, width=width)

# %% [markdown]
# **What to notice.** The bad grid has one row object whatever `rows` is; the write shows in every row. The good grid has `rows` row objects. Before the write both grids print the same thing; only `is` or a write tells them apart. (The picture always draws two rows; your `width` sets the row length.)

# %% [markdown]
# ## Step 10: a plot you can change: how many objects does each construction make?
#
# The cell counts distinct row objects for grids of growing size, built four ways, and plots the counts.
#
# **Say it aloud:** "the number of row objects equals the number of times the expression that builds a row is evaluated."
#
# **Predict first:** for `rows = 6`, how many distinct row objects does each of the four constructions give: multiplication, comprehension, shallow copy of a comprehension grid compared with the original (count rows across both), deep copy compared with the original?

# %%
sizes = [1, 2, 3, 4, 5, 6]      # <- edit me
by_multiplication, by_comprehension, with_shallow, with_deep = [], [], [], []
for r in sizes:
    multiplied = [[0] * 2] * r
    built = [[0] * 2 for unused in range(r)]
    by_multiplication.append(distinct_objects(multiplied))
    by_comprehension.append(distinct_objects(built))
    with_shallow.append(distinct_objects(built + built.copy()))
    with_deep.append(distinct_objects(built + copy.deepcopy(built)))

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(sizes, by_multiplication, marker="o", linestyle="-", color="#D55E00", label="[[0] * 2] * rows")
ax.plot(sizes, by_comprehension, marker="s", linestyle="--", color="#0072B2", label="comprehension")
ax.plot(sizes, with_shallow, marker="^", linestyle=":", color="#009E73", label="comprehension grid + its shallow copy")
ax.plot(sizes, with_deep, marker="D", linestyle="-.", color="#777777", label="comprehension grid + its deep copy")
ax.set_xlabel("rows in the grid")
ax.set_ylabel("distinct row objects (counted with `is`)")
ax.set_title("Multiplication makes 1 row object; a deep copy doubles the count; a shallow copy adds none")
ax.set_xticks(sizes)
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()
print("multiplication:", by_multiplication)
print("comprehension: ", by_comprehension)
print("with shallow:  ", with_shallow)
print("with deep:     ", with_deep)

# %% [markdown]
# **What to notice.** The multiplication line is flat at 1. The comprehension line is `rows`. The shallow-copy line lies exactly on the comprehension line (the triangles sit on the squares): a shallow copy adds an outer list and no row. The deep-copy line is `2 × rows`.

# %% [markdown]
# ## Step 11: arrays: a slice is a view, and `-=` writes in place
#
# The cell runs the same two lines on a list and on a NumPy array, then the "save the best weights" bug with three update styles.
#
# **Say it aloud:** on an array, `part = values[1:3]` is "part is a view of values from one to three". `weights -= step` is "subtract in place". `weights = weights - step` is "build a new array and rebind".
#
# **Predict first:** after `part[0] = 99`, what does the list print? What does the array print? Then, for each of the three blocks, what does `best` print?

# %%
as_list = [10, 20, 30, 40]      # <- edit me
part = as_list[1:3]
part[0] = 99
print("list: ", as_list, part)

as_array = np.array([10, 20, 30, 40])
part = as_array[1:3]
part[0] = 99
print("array:", as_array, part, " identical:", part is as_array, " shares memory:", np.shares_memory(part, as_array))

gradient = np.array([2.0, 2.0])
rate = 0.5                      # <- edit me

weights = np.array([1.0, 2.0])
best = weights
weights -= rate * gradient
print("alias, in place:   best =", best)

weights = np.array([1.0, 2.0])
best = weights.copy()
weights -= rate * gradient
print("copy, in place:    best =", best)

weights = np.array([1.0, 2.0])
best = weights
weights = weights - rate * gradient
print("alias, new array:  best =", best)

show(f033._slice_list_vs_array)

# %% [markdown]
# **What to notice.** The list keeps 20 at index 1; the array shows 99. The view is a different array object (`identical: False`) that looks at the same numbers (`shares memory: True`). With an alias and an in-place update, `best` is overwritten. A copy protects it. The third block also protects it, but only because that update line happens to build a new array.

# %% [markdown]
# ## Step 12: a dictionary of counts
#
# The cell runs the counting loop and prints the dictionary after every pass, then draws it.
#
# **Say it aloud:** "counts at name is assigned counts dot get of name default zero, plus one."
#
# **Predict first:** write the dictionary after each pass. In what order will `list(counts)` give the keys? What do the values add up to?

# %%
names = ("red", "blue", "red")  # <- edit me
counts = {}
for name in names:
    counts[name] = counts.get(name, 0) + 1
    print(f"after {name!r}: {counts}")
print("keys in insertion order:", list(counts), " sorted:", sorted(counts), " total:", sum(counts.values()))
print("get does not insert:", counts.get("green", 0), "green" in counts)
show(f033._dict_counting, names=names)

# %% [markdown]
# **What to notice.** One key per distinct name, in order of first arrival. A repeated name changes a value and does not move the key. The values add up to the number of items. `get` with a default returned 0 for an absent key and left the dictionary unchanged.

# %% [markdown]
# ## Step 13: sets
#
# The cell builds two sets and computes the three operations, with the size check from the lesson.
#
# **Say it aloud:** `expected - observed` is "expected without observed": the members of expected that are not in observed. Read `|` as "union" and `&` as "intersect". Boolean `or` and `and` return operands and are different operations. The literal `{"r3", "r1", "r1"}` reads "the set literal r three, r one, r one"; its repeated item leaves two members.
#
# **Predict first:** write the four results as sorted lists. Check: size of union = size of first + size of second - size of intersection.

# %%
observed = {"r3", "r1", "r1"}   # <- edit me
expected = {"r1", "r2", "r3"}   # <- edit me
both = observed & expected
print("both:      ", sorted(both))
print("missing:   ", sorted(expected - observed))
print("unexpected:", sorted(observed - expected))
print("either:    ", sorted(observed | expected))
print("size check:", len(observed | expected) == len(observed) + len(expected) - len(both))
records = ["r1", "r1", "r2"]
print("records:", len(records), " distinct:", len(set(records)))

# %% [markdown]
# **What to notice.** Each operator builds a new set. The size check is `True` for any two sets. Converting the records to a set loses the fact that `r1` occurred twice.

# %% [markdown]
# ## Try it 1
#
# Without running, give `data[-3]`, `data[2:5]`, `data[::-2]` and `data[5:2]` for `data = [3, 6, 9, 12, 15, 18]`. Then run the cell to check.

# %%
data = [3, 6, 9, 12, 15, 18]
print(data[-3], data[2:5], data[::-2], data[5:2])
assert data[-3] == data[len(data) - 3] == 12
assert data[2:5] == [9, 12, 15]
assert data[::-2] == [18, 12, 6]
assert data[5:2] == []

# %% [markdown]
# **Worked answer.** `data[-3]`: `6 - 3 = 3`, and index 3 holds 12. `data[2:5]`: indexes 2, 3, 4, so `[9, 12, 15]`. `data[::-2]`: begin at the last index, 5, and move left by 2: indexes 5, 3, 1, so `[18, 12, 6]`. `data[5:2]`: the step is positive and the start is not less than the stop, so the slice is empty.

# %% [markdown]
# ## Try it 2
#
# Trace by hand: `a = [1, 2]`, `b = a`, `c = list(a)`, `a.append(3)`, `b = b + [4]`, `c += [5]`. Give the final `a`, `b`, `c` and say which pairs are the same object.

# %%
a = [1, 2]
b = a
c = list(a)
a.append(3)
b = b + [4]
c += [5]
print(a, b, c, a is b, a is c, b is c)
assert a == [1, 2, 3] and b == [1, 2, 3, 4] and c == [1, 2, 5]
assert not (a is b) and not (a is c) and not (b is c)

# %% [markdown]
# **Worked answer.** `b = a` is an alias; `c = list(a)` is a new list `[1, 2]`. `a.append(3)` changes the list that `a` and `b` share: `[1, 2, 3]`. `b = b + [4]` builds a new list `[1, 2, 3, 4]` from the shared list and rebinds `b`; `a` keeps `[1, 2, 3]`. `c += [5]` extends `c`'s own list in place: `[1, 2, 5]`. At the end there are three list objects and no two names share one.

# %% [markdown]
# ## Try it 3
#
# A list `history` should hold a snapshot of `state` after each of three steps. The code below appends `state` itself. Predict what `history` prints, then repair it so that it holds `[[1], [1, 2], [1, 2, 3]]`.

# %%
state = []
history = []
for step in (1, 2, 3):
    state.append(step)
    history.append(state)
print("BUG  ", history, " all one object:", history[0] is history[2])

state = []
history = []
for step in (1, 2, 3):
    state.append(step)
    history.append(state.copy())
print("FIXED", history, " all one object:", history[0] is history[2])
assert history == [[1], [1, 2], [1, 2, 3]]

# %% [markdown]
# **Worked answer.** `history.append(state)` stores a reference to the one list `state`, three times. After the loop all three positions show the final contents, `[1, 2, 3]`. The repair appends `state.copy()`: a new list at each step. A shallow copy is enough here because the items are integers.

# %% [markdown]
# ## Try it 4
#
# `config = {"layers": [64, 64], "rate": 0.1}`. Make a variant with a third layer of 32 and a rate of 0.01, leaving `config` unchanged. Show that `variant = config.copy()` fails for one of the two changes and repair it.

# %%
config = {"layers": [64, 64], "rate": 0.1}
variant = config.copy()
variant["rate"] = 0.01
variant["layers"].append(32)
print("BUG   config:", config)

config = {"layers": [64, 64], "rate": 0.1}
variant = copy.deepcopy(config)
variant["rate"] = 0.01
variant["layers"].append(32)
print("FIXED config:", config, " variant:", variant)
assert config == {"layers": [64, 64], "rate": 0.1}
assert variant == {"layers": [64, 64, 32], "rate": 0.01}

# %% [markdown]
# **Worked answer.** `config.copy()` is a shallow copy: a new dictionary whose values are the same objects. `variant["rate"] = 0.01` rebinds a key in the new dictionary, so `config` keeps 0.1. `variant["layers"].append(32)` mutates the list that both dictionaries refer to, so `config` gains the 32. `copy.deepcopy(config)` gives the variant its own list.

# %% [markdown]
# ## Try it 5
#
# `table = np.array([[1.0, 2.0], [3.0, 4.0]])`. Take the first row, double it, and keep `table` unchanged. Show the version that changes `table`, and two repairs.

# %%
table = np.array([[1.0, 2.0], [3.0, 4.0]])
first = table[0]
first *= 2
print("BUG     table:", table.tolist(), " shares memory:", np.shares_memory(first, table))

table = np.array([[1.0, 2.0], [3.0, 4.0]])
first = table[0].copy()
first *= 2
print("FIXED A table:", table.tolist(), " first:", first.tolist())

table = np.array([[1.0, 2.0], [3.0, 4.0]])
doubled = table[0] * 2
print("FIXED B table:", table.tolist(), " doubled:", doubled.tolist())
assert table.tolist() == [[1.0, 2.0], [3.0, 4.0]] and doubled.tolist() == [2.0, 4.0]

# %% [markdown]
# **Worked answer.** `table[0]` is a view of the first row. `first *= 2` writes in place through the view, so `table` becomes `[[2, 4], [3, 4]]`. Repair A copies the row before the in-place operation. Repair B uses `table[0] * 2`, which builds a new array and leaves the view's numbers alone.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/04_python/033_collections_mutation_and_copying.md) and work its "More practice, fully worked" section on paper.
