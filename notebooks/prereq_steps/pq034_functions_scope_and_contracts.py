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
# # Prereq 034 workbench: functions, scope and contracts
#
# Companion to [lesson 034](../../prereq/lessons/04_python/034_functions_scope_and_contracts.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, as a small table of frames ("which names exist in which call, and what they refer to"), then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the arguments of the traced call, the names looked up through the scopes, the list passed to a mutating and a rebinding function, the values collected through a default, the batch size and the range of record counts, and the array given to an in-place function. Change one value, predict the new output, run again.
#
# **One rule for the whole notebook.** Identity is tested with `is`. No memory address is ever printed.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `math` is the standard-library module with `math.isfinite` and `math.ceil`. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f034.py`; the cell loads that file by its path so the notebook can draw the same pictures, two of them from your values.
#
# **Say it aloud:** "import math" makes the module named math available. "def show of draw, star-star settings" defines a function; the body does not run until `show` is called.
#
# **Predict first:** the cell defines the function `show` and then prints a list of names. Does defining `show` draw anything?

# %%
import importlib.util
import math
import sys
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f034.py"
spec = importlib.util.spec_from_file_location("f034", script)
f034 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f034)

TMP = Path(tempfile.mkdtemp(prefix="pq034_"))
DRAWERS = ("_call_frames", "_scope_lookup", "_pass_object", "_default_shared", "_batch_count")


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print([name.strip("_") for name in DRAWERS if hasattr(f034, name)])

# %% [markdown]
# **What to notice.** Five names, and no picture: the `def show` statement bound the name `show` to a function object and ran no body. `**settings` in the header collects any keyword arguments of a call into a dictionary, and `draw(plt, target, **settings)` passes them on.

# %% [markdown]
# ## Step 1: a definition runs no body; a call does
#
# The cell defines `affine`, prints a line, then calls the function with your arguments. The body announces itself and shows its frame with `locals()`.
#
# **Say it aloud:** `affine(3, 2, 1)` is "affine of three, two, one": call affine with arguments three, two and one.
#
# **Predict first:** in what order do the lines "defined", "the body is running" and the result appear? What does the frame hold?

# %%
def affine(x, slope, offset):
    print("  the body is running; frame:", locals())
    return slope * x + offset


print("defined; affine is a", type(affine).__name__)
x_value, slope_value, offset_value = 3, 2, 1   # <- edit me: three numbers
result = affine(x_value, slope_value, offset_value)
print("result:", result)
print("is 'slope' a global name?", "slope" in globals())
show(f034._call_frames, x=x_value, slope=slope_value, offset=offset_value)

# %% [markdown]
# **What to notice.** "defined" prints before "the body is running". The frame holds the three parameters bound to your three arguments. `slope` is not a global name: it existed only inside the call. The picture shows the same three moments for your numbers: before the call, during it, after the return.

# %% [markdown]
# ## Step 2: return is not print
#
# The cell calls a function that prints and a function that returns, and uses each result in arithmetic.
#
# **Say it aloud:** "return two times value" ends the call and gives the value to the caller. "print two times value" writes text and returns `None`, not the printed value.
#
# **Predict first:** what does `answer` hold after `answer = display_double(4)`? What happens when 1 is added to it?

# %%
def display_double(value):
    print(2 * value)


def double(value):
    return 2 * value


number = 4   # <- edit me
answer = display_double(number)
print("display_double returned:", answer)
try:
    print(answer + 1)
except TypeError as error:
    print("BUG  ", type(error).__name__, "-", error)
print("FIXED", double(number) + 1)

# %% [markdown]
# **What to notice.** `display_double` shows the doubled number and returns `None`; adding 1 to `None` fails. `double` returns the number, and the caller can go on computing.

# %% [markdown]
# ## Step 3: position, keyword, and the errors of a wrong call
#
# The cell calls `affine` in three correct ways and four incorrect ways.
#
# **Say it aloud:** `affine(3, offset=1, slope=2)` is "affine of three, with offset equal to one and slope equal to two".
#
# **Predict first:** which of the four incorrect calls is missing an argument, and which binds a parameter twice?

# %%
def affine_quiet(x, slope, offset):
    return slope * x + offset


print(affine_quiet(3, 2, 1), affine_quiet(3, offset=1, slope=2), affine_quiet(1, 2, 3))
bad_calls = [   # <- edit me: add a wrong call of your own, as a pair (positional arguments, keyword arguments)
    ((3, 2), {}),
    ((3, 2, 1, 0), {}),
    ((3, 2), {"slope": 5}),
    ((3, 2), {"offst": 1}),
]
for positional, keywords in bad_calls:
    try:
        affine_quiet(*positional, **keywords)
    except TypeError as error:
        print(positional, keywords, "->", error)

# %% [markdown]
# **What to notice.** The same three numbers in another order give 5 where the first two calls give 7. Each wrong call is refused with a message that names the parameter involved.

# %% [markdown]
# ## Step 4: each call has its own local names
#
# The cell runs the lesson's `rescale` twice and prints the module-level `scale` in between.
#
# **Say it aloud:** "the local name scale" for the parameter; "the global name scale" for the one bound at the top level.
#
# **Predict first:** after the first call sets its local `scale` to 99, what is the global `scale`? What is the local `scale` at the start of the second call?

# %%
scale = 10   # <- edit me


def rescale(value, scale):
    result = value * scale
    scale = 99
    print("  frame at the end of the call:", locals())
    return result


print(rescale(3, 2))
print("global scale:", scale)
print(rescale(4, 5))

# %% [markdown]
# **What to notice.** The global `scale` keeps your value. Each call's frame ends with its own `scale` at 99, and the second call started from 5, not from 99: the first frame was gone.

# %% [markdown]
# ## Step 5: where a name is found
#
# The cell runs the nested example from the lesson's picture and then draws the picture. In its f-string, `{name!r}` formats `name` with `repr`, so string names appear in quotes. Assignment to a bare name is local unless declared `global` or `nonlocal`.
#
# **Say it aloud:** "local, then enclosing, then global, then built-in".
#
# **Predict first:** for the line `return min(scaled, limit)`, at which of the four levels is each of `min`, `scaled` and `limit` found?

# %%
limit = 10   # <- edit me


def outer():
    factor = 3   # <- edit me

    def inner(value):
        scaled = value * factor
        return min(scaled, limit)

    return inner(4)


print("result:", outer())
for name in ("limit", "factor", "min"):   # <- edit me: names to look for among the global names
    print(f"is {name!r} a global name of this notebook?", name in globals())
show(f034._scope_lookup)

# %% [markdown]
# **What to notice.** `limit` is a global name; `factor` is not (it lives in `outer`'s frame during the call); `min` is not either (it is a built-in). The picture is drawn for the lesson's values, limit 10 and factor 3: the search goes outward from the innermost box and stops at the first box that has the name.

# %% [markdown]
# ## Step 6: two scope bugs, failing and repaired
#
# The cell shows a local name that hides a built-in, and a local name read before it is bound.
#
# **Say it aloud:** "cannot access local variable count where it is not associated with a value": count is local here, and it has no object yet.
#
# **Predict first:** which line of `total_bug` fails, and with which type of error?

# %%
def total_bug(values):
    sum = 0
    for value in values:
        sum = sum + value
    return sum(values)


count = 0


def count_bug():
    count = count + 1
    return count


def next_count(current):
    return current + 1


for attempt in (lambda: total_bug([2, 4, 6]), count_bug):
    try:
        attempt()
    except (TypeError, UnboundLocalError) as error:
        print("BUG  ", type(error).__name__, "-", error)
count = next_count(count)
print("FIXED total:", sum([2, 4, 6]), " count:", count)

# %% [markdown]
# **What to notice.** In `total_bug` the local name `sum` is an integer when the last line tries to call it. In `count_bug` the assignment makes `count` local, so the read on the right side finds no value. The repairs: do not reuse a built-in's name; pass the value in and return the new one. (`lambda: ...` builds a small unnamed function so that the failing call can be made inside the `try`.)

# %% [markdown]
# ## Step 7: passing an object does not copy it
#
# The cell passes your list to a function that mutates and to one that rebinds, and tests identity inside each.
#
# **Say it aloud:** "the parameter values is a second name for the caller's list".
#
# **Predict first:** what does `data` hold after each call? Which function returns the caller's own list?

# %%
def append_marker(values):
    values.append(9)
    return values


def replace_local(values):
    values = [100]
    return values


data = [1, 2]   # <- edit me: any list
returned = append_marker(data)
print("after append_marker:", data, " returned is data:", returned is data)
returned = replace_local(data)
print("after replace_local:", data, " returned is data:", returned is data)
show(f034._pass_object)

# %% [markdown]
# **What to notice.** The append reached your list; the rebinding did not. The picture, drawn for the lesson's list `[1, 2]`, shows why: one object with two names in the first panel, a new object for the local name in the second.

# %% [markdown]
# ## Step 8: an array changed in place by a function
#
# The cell gives your array to a function that centres it in place and to one that builds a new array.
#
# **Say it aloud:** `x -= x.mean()` is "x minus-equals x dot mean": subtract in place, in the caller's array.
#
# **Predict first:** after `center_in_place(data)`, do the caller's numbers still add to their original total?

# %%
def center_in_place(x):
    x -= x.mean()
    return x


def center(x):
    return x - x.mean()


numbers = [1.0, 2.0, 6.0]   # <- edit me: any list of floats
data = np.array(numbers)
result = center_in_place(data)
print("BUG   data:", data, " same object:", result is data)
data = np.array(numbers)
result = center(data)
print("FIXED data:", data, " result:", result, " shares memory:", np.shares_memory(result, data))

# %% [markdown]
# **What to notice.** The in-place version overwrote the caller's data and returned the same array. The second version left the data alone and returned a new array that shares no memory with it.

# %% [markdown]
# ## Step 9: a default is built once
#
# The cell collects your values, one call each, through a list default and through a `None` default, and shows the stored default after each call.
#
# **Say it aloud:** "items defaults to one particular list, built when the def statement ran".
#
# **Predict first:** for three values, what does the third call of `collect_shared` return? And of `collect_fresh`?

# %%
def collect_shared(value, items=[]):
    items.append(value)
    return items


def collect_fresh(value, items=None):
    if items is None:
        items = []
    items.append(value)
    return items


to_collect = [1, 2, 3]   # <- edit me
for value in to_collect:
    print("shared:", collect_shared(value), " stored default:", collect_shared.__defaults__)
for value in to_collect:
    print("fresh: ", collect_fresh(value), " stored default:", collect_fresh.__defaults__)
show(f034._default_shared)

# %% [markdown]
# **What to notice.** The shared version's results grow, and the function's own stored default grows with them. The `None` version returns a one-item list each time, and its stored default stays `(None,)`. The comma marks a one-item tuple; parentheses alone would only group the value. The picture shows the lesson's two calls. Rerunning this whole cell starts from an empty list again, because the cell also reruns the `def` statement, and that builds a new default.

# %% [markdown]
# ## Step 10: the batch-count contract
#
# The cell defines the lesson's `batch_count`, compares it with a search from the definition for your batch size, tries inputs outside the contract, and draws the plot for your batch size.
#
# **Say it aloud:** "open bracket records plus batch size minus one close bracket, floor-divided by batch size".
#
# **Predict first:** for your batch size, at which record counts does the dot sit exactly on the dashed line?

# %%
def batch_count(records, batch_size=4):
    """Return required batches for a nonnegative integer record count."""
    if type(records) is not int or records < 0:
        raise ValueError("records must be a nonnegative integer")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    return (records + batch_size - 1) // batch_size


def batch_count_by_search(records, batch_size):
    b = 0
    while b * batch_size < records:
        b = b + 1
    return b


batch_size = 4     # <- edit me: a positive integer
max_records = 13   # <- edit me: the largest record count to plot
print("counts:", [batch_count(records, batch_size) for records in range(max_records + 1)])
print("agrees with the search:",
      all(batch_count(records, batch_size) == batch_count_by_search(records, batch_size) for records in range(500)))
for arguments in [(7, 0), (-5, 4), ("8", 4), (True, 3)]:   # <- edit me: add an input of your own
    try:
        print(arguments, "->", batch_count(*arguments))
    except ValueError as error:
        print(arguments, "->", type(error).__name__, "-", error)
show(f034._batch_count, batch_size=batch_size, max_records=max_records)

# %% [markdown]
# **What to notice.** The counts rise by one each time a new batch is started. The formula agrees with the search for every record count from 0 to 499. Each input outside the contract is refused with the function's own message. In the plot, the dots touch the dashed line at the multiples of your batch size.

# %% [markdown]
# ## Step 11: a pair returned, annotations, and NaN
#
# The cell returns two results as one tuple, shows that an annotation is not enforced, and shows NaN passing a range check.
#
# **Say it aloud:** `total, count = sum_and_count(values)` is "total comma count is assigned sum_and_count of values": unpack the returned pair.
#
# **Predict first:** what is `nan < 0`? What does `square(3)` return when `x` is annotated as `float`?

# %%
def sum_and_count(values):
    total = 0
    count = 0
    for value in values:
        total = total + value
        count = count + 1
    return total, count


def square(x: float) -> float:
    return x * x


values = [2, 4, 6]   # <- edit me: a nonempty list of numbers
total, count = sum_and_count(values)
print("pair:", sum_and_count(values), " mean:", total / count)
print("square(3):", square(3), type(square(3)).__name__, " annotations:", sorted(square.__annotations__))
nan = float("nan")
print("nan < 0:", nan < 0, " nan >= 0:", nan >= 0, " nan != nan:", nan != nan, " isfinite(nan):", math.isfinite(nan))

# %% [markdown]
# **What to notice.** One tuple comes back and is unpacked into two names. `square(3)` returns the integer 9 although both annotations say `float`: nothing checked. NaN is neither below zero nor at or above zero, while `nan != nan` is true. `math.isfinite` rejects both NaN and infinities.

# %% [markdown]
# ## Try it 1
#
# The answer cells use `assert` to check their results. With assertions enabled, a false condition raises `AssertionError`; running Python with `-O` or `-OO` omits those checks. Required input validation uses explicit `if` and `raise`, as in `batch_count`.
#
# Write `f` returning `3x - 2`. Call it with 4. Then call `f(f(2))` and trace the two calls on paper before running.

# %%
def f(x):
    return 3 * x - 2


print(f(4), f(f(2)))
assert f(4) == 10 and f(f(2)) == 10

# %% [markdown]
# **Worked answer.** `f(4)`: frame `x` → 4, `3 * 4 - 2 = 10`. For `f(f(2))` the inner call runs first, because arguments are evaluated before the call: frame `x` → 2, `3 * 2 - 2 = 4`. Then the outer call gets a new frame, `x` → 4, and returns 10. Two calls, two frames, never both at once: the inner call has returned before the outer one starts.

# %% [markdown]
# ## Try it 2
#
# Predict the three printed lines, then run. Explain the last one.
#
# `level = 1`; `def raise_level(level): level = level + 1; return level`; print `raise_level(level)`, then `level`, then `raise_level(raise_level(level))`.

# %%
level = 1


def raise_level(level):
    level = level + 1
    return level


print(raise_level(level))
print(level)
print(raise_level(raise_level(level)))
assert level == 1

# %% [markdown]
# **Worked answer.** `2`, `1`, `3`. The parameter `level` is a local name; rebinding it leaves the global `level` at 1. The last line calls the function twice: the inner call returns 2, and that 2 is the argument of the outer call, which returns 3. The global is still 1. To update it through this function's returned result, the caller assigns: `level = raise_level(level)`.

# %% [markdown]
# ## Try it 3
#
# `def add_score(score, history=[])` appends and returns `history`. Show the bug with two calls, then repair it so that a caller's own list, when supplied, is left unchanged.

# %%
def add_score_bug(score, history=[]):
    history.append(score)
    return history


first = add_score_bug(0.5)
second = add_score_bug(0.7)
print("BUG  ", first, second, first is second)


def add_score(score, history=None):
    history = [] if history is None else list(history)
    history.append(score)
    return history


first = add_score(0.5)
second = add_score(0.7)
mine = [0.1]
third = add_score(0.9, mine)
print("FIXED", first, second, first is second, " mine:", mine, " third:", third)
assert first == [0.5] and second == [0.7] and mine == [0.1] and third == [0.1, 0.9]

# %% [markdown]
# **Worked answer.** The default list is built once, when the `def` runs, so both calls append to it and both results are that one list. With `None` as the default, each call that omits `history` builds a new list. `list(history)` copies a supplied list, so the caller's `mine` is unchanged. The copy is shallow, which is enough here because the items are numbers.

# %% [markdown]
# ## Try it 4
#
# Write `mean_of(values)` with the contract: a nonempty built-in list of finite built-in int or float values (bool not allowed) within float range, with a finite computed float total; returns their approximate float mean; raises `ValueError` otherwise. Test it with one good input and the ten bad ones below.
#
# In the answer, `abs(value)` is the absolute value: the distance from zero. For example, `abs(-7)` and `abs(7)` both give 7. Comparing it with `sys.float_info.max` checks the magnitude for either sign before conversion to float.

# %%
def mean_of(values):
    """Return a float mean for a nonempty built-in list of finite int/float
    items within float range (not bool), with a finite float total.
    Raise ValueError for inputs outside this contract; leave values unchanged.
    """
    if type(values) is not list:
        raise ValueError("values must be a list")
    if len(values) == 0:
        raise ValueError("values must be nonempty")
    for position, value in enumerate(values):
        if type(value) is not int and type(value) is not float:
            raise ValueError(f"item {position} is not an int or float")
        if type(value) is int and abs(value) > sys.float_info.max:
            raise ValueError(f"item {position} is outside float range")
        if not math.isfinite(value):
            raise ValueError(f"item {position} is not finite")
    total = sum([float(value) for value in values])
    if not math.isfinite(total):
        raise ValueError("the float total must be finite")
    return total / len(values)


print(mean_of([2, 4, 6]))
rejected = 0
for label, bad in (
    ('[]', []),
    ('[1, "2"]', [1, "2"]),
    ('[1.0, nan]', [1.0, float("nan")]),
    ('[True, 2]', [True, 2]),
    ('42', 42),
    ('(2, 4)', (2, 4)),
    ('{2: 4}', {2: 4}),
    ('[10**309]', [10**309]),
    ('[1e308, 1e308]', [1e308, 1e308]),
    ('[10**308, 10**308]', [10**308, 10**308]),
):
    try:
        mean_of(bad)
    except ValueError as error:
        rejected = rejected + 1
        print("rejected", label, "-", error)
assert mean_of([2, 4, 6]) == 4.0 and rejected == 10

# %% [markdown]
# **Worked answer.** The checks go in the order: container type, nonempty, item type, float range, finiteness, then float total. `sys.float_info.max` is the largest positive finite float. The integer bound prevents conversion overflow in `math.isfinite`. The list comprehension converts validated items to floats before summing; a finite total is required even when all inputs are integers. `[True, 2]` is rejected because the exact test `type(value) is not int` is true for a `bool`. Each message names the position of the bad item.

# %% [markdown]
# ## Try it 5
#
# `def clip_bug(x, low, high)` uses `x[x < low] = low` and `x[x > high] = high` and returns `x`. Show that it changes the caller's array, and repair it with a function that returns a new array.

# %%
def clip_bug(x, low, high):
    x[x < low] = low
    x[x > high] = high
    return x


def clip(x, low, high):
    x = x.copy()
    x[x < low] = low
    x[x > high] = high
    return x


raw = np.array([-2.0, 0.5, 3.0])
out = clip_bug(raw, 0.0, 1.0)
print("BUG   raw:", raw, " out is raw:", out is raw)
raw = np.array([-2.0, 0.5, 3.0])
out = clip(raw, 0.0, 1.0)
print("FIXED raw:", raw, " out:", out, " shares memory:", np.shares_memory(out, raw))
assert raw.tolist() == [-2.0, 0.5, 3.0] and out.tolist() == [0.0, 0.5, 1.0]

# %% [markdown]
# **Worked answer.** `x[x < low] = low` is an indexed assignment: it writes into the array that `x` refers to, which is the caller's array. (`x < low` builds an array of True and False, and indexing with it selects the positions that are True.) The repair's first line, `x = x.copy()`, rebinds the local name to a new array that owns its numbers; the two writes then act on the copy.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/04_python/034_functions_scope_and_contracts.md) and work its "More practice, fully worked" section on paper.
