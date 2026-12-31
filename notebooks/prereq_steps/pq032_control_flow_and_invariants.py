# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Prereq 032 workbench: control flow and invariants
#
# Companion to [lesson 032](../../prereq/lessons/04_python/032_control_flow_and_invariants.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper (for a loop, write the trace table and the invariant), then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the score sent through the branch chain, the items of a loop, the arguments of a range, the n of a sum, the total and batch size of the batch loop, the items of a search, and a whole small program whose execution path is recorded and plotted.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. The lesson's figures are drawn by `code/prereq_steps/figures/f032.py`; the cell loads that file by its path so the notebook draws the same pictures from your values. The script also contains `trace_lines`, which runs a small program and records which line executed at each step.
#
# **Say it aloud:** "import math" binds the name `math` to the standard module of that name.
#
# **Predict first:** the lesson shows six figures, and two of them are drawn by the same function. How many drawing functions will the cell list?

# %%
import importlib.util
import math
import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f032.py"
spec = importlib.util.spec_from_file_location("f032", script)
f032 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f032)

TMP = Path(tempfile.mkdtemp(prefix="pq032_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


drawing = [name.strip("_") for name in dir(f032) if name.startswith("_") and not name.startswith("__")
           and name not in ("_blank", "_box", "_arrow", "_diamond")]
print(sorted(drawing))

# %% [markdown]
# **What to notice.** Five drawing functions: `execution_path` draws both path plots of the lesson, each from a different program. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: one chain, one block
#
# The cell sends one score through the lesson's `if` / `elif` / `else` chain and draws the route.
#
# **Say it aloud:** "if score is less than zero or score is greater than one: invalid; el-if score is at least zero point eight: high; else: ordinary."
#
# **Predict first:** which block runs for your score, and which tests are never evaluated?

# %%
score = 0.75  # <- edit me: try -0.1, 0, 0.8, 1, 1.2
if score < 0 or score > 1:
    label = "invalid"
elif score >= 0.8:
    label = "high"
else:
    label = "ordinary"
print(score, "->", label)
show(f032._branch_flow, score=score)

# %% [markdown]
# **What to notice.** Exactly one block ran. In the picture the thick arrows are the route for your score. With `0.75` both tests are false and the `else` block runs. With `1.2` the first test is true and the second test is never evaluated.

# %% [markdown]
# ## Step 2: every boundary value, with a loop
#
# The cell runs the same chain for a tuple of scores. `float("nan")` is the special float "not a number".
#
# **Say it aloud:** "for score in the tuple: classify it, then print."
#
# **Predict first:** the label of each boundary value 0, 0.8 and 1, and of NaN.

# %%
scores = (-0.1, 0, 0.75, 0.8, 1, 1.2, float("nan"))  # <- edit me
for score in scores:
    if score < 0 or score > 1:
        label = "invalid"
    elif score >= 0.8:
        label = "high"
    else:
        label = "ordinary"
    print(score, "->", label)
show(f032._branch_regions)

# %% [markdown]
# **What to notice.** 0 is ordinary, 0.8 and 1 are high, and the values outside the interval are invalid. NaN is labelled ordinary: all three ordering comparisons here are false, so it falls through to `else`. Equality with a number is also false, but `!=` is true even for NaN compared with itself. A chain that must refuse NaN needs `math.isnan(score)` as its first test.

# %% [markdown]
# ## Step 3: a `for` loop, traced by the machine
#
# The cell runs the accumulation loop with a print at the top of each pass.
#
# **Say it aloud:** "for value in the items: total gets total plus value; count gets count plus one."
#
# **Predict first:** write the trace table (value, total, count after each pass) for your items. How many times is the `for` line visited?

# %%
items = (2, 5, 3)  # <- edit me: try () for the empty case
total = 0
count = 0
for value in items:
    total = total + value
    count = count + 1
    print("pass", count, ": value", value, "-> total", total)
print("after the loop: total", total, "count", count)
if count == 0:
    print("no items: the mean is not defined")
else:
    print("mean", total / count)

# %% [markdown]
# **What to notice.** One pass per item, in order. The `for` line is visited once more than the number of passes: the last visit finds no item. With `items = ()` there are zero passes, both accumulators stay 0, and the branch after the loop refuses to divide by zero.

# %% [markdown]
# ## Step 4: what a range supplies
#
# **Say it aloud:** `range(5, 0, -2)` is "from five down toward zero in steps of two, zero not included".
#
# **Predict first:** list the values and count them before you run.

# %%
start, stop, step = 5, 0, -2  # <- edit me (step must not be 0)
values = list(range(start, stop, step))
print(values, "->", len(values), "values")
print(list(range(3)), list(range(2, 2)), list(range(4, -1, -2)))

# %% [markdown]
# **What to notice.** `[5, 3, 1]`: the stop is never included. `range(3)` is `[0, 1, 2]`, `range(2, 2)` is empty, and `range(4, -1, -2)` is `[4, 2, 0]`.

# %% [markdown]
# ## Step 5: the execution path of a program you type
#
# The cell records which line runs at each step and plots line number against step. The program is given as text between triple quotation marks, which let a string run over several lines.
#
# **Say it aloud:** "down the block, back up to the header, down again."
#
# **Predict first:** write the list of line numbers in the order they execute. How many steps will there be?

# %%
source = """total = 0
count = 0
for value in (2, 5, 3):
    total = total + value
    count = count + 1
    print(count, total)
print(total / count)"""  # <- edit me: change the items, or type another small program
executed, printed = f032.trace_lines(source)
print("lines in the order they ran:", executed)
print("number of steps:", len(executed))
print("what the program printed:")
print(printed)
show(f032._execution_path, source=source, title="Execution path of your program")

# %% [markdown]
# **What to notice.** For the lesson's loop the path is 1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 3, 4, 5, 6, 3, 7: sixteen steps for seven lines. Each red dashed segment is one return to the header. Add an item to the tuple and the path gains four steps.

# %% [markdown]
# ## Step 6: an invariant, written as `assert` lines
#
# The loop adds 1, 2, ..., n. The invariant: at the bottom of pass k, `total == k * (k + 1) // 2`.
#
# **Say it aloud:** "check it at the start; keep it through one pass; use it at the end."
#
# **Predict first:** the total at the bottom of each pass for your n. What does the loop do when n is 0?

# %%
n = 4  # <- edit me: try 0, 1, 10
total = 0
assert total == 0 * (0 + 1) // 2, "start"
for k in range(1, n + 1):
    total += k
    assert total == k * (k + 1) // 2, "kept at the bottom of pass k"
    print(k, total, k * (k + 1) // 2)
assert total == n * (n + 1) // 2, "end"
print("final total", total)
show(f032._invariant_staircase, n=max(n, 1))

# %% [markdown]
# **What to notice.** The two right-hand columns agree in every row, so no assertion fails. With `n = 0` the loop makes no pass and the start check alone gives the answer 0. Move the `assert` inside the loop above `total += k` and run again: it fails in the first pass, because the sentence belongs to the bottom of the pass.

# %% [markdown]
# ## Step 7: a `while` loop with an invariant and a termination measure
#
# **Say it aloud:** "while remaining is greater than zero: take the min of batch size and remaining; move it from remaining to processed."
#
# **Predict first:** the number of batches and the size of the last one, using `//` and `%`.

# %%
total_records = 23  # <- edit me
batch_size = 4      # <- edit me (a positive whole number; the assert below refuses anything else)
assert type(batch_size) is int and batch_size >= 1, "batch size must be a positive integer"
remaining = total_records
processed = 0
batches = 0
while remaining > 0:
    before = remaining
    take = min(batch_size, remaining)
    processed += take
    remaining -= take
    batches += 1
    assert remaining + processed == total_records and remaining >= 0, "invariant"
    assert remaining < before, "termination measure went down"
    print(batches, take, processed, remaining)
print("batches:", batches, "| by formula:", (total_records + batch_size - 1) // batch_size)
show(f032._while_bars, total=total_records, batch_size=batch_size)

# %% [markdown]
# **What to notice.** Every bar has the same height (the invariant) and the hatched part shrinks to nothing (the termination measure). For 23 and 4: five full batches and one of 3. Set `batch_size = 0` and the first `assert` stops the cell before the loop can hang.

# %% [markdown]
# ## Step 8: `break`, `continue`, and the path they make
#
# **Say it aloud:** "continue: back to the header. break: out of the loop."
#
# **Predict first:** which item is found, and which items are never visited?

# %%
search = """found = None
for value in (-3, -2, 5, 8, 10):
    if value < 0:
        continue
    if value % 2 == 0:
        found = value
        break
print(found)
print(found is not None)"""  # <- edit me: try the items (5, 0, 2), (10, 8) and (-3, 5, 7)
executed, printed = f032.trace_lines(search)
print("lines in the order they ran:", executed)
print(printed)
show(f032._execution_path, source=search, title="Execution path of the search")

# %% [markdown]
# **What to notice.** The path visits the `continue` line twice and jumps back up from it each time; after the `break` line it never returns to the header, so 10 is never fetched. With `(5, 0, 2)` the result is `0` and `found is not None` is `True`: zero is a real result. With `(-3, 5, 7)` the result is `None`.

# %% [markdown]
# ## Step 9: a float as a termination test
#
# The cell adds a step to a total until it "equals" 1.0, with a safety limit.
#
# **Say it aloud:** "while total is not equal to one and passes is below the limit."
#
# **Predict first:** does the loop stop by reaching 1.0 when the step is 0.1? When it is 0.25?

# %%
step = 0.1  # <- edit me: try 0.25
total = 0.0
passes = 0
while total != 1.0 and passes < 20:
    total += step
    passes += 1
print("passes:", passes, "| total:", total, "| reached 1.0:", total == 1.0)

# %% [markdown]
# **What to notice.** With 0.1 the total passes from 0.9999999999999999 to 1.0999999999999999 without ever being 1.0, and only the limit stops the loop. With 0.25 every partial sum is exact and the loop stops after 4 passes. A termination test must not depend on a float landing exactly on a target: count with integers.

# %% [markdown]
# ## Try it 1
#
# Trace by hand, then run: `total = 0`; for `k` in `range(10, 0, -3)`: if `k` is even add `k` to `total`, otherwise subtract 1. What is printed?

# %%
total = 0
for k in range(10, 0, -3):
    if k % 2 == 0:
        total += k
    else:
        total -= 1
print(total)
assert total == 12

# %% [markdown]
# **Worked answer.** The range supplies 10, 7, 4, 1. The totals are 10, 9, 13, 12. Output `12`.

# %% [markdown]
# ## Try it 2
#
# The loop below should find the largest item. Repair it so that it is correct for `(-5, -2, -9)` and says something truthful for an empty tuple.

# %%
items = (-5, -2, -9)
largest = None
for value in items:
    if largest is None or value > largest:
        largest = value
print(largest)
assert largest == -2

# %% [markdown]
# **Worked answer.** Starting with `largest = 0` claims that 0 is the largest of no items, which breaks the invariant before the loop starts; for all-negative input the answer would be 0. Starting with `None` and testing `largest is None` first makes the first item always replace it. For an empty tuple the result is `None`.

# %% [markdown]
# ## Try it 3
#
# Count how many times 23 can be halved with `//` before it reaches 1. Write the invariant `n * 2**steps <= original < (n + 1) * 2**steps` as an `assert`.

# %%
original = 23
n = original
steps = 0
while n > 1:
    n = n // 2
    steps += 1
    assert n * 2**steps <= original < (n + 1) * 2**steps
print(steps)
assert steps == 4 and 2**steps <= original < 2**(steps + 1)

# %% [markdown]
# **Worked answer.** 23, 11, 5, 2, 1: four halvings. At the end `n` is 1, so the invariant reads `2**4 <= 23 < 2**5`. The termination measure is `n`, a positive integer that every pass makes smaller.

# %% [markdown]
# ## Try it 4
#
# Model greedy decoding with `max_len = 8` and end token 2: start with length 1; for each token of `(7, 3, 9, 2, 5, 5, 5)` add one call and one to the length, and stop at the end token. How many calls, and what length?

# %%
eos = 2
length = 1
calls = 0
for token in (7, 3, 9, 2, 5, 5, 5):
    calls += 1
    length += 1
    assert length == calls + 1
    if token == eos:
        break
print(calls, length)
assert (calls, length) == (4, 5)

# %% [markdown]
# **Worked answer.** Four calls and length 5: the start token, 7, 3, 9 and the end token. The invariant `length == calls + 1` holds on every pass, and since there are at most 7 items the length can never exceed 8.

# %% [markdown]
# ## Try it 5
#
# How many times does the inner line run for n = 4 in `for i in range(1, n + 1): for j in range(i): count += 1`? Give the formula and check it.

# %%
n = 4
count = 0
for i in range(1, n + 1):
    for j in range(i):
        count += 1
    assert count == i * (i + 1) // 2
print(count)
assert count == n * (n + 1) // 2 == 10

# %% [markdown]
# **Worked answer.** The inner loop adds `i` on outer pass `i`, so the outer loop adds 1 + 2 + ... + n, which is `n(n + 1)/2`: 10 for n = 4.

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
print("temporary folder removed:", not TMP.exists(), "| math.isnan(float('nan')):", math.isnan(float("nan")))

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/04_python/032_control_flow_and_invariants.md) and work its "More practice, fully worked" section on paper.
