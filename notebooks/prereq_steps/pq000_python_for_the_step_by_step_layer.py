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
# # Prereq 000 workbench: Python for the step-by-step layer
#
# Companion to [page 000](../../prereq/references/000_python_for_the_step_by_step_layer.md), which teaches the Python that the snippets of lessons 001 to 030 use. The notebook follows the page's order. Read the page's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell (`Shift+Enter`). After the cell, **What to notice** says what the output means.
#
# **What you can change.** Values marked `# <- edit me`, within the practice ranges stated beside them. These small ranges keep the examples readable; they are not general limits of Python. Change one value, predict the new output, run the cell again.
#
# **One difference from a file.** In a notebook, the value of the last line of a cell is shown even without `print`. The cells below use `print` everywhere, so they behave exactly like the page's snippets.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the page's figure script
#
# This cell loads the tools used below. The page's figures are drawn by `code/prereq_steps/figures/f000.py`; the cell loads that file by its path and draws all eight pictures into a temporary folder.
#
# `from fractions import Fraction` loads Python's exact fraction type: `Fraction(a, b)` represents `a/b` for integers `a` and nonzero `b`. `from pathlib import Path` loads its file-path type. `Path("..")` represents the parent folder; `/` joins path components here. `Path(...)` describes a location without creating a file, and `.exists()` checks whether a file or directory exists there.
#
# **Reference pictures.** Step 0 draws the page's fixed examples. Every later `show(...)` displays one of those saved pictures; changing a cell's inputs changes its printed values, not the reference picture. Step 14 also draws a new plot from your inputs.
#
# The helper below uses `def show(name):` to define a function. Its body runs only when `show(...)` is called later. The parameter `name` then refers to the filename supplied in that call. Step 9 explains functions in full.
#
# **Say it aloud:** "from fractions import Fraction" makes the name `Fraction` available; "import numpy as n p" makes NumPy available under the short name `np`.
#
# **Predict first:** the cell prints the file names of the figures. The page shows eight pictures. Which topics do they cover?

# %%
import importlib.util
import linecache
import math
import random
import shutil
import tempfile
import traceback
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f000.py"
spec = importlib.util.spec_from_file_location("f000", script)
f000 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f000)

TMP = Path(tempfile.mkdtemp(prefix="pq000_"))
FIGURES = {name: draw(plt, TMP / name) for name, draw in f000.DRAWERS.items()}


def show(name):
    """Display one of the page's figures, drawn a moment ago by the figure script."""
    display(Image(filename=str(FIGURES[name])))


for name in FIGURES:
    print(name)

# %% [markdown]
# **What to notice.** Eight names, one per picture: names and objects, the parts of a format spec, list positions, a loop traced as a table, a function call as a box, classes and parent links, the axes of an array, and the smallest plot. Each appears below at the step it belongs to.

# %% [markdown]
# ## Step 1: `print`, several values, comments
#
# The cell prints a string, a computed value, a label with a value, and an empty line.
#
# **Say it aloud:** "print the string hello"; "print two plus three"; "print the string 'the sum is', then the value of a plus b".
#
# **Predict first:** how many lines of output are there, and which one is empty? What does the line with quotation marks around `a + b` print?

# %%
a = 2  # <- edit me
b = 3  # <- edit me

# A comment: Python skips this line.
print("hello")
print(a + b)
print("the sum is", a + b)
print()
print("a + b")          # text in quotation marks is printed as it is
print(a, b, "text", True)

# %% [markdown]
# **What to notice.** Six `print` statements, six output lines, the fourth one empty. `print("a + b")` shows the characters `a + b`; no addition happens inside quotation marks. Values separated by commas are shown with one space between them.

# %% [markdown]
# ## Step 2: names refer to objects
#
# The cell rebinds a name and then gives one list two names. Read `type(x).__name__` as "type of x, dot, dunder name"; dunder means two underscores on each side.
#
# **Say it aloud:** "x gets five; y gets x; x gets x plus one". Say "gets", not "equals".
#
# **Predict first:** after the three lines, what are `x` and `y`? After `second.append(4)`, what is `first`?

# %%
x = 5          # <- edit me
y = x
x = x + 1
print("x:", x, " y:", y)

first = [1, 2, 3]
second = first              # no copy: one list, two names
second.append(4)            # <- edit me (append another value)
print("first:", first, " second:", second, " same object:", first is second)

copy = list(first)          # a real copy
copy.append(99)
print("first:", first, " copy:", copy, " same object:", first is copy)

print(x == 6, type(x).__name__, type(0.5).__name__, type("a").__name__, type(None).__name__)
show("000_names_and_objects.png")

# %% [markdown]
# **What to notice.** `y` keeps the old value: `y = x` pointed `y` at the original object (`5` with the default input), and `x = x + 1` moved only the arrow of `x`. The list is different: `second = first` gave one list a second name, so the append shows through both. `list(first)` made a separate list. The picture shows both cases as names (left) and objects (right) joined by arrows. It uses the fixed inputs from Step 0; your edits change the printed values, not that reference diagram.

# %% [markdown]
# ## Step 3: arithmetic, comparison, and the float trap
#
# The cell applies every arithmetic operator to two numbers, then compares floats three ways.
#
# **Say it aloud:** "p floor-divided by q"; "p mod q"; "p to the power q"; "zero point one plus zero point two is equal to zero point three?"
#
# **Predict first:** for `p = 17`, `q = 5`: the seven results in order. Then: is `0.1 + 0.2 == 0.3` true?

# %%
p = 17  # <- edit me (integer from -100 to 100; try -17)
q = 5   # <- edit me (integer from 1 to 10; never zero)

print("p + q :", p + q)
print("p - q :", p - q)
print("p * q :", p * q)
print("p / q :", p / q)
print("p // q:", p // q)
print("p % q :", p % q)
print("p ** q:", p ** q)
print("check : q * (p // q) + p % q =", q * (p // q) + p % q)
print(2 + 3 * 4, (2 + 3) * 4, -3 ** 2, (-3) ** 2, 2 ^ 3)
print("negative exponent:", 2 ** -2)

print(0.1 + 0.2, 0.1 + 0.2 == 0.3)
print(math.isclose(0.1 + 0.2, 0.3), abs((0.1 + 0.2) - 0.3) < 1e-9)
print(Fraction(1, 10) + Fraction(2, 10), Fraction(1, 10) + Fraction(2, 10) == Fraction(3, 10))

# %% [markdown]
# **What to notice.** For these built-in integers, `/` gives a float (`3.4`); `//` rounds down (`3`); `%` is the remainder (`2`); the check line rebuilds integer `p` exactly when integer `q` is nonzero. With floats, rounding can break that identity; division of `Fraction` values stays exact. With `p = -17` the floor quotient is `-4` and the remainder is `3`. `-3 ** 2` is `-9` because the power binds more tightly than the minus on its left. On its right, `2 ** -2` means `2 ** (-2)`, which is the reciprocal `1 / 4` or `0.25`, and `2 ^ 3` is `1`: `^` is not the power operator. The float sum prints `0.30000000000000004`, so `==` says `False`; `math.isclose`, a tolerance, or exact `Fraction` arithmetic answer the respective closeness or exact-arithmetic question. These comparisons of built-in numbers give a single Boolean. The array comparison in Step 12 will give an array of them.

# %% [markdown]
# ## Step 4: f-strings and format specs
#
# The cell formats one value with a list of format specs, and shows each result between square brackets so the padding is visible. The field shape is `{expression!conversion:format_spec}`, with conversion and spec optional. Spaces after the colon are part of the spec: ` .3f` requests a space sign for a non-negative value, whereas `.3f ` has an invalid trailing space.
#
# **Say it aloud:** "value, right-aligned in eight characters, with three digits after the point, fixed-point" for `{value:>8.3f}`.
#
# **Predict first:** for `value = 3.14159265`, write the result of each spec, counting characters. Which specs give exactly eight characters?

# %%
value = 3.14159265                                          # <- edit me (try 1234567.891 or 0.000123)
specs = [" .3f", ".3f", ">8.3f", "<8.3f", "+.2f", ".2e", ",.1f", "10.4f", "g", ".1%"]  # <- edit me

for spec_text in specs:
    result = f"{value:{spec_text}}"
    label = f"{{value:{spec_text}}}"
    print(f"{label:<18}", f"[{result}]", f"{len(result)} characters")

name = "loss"
steps = 1234567
print(f"{name!r} {name} [{name:>8}] [{name:<8}] [{steps:,}] [{42:6d}]")
print("no f in front: {value:.3f}")
print(f"{3 != 4}")
print(f"{'a:b!'}")
show("000_format_spec_anatomy.png")

# %% [markdown]
# **What to notice.** `label` holds the field spelling as text; `{label:<18}` pads it on the right to at least 18 characters, using the same alignment rule as the values. The picture uses the page's fixed examples; editing `value` or `specs` changes the printed table, not that picture. The spec is read in a fixed order: alignment, sign, width, comma, precision, type. The width is a minimum: `10.4f` pads to ten characters, and a value that needs more characters is never cut. `!r` requests a representation for inspection; for a string it keeps the quotation marks, but other representations need not be runnable code. The line without an `f` before its quotation mark prints the braces as they are. Read the complete expression before looking for formatting: the `!` in `3 != 4` belongs to the comparison, and the punctuation inside `'a:b!'` belongs to the string. Formatting makes text for the eye; `value` itself is unchanged.

# %% [markdown]
# ## Step 5: lists, indices and slices
#
# The cell indexes and slices a list, then changes it.
#
# **Say it aloud:** "values at zero"; "values at minus one"; "values from start up to but not including stop".
#
# **Predict first:** for the list below with `start = 1`, `stop = 4`: the slice and its length. What is the last valid index?

# %%
values = [10, 20, 30, 40, 50]  # <- edit me (1 to 20 ordinary int/float items, each from -100 to 100)
start = 1                      # <- edit me (integer from -20 to 20)
stop = 4                       # <- edit me (integer from -20 to 20)

print("length:", len(values), " last valid index:", len(values) - 1)
print("first:", values[0], " last:", values[-1])
print(f"values[{start}:{stop}] =", values[start:stop], " length:", len(values[start:stop]))
print("values[:2] =", values[:2], " values[2:] =", values[2:], " reversed:", values[::-1])
print("sum, min, max:", sum(values), min(values), max(values), " sorted descending:", sorted(values, reverse=True))
print("30 in values:", 30 in values)

try:
    print(values[len(values)])
except IndexError as e:
    print(type(e).__name__ + ":", e)

values.append(60)
values[0] = 11
print("after append and item assignment:", values)
show("000_list_index_positions.png")

# %% [markdown]
# **What to notice.** With `0 <= start <= stop <= len(values)`, a slice has `stop - start` items. A reversed pair such as `4:1` is empty; negative bounds must first be translated from the end; the stop position is excluded. `values[len(values)]` is one past the end and raises `IndexError`: the last index is the length minus one. `append` and item assignment changed the list in place. The reference picture keeps the five-item list from Step 0; edits change the printed list, not that diagram.

# %% [markdown]
# ## Step 6: a loop traced one pass at a time
#
# The cell adds the items of a list into a running total and prints one row per pass: the table you would draw by hand. Then it shows `range`, `enumerate` and `zip`.
#
# **Say it aloud:** "for x in items: total gets total plus x".
#
# **Predict first:** fill in the table for `items = [3, 1, 4]` on paper: `x`, total before, total after, for each pass.

# %%
items = [3, 1, 4]  # <- edit me

total = 0
print(f"{'pass':>4} {'x':>4} {'before':>7} {'after':>6}")
for number, x in enumerate(items, start=1):
    before = total
    total = total + x
    print(f"{number:>4} {x:>4} {before:>7} {total:>6}")
print("final total:", total, " check with sum:", sum(items))

print(list(range(5)), list(range(1, 6)), list(range(0, 10, 2)))
names = ["a", "b", "c"]
scores = [0.5, 0.25, 0.125]
for name, score in zip(names, scores):
    print(name, score)

limit = 1000  # <- edit me (ordinary int/float from 0 to 10000; try 0.5)
n = 0
while 2 ** n < limit:
    n += 1
print(f"smallest nonnegative integer n with 2 ** n >= {limit}:", n, " and 2 ** n =", 2 ** n)
show("000_loop_passes.png")

# %% [markdown]
# **What to notice.** Each row's "after" is the next row's "before". The number of passes is the number of items. For these integer inputs, `sum(items)` agrees exactly with the loop. If you change them to floats, the two accumulation methods can differ; page 000, practice problem 5, checks `[1e16, 1.0, -1e16]`. `range(5)` stops before 5; `range(1, 6)` runs 1 to 5. `zip` supplies matching items as pairs. The `while` loop tests its condition before every pass and ends the first time it is false. It searches only the nonnegative integers, starting at zero; a limit at or below one needs no passes. The reference picture traces the fixed list `[3, 1, 4]` from Step 0, not a newly edited list or this power search.

# %% [markdown]
# ## Step 7: decisions and comprehensions
#
# The cell classifies numbers with `if`/`elif`/`else`, then builds the same list twice: with a loop and with a comprehension.
#
# **Say it aloud:** "the list of v times v, for v in data, if v is greater than zero".
#
# **Predict first:** for `data = [-2, 0, 3, 5]`: the label of each number, and the list of squares of the positive ones. In the final checks, predict the outer `v` after a comprehension and after a loop, the effect of calling `append` inside a comprehension, and the results of `all([])` and `any([])`.

# %%
data = [-2, 0, 3, 5]  # <- edit me

for v in data:
    if v < 0:
        label = "negative"
    elif v == 0:
        label = "zero"
    else:
        label = "positive"
    size = "small" if abs(v) < 3 else "large"
    print(v, label, size)

by_loop = []
for v in data:
    if v > 0:
        by_loop.append(v * v)
by_comprehension = [v * v for v in data if v > 0]
print(by_loop, by_comprehension, by_loop == by_comprehension)
print(sum(v * v for v in data), all(v > -5 for v in data), any(v == 0 for v in data))

print("empty all/any:", all([]), any([]))
v = 99
print("comprehension:", [v * v for v in [1, 2, 3]], "outer v:", v)
squares = []
for v in [1, 2, 3]:
    squares.append(v * v)
print("loop:", squares, "outer v:", v)
values = [1, 2]
result = [values.append(0) for _ in range(2)]
print("result:", result, "changed values:", values)

# %% [markdown]
# **What to notice.** Only the block of the first true condition runs. The loop and comprehension build the same list here: source of items, filter, expression. A generator expression uses round parentheses: `(v * v for v in data)`. They can be omitted when it is the only argument to the call, as in `sum(v * v for v in data)`. With a second argument, keep them: `sum((v * v for v in data), 10)`.
#
# The target binding differs: a comprehension leaves the outer `v` at `99`; the ordinary loop leaves it at `3`. Each comprehension target belongs to a separate scope, the region in which that name refers to its binding. A comprehension can still change shared objects: the two `append` calls return `None` and grow `values` to `[1, 2, 0, 0]`, while the result list is `[None, None]`.
#
# `all([])` is `True` because no item fails; `any([])` is `False` because no item passes. If a requirement also needs data to exist, test nonemptiness separately, for example `len(data) > 0 and all(v > 0 for v in data)`.

# %% [markdown]
# ## Step 8: dictionaries and sets
#
# The cell counts words with a dictionary and removes repeats with a set.
#
# **Say it aloud:** "counts at word gets counts dot get of word, default zero, plus one".
#
# **Predict first:** the dictionary of counts for the words below, and the number of distinct words.

# %%
words = ["the", "cat", "the", "mat", "the"]  # <- edit me

counts = {}
for word in words:
    counts[word] = counts.get(word, 0) + 1
print(counts)
for word, count in counts.items():
    print(f"{word:<5} {count}")
print("distinct words:", sorted(set(words)), len(set(words)))
print("'dog' in counts:", "dog" in counts, " counts.get('dog', 0):", counts.get("dog", 0))

try:
    print(counts["dog"])
except KeyError as e:
    print(type(e).__name__ + ":", e)

# %% [markdown]
# **What to notice.** `counts.get(word, 0)` gives `0` for a word not seen yet, so the first sighting stores `1`. A set keeps each value once. Looking up a missing key with square brackets raises `KeyError`; `in` and `.get` do not.

# %% [markdown]
# ## Step 9: a function call traced
#
# The cell defines `mean` and calls it. The function prints its own local names so you can see inside the box.
#
# **Say it aloud:** "define mean of values and digits, with digits defaulting to two"; "result gets mean of scores".
#
# **Predict first:** for `scores = [2, 3, 5]`: the values of `total`, `count` and the returned value. What does the second call return?

# %%
def mean(values, digits=2):
    """Return the arithmetic mean of values, rounded to digits places."""
    total = sum(values)
    count = len(values)
    print(f"  inside mean: values={values} digits={digits} total={total} count={count}")
    return round(total / count, digits)


scores = [2, 3, 5]             # <- edit me (1 to 20 ordinary int/float items, each from -100 to 100)
result = mean(scores)
print("result:", result)
digits = 4  # <- edit me (integer from 0 to 6)
print(f"with digits={digits}:", mean(scores, digits=digits))

square = lambda v: v * v
print(square(7), sorted([-3, 1, -2], key=abs))
show("000_function_call_box.png")

# %% [markdown]
# **What to notice.** The parameter `values` is bound to the argument; `digits` takes its default unless the call names it. `total` and `count` exist only during the call. The call expression is replaced by the returned value. A `lambda` is a function written as one expression. The reference picture keeps the default scores and digits from Step 0; your edits change the printed call trace, not that diagram.

# %% [markdown]
# ## Step 10: exact fraction sums, float sums, and repeatable random numbers
#
# The cell adds one tenth `n` times with floats and with fractions, then draws random numbers twice from the same seed. In `Fraction(1, 10)`, the **numerator** `1` is the number being divided, and the **denominator** `10` is the nonzero divisor: split one whole into ten equal parts and take one.
#
# **Say it aloud:** "the fraction one over ten"; "random dot seed zero".
#
# **Predict first:** is the float total exactly `n / 10`? What types will the four further arithmetic checks return? Are the two lists of random numbers equal?

# %%
n_terms = 10  # <- edit me (integer from 0 to 1000; try 3 or 100)

float_total = 0.0
exact_total = Fraction(0)
for _ in range(n_terms):
    float_total = float_total + 0.1
    exact_total = exact_total + Fraction(1, 10)
print("float total:", repr(float_total), " exact total:", exact_total)
print("float equals n/10:", float_total == n_terms / 10, " exact equals n/10:", exact_total == Fraction(n_terms, 10))
print("error of the float total:", float(Fraction(float_total) - exact_total))
print("mixed addition:", type(Fraction(1, 3) + 0.5).__name__)
print("floor division:", type(Fraction(1, 2) // Fraction(1, 3)).__name__)
print("fractional power:", type(Fraction(1, 2) ** Fraction(1, 2)).__name__)
print("negative base, float power:", type(Fraction(-1, 2) ** 0.5).__name__)

seed = 0      # <- edit me
random.seed(seed)
first_draw = [random.randint(1, 6) for _ in range(5)]
random.seed(seed)
second_draw = [random.randint(1, 6) for _ in range(5)]
print(first_draw, second_draw, first_draw == second_draw)

# %% [markdown]
# **What to notice.** Ten additions of the float `0.1` give `0.9999999999999999`, not `1.0`. The `Fraction` total is exactly `1`. The error is signed: float total minus exact total; its magnitude is its distance from zero. Try `n_terms = 2` too: equality of two stored floats need not mean equality to the exact fraction `1/5`. This is why the early lessons check hand arithmetic with `Fraction`. Operand types and the operator both matter: successful `+`, `-`, `*`, `/` and `%` on fractions and integers, with at least one fraction, return exact fractions. Fraction floor division returns an integer. Adding a float returns a float; a non-integer power returns a float or a complex number, which can represent square roots of negative numbers. The same seed gives the same "random" numbers, which is what makes a printed output repeatable.

# %% [markdown]
# ## Step 11: reading a traceback, `try`/`except`, `assert`
#
# The cell runs a small program that fails and prints the traceback Python produces. `compile(program, "work/scratch/try.py", "exec")` prepares the text as a sequence of statements; `"work/scratch/try.py"` labels it for error reports without opening that file. Compilation does not run the statements: `exec(...)` does that next. The surrounding lines capture the traceback as normal output. In the lesson's syntax-error example, `e.msg` selects the short message; `e` holds the whole error.
#
# The capture helper follows the lesson's "How the capture lines work" explanation. `program.splitlines(True)` keeps each line ending. The internal `linecache.cache` entry remembers the text length, no file-change time (`None`), the lines and their filename label. `e.__traceback__.tb_next` skips the outer helper's entry; `traceback.format_exception` returns strings with line endings, and `"".join(...)` joins them without extra separators. `end=""` avoids an extra newline. The `{}` passed to `exec` supplies a fresh dictionary of names, so the inner program does not overwrite the notebook's names.
#
# To try the direct file route, save only the nine lines inside the quotes as `work/scratch/try.py` and run `OMP_NUM_THREADS=4 .venv/bin/python work/scratch/try.py` from the repository root. The lesson explains the real file path and standard-error difference.
#
# **Say it aloud:** "zero division error: division by zero, in work slash scratch slash try dot p y, line four, in mean".
#
# **Predict first:** which line of the program fails, and why? Which earlier line is the real cause?

# %%
program = '''def mean(values):
    total = sum(values)
    count = len(values)
    return total / count

scores = []
print("start")
print(mean(scores))
print("end")
'''

linecache.cache["work/scratch/try.py"] = (len(program), None, program.splitlines(True), "work/scratch/try.py")
try:
    exec(compile(program, "work/scratch/try.py", "exec"), {})
except ZeroDivisionError as e:
    print("".join(traceback.format_exception(type(e), e, e.__traceback__.tb_next)), end="")

checked = sum([1, 2, 3])
assert checked == 6, "the sum should be 6"
try:
    assert checked == 7, f"expected 7, got {checked}"
except AssertionError as e:
    print(type(e).__name__ + ":", e)

# %% [markdown]
# **What to notice.** Read from the bottom. Last line: the type and the message. The entry above it: line 4, `return total / count`, with marks under the division. The entry above that: line 8, the call that was in progress. The cause is line 6, the empty list. `end` is never printed. When assertions are enabled, a passing `assert` is silent and a failing one names the claim that turned out false. Python omits asserts with `-O` or `-OO`. Use an explicit `if` and `raise` for a required input check.

# %% [markdown]
# ## Step 11b: a class of your own, as far as the layer uses one
#
# Read the new classes section of page 000 first. These cells follow its order and repeat their definitions so each example can be inspected by itself. We stop at recorded values and parent links.
#
# **Capture tools for the display cell.** A text buffer stores output in memory. `StringIO` creates it. The `with` statement runs setup and exit actions around an indented block; a context manager supplies those actions. Here `redirect_stdout(buffer)` sends output into the buffer and restores ordinary output when the block ends, even after an exception. `getvalue` retrieves the text. The default display has the shape `<__main__.Plain object at 0x...>`; the dots stand for changing address digits. `0x` marks a hexadecimal (base-sixteen) number, using digits `0`–`9` and `a`–`f`. `partition(" at 0x")` splits off that separator and the address. Its middle result is the separator if found, or `""` otherwise; `separator != ""` tests whether it was found.

# %% [markdown]
# ### Construct an object
#
# Trace the class call, its self and data parameters, and the surviving attribute.
#
# **Say it aloud:** “a gets a new Reading initialized with start”.
# Read `__init__` as “dunder init”: dunder means double underscore. An ordinary method named `init` would not receive this automatic call.
#
# **Predict first:** After start is rebound, does a.data change?

# %%
class Reading:
    def __init__(self, data):
        self.data = data

start = 3  # <- edit me
a = Reading(start)
print(type(a).__name__)
print(a.data)
start = 9
print(start, a.data)

# %% [markdown]
# **What to notice.** The class call supplies the instance as self. Rebinding start leaves the stored attribute at its old integer.

# %% [markdown]
# ### Call a method
#
# Compare the instance spelling with the explicit class spelling of one call.
#
# **Say it aloud:** “a dot plus two; Reading dot plus a and two”.
#
# **Predict first:** What are the two returned values, and what stays stored?

# %%
class Reading:
    def __init__(self, data):
        self.data = data

    def plus(self, x):
        return self.data + x

a = Reading(3)
print(a.plus(2))
print(Reading.plus(a, 2))
print(a.data)

# %% [markdown]
# **What to notice.** Both spellings pass a as self and 2 as x. The returned sum does not change a.data.

# %% [markdown]
# ### Display an object
#
# Run print and the default Python prompt display, capturing text and removing only the address from the default representation.
#
# **Say it aloud:** “return text describing this object”.
#
# **Predict first:** Which class exposes its data in the displayed text?

# %%
import sys
from contextlib import redirect_stdout
from io import StringIO

class Plain:
    def __init__(self, data):
        self.data = data

class Shown:
    def __init__(self, data):
        self.data = data

    def __repr__(self):
        return f"Shown(data={self.data})"

def without_address(text):
    before, separator, after = text.partition(" at 0x")
    if separator != "":
        return before + ">\n"
    return text

for obj in [Plain(3), Shown(3)]:
    captured = StringIO()
    with redirect_stdout(captured):
        print(obj)
    print("print:", without_address(captured.getvalue()), end="")
    captured = StringIO()
    with redirect_stdout(captured):
        sys.__displayhook__(obj)
    print("prompt:", without_address(captured.getvalue()), end="")

# %% [markdown]
# **What to notice.** Plain uses the default class-and-address description, with the address removed here. That angle-bracket description is useful for inspection; it is not a Python expression that rebuilds the object. Shown returns its own text. StringIO stores text; redirect_stdout captures it inside the with block; partition finds the address separator. The notebook uses sys.__displayhook__, the saved default Python display function, because IPython replaces sys.displayhook with its own richer display.

# %% [markdown]
# ### Give operators methods
#
# Try addition, multiplication and subtraction in both operand orders, then unary negation and a refused type.
# `type(other) is int` checks whether the type is the exact `int` object. `is` asks for identity; `==` asks for equality. This example excludes `bool` and `float`. The broader test `isinstance(other, int)` would also accept subclasses such as `bool`.
#
# **Say it aloud:** “two minus a calls a's reflected subtraction after the integer declines”.
#
# **Predict first:** Why must 2 - a differ from a - 2 when a.data is 3?

# %%
class Number:
    def __init__(self, data):
        self.data = data

    def __repr__(self):
        return f"Number({self.data})"

    def __add__(self, other):
        if type(other) is int:
            other = Number(other)
        if type(other) is not Number:
            return NotImplemented
        return Number(self.data + other.data)

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, other):
        if type(other) is int:
            other = Number(other)
        if type(other) is not Number:
            return NotImplemented
        return Number(self.data * other.data)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __sub__(self, other):
        if type(other) is int:
            other = Number(other)
        if type(other) is not Number:
            return NotImplemented
        return Number(self.data - other.data)

    def __rsub__(self, other):
        if type(other) is not int:
            return NotImplemented
        return Number(other) - self

    def __neg__(self):
        return Number(-self.data)

a = Number(3)
b = Number(4)
print("add:", a + b, a + 2, 2 + a)
print("multiply:", a * b, a * 2, 2 * a)
print("subtract:", a - b, a - 2, 2 - a)
print("negate:", -a)
print("inputs:", a, b)
print("decline:", a.__add__("two") is NotImplemented)
for other in ["two", True, 2.5]:
    print("declined type:", type(other).__name__,
          a.__add__(other) is NotImplemented,
          a.__radd__(other) is NotImplemented,
          a.__mul__(other) is NotImplemented,
          a.__rmul__(other) is NotImplemented)
try:
    print(a + "two")
except TypeError as e:
    print(type(e).__name__ + ":", e)
try:
    print(2.5 + a)
except TypeError as e:
    print(type(e).__name__ + ":", e)

# %% [markdown]
# **What to notice.** Each successful arithmetic method returns a new Number. Reflected subtraction preserves the original operand order. `__radd__` calls `self.__add__(other)` directly, and `__rmul__` calls `self.__mul__(other)`. This lets an unsupported pair return `NotImplemented` without starting operator dispatch again. The `declined type` rows check add, reflected add, multiply and reflected multiply, in order. The error for `2.5 + a` keeps `float` before `Number`. `NotImplemented` declines a pair; it is not the result of arithmetic.

# %% [markdown]
# ### Watch reflected addition
#
# Probe the integer method, then run the full operator expression.
#
# **Say it aloud:** “NotImplemented; now try a dot dunder radd of two”.
#
# **Predict first:** Which method prints the inside trace? What does other hold?

# %%
class Number:
    def __init__(self, data):
        self.data = data

    def __repr__(self):
        return f"Number({self.data})"

    def __radd__(self, other):
        if type(other) is not int:
            return NotImplemented
        print("inside __radd__: self.data =", self.data, "other =", other)
        return Number(other + self.data)

a = Number(3)
print("left method:", int.__add__(2, a))
result = 2 + a
print("result:", result)
print("integer check:", result.data == 2 + 3)

# %% [markdown]
# **What to notice.** The integer method returns NotImplemented. The reflected method receives a as self and 2 as other, computes 5, and returns a new object.

# %% [markdown]
# ### Identity and equality
#
# Compare two names for one object with two separately constructed equal objects.
#
# **Say it aloud:** “is asks for identity; double equals asks this type's equality rule”.
#
# **Predict first:** Which data changes when alias.data is assigned 9?

# %%
class Amount:
    def __init__(self, data):
        self.data = data

    def __eq__(self, other):
        if type(other) is not Amount:
            return NotImplemented
        return self.data == other.data

a = Amount(3)
alias = a
equal = Amount(3)
print("one object:", a is alias, a == alias)
print("two objects:", a is equal, a == equal)
alias.data = 9
print("data:", a.data, alias.data, equal.data)
print("after change:", a is alias, a == equal)
print("unrelated:", a == 9)

# %% [markdown]
# **What to notice.** a and alias still name one object. equal names another. Equality of Amount data is a chosen rule; it does not merge the objects.

# %% [markdown]
# ### Remember a calculation, step A
#
# Start with data and a readable representation.
#
# **Say it aloud:** “a dot data plus b dot data”.
#
# **Predict first:** Does the integer result retain either input object?

# %%
class Value:
    def __init__(self, data):
        self.data = data

    def __repr__(self):
        return f"Value(data={self.data})"

a = Value(3)
b = Value(4)
print(a, b)
print("ordinary sum:", a.data + b.data)

# %% [markdown]
# **What to notice.** The last line computes an integer. This version stores no parent links.

# %% [markdown]
# ### Remember a calculation, step B
#
# Add a method that returns another Value.
#
# **Say it aloud:** “total gets a plus b”.
#
# **Predict first:** Is total either of the inputs?

# %%
class Value:
    def __init__(self, data):
        self.data = data

    def __repr__(self):
        return f"Value(data={self.data})"

    def __add__(self, other):
        if type(other) is not Value:
            return NotImplemented
        return Value(self.data + other.data)

a = Value(3)
b = Value(4)
total = a + b
print(total)
print("new object:", total is not a, total is not b)
print("inputs:", a, b)

# %% [markdown]
# **What to notice.** The result is a new Value with data 7. It still does not retain its inputs.

# %% [markdown]
# ### Remember a calculation, step C
#
# Add a tuple of parents and an operation label, then reuse the original a in a product.
# In `tuple(p.data for p in total.parents)`, the generator reads each parent's data in order. The constructor `tuple(...)` collects those values into a tuple: for the default inputs, `(3, 4)`.
#
# **Say it aloud:** “the parent tuple keeps the input objects”.
#
# **Predict first:** Draw the links for total = a + b and result = total * a. Which two links reach the same object?

# %%
class Value:
    def __init__(self, data, parents=(), operation="input"):
        self.data = data
        self.parents = parents
        self.operation = operation

    def __repr__(self):
        return f"Value(data={self.data}, operation={self.operation!r})"

    def __add__(self, other):
        if type(other) is not Value:
            return NotImplemented
        return Value(self.data + other.data, (self, other), "+")

    def __mul__(self, other):
        if type(other) is not Value:
            return NotImplemented
        return Value(self.data * other.data, (self, other), "*")

a = Value(3)  # <- edit me
b = Value(4)  # <- edit me
total = a + b
result = total * a
print("inputs:", a.parents, b.parents)
print(total)
print(result)
print("sum parent data:", tuple(p.data for p in total.parents))
print("product parent data:", tuple(p.data for p in result.parents))
print("same inputs:", total.parents[0] is a, total.parents[1] is b)
print("reused a:", result.parents[1] is total.parents[0])
print("arithmetic check:", result.data == a.data * a.data + b.data * a.data)
show("000_classes_and_parents.png")

# %% [markdown]
# **What to notice.** The sum has data 7; the product has data 21. Identity checks show that the graph reuses the original a. The arrows in the figure point from results to stored parents. No gradients are computed. The static figure uses the page's original inputs 3 and 4; changing the editable cell inputs changes its printed values, not that reference figure.

# %% [markdown]
# ### Repair a missing self
#
# Run a method with too few parameters and its repaired version.
#
# **Say it aloud:** “the object is the automatic first argument”.
#
# **Predict first:** How many arguments does Wrong(3).plus(2) supply?

# %%
class Wrong:
    def __init__(self, data):
        self.data = data

    def plus(x):
        return x + 2

class Right:
    def __init__(self, data):
        self.data = data

    def plus(self, x):
        return self.data + x

try:
    print(Wrong(3).plus(2))
except TypeError as e:
    print(type(e).__name__ + ":", e)
print("repaired:", Right(3).plus(2))

# %% [markdown]
# **What to notice.** The call supplies the instance and 2. The repaired method declares self and x and returns 5.

# %% [markdown]
# ### Repair a shared mutable default
#
# Append through one object and inspect the other, before and after the repair.
# `parents is None` asks whether the argument is the single `None` object. This checks the omitted-value marker by identity; `==` could call a supplied object's equality method instead.
#
# **Say it aloud:** “a default is made when def runs”.
#
# **Predict first:** Do a.parents and b.parents name one list? What about c.parents and d.parents?

# %%
class Shared:
    def __init__(self, data, parents=[]):
        self.data = data
        self.parents = parents

a = Shared(3)
b = Shared(4)
a.parents.append("one link")
print("shared:", a.parents, b.parents, a.parents is b.parents)

class Separate:
    def __init__(self, data, parents=None):
        self.data = data
        if parents is None:
            parents = []
        self.parents = parents

c = Separate(3)
d = Separate(4)
c.parents.append("one link")
print("separate:", c.parents, d.parents, c.parents is d.parents)

# %% [markdown]
# **What to notice.** The default list is shared. None plus a fresh list inside the initializer separates omitted arguments. Passing the same explicit list twice still shares it.

# %% [markdown]
# ### Repair a missing return
#
# Inspect what an operator really gives back.
# `AttributeError` reports a failed attribute access. Here `None` has no `data` attribute, so reading `bad.data` raises it; the handler catches it and lets the repaired example run.
#
# **Say it aloud:** “return the new result object”.
#
# **Predict first:** Will a computed sum survive if its method never returns it?

# %%
class Wrong:
    def __init__(self, data):
        self.data = data

    def __add__(self, other):
        self.data + other.data

class Right:
    def __init__(self, data):
        self.data = data

    def __add__(self, other):
        return Right(self.data + other.data)

bad = Wrong(3) + Wrong(4)
print("missing return:", bad)
try:
    print(bad.data)
except AttributeError as e:
    print(type(e).__name__ + ":", e)
print("repaired:", (Right(3) + Right(4)).data)

# %% [markdown]
# **What to notice.** Without return the method hands back None. The caught AttributeError appears when later code tries to read data from None.

# %% [markdown]
# ## Step 12: the first NumPy: arrays, shape and `axis=`
#
# The cell builds a small array, sums it along each axis, then compares entries and reduces the resulting Boolean array.
#
# **Say it aloud:** "m dot shape"; "m dot sum over axis zero".
#
# **Predict first:** for the array below: the shape, the column sums (`axis=0`), the row sums (`axis=1`) and the total. What shape will `m == m` have? What does `.all()` do to that result?

# %%
m = np.array([[1, 2, 3], [4, 5, 6]])  # <- edit me (rectangular: 1 to 10 rows, 2 to 10 columns; int/float entries from -100 to 100)

print(m)
print("shape:", m.shape, " entry m[0, 1]:", m[0, 1], " column 0:", m[:, 0])
print("sum over axis 0:", m.sum(axis=0), " sum over axis 1:", m.sum(axis=1), " total:", m.sum())
print("m * 2:", (m * 2).tolist(), " m + m:", (m + m).tolist())
print("a list times 2:", [1, 2, 3] * 2)
print(np.arange(0, 1, 0.25), np.linspace(0, 1, 5))
comparison = m == m
print("comparison:", comparison)
same = comparison.all()
print("reduced:", same, "Python bool:", bool(same))
try:
    print(bool(comparison))
except ValueError as e:
    print(type(e).__name__ + ":", e)
print(np.array([1, 2]) == np.array([1, 3]))
show("000_array_axes.png")

# %% [markdown]
# **What to notice.** The axis you name is the one that is added away: `axis=0` leaves one number per column, `axis=1` one per row. Both sets of sums add up to the total. Arithmetic on an array acts on every entry; the same `*` on a list repeats the list. Here `arange` excludes 1 and `linspace` includes both ends. Float `arange` can include its stop through rounding; `linspace` needs at least two points and the default endpoint setting to include both distinct ends.
#
# First, `m == m` compares matching entries, giving one Boolean per entry in the same shape as `m` (six in shape `(2, 3)` for the default inputs). Next, `comparison.all()` reduces those values to one NumPy Boolean scalar; `bool(same)` converts it to a Python Boolean. In contrast, `bool(comparison)` raises `ValueError`: several truth values do not specify whether you want all or any. The final comparison shows a mixed array, `[ True False]`. The reference picture keeps Step 0's two-by-three array and its sums; edits change the printed array, not that diagram.

# %% [markdown]
# ## Step 13: the first SymPy: symbols, `expand`, `factor`, `Eq`, `solve`
#
# The cell builds an expression from a symbol, rewrites it and solves an equation.
#
# **Say it aloud:** "x gets the symbol x"; "solve the equation two x plus three equals eleven for x".
#
# **Predict first:** expand `(x + 2)(x - 3)` by hand. Solve `2x + 3 = 11` by hand.

# %%
x = sp.symbols("x")
expr = (x + 2) * (x - 3)                 # <- edit me
print(expr)
print(sp.expand(expr))
print(sp.factor(sp.expand(expr)))
print(sp.solve(sp.Eq(2 * x + 3, 11), x))  # <- edit me
print((x + 1) ** 2 == x**2 + 2 * x + 1, sp.expand((x + 1) ** 2) == x**2 + 2 * x + 1)

# %% [markdown]
# **What to notice.** `expand` multiplies out and `factor` undoes it. `solve` returns a list of solutions. The last line shows the SymPy trap: `==` asks whether two expressions are written the same way, so it is `False` until one side is expanded.

# %% [markdown]
# ## Step 14: a plot you can change
#
# The cell plots a function at a number of points. For this exercise, choose one of these return expressions: `t ** 2`, `t ** 3 - 3 * t`, `np.sin(t)`, or the constant `5`. Choose ordinary int/float endpoints with `-10 <= left < right <= 10` and an integer point count from 2 to 200. Each endpoint is included; at least two points are needed to join them. These are the permitted practice edits for this cell.
#
# **Say it aloud:** "fig and ax get p l t dot subplots; ax dot plot of xs and ys".
#
# **Predict first:** with 5 points the curve is made of 4 straight pieces. What will it look like with 50 points?

# %%
def f(t):
    return t ** 2          # <- edit me (choose an expression listed above, including 5)


left, right = 0.0, 4.0     # <- edit me (-10 <= left < right <= 10)
points = 5                 # <- edit me (integer from 2 to 200; try 50)

xs = np.linspace(left, right, points)
ys = np.array([f(x) for x in xs], dtype=float)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(xs, ys, marker="o", color="#0072B2")
ax.set_xlabel("x")
ax.set_ylabel("f(x)")
ax.set_title(f"{points} points of f from {left} to {right}, joined by straight lines")
ax.grid(True, alpha=0.3)
plt.show()
shown = min(3, len(xs))
print(f"first {shown} points:", [(round(float(a), 3), round(float(b), 3)) for a, b in zip(xs[:shown], ys[:shown])])
show("000_smallest_plot.png")

# %% [markdown]
# **What to notice.** `[f(x) for x in xs]` calls `f` once for each x value, so even `return 5` supplies one y value per point; `np.array(..., dtype=float)` collects them into a float array. `shown` counts how many pairs we print, up to three. A plot is a picture of two arrays of equal length: `xs[i]` against `ys[i]`. Matplotlib joins neighbouring points with straight lines, so few points give a curve with corners and many points give a curve that looks smooth. The second picture is the page's fixed reference plot; it does not change with your inputs. The new plot appears inline; the reference picture comes from Step 0's temporary folder. If you instead run the page's file-saving snippet from the repository root, `smallest_plot.png` appears in that root even when the program is `work/scratch/try.py`; move the picture into `work/scratch/` with your file manager or delete it.

# %% [markdown]
# ## Try it 1: predict the operators
#
# Without running, find `23 // 4`, `23 % 4`, `-23 // 4`, `-23 % 4`, `2 ** 3 ** 2` and `10 / 4 == 2.5`. Then run the answer cell.
#
# **Say it aloud:** "Floor division rounds down; the remainder completes the quotient check."
#
# **Predict first:** write each result and type. How can you rebuild each dividend from its quotient and remainder?

# %%
print(23 // 4, 23 % 4, -23 // 4, -23 % 4, 2 ** 3 ** 2, 10 / 4 == 2.5)
print(4 * (23 // 4) + 23 % 4, 4 * (-23 // 4) + -23 % 4)

# %% [markdown]
# **Worked answer. What to notice.** Four fits into 23 five whole times (`20`), remainder `3`. For `-23`, the exact quotient `-5.75` rounds down to `-6`, and the remainder is `-23 - 4 × (-6) = 1`. Powers group from the right: `2 ** (3 ** 2) = 2 ** 9 = 512`. The first five results are integers. `10 / 4` is the float `2.5`, so the comparison is the Boolean `True`. The second line rebuilds `23` and `-23` from quotient and remainder.

# %% [markdown]
# ## Try it 2: decode a format spec
#
# Predict the exact characters of `f"[{0.000123456:>12.3e}]"` and `f"[{1234567.891:,.2f}]"`. Count the characters of each field. Then run the answer cell.
#
# **Say it aloud:** "Right-align in at least twelve characters, with three digits after the point in scientific notation."
#
# **Predict first:** write both fields with a box for each character, including each padding space.

# %%
first_field = f"{0.000123456:>12.3e}"
second_field = f"{1234567.891:,.2f}"
print(f"[{first_field}]", len(first_field))
print(f"[{second_field}]", len(second_field))

# %% [markdown]
# **Worked answer. What to notice.** First field: type `e` with precision 3 gives one digit, a point, three digits, then `e-04`: `1.235e-04`, nine characters. Width 12 with `>` puts three spaces in front. Second field: two digits after the point and commas between thousands: `1,234,567.89`, twelve characters, with no padding because no width was given.

# %% [markdown]
# ## Try it 3: trace a loop with a condition
#
# Trace by hand: `total = 0`, then `for k in range(1, 8)`: if `k % 3 == 0`, add `k` to `total`; otherwise subtract `1`. What is `total` at the end? Then run the answer cell, which prints the table.
#
# **Say it aloud:** "For each k, add k if it is a multiple of three; otherwise subtract one."
#
# **Predict first:** write the range out and record the total after every pass before running the trace.

# %%
total = 0
for k in range(1, 8):
    if k % 3 == 0:
        total += k
    else:
        total -= 1
    print(f"k={k}  multiple of 3: {str(k % 3 == 0):<5}  total={total}")
print("final:", total)

# %% [markdown]
# **Worked answer. What to notice.** `str(k % 3 == 0)` converts the Boolean to `"True"` or `"False"` before `<5` pads the text on the right. Without that conversion, a Boolean with this width spec displays as `1` or `0`. `range(1, 8)` is `1` to `7`: seven passes. The multiples of 3 are `3` and `6`, which add `9`. The other five passes subtract `1` each, `-5`. Total: `9 - 5 = 4`.

# %% [markdown]
# ## Try it 4: write a function and check it
#
# Use only integer or `Fraction` values and weights, with a nonzero total weight. Write `weighted_mean(values, weights)` that returns the exact weighted mean as a `Fraction` and raises `ValueError` when the lengths differ. Check it on `values = [Fraction(9, 10), Fraction(3, 10)]` with `weights = [10, 100]` (the answer in lesson 005 is `39/110`). Step 0 imports `Fraction`; writing `9/10` directly in Python would instead produce a float. Then compare with the answer cell.
#
# **Say it aloud:** "Add each weight times its value, then divide by the total weight."
#
# **Predict first:** trace both weighted products and the denominator, then predict the exception for different lengths.

# %%
def weighted_mean(values, weights):
    """Return the exact weighted mean for integer/Fraction inputs with nonzero total weight."""
    if len(values) != len(weights):
        raise ValueError(f"lengths differ: {len(values)} and {len(weights)}")
    top = sum(w * x for w, x in zip(weights, values))
    return Fraction(top) / sum(weights)


answer = weighted_mean([Fraction(9, 10), Fraction(3, 10)], [10, 100])
print(answer)
assert answer == Fraction(39, 110)
try:
    weighted_mean([Fraction(1, 2)], [1, 2])
except ValueError as e:
    print(type(e).__name__ + ":", e)

# %% [markdown]
# **Worked answer. What to notice.** The length test comes first, because `zip` would silently drop the extra weight. The numerator is `10 × 9/10 + 100 × 3/10 = 9 + 30 = 39`; the denominator is `110`. The `assert` passes silently, and the mismatched call is refused with a message that reports both lengths.

# %% [markdown]
# ## Try it 5: predict two axis sums
#
# For `grid = np.array([[2, 0, 1], [1, 3, 5]])`, predict `grid.shape`, `grid.sum(axis=0)`, `grid.sum(axis=1)` and `grid.max(axis=0)`. Then run the answer cell.
#
# **Say it aloud:** "Summing over axis zero adds down the rows and leaves one total per column."
#
# **Predict first:** draw the grid, then write its shape, both sets of sums, and the column maxima.

# %%
grid = np.array([[2, 0, 1], [1, 3, 5]])
print(grid.shape, grid.sum(axis=0), grid.sum(axis=1), grid.max(axis=0))
print(int(grid.sum(axis=0).sum()), int(grid.sum(axis=1).sum()), int(grid.sum()))

# %% [markdown]
# **Worked answer. What to notice.** Two rows of three: shape `(2, 3)`. Down the columns: `2 + 1 = 3`, `0 + 3 = 3`, `1 + 5 = 6`. Across the rows: `2 + 0 + 1 = 3` and `1 + 3 + 5 = 9`. The largest entry of each column: `2`, `3`, `5`. Both sets of sums add to the total, `12`.

# %% [markdown]
# ## Try it 6: keep a repeated parent
#
# Write square_with_history(x) using the class from Step C. For Value(5), predict the data, number of parent slots, and whether both slots refer to the original input. Check by repeated addition.
#
# **Say it aloud:** “Both operands are the same object, kept in two tuple positions.”
#
# **Predict first:** does a tuple with two entries imply two different input objects?

# %%
class Value:
    def __init__(self, data, parents=(), operation="input"):
        self.data = data
        self.parents = parents
        self.operation = operation

    def __repr__(self):
        return f"Value(data={self.data}, operation={self.operation!r})"

    def __add__(self, other):
        if type(other) is not Value:
            return NotImplemented
        return Value(self.data + other.data, (self, other), "+")

    def __mul__(self, other):
        if type(other) is not Value:
            return NotImplemented
        return Value(self.data * other.data, (self, other), "*")

def square_with_history(x):
    return x * x

a = Value(5)
square = square_with_history(a)
print(square)
print("parent count:", len(square.parents))
print("both slots keep a:", square.parents[0] is a, square.parents[1] is a)
assert square.data == sum([5, 5, 5, 5, 5])
assert square is not a
assert square.parents[0] is a
assert square.parents[1] is a
assert a.parents == ()
print("checks passed")

# %% [markdown]
# **Worked answer. What to notice.** Multiplication receives x as both self and other. It makes a new result with data 25, parent tuple (x, x), and operation label *. Repeated addition checks the number; is checks each parent slot; the original input still has no parents. The tuple records two uses of one object. This is a recorded square, not a derivative calculation.

# %% [markdown]
# ## Clean up
#
# The last cell removes the temporary folder that held the pictures.
#
# **Say it aloud:** "Remove this notebook's temporary picture folder, then check that it is gone."
#
# **Predict first:** after removal, what will `TMP.exists()` return, and what will `not TMP.exists()` print?

# %%
shutil.rmtree(TMP)
print("temporary folder removed:", not TMP.exists())

# %% [markdown]
# **What to notice.** The temporary folder is gone; the displayed pictures remain in the notebook's output. To run a cell that calls `show` again, first rerun Step 0 to recreate its picture files.
