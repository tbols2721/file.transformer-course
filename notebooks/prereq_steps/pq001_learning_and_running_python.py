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
# # Prereq 001 workbench: learning mathematics and running Python calculations
#
# Companion to [lesson 001](../../prereq/lessons/01_foundations/001_learning_and_running_python.md) and its step-by-step layer. The notebook follows the lesson's order: what a calculation means, the shell and Python, the five operations, running a file, the worked example, and the small investigation.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell (Shift+Enter). After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value you can change is marked `# <- edit me`. Change it, predict again, rerun.
#
# **Run time:** a few seconds. Standard library, NumPy and Matplotlib only. The one file this notebook writes goes into a temporary folder that is deleted at once.

# %% [markdown]
# ## Step 0: load the tools
#
# This cell fetches the plotting library and loads the lesson's figure script, `code/prereq_steps/figures/f001.py`, so that the notebook can draw the lesson's pictures with your numbers.
#
# **Say it aloud:** "import" is "fetch this module so I can use it".
#
# **Predict first:** this cell only loads tools. What should it display? (One line that it prints itself.)

# %%
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
# %matplotlib inline

script = Path("../../code/prereq_steps/figures/f001.py")
spec = importlib.util.spec_from_file_location("f001", script)
f001 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f001)
print("figure functions:", [name for name in dir(f001) if name.startswith("fig_")])

# %% [markdown]
# **What to notice.** Loading the script drew nothing: it only defined five drawing functions. Each draws one picture of the lesson. The three numeric pictures take numbers as inputs; the folder tree and shell diagram have fixed labels.

# %% [markdown]
# ## Step 1: an expression has a value; an equation is true or false
#
# The cell evaluates the expression `a + b`, then tests two equations with `==`.
#
# **Say it aloud:** `a + b == claim` is "a plus b equals claim: true or false?"
#
# **Predict first:** with `a = 3`, `b = 2`, `claim = 5`, write the three displayed lines. Then change `claim` to 6 and predict again.

# %%
a = 3          # <- edit me
b = 2          # <- edit me
claim = 5      # <- edit me

print("value of the expression a + b:", a + b)
print("is the equation a + b = claim true?", a + b == claim)
print("is the equation a + b = claim + 1 true?", a + b == claim + 1)

# %% [markdown]
# **What to notice.** The first line gives the numerical expression's value. The other two lines give the values of Python comparison expressions: `True` or `False`. Each comparison tests the claim made by an equation on paper. A false equation is not an error. Note the two signs: a single `=` stored the values 3, 2 and 5 under names (assignment); the double `==` tested equality.

# %% [markdown]
# ## Step 2: addition is counting on
#
# The cell performs `start + step` by counting on one at a time and prints every hop.
# For this cell and Step 3's fixed-size picture, use whole numbers: `start` from 0 through 4 and `step` from 1 through 3, including both ends. These drawing limits keep the labels readable. Adding zero is valid arithmetic, but this picture needs distinct start and end points.
#
# **Say it aloud:** `position = position + 1` is "position is assigned its old value plus one".
#
# **Predict first:** list the numbers you will say when you count on 2 from 3. How many lines will the loop print?

# %%
start = 3      # <- edit me
step = 2       # <- edit me

position = start
for hop in range(1, step + 1):
    position = position + 1
    print("hop", hop, "-> now at", position)
print("counting on gives", position, " and Python's + gives", start + step)

# %% [markdown]
# **What to notice.** The loop ran `step` times and each run moved one place to the right. The last position equals `start + step`. Addition of whole numbers is this counting, done in one go.

# %% [markdown]
# ## Step 3: the picture of counting on, and of the inverse check
#
# The cell draws the lesson's number-line figure with the `start` and `step` from Step 2.
#
# **Say it aloud:** "three plus two equals five; five minus two equals three".
#
# **Predict first:** where will the circle be? Where will the square be? How many arrows on each line?

# %%
fig = f001.fig_counting_on(start=start, step=step)

# %% [markdown]
# **What to notice.** Top line: hops to the right from the circle (start) to the square (end). Bottom line: the same hops backwards, dashed, from the square to the circle. Subtraction retraces the addition, which is why it can check it. Go back to Step 2, set `start = 4` and `step = 3`, rerun Steps 2 and 3, and read the two titles aloud.

# %% [markdown]
# ## Step 4: one equals sign is not a test
#
# The cell hands Python the text `3 + 2 = 5` and catches the error, so that the notebook keeps running. `compile` checks and prepares code without executing it. `"typed_line"` labels errors; `"exec"` selects the mode for instructions. `type(e)` gives the kind of error. A dot selects a named part: `.__name__` gives the type's name and `e.msg` gives the message.
#
# **Say it aloud:** "try this; if it fails with a syntax error, call the error e and print its message".
#
# **Predict first:** will Python calculate anything? What might the message suggest?

# %%
typed = "3 + 2 = 5"     # <- edit me: try "3 + 2 == 5"
try:
    compile(typed, "typed_line", "exec")
    print("Python accepts this line.")
except SyntaxError as e:
    print(type(e).__name__)
    print(e.msg)

# %% [markdown]
# **What to notice.** Python refused the line before calculating anything, and the message names the repair: `==`. With the edited text `3 + 2 == 5` the line is accepted.

# %% [markdown]
# ## Step 5: Python does not know your units
#
# The cell stores a count of notebooks and a count of seconds, then adds them.
#
# **Say it aloud:** "three notebooks plus two seconds equals five ... of what?"
#
# **Predict first:** will Python complain?

# %%
notebooks = 3
seconds = 2
print(notebooks + seconds)

# %% [markdown]
# **What to notice.** Python printed 5 with no warning. A name is a label for the human reader. Checking that the units match is your job, before you add.

# %% [markdown]
# ## Step 6: the inverse check can catch a slip
#
# The cell checks a claimed sum by subtracting. The claim is deliberately wrong at first.
#
# **Say it aloud:** "claimed total minus what was added should equal what I started with".
#
# **Predict first:** with `claimed_total = 6`, what does the subtraction give, and does the check pass? Then repair the claim.

# %%
started_with = 3
added = 2
claimed_total = 6     # <- edit me: repair the claim

undone = claimed_total - added
print("claimed total minus what was added:", undone)
print("check passes:", undone == started_with)

# %% [markdown]
# **What to notice.** With the wrong claim the subtraction gives 4, not 3, and the check prints `False`. Set `claimed_total = 5` and the check prints `True`. The check used a different procedure from the addition, which can catch a slip. A check can also contain mistakes; disagreement alone does not tell you which route is wrong.

# %% [markdown]
# ## Step 7: absolute and relative paths
#
# The cell joins a current directory and a relative path, as the shell does, using text only (the disk is not touched).
# Keep both inputs as quoted path text. The cell displays the joined pieces, including any `..` (parent-folder) steps. It does not resolve those steps or check that a location exists.
#
# **Say it aloud:** "slash course slash labs": from the root, into course, then into labs.
#
# **Predict first:** write the joined path for the values below. Then set `current_directory = "/course/labs"` and predict again.

# %%
from pathlib import PurePosixPath

current_directory = "/course"                         # <- edit me
relative_path = "labs/foundations/01_arithmetic.py"   # <- edit me

current = PurePosixPath(current_directory)
relative = PurePosixPath(relative_path)
print("current directory is absolute:", current.is_absolute())
print("the typed path is absolute:   ", relative.is_absolute())
joined = current.joinpath(relative)
print("joined path text:", joined)
print("path pieces:", joined.parts)
piece_count = len(joined.parts)
if joined.is_absolute():
    piece_count = piece_count - 1
print("pieces excluding any root (.. counts as a step):", piece_count)

# %% [markdown]
# **What to notice.** With the supplied relative path, the current directory is put in front. With `/course/labs` the result has `labs` twice: the same typed path names a different place. If you remove the leading `/` from `current_directory`, the result is also relative; it no longer specifies a full location. If `relative_path` starts with `/`, it replaces the current-directory part. The `if` line subtracts the root only when one is present. Empty text has no pieces. A `..` piece counts as a step, not a folder name; the lesson's Problem 6 shows a separate text-normalization operation.

# %% [markdown]
# ## Step 8: the two pictures for the shell section
#
# The cell draws the folder tree and the two-programs diagram.
#
# **Say it aloud:** "the prompt tells me which program is listening".
#
# **Predict first:** in the tree, which arrows belong to the relative path?

# %%
fig = f001.fig_path_tree()
fig = f001.fig_two_programs()

# %% [markdown]
# **What to notice.** In the tree the dashed arrows start at the current directory: they are the relative path. The solid arrow from the root is what an absolute path adds. In the second picture each program accepts only its own kind of line. The shell's `$` prompt is an example; real shell prompts can be customized.

# %% [markdown]
# ## Step 9: what happens when a shell command is typed at the Python prompt
#
# This cell models expression input at the `>>>` prompt: `eval` evaluates text as one Python expression. It cannot execute statements such as assignments or `from pathlib import PurePosixPath`, although the full prompt can. At the full prompt, `total = 3 + 2` stores 5 without displaying it, and entering `total` next displays 5. An expression's value is displayed automatically unless it is `None`, Python's marker for no meaningful result; the cell's `if` applies that rule. Between strings, `+` joins text: `">>> " + "2 + 3"` becomes `">>> 2 + 3"`. It adds when both inputs are numbers.
# For this exercise, choose entries only from `"2 + 3"`, `"ls"`, `"uv run --offline python"`, `"None"`, and `"print(5 - 2)"`. You may reorder, repeat or omit them, with zero through five entries in the list. Use quotation marks around each entry. Do not enter `"exit()"` here: it is a valid expression, but it asks to leave the interactive session rather than calculate a value.
#
# **Say it aloud:** "NameError: Python looked for a value stored under this name and found none".
#
# **Predict first:** which lines will Python accept? What kind of error for `ls`?

# %%
lines_typed = ["2 + 3", "ls", "uv run --offline python"]   # <- edit me

for line in lines_typed:
    print(">>> " + line)
    try:
        value = eval(line)
        if value is not None:
            print(value)
    except Exception as e:
        print(type(e).__name__ + ":", e)

# %% [markdown]
# **What to notice.** The arithmetic expression displays its value. Each error reply names the kind of error first. `ls` is one word, so Python reads it as a name: `NameError`. The adjacent ordinary names `uv` and `run` have no operator or Python keyword connecting them: `SyntaxError`. Space-separated words can form valid instructions at the full prompt, such as `from pathlib import PurePosixPath`; this expression-only cell rejects that statement too. With the supplied list, Python changed nothing on disk; it refused the two shell commands. Add `"print(5 - 2)"` to the list and rerun.

# %% [markdown]
# ## Step 10: the five operations, each with an independent check
#
# The cell prints the five operations and checks multiplication, division and the power by a second calculation. These counting examples use whole numbers: the subtraction stays nonnegative, the division uses a positive divisor and comes out even, and the power has a positive whole-number exponent. Other cases need further rules.
#
# **Say it aloud:** `3 * 4` "three times four"; `12 / 4` "twelve divided by four"; `2 ** 3` "two to the power three".
#
# **Predict first:** write all five lines, including how `12 / 4` is displayed.

# %%
print("3 + 2  =", 3 + 2)
print("5 - 2  =", 5 - 2)
print("3 * 4  =", 3 * 4, "   check, repeated addition:", 4 + 4 + 4)
print("12 / 4 =", 12 / 4, "  check, multiply back:", 3 * 4)
print("2 ** 3 =", 2 ** 3, "    check, repeated multiplication:", 2 * 2 * 2)

# %% [markdown]
# **What to notice.** `12 / 4` is displayed as `3.0`: division of Python integers with `/` returns a `float`. This result displays a decimal point, but very small or large floats can display in exponent notation. Exact fractions have their own division rules. The quantity is three. Every check agrees with its operation.

# %% [markdown]
# ## Step 10a: source spelling and displayed text
#
# An escape sequence uses a backslash to represent a character. In an ordinary quoted string, Python reads `\n` as one newline character when it creates the string. `print` displays that character; it does not calculate the addition written inside the string.
#
# **Say it aloud:** "print the text three plus two, a newline, and the character five".
#
# **Predict first:** how many displayed lines will this one call produce?

# %%
print("3 + 2\n5")

# %% [markdown]
# **What to notice.** The text `3 + 2` appears on the first line and `5` on the next. The backslash and `n` in the source became a newline. One call to `print` can display more than one line.

# %% [markdown]
# ## Step 11: multiplication and division as one arrangement; a power as repeated multiplication
#
# The cell draws the lesson's three-panel picture for your own numbers. Use whole numbers: `rows` from 1 through 8, `cols` from 1 through 6, `base` from 1 through 3, and `power` from 1 through 4, including both ends. These drawing limits keep each group's marker distinct and the labels readable. This picture counts dots and factors; it does not show fractional inputs or zero or negative exponents. Multiplying by 2 doubles; multiplying by another base need not double.
#
# **Say it aloud:** "`rows` rows of `cols` dots"; "`base` to the power `power`".
#
# **Predict first:** how many dots in all? How many groups in the middle panel? How tall is the last bar?

# %%
rows = 3       # <- edit me
cols = 4       # <- edit me
base = 2       # <- edit me
power = 3      # <- edit me (keep it small: the bars grow fast)

fig = f001.fig_operations(rows=rows, cols=cols, base=base, power=power)
print("rows * cols =", rows * cols)
print("(rows * cols) / cols =", (rows * cols) / cols)
print("base ** power =", base ** power)

# %% [markdown]
# **What to notice.** The left and middle panels show the same dots. Counting rows of `cols` is multiplication; asking how many groups of `cols` there are is division. In the right panel each bar is `base` times the one before. Try `base = 3`, `power = 4`.

# %% [markdown]
# ## Step 12: the order of operations
#
# The cell compares multiplication with addition, then subtraction with addition. The last pair of operators has equal priority and groups from left to right unless parentheses change the grouping.
#
# **Say it aloud:** "two plus the quantity three times four"; "the quantity two plus three, times four".
#
# **Predict first:** six numbers. Which pairs of lines should agree?

# %%
print(2 + 3 * 4)
print(2 + (3 * 4))
print((2 + 3) * 4)
print(8 - 3 + 2)
print((8 - 3) + 2)
print(8 - (3 + 2))

# %% [markdown]
# **What to notice.** Lines 1 and 2 agree: Python multiplies before it adds. Line 3 differs because the parentheses force the addition first. Lines 4 and 5 both give 7: subtraction and addition have equal priority, so `8 - 3 + 2` groups as `(8 - 3) + 2`. Line 6 gives 3 because the parentheses group `3 + 2` first. Different operators do not always have different priorities. When unsure, write the parentheses.

# %% [markdown]
# ## Step 13: three paper habits that fail in Python
#
# The cell runs `2 ^ 3`, tries to "call" a number, and compares `12 / 4` with 3.
#
# **Say it aloud:** "`^` is not a power in Python".
#
# **Predict first:** what do you expect for `2 ^ 3`? Write it down before you run.

# %%
print(2 ^ 3)
print(2 ** 3)

three = 3
try:
    print(three(4))
except TypeError as e:
    print(type(e).__name__ + ":", e)

print(12 / 4 == 3)

# %% [markdown]
# **What to notice.** `2 ^ 3` displays 1 with no error: a wrong number and no message. Only a prediction written beforehand catches this. `three(4)` fails because parentheses after a name mean "call it", and a number cannot be called. `3.0` and `3` are equal as quantities.

# %% [markdown]
# ## Step 14: a file is text until an interpreter runs it
#
# The cell writes a two-line program into a temporary folder, shows the text, then executes it. The folder is deleted when the cell ends.
#
# **Say it aloud:** "exec: run this text as Python".
#
# **Predict first:** what is displayed under "as text", and what under "executed"?

# %%
import tempfile

program_text = 'print("line 1 runs first:", 3 + 2)\nprint("line 2 runs second:", 5 - 2)\n'   # <- edit me

with tempfile.TemporaryDirectory() as folder:
    program_file = Path(folder).joinpath("tiny_program.py")
    program_file.write_text(program_text)
    print("--- the file as text ---")
    print(program_file.read_text())
    print("--- the file executed ---")
    exec(program_file.read_text())

# %% [markdown]
# **What to notice.** As text, `3 + 2` is still `3 + 2`. Executed, the lines run from top to bottom and the values appear. Running a `.py` file from the shell does the second thing.

# %% [markdown]
# ## Step 15: the worked example with names, and its picture
#
# The cell computes the cost of some pencils and one notebook, checks it two ways, and draws the bar.
# For this fixed-size picture, use whole numbers: `pencils` from 0 through 6 and each price from 1 through 3, including both ends. Zero pencils leaves only the notebook. Decimal prices and free items need a different drawing; the arithmetic itself is not restricted to these prices.
#
# **Say it aloud:** "the quantity pencils times price per pencil, plus notebook price".
#
# **Predict first:** the subtotal, the total, and the length of the bar.

# %%
pencils = 4             # <- edit me
price_per_pencil = 2    # <- edit me
notebook_price = 3      # <- edit me

pencil_subtotal = pencils * price_per_pencil
total = pencil_subtotal + notebook_price
print("pencil subtotal:", pencil_subtotal, "units of currency")
print("total:", total, "units of currency")
print("check, remove the notebook:", total - notebook_price, "== subtotal?", total - notebook_price == pencil_subtotal)
print("check, one long addition:", sum([price_per_pencil] * pencils) + notebook_price)

fig = f001.fig_pencils(count=pencils, price=price_per_pencil, extra=notebook_price)

# %% [markdown]
# **What to notice.** The equal blocks are the multiplication; the dotted block is the one extra amount; the length of the whole bar is the total. `[price_per_pencil] * pencils` builds a list with the price repeated once per pencil, and `sum` adds the list: that is the "one long addition" check. Change `pencils` to 6 and predict the new bar before you rerun.

# %% [markdown]
# ## Step 16: the grouping slip
#
# The cell evaluates the correct expression and the wrongly grouped one.
#
# **Say it aloud:** "four times the quantity two plus three" is four of (a pencil and a notebook).
#
# **Predict first:** both numbers.

# %%
print("(4 * 2) + 3 =", (4 * 2) + 3)
print("4 * (2 + 3) =", 4 * (2 + 3))

# %% [markdown]
# **What to notice.** 20 is the cost of four pencils and four notebooks. Translate an expression back into the situation before you trust it.

# %% [markdown]
# ## Step 17: the investigation: is the inverse check exact in Python?
#
# Here `a` is the starting number to divide and `b` is the nonzero divisor. For `a = 12` and `b = 4`, division gives 3 and multiplying by 4 returns 12. Each letter keeps its value throughout one check; the next pair supplies new values.
#
# The cell tries every pair `a`, `b` from 1 to `largest`. A zero divisor `b` is forbidden; a zero dividend `a` would be valid but is omitted to keep both ranges the same. For each pair it divides and multiplies back, and records the pairs where the result is not exactly `a`. It repeats the test with exact fractions, then plots the failing pairs. In `.append((a, b))`, the inner `(a, b)` forms one tuple (an ordered pair); the outer parentheses call `append` with that pair.
# Keep `largest` a whole number from 1 through 50, including both ends, so the run and plot stay small. `pairs_tried` starts at zero and increases once per visit. The two lists `all_a` and `all_b` collect that visit's coordinates for the plot. `float_failures[:8]` is a **slice**: it selects at most the first eight entries, at positions 0 through 7. The printed failure count includes every failure; the printed list is only a preview. Every failure is plotted.
#
# **Say it aloud:** "a divided by b, times b: is it exactly a?"
#
# **Predict first:** for the default `largest = 20`, how many of the 400 pairs fail with `/`? How many with exact fractions? After an edit, predict the pair count too. Write your predictions before running.

# %%
from fractions import Fraction

largest = 20     # <- edit me (try 50)

float_failures = []
exact_failures = []
pairs_tried = 0
all_a = []
all_b = []
for a in range(1, largest + 1):
    for b in range(1, largest + 1):
        pairs_tried = pairs_tried + 1
        all_a.append(a)
        all_b.append(b)
        if (a / b) * b != a:
            float_failures.append((a, b))
        if Fraction(a, b) * b != a:
            exact_failures.append((a, b))

print("pairs tried:", pairs_tried)
print("failures with / :", len(float_failures), "first up to 8:", float_failures[:8])
print("failures with exact fractions:", len(exact_failures))

fig, ax = plt.subplots(figsize=(6.2, 6.2))
ax.plot(all_a, all_b, ".", color="#BBBBBB", ms=4, label="round trip returns a exactly")
if float_failures:
    ax.plot([p[0] for p in float_failures], [p[1] for p in float_failures], "x", color="#D55E00", ms=10, mew=2.5,
            label="round trip misses a")
ax.set_xlabel("a (the number that is divided)")
ax.set_ylabel("b (the number it is divided by)")
ax.set_title("Pairs where (a / b) * b is not exactly a")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax.set_aspect("equal")
fig.tight_layout()

# %% [markdown]
# **What to notice.** With `largest = 20`, two pairs fail with `/` and none with exact fractions. The mathematics `(a ÷ b) × b = a` is right; the operator `/` stores a rounded quotient, and multiplying the rounded value back can miss by a tiny amount. A failure with exact fractions would call for checking the program and its inputs against that identity; it would not by itself disprove the identity. In the plot each cross marks a failing pair; a grey dot without a cross marks an exact return. The two short lists in the cross-plot call are **list comprehensions**: `[p[0] for p in float_failures]` takes the first value from each failing pair, and the matching `p[1]` list takes the second. These are the crosses' horizontal and vertical coordinates. Set `largest = 50` and compare the full failure count with the shorter printed preview. An inverse check with `/` should ask "very close?", not "exactly equal?".

# %% [markdown]
# ## Try it 1: count on, then check
#
# Evaluate `9 + 4` by counting on, printing each hop. Then check the result with the inverse operation. Write your code in the empty cell, then compare with the worked answer.

# %%
# your attempt here

# %% [markdown]
# **Worked answer.** Start at 9 and move right four times; then subtract 4 from the result and compare with 9.

# %%
position = 9
for hop in range(1, 5):
    position = position + 1
    print("hop", hop, "-> now at", position)
print("9 + 4 =", position)
print("inverse check: 13 - 4 =", position - 4, " equals the start?", position - 4 == 9)

# %% [markdown]
# ## Try it 2: equal groups plus one extra amount
#
# Three bags cost 6 units of currency each and delivery costs 5 units once. Store each quantity under a name, compute the total, and check it two ways.

# %%
# your attempt here

# %% [markdown]
# **Worked answer.** The bags are the equal groups, `3 * 6 = 18`. Delivery is the one extra amount, `18 + 5 = 23`.

# %%
bags = 3
price_per_bag = 6
delivery = 5
bag_subtotal = bags * price_per_bag
total = bag_subtotal + delivery
print("bag subtotal:", bag_subtotal, "units of currency")
print("total:", total, "units of currency")
print("check 1, one long addition:", 6 + 6 + 6 + 5)
print("check 2, remove the delivery:", total - delivery, "== subtotal?", total - delivery == bag_subtotal)

# %% [markdown]
# ## Try it 3: resolve a relative path
#
# The current directory is `/work/project`. Which absolute path does `data/train.txt` name? And from `/work/project/code`, which path does the same text name? Answer on paper, then check with `PurePosixPath`.

# %%
# your attempt here

# %% [markdown]
# **Worked answer.** Put the current directory in front of the relative path. The second answer contains `code/data`, a different place.

# %%
print(PurePosixPath("/work/project").joinpath("data/train.txt"))
print(PurePosixPath("/work/project/code").joinpath("data/train.txt"))

# %% [markdown]
# ## Try it 4: a power is not a product
#
# Predict `2 ** 4`, `4 ** 2` and `2 * 4`. Then compute `2 ** 4` by repeated multiplication in a loop, printing the product after each factor.

# %%
# your attempt here

# %% [markdown]
# **Worked answer.** `2 ** 4` is four twos multiplied: 2, 4, 8, 16. `4 ** 2` is two fours multiplied: 16 (equal here by coincidence of these numbers). `2 * 4` is 8.

# %%
product = 1
for factor_number in range(1, 5):
    product = product * 2
    print("after", factor_number, "factors of 2 the product is", product)
print("2 ** 4 =", 2 ** 4, "  4 ** 2 =", 4 ** 2, "  2 * 4 =", 2 * 4)

# %% [markdown]
# ## Try it 5: count the stored numbers of a layer
#
# A layer takes 4 input numbers and produces 6 output numbers. It stores one weight for every pairing of an output with an input, and one bias per output. How many numbers does it store? Compute by hand, then check with NumPy tables of zeros.

# %%
# your attempt here

# %% [markdown]
# **Worked answer.** Weights: 6 groups of 4, `6 * 4 = 24`. Biases: 6. Total: `24 + 6 = 30`. `np.zeros((6, 4))` is a table with 6 rows and 4 columns. The inner `(6, 4)` groups both sizes into one tuple; the outer parentheses call `zeros` with that single shape input. `np.zeros(6)` needs only one size. Passing `np.zeros(6, 4)` would instead put 4 in the data-type argument and raise `TypeError`. `.size` counts the entries.

# %%
import numpy as np

weights = np.zeros((6, 4))
biases = np.zeros(6)
print("weights:", weights.size, " biases:", biases.size, " total:", weights.size + biases.size)
print("by plain arithmetic:", 6 * 4 + 6)
print("the grouping slip would give:", 6 * (4 + 6))
