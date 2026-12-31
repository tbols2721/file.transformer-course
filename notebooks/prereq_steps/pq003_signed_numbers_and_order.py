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
# # Prereq 003 workbench: signed numbers and operation order
#
# Companion to [lesson 003, Signed numbers and operation order](../../prereq/lessons/01_foundations/003_signed_numbers_and_order.md). The lesson explains; this notebook is the bench where you change the numbers and watch what happens. It follows the lesson's order: the number line, addition as movement, subtraction, the sign of a product, absolute value and error, operation order, floor division, and net change against total distance.
#
# **What you can change.** Every value you are meant to edit is marked `# <- edit me`:
# - the three points placed on the number line
# - the start and the move of a walk, and the list of sums drawn as arrows
# - the two numbers of a subtraction
# - the first factor of the product pattern and the size of the sign table
# - the two points of a distance, and the lists of predictions and measurements
# - the expressions whose values and last-operation names Python prints; the full printed trees and drawn expression trees use fixed examples
# - the dividend and the divisor of a floor division
# - the sensor's start and its list of changes
# - the list of updates in the last plot
#
# **Edit ranges.** Use the integer and list-size ranges beside the plotting inputs. Each endpoint is included. These small ranges keep the labels readable; they are not limits on signed arithmetic.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell (Shift+Enter). After the cell, **What to notice** says what the output means.
#
# **Run time:** a few seconds. Nothing is written to disk. The notebook uses the standard library, NumPy and Matplotlib only.

# %% [markdown]
# ## Step 0: imports, and the lesson's figure script
#
# **What the cell does.** It imports NumPy and Matplotlib, then loads the lesson's figure script `code/prereq_steps/figures/f003.py` by its path, under the name `f003`. Each function in that script draws one of the lesson's pictures from numbers you pass in.
#
# **Say it aloud.** "Import numpy as n p. Load the file f003 as a module."
#
# **Predict first.** The loop prints the names of the lesson's image files. How many pictures does the lesson have?

# %%
import ast
import importlib.util
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f003.py"
spec = importlib.util.spec_from_file_location("f003", script)
f003 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f003)
print(len(f003.FIGURES), "figure functions:")
for name in f003.FIGURES:
    print("  ", name)

# %% [markdown]
# **What to notice.** Eight pictures. The cell printed file names only; no file was written. From here on, `f003.fig_...(...)` returns a figure and `plt.show()` displays it.

# %% [markdown]
# ## Step 1: order on the number line, and magnitude
#
# **What the cell does.** It takes three integers, sorts them by value, sorts them again by magnitude (`key=abs` tells `sorted` to compare absolute values), prints each number's additive inverse, and draws the number line. In its labels, `|x|` means the absolute value of `x`, its distance from zero.
#
# **Say it aloud.** "Negative seven is less than negative two: it lies farther left. The absolute value of negative seven is greater than the absolute value of negative two: it lies farther from zero."
#
# **Predict first.** For `-7`, `-2`, `3`: write the order by value and the order by magnitude. Are they the same order?

# %%
a, b, c = -7, -2, 3          # <- edit me (keep each between -8 and 8 so the picture fits)

values = [a, b, c]
print("by value:    ", sorted(values))
print("by magnitude:", sorted(values, key=abs))
print(a, "<", b, "is", a < b, "| abs:", abs(a), ">", abs(b), "is", abs(a) > abs(b))
for v in values:
    print(v, "has additive inverse", -v, "; sum:", v + (-v))

fig = f003.fig_number_line_order(a, b, c)
plt.show()

# %% [markdown]
# **What to notice.** The two orders differ. Position (the marks) decides "less than"; arrow length decides "larger magnitude". Change `a` to `7` and `b` to `2`, leaving `c` at `3`, and run again. All three inputs are now positive, so the two orders agree. Then try `a = -7`, `b = -2`, `c = 7`: the magnitudes of `-7` and `7` tie, so the magnitude label uses `=` between them. Equal positions also use `=` in the signed-order label.

# %% [markdown]
# ## Step 2: addition as a walk
#
# **What the cell does.** It starts at `start`, takes `abs(move)` unit steps in the direction of the sign of `move`, and prints every position. Then it compares the walked result with Python's `start + move`.
#
# **Say it aloud.** "Three plus negative five: start at three, move five to the left."
#
# **Predict first.** Write the positions the walk passes through, and the final position.

# %%
start = 3        # <- edit me
move = -5        # <- edit me

position = start
print("start at", position)
step = 1 if move > 0 else -1
for count in range(abs(move)):
    position = position + step
    print("step", count + 1, "-> now at", position)
print("walked result:", position, "| Python's own sum:", start + move)

# %% [markdown]
# **What to notice.** The walk crossed zero, so the sign of the result differs from the sign of the start. `step = 1 if move > 0 else -1` is the one-line form of the lesson's four-line `if`/`else`: "step is one if move is greater than zero, otherwise negative one". Try `start = -8`, `move = 3` (the walk stops before zero) and `start = -3`, `move = 3` (it stops at zero).

# %% [markdown]
# ## Step 3: the same sums as arrows
#
# **What the cell does.** It draws one number line per sum in `cases`. Each pair is `(start, move)`.
#
# **Say it aloud.** "The arrow's direction is the sign of the number added; its length is the magnitude."
#
# **Predict first.** For each pair of nonzero numbers, say "same signs" or "different signs", predict the sign of the sum, then its size. If a number is zero, use the rule that adding zero changes nothing.

# %%
cases = [(3, -5), (-8, 3), (-3, 3)]        # <- edit me: 1 to 4 (start, move) integer pairs; each integer from -8 to 8

for s, m in cases:
    print(s, "+", f"({m})" if m < 0 else m, "=", s + m)
fig = f003.fig_addition_as_movement(cases)
plt.show()

# %% [markdown]
# **What to notice.** Same signs: the arrow points away from zero and the magnitudes add. Different signs: the arrow points back toward zero (and may cross it), and the magnitudes subtract. Add the pair `(-4, -6)` to the list and run again. Then replace the list with `[(3, 0)]`: adding zero leaves start and finish at the same point.

# %% [markdown]
# ## Step 4: subtraction adds the inverse
#
# **What the cell does.** It computes `a - b` and `a + (-b)` for your two numbers, tests the rule on every pair from `-20` to `20`, and draws adding `b` beside subtracting `b`.
#
# **Say it aloud.** "a minus b equals a plus negative b. Four minus negative three equals four plus three."
#
# **Predict first.** `4 - (-3)` is what? In the picture, which way does the second arrow point?

# %%
a = 4         # <- edit me: an integer from -8 to 8, for this picture
b = -3        # <- edit me: an integer from -8 to 8; try 0 too

print(a, "- (", b, ") =", a - b)
print(a, "+ (", -b, ") =", a + (-b))
mismatches = sum(1 for x in range(-20, 21) for y in range(-20, 21) if x - y != x + (-y))
print("pairs tested:", 41 * 41, "| mismatches:", mismatches)
fig = f003.fig_subtraction_as_adding_the_inverse(a, b)
plt.show()

# %% [markdown]
# **What to notice.** For nonzero `b`, the two arrows have the same length and opposite directions: subtracting a number uses that number's arrow turned round. With `b = 0`, both operations stay at `a`; zero has no direction. Zero mismatches on 1681 pairs is evidence; the lesson's six-step argument is the proof.

# %% [markdown]
# ## Step 5: the sign of a product
#
# **What the cell does.** It holds the first factor fixed and lowers the second factor from `n` to `-n`, printing each product and how much it changed from the row above. Then it draws the whole multiplication table.
#
# **Say it aloud.** "Negative two times negative three equals six: the product that keeps the step between rows the same."
#
# **Predict first.** With first factor `-2`, by how much does the product change each time the second factor drops by one? Does that change when the second factor passes zero?

# %%
first = -2        # <- edit me
n = 3             # <- edit me: an integer from 2 to 5; the table runs from -n to n

previous = None
for second in range(n, -n - 1, -1):
    product = first * second
    change = "" if previous is None else f"| change from the row above: {product - previous}"
    print(f"({first}) x {second} = {product}", change)
    previous = product

left = first * (n + (-n))
print("distributive check:", first * n, "+", first * (-n), "=", first * n + first * (-n), "| and", first, "x 0 =", left)
fig = f003.fig_sign_table(n)
plt.show()

# %% [markdown]
# **What to notice.** The change is the same in every row: it equals `-first`. Above zero that is the familiar meaning of multiplication; below zero it is what forces a negative times a negative to be positive. The "distributive check" line is the lesson's proof with your numbers: the two products must cancel, because together they equal `first x 0`. `range(n, -n - 1, -1)` counts downward: the third argument is the step.

# %% [markdown]
# ## Step 6: absolute value and distance
#
# **What the cell does.** It computes the distance between two points in both orders, shows the wrong formula `|a| - |b|` beside it, and draws the graph of `|x|` and the distance arrow.
#
# **Say it aloud.** "The distance between a and b is the absolute value of a minus b."
#
# **Predict first.** For `a = -2`, `b = 3`: the distance, and the value of `abs(a) - abs(b)`.

# %%
a = -2        # <- edit me: an integer from -6 to 6, for this picture
b = 3         # <- edit me: an integer from -6 to 6; equal points are allowed

print("abs(a - b) =", abs(a - b), "| abs(b - a) =", abs(b - a))
print("abs(a) - abs(b) =", abs(a) - abs(b), "  <- a different quantity; it can be negative")
fig = f003.fig_absolute_value(a, b)
plt.show()

# %% [markdown]
# **What to notice.** The distance is the same in both orders and is never negative. `abs(a) - abs(b)` compares the two distances from zero; it is not a general formula for the distance between the points. Set `a = 2`, `b = 3` and the two formulas happen to agree in size; set `a = -2` and they do not. A formula that works for one input is not thereby correct.

# %% [markdown]
# ## Step 7: signed, absolute and squared errors with NumPy
#
# **What the cell does.** It subtracts an array of measurements from an array of predictions, place by place, then takes absolute values and squares, and sums each.
#
# **Say it aloud.** "Error equals predicted minus measured. A negative error means the prediction was too low."
#
# **Predict first.** For the first pair (8 against 11): the signed error, the absolute error, the squared error. Then: will the sum of signed errors be larger or smaller in magnitude than the sum of absolute errors?

# %%
predicted = np.array([8, 12, 5, 9])        # <- edit me
measured = np.array([11, 10, 5, 13])       # <- edit me (same length)

error = predicted - measured
print("signed:  ", error, "sum", error.sum())
print("absolute:", np.abs(error), "sum", np.abs(error).sum())
print("squared: ", error ** 2, "sum", (error ** 2).sum())

# %% [markdown]
# **What to notice.** The signed errors partly cancel; the absolute errors cannot. The squared errors grow faster than the absolute ones: the miss of 4 contributes 16. Change `measured` to `[3, 17, 0, 14]`: the signed sum becomes 0 while every prediction misses by 5. That cancellation describes these four observations; it does not establish zero mean signed error on other cases.

# %% [markdown]
# ## Step 8: operation order, and the tree Python builds
#
# **What the cell does.** For each editable expression it prints the value (`eval` runs a string as a Python expression) and the name of the last operation. After the list, `ast.dump` prints full trees for the two fixed examples `-3 ** 2` and `(-3) ** 2`. The picture draws four fixed examples from the lesson; editing the list does not change these printed or drawn trees.
#
# **Say it aloud.** "`-3 ** 2`: the negative of, three to the power two. `(-3) ** 2`: the square of negative three."
#
# **Predict first.** The value of each expression, and for each one the operation done last.

# %%
expressions = [                      # <- edit me: any arithmetic expressions, as text
    "2 + 3 * 4",
    "(2 + 3) * 4",
    "-3 ** 2",
    "(-3) ** 2",
    "18 / 3 * 2",
    "2 ** 3 ** 2",
    "-2 ** 4 + (-2) ** 4 - 3 * (-5 + 2)",
]

for text in expressions:
    tree = ast.parse(text, mode="eval").body
    last = type(tree.op).__name__ if hasattr(tree, "op") else type(tree).__name__
    print(f"{text:38} = {eval(text)!s:6} | last operation: {last}")
print()
print(ast.dump(ast.parse("-3 ** 2", mode="eval").body))
print(ast.dump(ast.parse("(-3) ** 2", mode="eval").body))

fig = f003.fig_expression_trees()
plt.show()

# %% [markdown]
# **What to notice.** `USub` is the negative sign, `Pow` is the power, `Mult`, `Div`, `Add`, `Sub` are the four arithmetic operations. For `-3 ** 2` the last operation is `USub`; for `(-3) ** 2` it is `Pow`. For `18 / 3 * 2` the last operation is `Mult`: the division on the left was done first. For `2 ** 3 ** 2` the value is 512: a chain of powers groups from the right. The last expression is Problem 2 of the lesson's extra practice; its value is 9.

# %% [markdown]
# ## Step 9: floor division with a negative dividend
#
# **What the cell does.** It computes the quotient and remainder with `//` and `%`, rebuilds the dividend, and compares the floor with truncation. Then it draws the number line and the staircase.
#
# **Say it aloud.** "Negative seven floor-divided by three is negative three, with remainder two, because negative seven equals three times negative three, plus two."
#
# **Predict first.** `-7 // 3`, `-7 % 3`, and `int(-7 / 3)`.

# %%
dividend = -7        # <- edit me (an integer from -9 to 9, for this picture)
divisor = 3          # <- edit me (an integer from 1 to 9, for this picture)

q = dividend // divisor
r = dividend % divisor
print(f"{dividend} // {divisor} = {q}    {dividend} % {divisor} = {r}")
print(f"identity: {divisor} x ({q}) + {r} = {divisor * q + r}")
print("floor:", math.floor(dividend / divisor), "| truncation:", math.trunc(dividend / divisor),
      "| int(a / b):", int(dividend / divisor))
print("divmod:", divmod(dividend, divisor), "| math.fmod:", math.fmod(dividend, divisor),
      "| np.remainder:", np.remainder(dividend, divisor), "| np.fmod:", np.fmod(dividend, divisor))
fig = f003.fig_floor_division(dividend, divisor)
plt.show()

# %% [markdown]
# **What to notice.** Floor goes left; truncation goes toward zero. For an exact quotient, floor and truncation differ when it is negative and not an integer. The cell first computes a float with `/`; its rounding preserves those results for these small inputs. With large inputs it can cross an integer boundary, so use integer `//` and `%` for exact integer work (see the lesson investigation). The remainder from `%` is in the range `0` to `divisor - 1`; `math.fmod` and `np.fmod` follow the other convention and return a negative remainder here. Try `dividend = -6` (exact division: all methods agree) and `dividend = 7`.

# %% [markdown]
# ## Step 10: net change against total distance
#
# **What the cell does.** It applies a list of signed changes to a starting reading, keeping a running reading and a running distance.
#
# **Say it aloud.** "Net change keeps the signs. Total distance adds the magnitudes."
#
# **Predict first.** For start 10 and changes -4, +7, -2: the final reading, the net change, the total distance.

# %%
start = 10                 # <- edit me: an integer from -10 to 10
changes = [-4, 7, -2]      # <- edit me: 1 to 4 integers, each from -10 to 10; zeros are allowed

reading = start
distance = 0
for change in changes:
    reading = reading + change
    distance = distance + abs(change)
    print("change", change, "-> reading", reading, "| distance so far", distance)
net = sum(changes)
print("final:", reading, "| net change:", net, "| total distance:", distance, "| abs(net) <= distance:", abs(net) <= distance)
fig = f003.fig_net_change_vs_total(start, tuple(changes))
plt.show()

# %% [markdown]
# **What to notice.** The final reading is `start + net`. The total distance is never less than `abs(net)`: a rightward unit paired with a leftward unit contributes two to distance and zero to net change. Equality holds exactly when all nonzero changes have the same direction, including the all-zero case. Reorder the changes (`[7, -4, -2]`): the three summary numbers stay the same and only the path changes.

# %% [markdown]
# ## Step 11: a plot of your own: an oscillating quantity
#
# **What the cell does.** It takes a list of updates, computes the running position (signed sum so far) and the running distance (sum of magnitudes so far), and plots both against the step number.
#
# **Say it aloud.** "The position can return to where it began while the distance keeps growing."
#
# **Predict first.** For updates that alternate `+5, -5, +5, -5, ...`: sketch both curves.

# %%
updates = [5, -5, 5, -5, 5, -5, 4, -3, 2, -1]        # <- edit me: 1 to 12 integers, each from -10 to 10

position = np.cumsum(updates)                 # running signed sum
travelled = np.cumsum(np.abs(updates))        # running sum of magnitudes
steps = np.arange(1, len(updates) + 1)

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(steps, position, "o-", color="#0072B2", label="position (signed sum so far)")
ax.plot(steps, travelled, "s--", color="#D55E00", label="distance travelled (sum of magnitudes so far)")
ax.axhline(0, color="black", lw=0.8)
ax.set_xlabel("step number")
ax.set_ylabel("units")
ax.set_xticks(steps)
ax.set_title("Net position against total distance for a list of signed updates")
ax.grid(alpha=0.3)
ax.legend()
plt.show()
print("net change:", int(position[-1]), "| total distance:", int(travelled[-1]))

# %% [markdown]
# **What to notice.** `np.cumsum` returns the running sums of an array. For the supplied updates, the solid line swings around a small value while the dashed line climbs at every step. A zero update leaves both running sums unchanged. A report of net change alone hides the distance travelled. These supplied updates establish reversals, but without a loss function they do not establish that a learning rate is too high or tell us how the loss changes. Replace the list with `[3, 3, 3, 3]`: when every update is nonnegative (zero or positive), the two curves coincide. With `[-3, -3, -3, -3]`, every update is nonpositive (zero or negative), so `position = -travelled`: the curves are reflections across zero. No reversal is needed for those curves to differ. A list of only zeros keeps both curves at zero.

# %% [markdown]
# ## Try it 1: two orders
#
# For the list `[5, -12, 0, -1, 8, -8]`, write on paper: (a) the list sorted by value; (b) the greatest value; (c) the item with the greatest magnitude; (d) which two items are additive inverses of each other. Then run the answer cell.

# %%
items = [5, -12, 0, -1, 8, -8]
print("(a) sorted by value:", sorted(items))
print("(b) greatest value:", max(items))
print("(c) greatest magnitude:", max(items, key=abs))
pairs = [(x, y) for x in items for y in items if x < y and x + y == 0]
print("(d) additive inverse pairs:", pairs)

# %% [markdown]
# **Worked answer.** (a) Negative numbers first, the one with the larger magnitude farther left: `-12, -8, -1`; then `0`; then `5, 8`. (b) The rightmost point, `8`. (c) `-12`: twelve steps from zero, more than any other. Note that (b) and (c) are different items. (d) `8` and `-8`: their sum is zero.

# %% [markdown]
# ## Try it 2: one operation per line
#
# Evaluate `7 - 2 × (1 - 4)^2 + 12 / 4 × 3` on paper, one operation per line, naming the rule for each step. Then run the answer cell, which does the same with one name per intermediate value.

# %%
inner = 1 - 4                 # parentheses
squared = inner ** 2          # power
doubled = 2 * squared         # multiplication, leftmost
quotient = 12 / 4             # division
tripled = quotient * 3        # multiplication
result = 7 - doubled + tripled    # subtraction, then addition, left to right
print(inner, squared, doubled, quotient, tripled, result)
print("in one line:", 7 - 2 * (1 - 4) ** 2 + 12 / 4 * 3)

# %% [markdown]
# **Worked answer.** `1 - 4 = -3`; `(-3)^2 = 9`; `2 × 9 = 18`; `12 / 4 = 3`; `3 × 3 = 9`; `7 - 18 = -11`; `-11 + 9 = -2`. The value is `-2` (Python stores the result as a float because `/` returned a float; here that value prints as `-2.0`).

# %% [markdown]
# ## Try it 3: floor, remainder and the box count
#
# On paper: (a) `-23 // 5` and `-23 % 5`, using the two multiples of 5 that enclose `-23`; (b) the number of boxes of size 12 needed to hold 134 records, using `-(-n // b)`; (c) `-1 % 86400`. For (c), one minute has 60 seconds, one hour has 60 minutes (`60 × 60 = 3600` seconds), and this day has 24 hours (`24 × 3600 = 86400` seconds). Write the time as `hours:minutes:seconds` on a 24-hour clock, with hour `00` at midnight through hour `23`.

# %%
print("(a)", -23 // 5, -23 % 5, "| check:", 5 * (-23 // 5) + (-23 % 5))
print("(b) full boxes:", 134 // 12, "| left over:", 134 % 12, "| boxes needed:", -(-134 // 12))
print("(c)", -1 % 86400, "->", divmod(86399, 3600), "hours and seconds;", divmod(3599, 60), "minutes and seconds")

# %% [markdown]
# **Worked answer.** (a) `-25 < -23 < -20`, so the exact quotient is between `-5` and `-4`; the floor is `-5`; the remainder is `-23 - (-25) = 2`. (b) The box rule assumes integer `n ≥ 0` and integer `b > 0`. Eleven full boxes hold 132 records and leave 2, so 12 boxes are needed. Since `-144 < -134 < -132`, dividing by positive 12 gives `-12 < -134/12 < -11`. Thus `-134 // 12` is `-12`, and negating gives 12. (c) The floor of the quotient is `-1`, the remainder is `-1 + 86400 = 86399`, the last second of a day: 23:59:59.

# %% [markdown]
# ## Try it 4: three error summaries
#
# Predictions `[4, -1, 7, 0]`, measurements `[6, -4, 7, 3]`. On paper, with error = predicted − measured: the four signed errors, their sum, the sum of absolute errors and the sum of squared errors.

# %%
predicted = np.array([4, -1, 7, 0])
measured = np.array([6, -4, 7, 3])
error = predicted - measured
print("signed:", error, "| sum:", error.sum())
print("absolute sum:", np.abs(error).sum(), "| squared sum:", (error ** 2).sum())

# %% [markdown]
# **Worked answer.** `4 - 6 = -2`; `-1 - (-4) = -1 + 4 = 3`; `7 - 7 = 0`; `0 - 3 = -3`. Signed sum: `-2 + 3 + 0 - 3 = -2`. Absolute sum: `2 + 3 + 0 + 3 = 8`. Squared sum: `4 + 9 + 0 + 9 = 22`. The second error is the one to check twice: subtracting `-4` adds 4.

# %% [markdown]
# ## Try it 5: three gradient steps
#
# A weight starts at 10, the learning rate is 2, and the gradients are `-3`, `4`, `-1`. Each step does *new weight = old weight − learning rate × gradient*. On paper: the weight after each step, the net change and the total distance moved.

# %%
weight = 10
learning_rate = 2
net = 0
distance = 0
for g in [-3, 4, -1]:
    change = -learning_rate * g
    weight = weight + change
    net = net + change
    distance = distance + abs(change)
    print("gradient", g, "| change", change, "| weight", weight)
print("net change:", net, "| total distance:", distance)

# %% [markdown]
# **Worked answer.** `10 - 2 × (-3) = 10 + 6 = 16`; `16 - 2 × 4 = 8`; `8 - 2 × (-1) = 8 + 2 = 10`. Signed changes `+6, -8, +2`: net `0`, total distance `16`. A negative gradient raised the weight, because subtracting a negative number adds. The weight ended where it started after moving sixteen units: the net change alone would say "nothing happened".
#
# **Where next.** Return to the [lesson](../../prereq/lessons/01_foundations/003_signed_numbers_and_order.md) for the checkpoint, then go on to lesson 004 (fractions).
