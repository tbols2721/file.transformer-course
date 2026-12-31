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
# # Workbench for prereq lesson 007: expressions, equations and inequalities
#
# Companion to [lesson 007](../../prereq/lessons/01_foundations/007_expressions_equations_and_inequalities.md). It follows the lesson's order. Read a section of the lesson first, then come here and change numbers.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means. Every value you can change is marked `# <- edit me`. After changing one, run that cell and the cells below it again.
#
# **What you can change:** the input of an expression; the three numbers of a linear equation `a x + b = c`; the three numbers of a linear inequality `a x + b <= c` (drawn on a number line); the setup cost, cost per record and budget of the worked example.
#
# **Run time:** a few seconds. The figures stay in a temporary folder so that you can rerun cells. Python normally removes that folder when the kernel shuts down. Nothing else is written.

# %% [markdown]
# ## Step 0: load the tools and draw the lesson's figures
#
# This cell imports exact fractions, NumPy, SymPy and Matplotlib. Then it loads the lesson's figure script `code/prereq_steps/figures/f007.py` by its path and asks it to draw all five figures into a temporary folder.
#
# **Say it aloud:** "from the fractions module import Fraction"; "import numpy as np".
#
# **Predict first:** the figure script returns a list with one entry per figure. How many entries?

# %%
import importlib.util
import tempfile
from fractions import Fraction
from math import floor
from pathlib import Path

import numpy as np
import sympy as sp
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f007.py"
spec = importlib.util.spec_from_file_location("f007", script)
f007 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f007)

figure_folder = tempfile.TemporaryDirectory(prefix="pq007_")
figures = {p.name: p for p in f007.make(Path(figure_folder.name))}
print(len(figures), "figures drawn:")
for name in figures:
    print("  ", name)

# %%
# %matplotlib inline
import matplotlib.pyplot as plt

# %% [markdown]
# **What to notice.** Five figure names, each beginning with the lesson number 007. The second cell switches Matplotlib to drawing inside the notebook (the figure script itself draws to files).

# %% [markdown]
# ## Step 1: an expression has one value for each input
#
# The cell evaluates `3x + 2` at one input that you choose, and then at a list of inputs.
#
# **Say it aloud:** "evaluate three x plus two at x equal to four": multiply x by three, then add two.
#
# **Predict first:** the value at `x = 4`, at `x = -5` and at `x = 1/3`.

# %%
x = 4                                      # <- edit me
print("3x + 2 at x =", x, "is", 3 * x + 2)

for x in [-5, 0, 1, 4, Fraction(1, 3)]:    # <- edit me: add inputs
    print("x =", x, "gives", 3 * x + 2)

# %% [markdown]
# **What to notice.** 14, then -13, 2, 5, 14 and 3. At `x = 0` only the constant 2 is left. From `x = 0` to `x = 1` the value rises by 3, the coefficient. Python needs `3 * x`; `3x` is a syntax error.

# %% [markdown]
# ## Step 2: the domain of `1/x`
#
# The cell tries to evaluate `1/x` at several inputs and reports the one that is not allowed.
#
# **Say it aloud:** "one divided by the nonzero number x".
#
# **Predict first:** which input in the list fails, and what Python calls the failure.

# %%
for x in [2, -4, Fraction(1, 3), 0]:       # <- edit me
    try:
        print("1/x at x =", x, "is", Fraction(1) / x)
    except ZeroDivisionError:
        print("1/x at x =", x, "is undefined (ZeroDivisionError)")

# %% [markdown]
# **What to notice.** Every input works except 0. The domain of `1/x` is every real number except zero, and Python enforces it.

# %% [markdown]
# ## Step 3: a table as a picture of an equation
#
# The cell shows the lesson's first figure: the value of `3x + 2` for each x from -2 to 6, beside the constant 11.
#
# **Say it aloud:** "three x plus two equals eleven: which x makes the two sides equal?"
#
# **Predict first:** in which column do the two lower rows match?

# %%
display(Image(filename=str(figures["007_substitution_table.png"])))

# %% [markdown]
# **What to notice.** Only the column `x = 3` has 11 in both lower rows. The middle row rises by 3 per column and never returns, so no other column can match.

# %% [markdown]
# ## Step 4: like terms, and a false identity that passes two tests
#
# The cell compares `x + x^2` with `2x^2` at every integer in a range and lists where they agree. For this short search, use integers with `-100 <= low <= high <= 100`; both endpoints are tested. The printed list describes only that chosen range. Then SymPy expands the difference of two expressions; a difference of `0` means the two are identical.
# `[x for x in range(low, high + 1) if ...]` is a **list comprehension**: it builds a list by keeping each x that passes the test, like a loop with `append`.
# The assignment `s = sp.symbols("x")` gives the Python name `s` a value: a SymPy `Symbol` object representing the unspecified mathematical number x. Building an expression with that object does not choose a numerical value for x.
#
# **Say it aloud:** "x plus x squared" and "two x squared": a strip plus a square, against two squares.
#
# **Predict first:** at which integers do `x + x^2` and `2x^2` agree?

# %%
low, high = -10, 10                        # <- edit me
if not (isinstance(low, int) and isinstance(high, int)) or not (-100 <= low <= high <= 100):
    raise ValueError("Use integers with -100 <= low <= high <= 100.")
agree = [x for x in range(low, high + 1) if x + x ** 2 == 2 * x ** 2]
print("x + x^2 and 2x^2 agree at:", agree)

s = sp.symbols("x")
print("x + x^2 - 2x^2 expands to:", sp.expand(s + s ** 2 - 2 * s ** 2))
print("3(2x + 3) - (6x + 9) expands to:", sp.expand(3 * (2 * s + 3) - (6 * s + 9)))
print("-(x + 3) expands to:", sp.expand(-(s + 3)))

# %% [markdown]
# **What to notice.** With the default range, the false identity holds at 0 and 1 and nowhere else in the range. A changed range can omit either or both; an empty result says that no tested input passed. Testing only 0 and 1 would "confirm" it. The second difference expands to `0`: that is a derivation for every x, which no list of substitutions can give. `isinstance(value, int)` checks for an integer; the guard stops with a message if an endpoint is outside this cell's permitted range.

# %%
display(Image(filename=str(figures["007_area_distribution.png"])))

# %% [markdown]
# **What to notice.** Left: one rectangle of height 3 and width `2x + 3`, counted as a whole and as two parts, gives `3(2x + 3) = 6x + 9`. Right: a strip of area x and a square of area x squared are different shapes, so `x + x^2` does not combine.

# %% [markdown]
# ## Step 5: solve `a x + b = c` and watch each step keep or destroy the truth
#
# A linear equation in one variable uses constant multiples of that variable and constants, joined by addition or subtraction. After expanding parentheses and collecting terms, the equations here have the form `a x + b = c`, with fixed a, b and c. For example, `3x + 2 = 11` is linear; `x^2 = x` has a squared term and is not linear. We also handle the cases where the x terms cancel and a is zero.
#
# Use integers or `Fraction` objects for a, b and c. For the second trial input, use an integer or `Fraction` between -100 and 100, inclusive, to keep this experiment's trial values small. `Fraction(1, 2)` is an exact half. Floats such as `0.3` are outside this exact-arithmetic experiment: the two-argument `Fraction` call rejects float coefficients, and mixing float trials with exact fractions can change an equality through rounding.
#
# The cell takes a linear equation with numbers that you choose and reports its solution set (one solution, every x, or no x). Then, for two trial inputs, it applies "subtract b" and "divide by a" to both sides and prints whether the sides are equal after each step.
#
# **Say it aloud:** "subtract b from both sides; divide both sides by the nonzero number a".
#
# **Predict first:** for `a, b, c = 3, 2, 11`, the solution, and whether the sides are equal after each step for the trial input 5.

# %%
a, b, c = 3, 2, 11                         # <- edit me (try a = 0 with b = c, and a = 0 with b != c)

if a != 0:
    solution = Fraction(c - b, a)
    print("one solution: x =", solution)
elif b == c:
    solution = None
    print("every real x is a solution")
else:
    solution = None
    print("no solution")

if a != 0:
    for trial in [solution, Fraction(5)]:  # <- edit me: change the second trial input
        trial = Fraction(trial)
        left, right = a * trial + b, Fraction(c)
        print("trial x =", trial)
        print("   start:      ", left, "and", right, "| equal:", left == right)
        left, right = left - b, right - b
        print("   subtract b: ", left, "and", right, "| equal:", left == right)
        left, right = left / a, right / a
        print("   divide by a:", left, "and", right, "| equal:", left == right)
        left, right = left * 0, right * 0
        print("   times zero: ", left, "and", right, "| equal:", left == right)

# %% [markdown]
# **What to notice.** `trial = Fraction(trial)` stores each permitted trial as an exact fraction before doing arithmetic. This also keeps division exact when you enter an integer trial. For the solution, the sides are equal at every step. For a non-solution they are unequal after each reversible step: true stays true and false stays false. Multiplying by zero makes both trials print `equal: True`; the information is gone. `elif` means "else, if": it is tested only when the `if` above it was false.

# %% [markdown]
# ## Step 6: a candidate that is not allowed
#
# The cell evaluates `(x^2 - 1)/(x - 1)` and `x + 1` at inputs near 1 and at 1, then asks SymPy to solve the original equation and the cancelled one.
#
# **Say it aloud:** "the quantity x squared minus one, divided by the quantity x minus one; for x not equal to one it equals x plus one".
#
# **Predict first:** what SymPy returns for the original equation `(x^2 - 1)/(x - 1) = 2`, and for `x + 1 = 2`.

# %%
for x in [Fraction(9, 10), Fraction(99, 100), Fraction(1), Fraction(101, 100)]:   # <- edit me
    try:
        original = (x ** 2 - 1) / (x - 1)
    except ZeroDivisionError:
        original = "undefined"
    print("x =", x, "| original:", original, "| x + 1:", x + 1)

fraction = (s ** 2 - 1) / (s - 1)
print("cancelled form:", sp.cancel(fraction))
print("solutions of the cancelled equation:", sp.solve(sp.Eq(sp.cancel(fraction), 2), s))
print("solutions of the original equation: ", sp.solve(sp.Eq(fraction, 2), s))

# %% [markdown]
# **What to notice.** The two expressions agree everywhere except at 1, where the original is undefined. The cancelled equation offers `[1]`; the original has `[]`, no solution. The restriction `x != 1` must be carried by you: `sp.cancel` does not print it.

# %% [markdown]
# ## Step 7: inequalities and the reversal
#
# The cell first shows that negating both sides of `2 < 5` needs the symbol turned round. Then it tests `-3x >= 12` and the solved form `x <= -4` on an array of inputs with NumPy.
# Change only the two numbers in `np.arange(start, stop)`: use integers with `-100 <= start < stop <= 100`. Start is included and stop is excluded. Keep the two-argument form; its spacing is 1. These bounds keep the printed array short and the integer arithmetic within NumPy's range.
#
# **Say it aloud:** "negative three x is greater than or equal to twelve; divide by negative three and reverse: x is less than or equal to negative four".
#
# **Predict first:** which of the integers from -7 to 0 satisfy `-3x >= 12`?

# %%
print("2 < 5:", 2 < 5, "| -2 < -5:", -2 < -5, "| -2 > -5:", -2 > -5)

xs = np.arange(-7, 1)                      # <- edit me
holds = -3 * xs >= 12
print("inputs:        ", xs)
print("-3x:           ", -3 * xs)
print("-3x >= 12:     ", holds)
print("inputs kept:   ", xs[holds])
print("same as x <= -4 at every input:", bool(np.array_equal(holds, xs <= -4)))

# %% [markdown]
# **What to notice.** Keeping the symbol after negating gives a false statement (`-2 < -5` is `False`). With the default range, the inputs kept are -7, -6, -5 and -4: the boundary -4 is included because the inequality is non-strict. A changed range tests only its own inputs; it need not include the boundary.

# %%
display(Image(filename=str(figures["007_inequality_number_lines.png"])))

# %% [markdown]
# **What to notice.** Open circle: boundary excluded. Filled circle: boundary included. Bottom line: multiplying by -1 mirrors the points through 0, so the square and the triangle swap order.

# %% [markdown]
# ## Step 8: draw the solution set of your own inequality
#
# Use integers or `Fraction` objects for a, b and c, as in Step 5.
#
# The cell solves `a x + b <= c` for numbers that you choose, handling the three cases (a positive, a negative, a zero), and draws the solution set on a number line. Integers that satisfy the ORIGINAL inequality are drawn as filled circles and those that do not as crosses, so the drawing checks the algebra.
# When a is nonzero, the view follows the boundary, and the arrow reaches the edge on the solution side. Its arrowhead means that solutions continue beyond the view. With a = 0 there is no boundary; the title and all the test markers report either every x or no x.
#
# **Say it aloud:** "a x plus b is less than or equal to c".
#
# **Predict first:** for `a, b, c = -3, 0, 12` the inequality is `-3x <= 12`. Predict the boundary and the direction of the arrow. Then change `a` to `3` and predict again.

# %%
a, b, c = -3, 0, 12                        # <- edit me
strict = False                             # <- edit me: True draws a x + b < c

fig, ax = plt.subplots(figsize=(10, 2.6))
if a != 0:
    boundary = Fraction(c - b, a)
    center = floor(boundary)
    lo, hi = center - 8, center + 9
else:
    lo, hi = -8, 8
ax.axhline(0, color="#555555", linewidth=1.2)
for t in range(lo, hi + 1):
    value = a * t + b
    ok = value < c if strict else value <= c
    ax.plot(t, 0, "o" if ok else "x", color="#0072B2" if ok else "#D55E00", markersize=9)
    ax.text(t, -0.5, str(t), ha="center", va="center")

if a != 0:
    direction = -1 if a > 0 else 1         # a > 0: solutions lie to the left of the boundary
    symbol = ("<" if strict else "<=") if a > 0 else (">" if strict else ">=")
    answer = "x " + symbol + " " + str(boundary)
    arrow_end = lo - 0.5 if direction == -1 else hi + 0.5
    ax.annotate("", xy=(arrow_end, 0.45), xytext=(float(boundary), 0.45),
                arrowprops={"arrowstyle": "->", "color": "#0072B2", "linewidth": 3})
    ax.plot(float(boundary), 0.45, "o", markersize=12, markeredgecolor="#0072B2", markeredgewidth=2.5,
            markerfacecolor="white" if strict else "#0072B2")
else:
    true_everywhere = (b < c) if strict else (b <= c)
    answer = "every x" if true_everywhere else "no x"
ax.set_xlim(lo - 0.8, hi + 0.8)
ax.set_ylim(-1.0, 1.1)
ax.axis("off")
ax.set_title(str(a) + "x + " + str(b) + (" < " if strict else " <= ") + str(c) + "   has the solution set:   " + answer
             + "\n(filled circle: the original inequality is true there; cross: false)")
plt.show()
print("solution set:", answer)

# %% [markdown]
# **What to notice.** With `a = -3` the answer is `x >= -4` and the arrow points right from -4: dividing by a negative number reversed the symbol `<=` to `>=`. With `a = 3` the answer is `x <= 4` and the arrow points left. For nonzero a, the filled test circles lie below the arrow's included part. With `strict = True`, the open endpoint excludes the boundary; a tested integer at that boundary is a cross. Change to `a, b, c = 1, 0, 20`: the view now includes the boundary 20. `floor(boundary)` chooses the integer at or below the boundary; the plotted integers extend eight below it and nine above it, so both sides remain visible.

# %% [markdown]
# ## Step 9: steps that add or remove solutions
#
# The cell searches a range of integers for the solutions of `x^2 = x`, then repeats the search after "dividing both sides by x". It also filters the candidates of `x^2 = 9` by the original equation `x = -3`.
#
# **Say it aloud:** "x squared equals x: x equals zero or x equals one".
#
# **Predict first:** the two lists for `x^2 = x`, before and after the division.

# %%
candidates = [x for x in range(-5, 6) if x ** 2 == 9]
print("x^2 = 9 offers", candidates, "| the original x = -3 keeps", [x for x in candidates if x == -3])

before = [x for x in range(-5, 6) if x ** 2 == x]
after = []
for x in range(-5, 6):
    try:
        if x ** 2 / x == x / x:
            after.append(x)
    except ZeroDivisionError:
        print("x =", x, "cannot be tested after the division")
print("x^2 = x before:", before, "| after dividing by x:", after)

# %%
display(Image(filename=str(figures["007_solution_sets.png"])))

# %% [markdown]
# **What to notice.** Squaring added the false candidate 3. Dividing by x lost the solution 0. In the figure a cross is a false candidate and a hollow circle is a lost or missing value.

# %% [markdown]
# ## Step 10: `=` assigns, `==` asks
#
# The cell is the lesson's calculator experiment with an input that you can change.
#
# **Say it aloud:** "assign five to x"; "is two times the quantity x plus three equal to five x minus nine?"
#
# **Predict first:** the three printed values for `x = 5`, then for `x = 6`.

# %%
x = 5                                      # <- edit me
print(2 * (x + 3))
print(5 * x - 9)
print(2 * (x + 3) == 5 * x - 9)

# %% [markdown]
# **What to notice.** 16, 16 and `True` at 5. At 6 the sides are 18 and 21 and the comparison is `False`. The run tests the input that you gave; the algebra in the lesson shows that 5 is the only solution.

# %% [markdown]
# ## Step 11: the worked example with your own numbers
#
# The cell lists the whole record counts that fit a time budget, for a setup cost and a cost per record that you choose, and draws a bar for each count.
# Use integers or exact `Fraction` values for these times. Setup and budget must be nonnegative; time per record must be positive. For half a second, use `Fraction(1, 2)`.
# Subtract setup from the budget and divide by the positive time per record. This gives the real upper bound on n. `floor` gives the largest integer at or below that bound: `floor(Fraction(19, 2))` is 9. The search includes that integer and one count above it. If setup alone exceeds the budget, no count fits; we still draw n = 0 to show why.
#
# **Say it aloud:** "six plus two n is at most twenty-six".
#
# **Predict first:** the largest allowed n, and how many counts are allowed (remember that 0 counts).

# %%
setup, per_record, budget = 6, 2, 26       # <- edit me (seconds, seconds per record, seconds)

if setup < 0 or budget < 0 or per_record <= 0:
    raise ValueError("Use nonnegative setup and budget, and positive per_record.")
largest = floor(Fraction(budget - setup, per_record))
counts = list(range(max(1, largest + 2)))
times = [setup + per_record * n for n in counts]
allowed = [n for n, t in zip(counts, times) if t <= budget]
print("allowed counts:", allowed)
print("how many:", len(allowed))

fig, ax = plt.subplots(figsize=(10, 4.2))
for n, t in zip(counts, times):
    ok = t <= budget
    ax.bar(n, t, color="#CFE3F3" if ok else "#F6D5C3", edgecolor="#0072B2" if ok else "#D55E00",
           hatch=None if ok else "//")
    ax.text(n, t + 0.4, str(t), ha="center", va="bottom", fontsize=9)
ax.axhline(budget, color="#555555", linestyle="--")
ax.set_xticks(counts)
ax.set_xlabel("n, number of records")
ax.set_ylabel("total time in seconds")
ax.set_title("plain bars are within the budget (dashed line); hatched bars are over it")
plt.show()

# %% [markdown]
# **What to notice.** With the lesson's numbers the allowed counts are 0 to 10: eleven values. The bar at 10 touches the dashed line: `26 <= 26` is true. `zip(counts, times)` pairs each count with its time. Change `budget` to 25 and the largest count drops to 9, because 9.5 records is not a count.
# With budget 40, the bound is `(40 - 6)/2 = 17`: all eighteen counts from 0 to 17 appear. With budget 5, even n = 0 costs 6 seconds, so the allowed list is empty. `max(1, largest + 2)` returns the larger of its two arguments. With one argument, `range(stop)` starts at 0 and excludes stop, so `largest + 2` includes one count above the bound. With budget 5, `largest = -1`, `largest + 2 = 1`, and `range(1)` tests only 0. With budget 0, `largest = -3`, so `max(1, -1)` still gives 1 and keeps the zero-count bar. The `if` and `raise` lines stop with an explanation if the time assumptions are violated.

# %% [markdown]
# ## Try it 1
#
# Solve `4x - 7 = 13` on paper (exercise 3 of the lesson). Then check your answer by substitution in Python.

# %%
# Worked answer. Add 7 to both sides: 4x = 20. Divide both sides by 4: x = 5.
x = 5
print("left side:", 4 * x - 7, "| right side:", 13, "| equal:", 4 * x - 7 == 13)

# %% [markdown]
# ## Try it 2
#
# Classify `0x + 4 = 4` and `0x + 4 = 5` (exercise 5). Then confirm with a search over the integers from -5 to 5.

# %%
# Worked answer. The first reduces to 4 = 4: true for every x. The second reduces to 4 = 5: true for no x.
print("0x + 4 = 4 holds at:", [x for x in range(-5, 6) if 0 * x + 4 == 4])
print("0x + 4 = 5 holds at:", [x for x in range(-5, 6) if 0 * x + 4 == 5])

# %% [markdown]
# ## Try it 3
#
# Solve `-2x + 3 < 11` on paper (exercise 6). Test the boundary, one value inside and one value outside.

# %%
# Worked answer. Subtract 3: -2x < 8. Divide by -2 and reverse: x > -4. The boundary -4 is excluded (strict).
for x in [-4, -3, -5]:
    print("x =", x, "| -2x + 3 =", -2 * x + 3, "| original true:", -2 * x + 3 < 11, "| x > -4:", x > -4)

# %% [markdown]
# ## Try it 4
#
# Find every real solution of `x^2 = 4x` without losing one (exercise 7). Then let SymPy solve it and compare.

# %%
# Worked answer. Subtract 4x: x^2 - 4x = 0. Factor: x(x - 4) = 0. Zero-product property: x = 0 or x = 4.
print("search over -10..10:", [x for x in range(-10, 11) if x ** 2 == 4 * x])
print("SymPy:", sp.solve(sp.Eq(s ** 2, 4 * s), s))

# %% [markdown]
# ## Try it 5
#
# Solve the checkpoint inequality `5 - 2x >= 13`, state whether the boundary is included, and test one valid and one invalid input.

# %%
# Worked answer. Subtract 5: -2x >= 8. Divide by -2 and reverse: x <= -4. The boundary is included (non-strict).
for x in [-4, -6, 0]:
    print("x =", x, "| 5 - 2x =", 5 - 2 * x, "| original true:", 5 - 2 * x >= 13, "| x <= -4:", x <= -4)

# %% [markdown]
# **What to notice in the five answers.** Each one checks the paper result against the ORIGINAL statement, not against a later line. In Try it 3 and 5 the boundary row shows the difference between strict (boundary false) and non-strict (boundary true).

# %%
print("Figures remain available until the kernel stops.")
