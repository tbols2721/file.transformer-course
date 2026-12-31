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
# # Prereq 031 workbench: values, names, and types
#
# Companion to [lesson 031](../../prereq/lessons/04_python/031_values_names_and_types.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper (for a trace, write the table), then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the lines of a small program to trace, values whose type you ask for, a dividend and a divisor, the value tested by a comparison, the operands of `and` and `or`, the decimal whose stored float you inspect, and the tolerances of a closeness test. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `from fractions import Fraction` loads the module and binds its `Fraction` tool directly, so later calls need no module prefix. The lesson's figures are drawn by `code/prereq_steps/figures/f031.py`; the cell loads that file by its path so the notebook draws the same pictures from your values.
#
# **Say it aloud:** "import math" binds the name `math` to the standard module of that name.
#
# **Predict first:** the lesson shows six figures. How many drawing functions will the cell list?

# %%
import importlib.util
import math
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f031.py"
spec = importlib.util.spec_from_file_location("f031", script)
f031 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f031)

TMP = Path(tempfile.mkdtemp(prefix="pq031_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


drawing = [name.strip("_") for name in dir(f031) if name.startswith("_") and not name.startswith("__")
           and name not in ("_blank", "_box", "_arrow", "_tree")]
print(sorted(drawing))

# %% [markdown]
# **What to notice.** Six drawing functions, one per figure of the lesson. `show(f031._floor_division, top=7, bottom=-7, divisor=3)` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: one assignment is two actions
#
# The cell runs the lesson's first program with a label line after each assignment, so the output is the trace table.
#
# **Say it aloud:** `x = x + 1` is "x gets x plus one": evaluate the right side with the x we have now, then make the name x refer to the result.
#
# **Predict first:** write the table (columns: line, x, y, printed) before you run. What is `y` after `x` has been rebound twice?

# %%
start = 3  # <- edit me
x = start
print("after x = start:      x is", x)
y = 2 * x + 1
print("after y = 2 * x + 1:  x is", x, "and y is", y)
x = x + 1
print("after x = x + 1:      x is", x, "and y is", y)
x = 10
print("after x = 10:         x is", x, "and y is", y)

# %% [markdown]
# **What to notice.** `y` was computed once, from the `x` of that moment, and no later line moved it. With `start = 3` it stays 7 while `x` goes 3, 4, 10. Change `start` to 0 and predict all four lines first.

# %% [markdown]
# ## Step 2: draw the names and objects for a program of your own
#
# The cell hands a list of assignment lines to the lesson's tracer and draws one panel per assignment, numbered by assignment rather than by the original program's line numbers: names on the left, objects on the right, an arrow for "refers to". The square brackets make a list (lesson 033); here it only holds your lines of program text.
#
# **Say it aloud:** "after assignment three, the arrow from x has moved; the arrow from y has not."
#
# **Predict first:** in the last panel, how many objects have no name referring to them?

# %%
program = [  # <- edit me: simple lines of the form  name = expression
    "x = 3",
    "y = 2 * x + 1",
    "x = x + 1",
    "x = 10",
]
for number, (line, names, objects) in enumerate(f031.trace_assignments(program), start=1):
    state = ", ".join(name + " -> " + repr(objects[index][0]) for name, index in names.items())
    print("after line", number, "(" + line + "):", state)
show(f031._names_and_objects, program=tuple(program))

# %% [markdown]
# **What to notice.** Two objects, `3` and `4`, end with no name: the program cannot reach them any more. Each panel differs from the one before by exactly one arrow. Try the program `a = 5`, `b = a`, `a = a * 2`: the line `b = a` adds an arrow to an existing object and creates no new box.

# %% [markdown]
# ## Step 3: two names, one object; then rebinding
#
# `is` asks whether two names refer to the very same object.
#
# **Say it aloud:** `b = a` is "b gets a": make b refer to the object a refers to now.
#
# **Predict first:** three lines of output. Is `a` changed by the line `b = b + 1`?

# %%
a = 1000  # <- edit me
b = a
print(a is b)
b = b + 1
print(a, b)
print(a is b)

# %% [markdown]
# **What to notice.** `True`, then two different numbers, then `False`. `b = b + 1` built a new object and moved `b`'s arrow to it. Nothing happened to `a` or to the object it refers to.

# %% [markdown]
# ## Step 4: ask a value for its type
#
# The cell prints a value, its type, and what `+` does with it.
#
# **Say it aloud:** `type("12")` is "type of the string one-two"; the answer is "class str".
#
# **Predict first:** the two values print the same way. What do the two `+` lines print?

# %%
number = 12  # <- edit me
text = "12"  # <- edit me
print(number, type(number))
print(text, type(text))
print(number + 3)
print(text + "3")
try:
    print(text + 3)
except TypeError as e:
    print("TypeError:", e)

# %% [markdown]
# **What to notice.** `12` and `12` look identical when printed, and their types differ. Integer `+` adds (15). String `+` joins (`123`). A string with a number is refused, and the message names both types.

# %% [markdown]
# ## Step 5: a conversion returns an object of the requested type, and does not validate
#
# **Say it aloud:** `int("12")` is "int of the string one-two": build an integer from this text.
#
# **Predict first:** what are `int(3.9)` and `int(-3.9)`? Which of the two contract checks does the count `True` pass?

# %%
raw = "-4"  # <- edit me
count = int(raw)
print(count, type(count), "raw is still", repr(raw))
print(int(3.9), int(-3.9))
print("exact type is int:", type(count) is int, "| not negative:", count >= 0)
flag = True
print(flag == 1, isinstance(flag, int), type(flag) is int)

# %% [markdown]
# **What to notice.** A conversion can return the input object or reuse an existing immutable object; it does not promise a fresh identity or a different type. Here the conversion succeeded and the value is still not a valid count: the type check passes and the range check fails. `int` cuts toward zero: `3` and `-3`. `True` equals one and is an instance of `int`; only the exact-type test `type(flag) is int` refuses it.

# %% [markdown]
# ## Step 6: three division operators, three questions
#
# The `for` line repeats the four indented lines once with `a` bound to each of your two values (lesson 032 teaches loops in full).
#
# **Say it aloud:** `a // b` is "a floor-divided by b": how many complete b's fit, rounding down. `a % b` is "a mod b": what is left over.
#
# **Predict first:** compute the quotient and remainder for both values of `a` by hand, with the reconstruction check, before you run.

# %%
a_top = 7      # <- edit me
a_bottom = -7  # <- edit me
b = 3          # <- edit me (keep it positive for the picture)
for a in (a_top, a_bottom):
    print(a, "/", b, "=", a / b)
    print(a, "//", b, "=", a // b, "  ", a, "%", b, "=", a % b)
    print("check:", b, "* (", a // b, ") +", a % b, "=", b * (a // b) + a % b)
    print("int(a / b) =", int(a / b))
show(f031._floor_division, top=a_top, bottom=a_bottom, divisor=b)

# %% [markdown]
# **What to notice.** With the built-in integers used here, `/` gives a float. With the positive `b` used in this picture, `b * (a // b)` lies at or to the left of `a`; `%` is the nonnegative distance. Floor and truncation of the exact quotient differ when it is negative and not an integer. But `int(a / b)` first rounds the division to a float: `(2**53 + 1) // 1` is `9007199254740993`, while `int((2**53 + 1) / 1)` is `9007199254740992`. Do not replace integer `//` with float division followed by conversion. With a negative divisor, the reconstructed multiple would lie at or to the right and the remainder would be nonpositive; the picture accepts positive divisors only. The check line always returns `a`.

# %% [markdown]
# ## Step 7: a plot you can change: quotient and remainder against the dividend
#
# The cell computes `a // b` and `a % b` for every integer `a` in a range and plots both. The line `[a // b for a in values]` builds a list by evaluating `a // b` once for each `a` (lesson 033 teaches this form).
#
# **Say it aloud:** "the quotient is a staircase; the remainder is a sawtooth."
#
# **Predict first:** how wide is each stair, and how tall is each tooth, when `b` is 3?

# %%
b = 3              # <- edit me (a positive whole number)
low, high = -9, 9  # <- edit me
values = list(range(low, high + 1))
quotients = [a // b for a in values]
remainders = [a % b for a in values]
fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
axes[0].step(values, quotients, where="post", color="#0072B2")
axes[0].plot(values, quotients, "o", color="#0072B2")
axes[0].set_ylabel("a // b  (quotient)")
axes[0].set_title("Floor division is a staircase that steps up at every multiple of b = " + str(b))
axes[0].grid(True, color="#dddddd")
axes[1].plot(values, remainders, "s--", color="#D55E00")
axes[1].set_ylabel("a % b  (remainder)")
axes[1].set_xlabel("a  (the dividend)")
axes[1].set_title("The remainder climbs from 0 to b - 1 and starts again; it is never negative for positive b")
axes[1].grid(True, color="#dddddd")
axes[1].set_xticks(values)
fig.tight_layout()
plt.show()
print(all(b * q + r == a for a, q, r in zip(values, quotients, remainders)))

# %% [markdown]
# **What to notice.** Each stair is `b` wide and one unit high; each tooth climbs from 0 to `b - 1`. The pattern continues through zero into the negative numbers without a break, which is the reason Python chose flooring. The last line confirms the reconstruction `b * q + r == a` for every plotted `a`.

# %% [markdown]
# ## Step 8: which operator is applied first
#
# **Say it aloud:** `-3**2` is "the negative of three squared"; `(-3)**2` is "the quantity negative three, squared".
#
# **Predict first:** all eight values, by hand.

# %%
print(-3**2, (-3)**2)
print(3 + 7 / 2, (3 + 7) / 2)
print(1 / 2 * 4, 1 / (2 * 4))
print(2**3**2, 3^2)
show(f031._expression_trees)

# %% [markdown]
# **What to notice.** `-9 9`, `6.5 5.0`, `2.0 0.125`, `512 1`. The first three pairs use the same symbols with different grouping. The trees show the grouping: the operator applied last is at the top. `^` is XOR on binary digits: it writes 1 for different bits and 0 for matching bits. Here 3 is binary `11` and 2 is binary `10`; the matching left bits give 0 and the different right bits give 1, so the result is binary `01`, or 1. The last pair compares two different operators, not two groupings.

# %% [markdown]
# ## Step 9: comparisons and the boundary
#
# **Say it aloud:** `0 <= x < 1` is "zero is at most x, and x is less than one".
#
# **Predict first:** the result for the value below, and for the two boundary values 0 and 1.

# %%
x = 0.5  # <- edit me
print(x, "->", 0 <= x < 1)
print(0, "->", 0 <= 0 < 1)
print(1, "->", 0 <= 1 < 1)
answer = None  # <- edit me: try 0
print(answer is None, answer == 0)

# %% [markdown]
# **What to notice.** Zero is included (`<=`), one is excluded (`<`). `None` is absent and is not zero: `True False`. With `answer = 0` the two tests exchange their results.

# %% [markdown]
# ## Step 10: truth values, and what `and` / `or` return
#
# **Say it aloud:** `a and b` is "a, and if a counts as true then b". `a or b` is "a, or failing that b".
#
# **Predict first:** the truth value of your `value`; then each of the four results, which are operands and not always `True` or `False`.

# %%
value = "False"  # <- edit me: try 0, "", " ", None, -1
print(repr(value), "counts as", bool(value))
count = 0  # <- edit me
print(count != 0 and 10 / count > 2)
print(repr(5 and 7), repr(0 and 7), repr("" or "missing"), repr(0 or None))
show(f031._short_circuit)

# %% [markdown]
# **What to notice.** The string `"False"` has five characters, so it counts as true. With `count = 0` the division never runs. `5 and 7` is `7`; `0 and 7` is `0`; `"" or "missing"` is `'missing'`; `0 or None` is `None`. Each result is one of the two operands. Its type can still be Boolean when another operand is not: `3 and True` returns `True`, and `0 or False` returns `False`. The truth rules for these built-in values do not cover every type; for example, truth testing an array with several entries raises an exception.

# %% [markdown]
# ## Step 11: what a float stores
#
# `Fraction(x)` of a float gives the exact stored number. The picture measures positions in units of the spacing between neighbouring floats. The short `for` loop adds your terms one after another, left to right, as floats.
#
# **Say it aloud:** "the float nearest to three tenths", not "three tenths".
#
# **Predict first:** is `0.1 + 0.2 == 0.3`? By how many ticks do the two sides differ?

# %%
typed = "0.3"          # <- edit me: try "0.8" with terms ("0.1", "0.7"), or "0.75" with ("0.5", "0.25")
terms = ("0.1", "0.2")  # <- edit me
total = 0.0
for term in terms:
    total = total + float(term)
print(total, float(typed), total == float(typed))
print("stored", typed, "=", Fraction(float(typed)))
unit, true_position, sum_position, result_position = f031.float_grid_positions(typed, terms)
print("the true number sits at", true_position, "units; the exact sum at", sum_position, "; the result at",
      result_position)
show(f031._float_grid, typed=typed, terms=terms)

# %% [markdown]
# **What to notice.** For `0.1 + 0.2` against `0.3`: the true three tenths is 1/5 of a unit above the float `0.3`; the exact sum of the two stored terms is exactly 1/2 unit above it, a tie, and is rounded to the tick at +1. That tick has the even absolute numerator `5404319552844596` in units of `1/2**54`; the offset +1 is not the number whose evenness is tested. The comparison is `False` because the two sides are neighbouring floats. With `"0.75"` and `("0.5", "0.25")` everything sits on tick 0 and the comparison is `True`.

# %% [markdown]
# ## Step 12: `math.isclose` is one inequality
#
# The cell computes the distance and the two allowances separately, then calls the function. Those computations use floats and may themselves round.
#
# **Say it aloud:** "the distance is at most the larger of rel tol times the size, and abs tol."
#
# **Predict first:** work the inequality by hand for the values below.

# %%
first = 1000000.0   # <- edit me
second = 1000000.1  # <- edit me
rel_tol = 1e-9      # <- edit me
abs_tol = 0.0       # <- edit me
distance = abs(first - second)
relative_allowance = rel_tol * max(abs(first), abs(second))
allowance = max(relative_allowance, abs_tol)
print("distance:", distance)
print("relative allowance:", relative_allowance, "| absolute allowance:", abs_tol, "| allowance:", allowance)
print("by hand:", distance <= allowance)
print("isclose:", math.isclose(first, second, rel_tol=rel_tol, abs_tol=abs_tol))

# %% [markdown]
# **What to notice.** The distance is about 0.1 and the allowance about 0.001, so the answer is `False`; "by hand" and `isclose` agree because they are the same inequality. Set `rel_tol = 1e-6` and it flips. Then set `first = 0.1 + 0.2`, `second = 0.3`, `rel_tol = 0.0`, `abs_tol = 1e-12`: the lesson's case. For a rounding boundary, set `first = math.ulp(0.0)`, `second = 0.0`, `rel_tol = 0.75`, `abs_tol = 0.0`: the exact relative allowance is three quarters of `first`, but float multiplication rounds it up to `first`, so both checks return `True`. With the default relative tolerance and zero absolute tolerance, a finite nonzero float is not close to zero.

# %% [markdown]
# ## Try it 1
#
# Trace by hand, then run: `a = 5`, `b = a`, `a = a * 2`, `c = a - b`, `b = c`. What does `print(a, b, c)` show?

# %%
a = 5
b = a
a = a * 2
c = a - b
b = c
print(a, b, c)
assert (a, b, c) == (10, 5, 5)

# %% [markdown]
# **Worked answer.** After line 2 both names refer to 5. Line 3 rebinds `a` to 10; `b` stays 5. Line 4 computes `10 - 5 = 5`. Line 5 rebinds `b` to the object `c` refers to, 5. Output `10 5 5`.

# %% [markdown]
# ## Try it 2
#
# Compute `-17 // 5`, `-17 % 5`, `17 // -5` and `17 % -5` by hand. Check the reconstruction for each pair.

# %%
print(-17 // 5, -17 % 5, 5 * (-17 // 5) + -17 % 5)
print(17 // -5, 17 % -5, -5 * (17 // -5) + 17 % -5)
assert (-17 // 5, -17 % 5) == (-4, 3)
assert (17 // -5, 17 % -5) == (-4, -3)

# %% [markdown]
# **Worked answer.** `-17 / 5 = -3.4`; the floor is `-4`; `5 × (-4) = -20`; the remainder is `-17 + 20 = 3`. For the negative divisor the floor is again `-4`; `-5 × (-4) = 20`; the remainder is `17 - 20 = -3`, with the sign of the divisor.

# %% [markdown]
# ## Try it 3
#
# Three scores arrive as text: `"0.5"`, `"0.75"`, `"1.0"`. Compute their mean. Say which two mistakes the line `first + second + third / 3` contains.

# %%
first, second, third = "0.5", "0.75", "1.0"
mean = (float(first) + float(second) + float(third)) / 3
print(mean)
assert mean == 0.75

# %% [markdown]
# **Worked answer.** The scores are strings, so `+` would join them and `/` would raise a `TypeError`: convert each with `float`. And `/` binds more tightly than `+`, so only the third score would be divided: group the numerator. The mean is `2.25 / 3 = 0.75`, the middle of three evenly spaced scores.

# %% [markdown]
# ## Try it 4
#
# Write one expression that is `True` exactly when `n` is a valid record count (exact type `int`, not negative). Test it on `23`, `True`, `-1`, `"23"`, `23.0`, `None`. (The answer cell uses a `for` loop to try the six values in turn.)

# %%
results = []
for n in (23, True, -1, "23", 23.0, None):
    ok = type(n) is int and n >= 0
    results.append(ok)
    print(repr(n), "->", ok)
assert results == [True, False, False, False, False, False]

# %% [markdown]
# **Worked answer.** `type(n) is int and n >= 0`. The type test comes first because `and` stops there when it is false, so the comparison, which would raise an error for a string or `None`, is never reached.

# %% [markdown]
# ## Try it 5
#
# Is float addition associative? Compare `(0.1 + 0.2) + 0.3` with `0.1 + (0.2 + 0.3)`, then decide which is nearer the exact sum of the three stored floats.

# %%
left = (0.1 + 0.2) + 0.3
right = 0.1 + (0.2 + 0.3)
exact = Fraction(0.1) + Fraction(0.2) + Fraction(0.3)
print(left, right, left == right)
print("left error:", Fraction(left) - exact)
print("right error:", Fraction(right) - exact)
assert left != right
assert abs(Fraction(right) - exact) < abs(Fraction(left) - exact)

# %% [markdown]
# **Worked answer.** The two groupings give `0.6000000000000001` and `0.6`: not equal, so float addition is not associative. The exact errors are `3/2**55` and `-1/2**55`; the right grouping is nearer here because `0.2 + 0.3` happens to be exact. The order of float additions is part of the computation.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/04_python/031_values_names_and_types.md) and work its "More practice, fully worked" section on paper.
