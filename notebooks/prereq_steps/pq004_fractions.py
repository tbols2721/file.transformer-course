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
# # Prereq 004 workbench: fractions and rational numbers
#
# Companion to [lesson 004, Fractions and rational numbers](../../prereq/lessons/01_foundations/004_fractions.md). The lesson explains; this notebook is the bench where you change the numbers and watch what happens. It follows the lesson's order: numerator and denominator, equivalent fractions, comparing, adding and subtracting, multiplying, dividing, exact fractions against floats, and the dataset split.
#
# **What you can change.** Every value you are meant to edit is marked `# <- edit me`:
# - the numerator and denominator of the fraction that is drawn two ways
# - the points placed on the number line
# - the multipliers of the equivalent fractions, and the fraction to simplify
# - the two fractions that are compared, added, multiplied and divided
# - the step and the number of additions in the float experiment
# - the dataset size and the fractions of the split
# - the base and the number of factors in the last plot
#
# Follow the ranges beside each edited value. The bar and square pictures have narrower ranges than fraction arithmetic itself. The cells check those ranges before drawing; an out-of-range edit raises a message that names the permitted values.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell (Shift+Enter). After the cell, **What to notice** says what the output means.
#
# **Run time:** a few seconds. Nothing is written to disk. The notebook uses the standard library, NumPy and Matplotlib only.

# %% [markdown]
# ## Step 0: imports, and the lesson's figure script
#
# **What the cell does.** It imports `Fraction`, `math`, NumPy and Matplotlib, then loads the lesson's figure script `code/prereq_steps/figures/f004.py` by its path, under the name `f004`. Each function in that script draws one of the lesson's pictures from numbers you pass in.
#
# **Say it aloud.** "From fractions import Fraction. Load the file f004 as a module."
#
# **Predict first.** `Fraction(18, 24)` will print as what?

# %%
import importlib.util
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f004.py"
spec = importlib.util.spec_from_file_location("f004", script)
f004 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f004)
print(len(f004.FIGURES), "figure functions loaded")
print(Fraction(18, 24))

# %% [markdown]
# **What to notice.** `Fraction(18, 24)` prints as `3/4`: the constructor always reduces to lowest terms. Nine pictures are available; no file was written.

# %% [markdown]
# ## Step 1: one fraction, two meanings
#
# **What the cell does.** It builds the fraction `n/d`, prints its two stored integers, checks the sharing meaning (`d` people each receive `n/d`; together they hold `n` wholes), and draws both meanings.
#
# **Say it aloud.** "Three quarters: three parts, each one quarter of the whole. Also: three divided by four." The picture writes division as `÷`; it means the same operation as `/`. Python uses `/`.
#
# **Predict first.** For `n = 3`, `d = 4`: what is `d * Fraction(n, d)`?

# %%
n = 3        # <- edit me (numerator: a positive whole number)
d = 4        # <- edit me (denominator: 2 to 8 keeps the picture readable)

f = Fraction(n, d)
print("fraction:", f, "| numerator:", f.numerator, "| denominator:", f.denominator)
print(d, "shares of", f, "make", d * f, "whole objects")
print("as a float:", n / d)
fig = f004.fig_part_and_quotient(n, d)
plt.show()

# %% [markdown]
# **What to notice.** Every bar uses the same width and height for one whole. The shaded amount in the upper group equals the total shaded amount in the lower group. Try `n = 5`, `d = 4`: the first meaning needs more than one whole (an improper fraction), and the sharing meaning still works. Try `n = 2`, `d = 4`: the fraction prints as `1/2`, because `Fraction` reduces.

# %% [markdown]
# ## Step 2: fractions on the number line
#
# **What the cell does.** It places a list of fractions on a number line from -1 to 2 and prints each one's floor part and remaining proper fraction with `divmod`.
#
# **Say it aloud.** "Negative three quarters is three quarter-steps to the left of zero."
#
# **Predict first.** Order `-3/4`, `3/4`, `5/4` from left to right. What whole number is just to the left of `5/4`? Of `-3/4`?

# %%
points = [Fraction(-3, 4), Fraction(3, 4), Fraction(5, 4)]        # <- edit me (keep each between -1 and 2)

for p in sorted(points):
    whole, rest = divmod(p.numerator, p.denominator)
    print(p, "=", whole, "+", Fraction(rest, p.denominator))
fig = f004.fig_number_line_fractions(points)
plt.show()

# %% [markdown]
# **What to notice.** A fraction is one point on the same line as the integers. `divmod` uses the floor, so the whole part of `-3/4` is `-1` and the rest is `1/4`. Add `Fraction(1, 2)` to the list: the line is recut into quarters, the common step size.

# %% [markdown]
# ## Step 3: equivalent fractions and simplifying
#
# **What the cell does.** It multiplies numerator and denominator by each `k`, checks that the value does not change, lists the factors of a second fraction's two integers to find the GCD, and draws the bars.
#
# **Say it aloud.** "Three quarters equals six eighths: the same amount in parts half as large."
#
# **Predict first.** `3/4` with `k = 6` is what? The GCD of 18 and 24 is what?

# %%
n, d = 3, 4              # <- edit me: integers, 1 <= d <= 8 and 0 <= n <= d
ks = (1, 2, 3, 6)        # <- edit me: tuple of 1 to 4 integer multipliers, each 1 to 6; first must be 1
top, bottom = 18, 24     # <- edit me: positive integers from 1 to 120, for the factor lists

if type(n) is not int or type(d) is not int or not (1 <= d <= 8 and 0 <= n <= d):
    raise ValueError("the one-whole bars require integer 1 <= d <= 8 and 0 <= n <= d")
if (not isinstance(ks, tuple) or not 1 <= len(ks) <= 4
        or any(type(k) is not int or not 1 <= k <= 6 for k in ks) or ks[0] != 1):
    raise ValueError("ks must be a tuple of 1 to 4 integers from 1 to 6, starting with 1")
if any(type(m) is not int or not 1 <= m <= 120 for m in (top, bottom)):
    raise ValueError("top and bottom must be integers from 1 to 120")

for k in ks:
    print(f"k = {k}: ({n} x {k})/({d} x {k}) = {n * k}/{d * k}  equal to {n}/{d}?", Fraction(n * k, d * k) == Fraction(n, d))


def factors(m):
    return [x for x in range(1, m + 1) if m % x == 0]


common = [x for x in factors(top) if x in factors(bottom)]
g = max(common)
print("factors of", top, ":", factors(top))
print("factors of", bottom, ":", factors(bottom))
print("common:", common, "| GCD:", g, "| math.gcd:", math.gcd(top, bottom))
print(f"{top}/{bottom} = {top // g}/{bottom // g}", "| cross products:", top * (bottom // g), (top // g) * bottom)
fig = f004.fig_equivalent(n, d, ks)
plt.show()

# %% [markdown]
# **What to notice.** Every row ends at the same dashed line. Compare each lower row directly with the top row (`k = 1`): merge its pieces in groups of its multiplier `k`. With the default values, groups of 2 eighths, 3 twelfths or 6 twenty-fourths each recover quarters. These are separate routes to the top row, not successive merges between adjacent rows. The cross products are equal, which is the test for equal fractions. Try `top, bottom = 42, 56` (exercise 1 of the lesson).

# %% [markdown]
# ## Step 4: comparing
#
# **What the cell does.** It rewrites two fractions over their least common denominator, compares the new numerators, repeats the comparison with cross products, and draws the bars.
#
# **Say it aloud.** "Two thirds is eight twelfths; three quarters is nine twelfths; eight is less than nine."
#
# **Predict first.** Which is larger, `2/3` or `3/4`? By how much?

# %%
a = (2, 3)        # <- edit me: integer pair (n, d), 1 <= d <= 12 and 0 <= n <= d
b = (3, 4)        # <- edit me: the same bounds; equal denominators and equal values are allowed

for numerator, denominator in (a, b):
    if (type(numerator) is not int or type(denominator) is not int
            or not (1 <= denominator <= 12 and 0 <= numerator <= denominator)):
        raise ValueError("the one-whole bars require integer 1 <= d <= 12 and 0 <= n <= d")

common = math.lcm(a[1], b[1])
a_top = a[0] * common // a[1]
b_top = b[0] * common // b[1]
print(f"{a[0]}/{a[1]} = {a_top}/{common}    {b[0]}/{b[1]} = {b_top}/{common}")
print("cross products:", a[0] * b[1], "and", b[0] * a[1])
print("first < second:", Fraction(*a) < Fraction(*b), "| difference:", Fraction(*b) - Fraction(*a))
fig = f004.fig_compare(a, b)
plt.show()

# %% [markdown]
# **What to notice.** The cross products are the two numerators over the denominator `a[1] * b[1]`. They scale the respective numerators in the first line by the same integer, `math.gcd(a[1], b[1])`. For `(5, 6)` and `(7, 9)`, the first numerators are 15 and 14; the cross products are 45 and 42, each three times its corresponding numerator. `Fraction(*a)` unpacks the pair: it means `Fraction(a[0], a[1])`. Try that pair (exercise 2), and `(1, 8)` against `(1, 6)`.

# %% [markdown]
# ## Step 5: adding and subtracting
#
# **What the cell does.** It adds two fractions by the hand method, printing each stage, then shows the wrong rule's result (the mediant) beside the true sum, and draws the bars.
# The bars show addition of positive amounts up to one whole each. The printed difference also shows subtraction, and it may be negative.
#
# **Say it aloud.** "One half plus one third equals three sixths plus two sixths equals five sixths."
#
# **Predict first.** The sum of `1/2` and `1/3`. Then: is "add tops, add bottoms" larger or smaller than `1/2`?

# %%
a = (1, 2)        # <- edit me: integer pair (n, d), 1 <= d <= 12 and 1 <= n <= d
b = (1, 3)        # <- edit me: the same bounds; equal denominators and equal values are allowed

for numerator, denominator in (a, b):
    if (type(numerator) is not int or type(denominator) is not int
            or not (1 <= denominator <= 12 and 1 <= numerator <= denominator)):
        raise ValueError("the addition bars require integer 1 <= d <= 12 and 1 <= n <= d")

common = math.lcm(a[1], b[1])
a_top = a[0] * common // a[1]
b_top = b[0] * common // b[1]
total = Fraction(*a) + Fraction(*b)
mediant = Fraction(a[0] + b[0], a[1] + b[1])
print(f"{a[0]}/{a[1]} + {b[0]}/{b[1]} = {a_top}/{common} + {b_top}/{common} = {a_top + b_top}/{common} = {total}")
print("difference first - second:", Fraction(*a) - Fraction(*b))
print("wrong rule (the mediant):", mediant, "| it lies between the two:",
      min(Fraction(*a), Fraction(*b)) <= mediant <= max(Fraction(*a), Fraction(*b)))
fig = f004.fig_add(a, b)
plt.show()

# %% [markdown]
# **What to notice.** The sum is larger than either term; the mediant is between them, so it cannot be the sum of two positive numbers. Try `(1, 6)` and `(1, 4)`; then `(2, 3)` and `(3, 4)`, whose sum is more than one whole (the bar picture then runs past the end of the bar).

# %% [markdown]
# ## Step 6: multiplying
#
# **What the cell does.** It multiplies two fractions, shows the unsimplified product and the GCD that reduces it, and draws the area model.
#
# **Say it aloud.** "One half times three quarters: half of three quarters is three eighths."
#
# **Predict first.** The product of `1/2` and `3/4`. Is it larger or smaller than `3/4`?

# %%
a = (1, 2)        # <- edit me: rows, integer pair (n, d), 1 <= d <= 15 and 0 <= n <= d
b = (3, 4)        # <- edit me: columns, with the same bounds

for numerator, denominator in (a, b):
    if (type(numerator) is not int or type(denominator) is not int
            or not (1 <= denominator <= 15 and 0 <= numerator <= denominator)):
        raise ValueError("the unit square requires integer 1 <= d <= 15 and 0 <= n <= d")

top = a[0] * b[0]
bottom = a[1] * b[1]
g = math.gcd(top, bottom)
print(f"({a[0]}/{a[1]}) x ({b[0]}/{b[1]}) = {top}/{bottom}", "| GCD:", g, "| lowest terms:", Fraction(top, bottom))
print("product < second factor:", Fraction(top, bottom) < Fraction(*b), "(true for a positive second factor and a first factor between zero and one)")
fig = f004.fig_area(a, b)
plt.show()

# %% [markdown]
# **What to notice.** The square has `a[1] * b[1]` cells and `a[0] * b[0]` of them are cross-hatched. Try `(6, 7)` and `(14, 15)`: 105 cells, 84 cross-hatched, GCD 21, product `4/5`. Try `(2, 3)` and `(3, 5)` (exercise 8).

# %% [markdown]
# ## Step 7: dividing
#
# **What the cell does.** It divides by multiplying with the reciprocal, multiplies back as a check, and draws how many pieces of the divisor's size fit.
# This length picture uses a dividend from 0 to 2 and a divisor from 1/4 to 2, inclusive. Use integer pairs with denominators from 1 to 8 and a least common denominator at most 24, so the ticks stay readable. Negative quotients are checked arithmetically in Try it 4.
#
# **Say it aloud.** "Three quarters divided by one half: multiply by the reciprocal of one half, which is two. Three halves."
#
# **Predict first.** `(3/4) / (1/2)`. Is it larger or smaller than `3/4`?

# %%
a = (3, 4)        # <- edit me: dividend (n, d), integers, 1 <= d <= 8 and 0 <= n <= 2*d
b = (1, 2)        # <- edit me: divisor (n, d), integers, 1 <= d <= 8 and 1/4 <= n/d <= 2

for numerator, denominator in (a, b):
    if (type(numerator) is not int or type(denominator) is not int
            or not (1 <= denominator <= 8 and 0 <= numerator <= 2 * denominator)):
        raise ValueError("use integer pairs with 1 <= d <= 8 and 0 <= n <= 2*d")
if Fraction(*b) < Fraction(1, 4):
    raise ValueError("the divisor must be from 1/4 to 2")
if math.lcm(Fraction(*a).denominator, Fraction(*b).denominator) > 24:
    raise ValueError("choose fractions with a least common denominator at most 24")

dividend, divisor = Fraction(*a), Fraction(*b)
reciprocal = 1 / divisor
quotient = dividend * reciprocal
print("reciprocal of", divisor, "is", reciprocal, "| check:", divisor * reciprocal)
print(dividend, "/", divisor, "=", dividend, "x", reciprocal, "=", quotient)
print("multiply back:", quotient * divisor, "| equals the dividend:", quotient * divisor == dividend)
whole, rest = divmod(quotient.numerator, quotient.denominator)
print("as whole + proper fraction:", whole, "+", Fraction(rest, quotient.denominator))
fig = f004.fig_divide(a, b)
plt.show()

# %% [markdown]
# **What to notice.** With the default inputs, both numbers are positive, and the divisor is below one, so the quotient exceeds the dividend. More than one piece fits here because the dividend `3/4` exceeds the divisor `1/2`. These are two different comparisons. Try `(2, 3)` divided by `(4, 5)` (exercise 4): the divisor is larger than the dividend, so less than one piece fits. A divisor above one shrinks a positive dividend; a zero dividend gives zero pieces. The dashed outline includes the rest of the last divisor-sized piece even when that piece extends beyond the dividend.

# %% [markdown]
# ## Step 8: exact fractions against floats
#
# **What the cell does.** It repeatedly adds the step with floats, prints the exact rational total and the float total's absolute error for selected addition counts, and plots that error against the number of additions. The count `n` must be a positive integer. Try a shorter run such as `n = 10` before the default run of 1000 additions.
#
# **Say it aloud.** "Fraction of one, ten is exactly one tenth. The float zero point one is the nearest value the machine can store."
#
# **Reading the plot.** `10^0 = 1`; `10^-17` means `1/(10^17)`, or `0.00000000000000001`. Each major tick on a logarithmic axis is ten times the previous one. Zero errors are omitted because that axis cannot place zero.
#
# **Predict first.** Is `0.1 + 0.2 == 0.3` true in Python? After ten additions of `0.1`, is the total exactly `1.0`?

# %%
step = Fraction(1, 10)        # <- edit me (try Fraction(1, 8) and Fraction(1, 3))
n = 1000                      # <- edit me: how many additions (a positive integer)

if type(n) is not int or n < 1:
    raise ValueError("n must be a positive integer")

print("0.1 + 0.2 == 0.3:", 0.1 + 0.2 == 0.3, "| with fractions:", Fraction(1, 10) + Fraction(2, 10) == Fraction(3, 10))
print("the float nearest to", step, "is exactly", Fraction(float(step)))
drift = f004.float_drift(step, n)
for k, error in drift:
    if k in (1, 3, 5, 10, 100, n):
        print(f"k = {k:5d}: exact sum {str(k * step):>6} | float sum error {float(error):.3e}")
print("zero-error steps (omitted from the log plot):", [k for k, err in drift if err == 0])
if any(err > 0 for _, err in drift):
    fig = f004.fig_float_drift(step, n)
    plt.show()
else:
    print("every float sum was exact for this step: nothing to plot")

# %% [markdown]
# The loop reads the completed steps from `drift`, which stores pairs of addition count and absolute error. It prints a pair only if its count is one of the selected milestones or the final count `n`. A short run therefore never requests step 100 unless it actually reached it, and each selected step appears once. `k * step` is the exact total; the error column is the distance from that total, not the float running total itself.
#
# **What to notice.** With `step = 1/10` the first addition has nonzero error. The error grows overall, but can decrease or reach zero: steps 5, 45 and 190 are exact and are omitted from the default plot. At step 5 the sum rounds to `0.5`, exactly `5/10`. Set `step = Fraction(1, 8)`: one eighth has an exact base-two form, all 1000 sums in this experiment are exact, and the cell reports that there is nothing to plot. A reduced fraction needs a power-of-two denominator to have a finite base-two form; the float format must also have enough precision and range to store it exactly.

# %% [markdown]
# ## Step 9: splitting a dataset
#
# **What the cell does.** It takes a dataset size and two fractions, computes the remaining fraction and the exact count for each group, says whether each count is a whole number, and draws the bar.
# Keep the two group names below. For a readable picture, use integer denominators from 2 to 6 and give each of the three groups at least 1/6 of the whole. Thus each listed fraction must be at least 1/6 and their sum must be at most 5/6. These bounds are for this picture, not for all dataset splits.
#
# **Say it aloud.** "One half plus one third is five sixths; one sixth remains."
#
# **Predict first.** For 120 records: the three counts. For 100 records: which counts are not whole numbers?

# %%
total = 120                                                  # <- edit me: integer from 1 to 10000 (try 100)
parts = ((1, 2, "training"), (1, 3, "validation"))           # <- edit me: change only the integer numerators and denominators, within the bounds above

if type(total) is not int or not 1 <= total <= 10000:
    raise ValueError("total must be an integer from 1 to 10000")
if len(parts) != 2 or tuple(name for _, _, name in parts) != ("training", "validation"):
    raise ValueError("keep the two entries named training and validation")
for numerator, denominator, _ in parts:
    if (type(numerator) is not int or type(denominator) is not int
            or not (2 <= denominator <= 6 and 1 <= numerator <= denominator)):
        raise ValueError("use integer 2 <= d <= 6 and 1 <= n <= d")
    if Fraction(numerator, denominator) < Fraction(1, 6):
        raise ValueError("each listed fraction must be at least 1/6")

used = sum(Fraction(n, d) for n, d, _ in parts)
if used > Fraction(5, 6):
    raise ValueError("the two listed fractions must sum to at most 5/6, leaving at least 1/6")
rest = 1 - used
print("assigned:", used, "| remaining:", rest)
for n, d, name in parts + ((rest.numerator, rest.denominator, "test"),):
    exact = total * Fraction(n, d)
    print(f"  {name:10} {Fraction(n, d)!s:>4} -> {exact!s:>6} records | whole number: {exact.denominator == 1}")
floors = [total * n // d for n, d, _ in parts]
print("floor split:", floors + [total - sum(floors)], "| sum:", sum(floors) + total - sum(floors))
fig = f004.fig_dataset_split(total, parts)
plt.show()

# %% [markdown]
# **What to notice.** The fractions fill the bar exactly. With `total = 100` two exact counts are not whole numbers; the floor split gives 50, 33 and 17, which add to 100 but are no longer exactly one third and one sixth. `total * n // d` multiplies first and floor-divides last, with integers only, so no float can spoil the count.

# %% [markdown]
# ## Step 10: a plot of your own: repeated multiplication by a fraction
#
# **What the cell does.** It multiplies 1 by the same fraction again and again and plots the exact products on a logarithmic vertical axis.
# Use 1 to 4 `Fraction` values, each from 1/10 to 2, inclusive, with numerator and denominator at most 10 in lowest terms. Use 1 to 100 factors. These bounds keep the plotted float values positive and finite. The printed checkpoint is step 10, or the final step if the run is shorter.
#
# **Say it aloud.** "Starting from one, a positive factor below one shrinks the product at every step; a factor above one grows it."
#
# **Predict first.** After 10 factors of `1/2`, the product is one over what? Will the points for `3/2` rise or fall?

# %%
factors_to_plot = [Fraction(1, 2), Fraction(9, 10), Fraction(3, 2)]        # <- edit me: 1 to 4 Fraction values within the bounds above
count = 20                                                                 # <- edit me: integer from 1 to 100

if type(count) is not int or not 1 <= count <= 100:
    raise ValueError("count must be an integer from 1 to 100")
if not 1 <= len(factors_to_plot) <= 4:
    raise ValueError("choose 1 to 4 factors")
for factor in factors_to_plot:
    if (not isinstance(factor, Fraction) or not Fraction(1, 10) <= factor <= 2
            or factor.numerator > 10 or factor.denominator > 10):
        raise ValueError("use Fraction values from 1/10 to 2, with reduced numerator and denominator at most 10")
reported_count = min(10, count)

fig, ax = plt.subplots(figsize=(9, 4.8))
markers = ["o", "s", "^", "D"]
for i, factor in enumerate(factors_to_plot):
    products = [factor ** k for k in range(count + 1)]
    ax.plot(range(count + 1), [float(p) for p in products], marker=markers[i % 4], markersize=5,
            label=f"factor {factor}")
    print(f"factor {factor}: after {reported_count} factors the product is {factor ** reported_count}")
ax.axhline(1, color="black", lw=0.8)
ax.set_yscale("log")
ax.set_xlabel("number of factors multiplied together")
ax.set_ylabel("product (log scale)")
tick_step = max(2, math.ceil(count / 10))
ticks = list(range(0, count + 1, tick_step))
if ticks[-1] != count:
    ticks.append(count)
ax.set_xticks(ticks)
ax.set_title("Repeated multiplication by a positive fraction: below one shrinks, above one grows")
ax.grid(alpha=0.3, which="both")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** On a logarithmic axis each curve is a straight line: every step multiplies by the same factor. Ten factors of one half give `1/1024`. A language model's probability for a sentence is a product of probabilities between zero and one, inclusive. It cannot increase as factors are added; many factors strictly between zero and one can make it tiny. A factor of one leaves it unchanged; once the product is zero, it stays zero. These products are computed exactly with `Fraction` and converted to floats for plotting. The displayed `1/1024` is exactly representable as a float too. A much smaller positive float product can lose precision or round to zero near the format's lower limit (underflow). This possibility motivates computing losses with logarithms instead; shrinking alone is not underflow.

# %% [markdown]
# ## Try it 1: simplify and compare
#
# On paper: (a) simplify `42/56`, naming the GCD; (b) decide which of `5/6` and `7/9` is larger with a common denominator; (c) confirm with cross products.

# %%
g = math.gcd(42, 56)
print("(a) GCD:", g, "|", 42 // g, "/", 56 // g, "|", Fraction(42, 56))
common = math.lcm(6, 9)
print("(b) common denominator:", common, "|", 5 * common // 6, "and", 7 * common // 9, "|", Fraction(5, 6) > Fraction(7, 9))
print("(c) cross products:", 5 * 9, "and", 7 * 6)

# %% [markdown]
# **Worked answer.** (a) The factors of 42 are 1, 2, 3, 6, 7, 14, 21, 42; of these, 14 is the largest that divides 56. `42/56 = 3/4`. (b) The least common multiple of 6 and 9 is 18: `5/6 = 15/18` and `7/9 = 14/18`, so `5/6` is larger, by `1/18`. (c) `5 × 9 = 45` and `7 × 6 = 42`; `45 > 42` gives the same order.

# %% [markdown]
# ## Try it 2: one long sum
#
# On paper: `5/12 + 7/18 - 1/4`, in lowest terms.

# %%
common = math.lcm(12, 18, 4)
tops = [5 * common // 12, 7 * common // 18, -1 * common // 4]
print("common denominator:", common, "| numerators:", tops, "| sum:", sum(tops))
print("lowest terms:", Fraction(sum(tops), common), "| direct:", Fraction(5, 12) + Fraction(7, 18) - Fraction(1, 4))

# %% [markdown]
# **Worked answer.** The least common multiple is 36. `5/12 = 15/36`, `7/18 = 14/36`, `1/4 = 9/36`. `15 + 14 - 9 = 20`, so the result is `20/36`; the GCD of 20 and 36 is 4, giving `5/9`.

# %% [markdown]
# ## Try it 3: of the whole, or of the remainder
#
# A process uses `2/5` of a total. (a) It then uses another `1/4` of the *original total*: what fraction remains? (b) Instead it uses `1/4` of *what remains*: what fraction of the original remains? (These are exercises 6 and 7 of the lesson.)

# %%
total_used = Fraction(2, 5) + Fraction(1, 4)
print("(a) used:", total_used, "| remains:", 1 - total_used)
after_first = 1 - Fraction(2, 5)
share_kept = 1 - Fraction(1, 4)
print("(b) 1 - 2/5 =", after_first, "| 1 - 1/4 =", share_kept)
print("fraction of the original kept:", after_first * share_kept)

# %% [markdown]
# **Worked answer.** (a) `2/5 + 1/4 = 8/20 + 5/20 = 13/20` used; `7/20` remains. (b) After the first use, `1 - 2/5 = 5/5 - 2/5 = 3/5` remains. The share of that remainder kept is `1 - 1/4 = 4/4 - 1/4 = 3/4`. Multiply the two: `(3/5) × (3/4) = 9/20`. More remains in (b), because a quarter of the remainder is less than a quarter of the whole. "Of" a different whole is a different amount: (a) is an addition, (b) is a multiplication.

# %% [markdown]
# ## Try it 4: divide, and check the size first
#
# On paper: `(-3/8) ÷ (9/16) × (2/3)`. Before calculating, predict the sign, and whether the division step makes the magnitude larger or smaller.

# %%
first = Fraction(-3, 8) / Fraction(9, 16)
print("after the division:", first, "| magnitude grew?", abs(first) > Fraction(3, 8))
print("result:", first * Fraction(2, 3))
print("wrong grouping:", Fraction(-3, 8) / (Fraction(9, 16) * Fraction(2, 3)))

# %% [markdown]
# **Worked answer.** One negative factor: the result is negative. The divisor `9/16` is below one, so the division enlarges the magnitude: `(-3/8) × (16/9) = -48/72 = -2/3`. Then `(-2/3) × (2/3) = -4/9`. Division and multiplication go left to right; grouping the last two first would give `-1`.

# %% [markdown]
# ## Try it 5: pooled rate against mean of rates
#
# The **arithmetic mean**, or plain average, of a nonempty list of numbers is their sum divided by their count. For two accuracies, add the accuracies and divide by 2.
#
# A classifier gets 9 of 10 right on set A and 30 of 90 right on set B. On paper: the mean of the two accuracies, and the accuracy on all 100 examples together. Which is larger, and why?

# %%
acc_a, acc_b = Fraction(9, 10), Fraction(30, 90)
mean_of_rates = (acc_a + acc_b) / 2
pooled = Fraction(9 + 30, 10 + 90)
print("accuracies:", acc_a, acc_b)
print("mean of the two rates:", mean_of_rates, "| pooled rate:", pooled, "| gap:", mean_of_rates - pooled)

# %% [markdown]
# **Worked answer.** Mean of rates: `(27/30 + 10/30) ÷ 2 = 37/60`. Pooled: `39/100`. With the common denominator 300 these are `185/300` and `117/300`: the mean of rates is larger by `17/75`. The mean of rates gives each set equal weight, so the small, easy set A counts as much as the large, hard set B. The pooled rate gives each example equal weight. Both are legitimate; a report must say which one it is.
#
# **Where next.** Return to the [lesson](../../prereq/lessons/01_foundations/004_fractions.md) for the checkpoint, then go on to lesson 005 (ratios, percentages and units).
