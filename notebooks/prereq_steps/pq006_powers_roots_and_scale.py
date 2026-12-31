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
# # Prereq 006 workbench: powers, roots and scientific notation
#
# Companion to [lesson 006](../../prereq/lessons/01_foundations/006_powers_roots_and_scale.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the base and exponent of a power, the exponents in each rule, the base of the ladder, the number whose square root is trapped and the number of bisection steps, numbers to put in scientific notation, the largest `n` of the growth plot, and the size of a model. Follow each cell's stated input range. The bounds on square sizes, ladder bases and growth inputs keep the pictures readable and the searches short; they are not limits on the mathematical rules.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools and the file that draws the lesson's figures, `code/prereq_steps/figures/f006.py`.
#
# **Say it aloud:** "import math" makes `math.sqrt` available; "import numpy as n p" loads the array library under a short name.
#
# **Predict first:** the cell prints the names of the figure functions. Which lesson sections do you expect to have a picture?

# %%
import importlib.util
import math
import shutil
import tempfile
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f006.py"
spec = importlib.util.spec_from_file_location("f006", script)
f006 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f006)

TMP = Path(tempfile.mkdtemp(prefix="pq006_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print(sorted(name.strip("_") for name in dir(f006)
             if name.startswith("_") and not name.startswith("__") and name != "_factor_row"))

# %% [markdown]
# **What to notice.** Seven figures. `show(f006._power_ladder, base=3)` draws one of them with your numbers.

# %% [markdown]
# ## Step 1: a power is repeated multiplication
#
# The cell builds a power one factor at a time, then compares with Python's `**`.
#
# **Say it aloud:** "two to the fourth is four factors of two: two times two times two times two."
#
# **Predict first:** write the running product after each factor for `2^4`. What does Python print for `2 ^ 4` with a caret?

# %%
base, exponent = 2, 4   # <- edit me: exponent a positive whole number

product = 1
for count in range(1, exponent + 1):
    product = product * base
    print(f"after {count} factor(s) of {base}: {product}")
print("base ** exponent =", base ** exponent)
print("caret, a different operator: 2 ^ 4 =", 2 ^ 4)

# %% [markdown]
# **What to notice.** With these inputs the loop and `**` agree. Try `base = 0.5`: the products end at `0.0625`. The separate caret example keeps integer inputs: `2 ^ 4` gives a different number and no error. A float such as `0.5` cannot be an operand of `^`; in Python a power is always `**`. When both inputs are positive whole numbers, swap `base` and `exponent` (for example 4 and 2, or 3 and 2): the value usually changes, because the two play different roles. Other float bases can introduce rounding differences between repeated multiplication and `**`.

# %% [markdown]
# ## Step 2: "squared" counts unit squares
#
# The cell draws squares cut into unit squares.
#
# **Say it aloud:** "three squared is nine: a square of side three holds nine unit squares."
#
# **Predict first:** how many unit squares in a square of side 5? If the side is in metres, what is the unit of the count?

# %%
sides = (1, 2, 3, 5)   # <- edit me: tuple of 1 to 4 integers from 1 through 5, increasing with no repeats
show(f006._squares, sides=sides)
print([f"{a}^2 = {a ** 2}" for a in sides])

# %% [markdown]
# **What to notice.** The count of cells is side times side. With a side in metres the cells are square metres: the unit is squared along with the number. For a single square, keep the tuple's comma: `sides = (1,)`. The list comprehension builds one label for each `a` in `sides`.

# %% [markdown]
# ## Step 3: three exponent rules, and why sums need a different step
#
# The cell checks each rule for your exponents and shows the box picture.
#
# **Say it aloud:** "same base, multiplying: add the exponents. A power of a power: multiply the exponents. Dividing: subtract the exponents, for a nonzero base."
#
# **Predict first:** for `a = 2, m = 5, n = 3`, write all four right-hand sides as powers of 2 before running. Is `2^5 + 2^3` equal to `2^8`?

# %%
a, m, n = 2, 5, 3   # <- edit me: a nonzero, m larger than n, both positive whole numbers
a = Fraction(a)
base_text = f"({a})"

print(f"product:  {base_text}^{m} x {base_text}^{n} = {a ** m * a ** n}   and {base_text}^({m}+{n}) = {a ** (m + n)}")
print(f"power:    ({base_text}^{m})^{n} = {(a ** m) ** n}   and {base_text}^({m}x{n}) = {a ** (m * n)}")
print(f"quotient: {base_text}^{m} / {base_text}^{n} = {a ** m / a ** n}   and {base_text}^({m}-{n}) = {a ** (m - n)}")
print(f"sum:      {base_text}^{m} + {base_text}^{n} = {a ** m + a ** n}   but {base_text}^({m}+{n}) = {a ** (m + n)}")
print("factored sum:", a ** n * (a ** (m - n) + 1))
print(f"tower:    {base_text}**{n}**2 = {a ** n ** 2}   but ({base_text}**{n})**2 = {(a ** n) ** 2}")
show(f006._exponent_rules)

# %% [markdown]
# **What to notice.** The first three lines agree on both sides; the sum line does not. Adding powers does not in general let you add their exponents. Factoring still works: with `m > n`, the common factor is `a^n`, so `a^m + a^n = a^n(a^(m-n) + 1)`. The added line checks that identity for these inputs. A tower of powers without parentheses is read from the right. The picture is drawn for the lesson's exponents (3 and 2; 3 and 2; 5 and 3): each box is one factor.
# `a = Fraction(a)` converts the base before doing arithmetic, so powers and division stay exact. Try `a = 0.5`: this becomes `1/2`, and the quotient is `(1/32)/(1/8) = 1/4`. The one-argument `Fraction` accepts a float; the two-argument form does not accept two floats. A float is converted to its stored value: use `a = Fraction("0.1")` if you intend exactly one tenth, rather than the binary approximation stored by `0.1`.
# `base_text` puts parentheses around the printed base. With `a = -2`, `(-2)^(5+3)` is 256, whereas `-2^(5+3)` would mean -256. With `a = Fraction(2, 3)`, `(2/3)^5` raises the whole fraction, while `2/3^5` would raise only the denominator.

# %% [markdown]
# ## Step 4: zero and negative exponents from the pattern
#
# The cell prints exact powers going down past exponent 1 and draws the ladder.
#
# **Say it aloud:** "two to the negative three is one over two cubed: one eighth."
#
# **Predict first:** continue 8, 4, 2 for three more steps of "divide by two". Is any value in the row negative?

# %%
ladder_base = 2   # <- edit me: integer from -10 through 10, excluding 0; try 3, 10, or -2

for k in range(4, -4, -1):
    print(f"({ladder_base})^{k:2d} = {Fraction(ladder_base) ** k}")
show(f006._power_ladder, base=ladder_base)

# %% [markdown]
# **What to notice.** One step down divides by the base, so the pattern itself gives exponent 0 the value 1 and negative exponents the reciprocals. With base 2, 3 or 10 every value is positive. With base -2 the signs alternate, because of the negative base, not because of negative exponents.

# %% [markdown]
# ## Step 5: the special cases Python decides for you
#
# The cell shows integer powers with negative exponents, the base zero, and the sign trap.
#
# **Say it aloud:** "negative two, to the fourth" against "the negative of two to the fourth".
#
# **Predict first:** the type of `2 ** -3`; the value of `-2 ** 4`; the value of `0 ** 0`; what `0 ** -1` does.

# %%
print("2 ** -3 =", 2 ** -3, "of type", type(2 ** -3).__name__)
print("Fraction(2) ** -3 =", Fraction(2) ** -3)
print("(-2) ** 4 =", (-2) ** 4, "   -2 ** 4 =", -2 ** 4)
print("0 ** 3 =", 0 ** 3, "   0 ** 0 =", 0 ** 0)
try:
    0 ** -1
except ZeroDivisionError as e:
    print(type(e).__name__ + ":", e)

# %% [markdown]
# **What to notice.** A nonzero integer to a negative integer power is a float in Python; a `Fraction` raised to an integer exponent keeps it exact. A fractional exponent can return a float instead: `Fraction(4) ** Fraction(1, 2)` gives `2.0`. Without parentheses the power is applied before the negative sign. `0 ** 0` is 1 by Python's convention; the lesson's mathematics leaves `0^0` unspecified. Zero to a negative power is a division by zero.

# %% [markdown]
# ## Step 6: the square root symbol and the two solutions
#
# The cell draws the graph of the squaring rule with a horizontal line, and the graph of "square, then root".
#
# **Say it aloud:** "the square root of nine is three; x squared equals nine has the solutions three and negative three."
#
# **Predict first:** at what two inputs does the curve reach height 9? What does `math.sqrt((-4) ** 2)` print?

# %%
level = 9.0   # <- edit me: a nonnegative height, at most 20
show(f006._sqrt_graph, level=level)
for x in [3, -3, 4, -4, 0]:
    print(f"x = {x:2d}: x**2 = {x ** 2:2d}, sqrt(x**2) = {math.sqrt(x ** 2)}, abs(x) = {abs(x)}")

# %% [markdown]
# **What to notice.** At a positive height, the horizontal line crosses the curve twice: two solutions. At height zero it touches the curve once: one solution. The symbol names the nonnegative solution. Its domain is the allowed inputs (nonnegative numbers); its branch is the choice of the nonnegative root. In the table, `sqrt(x**2)` matches `abs(x)` in every row and matches `x` only when `x` is not negative.

# %% [markdown]
# ## Step 7: trapping a square root by bisection
#
# The cell halves an interval that contains the root, with exact fractions, and draws the intervals and their widths.
# For target 2, the first midpoint is `(1 + 2)/2 = 3/2`; its square `9/4` is above 2, so keep `[1, 3/2]`. On the next pass, add the ends: `1 + 3/2 = 5/2`; divide by two: `5/4`. Its square `25/16` is below 2, so keep `[5/4, 3/2]`, of width `1/4`.
# The cell also compares a rounding remainder with zero, first with the default tolerance and then with a chosen absolute tolerance.
# In Python's scientific notation, `e` means "times ten to the power": `1e-15` is `1 × 10^(-15)`, one quadrillionth. A printed `5.551115123125783e-17` means `5.551115123125783 × 10^(-17)`. Step 9 develops this notation.
#
# **Say it aloud:** "if the midpoint squared is at most the target, the midpoint is not above the root, so raise the lower end."
#
# **Predict first:** after 8 steps starting from an interval of width 1, what is the width? Write it as a fraction and as a power of one half.

# %%
target = 2      # <- edit me: 2 or 3 (the start interval is 1 to 2, so the target must lie between 1 and 4)
steps = 12      # <- edit me: integer from 1 through 20

intervals = f006.bisect_sqrt(target, 1, 2, steps)
for step, (lo, hi) in enumerate(intervals[:9]):
    print(f"step {step}: [{lo}, {hi}]  width {hi - lo}  about [{float(lo):.5f}, {float(hi):.5f}]")
print("math.sqrt:", math.sqrt(target), "  its square:", math.sqrt(target) ** 2)
residual = 0.1 + 0.2 - 0.3
print("rounding residual:", residual)
print("close to zero by default?", math.isclose(residual, 0))
print("close with abs_tol=1e-15?", math.isclose(residual, 0, abs_tol=1e-15))
show(f006._sqrt_bisection, target=target, steps=steps)

# %% [markdown]
# **What to notice.** Every interval contains the root and is half as wide as the one before: the width after `k` steps is `(1/2)^k`. The midpoint divides a `Fraction` by the integer 2, so it stays an exact `Fraction`; `/` does not always return a float. On the logarithmic axis that power is a straight line. `math.sqrt` returns a float approximation; its square is close to the target and need not equal it. `math.isclose` tests approximate equality with chosen relative and absolute tolerances. Its default absolute tolerance is zero, so the nonzero remainder fails the comparison with zero. Here `abs_tol=1e-15` accepts it. Choose that bound for the calculation; use `==` when exact equality of stored values is intended.

# %% [markdown]
# ## Step 8: roots multiply, roots do not add
#
# **Say it aloud:** "the square root of the quantity a times b is root a times root b, for nonnegative a and b."
#
# **Predict first:** `√(9 + 16)` and `√9 + √16`; `√(4 × 9)` and `√4 × √9`.

# %%
p, q = 9, 16   # <- edit me: nonnegative numbers
print("sum:    ", math.sqrt(p + q), "against", math.sqrt(p) + math.sqrt(q))
print("product:", math.sqrt(p * q), "against", math.sqrt(p) * math.sqrt(q))
print("NumPy on a whole array:", np.sqrt(np.array([0.0, 1.0, 4.0, 9.0, 2.0])))

# %% [markdown]
# **What to notice.** The product line agrees; the sum line does not (try `p, q = 0, 16`: the sum rule "works" when one number is zero, which is why one agreeing case proves nothing).

# %% [markdown]
# ## Step 9: scientific notation
#
# The cell converts numbers written as text to a coefficient and a power of ten, exactly, and shows Python's `e` notation.
#
# **Say it aloud:** "four point five times ten to the fourth"; in code, "four point five e four".
#
# **Predict first:** the coefficient and exponent of each number in the list. What is `10e4`?

# %%
numbers = ["45000", "0.00072", "-1200000", "600", "0.5", "9.9999999999999999999999999999"]   # <- edit me: finite nonzero decimals as text

for text in numbers:
    d = Decimal(text)
    k = d.adjusted()
    sign, digits, exponent = d.as_tuple()
    c = Decimal((sign, digits, exponent - k))
    print(f"{text:>9} = {c} x 10^{k}    rounded float display: {float(text):.1e}")
print("3e5 * 2e-3 =", 3e5 * 2e-3, "   4e3 * 5e2 =", f"{4e3 * 5e2:.1e}", "   3e5 + 2e4 =", f"{3e5 + 2e4:.1e}")
print("10e4 =", 10e4, "   1e4 =", 1e4)
print("three exponent digits:", f"{10 ** 100:.1e}")
print("logarithmic halfway value from 1 to 10 ≈", f"{math.sqrt(10):.4f}")
show(f006._scientific_scale)

# %% [markdown]
# **What to notice.** The exponent is the place of the first nonzero digit; the coefficient has one nonzero digit before the point, with `1 ≤ |c| < 10`. A negative sign stays with the coefficient. `10e4` is ten times `1e4`. Float scientific formatting uses at least two exponent digits; `1.0e+100` needs three. On the line, each tick is one order of magnitude. Halfway from 1 to 10 requires equal factors `h/1 = 10/h`, so `h^2 = 10` and the positive `h` is `√10`, printed to four decimal places. The arithmetic midpoint 5.5 has unequal factors `11/2` and `20/11`. The coefficient 7.2 exceeds `√10`, putting `0.00072` in the second half between ticks -4 and -3.
# `d.as_tuple()` separates the sign, digit tuple and decimal exponent; `Decimal((sign, digits, exponent - k))` keeps every digit and shifts its place. For `45000`, the stored exponent is 0 and `k` is 4, so the new exponent is -4 and the coefficient is `4.5000`. The trailing zeros do not change its value.
# The `Decimal((sign, digits, exponent - k))` construction does not round. Decimal arithmetic uses a **context**, settings that include a precision limit, initially 28 significant digits. Significant digits run from the first nonzero digit through the last retained digit, including trailing zeros. A **method** is an operation called through an object: `d.scaleb(-k)` shifts the decimal exponent by `-k`, and `.normalize()` removes trailing zeros after rounding. Both can round to the context's precision. For the last, 29-digit input, `d.scaleb(-k).normalize()` would give `1E+1`, meaning `1 × 10^1 = 10`, while `k` remains 0. That changes the value and breaks the coefficient range. Our tuple construction keeps it exactly below 10. The separate float column rounds it to `1.0e+01`. Very large or small decimal inputs can also exceed the float's range; the exact column still comes from the decimal digits.

# %% [markdown]
# ## Step 10: a plot you can change: linear, quadratic, exponential
#
# The cell draws `n`, `n^2` and `2^n` on an ordinary axis and on a logarithmic axis, and prints what doubling `n` does.
#
# **Say it aloud:** "n squared is quadratic. Two to the n doubles at every input step: that fixed multiplication factor makes the growth exponential."
#
# **Predict first:** when `n` doubles from 8 to 16, by what factor does each count grow? Which curve is straight on the logarithmic axis?

# %%
n_max = 16   # <- edit me: integer from 6 through 40; try 6, 16, 40

show(f006._growth, n_max=n_max)
small, large = 8, 16   # <- edit me: integers with 1 <= small < large <= 40
print("linear factor:     ", Fraction(large, small))
print("quadratic factor:  ", Fraction(large ** 2, small ** 2))
print("exponential factor:", Fraction(2 ** large, 2 ** small))

# %% [markdown]
# **What to notice.** For `small = 8, large = 16`, doubling `n` gives factors 2, 4 and `2^8 = 256`: the last one depends on where you start. Other pairs compare those two inputs without requiring a doubling. With `n_max = 6` all three curves fit on the ordinary axis. At 8 the exponential reaches its top edge; at 9 it exceeds it. The title and axis label change when values leave the frame. With 40 the exponential dwarfs the others even on the logarithmic axis.
# Exponential growth in `n` has the form `C × b^n`, with fixed `C > 0` and `b > 1`. The presence of `n` somewhere inside an exponent is not enough: `2^(n^2)` has changing one-step multiplication factors. These plots show exact counts, not running times; elapsed time also needs a meaning and a measured rate for each unit of work.

# %% [markdown]
# ## Step 11: your own plot: where does 2^n overtake n^k?
#
# Choose an integer `k` from 2 through 26. The cell plots `n^k` and `2^n` on a logarithmic axis and marks the last `n` where the fixed power is still at least as large. This range keeps that crossing inside the search from 2 through 199: at `k = 26`, the last crossing is 198. At `k = 1` there is no crossing; larger powers can need a longer search.
#
# **Say it aloud:** "a fixed power can lead for a while; the doubling wins in the end."
#
# **Predict first:** for `k = 3`, guess the last `n` with `n^3 ≥ 2^n`.

# %%
k = 3   # <- edit me: integer from 2 through 26; try 2, 3, 5, 10

last = max(n for n in range(2, 200) if n ** k >= 2 ** n)
ns = list(range(1, last + 12))
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.semilogy(ns, [n ** k for n in ns], marker="s", linestyle="--", color="#E69F00", markeredgecolor="black",
            label=f"n^{k}")
ax.semilogy(ns, [2 ** n for n in ns], marker="^", linestyle=":", color="#D55E00", markeredgecolor="black",
            label="2^n")
ax.axvline(last, color="#777777", linestyle="-.", label=f"last n with n^{k} >= 2^n: {last}")
ax.set_xlabel("n")
ax.set_ylabel("count (logarithmic scale)")
ax.set_title(f"2^n overtakes n^{k} for good after n = {last}")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
plt.show()
print("last crossing:", last)

# %% [markdown]
# **What to notice.** For the tested `k`, at `n = 1` the exponential is larger: 2 against 1. From `n = 2` to the vertical line, the fixed power is at least as large; to the right the exponential is larger and pulls away. Larger `k` moves the line to the right: 4, 9, 22, 58 for `k` = 2, 3, 5, 10.
# The plot is a finite check. The lesson's ratio argument explains eventual overtaking for any fixed positive integer `k`: once the multiplier of `n^k` stays at most `3/2`, the ratio `2^n/n^k` grows by at least `4/3` per step. After `t` steps its growth factor is at least `(4/3)^t ≥ 1 + t/3`, which can overcome any finite initial deficit. The lesson derives that bound by expanding the product.
# First split the fraction: `(n + 1)/n = n/n + 1/n = 1 + 1/n`, allowed because `n ≥ 1` makes the denominator nonzero. For `k = 2`, the one-step multiplier is `(n + 1)^2/n^2 = ((n + 1)/n)^2 = (1 + 1/n)^2`. Expand the two factors: `(1 + 1/n)^2 = (1 + 1/n) + (1/n + 1/n^2) = 1 + 2/n + 1/n^2`. Both extra terms shrink toward zero. A fixed number `k` of factors gives finitely many such terms, so their sum also shrinks toward zero.
# Substitute the ratio's definition before simplifying: `R_(n+1)/R_n = (2^(n+1)/(n+1)^k)/(2^n/n^k)`. Dividing by a fraction multiplies by its reciprocal: this is `(2^(n+1)/(n+1)^k) × (n^k/2^n)`. Regroup to get `(2^(n+1)/2^n) × (n^k/(n+1)^k) = 2 × (n/(n+1))^k = 2/((n+1)/n)^k`. Every denominator is positive for `n ≥ 1`.

# %% [markdown]
# ## Step 12: the worked example with your model size
#
# The cell counts bytes for parameters, gradients and two optimizer arrays.
#
# **Say it aloud:** "two times ten to the seventh parameters times four bytes per parameter is eight times ten to the seventh bytes."
#
# **Predict first:** the total in MB for the lesson's numbers. Then double `parameters`: what happens to the total?

# %%
parameters = 2 * 10 ** 7   # <- edit me
bytes_per_value = 4        # <- edit me: 4 or 2
arrays = 4                 # <- edit me: parameters, gradients, two optimizer quantities

one_array = parameters * bytes_per_value
total = arrays * one_array
print(f"one array: {one_array:,} bytes ≈ {one_array:.1e} bytes (2 significant digits)")
print(f"total: {total:,} bytes ≈ {total / 10 ** 6:.0f} MB ≈ {total / 2 ** 20:.2f} MiB")

# %% [markdown]
# **What to notice.** Exactly 320 MB, or about 305.18 MiB, for the lesson's numbers. The scientific format keeps two significant digits: count from the first nonzero digit through the last retained digit, including a trailing zero. The MB and MiB columns are rounded to zero and two decimal places, so the labels use `≈` for editable inputs. The count is linear in the number of parameters: doubling the parameters doubles the total. It counts four arrays and nothing else.

# %% [markdown]
# ## Try it 1
#
# Simplify `2^7 × 2^3 / 2^6` to one power of 2 by the rules, then evaluate it.

# %%
value = Fraction(2 ** 7 * 2 ** 3, 2 ** 6)
print("by the rules: 2^(7+3-6) = 2^4 =", 2 ** 4)
print("by values:", value)
assert value == 2 ** 4

# %% [markdown]
# **Worked answer.** Product rule: `2^7 × 2^3 = 2^10`. Quotient rule: `2^10 / 2^6 = 2^4`. Value: 16. By values: `128 × 8 = 1024`, and `1024 ÷ 64 = 16`.

# %% [markdown]
# ## Try it 2
#
# Evaluate exactly: `5^(-2)`, `(1/2)^(-4)`, `(-2)^5`, `-2^2`, `9^0`.

# %%
answers = [Fraction(5) ** -2, Fraction(1, 2) ** -4, (-2) ** 5, -2 ** 2, 9 ** 0]
print([str(x) for x in answers])
assert answers == [Fraction(1, 25), 16, -32, -4, 1]

# %% [markdown]
# **Worked answer.** `5^(-2) = 1/25`. `(1/2)^(-4) = 1/(1/16) = 16`. `(-2)^5 = -32` (an odd number of negative factors). `-2^2 = -4` (the power first, then the negative). `9^0 = 1`.

# %% [markdown]
# ## Try it 3
#
# Trap `√10` between two numbers with one decimal place, by squaring candidates. Then check.

# %%
for text in ["3.1", "3.2"]:
    c = Fraction(text)
    print(f"{text}^2 = {float(c * c)}")
print("math.sqrt(10) =", math.sqrt(10))
assert Fraction("3.1") ** 2 < 10 < Fraction("3.2") ** 2

# %% [markdown]
# **Worked answer.** `3^2 = 9 < 10 < 16 = 4^2`, so the root is between 3 and 4. `3.1^2 = 9.61 < 10` and `3.2^2 = 10.24 > 10`, so `3.1 < √10 < 3.2`.

# %% [markdown]
# ## Try it 4
#
# Compute `(6 × 10^4) × (5 × 10^(-7))` and give the result in scientific notation with coefficient `c` satisfying `1 ≤ |c| < 10`.

# %%
c = 6 * 5
k = 4 + (-7)
print(f"before normalizing: {c} x 10^{k}")
while c >= 10:
    c = Fraction(c, 10)
    k = k + 1
print(f"normalized: {float(c)} x 10^{k}")
print("as floats:", f"{6e4 * 5e-7:.1e}")
assert (c, k) == (3, -2)

# %% [markdown]
# **Worked answer.** Coefficients: `6 × 5 = 30`. Exponents: `4 + (-7) = -3`. So `30 × 10^(-3)`. Move one factor of ten: `30 = 3 × 10^1`, giving `3 × 10^(-2) = 0.03`.

# %% [markdown]
# ## Try it 5
#
# A square table of scores has side 512 and 4 bytes per value. How many MiB is it? The side grows to 2048: by what factor does the storage grow, and what is the new size?

# %%
side_old, side_new = 512, 2048
old_mib = side_old ** 2 * 4 / 2 ** 20
new_mib = side_new ** 2 * 4 / 2 ** 20
print("old:", old_mib, "MiB   new:", new_mib, "MiB   factor:", new_mib / old_mib)
assert new_mib / old_mib == (side_new // side_old) ** 2

# %% [markdown]
# **Worked answer.** `512^2 = (2^9)^2 = 2^18` values, times 4 bytes is `2^20` bytes: exactly 1 MiB. The side grows by a factor of 4, so the count grows by `4^2 = 16`: 16 MiB.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/01_foundations/006_powers_roots_and_scale.md) and work its "More practice, fully worked" section on paper.
