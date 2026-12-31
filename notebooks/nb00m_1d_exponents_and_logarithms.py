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
# # Notebook 0m-1D: Exponents, roots and logarithms, one idea at a time
#
# Companion to [Math Foundations 1D: Exponents and logarithms](../tutorial/00_math_foundations_1d_exponents_and_logarithms.md).
# The lesson's code is `code/math/exp_log_steps.py`. It defines small functions (`power_by_loop`, `pattern_rows`, `doubling_rows`, `growth_rows`, `compound_rows`, `log_by_table`, `running_product`, `sum_of_logs`, `underflow_count`, `predicted_underflow_count`, `neg_log_rows`) and `show_...` functions that return the transcripts the lesson quotes. This notebook imports that file (nothing is copied) and calls those functions with numbers you can change.
#
# **What you can tinker with**
# - the base and the exponent of a power, with every multiplication printed
# - the exponents `m` and `n` in each exponent rule, checked on your numbers
# - the range of the "divide by the base" pattern that explains exponent 0 and negative exponents
# - the growth factor and number of steps of exponential growth and decay (plotted on linear and log axes)
# - the compounding counts that approach the number e (plotted, including where float arithmetic breaks down)
# - the base and the target of "which exponent?", found one decimal digit at a time
# - the probabilities whose product underflows to zero, and the log-sum that does not
# - the probability whose surprise is measured in nats and in bits
#
# Every value you can change is marked `# <- edit me`. Change it and re-run that cell (`Shift+Enter`).
#
# **Run time:** about two seconds on a laptop CPU. Nothing is written to disk.
#
# **How to use each step.** Before each code cell there is a plain-words description, a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper *before* you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code
#
# **Say it aloud:** "import exp-log-steps as `el`": "load the file; I will call its functions as `el.something`."

# %%
import sys
sys.path.insert(0, "../code/math")     # the lesson's script lives here

import math
from fractions import Fraction

import numpy as np
import matplotlib.pyplot as plt
import exp_log_steps as el
# %matplotlib inline

print("transcripts the lesson quotes:", ", ".join(el.SHOW), "and experiment")

# %% [markdown]
# **What to notice.** Each name is a table printed in the lesson. `print(el.SHOW["pattern"]())` reproduces it; the cells below do that where it helps, next to a version with your numbers.

# %% [markdown]
# ## L.1 Repeated multiplication: base, exponent, power
#
# `base ** exponent` with a positive whole exponent means: start from 1 and multiply by the base, `exponent` times. The **base** is the number being multiplied. The **exponent** counts the multiplications. The result is the **power**.
#
# **Say it aloud:** `2 ** 5` is "two to the fifth" or "two to the power five". `3 ** 2` is "three squared"; `3 ** 3` is "three cubed".
#
# **Predict first:** write the running result after each multiplication for the base and exponent below.

# %%
base = 2                               # <- edit me
exponent = 5                           # <- edit me: a whole number, 0 or more

result = 1
print(f"start: {result}")
for step in range(1, exponent + 1):
    print(f"multiplication {step}: {result} * {base} = {result * base}")
    result = result * base
print(f"{base} ** {exponent} = {result}   lesson's power_by_loop: {el.power_by_loop(base, exponent)}   Python's **: {base ** exponent}")

# %% [markdown]
# **What to notice.** The exponent is a *count of multiplications*, not a number that is multiplied. `2 ** 5` is not `2 * 5`.

# %% [markdown]
# ## L.2 Python's `**` and `pow`, and the `^` trap
#
# Python writes powers as `base ** exponent` or `pow(base, exponent)`. The symbol `^`, which many calculators use for powers, means something else in Python (bitwise exclusive-or), and integer operands can give an unintended number **without an error**. A float operand, such as `2.0 ^ 3`, raises `TypeError`.
#
# **Say it aloud:** `2 ** 3` is "two to the three". `2 ^ 3` in Python is "two xor three".
#
# **Predict first:** `**` groups from the right. What is `2 ** 3 ** 2`: is it `(2 ** 3) ** 2` or `2 ** (3 ** 2)`? What is `-2 ** 2`?

# %%
a, b, c = 2, 3, 2                      # <- edit me

print(f"{a} ** {b} = {a ** b}     pow({a}, {b}) = {pow(a, b)}     {a} ^ {b} = {a ^ b}   <- not a power")
print(f"{a} ** {b} ** {c} = {a ** b ** c}   ({a} ** {b}) ** {c} = {(a ** b) ** c}   {a} ** ({b} ** {c}) = {a ** (b ** c)}")
print(f"-{a} ** 2 = {-a ** 2}   (-{a}) ** 2 = {(-a) ** 2}   <- the minus sign is applied after the power")

# %% [markdown]
# **What to notice.** Three silent traps on three lines: `^` is not a power; a tower of `**` is read from the right; and a leading minus sign is applied *after* the power unless you add parentheses.

# %% [markdown]
# ## L.3 and L.7 Exponent 1, exponent 0, and negative exponents: one pattern
#
# Going **up** one step in the exponent multiplies by the base. So going **down** one step divides by the base. Follow that rule downward past 1: the exponent 1 gives the base itself, exponent 0 gives 1, and negative exponents keep dividing, giving `1 / base`, `1 / base**2`, and so on.
#
# **Say it aloud:** `2 ** 0` is "two to the zero", which is one. `2 ** -3` is "two to the minus three", which is one over two cubed.
#
# **Predict first:** continue the list `16, 8, 4, 2, ...` by dividing by 2 each time. What stands next to exponent 0? Next to exponent -3?

# %%
base, high, low = 2, 4, -3             # <- edit me (base must not be 0; try base 10, or a base of 3)

print(f"base {base}: each step down divides by {base}")
for exponent, value in el.pattern_rows(base, high, low):
    print(f"  {base} ** {exponent:<3} = {str(value):<8}  as a float: {float(value):g}   Python: {float(base) ** exponent:g}")
print("0 ** 0 in Python:", 0 ** 0, "  (a convention: the empty product)")
try:
    el.power_by_loop(0, -1)
except ZeroDivisionError as err:
    print("0 ** -1 -> ZeroDivisionError:", err)

# %% [markdown]
# **What to notice.** Nothing special is decided for exponent 0 or for negative exponents; they are forced by "each step down divides by the base". A negative exponent never makes a number negative. It makes a **reciprocal**.

# %% [markdown]
# ## L.4, L.5 and L.6 The exponent rules: add, subtract, multiply
#
# Because an exponent counts multiplications:
# - **product rule**: `b**m * b**n = b**(m + n)` (m copies and then n more copies);
# - **quotient rule**: `b**m / b**n = b**(m - n)` (n of the copies cancel);
# - **power of a power**: `(b**m)**n = b**(m * n)` (n groups of m copies);
# - **power of a product**: `(a * b)**n = a**n * b**n`.
#
# **Say it aloud:** "b to the m, times b to the n, equals b to the m plus n."
#
# **Predict first:** write each right-hand side for the numbers below before running. Then decide: is `b**m + b**n` equal to `b**(m + n)`?

# %%
b, m, n = 2, 5, 3                      # <- edit me (try a negative n, or n larger than m)
a = 3                                  # <- edit me: second base for the last rule

B, A = Fraction(b), Fraction(a)        # exact fractions, so negative exponents show no rounding
print(f"product rule : {b}**{m} * {b}**{n} = {B ** m} * {B ** n} = {B ** m * B ** n}    {b}**({m}+{n}) = {B ** (m + n)}")
print(f"quotient rule: {b}**{m} / {b}**{n} = {B ** m} / {B ** n} = {B ** m / B ** n}    {b}**({m}-{n}) = {B ** (m - n)}")
print(f"power of power: ({b}**{m})**{n} = {(B ** m) ** n}    {b}**({m}*{n}) = {B ** (m * n)}")
print(f"power of product: ({a}*{b})**{n} = {(A * B) ** n}    {a}**{n} * {b}**{n} = {A ** n * B ** n}")
print(f"NOT a rule: {b}**{m} + {b}**{n} = {B ** m + B ** n}   but {b}**({m}+{n}) = {B ** (m + n)}")
print(f"NOT a rule: ({a}+{b})**{n} = {(A + B) ** n}   but {a}**{n} + {b}**{n} = {A ** n + B ** n}")

# %% [markdown]
# **What to notice.** The rules connect *multiplying* powers with *adding* exponents. Nothing simple happens when you **add** powers. This "multiplication becomes addition" is exactly what a logarithm exploits later.

# %% [markdown]
# ## L.8 and L.9 Powers of ten (scientific notation) and powers of two (bits)
#
# **Scientific notation** writes a number as a value between 1 and 10 times a power of ten. Python prints and reads it as `3.2e-05`, meaning `3.2 * 10**-5`. **Powers of two** count what `n` bits can distinguish: `n` bits have `2**n` different patterns.
#
# **Say it aloud:** `3e-4` is "three times ten to the minus four", or "three e minus four". `2 ** 10` is "two to the ten", about a thousand.
#
# **Predict first:** write the number below in scientific notation. How many different values fit in 8 bits? In 16?

# %%
number = 0.00032                       # <- edit me
bit_counts = [1, 2, 8, 10, 16, 32]     # <- edit me

exponent10 = math.floor(math.log10(abs(number)))
print(f"{number} = {number / 10 ** exponent10:g} * 10**{exponent10}    Python writes it as {number:e}")
print(f"learning rate 3e-4 = {3e-4}   a million = 1e6 = {int(1e6)}")
for bits in bit_counts:
    print(f"{bits:>3} bits: 2**{bits} = {2 ** bits:,} patterns; largest unsigned value {2 ** bits - 1:,}")

# %% [markdown]
# **What to notice.** The exponent of ten says how many places the decimal point moves, to the left for a negative exponent. Each extra bit doubles the number of patterns.

# %% [markdown]
# ## L.10 Roots undo powers; fractional exponents
#
# The square root of `y` is the number whose square is `y`. By the power-of-a-power rule, `(y ** (1/2)) ** 2 = y ** 1 = y`, so the exponent `1/2` *is* the square root, and `1/n` is the n-th root.
#
# **Say it aloud:** `y ** 0.5` is "y to the one half", the square root of y. `y ** (1/3)` is "the cube root of y".
#
# **Predict first:** what is `64 ** (1/2)`? `64 ** (1/3)`? `64 ** (2/3)`?

# %%
y = 64                                 # <- edit me
roots = [2, 3, 6]                      # <- edit me

for n in roots:
    r = y ** (1 / n)
    print(f"{y} ** (1/{n}) = {r!r}   raised back to the power {n}: {r ** n!r}   rounded: {round(r, 9)}")
print(f"{y} ** (2/3) = {y ** (2 / 3)!r}  approximately (rounded cube root) squared: {round(y ** (1 / 3), 9) ** 2}")
print(f"math.sqrt({y}) = {math.sqrt(y)}   math.isqrt({y}) = {math.isqrt(y)}   (-8) ** (1/3) in Python = {(-8) ** (1 / 3):.4f}")

# %% [markdown]
# For a positive base, powers with irrational exponents are defined by limits of powers with fractional exponents: use closer and closer fractions, and take the value their powers approach. This extends the exponent rules to all real exponents (lesson L.10).
#
# **What to notice.** Fractional powers are computed in floating point, so a root that "should" be a whole number can come back a hair off; print with `!r` to see it. A fractional power of a negative number gives a complex number in Python, not the negative real root you might expect.

# %% [markdown]
# ## L.11 Exponential growth and decay
#
# **Linear** growth adds the same amount each step. **Exponential** growth *multiplies* by the same factor each step. With a factor above 1 the values explode; with a factor between 0 and 1 they decay toward zero, halving (for a factor of one half) again and again.
#
# **Say it aloud:** "ten n is linear, n squared is quadratic, two to the n is exponential."
#
# **Predict first:** from which `n` on is `2 ** n` larger than `n ** 2` for good? Larger than `10 * n`?

# %%
ns = [1, 2, 3, 4, 5, 6, 7, 8, 10, 20, 30]      # <- edit me

print(f"{'n':>3}  {'10*n':>5}  {'n**2':>5}  {'2**n':>15}")
for n, lin, quad, exp in el.growth_rows(ns):
    print(f"{n:>3}  {lin:>5}  {quad:>5}  {exp:>15,}")
print("2**n stays ahead of n**2 from n =", el.first_n_where_exponential_stays_ahead(lambda m: m * m), "(checked up to 200)")
print("2**n stays ahead of 10*n from n =", el.first_n_where_exponential_stays_ahead(lambda m: 10 * m), "(checked up to 200)")

# %% [markdown]
# **What to notice.** For small `n` the exponential is not the largest of the three. It overtakes and then leaves the others behind without limit. The picture below shows it; the lesson's figure is the same idea with fixed numbers.

# %%
factor = 2.0                           # <- edit me: growth factor per step (try 1.1, or 0.5 for decay)
n_max = 20                             # <- edit me
others = {"10*n (linear)": lambda n: 10 * n, "n**2 (quadratic)": lambda n: n ** 2}   # <- edit me

xs = np.arange(1, n_max + 1)
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
for ax, scale in zip(axes, ("linear", "log")):
    for label, rule in others.items():
        ax.plot(xs, rule(xs), "o--", ms=3, label=label)
    ax.plot(xs, factor ** xs, "o-", ms=3, label=f"{factor:g}**n (exponential)")
    ax.set(yscale=scale, xlabel="n", title=f"{scale} y-axis"); ax.grid(True, which="both", lw=0.3)
axes[0].legend(fontsize=8); plt.tight_layout(); plt.show()
print(f"at n = {n_max}: {factor:g}**n = {factor ** n_max:,.6g};  each step multiplies by {factor:g}, "
      f"so log10 rises by {math.log10(factor):+.4f} per step")

# %% [markdown]
# **What to notice.** On the log axis the exponential is a straight line, and its steepness is the logarithm of the growth factor. The linear and quadratic curves bend over and flatten on that axis. Set `factor = 0.5`: the straight line now slopes downward. That is exponential decay.

# %%
print(el.show_doubling())

# %% [markdown]
# **What to notice.** Doubling ten times reaches about a thousand; halving ten times undoes it exactly. Ten doublings for a factor of about a thousand is a rule of thumb worth memorising.

# %% [markdown]
# ## L.12 The number e from compound growth
#
# Grow by 100% in one step: the factor is `(1 + 1) ** 1`. Split the same growth into `n` smaller steps of `1/n` each, compounding every time: the factor is `(1 + 1/n) ** n`. As `n` grows this approaches a fixed number, **e**.
#
# **Say it aloud:** "one plus one over n, all to the n." "e is about two point seven one eight."
#
# **Predict first:** does `(1 + 1/n) ** n` keep growing without limit as `n` grows, or does it level off? What might go wrong on a computer for a gigantic `n`?

# %%
ns = [1, 2, 10, 100, 1000, 10 ** 6, 10 ** 9, 10 ** 12, 10 ** 15, 10 ** 16]   # <- edit me

print(f"{'n':>17}  {'stored (1+1/n)-1':>22}  {'(1+1/n)**n':>19}  {'distance from e':>16}")
rows = el.compound_rows(ns)
for n, offset, scaled, value in rows:
    print(f"{n:>17}  {offset!r:>22}  {value!r:>19}  {abs(value - math.e):>16.3e}")
print("math.e =", repr(math.e))

fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2))
ax[0].semilogx([r[0] for r in rows], [r[3] for r in rows], "o-")
ax[0].axhline(math.e, color="#c2541b", ls="--", label="e")
ax[0].set(xlabel="n (log axis)", title="(1 + 1/n)**n"); ax[0].legend(); ax[0].grid(True, lw=0.3)
ax[1].loglog([r[0] for r in rows], [max(abs(r[3] - math.e), 1e-17) for r in rows], "o-")
ax[1].set(xlabel="n (log axis)", title="distance from e (log axis)"); ax[1].grid(True, which="both", lw=0.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The values level off at e. The distance from e shrinks steadily at first, then *grows again* for very large `n`: the computer cannot store `1 + 1/n` exactly, the "stored offset" column drifts away from the true `1/n`, and that tiny error is raised to an enormous power. At the largest `n` the stored offset is 0 and the result collapses to 1. The mathematics is fine; the float arithmetic is the limit. For a small positive stored offset d, `(1+d)**n = ((1+d)**(1/d))**(n*d)`. The inner power approaches e as d approaches zero, so for bounded n*d the full power is close to `exp(n*d)`. If d is zero, the power is exactly 1.

# %% [markdown]
# ## L.13 The logarithm asks "which exponent?"
#
# `log_b(y)` is the answer to: **to which exponent must I raise `b` to get `y`?** So `log2(8) = 3` because `2 ** 3 = 8`. When the answer is not a whole number you can still find it digit by digit: take the largest whole exponent that does not overshoot, then add tenths, then hundredths, each time stopping just before the power exceeds `y`. The lesson's `log_by_table` does exactly this for a base above 1 and a target at least 1. For a smaller positive target, use its reciprocal and negate the log. For a base between 0 and 1, use its reciprocal and negate the log; apply both steps if needed.
#
# **Say it aloud:** `log2(10)` is "log base two of ten": the exponent that turns two into ten.
#
# **Predict first:** `2 ** 3 = 8` and `2 ** 4 = 16`. Between which two whole numbers does `log2(10)` lie? Closer to which?

# %%
base = 2.0                             # <- edit me: a base above 1 (try 10.0 or math.e)
y = 10.0                               # <- edit me: a target of 1 or more
decimals = 4                           # <- edit me: how many decimal digits to find

print("table of whole powers:", ", ".join(f"{base:g}**{k} = {v:g}" for k, v in el.power_table(base, range(0, 6))))
estimate, trace = el.log_by_table(base, y, decimals)
for place, (x, power) in enumerate(trace):
    print(f"  {base:g} ** {float(x):<8.{place}f} = {power:<12.6f} (still <= {y:g}; one more step of {10 ** -place:g} would overshoot)")
print(f"so log base {base:g} of {y:g} is between {float(estimate)} and {float(estimate + Fraction(1, 10 ** decimals))}")
print(f"math.log({y:g}, {base:g}) = {math.log(y, base)!r};   check: {base:g} ** that = {base ** math.log(y, base)!r}")

# %% [markdown]
# **What to notice.** No logarithm function was used to find those digits, only powers and comparisons. A logarithm is an exponent. `math.log` simply finds it faster.
#
# ### Picture: the logarithm on a graph
#
# Read the exponential curve "backwards": start at the height `y` on the vertical axis, go across to the curve, and drop down to the horizontal axis. Where you land is the logarithm.

# %%
base, y = 2.0, 10.0                    # <- edit me

x_answer = math.log(y, base)
xs = np.linspace(-1, max(x_answer + 1, 2), 200)
fig, ax = plt.subplots(figsize=(5.6, 3.6))
ax.plot(xs, base ** xs, label=f"y = {base:g}**x")
ax.plot([xs[0], x_answer], [y, y], "--", color="#c2541b")
ax.plot([x_answer, x_answer], [0, y], "--", color="#c2541b")
ax.plot(x_answer, y, "o", color="#c2541b", label=f"({x_answer:.4f}, {y:g})")
ax.set(xlabel="x (the exponent)", ylabel="y (the power)", title=f"log base {base:g} of {y:g} = {x_answer:.4f}")
ax.grid(True, lw=0.3); ax.legend(); plt.show()

# %% [markdown]
# ## L.14 and L.15 The log rules, and change of base
#
# Each exponent rule, read as a statement about exponents, is a log rule:
# - `log(x * y) = log(x) + log(y)` (multiplying powers adds exponents);
# - `log(x / y) = log(x) - log(y)`;
# - `log(x ** k) = k * log(x)`.
#
# **Change of base:** logs to different bases differ only by a constant factor: `log_b(x) = log(x) / log(b)`. Floating logarithms can round across integer boundaries. For exact digit counts of the positive integers here, use `len(str(n))` in decimal or `n.bit_length()` in binary.
#
# **Say it aloud:** "the log of a product is the sum of the logs." `ln` is "natural log" (base e); in Python it is `math.log`.
#
# **Predict first:** is `log(x + y)` equal to `log(x) + log(y)`?

# %%
x, y, k = 8.0, 32.0, 3                 # <- edit me (positive numbers)
b = 2.0                                # <- edit me: the base for the change-of-base line

print(f"log(x*y) = {math.log(x * y):.6f}    log(x) + log(y) = {math.log(x) + math.log(y):.6f}")
print(f"log(x/y) = {math.log(x / y):.6f}    log(x) - log(y) = {math.log(x) - math.log(y):.6f}")
print(f"log(x**k) = {math.log(x ** k):.6f}    k * log(x) = {k * math.log(x):.6f}")
print(f"NOT a rule: log(x + y) = {math.log(x + y):.6f}  but log(x) + log(y) = {math.log(x) + math.log(y):.6f}")
print(f"change of base: log base {b:g} of {x:g} = ln({x:g}) / ln({b:g}) ≈ {math.log(x):.6f} / {math.log(b):.6f} ≈ {math.log(x) / math.log(b):.6f}")
print(f"the three logs of {x:g}: ln = {math.log(x):.6f}, log2 = {math.log2(x):.6f}, log10 = {math.log10(x):.6f};  "
      f"log2 / ln = 1 / ln(2) ≈ {1 / math.log(2):.6f}")

# %%
xs = np.linspace(0.05, 16, 400)        # <- edit me: the range that is plotted
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for name, fn in (("ln x (base e)", np.log), ("log2 x", np.log2), ("log10 x", np.log10)):
    ax.plot(xs, fn(xs), label=name)
ax.axhline(0, color="#666666", lw=0.8); ax.axvline(1, color="#999999", ls=":", lw=0.8)
ax.set(xlabel="x", title="three logarithms: the same curve, stretched vertically"); ax.grid(True, lw=0.3); ax.legend(); plt.show()
print("all three are 0 at x = 1:", math.log(1), math.log2(1), math.log10(1))

# %% [markdown]
# **What to notice.** All three curves cross zero at `x = 1`, are negative below 1, and rise ever more slowly. They are one curve stretched by a constant, which is why the choice of base changes units (nats, bits) but never which of two numbers has the larger log.

# %% [markdown]
# ## L.16 and the Do block: multiplying many probabilities underflows; adding logs does not
#
# The probability of a word sequence is the product of the probabilities of its observed words, each conditioned on all preceding words. A float cannot hold a positive number below a certain tiny size (the cell prints it). Underflow can produce a nonzero **subnormal** value with reduced precision, or zero. A long running product can round to `0.0` or stop changing at a positive subnormal value. The fix: instead of multiplying the probabilities, **add their logarithms**. By the product rule the sum of logs is the log of the product, and it is an ordinary-sized negative number.
#
# **Say it aloud:** "the log of the product is the sum of the logs."
#
# **Predict first:** the four probabilities below are repeated 100 times (400 factors). Will the float product survive? Roughly what power of ten is the true product?

# %%
group = [0.1, 0.2, 0.05, 0.3]          # <- edit me: one group of probabilities
repeats = 100                          # <- edit me: how many times the group is repeated

probs = group * repeats
products = el.running_product(probs)
first_zero = next((i for i, v in enumerate(products, 1) if v == 0.0), None)
total = el.sum_of_logs(probs)
log10_total = total / math.log(10)
print("smallest positive float (math.ulp(0.0)):", math.ulp(0.0))
print(f"{len(probs)} factors; product after 4: {products[3]!r}; after {len(probs) // 2}: {products[len(probs) // 2 - 1]!r}; after all: {products[-1]!r}")
print("first factor count where the float product is exactly 0.0:", first_zero)
print(f"sum of natural logs: {total!r}   the same in base 10: {log10_total!r}")
print(f"so the true product is about {10 ** (log10_total - math.floor(log10_total)):.4f}e{math.floor(log10_total)}")

running_logs = np.cumsum(np.log(probs)) / math.log(10)
with np.errstate(divide="ignore"):
    float_logs = np.log10(np.array(products))
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(range(1, len(probs) + 1), running_logs, label="sum of logs (base 10): always fine")
ax.plot(range(1, len(probs) + 1), float_logs, "--", label="log10 of the float product: stops when it hits 0.0")
ax.axhline(math.log10(math.ulp(0.0)), color="#c2541b", ls=":", label="smallest positive float")
ax.set(xlabel="number of factors", ylabel="log10 of the product"); ax.grid(True, lw=0.3); ax.legend(fontsize=8); plt.show()

# %% [markdown]
# **What to notice.** The two curves agree until the product reaches the smallest float; then the dashed one stops, because the product has become 0.0 and has no logarithm. The sum of logs carries on in a straight line. Every language-model loss is computed with logs for this reason.
#
# The lesson's experiment predicts, with a logarithm, when an exact product of equal factors `p`, rounded only once, reaches zero. It then compares that baseline with a loop that rounds after each multiplication.

# %%
ps = [0.5, 0.3, 0.1, 0.01, 0.001, 0.6, 0.9]    # <- edit me: each strictly between 0 and 1

print(el.show_experiment(ps))
p = ps[0]
print(f"worked prediction for p = {p}: need p**k <= 2**{el.HALF_SMALLEST_SUBNORMAL_LOG2};  "
      f"k >= {-el.HALF_SMALLEST_SUBNORMAL_LOG2} * ln(2) / ln(1/{p}) = {-el.HALF_SMALLEST_SUBNORMAL_LOG2 * math.log(2) / -math.log(p):.3f}"
      f"  -> k = {el.predicted_underflow_count(p)}")

# %% [markdown]
# **What to notice.** Solving for an exponent `k` is what logarithms are for, and the prediction matches the count for small `p`. For `p` above one half the product can get stuck at a positive subnormal value instead of reaching zero, because the next multiplication rounds back to the same float. The table reports "never" only after checking that equality. If the product is still decreasing at the cap, it reports that instead; try `p = 0.99`.

# %% [markdown]
# ## L.17 Logs below one, at zero and of negative numbers
#
# - For `0 < x < 1` the log is **negative** (a negative exponent is needed to make a number below 1).
# - `log(1) = 0` in every base.
# - `log(0)` does not exist: no exponent makes a positive base equal to zero. As `x` approaches 0, the log falls without bound.
# - Logs of negative numbers do not exist among the real numbers.
#
# **Say it aloud:** "log of zero is undefined; it tends to minus infinity."
#
# **Predict first:** what do `math.log(0)` and `np.log(0.0)` do? Are they the same?

# %%
inputs = [1.0, 0.5, 0.1, 1e-10, 1e-300, 0.0, -1.0]     # <- edit me

for x in inputs:
    try:
        plain = f"{math.log(x):.4f}"
    except ValueError as err:
        plain = f"ValueError: {err}"
    with np.errstate(divide="ignore", invalid="ignore"):
        numpy_value = np.log(np.float64(x))
    print(f"x = {x:<8g} math.log -> {plain:<32} np.log -> {numpy_value}")
tiny = 1e-12                           # <- edit me: a small floor added before the log
print(f"a common guard: log(p + {tiny:g}) at p = 0 gives {math.log(0.0 + tiny):.4f} instead of an error")

# %% [markdown]
# **What to notice.** `math.log` stops with an error. NumPy returns `-inf` or `nan` and keeps going, and those values then spread through every later calculation. If a loss prints as `inf` or `nan`, a log of zero or of a negative number is the first thing to look for.

# %% [markdown]
# ## L.18 Nats and bits
#
# The **surprise** of an event with probability `p` is `-log(p)`: zero when `p = 1`, larger the smaller `p` is. Measured with the natural log the unit is the **nat**; with log base 2 it is the **bit**. They differ by the constant factor `ln 2`. `exp` of the surprise in nats gives back `1/p`, the "one in how many" reading.
#
# **Say it aloud:** "minus log p" is "the negative log-probability", or "the surprise". "One bit is the surprise of a fair coin flip."
#
# **Predict first:** how many bits of surprise does `p = 0.5` carry? `p = 0.25`? Which is larger for the same `p`: the number of nats or the number of bits?

# %%
ps = [0.9, 0.5, 0.25, 0.1, 0.01]       # <- edit me

print(f"{'p':>6}  {'-ln p (nats)':>13}  {'-log2 p (bits)':>15}  {'bits / nats':>11}  {'exp(nats) = 1/p':>16}")
for p, nats, bits, one_in in el.neg_log_rows(ps):
    print(f"{p:>6}  {nats:>13.4f}  {bits:>15.4f}  {bits / nats:>11.4f}  {one_in:>16.4f}")
print(f"1 / ln(2) = {1 / math.log(2):.4f}   so bits = nats / ln(2) and nats = bits * ln(2) = bits * {math.log(2):.4f}")

grid = np.linspace(0.005, 1, 300)
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(grid, -np.log(grid), label="-ln p (nats)")
ax.plot(grid, -np.log2(grid), label="-log2 p (bits)")
ax.plot(ps, [-math.log(p) for p in ps], "o", color="black", ms=4)
ax.set(xlabel="probability p given to what actually happened", ylabel="surprise", title="surprise falls to 0 as p rises to 1")
ax.grid(True, lw=0.3); ax.legend(); plt.show()

# %% [markdown]
# **What to notice.** The curve is steep near `p = 0`: being confidently wrong costs far more than being mildly unsure. This curve is the loss used to train every model in this course.

# %% [markdown]
# ## L.19 Where this shows up later
#
# Three places, each in a few lines you can change:
# 1. **Softmax** turns scores into probabilities with `exp`: `p_i = exp(s_i) / sum of exp(s_j)`.
# 2. **Cross-entropy loss** is the surprise `-ln p` of the correct answer.
# 3. **Perplexity** is `exp` of the average loss in nats. For one observed answer it is `1/p`: that answer receives the same probability as one under a uniform choice among that many options. It does not describe uncertainty across the whole distribution. Over several answers it is the **geometric mean** of `1/p`: multiply the reciprocals and take the n-th root. The log rules give `exp(sum(ln(1/p_i))/n) = (product of 1/p_i)**(1/n)`.
#
# **Say it aloud:** "softmax of the scores"; "the loss is minus log of the probability of the right answer"; "perplexity is e to the average loss".
#
# **Predict first:** if every score is equal, what probability does each of the four options get, and what is the perplexity?

# %%
scores = [2.0, 1.0, 0.0, -1.0]         # <- edit me: one score per option (try four equal scores)
correct = 0                            # <- edit me: the index of the right answer

exps = [math.exp(s) for s in scores]
probs = [e / sum(exps) for e in exps]
for i, (s, e, p) in enumerate(zip(scores, exps, probs)):
    print(f"option {i}: score {s:>5}   exp(score) = {e:>8.4f}   probability ≈ {e:.4f} / {sum(exps):.4f} ≈ {p:.4f}")
loss = -math.log(probs[correct])
print(f"loss = -ln(p[{correct}]) ≈ {loss:.4f} nats ≈ {loss / math.log(2):.4f} bits;   perplexity = exp(loss) ≈ {math.exp(loss):.4f}")
print(f"adding the same number to every score changes nothing: "
      f"{[round(math.exp(s + 5) / sum(math.exp(t + 5) for t in scores), 4) for s in scores]}")

# %% [markdown]
# **What to notice.** Softmax depends only on *differences* between scores, by the quotient rule: `exp(s + c) / exp(t + c) = exp(s - t)`. A difference of 1 in score is always a factor of e in probability.

# %% [markdown]
# ## Try it
#
# For each exercise, **write your prediction first**, then run the answer cell.
#
# ### Try 1: simplify with the exponent rules, then check
# Simplify `(2**3 * 2**-5) ** 2 / 2**-1` to a single power of 2.

# %%
m, n, outer, bottom = 3, -5, 2, -1     # <- edit me
single = (m + n) * outer - bottom      # add inside the product, multiply for the outer power, subtract for the division
value = (Fraction(2) ** m * Fraction(2) ** n) ** outer / Fraction(2) ** bottom
print(f"exponent: ({m} + {n}) * {outer} - ({bottom}) = {single};   2**{single} = {Fraction(2) ** single};   direct calculation: {value}")

# %% [markdown]
# ### Try 2: how many doublings?
# A quantity doubles each step. How many steps until it has grown a million-fold? Answer with a logarithm, then confirm with a loop.

# %%
target, factor = 1_000_000, 2          # <- edit me
exact = math.log(target) / math.log(factor)
steps, value = 0, 1
while value < target:
    value, steps = value * factor, steps + 1
print(f"log base {factor} of {target:,} = {exact:.4f}  -> {math.ceil(exact)} steps;   the loop needed {steps} steps and reached {value:,}")

# %% [markdown]
# ### Try 3: find a logarithm digit by digit, by hand first
# Find `log10(2)` to three decimals using only powers of ten. (Hint: the lesson's helper needs a target of at least 1, so find `log10(20)` and subtract 1.)

# %%
decimals = 3                           # <- edit me
estimate, trace = el.log_by_table(10.0, 20.0, decimals)
for x, power in trace:
    print(f"  10 ** {float(x):<6} = {power:.5f}")
print(f"log10(20) is about {float(estimate)}, so log10(2) = log10(20) - log10(10) is about {float(estimate - 1)};   math.log10(2) = {math.log10(2):.6f}")

# %% [markdown]
# ### Try 4: a sentence probability that underflows
# A model gives each of 300 observed tokens probability 0.05 conditioned on the preceding tokens. Predict whether the float product is 0.0, and compute the average loss per token and the perplexity from the log-sum.

# %%
p_token, n_tokens = 0.05, 300          # <- edit me
probs = [p_token] * n_tokens
product = el.running_product(probs)[-1]
log_sum = el.sum_of_logs(probs)
print(f"float product: {product!r}   (exact product rounded once would first reach 0.0 at factor {el.predicted_underflow_count(p_token)})")
print(f"sum of logs: {log_sum:.4f};  average loss per token: {-log_sum / n_tokens:.4f} nats;  perplexity = 1 / p ≈ {math.exp(-log_sum / n_tokens):.4f}")

# %% [markdown]
# ### Try 5: the half-life of a decaying learning rate
# A learning rate is multiplied by 0.97 every epoch. After how many epochs has it halved? Is that number the same wherever you start?

# %%
decay, start_lr = 0.97, 3e-4           # <- edit me
half_life = math.log(0.5) / math.log(decay)
print(f"solve decay**k = 0.5:  k = ln(0.5) / ln({decay}) = {half_life:.3f} epochs")
for k in (0, math.ceil(half_life), 2 * math.ceil(half_life)):
    print(f"  after {k:>3} epochs: lr = {start_lr * decay ** k:.3e}   (fraction of the start: {decay ** k:.4f})")

# %% [markdown]
# **Where next.** Return to the lesson and its "Act" block: record your prediction for the Do experiment and defend it. Then go back to [Math Foundations 1](../tutorial/00_math_foundations_1_numbers_algebra_functions.md).
