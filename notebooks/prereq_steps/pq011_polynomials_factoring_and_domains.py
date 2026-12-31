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
# # Prereq 011 workbench: polynomials, factoring, and rational domains
#
# Companion to [lesson 011](../../prereq/lessons/02_algebra/011_polynomials_factoring_and_domains.md).
# The notebook follows the lesson's order. Nothing is copied from the lesson's checker; every cell is a small
# program you can change.
#
# **What you can change** (every such value is marked `# <- edit me`)
# - the coefficient lists of the polynomials that are evaluated, added and multiplied
# - the numbers `b` and `c` of the quadratic `x² + bx + c` that the search tries to factor
# - the two numbers `r` and `s` of the plotted quadratic `(x + r)(x + s)`
# - the inputs at which the rational expression is evaluated
# - how close to the excluded input 3 the float experiment goes
#
# **How to use each step.** Before each code cell: what the cell does, a **Say it aloud** line, and a
# **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice**
# says what the output means.
#
# **Run time:** a few seconds. The only files written are pictures in a temporary folder that is deleted at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# The cell loads the standard library pieces, NumPy, Matplotlib and SymPy, and then loads the lesson's figure
# script `code/prereq_steps/figures/f011.py` by searching upward from the current folder.
#
# **Say it aloud.** "Import Fraction from fractions; import NumPy as np; find the figure script and load it under
# the name figures."
#
# **Predict first.** The last line prints the names of the pictures the script can draw. How many figures does the
# lesson show?

# %%
import importlib.util
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy
from IPython.display import Image, display
from numpy.polynomial import polynomial as P

here = Path.cwd()
script = None
for folder in [here, *here.parents]:
    candidate = folder / "code" / "prereq_steps" / "figures" / "f011.py"
    if candidate.exists():
        script = candidate
        break
spec = importlib.util.spec_from_file_location("f011", script)
figures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figures)

picture_folder = tempfile.TemporaryDirectory(prefix="pq011_")
pictures = {path.name: path for path in figures.make(Path(picture_folder.name))}
# The figure script switches Matplotlib to a file-only mode. The next line switches back, so that the plots
# drawn by later cells appear inside the notebook.
get_ipython().run_line_magic("matplotlib", "inline")
print(sorted(pictures))

# %% [markdown]
# **What to notice.** Five file names. They were drawn a moment ago, into a temporary folder, by the same script
# that made the pictures in the lesson. Later cells show them one at a time.

# %% [markdown]
# ## Step 1: a polynomial is a list of coefficients
#
# The cell stores `3x² - 5x + 2` as the list `[2, -5, 3]` (lowest power first), evaluates it term by term at one
# input, and finds the degree. The leading coefficient is the coefficient of the highest power with a nonzero
# coefficient: here it is 3, the last nonzero entry of the list.
#
# **Say it aloud.** "For each k, the term is coefficient k times x to the power k; add the terms."
#
# **Predict first.** With `x = 4`, what are the three terms, and what is their sum? Do it by hand first.

# %%
coeffs = [2, -5, 3]   # <- edit me: constant term first, then the coefficient of x, then of x**2, ...
x = 4                 # <- edit me

total = 0
for k in range(len(coeffs)):
    term = coeffs[k] * x**k
    print("k =", k, "| coefficient", coeffs[k], "| x**k =", x**k, "| term =", term)
    total = total + term
print("value:", total)

degree = None
for k in range(len(coeffs)):
    if coeffs[k] != 0:
        degree = k
print("degree:", degree)

# %% [markdown]
# **What to notice.** The terms are 2, −20 and 48, and the value is 30, as in the lesson's by-hand calculation.
# Now change `coeffs` to `[2, -5, 3, 0]`: the value and the degree stay the same, because a zero coefficient adds
# nothing. Change it to `[0, 0, 0]`: the degree prints `None`, which matches the convention that the zero polynomial
# has no degree.

# %% [markdown]
# ## Step 2: adding polynomials adds like coefficients
#
# The cell adds and subtracts two coefficient lists position by position, then shows the lesson's bar chart.
#
# **Say it aloud.** "The coefficient of each power in the sum is the sum of the coefficients of that power."
#
# **Predict first.** For `p = 3x² - 5x + 2` and `q = x² + 2x - 7`, write the three coefficients of `p + q` and of
# `p - q`.

# %%
p = [2, -5, 3]   # <- edit me (keep the two lists the same length; pad with zeros if needed)
q = [-7, 2, 1]   # <- edit me

total = []
difference = []
for k in range(len(p)):
    total.append(p[k] + q[k])
    difference.append(p[k] - q[k])
print("p + q, lowest power first:", total)
print("p - q, lowest power first:", difference)
print("NumPy agrees:", (np.array(p) + np.array(q)).tolist(), (np.array(p) - np.array(q)).tolist())
display(Image(filename=str(pictures["011_like_terms.png"])))

# %% [markdown]
# **What to notice.** `[-5, -3, 4]` is `4x² - 3x - 5` and `[9, -7, 2]` is `2x² - 7x + 9`. In the chart, each green
# bar is the sum of the two bars beside it, inside one power. The chart shows the lesson's two polynomials even if
# you edit `p` and `q`.

# %% [markdown]
# ## Step 3: multiplying is every term times every term
#
# The cell multiplies two coefficient lists with two loops and compares with NumPy's `polymul`. Then it shows the
# area picture. The left drawing assumes `x > 0`; at `x = 0` its pieces with side x have zero area.
# For negative x the literal lengths do not apply, but the polynomial identity still holds by distributivity.
#
# **Say it aloud.** "The term at position i times the term at position j lands at position i plus j, because
# exponents add."
#
# **Predict first.** For `(2x - 3)(x + 4)`: how many products are there, and which two of them are like terms?

# %%
first = [-3, 2]    # <- edit me: 2x - 3
second = [4, 1]    # <- edit me: x + 4

product = [0] * (len(first) + len(second) - 1)
for i in range(len(first)):
    for j in range(len(second)):
        piece = first[i] * second[j]
        product[i + j] = product[i + j] + piece
        print("position", i, "times position", j, "->", piece, "into position", i + j, "| so far", product)
print("product, lowest power first:", product)
print("NumPy polymul:              ", P.polymul(first, second).tolist())
display(Image(filename=str(pictures["011_area_model.png"])))

# %% [markdown]
# **What to notice.** Four products; the two that land in position 1 (−3 and 8) combine to 5. The result
# `[-12, 5, 2]` is `2x² + 5x - 12`. Try `first = [3, 1]`, `second = [3, 1]` to get `(x + 3)²`: the middle entry is
# 6, the two striped rectangles of the left picture.

# %% [markdown]
# ## Step 4: the square of a sum is not the sum of the squares
#
# The cell tabulates `(x + a)²`, the wrong formula `x² + a²` and the right formula `x² + 2ax + a²`.
# It also checks the square of a difference. Start from `(u - v)² = (u + (-v))²`.
# Apply the sum identity: `u² + 2u(-v) + (-v)²`.
# Use `2u(-v) = -2uv` and `(-v)² = (-v)(-v) = v²` to get `u² - 2uv + v²`.
#
# **Say it aloud.** "The quantity x plus a, squared, equals x squared plus two a x plus a squared."
# "The square of a difference is the sum of the squares minus twice the product."
#
# **Predict first.** At which input do the wrong and the right formula agree? What is their difference at x = 2?
# For `u = 5`, `v = 2`, compute `(u - v)²` and its expansion. Why does the last term stay positive?

# %%
a = 3   # <- edit me

print(" x | (x+a)**2 | x**2+a**2 | x**2+2ax+a**2 | missing")
for x in range(-2, 3):
    square = (x + a) ** 2
    wrong = x**2 + a**2
    right = x**2 + 2 * a * x + a**2
    print(f"{x:2d} | {square:8d} | {wrong:9d} | {right:13d} | {square - wrong:7d}")

u, v = 5, 2   # <- edit me
print("square of a difference:", (u - v)**2, "| expansion:", u**2 - 2*u*v + v**2)
print("last term (-v)**2:", (-v)**2, "| v**2:", v**2)

# %% [markdown]
# **What to notice.** The wrong formula agrees only at x = 0. The last column is `2ax`: the cross term.
# The difference check gives 9 in both forms; the last term is 4, because the two minus signs multiply to plus.

# %% [markdown]
# ## Step 5: factoring x² + bx + c by search
#
# The cell looks for integers r and s with `r + s = b` and `r·s = c`, then asks SymPy for its factorization.
# A real linear factor has degree one: `ax + b` with real a and b and `a ≠ 0`. The factors `x + r` and
# `x + s` each have x coefficient 1.
#
# **Say it aloud.** "Find two numbers whose sum is b and whose product is c."
#
# **Predict first.** For `b = -1`, `c = -6`: which pair? What will the search print for `b = 1`, `c = 1`?

# %%
b, c = -1, -6   # <- edit me

found = []
for r in range(-50, 51):
    for s in range(r, 51):
        if r + s == b and r * s == c:
            found.append((r, s))
print("pairs (r, s):", found)
for r, s in found:
    print("check by expansion: (x +", r, ")(x +", s, ") has coefficients", P.polymul([r, 1], [s, 1]).tolist())

xs = sympy.symbols("x")
print("SymPy:", sympy.factor(xs**2 + b * xs + c))

# %% [markdown]
# **What to notice.** For `x² - x - 6` the pair is (−3, 2) and the expansion returns `[-6, -1, 1]`. With
# `b, c = 1, 1` the list is empty and SymPy returns the polynomial unchanged: no factorization with integer (or
# rational) numbers. That is a statement about the search range and about rational numbers, not about all real
# numbers.

# %% [markdown]
# ## Step 6: a plot you can change: the roots of (x + r)(x + s)
#
# A root is an input where a polynomial equals zero. The cell draws the product and its two factors.
# The product is quadratic, so its graph is a **parabola**, the name for a quadratic function's graph.
# The product is zero exactly where at least one factor is zero; a repeated root can touch the axis without crossing.
#
# **Say it aloud.** "A product of real numbers is zero if and only if at least one factor is zero."
#
# **Predict first.** With `r = 2`, `s = 3`: where does the curve cross the horizontal axis? What happens to the
# picture when `r` and `s` are equal?

# %%
r, s = 2, 3   # <- edit me

roots = sorted([-r, -s])
low, high = roots[0] - 2.5, roots[1] + 2.5
grid = np.linspace(low, high, 400)
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(grid, (grid + r) * (grid + s), color="#0072B2", linewidth=2.5, label=f"product (x + {r})(x + {s})")
ax.plot(grid, grid + r, color="#E69F00", linestyle="--", linewidth=2, label=f"factor x + {r}")
ax.plot(grid, grid + s, color="#009E73", linestyle=":", linewidth=2.5, label=f"factor x + {s}")
ax.axhline(0, color="black", linewidth=1)
ax.plot(roots, [0, 0], "o", color="#D55E00", markersize=10, markeredgecolor="black", label="roots")
ax.set_xlabel("input x")
ax.set_ylabel("output")
ax.set_title("The product is zero exactly where a factor is zero")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()
print("roots:", roots)
for root in roots:
    print("  at x =", root, "the factors are", root + r, "and", root + s, "and the product is", (root + r) * (root + s))

# %% [markdown]
# **What to notice.** Each red dot sits where one of the two straight lines crosses zero. With `r = s` the two
# lines coincide, the two roots are the same number, and the curve touches the axis without crossing it. The
# lesson's own version of this picture is `011_roots_graph.png`:

# %%
display(Image(filename=str(pictures["011_roots_graph.png"])))

# %% [markdown]
# ## Step 7: where the zero-product property fails
#
# The cell tests the property on a grid of integer pairs, then in arithmetic of remainders, then in floats.
#
# **Say it aloud.** "u times v equals zero if and only if u equals zero or v equals zero, for real numbers."
#
# **Predict first.** Is `(2 * 3) % 6` zero? Is `1e-200 * 1e-200` zero in floats?

# %%
agree = True
for u in range(-3, 4):
    for v in range(-3, 4):
        if (u * v == 0) != (u == 0 or v == 0):
            agree = False
print("holds on 49 integer pairs:", agree)

modulus = 6   # <- edit me: try 7 (a prime) and look for nonzero pairs again
pairs = []
for u in range(1, modulus):
    for v in range(u, modulus):
        if (u * v) % modulus == 0:
            pairs.append((u, v))
print("nonzero pairs with product 0 mod", modulus, ":", pairs)

tiny = 1e-200   # <- edit me
print("tiny * tiny =", tiny * tiny, "| tiny == 0:", tiny == 0)

# %% [markdown]
# **What to notice.** On the integers the property holds. Modulo 6 the products of the pairs (2, 3) and
# (3, 4) have remainder 0 although neither factor does; with the modulus 7 the list is empty. In floats the
# product of two nonzero numbers is rounded to `0.0` (underflow). The property is a theorem about real numbers.

# %% [markdown]
# ## Step 8: a rational expression and the inputs it refuses
#
# The cell evaluates `(x² - 9)/(x² - x - 6)` and the simplified `(x + 3)/(x + 2)` with exact fractions and
# catches division by zero.
#
# **Say it aloud.** "The quantity x squared minus nine, over the quantity x squared minus x minus six,
# equals the quantity x plus three, over the quantity x plus two,
# for x not equal to three and x not equal to negative two."
#
# **Predict first.** In which rows will the two columns differ?

# %%
inputs = [-3, -2, -1, 0, 1, 2, 3, 4]   # <- edit me: fractions such as Fraction(5, 2) are allowed too

print("    x | original | simplified")
for value in inputs:
    x = Fraction(value)
    try:
        original = str((x**2 - 9) / (x**2 - x - 6))
    except ZeroDivisionError as error:
        original = "undefined"
    try:
        simplified = str((x + 3) / (x + 2))
    except ZeroDivisionError as error:
        simplified = "undefined"
    print(f"{str(x):>5} | {original:>8} | {simplified}")
display(Image(filename=str(pictures["011_hole_and_asymptote.png"])))

# %% [markdown]
# **What to notice.** Only the row x = 3 differs: the original is undefined and the simplified formula says 6/5.
# At x = −2 both are undefined. In the picture, x = 3 is the open circle and x = −2 is the dashed line.

# %% [markdown]
# ## Step 9: what tools do with the excluded inputs
#
# SymPy cancels the common factor without printing a condition. NumPy floats return `nan` and `inf` and continue.
#
# **Say it aloud.** "Cancel returns the shorter formula; the exclusion is mine to keep."
#
# **Predict first.** What does the original expression give at x = 3 in SymPy? In NumPy?

# %%
original = (xs**2 - 9) / (xs**2 - xs - 6)
shorter = sympy.cancel(original)
print("cancel:", shorter)
print("original at 3:", original.subs(xs, 3), "| shorter at 3:", shorter.subs(xs, 3))

points = np.array([3.0, -2.0, 1.0])
with np.errstate(divide="ignore", invalid="ignore"):
    values = (points**2 - 9) / (points**2 - points - 6)
print("NumPy at 3, -2, 1:", values)
print("is nan:", np.isnan(values).tolist())
print("add 1 to each entry:", values + 1)
print("1.0 divided by the -inf entry:", 1.0 / values[1])

# %% [markdown]
# **What to notice.** `nan` at 3 (zero over zero), `-inf` at −2 (a nonzero number over zero), 1.333… at 1. No error
# stopped the cell with these error settings. These values can propagate through calculations that use them,
# depending on the operation. Adding 1 entry by entry leaves the third result finite (`2.33333333`);
# dividing 1.0 by the second entry, `-inf`, gives the finite signed zero `-0.0`.

# %% [markdown]
# ## Step 10: adding rational expressions; candidates and the domain
#
# The cell checks `1/x + 1/(x+1) = (2x+1)/(x(x+1))` at several inputs and tests candidates of
# `(x² - 1)/(x - 1) = 0`.
#
# **Say it aloud.** "Record the domain; move all terms to one side and combine into one fraction equal to zero.
# Solve its numerator equal to zero; check each candidate against the original domain and equation."
#
# **Predict first.** Which of the candidates 1 and −1 survives?
# Also solve `1/x = 1`. Its domain is `x ≠ 0`; subtracting 1 and combining gives `(1 - x)/x = 0`.
# Which numerator should you set to zero?

# %%
for value in [1, 2, 5, -3, Fraction(-1, 2)]:   # <- edit me (avoid 0 and -1: they are outside the domain)
    x = Fraction(value)
    left = 1 / x + 1 / (x + 1)
    right = (2 * x + 1) / (x * (x + 1))
    print("x =", x, "| sum of the two fractions:", left, "| single fraction:", right, "| equal:", left == right)

for candidate in [1, -1]:
    x = Fraction(candidate)
    try:
        print("candidate", candidate, "gives", (x**2 - 1) / (x - 1))
    except ZeroDivisionError:
        print("candidate", candidate, "is outside the domain")

print("1/x = 1 becomes:", sympy.together(1 / xs - 1), "= 0")
x = Fraction(1)
print("candidate x = 1: original 1/x =", 1 / x, "| (1-x)/x =", (1 - x) / x)

# %% [markdown]
# **What to notice.** The two forms agree at every tested input, and at x = −1/2 the sum is 0: the solution of the
# lesson's sum-equal-to-zero equation. The candidate 1 is extraneous for `(x² - 1)/(x - 1) = 0`.
# For the separate equation `1/x = 1`, the numerator `1 - x` gives candidate 1. It is allowed and satisfies
# the original equation. Setting its original numerator 1 equal to zero would miss the solution.

# %% [markdown]
# ## Step 11: nested (Horner) evaluation
#
# The cell evaluates a polynomial from the leading coefficient down and counts multiplications.
#
# **Say it aloud.** "Start with the leading coefficient; multiply by x and add the next coefficient; repeat."
#
# **Predict first.** For a polynomial of degree 5, how many multiplications does the nested form use?

# %%
coeffs = [7, -1, 0, 4, -2, 3]   # <- edit me: lowest power first
x = 2                           # <- edit me

result = coeffs[-1]
multiplications = 0
for k in range(len(coeffs) - 2, -1, -1):
    result = result * x + coeffs[k]
    multiplications = multiplications + 1
    print("after using the coefficient of x^" + str(k) + ":", result)
print("value:", result, "| multiplications:", multiplications, "| NumPy polyval:", P.polyval(x, coeffs))

# %% [markdown]
# **What to notice.** Five multiplications for degree 5, and the value 101 that NumPy's `polyval` returns as
# `101.0`. `coeffs[-1]` is the last entry of the list, and `range(len(coeffs) - 2, -1, -1)` counts down from the
# second-to-last position to 0.

# %% [markdown]
# ## Step 12: the float investigation
#
# Near the cancelled zero x = 3, the original formula subtracts nearly equal numbers. The cell measures the error
# of both forms against the exact value for the stored float input. In the print line, `!r` uses the shortest
# decimal text that rounds back to the same float; `:20` then left-aligns this text in at least 20 characters.
# A printed `1.2` is not exactly the rational number `6/5`.
#
# **Say it aloud.** "Equal on paper is not the same as equal in floats."
#
# **Predict first.** Which form is more accurate near 3, and by roughly how many powers of ten? Will the error of
# the original form grow steadily as x approaches 3?

# %%
largest_k = 15   # <- edit me: x = 3 + 10**-k for k = 1 .. largest_k (at 16 the float equals 3.0 exactly)

steps, errors_original, errors_simplified = [], [], []
for k in range(1, largest_k + 1):
    x = 3.0 + 10.0**-k
    if x == 3.0:
        print("k =", k, ": x is stored as exactly 3.0; the original cannot be evaluated")
        continue
    exact_x = Fraction(x)
    exact = (exact_x + 3) / (exact_x + 2)
    original_value = (x * x - 9.0) / (x * x - x - 6.0)
    simplified_value = (x + 3.0) / (x + 2.0)
    steps.append(10.0**-k)
    errors_original.append(abs(float(Fraction(original_value) - exact)))
    errors_simplified.append(abs(float(Fraction(simplified_value) - exact)))
    print(f"k = {k:2d} | original {original_value!r:20} | simplified {simplified_value!r:20} | errors {errors_original[-1]:.2e} {errors_simplified[-1]:.2e}")

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.loglog(steps, [max(e, 1e-17) for e in errors_original], "o-", color="#D55E00", label="original form")
ax.loglog(steps, [max(e, 1e-17) for e in errors_simplified], "s--", color="#0072B2", label="simplified form")
ax.invert_xaxis()
ax.set_xlabel("distance h from 3 (shrinks to the right)")
ax.set_ylabel("absolute error of the float result")
ax.set_title("Float error of two forms that are equal on paper")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** The simplified form is accurate to about `1e-16` everywhere. The original form is worse by
# many powers of ten and its error is irregular: it does not grow steadily. At k = 13 and 14 its absolute errors
# are about `1.42e-03` and `6.90e-03`. One lucky point (k = 15) tells you nothing about its neighbours.
# To explain the scale when the original prints `1.2`, subtract exactly:
# `(6+h)/(5+h) - 6/5 = [5(6+h)-6(5+h)]/[5(5+h)] = -h/[5(5+h)]`.
# For positive h much smaller than 5, this is approximately `-h/25 = -0.04·h`.
# The axes use equal spacing for equal multiplicative factors: these are logarithmic scales. Moving right
# makes the requested offset smaller; moving up makes the error larger. The stored input's offset may differ
# slightly from the requested one. Errors below `1e-17` are drawn at `1e-17`; the table retains their values.
# The lesson's stored version of the plot:

# %%
display(Image(filename=str(pictures["011_cancellation_error.png"])))

# %% [markdown]
# ## Try it 1
#
# Expand `(3x - 4)(2x + 5)` with the two-loop method and evaluate both forms at x = 2. Predict the three
# coefficients first.

# %%
first, second = [-4, 3], [5, 2]
product = [0] * 3
for i in range(2):
    for j in range(2):
        product[i + j] += first[i] * second[j]
x = 2
print("coefficients, lowest power first:", product)
print("factored form at 2:", (3 * x - 4) * (2 * x + 5), "| expanded form at 2:", product[0] + product[1] * x + product[2] * x**2)

# %% [markdown]
# **Worked answer.** The four products are `-4·5 = -20`, `-4·2x = -8x`, `3x·5 = 15x`, `3x·2x = 6x²`. The like terms
# `-8x + 15x` give `7x`, so the product is `6x² + 7x - 20`. At x = 2 both forms give 18. (`a += b` is short for
# `a = a + b`.)

# %% [markdown]
# ## Try it 2
#
# Write a quadratic as `ax² + bx + c`, where a is nonzero. Factor `6x² - 7x - 3` by splitting the middle term:
# find two integers with sum −7 and product `6·(-3) = -18`.
# Why this works: if `r+s=b` and `rs=ac`, then `c=rs/a`. Thus
# `ax²+rx+sx+rs/a = ax(x+r/a)+s(x+r/a) = (ax+s)(x+r/a)`.
# Swapping r and s still factors the same polynomial; it can change how tidy the coefficients look.
# Then solve `6x² - 7x - 3 = 0` and check the roots exactly.

# %%
a, b, c = 6, -7, -3
for m in range(-30, 31):
    for n in range(m, 31):
        if m + n == b and m * n == a * c:
            print("split", b, "as", m, "+", n)
print("SymPy factor:", sympy.factor(a * xs**2 + b * xs + c))
for root in [Fraction(-1, 3), Fraction(3, 2)]:
    print("at x =", root, "the polynomial is", a * root**2 + b * root + c)

# %% [markdown]
# **Worked answer.** The split is `-7x = -9x + 2x`. Then `6x² - 9x + 2x - 3 = 3x(2x - 3) + 1(2x - 3) =
# (3x + 1)(2x - 3)`. The zero-product property gives `x = -1/3` or `x = 3/2`, and both make the polynomial exactly 0.

# %% [markdown]
# ## Try it 3
#
# Simplify `(x² + 2x)/(x² - 4)` with its domain. Then show with one number that "cancel the x²" is wrong.

# %%
expression = (xs**2 + 2 * xs) / (xs**2 - 4)
print("denominator zeros:", sympy.solve(xs**2 - 4, xs))
print("cancelled:", sympy.cancel(expression))
x = Fraction(1)
print("at x = 1: original", (x**2 + 2 * x) / (x**2 - 4), "| x/(x-2)", x / (x - 2), "| wrong answer -x/2", -x / 2)

# %% [markdown]
# **Worked answer.** The denominator is `(x - 2)(x + 2)`, zero at 2 and −2, so the domain excludes both. The
# numerator is `x(x + 2)`. On the domain `x + 2` is nonzero and cancels: `x/(x - 2)` for `x ≠ 2`, `x ≠ -2`. At
# x = 1 the original and the simplified form give −1; the wrong answer gives −1/2.

# %% [markdown]
# ## Try it 4
#
# Solve `x/(x - 2) + 1/(x + 2) = 8/(x² - 4)`. Test every candidate against the domain.

# %%
print("candidates from x**2 + 3x - 10 = 0:", sympy.solve(xs**2 + 3 * xs - 10, xs))
for candidate in [-5, 2]:
    x = Fraction(candidate)
    try:
        left = x / (x - 2) + 1 / (x + 2)
        right = 8 / (x**2 - 4)
        print("candidate", candidate, ": left", left, "| right", right, "| solution:", left == right)
    except ZeroDivisionError:
        print("candidate", candidate, ": outside the domain")

# %% [markdown]
# **Worked answer.** Domain: `x ≠ 2`, `x ≠ -2`. Multiplying by `(x - 2)(x + 2)` gives `x(x + 2) + (x - 2) = 8`,
# that is `x² + 3x - 10 = 0`, which factors as `(x + 5)(x - 2) = 0`. The candidate 2 is outside the domain. The
# candidate −5 gives 8/21 on both sides. Solution set: `{-5}`.

# %% [markdown]
# ## Try it 5
#
# The feed-forward block of a Transformer has `8D² + 5D` trainable numbers when the hidden width is `4D`. By what
# factor does the count grow when D doubles? Predict before running: closer to 2 or to 4?

# %%
widths = [64, 128, 256, 512, 1024]   # <- edit me
previous = None
for D in widths:
    count = 8 * D**2 + 5 * D
    note = "" if previous is None else f"| ratio to the previous width: {count / previous:.4f}"
    print(f"D = {D:5d} | 8D^2 + 5D = {count:9d} {note}")
    previous = count

# %% [markdown]
# **Worked answer.** Replacing D by 2D turns `8D²` into `32D²` (four times) and `5D` into `10D` (twice). The
# degree-2 term dominates, so the ratio is a little under 4 and moves closer to 4 as D grows. For D = 512 the
# count is 2,099,712, the number the main tutorial reports for the base model's feed-forward block.

# %%
picture_folder.cleanup()
print("temporary pictures removed")

# %% [markdown]
# **What to notice.** The temporary folder is gone. Nothing else was written to disk.
