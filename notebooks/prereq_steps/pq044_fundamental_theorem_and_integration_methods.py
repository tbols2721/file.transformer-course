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
# # Prereq 044 workbench: the fundamental theorem and integration methods
#
# Companion to [lesson 044](../../prereq/lessons/05_calculus/044_fundamental_theorem_and_integration_methods.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the point `x` and the strip width `h`, the rate function, the constants added to an antiderivative, the number of pieces in a substitution, the cutoffs of an improper integral, the numbers of quadrature pieces, the integrand whose error is plotted, and the rate, seed and sample count of the exponential density. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic, `numpy` is the array library, `sympy` does exact symbolic algebra. The lesson's figures are drawn by `code/prereq_steps/figures/f044.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers. It also defines `midpoint_integral`, the numerical integral used throughout.
#
# **Say it aloud:** "midpoint integral of f from a to b with n pieces: add f at the middle of each piece, times the width."
#
# **Predict first:** the cell prints the names of the figure files and one test value, the midpoint integral of `x²` from 0 to 1 with 1000 pieces. The exact value is 1/3. Will the test value be above or below 1/3?

# %%
import importlib.util
import math
import shutil
import tempfile
from fractions import Fraction as F
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f044.py"
spec = importlib.util.spec_from_file_location("f044", script)
f044 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f044)

TMP = Path(tempfile.mkdtemp(prefix="pq044_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


def midpoint_integral(f, a, b, n=2000):
    """Midpoint sum with n equal pieces; the width is negative when b < a."""
    width = (b - a) / n
    return sum(f(a + (k + 0.5) * width) for k in range(n)) * width


print([name for name, _ in f044.FIGURES])
print("test:", midpoint_integral(lambda x: x * x, 0.0, 1.0, n=1000))

# %% [markdown]
# **What to notice.** Eleven file names, one per figure. The test value is slightly below 1/3: the midpoint rule undershoots a function that curves upward, by `1/(12n²)`, about `8e-08` here.

# %% [markdown]
# ## Step 1: the accumulation function of `f(t) = t`, exactly
#
# The area under `f(t) = t` from 0 to `x` is a triangle, `G(x) = x²/2`. The cell computes the difference quotient `[G(x+h) − G(x)]/h` in exact fractions for several `h`, positive and negative.
#
# **Say it aloud:** "G of x plus h minus G of x, all over h, is the average height of f on the strip from x to x plus h."
#
# **Predict first:** at `x = 3` with `h = 1/10`, the strip runs from 3 to 3.1. What is the average height of `f(t) = t` there? What is the quotient minus `f(3)`?

# %%
def G_triangle(x):
    return x * x / 2


x = F(3)                                         # <- edit me
for h in (F(1), F(1, 10), F(1, 100), F(-1, 10)): # <- edit me
    quotient = (G_triangle(x + h) - G_triangle(x)) / h
    print(f"h = {str(h):>6}   quotient = {str(quotient):>8}   quotient - f(x) = {quotient - x}")

# %% [markdown]
# **What to notice.** The quotient is `x + h/2`, the height at the middle of the strip, so the last column is exactly `h/2`. It tends to 0 with `h`, from either side. Change `x`: the last column does not change, because for this `f` the gap depends only on `h`.

# %% [markdown]
# ## Step 2: a rate with no formula for its accumulation
#
# Now `f(t) = exp(−t²)`. The cell computes the strip average numerically and the largest distance `|f(t) − f(x)|` on the strip, the proof's bound `E(h)`.
#
# **Say it aloud:** "the average of f on the strip is within E of h of f of x, and E of h shrinks because f is continuous at x."
#
# **Predict first:** `f` is decreasing near `x = 0.7`. For a positive `h`, is the strip average above or below `f(x)`? For a negative `h`?

# %%
def rate(t):
    return math.exp(-t * t)                      # <- edit me: try math.cos(t) or 1 / (1 + t * t)


x = 0.7                                          # <- edit me
print(f"f(x) = {rate(x):.6f}")
for h in (0.4, 0.1, 0.01, 0.001, -0.001, -0.1):  # <- edit me
    average = midpoint_integral(rate, x, x + h) / h
    lo, hi = min(x, x + h), max(x, x + h)
    largest = max(abs(rate(lo + (hi - lo) * j / 1000) - rate(x)) for j in range(1001))
    print(f"h = {h:>6}   average = {average:.6f}   average - f(x) = {average - rate(x):+.6f}   E(h) = {largest:.6f}")

# %% [markdown]
# **What to notice.** For positive `h` the average is below `f(x)` (the strip lies to the right, where `f` is lower); for negative `h` it is above. In every row `|average − f(x)|` is at most `E(h)`, and both shrink in proportion to `h`.

# %% [markdown]
# ## Step 3: the picture of the strip and the secant
#
# The cell draws the lesson's accumulation figure with your `x` and `h`.
#
# **Say it aloud:** "the slope of the secant of G equals the average height of f on the strip."
#
# **Predict first:** if you make `h` ten times smaller, what happens to the dashed secant in the right panel relative to the dotted tangent?

# %%
show(f044._accumulation, x=0.7, h=0.4)           # <- edit me: try h=0.05, or x=0.2

# %% [markdown]
# **What to notice.** Left: the strip and the dashed segment at its average height. Right: the secant with that slope and the tangent with slope `f(x)`. With a small `h` the two lines are hard to tell apart: that is `G′(x) = f(x)`.

# %% [markdown]
# ## Step 4: a jump in the rate makes a corner in the accumulation
#
# The rate is 0 before `jump` and 1 from `jump` on. Its accumulation is `max(0, x − jump)`. The cell prints the two one-sided quotients at the jump and at a point of continuity, then draws the lesson's figure.
#
# **Say it aloud:** "from the right the quotient is one; from the left it is zero; so there is no derivative at the jump."
#
# **Predict first:** what are the two quotients at `x = 3/4`, to the right of the jump?

# %%
jump = F(1, 2)                                   # <- edit me


def G_step(x):
    return max(F(0), x - jump)


for x in (jump, F(3, 4)):                        # <- edit me
    h = F(1, 100)
    right = (G_step(x + h) - G_step(x)) / h
    left = (G_step(x - h) - G_step(x)) / (-h)
    print(f"x = {x}: from the right {right}, from the left {left}")
show(f044._corner)

# %% [markdown]
# **What to notice.** At the jump the quotients are 1 and 0. At `3/4` both are 1, the value of the rate there. The accumulation is continuous everywhere and has a corner exactly where the rate jumps.

# %% [markdown]
# ## Step 5: running totals are the discrete version
#
# `np.cumsum` accumulates; `np.diff` takes differences. The cell shows that differencing undoes accumulating, and that a sum over a range is a difference of two running totals.
#
# **Say it aloud:** "the sum from position two to position four is the running total at four minus the running total at one."
#
# **Predict first:** for the amounts `3, 1, 4, 1, 5, 9`, what are the running totals?

# %%
amounts = np.array([3, 1, 4, 1, 5, 9])           # <- edit me
running = np.cumsum(amounts)
print("running totals:", running)
print("differences   :", np.diff(running, prepend=0))
print("sum of positions 2..4:", amounts[2:5].sum(), "=", running[4] - running[1])

# %% [markdown]
# **What to notice.** The differences return the amounts. The last line is `F(b) − F(a)` for sums.

# %% [markdown]
# ## Step 6: evaluate with an antiderivative, and check against lower and upper sums
#
# The cell evaluates `∫₀¹ x² dx` as `F(1) − F(0)` with `F(x) = x³/3 + C`, for several constants `C`, and brackets the value between lesson 043's lower and upper sums.
#
# **Say it aloud:** "F at b minus F at a; the constant cancels."
#
# **Predict first:** does the value change when `C` changes from 0 to 5?

# %%
def antiderivative(x, C):
    return x ** 3 / 3 + C


for C in (0, 5, F(-7, 2)):                       # <- edit me
    print(f"C = {C}: value = {antiderivative(F(1), C) - antiderivative(F(0), C)}")
n = 100                                          # <- edit me
lower = sum(F(k, n) ** 2 for k in range(n)) / n
upper = sum(F(k, n) ** 2 for k in range(1, n + 1)) / n
print(f"n = {n}: lower sum {lower} = {float(lower):.5f}, upper sum {upper} = {float(upper):.5f}")
assert lower < F(1, 3) < upper

# %% [markdown]
# **What to notice.** `1/3` for every constant, and it lies between the lower and the upper sum. Two independent routes, one number.

# %% [markdown]
# ## Step 7: the picture of the rise, with your constants
#
# The cell draws three shifted antiderivatives and their rise from 0 to 1.
#
# **Say it aloud:** "the definite integral is the rise of an antiderivative; shifting the curve does not change a rise."
#
# **Predict first:** if all three constants are large and positive, do the arrows get longer?

# %%
show(f044._evaluation, constants=(0.0, 0.3, -0.2))   # <- edit me

# %% [markdown]
# **What to notice.** Every arrow has the same length, `1/3`.

# %% [markdown]
# ## Step 8: SymPy finds and checks antiderivatives
#
# The cell asks SymPy for an antiderivative of each function in the list, then differentiates the result and compares with the function.
#
# **Say it aloud:** "integrate, then differentiate, and I must get back what I started with."
#
# **Predict first:** what will SymPy print for the antiderivative of `1/x`? Is that the whole story on `x ≠ 0`?

# %%
xs = sp.symbols("x", positive=True)
functions = [xs ** 3, 1 / xs ** 2, sp.sqrt(xs), 1 / xs, sp.exp(2 * xs), sp.cos(xs), 1 / (1 + xs ** 2)]   # <- edit me
for f in functions:
    Fx = sp.integrate(f, xs)
    back = sp.simplify(sp.diff(Fx, xs) - f) == 0
    print(f"f = {str(f):<12}  F = {str(Fx):<14}  F' == f: {back}")

# %% [markdown]
# **What to notice.** Every row ends in `True`. SymPy prints no `+ C`, and `log(x)` for `1/x`: valid on `x > 0`. On `x < 0` the antiderivative is `log(−x)`, with its own constant.

# %% [markdown]
# ## Step 9: the formula used where its hypotheses fail
#
# The cell applies `F(b) − F(a)` with `F(x) = −1/x` to `1/x²` on `[−1, 1]`, where the function is not defined at 0, and compares with midpoint sums.
#
# **Say it aloud:** "the function is positive, so a negative answer is impossible; the formula was used across a point where it does not apply."
#
# **Predict first:** what does the formula give? What do the midpoint sums do as `n` grows tenfold?

# %%
print("formula:", (-1 / 1) - (-1 / -1))
for n in (10, 100, 1000, 10000):                 # <- edit me (keep n even)
    print(f"midpoint sum, n = {n:>5}: {midpoint_integral(lambda x: 1 / (x * x), -1.0, 1.0, n=n):.1f}")

# %% [markdown]
# **What to notice.** The formula gives `−2.0`. The sums grow about tenfold with `n`. To prove that they grow without bound, take even `n`: the nearest midpoints are `±1/n`, each with height `n²` and width `2/n`. Those two positive terms alone total `4n`. For the improper integral, each side cut off at distance `ε` from 0 equals `1/ε − 1`, which tends to positive infinity. An undefined endpoint alone would not prove divergence: `∫_ε^1 x^(−1/2) dx = 2 − 2√ε` tends to 2. Check the integrand and the required limits before evaluating.

# %% [markdown]
# ## Step 10: substitution, numerically, piece by piece
#
# `∫₀¹ 2t/(1+t²) dt` with `u = 1 + t²` becomes `∫₁² (1/u) du`. The cell compares the two integrals on each of `pieces` sub-intervals and in total.
#
# **Say it aloud:** "u equals one plus t squared; d u equals two t d t; when t is zero u is one, when t is one u is two."
#
# **Predict first:** the pieces have equal width in `t`. Do their images have equal width in `u`? Do the areas of a piece and its image agree?

# %%
pieces = 4                                       # <- edit me
total_t = total_u = 0.0
for k in range(pieces):
    t0, t1 = k / pieces, (k + 1) / pieces
    u0, u1 = 1 + t0 * t0, 1 + t1 * t1
    area_t = midpoint_integral(lambda t: 2 * t / (1 + t * t), t0, t1)
    area_u = midpoint_integral(lambda u: 1 / u, u0, u1)
    total_t += area_t
    total_u += area_u
    print(f"t in [{t0:.3f}, {t1:.3f}] -> u in [{u0:.4f}, {u1:.4f}]   areas {area_t:.6f} and {area_u:.6f}")
print(f"totals {total_t:.6f} and {total_u:.6f};  ln 2 = {math.log(2):.6f}")
show(f044._substitution, pieces=pieces)

# %% [markdown]
# **What to notice.** The images get wider as `t` grows, because `g′(t) = 2t` grows. Each piece keeps its area. The totals agree with `ln 2`.

# %% [markdown]
# ## Step 11: the two substitution mistakes
#
# The cell evaluates `ln u` at the unconverted limits 0 and 1, and integrates without the factor `2t`.
#
# **Say it aloud:** "after substituting, no t may remain, and that includes the limits."
#
# **Predict first:** what does Python do with `math.log(0)`? What number is `∫₀¹ 1/(1+t²) dt`?

# %%
try:
    print(math.log(1) - math.log(0))
except ValueError as error:
    print("limits left in t:", type(error).__name__ + ":", error)
no_factor = midpoint_integral(lambda t: 1 / (1 + t * t), 0.0, 1.0)
print(f"factor 2t left out: {no_factor:.6f}   pi/4 = {math.pi / 4:.6f}   correct value ln 2 = {math.log(2):.6f}")

# %% [markdown]
# **What to notice.** `ValueError: math domain error` for the first mistake: loud this time, silent with other functions. The second gives `π/4`, the value of a different integral.

# %% [markdown]
# ## Step 12: integration by parts, every term as a number
#
# For `∫₀¹ x·eˣ dx` with `u = x`, `v = eˣ`, the cell computes the boundary term, the remaining integral, their difference, and the direct numerical value. Then it draws the area picture.
#
# **Say it aloud:** "u times v evaluated from zero to one, minus the integral of u prime times v."
#
# **Predict first:** the boundary term is `1·e − 0·1`. The remaining integral is `∫₀¹ eˣ dx`. What is their difference?

# %%
u = lambda x: x                                  # <- edit me together with du, v, dv
du = lambda x: 1.0
v = lambda x: math.exp(x)
dv = lambda x: math.exp(x)
a, b = 0.0, 1.0                                  # <- edit me
boundary = u(b) * v(b) - u(a) * v(a)
remaining = midpoint_integral(lambda x: du(x) * v(x), a, b)
direct = midpoint_integral(lambda x: u(x) * dv(x), a, b)
print(f"boundary {boundary:.6f} - remaining {remaining:.6f} = {boundary - remaining:.6f};  direct {direct:.6f}")
print(f"boundary term dropped: {-remaining:.6f}")
show(f044._parts_rectangle)

# %% [markdown]
# **What to notice.** `2.718282 − 1.718282 = 1.000000`, equal to the direct value. Without the boundary term the result is negative, impossible for a positive integrand. In the picture the two shaded regions fill the rectangle of area `e`.

# %% [markdown]
# ## Step 13: SymPy checks the by-parts results
#
# The cell evaluates the lesson's by-parts integrals exactly.
#
# **Say it aloud:** "the antiderivative of the natural log of x is x log x minus x."
#
# **Predict first:** Exercise 4 is `∫₀¹ x·e^(2x) dx`. The lesson's answer is `(e² + 1)/4`. About what decimal is that?

# %%
print("x e^x on [0,1]     :", sp.integrate(xs * sp.exp(xs), (xs, 0, 1)))
ex4 = sp.integrate(xs * sp.exp(2 * xs), (xs, 0, 1))
print("x e^(2x) on [0,1]  :", ex4, "=", round(float(ex4), 6))
print("antiderivative ln x:", sp.integrate(sp.log(xs), xs))
print("x e^(-x) on [0,1]  :", sp.integrate(xs * sp.exp(-xs), (xs, 0, 1)))

# %% [markdown]
# **What to notice.** `1`, `1/4 + exp(2)/4 ≈ 2.097264`, `x*log(x) − x`, and `1 − 2*exp(−1)`.

# %% [markdown]
# ## Step 14: improper integrals as limits of truncated integrals
#
# The cell tabulates the truncated integrals of `x^(−p)` on `[ε, 1]` for a list of exponents and shrinking ε, from the closed forms, then draws the lesson's figure.
#
# **Say it aloud:** "cut off at epsilon, integrate, and ask whether the value levels off as epsilon tends to zero from above."
#
# **Predict first:** near zero, which exponents `p` give a finite limit: `1/2`, `1`, `3/4`?

# %%
def truncated_near_zero(p, eps):
    return -math.log(eps) if p == 1 else (1 - eps ** (1 - p)) / (1 - p)


exponents = (0.5, 0.75, 1.0)                     # <- edit me
for k in (1, 2, 4, 8, 16):                       # <- edit me
    eps = 10.0 ** (-k)
    print(f"eps = 1e-{k:<2}", "  ".join(f"p={p}: {truncated_near_zero(p, eps):9.5f}" for p in exponents))
show(f044._improper)

# %% [markdown]
# **What to notice.** `p = 0.5` levels off at 2 and `p = 0.75` creeps towards 4 (Exercise 6). `p = 1` keeps growing, but reaches only about 37 at `ε = 1e-16`: divergence this slow cannot be seen in a table. It is proved from `−ln ε → ∞`.

# %% [markdown]
# ## Step 15: symmetric cancellation is not convergence
#
# For `1/x` on `[−1, 1]` the cell adds the left part, cut at `−ε`, and the right part, cut at `factor × ε`.
#
# **Say it aloud:** "each side diverges on its own; the sum depends on how I tie the two cutoffs together."
#
# **Predict first:** with `factor = 1` the sum is 0. What is it with `factor = 2`? With `factor = 10`?

# %%
factor = 2.0                                     # <- edit me
for k in (1, 3, 6):
    eps = 10.0 ** (-k)
    left = math.log(eps)
    right = -math.log(factor * eps)
    print(f"eps = 1e-{k}: left {left:9.4f}  right {right:9.4f}  sum {left + right:+.4f}")
print("-ln(factor) =", round(-math.log(factor), 4))
show(f044._principal_value, eps=0.15)            # <- edit me

# %% [markdown]
# **What to notice.** The sum is `−ln(factor)` for every ε: any number you like can be produced by choosing the factor. That is why the definition requires each side to converge alone.

# %% [markdown]
# ## Step 16: an exponential density on `[0, ∞)`
#
# The weight is `exp(−rate·x)`. The cell tabulates the truncated normalising integral and the truncated mean of the normalised density, from the formulas derived by hand in the lesson (for a general rate).
#
# **Say it aloud:** "Z is the limit of one minus e to the minus rate R, over rate."
#
# **Predict first:** for `rate = 2`, both limits are `1/2`. For `rate = 4`, what are they?

# %%
rate_value = 2.0                                 # <- edit me
for R in (1.0, 2.0, 5.0, 10.0):                  # <- edit me
    Z_R = (1 - math.exp(-rate_value * R)) / rate_value
    mean_R = 1 / rate_value - math.exp(-rate_value * R) * (R + 1 / rate_value)
    print(f"R = {R:>4}: Z(R) = {Z_R:.8f}   mean(R) = {mean_R:.8f}")
print("limits: Z =", 1 / rate_value, "  mean =", 1 / rate_value)

# %% [markdown]
# **What to notice.** Both columns level off at `1/rate`. The normalising constant and the mean are both `1/rate`, so the density is `rate·exp(−rate·x)`.

# %% [markdown]
# ## Step 17: sample from the density by inverting its accumulation function
#
# The CDF is `F(x) = 1 − exp(−rate·x)`. Solving `F(x) = u` gives `x = −ln(1 − u)/rate`. The cell samples, compares the sample mean and the share above 1 with the exact values, and draws the lesson's figure.
#
# **Say it aloud:** "draw u uniformly, then solve F of x equals u for x."
#
# **Predict first:** for `rate = 2`, the exact share above 1 is `e^(−2) ≈ 0.135`. With 100 samples, how close do you expect to get? With a million?

# %%
seed = 0                                         # <- edit me
rng = np.random.default_rng(seed)
for N in (100, 10000, 1000000):                  # <- edit me
    samples = -np.log(1 - rng.random(N)) / rate_value
    print(f"N = {N:>8}: mean {samples.mean():.5f} (exact {1 / rate_value:.5f})   share > 1: {(samples > 1).mean():.5f} (exact {math.exp(-rate_value):.5f})")
show(f044._exponential_density, rate=rate_value, seed=seed, samples=20000)

# %% [markdown]
# **What to notice.** The errors shrink roughly like `1/√N`. The histogram follows the density curve: the formula produces samples with the intended density.

# %% [markdown]
# ## Step 18: trapezoid and midpoint rules in exact fractions
#
# For `x²` on `[0, 1]` the cell computes both rules, their errors and their bounds with `M = 2`.
#
# **Say it aloud:** "end samples count half, interior samples count fully, times the width."
#
# **Predict first:** the trapezoid error at `n = 4` is `1/96`. What is it at `n = 8`? Which rule overshoots?

# %%
for n in (1, 2, 4, 8):                           # <- edit me
    width = F(1, n)
    trapezoid = width * (F(0) / 2 + sum(F(k, n) ** 2 for k in range(1, n)) + F(1, 2))
    midpoint = width * sum(((k + F(1, 2)) * width) ** 2 for k in range(n))
    print(f"n = {n}: trapezoid {trapezoid} (error {trapezoid - F(1, 3)}, bound {F(2, 12 * n * n)})"
          f"   midpoint {midpoint} (error {midpoint - F(1, 3)}, bound {F(2, 24 * n * n)})")
show(f044._midpoint_tangent)

# %% [markdown]
# **What to notice.** Trapezoid errors `1/6, 1/24, 1/96, 1/384` (overshoot), midpoint errors `−1/12, −1/48, −1/192, −1/768` (undershoot, half the size). For `x²` each bound is attained. The picture shows why the midpoint rule integrates the tangent line exactly.

# %% [markdown]
# ## Step 19: a plot you can change — error against the number of pieces
#
# The cell measures the midpoint and trapezoid errors for an integrand of your choice and plots them on log–log axes with a reference line of slope −2.
#
# **Say it aloud:** "on log–log axes an error proportional to one over n squared is a straight line of slope minus two."
#
# **Predict first:** for `exp` on `[0, 1]`, which rule has the larger error, and by about what factor? Then change the integrand to `math.sqrt` with exact value `2/3`: does the slope stay −2?

# %%
integrand = math.exp                             # <- edit me: try math.sqrt
exact_value = math.e - 1                         # <- edit me: 2 / 3 for math.sqrt
counts = [2 ** k for k in range(1, 11)]          # <- edit me
mid_errors, trap_errors = [], []
for n in counts:
    width = 1 / n
    mid = sum(integrand((k + 0.5) * width) for k in range(n)) * width
    trap = width * (integrand(0.0) / 2 + sum(integrand(k * width) for k in range(1, n)) + integrand(1.0) / 2)
    mid_errors.append(abs(mid - exact_value))
    trap_errors.append(abs(trap - exact_value))
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.loglog(counts, mid_errors, "s-", color="#009E73", label="midpoint")
ax.loglog(counts, trap_errors, "^--", color="#D55E00", label="trapezoid")
ax.loglog(counts, [mid_errors[0] * (counts[0] / n) ** 2 for n in counts], ":", color="grey", label="slope −2 reference")
ax.set_xlabel("number of pieces n")
ax.set_ylabel("absolute error")
ax.set_title("Quadrature error on [0, 1]")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
plt.show()
slope = math.log2(mid_errors[-1] / mid_errors[-2])
print(f"midpoint slope between the last two points: {slope:+.3f};  trapezoid/midpoint error ratio at the end: {trap_errors[-1] / mid_errors[-1]:.3f}")

# %% [markdown]
# **What to notice.** For `exp`, the last measured slope rounds to `−2.000` and the ratio is about 2. The error curves approach slope −2 as `n` increases through these values; they do not have exactly that slope at every step. For `math.sqrt` the midpoint slope is about `−1.49`: the second derivative of `√x` is unbounded at 0, the bound's hypothesis fails, and half an order is lost. The lesson's investigation makes the same measurement.

# %% [markdown]
# ## Step 20: the lesson's two error figures
#
# The cell draws the figure with measured errors and proved bounds, and the figure comparing `x²` with `√x`.
#
# **Say it aloud:** "a bound is a guarantee above the error; it is not the error."
#
# **Predict first:** does any measured point lie above its bound line?

# %%
show(f044._quadrature_error, counts=(1, 2, 4, 8, 16, 32, 64, 128, 256))   # <- edit me
show(f044._order_drop, counts=(4, 8, 16, 32, 64, 128, 256, 512, 1024))   # <- edit me

# %% [markdown]
# **What to notice.** No measured point is above its bound. The first figure's bound lines have slope −2; its measured error curves approach that slope. In the second figure the `√x` line falls away from the slope −2 reference at every doubling.

# %% [markdown]
# ## Step 21: rounding error puts a floor under the error
#
# The cell adds the midpoint heights of `eˣ` one at a time, once in 64-bit floats and once in 32-bit floats.
#
# **Say it aloud:** "total error is discretization error plus rounding error."
#
# **Predict first:** a 32-bit float carries about 7 significant digits. Near what size will the 32-bit error stop improving?

# %%
for n in (10, 100, 1000, 10000):                 # <- edit me
    total64 = 0.0
    total32 = np.float32(0.0)
    for k in range(n):
        height = math.exp((k + 0.5) / n)
        total64 = total64 + height
        total32 = total32 + np.float32(height)
    print(f"n = {n:>6}: 64-bit error {abs(total64 / n - (math.e - 1)):.0e}   32-bit error {abs(float(total32) / n - (math.e - 1)):.0e}")

# %% [markdown]
# **What to notice.** The 64-bit error falls a hundredfold per row. The 32-bit error follows for two rows and then stays near `1e-06`: more pieces no longer help.

# %% [markdown]
# ## Try it 1
#
# Exercise 1 of the lesson: for `G(x) = ∫₁ˣ (t² + 2) dt`, find `G′(x)`, `G(1)` and `G(2)` on paper. Then check `G(2)` exactly and `G′(1.5)` by a difference quotient.

# %%
antider = lambda t: t ** 3 / 3 + 2 * t
G1 = lambda x: antider(x) - antider(F(1))
print("G(1) =", G1(F(1)), "  G(2) =", G1(F(2)))
h = F(1, 1000)
quotient = (G1(F(3, 2) + h) - G1(F(3, 2) - h)) / (2 * h)
print("central quotient at 1.5:", float(quotient), "  f(1.5) =", 1.5 ** 2 + 2)
assert G1(F(2)) == F(13, 3)

# %% [markdown]
# **Worked answer.** `G′(x) = x² + 2` by the first part of the theorem (the lower limit plays no role in the derivative). `G(1) = 0`. `G(2) = [t³/3 + 2t]₁² = (8/3 + 4) − (1/3 + 2) = 13/3`. The quotient at 1.5 is close to `1.5² + 2 = 4.25`.

# %% [markdown]
# ## Try it 2
#
# Exercise 3: evaluate `∫₀¹ 3x²/(1 + x³) dx` by substitution, naming each step and stating the new limits. Check numerically.

# %%
value = midpoint_integral(lambda x: 3 * x * x / (1 + x ** 3), 0.0, 1.0)
print("numeric:", round(value, 6), "  ln 2 =", round(math.log(2), 6))
assert abs(value - math.log(2)) < 1e-6

# %% [markdown]
# **Worked answer.** Inner function `u = 1 + x³`; `du = 3x² dx`, which is the whole numerator. Limits: `x = 0 → u = 1`, `x = 1 → u = 2`. The integral becomes `∫₁² (1/u) du = [ln u]₁² = ln 2 ≈ 0.693147`.

# %% [markdown]
# ## Try it 3
#
# Evaluate `∫₀^{π/2} x cos x dx` by parts. Write the table of `u`, `v`, `u′`, `v′` and the end values first. Check numerically.

# %%
value = midpoint_integral(lambda x: x * math.cos(x), 0.0, math.pi / 2)
print("numeric:", round(value, 6), "  pi/2 - 1 =", round(math.pi / 2 - 1, 6))
assert abs(value - (math.pi / 2 - 1)) < 1e-6

# %% [markdown]
# **Worked answer.** `u = x`, `v′ = cos x`, so `u′ = 1`, `v = sin x`. Boundary term: `[x sin x]₀^{π/2} = (π/2)·1 − 0 = π/2`. Remaining integral: `∫₀^{π/2} sin x dx = [−cos x]₀^{π/2} = 0 − (−1) = 1`. Result: `π/2 − 1 ≈ 0.570796`.

# %% [markdown]
# ## Try it 4
#
# Exercise 6: does `∫₀¹ x^(−3/4) dx` converge? Compute the truncated integral as a formula in ε, take the limit, and tabulate.

# %%
for k in (2, 4, 8, 16):
    eps = 10.0 ** (-k)
    print(f"eps = 1e-{k:<2}: 4(1 - eps^(1/4)) = {4 * (1 - eps ** 0.25):.6f}")
assert abs(4 * (1 - (1e-16) ** 0.25) - 4) < 1e-3

# %% [markdown]
# **Worked answer.** Antiderivative of `x^(−3/4)`: `x^(1/4)/(1/4) = 4x^(1/4)`. Truncated: `4(1 − ε^(1/4))`. As `ε → 0+`, `ε^(1/4) → 0`, so the integral converges to 4. This is the power family with `p = 3/4 < 1`: value `1/(1 − p) = 4`. The table approaches 4 slowly, because `ε^(1/4)` shrinks slowly.

# %% [markdown]
# ## Try it 5
#
# Exercise 9, extended: for `x²` on `[0, 1]` with `M = 2`, find the smallest `n` whose midpoint bound is at most `1/1200`, then at most `1/120000`. Check that the true error meets each bound.

# %%
for target in (F(1, 1200), F(1, 120000)):
    n = 1
    while F(2, 24 * n * n) > target:
        n += 1
    width = F(1, n)
    error = abs(width * sum(((k + F(1, 2)) * width) ** 2 for k in range(n)) - F(1, 3))
    print(f"target {target}: n = {n}, bound {F(2, 24 * n * n)}, true error {error}")
    assert error <= target

# %% [markdown]
# **Worked answer.** The bound is `1/(12n²)`. `1/(12n²) ≤ 1/1200` gives `n² ≥ 100`, `n ≥ 10`. `1/(12n²) ≤ 1/120000` gives `n² ≥ 10000`, `n ≥ 100`. A hundredfold smaller error costs ten times the pieces: that is second order. For `x²` the true error equals the bound.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/05_calculus/044_fundamental_theorem_and_integration_methods.md) and work its "More practice, fully worked" section on paper.
