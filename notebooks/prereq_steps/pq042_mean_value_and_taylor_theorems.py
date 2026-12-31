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
# # Prereq 042 workbench: mean value and Taylor theorems
#
# Companion to [lesson 042](../../prereq/lessons/05_calculus/042_mean_value_and_taylor_theorems.md). The notebook follows the lesson's order: Fermat's theorem, Rolle's theorem, the mean value theorem and counterexamples with corners, endpoint jumps and domain gaps, derivative bounds, Taylor polynomials built term by term, the repeated-Rolle proof of the error formula, measured error against the proved bound, a smooth function its Taylor series misses, and the learning-rate threshold on a quadratic, below which gradient descent converges.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `math` is the standard library's mathematics module. `Fraction` is exact arithmetic. `numpy` is the array library. `sympy` does algebra on symbols. The lesson's figures are drawn by `code/prereq_steps/figures/f042.py`; the cell loads that file by its path so that the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "from fractions import Fraction" makes exact fractions available under the name `Fraction`.
#
# **Predict first:** the cell prints the names of the figure functions it found. The lesson shows seven figures. How many names do you expect?

# %%
import importlib.util
import math
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f042.py"
spec = importlib.util.spec_from_file_location("f042", script)
f042 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f042)

TMP = Path(tempfile.mkdtemp(prefix="pq042_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


def bisect(function, low, high, rounds=60):
    """Find a zero of function between low and high; the signs at the two ends must differ."""
    sign_low = function(low) > 0
    for _ in range(rounds):
        middle = (low + high) / 2
        if (function(middle) > 0) == sign_low:
            low = middle
        else:
            high = middle
    return (low + high) / 2


print(sorted(name.strip("_") for name in dir(f042) if name.startswith("_") and not name.startswith("__")))

# %% [markdown]
# **What to notice.** Seven figure functions. `show(f042._mvt, a=0.0, b=2.0)` draws one of them with the numbers you give. The helper `bisect` makes 60 bisection attempts to locate a sign change. Float rounding can make a midpoint equal an endpoint, so later attempts may leave the interval unchanged. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: Fermat's theorem in numbers
#
# The cell computes difference quotients of `f(x) = 1 - (x - 2)^2` at its top, c = 2, for increments on both sides.
#
# **Say it aloud:** "at an interior maximum the quotient is at most zero for positive h and at least zero for negative h, so its limit is zero."
#
# **Predict first:** for h = 0.1 is the quotient positive or negative? For h = -0.1? What number do both approach?

# %%
def f(x):
    return 1 - (x - 2) ** 2


c = 2.0   # <- edit me: try 1.5, a point that is not the maximum
for h in [0.5, 0.1, 0.01, -0.01, -0.1, -0.5]:
    numerator = f(c + h) - f(c)
    print(f"h = {h:6.2f}   f(c+h) - f(c) = {numerator:9.6f}   quotient = {numerator / h:9.6f}")

# %% [markdown]
# **What to notice.** At c = 2 the numerator is never positive, and the quotient is negative for positive h and positive for negative h; both sides shrink toward 0. With c = 1.5 the numerator changes sign and the quotients approach 1 from both sides: not a maximum, and the derivative is not zero.

# %% [markdown]
# ## Step 2: the pictures for Fermat and Rolle
#
# The cell draws the lesson's four-panel figure: the secants on each side of a maximum, Rolle's theorem holding, and two failures.
#
# **Say it aloud:** "continuous on the closed interval, differentiable on the open interval, equal endpoint values: then some interior point has slope zero."
#
# **Predict first:** in the third panel (the absolute value) which hypothesis fails? In the fourth?

# %%
show(f042._fermat_rolle)

# %% [markdown]
# **What to notice.** Third panel: a corner at 0, so the function is not differentiable on the whole open interval; the only slopes are -1 and +1. Fourth panel: a jump at the endpoint 0, so the function is not continuous on the closed interval; the slope is +1 everywhere inside.

# %% [markdown]
# ## Step 3: Rolle's point by bisection
#
# The cell takes `f(x) = x^2 - x` on [0, 1], checks the endpoint values and finds where the slope `2x - 1` changes sign.
#
# **Say it aloud:** "f of zero equals f of one, so some c strictly between zero and one has f prime of c equal to zero."
#
# **Predict first:** solve 2c - 1 = 0 by hand. What will the cell print for c?

# %%
def g(x):
    return x * x - x


def g_slope(x):
    return 2 * x - 1


print("endpoint values:", g(0.0), g(1.0))
c_rolle = bisect(g_slope, 0.0, 1.0)
print("c =", round(c_rolle, 6), "  slope there:", round(g_slope(c_rolle), 12), "  value there:", g(c_rolle))

# %% [markdown]
# **What to notice.** c = 0.5, strictly inside the interval, where the function takes its lowest value -0.25. The theorem promised that such a point exists; solving the equation is what located it.

# %% [markdown]
# ## Step 4: the mean value theorem on an interval you choose
#
# The cell computes the average slope of `x^3` on [a, b], solves `3c^2 = m` for the point c, and draws the lesson's figure with your interval in its first panel.
#
# **Say it aloud:** "f of b minus f of a equals f prime of c times b minus a, for some c strictly between a and b."
#
# **Predict first:** for a = 0 and b = 2 the average slope is 8/2 = 4. Is c the midpoint 1? Compute 3 times 1 squared to decide.

# %%
a = 0.0   # <- edit me: left end, at least 0
b = 2.0   # <- edit me: right end, larger than a
m = (b**3 - a**3) / (b - a)
c_mvt = math.sqrt(m / 3)
print("average slope m =", round(m, 6))
print("c =", round(c_mvt, 6), "  inside the interval:", a < c_mvt < b, "  f'(c) =", round(3 * c_mvt**2, 6))
print("midpoint =", (a + b) / 2, "  slope at the midpoint =", round(3 * ((a + b) / 2) ** 2, 6))
show(f042._mvt, a=a, b=b)

# %% [markdown]
# **What to notice.** c = 1.154701, which is 2 divided by the square root of 3, and the slope there equals the average slope 4. The midpoint 1 has slope 3. In the first panel the green tangent is parallel to the dashed secant. The other three panels are the failures studied next.

# %% [markdown]
# ## Step 5: inspect the failed hypotheses
#
# For three functions the cell lists the slopes that occur inside the interval and compares them with the average slope.
#
# **Say it aloud:** "the average slope is one third, and the only slopes that occur are minus one and plus one."
#
# **Predict first:** for `|x|` on [-1, 2] the average slope is (2 - 1)/3. For the two-piece function that is 0 left of zero and 1 right of zero, on [-1, 1], what is the average slope, and what slopes occur?

# %%
def closest_miss(slopes, target):
    return min(abs(s - target) for s in slopes)


cases = {
    "|x| on [-1, 2]  (corner inside)": ((2 - 1) / 3, {-1.0, 1.0}),
    "jump at endpoint 0, x - 1 on (0, 1]": ((0 - 0) / 1, {1.0}),
    "0 for x < 0, 1 for x > 0  (gap at 0)": ((1 - 0) / 2, {0.0}),
}
for name, (average, slopes) in cases.items():
    print(f"{name:38s} average slope {average:.4f}   slopes that occur {sorted(slopes)}   closest miss {closest_miss(slopes, average):.4f}")

# %% [markdown]
# **What to notice.** Misses of 0.6667, 1.0 and 0.5. The corner example lacks differentiability inside; the endpoint jump lacks continuity on the closed interval. The third function is undefined at 0, so it is neither continuous on [-1, 1] nor differentiable on (-1, 1). Its gap violates both interval-wide conditions.

# %% [markdown]
# ## Step 6: a derivative bound limits the change
#
# The cell draws 20000 random pairs and records the largest ratio `|f(b) - f(a)| / |b - a|` for sine and for the sigmoid.
#
# **Say it aloud:** "the absolute value of f of b minus f of a is at most M times the absolute value of b minus a."
#
# **Predict first:** the derivative of sine is at most 1 in size and the sigmoid's is at most 1/4. Which two numbers will the ratios stay under?

# %%
rng = np.random.default_rng(0)   # <- edit me: another seed gives other pairs
pairs = rng.uniform(-10, 10, size=(20000, 2))
left, right = pairs[:, 0], pairs[:, 1]


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


print("sine    largest ratio:", round(float(np.max(np.abs(np.sin(right) - np.sin(left)) / np.abs(right - left))), 6))
print("sigmoid largest ratio:", round(float(np.max(np.abs(sigmoid(right) - sigmoid(left)) / np.abs(right - left))), 6))

# %% [markdown]
# **What to notice.** Both ratios come close to their bound (1 and 0.25) and neither passes it. The run found no violation among the pairs tried; the mean value theorem is what rules one out for every pair.

# %% [markdown]
# ## Step 7: a Taylor polynomial of exp, one term at a time
#
# The cell adds the terms `x^k / k!` one by one as exact fractions and prints the error after each.
#
# **Say it aloud:** "T sub n of x is the sum, for k from zero to n, of x to the k over k factorial."
#
# **Predict first:** at x = 1/2, the terms are 1, 1/2, 1/8, 1/48. What is the running total after the third term, as a fraction?

# %%
x = Fraction(1, 2)   # <- edit me: for example Fraction(1, 10) or Fraction(2)
degree = 5           # <- edit me
total = Fraction(0)
for k in range(degree + 1):
    term = x**k / math.factorial(k)
    total = total + term
    print(f"k = {k}   term = {str(term):>8s}   T_{k} = {str(total):>10s} = {float(total):.8f}   error = {math.exp(float(x)) - float(total):.2e}")

# %% [markdown]
# **What to notice.** T_2 = 13/8 and T_3 = 79/48, as in the lesson. Each added term cuts the error by a growing factor. With x = 2 the same number of terms leaves a far larger error: distance from the centre matters.

# %% [markdown]
# ## Step 8: a centre that is not zero
#
# The cell uses SymPy to differentiate a function at a centre you choose, builds the Taylor polynomial in powers of `(x - a)`, and evaluates it.
#
# **Say it aloud:** "the coefficient of x minus a to the k is the k-th derivative at a, divided by k factorial."
#
# **Predict first:** for the square root about a = 4 the first two coefficients are f(4) and f'(4). Compute them by hand before running.

# %%
s = sp.symbols("s", positive=True)
function = sp.sqrt(s)      # <- edit me: for example sp.log(s) or 1 / s
centre = 4                 # <- edit me
point = 5                  # <- edit me
order = 3                  # <- edit me
T = sp.Integer(0)
for k in range(order + 1):
    coefficient = sp.diff(function, s, k).subs(s, centre) / sp.factorial(k)
    T = T + coefficient * (s - centre) ** k
    print(f"k = {k}   coefficient = {coefficient}")
print("T(point) =", T.subs(s, point), "=", float(T.subs(s, point)), "   true value =", float(function.subs(s, point)))

# %% [markdown]
# **What to notice.** Coefficients 2, 1/4, -1/64, 1/512, and T_3(5) = 1145/512 = 2.236328125 against the true 2.2360679... The polynomial is written in powers of `(s - 4)`; using powers of `s` with these coefficients would be a different, wrong polynomial.

# %% [markdown]
# ## Step 9: the Taylor polynomials of sine, drawn
#
# The cell draws sine with its polynomials of degree 1, 3, 5 and 7 and, beside it, the error of each on a logarithmic scale.
#
# **Say it aloud:** "a Taylor polynomial is a local model: accurate near the centre, not far from it."
#
# **Predict first:** roughly how far from 0 does the degree-3 polynomial stay within 0.01 of sine? Read your answer off the right panel afterwards.

# %%
show(f042._taylor_build, x_max=7.0)   # <- edit me: try x_max=2.0 to zoom in, or 12.0 to zoom out

# %% [markdown]
# **What to notice.** Each higher degree follows the black curve over a wider range and then leaves it. On the right, the degree-3 error crosses 0.01 near x = 1; at x = 6 every polynomial shown is wrong by more than 1.

# %% [markdown]
# ## Step 10: the unknown point xi, found for one case
#
# For exp about 0 at x = 1, the cell computes the error R of T_n and solves `e^xi / (n+1)! = R` for xi. Then it draws the repeated-Rolle picture for n = 2.
#
# **Say it aloud:** "the error equals the n-plus-first derivative at some xi between a and x, times x minus a to the n plus one, over n plus one factorial."
#
# **Predict first:** xi must lie between 0 and 1. For n = 2, R = e - 2.5. Is `6 R` between 1 and e?

# %%
n = 2   # <- edit me: any degree from 0 to 10
R = math.e - sum(1 / math.factorial(k) for k in range(n + 1))
xi = math.log(R * math.factorial(n + 1))
print("R =", round(R, 6), "  xi =", round(xi, 6), "  between 0 and 1:", 0 < xi < 1)
print("check: e^xi / (n+1)! =", round(math.exp(xi) / math.factorial(n + 1), 6))
show(f042._repeated_rolle)

# %% [markdown]
# **What to notice.** For n = 2, xi = 0.269791, the same value the lesson's bisection finds at the bottom of the chain. In the picture each panel is one derivative higher, and each new zero is closer to the centre. For exp the point xi can be solved for; in general it cannot, and only a bound on the derivative is used.

# %% [markdown]
# ## Step 11: measured error against the proved bound
#
# The cell tabulates `|e - T_n(1)|` beside the bound `M / (n+1)!` and draws the lesson's figure with your M.
#
# **Say it aloud:** "the absolute error is at most M times the distance to the n plus one, over n plus one factorial, where M is a ceiling for the next derivative on the whole segment."
#
# **Predict first:** with M = 3, is every row `True`? What happens to the last column if you set M = 1, which is not a valid ceiling for e^t on [0, 1]?

# %%
M = 3.0   # <- edit me: 3 is valid; try 1.0 to see an invalid ceiling fail
total = 0.0
for n in range(9):
    total = total + 1 / math.factorial(n)
    error = abs(math.e - total)
    bound = M / math.factorial(n + 1)
    print(f"n = {n}   error = {error:.3e}   bound = {bound:.3e}   error <= bound: {error <= bound}")
show(f042._error_vs_bound, M=M)

# %% [markdown]
# **What to notice.** With M = 3 every row is `True` and the bound is about twice the error. With M = 1 every row is `False`: a ceiling that is too small turns the guarantee into a false statement. In the figure each solid line (measured) lies below its dashed line (bound) when M is valid.

# %% [markdown]
# ## Step 12: a plot you can change: error and bound for sine at your x
#
# The cell plots, for one input x, the measured error of the sine polynomials and the bound `|x|^(n+1) / (n+1)!` against the degree.
#
# **Say it aloud:** "the bound depends on three things: the ceiling M, the distance from the centre, and the degree."
#
# **Predict first:** at x = 4 the bound for n = 3 is 4^4/24, larger than 10. Does the bound fall from the start, or rise first? At what degree does it drop below 0.001?

# %%
x_value = 4.0   # <- edit me: try 0.5, 1.0, 8.0
degrees = list(range(0, 21))
errors, bounds, running = [], [], 0.0
cycle = [0, 1, 0, -1]
for n in degrees:
    running = running + cycle[n % 4] * x_value**n / math.factorial(n)
    errors.append(max(abs(math.sin(x_value) - running), 1e-17))
    bounds.append(abs(x_value) ** (n + 1) / math.factorial(n + 1))
fig, ax = plt.subplots(figsize=(7, 4))
ax.semilogy(degrees, errors, "o-", label="measured error |sin x - T_n(x)|")
ax.semilogy(degrees, bounds, "s--", label="bound |x|^(n+1)/(n+1)!")
ax.set_xlabel("degree n")
ax.set_ylabel("error (log scale)")
ax.set_title(f"sine about 0, evaluated at x = {x_value}")
ax.set_xticks(degrees[::2])
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()
first_good = next(n for n, bound in zip(degrees, bounds) if bound < 1e-3)
print("largest bound:", round(max(bounds), 3), "  first degree with bound below 0.001:", first_good)

# %% [markdown]
# **What to notice.** At x = 4 the bound rises first (the powers of 4 outrun the small factorials), peaks, and falls only once the degree passes the distance. The measured error stays under it throughout. For sine the remainder does tend to 0 at every x, but far from the centre it takes many terms. The printed line gives the peak and the first degree at which the guarantee is below 0.001.

# %% [markdown]
# ## Step 13: where more terms make it worse
#
# The cell evaluates the polynomials of `ln(1 + x)` about 0 at an x you choose.
#
# **Say it aloud:** "the factorial alone does not make the remainder go to zero; the ceiling M can grow as fast."
#
# **Predict first:** at x = 2 the terms are 2, -2, 8/3, -4, ... Do they shrink? What will the error do as terms are added?

# %%
x_log = 2.0   # <- edit me: try 0.5, 0.9, 1.5
total = 0.0
for n in range(1, 13):
    total = total + (-1) ** (n + 1) * x_log**n / n
    if n in (1, 2, 4, 8, 12):
        print(f"n = {n:2d}   T_n = {total:11.4f}   error = {abs(math.log(1 + x_log) - total):10.4f}")

# %% [markdown]
# **What to notice.** At x = 2 the error grows from 0.9 to 221 as terms are added. At x = 0.5, twelve terms have absolute error about 6.41614e-6; six printed decimal places do not establish six-place accuracy. The series has radius of convergence 1 about 0; the radius concerns the limit of infinitely many terms, not the accuracy of one finite sum. For nonnegative x it represents ln(1 + x) up to and including 1. On [0, 2], f^(n+1)(t) = (-1)^n n!/(1+t)^(n+1), so M = n! and the bound at x = 2 is 2^(n+1)/(n+1). A growing bound alone does not prove divergence; here the series terms 2^k/k do not tend to zero.

# %% [markdown]
# ## Step 14: a smooth function its Taylor series misses
#
# The cell evaluates `f(x) = exp(-1/x^2)` for positive x near 0, divides it by a power of x, and draws the lesson's figure.
#
# **Say it aloud:** "smooth means derivatives of every order exist; analytic means equal to its own Taylor series nearby. They are different."
#
# **Predict first:** at x = 0.1 the exponent is -100. Is `f(0.1) / 0.1^10` large or small?

# %%
power = 10   # <- edit me: divide by x to this power
for x_small in [1.0, 0.5, 0.3, 0.2, 0.1, 0.05]:
    value = math.exp(-1 / x_small**2)
    print(f"x = {x_small:4.2f}   f(x) = {value:.3e}   f(x) / x^{power} = {value / x_small**power:.3e}")
show(f042._flat_function)

# %% [markdown]
# **What to notice.** Even after dividing by the tenth power of x, the values collapse toward 0. Every derivative at 0 is 0, so every Taylor polynomial about 0 is the zero function, and the error at any positive x is f(x) itself, whatever the degree.

# %% [markdown]
# ## Step 15: gradient descent on a quadratic
#
# The cell runs the update `x_new = x - eta * slope` on `f(x) = (curvature / 2) x^2` for several learning rates and draws the paths.
#
# **Say it aloud:** "each step multiplies x by one minus eta times the curvature; the size shrinks when eta times the curvature is below two."
#
# **Predict first:** with curvature 100 the threshold is 2/100 = 0.02. For eta = 0.019 the factor is -0.9. Does |x| shrink? For 0.021?

# %%
curvature = 100.0                            # <- edit me
etas = (0.005, 0.015, 0.019, 0.02, 0.021)    # <- edit me: exactly five learning rates
steps = 25                                   # <- edit me
print("threshold 2 / curvature =", 2 / curvature)
for eta in etas:
    x_now = 1.0
    for _ in range(steps):
        x_now = x_now - eta * curvature * x_now
    print(f"eta = {eta:.4f}   factor = {1 - eta * curvature:6.2f}   |x| after {steps} steps = {abs(x_now):.3e}")
show(f042._learning_rate, curvature=curvature, etas=etas, steps=steps)

# %% [markdown]
# **What to notice.** Below 0.02 the size shrinks, at 0.02 it stays at 1, above it grows. A negative factor jumps across the minimum every step. Change the curvature to 10 and the threshold moves to 0.2: the same learning rates are then all safe.

# %% [markdown]
# ## Step 16: first-order and second-order predictions of one step
#
# The cell compares the tangent-line prediction, the second-order Taylor prediction and the actual loss after one step from x = 1.
#
# **Say it aloud:** "the new loss equals the old loss minus eta g squared plus eta squared over two times the second derivative times g squared."
#
# **Predict first:** for eta = 0.021, compute `-eta g^2 (1 - eta * 100 / 2)` with g = 100. Is the change positive or negative?

# %%
eta_list = [0.005, 0.01, 0.019, 0.02, 0.021]   # <- edit me
start, lam = 1.0, 100.0
g_start = lam * start
for eta in eta_list:
    step = -eta * g_start
    first_order = 0.5 * lam * start**2 + g_start * step
    second_order = first_order + 0.5 * lam * step**2
    actual = 0.5 * lam * (start + step) ** 2
    print(f"eta = {eta:.3f}   first-order {first_order:8.2f}   second-order {second_order:7.2f}   actual {actual:7.2f}   change {actual - 50:7.2f}")

# %% [markdown]
# **What to notice.** The first-order model predicts a decrease for every learning rate, even impossible negative losses. The second-order model equals the actual loss, because the function is a quadratic. The change is negative below 0.02, zero at 0.02 and +10.5 at 0.021.

# %% [markdown]
# ## Step 17: the investigation, on a function that is not a quadratic
#
# The cell runs gradient descent on `f(x) = ln(cosh x)`, whose slope is `tanh x` and whose curvature `1 - tanh^2 x` is largest, equal to 1, at the minimum. The predicted threshold is 2.
#
# **Say it aloud:** "criterion decided before running: every eta below two converges with no loss increase; every eta above two fails to converge."
#
# **Predict first:** write down what you expect for eta = 1.9 and for eta = 2.1 before running.

# %%
start_point = 0.3   # <- edit me
for eta in [0.5, 1.0, 1.5, 1.9, 2.1, 2.5, 3.0]:
    x_now, increases = start_point, 0
    for _ in range(200):
        x_next = x_now - eta * math.tanh(x_now)
        if math.log(math.cosh(x_next)) > math.log(math.cosh(x_now)) + 1e-15:
            increases += 1
        x_now = x_next
    print(f"eta = {eta:.1f}   |x| after 200 steps = {abs(x_now):.3e}   loss increases = {increases:3d}")

# %% [markdown]
# **What to notice.** For the tested positive rates below 2, every final distance is below 1e-6, with no detected loss increase. The table measures a finite run; it does not prove convergence or display a two-cycle. For fixed 0 < eta < 2 the lesson proves convergence separately: 0 < tanh(x)/x <= 1 for x != 0 gives |x_new| < |x|. The decreasing magnitudes have a limit ell; continuity gives ell = |ell - eta tanh(ell)|, which forces ell = 0. To inspect the suspected cycle above 2, print consecutive signed iterates next.

# %% [markdown]
# ### Inspect the late signed iterates
#
# This cell repeats the eta = 2.1 run and prints consecutive late iterates and the two sides of the candidate cycle equation.
#
# **Say it aloud:** "a symmetric two-cycle would satisfy tanh of x equals two x divided by eta."
#
# **Predict first:** what would the sum of two consecutive iterates be in an exact symmetric cycle?

# %%
cycle_eta = 2.1   # <- edit me
cycle_x = 0.3
cycle_path = [cycle_x]
for _ in range(201):
    cycle_x = cycle_x - cycle_eta * math.tanh(cycle_x)
    cycle_path.append(cycle_x)
for k in range(198, 202):
    print(f"x_{k} = {cycle_path[k]:.16f}")
print(f"|x_200 + x_201| = {abs(cycle_path[200] + cycle_path[201]):.3e}")
for label, value in [("stored x_200", cycle_path[200]), ("rounded input 0.389", 0.389)]:
    print(f"{label}: tanh(x) = {math.tanh(value):.10f}; 2x/eta = {2 * value / cycle_eta:.10f}")

# %% [markdown]
# **What to notice.** With eta = 2.1, the printed tail alternates near +/-0.3892410192, with pair residual about 1.11e-16. This is finite numerical evidence. Evaluating both sides at the stored positive iterate gives about 0.3707057326. At the rounded input 0.389, they instead both round to 0.370 at three decimal places. Keep input rounding separate from output rounding.

# %% [markdown]
# ## Try it 1
#
# Build T_2 about 0 for `ln(1 + x)`, estimate ln(1.1), and compare the error with the bound `2 (0.1)^3 / 6`.

# %%
estimate = 0.1 - 0.1**2 / 2
truth = math.log(1.1)
print("T_2(0.1) =", round(estimate, 6), "  ln(1.1) =", round(truth, 6), "  error =", round(truth - estimate, 6), "  bound =", round(2 * 0.1**3 / 6, 6))
assert 0 < truth - estimate <= 2 * 0.1**3 / 6

# %% [markdown]
# **Worked answer.** The derivatives at 0 are 0, 1, -1, so T_2(x) = x - x^2/2 and T_2(0.1) = 0.095. The third derivative `2/(1+t)^3` is at most 2 on [0, 0.1], so the error is at most 1/3000 ≈ 0.000333 (0.0003333…, so an upper end written with six decimals must be rounded up), and it is positive. The measured error is 0.00031.

# %% [markdown]
# ## Try it 2
#
# Find the point c that the mean value theorem promises for the square root on [1, 4].

# %%
average = (math.sqrt(4) - math.sqrt(1)) / (4 - 1)
c_sqrt = bisect(lambda x: 1 / (2 * math.sqrt(x)) - average, 1.0, 4.0)
print("average slope =", average, "  c =", round(c_sqrt, 6), "  slope at c =", 1 / (2 * math.sqrt(c_sqrt)))
assert abs(c_sqrt - 9 / 4) < 1e-9

# %% [markdown]
# **Worked answer.** The average slope is (2 - 1)/3 = 1/3. Solve 1/(2 sqrt(c)) = 1/3: sqrt(c) = 3/2, so c = 9/4 = 2.25, inside (1, 4). It is not the midpoint 2.5.

# %% [markdown]
# ## Try it 3
#
# Find the smallest degree n for which the bound `3 / (n+1)!` guarantees `|e - T_n(1)| < 1e-10`, then measure the actual error.

# %%
n_needed = 0
while Fraction(3, math.factorial(n_needed + 1)) >= Fraction(1, 10**10):
    n_needed += 1
approximation = sum(Fraction(1, math.factorial(k)) for k in range(n_needed + 1))
print("smallest n:", n_needed, "  bound:", f"{3 / math.factorial(n_needed + 1):.3e}", "  observed error:", f"{abs(math.e - float(approximation)):.3e}")
assert n_needed == 13

# %% [markdown]
# **Worked answer.** n = 13: the bound 3/14! is 3.441e-11, while 3/13! is 4.818e-10, not small enough. The observed error, 1.229e-11, is under the bound. The degree was chosen from the guarantee, before looking at the true value.

# %% [markdown]
# ## Try it 4
#
# The central difference `[f(x+h) - f(x-h)] / (2h)` has error close to the third derivative at x times `h^2 / 6`. Test this for `f = exp` at x = 0, where every derivative is 1.

# %%
for h in [0.1, 0.01, 0.001]:
    measured = (math.exp(h) - math.exp(-h)) / (2 * h) - 1.0
    print(f"h = {h:5.3f}   measured error = {measured:.4e}   predicted h^2/6 = {h * h / 6:.4e}   ratio = {measured / (h * h / 6):.4f}")
assert abs(((math.exp(0.01) - math.exp(-0.01)) / 0.02 - 1.0) / (0.01**2 / 6) - 1) < 1e-3

# %% [markdown]
# **Worked answer.** Taylor's theorem at x + h and x - h, subtracted: the value terms and the second-derivative terms cancel, leaving twice the slope times h, plus two third-derivative remainders. Dividing by 2h gives an error close to the third derivative times `h^2 / 6`. The ratios printed are close to 1: tenfold smaller h, hundredfold smaller error.

# %% [markdown]
# ## Try it 5
#
# The loss `0.5 (x^2 + 100 y^2)` has curvature 1 along x and 100 along y. From (-9, 1), compare 100 steps of gradient descent with eta = 0.019 and with eta = 2/101, the rate that makes the worse of the two factors as small as possible.

# %%
curvatures = np.array([1.0, 100.0])
for eta in [0.019, 2 / 101]:
    p = np.array([-9.0, 1.0])
    for _ in range(100):
        p = p - eta * curvatures * p
    print(f"eta = {eta:.5f}   factors = {np.round(1 - eta * curvatures, 4)}   loss after 100 steps = {0.5 * float(np.sum(curvatures * p * p)):.4f}")

# %% [markdown]
# **Worked answer.** With 0.019 the factors are 0.981 and -0.9, and the loss after 100 steps is 0.8735, the number in the main tutorial's Chapter 18 table. With 2/101 both factors have size 0.9802, and the loss is about 1.657: higher, because from this start most of the loss is in the y direction, which now shrinks at 0.9802 per step and not 0.9. The best worst-case factor is a long-run statement; a given start and a fixed number of steps can favour another rate.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/05_calculus/042_mean_value_and_taylor_theorems.md) and work its "More practice, fully worked" section on paper.
