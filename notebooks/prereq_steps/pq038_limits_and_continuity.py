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
# # Prereq 038 workbench: limits and continuity
#
# Companion to [lesson 038](../../prereq/lessons/05_calculus/038_limits_and_continuity.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the tolerances ε in the ε–δ game, a wrong δ strategy, a claimed limit and window for `|x|/x`, the tolerance of the limit-law and composition strategies, the bracket tolerance of bisection, the grid of the maximum search, the locations in the uniform-continuity comparison, the point of the float experiment, and the function in your own band-and-window plot. Change one value, predict the new output, run again.
#
# **Scope.** A cell tests finitely many inputs. The lesson's proofs cover all of them. Each "What to notice" says which of the two a result is.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. The lesson's figures are drawn by `code/prereq_steps/figures/f038.py`; the cell loads that file by its path so that the notebook can redraw the pictures from your numbers.
#
# **Say it aloud:** "from fractions import Fraction" makes the name `Fraction` available.
#
# **Predict first:** the cell prints the names of the figure functions it found. How many figures does the lesson show?

# %%
import importlib.util
import math
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f038.py"
spec = importlib.util.spec_from_file_location("f038", script)
f038 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f038)

TMP = Path(tempfile.mkdtemp(prefix="pq038_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print(sorted(name.strip("_") for name in dir(f038) if name.startswith("_") and not name.startswith("__")))

# %% [markdown]
# **What to notice.** Eight figure functions. `show(f038._epsilon_delta, eps_list=(2.0, 0.5))` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: the ε–δ game for `x²` at 3
#
# The challenger names ε. The function `delta_for` replies with δ = min(1, ε/7). `check_window` tests the reply at 4 000 exact inputs with `0 < |x − 3| < δ`. Then the lesson's picture is redrawn for the first two challenges.
#
# **Say it aloud:** "for every epsilon greater than zero there exists a delta greater than zero such that every x with zero less than the distance from x to three, less than delta, has x squared within epsilon of nine."
#
# **Predict first:** the three replies δ for ε = 2, 1/2 and 1/100. Will the worst error be closer to ε or to ε/2?

# %%
challenges = [Fraction(2), Fraction(1, 2), Fraction(1, 100)]   # <- edit me: positive Fractions; keep the first two at most 4 for the picture


def delta_for(eps):
    return min(Fraction(1), eps / 7)


def check_window(f, a, L, eps, delta, points_per_side=2000):
    """Worst |f(x) - L| over exact x with 0 < |x - a| < delta, or the first failing x."""
    worst = Fraction(0)
    for k in range(1, points_per_side + 1):
        step = delta * k / (points_per_side + 1)
        for x in (a - step, a + step):
            error = abs(f(x) - L)
            if not error < eps:
                return ("FAIL", x)
            worst = max(worst, error)
    return worst


square = lambda x: x * x
for eps in challenges:
    d = delta_for(eps)
    worst = check_window(square, Fraction(3), 9, eps, d)
    print(f"eps = {str(eps):6} delta = {str(d):6} worst error = {float(worst):.6f}  worst/eps = {float(worst / eps):.4f}")
show(f038._epsilon_delta, eps_list=tuple(float(e) for e in challenges[:2]))

# %% [markdown]
# **What to notice.** The replies are 2/7, 1/14 and 1/700, and the worst error is about 0.86 to 0.90 of ε: inside the band, with a margin, because the proof budgets 7 for a factor `|x + 3|` that is about 6 near 3. In the picture the thick part of the curve stays inside the dotted band. Three passing rows are evidence; the proof in the lesson (steps 9 to 15) covers every ε and every `x`.

# %% [markdown]
# ## Step 2: a strategy that is too generous
#
# The cell tests the reply δ = ε/`divisor` and, when it fails, prints a failing input.
#
# **Say it aloud:** "delta equals epsilon over six uses the value of the factor at three, where the definition never looks."
#
# **Predict first:** with ε = 1, does divisor 6 pass? Does 6.5? Does 7?

# %%
eps = Fraction(1)
divisors = [Fraction(6), Fraction(13, 2), Fraction(7)]   # <- edit me

for divisor in divisors:
    d = eps / divisor
    result = check_window(square, Fraction(3), 9, eps, d)
    if isinstance(result, tuple):
        x = result[1]
        print(f"delta = eps/{float(divisor):g}: FAIL at x = {x} = {float(x):.6f}, |x*x - 9| = {float(abs(x * x - 9)):.6f}")
    else:
        print(f"delta = eps/{float(divisor):g}: no failure at 4000 points, worst error {float(result):.6f}")

# %% [markdown]
# **What to notice.** Divisor 6 fails: an input near 3.1623 has error above 1. Divisors 6.5 and 7 pass. For ε = 1 the largest δ that works is `√10 − 3 ≈ 0.1623`, and 1/6.5 ≈ 0.1538 is below it. So δ = ε/6.5 works for this ε. It is not a strategy for every ε: the bound `|x + 3| < 6.5` holds only while δ ≤ 1/2, and for ε = 6.5 the reply δ = 1 admits inputs near 4, where the error is near 7. One failing input disproves a strategy. Passing points do not prove one.

# %% [markdown]
# ## Step 3: a limit where there is no value
#
# `g(x) = (x² − 1)/(x − 1)` near 1, with exact fractions, then at 1. The picture shows three cases: limit equal to value, limit different from value, no limit.
#
# **Say it aloud:** "x squared minus one over x minus one equals x plus one, for x not equal to one."
#
# **Predict first:** `g(1 + 1/1000)` as a fraction. What happens at `g(1)`?

# %%
offsets = [Fraction(1, 2), Fraction(-1, 10), Fraction(1, 1000)]   # <- edit me: nonzero Fractions


def g(x):
    return (x * x - 1) / (x - 1)


for h in offsets:
    x = 1 + h
    print(f"x = {str(x):9} g(x) = {str(g(x)):9} |g(x) - 2| = {str(abs(g(x) - 2)):6} |x - 1| = {abs(x - 1)}")
try:
    g(Fraction(1))
except ZeroDivisionError as e:
    print("g(1):", type(e).__name__)
show(f038._limit_vs_value)

# %% [markdown]
# **What to notice.** The output error equals the input distance in every row, so δ = ε works. `g(1)` raises `ZeroDivisionError`: no value, and the limit 2 exists anyway. In the middle panel the hollow circle (the limit) and the square (an assigned value 7) are at different heights: a limit and a value are separate facts.

# %% [markdown]
# ## Step 4: no limit, and the quantifier that fails
#
# For `|x|/x` at 0, you claim a limit `L` and a window δ. The cell answers with an input inside your window whose output is at least 1 from `L`.
#
# **Say it aloud:** "there is an epsilon, namely one, such that for every delta some x inside the punctured window has its output at least epsilon from L."
#
# **Predict first:** for your `L`, which of the inputs δ/2 and −δ/2 escapes?

# %%
claimed_L = Fraction(1, 3)          # <- edit me
claimed_delta = Fraction(1, 10**9)  # <- edit me: any positive Fraction


def sgn(x):
    return abs(x) / x


for x in (claimed_delta / 2, -claimed_delta / 2):
    distance = abs(sgn(x) - claimed_L)
    print(f"x = {x}: inside the window: {0 < abs(x) < claimed_delta}, sgn(x) = {sgn(x)}, distance from L = {distance}, escapes: {distance >= 1}")

# %% [markdown]
# **What to notice.** For `L = 1/3` the positive input is at distance 2/3 (no escape) and the negative input at distance 4/3 (escape). Whatever `L` you claim, one of the two escapes, because the outputs 1 and −1 are 2 apart and cannot both be within 1 of the same number. The failing quantifier is "there exists δ", for ε = 1.

# %% [markdown]
# ## Step 5: limit laws as functions that build strategies
#
# `delta_sum` and `delta_product` take δ strategies for `f` and `g` and return a δ strategy for `f + g` and `f · g`. The case is `f(x) = x`, `g(x) = 3x + 1` at `a = 2`.
#
# **Say it aloud:** "give each part half of epsilon, and take the smaller window."
#
# **Predict first:** for ε = 1, the δ for the sum and the δ for the product (the lesson computes both by hand).

# %%
eps = Fraction(1)   # <- edit me


def delta_sum(delta_f, delta_g):
    return lambda eps: min(delta_f(eps / 2), delta_g(eps / 2))


def delta_product(delta_f, delta_g, A, B):
    def strategy(eps):
        return min(delta_f(Fraction(1)), delta_g(eps / (2 * (abs(A) + 1))), delta_f(eps / (2 * (abs(B) + 1))))
    return strategy


a = Fraction(2)
f = lambda x: x
gg = lambda x: 3 * x + 1
delta_f = lambda eps: eps
delta_g = lambda eps: eps / 3
A, B = f(a), gg(a)
ds = delta_sum(delta_f, delta_g)(eps)
dp = delta_product(delta_f, delta_g, A, B)(eps)
ws = check_window(lambda x: f(x) + gg(x), a, A + B, eps, ds)
wp = check_window(lambda x: f(x) * gg(x), a, A * B, eps, dp)
print(f"eps = {eps}: sum delta = {ds}, worst error {float(ws):.6f};  product delta = {dp}, worst error {float(wp):.6f}")

# %% [markdown]
# **What to notice.** δ = 1/6 for the sum and 1/18 for the product, the hand values, and both worst errors are below ε. Each limit-law proof is a recipe that can be executed: old strategies in, new strategy out.

# %% [markdown]
# ## Step 6: the squeeze
#
# The cell evaluates `x² sin(1/x)` near 0 and compares it with the bounds `±x²`, then redraws the squeeze picture on the range you choose.
#
# **Say it aloud:** "a function trapped between two functions that share a limit has that limit."
#
# **Predict first:** is `sin(1/x)` at `x = 0.001` predictable without a calculator? Is `x² sin(1/x)` at `x = 0.001` larger than 10⁻⁶ in size?

# %%
x_max = 0.3   # <- edit me: half-width of the plotted range, for example 0.05

for x in [0.1, 0.01, -0.001]:
    value = x * x * math.sin(1 / x)
    print(f"x = {x:7}: sin(1/x) = {math.sin(1 / x):+.4f}   x^2 sin(1/x) = {value:+.3e}   bound x^2 = {x * x:.3e}   inside: {abs(value) <= x * x}")
show(f038._squeeze, x_max=x_max)

# %% [markdown]
# **What to notice.** The sine values (−0.5440, −0.5064, −0.8269) follow no simple pattern, and the product is inside `±x²` every time. The bound, not the value of the sine, forces the limit 0. These are float values: an illustration of the lesson's proof.

# %% [markdown]
# ## Step 7: composition is a two-stage game
#
# `f(u) = u²` after `g(x) = 3x + 1` at `a = 2`. The outer function is asked first: how close must its input be to 7? Its answer η is passed to the inner function.
#
# **Say it aloud:** "eta is delta f of epsilon; delta is delta g of eta."
#
# **Predict first:** η and δ for ε = 1.

# %%
eps = Fraction(1)   # <- edit me

outer_delta = lambda eps: min(Fraction(1), eps / 15)   # for u*u at u = 7
inner_delta = lambda eta: eta / 3                      # for 3x + 1 at x = 2
eta = outer_delta(eps)
d = inner_delta(eta)
worst = check_window(lambda x: (3 * x + 1) ** 2, Fraction(2), 49, eps, d)
print(f"eps = {eps}: eta = {eta}, delta = {d}, worst error {float(worst):.6f}")

# %% [markdown]
# **What to notice.** η = 1/15 and δ = 1/45; the worst error, about 0.937, is below 1. The tolerance travels backwards through the chain (from the output of `f` to the input of `g`) while values travel forwards.

# %% [markdown]
# ## Step 8: a sequence that disproves continuity, and floats as isolated points
#
# First the step function along `x_n = −1/n`. Then the gaps between 1.0 and its neighbouring floats.
#
# **Say it aloud:** "f is continuous at a exactly when f of x sub n tends to f of a for every sequence x sub n that tends to a."
#
# **Predict first:** `step(−1/n)` for large `n`, and `step(0)`. How many floats lie within 10⁻¹⁷ of 1.0?

# %%
radius = 1e-17   # <- edit me: try 1e-16 and 3e-16


def step(x):
    return 1 if x >= 0 else 0


print("step(-1/n):", [step(Fraction(-1, n)) for n in (1, 10, 1000, 10**6)], "  step(0):", step(0))
up, down = math.nextafter(1.0, 2.0), math.nextafter(1.0, 0.0)
print("gap above 1.0:", up - 1.0, "  gap below 1.0:", 1.0 - down)
print("floats among (below, 1.0, above) within the radius:", [x for x in (down, 1.0, up) if abs(x - 1.0) < radius])

# %% [markdown]
# **What to notice.** The outputs along the sequence are all 0 and the value at 0 is 1: one sequence shows that the step function is not continuous at 0. Within 10⁻¹⁷ of 1.0 there is only the float 1.0. Every float is an isolated point of the set of floats, so by the definition every function on floats is continuous there; "continuous" in machine learning is a statement about the real function that the code approximates.

# %% [markdown]
# ## Step 9: bisection, the computable side of the intermediate value theorem
#
# The cell brackets the zero of `x³ − x − 1` on `[1, 2]` to the width you ask for, with exact fractions, and redraws the lesson's picture.
#
# **Say it aloud:** "keep f of left at most zero and f of right above zero; replace the bracket by the half that keeps this true."
#
# **Predict first:** the number of steps for width below 1/1000. The first midpoint and the sign of the function there.

# %%
tol = Fraction(1, 1000)   # <- edit me
picture_steps = 5         # <- edit me: 1 to 8


def bisect(f, left, right, y, tol):
    steps = 0
    while right - left >= tol:
        middle = (left + right) / 2
        if f(middle) <= y:
            left = middle
        else:
            right = middle
        steps += 1
    return left, right, steps


cube = lambda x: x**3 - x - 1
lo, hi, steps = bisect(cube, Fraction(1), Fraction(2), 0, tol)
print(f"steps: {steps}   bracket: [{lo}, {hi}] = [{float(lo):.7f}, {float(hi):.7f}]")
print("f(lo) <= 0 < f(hi):", cube(lo) <= 0 < cube(hi), "  predicted steps:", math.floor(math.log2(1 / tol)) + 1)
show(f038._ivt_bisection, steps=picture_steps)

# %% [markdown]
# **What to notice.** Ten steps, because `2^10 = 1024` is the first power of 2 above 1000. The final bracket has exact end values of opposite sign. Together with the continuity of the polynomial (proved by the limit laws, not by this cell), the intermediate value theorem then says a zero lies inside. The cell never finds an input where the function is exactly 0.

# %% [markdown]
# ## Step 10: where the theorem's hypotheses are missing
#
# Bisection for `x² = 2` in floats until the bracket cannot be halved; then bisection on `1/x` across 0.
#
# **Say it aloud:** "the theorem needs real numbers and continuity; floats have gaps, and one over x is not continuous across zero."
#
# **Predict first:** is there a float whose float square is exactly 2.0? What does the "root" of `1/x` look like?

# %%
target = 2.0   # <- edit me: try 4.0 and 3.0

left, right, steps = 1.0, 2.0, 0
while True:
    middle = (left + right) / 2
    if middle == left or middle == right:
        break
    if middle * middle <= target:
        left = middle
    else:
        right = middle
    steps += 1
print("steps:", steps, " left:", repr(left), " left*left:", repr(left * left), " right:", repr(right), " right*right:", repr(right * right))
print("an end squares exactly to the target:", left * left == target or right * right == target)

lo, hi, _ = bisect(lambda x: 1 / x, Fraction(-1), Fraction(2), 0, Fraction(1, 10**5))
print(f"1/x: bracket [{float(lo):.7f}, {float(hi):.7f}], end values {float(1 / lo):.1f} and {float(1 / hi):.1f}")

# %% [markdown]
# **What to notice.** Binary64 has 53 significant bits: on `[1, 2)` the leading 1 leaves 52 fractional bits, with spacing `2⁻⁵²`. Each halving changes width `2⁻ⁿ` to `2⁻⁽ⁿ⁺¹⁾`. After 52 steps the ends are neighbouring floats with squares 1.9999999999999996 and 2.0000000000000004: no float squares to 2.0, so on the floats the theorem's conclusion fails for this function. For `1/x` the bracket closes on 0 and the end values are in the hundreds of thousands: a sign change without continuity is not a root. Report the function values at the bracket ends together with the bracket.

# %% [markdown]
# ## Step 11: a search always returns a maximum
#
# A grid search on three functions: `x(1 − x)` on `[0, 1]`, `x` on the open interval `(0, 1)`, and `x` for `x < 1` with value 0 at 1.
#
# **Say it aloud:** "attains its maximum means some input in the domain gives the largest output."
#
# **Predict first:** for which of the three does the answer stop changing when the grid is refined?

# %%
grid_sizes = [10, 100, 1000]   # <- edit me


def grid_max(f, n, closed):
    ks = range(0, n + 1) if closed else range(1, n)
    best = max((Fraction(k, n) for k in ks), key=f)
    return best, f(best)


hump = lambda x: x * (1 - x)
identity = lambda x: x
broken = lambda x: x if x < 1 else Fraction(0)
for n in grid_sizes:
    print(f"n = {n:5}: hump max {grid_max(hump, n, True)[1]} at {grid_max(hump, n, True)[0]};"
          f"  x on (0,1): {grid_max(identity, n, False)[1]};  broken: {grid_max(broken, n, True)[1]}")
show(f038._evt)

# %% [markdown]
# **What to notice.** The first answer is 1/4 at 1/2 for every grid. The other two are 9/10, 99/100, 999/1000: they move toward 1 with every refinement and never reach it, because the supremum 1 is not attained. A finite search cannot tell you this by a single run; the movement under refinement is the warning sign, and the extreme value theorem (continuous, closed, bounded) is the guarantee.

# %% [markdown]
# ## Step 12: one δ for all locations, or not
#
# For ε = 1/2 the cell computes the largest δ for `1/x` on `(0, 1)` and for `x²` on `[0, ∞)`, with square-function locations restricted to `[0, 3]`. Those larger-domain windows are sufficient on `[0, 3]` too. Then it redraws the lesson's picture.
#
# **Say it aloud:** "uniformly continuous: for every epsilon greater than zero there is one delta greater than zero that works at every location."
#
# **Predict first:** as the location for `1/x` moves from 1/2 to 1/1000, does the largest δ shrink in proportion to the location, or faster?

# %%
eps = Fraction(1, 2)                                                          # <- edit me
locations = [Fraction(1, 2), Fraction(1, 10), Fraction(1, 100), Fraction(1, 1000)]   # <- edit me: points of (0, 1)

for a in locations:
    d = eps * a * a / (1 + eps * a)
    print(f"1/x at a = {str(a):6}: largest delta = {str(d):9} = {float(d):.3e}")
for a in [0.0, 1.0, 2.0, 3.0]:
    print(f"x*x on [0, infinity) at a = {a}: largest delta = {math.sqrt(a * a + float(eps)) - a:.6f}")
show(f038._uniform, eps=float(eps))

# %% [markdown]
# **What to notice.** For `1/x` the largest δ falls from 1/10 to about 5 × 10⁻⁷: roughly like the square of the location, with no positive floor. For `x²` on `[0, ∞)` the displayed locations stop at 3, where the largest δ is about 0.082207. These windows also work on `[0, 3]`, so their positive floor proves uniform continuity on that restricted domain. Its endpoint has a larger best window: `3 − √(17/2) ≈ 0.084524`, because no input above 3 is tested. By contrast, an arbitrarily chosen sufficient window tending to zero would not disprove uniform continuity; that conclusion for `1/x` uses its largest windows.

# %% [markdown]
# ## Step 13: the continuous inverse by brackets
#
# For `f(x) = x²` at `x₀`, the cell chooses η, computes the two output gaps and takes the smaller as δ. Then it redraws the picture.
#
# **Say it aloud:** "f inverse of y equals x says the same as f of x equals y."
#
# **Predict first:** for `x₀ = 3` and η = 1/2: the two bracket outputs, the two gaps, and δ.

# %%
x0 = Fraction(3)       # <- edit me: positive
eta = Fraction(1, 2)   # <- edit me: positive and below x0

below, above = (x0 - eta) ** 2, (x0 + eta) ** 2
gap_below, gap_above = x0 * x0 - below, above - x0 * x0
delta = min(gap_below, gap_above)
print(f"bracket outputs: {below} and {above};  gaps: {gap_below} and {gap_above};  delta = {delta}")
for y in (x0 * x0 - delta * Fraction(999, 1000), x0 * x0 + delta * Fraction(999, 1000)):
    root = math.sqrt(y)
    print(f"y = {float(y):.5f}: sqrt(y) = {root:.5f}, distance from x0 = {abs(root - float(x0)):.5f}, below eta: {abs(root - float(x0)) < eta}")
show(f038._inverse, x0=float(x0), eta=float(eta))

# %% [markdown]
# **What to notice.** Outputs 25/4 and 49/4, gaps 11/4 and 13/4, δ = 11/4. Outputs within δ of 9 have square roots within η of 3: the lower test point is almost at the edge (distance 0.4995), the upper one is well inside (0.4279), because δ was the smaller gap. In the picture the roles of the axes are exchanged: the horizontal band is the input window of the inverse. The vertical strip has half-width η = 1/2; it is inside the wider requested ε = 1 band from the lesson. The strip is an η band, not the full ε band.

# %% [markdown]
# ## Step 13b: the inverse at the included endpoint
#
# The interior formula needs a positive bracket on both sides. It gives zero at `x₀ = 0`, so use a one-sided construction for the square root: given ε > 0, choose δ = ε². If 0 ≤ y < δ and x = √y, then x ≥ 0. If x ≥ ε, squaring gives y ≥ ε², a contradiction. Thus 0 ≤ √y < ε.
#
# **Say it aloud:** "delta equals epsilon squared; every nonnegative input below delta has square root below epsilon."
#
# **Predict first:** what δ answers ε = 1/10? Does the endpoint y = 0 pass too?

# %%
from fractions import Fraction

for eps in [Fraction(1), Fraction(1, 10), Fraction(1, 1000)]:
    delta = eps * eps
    root = eps / 2
    y = root * root
    print(f"eps={eps}, delta={delta}, y={y}, sqrt(y)={root}")
    print("input in window:", 0 <= y < delta, "root in band:", 0 <= root < eps)

# %% [markdown]
# **What to notice.** The cell constructs rational squares, so `root` is their exact nonnegative square root. For ε = 1/10, δ = 1/100, and y = 1/400 has square root 1/20, strictly inside the requested band. All three samples pass. At y = 0 the error is zero, so it passes for every ε > 0. The one-sided proof above covers every allowed y in the window, not only these samples.

# %% [markdown]
# ## Step 14: the investigation: a limit in floats
#
# The quotient `(x² − a²)/(x − a)` has limit `2a` at `a`. The cell computes it in floats for `x = a + h` with `h` from 10⁻¹ to 10⁻¹⁷ and draws the error.
#
# **Say it aloud:** "in real numbers the error is exactly h; the question is what the float computation does."
#
# **Predict first:** write down what you expect for `h = 10⁻⁴`, `10⁻¹⁰`, `10⁻¹⁴` and `10⁻¹⁷` before running.

# %%
a = 3.0   # <- edit me: try 1.0 and 0.1

for k in [4, 7, 10, 13, 14, 15, 17]:
    h = 10.0 ** -k
    x = a + h
    try:
        print(f"h = 1e-{k:02d}: error = {abs((x * x - a * a) / (x - a) - 2 * a):.3e}")
    except ZeroDivisionError:
        print(f"h = 1e-{k:02d}: ZeroDivisionError (a + h is stored as a)")
show(f038._float_limit, a=a)

# %% [markdown]
# **What to notice.** At `a = 3`: the error equals `h` at 10⁻⁴, is 9.770 × 10⁻⁸ at 10⁻⁷, is exactly zero at 10⁻¹⁰, jumps to 8.889 × 10⁻³ and 8.696 × 10⁻² at 10⁻¹³ and 10⁻¹⁴, is zero again at 10⁻¹⁵, and has no value at 10⁻¹⁷. Moving the input closer did not keep making the error smaller. The real-number definition is not broken; the float computation is a different function on a set of isolated points.

# %% [markdown]
# ## Step 15: your own band and window
#
# Choose a function, a point, a tolerance ε and a reply δ. The cell draws the ε band and the δ window and tests the reply on 2 000 sample inputs.
#
# **Say it aloud:** "the graph over the window must stay inside the band."
#
# **Predict first:** for `x³` at 2 with ε = 1, does δ = 1/19 pass? Does δ = 0.1?

# %%
my_f = lambda x: x**3   # <- edit me
my_a = 2.0              # <- edit me
my_eps = 1.0            # <- edit me
my_delta = 1 / 19       # <- edit me: try 0.1

L = my_f(my_a)
xs = np.linspace(my_a - 3 * my_delta, my_a + 3 * my_delta, 601)
inside = np.abs(xs - my_a) < my_delta
window = xs[inside & (xs != my_a)]
worst = float(np.max(np.abs(my_f(window) - L)))
print(f"L = {L}, worst sampled error inside the window = {worst:.4f}, below eps: {worst < my_eps}")

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.axhspan(L - my_eps, L + my_eps, facecolor="#E69F00", alpha=0.3, hatch="..", edgecolor="#E69F00", label="ε band around L")
ax.axvspan(my_a - my_delta, my_a + my_delta, facecolor="#0072B2", alpha=0.18, hatch="//", edgecolor="#0072B2", label="δ window around a")
ax.plot(xs, my_f(xs), color="black", linewidth=1.5, label="f")
ax.plot(xs[inside], my_f(xs[inside]), color="#D55E00", linewidth=4, label="graph over the window")
ax.plot([my_a], [L], marker="o", markersize=9, markerfacecolor="white", markeredgecolor="black", markeredgewidth=2)
ax.set_xlabel("input x")
ax.set_ylabel("output f(x)")
ax.set_title(f"ε = {my_eps:g}, δ = {my_delta:.4g}: sampled inputs pass: {worst < my_eps}")
ax.legend(loc="upper left")
plt.show()

# %% [markdown]
# **What to notice.** With δ = 1/19 the worst sampled error is about 0.64 and the thick part of the curve stays inside the band. With δ = 0.1 it leaves through the top of the band (errors up to about 1.26 near the edge 2.1, where `2.1³ = 9.261`). The samples can show a failure; a pass on samples is evidence, and Problem 5 of the lesson proves δ = min(1, ε/19).

# %% [markdown]
# ## Try it 1
#
# Prove on paper that `1/x → 1/2` as `x → 2`, with a formula for δ. Then test your formula for ε = 1/10 and ε = 1/1000.

# %%
def t1_delta(eps):
    return min(Fraction(1), 2 * eps)


for e in [Fraction(1, 10), Fraction(1, 1000)]:
    d = t1_delta(e)
    w = check_window(lambda x: 1 / x, Fraction(2), Fraction(1, 2), e, d)
    print(f"eps = {e}: delta = {d}, worst error = {float(w):.6f}, below eps: {w < e}")
assert t1_delta(Fraction(1, 10)) == Fraction(1, 5)

# %% [markdown]
# **Worked answer.** `|1/x − 1/2| = |x − 2|/(2|x|)`. If `|x − 2| < 1` then `x > 1`, so `1/(2|x|) < 1/2` and the error is at most `|x − 2|/2` (both sides are zero at `x = 2`). Choose δ = min(1, 2ε): then the error is below δ/2 ≤ ε. For ε = 1/10, δ = 1/5 and the worst sampled error is about 0.0555; for ε = 1/1000, δ = 1/500 and it is about 0.0005. Both are roughly half of ε: the bound `1/(2|x|) < 1/2` is generous near `x = 2`, where the factor is about 1/4.

# %% [markdown]
# ## Try it 2
#
# `f(x) = x` for `x ≠ 2` and `f(2) = 5`. Does `lim_{x→2} f(x)` exist? Is `f` continuous at 2? Name an ε for which every δ fails the continuity test, and an input that shows it for δ = 1/1000.

# %%
def t2(x):
    return Fraction(5) if x == 2 else x


d = Fraction(1, 1000)
x = 2 + d / 2
print("limit test with L = 2:", check_window(t2, Fraction(2), 2, Fraction(1, 100), Fraction(1, 100)))
print(f"continuity test, eps = 1, delta = {d}: x = {x}, |f(x) - f(2)| = {abs(t2(x) - t2(Fraction(2)))}")
assert abs(t2(x) - t2(Fraction(2))) >= 1

# %% [markdown]
# **Worked answer.** The limit exists and is 2: for `x ≠ 2`, `|f(x) − 2| = |x − 2|`, so δ = ε works (the check prints the worst error 20/2001, below 1/100, and no failure). `f` is not continuous at 2, because the value there is 5 and the limit is 2. Take ε = 1. For any δ, let `x = 2 + min(δ, 1)/2`; then `|x − 2| < δ` and `|f(x) − f(2)| = 5 − x ≥ 2.5 ≥ 1`. For δ = 1/1000 the input 4001/2000 gives the distance 5999/2000. The three-question test: value defined, yes; limit exists, yes; equal, no.

# %% [markdown]
# ## Try it 3
#
# Show that `x³ + x − 1` has a zero in `[0, 1]`, and bracket it to width below 1/1000. How many bisection steps are needed, and why?

# %%
t3 = lambda x: x**3 + x - 1
lo3, hi3, steps3 = bisect(t3, Fraction(0), Fraction(1), 0, Fraction(1, 1000))
print("t3(0) =", t3(0), " t3(1) =", t3(1))
print(f"steps: {steps3}, bracket [{lo3}, {hi3}] = [{float(lo3):.6f}, {float(hi3):.6f}], signs differ: {t3(lo3) <= 0 < t3(hi3)}")
assert steps3 == 10

# %% [markdown]
# **Worked answer.** The function is a polynomial, so it is continuous on `[0, 1]`. Its end values are −1 and 1, and 0 is between them, so the intermediate value theorem gives a zero. Bisection halves the width each step; the width after `n` steps is `1/2^n`, and `1/2^n < 1/1000` first holds at `n = 10`. The bracket is `[349/512, 699/1024]`, about `[0.681641, 0.682617]`. The function is strictly increasing (both `x³` and `x` are), so the zero is the only one; the theorem alone does not say that.

# %% [markdown]
# ## Try it 4
#
# Is `x²` uniformly continuous on `[0, 10]`? Give a δ for each ε. Then show with pairs of inputs that the same δ fails on all of ℝ.

# %%
e4 = Fraction(1, 2)
d4 = e4 / 20
pairs_inside = [(Fraction(k, 7), Fraction(k, 7) + d4 * Fraction(99, 100)) for k in range(0, 69)]
worst_inside = max(abs(x * x - y * y) for x, y in pairs_inside if y <= 10)
print(f"on [0, 10]: delta = {d4}, worst output gap over the sample pairs = {float(worst_inside):.4f}, below eps: {worst_inside < e4}")
for x in [Fraction(10), Fraction(100), Fraction(1000)]:
    y = x + d4 / 2
    print(f"x = {x}: inputs {d4 / 2} apart, outputs {float(abs(y * y - x * x)):.4f} apart")

# %% [markdown]
# **Worked answer.** For `x`, `y` in `[0, 10]`: `|x² − y²| = |x − y||x + y| ≤ 20|x − y|`. So δ = ε/20 works at every location: uniformly continuous, with Lipschitz constant 20. For ε = 1/2, δ = 1/40, and the sampled pairs have output gaps up to about 0.48. On ℝ the same input gap 1/80 gives output gaps 0.2502 at `x = 10`, 2.5002 at `x = 100` and 25.0002 at `x = 1000`: the gap is `(1/80)(2x + 1/80)`, which grows without bound, so no single δ serves ε = 1/2 everywhere.

# %% [markdown]
# ## Try it 5
#
# The logistic loss of one example is `log(1 + e^(−w))`. Does it attain a minimum over all real `w`? Does `log(1 + e^(−w)) + 0.05 w²` attain one? Use the cell for evidence and the extreme value theorem for the argument.

# %%
lam = 0.1   # <- edit me: the penalty is lam * w * w / 2

loss = lambda w: math.log1p(math.exp(-w))
penalised = lambda w: loss(w) + 0.5 * lam * w * w
print("loss at w = 0, 10, 30:", [f"{loss(w):.3e}" for w in (0, 10, 30)])
R = math.sqrt(2 * math.log(2) / lam)
grid = [-R + 2 * R * k / 100000 for k in range(100001)]
best = min(grid, key=penalised)
print(f"R = {R:.4f}, penalised(0) = {penalised(0):.6f}, grid minimiser = {best:.4f}, value = {penalised(best):.6f}")

# %% [markdown]
# **Worked answer.** The loss is positive for every `w` and falls toward 0 (6.931 × 10⁻¹, 4.540 × 10⁻⁵, 9.358 × 10⁻¹⁴ in the run): its infimum 0 is not attained, so there is no minimiser. The domain ℝ is not bounded, so the extreme value theorem does not apply. With the penalty: outside `[−R, R]`, where `R = √(2 log 2/λ) ≈ 3.7233` for λ = 0.1, the penalty alone exceeds `log 2`, the value at 0. On the closed bounded interval `[−R, R]` the continuous function attains a minimum, and that minimum is at most the value at 0, so it is the minimum over all of ℝ. The grid finds it near `w = 1.6335` with value about 0.3118; the grid locates it approximately, the theorem says it exists.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/05_calculus/038_limits_and_continuity.md) and work its "More practice, fully worked" section on paper.
