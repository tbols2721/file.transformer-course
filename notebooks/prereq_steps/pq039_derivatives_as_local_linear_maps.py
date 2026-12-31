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
# # Prereq 039 workbench: derivatives as local linear maps
#
# Companion to [lesson 039](../../prereq/lessons/05_calculus/039_derivatives_as_local_linear_maps.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the function, the base point and the increments of the secant table, the candidate coefficient in the remainder test, the remainders on the log-log plot, the function of the float experiment. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `numpy` is the array library. `sympy` does algebra with letters. The lesson's figures are drawn by `code/prereq_steps/figures/f039.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "from fractions import Fraction" makes the name `Fraction` available.
#
# **Predict first:** the cell prints the names of the figure functions it found. The lesson shows ten pictures. How many names do you expect?

# %%
import importlib.util
import math
import shutil
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f039.py"
spec = importlib.util.spec_from_file_location("f039", script)
f039 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f039)

TMP = Path(tempfile.mkdtemp(prefix="pq039_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print(sorted(name.strip("_") for name in dir(f039) if name.startswith("_") and not name.startswith("__")))

# %% [markdown]
# **What to notice.** Ten figure functions. `show(f039._secant_to_tangent, a=3.0)` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: the difference quotient, exactly
#
# The cell builds the table of difference quotients of a function at a base point, with exact fractions.
#
# **Say it aloud:** "f of a plus h, minus f of a, all divided by h": the change in the output per unit change in the input.
#
# **Predict first:** for `f(x) = x²` at `a = 3`, write the quotient for `h = 1/2` and for `h = −1/2` before you run. Which one is larger than 6?

# %%
def f(x):
    return x * x            # <- edit me: try x * x * x, or 5 * x - 7


a = Fraction(3)             # <- edit me
increments = [Fraction(1), Fraction(1, 2), Fraction(1, 4), Fraction(1, 8),
              Fraction(-1, 8), Fraction(-1, 4), Fraction(-1, 2), Fraction(-1)]   # <- edit me (never 0)

print("    h    a+h    f(a+h)  output change  quotient  as decimal")
for h in increments:
    output_change = f(a + h) - f(a)
    quotient = output_change / h
    print(f"{str(h):>5}  {str(a + h):>5}  {str(f(a + h)):>8}  {str(output_change):>13}  {str(quotient):>8}  {float(quotient):>10.4f}")

# %% [markdown]
# **What to notice.** `13/2` for `h = 1/2` and `11/2` for `h = −1/2`. The quotients come toward 6 from above for positive `h` and from below for negative `h`. No row shows 6. If you put `Fraction(0)` in the list, the division raises `ZeroDivisionError`: the quotient has no value at `h = 0`.

# %% [markdown]
# ## Step 2: secant lines turning into the tangent line
#
# The cell draws the lesson's first picture for your base point and increments.
#
# **Say it aloud:** "the secant line joins the base point to a second point on the curve; its slope is the difference quotient."
#
# **Predict first:** with increments 2, 1 and 0.5 at `a = 3`, what are the three secant slopes? What slope does the tangent line have?

# %%
base = 3.0                          # <- edit me
picture_increments = (2.0, 1.0, 0.5)   # <- edit me: up to five values
show(f039._secant_to_tangent, a=base, increments=picture_increments)

# %% [markdown]
# **What to notice.** Slopes `2a + h`: 8, 7 and 6.5, against the tangent's 6. Try `picture_increments = (1.0, 0.5, 0.25)` and watch the secants crowd onto the tangent. Try negative increments: the second point moves to the left of the base point and the secants are less steep than the tangent.

# %% [markdown]
# ## Step 3: the quotient as a function of h, for any function you choose
#
# This plot is yours to change. It shows the difference quotient against `h` for a function and a base point, with the two sides in different markers.
#
# **Say it aloud:** "the derivative is the height that both sides approach as h goes to zero; the point at h equals zero is missing."
#
# **Predict first:** for `g(x) = x³` at `a = 1` the quotient is `3 + 3h + h²`. Will the plotted points lie on a straight line?

# %%
def g(x):
    return x ** 3            # <- edit me: try abs(x) with centre = 0.0


centre = 1.0                 # <- edit me
sizes = np.array([1.0, 0.5, 0.25, 0.125, 0.0625])
right = (g(centre + sizes) - g(centre)) / sizes
left = (g(centre - sizes) - g(centre)) / (-sizes)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(sizes, right, "o", color="#0072B2", markersize=8, label="h > 0")
ax.plot(-sizes, left, "s", color="#D55E00", markersize=8, label="h < 0")
ax.axvline(0, color="black", linewidth=0.8, linestyle=":")
ax.set_xlabel("increment h")
ax.set_ylabel("difference quotient")
ax.set_title("Difference quotient against h: do the two sides approach one height?")
ax.legend()
ax.grid(alpha=0.3)
plt.show()
print("right side:", np.round(right, 4))
print("left side: ", np.round(left, 4))

# %% [markdown]
# **What to notice.** For `x³` at 1 the points lie on a curve (a parabola in `h`), and both sides approach 3. Now change `g` to `abs(x)` and `centre` to `0.0`: the circles sit at `+1`, the squares at `−1`, and no single height is approached. That is the corner.

# %% [markdown]
# ## Step 4: the ε–δ game on samples
#
# The cell plays the challenger and the defender for `x²` at 3, where the quotient is `6 + h` and the defender's rule is `δ = ε`.
#
# **Say it aloud:** "for every positive epsilon there is a positive delta such that every nonzero h smaller than delta in size puts the quotient within epsilon of the limit."
#
# **Predict first:** with `ε = 1/100` and the rule `δ = ε`, what is the largest distance from 6 among increments of size at most `δ/2`?

# %%
epsilon = Fraction(1, 100)      # <- edit me
delta = epsilon                 # the defender's rule; try delta = 2 * epsilon and see it fail
worst = Fraction(0)
for k in range(2, 200):
    for sign in (1, -1):
        h = sign * delta / k
        quotient = ((3 + h) ** 2 - 9) / h
        worst = max(worst, abs(quotient - 6))
print("epsilon", epsilon, "delta", delta, "largest distance found", worst, "below epsilon:", worst < epsilon)
show(f039._quotient_hole, a=3.0)

# %% [markdown]
# **What to notice.** The largest distance is `δ/2`, below ε. With `delta = 2 * epsilon` the largest distance found equals ε, and the test `worst < epsilon` fails: the rule must be chosen to work, and a program can refute a bad rule. It cannot prove a good one; the proof is the algebra `|(6 + h) − 6| = |h|`.

# %% [markdown]
# ## Step 5: the prediction and its exact error
#
# The cell predicts `f(a+h)` from `f(a)` and the derivative, then measures actual minus predicted: first with exact fractions, then with floats.
#
# **Say it aloud:** "new output is approximately old output plus derivative times input change; the error is h squared."
#
# **Predict first:** at `a = 3`, `h = 1/10`: the predicted value, the actual value and the error, as fractions. Then: what happens to the error when `h` is halved?

# %%
point = Fraction(3)                       # <- edit me
for h in [Fraction(1, 10), Fraction(1, 20), Fraction(1, 40), Fraction(-1, 10)]:   # <- edit me
    predicted = point ** 2 + 2 * point * h
    actual = (point + h) ** 2
    print(f"h = {str(h):>5}: predicted {str(predicted):>7}, actual {str(actual):>10}, error {str(actual - predicted):>6}, error/h {(actual - predicted) / h}")
print("floats:")
for h in [0.1, 0.05, 0.025]:
    predicted = 3.0 ** 2 + 6.0 * h
    actual = (3.0 + h) ** 2
    print(f"h = {h:>5}: predicted {predicted!r}, actual {actual!r}, error {actual - predicted!r}")
show(f039._square_area, a=3.0, h=0.5)

# %% [markdown]
# **What to notice.** Exact errors `1/100`, `1/400`, `1/1600`: halving `h` quarters the error, and `error/h` equals `h`. The float errors are near those values with rounding in the last digits (`0.010000000000001563`). In the picture the error is the small corner square; the two strips are the derivative part `2ah`.

# %% [markdown]
# ## Step 6: little-o, and the one coefficient that works
#
# The cell divides the remainder `f(a+h) − f(a) − m·h` by `h` for a candidate coefficient `m` and shrinking `h`.
#
# **Say it aloud:** "r of h is little-o of h: the remainder divided by h goes to zero."
#
# **Predict first:** for `x²` at 3 with the wrong candidate `m = 59/10`, what number do the ratios approach?

# %%
candidate = Fraction(59, 10)        # <- edit me: try Fraction(6) and Fraction(61, 10)
for power in range(1, 6):
    h = Fraction(1, 10 ** power)
    remainder = (3 + h) ** 2 - 9 - candidate * h
    print(f"h = {str(h):>8}: remainder/h = {remainder / h}")

# %% [markdown]
# **What to notice.** With `59/10` the ratios approach `1/10`: the remainder stays a fixed fraction of the step, so it is not `o(h)`. With `6` the ratios are `h` itself and go to 0. With `61/10` the first ratio is exactly 0 (a coincidence at `h = 1/10`) and the rest approach `−1/10`. Only one coefficient passes at every small increment.

# %% [markdown]
# ## Step 7: the order of a remainder on log–log axes
#
# The cell fits one straight line through all six points in logarithmic coordinates for each remainder, then draws the remainders on log–log axes.
#
# **Say it aloud:** "log r equals log C plus p times log h: a power law is a straight line whose slope is the exponent."
#
# **Predict first:** the slope for `h²`; for `3h² + h³`; for `|h|` to the power 1.5; for `h/100`.

# %%
my_remainders = {                       # <- edit me: add your own, for example "h^3": lambda h: h ** 3
    "h^2": lambda h: h ** 2,
    "3h^2 + h^3": lambda h: 3 * h ** 2 + h ** 3,
    "|h|^1.5": lambda h: np.abs(h) ** 1.5,
    "h/100": lambda h: h / 100,
}
steps = np.array([10.0 ** -k for k in range(1, 7)])
fig, ax = plt.subplots(figsize=(8, 5))
ax.loglog(steps, steps, "--", color="#666666", label="reference r = h (slope 1)")
for (name, r), marker in zip(my_remainders.items(), ["o", "^", "s", "x", "D", "v"]):
    values = r(steps)
    slope = np.polyfit(np.log10(steps), np.log10(values), 1)[0]
    ax.loglog(steps, values, marker=marker, label=f"{name}: fitted slope {slope:.3f}")
    print(f"{name:>12}: fitted slope {slope:.4f}")
ax.set_xlabel("increment h (logarithmic axis)")
ax.set_ylabel("|r(h)| (logarithmic axis)")
ax.set_title("Power-law examples: compare remainder slopes with 1")
ax.legend()
ax.grid(alpha=0.3, which="both")
plt.show()

# %% [markdown]
# **What to notice.** Slopes 2, about 2, 1.5 and 1. For an exact power law `|r(h)| = C·|h|^p` with `C > 0`, `|r(h)|/|h| = C·|h|^(p−1)` tends to zero exactly when `p > 1`. The cube remainder has leading term `3h²`, so its slope approaches 2. `h/100` has constant ratio `1/100` and fails. These formulas establish the limits; a fitted slope alone cannot. A general little-o remainder need not have a limiting slope above 1; see lesson Problem 5.

# %% [markdown]
# ## Step 8: linear on increments, affine on inputs
#
# The cell tests both linearity rules on the derivative map `h ↦ 6h`. For the tangent line `x ↦ 9 + 6(x − 3)`, it tests addition and the value at zero. The arrow `↦` is read "maps to": `h ↦ 6h` is the function that takes `h` and returns `6h`.
#
# **Say it aloud:** "D f at a, applied to h, equals f prime of a times h."
#
# **Predict first:** `L(2)` and `L(1) + L(1)` for the tangent line `L`. Are they equal?

# %%
slope_at_3 = Fraction(6)


def T(h):
    return slope_at_3 * h


def L(x):
    return 9 + slope_at_3 * (x - 3)


h1, h2 = Fraction(1, 10), Fraction(2, 10)      # <- edit me
print("T(h1 + h2) =", T(h1 + h2), "  T(h1) + T(h2) =", T(h1) + T(h2))
print("T(5 * h1)  =", T(5 * h1), "  5 * T(h1)     =", 5 * T(h1))
print("L(1 + 1)   =", L(Fraction(2)), "  L(1) + L(1)   =", L(Fraction(1)) + L(Fraction(1)), "  L(0) =", L(Fraction(0)))
show(f039._linear_vs_affine, a=3.0)

# %% [markdown]
# **What to notice.** `T` passes both rules. `L` fails: `3` against `−6`, and `L(0) = −9`. The picture shows one line twice: through the origin in increment coordinates, through `(3, 9)` in input–output coordinates.

# %% [markdown]
# ## Step 9: a derivative forces continuity; a corner shows the reverse fails
#
# The cell checks the bound `|f(3+h) − 9| ≤ 7|h|` and then computes the quotients of `|x|` at 0.
#
# **Say it aloud:** "near the base point the output cannot move more than a fixed multiple of how far the input moved."
#
# **Predict first:** does the bound hold at `h = 3/2`? Should it?

# %%
for h in [Fraction(9, 10), Fraction(-9, 10), Fraction(1, 100), Fraction(3, 2)]:    # <- edit me
    change = abs((3 + h) ** 2 - 9)
    print(f"h = {str(h):>6}: |change| = {str(change):>9}, 7|h| = {str(7 * abs(h)):>6}, holds: {change <= 7 * abs(h)}")
for h in [Fraction(1, 4), Fraction(-1, 4)]:
    print(f"|x| at 0, h = {str(h):>4}: quotient {(abs(h) - 0) / h}")
show(f039._continuity_wedge)

# %% [markdown]
# **What to notice.** The bound holds for `|h| < 1` and fails at `h = 3/2`. The theorem promised it only near the base point. For `|x|` the output change shrinks with `h` (continuous) and the quotient is `+1` or `−1` (no derivative).

# %% [markdown]
# ## Step 10: the power rule from the identity, and SymPy as a third route
#
# The cell prints the `n` terms of the quotient of `x^n` and their sum, then asks SymPy for the limit.
#
# **Say it aloud:** "the derivative of x to the n at a is n times a to the n minus one."
#
# **Predict first:** for `n = 4`, `a = 2`: the limit of each term, and the limit of the sum.

# %%
n, a_power = 4, Fraction(2)            # <- edit me
for h in [Fraction(1, 10), Fraction(1, 1000)]:
    terms = [(a_power + h) ** (n - 1 - j) * a_power ** j for j in range(n)]
    print(f"h = {str(h):>6}: terms {[round(float(t), 5) for t in terms]}, sum {float(sum(terms)):.5f}")
print("n * a^(n-1) =", n * a_power ** (n - 1))
x_symbol, h_symbol = sympy.symbols("x h")
quotient = sympy.cancel(((x_symbol + h_symbol) ** n - x_symbol ** n) / h_symbol)
print("SymPy quotient:", quotient)
print("SymPy limit:   ", sympy.limit(quotient, h_symbol, 0))
show(f039._cubic_tangents)

# %% [markdown]
# **What to notice.** Each of the four terms approaches `2³ = 8`, so the sum approaches 32. SymPy's quotient for `n = 4` is `h³ + 4h²x + 6hx² + 4x³`; setting the terms with `h` aside in the limit leaves `4x³`. In the picture the tangent at `−1` rises although the point is below the axis.

# %% [markdown]
# ## Step 11: units, and three zero derivatives
#
# The cell repeats the position example with the units written beside each value, then draws the three functions that share a zero derivative at 0.
#
# **Say it aloud:** "six metres per second times one tenth of a second is six tenths of a metre."
#
# **Predict first:** the error of the linear prediction in metres. Then: which of `x²`, `−x²`, `x³` has a minimum at 0?

# %%
q = Fraction(1)             # metres per second squared   # <- edit me
t = Fraction(3)             # seconds
dt = Fraction(1, 10)        # seconds
displacement = q * (t + dt) ** 2 - q * t ** 2
velocity = 2 * q * t
print("displacement", displacement, "m;  average velocity", displacement / dt, "m/s;  velocity", velocity, "m/s")
print("predicted", velocity * dt, "m;  error", displacement - velocity * dt, "m")
show(f039._zero_derivative)

# %% [markdown]
# **What to notice.** Error `1/100` metre, equal to `q·dt²`. In the picture the tangent is the same horizontal line three times, and the curve sits above it, below it, or crosses it.

# %% [markdown]
# ## Step 12: where the limit fails
#
# The cell prints ordinary and symmetric quotients at 0 for a jump and a corner.
#
# **Say it aloud:** "the symmetric quotient is the average of the right-side and left-side quotients."
#
# **Predict first:** the symmetric quotient of `|x|` at 0 for `h = 1/100`.

# %%
def step_function(x):
    return Fraction(1) if x >= 0 else Fraction(0)


for h in [Fraction(1, 100), Fraction(-1, 100)]:        # <- edit me
    for name, fn in [("step", step_function), ("abs ", abs)]:
        ordinary = (fn(h) - fn(Fraction(0))) / h
        symmetric = (fn(h) - fn(-h)) / (2 * h)
        print(f"{name} h = {str(h):>6}: ordinary {str(ordinary):>4}, symmetric {symmetric}")
show(f039._three_failures)

# %% [markdown]
# **What to notice.** For `|x|` the symmetric quotient is 0 at every `h`, while the ordinary quotient is `+1` or `−1`. A symmetric check cannot see a corner. For the step function the left-side quotient is `100`, and it grows without bound as `h` shrinks.

# %% [markdown]
# ## Step 13: the float failure
#
# The cell computes forward and central quotients in floats for `h = 10⁻¹ … 10⁻¹⁷` and draws the error against `h`.
#
# **Say it aloud:** "balancing truncation and rounding scales suggests a useful range of h; measured errors can fluctuate or partly cancel."
#
# **Predict first:** at which `h` is the forward quotient most accurate? What does it return at `h = 10⁻¹⁶`?

# %%
def experiment(x):
    return x ** 3                   # <- edit me: try x ** 5 or x ** 2


where = 1.0                         # <- edit me
exact = float(sympy.diff(experiment(x_symbol), x_symbol).subs(x_symbol, where))
print("machine epsilon:", sys.float_info.epsilon, "  exact derivative:", exact)
for k in range(1, 18):
    h = 10.0 ** -k
    forward = (experiment(where + h) - experiment(where)) / h
    central = (experiment(where + h) - experiment(where - h)) / (2 * h)
    print(f"h = 1e-{k:<2}  forward error {abs(forward - exact):.3e}   central error {abs(central - exact):.3e}")
show(f039._float_failure, f=experiment, a=where, true_derivative=exact, label="your function")

# %% [markdown]
# **What to notice.** The forward error falls to about `4e-09` at `h = 10⁻⁸` and then rises; at `h = 10⁻¹⁷` both quotients are 0 and the error is the whole derivative. The central error is smallest near `10⁻⁵` to `10⁻⁷`. With `x ** 2` the central quotient has no truncation error in exact arithmetic. Its float error comes from rounding and can fluctuate; it need not rise at every step to the left.

# %% [markdown]
# ## Try it 1
#
# Find the derivative of `f(x) = 3x² − 2x + 1` at `a = 2` from the difference quotient, and the exact error of the linear prediction at `h = 1/10`.

# %%
def p(x):
    return 3 * x * x - 2 * x + 1


for h in [Fraction(1, 10), Fraction(1, 100), Fraction(-1, 100)]:
    print(f"h = {str(h):>6}: quotient {(p(2 + h) - p(2)) / h}")
h = Fraction(1, 10)
error = p(2 + h) - (p(2) + 10 * h)
print("error at h = 1/10:", error)
assert error == 3 * h ** 2

# %% [markdown]
# **Worked answer.** `p(2 + h) = 9 + 10h + 3h²`, so the quotient is `10 + 3h` and the derivative is 10. The remainder is `3h²`; at `h = 1/10` it is `3/100`.

# %% [markdown]
# ## Try it 2
#
# Decide which of `h³`, `5h`, `h·|h|` and `|h|` are `o(h)`.

# %%
tests = {"h^3": lambda h: h ** 3, "5h": lambda h: 5 * h, "h|h|": lambda h: h * abs(h), "|h|": abs}
for name, r in tests.items():
    ratios = [r(Fraction(s, 10 ** k)) / Fraction(s, 10 ** k) for k in (1, 3, 5) for s in (1, -1)]
    print(f"{name:>5}: r/h at h = ±1/10, ±1/1000, ±1/100000 -> {[str(v) for v in ratios]}")
assert tests["h^3"](Fraction(1, 10)) / Fraction(1, 10) == Fraction(1, 100)

# %% [markdown]
# **Worked answer.** `h³/h = h²` and `h|h|/h = |h|` go to 0: both are `o(h)`. `5h/h = 5` and `|h|/h = ±1` do not go to 0: neither is `o(h)`.

# %% [markdown]
# ## Try it 3
#
# For `g(x) = x·|x|`, decide from the definition whether `g′(0)` exists.

# %%
def kinked(x):
    return x * abs(x)


for h in [Fraction(1, 10), Fraction(1, 1000), Fraction(-1, 1000), Fraction(-1, 10)]:
    print(f"h = {str(h):>7}: quotient {(kinked(h) - kinked(Fraction(0))) / h}")
assert (kinked(Fraction(-1, 1000)) - 0) / Fraction(-1, 1000) == Fraction(1, 1000)

# %% [markdown]
# **Worked answer.** The quotient is `|h|` on both sides, which goes to 0. So `g′(0) = 0` exists, although the factor `|x|` has a corner there. When a rule's hypotheses fail, use the definition.

# %% [markdown]
# ## Try it 4
#
# A loss is `L(w) = (2w − 3)²` and the parameter is `w = 1`. Take one gradient step `w − η·L′(w)` with `η = 1/16`, `1/8`, `1/4` and `3/8`. For which does the loss go down?

# %%
def loss(w):
    return (2 * w - 3) ** 2


w0 = Fraction(1)
slope = 4 * (2 * w0 - 3)
for eta in [Fraction(1, 16), Fraction(1, 8), Fraction(1, 4), Fraction(3, 8)]:
    w1 = w0 - eta * slope
    print(f"eta = {str(eta):>4}: new w {str(w1):>3}, predicted change {str(slope * (w1 - w0)):>3}, actual change {loss(w1) - loss(w0)}")
assert loss(w0 - Fraction(1, 8) * slope) == 0

# %% [markdown]
# **Worked answer.** `L′(1) = −4`. The actual change is `−16η + 64η²`: `−3/4`, `−1`, `0`, `+3`. The loss goes down for `η < 1/4`, is unchanged at `η = 1/4`, and goes up beyond. The derivative was right each time; the step was too large for the linear prediction.

# %% [markdown]
# ## Try it 5
#
# In floats, compare the central quotient of `x⁴` at 1 for `h = 10⁻³`, `10⁻⁶` and `10⁻¹²`. Which is closest to the exact derivative 4?

# %%
def fourth(x):
    return x ** 4


errors = {}
for k in (3, 6, 12):
    h = 10.0 ** -k
    estimate = (fourth(1.0 + h) - fourth(1.0 - h)) / (2 * h)
    errors[k] = abs(estimate - 4.0)
    print(f"h = 1e-{k:<2}: estimate {estimate!r}, error {errors[k]:.3e}")
assert errors[6] < errors[3] and errors[6] < errors[12]

# %% [markdown]
# **Worked answer.** `h = 10⁻⁶` wins. At `10⁻³` the truncation error `4h²` (about `4e-06`) dominates. At `10⁻¹²` the rounding error (about `10⁻¹⁶/h`, near `1e-04`) dominates.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/05_calculus/039_derivatives_as_local_linear_maps.md) and work its "More practice, fully worked" section on paper.
