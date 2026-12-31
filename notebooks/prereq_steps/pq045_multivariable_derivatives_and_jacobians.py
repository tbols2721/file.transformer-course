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
# # Prereq 045 workbench: multivariable derivatives, gradients and Jacobians
#
# Companion to [lesson 045](../../prereq/lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the base point, the perturbation, the step of a difference quotient, a direction, the size of a staircase, the radius of a circle of changes, and the factor of a unit change. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f045.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "from fractions import Fraction" makes the name `Fraction` available.
#
# **Predict first:** the lesson shows nine figures. How many drawing functions will the cell list?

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

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f045.py"
spec = importlib.util.spec_from_file_location("f045", script)
f045 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f045)

TMP = Path(tempfile.mkdtemp(prefix="pq045_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


figure_names = sorted(name.strip("_") for name in dir(f045)
                      if name.startswith("_") and not name.startswith("__") and len(name) > 3)
print(figure_names)
print(len(figure_names), "drawing functions")

# %% [markdown]
# **What to notice.** Nine drawing functions, one per figure of the lesson. `show(f045._slices, point=(2.0, 1.0))` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: a function of two inputs, and the size of a change
#
# The cell defines `f(x, y) = x²y + 3y`, evaluates it at a base point, adds a perturbation `h`, and measures the length of `h`.
#
# **Say it aloud:** "f of x and y equals x squared times y plus three y." "The norm of h is the square root of the sum of the squares of its components."
#
# **Predict first:** with `a = (2, 1)` and `h = (0.01, -0.02)`, is `f(a + h)` larger or smaller than `f(a) = 7`? (The partial derivatives at `a` are 4 and 7.)

# %%
def f(x, y):
    return x * x * y + 3 * y


a = (2.0, 1.0)          # <- edit me: the base point
h = (0.01, -0.02)       # <- edit me: the perturbation

length = math.hypot(h[0], h[1])
moved = (a[0] + h[0], a[1] + h[1])
print("f(a)      =", f(*a))
print("a + h     =", moved)
print("f(a + h)  =", round(f(*moved), 6))
print("length of h =", round(length, 5))
show(f045._ball_and_directions, point=a, radius=0.6)

# %% [markdown]
# **What to notice.** `f(a + h)` is about `6.8993`: smaller, because `4·0.01 + 7·(−0.02) = −0.10`. The picture shows the base point, a ball around it, and eight changes of equal length. They cross different numbers of contour lines: the output responds differently in different directions.

# %% [markdown]
# ## Step 2: a partial derivative is the slope of a slice
#
# The cell computes the difference quotient of the definition with exact fractions, for a step `t` that shrinks, moving `x` only and then `y` only. Then it draws the two slices.
#
# **Say it aloud:** "partial f, partial x, at the point a: the limit as t goes to zero of f at a plus t e one, minus f at a, over t."
#
# **Predict first:** by hand, `[f(2 + t, 1) − f(2, 1)]/t = 4 + t`. What is it for `t = 1/100`? What is the quotient in `y` for every `t`?

# %%
point = (Fraction(2), Fraction(1))   # <- edit me: the point, as exact fractions
steps = [Fraction(1, 10 ** k) for k in range(5)]

base = f(*point)
print("t         quotient in x      quotient in y")
for t in steps:
    in_x = (f(point[0] + t, point[1]) - base) / t
    in_y = (f(point[0], point[1] + t) - base) / t
    print(f"{str(t):9s} {str(in_x):18s} {str(in_y)}")
show(f045._slices, point=(float(point[0]), float(point[1])))

# %% [markdown]
# **What to notice.** The x-quotient is exactly `4 + t` (`401/100` at `t = 1/100`) and tends to 4. The y-quotient is exactly 7 at every `t`, because the y-slice is a straight line. In the picture, the slope of each tangent is one partial derivative. Change `point` to `(1, 2)`: the formulas `2xy` and `x² + 3` give 4 and 4.

# %% [markdown]
# ## Step 3: the Jacobian, one column per nudge
#
# The cell builds the Jacobian of `P(x, y, z) = (xy + z, yz²)` by finite differences, one input at a time, and compares it with the hand formulas `[[y, x, 1], [0, z², 2yz]]`.
#
# **Say it aloud:** "outputs by inputs." "All rows, column j, gets the change of every output per unit of input j."
#
# **Predict first:** `P` has three inputs and two outputs. What is the shape of its Jacobian? What is the entry in row 2, column 1, and why?

# %%
def P(v):
    x, y, z = v
    return np.array([x * y + z, y * z * z])


def numerical_jacobian(func, at, step=1e-6):
    at = np.asarray(at, dtype=float)
    out = func(at)
    J = np.zeros((out.size, at.size))          # outputs by inputs
    for j in range(at.size):
        plus, minus = at.copy(), at.copy()
        plus[j] += step
        minus[j] -= step
        J[:, j] = (func(plus) - func(minus)) / (2 * step)   # one nudge fills one column
    return J


p_point = [2.0, 3.0, 1.0]   # <- edit me: the point (x, y, z)

x, y, z = p_point
J_formula = np.array([[y, x, 1.0], [0.0, z * z, 2 * y * z]])
J_numeric = numerical_jacobian(P, p_point)
print("shape:", J_numeric.shape)
print("by finite differences:")
print(np.round(J_numeric, 6))
print("by the formulas:")
print(J_formula)
print("largest difference:", f"{np.max(np.abs(J_numeric - J_formula)):.1e}")
show(f045._jacobian_grid, point=tuple(p_point))

# %% [markdown]
# **What to notice.** Shape `(2, 3)`: two outputs, three inputs. Row 2, column 1 is 0 because the second output `yz²` does not contain `x`. The two tables agree to about nine decimal places. The grid picture labels rows by outputs and columns by inputs.

# %% [markdown]
# ## Step 4: the total derivative and its remainder
#
# The cell takes `f` at `a = (2, 1)` with the linear map `A = [4 7]`, and prints the ratio `|r(h)| / ‖h‖` for a direction of your choice while `h` shrinks. Then it draws the sizes of the linear prediction and of the remainder on logarithmic axes.
#
# **Say it aloud:** "f at a plus h equals f at a, plus A h, plus r of h; and the norm of r of h over the norm of h tends to zero."
#
# **Predict first:** when the length of `h` is divided by 10, by what factor does the ratio change? By what factor does the remainder itself change?

# %%
direction = (1, 1)   # <- edit me: any direction with whole-number components, not (0, 0)

A = (4, 7)
pa = (Fraction(2), Fraction(1))
print("t          |r(h)| / length of h")
for k in range(1, 6):
    t = Fraction(1, 10 ** k)
    hh = (t * direction[0], t * direction[1])
    actual = f(pa[0] + hh[0], pa[1] + hh[1]) - f(*pa)
    predicted = A[0] * hh[0] + A[1] * hh[1]
    remainder = actual - predicted
    size = float(t) * math.hypot(direction[0], direction[1])
    print(f"{str(t):10s} {float(abs(remainder)) / size:.3e}")
show(f045._remainder_orders, direction=(float(direction[0]), float(direction[1])))

# %% [markdown]
# **What to notice.** The ratio falls by about 10 per row, so the remainder falls by about 100: it behaves like the square of the length. For the default direction, the prediction has slope 1 and the remainder's slope approaches 2 as the step shrinks. Its exact formula is `5t²+t³`, so the factors are not exactly 100. Try `direction = (0, 1)`: the remainder is exactly zero along `y` (the plot then has no remainder line to draw on a logarithmic axis, which cannot show zero).

# %% [markdown]
# ## Step 5: two functions whose partial derivatives mislead
#
# The cell evaluates `xy/(x² + y²)` near the origin along the axes and the diagonal, then computes the slope of `x³/(x² + y²)` at the origin along several directions and compares each with the prediction of the row `[1 0]` built from its partial derivatives.
#
# **Say it aloud:** "the partial derivatives exist, and the function is still not differentiable."
#
# **Predict first:** the slope of `x³/(x² + y²)` along `(v₁, v₂)` is `v₁³/(v₁² + v₂²)`. What is it along `(1, 1)`? What does the row `[1 0]` predict?

# %%
def first(xv, yv):
    if xv == 0 and yv == 0:
        return Fraction(0)
    return Fraction(xv * yv) / (xv * xv + yv * yv)


def second(xv, yv):
    if xv == 0 and yv == 0:
        return Fraction(0)
    return Fraction(xv ** 3) / (xv * xv + yv * yv)


tiny = Fraction(1, 10 ** 6)                      # <- edit me: how close to the origin
test_directions = [(1, 0), (0, 1), (1, 1), (1, 2), (-1, 1)]   # <- edit me

print("xy/(x^2+y^2): on x-axis", first(tiny, 0), " on y-axis", first(0, tiny), " on diagonal", first(tiny, tiny))
for v in test_directions:
    slope = (second(tiny * v[0], tiny * v[1]) - second(0, 0)) / tiny
    print(f"direction {str(v):8s} slope {str(slope):5s} the row [1 0] predicts {v[0]}")
show(f045._counterexamples)

# %% [markdown]
# **What to notice.** The first function is 0 on both axes and `1/2` on the diagonal however close you go: not continuous at the origin. The second has `D_v g(0, 0) = 1/2` along `(1, 1)` where the row predicts 1. Both numbers are per unit of `t`: `(1, 1)` has length `sqrt(2)`, so per unit distance they are `cos³45° ≈ 0.354` and `cos 45° ≈ 0.707`, the values of the two curves at 45 degrees in the right panel. In the right panel the true slopes and the linear model touch only at the axis directions, which are the only directions a one-coordinate check ever tests.

# %% [markdown]
# ## Step 6: the staircase proof with numbers
#
# The cell walks from `a` to `a + h` one coordinate at a time, finds the mean-value point on each leg, and prints the remainder and its bound.
#
# **Say it aloud:** "the total change equals the sum of the changes along the legs; each leg's change is a step times a partial derivative at some point of the leg."
#
# **Predict first:** with `h = (1/2, 1/4)`, the first leg runs from `x = 2` to `x = 5/2` with `y = 1`. The slice is `x² + 3`. At which `x` between them does the slope `2x` equal the average slope of the leg?

# %%
stair_h = (Fraction(1, 2), Fraction(1, 4))   # <- edit me: the change h, as fractions (first component not zero)

sa = (Fraction(2), Fraction(1))
z1 = (sa[0] + stair_h[0], sa[1])
z2 = (sa[0] + stair_h[0], sa[1] + stair_h[1])
leg1, leg2 = f(*z1) - f(*sa), f(*z2) - f(*z1)
c1 = leg1 / stair_h[0] / (2 * sa[1])
linear = stair_h[0] * 4 + stair_h[1] * 7
print("leg 1 + leg 2 =", leg1, "+", leg2, "=", leg1 + leg2, "  direct:", f(*z2) - f(*sa))
print("mean-value point of leg 1: x =", c1)
print("linear model:", linear, "  remainder:", leg1 + leg2 - linear)
show(f045._staircase, h=(float(stair_h[0]), float(stair_h[1])))

# %% [markdown]
# **What to notice.** The average slope of the first leg is `(9/4)/(1/2) = 9/2`, and `2x = 9/2` at `x = 9/4`, between 2 and 5/2. The legs add to the direct change exactly. The remainder `13/16` comes only from using slopes at `a` in place of slopes at the mean-value points. Make the default `h` ten times smaller and the remainder changes from `13/16` to `121/16000`, a reduction factor of `13000/121`. For successively smaller steps along this direction, the factor approaches 100; it is not exactly 100.

# %% [markdown]
# ## Step 7: a Jacobian and its actual error
#
# The cell uses `F(x, y) = (x² + y, xy, x − 2y)` at `(2, 3)`: the linear prediction `J h`, the actual change and the remainder, with exact fractions. Then it draws what `F` and its linear model do to a circle of input changes.
#
# **Say it aloud:** "the Jacobian at a, applied to h." "Three by two, times two, gives three."
#
# **Predict first:** the remainder is `(h₁², h₁h₂, 0)`. For `h = (1/100, −1/50)`, write its three components.

# %%
big_h = (Fraction(1, 100), Fraction(-1, 50))   # <- edit me: the change h
radii = (0.5, 0.1)                             # <- edit me: two radii for the picture


def mapping(xv, yv):
    return (xv * xv + yv, xv * yv, xv - 2 * yv)


Jrows = [[4, 1], [3, 2], [1, -2]]
base_out = mapping(Fraction(2), Fraction(3))
changed = mapping(2 + big_h[0], 3 + big_h[1])
actual = [new - old for new, old in zip(changed, base_out)]
linear = [row[0] * big_h[0] + row[1] * big_h[1] for row in Jrows]
print("linear   :", [str(v) for v in linear])
print("actual   :", [str(v) for v in actual])
print("remainder:", [str(p - q) for p, q in zip(actual, linear)])
show(f045._circle_to_ellipse, radii=radii)

# %% [markdown]
# **What to notice.** The remainder is `(1/10000, −1/5000, 0)`, exactly `(h₁², h₁h₂, 0)`. In the picture the linear model sends the circle to an ellipse; the true map bends it. With the smaller radius the two curves nearly coincide. Try `radii = (1.0, 0.02)`.

# %% [markdown]
# ## Step 8: the gradient and the slope in every direction
#
# The cell computes the gradient of `q(x, y) = (x − 1)² + 2(y + 2)²` at a point, then the slope along unit directions every 45 degrees, both from a central difference and from the dot product with the gradient. Then it draws the contour picture.
#
# **Say it aloud:** "the directional derivative along v equals the gradient dotted with v." "If a differentiable contour curve with a nonzero tangent passes through the point, the nonzero gradient is perpendicular to that tangent."
#
# **Predict first:** at `(3, −1)` the gradient is `(4, 4)`. In which direction (in degrees) is the slope largest, and how large is it? In which two directions is it zero?

# %%
g_point = (3.0, -1.0)   # <- edit me: the point


def q(xv, yv):
    return (xv - 1) ** 2 + 2 * (yv + 2) ** 2


grad = (2 * (g_point[0] - 1), 4 * (g_point[1] + 2))
print("gradient:", grad, " length:", round(math.hypot(*grad), 4))
tstep = 1e-6
for degrees in range(0, 360, 45):
    theta = math.radians(degrees)
    v = (math.cos(theta), math.sin(theta))
    by_difference = (q(g_point[0] + tstep * v[0], g_point[1] + tstep * v[1])
                     - q(g_point[0] - tstep * v[0], g_point[1] - tstep * v[1])) / (2 * tstep)
    by_dot = grad[0] * v[0] + grad[1] * v[1]
    print(f"{degrees:4d} degrees: by difference {by_difference:8.4f}   gradient . v {by_dot:8.4f}")
show(f045._gradient_contours, point=g_point)

# %% [markdown]
# **What to notice.** The two columns agree. The largest slope is at 45 degrees and equals the gradient's length, `5.6569`. It is zero at 135 and 315 degrees, the directions tangent to the contour at the point. Move the point to `(1.0, 0.0)`: the gradient becomes `(0, 8)`, straight up, and the picture's arrow still crosses the contour at a right angle.

# %% [markdown]
# ## Step 9: a plot you can change: slope against direction for any gradient
#
# The cell plots `∇f · v` against the angle of the unit direction `v`, for a gradient you type in, together with the non-linear slope curve of `x³/(x² + y²)` at the origin for contrast.
#
# **Say it aloud:** "for a differentiable function, slope against direction is one cosine wave."
#
# **Predict first:** for the gradient `(3, −4)`, what is the height of the highest point of the wave?

# %%
my_gradient = (3.0, -4.0)   # <- edit me: any two numbers

angles = np.linspace(0, 360, 361)
rad = np.radians(angles)
wave = my_gradient[0] * np.cos(rad) + my_gradient[1] * np.sin(rad)
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(angles, wave, "-", color="#0072B2", linewidth=2.5, label=f"gradient {my_gradient} dotted with the unit direction")
ax.plot(angles, np.cos(rad) ** 3, "--", color="#D55E00", linewidth=2,
        label="x³/(x²+y²) at the origin: not a cosine wave")
ax.axhline(math.hypot(*my_gradient), color="#777777", linestyle=":", label="length of the gradient")
ax.set_xticks(range(0, 361, 45))
ax.set_xlabel("direction angle in degrees")
ax.set_ylabel("slope in that direction")
ax.set_title("Slope against direction: one vector fixes the whole curve")
ax.grid(alpha=0.3)
ax.legend(fontsize=8, loc="lower left")
plt.show()
print("largest slope:", round(float(wave.max()), 4), " at", int(angles[wave.argmax()]), "degrees")

# %% [markdown]
# **What to notice.** The wave's highest point equals the gradient's length: 5 for `(3, −4)`. It is reached where the direction points along the gradient (about 307 degrees). The dashed curve is flat near 90 and 270 degrees and is not a cosine wave; no single vector produces it, which is another way to see that the function has no total derivative at the origin.

# %% [markdown]
# ## Step 10: steepest descent is a statement about small steps
#
# The cell steps from `(3, −1)` against the gradient with several step sizes and prints the new value beside the first-order prediction.
#
# **Say it aloud:** "the gradient gives a direction and a slope; it does not give a safe step length."
#
# **Predict first:** by hand, the value after a step of size `s` is `6 − 32s + 48s²`. For which `s` is the value back at 6?

# %%
step_sizes = [Fraction(1, 100), Fraction(1, 10), Fraction(1, 3), Fraction(2, 3), Fraction(1)]   # <- edit me

start = q(Fraction(3), Fraction(-1))
gr = (Fraction(4), Fraction(4))
for s in step_sizes:
    value = q(3 - s * gr[0], -1 - s * gr[1])
    predicted = start - s * (gr[0] ** 2 + gr[1] ** 2)
    print(f"s = {str(s):6s} value {str(value):10s} first-order prediction {str(predicted):8s} decreased: {value < start}")

# %% [markdown]
# **What to notice.** At `s = 2/3` the value is 6 again, and beyond it the step increases the function. The first-order prediction keeps falling and even goes negative, which a sum of squares cannot do.

# %% [markdown]
# ## Step 11: units change the steepest direction
#
# The cell rescales the first input by a factor (100 turns metres into centimetres), computes the gradient in the new coordinates, checks that the predicted change for one physical move is the same, and draws both steepest-descent directions.
#
# **Say it aloud:** "the derivative per centimetre is one hundredth of the derivative per metre; the prediction is unchanged; the steepest direction is not."
#
# **Predict first:** with a factor of 2 in place of 100, what is the gradient in the new coordinates at the same physical point?

# %%
factor = 100.0   # <- edit me: new unit count per old unit (100 = centimetres per metre)

grad_m = (4.0, 4.0)
grad_new = (grad_m[0] / factor, grad_m[1])
move_m = 0.02
print("gradient, original coordinates:", grad_m)
print("gradient, rescaled coordinates:", grad_new)
print("predicted change, original:", round(grad_m[0] * move_m, 6))
print("predicted change, rescaled:", round(grad_new[0] * move_m * factor, 6))
back = (-grad_new[0] / factor, -grad_new[1])
print("steepest descent angle, original:", round(math.degrees(math.atan2(-grad_m[1], -grad_m[0])), 2))
print("steepest descent angle, rescaled, drawn in the original plane:", round(math.degrees(math.atan2(back[1], back[0])), 2))
show(f045._units_change_direction, factor=factor)

# %% [markdown]
# **What to notice.** The predictions agree (`0.08`). The directions do not: `−135` degrees against about `−90` degrees. With `factor = 2.0` the gradient is `(2, 4)` and the two arrows are closer but still different.

# %% [markdown]
# ## Step 12: the investigation: is a smaller step always better?
#
# The cell computes a partial derivative of `exp(x)·sin(y) + x²y` at `(1, 2)` with a one-sided and a central difference, for steps from `1e-1` to `1e-12`, and plots both errors.
#
# **Say it aloud:** "truncation error falls as the step shrinks; rounding error grows as the step shrinks."
#
# **Predict first:** near which step is the central difference most accurate: `1e-2`, `1e-5` or `1e-10`?

# %%
exponents = range(1, 13)   # <- edit me: which powers of ten to try


def smooth(xv, yv):
    return math.exp(xv) * math.sin(yv) + xv * xv * yv


exact = math.exp(1.0) * math.sin(2.0) + 2 * 1.0 * 2.0
sizes, one_sided_errors, central_errors = [], [], []
for k in exponents:
    t = 10.0 ** (-k)
    one_sided = (smooth(1.0 + t, 2.0) - smooth(1.0, 2.0)) / t
    central = (smooth(1.0 + t, 2.0) - smooth(1.0 - t, 2.0)) / (2 * t)
    sizes.append(t)
    one_sided_errors.append(abs(one_sided - exact))
    central_errors.append(abs(central - exact))
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.loglog(sizes, one_sided_errors, "o-", color="#0072B2", label="one-sided difference")
ax.loglog(sizes, central_errors, "s--", color="#D55E00", label="central difference")
ax.set_xlabel("step t")
ax.set_ylabel("absolute error of the estimated partial derivative")
ax.set_title("Finite-difference error: falls with the step, then rounding takes over")
ax.grid(which="both", alpha=0.3)
ax.legend()
plt.show()
print("best one-sided step:", sizes[int(np.argmin(one_sided_errors))])
print("best central step:  ", sizes[int(np.argmin(central_errors))])

# %% [markdown]
# **What to notice.** Reading from right to left (large steps first), the one-sided error falls with slope 1 and the central error with slope 2. Then both turn upward: rounding. The central difference is best near `1e-5` and reaches a much smaller error. That is why the main tutorial's gradient checks use a central difference with a step of `1e-5` in 64-bit floats.

# %% [markdown]
# ## Try it 1
#
# For `f(x, y) = x³y² − 2x`, compute the gradient at `(1, −1)` by hand, then confirm it with exact difference quotients.

# %%
def t1(xv, yv):
    return xv ** 3 * yv ** 2 - 2 * xv


tt = Fraction(1, 10 ** 6)
qx = (t1(1 + tt, Fraction(-1)) - t1(Fraction(1), Fraction(-1))) / tt
qy = (t1(Fraction(1), -1 + tt) - t1(Fraction(1), Fraction(-1))) / tt
print("quotient in x:", float(qx), "  quotient in y:", float(qy))
assert abs(qx - 1) < Fraction(1, 1000) and abs(qy + 2) < Fraction(1, 1000)

# %% [markdown]
# **Worked answer.** `∂f/∂x = 3x²y² − 2`, which is `3 − 2 = 1` at `(1, −1)`. `∂f/∂y = 2x³y`, which is `−2`. The x-quotient exceeds 1 by `3t+t²`, about three millionths for this `t`. The y-quotient exceeds −2 by `t`, exactly one millionth. Both converge to the derivatives as `t` shrinks.

# %% [markdown]
# ## Try it 2
#
# For `G(x, y) = (xy², x + y, x²)`, find the Jacobian at `(1, 2)` and predict `G(1.1, 1.9) − G(1, 2)`. Compare with the true change.

# %%
def G(v):
    xv, yv = v
    return np.array([xv * yv * yv, xv + yv, xv * xv])


JG = np.array([[4.0, 4.0], [1.0, 1.0], [2.0, 0.0]])
hG = np.array([0.1, -0.1])
print("numerical Jacobian:")
print(np.round(numerical_jacobian(G, [1.0, 2.0]), 6))
print("prediction:", JG @ hG)
print("true change:", np.round(G(np.array([1.1, 1.9])) - G(np.array([1.0, 2.0])), 6))
assert np.allclose(numerical_jacobian(G, [1.0, 2.0]), JG, atol=1e-6)

# %% [markdown]
# **Worked answer.** Rows: `[y², 2xy] = [4, 4]`, `[1, 1]`, `[2x, 0] = [2, 0]`. Prediction `(0, 0, 0.2)`. True change `(−0.029, 0, 0.21)`. The first output's first-order change is zero because `h` is tangent to its contour at `(1, 2)`; the straight step leaves the curved contour, and what is left is the remainder.

# %% [markdown]
# ## Try it 3
#
# Show with numbers that `k(x, y) = sqrt(|xy|)` has both partial derivatives equal to 0 at the origin and still has no total derivative there: compute `|r(h)|/‖h‖` along the diagonal for shrinking `h`, using the only candidate matrix `[0 0]`.

# %%
def kfun(xv, yv):
    return math.sqrt(abs(xv * yv))


for kk in (1, 3, 6):
    tt = 10.0 ** (-kk)
    partial_x = (kfun(tt, 0.0) - kfun(0.0, 0.0)) / tt
    ratio = abs(kfun(tt, tt) - 0.0) / math.hypot(tt, tt)
    print(f"t = {tt:g}: quotient along x {partial_x}, ratio along the diagonal {ratio:.4f}")
assert abs(abs(kfun(1e-6, 1e-6)) / math.hypot(1e-6, 1e-6) - 1 / math.sqrt(2)) < 1e-9

# %% [markdown]
# **Worked answer.** Along the axes the function is 0, so both partial derivatives are 0. Along the diagonal `k(t, t) = t` and `‖h‖ = t·sqrt(2)`, so the ratio is `1/sqrt(2) ≈ 0.7071` at every size. It does not tend to 0, so the function is not differentiable at the origin.

# %% [markdown]
# ## Try it 4
#
# For `q(x, y) = (x − 1)² + 2(y + 2)²` at `(0, 0)`: find the gradient, the unit direction of steepest descent, the slope in that direction, and a unit direction of zero slope.

# %%
g0 = (2 * (0 - 1), 4 * (0 + 2))
n0 = math.hypot(*g0)
descent = (-g0[0] / n0, -g0[1] / n0)
along = (-g0[1] / n0, g0[0] / n0)
print("gradient:", g0, " length:", round(n0, 4))
print("steepest descent direction:", tuple(round(c, 4) for c in descent), " slope:", round(g0[0] * descent[0] + g0[1] * descent[1], 4))
print("zero-slope direction:", tuple(round(c, 4) for c in along), " slope:", round(g0[0] * along[0] + g0[1] * along[1], 4))
assert abs(g0[0] * along[0] + g0[1] * along[1]) < 1e-12

# %% [markdown]
# **Worked answer.** The gradient is `(−2, 8)` with length `sqrt(68) ≈ 8.2462`. Steepest descent is `(2, −8)/sqrt(68) ≈ (0.2425, −0.9701)` with slope `−8.2462`. A zero-slope direction is the gradient turned by a right angle: `(−8, −2)/sqrt(68)`.

# %% [markdown]
# ## Try it 5
#
# A linear model `ŷ = w₁x₁ + w₂x₂` has training inputs `(1, 2)` and `(3, 1)` with targets 1 and 2. The residual of an example is prediction minus target, `r_i = ŷ_i − y_i`. The loss is half the sum of squared errors, `½(r₁² + r₂²)`. Compute the gradient at `w = (1, 1)` with the formula `Xᵀr` and check it by central differences.

# %%
X = np.array([[1.0, 2.0], [3.0, 1.0]])
targets = np.array([1.0, 2.0])


def loss(w):
    r = X @ w - targets
    return 0.5 * (r @ r)


w0 = np.array([1.0, 1.0])
grad_formula = X.T @ (X @ w0 - targets)
grad_numeric = numerical_jacobian(lambda w: np.array([loss(w)]), w0)[0]
print("formula:", grad_formula, "  central differences:", np.round(grad_numeric, 6))
assert np.allclose(grad_formula, grad_numeric, atol=1e-6)

# %% [markdown]
# **Worked answer.** The residuals are `(2, 2)`. The Jacobian of the residuals with respect to the weights is `X` (examples by weights). The gradient of the loss is `Xᵀr = (1·2 + 3·2, 2·2 + 1·2) = (8, 6)`. The loss is one output, so its numerical Jacobian is one row, and that row is the gradient.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/05_calculus/045_multivariable_derivatives_and_jacobians.md) and work its "More practice, fully worked" section on paper. Then continue to lesson 046, where these Jacobians are multiplied together.
