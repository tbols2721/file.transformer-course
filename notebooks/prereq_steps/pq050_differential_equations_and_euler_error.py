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
# # Prereq 050 workbench: differential equations and Euler error
#
# Companion to [lesson 050](../../prereq/lessons/05_calculus/050_differential_equations_and_euler_error.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the rate and initial value of the first law, the starting values of the logistic solutions, the number of Picard iterations, the number of Euler steps, the products `a·Δ` in the stability panels, the learning rates of gradient descent, and the equation and method of the convergence plot. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic, `math` has the exponential, `numpy` is the array library and `sympy` does exact integrals. The lesson's figures are drawn by `code/prereq_steps/figures/f050.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers. It also defines `euler`, the function of the lesson's coding problem.
#
# **Say it aloud:** "state becomes state plus step times rate" for the line inside `euler`.
#
# **Predict first:** `euler` with `count` steps returns how many times and how many states?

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

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f050.py"
spec = importlib.util.spec_from_file_location("f050", script)
f050 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f050)

TMP = Path(tempfile.mkdtemp(prefix="pq050_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


def euler(rate, t0, y0, final_time, count):
    """Explicit Euler for y' = rate(t, y), y(t0) = y0, with `count` equal steps."""
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"count must be a positive integer, got {count!r}")
    step = (final_time - t0) / count
    times = [t0 + n * step for n in range(count + 1)]
    states = [y0]
    for n in range(count):
        states.append(states[n] + step * rate(times[n], states[n]))
    return times, states


times, states = euler(lambda t, y: -y, 0.0, 1.0, 1.0, 4)
print("figure functions:", sorted(name for name in dir(f050) if name.startswith("_") and not name.startswith("__")))
print("euler with 4 steps returns", len(times), "times and", len(states), "states")

# %% [markdown]
# **What to notice.** Eight figure functions, one per figure of the lesson. Four steps give five times and five states: the start plus one per step.

# %% [markdown]
# ## Step 1: a law and an initial condition
#
# The cell takes the law `y′ = a·y` with the initial condition `y(t0) = y0`, evaluates the solution `y0·exp(a(t − t0))`, and compares a measured derivative with `a·y` at four times. It then evaluates the product `exp(−a(t − t0))·y(t)` from the uniqueness proof.
#
# **Say it aloud:** "y prime of t equals a times y of t, and y of t zero equals y zero."
#
# **Predict first:** with `a = −3`, `t0 = 2`, `y0 = 5`, what is `y′(2)`? What is the product at every time?

# %%
a = -3.0   # <- edit me: the rate
t0 = 2.0   # <- edit me: the starting time
y0 = 5.0   # <- edit me: the starting value


def y(t):
    return y0 * math.exp(a * (t - t0))


small = 1e-6
print("    t        y(t)     y' measured        a*y")
for t in (t0, t0 + 0.25, t0 + 0.5, t0 + 1.0):
    measured = (y(t + small) - y(t - small)) / (2 * small)
    print(f"{t:6.2f}  {y(t):10.6f}  {measured:12.6f}  {a * y(t):12.6f}")
    assert abs(measured - a * y(t)) < 1e-4 * max(1.0, abs(a * y(t)))
print("product:", [round(math.exp(-a * (t - t0)) * y(t), 9) for t in (t0, t0 + 0.25, t0 + 0.5, t0 + 1.0)])

# %% [markdown]
# **What to notice.** The last two columns agree at every time: the function satisfies the law. `y′(2) = a·y0 = −15`. The product is `y0` at every time, which is the fact the uniqueness proof rests on. Change `y0` and run again: the law is the same and the solution is a different curve.

# %% [markdown]
# ## Step 2: the direction field
#
# The cell draws the lesson's first figure with your rate and starting value: a slope mark at each point, several solutions, and the one picked by the initial condition `y(0) = y0`.
#
# **Say it aloud:** "the law gives a slope at every point; a solution is a curve that follows the slopes."
#
# **Predict first:** with a positive rate `a = 0.5`, do the curves approach `y = 0` or leave it?

# %%
show(f050._direction_field, a=-0.5, y0=2.0)   # <- edit me: try a=0.5, or y0=-1.0

# %% [markdown]
# **What to notice.** With `a = −0.5` every curve falls toward zero and the marks flatten there. With a positive rate the marks tilt away from zero and the curves leave it. In both cases the marks do not depend on t.

# %% [markdown]
# ## Step 3: the logistic equation and a blow-up
#
# The cell draws solutions of `y′ = y(1 − y)` from the starting values you list, and beside them the solution `1/(1 − t)` of `y′ = y²`. It also checks the solution formula from `y(0) = 1/4` against the law.
#
# **Say it aloud:** "y prime equals y times one minus y; the equilibria are zero and one."
#
# **Predict first:** can a solution that starts at 0.05 ever exceed 1?

# %%
starts = (0.05, 0.25, 0.5, 0.9)   # <- edit me: starting values strictly between 0 and 1
show(f050._logistic_and_blowup, starts=starts)


def logistic(t, start=0.25):
    return 1 / (1 + (1 - start) / start * math.exp(-t))


for t in (0.0, 1.0, 5.0):
    measured = (logistic(t + small) - logistic(t - small)) / (2 * small)
    print(f"t = {t}: y = {logistic(t):.6f}  y' measured = {measured:.6f}  y(1 - y) = {logistic(t) * (1 - logistic(t)):.6f}")
    assert abs(measured - logistic(t) * (1 - logistic(t))) < 1e-6

# %% [markdown]
# **What to notice.** Every solution rises toward 1 and stays below it. The measured derivative equals `y(1 − y)` at each time. In the right panel the solution of `y′ = y²` leaves every bound before `t = 1`.

# %% [markdown]
# ## Step 4: Picard iteration
#
# The cell applies the integral operator `T` to the constant function 1 for the law `y′ = −y`, `y(0) = 1`, the number of times you choose, with exact integrals. Then it draws the iterates and their distance to the exact solution.
#
# **Say it aloud:** "u becomes y zero plus the integral from zero to t of F of s and u of s."
#
# **Predict first:** what is `u_2`? What familiar polynomial family do the iterates belong to?

# %%
iterations = 4   # <- edit me: how many times to apply T

t_sym, s_sym = sp.symbols("t s")
u = sp.Integer(1)
for n in range(1, iterations + 1):
    u = 1 + sp.integrate(-u.subs(t_sym, s_sym), (s_sym, 0, t_sym))
    print(f"u_{n} =", sp.expand(u))
taylor = sp.series(sp.exp(-t_sym), t_sym, 0, iterations + 1).removeO()
print("equals the Taylor polynomial of exp(-t):", sp.expand(u - taylor) == 0)
show(f050._picard_iterates, count=iterations, radius=0.5)

# %% [markdown]
# **What to notice.** `u_2 = 1 − t + t²/2`. Each iterate is the Taylor polynomial of `exp(−t)` with one more term. In the right panel the measured distance is below the proved bound at every n and falls faster than the bound. Each iterate is a whole function on the interval, not a state at a later time.

# %% [markdown]
# ## Step 5: one initial condition, many solutions
#
# The cell draws solutions of `y′ = 2√|y|`, `y(0) = 0` that wait at zero for the times you list and then rise, and checks one of them against the law.
#
# **Say it aloud:** "y prime equals two times the square root of the absolute value of y."
#
# **Predict first:** the path that waits until `t = 1`: what is its value at `t = 3`?

# %%
delays = (0.0, 1.0, 2.0, 3.0)   # <- edit me: waiting times, each at least 0
show(f050._nonunique, delays=delays)


def waits(c):
    return lambda t: 0.0 if t <= c else (t - c) ** 2


path = waits(1.0)
worst = max(abs((path(t + small) - path(t - small)) / (2 * small) - 2 * math.sqrt(abs(path(t)))) for t in np.linspace(0, 4, 41))
print("value at t = 3:", path(3.0), "  law satisfied at 41 times:", worst < 1e-5)

# %% [markdown]
# **What to notice.** The value is `(3 − 1)² = 4`, and the path satisfies the law, as does every other path in the picture. All start at the same point. The rate `2√|y|` is continuous but not Lipschitz at zero, so the uniqueness theorem makes no promise here.

# %% [markdown]
# ## Step 6: Euler's method beside the exact solution
#
# The cell runs Euler's method for `y′ = −y`, `y(0) = 1` up to `t = 1` with the number of steps you choose, in exact fractions, prints each step beside the exact value, and draws the lesson's figure.
#
# **Say it aloud:** "capital Y n plus one equals capital Y n plus delta times F of t n and capital Y n."
#
# **Predict first:** with 4 steps, what are `Y_1` and `Y_4` as fractions? Is Euler above or below the exact curve?

# %%
count = 4   # <- edit me: number of steps up to t = 1

step = Fraction(1, count)
state = Fraction(1)
print(" n    t_n      Y_n          exact      error")
for n in range(count + 1):
    exact = math.exp(-float(n * step))
    print(f"{n:2d}  {str(n * step):>5}  {str(state):>10}  {exact:10.6f}  {float(state) - exact:10.6f}")
    state = state + step * (-state)
show(f050._euler_steps, count=count, final_time=1.0)

# %% [markdown]
# **What to notice.** With 4 steps the states are 1, 3/4, 9/16, 27/64, 81/256: each step multiplies by `1 − 1/4`. Euler is below the exact curve and the gap grows with each step, because the straight tangent segment cannot follow the bend of the curve. With 8 steps the final error is about half as large.

# %% [markdown]
# ## Step 7: halve the step, watch the error
#
# The cell measures the error at `t = 1` for step counts 1, 2, 4, …, and prints the ratio of each error to the one before. Then it draws the lesson's log–log figure.
#
# **Say it aloud:** "first order bounds the error by a constant times the step; with a nonzero leading term, halving a small step approximately halves the error."
#
# **Predict first:** what number does the ratio column approach? What is the slope of the error line on log–log axes?

# %%
max_power = 10   # <- edit me: the largest count is 2 to this power

previous = None
for k in range(max_power + 1):
    n_steps = 2**k
    error = abs(euler(lambda t, y: -y, 0.0, 1.0, 1.0, n_steps)[1][-1] - math.exp(-1.0))
    ratio = "   -  " if previous is None else f"{error / previous:.4f}"
    print(f"N = {n_steps:5d}  step = {1 / n_steps:.6f}  error = {error:.6f}  ratio = {ratio}")
    previous = error
show(f050._error_loglog, max_power=max_power)

# %% [markdown]
# **What to notice.** The ratio approaches 0.5; the first ratios, 0.3204 and 0.4367, come from correct coarse-step calculations. On the plot the global-error slope approaches one, and the curve becomes nearly parallel to its bound from below. The one-step-defect slope approaches two. These limiting slopes reflect nonzero leading error terms in this example. An upper bound alone also permits smaller errors, even zero. One power of the step is lost in the global bound because reaching a fixed time takes a number of steps proportional to one over the step.

# %% [markdown]
# ## Step 8: a convergence plot you can change
#
# The cell measures the order of a method on an equation, both of which you can change. Two methods are offered. `"euler"` is the lesson's method. `"midpoint"` is the method briefly illustrated in the lesson's nonuniqueness discussion: it takes half an Euler step to estimate the state in the middle of the step, evaluates the rate there, and uses that rate for the whole step.
#
# **Say it aloud:** "fit log error against log step only when the errors are finite and positive; its slope estimates the leading power over the chosen step range."
#
# **Predict first:** for this equation Euler's slope approaches one. The midpoint method uses a better rate for the step. Will its slope be larger or smaller? What happens to the estimate if the method solves your chosen equation exactly?

# %%
method = "euler"                     # <- edit me: "euler" or "midpoint"
rate = lambda t, y: t - y            # <- edit me: the rate law F(t, y)
exact_solution = lambda t: t - 1 + 2 * math.exp(-t)   # <- edit me: its exact solution
start_value, final_time = 1.0, 2.0   # <- edit me: must match exact_solution(0)


def solve(method, count):
    step = final_time / count
    state = start_value
    for n in range(count):
        t = n * step
        if method == "euler":
            state = state + step * rate(t, state)
        elif method == "midpoint":
            middle = state + 0.5 * step * rate(t, state)
            state = state + step * rate(t + 0.5 * step, middle)
        else:
            raise ValueError(f"unknown method {method!r}")
    return state


counts = [2**k for k in range(2, 11)]
steps_used = [final_time / c for c in counts]
errors = [abs(solve(method, c) - exact_solution(final_time)) for c in counts]
if not all(math.isfinite(error) and error > 0 for error in errors):
    print("Observed order is undefined: the fit requires finite, positive errors at every step size.")
else:
    slope = np.polyfit(np.log(steps_used), np.log(errors), 1)[0]
    print(f"method = {method}: fitted slope = {slope:.2f}")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.loglog(steps_used, errors, marker="o", label=f"{method}: error at t = {final_time:g}")
    ax.loglog(steps_used, [errors[0] * (s / steps_used[0]) for s in steps_used], linestyle=":", color="gray", label="slope 1 for reference")
    ax.loglog(steps_used, [errors[0] * (s / steps_used[0]) ** 2 for s in steps_used], linestyle="--", color="gray", label="slope 2 for reference")
    ax.set_xlabel("step size (log scale)")
    ax.set_ylabel("error at the final time (log scale)")
    ax.set_title(f"Observed order of the {method} method: slope {slope:.2f}")
    ax.legend()
    plt.show()

# %% [markdown]
# **What to notice.** With `"euler"` the points approach the slope-one reference line at small steps. Change `method` to `"midpoint"`: its slope approaches two, so halving a sufficiently small step approximately quarters the error here. If any error is zero or nonfinite, the cell prints that the estimate is undefined and skips the logarithms. For example, try `rate = lambda t, y: 1.0`, `exact_solution = lambda t: t`, `start_value = 0.0` and `final_time = 1.0`: Euler's errors are zero. For positive errors, a fitted slope still needs a suitable step range, an accurate reference and rounding small relative to the measured error.

# %% [markdown]
# ## Step 9: a step that is too large
#
# The cell prints Euler's values for `y′ = −y` from 1 for each product `a·Δ` you list, with the multiplier `1 − a·Δ`, and draws the lesson's four-panel figure.
#
# **Say it aloud:** "every Euler step multiplies the state by one minus a times delta."
#
# **Predict first:** for which products do the values decay? What happens at exactly 2?

# %%
products = (0.5, 1.5, 2.0, 2.5)   # <- edit me: four values of a times step

for product in products:
    multiplier = 1 - Fraction(product)
    values = [str(multiplier**n) for n in range(6)]
    verdict = "decays" if abs(multiplier) < 1 else ("does not decay" if abs(multiplier) == 1 else "grows")
    print(f"a*step = {product}: multiplier {multiplier}, {verdict}: {values}")
show(f050._instability, products=products, count=8)

# %% [markdown]
# **What to notice.** The values decay exactly when the product is between 0 and 2. At 1.5 they decay with a sign flip at every step; at 2 they bounce between 1 and −1; at 2.5 they grow. The exact solution decays in every panel. The differential equation is stable; the method with that step is not.

# %% [markdown]
# ## Step 10: gradient descent is Euler's method on gradient flow
#
# The cell runs gradient descent on `f(x, y) = (x² + 10y²)/2` from `(1, 1)` with the learning rates you list, counts the steps at which f rose, and draws the iterates on the contour lines beside the exact gradient-flow path.
#
# **Say it aloud:** "x n plus one equals x n minus alpha times the gradient at x n: an Euler step of size alpha on x prime equals minus the gradient."
#
# **Predict first:** the curvatures are 1 and 10. What open interval of positive learning rates makes both coordinate errors decay? What happens at its upper threshold?

# %%
alphas = (0.02, 0.15, 0.19)   # <- edit me: three learning rates; try 0.21 as the last

curvatures = np.array([1.0, 10.0])
for alpha in alphas:
    point = np.array([1.0, 1.0])
    values = [0.5 * float(curvatures @ (point * point))]
    for _ in range(25):
        point = point - alpha * curvatures * point
        values.append(0.5 * float(curvatures @ (point * point)))
    rose = sum(later > earlier for earlier, later in zip(values, values[1:]))
    print(f"alpha = {alpha}: multipliers {np.round(1 - alpha * curvatures, 2)}  f after 25 steps = {values[-1]:.3e}  steps where f rose: {rose}")
show(f050._gradient_flow, alphas=alphas, steps=25)

# %% [markdown]
# **What to notice.** The interval is `0 < α < 2/10 = 0.2`, with the upper threshold excluded. At exactly 0.2, a nonzero steep-coordinate error alternates without decaying. There is no largest admissible rate. At the positive rates shown below the threshold, f falls at every step. The smallest rate follows the black flow path closely; the rates near the threshold zigzag across the valley because the steep multiplier is close to −1. With 0.21 that multiplier is −1.1 and f rises at every step. Continuous decrease alone does not guarantee decrease for a finite step.

# %% [markdown]
# ## Try it 1
#
# Apply Euler's method by hand to `y′ = 2y`, `y(0) = 3` with step 1/2 for three steps. Then run the cell.

# %%
state1 = Fraction(3)
history1 = [state1]
for _ in range(3):
    state1 = state1 + Fraction(1, 2) * (2 * state1)
    history1.append(state1)
print([str(v) for v in history1], "  exact at t = 3/2:", round(3 * math.exp(3), 3))
assert history1 == [3, 6, 12, 24]

# %% [markdown]
# **Worked answer.** Each step adds `(1/2)(2Y) = Y`, so the state doubles: 3, 6, 12, 24. The exact value `3e³` is about 60.257. Euler undershoots because it uses the rate at the start of each step while the rate keeps growing during the step.

# %% [markdown]
# ## Try it 2
#
# For `y′ = −8y` from a nonzero start, find the open interval of positive steps for which Euler's values decay. Give the multiplier at steps 1/8, 1/5, 1/4 and 3/10.

# %%
for step2 in (Fraction(1, 8), Fraction(1, 5), Fraction(1, 4), Fraction(3, 10)):
    multiplier2 = 1 - 8 * step2
    print(f"step {step2}: multiplier {multiplier2}, decays: {abs(multiplier2) < 1}")
assert 1 - 8 * Fraction(1, 4) == -1

# %% [markdown]
# **Worked answer.** The multiplier is `1 − 8Δ`. Decay from a nonzero start needs `0 < 8Δ < 2`, so `0 < Δ < 1/4`. The upper threshold is excluded; there is no largest admissible step. The multipliers are 0, −3/5, −1 and −7/5: decay to zero in one step, oscillating decay, no decay, growth.

# %% [markdown]
# ## Try it 3
#
# A report compares 4 steps of size 1/2 with 4 steps of size 1/4 for `y′ = −y`, `y(0) = 1` and finds the error ratio 0.71. Repair the comparison.

# %%
error_half = abs(euler(lambda t, y: -y, 0.0, 1.0, 2.0, 4)[1][-1] - math.exp(-2))
error_quarter_wrong = abs(euler(lambda t, y: -y, 0.0, 1.0, 1.0, 4)[1][-1] - math.exp(-1))
error_quarter = abs(euler(lambda t, y: -y, 0.0, 1.0, 2.0, 8)[1][-1] - math.exp(-2))
print(f"different final times: ratio {error_quarter_wrong / error_half:.2f}")
print(f"same final time t = 2: errors {error_half:.4f} and {error_quarter:.4f}, ratio {error_quarter / error_half:.2f}")
assert 0.4 < error_quarter / error_half < 0.6

# %% [markdown]
# **Worked answer.** Four steps of 1/2 end at `t = 2`; four steps of 1/4 end at `t = 1`. The errors were measured at different times. At the same final time 2, step 1/4 needs 8 steps, the errors are about 0.0728 and 0.0352, and the ratio is about 0.48: consistent with a leading first-order error, but one pair does not establish its limiting order.

# %% [markdown]
# ## Try it 4
#
# Compute the first three Picard iterates for `y′ = y`, `y(0) = 1`, starting from the constant function 1.

# %%
u4 = sp.Integer(1)
for n in range(1, 4):
    u4 = 1 + sp.integrate(u4.subs(t_sym, s_sym), (s_sym, 0, t_sym))
    print(f"u_{n} =", sp.expand(u4))
assert sp.expand(u4 - (1 + t_sym + t_sym**2 / 2 + t_sym**3 / 6)) == 0

# %% [markdown]
# **Worked answer.** `u_1 = 1 + ∫1 ds = 1 + t`. `u_2 = 1 + ∫(1 + s) ds = 1 + t + t²/2`. `u_3 = 1 + t + t²/2 + t³/6`. They are the Taylor polynomials of `exp(t)`, the exact solution.

# %% [markdown]
# ## Try it 5
#
# Gradient descent on `f(x, y) = (4x² + 25y²)/2`. Predict the excluded upper learning-rate threshold for convergence from every start, then test a rate at 0.9 and at 1.1 times it.

# %%
curvatures5 = np.array([4.0, 25.0])
limit5 = 2 / curvatures5.max()
results5 = []
for factor in (0.9, 1.1):
    point5 = np.array([1.0, 1.0])
    for _ in range(100):
        point5 = point5 - factor * limit5 * curvatures5 * point5
    results5.append(0.5 * float(curvatures5 @ (point5 * point5)))
    print(f"learning rate {factor} * {limit5} = {factor * limit5:.3f}: f after 100 steps = {results5[-1]:.1e}")
assert results5[0] < 1e-6 < 1e6 < results5[1]

# %% [markdown]
# **Worked answer.** Gradient flow is `x′ = −4x`, `y′ = −25y`. Euler's multipliers are `1 − 4α` and `1 − 25α`. Both have size below 1 when `0 < α < 2/25 = 0.08`. At the excluded threshold the steep multiplier is −1, so a nonzero error there does not decay. At 0.9 of the threshold it is −0.8 and f falls to nearly zero; at 1.1 it is −1.2 and f grows without bound.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/05_calculus/050_differential_equations_and_euler_error.md) and work its "More practice, fully worked" section on paper.
