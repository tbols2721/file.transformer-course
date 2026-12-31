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
# # Notebook 0m-3A: From a change to a gradient, step by step
#
# Companion to [Math 3A: From a change to a gradient](../tutorial/00_math_foundations_3a_change_to_gradient.md).
# The lesson's checks live in `code/math/change_to_gradient.py`: a dictionary `EXAMPLES` (one small exact-arithmetic program per unit B.1 to B.12) and a dictionary `SOLUTIONS` (the explained answers to each unit's changed-input exercise). This notebook imports that file (nothing is copied), runs each unit, and then rebuilds the idea with numbers you can change and plots you can look at.
#
# **What you can tinker with**
# - the old and new inputs of a straight-line rule, and the change and rate between them (plotted)
# - the starting input and the list of shrinking steps `h` for the square rule: watch the **secant** line turn into the **tangent** line
# - exact fractions versus floats when `h` gets very small
# - the corner of `|x|` and the misleading symmetric check
# - the base point of a two-input rule: a **partial derivative** with the other input held fixed (plotted as a slice)
# - a joint move `(h, k)` and the gradient's prediction of it
# - the start point and learning rate `eta` of **gradient descent** on a bowl-shaped loss: one step, then many, with the path drawn
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** about three seconds on a laptop CPU. Nothing is written to disk.
#
# **How to use each step.** Each code cell is preceded by what it does, a **Say it aloud** line, and a **Predict first** prompt: write the prediction on paper before running. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code
#
# The lesson's file has no function that returns a unit's output; its command line runs a unit with Python's `exec`. We define a tiny `run_unit(name)` that does the same and captures what is printed, so we can show the program and its output side by side.
#
# **Say it aloud:** `exec(code, {})` is "run this text as Python in a fresh, empty namespace".

# %%
import sys
sys.path.insert(0, "../code/math")     # the lesson's script lives here
sys.path.insert(0, ".")

import contextlib
import io
from fractions import Fraction as F

import numpy as np
import matplotlib.pyplot as plt
import change_to_gradient as cg
# %matplotlib inline

print("units:", list(cg.EXAMPLES))


def run_unit(name):
    """Run one of the lesson's unit programs exactly as its --unit flag does; return the printed text."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(cg.EXAMPLES[name], name, "exec"), {})
    return buf.getvalue()


def show_unit(name):
    print(f"--- unit '{name}': the program ---")
    print(cg.EXAMPLES[name])
    print("--- what it prints ---")
    print(run_unit(name), end="")


# %% [markdown]
# **What to notice.** Twelve unit names, one per lesson section B.1 to B.12. Each is a few lines of Python using exact fractions (`Fraction`, imported as `F`).

# %% [markdown]
# ## Step 1 (B.1 to B.3): old and new values, a signed change, a rate
#
# A **function** is a rule: an input goes in, one output comes out. Here the rule is `f(x) = 2x + 3`. We compare an **old** input with a **new** input. The **change** in input is new minus old; the change in output is new output minus old output. The **average rate** is output change divided by input change.
#
# **Say it aloud:** `(f(new) - f(old)) / (new - old)` is "the change in output divided by the change in input", the rate.
#
# **Predict first:** with old input 2 and new input 5, what is the output change? Is it the same as the new output?

# %%
def f(x):
    return 2 * x + 3


old, new = 2, 5                         # <- edit me (two different inputs)

d_in = new - old
d_out = f(new) - f(old)
print(f"old input {old} -> output f({old}) = 2*{old}+3 = {f(old)}")
print(f"new input {new} -> output f({new}) = 2*{new}+3 = {f(new)}")
print(f"input change  = {new} - {old} = {d_in}")
print(f"output change = {f(new)} - {f(old)} = {d_out}")
print(f"average rate  = {d_out} / {d_in} = {d_out / d_in}")

xs = np.linspace(min(old, new) - 1, max(old, new) + 1, 50)
fig, ax = plt.subplots(figsize=(5, 3.2))
ax.plot(xs, f(xs), label="f(x) = 2x + 3")
ax.plot([old, new], [f(old), f(new)], "o", color="C1")
ax.plot([old, new, new], [f(old), f(old), f(new)], "--", color="gray")
ax.text((old + new) / 2, f(old), f"input change {d_in}", va="top", ha="center", fontsize=9)
ax.text(new, (f(old) + f(new)) / 2, f"  output change {d_out}", va="center", fontsize=9)
ax.set_xlabel("x"); ax.set_ylabel("f(x)"); ax.legend(loc="upper left"); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()
print()
show_unit("values")

# %% [markdown]
# **What to notice.** The new output is not the change: the change is the difference between two outputs. Swap `old` and `new`: both changes flip sign, and the rate stays the same, because a negative divided by a negative is positive.

# %% [markdown]
# ## Step 2 (B.4): constant slope versus changing slope
#
# For a straight line, every equal input step gives the same output change, so the rate is the same everywhere. For the square `g(x) = x**2` the rate depends on *where* the interval is.
#
# **Say it aloud:** `g(x) = x**2` is "g of x equals x squared".
#
# **Predict first:** over the intervals 0 to 1, 1 to 2, 2 to 3 and 3 to 4, does the square's rate stay the same?

# %%
def g(x):
    return x ** 2


starts = [0, 1, 2, 3]                   # <- edit me (each interval is a to a+1)
for a in starts:
    line_rate = (f(a + 1) - f(a)) / 1
    sq_rate = (g(a + 1) - g(a)) / 1
    print(f"interval {a} to {a + 1}:  line rate {line_rate:>4}   square rate {sq_rate:>4}")
print()
show_unit("slope")

# %% [markdown]
# **What to notice.** The line's rate never changes. The square's rate grows as the interval moves right. So "the slope of the square" only makes sense *at a point*, and finding it needs smaller and smaller intervals around that point. That is the next step.

# %% [markdown]
# ## Step 3 (B.5): secant to tangent with a shrinking step
#
# Fix a starting input `a`. Pick a step `h` and form the **difference quotient** `(g(a + h) - g(a)) / h`: the slope of the straight line (the **secant**) through the two points `(a, g(a))` and `(a + h, g(a + h))`. Then make `h` smaller and smaller, from both sides. We use exact fractions so that no rounding gets in the way.
#
# **Say it aloud:** `(g(a + h) - g(a)) / h` is "g of a-plus-h minus g of a, all over h".
#
# **Predict first:** at `a = 3`, what number do the quotients approach as `h` shrinks?

# %%
a = 3                                   # <- edit me (the fixed starting input)
hs = [F(1), F(1, 2), F(1, 4), F(1, 8), F(1, 16), F(-1, 16), F(-1, 4)]   # <- edit me (nonzero steps)

quotients = []
for h in hs:
    q = (g(a + h) - g(a)) / h
    quotients.append(q)
    print(f"h = {str(h):>6}:  g({a}+h) = {str(g(a + h)):>8}   change = {str(g(a + h) - g(a)):>7}   quotient = {str(q):>6} = {float(q):.4f}")
print()
show_unit("nearby")

# %% [markdown]
# **What to notice.** Positive `h` gives quotients just above one number, negative `h` just below it. Expand on paper: `(a + h)**2 - a**2 = 2*a*h + h**2`, so the quotient is exactly `2*a + h` for every nonzero `h`. The cell below checks that identity for each step you chose, and the picture shows the secant lines closing in on the tangent.

# %%
print("is every quotient exactly 2*a + h ?", all(q == 2 * a + h for q, h in zip(quotients, hs)))
print(f"so as h -> 0 the quotient -> 2*a = {2 * a}: the derivative of x**2 at x = {a}")

xs = np.linspace(a - 2, a + 2, 100)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(xs, g(xs), "k", lw=2, label="g(x) = x²")
for i, h in enumerate([hh for hh in hs if hh > 0]):
    slope = float((g(a + h) - g(a)) / h)
    ax[0].plot(xs, g(a) + slope * (xs - a), lw=1, color=plt.cm.viridis(i / 5), label=f"secant h={h}, slope {slope:.3f}")
ax[0].plot(xs, g(a) + 2 * a * (xs - a), "r--", lw=1.5, label=f"tangent, slope {2 * a}")
ax[0].plot([a], [g(a)], "ro")
ax[0].set_ylim(g(a) - 3 * abs(a) - 2, g(a) + 3 * abs(a) + 4); ax[0].legend(fontsize=7); ax[0].set_title("secants approach the tangent", fontsize=10)
hfine = np.array([x for x in np.linspace(-1, 1, 201) if abs(x) > 1e-9])
ax[1].plot(hfine, ((a + hfine) ** 2 - a ** 2) / hfine, label="quotient = 2a + h")
ax[1].plot([float(h) for h in hs], [float(q) for q in quotients], "o", label="your steps")
ax[1].axhline(2 * a, color="r", ls="--", label=f"limit 2a = {2 * a}")
ax[1].set_xlabel("step h"); ax[1].set_ylabel("difference quotient"); ax[1].legend(fontsize=8)
ax[1].set_title("the quotient is a straight line in h; h = 0 itself is not allowed", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## Step 4 (B.5, boundary case): what floats do with a very small step
#
# The lesson uses exact fractions on purpose: "in floating-point code tiny additions may round back to the old input". Here is that warning in numbers. We compute the same quotient with floats for `h = 10**-1, 10**-2, ...` and compare with the exact answer `2*a + h`.
#
# **Say it aloud:** `10.0 ** -k` is "ten to the minus k", a one preceded by `k - 1` zeros after the decimal point.
#
# **Predict first:** does making `h` smaller always make the float quotient more accurate?

# %%
a_float = 3.0                           # <- edit me
print(f"the derivative (the limit) is 2*a = {2 * a_float}")
for k in range(1, 18, 2):
    h = 10.0 ** -k
    q_float = ((a_float + h) ** 2 - a_float ** 2) / h
    q_exact = 2 * F(a_float) + F(h)             # the exact quotient for this same h
    print(f"h = 1e-{k:02d}:  float quotient = {q_float:.12f}   "
          f"distance from the limit = {abs(q_float - 2 * a_float):.1e}   "
          f"rounding error vs exact quotient = {abs(float(F(q_float) - q_exact)):.1e}   "
          f"a + h == a ? {a_float + h == a_float}")

# %% [markdown]
# **What to notice.** Read the two error columns separately. The distance from the limit first shrinks as `h` shrinks (the `+ h` in `2a + h` vanishes). But the rounding error of the float calculation grows as `h` shrinks, until it dominates and the quotient moves *away* from the limit again. At the smallest step the float sum `a + h` rounds back to exactly `a` (the last column says `True`), so the change and the quotient are zero. A limit is a statement about exact numbers; a computer only ever samples finite steps with finite precision.

# %% [markdown]
# ## Step 5 (B.8): use the derivative to predict a new output
#
# Near `a`, the tangent line predicts: new output ≈ old output + slope × step, that is `g(a) + 2*a*h`. The exact new output is `g(a + h)`. Their difference is the **error** of the prediction, which for the square is exactly `h**2`.
#
# **Say it aloud:** `g(a) + 2*a*h` is "old output plus slope times step".
#
# **Predict first:** halve `h`. What happens to the error: halves, quarters, or stays the same?

# %%
a = 3                                   # <- edit me
for h in [F(1, 2), F(1, 4), F(1, 8)]:   # <- edit me
    predicted = g(a) + 2 * a * h
    actual = g(a + h)
    print(f"h = {h}: predicted {predicted} = {float(predicted):.5f}, actual {actual} = {float(actual):.5f}, error {actual - predicted} (h**2 = {h * h})")
print()
show_unit("prediction")

# %% [markdown]
# **What to notice.** Each time `h` halves the error quarters, because it is `h` squared. The prediction gets good *faster* than the step gets small: that is what makes the derivative a useful local model.

# %% [markdown]
# ## Step 6 (B.9): a corner, and a check that hides it
#
# `|x|` (absolute value) has a corner at zero. The ordinary quotient `(|0 + h| - |0|) / h` is `+1` for positive `h` and `-1` for negative `h`: the two sides disagree, so there is no derivative at zero. The **symmetric** quotient `(|h| - |-h|) / (2h)` is zero for every `h`, which looks reassuring and is misleading.
#
# **Say it aloud:** `abs(h) / h` is "absolute value of h divided by h".
#
# **Predict first:** does making `h` smaller bring the two one-sided quotients together?

# %%
for h in [F(1, 4), F(-1, 4), F(1, 100), F(-1, 100)]:   # <- edit me
    ordinary = (abs(0 + h) - abs(0)) / h
    symmetric = (abs(h) - abs(-h)) / (2 * h)
    print(f"h = {str(h):>6}: ordinary {str(ordinary):>3}   symmetric {symmetric}")
print()
show_unit("corner")

# %% [markdown]
# **What to notice.** The one-sided values never move, however small `h` gets. The symmetric check returns zero because the two heights are equal, so their disagreement cancels. A gradient checker has to say which quotient it computes.

# %% [markdown]
# ## Step 7 (B.10): a partial derivative, one input held fixed
#
# Now the rule has two inputs: `f2(x, y) = x**2 + 3*y`. A **partial derivative** asks how the output changes when you move **one** input and hold the other at its **original value** (not at zero). Holding `y` fixed, the x-quotient is `(f2(x0 + h, y0) - f2(x0, y0)) / h`; holding `x` fixed, the y-quotient is `(f2(x0, y0 + k) - f2(x0, y0)) / k`.
#
# **Say it aloud:** `∂f/∂x` is "partial f, partial x": the rate in the x direction with y held still.
#
# **Predict first:** at `(x0, y0) = (2, 1)`, which quotient changes as the step shrinks, and which stays put?

# %%
def f2(x, y):
    return x ** 2 + 3 * y


x0, y0 = 2, 1                           # <- edit me (the base point)
base = f2(x0, y0)
print(f"base output f2({x0}, {y0}) = {x0}**2 + 3*{y0} = {base}")
for step in [F(1, 2), F(1, 10), F(1, 1000)]:   # <- edit me
    qx = (f2(x0 + step, y0) - base) / step
    qy = (f2(x0, y0 + step) - base) / step
    print(f"step {str(step):>6}:  x-quotient (y held at {y0}) = {str(qx):>9}   y-quotient (x held at {x0}) = {qy}")
dfdx, dfdy = 2 * x0, 3
print(f"limits: ∂f/∂x = 2*x0 = {dfdx},  ∂f/∂y = {dfdy}")
print()
show_unit("partials")

# %% [markdown]
# **What to notice.** The x-quotient is `2*x0 + step`, so it approaches `2*x0`; the y-quotient is exactly three for every step, because `3*y` is a straight line in `y`. Holding an input fixed turns the two-input rule into a one-input rule: a *slice*. The plot shows both slices through the base point, each with its tangent.

# %%
t = np.linspace(-2, 2, 100)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].plot(x0 + t, f2(x0 + t, y0), label=f"f2(x, {y0})  (y held)")
ax[0].plot(x0 + t, base + dfdx * t, "r--", label=f"tangent slope {dfdx}")
ax[0].plot([x0], [base], "ro"); ax[0].set_xlabel("x"); ax[0].legend(fontsize=8)
ax[1].plot(y0 + t, f2(x0, y0 + t), label=f"f2({x0}, y)  (x held)")
ax[1].plot(y0 + t, base + dfdy * t, "r--", label=f"tangent slope {dfdy}")
ax[1].plot([y0], [base], "ro"); ax[1].set_xlabel("y"); ax[1].legend(fontsize=8)
for axx in ax:
    axx.grid(alpha=.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## Step 8 (B.11): collect the partials into a gradient, predict a joint move
#
# The **gradient** lists the partials in coordinate order: `∇f = (∂f/∂x, ∂f/∂y)`. For a move of `h` in x and `k` in y *at the same time*, it predicts the output change `p = (∂f/∂x)*h + (∂f/∂y)*k`. Expanding `f2(x0 + h, y0 + k)` shows the actual change is `p + h**2`.
#
# **Say it aloud:** `∇f(2, 1) = (4, 3)` is "the gradient of f at two comma one is four comma three"; `p = 4h + 3k` is "predicted change equals four h plus three k".
#
# **Predict first:** with `h = 1/10` and `k = -1/5`, is the predicted change positive or negative?

# %%
h, k = F(1, 10), F(-1, 5)               # <- edit me (a joint move)

grad = (2 * x0, 3)
p = grad[0] * h + grad[1] * k
actual = f2(x0 + h, y0 + k) - base
print(f"gradient at ({x0}, {y0}) = {grad}")
print(f"predicted change p = {grad[0]}*{h} + {grad[1]}*({k}) = {p}")
print(f"actual change      = {actual}   error = {actual - p}   (h**2 = {h * h})")
print(f"new output: predicted {base + p} = {float(base + p)}, actual {base + actual} = {float(base + actual)}")
print()
show_unit("gradient")

# %% [markdown]
# **What to notice.** The error depends only on `h` (the x step), because only the x part of the rule is curved. Shrink both steps by ten and the error shrinks by a hundred.

# %% [markdown]
# ## Step 9 (B.12): one gradient-descent step on a bowl-shaped loss
#
# A **loss** is a number we want to make small. Use `L(x, y) = (x**2 + y**2) / 2`, a round bowl with its bottom at `(0, 0)`. Its gradient is `(x, y)` (derive it the same way as Step 7). **Gradient descent** steps *against* the gradient, scaled by a **learning rate** `eta`:
# `x_new = x - eta * x`,  `y_new = y - eta * y`.
#
# **Say it aloud:** `x - eta * dL_dx` is "x minus eta times the partial of L with respect to x".
#
# **Predict first:** from `(3, 4)`, does `eta = 1/4` lower the loss? Does `eta = 3`?

# %%
def L(x, y):
    return (x * x + y * y) / 2


def grad_L(x, y):
    return x, y                         # derived by expansion in the lesson (B.12)


x_start, y_start = F(3), F(4)           # <- edit me
etas = [F(1, 4), F(3)]                  # <- edit me (learning rates to compare)

print(f"start ({x_start}, {y_start}), loss {L(x_start, y_start)} = {float(L(x_start, y_start))}")
for eta in etas:
    gx, gy = grad_L(x_start, y_start)
    nx, ny = x_start - eta * gx, y_start - eta * gy
    print(f"eta = {eta}: gradient ({gx}, {gy}) -> new point ({nx}, {ny}), loss {L(nx, ny)} = {float(L(nx, ny))}")
print()
show_unit("descent")

# %% [markdown]
# **What to notice.** The gradient points the same way in both cases; only the step length differs. A small rate lowers the loss; a large one jumps clean over the bottom of the bowl and lands higher up the other side (**overshoot**). The direction was right; the step was too long.

# %% [markdown]
# ## Step 10: many steps, and why the threshold is `eta = 2` for this bowl
#
# Each step multiplies both coordinates by `(1 - eta)`, so the loss is multiplied by `(1 - eta)**2` every step. That shrinks when `|1 - eta| < 1`, that is `0 < eta < 2`. The cell runs `n_steps` steps for several rates, prints the per-step factor, and draws the paths on the loss contours and the loss curve.
#
# **Say it aloud:** `(1 - eta)**2` is "one minus eta, squared": the factor the loss is multiplied by on each step.
#
# **Predict first:** what does `eta = 1` do? What about `eta = 1.9`, and `eta = 2.1`?

# %%
n_steps = 12                            # <- edit me
rates = [0.1, 0.5, 1.0, 1.9, 2.1]       # <- edit me
start = np.array([3.0, 4.0])            # <- edit me

paths = {}
for eta in rates:
    p_ = [start.copy()]
    for _ in range(n_steps):
        x_, y_ = p_[-1]
        gx, gy = grad_L(x_, y_)
        p_.append(np.array([x_ - eta * gx, y_ - eta * gy]))
    paths[eta] = np.array(p_)
    losses = [L(*q) for q in paths[eta]]
    print(f"eta = {eta:<4}: factor (1-eta)^2 = {(1 - eta) ** 2:.3f}   loss after {n_steps} steps = {losses[-1]:.4g}  (start {losses[0]:.4g})")

fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
for i, (eta, pp) in enumerate(paths.items()):
    ax[0].plot(range(n_steps + 1), pp[:, 0], "o-", ms=3, color=f"C{i}", label=f"eta={eta}")
    ax[1].semilogy(range(n_steps + 1), [L(*q) if L(*q) > 0 else np.nan for q in pp], "o-", ms=3, color=f"C{i}", label=f"eta={eta}")
ax[0].axhline(0, color="gray", lw=1)
ax[0].set_ylim(-2 * abs(start[0]), 2 * abs(start[0]))
ax[0].set_xlabel("step"); ax[0].set_ylabel("x coordinate")
ax[0].set_title("x after each step (the bottom of the bowl is x = 0)", fontsize=10); ax[0].legend(fontsize=7)
ax[1].set_xlabel("step"); ax[1].set_ylabel("loss (log scale)"); ax[1].set_title("loss per step", fontsize=10); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** (On this round bowl every path runs along the straight line from the start to `(0, 0)`, so the left plot follows just the x coordinate.) Small rates crawl straight down. `eta = 1` lands on the bottom in a single step (factor zero; its loss curve drops off the log plot). Rates between 1 and 2 zig-zag across the bottom (x changes sign every step) but still shrink. Compare the printed factors of `eta = 0.1` and `eta = 1.9`: they are equal, so their loss curves lie on top of each other, even though one approaches from one side and the other zig-zags. Above 2 every step overshoots further than the last and the loss grows. The threshold 2 belongs to this particular bowl, not to every loss.

# %% [markdown]
# ## Try it
#
# Predict on paper first, then change the marked number and re-run. Each exercise is followed by a worked answer cell that runs, and then prints the lesson's own explained solution from `cg.SOLUTIONS`.
#
# **Try it 1 (B.5).** In Step 3, set `hs = [F(1, 8)]`. Predict the quotient at `a = 3`.

# %%
h = F(1, 8)
print("quotient:", (g(3 + h) - g(3)) / h, "= 2*3 + h =", 2 * 3 + h)
print("lesson:", cg.SOLUTIONS["nearby"])

# %% [markdown]
# **Try it 2 (B.8).** At `a = -2` with `h = 1/10`, predict the tangent prediction, the actual new output, and the error.

# %%
a2, h = -2, F(1, 10)
pred, act = g(a2) + 2 * a2 * h, g(a2 + h)
print(f"slope {2 * a2}, predicted {pred}, actual {act}, error {act - pred}")
print("lesson:", cg.SOLUTIONS["prediction"])

# %% [markdown]
# **Try it 3 (B.10).** For `g2(x, y) = x**2 + 5*y` at `(3, 2)`, predict the base output and the two partials.

# %%
def g2(x, y):
    return x ** 2 + 5 * y


s = F(1, 1000)
print("base", g2(3, 2), "| x-quotient", (g2(3 + s, 2) - g2(3, 2)) / s, "-> limit", 2 * 3,
      "| y-quotient", (g2(3, 2 + s) - g2(3, 2)) / s)
print("lesson:", cg.SOLUTIONS["partials"])

# %% [markdown]
# **Try it 4 (B.11).** In Step 8, reverse the move: `h, k = F(-1, 10), F(1, 5)`. Predict the predicted change, the actual change and the new output.

# %%
h, k = F(-1, 10), F(1, 5)
p = 4 * h + 3 * k
act = f2(2 + h, 1 + k) - f2(2, 1)
print("predicted", p, "| actual", act, "| new output", f2(2, 1) + act, "=", float(f2(2, 1) + act), "| error", act - p)
print("lesson:", cg.SOLUTIONS["gradient"])

# %% [markdown]
# **Try it 5 (B.12).** In Step 9, start at `(2, -1)` with `etas = [F(1, 2), F(3)]`. Predict the old loss and both new losses. Then, in Step 10, find a rate above 1 for which the loss still shrinks.

# %%
x_s, y_s = F(2), F(-1)
print("old loss", L(x_s, y_s))
for eta in [F(1, 2), F(3)]:
    nx, ny = x_s - eta * x_s, y_s - eta * y_s
    print(f"eta {eta}: new point ({nx}, {ny}), loss {L(nx, ny)}")
print("any 1 < eta < 2 works, e.g. eta = 1.5: factor", (1 - 1.5) ** 2)
print("lesson:", cg.SOLUTIONS["descent"])
