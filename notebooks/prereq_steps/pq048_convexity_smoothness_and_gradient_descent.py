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
# # Prereq 048 workbench: convexity, smoothness and gradient descent
#
# Companion to [lesson 048](../../prereq/lessons/05_calculus/048_convexity_smoothness_and_gradient_descent.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the chord's endpoints and weight, the base point of a tangent bound, the point where a Hessian is examined, the step size of one step, the step sizes and start of the trajectory picture, and the step sizes on the non-convex loss. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f048.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "the running example is f of x and y equals three x squared plus two x y plus three y squared; its Hessian has eigenvalue eight along one one and four along one minus one."
#
# **Predict first:** what is the largest stable step size for gradient descent on this function?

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

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f048.py"
spec = importlib.util.spec_from_file_location("f048", script)
f048 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f048)

TMP = Path(tempfile.mkdtemp(prefix="pq048_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


def f(p):
    return 3 * p[0] ** 2 + 2 * p[0] * p[1] + 3 * p[1] ** 2


def grad(p):
    return (6 * p[0] + 2 * p[1], 2 * p[0] + 6 * p[1])


H = np.array([[6.0, 2.0], [2.0, 6.0]])
print("eigenvalues of the Hessian:", np.linalg.eigvalsh(H), "  largest stable step size 2/8 =", 2 / 8)

# %% [markdown]
# **What to notice.** Eigenvalues 4 and 8, so L = 8, μ = 4, and the threshold is 0.25. The functions `f` and `grad` are used by the later cells.

# %% [markdown]
# ## Step 1: the chord inequality
#
# The cell computes both sides of the chord inequality for x² at your two points and weight, and compares the gap with the formula `t(1−t)(x−y)²`. Then it draws the lesson's chord picture with your numbers.
#
# **Say it aloud:** "f of the quantity one minus t, times x, plus t times y, is at most the quantity one minus t, times f of x, plus t times f of y: mix then evaluate is at most evaluate then mix."
#
# **Predict first:** for x = 1, y = 3, t = 1/4, what are the segment point, the graph value there, and the chord value?

# %%
left = Fraction(1)      # <- edit me
right = Fraction(3)     # <- edit me
t = Fraction(1, 4)      # <- edit me: between 0 and 1

point = (1 - t) * left + t * right
graph_value = point**2
chord_value = (1 - t) * left**2 + t * right**2
print("segment point:", point)
print("graph value (mix, then evaluate):", graph_value)
print("chord value (evaluate, then mix):", chord_value)
print("gap:", chord_value - graph_value, "   formula t(1-t)(x-y)^2:", t * (1 - t) * (left - right) ** 2)
show(f048._chord, left=float(left), right=float(right), t=float(t))

# %% [markdown]
# **What to notice.** Segment point 3/2, graph value 9/4, chord value 3, gap 3/4, equal to the formula. The gap is never negative for x², for any choice of the three numbers. The right panel shows x³, where one chord lies below the graph.

# %% [markdown]
# ## Step 2: the tangent lower bound
#
# The cell builds the tangent prediction of the running example at your base point and measures "true value minus prediction" at every point of a grid.
#
# **Say it aloud:** "f of y is at least f of x plus the gradient at x dotted with y minus x: the tangent prediction is a lower bound everywhere."
#
# **Predict first:** with base (1, 0) and target (0, 0), what is the prediction, and what is the gap?

# %%
base = (Fraction(1), Fraction(0))     # <- edit me


def tangent_gap(a, b):
    g = grad(a)
    return f(b) - (f(a) + g[0] * (b[0] - a[0]) + g[1] * (b[1] - a[1]))


grid = [(Fraction(i, 2), Fraction(j, 2)) for i in range(-4, 5) for j in range(-4, 5)]
gaps = [tangent_gap(base, b) for b in grid]
print("gap at target (0, 0):", tangent_gap(base, (Fraction(0), Fraction(0))))
print("smallest gap on the grid:", min(gaps), "  largest:", max(gaps), "  any negative:", any(g < 0 for g in gaps))

# %% [markdown]
# **What to notice.** The gap at (0, 0) is 3, and no gap on the grid is negative, whatever base you choose. For this quadratic the gap is exactly `(1/2)dᵀHd` with d the displacement, which is nonnegative because H is positive definite.

# %% [markdown]
# ## Step 2a: subgradients, for convex functions with corners
#
# Read the lesson's new part after the tangent lower bound. A subgradient g at x satisfies f(z) ≥ f(x) + g·(z−x) for every z. The subdifferential is the set of all such g. These cells use exact fractions to separate hand arithmetic from plots. They follow the lesson's order.
#
# This notebook keeps its standard-library/NumPy/Matplotlib dependencies. The actual PyTorch corner tests are runnable lesson snippets 048-24 and 048-25, with captured output and the opened documentation link. The notebook's convention illustration below is explicitly a hand-coded rule, not a PyTorch measurement.

# %% [markdown]
# ### 1. Two one-sided quotients
#
# Compute left, right and central quotients for |x| at zero. For h > 0, the central difference is [f(h)−f(−h)]/(2h), the slope between inputs −h and h.
#
# **Say it aloud:** “Divide the output change by the signed input change.”
#
# **Predict first:** Can a central quotient be zero while no derivative exists?

# %%
from fractions import Fraction

for h in (Fraction(1, 2), Fraction(1, 4), Fraction(1, 8)):
    left = (abs(-h) - abs(0)) / (-h)
    right = (abs(h) - abs(0)) / h
    central = (abs(h) - abs(-h)) / (2 * h)
    print(f"h={h}: left={left}, right={right}, central={central}")
print(f"at h={h}, one-sided quotients agree:", left == right)

# %% [markdown]
# **What to notice.** Left −1, right +1, central 0. The final comparison checks only the quotients at h = 1/8. The lesson proves that the one-sided quotients are constant for every positive h, so their limits differ; the symmetric check can hide a corner.

# %% [markdown]
# ### 2. A supporting slope is a global lower bound
#
# Check candidate slopes at three targets, then draw the support figure. Change the plotted slope to 3/2 and find where it crosses the graph.
#
# **Say it aloud:** “Zero point five is one subgradient; the whole subdifferential of |x| at zero is [−1,1].”
#
# **Predict first:** Which target will reject g = 3/2? Which side will still pass?

# %%
from fractions import Fraction

for g in (Fraction(1, 2), Fraction(3, 2)):
    for y in (Fraction(-2), Fraction(0), Fraction(2)):
        height = abs(y)
        line = g * y
        print(f"g={g}, y={y}: graph={height}, line={line}, gap={height - line}, holds={height >= line}")
print("smooth check at x=2, target=3: gap =", 3**2 - (2**2 + 4 * (3 - 2)))

plotted_slope = 0.5  # <- edit me: try 1.5, -1.0, 0.0
show(f048._subgradient_support, abs_slope=plotted_slope)

# %% [markdown]
# **What to notice.** The positive target rejects 3/2. The two-sign proof in the lesson, not a finite grid or picture, proves the whole interval. The chord-limit proof uses differentiability only at the base point to make the derivative a global support, even if there are corners elsewhere. The two one-sided limits force uniqueness. Equality with the graph away from the base is allowed: slope 1 for |x| at zero agrees with the graph for every positive target.

# %% [markdown]
# ### 3. ReLU, hinge, and a vector tie
#
# Check ReLU slopes, hinge supports with both label signs, and a supporting plane for max(u,v). At a tie between differentiable convex branches, their nonnegative weighted gradient means form the subdifferential.
#
# **Say it aloud:** “Hold the label y fixed and vary the score s; at margin ys = 1, mix slopes −y and zero.”
#
# **Predict first:** When y changes from +1 to −1, where is the hinge corner and which sign does its middle support have?

# %%
from fractions import Fraction

for h in (Fraction(1, 2), Fraction(1, 4)):
    left = (max(0, -h) - max(0, 0)) / (-h)
    right = (max(0, h) - max(0, 0)) / h
    print(f"ReLU h={h}: left={left}, right={right}")

for label in (1, -1):
    corner = Fraction(label)
    slope = -Fraction(label, 2)
    for score in (corner - 1, corner, corner + 1):
        loss = max(0, 1 - label * score)
        line = slope * (score - corner)
        print(f"hinge y={label}, s={score}, g={slope}: loss={loss}, line={line}, holds={loss >= line}")

theta = Fraction(1, 4)
g = (theta, 1 - theta)
target = (Fraction(2), Fraction(-1))
plane = g[0] * target[0] + g[1] * target[1]
print("max(u,v) at (0,0): g =", tuple(str(c) for c in g))
print("target (2,-1): graph =", max(target), "plane =", plane)

# %% [markdown]
# **What to notice.** ReLU has [0,1] at zero. The hinge intervals are [−1,0] at score 1 for label +1 and [0,1] at score −1 for label −1. In several variables the support is f(z) ≥ f(x) + gᵀ(z−x) for every vector z. The example g = (1/4,3/4) makes plane height −1/4 at (2,−1).

# %% [markdown]
# ### 4. Zero is one member, not necessarily the only member
#
# Compare zero-slope candidates for |x| at bases 0 and 1. The proof is two substitutions: a zero global support gives f(z) ≥ f(x), and a global minimum supplies that same inequality.
#
# **Say it aloud:** “Zero belongs to the subdifferential exactly at a global minimizer.”
#
# **Predict first:** Can g = 1 be a valid selection at a point that also permits g = 0?

# %%
from fractions import Fraction

for base in (Fraction(0), Fraction(1)):
    target = Fraction(0)
    lower_model = abs(base) + 0 * (target - base)
    print(f"abs base={base}, g=0, target=0: graph={abs(target)}, line={lower_model}, holds={abs(target) >= lower_model}")
print("abs at 0, g=1: support holds at targets -2 and 2:", abs(-2) >= 1 * (-2) and abs(2) >= 1 * 2)

# %% [markdown]
# **What to notice.** The horizontal line supports at base 0 and fails at base 1. A nonzero selected subgradient does not rule out a minimum: the set at zero contains both 0 and 1.

# %% [markdown]
# ### 5. Fixed versus diminishing steps
#
# Print exact iterates for both schedules. Then change the starting point or fixed step of the plot. A separate run checks the two-variable non-descent example.
#
# **Say it aloud:** “An update subtracts the selected subgradient times the step size; it need not reduce the loss.”
#
# **Predict first:** From 3/4, which two values repeat with step 1/2? Does the fourth 1/k update raise or lower |x|?

# %%
from fractions import Fraction

def subgradient(x):
    if x > 0:
        return 1
    if x < 0:
        return -1
    return 0

for mode in ("fixed 1/2", "1/k"):
    x = Fraction(3, 4)
    print(mode, "k=0 x=", x)
    for k in range(1, 13):
        alpha = Fraction(1, 2) if mode == "fixed 1/2" else Fraction(1, k)
        g = subgradient(x)
        x = x - alpha * g
        print(f"k={k:2d} alpha={alpha} g={g:+d} x={x} f={abs(x)}")
    if mode == "1/k":
        for k in range(13, 1001):
            x = x - Fraction(1, k) * subgradient(x)
        print("after 1000 steps: abs(x) < 1/1000:", abs(x) < Fraction(1, 1000))

plot_start = "3/4"       # <- edit me: exact rational text
plot_fixed = "1/2"       # <- edit me: positive rational text
show(f048._subgradient_steps, start=plot_start, fixed_step=plot_fixed)
from fractions import Fraction

def max_affine_loss(u, v):
    return max(u, -2 * u + v)

for alpha in (Fraction(1, 2), Fraction(1, 10), Fraction(1, 100)):
    u, v = -alpha, Fraction(0)
    print(f"alpha={alpha}: point=({u},{v}), f={max_affine_loss(u, v)}, above f(0,0)={max_affine_loss(u, v) > max_affine_loss(0, 0)}")
print("another direction: f(-1,-4) =", max_affine_loss(-1, -4))

# %% [markdown]
# **What to notice.** The fixed half step cycles at ±1/4. The 1/k fourth update raises the loss from 1/12 to 1/6, yet its sequence converges by the lesson’s crossing proof. For F(u,v) = max(u,−2u+v), g = (1,0) supports at the origin, but every positive step along −g raises F. Its origin is not a minimum: F(−1,−4) = −1.

# %% [markdown]
# ### 6. A library selects one backward value
#
# The lesson ran torch.relu and torch.abs at exactly zero; both direct `gradient == 0` comparisons returned `True`. [PyTorch Autograd mechanics](https://docs.pytorch.org/docs/2.15/notes/autograd.html#gradients-for-non-differentiable-functions), opened 2026-12-08, states the minimum-norm convention for a locally convex elementary operation after using a derivative when one exists. The following plain-Python code checks the norm comparison on a few candidate members. It does not call PyTorch.
#
# **Say it aloud:** “Minimum norm means closest to zero, not the most negative number.”
#
# **Predict first:** Which candidate has least absolute value in each set?

# %%
from fractions import Fraction

for name, candidates in (
    ("abs", [Fraction(-1), Fraction(0), Fraction(1, 2), Fraction(1)]),
    ("ReLU", [Fraction(0), Fraction(1, 2), Fraction(1)]),
):
    chosen = min(candidates, key=abs)
    print(name, "smallest norm among listed candidates:", chosen)

# %% [markdown]
# **What to notice.** Zero is selected in both lists. Over the entire intervals the proof is that norms are nonnegative and zero belongs. This calculation does not restore differentiability at the corner; the one-sided slopes still differ.

# %% [markdown]
# ### 7. The full ReLU loss need not be convex
#
# Check the chord for L(w) = (max(0,w)−1)². The final comparison tests whether a zero backward choice could be a global supporting slope for L.
#
# **Say it aloud:** “The library’s choice at one corner does not certify a global minimum of a network loss.”
#
# **Predict first:** Compare the loss at the midpoint of −1 and 1 with the mean endpoint loss. Can the line of height L(0) support at target 1?

# %%
def relu_loss(weight):
    return (max(0, weight) - 1) ** 2

chord = Fraction(relu_loss(-1) + relu_loss(1), 2)
print("midpoint loss:", relu_loss(0), "chord:", chord)
print("convexity comparison:", relu_loss(0) <= chord)
print("zero global support at target 1:", relu_loss(1) >= relu_loss(0))
show(f048._subgradient_limits)

# %% [markdown]
# **What to notice.** Both comparisons fail. The zero/global-minimum equivalence is still true if the global support premise holds; a network’s backward value need not satisfy it. Here the lesson’s PyTorch test returned zero while the loss at weight 1 was lower. The perceptron tutorial uses a convex maximum of affine weight functions; the AD tutorial discusses local library conventions.

# %% [markdown]
# ## Step 3: positive semidefinite everywhere, or not
#
# The cell computes the Hessian eigenvalues of the two-weight loss `(w₁w₂ − 1)²` at your point, and counts the grid points where an eigenvalue is negative.
#
# **Say it aloud:** "convex means the Hessian is positive semidefinite at every point of the domain, not only at the minimizer."
#
# **Predict first:** the Hessian is `[[2w₂², 4w₁w₂ − 2], [4w₁w₂ − 2, 2w₁²]]`. What are its eigenvalues at (1, 1)? At (0, 0)?

# %%
w_point = (0.0, 0.0)     # <- edit me: try (1.0, 1.0), (2.0, 0.5), (4.0, 0.25)


def product_hessian(w1, w2):
    return np.array([[2 * w2 * w2, 4 * w1 * w2 - 2], [4 * w1 * w2 - 2, 2 * w1 * w1]])


print("eigenvalues at", w_point, ":", np.round(np.linalg.eigvalsh(product_hessian(*w_point)), 4) + 0.0)
points = [(i / 2, j / 2) for i in range(-4, 5) for j in range(-4, 5)]
negative = sum(1 for a, b in points if np.linalg.eigvalsh(product_hessian(a, b))[0] < -1e-12)
print("grid points with a negative eigenvalue:", negative, "of", len(points))

# %% [markdown]
# **What to notice.** At (0, 0) the eigenvalues are −2 and 2: a saddle, so the loss is not convex. At the minimizer (1, 1) they are 0 and 4, with no warning of non-convexity. 67 of the 81 grid points have a negative eigenvalue.

# %% [markdown]
# ## Step 4: the Lipschitz constant of the gradient, and the two models
#
# The cell samples pairs of points and reports the largest ratio "gradient change over distance" for the running example. Then it draws the tangent (lower bound) and the descent lemma's parabola (upper bound) for the one-variable function √(1 + x²) at your point. The chain rule gives f′(x) = x(1 + x²)^(−1/2). The product rule gives f″(x) = (1 + x²)^(−1/2) − x²(1 + x²)^(−3/2) = (1 + x²)^(−3/2). Thus 0 < f″ ≤ 1 everywhere, proving convexity and L = 1.
#
# Why does the curvature bound give L? For a C² function on an open convex domain, put d = y − x. The chain rule and the fundamental theorem of calculus, applied to each gradient coordinate, give `∇f(y) − ∇f(x) = ∫₀¹ H_f(x + td)d dt`. An absolute eigenvalue bound L gives `‖H_f(x + td)d‖ ≤ L‖d‖` at every point, by expansion in that point's orthonormal eigenbasis. Taking the norm of the integral and using the triangle inequality gives `‖∇f(y) − ∇f(x)‖ ≤ ∫₀¹ L‖d‖ dt = L‖d‖`. Convexity of the domain keeps the segment inside the bound. The lesson works every step; for this scalar example H_f is f″.
#
# To find the guaranteed decrease, name the upper model `U(s) = f(x₀) + g(s − x₀) + (s − x₀)²/2`, where g = f′(x₀) and L = 1. At s = x₀ − g, substitution gives `U(x₀ − g) = f(x₀) − g² + g²/2 = f(x₀) − g²/2`. Since f(s) ≤ U(s), the actual decrease is at least g²/2. At x₀ = 2, g = 2/√5, the new point is 2 − 2/√5, and the guarantee is `(2/√5)²/2 = 2/5`.
#
# **Say it aloud:** "the gradient changes by at most L per unit distance; then the function lies below its tangent plus L over two times distance squared."
#
# **Predict first:** what will the largest sampled ratio approach? In the picture, where is the lowest point of the parabola built at x₀ = 2?

# %%
x0 = 2.0     # <- edit me: the current point in the picture

rng = np.random.default_rng(0)
A = rng.uniform(-3, 3, size=(20000, 2))
B = rng.uniform(-3, 3, size=(20000, 2))
gradient_change = (B - A) @ H
ratios = np.linalg.norm(gradient_change, axis=1) / np.linalg.norm(B - A, axis=1)
print("largest ratio in 20000 sampled pairs:", round(float(ratios.max()), 4), "  (L = 8)")
print("step with step size 1/L from x0 lands at", round(x0 - (x0 / math.sqrt(1 + x0 * x0)) / 1.0, 4))
show(f048._upper_lower, x0=x0)

# %% [markdown]
# **What to notice.** The sampled ratio comes very close to 8 and does not pass it. In the picture the function is sandwiched between the tangent and the parabola, and the parabola's lowest point is one gradient step with step size 1/L. The actual value after the step is lower than the parabola's lowest value.

# %% [markdown]
# ## Step 5: one step, guaranteed and actual
#
# The cell takes one gradient step from (2, 0) with each step size in your list and prints the guaranteed bound beside the actual value.
#
# **Say it aloud:** "f of y is at most f of x minus alpha times the quantity one minus L alpha over two, times the squared norm of the gradient."
#
# **Predict first:** at which step size is the guaranteed value lowest? At which step size does the guarantee stop promising a decrease?

# %%
step_sizes = [Fraction(1, 16), Fraction(1, 8), Fraction(3, 16), Fraction(1, 4), Fraction(5, 16)]     # <- edit me

start = (Fraction(2), Fraction(0))
g0 = grad(start)
g_squared = g0[0] ** 2 + g0[1] ** 2
for alpha in step_sizes:
    new = (start[0] - alpha * g0[0], start[1] - alpha * g0[1])
    bound = f(start) - alpha * (1 - 8 * alpha / 2) * g_squared
    print(f"alpha = {str(alpha):5s}  guaranteed f <= {str(bound):5s}  actual f = {str(f(new)):6s}  decreased: {f(new) < f(start)}")

# %% [markdown]
# **What to notice.** The guarantee is best at α = 1/8 = 1/L (value 2; actual 1). At α = 1/4 = 2/L the guarantee equals the starting value 12, while the actual value is 8. At α = 5/16 the function rose to 73/4.

# %% [markdown]
# ## Step 6: the one-variable recurrence
#
# The cell runs `e ← (1 − αλ)e` for your value of αλ and draws the regime picture with your marks.
#
# **Say it aloud:** "each step multiplies the error by one minus alpha lambda; the error shrinks exactly when alpha lambda is between zero and two."
#
# **Predict first:** for αλ = 1.5, write the first four errors starting from 1.

# %%
alpha_lambda = Fraction(3, 2)     # <- edit me: try 1/2, 1, 3/2, 2, 5/2

error = Fraction(1)
history = [error]
for _ in range(5):
    error = (1 - alpha_lambda) * error
    history.append(error)
print("factor:", 1 - alpha_lambda, "  errors:", [str(e) for e in history])
show(f048._scalar_factor, marks=(0.5, 1.0, float(alpha_lambda), 2.0, 2.5))

# %% [markdown]
# **What to notice.** For αλ = 3/2 the factor is −1/2: the errors are 1, −1/2, 1/4, −1/8, …. The sign flips (overshoot) and the size halves (convergence). Only beyond αλ = 2 does the size grow.

# %% [markdown]
# ## Step 7: gradient descent by hand, every number
#
# The cell repeats the lesson's hand calculation with exact fractions for your step size and prints each point, its value and its two eigen-parts.
#
# **Say it aloud:** "split the start along the eigenvectors; each part is multiplied by its own factor, one minus alpha times its eigenvalue."
#
# **Predict first:** for α = 3/16 the factors are −1/2 along (1, 1) and 1/4 along (1, −1). Starting from (2, 0) = (1, 1) + (1, −1), what is the point after one step?

# %%
alpha = Fraction(3, 16)     # <- edit me: try 1/8, 1/6, 1/4, 5/16

p = (Fraction(2), Fraction(0))
print(f"factors: {1 - 8 * alpha} along (1, 1), {1 - 4 * alpha} along (1, -1)")
print(f"k = 0  point ({p[0]}, {p[1]})  f = {f(p)}")
for k in range(1, 5):
    g = grad(p)
    p = (p[0] - alpha * g[0], p[1] - alpha * g[1])
    print(f"k = {k}  point ({p[0]}, {p[1]})  f = {f(p)}  parts: {(p[0] + p[1]) / 2} along (1, 1), {(p[0] - p[1]) / 2} along (1, -1)")

# %% [markdown]
# **What to notice.** After one step the point is (−1/4, −3/4) and the parts are −1/2 and 1/4: each part was multiplied by its factor. The (1, 1) part flips sign every step and halves; the value falls 12, 9/4, 33/64, ….

# %% [markdown]
# ## Step 8: three trajectories on the contours
#
# The cell draws gradient descent from your start for three step sizes on the level curves of the running example.
#
# **Say it aloud:** "the largest stable step size is two over the largest curvature; the divergence happens along the steepest eigen-direction."
#
# **Predict first:** the defaults are 0.02, 1/6 and 0.275. Which is below the threshold 0.25, and what are the factors of the largest one?

# %%
three_step_sizes = (0.02, 1 / 6, 0.275)     # <- edit me: too small, good, too large
start_point = (2.0, 0.0)                    # <- edit me
steps_shown = (25, 8, 5)                    # <- edit me: how many steps to draw for each

show(f048._three_trajectories, start=start_point, alphas=three_step_sizes, steps=steps_shown)
for a in three_step_sizes:
    print(f"alpha = {a:.4f}: factors {1 - 8 * a:+.3f} (steep), {1 - 4 * a:+.3f} (shallow);  stable: {abs(1 - 8 * a) < 1 and abs(1 - 4 * a) < 1}")

# %% [markdown]
# **What to notice.** 0.02 creeps; 1/6 zigzags in with both factors of size 1/3; 0.275 has the factor −1.2 along the steep direction and moves outward along it while the shallow part shrinks. Change the largest step size to 0.24 and the zigzag stays bounded and slowly shrinks.

# %% [markdown]
# ## Step 9: a plot you can change: the loss against the step number
#
# The cell runs gradient descent on the running example for every step size in your list and plots the loss on a logarithmic axis. This plot is drawn here, not by the lesson's figure script, so every line of it is yours to change.
#
# **Say it aloud:** "on a logarithmic axis a straight line going down is geometric convergence, and a straight line going up is geometric divergence."
#
# **Predict first:** which step size in the list gives the steepest downward line? Which lines go up?

# %%
my_step_sizes = [0.05, 0.125, 1 / 6, 0.24, 0.26]     # <- edit me
number_of_steps = 30                                 # <- edit me

fig, ax = plt.subplots(figsize=(8.5, 5.2))
markers = ["o", "s", "^", "D", "v", "P", "X"]
for index, a in enumerate(my_step_sizes):
    p = (2.0, 0.0)
    losses = [f(p)]
    for _ in range(number_of_steps):
        g = grad(p)
        p = (p[0] - a * g[0], p[1] - a * g[1])
        losses.append(min(f(p), 1e12))
    ax.semilogy(range(number_of_steps + 1), [max(v, 1e-30) for v in losses], marker=markers[index % len(markers)],
                markersize=4, linewidth=1.2, label=f"alpha = {a:.4g}")
ax.set_xlabel("step number k")
ax.set_ylabel("loss f(x_k), logarithmic scale")
ax.set_title("Gradient descent on 3x² + 2xy + 3y² from (2, 0); threshold 2/8 = 0.25")
ax.grid(alpha=0.3, which="both")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** Each quadratic gap is a sum of squared eigen-components, each with its own geometric factor. The slowest surviving component eventually dominates, so a line can become nearly straight. An exactly straight line requires a constant ratio; geometric convergence bounds do not require one. The steepest descent is at 1/6. The line for 0.24 goes down slowly; the line for 0.26, the only one above the threshold, goes up.

# %% [markdown]
# ## Step 10: measured gaps against the two bounds
#
# The cell measures the objective gap of the running example with α = 1/L and prints it beside the O(1/K) bound and the geometric bound, then draws the lesson's rate picture.
#
# **Say it aloud:** "a bound is a guarantee for the worst function in the class, not a prediction of this run."
#
# **Predict first:** the 1/K bound is 16/K and the geometric bound is 12·(1/2)^K. What is the measured gap at K = 3?

# %%
p = (2.0, 0.0)
for K in range(1, 7):
    g = grad(p)
    p = (p[0] - g[0] / 8, p[1] - g[1] / 8)
    print(f"K = {K}:  measured gap {f(p):.6f}   1/K bound {16 / K:.4f}   geometric bound {12 * 0.5**K:.4f}")
show(f048._rates)

# %% [markdown]
# **What to notice.** The measured gap at K = 3 is 1/16 = 0.0625, far below both bounds. The left panel of the picture shows a convex function that is not strongly convex: its gap falls slowly, like a constant over K², and still stays below the 1/K bound.

# %% [markdown]
# ## Step 11: a non-convex loss: two step sizes, two endpoints
#
# The cell runs gradient descent on `(w₁w₂ − 1)²` from (4, 0.3) with your step sizes and draws the paths.
#
# **Say it aloud:** "a Hessian eigenvalue above two over alpha gives a locally unstable direction; it does not exclude every trajectory reaching that minimizer."
#
# **Predict first:** the minimizer near the start has curvature about 32. For α = 0.1 the limit is 20. Does a small perturbation in its curved direction shrink in the linear model? What happens if the start is exactly (4, 1/4)?

# %%
nonconvex_step_sizes = (0.02, 0.1)     # <- edit me: up to three values, for example (0.02, 0.05, 0.1)

for a in nonconvex_step_sizes:
    path = f048.product_path((4.0, 0.3), a, 5000)
    end = path[-1]
    if abs(end[0]) > 1e3 or abs(end[1]) > 1e3:
        print(f"alpha = {a}: diverged after {len(path) - 1} steps")
    else:
        print(f"alpha = {a}: ends at ({end[0]:.4f}, {end[1]:.4f}), loss {(end[0] * end[1] - 1) ** 2:.1e},"
              f" curvature there {2 * end[0] ** 2 + 2 * end[1] ** 2:.3f}, limit 2/alpha = {2 / a:.1f}")
show(f048._nonconvex, alphas=nonconvex_step_sizes)

# %% [markdown]
# **What to notice.** With α = 0.02 this run ends near a sharp minimizer next to the start (curvature about 32, limit 100). With α = 0.1 this run leaves that neighbourhood and ends near (0.75, 1.333), where the curvature is about 4.7. The printed losses are tiny, not exactly zero. The curved direction contracts in each endpoint's linear model. These finite runs do not exclude exceptional trajectories: an exact start at (4, 1/4) has zero gradient and remains there even with α = 0.1.

# %% [markdown]
# ## Try it 1
#
# For `f(x) = 3x²` give a Lipschitz constant of the gradient, the step-size range that guarantees descent, and the step size that reaches zero in one step. Check by running. (This is the lesson's exercise 4.)

# %%
for a in (Fraction(1, 12), Fraction(1, 6), Fraction(1, 4), Fraction(1, 3), Fraction(5, 12)):
    value = Fraction(1)
    trace = [value]
    for _ in range(3):
        value = value - a * 6 * value
        trace.append(value)
    print(f"alpha = {str(a):4s}  factor {str(1 - 6 * a):4s}  x: {[str(v) for v in trace]}")
assert 1 - 6 * Fraction(1, 6) == 0

# %% [markdown]
# **Worked answer.** The gradient is 6x, so L = 6. Descent is guaranteed for 0 < α < 2/6 = 1/3. At α = 1/6 the factor is 1 − 1 = 0: one step reaches zero. At α = 1/3 the factor is −1 and the iterate flips for ever; at α = 5/12 the factor is −3/2 and it diverges.

# %% [markdown]
# ## Try it 2
#
# With L = 4 and a gradient of norm 3, what decrease does α = 1/L guarantee? With L = 5, ‖x₀ − x*‖ = 2 and K = 100, what is the convex objective-gap bound? (Exercises 5 and 7.)

# %%
decrease = Fraction(3**2, 2 * 4)
gap_bound = Fraction(5 * 2**2, 2 * 100)
print("guaranteed decrease:", decrease, "  gap bound after 100 steps:", gap_bound)
assert decrease == Fraction(9, 8) and gap_bound == Fraction(1, 10)

# %% [markdown]
# **Worked answer.** Decrease at least `‖g‖²/(2L) = 9/8`. Gap bound `L‖x₀ − x*‖²/(2K) = 5·4/200 = 1/10`. The second number bounds the objective gap only; it says nothing about the distance to a minimizer.

# %% [markdown]
# ## Try it 3
#
# With μ = 1, L = 4 and a starting gap of 8, bound the gap after three steps of size 1/L. Then measure the real gap on `f = (1/2)(x² + 4y²)` from (4, 0), where the starting gap is 8. (Exercise 8.)

# %%
bound = 8 * (1 - Fraction(1, 4)) ** 3
q = (Fraction(4), Fraction(0))
for _ in range(3):
    q = (q[0] - Fraction(1, 4) * q[0], q[1] - Fraction(1, 4) * 4 * q[1])
measured = (q[0] ** 2 + 4 * q[1] ** 2) / 2
print("bound:", bound, "=", float(bound), "   measured:", measured, "=", float(measured))
assert bound == Fraction(27, 8) and measured <= bound

# %% [markdown]
# **Worked answer.** Bound: `8·(3/4)³ = 27/8 = 3.375`. Measured: the start (4, 0) lies along the eigenvector with eigenvalue 1, the slow direction; x is multiplied by 3/4 per step, so the gap is multiplied by 9/16: `8·(9/16)³ = 729/512 ≈ 1.424`. Below the bound, as it must be.

# %% [markdown]
# ## Try it 4
#
# For `f(x, y) = x² + xy + y²` find the threshold step size and the fastest fixed step size, and confirm both by running from (2, 0).

# %%
H4 = np.array([[2.0, 1.0], [1.0, 2.0]])
values4 = np.linalg.eigvalsh(H4)
print("eigenvalues:", values4, "  threshold:", 2 / values4[-1], "  fastest fixed step:", 2 / (values4[0] + values4[-1]))
for a in (0.5, 0.6, 0.7):
    e = np.array([2.0, 0.0])
    for _ in range(60):
        e = e - a * (H4 @ e)
    print(f"alpha = {a}: |error| after 60 steps = {np.linalg.norm(e):.3e}")
assert np.allclose(values4, [1.0, 3.0])

# %% [markdown]
# **Worked answer.** Eigenvalues 1 and 3. Threshold `2/3 ≈ 0.667`; fastest fixed step `2/(1 + 3) = 1/2`, with both factors of size 1/2. At 0.5 the error after 60 steps is about 10⁻¹⁸; at 0.6 it is larger (factor −0.8 along the steep direction); at 0.7, above the threshold, the error has grown (factor −1.1).

# %% [markdown]
# ## Try it 5
#
# On the non-convex function `cos x + x²/20`, run gradient descent with α = 1/1.1 from x = 9.5 and from x = 5. Where does each run end, and which end point is the global minimizer?

# %%
def bumpy(x):
    return math.cos(x) + x * x / 20


def bumpy_slope(x):
    return -math.sin(x) + x / 10


ends = []
for start_x in (9.5, 5.0):
    x_now = start_x
    for _ in range(300):
        x_now = x_now - bumpy_slope(x_now) / 1.1
    ends.append(x_now)
    print(f"start {start_x}: ends at x = {x_now:.4f}, value {bumpy(x_now):.4f}, slope {bumpy_slope(x_now) + 0.0:.1e}")
assert bumpy(ends[1]) < bumpy(ends[0])

# %% [markdown]
# **Worked answer.** From 9.5 the run ends near a local minimizer x ≈ 8.42 with value about 3.01. From 5 it ends near x ≈ 2.85 with value about −0.55. Both printed slopes are tiny. Comparing two values only ranks these endpoints. For the global claim, use the lesson's proof: f is even; for |x| ≥ π, f(x) ≥ f(π); and sin x / x decreases strictly from 1 to 0 on (0, π). To check that monotonicity, differentiate h(x) = sin x − x cos x: h(0) = 0 and h′(x) = x sin x > 0. Hence (sin x / x)′ = −h(x)/x² < 0. There is exactly one r in (0, π) with sin r / r = 1/10. Since f′(x) = x(1/10 − sin x / x), f decreases before r and increases from r to π. Thus f(r) < f(π), and ±r are the global minimizers. The second run approximates r.

# %% [markdown]
# ### Try it 6: choose and reject hinge slopes
#
# For label −1 at score −1, use step 1/2 with g = 0, 1/2, 1. Predict each next score and loss. Reject g = −1 using target −2. Also check the hand exercise q(x) = |2x−4| at x = 2.
#
# **Say it aloud:** “A valid subgradient must pass every target, so one failed target disproves it.”
#
# **Predict first:** Will the three valid choices leave the set of minimizers? Which supporting line for q will cross above its graph?

# %%
from fractions import Fraction

def loss(s):
    return max(0, 1 + s)

start = Fraction(-1)
alpha = Fraction(1, 2)
for g in (Fraction(0), Fraction(1, 2), Fraction(1)):
    new = start - alpha * g
    print(f"g={g}: new score={new}, new loss={loss(new)}")
wrong = Fraction(-1)
target = Fraction(-2)
wrong_line = loss(start) + wrong * (target - start)
print("wrong g=-1 at target -2: graph =", loss(target), "line =", wrong_line,
      "holds:", loss(target) >= wrong_line)

# Check the preceding by-hand problem with exact arithmetic.
def shifted(x):
    return abs(2 * x - 4)

for g in (Fraction(1), Fraction(3)):
    target = Fraction(3)
    line = shifted(2) + g * (target - 2)
    print(f"shifted abs, g={g}, target=3: graph={shifted(target)}, line={line}, holds={shifted(target) >= line}")

# %% [markdown]
# **What to notice.** Worked answer: the scores are −1, −5/4, −3/2, all with loss zero. The invalid hinge slope predicts 1 at target −2, whose true loss is 0. For q at 2, the substitution d = t−2 gives 2|d| ≥ gd, hence −2 ≤ g ≤ 2. At target 3 the graph has height 2. Candidate 1 gives line height 1 and passes; candidate 3 gives line height 3 and fails. The sign-case argument proves that candidate 1 works for every target. Zero in [−2,2] certifies the global minimum q(2)=0.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/05_calculus/048_convexity_smoothness_and_gradient_descent.md) and work its "More practice, fully worked" section on paper.
