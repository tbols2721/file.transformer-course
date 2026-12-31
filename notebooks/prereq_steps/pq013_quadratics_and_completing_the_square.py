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
# # Notebook pq013: Quadratics and completing the square, step by step
#
# Companion to [lesson 013, Quadratics and completing the square](../../prereq/lessons/02_algebra/013_quadratics_and_completing_the_square.md).
# This notebook is the lesson's workbench. It follows the lesson's order and lets you change the numbers.
#
# **What you can change**
# - the two roots of a factored quadratic, and the inputs at which it is evaluated
# - the numbers `x` and `h` in the identity `(x + h)**2 == x**2 + 2*h*x + h**2`
# - the coefficients `p` and `r` of an equation `x**2 + p*x + r = 0` solved by completing the square, one step per line
# - the coefficients `a`, `b`, `c` of a parabola that is redrawn with its vertex, roots and discriminant
# - the grid that `np.argmin` searches, to watch a grid search miss the true vertex
# - the list of observations in the squared-error objective
# - the tolerances of `math.isclose`, and the coefficient `b` in the cancellation experiment
#
# Every value meant to be changed is marked `# <- edit me`.
#
# **Run time:** a few seconds. Nothing is written outside a temporary folder that is deleted at the end.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: set-up
#
# This cell imports the tools, finds the lesson's figure script `code/prereq_steps/figures/f013.py`, and draws the lesson's six figures into a temporary folder so later cells can show them.
#
# **Say it aloud:** "import numpy as n p" means "load the NumPy library and call it np from here on".
#
# **Predict first:** the last line prints the names of the figures. How many figures does the lesson have?

# %%
import importlib.util
import math
import tempfile
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy
from IPython.display import Image, display


def find_figure_script(name):
    """Look for code/prereq_steps/figures/<name> in this folder's parents."""
    for folder in [Path.cwd(), *Path.cwd().parents]:
        candidate = folder / "code" / "prereq_steps" / "figures" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(name)


spec = importlib.util.spec_from_file_location("f013", find_figure_script("f013.py"))
f013 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f013)

TMP = tempfile.TemporaryDirectory(prefix="pq013_")
FIGURES = {p.name: p for p in f013.make(Path(TMP.name))}

import matplotlib.pyplot as plt
# %matplotlib inline

print(sorted(FIGURES))
BLUE, ORANGE, GREEN, RED, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#555555"

# %% [markdown]
# **What to notice.** Six file names, each starting with the lesson number. The line `%matplotlib inline` switches Matplotlib to drawing inside the notebook, for the plots you will change yourself.

# %% [markdown]
# ## Step 1: a quadratic in two forms
#
# The cell builds a quadratic from two roots, in factored form `(x - r1)*(x - r2)` and in expanded form `x**2 - (r1 + r2)*x + r1*r2`, and evaluates both at a range of inputs.
#
# **Say it aloud:** "x squared, minus the sum of the roots times x, plus the product of the roots."
#
# **Predict first:** with roots 2 and 3, at which inputs is the last column `True`? What are the outputs at x = 0 and x = 5?

# %%
r1, r2 = 2, 3            # <- edit me: the two roots
inputs = range(0, 6)     # <- edit me: the inputs to test

for x in inputs:
    factored = (x - r1) * (x - r2)
    expanded = x**2 - (r1 + r2)*x + r1*r2
    print(x, factored, expanded, expanded == 0)

# %% [markdown]
# **What to notice.** The two forms agree at every input, and the output is zero exactly at the two roots. The outputs read the same forwards and backwards (6, 2, 0, 0, 2, 6): the symmetry of a parabola. Change the roots to `-1` and `4`, predict the middle coefficient, and run again.

# %% [markdown]
# ## Step 2: the identity behind everything
#
# The cell checks `(x + h)**2 == x**2 + 2*h*x + h**2` with exact fractions and prints the three terms on the right.
#
# **Say it aloud:** "the square of x plus h equals x squared, plus two h x, plus h squared."
#
# **Predict first:** for x = 7/2 and h = -5/2, what is `x + h`? What must both sides equal?

# %%
x = Fraction(7, 2)       # <- edit me
h = Fraction(-5, 2)      # <- edit me

left = (x + h)**2
terms = (x**2, 2*h*x, h**2)
print("left side :", left)
print("the terms :", *terms)
print("their sum :", sum(terms))
print("without the middle term:", x**2 + h**2)
print(left == sum(terms))

# %% [markdown]
# **What to notice.** Both sides are 1. The line "without the middle term" shows what the common mistake `(x + h)**2 = x**2 + h**2` would give: 37/2, far from 1. The middle term `2*h*x` carries the difference.

# %% [markdown]
# ## Step 3: why it is called completing the square
#
# The cell shows the lesson's area picture.
#
# **Say it aloud:** "x squared plus six x, plus nine, equals the square of x plus three."
#
# **Predict first:** the two strips are 3 wide. What is the area of the missing corner?

# %%
display(Image(filename=str(FIGURES["013_area_model.png"])))

# %% [markdown]
# **What to notice.** The `6x` is split into two equal strips of width 3, so the missing corner is 3 by 3. The number to add is the square of half the x coefficient.

# %% [markdown]
# ## Step 4: complete the square on an equation, one step per line
#
# The function below solves `x**2 + p*x + r = 0` and prints each hand step of the lesson.
#
# **Say it aloud:** "move the constant, add the square of half the x coefficient to both sides, write the left side as a square, undo the square."
#
# **Predict first:** for p = -2 and r = -1, what is half of p, what is its square, and what number ends up on the right side?

# %%
def complete_the_square(p, r):
    p, r = Fraction(p), Fraction(r)
    right = -r
    print(f"1. move the constant:          x**2 + ({p})*x = {right}")
    half = p / 2
    print(f"2. half of the x coefficient:  {half}")
    square = half**2
    print(f"3. its square:                 {square}")
    right = right + square
    print(f"4. add it to both sides:       (x + ({half}))**2 = {right}")
    if right < 0:
        print("5. a square cannot be negative: no real solution")
        return []
    size = math.sqrt(right)
    print(f"5. principal square root:      |x + ({half})| = {size}")
    roots = sorted({float(-half) - size, float(-half) + size})
    print(f"6. the solutions:              {roots}")
    return roots


p, r = -2, -1            # <- edit me
roots = complete_the_square(p, r)
for x in roots:
    print("   residual at", x, "is", x**2 + p*x + r)

# %% [markdown]
# **What to notice.** Line 4 is `(x - 1)**2 = 2`, as in the lesson. One residual is exactly `0.0` and the other is about `2.2e-16`: the floats are neighbours of the true roots, not the true roots. Try `p, r = 6, 10` (no real solution) and `p, r = 2, 1` (one repeated root).

# %% [markdown]
# ## Step 5: complete the square on an expression
#
# The cell compares `x**2 + 6*x + 2` with `(x + 3)**2 - 7` over a range of integers and reports the smallest value.
#
# **Say it aloud:** "x squared plus six x plus two equals the square of x plus three, minus seven."
#
# **Predict first:** what is the smallest value in the table, and at which x?

# %%
xs = list(range(-6, 3))  # <- edit me
values = [x**2 + 6*x + 2 for x in xs]
for x, value in zip(xs, values):
    print(x, value, (x + 3)**2 - 7, value == (x + 3)**2 - 7)
print("smallest value:", min(values), "at x =", xs[values.index(min(values))])

# %% [markdown]
# **What to notice.** The smallest value is -7 at x = -3, which is what the completed form shows without any table: the square is zero there and positive everywhere else.

# %% [markdown]
# ## Step 6: the quadratic formula with its three cases
#
# The function refuses `a = 0`, computes the discriminant exactly, and branches on its sign.
#
# **Say it aloud:** "x equals negative b, plus or minus the square root of b squared minus four a c, all over two a."
#
# **Predict first:** for `(2, -3, -2)`, `(1, 2, 1)`, `(3, 2, 1)` and `(-1, 6, -8)`, how many real roots does each have?

# %%
def solve_quadratic(a, b, c):
    if a == 0:
        raise ValueError("a is zero: this is not a quadratic equation")
    a, b, c = Fraction(a), Fraction(b), Fraction(c)
    delta = b**2 - 4*a*c
    centre = -b / (2*a)
    if delta < 0:
        return delta, []
    if delta == 0:
        return delta, [float(centre)]
    offset = math.sqrt(delta) / float(2*a)
    return delta, sorted([float(centre) - offset, float(centre) + offset])


cases = [(2, -3, -2), (1, 2, 1), (3, 2, 1), (-1, 6, -8)]   # <- edit me
for a, b, c in cases:
    delta, roots = solve_quadratic(a, b, c)
    print(f"a={a} b={b} c={c}  delta={delta}  roots={roots}")

display(Image(filename=str(FIGURES["013_three_cases.png"])))

# %% [markdown]
# **What to notice.** The sign of delta gives the number of real roots before any square root is taken: 25 (two roots), 0 (one), -8 (none), 4 (two). The picture shows the same three cases as one bowl at three heights.

# %% [markdown]
# ## Step 7: SymPy derives the formula
#
# SymPy does algebra with symbols. The cell asks it to solve `a*x**2 + b*x + c = 0` for x, and to confirm the completed-square identity for every x at once.
#
# **Say it aloud:** "solve a x squared plus b x plus c equals zero, for x."
#
# **Predict first:** how many solutions will SymPy list, and what will be under the square root?

# %%
a_, b_, c_, x_ = sympy.symbols("a b c x")
solutions = sympy.solve(a_*x_**2 + b_*x_ + c_, x_)
for s in solutions:
    print(s)

h_ = -b_ / (2*a_)
k_ = c_ - b_**2 / (4*a_)
difference = sympy.simplify(a_*(x_ - h_)**2 + k_ - (a_*x_**2 + b_*x_ + c_))
print("vertex form minus standard form:", difference)

# %% [markdown]
# **What to notice.** Two solutions, with `-4*a*c + b**2` under the square root: the discriminant. The last line is `0`: vertex form and standard form are equal as expressions, for every x, not only at tested inputs. SymPy assumes `a` is not zero when it divides; the lesson states that hypothesis.

# %% [markdown]
# ## Step 8: a parabola you can change
#
# The cell draws `a*x**2 + b*x + c` with its vertex, its axis of symmetry and its real roots, and prints the numbers.
#
# **Say it aloud:** "h is negative b over two a; k is the value at h."
#
# **Predict first:** for a = 2, b = -8, c = 5: where is the vertex? Is it a minimum or a maximum? How many roots?

# %%
a, b, c = 2, -8, 5       # <- edit me: try (1, -2, 2.5), (-1, 6, -8), (1, 2, 1)

h = -b / (2*a)
k = a*h**2 + b*h + c
delta = b**2 - 4*a*c
print(f"discriminant = {delta}   vertex = ({h}, {k})   {'minimum' if a > 0 else 'maximum'}")

width = 3.0              # <- edit me: how far the plot extends on each side of the vertex
xs = np.linspace(h - width, h + width, 400)
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.axhline(0.0, color="black", linewidth=1.2)
ax.plot(xs, a*xs**2 + b*xs + c, color=BLUE, linewidth=2.4, label=f"{a}x² + ({b})x + ({c})")
ax.axvline(h, color=GREY, linestyle="--", label=f"axis of symmetry x = {h:g}")
ax.plot([h], [k], marker="s", color=RED, markersize=10, linestyle="none", label=f"vertex ({h:g}, {k:g})")
if delta >= 0:
    roots = sorted({(-b - math.sqrt(delta)) / (2*a), (-b + math.sqrt(delta)) / (2*a)})
    ax.plot(roots, [0.0]*len(roots), marker="D", color=GREEN, markersize=9, linestyle="none",
            label="real roots: " + ", ".join(f"{r:.4g}" for r in roots))
ax.set_xlabel("input x")
ax.set_ylabel("output q(x)")
ax.set_title("A parabola with its vertex, mirror line and roots")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()

display(Image(filename=str(FIGURES["013_vertex.png"])))

# %% [markdown]
# **What to notice.** The first plot is yours; the second is the lesson's figure for the same quadratic. The vertex is (2, -3), a minimum because a is positive, and the roots sit at equal distances on either side of the dashed line. Change the coefficients: with `(1, -2, 2.5)` the discriminant is negative and no diamonds are drawn; with `(-1, 6, -8)` the curve opens downward and the vertex is a maximum.

# %% [markdown]
# ## Step 9: a grid search can miss the vertex
#
# The cell evaluates `2*x**2 - 8*x + 5` on a grid with NumPy and takes `np.argmin`, then compares with the exact vertex.
#
# **Say it aloud:** "arg min of y: the position of the smallest entry of y."
#
# **Predict first:** with 9 points from 0 to 4 the spacing is 0.5. Is x = 2 on the grid? With 8 points, is it?

# %%
for points in (9, 8, 4):                 # <- edit me
    grid = np.linspace(0.0, 4.0, points)
    y = 2*grid**2 - 8*grid + 5
    i = np.argmin(y)
    print(f"{points} points, spacing {grid[1] - grid[0]:.4f}: best grid x = {grid[i]:.4f}, value = {y[i]:.4f}")
print("exact vertex: x = 2, value = -3")

# %% [markdown]
# **What to notice.** With 9 points the grid contains x = 2 and the search finds the vertex. With 8 or 4 points it does not, and the search returns the nearest grid point, with a value above -3. A grid search can only return a grid point; the formula `-b/(2a)` is exact.

# %% [markdown]
# ## Step 10: a quadratic inequality as a sign chart
#
# The cell prints the sign of each factor and of the product `(x - r1)*(x - r2)` at one test input per interval and at the roots.
#
# **Say it aloud:** "the product is negative where the factors have opposite signs."
#
# **Predict first:** for roots 2 and 3, write the three signs of the product from left to right.

# %%
def sign(value):
    return "+" if value > 0 else "-" if value < 0 else "0"


r1, r2 = Fraction(2), Fraction(3)        # <- edit me: r1 < r2
tests = [r1 - 1, r1, (r1 + r2) / 2, r2, r2 + 1]
for x in tests:
    first, second = x - r1, x - r2
    print(f"x = {str(x):>4}: (x - r1) is {sign(first)}   (x - r2) is {sign(second)}   product is {sign(first*second)}")

display(Image(filename=str(FIGURES["013_sign_chart.png"])))

# %% [markdown]
# **What to notice.** Plus, zero, minus, zero, plus. The product is at most zero on the closed interval from r1 to r2, and positive outside it. The picture shows the same thing: the curve is below the axis only between the roots.

# %% [markdown]
# ## Step 11: squared error for any list of observations
#
# The model predicts the same unrestricted number theta for every observation in a nonempty list. For this model, the cell computes the total squared error `L(theta)` on a grid, finds the best grid value, compares it with the mean, and plots the bowl.
#
# **Say it aloud:** "L of theta is the sum, over the observations y, of the square of theta minus y."
#
# **Predict first:** for the observations 2 and 6, what is the minimizer and what is the minimum value? Which of the two will change if you add a third observation equal to 4?

# %%
observations = np.array([2.0, 6.0])      # <- edit me: try [2.0, 6.0, 4.0] or [2.0, 6.0, 40.0]

thetas = np.linspace(observations.min() - 2, observations.max() + 2, 401)
losses = np.array([np.sum((theta - observations)**2) for theta in thetas])
i = np.argmin(losses)
mean = observations.mean()
print("best theta on the grid :", round(float(thetas[i]), 4))
print("mean of the data       :", round(float(mean), 4))
print("minimum value          :", round(float(np.sum((mean - observations)**2)), 4))
print("mean squared error     :", round(float(np.mean((mean - observations)**2)), 4))

fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.plot(thetas, losses, color=BLUE, linewidth=2.4, label="L(θ), total squared error")
ax.plot([mean], [np.sum((mean - observations)**2)], marker="s", color=RED, markersize=10, linestyle="none",
        label="lowest point, at the mean")
ax.plot(observations, np.zeros_like(observations), marker="^", color="black", markersize=10, linestyle="none",
        label="observations")
ax.set_xlabel("parameter θ")
ax.set_ylabel("squared error")
ax.set_title("Total squared error is a bowl with its lowest point at the mean")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()

display(Image(filename=str(FIGURES["013_squared_error.png"])))

# %% [markdown]
# **What to notice.** The minimizer is 4, the mean; the minimum value is 8; the mean squared error is 4. Adding an observation equal to the mean leaves the minimizer and the minimum value unchanged (its residual is zero) but lowers the mean squared error. Adding the far value 40 drags the minimizer to 16: squared error gives large residuals great weight.

# %% [markdown]
# ## Step 12: what `math.isclose` decides
#
# The cell computes both float roots of `x**2 - 2*x - 1 = 0`, their residuals, and three different tests of "is the residual zero?".
#
# **Say it aloud:** "is close, with relative tolerance zero and absolute tolerance one e minus twelve."
#
# **Predict first:** will `residual == 0.0` be `True` for both roots? Will `math.isclose(residual, 0.0)` with default settings be `True` for a residual of `2.2e-16`?

# %%
abs_tol = 1e-12          # <- edit me: try 1e-17

a, b, c = 1, -2, -1
delta = b**2 - 4*a*c
for sign_choice in (+1, -1):
    root = (-b + sign_choice * math.sqrt(delta)) / (2*a)
    residual = a*root**2 + b*root + c
    print(root, residual,
          residual == 0.0,
          math.isclose(residual, 0.0, rel_tol=0.0, abs_tol=abs_tol),
          math.isclose(residual, 0.0))

# %% [markdown]
# **What to notice.** For the second root the residual is `2.220446049250313e-16`: exact equality says `False`, the absolute tolerance says `True`, and the default (relative) tolerance says `False`, because a relative allowance near zero is almost nothing. With `abs_tol = 1e-17` the middle test also turns `False`: a tolerance below the rounding level rejects a good root.

# %% [markdown]
# ## Step 13: the same mathematics, two programs
#
# The cell computes the small root of `x**2 - b*x + 1 = 0` by the textbook formula and by "one over the large root", with a 50-digit reference.
#
# **Say it aloud:** "the product of the roots is c over a."
#
# **Predict first:** the true small root is close to `1/b`. For b = 1e8, how many correct digits do you expect from the textbook formula?

# %%
exponent = 8             # <- edit me: b is 10**exponent; try 2, 5, 9

b = 10.0**exponent
root_delta = math.sqrt(b*b - 4.0)
big = (b + root_delta) / 2.0
naive = (b - root_delta) / 2.0
stable = 1.0 / big
with localcontext() as ctx:
    ctx.prec = 50
    B = Decimal(10)**exponent
    reference = (B - (B*B - 4).sqrt()) / 2
    error_naive = float(abs(Decimal(naive) - reference) / reference)
    error_stable = float(abs(Decimal(stable) - reference) / reference)
print(f"textbook formula : {naive:.16e}   relative error {error_naive:.1e}")
print(f"stable route     : {stable:.16e}   relative error {error_stable:.1e}")

display(Image(filename=str(FIGURES["013_cancellation.png"])))

# %% [markdown]
# **What to notice.** At b = 1e8 the textbook formula gives `7.45e-09` for a root that is `1.0e-08`: a relative error of 0.25, no correct digit. The stable route is right to about 16 digits. The picture shows the whole trend: the error of the subtraction grows with b, the error of the rearranged route does not.

# %% [markdown]
# ## Try it
#
# Five exercises. Work each one on paper first, then run the answer cell under it.
#
# ### Try it 1
# Complete the square for `x**2 - 12*x + 40`. What are the minimizer and the minimum value?

# %%
# Worked answer 1: half of -12 is -6, its square is 36, and 40 - 36 = 4, so the form is (x - 6)**2 + 4.
for x in (0, 5, 6, 7, 12):
    print(x, x**2 - 12*x + 40, (x - 6)**2 + 4)
print("minimizer 6, minimum value 4")

# %% [markdown]
# ### Try it 2
# For which value of `c` does `x**2 + 4*x + c = 0` have exactly one real root? What is the root?

# %%
# Worked answer 2: one root needs delta = 16 - 4*c = 0, so c = 4, and the root is -b/(2a) = -2.
for c in (3, 4, 5):
    print("c =", c, " delta =", 4**2 - 4*1*c, " roots =", solve_quadratic(1, 4, c)[1])

# %% [markdown]
# ### Try it 3
# Solve `2*x**2 + x - 6 <= 0` over the real numbers.

# %%
# Worked answer 3: delta = 1 + 48 = 49, so the roots are (-1 - 7)/4 = -2 and (-1 + 7)/4 = 3/2.
# The leading coefficient is positive, so the quadratic is at most zero between the roots: [-2, 3/2].
grid = [Fraction(n, 4) for n in range(-12, 13)]
inside = [x for x in grid if 2*x**2 + x - 6 <= 0]
print("roots:", solve_quadratic(2, 1, -6)[1])
print("grid solutions run from", min(inside), "to", max(inside))

# %% [markdown]
# ### Try it 4
# The observations are 1, 4 and 10. Find the minimizer and the minimum value of the total squared error, by hand, using `L(theta) = n*(theta - m)**2 + (Q - n*m**2)`.

# %%
# Worked answer 4: n = 3, sum = 15, mean m = 5, Q = 1 + 16 + 100 = 117, minimum value = 117 - 3*25 = 42.
ys = [1, 4, 10]
n, m, Q = len(ys), Fraction(sum(ys), len(ys)), sum(y*y for y in ys)
print("mean:", m, " Q - n*m**2 =", Q - n*m**2)
print("direct:", sum((m - y)**2 for y in ys))
print("one step away:", sum((m + 1 - y)**2 for y in ys), "= 42 + n*1**2")

# %% [markdown]
# ### Try it 5
# For `x**2 - 1e6*x + 1 = 0`, compute the small root by the textbook formula and by the stable route. How many leading digits agree?

# %%
# Worked answer 5: the true small root is 1.000000000001e-06 to 13 digits.
b = 1e6
root_delta = math.sqrt(b*b - 4.0)
naive = (b - root_delta) / 2.0
stable = 1.0 / ((b + root_delta) / 2.0)
print(f"textbook: {naive:.15e}")
print(f"stable  : {stable:.15e}")
print("relative difference:", f"{abs(naive - stable) / stable:.1e}")

# %% [markdown]
# **What to notice in the answers.** In answer 5 the two values agree in their first six digits only; the lesson's table gives the relative error of the textbook formula at b = 1e6 as `7.6e-06`. The last cell removes the temporary folder.

# %%
TMP.cleanup()
print("temporary folder removed")
