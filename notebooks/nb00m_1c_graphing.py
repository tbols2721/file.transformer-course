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
# # Notebook 0m-1C: Graphing, with every plot rebuilt from numbers you can change
#
# Companion to [Math Foundations 1C: Graphing](../tutorial/00_math_foundations_1c_graphing.md).
# The lesson's code is `code/math/graphing.py`. It holds the small computations the lesson uses (`table_of_values`, `slope`, `line_through`, `quadratic_vertex`, `quadratic_roots`, `sign_changes`, `local_extrema`, `running_mean`, `descent_steps`, `max_gap` and others) and a dictionary `TABLES` that prints every table quoted in the lesson. This notebook imports that file (nothing is copied). In each section it first shows the lesson's table, then **draws the plot again in a cell you can edit**: the function, the range of `x`, the number of sample points and the axis scale are all ordinary Python names at the top of the cell.
#
# **What you can tinker with**
# - the points on a number line and in the coordinate plane
# - the function behind a table of values, its inputs, and how many samples draw its graph
# - the two points that define a slope and a straight line
# - the coefficients of a parabola (vertex, roots and symmetry axis are recomputed and drawn)
# - the sample count near the gap of `1/x`, where a careless plot draws a line that is not there
# - the base of an exponential and its mirror-image logarithm
# - the shift, stretch and flip of a transformed graph
# - two functions whose meeting points are located from a table and then refined
# - axis limits, aspect ratio, and linear versus logarithmic axes on the same data
# - the number of samples of a sine wave (the lesson's experiment), with the measured error plotted
# - the seed and smoothing window of a training-loss curve, the start and learning rate of gradient descent, and the cells of a heatmap
#
# Every value you can change is marked `# <- edit me`. Change it and re-run that cell (`Shift+Enter`).
#
# **Run time:** about ten seconds on a laptop CPU. Figures are shown in the notebook only; nothing is written to disk.
#
# **How to use each step.** Before each code cell there is a plain-words description, a **Say it aloud** line and a **Predict first** prompt. Sketch your prediction on paper *before* you run the cell. After the cell, **What to notice** says what the picture means.

# %% [markdown]
# ## Step 0: import the lesson's code and make one helper
#
# `import graphing as g` loads the lesson's file. The helper `new_axes` makes an empty picture with a grid and with the two axes drawn through zero, so that every plot below starts the same way.
#
# **Say it aloud:** `fig, ax = plt.subplots()` is "make a figure and one set of axes; call them fig and ax". The **figure** is the whole picture; the **axes** is the rectangle the data is drawn in.

# %%
import sys
sys.path.insert(0, "../code/math")     # the lesson's script lives here

import math

import numpy as np
import matplotlib.pyplot as plt
import graphing as g
# %matplotlib inline

np.set_printoptions(precision=4, suppress=True)


def new_axes(title="", xlabel="x", ylabel="y", size=(5.2, 3.6), ax=None):
    """An empty set of axes with a light grid and both axes drawn through zero."""
    if ax is None:
        _, ax = plt.subplots(figsize=size)
    ax.axhline(0, color="#666666", lw=0.8)
    ax.axvline(0, color="#666666", lw=0.8)
    ax.grid(True, lw=0.3, color="#cccccc")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    return ax


def lesson_table(name):
    """Print the table of that name exactly as the lesson quotes it."""
    print(f"--- the lesson's table '{name}'")
    print(g.render_table(name), end="")


print("tables the lesson quotes:", ", ".join(g.TABLES))

# %% [markdown]
# **What to notice.** Each name on that list is one table in the lesson. `lesson_table("slopes")` prints it, so you can always compare the lesson's numbers with the editable version.

# %% [markdown]
# ## C.1 The number line
#
# A number line is a straight line with a marked zero. Each number is a position: positive numbers to the right of zero, negative numbers to the left. The **distance** between two positions is the absolute value of their difference.
#
# **Say it aloud:** `abs(v)` or `|v|` is "the absolute value of v": its distance from zero. `abs(b - a)` is "the distance from a to b".
#
# **Predict first:** which of the values below sits furthest from zero? What is the distance from `a` to `b`?

# %%
values = [-3, -1.5, 0, 2, 3.5]         # <- edit me: positions to mark
a, b = -3, 2                           # <- edit me: two positions whose distance is measured

for v in values:
    print(f"position {v:>5}   distance from zero {abs(v):>4}   left of zero? {v < 0}")
print(f"distance from {a} to {b}: abs({b} - ({a})) = {abs(b - a)}")

fig, ax = plt.subplots(figsize=(8, 1.6))
lo, hi = min(values + [a, b]) - 1, max(values + [a, b]) + 1
ax.axhline(0, color="black", lw=1)
ax.plot(values, [0] * len(values), "o", color="#1f5fa8")
for v in values:
    ax.text(v, 0.25, str(v), ha="center")
ax.annotate("", xy=(b, -0.35), xytext=(a, -0.35), arrowprops=dict(arrowstyle="<->", color="#c2541b"))
ax.text((a + b) / 2, -0.75, f"distance {abs(b - a)}", ha="center", color="#c2541b")
ax.set(xlim=(lo, hi), ylim=(-1, 1), yticks=[], xticks=range(math.floor(lo), math.ceil(hi) + 1))
plt.show()

# %% [markdown]
# **What to notice.** Distance is never negative, and it does not matter which end you start from: `abs(b - a)` equals `abs(a - b)`.

# %% [markdown]
# ## C.2 Two number lines make the coordinate plane
#
# Cross a horizontal number line (the **x-axis**) with a vertical one (the **y-axis**) at their zeros. The crossing point is the **origin**. A point is written `(x, y)`: first how far across, then how far up. The axes cut the plane into four **quadrants**, numbered I to IV anticlockwise from the top right.
#
# **Say it aloud:** `(3, 2)` is "the point three, two": x is three, y is two. The order matters.
#
# **Predict first:** name the quadrant of each point below. Which points are in no quadrant?

# %%
points = [(3, 2), (2, 3), (-3, 2), (-3, -2), (3, -2), (0, 4), (-2, 0)]   # <- edit me

colour_of = {"quadrant I": "#1f5fa8", "quadrant II": "#2a7f3f", "quadrant III": "#c2541b",
             "quadrant IV": "#8a3fa8", "on an axis (no quadrant)": "black"}
ax = new_axes("the coordinate plane", size=(4.6, 4.6))
for x, y in points:
    where = g.quadrant(x, y)
    print(f"({x:>2}, {y:>2})  ->  {where}")
    ax.plot(x, y, "o", color=colour_of[where])
    ax.text(x + 0.15, y + 0.15, f"({x}, {y})", fontsize=9, color=colour_of[where])
reach = max(max(abs(x), abs(y)) for x, y in points) + 1
ax.set(xlim=(-reach, reach), ylim=(-reach, reach)); ax.set_aspect("equal")
for label, (qx, qy) in zip(("I", "II", "III", "IV"), ((1, 1), (-1, 1), (-1, -1), (1, -1))):
    ax.text(qx * reach * 0.8, qy * reach * 0.8, label, fontsize=14, color="#aaaaaa", ha="center", va="center")
plt.show()

# %% [markdown]
# **What to notice.** `(3, 2)` and `(2, 3)` are different points. A point with a zero coordinate lies on an axis and belongs to no quadrant.

# %% [markdown]
# ## C.3 Plotting a point, reading a point, and the parts of a figure
#
# To plot `(x, y)`: start at the origin, move `x` across (right if positive, left if negative), then `y` up (or down). To read a point, do the reverse: drop a line to each axis. A finished figure also needs a **title**, an **x label**, a **y label** and, when there is more than one thing drawn, a **legend**.
#
# **Say it aloud:** `ax.plot(x, y, "o")` is "on these axes, plot the point x, y as a circle marker".
#
# **Predict first:** describe the walk from the origin to the point below in words.

# %%
x, y = 3, -2                           # <- edit me

across = "right" if x > 0 else "left"
up = "up" if y > 0 else "down"
print(f"({x}, {y}): start at the origin, move {across} {abs(x)}, then {up} {abs(y)}")

ax = new_axes(f"title: one point, ({x}, {y})", xlabel="x label: how far across", ylabel="y label: how far up")
ax.plot([0, x], [0, 0], "--", color="#c2541b", label=f"move {across} {abs(x)}")
ax.plot([x, x], [0, y], "--", color="#2a7f3f", label=f"then {up} {abs(y)}")
ax.plot(x, y, "o", color="#1f5fa8", label=f"the point ({x}, {y})")
ax.set(xlim=(-abs(x) - 2, abs(x) + 2), ylim=(-abs(y) - 2, abs(y) + 2))
ax.legend(title="legend"); plt.show()

# %% [markdown]
# **What to notice.** The orange dashed segment ends on the x-axis at the point's x-coordinate; the green one has the length of the y-coordinate. Reading a point off a graph is finding those two segments.

# %% [markdown]
# ## C.4 A table of values is a list of points
#
# Choose some inputs `x`. Compute `y` from each with a rule. Each row `(x, y)` of the table is one point. Matplotlib wants the x's in one list and the y's in another, **in the same order and of the same length**.
#
# **Say it aloud:** "y equals two x plus one": multiply x by two, then add one.
#
# **Predict first:** fill in the `y` column by hand for the rule and inputs below.

# %%
rule = lambda x: 2 * x + 1             # <- edit me: the rule that turns x into y
inputs = list(range(-2, 4))            # <- edit me: the x values of the table

table = g.table_of_values(rule, inputs)
for x, y in table:
    print(f"x = {x:>3}   y = {y:>4}")
xs = [p[0] for p in table]
ys = [p[1] for p in table]
print("xs =", xs)
print("ys =", ys)

ax = new_axes("a table of values, plotted as separate points")
ax.plot(xs, ys, "o")
for x, y in table:
    ax.text(x + 0.1, y, f"({x}, {y})", fontsize=8, va="top")
plt.show()

# %% [markdown]
# **What to notice.** The plot holds exactly as many markers as the table has rows. If the two lists have different lengths, Matplotlib refuses; the lesson's table below shows the message.

# %%
lesson_table("mismatch")

# %% [markdown]
# ## C.5 What a function is, and what its graph is
#
# A **function** is a rule that gives exactly **one** output for each allowed input. Its **graph** is the set of all points `(x, f(x))`. A computer cannot draw "all" points: it computes many samples and joins neighbours with straight segments.
#
# **Say it aloud:** `f(x)` is "f of x": the output of the rule f for the input x. `f(2) = 4` is "f of two equals four".
#
# **Predict first:** with only 5 samples, what will the curve of `x ** 2` look like? With 81?

# %%
f = lambda x: x ** 2                   # <- edit me: any formula in x (use np.sin, np.exp, ... for other shapes)
x_min, x_max = -2, 2                   # <- edit me: the range of inputs
few, many = 5, 81                      # <- edit me: two sample counts to compare

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
for ax, n in zip(axes, (few, many)):
    xs = np.linspace(x_min, x_max, n)
    ys = f(xs)
    new_axes(f"{n} samples joined by straight segments", ax=ax)
    ax.plot(xs, ys, "-", color="#1f5fa8")
    ax.plot(xs, ys, "o", ms=3, color="#c2541b")
    print(f"{n} samples: spacing {xs[1] - xs[0]:.4f}; first three points",
          [(round(float(a), 3), round(float(b), 3)) for a, b in zip(xs[:3], ys[:3])])
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The "curve" on the left has visible corners: it is five points and four straight segments. With enough samples the corners become too small to see. The curve was never drawn; only samples were.
#
# ### Picture: a curve that is *not* the graph of a function
#
# A circle pairs one `x` with two `y` values, so it fails the definition. The **vertical-line test**: if any vertical line meets the curve twice, the curve is not the graph of a function. Join the origin to `(x, y)` and drop a vertical line to the x-axis. The right triangle has short sides `abs(x)` and `abs(y)` and long side `radius`. The Pythagorean theorem gives `x**2 + y**2 = radius**2`, so `y**2 = radius**2 - x**2`.

# %%
radius = 2                             # <- edit me
x_test = 1                             # <- edit me: where the vertical line is drawn

angles = np.linspace(0, 2 * np.pi, 200)
ax = new_axes("vertical-line test on a circle", size=(4.2, 4.2))
ax.plot(radius * np.cos(angles), radius * np.sin(angles))
ax.axvline(x_test, color="#c2541b", ls="--")
if abs(x_test) < radius:
    y_top = math.sqrt(radius ** 2 - x_test ** 2)
    ax.plot([x_test, x_test], [y_top, -y_top], "o", color="#c2541b")
    print(f"x = {x_test} pairs with y = {y_top:.4f} and with y = {-y_top:.4f}: two outputs, so not a function")
else:
    print(f"the line x = {x_test} misses or only touches the circle; move it inside the circle")
ax.set_aspect("equal"); plt.show()

# %% [markdown]
# ## C.6 Lists, arrays and sample grids
#
# A Python **list** and a NumPy **array** both hold numbers in order, but arithmetic treats them differently: `list * 2` repeats the list; `array * 2` doubles every entry. Two functions build evenly spaced inputs: `np.linspace(start, stop, n)` gives exactly `n` points **including both ends**; `np.arange(start, stop, step)` walks in steps and **leaves the stop out**.
#
# **Say it aloud:** `np.linspace(0, 4, 5)` is "linspace zero to four, five points".
#
# **Predict first:** what is the spacing of `np.linspace(start, stop, n)` below? (It is not `(stop - start) / n`.)

# %%
start, stop, n = 0, 5, 5               # <- edit me

grid = np.linspace(start, stop, n)
print(f"np.linspace({start}, {stop}, {n}) = {grid}")
print(f"spacing = (stop - start) / (n - 1) = {(stop - start) / (n - 1)}   <- n points make n - 1 gaps")
print(f"np.arange({start}, {stop}, 1)    = {np.arange(start, stop, 1)}   <- the stop value is left out")
print()
lesson_table("grids")

# %% [markdown]
# **What to notice.** `n` fence posts make `n - 1` gaps. The last two lines of the lesson's table show why `np.arange` with a fractional step is risky: floating-point rounding can add an unexpected extra point. Prefer `np.linspace` for plotting grids.

# %% [markdown]
# ## C.7 Slope: rise over run from two points
#
# The **slope** between two points is how much `y` changes (the **rise**) divided by how much `x` changes (the **run**). Positive slope goes uphill from left to right, negative goes downhill, zero is flat, and a vertical line has no slope because the run is zero.
#
# **Say it aloud:** "slope equals rise over run equals y two minus y one, over x two minus x one."
#
# **Predict first:** compute rise, run and slope for the two points below.

# %%
p = (1, 3)                             # <- edit me
q = (4, 9)                             # <- edit me (make the x's equal to see a vertical line)

rise, run = q[1] - p[1], q[0] - p[0]
s = g.slope(p, q)
print(f"rise = {q[1]} - {p[1]} = {rise}   run = {q[0]} - {p[0]} = {run}   slope =",
      "undefined (run is 0)" if s is None else f"{rise} / {run} = {s}")

ax = new_axes(f"slope from {p} to {q}")
ax.plot([p[0], q[0]], [p[1], q[1]], "o-", color="#1f5fa8")
ax.plot([p[0], q[0]], [p[1], p[1]], "--", color="#c2541b")
ax.plot([q[0], q[0]], [p[1], q[1]], "--", color="#2a7f3f")
ax.text((p[0] + q[0]) / 2, p[1], f"run = {run}", color="#c2541b", va="top", ha="center")
ax.text(q[0], (p[1] + q[1]) / 2, f" rise = {rise}", color="#2a7f3f")
plt.show()
print()
lesson_table("slopes")

# %% [markdown]
# **What to notice.** The slope is the height of the green side divided by the length of the orange side. Swap `p` and `q`: rise and run both change sign, and the slope stays the same. The last lines of the lesson's table warn that `//` (floor division) silently gives a wrong slope; use `/`.

# %% [markdown]
# ## C.8 The equation of a straight line
#
# Every non-vertical line is `y = m x + b`. `m` is the slope. `b` is the **y-intercept**: the value of `y` where `x = 0`. Given two points, compute `m` from them, then `b = y1 - m * x1`.
#
# **Say it aloud:** "y equals m x plus b": slope times x, plus the intercept.
#
# **Predict first:** find `m` and `b` for the line through the two points below. Where does it cross each axis?

# %%
p = (1, 3)                             # <- edit me
q = (4, 9)                             # <- edit me (different x values)
x_min, x_max = -3, 6                   # <- edit me: how much of the line to draw

m, b = g.line_through(p, q)
print(f"slope m = ({q[1]} - {p[1]}) / ({q[0]} - {p[0]}) = {m}")
print(f"intercept b = {p[1]} - {m} * {p[0]} = {b}")
print(f"equation: y = {m} x + {b};   check the second point: {m} * {q[0]} + {b} = {m * q[0] + b}")
xi = g.x_intercept(m, b)
print(f"y-intercept: (0, {b})    x-intercept:", "none (the line is horizontal)" if xi is None else f"({xi}, 0)")

xs = np.linspace(x_min, x_max, 2)      # two points are enough to draw a straight line
ax = new_axes(f"y = {m:g} x + {b:g}")
ax.plot(xs, m * xs + b)
ax.plot(*zip(p, q), "o", label="the two given points")
ax.plot(0, b, "s", label=f"y-intercept (0, {b:g})")
if xi is not None:
    ax.plot(xi, 0, "^", label=f"x-intercept ({xi:g}, 0)")
ax.legend(); plt.show()

# %% [markdown]
# **What to notice.** Change only `b` in your head: the line slides up or down without turning. Change only `m`: it turns about the point `(0, b)`.

# %% [markdown]
# ## C.9 Reading a graph: crossings, rises, falls and turns
#
# Reading a graph means answering four questions. Where does it **meet the x-axis** (output zero, by crossing or touching)? Where is it **rising** and where **falling**? Where does it **turn** (a hilltop or a valley)? The lesson's helpers give clues from a table: `sign_changes` looks for a zero or opposite signs between neighbours; `local_extrema` looks for a row higher or lower than both neighbours. Opposite signs imply a zero between rows only if the function is defined and continuous throughout that interval, with no gap or jump. Rising samples do not prove that the function rises between them.
#
# **Say it aloud:** "the graph crosses the axis between x equals one point five and x equals two" means the output changes sign there.
#
# **Predict first:** for `x ** 3 - 3 * x`, how many times does the graph cross the x-axis between -2.5 and 2.5?

# %%
f = lambda x: x ** 3 - 3 * x           # <- edit me
x_min, x_max, n = -2.5, 2.5, 11        # <- edit me: table range and number of rows

xs = [x_min + (x_max - x_min) * i / (n - 1) for i in range(n)]
ys = [f(x) for x in xs]
crossings, turns = g.sign_changes(xs, ys), g.local_extrema(xs, ys)
for kind, left, right in crossings:
    print(f"meets the x-axis at x = {left}" if kind == "at" else f"opposite signs between x = {left} and x = {right}; check continuity")
for kind, x, y in turns:
    print(("higher than both neighbouring rows" if kind == "max" else "lower than both neighbouring rows") + f": y = {y} at x = {x}")

fine = np.linspace(x_min, x_max, 400)
ax = new_axes("reading a graph", size=(6, 3.8))
ax.plot(fine, f(fine), color="#999999", label="the curve (400 samples)")
for i in range(n - 1):
    ax.plot(xs[i:i + 2], ys[i:i + 2], color="#2a7f3f" if ys[i + 1] > ys[i] else "#c2541b", lw=2.5)
ax.plot(xs, ys, "o", color="black", ms=3)
for kind, x, y in turns:
    ax.annotate("candidate hilltop" if kind == "max" else "candidate valley", (x, y), textcoords="offset points",
                xytext=(0, 10 if kind == "max" else -16), ha="center")
ax.plot([], [], color="#2a7f3f", lw=2.5, label="rise from row to row")
ax.plot([], [], color="#c2541b", lw=2.5, label="fall from row to row")
ax.legend(fontsize=8); plt.show()
print()
lesson_table("reading")

# %% [markdown]
# **What to notice.** A zero at a row can be a crossing or a touch. For a continuous function, opposite signs bracket at least one zero between rows. Raise `n` to inspect the interval. A candidate turn found in a table is higher or lower than its neighbouring *rows*; it need not locate the curve's true turn. C.9 in the lesson uses algebra to confirm the turns of this particular cubic.

# %% [markdown]
# ## C.10 Parabolas: vertex, symmetry and roots
#
# The graph of `y = a x**2 + b x + c`, with `a != 0`, is a **parabola**. It opens upward when `a > 0` and downward when `a < 0`. To see why it turns, rewrite `x**2 - 2*x - 3` as `(x - 1)**2 - 4`. The square is smallest at `x = 1`, so the lowest output is `-4`. In general, completing the square gives `a * (x + b/(2*a))**2 + c - b*b/(4*a)`. Its turning point is the **vertex**, at `x = -b / (2a)`, where the squared part is zero. The graph is a mirror image of itself across the vertical line through the vertex. The **roots** are where it meets the x-axis by crossing or touching it.
#
# **Say it aloud:** "y equals a x squared plus b x plus c". "The vertex is at x equals minus b over two a."
#
# **Predict first:** for the coefficients below, find the vertex and the roots by hand.

# %%
a, b, c = 1, -2, -3                    # <- edit me (a must not be 0; try a = -1, or c = 5)

xv, yv = g.quadratic_vertex(a, b, c)
roots = g.quadratic_roots(a, b, c)
print(f"vertex: x = -({b}) / (2 * {a}) = {xv},  y = {yv}")
print("roots:", roots if roots else "none (the parabola never reaches the x-axis)")
print("y-intercept (x = 0):", c, "   opens", "upward" if a > 0 else "downward")
for k in (1, 2):
    left, right = xv - k, xv + k
    print(f"symmetry: f({left}) = {a * left ** 2 + b * left + c}   f({right}) = {a * right ** 2 + b * right + c}")

half_width = max(3.0, *(abs(r - xv) + 1 for r in roots)) if roots else 3.0
xs = np.linspace(xv - half_width, xv + half_width, 200)
ax = new_axes(f"y = {a} x^2 + {b} x + {c}")
ax.plot(xs, a * xs ** 2 + b * xs + c)
ax.axvline(xv, color="#c2541b", ls="--", label=f"axis of symmetry x = {xv:g}")
ax.plot(xv, yv, "o", color="#c2541b", label=f"vertex ({xv:g}, {yv:g})")
if roots:
    ax.plot(roots, [0] * len(roots), "s", color="#2a7f3f", label="roots " + ", ".join(f"{r:g}" for r in roots))
ax.legend(fontsize=8); plt.show()

# %% [markdown]
# **What to notice.** The two roots sit at equal distances either side of the dashed line, so the vertex's x is their average. Raise `c` until the roots disappear: the whole curve has moved above the axis.

# %% [markdown]
# ## C.11 Absolute value and square root
#
# `|x|` makes a V with its corner at the origin. `sqrt(x)` exists (as a real number) only for `x >= 0`, rises quickly at first and then ever more slowly.
#
# **Say it aloud:** `|x|` is "the absolute value of x"; `sqrt(x)` is "the square root of x".
#
# **Predict first:** what does NumPy do with the square root of a negative input?

# %%
x_min, x_max, n = -4, 9, 261           # <- edit me

xs = np.linspace(x_min, x_max, n)
allowed = xs >= 0                      # True where the square root is defined
ax = new_axes("|x| and sqrt(x)", size=(6, 3.6))
ax.plot(xs, np.abs(xs), label="|x|")
ax.plot(xs[allowed], np.sqrt(xs[allowed]), label="sqrt(x), drawn only where x >= 0")
ax.legend(); plt.show()
print(f"{int(allowed.sum())} of the {n} samples have x >= 0; the others have no real square root")
try:
    math.sqrt(-1)
except ValueError as error:
    print("math.sqrt(-1) -> ValueError:", error)
with np.errstate(invalid="ignore"):
    print("np.sqrt(-1.0) ->", np.sqrt(-1.0), " (NumPy returns 'not a number' instead of stopping)")

# %% [markdown]
# **What to notice.** The square-root curve simply starts at `x = 0`; there is nothing to its left. `math.sqrt` raises an error for a negative input, but NumPy returns `nan` and carries on, so select the allowed inputs yourself, as the cell does with `allowed`.

# %% [markdown]
# ## C.12 The graph of 1/x: a gap and two asymptotes
#
# `1 / x` is not defined at `x = 0`. Near zero the outputs become huge: positive just to the right, negative just to the left. The graph has two separate branches and never touches either axis; those lines are its **asymptotes**. A horizontal asymptote describes the output approached as the input tends to positive or negative infinity; other graphs can cross their horizontal asymptote at finite inputs. A plotting program does not know about the gap: it joins the last sample on the left to the first on the right with a straight segment that is **not part of the graph**.
#
# **Say it aloud:** "one over x". "As x approaches zero from the right, one over x grows without bound."
#
# **Predict first:** with an even number of samples from -2 to 2, is `x = 0` itself one of them? What will the plot on the left show near zero?

# %%
x_min, x_max, n = -2, 2, 20            # <- edit me (try n = 21: now x = 0 is a sample)
y_limit = 10                           # <- edit me: how much of the y-axis to show

xs = np.linspace(x_min, x_max, n)
with np.errstate(divide="ignore"):
    ys = 1 / xs
nearest = np.argsort(np.abs(xs))[:2]
print("the two samples nearest 0:", xs[sorted(nearest)], " their reciprocals:", ys[sorted(nearest)])

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
new_axes("careless: one line through every sample", ax=axes[0])
axes[0].plot(xs, ys, "o-", ms=3)
new_axes("honest: each branch drawn separately", ax=axes[1])
for side in (xs < 0, xs > 0):
    fine = np.linspace(xs[side].min(), xs[side].max(), 400)
    fine = fine[np.abs(fine) > 1 / (4 * y_limit)]
    axes[1].plot(fine, 1 / fine, color="#1f5fa8")
for ax in axes:
    ax.set_ylim(-y_limit, y_limit)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The steep segment through the origin on the left exists only because two samples on opposite sides of the gap were joined. The honest plot draws the negative inputs and the positive inputs as two separate lines.

# %% [markdown]
# ## C.13 Exponentials and logarithms mirror each other
#
# `y = base ** x` asks "what do I get when I raise the base to the power x?". `x = log_base(y)` asks the reverse: "to which power must I raise the base to get y?". The base must be positive and different from 1. Each undoes the other, so the graph of one is the graph of the other with the roles of x and y swapped: a mirror image across the line `y = x`. Both functions increase for a base greater than 1 and decrease for a base between 0 and 1.
#
# **Say it aloud:** `2 ** x` is "two to the x". `math.log2(8)` is "log base two of eight", which is three because two to the three is eight.
#
# **Predict first:** the exponential passes through `(0, 1)`. Which point must the logarithm pass through?

# %%
base = 2                               # <- edit me (try 10, math.e, 0.5)
x_min, x_max = -2, 3                   # <- edit me
if base <= 0 or base == 1:
    raise ValueError("choose a positive base different from 1")

for x in range(math.ceil(x_min), math.floor(x_max) + 1):
    y = base ** x
    print(f"x = {x:>2}   {base:g}**x = {y:<8g}  log base {base:g} of {y:g} = {math.log(y, base):g}")

xs = np.linspace(x_min, x_max, 200)
ys = base ** xs
ax = new_axes("an exponential and its logarithm", size=(4.8, 4.8))
ax.plot(xs, ys, label=f"y = {base:g}**x")
ax.plot(ys, xs, label=f"y = log base {base:g} of x")       # the same points with x and y swapped
lo, hi = min(x_min, ys.min()), max(x_max, ys.max())
ax.plot([lo, hi], [lo, hi], "--", color="#999999", label="mirror line y = x")
ax.set(xlim=(lo, hi), ylim=(lo, hi)); ax.set_aspect("equal")
ax.legend(fontsize=8); plt.show()

# %% [markdown]
# **What to notice.** The logarithm curve was drawn with no logarithm at all: `ax.plot(ys, xs)` only swaps the two lists. The logarithm has no points with `x <= 0`, because no power of a positive base is zero or negative.

# %% [markdown]
# ## C.14 Transformations: shift, stretch and flip
#
# Starting from a graph `y = f(x)`:
# - `f(x) + k` moves it **up** by `k`;
# - `f(x - h)` moves it **right** by `h` (the minus sign surprises everyone once);
# - `s * f(x)` **stretches** it vertically by the factor `s`;
# - `-f(x)` **flips** it over the x-axis.
#
# **Say it aloud:** `f(x - 3)` is "f of x minus three": the graph of f moved three to the right.
#
# **Predict first:** where is the lowest point of `f(x - h) + k` for the values below?

# %%
f = lambda x: x ** 2                   # <- edit me: the starting function
k = 2                                  # <- edit me: shift up
h = 3                                  # <- edit me: shift right
s = 2                                  # <- edit me: vertical stretch
x_min, x_max = -4, 7                   # <- edit me

xs = np.linspace(x_min, x_max, 300)
ax = new_axes("transformations of one graph", size=(6.4, 4))
ax.plot(xs, f(xs), color="black", lw=2, label="f(x)")
ax.plot(xs, f(xs) + k, label=f"f(x) + {k}: up {k}")
ax.plot(xs, f(xs - h), label=f"f(x - {h}): right {h}")
ax.plot(xs, s * f(xs), label=f"{s} * f(x): stretched")
ax.plot(xs, -f(xs), label="-f(x): flipped")
ax.plot(xs, f(xs - h) + k, "--", label=f"f(x - {h}) + {k}: right {h}, up {k}")
ax.set_ylim(-12, 20); ax.legend(fontsize=8, ncol=2); plt.show()
both = f(xs - h) + k
print(f"lowest sampled point of f(x - {h}) + {k}: x = {xs[np.argmin(both)]:.2f}, y = {both.min():.2f}")

# %% [markdown]
# **What to notice.** `f(x - h)` moves right because the new graph needs an input `h` larger to produce the output the old graph produced. Everything done *outside* `f` acts vertically; everything done *inside* acts horizontally, and in the opposite direction to the sign.

# %% [markdown]
# ## C.15 Where two graphs meet
#
# Two graphs meet where they have the same `y` for the same `x`, that is, where the **difference** of the two functions is zero. In a table, look for a row where the difference is 0, or two neighbouring rows where the difference changes sign. Before using a sign change, establish from the formulas that the difference is defined and continuous throughout the interval. C.12's `1/x` changes sign across zero but has no root. Under the continuity condition, narrow the interval by halving it again and again (**bisection**). The code below assumes that condition; sampled values alone cannot check it.
#
# **Say it aloud:** "f of x equals g of x" is the same question as "f of x minus g of x equals zero".
#
# **Predict first:** at how many points do the parabola and the line below meet?

# %%
f1 = lambda x: x ** 2 - 1              # <- edit me
f2 = lambda x: x + 1                   # <- edit me (try f2 = lambda x: 0 * x + 1, a horizontal line)
x_min, x_max, n = -3, 3, 7             # <- edit me: the table's range and number of rows

xs = [x_min + (x_max - x_min) * i / (n - 1) for i in range(n)]
diff = [f1(x) - f2(x) for x in xs]
meetings = []
for kind, left, right in g.sign_changes(xs, diff):
    if kind == "between":
        for _ in range(40):            # bisection: keep the half in which the sign still changes
            mid = (left + right) / 2
            if (f1(left) - f2(left)) * (f1(mid) - f2(mid)) <= 0:
                right = mid
            else:
                left = mid
    meetings.append((left + right) / 2)
    print(f"{kind} table rows: the graphs meet at x = {meetings[-1]:.6f}, y = {f1(meetings[-1]):.6f}")
if not meetings:
    print("no sign change of the difference in this table: no meeting point found in this range")

fine = np.linspace(x_min, x_max, 300)
ax = new_axes("where two graphs meet", size=(5.6, 3.8))
ax.plot(fine, f1(fine), label="f1"); ax.plot(fine, f2(fine), label="f2")
ax.plot(fine, f1(fine) - f2(fine), ":", color="#999999", label="difference f1 - f2")
ax.plot(meetings, [f1(x) for x in meetings], "o", color="black", label="meeting points")
ax.plot(meetings, [0] * len(meetings), "x", color="#999999")
ax.legend(fontsize=8); plt.show()

# %% [markdown]
# **What to notice.** Every meeting point sits directly above (or below) a place where the dotted difference curve meets zero. A touch can give a root without a sign change. A table with too few rows can also miss a pair of crossings that lie between the same two rows: lower `n` to 2 and see the points disappear.

# %% [markdown]
# ## C.16 Scale and honesty: axis limits and aspect ratio
#
# The same numbers can be made to look dramatic or dull by choosing where the y-axis starts. Neither choice is forbidden, but the reader must be able to see which was made, and the words must match the size of the change.
#
# **Say it aloud:** "from ninety to ninety-two is two percentage points."
#
# **Predict first:** the accuracy rises by the same amount in both panels. Which panel will make it look larger?

# %%
weeks = [1, 2, 3, 4, 5]                          # <- edit me
accuracy = [90.0, 90.5, 91.0, 91.5, 92.0]        # <- edit me
zoomed_limits = (89.9, 92.1)                     # <- edit me: the y-range of the left panel
full_limits = (0, 100)                           # <- edit me: the y-range of the right panel

change = accuracy[-1] - accuracy[0]
print(f"change: {change} percentage points; relative change: {100 * change / accuracy[0]:.2f} %")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for ax, limits, title in zip(axes, (zoomed_limits, full_limits), ("zoomed y-axis", "y-axis from zero")):
    ax.plot(weeks, accuracy, "o-")
    ax.set(ylim=limits, title=f"{title}: {limits}", xlabel="week", ylabel="accuracy (%)", xticks=weeks)
    ax.grid(True, lw=0.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Both panels are correct. The zoomed one is the right choice for seeing a small steady trend; the full one is the right choice for judging how large the change is against the whole scale. Always read the numbers on the axis before you read the shape.
#
# ### Picture: aspect ratio changes how steep a line looks
#
# With unequal units on the two axes, a slope-1 line need not look like a 45-degree line.

# %%
m = 1                                  # <- edit me: the slope
fig, axes = plt.subplots(1, 2, figsize=(9, 3))
xs = np.linspace(0, 10, 2)
for ax, aspect in zip(axes, ("auto", "equal")):
    ax.plot(xs, m * xs); ax.set_aspect(aspect); ax.grid(True, lw=0.3)
    ax.set_title(f"y = {m} x with aspect = '{aspect}'")
plt.tight_layout(); plt.show()
print(f"the slope is {m} in both panels; only with aspect 'equal' does one unit of x take the same length as one unit of y")

# %% [markdown]
# ## C.17 Linear and logarithmic axes
#
# On a **linear** axis equal distances mean equal *differences* (10, 20, 30). On a **logarithmic** axis equal distances mean equal *ratios* (1, 10, 100). Data that multiplies by a constant factor each step looks like a hockey stick on a linear axis and like a straight line on a log axis.
# The logarithm power rule explains why: if `u = log10(b)`, then `b = 10**u` and `b**x = 10**(u*x)`. Its logarithm is the exponent `u*x`, so `log10(b**x) = x*log10(b)` for positive `b`.
#
# **Say it aloud:** "on a log axis, each tick is ten times the one before."
#
# **Predict first:** on a logarithmic y-axis, what shape will `2 ** x` have? What shape will `x ** 2` have?

# %%
growth = lambda x: 2.0 ** x            # <- edit me: something that multiplies (try 1.5 ** x, or 1000 * 0.5 ** x)
other = lambda x: x ** 2 + 1.0         # <- edit me: something that does not
x_min, x_max = 0, 10                   # <- edit me
y_scales = ("linear", "log")           # <- edit me: try ("log", "symlog") or add xscale below

xs = np.linspace(x_min, x_max, 101)
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
for ax, scale in zip(axes, y_scales):
    ax.plot(xs, growth(xs), label="growth(x)")
    ax.plot(xs, other(xs), label="other(x)")
    ax.set(yscale=scale, title=f"y-axis: {scale}", xlabel="x")
    ax.grid(True, which="both", lw=0.3); ax.legend()
plt.tight_layout(); plt.show()
for x in range(x_min, x_max + 1, 2):
    print(f"x = {x:>2}   growth = {growth(x):>8g}   log10(growth) = {math.log10(growth(x)):.3f}")

# %% [markdown]
# **What to notice.** In the printed column, `log10(growth)` goes up by the same amount each row: that constant step is the straight line on the log axis. A log axis cannot show zero or negative values; it has no place to put them.

# %% [markdown]
# ## C.18 and the Do block: too few sample points draw the wrong picture
#
# A plot joins samples by straight segments. If the samples are too far apart, the picture can be badly wrong, and nothing warns you. The lesson's experiment samples a sine wave over two full cycles with `n` points and measures the largest vertical **gap** between the true curve and the drawn segments (`g.max_gap`). Theory gives a ceiling for that gap, `h**2 / 8` for spacing `h` (`g.interpolation_bound`).
# An unchanged picture after refinement does not prove accuracy: both grids can miss the same wiggles (aliasing). Also shift the samples and use the error bound where its assumptions apply.
#
# **Say it aloud:** "sine of x, sampled at n evenly spaced points from zero to four pi."
#
# **Predict first:** with 5 samples from 0 to 4π, what will the plot of `sin(x)` look like? What about 6?

# %%
sample_counts = [5, 6, 12, 60]         # <- edit me: one panel per count
phase = 0.0                            # <- edit me: shifts the wave sideways (try 1.0)

fine = np.linspace(0, 4 * np.pi, 800)
fig, axes = plt.subplots(1, len(sample_counts), figsize=(3.4 * len(sample_counts), 2.8), sharey=True)
for ax, n in zip(np.atleast_1d(axes), sample_counts):
    xs = np.linspace(0, 4 * np.pi, n)
    ax.plot(fine, np.sin(fine + phase), color="#bbbbbb", label="true curve")
    ax.plot(xs, np.sin(xs + phase), "o-", ms=3, color="#c2541b", label="what gets drawn")
    ax.set_title(f"{n} samples", fontsize=10); ax.grid(True, lw=0.3)
    print(f"n = {n:>3}: largest gap between drawing and truth = {g.max_gap(n, phase):.4f}   "
          f"theory's ceiling h^2/8 = {g.interpolation_bound(n):.4f}")
np.atleast_1d(axes)[0].legend(fontsize=7); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** With 5 samples and `phase = 0` every sample lands where the sine is zero, so the drawing is a flat line: a wave drawn as no wave at all. The gap is about as large as the wave itself. Compare the two printed columns: the measured gap never exceeds the ceiling, and the two come close together once the spacing is small.
#
# ### Picture: how fast does the error shrink as samples are added?
#
# The lesson's experiment repeats the measurement for several random phases (one per seed).

# %%
points = [5, 9, 17, 33, 65, 129, 257]  # <- edit me
seeds = [0, 1, 2]                      # <- edit me

rows = g.experiment_rows(points, seeds)
fig, ax = plt.subplots(figsize=(5.6, 3.6))
ax.loglog([r["points"] for r in rows], [r["gap"] for r in rows], "o", label="measured gap (one dot per seed)")
ax.loglog(points, [g.interpolation_bound(n) for n in points], "--", label="ceiling h^2 / 8")
ax.set(xlabel="number of sample points", ylabel="largest gap", title="log-log axes")
ax.grid(True, which="both", lw=0.3); ax.legend(fontsize=8); plt.show()
worst = {n: max(r["gap"] for r in rows if r["points"] == n) for n in points}
for small, large in zip(points, points[1:]):
    print(f"{small:>4} -> {large:>4} points: worst gap {worst[small]:.5f} -> {worst[large]:.5f}   (divided by {worst[small] / worst[large]:.2f})")

# %% [markdown]
# **What to notice.** Once there are enough points, halving the spacing divides the gap by about four: the gap behaves like the *square* of the spacing, which on log-log axes is a straight line of slope -2 parallel to the dashed ceiling. The measured dots stay below the ceiling.

# %% [markdown]
# ## C.19 Scatter, line, bar and histogram: four questions
#
# Choose the chart by the question:
# - **scatter**: how do two measured quantities relate, one dot per item?
# - **line**: how does one quantity change along an ordered axis such as time or training step?
# - **bar**: how large is a number for each named category?
# - **histogram**: how are many values of one quantity spread out?
#
# **Say it aloud:** "a histogram counts how many values fall into each bin."
#
# **Predict first:** which word of the sentence gets the tallest bar? Which histogram bin will be fullest for values drawn around zero?

# %%
sentence = "the cat sat on the mat the end"   # <- edit me
seed, how_many = 1, 200                       # <- edit me: the random values of the histogram
edges = [-3, -2, -1, 0, 1, 2, 3]              # <- edit me: bin edges

rng = np.random.default_rng(seed)
values = rng.normal(0, 1, how_many)
counts = g.word_counts(sentence)
in_bins = g.histogram_counts(values, edges)
print("bar data (word counts):", counts)
for left, right, c in zip(edges[:-1], edges[1:], in_bins):
    closing = "]" if right == edges[-1] else ")"
    print(f"bin [{left:>2}, {right:>2}{closing}: {c}")
print("values outside the bins:", how_many - sum(in_bins))

xs_sc = rng.uniform(0, 10, 40)
fig, axes = plt.subplots(1, 4, figsize=(13, 3))
axes[0].scatter(xs_sc, 2 * xs_sc + rng.normal(0, 3, 40)); axes[0].set_title("scatter: two quantities per item")
axes[1].plot(range(30), np.cumsum(rng.normal(0, 1, 30))); axes[1].set_title("line: change along an ordered axis")
axes[2].bar(list(counts), list(counts.values())); axes[2].set_title("bar: one number per category")
axes[3].hist(values, bins=edges, edgecolor="white"); axes[3].set_title("histogram: spread of one quantity")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** A bar chart's x-axis holds *names* in no numeric order; a histogram's x-axis is a number line cut into bins. Each bin includes its left edge; only the final bin also includes its right edge. The manual counts and Matplotlib use this same rule. Change `edges` to a finer or coarser list and the same 200 values tell a visibly different story, so always state the bins.

# %% [markdown]
# ## C.20 Reading a training-loss curve
#
# A loss curve plots the loss (how wrong the model is) against the training step. The raw curve is noisy. A **running mean** averages the last `window` values to show the trend. The lesson uses an openly synthetic curve from `g.synthetic_loss`: a falling exponential plus random noise.
#
# **Say it aloud:** "the running mean with window ten averages the last ten losses."
#
# **Predict first:** will the lowest *raw* loss occur at the last step? Will the smoothed curve start at step 0?

# %%
steps, seed = 200, 0                   # <- edit me
window = 10                            # <- edit me: try 1, 3, 50
y_scale = "linear"                     # <- edit me: "linear" or "log"

loss = g.synthetic_loss(steps, seed)
smooth = g.running_mean(loss, window)
print(f"first raw losses: {[round(v, 4) for v in loss[:3]]} ... last: {loss[-1]:.4f}")
print(f"lowest raw loss: {min(loss):.4f} at step {loss.index(min(loss))}  (the last step is {steps - 1})")
print(f"running mean has {len(smooth)} values, the first at step {window - 1}; its lowest value: {min(smooth):.4f}")
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(range(steps), loss, color="#bbbbbb", label="raw loss")
ax.plot(range(window - 1, steps), smooth, color="#c2541b", label=f"running mean, window {window}")
ax.set(xlabel="training step", ylabel="loss", yscale=y_scale, title="a (synthetic) training-loss curve")
ax.grid(True, which="both", lw=0.3); ax.legend(); plt.show()

# %% [markdown]
# **What to notice.** The lowest raw value is a lucky noise dip, not the model's true level; quote the smoothed value instead. The smoothed curve starts late (it needs a full window) and lags behind fast changes: with a large window the early steep drop is smeared out.

# %% [markdown]
# ## C.21 Activation curves: sigmoid, tanh and ReLU
#
# Three functions used inside neural networks. **Sigmoid** squeezes any input into the interval from 0 to 1. **tanh** squeezes into -1 to 1. **ReLU** returns 0 for negative inputs and the input itself otherwise.
#
# **Say it aloud:** "sigmoid of x equals one over one plus e to the minus x." "ReLU of x is the maximum of zero and x."
#
# **Predict first:** what is the value of each function at `x = 0`?

# %%
x_min, x_max = -6, 6                   # <- edit me
probe = 0.0                            # <- edit me: the input whose three outputs are printed

xs = np.linspace(x_min, x_max, 241)
curves = {"sigmoid": [g.sigmoid(x) for x in xs], "tanh": np.tanh(xs), "ReLU": [g.relu(x) for x in xs]}
fig, axes = plt.subplots(1, 3, figsize=(11, 3))
for ax, (name, ys) in zip(axes, curves.items()):
    new_axes(name, ax=ax); ax.plot(xs, ys)
plt.tight_layout(); plt.show()
print(f"at x = {probe}: sigmoid = {g.sigmoid(probe):.4f}, tanh = {math.tanh(probe):+.4f}, relu = {g.relu(probe)}")
print()
lesson_table("activations")

# %% [markdown]
# **What to notice.** Sigmoid and tanh flatten out for large inputs of either sign (they **saturate**); ReLU never flattens on the positive side and has a corner at zero. Note the different y-axis ranges of the three panels before comparing their shapes.

# %% [markdown]
# ## C.22 A loss-landscape slice with gradient-descent steps
#
# The loss here depends on one number `w`: `loss = (w - 3) ** 2`. Its slope at `w` is `2 * (w - 3)`. **Gradient descent** repeats one update: `w = w - lr * slope`. A positive slope means "uphill to the right", so the update moves left; a negative slope moves right.
#
# **Say it aloud:** "w becomes w minus the learning rate times the slope."
#
# **Predict first:** starting at `w = 0` with learning rate 0.25, where is `w` after one step? Does it ever overshoot 3?

# %%
w0 = 0.0                               # <- edit me: starting value
lr = 0.25                              # <- edit me: learning rate (try 0.9, 1.0, 1.1)
steps = 6                              # <- edit me

rows = g.descent_steps(w0, lr, steps)
print("step        w        loss     slope")
for step, w, loss_value, slope_value in rows:
    print(f"{step:>4}  {w:>8.5f}  {loss_value:>10.6f}  {slope_value:>8.4f}")
ws = [r[1] for r in rows]
reach = max(3.5, max(abs(w - 3) for w in ws) + 0.5)
grid = np.linspace(3 - reach, 3 + reach, 200)
ax = new_axes("gradient descent on (w - 3)^2", xlabel="w", ylabel="loss", size=(6, 3.6))
ax.plot(grid, [g.descent_loss(w) for w in grid], color="#999999")
ax.plot(ws, [g.descent_loss(w) for w in ws], "o-", color="#c2541b")
for step, w, loss_value, _ in rows:
    ax.annotate(str(step), (w, loss_value), textcoords="offset points", xytext=(4, 6), fontsize=8)
plt.show()

# %% [markdown]
# **What to notice.** Each step moves `w` by `lr` times the slope, and the slope shrinks as `w` nears 3, so the steps get shorter by themselves. With a learning rate above 1 on this particular curve, each step lands further from 3 than it started: the loss grows instead of falling.

# %% [markdown]
# ## C.23 A heatmap of a small matrix
#
# A **heatmap** draws a table of numbers as a grid of coloured cells. Row `i`, column `j` of the table becomes the cell in row `i` (counted from the top), column `j`. The lesson's example is a small table of attention weights: each row says how one token spreads its attention over the tokens.
#
# **Say it aloud:** `weights[2, 1]` is "weights at row two, column one".
#
# **Predict first:** each row of the lesson's table sums to what? Why is the upper-right triangle all zeros?

# %%
tokens = list(g.HEATMAP_TOKENS)        # <- edit me: the labels
weights = g.HEATMAP_WEIGHTS.copy()     # <- edit me: e.g. weights[3] = [0.25, 0.25, 0.25, 0.25]
colour_map = "Blues"                   # <- edit me: try "viridis", "gray"
i, j = 2, 1                            # <- edit me: the cell that is read out

print("shape (rows, columns):", weights.shape)
for r, token in enumerate(tokens):
    print(f"row {r} {token:>5}: {weights[r]}   row sum = {weights[r].sum():.2f}")
print(f"cell [{i}, {j}] = {weights[i, j]}: row '{tokens[i]}' puts {weights[i, j]} of its weight on column '{tokens[j]}'")
fig, ax = plt.subplots(figsize=(4.2, 3.6))
im = ax.imshow(weights, cmap=colour_map, vmin=0, vmax=1)
for r in range(weights.shape[0]):
    for c in range(weights.shape[1]):
        ax.text(c, r, f"{weights[r, c]:.2f}", ha="center", va="center", color="white" if weights[r, c] > 0.5 else "black")
ax.set(xticks=range(len(tokens)), xticklabels=tokens, yticks=range(len(tokens)), yticklabels=tokens,
       xlabel="column: the token looked at", ylabel="row: the token looking")
plt.colorbar(im, ax=ax, label="weight"); plt.show()

# %% [markdown]
# **What to notice.** A heatmap needs a **colour bar**, or the colours mean nothing. Row 0 is at the *top*, unlike an ordinary graph where larger `y` is higher. The zeros above the diagonal say that a token puts no weight on tokens that come after it.

# %% [markdown]
# ## C.24 Before you share a graph: a checklist, applied in code
#
# The lesson ends with a checklist. The cell below draws one finished figure and then asks Matplotlib itself whether each item is present.
#
# **Predict first:** delete the `ax.set_xlabel(...)` line. Which check turns to `False`?

# %%
steps = 200                            # <- edit me
loss = g.synthetic_loss(steps, seed=0)
smooth = g.running_mean(loss, 10)

fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.plot(range(steps), loss, color="#bbbbbb", label="raw loss")
ax.plot(range(9, steps), smooth, color="#c2541b", label="running mean, window 10")
ax.set_title("Synthetic training loss, seed 0")
ax.set_xlabel("training step")
ax.set_ylabel("loss (no unit)")
ax.legend()
plt.show()

checks = {"has a title": bool(ax.get_title()), "x-axis is labelled": bool(ax.get_xlabel()),
          "y-axis is labelled": bool(ax.get_ylabel()), "has a legend when several things are drawn": ax.get_legend() is not None,
          "axis scales are stated or plain": (ax.get_xscale(), ax.get_yscale()) == ("linear", "linear"),
          "enough samples to trust the shape": len(loss) >= 50}
for item, ok in checks.items():
    print(f"{item:<45} {ok}")
print("y-axis runs from", [round(float(v), 2) for v in ax.get_ylim()], "- say so in words if it does not start at zero")

# %% [markdown]
# **What to notice.** The four pitfalls of the lesson each had a section above: a cut-off axis (C.16), an unstated log axis (C.17), too few samples (C.18) and a line drawn across a gap (C.12).

# %% [markdown]
# ## Try it
#
# For each exercise, **sketch or write your prediction first**, then run the answer cell.
#
# ### Try 1: the line through two points of your choice
# Find the equation of the line through `(-2, 5)` and `(4, -1)`, and where it crosses the x-axis.

# %%
p, q = (-2, 5), (4, -1)                # <- edit me
m, b = g.line_through(p, q)
print(f"m = ({q[1]} - {p[1]}) / ({q[0]} - {p[0]}) = {m};  b = {p[1]} - ({m}) * ({p[0]}) = {b};  x-intercept = {g.x_intercept(m, b)}")
ax = new_axes(f"y = {m:g} x + {b:g}", size=(4.4, 3))
ax.plot([p[0] - 1, q[0] + 2], [m * (p[0] - 1) + b, m * (q[0] + 2) + b]); ax.plot(*zip(p, q), "o"); plt.show()

# %% [markdown]
# ### Try 2: build a parabola from its roots
# Write a parabola with roots at -1 and 5 that opens downward. Where is its vertex?

# %%
r1, r2, a = -1, 5, -1                  # <- edit me: a < 0 opens downward
b, c = -a * (r1 + r2), a * r1 * r2     # expand a (x - r1)(x - r2) = a x^2 - a (r1 + r2) x + a r1 r2
print(f"y = {a} x^2 + {b} x + {c};  roots {g.quadratic_roots(a, b, c)};  vertex {g.quadratic_vertex(a, b, c)}")
print("the vertex's x is the average of the roots:", (r1 + r2) / 2)
xs = np.linspace(r1 - 1, r2 + 1, 200)
ax = new_axes("a parabola from its roots", size=(4.4, 3)); ax.plot(xs, a * xs ** 2 + b * xs + c)
ax.plot(*g.quadratic_vertex(a, b, c), "o"); plt.show()

# %% [markdown]
# ### Try 3: how many samples before the picture can be trusted?
# Find the smallest number of evenly spaced samples of `sin(x)` on 0 to 4π whose drawing is never further than 0.01 from the true curve (for phase 0).

# %%
tolerance, phase = 0.01, 0.0           # <- edit me
n = 3
while g.max_gap(n, phase) > tolerance:
    n += 1
print(f"smallest n with gap <= {tolerance}: {n}  (gap {g.max_gap(n, phase):.5f}; with one fewer: {g.max_gap(n - 1, phase):.5f})")
h_needed = math.sqrt(8 * tolerance)
print(f"theory: h^2 / 8 <= {tolerance} needs spacing h <= {h_needed:.4f}, i.e. about {math.ceil(4 * math.pi / h_needed) + 1} points")

# %% [markdown]
# ### Try 4: which learning rates reach the bottom?
# For the loss `(w - 3) ** 2` starting at `w = 0`, predict for each learning rate whether `w` walks to 3, jumps to 3 at once, bounces around 3 while closing in, bounces forever, or runs away.

# %%
rates = [0.1, 0.5, 0.9, 1.0, 1.1]      # <- edit me
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for lr in rates:
    ws = [r[1] for r in g.descent_steps(0.0, lr, 12)]
    ax.plot(ws, "o-", ms=3, label=f"lr = {lr}")
    print(f"lr = {lr}: w after each step {[round(w, 3) for w in ws[:6]]} ...  distance from 3 at the end: {abs(ws[-1] - 3):.4f}")
ax.axhline(3, color="black", lw=0.8); ax.set(xlabel="step", ylabel="w", ylim=(-6, 12)); ax.legend(fontsize=8); plt.show()
print("each step multiplies the distance from 3 by (1 - 2 * lr):", {lr: round(1 - 2 * lr, 2) for lr in rates})

# %% [markdown]
# ### Try 5: straighten a curve by choosing the axes
# The data below follows a power law `y = 3 * x ** 2`. On which combination of linear and log axes is it a straight line, and what is the slope of that line?

# %%
coefficient, power = 3.0, 2.0          # <- edit me
xs = np.logspace(0, 3, 30)
ys = coefficient * xs ** power
fig, axes = plt.subplots(1, 3, figsize=(11, 2.9))
for ax, (xscale, yscale) in zip(axes, (("linear", "linear"), ("linear", "log"), ("log", "log"))):
    ax.plot(xs, ys, "o-", ms=3); ax.set(xscale=xscale, yscale=yscale, title=f"x: {xscale}, y: {yscale}"); ax.grid(True, which="both", lw=0.3)
plt.tight_layout(); plt.show()
slope_loglog = g.slope((math.log10(xs[0]), math.log10(ys[0])), (math.log10(xs[-1]), math.log10(ys[-1])))
print(f"slope of log10(y) against log10(x): {slope_loglog:.4f}  (the power);  intercept: {math.log10(ys[0]) - slope_loglog * math.log10(xs[0]):.4f} = log10 of the coefficient")

# %% [markdown]
# **Where next.** Return to the lesson's "Check yourself" block and answer it without the notebook. The loss curve, the descent picture and the heatmap all return in the model chapters; you will draw them from real training runs.
