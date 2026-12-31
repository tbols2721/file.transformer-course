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
# # Workbench for prereq lesson 008: functions, coordinates and straight lines
#
# Companion to [lesson 008](../../prereq/lessons/01_foundations/008_functions_coordinates_and_lines.md). It follows the lesson's order. Read a section of the lesson first, then come here and change numbers.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means. Every value you can change is marked `# <- edit me`. Run from Step 0 on your first visit or after restarting the kernel (the Python session). After changing a value, run that cell and the cells below it again. If you change f in Step 1, update its inverse in Step 2 before rerunning.
#
# The explanations give the supplied values' results; after an edit, compare your new prediction with the new output. Images loaded from `figures` show the lesson's fixed examples. The plots drawn in Steps 3, 5 and 8 use your edited values.
#
# **What you can change:** the rule and domain of a function; the points to plot; the two points that fix a line and the input at which it predicts (drawn, with observed inputs, interpolation or extrapolation marked); the two functions of a composition; the weight and bias of a one-input neuron. Follow each step's input limits.
#
# **Run time:** a few seconds. Step 0 loads the generated figures into memory, then deletes their temporary folder. The image cells can still display them on later runs. Nothing else is written.

# %% [markdown]
# ## Step 0: load the tools and draw the lesson's figures
#
# Open this notebook in its `notebooks/prereq_steps/` folder. This cell imports exact fractions, NumPy and SymPy, loads the lesson's figure script `code/prereq_steps/figures/f008.py` by its path, and asks it to draw all six figures into a temporary folder.
#
# `with` keeps the temporary folder for the indented work and removes it on leaving that block. `read_bytes()` reads each PNG's contents into memory. The dictionary `figures` pairs each name with those contents, so later `Image(data=...)` calls need no file on disk.
#
# **Say it aloud:** "from the fractions module import Fraction"; "import numpy as np".
#
# **Predict first:** how many figure names will be listed?

# %%
import importlib.util
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f008.py"
spec = importlib.util.spec_from_file_location("f008", script)
f008 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f008)

with tempfile.TemporaryDirectory(prefix="pq008_") as figure_folder:
    figures = {p.name: p.read_bytes() for p in f008.make(Path(figure_folder))}
print(len(figures), "figures drawn:")
for name in figures:
    print("  ", name)

# %%
# %matplotlib inline
import matplotlib.pyplot as plt

BLUE, RED, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#555555"

# %% [markdown]
# **What to notice.** Six figure names, each beginning with 008. The second cell switches Matplotlib to drawing inside the notebook and names four colours that are safe for colour-blind readers.

# %% [markdown]
# ## Step 1: a function, its outputs and its range
#
# The cell defines `f(x) = 2x + 1` as a Python function and evaluates it. Separately, it lists the squaring rule's outputs and range on a domain that you choose. To keep the following inverse and straight-line examples applicable, edit f to another affine rule with a nonzero slope and integer or `Fraction` coefficients.
#
# **Say it aloud:** "f of three equals seven: the output of f at the input three".
#
# **Predict first:** `f(3)`; then the range of the squaring rule on the domain `[-2, -1, 0, 1, 2]`.

# %%
def f(x):
    return 2 * x + 1                        # <- edit me: change the rule


def square(x):
    return x ** 2


print("f(3) =", f(3))
domain = [-2, -1, 0, 1, 2]                  # <- edit me
outputs = [square(x) for x in domain]
print("outputs of the squaring rule, in order:", outputs)
print("range (each output once):", sorted(set(outputs)))
print("inputs:", len(domain), "| different outputs:", len(set(outputs)))

# %% [markdown]
# **What to notice.** `f(3)` is 7. Five inputs give only three different outputs, `[0, 1, 4]`: two inputs may share an output, and the rule is still a function. Because outputs are shared, squaring on this domain cannot be undone.

# %%
display(Image(data=figures["008_mapping_diagram.png"]))

# %% [markdown]
# **What to notice.** Left: one arrow leaves each input, so it is a function. Right: two arrows leave the input 4, so it is not.

# %% [markdown]
# ## Step 2: the inverse function, and why it is not the reciprocal
#
# The cell defines the inverse of `f(x) = 2x + 1`, checks that it undoes f, and prints the reciprocal beside it. In `f_inverse(f(x))`, first apply f to x, then feed that output into the inverse. This is composition: work from the inside out.
#
# If you edit f in Step 1, derive and update its inverse here before running the checks. For `f(x) = 3x + 1`, start from `y = 3x + 1`, subtract 1, then divide by 3: `x = (y - 1)/3`. Change the denominator in `f_inverse` to 3. The old inverse would return `9/2` for `f(3) = 10`; the new one returns 3. The reciprocal is then `1/10`. If your edit makes `f(3)` zero, its reciprocal is undefined; the cell reports that separately.
#
# **Input contract for exact-fraction cells.** Use integers or `Fraction` values, such as `Fraction(1, 2)` rather than `0.5`, in the inverse, slope, line and neuron calculations below. The two-argument `Fraction` constructor does not accept floats.
#
# **Numbers for the editable plots (Steps 3, 5 and 8).** Use integers from −100 through 100, or `Fraction(a, d)` with integer a from −100 through 100 and integer d from 1 through 100. Use these limits for coordinates, prediction inputs, weights, biases and the coefficients of f in Step 1. These are limits for this small plotting workbench; the mathematical formulas have wider domains. Exact fractions are kept for the calculations; the plotted curves use floats.
#
# **Say it aloud:** "f inverse of y: the input that f sends to y".
#
# **Predict first:** `f_inverse(7)`, and the reciprocal `1/f(3)`.

# %%
def f_inverse(y):
    return Fraction(y - 1, 2)               # <- edit me to match f in Step 1


for x in [3, 0, -5]:                        # <- edit me
    print("x =", x, "| f(x) =", f(x), "| f_inverse(f(x)) =", f_inverse(f(x)),
          "| recovers x:", f_inverse(f(x)) == x)
print("f_inverse(7) =", f_inverse(7))
if f(3) == 0:
    print("reciprocal 1/f(3) is undefined because f(3) is zero")
else:
    print("reciprocal 1/f(3) =", Fraction(1, f(3)))

# %% [markdown]
# **What to notice.** With the supplied rule, `f_inverse(f(x))` returns x for each tested input, so each comparison is `True`. `f_inverse(7)` is 3, and the reciprocal of `f(3)` is `1/7`: different operations. A `False` after editing means the proposed inverse failed that check; recheck your algebra. Passing these examples checks the code on those inputs; the reversible algebra establishes the inverse for the whole domain.

# %% [markdown]
# ## Step 3: plot points and a table of values
#
# The cell plots points that you choose, with the two moves from the origin drawn for the first one, and then plots a table using f from Step 1. The supplied rule is `f(x) = 2x + 1`.
#
# Keep `points` nonempty: its first pair supplies the arrows. Use the plotting numbers specified in Step 2. Keep at least two increasing inputs in `table_x` to draw a line segment. The left axes expand to include your points and the origin.
#
# **Say it aloud:** "the point negative two, negative three: two left, then three down".
#
# **Predict first:** in which of the four regions around the origin does `(-2, -3)` lie? Does `(2, -1)` lie on the graph of f?

# %%
points = [(-2, -3), (2, -1), (2, 5), (5, 2)]   # <- edit me: nonempty; Step 2 plotting numbers
table_x = [-2, -1, 0, 1, 2]                    # <- edit me: at least two increasing plotting numbers
table_y = [f(x) for x in table_x]

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5))
for ax in (left, right):
    ax.axhline(0, color=GREY, linewidth=1.2)
    ax.axvline(0, color=GREY, linewidth=1.2)
    ax.grid(True, color="#DDDDDD")
    ax.set_xlabel("x (horizontal)")
x0, y0 = points[0]
left.annotate("", xy=(x0, 0), xytext=(0, 0), arrowprops={"arrowstyle": "->", "color": BLUE, "linewidth": 2})
left.annotate("", xy=(x0, y0), xytext=(x0, 0), arrowprops={"arrowstyle": "->", "color": BLUE, "linewidth": 2})
for px, py in points:
    left.plot(px, py, "o", color=RED, markersize=8)
    left.annotate("(" + str(px) + ", " + str(py) + ")", (float(px), float(py)),
                  xytext=(-5 if px > 0 else 5, 5), textcoords="offset points",
                  ha="right" if px > 0 else "left", fontsize=9)
point_x = [0] + [float(px) for px, py in points]
point_y = [0] + [float(py) for px, py in points]
x_margin = max(2, (max(point_x) - min(point_x)) / 5)
y_margin = max(2, (max(point_y) - min(point_y)) / 5)
left.set_xlim(min(-6, min(point_x) - x_margin), max(7, max(point_x) + x_margin))
left.set_ylim(min(-6, min(point_y) - y_margin), max(7, max(point_y) + y_margin))
left.set_ylabel("y (vertical)")
left.set_title("Your points\nArrows show the moves to the first one")
right.plot(table_x, table_y, "o", color=RED, markersize=8, label="table rows")
right.plot(table_x, table_y, color=BLUE, linewidth=1.5, label="line through them")
right.set_ylabel("f(x), using the rule in Step 1")
right.set_title("The table of f as points")
right.legend()
plt.show()
print("table:", list(zip(table_x, table_y)))
print("(2, -1) on the graph of f?", f(2) == -1)

# %% [markdown]
# **What to notice.** `(2, 5)` and `(5, 2)` are different places: order matters. The table's outputs rise by 2 for each step of 1 in x, so the points fall on a straight line. `(2, -1)` is not on the graph, because `f(2)` is 5. `zip` pairs each x with its y.

# %% [markdown]
# ## Step 4: slope from two points
#
# The cell computes the slope between two points as an exact fraction, shows that swapping the points changes nothing, and catches the vertical case. The points must have different x-coordinates. If both coordinates agree, there is only one point, so it does not determine a unique line.
#
# **Say it aloud:** "the quantity y two minus y one, divided by the quantity x two minus x one: rise over run".
#
# **Predict first:** the slope through `(1, 3)` and `(4, 9)`; what happens for `(2, 1)` and `(2, 5)`.

# %%
def slope(p, q):
    x1, y1 = p
    x2, y2 = q
    return Fraction(y2 - y1, x2 - x1)


p, q = (1, 3), (4, 9)                       # <- edit me
print("slope from p to q:", slope(p, q), "| from q to p:", slope(q, p))
print("rise:", q[1] - p[1], "| run:", q[0] - p[0])
try:
    print(slope((2, 1), (2, 5)))
except ZeroDivisionError:
    print("(2, 1) and (2, 5): the run is 0, so the slope is undefined (vertical line)")

# %%
display(Image(data=figures["008_slope_triangle.png"]))

# %% [markdown]
# **What to notice.** The slope is 2 in either order. The vertical pair has run 0 and no slope. In the figure the right panel shows the same line with the vertical range widened from 0–12 to 0–60 in the same height. Each vertical unit takes one fifth as much height: the scale is compressed, so the line looks flatter. Its slope is unchanged.

# %% [markdown]
# ## Step 5: the line through two points, and a prediction that you choose
#
# The cell finds slope and intercept from two points, checks the second point, predicts at an input that you choose, labels it as observed, interpolation or extrapolation, and draws everything. As in Step 4, p and q must have different x-coordinates: otherwise the slope divides by zero. Use Step 2's plotting numbers for both coordinates and `x_new`.
#
# **Say it aloud:** "y equals m x plus b: slope times input, plus the value at zero".
#
# **Predict first:** for the points `(2, 7)` and `(5, 13)`: m, b, and the value at `x = 4`. Then set `x_new = 8` and predict the value and the kind.

# %%
p, q = (2, 7), (5, 13)                      # <- edit me: different x; Step 2 plotting numbers
x_new = 4                                   # <- edit me: Step 2 plotting numbers

m = slope(p, q)
b = p[1] - m * p[0]
y_new = m * x_new + b
low, high = min(p[0], q[0]), max(p[0], q[0])
if x_new == p[0] or x_new == q[0]:
    kind = "observed"
elif low < x_new < high:
    kind = "interpolation"
else:
    kind = "extrapolation"
print("m =", m, "| b =", b, "| check at the second point:", m * q[0] + b == q[1])
print("prediction at x =", x_new, "is", y_new, "|", kind)

grid = np.linspace(float(min(low, x_new, 0)) - 1, float(max(high, x_new, 0)) + 1, 100)
fig, ax = plt.subplots(figsize=(9, 5))
ax.axvspan(low, high, color="#E3F1E9", label="between the known inputs")
ax.plot(grid, float(m) * grid + float(b), color=BLUE, label="line through the two points")
ax.plot([p[0], q[0]], [p[1], q[1]], "o", color="black", markersize=9, label="known points")
ax.plot(0, float(b), "s", color=BLUE, markersize=9, label="intercept (x = 0)")
marker = {"observed": "o", "interpolation": "^", "extrapolation": "X"}[kind]
ax.plot(float(x_new), float(y_new), marker, color=RED, markersize=12, fillstyle="none",
        label="prediction: " + kind)
ax.grid(True, color="#DDDDDD")
ax.set_xlabel("x, the input")
ax.set_ylabel("y, the output")
ax.set_title("y = " + str(m) + " x + " + str(b) + ";  prediction at x = " + str(x_new) + " is " + str(y_new)
             + " (" + kind + ")")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** For the lesson's points, m is 2, b is 3 and the value at 4 is 11, an interpolation (triangle inside the shaded band). With `x_new = 8` the value is 19 and the marker becomes a cross outside the band: an extrapolation. At either known input the marker is an open circle labelled "observed". The arithmetic is the same; the label says where the input lies. Both ends of `grid` include zero in their bound calculation, so the drawn line always reaches its intercept.

# %%
display(Image(data=figures["008_line_through_two_points.png"]))

# %% [markdown]
# **What to notice.** The dashed curve also passes through both known points. It differs from the line by 1 at `x = 4` and by 9 at `x = 8`. Two points cannot choose between the two models.

# %% [markdown]
# ## Step 6: constant extrapolation versus extending a sloping line
#
# This step returns to the lesson's fixed points `(2, 7)` and `(5, 13)`, independently of your edits in Step 5. It compares their line `2x + 3` with NumPy's `np.interp` inside and outside those known inputs.
#
# **Say it aloud:** "interpolate between the known points two, seven and five, thirteen".
#
# **Predict first:** what `np.interp` returns at `x = 50`.

# %%
for x in [4, 3.5, 8, 50, 0]:                # <- edit me
    print("x =", x, "| np.interp:", float(np.interp(x, [2, 5], [7, 13])), "| line:", float(2 * x + 3))

# %% [markdown]
# **What to notice.** Inside the range the two agree. Outside it `np.interp` returns the nearest end value (13 above the range, 7 below it) without any warning. This is constant extrapolation. Extending `2x + 3` is a different extrapolation rule. Always check where an input lies and which rule is used outside the observations.

# %% [markdown]
# ## Step 7: composition, in both orders
#
# The cell composes two functions that you choose in both orders, at several inputs, and asks SymPy for the two formulas.
#
# For this cell, choose polynomials of degree at most 3 with integer coefficients from −10 through 10: sums of constant multiples of `x**3`, `x**2`, `x` and 1. Terms may be omitted; constants, including zero, are allowed. For example, `x**2 - 3*x + 1` works on both numbers and SymPy symbols. Do not use division, negative or fractional powers, `if` or `max` here. A reciprocal can fail at a tested input or intermediate output; `if` and `max` ask for a truth value that a symbolic comparison may not have. The lesson's programs `008-15` and `008-16` explore those domain and piecewise cases separately.
#
# **Say it aloud:** "g of f of x: apply f first, then g".
#
# **Predict first:** `g(f(3))` and `f(g(3))` for `f(x) = x + 1` and `g(x) = 2x`.

# %%
def f1(x):
    return x + 1                            # <- edit me: polynomial within the limits above


def g1(x):
    return 2 * x                            # <- edit me: polynomial within the limits above


for x in [-2, 0, 3]:
    print("x =", x, "| f1(x) =", f1(x), "| g1(f1(x)) =", g1(f1(x)), "| g1(x) =", g1(x), "| f1(g1(x)) =", f1(g1(x)))
s = sp.symbols("x")
print("g1(f1(x)) =", sp.expand(g1(f1(s))), "| f1(g1(x)) =", sp.expand(f1(g1(s))))

# %% [markdown]
# **What to notice.** 8 and 7 at the input 3. The formulas are `2*x + 2` and `2*x + 1`: always 1 apart, so the order matters at every input. Try `f1` as `x + 1` and `g1` as `x + 5`: then the two orders agree.

# %% [markdown]
# ## Step 8: piecewise rules and a one-input neuron
#
# The cell draws `relu(w x + b)` for a weight w and a bias b that you choose: an affine function followed by the piecewise function `max(0, z)`. It marks the corner, where the rule changes.
#
# Use Step 2's plotting numbers, with w nonzero. The curve covers four input units on each side of the corner. Writing `w*x + b` as `w*(x - corner)` uses `b = -w*corner` and puts the plotted zero at the corner. `float` converts the exact numbers for NumPy's plotted curve; the printed checks below still use the exact inputs.
#
# **Say it aloud:** "the larger of zero and w x plus b".
#
# **Predict first:** for `w = 2` and `b = -4`, at which x is the corner? What is the output at `x = 1` and at `x = 5`?

# %%
w, b_neuron = 2, -4                         # <- edit me: Step 2 plotting numbers; w must not be 0

corner = Fraction(-b_neuron, w)
c = float(corner)
xs = np.linspace(c - 4, c + 4, 201)
xs[100] = c  # Include the corner itself between the two pieces.
z = float(w) * (xs - c)
a = np.maximum(0, z)
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.axhline(0, color=GREY, linewidth=1.2)
ax.plot(xs, z, color=GREY, linestyle="--", label="z = w x + b (affine)")
ax.plot(xs, a, color=BLUE, linewidth=2.5, label="relu(z) = max(0, z) (piecewise)")
ax.plot(float(corner), 0, "o", color=RED, markersize=10, label="corner at x = " + str(corner))
ax.grid(True, color="#DDDDDD")
ax.set_xlabel("x, the input")
ax.set_ylabel("output")
ax.set_title("A one-input neuron: an affine function, then a piecewise one")
ax.legend()
plt.show()
for x in [1, 2, 3, 5]:
    print("x =", x, "| z =", w * x + b_neuron, "| relu(z) =", max(0, w * x + b_neuron))

# %% [markdown]
# **What to notice.** With `w = 2` and `b = -4` the corner is at `x = 2`, the solution of `2x - 4 = 0`. Left of it the output is 0 for every input, so the input cannot be recovered from the output there. Right of it the output follows the dashed affine line.

# %%
display(Image(data=figures["008_composition_piecewise.png"]))

# %% [markdown]
# **What to notice.** Left: the two compositions are parallel lines, 1 apart. Right: the absolute value has two pieces with a corner at 0, and `max(0, x)` is flat for negative inputs.

# %% [markdown]
# ## Step 9: the worked example and its error
#
# The cell builds the time model from the first two timings and reports its error at every supplied timing. Supply at least two `(records, seconds)` pairs. The first two record counts must differ; put repeated measurements after them. For this small experiment, record counts are integers from 0 through 100. Seconds are integers from 0 through 100 or `Fraction(a, d)` with integers `0 <= a <= 100` and `1 <= d <= 100`. Later pairs may repeat any count, including the first two.
#
# **Say it aloud:** "predicted minus observed: eleven minus twelve is negative one second".
#
# **Predict first:** the model's errors at all three timings.

# %%
timings = [(2, 7), (5, 13), (4, 12)]        # <- edit me: at least two pairs; first two counts differ; limits above
m = slope(timings[0], timings[1])
b = timings[0][1] - m * timings[0][0]
print("model: t =", m, "* n +", b)
for n, observed in timings:
    predicted = m * n + b
    print("n =", n, "| predicted", predicted, "| observed", observed, "| error", predicted - observed)

# %%
display(Image(data=figures["008_time_model.png"]))

# %% [markdown]
# **What to notice.** The errors at the first two timings are 0 by construction: they check that the calculated line passes through its fitting points, but cannot test whether the process is affine. The third timing was kept out of fitting, so its error of -1 second checks a prediction on new data. Errors on fitting data can still reveal a poor fit when more points are supplied. Repeat timings at all three counts before deciding whether the mismatch comes from measurement noise or an inadequate affine model.

# %% [markdown]
# ## Try it 1
#
# For `f(x) = 3x - 4`, find `f(0)`, `f(2)` and `f(-1)` on paper (exercise 1). Then check.

# %%
# Worked answer. f(0) = 0 - 4 = -4. f(2) = 6 - 4 = 2. f(-1) = -3 - 4 = -7.
def f_try(x):
    return 3 * x - 4


print([f_try(x) for x in [0, 2, -1]])

# %% [markdown]
# ## Try it 2
#
# Find the slope and intercept of the line through `(1, 4)` and `(3, 10)`, and its value at `x = 2` (exercises 3 and 4). Is that interpolation?

# %%
# Worked answer. Slope (10 - 4)/(3 - 1) = 3. Intercept: 4 = 3 * 1 + b, so b = 1. Value at 2: 3 * 2 + 1 = 7.
m_try = slope((1, 4), (3, 10))
b_try = 4 - m_try * 1
print("m =", m_try, "| b =", b_try, "| value at 2:", m_try * 2 + b_try, "| interpolation:", 1 <= 2 <= 3)

# %% [markdown]
# ## Try it 3
#
# Let `f(x) = x - 2` and `g(x) = x^2`. Calculate `g(f(3))` and `f(g(3))` (exercise 6).

# %%
# Worked answer. f(3) = 1, so g(f(3)) = 1 squared = 1. g(3) = 9, so f(g(3)) = 9 - 2 = 7.
def f_c(x):
    return x - 2


def g_c(x):
    return x ** 2


print("g(f(3)) =", g_c(f_c(3)), "| f(g(3)) =", f_c(g_c(3)))

# %% [markdown]
# ## Try it 4
#
# Find the inverse of `f(x) = 4x - 8` (exercise 7) and check it by composing in both orders.

# %%
# Worked answer. y = 4x - 8. Add 8: y + 8 = 4x. Divide by 4: x = (y + 8)/4.
def f_i(x):
    return 4 * x - 8


def f_i_inverse(y):
    return Fraction(y + 8, 4)


print([f_i_inverse(f_i(x)) == x for x in [-3, 0, 5]], [f_i(f_i_inverse(y)) == y for y in [-8, 0, 10]])

# %% [markdown]
# ## Try it 5
#
# The checkpoint: derive the line through `(2, 9)` and `(6, 17)`, predict its output at `x = 4`, and give the inverse rule. Explain why fitting these two points does not validate extrapolation.

# %%
# Worked answer. Slope (17 - 9)/(6 - 2) = 2. Intercept: 9 = 2 * 2 + b, so b = 5. Line y = 2x + 5.
# Value at 4: 13. Inverse: y = 2x + 5 gives x = (y - 5)/2.
m_c = slope((2, 9), (6, 17))
b_c = 9 - m_c * 2
print("m =", m_c, "| b =", b_c, "| second point checks:", m_c * 6 + b_c == 17, "| value at 4:", m_c * 4 + b_c)
print("inverse applied to 13:", Fraction(13 - 5, 2))
for x in [2, 6, 8]:
    line_value = m_c * x + b_c
    curve_value = line_value + (x - 2) * (x - 6)
    print("x =", x, "| line:", line_value, "| another curve:", curve_value)

# %% [markdown]
# **Worked explanation.** Add `(x - 2)*(x - 6)` to the line: the added term is zero at each fitting input, so both rules pass through the observations. At x = 8 it is `6*2 = 12`, so the line gives 21 and the curve gives 33. The observations cannot choose between them. Multiplying that added term by any fixed real number leaves both observations unchanged and changes the prediction outside them. A perfect fit at two points alone therefore does not validate extrapolation.

# %% [markdown]
# **What to notice in the five answers.** Each one checks the paper result by a route that the derivation did not use: a second point, a composition in both orders, or a direct evaluation.

# The lesson also has Python blocks for the three-point least-squares fit, the small investigation and the warmup schedule. Run those there; this notebook covers selected calculations.
