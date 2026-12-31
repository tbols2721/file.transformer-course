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
# # Notebook pq016: Geometry, distance and similarity, step by step
#
# Companion to [lesson 016](../../prereq/lessons/02_algebra/016_geometry_distance_and_similarity.md). It follows the lesson in the same order. Use it as a workbench: change a number, predict, run, compare.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. The notebook uses the standard library, NumPy and Matplotlib. Figures are drawn into a temporary folder that is deleted at the end; nothing else is written to disk.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the libraries and finds the lesson's figure script `code/prereq_steps/figures/f016.py` by walking up from the current folder. `show(name)` displays one of the lesson's figures. `show_figure(fig)` displays a plot made in this notebook.
#
# **Say it aloud:** "import math" loads the standard mathematics module; "import numpy as np" loads the array library under the short name np.
#
# **Predict first:** the lesson has six pictures. Which six names do you expect in the printed list?

# %%
import importlib.util
import io
import math
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

here = Path.cwd()
script = None
for folder in [here, *here.parents]:
    candidate = folder / "code" / "prereq_steps" / "figures" / "f016.py"
    if candidate.exists():
        script = candidate
        break
spec = importlib.util.spec_from_file_location("f016", script)
f016 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f016)

tmp = tempfile.TemporaryDirectory(prefix="pq016_")
figure_paths = {p.name: p for p in f016.make(Path(tmp.name))}


def show(name):
    """Display one of the lesson's figures, drawn a moment ago by the figure script."""
    display(Image(filename=str(figure_paths[name])))


# The figure script selects a drawing backend that does not open windows, so this
# notebook shows each of its own plots with show_figure(fig): it renders the figure
# to PNG bytes in memory and displays them.


def show_figure(fig):
    """Display a Matplotlib figure made in this notebook, then close it."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    display(Image(data=buffer.getvalue()))


print(sorted(figure_paths))

# %% [markdown]
# **What to notice.** The six names are the six pictures of the lesson, drawn now by the same script that made the lesson's files.

# %% [markdown]
# ## Step 1: perimeter and area of a rectangle, with units
#
# The cell counts unit squares with two nested loops and compares the count with `a * b`. It also computes the perimeter.
#
# **Say it aloud:** "the area is a times b, in square units; the perimeter is two times the quantity a plus b, in length units".
#
# **Predict first:** for `a = 3`, `b = 4`: how many unit squares, and what perimeter? Which of the two numbers has the unit cm²?

# %%
a = 3    # <- edit me: a whole number of centimetres
b = 4    # <- edit me: a whole number of centimetres

squares = 0
for row in range(a):
    for column in range(b):
        squares = squares + 1
print("unit squares counted:", squares, "cm^2    a*b =", a * b, "cm^2")
print("perimeter:", 2 * (a + b), "cm")

# %% [markdown]
# **What to notice.** The count equals `a * b`. The perimeter is a length (cm) and the area is a count of squares (cm²): two different kinds of quantity. Try `a = 1`, `b = 12`: the area is still 12 cm² and the perimeter becomes 26 cm.

# %%
show("016_area_grid.png")

# %% [markdown]
# **What to notice.** Left: the numbered squares are the area and the thick outline is the perimeter. Right: the height of a triangle is perpendicular to the base line, and here it stands outside the triangle.

# %% [markdown]
# ## Step 2: one scale factor changes lengths, areas and volumes differently
#
# The cell scales a box by `s` and prints the ratios new/old for perimeter (of the base rectangle), area (of the base) and volume.
#
# **Say it aloud:** "lengths scale by s, areas by s squared, volumes by s cubed".
#
# **Predict first:** for `s = 3`: the three ratios. Then for `s = 1/2`.

# %%
s = Fraction(3)                                        # <- edit me: try Fraction(1, 2), Fraction(10)
a, b, c = Fraction(2), Fraction(7), Fraction(3)        # <- edit me: the three sides

perimeter_ratio = (2 * (s * a + s * b)) / (2 * (a + b))
area_ratio = ((s * a) * (s * b)) / (a * b)
volume_ratio = ((s * a) * (s * b) * (s * c)) / (a * b * c)
print("scale s:", s)
print("perimeter ratio:", perimeter_ratio, "  area ratio:", area_ratio, "  volume ratio:", volume_ratio)
print("s, s^2, s^3:", s, s**2, s**3)

# %% [markdown]
# **What to notice.** The ratios are `s`, `s**2` and `s**3` whatever the sides are. Change the sides and run again: the ratios do not move, because they depend only on how many length factors the quantity contains.

# %%
show("016_scaling.png")

# %% [markdown]
# **What to notice.** The perimeters are 4, 8, 12 and the areas are 1, 4, 9.

# %% [markdown]
# ## Step 3: the area count behind the Pythagorean theorem
#
# The cell takes legs `a` and `b`, computes the outer square, the four triangles and the central square, and then the hypotenuse.
#
# **Say it aloud:** "a squared plus b squared equals c squared, for a right triangle with legs a and b and hypotenuse c".
#
# **Predict first:** for `a = 3`, `b = 4`: the outer area, the area of the four triangles, the central area, and c. Then for `a = 5`, `b = 12`.

# %%
a = 3    # <- edit me: a positive whole number
b = 4    # <- edit me: a positive whole number

outer = (a + b) ** 2
triangles = 4 * (a * b) // 2
centre = outer - triangles
print("outer square (a+b)^2:", outer)
print("four triangles 2ab  :", triangles)
print("central square c^2  :", centre, "   a^2 + b^2 =", a**2 + b**2)
c = math.sqrt(centre)
print("c =", c, "   whole number?", math.isqrt(centre) ** 2 == centre)

# %% [markdown]
# **What to notice.** The central area always equals `a**2 + b**2`. The hypotenuse is a whole number only for special pairs such as (3, 4), (5, 12), (8, 15). Try `a = 1`, `b = 1`.

# %%
show("016_pythagoras_square.png")

# %% [markdown]
# **What to notice.** 49 = 24 + 25: one area, counted in two ways.

# %% [markdown]
# ## Step 4: displacement, distance and midpoint (a plot you can change)
#
# The cell computes the displacement from P to Q, the squared distance, the distance and the midpoint, and draws the right triangle.
#
# **Say it aloud:** "delta x equals x two minus x one. The distance is the square root of the quantity delta x squared plus delta y squared."
#
# **Predict first:** for `P = (-1, 2)`, `Q = (2, 6)`: the displacement, the squared distance, the distance and the midpoint. What changes if you swap P and Q?

# %%
P = (-1, 2)    # <- edit me
Q = (2, 6)     # <- edit me

dx = Q[0] - P[0]
dy = Q[1] - P[1]
squared = dx**2 + dy**2
distance = math.hypot(dx, dy)
midpoint = (Fraction(P[0] + Q[0], 2), Fraction(P[1] + Q[1], 2))
print("displacement:", (dx, dy))
print("squared distance:", squared, "  distance:", distance, "  math.dist:", math.dist(P, Q))
print("midpoint:", (str(midpoint[0]), str(midpoint[1])))

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot([P[0], Q[0]], [P[1], P[1]], "--", color="#0072B2", linewidth=2, label=f"Δx = {dx}")
ax.plot([Q[0], Q[0]], [P[1], Q[1]], ":", color="#009E73", linewidth=3, label=f"Δy = {dy}")
ax.plot([P[0], Q[0]], [P[1], Q[1]], "-", color="#D55E00", linewidth=2, label=f"distance = {distance:.4g}")
ax.plot(*P, "o", color="black", markersize=9)
ax.plot(*Q, "o", color="black", markersize=9)
ax.plot(float(midpoint[0]), float(midpoint[1]), "s", color="#555555", markersize=8, label="midpoint")
ax.annotate("P", P, textcoords="offset points", xytext=(-14, -4), fontsize=12)
ax.annotate("Q", Q, textcoords="offset points", xytext=(8, 4), fontsize=12)
ax.set_aspect("equal")
ax.grid(True, alpha=0.3)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Legs Δx and Δy, hypotenuse = distance")
ax.legend(loc="best")
ax.margins(0.25)
show_figure(fig)

# %% [markdown]
# **What to notice.** Swapping P and Q changes the sign of both components of the displacement and leaves the squared distance, the distance and the midpoint unchanged. Try a horizontal pair such as `P = (0, 0)`, `Q = (5, 0)`: the triangle collapses to a segment and the distance is `abs(dx)`. If both changes are zero, the distance is zero.

# %%
show("016_distance_triangle.png")

# %% [markdown]
# **What to notice.** This is the lesson's version of the plot above, with the labels placed by hand.

# %% [markdown]
# ## Step 5: squared distance keeps the order and breaks the triangle inequality
#
# The cell takes three points on a line and tests the triangle inequality for distances and for squared distances.
#
# **Say it aloud:** "the distance from P to R is at most the distance from P to Q plus the distance from Q to R".
#
# **Predict first:** for the points 0, 1, 2: is `4 <= 1 + 1`?

# %%
p, q, r = 0, 1, 2    # <- edit me: three numbers on a line, with q between p and r

d_pr, d_pq, d_qr = abs(r - p), abs(q - p), abs(r - q)
print("distances:        ", d_pr, "<=", d_pq, "+", d_qr, "is", d_pr <= d_pq + d_qr)
print("squared distances:", d_pr**2, "<=", d_pq**2, "+", d_qr**2, "is", d_pr**2 <= d_pq**2 + d_qr**2)

# %% [markdown]
# **What to notice.** The first line is `True` for any three numbers. The second is `False` whenever q lies strictly between p and r. Squared distance is not a distance in the full sense.

# %% [markdown]
# ## Step 6: a circle is a membership test
#
# The cell tests whether a point is inside, on or outside a circle, using whole numbers so that the comparison is exact.
#
# **Say it aloud:** "the quantity x minus h, squared, plus the quantity y minus k, squared, equals r squared".
#
# **Predict first:** for centre (2, −1) and radius 5: where are (5, 3), (2, −1), (6, 3) and (0, 0)?

# %%
h, k, r = 2, -1, 5                                # <- edit me: centre and radius
points = [(5, 3), (2, -1), (6, 3), (0, 0)]        # <- edit me: points to test

for x, y in points:
    left = (x - h) ** 2 + (y - k) ** 2
    if left < r**2:
        verdict = "inside"
    elif left == r**2:
        verdict = "on the circle"
    else:
        verdict = "outside"
    print((x, y), " left side:", left, " r^2:", r**2, " ->", verdict)

# %% [markdown]
# **What to notice.** (5, 3) is on the circle because 9 + 16 = 25. The centre is inside the disk and not on the circle. These integer inputs make the comparisons exact. For floats, test `math.isclose` before the inside branch; replacing only `==` in the second branch can return "inside" before checking closeness. A tolerance reports proximity, not exact membership.

# %% [markdown]
# ### A float comparison needs an explicit boundary rule
#
# This cell compares with a circle about the origin. It tests closeness before the inside branch. The chosen relative tolerance is `1e-9`, with zero absolute tolerance, for positive radii and ordinary-sized finite inputs.
#
# **Say it aloud:** "test whether the squared distance is close to the squared radius before testing whether it is smaller."
#
# **Predict first:** for (0.5, 1.2) with radius 1.3, will the float `<` test say inside? Can a point strictly outside radius 1 pass `<=` after rounding?

# %%
def where_approx(x, y, r):
    left = x**2 + y**2
    if math.isclose(left, r**2, rel_tol=1e-9, abs_tol=0.0):
        return "near boundary"
    if left < r**2:
        return "inside"
    return "outside"


x, y, r = 0.5, 1.2, 1.3    # <- edit me: circle about the origin
left = x**2 + y**2
print("inside test first:", "inside" if left < r**2 else "not inside")
print("tolerance test first:", where_approx(x, y, r))

x, y, r = 1.0, 1e-8, 1.0
left = x**2 + y**2
exact_left = Fraction(1)**2 + Fraction("0.00000001")**2
print("nearby point: float squared distance:", left, " inside or on:", left <= r**2)
print("nearby point: exact squared distance:", exact_left, " outside:", exact_left > 1)
print("nearby point with tolerance:", where_approx(x, y, r))

# %% [markdown]
# **What to notice.** The first point is exactly on its circle for the stated decimals, but the float inside test succeeds. Checking tolerance first gives "near boundary". The second point is strictly outside: its exact squared distance is `1 + 10⁻¹⁶`, while the float sum is 1.0 and passes `<=`. The tolerance rule deliberately leaves exact membership unsettled. Choose tolerances for the problem's scale and precision; use exact arithmetic when exact membership is required for these decimal inputs.

# %%
show("016_circle.png")

# %% [markdown]
# **What to notice.** The vertical line x = 5 meets the circle twice: one x, two y values, so the circle is not the graph of a function of x.

# %% [markdown]
# ## Step 7: units decide the nearest record
#
# The cell holds three records (height, time) and a query. `height_factor` converts the height unit: 1 keeps metres, 100 gives centimetres. `scales` are the reference scales, in metres and seconds. With `use_scales = False` the raw numbers are compared. Their squared contributions would have units m² and s² (or cm² and s²), so the raw sum has no consistent physical unit. Dividing by the reference scales makes the comparison dimensionless.
#
# **Say it aloud:** "divide each difference by its reference scale, then square and add".
#
# **Predict first:** which record is nearest with heights in metres? In centimetres? With the scales switched on?

# %%
height_factor = 1.0          # <- edit me: 1.0 for metres, 100.0 for centimetres
use_scales = False           # <- edit me: True divides each difference by its scale
scales = (0.1, 1.0)          # <- edit me: reference scales in metres and seconds

X = np.array([[1.60, 10.2], [1.72, 10.9], [1.95, 10.1]])
q = np.array([1.70, 10.0])
names = ["A", "B", "C"]

convert = np.array([height_factor, 1.0])
diff = X * convert - q * convert
if use_scales:
    diff = diff / (np.array(scales) * convert)
dist = np.linalg.norm(diff, axis=1)
for name, value in zip(names, dist):
    print(name, round(float(value), 4))
print("nearest:", names[int(np.argmin(dist))])

# %% [markdown]
# **What to notice.** In metres the nearest record is A; in centimetres it is B. With `use_scales = True` the distances are 1.0198, 0.922 and 2.502 for both values of `height_factor`, because the scale is converted together with the data. The choice of scales is a decision about the problem; change `scales` to `(1.0, 0.1)` and the answer changes again.

# %%
show("016_units_nearest.png")

# %% [markdown]
# **What to notice.** Same data, two units, two different nearest records.

# %% [markdown]
# ## Step 8: `math.hypot`, `math.dist` and very large numbers
#
# The cell compares the naive formula `sqrt(x*x + y*y)` with `math.hypot(x, y)`.
#
# **Say it aloud:** "math dot hypot of x and y is the length of the hypotenuse for legs x and y".
#
# **Predict first:** for `x = 3e200`, `y = 4e200` the true length is `5e200`. What does `x * x` give in floats?

# %%
x = 3e200    # <- edit me: try 3.0, 3e-200
y = 4e200    # <- edit me: try 4.0, 4e-200

print("x*x:", x * x)
print("naive sqrt(x*x + y*y):", math.sqrt(x * x + y * y))
print("math.hypot(x, y):", math.hypot(x, y))

# %% [markdown]
# **What to notice.** `x * x` overflows to `inf`, so the naive formula returns `inf`, while `math.hypot` returns about `5e+200`. With `3.0` and `4.0` both give `5.0`. With `3e-200` and `4e-200` the naive formula returns `0.0` (underflow) and `math.hypot` returns `5e-200`.

# %% [markdown]
# ## Try it 1
#
# A rectangle 5 m by 8 m is enlarged by the scale factor 3/2. Find the new perimeter and the new area, and the ratios new/old.

# %%
s, a, b = Fraction(3, 2), 5, 8
print("old perimeter:", 2 * (a + b), " new perimeter:", 2 * (s * a + s * b), " ratio:", (2 * (s * a + s * b)) / (2 * (a + b)))
print("old area:", a * b, " new area:", (s * a) * (s * b), " ratio:", ((s * a) * (s * b)) / (a * b))

# %% [markdown]
# **Worked answer.** New sides 15/2 m and 12 m. Perimeter 2 × (15/2 + 12) = 39 m, which is 3/2 times 26 m. Area (15/2) × 12 = 90 m², which is 9/4 times 40 m².

# %% [markdown]
# ## Try it 2
#
# A right triangle has hypotenuse 25 and one leg 7. Find the other leg. Then say what happens for "hypotenuse 7 and leg 25".

# %%
c, a = 25, 7
print("b^2 =", c**2 - a**2, "  b =", math.isqrt(c**2 - a**2))
try:
    print(math.sqrt(7**2 - 25**2))
except ValueError as e:
    print("swapped:", type(e).__name__, "-", e)

# %% [markdown]
# **Worked answer.** b² = 625 − 49 = 576 and b = 24, because 24 × 24 = 576. With the roles swapped the radicand is 49 − 625 = −576, and no real length has a negative square: a leg cannot be longer than the hypotenuse.

# %% [markdown]
# ## Try it 3
#
# Find the displacement, the distance and the midpoint from (4, −1) to (−2, 7).

# %%
P, Q = (4, -1), (-2, 7)
dx, dy = Q[0] - P[0], Q[1] - P[1]
print("displacement:", (dx, dy), " squared distance:", dx**2 + dy**2, " distance:", math.hypot(dx, dy))
print("midpoint:", (str(Fraction(P[0] + Q[0], 2)), str(Fraction(P[1] + Q[1], 2))))

# %% [markdown]
# **Worked answer.** Δx = −2 − 4 = −6 and Δy = 7 − (−1) = 8. Squared distance 36 + 64 = 100, distance 10. Midpoint ((4 − 2)/2, (−1 + 7)/2) = (1, 3).

# %% [markdown]
# ## Try it 4
#
# Give the centre and radius of `x**2 + y**2 + 8*x - 6*y = 0` by completing the square. Then test whether the origin is on it.
#
# **Say it aloud:** "negate and halve each linear coefficient to get the centre."
# **Predict first:** why does the constant F get subtracted from the squared radius?
#
# **Derivation for the answer cell.** `x² + Dx = (x + D/2)² − (D/2)²` and
# `y² + Ey = (y + E/2)² − (E/2)²`. Substitute both in the expanded equation.
# Add the two constant squares to both sides and subtract F. This gives
# `(x + D/2)² + (y + E/2)² = (D/2)² + (E/2)² − F`.
# Compare with `(x − h)² + (y − k)² = r²`: h = −D/2, k = −E/2,
# and r² = h² + k² − F. Expanding again recovers the starting equation.

# %%
D, E, F = 8, -6, 0
h, k = Fraction(-D, 2), Fraction(-E, 2)
r_squared = h**2 + k**2 - F
print("centre:", (str(h), str(k)), " r^2:", r_squared, " r:", math.isqrt(int(r_squared)))
x, y = 0, 0
print("origin: left side", (x - h) ** 2 + (y - k) ** 2, " equals r^2?", (x - h) ** 2 + (y - k) ** 2 == r_squared)

# %% [markdown]
# **Worked answer.** x² + 8x = (x + 4)² − 16 and y² − 6y = (y − 3)² − 9, so (x + 4)² + (y − 3)² = 25. Centre (−4, 3), radius 5. The origin gives 16 + 9 = 25, so it is on the circle.

# %% [markdown]
# ## Try it 5
#
# Two records are (income in dollars, age in years): (52,000, 30) and (50,500, 60). The query is (51,000, 31). Which record is nearer with raw numbers? Which is nearer with scales of 10,000 dollars and 10 years?

# %%
X = np.array([[52000.0, 30.0], [50500.0, 60.0]])
q = np.array([51000.0, 31.0])
raw = np.linalg.norm(X - q, axis=1)
scaled = np.linalg.norm((X - q) / np.array([10000.0, 10.0]), axis=1)
print("raw distances   :", np.round(raw, 3), " nearest: record", int(np.argmin(raw)) + 1)
print("scaled distances:", np.round(scaled, 3), " nearest: record", int(np.argmin(scaled)) + 1)

tmp.cleanup()

# %% [markdown]
# **Worked answer.** Raw: record 1 differs from the query by 1,000 dollars and 1 year, distance √(1000² + 1²) ≈ 1000.0; record 2 differs by 500 dollars and 29 years, distance √(500² + 29²) ≈ 500.84. Record 2 is nearer, because the dollar numbers are large and decide everything. Scaled: record 1 is at √(0.1² + 0.1²) ≈ 0.141 and record 2 at √(0.05² + 2.9²) ≈ 2.9. Record 1 is nearer. The person aged 30 with a similar income is the closer match to a person aged 31 once age is allowed to count. The last line of the cell deletes the temporary folder that held the figures.
