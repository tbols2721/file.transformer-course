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
# # Notebook pq017: Trigonometry and radians, step by step
#
# Companion to [lesson 017](../../prereq/lessons/02_algebra/017_trigonometry_and_radians.md). It follows the lesson in the same order. Use it as a workbench: change a number, predict, run, compare.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. The notebook uses the standard library, NumPy and Matplotlib. Figures are drawn into a temporary folder that is deleted at the end; nothing else is written to disk.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the libraries and finds the lesson's figure script `code/prereq_steps/figures/f017.py` by walking up from the current folder. It draws the lesson's seven figures into a temporary folder. The helper `show(name)` displays one of them, and `show_figure(fig)` displays a plot made in this notebook.
#
# **Say it aloud:** "import math" loads the standard mathematics module; "import numpy as np" loads the array library under the short name np.
#
# **Predict first:** the cell prints the names of the figures. The lesson shows seven pictures. Which topics do you expect in the names?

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
    candidate = folder / "code" / "prereq_steps" / "figures" / "f017.py"
    if candidate.exists():
        script = candidate
        break
spec = importlib.util.spec_from_file_location("f017", script)
f017 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f017)

tmp = tempfile.TemporaryDirectory(prefix="pq017_")
figure_paths = {p.name: p for p in f017.make(Path(tmp.name))}


def show(name):
    """Display one of the lesson's figures, drawn a moment ago by the figure script."""
    display(Image(filename=str(figure_paths[name])))


def show_figure(fig):
    """Display a Matplotlib figure made in this notebook, then close it."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    display(Image(data=buffer.getvalue()))


print(sorted(figure_paths))

# %% [markdown]
# **What to notice.** Seven names, each starting with the lesson number 017. The figure script chooses a drawing backend that does not open windows, so this notebook displays every picture as a PNG image through `show` or `show_figure`.

# %% [markdown]
# ## Step 1: degrees to radians, exactly and as floats
#
# The cell converts an angle in degrees to radians two ways: as an exact fraction times π (`Fraction(degrees, 180)`), and as a float with `math.radians`. Then it computes the nonnegative arc length with `s = r * abs(theta)`. The sign of the angle gives the turn direction.
#
# **Say it aloud:** "absolute theta equals s over r": the size of the angle in radians is the arc length divided by the radius. "One degree is pi over one hundred eighty radians."
#
# **Predict first:** for 150 degrees, which fraction of π do you expect? What is the arc length on a circle of radius 3 for that turn, to two decimals?

# %%
degrees = 150          # <- edit me (try 60, 210, 360, 720, -90)
radius = 3.0           # <- edit me (any positive length)

multiple_of_pi = Fraction(degrees, 180)
theta = math.radians(degrees)
print(f"{degrees} degrees = {multiple_of_pi} * pi radians = {theta:.6f} radians")
print(f"the hand formula degrees * pi / 180 gives {degrees * math.pi / 180:.6f}")
print(f"arc length s = r * abs(theta) = {radius * abs(theta):.6f}")
print(f"size in full turns: {abs(Fraction(degrees, 360))}; that fraction of the circumference: {float(abs(Fraction(degrees, 360))) * 2 * math.pi * radius:.6f}")
print(f"one radian in degrees: {math.degrees(1.0):.4f}")

# %% [markdown]
# **What to notice.** 150/180 reduces to 5/6, so 150 degrees is 5π/6 ≈ 2.617994 radians. The arc length agrees with "that fraction of the circumference", the second route used in the lesson. Try −90 degrees: θ is negative for the clockwise turn, but its distance is positive. One radian is about 57.3 degrees: an angle of 1 is a large turn.

# %%
show("017_radian_arc.png")

# %% [markdown]
# **What to notice in the picture.** Left: the thick arc has the same length as the radius, and the angle it spans is one radian. Right: the same turns named in degrees and in radians.

# %% [markdown]
# ## Step 2: the degrees mistake
#
# The cell puts degrees into `math.sin`, which expects radians, and then does it correctly.
#
# **Say it aloud:** "math dot sine of math dot radians of ninety": convert first, then take the sine.
#
# **Predict first:** `math.sin(90)` is the sine of 90 radians. How many full turns is 90 radians, roughly? Do you expect the result to be 1?

# %%
angle_in_degrees = 90      # <- edit me (try 30, 45, 180)

print("math.sin(angle_in_degrees)               =", round(math.sin(angle_in_degrees), 6))
print("math.sin(math.radians(angle_in_degrees)) =", round(math.sin(math.radians(angle_in_degrees)), 6))
print("the angle read as radians is", round(angle_in_degrees / (2 * math.pi), 4), "full turns")

# %% [markdown]
# **What to notice.** No error message appears for the wrong line. 90 radians is 14.3239 full turns, and its sine is 0.893997, not 1. Put the unit in the variable name so that the mistake is visible when you read the code.

# %% [markdown]
# ## Step 3: a point on the unit circle
#
# The cell takes one angle and prints the point `(cos θ, sin θ)`, the sum of the squares, the quadrant, and what a full turn, a negation and a half turn do to the point.
#
# **Say it aloud:** "cosine theta is the horizontal coordinate and sine theta is the vertical coordinate of the point reached by turning theta from the point one, zero."
#
# **Predict first:** for θ = 2 radians, between which two of 0, π/2, π, 3π/2 does the angle lie? Which quadrant is that, and what are the signs of the cosine and the sine?

# %%
theta = 2.0            # <- edit me (try 0.5, 4.0, -1.0, 7.0)

c, s = math.cos(theta), math.sin(theta)
print("point (cos, sin):", round(c, 6), round(s, 6))
print("cos^2 + sin^2   :", round(c * c + s * s, 12))

turn = theta % (2 * math.pi)          # the same point, with the angle moved into [0, 2*pi)
quadrant = ["I", "II", "III", "IV"][int(turn // (math.pi / 2))]
print("angle reduced to one turn:", round(turn, 6), "-> quadrant", quadrant)

print("one more full turn:", round(math.cos(theta + 2 * math.pi), 6), round(math.sin(theta + 2 * math.pi), 6))
print("negated angle     :", round(math.cos(-theta), 6), round(math.sin(-theta), 6))
print("half turn added   :", round(math.cos(theta + math.pi), 6), round(math.sin(theta + math.pi), 6))

# %% [markdown]
# **What to notice.** For θ = 2 the point is about (−0.416147, 0.909297), in quadrant II: cosine negative, sine positive. The sum of squares is 1. A full turn gives the same point; negating the angle keeps the cosine and negates the sine; a half turn negates both. (The quadrant line ignores the special case of a point exactly on an axis.)

# %%
show("017_unit_circle.png")

# %% [markdown]
# **What to notice in the picture.** The solid horizontal segment is cos θ, the dashed vertical segment is sin θ, and the radius of length 1 closes a right triangle: that triangle is the identity cos² θ + sin² θ = 1.

# %% [markdown]
# ## Step 4: a plot you can change: the point and its two coordinates
#
# The cell draws the unit circle, the point for your angle, and the two coordinate segments.
#
# **Say it aloud:** "the horizontal segment is cosine theta; the vertical segment is sine theta."
#
# **Predict first:** for θ = 4.0 radians, in which quadrant will the dot be? Will the horizontal segment point left or right?

# %%
theta = 4.0            # <- edit me (try 0.5, 2.0, 5.5, -1.0)

fig, ax = plt.subplots(figsize=(5.5, 5.5))
t = np.linspace(0.0, 2.0 * np.pi, 400)
ax.plot(np.cos(t), np.sin(t), color="#555555", lw=1.2)
ax.axhline(0.0, color="#555555", lw=0.8)
ax.axvline(0.0, color="#555555", lw=0.8)
x, y = math.cos(theta), math.sin(theta)
ax.plot([0, x], [0, y], color="black", lw=2)
ax.plot([0, x], [0, 0], color="#0072B2", lw=5, solid_capstyle="butt", label=f"cos θ = {x:.4f}")
ax.plot([x, x], [0, y], color="#E69F00", lw=5, ls=(0, (3, 1)), label=f"sin θ = {y:.4f}")
ax.plot([x], [y], marker="o", color="black", ms=9)
ax.set_xlim(-1.4, 1.4)
ax.set_ylim(-1.4, 1.4)
ax.set_aspect("equal")
ax.set_xlabel("horizontal coordinate x")
ax.set_ylabel("vertical coordinate y")
ax.set_title(f"The point for θ = {theta} radians")
ax.legend(loc="upper right", fontsize=9)
show_figure(fig)

# %% [markdown]
# **What to notice.** For θ = 4.0 the turn is past a half turn (π ≈ 3.14) and short of three quarters (≈ 4.71): quadrant III. Both segments are negative: the solid one points left and the dashed one points down. Change θ and check your prediction of the quadrant each time.

# %% [markdown]
# ## Step 5: the table of exact values from two triangles
#
# The cell builds the values at π/6, π/4 and π/3 from the side lengths of the two special triangles and compares them with `math.sin` and `math.cos`.
#
# **Say it aloud:** "sine is opposite over hypotenuse; cosine is adjacent over hypotenuse; tangent is opposite over adjacent."
#
# **Predict first:** in the triangle with sides 1, √3, 2, which side is opposite the 30 degree angle? What is sin(π/6)?

# %%
root2, root3 = math.sqrt(2.0), math.sqrt(3.0)
#           name    angle        opposite adjacent hypotenuse
triangles = [
    ("pi/6", math.pi / 6, 1.0,   root3, 2.0),
    ("pi/4", math.pi / 4, 1.0,   1.0,   root2),
    ("pi/3", math.pi / 3, root3, 1.0,   2.0),
]
print("angle  opp/hyp   math.sin  adj/hyp   math.cos  opp/adj   math.tan")
for name, angle, opp, adj, hyp in triangles:
    print(f"{name:<6} {opp / hyp:<9.6f} {math.sin(angle):<9.6f} {adj / hyp:<9.6f} {math.cos(angle):<9.6f} "
          f"{opp / adj:<9.6f} {math.tan(angle):<9.6f}")

print("5*pi/6 (quadrant II):", round(math.sin(5 * math.pi / 6), 6), round(math.cos(5 * math.pi / 6), 6))
print("math.tan(math.pi / 2):", math.tan(math.pi / 2))

# %% [markdown]
# **What to notice.** Each ratio of sides equals the library value. 5π/6 has the sine of π/6 and the negated cosine. The last line prints a number near 1.6 × 10¹⁶: the float `math.pi / 2` is not exactly π/2, so Python divides by a tiny nonzero cosine. The exact tangent at π/2 is undefined.

# %%
show("017_special_triangles.png")

# %% [markdown]
# **What to notice in the picture.** Every entry of the table is a ratio of two of the labelled sides.

# %% [markdown]
# ## Step 6: the rotation formula and the angle addition formulas
#
# The cell defines `rotate(x, y, alpha)` from the lesson's formula, turns a point, and checks that two turns in a row equal one turn by the sum of the angles.
#
# **Say it aloud:** "the new x is x cos alpha minus y sine alpha; the new y is x sine alpha plus y cos alpha."
#
# **Predict first:** where does the point (3, 4) go under a quarter turn (α = π/2)? What is its distance from the origin before and after?

# %%
def rotate(x, y, alpha):
    """Turn the point (x, y) counterclockwise about the origin by alpha radians."""
    return (x * math.cos(alpha) - y * math.sin(alpha),
            x * math.sin(alpha) + y * math.cos(alpha))


point = (3.0, 4.0)         # <- edit me
alpha = math.pi / 2        # <- edit me (try math.pi, 0.3, -1.0)
beta = 0.5                 # <- edit me

turned = rotate(point[0], point[1], alpha)
print("turned point:", round(turned[0], 6), round(turned[1], 6))
print("length before and after:", round(math.hypot(*point), 6), round(math.hypot(*turned), 6))

on_circle = (math.cos(beta), math.sin(beta))
after = rotate(on_circle[0], on_circle[1], alpha)
print("(cos beta, sin beta) turned by alpha:", round(after[0], 6), round(after[1], 6))
print("cos(alpha + beta), sin(alpha + beta):", round(math.cos(alpha + beta), 6), round(math.sin(alpha + beta), 6))
print("sin(alpha) + sin(beta), the wrong rule:", round(math.sin(alpha) + math.sin(beta), 6))

# %% [markdown]
# **What to notice.** (3, 4) goes to (−4, 3) and keeps its length 5. Turning the point at angle β by α gives the point at angle α + β: the two printed pairs agree, and that agreement is the pair of angle addition formulas. The wrong rule "sine of a sum is the sum of the sines" gives 1.479426, a value that a sine cannot take.

# %%
show("017_angle_addition.png")

# %% [markdown]
# **What to notice in the picture.** Left: where a turn by α sends the two unit directions. Right: a turn by β followed by a turn by α is one turn by α + β.

# %% [markdown]
# ## Step 7: one principal angle, many solutions
#
# The cell evaluates `math.asin(u)` and lists the solutions of sin θ = u in several turns.
#
# **Say it aloud:** "arc sine of u is the angle between minus pi over two and pi over two whose sine is u."
#
# **Predict first:** for u = 0.5, which two angles between 0 and 2π have that sine? Give them as fractions of π.

# %%
u = 0.5                # <- edit me (try -0.5, 0.9, 1.0; a value above 1 raises ValueError)

principal = math.asin(u)
mirror = math.pi - principal
print("principal angle:", round(principal, 6), "=", round(principal / math.pi, 6), "* pi")
print("mirror angle   :", round(mirror, 6), "=", round(mirror / math.pi, 6), "* pi")
for k in [-1, 0, 1]:
    a, b = principal + 2 * k * math.pi, mirror + 2 * k * math.pi
    print(f"k = {k:>2}: {a:>10.6f} (sine {math.sin(a):.6f})   {b:>10.6f} (sine {math.sin(b):.6f})")
print("asin(sin(mirror)) returns", round(math.asin(math.sin(mirror)), 6), "and not", round(mirror, 6))
print("the reciprocal 1 / sin(u) is a different thing:", round(1 / math.sin(u), 6))

# %% [markdown]
# **What to notice.** For u = 0.5 the principal angle is π/6 and the mirror angle is 5π/6; every listed angle has sine 0.5. `asin(sin(5π/6))` returns π/6: arcsine always answers with the principal angle. The reciprocal `1/sin(0.5)` is 2.08583 and has nothing to do with an inverse function.

# %%
show("017_arcsin_branch.png")

# %% [markdown]
# **What to notice in the picture.** The dashed line at height 1/2 crosses the thin curve many times and the thick restricted piece once, at the star.

# %% [markdown]
# ## Step 8: a wave whose four constants you can change
#
# The cell draws `f(t) = A sin(ωt + φ) + c`, marks the center line and the samples at whole values of t, and prints the amplitude, range and period.
#
# **Say it aloud:** "f of t equals A times sine of omega t plus phi, plus c. The period is two pi over the absolute value of omega."
#
# **Predict first:** for A = 3, ω = 2π, φ = 0, c = 1: what are the range and the period? What value do the samples at t = 0, 1, 2, 3 take?

# %%
A = 3.0                # <- edit me (try -2.0)
omega = 2 * math.pi    # <- edit me (try 4.0, math.pi, 1.0)
phi = 0.0              # <- edit me (try math.pi / 2)
c = 1.0                # <- edit me

period = 2 * math.pi / abs(omega)
print("amplitude:", abs(A), " center:", c, " range:", [c - abs(A), c + abs(A)])
print("period 2*pi/|omega|:", round(period, 6), " frequency in cycles per unit of t:", round(1 / period, 6))

t = np.linspace(0.0, 3.0, 1201)
f = A * np.sin(omega * t + phi) + c
whole = np.arange(0, 4)
samples = A * np.sin(omega * whole + phi) + c
print("samples at t = 0, 1, 2, 3:", np.round(samples, 6) + 0.0)

fig, ax = plt.subplots(figsize=(9.0, 3.8))
ax.plot(t, f, color="#0072B2", lw=2, label="f(t)")
ax.axhline(c, color="#555555", lw=1.2, ls="--", label="center c")
ax.plot(whole, samples, ls="none", marker="s", color="#D55E00", ms=9, label="samples at whole t")
ax.set_xlabel("t")
ax.set_ylabel("f(t)")
ax.set_title("A sin(ωt + φ) + c with the constants of this cell")
ax.grid(alpha=0.3)
ax.legend(loc="upper right", fontsize=9)
show_figure(fig)

# %% [markdown]
# **What to notice.** With the starting values the range is [−2, 4] and the period is 1, and all four samples equal 1: samples taken once per period hide the oscillation. Set `omega = 1.0` and see a period of 6.283185: an angular frequency of 1 is not "one cycle per unit of t". Set `A = -2.0` and see the amplitude stay positive while the graph turns upside down.
#
# Since `ωt + φ = ω(t + φ/ω)` for ω ≠ 0, the horizontal shift from phase zero is `−φ/ω`. Its direction depends on both signs. The graph does not select unique constants: replacing A = 3, φ = 0 by A = −3, φ = π gives the same wave. Choosing A > 0, ω > 0 and `0 ≤ φ < 2π` removes that ambiguity for a nonconstant wave.

# %%
show("017_wave_parameters.png")

# %% [markdown]
# **What to notice in the picture.** The lesson's version of the same wave, with the amplitude and the period marked by arrows.

# %% [markdown]
# ## Step 9: `atan` loses the quadrant, `atan2` keeps it
#
# The cell takes one point and compares the angle from `math.atan(y / x)` with the angle from `math.atan2(y, x)`.
#
# **Say it aloud:** "a tan two of y and x": the vertical coordinate comes first.
#
# **Predict first:** the point (−3, −3) is in which quadrant? What slope y/x does it have, and which other quadrant has points with the same slope?

# %%
x, y = -3.0, -3.0      # <- edit me (try (1, 1), (-1, 1), (1, -1); x = 0 makes y / x fail)

print("slope y / x:", y / x)
print("atan(y / x) in degrees :", round(math.degrees(math.atan(y / x)), 4))
print("atan2(y, x) in degrees :", round(math.degrees(math.atan2(y, x)), 4))
print("atan2(x, y), arguments swapped:", round(math.degrees(math.atan2(x, y)), 4))

# %% [markdown]
# **What to notice.** The slope is 1.0, the same as for a point in quadrant I, so `atan` answers 45 degrees. `atan2` uses both signs and answers −135 degrees, the direction of quadrant III (the same direction as 225 degrees). For this symmetric point the swapped call gives the same answer by coincidence; try (−1, 1) to see the swap move the point to the opposite quadrant.
#
# A direction requires a nonzero point. At x = 0 and y ≠ 0, `atan2` still finds the vertical direction, though this cell's earlier division by x fails. The origin has no direction; a value returned by `atan2(0, 0)` is a software convention.

# %% [markdown]
# ## Step 10: the Transformer's positional table is made of points on circles
#
# The cell reconstructs the positional-encoding formula of `code/transformer.py` lines 232 to 238 with NumPy float64 for a small model. It prints one row, checks the sum of squares of each row, and predicts the row `k` positions later with the angle addition formulas. Float64 uses 64 bits per value; the repository's PyTorch implementation uses float32 by default, with 32 bits and less precision. This cell does not measure that implementation's rounding error.
#
# **Say it aloud:** "p e, all rows, even columns, is assigned the sine of pos times div; p e, all rows, odd columns, is assigned the cosine of pos times div."
#
# **Predict first:** with D = 4 the frequencies are 1 and 0.01. For row 3, what are the signs of sin(3) and cos(3)? (3 radians is in which quadrant?) What is the sum of the squares of the four entries of any row?

# %%
max_len, d_model = 16, 4     # <- edit me (d_model must be even; try 8)
k = 3                        # <- edit me (the offset)

pos = np.arange(max_len, dtype=np.float64).reshape(max_len, 1)
div = np.exp(np.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
pe = np.zeros((max_len, d_model))
pe[:, 0::2] = np.sin(pos * div)
pe[:, 1::2] = np.cos(pos * div)

print("angular frequencies div:", np.round(div, 6))
print("row 3:", np.round(pe[3], 6))
print("sum of squares of each row:", np.round((pe ** 2).sum(axis=1)[:4], 6), "... expected", d_model / 2)

predicted = np.zeros(d_model)
for i in range(d_model // 2):
    s, c = pe[0, 2 * i], pe[0, 2 * i + 1]
    b = k * div[i]
    predicted[2 * i] = s * math.cos(b) + c * math.sin(b)
    predicted[2 * i + 1] = c * math.cos(b) - s * math.sin(b)
print(f"row 0 rotated by the angles {k} * div:", np.round(predicted, 6))
print(f"row {k} of the table:              ", np.round(pe[k], 6))

# %% [markdown]
# **What to notice.** 3 radians is in quadrant II, so sin(3) ≈ 0.14112 is positive and cos(3) ≈ −0.989992 is negative. In exact arithmetic, every row has sum of squares D/2, because each (sine, cosine) pair is a point on the unit circle. The printed sums are rounded float64 measurements. Rotating each pair of row 0 by `k * div[i]` agrees with row k to the displayed precision. The angle addition proof establishes the identity for every position; this cell checks the one shift from row 0 in float64.

# %%
show("017_positional_pairs.png")

# %% [markdown]
# **What to notice in the picture.** First panel: the fast pair, one radian per position. Second panel: the slow pair, 0.01 radian per position. Third panel: the two sine columns as waves along the position axis.

# %% [markdown]
# ## Try it 1
#
# Convert 225 degrees to radians as an exact fraction of π and as a float. Then find the exact cosine and sine by hand (which quadrant? which related acute angle?) and check them.

# %%
# Worked answer 1.
print("225 degrees =", Fraction(225, 180), "* pi =", round(math.radians(225), 6), "radians")
# 225 = 180 + 45: a half turn plus pi/4, quadrant III, both coordinates negative.
by_hand_cos, by_hand_sin = -math.sqrt(2) / 2, -math.sqrt(2) / 2
print("by hand:", round(by_hand_cos, 6), round(by_hand_sin, 6))
print("library:", round(math.cos(math.radians(225)), 6), round(math.sin(math.radians(225)), 6))

# %% [markdown]
# **Answer.** 225/180 = 5/4, so the angle is 5π/4. It is π + π/4, in quadrant III. The half-turn rule negates both coordinates of the point for π/4: (−√2/2, −√2/2) ≈ (−0.707107, −0.707107).

# %% [markdown]
# ## Try it 2
#
# Use the angle addition formula to find the exact value of cos(75 degrees) = cos(π/4 + π/6). Check it with `math.cos`.

# %%
# Worked answer 2.
# cos(a + b) = cos a cos b - sin a sin b, with a = pi/4 and b = pi/6:
# (sqrt2/2)(sqrt3/2) - (sqrt2/2)(1/2) = (sqrt6 - sqrt2)/4
exact = (math.sqrt(6) - math.sqrt(2)) / 4
print("(sqrt(6) - sqrt(2)) / 4 =", round(exact, 6))
print("math.cos(75 degrees)    =", round(math.cos(math.radians(75)), 6))

# %% [markdown]
# **Answer.** cos(75°) = (√6 − √2)/4 ≈ 0.258819. The lesson found sin(75°) = (√6 + √2)/4; the squares of the two add to (8 − 2√12 + 8 + 2√12)/16 = 1.

# %% [markdown]
# ## Try it 3
#
# Find every θ in [0, 2π) with cos θ = −1/2. Then say which one `math.acos(-0.5)` returns and why.

# %%
# Worked answer 3.
principal = math.acos(-0.5)                 # arccosine returns an angle in [0, pi]
other = 2 * math.pi - principal             # the mirror image across the horizontal axis
for angle in [principal, other]:
    print(round(angle / math.pi, 6), "* pi, cosine", round(math.cos(angle), 6))

# %% [markdown]
# **Answer.** 2π/3 and 4π/3 (0.666667π and 1.333333π). Two points of the circle share a horizontal coordinate: they are mirror images across the horizontal axis, so the second angle is 2π minus the first. `math.acos` returns 2π/3, the one in [0, π].

# %% [markdown]
# ## Try it 4
#
# A wave is `g(t) = -2 sin(4t) + 3`. State its amplitude, center, range and period. Then confirm them from 2001 samples over one period.

# %%
# Worked answer 4.
A, omega, c = -2.0, 4.0, 3.0
period = 2 * math.pi / abs(omega)
t = np.linspace(0.0, period, 2001)
g = A * np.sin(omega * t) + c
print("period:", round(period, 6))
print("largest and smallest sample:", round(float(g.max()), 6), round(float(g.min()), 6))
print("amplitude:", round(float(g.max() - g.min()) / 2, 6), " center:", round(float(g.max() + g.min()) / 2, 6))
print("g at the start and one period later:", round(float(g[0]), 6), round(float(g[-1]), 6))

# %% [markdown]
# **Answer.** Amplitude |−2| = 2, center 3, range [1, 5], period 2π/4 = π/2 ≈ 1.570796. The minus sign turns the graph upside down; it does not make the amplitude negative.

# %% [markdown]
# ## Try it 5
#
# In the positional table with D = 4, the first pair of columns holds (sin pos, cos pos). Find a position between 1 and 100 whose first pair is closest to the first pair of position 0. Explain the answer with the number 2π. Then look at the second pair for that position.

# %%
# Worked answer 5.
best, best_gap = None, None
for p in range(1, 101):
    gap = math.hypot(math.sin(p) - 0.0, math.cos(p) - 1.0)     # distance from the point for position 0
    if best_gap is None or gap < best_gap:
        best, best_gap = p, gap
print("closest position:", best, " distance:", round(best_gap, 6))
print("that position in full turns:", round(best / (2 * math.pi), 6))
print("second pair at that position:", round(math.sin(best * 0.01), 6), round(math.cos(best * 0.01), 6), " at position 0: 0.0 1.0")

# %% [markdown]
# **Answer.** Position 44: 44 radians is about 7.002817 full turns (the printed values are rounded to six decimal places), so the point has almost returned to its start (distance about 0.017703). The second pair turns 100 times more slowly and is at about (0.425939, 0.904752), far from (0, 1). One pair alone confuses positions that are a whole number of turns apart; several pairs with different frequencies tell them apart.

# %%
tmp.cleanup()
print("temporary folder removed")
