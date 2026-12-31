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
# # Notebook pq018: Complex numbers and rotations, step by step
#
# Companion to [lesson 018](../../prereq/lessons/02_algebra/018_complex_numbers_and_rotations.md). It follows the lesson in the same order. Use it as a workbench: change a number, predict, run, compare.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. The notebook uses the standard library, NumPy and Matplotlib. Figures are drawn into a temporary folder that is deleted at the end; nothing else is written to disk.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the libraries and finds the lesson's figure script `code/prereq_steps/figures/f018.py` by walking up from the current folder. It draws the lesson's seven figures into a temporary folder. The helper `show(name)` displays one of them, and `show_figure(fig)` displays a plot made in this notebook.
#
# **Say it aloud:** "import cmath" loads the standard module for complex mathematics; "import numpy as np" loads the array library under the short name np.
#
# **Predict first:** the cell prints the names of the figures. The lesson shows seven pictures. Which topics do you expect in the names?

# %%
import cmath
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
    candidate = folder / "code" / "prereq_steps" / "figures" / "f018.py"
    if candidate.exists():
        script = candidate
        break
spec = importlib.util.spec_from_file_location("f018", script)
f018 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f018)

tmp = tempfile.TemporaryDirectory(prefix="pq018_")
figure_paths = {p.name: p for p in f018.make(Path(tmp.name))}


def show(name):
    """Display one of the lesson's figures, drawn a moment ago by the figure script."""
    display(Image(filename=str(figure_paths[name])))


def show_figure(fig):
    """Display a Matplotlib figure made in this notebook, then close it."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    display(Image(data=buffer.getvalue()))


def tidy(z, places=6):
    """Round both parts of a complex number, and turn a negative zero into zero, for printing."""
    return complex(round(z.real, places) + 0.0, round(z.imag, places) + 0.0)


print(sorted(figure_paths))

# %% [markdown]
# **What to notice.** Seven names, each starting with the lesson number 018. The helper `tidy` is only for printing: it rounds the two parts of a complex number.

# %% [markdown]
# ## Step 1: a complex number is a pair with two rules
#
# The cell stores a complex number as a pair (a, b) and types the two rules as functions. Then it compares with Python's built-in complex type.
#
# **Say it aloud:** "the pair a, b times the pair c, d is the pair a c minus b d, a d plus b c."
#
# **Predict first:** with z = (2, 3) and w = (4, −1), compute the four products ac, bd, ad, bc on paper. What are the two parts of the product? What is (0, 1) times (0, 1)?

# %%
def add(z, w):
    a, b = z
    c, d = w
    return (a + c, b + d)


def mul(z, w):
    a, b = z
    c, d = w
    return (a * c - b * d, a * d + b * c)


z = (2, 3)          # <- edit me: the pair (real part, imaginary part)
w = (4, -1)         # <- edit me

print("z + w =", add(z, w))
print("z * w =", mul(z, w))
print("i * i =", mul((0, 1), (0, 1)))
print("Python's complex type:", complex(*z) + complex(*w), complex(*z) * complex(*w))

power = (1, 0)
for n in range(1, 9):
    power = mul(power, (0, 1))
    print(f"i^{n} = {power}", end="   ")

# %% [markdown]
# **What to notice.** The product is (11, 10): 8 − (−3) = 11 and −2 + 12 = 10. The pair (0, 1), which is i, squares to (−1, 0). Python's own type gives the same sum and product. The powers of i repeat with period 4. (`complex(*z)` unpacks the pair into the two arguments of `complex`.)

# %%
show("018_add_multiply.png")

# %% [markdown]
# **What to notice in the picture.** Left: addition places one arrow at the tip of the other. Right: each multiplication by i is a quarter turn.

# %% [markdown]
# ## Step 2: the conjugate and exact division
#
# The cell divides two complex numbers with exact fractions: multiply top and bottom by the conjugate of the bottom, then divide by a real number.
# Use integers or `Fraction` values for every coordinate of both pairs, and keep the denominator pair nonzero. `Fraction(numerator, denominator)` requires rational-number types; two floats are not accepted. Use built-in complex division for float coordinates.
#
# **Say it aloud:** "z over w equals z times w bar, over w times w bar"; "w times w bar is c squared plus d squared".
#
# **Predict first:** for (3 + 2i)/(1 − i): what is the conjugate of the denominator, what is the real denominator after multiplying, and what are the two parts of the quotient?

# %%
def conj(z):
    a, b = z
    return (a, -b)


def divide(z, w):
    """Exact division of integer/Fraction pairs, with a nonzero denominator pair."""
    c, d = w
    size = c * c + d * d
    if size == 0:
        raise ZeroDivisionError("division by the complex number zero")
    top = mul(z, conj(w))
    return (Fraction(top[0], size), Fraction(top[1], size))


z = (3, 2)          # <- edit me (whole numbers)
w = (1, -1)         # <- edit me (try (0, 0) to see the error, then change it back)

print("conj(w)      =", conj(w))
print("w * conj(w)  =", mul(w, conj(w)))
print("z * conj(w)  =", mul(z, conj(w)))
q = divide(z, w)
print("z / w        =", q[0], "+", q[1], "i")
print("check, (z / w) * w =", mul(q, w))
print("Python floats:", complex(*z) / complex(*w))

# %% [markdown]
# **What to notice.** The conjugate of 1 − i is 1 + i; the real denominator is 2; the quotient is 1/2 + 5/2 i. Multiplying back returns (3, 2). Python's float division prints the same numbers as decimals.

# %%
show("018_complex_plane.png")

# %% [markdown]
# **What to notice in the picture.** The conjugate is the mirror image across the real axis; the arrow's length, the modulus, is the hypotenuse of the triangle with legs 3 and 4.

# %% [markdown]
# ## Step 3: modulus, distance, and the two different squares
#
# The cell computes the modulus, the squared modulus two ways, the plain square, and the distance between two numbers. Then it tries to compare two complex numbers with `<`.
#
# **Say it aloud:** "the modulus of z is the square root of a squared plus b squared"; "the squared modulus is z times z bar".
#
# **Predict first:** for z = 3 − 4i: the modulus, the squared modulus, and z². Are the last two equal?

# %%
z = 3 - 4j          # <- edit me
w = 1 + 2j          # <- edit me

print("abs(z)            :", abs(z))
print("abs(z) ** 2       :", abs(z) ** 2)
print("z * z.conjugate() :", z * z.conjugate())
print("z ** 2            :", z ** 2)
print("distance |z - w|  :", round(abs(z - w), 6))
try:
    print(z < w)
except TypeError as e:
    print(type(e).__name__ + ":", e)
print("comparing the moduli is allowed:", abs(z) < abs(w))

# %% [markdown]
# **What to notice.** The modulus is 5.0 and the squared modulus is 25.0, also equal to `z * z.conjugate()`, which prints as `(25+0j)`. The plain square is `(-7-24j)`: a different number. `z < w` raises a `TypeError`, because complex numbers have no order; their moduli are real numbers and can be compared.

# %% [markdown]
# ## Step 4: polar form and back
#
# The cell converts a complex number to its modulus and principal argument, and back.
#
# **Say it aloud:** "z equals r times, cos theta plus i sine theta"; "theta is a tan two of the imaginary part and the real part".
#
# **Predict first:** for z = −1 − i: which quadrant? What is r? What is the principal argument as a multiple of π? (The principal argument lies in the interval from −π, excluded, to π, included.)

# %%
z = -1 - 1j         # <- edit me (try 1 + 1j, -2 + 0j, 3 - 4j, -1 + 0.001j, -1 - 0.001j)

r = math.hypot(z.real, z.imag)
theta = math.atan2(z.imag, z.real)
print("r     =", round(r, 6))
print("theta =", round(theta, 6), "=", round(theta / math.pi, 4), "* pi")
print("back  =", tidy(complex(r * math.cos(theta), r * math.sin(theta))))
print("cmath.polar(z) =", tuple(round(v, 6) for v in cmath.polar(z)))
print("the same point with one more full turn:", tidy(cmath.rect(r, theta + 2 * math.pi)))
print("atan(b / a) would give", round(math.atan(z.imag / z.real) / math.pi, 4), "* pi")

# %% [markdown]
# **What to notice.** −1 − i is in quadrant III; r = √2 ≈ 1.414214 and the principal argument is −0.75π. Adding a full turn to the angle gives the same point. `atan(b/a)` gives 0.25π, the angle of the opposite point 1 + i: it loses the quadrant. Try the two values near −1 on the list: their arguments are almost 2π apart.

# %%
show("018_polar_branch.png")

# %% [markdown]
# **What to notice in the picture.** Left: two arguments for one point. Right: the principal argument follows the turn up to π and then jumps down by 2π.

# %% [markdown]
# ## Step 5: a plot you can change: lengths multiply, angles add
#
# The cell takes two complex numbers given by length and angle (in degrees), multiplies them, and draws all three.
#
# **Say it aloud:** "r cis alpha times s cis beta equals r s cis of alpha plus beta."
#
# **Predict first:** for lengths 2 and 1.5 and angles 30 and 100 degrees: the length and the angle of the product. In which quadrant will it be?

# %%
r1, deg1 = 2.0, 30.0        # <- edit me: length and angle (degrees) of z
r2, deg2 = 1.5, 100.0       # <- edit me: length and angle (degrees) of w

z = cmath.rect(r1, math.radians(deg1))
w = cmath.rect(r2, math.radians(deg2))
p = z * w
print("z =", tidy(z, 4), " w =", tidy(w, 4))
print("z * w =", tidy(p, 4))
print("length of the product:", round(abs(p), 6), " r1 * r2 =", r1 * r2)
print("angle of the product in degrees:", round(math.degrees(cmath.phase(p)), 4), " deg1 + deg2 =", deg1 + deg2)

fig, ax = plt.subplots(figsize=(5.8, 5.8))
lim = max(abs(z), abs(w), abs(p)) * 1.25
ax.axhline(0.0, color="#555555", lw=0.8)
ax.axvline(0.0, color="#555555", lw=0.8)
for value, name, color, style in [(z, "z", "#0072B2", "-"), (w, "w", "#009E73", "--"), (p, "z·w", "#D55E00", "-.")]:
    ax.plot([0, value.real], [0, value.imag], color=color, ls=style, lw=2.5, marker="o", markevery=[1], label=name)
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_aspect("equal")
ax.set_xlabel("real part")
ax.set_ylabel("imaginary part")
ax.set_title("z, w and their product")
ax.grid(alpha=0.3)
ax.legend(loc="lower right")
show_figure(fig)

# %% [markdown]
# **What to notice.** The product has length 2 × 1.5 = 3 and angle 30 + 100 = 130 degrees, in quadrant II. Try angles whose sum passes 180 degrees, for example 100 and 100: the reported angle is then −160, which is 200 minus a full turn. The point is right; the principal argument has wrapped.

# %%
show("018_product_angles.png")

# %% [markdown]
# **What to notice in the picture.** The lesson's example: lengths 2 and 3 give 6, angles 30° and 60° give 90°.

# %% [markdown]
# ## Step 6: multiplying by cis α is the rotation of lesson 017
#
# The cell rotates a point two ways: with the two-line rotation formula of lesson 017, and with one complex multiplication.
#
# **Say it aloud:** "cos alpha plus i sine alpha, times x plus i y."
#
# **Predict first:** what is i × (3 + 4i)? Which rotation angle does multiplying by i correspond to?

# %%
x, y = 3.0, 4.0             # <- edit me
alpha = math.pi / 2         # <- edit me (try 0.7, math.pi, -1.0)

by_formula = (x * math.cos(alpha) - y * math.sin(alpha), x * math.sin(alpha) + y * math.cos(alpha))
by_product = complex(math.cos(alpha), math.sin(alpha)) * complex(x, y)
print("rotation formula of lesson 017:", tuple(round(v, 6) + 0.0 for v in by_formula))
print("one complex multiplication    :", tidy(by_product))
print("i * (x + iy)                  :", 1j * complex(x, y))
print("lengths before and after      :", round(math.hypot(x, y), 6), round(abs(by_product), 6))

# %% [markdown]
# **What to notice.** Both ways give (−4, 3) for a quarter turn, the same as `1j * (3 + 4j)`, and the length stays 5. One multiplication by a number of modulus 1 is one rotation.

# %% [markdown]
# ## Step 6a: from cis(θ) to e^(iθ)
#
# Follow the bridge in lesson 018: the multiplication law, repeated small multiplications, Euler notation, the series preview, and the five identities. The law is proved using angle addition. The infinite limits are only stated and checked here; lesson 042 supplies the Taylor tools needed for a proof.
#
# First check the multiplication law with exact coordinate pairs and a separate trigonometric example.
#
# **Say it aloud:** “cis of a plus b equals cis of a times cis of b; cis of zero equals one.”
#
# **Predict first:** what are two quarter-turn multipliers multiplied together? Does adding the multipliers give the same answer?

# %%
import math
from fractions import Fraction as F

def mul(z, w):
    a, b = z
    c, d = w
    return (a * c - b * d, a * d + b * c)

print("2^(1+2), 2^1 * 2^2:", 2 ** (1 + 2), 2 ** 1 * 2 ** 2)
print("two quarter turns:", mul((0, 1), (0, 1)))
z = (F(3, 5), F(4, 5))
w = (F(5, 13), F(12, 13))
product = mul(z, w)
print("rational unit-circle product:", product[0], product[1])
print("squared modulus:", product[0] ** 2 + product[1] ** 2)

def cis(angle):
    return complex(math.cos(angle), math.sin(angle))

a, b = 0.3, -0.8
print("cis sum/product difference < 1e-12:", abs(cis(a + b) - cis(a) * cis(b)) < 1e-12)
print("cis(0):", cis(0))
print("addition would give:", 1j + 1j, "but multiplication gives:", 1j * 1j)

# %% [markdown]
# **What to notice.** The exact pair product stays on the unit circle. The addition result is 2i, while the product is −1. The exponential law turns addition of inputs into multiplication of outputs; it does not identify a unique base.
#
# Now compute `(1+iθ/n)^n` with exact rational pairs next to `(1+x/n)^n` with exact real fractions. Convert only the final results to floats for comparison. The limits require fixed θ and x while n grows. Approaching a target means that for every positive tolerance there is a cutoff N after which every term stays within that tolerance. The sequence `0, 1, 0, 1, …` does not approach zero, even though it keeps returning there.
#
# **Say it aloud:** “one plus the fraction i theta over n, all to the power n.” Only i theta is divided by n; then one is added; then the whole sum is raised to n.
#
# **Predict first:** at θ = x = 1 and n = 2, find both products by hand. Must the finite complex product already have modulus one?

# %%
import math
from fractions import Fraction as F

def mul(z, w):
    a, b = z
    c, d = w
    return (a * c - b * d, a * d + b * c)

theta, x = F(1), F(1)  # <- edit me: try F(1, 2); printed bounds apply to the default
target = complex(math.cos(float(theta)), math.sin(float(theta)))
print("n    real product   complex real   complex imag   error < 1/n")
for n in [1, 2, 4, 16, 64, 256, 1024]:
    step = (F(1), theta / n)
    value = (F(1), F(0))
    for _ in range(n):
        value = mul(value, step)
    real_value = (F(1) + x / n) ** n
    approx = complex(float(value[0]), float(value[1]))
    print(f"{n:4d} {float(real_value):14.6f} {approx.real:14.6f} {approx.imag:14.6f} {abs(approx - target) < 1/n}")
    if n == 2:
        print("exact n=2: real", real_value, "; complex parts", value[0], value[1])
print(f"targets: {math.exp(float(x)):.6f} {target.real:.6f} {target.imag:.6f}")
print("n=1024: real error < 0.002:", abs(float(real_value) - math.exp(float(x))) < 0.002)
print("n=1024: complex error < 0.001:", abs(approx - target) < 0.001)
print("n=2 squared modulus:", F(3, 4) ** 2 + F(1) ** 2)

# %% [markdown]
# **What to notice.** At the defaults, the real product is 9/4 and the complex product is 3/4+i when n = 2. The latter has squared modulus 25/16. Increasing n moves the products toward e and cis(1), respectively. Exact finite arithmetic does not prove convergence of an infinite sequence.
#
# The next cell displays the lesson's new figure, drawn live by `f018.make` at the start of the notebook. Its inputs are the default θ = x = 1, independent of edits above.
#
# **Say it aloud:** “the distance from each finite product to its target decreases in this experiment.”
#
# **Predict first:** which complex endpoints will lie outside the unit circle?

# %%
show("018_euler_bridge.png")

# %% [markdown]
# **What to notice.** The circle target is fixed while n changes. Blue circles mark complex products and orange squares mark real products; line style and marker distinguish them. The middle panel has a logarithmic horizontal axis and a linear vertical axis. Its horizontal ticks `10⁰, 10¹, 10², 10³` mean `1, 10, 100, 1000`: equal steps multiply n by ten. Equal vertical steps add equal amounts to the real product. Both axes in the right panel are logarithmic. Its vertical ticks `10⁰, 10⁻¹, 10⁻², 10⁻³` mean `1, 1/10, 1/100, 1/1000`: each labelled step down divides the error by ten. The figure is numerical evidence, not a limit proof.
#
# Define `e^(iθ) = cos θ + i sin θ` for real θ in radians. This is Euler's formula. The base e is the same real constant as before; iθ is the whole exponent.
#
# **Say it aloud:** “e to the power i times theta,” not “i times e to theta.”
#
# **Predict first:** evaluate the zero, quarter-turn and half-turn cases on the unit circle. Which Python module accepts the imaginary input?

# %%
import cmath
import math

print("e rounded to six decimals:", f"{math.e:.6f}")
for name, angle, exact in [("zero", 0.0, 1), ("quarter turn", math.pi / 2, 1j),
                           ("half turn", math.pi, -1)]:
    result = cmath.exp(1j * angle)
    print(name, "exp error < 1e-12:", abs(result - exact) < 1e-12)
print("two exact quarter turns:", 1j * 1j)
try:
    math.exp(1j)
except TypeError as error:
    print(type(error).__name__ + ":", error)
print("exp(i) versus i*exp(1) differ by more than 1:", abs(cmath.exp(1j) - 1j * math.exp(1)) > 1)

# %% [markdown]
# **What to notice.** `cmath.exp` matches the three circle targets within the stated tolerance. `math.exp` rejects the complex input. The exact identity e^(iπ) = −1 comes from the half-turn coordinates; the comparison against an approximate stored π is numerical.
#
# Factorial k!, read “k factorial,” multiplies the integers 1 through k for positive integer k, with 0! = 1. The series preview uses e^z = 1+z+z²/2!+z³/3!+…, cos θ = 1−θ²/2!+θ⁴/4!−…, and sin θ = θ−θ³/3!+θ⁵/5!−…. A partial sum stops at a finite power. A nonzero polynomial's degree is its highest power with a nonzero coefficient. Here `degree` sets the exponential polynomial's last power; at degree three its cosine part has degree two and its sine part degree three. Separate the exponential partial sum into two exact rational parts, and compare each sum with its library function.
#
# At k = 0, `θ⁰/0! = 1` gives the constant term. At k = 1, `θ¹/1! = θ`; multiplying by i gives `iθ`, the term z. `theta` is a `Fraction`, so raising it to a nonnegative integer power and dividing by the integer factorial keeps an exact `Fraction`. For example, `F(2, 3) / 2` is `F(1, 3)`, not a float.
#
# Trace the first six passes at θ = 1. Each branch counts its own terms from zero to choose the sign:
#
# | k | Exact coefficient | Branch | Exponent on −1 | Sign | Incorrect `(-1) ** k` |
# | --- | --- | --- | --- | --- | --- |
# | 0 | 1 | cosine | `0 // 2 = 0` | +1 | +1 |
# | 1 | 1 | sine | `(1−1) // 2 = 0` | +1 | −1 |
# | 2 | 1/2 | cosine | `2 // 2 = 1` | −1 | +1 |
# | 3 | 1/6 | sine | `(3−1) // 2 = 1` | −1 | −1 |
# | 4 | 1/24 | cosine | `4 // 2 = 2` | +1 | +1 |
# | 5 | 1/120 | sine | `(5−1) // 2 = 2` | +1 | −1 |
#
# The correct signs alternate within each branch. `(-1) ** k` would keep every cosine sign positive and every sine sign negative.
#
# **Say it aloud:** “finite sums agree exactly after collecting parts; convergence to the functions still needs a proof.”
#
# **Predict first:** at θ = 1, stop at degree three. What real and imaginary fractions do you get?

# %%
import cmath
import math
from fractions import Fraction as F

theta = F(1)  # <- edit me: try F(1, 2); bounds were chosen for the default
print("degree     cosine sum      sine sum     all three errors < bound")
for degree, bound in [(1, 1.0), (3, 0.05), (5, 0.002), (9, 1e-6), (13, 1e-9)]:
    cos_sum = F(0)
    sin_sum = F(0)
    exp_pair = (F(0), F(0))
    i_power = (1, 0)
    for k in range(degree + 1):
        coefficient = theta ** k / math.factorial(k)
        exp_pair = (exp_pair[0] + coefficient * i_power[0],
                    exp_pair[1] + coefficient * i_power[1])
        i_power = (-i_power[1], i_power[0])
        if k % 2 == 0:
            cos_sum += (-1) ** (k // 2) * coefficient
        else:
            sin_sum += (-1) ** ((k - 1) // 2) * coefficient
    assert exp_pair == (cos_sum, sin_sum)
    exp_sum = complex(float(exp_pair[0]), float(exp_pair[1]))
    errors = [abs(exp_sum - cmath.exp(1j * float(theta))),
              abs(float(cos_sum) - math.cos(float(theta))),
              abs(float(sin_sum) - math.sin(float(theta)))]
    print(f"{degree:6d} {float(cos_sum):14.6f} {float(sin_sum):13.6f} {max(errors) < bound} ({bound:g})")
    if degree == 3:
        print("exact degree=3 parts:", cos_sum, sin_sum)
print("all finite exponential sums split into the two exact trigonometric sums")

# %% [markdown]
# **What to notice.** The degree-three sum is exactly 1/2+(5/6)i. The assert checks finite regrouping without floats. The comparisons check the three approximations against cmath.exp, math.cos and math.sin. Equality of infinite series requires a vanishing remainder and justified limits. Lesson 042 teaches the Taylor remainder tool, not a completed complex-exponential proof.
#
# Next test the product law, unit modulus, conjugate, cosine recovery, and sine recovery against `cmath.exp`. The recovered sine divides by 2i, not 2.
#
# **Say it aloud:** “cosine theta equals the quantity e to i theta plus e to minus i theta, divided by two”; “sine theta equals the quantity e to i theta minus e to minus i theta, divided by two i.” The order of subtraction matters.
#
# **Predict first:** what would the wrong sine formula give at a quarter turn?

# %%
import cmath
import math

angles = [0.0, math.pi / 2, math.pi, -1.0, 0.7]
phi = -0.4
checks = {"product law": [], "unit modulus": [], "conjugate": [], "cosine": [], "sine": []}
for theta in angles:
    plus = cmath.exp(1j * theta)
    minus = cmath.exp(-1j * theta)
    checks["product law"].append(abs(plus * cmath.exp(1j * phi) - cmath.exp(1j * (theta + phi))) < 1e-12)
    checks["unit modulus"].append(abs(abs(plus) - 1) < 1e-12)
    checks["conjugate"].append(abs(plus.conjugate() - minus) < 1e-12)
    checks["cosine"].append(abs((plus + minus) / 2 - math.cos(theta)) < 1e-12)
    checks["sine"].append(abs((plus - minus) / (2j) - math.sin(theta)) < 1e-12)
for name, results in checks.items():
    print(name, "all five errors < 1e-12:", all(results))
print("quarter-turn sine with missing i:", (1j - (-1j)) / 2)
print("quarter-turn sine with 2i:", (1j - (-1j)) / (2j))

# %% [markdown]
# **What to notice.** All five identities pass at all five displayed inputs. Omitting i returns i instead of the real sine value one at the quarter turn. The full complex error check detects an unwanted imaginary part.
#
# Finally read one RoPE pair and one sinusoidal-table pair using the same exponential. RoPE rotates `(x1,x2)` as `x1+i*x2`. The original Transformer's table stores `(sin,cos)`, so its even column is the exponential's imaginary part and its odd column is the real part.
#
# **Say it aloud:** “multiply the coordinate pair by e to i m theta”; “store imaginary part first and real part second in this positional table.”
#
# **Predict first:** for D = 4, pair p = 1 and position 3, find the frequency and angle. Which table column receives cosine?

# %%
import cmath
import math

q = 2 + 3j
m, theta = 3, 0.25
angle = m * theta
turned = q * cmath.exp(1j * angle)
by_coordinates = complex(q.real * math.cos(angle) - q.imag * math.sin(angle),
                         q.real * math.sin(angle) + q.imag * math.cos(angle))
print("RoPE pair formulas agree within 1e-12:", abs(turned - by_coordinates) < 1e-12)
print("squared length preserved within 1e-12:", abs(abs(turned) ** 2 - 13) < 1e-12)
print("turned coordinates:", f"{turned.real:.6f}", f"{turned.imag:.6f}")
D, p, position = 4, 1, 3
omega = 10000 ** (-2 * p / D)
unit_point = cmath.exp(1j * position * omega)
sine_column = math.sin(position * omega)
cosine_column = math.cos(position * omega)
print("PE even column equals imaginary part within 1e-12:", abs(sine_column - unit_point.imag) < 1e-12)
print("PE odd column equals real part within 1e-12:", abs(cosine_column - unit_point.real) < 1e-12)
print("PE stored pair (sin, cos):", f"{sine_column:.6f}", f"{cosine_column:.6f}")

# %% [markdown]
# **What to notice.** The RoPE exponential agrees with the two real coordinate formulas and preserves squared length. For D = 4 and p = 1, the exponent is `−2·1/4 = −1/2`. The frequency is `10000^(−1/2) = 1/10000^(1/2) = 1/√10000 = 1/100 = 0.01`, since `100×100 = 10000`. Multiplying by position 3 gives `0.03` radians. These inputs specify two entries in row 3: sine in column 2 and cosine in column 3. `unit_point` is the complex point at this angle; `cmath.phase(unit_point)` would return its real phase angle. These are formula checks; they make no claim about the quality of a trained model.

# %% [markdown]
# ## Step 7: all the n-th roots of a number, drawn
#
# The cell computes floating-point approximations to every solution of zⁿ = w for nonzero w and positive integer n, then draws them. Printed coordinates are rounded; they are not exact roots.
#
# For a nonzero number, choose its principal argument `Arg(w)` in `(−π, π]`. The principal square root is `sqrt(w) = √|w| cis(Arg(w)/2)`; set `sqrt(0) = 0`. Say: "take the square root of the length and halve the principal angle." For −9, the length is 9 and the selected angle is π, so the rule gives `3 cis(π/2) = 3i`. The other argument 3π would give −3i, which also squares to −9 but is not the selected root. Python distinguishes the two sides of the negative real axis with signed zero: `cmath.sqrt(complex(-9.0, 0.0))` gives `3j`, whereas `cmath.sqrt(complex(-9.0, -0.0))` gives `-3j` (Python 3.13 `cmath` documentation, lesson source 3).
#
# **Say it aloud:** "the n-th roots have modulus the n-th root of R and angles phi plus two k pi, over n."
#
# **Predict first:** for w = 8i and n = 3: the modulus of every root, the angle of the first root in degrees, and the spacing between neighbouring roots in degrees.

# %%
w = 8j              # <- edit me (try 1, -16, -9, 1 + 1j; not 0)
n = 3               # <- edit me (try 2, 4, 5, 12)

R, phi = abs(w), cmath.phase(w)
radius = R ** (1 / n)
roots = [cmath.rect(radius, (phi + 2 * k * math.pi) / n) for k in range(n)]
for k, z in enumerate(roots):
    print(f"k = {k}: {tidy(z)}   angle {math.degrees((phi + 2 * k * math.pi) / n):.2f} degrees   z^n = {tidy(z ** n)}")
print("principal square root for comparison, cmath.sqrt(w):", tidy(cmath.sqrt(w)))

fig, ax = plt.subplots(figsize=(5.6, 5.6))
t = np.linspace(0.0, 2.0 * np.pi, 300)
ax.plot(radius * np.cos(t), radius * np.sin(t), color="#555555", lw=1.0, ls=":")
ax.axhline(0.0, color="#555555", lw=0.8)
ax.axvline(0.0, color="#555555", lw=0.8)
for k, z in enumerate(roots):
    ax.plot([0, z.real], [0, z.imag], color="#0072B2", lw=1.5)
    ax.plot([z.real], [z.imag], marker="o", color="#D55E00", ms=9)
    ax.text(z.real * 1.2, z.imag * 1.2, f"k={k}", ha="center", va="center")
ax.set_xlim(-1.6 * radius, 1.6 * radius)
ax.set_ylim(-1.6 * radius, 1.6 * radius)
ax.set_aspect("equal")
ax.set_xlabel("real part")
ax.set_ylabel("imaginary part")
ax.set_title(f"The {n} roots of z^{n} = {w}")
ax.grid(alpha=0.3)
show_figure(fig)

# %% [markdown]
# **What to notice.** For w = 8i and n = 3 every exact root has modulus 2; the first is at 30 degrees (a third of 90) and the roots are 120 degrees apart: √3 + i, −√3 + i and −2i. Each exact root cubed returns 8i. The computed values approximate these roots; the printed cubes are rounded. `cmath.sqrt` returns a single value, the principal square root, whatever n you chose above.

# %%
show("018_roots.png")

# %% [markdown]
# **What to notice in the picture.** Three equations, each with its roots equally spaced on one circle.

# %% [markdown]
# ## Step 8: Python's complex type, and the slips to avoid
#
# The cell shows the attributes and the method of a complex value, the error for a bare `j`, and float rounding.
#
# **Say it aloud:** "z dot real", "z dot imag", "z dot conjugate, called".
#
# **Predict first:** what are the types of `z.real` and of `4j`? What does `3 + 4 * j` do when no variable `j` exists?

# %%
z = 3 + 4j          # <- edit me

print("parts:", z.real, z.imag, " types:", type(z.real).__name__, type(4j).__name__)
print("conjugate (z is unchanged):", z.conjugate(), z)
print("quarter turn 1j * z:", 1j * z)
try:
    eval("3 + 4 * j", {})
except NameError as e:
    print(type(e).__name__ + ":", e)
product = (0.1 + 0.2j) * (0.3 + 0.4j)
print("float rounding:", product, " close to -0.05+0.1j:", cmath.isclose(product, -0.05 + 0.1j))
print("cmath.sqrt(-9):", cmath.sqrt(-9), " but both 3j and -3j square to", (3j) ** 2, (-3j) ** 2)

# %% [markdown]
# **What to notice.** The parts are floats and `4j` is a complex number. A bare `j` is a name, not a number: `NameError`. (The cell uses `eval` with an empty namespace so that the result does not depend on other cells.) Products of floats carry rounding error, so compare with `cmath.isclose`. `cmath.sqrt(-9)` returns `3j`; the equation z² = −9 has the two roots 3i and −3i.

# %% [markdown]
# ## Step 9: rotary position embedding on one pair
#
# The cell treats one pair of a query and one pair of a key as complex numbers q and k, turns q by `m × θ` and k by `n × θ`, and prints the score Re(q' × conj(k')).
#
# **Say it aloud:** "q turned is q times cis of m theta; the score is the real part of q turned times the conjugate of k turned."
#
# **Predict first:** the score for positions (m, n) = (1, 3) is printed first. Will the score for (5, 7) be equal to it? Will the score for (5, 8)?

# %%
q = complex(1.4, 0.5)       # <- edit me: one pair of the query
k = complex(0.6, 1.1)       # <- edit me: one pair of the key
theta = 0.3                 # <- edit me: the angular frequency of this pair


def score(m, n):
    q_turned = q * cmath.rect(1.0, m * theta)
    k_turned = k * cmath.rect(1.0, n * theta)
    return (q_turned * k_turned.conjugate()).real


print("no rotation:", round((q * k.conjugate()).real, 6), " sum of products of matching entries:", round(q.real * k.real + q.imag * k.imag, 6))
for m, n in [(1, 3), (5, 7), (40, 42), (5, 8)]:
    by_formula = (q * k.conjugate() * cmath.rect(1.0, (m - n) * theta)).real
    print(f"m = {m:>2}, n = {n:>2}, offset {n - m}: score {score(m, n):.6f}   formula Re(q conj(k) cis((m-n) theta)) = {by_formula:.6f}")

# %% [markdown]
# **What to notice.** Without rotation the score is 1.39 = 1.4 × 0.6 + 0.5 × 1.1: the real part of q times the conjugate of k is the sum of products of matching entries. With rotation, the three pairs with offset 2 give the same score, 0.447060, and the pair with offset 3 gives a different one. The formula with m − n reproduces every score: the positions enter only through their difference.

# %%
show("018_rope.png")

# %% [markdown]
# **What to notice in the picture.** The same q, k and θ as in the cell above. In the second and third panels both arrows have turned, by different amounts, but the angle between them and the score are equal.

# %% [markdown]
# ## Try it 1
#
# Compute (1 + 2i)(3 − i) and (1 + 2i)/(3 − i) by hand, then check both. Give the quotient as exact fractions.

# %%
# Worked answer 1.
print("product :", mul((1, 2), (3, -1)))            # 3 - i + 6i - 2i^2 = 5 + 5i
quotient = divide((1, 2), (3, -1))                  # (1 + 2i)(3 + i) / 10 = (1 + 7i) / 10
print("quotient:", quotient[0], "+", quotient[1], "i")
print("check   :", mul(quotient, (3, -1)))

# %% [markdown]
# **Answer.** The product is 5 + 5i. For the quotient multiply top and bottom by 3 + i: the top is 3 + i + 6i + 2i² = 1 + 7i and the bottom is 9 + 1 = 10, so the quotient is 1/10 + 7/10 i. Multiplying back by 3 − i returns 1 + 2i.

# %% [markdown]
# ## Try it 2
#
# Write −1 + √3 i in polar form by hand (modulus and principal argument). Then compute its cube with De Moivre's formula and check.

# %%
# Worked answer 2.
z = complex(-1.0, math.sqrt(3.0))
r, theta = cmath.polar(z)
print("r =", round(r, 6), " theta =", round(theta / math.pi, 6), "* pi")
print("cube by De Moivre: modulus", round(r ** 3, 6), " angle", round(3 * theta / math.pi, 6), "* pi")
print("cube directly    :", tidy(z ** 3))

# %% [markdown]
# **Answer.** r = √(1 + 3) = 2. The point is in quadrant II with related angle π/3 (legs 1 and √3), so θ = 2π/3. The cube has modulus 2³ = 8 and angle 3 × 2π/3 = 2π, the direction of the positive real axis: the cube is 8.

# %% [markdown]
# ## Try it 3
#
# Find all solutions of z² = −2i by hand with the polar method. Which one does `cmath.sqrt(-2j)` return?

# %%
# Worked answer 3.
w = -2j
R, phi = abs(w), cmath.phase(w)                    # R = 2, phi = -pi/2
both = [cmath.rect(math.sqrt(R), (phi + 2 * k * math.pi) / 2) for k in range(2)]
for z in both:
    print(tidy(z), " squared:", tidy(z ** 2))
print("cmath.sqrt(-2j):", tidy(cmath.sqrt(w)))

# %% [markdown]
# **Answer.** −2i = 2 cis(−π/2). The roots have modulus √2 and angles −π/4 and −π/4 + π = 3π/4: they are 1 − i and −1 + i. Check: (1 − i)² = 1 − 2i + i² = −2i. `cmath.sqrt` returns 1 − i, the principal one.

# %% [markdown]
# ## Try it 4
#
# Take z = 2 + i and w = 1 + 3i. Show with numbers that conj(z·w) = conj(z)·conj(w), and that the real part of z·conj(w) equals the sum of products of matching parts.

# %%
# Worked answer 4.
z, w = 2 + 1j, 1 + 3j
print("conj(z * w)       :", (z * w).conjugate())
print("conj(z) * conj(w) :", z.conjugate() * w.conjugate())
print("z * conj(w)       :", z * w.conjugate())
print("ac + bd           :", z.real * w.real + z.imag * w.imag)

# %% [markdown]
# **Answer.** z·w = 2 + 6i + i + 3i² = −1 + 7i, so its conjugate is −1 − 7i; and (2 − i)(1 − 3i) = 2 − 6i − i + 3i² = −1 − 7i. Also z·conj(w) = (2 + i)(1 − 3i) = 2 − 6i + i − 3i² = 5 − 5i, whose real part 5 equals 2 × 1 + 1 × 3.

# %% [markdown]
# ## Try it 5
#
# In the positional table of `code/transformer.py`, a pair of columns holds (sin(pos × ω), cos(pos × ω)). Take ω = 0.01 and treat the pair as the complex number cos + i sin. Starting from position 10, by which complex number do you multiply to reach position 25? Check it, and check that multiplying by the conjugate goes back.

# %%
# Worked answer 5.
omega = 0.01
at_10 = complex(math.cos(10 * omega), math.sin(10 * omega))
at_25 = complex(math.cos(25 * omega), math.sin(25 * omega))
step = complex(math.cos(15 * omega), math.sin(15 * omega))      # cis(15 * omega): 15 positions forward
print("position 10 times the step:", tidy(at_10 * step))
print("position 25 from the table:", tidy(at_25))
print("back with the conjugate   :", tidy(at_25 * step.conjugate()), " position 10:", tidy(at_10))

# %% [markdown]
# **Answer.** Moving 15 positions adds the angle 15 × 0.01 = 0.15 radians, and angles add under multiplication, so the multiplier is cis(0.15). Its conjugate, cis(−0.15), turns the other way and returns to position 10.

# %% [markdown]
# ## Try it 6: recover trigonometry from exponentials
#
# Write a function returning cosine and sine using only `cmath.exp` for its function evaluations. Test negative, zero and positive angles, including a quarter turn. Deliberately omit i from the sine denominator and show that your check fails. Then check cos²θ + sin²θ = 1.
#
# **Say it aloud:** “the sum of e to i theta and e to minus i theta removes the imaginary part; e to i theta minus e to minus i theta removes the real part.”
#
# **Predict first:** state which denominator each formula needs and what the missing-i result will be.

# %%
# Worked answer 6.
import cmath
import math

def trig_from_exp(theta):
    plus = cmath.exp(1j * theta)
    minus = cmath.exp(-1j * theta)
    return (plus + minus) / 2, (plus - minus) / (2j)

for theta in [-0.8, 0.0, 0.6, math.pi / 2]:
    cosine, sine = trig_from_exp(theta)
    print(f"theta={theta:.3f}: cos check {abs(cosine - math.cos(theta)) < 1e-12}; sin check {abs(sine - math.sin(theta)) < 1e-12}")
theta = 0.6
wrong_sine = (cmath.exp(1j * theta) - cmath.exp(-1j * theta)) / 2
print("missing i fails by more than 0.1:", abs(wrong_sine - math.sin(theta)) > 0.1)
cosine, sine = trig_from_exp(theta)
print("cos^2 + sin^2 agrees with 1 within 1e-12:", abs(cosine ** 2 + sine ** 2 - 1) < 1e-12)

# %% [markdown]
# **What to notice / worked answer.** Expanding `e^(iθ)` and `e^(−iθ)` gives cos θ + i sin θ and cos θ − i sin θ. Adding gives 2 cos θ; subtracting the second from the first gives 2i sin θ. Divide by 2 and 2i, respectively. The loop compares the full complex answers to real library targets. The missing-i formula fails at θ = 0.6. The unit-circle equation supplies a separate check; finite tests do not prove the identities for every angle.

# %%
tmp.cleanup()
print("temporary folder removed")
