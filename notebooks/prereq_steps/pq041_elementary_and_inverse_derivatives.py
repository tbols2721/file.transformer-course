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
# # Prereq 041 workbench: elementary and inverse derivatives
#
# Companion to [lesson 041](../../prereq/lessons/05_calculus/041_elementary_and_inverse_derivatives.md). The notebook follows the lesson's order: the limit of sin(h)/h, the derivative of sine, the exponential as a sum, its derivative, the inverse rule, logarithms and powers, inverse trigonometric functions, and then the five activation functions of deep learning with their derivatives.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `math` is the standard library's mathematics module. `Fraction` is exact arithmetic. `numpy` is the array library. `sympy` does algebra on symbols. The lesson's figures are drawn by `code/prereq_steps/figures/f041.py`; the cell loads that file by its path so that the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "import sympy as s p" makes the library available under the short name `sp`.
#
# **Predict first:** the cell prints the names of the figure functions it found. The lesson shows six figures. How many names do you expect?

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

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f041.py"
spec = importlib.util.spec_from_file_location("f041", script)
f041 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f041)

TMP = Path(tempfile.mkdtemp(prefix="pq041_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


def central(function, x, h=1e-5):
    """Central difference [f(x+h) - f(x-h)] / (2h): a measured slope at one point."""
    return (function(x + h) - function(x - h)) / (2 * h)


print(sorted(name.strip("_") for name in dir(f041) if name.startswith("_") and not name.startswith("__")))

# %% [markdown]
# **What to notice.** Six figure functions. `show(f041._sector_squeeze, h=1.0)` draws one of them with the numbers you give. The helper `central` is the finite-difference check used in every later step. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: three nested regions and the squeeze
#
# The cell draws the unit circle with the inner triangle, the sector and the tangent triangle for one angle, and beside it the curve sin(h)/h between its two bounds.
#
# **Say it aloud:** "sine of h is at most h, which is at most tangent of h, for a small positive angle in radians."
#
# **Predict first:** for h = 1.0 the three areas are sin(1)/2, 1/2 and tan(1)/2. Which is largest? If you change h to 0.3, do the three areas move closer together or further apart?

# %%
h = 1.0   # <- edit me: an angle in radians, between 0.1 and 1.4
show(f041._sector_squeeze, h=h)
print("areas:", round(math.sin(h) / 2, 6), "<=", round(h / 2, 6), "<=", round(math.tan(h) / 2, 6))
print("cos h =", round(math.cos(h), 6), "<= sin(h)/h =", round(math.sin(h) / h, 6), "<= 1")

# %% [markdown]
# **What to notice.** The areas are in increasing order, because each region contains the one before it. With a smaller h all three areas shrink and their ratios approach one. On the right, the solid curve is trapped between the dash-dot cosine and the dashed line at one; the open circle marks h = 0, where the ratio has no value and its limit is one.

# %% [markdown]
# ## Step 2: the two limits as numbers, and the degrees mistake
#
# The cell prints sin(h)/h and (cos h - 1)/h for shrinking h, and then the ratio sin(d degrees)/d.
#
# **Say it aloud:** "sine of h over h tends to one; cosine of h minus one, over h, tends to zero."
#
# **Predict first:** at h = 0.01, is (cos h - 1)/h closer to -0.005 or to -0.05? What number does sin(d degrees)/d approach?

# %%
steps = [0.5, 0.1, 0.01, 0.001]   # <- edit me: nonzero steps
for h in steps:
    print(f"h = {h:6.3f}   sin(h)/h = {math.sin(h) / h:.8f}   (cos h - 1)/h = {(math.cos(h) - 1) / h:.8f}")
print()
for d in [10.0, 1.0, 0.1]:
    print(f"d = {d:5.1f} degrees   sin(d degrees)/d = {math.sin(math.radians(d)) / d:.8f}")
print("pi/180 =", round(math.pi / 180, 8))

# %% [markdown]
# **What to notice.** The second column is close to -h/2: at h = 0.01 it is about -0.005. In degrees the ratio approaches pi/180 = 0.01745329, not 1. Every calculus formula in the lesson assumes radians.

# %% [markdown]
# ## Step 3: the difference quotient of sine, split into its two terms
#
# The cell computes `sin x (cos h - 1)/h` and `cos x sin(h)/h` separately at a base point and adds them.
#
# **Say it aloud:** "the difference quotient of sine at x equals sine x times a term that goes to zero, plus cosine x times a term that goes to one."
#
# **Predict first:** at x = 1.0 the target is cos(1) = 0.5403. For a positive h, is the quotient above or below the target? (Look at the sign of the first term.)

# %%
x = 1.0   # <- edit me: the base point in radians
print("target cos(x) =", round(math.cos(x), 8))
for h in [0.1, 0.01, 0.001]:
    first = math.sin(x) * (math.cos(h) - 1) / h
    second = math.cos(x) * math.sin(h) / h
    direct = (math.sin(x + h) - math.sin(x)) / h
    print(f"h = {h:5.3f}   first {first:11.8f}   second {second:10.8f}   sum {first + second:10.8f}   direct {direct:10.8f}")

# %% [markdown]
# **What to notice.** The sum of the two terms equals the direct quotient: the regrouping by angle addition is exact. The error is first + (second - cos(x)). At x = 1 and these positive steps, both contributions are negative: the first term is negative and sin(h)/h < 1 makes the second term less than cos(1). The quotient is below cos(1) and rises to it. The first contribution dominates these rows, but it is not the whole error. Try x = -1.0: the first term changes sign; compare both contributions again.

# %% [markdown]
# ## Step 4: the exponential as a limit of partial sums
#
# The cell adds the terms x^n/n! one at a time with exact fractions and draws the bars and the running total.
#
# **Say it aloud:** "E of x is the limit of the partial sums of x to the n over n factorial."
#
# **Predict first:** for x = 2 the terms are 1, 2, 2, 4/3, 2/3, ... What is the partial sum after the n = 4 term? From which n on is each term at most half the previous one?

# %%
x_value = 2      # <- edit me: a whole number or a Fraction such as Fraction(1, 2)
terms = 9        # <- edit me: how many terms to add
x_exact = Fraction(x_value)
partial = Fraction(0)
term = Fraction(1)
for n in range(terms):
    partial += term
    print(f"n = {n}   term = {str(term):>8}   partial sum = {str(partial):>10} = {float(partial):.6f}")
    term = term * x_exact / (n + 1)
print("math.exp:", round(math.exp(float(x_exact)), 6))
show(f041._exp_partial_sums, x=float(x_exact), terms=terms)

# %% [markdown]
# **What to notice.** After the n = 4 term the partial sum is exactly 7. The ratio of consecutive terms is x/(n+1), which is at most 1/2 once n + 1 is at least 2x; from there the remaining tail is no larger than the last term added. In the picture the bars shrink and the line of partial sums levels off at the dashed value. Try x = 5: the terms grow for longer before they shrink, and nine terms are not enough.

# %% [markdown]
# ## Step 5: the slope of E at zero, and E' = E
#
# The cell checks the bound |E(h) - 1 - h| <= 2 h^2 and then compares the difference quotient of E at a point with E at that point.
#
# **Say it aloud:** "E of h minus one, over h, tends to one; so the difference quotient of E at x tends to E of x."
#
# **Predict first:** at h = 0.01, is (E(h) - 1)/h above or below 1, and by roughly how much?

# %%
point = 1.5   # <- edit me: where to measure the slope of E
for h in [0.5, 0.1, 0.01, -0.01]:
    gap = abs(math.exp(h) - 1 - h)
    print(f"h = {h:6.2f}   (E(h)-1)/h = {(math.exp(h) - 1) / h:.8f}   |E(h)-1-h| = {gap:.3e} <= 2h^2 = {2 * h * h:.3e}: {gap <= 2 * h * h}")
print()
print("E(point) =", round(math.exp(point), 8))
for h in [0.1, 0.01, 0.001]:
    print(f"h = {h:5.3f}   [E(point+h) - E(point)]/h = {(math.exp(point + h) - math.exp(point)) / h:.8f}")

# %% [markdown]
# **What to notice.** The slope at zero is about 1 + h/2: 1.005 at h = 0.01 and 0.995 at h = -0.01, inside the proved bound of 2|h|. The quotient at the chosen point approaches E(point): the rate of change of E equals its value.

# %% [markdown]
# ## Step 6: the inverse rule on a cube and its cube root
#
# The cell measures the quotient of f(u) = u^3 at c and the quotient of its inverse at d = f(c), using matched increments.
#
# **Say it aloud:** "g prime of d equals one over f prime of g of d."
#
# **Predict first:** with c = 2, d = 8 and f'(2) = 12. What should the inverse's quotient approach? What happens if you set c = 0?

# %%
c = 2.0   # <- edit me: the input of f(u) = u^3; try 0.0 to see the rule fail


def cube(u):
    return u**3


def cube_root(v):
    return math.copysign(abs(v) ** (1 / 3), v)


d = cube(c)
print("c =", c, " d =", d, " f'(c) =", 3 * c**2)
for h in [0.1, 0.001, 0.00001]:
    u = cube_root(d + h) - cube_root(d)
    print(f"h = {h:8.5f}   u = {u:.8f}   [f(c+u)-f(c)]/u = {(cube(c + u) - cube(c)) / u:12.6f}   u/h = {u / h:12.6f}")
show(f041._inverse_reflection, c=1.0)

# %% [markdown]
# **What to notice.** The last two columns are reciprocals of each other in every row. With c = 2 they approach 12 and 1/12 = 0.083333. With c = 0 the first approaches 0 and the second grows without bound: the cube root has no finite derivative at 0. The picture shows the same rule for exp and ln: mirror points, reciprocal tangent slopes.

# %% [markdown]
# ## Step 7: logarithms and powers, measured against the formulas
#
# The cell compares central differences with the formulas 1/x, (ln b) b^x and r x^(r-1), and then asks SymPy for the same derivatives.
#
# **Say it aloud:** "the derivative of the natural log of x is one over x, for positive x; the derivative of b to the x is log b times b to the x; the derivative of x to the r is r times x to the r minus one."
#
# **Predict first:** which is larger at x = 3: the slope of 2^x or the slope of x^2?

# %%
x0 = 3.0    # <- edit me: a positive point
base = 2.0  # <- edit me: a positive base
r = 2.0     # <- edit me: any real exponent
print(f"ln x:   measured {central(math.log, x0):.6f}   formula {1 / x0:.6f}")
print(f"b^x:    measured {central(lambda t: base**t, x0):.6f}   formula {math.log(base) * base**x0:.6f}")
print(f"x^r:    measured {central(lambda t: t**r, x0):.6f}   formula {r * x0 ** (r - 1):.6f}")
t, b_sym, r_sym = sp.symbols("t b r", positive=True)
print("SymPy:", sp.diff(sp.log(t), t), "|", sp.diff(b_sym**t, t), "|", sp.simplify(sp.diff(t**r_sym, t)))

# %% [markdown]
# **What to notice.** At x = 3 the slope of x^2 is 6 and the slope of 2^x is (ln 2)(8) ≈ 5.545: close, and the exponential overtakes soon after. SymPy returns `1/t`, `b**t*log(b)` and `r*t**(r - 1)`, the three rules of the lesson. The symbols were declared positive, which is the domain the lesson requires.

# %% [markdown]
# ## Step 8: inverse trigonometric slopes and the endpoint
#
# The cell checks the arcsine and arctangent formulas at one point and then prints the one-sided quotient of arcsine at x = 1.
#
# **Say it aloud:** "the derivative of arc sine of x is one over the square root of one minus x squared, for x strictly between minus one and one."
#
# **Predict first:** when |h| shrinks by a factor of 100, by what factor does the endpoint quotient grow?

# %%
x1 = 0.5   # <- edit me: a point strictly between -1 and 1
print(f"arcsin: measured {central(math.asin, x1):.6f}   formula {1 / math.sqrt(1 - x1 * x1):.6f}")
print(f"arctan: measured {central(math.atan, x1):.6f}   formula {1 / (1 + x1 * x1):.6f}")
for h in [-1e-2, -1e-4, -1e-6]:
    print(f"h = {h:9.6f}   [arcsin(1+h) - arcsin(1)]/h = {(math.asin(1 + h) - math.asin(1)) / h:10.3f}")
show(f041._inverse_trig)

# %% [markdown]
# **What to notice.** The formulas match the measurements. At the endpoint the quotient grows by a factor of 10 each time |h| shrinks by 100: growth like one over the square root of |h|, with no finite limit. In the picture, arcsine's derivative shoots upward at both ends while arctangent's derivative is a bounded bump.

# %% [markdown]
# ## Step 9: the sigmoid, by formula, by finite difference and by SymPy
#
# The cell evaluates the hand result s(1 - s), the central difference, and SymPy's symbolic derivative at one input.
#
# **Say it aloud:** "sigma prime equals sigma times one minus sigma."
#
# **Predict first:** the slope at 0 is 1/4. Is the slope at x = 2 more or less than half of that?

# %%
x2 = 2.0   # <- edit me: where to check the sigmoid's slope


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


s = sigmoid(x2)
t = sp.symbols("t", real=True)
sigma_t = 1 / (1 + sp.exp(-t))
print(f"sigmoid({x2}) = {s:.6f}")
print(f"hand formula s(1-s):    {s * (1 - s):.8f}")
print(f"central difference:     {central(sigmoid, x2):.8f}")
print(f"SymPy derivative there: {float(sp.diff(sigma_t, t).subs(t, x2)):.8f}")
print("SymPy: derivative - s(1-s) =", sp.simplify(sp.diff(sigma_t, t) - sigma_t * (1 - sigma_t)))

# %% [markdown]
# **What to notice.** Three routes, one number: 0.10499359 at x = 2, less than half of 0.25. The last line is 0: the identity holds for every t, not only at the point you chose.

# %% [markdown]
# ## Step 10: tanh and softplus
#
# The cell repeats the three-way check for tanh (slope 1 - tanh^2) and softplus (slope = sigmoid), and compares the stable softplus with the formula typed directly.
#
# **Say it aloud:** "the derivative of tanch is one minus tanch squared; the derivative of softplus is the sigmoid."
#
# **Predict first:** at x = -30, will the two softplus formulas agree to all printed digits?

# %%
x3 = 1.0   # <- edit me: where to check tanh and softplus


def softplus(x):
    return max(x, 0) + math.log1p(math.exp(-abs(x)))


def softplus_naive(x):
    return math.log(1 + math.exp(x))


print(f"tanh:     formula {1 - math.tanh(x3) ** 2:.8f}   measured {central(math.tanh, x3):.8f}")
print(f"softplus: formula {sigmoid(x3):.8f}   measured {central(softplus, x3):.8f}")
print("SymPy tanh:    ", sp.simplify(sp.diff(sp.tanh(t), t) - (1 - sp.tanh(t) ** 2)))
print("SymPy softplus:", sp.simplify(sp.diff(sp.log(1 + sp.exp(t)), t) - sigma_t))
for value in [-30.0, 0.0, 30.0]:
    print(f"x = {value:6.1f}   stable {softplus(value):.6e}   typed directly {softplus_naive(value):.6e}")

# %% [markdown]
# **What to notice.** Formula and measurement agree for both functions, and both SymPy differences are 0. At x = -30 the two softplus formulas differ in the third digit (9.3576e-14 against 9.3481e-14): adding a tiny number to 1 and then taking the logarithm loses digits, and `log1p` avoids it.

# %% [markdown]
# ## Step 11: ReLU at its corner
#
# The cell prints the right-hand, left-hand and symmetric quotients of ReLU at a point.
#
# **Say it aloud:** "ReLU has slope one for positive inputs, slope zero for negative inputs, and no derivative at zero."
#
# **Predict first:** at the corner, what does the symmetric quotient print? Is that number a derivative?

# %%
corner = 0.0   # <- edit me: try 0.0, then 0.5, then -0.5


def relu(x):
    return max(x, 0.0)


for h in [0.1, 0.001, 0.00001]:
    right = (relu(corner + h) - relu(corner)) / h
    left = (relu(corner) - relu(corner - h)) / h
    symmetric = (relu(corner + h) - relu(corner - h)) / (2 * h)
    print(f"h = {h:8.5f}   right {right:.2f}   left {left:.2f}   symmetric {symmetric:.2f}")

# %% [markdown]
# **What to notice.** At 0 the right quotient is 1 and the left quotient is 0 for every h, so no derivative exists; the symmetric quotient prints 0.5, which is their average and not a derivative. At 0.5 all three print 1 once h is below 0.5; at -0.5 all three print 0.

# %% [markdown]
# ## Step 12: GELU, checked numerically
#
# The cell computes GELU(x) = x Phi(x), its slope by central difference, and the formula Phi(x) + x phi(x). The product-rule calculation assumes Phi' = phi; lesson 044 supplies the theorem needed for its proof.
#
# **Say it aloud:** "the derivative of GELU is capital phi of x plus x times small phi of x."
#
# **Predict first:** is the slope of GELU at x = -2 positive or negative?

# %%
gelu_points = [-4.0, -2.0, -0.75, 0.0, 1.0, 4.0]   # <- edit me


def Phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def phi(x):
    return math.exp(-x * x / 2) / math.sqrt(2 * math.pi)


def gelu(x):
    return x * Phi(x)


for x in gelu_points:
    print(f"x = {x:5.2f}   GELU = {gelu(x):9.6f}   measured slope {central(gelu, x):10.7f}   Phi + x phi {Phi(x) + x * phi(x):10.7f}")

# %% [markdown]
# **What to notice.** The measured slope and the formula agree at every point. At x = -2 the slope is negative (-0.085): GELU is not monotone. Near x = -0.75 the slope is almost zero. These samples suggest a dip, but they do not prove a minimum over all real inputs.

# %% [markdown]
# ## Step 13: all five activations with their derivatives
#
# The cell draws each function (solid) with its derivative (dashed) and shades the inputs where the size of the derivative is below a threshold.
#
# **Say it aloud:** "a small activation slope multiplies the incoming gradient by a small factor; the product need not be zero or small."
#
# **Predict first:** which functions have a shaded band on the right-hand side?

# %%
lo, hi = -6.0, 6.0   # <- edit me: the range of inputs
threshold = 0.05     # <- edit me: slopes smaller than this are shaded
show(f041._activations, lo=lo, hi=hi, threshold=threshold)

# %% [markdown]
# **What to notice.** Only the sigmoid and tanh are shaded on the right. Softplus, ReLU and GELU keep a slope near 1 for positive inputs. Raise the threshold to 0.2 and the bands widen; the sigmoid, whose largest slope is 0.25, is then shaded almost everywhere.

# %% [markdown]
# ## Step 14: a plot you can change: the saturated share
#
# Suppose the inputs to a layer are spread around zero with a width you choose. The cell draws, for each activation, the share of inputs whose slope has size (absolute value) below the threshold, as the width grows. The inputs are a fixed, evenly spaced grid scaled by the width, so the result is the same on every run.
#
# **Say it aloud:** "the wider the inputs are spread, the larger the share that lands where the slope is small."
#
# **Predict first:** as the width grows, which curves rise toward 1, and which stay at or below about one half?

# %%
share_threshold = 0.05                 # <- edit me
widths = np.linspace(0.25, 8.0, 32)    # <- edit me: the spreads to try
grid = np.linspace(-2.0, 2.0, 2001)    # evenly spaced "inputs" before scaling

erf_vec = np.vectorize(math.erf)


def slopes_of(xs):
    sig = 1 / (1 + np.exp(-xs))
    Phi_xs = 0.5 * (1 + erf_vec(xs / math.sqrt(2)))
    phi_xs = np.exp(-xs**2 / 2) / math.sqrt(2 * math.pi)
    return {"sigmoid": sig * (1 - sig), "tanh": 1 - np.tanh(xs) ** 2, "softplus": sig,
            "ReLU": (xs > 0).astype(float), "GELU": Phi_xs + xs * phi_xs}


styles = {"sigmoid": ("-", "o"), "tanh": ("--", "s"), "softplus": ("-.", "^"), "ReLU": (":", "x"), "GELU": ("-", "d")}
colours = {"sigmoid": "#0072B2", "tanh": "#D55E00", "softplus": "#009E73", "ReLU": "#000000", "GELU": "#CC79A7"}
shares = {name: [] for name in styles}
for width in widths:
    for name, values in slopes_of(grid * width).items():
        shares[name].append(float((np.abs(values) < share_threshold).mean()))

fig, ax = plt.subplots(figsize=(9, 5))
for name, (line, marker) in styles.items():
    ax.plot(widths, shares[name], linestyle=line, marker=marker, markevery=4, color=colours[name], label=name)
ax.set_xlabel("width: inputs run from -2 x width to +2 x width")
ax.set_ylabel(f"share of inputs with |slope| < {share_threshold:g}")
ax.set_title("Wider inputs put more units where the slope is small")
ax.set_ylim(-0.02, 1.02)
ax.grid(alpha=0.3)
ax.legend()
plt.show()
print({name: round(values[-1], 3) for name, values in shares.items()})

# %% [markdown]
# **What to notice.** The sigmoid and tanh curves climb toward 1: with widely spread inputs almost every unit is saturated on one side or the other. At this threshold, softplus and GELU stay below one half and ReLU sits at about one half, because their small slopes occur on the negative side (the code also counts ReLU's zero-input convention). These are shares of small activation slopes, not shares of zero loss gradients. GELU's curve has a small early bump: narrow input ranges already reach the thin band near x = -0.75 where its slope crosses zero. This is one reason the scale of a layer's inputs matters, and why initialization and normalization are designed to keep it moderate.

# %% [markdown]
# ## Step 15: how small should the step of a finite difference be?
#
# The cell draws the error of the central and the one-sided difference against the step, for the sigmoid's slope at one point.
#
# **Say it aloud:** "truncation error shrinks with the step; rounding error grows as the step shrinks; the best step is in between."
#
# **Predict first:** is the error at h = 1e-12 smaller or larger than the error at h = 1e-5?

# %%
fd_point = 1.0   # <- edit me: where the sigmoid's slope is estimated
show(f041._fd_error, x=fd_point)
exact = sigmoid(fd_point) * (1 - sigmoid(fd_point))
for k in [2, 5, 8, 12]:
    h = 10.0 ** (-k)
    print(f"h = 1e-{k:02d}   error = {abs(central(sigmoid, fd_point, h) - exact):.2e}")

# %% [markdown]
# **What to notice.** The error at h = 1e-12 is millions of times larger than at h = 1e-5. Read the plot from right to left: both curves fall, the central one twice as steeply, then both turn and climb along the dotted rounding guide. A step near 1e-5 is a good default for a central difference in 64-bit floats.

# %% [markdown]
# ## Try it 1
#
# Differentiate `sin(3x^2)` by the chain rule, and check your formula at x = 0.7 with a central difference and with SymPy.

# %%
x_try = 0.7
by_hand = 6 * x_try * math.cos(3 * x_try**2)
measured = central(lambda v: math.sin(3 * v * v), x_try)
print("by hand:", round(by_hand, 6), "  measured:", round(measured, 6))
print("SymPy:", sp.diff(sp.sin(3 * t**2), t))
assert abs(by_hand - measured) < 1e-6

# %% [markdown]
# **Worked answer.** Inner function `u = 3x^2` with `u' = 6x`; outer function sine with derivative cosine. Chain rule: `cos(3x^2) * 6x = 6x cos(3x^2)`. At 0.7: `u = 1.47`, `cos(1.47) = 0.100626`, times 4.2 gives 0.422628. SymPy prints `6*t*cos(3*t**2)`.

# %% [markdown]
# ## Try it 2
#
# The function `f(u) = u^5 + u` is strictly increasing. Let g be its inverse. Find `g'(2)` without a formula for g, then check it numerically by solving `f(u) = v` with bisection.

# %%
def quintic(u):
    return u**5 + u


def quintic_inverse(v):
    low, high = -10.0, 10.0
    for _ in range(200):
        middle = (low + high) / 2
        if quintic(middle) < v:
            low = middle
        else:
            high = middle
    return (low + high) / 2


print("g(2) =", round(quintic_inverse(2.0), 9))
print("measured g'(2):", round(central(quintic_inverse, 2.0), 6), "  by the rule 1/f'(1) = 1/6 =", round(1 / 6, 6))
assert abs(central(quintic_inverse, 2.0) - 1 / 6) < 1e-6

# %% [markdown]
# **Worked answer.** The matched pair: `f(1) = 1 + 1 = 2`, so `g(2) = 1`. `f'(u) = 5u^4 + 1`, so `f'(1) = 6`, which is not zero. The inverse rule gives `g'(2) = 1/6 = 0.166667`. The evaluation point is `g(2) = 1`, not 2: `1/f'(2) = 1/81` would be wrong.

# %% [markdown]
# ## Try it 3
#
# Differentiate `ln(x^2 - 4)`, state its domain, and evaluate the derivative at x = 3. Then show what Python does at x = 1.

# %%
def log_of_quadratic(v):
    return math.log(v * v - 4)


print("at 3: by hand", round(2 * 3 / (3 * 3 - 4), 6), "  measured", round(central(log_of_quadratic, 3.0), 6))
try:
    log_of_quadratic(1.0)
except ValueError as error:
    print("at 1:", type(error).__name__, "-", error)
print("the formula 2x/(x^2-4) at 1 still returns a number:", round(2 * 1 / (1 - 4), 6))

# %% [markdown]
# **Worked answer.** The argument must be positive: `x^2 - 4 > 0`, so x < -2 or x > 2. On that domain the chain rule gives `2x/(x^2 - 4)`; at 3 that is `6/5 = 1.2`. At x = 1 the function does not exist (`ValueError`), although the formula returns -0.666667. The formula does not enlarge the domain.

# %% [markdown]
# ## Try it 4
#
# The SiLU activation is `x * sigmoid(x)`. Derive its derivative with the product rule, check it at x = -1.5, and find its value at 0.

# %%
def silu(x):
    return x * sigmoid(x)


def silu_slope(x):
    s_x = sigmoid(x)
    return s_x + x * s_x * (1 - s_x)


print("at -1.5: by hand", round(silu_slope(-1.5), 6), "  measured", round(central(silu, -1.5), 6))
print("at 0:", silu_slope(0.0))
print("SymPy:", sp.simplify(sp.diff(t * sigma_t, t) - (sigma_t + t * sigma_t * (1 - sigma_t))))
assert abs(silu_slope(-1.5) - central(silu, -1.5)) < 1e-8

# %% [markdown]
# **Worked answer.** Product rule with factors x and sigmoid(x): `1 * sigmoid(x) + x * sigmoid'(x) = sigmoid(x) + x sigmoid(x)(1 - sigmoid(x))`. At 0 the second term vanishes and the slope is 1/2. At -1.5 the slope is slightly negative: like GELU, SiLU dips below zero before rising.

# %% [markdown]
# ## Try it 5
#
# A chain applies tanh eight times in a row to the number 1.2. Compute the derivative of the output with respect to the input by the chain rule (a product of local slopes) and check it with a central difference.

# %%
def tanh_chain(x, depth=8):
    for _ in range(depth):
        x = math.tanh(x)
    return x


x_now = 1.2
product = 1.0
for layer in range(8):
    local = 1 - math.tanh(x_now) ** 2
    product *= local
    x_now = math.tanh(x_now)
print("chain rule:", round(product, 8), "  measured:", round(central(tanh_chain, 1.2), 8))
assert abs(product - central(tanh_chain, 1.2)) < 1e-8

# %% [markdown]
# **Worked answer.** By the chain rule the derivative is the product of `1 - tanh^2` evaluated at each layer's own input: first at 1.2, then at tanh(1.2), and so on. Each factor is below 1, so the product shrinks with depth; here it is about 0.032 after eight layers. The measured value agrees.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/05_calculus/041_elementary_and_inverse_derivatives.md) and work its "More practice, fully worked" section on paper.
