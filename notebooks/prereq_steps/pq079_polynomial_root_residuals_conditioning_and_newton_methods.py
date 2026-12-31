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
# # Notebook pq079: residuals, conditioning and Newton's method, step by step
#
# Companion to [lesson 079](../../prereq/lessons/08_deeper_linear_algebra/079_polynomial_root_residuals_conditioning_and_newton_methods.md) of the prerequisite course. The notebook follows the lesson's order. It is a workbench: change the numbers, run the cell again, and see what moves.
#
# **What you can change**
# - the polynomial and the point for Horner's rule and the backward errors
# - the function, the start and the number of steps of the tangent-line plot
# - the multiplicity of the repeated root
# - the size of the coefficient change in the Wilkinson experiment
# - the cubic and the grid size of the basin map
# - the number of parameters in the cost count
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. Pictures are written only to a temporary folder that is deleted at the end.
#
# **How to use each step.** Before each code cell: what the cell does, a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: imports, and the lesson's figure script
#
# This cell loads the standard library pieces, NumPy and Matplotlib. It also loads the lesson's figure script `code/prereq_steps/figures/f079.py` by its path, so that the lesson's pictures are drawn again here by the same code.
#
# **Say it aloud:** "from fractions import Fraction" means "load Python's exact fraction type".
#
# **Predict first:** this cell prints one line. What do you expect it to say?

# %%
import importlib.util
import math
import tempfile
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

import matplotlib.colors  # the basin figure needs these modules loaded
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

spec = importlib.util.spec_from_file_location("f079", Path("../../code/prereq_steps/figures/f079.py"))
f079 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f079)

TMP = tempfile.TemporaryDirectory(prefix="pq079_")     # pictures go here, nowhere else
OUT = Path(TMP.name)


def show(draw):
    """Draw one of the lesson's figures into the temporary folder and display it."""
    display(Image(filename=str(draw(plt, OUT))))


print("loaded: fractions, decimal, math, numpy, matplotlib, and the figure script f079")

# %% [markdown]
# **What to notice.** Nothing was computed yet. `show(...)` will draw a lesson figure; `OUT` is a temporary folder.

# %% [markdown]
# ## Step 1: Horner's rule gives the value and the slope together
#
# The cell evaluates a polynomial and its derivative at one point with the pair recurrence of the lesson's section 2. Coefficients are in ascending order: `[2, -2, 0, 1]` is `2 − 2z + z³`.
#
# **Say it aloud:** "D new equals z times D old plus V old; V new equals z times V old plus a sub j".
#
# **Predict first:** for `z³ − 2z + 2` at `z = 1/2`, compute the value and the slope by hand (`p'(z) = 3z² − 2`). How many (V, D) pairs will be printed?

# %%
coefficients = [2, -2, 0, 1]     # <- edit me: ascending order, a_0 first
z = Fraction(1, 2)               # <- edit me: the point


def horner_pair(ascending, z, report=False):
    V, D = Fraction(ascending[-1]), Fraction(0)
    if report:
        print(f"start: V = {V}, D = {D}")
    for a_j in reversed(ascending[:-1]):
        D = z * D + V            # uses the old V
        V = z * V + a_j
        if report:
            print(f"after coefficient {a_j}: V = {V}, D = {D}")
    return V, D


value, slope = horner_pair(coefficients, z, report=True)
print("value:", value, "  slope:", slope)

# %% [markdown]
# **What to notice.** Four pairs: `(1, 0)`, `(1/2, 1)`, `(-7/4, 1)`, `(9/8, -5/4)`. The value is `9/8` and the slope `-5/4`, as in the lesson. Swap the two update lines and run again: the value stays `9/8` and the slope becomes `3/8`, which is wrong.

# %% [markdown]
# ## Step 2: backward errors, and what rescaling does to them
#
# The cell computes the residual, the componentwise backward error `eta_min = |p(z)|/d(z)`, and the Euclidean backward errors `beta_abs` and `beta_rel`, for a polynomial multiplied by a scale factor.
#
# **Say it aloud:** "eta min equals the absolute value of p of z over d of z": the fraction by which each coefficient must change for z to become an exact root.
#
# **Predict first:** for `2 − 3z + z²` at `z = 3/2` the lesson found `eta_min = 1/35 ≈ 0.0286`. If every coefficient is multiplied by `1e-12`, which of the four printed numbers change?

# %%
poly = [2, -3, 1]            # <- edit me: ascending coefficients
point = 1.5                  # <- edit me: the proposed root
scales = [1.0, 1e3, 1e-12]   # <- edit me: factors applied to every coefficient

for c in scales:
    a = [c * x for x in poly]
    p_value = sum(a_j * point**j for j, a_j in enumerate(a))
    d_value = sum(abs(a_j) * abs(point)**j for j, a_j in enumerate(a))
    v_norm = math.sqrt(sum(abs(point)**(2 * j) for j in range(len(a))))
    a_norm = math.sqrt(sum(abs(a_j)**2 for a_j in a))
    print(f"scale {c:.0e}: |p| = {abs(p_value):.3e}  eta_min = {abs(p_value) / d_value:.6f}  "
          f"beta_abs = {abs(p_value) / v_norm:.3e}  beta_rel = {abs(p_value) / (a_norm * v_norm):.6f}")

# %% [markdown]
# **What to notice.** `|p|` and `beta_abs` follow the scale. `eta_min = 0.028571` and `beta_rel = 0.023174` do not move. A stopping rule should use one of the two that do not move. The point `1.5` is at distance `0.5` from both roots, whatever the residual says.

# %% [markdown]
# ## Step 3: Newton's method on x² − 2, in exact fractions
#
# The cell runs Newton's method `x − p(x)/p'(x)` and prints each iterate, value, slope and step as exact fractions. Then it draws the lesson's four-panel tangent picture.
#
# **Say it aloud:** "x sub k plus one equals x sub k minus p at x sub k over p prime at x sub k": subtract the value divided by the slope.
#
# **Predict first:** from `x_0 = 1`, do the first two steps on paper. What are `x_1` and `x_2`? What is the value of `p` at `x_2`?

# %%
start = Fraction(1)     # <- edit me: the start, for example Fraction(3, 2) or Fraction(10)
steps = 4               # <- edit me

x = start
for k in range(steps + 1):
    value, slope = x * x - 2, 2 * x
    step = -value / slope
    print(f"k = {k}: x = {x}   p(x) = {value}   p'(x) = {slope}   step = {step}")
    x = x + step
show(f079.tangent_steps)

# %% [markdown]
# **What to notice.** `1, 3/2, 17/12, 577/408, 665857/470832`. From the second row on, each value is the square of the step before it: `1/4 = (1/2)²`, `1/144 = (1/12)²`. In the picture each panel is a zoom of the one before, and the curve looks straighter each time.

# %% [markdown]
# ## Step 4: a tangent-line plot that follows your start
#
# The cell draws a function, and the tangent line of each Newton step from the start you choose. This is the plot to play with.
#
# **Say it aloud:** "follow the tangent line down to the axis; that is the next guess".
#
# **Predict first:** with the cubic `x³ − 2x + 2` and the start `0`, where does the first tangent meet the axis? And the second?

# %%
def f(x):
    return x**3 - 2 * x + 2          # <- edit me: the function


def df(x):
    return 3 * x**2 - 2              # <- edit me: its derivative


x0 = 0.0                             # <- edit me: the start; try 0.0, -1.5, 0.3, -3.0
n_steps = 4                          # <- edit me
window = (-2.5, 2.0)                 # <- edit me: the horizontal range drawn

grid = np.linspace(window[0], window[1], 500)
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.axhline(0, color="black", lw=0.9)
ax.plot(grid, f(grid), color="#0072B2", lw=2.2, label="the function")
styles = ["--", "-.", ":", (0, (5, 1))]
x = x0
for k in range(n_steps):
    value = f(x)
    if value == 0:
        print(f"before step {k + 1}: computed zero residual at {x}; stop before dividing")
        break
    if df(x) == 0:
        print(f"step {k + 1}: the slope at {x} is zero; there is no Newton step")
        break
    new = x - value / df(x)
    ax.plot([x, new], [f(x), 0], linestyle=styles[k % 4], color="#D55E00", lw=1.6, label=f"tangent {k + 1}: {x:.4g} to {new:.4g}")
    ax.plot([x, x], [0, f(x)], color="#555555", lw=0.9, linestyle=":")
    ax.plot([x], [f(x)], "o", color="#D55E00", ms=7)
    print(f"step {k + 1}: from {x:.6g} to {new:.6g}")
    x = new
ax.set_xlim(*window)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title(f"Newton's method from {x0}: each tangent line and where it meets the axis")
ax.grid(True, color="#dddddd")
ax.legend(fontsize=9)
plt.show()

# %% [markdown]
# The loop checks the value before the derivative. With floats, its zero-value stop is a computed observation. For example, set `f(x) = (x−1)**2`, `df(x) = 2*(x−1)` and `x0 = 1.0`: it stops before dividing by the zero slope.
#
# **What to notice.** From `0` the tangents go `0 → 1 → 0 → 1`: a cycle, and neither point is a root. Set `x0 = -1.5` and the same code converges to the root near `-1.769` in a few steps. The method is the same; the start decides.

# %% [markdown]
# ## Step 5: correct digits, Newton against bisection
#
# The cell measures the number of correct digits, `−log10(error)`, of the exact Newton iterates for `x² − 2`, against 120-digit arithmetic, next to the guaranteed digits of bisection on `[1, 2]`.
#
# **Say it aloud:** "the new error is at most K times the old error squared": correct digits roughly double once the error is small. Keep K: the bound is not the old error squared with coefficient one.
#
# **Predict first:** Newton has about 2.6 correct digits after two steps. About how many after three, four and five steps? How many does bisection gain per step?

# %%
getcontext().prec = 120
root = Decimal(2).sqrt()
x = Fraction(1)
previous = None
for k in range(8):
    digits = float(-abs(Decimal(x.numerator) / Decimal(x.denominator) - root).log10())
    bisection = -math.log10(0.5 ** (k + 1))
    gain = "" if previous is None else f"x{digits / previous:.2f}"
    print(f"k = {k}: Newton digits {digits:6.2f} {gain:6s}  bisection digits {bisection:5.2f}")
    previous = digits
    x = x - (x * x - 2) / (2 * x)
show(f079.newton_vs_bisection)

# %% [markdown]
# **What to notice.** Newton: `0.38, 1.07, 2.61, 5.67, 11.80, 24.05, 48.54, 97.54`; the gain settles at `x2.0`. Bisection gains `0.30` digits per step, which is `log10(2)`. In the plot a fixed gain per step is a straight line and doubling is a curve that bends down.

# %% [markdown]
# ## Step 6: a repeated root slows Newton's method; the modified step repairs it
#
# The cell runs ordinary Newton and the modified step `z − m p/p'` on `(z − 1)^m (z + 1)` from `z = 2`.
#
# **Say it aloud:** "near a root of multiplicity m the error ratio tends to m minus one over m".
#
# **Predict first:** for `m = 2`, what number will the ratio of successive errors approach? For `m = 3`?

# %%
m = 2     # <- edit me: the multiplicity, 1, 2, 3, ...


def p_m(z):
    return (z - 1)**m * (z + 1)


def dp_m(z):
    return m * (z - 1)**(m - 1) * (z + 1) + (z - 1)**m


z_plain, z_mod = Fraction(2), Fraction(2)
for k in range(6):
    new_plain = z_plain - p_m(z_plain) / dp_m(z_plain)
    text = f"k = {k}: ordinary error {float(z_plain - 1):.3e}, ratio to next {float((new_plain - 1) / (z_plain - 1)):.4f}"
    if z_mod != 1:
        text += f"   modified error {float(z_mod - 1):.3e}"
        z_mod = z_mod - m * p_m(z_mod) / dp_m(z_mod)
    else:
        text += "   modified: exact root, stop"
    print(text)
    z_plain = new_plain
print("predicted limit of the ratio, (m - 1)/m:", Fraction(m - 1, m))

# %% [markdown]
# **What to notice.** For `m = 2` the ratio goes `0.5714, 0.5500, 0.5318, ...` toward `1/2`, while the modified error falls `1, 1.4e-01, 4.6e-03, 5.3e-06, 7.0e-12, 1.2e-23`. Set `m = 3`: the ratio approaches `2/3`. Set `m = 1`: both columns are the same quadratic method.

# %% [markdown]
# ## Step 7: three failures
#
# The cell produces a refusal at a zero derivative, a cycle, and a divergence. Then it shows the lesson's picture of the last two.
#
# **Say it aloud:** "p prime at zero is zero": the tangent is horizontal and there is no next point.
#
# **Predict first:** `arctan` has its only root at 0. From the start `1.5`, will the second iterate be closer to 0 or farther from it than `1.5`?

# %%
try:
    Fraction(0) - Fraction(-1) / Fraction(0)          # z^3 - 1 at 0: value -1, slope 0
except ZeroDivisionError as error:
    print("z^3 - 1 from 0: no step;", type(error).__name__)

z = Fraction(0)
path = [z]
for _ in range(6):
    z = z - (z**3 - 2 * z + 2) / (3 * z**2 - 2)
    path.append(z)
print("z^3 - 2z + 2 from 0:", [str(v) for v in path])

x = 1.5      # <- edit me: try 1.0 and 1.39 and 1.40
path = [x]
for _ in range(5):
    x = x - math.atan(x) * (1 + x * x)
    path.append(x)
print("arctan from the start:", [f"{v:.4g}" for v in path])
show(f079.newton_failures)

# %% [markdown]
# **What to notice.** The first line is a refusal, not a number. The second is the cycle `0, 1, 0, 1, ...`. The third grows: `1.5, -1.694, 2.321, -5.114, 32.3, -1575`. With the start `1.0` it converges instead; the border between the two behaviours lies between `1.39` and `1.40`.

# %% [markdown]
# ## Step 8: which start reaches which root
#
# The cell runs Newton's method from every point of a grid in the complex plane for a cubic you choose, counts the outcomes, and draws the map. Then it shows the lesson's two maps.
#
# **Say it aloud:** "the basin of a root is the set of starts whose iterates converge to that root, including exact-root stops". Convergence need not reach the exact root in finitely many steps; the grid records only entry within a stated tolerance.
#
# **Predict first:** for `z³ − 1` on a square grid, will the three roots get equal shares of the starts? Will any start be refused?

# %%
cubic = [1, 0, 0, -1]     # <- edit me: DESCENDING order here, as numpy.roots expects; try [1, 0, -2, 2]
side = 201                # <- edit me: grid points per side

roots = list(np.roots(cubic))
axis, label = f079.basin_labels(cubic, roots, side=side)
for index, r in enumerate(roots):
    print(f"root {index + 1} at {complex(r):.3f}: {100 * np.mean(label == index):.2f} percent of starts")
print("derivative refused:", int(np.sum(label == -2)), "  step cap reached:", int(np.sum(label == -1)))

fig, ax = plt.subplots(figsize=(6.5, 6.5))
cmap = matplotlib.colors.ListedColormap(["#444444", "black", "#56B4E9", "#E69F00", "#009E73"])
ax.imshow(label, origin="lower", extent=(-2, 2, -2, 2), cmap=cmap, vmin=-2, vmax=2, interpolation="nearest")
for index, (r, marker) in enumerate(zip(roots, ["o", "s", "^"])):
    ax.plot([np.real(r)], [np.imag(r)], marker, color="white", mec="black", mew=1.8, ms=12)
    ax.annotate(f"root {index + 1}", (np.real(r), np.imag(r)), textcoords="offset points", xytext=(9, 7),
                bbox=dict(facecolor="white", edgecolor="black", boxstyle="round,pad=0.2"))
ax.set_xlabel("real part of the start")
ax.set_ylabel("imaginary part of the start")
ax.set_title("which root each start reaches (black: none within 60 steps)")
plt.show()
show(f079.newton_basins)

# %% [markdown]
# **What to notice.** The shares on the square are not equal: the real root at 1 gets a little more (35.39 percent against 32.30), because of the square's corners (the lesson's investigation checks this on a disk). The two complex roots have equal computed shares here, consistent with conjugation symmetry of the exact map; rounded grids and trajectories need separate checks. One start, the origin, is refused. With `[1, 0, -2, 2]` black regions appear: starts unresolved at the 60-step cap. A cap alone does not identify a cycle; some starts can reach a root later.

# %% [markdown]
# ## Step 9: residual against error, and the Wilkinson polynomial
#
# The cell shows the residual-against-error picture, then changes one coefficient of `(x − 1)(x − 2)···(x − 20)` by a tiny amount and recomputes the roots with 30-digit arithmetic.
#
# **Say it aloud:** "e sub tau over tau tends to minus q of alpha over p prime of alpha": the root moves at the rate perturbation over slope.
#
# **Predict first:** the coefficient of `x^19` is `−210`. It is changed by `−2^(−23)`, about `−1.2e-7`. How many of the 20 roots will still be real?

# %%
exponent = 23     # <- edit me: the change is -2**(-exponent); try 30, 40, 50

show(f079.residual_vs_error)
changed = f079.wilkinson_roots(tau=Fraction(-1, 2**exponent))
not_real = [r for r in changed if abs(r.imag) > 1e-9]
print(f"change of the x^19 coefficient: {-2.0**-exponent:.3e}")
print("roots that are no longer real:", len(not_real))
print("largest distance of a new root from the nearest whole number:",
      f"{max(abs(r - round(r.real)) for r in changed):.3e}")
show(f079.wilkinson)

# %% [markdown]
# **What to notice.** With exponent 23, ten roots are no longer real and one root is `2.8` away from every whole number. The lesson's picture shows them. With exponent 50 (a change near `9e-16`) all roots stay real and move by about `2e-6` at most: the first-order regime. Nothing here is the fault of the root finder; the roots of the changed polynomial really are there.

# %% [markdown]
# ## Step 10: the companion matrix
#
# The cell builds the companion matrix of a monic cubic from its roots and compares its eigenvalues with the roots.
#
# **Say it aloud:** "C p times w of z minus z times w of z has minus m p of z on top and zeros below".
#
# **Predict first:** for the roots 1, 2, 3 the polynomial is `z³ − 6z² + 11z − 6`. What is the first row of the companion matrix?

# %%
wanted_roots = [1.0, 2.0, 3.0]     # <- edit me: three roots

descending = np.poly(wanted_roots)                 # monic coefficients, highest power first
C = np.zeros((3, 3))
C[0, :] = -descending[1:]
C[1, 0] = C[2, 1] = 1.0
print(C)
print("eigenvalues:", [f"{v:.6g}" for v in np.sort_complex(np.linalg.eigvals(C))])
z_test = 2.5
w = np.array([z_test**2, z_test, 1.0])
print("C w - z w at z = 2.5:", (C @ w - z_test * w).round(8).tolist(), "  p(2.5) =", round(float(np.polyval(descending, z_test)), 8))

# %% [markdown]
# **What to notice.** First row `(6, -11, 6)`: the negatives of the lower coefficients. The eigenvalues are the roots. At a non-root the vector `C w − z w` is `(−p(z), 0, 0)`: here `(0.375, 0, 0)` with `p(2.5) = −0.375`. Try the roots `[1.0, 1.0, 1.0]`: the computed eigenvalues are no longer exactly 1, because a triple root is ill-conditioned.

# %% [markdown]
# ## Step 11: Newton's method as "minimise the second-order model", and what it costs
#
# The cell takes one Newton step for the minimum of `f(w) = e^w − 2w`, shows the lesson's picture of the model, and counts the cost of a Newton step for a model with `n` parameters.
#
# **Say it aloud:** "the step is minus g over h": minus the slope divided by the curvature.
#
# **Predict first:** a model has one million parameters. How many numbers are in its Hessian? How many bytes is that in 32-bit floats?

# %%
n = 1_000_000     # <- edit me: number of parameters

w0 = 2.0
g, h = math.exp(w0) - 2, math.exp(w0)
print(f"slope g = {g:.4f}, curvature h = {h:.4f}, Newton step -g/h = {-g / h:.4f}, new w = {w0 - g / h:.4f}")
show(f079.quadratic_model)
print(f"n = {n:,}: gradient {n:,} numbers ({4 * n / 1e6:,.0f} MB); Hessian {n * n:,} numbers ({4 * n * n / 1e12:,.0f} TB)")
print(f"elimination: about {n**3 / 3:.2e} operations; at an assumed 1e12 per second: {n**3 / 3 / 1e12 / 86400:.1f} days")

# %% [markdown]
# **What to notice.** The step `−0.7293` takes `w` from 2 to `1.2707`, the bottom of the dashed parabola. For a million parameters the Hessian has `10^12` numbers, 4 TB, and one elimination takes days at the assumed rate. Change `n` to `1000`: 4 MB and a fraction of a second. The method is practical for small problems and out of reach for large ones without approximations.

# %% [markdown]
# ## Try it: five exercises
#
# Each exercise has a worked answer cell that runs. Try on paper first.
#
# ### Try it 1
# Do two Newton steps for `x² − 3` from `x_0 = 2` in exact fractions. Give `x_2` and the value of `p` there.

# %%
x = Fraction(2)
for _ in range(2):
    x = x - (x * x - 3) / (2 * x)
print("x_2 =", x, "  p(x_2) =", x * x - 3)

# %% [markdown]
# **Answer.** `x_1 = 2 − 1/4 = 7/4`; `x_2 = 7/4 − 1/56 = 97/56`; `p(x_2) = 1/3136 = (1/56)²`.
#
# ### Try it 2
# For `p(z) = z² − 2` at `z = 3/2`, compute `eta_min` by hand and check it.

# %%
a = [Fraction(-2), Fraction(0), Fraction(1)]
zz = Fraction(3, 2)
p_val = sum(a_j * zz**j for j, a_j in enumerate(a))
d_val = sum(abs(a_j) * zz**j for j, a_j in enumerate(a))
print("p =", p_val, "  d =", d_val, "  eta_min =", p_val / d_val)

# %% [markdown]
# **Answer.** `p = 1/4`, `d = 2 + 9/4 = 17/4`, `eta_min = 1/17`. The zero coefficient of `z` contributes nothing to `d` and is not allowed to change.
#
# ### Try it 3
# A Newton run on `(z − 1)³` starts at 2. Predict the first three errors, then run it.

# %%
z = Fraction(2)
errors = []
for _ in range(3):
    z = z - (z - 1)**3 / (3 * (z - 1)**2)
    errors.append(z - 1)
print("errors:", [str(e) for e in errors])

# %% [markdown]
# **Answer.** The factor is `(m − 1)/m = 2/3` exactly, because `g` is constant: `2/3, 4/9, 8/27`.
#
# ### Try it 4
# A stopping test `abs(p(x)) < 1e-8` is applied to `p(x) = 1e-12 (x − 1)` at `x = 2`. Does it accept? What does `eta_min` say?

# %%
c, x_try = 1e-12, 2.0
residual = abs(c * (x_try - 1))
eta = residual / (abs(c) + abs(c) * abs(x_try))
print("residual test accepts:", residual < 1e-8, "  eta_min =", round(eta, 4), "  eta test accepts:", eta < 1e-8)

# %% [markdown]
# **Answer.** The residual test accepts a point at distance 1 from the root. `eta_min = 1/3`, so the relative test rejects it.
#
# ### Try it 5
# For the least-squares loss `f(w) = ½(w − 3)² · 10`, start at `w = 0`. Where does one Newton step land? Where does one gradient step with step size `0.05` land?

# %%
w_start = 0.0
g1, h1 = 10 * (w_start - 3), 10.0
print("Newton:", w_start - g1 / h1, "  gradient step:", w_start - 0.05 * g1)

# %% [markdown]
# **Answer.** The slope is `−30` and the curvature `10`. Newton: `0 − (−30)/10 = 3`, the exact minimum, because the loss is its own second-order model. Gradient step: `0 + 0.05 · 30 = 1.5`, halfway; each further step halves the remaining distance because `1 − 0.05 · 10 = 0.5`.

# %%
TMP.cleanup()
print("temporary folder removed")
