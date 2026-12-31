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
# # Prereq 049 workbench: constraints and Lagrange multipliers
#
# Companion to [lesson 049](../../prereq/lessons/05_calculus/049_constraints_and_lagrange_multipliers.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the level of the line constraint, the point on the circle, the coefficients of the objective, the target mean of the die, the old distribution, the rewards and the KL budget. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic, `math` has logarithms, `numpy` is the array library and `sympy` does exact algebra. The lesson's figures are drawn by `code/prereq_steps/figures/f049.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "import numpy as np" makes the library available under the short name `np`.
#
# **Predict first:** the cell prints the names of the figure functions it found. How many figures does the lesson show?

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

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f049.py"
spec = importlib.util.spec_from_file_location("f049", script)
f049 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f049)

TMP = Path(tempfile.mkdtemp(prefix="pq049_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


def entropy(p):
    """Entropy in nats; a zero share contributes zero."""
    return -sum(x * math.log(x) for x in p if x > 0)


def kl(p, q):
    """KL divergence of p from q; a zero share of p contributes zero."""
    return sum(x * math.log(x / y) for x, y in zip(p, q) if x > 0)


print(sorted(name.strip("_") for name in dir(f049)
             if name.startswith("_") and not name.startswith("__") and name not in ("_arrow", "_entropy", "_tilted_die")))

# %% [markdown]
# **What to notice.** Seven figure functions. `show(f049._line_on_contours, level=1.0)` draws one of them with the number you give. Two helper functions, `entropy` and `kl`, are defined for the later steps. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: feasibility, walking along the line
#
# The cell evaluates `f = x² + y²` at the unconstrained minimum and at nine points of the line `x + y = LEVEL`, written as `(t, LEVEL − t)`.
#
# **Say it aloud:** "F is the set of all points where h equals zero; only those points are compared."
#
# **Predict first:** with `LEVEL = 1`, at which t is f smallest, and what is the value? What changes if `LEVEL = 2`?

# %%
LEVEL = Fraction(1)   # <- edit me: the right-hand side of x + y = LEVEL


def f(x, y):
    return x * x + y * y


print("unconstrained minimum (0, 0): f =", f(0, 0), " feasible?", 0 + 0 == LEVEL)
for k in range(9):
    t = LEVEL * Fraction(k, 8)
    x, y = t, LEVEL - t
    print(f"t = {str(t):>4}  point ({str(x):>4}, {str(y):>4})  x + y = {x + y}  f = {str(f(x, y)):>6}")

# %% [markdown]
# **What to notice.** The values fall, reach `LEVEL²/2` at the middle row `t = LEVEL/2`, and rise again. The origin has a smaller f but is not on the line. Square completion in the lesson proves the middle row is the minimum over every real t, not only these nine.

# %% [markdown]
# ## Step 2: the picture, with the gradients
#
# The cell draws the contour circles of f, the line, and the gradients at the solution and at one other feasible point.
#
# **Say it aloud:** "at the constrained minimum the gradient of f is lambda times the gradient of h."
#
# **Predict first:** at the solution, is the dotted green arrow (the part of ∇f along the line) present?

# %%
show(f049._line_on_contours, level=float(LEVEL))

# %% [markdown]
# **What to notice.** At the red dot the red arrow ∇f lies on the dashed blue arrow ∇h: no part of ∇f points along the line. At the orange square ∇f leans, and its part along the line (dotted green) shows which way to slide to change f.

# %% [markdown]
# ## Step 3: feasible curves and tangent directions on the circle
#
# The cell picks a point of the unit circle by its angle, takes the feasible curve `c(t) = (cos(θ + t), sin(θ + t))`, estimates its velocity by a central difference and multiplies by the constraint Jacobian `[2x, 2y]`.
#
# **Say it aloud:** "J h at a, times v, equals zero: the velocity of a feasible curve is perpendicular to the constraint gradient."
#
# **Predict first:** for `ANGLE = 0` the point is (1, 0). What is the velocity? What is `J v`?

# %%
ANGLE = 0.0   # <- edit me: the angle of the point a, in degrees

theta = math.radians(ANGLE)
a = (math.cos(theta), math.sin(theta))
step = 1e-6
plus = (math.cos(theta + step), math.sin(theta + step))
minus = (math.cos(theta - step), math.sin(theta - step))
v = ((plus[0] - minus[0]) / (2 * step), (plus[1] - minus[1]) / (2 * step))
jac = (2 * a[0], 2 * a[1])
print(f"a = ({a[0]:.4f}, {a[1]:.4f})   velocity v = ({v[0]:.4f}, {v[1]:.4f})   J = [{jac[0]:.4f}, {jac[1]:.4f}]")
print(f"J v = {jac[0] * v[0] + jac[1] * v[1]:.6f}")
for t in (0.1, 0.01, 0.001):
    along_v = (a[0] + t * v[0]) ** 2 + (a[1] + t * v[1]) ** 2 - 1
    along_normal = (a[0] + t * a[0]) ** 2 + (a[1] + t * a[1]) ** 2 - 1
    print(f"straight step t = {t}: h after a tangent step = {along_v:.8f}   h after a normal step = {along_normal:.6f}")
show(f049._tangent_direction, angle_degrees=ANGLE)

# %% [markdown]
# **What to notice.** `J v` is zero. A straight step along the tangent leaves the circle by `t²` (second order); a step along the gradient leaves it by about `2t` (first order). In the picture the green velocity and the red gradient make a right angle at every point you choose.

# %% [markdown]
# ## Step 4: the multiplier equations, solved exactly
#
# The cell builds the Lagrangian `L = f − λh` for `f = A·x² + B·y²` on the line `x + y = LEVEL`, differentiates it with SymPy and solves the three equations.
#
# **Say it aloud:** "the gradient of L with respect to x and y equals zero, and h equals zero: three equations, three unknowns."
#
# **Predict first:** with `A = B = 1` and `LEVEL = 1` the answer is x = y = 1/2, λ = 1. With `A = 1, B = 2`, which coordinate is larger?

# %%
A, B = 1, 1   # <- edit me: the objective is A*x**2 + B*y**2

xs, ys, ls = sp.symbols("x y lambda")
objective = A * xs**2 + B * ys**2
constraint = xs + ys - sp.Rational(LEVEL.numerator, LEVEL.denominator)
lagrangian = objective - ls * constraint
equations = [sp.diff(lagrangian, xs), sp.diff(lagrangian, ys), constraint]
print("equations, each equal to zero:", equations)
solution = sp.solve(equations, [xs, ys, ls], dict=True)[0]
print("solution:", solution, "  value:", objective.subs(solution))
t = sp.symbols("t")
restricted = sp.expand(objective.subs({xs: t, ys: constraint.subs({xs: 0, ys: 0}) * -1 - t}))
print("restricted objective g(t) =", restricted, "  g''(t) =", sp.diff(restricted, t, 2))

# %% [markdown]
# **What to notice.** The equations give one candidate. The last line classifies it: the restricted objective is a parabola in t with positive second derivative `2(A + B)`, so the candidate is the global minimum when `A + B > 0`. The equations alone would not have told you that.

# %% [markdown]
# ## Step 5: entropy and the uniform distribution
#
# The cell computes the entropy of a distribution you choose, the partial derivatives `−ln pᵢ − 1`, and compares with the uniform distribution on the same number of outcomes.
#
# **Say it aloud:** "H of p equals minus the sum of p i times the natural log of p i."
#
# **Predict first:** is the entropy of `(0.4, 0.3, 0.2, 0.1)` above or below `ln 4 ≈ 1.386`? Are its four partial derivatives equal?

# %%
P = [0.4, 0.3, 0.2, 0.1]   # <- edit me: non-negative numbers that sum to one

assert abs(sum(P) - 1) < 1e-12 and min(P) >= 0, "P must be a probability vector"
n = len(P)
uniform = [1 / n] * n
print(f"H(P) = {entropy(P):.6f}   H(uniform) = {entropy(uniform):.6f}   ln n = {math.log(n):.6f}")
print("partials at P:      ", [f"{-math.log(x) - 1:.4f}" if x > 0 else "undefined" for x in P])
print("partials at uniform:", [f"{-math.log(x) - 1:.4f}" for x in uniform])
print(f"gap ln n - H(P) = {math.log(n) - entropy(P):.6f}   KL(P || uniform) = {kl(P, uniform):.6f}")

# %% [markdown]
# **What to notice.** At the uniform point all partial derivatives are equal (to `ln n − 1`), so one multiplier matches them all. At your P they differ, unless you typed the uniform distribution. The last line shows the certificate: the gap `ln n − H(P)` equals the KL divergence of P from uniform, which is never negative.

# %% [markdown]
# ## Step 6: maximum entropy with a fixed mean
#
# The cell finds the maximum-entropy distribution on the faces 1 to 6 with the mean you ask for, by bisection on `x = e^(−μ)`, and draws it beside the fair die.
#
# **Say it aloud:** "p i equals e to the minus mu v i, divided by Z: the shares are exponential in the values."
#
# **Predict first:** for `TARGET = 4.5`, do the bars rise or fall from face 1 to face 6? What is the ratio of neighbouring bars for `TARGET = 3.5`?

# %%
TARGET = 4.5   # <- edit me: a mean strictly between 1 and 6

assert 1 < TARGET < 6, "the mean of a die lies strictly between 1 and 6"
p_die = f049._tilted_die(TARGET)
ratio = p_die[1] / p_die[0]
print("shares:", [round(x, 5) for x in p_die])
print(f"sum = {sum(p_die):.6f}   mean = {sum((i + 1) * x for i, x in enumerate(p_die)):.6f}")
print(f"ratio of neighbours x = {ratio:.6f}   multiplier mu = -ln x = {-math.log(ratio):.6f}")
print(f"entropy = {entropy(p_die):.6f}   fair die: {math.log(6):.6f}")
show(f049._max_entropy, target=TARGET)

# %% [markdown]
# **What to notice.** Every bar is the same multiple of the bar before it. A target above 3.5 gives a ratio above one and a negative μ; a target below 3.5 gives a ratio below one and a positive μ; 3.5 gives ratio one, μ = 0 and the fair die. The entropy is below `ln 6` unless the target is 3.5.

# %% [markdown]
# ## Step 7: a linear objective on the unit circle
#
# The cell solves `∇f = λ∇h` for `f = CX·x + CY·y` on `x² + y² = 1` and draws the contour lines, the circle and the gradients.
#
# **Say it aloud:** "the vector CX, CY equals two lambda times the vector x, y."
#
# **Predict first:** for `CX = 3, CY = 4`, what are the two candidates and their values? What is |λ|?

# %%
CX, CY = 3.0, 4.0   # <- edit me: the objective is CX*x + CY*y (not both zero)

norm = math.hypot(CX, CY)
for sign in (1, -1):
    lam = sign * norm / 2
    x, y = CX / (2 * lam), CY / (2 * lam)
    print(f"lambda = {lam:+.4f}   point ({x:+.4f}, {y:+.4f})   x^2 + y^2 = {x * x + y * y:.6f}   f = {CX * x + CY * y:+.4f}")
grid = [(math.cos(k * math.pi / 1800), math.sin(k * math.pi / 1800)) for k in range(3600)]
best = max(grid, key=lambda point: CX * point[0] + CY * point[1])
print(f"largest f on a 0.1 degree grid: {CX * best[0] + CY * best[1]:.4f} at ({best[0]:.4f}, {best[1]:.4f})")
show(f049._circle_gradients, cx=CX, cy=CY)

# %% [markdown]
# **What to notice.** The two candidates are opposite points, with values plus and minus the length of `(CX, CY)`. The grid search, which uses no calculus, lands next to the positive candidate. In the picture the highest contour line the circle reaches is tangent to it.

# %% [markdown]
# ## Step 8: the best new distribution within a KL budget
#
# The cell takes an old distribution Q on three outcomes, rewards R and a budget EPS. It finds η by bisection so that `p = Q·e^(ηR)/Z` has `KL(p ‖ Q) = EPS`, and draws the triangle picture.
#
# **Say it aloud:** "p i equals q i times e to the eta r i, divided by Z: the old distribution reweighted by an exponential of the reward."
#
# **Predict first:** with the lesson's numbers the answer is p = (1/4, 1/4, 1/2) and η = ln 2 ≈ 0.6931. If you halve EPS, does η go up or down?

# %%
Q = [0.5, 0.25, 0.25]      # <- edit me: old distribution, three positive shares that sum to one
R = [0.0, 1.0, 2.0]        # <- edit me: rewards, not all equal
EPS = math.log(2) / 4      # <- edit me: the KL budget, positive and below -ln(share of the best outcome)


def tilt(eta, q=None, r=None):
    q = Q if q is None else q
    r = R if r is None else r
    weights = [qi * math.exp(eta * ri) for qi, ri in zip(q, r)]
    z = sum(weights)
    return [w / z for w in weights]


def solve_eta(eps):
    low, high = 0.0, 60.0
    for _ in range(100):
        middle = (low + high) / 2
        if kl(tilt(middle), Q) < eps:
            low = middle
        else:
            high = middle
    return (low + high) / 2


limit = -math.log(sum(qi for qi, ri in zip(Q, R) if ri == max(R)))
assert 0 < EPS < limit, f"EPS must be between 0 and {limit:.4f}"
eta = solve_eta(EPS)
p_star = tilt(eta)
print(f"eta = {eta:.6f}   1/eta = {1 / eta:.6f}")
print("p* =", [round(x, 6) for x in p_star], "  ratios p*/Q =", [round(x / y, 6) for x, y in zip(p_star, Q)])
print(f"KL(p* || Q) = {kl(p_star, Q):.6f}   budget = {EPS:.6f}")
print(f"mean reward: old {sum(x * y for x, y in zip(Q, R)):.6f}   new {sum(x * y for x, y in zip(p_star, R)):.6f}")
show(f049._kl_update, q=tuple(Q), r=tuple(R), eps=EPS)

# %% [markdown]
# **What to notice.** The new distribution uses the whole budget. The ratios `p*/Q` are exponential in the reward: with rewards 0, 1, 2 each ratio is the same multiple of the one before. In the picture the red dot sits where the dashed exponential path crosses the blue budget edge, and a reward line is tangent to the edge there.

# %% [markdown]
# ## Step 9: a plot you can change, reward against budget
#
# The cell sweeps the budget from small to large, solves for η each time and plots the best mean reward and the multiplier `1/η`.
#
# **Say it aloud:** "the multiplier is the extra reward bought per extra unit of budget."
#
# **Predict first:** does the reward curve rise in a straight line, or does it flatten? Does `1/η` rise or fall as the budget grows?

# %%
BUDGETS = np.linspace(0.005, 0.9 * limit, 40)   # <- edit me: the budgets to try

etas = [solve_eta(float(e)) for e in BUDGETS]
rewards = [sum(x * y for x, y in zip(tilt(e), R)) for e in etas]
slopes = np.gradient(rewards, BUDGETS)
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
left.plot(BUDGETS, rewards, color="#0072B2", marker="o", markersize=3)
left.set_xlabel("KL budget eps")
left.set_ylabel("best mean reward V(eps)")
left.set_title("A larger budget buys more reward, at a falling rate")
right.plot(BUDGETS, [1 / e for e in etas], color="#D55E00", lw=2, label="multiplier 1/eta")
right.plot(BUDGETS, slopes, color="black", linestyle=":", lw=2, label="slope of V(eps), by differences")
right.set_xlabel("KL budget eps")
right.set_ylabel("reward per unit of budget")
right.set_ylim(0, min(10, 1 / etas[0]) * 1.05)
right.set_title("The multiplier is the slope of the best value")
right.legend()
fig.tight_layout()
plt.show()
print(f"at eps = {BUDGETS[20]:.4f}: 1/eta = {1 / etas[20]:.4f}   slope of V = {slopes[20]:.4f}")

# %% [markdown]
# **What to notice.** The reward curve is concave: it flattens. In the right panel the solid line `1/η` and the dotted measured slope of the reward curve lie on one another, except at the smallest budgets, where the curve bends so fast that a difference over one grid spacing is a coarse estimate. That is the meaning of a multiplier measured in the lesson's "A small investigation": the rate at which the best value changes with the constraint level.

# %% [markdown]
# ## Step 10: curvature comes from the constraint
#
# The cell compares `f = 3x + 4y` along the circle and along the straight tangent line at the maximum, estimates the second derivative along the circle and evaluates `vᵀ H_L v`.
#
# **Say it aloud:** "v transpose H L v: the second-order change of f along a feasible curve with velocity v."
#
# **Predict first:** the objective is linear, so its own Hessian is zero. Is the second derivative along the circle zero?

# %%
a_max = (0.6, 0.8)
v_tan = (-0.8, 0.6)
lam_max = 2.5


def along_circle(t):
    return 3 * (a_max[0] * math.cos(t) + v_tan[0] * math.sin(t)) + 4 * (a_max[1] * math.cos(t) + v_tan[1] * math.sin(t))


d = 1e-4
second = (along_circle(d) - 2 * along_circle(0.0) + along_circle(-d)) / d**2
form = -2 * lam_max * (v_tan[0] ** 2 + v_tan[1] ** 2)
print(f"second derivative along the circle: {second:.4f}   v^T H_L v = {form:.4f}   v^T H_f v = 0")
show(f049._constraint_curvature)

# %% [markdown]
# **What to notice.** Both numbers are −5. Along the straight tangent line the objective is flat; along the circle it bends down. The bending is `−λ` times the constraint's Hessian `2I`, on the tangent vector.

# %% [markdown]
# ## Step 11: a minimum at a boundary
#
# The cell minimizes `(x − CENTRE)²` on the interval [0, 1] by comparing a grid, and prints the slope at the minimizer.
#
# **Say it aloud:** "f prime of a times d is at least zero for every inward direction d."
#
# **Predict first:** for `CENTRE = 2` the minimizer is x = 1 with slope −2. Where is the minimizer for `CENTRE = 0.3`, and what is the slope there?

# %%
CENTRE = 2.0   # <- edit me: the unconstrained minimizer

grid = [k / 1000 for k in range(1001)]
best_x = min(grid, key=lambda x: (x - CENTRE) ** 2)
slope = 2 * (best_x - CENTRE)
print(f"minimizer on [0, 1]: x = {best_x}   value = {(best_x - CENTRE) ** 2:.4f}   slope there = {slope:.4f}")
print("interior minimum (slope zero)" if 0 < best_x < 1 else "boundary minimum (slope need not be zero)")
show(f049._boundary_minimum, centre=CENTRE)

# %% [markdown]
# **What to notice.** When CENTRE is inside the interval, the minimum is interior and the slope is zero. When it is outside, the minimum is at the nearer end and the slope is not zero; its sign makes every inward move go uphill.

# %% [markdown]
# ## Step 12: a singular constraint description
#
# The cell tries to solve `∇f = λ∇h` at the origin for the objective `f = y` and two descriptions of the line `y = 0`.
#
# **Say it aloud:** "the constraint description is singular here: its gradient is the zero vector."
#
# **Predict first:** which of `h = y` and `h = y³` gives a multiplier at the origin?

# %%
grad_f = np.array([0.0, 1.0])
for name, grad_h in (("h = y", np.array([0.0, 1.0])), ("h = y^3", np.array([0.0, 0.0]))):
    lam_fit = np.linalg.lstsq(grad_h.reshape(2, 1), grad_f, rcond=None)[0][0]
    leftover = grad_f - lam_fit * grad_h
    print(f"{name:8s} rank = {np.linalg.matrix_rank(grad_h.reshape(1, 2))}   lambda = {lam_fit:.1f}   leftover = {leftover}")

# %% [markdown]
# **What to notice.** Same line, same objective. The description `h = y` has rank one and a multiplier. The description `h = y³` has rank zero, and the whole objective gradient is left over. Check the rank before trusting a missing multiplier.

# %% [markdown]
# ## Try it 1
#
# Maximize `xy` on the line `x + y = 12`. Find the point, the value and the multiplier.

# %%
x1, y1, l1 = sp.symbols("x y lambda")
sol1 = sp.solve([y1 - l1, x1 - l1, x1 + y1 - 12], [x1, y1, l1], dict=True)[0]
print(sol1, "  value:", (x1 * y1).subs(sol1))
assert sol1[x1] == 6 and sol1[l1] == 6

# %% [markdown]
# **Worked answer.** `∇(xy) = (y, x)` and `∇h = (1, 1)`, so `y = λ` and `x = λ`. The constraint gives `2λ = 12`, so `λ = 6`, the point is (6, 6) and the value is 36. Classification: `t(12 − t) = 36 − (t − 6)²`, which is at most 36.

# %% [markdown]
# ## Try it 2
#
# Find the point of the line `x + 2y = 5` closest to the origin.

# %%
x2, y2, l2 = sp.symbols("x y lambda")
sol2 = sp.solve([2 * x2 - l2, 2 * y2 - 2 * l2, x2 + 2 * y2 - 5], [x2, y2, l2], dict=True)[0]
print(sol2, "  squared distance:", (x2**2 + y2**2).subs(sol2))
assert sol2[x2] == 1 and sol2[y2] == 2

# %% [markdown]
# **Worked answer.** Minimize `x² + y²` with `h = x + 2y − 5`. `2x = λ` and `2y = 2λ`, so `x = λ/2`, `y = λ`. The constraint gives `λ/2 + 2λ = 5`, so `λ = 2`, the point is (1, 2) and the distance is `√5`. The point is a multiple of the normal (1, 2), as the closest point must be.

# %% [markdown]
# ## Try it 3
#
# Three outcomes have values 0, 1, 2. Find the maximum-entropy distribution with mean 1. Then with mean 6/7.

# %%
def three_outcomes(mean):
    x = sp.symbols("x", positive=True)
    root = sp.solve(sp.Eq((x + 2 * x**2) / (1 + x + x**2), mean), x)[0]
    z = 1 + root + root**2
    return root, [1 / z, root / z, root**2 / z]


for mean in (sp.Integer(1), sp.Rational(6, 7)):
    root, shares = three_outcomes(mean)
    print(f"mean {mean}: x = {root}   p = {[sp.nsimplify(s) for s in shares]}   mu = {sp.N(-sp.log(root), 6)}")
assert three_outcomes(sp.Integer(1))[0] == 1

# %% [markdown]
# **Worked answer.** `p = (1, x, x²)/(1 + x + x²)` and the mean is `(x + 2x²)/(1 + x + x²)`. Mean 1 gives `x + 2x² = 1 + x + x²`, so `x² = 1`, `x = 1`: the uniform distribution, with μ = 0, because 1 is the uniform mean. Mean 6/7 gives `8x² + x − 6 = 0`, whose positive root is `(−1 + √193)/16 ≈ 0.806`; the shares fall by that factor from one outcome to the next.

# %% [markdown]
# ## Try it 4
#
# Old distribution `q = (1/3, 1/3, 1/3)`, rewards `r = (0, 1, 2)`. Reweight with `e^η = 3`. Find the new distribution, its mean reward and the KL budget it uses.

# %%
q4 = [Fraction(1, 3)] * 3
w4 = [qi * 3**ri for qi, ri in zip(q4, (0, 1, 2))]
p4 = [w / sum(w4) for w in w4]
print("p =", [str(x) for x in p4], "  mean reward =", sum(x * r for x, r in zip(p4, (0, 1, 2))))
print(f"KL(p || q) = {kl([float(x) for x in p4], [float(x) for x in q4]):.6f}")
assert p4 == [Fraction(1, 13), Fraction(3, 13), Fraction(9, 13)]

# %% [markdown]
# **Worked answer.** Weights `(1/3)·1, (1/3)·3, (1/3)·9 = 1/3, 1, 3`, sum `13/3`, so `p = (1/13, 3/13, 9/13)`. Mean reward `3/13 + 18/13 = 21/13 ≈ 1.615`, up from 1. Because q is uniform, this p is softmax of `ηr` with `η = ln 3`: the maximum-entropy distribution with mean reward 21/13. The budget used is `KL(p‖q) = ln 3 − H(p) ≈ 0.3083`.

# %% [markdown]
# ## Try it 5
#
# For `f = x²` on the unit circle, list all candidates of the multiplier equations and classify each with `vᵀ H_L v` on the tangent.

# %%
x5, y5, l5 = sp.symbols("x y lambda", real=True)
h5 = x5**2 + y5**2 - 1
for cand in sp.solve([2 * x5 - 2 * l5 * x5, -2 * l5 * y5, h5], [x5, y5, l5], dict=True):
    tangent = (-cand[y5], cand[x5])
    h_l = sp.Matrix([[2, 0], [0, 0]]) - cand[l5] * sp.Matrix([[2, 0], [0, 2]])
    form = (sp.Matrix([tangent]) * h_l * sp.Matrix(tangent))[0]
    kind = "strict local minimum" if form > 0 else "strict local maximum"
    print(f"point ({cand[x5]}, {cand[y5]})  lambda = {cand[l5]}  f = {cand[x5]**2}  tangent form = {form}  -> {kind}")

# %% [markdown]
# **Worked answer.** The equations `2x = 2λx`, `0 = 2λy`, `x² + y² = 1` give four candidates. At `(0, ±1)`: λ = 0, `H_L = H_f = diag(2, 0)`, tangent `(∓1, 0)`, form +2: minima, value 0. At `(±1, 0)`: λ = 1, `H_L = diag(2, 0) − 2I = diag(0, −2)`, tangent `(0, ±1)`, form −2: maxima, value 1. The equations alone list all four without saying which is which.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/05_calculus/049_constraints_and_lagrange_multipliers.md) and work its "More practice, fully worked" section on paper.
