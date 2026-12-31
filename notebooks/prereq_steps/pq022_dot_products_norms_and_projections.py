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
# # Prereq 022 workbench: dot products, norms and projections
#
# Companion to [lesson 022](../../prereq/lessons/03_linear_algebra/022_dot_products_norms_and_projections.md). It follows the lesson's order: the dot product, the norm, orthogonality and angles, Cauchy–Schwarz, the triangle inequality, projection, the calculator experiment, and then the attention scores of Chapter 6 and the lesson's investigation.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`. Most cells use the pair `u = (3, 1)`, `v = (1, 2)` of the lesson; change it and watch every quantity move.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy, Matplotlib and SymPy. It writes only into a temporary folder that it deletes.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries, loads the lesson's figure script by its file path, and defines the three plain-Python helpers used below: `dot`, `norm` and `show`.
#
# **Say it aloud:** "dot returns the sum of x times y, for x, y in zip of a and b."
#
# **Predict first:** how many figures did the lesson show?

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

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f022.py"
spec = importlib.util.spec_from_file_location("f022", script)
f022 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f022)

figure_folder = Path(tempfile.mkdtemp(prefix="pq022_"))
figure_paths = {p.name: p for p in f022.make(figure_folder)}
# %matplotlib inline
print(len(figure_paths), "figures:", sorted(figure_paths))


def show(name):
    """Display one of the lesson's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def norm(a):
    return math.sqrt(dot(a, a))


# %% [markdown]
# **What to notice.** Eight figures. `zip(..., strict=True)` makes `dot` raise an error when the two vectors have different numbers of components. `%matplotlib inline` comes after `make` because `make` switches Matplotlib to a file-only mode.

# %% [markdown]
# ## Step 1: the dot product, one position at a time
#
# The cell multiplies matching components, keeps a running total, and prints every pass.
#
# **Say it aloud:** "u dot v equals the sum over k of u sub k times v sub k."
#
# **Predict first:** the three products and the final total for `u = (1, 2, −1)`, `v = (3, 0, 4)`.

# %%
u = (1, 2, -1)      # <- edit me
v = (3, 0, 4)       # <- edit me

total = 0
for k in range(len(u)):
    product = u[k] * v[k]
    total = total + product
    print("k =", k, ":", u[k], "*", v[k], "=", product, "  running total =", total)
print("u . v =", total, "  v . u =", dot(v, u))

# %% [markdown]
# **What to notice.** Products 3, 0, −4; total −1. The result is one number. Swap `u` and `v`: the total does not change. Multiply every entry of `u` by 2: the total doubles.

# %% [markdown]
# The lesson's picture of the two stages: multiply down each column, add along the row.
#
# **Say it aloud:** "the row of products is an intermediate list; the dot product is the single number."
#
# **Predict first:** how many numbers does the bottom row hold, and how many does the answer box hold?

# %%
show("022_dot_terms.png")

# %% [markdown]
# **What to notice.** Three products, one answer.

# %% [markdown]
# ## Step 2: the same in NumPy, with shapes
#
# The cell shows the componentwise product `u * v` (a vector), then `np.dot` and `@` (a number), and prints each shape.
#
# **Say it aloud:** "u at v" for `u @ v`; shape `()` is "no axes: a single number".
#
# **Predict first:** the shape of `u * v` and the shape of `u @ v`.

# %%
ua = np.array([1, 2, -1])       # <- edit me
va = np.array([3, 0, 4])        # <- edit me
print("u * v        =", ua * va, " shape", (ua * va).shape)
print("np.dot(u, v) =", np.dot(ua, va), " shape", np.dot(ua, va).shape)
print("u @ v        =", ua @ va)
print("(u * v).sum() =", (ua * va).sum())

# %% [markdown]
# **What to notice.** `u * v` has shape `(3,)`: it is not the dot product. The dot product has shape `()`. When a "similarity" prints with a shape like `(3,)`, the sum is missing.

# %% [markdown]
# ## Step 3: norm, distance and unit vector
#
# The cell computes a norm in three stages (squares, sum, root), a distance between two points, and a unit vector with exact fractions.
#
# **Say it aloud:** "the norm of v is the square root of v dot v."
#
# **Predict first:** the norm of `(2, −3, 6)`, the distance from `(1, −2)` to `(4, 2)`, and the unit vector of `(3, 4)`.

# %%
v3 = (2, -3, 6)     # <- edit me
P = (1, -2)         # <- edit me
Q = (4, 2)          # <- edit me
w = (3, 4)          # <- edit me: a vector whose norm is a whole number

squares = [x * x for x in v3]
print("squares", squares, " sum", sum(squares), " norm", math.sqrt(sum(squares)))
diff = tuple(Q[k] - P[k] for k in range(len(P)))
print("Q - P =", diff, " squared distance", dot(diff, diff), " distance", norm(diff))
length = Fraction(math.isqrt(dot(w, w)))
unit = tuple(Fraction(x) / length for x in w)
print("unit vector:", ", ".join(str(x) for x in unit), "  its squared norm:", dot(unit, unit))
print("norm of -2 * v3:", norm(tuple(-2 * x for x in v3)), "  2 * norm of v3:", 2 * norm(v3))

# %% [markdown]
# **What to notice.** 7.0, 5.0 and `3/5, 4/5` with squared norm exactly 1. Scaling by −2 doubles the norm: `||av|| = |a| ||v||`. (`math.isqrt` is the whole-number square root; the exact unit vector here needs a `w` whose squared norm is a perfect square.)

# %% [markdown]
# The lesson's picture: distance as a right triangle, and a unit vector on the unit circle.
#
# **Say it aloud:** "three squared plus four squared is five squared."
#
# **Predict first:** where does the unit vector of `(3, 4)` end?

# %%
show("022_norm.png")

# %% [markdown]
# **What to notice.** At `(0.6, 0.8)`, on the circle of radius 1, in the same direction as `(3, 4)`.

# %% [markdown]
# ## Step 4: orthogonality and the angle between two vectors (a plot you can change)
#
# The cell computes the dot product, the cosine and the angle for your two vectors, and draws them.
#
# **Say it aloud:** "u dot v equals norm u times norm v times cosine theta."
#
# **Predict first:** for `u = (3, 1)`, `v = (1, 2)`: the sign of the dot product and the angle. Then try `v = (−1, 3)` and `v = (−2, 1)`.

# %%
u = (3, 1)      # <- edit me
v = (1, 2)      # <- edit me

d = dot(u, v)
cosine = max(-1.0, min(1.0, d / (norm(u) * norm(v))))
angle = math.degrees(math.acos(cosine))
print("u . v =", d, "  cosine =", round(cosine, 4), "  angle =", round(angle, 2), "degrees")
print("orthogonal:", d == 0)

fig, ax = plt.subplots(figsize=(5.8, 5.8))
for vec, color, style, name in ((u, "#0072B2", "-", "u"), (v, "#D55E00", "--", "v")):
    ax.annotate("", xy=vec, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2.5, linestyle=style, mutation_scale=18))
    ax.annotate(f"{name} = {vec}", vec, textcoords="offset points", xytext=(6, 6), color=color)
reach = max(abs(c) for c in u + v) + 1
ax.set_xlim(-reach, reach)
ax.set_ylim(-reach, reach)
ax.set_aspect("equal")
ax.grid(True, color="#dddddd")
ax.axhline(0, color="black", lw=1)
ax.axvline(0, color="black", lw=1)
ax.set_xlabel("first component (x)")
ax.set_ylabel("second component (y)")
ax.set_title(f"u · v = {d}, angle = {angle:.1f}°")
plt.show()

# %% [markdown]
# **What to notice.** Dot product 5, cosine 0.7071, angle 45 degrees. With `v = (−1, 3)` the dot product is 0 and the arrows are perpendicular. With `v = (−2, 1)` it is −5 and the angle is 135 degrees. The cosine is clamped into −1 to 1 before `acos`, because float rounding can push it a hair outside.

# %% [markdown]
# The lesson's picture of the three signs.
#
# **Say it aloud:** "positive below ninety degrees, zero at ninety, negative above."
#
# **Predict first:** which panel has the small square?

# %%
show("022_dot_sign.png")

# %% [markdown]
# **What to notice.** The middle panel: dot product 0, a right angle.

# %% [markdown]
# ## Step 5: Cauchy–Schwarz, and the completed square checked with symbols
#
# The cell uses SymPy, a library for exact symbolic algebra, to check the proof's key identity for every `t` at once: `C − 2Bt + At² = A(t − B/A)² + C − B²/A`. Then it tests the inequality on your pair.
#
# **Say it aloud:** "the absolute value of u dot v is at most norm u times norm v."
#
# **Predict first:** what does `sp.simplify(left - right)` print if the identity is true for all `t`, `A`, `B`, `C`?

# %%
t, A, B, C = sp.symbols("t A B C", real=True)
left = C - 2 * B * t + A * t**2
right = A * (t - B / A) ** 2 + C - B**2 / A
print("left - right simplifies to:", sp.simplify(left - right))
print("value at t = B/A:", sp.simplify(right.subs(t, B / A)))

u = (3, 1)      # <- edit me
v = (1, 2)      # <- edit me
print("(u.v)^2 =", dot(u, v) ** 2, "  (u.u)(v.v) =", dot(u, u) * dot(v, v),
      "  inequality holds:", dot(u, v) ** 2 <= dot(u, u) * dot(v, v))
print("|u.v| =", abs(dot(u, v)), "  ||u|| ||v|| =", round(norm(u) * norm(v), 4))

# %% [markdown]
# **What to notice.** The difference simplifies to 0: the two expressions are the same for every `t` (with `A ≠ 0`). At `t = B/A` the value is `C − B²/A`, which must be nonnegative because it is a squared norm; that is the inequality. For the lesson's pair: `25 ≤ 50`. Try `v = (6, 2)`, a multiple of `u`: the two sides become equal.

# %% [markdown]
# The lesson's picture: 600 random pairs, none above the equality line.
#
# **Say it aloud:** "equality only when one vector is a multiple of the other."
#
# **Predict first:** which group of markers stays farthest below the line?

# %%
show("022_cauchy_schwarz.png")

# %% [markdown]
# **What to notice.** The squares (64 components) have small height relative to their horizontal position. Both axes use the same positive scale S, so vertical / horizontal = `(abs(u·v)/S)/((||u|| ||v||)/S)` = `abs(cos θ)`. The scale cancels. A small vertical coordinate alone does not establish a small cosine.

# %% [markdown]
# ## Step 6: the triangle inequality
#
# The cell compares `||u + v||` with `||u|| + ||v||` for your pair and prints the cross term that decides how close they are.
#
# **Say it aloud:** "the norm of a sum is at most the sum of the norms."
#
# **Predict first:** both sides for `u = (3, 1)`, `v = (1, 2)`. Then predict what happens for `v = (6, 2)` and for `v = (−3, −1)`.

# %%
u = (3, 1)      # <- edit me
v = (1, 2)      # <- edit me

s = tuple(u[k] + v[k] for k in range(len(u)))
print("u + v =", s)
print("||u + v|| =", round(norm(s), 4), "  ||u|| + ||v|| =", round(norm(u) + norm(v), 4))
print("||u + v||^2 =", dot(s, s), " = ||u||^2 + 2 u.v + ||v||^2 =", dot(u, u), "+", 2 * dot(u, v), "+", dot(v, v))
print("Pythagoras applies (cross term zero):", dot(u, v) == 0)

# %% [markdown]
# **What to notice.** 5.0 against 5.3983. With `v = (6, 2)` (same direction) the two sides are equal. With `v = (−3, −1)` the left side is 0. With an orthogonal pair such as `v = (−1, 3)` the cross term is 0 and the squared norms add.

# %% [markdown]
# The lesson's picture of the two routes.
#
# **Say it aloud:** "going directly is never longer than going through the corner."
#
# **Predict first:** the three lengths written beside the arrows.

# %%
show("022_triangle.png")

# %% [markdown]
# **What to notice.** About 3.162 and 2.236 for the two-step route (total 5.398), and 5 for the direct arrow.

# %% [markdown]
# ## Step 7: projection (two plots you can change)
#
# The cell computes the coefficient, the projection and the residual exactly, checks `r · v = 0`, and draws the vectors and the error curve `E(t)` for your `u` and `v`.
#
# **Say it aloud:** "alpha equals u dot v over v dot v; p equals alpha v; r equals u minus p."
#
# **Predict first:** α, p, r and the minimum squared error for `u = (3, 1)`, `v = (1, 2)`. Then predict which of them change when `v` becomes `(2, 4)`.

# %%
u = (3, 1)      # <- edit me
v = (1, 2)      # <- edit me (not the zero vector)

vv = dot(v, v)
if vv == 0:
    raise ValueError("cannot project onto the zero vector")
alpha = Fraction(dot(u, v), vv)
p = tuple(alpha * x for x in v)
r = tuple(a - b for a, b in zip(u, p))
print("alpha =", alpha, "  p = (" + ", ".join(str(x) for x in p) + ")", "  r = (" + ", ".join(str(x) for x in r) + ")")
print("r . v =", dot(r, v), "  ||u||^2 =", dot(u, u), " = ||p||^2 + ||r||^2 =", dot(p, p), "+", dot(r, r))

fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.4))
pf = tuple(float(x) for x in p)
reach = max(abs(c) for c in u + v + pf) + 1
line_t = np.array([-reach, reach]) / max(abs(v[0]), abs(v[1]))
ax.plot(line_t * v[0], line_t * v[1], color="#777777", linestyle=":", label="all multiples t·v")
for tail, tip, color, style, name in (((0, 0), u, "#0072B2", "-", "u"), ((0, 0), pf, "#D55E00", "-", "p = αv"),
                                      (pf, u, "#009E73", "-.", "r = u − p")):
    if tuple(tail) != tuple(tip):
        ax.annotate("", xy=tip, xytext=tail,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2.5, linestyle=style, mutation_scale=18))
    ax.plot([], [], color=color, linestyle=style, label=name)
ax.set_xlim(-reach, reach)
ax.set_ylim(-reach, reach)
ax.set_aspect("equal")
ax.grid(True, color="#dddddd")
ax.axhline(0, color="black", lw=1)
ax.axvline(0, color="black", lw=1)
ax.set_xlabel("first component (x)")
ax.set_ylabel("second component (y)")
ax.set_title(f"Projection of u = {u} onto the line through v = {v}")
ax.legend(loc="lower right")

ts = np.linspace(float(alpha) - 2, float(alpha) + 2, 201)
E = [(u[0] - tt * v[0]) ** 2 + (u[1] - tt * v[1]) ** 2 for tt in ts]
bx.plot(ts, E, color="#0072B2", lw=2.3, label="E(t) = ‖u − t·v‖²")
bx.plot(float(alpha), float(dot(r, r)), "o", color="#D55E00", markersize=10, markeredgecolor="black",
        label=f"minimum at t = α = {alpha}, E = {dot(r, r)}")
bx.set_xlabel("coefficient t")
bx.set_ylabel("squared error E(t)")
bx.set_ylim(bottom=0)
bx.set_title("The squared error is smallest at t = α")
bx.grid(True, color="#dddddd")
bx.legend(loc="upper center")
plt.show()

# %% [markdown]
# **What to notice.** α = 1, p = (1, 2), r = (2, −1), `r · v = 0`, and 10 = 5 + 5. With `v = (2, 4)` the coefficient becomes 1/2 and nothing else changes: the projection belongs to the line, the coefficient to the chosen representative of the line. The residual arrow always meets the dotted line at a right angle.

# %% [markdown]
# The lesson's two pictures of this section.
#
# **Say it aloud:** "the residual is orthogonal to the direction."
#
# **Predict first:** are the dashed error segments for `t = 1/4` and `t = 2` longer or shorter than `r`?

# %%
show("022_projection.png")
show("022_error_curve.png")

# %% [markdown]
# **What to notice.** Longer. On the curve, their squared errors are 7.8125 and 10, above the minimum 5.

# %% [markdown]
# ## Step 8: the calculator experiment and the zero direction
#
# The lesson's program, then the same lines with `v = (0, 0)`.
#
# **Say it aloud:** "alpha is assigned the fraction dot over v squared."
#
# **Predict first:** the six printed lines, then the error for the zero direction.

# %%
u = (3, 1)
v = (1, 2)
dot_uv = sum(u[k] * v[k] for k in range(2))
v_squared = sum(value * value for value in v)
alpha = Fraction(dot_uv, v_squared)
projected = tuple(alpha * value for value in v)
residual = tuple(u[k] - projected[k] for k in range(2))
print(dot_uv)
print(alpha)
print(" ".join(str(value) for value in projected))
print(" ".join(str(value) for value in residual))
print(sum(residual[k] * v[k] for k in range(2)))
print(math.sqrt(3**2 + 4**2))

try:
    Fraction(sum(u[k] * 0 for k in range(2)), 0)
except ZeroDivisionError as e:
    print(type(e).__name__ + ":", e)

# %% [markdown]
# **What to notice.** `5`, `1`, `1 2`, `2 -1`, `0`, `5.0`, then `ZeroDivisionError`. (The name `dot_uv` replaces the lesson's `dot`, because this notebook already uses `dot` for the helper function.) The division is the only line that can fail, and it fails loudly.

# %% [markdown]
# ## Step 9: attention scores are dot products
#
# The cell takes the queries and keys of Chapter 6, section 6.3, computes every query-key dot product with loops, and compares with NumPy's `Q @ K.T`.
#
# **Say it aloud:** "S sub i j equals q sub i dot k sub j."
#
# **Predict first:** the first row of the table (query `(2, 0)` against keys `(0, 1)`, `(2, 0)`, `(1, 1)`).

# %%
Q = [(2, 0), (0, 1), (1, 1)]     # <- edit me
K = [(0, 1), (2, 0), (1, 1)]     # <- edit me
d_k = len(Q[0])

S = [[dot(q, k) for k in K] for q in Q]
for i, row in enumerate(S):
    print("query", i + 1, "scores:", row)
S_np = np.array(Q, dtype=float) @ np.array(K, dtype=float).T
print("Q @ K.T shape", S_np.shape, " agrees with the loops:", np.array_equal(S_np, np.array(S, dtype=float)))
print(np.round(S_np / np.sqrt(d_k), 3))
show("022_attention_scores.png")

# %% [markdown]
# **What to notice.** `[0, 4, 2]`: orthogonal key 0, same-direction key 4, 45-degree key 2. The scaled table is Chapter 6's Step 3. Double one key, for example `K[2] = (2, 2)`: its whole column doubles, although its direction did not change. Doubling raises positive scores, leaves zero scores zero, and makes negative scores more negative.

# %% [markdown]
# ## Step 10: the investigation, with your own dimensions
#
# The cells first unpack standard deviation, then measure how the typical size of `q · k` grows with the number of components. The population is the full generating distribution. Under the lesson's independence, mean and variance assumptions its dot-product standard deviation is exactly `√d`. The finite sample gives an estimate that need not equal it.
#
# By hand for `(-1, 1)`: average `(-1+1)/2=0`; deviations −1 and 1; squares 1 and 1; average squared deviation `(1+1)/2=1`; standard deviation `√1=1`.
#
# **Say it aloud:** "subtract the mean, square the differences, average the squares, then take the square root."
#
# **Predict first:** the mean, the squared deviations, and `.std()` for these two values.

# %%
import numpy as np

values = np.array([-1.0, 1.0])
mean = values.mean()
deviations = values - mean
squared = deviations ** 2
variance = squared.mean()
print("mean:", mean)
print("deviations:", deviations)
print("squared deviations:", squared)
print("mean squared deviation:", variance)
print("square root:", np.sqrt(variance))
print("NumPy std:", values.std())

# %% [markdown]
# **What to notice.** Both routes give 1.0. By default `.std()` divides by the number of entries (`ddof=0`). It summarizes this list; for a random sample the result estimates the population value. [NumPy 2.5 documentation](https://numpy.org/doc/2.5/reference/generated/numpy.std.html), opened 2026-12-08: "By default ddof is zero".

# %% [markdown]
# Now draw the random vectors and compare the estimated standard deviations with `√d`.
#
# **Say it aloud:** "the standard deviation measured from this finite sample should be close to the square root of d."
#
# **Predict first:** the ratio (standard deviation) / √d for each d, and whether the mean absolute cosine rises or falls with d.

# %%
dims = [4, 16, 64, 256, 1024]   # <- edit me
pairs = 20000                   # <- edit me
seed = 0                        # <- edit me

rng = np.random.default_rng(seed)
stds, mean_abs_cos = [], []
for d in dims:
    q = rng.standard_normal((pairs, d))
    k = rng.standard_normal((pairs, d))
    dots = (q * k).sum(axis=1)
    cosines = dots / (np.linalg.norm(q, axis=1) * np.linalg.norm(k, axis=1))
    stds.append(dots.std())
    mean_abs_cos.append(np.abs(cosines).mean())
    print(f"d = {d:5d}  std of q.k = {stds[-1]:7.3f}  sqrt(d) = {np.sqrt(d):7.3f}  ratio = {stds[-1] / np.sqrt(d):.3f}"
          f"  mean |cosine| = {mean_abs_cos[-1]:.4f}")

fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.2))
ax.loglog(dims, stds, "o-", color="#0072B2", label="measured std of q·k")
ax.loglog(dims, np.sqrt(dims), "--", color="#D55E00", label="√d")
ax.set_xlabel("number of components d (log scale)")
ax.set_ylabel("standard deviation (log scale)")
ax.set_title("The dot product of random vectors grows like √d")
ax.grid(True, which="both", color="#dddddd")
ax.legend()
bx.loglog(dims, mean_abs_cos, "s-", color="#009E73", label="mean |cosine|")
bx.set_xlabel("number of components d (log scale)")
bx.set_ylabel("mean absolute cosine (log scale)")
bx.set_title("Random vectors become nearly orthogonal")
bx.grid(True, which="both", color="#dddddd")
bx.legend()
plt.show()

# %% [markdown]
# **What to notice.** With the starting values the ratios are 1.001, 1.003, 0.995, 1.004, 0.998, and the mean absolute cosine falls from 0.4268 to 0.0249. On the left plot the measured points lie close to the dashed `√d` line. The estimate 7.963 at d = 64 differs from the population value 8. Dividing the scores by `√d_k` removes the predicted growth under these assumptions. A mismatch calls for checks of sampling variation, the code and the assumptions; it does not by itself disprove the population identity.

# %% [markdown]
# ## Try it 1
#
# For `u = (2, −1, 2)` and `v = (1, 3, −2)` (the lesson's exercise 1), compute `u · v` and both squared norms on paper, then check Cauchy–Schwarz.
#
# **Say it aloud:** "the squared norm of u is u dot u."
#
# **Predict first:** three numbers.

# %%
u = (2, -1, 2)
v = (1, 3, -2)
print("u . v =", dot(u, v), "  u . u =", dot(u, u), "  v . v =", dot(v, v))
print("(u.v)^2 =", dot(u, v) ** 2, " <= ", dot(u, u) * dot(v, v), ":", dot(u, v) ** 2 <= dot(u, u) * dot(v, v))

# %% [markdown]
# **Worked answer.** `u · v = 2 − 3 − 4 = −5`. `u · u = 4 + 1 + 4 = 9`. `v · v = 1 + 9 + 4 = 14`. Cauchy–Schwarz in squared form: `25 ≤ 9·14 = 126`. True.

# %% [markdown]
# ## Try it 2
#
# Find every real `t` that makes `(1, t)` orthogonal to `(2, −1)` (the lesson's exercise 3), with SymPy and by hand.
#
# **Say it aloud:** "orthogonal means the dot product is zero."
#
# **Predict first:** the value of `t`.

# %%
t = sp.symbols("t", real=True)
expression = 1 * 2 + t * (-1)
print("dot product as an expression in t:", expression)
print("solutions of dot = 0:", sp.solve(sp.Eq(expression, 0), t))
print("check:", dot((1, 2), (2, -1)))

# %% [markdown]
# **Worked answer.** The dot product is `1·2 + t·(−1) = 2 − t`. Setting `2 − t = 0` gives `t = 2`. Check: `(1, 2) · (2, −1) = 2 − 2 = 0`.

# %% [markdown]
# ## Try it 3
#
# Project `u = (4, 2)` onto `v = (1, 0)` and then onto `v = (−2, 0)` (the lesson's exercises 4 and 5). Which results change?
#
# **Say it aloud:** "the coefficient depends on the representative; the projection does not."
#
# **Predict first:** α, p, r and the minimum squared error for both directions.

# %%
u = (4, 2)
for v in ((1, 0), (-2, 0)):
    alpha = Fraction(dot(u, v), dot(v, v))
    p = tuple(alpha * x for x in v)
    r = tuple(a - b for a, b in zip(u, p))
    print("v =", v, " alpha =", alpha, " p =", tuple(int(x) for x in p), " r =", tuple(int(x) for x in r),
          " minimum squared error =", dot(r, r))

# %% [markdown]
# **Worked answer.** For `v = (1, 0)`: `u · v = 4`, `v · v = 1`, α = 4, p = (4, 0), r = (0, 2), error 4. For `v = (−2, 0)`: `u · v = −8`, `v · v = 4`, α = −2, p = (−2)(−2, 0) = (4, 0), the same projection, residual and error. Only the coefficient changed.

# %% [markdown]
# ## Try it 4
#
# Normalize each row of a table of three vectors so that every row has norm one. Use `axis=1` and `keepdims=True`, and check the result.
#
# **Say it aloud:** "divide each row by its own norm."
#
# **Predict first:** the shape of the row norms with `keepdims=True`, and the three normalized rows.

# %%
X = np.array([[3.0, 4.0], [6.0, 8.0], [0.0, 2.0]])
row_norms = np.linalg.norm(X, axis=1, keepdims=True)
print("row norms:", row_norms.ravel(), " shape", row_norms.shape)
unit_rows = X / row_norms
print(unit_rows)
print("norm of each normalized row:", np.linalg.norm(unit_rows, axis=1))

# %% [markdown]
# **Worked answer.** The row norms are 5, 10 and 2. With `keepdims=True` their shape is `(3, 1)`, a column, so `X / row_norms` divides each row by its own norm (the column is stretched across the two columns of `X`, the broadcasting rule of lesson 021). The rows become `(0.6, 0.8)`, `(0.6, 0.8)` and `(0, 1)`, each with norm 1. The first two rows were multiples of each other, so they have the same unit vector.

# %% [markdown]
# ## Try it 5
#
# A key `k = (1, 1)` is scored against the query `q = (2, 0)`. Compute the dot product and the cosine. Then scale the key by 3 and compute both again.
#
# **Say it aloud:** "positive rescaling of a nonzero key scales its dot product and leaves its cosine with a nonzero query unchanged."
#
# **Predict first:** four numbers.

# %%
q = (2, 0)
for scale_factor in (1, 3):
    k = tuple(scale_factor * x for x in (1, 1))
    cosine = dot(q, k) / (norm(q) * norm(k))
    print("key =", k, " q . k =", dot(q, k), " cosine =", round(cosine, 4))

# %% [markdown]
# **Worked answer.** `q · k = 2·1 + 0·1 = 2`; the norms are 2 and √2, so the cosine is `2/(2√2) = 1/√2 ≈ 0.7071`. For the key `(3, 3)`: `q · k = 6`, three times larger; the norms are 2 and 3√2, so the cosine is `6/(6√2) = 1/√2 ≈ 0.7071`, unchanged. An attention score uses the dot product, so a longer key scores higher against this query.

# %% [markdown]
# ## Clean up
#
# The cell deletes the temporary folder that held the figure files.
#
# **Say it aloud:** "remove the tree at figure folder."
#
# **Predict first:** what does the cell print?

# %%
shutil.rmtree(figure_folder)
print("temporary folder removed:", not figure_folder.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote remains on disk.
