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
# # Prereq 021 workbench: vectors, coordinates and shapes
#
# Companion to [lesson 021](../../prereq/lessons/03_linear_algebra/021_vectors_and_shapes.md). It follows the lesson's order: components, conventions, addition, scalars, weighted averages, shapes, the calculator experiment.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line, and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the vectors, the points, the scalars, the parameter `t`, the shapes. Change one thing at a time and predict the new output first.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy and Matplotlib. It writes only into a temporary folder that it deletes.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries and loads the lesson's figure script by its file path, so that the pictures below are drawn by the same code that made the lesson's pictures.
#
# **Say it aloud:** "import numpy as n p" gives the NumPy library the short name `np`.
#
# **Predict first:** the cell prints the names of the figures the script can draw. How many did the lesson show?

# %%
import importlib.util
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f021.py"
spec = importlib.util.spec_from_file_location("f021", script)
f021 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f021)

figure_folder = Path(tempfile.mkdtemp(prefix="pq021_"))
figure_paths = {p.name: p for p in f021.make(figure_folder)}
# %matplotlib inline
print(sorted(figure_paths))


def show(name):
    """Display one of the lesson's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


# %% [markdown]
# **What to notice.** Six names. `f021.make` drew all six pictures into a temporary folder. `show(name)` displays one of them. The line `%matplotlib inline` comes after `make` on purpose: `make` switches Matplotlib to a file-only mode, and the magic switches it back so that later plots appear in the notebook.

# %% [markdown]
# ## Step 1: a vector has ordered components
#
# The cell builds a tuple, counts its components, reads each one with both numbering systems, and compares it with a reordered copy in three ways.
#
# **Say it aloud:** `v[k]` is "v at k". Mathematical `v₁` is Python `v[0]`.
#
# **Predict first:** which of the three comparisons print `True`: equal as tuples, equal as sets, equal sums?

# %%
v = (2, -1, 3)      # <- edit me
w = (-1, 2, 3)      # <- edit me: a reordered copy of v

print("number of components:", len(v))
for k in range(len(v)):
    print("Python index", k, "= math position", k + 1, "holds", v[k])
print("equal as tuples:", v == w)
print("equal as sets  :", set(v) == set(w))
print("equal sums     :", sum(v) == sum(w))

# %% [markdown]
# **What to notice.** Only the first comparison respects position, and it says `False`. For a one-entry tuple write `(5,)`; `(5)` is the integer 5. A set forgets order; a sum forgets which position each number came from. Now set `w = (2, -1, 3)` and run again: all three become `True`.

# %% [markdown]
# The lesson's picture for this section: the same two numbers in two orders, and the slots of a 3-component vector.
#
# **Say it aloud:** "v sub one is the first component of v."
#
# **Predict first:** where does the arrow for `(2, 3)` end, compared with the arrow for `(3, 2)`?

# %%
show("021_components.png")

# %% [markdown]
# **What to notice.** The solid arrow goes 3 along and 2 up; the dashed arrow goes 2 along and 3 up. Here the reordered values differ in their new positions, so the vector changes. Swapping equal entries would leave it unchanged, as with the first two entries of `(2, 2, 3)`.

# %% [markdown]
# ## Step 2: points, displacements and the origin
#
# The cell computes the displacement from `P` to `Q` (end minus start), applies it at `R`, then moves the origin and recomputes.
#
# **Say it aloud:** "the displacement from P to Q is Q minus P."
#
# **Predict first:** after the origin moves to the old point `c`, which printed tuples change and which one stays the same?

# %%
P = (1, 4)      # <- edit me
Q = (5, 2)      # <- edit me
R = (-3, 7)     # <- edit me
c = (1, 1)      # <- edit me: the old point that becomes the new origin

d = (Q[0] - P[0], Q[1] - P[1])
print("displacement from P to Q:", d)
print("R moved by it:", (R[0] + d[0], R[1] + d[1]))

P_new = (P[0] - c[0], P[1] - c[1])
Q_new = (Q[0] - c[0], Q[1] - c[1])
d_new = (Q_new[0] - P_new[0], Q_new[1] - P_new[1])
print("new coordinates: P", P_new, " Q", Q_new)
print("new displacement:", d_new, " unchanged:", d_new == d)

# %% [markdown]
# **What to notice.** The coordinates of the points change with the origin. The displacement does not: the shift `c` is subtracted from both ends and cancels. Try `c = (100, -50)`.

# %% [markdown]
# The same displacement drawn live for your `P`, `Q`, `R`. Change the points in the cell above, run it, then run this cell again.
#
# **Say it aloud:** "start plus displacement equals end."
#
# **Predict first:** will the two arrows be parallel and equally long for every choice of `R`?

# %%
fig, ax = plt.subplots(figsize=(6.5, 5.5))
end = (R[0] + d[0], R[1] + d[1])
ax.annotate("", xy=Q, xytext=P, arrowprops=dict(arrowstyle="-|>", color="#0072B2", lw=2.5, mutation_scale=18))
ax.annotate("", xy=end, xytext=R,
            arrowprops=dict(arrowstyle="-|>", color="#D55E00", lw=2.5, linestyle="--", mutation_scale=18))
for point, name in ((P, "P"), (Q, "Q"), (R, "R"), (end, "R + (Q − P)")):
    ax.plot(*point, "o", color="black")
    ax.annotate(f"{name} = {point}", point, textcoords="offset points", xytext=(6, 8))
xs = [P[0], Q[0], R[0], end[0], 0]
ys = [P[1], Q[1], R[1], end[1], 0]
ax.set_xlim(min(xs) - 2, max(xs) + 3)
ax.set_ylim(min(ys) - 2, max(ys) + 2)
ax.set_aspect("equal")
ax.grid(True, color="#dddddd")
ax.axhline(0, color="black", lw=1)
ax.axvline(0, color="black", lw=1)
ax.set_xlabel("first component (x)")
ax.set_ylabel("second component (y)")
ax.set_title(f"The displacement Q − P = {d}, drawn from P (solid) and from R (dashed)")
plt.show()

# %% [markdown]
# **What to notice.** The dashed arrow is a copy of the solid arrow moved to a new start. A displacement has components and no home position.

# %% [markdown]
# ## Step 3: vector addition
#
# The cell adds two vectors with a loop that prints every position, then defines `add`, which refuses unequal lengths, and checks the two laws on your numbers.
#
# **Say it aloud:** "component k of u plus v equals u sub k plus v sub k."
#
# **Predict first:** the three small sums, and the result of the last line, where the lengths differ.

# %%
u = (2, -1, 3)      # <- edit me
v = (-4, 2, 1)      # <- edit me
w = (1, 1, 1)       # <- edit me

for k in range(len(u)):
    print("k =", k, ":", u[k], "+", v[k], "=", u[k] + v[k])


def add(a, b):
    if len(a) != len(b):
        raise ValueError(f"cannot add: {len(a)} components and {len(b)} components")
    return tuple(a[k] + b[k] for k in range(len(a)))


print("u + v =", add(u, v), "  v + u =", add(v, u))
print("(u + v) + w =", add(add(u, v), w), "  u + (v + w) =", add(u, add(v, w)))
try:
    add((1, 2), (3, 4, 5))
except ValueError as e:
    print(type(e).__name__ + ":", e)

# %% [markdown]
# **What to notice.** Both orders and both groupings agree. That is one example of each law; the lesson's proof covers every case. The last line shows the function refusing an addition that is not defined.

# %% [markdown]
# The lesson's picture: tip-to-tail addition in both orders.
#
# **Say it aloud:** "u, then v" and "v, then u" end at the same point.
#
# **Predict first:** what four-sided figure do the four arrows make?

# %%
show("021_addition.png")

# %% [markdown]
# **What to notice.** A parallelogram. Its diagonal from the origin is the sum.

# %% [markdown]
# ## Step 4: scalars and linear combinations (a plot you can change)
#
# The cell computes `a·u + b·v` by hand-style loops and draws it: first `a·u` from the origin, then `b·v` from the tip of `a·u`.
#
# **Say it aloud:** "a u plus b v: scale u by a, scale v by b, add the results."
#
# **Predict first:** with `a = 2`, `b = -3`, `u = (1, 2)`, `v = (3, -1)`, where does the path end? (The lesson computed it by hand.)

# %%
a = 2               # <- edit me
b = -3              # <- edit me
u2 = (1, 2)         # <- edit me
v2 = (3, -1)        # <- edit me


def scale(c, vec):
    return tuple(c * x for x in vec)


au = scale(a, u2)
bv = scale(b, v2)
combo = add(au, bv)
print(f"{a}u =", au, f"  {b}v =", bv, "  sum =", combo)

fig, ax = plt.subplots(figsize=(6.5, 6))
arrows = [((0, 0), u2, "#777777", ":", "u"), ((0, 0), v2, "#777777", ":", "v"),
          ((0, 0), au, "#0072B2", "-", f"{a}u"), (au, combo, "#D55E00", "--", f"{b}v"),
          ((0, 0), combo, "#009E73", "-.", f"{a}u + {b}v")]
for tail, tip, color, style, name in arrows:
    if tail != tip:
        ax.annotate("", xy=tip, xytext=tail,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2.3, linestyle=style, mutation_scale=16))
    mid = ((tail[0] + tip[0]) / 2, (tail[1] + tip[1]) / 2)
    ax.annotate(name, mid, textcoords="offset points", xytext=(6, 6), color=color)
xs = [0, u2[0], v2[0], au[0], combo[0]]
ys = [0, u2[1], v2[1], au[1], combo[1]]
ax.set_xlim(min(xs) - 1.5, max(xs) + 1.5)
ax.set_ylim(min(ys) - 1.5, max(ys) + 1.5)
ax.set_aspect("equal")
ax.grid(True, color="#dddddd")
ax.axhline(0, color="black", lw=1)
ax.axvline(0, color="black", lw=1)
ax.set_xlabel("first component (x)")
ax.set_ylabel("second component (y)")
ax.set_title(f"Linear combination {a}u + {b}v = {combo}")
plt.show()

# %% [markdown]
# **What to notice.** With the starting values the path ends at `(-7, 7)`, the lesson's hand result. The dotted grey arrows are the unscaled `u` and `v`. Try `a = 1, b = 1` (plain addition), `b = 0` (pure scaling), `a = 0.5, b = 0.5` (the midpoint of the two tips).

# %% [markdown]
# The lesson's picture of scaling.
#
# **Say it aloud:** "negative one times v has the same length as v and the opposite direction."
#
# **Predict first:** which scalar leaves only a dot?

# %%
show("021_scaling.png")

# %% [markdown]
# **What to notice.** Zero. A scalar stretches, shrinks or reverses an arrow along its own line and never turns it onto another line.

# %% [markdown]
# ## Step 5: weighted averages and points of a segment
#
# The cell computes `R(t) = (1 − t)P + tQ` exactly, with fractions, for a list of `t` values, in both forms.
#
# **Say it aloud:** "R of t equals one minus t times P, plus t times Q": a weighted average whose weights sum to one.
#
# **Predict first:** for which `t` in the list is the point outside the segment? What are the weights there?

# %%
P = (1, 4)                                                       # <- edit me
Q = (5, 2)                                                       # <- edit me
ts = [Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(2)]   # <- edit me

for t in ts:
    first_form = tuple((1 - t) * P[k] + t * Q[k] for k in range(2))
    second_form = tuple(P[k] + t * (Q[k] - P[k]) for k in range(2))
    print("t =", t, " weights", 1 - t, "and", t, " point (" + ", ".join(str(x) for x in first_form) + ")",
          " forms agree:", first_form == second_form, " on segment:", P == Q or 0 <= t <= 1)

# %% [markdown]
# **What to notice.** The two forms always agree. For distinct P and Q, a point is on their segment exactly when both weights are nonnegative, which is `0 ≤ t ≤ 1`. If you set `Q = P`, every t gives P, including `t = 2`, where the weight on P is `-1`. The code checks `P == Q` as well as the interval so that this case is reported correctly.

# %% [markdown]
# The lesson's picture of the segment and the line.
#
# **Say it aloud:** "t between zero and one, endpoints included."
#
# **Predict first:** which marker shape shows the points outside the segment?

# %%
show("021_segment.png")

# %% [markdown]
# **What to notice.** Squares mark `t = −1` and `t = 2`, beyond the endpoints.

# %% [markdown]
# ## Step 6: shapes, and the first NumPy arrays
#
# The cell builds one-axis arrays, adds and scales them, then arranges the same numbers as a column, as a row, and builds a table.
#
# **Say it aloud:** shape `(4, 3)` is "four by three": four rows, three columns. Shape `(3,)` is "one axis of length three".
#
# **Predict first:** the shape printed on each line, and the value of `X[2, 1]`.

# %%
v = np.array([2, -1, 3])        # <- edit me
w = np.array([-4, 2, 1])        # <- edit me
print("v", v, "shape", v.shape, "ndim", v.ndim, "size", v.size)
print("v + w =", v + w, "  3 * v =", 3 * v, "  2*v - 3*w =", 2 * v - 3 * w)

column = v.reshape(len(v), 1)
row = v.reshape(1, len(v))
print("column shape", column.shape, " row shape", row.shape)

X = np.array([[1.8, 12, 0], [1.6, 9, 1], [1.7, 15, 0], [1.9, 11, 1]])   # <- edit me
print("X shape", X.shape, " entries", X.size, " X[2, 1] =", X[2, 1], " X.T shape", X.T.shape)

# %% [markdown]
# **What to notice.** For arrays, `+` adds matching entries and `*` scales, which is the lesson's arithmetic. For tuples the same symbols join and repeat. The shape is a value you can print after every step.

# %% [markdown]
# The lesson's picture of the four shapes.
#
# **Say it aloud:** "three comma" for `(3,)`, "three by one" for `(3, 1)`, "one by three" for `(1, 3)`.
#
# **Predict first:** how many axes does each of the four grids have?

# %%
show("021_shapes.png")

# %% [markdown]
# **What to notice.** One, two, two, two. The first three grids hold the same numbers in different shapes.

# %% [markdown]
# ## Step 7: the broadcasting trap
#
# The cell adds a one-axis array to a column. The shapes are not equal, so this is not the lesson's vector addition, but NumPy returns an answer.
#
# **Say it aloud:** "shapes three and three-by-one broadcast to three-by-three."
#
# **Predict first:** the shape of the result and the number of entries in it.

# %%
v = np.array([2, -1, 3])                    # <- edit me
column = np.array([[10], [20], [30]])       # <- edit me
result = v + column
print("shapes", v.shape, "+", column.shape, "->", result.shape)
print(result)
print("made equal on purpose:", v + column.reshape(3))

try:
    np.zeros((4, 3)) + np.array([1.0, 2.0, 3.0, 4.0])
except ValueError as e:
    print(type(e).__name__ + ":", e)

# %% [markdown]
# **What to notice.** Nine numbers, no error. Entry `[i, j]` of the result is `column[i] + v[j]`: every pairing. The last line shows the case NumPy refuses, and its message names both shapes.

# %% [markdown]
# ## Step 8: the calculator experiment, with the zero vector
#
# The lesson's nine-line program, then the experiment it asks for.
#
# **Say it aloud:** for tuples, `v + w` is "v joined with w".
#
# **Predict first:** all four printed lines of the original program, then the result after `w` becomes the zero vector.

# %%
v = (2, -1, 3)      # <- edit me
w = (-4, 2, 1)      # <- edit me
assert len(v) == len(w), "lengths differ"
added = tuple(v[k] + w[k] for k in range(len(v)))
scaled = tuple(3 * value for value in v)
print(added)
print(scaled)
print(len(added))
print(v + w)

w = (0,) * len(v)
added = tuple(v[k] + w[k] for k in range(len(v)))
print("with the zero vector:", added, added == v)

# %% [markdown]
# **What to notice.** The last line of the original program has `len(v) + len(w)` entries, because tuple `+` joins. Adding the zero vector returns `v`. Here `(0,) * len(v)` uses tuple repetition on purpose, to build a tuple of zeros. Python with `-O` removes assertions. For outside input, use an explicit `if` and `raise ValueError` check, as `add` does in Step 3.

# %% [markdown]
# ## Step 9: the investigation, with your own numbers
#
# The lesson asked whether `(u + v) + w == u + (v + w)` survives in floating-point numbers. This cell repeats it with an editable seed, trial count and way of making the numbers.
#
# **Say it aloud:** "a float is a binary fraction with 53 binary digits; most decimals are stored rounded."
#
# **Predict first:** which arms show zero differing triples?

# %%
import random

seed = 0            # <- edit me
trials = 10000      # <- edit me
tenth_range = 10    # <- edit me: tenths are randint(-tenth_range, tenth_range) / 10


def count_failures(make_number, trials):
    failures = 0
    for _ in range(trials):
        u = tuple(make_number() for _ in range(3))
        v = tuple(make_number() for _ in range(3))
        w = tuple(make_number() for _ in range(3))
        if add(add(u, v), w) != add(u, add(v, w)):
            failures += 1
    return failures


rng = random.Random(seed)
results = {
    "whole numbers": count_failures(lambda: rng.randint(-1000, 1000), trials),
    "uniform(-1, 1)": count_failures(lambda: rng.uniform(-1.0, 1.0), trials),
    "tenths": count_failures(lambda: rng.randint(-tenth_range, tenth_range) / 10, trials),
}
for name, failures in results.items():
    print(name, ":", failures, "of", trials, "triples differ")

fig, ax = plt.subplots(figsize=(6.5, 3.6))
bars = ax.bar(list(results), [100 * f / trials for f in results.values()],
              color=["#0072B2", "#009E73", "#D55E00"], hatch="//", edgecolor="black")
for bar, f in zip(bars, results.values()):
    ax.annotate(str(f), (bar.get_x() + bar.get_width() / 2, bar.get_height()), ha="center", va="bottom")
ax.set_ylabel("triples where the two\ngroupings differ (%)")
ax.set_xlabel("how the components were generated")
ax.set_ylim(0, 100)
ax.set_title("Associativity of addition: exact for integers, not for all floats")
plt.show()

# %% [markdown]
# **What to notice.** With the starting values: 0, 0 and 6934 of 10000. Integers are exact. The `uniform` floats all sit on one fine binary grid (whole multiples of `2**-52`), so every sum of two of them is stored exactly. The boundary is `2**53 · 2**-52 = 2`: integers smaller in magnitude than `2**53` fit in 53 binary digits, and the endpoint is an exact power of two. Between magnitudes 2 and 4, adjacent floats are two grid steps apart, `2 · 2**-52 = 2**-51`; every other grid point needs rounding. The sum of all three sometimes has magnitude greater than 2 and needs rounding, but both groupings round the same exact number, so they agree (the lesson's snippet 021-15 measures this). A tenth such as `0.1` is not on that grid, so a sum of two tenths can already need rounding, and the two groupings then round different intermediate numbers. A test on random inputs can pass because of how the inputs were made. Zero failures in a sample do not establish associativity for all floats; one disagreement disproves that general law.

# %% [markdown]
# ## Try it 1
#
# For `u = (1, −3, 2)` and `v = (4, 1, −2)` (the lesson's exercise 1), compute `u + v`, `u − v` and `2u` on paper. Then check with the functions `add` and `scale`.
#
# **Say it aloud:** "u minus v is u plus negative one times v."
#
# **Predict first:** all three vectors.

# %%
u = (1, -3, 2)
v = (4, 1, -2)
print("u + v =", add(u, v))
print("u - v =", add(u, scale(-1, v)))
print("2u    =", scale(2, u))

# %% [markdown]
# **Worked answer.** `u + v = (1+4, −3+1, 2−2) = (5, −2, 0)`. `u − v = (1−4, −3−1, 2+2) = (−3, −4, 4)`. `2u = (2, −6, 4)`. The cell prints the same three vectors.

# %% [markdown]
# ## Try it 2
#
# Find the point three quarters of the way from `(0, 2)` to `(8, 6)`, and the point for `t = 3/2`. Is the second one on the segment?
#
# **Say it aloud:** "start at P and travel the fraction t of the displacement from P to Q."
#
# **Predict first:** both points, as fractions.

# %%
P = (0, 2)
Q = (8, 6)
for t in (Fraction(3, 4), Fraction(3, 2)):
    point = tuple(P[k] + t * (Q[k] - P[k]) for k in range(2))
    print("t =", t, " point (" + ", ".join(str(x) for x in point) + ")", " on segment:", 0 <= t <= 1)

# %% [markdown]
# **Worked answer.** The displacement is `Q − P = (8, 4)`. For `t = 3/4`: `(0, 2) + (3/4)(8, 4) = (0 + 6, 2 + 3) = (6, 5)`. For `t = 3/2`: `(0, 2) + (3/2)(8, 4) = (12, 8)`, beyond `Q`, so it is not on the segment.

# %% [markdown]
# ## Try it 3
#
# A table has six examples and four features per example (the lesson's exercise 6). Build an array of that shape filled with the numbers 0, 1, 2, ... and read the fourth feature of the second example.
#
# **Say it aloud:** "six by four; row index one, column index three."
#
# **Predict first:** the shape, the number of entries, and the value read.

# %%
table = np.arange(24).reshape(6, 4)
print("shape", table.shape, " entries", table.size)
print("second example:", table[1])
print("its fourth feature:", table[1, 3])

# %% [markdown]
# **Worked answer.** Shape `(6, 4)`, `6·4 = 24` entries. The second example has row index 1 and holds the numbers 4, 5, 6, 7. Its fourth feature has column index 3 and is 7 (`1·4 + 3 = 7`).

# %% [markdown]
# ## Try it 4
#
# Predict the shape of each sum, or say that NumPy raises an error: `(3,) + (3,)`, `(2, 3) + (3,)`, `(2, 3) + (2,)`, `(2, 1) + (1, 3)`. Which of these are the lesson's vector addition?
#
# **Say it aloud:** "compare shapes from the last axis; equal, or one of them is one."
#
# **Predict first:** four answers.

# %%
pairs = [((3,), (3,)), ((2, 3), (3,)), ((2, 3), (2,)), ((2, 1), (1, 3))]
for shape_a, shape_b in pairs:
    try:
        out = (np.zeros(shape_a) + np.zeros(shape_b)).shape
        print(shape_a, "+", shape_b, "->", out)
    except ValueError as e:
        print(shape_a, "+", shape_b, "-> ValueError:", e)

# %% [markdown]
# **Worked answer.** `(3,) + (3,)` gives `(3,)`: equal shapes, the lesson's addition. `(2, 3) + (3,)`: last axes 3 and 3 match, and the missing axis is treated as length 1, so the result is `(2, 3)`: the vector is added to each row (broadcasting, not the lesson's addition of two vectors). `(2, 3) + (2,)`: last axes 3 and 2 differ and neither is 1, so `ValueError`. `(2, 1) + (1, 3)`: each has an axis of length 1 that is stretched, result `(2, 3)`.

# %% [markdown]
# ## Try it 5
#
# The toy model of the lesson's Problem 6: embedding `e = (1, 0, 2, −1)`, `d_model = 4`, position vector `p = (0, 1, 0, 1)`, sublayer output `s = (0.5, −1, 0, 2)`. Compute `√d_model · e + p + s` with NumPy and confirm the shape never changes.
#
# **Say it aloud:** "two e plus p plus s: a linear combination with scalars two, one, one."
#
# **Predict first:** the final vector.

# %%
e = np.array([1.0, 0.0, 2.0, -1.0])
p = np.array([0.0, 1.0, 0.0, 1.0])
s = np.array([0.5, -1.0, 0.0, 2.0])
d_model = e.shape[0]
x = np.sqrt(d_model) * e
print("scaled embedding  :", x, x.shape)
x = x + p
print("plus position     :", x, x.shape)
x = x + s
print("plus sublayer out :", x, x.shape)

# %% [markdown]
# **Worked answer.** `√4 = 2`, so the scaled embedding is `(2, 0, 4, −2)`. Adding `p` gives `(2, 1, 4, −1)`. Adding `s` gives `(2.5, 0, 4, 1)`. Every intermediate has shape `(4,)`: addition needs equal shapes, which is why these added vectors share `d_model`. An internal layer may use another width such as `d_ff`.

# %% [markdown]
# ## Clean up
#
# The cell deletes the temporary folder that held the figure files.
#
# **Say it aloud:** "remove the tree at figure folder."
#
# **Predict first:** what does the cell print after the folder is gone?

# %%
shutil.rmtree(figure_folder)
print("temporary folder removed:", not figure_folder.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote remains on disk.
