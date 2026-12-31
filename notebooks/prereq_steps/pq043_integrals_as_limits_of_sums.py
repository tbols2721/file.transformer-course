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
# # Prereq 043 workbench: integrals as limits of sums
#
# Companion to [lesson 043](../../prereq/lessons/05_calculus/043_integrals_as_limits_of_sums.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the partition and the tagging rule, the labels of the scored examples, the number of pieces, the new partition point, the tolerance, the function whose error is plotted, the width around the jump, the spike, the seed and the number of random samples. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f043.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "from fractions import Fraction as F" makes the exact fraction type available under the short name `F`.
#
# **Predict first:** the cell prints the names of the figure functions it found. The lesson shows twelve figures. How many drawing functions do you expect?

# %%
import importlib.util
import math
import random
import shutil
import tempfile
from fractions import Fraction as F
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f043.py"
spec = importlib.util.spec_from_file_location("f043", script)
f043 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f043)

TMP = Path(tempfile.mkdtemp(prefix="pq043_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print([name for name, _ in f043.FIGURES])

# %% [markdown]
# **What to notice.** Twelve file names, one per figure. `show(f043._lower_upper, counts=(4, 8))` draws one of them with the settings you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: a partition, its widths, its mesh and a tagged sum
#
# The cell takes a list of partition points of the time interval from 0 to 4 minutes, computes each width and the mesh, then adds rate × width with the tagging rule you choose. The rate is `2 + t` litres per minute.
#
# **Say it aloud:** "the tagged sum is the sum over the pieces of f of the tag times the width of the piece."
#
# **Predict first:** with left tags, is the sum below or above 16 litres (the area of the trapezium under the line)? Why?

# %%
points = [F(0), F(1), F(3, 2), F(3), F(4)]   # <- edit me: any increasing list from 0 to 4
rule = "left"                                # <- edit me: "left", "right" or "middle"


def rate(t):
    return 2 + t


widths = [points[i] - points[i - 1] for i in range(1, len(points))]
print("widths:", [str(w) for w in widths], " sum:", sum(widths), " mesh:", max(widths))
total = F(0)
for i in range(1, len(points)):
    lo, hi = points[i - 1], points[i]
    tag = {"left": lo, "right": hi, "middle": (lo + hi) / 2}[rule]
    total += rate(tag) * (hi - lo)
    print(f"piece {i}: tag {tag}, rate {rate(tag)}, width {hi - lo}, product {rate(tag) * (hi - lo)}")
print(f"tagged sum with {rule} tags: {total} litres = {float(total)}")
show(f043._partition_tags, points=[float(p) for p in points], rule=rule)

# %% [markdown]
# **What to notice.** The widths add to 4, the length of the interval, and the mesh is the widest piece, `3/2`. With left tags the sum is `55/4 = 13.75` litres, below 16, because the rate increases and the left end of each piece has the smallest rate. In the picture the missed amount is the white triangles above the rectangles. Change `rule` to `"middle"`: the sum becomes exactly 16, because for a straight line the excess on the right half of each piece cancels the shortfall on the left half.

# %% [markdown]
# ## Step 2: the two classic mistakes
#
# The cell builds a partition with 1001 pieces whose mesh is still `1/2`, and then adds rates without widths.
#
# **Say it aloud:** "the number of pieces does not determine the mesh."
#
# **Predict first:** what is the unit of a sum of rates in litres per minute? Can it be an amount of water?

# %%
tiny = [F(k, 2000) for k in range(1001)]
big = tiny + [F(1)]
big_widths = [big[i] - big[i - 1] for i in range(1, len(big))]
print("pieces:", len(big_widths), " smallest width:", min(big_widths), " mesh:", max(big_widths))

rates = [F(3), F(3), F(5), F(4)]             # <- edit me
minutes = [F(1), F(1, 2), F(3, 2), F(1)]     # <- edit me: one width per rate
print("sum of rates alone:", sum(rates), "litres per minute")
print("sum of rate times width:", sum(r * w for r, w in zip(rates, minutes)), "litres")

# %% [markdown]
# **What to notice.** 1001 pieces, and half of the interval is still one piece. Always print the mesh. The sum of rates, 15, has the unit litres per minute and is not an amount; multiplying each rate by its own width gives 16 litres.

# %% [markdown]
# ## Step 3: the area under a ROC curve is a trapezoid sum
#
# The examples have distinct scores sorted from highest to lowest; `labels` says which are truly positive (1) or negative (0). The cell lowers the threshold past one example at a time, records the point (false positive rate, true positive rate), and adds the trapezoids between successive points. Then it counts correctly ordered positive–negative pairs. Tied scores would have to cross together; lesson Problem 6 explains the straight segments used to interpolate between those threshold points.
#
# **Say it aloud:** "the area under the ROC curve is the share of positive–negative pairs that the model ranks in the right order."
#
# **Predict first:** for labels `1, 1, 0, 1, 0, 1, 0, 0`, how many of the 16 positive–negative pairs have the positive ranked higher?

# %%
labels = [1, 1, 0, 1, 0, 1, 0, 0]            # <- edit me: keep at least one 1 and one 0
n_pos, n_neg = sum(labels), len(labels) - sum(labels)
fpr, tpr = [F(0)], [F(0)]
tp = fp = 0
for label in labels:
    tp += label
    fp += 1 - label
    fpr.append(F(fp, n_neg))
    tpr.append(F(tp, n_pos))
area = sum((tpr[i - 1] + tpr[i]) / 2 * (fpr[i] - fpr[i - 1]) for i in range(1, len(fpr)))
wins = sum(1 for i, a in enumerate(labels) for j, b in enumerate(labels) if a == 1 and b == 0 and i < j)
print("ROC points:", [(str(x), str(y)) for x, y in zip(fpr, tpr)])
print("area by trapezoids:", area)
print("pairs ranked correctly:", wins, "of", n_pos * n_neg, "=", F(wins, n_pos * n_neg))
show(f043._roc_trapezoids, labels=tuple(labels))

# %% [markdown]
# **What to notice.** Both routes give `13/16`. Each negative adds one column of width `1/4` whose height is the share of positives ranked above it. Try `labels = [1, 1, 1, 1, 0, 0, 0, 0]` (a perfect ranking, area 1) and `[0, 0, 0, 0, 1, 1, 1, 1]` (every pair wrong, area 0).

# %% [markdown]
# ## Step 4: lower sum, upper sum and a tagged sum between them
#
# For `x²` on `[0, 1]` with `n` equal pieces the cell prints the greatest lower bound `m`, the least upper bound `M` and the midpoint value on every piece, then the three sums.
#
# **Say it aloud:** "L of f and P is the sum of m i times delta x i; U of f and P is the sum of capital M i times delta x i."
#
# **Predict first:** for `n = 4`, the gap `U − L` is which fraction?

# %%
n = 4                                        # <- edit me


def f(x):
    return x * x


lower = upper = tagged = F(0)
for i in range(1, n + 1):
    left, right = F(i - 1, n), F(i, n)
    width = right - left
    m_i, M_i = f(left), f(right)             # valid because x*x increases on [0, 1]
    tag = (left + right) / 2
    lower += m_i * width
    upper += M_i * width
    tagged += f(tag) * width
    if n <= 8:
        print(f"piece {i}: [{left}, {right}]  m={m_i}  f(tag)={f(tag)}  M={M_i}")
print("L =", lower, " midpoint sum =", tagged, " U =", upper, " gap =", upper - lower)
print("L <= midpoint sum <= U:", lower <= tagged <= upper)

# %% [markdown]
# **What to notice.** `L = 7/32`, `U = 15/32`, gap `1/4`, and the midpoint sum `21/64` lies between. Set `n = 8`, then `n = 16`: the gap is `1/8`, then `1/16`.

# %% [markdown]
# ## Step 5: the rectangles for several numbers of pieces
#
# The cell draws the lesson's main figure for the numbers of pieces you list.
#
# **Say it aloud:** "the striped rectangles are the lower sum; the dotted blocks on top are what the upper sum adds."
#
# **Predict first:** if you add `32` to the list, what will its gap be?

# %%
counts = (4, 8, 16)                          # <- edit me: one to four numbers of pieces
show(f043._lower_upper, counts=counts)

# %% [markdown]
# **What to notice.** The dotted area is the gap, and it halves each time the number of pieces doubles. The curve's integral is inside every pair of bounds.

# %% [markdown]
# ## Step 6: refinement
#
# Start from the partition `(0, 1/2, 1)` and add one point inside `[1/2, 1]`. The cell computes the lower and upper sums before and after.
#
# **Say it aloud:** "refining a partition cannot lower the lower sum and cannot raise the upper sum."
#
# **Predict first:** with the new point `3/4`, by how much does `L` rise?

# %%
new_point = F(3, 4)                          # <- edit me: a fraction strictly between 1/2 and 1


def lower_upper(points):
    lo_sum = hi_sum = F(0)
    for i in range(1, len(points)):
        a, b = points[i - 1], points[i]
        lo_sum += f(a) * (b - a)
        hi_sum += f(b) * (b - a)
    return lo_sum, hi_sum


before = lower_upper([F(0), F(1, 2), F(1)])
after = lower_upper([F(0), F(1, 2), new_point, F(1)])
print("before: L =", before[0], " U =", before[1], " gap =", before[1] - before[0])
print("after : L =", after[0], " U =", after[1], " gap =", after[1] - after[0])
print("L rose by", after[0] - before[0], "  U fell by", before[1] - after[1])
show(f043._refinement, new_point=float(new_point))

# %% [markdown]
# **What to notice.** `L` rose by `5/64` and `U` fell by `7/64`. In the picture each change is one cross-hatched rectangle. Move the new point: both changes stay positive wherever you put it.

# %% [markdown]
# ## Step 7: the ε test, and a function that fails it
#
# For `x²` the gap with `n` equal pieces is `1/n`; the cell finds an `n` that makes it smaller than your tolerance. Then it evaluates the Dirichlet function (1 on rational numbers, 0 on irrational ones) at rational tags and at irrational tags. A number is stored as a pair `(a, b)` meaning `a + b√2`.
#
# **Say it aloud:** "for every positive epsilon there is a partition with U minus L less than epsilon."
#
# **Predict first:** what are the two tagged sums of the Dirichlet function?

# %%
eps = F(1, 100)                              # <- edit me
n_needed = int(1 / eps) + 1
print(f"eps = {eps}: n = {n_needed} gives gap {F(1, n_needed)} < eps: {F(1, n_needed) < eps}")


def dirichlet(number):
    a, b = number
    return 1 if b == 0 else 0


n = 8                                        # <- edit me
rational_sum = sum(dirichlet((F(k, n), F(0))) * F(1, n) for k in range(n))
irrational_sum = sum(dirichlet((F(k, n), F(1, 2 * n))) * F(1, n) for k in range(n))
print("Dirichlet function, rational tags:", rational_sum, "  irrational tags:", irrational_sum)

# %% [markdown]
# **What to notice.** `n = 101` works for `ε = 1/100` (with `n = 100` the gap would equal ε, not be less). The Dirichlet sums are 1 and 0 for every `n`: its lower sums are all 0 and its upper sums are all 1, so the bounds never meet.

# %% [markdown]
# ## Step 8: the continuity proof with numbers, and the oscillation boxes
#
# The cell follows the proof for `x²` on `[0, 1]`: from ε it sets η, then δ, then the number of pieces, and checks the largest oscillation and the gap. Then it draws boxes for `f(x) = 0.5 + 0.35 sin(7x) + 0.1x`. Each box uses the smallest and largest of 400 samples per piece, so its height approximates the oscillation; its edges are not certified bounds.
#
# **Say it aloud:** "uniform continuity gives one delta that works at every point of the interval at once."
#
# **Predict first:** for `ε = 1/10`, the proof's η is which fraction?

# %%
eps = F(1, 10)                               # <- edit me
eta = eps / 2
delta = eta / 2
n = int(1 / delta) + 1
mesh = F(1, n)
oscillations = [f(F(i, n)) - f(F(i - 1, n)) for i in range(1, n + 1)]
gap = sum(o * mesh for o in oscillations)
print(f"eta = {eta}, delta = {delta}, n = {n}")
print(f"largest oscillation {max(oscillations)} <= eta: {max(oscillations) <= eta}")
print(f"U - L = {gap} <= eps/2: {gap <= eps / 2}")
show(f043._oscillation_boxes, counts=(5, 20))   # <- edit me: two numbers of pieces

# %% [markdown]
# **What to notice.** `η = 1/20`, `δ = 1/40`, `n = 41`; the largest oscillation `81/1681` is below η and the gap `1/41` is below `ε/2`. These are exact checks for `x²`. The picture illustrates the wavy function with sampled extrema: the boxes shrink between these two panels, and their total area approximates `U − L`. The lesson's proof establishes convergence of the true bounds.

# %% [markdown]
# ## Step 9: `L_n` and `U_n` exactly, against the closed formulas
#
# The cell computes the lower and upper sums of `x²` on `[0, 1]` with `n` equal pieces for each `n` in your list and compares them with `1/3 ∓ 1/(2n) + 1/(6n²)`.
#
# **Say it aloud:** "L sub n equals one third minus one over two n plus one over six n squared."
#
# **Predict first:** for `n = 16`, is `L_n` above or below 0.3?

# %%
for n in (4, 8, 16):                         # <- edit me
    width = F(1, n)
    lower = sum(F(k, n) ** 2 * width for k in range(n))
    upper = sum(F(k, n) ** 2 * width for k in range(1, n + 1))
    agree = (lower == F(1, 3) - F(1, 2 * n) + F(1, 6 * n * n)
             and upper == F(1, 3) + F(1, 2 * n) + F(1, 6 * n * n))
    print(f"n={n:3d}  L={lower} ({float(lower):.6f})  U={upper} ({float(upper):.6f})  gap={upper - lower}  formulas agree: {agree}")
show(f043._gap_column, n=8)                  # <- edit me: the number of pieces in the stacking picture

# %% [markdown]
# **What to notice.** `L₁₆ = 155/512 ≈ 0.3027`, above 0.3 and below `1/3`. The formulas agree for every `n` you try. The second picture shows why the gap is `1/n`: the gap pieces stack into one column of width `1/n` and height `f(1) − f(0) = 1`.

# %% [markdown]
# ## Step 10: the same sum with floats and NumPy, for large n
#
# The cell computes `L_n` with NumPy for large `n` and prints the distance to `1/3`.
#
# **Say it aloud:** "every finite exact lower sum in this example is below one third; the limit follows from the formula, not from a finite table."
#
# **Predict first:** how many correct digits does one more factor of ten in `n` buy?

# %%
for n in (10, 1000, 100000, 10000000):       # <- edit me
    x = np.arange(n) / n
    lower = np.sum(x ** 2) / n
    print(f"n={n:>8}: L={lower:.10f}   1/3 - L={1 / 3 - lower:.3e}   1/(2n)={1 / (2 * n):.3e}")

# %% [markdown]
# **What to notice.** In this table the distance to `1/3` is close to `1/(2n)`: about one more digit per factor of ten. Ten million pieces still leave an error of about `5 × 10⁻⁸`. In exact arithmetic `1/3 − L_n = (3n − 1)/(6n²) > 0` for every integer `n ≥ 1`. Other finite sums can equal their integrals: for the constant function 3 on `[0, 1]`, every tagged sum is `3Σ Δx_i = 3`.

# %% [markdown]
# ## Step 11: a plot you can change — error against the number of pieces
#
# The cell computes the error of the left, midpoint and trapezoid rules for a function you choose on `[0, 1]`, prints the slope between the last two rows, and draws the errors on log–log axes.
#
# **Say it aloud:** "on log–log axes an error of the form C over n to the p is a straight line of slope minus p."
#
# **Predict first:** for the default function `g(x) = x²`, which rule approaches slope −1, and which two have slope −2?

# %%
def g(x):
    return x ** 2                            # <- edit me: for example x ** 3


exact = F(1, 3)                              # <- edit me: the exact integral of g on [0, 1] (1/4 for x ** 3; lesson 044 proves it)
counts = [1, 2, 4, 8, 16, 32, 64, 128]       # <- edit me

errors = {"left": [], "midpoint": [], "trapezoid": []}
for n in counts:
    w = F(1, n)
    errors["left"].append(abs(sum(g(k * w) * w for k in range(n)) - exact))
    errors["midpoint"].append(abs(sum(g((k + F(1, 2)) * w) * w for k in range(n)) - exact))
    errors["trapezoid"].append(abs(sum((g(k * w) + g((k + 1) * w)) / 2 * w for k in range(n)) - exact))
for name, values in errors.items():
    slope = math.log2(float(values[-1] / values[-2]))
    print(f"{name:>9}: error at n={counts[-1]} is {float(values[-1]):.3e}; slope between the last two rows {slope:+.3f}")

fig, ax = plt.subplots(figsize=(7.5, 4.8))
for (name, values), marker, line in zip(errors.items(), "os^", ("-", "--", ":")):
    ax.loglog(counts, [float(v) for v in values], marker=marker, linestyle=line, linewidth=2, label=name)
ax.set_xlabel("number of equal pieces n (logarithmic axis)")
ax.set_ylabel("|sum − exact| (logarithmic axis)")
ax.set_title("Error of three rules against the number of pieces")
ax.grid(True, which="major", alpha=0.35)
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** For `x²`, the left rule's slope approaches −1. Midpoint and trapezoid have slope −2, with the trapezoid error twice the midpoint error. The order is the negative of the limiting slope on these axes. For `x³` with `exact = F(1, 4)`, the left-rule slope again approaches −1 and the other slopes remain −2. The rate depends on both the rule and the function: the lesson's jump example has midpoint error `1/(3n)` along powers of two, while a straight line has zero midpoint and trapezoid error. Lesson 044 derives error bounds with explicit derivative assumptions.

# %% [markdown]
# ## Step 12: signed accumulation
#
# The cell computes exact midpoint sums of `x` and of `|x|` on `[−1, 1]` and checks linearity.
#
# **Say it aloud:** "the integral of x from minus one to one is zero; the integral of the absolute value of x is one."
#
# **Predict first:** what is the midpoint sum of `x` on `[−1, 1]` for any even number of pieces?

# %%
def midpoint_sum(func, a, b, n):
    width = (b - a) / n
    return sum(func(a + (k + F(1, 2)) * width) * width for k in range(n))


n = 100                                      # <- edit me: an even number
print("x on [-1, 1]:", midpoint_sum(lambda x: x, F(-1), F(1), n))
print("|x| on [-1, 1]:", midpoint_sum(abs, F(-1), F(1), n))
combined = midpoint_sum(lambda x: 3 * x - 2 * x * x, F(0), F(1), n)
separate = 3 * midpoint_sum(lambda x: x, F(0), F(1), n) - 2 * midpoint_sum(lambda x: x * x, F(0), F(1), n)
print("linearity holds for the sums:", combined == separate)
show(f043._signed_area)

# %% [markdown]
# **What to notice.** 0 and 1. The negative triangle cancels the positive one in the signed sum; the absolute value stops the cancellation. Linearity is an identity of the finite sums themselves.

# %% [markdown]
# ## Step 13: a normalising constant and an expectation
#
# For the weight `q(x) = x` on `[0, 1]` the cell brackets `Z = ∫q`, the integral of the density `p = q/Z = 2x`, and the mean `∫ x p(x) dx` between lower and upper sums.
#
# **Say it aloud:** "the expectation of X is the integral of x times p of x."
#
# **Predict first:** is the mean to the left or to the right of `1/2`?

# %%
n = 1000                                     # <- edit me


def bounds(func, n):
    width = F(1, n)
    return (sum(func(F(k, n)) * width for k in range(n)),
            sum(func(F(k, n)) * width for k in range(1, n + 1)))


for label, func in (("Z = integral of x", lambda x: x), ("integral of p = 2x", lambda x: 2 * x),
                    ("E[X] = integral of x * 2x", lambda x: 2 * x * x)):
    lo, hi = bounds(func, n)
    print(f"{label:>26}: between {float(lo):.5f} and {float(hi):.5f}")
show(f043._density_mean)

# %% [markdown]
# **What to notice.** `Z` is bracketed around `1/2`, the density's integral around 1, and the mean around `2/3`, to the right of the middle because the density is larger near 1. The density reaches the height 2: a density may exceed 1; only its integral is fixed.

# %% [markdown]
# ## Step 14: a jump costs height times width
#
# The step function is 0 below `1/2` and 1 from `1/2` on. The partition is `0 < 1/2 − δ < 1/2 + δ < 1`. You choose δ and the value at the jump point itself.
#
# **Say it aloud:** "the only piece where the bounds differ has width two delta."
#
# **Predict first:** with `δ = 1/100` and the value 7 at the jump, what is `U − L`?

# %%
delta = F(1, 100)                            # <- edit me: keep 0 < delta < 1/2, or the points are not a partition
value_at_jump = 7                            # <- edit me

pts = [F(0), F(1, 2) - delta, F(1, 2) + delta, F(1)]
lower = upper = F(0)
for i in range(1, 4):
    lo, hi = pts[i - 1], pts[i]
    values = {0} if hi < F(1, 2) else {1} if lo > F(1, 2) else {0, 1, value_at_jump}
    lower += min(values) * (hi - lo)
    upper += max(values) * (hi - lo)
print(f"L = {lower}, U = {upper}, U - L = {upper - lower}")
show(f043._step_jump, delta=0.1)             # <- edit me: the half-width drawn in the picture (between 0.02 and 0.3)

# %% [markdown]
# **What to notice.** `U − L = 14δ = 7/50`. The value at one point changes the height of one narrow rectangle; as δ shrinks, both bounds close in on `1/2` whatever that value is.

# %% [markdown]
# ## Step 15: a spike narrower than the mesh
#
# The function is a triangle of height 1 and base `2 × half_width` centred at `centre`, zero elsewhere; its integral is `half_width`. The cell applies the midpoint rule.
#
# **Say it aloud:** "compare the mesh with the narrowest feature, not the number of pieces with a large number."
#
# **Predict first:** with 100 pieces and a spike 0.002 wide at 0.3003, how many sample points land on the spike?

# %%
centre, half_width = 0.3003, 0.001           # <- edit me
for n in (10, 100, 1000, 10000):             # <- edit me
    xs = (np.arange(n) + 0.5) / n
    heights = np.maximum(0.0, 1.0 - np.abs(xs - centre) / half_width)
    print(f"n={n:>6}  mesh={1 / n:.5f}  samples on the spike: {int((heights > 0).sum()):>3}  midpoint sum={heights.sum() / n:.6f}  exact={half_width}")
show(f043._narrow_spike, n=100, centre=centre, half_width=half_width)

# %% [markdown]
# **What to notice.** With 10 and 100 pieces no sample lands on the spike and the sum is 0: two resolutions agree on a wrong value. Only when the mesh is below the spike's width do the samples see it.

# %% [markdown]
# ## Step 16: Monte Carlo, one run
#
# The cell estimates `∫₀¹ x² dx` by the mean of `u²` at independent uniform random points `u`, and prints the estimate as the number of samples grows. Independence means that learning the other draws does not change the probabilities for the next draw. Copying one uniform draw repeatedly would leave every slot uniform but make the mean always equal to the same `u²`, so the error would not shrink with the number of copies.
#
# **Say it aloud:** "the Monte Carlo estimate is the mean of f at N random points."
#
# **Predict first:** will the error shrink at every row?

# %%
seed = 0                                     # <- edit me
random.seed(seed)
total = 0.0
for i in range(1, 100001):
    u = random.random()
    total += u * u
    if i in (10, 100, 1000, 10000, 100000):
        print(f"N={i:>6}  estimate={total / i:.5f}  error={total / i - 1 / 3:+.5f}")

# %% [markdown]
# **What to notice.** With seed 0 the error at `N = 100` is larger than at `N = 10`. One run wanders. Change the seed and the whole column changes. The law is about the typical error over many runs, measured next.

# %% [markdown]
# ## Step 17: Monte Carlo, the typical error against N
#
# The cell repeats the experiment many times for each `N` and prints the root-mean-square error, then draws the lesson's figure.
#
# **Say it aloud:** "for independent uniform samples of x squared, the RMS error shrinks like one over the square root of N."
#
# **Predict first:** when `N` grows by a factor of 100, by what factor does the RMS error shrink?

# %%
seed, repeats = 0, 400                       # <- edit me
rng = np.random.default_rng(seed)
previous = None
for N in (10, 100, 1000, 10000):
    estimates = (rng.random((repeats, N)) ** 2).mean(axis=1)
    rms = float(np.sqrt(np.mean((estimates - 1 / 3) ** 2)))
    ratio = "-" if previous is None else f"{rms / previous:.3f}"
    print(f"N={N:>6}  RMS error={rms:.5f}  RMS error x sqrt(N)={rms * math.sqrt(N):.4f}  ratio to previous row: {ratio}")
    previous = rms
print("1/sqrt(10) =", round(1 / math.sqrt(10), 3))
show(f043._monte_carlo, seed=seed, repeats=repeats)

# %% [markdown]
# **What to notice.** Each factor of 10 in `N` multiplies the RMS error by about `1/√10 ≈ 0.32` (two decimal places), so a factor of 100 gives a factor of 10: one more decimal digit costs a hundred times more samples under this independent-sampling model. `RMS error × √N` stays near 0.3. In the right panel the Monte Carlo points lie near a line of slope `−1/2`, far above the midpoint rule's line of slope −2 for `x²`.

# %% [markdown]
# ## Try it 1
#
# For `f(x) = 2x + 1` on `[0, 2]` with four equal pieces, compute the lower sum, the upper sum and the trapezoid sum. Write your three numbers first.

# %%
width = F(2, 4)
L4 = sum((2 * (k * width) + 1) * width for k in range(4))
U4 = sum((2 * ((k + 1) * width) + 1) * width for k in range(4))
print("L4 =", L4, " U4 =", U4, " trapezoid =", (L4 + U4) / 2)
assert (L4, U4) == (5, 7)

# %% [markdown]
# **Worked answer.** The function increases, so the lower heights are at the left ends `0, 1/2, 1, 3/2`: `1, 2, 3, 4`; sum 10, times the width `1/2`, gives 5. The upper heights are `2, 3, 4, 5`; sum 14, times `1/2`, gives 7. The trapezoid sum is the mean, 6, which is the exact area `(1 + 5)/2 × 2` of the trapezium under the line.

# %% [markdown]
# ## Try it 2
#
# For `x²` on `[0, 1]` the gap is `U_n − L_n = 1/n`. Find the smallest `n` whose gap is strictly less than `0.001`, and check it with exact sums.

# %%
n = 1001
lower = sum(F(k, n) ** 2 * F(1, n) for k in range(n))
upper = sum(F(k, n) ** 2 * F(1, n) for k in range(1, n + 1))
print("gap at n = 1001:", upper - lower, " < 1/1000:", upper - lower < F(1, 1000))
print("gap at n = 1000 is", F(1, 1000), " < 1/1000:", F(1, 1000) < F(1, 1000))
assert upper - lower == F(1, 1001)

# %% [markdown]
# **Worked answer.** `1/n < 1/1000` means `n > 1000`, so the smallest whole number is 1001. At `n = 1000` the gap equals `0.001`, which is not strictly less.

# %% [markdown]
# ## Try it 3
#
# The line `sum(F(k, n) ** 2 for k in range(n + 1))` was meant to be the left-tag sum of `x²` with `n` pieces. Find the two errors, repair it, and test on `n = 1`, where the answer must be 0.

# %%
def buggy(n):
    return sum(F(k, n) ** 2 for k in range(n + 1))


def repaired(n):
    return sum(F(k, n) ** 2 * F(1, n) for k in range(n))


print("n = 1: buggy", buggy(1), " repaired", repaired(1))
print("n = 4: buggy", buggy(4), " repaired", repaired(4))
assert repaired(1) == 0 and repaired(4) == F(7, 32)

# %% [markdown]
# **Worked answer.** The width `1/n` is missing, and `range(n + 1)` has `n + 1` items (one per partition point) where a sum over pieces needs `n`. For `n = 1` there is one piece, the left tag is 0 and the sum is `0² × 1 = 0`; the buggy line gives `0² + 1² = 1`.

# %% [markdown]
# ## Try it 4
#
# Power readings of `40, 120, 200, 180, 90, 40` watts were taken at `0, 1, 2.5, 3, 5, 6` seconds. Estimate the energy in joules with the trapezoid rule, and the mean power.

# %%
seconds = np.array([0.0, 1.0, 2.5, 3.0, 5.0, 6.0])
watts = np.array([40.0, 120.0, 200.0, 180.0, 90.0, 40.0])
joules = sum((watts[i - 1] + watts[i]) / 2 * (seconds[i] - seconds[i - 1]) for i in range(1, len(seconds)))
print("energy by the loop:", joules, "J;  by np.trapezoid:", np.trapezoid(watts, x=seconds), "J")
print("mean power:", joules / (seconds[-1] - seconds[0]), "W;  plain mean of readings:", round(float(watts.mean()), 2), "W")
assert joules == 750.0

# %% [markdown]
# **Worked answer.** `80×1 + 160×1.5 + 190×0.5 + 135×2 + 65×1 = 750` joules, and `750/6 = 125` watts. The plain mean of the readings, 111.67 W, is wrong as a time average because it ignores the unequal widths: the widths are the weights.

# %% [markdown]
# ## Try it 5
#
# Step 17 measured `RMS error ≈ 0.3/√N` for the Monte Carlo estimate of `∫₀¹ x² dx`. How many samples are needed for an RMS error of about `0.001`? Check by experiment.

# %%
target = 0.001
N = round((0.3 / target) ** 2)
rng = np.random.default_rng(1)
estimates = np.array([(rng.random(N) ** 2).mean() for _ in range(200)])
rms = float(np.sqrt(np.mean((estimates - 1 / 3) ** 2)))
print("samples needed:", N)
print("measured RMS error over 200 runs:", round(rms, 5))
assert 0.0007 < rms < 0.0014

# %% [markdown]
# **Worked answer.** Solve `0.3/√N = 0.001`: `√N = 300`, so `N = 90,000`. The measured RMS error is close to 0.001. Compare the midpoint rule: its error `1/(12n²)` is below 0.001 already at `n = 10` pieces. In one dimension the grid wins; random sampling earns its place when the dimension is large.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/05_calculus/043_integrals_as_limits_of_sums.md) and work its "More practice, fully worked" section on paper.
