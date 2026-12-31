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
# # Prereq 055 workbench: variance, covariance and correlation
#
# Companion to [lesson 055](../../prereq/lessons/06_probability/055_variance_covariance_and_correlation.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the one-variable table, the joint table, the scale and shift, the widths of the dot product, the fan-in and depth, the batch sizes, the shared correlation, and the sample sizes. Change one value, predict the new output, run again.
#
# **Run time:** well under a minute. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f055.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "from fractions import Fraction as F" makes the name `F` available for exact fractions.
#
# **Predict first:** the cell prints the names of the figure functions it found. The lesson shows eight figures; how many names will print?

# %%
import importlib.util
import shutil
import tempfile
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f055.py"
spec = importlib.util.spec_from_file_location("f055", script)
f055 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f055)

TMP = Path(tempfile.mkdtemp(prefix="pq055_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print(sorted(name.strip("_") for name in dir(f055) if name.startswith("_") and not name.startswith("__")))

# %% [markdown]
# **What to notice.** Eight figure functions. `show(f055._variance_squares, values=..., probs=...)` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: variance from a table, by the definition and by the shortcut
#
# The cell computes the mean, then the variance two ways: as the probability-weighted sum of squared deviations, and as `E[X^2] - (E[X])^2`.
#
# **Say it aloud:** "the variance of X is the expected squared deviation of X from its mean; it also equals the mean of the square minus the square of the mean."
#
# **Predict first:** for the values 1, 2, 4 with probabilities 1/4, 1/2, 1/4, compute the mean and the variance on paper. Which value contributes most to the variance?

# %%
values = [F(1), F(2), F(4)]            # <- edit me: the values of X
probs = [F(1, 4), F(1, 2), F(1, 4)]    # <- edit me: nonnegative probabilities, one per value, with total 1
assert len(values) == len(probs), "each value needs one probability"
assert all(p >= 0 for p in probs), "probabilities must be nonnegative"
assert sum(probs) == 1, "the probabilities must add to 1"

mean = sum(x * p for x, p in zip(values, probs))
for x, p in zip(values, probs):
    print(f"value {x}: deviation {x - mean}, squared {(x - mean)**2}, p * squared {p * (x - mean)**2}")
by_definition = sum((x - mean)**2 * p for x, p in zip(values, probs))
second_moment = sum(x**2 * p for x, p in zip(values, probs))
print("mean", mean, "  E[X^2]", second_moment)
print("variance by the definition", by_definition, "  by the shortcut", second_moment - mean**2)
print("standard deviation", float(by_definition) ** 0.5)

# %% [markdown]
# **What to notice.** The two routes give the same exact fraction (`19/16` for the lesson's table). The value farthest from the mean supplies most of the variance, because its deviation is squared.

# %% [markdown]
# ## Step 2: the picture of the same table
#
# The cell draws the lesson's first figure from the `values` and `probs` of Step 1.
#
# **Say it aloud:** "each piece of the bar is a probability times a squared deviation, and the pieces add to the variance."
#
# **Predict first:** which piece of the right-hand bar will be the longest?

# %%
show(f055._variance_squares, values=values, probs=probs)

# %% [markdown]
# **What to notice.** Left: sticks for the probabilities, the dashed mean, an arrow for each deviation. Right: the contributions laid end to end. Change the table in Step 1, run Step 1 and this cell again, and watch which piece dominates.

# %% [markdown]
# ## Step 3: the shortcut can fail in floating point
#
# The cell computes the variance of three large, close numbers with the shortcut and with centred squares, in 64-bit floats.
#
# **Say it aloud:** "subtract the mean first, then square."
#
# **Predict first:** the true variance of `offset`, `offset + 1`, `offset + 2` with equal weights is 2/3 whatever the offset. Will both methods print 0.666...?

# %%
offset = 100000000.0    # <- edit me: try 1000.0, then 1e8, then 1e12
numbers = [offset, offset + 1, offset + 2]
m = len(numbers)
centre = sum(numbers) / m
print("shortcut:", sum(v * v for v in numbers) / m - centre * centre)
print("centred: ", sum((v - centre)**2 for v in numbers) / m)

# %% [markdown]
# **What to notice.** With the offset `1e8` the shortcut prints `2.0`: the squares are about `1e16`, at the limit of what a 64-bit float holds exactly, so the digits that carry the variance are lost before the subtraction. The centred form is right. With a small offset both agree.

# %% [markdown]
# ## Step 4: scale and shift
#
# The cell transforms the table of Step 1 by `a * X + b` and compares the new variance with `a^2 * Var(X)`.
#
# **Say it aloud:** "var of a X plus b equals a squared times var of X; the shift b does nothing."
#
# **Predict first:** with `a = 3`, `b = -4`, what is the ratio of the new variance to the old one? What if `a = -3`?

# %%
a, b = 3, -4    # <- edit me
new_values = [a * x + b for x in values]
new_mean = sum(x * p for x, p in zip(new_values, probs))
new_variance = sum((x - new_mean)**2 * p for x, p in zip(new_values, probs))
print("new values", [str(v) for v in new_values])
print("new mean", new_mean, "  a * mean + b =", a * mean + b)
print("new variance", new_variance, "  a^2 * Var(X) =", a**2 * by_definition, "  ratio", new_variance / by_definition)

# %% [markdown]
# **What to notice.** The ratio is `a^2`: 9 for both 3 and -3, and 1000000 for a change of unit by 1000. The shift appears in the mean and nowhere in the variance.

# %% [markdown]
# ## Step 5: covariance from a joint table, and the variance of a sum
#
# The cell stores a joint table as a dictionary `{(x, y): probability}`, computes the covariance cell by cell, and compares `Var(X + Y)` from the table of the sum with the formula, with and without the covariance term.
#
# **Say it aloud:** "the covariance is the expected product of the two deviations; the variance of a sum is the two variances plus twice the covariance."
#
# **Predict first:** for the lesson's Table B, is the covariance positive or negative? Will leaving out the covariance term make the variance of the sum too small or too large?

# %%
joint = {(0, 1): F(3, 10), (0, 3): F(1, 10),    # <- edit me: keep weights nonnegative and their total at 1
         (1, 1): F(1, 10), (1, 3): F(1, 10),
         (2, 1): F(1, 10), (2, 3): F(3, 10)}
assert all(p >= 0 for p in joint.values()), "probabilities must be nonnegative"
assert sum(joint.values()) == 1, "the probabilities must add to 1"


def expect(g, table):
    return sum(g(x, y) * p for (x, y), p in table.items())


mean_x, mean_y = expect(lambda x, y: x, joint), expect(lambda x, y: y, joint)
var_x = expect(lambda x, y: (x - mean_x)**2, joint)
var_y = expect(lambda x, y: (y - mean_y)**2, joint)
for (x, y), p in joint.items():
    print(f"cell {(x, y)}: p = {p}, product of deviations = {(x - mean_x) * (y - mean_y)}")
cov_xy = expect(lambda x, y: (x - mean_x) * (y - mean_y), joint)
mean_s = expect(lambda x, y: x + y, joint)
var_sum = expect(lambda x, y: (x + y - mean_s)**2, joint)
print("E[X]", mean_x, " E[Y]", mean_y, " Var(X)", var_x, " Var(Y)", var_y, " Cov(X,Y)", cov_xy)
print("Var(X+Y) from the table of the sum:", var_sum)
print("Var(X) + Var(Y) + 2 Cov:           ", var_x + var_y + 2 * cov_xy)
print("Var(X) + Var(Y) only:              ", var_x + var_y)

# %% [markdown]
# **What to notice.** The formula with the covariance term matches the direct calculation (`13/5` for Table B). The formula without it (`9/5`) is wrong unless the covariance is zero. Move probability from the cells `(0, 1)` and `(2, 3)` to `(0, 3)` and `(2, 1)` and the covariance turns negative.

# %% [markdown]
# ## Step 6: the picture of the joint table
#
# The cell draws the joint table with the two mean lines and the sign of the product of deviations in each quadrant.
#
# **Say it aloud:** "cells where both deviations have the same sign add to the covariance; cells where they differ subtract from it."
#
# **Predict first:** which markers will be the large ones, the circles (positive product) or the squares (negative product)?

# %%
show(f055._joint_quadrants, table=joint)

# %% [markdown]
# **What to notice.** The area of each marker is its probability. For the default Table B every nonzero product has magnitude 1, so the total circle area exceeding the total square area indicates positive covariance. After editing the table, compare the probability-weighted signed products; marker areas alone need not determine the sign.

# %% [markdown]
# ## Step 7: Fact S, a sum of n independent terms has variance n times sigma squared
#
# The cell draws random query and key vectors with independent coordinates of mean 0 and variance 1, and measures the variance of their dot product for several widths, before and after dividing by the square root of the width.
#
# **Say it aloud:** "the variance of q dot k equals d k; dividing by root d k brings it back to one."
#
# **Predict first:** for width 64, what variance and what standard deviation do you expect for the dot product?

# %%
widths = [1, 4, 16, 64, 256]    # <- edit me
rng = np.random.default_rng(0)
print("width   var of q.k   std of q.k   var of q.k / sqrt(width)")
for d_k in widths:
    q = rng.standard_normal((20000, d_k))
    k = rng.standard_normal((20000, d_k))
    dots = (q * k).sum(axis=1)
    print(f"{d_k:5d} {dots.var():12.2f} {dots.std():12.2f} {(dots / np.sqrt(d_k)).var():26.3f}")
show(f055._sum_grows, widths=tuple(widths))

# %% [markdown]
# **What to notice.** The variance follows the width; the standard deviation follows its square root; after the division the variance is near 1 for every width. This is the reason for `/ math.sqrt(d_k)` in attention.

# %% [markdown]
# ## Step 8: Fact S in weight initialisation
#
# The cell passes a random signal through several linear layers, once with weights of standard deviation 1 and once with standard deviation `1/sqrt(fan-in)`, and records the variance after each layer.
#
# **Say it aloud:** "each output is a sum of fan-in terms, so unscaled weights multiply the variance by the fan-in at every layer."
#
# **Predict first:** with width 256 and weights of standard deviation 1, by what factor does the variance grow per layer? After 6 layers?

# %%
width, layers = 256, 6    # <- edit me
rng = np.random.default_rng(1)
for label, scale in [("std 1", 1.0), ("std 1/sqrt(fan-in)", 1 / np.sqrt(width))]:
    h = rng.standard_normal((1000, width))
    seen = []
    for _ in range(layers):
        h = h @ (rng.standard_normal((width, width)) * scale)
        seen.append(f"{h.var():.3g}")
    print(f"{label:20s}", seen)
show(f055._depth_signal, width=width, layers=layers)

# %% [markdown]
# **What to notice.** Unscaled: a factor of about `width` per layer, a straight line on the logarithmic axis. Scaled: the variance stays near 1 at every depth.

# %% [markdown]
# ## Step 9: Fact M, a mean of n independent terms has variance sigma squared over n
#
# The cell averages `n` die rolls, 20000 times for each `n`, and compares the variance of the mean with `(35/12)/n`. It also averages one roll copied `n` times.
#
# **Say it aloud:** "the variance of the mean is sigma squared over n; the standard deviation falls like one over root n."
#
# **Predict first:** from n = 4 to n = 16, by what factor does the standard deviation of the mean change? What happens for copies?

# %%
sizes = [1, 4, 16, 64]    # <- edit me
rng = np.random.default_rng(3)
print("    n   var of mean   (35/12)/n   std of mean   var of mean of copies")
for n in sizes:
    rolls = rng.integers(1, 7, size=(20000, n))
    means = rolls.mean(axis=1)
    copies = np.repeat(rolls[:, :1], n, axis=1).mean(axis=1)
    print(f"{n:5d} {means.var():13.4f} {35 / 12 / n:11.4f} {means.std():13.4f} {copies.var():23.4f}")
show(f055._mean_shrinks, sizes=tuple(sizes))

# %% [markdown]
# **What to notice.** Independent rolls: the variance follows `(35/12)/n` and the standard deviation halves when `n` is multiplied by 4. Copies: no reduction at all.

# %% [markdown]
# ## Step 10: Fact M in training, minibatch gradient noise
#
# The cell builds a small dataset, computes the per-example gradient of a squared-error loss for the model `prediction = w * x` at `w = 0`, and measures the variance of the minibatch gradient for several batch sizes. Each batch draws examples independently and uniformly with replacement.
#
# **Say it aloud:** "with independent draws, the minibatch gradient is a mean of B per-example gradients, so its variance is the per-example variance over B."
#
# **Predict first:** if the per-example gradients have variance about 76, what is the variance of the minibatch gradient at batch size 16?

# %%
batch_sizes = [1, 4, 16, 64, 256]    # <- edit me
rng = np.random.default_rng(4)
N = 10000
x = rng.standard_normal(N)
y = 3 * x + rng.standard_normal(N)
w = 0.0
per_example = 2 * (w * x - y) * x
print(f"full gradient {per_example.mean():.3f}, per-example variance {per_example.var():.2f}")
print("    B   mean of g_B   var of g_B   sigma^2 / B   std of g_B")
for B in batch_sizes:
    g_B = per_example[rng.integers(0, N, size=(20000, B))].mean(axis=1)
    print(f"{B:5d} {g_B.mean():13.3f} {g_B.var():12.3f} {per_example.var() / B:13.3f} {g_B.std():12.3f}")

# %% [markdown]
# **What to notice.** The mean across the simulated minibatches is close to the full gradient for every batch size. In the independent-draw model the expected minibatch gradient equals the full gradient, and its variance is the per-example variance divided by `B`. At `B = 1` the noise is larger than the gradient itself.

# %% [markdown]
# ## Step 11: correlation, and a plot you can change
#
# The cell builds pairs `y = weight * x + sqrt(1 - weight^2) * noise`, for which the model correlation is `weight`, shows the lesson's six panels, and then plots your own cloud.
#
# **Say it aloud:** "the correlation is the covariance over the product of the two standard deviations; it lies between minus one and one."
#
# **Predict first:** for `weight = 0.8`, will the cloud rise or fall, and will it be a thin or a wide oval?

# %%
weight = 0.8    # <- edit me: any number from -1 to 1
points = 400    # <- edit me
rng = np.random.default_rng(6)
x = rng.standard_normal(points)
y = weight * x + np.sqrt(1 - weight**2) * rng.standard_normal(points)
sample_cov = ((x - x.mean()) * (y - y.mean())).mean()
sample_rho = sample_cov / (x.std() * y.std())
print(f"model correlation {weight}, sample correlation {sample_rho:.3f}, np.corrcoef {np.corrcoef(x, y)[0, 1]:.3f}")
print(f"after rescaling x by 1000 and shifting y by 5: {np.corrcoef(1000 * x, y + 5)[0, 1]:.3f}")

fig, ax = plt.subplots(figsize=(5.5, 5))
ax.scatter(x, y, s=10, color="#0072B2", alpha=0.6)
ax.axhline(0, color="#777777", linewidth=0.8)
ax.axvline(0, color="#777777", linewidth=0.8)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title(f"your cloud: model correlation {weight}, sample {sample_rho:.2f}")
plt.show()
show(f055._correlation_panels)

# %% [markdown]
# **What to notice.** The hand formula and `np.corrcoef` agree. Positive rescaling and shifting do not change the correlation; negative rescaling flips its sign. In the six panels, the last one (points on a parabola) has a correlation near zero although `y` is a function of `x`: correlation measures linear association and can miss this curved dependence. Other curved relations can have large nonzero correlation.

# %% [markdown]
# ## Step 12: zero covariance with complete dependence
#
# The cell builds the exact table for `X` uniform on -1, 0, 1 and `Y = X^2`, computes the covariance, and tests the product rule of independence in every cell.
#
# **Say it aloud:** "uncorrelated means the covariance is zero; independent means every joint probability is the product of its margins."
#
# **Predict first:** the covariance is 0. In how many of the six combinations of an X value with a Y value does joint = product of margins hold?

# %%
support = [-1, 0, 1]    # <- edit me: any list symmetric around 0, for example [-2, -1, 1, 2]
table = {}
for v in support:
    table[(v, v * v)] = table.get((v, v * v), 0) + F(1, len(support))
e_x = sum(xv * p for (xv, yv), p in table.items())
e_y = sum(yv * p for (xv, yv), p in table.items())
print("Cov(X, Y) =", sum(xv * yv * p for (xv, yv), p in table.items()) - e_x * e_y)
p_x, p_y = {}, {}
for (xv, yv), p in table.items():
    p_x[xv] = p_x.get(xv, 0) + p
    p_y[yv] = p_y.get(yv, 0) + p
for xv in sorted(p_x):
    for yv in sorted(p_y):
        print(f"({xv:2d}, {yv}): joint {table.get((xv, yv), F(0))}, product of margins {p_x[xv] * p_y[yv]}")

# %% [markdown]
# **What to notice.** Covariance exactly 0, and not one cell satisfies the product rule. Zero correlation does not establish independence.

# %% [markdown]
# ## Step 13: the covariance matrix and its quadratic form
#
# The cell evaluates `c^T S c` for the covariance matrix of the joint table in Step 5 and compares it with the variance of `c1 * X + c2 * Y` computed from the table. Then it draws the quadratic form for every direction.
#
# **Say it aloud:** "c transpose sigma c is the variance of the combination with coefficients c, so it cannot be negative."
#
# **Predict first:** for `c = (1, -1)` and Table B, what is `c^T S c`?

# %%
c = (1, -1)    # <- edit me
S = [[var_x, cov_xy], [cov_xy, var_y]]
form = sum(c[j] * S[j][k] * c[k] for j in range(2) for k in range(2))
mean_c = expect(lambda x, y: c[0] * x + c[1] * y, joint)
direct = expect(lambda x, y: (c[0] * x + c[1] * y - mean_c)**2, joint)
print("S =", [[str(v) for v in row] for row in S])
print("c^T S c =", form, "  variance of the combination from the table =", direct)
print("eigenvalues of S:", np.round(np.linalg.eigvalsh(np.array(S, dtype=float)), 4))
show(f055._direction_variance)

# %% [markdown]
# **What to notice.** The quadratic form equals the variance of the combination for every `c` you try, and both eigenvalues are positive. In the figure, a covariance matrix is a curve that never goes below zero; the dotted curve does, so its matrix is not a covariance matrix.

# %% [markdown]
# ## Step 14: one list of numbers, two denominators
#
# The cell computes the sum of squared deviations of a record and divides it by `m` and by `m - 1`, then shows the NumPy calls that do each.
#
# **Say it aloud:** "dividing by m gives the variance of the empirical distribution; dividing by m minus one gives the sample variance."
#
# **Predict first:** for the record 1, 2, 4, compute both on paper.

# %%
record = [F(1), F(2), F(4)]    # <- edit me: at least two numbers
m = len(record)
record_mean = sum(record) / m
ss = sum((v - record_mean)**2 for v in record)
print("mean", record_mean, "  sum of squares", ss, "  /m:", ss / m, "  /(m-1):", ss / (m - 1))
as_array = np.array([float(v) for v in record])
print("np.var:", round(float(np.var(as_array)), 6), "  np.var(ddof=1):", round(float(np.var(as_array, ddof=1)), 6))

# %% [markdown]
# **What to notice.** `np.var` divides by `m` by default; `ddof=1` divides by `m - 1`. For three numbers the two differ by the factor 3/2.

# %% [markdown]
# ## Step 15: where m - 1 comes from
#
# The cell lists every possible sample of `m` rolls of a fair die and averages the two summaries exactly. Then it draws the lesson's figure for larger samples.
#
# **Say it aloud:** "the expected sum of squared deviations from the sample mean is m minus one times sigma squared."
#
# **Predict first:** for `m = 2`, what fraction of the true variance does the divide-by-m summary give on average?

# %%
m = 3    # <- edit me: 2, 3, 4 or 5 (the number of samples is 6 to the power m)
total_ss, count = F(0), 0
for sample in product([1, 2, 3, 4, 5, 6], repeat=m):
    sample_mean = F(sum(sample), m)
    total_ss += sum((v - sample_mean)**2 for v in sample)
    count += 1
average_ss = total_ss / count
print(f"{count} samples; average sum of squares {average_ss}; (m-1) * 35/12 = {(m - 1) * F(35, 12)}")
print("average of ss/m:", average_ss / m, "  average of ss/(m-1):", average_ss / (m - 1), "  true variance: 35/12")
show(f055._bessel)

# %% [markdown]
# **What to notice.** Dividing by `m - 1` gives exactly `35/12` on average; dividing by `m` gives `(m - 1)/m` of it. In the figure the square markers approach the dashed line as `m` grows: the divisor matters most for small samples.

# %% [markdown]
# ## Step 16: the investigation, correlated terms
#
# The cell builds `n` terms that share a common part, so that every pair has correlation `rho`, and measures the variance of their mean.
#
# **Say it aloud:** "the variance of the mean of equally correlated terms is rho plus one minus rho over n; it levels off at rho."
#
# **Predict first:** with `rho = 0.1`, what is the variance of the mean of 1024 terms, to two decimal places?

# %%
rho = 0.1    # <- edit me: from 0 to 1
rng = np.random.default_rng(5)
print("    n   var of mean   rho + (1-rho)/n   1/n")
for n in [1, 4, 16, 64, 256, 1024]:
    shared = rng.standard_normal((20000, 1))
    private = rng.standard_normal((20000, n))
    terms = np.sqrt(rho) * shared + np.sqrt(1 - rho) * private
    print(f"{n:5d} {terms.mean(axis=1).var():13.4f} {rho + (1 - rho) / n:17.4f} {1 / n:6.4f}")

# %% [markdown]
# **What to notice.** The variance of the mean stops falling near `rho`. Set `rho = 0` and it follows `1/n` again. In this additive model, the shared component is not removed by averaging.

# %% [markdown]
# ## Try it 1
#
# X takes 0 with probability 1/2, 3 with probability 1/3 and 6 with probability 1/6. Find the mean and the variance by both formulas.

# %%
t_values = [F(0), F(3), F(6)]
t_probs = [F(1, 2), F(1, 3), F(1, 6)]
t_mean = sum(x * p for x, p in zip(t_values, t_probs))
t_def = sum((x - t_mean)**2 * p for x, p in zip(t_values, t_probs))
t_short = sum(x**2 * p for x, p in zip(t_values, t_probs)) - t_mean**2
print("mean", t_mean, "  definition", t_def, "  shortcut", t_short)
assert t_mean == 2 and t_def == 5 and t_short == 5

# %% [markdown]
# **Worked answer.** Mean `0 + 1 + 1 = 2`. Deviations `-2, 1, 4`; squares `4, 1, 16`; weighted `2 + 1/3 + 8/3 = 5`. Shortcut: `E[X^2] = 0 + 3 + 6 = 9`, and `9 - 4 = 5`.

# %% [markdown]
# ## Try it 2
#
# `Var(X) = 4`, `Var(Y) = 9`, `Cov(X, Y) = -3`. Find `Var(2X - Y)` and the correlation.

# %%
vx, vy, cxy = F(4), F(9), F(-3)
answer = 2**2 * vx + (-1)**2 * vy + 2 * 2 * (-1) * cxy
print("Var(2X - Y) =", answer, "  correlation =", float(cxy) / (float(vx) ** 0.5 * float(vy) ** 0.5))
assert answer == 37

# %% [markdown]
# **Worked answer.** `4 * 4 + 1 * 9 + 2 * (2)(-1)(-3) = 16 + 9 + 12 = 37`. The correlation is `-3 / (2 * 3) = -1/2`. The tempting wrong answer `2 * 4 - 9 = -1` is negative, which no variance can be.

# %% [markdown]
# ## Try it 3
#
# A dot product of two random vectors with independent coordinates of mean 0 and variance 1 has width 512. What is its standard deviation? Measure it.

# %%
rng = np.random.default_rng(11)
q512 = rng.standard_normal((5000, 512))
k512 = rng.standard_normal((5000, 512))
dots512 = (q512 * k512).sum(axis=1)
print(f"theory sqrt(512) = {np.sqrt(512):.2f}, measured {dots512.std():.2f}")
assert abs(dots512.std() - np.sqrt(512)) < 1.0

# %% [markdown]
# **Worked answer.** The variance is the width, 512, so the standard deviation is `sqrt(512)`, about 22.6. Dividing by the exact `sqrt(512)` gives model standard deviation 1; the displayed 22.6 is rounded, and the measured standard deviation is an estimate.

# %% [markdown]
# ## Try it 4
#
# Per-example gradients have standard deviation 9 and the full gradient is 6. Draw examples independently with replacement. Find the smallest batch size for which the standard deviation of the minibatch gradient is at most 0.6.

# %%
sigma_g, target = 9.0, 0.6
needed = (sigma_g / target) ** 2
print("B must be at least", needed)
print("check: 9 / sqrt(225) =", sigma_g / np.sqrt(225))
assert round(needed) == 225

# %% [markdown]
# **Worked answer.** `9 / sqrt(B) <= 0.6` gives `sqrt(B) >= 15`, so `B >= 225`. Halving the target to 0.3 needs `B >= 900`: four times the batch for half the noise.

# %% [markdown]
# ## Try it 5
#
# For the record 0, 2, 5 compute the mean, the sum of squared deviations, the empirical variance and the sample variance.

# %%
rec = [F(0), F(2), F(5)]
rec_mean = sum(rec) / len(rec)
rec_ss = sum((v - rec_mean)**2 for v in rec)
print("mean", rec_mean, "  sum of squares", rec_ss, "  /3:", rec_ss / 3, "  /2:", rec_ss / 2)
assert rec_ss == F(38, 3)

# %% [markdown]
# **Worked answer.** Mean `7/3`. Deviations `-7/3, -1/3, 8/3`; squares `49/9, 1/9, 64/9`; sum `114/9 = 38/3`. Dividing by 3 gives `38/9` (the variance of the empirical distribution); dividing by 2 gives `19/3` (the sample variance). These are the numbers of the lesson's exercise 10.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/06_probability/055_variance_covariance_and_correlation.md) and work its "More practice, fully worked" section on paper.
