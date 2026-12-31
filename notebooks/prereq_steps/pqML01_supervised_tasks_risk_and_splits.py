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
# # ML01 workbench: supervised tasks, risk, baselines and splits
#
# Companion to [lesson ML01](../../prereq/research/machine_learning/lessons/ml01_supervised_tasks_risk_and_splits.md). It follows the lesson's order: a task and the loss of one prediction, empirical against population risk, the sampling cloud of an empirical risk, regression and classification losses, the conditional-mean decomposition, the constant fit and the baselines, a seeded split, the optimism of choosing on the test set, clipping and the Hoeffding radius, and the lesson's investigation.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy, Matplotlib and SymPy. It writes only into a temporary folder that it deletes at the end.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries, loads the lesson's figure script by its file path and draws all its figures into a temporary folder.
#
# **Say it aloud:** "make draws every figure of the lesson into the folder it is given."
#
# **Predict first:** how many figures does the lesson show?

# %%
import importlib.util
import math
import random
import shutil
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fML01.py"
spec = importlib.util.spec_from_file_location("fML01", script)
fML01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fML01)

figure_folder = Path(tempfile.mkdtemp(prefix="pqML01_"))
figure_paths = {p.name: p for p in fML01.make(figure_folder)}
# %matplotlib inline
print(len(figure_paths), "figures:", sorted(figure_paths))


def show(name):
    """Display one of the lesson's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


LAW = [(x, 1 + x + e, Fraction(1, 6)) for x in (0, 1, 2) for e in (-1, 1)]   # the six-point law

# %% [markdown]
# **What to notice.** Nine figures. `LAW` is the six-point law as triples `(x, y, mass)`. `%matplotlib inline` comes after `make` because `make` switches Matplotlib to a file-only mode.

# %% [markdown]
# ## Step 1: the loss of one prediction and the empirical risk
#
# The cell computes the squared loss of every row for a rule, keeps a running total, and divides by the number of rows.
#
# **Say it aloud:** "R hat sub D of g is one over m times the sum of g of x sub i minus y sub i, squared."
#
# **Predict first:** for the rule g(x) = 2 on the five rows, the five losses and their average.

# %%
rows = [(0, 2), (1, 1), (1, 3), (2, 2), (2, 4)]   # <- edit me
c = 2                                               # <- edit me: the constant the rule predicts


def g(x):
    return c


total = 0
for i, (x, y) in enumerate(rows, start=1):
    loss = (g(x) - y) ** 2
    total += loss
    print(f"row {i}: x = {x}, y = {y}, g(x) = {g(x)}, loss = {loss}, running total = {total}")
print("empirical risk =", Fraction(total, len(rows)))

# %% [markdown]
# **What to notice.** Losses 0, 1, 1, 0, 4; empirical risk 6/5. Change `c` to `Fraction(12, 5)`, the mean of these five targets: the empirical risk falls, because the mean is the best constant on these rows.

# %%
show("ML01_one_page_losses.png")

# %% [markdown]
# **What to notice.** Each hatched square's area is one squared loss; the empirical risk is the total area over the number of points.

# %% [markdown]
# ## Step 2: population risk by enumeration
#
# The cell computes R(g) as a weighted sum over the six outcomes of the law.
#
# **Say it aloud:** "R of g is the sum over outcomes of p of x comma y times g of x minus y, squared."
#
# **Predict first:** R for g = 2 and for g(x) = 1 + x.

# %%
def population_risk(rule):
    return sum(p * (rule(x) - y) ** 2 for x, y, p in LAW)


print("R(g = 2)     =", population_risk(lambda x: 2))
print("R(g = 1 + x) =", population_risk(lambda x: 1 + x))

# %% [markdown]
# **What to notice.** 5/3 and 1. The five rows gave 6/5 for g = 2: a sample average is not the population value.

# %% [markdown]
# ## Step 3: the sampling cloud of an empirical risk
#
# The cell draws many samples of m rows, computes the empirical risk of g = 2 on each, and plots a histogram for each m.
#
# **Say it aloud:** "the standard deviation of the estimate is the standard deviation of one loss over the square root of m."
#
# **Predict first:** the standard deviation of the estimates for m = 5 and m = 80.

# %%
sizes = (5, 20, 80, 320)   # <- edit me
repeats = 2000             # <- edit me
seed = 0                   # <- edit me
rng = np.random.default_rng(seed)
fig, ax = plt.subplots(figsize=(8, 4.5))
for m in sizes:
    x = rng.integers(0, 3, size=(repeats, m))
    y = 1 + x + rng.choice([-1, 1], size=(repeats, m))
    est = ((2 - y) ** 2).mean(axis=1)
    print(f"m = {m:4d}: mean {est.mean():.4f}, std {est.std():.4f}, predicted std {math.sqrt(26 / 9 / m):.4f}")
    ax.hist(est, bins=40, histtype="step", linewidth=2, label=f"m = {m}")
ax.axvline(5 / 3, color="black", linestyle="--", label="R = 5/3")
ax.set_xlabel("empirical risk of g = 2 on one sample")
ax.set_ylabel("number of samples")
ax.set_title("The estimate scatters around R; the scatter shrinks like 1/sqrt(m)")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** Every histogram is centred near 5/3; the measured standard deviations match `sqrt(26/9)/sqrt(m)`. Change the seed: the numbers move a little, the pattern does not.

# %%
show("ML01_risk_estimates.png")

# %% [markdown]
# ## Step 4: regression and classification losses
#
# The cell computes squared and absolute loss for three regression rows, and zero-one and log loss for three classification rows.
#
# **Say it aloud:** "log loss is minus the natural log of the probability given to the label that occurred."
#
# **Predict first:** which classification row has the largest log loss?

# %%
targets, predictions = [3, 5, 2], [Fraction(5, 2), 5, 4]          # <- edit me
print("MSE =", sum((p - t) ** 2 for t, p in zip(targets, predictions)) / 3,
      " MAE =", sum(abs(p - t) for t, p in zip(targets, predictions)) / 3)
labels, probs = [1, 0, 1], [0.8, 0.3, 0.4]                          # <- edit me
for y, p in zip(labels, probs):
    p_true = p if y == 1 else 1 - p
    print(f"y = {y}, p = {p}: label {int(p >= 0.5)}, zero-one {int(int(p >= 0.5) != y)}, log loss {-math.log(p_true):.4f}")

# %% [markdown]
# **What to notice.** MSE 17/12, MAE 5/6. Row 3 (true label 1, p = 0.4) is the only wrong label and has the largest log loss, 0.9163.

# %%
show("ML01_losses.png")

# %% [markdown]
# ## Step 5: the decomposition, symbolically and on the law
#
# The cell checks `E[(c - Y)^2 | X = 0] = v + (c - mu)^2` with SymPy, then computes noise and approximation for a rule you choose.
#
# **Say it aloud:** "risk equals noise plus the mass-weighted squared distance from the conditional mean."
#
# **Predict first:** the noise and the approximation term for the rule g(x) = x.

# %%
cs = sp.symbols("c", real=True)
expr = sp.Rational(1, 2) * (cs - 0) ** 2 + sp.Rational(1, 2) * (cs - 2) ** 2
print("expanded:", sp.expand(expr), "  equals 1 + (c - 1)^2:", sp.expand(expr - 1 - (cs - 1) ** 2) == 0)


def rule(x):
    return x          # <- edit me


noise = sum(Fraction(1, 3) * 1 for _ in (0, 1, 2))
approx = sum(Fraction(1, 3) * (rule(x) - (1 + x)) ** 2 for x in (0, 1, 2))
print("noise =", noise, " approximation =", approx, " sum =", noise + approx,
      " direct =", population_risk(rule))

# %% [markdown]
# **What to notice.** For g(x) = x the approximation term is 1 (the rule is 1 below the conditional mean everywhere) and the risk is 2. The direct sum agrees with noise plus approximation for every rule you try.

# %%
show("ML01_joint_law.png")
show("ML01_conditional_parabola.png")

# %% [markdown]
# ## Step 6: the constant fit and the baselines
#
# The cell evaluates SSE(c) for y = [1, 2, 2] at several constants, then computes the majority baseline.
#
# **Say it aloud:** "the sum of squared errors of c is m times c minus y bar squared, plus the error of the mean."
#
# **Predict first:** the best constant and its training MSE.

# %%
ys = [1, 2, 2]                          # <- edit me
ybar = Fraction(sum(ys), len(ys))
for cc in (Fraction(1), Fraction(3, 2), ybar, Fraction(2)):
    print(f"c = {str(cc):4s}: SSE = {sum((cc - y) ** 2 for y in ys)}")
print("training MSE of the mean:", sum((ybar - y) ** 2 for y in ys) / len(ys))
labels7 = [1, 0, 1, 1, 0, 1, 1]         # <- edit me
majority, count = Counter(labels7).most_common(1)[0]
print("majority label", majority, "accuracy", Fraction(count, len(labels7)))

# %%
show("ML01_constant_fit.png")

# %% [markdown]
# **What to notice.** The best constant is the mean 5/3 with MSE 2/9. The majority baseline has accuracy 5/7: compare both rules on the same held-out rows to test for an accuracy advantage. Failing to beat a baseline does not prove that a classifier ignores its inputs.

# %% [markdown]
# ## Step 7: a seeded split, written out
#
# The cell runs the Fisher–Yates loop with a seeded generator, prints every swap, and cuts the result into roles.
#
# **Say it aloud:** "for i from the last position down to one, draw j from zero to i and swap positions i and j."
#
# **Predict first:** does changing the seed change which rows land in the test set?

# %%
ids = [f"r{k}" for k in range(8)]
split_seed = 3                     # <- edit me
order, gen = ids[:], random.Random(split_seed)
for i in range(len(order) - 1, 0, -1):
    j = gen.randrange(i + 1)
    order[i], order[j] = order[j], order[i]
    print(f"i = {i}, j = {j}: {' '.join(order)}")
print("train", order[:4], " validation", order[4:6], " test", order[6:])

# %%
show("ML01_split.png")

# %% [markdown]
# **What to notice.** With seed 3 the test rows are r4 and r3, as in the lesson. Another seed gives another split; record the seed and the generator together.

# %% [markdown]
# ## Step 8: choosing on the test set makes the score optimistic
#
# The cell repeats: draw K random lines and one test set of n rows, keep the line with the lowest test MSE, and record its test MSE and its exact true risk. Then it plots both against K.
#
# **Say it aloud:** "the expected minimum of noisy estimates is at most the minimum of their expectations; strictness requires each rule to be strictly better on some possible samples."
#
# **Predict first:** at K = 100, is the winner's test MSE above or below 1, the lowest possible risk?

# %%
n_test = 30                 # <- edit me
Ks = (1, 3, 10, 30, 100)    # <- edit me
reps = 400                  # <- edit me
rng = np.random.default_rng(1)
reported, true = [], []
for K in Ks:
    t_list, r_list = [], []
    for _ in range(reps):
        a, b = rng.uniform(0, 3, K), rng.uniform(-0.5, 1.5, K)
        x = rng.integers(0, 3, n_test)
        y = 1 + x + rng.choice([-1, 1], n_test)
        mse = ((a[:, None] + b[:, None] * x - y) ** 2).mean(axis=1)
        k = int(np.argmin(mse))
        t_list.append(mse[k])
        r_list.append(1 + sum((a[k] + b[k] * xx - 1 - xx) ** 2 for xx in (0, 1, 2)) / 3)
    reported.append(np.mean(t_list))
    true.append(np.mean(r_list))
    print(f"K = {K:4d}: winner's test MSE {reported[-1]:.4f}, its true risk {true[-1]:.4f}")
fig, ax = plt.subplots(figsize=(7, 4))
ax.semilogx(Ks, reported, "o-", label="winner's test MSE")
ax.semilogx(Ks, true, "s--", label="winner's true risk")
ax.axhline(1, color="black", linestyle="-.", label="lowest possible risk")
ax.set_xlabel("K, candidates compared on the same test rows")
ax.set_ylabel("mean over repetitions")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** The gap between the two curves is the optimism. Raise `n_test` to 300: the gap shrinks, because each test MSE is less noisy, but it does not vanish.

# %%
show("ML01_selection_bias.png")

# %% [markdown]
# ## Step 9: clipping and the Hoeffding radius
#
# The cell clips raw predictions, computes the normalized loss, and prints the radius for several test sizes.
#
# **Say it aloud:** "the radius is the square root of log of two over delta, over two n."
#
# **Predict first:** the radius at n = 738 and at four times as many rows.

# %%
delta = 0.05                      # <- edit me
for raw in (-2.0, 2.5, 6.0):
    print(f"raw {raw}: clipped {min(4.0, max(0.0, raw))}, loss for y = 1: {(min(4.0, max(0.0, raw)) - 1) ** 2 / 16}")
for n in (60, 738, 2952):
    print(f"n = {n}: radius {math.sqrt(math.log(2 / delta) / (2 * n)):.7f}")

# %%
show("ML01_clip_and_radius.png")

# %% [markdown]
# **What to notice.** 0.0499924 at n = 738 and half of it at 2952. The radius depends only on n and delta.

# %% [markdown]
# ## Try it 1
#
# Compute the empirical risk of g(x) = x + 1/2 on the five rows and its population risk.
#
# **Say it aloud:** "average the squared errors; then weight the six outcomes by one sixth."
#
# **Predict first:** which is larger?

# %%
h = lambda x: x + Fraction(1, 2)
print("empirical:", sum((h(x) - y) ** 2 for x, y in rows) / len(rows), " population:", population_risk(h))

# %% [markdown]
# **Worked answer.** Errors −3/2, 1/2, −3/2, 1/2, −3/2; squares sum to 29/4; empirical risk 29/20 = 1.45. Population: approximation term 1/4 everywhere plus noise 1 gives 5/4. The sample holds three rows with y = x + 2, so it overestimates.

# %% [markdown]
# ## Try it 2
#
# Show that squaring the average error gives 0 for g = 2 under the law, while the risk is 5/3.
#
# **Say it aloud:** "the square of the mean is not the mean of the squares."
#
# **Predict first:** the mass-weighted average error.

# %%
print("(E[error])^2 =", sum(p * (2 - y) for x, y, p in LAW) ** 2, "  E[error^2] =", population_risk(lambda x: 2))

# %% [markdown]
# **Worked answer.** The errors 2, 0, 1, −1, 0, −2 average to 0, so the wrong formula gives 0; the risk is 5/3.

# %% [markdown]
# ## Try it 3
#
# For the targets 0, 0, 3, find the best constant under absolute loss and under squared loss.
#
# **Say it aloud:** "the median minimizes absolute loss; the mean minimizes squared loss."
#
# **Predict first:** the two constants.

# %%
t3 = [0, 0, 3]
grid = [Fraction(k, 4) for k in range(13)]
print("absolute:", min(grid, key=lambda cc: sum(abs(cc - y) for y in t3)),
      " squared:", min(grid, key=lambda cc: sum((cc - y) ** 2 for y in t3)))

# %% [markdown]
# **Worked answer.** The grid finds 0 (the median) and 1 (the mean). To check every real constant under absolute loss, write `A(c)=(2|c|+|c-3|)/3`: it is `1-c` for `c<=0`, `1+c/3` for `0<=c<=3`, and `c-1` for `c>=3`. The first decreases to 1, the second increases from 1, and the third is at least 2. Thus 0 is the unique global minimizer. Squared loss is minimized at the mean by the lesson's completed-square identity.

# %% [markdown]
# ## Try it 4
#
# How many test rows make the Hoeffding radius at most 0.01 with delta = 0.05?
#
# **Say it aloud:** "n at least log of forty over two times epsilon squared."
#
# **Predict first:** about how many thousand?

# %%
eps = 0.01
n_needed = math.ceil(math.log(2 / 0.05) / (2 * eps ** 2))
print(n_needed, math.sqrt(math.log(40) / (2 * n_needed)))

# %% [markdown]
# **Worked answer.** 18445 rows; the radius there is just under 0.01. A radius five times smaller needs about 25 times more rows.

# %% [markdown]
# ## Try it 5
#
# Two rules with true risk 2 each, g(x) = x and g(x) = x + 2, are compared on a test set of n rows. Estimate the expected test MSE of the winner for n = 1, 4 and 16.
#
# **Say it aloud:** "the winner's score is the smaller of two noisy scores."
#
# **Predict first:** does the optimism shrink as n grows?

# %%
rng5 = np.random.default_rng(5)
for n in (1, 4, 16):
    e = rng5.choice([-1, 1], size=(20000, n))       # y = x + 1 + e, so the errors are -1 - e and 1 - e
    low = ((-1 - e) ** 2).mean(axis=1)
    high = ((1 - e) ** 2).mean(axis=1)
    print(f"n = {n:2d}: mean test MSE of the winner {np.minimum(low, high).mean():.3f} (true risk 2)")

# %% [markdown]
# **Worked answer.** With n = 1 the winner always scores 0 (the lesson's exact case). With more rows the two scores move closer to 2 and the winner's expected score rises toward 2, but stays below it: larger test sets reduce the optimism of selection; they do not remove it.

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
