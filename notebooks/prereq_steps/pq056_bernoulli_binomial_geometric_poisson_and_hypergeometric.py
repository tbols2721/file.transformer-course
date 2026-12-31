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
# # Prereq 056 workbench: Bernoulli, binomial, geometric, Poisson and hypergeometric laws
#
# Companion to [lesson 056](../../prereq/lessons/06_probability/056_bernoulli_binomial_geometric_poisson_and_hypergeometric.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the success probability, the number of trials, the test-set sizes, the rate, the population, and the seeds. Change one value, predict the new output, run again.
#
# **Run time:** well under a minute. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f056.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "from math import comb" makes the function n choose k available.
#
# **Predict first:** the lesson shows eight figures. How many figure functions will the cell list?

# %%
import importlib.util
import math
import shutil
import tempfile
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f056.py"
spec = importlib.util.spec_from_file_location("f056", script)
f056 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f056)

TMP = Path(tempfile.mkdtemp(prefix="pq056_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print(sorted(name.strip("_") for name in dir(f056) if name.startswith("_") and not name.startswith("__")))

# %% [markdown]
# **What to notice.** Eight figure functions. `show(f056._bernoulli, p=0.4)` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: one Bernoulli trial
#
# The cell builds the two-row table of a Bernoulli variable, computes its mean and variance exactly, simulates 100000 trials, and draws the lesson's first figure.
#
# **Say it aloud:** "X is distributed Bernoulli p; its mean is p and its variance is p times one minus p."
#
# **Predict first:** for `p = 2/5`, what are the mean and the variance? For which `p` is the variance largest?

# %%
p = F(2, 5)    # <- edit me: any fraction from 0 to 1
seed = 0       # <- edit me
table = {0: 1 - p, 1: p}
mean = sum(x * prob for x, prob in table.items())
variance = sum((x - mean) ** 2 * prob for x, prob in table.items())
print("mean", mean, "  variance", variance, "  p(1-p)", p * (1 - p))
draws = np.random.default_rng(seed).random(100000) < float(p)
print(f"simulated share of ones {draws.mean():.4f}, simulated variance {draws.var():.4f}")
show(f056._bernoulli, p=float(p))

# %% [markdown]
# **What to notice.** The exact variance equals `p(1-p)`, and the simulation is close to both numbers. On the right-hand curve the round marker shows your `p`; the curve peaks at `p = 1/2` with the value 1/4.

# %% [markdown]
# ## Step 2: the binomial count by listing every sequence
#
# The cell lists all sequences of `n` trials, adds the probabilities of those with `k` successes, and compares with the formula `C(n, k) p^k (1-p)^(n-k)`.
#
# **Say it aloud:** "the probability of k successes is n choose k, times p to the k, times one minus p to the n minus k."
#
# **Predict first:** for `n = 4` and `p = 1/3`, how many sequences have exactly two successes, and what is the probability of each one?

# %%
n, p = 4, F(1, 3)    # <- edit me: keep n at 12 or below (there are 2 to the power n sequences)
masses = {k: F(0) for k in range(n + 1)}
counts = {k: 0 for k in range(n + 1)}
for sequence in product([0, 1], repeat=n):
    probability = F(1)
    for trial in sequence:
        probability *= p if trial == 1 else 1 - p
    masses[sum(sequence)] += probability
    counts[sum(sequence)] += 1
for k in range(n + 1):
    print(f"k = {k}: {counts[k]} sequences, added up {masses[k]}, formula {comb(n, k) * p**k * (1 - p)**(n - k)}")
b_mean = sum(k * m for k, m in masses.items())
b_var = sum((k - b_mean) ** 2 * m for k, m in masses.items())
print("total", sum(masses.values()), "  mean", b_mean, "= n p =", n * p, "  variance", b_var, "= n p (1-p) =", n * p * (1 - p))
show(f056._binomial_sequences, n=min(n, 5), p=float(p))

# %% [markdown]
# **What to notice.** Counting sequences and the formula agree for every `k`. The figure shows the sequences stacked by `k` (the stack heights are the binomial coefficients) and the resulting bars. (The figure is drawn for at most 5 trials so that the boxes stay readable.)

# %% [markdown]
# ## Step 3: simulate the binomial story
#
# The cell carries out the story literally: rows of independent Bernoulli trials, summed along each row. Then it draws exact bars with simulated shares on top for three values of `p`.
#
# **Say it aloud:** "the mean of the count is n p; its variance is n p times one minus p."
#
# **Predict first:** for `n = 20`, which of `p = 0.1`, `0.5`, `0.8` gives the widest spread?

# %%
n_trials = 20                  # <- edit me
p_values = (0.1, 0.5, 0.8)     # <- edit me
rng = np.random.default_rng(1)
for pv in p_values:
    rows = rng.random((50000, n_trials)) < pv
    totals = rows.sum(axis=1)
    print(f"p = {pv}: simulated mean {totals.mean():.3f} (n p = {n_trials * pv:.3f}), "
          f"simulated variance {totals.var():.3f} (n p (1-p) = {n_trials * pv * (1 - pv):.3f})")
show(f056._binomial_bars, n=n_trials, ps=p_values)

# %% [markdown]
# **What to notice.** The simulated means and variances match the formulas, and the diamonds (simulated shares) sit on the exact bars. The spread is widest at `p = 0.5`.

# %% [markdown]
# ## Step 4: accuracy on n test items is a binomial count over n
#
# The cell simulates the measured accuracy of a model with true accuracy `p` on many test sets of each size, and compares its standard deviation with `sqrt(p(1-p)/n)`.
#
# **Say it aloud:** "the standard error of an accuracy is the square root of p times one minus p over n."
#
# **Predict first:** for true accuracy 0.9, what is the standard error on 100 items? On 10000 items?

# %%
true_accuracy = 0.9             # <- edit me
test_sizes = (100, 1000, 10000)  # <- edit me
rng = np.random.default_rng(2)
for size in test_sizes:
    measured = rng.binomial(size, true_accuracy, size=20000) / size
    print(f"n = {size:6d}: formula {math.sqrt(true_accuracy * (1 - true_accuracy) / size):.4f}, "
          f"measured {measured.std():.4f}, range {measured.min():.4f} to {measured.max():.4f}")
show(f056._accuracy_spread, p=true_accuracy, sizes=test_sizes)

# %% [markdown]
# **What to notice.** The measured standard deviation matches the formula. One hundred times the items gives one tenth of the standard error. With 100 items a model of true accuracy 0.9 is measured anywhere in a range several points wide.

# %% [markdown]
# ## Step 5: the geometric wait
#
# The cell prints the first probabilities `p q^(t-1)`, their running total, and the tail `q^t`, checks memorylessness exactly, and draws the lesson's figure.
#
# **Say it aloud:** "the probability that the first success comes on trial t is q to the t minus one, times p; the probability of waiting more than s trials is q to the s."
#
# **Predict first:** for `p = 1/4`, what is `P(T > 4)`? What is `P(T > 7 | T > 3)`?

# %%
p_geo = F(1, 4)    # <- edit me: a fraction with 0 < p <= 1
q_geo = 1 - p_geo
running = F(0)
for t in range(1, 7):
    running += p_geo * q_geo ** (t - 1)
    print(f"t = {t}: P(T=t) = {p_geo * q_geo**(t - 1)}, sum so far {running}, tail {q_geo**t}")
print("P(T > 7 | T > 3) =", q_geo**7 / q_geo**3, "  P(T > 4) =", q_geo**4)
print("mean 1/p =", 1 / p_geo, "  variance (1-p)/p^2 =", (1 - p_geo) / p_geo**2)
show(f056._geometric, p=float(p_geo))

# %% [markdown]
# **What to notice.** Sum so far plus tail is 1 at every step. The conditional probability equals the unconditional one: the wait has no memory. In the right-hand panel the tail is a straight line on the logarithmic axis.

# %% [markdown]
# ## Step 6: simulate the wait, and check the convention
#
# The cell draws geometric waits with NumPy, checks the smallest value (which tells you the convention), and compares the mean and variance with the formulas.
#
# **Say it aloud:** "NumPy's geometric counts trials up to and including the first success, so its smallest value is one."
#
# **Predict first:** for `p = 0.25`, what mean and variance do you expect? What are they for the number of failures before the first success?

# %%
rng = np.random.default_rng(3)
waits = rng.geometric(float(p_geo), size=200000)
print("smallest value:", waits.min())
print(f"trials:   mean {waits.mean():.3f}, variance {waits.var():.3f}")
print(f"failures: mean {(waits - 1).mean():.3f}, variance {(waits - 1).var():.3f}")
print(f"share above 4: {(waits > 4).mean():.4f} (q^4 = {float(q_geo**4):.4f})")

# %% [markdown]
# **What to notice.** Smallest value 1: the trials convention. Subtracting 1 shifts the mean by 1 and leaves the variance alone.

# %% [markdown]
# ## Step 7: the Poisson count
#
# The cell builds Poisson probabilities with the step rule (each is the previous one times `lambda / k`), checks the total, mean and variance from a truncated sum, simulates, and draws three Poisson bar charts.
#
# **Say it aloud:** "the probability of the count k is e to the minus lambda, times lambda to the k, over k factorial; the mean and the variance are both lambda."
#
# **Predict first:** for `lambda = 2`, what is `P(K = 0)` to three decimals? Which two counts are equally likely?

# %%
lam = 2.0    # <- edit me: 0 < lam < 5 for the fixed plots and truncations below
mass = math.exp(-lam)
total = mean_k = second_k = 0.0
for k in range(0, 80):
    if k > 0:
        mass *= lam / k
    total += mass
    mean_k += k * mass
    second_k += k * k * mass
    if k <= 5:
        print(f"P(K={k}) = {mass:.6f}")
print(f"80 terms: total {total:.10f}, mean {mean_k:.6f}, variance {second_k - mean_k**2:.6f}")
sim = np.random.default_rng(4).poisson(lam, size=200000)
print(f"simulated: mean {sim.mean():.4f}, variance {sim.var():.4f}, share of zeros {(sim == 0).mean():.4f}")
show(f056._poisson, lams=(0.5, lam, 6.0))

# %% [markdown]
# **What to notice.** The model mean and variance both equal `lambda`. The truncated sums approximate them; the simulation fluctuates around them and can sometimes agree exactly. Its share of zeros approximates `exp(-lambda)`. This recurrence starts at `exp(-lambda)` and works for the small values allowed here. If that starting mass underflows to zero, every recurrence value stays zero. Lesson snippet 056-12 shows the failure at lambda 1000 and the logarithmic repair.

# %% [markdown]
# ## Step 8: from binomial to Poisson
#
# The cell holds the mean `n p = lambda` fixed, increases `n`, and prints the binomial probability of each small count beside the Poisson value. Then it draws the lesson's figure.
#
# **Say it aloud:** "for each fixed k, the binomial probability with p equal to lambda over n tends to the Poisson probability as n grows."
#
# **Predict first:** by about what factor does the largest gap shrink when `n` goes from 100 to 1000?

# %%
trial_counts = (10, 100, 1000)    # <- edit me: each must be larger than lam
print("    k   " + "   ".join(f"n={m:<6d}" for m in trial_counts) + "   Poisson")
for k in range(6):
    row = [comb(m, k) * (lam / m) ** k * (1 - lam / m) ** (m - k) for m in trial_counts]
    print(f"{k:5d}   " + "   ".join(f"{v:.6f}" for v in row) + f"   {math.exp(-lam) * lam**k / math.factorial(k):.6f}")
for m in trial_counts:
    gap = max(abs(comb(m, k) * (lam / m) ** k * (1 - lam / m) ** (m - k) - math.exp(-lam) * lam**k / math.factorial(k))
              for k in range(min(m, 30) + 1))
    print(f"n = {m}: largest gap {gap:.6f}")
show(f056._poisson_limit, lam=lam, ns=(5, 20, 100))

# %% [markdown]
# **What to notice.** Each column moves toward the Poisson column, and the largest gap falls about tenfold when `n` grows tenfold. In the right-hand panel the distance follows a line of slope minus one and stays under the bound `lambda^2 / n`.

# %% [markdown]
# ## Step 9: sampling without replacement
#
# Every size-n subset is equally likely. The cell lists every sample of `n` items from `N` (of which `K` are marked), tallies the number of marked items, and compares with the hypergeometric formula and with the binomial that has the same `n` and `p = K/N`.
#
# **Say it aloud:** "the probability of k marked items is K choose k, times N minus K choose n minus k, over N choose n."
#
# **Predict first:** for `N = 10`, `K = 4`, `n = 3`: how many samples are there, and how many contain exactly two marked items?

# %%
N, K, n_sample = 10, 4, 3    # <- edit me: N from 2 to about 20 (the variance formula divides by N - 1; C(N, n) must stay small enough to list)
tally = {k: 0 for k in range(n_sample + 1)}
for chosen in combinations(range(N), n_sample):
    tally[sum(1 for item in chosen if item < K)] += 1
samples = sum(tally.values())
h_masses = {k: F(c, samples) for k, c in tally.items()}
for k, c in tally.items():
    print(f"k = {k}: {c} samples, probability {h_masses[k]}, formula {F(comb(K, k) * comb(N - K, n_sample - k), comb(N, n_sample))}")
ph = F(K, N)
h_mean = sum(k * m for k, m in h_masses.items())
h_var = sum((k - h_mean) ** 2 * m for k, m in h_masses.items())
print("mean", h_mean, "= n p =", n_sample * ph)
print("variance", h_var, "  formula", n_sample * ph * (1 - ph) * F(N - n_sample, N - 1), "  binomial", n_sample * ph * (1 - ph))
sim_h = np.random.default_rng(5).hypergeometric(K, N - K, n_sample, size=200000)
print(f"simulated: mean {sim_h.mean():.4f}, variance {sim_h.var():.4f}")
show(f056._hypergeometric, N=N, K=K, n=n_sample)

# %% [markdown]
# **What to notice.** Listing samples and the formula agree. The mean equals the binomial mean; the variance is smaller by the factor `(N - n)/(N - 1)`. Make `n` equal to `N` and the variance becomes 0.

# %% [markdown]
# ## Step 10: a plot you can change, any family against its simulation
#
# The cell draws the exact bars of one family and puts the shares from a simulation on top. Choose the family, its parameters, the number of simulated draws and the seed.
#
# **Say it aloud:** "the bars are the model; the markers are one finite simulation of it."
#
# **Predict first:** with only 200 draws, how far will the markers sit from the bars? With 200000?

# %%
family = "poisson"    # <- edit me: "binomial", "geometric", "poisson" or "hypergeometric"
draws_wanted = 2000   # <- edit me
plot_seed = 7         # <- edit me
rng = np.random.default_rng(plot_seed)
if family == "binomial":
    ks = np.arange(0, 13)
    exact = [comb(12, int(k)) * 0.3**k * 0.7 ** (12 - k) for k in ks]
    sample = rng.binomial(12, 0.3, size=draws_wanted)
elif family == "geometric":
    ks = np.arange(1, 21)
    exact = [0.25 * 0.75 ** (k - 1) for k in ks]
    sample = rng.geometric(0.25, size=draws_wanted)
elif family == "poisson":
    ks = np.arange(0, 13)
    exact = [math.exp(-3.0) * 3.0**k / math.factorial(int(k)) for k in ks]
    sample = rng.poisson(3.0, size=draws_wanted)
else:
    ks = np.arange(0, 6)
    exact = [comb(8, int(k)) * comb(12, 5 - int(k)) / comb(20, 5) for k in ks]
    sample = rng.hypergeometric(8, 12, 5, size=draws_wanted)
shares = [(sample == k).mean() for k in ks]
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(ks, exact, color="#0072B2", edgecolor="black", width=0.7, label="exact probability")
ax.plot(ks, shares, "D", color="#E69F00", markeredgecolor="black", markersize=7, label=f"share of {draws_wanted} simulated draws")
ax.set_xlabel("value")
ax.set_ylabel("probability")
ax.set_title(f"{family}: exact bars and one simulation (seed {plot_seed})")
ax.legend()
plt.show()
print(f"largest difference between a bar and its marker: {max(abs(a - b) for a, b in zip(exact, shares)):.4f}")
print(f"simulated mean {sample.mean():.4f}, simulated variance {sample.var():.4f}")

# %% [markdown]
# **What to notice.** The markers scatter around the bars; the scatter shrinks like one over the square root of the number of draws (each share is itself a binomial count divided by the number of draws). Change the seed and the markers move while the bars stay.

# %% [markdown]
# ## Try it 1
#
# `S ~ Binomial(5, 1/2)`. Find `P(S = 2)`, `P(S >= 4)`, the mean and the variance.

# %%
half = F(1, 2)
pmf5 = [comb(5, k) * half**5 for k in range(6)]
print("P(S=2) =", pmf5[2], "  P(S>=4) =", pmf5[4] + pmf5[5], "  mean", 5 * half, "  variance", 5 * half * half)
assert pmf5[2] == F(5, 16) and pmf5[4] + pmf5[5] == F(3, 16)

# %% [markdown]
# **Worked answer.** Every sequence has probability 1/32. `C(5,2) = 10`, so `P(S=2) = 10/32 = 5/16`. `P(S>=4) = (5 + 1)/32 = 3/16`. Mean `5/2`, variance `5/4`.

# %% [markdown]
# ## Try it 2
#
# A model is measured at 0.90 accuracy on 400 independent test items with a common unknown correctness probability p. Estimate the standard error of the accuracy and the standard deviation of the number of correct answers by substituting the observed fraction for p.

# %%
acc, items = 0.90, 400
print("estimated standard error:", round(math.sqrt(acc * (1 - acc) / items), 6), "  estimated std of the count:", round(math.sqrt(items * acc * (1 - acc)), 6))
assert abs(math.sqrt(acc * (1 - acc) / items) - 0.015) < 1e-9

# %% [markdown]
# **Worked answer.** With `p_hat = 0.90`, the estimated standard error is `sqrt(0.09 / 400) = 0.3 / 20 = 0.015`, one and a half points. The count's estimated variance is `400 * 0.9 * 0.1 = 36` and its estimated standard deviation is 6; `6 / 400 = 0.015` again. The true values depend on the unknown p.

# %% [markdown]
# ## Try it 3
#
# A fraction 0.05 of hyperparameter settings are good. Settings are tried independently. Find the mean number of tries until the first good one, the probability that 20 tries all miss, and the smallest number of tries that gives at least a 95 percent chance of one hit.

# %%
good = 0.05
tries = 1
while (1 - good) ** tries > 0.05:
    tries += 1
print("mean wait:", 1 / good, "  P(20 misses):", round((1 - good) ** 20, 4), "  tries needed:", tries)
assert tries == 59

# %% [markdown]
# **Worked answer.** The wait is geometric with mean `1/0.05 = 20`. `0.95^20` is about 0.358: budgeting the mean number of tries fails more than a third of the time. Taking logarithms gives `n log(0.95) <= log(0.05)`. Dividing by negative `log(0.95)` reverses the inequality: `n >= log(0.05)/log(0.95)`, about 58.404. Round up to the first whole number, 59; the loop checks that threshold directly.

# %% [markdown]
# ## Try it 4
#
# A token is expected 3 times in a corpus (Poisson model). Find the probability that it appears 0 times, and the probability that it appears at least 6 times.

# %%
rate = 3.0
pk = [math.exp(-rate) * rate**k / math.factorial(k) for k in range(6)]
print("P(K=0) =", round(pk[0], 4), "  P(K>=6) =", round(1 - sum(pk), 4))
assert abs(pk[0] - math.exp(-3)) < 1e-12

# %% [markdown]
# **Worked answer.** `P(K=0) = exp(-3)`, about 0.0498. `P(K>=6) = 1 - P(K<=5)`, about 0.0839. Both a count of zero and a count of six are unremarkable for a mean of three: the standard deviation is `sqrt(3)`, about 1.73.

# %% [markdown]
# ## Try it 5
#
# From 8 items, 3 marked, a sample of 6 is chosen uniformly without replacement. List the possible numbers of marked items and their probabilities, and find the mean.

# %%
probs8 = {k: F(comb(3, k) * comb(5, 6 - k), comb(8, 6)) for k in range(7) if comb(3, k) * comb(5, 6 - k) > 0}
print({k: str(v) for k, v in probs8.items()}, "  total", sum(probs8.values()), "  mean", sum(k * v for k, v in probs8.items()))
assert list(probs8) == [1, 2, 3] and sum(k * v for k, v in probs8.items()) == F(9, 4)

# %% [markdown]
# **Worked answer.** Only 5 items are unmarked, so a sample of 6 has at least 1 marked item; it cannot have more than 3. `C(8,6) = 28`. `k=1`: `3 * 1 = 3`; `k=2`: `3 * 5 = 15`; `k=3`: `1 * 10 = 10`. Probabilities `3/28, 15/28, 10/28`. Mean `n K / N = 6 * 3 / 8 = 9/4`.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/06_probability/056_bernoulli_binomial_geometric_poisson_and_hypergeometric.md) and work its "More practice, fully worked" section on paper.
