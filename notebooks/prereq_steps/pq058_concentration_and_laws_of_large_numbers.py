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
# # Prereq 058 workbench: concentration and laws of large numbers
#
# Companion to [lesson 058](../../prereq/lessons/06_probability/058_concentration_and_laws_of_large_numbers.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the success probability and sample sizes, the law and threshold for Markov, the tolerance for Chebyshev, the number of seeds and the length of the running averages, the three-valued law of the Hoeffding lemma, the tolerance and failure probability of the sample-size formula, the number of candidate models, and the accuracies and seed-to-seed spread of the planning experiment. Change one value, predict the new output, run again.
#
# **Run time:** well under a minute. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `comb(n, k)` counts the ways to choose `k` items from `n`. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f058.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "from math import comb" makes the counting function available by its short name.
#
# **Predict first:** the cell prints the names of the figure files it found. How many figures does the lesson show?

# %%
import importlib.util
import math
import random
import shutil
import tempfile
from fractions import Fraction
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f058.py"
spec = importlib.util.spec_from_file_location("f058", script)
f058 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f058)

TMP = Path(tempfile.mkdtemp(prefix="pq058_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


def exact_tail(n, eps, p=Fraction(1, 2)):
    """Exact P(|average - p| >= eps) for n Bernoulli(p) observations; eps and p are Fractions."""
    total = Fraction(0)
    for k in range(n + 1):
        if abs(Fraction(k, n) - p) >= eps:
            total += comb(n, k) * p ** k * (1 - p) ** (n - k)
    return total


print(len(f058.FIGURES), "figures:", [name for name, _ in f058.FIGURES])

# %% [markdown]
# **What to notice.** Eighteen figure files. `show(f058._markov, a=10.0)` draws one of them with the numbers you give. `exact_tail` adds binomial probabilities exactly; several steps below use it as the truth that the bounds are compared with. Steps 14A–14G introduce the CLT before the planning formulas.

# %% [markdown]
# ## Step 1: the average is a random variable with its own law
#
# The cell lists the exact law of the average of `n` right/wrong marks, each right with probability `p`, and its mean and variance.
#
# **Say it aloud:** "the expectation of X bar n equals mu; the variance of X bar n equals sigma squared over n."
#
# **Predict first:** with `p = 3/10` and `n = 2`, the average can be 0, 1/2 or 1. What are the three probabilities? What is the variance of the average?

# %%
p = Fraction(3, 10)   # <- edit me: success probability, as a Fraction
n = 2                 # <- edit me: number of observations
mean = Fraction(0)
second = Fraction(0)
for successes in range(n + 1):
    value = Fraction(successes, n)
    probability = comb(n, successes) * p ** successes * (1 - p) ** (n - successes)
    mean += value * probability
    second += value ** 2 * probability
    print("average", value, " probability", probability)
variance = second - mean ** 2
print("E[average] =", mean, "  Var(average) =", variance, "  p(1-p)/n =", p * (1 - p) / n)
assert variance == p * (1 - p) / n

# %% [markdown]
# **What to notice.** The probabilities are `49/100`, `21/50` and `9/100`; the mean is `3/10` and the variance is `21/200 = σ²/n`. Change `n` to 4 and to 8: the mean stays, the variance is divided by `n`.

# %% [markdown]
# ## Step 2: the law narrows (picture you can change)
#
# The cell draws the lesson's first figure: the law of the average for four sample sizes.
#
# **Say it aloud:** "the standard deviation of the average is sigma over root n."
#
# **Predict first:** going from `n = 4` to `n = 16`, by what factor does the arrow (one standard deviation each side) shrink?

# %%
show(f058._sampling_distribution, p=0.3, sizes=(1, 4, 16, 64))   # <- edit me: p and the four sizes

# %% [markdown]
# **What to notice.** The dashed line at the mean does not move. The bars crowd around it, and the standard deviation in the box halves each time `n` is multiplied by 4. Try `p=0.9`: the law is lopsided for small `n` and still narrows at the same rate.

# %% [markdown]
# ## Step 3: Markov's inequality on a small law
#
# The cell takes a nonnegative variable with a few values, checks the pointwise inequality `z ≥ a·indicator(z ≥ a)` on every value, and compares the exact tail with the bound `E[Z]/a`.
#
# **Say it aloud:** "the probability that Z is at least a is at most the expectation of Z over a."
#
# **Predict first:** the law below has mean 2. What does Markov say about `P(Z ≥ 10)`? What is the exact value?

# %%
values = [0, 1, 2, 10]                                                    # <- edit me: nonnegative values
probs = [Fraction(1, 4), Fraction(3, 10), Fraction(7, 20), Fraction(1, 10)]  # <- edit me: probabilities adding to 1
a = 10                                                                    # <- edit me: threshold
assert sum(probs) == 1 and min(values) >= 0
mean = sum(z * q for z, q in zip(values, probs))
print("E[Z] =", mean)
for z, q in zip(values, probs):
    step = a if z >= a else 0
    print(f"z = {z:<3} P = {str(q):<5} a*indicator = {step:<3} z >= a*indicator: {z >= step}")
exact = sum(q for z, q in zip(values, probs) if z >= a)
bound = min(Fraction(1), mean / a)
print("exact P(Z >= a) =", exact, "  Markov bound =", bound)
assert exact <= bound

# %% [markdown]
# **What to notice.** Every row says `True`: the variable is never below the step. The exact probability is `1/10`, the bound `1/5`. Put a negative number into `values` and the first `assert` stops you: the proof needs nonnegativity.

# %% [markdown]
# ## Step 4: Markov as a picture
#
# The cell draws the two functions being compared (left) and the exact tail under the bound for every threshold (right).
#
# **Say it aloud:** "the line z lies on or above the step; taking expectations of both gives the inequality."
#
# **Predict first:** if the threshold is lowered to `a = 2`, what does the capped bound become?

# %%
show(f058._markov, values=(0, 1, 2, 10), probs=(0.25, 0.30, 0.35, 0.10), a=10.0)   # <- edit me: a

# %% [markdown]
# **What to notice.** The shaded gap in the left panel is never negative. In the right panel the dashed bound is above the staircase everywhere and is flat at 1 for thresholds up to the mean, where it says nothing.

# %% [markdown]
# ## Step 5: Chebyshev's inequality for an average
#
# The cell compares the exact probability of an error of at least `eps` in the average of `n` fair flips with the Chebyshev bound `σ²/(n ε²)`, and solves for the sample size.
#
# **Say it aloud:** "the probability that the average is at least epsilon from the mean is at most sigma squared over n epsilon squared."
#
# **Predict first:** for `n = 100` and `eps = 1/10`, compute the bound by hand. Is the exact probability nearer `0.25` or `0.05`?

# %%
eps = Fraction(1, 10)     # <- edit me: tolerance, as a Fraction
delta = Fraction(1, 20)   # <- edit me: accepted failure probability
for n in [10, 100, 400]:
    exact = exact_tail(n, eps)
    bound = Fraction(1, 4) / (n * eps ** 2)
    print(f"n = {n:<4} exact {float(exact):.6f}   Chebyshev {float(min(Fraction(1), bound)):.6f}")
    assert exact <= bound
print("Chebyshev sample size for this eps and delta:", math.ceil(Fraction(1, 4) / (delta * eps ** 2)))

# %% [markdown]
# **What to notice.** The bound at `n = 100` is `0.25`; the exact value is about `0.057`. The bound is true at every `n` and several times too large. The sample size printed last uses only the variance ceiling `1/4`.

# %%
show(f058._chebyshev, eps=2.0)   # <- edit me: eps between 0.5 and 2.5

# %% [markdown]
# **What to notice.** Right panel: the dashed parabola is never below the solid step, which is the whole proof. With `eps=2.5` the hatched event is still faces 1 and 6 and the bound drops to `0.467`.

# %% [markdown]
# ## Step 6: one record wanders; the probability falls
#
# The cell follows one record of fair flips and prints the error of its running average at several `n`.
#
# **Say it aloud:** "convergence in probability controls the probability of a fixed-size error; it does not say every record improves at every step."
#
# **Predict first:** will the error at `n = 1000` be smaller than the error at `n = 500`? Can you know?

# %%
seed = 58   # <- edit me: try 1, 2, 3
random.seed(seed)
total = 0
for n in range(1, 2001):
    total += 1 if random.random() < 0.5 else 0
    if n in (10, 20, 50, 100, 200, 500, 1000, 2000):
        print(f"n = {n:<5} running average {total / n:.4f}   error {abs(total / n - 0.5):.4f}")

# %% [markdown]
# **What to notice.** With seed 58 the error goes up three times as `n` grows, for example from `0.0100` at 500 to `0.0200` at 1000. You cannot know in advance for one record. What falls reliably is the probability over all records, which Step 5 computed.

# %% [markdown]
# ## Step 7: many seeds as a fan (picture you can change)
#
# The cell builds a table of running averages, one row per simulated record, measures their spread at several `n`, and draws the fan. Enter `p_exact` and `eps_exact` as fractions. Event membership then uses integer counts so points exactly on the band are excluded, including when you change the inputs.
#
# **Say it aloud:** "cumulative sum along each row, divided by one, two, three and so on, gives the running averages."
#
# **Predict first:** with 200 seeds and `p = 0.3`, what share of the running averages is within `0.05` of `0.3` at `n = 100`? At `n = 1000`?

# %%
p_exact = Fraction(3, 10)  # <- edit me: success probability
eps_exact = Fraction(1, 20)  # <- edit me: strict tolerance
p_true = float(p_exact)
seeds = 200      # <- edit me: number of seeds
length = 10_000  # <- edit me: observations per seed
rng = np.random.default_rng(58)
flips = rng.random((seeds, length)) < p_true
counts = np.cumsum(flips, axis=1)
running = counts / np.arange(1, length + 1)
sigma = math.sqrt(p_true * (1 - p_true))
for n in [10, 100, 1000, length]:
    column = running[:, n - 1]
    inside = [abs(Fraction(int(k), n) - p_exact) < eps_exact for k in counts[:, n - 1]]
    print(f"n = {n:<6} strictly within {float(eps_exact):g}: {np.mean(inside):.3f}   sd across seeds {column.std():.4f}   sigma/sqrt(n) {sigma / math.sqrt(n):.4f}")
show(f058._running_means_fan, p=p_true, seeds=seeds, length=length, seed=58, eps=float(eps_exact))

# %% [markdown]
# **What to notice.** With the default inputs, 134 of 200 records (`67.0` percent) are strictly inside the band at `n = 100` and all are at `n = 1000`. The eight records with count 25 and five with count 35 lie exactly on the boundary at `n = 100`; the fraction comparison excludes them. The standard deviation across seeds follows `σ/√n`. In the picture the thick single seed crosses the mean several times while the bundle narrows.

# %% [markdown]
# ## Step 8: the square-root law on log–log axes
#
# The cell measures the root-mean-square error of the average at several `n`, fits a straight line to the logarithms, and draws the plot.
#
# **Say it aloud:** "log of sigma over root n equals log sigma minus one half log n: a line of slope minus one half."
#
# **Predict first:** what slope will the fit report? By what factor must `n` grow to divide the error by 10?

# %%
sizes = [10, 100, 1000, 10_000, 100_000]   # <- edit me
rng = np.random.default_rng(58)
errors = []
for n in sizes:
    averages = rng.binomial(n, 0.3, size=5000) / n
    errors.append(math.sqrt(float(np.mean((averages - 0.3) ** 2))))
slope, intercept = np.polyfit(np.log10(sizes), np.log10(errors), 1)
print("rms errors:", [round(e, 5) for e in errors])
print("fitted slope:", round(float(slope), 4))
assert abs(slope + 0.5) < 0.02
show(f058._sqrt_law_loglog, p=0.3, seed=58)

# %% [markdown]
# **What to notice.** The slope is close to `−0.5`. Two decades to the right on the plot go with one decade down: 100 times the data for one more digit.

# %% [markdown]
# ## Step 9: copies are not independent observations
#
# The cell compares the spread of the average of `n` independent flips with the spread of the average of `n` copies of one flip.
#
# **Say it aloud:** "identically distributed is not enough; independence gives zero covariances, which suffice for the variance formula."
#
# **Predict first:** what is the standard deviation of the average of 1,000 copies of one fair flip?

# %%
n = 1000   # <- edit me
rng = np.random.default_rng(58)
independent = (rng.random((5000, n)) < 0.5).mean(axis=1)
one_flip = (rng.random(5000) < 0.5).astype(float)
copies = np.repeat(one_flip[:, None], n, axis=1).mean(axis=1)
print("independent: sd of the average", round(float(independent.std()), 4), "  sigma/sqrt(n)", round(0.5 / math.sqrt(n), 4))
print("copies:      sd of the average", round(float(copies.std()), 4))
show(f058._copies, seeds=30, length=1000, seed=58)

# %% [markdown]
# **What to notice.** The copies keep a standard deviation of `0.5` whatever `n` is. In the right panel every record is a flat line at 0 or 1.

# %% [markdown]
# ## Step 10: the variance ceiling and the tilted weights of Hoeffding's lemma
#
# The cell takes a law with three values, tilts it by `exp(t·z)`, and checks three facts from the lesson: the tilted mean equals the slope of `ψ`, the tilted variance stays under `(b−a)²/4`, and `ψ(t)` stays under `t²(b−a)²/8`.
#
# **Say it aloud:** "psi prime is the mean under the tilted weights; psi double prime is the variance under the tilted weights."
#
# **Predict first:** at `t = 0`, what are the weights? What is `ψ(0)`?

# %%
xs = [0.0, 1.0, 3.0]        # <- edit me: the possible values
ps = [1 / 2, 1 / 3, 1 / 6]  # <- edit me: their probabilities
mean = sum(x * q for x, q in zip(xs, ps))
zs = [x - mean for x in xs]
width = max(xs) - min(xs)


def psi(t):
    return math.log(sum(q * math.exp(t * z) for z, q in zip(zs, ps)))


for t in [-2.0, -1.0, 0.0, 1.0, 2.0]:
    raw = [q * math.exp(t * z) for z, q in zip(zs, ps)]
    weights = [w / sum(raw) for w in raw]
    m = sum(z * w for z, w in zip(zs, weights))
    v = sum(z * z * w for z, w in zip(zs, weights)) - m * m
    slope = (psi(t + 1e-5) - psi(t - 1e-5)) / 2e-5
    print(f"t = {t:5.1f}  weights {[round(w, 3) for w in weights]}  mean {m:7.4f}  slope of psi {slope:7.4f}  variance {v:.4f}  psi {psi(t):.4f}  parabola {t * t * width ** 2 / 8:.4f}")
    assert abs(m - slope) < 1e-6 and v <= width ** 2 / 4 and psi(t) <= t * t * width ** 2 / 8 + 1e-12
show(f058._hoeffding_lemma, xs=tuple(xs), ps=tuple(ps))

# %% [markdown]
# **What to notice.** At `t = 0` the weights are the original law and `ψ(0) = 0`. Positive `t` moves weight to the largest value, negative `t` to the smallest; the values themselves never change, so the variance ceiling `2.25` still applies. Edit `ps` to `[0.5, 0.0, 0.5]`: the variance at `t = 0` reaches the ceiling.

# %% [markdown]
# ## Step 11: choosing the best t, and all three bounds against the truth
#
# The cell tabulates the bound `exp(−ts + t²V/8)` for several `t`, checks the formula `t = 4s/V`, and then draws Markov, Chebyshev and Hoeffding beside the exact and the simulated tail.
#
# **Say it aloud:** "every positive t gives a true bound, so use the t that gives the smallest."
#
# **Predict first:** for `n = 100` and `eps = 0.1`, `s = 10` and `V = 100`. Which `t` is best, and what is the two-sided bound?

# %%
n, eps = 100, 0.1   # <- edit me
s, V = n * eps, n * 1.0
for t in [0.1, 0.2, 0.4, 0.6, 0.8]:
    print(f"t = {t:.1f}   bound {math.exp(-t * s + t * t * V / 8):.6f}")
best = 4 * s / V
print("best t:", best, "  one-sided bound:", round(math.exp(-2 * s * s / V), 6), "  two-sided:", round(2 * math.exp(-2 * s * s / V), 6))
print("exact two-sided tail for fair flips:", round(float(exact_tail(n, Fraction(eps).limit_denominator(1000))), 6))
show(f058._tail_optimise, n=n, eps=eps)
show(f058._bounds_vs_truth, eps=0.1, p=0.5, seed=58)   # <- edit me: eps

# %% [markdown]
# **What to notice.** The best `t` is `0.4` and the two-sided bound is `0.2707`, while the exact probability is `0.0569`. In the last picture every bound lies above the exact curve; Chebyshev's is the smallest bound near `n = 100` and Hoeffding's wins from `n = 200` on.

# %% [markdown]
# ## Step 12: from a bound to a sample size
#
# The cell computes the sufficient test-set size `ln(2M/δ)/(2ε²)` and the radius for a given `n`. The unrounded formulas are inverses; rounding the sample size up gives a radius no larger than requested.
#
# **Say it aloud:** "n at least log of two M over delta, divided by two epsilon squared."
#
# **Predict first:** `eps = delta = 0.05`, one model. Is the answer nearer 400, 700 or 2000? What does halving `eps` do?

# %%
eps = 0.05     # <- edit me: tolerance on the accuracy
delta = 0.05   # <- edit me: accepted failure probability
models = 1     # <- edit me: number of candidates fixed in advance
n_needed = math.ceil(math.log(2 * models / delta) / (2 * eps ** 2))
print("sufficient n:", n_needed)
print("check, bound at that n:", round(2 * models * math.exp(-2 * n_needed * eps ** 2), 5), "<=", delta)
print("radius at n = 1000:", round(math.sqrt(math.log(2 * models / delta) / 2000), 6))
assert 2 * models * math.exp(-2 * n_needed * eps ** 2) <= delta
show(f058._sample_size, delta=delta, mark=eps)

# %% [markdown]
# **What to notice.** `738`. Substituting it back gives a bound slightly under `0.05`. Set `models = 10` to get `1199`. Halving `eps` multiplies the unrounded requirement by 4; rounded counts grow by about that factor. Dividing `delta` by 10 adds only a few hundred.

# %% [markdown]
# ## Step 13: the best of many models
#
# The cell simulates many models with the same true accuracy and independent scores. It compares one model named in advance with the highest score. On shared questions, scores can have positive, zero or negative covariance; independence need not give the largest selection effect. The union bound does not need independence between models.
#
# **Say it aloud:** "selecting the best empirical candidate is a different experiment from evaluating one prespecified model."
#
# **Predict first:** 50 models, all with true accuracy `0.70`, 200 test questions. What will the average of the winning score be: `0.70`, `0.72` or `0.77`?

# %%
true_accuracy = 0.70   # <- edit me
n_test = 200           # <- edit me
models = 50            # <- edit me
rng = np.random.default_rng(58)
scores = rng.binomial(n_test, true_accuracy, size=(4000, models)) / n_test
print("one prespecified model, mean score:", round(float(scores[:, 0].mean()), 4))
print("best of", models, "models, mean score:", round(float(scores.max(axis=1).mean()), 4))
print("simultaneous Hoeffding radius:", round(math.sqrt(math.log(2 * models / 0.05) / (2 * n_test)), 4))
show(f058._best_of_many, true_accuracy=true_accuracy, n=n_test, models=models, seed=58)

# %% [markdown]
# **What to notice.** The winner averages about `0.77` although no model is better than `0.70`. The simultaneous radius, about `0.138`, is wide enough to cover that; the one-model radius was never proved for a model chosen by the data.

# %% [markdown]
# ## Step 14: every record has a last failure
#
# The cell finds, for each of many records, the last `n` at which its running average is at least `eps` from `1/2`, and compares with the geometric-series tail bound.
#
# **Say it aloud:** "the failure probabilities have a finite sum, so almost surely only finitely many failures occur."
#
# **Predict first:** with `eps = 0.1`, will any of 300 records still be outside the band after `n = 500`?

# %%
eps = 0.1       # <- edit me
records = 300   # <- edit me
rng = np.random.default_rng(58)
length = 5000
n_axis = np.arange(1, length + 1)
counts = np.cumsum(rng.random((records, length)) < 0.5, axis=1)
failure = np.abs(counts / n_axis - 0.5) >= eps - 1e-12
last = np.array([(np.nonzero(row)[0][-1] + 1) if row.any() else 0 for row in failure])
ratio = math.exp(-2 * eps ** 2)
print("latest last failure:", int(last.max()), "  median:", int(np.median(last)))
print("records failing after n = 500:", int(np.sum(last > 500)))
print("bound on P(any failure from n = 500 on), one record:", round(2 * ratio ** 500 / (1 - ratio), 6))
show(f058._last_failure, eps=eps, records=records, seed=58)

# %% [markdown]
# **What to notice.** Every record has a last failure (a last `n` at which it is on or outside the band), the latest at `n = 215`, and none fails after 500, where the bound for one record is `0.0046`. Make `eps` smaller, for example `0.05`: the last failures come later and the bound at 500 is no longer small.

# %% [markdown]
# ## Step 14A: standardize a four-mark average
#
# Enumerate the law of four independent fair marks, then locate the record with three successes. For iid observations with common mean μ and finite positive variance σ², the standard error of the average is σ/√n. It is the standard deviation of the average, not of one mark. A law assigns probabilities to events; listing point probabilities describes a discrete law, while a law with a density needs interval probabilities.
#
# **Say it aloud:** "subtract the population mean, then divide by the quantity sigma over root n."
#
# **Predict first:** will three successes give a standardized error of one, or one half?

# %%
from fractions import Fraction as F
from math import comb

n, p = 4, F(1, 2)
var_x = p * (1 - p)
var_average = var_x / n
sd_average = F(1, 4)
assert sd_average ** 2 == var_average
print("mean:", p, "Var(X):", var_x, "Var(average):", var_average, "sd(average):", sd_average)
law = {}
for k in range(n + 1):
    average = F(k, n)
    z = (average - p) / sd_average
    mass = F(comb(n, k), 2 ** n)
    law[z] = mass
    print("k =", k, "average =", average, "Z_4 =", z, "probability =", mass)
print("total mass:", sum(law.values()))
print("E[Z_4]:", sum(z * q for z, q in law.items()))
print("Var(Z_4):", sum(z * z * q for z, q in law.items()))
record_average = F(sum([1, 1, 1, 0]), n)
print("one record: average", record_average, "standardized", (record_average - p) / sd_average)
print("wrong: divide by sd of one flip:", (record_average - p) / F(1, 2))
show(f058._clt_standardized)

# %% [markdown]
# **What to notice.** The mean of the standardized law is zero and its variance is one: ((−2)²×1 + (−1)²×4 + 0²×6 + 1²×4 + 2²×1)/16 = (4+4+0+4+4)/16 = 1. The five probability masses did not change when their horizontal positions changed. Dividing by the spread of one observation gives the wrong value one half.

# %% [markdown]
# ## Step 14B: read the CDF statement
#
# The iid CLT assumes a fixed common law, mutual independence and finite positive variance. For each fixed real z, P(Z_n ≤ z) tends to the standard normal CDF Φ(z). We state and test this theorem; we do not prove it. A general proof needs tools such as characteristic functions and a limit theorem for transforms that the course has not taught. A CDF assigns probability to everything at or below its threshold.
#
# **Say it aloud:** "the limit concerns distribution functions across possible records."
#
# **Predict first:** does mean zero and variance one force the four-mark law to be normal?

# %%
from fractions import Fraction as F
from math import comb, erf, sqrt

def Phi(z):
    return (1 + erf(z / sqrt(2))) / 2

law = {k - 2: F(comb(4, k), 16) for k in range(5)}
for threshold in (0, 1):
    exact = sum(q for z, q in law.items() if z <= threshold)
    print("z =", threshold, "F_4(z) =", exact, "Phi(z) =", f"{Phi(threshold):.6f}")
print("mass at zero:", law[0], "standard normal mass at zero:", 0)
try:
    constant_standardized = (1.0 - 1.0) / sqrt(0.0 / 4)
except ZeroDivisionError as error:
    print(type(error).__name__ + ":", error)

# %% [markdown]
# **What to notice.** The four-mark CDF at zero is 11/16, not 1/2; its point mass at zero is 3/8. These refute the proposed finite-sample equality. The caught division error also shows why positive variance is required. One observed record does not become a probability distribution.

# %% [markdown]
# ## Step 14C: find the two normal quantiles
#
# Compute Φ with math.erf, then solve Φ(z)=q by halving a bracket. For 0 < q < 1, the q-quantile of a continuous, strictly increasing CDF F is the location z_q with F(z_q)=q. Here F=Φ. For a central area 0.95, each excluded tail is 0.025 and the right CDF endpoint is 0.975.
#
# To connect the integrals, keep z fixed and integrate over x. Split at zero: Φ(z)=1/2+∫₀ᶻ exp(−x²/2)/√(2π) dx. Substitute t=x/√2, so dx=√2 dt and the endpoints become 0 and z/√2. The exponent becomes −t² and the coefficient becomes 1/√π. Thus the integral is half of erf(z/√2), giving Φ(z)=(1+erf(z/√2))/2.
#
# For c ≥ 0, subtract CDFs and use symmetry: P(−c ≤ Z ≤ c)=Φ(c)−Φ(−c)=2Φ(c)−1. Substitute the formula above: 2×(1+erf(c/√2))/2−1=(1+erf(c/√2))−1=erf(c/√2). For c < 0 the event is empty, so this central-area formula does not apply.
#
# **Say it aloud:** "for a nonnegative endpoint c, central area equals twice capital phi of c minus one."
#
# **Predict first:** is Φ(1.96) about 0.95 or 0.975?

# %%
import math

def Phi(z):
    return (1 + math.erf(z / math.sqrt(2))) / 2

def quantile(q):
    lo, hi = 0.0, 3.0
    assert Phi(lo) < q < Phi(hi)
    for _ in range(40):
        mid = (lo + hi) / 2
        if Phi(mid) < q:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

for z in (1.96, 0.84):
    u = z / math.sqrt(2)
    e = math.erf(u)
    print(f"z={z:.2f}: z/sqrt(2)={u:.6f}, erf={e:.6f}, Phi={Phi(z):.6f}")
print(f"central area at 1.96: {Phi(1.96) - Phi(-1.96):.6f}")
print(f"wrong central area (one CDF value): {Phi(1.96):.6f}")
for q in (0.975, 0.8):
    z = quantile(q)
    print(f"q={q:.3f}: quantile={z:.6f}, CDF error < 1e-10: {abs(Phi(z) - q) < 1e-10}")
print(f"P(Z > -0.84): {1 - Phi(-0.84):.6f}")
central_cutoff = 1.96  # <- edit me
cdf_cutoff = 0.84  # <- edit me
show(f058._clt_normal_areas, central=central_cutoff, quantile=cdf_cutoff)

# %% [markdown]
# **What to notice.** The quantiles are about 1.959964 and 0.841621. Rounding to 1.96 and 0.84 produces the planning constants. The final probability print uses the complement rule 1−Φ(−0.84); compare it with Φ(0.84) above to check symmetry. The figure's central area and left-of-cutoff area describe different events. Keep central_cutoff nonnegative when editing it. Changing its cutoffs changes their probabilities; the quantile calculation above remains the reference.

# %% [markdown]
# ## Step 14D: check exact binomial events
#
# Keep probabilities and event comparisons rational. Compare the central interval with a right tail separately for n=5,30,200. A squared comparison keeps roots out of the exact side; the right-tail check also keeps its sign condition.
#
# At n=5 and p=1/2, multiply the numerator and denominator of (K/5−1/2)/√(1/20) by five. This gives (K−5/2)/(5√(1/20))=(K−5/2)/√(5/4). The central event therefore tests (K−5/2)² ≤ (49/25)²(5/4)=2401/500=4.802. For K=0,1,2,3,4,5 the squared deviations are 6.25,2.25,0.25,0.25,2.25,6.25. Only counts 1,2,3,4 pass. The right-tail event Z_n ≥ 3 includes equality: say "at or beyond three standard errors."
#
# **Say it aloud:** "an approximation error is different from simulation noise."
#
# **Predict first:** will the rare-success right tail be as accurate as the central area?

# %%
from fractions import Fraction as F
from math import comb, erf, sqrt

def Phi(z):
    return (1 + erf(z / sqrt(2))) / 2

normal_centre = Phi(1.96) - Phi(-1.96)
normal_tail = 1 - Phi(3)
print(f"normal central={normal_centre:.6f}, normal right tail={normal_tail:.6f}")
print("p     n   exact central   abs central error   exact right tail   tail/normal   total mass")
for p in (F(1, 2), F(1, 20)):
    for n in (5, 30, 200):
        masses = [comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]
        variance_sum = n * p * (1 - p)
        central = F(0)
        tail = F(0)
        for k, mass in enumerate(masses):
            centred_sum = k - n * p
            if centred_sum ** 2 <= F(49, 25) ** 2 * variance_sum:
                central += mass
            if centred_sum >= 0 and centred_sum ** 2 >= 9 * variance_sum:
                tail += mass
        assert sum(masses) == 1
        central_error = abs(float(central) - normal_centre)
        print(f"{str(p):<4} {n:>3}   {float(central):.6f}        {central_error:.6f}            {float(tail):.6f}           {float(tail) / normal_tail:5.2f}         {sum(masses)}")
        if n == 5:
            print("  exact fractions:", central, tail)

# %% [markdown]
# **What to notice.** For p=1/20, the right tail at n=200 is still about 1.97 times the normal estimate. Its central absolute error rises from about 0.010776 at n=30 to 0.017148 at n=200, whereas the fair-mark errors decrease at all three sizes. The errors are computed before rounding and displayed to six decimals. Crossing the normal probability does not by itself mean the approximation worsened. Exact rational arithmetic leaves no simulation uncertainty on the binomial side. No finite-sample rate or sample-size cutoff follows from the stated CLT alone.

# %% [markdown]
# ## Step 14E: test uniform, exponential and Bernoulli means
#
# Each row of the draw table is one independent record; mean(axis=1) produces one average per row. Subtract the known model mean and divide by its standard error. The empirical CDF counts the fraction of records at or below a threshold.
#
# Why 20_003 repeats? A share is an integer count divided by repeats. With 20_000 repeats, 10010/20000=0.5005 is exactly halfway between two three-decimal displays. An odd denominator cannot equal a halfway value (2j+1)/2000; primality is unnecessary. The rounding_margins check confirms a distance greater than 1e-8 from those boundaries. It checks the display, not simulation accuracy or identical samples on every processor. Step 14F uses 5003 repeats for the same reason.
#
# **Say it aloud:** "n changes the law of an average; repeats changes the precision of the simulation."
#
# **Predict first:** will exponential observations themselves become symmetric when n increases?

# %%
import math
import numpy as np

def Phi(z):
    return (1 + math.erf(z / math.sqrt(2))) / 2

rng = np.random.default_rng(580)
repeats = 20_003  # <- edit me
rounding_margins = []
print(f"normal targets: F(1)={Phi(1):.3f}, central={Phi(1.96) - Phi(-1.96):.3f}")
print("law          n   share Z_n <= 1   share |Z_n| <= 1.96")
for name, mu, variance in (("uniform", 0.5, 1 / 12), ("exponential", 1.0, 1.0), ("Bernoulli", 0.3, 0.21)):
    for n in (5, 30, 200):
        if name == "uniform":
            draws = rng.uniform(0.0, 1.0, size=(repeats, n))
        elif name == "exponential":
            draws = rng.exponential(scale=1.0, size=(repeats, n))
        else:
            draws = rng.binomial(1, 0.3, size=(repeats, n))
        averages = draws.mean(axis=1)
        z = (averages - mu) / math.sqrt(variance / n)
        shares = [float(np.mean(z <= 1)), float(np.mean(np.abs(z) <= 1.96))]
        for share in shares:
            rounding_margins.append(abs(share - (math.floor(1000 * share) + 0.5) / 1000))
        print(f"{name:<11} {n:>3}        {shares[0]:.3f}                {shares[1]:.3f}")
print("every share is > 1e-8 from a three-decimal rounding boundary:", min(rounding_margins) > 1e-8)
plot_repeats = 20_003  # <- edit me
show(f058._clt_three_laws, repeats=plot_repeats)

# %% [markdown]
# **What to notice.** The observations retain their input law. Their standardized averages have CDFs closer to normal in the larger-n panels. Printed probabilities are rounded to three decimals; the code checks a distance greater than 1e-8 from the rounding boundary. These finite checks are not a proof. Change repeats to study simulation noise while leaving n fixed.

# %% [markdown]
# ## Step 14F: test a Cauchy counterexample
#
# A standard Cauchy draw has density 1/[π(1+x²)] and no finite mean or variance. Its centre of symmetry is zero. The cited same-law result says its independent averages are again standard Cauchy; we state that fact without proving it. It implies a probability of exactly one half inside [-1,1] at every n. We plot unstandardized averages because the CLT's population standard error is undefined.
#
# Check the CDF F(x)=1/2+arctan(x)/π. Set y=arctan(x), so tan(y)=x. Differentiation gives (1+tan²(y))y′=1, hence y′=1/(1+x²). Thus F′(x)=1/[π(1+x²)], the density, and the limits of arctan at −∞ and +∞ give CDF limits zero and one. Since tan(π/4)=1, arctan(1)=π/4 and F(1)=3/4. Odd symmetry gives F(−1)=1/4, so their difference is 1/2. Python's math.atan is arctan with its angle returned in radians.
#
# **Say it aloud:** "a finite record has an arithmetic average even when its population has no mean."
#
# **Predict first:** will the fraction of averages inside [-1,1] approach one?

# %%
import math
import numpy as np

rng = np.random.default_rng(581)
repeats = 5003
rounding_margins = []
print("     n   Cauchy share |average| <= 1")
for n in (1, 5, 30, 200, 2000):
    averages = rng.standard_cauchy(size=(repeats, n)).mean(axis=1)
    share = float(np.mean(np.abs(averages) <= 1))
    rounding_margins.append(abs(share - (math.floor(1000 * share) + 0.5) / 1000))
    print(f"{n:>6}                 {share:.3f}")
path = np.random.default_rng(58).standard_cauchy(10_000)
running = np.cumsum(path) / np.arange(1, len(path) + 1)
print("one Cauchy record, running averages:")
for n in (5, 30, 200, 2000, 10_000):
    value = float(running[n - 1])
    rounding_margins.append(abs(value - (math.floor(100 * value) + 0.5) / 100))
    print(f"n={n:>5}: {value:.2f}")
print("every printed simulation value is > 1e-8 from its rounding boundary:", min(rounding_margins) > 1e-8)
print("Cauchy P(|X| <= 1):", (0.5 + math.atan(1) / math.pi) - (0.5 + math.atan(-1) / math.pi))
show(f058._clt_cauchy)

# %% [markdown]
# **What to notice.** The fractions stay near one half, and the running path moves away again after getting close to zero. The figure's vertical scale is linear between -1 and 1 and logarithmic beyond them, so large excursions remain visible. A finite simulation supports the same-law fact; it cannot prove a claim about every future n. This example also lacks a finite mean; not every infinite-variance law shares all its properties.

# %% [markdown]
# ## Step 14G: distinguish limits from finite-sample bounds
#
# Chebyshev and Hoeffding bound a fixed raw-error event for every n under their assumptions. The weak law makes that fixed-error probability tend to zero. The CLT instead keeps a standardized threshold fixed, so its raw radius shrinks as sigma/root(n). The strong law concerns almost every entire path.
#
# Here the marks are iid. More generally, the Chebyshev average bound σ²/(nε²), for ε>0, needs a common mean and variances bounded by finite σ², with independence or zero covariance between distinct observations. The final column uses the central-area identity from Step 14C: for c≥0, 2Φ(c)−1=erf(c/√2), here with c=1.96.
#
# **Say it aloud:** "a finite-sample upper bound is not a normal approximation."
#
# **Predict first:** does the last table column concern the same event as the fixed-error columns?

# %%
from fractions import Fraction as F
from math import comb, erf, exp, sqrt

p, eps = F(1, 2), F(1, 10)
print("n   sd(average)^2   exact fixed-error tail   Chebyshev   Hoeffding   normal at 1.96 SE")
for n in (5, 30, 200):
    variance = p * (1 - p) / n
    exact = sum((F(comb(n, k), 2 ** n) for k in range(n + 1) if abs(F(k, n) - p) >= eps), F(0))
    chebyshev = min(F(1), variance / eps ** 2)
    hoeffding = min(1.0, 2 * exp(-2 * n * float(eps ** 2)))
    print(f"{n:<3} {str(variance):>10}            {float(exact):.6f}           {float(chebyshev):.6f}    {hoeffding:.6f}       {erf(1.96 / sqrt(2)):.6f}")
    assert exact <= chebyshev
    assert float(exact) <= hoeffding

# %% [markdown]
# **What to notice.** No. At n=200, the fixed-error tail is about 0.005685, below both proved bounds. The normal 0.950004 refers to a central interval whose radius is 1.96 standard errors. The exact central probability in step 14D is about 0.944034. The next planning step uses the rounded quantiles from 14C; its approximation still needs checking for the chosen model and event.

# %% [markdown]
# ## Step 15: how many test examples, how many seeds
#
# The cell computes the planning numbers of the lesson's "Thinking like a researcher" section and draws the detection curves. For the accuracy comparison, assume separate independent iid question samples. For the seed comparison, assume iid scores within each method and independent samples between methods, with `sigma > 0` and `gap > 0`. With paired seeds of covariance `c`, use `Var(D) = 2(sigma² − c)/n` instead.
#
# **Say it aloud:** "for independent samples, the standard error of a difference is the square root of the sum of the individual-observation variances over n; the difference stands out when it is a few standard errors."
#
# **Predict first:** two models with true accuracies `0.80` and `0.82`. Roughly how many test questions per model make the difference equal to two standard errors: 300, 3,000 or 30,000?

# %%
p1, p2 = 0.80, 0.82   # <- edit me: the two true accuracies
sigma, gap = 1.0, 1.0  # <- edit me: seed-to-seed standard deviation and true difference between methods
d = p2 - p1
variance_sum = p1 * (1 - p1) + p2 * (1 - p2)
print("test questions per model for d = 2 SE:", math.ceil(4 * variance_sum / d ** 2 - 1e-6))
print("test questions per model for about 80% detection:", math.ceil(2.8 ** 2 * variance_sum / d ** 2 - 1e-6))
print("test questions per model, Hoeffding guarantee:", math.ceil(2 * math.log(40) / d ** 2))
print("seeds per method for d = 2 SE:", math.ceil(8 * sigma ** 2 / gap ** 2 - 1e-6))
print("seeds per method for about 80% detection:", math.ceil(2 * 2.8 ** 2 * sigma ** 2 / gap ** 2 - 1e-6))
show(f058._how_many, p1=p1, d=d, sigma=sigma, gap=gap, seed=58)

# %% [markdown]
# **What to notice.** About `3,076` questions for two standard errors, `6,029` for 80 percent detection and `18,445` for the guarantee; `8` and `16` seeds for a difference of one standard deviation. Halve the difference (`p2 = 0.81`, or `gap = 0.5`) and every requirement is multiplied by about four: the unrounded Hoeffding requirement grows by exactly four, while its integer counts go from `18,445` to `73,778` (`4 × 18,445 = 73,780`). The `d = 2 SE` seed counts go from `8` to `32`. The accuracy requirement grows a little more (`3,076` to `12,556`, about `4.08`), because `p2(1 − p2)` grows as `p2` moves toward `0.80`. The 80-percent seed count goes from `16` to `63`, because each count is rounded up.

# %% [markdown]
# ## Try it 1
#
# A nonnegative variable has mean 3. Bound `P(Z ≥ 12)`. Then give a law with mean 3 for which the bound is exact. Work it on paper, then run the answer cell.

# %%
bound = Fraction(3, 12)
law = {0: Fraction(3, 4), 12: Fraction(1, 4)}
print("Markov bound:", bound)
print("law", law, "has mean", sum(z * q for z, q in law.items()), "and P(Z >= 12) =", law[12])
assert sum(z * q for z, q in law.items()) == 3 and law[12] == bound

# %% [markdown]
# **Worked answer.** `P(Z ≥ 12) ≤ 3/12 = 1/4` (exercise 1). The law with `P(Z=12) = 1/4` and `P(Z=0) = 3/4` has mean `12 × 1/4 = 3` and attains the bound, so the bound cannot be improved from the mean alone.

# %% [markdown]
# ## Try it 2
#
# Five fair flips. Find the exact probability that the average is at least `3/10` from `1/2`, and the Chebyshev and Hoeffding bounds.

# %%
exact = exact_tail(5, Fraction(3, 10))
chebyshev = Fraction(1, 4) / (5 * Fraction(3, 10) ** 2)
hoeffding = 2 * math.exp(-2 * 5 * 0.09)
print("exact:", exact, " Chebyshev:", chebyshev, " Hoeffding:", round(hoeffding, 6))
assert exact == Fraction(3, 8) and chebyshev == Fraction(5, 9)

# %% [markdown]
# **Worked answer.** The counts `k = 0, 1, 4, 5` qualify: `(1 + 5 + 5 + 1)/32 = 3/8`. Chebyshev gives `5/9`, Hoeffding `2e^(−0.9) ≈ 0.813`. Both are above `3/8`; Chebyshev's is the smaller at this `n`.

# %% [markdown]
# ## Try it 3
#
# Scores lie in `[−1, 1]`. How many independent observations make the average within `0.1` of its mean with failure probability at most `0.01`, by Hoeffding?

# %%
width, eps, delta = 2.0, 0.1, 0.01
n_needed = math.ceil(width ** 2 * math.log(2 / delta) / (2 * eps ** 2))
print("n =", n_needed, "  bound at that n:", round(2 * math.exp(-2 * n_needed * eps ** 2 / width ** 2), 6))
assert 2 * math.exp(-2 * n_needed * eps ** 2 / width ** 2) <= delta

# %% [markdown]
# **Worked answer.** The interval has length 2, so the bound is `2exp(−2nε²/4) = 2exp(−nε²/2)` and `n ≥ 2 ln(2/δ)/ε² = 2 ln(200)/0.01 ≈ 1059.7`, so `n = 1060` (exercise 7's formula).

# %% [markdown]
# ## Try it 4
#
# Each of 1,000 test rows is one of 100 independent fair right/wrong marks repeated 10 times. What is the standard deviation of the average? Simulate it.

# %%
rng = np.random.default_rng(58)
unique = (rng.random((20_000, 100)) < 0.5).astype(float)
duplicated = np.repeat(unique, 10, axis=1)
sd = float(duplicated.mean(axis=1).std())
print("rows:", duplicated.shape[1], "  sd of the average:", round(sd, 4), "  0.5/sqrt(100):", 0.05, "  0.5/sqrt(1000):", round(0.5 / math.sqrt(1000), 4))
assert abs(sd - 0.05) < 0.002

# %% [markdown]
# **Worked answer.** The average of the 1,000 rows equals the average of the 100 independent marks, so its standard deviation is `0.5/√100 = 0.05`, not `0.5/√1000 ≈ 0.0158`. Count independent units, not rows.

# %% [markdown]
# ## Try it 5
#
# Model B scores `0.721` and model A `0.713`, on separate independent samples of 1,000 iid test questions each. How many standard errors is the difference? For planning, assume these observed accuracies equal the true accuracies. How many questions per model would then make the true effect two standard errors?

# %%
acc_a, acc_b, n = 0.713, 0.721, 1000
variance_sum = acc_a * (1 - acc_a) + acc_b * (1 - acc_b)
se = math.sqrt(variance_sum / n)
print("difference:", round(acc_b - acc_a, 4), "  standard error:", round(se, 4), "  ratio:", round((acc_b - acc_a) / se, 2))
print("questions per model for 2 SE:", math.ceil(4 * variance_sum / (acc_b - acc_a) ** 2))
assert (acc_b - acc_a) / se < 1

# %% [markdown]
# **Worked answer.** The difference `0.008` is `0.4` standard errors (`0.0201`), so this evaluation cannot separate the two models. About `25,000` questions per model would be needed for two standard errors if the true accuracies were `0.713` and `0.721`. The observed difference does not establish that true effect; these are conditional planning estimates.

# %% [markdown]
# ## Try it 6: check a moving tail
#
# Build an exact binomial CDF with rational p. Use p=1/20 and n=5,30,200 to find the chance of no successes. Compare to the direct normal approximation; test cutoffs -1 and n as boundaries.
#
# **Say it aloud:** "the same count cutoff is a different standardized threshold at each sample size."
#
# **Predict first:** must the relative error fall as n grows? Write your answer before opening the worked answer cell below.

# %%
from fractions import Fraction as F
from math import comb, erf, sqrt

def binomial_cdf(n, p, cutoff):
    return sum((comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1) if k <= cutoff), F(0))

def Phi(z):
    return (1 + erf(z / sqrt(2))) / 2

p = F(1, 20)  # <- edit me: keep 0 < p < 1
for n in (5, 30, 200):
    cutoff = 0
    exact = binomial_cdf(n, p, cutoff)
    assert exact == (1 - p) ** n
    z = float(cutoff - n * p) / sqrt(float(n * p * (1 - p)))
    normal = Phi(z)
    print(f"n={n:>3}: exact P(K=0)={float(exact):.6f}, normal={normal:.6f}, normal/exact={normal / float(exact):.3f}")
    assert binomial_cdf(n, p, -1) == 0
    assert binomial_cdf(n, p, n) == 1
print("endpoint checks and all-failures product checks:", True)

# %% [markdown]
# **What to notice / worked answer.** Multiply the binomial count by each record's probability, then sum counts at or below the cutoff. At zero this is also the independent product (1-p)^n, which the assertions check. Subtract np from the cutoff and divide by sqrt(np(1-p)) before calling Φ. With n=200 the normal estimate is about 16.787 times the exact answer. The threshold is -sqrt(np/(1-p)); it moves into the tail, whereas the CLT statement fixes a standardized threshold. No relative-error guarantee follows from that statement. The two boundary checks verify probabilities zero and one.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/06_probability/058_concentration_and_laws_of_large_numbers.md) and work its "More practice, fully worked" section on paper.
