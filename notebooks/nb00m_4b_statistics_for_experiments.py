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
# # Notebook 0m-4B: Statistics for experiments, one idea at a time
#
# Companion to [Math 4B: Statistics for experiments, one idea at a time](../tutorial/00_math_foundations_4b_statistics_for_experiments.md).
# The lesson's code is `code/math/stats_steps.py`. Besides the unit transcripts the lesson quotes, it holds one small typed function per idea: `mean`, `deviations`, `variance`, `std`, `standard_error`, `mean_interval`, `coverage`, `normal_proportion_interval`, `wilson_interval`, `exact_coverage`, `bootstrap_means`, `percentile_interval`, `unpaired_se`, `paired_differences`, `sign_test_p`, `mcnemar_exact_p`, `family_false_alarm`, `bonferroni`, `holm`, `cohens_dz`, and the small real experiment of unit 4B.1 (`lesson_scores`, `make_points`, `train_and_test`). This notebook imports that file (nothing is copied) and calls those functions with numbers you can change.
#
# **What you can tinker with**
# - the five scores of the hand example: mean, deviations, variance with `n` and with `n − 1`, standard deviation, standard error and the interval (4B.2 to 4B.8)
# - the number of simulated samples in the coverage experiment, with the intervals and the coverage by sample size plotted (4B.8 and the Do block)
# - `k` and `n` of a Wilson interval, drawn against the normal interval (4B.9, 4B.10)
# - the bootstrap resample count, with the histogram of resampled means (4B.11, 4B.12)
# - the two methods' per-seed scores, compared unpaired and paired, plotted with the lines that join each seed's pair (4B.13)
# - the sign test, counted exactly pattern by pattern (4B.14)
# - a McNemar table (4B.15)
# - the p-values fed to Bonferroni and to Holm (4B.17, 4B.18)
# - the seed count per study in the power simulation (4B.20)
#
# Each statistic is computed with a plain loop first, then with the lesson's function, then with NumPy or SciPy, and the results are compared.
#
# Every value you can change is marked `# <- edit me`. Change it and re-run that cell (`Shift+Enter`).
#
# **Run time:** under ten seconds on a laptop CPU. Nothing is written to disk. Every random draw uses a fixed seed, so the numbers repeat.
#
# **How to use each step.** Before each code cell there is a plain-words description, a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper *before* you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code
#
# The first two lines tell Python where the lesson's script lives. `import stats_steps as st` loads the file and gives it the short name `st`.
#
# **Say it aloud:** "import stats-steps as s t": "load the file; I will call its functions as `st.something`."
#
# **Predict first:** the lesson's experiment trains two methods, A and B, on eight seeds each and counts right answers out of 200. Will the eight scores of one method be equal?

# %%
import sys
sys.path.insert(0, "../code/math")     # the lesson's script lives here

import math
import random
import statistics

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import stats_steps as st
# %matplotlib inline

LESSON_A, LESSON_B = st.lesson_scores()            # unit 4B.1: really trains both methods on seeds 0..7
print("method A, seeds 0..7:", LESSON_A)
print("method B, seeds 0..7:", LESSON_B)
print("units the lesson runs:", ", ".join(st.UNITS))

# %% [markdown]
# **What to notice.** Same method, same data, eight different seeds: eight different scores. That spread is the reason this lesson exists. `st.lesson_scores()` re-trains the sixteen small models here; they are the numbers the lesson uses from unit 4B.13 on.

# %% [markdown]
# ## 4B.2 The mean: add, then divide by the count
#
# The **mean** of a list is its sum divided by how many numbers it has. In symbols `x̄ = (1/n) Σ x_i`. The bar over the x means "mean of".
#
# **Say it aloud:** `x̄` is "x bar". "x bar equals one over n times the sum of x sub i."
#
# **Predict first:** the running total after each score, then the mean. Must the mean lie between the smallest and the largest score?

# %%
scores = [70, 74, 68, 77, 71]          # <- edit me: the five scores of the hand example (questions right out of 100)

total = 0
for score in scores:
    total = total + score
    print(f"  add {score} -> running total {total}")
n = len(scores)
mean = total / n
print(f"n = {n}   total = {total}   mean = {total} / {n} = {mean}")
print(f"lesson's st.mean: {st.mean(scores)}   statistics.fmean: {statistics.fmean(scores)}   NumPy np.mean: {np.mean(scores)}")
print(f"smallest {min(scores)} <= mean {mean} <= largest {max(scores)}: {min(scores) <= mean <= max(scores)}")

# %% [markdown]
# **What to notice.** Four routes, one number. The mean always lies between the smallest and the largest value; if yours does not, the count or the total is wrong.

# %% [markdown]
# ## 4B.3 Deviations: how far each score is from the mean
#
# A **deviation** is one score minus the mean. Positive: above the mean. Negative: below. The deviations of any list add to zero, because the mean is the balance point.
#
# **Say it aloud:** `x_i − x̄` is "x sub i minus x bar": "the deviation of score i".
#
# **Predict first:** the five deviations, and their sum.

# %%
running = 0.0
for score in scores:
    deviation = score - mean
    running = running + deviation
    print(f"  {score} - {mean} = {deviation:+.4f}   running sum of deviations {running:+.4f}")
print(f"lesson's st.deviations: {st.deviations(scores)}")
print(f"NumPy: np.array(scores) - np.mean(scores) = {np.array(scores) - np.mean(scores)}   sum = {np.sum(np.array(scores) - np.mean(scores)):.4f}")

# %% [markdown]
# **What to notice.** The sum of the deviations is zero (or a float a hair away from zero if you edit in awkward decimals). So "the average deviation" is useless as a measure of spread: it is always zero. The next step squares the deviations to remove the signs.

# %% [markdown]
# ## 4B.4 and 4B.5 Variance and standard deviation: divide by n, or by n − 1
#
# Square each deviation, add the squares, then divide. Dividing by `n` gives the variance *of this list*. Dividing by `n − 1` gives the **sample variance** `s²`: the estimate of the spread of the wider world the list was drawn from. Sample variance and sample SD need at least two observations: `n − 1` is zero for one observation. The deviations sum to zero, so after `n − 1` are known, the last is forced to equal minus their sum. The **standard deviation** is the square root of the variance, which puts it back in the units of the scores. In NumPy the choice is the argument `ddof` ("delta degrees of freedom"): the divisor is `n − ddof`.
#
# **Say it aloud:** `s² = Σ (x_i − x̄)² / (n − 1)` is "s squared equals the sum of the squared deviations, over n minus one."
#
# **Predict first:** the squares, their sum, and both variances. Which of the two is larger, always?

# %%
sum_of_squares = 0.0
for score in scores:
    deviation = score - mean
    sum_of_squares = sum_of_squares + deviation * deviation
    print(f"  deviation {deviation:+.4f}   squared {deviation * deviation:.4f}   running sum of squares {sum_of_squares:.4f}")
variance_n = sum_of_squares / n
variance_n1 = sum_of_squares / (n - 1)
print(f"divide by n     = {n}: variance {variance_n:.4f}   SD {math.sqrt(variance_n):.4f}")
print(f"divide by n - 1 = {n - 1}: variance {variance_n1:.4f}   SD {math.sqrt(variance_n1):.4f}")
print(f"lesson:  st.variance(ddof=0) = {st.variance(scores, 0):.4f}   st.variance(ddof=1) = {st.variance(scores, 1):.4f}   st.std = {st.std(scores):.4f}")
print(f"NumPy:   np.var(ddof=0)      = {np.var(scores, ddof=0):.4f}   np.var(ddof=1)      = {np.var(scores, ddof=1):.4f}   np.std(ddof=1) = {np.std(scores, ddof=1):.4f}")
print(f"trap:    np.std(scores) with no ddof = {np.std(scores):.4f}   (NumPy's default divides by n)   statistics.stdev = {statistics.stdev(scores):.4f} (divides by n - 1)")

# %% [markdown]
# **What to notice.** The `n − 1` version is always the larger one, and the gap matters most for short lists. `np.std` and `np.var` divide by `n` unless you pass `ddof=1`; `statistics.stdev` divides by `n − 1`. Two libraries, two defaults: always say which you used.

# %% [markdown]
# ### Why n − 1: a simulation
#
# Draw many small samples from a world whose true variance is known. Compute both variances for each sample and average them. The version whose average lands on the truth is the unbiased one.
#
# **Say it aloud:** "on average, dividing by n underestimates the true variance; dividing by n minus one does not."
#
# **Predict first:** with samples of size 5, by what factor does the divide-by-n version fall short? (Hint: `(n − 1) / n`.)

# %%
sample_size = 5                        # <- edit me: runs per pretend experiment (2 or more)
n_samples = 20000                      # <- edit me: how many pretend experiments
true_sigma = 5.0                       # <- edit me: the true standard deviation of the world

rng = random.Random(0)
sum_n, sum_n1 = 0.0, 0.0
for _ in range(n_samples):
    sample = [rng.gauss(70.0, true_sigma) for _ in range(sample_size)]
    sum_n = sum_n + st.variance(sample, 0)
    sum_n1 = sum_n1 + st.variance(sample, 1)
print(f"true variance: {true_sigma ** 2:.3f}")
print(f"average of divide-by-n variances:       {sum_n / n_samples:.3f}   ratio to truth {sum_n / n_samples / true_sigma ** 2:.3f}   "
      f"(n - 1)/n = {(sample_size - 1) / sample_size:.3f}")
print(f"average of divide-by-(n - 1) variances: {sum_n1 / n_samples:.3f}   ratio to truth {sum_n1 / n_samples / true_sigma ** 2:.3f}")
draws = np.random.default_rng(0).normal(70.0, true_sigma, size=(n_samples, sample_size))
print(f"NumPy, its own random stream: ddof=0 average {np.var(draws, axis=1, ddof=0).mean():.3f}   ddof=1 average {np.var(draws, axis=1, ddof=1).mean():.3f}")

# %% [markdown]
# **What to notice.** The divide-by-`n` average falls short of the truth by close to the factor `(n − 1)/n`; the divide-by-`(n − 1)` average sits near the truth. The deviations are measured from the sample's own mean, which is by construction the point closest to the sample, so they come out a little too small; `n − 1` repays exactly that. The NumPy line uses a different random stream, so its digits differ slightly while the conclusion is the same.

# %% [markdown]
# ## 4B.6 to 4B.8 The standard error, and an interval around the mean
#
# The **standard error** of the mean is `s / √n`: how much the *mean* would move if the whole experiment were repeated. It is smaller than the SD, which says how much *one run* moves. An interval is `mean ± multiplier × SE`. The multiplier 1.96 comes from the normal curve; with few runs the honest multiplier is the larger Student **t** value for `n − 1` degrees of freedom.
#
# **Say it aloud:** "the standard error is s over root n." "The interval is x bar plus or minus one point nine six standard errors."
#
# **Predict first:** the SE of the five scores, then both intervals. Which is wider?

# %%
s = math.sqrt(variance_n1)
se = s / math.sqrt(n)
t_multiplier = float(stats.t.ppf(0.975, n - 1))
print(f"s = {s:.4f}   sqrt(n) = {math.sqrt(n):.4f}   SE = s / sqrt(n) = {se:.4f}")
print(f"lesson's st.standard_error: {st.standard_error(scores):.4f}   SciPy stats.sem: {stats.sem(scores):.4f}   "
      f"NumPy: np.std(ddof=1) / np.sqrt(n) = {np.std(scores, ddof=1) / np.sqrt(n):.4f}")
for name, multiplier in (("z", 1.96), (f"t, {n - 1} degrees of freedom", t_multiplier)):
    half = multiplier * se
    print(f"  {name}: multiplier {multiplier:.3f}   half-width {multiplier:.3f} * {se:.4f} = {half:.3f}   "
          f"interval {mean - half:.2f} to {mean + half:.2f}")
low, high = st.mean_interval(scores, 1.96)
print(f"lesson's st.mean_interval(scores, 1.96): {low:.2f} to {high:.2f}")
print(f"the t interval is wider by the factor {t_multiplier / 1.96:.2f}")

# %% [markdown]
# **What to notice.** The SE is the SD divided by `√n`: to halve it you need four times as many runs. The t interval is wider than the z interval, and the gap grows as `n` falls. The next cell measures which of the two keeps the "95%" promise.

# %% [markdown]
# ## 4B.8 Checking coverage by simulation
#
# "95% interval" is a promise about the recipe: repeat the whole experiment many times, and about 95 in 100 of the intervals should contain the true mean. A simulation can check the promise, because in a simulation the true mean is known. `st.coverage(n, multiplier, experiments, seed)` draws `experiments` samples of `n` runs each, builds the interval for each sample, and returns the share that contain the truth.
#
# **Say it aloud:** "coverage is the share of intervals that contain the true value."
#
# **Predict first:** with 5 runs per experiment and the multiplier 1.96, is the coverage above or below 0.95? And with the t multiplier?

# %%
n_simulated = 4000                     # <- edit me: number of simulated samples (pretend experiments) per row
sizes = [3, 5, 8, 10, 30, 100]         # <- edit me: runs per experiment
seed = 0                               # <- edit me

coverage_z, coverage_t = [], []
print(f"{'n':>4}  {'z = 1.96':>9}  {'t multiplier':>12}  {'t coverage':>10}")
for size in sizes:
    t_mult = float(stats.t.ppf(0.975, size - 1))
    coverage_z.append(st.coverage(size, 1.96, n_simulated, seed))
    coverage_t.append(st.coverage(size, t_mult, n_simulated, seed))
    print(f"{size:>4}  {coverage_z[-1]:>9.4f}  {t_mult:>12.3f}  {coverage_t[-1]:>10.4f}")
rough_se = math.sqrt(0.95 * 0.05 / n_simulated)
print(f"each share is itself measured on {n_simulated} samples: its own standard error is about sqrt(0.95 * 0.05 / {n_simulated}) = {rough_se:.4f}")

# %% [markdown]
# **What to notice.** With few runs, the 1.96 recipe covers the truth clearly less often than 95%; the t multiplier brings it back to about 95% at every size. The last line is the lesson applied to itself: a coverage measured on a finite number of samples has its own standard error, so do not read meaning into the last digit. Lower `n_simulated` to 200 and watch the columns become jumpy.

# %% [markdown]
# ### The coverage experiment, plotted
#
# Left: the first 100 simulated experiments of one size. Each vertical bar is one interval; red bars miss the true mean. Right: the coverage by sample size for both multipliers.
#
# **Predict first:** of 100 bars drawn with `mean ± 1.96 SE` at the size below, about how many will be red?

# %%
size_shown = 8                         # <- edit me: runs per experiment in the left panel
bars_shown = 100                       # <- edit me: how many intervals to draw

rng = random.Random(seed)
true_mean, sigma = 70.0, 5.0
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
misses = 0
for k in range(bars_shown):
    sample = [rng.gauss(true_mean, sigma) for _ in range(size_shown)]
    low, high = st.mean_interval(sample, 1.96)
    hit = low <= true_mean <= high
    misses += not hit
    ax[0].plot([k, k], [low, high], color="#176791" if hit else "#c0392b", lw=1.2)
ax[0].axhline(true_mean, color="black", ls="--", lw=0.8)
ax[0].set(xlabel="simulated experiment", ylabel="interval", title=f"{bars_shown} intervals, n = {size_shown}, mean ± 1.96 SE")
ax[1].plot(sizes, coverage_z, "o-", label="multiplier 1.96")
ax[1].plot(sizes, coverage_t, "s-", label="Student t multiplier")
ax[1].axhline(0.95, color="black", ls="--", lw=0.8)
ax[1].set(xscale="log", xlabel="runs per experiment n", ylabel="coverage", title=f"coverage over {n_simulated} simulated samples")
ax[1].set_xticks(sizes); ax[1].set_xticklabels(sizes); ax[1].legend()
plt.tight_layout(); plt.show()
print(f"{misses} of the {bars_shown} drawn intervals miss the true mean {true_mean:g}; a true 95% recipe would miss about {0.05 * bars_shown:.0f}")

# %% [markdown]
# **What to notice.** A bar misses when its centre landed far from the truth, or when it is short because `s` came out small by luck, or both. On the right, the 1.96 curve climbs towards the dashed line as `n` grows; the t curve stays near it throughout.

# %% [markdown]
# ## 4B.9 and 4B.10 A proportion: the normal interval and the Wilson interval
#
# Accuracy is a **proportion**: `k` right out of `n`, written `p̂ = k/n`. For independent questions with a common true accuracy p, replacing p with p̂ in the Bernoulli variance p(1 − p) gives the **plug-in SE estimate** `√(p̂(1 − p̂)/n)`. Using the `n − 1` sample variance instead gives `s/√n = √(p̂(1 − p̂)/(n − 1))` for n ≥ 2. This cell uses the plug-in estimate, and the normal interval is `p̂ ± 1.96 × SE`. Near 0 or 1 that interval breaks: it can leave the range 0 to 1, and at `k = n` it has zero width. The **Wilson interval** repairs both.
#
# **Say it aloud:** `p̂` is "p hat": "the measured share". "The standard error of a proportion is the square root of p hat times one minus p hat, over n."
#
# **Predict first:** for the `k` and `n` below, does the normal interval stay inside 0 to 1? Which interval is centred on `p̂`?

# %%
k, n_items = 19, 20                    # <- edit me: k right out of n (try 20 of 20, 0 of 20, 50 of 100, 132 of 200)
z = 1.96                               # <- edit me

p_hat = k / n_items
se_p = math.sqrt(p_hat * (1 - p_hat) / n_items)
print(f"p hat = {k}/{n_items} = {p_hat:.4f}   SE = sqrt({p_hat:.4f} * {1 - p_hat:.4f} / {n_items}) = {se_p:.4f}")
print(f"normal by hand:  {p_hat:.4f} - {z} * {se_p:.4f} = {p_hat - z * se_p:.4f}   to   {p_hat + z * se_p:.4f}")
denominator = 1 + z * z / n_items                                    # Wilson, step by step
centre = (p_hat + z * z / (2 * n_items)) / denominator
half = z * math.sqrt(p_hat * (1 - p_hat) / n_items + z * z / (4 * n_items * n_items)) / denominator
print(f"Wilson by hand:  denominator 1 + z^2/n = {denominator:.4f}   centre {centre:.4f}   half-width {half:.4f}   "
      f"-> {centre - half:.4f} to {centre + half:.4f}")
normal_low, normal_high = st.normal_proportion_interval(k, n_items, z)
wilson_low, wilson_high = st.wilson_interval(k, n_items, z)
check = stats.binomtest(k, n_items).proportion_ci(confidence_level=0.95, method="wilson")
print(f"lesson: normal {normal_low:.4f} to {normal_high:.4f}   Wilson {wilson_low:.4f} to {wilson_high:.4f}")
print(f"SciPy Wilson (95%): {check.low:.4f} to {check.high:.4f}")
print(f"normal interval leaves [0, 1]: {normal_low < 0 or normal_high > 1}   normal width {normal_high - normal_low:.4f}   Wilson width {wilson_high - wilson_low:.4f}")

fig, ax = plt.subplots(figsize=(8, 3.2))
ks = list(range(n_items + 1)) if n_items <= 40 else sorted(set(np.linspace(0, n_items, 41).astype(int).tolist() + [k]))
for kk in ks:
    a_low, a_high = st.normal_proportion_interval(kk, n_items, z)
    w_low, w_high = st.wilson_interval(kk, n_items, z)
    ax.plot([kk - 0.15 * max(1, n_items / 40)] * 2, [a_low, a_high], color="#c0392b", lw=2 if kk == k else 1)
    ax.plot([kk + 0.15 * max(1, n_items / 40)] * 2, [w_low, w_high], color="#176791", lw=2 if kk == k else 1)
ax.plot([], [], color="#c0392b", label="normal"); ax.plot([], [], color="#176791", label="Wilson")
ax.plot(ks, [kk / n_items for kk in ks], "k.", ms=3, label="p hat")
ax.axhline(0, color="gray", lw=0.6); ax.axhline(1, color="gray", lw=0.6); ax.axvline(k, color="gray", lw=0.6, ls=":")
ax.set(xlabel=f"k right out of {n_items}", ylabel="interval for the accuracy", title="normal versus Wilson, for every possible k")
ax.xaxis.get_major_locator().set_params(integer=True)
ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** In the middle of the range the two intervals almost coincide. At the edges the red (normal) bars poke outside 0 to 1 and shrink to nothing at `k = 0` and `k = n`, which would claim the accuracy is known exactly. The blue (Wilson) bars stay inside the range and keep a sensible width; they are centred on a point pulled a little towards one half, not on `p̂`.

# %% [markdown]
# ### How often does each interval contain the truth? Counted exactly
#
# For a proportion no simulation is needed: with `n` questions the count `k` can only be 0 to `n`, and the chance of each `k` is a binomial probability. `st.exact_coverage` adds the probabilities of every `k` whose interval contains the true accuracy.
#
# **Predict first:** with a true accuracy of 0.95 and 20 questions, which interval is closer to its promised 95%?

# %%
true_accuracy = 0.95                   # <- edit me
n_questions = 20                       # <- edit me

for method in ("normal", "wilson"):
    covered = 0.0
    for kk in range(n_questions + 1):  # the loop inside st.exact_coverage, written out
        interval = st.normal_proportion_interval if method == "normal" else st.wilson_interval
        low, high = interval(kk, n_questions)
        if low <= true_accuracy <= high:
            covered = covered + st.binomial_probability(kk, n_questions, true_accuracy)
    print(f"true accuracy {true_accuracy}, n = {n_questions}: the {method:<6} interval contains it with probability {covered:.4f}   "
          f"(st.exact_coverage: {st.exact_coverage(n_questions, true_accuracy, method):.4f})")

# %% [markdown]
# **What to notice.** Near the edge the normal interval's real coverage is far below the 95% on its label, while Wilson's stays close. This is why evaluation code reports Wilson intervals for accuracies near 0 or 1.

# %% [markdown]
# ## 4B.11 and 4B.12 The bootstrap: resample your own data
#
# The **bootstrap** asks "how much would the mean move if I repeated the experiment?" without a formula. Draw `n` values from your own `n` values **with replacement** (a value can be drawn twice), take the mean, and repeat many times. The spread of those resampled means estimates the standard error. Sort them and cut 2.5% from each end: that is the **percentile interval**.
#
# **Say it aloud:** "resample with replacement, B times; take the mean each time; cut two and a half percent from each end."
#
# **Predict first:** will the SD of the resampled means be near the SD of the data, or near the standard error `s / √n`?

# %%
data = list(LESSON_A)                  # <- edit me: the values to resample (default: method A's eight scores)
n_resamples = 10000                    # <- edit me: the bootstrap resample count B
boot_seed = 0                          # <- edit me

rng = random.Random(boot_seed)
print("the first three resamples, drawn by hand-style code:")
for draw in range(1, 4):
    resample = rng.choices(data, k=len(data))      # len(data) draws, with replacement
    print(f"  resample {draw}: {resample}   mean {sum(resample) / len(resample):.3f}")

means = st.bootstrap_means(data, n_resamples, boot_seed)             # sorted means of B resamples
cut = int(0.025 * n_resamples + 1e-9)
low, high = st.percentile_interval(means)
boot_se = statistics.pstdev(means)
print(f"B = {n_resamples} resampled means: smallest {means[0]:.3f}, largest {means[-1]:.3f}")
print(f"values cut from each end: 0.025 * {n_resamples} = {cut}   ->   means[{cut}] = {means[cut]:.3f} and means[{n_resamples - cut - 1}] = {means[n_resamples - cut - 1]:.3f}")
print(f"bootstrap 95% percentile interval: {low:.3f} to {high:.3f}   (st.percentile_interval)")
print(f"SD of the resampled means: {boot_se:.3f}   formula SE s/sqrt(n): {st.standard_error(data):.3f}   SD of the data: {st.std(data):.3f}")
np_rng = np.random.default_rng(boot_seed)
np_means = np_rng.choice(np.array(data, dtype=float), size=(n_resamples, len(data)), replace=True).mean(axis=1)
print(f"NumPy, its own random stream: np.percentile(means, [2.5, 97.5]) = {np.percentile(np_means, [2.5, 97.5])}   SD {np_means.std():.3f}")
t_half = float(stats.t.ppf(0.975, len(data) - 1)) * st.standard_error(data)
print(f"for comparison, the t interval: {st.mean(data) - t_half:.3f} to {st.mean(data) + t_half:.3f}")

fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(means, bins=40, color="#9ecae1")
for edge in (low, high):
    ax.axvline(edge, color="#c0392b")
ax.axvline(st.mean(data), color="black", ls="--")
ax.set(xlabel="mean of one resample", ylabel="count", title=f"{n_resamples} bootstrap means; red: the percentile interval")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The SD of the resampled means is close to the formula's standard error, not to the SD of the data: the bootstrap rediscovers `s / √n` by brute force. It comes out a little below the formula, because resampling from the list reproduces its divide-by-`n` spread. The NumPy version both draws different random numbers and uses a different percentile rule: default `linear` interpolation between neighbours, rather than the retained endpoints after trimming. On the same sorted list `list(range(40))`, the lesson's rule gives [1, 38] and NumPy gives [0.975, 38.025]. More resamples reduce random variation; they do not make the two finite-list conventions identical. With few values the t interval is wider, and unit 4B.8 showed that wider is the honest choice there.

# %% [markdown]
# ## 4B.13 Paired and unpaired comparisons
#
# Two methods, the same seeds. **Unpaired** treats the two lists as unrelated groups: the standard error of the gap adds the two groups' variances. **Paired** subtracts within each seed first, `d_i = b_i − a_i`, and then studies the single list of differences. Pairing removes the seed-to-seed swings that both methods share.
#
# **Say it aloud:** `d_i = b_i − a_i` is "d sub i equals b sub i minus a sub i": "the difference for seed i". `d̄` is "d bar", the mean difference.
#
# **Predict first:** look at the two lists. In how many seeds is B higher? Which standard error will be smaller: paired or unpaired?

# %%
a = list(LESSON_A)                     # <- edit me: method A's score for each seed
b = list(LESSON_B)                     # <- edit me: method B's score for the same seeds, in the same order

mean_a, mean_b = st.mean(a), st.mean(b)
gap = mean_b - mean_a
print(f"mean of A: {mean_a}   mean of B: {mean_b}   gap: {gap}")
se_unpaired = math.sqrt(st.variance(a) / len(a) + st.variance(b) / len(b))
print(f"UNPAIRED  SD of A {st.std(a):.2f}, SD of B {st.std(b):.2f}   SE of the gap = sqrt(s_a^2/n + s_b^2/n) = {se_unpaired:.2f}   "
      f"gap / SE = {gap / se_unpaired:.2f}")
print(f"UNPAIRED  95% interval (1.96): {gap - 1.96 * se_unpaired:.1f} to {gap + 1.96 * se_unpaired:.1f}")
differences = []
for seed_index, (score_a, score_b) in enumerate(zip(a, b)):
    differences.append(score_b - score_a)
    print(f"  seed {seed_index}: {score_b} - {score_a} = {score_b - score_a:+d}")
se_paired = st.std(differences) / math.sqrt(len(differences))
t_mult = float(stats.t.ppf(0.975, len(differences) - 1))
print(f"PAIRED    SD of the differences {st.std(differences):.2f}   SE of the mean difference {se_paired:.2f}   mean / SE = {gap / se_paired:.2f}")
print(f"PAIRED    95% interval (t = {t_mult:.3f}): {gap - t_mult * se_paired:.1f} to {gap + t_mult * se_paired:.1f}")
print(f"lesson:   st.unpaired_se = {st.unpaired_se(a, b):.2f}   st.paired_differences = {st.paired_differences(a, b)}")
print(f"NumPy:    np.array(b) - np.array(a) = {np.array(b) - np.array(a)}   SE = {np.std(np.array(b) - np.array(a), ddof=1) / np.sqrt(len(a)):.2f}")
print(f"SciPy p-values: unpaired (Welch) {stats.ttest_ind(b, a, equal_var=False).pvalue:.3f}   paired {stats.ttest_rel(b, a).pvalue:.3f}")

# %% [markdown]
# **What to notice.** The gap is the same number in both analyses. What changes is the yardstick: the unpaired standard error includes how much the seeds differ from one another, the paired one only how much the *difference* varies. If the unpaired interval contains 0 and the paired one does not, the two analyses of the same sixteen numbers reach different verdicts; pairing is correct here because the runs really do share seeds.

# %% [markdown]
# ### The same sixteen numbers, plotted with the paired lines
#
# Left: what the unpaired comparison sees, two columns of dots. Right: what the paired comparison sees, one difference per seed.
#
# **Predict first:** how many of the lines rise from A to B?

# %%
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for seed_index, (score_a, score_b) in enumerate(zip(a, b)):
    ax[0].plot([0, 1], [score_a, score_b], color="#2e8b57" if score_b > score_a else ("#c0392b" if score_b < score_a else "gray"), lw=1)
    ax[0].annotate(str(seed_index), (0, score_a), xytext=(-12, -3), textcoords="offset points", fontsize=7)
ax[0].plot([0] * len(a), a, "o", color="#176791"); ax[0].plot([1] * len(b), b, "o", color="#a64b10")
ax[0].set(xticks=[0, 1], xticklabels=["method A", "method B"], xlim=(-0.4, 1.4), ylabel="score",
          title="one line per seed (green rises, red falls)")
ax[1].bar(range(len(differences)), differences, color=["#2e8b57" if d > 0 else "#c0392b" for d in differences])
ax[1].axhline(0, color="black", lw=0.8); ax[1].axhline(gap, color="black", ls="--", lw=0.8)
ax[1].set(xlabel="seed", ylabel="difference B − A", title="the paired differences (dashed: their mean)")
plt.tight_layout(); plt.show()
rising = sum(1 for d in differences if d > 0)
falling = sum(1 for d in differences if d < 0)
print(f"lines that rise: {rising}   fall: {falling}   flat: {len(differences) - rising - falling}")
print(f"the two columns overlap: lowest B {min(b)} versus highest A {max(a)}")

# %% [markdown]
# **What to notice.** The two columns of dots overlap heavily, which is all an unpaired analysis can see. The lines tell a different story. Both are true descriptions of the same data; the paired one uses the fact that a line joins two runs with the same seed.

# %% [markdown]
# ## 4B.14 The sign test, counted exactly
#
# Throw away the sizes of the differences and keep only the signs. If the two methods were truly equal (the **null hypothesis**), each sign would be a fair coin flip. With `n` untied pairs there are `2ⁿ` equally likely sign patterns. The **p-value** is the share of patterns at least as lopsided as the one you saw, counting both directions.
#
# **Say it aloud:** `C(n, k)` is "n choose k": "the number of ways to pick k of n places". "p is two times the number of patterns with at most m of the rarer sign, over two to the n."
#
# **Predict first:** how many patterns of 8 signs have no minus at all? What is the p-value for 8 plus and 0 minus?

# %%
plus = sum(1 for d in differences if d > 0)        # <- edit me: or type a number, e.g. plus = 6
minus = sum(1 for d in differences if d < 0)       # <- edit me: e.g. minus = 2 (ties are left out)

n_pairs = plus + minus
rarer = min(plus, minus)
print(f"{plus} plus, {minus} minus: n = {n_pairs} untied pairs, 2**{n_pairs} = {2 ** n_pairs} equally likely patterns under the null")
print(" k   patterns C(n, k)   probability    counted?")
ways = 0
for count in range(n_pairs + 1):
    counted = count <= rarer
    if counted:
        ways = ways + math.comb(n_pairs, count)
    print(f"{count:>2}   {math.comb(n_pairs, count):>16}   {math.comb(n_pairs, count) / 2 ** n_pairs:.7f}    {'yes: at most ' + str(rarer) + ' of the rarer sign' if counted else ''}")
p_value = min(1.0, 2 * ways / 2 ** n_pairs)
print(f"one tail: {ways} patterns; doubled for both directions: {2 * ways};   p = {2 * ways} / {2 ** n_pairs} = {p_value:.7f}")
print(f"lesson's st.sign_test_p: {st.sign_test_p(plus, minus):.7f}   SciPy binomtest: {stats.binomtest(plus, n_pairs).pvalue:.7f}   "
      f"NumPy: 2 * sum of C(n, k) for k <= {rarer} / 2**n = "
      f"{min(1.0, 2 * np.sum([math.comb(n_pairs, c) for c in range(rarer + 1)]) / 2 ** n_pairs):.7f}")

# %% [markdown]
# **What to notice.** Nothing here is approximate: the p-value is a count of patterns divided by a count of patterns. With 8 pairs the smallest possible two-sided p-value is `2 / 256`, reached only by a clean sweep. The middle rows of the table are the likely outcomes when nothing is going on.

# %% [markdown]
# ## 4B.15 McNemar's test: two models, the same questions
#
# Two models answer the same questions. Sort every question into one of four boxes: both right, only A right, only B right, both wrong. The questions where the models **agree** say nothing about which is better. Only the **discordant** ones (exactly one model right) carry evidence, and McNemar's exact test is the sign test on those.
#
# **Say it aloud:** "discordant" is "the two models disagree". "McNemar's test is the sign test on the discordant questions."
#
# **Predict first:** the two accuracies, their difference, the number of discordant questions, and whether p is below 0.05.

# %%
both_right, only_a, only_b, both_wrong = 10, 2, 8, 0     # <- edit me: the four boxes (the lesson's worked table)

items = both_right + only_a + only_b + both_wrong
acc_a = (both_right + only_a) / items
acc_b = (both_right + only_b) / items
print(f"{items} questions   A right on {both_right + only_a} = {acc_a:.3f}   B right on {both_right + only_b} = {acc_b:.3f}   difference {acc_b - acc_a:+.3f}")
discordant = only_a + only_b
smaller = min(only_a, only_b)
ways = 0
for count in range(smaller + 1):
    ways = ways + math.comb(discordant, count)
    print(f"  patterns with {count} of the rarer kind: C({discordant}, {count}) = {math.comb(discordant, count)}   running count {ways}")
p_value = min(1.0, 2 * ways / 2 ** discordant)
print(f"discordant questions: {discordant}   p = 2 * {ways} / 2**{discordant} = {2 * ways} / {2 ** discordant} = {p_value:.6f}")
print(f"lesson's st.mcnemar_exact_p: {st.mcnemar_exact_p(only_a, only_b):.6f}   SciPy binomtest on the discordant: {stats.binomtest(only_b, discordant).pvalue:.6f}")
seed0 = st.agreement_table(0)
print(f"the lesson's real table for seed 0 (both, only A, only B, neither): {seed0}   "
      f"discordant {seed0[1] + seed0[2]}   p = {st.mcnemar_exact_p(seed0[1], seed0[2]):.4f}")

# %% [markdown]
# **What to notice.** The questions both models got right (or both got wrong) do not appear in the p-value at all. A large gap in accuracy can still fail to reach 0.05 when few questions are discordant, because only those carry evidence. Move questions from "both right" to "only B" and watch p fall.

# %% [markdown]
# ## 4B.17 and 4B.18 Many tests: Bonferroni and Holm
#
# A valid test at level 0.05 has false-alarm probability **at most** 0.05 under its null. For `m` independent true-null tests with actual probability exactly 0.05 each, the chance of at least one false alarm is `1 − 0.95ᵐ`. If the actual probabilities are smaller, this is an upper bound. Bonferroni and Holm keep the family-wise probability at most the chosen level, without requiring independence. **Bonferroni** multiplies every p-value by `m`. **Holm** is never stricter and often less strict: sort the p-values, multiply the smallest by `m`, the next by `m − 1`, and so on, and never let an adjusted value fall below an earlier one.
#
# **Say it aloud:** "one minus zero point nine five to the m." "Holm: smallest p times m, next times m minus one, keep the running maximum."
#
# **Predict first:** adjust the p-values below both ways by hand. Which tests stay below 0.05 under each method?

# %%
p_values = [0.01, 0.04, 0.03]          # <- edit me: one p-value per test, in any order
alpha = 0.05                           # <- edit me

m = len(p_values)
print(f"m = {m} independent true-null tests, actual error probability {alpha} each: chance of at least one false alarm = 1 - {1 - alpha}**{m} = {st.family_false_alarm(alpha, m):.6f}")
print("Bonferroni: every p times m")
bonferroni_by_hand = []
for p in p_values:
    bonferroni_by_hand.append(min(1.0, p * m))
    print(f"  p = {p}: times {m} = {bonferroni_by_hand[-1]:.4f} -> {'reject' if bonferroni_by_hand[-1] < alpha else 'keep'} the null")
print("Holm: sorted, with shrinking multipliers and a running maximum")
order = sorted(range(m), key=lambda i: p_values[i])
holm_by_hand = [0.0] * m
running_max = 0.0
for rank, i in enumerate(order):
    product = min(1.0, p_values[i] * (m - rank))
    running_max = max(running_max, product)
    holm_by_hand[i] = running_max
    print(f"  rank {rank + 1}: p = {p_values[i]} times {m - rank} = {product:.4f}; largest so far {running_max:.4f}")
for p, value in zip(p_values, holm_by_hand):
    print(f"  p = {p}: Holm-adjusted {value:.4f} -> {'reject' if value < alpha else 'keep'} the null")
print(f"lesson:  st.bonferroni = {[round(v, 4) for v in st.bonferroni(p_values)]}   st.holm = {[round(v, 4) for v in st.holm(p_values)]}")
p_array = np.array(p_values)
ranks = np.argsort(p_array)
holm_np = np.empty(m)
holm_np[ranks] = np.maximum.accumulate(np.minimum(1.0, p_array[ranks] * (m - np.arange(m))))
print(f"NumPy:   Bonferroni np.minimum(1, p * m) = {np.minimum(1.0, p_array * m)}   Holm = {holm_np}")
print(f"loop and NumPy agree: {np.allclose(bonferroni_by_hand, np.minimum(1.0, p_array * m)) and np.allclose(holm_by_hand, holm_np)}")

# %% [markdown]
# **What to notice.** A Holm-adjusted value is never larger than the Bonferroni one for the same test. The running maximum is what keeps the order of the evidence: without it a test with a larger raw p-value could end with a smaller adjusted one. `np.maximum.accumulate` is NumPy's name for "running maximum".

# %% [markdown]
# ## 4B.20 Power: how many seeds are enough?
#
# **Power** is the chance that a study detects an effect that is really there. It can be measured by brute force: train both methods on many *fresh* seeds, cut those seeds into pretend studies of `n` seeds each, run the sign test on each study, and count the share that reach `p < 0.05` in either direction. This is two-sided power; a significant result favouring A also rejects the null. More seeds generally improve power, but discrete rejection thresholds can cause dips at particular sizes.
#
# **Say it aloud:** "power is the share of studies that find the effect, when the effect is real."
#
# **Predict first:** in seeds 0 to 7, B beat A every time. On thousands of fresh seeds, in what share is B higher? What share of fresh 8-seed studies will be significant?

# %%
seeds_per_study = 8                    # <- edit me: the seed count of one study
fresh_seeds = 3200                     # <- edit me: how many fresh seeds to train (two small models each)
study_sizes = [8, 16, 32, 64]          # <- edit me: sizes to compare in the table and the plot
first_seed = 1000                      # <- edit me: seeds 0..7 were used above; start somewhere else

train_points = st.make_points(200, st.TRAIN_SEED)
test_points = st.make_points(200, st.TEST_SEED)
fresh_differences = []
for seed_value in range(first_seed, first_seed + fresh_seeds):
    score_a = st.train_and_test(seed_value, st.TAIL_A, train_points, test_points)
    score_b = st.train_and_test(seed_value, st.TAIL_B, train_points, test_points)
    fresh_differences.append(score_b - score_a)
wins = sum(1 for d in fresh_differences if d > 0)
ties = sum(1 for d in fresh_differences if d == 0)
losses = sum(1 for d in fresh_differences if d < 0)
print(f"{fresh_seeds} fresh seeds: B higher in {wins}, tied in {ties}, lower in {losses}   "
      f"(B higher in {wins / max(1, wins + losses):.3f} of the untied seeds)")
print(f"mean difference on fresh seeds: {st.mean(fresh_differences):.2f} questions   (seeds 0..7 gave {st.mean(st.paired_differences(LESSON_A, LESSON_B)):.2f})")


def power_at(size):
    """(studies, significant) when the fresh differences are cut into studies of `size` seeds."""
    studies = len(fresh_differences) // size
    significant = 0
    for s in range(studies):
        group = fresh_differences[s * size:(s + 1) * size]
        plus = sum(1 for d in group if d > 0)
        minus = sum(1 for d in group if d < 0)
        if st.sign_test_p(plus, minus) < 0.05:
            significant = significant + 1
    return studies, significant


studies, significant = power_at(seeds_per_study)
print(f"your study size {seeds_per_study}: {significant} of {studies} studies reached p < 0.05   power = {significant / max(1, studies):.2f}")
print("seeds per study   studies   studies with p < 0.05   power   rough SE of the power")
powers = []
for size in study_sizes:
    studies, significant = power_at(size)
    power = significant / max(1, studies)
    powers.append(power)
    print(f"{size:>15}   {studies:>7}   {significant:>21}   {power:.2f}   {math.sqrt(power * (1 - power) / max(1, studies)):.2f}")
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(study_sizes, powers, "o-")
ax.axhline(0.8, color="gray", ls="--", lw=0.8)
ax.set(xscale="log", xlabel="seeds per study", ylabel="power", ylim=(0, 1), title="share of studies that detect the real effect")
ax.set_xticks(study_sizes); ax.set_xticklabels(study_sizes)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The effect is real, since B wins clearly more than half of the untied fresh seeds, and it is much smaller than the first eight seeds suggested. A study of 8 seeds almost never detects it; even the largest size in the table falls short of the 0.8 line that planners usually aim for. Each power figure is itself a proportion measured on a limited number of studies, so the last column gives its rough standard error (unit 4B.9). The clean sweep in seeds 0 to 7 was a lucky draw, and the lesson says so in units 4B.17 and 4B.20.

# %% [markdown]
# ## Try it
#
# For each exercise, **write your prediction first**, then run the answer cell.
#
# ### Try 1: four runs, by hand first
# Four runs score 62, 66, 70, 66. Compute the mean, the sample SD, the standard error, and the z and t intervals on paper. Then check.

# %%
runs = [62, 66, 70, 66]                # <- edit me
m_runs, se_runs = st.mean(runs), st.standard_error(runs)
t_runs = float(stats.t.ppf(0.975, len(runs) - 1))
print(f"mean {m_runs}   deviations {st.deviations(runs)}   sample variance {st.variance(runs):.4f}   sample SD {st.std(runs):.4f}   SE {se_runs:.4f}")
print(f"z interval: {m_runs - 1.96 * se_runs:.2f} to {m_runs + 1.96 * se_runs:.2f}")
print(f"t interval (multiplier {t_runs:.3f}): {m_runs - t_runs * se_runs:.2f} to {m_runs + t_runs * se_runs:.2f}   "
      f"NumPy SE {np.std(runs, ddof=1) / np.sqrt(len(runs)):.4f}")

# %% [markdown]
# ### Try 2: a perfect score is not certainty
# A model answers 12 of 12 questions correctly. Predict the normal interval and the Wilson interval. Which lower end would you report?

# %%
k_right, n_asked = 12, 12              # <- edit me
print(f"normal: {tuple(round(v, 4) for v in st.normal_proportion_interval(k_right, n_asked))}   <- zero width: claims certainty")
print(f"Wilson: {tuple(round(v, 4) for v in st.wilson_interval(k_right, n_asked))}")
print(f"if the true accuracy were 0.8, a perfect {n_asked} of {n_asked} would still happen with probability 0.8**{n_asked} = {st.binomial_probability(n_asked, n_asked, 0.8):.4f}")

# %% [markdown]
# ### Try 3: when pairing does not help
# Shuffle method B's scores so that they no longer line up with A's seeds. Predict what happens to the unpaired SE and to the paired SE.

# %%
shuffle_seed = 1                       # <- edit me
b_shuffled = list(LESSON_B)
random.Random(shuffle_seed).shuffle(b_shuffled)
for name, b_list in (("aligned ", LESSON_B), ("shuffled", b_shuffled)):
    d = st.paired_differences(LESSON_A, b_list)
    print(f"{name}: differences {d}   unpaired SE {st.unpaired_se(LESSON_A, b_list):.2f}   paired SE {st.standard_error(d):.2f}   "
          f"plus {sum(1 for v in d if v > 0)}, minus {sum(1 for v in d if v < 0)}")

# %% [markdown]
# ### Try 4: how lopsided must 20 pairs be?
# With 20 untied pairs, find the least lopsided split whose two-sided sign-test p-value is below 0.05.

# %%
pairs_total = 20                       # <- edit me
for minus_count in range(pairs_total // 2 + 1):
    p = st.sign_test_p(pairs_total - minus_count, minus_count)
    print(f"  {pairs_total - minus_count:>2} to {minus_count:<2}  p = {p:.6f}{'   <- below 0.05' if p < 0.05 else ''}")

# %% [markdown]
# ### Try 5: twenty tests of nothing
# Twenty independent tests, each with actual false-alarm probability exactly 0.05, and no real effect anywhere. Predict the chance of at least one false alarm. Then adjust the twenty p-values below with Bonferroni and with Holm: how many survive each?

# %%
m_tests = 20                           # <- edit me
print(f"chance of at least one false alarm in {m_tests} independent true-null tests, actual error probability 0.05 each: {st.family_false_alarm(0.05, m_tests):.4f}")
many_p = [0.001, 0.002, 0.0026, 0.02, 0.03, 0.04] + [0.2 + 0.05 * i for i in range(m_tests - 6)]   # <- edit me
raw = sum(1 for p in many_p if p < 0.05)
bonf = sum(1 for p in st.bonferroni(many_p) if p < 0.05)
holm_count = sum(1 for p in st.holm(many_p) if p < 0.05)
print(f"raw p < 0.05: {raw}   after Bonferroni: {bonf}   after Holm: {holm_count}")
print(f"smallest six, Bonferroni: {[round(v, 4) for v in st.bonferroni(many_p)[:6]]}")
print(f"smallest six, Holm:       {[round(v, 4) for v in st.holm(many_p)[:6]]}")

# %% [markdown]
# **Where next.** Return to the lesson's unit 4B.21 and write the one honest results sentence for the sixteen scores: a number, an interval, `n`, and the test used. Then do the lesson's "Act" block. The chapters that move fast over this ground are [Chapter 42](../tutorial/42_evaluation.md), [Chapter 47](../tutorial/47_how_research_works.md) and [Chapter 63](../tutorial/63_evaluating_research_claims.md).
