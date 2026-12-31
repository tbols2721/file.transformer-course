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
# # Notebook 52: Can your budget answer your question? Power, search breadth and a pilot's decision rule
#
# Companion to [Chapter 52: Your first original research project](../tutorial/52_your_research_project.md), section 52.5 (the pilot, the planning simulation and the 🔬 experiment).
# The function `simulate` is imported from `code/research/power_sim.py`; nothing is copied. Its logic is first rebuilt by hand in small steps and then checked against the import and against the chapter's recorded table in `runs/52/power/`. The pilot's six training runs are **not** repeated: their results are read from the recorded Chapter 47 trials in `runs/47/` (**recorded path**). Nothing is written to disk.
#
# **What you can tinker with**
# - the true effect `DELTA`, the seed-to-seed spread `SIGMA`, the number of paired seeds `N`, the error level `ALPHA`
# - the number of configurations searched `K` (how many chances noise gets to look like a discovery)
# - the pilot's pre-registered numbers: the effect worth detecting and the budget in pairs
# - which recorded seeds form the pilot
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU.
#
# **How to use each step.** Before each code cell: what it does, a **Say it aloud** line, and a **Predict first** prompt. After it: **What to notice**.

# %% [markdown]
# ## Step 0: import the chapter's function
#
# **Say it aloud:** `from power_sim import simulate` is "from the file power_sim.py, bring in the function simulate".

# %%
import sys
sys.path.insert(0, "../code/research")
sys.path.insert(0, ".")

import csv
import json
import math
import statistics
from pathlib import Path
from statistics import NormalDist

import numpy as np
import matplotlib.pyplot as plt
from power_sim import simulate
# %matplotlib inline

print("simulate arguments:", simulate.__code__.co_varnames[:simulate.__code__.co_argcount])
print("its defaults      :", simulate.__defaults__)

# %% [markdown]
# **What to notice.** `n` is the number of paired seeds, `configs` the number of configurations compared, `delta` the true effect, `sigma` the spread of one paired difference, `trials` the number of simulated studies.

# %% [markdown]
# ## Step 1: one imaginary study
#
# The unit is a **paired contrast**: train the baseline and the treatment with the same seed and subtract their losses. Suppose the true average improvement is `DELTA` and one contrast varies from seed to seed with standard deviation `SIGMA`. A study runs `N` pairs and averages.
#
# The mean of `N` independent values has standard deviation `SIGMA / sqrt(N)`: the **standard error**. The test statistic is `z = mean / standard error`: "how many standard errors from zero is my mean?". We call the result a detection when `|z|` exceeds the cutoff for the chosen `ALPHA` (1.96 for 0.05).
#
# **Say it aloud:** "z is the mean divided by sigma over root n".
#
# **Predict first:** with a true effect of half a standard deviation and 3 pairs, will this study detect it?

# %%
DELTA = 0.01                                           # <- edit me: true mean improvement (nats)
SIGMA = 0.02                                           # <- edit me: SD of one paired difference
N = 3                                                  # <- edit me: paired seeds in the study
ALPHA = 0.05                                           # <- edit me: allowed false-alarm rate
SEED = 1                                               # <- edit me

rng = np.random.default_rng(SEED)
diffs = rng.normal(DELTA, SIGMA, size=N)
mean = diffs.mean()
se = SIGMA / math.sqrt(N)
z = mean / se
cutoff = NormalDist().inv_cdf(1 - ALPHA / 2)
print("the", N, "paired differences:", np.round(diffs, 4).tolist())
print(f"mean {mean:+.4f};  standard error {SIGMA} / sqrt({N}) = {se:.4f};  z = {z:+.3f}")
print(f"cutoff for alpha {ALPHA}: {cutoff:.4f}  ->  detected: {abs(z) > cutoff}")

# %% [markdown]
# **What to notice.** The effect is real (we put it there), yet one small study may or may not see it; change `SEED` and it flips. A single study's verdict is itself a random draw. The question for planning is: *how often* would a study like this detect the effect?

# %% [markdown]
# ## Step 2: power, the share of imaginary studies that detect the effect
#
# Repeat the study many times. **Power** is the fraction of studies whose `|z|` exceeds the cutoff when the effect is real.
#
# **Say it aloud:** `(np.abs(z_all) > cutoff).mean()` is "the share of studies that crossed the cutoff".
#
# **Predict first:** 3 pairs, effect = half a standard deviation. Power nearer 15%, 50% or 85%?

# %%
TRIALS = 20000                                         # <- edit me: simulated studies

rng = np.random.default_rng(0)
all_diffs = rng.normal(DELTA, SIGMA, size=(TRIALS, N))            # (studies, pairs)
z_all = all_diffs.mean(axis=1) / se
power_hand = float((np.abs(z_all) > cutoff).mean())
print(f"simulated power, drawing every pair: {power_hand:.4f}")

shift = DELTA * math.sqrt(N) / SIGMA
analytic = NormalDist().cdf(-cutoff - shift) + 1 - NormalDist().cdf(cutoff - shift)
print(f"z is a bell curve centred at delta*sqrt(n)/sigma = {shift:.4f} with SD 1")
print(f"analytic power: P(z > {cutoff:.2f}) + P(z < -{cutoff:.2f}) = {analytic:.4f}")

row = simulate(N, 1, DELTA, SIGMA, TRIALS, seed=0, alpha=ALPHA)[0]
print("power_sim.simulate:", {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
print("Monte Carlo standard error of that power:", round(row["mc_se"], 4))

fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.hist(z_all, bins=80, color="tab:blue", alpha=0.8)
for c in (-cutoff, cutoff):
    ax.axvline(c, color="tab:red", ls="--")
ax.axvline(shift, color="k", lw=1, label=f"centre = {shift:.2f}")
ax.set(xlabel="z of one study", ylabel="studies", title=f"n = {N}: only the part beyond the red lines is a detection")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Most of the bell lies between the red lines: most three-pair studies of this real effect report "nothing found". Our by-hand simulation and `simulate` agree within the Monte Carlo error (they draw different random numbers: `simulate` draws the study's `z` directly, which is the same distribution, cheaper), and both sit next to the exact analytic value.

# %% [markdown]
# ## Step 3: reproduce the chapter's table
#
# The chapter ran `n` in 3, 10, 40 and `k` (configurations) in 1, 8, with and without a Bonferroni correction. We call `simulate` with the same settings and compare with the recorded `runs/52/power/results.csv`.
#
# **Predict first:** the function is seeded. Should the rerun equal the recorded numbers exactly?

# %%
rows = []
for n in (3, 10, 40):
    for k in (1, 8):
        rows.extend(simulate(n, k, 0.01, 0.02, 20000, 0, 0.05))
print(" n  k correction   power null_any analytic  mc_se")
for r in rows:
    print(f"{r['n']:2d} {r['configs']:2d} {r['correction']:10s} {r['power']:.4f}   {r['null_any']:.4f}   {r['analytic_power']:.4f} {r['mc_se']:.4f}")

with open("../runs/52/power/results.csv", newline="") as f:
    recorded = list(csv.DictReader(f))
same = all(int(a["n"]) == b["n"] and a["correction"] == b["correction"] and math.isclose(float(a["power"]), b["power"])
           and math.isclose(float(a["null_any"]), b["null_any"]) for a, b in zip(recorded, rows))
print("\nrows:", len(rows), " equal to the recorded results.csv:", same and len(recorded) == len(rows))

# %% [markdown]
# **What to notice.** Exact agreement with the record. Read two columns. `power`: how often the real effect on the first configuration is detected. `null_any`: when **no** configuration has any effect, how often at least one of them crosses the cutoff by luck.

# %% [markdown]
# ## Step 4: how many pairs for 80% power?
#
# Solving the power formula for `n` (ignoring the tiny opposite tail) gives
# `n = ((z_cut + z_80) * sigma / delta) ** 2`, rounded up, where `z_80 = NormalDist().inv_cdf(0.8)`.
#
# **Say it aloud:** "n grows with the square of sigma over delta".
#
# **Predict first:** halving the effect you want to detect multiplies the required pairs by what factor?

# %%
z80 = NormalDist().inv_cdf(0.8)
n80 = math.ceil(((cutoff + z80) * SIGMA / abs(DELTA)) ** 2)
print(f"z_cut = {cutoff:.4f}, z_80 = {z80:.4f}")
print(f"pairs for 80% power at delta {DELTA}, sigma {SIGMA}: {n80}")
print(f"at half the effect: {math.ceil(((cutoff + z80) * SIGMA / abs(DELTA / 2)) ** 2)}")

ns = np.arange(2, 81)
fig, ax = plt.subplots(figsize=(6.5, 3.3))
for ratio, style in ((0.25, ":"), (0.5, "-"), (1.0, "--")):
    sh = ratio * np.sqrt(ns)
    pw = [NormalDist().cdf(-cutoff - s) + 1 - NormalDist().cdf(cutoff - s) for s in sh]
    ax.plot(ns, pw, style, label=f"delta / sigma = {ratio}")
ax.axhline(0.8, color="gray", lw=0.8); ax.axvline(n80, color="tab:red", ls="--", lw=0.8, label=f"n = {n80} (your settings)")
ax.plot([r["n"] for r in rows if r["configs"] == 1 and r["correction"] == "none"],
        [r["power"] for r in rows if r["configs"] == 1 and r["correction"] == "none"], "ko", label="chapter's simulated points")
ax.set(xlabel="paired seeds n", ylabel="power", ylim=(0, 1.02), title="Power against the number of pairs")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Halving the effect quadruples the pairs. The usual "three seeds" sits at the bottom left of the solid curve. Power depends only on the ratio `delta / sigma` and on `n`, so the planning question is always: how big is the effect I care about, measured in seed standard deviations?

# %% [markdown]
# ## Step 5: searching many configurations
#
# If you try `K` configurations and none of them does anything, each has an `ALPHA` chance of crossing the cutoff by luck. The chance that **at least one** does is `1 - (1 - ALPHA) ** K` for independent comparisons. The **Bonferroni** correction tests each at `ALPHA / K`, which restores the overall error rate and costs power.
#
# **Say it aloud:** "one minus the chance that all K stay quiet".
#
# **Predict first:** 8 configurations, no real effects, alpha 0.05: how often does a "winner" appear?

# %%
K = 8                                                  # <- edit me: configurations searched

print(f"1 - (1 - {ALPHA})**{K} = {1 - (1 - ALPHA) ** K:.4f}")
res = simulate(10, K, DELTA, SIGMA, 20000, 0, ALPHA)
for r in res:
    print(f"n = 10, k = {K}, {r['correction']:10s}: false 'winner' rate {r['null_any']:.4f}, power for the real effect {r['power']:.4f}")
strict = NormalDist().inv_cdf(1 - ALPHA / K / 2)
print(f"cutoff: {cutoff:.3f} uncorrected, {strict:.3f} with Bonferroni")

ks = np.arange(1, 21)
sim_any = [simulate(10, int(k), DELTA, SIGMA, 20000, 0, ALPHA) for k in ks]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
axes[0].plot(ks, 1 - (1 - ALPHA) ** ks, "k-", label="1 - (1 - alpha)^k")
axes[0].plot(ks, [s[0]["null_any"] for s in sim_any], "o", ms=4, label="simulated, uncorrected")
axes[0].plot(ks, [s[1]["null_any"] for s in sim_any], "s", ms=4, label="simulated, Bonferroni")
axes[0].axhline(ALPHA, color="gray", lw=0.8)
axes[0].set(xlabel="configurations searched k", ylabel="chance of a false winner", title="No real effect anywhere"); axes[0].legend(fontsize=8)
axes[1].plot(ks, [s[0]["analytic_power"] for s in sim_any], "o-", ms=4, label="uncorrected")
axes[1].plot(ks, [s[1]["analytic_power"] for s in sim_any], "s-", ms=4, label="Bonferroni")
axes[1].set(xlabel="configurations searched k", ylabel="power for one real effect (n = 10)", title="The price of the correction", ylim=(0, 1)); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** With a handful of configurations, a false winner appears in a large share of all-null searches; the correction pulls that back to `ALPHA` and the power for a real effect drops. Search breadth and repetitions are paid from the same budget: every extra configuration needs more seeds per configuration to keep the same power.

# %% [markdown]
# ## Step 6: the pilot, with a decision rule written before the runs
#
# The chapter's pilot measures the **noise** of a real paired comparison (Chapter 47's learning rates, 120 updates) on three seeds and lets a pre-registered rule decide **GO / NARROW / STOP**:
#
# - **GO** if the pairs needed for 80% power, at the pilot's SD, fit the budget;
# - **NARROW** if they fit only at the optimistic (low) end of the SD's 95% interval;
# - **STOP** otherwise.
#
# The pilot's six runs are recorded under `runs/47/` (seeds 0 and 1 in `sweep/`, seeds 2 and 3 in `replication/`). We read them; nothing is trained.
#
# **Say it aloud:** "the rule decides; I only supply the measurements".
#
# **Predict first:** the effect worth detecting is 0.05 nats and the budget is 10 pairs. For GO the SD must be at most about how much? (Use Step 4's formula backwards.)

# %%
PREREG = {"delta": 0.05, "budget_pairs": 10}           # <- edit me only to explore: in a real project this is frozen before the runs
PILOT_SEEDS = [0, 1, 2]                                # <- edit me: recorded seeds available are 0, 1, 2, 3

WHERE = {0: "sweep", 1: "sweep", 2: "replication", 3: "replication"}


def final_val(lr, seed):
    return json.loads(Path(f"../runs/47/{WHERE[seed]}/lr{lr}-s{seed}/done.json").read_text())["final_val"]


D = [final_val("0.001", s) - final_val("0.003", s) for s in PILOT_SEEDS]
sd = statistics.stdev(D)
dof = len(D) - 1
zq = NormalDist().inv_cdf
# Wilson-Hilferty approximation to the 97.5% point of chi-square with `dof` degrees of freedom
chi_hi = dof * (1 - 2 / (9 * dof) + zq(0.975) * math.sqrt(2 / (9 * dof))) ** 3
sd_low = sd * math.sqrt(dof / chi_hi)
pairs_needed = lambda s: math.ceil(((zq(0.975) + zq(0.8)) * s / PREREG["delta"]) ** 2)
decision = "GO" if pairs_needed(sd) <= PREREG["budget_pairs"] else "NARROW" if pairs_needed(sd_low) <= PREREG["budget_pairs"] else "STOP"
sd_for_go = PREREG["delta"] * math.sqrt(PREREG["budget_pairs"]) / (zq(0.975) + zq(0.8))

print("paired differences:", ", ".join(f"{v:+.6f}" for v in D), f" mean = {statistics.mean(D):+.6f}")
print(f"sd = {sd:.6f}   optimistic end of its 95% interval ~ {sd_low:.6f}")
print(f"pairs for 80% power: at the pilot SD {pairs_needed(sd)}, at the optimistic SD {pairs_needed(sd_low)}")
print(f"budget = {PREREG['budget_pairs']} pairs  ->  decision = {decision}")
print(f"largest SD that would give GO: {sd_for_go:.4f}")

# %%
pilot_power = {n: simulate(n, 1, PREREG["delta"], round(sd, 6), 20000, 0, 0.05)[0]["power"] for n in (3, 10, 40)}
print("power at the pilot SD, from power_sim.simulate:", pilot_power)

sds = np.linspace(0.01, 0.2, 200)
need = ((zq(0.975) + zq(0.8)) * sds / PREREG["delta"]) ** 2
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(sds, need, "k-", label="pairs needed for 80% power")
ax.axhline(PREREG["budget_pairs"], color="tab:green", ls="--", label=f"budget = {PREREG['budget_pairs']} pairs")
ax.axvspan(sd_low, sd, color="tab:orange", alpha=0.2, label="pilot SD down to its optimistic end")
ax.axvline(sd, color="tab:orange")
ax.axvline(sd_for_go, color="tab:green", ls=":", label=f"SD needed for GO = {sd_for_go:.3f}")
ax.set(xlabel="SD of one paired difference (nats)", ylabel="pairs", yscale="log", title=f"Pilot decision: {decision}")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The rule's verdict is printed above, and the plot shows why: the whole orange band (even its optimistic end) lies where the black curve is above the budget line. That is a result about the **budget**, not about learning rates: the pilot cannot say which rate is better, and it says the planned study could not either. The cheap pilot saved the expensive study. The printed differences, SD and decision are the ones the chapter records for the author's laptop; the power values match its 0.2062 (ten pairs) and 0.6147 (forty) if you compare with the printed dictionary.

# %% [markdown]
# ## Try it
#
# Each exercise: change a value, **predict**, run, compare. A worked answer cell follows each one.
#
# ### Try it 1: add the fourth recorded seed
#
# Seed 3 is also on disk. Predict whether a four-pair pilot changes the decision. Then say why adding it *after* seeing a STOP would be wrong in a real project.

# %%
# Worked answer 1
D4 = [final_val("0.001", s) - final_val("0.003", s) for s in (0, 1, 2, 3)]
sd4 = statistics.stdev(D4); dof4 = len(D4) - 1
chi4 = dof4 * (1 - 2 / (9 * dof4) + zq(0.975) * math.sqrt(2 / (9 * dof4))) ** 3
sd4_low = sd4 * math.sqrt(dof4 / chi4)
dec4 = "GO" if pairs_needed(sd4) <= PREREG["budget_pairs"] else "NARROW" if pairs_needed(sd4_low) <= PREREG["budget_pairs"] else "STOP"
print("differences:", [round(v, 6) for v in D4])
print(f"sd {sd4:.6f} (three pairs: {sd:.6f}), optimistic {sd4_low:.6f}; pairs needed {pairs_needed(sd4)} / {pairs_needed(sd4_low)} -> {dec4}")

# %% [markdown]
# **Answer in words.** Compare the printed decision with Step 6's. Whatever it says, the process matters more than the outcome: adding seeds until the rule gives the answer you hoped for is optional stopping, and it turns a decision rule into a formality. If the pilot is to have four seeds, the pre-registration says four before the first run.

# %% [markdown]
# ### Try it 2: the winner's curse
#
# Take the Step 1 setting (small study, low power). Among the studies that **do** detect the effect, what is the average estimated effect, compared with the true one?

# %%
# Worked answer 2
rng2 = np.random.default_rng(0)
est = rng2.normal(DELTA, SIGMA, size=(200000, N)).mean(axis=1)
detected = np.abs(est / se) > cutoff
print(f"true effect {DELTA};  mean estimate over all studies {est.mean():.4f}")
print(f"share detected {detected.mean():.3f};  mean estimate among detections {est[detected].mean():.4f}"
      f"  ({est[detected].mean() / DELTA:.1f} times the truth)")
print(f"share of detections with the wrong sign: {(est[detected] < 0).mean():.3f}")

# %% [markdown]
# **Answer in words.** A low-power study can only cross the cutoff when noise pushes the estimate far from zero, so the "significant" results exaggerate the effect several-fold, and a few even have the wrong sign. If you only publish (or only believe) the detections, you systematically overestimate. This is one more reason to plan for power before the study and to report every run.

# %% [markdown]
# ### Try it 3: what does the budget buy?
#
# The chapter's planning example assumes a run takes a quarter of an hour. With 5 Spark-hours for the confirmatory stage and 8 configurations, how many pairs per configuration can you afford, and what power does that give for an effect of half an SD, with Bonferroni?

# %%
# Worked answer 3
HOURS = 5.0                                            # <- edit me: hours for the confirmatory stage
RUN_HOURS = 0.25                                       # <- edit me: assumed duration of one run
CONFIGS = 8                                            # <- edit me
runs_total = HOURS / RUN_HOURS
pairs_each = int(runs_total // (2 * CONFIGS))
print(f"{HOURS} h / {RUN_HOURS} h per run = {runs_total:.0f} runs = {runs_total / 2:.0f} pairs in total -> {pairs_each} pair(s) per configuration")
print(f"with one configuration instead: {int(runs_total // 2)} pairs")
for k, n_pairs in ((CONFIGS, max(pairs_each, 2)), (1, int(runs_total // 2))):
    r = simulate(n_pairs, k, 0.01, 0.02, 20000, 0, 0.05)[1]
    print(f"  k = {k}, n = {n_pairs}: power with Bonferroni {r['analytic_power']:.3f}")

# %% [markdown]
# **Answer in words.** Spread over eight configurations the budget buys about one pair each (`simulate` needs at least two, so the first line is already generous) and the power is tiny; concentrated on one pre-chosen contrast it buys ten pairs and several times the power, still well short of 80%. The chapter's advice follows: search cheaply in a pilot, then spend the confirmatory budget on one frozen contrast, or narrow the claim.
