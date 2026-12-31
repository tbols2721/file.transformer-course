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
# # Notebook 64: A pre-registered seed-spread measurement, checked step by step
#
# Companion to [Chapter 64: AI research as science](../tutorial/64_ai_research_as_science.md), the 🧠 question and the 🔬 experiment (with sections 64.2, measurement, and 64.3, inference).
# The functions are imported from `code/research/analyze_ch64.py` (`summarize`, the chapter's analysis) and `code/research/ch47_experiment.py` (`paired_summary`); nothing is copied. The chapter's six training runs (about a minute of CPU training with the Chapter 47 trainer) are **not** repeated here: the notebook reads the author's recorded trials in `runs/research/reference/ch64/` and never writes there. Step 3 says so again where it matters.
#
# **What you can tinker with**
# - the registered threshold for the spread (and see why changing it afterwards is not allowed)
# - which seeds are included in the summary
# - the number of bootstrap resamples over validation windows (the instrument's own noise)
# - a simulated "true" spread and number of seeds: how well can three pairs estimate a standard deviation?
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. Nothing is written to disk.
#
# **How to use each step.** Before each code cell: what it does, a **Say it aloud** line, and a **Predict first** prompt. After it: **What to notice**.

# %% [markdown]
# ## Step 0: import the chapter's functions
#
# **Say it aloud:** `from analyze_ch64 import summarize` is "from the file analyze_ch64.py, bring in the function summarize".

# %%
import sys
sys.path.insert(0, "../code/research")
sys.path.insert(0, ".")

import json
import math
import statistics
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from analyze_ch64 import summarize
from ch47_experiment import paired_summary
# %matplotlib inline

REF = Path("../runs/research/reference/ch64")          # the author's recorded trials: read only
trials = sorted(p.name for p in REF.iterdir() if p.is_dir())
print("trial directories:", trials)
print("files in one trial:", sorted(p.name for p in (REF / trials[0]).iterdir()))

# %% [markdown]
# **What to notice.** Six directories: two learning rates times three seeds. The name `lr0.003-s5` reads "peak learning rate 0.003, seed 5". Each holds its configuration, its training log (`metrics.jsonl`), per-window validation losses and a final `done.json`.

# %% [markdown]
# ## Step 1: read the prediction that was written first
#
# A **pre-registration** is a dated note, written before the runs exist, that fixes the question, the measurement, the stopping rule and what would count as the prediction failing. Its job is to stop you from choosing the rule after seeing the result. We print the author's and pull the threshold out of its text.
#
# `re.search(pattern, text)` looks for a pattern in a string; `(\d+\.\d+)` captures "digits, a dot, digits".
#
# **Say it aloud:** "the prediction fails if the standard deviation is at most the threshold".
#
# **Predict first:** *your* turn, before any result below. How large do you expect the spread (sample standard deviation, in nats per character) of the paired improvement across three seeds to be? Will all three seeds favour the larger learning rate? Write both down.

# %%
import re

prereg = (REF / "preregistration.md").read_text()
for line in prereg.splitlines():
    print("|", line)
REGISTERED = float(re.search(r"Prediction fails if SD <= (\d+\.\d+)", prereg).group(1))
print("\nregistered threshold read from the text:", REGISTERED)

# %% [markdown]
# **What to notice.** The note names the metric, the seeds, the stop rule ("no replacement seeds"), the failure condition, and it admits its own limits (three observations, no timestamp authority). It also says the earlier Chapter 47 results had already been seen: this is an extension, not a blind first test.

# %% [markdown]
# ## Step 2: one trial's raw record
#
# The measurement is the **validation loss**: the model's average negative log probability of the true next character on held-out text, in **nats per character**. Lower is better. `done.json` stores it before training (`initial_val`), after training (`final_val`), and for a model that only knows character frequencies (`unigram_val`), a sanity baseline.
#
# **Say it aloud:** `done["final_val"]` is "the value stored under the key final_val".
#
# **Predict first:** an untrained model over a vocabulary of V characters guesses uniformly, so its loss is about `ln(V)`. Will `initial_val` be above or below the unigram baseline?

# %%
def load(directory, lr, seed):
    trial = Path(directory) / f"lr{lr}-s{seed}"
    return json.loads((trial / "done.json").read_text()), json.loads((trial / "config.json").read_text())


done, config = load(REF, "0.001", 4)
for key in ("lr", "seed", "steps", "params", "initial_val", "unigram_val", "final_val", "tokens"):
    print(f"{key:12s}: {done[key]}")
print("vocabulary size V:", len(config["vocabulary"]), " ln(V) =", round(math.log(len(config["vocabulary"])), 4))
print("validation targets scored:", config["val_targets"], " in", len(config["eval_starts"]), "fixed windows of", config["block"], "characters")
print("training seconds recorded:", round(done["seconds"], 2))

# %% [markdown]
# **What to notice.** The untrained loss sits near `ln(V)`, above the unigram baseline; the trained loss is below both. That ordering is a check on the **instrument**: if a trained model scored worse than character frequencies, you would distrust the evaluation before interpreting any difference. The validation windows are fixed, so every trial is scored on exactly the same characters.

# %% [markdown]
# ## Step 3: rebuild the results table from the raw files
#
# For each seed we read the two arms' `final_val` and subtract: **control minus candidate** (control = 0.001, candidate = 0.003). Positive means the larger rate ended with the lower loss.
#
# Then we check our table against the chapter's function `summarize` and against the stored `summary.json`. (This notebook does not retrain: **recorded path**.)
#
# **Say it aloud:** `control - candidate` is "the control's loss minus the candidate's; positive favours the candidate".
#
# **Predict first:** look at your Step 1 prediction. Now it gets tested.

# %%
SEEDS = [4, 5, 6]
rows = []
print("seed   control   candidate   improvement")
for seed in SEEDS:
    control = load(REF, "0.001", seed)[0]["final_val"]
    cand = load(REF, "0.003", seed)[0]["final_val"]
    rows.append({"seed": seed, "control": control, "candidate": cand, "improvement": control - cand})
    print(f"{seed:4d}  {control:.6f}   {cand:.6f}   {control - cand:+.6f}")

ch_rows, ch_d = summarize(REF)
stored = json.loads((REF / "summary.json").read_text())
print("\nsame as analyze_ch64.summarize(REF):", rows == ch_rows)
print("same as the stored summary.json    :", rows == stored["rows"])

# %% [markdown]
# **What to notice.** One seed has a **negative** improvement: there the larger rate was slightly worse. The other two favour it clearly. A single run would have told one of two opposite stories depending on the seed you happened to pick.

# %% [markdown]
# ## Step 4: mean and sample standard deviation, by hand
#
# The **mean** is the sum divided by the count. The **sample standard deviation** measures spread: subtract the mean from each value, square, add up, divide by `n - 1` (not `n`: one degree of freedom was used to estimate the mean), take the square root.
#
# **Say it aloud:** "the square root of: the sum of squared deviations from the mean, over n minus one".
#
# **Predict first:** the three improvements are roughly 0.00, 0.08 and 0.08. Is their standard deviation nearer 0.005, 0.05 or 0.5?

# %%
d = [r["improvement"] for r in rows]
n = len(d)
mean_d = sum(d) / n
deviations = [v - mean_d for v in d]
squares = [v * v for v in deviations]
sd_d = math.sqrt(sum(squares) / (n - 1))
print("differences        :", [round(v, 6) for v in d])
print("mean               :", round(mean_d, 6))
print("deviations         :", [round(v, 6) for v in deviations])
print("squared deviations :", [round(v, 8) for v in squares])
print(f"sum / (n - 1)      : {sum(squares):.8f} / {n - 1} = {sum(squares) / (n - 1):.8f}")
print("sample SD          :", round(sd_d, 6))

ps = paired_summary([r["control"] for r in rows], [r["candidate"] for r in rows])
print("\nch47_experiment.paired_summary: mean", round(ps["mean"], 6), " sample_sd", round(ps["sample_sd"], 6))
print("stored summary.json           : mean", round(stored["paired_mean"], 6), " sample_sd", round(stored["paired_sd"], 6))
print("matches by hand:", math.isclose(ps["sample_sd"], sd_d) and math.isclose(stored["paired_sd"], sd_d))

# %% [markdown]
# **What to notice.** The spread is about as large as the mean itself. "The larger rate improves the loss by the mean" is a sentence the data cannot carry on its own: the honest report gives every pair, the mean **and** the spread.

# %% [markdown]
# ## Step 5: check the registered criterion
#
# The rule was fixed in Step 1. Now it decides, mechanically.
#
# **Say it aloud:** "prediction met if the sample SD is greater than the registered threshold".
#
# **Predict first:** met or not?

# %%
THRESHOLD = REGISTERED                                 # <- edit me ONLY to see what a different registration would have decided

met = sd_d > THRESHOLD
print(f"sample SD {sd_d:.6f} > threshold {THRESHOLD}: prediction met = {met}")
print("stored summary.json says prediction_met =", stored["prediction_met"])
print("seeds favouring the larger rate:", sum(v > 0 for v in d), "of", n)

print("\nthresholds from 0.00 to 0.10 and the verdict each would give:")
for t in (0.0, 0.02, 0.04, 0.047, 0.048, 0.06, 0.10):
    print(f"  threshold {t:5.3f} -> prediction met: {sd_d > t}")

# %% [markdown]
# **What to notice.** The verdict depends on the threshold, and there is a threshold on either side of the measured SD. That is the whole reason the threshold must be written down **before** the runs: after seeing the SD you could pick whichever verdict you like, and the "test" would test nothing. Editing `THRESHOLD` here is fine for understanding the mechanism; in a real project the registered value stays as written and a failed prediction goes into the log.

# %% [markdown]
# ## Step 6: plot every run, then the paired differences
#
# The training log has the validation loss at a few checkpoints. Left: all six curves. Middle: the final losses, with a grey line joining the two arms of each seed. Right: the three paired improvements with their mean and a band of plus or minus one sample SD.
#
# **Say it aloud:** "one line per run; nothing averaged away".
#
# **Predict first:** do the two learning rates separate cleanly at the end, or do the curves overlap?

# %%
def val_curve(lr, seed):
    lines = (REF / f"lr{lr}-s{seed}" / "metrics.jsonl").read_text().splitlines()
    logged = [json.loads(line) for line in lines]
    return [r["step"] for r in logged if "val_loss" in r], [r["val_loss"] for r in logged if "val_loss" in r]


fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
for lr, color in (("0.001", "tab:blue"), ("0.003", "tab:orange")):
    for seed, marker in zip(SEEDS, "osD"):
        steps, vals = val_curve(lr, seed)
        axes[0].plot(steps, vals, marker=marker, color=color, ms=4, lw=1, label=f"lr {lr}, seed {seed}")
axes[0].set(xlabel="training step", ylabel="validation loss (nats/char)", title="All six runs")
axes[0].legend(fontsize=7)
inset = axes[1]
for lr, color in (("0.001", "tab:blue"), ("0.003", "tab:orange")):
    finals = [load(REF, lr, s)[0]["final_val"] for s in SEEDS]
    inset.plot([0 if lr == "0.001" else 1] * len(SEEDS), finals, "o", color=color, ms=4)
for r in rows:
    inset.plot([0, 1], [r["control"], r["candidate"]], color="gray", lw=0.8)
inset.set_xticks([0, 1]); inset.set_xticklabels(["lr 0.001", "lr 0.003"])
inset.set_xlim(-0.4, 1.4); inset.set(ylabel="final validation loss", title="Final loss, the two arms of a seed joined")

axes[2].axhline(0, color="k", lw=0.8)
axes[2].axhspan(mean_d - sd_d, mean_d + sd_d, color="tab:green", alpha=0.15, label="mean ± 1 sample SD")
axes[2].axhline(mean_d, color="tab:green", ls="--", label="mean")
axes[2].plot(range(n), d, "ko", ms=7)
axes[2].set_xticks(range(n)); axes[2].set_xticklabels([f"seed {s}" for s in SEEDS])
axes[2].set(ylabel="control - candidate (nats/char)", title="Paired improvement (above 0 favours 0.003)")
axes[2].set_xlim(-0.4, n - 0.6)
axes[2].legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** At the last step the two colours overlap: the spread among seeds within one learning rate is comparable to the gap between rates. In the middle panel one grey line is nearly flat. On the right, zero lies only just outside the band.

# %% [markdown]
# ## Step 7: why pair? Compare the spreads
#
# Each arm has its own seed-to-seed spread. If the two arms were unrelated, the SD of a difference would be `sqrt(sd_control**2 + sd_candidate**2)`. Pairing by seed (same initialization, same batch order) can make it smaller, if a "lucky" seed is lucky for both arms.
#
# **Say it aloud:** "the unpaired spread of a difference is the root of the sum of the two squared spreads".
#
# **Predict first:** is the paired SD smaller than the unpaired figure here? By a lot?

# %%
controls = [r["control"] for r in rows]
cands = [r["candidate"] for r in rows]
sd_c, sd_k = statistics.stdev(controls), statistics.stdev(cands)
print(f"control   mean {statistics.mean(controls):.6f}  sample SD {sd_c:.6f}")
print(f"candidate mean {statistics.mean(cands):.6f}  sample SD {sd_k:.6f}")
unpaired = math.sqrt(sd_c ** 2 + sd_k ** 2)
print(f"unpaired SD of a difference: sqrt({sd_c:.4f}**2 + {sd_k:.4f}**2) = {unpaired:.6f}")
print(f"paired SD (Step 4)         : {sd_d:.6f}")
corr = float(np.corrcoef(controls, cands)[0, 1])
print("correlation between the two arms across seeds:", round(corr, 3))
print("stored: control", round(stored["control_sd"], 6), " candidate", round(stored["candidate_sd"], 6))

# %% [markdown]
# **What to notice.** Pairing helped only a little here: the correlation between arms across these three seeds is modest, so a seed that is good for one rate is not reliably good for the other. Pairing is still the right design (it can only remove shared noise), but it is not magic, and with three seeds the correlation itself is barely measured.

# %% [markdown]
# ## Step 8: how precise is the instrument within one seed?
#
# There are two different sources of uncertainty:
#
# - **training-history noise**: a different seed gives a different model (the spread above);
# - **measurement noise**: the validation set is a finite sample of text; a different set of windows would give a slightly different loss for the *same* two models.
#
# `window_losses.json` stores the loss of every validation window. For one seed, we take the per-window difference between the arms and bootstrap over windows: resample the windows with replacement and recompute the mean difference.
#
# **Say it aloud:** "resample the windows, keep the two models fixed".
#
# **Predict first:** for the seed whose improvement was slightly negative, will the window bootstrap interval exclude zero?

# %%
RESAMPLES = 2000                                       # <- edit me
BOOT_SEED = 0                                          # <- edit me

rng = np.random.default_rng(BOOT_SEED)
window_ci = []
for seed in SEEDS:
    wc = np.array(json.loads((REF / f"lr0.001-s{seed}" / "window_losses.json").read_text()))
    wk = np.array(json.loads((REF / f"lr0.003-s{seed}" / "window_losses.json").read_text()))
    wd = wc - wk                                        # (W,) per-window improvement
    picks = rng.integers(len(wd), size=(RESAMPLES, len(wd)))
    boots = wd[picks].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    window_ci.append((wd.mean(), lo, hi))
    print(f"seed {seed}: {len(wd)} windows, mean difference {wd.mean():+.6f}, window-bootstrap 95% interval [{lo:+.4f}, {hi:+.4f}],"
          f" standard error {wd.std(ddof=1) / math.sqrt(len(wd)):.4f}")
print("mean over windows equals final_val difference:", all(math.isclose(w[0], r["improvement"], abs_tol=1e-6) for w, r in zip(window_ci, rows)))
typical_half = float(np.mean([(hi - lo) / 2 for _, lo, hi in window_ci]))
print(f"typical half-width from windows: {typical_half:.4f}   seed-to-seed sample SD: {sd_d:.4f}")

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.axhline(0, color="k", lw=0.8)
for i, (m, lo, hi) in enumerate(window_ci):
    ax.errorbar([i], [m], yerr=[[m - lo], [hi - m]], fmt="o", color="k", capsize=5)
ax.axhspan(mean_d - sd_d, mean_d + sd_d, color="tab:green", alpha=0.15, label="mean ± 1 SD across seeds")
ax.set_xticks(range(n)); ax.set_xticklabels([f"seed {s}" for s in SEEDS]); ax.set_xlim(-0.4, n - 0.6)
ax.set(ylabel="control - candidate (nats/char)", title="Bars: uncertainty from the finite validation set")
ax.legend(fontsize=8, loc="lower right"); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Within a seed the instrument is fairly precise: the two positive seeds are clearly positive, and the negative seed's interval straddles zero (for *that pair of models* the rates are indistinguishable). The disagreement **between** seeds is larger than the error bars within them. So the spread is not the validation set being too small; it is real variation between training histories. More validation text would not fix it; only more seeds describe it.

# %% [markdown]
# ## Step 9: how well can three pairs estimate a spread?
#
# The pre-registration says "three observations estimate spread very imprecisely". We can see how imprecisely by simulation: pretend the true SD is known, draw 3 differences from a bell curve many times, and look at the sample SDs that come out.
#
# **Say it aloud:** `draws.std(axis=1, ddof=1)` is "the sample standard deviation of each row; ddof equals one means divide by n minus one".
#
# **Predict first:** if the true SD were exactly the registered threshold, in what share of three-seed studies would the sample SD come out *above* the threshold: about 5%, about 40%, or about 95%?

# %%
TRUE_SD = REGISTERED                                   # <- edit me: the spread you pretend is the truth
N_PAIRS = 3                                            # <- edit me: seeds per study
STUDIES = 20000                                        # <- edit me
SIM_SEED = 0                                           # <- edit me

sim = np.random.default_rng(SIM_SEED)
draws = sim.normal(0.0, TRUE_SD, size=(STUDIES, N_PAIRS))
sample_sds = draws.std(axis=1, ddof=1)
q = np.quantile(sample_sds, [0.025, 0.5, 0.975])
print(f"true SD {TRUE_SD}; sample SD from {N_PAIRS} pairs: 2.5% {q[0]:.4f}, median {q[1]:.4f}, 97.5% {q[2]:.4f}")
print("ratio of the 97.5% to the 2.5% point:", round(q[2] / q[0], 1))
print("share of studies with sample SD above the threshold:", round(float(np.mean(sample_sds > REGISTERED)), 3))
print("share of studies with sample SD at least as large as the one measured:", round(float(np.mean(sample_sds >= sd_d)), 4))

fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.hist(sample_sds, bins=80, color="tab:blue", alpha=0.8)
ax.axvline(TRUE_SD, color="k", lw=1, label=f"true SD = {TRUE_SD}")
ax.axvline(sd_d, color="tab:red", ls="--", label=f"measured SD = {sd_d:.4f}")
ax.set(xlabel=f"sample SD from {N_PAIRS} pairs", ylabel="number of simulated studies", title="Three pairs measure a spread very loosely")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** With three pairs the sample SD ranges over more than an order of magnitude for the same true SD, and if the truth sat exactly at the threshold the study would land above it in a sizeable minority of cases: on its own, "SD above threshold" from three pairs is weak. The last printed share is what makes this result informative anyway: a sample SD as large as the measured one would be rare if the true spread were only the threshold. The simulation assumes a bell curve, which three points cannot check; treat it as an aid to judgment, not a p-value for the paper.

# %% [markdown]
# ## Try it
#
# Each exercise: change a value, **predict**, run, compare. A worked answer cell follows each one.
#
# ### Try it 1: the same data with a population denominator
#
# Recompute the SD dividing by `n` instead of `n - 1`. Predict the ratio of the two.

# %%
# Worked answer 1
pop_sd = statistics.pstdev(d)
print("divide by n - 1:", round(sd_d, 6), "  divide by n:", round(pop_sd, 6))
print("ratio:", round(sd_d / pop_sd, 6), " = sqrt(n / (n - 1)) =", round(math.sqrt(n / (n - 1)), 6))

# %% [markdown]
# **Answer in words.** With three values the two conventions differ by more than a fifth. The chapter states "all SDs use the sample denominator"; a number without that statement cannot be compared with someone else's.

# %% [markdown]
# ### Try it 2: what if the unlucky seed had been left out?
#
# Drop the seed with the negative improvement. Predict the new mean and SD, then explain why doing this in a report would be wrong.

# %%
# Worked answer 2
kept = [r for r in rows if r["improvement"] > 0]
dk = [r["improvement"] for r in kept]
print("kept seeds:", [r["seed"] for r in kept])
print("mean:", round(statistics.mean(dk), 6), " (was", round(mean_d, 6), ")")
print("sample SD:", round(statistics.stdev(dk), 6), " (was", round(sd_d, 6), ")")
print("prediction 'SD > threshold' would now be met:", statistics.stdev(dk) > REGISTERED)

# %% [markdown]
# **Answer in words.** The mean jumps and the spread collapses: the story becomes "a consistent improvement", and the registered prediction flips. Nothing about the models changed; one observation was removed **because of its value**. The pre-registration forbids exactly this ("no replacement seeds", "preserve failures"). An exclusion rule is legitimate only if it was written before the data and does not look at the outcome.

# %% [markdown]
# ### Try it 3: an interval for the mean improvement
#
# With `n` paired differences, a 95% interval for the mean is `mean ± t * SD / sqrt(n)`, where `t` comes from Student's t distribution with `n - 1` degrees of freedom (for large `n` it approaches 1.96). Predict whether the interval includes zero. (The pre-registration promised a description and **no** p-value; this is an exercise, not part of the registered analysis.)

# %%
# Worked answer 3
from scipy import stats

t_crit = float(stats.t.ppf(0.975, df=n - 1))
se = sd_d / math.sqrt(n)
print(f"t for {n - 1} degrees of freedom: {t_crit:.3f}  (large-sample value: {float(stats.norm.ppf(0.975)):.3f})")
print(f"standard error SD / sqrt(n) = {se:.6f}")
print(f"95% interval for the mean: [{mean_d - t_crit * se:+.4f}, {mean_d + t_crit * se:+.4f}]")

# %% [markdown]
# **Answer in words.** With two degrees of freedom the multiplier is more than twice the familiar 1.96, and the interval comfortably includes zero. Three seeds cannot establish the sign of the average effect; they can show that the effect varies, which is what was registered.

# %% [markdown]
# ### Try it 4: how many seeds to pin the spread down?
#
# Using the Step 9 simulation with the measured SD as the truth, how many pairs are needed before the 2.5%-to-97.5% range of the sample SD is within a factor of two?

# %%
# Worked answer 4
sim4 = np.random.default_rng(1)
for pairs in (3, 5, 10, 20, 30, 50):
    s = sim4.normal(0.0, sd_d, size=(20000, pairs)).std(axis=1, ddof=1)
    lo4, hi4 = np.quantile(s, [0.025, 0.975])
    print(f"{pairs:3d} pairs: sample SD between {lo4:.4f} and {hi4:.4f}  (ratio {hi4 / lo4:.1f})")

# %% [markdown]
# **Answer in words.** Tens of pairs, not three. A spread is harder to measure than a mean. The six trials answered the registered yes/no question; a claim such as "the seed SD is 0.05" would need a much larger, separately planned study.
