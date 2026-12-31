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
# # Notebook 48: Scoring a forecast you wrote before the experiment
#
# Companion to [Chapter 48: Research taste](../tutorial/48_research_taste.md), section 48.5 (calibrate taste against outcomes) and its 🔬 experiment.
# The functions are imported from `code/research/taste_experiment.py` (`brier`, `summarize`); nothing is copied. The chapter's six training runs are **not** repeated: the notebook reads the author's recorded forecast and runs in `runs/48/calibration/` (**recorded path**) and never writes there; the one file it saves goes to a temporary directory.
#
# **What you can tinker with**
# - your own probability, predicted difference and plausible interval for the recorded experiment (write them *before* Step 3)
# - which seeds enter the summary
# - a simulated forecaster: how many forecasts, how overconfident, and what one Brier score can and cannot tell you
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU.
#
# **How to use each step.** Before each code cell: what it does, a **Say it aloud** line, and a **Predict first** prompt. After it: **What to notice**.

# %% [markdown]
# ## Step 0: import the chapter's functions
#
# **Say it aloud:** `import taste_experiment as te` is "import the file taste_experiment.py and call it te".

# %%
import sys
sys.path.insert(0, "../code/research")
sys.path.insert(0, ".")

import contextlib
import io
import json
import math
import statistics
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import taste_experiment as te
# %matplotlib inline

REF = Path("../runs/48/calibration")                   # the author's forecast and runs: read only
TMP = Path(tempfile.mkdtemp(prefix="nb48_"))           # the only place this notebook writes
print("run directories:", sorted(p.name for p in REF.iterdir() if p.is_dir()))
print("other files    :", sorted(p.name for p in REF.iterdir() if p.is_file() and p.suffix != ".txt") + ["summary.txt", "... .stdout.txt"])

# %% [markdown]
# **What to notice.** Six runs (two learning rates times three seeds), plus `prediction.json`: the forecast, saved before any of the runs existed.

# %% [markdown]
# ## Step 1: read the registered forecast
#
# A useful forecast has three parts: the **event** (a yes/no statement that the experiment will settle), a **probability** for it, and a **size** with a plausible range. It also fixes the protocol, so the experiment cannot be reshaped afterwards.
#
# **Say it aloud:** "probability 0.8 that the mean final loss at the higher rate is below the baseline's".

# %%
prediction = json.loads((REF / "prediction.json").read_text())
for key in ("event", "probability", "predicted_delta", "interval", "endpoint", "seeds", "steps", "lrs", "prior_exposure", "stop"):
    print(f"{key:15s}: {prediction[key]}")

# %% [markdown]
# **What to notice.** The difference is defined as **higher minus baseline**, so a negative number means the higher learning rate won. The record admits prior exposure (an earlier sweep had been read) and fixes the stop rule: six runs, no retuning.

# %% [markdown]
# ## Step 2: write your own forecast now
#
# Before looking at any result: a tiny one-layer GPT trained for 60 updates at peak learning rate 0.001 or 0.003. Will the higher rate give the lower validation loss on average over three seeds? By how many nats?
#
# **Predict first:** fill in the three values below. They are scored in Steps 4 and 5.

# %%
MY_PROBABILITY = 0.7                                   # <- edit me: your probability that the higher rate wins
MY_DELTA = -0.20                                       # <- edit me: your predicted mean difference (higher minus baseline, nats)
MY_INTERVAL = (-0.40, -0.02)                           # <- edit me: a range you would be surprised to miss

print("author:", prediction["probability"], prediction["predicted_delta"], prediction["interval"])
print("you   :", MY_PROBABILITY, MY_DELTA, list(MY_INTERVAL))

# %% [markdown]
# ## Step 3: rebuild the results table from the raw logs
#
# Each run's `metrics.jsonl` has one JSON record per evaluation; the last one is the endpoint. For each seed we take the final validation loss of both arms and subtract.
#
# **Say it aloud:** `rows[-1]["val_loss"]` is "the validation loss in the last record".

# %%
SEEDS = list(prediction["seeds"])                      # <- edit me: e.g. [0, 1] to see how the summary moves


def final_loss(lr, seed):
    lines = (REF / f"lr{lr}-s{seed}" / "metrics.jsonl").read_text().splitlines()
    return json.loads(lines[-1])["val_loss"]


deltas, base, high = [], [], []
print("seed  baseline_0.001  higher_0.003  delta")
for seed in SEEDS:
    lo_v, hi_v = final_loss(0.001, seed), final_loss(0.003, seed)
    base.append(lo_v); high.append(hi_v); deltas.append(hi_v - lo_v)
    print(f"{seed:4d}  {lo_v:14.6f}  {hi_v:12.6f}  {hi_v - lo_v:+.6f}")
mean_delta = statistics.mean(deltas)
sd_delta = statistics.stdev(deltas)
print(f"mean losses: {statistics.mean(base):.6f}, {statistics.mean(high):.6f}")
print(f"mean delta {mean_delta:+.6f}   paired sample SD {sd_delta:.6f}")

with contextlib.redirect_stdout(io.StringIO()) as captured:
    te.summarize(REF, summary=TMP / "summary.txt")
print("\nte.summarize on the recorded runs (saved to $TMP):")
print(captured.getvalue())
print("identical to the recorded summary.txt:", (TMP / "summary.txt").read_text() == (REF / "summary.txt").read_text())

# %% [markdown]
# **What to notice.** Every seed favours the higher rate, and the differences are several times their own spread. The by-hand table matches the chapter's function, whose output is byte-for-byte the recorded summary.

# %% [markdown]
# ## Step 4: score the direction with the Brier score
#
# The **outcome** `y` is 1 if the event happened, 0 if not. The **Brier score** of a probability `p` is `(p - y) ** 2`: the squared distance between what you said and what happened. 0 is perfect; 1 is the worst (certain and wrong); saying 0.5 always scores 0.25.
#
# **Say it aloud:** "p minus y, squared".
#
# **Predict first:** the author said 0.8 and the event happened. The score? And yours?

# %%
outcome = int(mean_delta < 0)
print("event happened (mean delta below 0):", outcome)
for who, p in (("author", prediction["probability"]), ("you", MY_PROBABILITY)):
    by_hand = (p - outcome) ** 2
    print(f"{who:6s}: p = {p}  ->  ({p} - {outcome})**2 = {by_hand:.6f}   te.brier: {te.brier(p, outcome):.6f}")

ps = np.linspace(0, 1, 101)
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(ps, (ps - 1) ** 2, label="event happens (y = 1)")
ax.plot(ps, (ps - 0) ** 2, label="event does not happen (y = 0)")
ax.axhline(0.25, color="gray", ls=":", label="always saying 0.5")
ax.plot([prediction["probability"]], [(prediction["probability"] - outcome) ** 2], "ko", label="author")
ax.plot([MY_PROBABILITY], [(MY_PROBABILITY - outcome) ** 2], "r^", label="you")
ax.set(xlabel="forecast probability p", ylabel="Brier score (lower is better)", title="What each probability would have scored")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Being right with more confidence scores better; being wrong with the same confidence would have cost far more (follow the other curve at the same `p`). That asymmetry is what stops you from saying 0.99 about everything.

# %% [markdown]
# ## Step 5: score the size separately
#
# Direction and size are different forecasts. For the size: the **absolute error** `|observed - predicted|`, and whether the observed mean fell inside the stated interval.
#
# **Predict first:** the author predicted -0.15 with range [-0.30, -0.05]. Hit or miss?

# %%
for who, d_pred, interval in (("author", prediction["predicted_delta"], prediction["interval"]), ("you", MY_DELTA, MY_INTERVAL)):
    hit = interval[0] <= mean_delta <= interval[1]
    print(f"{who:6s}: predicted {d_pred:+.3f}, observed {mean_delta:+.4f}, absolute error {abs(mean_delta - d_pred):.4f},"
          f" interval {list(interval)} hit: {hit}")
print(f"observed effect / author's predicted effect: {mean_delta / prediction['predicted_delta']:.2f}")

fig, ax = plt.subplots(figsize=(7, 2.8))
ax.axvspan(*prediction["interval"], color="tab:blue", alpha=0.15, label="author's interval")
ax.axvspan(*MY_INTERVAL, ymin=0.0, ymax=0.25, color="tab:red", alpha=0.25, label="your interval")
ax.axvline(prediction["predicted_delta"], color="tab:blue", ls="--", label="author's point forecast")
ax.plot(deltas, [0.5] * len(deltas), "k|", ms=22, label="one seed")
ax.errorbar([mean_delta], [0.5], xerr=[sd_delta], fmt="ko", capsize=5, label="mean ± 1 paired SD")
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks([]); ax.set(xlabel="higher minus baseline (nats); left of 0 means the higher rate wins", title="Right direction, wrong size")
ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1)); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The effect was more than twice as large as the author forecast and fell outside the stated range: direction right, size wrong. In the chapter's vocabulary that is a "near", not a "hit". Reporting only the good Brier score would hide the part of the forecast that was most informative to get wrong: the baseline was more undertrained than expected.

# %% [markdown]
# ## Step 6: is one Brier score evidence of good judgment?
#
# No, and a simulation shows why. Imagine a forecaster who says 0.8 for a series of events. If they are **calibrated**, 80% of those events happen. If they are **overconfident**, fewer do. We simulate many forecasting "careers" of `N_FORECASTS` each and look at the mean Brier score per career.
#
# **Say it aloud:** `rng.random(size) < TRUE_RATE` is "draw numbers between 0 and 1; an event happens when the draw is below the true rate".
#
# **Predict first:** with a single forecast at 0.8, what are the only two Brier scores possible? How often does a calibrated forecaster get the good one?

# %%
SAID = 0.8                                             # <- edit me: the probability the forecaster states
OVERCONFIDENT_RATE = 0.6                               # <- edit me: how often their "0.8" events really happen
N_FORECASTS = 20                                       # <- edit me: forecasts per career
CAREERS = 20000                                        # <- edit me
SEED = 0                                               # <- edit me

rng = np.random.default_rng(SEED)
print("one forecast at", SAID, ": Brier is", round((SAID - 1) ** 2, 4), "if it happens,", round(SAID ** 2, 4), "if not")
results = {}
for name, rate in (("calibrated", SAID), ("overconfident", OVERCONFIDENT_RATE)):
    happened = rng.random((CAREERS, N_FORECASTS)) < rate
    results[name] = ((SAID - happened) ** 2).mean(axis=1)
    expected = rate * (SAID - 1) ** 2 + (1 - rate) * SAID ** 2
    print(f"{name:14s}: expected Brier {expected:.4f}; simulated mean {results[name].mean():.4f};"
          f" share of single forecasts scoring {(SAID - 1) ** 2:.2f}: {happened[:, 0].mean():.3f}")
better = float(np.mean(results["overconfident"] <= results["calibrated"]))
print(f"share of careers of {N_FORECASTS} forecasts in which the overconfident forecaster scores at least as well: {better:.3f}")

fig, ax = plt.subplots(figsize=(6.5, 3.2))
bins = np.linspace(0, 0.7, 36)
ax.hist(results["calibrated"], bins=bins, alpha=0.6, label="calibrated")
ax.hist(results["overconfident"], bins=bins, alpha=0.6, label=f"overconfident (true rate {OVERCONFIDENT_RATE})")
ax.set(xlabel=f"mean Brier score over {N_FORECASTS} forecasts", ylabel="careers", title="Two forecasters, many simulated logs")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** A single forecast gives the good score most of the time **to both forecasters**, so the author's one good score says almost nothing about calibration. Even after a log of this length the two histograms overlap, and the overconfident forecaster comes out ahead in a noticeable share of careers. Calibration is a property of a long, complete record, which is why the chapter asks you to keep scoring forecasts, misses included.

# %% [markdown]
# ## Try it
#
# Each exercise: change a value, **predict**, run, compare. A worked answer cell follows each one.
#
# ### Try it 1: can you game the Brier score?
#
# Suppose you truly believe an event has probability 0.7. Is there a number other than 0.7 you could *say* to get a better expected score?

# %%
# Worked answer 1
BELIEF = 0.7                                           # <- edit me
say = np.linspace(0, 1, 101)
expected_score = BELIEF * (say - 1) ** 2 + (1 - BELIEF) * say ** 2
print("the stated probability with the lowest expected Brier score:", round(float(say[expected_score.argmin()]), 2))
for s in (0.5, BELIEF, 0.9, 1.0):
    print(f"  say {s:.2f}: expected score {BELIEF * (s - 1) ** 2 + (1 - BELIEF) * s ** 2:.4f}")

# %% [markdown]
# **Answer in words.** No. The expected score is lowest exactly when you say what you believe. A rule with that property is called a **proper scoring rule**; it rewards honesty, not bravado and not hedging.

# %% [markdown]
# ### Try it 2: how wide should the interval have been?
#
# How many paired standard deviations away from the observed mean was the author's point forecast? And how much wider would the interval have had to be?

# %%
# Worked answer 2
miss = abs(mean_delta - prediction["predicted_delta"])
print(f"miss: {miss:.4f} nats = {miss / sd_delta:.1f} paired SDs of the seed differences")
print(f"interval's lower end {prediction['interval'][0]} would have needed to reach {mean_delta:.4f}:"
      f" {abs(mean_delta - prediction['interval'][0]):.4f} nats further")
print(f"author's interval width: {prediction['interval'][1] - prediction['interval'][0]:.2f} nats")

# %% [markdown]
# **Answer in words.** The miss is many times the seed-to-seed spread, so it is not bad luck with seeds: the mental model behind the forecast was off. The seed spread is not the right yardstick for your own uncertainty about the effect; an interval should be as wide as your ignorance, and here it was too narrow on one side.

# %% [markdown]
# ### Try it 3: a small forecast log
#
# Score this made-up log of five resolved forecasts. Predict the mean Brier score and say whether it beats always answering 0.5.

# %%
# Worked answer 3
LOG = [(0.9, 1), (0.8, 1), (0.7, 0), (0.6, 1), (0.9, 0)]   # <- edit me: (stated probability, outcome)
scores = [te.brier(p, y) for p, y in LOG]
print("scores:", [round(s, 3) for s in scores])
print("mean Brier:", round(statistics.mean(scores), 4), " versus always 0.5:", 0.25)
print("mean stated probability:", round(statistics.mean(p for p, _ in LOG), 3), " share that happened:", statistics.mean(y for _, y in LOG))

# %% [markdown]
# **Answer in words.** The two confident misses dominate: the mean is worse than a forecaster who shrugs at every question. The last line is the simplest calibration check there is: the average stated probability is well above the share of events that happened, the signature of overconfidence. With five forecasts this is a hint, not a verdict (Step 6).
