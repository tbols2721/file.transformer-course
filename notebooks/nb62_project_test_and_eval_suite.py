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
# # Notebook 62: A results table from raw rows, a bootstrap by hand and the regression gate
#
# Companion to [Chapter 62: Project, the test and eval suite for this repository](../tutorial/62_project_test_and_eval_suite_for_this_repo.md), sections 62.8 (the evaluation bank) and 62.9 (the statistics and the regression decision).
# The functions are imported from `code/evals/suite/evaluate.py` (`gate`, the suite's fixed-bank regression gate) and `code/eval/bootstrap_ci.py` (`bootstrap_ci`); nothing is copied. The chapter's full evaluation ran on a GPU (Qwen2.5-0.5B on the DGX Spark); this notebook **reads** its saved per-item rows from `runs/62/eval-full-final/` and never writes there. No model is loaded.
#
# **What you can tinker with**
# - which recorded task you open, and the item whose raw row is printed
# - a small list of per-item scores: the bootstrap, one resample at a time, with the number of resamples and the seed
# - a list of paired differences (candidate minus baseline)
# - how many items of a recorded task you make regress, and the gate's margin
# - the bootstrap seed and resample count at the pass/fail boundary
# - the number of clean reruns behind a "no flakes seen" statement
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. Nothing is written to disk.
#
# **How to use each step.** Before each code cell: what it does, a **Say it aloud** line, and a **Predict first** prompt. After it: **What to notice**.

# %% [markdown]
# ## Step 0: import the suite's functions
#
# The suite is a Python **package**: a folder (`code/evals/suite/`) with an `__init__.py`, imported with dots. For `from evals.suite import evaluate` to work, the folder that *contains* `evals` (that is `code/`) must be on `sys.path`.
#
# **Say it aloud:** `from evals.suite import evaluate` is "from the package evals dot suite, bring in the module evaluate".

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")

import copy
import json
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from evals.suite import evaluate
from eval.bootstrap_ci import bootstrap_ci
# %matplotlib inline

RUN = Path("../runs/62/eval-full-final")               # recorded full-bank run: read only
candidate = json.loads((RUN / "candidate.json").read_text())
print("top-level keys of candidate.json:", list(candidate))
print("policy  :", candidate["policy"])
print("tasks   :", list(candidate["tasks"]))
print("model   :", candidate["tasks"]["arithmetic"]["model"]["model"], "on", candidate["tasks"]["arithmetic"]["model"]["device"])

# %% [markdown]
# **What to notice.** `candidate.json` is the **sealed** summary of one run: per-task scores plus four code hashes (scorer, adapter, harness, statistics) and the gate policy. The device printed is the one the recorded run used; this notebook only reads its output.

# %% [markdown]
# ## Step 1: one raw row
#
# Under each task folder, `report.json` keeps one row per item: the item's ID and content hash, the model's actual response, and the score. A results table is only as good as these rows, so look at one before any averaging.
#
# **Say it aloud:** `report["rows"][ITEM]` is "the row at position ITEM in the list stored under the key rows".
#
# **Predict first:** the arithmetic scorer wants the answer after the word `FINAL:`. What will the response text of a correct row look like?

# %%
TASK = "arithmetic"                                    # <- edit me: any task printed in Step 0
ITEM = 0                                               # <- edit me: which row to print

report = json.loads((RUN / TASK / "report.json").read_text())
row = report["rows"][ITEM]
print("id        :", row["id"])
print("item hash :", row["item_sha256"][:16], "...")
print("metadata  :", {k: v for k, v in row["metadata"].items() if k != "group"})
print("response  :", row["response"])
print("score     :", row["score"], " error:", row["error"])
wrong = next(r for r in report["rows"] if r["score"] == 0)
print("\nfirst wrong row:", wrong["id"], "| asked:", wrong["metadata"].get("expression"), "| response:", repr(wrong["response"]["text"][:60]))

# %% [markdown]
# **What to notice.** A row carries enough to re-check the score by eye: the question, the gold answer, the response. It also shows a wrong one. Reading failures is the cheapest validity check there is: a "wrong" answer that is actually right means the scorer, not the model, is at fault.

# %% [markdown]
# ## Step 2: rebuild the results table from the raw rows
#
# For every task we recompute the item count and the mean score from the rows, and compare with the two places the summary is stored: `report.json`'s own `accuracy` block and the sealed `candidate.json`.
#
# **Say it aloud:** `sum(scores) / len(scores)` is "the total of the scores divided by how many there are", the mean.
#
# **Predict first:** should the three numbers per task agree exactly, or only to a few digits?

# %%
table = []
print(f"{'task':16s} {'n':>4s} {'mean from rows':>15s} {'report.json':>12s} {'candidate.json':>15s}  agree  errors")
for name, sealed in candidate["tasks"].items():
    rep = json.loads((RUN / name / "report.json").read_text())
    scores = [r["score"] for r in rep["rows"]]
    mean_rows = sum(scores) / len(scores)
    agree = math.isclose(mean_rows, rep["accuracy"]["mean"]) and math.isclose(mean_rows, sealed["mean"]) and len(scores) == sealed["n"]
    errors = sum(r["error"] is not None for r in rep["rows"])
    table.append((name, scores, rep["accuracy"]))
    print(f"{name:16s} {len(scores):4d} {mean_rows:15.4f} {rep['accuracy']['mean']:12.4f} {sealed['mean']:15.4f}  {agree}   {errors}")

# %%
fig, ax = plt.subplots(figsize=(8, 3.4))
names = [t[0] for t in table]
means = [t[2]["mean"] for t in table]
lows = [t[2]["mean"] - t[2]["low"] for t in table]
highs = [t[2]["high"] - t[2]["mean"] for t in table]
ax.bar(range(len(names)), means, yerr=[lows, highs], capsize=4, color="tab:blue", alpha=0.75)
for i, t in enumerate(table):
    ax.text(i, 1.07, f"n={len(t[1])}", ha="center", fontsize=8)
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
ax.set(ylim=(0, 1.16), ylabel="mean score", title="Recorded full bank: mean and stored 95% bootstrap interval per task")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The table rebuilt from rows agrees with both stored summaries, and no row carries an error. Look at the error bars next to the `n=` labels: the small banks have intervals that cover a large part of the 0-to-1 axis. A bank whose interval collapses to nothing (every item scored the same) is not "certain"; resampling identical values can only return the same value.

# %% [markdown]
# ## Step 3: the bootstrap, one resample at a time
#
# The **bootstrap** asks: "if I had drawn a different set of items from the same pool, how much would my mean move?" We have no other items, so we imitate a new draw by picking `n` items **with replacement** from the ones we have (an item can be picked twice or not at all), and recompute the mean. Repeat many times; the middle 95% of those means is the interval.
#
# The chapter's worked vector is `[1, 1, 1, 0]`.
#
# **Say it aloud:** `rng.integers(len(x), size=len(x))` is "draw len-x whole numbers, each between 0 and len-x minus one: the positions of the items picked for this resample".
#
# **Predict first:** with four items, three of them right, what are *all* the values a resampled mean can take?

# %%
SCORES = [1, 1, 1, 0]                                  # <- edit me: one score per item
SEED = 0                                               # <- edit me

x = np.asarray(SCORES, dtype=float)
rng = np.random.default_rng(SEED)
print("observed mean:", x.mean())
for i in range(5):
    picked = rng.integers(len(x), size=len(x))
    print(f"  resample {i}: positions {picked.tolist()} -> scores {x[picked].tolist()} -> mean {x[picked].mean()}")
print("possible means:", sorted({k / len(x) for k in range(len(x) + 1)}) if set(SCORES) <= {0, 1} else "(not a 0/1 vector)")
print("plug-in standard error sqrt(p(1-p)/n):", math.sqrt(x.mean() * (1 - x.mean()) / len(x)))

# %% [markdown]
# **What to notice.** Each resample is the same four scores reshuffled with repeats, so the mean can only land on a handful of values. More resamples describe this small set of possibilities more precisely; they do not create new evidence about the model.

# %% [markdown]
# ## Step 4: a thousand resamples and the percentile interval
#
# `bootstrap_ci` draws its resamples in blocks of 256 rows (a memory bound): one call `rng.integers(n, size=(rows, n))` makes a whole table of positions, one row per resample. We repeat exactly that by hand and take the 2.5% and 97.5% quantiles of the resampled means.
#
# **Say it aloud:** `np.quantile(means, [0.025, 0.975])` is "the values below which 2.5 percent and 97.5 percent of the means fall".
#
# **Predict first:** will the lower end of the interval be nearer 0.25, 0.5 or 0.75?

# %%
RESAMPLES = 1000                                       # <- edit me

rng = np.random.default_rng(SEED)
blocks = []
for start in range(0, RESAMPLES, 256):
    rows = min(256, RESAMPLES - start)
    positions = rng.integers(len(x), size=(rows, len(x)))        # (rows, n) table of picked positions
    blocks.append(x[positions].mean(axis=1))                       # one mean per row
means_boot = np.concatenate(blocks)
low, high = np.quantile(means_boot, [0.025, 0.975])
values, counts = np.unique(means_boot, return_counts=True)
print("resampled means and how often each occurred:", dict(zip(values.tolist(), counts.tolist())))
print(f"by hand        : mean {x.mean()}, interval [{low}, {high}]")
print("bootstrap_ci   :", bootstrap_ci(SCORES, resamples=RESAMPLES, seed=SEED))
numbers = json.loads(Path("../runs/62/numbers.json").read_text())
print("recorded (runs/62/numbers.json, accuracy_bootstrap):", numbers["accuracy_bootstrap"])

fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(values, counts, width=0.08, color="tab:blue", alpha=0.8)
ax.axvline(low, color="tab:red", ls="--", label="2.5% and 97.5% quantiles"); ax.axvline(high, color="tab:red", ls="--")
ax.axvline(x.mean(), color="k", lw=1, label="observed mean")
ax.set(xlabel="mean of one resample", ylabel="how many resamples", title=f"{RESAMPLES} bootstrap means of {SCORES}")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The by-hand interval equals `bootstrap_ci`'s and the chapter's recorded one. The interval is very wide: four items support almost no claim. The histogram has only five bars, which is the real message of a tiny bank.

# %% [markdown]
# ## Step 5: paired differences
#
# To compare a candidate with a baseline, subtract **item by item** (same ID), then bootstrap the differences. The chapter's example: four items, the candidate loses one.
#
# **Say it aloud:** `[c - b for c, b in zip(cand, base)]` is "walk the two lists side by side; candidate's score minus baseline's".
#
# **Predict first:** the mean difference is -0.25. Does the interval include 0?

# %%
BASE = [1, 1, 1, 0]                                    # <- edit me: baseline score per item
CAND = [1, 1, 0, 0]                                    # <- edit me: candidate score on the same items, same order

delta = [c - b for c, b in zip(CAND, BASE)]
print("differences:", delta, " mean:", sum(delta) / len(delta))
print("bootstrap_ci(delta):", bootstrap_ci(delta, resamples=1000))
print("recorded paired_delta:", numbers["paired_delta"])
chance_absent = (1 - 1 / len(delta)) ** len(delta)
print(f"chance that one particular item is absent from a resample: (1 - 1/{len(delta)})**{len(delta)} = {chance_absent:.4f}")

# %% [markdown]
# **What to notice.** The interval reaches 0 because the single regressed item is simply missing from a good share of resamples (the printed chance). With four items, "one item changed" cannot be told from "nothing changed"; the gate below has to make a decision anyway, and it does so with a declared margin.

# %% [markdown]
# ## Step 6: the gate on the recorded run
#
# `evaluate.gate(candidate, baseline)` first checks that the two runs are comparable (same policy, same code hashes, same items, same parameters, no runner errors), then, per task, bootstraps the paired differences and passes when the interval's **lower** end is at least `-margin`.
#
# First the wiring check: a run compared with itself. Then the repository's stored baseline, `runs/evals/baseline.json`, which may or may not still be comparable.
#
# **Predict first:** a run compared with itself: what are the paired differences, and what is the decision?

# %%
self_result = evaluate.gate(candidate, candidate)
print("candidate vs itself: passed =", self_result["passed"])
print("  arithmetic interval:", self_result["tasks"]["arithmetic"]["paired"])
print("  interpretation     :", self_result["interpretation"])

stored_path = Path("../runs/evals/baseline.json")
if stored_path.exists():
    stored = json.loads(stored_path.read_text())
    differing = [k for k in candidate if candidate[k] != stored[k]]
    print("\nfields that differ between the recorded run and runs/evals/baseline.json:", differing or "none")
    try:
        print("gate against the stored baseline: passed =", evaluate.gate(candidate, stored)["passed"])
    except ValueError as exc:
        print("gate against the stored baseline: ERROR", exc)
else:
    print("\nruns/evals/baseline.json is not present on this machine; skipping that comparison")

# %% [markdown]
# **What to notice.** Self-comparison gives all-zero differences, a zero-width interval and a pass. That proves the plumbing works; it is **not** evidence about model quality. The second comparison shows the gate's first line of defence: it compares code hashes *before* scores. If the printout says `ERROR incompatible harness_hash`, the harness file was edited after the run was recorded (the chapter describes exactly this event in section 62.10), and the gate refuses to call the two runs comparable rather than guess.

# %% [markdown]
# ## Step 7: make items regress and watch the decision
#
# We copy the recorded run, flip `K` correct arithmetic items to wrong in the copy, and gate the copy against the original. Then we sweep `K` to find where the decision changes.
#
# `copy.deepcopy` makes an independent copy, so editing it leaves the original untouched.
#
# **Say it aloud:** "pass when the lower bound of the paired interval is at least minus the margin".
#
# **Predict first:** the arithmetic bank has 200 items and the margin is 0.05. A naive reading says "up to 10 lost items are allowed" (10/200 = 0.05). How many lost items do you think the gate really tolerates?

# %%
K = 6                                                  # <- edit me: how many correct items to break
GATE_TASK = "arithmetic"                               # <- edit me: which task to damage


def regress(run, task, k):
    """A copy of `run` in which the first k correct items of `task` are scored 0."""
    out = copy.deepcopy(run)
    right = [r for r in out["tasks"][task]["scores"] if r["score"] == 1]
    for r in right[:k]:
        r["score"] = 0.0
    return out


res = evaluate.gate(regress(candidate, GATE_TASK, K), candidate)
print(f"{K} items of {GATE_TASK} broken:", res["tasks"][GATE_TASK], "-> overall passed =", res["passed"])

margin = candidate["policy"]["margin"]
n_task = candidate["tasks"][GATE_TASK]["n"]
ks = list(range(0, 13))
sweep = [evaluate.gate(regress(candidate, GATE_TASK, k), candidate)["tasks"][GATE_TASK] for k in ks]
for k, s in zip(ks, sweep):
    print(f"  k = {k:2d}: mean {s['paired']['mean']:+.4f}, lower bound {s['paired']['low']:+.4f} -> {'PASS' if s['passed'] else 'FAIL'}")
largest_pass = max(k for k, s in zip(ks, sweep) if s["passed"])
print("largest k that still passes:", largest_pass, " naive margin * n =", margin * n_task)

fig, ax = plt.subplots(figsize=(7, 3.3))
m = np.array([s["paired"]["mean"] for s in sweep]); lo = np.array([s["paired"]["low"] for s in sweep]); hi = np.array([s["paired"]["high"] for s in sweep])
ax.fill_between(ks, lo, hi, alpha=0.25, label="95% paired bootstrap interval")
ax.plot(ks, m, "o-", ms=3, label="mean difference")
ax.axhline(-margin, color="tab:red", ls="--", label=f"-margin = {-margin}")
ax.axvline(largest_pass + 0.5, color="gray", ls=":")
ax.set(xlabel=f"items of {GATE_TASK} broken (of {n_task})", ylabel="candidate - baseline", title="The lower edge of the band decides, not the mean")
ax.legend(fontsize=8, loc="lower left"); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The decision flips well before the *mean* reaches the margin: the gate judges the band's lower edge, so it tolerates about half of what the naive "margin times n" reading suggests. The chapter's small-bank table states the same boundary for a 200-item bank; the next cell compares with its recorded file.

# %%
small = json.loads(Path("../runs/research/reference/ch62/gate-small-bank.json").read_text())
cases = {"one_of_6_regresses": [-1] + [0] * 5, "one_up_one_down_of_6": [-1, 1] + [0] * 4,
         "one_of_200_regresses": [-1] + [0] * 199, "five_of_200_regress": [-1] * 5 + [0] * 195,
         "six_of_200_regress": [-1] * 6 + [0] * 194}
for name, diffs in cases.items():
    got = bootstrap_ci(diffs, resamples=1000)
    print(f"{name:22s} mean {got['mean']:+.4f} low {got['low']:+.4f} -> {'PASS' if got['low'] >= -margin else 'FAIL'}"
          f"   equals recorded: {got == small[name]}")

# %% [markdown]
# **What to notice.** On a six-item bank a single changed item fails the gate, even a swap whose net change is zero. There the gate effectively demands "no item changed", which is the honest reading of six items.

# %% [markdown]
# ## Step 8: does the decision depend on the bootstrap's seed?
#
# The bootstrap is itself random. The suite fixes its seed (0), so a rerun gives the same answer. But at the boundary a different seed could tip the decision. We take the boundary case from the sweep and its neighbour, and recompute the lower bound under many seeds, once with few resamples and once with the suite's count.
#
# **Say it aloud:** "same data, different resampling seed: the spread of the lower bound is noise added by the method, not by the model".
#
# **Predict first:** at 100 resamples, will every seed agree on pass or fail for the boundary case? At 1000?

# %%
N_SEEDS = 200                                          # <- edit me: how many bootstrap seeds to try
BOUNDARY_K = largest_pass                              # <- edit me: number of regressed items (of n_task)

diffs_boundary = [-1] * BOUNDARY_K + [0] * (n_task - BOUNDARY_K)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True, sharex=True)
for ax, resamples in zip(axes, (100, candidate["policy"]["bootstrap_resamples"])):
    lows_seed = np.array([bootstrap_ci(diffs_boundary, resamples=resamples, seed=s)["low"] for s in range(N_SEEDS)])
    share = float(np.mean(lows_seed >= -margin))
    print(f"{resamples:5d} resamples: lower bound from {lows_seed.min():+.4f} to {lows_seed.max():+.4f} over {N_SEEDS} seeds;"
          f" share of seeds that PASS: {share:.3f}")
    vals, cnts = np.unique(np.round(lows_seed, 4), return_counts=True)
    ax.bar(vals, cnts, width=0.0035, color=["tab:blue" if v >= -margin - 1e-12 else "tab:orange" for v in vals])
    ax.axvline(-margin - 0.0025, color="tab:red", ls="--")
    ax.tick_params(axis="x", labelsize=8)
    ax.set(xlabel="lower bound of the paired interval", title=f"{resamples} resamples (orange = FAIL)")
axes[0].set_ylabel("number of seeds")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Same data, same items, and with few resamples the verdict depends on the seed of the *statistics*. More resamples narrow the spread (compare the two printed ranges and pass shares), and the bars to the right of the dashed line are passes that sit on or just above the margin. Two lessons: fix and record the seed (the suite hashes its statistics code into the gate for this reason), and never read a boundary pass as comfortable.

# %% [markdown]
# ## Step 9: negative controls, the gate must reject broken inputs
#
# A gate that passes a good run has shown little; it must also **refuse** bad ones. Each case below damages a copy of the recorded run in one way.
#
# **Predict first:** a score stored as `NaN` ("not a number", the result of a failed computation). Should that count as 0, be skipped, or stop the gate?

# %%
def damaged(change):
    out = copy.deepcopy(candidate)
    change(out)
    return out


controls = {
    "severe regression (all recall items wrong)": damaged(lambda r: [s.update(score=0.0) for s in r["tasks"]["recall"]["scores"]]),
    "a NaN score": damaged(lambda r: r["tasks"]["papers"]["scores"][0].update(score=float("nan"))),
    "a missing item": damaged(lambda r: r["tasks"]["papers"]["scores"].pop()),
    "a duplicated ID": damaged(lambda r: r["tasks"]["papers"]["scores"].__setitem__(1, dict(r["tasks"]["papers"]["scores"][0]))),
    "changed protocol (temperature)": damaged(lambda r: r["tasks"]["papers"]["params"].update(temperature=0.7)),
    "changed scorer code hash": damaged(lambda r: r.update(scorer_hash="0" * 64)),
    "a runner error on one item": damaged(lambda r: r["tasks"]["papers"]["scores"][0].update(error="timeout")),
    "a whole task dropped": damaged(lambda r: r["tasks"].pop("recall")),
}
for name, run in controls.items():
    try:
        print(f"{name:44s} -> {'PASS' if evaluate.gate(run, candidate)['passed'] else 'FAIL'}")
    except (ValueError, KeyError, TypeError) as exc:
        print(f"{name:44s} -> ERROR: {exc}")

# %% [markdown]
# **What to notice.** A real regression gives FAIL (a decision). Every malformed input gives ERROR with a reason (no decision). None gives PASS. Dropping the weakest task would raise the average, which is exactly why "task set differs" is an error and not a silent improvement.

# %% [markdown]
# ## Step 10: ten clean reruns, how flaky could the suite still be?
#
# The chapter reran the fast test tier ten times; `runs/62/flakes/report.json` records each return code and duration. Zero failures in `n` runs does not mean the failure rate is zero. The largest rate `p` still compatible (at 95%) with seeing no failure in `n` independent runs solves `(1 - p)**n = 0.05`, so `p = 1 - 0.05**(1/n)`.
#
# **Say it aloud:** "one minus the n-th root of five hundredths".
#
# **Predict first:** after 10 clean runs, is the bound nearer 3%, 10% or 25%?

# %%
flake_runs = json.loads(Path("../runs/62/flakes/report.json").read_text())
codes = [r["returncode"] for r in flake_runs]
secs = np.array([r["seconds"] for r in flake_runs])
n_runs = len(codes)
print("return codes:", codes, "-> failures:", sum(c != 0 for c in codes), "of", n_runs)
print("upper 95% bound on the failure rate: 1 - 0.05**(1/n) =", 1 - 0.05 ** (1 / n_runs))
print("recorded flake_upper_95            :", numbers["flake_upper_95"])
print(f"seconds per run: min {secs.min():.2f}, median {np.median(secs):.2f}, max {secs.max():.2f}, standard deviation {secs.std(ddof=1):.2f}")
for runs_needed in (10, 30, 100, 300):
    print(f"  {runs_needed:4d} clean runs -> bound {1 - 0.05 ** (1 / runs_needed):.4f}")

# %% [markdown]
# **What to notice.** Ten clean runs still allow a failure rate of about one in four. "I reran it ten times" is weak evidence of stability. The timings also spread: one run is visibly slower than the median, so a time budget set from a single run would be a guess.

# %% [markdown]
# ## Try it
#
# Each exercise: change a value, **predict**, run, compare. A worked answer cell follows each one.
#
# ### Try it 1: the two-item bank
#
# For the bank `[0, 1]`, list every possible resampled mean and its probability before running.

# %%
# Worked answer 1
two = [0, 1]
print("all four equally likely resamples:", [(a, b, (a + b) / 2) for a in two for b in two])
print("so the means 0, 0.5, 1 have probabilities 1/4, 1/2, 1/4")
print("bootstrap_ci:", bootstrap_ci(two, resamples=1000))
print("recorded possible means:", numbers["bootstrap_two_item_means"])

# %% [markdown]
# **Answer in words.** Two picks from two items give four equally likely resamples, so the mean is 0 or 1 a quarter of the time each and 0.5 half of the time. The 95% interval is the whole range: a two-item bank says nothing about a rate.

# %% [markdown]
# ### Try it 2: a larger margin
#
# With margin 0.10 instead of 0.05, predict the largest number of broken arithmetic items that still passes. (The gate reads the margin from the run's `policy`, and both runs must carry the same policy.)

# %%
# Worked answer 2
NEW_MARGIN = 0.10                                      # <- edit me
base2 = copy.deepcopy(candidate); base2["policy"]["margin"] = NEW_MARGIN
passing = []
for k in range(0, 26):
    cand2 = regress(base2, "arithmetic", k)
    if evaluate.gate(cand2, base2)["tasks"]["arithmetic"]["passed"]:
        passing.append(k)
print("largest k that passes with margin", NEW_MARGIN, ":", max(passing), " (naive margin * n =", NEW_MARGIN * n_task, ")")
print("with margin", margin, "it was:", largest_pass)

# %% [markdown]
# **Answer in words.** Again noticeably fewer than "margin times n". The band around the mean costs part of the margin; the larger the bank, the thinner the band and the closer the gate comes to the naive reading.

# %% [markdown]
# ### Try it 3: gains somewhere else do not buy a regression
#
# Break 8 arithmetic items and repair every wrong `papers` item. The average over all tasks goes up. Predict the overall gate decision.

# %%
# Worked answer 3
mixed = regress(candidate, "arithmetic", 8)
for r in mixed["tasks"]["papers"]["scores"]:
    r["score"] = 1.0
res3 = evaluate.gate(mixed, candidate)
for name in ("arithmetic", "papers"):
    print(f"{name:11s} mean difference {res3['tasks'][name]['paired']['mean']:+.4f}, lower bound {res3['tasks'][name]['paired']['low']:+.4f}, passed {res3['tasks'][name]['passed']}")
print("overall passed:", res3["passed"])

# %% [markdown]
# **Answer in words.** The gate is `all(...)` over tasks: each task must clear its own margin. A large gain on one task cannot pay for a regression on another, which is a policy choice you should be able to defend: a per-task gate protects each capability, an averaged gate would let them trade.

# %% [markdown]
# ### Try it 4: how many clean reruns for a 1% claim?
#
# Solve `1 - 0.05**(1/n) <= 0.01` for `n` before running.

# %%
# Worked answer 4
n_needed = math.ceil(math.log(0.05) / math.log(1 - 0.01))
print("n = ln(0.05) / ln(0.99), rounded up:", n_needed)
print("check:", 1 - 0.05 ** (1 / n_needed), "<= 0.01, and with one run fewer:", 1 - 0.05 ** (1 / (n_needed - 1)))

# %% [markdown]
# **Answer in words.** About three hundred clean runs (the "rule of three": roughly 3 divided by the rate you want to exclude). Reliability claims are expensive; say how many runs stand behind yours.
