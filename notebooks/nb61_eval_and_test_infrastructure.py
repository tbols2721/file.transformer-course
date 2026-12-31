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
# # Notebook 61: A release gate, a flaky test and a drift check, step by step
#
# Companion to [Chapter 61: Eval and test infrastructure](../tutorial/61_eval_and_test_infrastructure.md), sections 61.2 (gates), 61.3 (flakiness) and 61.5 (data tests and drift).
# The functions are imported from `code/evals/infra61/gate.py` (`interval`, `gate`, `digest`), `code/evals/infra61/experiments.py` (`wilson`, `arithmetic`) and `code/evals/data_checks.py` (`audit`, `psi`, `ks_distance`, `sequential`); nothing is copied. Each one is first rebuilt by hand in small steps and then checked against the imported function. The chapter's recorded evidence in `runs/61/evidence/` is **read** and never written; the one experiment this notebook reruns writes into a temporary directory.
#
# **What you can tinker with**
# - the gate policy: `alpha`, the accuracy `floor`, the regression `margin`, the time and token budgets
# - the fixture: how many items, how many the baseline gets right, how many failures the candidate repairs
# - the number of items `n` in the "verdict fixed by design" curve
# - a flaky test: its true failure probability, the number of attempts, the seed, the number of retries
# - two text slices for the drift check, and the bin edges of the PSI
# - the stream of scores given to the sequential (stop-early) gate
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. No model is loaded: the GPT-2 flake experiment is read from the chapter's recorded file (it needs a cached checkpoint), and the notebook says so where it does.
#
# **How to use each step.** Before each code cell: what it does, a **Say it aloud** line, and a **Predict first** prompt. After it: **What to notice**.

# %% [markdown]
# ## Step 0: import the chapter's functions
#
# `sys.path` is the list of folders Python searches when you write `import something`. We add the chapter's two code folders to it, then import by file name.
#
# **Say it aloud:** `from gate import interval, gate, digest` is "from the file gate.py, bring in the functions interval, gate and digest".

# %%
import sys
sys.path.insert(0, "../code/evals")
sys.path.insert(0, "../code/evals/infra61")
sys.path.insert(0, ".")

import copy
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from gate import digest, gate, interval
from data_checks import audit, ks_distance, normalized, psi, sequential
import experiments as ch61
# %matplotlib inline

EVIDENCE = Path("../runs/61/evidence")                 # recorded by the chapter's author: read only
TMP = Path(tempfile.mkdtemp(prefix="nb61_"))           # everything this notebook writes goes here
print("recorded evidence files:", sorted(p.name for p in EVIDENCE.glob("*.json")))
print("scratch directory      : $TMP (a fresh temporary folder)")

# %% [markdown]
# **What to notice.** The recorded files are the chapter's saved results: the two fixture records, the policy, the gate decision, the drift numbers, the flake attempts. We will rebuild most of them and compare.

# %% [markdown]
# ## Step 1: rebuild the chapter's result from scratch and compare with the record
#
# A recorded result is only trustworthy if rerunning the code gives it back. `ch61.arithmetic(out)` is the function the chapter ran; it builds the fixture, runs the gate and the drift checks, and saves JSON files into the folder `out`. We give it our temporary folder, then compare its `arithmetic.json` with the recorded one, key by key.
#
# (The function also prints its whole summary as one long line; `contextlib.redirect_stdout` catches that print so the cell stays readable.)
#
# **Say it aloud:** `rerun == recorded` is "the dictionary I just computed is equal, entry for entry, to the dictionary on disk".
#
# **Predict first:** the fixture is constructed with no randomness. Should the rerun match exactly, or only approximately?

# %%
import contextlib
import io

with contextlib.redirect_stdout(io.StringIO()):
    ch61.arithmetic(TMP)

rerun = json.loads((TMP / "arithmetic.json").read_text())
recorded = json.loads((EVIDENCE / "arithmetic.json").read_text())
print("files written to $TMP:", sorted(p.name for p in TMP.iterdir()))
for key in recorded:
    print(f"  {key:18s} rerun equals record: {rerun[key] == recorded[key]}")
print("whole summary identical:", rerun == recorded)

# %% [markdown]
# **What to notice.** Every section matches exactly. That is what "deterministic" buys: the comparison is `==`, with no tolerance to argue about. The rest of the notebook opens these sections one at a time.

# %% [markdown]
# ## Step 2: the fixture, a baseline and a candidate scored on the same items
#
# A **record** is one model's results on one suite: three hashes that say *which* suite, scorer and protocol, the time and tokens used, and one row per item with an `id`, an `item_hash` and a binary `score` (1 = correct, 0 = wrong or errored).
#
# The chapter's fixture is constructed, not measured: the baseline is wrong on every fifth item, and the candidate repairs some of those failures.
#
# **Say it aloud:** `int(i % MISS_EVERY != 0)` is "one if i is not a multiple of MISS_EVERY, otherwise zero".
#
# **Predict first:** with 1000 items and a miss on every fifth, how many does the baseline get right? If the candidate repairs 50 failures, what is the mean of the paired differences?

# %%
N_ITEMS = 1000                                         # <- edit me: number of items in the suite
MISS_EVERY = 5                                         # <- edit me: the baseline is wrong on every MISS_EVERY-th item
N_REPAIRED = 50                                        # <- edit me: how many baseline failures the candidate gets right


def make_records(n_items, miss_every, n_repaired):
    """The chapter's fixture (same construction as experiments.arithmetic), with the sizes as arguments."""
    base = {
        "suite_hash": digest("constructed-binary-fixture-v1"),
        "scorer_hash": digest("exact-v1"),
        "protocol_hash": digest("fixture-v1"),
        "model": "fixture-baseline", "elapsed_s": 1.0, "tokens": 0,
        "rows": [{"id": str(i), "item_hash": digest({"id": i}), "score": int(i % miss_every != 0)}
                 for i in range(n_items)],
    }
    cand = copy.deepcopy(base)
    cand["model"] = "fixture-candidate"
    failures = [i for i in range(n_items) if i % miss_every == 0]
    for i in failures[:n_repaired]:
        cand["rows"][i]["score"] = 1
    return base, cand


baseline, candidate = make_records(N_ITEMS, MISS_EVERY, N_REPAIRED)
b = [r["score"] for r in baseline["rows"]]
c = [r["score"] for r in candidate["rows"]]
d = [ci - bi for ci, bi in zip(c, b)]
print("one row            :", {k: (v[:12] + "..." if k == "item_hash" else v) for k, v in baseline["rows"][1].items()})
print("baseline correct   :", sum(b), "of", len(b))
print("candidate correct  :", sum(c), "of", len(c))
print("paired differences : +1 on", d.count(1), "items, 0 on", d.count(0), ", -1 on", d.count(-1))
print("mean difference    :", sum(d) / len(d))
print("same accuracies as the recorded fixture:",
      sum(c) / len(c) == recorded["gate"]["accuracy_ci"][0] and sum(d) / len(d) == recorded["gate"]["paired_ci"][0])

# %% [markdown]
# **What to notice.** The candidate never does worse on an item here, so every difference is 0 or +1. Pairing means "same item, two models": the difference list is built item by item, which is why each row carries an ID and a content hash.

# %% [markdown]
# ## Step 3: the Hoeffding interval, by hand
#
# We measured a mean on `n` items and want a range that the true mean (over all items we could have drawn) is unlikely to fall outside. Hoeffding's inequality gives a radius that depends only on `n`, on the allowed error `alpha`, and on the width `w` of the range each observation can take:
#
# `radius = w * sqrt( ln(2 / alpha) / (2 n) )`
#
# A score lies in [0, 1], so `w = 1`. A paired difference lies in [-1, 1], so `w = 2`. The policy's total `alpha` is split in half between the two intervals.
#
# **Say it aloud:** "the radius is the width, times the square root of: the natural log of two over alpha, divided by two n".
#
# **Predict first:** the paired interval uses `w = 2`. How many times wider than the accuracy interval is it?

# %%
ALPHA = 0.05                                           # <- edit me: total error allowance of the policy

n = len(c)
alpha_each = ALPHA / 2
inside = math.log(2 / alpha_each) / (2 * n)
print("alpha for each interval      :", alpha_each)
print("ln(2 / alpha_each)           :", round(math.log(2 / alpha_each), 6))
print("divided by 2n                :", round(inside, 8))
print("square root                  :", round(math.sqrt(inside), 6))
r_acc = 1 * math.sqrt(inside)
r_diff = 2 * math.sqrt(inside)
mean_c, mean_d = sum(c) / n, sum(d) / n
print(f"accuracy : {mean_c} +/- {r_acc:.6f}  ->  [{mean_c - r_acc:.6f}, {mean_c + r_acc:.6f}]")
print(f"paired   : {mean_d} +/- {r_diff:.6f}  ->  [{mean_d - r_diff:.6f}, {mean_d + r_diff:.6f}]")
print("ratio of the two radii       :", r_diff / r_acc)

print("\ngate.interval(c, alpha/2, width=1):", interval(c, alpha_each, width=1))
print("gate.interval(d, alpha/2, width=2):", interval(d, alpha_each, width=2))
print("matches by hand:", math.isclose(interval(d, alpha_each, width=2)[1], mean_d - r_diff))

# %% [markdown]
# **What to notice.** The scores never enter the radius: only `n`, `alpha` and the width do. The paired interval is exactly twice as wide, and its lower end is below zero. So the data are compatible with "the candidate is slightly worse": the gate can still pass (next step), but it would be wrong to say an improvement was established.

# %% [markdown]
# ## Step 4: the gate decision
#
# The gate is three questions, all of which must be answered yes:
#
# 1. is the **lower** end of the accuracy interval at least the `floor`?
# 2. is the **lower** end of the paired interval at least `-margin` (no regression larger than the margin)?
# 3. were the time and token budgets met?
#
# **Say it aloud:** "pass if the lower accuracy bound clears the floor, and the lower difference bound clears minus the margin, and the budgets hold".
#
# **Predict first:** using the two intervals above, a floor of 0.7 and a margin of 0.1: pass or fail?

# %%
POLICY = {
    "alpha": ALPHA,
    "floor": 0.7,                                      # <- edit me: required lower bound on accuracy
    "margin": 0.1,                                     # <- edit me: largest regression you agree to tolerate
    "max_seconds": 60,                                 # <- edit me
    "max_tokens": 10000,                               # <- edit me
}

q1 = mean_c - r_acc >= POLICY["floor"]
q2 = mean_d - r_diff >= -POLICY["margin"]
q3 = candidate["elapsed_s"] <= POLICY["max_seconds"] and candidate["tokens"] <= POLICY["max_tokens"]
print(f"1. accuracy lower bound {mean_c - r_acc:.4f} >= floor {POLICY['floor']}    : {q1}")
print(f"2. paired lower bound  {mean_d - r_diff:.4f} >= -margin {-POLICY['margin']} : {q2}")
print(f"3. budgets met                                   : {q3}")
print("by hand:", "PASS" if q1 and q2 and q3 else "FAIL")

decision = gate(candidate, baseline, POLICY)
print("\ngate(candidate, baseline, POLICY):")
for key in ("decision", "n", "accuracy_ci", "paired_ci", "budget_ok", "method"):
    print(f"  {key:12s}: {decision[key]}")
print("same decision as the recorded gate.json:",
      decision["decision"] == json.loads((EVIDENCE / "gate.json").read_text())["decision"])

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 2.6))
for ax, (mean, lo, hi), limit, name, label in (
        (axes[0], decision["accuracy_ci"], POLICY["floor"], "candidate accuracy", "floor"),
        (axes[1], decision["paired_ci"], -POLICY["margin"], "candidate - baseline", "-margin")):
    ax.errorbar([mean], [0], xerr=[[mean - lo], [hi - mean]], fmt="o", capsize=6, color="tab:blue")
    ax.axvline(limit, color="tab:red", ls="--", label=f"{label} = {limit}")
    ax.set_yticks([]); ax.set_xlabel(name); ax.legend(fontsize=8, loc="upper left")
    ax.set_title(f"lower end {lo:.3f} must be right of the red line", fontsize=9)
axes[1].axvline(0, color="gray", lw=0.8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Both blue intervals sit to the right of their red line, so the gate passes. In the right panel the interval crosses the grey zero line: "not worse by more than the margin" has been shown, "better" has not. A decision and a scientific claim are two different sentences.

# %% [markdown]
# ## Step 5: fail closed, the gate refuses a comparison it cannot trust
#
# "Fail closed" means: when something is wrong with the inputs, the answer is an error, never a pass. We break the candidate record in four ways and watch what `gate` does. `try: ... except ValueError as exc:` runs the call and, if it raises a `ValueError`, catches it so we can print the message instead of stopping the notebook.
#
# **Predict first:** if the candidate was run with a different prompt template (a different `protocol_hash`), should the gate report PASS, FAIL, or something else?

# %%
def broken(change):
    rec = copy.deepcopy(candidate)
    change(rec)
    return rec


cases = {
    "different protocol (other prompt settings)": broken(lambda r: r.update(protocol_hash=digest("fixture-v2"))),
    "one item missing": broken(lambda r: r["rows"].pop()),
    "one item's text edited (same id, new hash)": broken(lambda r: r["rows"][3].update(item_hash=digest("edited"))),
    "an error stored as None instead of 0": broken(lambda r: r["rows"][3].update(score=None)),
    "no rows at all (an empty dataset)": broken(lambda r: r.update(rows=[])),
}
for name, rec in cases.items():
    try:
        print(f"{name:45s} -> {gate(rec, baseline, POLICY)['decision']}")
    except (ValueError, TypeError) as exc:
        print(f"{name:45s} -> ERROR: {exc}")

over_budget = broken(lambda r: r.update(tokens=POLICY["max_tokens"] + 1))
print(f"{'one token over the budget':45s} -> {gate(over_budget, baseline, POLICY)['decision']}")

# %% [markdown]
# **What to notice.** Five broken inputs give an error with a reason; none gives a pass. An empty dataset is the classic silent green badge, and here it cannot happen. Going over budget is different: the inputs are valid and comparable, so the answer is a decision, FAIL. The command-line tool keeps the two apart with exit status 1 (fail) and 2 (error).

# %% [markdown]
# ## Step 6: how much of the verdict was fixed before any model ran?
#
# Take a candidate **identical** to the baseline. Its mean difference is exactly 0, so its lower paired bound is minus the radius. It passes question 2 only when the radius is at most the margin. The radius depends only on `n`. So for small suites this gate fails *every* candidate, however good: the verdict is decided by the design.
#
# We solve `2 * sqrt(ln(2 / (alpha/2)) / (2 n)) <= margin` for `n`, then check by running the real gate just below and at that `n`.
#
# **Say it aloud:** "n must be at least two times the log term, divided by the margin squared".
#
# **Predict first:** with margin 0.1, is the smallest workable suite nearer 100, 1000 or 10 000 items?

# %%
log_term = math.log(2 / (POLICY["alpha"] / 2))
n_min = math.ceil(2 * log_term / POLICY["margin"] ** 2)
print("ln(2 / (alpha/2))                 :", round(log_term, 4))
print("smallest n with radius <= margin  :", n_min)

for n_try in (n_min - 1, n_min):
    base_n, _ = make_records(n_try, MISS_EVERY, 0)
    same = copy.deepcopy(base_n); same["model"] = "identical-copy"
    policy_no_floor = dict(POLICY, floor=0.0)          # isolate question 2
    out = gate(same, base_n, policy_no_floor)
    print(f"  identical candidate, n = {n_try}: paired lower bound {out['paired_ci'][1]:.5f} -> {out['decision']}")

ns = np.unique(np.logspace(1.5, 4.3, 200).astype(int))
radius = 2 * np.sqrt(log_term / (2 * ns))
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.loglog(ns, radius, label="paired radius (same for every model)")
ax.axhline(POLICY["margin"], color="tab:red", ls="--", label=f"margin = {POLICY['margin']}")
ax.axvline(n_min, color="gray", ls=":", label=f"n = {n_min}")
ax.fill_between(ns, radius, POLICY["margin"], where=radius > POLICY["margin"], color="tab:red", alpha=0.12)
ax.set(xlabel="number of items n", ylabel="half-width of the paired interval",
       title="Shaded: every candidate fails, even a perfect copy")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** One item fewer than the printed threshold and an identical copy of the baseline fails; at the threshold it passes. Left of the dotted line the gate measures the suite size, not the model. Before trusting a gate, ask what it would say about a candidate you know to be fine.

# %% [markdown]
# ## Step 7: a flaky test is a failure *rate*, measured with an interval
#
# The chapter ran one GPT-2 test 50 times with 50 seeds: prompt "The capital of France is", sample one token, pass if it is exactly "Paris". This notebook does not load GPT-2; it reads the 50 recorded attempts from `runs/61/evidence/flakes.json` (**recorded path**).
#
# The estimate of the failure rate is `k / n`. The **Wilson interval** is the range of true rates compatible with seeing `k` failures in `n` attempts; unlike the simple "plus or minus" formula it behaves near 0 and 1.
#
# **Say it aloud:** `p_hat = k / n` is "p-hat, the observed failure fraction, is failures over attempts".
#
# **Predict first:** of 50 sampled attempts, how many pass? Will greedy decoding (always take the most likely token) fix the test?

# %%
flakes = json.loads((EVIDENCE / "flakes.json").read_text())
rows = flakes["rows"]
print("first six attempts:", [(r["seed"], r["token"], r["pass"]) for r in rows[:6]])
k = sum(not r["pass"] for r in rows)
n_att = len(rows)
print("failures k =", k, "of n =", n_att, " -> failure rate", k / n_att)
print("seeds that passed:", [r["seed"] for r in rows if r["pass"]])
print("greedy outputs (50 runs):", sorted(set(flakes["greedy_rows"])), "-> greedy failures:", flakes["greedy_failures"])

z = 1.959963984540054                                  # the 97.5% point of the normal curve (for a 95% interval)
p_hat = k / n_att
denominator = 1 + z * z / n_att
center = (p_hat + z * z / (2 * n_att)) / denominator
half = z * math.sqrt(p_hat * (1 - p_hat) / n_att + z * z / (4 * n_att * n_att)) / denominator
print(f"\nWilson by hand: center {center:.6f}, half-width {half:.6f} -> [{center - half:.6f}, {center + half:.6f}]")
print("ch61.wilson(k, n)        :", ch61.wilson(k, n_att))
print("recorded wilson_95       :", flakes["wilson_95"])
print("zero failures in 50      :", ch61.wilson(0, 50), " (the upper end is not zero)")

# %% [markdown]
# **What to notice.** Almost every attempt fails, and the interval's lower end is far above one half: this is not "an occasional flake", it is a wrong expectation. Greedy decoding is perfectly consistent and consistently fails. Consistency and correctness are separate properties. And zero failures in 50 attempts still leaves an upper bound well above zero.

# %% [markdown]
# ## Step 8: seeds and the spread of a result
#
# How much would the measured failure rate move if we repeated the whole 50-attempt study with other seeds? We cannot rerun GPT-2 here, so we simulate a test whose **true** failure probability we choose, repeat the study many times, and look at the spread. `rng.random(n) < p` draws `n` numbers between 0 and 1 and marks as failures those below `p`.
#
# **Say it aloud:** `(rng.random((STUDIES, ATTEMPTS)) < TRUE_P).sum(axis=1)` is "for each study, count how many of its attempts failed".
#
# **Predict first:** with a true rate of 0.2 and 50 attempts per study, what is the lowest and highest count you expect to see among 2000 studies?

# %%
TRUE_P = 0.2                                           # <- edit me: the test's true failure probability
ATTEMPTS = 50                                          # <- edit me: attempts in one study
STUDIES = 2000                                         # <- edit me: how many times we repeat the whole study
SEED = 0                                               # <- edit me

rng = np.random.default_rng(SEED)
counts = (rng.random((STUDIES, ATTEMPTS)) < TRUE_P).sum(axis=1)
print("first ten studies, failures out of", ATTEMPTS, ":", counts[:10].tolist())
print("smallest and largest count:", counts.min(), counts.max())
print("mean failure rate over studies:", round(counts.mean() / ATTEMPTS, 4), " (true:", TRUE_P, ")")
print("standard deviation of the rate:", round(counts.std() / ATTEMPTS, 4),
      " theory sqrt(p(1-p)/n):", round(math.sqrt(TRUE_P * (1 - TRUE_P) / ATTEMPTS), 4))
covered = np.mean([lo <= TRUE_P <= hi for lo, hi in (ch61.wilson(int(kk), ATTEMPTS) for kk in counts)])
print("share of studies whose Wilson interval contains the true rate:", round(float(covered), 4))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
axes[0].hist(counts / ATTEMPTS, bins=np.arange(counts.min() - 0.5, counts.max() + 1.5) / ATTEMPTS, color="tab:blue", alpha=0.8)
axes[0].axvline(TRUE_P, color="tab:red", ls="--", label="true rate")
axes[0].set(xlabel="measured failure rate in one study", ylabel="number of studies", title="Same test, different seeds")
axes[0].legend(fontsize=8)
for i, kk in enumerate(counts[:25]):
    lo, hi = ch61.wilson(int(kk), ATTEMPTS)
    axes[1].plot([lo, hi], [i, i], color="tab:blue" if lo <= TRUE_P <= hi else "tab:orange")
    axes[1].plot(kk / ATTEMPTS, i, "k.", ms=4)
axes[1].axvline(TRUE_P, color="tab:red", ls="--")
axes[1].set(xlabel="failure rate", ylabel="study", title="Wilson intervals of the first 25 studies (orange = misses)")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** One study is one draw from the histogram on the left: the same test with the same true rate reports visibly different rates. The interval is what turns a single draw into an honest statement; the printed coverage says how often it contains the truth (about 95% is the design target; the exact share wobbles because counts are whole numbers).

# %% [markdown]
# ## Step 9: what a retry does to the badge
#
# If a runner retries a failed test up to `RETRIES` times and reports the final outcome, the badge is red only when **all** attempts fail. For independent attempts that probability is `p ** RETRIES`.
#
# **Say it aloud:** `TRUE_P ** RETRIES` is "p to the power of the number of attempts".
#
# **Predict first:** a test that fails 20% of the time, retried up to 3 times: how often is the badge red?

# %%
RETRIES = 3                                            # <- edit me: attempts allowed before the badge goes red

print("single-attempt failure probability:", TRUE_P)
for attempts in range(1, RETRIES + 1):
    print(f"  all of {attempts} attempt(s) fail with probability {TRUE_P ** attempts:.6f}")
print("chapter's recorded retry line:", recorded["retry"])
sim = (rng.random((100000, RETRIES)) < TRUE_P).all(axis=1).mean()
print("simulated share of red badges over 100000 runs:", round(float(sim), 5))
p_gpt2 = k / n_att
print(f"the GPT-2 test (failure rate {p_gpt2}) with {RETRIES} tries is red with probability {p_gpt2 ** RETRIES:.4f};"
      f" with 60 tries, {p_gpt2 ** 60:.4f}")

# %% [markdown]
# **What to notice.** The badge turns green far more often, and the test is exactly as unreliable as before: the single-attempt rate did not move. With enough retries even the GPT-2 test that fails almost always is usually green. That is why the chapter says to keep the first attempt's outcome. The arithmetic also assumes independence, which an outage or a malformed prompt breaks: those fail every retry together.

# %% [markdown]
# ## Step 10: a data audit, duplicates and leaks
#
# Before any model runs, check the data. `audit(rows, training)` rejects a table with missing fields, empty text or duplicate IDs, then reports duplicated texts and texts that also appear in the training set. Texts are compared after **normalization**: lower-case, punctuation dropped.
#
# **Say it aloud:** `normalized("SHORT text!")` is "the same text, lower-cased, with only its words kept".
#
# **Predict first:** ten records, six saying "short text" and four saying something longer. How many are duplicates of an earlier record? If the training set contains "SHORT text!", how many leak?

# %%
REFERENCE = ["short text"] * 6 + ["a somewhat longer text sample"] * 4                    # <- edit me: the evaluation texts
TRAINING = ["SHORT text!"]                                                                 # <- edit me: texts the model was trained on

print("normalized('SHORT text!') =", repr(normalized("SHORT text!")))
table = [{"id": str(i), "text": s, "slice": "reference"} for i, s in enumerate(REFERENCE)]
report = audit(table, TRAINING)
print({key: report[key] for key in ("n", "duplicates", "leaks", "slices")})
print("same as the recorded audit:",
      {key: report[key] for key in ("n", "duplicates", "leaks")} == {key: recorded["drift"]["audit"][key] for key in ("n", "duplicates", "leaks")})

for name, bad in (("duplicate id", table + [dict(table[0])]),
                  ("empty text", [{"id": "0", "text": "  ", "slice": "s"}]),
                  ("only punctuation", [{"id": "0", "text": "?!", "slice": "s"}]),
                  ("empty table", [])):
    try:
        audit(bad, TRAINING)
        print(f"{name:17s} -> accepted")
    except ValueError as exc:
        print(f"{name:17s} -> ERROR: {exc}")

# %% [markdown]
# **What to notice.** Two distinct texts among ten records means eight duplicates, and the six "short text" records match the training string even though case and punctuation differ. The audit **reports**; it does not delete. The four malformed tables are rejected before a model would be called.

# %% [markdown]
# ## Step 11: drift, has the input distribution moved?
#
# Compare the word counts of a reference slice with those of a current slice. Two numbers:
#
# - **PSI** (population stability index): put both samples into the same bins, turn counts into proportions `p` (reference) and `q` (current), and add up `(q - p) * ln(q / p)` over the bins. Half a pseudo-count is added to every bin so an empty bin does not produce `ln(0)`.
# - **KS distance**: the largest vertical gap between the two cumulative curves ("what fraction of the sample is at most this long?").
#
# **Say it aloud:** "PSI is the sum over bins of: q minus p, times the log of q over p".
#
# **Predict first:** which bin contributes most to the PSI: the one where the reference has 6 and the current 2, or the one where the reference has 0 and the current 5?

# %%
CURRENT = (["short text"] * 2 + ["a somewhat longer text sample"] * 3
           + ["this is a much longer text slice with extra words"] * 5)                   # <- edit me: today's texts
EDGES = [-np.inf, 3, 7, np.inf]                        # <- edit me: bin edges for the word count

len_ref = [len(s.split()) for s in REFERENCE]
len_cur = [len(s.split()) for s in CURRENT]
print("reference word counts:", len_ref)
print("current word counts  :", len_cur)
count_ref = np.histogram(len_ref, EDGES)[0]
count_cur = np.histogram(len_cur, EDGES)[0]
p = (count_ref + 0.5) / (len(len_ref) + 0.5 * len(count_ref))
q = (count_cur + 0.5) / (len(len_cur) + 0.5 * len(count_cur))
terms = (q - p) * np.log(q / p)
for i in range(len(p)):
    print(f"  bin {i}: reference {count_ref[i]}, current {count_cur[i]}, p {p[i]:.4f}, q {q[i]:.4f}, term {terms[i]:.4f}")
print("PSI by hand            :", float(terms.sum()))
print("data_checks.psi        :", psi(len_ref, len_cur, EDGES)["psi"])
print("data_checks.ks_distance:", ks_distance(len_ref, len_cur))
print("recorded PSI and KS    :", recorded["drift"]["psi"], recorded["drift"]["ks"])

fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
x = np.arange(len(p))
axes[0].bar(x - 0.2, p, 0.4, label="reference p"); axes[0].bar(x + 0.2, q, 0.4, label="current q")
axes[0].set_xticks(x); axes[0].set_xticklabels([f"bin {i}" for i in x])
axes[0].set(ylabel="smoothed proportion", title="PSI compares these bars"); axes[0].legend(fontsize=8)
grid = np.arange(0, max(len_ref + len_cur) + 2)
cdf_ref = [np.mean(np.array(len_ref) <= g) for g in grid]
cdf_cur = [np.mean(np.array(len_cur) <= g) for g in grid]
gaps = np.abs(np.array(cdf_ref) - np.array(cdf_cur))
g_star = int(grid[gaps.argmax()])
axes[1].step(grid, cdf_ref, where="post", label="reference"); axes[1].step(grid, cdf_cur, where="post", label="current")
axes[1].plot([g_star + 0.5] * 2, [cdf_cur[g_star], cdf_ref[g_star]], "k-", lw=2, label=f"largest gap = {gaps.max():.2f}")
axes[1].set(xlabel="words in a text", ylabel="fraction at most this long", title="KS is the largest vertical gap")
axes[1].legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The bin that was empty in the reference dominates the PSI: the logarithm of a large ratio is large, and how large depends on the smoothing constant, an analyst's choice. The KS distance needs no bins. Neither number says the model got worse; they say the inputs changed, so yesterday's evaluation may no longer describe today's traffic.

# %% [markdown]
# ## Step 12: a gate that may stop early
#
# Looking at the results after every item and stopping when they look good inflates the error rate, unless the interval is made wider to pay for the repeated looks. `sequential(values, threshold)` spends a shrinking share of alpha at each look, `alpha_n = alpha / (n (n + 1))`, and stops as soon as the lower bound clears the threshold (PASS) or the upper bound falls below it (FAIL).
#
# **Say it aloud:** "at look n, the allowance is alpha divided by n times n plus one".
#
# **Predict first:** a stream of nothing but correct answers, threshold 0.8. A fixed-sample Hoeffding interval (one look, planned in advance) clears the threshold after a few dozen items; the cell prints exactly how many. Will the sequential gate stop sooner or later than that?

# %%
STREAM = [1.0] * 500                                   # <- edit me: scores in arrival order, each between 0 and 1
THRESHOLD = 0.8                                        # <- edit me

seq = sequential(STREAM, threshold=THRESHOLD)
last = seq["last"]
print("stopped at n =", last["n"], "with decision", last["decision"], "; lower bound", round(last["low"], 4))
print("alpha spent at that look:", last["alpha_n"])
print("same as the recorded run:", last == recorded["sequential_last"])
fixed_n = next(m for m in range(1, 10000) if 1 - math.sqrt(math.log(2 / 0.05) / (2 * m)) >= THRESHOLD)
print("a fixed-sample interval (one look, decided in advance) would need n =", fixed_n)
print("sum of alpha_n over the first 10000 looks:", round(sum(0.05 / (m * (m + 1)) for m in range(1, 10001)), 6))

trace = seq["trace"]
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.fill_between([t["n"] for t in trace], [t["low"] for t in trace], [t["high"] for t in trace], alpha=0.25, label="anytime-valid interval")
ax.plot([t["n"] for t in trace], [t["mean"] for t in trace], label="running mean")
ax.axhline(THRESHOLD, color="tab:red", ls="--", label=f"threshold = {THRESHOLD}")
ax.set(xlabel="items seen", ylabel="score", title=f"Stops at n = {last['n']}: {last['decision']}")
ax.legend(fontsize=8, loc="lower right"); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The sequential gate needs several times more items than the single planned look: that is the price of being allowed to stop at any moment. The allowances add up to (just under) the total alpha, so the overall error stays controlled however many looks are taken.

# %% [markdown]
# ## Try it
#
# Each exercise: change a value, **predict**, run, compare. A worked answer cell follows each one.
#
# ### Try it 1: a tighter margin
#
# Keep the fixture and set the margin to 0.04. Predict the decision, then the smallest suite size for which an identical copy passes.

# %%
# Worked answer 1
tight = dict(POLICY, margin=0.04)                      # <- edit me
out1 = gate(candidate, baseline, tight)
print("decision with margin", tight["margin"], ":", out1["decision"], " paired lower bound:", round(out1["paired_ci"][1], 4))
print("smallest n for an identical copy:", math.ceil(2 * math.log(2 / (tight["alpha"] / 2)) / tight["margin"] ** 2))
print("with margin 0.1 it was          :", n_min)

# %% [markdown]
# **Answer in words.** The candidate did not change; the policy did, and the decision flips. The required suite size grows with one over the margin squared (halving the margin multiplies it by four), because the radius shrinks only with the square root of `n`. A margin is a budget for evidence: choose it before looking at candidate results.

# %% [markdown]
# ### Try it 2: a candidate that fixes some items and breaks others
#
# Make a candidate that repairs 100 baseline failures and breaks 60 baseline successes. Predict its accuracy, its mean difference, and whether it passes.

# %%
# Worked answer 2
_, mixed = make_records(N_ITEMS, MISS_EVERY, 100)
successes = [i for i in range(N_ITEMS) if i % MISS_EVERY != 0]
for i in successes[:60]:
    mixed["rows"][i]["score"] = 0
out2 = gate(mixed, baseline, POLICY)
dm = [m["score"] - r["score"] for m, r in zip(mixed["rows"], baseline["rows"])]
print("repaired:", dm.count(1), " broken:", dm.count(-1), " net mean difference:", sum(dm) / len(dm))
print("accuracy_ci:", [round(v, 4) for v in out2["accuracy_ci"]])
print("paired_ci  :", [round(v, 4) for v in out2["paired_ci"]], "->", out2["decision"])

# %% [markdown]
# **Answer in words.** The net difference is positive and the gate passes, yet 60 items that used to work are now broken. A mean hides churn. The Hoeffding radius is the same as before (it ignores the data), so the gate cannot tell this candidate from a clean one with the same net gain: list the items that changed direction before shipping.

# %% [markdown]
# ### Try it 3: how many attempts to call a test "reliable"?
#
# A test passes every time you run it. How many clean attempts do you need before the Wilson upper bound on its failure rate is below 1%?

# %%
# Worked answer 3
for attempts in (10, 50, 100, 300, 400, 1000):
    print(f"0 failures in {attempts:4d} attempts: upper bound {ch61.wilson(0, attempts)[1]:.4f}")
need = next(m for m in range(1, 5000) if ch61.wilson(0, m)[1] < 0.01)
print("first n whose upper bound is below 0.01:", need)

# %% [markdown]
# **Answer in words.** Hundreds of clean attempts, not ten. "It passed when I reran it" is one attempt. The bound shrinks roughly like one over `n`, so each extra digit of reliability costs ten times the attempts.

# %% [markdown]
# ### Try it 4: drift you cannot see in the mean
#
# Build a current slice whose **mean** word count equals the reference's but whose spread differs. Predict whether PSI and KS notice.

# %%
# Worked answer 4
ref4 = [5] * 10
cur4 = [1] * 5 + [9] * 5
print("means:", np.mean(ref4), np.mean(cur4))
print("PSI:", round(psi(ref4, cur4, EDGES)["psi"], 4), " KS:", ks_distance(ref4, cur4))
print("identical samples -> PSI:", psi(ref4, ref4, EDGES)["psi"], " KS:", ks_distance(ref4, ref4))

# %% [markdown]
# **Answer in words.** The means are equal and both checks fire, because they compare whole distributions, not averages. Identical samples give exactly zero for both, which is the negative control: a detector that fires on identical inputs is broken.
