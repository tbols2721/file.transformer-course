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
# # Notebook 58: Build an eval end to end, then do its statistics
#
# Companion to [Chapter 58: Building evaluations from scratch](../tutorial/58_building_evals_from_scratch.md).
# The code comes from `code/evals/`: `load_task` and `run` (`harness.py`), the scorers `extract_integer`, `arithmetic` and `constraint_details` (`scorers.py`), and `exact_sign` and `holm` (`ch58_stats.py`), plus Chapter 42's `wilson_ci` and `bootstrap_ci`, which the harness reuses. The notebook imports them (nothing is copied).
#
# **What you can tinker with**
# - the five model responses fed to the chapter's harness for the first five arithmetic items (a stand-in "model" that returns your strings, so no model download is needed)
# - instruction-following responses checked by the constraint scorer
# - `k` successes out of `n`: the Wilson interval against the bootstrap
# - a paired win/loss/tie table: McNemar's statistic and the exact sign test
# - a list of p-values: Bonferroni and Holm corrections
# - baseline accuracy, gap, discordance and power: the items you need, checked by simulation
#
# Every value you can change is marked `# <- edit me`. Change it and re-run from that cell down.
#
# **Run time:** a few seconds on a laptop CPU (the power simulation is the slowest cell); the last cell prints the measured time. The harness writes its cache and report files into a temporary directory, never into `work/` or `runs/`.
#
# **How to use each step.** Each code cell is preceded by a plain-words description, a **Say it aloud** line and a **Predict first** prompt. Write your prediction before running. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the chapter's code
#
# `harness.py` puts `code/eval/` (Chapter 42's statistics) on the path itself; we add `code/evals/`.
#
# **Say it aloud:** `import harness` is "load the chapter's evaluation harness: task loading, response caching, scoring, reporting".
#
# **Predict first:** does importing `harness` load a language model? (Models are loaded only when you build an `HFRunner`.)

# %%
import sys
sys.path.insert(0, "../code/evals")
sys.path.insert(0, ".")

import json
import math
import tempfile
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np
import matplotlib.pyplot as plt

import harness
import scorers
import ch58_stats
from bootstrap_ci import wilson_ci, bootstrap_ci

T_START = time.time()
SCRATCH = Path(tempfile.mkdtemp(prefix="nb58-"))
np.set_printoptions(precision=4, suppress=True)
# %matplotlib inline
print("scorers available to the harness:", sorted(scorers.SCORERS))
print("scratch folder for this notebook's harness output:", SCRATCH.name, "(a temporary directory)")

# %% [markdown]
# **What to notice:** a task names one of these four scorers; the harness refuses anything else.

# %% [markdown]
# ## Step 1: load five items and read their contract (§58.3, §58.5)
#
# `harness.load_task(registry, "arithmetic", limit=5)` validates the **whole** 200-item bank first (checksum, unique IDs, versions, non-empty prompts and references) and only then returns the first five. Each item carries a prompt, its accepted references and metadata.
#
# **Say it aloud:** "validate the full bank, then take a diagnostic prefix of five".
#
# **Predict first:** the prompt asks the model to end with `FINAL:` and the integer. What will the scorer do with an answer that has no `FINAL:` line?

# %%
registry = Path("../code/evals/tasks/registry.json")
task, items = harness.load_task(registry, "arithmetic", limit=5)
print("task contract:", {k: task[k] for k in ("scorer", "version", "count")})
for it in items:
    print(f"   {it['id']}: {it['metadata']['expression']:>16s} = {it['references'][0]:>4s}   [{it['metadata']['operation']}]")
print("\nfirst prompt:", items[0]["prompt"])

# %% [markdown]
# **What to notice:** the reference answer is a string, and the scoring rule lives in the scorer, not in the item.
#
# ### 1b. The scorer, one answer at a time
#
# `scorers.extract_integer` reads an explicit `FINAL:` line if there is one (exactly one, alone on its line) and otherwise requires the whole answer to be an integer. Anything else returns `None` and scores 0. `scorers.arithmetic` compares the extracted integer with the reference.
#
# **Say it aloud:** "an explicit FINAL line wins; a repeated or malformed marker fails closed".
#
# **Predict first:** which of the answers below score 1 for the item `76 + 27 = 103`?

# %%
answers = ["FINAL: 103", "103", "76 + 27 = 103\nFINAL: 103", "The answer is 103.", "FINAL: **103**",
           "FINAL: 103\nFINAL: 104", "1,03", "FINAL: 102"]              # <- edit me
for a in answers:
    print(f"{a!r:32s} -> extract_integer = {scorers.extract_integer(a)!s:6s} -> score {scorers.arithmetic(a, items[0])}")

# %% [markdown]
# **What to notice:** correct arithmetic in the wrong *format* (`The answer is 103.`, bold markers) scores 0. That is the chapter's §58.5 finding: the parser is part of the measurement, and a formatting habit can reverse which model looks better.

# %% [markdown]
# ## Step 2: score a five-item toy eval end to end with the chapter's harness
#
# `harness.run(task, items, runner, params, out, cache)` asks a **runner** for responses, caches each response under a hash of (model, item, parameters), scores every response, keeps failures in the denominator, and writes `report.json` and `report.md`. A runner is any object with an `identity` dictionary and a `generate(items, params)` method returning one `{"text": ...}` per item. To avoid downloading a model, we use a stand-in runner that returns the five strings you write below.
#
# **Say it aloud:** "observe, persist, then score; responses are cached, scores are recomputed".
#
# **Predict first:** with the responses below, what accuracy will the report show?

# %%
canned = {                                                   # <- edit me: the "model's" answer to each item
    "arithmetic-000": "76 + 27 = 103\nFINAL: 103",
    "arithmetic-001": "FINAL: 6",
    "arithmetic-002": "The product is 880.",
    "arithmetic-003": "29 + 62 = 91, times 4 is 364\nFINAL: 364",
    "arithmetic-004": "FINAL: 125",
}

class CannedRunner:
    """Stand-in for HFRunner/EndpointRunner: same interface, answers from a dictionary."""
    identity = {"model": "canned-demo", "revision": "notebook"}
    def __init__(self):
        self.calls = 0
    def generate(self, batch, params):
        self.calls += 1
        return [{"text": canned[it["id"]], "finish_reason": "stop"} for it in batch]

runner = CannedRunner()
out_dir, cache_dir = SCRATCH / "out", SCRATCH / "cache"
report = harness.run(task, items, runner, params={"temperature": 0, "max_new_tokens": 64}, out=out_dir, cache=cache_dir)
print()
for row in report["rows"]:
    print(f"   {row['id']}: score {row['score']}  response {row['response']['text']!r}")
acc = report["accuracy"]
print(f"\naccuracy {acc['mean']:.2f} = {sum(r['score'] for r in report['rows']):.0f}/{report['n']}; bootstrap 95% [{acc['low']:.2f}, {acc['high']:.2f}]; runner calls {runner.calls}")
print("files written (in the temporary folder):", sorted(p.name for p in out_dir.iterdir()))

# %% [markdown]
# **What to notice:** the one correct-but-unformatted answer scores 0, the wrong answer scores 0, and the interval on five items is enormous: five items can say almost nothing about a model. The harness printed a one-line JSON summary, kept every response in `report.json`, and hashed the code that produced the scores.
#
# ### 2b. Run it again: the cache answers, the scores are recomputed
#
# **Say it aloud:** "same model, same items, same parameters: same cache key, no new generation".
#
# **Predict first:** how many new `generate` calls will the second run make? How many cache hits?

# %%
calls_before = runner.calls
report2 = harness.run(task, items, runner, params={"temperature": 0, "max_new_tokens": 64}, out=out_dir, cache=cache_dir)
print(f"new generate calls: {runner.calls - calls_before}; cache hits: {report2['cache_hits']}; accuracy unchanged: {report2['accuracy']['mean'] == acc['mean']}")
key = harness.cache_key(runner.identity, items[0], {"temperature": 0, "max_new_tokens": 64})
print("an example cache key is a SHA-256 of the canonical JSON:", key[:16], "...")

# %% [markdown]
# **What to notice:** the responses (the expensive observations) are reused; the scores are a derived view recomputed every time, so fixing a scorer never requires re-running the model.
#
# ### 2c. Instruction following: a scorer made of checks
#
# Instruction items have no reference answer; `constraint_details` runs one check per constraint and the item scores 1 only if all pass.
#
# **Say it aloud:** "exactly five words, and the word river must appear".
#
# **Predict first:** does `"The river runs very fast."` pass? (Punctuation stays attached to the last word.)

# %%
_, instr = harness.load_task(registry, "instructions", limit=1)
print("prompt:", instr[0]["prompt"], "| constraints:", instr[0]["metadata"]["constraints"])
for text in ["The river runs very fast.", "A river flows to sea", "Rivers flow to the sea"]:   # <- edit me
    print(f"   {text!r:28s} checks {scorers.constraint_details(text, instr[0])} -> score {scorers.constraints(text, instr[0])}")

# %% [markdown]
# **What to notice:** `Rivers` fails `contains: river`, because the check is on exact whole words. Each check is a precise rule; you can test the scorer itself before trusting it on model outputs.

# %% [markdown]
# ## Step 3: Wilson versus the bootstrap at the boundary (§58.6)
#
# With `k` successes out of `n`, the Wilson interval (Chapter 42) stays informative at `k = 0`, while a percentile bootstrap cannot invent an outcome it never saw.
#
# **Say it aloud:** "zero out of twenty does not prove zero".
#
# **Predict first:** for 0 of 20, what does the bootstrap return? Is Wilson's upper bound above 10%?

# %%
k, n = 0, 20                                    # <- edit me
z = NormalDist().inv_cdf(0.975)
p = k / n
center = (p + z * z / (2 * n)) / (1 + z * z / n)
half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
print(f"{k}/{n}: Wilson by hand [{center - half:.6f}, {center + half:.6f}]; wilson_ci {wilson_ci(k, n)}")
bs = bootstrap_ci([1] * k + [0] * (n - k))
print(f"percentile bootstrap [{bs['low']}, {bs['high']}]")
print(f"normal interval      [{p - z * math.sqrt(p * (1 - p) / n):.4f}, {p + z * math.sqrt(p * (1 - p) / n):.4f}]")

# %% [markdown]
# **What to notice:** the bootstrap and the normal interval both collapse to `[0, 0]`; Wilson says the true rate could plausibly be as high as about 16%. Compare with the chapter's `wilson_zero_of_20`.

# %% [markdown]
# ## Step 4: McNemar on a paired table (§58.6)
#
# Two models answered the same items. Only **discordant** items distinguish them: `w` where A is right and B wrong, `l` where A is wrong and B right. Under the null that neither is better, each discordant item is a fair coin. McNemar's statistic is `(w - l)² / (w + l)`, compared with a chi-squared distribution with one degree of freedom. The **exact** version is a two-sided sign test: a binomial tail with `n = w + l` and `p = 1/2`, which `ch58_stats.exact_sign` computes.
#
# **Say it aloud:** "ignore the ties; among the disagreements, is A winning more often than a fair coin would?"
#
# **Predict first:** with 8 wins and 2 losses, is the two-sided exact p-value below 0.05?

# %%
wins, losses, ties = 8, 2, 30                   # <- edit me: a paired outcome table
nd = wins + losses
tail = sum(math.comb(nd, i) for i in range(min(wins, losses) + 1)) / 2 ** nd
print(f"discordant pairs n = {nd}; smaller count = {min(wins, losses)}")
print(f"one tail = sum_(i <= {min(wins, losses)}) C({nd}, i) / 2^{nd} = {tail:.6f}; two-sided = min(1, 2 x tail) = {min(1, 2 * tail):.6f}")
print(f"ch58_stats.exact_sign({wins}, {losses}) = {ch58_stats.exact_sign(wins, losses):.6f}")
chi2 = (wins - losses) ** 2 / nd if nd else 0.0
p_chi2 = math.erfc(math.sqrt(chi2 / 2))         # upper tail of chi-squared with 1 degree of freedom
print(f"McNemar chi2 = ({wins} - {losses})^2 / {nd} = {chi2:.4f}; asymptotic p = {p_chi2:.6f}")
print(f"paired accuracy difference (A - B) = ({wins} - {losses}) / {nd + ties} = {(wins - losses) / (nd + ties):+.4f}")

# %% [markdown]
# **What to notice:** eight wins out of ten disagreements gives an exact p of about 0.11: not convincing, because ten coin flips land 8–2 or more extreme fairly often. The chi-squared approximation is optimistic at such small counts; prefer the exact test. Ties never enter the test, but they do dilute the accuracy difference.

# %% [markdown]
# ## Step 5: the Holm correction (§58.6)
#
# Run ten tests at 0.05 when every null is true and the chance of at least one false positive is `1 - 0.95^10`. **Bonferroni** compares each p-value with `0.05 / m`. **Holm** sorts the p-values, multiplies the smallest by `m`, the next by `m - 1`, and so on, and never lets an adjusted value fall below the one before it.
#
# **Say it aloud:** "sort, multiply the i-th smallest by m minus i plus one, then take the running maximum".
#
# **Predict first:** of the ten p-values below, how many are below 0.05 raw? After Holm?

# %%
pvals = [.001, .004, .009, .015, .024, .04, .06, .12, .3, .8]   # <- edit me
alpha = 0.05
m = len(pvals)
print(f"P(at least one false positive in {m} independent true-null tests) = 1 - 0.95^{m} = {1 - 0.95 ** m:.4f}; Bonferroni threshold {alpha / m:.4f}")
order = sorted(range(m), key=pvals.__getitem__)
running = 0.0
hand = [0.0] * m
print(f"{'rank':>4} {'raw p':>7} {'multiplier':>10} {'raw x mult':>10} {'Holm adj':>9}")
for rank, idx in enumerate(order):
    prod = (m - rank) * pvals[idx]
    running = max(running, min(1.0, prod))
    hand[idx] = running
    print(f"{rank + 1:4d} {pvals[idx]:7.3f} {m - rank:10d} {prod:10.3f} {running:9.3f}")
print("ch58_stats.holm:", [round(v, 3) for v in ch58_stats.holm(pvals)])
print(f"significant at {alpha}: raw {sum(p_ < alpha for p_ in pvals)}, Bonferroni {sum(p_ < alpha / m for p_ in pvals)}, Holm {sum(h < alpha for h in hand)}")

# %% [markdown]
# **What to notice:** the hand table equals `holm()` and the chapter's table. Holm is never less powerful than Bonferroni, and both control the chance of *any* false positive in the family, which is why you define the family before you look at the p-values.

# %% [markdown]
# ## Step 6: power: how many items to detect a five-point gap? (§58.6)
#
# **Power** is the probability that the test detects a real gap of a given size. The chapter's two planning formulas: an independent two-proportion design, and a paired design whose answer depends on the discordance rate `q` (the fraction of items where the two models disagree).
#
# **Say it aloud:** "items needed equals the squared sum of a significance term and a power term, divided by the squared gap".
#
# **Predict first:** which design needs fewer items for the same five-point gap?

# %%
p0, p1 = 0.50, 0.55                             # <- edit me: baseline and alternative accuracy
q = 0.30                                        # <- edit me: assumed discordance rate (paired design)
power = 0.80                                    # <- edit me
gap = p1 - p0
za, zb = NormalDist().inv_cdf(0.975), NormalDist().inv_cdf(power)
pbar = (p0 + p1) / 2
n_ind = math.ceil((za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2 / gap ** 2)
n_pair = math.ceil((za * math.sqrt(q) + zb * math.sqrt(q - gap ** 2)) ** 2 / gap ** 2)
print(f"z_0.975 = {za:.6f}, z_power = {zb:.6f}, gap = {gap:.2f}")
print(f"independent design: {n_ind} items per model")
print(f"paired design (q = {q}): {n_pair} paired items")

# %% [markdown]
# **What to notice:** with the chapter's settings these are its 1565 and 940. The paired design wins because shared item difficulty cancels; how much it wins depends on `q`, which you must estimate (and be uncertain about) from pilot data.
#
# ### 6b. Check the paired number by simulation
#
# Simulate many evals of `n_pair` items. On each item the models disagree with probability `q`; a disagreement is a win for B with probability `(q + gap) / (2q)` (so the expected difference is `gap`). Run the exact sign test on each simulated table and count how often `p < 0.05`.
#
# **Say it aloud:** "power is the fraction of simulated experiments where the test says yes".
#
# **Predict first:** will the simulated power be close to the target?

# %%
n_sims = 2000                                   # <- edit me
sim = np.random.default_rng(0)
p_win_b = (q + gap) / (2 * q)
hits = 0
for _ in range(n_sims):
    disc = sim.binomial(n_pair, q)
    b_wins = sim.binomial(disc, p_win_b)
    hits += ch58_stats.exact_sign(b_wins, disc - b_wins) < 0.05
sim_power = hits / n_sims
print(f"{n_sims} simulated evals of {n_pair} paired items: power = {sim_power:.3f} (target {power}); MC standard error {math.sqrt(sim_power * (1 - sim_power) / n_sims):.3f}")

ns = np.arange(100, 2001, 100)
pw = []
for nn in ns:
    disc = sim.binomial(nn, q, size=400)
    bw = sim.binomial(disc, p_win_b)
    pw.append(np.mean([ch58_stats.exact_sign(int(b_), int(d_ - b_)) < 0.05 for b_, d_ in zip(bw, disc)]))
fig, ax = plt.subplots(figsize=(5, 2.8))
ax.plot(ns, pw, "o-", ms=3); ax.axhline(power, ls="--", color="gray"); ax.axvline(n_pair, ls=":", color="k")
ax.set_xlabel("paired items"); ax.set_ylabel("simulated power"); ax.set_title(f"gap {gap:.2f}, discordance {q}")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice:** the simulated power lands near the target at the planned size (the formula is a normal approximation, and the exact test is slightly conservative). The curve shows how slowly power grows: halving the items costs far more than half the power.

# %% [markdown]
# ## Try it
#
# Predict on paper first, then run the worked answer.
#
# **Try it 1.** In Step 2 make the third response `"FINAL: 880"`. Predict the new accuracy.

# %%
# Worked answer 1
fixed = dict(canned, **{"arithmetic-002": "FINAL: 880"})
print("scores:", [scorers.arithmetic(fixed[it["id"]], it) for it in items], "-> accuracy", np.mean([scorers.arithmetic(fixed[it["id"]], it) for it in items]))

# %% [markdown]
# **Try it 2.** In Step 4 keep the same 4:1 ratio but scale up: 40 wins, 10 losses. Predict whether the exact p-value falls below 0.05.

# %%
# Worked answer 2
for w_, l_ in ((8, 2), (40, 10), (4, 1)):
    print(f"{w_} wins, {l_} losses: exact two-sided p = {ch58_stats.exact_sign(w_, l_):.2e}")
print("the same ratio becomes convincing with more discordant pairs")

# %% [markdown]
# **Try it 3.** In Step 5 add one more test with a large p-value, `p = 0.5` (eleven tests). Predict how the Holm-adjusted value of `0.004` changes. Then add `p = 0.002` instead and predict again.

# %%
# Worked answer 3
print(f"Holm-adjusted 0.004 with the original {m} tests: {ch58_stats.holm(pvals)[1]:.3f}")
for extra in (0.5, 0.002):
    print(f"   adding p = {extra}: {ch58_stats.holm(pvals + [extra])[1]:.3f}")
print("a large extra p-value leaves 0.004's rank alone but grows the family, so its multiplier rises from 9 to 10;")
print("a small extra p-value also pushes 0.004 down one rank, which cancels the larger family here")

# %% [markdown]
# **Try it 4.** In Step 6 halve the discordance to `q = 0.15`. Predict whether the paired design needs more or fewer items.

# %%
# Worked answer 4
for qq in (0.30, 0.15, 0.60):
    print(f"q = {qq}: {math.ceil((za * math.sqrt(qq) + zb * math.sqrt(qq - gap ** 2)) ** 2 / gap ** 2)} paired items")
print("models that disagree less often need fewer items to show the same net gap")

# %%
print(f"notebook run time: {time.time() - T_START:.1f} s")
