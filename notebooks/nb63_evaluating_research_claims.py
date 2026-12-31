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
# # Notebook 63: Paired tests, corrections and a 2×2 factorial, step by step
#
# Companion to [Chapter 63: Evaluating research claims](../tutorial/63_evaluating_research_claims.md), section 63.3 (the factorial) and section 63.4 (the statistical tests).
# The functions are imported from `code/evals/claims63.py` (`sign_test`, `mcnemar`, `paired_bootstrap`, `adjust`, `factorial`); nothing is copied. Every one of them is first rebuilt by hand in small steps, then checked against the imported function. The chapter's recorded factorial run is **read** from `runs/63/factorial/` and never written. (`code/evals/numbers63.py`, the chapter's arithmetic script, is not imported because it reads its command line when imported; this notebook reproduces its lines from the same inputs.)
#
# **What you can tinker with**
# - two aligned lists of right/wrong outcomes for systems A and B: the paired differences, the discordant counts, the exact McNemar/sign test
# - the number of bootstrap resamples and the resampling seed: a percentile interval built one resample at a time
# - a list of p-values: Bonferroni, Holm and Benjamini–Hochberg worked line by line
# - a 2×2 table of losses: simple effects, main effects, the interaction, and the wrong "diagonal" reading
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** about three seconds on a laptop CPU. Nothing is written to disk.
#
# **How to use each step.** Before each code cell: what it does, a **Say it aloud** line, and a **Predict first** prompt. After it: **What to notice**.

# %% [markdown]
# ## Step 0: import the chapter's functions
#
# **Say it aloud:** `from claims63 import sign_test` is "from the file claims63.py, bring in the function sign_test".

# %%
import sys
sys.path.insert(0, "../code/evals")
sys.path.insert(0, ".")

import json
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from claims63 import adjust, factorial, mcnemar, paired_bootstrap, sign_test
# %matplotlib inline

np.set_printoptions(precision=6, suppress=True)
FACTORIAL_RUN = Path("../runs/63/factorial")           # recorded evidence: read only
for f in (sign_test, mcnemar, paired_bootstrap, adjust, factorial):
    print(f"{f.__name__:17s} arguments: {f.__code__.co_varnames[:f.__code__.co_argcount]}")

# %% [markdown]
# **What to notice.** Five functions. `mcnemar(a, b)` and `paired_bootstrap(a, b)` take two **aligned** lists; `sign_test(d)` takes one list of differences; `adjust(p)` takes a list of p-values; `factorial(loss)` takes an array of losses.

# %% [markdown]
# ## Step 1: paired differences
#
# Two systems answered the **same** items. For each item we record 1 (correct) or 0 (wrong). "Paired" means position `i` in list `A` and position `i` in list `B` are the same item. The **paired difference** for an item is `B - A`: `+1` if only B was right, `-1` if only A was right, `0` if they agreed.
#
# The default lists are the chapter's synthetic teaching fixture (designed data, not a benchmark): 10 items both right, 8 only B right, 2 only A right.
#
# **Say it aloud:** `[b - a for a, b in zip(A, B)]` is "walk the two lists side by side; for each pair, B's outcome minus A's".
#
# **Predict first:** A's accuracy, B's accuracy, and the mean of the differences. How is the third related to the first two?

# %%
A = [1] * 10 + [0] * 8 + [1] * 2                       # <- edit me: 1 = correct, 0 = wrong, one entry per item
B = [1] * 10 + [1] * 8 + [0] * 2                       # <- edit me: same length, same item order as A

assert len(A) == len(B), "A and B must list the same items in the same order"
d = [b - a for a, b in zip(A, B)]
print("A          :", A)
print("B          :", B)
print("d = B - A  :", d)
print("accuracy A :", sum(A) / len(A))
print("accuracy B :", sum(B) / len(B))
print("mean of d  :", sum(d) / len(d), " = accuracy B - accuracy A")

both_right = sum(a == 1 and b == 1 for a, b in zip(A, B))
both_wrong = sum(a == 0 and b == 0 for a, b in zip(A, B))
only_b = sum(a == 0 and b == 1 for a, b in zip(A, B))
only_a = sum(a == 1 and b == 0 for a, b in zip(A, B))
print("\n               B right   B wrong")
print(f"A right        {both_right:7d}   {only_a:7d}")
print(f"A wrong        {only_b:7d}   {both_wrong:7d}")
print("discordant items (the two disagree):", only_a + only_b, "of", len(A))
error_a = 1 - sum(A) / len(A)
print("relative error reduction = (acc B - acc A) / (error rate of A) =", round((sum(d) / len(d)) / error_a, 4))

# %% [markdown]
# **What to notice.** The mean of the paired differences equals the difference of the two accuracies; pairing does not change the estimate, it changes what we know about its noise. Only the **discordant** items (one right, one wrong) say anything about which system is better; the items where both agree are ties. The relative error reduction has a different denominator (A's error rate), so it is a different, larger-looking number for the same data.

# %% [markdown]
# ## Step 2: the exact sign test (McNemar's test), by counting
#
# The **null hypothesis** is the reference claim: "on a discordant item, each system is equally likely to be the one that is right", a fair coin. Under it, the number of B-only wins among `n` discordant items follows the binomial distribution: the probability of exactly `j` wins is `C(n, j) / 2**n`, where `C(n, j)` (`math.comb`) counts the ways to choose which `j` of the `n` items are wins.
#
# The **p-value** is the probability, under that null, of a split at least as lopsided as the one we saw, in either direction. For a fair coin the two tails are mirror images, so it is twice the probability of at most `min(wins, losses)` minority outcomes (capped at 1).
#
# **Say it aloud:** `2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n` is "twice the number of coin sequences with at most k minority outcomes, divided by all two-to-the-n sequences".
#
# **Predict first:** B wins 8 of the 10 disagreements. Is the p-value below 0.05?

# %%
n_disc = only_a + only_b
k = min(only_a, only_b)
print("discordant items n      :", n_disc)
print("minority count k        :", k)
print("all coin sequences 2**n :", 2 ** n_disc)
tail = 0
for j in range(k + 1):
    ways = math.comb(n_disc, j)
    tail += ways
    print(f"  ways to get exactly {j} minority outcomes: C({n_disc},{j}) = {ways}")
p_by_hand = min(1.0, 2 * tail / 2 ** n_disc)
print(f"p = 2 * {tail} / {2 ** n_disc} = {p_by_hand}")

m = mcnemar(A, B)
print("\nclaims63.mcnemar(A, B)  :", m)
print("same p as by hand?      :", math.isclose(m["p"], p_by_hand))
print("claims63.sign_test(d)   :", sign_test(d))

# %% [markdown]
# **What to notice.** A large accuracy gap, yet the p-value printed is **above** 0.05: with so few disagreements, a fair coin produces a split this lopsided fairly often. Effect size and strength of evidence are different things. `mcnemar` is just `sign_test` applied to `B - A`, plus the two discordant counts; its `p` matches the hand count, and its line matches the `McNemar=` line of the chapter's `runs/63/numbers.txt`. A p-value is **not** the probability that the null is true.

# %% [markdown]
# ## Step 3: the sign test on real seed contrasts
#
# The chapter's factorial was trained on eight seeds. For each seed it computed an **interaction contrast** (Step 9 builds it). We read the eight recorded values and count signs.
#
# **Say it aloud:** `sum(v > 0 for v in values)` is "how many of the values are positive".
#
# **Predict first:** two positive and six negative out of eight. Using the Step 2 recipe, `p = 2 * (C(8,0) + C(8,1) + C(8,2)) / 2**8`. Work it out on paper.

# %%
summary = json.loads((FACTORIAL_RUN / "summary.json").read_text())
interaction_values = summary["contrasts"]["interaction"]["values"]
print("interaction contrast, one per seed:")
for seed, v in enumerate(interaction_values):
    print(f"  seed {seed}: {v:+.6f}  {'positive' if v > 0 else 'negative'}")
wins = sum(v > 0 for v in interaction_values)
losses = sum(v < 0 for v in interaction_values)
n_nonzero, k = wins + losses, min(wins, losses)
terms = [math.comb(n_nonzero, j) for j in range(k + 1)]
p_hand = 2 * sum(terms) / 2 ** n_nonzero
print(f"positive: {wins}  negative: {losses}")
print(f"p = 2 * ({' + '.join(map(str, terms))}) / {2 ** n_nonzero} = {p_hand}")
print("claims63.sign_test:", sign_test(interaction_values))
print("recorded in summary.json:", summary["contrasts"]["interaction"]["test"])

# %% [markdown]
# **What to notice.** The hand count, the imported function and the recorded file all give the same p-value, the one the chapter writes as `2(1+8+28)/256`. The sign test uses only **directions**: it would give the same answer if every negative value were ten times larger. That is its strength (no assumption about the shape of the differences) and its weakness (it ignores magnitude).

# %% [markdown]
# ## Step 4: one bootstrap resample, by hand
#
# The **bootstrap** asks: "if I had drawn a different sample of units from the same source, how much would my mean move?" It imitates a new sample by drawing from the observed units **with replacement**: pick a unit at random, write it down, put it back, repeat until you have as many as you started with. Some units appear twice, some not at all.
#
# Here a unit is one seed's interaction contrast. We draw one resample and look at it.
#
# **Say it aloud:** `rng.integers(len(values), size=len(values))` is "draw as many random positions as there are values, each from 0 up to but not including the count, repeats allowed".
#
# **Predict first:** in a resample of eight draws from eight units, do you expect all eight units to appear?

# %%
BOOT_SEED = 0                                          # <- edit me: the resampling seed (not a training seed)
values = np.array(interaction_values)

rng = np.random.default_rng(BOOT_SEED)
positions = rng.integers(len(values), size=len(values))
resample = values[positions]
print("observed values :", values)
print("drawn positions :", positions, " (which seed each draw picked)")
print("the resample    :", resample)
print("seeds missing from this resample:", sorted(set(range(len(values))) - set(positions.tolist())))
print("observed mean   :", round(values.mean(), 6))
print("resample mean   :", round(resample.mean(), 6))

# %% [markdown]
# **What to notice.** Some seeds were drawn more than once and the ones listed as missing were not drawn at all, so the resample's mean differs from the observed mean. That difference is one imitation of sampling luck. One imitation tells us little; we need many.

# %% [markdown]
# ## Step 5: many resamples make an interval
#
# Repeat Step 4 many times, keep each resample's mean, sort the means, and read off the value below which 2.5% of them fall and the value below which 97.5% fall. Those two numbers are the **95% percentile bootstrap interval**.
#
# **Say it aloud:** `np.quantile(means, [0.025, 0.975])` is "the two cut points that leave two and a half percent of the means below the first and two and a half percent above the second".
#
# **Predict first:** the sign test in Step 3 did not reject. Will the bootstrap interval for the **mean** contain zero?

# %%
RESAMPLES = 10000                                      # <- edit me

rng = np.random.default_rng(BOOT_SEED)
means = np.array([values[rng.integers(len(values), size=len(values))].mean() for _ in range(RESAMPLES)])
low, high = np.quantile(means, [0.025, 0.975])
print("first five resample means:", means[:5])
print(f"hand-built interval ({RESAMPLES} resamples): [{low:.6f}, {high:.6f}]   contains 0? {low <= 0 <= high}")

zeros = np.zeros_like(values)                          # paired_bootstrap(a, b) resamples d = b - a; with a = 0, d = values
pb = paired_bootstrap(zeros, values, seed=BOOT_SEED, resamples=RESAMPLES)
print("claims63.paired_bootstrap :", {k_: round(v, 6) for k_, v in pb.items()})
print("hand-built equals the function's interval?", bool(np.isclose(low, pb["low"]) and np.isclose(high, pb["high"])))
print("recorded in summary.json  :", {k_: round(v, 6) for k_, v in summary["contrasts"]["interaction"]["ci"].items()})
sd = values.std(ddof=1)
print(f"for comparison: SD = {sd:.6f}, SE = SD/sqrt(n) = {sd / math.sqrt(len(values)):.6f}, mean ± 2 SE = [{values.mean() - 2 * sd / math.sqrt(len(values)):.6f}, {values.mean() + 2 * sd / math.sqrt(len(values)):.6f}]")

fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(means, bins=50, color="tab:blue", alpha=0.7)
for x, lab in ((low, "2.5%"), (high, "97.5%")):
    ax.axvline(x, color="red", ls="--"); ax.text(x, ax.get_ylim()[1] * 0.9, lab, color="red", ha="center", fontsize=8)
ax.axvline(0, color="black", lw=1)
ax.set(xlabel="mean of one resample (interaction contrast, nats/token)", ylabel="resamples",
       title="Bootstrap distribution of the mean; red = percentile interval, black = zero")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The comparison line says whether the hand-built interval equals the function's: with the default seed and resample count they use the same random stream, so they do; change `RESAMPLES` or `BOOT_SEED` and both move a little, which is Monte Carlo noise and not new evidence. With the defaults, the function's interval equals the one recorded in `summary.json` and printed in the chapter's table. Compare with Step 3: the interval for the **mean** and the sign test on **directions** can disagree, because the mean uses magnitudes and the sign test does not. The chapter's warning applies: with eight units a percentile bootstrap has unreliable tails, so these are two descriptions, not two votes.

# %% [markdown]
# ## Step 6: why many tests need a correction
#
# One test at the 0.05 level has a 5% chance of a false alarm when nothing is going on. With `m` independent tests, the chance that **all** stay quiet is `0.95 ** m`, so the chance of **at least one** false alarm is `1 - 0.95 ** m`.
#
# **Say it aloud:** `1 - 0.95 ** m` is "one minus the probability that every one of the m tests stays quiet".
#
# **Predict first:** for 20 tests, is that chance about 5%, 30% or 64%?

# %%
M_TESTS = 20                                           # <- edit me
for m_ in (1, 3, 5, 10, M_TESTS):
    print(f"m = {m_:3d} independent true nulls: P(at least one false alarm) = 1 - 0.95**{m_} = {1 - 0.95 ** m_:.6f}")

# %% [markdown]
# **What to notice.** The chance grows quickly with the number of tests. The last line is the chapter's `false_positive_any_20_independent` when `M_TESTS` is 20. The set of tests you correct over, the **family**, has to be named before you look, or the correction can be made to say anything.

# %% [markdown]
# ## Step 7: Bonferroni, Holm and Benjamini–Hochberg, line by line
#
# Three corrections, each turning a list of raw p-values into **adjusted** p-values you compare with 0.05 as usual.
#
# - **Bonferroni:** multiply every p-value by the number of tests `m` (cap at 1).
# - **Holm:** sort ascending; multiply the smallest by `m`, the next by `m - 1`, and so on down to 1; then make the sequence never decrease (each value is at least the one before it). Never harsher than Bonferroni.
# - **Benjamini–Hochberg (BH):** sort ascending; multiply the p-value at rank `i` (1 = smallest) by `m / i`; then, walking from the largest back to the smallest, make the sequence never increase going backwards (each value is at most the one after it). It controls a different thing: the expected share of false discoveries among the discoveries.
#
# **Say it aloud:** `np.maximum.accumulate(x)` is "the running maximum of x from left to right"; `np.minimum.accumulate(x[::-1])[::-1]` is "the running minimum of x from right to left".
#
# **Predict first:** for `[0.01, 0.04, 0.03]`, work out the three Bonferroni values and the three Holm values on paper.

# %%
P_VALUES = [0.01, 0.04, 0.03]                          # <- edit me: any list of numbers between 0 and 1

p = np.array(P_VALUES, dtype=float)
m_count = len(p)
order = np.argsort(p)                                  # positions that would sort p ascending
ranked = p[order]
print("raw p-values (your order):", p)
print("sorted ascending         :", ranked, " (original positions", order, ")")

bonf = np.minimum(p * m_count, 1)
print(f"\nBonferroni: each p times m = {m_count}:", bonf)

multipliers = np.arange(m_count, 0, -1)                # m, m-1, ..., 1
holm_products = ranked * multipliers
holm_sorted = np.minimum(np.maximum.accumulate(holm_products), 1)
print("\nHolm multipliers          :", multipliers)
print("Holm products (sorted)    :", holm_products)
print("running maximum, capped   :", holm_sorted)
holm = np.empty(m_count); holm[order] = holm_sorted
print("Holm, back in your order  :", holm)

ranks = np.arange(1, m_count + 1)                      # 1, 2, ..., m
bh_products = ranked * m_count / ranks
bh_sorted = np.minimum(np.minimum.accumulate(bh_products[::-1])[::-1], 1)
print("\nBH ranks                  :", ranks)
print("BH products p * m / rank  :", bh_products)
print("running minimum from right:", bh_sorted)
bh = np.empty(m_count); bh[order] = bh_sorted
print("BH, back in your order    :", bh)

lib = adjust(P_VALUES)
print("\nclaims63.adjust:", {k_: np.round(v, 6).tolist() for k_, v in lib.items()})
print("all three match the hand versions?",
      np.allclose(lib["bonferroni"], bonf) and np.allclose(lib["holm"], holm) and np.allclose(lib["bh"], bh))

# %%
x = np.arange(m_count); w = 0.2
fig, ax = plt.subplots(figsize=(7, 3))
for i, (lab, vals) in enumerate((("raw", p), ("Bonferroni", bonf), ("Holm", holm), ("BH", bh))):
    ax.bar(x + (i - 1.5) * w, vals, w, label=lab)
ax.axhline(0.05, color="red", ls="--", lw=1, label="0.05")
ax.set_xticks(x); ax.set_xticklabels([f"test {i}\n(raw {v:g})" for i, v in enumerate(p)])
ax.set(ylabel="p-value", title="Raw and adjusted p-values")
ax.legend(fontsize=8, ncol=5)
plt.tight_layout(); plt.show()
for lab, vals in (("raw", p), ("Bonferroni", bonf), ("Holm", holm), ("BH", bh)):
    print(f"{lab:10s} tests still below 0.05: {int((vals < 0.05).sum())} of {m_count}")

# %% [markdown]
# **What to notice.** For every test, Bonferroni ≥ Holm ≥ BH ≥ raw: the three corrections are ordered from strictest to gentlest. In the Holm lines, watch the "running maximum" step repair an out-of-order product; in the BH lines, watch the "running minimum from the right" do the mirror-image repair. The count lines show how many tests survive each correction. With the default list, these are the hand answers in the chapter and the `toy_multiple=` line of `runs/63/numbers.txt`.

# %% [markdown]
# ## Step 8: the corrections on the chapter's measured family
#
# The chapter's registered family has three sign tests: the warmup main effect, the smoothing main effect, and the interaction. We recompute each raw p-value from the recorded per-seed contrasts, adjust them, and compare with what the run recorded.
#
# **Say it aloud:** `[sign_test(c["values"])["p"] for c in contrasts.values()]` is "for each contrast, run the sign test on its per-seed values and keep the p-value".
#
# **Predict first:** warmup's contrast has the same sign in all eight seeds. What is its raw p-value, `2 * C(8,0) / 2**8`?

# %%
names = list(summary["contrasts"])
raw = [sign_test(summary["contrasts"][name]["values"])["p"] for name in names]
adj = adjust(raw)
print(f"{'contrast':12s} {'+':>2s} {'-':>2s} {'raw p':>10s} {'Bonferroni':>11s} {'Holm':>10s} {'BH':>10s}")
for i, name in enumerate(names):
    st = sign_test(summary["contrasts"][name]["values"])
    print(f"{name:12s} {st['wins']:2d} {st['losses']:2d} {raw[i]:10.7f} {adj['bonferroni'][i]:11.7f} {adj['holm'][i]:10.7f} {adj['bh'][i]:10.7f}")
print("\nequal to the 'adjusted' block recorded in summary.json?", all(np.allclose(adj[k_], summary["adjusted"][k_]) for k_ in adj))

# %% [markdown]
# **What to notice.** Warmup survives every correction; smoothing and the interaction do not come close under any of them. The table equals the chapter's "corrections applied to the measured Chapter 63 contrast family" table and the recorded `adjusted` block. The chapter registers Holm for this family and shows BH only to teach the calculation.

# %% [markdown]
# ## Step 9: a 2×2 factorial: four cells
#
# A **factorial** design crosses two on/off choices, here **warmup** (W = 0 or 1) and **label smoothing** (S = 0 or 1), giving four cells. Every cell was trained on each of eight seeds. We load the per-run records, arrange the losses in an array of shape (seeds, warmup level, smoothing level), and average over seeds to get the 2×2 table. The loss is NLL in nats per token; **lower is better**, and contrasts are treatment minus control, so **positive means worse**.
#
# **Say it aloud:** `loss[r["seed"], r["warmup"], r["smoothing"]] = r["nll"]` is "put this run's loss in the box for its seed, its warmup level and its smoothing level".
#
# **Predict first:** look at the printed table. Does smoothing help more with warmup or without it?

# %%
cells = [json.loads(line) for line in (FACTORIAL_RUN / "cells.jsonl").read_text().splitlines()]
n_seeds = 1 + max(r["seed"] for r in cells)
loss = np.full((n_seeds, 2, 2), np.nan)                # (seed, warmup, smoothing)
for r in cells:
    loss[r["seed"], r["warmup"], r["smoothing"]] = r["nll"]
print("runs read:", len(cells), "=", n_seeds, "seeds x 4 cells;  array shape:", loss.shape)
table = loss.mean(axis=0)                              # average over seeds -> (warmup, smoothing)
print("\nmean NLL            S=0 (no smoothing)   S=1 (smoothing)")
print(f"W=0 (no warmup)     {table[0, 0]:.6f}             {table[0, 1]:.6f}")
print(f"W=1 (warmup)        {table[1, 0]:.6f}             {table[1, 1]:.6f}")
print("same as cells_mean recorded in summary.json?", np.allclose(table, summary["cells_mean"]))

# %% [markdown]
# **What to notice.** Four means. Reading across a row changes smoothing with warmup held fixed; reading down a column changes warmup with smoothing held fixed. The table matches the recorded `cells_mean` and the `W=… S=… hard_NLL=…` lines of `runs/63/numbers.txt`.

# %% [markdown]
# ## Step 10: simple effects, main effects and the interaction
#
# From a 2×2 table of means, with `T[w, s]` the mean loss at warmup `w` and smoothing `s`:
#
# - a **simple effect** is one factor's effect at one fixed level of the other: smoothing without warmup is `T[0,1] - T[0,0]`; smoothing with warmup is `T[1,1] - T[1,0]`;
# - a **main effect** is the average of a factor's two simple effects;
# - the **interaction** is the **difference** of the two simple effects: does the effect of smoothing depend on warmup? `(T[1,1] - T[1,0]) - (T[0,1] - T[0,0])`;
# - the **wrong diagonal reading** compares "both on" with "both off", `T[1,1] - T[0,0]`, and credits the whole change to one ingredient.
#
# **Say it aloud:** `T[1,1] - T[1,0] - T[0,1] + T[0,0]` is "the smoothing effect with warmup, minus the smoothing effect without warmup": a difference of differences.
#
# **Predict first:** from the Step 9 table, is the warmup main effect positive (warmup made the loss worse at this budget) or negative?

# %%
def read_2x2(T, a_name="warmup", b_name="smoothing"):
    """Print simple effects, main effects and interaction of a 2x2 table T[a_level, b_level]."""
    T = np.asarray(T, dtype=float)
    b_without_a, b_with_a = T[0, 1] - T[0, 0], T[1, 1] - T[1, 0]
    a_without_b, a_with_b = T[1, 0] - T[0, 0], T[1, 1] - T[0, 1]
    out = dict(b_without_a=b_without_a, b_with_a=b_with_a, a_without_b=a_without_b, a_with_b=a_with_b,
               main_a=(a_without_b + a_with_b) / 2, main_b=(b_without_a + b_with_a) / 2,
               interaction=b_with_a - b_without_a, diagonal=T[1, 1] - T[0, 0])
    print(f"simple effect of {b_name} without {a_name}: {T[0, 1]:.6f} - {T[0, 0]:.6f} = {b_without_a:+.6f}")
    print(f"simple effect of {b_name} with {a_name}   : {T[1, 1]:.6f} - {T[1, 0]:.6f} = {b_with_a:+.6f}")
    print(f"simple effect of {a_name} without {b_name}: {T[1, 0]:.6f} - {T[0, 0]:.6f} = {a_without_b:+.6f}")
    print(f"simple effect of {a_name} with {b_name}   : {T[1, 1]:.6f} - {T[0, 1]:.6f} = {a_with_b:+.6f}")
    print(f"main effect of {a_name} (average of its two simple effects)   : {out['main_a']:+.6f}")
    print(f"main effect of {b_name} (average of its two simple effects): {out['main_b']:+.6f}")
    print(f"interaction (difference of the two {b_name} effects)        : {out['interaction']:+.6f}")
    print(f"wrong diagonal reading, both on minus both off              : {out['diagonal']:+.6f}")
    print(f"check: diagonal = main {a_name} + main {b_name}: {out['main_a'] + out['main_b']:+.6f}")
    return out


effects = read_2x2(table)

# %% [markdown]
# **What to notice.** Warmup's main effect is positive and large compared with everything else: at this tiny training budget, warmup **raised** the loss. Smoothing's two simple effects are both small and have the same sign, and the interaction is their difference. The diagonal equals the two main effects added together, so someone who compared only "both on" with "both off" and credited smoothing would have reported warmup's cost as smoothing's doing: the chapter's `wrong_diagonal_attribution`. The two simple smoothing effects match its `smoothing_without_warmup` and `smoothing_with_warmup` lines.

# %% [markdown]
# ## Step 11: the same contrasts per seed, with their spread
#
# A mean table hides seed-to-seed variation. `claims63.factorial` computes the three contrasts **inside each seed**, giving eight values per contrast, to which Steps 3 and 5 apply.
#
# **Say it aloud:** `(loss[:, 1, :] - loss[:, 0, :]).mean(1)` is "for every seed, warmup-on minus warmup-off at each smoothing level, then averaged over the two smoothing levels".
#
# **Predict first:** which contrast will have every seed on the same side of zero?

# %%
per_seed = factorial(loss)                             # dict: warmup, smoothing, interaction -> one value per seed
print(f"{'contrast':12s} {'mean':>10s} {'SD':>9s} {'SE':>9s} {'+':>3s} {'-':>3s} {'sign p':>10s}  bootstrap interval")
for name, vals in per_seed.items():
    sd = vals.std(ddof=1)
    st = sign_test(vals)
    ci = paired_bootstrap(np.zeros_like(vals), vals)
    print(f"{name:12s} {vals.mean():+10.6f} {sd:9.6f} {sd / math.sqrt(len(vals)):9.6f} {st['wins']:3d} {st['losses']:3d} {st['p']:10.7f}  [{ci['low']:+.6f}, {ci['high']:+.6f}]")
print("\nmeans equal the Step 10 main effects and interaction?",
      np.allclose([per_seed["warmup"].mean(), per_seed["smoothing"].mean(), per_seed["interaction"].mean()],
                  [effects["main_a"], effects["main_b"], effects["interaction"]]))

fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
ax = axes[0]
ax.plot([0, 1], table[0], "o-", label="W=0 (no warmup)")
ax.plot([0, 1], table[1], "s-", label="W=1 (warmup)")
ax.set_xticks([0, 1]); ax.set_xticklabels(["S=0", "S=1"])
ax.set(ylabel="mean NLL (lower is better)", title="Interaction plot: parallel lines = no interaction")
ax.legend(fontsize=8)
ax = axes[1]
ax.axhline(0, color="gray", lw=1)
for i, (name, vals) in enumerate(per_seed.items()):
    ax.plot(np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals)), vals, "o", alpha=0.7)
    ax.plot([i - 0.2, i + 0.2], [vals.mean()] * 2, "k-", lw=2)
ax.set_xticks(range(3)); ax.set_xticklabels(list(per_seed))
ax.set(ylabel="contrast per seed (positive = worse)", title="One dot per seed; bar = mean")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The table reproduces the chapter's contrast table (mean, seed SD, mean SE, percentile interval, sign-test p). In the left plot the two lines are almost parallel: the vertical gap (warmup) dwarfs any difference in slope (interaction). In the right plot, warmup's dots all sit on one side of zero, while smoothing's and the interaction's dots straddle it. The honest summary is the chapter's: the warmup effect is established **for this design**; an interaction is not established, and "not established" is not "zero".

# %% [markdown]
# ---
# ## Try it
#
# Four exercises. Change the value, **write your prediction**, rerun, then read the worked answer cell (each one runs).

# %% [markdown]
# ### Try it 1: the same split, ten times the data
#
# The fixture had 8 B-only and 2 A-only items. Suppose a larger test set had 80 B-only and 20 A-only (the same 80/20 split) plus 100 agreements. Predict: does the p-value stay the same?

# %%
# Worked answer 1
A_big = [1] * 100 + [0] * 80 + [1] * 20
B_big = [1] * 100 + [1] * 80 + [0] * 20
small, big = mcnemar(A, B), mcnemar(A_big, B_big)
print("original fixture :", {k_: small[k_] for k_ in ("b_only", "a_only", "delta", "p")})
print("ten times larger :", {k_: big[k_] for k_ in ("b_only", "a_only", "delta", "p")})

# %% [markdown]
# **Answer in words.** The accuracy gap `delta` is unchanged but the p-value collapses: the same lopsided split is far less likely from a fair coin when there are ten times as many disagreements. Evidence depends on the number of informative units, not only on the size of the gap.

# %% [markdown]
# ### Try it 2: break the pairing
#
# The chapter warns that resampling A and B **independently** destroys the pairing. Predict: will the unpaired interval for accuracy B minus accuracy A be wider or narrower than the paired one?

# %%
# Worked answer 2
a_arr, b_arr = np.array(A, float), np.array(B, float)
rng = np.random.default_rng(0)
paired_means = np.array([(b_arr - a_arr)[rng.integers(len(a_arr), size=len(a_arr))].mean() for _ in range(5000)])
unpaired_means = np.array([b_arr[rng.integers(len(b_arr), size=len(b_arr))].mean()
                           - a_arr[rng.integers(len(a_arr), size=len(a_arr))].mean() for _ in range(5000)])
for lab, mm in (("paired (items drawn together)", paired_means), ("unpaired (drawn independently)", unpaired_means)):
    lo, hi = np.quantile(mm, [0.025, 0.975])
    print(f"{lab:32s}: [{lo:+.3f}, {hi:+.3f}]  width {hi - lo:.3f}")
print("correlation between A's and B's outcomes across items:", round(float(np.corrcoef(a_arr, b_arr)[0, 1]), 3))
print("claims63.paired_bootstrap(A, B):", paired_bootstrap(A, B))

# %% [markdown]
# **Answer in words.** The two widths differ because the two procedures estimate different variances: drawing A and B separately throws away the fact that the two systems were scored on the same items. Which is wider depends on how the two systems' outcomes move together across items, and the printed correlation says which case you are in: when it is positive (they tend to succeed on the same items, the usual case for two similar models) pairing gives the narrower interval; when it is negative, as an artificial fixture can make it, independent resampling **understates** the uncertainty. Either way the paired line is the one that matches the design, and `paired_bootstrap` reproduces the chapter's `bootstrap=` line.

# %% [markdown]
# ### Try it 3: five p-values
#
# For `[0.001, 0.008, 0.02, 0.03, 0.6]`, predict how many stay below 0.05 under Bonferroni, under Holm and under BH.

# %%
# Worked answer 3
p5 = [0.001, 0.008, 0.02, 0.03, 0.6]
a5 = adjust(p5)
print("raw       :", p5)
for k_ in ("bonferroni", "holm", "bh"):
    print(f"{k_:10s}:", np.round(a5[k_], 4).tolist(), " below 0.05:", int((np.array(a5[k_]) < 0.05).sum()))
print("raw below 0.05:", sum(v < 0.05 for v in p5))

# %% [markdown]
# **Answer in words.** The two family-wise corrections keep only the smallest p-values; BH, which tolerates a controlled share of false discoveries, keeps at least as many. Choosing BH **because** it keeps more, after looking, is the forking path the chapter warns about: the correction belongs in the registration.

# %% [markdown]
# ### Try it 4: a table with a real interaction
#
# Edit the 2×2 table below so that ingredient B helps only when ingredient A is on. Predict the two simple effects of B, B's main effect and the interaction before running.

# %%
# Worked answer 4
MY_TABLE = [[2.00, 2.00],                              # <- edit me: A off: [B off, B on]
            [1.90, 1.50]]                              # <- edit me: A on : [B off, B on]
mine = read_2x2(MY_TABLE, a_name="A", b_name="B")
fig, ax = plt.subplots(figsize=(4.5, 3))
ax.plot([0, 1], MY_TABLE[0], "o-", label="A off"); ax.plot([0, 1], MY_TABLE[1], "s-", label="A on")
ax.set_xticks([0, 1]); ax.set_xticklabels(["B off", "B on"]); ax.set(ylabel="loss", title="Lines not parallel: an interaction")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **Answer in words.** B's simple effect is zero without A and negative (helpful) with A, so the lines are not parallel and the interaction is as large as that one simple effect. B's **main** effect, the average of the two, is half of it and describes neither situation. When an interaction is present, report the simple effects; a single "B helps by this much" sentence is true in no cell of the table.
