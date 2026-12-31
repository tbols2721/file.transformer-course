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
# # Notebook 42: Evaluation statistics by hand: intervals, paired bootstrap, BLEU, calibration
#
# Companion to [Chapter 42: Evaluation](../tutorial/42_evaluation.md).
# The functions come from `code/eval/`: `bootstrap_ci`, `paired_ci`, `wilson_ci` and `ece` (`bootstrap_ci.py`), `score` (`translation.py`, which wraps SacreBLEU) and `from_samples` (`calibration.py`). The notebook imports them (nothing is copied) and recomputes each number by hand beside them. It also reads, without changing, the chapter's tracked ARC-Easy log in `runs/42/` to reproduce the chapter's calibration result.
#
# **What you can tinker with**
# - `n` and `k` (items and correct answers): accuracy, standard error, the normal interval and the Wilson interval, plus the items needed for a target half-width
# - two synthetic systems scored on the same items: their accuracies, the shared item difficulty, and the paired versus unpaired bootstrap
# - one hypothesis/reference sentence pair: n-gram counts, clipped precisions, brevity penalty and BLEU, step by step
# - a small table of (confidence, correct) pairs and the number of bins: the reliability table and ECE
#
# Every value you can change is marked `# <- edit me`. Change it and re-run from that cell down.
#
# **Run time:** a few seconds on a laptop CPU (the bootstraps draw 10,000 resamples each); the last cell prints the measured time. Nothing is written to disk.
#
# **How to use each step.** Each code cell is preceded by a plain-words description, a **Say it aloud** line and a **Predict first** prompt. Write your prediction before running. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the chapter's code
#
# The files in `code/eval/` import each other by plain name, so we put the folder on the search path.
#
# **Say it aloud:** `from bootstrap_ci import wilson_ci` is "from the chapter's statistics file, take the Wilson interval function".
#
# **Predict first:** `translation.py` needs the SacreBLEU package. Is it installed in the project venv? The cell checks rather than assumes.

# %%
import sys
sys.path.insert(0, "../code/eval")
sys.path.insert(0, ".")

import math
import time
from collections import Counter
from pathlib import Path
import json

import numpy as np
import matplotlib.pyplot as plt
from statistics import NormalDist

from bootstrap_ci import bootstrap_ci, paired_ci, wilson_ci, ece
import calibration

T_START = time.time()
np.set_printoptions(precision=4, suppress=True)
# %matplotlib inline

try:
    import sacrebleu
    from sacrebleu.metrics import BLEU
    from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a
    import translation
    HAVE_SACREBLEU = True
    print("sacrebleu", sacrebleu.__version__, "is installed: the BLEU step uses it")
except ImportError:
    HAVE_SACREBLEU = False
    print("sacrebleu is not installed: the BLEU step uses whitespace tokens and the hand computation only")

# %% [markdown]
# **What to notice:** the first line says which path the BLEU step will take on your machine.

# %% [markdown]
# ## Step 1: accuracy, standard error and the normal interval (§42.1)
#
# Score each item 1 (correct) or 0 (wrong). With `k` correct out of `n`, the accuracy is `p_hat = k / n`. Its **standard error** is `sqrt(p_hat (1 - p_hat) / n)`: how much `p_hat` would wobble if you drew a fresh set of `n` items. The approximate 95% interval is `p_hat ± z * SE`, with `z ≈ 1.96`.
#
# **Say it aloud:** "SE is the square root of p-hat times one minus p-hat, over n".
#
# **Predict first:** with `n = 100` and `k = 50`, compute SE and the half-width `1.96 * SE` on paper.

# %%
n, k = 100, 50                                  # <- edit me: number of items, number correct
z = NormalDist().inv_cdf(0.975)                 # the 97.5% quantile of the standard normal
p_hat = k / n
se = math.sqrt(p_hat * (1 - p_hat) / n)
print(f"p_hat = {k}/{n} = {p_hat:.4f}")
print(f"SE = sqrt({p_hat:.4f} x {1 - p_hat:.4f} / {n}) = {se:.4f}")
print(f"z = {z:.4f}; half-width = z x SE = {z * se:.4f}")
print(f"normal 95% interval: [{p_hat - z * se:.4f}, {p_hat + z * se:.4f}]")

# %% [markdown]
# **What to notice:** at `n = 100` the half-width is nearly ±10 percentage points: one hundred items cannot separate two systems that differ by 3 points.
#
# ### 1b. The Wilson interval, by hand and by `wilson_ci`
#
# The normal interval misbehaves near 0 and 1 (at `k = 0` it collapses to a single point). The **Wilson interval** solves the same normal approximation for the true `p` instead of plugging in `p_hat`:
# `center = (p_hat + z²/2n) / (1 + z²/n)`, `half = z sqrt(p_hat(1-p_hat)/n + z²/4n²) / (1 + z²/n)`.
#
# **Say it aloud:** "Wilson pulls the centre toward one half by z squared over 2n, and never leaves the interval zero to one".
#
# **Predict first:** at `k = 0`, what is the normal interval? Will Wilson's upper bound be zero?

# %%
def wilson_by_hand(k, n, z=z):
    p = k / n
    d = 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return center - half, center + half

for kk in (k, 0, n):
    lo_h, hi_h = wilson_by_hand(kk, n)
    lo_f, hi_f = wilson_ci(kk, n)
    ph = kk / n; s = math.sqrt(ph * (1 - ph) / n)
    print(f"k = {kk:4d}: normal [{ph - z * s:+.4f}, {ph + z * s:+.4f}]   Wilson by hand [{lo_h:.4f}, {hi_h:.4f}]   wilson_ci [{lo_f:.4f}, {hi_f:.4f}]")

ks = np.arange(0, n + 1)
norm_lo = [kk / n - z * math.sqrt(kk / n * (1 - kk / n) / n) for kk in ks]
norm_hi = [kk / n + z * math.sqrt(kk / n * (1 - kk / n) / n) for kk in ks]
wil = np.array([wilson_ci(int(kk), n) for kk in ks])
fig, ax = plt.subplots(figsize=(5.5, 3))
ax.fill_between(ks / n, norm_lo, norm_hi, alpha=0.3, label="normal p ± z SE")
ax.plot(ks / n, wil[:, 0], "k-", lw=1, label="Wilson bounds"); ax.plot(ks / n, wil[:, 1], "k-", lw=1)
ax.set_xlabel("observed accuracy k/n"); ax.set_ylabel("interval"); ax.set_title(f"95% intervals, n = {n}")
ax.legend(frameon=False); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice:** at `k = 0` the normal interval is `[0, 0]`, which claims certainty from a finite sample; Wilson still gives a positive upper bound. In the middle the two intervals almost coincide. For `n = 100, k = 50` the Wilson bounds should match the chapter's first printed line.
#
# ### 1c. How many items for a target half-width?
#
# Rearranging `h = z sqrt(p(1-p)/n)` gives `n ≥ z² p(1-p) / h²`. Halving the half-width needs four times the items.
#
# **Say it aloud:** "n is z squared times p times one minus p, over h squared, rounded up".
#
# **Predict first:** at `p = 0.5`, about how many items give ±5 points? ±2.5 points?

# %%
p_plan = 0.5                                    # <- edit me: anticipated accuracy
for h in (0.10, 0.05, 0.025, 0.01):             # <- edit me: target half-widths (fractions, not points)
    print(f"half-width ±{h * 100:4.1f} points -> n >= {z * z * p_plan * (1 - p_plan) / h ** 2:9.1f} -> {math.ceil(z * z * p_plan * (1 - p_plan) / h ** 2)} items")

# %% [markdown]
# **What to notice:** ±5 points at `p = 0.5` needs the chapter's 385 items; every halving of `h` multiplies the count by four.
#
# ### 1d. The bootstrap interval on the same data
#
# A **bootstrap** resamples the item scores with replacement, recomputes the mean each time, and reads the 2.5% and 97.5% quantiles of those means. We first do 10 resamples by hand so you can see them, then call `bootstrap_ci` (10,000 resamples, seed 0).
#
# **Say it aloud:** "draw n items with replacement, average them, repeat, and take the middle 95% of the averages".
#
# **Predict first:** will the bootstrap interval for `k = 50, n = 100` be close to the normal interval?

# %%
scores = np.array([1.0] * k + [0.0] * (n - k))
rng = np.random.default_rng(0)
for r in range(5):
    idx = rng.integers(n, size=n)
    print(f"resample {r}: first 10 picked items {idx[:10]} ... mean {scores[idx].mean():.2f}")
bs = bootstrap_ci(scores, seed=0)
print(f"\nbootstrap_ci: mean {bs['mean']:.4f}, 95% interval [{bs['low']:.4f}, {bs['high']:.4f}] from 10,000 resamples")
print(f"normal interval                 [{p_hat - z * se:.4f}, {p_hat + z * se:.4f}]")
bs_chapter = bootstrap_ci([0.0, 1.0] * 50, seed=0)
print(f"the chapter's excerpt ([0, 1] x 50, seed 0): {bs_chapter}")

# %% [markdown]
# **What to notice:** for a simple mean of independent items the bootstrap and the normal interval agree. The bootstrap earns its keep for statistics without a neat SE formula, and for paired comparisons (next). The order of items does not matter, which is why the chapter's `[0, 1] x 50` gives the same result as our sorted vector.

# %% [markdown]
# ## Step 2: a paired bootstrap between two systems (§42.1)
#
# Two systems answer the **same** items. Some items are hard for both. We simulate that: each item gets a difficulty, and each system's chance of being right depends on its skill and on that shared difficulty. A **paired** bootstrap resamples items and takes the per-item difference `a_i - b_i`, so shared difficulty cancels. An **unpaired** bootstrap resamples the two score vectors independently and throws that pairing away.
#
# **Say it aloud:** "paired: resample questions, and for each resampled question subtract system B's score from system A's".
#
# **Predict first:** which interval for the difference will be narrower?

# %%
n_items = 300                                   # <- edit me
skill_a, skill_b = 0.4, 0.0                     # <- edit me: logit skill of each system
difficulty_spread = 2.0                         # <- edit me: how much items differ in difficulty (0 = all equal)
sim = np.random.default_rng(1)
difficulty = sim.normal(0, difficulty_spread, n_items)
sigmoid = lambda x: 1 / (1 + np.exp(-x))         # noqa: E731
a = (sim.random(n_items) < sigmoid(skill_a - difficulty)).astype(float)
b = (sim.random(n_items) < sigmoid(skill_b - difficulty)).astype(float)
print(f"accuracy A = {a.mean():.3f}, accuracy B = {b.mean():.3f}, observed difference = {a.mean() - b.mean():+.3f}")
table = Counter(zip(a.astype(int), b.astype(int)))
print(f"items both right {table[(1, 1)]}, only A right {table[(1, 0)]}, only B right {table[(0, 1)]}, both wrong {table[(0, 0)]}")

paired = paired_ci(a, b, seed=0)
ur = np.random.default_rng(0)
diffs = np.array([a[ur.integers(n_items, size=n_items)].mean() - b[ur.integers(n_items, size=n_items)].mean() for _ in range(10000)])
lo_u, hi_u = np.quantile(diffs, [0.025, 0.975])
print(f"paired   bootstrap 95% interval for A - B: [{paired['low']:+.3f}, {paired['high']:+.3f}]  width {paired['high'] - paired['low']:.3f}")
print(f"unpaired bootstrap 95% interval for A - B: [{lo_u:+.3f}, {hi_u:+.3f}]  width {hi_u - lo_u:.3f}")

# %% [markdown]
# **What to notice:** only the items where the systems *disagree* carry information about the difference; the both-right and both-wrong items add the same to each side. The paired interval uses that and is narrower; the unpaired one treats shared difficulty as noise. Set `difficulty_spread = 0` and the two widths become similar. If an interval contains 0, this sample does not establish which system is better.

# %% [markdown]
# ## Step 3: BLEU on one sentence pair, step by step (§42.5)
#
# BLEU compares word n-grams of a **hypothesis** with a **reference**. For each order `j = 1..4`: count the hypothesis n-grams, **clip** each count at its count in the reference, and divide matches by the number of hypothesis n-grams: the modified precision `p_j`. Then `BLEU = 100 * BP * exp(mean of ln p_j)` with the brevity penalty `BP = min(1, exp(1 - r / c))` for hypothesis length `c` and reference length `r`.
#
# **Say it aloud:** "BLEU is a hundred times the brevity penalty times the geometric mean of the four clipped precisions".
#
# **Predict first:** the hypothesis below is shorter than the reference. Is `BP` below 1? Which precision is the smallest?

# %%
hyp = "The cat sat on the mat today."           # <- edit me
ref = "The cat is sitting on the mat today."    # <- edit me

tokenize = Tokenizer13a() if HAVE_SACREBLEU else (lambda s: s)
h_tok, r_tok = tokenize(hyp).split(), tokenize(ref).split()
print("hypothesis tokens:", h_tok)
print("reference tokens :", r_tok)

def ngrams(tokens, j):
    return Counter(tuple(tokens[i:i + j]) for i in range(len(tokens) - j + 1))

precisions = []
for j in range(1, 5):
    hc, rc = ngrams(h_tok, j), ngrams(r_tok, j)
    matches = sum(min(cnt, rc[g]) for g, cnt in hc.items())
    total = max(sum(hc.values()), 1)
    precisions.append(matches / total)
    print(f"order {j}: {matches} clipped matches / {total} hypothesis {j}-grams = {matches / total:.4f}"
          f"   e.g. matched: {[' '.join(g) for g in hc if rc[g]][:3]}")
c, r = len(h_tok), len(r_tok)
bp = min(1.0, math.exp(1 - r / c))
geo = math.exp(sum(math.log(p) for p in precisions) / 4) if min(precisions) > 0 else 0.0
print(f"\nc = {c}, r = {r}: BP = min(1, exp(1 - {r}/{c})) = {bp:.4f}")
print(f"geometric mean of precisions = {geo:.4f}")
print(f"BLEU by hand = 100 x {bp:.4f} x {geo:.4f} = {100 * bp * geo:.4f}")

if HAVE_SACREBLEU:
    res = BLEU(tokenize="13a").corpus_score([hyp], [[ref]])
    print(f"sacrebleu BLEU = {res.score:.4f}; its precisions {np.round(res.precisions, 4)} (in percent); BP {res.bp:.4f}")

# %% [markdown]
# **What to notice:** the hand computation and SacreBLEU agree when every precision is above zero. If some order has zero matches, the geometric mean is zero and SacreBLEU applies its declared smoothing (`smooth:exp` in its signature), so the two diverge. That is why the chapter insists on reporting the metric signature.
#
# ### 3b. Clipping, and the chapter's fixture
#
# Clipping stops a hypothesis from scoring by repeating a common word. Then we rerun `translation.score` on the chapter's four hand-written fixture sentences (no file is written) and rebuild its first row from the printed precisions.
#
# **Say it aloud:** "a hypothesis word counts at most as many times as it appears in the reference".
#
# **Predict first:** the hypothesis `the the the the` against the reference `the cat`: unclipped unigram precision is 4/4. What is the clipped one?

# %%
hc, rc = ngrams("the the the the".split(), 1), ngrams("the cat".split(), 1)
print(f"unclipped: {sum(cnt for g, cnt in hc.items() if rc[g])}/4; clipped: {sum(min(cnt, rc[g]) for g, cnt in hc.items())}/4")

if HAVE_SACREBLEU:
    fixture_h = ['Ein mann fährt Fahrrad.', 'Die Katze sitzt auf der matte.', 'Hallo , Welt !', 'Ein Kind spielt im Park .']
    fixture_r = ['Ein Mann fährt Fahrrad.', 'Die Katze sitzt auf der Matte.', 'Hallo, Welt!', 'Ein Kind spielt im Park.']
    rows = translation.score(fixture_h, fixture_r)
    for row in rows:
        extra = f"tok {row['tokenizer']:4s} lowercase {str(row['lowercase']):5s}" if row["metric"] == "BLEU" else ""
        print(f"{row['metric']:4s} {extra:28s} score {row['score']:.4f}")
    first = rows[0]
    g = math.exp(sum(math.log(p / 100) for p in first["precisions"]) / 4)
    print(f"\nrebuild row 1: precisions {np.round(first['precisions'], 4)}, BP {first['bp']}, 100 x BP x geometric mean = {100 * first['bp'] * g:.4f}")
else:
    print("sacrebleu missing: the chapter's fixture rows are in tutorial/42_evaluation.md §42.5")

# %% [markdown]
# **What to notice:** the same strings score very differently under different tokenizer and casing settings; the hypotheses did not change. Compare these lines with the chapter's §42.5 transcript.

# %% [markdown]
# ## Step 4: calibration and ECE on a small table (§42.7)
#
# A model is **calibrated** if, among answers given with confidence about 0.8, about 80% are right. **ECE** groups predictions into confidence bins and sums `(n_b / N) * |accuracy_b - confidence_b|` over occupied bins.
#
# **Say it aloud:** "ECE is the item-weighted average gap between how sure the model was and how often it was right, bin by bin".
#
# **Predict first:** in the table below, are the high-confidence answers right as often as their confidence says?

# %%
confidence = [0.95, 0.92, 0.90, 0.85, 0.80, 0.75, 0.62, 0.55, 0.40, 0.30]   # <- edit me
correct    = [1,    1,    0,    1,    0,    1,    0,    1,    0,    0]      # <- edit me
bins = 5                                                                    # <- edit me
c_arr, y_arr = np.array(confidence), np.array(correct, dtype=float)
ids = np.minimum((c_arr * bins).astype(int), bins - 1)
total_ece = 0.0
print(f"{'bin':>3} {'range':>11} {'n':>3} {'accuracy':>9} {'confidence':>11} {'weighted gap':>13}")
for bi in range(bins):
    m = ids == bi
    if m.any():
        acc_b, conf_b = y_arr[m].mean(), c_arr[m].mean()
        term = m.sum() / len(c_arr) * abs(acc_b - conf_b)
        total_ece += term
        print(f"{bi:3d} [{bi / bins:.1f}, {(bi + 1) / bins:.1f}) {m.sum():3d} {acc_b:9.3f} {conf_b:11.3f} {term:13.4f}")
print(f"ECE by hand = {total_ece:.4f}; ece() = {ece(confidence, correct, bins=bins)['ece']:.4f}")
print("the chapter's fixture:", ece([.8, .8, .4, .4], [1, 0, 1, 0], bins=2))

rows = ece(confidence, correct, bins=bins)["bins"]
fig, ax = plt.subplots(figsize=(3.6, 3.4))
ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
ax.plot([r_["confidence"] for r_ in rows], [r_["accuracy"] for r_ in rows], "o-", label="this table")
ax.set_xlabel("mean confidence in bin"); ax.set_ylabel("accuracy in bin"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax.legend(frameon=False, fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice:** points below the diagonal are over-confident bins. The fixture line reproduces the chapter's `ece = 0.2`. ECE depends on the number of bins: change `bins` and watch it move.
#
# ### 4b. The chapter's ARC-Easy calibration, recomputed from its tracked log
#
# The chapter derives a confidence for each of 200 ARC-Easy questions from the logged option log-likelihoods (a softmax over the four options) and reports ECE. `calibration.from_samples` does that from the raw log lines. We read the tracked file in `runs/42/` (read-only) and recompute.
#
# **Say it aloud:** "confidence is the softmax probability of the chosen option among the offered options".
#
# **Predict first:** the chapter called this model over-confident. Will mean confidence exceed accuracy?

# %%
logs = sorted(Path("../runs/42/arc_easy").rglob("samples_arc_easy*.jsonl"))
if logs:
    samples = [json.loads(line) for line in logs[0].read_text().splitlines()]
    arc = calibration.from_samples(samples)
    first = arc["rows"][0]
    print(f"read {logs[0].name}: {arc['n']} questions")
    print(f"first question log scores {first['log_scores']} -> probabilities {np.round(first['choice_probabilities'], 4)}; confidence {first['confidence']:.4f}, correct {first['correct']}")
    print(f"accuracy {arc['accuracy_ci']['mean']:.3f} (bootstrap 95% [{arc['accuracy_ci']['low']:.3f}, {arc['accuracy_ci']['high']:.3f}]); mean confidence {arc['mean_confidence']:.4f}")
    print(f"ECE (10 bins) = {arc['calibration']['ece']:.4f}")
else:
    print("the chapter's ARC log is not in this checkout (runs/42/arc_easy); see §42.7 for the recorded numbers")

# %% [markdown]
# **What to notice:** the recomputed accuracy, mean confidence and ECE are the chapter's §42.7 numbers. Mean confidence sits above even the upper end of the accuracy interval, so sampling noise does not explain the gap.

# %% [markdown]
# ## Try it
#
# Predict on paper first, then run the worked answer.
#
# **Try it 1.** Keep `p_hat = 0.5` but use `n = 400` and then `n = 1600`. Predict the SE each time.

# %%
# Worked answer 1
for nn in (100, 400, 1600):
    print(f"n = {nn}: SE = {math.sqrt(0.25 / nn):.4f}, Wilson {np.round(wilson_ci(nn // 2, nn), 4)}")
print("four times the items halves the SE")

# %% [markdown]
# **Try it 2.** In Step 2 set `skill_a = skill_b = 0`. Predict whether the paired interval contains 0.

# %%
# Worked answer 2
sim2 = np.random.default_rng(1)
d2 = sim2.normal(0, difficulty_spread, n_items)
a2 = (sim2.random(n_items) < sigmoid(0 - d2)).astype(float)
b2 = (sim2.random(n_items) < sigmoid(0 - d2)).astype(float)
pc2 = paired_ci(a2, b2, seed=0)
print(f"difference {a2.mean() - b2.mean():+.3f}, paired 95% interval [{pc2['low']:+.3f}, {pc2['high']:+.3f}], contains 0: {pc2['low'] <= 0 <= pc2['high']}")

# %% [markdown]
# **Try it 3.** In Step 3 make the hypothesis equal to the reference. Predict every precision, `BP` and BLEU.

# %%
# Worked answer 3
same = ref
t_ = tokenize(same).split()
print("precisions:", [sum(min(cn, ngrams(t_, j)[g]) for g, cn in ngrams(t_, j).items()) / sum(ngrams(t_, j).values()) for j in range(1, 5)],
      "BP 1.0 -> BLEU 100")
if HAVE_SACREBLEU:
    print("sacrebleu:", round(BLEU(tokenize="13a").corpus_score([same], [[ref]]).score, 4))

# %% [markdown]
# **Try it 4.** In Step 3 drop the last two words of the hypothesis: `The cat sat on the`. Predict whether `BP` falls below 1 and whether the 4-gram precision is zero.

# %%
# Worked answer 4
h4 = tokenize("The cat sat on the").split()
p4 = [sum(min(cn, ngrams(r_tok, j)[g]) for g, cn in ngrams(h4, j).items()) / max(sum(ngrams(h4, j).values()), 1) for j in range(1, 5)]
print(f"precisions {np.round(p4, 4)}, BP = exp(1 - {len(r_tok)}/{len(h4)}) = {min(1, math.exp(1 - len(r_tok) / len(h4))):.4f}")
if HAVE_SACREBLEU:
    print(f"sacrebleu (with its smoothing) = {BLEU(tokenize='13a').corpus_score(['The cat sat on the'], [[ref]]).score:.4f}; unsmoothed hand BLEU would be 0")

# %% [markdown]
# **Try it 5.** In Step 4 change `bins` from 5 to 2, then 10. Predict whether ECE stays the same.

# %%
# Worked answer 5
for bb in (2, 5, 10):
    print(f"bins = {bb:2d}: ECE = {ece(confidence, correct, bins=bb)['ece']:.4f}")
print("ECE depends on the binning; report the number of bins with it")

# %%
print(f"notebook run time: {time.time() - T_START:.1f} s")
