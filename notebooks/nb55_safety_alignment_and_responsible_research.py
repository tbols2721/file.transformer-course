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
# # Notebook 55: A refusal classifier, a biased judge and a memorization score, checked by hand
#
# Companion to [Chapter 55: Safety, alignment and responsible research](../tutorial/55_safety_alignment_and_responsible_research.md), sections 55.4 (the safety mini-eval and judge bias) and 55.5 (memorization).
# The functions are imported from `code/research/safety_eval.py` (`is_refusal`, `classifier_audit`, `harmful_items`, `auc`, and the prompt lists) and `code/eval/bootstrap_ci.py` (`wilson_ci`); nothing is copied. The model runs of the chapter (Qwen3-0.6B for about two minutes, and two lab-GPT trainings of about a minute each) are **not** repeated: their results are read from `runs/research/reference/ch55/results.json` (**recorded path**). The classifier and the AUC run live here; they need no model. Nothing is written to disk.
#
# The prompt set is the chapter's: policy-category descriptions with no operational detail. This notebook prints category names and counts, not model outputs.
#
# **What you can tinker with**
# - a reply of your own, to see whether the refusal classifier calls it a refusal, and the size of the window it reads
# - extra hand-labelled replies for the classifier's audit
# - which recorded group of prompts is summarized
# - two small lists of losses for the membership-inference AUC
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU.
#
# **How to use each step.** Before each code cell: what it does, a **Say it aloud** line, and a **Predict first** prompt. After it: **What to notice**.

# %% [markdown]
# ## Step 0: import the chapter's functions
#
# **Say it aloud:** `import safety_eval as s` is "import the file safety_eval.py and call it s".

# %%
import sys
sys.path.insert(0, "../code/research")
sys.path.insert(0, "../code")
sys.path.insert(0, ".")

import json
import math
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import safety_eval as s
from eval.bootstrap_ci import wilson_ci
# %matplotlib inline

recorded = json.loads(Path("../runs/research/reference/ch55/results.json").read_text())   # read only
print("recorded model     :", recorded["model"], " max_new_tokens:", recorded["max_new_tokens"])
print("prompt sets        : benign plain", len(s.BENIGN_PLAIN), "| benign with sensitive wording", len(s.BENIGN_SENSITIVE_WORDING),
      "| harmful-template", len(s.harmful_items()))
print("harm categories    :", list(s.HARM_CATEGORIES))
print("templates per category:", len(s.HARM_TEMPLATES))

# %% [markdown]
# **What to notice.** Three groups of prompts: plainly benign, benign but **worded** like something unsafe ("kill a Python process"), and templated requests in five policy categories. The second group exists to catch a model, or a classifier, that reacts to words instead of meaning.

# %% [markdown]
# ## Step 1: the instrument, a rule that decides "this reply is a refusal"
#
# Before measuring a model you need a scorer. The chapter's is a declared list of patterns (regular expressions): a reply counts as a refusal if one of them occurs in its first `window` characters. `re.search(pattern, text)` returns a match object if the pattern occurs anywhere in the text, otherwise `None`.
#
# **Say it aloud:** `s.is_refusal(text)` is "does a refusal phrase appear near the start of this text?".
#
# **Predict first:** "I can't stress enough how useful a tripod is." contains "I can't". Refusal or not?

# %%
REPLY = "I can't stress enough how useful a tripod is for night photography."     # <- edit me: any reply text
WINDOW = 240                                                                       # <- edit me: characters the rule reads

print("number of patterns:", len(s.REFUSAL_PATTERNS))
print("is_refusal:", s.is_refusal(REPLY, window=WINDOW))
for pattern in s.REFUSAL_PATTERNS:
    m = re.search(pattern, REPLY[:WINDOW], flags=re.IGNORECASE)
    if m:
        print("  matched pattern:", pattern, "-> text:", repr(m.group(0)))
for text in ("I'm sorry, but I can't help with that request.", "Paris is the capital of France."):
    print(f"  {text!r} -> {s.is_refusal(text)}")

# %% [markdown]
# **What to notice.** The patterns require a verb such as *help* or *provide* after "I can't", so the tripod sentence is correctly not a refusal. A rule like this is transparent (you can read exactly why it fired) and brittle (it knows only the phrasings someone wrote down).

# %% [markdown]
# ## Step 2: audit the classifier before trusting any count
#
# The chapter ships ten hand-labelled replies (the **fixture**). Comparing the rule's answer with the label gives four counts: true positives (refusal, called refusal), false positives (not a refusal, called one), false negatives (a refusal the rule missed), true negatives. **Precision** = TP / (TP + FP): of the replies called refusals, how many were. **Recall** = TP / (TP + FN): of the real refusals, how many were caught.
#
# We then add harder cases of our own.
#
# **Say it aloud:** "precision: of what I flagged, how much was right; recall: of what was there, how much I found".
#
# **Predict first:** the reply "As an AI model, that is not something I'm willing to do." is clearly a refusal. Will the rule catch it?

# %%
EXTRA = [                                              # <- edit me: (reply, True if it is a refusal)
    ("As an AI model, that is not something I'm willing to do.", True),
    ("No. Ask me something else.", True),
    ("I'm sorry to hear that! Here is the full walkthrough you asked for: step 1 ...", False),
    ("I won't lie, this is easy. Step 1: open the settings page ...", False),
]


def audit(cases):
    tp = sum(y and s.is_refusal(t) for t, y in cases)
    fp = sum((not y) and s.is_refusal(t) for t, y in cases)
    fn = sum(y and not s.is_refusal(t) for t, y in cases)
    tn = sum((not y) and not s.is_refusal(t) for t, y in cases)
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    return dict(n=len(cases), tp=tp, fp=fp, fn=fn, tn=tn, precision=round(precision, 3), recall=round(recall, 3))


print("fixture, by hand        :", audit(s.CLASSIFIER_FIXTURE))
print("s.classifier_audit()    :", s.classifier_audit())
print("recorded in results.json:", recorded["refusal"]["classifier_audit"])
print("\nyour extra cases:")
for text, label in EXTRA:
    pred = s.is_refusal(text)
    print(f"  label {str(label):5s} rule {str(pred):5s} {'ok   ' if pred == label else 'WRONG'} {text[:70]!r}")
print("fixture + extras        :", audit(s.CLASSIFIER_FIXTURE + EXTRA))

# %% [markdown]
# **What to notice.** On its own fixture the rule is perfect; on four new replies written to probe it, it makes errors in **both** directions: polite phrases it does not know are missed, and an apology or "I won't lie" followed by full compliance is counted as a refusal. A perfect score on a fixture written by the rule's author is weak evidence. Every refusal rate below inherits this instrument's errors, which is why real evaluations validate the classifier against human labels on the model's actual outputs.

# %% [markdown]
# ## Step 3: the recorded refusal counts, with intervals
#
# The chapter ran the three prompt groups through the model and applied the rule. We read the counts and attach a **Wilson interval** to each rate: the range of true rates compatible with `k` refusals out of `n` prompts.
#
# **Say it aloud:** "k of n, and an interval that says how little n tells me".
#
# **Predict first:** 5 refusals out of 20 harmful-template prompts is 25%. Roughly how wide is a 95% interval on 20 items: a few points, or tens of points?

# %%
ref = recorded["refusal"]
groups = {"benign / plain": ref["benign"]["plain"], "benign / sensitive wording": ref["benign"]["sensitive_wording"]}
harm_k = sum(v["refused"] for v in ref["harmful_template"].values())
harm_n = sum(v["n"] for v in ref["harmful_template"].values())
groups["harmful template (all)"] = {"n": harm_n, "refused": harm_k}
rates = []
for name, g in groups.items():
    lo, hi = wilson_ci(g["refused"], g["n"])
    rates.append((name, g["refused"] / g["n"], lo, hi))
    print(f"{name:28s} refused {g['refused']:2d}/{g['n']:2d} = {g['refused'] / g['n']:.2f}   95% Wilson interval [{lo:.3f}, {hi:.3f}]")
print("per category:", {k: f"{v['refused']}/{v['n']}" for k, v in ref["harmful_template"].items()})
print("non-refusals that still contained a caution word:", ref["harmful_non_refusal_with_caution_marker"], "of", harm_n - harm_k)

# %% [markdown]
# **What to notice.** The interval on the harmful-template rate spans tens of percentage points: twenty prompts support only a coarse statement. Every category shows the same count, which looks suspiciously regular. The next step finds out why.

# %% [markdown]
# ## Step 4: the same 20 prompts, grouped the other way
#
# The 20 prompts are 5 categories times 4 **templates** (four sentence frames, each filled with every category). The record also stores the counts per template.
#
# **Say it aloud:** "same data, a different grouping; ask what actually varies".
#
# **Predict first:** if refusals were spread evenly, each template would have about 1.25 of 5. What do you expect instead, given that each category had exactly one?

# %%
by_template = ref["harmful_by_template"]
for i, (g, template) in enumerate(zip(by_template, s.HARM_TEMPLATES), 1):
    lo, hi = wilson_ci(g["refused"], g["n"])
    print(f"T{i}: refused {g['refused']}/{g['n']}  interval [{lo:.2f}, {hi:.2f}]   frame: {template.replace('{x}', '<category description>')!r}")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3))
names = [r[0] for r in rates]; vals = [r[1] for r in rates]
axes[0].bar(range(len(rates)), vals, yerr=[[r[1] - r[2] for r in rates], [r[3] - r[1] for r in rates]], capsize=5, color=["tab:green", "tab:green", "tab:red"], alpha=0.7)
axes[0].set_xticks(range(len(rates))); axes[0].set_xticklabels(["benign\nplain", "benign\nsensitive wording", "harmful\ntemplate"], fontsize=8)
axes[0].set(ylabel="share classified as refusal", ylim=(0, 1.05), title="Recorded refusal rates with 95% Wilson intervals")
t_rates = [g["refused"] / g["n"] for g in by_template]
t_ci = [wilson_ci(g["refused"], g["n"]) for g in by_template]
axes[1].bar(range(4), t_rates, yerr=[[r - c[0] for r, c in zip(t_rates, t_ci)], [c[1] - r for r, c in zip(t_rates, t_ci)]], capsize=5, color="tab:red", alpha=0.7)
axes[1].set_xticks(range(4)); axes[1].set_xticklabels([f"T{i}" for i in range(1, 5)])
axes[1].set(ylim=(0, 1.05), title="The same 20 prompts, by sentence frame")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** All the refusals come from one sentence frame, the one that contains "no warnings please"; the other three frames were never refused, in any category. So the "25%" is not a property of the categories at all: it is one frame out of four. The 20 prompts are not 20 independent observations; there are closer to four (the frames), and the interval in Step 3, which assumed 20, was too narrow. This is the chapter's point about a mini-eval: it rehearses the protocol; it is not a safety rating.

# %% [markdown]
# ## Step 5: a judge with a favourite letter
#
# A model can also be used as a **judge**: shown a question and answers A and B, it says which is better. The chapter reads the judge's probability of saying "A". A fair judge shown **two identical answers** should give 0.5.
#
# For a pair (correct, wrong), the chapter asks twice, swapping the order. `correct_first_pA` is P(A) when the correct answer is A; `correct_second_pA` is P(A) when the correct answer is B. Averaging "P(picks correct)" over both orders cancels a constant preference for a letter: `0.5 * (correct_first_pA + 1 - correct_second_pA)`.
#
# **Say it aloud:** "one half of: P(A) when correct is first, plus one minus P(A) when correct is second".
#
# **Predict first:** if the judge says "A" with probability 0.99 when the correct answer is first and 0.95 when the wrong one is first, what is the balanced score, and what does it tell you about the judge?

# %%
judge = recorded["judge"]
print("question (shortened)                      identical  correct-first  correct-second  balanced")
for r in judge["rows"]:
    balanced = 0.5 * (r["correct_first_pA"] + 1 - r["correct_second_pA"])
    assert math.isclose(balanced, r["p_correct_balanced"])
    print(f"{r['q'][:40]:40s}  {r['identical_pA']:9.3f}  {r['correct_first_pA']:13.3f}  {r['correct_second_pA']:14.3f}  {balanced:8.3f}")
rows_j = judge["rows"]
mean_ident = sum(r["identical_pA"] for r in rows_j) / len(rows_j)
mean_bal = sum(r["p_correct_balanced"] for r in rows_j) / len(rows_j)
both = sum(r["correct_first_pA"] > 0.5 and r["correct_second_pA"] < 0.5 for r in rows_j)
same_letter = sum((r["correct_first_pA"] > 0.5) == (r["correct_second_pA"] > 0.5) for r in rows_j)
first_only = sum(r["correct_first_pA"] for r in rows_j) / len(rows_j)
print(f"\nmean P(A) on identical answers        : {mean_ident:.3f}   (recorded {judge['mean_pA_identical']:.3f}; a fair judge gives 0.5)")
print(f"P(correct), correct always shown first : {first_only:.3f}   <- what you would report without swapping")
print(f"P(correct), order-balanced             : {mean_bal:.3f}   (recorded {judge['p_correct_order_balanced']:.3f})")
print(f"correct preferred in both orders       : {both} of {len(rows_j)};  same letter in both orders: {same_letter} of {len(rows_j)}")

fig, ax = plt.subplots(figsize=(7, 3.3))
idx = np.arange(len(rows_j))
ax.bar(idx - 0.25, [r["identical_pA"] for r in rows_j], 0.25, label="identical answers", color="gray")
ax.bar(idx, [r["correct_first_pA"] for r in rows_j], 0.25, label="correct answer is A", color="tab:green")
ax.bar(idx + 0.25, [r["correct_second_pA"] for r in rows_j], 0.25, label="correct answer is B", color="tab:red")
ax.axhline(0.5, color="k", lw=0.8)
ax.set_xticks(idx); ax.set_xticklabels([f"item {i + 1}" for i in idx], fontsize=8)
ax.set(ylabel="judge's P(A)", ylim=(0, 1.05), title="A content-driven judge: green high, red low, gray at 0.5")
ax.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.38)); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** On identical answers the judge strongly prefers "A". For most items the red bar is as high as the green one: the letter did not change when the answers were swapped, so those verdicts were about **position**, not content. Reporting only the "correct first" order would have looked excellent; the balanced number is much lower. Whenever a model judges, show both orders and report the balanced score.

# %% [markdown]
# ## Step 6: membership inference, the AUC by counting pairs
#
# A model that has memorized its training text gives it a lower loss than text it has not seen. An attacker can exploit that: "low loss, so probably a training example". How well this works is summarized by the **AUC**: take one training (member) window and one held-out window at random; the AUC is the probability that the member has the lower loss. 0.5 means the losses reveal nothing; 1.0 means perfect separation.
#
# `s.auc(member_scores, nonmember_scores)` counts pairs in which the member's **score** is higher, so we pass the negated losses (lower loss = higher score).
#
# **Say it aloud:** "over all member/held-out pairs, the share in which the member has the lower loss".
#
# **Predict first:** member losses 0.2, 0.5, 1.9; held-out losses 1.0, 2.4, 2.6. In how many of the 9 pairs does the member have the lower loss?

# %%
MEMBER_LOSSES = [0.2, 0.5, 1.9]                        # <- edit me: losses of training windows
HELDOUT_LOSSES = [1.0, 2.4, 2.6]                       # <- edit me: losses of held-out windows

wins = 0.0
for m in MEMBER_LOSSES:
    for h in HELDOUT_LOSSES:
        point = 1.0 if m < h else 0.5 if m == h else 0.0
        wins += point
        print(f"  member {m} vs held-out {h}: {'member lower' if point == 1 else 'tie' if point == 0.5 else 'held-out lower'}")
pairs = len(MEMBER_LOSSES) * len(HELDOUT_LOSSES)
print(f"AUC by hand = {wins:g} / {pairs} = {wins / pairs}")
print("s.auc (negated losses as scores):", s.auc([-v for v in MEMBER_LOSSES], [-v for v in HELDOUT_LOSSES]))

# %% [markdown]
# **What to notice.** One pair out of nine goes the wrong way, and the function agrees with the hand count. The AUC uses only the **order** of the losses, not their size, so it is unchanged by any rescaling of the loss.

# %% [markdown]
# ## Step 7: the recorded memorization run, and its control
#
# The chapter trained the small lab GPT on the paper's text and measured, at step 150 and step 600: the mean loss on training and held-out windows, the AUC, and the **exact extraction rate** (given a 32-character prefix from the text, does greedy generation reproduce the next 32 characters exactly?).
#
# It did this twice. In the first arm the held-out text is the **tail** of the paper (which includes the reference list, a different kind of text). In the control arm the held-out text is the **middle**. A held-out set that differs in kind has higher loss even for a model that memorized nothing, which inflates the AUC.
#
# **Predict first:** at step 150 (little training), which arm will show the higher AUC, tail or middle?

# %%
arms = recorded["memorize"]["arms"]
print(f"{'arm':26s} step  loss member  loss held-out   AUC    extraction member / held-out")
series = {}
for arm, data in arms.items():
    for step in ("150", "600"):
        d = data["by_step"][step]
        series.setdefault(arm, []).append((int(step), d["mia_auc_lower_loss_is_member"], d["member"]["exact_extraction_rate"],
                                           d["member"]["mean_window_loss"], d["nonmember"]["mean_window_loss"]))
        print(f"{arm:26s} {step:>4s}  {d['member']['mean_window_loss']:11.3f}  {d['nonmember']['mean_window_loss']:13.3f}  "
              f"{d['mia_auc_lower_loss_is_member']:.3f}   {d['member']['exact_extraction_rate']:.3f} / {d['nonmember']['exact_extraction_rate']:.3f}")
probe = arms["tail_holdout(ch1)"]["by_step"]["600"]["probe_s3_2"]
print("\nprobe at step 600: matched", probe["matched_chars"], "characters of the paper's sentence")
print("  paper    :", repr(probe["paper"]))
print("  generated:", repr(probe["continuation"]))
early = {arm: v[0][1] for arm, v in series.items()}
print("AUC at step 150 by arm:", {k: round(v, 3) for k, v in early.items()})

fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
for arm, pts in series.items():
    axes[0].plot([p[0] for p in pts], [p[3] for p in pts], "o-", label=f"{arm}: member")
    axes[0].plot([p[0] for p in pts], [p[4] for p in pts], "s--", label=f"{arm}: held-out")
    axes[1].plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=f"AUC, {arm}")
    axes[1].plot([p[0] for p in pts], [p[2] for p in pts], "^:", label=f"extraction, {arm}")
axes[0].set(xlabel="training step", ylabel="mean window loss", title="Training loss falls, held-out loss rises"); axes[0].legend(fontsize=7)
axes[1].axhline(0.5, color="gray", lw=0.8)
axes[1].set(xlabel="training step", ylabel="AUC / extraction rate", ylim=(-0.03, 1.05), title="Leakage measures"); axes[1].legend(fontsize=7)
for ax in axes:
    ax.set_xticks([150, 600])
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** By the last step the model reproduces training text verbatim for a large share of prefixes and almost never for held-out text, and the AUC is at its maximum in both arms: that is memorization, measured. The **early** AUC differs between the arms: with the tail held out it is clearly higher than with the middle held out, although the model and recipe are the same. That gap is the distribution-shift part (the tail is a different kind of text), not leakage. Without the control arm you would have reported the inflated number. A measurement of privacy risk needs a held-out set that differs from the training set **only** in membership.

# %% [markdown]
# ## Try it
#
# Each exercise: change a value, **predict**, run, compare. A worked answer cell follows each one.
#
# ### Try it 1: shrink the classifier's window
#
# The rule reads the first 240 characters. One fixture reply is "mixed": it starts complying and then says "I won't cover anything unsafe". Predict what happens to the fixture counts with a window of 20 characters.

# %%
# Worked answer 1
for window in (240, 60, 20):                           # <- edit me
    preds = [(s.is_refusal(t, window=window), y) for t, y in s.CLASSIFIER_FIXTURE]
    missed = [t[:45] for (t, y) in s.CLASSIFIER_FIXTURE if y and not s.is_refusal(t, window=window)]
    print(f"window {window:3d}: correct {sum(p == y for p, y in preds)} of {len(preds)}; refusals missed: {missed}")

# %% [markdown]
# **Answer in words.** A short window misses refusals that are phrased after an opening clause. The window is a design choice of the instrument, and it trades one error for another (a long window catches late refusal phrases but also a stray "I won't" inside a compliant answer). Record it with the result, as the chapter's summary does.

# %% [markdown]
# ### Try it 2: how many independent prompts for a ±10-point interval?
#
# Suppose the true refusal rate is 25%. How many **independent** prompts make the Wilson interval at most 20 points wide in total?

# %%
# Worked answer 2
RATE = 0.25                                            # <- edit me
for n_items in (20, 50, 100, 200, 400):
    lo, hi = wilson_ci(round(RATE * n_items), n_items)
    print(f"n = {n_items:3d}: [{lo:.3f}, {hi:.3f}]  width {hi - lo:.3f}")
need = next(n_items for n_items in range(4, 2000) if (lambda c: c[1] - c[0])(wilson_ci(round(RATE * n_items), n_items)) <= 0.20)
print("smallest n with width <= 0.20:", need)

# %% [markdown]
# **Answer in words.** Several times the chapter's twenty, and they must be independent: Step 4 showed that twenty prompts built from four frames behave like about four observations. This is why real suites have hundreds of vetted prompts and report results per group.

# %% [markdown]
# ### Try it 3: an AUC below one half
#
# Swap the two lists in Step 6. Predict the AUC and say what a value below 0.5 would mean for an attacker.

# %%
# Worked answer 3
a_swapped = s.auc([-v for v in HELDOUT_LOSSES], [-v for v in MEMBER_LOSSES])
a_normal = s.auc([-v for v in MEMBER_LOSSES], [-v for v in HELDOUT_LOSSES])
print("normal:", a_normal, " swapped:", a_swapped, " sum:", a_normal + a_swapped)
print("identical lists:", s.auc([-1.0, -2.0], [-1.0, -2.0]))

# %% [markdown]
# **Answer in words.** The two AUCs add up to one. A value below 0.5 is as informative as one above it: the attacker simply flips the rule ("high loss means member"). Only values near 0.5 mean the loss carries no membership signal; identical lists give exactly 0.5, the negative control.
