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
# # Notebook 59: Ranking metrics, agreement and pass@k, step by step
#
# Companion to [Chapter 59: Evaluating systems](../tutorial/59_evaluating_systems.md).
# The functions come from `code/evals/ch59_metrics.py` (`retrieval_metrics`, `cohen`, `fleiss`, `pass_at_k`); nothing is copied. Each metric is first worked out by hand in small steps, then checked against the imported function. No model is loaded and nothing is downloaded: every input is a small list you can edit.
#
# **What you can tinker with**
# - a **ranked list** of document names, the set of **relevant** ones, and the cutoff `k`: recall@k, reciprocal rank (averaged over queries it is MRR) and nDCG@k
# - two raters' labels on the same items: **Cohen's kappa**
# - a table of rating counts (items × categories) for several raters: **Fleiss' kappa**
# - samples `n`, correct samples `c` and `k`: the unbiased **pass@k** estimator and the tempting wrong formula
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** about two seconds on a laptop CPU. Nothing is written to disk.
#
# **How to use each step.** Before each code cell: what it does, a **Say it aloud** line, and a **Predict first** prompt. After it: **What to notice**.

# %% [markdown]
# ## Step 0: import the chapter's metric functions
#
# **Say it aloud:** `import ch59_metrics as M` is "load the file ch59_metrics.py and call it M for short", so `M.cohen` is "the function cohen inside M".

# %%
import sys
sys.path.insert(0, "../code/evals")
sys.path.insert(0, ".")

import math
from collections import Counter
from itertools import combinations

import numpy as np
import matplotlib.pyplot as plt
import ch59_metrics as M
# %matplotlib inline

for f in (M.retrieval_metrics, M.cohen, M.fleiss, M.pass_at_k):
    print(f"{f.__name__:18s} arguments: {f.__code__.co_varnames[:f.__code__.co_argcount]}")

# %% [markdown]
# **What to notice.** `retrieval_metrics(ranked, relevant, k)` scores one query; `cohen(a, b)` takes two aligned label lists; `fleiss(counts)` takes a table of counts; `pass_at_k(n, c, k)` takes three whole numbers.

# %% [markdown]
# ## Step 1: a ranked list, a gold set, and hits
#
# A retriever answers a query with a **ranked list**: its best guess first. Someone labelled which documents are truly **relevant** (the gold set). The cutoff `k` says how many results from the top we look at. A **hit** is a relevant document inside the top `k`.
#
# The defaults are the chapter's CPU example: an irrelevant document first, then the two relevant papers.
#
# **Say it aloud:** `[int(doc in relevant) for doc in ranked[:k]]` is "for each of the first k documents, 1 if it is in the relevant set, otherwise 0".
#
# **Predict first:** the list of hits for the default ranking with `k = 3`.

# %%
ranked = ["irrelevant", "paper_a", "paper_b"]          # <- edit me: best guess first, no repeats
relevant = {"paper_a", "paper_b"}                      # <- edit me: the gold set (not empty)
k = 3                                                  # <- edit me: the cutoff

top_k = ranked[:k]
hits = [int(doc in relevant) for doc in top_k]
print("ranked list :", ranked)
print("gold set    :", sorted(relevant))
print(f"top {k}       :", top_k)
for position, (doc, h) in enumerate(zip(top_k, hits), start=1):
    print(f"  rank {position}: {doc:12s} hit = {h}")
print("hits        :", hits)

# %% [markdown]
# **What to notice.** Ranks are counted from 1 when we speak ("rank 1 is the top result") but Python positions start at 0; `enumerate(..., start=1)` prints the spoken rank. Every metric below is computed from this one list of 0s and 1s.

# %% [markdown]
# ## Step 2: recall@k
#
# **Recall@k** is the fraction of the relevant documents that made it into the top `k`: hits divided by the size of the gold set.
#
# **Say it aloud:** `sum(hits) / len(relevant)` is "the number of hits divided by the number of relevant documents".
#
# **Predict first:** recall@3 for the default example. Then: what would recall@1 be?

# %%
recall = sum(hits) / len(relevant)
print(f"recall@{k} = hits / gold = {sum(hits)} / {len(relevant)} = {recall}")
for kk in range(1, len(ranked) + 1):
    h_ = [int(doc in relevant) for doc in ranked[:kk]]
    print(f"  recall@{kk} = {sum(h_)} / {len(relevant)} = {sum(h_) / len(relevant):.4f}")

# %% [markdown]
# **What to notice.** Recall@k can only stay the same or rise as `k` grows, because a larger cutoff can only add hits. It says nothing about **where** in the top `k` the hits sit: the default example has full recall at its cutoff even though the top result is irrelevant.

# %% [markdown]
# ## Step 3: reciprocal rank (and MRR)
#
# **Reciprocal rank** asks how early the **first** relevant document appears: if it is at rank `r`, the score is `1 / r`; if there is none in the top `k`, the score is 0. The **mean** reciprocal rank (MRR) is the average of this number over many queries.
#
# **Say it aloud:** `next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0)` is "walk the hits from the top; at the first hit, return one over its rank; if there is no hit, return zero".
#
# **Predict first:** the first relevant document is at rank 2. What is the reciprocal rank?

# %%
first_hit_rank = None
for i, h in enumerate(hits):                           # i is the Python position: 0 for the top result
    if h:
        first_hit_rank = i + 1                         # spoken rank
        break
rr = 1 / first_hit_rank if first_hit_rank else 0.0
print("rank of the first relevant document:", first_hit_rank)
print("reciprocal rank = 1 / rank =", rr)

queries = [                                            # <- edit me: (ranked list, gold set) for several queries
    (["a", "b", "c"], {"a"}),
    (["a", "b", "c"], {"c"}),
    (["a", "b", "c"], {"z"}),
]
rrs = [M.retrieval_metrics(r_, g_, 3)["rr"] for r_, g_ in queries]
print("\nreciprocal rank of each query:", [round(v, 4) for v in rrs])
print("MRR = their mean =", round(sum(rrs) / len(rrs), 4))

# %% [markdown]
# **What to notice.** Reciprocal rank drops fast: first place scores 1, second place a half, third place a third. A query with no hit contributes 0 and still counts in the mean. MRR rewards getting **one** good result early and ignores every relevant document after the first.

# %% [markdown]
# ## Step 4: DCG, the ideal DCG, and nDCG
#
# **Discounted cumulative gain** (DCG) gives each hit a credit that shrinks with its rank: a hit at spoken rank `r` earns `1 / log2(r + 1)`. Rank 1 earns `1 / log2(2) = 1`; later ranks earn less.
#
# The **ideal** DCG (IDCG) is the DCG of the best possible ordering: all relevant documents at the top. **nDCG** is DCG divided by IDCG, so a perfect ranking scores 1.
#
# In Python the position `i` starts at 0, so spoken rank `r = i + 1` and the discount is `log2(i + 2)`.
#
# **Say it aloud:** `sum(h / math.log2(i + 2) for i, h in enumerate(hits))` is "add up, over the top k, each hit divided by log base two of its rank plus one".
#
# **Predict first:** which is larger for the default example, DCG or IDCG? Is nDCG above or below recall?

# %%
print("rank  hit  discount 1/log2(rank+1)  credit")
dcg = 0.0
for i, h in enumerate(hits):
    discount = 1 / math.log2(i + 2)
    dcg += h * discount
    print(f"{i + 1:4d}  {h:3d}  {discount:22.10f}  {h * discount:.10f}")
print("DCG  =", round(dcg, 10))

n_ideal = min(k, len(relevant))                        # the best ranking puts this many hits at the top
ideal_terms = [1 / math.log2(i + 2) for i in range(n_ideal)]
idcg = sum(ideal_terms)
print(f"ideal ranking: {n_ideal} hits at ranks 1..{n_ideal}, credits {[round(t, 10) for t in ideal_terms]}")
print("IDCG =", round(idcg, 10))
ndcg = dcg / idcg
print("nDCG = DCG / IDCG =", round(ndcg, 10))

lib = M.retrieval_metrics(ranked, relevant, k)
print("\nM.retrieval_metrics:", lib)
print("matches by hand?", math.isclose(lib["recall"], recall) and math.isclose(lib["rr"], rr) and math.isclose(lib["ndcg"], ndcg))

# %% [markdown]
# **What to notice.** With the default example these are the chapter's DCG, ideal DCG and ratio, and the function's three numbers equal the hand versions. Recall is perfect yet nDCG is well below 1: both papers arrived, but an irrelevant result took the most valuable position. Recall asks "did we find them?"; nDCG asks "did we put them first?".

# %% [markdown]
# ## Step 5: every ordering of the same three documents
#
# To see what each metric rewards, score all orderings of the same documents.
#
# **Say it aloud:** `itertools.permutations(docs)` is "every possible ordering of docs".
#
# **Predict first:** which orderings get nDCG exactly 1?

# %%
from itertools import permutations

print(f"{'ranking':40s} recall@{k}   RR      nDCG@{k}")
rows = []
for perm in permutations(ranked):
    r_ = M.retrieval_metrics(list(perm), relevant, k)
    rows.append((list(perm), r_))
    print(f"{str(list(perm)):40s} {r_['recall']:.4f}     {r_['rr']:.4f}  {r_['ndcg']:.4f}")

fig, ax = plt.subplots(figsize=(7.5, 3))
x = np.arange(len(rows)); w = 0.27
for j, (key, lab) in enumerate((("recall", f"recall@{k}"), ("rr", "reciprocal rank"), ("ndcg", f"nDCG@{k}"))):
    ax.bar(x + (j - 1) * w, [r_[key] for _, r_ in rows], w, label=lab)
ax.set_xticks(x); ax.set_xticklabels(["\n".join(perm) for perm, _ in rows], fontsize=7)
ax.set(ylabel="score", ylim=(0, 1.25), title="The same documents in every order (top result on the first line)")
ax.legend(fontsize=8, ncol=3, loc="upper center")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** With `k` equal to the list length, recall is the same for every ordering: it cannot see order. Reciprocal rank only cares where the **first** relevant document is, so two orderings that swap the relevant documents tie. nDCG separates more of the orderings, and is 1 exactly when no irrelevant document sits above a relevant one.

# %% [markdown]
# ## Step 6: Cohen's kappa: agreement beyond chance, two raters
#
# Two raters label the same items. **Observed agreement** `p_o` is the fraction of items where they chose the same label. But two raters who both say "B" most of the time will agree often by luck. **Chance agreement** `p_e` is what you would expect if each rater kept their own label frequencies but assigned labels independently: for each label, multiply the two raters' frequencies of that label, then add over labels.
#
# **Cohen's kappa** rescales: `kappa = (p_o - p_e) / (1 - p_e)`. It is 1 for perfect agreement, 0 for agreement no better than that chance model, negative for worse.
#
# **Say it aloud:** `(po - pe) / (1 - pe)` is "the agreement achieved beyond chance, divided by the most agreement beyond chance that was possible".
#
# **Predict first:** the chapter's four-item example: rater 1 says A, A, B, B and rater 2 says A, B, B, B. Find `p_o`, `p_e` and kappa on paper.

# %%
rater1 = ["A", "A", "B", "B"]                          # <- edit me
rater2 = ["A", "B", "B", "B"]                          # <- edit me: same items, same order

n_items = len(rater1)
agree = [x == y for x, y in zip(rater1, rater2)]
po = sum(agree) / n_items
print("item  rater1  rater2  agree?")
for i, (x, y, a) in enumerate(zip(rater1, rater2, agree)):
    print(f"{i:4d}  {x:6s}  {y:6s}  {a}")
print(f"observed agreement p_o = {sum(agree)} / {n_items} = {po}")

c1, c2 = Counter(rater1), Counter(rater2)
pe = 0.0
for label in sorted(set(c1) | set(c2)):
    f1, f2 = c1[label] / n_items, c2[label] / n_items
    pe += f1 * f2
    print(f"label {label}: rater1 uses it {f1:.2f} of the time, rater2 {f2:.2f}; product {f1 * f2:.4f}")
print("chance agreement p_e = sum of the products =", pe)
kappa = (po - pe) / (1 - pe)
print(f"kappa = ({po} - {pe}) / (1 - {pe}) = {kappa}")
print("\nM.cohen:", M.cohen(rater1, rater2))

# %% [markdown]
# **What to notice.** The raters agree on most items, yet kappa is clearly lower than the raw agreement, because a good part of that agreement was available by chance given how often each rater uses each label. The function returns the same three numbers (`agreement`, `chance`, `kappa`), which for the default lists are the chapter's worked values.

# %% [markdown]
# ## Step 7: the same agreement, a different kappa
#
# Kappa depends on how unbalanced the labels are. Below, two pairs of raters both agree on the same fraction of items, but in the second pair almost every label is "ok".
#
# **Say it aloud:** `M.cohen(a, b)["kappa"]` is "run cohen on a and b, then take the entry named kappa from the result".
#
# **Predict first:** which pair gets the lower kappa, the balanced one or the lopsided one?

# %%
balanced_1 = ["ok"] * 5 + ["bad"] * 5
balanced_2 = ["ok"] * 4 + ["bad"] + ["bad"] * 4 + ["ok"]          # disagrees on 2 of 10
lopsided_1 = ["ok"] * 9 + ["bad"]
lopsided_2 = ["ok"] * 8 + ["bad"] + ["ok"]                         # disagrees on 2 of 10
for name, a, b in (("balanced labels", balanced_1, balanced_2), ("lopsided labels", lopsided_1, lopsided_2)):
    r_ = M.cohen(a, b)
    print(f"{name}: agreement = {r_['agreement']:.2f}  chance = {r_['chance']:.2f}  kappa = {r_['kappa']:+.4f}")

# %% [markdown]
# **What to notice.** Identical raw agreement, very different kappa. When nearly everything gets one label, chance agreement is already high and there is little room left to show real agreement; here the lopsided pair never agrees on a single "bad" item, and kappa goes below zero. This is why the chapter says to inspect the label frequencies and the disagreement examples, not kappa alone. Negative kappa means "below this chance model", not negative accuracy.

# %% [markdown]
# ## Step 8: Fleiss' kappa: more than two raters
#
# With several raters per item, we record a **count table**: one row per item, one column per category, each cell the number of raters who chose that category. Every row must add up to the same number of raters `m`.
#
# 1. **Within-item agreement** `P_i`: of all the ordered pairs of raters on that item, the fraction that agree: `(sum of squared counts - m) / (m * (m - 1))`.
# 2. Average the `P_i` to get the observed agreement.
# 3. **Category shares** `p_j`: the fraction of **all** ratings that went to category `j`.
# 4. Chance agreement is the sum of the squared shares.
# 5. Kappa is `(observed - chance) / (1 - chance)`, as before.
#
# **Say it aloud:** `(sum(v * v for v in row) - m) / (m * (m - 1))` is "the sum of squared counts minus the number of raters, over the number of ordered rater pairs".
#
# **Predict first:** the chapter's rows are `[3,0]`, `[2,1]`, `[0,3]`, `[1,2]` (three raters). What is `P_i` for a unanimous row? For a two-against-one row?

# %%
counts = [[3, 0],                                      # <- edit me: one row per item, one column per category
          [2, 1],                                      #    every row must add up to the same number of raters
          [0, 3],
          [1, 2]]

m_raters = sum(counts[0])
n_rows = len(counts)
print("raters per item m =", m_raters, "  items =", n_rows, "  ordered rater pairs per item m*(m-1) =", m_raters * (m_raters - 1))
P = []
for i, row in enumerate(counts):
    squares = sum(v * v for v in row)
    P_i = (squares - m_raters) / (m_raters * (m_raters - 1))
    P.append(P_i)
    print(f"item {i}: counts {row}  sum of squares {squares}  P_i = ({squares} - {m_raters}) / {m_raters * (m_raters - 1)} = {P_i:.10f}")
P_bar = sum(P) / n_rows
print("observed agreement (mean of P_i) =", round(P_bar, 10))

shares = [sum(row[j] for row in counts) / (n_rows * m_raters) for j in range(len(counts[0]))]
print("category shares p_j =", shares)
P_e = sum(s * s for s in shares)
print("chance agreement (sum of squared shares) =", P_e)
print("Fleiss kappa =", round((P_bar - P_e) / (1 - P_e), 10))
print("\nM.fleiss:", M.fleiss(counts))

# %% [markdown]
# **What to notice.** A unanimous row has within-item agreement 1; a split row has much less. With the default table the mean agreement, the chance term and the kappa are the chapter's worked values, and the function agrees with the hand calculation. The function insists on whole-number counts and the same number of ratings in every row: a missing rating needs an explicit decision, not a silent zero.

# %% [markdown]
# ## Step 9: pass@k: "would at least one of k samples pass?"
#
# A code model produces `n` samples for a problem; `c` of them pass the tests. **pass@k** estimates the chance that, if you picked `k` of those samples at random **without replacement**, at least one passes. It is easier to count the opposite: the chance that all `k` picked samples are failures.
#
# - First pick is a failure with probability `(n - c) / n`.
# - Given that, the second is a failure with probability `(n - c - 1) / (n - 1)` (one failure is gone, and one sample is gone).
# - And so on for `k` picks; multiply them, and subtract from 1.
#
# The same number is `1 - C(n - c, k) / C(n, k)`: the number of ways to choose `k` failures over the number of ways to choose any `k` samples.
#
# **Say it aloud:** `1 - math.prod((n - c - i) / (n - i) for i in range(k))` is "one minus the product, over the k picks, of the chance that this pick is yet another failure".
#
# **Predict first:** `n = 10`, `c = 3`, `k = 2`. The tempting formula is `1 - (1 - 3/10) ** 2`. Is the correct value higher or lower?

# %%
n, c, k_pass = 10, 3, 2                                # <- edit me: samples, passing samples, picks (1 <= k <= n)

all_fail = 1.0
for i in range(k_pass):
    step = (n - c - i) / (n - i)
    all_fail *= step
    print(f"pick {i + 1}: failures left {n - c - i} of {n - i} samples -> P(this pick fails too) = {step:.6f}; running product = {all_fail:.6f}")
by_hand = 1 - all_fail
print("pass@k by the product          :", round(by_hand, 10))
print("pass@k by counting subsets     :", round(1 - math.comb(n - c, k_pass) / math.comb(n, k_pass), 10),
      f" = 1 - C({n - c},{k_pass}) / C({n},{k_pass}) = 1 - {math.comb(n - c, k_pass)} / {math.comb(n, k_pass)}")
print("M.pass_at_k                    :", round(M.pass_at_k(n, c, k_pass), 10))
print("tempting plug-in 1-(1-c/n)**k  :", round(1 - (1 - c / n) ** k_pass, 10))

samples = [1] * c + [0] * (n - c)                      # 1 = passes; list every subset of size k and check directly
subsets = list(combinations(range(n), k_pass))
with_pass = sum(any(samples[i] for i in subset) for subset in subsets)
print(f"brute force: {with_pass} of {len(subsets)} subsets of size {k_pass} contain a passing sample = {with_pass / len(subsets):.10f}")

# %% [markdown]
# **What to notice.** Three routes (the product, the subset count, the brute-force listing of every subset) give the same value, and it equals the function's. The plug-in formula gives a different number because it imagines drawing **with** replacement from an estimated pass rate; the chapter quotes both values for the default inputs. The last line is the definition made literal: list every way to pick `k` samples and count those containing a pass.

# %% [markdown]
# ## Step 10: pass@k as k grows
#
# **Say it aloud:** `[M.pass_at_k(n, c, kk) for kk in range(1, n + 1)]` is "pass@k for every k from 1 up to n".
#
# **Predict first:** at which `k` does pass@k become exactly 1 when 3 of 10 samples pass?

# %%
ks = list(range(1, n + 1))
exact = [M.pass_at_k(n, c, kk) for kk in ks]
plug = [1 - (1 - c / n) ** kk for kk in ks]
for kk, e, p_ in zip(ks, exact, plug):
    print(f"k = {kk:2d}: pass@k = {e:.6f}   plug-in = {p_:.6f}")
print("first k with pass@k exactly 1:", next((kk for kk, e in zip(ks, exact) if e == 1.0), None), " (failures + 1 =", n - c + 1, ")")
print("never decreases with k?", all(b >= a for a, b in zip(exact, exact[1:])))

fig, ax = plt.subplots(figsize=(6.5, 3))
ax.plot(ks, exact, "o-", label="unbiased estimator (without replacement)")
ax.plot(ks, plug, "s--", label="plug-in 1-(1-c/n)^k")
ax.set(xlabel="k", ylabel="pass@k", title=f"n = {n} samples, c = {c} pass")
ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** pass@1 is simply `c / n`. The estimator never decreases with `k`, and it reaches exactly 1 as soon as `k` exceeds the number of failures: you can no longer pick `k` samples that all fail. The plug-in curve never reaches 1 and sits below the estimator for every `k` above 1.

# %% [markdown]
# ---
# ## Try it
#
# Four exercises. Change the value, **write your prediction**, rerun, then read the worked answer cell (each one runs).

# %% [markdown]
# ### Try it 1: a tighter cutoff
#
# Keep the default ranking `[irrelevant, paper_a, paper_b]` and gold set, but use `k = 2`. Predict recall@2, the reciprocal rank and nDCG@2 by hand (the ideal ranking now has two hits in two places).

# %%
# Worked answer 1
r2 = M.retrieval_metrics(["irrelevant", "paper_a", "paper_b"], {"paper_a", "paper_b"}, 2)
dcg2 = 0 / math.log2(2) + 1 / math.log2(3)
idcg2 = 1 / math.log2(2) + 1 / math.log2(3)
print("hits in the top 2: [0, 1]")
print("recall@2 = 1 / 2 =", r2["recall"], "  reciprocal rank =", r2["rr"])
print(f"DCG@2 = {dcg2:.6f}  IDCG@2 = {idcg2:.6f}  nDCG@2 = {dcg2 / idcg2:.6f}  (function: {r2['ndcg']:.6f})")

# %% [markdown]
# **Answer in words.** Cutting to two results loses one paper, so recall halves; the reciprocal rank is unchanged because the first hit is still at rank 2; nDCG falls because the only hit earns a discounted credit while the ideal fills both places.

# %% [markdown]
# ### Try it 2: a rater who always says the same thing
#
# Rater 1 labels ten items, seven "ok" and three "bad". Rater 2 says "ok" to everything. Predict the raw agreement and kappa.

# %%
# Worked answer 2
r1 = ["ok"] * 7 + ["bad"] * 3
r2_ = ["ok"] * 10
print(M.cohen(r1, r2_))

# %% [markdown]
# **Answer in words.** Raw agreement is high because most items are "ok", but the constant rater's agreement is exactly what chance predicts, so kappa is zero: a rater who conveys no information earns no credit, whatever the raw agreement.

# %% [markdown]
# ### Try it 3: make the raters unanimous
#
# Change the Fleiss table so every item is unanimous, with two items in each category. Predict kappa. Then make every item split two-against-one in the same direction and predict again.

# %%
# Worked answer 3
print("unanimous, balanced     :", M.fleiss([[3, 0], [3, 0], [0, 3], [0, 3]]))
print("every item split 2 to 1 :", M.fleiss([[2, 1], [2, 1], [2, 1], [2, 1]]))

# %% [markdown]
# **Answer in words.** Unanimous items with both categories in use give kappa 1. When every item has the same two-to-one split, the within-item agreement is **below** what the pooled category shares predict by chance, so kappa is negative: the raters disagree on every item even though the totals look stable.

# %% [markdown]
# ### Try it 4: one passing sample out of twenty
#
# `n = 20`, `c = 1`. Predict pass@1, pass@10 and pass@20.

# %%
# Worked answer 4
for kk in (1, 10, 20):
    print(f"pass@{kk:2d} = {M.pass_at_k(20, 1, kk):.4f}")

# %% [markdown]
# **Answer in words.** With a single passing sample, pass@k is the chance that the one good sample is among the `k` picked, which is `k / n`. Picking all twenty certainly includes it. Reporting only pass@20 for this model would hide that nineteen of its twenty attempts failed.
