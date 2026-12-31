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
# # Notebook 49: A reproduction's gap to the paper's number, taken apart step by step
#
# Companion to [Chapter 49: Reproducing papers](../tutorial/49_reproducing_papers.md), sections 49.4 (the scaling study) and 49.5 (when the numbers disagree).
# The functions are imported from `code/research/scaling49.py` (`frontier`, `SIZES`, and the model classes it builds on); nothing is copied. The chapter's twelve training runs were made on a GPU (the DGX Spark, bfloat16) and its data set needs a one-time download, so this notebook does **not** retrain: it reads the recorded results in `runs/49/grid/` and never writes there (**recorded path**; it says so again in Step 1).
#
# **What you can tinker with**
# - the tolerance that decides whether two compute budgets count as "nearby"
# - which runs enter the frontier fit, and the paper exponent you compare the fitted slope with
# - which frontier point is left out (the slope's noise band)
# - the pair of runs whose "tie" is tested against evaluation noise, and the bootstrap settings
# - a different model shape for the parameter count
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. Nothing is written to disk.
#
# **How to use each step.** Before each code cell: what it does, a **Say it aloud** line, and a **Predict first** prompt. After it: **What to notice**.

# %% [markdown]
# ## Step 0: import the chapter's code
#
# **Say it aloud:** `import scaling49 as s49` is "import the file scaling49.py and call it s49 for short".

# %%
import sys
sys.path.insert(0, "../code/research")
sys.path.insert(0, ".")

import json
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import scaling49 as s49
# %matplotlib inline

GRID = Path("../runs/49/grid")                         # recorded Spark runs: read only
print("model sizes (width, layers, feed-forward width):")
for name in ("s", "m", "l", "xl"):
    print(f"  {name:2s}: {s49.SIZES[name]}")
print("recorded run directories:", sorted(p.name for p in GRID.iterdir() if p.is_dir()))

# %% [markdown]
# **What to notice.** Four model sizes times three training lengths: twelve runs, named `size-steps`. `s-128` is the small model trained for 128 steps.

# %% [markdown]
# ## Step 1: rebuild the results table from the raw result files
#
# Each run left a `result.json`. We read all twelve and print the chapter's table from them. Nothing is trained here; these are the Spark's recorded numbers.
#
# **Say it aloud:** `json.loads(path.read_text())` is "read the file as text, then parse the text as JSON into a Python dictionary".
#
# **Predict first:** the chapter's prediction was "512 steps beats 32 steps for every size". Before looking: do you expect the largest model to have the lowest loss at 512 steps?

# %%
rows = [json.loads(p.read_text()) for p in sorted(GRID.glob("*/result.json"))]
print("size    params  steps  tokens  val_loss  seconds  status")
for r in rows:
    print(f"{r['size']:>4s} {r['params']:9d} {r['steps']:6d} {r['tokens']:7d}  {r['val_loss']:.6f}  {r['seconds']:7.2f}  {r['status']}")

table_txt = (GRID / "table.txt").read_text().splitlines()
mine = [f"{r['size']:>2} {r['params']:>9} {r['steps']:>3} {r['tokens']:>6} {r['val_loss']:.6f} {r['seconds']:.2f}" for r in rows]
print("\nidentical to the recorded table.txt rows:", mine == table_txt[1:1 + len(rows)])

by = {(r["size"], r["steps"]): r for r in rows}
for size in ("s", "m", "l", "xl"):
    print(f"  {size:2s}: loss at 32 steps {by[(size, 32)]['val_loss']:.4f} -> at 512 steps {by[(size, 512)]['val_loss']:.4f}"
          f"   longer is better: {by[(size, 512)]['val_loss'] < by[(size, 32)]['val_loss']}")
best = min(rows, key=lambda r: r["val_loss"])
print("best observed run:", best["size"], best["steps"], round(best["val_loss"], 6))

# %% [markdown]
# **What to notice.** The registered prediction holds for all four sizes. The best run is **not** the largest model. Note the unit: validation cross-entropy in nats per UTF-8 byte. A loss "per byte" cannot be compared with a paper's loss "per subword token" without converting.

# %% [markdown]
# ## Step 2: the compute proxy, by hand
#
# The papers plot loss against compute. A common rough count of training compute is `C = 6 * N * D` floating-point operations: `N` parameters, `D` training tokens, and the 6 for roughly two operations per parameter per token in the forward pass and four in the backward pass. Here `D = steps * batch * block`.
#
# **Say it aloud:** "compute is about six times parameters times training tokens".
#
# **Predict first:** `s-128` (small, longer) and `m-32` (medium, shorter): which used more compute by this count?

# %%
BATCH, BLOCK = 8, 128
a, b = by[("s", 128)], by[("m", 32)]
for r in (a, b):
    tokens = r["steps"] * BATCH * BLOCK
    proxy = 6 * r["params"] * tokens
    print(f"{r['size']}-{r['steps']}: D = {r['steps']} * {BATCH} * {BLOCK} = {tokens};  C = 6 * {r['params']} * {tokens} = {proxy:.4e}"
          f"   matches result.json: {tokens == r['tokens'] and proxy == r['compute_proxy']}")
print("compute ratio  s-128 / m-32 :", round(a["compute_proxy"] / b["compute_proxy"], 6))
print("loss           s-128, m-32  :", round(a["val_loss"], 6), round(b["val_loss"], 6))
print("loss gap (m-32 minus s-128) :", round(b["val_loss"] - a["val_loss"], 6))

# %% [markdown]
# **What to notice.** The two budgets are within a few percent of each other, and the smaller model trained longer is clearly ahead. This one pair is the chapter's direct evidence that, under this recipe, "bigger" is not always the best use of the same compute.

# %% [markdown]
# ## Step 3: check a parameter count yourself
#
# `N` in the formula is the model's parameter count. We build the small model with the chapter's own configuration and count. (Construction only; no training.)
#
# **Say it aloud:** `sum(p.numel() for p in model.parameters())` is "add up the number of elements of every parameter tensor".
#
# **Predict first:** doubling the width from 128 to 256 (keeping 4 layers): does the count double or roughly quadruple?

# %%
SIZE = "s"                                             # <- edit me: "s", "m", "l" or "xl"

width, layers, ff = s49.SIZES[SIZE]
model = s49.GPT(s49.GPTConfig(256, width, layers, 4, 2, ff, BLOCK))
counted = sum(p.numel() for p in model.parameters())
print(f"size {SIZE}: width {width}, layers {layers}, feed-forward {ff}")
print("parameters counted here      :", counted)
print("model.num_params()           :", model.num_params())
print("recorded in the result files :", by[(SIZE, 32)]["params"])
print("ratio m / s in the record    :", round(by[("m", 32)]["params"] / by[("s", 32)]["params"], 3))

# %% [markdown]
# **What to notice.** The count rebuilt on this machine equals the recorded one: the first checkpoint of a reproduction ("is it the same model?") passes. Width enters the weight matrices twice (rows and columns), so doubling it roughly quadruples the count.

# %% [markdown]
# ## Step 4: the observed frontier
#
# A run is **dominated** if another run used no more compute and reached a lower loss. The **frontier** is what remains. Recipe: sort by compute; walk from cheapest to most expensive; keep a run only if it beats the best loss seen so far.
#
# **Say it aloud:** "keep a point only if it is better than everything cheaper".
#
# **Predict first:** how many of the twelve runs survive? Will any `l` or `xl` run be among them?

# %%
best_so_far = float("inf")
kept = []
for r in sorted(rows, key=lambda r: (r["compute_proxy"], r["val_loss"])):
    keep = r["val_loss"] < best_so_far
    print(f"  {r['size']:>2s}-{r['steps']:<3d} C = {r['compute_proxy']:.3e}  loss {r['val_loss']:.4f}  best so far {best_so_far:.4f}  -> {'KEEP' if keep else 'dominated'}")
    if keep:
        kept.append(r); best_so_far = r["val_loss"]
fr = s49.frontier(rows)
print("frontier by hand :", [f"{r['size']}-{r['steps']}" for r in kept])
print("s49.frontier     :", [f"{r['size']}-{r['steps']}" for r in fr])

# %% [markdown]
# **What to notice.** Only small and medium runs survive. The frontier's loss goes down from left to right **by construction** (we only keep improvements), so a falling frontier is not, by itself, evidence of a scaling law.

# %% [markdown]
# ## Step 5: fit a line in log-log space and meet the gap
#
# The papers describe loss as a power law in compute, `L = k * C**b`. Taking logs gives a straight line: `log L = a + b * log C`. The slope `b` is the exponent. `np.polyfit(x, y, 1)` finds the least-squares line through the points.
#
# The chapter quotes Kaplan et al.'s exponent of about 0.050 for compute-efficient training, which as a slope of log-loss is negative.
#
# **Say it aloud:** "the slope of log loss against log compute is the power-law exponent".
#
# **Predict first:** will our slope be close to the paper's, shallower, or steeper?

# %%
PAPER_SLOPE = -0.050                                   # <- edit me: the paper's exponent as a log-log slope (chapter: Kaplan Eq. 1.3)

x = np.log([r["compute_proxy"] for r in fr])
y = np.log([r["val_loss"] for r in fr])
slope, intercept = np.polyfit(x, y, 1)
resid = y - (intercept + slope * x)
r2 = 1 - float(np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2))
summary = json.loads((GRID / "summary.json").read_text())
print(f"our slope      : {slope:.6f}   (recorded: {summary['slope_log_loss_log_compute']:.6f})")
print(f"descriptive R2 : {r2:.6f}   (recorded: {summary['r2_descriptive']:.6f})")
print(f"paper's slope  : {PAPER_SLOPE}")
print(f"gap            : ours is {slope / PAPER_SLOPE:.2f} times the paper's")
print(f"meaning: 10x compute multiplies loss by 10**slope = {10 ** slope:.3f} here, {10 ** PAPER_SLOPE:.3f} under the paper's exponent")
print("the recorded summary's own warning:", summary["warning"])

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.2))
colors = {"s": "tab:blue", "m": "tab:orange", "l": "tab:green", "xl": "tab:red"}
for size in ("s", "m", "l", "xl"):
    sub = sorted((r for r in rows if r["size"] == size), key=lambda r: r["tokens"])
    ax.plot([r["compute_proxy"] for r in sub], [r["val_loss"] for r in sub], "o-", color=colors[size], label=f"{size} ({sub[0]['params'] / 1e6:.2f}M)")
ax.scatter(np.exp(x), np.exp(y), s=130, facecolors="none", edgecolors="k", zorder=5, label="frontier points")
cx = np.array([np.exp(x).min(), np.exp(x).max()])
ax.plot(cx, np.exp(intercept + slope * np.log(cx)), "k--", label=f"our fit: slope {slope:.3f}")
ax.plot(cx, np.exp(y[0]) * (cx / cx[0]) ** PAPER_SLOPE, color="gray", ls=":", label=f"paper's slope {PAPER_SLOPE} (anchored at our first point)")
ax.set(xscale="log", yscale="log", xlabel="compute proxy 6 N D", ylabel="validation loss (nats / byte)",
       title="Twelve recorded runs, one seed each")
ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=0.25, which="both"); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Our line is several times steeper than the paper's. That is a **discrepancy to explain**, not a correction to the paper and not a failure. The chapter's rule: before any verdict, write down the candidate causes and say which of them you can test.
#
# **Candidate causes** (from the chapter's discrepancy table):
# 1. **Short training transients.** Our runs stop after at most 512 steps; early in training, loss falls fast with every extra step. The paper's exponent describes well-trained, compute-efficient models.
# 2. **Selection.** The line is fitted to the best points only, chosen after seeing the losses.
# 3. **Too few points.** Six points, one seed: the slope itself is uncertain.
# 4. **Different units and data.** Bytes versus subword tokens; a small, repeated corpus; no irreducible-loss offset in the fit.
# 5. **Different recipe.** One shared learning rate and schedule for every size.
#
# The next three steps test causes 1, 2 and 3 with the recorded runs. Causes 4 and 5 need new training runs and stay hypotheses.

# %% [markdown]
# ## Step 6: test cause 1, where does the slope come from?
#
# Compute `C = 6 N D` can grow in two ways: more training tokens `D` at fixed size, or more parameters `N` at fixed tokens. If the steep slope is a short-training effect, almost all of it should come from `D`. We fit the two directions separately.
#
# **Say it aloud:** "hold the model fixed and vary the tokens; then hold the tokens fixed and vary the model".
#
# **Predict first:** at a fixed 512 steps, does loss fall as the model grows from `s` to `xl`? What sign will that slope have?

# %%
print("slope of log loss against log tokens, at fixed model size:")
slopes_d = {}
for size in ("s", "m", "l", "xl"):
    sub = sorted((r for r in rows if r["size"] == size), key=lambda r: r["tokens"])
    slopes_d[size] = float(np.polyfit(np.log([r["tokens"] for r in sub]), np.log([r["val_loss"] for r in sub]), 1)[0])
    print(f"  size {size:2s}: {slopes_d[size]:+.4f}")
print("slope of log loss against log parameters, at fixed training tokens:")
slopes_n = {}
for steps in (32, 128, 512):
    sub = sorted((r for r in rows if r["steps"] == steps), key=lambda r: r["params"])
    slopes_n[steps] = float(np.polyfit(np.log([r["params"] for r in sub]), np.log([r["val_loss"] for r in sub]), 1)[0])
    print(f"  {steps:3d} steps: {slopes_n[steps]:+.4f}")
print(f"\nmean slope along tokens    : {np.mean(list(slopes_d.values())):+.4f}")
print(f"mean slope along parameters: {np.mean(list(slopes_n.values())):+.4f}")
print(f"frontier slope (Step 5)    : {slope:+.4f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for size in ("s", "m", "l", "xl"):
    sub = sorted((r for r in rows if r["size"] == size), key=lambda r: r["tokens"])
    axes[0].plot([r["tokens"] for r in sub], [r["val_loss"] for r in sub], "o-", color=colors[size], label=size)
axes[0].set(xscale="log", yscale="log", xlabel="training tokens D (model fixed)", ylabel="validation loss", title="More training: loss falls steeply")
axes[0].legend(fontsize=8, title="size")
for steps, marker in ((32, "o"), (128, "s"), (512, "D")):
    sub = sorted((r for r in rows if r["steps"] == steps), key=lambda r: r["params"])
    axes[1].plot([r["params"] for r in sub], [r["val_loss"] for r in sub], marker + "-", color="gray", label=f"{steps} steps")
axes[1].set(xscale="log", xlabel="parameters N (tokens fixed)", title="Bigger model: almost flat")
axes[1].legend(fontsize=8)
for ax in axes:
    ax.grid(alpha=0.25, which="both")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Along the token axis every size shows a steep negative slope, about as steep as the frontier's. Along the parameter axis the slope is several times smaller, and it shrinks towards zero as training gets longer. So the frontier slope is essentially a **training-length** effect: in this grid, loss falls because the models train longer, and model size contributes almost nothing. That supports cause 1: the grid lives in the early transient, a regime the paper's exponent does not describe. The prediction made by cause 1 was checked and came out as it said; the cause is supported, not proven (a different learning rate per size, cause 5, could also flatten the right panel).

# %% [markdown]
# ## Step 7: test causes 2 and 3, how much does the slope depend on which points are in the fit?
#
# **Leave-one-out**: drop each frontier point in turn and refit. The range of slopes is a rough noise band for the fit. Then fit **all twelve** runs instead of the selected six (no selection), and only the longest runs.
#
# **Say it aloud:** "if removing one point moves the answer a lot, the answer was resting on that point".
#
# **Predict first:** will any of these fits come near the paper's value? Will they agree with each other?

# %%
DROP = 0                                               # <- edit me: index of the frontier point to leave out first (0 = cheapest)

labels = [f"{r['size']}-{r['steps']}" for r in fr]
loo = []
for i in range(len(fr)):
    keep_idx = [j for j in range(len(fr)) if j != i]
    loo.append(float(np.polyfit(x[keep_idx], y[keep_idx], 1)[0]))
print(f"leaving out {labels[DROP]}: slope {loo[DROP]:+.4f}")
for lab, s in zip(labels, loo):
    print(f"  without {lab:6s}: {s:+.4f}")
print(f"leave-one-out range: {min(loo):+.4f} to {max(loo):+.4f}   (all six: {slope:+.4f})")

x_all = np.log([r["compute_proxy"] for r in rows]); y_all = np.log([r["val_loss"] for r in rows])
slope_all = float(np.polyfit(x_all, y_all, 1)[0])
long_runs = [r for r in rows if r["steps"] == 512]
slope_long = float(np.polyfit(np.log([r["compute_proxy"] for r in long_runs]), np.log([r["val_loss"] for r in long_runs]), 1)[0])
print(f"all twelve runs, no selection   : {slope_all:+.4f}")
print(f"only the four 512-step runs     : {slope_long:+.4f}")
print(f"paper's slope for comparison    : {PAPER_SLOPE:+.4f}")

fig, ax = plt.subplots(figsize=(7, 3))
ax.axvspan(min(loo), max(loo), color="tab:blue", alpha=0.15, label="leave-one-out range")
ax.plot(loo, [0] * len(loo), "|", color="tab:blue", ms=18)
for value, name, color in ((slope, "frontier fit", "k"), (slope_all, "all 12 runs", "tab:purple"),
                           (slope_long, "512-step runs only", "tab:green"), (PAPER_SLOPE, "paper", "gray")):
    ax.axvline(value, color=color, ls="--", label=f"{name}: {value:+.3f}")
ax.set_yticks([]); ax.set(xlabel="slope of log loss against log compute", title="The same twelve runs give very different slopes")
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0)); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Three things. (1) Dropping a single point moves the slope by an amount comparable to the paper's whole exponent (compare the printed range with the paper's value), so six points cannot pin the slope down (cause 3 is real). (2) Without selection the slope is much shallower: choosing the best points made the line steeper (cause 2 is real). (3) The longest runs alone give a slope near zero: at a fixed training length, the bigger models are no better. Put together, the same twelve runs yield slopes on **both sides** of the paper's value, depending only on which points the analyst keeps. You could "reproduce" the paper's exponent, or almost any other, by choosing points after seeing them. That is why the chapter reports a local trade-off with a warning, not an exponent, and why the fitting rule belongs in the plan written before the runs.

# %% [markdown]
# ## Step 8: is a "tie" a tie? Evaluation noise
#
# Two runs ended almost level: `m-128` and `xl-128`. Each `result.json` stores the loss of every one of the 16 validation batches, and the batches are the **same windows** for every run (fixed evaluation seeds). So we can pair them: subtract batch by batch, then bootstrap the mean difference over batches.
#
# **Say it aloud:** "resample the validation batches with replacement; recompute the mean gap each time".
#
# **Predict first:** the two mean losses differ in the fifth decimal place. Will the 95% interval for the gap include zero?

# %%
PAIR = (("m", 128), ("xl", 128))                       # <- edit me: two (size, steps) runs to compare
RESAMPLES = 5000                                       # <- edit me
SEED = 0                                               # <- edit me

u = np.array(by[PAIR[0]]["val_batch_losses"]); v = np.array(by[PAIR[1]]["val_batch_losses"])
gap = v - u
print(f"{PAIR[0][0]}-{PAIR[0][1]} mean loss {u.mean():.6f};  {PAIR[1][0]}-{PAIR[1][1]} mean loss {v.mean():.6f}")
print("per-batch gaps:", np.round(gap, 3).tolist())
print(f"mean gap {gap.mean():+.6f};  batches where the second run is worse: {int((gap > 0).sum())} of {len(gap)}")
rng = np.random.default_rng(SEED)
boots = gap[rng.integers(len(gap), size=(RESAMPLES, len(gap)))].mean(axis=1)
lo, hi = np.quantile(boots, [0.025, 0.975])
print(f"bootstrap 95% interval for the mean gap: [{lo:+.4f}, {hi:+.4f}]  -> includes zero: {lo <= 0 <= hi}")
print(f"spread of one run's batch losses (sample SD): {u.std(ddof=1):.4f};  spread of the paired gaps: {gap.std(ddof=1):.4f}")

fig, ax = plt.subplots(figsize=(6.5, 3))
ax.hist(boots, bins=60, color="tab:blue", alpha=0.8)
ax.axvline(0, color="k", lw=1); ax.axvline(lo, color="tab:red", ls="--"); ax.axvline(hi, color="tab:red", ls="--", label="95% interval")
ax.set(xlabel=f"mean gap {PAIR[1][0]}-{PAIR[1][1]} minus {PAIR[0][0]}-{PAIR[0][1]} (nats/byte)", ylabel="resamples", title="Bootstrap over the 16 shared validation batches")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The interval is more than a hundred times wider than the gap and straddles zero: the evaluation alone cannot rank these two runs. Pairing still helped, because the gaps vary much less than the raw batch losses (both models find the same batches hard). This covers **evaluation** noise only. The other source, the training seed, needs new runs: that is the chapter's 🔬 exercise (three seeds on your CPU, with a stated tolerance of 0.01 nats/byte against the Spark's numbers).

# %% [markdown]
# ## Try it
#
# Each exercise: change a value, **predict**, run, compare. A worked answer cell follows each one.
#
# ### Try it 1: is the allocation contrast safe from evaluation noise?
#
# Repeat Step 8 for `s-128` against `m-32`. Predict whether the interval includes zero.

# %%
# Worked answer 1
u1 = np.array(by[("s", 128)]["val_batch_losses"]); v1 = np.array(by[("m", 32)]["val_batch_losses"])
g1 = v1 - u1
b1 = g1[np.random.default_rng(0).integers(len(g1), size=(5000, len(g1)))].mean(axis=1)
lo1, hi1 = np.quantile(b1, [0.025, 0.975])
print(f"mean gap m-32 minus s-128: {g1.mean():+.4f}; batches favouring s-128: {int((g1 > 0).sum())} of {len(g1)}")
print(f"95% interval: [{lo1:+.4f}, {hi1:+.4f}]  includes zero: {lo1 <= 0 <= hi1}")

# %% [markdown]
# **Answer in words.** Every batch favours the small, longer-trained model and the interval is far from zero. This contrast is robust to evaluation noise; whether it survives a new seed or other hardware is what the chapter's CPU replication measures.

# %% [markdown]
# ### Try it 2: within the reproduction tolerance?
#
# The chapter's tolerance for "this point reproduced" is 0.01 nats/byte. Suppose your CPU rerun of `m-128` gives the value below. Decide: reproduced? And is the tolerance smaller or larger than the `m-128` / `xl-128` gap?

# %%
# Worked answer 2
MY_M128 = 1.7512                                       # <- edit me: put your own CPU result here
TOLERANCE = 0.01                                       # <- edit me
ref_m, ref_xl = by[("m", 128)]["val_loss"], by[("xl", 128)]["val_loss"]
dev = MY_M128 - ref_m
print(f"deviation from the Spark value: {dev:+.6f}  within tolerance {TOLERANCE}: {abs(dev) <= TOLERANCE}")
print(f"gap between m-128 and xl-128 on the Spark: {ref_xl - ref_m:+.6f}")
print(f"tolerance / gap = {TOLERANCE / abs(ref_xl - ref_m):.0f}")

# %% [markdown]
# **Answer in words.** With this made-up value the point reproduces within tolerance, yet the tolerance is over a hundred times the gap between the two "tied" runs. A reproduction can succeed point by point and still be unable to confirm a ranking that depends on a difference smaller than its tolerance. State the tolerance before the rerun, and state which conclusions it can and cannot support.

# %% [markdown]
# ### Try it 3: a floor changes the exponent
#
# Power-law fits often subtract an irreducible loss `E` first: `log(L - E) = a + b log C`. Refit the frontier with `E = 1.0`. Predict whether the slope gets steeper or shallower.

# %%
# Worked answer 3
for E in (0.0, 0.5, 1.0, 1.2):                         # <- edit me: candidate floors, all below the best loss
    sE = float(np.polyfit(x, np.log(np.exp(y) - E), 1)[0])
    print(f"floor E = {E:.1f}: slope {sE:+.4f}")
print("best observed loss:", round(float(np.exp(y).min()), 4))

# %% [markdown]
# **Answer in words.** Steeper, and without limit as `E` approaches the best observed loss. Six points cannot identify the floor and the exponent together, so the "exponent" is partly a choice. This is one more reason the chapter reports a descriptive slope with a warning rather than a law.

# %% [markdown]
# ### Try it 4: write the discrepancy row
#
# Fill one row of the chapter's discrepancy table for the slope, using only numbers computed above.

# %%
# Worked answer 4
print("| Quantity | Paper target | Our observation | Tested cause | Result of the test | Severity |")
print("|---|---|---|---|---|---|")
print(f"| loss-compute slope | {PAPER_SLOPE} | {slope:.3f} (6 selected points, 1 seed) | short transients |"
      f" slope along tokens {np.mean(list(slopes_d.values())):+.3f}, along parameters {np.mean(list(slopes_n.values())):+.3f} | fatal to an exponent claim |")
print(f"| same | same | same | selection, few points | all 12 runs {slope_all:+.3f}; leave-one-out {min(loo):+.3f} to {max(loo):+.3f} | material |")

# %% [markdown]
# **Answer in words.** A good row separates what was observed from what is proposed, names the test that was run, and gives the test's result as a number. "Learning rate differs" would stay in a separate row marked *untested*.
