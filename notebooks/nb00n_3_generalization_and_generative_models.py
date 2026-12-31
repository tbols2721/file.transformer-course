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
# # Notebook NN 3: Generalization and generative models, with every number editable
#
# Companion to [Neural Networks Foundations, Part 3: Generalization, phenomena, and generative models](../tutorial/00_nn_foundations_3_generalization_and_generative_models.md).
# The functions come from the lesson's script `code/nn/nn3.py` (imported here as `nn3`): `nn3.demos`, `nn3.ece`,
# `nn3.fgsm`, `nn3.gaussian_kl`, `nn3.reparameterize`, `nn3.q_sample`, `nn3.ModularMLP`, `nn3.modular_split` and
# `nn3.Denoiser`. Nothing is copied. Each calculation is done by hand in plain Python first, and then the lesson's
# function is called on the same numbers, so that you can see the two agree.
#
# **What you can tinker with** (look for `# <- edit me`)
# - the four error indicators and the population weights of the risk example (§1), and `n`, `delta` of the Hoeffding radius
# - the two predictions, the truth and the noise of the bias–variance example (§2)
# - the number of training rows, the label noise and the widths of a small double-descent sweep (§4)
# - the number of updates and the weight decay of a modular-addition run with the lesson's own model (§5)
# - the starting point of gradient descent on an under-determined problem (§6)
# - the confidences, the correctness and the number of bins of an ECE calculation; the temperature (§8)
# - the gradient and `epsilon` of an FGSM step, by hand and with `nn3.fgsm` (§9)
# - `mu`, `log variance` and `eps` of a VAE latent (§13); the two distributions of a GAN (§14)
# - the noise level of a diffusion step, and the number of training steps of a small denoiser (§15)
# - the three next-token probabilities of a sentence, and its perplexity (§19)
#
# **Run time:** about 15 seconds on a laptop CPU with 4 threads. No network, no GPU. The only files written are the
# lesson's fixture figures, and they are redirected into a temporary folder that is deleted at the end.
#
# **Which path runs here.** The lesson's large labs (MNIST classifier, double descent, 100,000-update grokking, VAE,
# GAN, 20,000-step diffusion) ran on a GPU and need a dataset download. This notebook does **not** rerun them. For
# each one it runs a **small CPU stand-in of the same mechanism** and, for grokking, it also **reads the lesson's
# recorded run** from `runs/nn/nn3/` and plots it. Every cell says which of the two it is showing.
#
# **How to read this notebook.** Before each code cell a text cell says what the cell does, gives a *Say it aloud*
# line (the key expression in words you could speak) and a *Predict first* prompt. Write your prediction down, then
# run the cell. After it, *What to notice* points at the result. The statements in *What to notice* describe the
# default values; when you edit a value, the printed numbers are the truth.

# %% [markdown]
# ## 0. Setup: import the lesson's code
#
# `sys.path` is the list of folders Python searches when it meets `import name`. We add `code/nn` to it, so that
# `import nn3` finds the lesson's script. Two details need care:
#
# 1. `nn3.py` saves a small figure every time `nn3.demos(...)` runs, into the folder named by `nn3.FIG`. That folder
#    is the lesson's figure folder. A notebook must not overwrite the lesson's figures, so we point `nn3.FIG` at a
#    temporary folder made by `tempfile`.
# 2. `nn3.py` tells matplotlib to draw into files only (`matplotlib.use('Agg')`). The line `%matplotlib inline`
#    after the import switches drawing back to the notebook.
#
# **Say it aloud:** "`nn3.FIG = TMP` rebinds the module's variable `FIG`, so every later `savefig` inside `nn3`
# writes under my temporary folder."
#
# **Predict first:** `nn3.ITEMS` lists the lesson's numbered sections that have a small hand example. The lesson has
# 19 sections. How many items do you expect?

# %%
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, ".")
from nbhelpers import CODE

sys.path.insert(0, str(CODE / "nn"))

import numpy as np
import torch
import torch.nn.functional as F

import nn3
import matplotlib.pyplot as plt

# %matplotlib inline
torch.set_num_threads(4)
np.set_printoptions(precision=4, suppress=True)

ROOT = CODE.parent
TMP_HANDLE = tempfile.TemporaryDirectory(prefix="nb00n3_")
TMP = Path(TMP_HANDLE.name)
nn3.FIG = TMP                                   # the lesson's fixture figures go here, not into tutorial/figures
T_START = time.perf_counter()

print("lesson script :", os.path.relpath(nn3.__file__, ROOT))
print("figure folder : $TMP (a tempfile directory; the lesson's figures are untouched)")
print("items         :", len(nn3.ITEMS))
print(nn3.ITEMS)

# %% [markdown]
# **What to notice.** One item per section. `nn3.demos("name")` returns a dictionary of the numbers that the
# section's *Worked example by hand* states. In every section below we first compute those numbers ourselves and
# then compare with `nn3.demos`.

# %% [markdown]
# ## 1. Empirical risk and population risk
#
# A **risk** is an average loss. The **empirical risk** averages over the examples you hold: add the losses, divide
# by how many there are. The **population risk** averages over every case that could occur, each weighted by how
# likely it is. Here the loss is 0 for a right answer and 1 for a wrong one, and the classifier fails on the second
# of four possible cases.
#
# **Say it aloud:** "`sum(w * e for w, e in zip(weights, errors))` multiplies each error by the chance of its case
# and adds the products; that is an expectation."
#
# **Predict first:** the sample holds each case once. What is the empirical risk? The cases have probabilities
# 0.1, 0.2, 0.3, 0.4. What is the population risk?

# %%
errors = [0.0, 1.0, 0.0, 0.0]                    # <- edit me: 1 = the classifier is wrong on this case
weights = [0.1, 0.2, 0.3, 0.4]                   # <- edit me: how likely each case is (must sum to 1)

empirical = sum(errors) / len(errors)
population = sum(w * e for w, e in zip(weights, errors))
print("weights sum to", round(sum(weights), 10))
print("empirical risk  = sum of errors / count =", sum(errors), "/", len(errors), "=", empirical)
print("population risk = sum of weight * error =",
      " + ".join(f"{w}*{e:g}" for w, e in zip(weights, errors)), "=", round(population, 10))
print("generalization gap = population - empirical =", round(population - empirical, 10))

fixture = nn3.demos("generalization")
print("\nnn3.demos('generalization'):", fixture)

# %% [markdown]
# **What to notice.** Neither number is wrong. They answer different questions: "how often was it wrong on the cases
# I hold?" and "how often will it be wrong on cases drawn the way the world draws them?". The lesson's fixture uses
# the default numbers above; if you edit `errors` or `weights` your two results move and the fixture does not.

# %% [markdown]
# ### 1b. A mean of batch means is not the dataset mean
#
# Three batches have 3, 3 and 1 rows, and mean losses 1, 2 and 4. The dataset mean must weight each batch by its
# number of rows.
#
# **Say it aloud:** "size times mean gives the batch's total loss; I add the totals and divide by the total number
# of rows."
#
# **Predict first:** which is larger, the row-weighted mean or the plain average of the three batch means? Why?

# %%
sizes = [3, 3, 1]                                # <- edit me
means = [1.0, 2.0, 4.0]                          # <- edit me

totals = [s * m for s, m in zip(sizes, means)]
weighted = sum(totals) / sum(sizes)
unweighted = sum(means) / len(means)
print("batch totals:", totals, " sum:", sum(totals), " rows:", sum(sizes))
print("row-weighted mean      =", sum(totals), "/", sum(sizes), "=", round(weighted, 6))
print("average of batch means =", sum(means), "/", len(means), "=", round(unweighted, 6))
print("fixture:", round(fixture["weighted_batch_mean"], 6), "and", round(fixture["unweighted_batch_mean"], 6))

# %% [markdown]
# **What to notice.** The short batch has the largest mean. The plain average gives that single row the same say as
# three rows, so it comes out too high. An evaluation loop that averages per-batch losses makes this mistake
# whenever the last batch is short.

# %% [markdown]
# ### 1c. How far can a test error be from the truth? The Hoeffding radius
#
# For a predictor that was fixed before the test examples were drawn, and a loss between 0 and 1, Hoeffding's
# inequality says: with probability at least `1 - delta`, the test error is within
# `epsilon = sqrt(log(2 / delta) / (2 n))` of the population risk.
#
# **Say it aloud:** "epsilon equals the square root of, log of two over delta, divided by two n."
#
# **Predict first:** to halve the radius, by what factor must `n` grow?

# %%
n = 1000                                         # <- edit me: number of test examples
delta = 0.05                                     # <- edit me: allowed failure probability


def hoeffding_radius(n, delta):
    return math.sqrt(math.log(2 / delta) / (2 * n))


eps = hoeffding_radius(n, delta)
print(f"log(2/delta) = log({2 / delta:g}) = {math.log(2 / delta):.6f}")
print(f"2n = {2 * n}")
print(f"epsilon = sqrt({math.log(2 / delta):.6f} / {2 * n}) = {eps:.6f}")
print("fixture (n = 1000, delta = 0.05):", round(fixture["hoeffding_radius_n1000"], 6))
print(f"with 4 times the examples: {hoeffding_radius(4 * n, delta):.6f}  (ratio {hoeffding_radius(4 * n, delta) / eps:.3f})")

ns = np.array([100, 300, 1000, 3000, 10000, 30000, 100000])
fig, ax = plt.subplots(figsize=(6, 3.2))
for d in [0.05, 0.001]:
    ax.plot(ns, [hoeffding_radius(int(k), d) for k in ns], "o-", label=f"delta = {d}")
ax.scatter([n], [eps], color="tab:red", zorder=3, label="your n, delta")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("number of test examples n"); ax.set_ylabel("radius epsilon")
ax.set_title("Hoeffding radius: a straight line of slope -1/2 on log axes")
ax.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** `n` sits under a square root, so four times the examples halve the radius. Asking for a much
# smaller failure probability costs little, because `delta` sits inside a logarithm. The bound says nothing if the
# predictor was chosen by looking at these same test examples.

# %% [markdown]
# ## 2. Bias, variance and noise add up
#
# Train the same method on two different training sets and you get two different predictions at one input: here 1
# and 3. The true value is 3. The label you would measure also carries noise with variance 0.25.
#
# - **bias squared**: (average prediction − truth)², the error of the *average* model
# - **variance**: how much the predictions scatter around their own average
# - **noise**: the part no model can remove
#
# **Say it aloud:** "expected squared error equals bias squared plus variance plus noise variance."
#
# **Predict first:** compute the three parts for predictions 1 and 3, truth 3, noise 0.25, and their sum.

# %%
predictions = [1.0, 3.0]                         # <- edit me: one prediction per training set
truth = 3.0                                      # <- edit me
noise_variance = 0.25                            # <- edit me

mean_prediction = sum(predictions) / len(predictions)
bias_squared = (mean_prediction - truth) ** 2
variance = sum((p - mean_prediction) ** 2 for p in predictions) / len(predictions)
direct = sum((p - truth) ** 2 for p in predictions) / len(predictions) + noise_variance

print("mean prediction:", mean_prediction)
print("bias squared   = (mean - truth)^2 =", bias_squared)
print("variance       = mean of (prediction - mean)^2 =", variance)
print("noise variance =", noise_variance)
print("sum of the three parts:", bias_squared + variance + noise_variance)
print("computed directly, mean of (prediction - truth)^2 + noise:", direct)
print("nn3.demos('bias_variance'):", nn3.demos("bias_variance"))

fig, ax = plt.subplots(figsize=(6, 1.8))
left = 0.0
for label, value in [("bias squared", bias_squared), ("variance", variance), ("noise", noise_variance)]:
    ax.barh(["expected\nsquared error"], [value], left=left, label=f"{label} = {value:g}")
    left += value
ax.set_xlabel("additive parts of the risk"); ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.5))
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The sum of the three parts equals the error computed directly. That is an identity, not an
# approximation. The randomness is explicit: "variance" here means variance over *training sets*.

# %% [markdown]
# ## 3. Capacity: can a class of functions fit random signs?
#
# **Rademacher complexity** asks: give every input a random label, +1 or −1; how well can the best function in the
# class agree with those labels, on average over the coin flips? A class that can always agree perfectly scores 1.
# The cell lists all four sign patterns for two inputs and scores a class holding only the two constant functions
# (always +1, always −1).
#
# **Say it aloud:** "for each sign pattern I take the best function's mean agreement, then I average over patterns."
#
# **Predict first:** for the pattern (+1, −1), what is the best a constant function can do?

# %%
patterns = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
constant_class = [(1, 1), (-1, -1)]              # the outputs of "always +1" and "always -1" on the two inputs

best = []
for sigma in patterns:
    alignments = [sum(s * f for s, f in zip(sigma, outputs)) / len(sigma) for outputs in constant_class]
    best.append(max(alignments))
    print(f"signs {sigma}: alignment of each function {alignments} -> best {max(alignments)}")
print("constant class:  mean of the best alignments =", sum(best) / len(best))
print("all labelings:   every pattern is matched exactly, so the mean is", 1.0)
print("nn3.demos('capacity'):", nn3.demos("capacity"))

# %% [markdown]
# **What to notice.** The constant class matches two of the four patterns exactly and scores 0 on the other two, so
# its complexity is one half. A class that realizes all labelings scores 1: it can fit pure noise, which means a low
# training error tells you nothing by itself.

# %% [markdown]
# ## 4. Double descent: fit becomes fragile near interpolation
#
# First the hand example. The design matrix is diagonal with entries 1 and 0.01, the targets are 1 and 0.1. Solving
# exactly means dividing each target by its diagonal entry.
#
# **Say it aloud:** "`w_i = y_i / x_ii`; dividing by a number close to zero gives a large weight."
#
# **Predict first:** what are the two weights? How long is the weight vector?

# %%
diagonal = [1.0, 0.01]                           # <- edit me: the second entry is the weak direction
targets = [1.0, 0.1]                             # <- edit me

w = [y / d for y, d in zip(targets, diagonal)]
norm = math.sqrt(sum(v * v for v in w))
print("weights:", w)
print("norm   :", round(norm, 6))
print("nn3.demos('double_descent'):", nn3.demos("double_descent"))

# %% [markdown]
# **What to notice.** The fit is exact (residual 0), and the price is a weight of 10 on a direction the data barely
# measures. A small error in that target would be multiplied by 100.
#
# ### 4b. The same effect in a sweep (small CPU stand-in)
#
# The lesson's lab fits a **minimum-norm linear readout** on top of a frozen random ReLU layer, on 256 MNIST images
# with 52 flipped labels, on the Spark. Here we run the **same recipe on synthetic data** so that it needs no
# download: a frozen random first layer, a least-squares readout from `torch.linalg.lstsq` (the same call and
# driver the lesson uses), widths from far below to far above the number of training rows.
#
# **Say it aloud:** "the readout has `width` unknowns and `n_train` equations; when the two are equal it can just
# barely fit every row, noise included."
#
# **Predict first:** at which width will the test error be worst?

# %%
N_TRAIN = 100                                    # <- edit me: number of training rows
N_TEST = 2000
FLIP = 0.1                                       # <- edit me: fraction of training labels flipped
WIDTHS = [5, 10, 20, 40, 60, 80, 90, 100, 110, 120, 150, 200, 400, 1600]   # <- edit me
DD_SEEDS = [0, 1, 2]


def double_descent_sweep(n_train, flip, widths, seeds, n_test=N_TEST, dim=10):
    rows = []
    for seed in seeds:
        g = torch.Generator().manual_seed(seed)
        teacher = torch.randn(dim, generator=g, dtype=torch.float64)
        x = torch.randn(n_train, dim, generator=g, dtype=torch.float64)
        tx = torch.randn(n_test, dim, generator=g, dtype=torch.float64)
        y, ty = torch.sign(x @ teacher), torch.sign(tx @ teacher)
        noisy = y.clone()
        n_flip = int(flip * n_train)
        noisy[:n_flip] = -noisy[:n_flip]                              # label noise on the first rows
        first = torch.randn(dim, max(widths), generator=g, dtype=torch.float64) / math.sqrt(dim)
        offset = 0.5 * torch.randn(max(widths), generator=g, dtype=torch.float64)
        h, ht = F.relu(x @ first + offset), F.relu(tx @ first + offset)   # frozen features, never trained
        for width in widths:
            a, at = h[:, :width], ht[:, :width]
            readout = torch.linalg.lstsq(a, noisy[:, None], driver="gelsd", rcond=1e-10).solution
            rows.append({"seed": seed, "width": width,
                         "train_error": float((torch.sign(a @ readout)[:, 0] != noisy).double().mean()),
                         "test_error": float((torch.sign(at @ readout)[:, 0] != ty).double().mean()),
                         "norm": float(readout.norm())})
    return rows


dd = double_descent_sweep(N_TRAIN, FLIP, WIDTHS, DD_SEEDS)


def mean_by_width(rows, key, widths):
    return np.array([np.mean([r[key] for r in rows if r["width"] == wd]) for wd in widths])


print("path: small synthetic stand-in on the CPU (the lesson's MNIST lab ran on the Spark)")
print(f"{'width':>6} {'train err':>10} {'test err':>9} {'readout norm':>13}   (mean over {len(DD_SEEDS)} seeds)")
for wd, tr, te, nm in zip(WIDTHS, mean_by_width(dd, "train_error", WIDTHS), mean_by_width(dd, "test_error", WIDTHS),
                          mean_by_width(dd, "norm", WIDTHS)):
    print(f"{wd:>6} {tr:>10.3f} {te:>9.3f} {nm:>13.2f}")
test_curve = mean_by_width(dd, "test_error", WIDTHS)
print("worst mean test error at width", WIDTHS[int(test_curve.argmax())], "; number of training rows:", N_TRAIN)
below = [i for i, wd in enumerate(WIDTHS) if wd < N_TRAIN]
if below:
    best_below = min(below, key=lambda i: test_curve[i])
    print(f"best mean test error below {N_TRAIN} features: {test_curve[best_below]:.3f} at width {WIDTHS[best_below]};"
          f"  at the widest ({WIDTHS[-1]}): {test_curve[-1]:.3f}")

fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
axs[0].plot(WIDTHS, mean_by_width(dd, "train_error", WIDTHS), "o-", label="train error (noisy labels)")
axs[0].plot(WIDTHS, test_curve, "s-", label="test error (clean labels)")
axs[1].plot(WIDTHS, mean_by_width(dd, "norm", WIDTHS), "d-", color="tab:green")
for ax in axs:
    ax.set_xscale("log", base=2); ax.axvline(N_TRAIN, color="gray", ls="--")
    ax.set_xlabel("width of the frozen ReLU layer (dashed: width = training rows)")
axs[0].set_ylabel("error fraction"); axs[0].legend(fontsize=8)
axs[1].set_ylabel("norm of the readout"); axs[1].set_yscale("log")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Read the test-error column from top to bottom: it falls, rises to a peak, and falls again.
# Training error reaches zero as the width reaches the number of training rows: the readout now fits the flipped
# labels too. At that width the readout's norm spikes and the test error has its peak; wider still, the
# minimum-norm solution has room to fit the noise more gently and the test error comes back down.
# Scope: this is a random-feature model with only the last layer fitted, on synthetic data, three seeds. The
# lesson's recorded MNIST numbers are in its §4 table.

# %% [markdown]
# ## 5. Grokking: memorizing first, the rule much later
#
# The task is addition modulo `p`: the label of the pair `(a, b)` is the remainder of `a + b` after dividing by `p`.
# First the three small numbers of the hand example.
#
# **Say it aloud:** "`(4 + 5) % 7` is the remainder of nine divided by seven"; "`(1 - lr * wd) ** t` is the factor
# by which weight decay alone would shrink a weight after t updates."
#
# **Predict first:** `(4 + 5) % 7`? The chance of guessing one of 31 residues? Is `0.999 ** 1000` nearer 0.9, 0.37
# or 0?

# %%
a, b, modulus = 4, 5, 7                          # <- edit me
lr, weight_decay, updates = 0.001, 1.0, 1000     # <- edit me

print(f"({a} + {b}) % {modulus} =", (a + b) % modulus)
print("chance accuracy with 31 residues: 1/31 =", 1 / 31)
print(f"shrink factor (1 - {lr}*{weight_decay})^{updates} =", (1 - lr * weight_decay) ** updates,
      " compare exp(-lr*wd*t) =", math.exp(-lr * weight_decay * updates))
print("nn3.demos('grokking'):", nn3.demos("grokking"))

# %% [markdown]
# **What to notice.** `(1 - x)^t` is close to `exp(-x t)` when `x` is small; with `x t = 1` that is about `1/e`.
# Weight decay is slow: it needs on the order of `1 / (lr * wd)` updates to matter.
#
# ### 5b. The lesson's own model, a short CPU run
#
# `nn3.modular_split(31)` lists all 31 × 31 ordered pairs and splits them at random: 40 % to train on, the rest
# held out. `nn3.ModularMLP` is the lesson's network. The loop below is the lesson's training loop (`AdamW`,
# learning rate 0.001, betas (0.9, 0.98), full batch), run for a few thousand updates instead of 100,000.
#
# **Say it aloud:** "training accuracy is measured on the pairs the model was fitted to; validation accuracy on the
# pairs it never saw."
#
# **Predict first:** after 3,000 updates, what will training accuracy be? Validation accuracy: near 1, near one
# half, or near chance (1/31)?

# %%
GROK_STEPS = 3000                                # <- edit me: number of AdamW updates (the lesson used 100,000)
GROK_WD = 1.0                                    # <- edit me: weight decay (the lesson compares 1 and 0)
GROK_SEED = 0                                    # <- edit me


def short_grokking_run(steps, weight_decay, seed, every=100):
    torch.manual_seed(seed)
    p = 31
    pairs, labels, train, val = nn3.modular_split(p)
    model = nn3.ModularMLP(p)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=weight_decay, betas=(0.9, 0.98))
    history = []
    for step in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(pairs[train]), labels[train])
        loss.backward()
        opt.step()
        if step == 1 or step % every == 0:
            with torch.no_grad():
                logits = model(pairs)
                history.append({"step": step,
                                "train_accuracy": float(logits[train].argmax(-1).eq(labels[train]).float().mean()),
                                "validation_accuracy": float(logits[val].argmax(-1).eq(labels[val]).float().mean()),
                                "norm": float(sum(v.square().sum() for v in model.parameters()).sqrt())})
    return history, len(train), len(val)


t0 = time.perf_counter()
grok, n_train_pairs, n_val_pairs = short_grokking_run(GROK_STEPS, GROK_WD, GROK_SEED)
print("path: the lesson's model and split, a short run on the CPU")
print("pairs:", 31 * 31, "= train", n_train_pairs, "+ validation", n_val_pairs)
for row in grok:
    if row["step"] in (1, 100, 500, 1000, 2000, GROK_STEPS):
        print(f"  step {row['step']:>5}: train {row['train_accuracy']:.4f}  validation {row['validation_accuracy']:.4f}"
              f"  weight norm {row['norm']:.2f}")
first_train = next((r["step"] for r in grok if r["train_accuracy"] == 1), None)
print("first checkpoint with training accuracy 1:", first_train)
print("best validation accuracy in this short run:", round(max(r["validation_accuracy"] for r in grok), 4),
      " chance:", round(1 / 31, 4))

# %% [markdown]
# **What to notice.** Training accuracy is perfect within the first hundred or so updates, and validation accuracy
# is at or *below* chance. The model has memorized a table of the pairs it saw. Nothing in this short run tells you
# whether the rule will ever be learned; that is why the lesson kept training.
#
# ### 5c. The recorded long runs (read from `runs/nn/nn3/`, not rerun)
#
# The lesson's three long runs were made on the Spark's GPU. Their receipts are in the repository. The cell reads
# them and plots their accuracy curves. If the receipts are missing on your machine, the cell says so and plots only
# the short run above.
#
# **Predict first:** with weight decay 1, at about which update does validation accuracy first reach 0.95? What
# happens with weight decay 0?

# %%
recorded = []
for folder in sorted((ROOT / "runs/nn/nn3").glob("*_grokking")):
    receipt = folder / "result.json"
    if receipt.exists():
        result = json.loads(receipt.read_text())["result"]
        recorded.append(result)

if recorded:
    print("path: recorded receipts of the lesson's Spark runs (read only)")
    print(f"{'decay':>5} {'updates':>8} {'first train = 1':>16} {'first val >= .95':>17} {'final val':>10}")
    for r in recorded:
        print(f"{r['weight_decay']:>5g} {r['history'][-1]['step']:>8} {str(r['first_train_100']):>16}"
              f" {str(r['first_validation_95']):>17} {r['history'][-1]['validation_accuracy']:>10.6f}")
else:
    print("path: no recorded receipts found under runs/nn/nn3; showing the short CPU run only")

panels = [("this notebook: short CPU run, decay %g" % GROK_WD, grok)]
panels += [(f"recorded on the Spark: decay {r['weight_decay']:g}", r["history"]) for r in recorded
           if r["history"][-1]["step"] >= 100000]
fig, axs = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.3), squeeze=False)
for ax, (title, history) in zip(axs[0], panels):
    steps = [r["step"] for r in history]
    ax.plot(steps, [r["train_accuracy"] for r in history], label="train")
    ax.plot(steps, [r["validation_accuracy"] for r in history], label="validation")
    ax.set_xscale("log"); ax.set_xlabel("AdamW update (log scale)"); ax.set_ylabel("accuracy")
    ax.set_title(title, fontsize=9); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** On the recorded decay-1 run the two curves separate by more than two orders of magnitude of
# updates: training accuracy is 1 at the first measured checkpoint, validation accuracy crosses 0.95 tens of
# thousands of updates later. The recorded decay-0 run never leaves the floor. That is one seed and one recipe; it
# shows the delay *can* happen, not that it always does.

# %% [markdown]
# ## 6. Implicit regularization: the optimizer chooses among perfect fits
#
# One equation, two unknowns: `w1 + w2 = 2`. Infinitely many weight pairs fit it exactly. Gradient descent on the
# squared error moves only along the direction `(1, 1)` (the row of the data), so where it ends depends on where it
# starts.
#
# **Say it aloud:** "`w = w - lr * x * (x · w - y)`: the step is a multiple of `x`, so the part of `w` that is
# perpendicular to `x` never changes."
#
# **Predict first:** start at `(0, 0)`: where does it stop? Start at `(2, 0)`, which already fits: does it move?

# %%
STARTS = [(0.0, 0.0), (2.0, 0.0), (-1.0, 1.5)]   # <- edit me: starting points
GD_LR, GD_STEPS = 0.1, 100                       # <- edit me
x_row, y_target = (1.0, 1.0), 2.0

paths = []
for start in STARTS:
    w1, w2 = start
    path = [(w1, w2)]
    for _ in range(GD_STEPS):
        residual = x_row[0] * w1 + x_row[1] * w2 - y_target        # prediction minus target
        w1, w2 = w1 - GD_LR * x_row[0] * residual, w2 - GD_LR * x_row[1] * residual
        path.append((w1, w2))
    paths.append(path)
    print(f"start {start} -> end ({w1:.6f}, {w2:.6f});  w1 + w2 = {w1 + w2:.6f};  w1 - w2 = {w1 - w2:.6f}"
          f" (started at {start[0] - start[1]:.6f});  norm {math.hypot(w1, w2):.4f}")
print("nn3.demos('implicit'):", nn3.demos("implicit"))

fig, ax = plt.subplots(figsize=(4.8, 4.2))
u = np.linspace(-1.5, 3.0, 50)
ax.plot(u, 2 - u, color="gray", label="all perfect fits: w1 + w2 = 2")
for start, path in zip(STARTS, paths):
    xs, ys = zip(*path)
    ax.plot(xs, ys, "-", lw=1); ax.scatter(xs[0], ys[0], marker="o", s=40); ax.scatter(xs[-1], ys[-1], marker="*", s=120)
ax.scatter(1, 1, facecolors="none", edgecolors="k", s=260, label="smallest-norm fit (1, 1)")
ax.set_xlabel("w1"); ax.set_ylabel("w2"); ax.set_aspect("equal"); ax.legend(fontsize=8)
ax.set_title("circle = start, star = end", fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Every end point is on the line of perfect fits, and `w1 - w2` never changes from its starting
# value. From the origin, gradient descent lands on the fit with the smallest norm. Nobody wrote "prefer a small
# norm" into the loss; the starting point and the update rule decided it.

# %% [markdown]
# ## 7. Scaling: a power law above a floor
#
# The lesson stipulates a loss `1 + 2 * N^(-0.5)`: a floor of 1 that no size removes, plus an excess that shrinks as
# the size `N` grows.
#
# **Say it aloud:** "`N ** -0.5` is one over the square root of N."
#
# **Predict first:** going from `N = 1` to `N = 4`, by what factor does the *excess* shrink? And the *total* loss?

# %%
FLOOR, COEFFICIENT, EXPONENT = 1.0, 2.0, 0.5     # <- edit me
SIZES = [1, 4, 16]                               # <- edit me

losses = [FLOOR + COEFFICIENT * size ** (-EXPONENT) for size in SIZES]
for size, loss in zip(SIZES, losses):
    print(f"N = {size:>3}: loss = {FLOOR} + {COEFFICIENT} * {size}^(-{EXPONENT}) = {loss:.4f}   excess {loss - FLOOR:.4f}")
print("excess ratio (second / first):", (losses[1] - FLOOR) / (losses[0] - FLOOR))
print("total ratio  (second / first):", round(losses[1] / losses[0], 4))
print("nn3.demos('scaling'):", nn3.demos("scaling"))

# %% [markdown]
# **What to notice.** Only the excess follows the power law. If you plot the *total* loss on log axes the line bends
# as it nears the floor, and a straight-line fit through it would give the wrong exponent.

# %% [markdown]
# ## 8. Calibration: does 90 % confident mean right 90 % of the time?
#
# For each example take the model's **confidence** (its largest probability) and whether it was **correct**. Put
# examples into bins by confidence. In each bin compare mean confidence with accuracy. **ECE** is the average
# absolute difference, weighted by bin size.
#
# **Say it aloud:** "ECE is the sum over bins of, the bin's share of the examples, times the absolute value of
# accuracy minus confidence."
#
# **Predict first:** confidences 0.9, 0.9, 0.6, 0.6 with correctness 1, 0, 1, 1. With **one** bin the ECE is? With
# **two** bins (up to 0.5, above 0.5)? With **ten** bins?

# %%
confidences = [0.9, 0.9, 0.6, 0.6]               # <- edit me: the probability given to class 0
targets_cal = [0, 1, 0, 0]                       # <- edit me: the true class (0 means the model was right)


def ece_by_hand(confidences, correct, bins):
    total, rows = 0.0, []
    for i in range(bins):
        low, high = i / bins, (i + 1) / bins
        members = [k for k, c in enumerate(confidences) if low < c <= high or (i == 0 and c == 0)]
        if members:
            acc = sum(correct[k] for k in members) / len(members)
            conf = sum(confidences[k] for k in members) / len(members)
            total += len(members) / len(confidences) * abs(acc - conf)
            rows.append((f"({low:.1f}, {high:.1f}]", len(members), round(conf, 4), round(acc, 4)))
    return total, rows


correct = [1 if t == 0 else 0 for t in targets_cal]
prob = torch.tensor([[c, 1 - c] for c in confidences], dtype=torch.float64)
target = torch.tensor(targets_cal)
for bins in [1, 2, 10]:
    by_hand, rows = ece_by_hand(confidences, correct, bins)
    from_lesson, _ = nn3.ece(prob, target, bins)
    print(f"bins = {bins:>2}: by hand {by_hand:.4f}   nn3.ece {from_lesson:.4f}   bins (range, count, confidence, accuracy): {rows}")

one_hot = [[1 - t, t] for t in targets_cal]
brier = sum(sum((p - o) ** 2 for p, o in zip([c, 1 - c], oh)) for c, oh in zip(confidences, one_hot)) / len(confidences)
print("Brier score by hand:", round(brier, 6))
print("nn3.demos('calibration'):", nn3.demos("calibration"))

# %% [markdown]
# **What to notice.** With one or two bins all four examples share a bin, mean confidence and accuracy are equal,
# and the ECE is 0. Ten bins separate the 0.9 group (right half the time: overconfident) from the 0.6 group (always
# right: underconfident), and the ECE is far from 0. The same predictions, a different number of bins, a different
# ECE. The Brier score does not depend on bins at all. Always state the binning with the number.

# %% [markdown]
# ### 8b. Temperature scaling changes confidence, not the answer
#
# Dividing the logits by a temperature `T` before the softmax keeps their order (so the predicted class stays) and
# changes how peaked the probabilities are.
#
# **Say it aloud:** "softmax of logits over T: T above one flattens, T below one sharpens."
#
# **Predict first:** logits `[2, 1, 0]`. Is the top probability at `T = 2` higher or lower than at `T = 1`?

# %%
logits_demo = [2.0, 1.0, 0.0]                    # <- edit me
TEMPERATURES = [0.5, 1.0, 2.0, 5.0]              # <- edit me

fig, ax = plt.subplots(figsize=(6, 3))
for i, T in enumerate(TEMPERATURES):
    scaled = [z / T for z in logits_demo]
    exps = [math.exp(z) for z in scaled]
    probs = [e / sum(exps) for e in exps]
    check = F.softmax(torch.tensor(logits_demo, dtype=torch.float64) / T, dim=-1).tolist()
    print(f"T = {T:>3}: logits/T = {[round(z, 3) for z in scaled]}  probabilities {[round(q, 4) for q in probs]}"
          f"  argmax {probs.index(max(probs))}  PyTorch agrees: {all(abs(u - v) < 1e-12 for u, v in zip(probs, check))}")
    ax.bar([k + 0.2 * i for k in range(len(probs))], probs, width=0.2, label=f"T = {T}")
ax.set_xticks([k + 0.3 for k in range(len(logits_demo))]); ax.set_xticklabels([f"class {k}" for k in range(len(logits_demo))])
ax.set_ylabel("probability"); ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The argmax is the same at every temperature, so accuracy cannot change. Only the confidence
# moves. That is why temperature may be fitted on validation data to repair calibration without touching accuracy.

# %% [markdown]
# ## 9. Adversarial examples: the fast gradient sign method
#
# **FGSM** moves every input coordinate by the same small amount `epsilon`, in the direction that increases the
# loss: `delta = epsilon * sign(gradient)`. To first order the loss rises by `gradient · delta`.
#
# **Say it aloud:** "delta is epsilon times the sign of the gradient; the loss rises by about epsilon times the sum
# of the absolute gradient entries."
#
# **Predict first:** gradient `(2, -3)`, `epsilon = 0.1`. What is `delta`? By how much does the loss rise, to first
# order?

# %%
gradient = [2.0, -3.0]                           # <- edit me: d loss / d input
epsilon = 0.1                                    # <- edit me


def sign(v):
    return (v > 0) - (v < 0)


delta_fgsm = [epsilon * sign(g) for g in gradient]
print("delta = epsilon * sign(gradient) =", delta_fgsm)
print("first-order loss increase = gradient . delta =", sum(g * d for g, d in zip(gradient, delta_fgsm)),
      " = epsilon * sum|g| =", epsilon * sum(abs(g) for g in gradient))
print("largest coordinate change (the L-infinity norm):", max(abs(d) for d in delta_fgsm))
print("nn3.demos('robustness'):", nn3.demos("robustness"))

# %% [markdown]
# **What to notice.** Every coordinate moves by exactly `epsilon`, and the increases add up across coordinates. With
# 784 pixels, a change too small to see in any one pixel can add up to a large change in the loss.
#
# ### 9b. `nn3.fgsm` on a model small enough to draw
#
# A linear classifier with two inputs and two classes. `nn3.fgsm(model, x, y, epsilon)` computes the gradient of
# the cross-entropy with respect to the input with autograd, takes its sign, steps, and clips to the range 0 to 1
# (pixel range).
#
# **Predict first:** the point starts on the class-0 side. Which way must it move to raise the loss: toward the
# decision boundary, or away from it?

# %%
FGSM_EPS = 0.2                                   # <- edit me (the lesson's MNIST lab uses 0.2)
POINT = [0.25, 0.6]                              # <- edit me: an input with coordinates between 0 and 1

toy = torch.nn.Linear(2, 2)
with torch.no_grad():
    toy.weight.copy_(torch.tensor([[-4.0, 2.0], [4.0, -2.0]]))      # class 1 wins when 8*x1 - 4*x2 > 0
    toy.bias.zero_()
x_clean = torch.tensor([POINT])
y_true = torch.tensor([0])
x_adv = nn3.fgsm(toy, x_clean, y_true, FGSM_EPS)

leaf = x_clean.clone().requires_grad_(True)
grad_input, = torch.autograd.grad(F.cross_entropy(toy(leaf), y_true), leaf)
print("gradient of the loss w.r.t. the input:", [round(v, 4) for v in grad_input[0].tolist()])
print("its sign:", grad_input[0].sign().tolist())
with torch.no_grad():                            # only reading values from here on, no gradients needed
    loss_clean = float(F.cross_entropy(toy(x_clean), y_true))
    loss_adv = float(F.cross_entropy(toy(x_adv), y_true))
    class_clean, class_adv = int(toy(x_clean).argmax()), int(toy(x_adv).argmax())
print("clean point      :", [round(v, 4) for v in x_clean[0].tolist()], "-> predicted class", class_clean,
      " loss", round(loss_clean, 4))
print("adversarial point:", [round(v, 4) for v in x_adv[0].tolist()], "-> predicted class", class_adv,
      " loss", round(loss_adv, 4))

fig, ax = plt.subplots(figsize=(4.4, 4))
line = np.linspace(0, 0.5, 20)
ax.plot(line, 2 * line, color="gray", label="decision boundary")
ax.fill_between(line, 2 * line, 1, alpha=0.12, color="tab:blue"); ax.fill_between([0, 0.5, 1], [0, 1, 1], 0, alpha=0.12, color="tab:orange")
ax.text(0.08, 0.85, "class 0", color="tab:blue"); ax.text(0.7, 0.2, "class 1", color="tab:orange")
ax.scatter(*x_clean[0].tolist(), color="tab:blue", zorder=3, label="clean")
ax.scatter(*x_adv[0].tolist(), color="tab:red", marker="x", s=80, zorder=3, label="after FGSM")
ax.annotate("", x_adv[0].tolist(), x_clean[0].tolist(), arrowprops=dict(arrowstyle="->"))
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_aspect("equal"); ax.legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The step goes straight toward the other class, by `epsilon` in each coordinate, and the
# prediction flips. The model did not change; only the input did.

# %% [markdown]
# ## 10. Saliency: a gradient is a local answer
#
# For the score `z = x1² + 2·x2` at the point `(2, 3)`, the **saliency** is the gradient of the score with respect
# to the input. **Gradient × input** multiplies each gradient entry by its input.
#
# **Say it aloud:** "the derivative of x one squared is two x one; the derivative of two x two is two."
#
# **Predict first:** the score, the two gradient entries, and gradient × input.

# %%
x1, x2 = 2.0, 3.0                                # <- edit me

score = x1 ** 2 + 2 * x2
saliency = [2 * x1, 2.0]
print("score:", score)
print("saliency (by the derivative rules):", saliency)
print("gradient x input:", [saliency[0] * x1, saliency[1] * x2], " sum:", saliency[0] * x1 + saliency[1] * x2)

xt = torch.tensor([x1, x2], dtype=torch.float64, requires_grad=True)
auto, = torch.autograd.grad(xt[0] ** 2 + 2 * xt[1], xt)
print("autograd agrees:", auto.tolist() == saliency)
print("nn3.demos('interpretability'):", nn3.demos("interpretability"))

# %% [markdown]
# **What to notice.** Gradient × input sums to 14, and the score is 10. The attributions do not add up to the score
# because the function is not linear. A saliency map says how the score would change for a *small* change of each
# input at *this* point, and nothing more.

# %% [markdown]
# ## 11–12. A joint probability, and an autoencoder with a one-number code
#
# **Generative model**: a model of the data itself. The simplest way to build one is a chain: the probability of two
# tokens is the probability of the first times the probability of the second given the first.
#
# An **autoencoder** squeezes an input through a small **code** and reconstructs it. With a linear encoder along a
# unit direction `u`, the code is the dot product `x · u` and the reconstruction is `code * u`.
#
# **Say it aloud:** "the code is x dot u; the reconstruction is the code times u."
#
# **Predict first:** `0.6 * 0.25`? For `x = (2, 2)` and `u = (1, 1)/√2`: the code, and the reconstruction error?

# %%
p_first, p_second_given_first = 0.6, 0.25        # <- edit me
x_vec = [2.0, 2.0]                               # <- edit me: try [2.0, 0.0]
direction = [1.0, 1.0]                           # <- edit me

joint = p_first * p_second_given_first
print("joint probability:", joint, "  negative log:", round(-math.log(joint), 6))
print("nn3.demos('taxonomy'):", nn3.demos("taxonomy"))

length = math.sqrt(sum(d * d for d in direction))
u_vec = [d / length for d in direction]          # unit direction
code = sum(a * b for a, b in zip(x_vec, u_vec))
reconstruction = [code * b for b in u_vec]
squared_error = sum((a - r) ** 2 for a, r in zip(x_vec, reconstruction))
print("\nunit direction u:", [round(v, 6) for v in u_vec])
print("code = x . u =", round(code, 6))
print("reconstruction = code * u =", [round(v, 6) for v in reconstruction])
print("squared error:", round(squared_error, 12))
print("nn3.demos('autoencoder'):", nn3.demos("autoencoder"))

# %% [markdown]
# **What to notice.** The input `(2, 2)` lies exactly along `u`, so one number is enough and the error is 0 (up to
# rounding). Change `x_vec` to `[2.0, 0.0]`: half of it is perpendicular to `u`, and that half is lost. The
# bottleneck keeps only what the code direction can carry.

# %% [markdown]
# ## 13. Variational autoencoder: the KL term and the reparameterization
#
# A VAE's encoder outputs, for each latent coordinate, a mean `mu` and a log variance `logvar`. Two formulas matter:
#
# - the **KL divergence** from that Gaussian to the standard normal, per coordinate
#   `0.5 * (mu² + exp(logvar) - 1 - logvar)`, summed over coordinates;
# - the **reparameterized sample** `z = mu + exp(0.5 * logvar) * eps`, with `eps` drawn from a standard normal.
#   `exp(0.5 * logvar)` is the standard deviation.
#
# **Say it aloud:** "z equals mu plus sigma times epsilon; the randomness is in epsilon, so the gradient can flow
# through mu and sigma."
#
# **Predict first:** `mu = (1, 0)`, variances `(4, 1)`, `eps = (0.5, -1)`. What is `z`? Which coordinate adds
# nothing to the KL?

# %%
mu = [1.0, 0.0]                                  # <- edit me
variances = [4.0, 1.0]                           # <- edit me (must be positive)
eps_latent = [0.5, -1.0]                         # <- edit me
RECONSTRUCTION_LOG_LIKELIHOOD = -3.0             # <- edit me

logvar = [math.log(v) for v in variances]
kl_terms = [0.5 * (m * m + math.exp(lv) - 1 - lv) for m, lv in zip(mu, logvar)]
z_sample = [m + math.exp(0.5 * lv) * e for m, lv, e in zip(mu, logvar, eps_latent)]
print("log variances:", [round(v, 6) for v in logvar])
print("KL per coordinate:", [round(v, 6) for v in kl_terms], " sum:", round(sum(kl_terms), 6))
print("sample z = mu + sigma * eps:", z_sample)
print("ELBO = reconstruction log-likelihood - KL =", round(RECONSTRUCTION_LOG_LIKELIHOOD - sum(kl_terms), 6))

mu_t = torch.tensor([mu], dtype=torch.float64)
lv_t = torch.tensor([logvar], dtype=torch.float64)
print("nn3.gaussian_kl   :", round(float(nn3.gaussian_kl(mu_t, lv_t)), 6))
print("nn3.reparameterize:", nn3.reparameterize(mu_t, lv_t, torch.tensor([eps_latent], dtype=torch.float64)).tolist())
print("nn3.demos('vae'):", nn3.demos("vae"))

sigmas = np.linspace(0.2, 3, 100)
fig, ax = plt.subplots(figsize=(6, 3))
for m in [0.0, 1.0, 2.0]:
    ax.plot(sigmas, 0.5 * (m * m + sigmas ** 2 - 1 - 2 * np.log(sigmas)), label=f"mu = {m:g}")
ax.set_xlabel("standard deviation sigma"); ax.set_ylabel("KL to N(0, 1), one coordinate (nats)")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** A coordinate with mean 0 and variance 1 *is* the standard normal, so its KL is 0. The KL grows
# when the mean moves away from 0 and when the standard deviation moves away from 1 in either direction. The ELBO
# trades reconstruction against this cost.

# %% [markdown]
# ## 14. GAN: the best possible discriminator
#
# Real data puts probability `p` on each outcome and the generator puts `q`. The discriminator that is right as
# often as possible says "real" with probability `p / (p + q)` on each outcome.
#
# **Say it aloud:** "D star of x equals p of x over p of x plus q of x."
#
# **Predict first:** `p = (0.75, 0.25)`, `q = (0.25, 0.75)`. What does the best discriminator say on each outcome?
# What would it say if `q` were equal to `p`?

# %%
p_real = [0.75, 0.25]                            # <- edit me
q_fake = [0.25, 0.75]                            # <- edit me: set equal to p_real

d_star = [p / (p + q) for p, q in zip(p_real, q_fake)]
value = sum(p * math.log(d) + q * math.log(1 - d) for p, q, d in zip(p_real, q_fake, d_star))
print("optimal discriminator:", d_star)
print("value = sum p log D + q log(1 - D) =", round(value, 6))
print("value when q = p: -log 4 =", round(-math.log(4), 6))
print("nn3.demos('gan'):", nn3.demos("gan"))

# %% [markdown]
# **What to notice.** Where real data is three times as likely as generated data the discriminator says 0.75. If the
# generator matches the data exactly, the best discriminator can only say one half everywhere, and the value falls
# to its minimum `-log 4`. The gap above `-log 4` is what the generator is trained to remove.

# %% [markdown]
# ## 15. Diffusion: add noise in one step, learn to predict it
#
# The forward process mixes a data point with Gaussian noise. After enough small steps, the point at step `t` can be
# written in one line: `x_t = sqrt(alpha_bar) * x + sqrt(1 - alpha_bar) * eps`. `alpha_bar` (between 0 and 1) is
# how much of the signal's variance survives.
#
# **Say it aloud:** "x t equals root alpha bar times x, plus root one minus alpha bar times epsilon."
#
# **Predict first:** `x = 2`, `eps = -1`, `alpha_bar = 0.64`. What is `x_t`?

# %%
x0, eps_noise, alpha_bar = 2.0, -1.0, 0.64       # <- edit me

signal_scale, noise_scale = math.sqrt(alpha_bar), math.sqrt(1 - alpha_bar)
x_t = signal_scale * x0 + noise_scale * eps_noise
print(f"sqrt(alpha_bar) = {signal_scale:.4f}   sqrt(1 - alpha_bar) = {noise_scale:.4f}")
print(f"x_t = {signal_scale:.4f} * {x0} + {noise_scale:.4f} * {eps_noise} = {x_t:.6f}")
print("squares of the two scales add to", round(signal_scale ** 2 + noise_scale ** 2, 12))
d64 = torch.float64
print("nn3.q_sample:", float(nn3.q_sample(torch.tensor(x0, dtype=d64), torch.tensor(eps_noise, dtype=d64),
                                           torch.tensor(alpha_bar, dtype=d64))))
print("posterior variance at t = 2 with betas (0.1, 0.2): 0.2 * (1 - 0.9) / (1 - 0.9 * 0.8) =",
      0.2 * (1 - 0.9) / (1 - 0.9 * 0.8))
print("nn3.demos('diffusion'):", nn3.demos("diffusion"))

# %% [markdown]
# **What to notice.** The two scales are chosen so that their squares add to 1: if the data has variance 1, so does
# every noisy version. At `alpha_bar` near 0 almost nothing of `x` is left.
#
# ### 15b. Train the lesson's denoiser on eight points of a ring (small CPU stand-in)
#
# The lesson's lab trains `nn3.Denoiser` for 20,000 steps on the Spark. Here the **same model, noise schedule, loss
# and sampler** run for a few thousand steps on the CPU. The data are points scattered around eight centres on a
# circle of radius 2. Training: pick a data point, a random step `t` and a noise `eps`; make `x_t` with
# `nn3.q_sample`; ask the network to output `eps`; the loss is the mean squared error. Sampling: start from pure
# noise and undo one step at a time, 100 times.
#
# **Say it aloud:** "the network sees the noisy point and the step number, and predicts the noise that was added."
#
# **Predict first:** a network that always predicts 0 has a noise-prediction error of about 1 (the variance of
# `eps`). Will a trained one be nearer 0.9, 0.35 or 0.01? Why can it not reach 0?

# %%
DIFF_STEPS = 6000                                # <- edit me: training steps (the lesson's final run used 20,000)
DIFF_SEED = 0                                    # <- edit me
N_SAMPLES = 2000

torch.manual_seed(DIFF_SEED)
T_DIFF = 100
beta = torch.linspace(0.0001, 0.1, T_DIFF)       # the lesson's schedule
alpha = 1 - beta
ab = alpha.cumprod(0)                            # alpha_bar at every step
angles = torch.arange(8) * 2 * math.pi / 8
centers = 2 * torch.stack([angles.cos(), angles.sin()], -1)


def draw(count):
    return centers[torch.randint(8, (count,))] + 0.12 * torch.randn(count, 2)


denoiser = nn3.Denoiser()
optimizer = torch.optim.Adam(denoiser.parameters(), lr=0.001)
loss_history = []
t0 = time.perf_counter()
for step in range(1, DIFF_STEPS + 1):
    batch = draw(256)
    t = torch.randint(T_DIFF, (256,))
    eps_batch = torch.randn_like(batch)
    noisy = nn3.q_sample(batch, eps_batch, ab[t, None])
    optimizer.zero_grad(set_to_none=True)
    loss = F.mse_loss(denoiser(noisy, t), eps_batch)
    loss.backward()
    optimizer.step()
    loss_history.append(float(loss.detach()))

with torch.no_grad():
    z = torch.randn(N_SAMPLES, 2)
    for t in reversed(range(T_DIFF)):
        predicted = denoiser(z, torch.full((len(z),), t))
        mean = (z - beta[t] / (1 - ab[t]).sqrt() * predicted) / alpha[t].sqrt()
        if t > 0:
            posterior_variance = beta[t] * (1 - ab[t - 1]) / (1 - ab[t])
            z = mean + posterior_variance.sqrt() * torch.randn_like(z)
        else:
            z = mean
    reference = draw(N_SAMPLES)
    forward_end = nn3.q_sample(reference, torch.randn_like(reference), ab[-1])
    distances = torch.cdist(z, centers).min(-1).values
    counts = torch.bincount(torch.cdist(z, centers).argmin(-1), minlength=8)

print("path: the lesson's Denoiser, schedule and sampler; a short run on the CPU")
print("alpha_bar at the last step:", round(float(ab[-1]), 6), "(how much signal variance is left)")
print("noise-prediction loss, mean of the first 100 steps:", round(float(np.mean(loss_history[:100])), 4))
print("noise-prediction loss, mean of the last 500 steps :", round(float(np.mean(loss_history[-500:])), 4))
print("samples nearest each of the 8 centres:", counts.tolist())
print("mean distance of a sample to its nearest centre:", round(float(distances.mean()), 4))
print("fraction of samples within 0.35 of a centre    :", round(float((distances < 0.35).float().mean()), 4))

fig, axs = plt.subplots(1, 4, figsize=(14, 3.4))
smooth = np.convolve(loss_history, np.ones(100) / 100, mode="valid")
axs[0].plot(smooth); axs[0].set_xlabel("training step"); axs[0].set_ylabel("noise MSE (mean of 100 steps)")
axs[0].set_title("training loss", fontsize=9)
for ax, points, title in zip(axs[1:], [reference, forward_end, z],
                             ["data", f"forward process, t = {T_DIFF}", "reverse process: generated samples"]):
    ax.scatter(points[:, 0], points[:, 1], s=2, alpha=0.3)
    ax.set(xlim=(-4, 4), ylim=(-4, 4), aspect="equal"); ax.set_title(title, fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The loss falls quickly and then flattens well above 0: at large `t` the noisy point is almost
# pure noise, and at small `t` the added noise is almost invisible, so part of `eps` cannot be recovered whatever
# the network. The samples land on the ring of radius 2 and are densest at the eight centres, but in a run this short
# many still lie on the arcs between centres; the lesson's recorded
# 20,000-step run places a larger share close to a centre (its numbers are in the lesson's §15). Compare the
# "within 0.35" line here with that table, and note that this is a shorter run with a different seed.

# %% [markdown]
# ## 16–17. A flow and an energy model, each in three lines
#
# **Flow.** `x = 2z + 1` with `z` standard normal. To score `x = 3`: invert (`z = (x - 1) / 2`), take the base
# log-density at that `z`, and subtract `log 2` because stretching by 2 spreads the same probability over twice the
# length.
#
# **Energy model.** Each state has an energy; the unnormalized weight is `exp(-energy)`; divide by the sum of the
# weights (the **partition function**) to get probabilities.
#
# **Say it aloud:** "log p of x equals log p of z minus the log of the stretch factor"; "probability equals e to
# the minus energy, over the sum of those."
#
# **Predict first:** energies `0` and `log 3`. What are the two weights, their sum, and the two probabilities?

# %%
SCALE, SHIFT, X_VALUE = 2.0, 1.0, 3.0            # <- edit me
energies = [0.0, math.log(3)]                    # <- edit me

z_value = (X_VALUE - SHIFT) / SCALE
log_base = -0.5 * z_value ** 2 - 0.5 * math.log(2 * math.pi)
print("z =", z_value, "  log N(z; 0, 1) =", round(log_base, 6), "  log|stretch| =", round(math.log(SCALE), 6))
print("log density of x =", round(log_base - math.log(SCALE), 6))
print("nn3.demos('flows'):", nn3.demos("flows"))

unnormalized = [math.exp(-e) for e in energies]
partition = sum(unnormalized)
print("\nunnormalized weights:", [round(v, 6) for v in unnormalized], "  partition function:", round(partition, 6))
print("probabilities:", [round(v / partition, 6) for v in unnormalized])
print("nn3.demos('energy'):", nn3.demos("energy"))

# %% [markdown]
# **What to notice.** Both models need a normalizer. The flow gets it for free from the stretch factor (a
# determinant in more dimensions). The energy model needs a sum over *all* states, which is easy with two states and
# impossible to enumerate for images; that is the difficulty §17 of the lesson is about.

# %% [markdown]
# ## 18. Evaluating samples: a one-dimensional Fréchet distance
#
# FID compares two Gaussians fitted to features of real and generated samples. In one dimension it is
# `(m1 - m2)² + v1 + v2 - 2 * sqrt(v1 * v2)`.
#
# **Say it aloud:** "squared difference of the means, plus the two variances, minus twice the root of their
# product."
#
# **Predict first:** means 0 and 1, variances 1 and 4. Then: same means and same variances.

# %%
mean_real, var_real = 0.0, 1.0                   # <- edit me
mean_fake, var_fake = 1.0, 4.0                   # <- edit me


def fid_1d(m1, v1, m2, v2):
    return (m1 - m2) ** 2 + v1 + v2 - 2 * math.sqrt(v1 * v2)


print("FID:", fid_1d(mean_real, var_real, mean_fake, var_fake),
      " = (difference of means)^2", (mean_real - mean_fake) ** 2,
      "+ (difference of standard deviations)^2", round((math.sqrt(var_real) - math.sqrt(var_fake)) ** 2, 12))
print("same moments:", fid_1d(mean_real, var_real, mean_real, var_real))
print("nn3.demos('evaluation'):", nn3.demos("evaluation"))

# %% [markdown]
# **What to notice.** The distance sees only means and variances. Two very different distributions with the same
# two moments score 0, so a low FID is evidence about two summary numbers, not proof that samples look real.

# %% [markdown]
# ## 19. Language models: multiply the factors, average the logs
#
# An autoregressive model gives each token a probability given the tokens before it. The probability of the whole
# sequence is the product. The **mean negative log-likelihood** is the average of `-log p` over tokens, and
# **perplexity** is `exp` of that mean.
#
# **Say it aloud:** "perplexity is e to the mean negative log probability; it is the number of equally likely
# choices that would give the same loss."
#
# **Predict first:** factors 0.5, 0.25, 0.8. The product? Is the perplexity nearer 1, 2 or 4?

# %%
factors = [0.5, 0.25, 0.8]                       # <- edit me: p(token | earlier tokens), one per token

product = math.prod(factors)
nlls = [-math.log(p) for p in factors]
mean_nll = sum(nlls) / len(nlls)
print("sequence probability:", round(product, 10))
print("-log of each factor :", [round(v, 6) for v in nlls])
print("mean NLL (nats)     :", round(mean_nll, 6))
print("perplexity = exp(mean NLL):", round(math.exp(mean_nll), 6),
      " = (1 / product)^(1/n):", round((1 / product) ** (1 / len(factors)), 6))
print("nn3.demos('language'):", nn3.demos("language"))

fig, ax = plt.subplots(figsize=(6, 2.8))
ax.bar([f"token {i + 1}" for i in range(len(factors))] + ["whole\nsequence"], factors + [product],
       color=["tab:blue"] * len(factors) + ["tab:red"])
ax.set_ylabel("probability"); ax.set_title("the joint is the product of the conditional factors", fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The product shrinks with every token, which is why we work with logs: the mean NLL does not
# depend on the length. Perplexity is the geometric mean of `1 / p`. During training the model is always given the
# *true* earlier tokens (**teacher forcing**); when it generates, it is given its own.

# %% [markdown]
# ## Try it
#
# Five exercises. For each: change the value, write your prediction, rerun, then read the answer cell that follows.
#
# 1. **Hoeffding.** You want a radius of 0.01 at `delta = 0.05`. Predict the number of test examples needed, then
#    compute it.
# 2. **Batch means.** Keep means `(1, 2, 4)`. Find batch sizes for which the average of batch means is exactly
#    right. What is the rule?
# 3. **ECE and bins.** Keep the four confidences of §8. Compute the ECE for every number of bins from 1 to 12.
#    Predict: does it only ever grow with more bins?
# 4. **Grokking control.** Rerun the short run with weight decay 0. Predict the weight norm at the end compared
#    with decay 1.
# 5. **Diffusion.** Compute `alpha_bar` at step 10, 50 and 100 of the lesson's schedule, and the signal-to-noise
#    ratio `alpha_bar / (1 - alpha_bar)` at each.

# %% [markdown]
# **Answer 1.** Solve `epsilon = sqrt(log(2/delta) / (2n))` for `n`: `n = log(2/delta) / (2 * epsilon²)`. The
# radius falls with the square root of `n`, so a radius about four times smaller than the one at `n = 1000` needs
# about sixteen times the examples.

# %%
target_radius, delta_1 = 0.01, 0.05
n_needed = math.ceil(math.log(2 / delta_1) / (2 * target_radius ** 2))
print("n needed:", n_needed, " -> radius", round(hoeffding_radius(n_needed, delta_1), 6))
print("radius at n = 1000:", round(hoeffding_radius(1000, delta_1), 6),
      " ratio of radii:", round(hoeffding_radius(1000, delta_1) / target_radius, 3),
      " ratio of n:", round(n_needed / 1000, 2))

# %% [markdown]
# **Answer 2.** The two agree when every batch has the same number of rows: then each weight `size / total` equals
# `1 / (number of batches)`.

# %%
for trial_sizes in [(3, 3, 1), (3, 3, 3), (1, 1, 1), (5, 5, 4)]:
    row_weighted = sum(s * m for s, m in zip(trial_sizes, means)) / sum(trial_sizes)
    plain = sum(means) / len(means)
    print(f"sizes {trial_sizes}: row-weighted {row_weighted:.4f}  plain {plain:.4f}  equal? {abs(row_weighted - plain) < 1e-12}")

# %% [markdown]
# **Answer 3.** For these four predictions the ECE takes only two values. It is 0 whenever 0.6 and 0.9 share a
# bin, and it jumps to its other value as soon as an edge falls between them; after that, finer bins change nothing
# because each group already sits alone. What matters is where the edges fall relative to the confidences, not how
# many bins there are.

# %%
values = []
for bins in range(1, 13):
    by_hand, rows = ece_by_hand([0.9, 0.9, 0.6, 0.6], [1, 0, 1, 1], bins)
    lesson_value, _ = nn3.ece(torch.tensor([[.9, .1], [.9, .1], [.6, .4], [.6, .4]], dtype=torch.float64),
                              torch.tensor([0, 1, 0, 0]), bins)
    values.append(by_hand)
    print(f"bins {bins:>2}: ECE {by_hand:.4f}  nn3.ece {lesson_value:.4f}  occupied bins: {len(rows)}")
fig, ax = plt.subplots(figsize=(6, 2.6))
ax.bar(range(1, 13), values); ax.set_xlabel("number of bins"); ax.set_ylabel("ECE")
ax.set_title("same four predictions, different binning", fontsize=9); plt.tight_layout(); plt.show()

# %% [markdown]
# **Answer 4.** Without weight decay nothing pulls the weights back, so the norm keeps growing while the model
# becomes more confident on the memorized pairs. With decay 1 the norm is held down. In a run this short neither
# setting generalizes.

# %%
for decay in [1.0, 0.0]:
    run, _, _ = short_grokking_run(2000, decay, 0)
    print(f"weight decay {decay:g}: after {run[-1]['step']} updates  train {run[-1]['train_accuracy']:.4f}"
          f"  validation {run[-1]['validation_accuracy']:.4f}  weight norm {run[-1]['norm']:.2f}")

# %% [markdown]
# **Answer 5.** `alpha_bar` at step `t` is the product of `(1 - beta)` over the first `t` steps. It falls slowly at
# first (the early betas are tiny) and then fast.

# %%
for step in [10, 50, 100]:
    by_product = math.prod(1 - float(b) for b in beta[:step])
    print(f"step {step:>3}: alpha_bar = {by_product:.6f} (cumprod: {float(ab[step - 1]):.6f})"
          f"   signal-to-noise = {by_product / (1 - by_product):.4f}")

# %% [markdown]
# ## Clean up
#
# The cell lists what `nn3` wrote into the temporary folder, deletes the folder, and prints the run time.

# %%
written = sorted(p.name for p in TMP.iterdir())
print(len(written), "fixture figures were written under $TMP, for example:", written[:3])
TMP_HANDLE.cleanup()
print("temporary folder removed:", not TMP.exists())
print(f"total run time: {time.perf_counter() - T_START:.1f} s")
