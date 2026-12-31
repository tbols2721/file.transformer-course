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
# # Notebook 21: The paper's numbers, recomputed with inputs you can change
#
# Companion to [Chapter 21: The annotated paper](../tutorial/21_the_annotated_paper.md).
# The chapter's script `code/14_paper_checks.py` recomputes every number the chapter comments on. This notebook
# does two things with it. It **runs the script once** and keeps its printed output, and it **imports the
# script's parameter-count formula** `params` and the schedule `noam_lr` from `code/transformer.py`. Then each
# section recomputes one number step by step with inputs you can edit, and shows the script's own line beside it.
#
# **What you can tinker with** (look for `# <- edit me`)
# - Table 3's parameter counts: layers `N`, `d_model`, `d_ff`, heads, `d_k`, `d_v`, vocabulary `V`
# - footnote 5's FLOP estimate: training time, number of GPUs, the GPU's speed
# - Eq. 3's learning-rate schedule: `d_model`, `warmup`; where the peak is and how high
# - §5.4's label-smoothing floor: `V` and `eps`, checked against the real loss function
# - footnote 4's variance of a dot product: `d_k`
# - §4's `n^2 d` against `n d^2`: sentence length `n` and width `d`
#
# **Run time:** about 10 seconds on a 4-thread laptop CPU; most of it is the one run of the chapter's script,
# which builds the base and big models to count them. Everything stays on the CPU: this is arithmetic.
#
# **How to read this notebook.** Each code cell has a text cell before it that says what the cell does, a
# *Say it aloud* line (the key expression in words you could speak), and a *Predict first* prompt. Write your
# prediction down before you run the cell. After the cell, *What to notice* points at the result.

# %% [markdown]
# ## 0. Set up: run the chapter's script once and keep what it prints
#
# `14_paper_checks.py` does all its work as soon as it is loaded, so we run it as a separate program with
# `subprocess.run` and capture its printed text in `SCRIPT_OUT`. The helper `script_says("some text")` prints
# every line of that output that contains the text. We use it to put the script's line beside our own number.
#
# From the same file we take one function, `params`, with `load_defs`: that helper reads the file and executes
# only the definitions we name, so the function comes from the chapter's code and nothing is copied here.
#
# *Say it aloud:* "Run the script, capture its standard output as text, split it into lines."

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")
import math
import os
import subprocess
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from nbhelpers import CODE, load_defs

from transformer import label_smoothed_loss, noam_lr

T_START = time.time()
torch.set_num_threads(4)
# %matplotlib inline

env = dict(os.environ, OMP_NUM_THREADS="4")
run = subprocess.run([sys.executable, str(CODE / "14_paper_checks.py")], capture_output=True, text=True, env=env)
SCRIPT_OUT = run.stdout.splitlines()


def script_says(text, limit=12):
    """Print the lines of the chapter script's output that contain `text`."""
    hits = [line for line in SCRIPT_OUT if text in line]
    for line in hits[:limit]:
        print("   script | " + line)
    if not hits:
        print(f"   script | (no line contains {text!r})")


pc = load_defs("14_paper_checks.py", ["params", "P100"], {})
params, P100 = pc["params"], pc["P100"]
print(f"script exit code {run.returncode}, {len(SCRIPT_OUT)} lines of output, {time.time() - T_START:.1f} s")
print("the script's section titles:")
for line in SCRIPT_OUT:
    if line[:2].rstrip(".").isdigit() or line[:3].rstrip(". ").isdigit():
        print("  ", line)

# %% [markdown]
# **What to notice.** The script has eleven numbered blocks. We take apart the ones with the most to learn:
# 1 (parameter counts), 2 (FLOPs), 5 (learning rate), 9 (label smoothing), 4 (variance) and 7 (cost of a layer).

# %% [markdown]
# ## 1. Parameter counts (Table 3)
#
# A *parameter* is one learned number. The count follows from the shapes alone. Three building blocks:
#
# - a linear layer from `n` inputs to `m` outputs: `n * m` weights + `m` biases;
# - a LayerNorm over `d` numbers: `2 * d` (a scale and a shift each);
# - an embedding table: `V * d`, counted once because the paper ties its three uses together.
#
# One attention block has four linear layers: for queries and keys `d -> h * d_k`, for values `d -> h * d_v`,
# and the output `h * d_v -> d`. We compute each piece and then compare with the script's `params(...)`.
#
# *Say it aloud:* "A linear layer has inputs times outputs weights, plus outputs biases."
#
# *Predict first:* which is larger for the base model: the embedding table, or all six encoder layers together?

# %%
N, d, dff, h, dk, dv, V = 6, 512, 2048, 8, 64, 64, 37000        # <- edit me (the base row of Table 3)


def linear(n_in, n_out):
    return n_in * n_out + n_out


w_q = linear(d, h * dk)
w_k = linear(d, h * dk)
w_v = linear(d, h * dv)
w_o = linear(h * dv, d)
attention = w_q + w_k + w_v + w_o
ffn = linear(d, dff) + linear(dff, d)
layernorm = 2 * d
enc_layer = attention + ffn + 2 * layernorm
dec_layer = 2 * attention + ffn + 3 * layernorm
embedding = V * d
total = embedding + N * enc_layer + N * dec_layer

print(f"W^Q {w_q:,}  W^K {w_k:,}  W^V {w_v:,}  W^O {w_o:,}")
print(f"one attention block            {attention:>12,}")
print(f"one feed-forward block         {ffn:>12,}")
print(f"one LayerNorm                  {layernorm:>12,}")
print(f"one encoder layer              {enc_layer:>12,}   (1 attention + 1 FFN + 2 LayerNorm)")
print(f"one decoder layer              {dec_layer:>12,}   (2 attention + 1 FFN + 3 LayerNorm)")
print(f"embedding table V * d          {embedding:>12,}   = {embedding / 1e6:.1f}M")
print(f"{N} encoder layers               {N * enc_layer:>12,}   = {N * enc_layer / 1e6:.1f}M")
print(f"{N} decoder layers               {N * dec_layer:>12,}   = {N * dec_layer / 1e6:.1f}M")
print(f"total                          {total:>12,}   = {total / 1e6:.2f}M")
print("the script's params(...) gives ", f"{params(N=N, d=d, dff=dff, h=h, dk=dk, dv=dv, V=V):>12,}",
      "-> equal:", total == params(N=N, d=d, dff=dff, h=h, dk=dk, dv=dv, V=V))
script_says("base (V=37000)")

# %% [markdown]
# **What to notice.** Our step-by-step total equals the script's formula, and the script's first line shows
# that formula equal to what PyTorch counts for the real model. The paper's Table 3 says 65 (million); the
# exact count for the architecture as described, with a vocabulary of 37,000, is lower.
#
# ### Every row of Table 3 that lists a count
#
# Table 3 varies one setting at a time. The next cell recomputes each row with the script's `params` and
# draws the paper's number beside ours.
#
# *Predict first:* row (A) changes the number of heads but keeps `h * d_k = 512`. Does the count change?

# %%
ROWS = [                                                  # (name, paper's millions, arguments that differ from base)
    ("base", 65, {}),
    ("(B) d_k=16", 58, dict(dk=16)),
    ("(B) d_k=32", 60, dict(dk=32)),
    ("(C) N=2", 36, dict(N=2)),
    ("(C) N=4", 50, dict(N=4)),
    ("(C) N=8", 80, dict(N=8)),
    ("(C) d_model=256", 28, dict(d=256, dk=32, dv=32)),
    ("(C) d_model=1024", 168, dict(d=1024, dk=128, dv=128)),
    ("(C) d_ff=1024", 53, dict(dff=1024)),
    ("(C) d_ff=4096", 90, dict(dff=4096)),
    ("big", 213, dict(d=1024, dff=4096, h=16)),
]
V_TABLE = 37000                                           # <- edit me: the vocabulary size assumed for every row
print(f"{'row':<20}{'paper':>7}{'ours':>9}{'paper - ours':>14}")
ours = []
for name, paper, kw in ROWS:
    n = params(V=V_TABLE, **kw) / 1e6
    ours.append(n)
    print(f"{name:<20}{paper:>7}{n:>9.1f}{paper - n:>14.1f}")
print("\nrow (A): heads change, h * d_k stays 512:")
for hh, kk in [(1, 512), (4, 128), (16, 32), (32, 16)]:
    print(f"   h = {hh:2d}, d_k = {kk:3d}: {params(h=hh, dk=kk, dv=kk, V=V_TABLE) / 1e6:.2f}M")
script_says("(C) d_model=1024")
script_says("big       ")

fig, ax = plt.subplots(figsize=(8.5, 3.2))
xs = np.arange(len(ROWS))
ax.bar(xs - 0.2, [r[1] for r in ROWS], 0.4, label="paper, Table 3")
ax.bar(xs + 0.2, ours, 0.4, label=f"recomputed, V = {V_TABLE:,}")
ax.set_xticks(xs)
ax.set_xticklabels([r[0] for r in ROWS], rotation=45, ha="right", fontsize=8)
ax.set(ylabel="parameters (millions)", title="Table 3 parameter counts: paper against exact count")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** With `V = 37000` every `d_model = 512` row comes out one to three million below the
# paper, in the same direction. The `d_model = 1024` rows do not follow one pattern: one is further below,
# and the big model is *above* the paper. A single different vocabulary size cannot explain both signs; the
# chapter concludes that the paper's counts are rounded figures from the authors' own code. Row (A) does not
# change at all, which is why the paper leaves it blank.

# %% [markdown]
# ## 2. Footnote 5: the FLOP estimate (Table 2)
#
# The paper does not measure the arithmetic it used. Footnote 5 *estimates* it:
#
# `training cost = training time in seconds * number of GPUs * sustained speed of one GPU`.
#
# A FLOP is one floating-point operation (one add or one multiply). The paper takes 9.5 TFLOPS for a P100
# GPU: 9.5 million million operations per second. The script stores that as `P100`.
#
# *Say it aloud:* "Seconds times GPUs times operations per second gives operations."
#
# *Predict first:* 12 hours on 8 GPUs. Roughly ten to the power of what?

# %%
HOURS_BASE, DAYS_BIG, GPUS = 12, 3.5, 8                   # <- edit me
TFLOPS = P100 / 1e12                                      # <- edit me (the script's value for a P100)

seconds_base = HOURS_BASE * 3600
seconds_big = DAYS_BIG * 86400
flops_base = seconds_base * GPUS * TFLOPS * 1e12
flops_big = seconds_big * GPUS * TFLOPS * 1e12
print(f"one GPU: {TFLOPS} TFLOPS = {TFLOPS * 1e12:.2e} operations per second")
print(f"base: {HOURS_BASE} h = {seconds_base:,} s;  x {GPUS} GPUs x {TFLOPS}e12 = {flops_base:.2e}")
print(f"big : {DAYS_BIG} days = {seconds_big:,.0f} s;  x {GPUS} GPUs x {TFLOPS}e12 = {flops_big:.2e}")
print(f"big / base = {flops_big / flops_base:.1f}")
script_says("x 8 GPUs x 9.5e12")

steps_base, sec_per_step_base = 100_000, 0.4              # <- edit me (§5.2)
steps_big, sec_per_step_big = 300_000, 1.0                # <- edit me
print(f"\n§5.2 cross-check: {steps_base:,} steps x {sec_per_step_base} s = {steps_base * sec_per_step_base / 3600:.1f} h"
      f" (the paper says {HOURS_BASE} hours)")
print(f"                  {steps_big:,} steps x {sec_per_step_big} s = {steps_big * sec_per_step_big / 86400:.2f} days"
      f" (the paper says {DAYS_BIG} days)")
script_says("steps x")

# %% [markdown]
# **What to notice.** The estimate reproduces Table 2's two training-cost entries after rounding. It is a
# product of three numbers, none of which measures what the model computed: a slower program on the same
# GPUs for the same time would get the same "cost". The cross-check shows the paper's own step counts and
# step times give slightly less than the stated wall-clock times.

# %% [markdown]
# ## 3. Eq. 3: the learning-rate schedule
#
# `lrate = d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)`
#
# Read the `min` as two curves, of which the lower one applies:
#
# - `step * warmup^-1.5` is a straight line that rises with the step (the *warmup*);
# - `step^-0.5` is `1 / sqrt(step)`, which falls.
#
# They cross where `step = warmup`. That is the peak. Put `step = warmup` into either curve:
# `peak = d_model^-0.5 * warmup^-0.5 = (d_model * warmup)^-0.5`.
#
# *Say it aloud:* "The peak learning rate is one over the square root of d-model times warmup."
#
# *Predict first:* the big model has `d_model = 1024` instead of 512. Is its peak higher or lower, and by
# what factor?

# %%
D_MODEL, WARMUP = 512, 4000                               # <- edit me

rising = lambda s: D_MODEL ** -0.5 * s * WARMUP ** -1.5
falling = lambda s: D_MODEL ** -0.5 * s ** -0.5
print(f"{'step':>8} {'rising line':>12} {'falling curve':>14} {'min = lrate':>12} {'noam_lr()':>11}")
for s in (1, 100, 1000, WARMUP, 2 * WARMUP, 4 * WARMUP, 100_000, 300_000):
    print(f"{s:8d} {rising(s):12.2e} {falling(s):14.2e} {min(rising(s), falling(s)):12.2e} {noam_lr(s, D_MODEL, WARMUP):11.2e}")
peak = (D_MODEL * WARMUP) ** -0.5
best_step = max(range(1, 4 * WARMUP), key=lambda s: noam_lr(s, D_MODEL, WARMUP))
print(f"\npeak by the formula (d_model * warmup)^-0.5 = {peak:.2e}")
print(f"largest value of noam_lr over steps 1..{4 * WARMUP - 1}: {noam_lr(best_step, D_MODEL, WARMUP):.2e} at step {best_step}")
print(f"big model (d_model 1024): peak = {(1024 * WARMUP) ** -0.5:.2e}, ratio to this one = {((1024 * WARMUP) ** -0.5) / peak:.3f}")
script_says("peak =")

# %%
steps = np.arange(1, 40_001)
fig, ax = plt.subplots(figsize=(7, 3.2))
for dm, wu in [(512, 4000), (1024, 4000), (512, 8000), (D_MODEL, WARMUP)][: 3 if (D_MODEL, WARMUP) == (512, 4000) else 4]:
    ax.plot(steps, [noam_lr(int(s), dm, wu) for s in steps], label=f"d_model {dm}, warmup {wu}")
ax.axvline(WARMUP, color="gray", lw=0.6, ls="--")
ax.set(xlabel="training step", ylabel="learning rate", title="Eq. 3: rise in a straight line, then fall like 1/sqrt(step)")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** Before `warmup` the minimum is the rising line; after it, the falling curve; at
# `warmup` the two are equal. The search over steps finds the maximum exactly at `step = warmup`, with the
# value the formula gives. A wider model gets a *lower* peak (by `1 / sqrt(2)` when `d_model` doubles), and a
# longer warmup also lowers the peak and moves it right.

# %% [markdown]
# ## 4. §5.4: the floor under the label-smoothed loss
#
# With label smoothing the training target is not "100 % on the right token". It is:
#
# - probability `1 - eps` on the right token;
# - the remaining `eps` shared equally by the other `V - 1` tokens: `eps / (V - 1)` each.
#
# The loss is the cross-entropy between this target and the model's prediction. Cross-entropy is smallest when
# the prediction *equals* the target, and that smallest value is the target's **entropy**:
#
# `H = -(1 - eps) * ln(1 - eps) - eps * ln(eps / (V - 1))`.
#
# So the smoothed loss can never reach 0. It stops at `H`.
#
# *Say it aloud:* "The floor is the entropy of the smoothed target: minus the sum of p times log p."
#
# *Predict first:* with `eps = 0.1` and 37,000 tokens, is the floor nearer to 0.1, to 1.4 or to 10 nats?

# %%
V_LS, EPS = 37000, 0.1                                    # <- edit me

p_true = 1 - EPS
p_other = EPS / (V_LS - 1)
term_true = -p_true * math.log(p_true)
term_others = -(V_LS - 1) * p_other * math.log(p_other)   # V-1 equal terms; equals -eps * ln(eps / (V-1))
H = term_true + term_others
print(f"probability on the right token : {p_true}")
print(f"probability on each other token: {p_other:.3e}   ({V_LS - 1:,} of them, together {EPS})")
print(f"right token's term  -(1-eps) ln(1-eps)       = {term_true:.4f} nats")
print(f"other tokens' terms -eps ln(eps/(V-1))       = {term_others:.4f} nats")
print(f"floor H                                      = {H:.3f} nats   exp(H) = {math.exp(H):.2f}")
script_says("H(smoothed target)")
script_says("exp(H)")

# %% [markdown]
# **What to notice.** Almost all of the floor comes from the *other* tokens: a small probability `eps`, but
# spread over tens of thousands of tokens, each of which is very unlikely and therefore "surprising".
#
# ### Check the floor against the real loss function
#
# A formula is a claim. We test it with `label_smoothed_loss` from `code/transformer.py`, on a smaller
# vocabulary so that the tensors are easy to look at. Three predictions for one position whose right token is
# id 3:
#
# 1. the model predicts exactly the smoothed target;
# 2. the model is almost certain of the right token (what you would want *without* smoothing);
# 3. the model predicts every token equally.
#
# *Predict first:* which of the three gets the lowest smoothed loss?

# %%
V_SMALL, EPS_SMALL, RIGHT = 50, 0.1, 3                    # <- edit me
target = torch.tensor([RIGHT])
floor_small = -(1 - EPS_SMALL) * math.log(1 - EPS_SMALL) - EPS_SMALL * math.log(EPS_SMALL / (V_SMALL - 1))

smoothed = torch.full((1, V_SMALL), EPS_SMALL / (V_SMALL - 1))
smoothed[0, RIGHT] = 1 - EPS_SMALL
confident = torch.full((1, V_SMALL), 1e-6 / (V_SMALL - 1))
confident[0, RIGHT] = 1 - 1e-6
uniform = torch.full((1, V_SMALL), 1 / V_SMALL)

print(f"V = {V_SMALL}, eps = {EPS_SMALL}: floor by the formula = {floor_small:.4f} nats")
for name, probs in [("1. equals the smoothed target", smoothed), ("2. almost certain (1 - 1e-6)", confident),
                    ("3. uniform", uniform)]:
    loss = label_smoothed_loss(probs.log(), target, eps=EPS_SMALL, pad_idx=-1)   # logits = log-probabilities
    print(f"{name:32s} smoothed loss = {float(loss):.4f}   above the floor by {float(loss) - floor_small:+.4f}")

# %% [markdown]
# **What to notice.** Prediction 1 lands on the floor. Prediction 2, the near-certain one, is punished: the
# smoothed target wants a little probability on every wrong token, and this model gives them almost none.
# That is the sense in which label smoothing "hurts perplexity" (the paper's words) while it keeps the model
# from becoming over-confident.

# %%
eps_grid = np.linspace(0.001, 0.4, 100)
fig, ax = plt.subplots(figsize=(6, 3))
for v in (50, 1000, 37000):
    ax.plot(eps_grid, -(1 - eps_grid) * np.log(1 - eps_grid) - eps_grid * np.log(eps_grid / (v - 1)), label=f"V = {v:,}")
ax.axvline(0.1, color="gray", lw=0.6, ls="--")
ax.set(xlabel="eps (label smoothing)", ylabel="floor H (nats)", title="the floor rises with eps and with the vocabulary size")
ax.legend()
plt.show()

# %% [markdown]
# ## 5. Footnote 4: why divide the scores by `sqrt(d_k)`
#
# The paper's footnote: if the entries of `q` and `k` are independent with mean 0 and variance 1, then the
# dot product `q . k` (a sum of `d_k` products) has mean 0 and variance `d_k`. Larger `d_k` means larger
# scores, and a softmax fed large scores puts almost everything on one key. Dividing by `sqrt(d_k)` brings
# the variance back to 1.
#
# We draw many random pairs and measure.
#
# *Say it aloud:* "The variance of a sum of d-k independent terms, each of variance one, is d-k."
#
# *Predict first:* for `d_k = 64`, what is the standard deviation of `q . k`?

# %%
DKS, SAMPLES = (4, 64, 512), 20_000                       # <- edit me
rng = np.random.default_rng(0)
print(f"{'d_k':>5} {'mean':>8} {'variance':>10} {'std':>8} {'variance after / sqrt(d_k)':>28}")
for dk_ in DKS:
    q = rng.standard_normal((SAMPLES, dk_))
    k = rng.standard_normal((SAMPLES, dk_))
    dots = (q * k).sum(axis=1)
    print(f"{dk_:5d} {dots.mean():+8.3f} {dots.var():10.1f} {dots.std():8.2f} {(dots / math.sqrt(dk_)).var():28.3f}")
script_says("var after /sqrt(d_k)")

# %% [markdown]
# **What to notice.** The measured variance is close to `d_k` in every row, and close to 1 after the
# division. Our numbers differ from the script's in the last digits because we draw fewer samples; both are
# estimates of the same quantity.

# %% [markdown]
# ## 6. §4 and Table 1: `n^2 d` against `n d^2`
#
# Table 1 gives the cost of one layer: self-attention `n^2 * d` (every pair of the `n` positions, `d` numbers
# each), a recurrent layer `n * d^2`. Divide one by the other: `n^2 d / (n d^2) = n / d`. Self-attention is
# cheaper exactly when the sentence length `n` is smaller than the width `d`.
#
# *Say it aloud:* "n squared d over n d squared is n over d."
#
# *Predict first:* at what `n` are the two costs equal, for `d = 512`?

# %%
D_COST = 512                                              # <- edit me
print(f"{'n':>6} {'n^2 * d':>15} {'n * d^2':>15} {'ratio = n / d':>14}")
for n in (30, 100, D_COST, 3072):                         # <- edit me
    print(f"{n:6d} {n * n * D_COST:15,d} {n * D_COST * D_COST:15,d} {n * n * D_COST / (n * D_COST * D_COST):14.2f}")
script_says("ratio attn/rnn")

# %% [markdown]
# **What to notice.** The ratio is `n / d`, so the costs meet at `n = d`. A translated sentence has a few
# dozen tokens, far below 512, which is the paper's argument. A modern context of thousands of tokens is on
# the other side of that line, which is why Chapter 25 exists.

# %% [markdown]
# ## Try it
#
# Each exercise asks you to change something, predict, then run. The cell after each exercise is a worked
# answer that runs; try your own version first.
#
# **Try it 1.** The paper says its vocabulary has "about 37000" tokens. Which vocabulary sizes would make
# the base model's count round to 65 million (that is, land between 64.5 and 65.5 million)? And which would
# make the big model round to 213? Predict whether one vocabulary size can satisfy both.

# %%
for name, paper_m, kw in [("base", 65, {}), ("big", 213, dict(d=1024, dff=4096, h=16))]:
    per_row = params(V=37001, **kw) - params(V=37000, **kw)          # parameters added by one more vocabulary row
    at_37000 = params(V=37000, **kw)
    lo = 37000 + math.ceil((paper_m * 1e6 - 0.5e6 - at_37000) / per_row)
    hi = 37000 + math.floor((paper_m * 1e6 + 0.5e6 - 1 - at_37000) / per_row)
    print(f"{name}: one vocabulary row adds {per_row} parameters; count at V = 37000 is {at_37000:,}")
    print(f"      vocabulary sizes whose count rounds to {paper_m}M: {lo:,} to {hi:,}"
          f"  (check: {params(V=lo, **kw) / 1e6:.2f}M .. {params(V=hi, **kw) / 1e6:.2f}M)")

# %% [markdown]
# *Answer.* One more token adds `d_model` parameters (one row of the tied table). The base model needs a
# vocabulary well above 37,000 to reach "65"; the big model needs one *below* 37,000 to come down to "213".
# The two ranges do not overlap, so no single vocabulary explains both figures. This is the chapter's count
# audit, done in four lines.
#
# **Try it 2.** Double the warmup to 8000 steps for the base model. Predict the new peak learning rate
# relative to the old one, and the learning rate at step 100,000 relative to before.

# %%
for wu in (4000, 8000):
    print(f"warmup {wu}: peak {(512 * wu) ** -0.5:.2e} at step {wu}; "
          f"lr at step 100,000 = {noam_lr(100_000, 512, wu):.2e}; lr at step 1000 = {noam_lr(1000, 512, wu):.2e}")
print(f"peak ratio = {((512 * 8000) ** -0.5) / ((512 * 4000) ** -0.5):.3f}")

# %% [markdown]
# *Answer.* The peak falls by `1 / sqrt(2)`, and it comes later. Long after both warmups the two schedules
# are identical: the falling curve `step^-0.5` does not contain `warmup` at all. Warmup only changes the start.
#
# **Try it 3.** Set `eps = 0` (no smoothing) in the floor formula. Predict the floor. Then try `eps = 0.2`.
# (Careful: `0 * ln(0)` must be treated as 0.)

# %%
def floor(V, eps):
    if eps == 0:
        return 0.0                                        # the target is one-hot; its entropy is 0
    return -(1 - eps) * math.log(1 - eps) - eps * math.log(eps / (V - 1))


for eps in (0.0, 0.05, 0.1, 0.2):
    print(f"V = 37000, eps = {eps:4.2f}: floor = {floor(37000, eps):.3f} nats, exp(floor) = {math.exp(floor(37000, eps)):.2f}")

# %% [markdown]
# *Answer.* Without smoothing the floor is 0: a perfect model can drive the loss to nothing. Each bit of
# smoothing lifts the floor. So a smoothed training loss and an unsmoothed one cannot be compared directly;
# when you read a loss curve, ask first which loss it is.
#
# **Try it 4.** Footnote 5 with other hardware. Suppose the base model's 12 hours had run on GPUs twice as
# fast as a P100, and only 4 of them. Predict the estimated FLOPs relative to the paper's.

# %%
paper_est = 12 * 3600 * 8 * P100
other_est = 12 * 3600 * 4 * (2 * P100)                    # <- edit me: hours, GPUs, speed
print(f"paper's setting: {paper_est:.2e}   4 GPUs at twice the speed: {other_est:.2e}   ratio {other_est / paper_est:.2f}")

# %% [markdown]
# *Answer.* The same. The estimate only sees the product "GPUs times speed times time". It is a measure of
# the hardware budget that was rented, not of the work the model needed.

# %%
print(f"total notebook run time: {time.time() - T_START:.1f} s")
