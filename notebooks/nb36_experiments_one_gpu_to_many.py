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
# # Notebook 36: Experiments, from one GPU to many — the arithmetic you can check on a laptop
#
# Companion to [Chapter 36: Running your own experiments: one GPU to many](../tutorial/36_experiments_one_gpu_to_many.md).
# The code comes from the chapter's package `code/nvidia/`: `experiment.py` (the configuration record),
# `run_experiment.py` (the training loop), `multigpu_train.py` (the canonical batch) and `evidence_math.py`.
#
# Four questions, each answered with numbers:
#
# 1. Does **gradient accumulation** give the same gradient as one larger batch? (A numerical check, first on eight
#    numbers, then on the lab GPT.)
# 2. What does **DDP** (data-parallel training on several GPUs) average, and when is that the same gradient?
# 3. How do you compute **effective batch**, **speed-up** and **efficiency**? (The chapter's tables, recomputed from
#    their throughput column.)
# 4. How do you run a small **hyperparameter sweep** and read it honestly? (Three learning rates × three seeds, a
#    results table, and a plot whose error bars are the seeds.)
#
# **This notebook stays on the CPU on every machine, and says so.** The gradient checks need fp32 arithmetic and tiny
# models; the DDP section simulates the ranks inside one process (no `torchrun`, no second process, no network); the
# sweep trains a 2-layer model for a second or two per run. A GPU would not change any conclusion here. The real
# multi-GPU measurements are the chapter's recorded tables, read from the chapter file.
#
# **Nothing is written to the repository.** The training runs go to a temporary folder, selected with the chapter's
# own `EXPERIMENT_ROOT` switch.
#
# **What you can tinker with**
# - the eight toy numbers and how they are split into micro-batches
# - micro-batch size, accumulation count and number of simulated ranks in the GPT gradient checks
# - `B`, `W`, `A`, `T` in the effective-batch arithmetic, and the throughput numbers in the speed-up table
# - the learning rates, seeds and step count of the sweep
#
# **Run time:** about 25 seconds on 4 CPU threads.

# %% [markdown]
# ## 0. Setup
#
# The cell makes a temporary folder and points `EXPERIMENT_ROOT` at it **before** any run starts. `experiment.run_root()`
# reads that variable; without it the runs would go to the chapter's own record folder.
#
# It then loads the chapter's data (the paper text, as characters) and defines `tiny_gpt(seed)`, which builds the lab
# GPT at the size of `ExperimentConfig`'s defaults.
#
# **Say it aloud:** "An experiment configuration is a record of settings; the run folder is named after the
# configuration's name."
#
# **Predict first:** the default configuration has `batch = 8` and `block = 64`. How many tokens is one batch?

# %%
import contextlib
import io
import json
import os
import re
import runpy
import shutil
import statistics
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "../code")

SCRATCH = Path(tempfile.mkdtemp(prefix="nb36_"))
os.environ["EXPERIMENT_ROOT"] = str(SCRATCH)          # an absolute path: runs go here, not into the repository

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from nbhelpers import CODE, device
from nvidia import experiment, run_experiment
from nvidia.experiment import ExperimentConfig
from nvidia.multigpu_train import canonical_batch
from my_gpt import GPT, GPTConfig
from train_gpt import CharTokenizer, load_text, split_data

# %matplotlib inline
torch.set_num_threads(4)
ROOT = CODE.parent
CHAPTER = ROOT / "tutorial" / "36_experiments_one_gpu_to_many.md"
DEV = "cpu"

print(f"a GPU is {'present' if device() == 'cuda' else 'absent'} on this machine; this notebook uses DEV = {DEV!r} on purpose")
print("runs go to:", experiment.run_root())
assert experiment.run_root() == SCRATCH

base = ExperimentConfig()
text = load_text(base.data)
tok = CharTokenizer(sorted(set(text)))
train_ids, val_ids = split_data(tok.encode(text))


def tiny_gpt(seed=0, block=base.block):
    """The lab GPT at ExperimentConfig's default size, with weights fixed by `seed`."""
    torch.manual_seed(seed)
    return GPT(GPTConfig(vocab_size=tok.vocab_size, d_model=base.d_model, n_layers=base.layers, n_heads=base.heads,
                         n_kv_heads=base.kv_heads, d_ff=base.d_ff, max_seq_len=block))


print(f"data: {len(text):,} characters, vocabulary {tok.vocab_size}; train {len(train_ids):,} / val {len(val_ids):,} tokens")
print(f"model: {tiny_gpt().num_params():,} parameters")
print(f"default batch x block = {base.batch} x {base.block} = {base.batch * base.block} tokens")

# %% [markdown]
# ## 1. Gradient accumulation equals a larger batch
#
# ### 1.1 The idea on eight numbers
#
# A batch loss is a **mean** over examples. Suppose the batch does not fit in memory. Split it into `A` equal
# micro-batches. Then
#
# `mean of the whole batch = (mean of micro-batch 1 + … + mean of micro-batch A) / A`.
#
# The gradient is linear, so the same is true for gradients: add up the micro-batch gradients, each divided by `A`.
# That is why the training loop calls `(loss / accum).backward()` and steps the optimizer once after all `A` calls.
#
# The cell uses a model with one weight `w` and loss `(w·x − y)²` per example, so every number can be checked by hand.
#
# **Say it aloud:** "The mean of equal-sized means is the mean of everything."
#
# **Predict first:** if you forget to divide by `A`, how many times too large is the gradient?

# %%
xs = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])      # <- edit me (keep the length divisible by A)
ys = 3.0 * xs + 1.0
A = 4                                                           # <- edit me: number of micro-batches


def toy_grad(x, y, w, scale=1.0):
    """d/dw of scale * mean((w*x - y)^2), computed by autograd."""
    w = w.clone().requires_grad_(True)
    (scale * ((w * x - y) ** 2).mean()).backward()
    return w.grad.item()


w0 = torch.tensor(0.5)
g_full = toy_grad(xs, ys, w0)
micro_x, micro_y = xs.chunk(A), ys.chunk(A)
g_parts = [toy_grad(x, y, w0, scale=1 / A) for x, y in zip(micro_x, micro_y)]
g_accum = sum(g_parts)
g_wrong = sum(toy_grad(x, y, w0) for x, y in zip(micro_x, micro_y))       # forgot the 1/A

print(f"full batch of {len(xs)}: gradient = {g_full:.6f}")
for i, (x, g) in enumerate(zip(micro_x, g_parts)):
    print(f"  micro-batch {i} {x.tolist()}: gradient of loss/{A} = {g:.6f}")
print(f"accumulated (sum of the {A} lines) = {g_accum:.6f}   difference from full: {abs(g_accum - g_full):.2e}")
print(f"WRONG, without the 1/{A}          = {g_wrong:.6f}   = {g_wrong / g_full:.3f} x the full gradient")

# %% [markdown]
# **What to notice.** The micro-batch gradients are very different from each other, and their scaled sum is still the
# full-batch gradient. Forgetting the division multiplies the gradient by `A`: the same direction, a step `A` times too
# long (before clipping).

# %% [markdown]
# ### 1.2 The same check on the lab GPT
#
# Now the real model. The comparison is only fair if both sides see **the same examples**. The chapter's
# `canonical_batch(data, block, batch, step, seed, rank, world, accum)` guarantees that: it draws one ordered list of
# window starts for the whole optimizer update and hands each micro-batch (and each rank) its slice.
#
# - Full batch: one call with `batch = micro × accum`, `accum = 1`.
# - Accumulated: `accum` calls with `batch = micro`, steps `0 … accum−1`.
#
# The cell first asserts that the examples are identical, then compares the gradients with the **relative L2 error**:
# `‖g_accum − g_full‖ / ‖g_full‖` over all parameters joined into one long vector.
#
# **Say it aloud:** "Relative error equals the norm of the difference divided by the norm of the reference."
#
# **Predict first:** fp32 carries about seven significant digits. Roughly what relative error do you expect: 1e-1,
# 1e-4, 1e-7 or exactly 0?

# %%
micro, accum, T = 4, 4, 64                     # <- edit me: sequences per micro-batch, micro-batches, tokens
seed = 0                                       # <- edit me


def grad_vector(model):
    return torch.cat([p.grad.flatten() for p in model.parameters()])


def gpt_loss(model, x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())


def accumulation_check(seed, micro, accum, T, divide=True):
    model = tiny_gpt(seed, block=T)
    xf, yf = canonical_batch(train_ids, T, micro * accum, 0, seed, 0, 1, 1)          # the full batch
    parts = [canonical_batch(train_ids, T, micro, m, seed, 0, 1, accum) for m in range(accum)]
    matched = torch.equal(xf, torch.cat([x for x, _ in parts])) and torch.equal(yf, torch.cat([y for _, y in parts]))
    model.zero_grad()
    gpt_loss(model, xf, yf).backward()
    g_full = grad_vector(model).clone()
    model.zero_grad()
    for x, y in parts:
        (gpt_loss(model, x, y) / (accum if divide else 1)).backward()      # .backward() ADDS into p.grad
    g_acc = grad_vector(model).clone()
    rel = ((g_acc - g_full).norm() / g_full.norm()).item()
    return matched, rel, (g_acc - g_full).abs().max().item(), (g_acc.norm() / g_full.norm()).item()


matched, rel, max_abs, _ = accumulation_check(seed, micro, accum, T)
print(f"full batch {micro * accum} x {T} vs {accum} micro-batches of {micro} x {T}; same examples in the same order: {matched}")
print(f"relative L2 error = {rel:.3e}   largest absolute difference = {max_abs:.3e}")

# %% [markdown]
# **What to notice.** The error is at the level of fp32 rounding, not zero: the two sides add the same numbers in a
# different order. "Equal" for floating-point gradients means "equal up to rounding", and you state the tolerance.

# %% [markdown]
# ### 1.3 Three seeds, the wrong-sum control, and the chapter's record
#
# One seed is one sample. The cell repeats the check for three seeds and adds a **control**: the same computation
# without the division. A check that cannot fail teaches nothing; the control shows what failure looks like.
#
# The chapter recorded the same experiment on the Spark (a larger model, on the GPU). The cell prints that
# recorded table and compares the fp32 rows.
#
# **Predict first:** what will the norm ratio of the control be?

# %%
print("seed  relative_L2_error  max_abs_error  wrong_sum_norm_ratio   (this machine, CPU fp32)")
ours = []
for s in (0, 1, 2):                            # <- edit me
    ok, rel, max_abs, _ = accumulation_check(s, micro, accum, T)
    _, _, _, ratio = accumulation_check(s, micro, accum, T, divide=False)
    ours.append(rel)
    print(f"{s:4d}  {rel:17.3e}  {max_abs:13.3e}  {ratio:20.3f}   matched examples: {ok}")

block = next(b for b in re.findall(r"```[a-z]*\n(.*?)```", CHAPTER.read_text(encoding="utf-8"), flags=re.S)
             if "wrong_sum_norm_ratio" in b)
print("\nrecorded in the chapter (Spark, GPU):\n" + block.rstrip())
rec_fp32 = [float(l.split()[2]) for l in block.splitlines() if " fp32 " in l]
rec_bf16 = [float(l.split()[2]) for l in block.splitlines() if " bf16 " in l]
print(f"\nfp32 relative error: here {min(ours):.1e}..{max(ours):.1e}; recorded {min(rec_fp32):.1e}..{max(rec_fp32):.1e}")
print(f"recorded bf16 error is {statistics.mean(rec_bf16) / statistics.mean(rec_fp32):,.0f} times the recorded fp32 error "
      f"(bf16 keeps about 3 significant digits)")

# %% [markdown]
# **What to notice.** All fp32 errors are near 1e-7 on both machines, and the control's ratio equals the accumulation
# count. In bf16 the same check passes with a much looser tolerance; that is the price of 16-bit arithmetic, not a bug.

# %% [markdown]
# ## 2. What DDP averages
#
# **DDP** (DistributedDataParallel) runs one copy of the model per GPU. Each copy is a **rank**. For one optimizer
# step:
#
# 1. every rank takes its **own slice** of the examples and computes the gradient of its **local mean loss**;
# 2. the ranks **average** their gradients (an all-reduce: sum over ranks, divide by the number of ranks `W`);
# 3. every rank applies the same averaged gradient, so all copies stay identical.
#
# So DDP computes "the mean over ranks of each rank's mean". By the rule of section 1.1 that equals the mean over all
# examples, **if every rank has the same number of examples**.
#
# The cell simulates this in one process. `canonical_batch(..., rank=r, world=W, ...)` gives rank `r` its slice; the
# loop plays the ranks one after another; `torch.stack(...).mean(0)` plays the all-reduce.
#
# **Say it aloud:** "Each rank computes its local mean gradient; the all-reduce averages the ranks."
#
# **Predict first:** with `W = 2` ranks of batch 4, which single-process batch size gives the same gradient?

# %%
W, per_rank = 2, 4                             # <- edit me: number of simulated ranks, sequences per rank
seed = 0

model = tiny_gpt(seed, block=T)
rank_grads, rank_x = [], []
for r in range(W):                             # in real DDP these run at the same time, one per GPU
    x, y = canonical_batch(train_ids, T, per_rank, 0, seed, r, W, 1)
    model.zero_grad()
    gpt_loss(model, x, y).backward()
    rank_grads.append(grad_vector(model).clone())
    rank_x.append(x)
    print(f"rank {r}: {tuple(x.shape)} tokens, local gradient norm {rank_grads[-1].norm():.4f}")

g_ddp = torch.stack(rank_grads).mean(0)        # the all-reduce: sum over ranks / W

xg, yg = canonical_batch(train_ids, T, W * per_rank, 0, seed, 0, 1, 1)      # one process, batch W * per_rank
model.zero_grad()
gpt_loss(model, xg, yg).backward()
g_single = grad_vector(model).clone()

print(f"\nsame examples (ranks joined = single-process batch): {torch.equal(torch.cat(rank_x), xg)}")
print(f"single process, batch {W * per_rank}: gradient norm {g_single.norm():.4f}")
print(f"average of the {W} rank gradients : gradient norm {g_ddp.norm():.4f}")
print(f"relative L2 error = {((g_ddp - g_single).norm() / g_single.norm()).item():.3e}")
cos = F.cosine_similarity(rank_grads[0], rank_grads[1], dim=0).item()
print(f"cosine similarity between rank 0's and rank 1's own gradients: {cos:.3f} (they differ; their average is what matters)")

# %% [markdown]
# **What to notice.** `W` ranks × batch `B` gives the gradient of one process × batch `W·B`. DDP does not make a step
# "more accurate per example"; it makes the **effective batch** `W` times larger in the same wall-clock time. The
# chapter's real two-process check prints `gradient equivalence PASS` for the same reason.

# %% [markdown]
# ### 2.1 When the mean of means is wrong: unequal counts
#
# The rule needs equal-sized parts. If rank 0 has 2 examples and rank 1 has 6 (padding, a short last batch), the plain
# average of the two local means is **not** the global mean. The fix is to weight each rank by its count.
#
# **Say it aloud:** "A weighted mean multiplies each local mean by its share of the examples."
#
# **Predict first:** which value is larger here, the plain mean of means or the true mean?

# %%
losses = torch.tensor([4.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])     # <- edit me: one loss per example
split = 2                                                             # <- edit me: rank 0 gets the first `split`

r0, r1 = losses[:split], losses[split:]
plain = (r0.mean() + r1.mean()) / 2
weighted = (len(r0) * r0.mean() + len(r1) * r1.mean()) / len(losses)
print(f"rank 0: {len(r0)} examples, mean {r0.mean():.3f}; rank 1: {len(r1)} examples, mean {r1.mean():.3f}")
print(f"true mean over all {len(losses)} examples : {losses.mean():.3f}")
print(f"plain mean of the two means      : {plain:.3f}   <- wrong when counts differ")
print(f"count-weighted mean of the means : {weighted:.3f}")

# %% [markdown]
# **What to notice.** The plain average gives the small rank's examples too much weight. The chapter's equality checks
# use equal-sized, unpadded windows, where the problem cannot occur. With padded text, count the real target tokens.

# %% [markdown]
# ## 3. Effective batch, speed-up and efficiency
#
# ### 3.1 Effective batch
#
# Three numbers multiply: sequences per GPU per micro-batch `B`, the number of GPUs `W` (world size), and the
# accumulation count `A`.
#
# - `B_effective = B × W × A` sequences per optimizer update
# - `tokens per update = B_effective × T`
#
# Planning goes the other way: choose the tokens per update you want, then solve for `A`.
#
# **Say it aloud:** "Effective batch equals batch per GPU, times world size, times accumulation."
#
# **Predict first:** `B = 8`, `W = 4`, `A = 2`, `T = 64`. Effective sequences? Tokens per update?

# %%
B, W, A, T_tok = 8, 4, 2, 64                   # <- edit me
target_tokens = 4096                           # <- edit me: tokens per update you want on ONE GPU with batch B

b_eff = B * W * A
print(f"effective_sequences = {B} * {W} * {A} = {b_eff}")
print(f"tokens_per_step     = {B} * {W} * {A} * {T_tok} = {b_eff * T_tok}")
need, rest = divmod(target_tokens, B * T_tok)
print(f"target_accum        = {target_tokens} // ({B} * {T_tok}) = {need}   (remainder {rest} tokens"
      + (": exact)" if rest == 0 else f": the achievable budget is {need * B * T_tok}, record THAT number)"))

print("\nthe chapter's own helper, code/nvidia/evidence_math.py (first lines of its output):")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    runpy.run_path(str(CODE / "nvidia" / "evidence_math.py"))
helper = buf.getvalue().splitlines()
print("\n".join(helper[:3]))

# %% [markdown]
# **What to notice.** With the default numbers the three lines above the helper's output equal the helper's three
# lines. Change `target_tokens` to a value that does not divide evenly and read the remainder message: rounding
# silently would change what you claim to compare.

# %% [markdown]
# ### 3.2 Speed-up and efficiency
#
# Let `R_1` be the throughput (tokens per second) with one GPU and `R_W` with `W` GPUs.
#
# - **speed-up** = `R_W / R_1` (how many times faster)
# - **efficiency** = `R_W / (W × R_1)` = speed-up / `W` (the share of the ideal you got; ideal is 1)
#
# The cell reads the chapter's two recorded tables (4×L40S machine), keeps only the **throughput** column, recomputes
# the other two columns and compares them with what the chapter printed.
#
# **Say it aloud:** "Efficiency equals speed-up divided by the number of GPUs."
#
# **Predict first:** four GPUs with an efficiency of 0.33. What is the speed-up? Is that better than two GPUs at 0.85?

# %%
def chapter_tables():
    """The '| World size | Aggregate tokens/s | Speedup | Efficiency |' tables of the chapter, in order."""
    tables, current = [], None
    for line in CHAPTER.read_text(encoding="utf-8").splitlines():
        if line.startswith("| World size | Aggregate tokens/s"):
            current = []
            tables.append(current)
        elif current is not None and re.match(r"\| \d+ \|", line):
            c = [x.strip() for x in line.strip("|").split("|")]
            current.append((int(c[0]), float(c[1].replace(",", "")), float(c[2].rstrip("×")), float(c[3])))
        elif current is not None and not line.startswith("|"):
            current = None
    return tables


run1, run2 = chapter_tables()[:2]
rates = {"run 1 (1,024 tokens/GPU/step)": {w: r for w, r, _, _ in run1},
         "run 2 (16,384 tokens/GPU/step)": {w: r for w, r, _, _ in run2}}
# rates["my guess"] = {1: 100_000, 4: 320_000}                    # <- edit me: add your own numbers

all_match = True
for (name, by_w), table in zip(rates.items(), (run1, run2)):
    print(name)
    print(f"  {'W':>2} {'tokens/s':>10} {'speed-up':>9} {'efficiency':>11}   chapter's columns")
    for w, r, sp_rec, eff_rec in table:
        sp, eff = r / by_w[1], r / (w * by_w[1])
        ok = round(sp, 3) == sp_rec and round(eff, 3) == eff_rec
        all_match &= ok
        print(f"  {w:2d} {r:10,.0f} {sp:9.3f} {eff:11.3f}   {sp_rec:.3f} / {eff_rec:.3f}  {'same' if ok else 'DIFFERS'}")
print("recomputed columns equal the chapter's columns:", all_match)

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2))
for (name, by_w), color in zip(rates.items(), ("#4878a8", "#c44e52")):
    ws = sorted(by_w)
    axes[0].plot(ws, [by_w[w] / by_w[1] for w in ws], marker="o", color=color, label=name)
    axes[1].plot(ws, [by_w[w] / (w * by_w[1]) for w in ws], marker="o", color=color, label=name)
axes[0].plot([1, 4], [1, 4], linestyle="--", color="gray", label="ideal (speed-up = W)")
axes[1].axhline(1.0, linestyle="--", color="gray", label="ideal (efficiency = 1)")
axes[0].set(xlabel="GPUs (W)", ylabel="speed-up", title="speed-up = R_W / R_1")
axes[1].set(xlabel="GPUs (W)", ylabel="efficiency", title="efficiency = R_W / (W R_1)", ylim=(0, 1.1))
for ax in axes:
    ax.set_xticks([1, 2, 4]); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** In run 1, four GPUs are **slower than two**: the speed-up line bends down. In run 2 each GPU has
# sixteen times more work per step and the efficiency is higher at every size. These are the chapter's measurements on
# a rented machine, each a single run; the arithmetic is what this notebook checks.

# %% [markdown]
# ### 3.3 Why: fixed overhead per step
#
# The chapter's model (§36.8): one step on `W` GPUs takes `t_W = W·K / R_W` seconds, where `K` is tokens per GPU per
# step. The one-GPU step time `C = K / R_1` stands in for the local compute. The rest, `H_W = t_W − C`, is overhead
# that one GPU does not pay: communication and coordination.
#
# **Say it aloud:** "Step time equals tokens per step divided by tokens per second."
#
# **Predict first:** run 2 has much more compute per step than run 1. Is its overhead `H` at four GPUs much larger,
# or about the same?

# %%
K = {"run 1 (1,024 tokens/GPU/step)": 1024, "run 2 (16,384 tokens/GPU/step)": 16384}
print(f"{'run':32s} {'W':>2} {'step ms':>9} {'C ms':>8} {'extra H ms':>11} {'H / step':>9}")
H = {}
for name, by_w in rates.items():
    if name not in K:
        continue
    C = K[name] / by_w[1]
    for w in sorted(by_w):
        t = w * K[name] / by_w[w]
        H[(name, w)] = t - C
        print(f"{name:32s} {w:2d} {t * 1e3:9.3f} {C * 1e3:8.3f} {(t - C) * 1e3:11.3f} {100 * (t - C) / t:8.0f} %")
n1, n2 = list(K)
print(f"\noverhead at 4 GPUs: run 1 {H[(n1, 4)] * 1e3:.1f} ms, run 2 {H[(n2, 4)] * 1e3:.1f} ms "
      f"(ratio {H[(n2, 4)] / H[(n1, 4)]:.2f}) although run 2 does {K[n2] // K[n1]}x the tokens per step")

# %% [markdown]
# **What to notice.** The overhead per step is nearly the same in both runs. In run 1 it is most of the step; in run 2
# the larger local compute hides it better. So: give each GPU enough work per step before adding GPUs. (The chapter
# labels the split into compute and overhead a model, not a measurement; a profiler did not separate them.)

# %% [markdown]
# ## 4. A tiny hyperparameter sweep, read honestly
#
# A **sweep** runs a family of configurations that differ in a few settings. Here: learning rate × seed. The loop below
# does what the chapter's `sweep.py` does, with two differences: it calls `run_experiment.train(config)` in this
# process instead of starting a subprocess, and its runs go to the temporary folder.
#
# Each run creates the chapter's **run directory**: `config.json`, `metrics.jsonl`, `log.txt`, `env.txt`, `ckpt/` and,
# when it finishes, `done.json`. The results table is built by reading those files back, not from variables in memory.
#
# **Say it aloud:** "For each learning rate, for each seed: one run, one folder, one `done.json`."
#
# **Predict first:** which learning rate wins after 200 steps? Will the winner be the same for every seed?

# %%
lrs = [0.0003, 0.001, 0.003]                   # <- edit me
seeds = [0, 1, 2]                              # <- edit me
steps = 200                                    # <- edit me (200 is the chapter's sweep budget)

t0 = time.perf_counter()
for lr in lrs:
    for s in seeds:
        cfg = ExperimentConfig(name=f"sweep-lr{lr:g}-s{s}", device=DEV, bf16=False, steps=steps, lr=lr, seed=s)
        with contextlib.redirect_stdout(io.StringIO()):       # train() prints one JSON line per evaluation
            run_experiment.train(cfg)
print(f"{len(lrs) * len(seeds)} runs of {steps} steps in {time.perf_counter() - t0:.1f} s on {DEV}")

one = SCRATCH / f"sweep-lr{lrs[0]:g}-s{seeds[0]}"
print(f"\none run directory ({one.name}):", sorted(p.name for p in one.iterdir()))
print("its config.json differs from the defaults in:",
      {k: v for k, v in json.loads((one / "config.json").read_text()).items() if v != asdict(ExperimentConfig())[k]})
print("last line of its metrics.jsonl:", (one / "metrics.jsonl").read_text().splitlines()[-1][:150], "...")

# %% [markdown]
# ### 4.1 The results table
#
# The cell reads `done.json` (the best validation loss) of every run and prints one row per learning rate: each seed's
# value, the **mean**, and the **sample standard deviation** (`statistics.stdev`, which divides by `seeds − 1`).
#
# **Say it aloud:** "Mean plus or minus the sample standard deviation over the seeds."
#
# **Predict first:** is the gap between the best and the second-best learning rate larger than the spread between
# seeds?

# %%
results = {lr: [json.loads((SCRATCH / f"sweep-lr{lr:g}-s{s}" / "done.json").read_text())["best_val"] for s in seeds]
           for lr in lrs}
print(f"best validation loss (nats per character) after {steps} steps; lower is better")
print(f"{'lr':>8} " + " ".join(f"{'seed ' + str(s):>8}" for s in seeds) + f" {'mean':>8} {'std':>7}")
summary = {}
for lr, vals in results.items():
    summary[lr] = (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0)
    print(f"{lr:8g} " + " ".join(f"{v:8.4f}" for v in vals) + f" {summary[lr][0]:8.4f} {summary[lr][1]:7.4f}")

ranked = sorted(summary, key=lambda lr: summary[lr][0])
best_lr, second = ranked[0], ranked[1]
gap = summary[second][0] - summary[best_lr][0]
noise = max(summary[best_lr][1], summary[second][1])
print(f"\nbest mean: lr = {best_lr:g}; second: lr = {second:g}; gap between their means = {gap:.4f}")
print(f"largest seed std of those two = {noise:.4f}; gap / std = {gap / noise:.1f}")
winners = [min(lrs, key=lambda lr: results[lr][i]) for i in range(len(seeds))]
print("winner for each seed taken alone:", {s: w for s, w in zip(seeds, winners)})

# %% [markdown]
# ### 4.2 An honest plot
#
# Three rules for the picture.
#
# 1. Show **every run** as a dot, not only the mean.
# 2. Error bars are the **seed standard deviation**, and the caption says so and says how many seeds.
# 3. Learning rates are spaced by ratio, so the x-axis is **logarithmic**.
#
# **Predict first:** will the error bars of neighbouring learning rates overlap?

# %%
fig, ax = plt.subplots(figsize=(6, 3.4))
for lr in lrs:
    ax.scatter([lr] * len(seeds), results[lr], color="#4878a8", alpha=0.6, zorder=3)
ax.errorbar(lrs, [summary[lr][0] for lr in lrs], yerr=[summary[lr][1] for lr in lrs], color="#c44e52",
            marker="_", markersize=14, capsize=5, linestyle=":", label=f"mean ± sample std over {len(seeds)} seeds")
ax.set_xscale("log"); ax.set_xticks(lrs); ax.set_xticklabels([f"{lr:g}" for lr in lrs])
ax.set(xlabel="learning rate (log scale)", ylabel="best validation loss (nats/char)",
       title=f"lab GPT ({tiny_gpt().num_params():,} params), {steps} steps, CPU fp32; dots = single runs")
ax.title.set_fontsize(9); ax.legend(fontsize=8); ax.grid(alpha=0.25)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Read the last three printed lines of section 4.1 next to the plot. A claim "learning rate X is
# best" is supported when the gap is several seed standard deviations and every seed alone picks the same winner. The
# claim is still limited: one model size, one budget of steps, three seeds, and the validation set (not a test set).

# %% [markdown]
# ### 4.3 Compare with the recorded sweeps
#
# Two records exist for the same sweep with seed 0 and 200 steps.
#
# - The chapter's table: run on the Spark's GPU in bf16, with the earlier (v1) batch sampler.
# - The sampler-v2 validation record (`runs/sampler_v2_20261009/REPORT.md`): CPU fp32 with the current sampler, the
#   same configuration this notebook runs.
#
# The cell reads both and prints them next to this notebook's seed-0 column. It needs `steps = 200` and seed 0 in the
# sweep above; otherwise it says so.
#
# **Predict first:** should this notebook's numbers equal the CPU record to four decimals? The Spark record?

# %%
chapter_block = next(b for b in re.findall(r"```[a-z]*\n(.*?)```", CHAPTER.read_text(encoding="utf-8"), flags=re.S)
                     if b.startswith("lr       seed best_val seconds"))
spark = {float(l.split()[0]): float(l.split()[2]) for l in chapter_block.splitlines()[1:]}
v2 = {}
for line in (ROOT / "runs" / "sampler_v2_20261009" / "REPORT.md").read_text(encoding="utf-8").splitlines():
    c = [x.strip() for x in line.strip("|").split("|")]
    if len(c) == 6 and c[0] == "Ch36 sweep" and c[1] == "cpu/fp32" and c[2] == "0":
        v2[float(c[3])] = float(c[5].split("/")[0])

if steps == 200 and 0 in seeds:
    print(f"{'lr':>8} {'this notebook':>14} {'CPU fp32 record (v2)':>21} {'difference':>11} {'Spark bf16 (chapter, v1)':>25}")
    for lr in lrs:
        mine = results[lr][seeds.index(0)]
        rec = v2.get(lr)
        print(f"{lr:8g} {mine:14.4f} " + (f"{rec:21.4f} {abs(mine - rec):11.1e}" if rec else f"{'-':>21} {'-':>11}")
              + (f" {spark[lr]:25.4f}" if lr in spark else f" {'-':>25}"))
    print("\nranking here      :", sorted(lrs, key=lambda lr: results[lr][seeds.index(0)]))
    print("ranking CPU record:", sorted(v2, key=v2.get))
    print("ranking Spark     :", sorted(spark, key=spark.get))
else:
    print("the records are for steps = 200 and seed 0; set those in the sweep cell to compare")

# %% [markdown]
# **What to notice.** Same code, same seed, same device type and precision: the CPU numbers should agree closely (a
# different PyTorch version can change the last digits). The Spark column differs in value, because the sampler, the
# device and the precision all differ, but the **ranking** of the learning rates is the comparison that matters for a
# sweep.

# %% [markdown]
# ## Try it
#
# Write your prediction before you run each answer cell.
#
# ### Try it 1: change the accumulation count
#
# Keep 16 sequences in total. Compare `micro = 8, accum = 2` and `micro = 2, accum = 8` with the full batch. Predict:
# does the relative error grow with more, smaller micro-batches? And the wrong-sum control's ratio?

# %%
# Worked answer 1
for m, a in [(8, 2), (4, 4), (2, 8), (1, 16)]:          # <- edit me (m * a is the full batch)
    ok, rel, _, _ = accumulation_check(0, m, a, 64)
    _, _, _, ratio = accumulation_check(0, m, a, 64, divide=False)
    print(f"micro {m:2d} x accum {a:2d}: matched {ok}, relative L2 error {rel:.2e}, wrong-sum ratio {ratio:.3f}")
print("The error stays at fp32 rounding level for every split; the control's ratio is always the accumulation count.")

# %% [markdown]
# ### Try it 2: plan an update of 6,000 tokens
#
# One GPU fits `B = 8` sequences of `T = 64` tokens. You want about 6,000 tokens per update. Predict `A`, and the
# token count you will actually get and must record.

# %%
# Worked answer 2
B2, T2, want = 8, 64, 6000                     # <- edit me
per_micro = B2 * T2
a_floor, rest = divmod(want, per_micro)
print(f"one micro-batch = {B2} x {T2} = {per_micro} tokens; {want} / {per_micro} = {want / per_micro:.2f}")
for a in (a_floor, a_floor + 1):
    print(f"  accum = {a:2d} -> {a * per_micro} tokens per update ({100 * (a * per_micro - want) / want:+.1f} % vs the target)")
print(f"There is no exact answer (remainder {rest}). Pick one and write its real token count in the configuration.")

# %% [markdown]
# ### Try it 3: what throughput would 80 % efficiency need?
#
# Use run 1's one-GPU rate. Predict the four-GPU tokens per second that would give an efficiency of 0.8. How does the
# measured four-GPU rate compare?

# %%
# Worked answer 3
R1 = rates[n1][1]
target_eff, Wt = 0.8, 4                        # <- edit me
needed = target_eff * Wt * R1
print(f"R_1 = {R1:,.0f} tok/s; efficiency {target_eff} at W = {Wt} needs R_W = {target_eff} * {Wt} * {R1:,.0f} = {needed:,.0f} tok/s")
print(f"measured R_4 = {rates[n1][4]:,.0f} tok/s = {100 * rates[n1][4] / needed:.0f} % of that; "
      f"efficiency {rates[n1][4] / (4 * R1):.3f}")

# %% [markdown]
# ### Try it 4: would one seed have told the same story?
#
# Use the sweep results. For each seed alone, rank the learning rates. Then compute the gap between the two best
# learning rates for each seed. Predict: is the smallest single-seed gap still larger than the seed spread?

# %%
# Worked answer 4
for i, s in enumerate(seeds):
    order = sorted(lrs, key=lambda lr: results[lr][i])
    print(f"seed {s}: ranking {order}, gap between best two = {results[order[1]][i] - results[order[0]][i]:.4f}")
spread = {lr: max(v) - min(v) for lr, v in results.items()}
print("range across seeds for each learning rate:", {f"{lr:g}": round(v, 4) for lr, v in spread.items()})
print("If every seed gives the same ranking and the gaps exceed the ranges, one seed would have been enough THIS time.")
print("You only know that because you ran three.")

# %% [markdown]
# ## Clean up
#
# The run folders were scratch. The cell deletes the temporary folder and shows that it is gone.

# %%
shutil.rmtree(SCRATCH)
print("temporary run folder removed:", not SCRATCH.exists())

# %% [markdown]
# ## Where to go next
#
# - The chapter's `🔬 Do` section runs the accumulation gate with `code/research/experiments/ch36_accumulation.py`,
#   including bf16 on the Spark.
# - `python -m nvidia.sweep` is the real sweep driver: one subprocess per run, skip-if-done, resume-if-interrupted.
#   Set `EXPERIMENT_ROOT` to your own folder first, as this notebook did.
# - The real two-process DDP check uses `torchrun` (§36.7); this notebook's section 2 is the same arithmetic in one
#   process.
