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
# # Notebook 32: Profiling and optimisation, on a model small enough to hold in your head
#
# Companion to [Chapter 32: Profiling and optimizing training and inference on the GPU](../tutorial/32_profiling_and_optimization.md).
# The model, the training step and the timer come from the chapter's shared file `code/nvidia/ch32_common.py`
# (imported, not copied). The chapter measures on the DGX Spark; this notebook runs the same method on whatever device
# is here and says which.
#
# The method has four moves, and the notebook does each one:
#
# 1. **Time** a training step honestly (warm up, synchronise, repeat).
# 2. **Profile** it with `torch.profiler` and read the table line by line.
# 3. **Find the slow operator** in a function that is slow on purpose, fix it, and measure before and after with
#    repeats and a noise check.
# 4. **Sweep the batch size** and read the throughput curve.
#
# **Two paths.** `nbhelpers.device()` picks `cuda` on the Spark and `cpu` here. On a GPU the profiler also records CUDA
# time and the model runs under bf16 autocast, as in the chapter. On a CPU the profiler records CPU time only, and the
# batch-sweep cell also shows the chapter's recorded Spark sweep for comparison.
#
# **What you can tinker with**
# - the batch size `B` and context length `T` of the profiled step
# - how many rows of the profiler table are read aloud
# - the size of the input to the deliberately slow function, and the number of timing repeats
# - the list of batch sizes in the sweep
#
# **Run time:** about 20 seconds on 4 CPU threads.

# %% [markdown]
# ## 0. Setup
#
# The cell imports the chapter's shared module as `c32` and builds the chapter's smallest preset. `c32.build` wants an
# object with the command-line fields (`config`, `batch`, `block`, `data`, `seed`); a `SimpleNamespace` plays that role.
#
# It also defines `recorded_block(marker)`, which returns the fenced output block of the chapter that contains
# `marker`. The CPU path uses it to show what the Spark printed. The last helper, `quiet_backend()`, hides two log
# lines that the profiler's backend prints each time it starts and stops; they are not measurements.
#
# **Say it aloud:** "B is sequences per step, T is tokens per sequence, so one step processes B times T tokens."
#
# **Predict first:** with `B = 8` and `T = 64`, how many tokens does one step process?

# %%
import contextlib
import os
import re
import statistics
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, ".")
sys.path.insert(0, "../code/nvidia")

import matplotlib.pyplot as plt
import torch
from torch.profiler import ProfilerActivity, profile, record_function

import ch32_common as c32
from nbhelpers import CODE, device, scaled

# %matplotlib inline
torch.set_num_threads(4)

DEV = device()
ON_GPU = DEV == "cuda"
CHAPTER = CODE.parent / "tutorial" / "32_profiling_and_optimization.md"


def recorded_block(marker):
    """The fenced code block of the chapter that contains `marker` (the Spark's recorded output)."""
    for block in re.findall(r"```[a-z]*\n(.*?)```", CHAPTER.read_text(encoding="utf-8"), flags=re.S):
        if marker in block:
            return block.rstrip("\n")
    raise LookupError(f"no fenced block in {CHAPTER.name} contains {marker!r}")


@contextlib.contextmanager
def quiet_backend():
    """The profiler's C++ backend writes 'profiler_start / profiler_stop' log lines (with a timestamp) to the
    process's stderr. They carry no measurement, so this sends the C-level stderr to /dev/null for the block."""
    saved, devnull = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


B, T = 8, 64                                   # <- edit me: sequences per step, tokens per sequence
args = SimpleNamespace(config="1.1M", batch=B, block=T, data=str(c32.DEFAULT_TXT), seed=0)
model, train_ids, cfg, preset = c32.build(args, DEV)
opt = c32.make_opt(model)
ctx = c32.autocast_ctx(DEV, bf16=ON_GPU)       # bf16 autocast on a GPU (as in the chapter), fp32 on a CPU
gen = torch.Generator().manual_seed(0)
model.train()


def one_step(batch=B, block=T):
    """One full training step: fetch a batch, move it to the device, run the chapter's train_step."""
    x, y = c32.get_batch_cpu(train_ids, block, batch, generator=gen)
    x, y = x.to(DEV), y.to(DEV)
    return c32.train_step(model, opt, x, y, ctx)


print(f"PATH THAT RUNS: {DEV}" + (" (CUDA profiling + bf16 autocast)" if ON_GPU else " (CPU profiling, fp32)"))
print(f"model: preset {args.config}, {model.num_params():,} parameters, {cfg.n_layers} blocks, d_model {cfg.d_model}")
print(f"one step = B x T = {B} x {T} = {B * T:,} tokens")
print("first loss:", round(float(one_step()), 3))

# %% [markdown]
# **What to notice.** The first loss is close to `ln(vocabulary size)`: an untrained model guesses uniformly. The step
# function returns the loss as a tensor; `float(...)` here is a deliberate wait for the value (on a GPU it is a
# synchronisation point, see Notebook 31).

# %% [markdown]
# ## 1. Time one step honestly
#
# `c32.time_steps(step_fn, steps, warmup, device)` is the chapter's timer. Read its four moves in the source:
# run `warmup` steps untimed, synchronise, time `steps` steps, synchronise, divide.
#
# One timing is one sample. The cell takes `repeats` samples and reports the median and the spread. The **median** is
# the middle value; it ignores one unlucky slow sample.
#
# **Say it aloud:** "Milliseconds per step, median of the repeats; tokens per second equals tokens per step divided by
# seconds per step."
#
# **Predict first:** will the repeats agree to within one percent, ten percent, or fifty percent?

# %%
repeats = 5                                    # <- edit me


def sample_ms(step_fn, repeats=repeats, steps=3, warmup=1):
    """`repeats` independent timings (ms per step) with the chapter's timer."""
    return [c32.time_steps(step_fn, steps, warmup, DEV) for _ in range(repeats)]


def describe(samples):
    med = statistics.median(samples)
    return f"median {med:8.2f} ms  (min {min(samples):.2f}, max {max(samples):.2f}, spread {100 * (max(samples) - min(samples)) / med:.0f} % of the median)"


step_ms = sample_ms(one_step)
med = statistics.median(step_ms)
print("samples (ms/step):", [round(s, 2) for s in step_ms])
print(describe(step_ms))
print(f"throughput = {B * T} tokens / {med / 1e3:.4f} s = {B * T / (med / 1e3):,.0f} tokens per second")

# %% [markdown]
# **What to notice.** The spread printed above is the **noise floor** of this measurement on this machine. A later
# "improvement" smaller than that spread is not an improvement you can claim.

# %% [markdown]
# ## 2. `torch.profiler`: record three steps
#
# A timer says how long. A profiler says **where**. `torch.profiler.profile` records every PyTorch operator call
# between `with profile(...)` and the end of the block: its name, how often it ran and how long it took.
#
# - `activities`: what to record. `ProfilerActivity.CPU` always; `ProfilerActivity.CUDA` too when a GPU is present.
# - `record_function("name")`: a label you put around your own code. `c32.train_step` already labels its five phases
#   `1_forward` … `5_optimizer`.
#
# The cell warms up, records `active` steps and prints the table sorted by **self** time.
#
# **Say it aloud:** "Profile the CPU activity, and the CUDA activity if there is a GPU, for three steps."
#
# **Predict first:** which kind of operator will be at the top for a Transformer: matrix multiply, softmax, or the
# optimizer update?

# %%
active = 3                                     # <- edit me: steps recorded
activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if ON_GPU else [])

one_step(); one_step()                         # warm-up outside the profiler
with quiet_backend(), profile(activities=activities) as prof:
    for _ in range(active):
        one_step()
c32.sync(DEV)

ka = prof.key_averages()
sort_by = "self_cuda_time_total" if ON_GPU else "self_cpu_time_total"
print(f"key_averages().table(sort_by='{sort_by}', row_limit=12): totals over {active} steps on {DEV}\n")
print(ka.table(sort_by=sort_by, row_limit=12, max_name_column_width=44))

# %% [markdown]
# ### 2.1 What the columns mean
#
# | Column | Meaning |
# |---|---|
# | `Name` | the operator (`aten::…` is PyTorch's C++ tensor library) or one of your labels |
# | `Self CPU` | time spent **inside this operator itself**, not in operators it called |
# | `CPU total` | time from entry to exit, **including** everything it called |
# | `CPU time avg` | `CPU total` divided by the number of calls |
# | `# of Calls` | how many times it ran in the recorded window |
#
# On a GPU there are also `Self CUDA` and `CUDA total`: the same two ideas for time on the GPU.
#
# The self/total difference is the thing to get right. The next cell shows it on one operator, `aten::linear`. A
# linear layer is a wrapper: it calls a matrix multiply and an add. So its **total** is large and its **self** is tiny.
#
# **Say it aloud:** "Self time is mine alone; total time is mine plus my children's."
#
# **Predict first:** if you add up the *total* column over all rows, do you get the real run time? What about the
# *self* column?

# %%
by_name = {e.key: e for e in ka}
lin = by_name["aten::linear"]
print(f"aten::linear: {lin.count} calls, self {lin.self_cpu_time_total / 1e3:.2f} ms, total {lin.cpu_time_total / 1e3:.2f} ms")
print(f"  -> {100 * lin.self_cpu_time_total / lin.cpu_time_total:.1f} % of its total is its own; the rest belongs to operators it calls")

self_sum = sum(e.self_cpu_time_total for e in ka) / 1e3
total_sum = sum(e.cpu_time_total for e in ka) / 1e3
print(f"\nsum of the SELF column : {self_sum:9.1f} ms  = the table's 'Self CPU time total' (each microsecond counted once)")
print(f"sum of the TOTAL column: {total_sum:9.1f} ms  = {total_sum / self_sum:.1f}x too large (nested calls counted again and again)")

# %% [markdown]
# **What to notice.** Only the self column adds up to the run time. Sort by self time to find **where the work is**;
# read total time to see **which high-level call it belongs to**.

# %% [markdown]
# ### 2.2 Read the table line by line
#
# The cell takes the top rows by self time and prints one sentence for each: its share of the run, its calls per step,
# its cost per call, and what the operator does. The glossary covers the operators a small Transformer uses.
#
# **Say it aloud (for each row):** "Operator, so many percent of self time, so many calls per step, so many
# microseconds per call."
#
# **Predict first:** is the top row expensive because each call is slow, or because there are many calls?

# %%
GLOSSARY = {
    "aten::addmm": "matrix multiply plus bias: the body of an nn.Linear on 2-D input",
    "aten::mm": "plain matrix multiply (2-D); also used by the backward of a linear layer",
    "aten::matmul": "batched matrix multiply: Q K^T and A V in attention",
    "aten::bmm": "batched matrix multiply on 3-D tensors",
    "aten::linear": "wrapper for nn.Linear (calls a matrix multiply)",
    "aten::mul": "element-wise multiply (RoPE rotation, gating, norms, gradients)",
    "aten::mul_": "in-place element-wise multiply (optimizer, gradient clipping)",
    "aten::add": "element-wise add (residual connections)",
    "aten::add_": "in-place add (gradient accumulation, optimizer)",
    "aten::sub": "element-wise subtract",
    "aten::div": "element-wise divide",
    "aten::div_": "in-place element-wise divide",
    "aten::as_strided": "make a view with a given shape and stride (no copy)",
    "aten::empty_strided": "allocate memory with a given layout",
    "aten::item": "read one number out to Python",
    "aten::_local_scalar_dense": "the copy behind .item()",
    "aten::copy_": "copy numbers from one tensor to another (dtype casts, .to, stack, reshape that cannot be a view)",
    "aten::_softmax": "softmax over the last axis: attention weights",
    "aten::_softmax_backward_data": "backward of softmax",
    "aten::_log_softmax": "log-softmax inside the cross-entropy loss",
    "aten::masked_fill": "write -inf above the diagonal: the causal mask",
    "aten::masked_fill_": "in-place causal mask",
    "aten::silu": "SiLU activation in the feed-forward block",
    "aten::sigmoid": "sigmoid (part of SiLU and its backward)",
    "aten::pow": "element-wise power (RMSNorm)",
    "aten::rsqrt": "1/sqrt(x) (RMSNorm)",
    "aten::sqrt": "square root (Adam's denominator)",
    "aten::mean": "mean over an axis",
    "aten::sum": "sum over an axis",
    "aten::lerp_": "Adam's first-moment update m = b1*m + (1-b1)*g",
    "aten::addcmul_": "Adam's second-moment update v = b2*v + (1-b2)*g*g",
    "aten::addcdiv_": "Adam's parameter update p -= lr * m / (sqrt(v) + eps)",
    "aten::cat": "concatenate tensors",
    "aten::stack": "stack the batch's sequences into one tensor (data loading)",
    "aten::index": "advanced indexing (embedding lookups, batch selection)",
    "aten::embedding": "token-embedding lookup",
    "aten::repeat_interleave": "copy each KV head for its group of query heads (grouped-query attention)",
    "aten::linalg_vector_norm": "a vector norm (gradient clipping)",
    "aten::clone": "allocate and copy",
    "aten::contiguous": "copy into contiguous memory",
    "aten::neg": "negate",
    "aten::fill_": "fill with a constant",
    "aten::zeros": "allocate zeros",
    "aten::empty": "allocate memory",
    "aten::to": "wrapper for device/dtype conversion",
    "aten::_to_copy": "device/dtype conversion that needs a copy",
    "aten::select": "pick one index along an axis (a view, no copy)",
    "aten::std": "standard deviation",
    "aten::var": "variance",
}


def explain(name):
    if name in GLOSSARY:
        return GLOSSARY[name]
    if name.endswith("Backward0") or "evaluate_function" in name:
        return "autograd bookkeeping for the backward of the named operator"
    if name.startswith("Optimizer"):
        return "the optimizer's step: Python-side loop over parameters"
    if name[0].isdigit():
        return "a record_function label; its SELF time is Python and autograd-engine time between operator calls"
    return "(not in this notebook's glossary: look the name up in the PyTorch docs)"


rows_to_read = 8                               # <- edit me
total_self = sum(e.self_cpu_time_total for e in ka)
top = sorted(ka, key=lambda e: -e.self_cpu_time_total)[:rows_to_read]
for rank, e in enumerate(top, 1):
    share = 100 * e.self_cpu_time_total / total_self
    print(f"{rank}. {e.key}\n   {share:5.1f} % of self CPU time | {e.count / active:6.0f} calls per step | "
          f"{e.self_cpu_time_total / e.count:8.1f} us per call\n   what it is: {explain(e.key)}")
covered = 100 * sum(e.self_cpu_time_total for e in top) / total_self
print(f"\nthese {rows_to_read} rows cover {covered:.0f} % of the self CPU time; {len(ka)} distinct rows exist in total")

# %% [markdown]
# **What to notice.** Two different reasons put a row near the top: a few **expensive** calls (large microseconds per
# call: real arithmetic such as matrix multiplies), or very **many cheap** calls (small microseconds per call:
# overhead). The chapter's §32.1 calls the second regime overhead-bound, and the fix is different: fewer calls, not
# faster arithmetic.

# %% [markdown]
# ### 2.3 Time per phase
#
# The five labels inside `c32.train_step` split one step into forward, loss, backward, gradient clipping and optimizer.
# The cell reads their **total** time (a label contains everything inside it) and plots the shares.
#
# **Say it aloud:** "Forward, loss, backward, clip, optimizer: five phases, their totals add up to one step."
#
# **Predict first:** backward does roughly twice the arithmetic of forward (Chapter 22.5). Is the backward bar about
# twice the forward bar?

# %%
PHASES = ["1_forward", "2_loss", "3_backward", "4_clip", "5_optimizer"]
cpu_only = [e for e in ka if e.key in PHASES and e.device_type == torch.autograd.DeviceType.CPU]
phase_ms = {e.key: e.cpu_time_total / active / 1e3 for e in sorted(cpu_only, key=lambda e: e.key)}
step_total = sum(phase_ms.values())
for name, ms in phase_ms.items():
    print(f"  {name:12s} {ms:8.2f} ms per step  {100 * ms / step_total:5.1f} %")
print(f"  {'sum':12s} {step_total:8.2f} ms per step (the timer in section 1 said {med:.2f} ms; the profiler adds overhead)")
print(f"  backward / forward = {phase_ms['3_backward'] / phase_ms['1_forward']:.2f}")

fig, ax = plt.subplots(figsize=(6, 2.6))
ax.bar(list(phase_ms), list(phase_ms.values()), color="#4878a8")
ax.set_ylabel("CPU ms per step"); ax.set_title(f"time per phase on {DEV} (B={B}, T={T})", fontsize=10)
plt.tight_layout(); plt.show()
if ON_GPU:
    print("GPU path: these are host-side times. On a GPU the host time of a phase is the time to LAUNCH its kernels;")
    print("the chapter's section 32.4 reads the CUDA columns of the table printed above for time on the GPU.")

# %% [markdown]
# **What to notice.** The profiler's sum is a little larger than the plain timer: recording every call costs time.
# Use the profiler for **shares** and the plain timer for **absolute** numbers.

# %% [markdown]
# ## 3. Find the slow operator in a deliberately slow function
#
# `featurize_slow(x)` has three labelled stages:
#
# - **A** a matrix multiply (`x @ W`);
# - **B** normalise every row to mean 0 and standard deviation 1, written as a Python loop over the rows;
# - **C** a softmax.
#
# One stage is much slower than it needs to be. Do not guess from reading the code: profile it.
#
# **Say it aloud:** "For each row: subtract the row's mean, divide by the row's standard deviation."
#
# **Predict first:** which stage takes the most time? Write A, B or C.

# %%
rows, width = 2000, 64                         # <- edit me: input size
torch.manual_seed(0)
X = torch.randn(rows, width, device=DEV)
W = torch.randn(width, width, device=DEV) / width**0.5


def featurize_slow(x):
    with record_function("A_matmul"):
        h = x @ W
    with record_function("B_normalize_rows"):
        out = torch.empty_like(h)
        for i in range(h.shape[0]):                       # one row at a time
            row = h[i]
            out[i] = (row - row.mean()) / row.std()
    with record_function("C_softmax"):
        return torch.softmax(out, dim=-1)


featurize_slow(X)                              # warm-up
with quiet_backend(), profile(activities=activities) as prof_slow:
    y_slow = featurize_slow(X)
c32.sync(DEV)
ka_slow = prof_slow.key_averages()
print(ka_slow.table(sort_by="self_cpu_time_total", row_limit=10, max_name_column_width=30))

# %% [markdown]
# ### 3.1 Read the evidence
#
# Two questions, answered from the profile and not from intuition.
#
# 1. Which **stage** holds the time? Read the *total* of the three labels.
# 2. Inside that stage, which **operators** run, how often, and how long is one call?
#
# **Predict first:** how many times does `aten::std` run? (Look at the loop.)

# %%
stage = {e.key: e.cpu_time_total / 1e3 for e in ka_slow if e.key[:2] in ("A_", "B_", "C_")
         and e.device_type == torch.autograd.DeviceType.CPU}
whole = sum(stage.values())
for name in sorted(stage):
    print(f"  {name:18s} {stage[name]:8.2f} ms  {100 * stage[name] / whole:5.1f} %")
p_slow = stage["B_normalize_rows"] / whole
print(f"\nstage B holds {100 * p_slow:.0f} % of the time. Operators that ran once per row or more ({rows} rows):")
for e in sorted(ka_slow, key=lambda e: -e.self_cpu_time_total):
    if e.count >= rows:
        print(f"  {e.key:14s} {e.count:6d} calls  {e.self_cpu_time_total / e.count:6.2f} us per call  "
              f"{e.self_cpu_time_total / 1e3:7.2f} ms self   {explain(e.key)}")
label_self = next(e for e in ka_slow if e.key == "B_normalize_rows").self_cpu_time_total / 1e3
print(f"  the label B_normalize_rows itself: {label_self:.2f} ms self = Python between the operator calls (the loop)")

# %% [markdown]
# **What to notice.** No single call is slow: read the `us per call` column. The stage is slow because it makes
# thousands of tiny calls, and each one pays Python and dispatch overhead. The number in the `# of Calls` column is the
# clue: it equals the number of rows. An operator count that scales with your **data size** is a loop to vectorise.

# %% [markdown]
# ### 3.2 The fix: one call for all rows
#
# `mean(dim=-1, keepdim=True)` computes every row's mean in one call. `keepdim=True` keeps the result as a column
# `(rows, 1)`, so it broadcasts against `(rows, width)`.
#
# First check that the fast version computes the **same thing**. A faster wrong answer is not an optimisation.
#
# **Say it aloud:** "Subtract each row's mean and divide by each row's standard deviation, for all rows at once."
#
# **Predict first:** will the two outputs be exactly equal, or equal up to rounding?

# %%
def featurize_fast(x):
    with record_function("A_matmul"):
        h = x @ W
    with record_function("B_normalize_rows"):
        out = (h - h.mean(dim=-1, keepdim=True)) / h.std(dim=-1, keepdim=True)
    with record_function("C_softmax"):
        return torch.softmax(out, dim=-1)


y_fast = featurize_fast(X)
print("same shape:", y_fast.shape == y_slow.shape)
print(f"largest absolute difference: {(y_fast - y_slow).abs().max().item():.2e}")
print("equal up to rounding (torch.allclose, atol=1e-6):", torch.allclose(y_fast, y_slow, atol=1e-6))

# %% [markdown]
# ### 3.3 Before and after, measured honestly
#
# Four rules for a claim of the form "it is k times faster".
#
# 1. **Warm up** both versions before timing.
# 2. **Repeat**: take several samples of each, and report the median with the range.
# 3. **Measure the noise**: time the *same* function against itself (an A/A test). Its "speed-up" should be 1. How far
#    it is from 1 tells you how small a difference you can trust.
# 4. **Synchronise** before starting and before stopping the clock (it matters on a GPU; it is free on a CPU).
#
# **Say it aloud:** "Speed-up equals the median time before, divided by the median time after."
#
# **Predict first:** stage B held most of the time. Is the speed-up of the *whole function* closer to 2, 10 or 100?

# %%
repeats = 7                                    # <- edit me


def time_fn(fn, repeats=repeats, inner=3, warmup=2):
    """`repeats` samples of the mean time of `inner` calls, in ms, after a warm-up."""
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(repeats):
        c32.sync(DEV)
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        c32.sync(DEV)
        out.append((time.perf_counter() - t0) * 1e3 / inner)
    return out


slow_a = time_fn(lambda: featurize_slow(X))
slow_b = time_fn(lambda: featurize_slow(X))    # the same function again: the A/A test
fast = time_fn(lambda: featurize_fast(X), inner=30)

med_slow, med_slow_b, med_fast = (statistics.median(s) for s in (slow_a, slow_b, fast))
print("before (slow)  :", describe(slow_a))
print("before, again  :", describe(slow_b))
print("after  (fast)  :", describe(fast))
aa = med_slow / med_slow_b
print(f"\nA/A test: slow vs slow 'speed-up' = {aa:.3f}  -> differences below about {100 * abs(aa - 1):.1f} % are noise here")
speedup = med_slow / med_fast
print(f"speed-up of the whole function = {med_slow:.2f} / {med_fast:.3f} = {speedup:.0f}x "
      f"(worst case {min(slow_a) / max(fast):.0f}x, best case {max(slow_a) / min(fast):.0f}x)")

fig, ax = plt.subplots(figsize=(6, 2.8))
for i, (label, s) in enumerate([("slow", slow_a), ("slow again", slow_b), ("fast", fast)]):
    ax.scatter([i] * len(s), s, color="#4878a8", alpha=0.7)
    ax.hlines(statistics.median(s), i - 0.25, i + 0.25, color="#c44e52")
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["slow", "slow again (A/A)", "fast"])
ax.set_yscale("log"); ax.set_ylabel("ms per call (log scale)")
ax.set_title("every repeat (dots) and the median (line)", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 3.4 Could you have predicted the speed-up? Amdahl's law
#
# If a fraction `p` of the time is in the part you speed up, and that part becomes `k` times faster, the whole becomes
#
# `speed-up = 1 / ((1 - p) + p / k)`.
#
# Even with `k` infinite the speed-up cannot exceed `1 / (1 - p)`: the part you did not touch remains. The cell takes
# `p` from the profile of the slow version and compares the ceiling with the measured speed-up.
#
# **Say it aloud:** "One over, one minus p, plus p over k."
#
# **Predict first:** with `p = 0.9` and `k` infinite, what is the ceiling?

# %%
def amdahl(p, k):
    return 1 / ((1 - p) + p / k)


print(f"p (share of stage B in the profile of the slow version) = {p_slow:.4f}")
for k in (2, 10, 100, float("inf")):
    print(f"  stage B made {k:>5}x faster -> whole function {amdahl(p_slow, k):7.1f}x faster")
print(f"measured speed-up of the whole function: {speedup:.0f}x")
print(f"textbook example: p = 0.9, k = infinity -> ceiling {amdahl(0.9, float('inf')):.0f}x")
print("(The profile's p includes profiler overhead on every tiny call, so p from the profile is a little too high;")
print(" treat the ceiling as approximate.)")

# %% [markdown]
# **What to notice.** The profile told you where to work (stage B) and how much there was to gain at most. After the
# fix, profile again: a different stage is now on top, and the same reasoning starts over.

# %% [markdown]
# ## 4. Batch size and throughput
#
# Throughput is tokens per second: `B × T / seconds per step`. The chapter's §32.2 sweeps the batch size and reads the
# shape of the curve:
#
# - step time **flat** while the batch grows → the step is overhead-bound, and tokens per second grow for free;
# - step time **proportional** to the batch → the hardware is saturated, and tokens per second stay flat.
#
# The cell times the training step at each batch size (median of 3 samples) on this device.
#
# **Say it aloud:** "Tokens per second equals batch times context length, divided by seconds per step."
#
# **Predict first:** when the batch doubles, does the step time double on this machine?

# %%
batches = [1, 2, 4, 8, 16, 32]                 # <- edit me
if ON_GPU:
    batches = batches + [64, 128]
    print("GPU path: the sweep also runs batch 64 and 128")

sweep = []
for bsz in batches:
    s = sample_ms(lambda: one_step(batch=bsz), repeats=3, steps=2, warmup=1)
    ms = statistics.median(s)
    sweep.append((bsz, ms, min(s), max(s), bsz * T / (ms / 1e3)))
print(f"device {DEV}, T = {T}")
print(f"{'batch':>6} {'tokens':>7} {'ms/step':>9} {'tok/s':>10} {'time vs previous':>18} {'tok/s vs previous':>18}")
for i, (bsz, ms, lo, hi, tps) in enumerate(sweep):
    rel = f"{ms / sweep[i - 1][1]:.2f}x" if i else "-"
    rel_t = f"{tps / sweep[i - 1][4]:.2f}x" if i else "-"
    print(f"{bsz:6d} {bsz * T:7d} {ms:9.2f} {tps:10,.0f} {rel:>18} {rel_t:>18}")

recorded = None
if not ON_GPU:
    block = recorded_block("config 1.1M on cuda: tok/s vs batch")
    part = block.split("config 10M")[0]
    recorded = [(int(m.group(1)), float(m.group(2)), float(m.group(3).replace(",", "")))
                for m in re.finditer(r"batch\s+(\d+) \(.*?\)\s+([\d.]+) ms/step\s+([\d,]+) tok/s", part)]
    print("\nCPU path: the chapter's recorded Spark sweep for the same preset (T=128, bf16):\n" + part.rstrip())

fig, axes = plt.subplots(1, 2 if recorded else 1, figsize=(10 if recorded else 5.5, 3.2), squeeze=False)
ax = axes[0][0]
bs = [r[0] for r in sweep]
tps = [r[4] for r in sweep]
err = [[r[4] - r[0] * T / (r[3] / 1e3) for r in sweep], [r[0] * T / (r[2] / 1e3) - r[4] for r in sweep]]
ax.errorbar(bs, tps, yerr=err, marker="o", capsize=3, color="#4878a8")
ax.set_xscale("log", base=2); ax.set_xlabel("batch size"); ax.set_ylabel("tokens per second")
ax.set_title(f"this machine ({DEV}), T={T}: median, bars = min..max of 3", fontsize=9)
if recorded:
    ax = axes[0][1]
    ax.plot([r[0] for r in recorded], [r[2] for r in recorded], marker="o", color="#c44e52")
    ax.set_xscale("log", base=2); ax.set_xlabel("batch size"); ax.set_ylabel("tokens per second")
    ax.set_title("recorded on the Spark (from the chapter), T=128", fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 4.1 Read the curve with numbers
#
# The cell finds the best batch size on this machine and measures how far the first doubling is from "free".
# On the CPU path it does the same for the recorded Spark sweep.
#
# **Predict first:** on the Spark the step time barely moves over the first few batch sizes. What does that say about
# where the time goes at small batch?

# %%
best = max(sweep, key=lambda r: r[4])
print(f"this machine: best throughput {best[4]:,.0f} tok/s at batch {best[0]}; "
      f"batch {sweep[0][0]} -> {sweep[-1][0]} multiplies tokens by {sweep[-1][0] / sweep[0][0]:.0f} "
      f"and step time by {sweep[-1][1] / sweep[0][1]:.1f}")
if recorded:
    rbest = max(recorded, key=lambda r: r[2])
    r8, r32 = recorded[0], next(r for r in recorded if r[0] == 32)
    print(f"Spark (recorded): best {rbest[2]:,.0f} tok/s at batch {rbest[0]}; batch {r8[0]} -> {r32[0]} multiplies tokens by "
          f"{r32[0] / r8[0]:.0f} and step time by only {r32[1] / r8[1]:.2f} -> overhead-bound at small batch")
    print(f"Spark (recorded): from the best batch to batch {recorded[-1][0]} throughput falls to "
          f"{100 * recorded[-1][2] / rbest[2]:.0f} % of the best")

# %% [markdown]
# **What to notice.** A step has a fixed cost (Python, dispatch, kernel launches) and a cost per token. At small batch
# the fixed cost dominates and a bigger batch is nearly free. Once the per-token cost dominates, a bigger batch buys
# nothing. The first fix in the chapter's order (§32.13) is therefore: raise the batch until tokens per second stop
# growing.

# %% [markdown]
# ## Try it
#
# Write your prediction before you run each answer cell.
#
# ### Try it 1: double the context length
#
# Keep `B` fixed and time the step at a quarter, a half and the whole of `T`. Predict the ratio of step times. Attention costs grow with
# `T²`, the rest with `T`.

# %%
# Worked answer 1
prev = None
for block_len in (T // 4, T // 2, T):          # <- edit me (the model was built for at most T tokens)
    ms = statistics.median(sample_ms(lambda: one_step(block=block_len), repeats=3, steps=2))
    note = f"  ({ms / prev:.2f}x the previous)" if prev else ""
    print(f"T = {block_len:4d}: {ms:8.2f} ms/step, {B * block_len / (ms / 1e3):9,.0f} tok/s{note}")
    prev = ms
print("A ratio below 2 means part of the step is a fixed cost that does not grow with T.")
print("A ratio above 2 would mean the T^2 attention term dominates; compare with what you measured.")

# %% [markdown]
# ### Try it 2: profile inference instead of training
#
# Run only the forward pass under `torch.no_grad()` and profile it. Predict: which rows of the training table
# disappear? How does the time compare with the `1_forward` phase of training?

# %%
# Worked answer 2
x_inf, _ = c32.get_batch_cpu(train_ids, T, B, generator=gen)
x_inf = x_inf.to(DEV)
model.eval()
with torch.no_grad():
    model(x_inf)
    with quiet_backend(), profile(activities=activities) as prof_inf:
        for _ in range(active):
            with ctx:
                model(x_inf)
c32.sync(DEV)
model.train()
ka_inf = prof_inf.key_averages()
inf_ms = sum(e.self_cpu_time_total for e in ka_inf) / active / 1e3
names = {e.key for e in ka_inf}
print(f"inference forward: {inf_ms:.2f} ms per step; training 1_forward phase: {phase_ms['1_forward']:.2f} ms per step")
print("rows with 'Backward' in the name:", sum("Backward" in k for k in names), "| optimizer rows:",
      sum(k.startswith("Optimizer") for k in names))
print("top 3 by self time:", [e.key for e in sorted(ka_inf, key=lambda e: -e.self_cpu_time_total)[:3]])

# %% [markdown]
# ### Try it 3: how many repeats do you need?
#
# Take 15 samples of the step time. Compare the median of the first 3 with the median of all 15. Predict: does the
# median move by more than the A/A noise from section 3.3?

# %%
# Worked answer 3
many = sample_ms(one_step, repeats=15, steps=2)
m3, m15 = statistics.median(many[:3]), statistics.median(many)
print("15 samples (ms):", [round(v, 1) for v in many])
print(f"median of the first 3: {m3:.2f} ms; median of all 15: {m15:.2f} ms; difference {100 * abs(m3 - m15) / m15:.1f} %")
print(f"slowest sample is {max(many) / m15:.2f}x the median: one outlier barely moves a median, but it would move a mean "
      f"(mean = {statistics.mean(many):.2f} ms)")

# %% [markdown]
# ### Try it 4: fewer CPU threads
#
# `torch.set_num_threads(k)` sets how many CPU threads the arithmetic may use. Predict tokens per second at 1, 2 and 4
# threads. Is it proportional? (On the GPU path the arithmetic runs on the GPU, so expect almost no change.)

# %%
# Worked answer 4
for k in (1, 2, 4):                            # <- edit me
    torch.set_num_threads(k)
    ms = statistics.median(sample_ms(one_step, repeats=3, steps=2))
    print(f"{k} thread(s): {ms:8.2f} ms/step, {B * T / (ms / 1e3):9,.0f} tok/s")
torch.set_num_threads(4)
print("Less than proportional: only the large matrix multiplies split across threads; the per-call overhead does not.")
print("That is Amdahl's law again, with p = the share of time in work that can run in parallel.")

# %% [markdown]
# ## Where to go next
#
# - On the Spark, run the chapter's full profile: `python code/nvidia/profile_train.py --config 1.1M --out <a folder
#   of yours>` and read its CUDA columns with §32.4.
# - `code/nvidia/bench_optimizations.py sweep` is the chapter's batch sweep; this notebook's section 4 is the same
#   measurement at a smaller size.
# - `code/nvidia/optimize_checklist.md` lists the fixes in the order to try them.
