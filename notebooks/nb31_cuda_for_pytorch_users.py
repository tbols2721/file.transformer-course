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
# # Notebook 31: CUDA for PyTorch users, one small experiment at a time
#
# Companion to [Chapter 31: CUDA for PyTorch users](../tutorial/31_cuda_for_pytorch_users.md).
# The chapter's measured demos live in `code/nvidia/cuda_basics.py`. This notebook imports that file and adds small
# experiments around five ideas of §31.4, §31.6 and §31.7:
#
# 1. every tensor has a **device** and a **dtype**;
# 2. `.to(...)` gives the same tensor back when nothing changes and a **copy** when something changes;
# 3. GPU work is **asynchronous**, so a stopwatch needs `torch.cuda.synchronize()`;
# 4. **pinned memory** and `non_blocking=True` copies;
# 5. memory accounting: `memory_allocated()` versus `memory_reserved()`.
#
# **Two paths, and the notebook says which one ran.**
# - On a CUDA machine (your DGX Spark) every experiment runs on the GPU for real.
# - On a CPU-only machine (this laptop) the GPU experiments are replaced by two things: the chapter's **recorded Spark
#   output**, read from the chapter file at run time, and a **pure-Python model** of the same mechanism (a worker thread
#   with a queue for asynchronous execution, a toy caching allocator for memory). The models are labelled as models.
#
# **What you can tinker with**
# - the tensor shape and dtype in the bytes calculation
# - which `.to(...)` calls you expect to copy
# - the job length and the number of jobs given to the toy GPU queue
# - the matrix size `n` in the timing experiment and the number of repeats
# - the allocation sequence replayed on the allocator (real on a GPU, the toy model on a CPU)
#
# **Run time:** about 5 seconds on a CPU; a little longer on the Spark, because the chapter's own sections run too.

# %% [markdown]
# ## 0. Setup
#
# This cell does four things.
#
# 1. It imports PyTorch and the chapter's script `cuda_basics.py` as the module `cb`. Importing it runs nothing: every
#    demo is a function.
# 2. It asks `nbhelpers.device()` which device to use and stores the answer in `DEV`.
# 3. It defines `recorded_block(marker)`. That function opens the chapter's markdown file and returns the fenced output
#    block that contains `marker`. The CPU path uses it to show what the Spark printed.
# 4. It defines `number_on_line(block, marker, unit)`, which pulls one number out of such a block.
#
# **Say it aloud:** "`DEV` is the string `cuda` if PyTorch can see a GPU, otherwise the string `cpu`."
#
# **Predict first:** on this machine, will `DEV` be `cuda` or `cpu`? What decides it?

# %%
import queue
import re
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, ".")
sys.path.insert(0, "../code/nvidia")

import matplotlib.pyplot as plt
import torch

import cuda_basics as cb
from nbhelpers import CODE, device

# %matplotlib inline
torch.manual_seed(0)
torch.set_num_threads(4)

DEV = device()
ON_GPU = DEV == "cuda"
CHAPTER = CODE.parent / "tutorial" / "31_cuda_for_pytorch_users.md"
MiB = 2**20


def recorded_block(marker):
    """The fenced code block of the chapter that contains `marker` (the Spark's recorded output)."""
    for block in re.findall(r"```[a-z]*\n(.*?)```", CHAPTER.read_text(encoding="utf-8"), flags=re.S):
        if marker in block:
            return block.rstrip("\n")
    raise LookupError(f"no fenced block in {CHAPTER.name} contains {marker!r}")


def number_on_line(block, marker, unit):
    """The first number followed by `unit` on the line of `block` that contains `marker`."""
    line = next(l for l in block.splitlines() if marker in l)
    after = line[line.index(marker) + len(marker):]
    return float(re.search(r"([0-9][0-9,]*\.?[0-9]*)\s*" + re.escape(unit), after).group(1).replace(",", ""))


print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
print("DEV =", DEV)
print("PATH THAT RUNS:", "GPU experiments, measured here" if ON_GPU else
      "CPU experiments + the chapter's recorded Spark output + pure-Python models")

# %% [markdown]
# **What to notice.** `torch.cuda.is_available()` is the single question behind `DEV`. It is `True` only when three
# things are all present: a GPU, a driver, and a PyTorch build compiled with CUDA. A `+cpu` build answers `False` even
# on a machine that has a GPU.

# %% [markdown]
# ## 1. Every tensor has a device and a dtype
#
# A tensor is a block of numbers plus a description of the block. Three parts of the description matter here.
#
# - `shape`: how many numbers along each axis.
# - `dtype`: how each number is stored (for example `float32` = a 32-bit floating-point number).
# - `device`: which memory the block lives in (`cpu` = main memory, `cuda:0` = the first GPU's memory).
#
# The cell makes one small tensor and prints all three.
#
# **Say it aloud:** "`x` is a two-by-three float32 tensor on the CPU."
#
# **Predict first:** you did not pass a dtype or a device. Which defaults does PyTorch choose?

# %%
x = torch.tensor([[1.0, 2.0, 3.0],
                  [4.0, 5.0, 6.0]])            # <- edit me
print("x =", x)
print("shape :", tuple(x.shape))
print("dtype :", x.dtype)
print("device:", x.device)

# %% [markdown]
# **What to notice.** Python floats become `float32`, not `float64`. A tensor starts on the CPU unless you say
# otherwise. Nothing moves to a GPU by itself.

# %% [markdown]
# ### 1.1 A dtype decides how many bytes each number costs
#
# The memory of a tensor is `number of elements × bytes per element`. `x.numel()` counts the elements and
# `x.element_size()` gives the bytes of one element. The cell computes the cost of one activation tensor of shape
# `(batch, tokens, width)` in five dtypes.
#
# **Say it aloud:** "Bytes equal numel times element size."
#
# **Predict first:** `bfloat16` uses 16 bits per number. How does its total compare with `float32`? With `int64`?

# %%
shape = (32, 1024, 768)                        # <- edit me: (batch, tokens, model width)
dtypes = [torch.float64, torch.float32, torch.bfloat16, torch.float16, torch.int64]

sizes = {}
for dt in dtypes:
    t = torch.empty(shape, dtype=dt)
    nbytes = t.numel() * t.element_size()
    sizes[str(dt).replace("torch.", "")] = nbytes / MiB
    print(f"{str(dt):15s} numel = {t.numel():>11,}  x {t.element_size()} bytes = {nbytes / MiB:8.1f} MiB")

fig, ax = plt.subplots(figsize=(5.5, 2.8))
ax.bar(list(sizes), list(sizes.values()), color="#4878a8")
ax.set_ylabel("MiB"); ax.set_title(f"one tensor of shape {shape}", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The element count is the same in every row; only the bytes per element change. Half the bits is
# half the memory. This is the first reason mixed precision (`bfloat16`) helps on a GPU: fewer bytes to store and fewer
# bytes to move (§31.3 calls the second one memory traffic).

# %% [markdown]
# ## 2. What `.to(...)` does: same tensor, or a copy?
#
# `x.to(target)` returns a tensor with the device or dtype you asked for. The rule has two halves.
#
# - If `x` **already has** that device and dtype, `.to` returns `x` itself. No memory is copied.
# - If anything differs, `.to` allocates **new memory** and copies the numbers into it. The original stays where it was.
#
# Two tools show which half applied. `a is b` asks "are these the same Python object?". `t.data_ptr()` is the address of
# the tensor's first number in memory; two tensors with different addresses have different storage.
#
# On a GPU machine the cell also moves `x` to the GPU. On a CPU machine that line is skipped and the cell says so; the
# dtype change shows the same rule.
#
# **Say it aloud:** "`x.to(DEV)` returns a tensor on `DEV`; it is a copy unless `x` was there already."
#
# **Predict first:** which of the three calls below return `x` itself?

# %%
x = torch.arange(6, dtype=torch.float32)

same = x.to("cpu")                       # already on the CPU
same_dtype = x.to(torch.float32)         # already float32
other_dtype = x.to(torch.float64)        # dtype differs -> new memory

for label, y in [('x.to("cpu")', same), ("x.to(torch.float32)", same_dtype), ("x.to(torch.float64)", other_dtype)]:
    print(f"{label:22s} is x: {y is x!s:5s}  same address: {y.data_ptr() == x.data_ptr()!s:5s}  "
          f"dtype {y.dtype}, device {y.device}")

if ON_GPU:
    on_gpu = x.to(DEV)
    print(f"{'x.to(DEV)':22s} is x: {on_gpu is x!s:5s}  device {on_gpu.device}  <- a copy in GPU memory")
    print("x.to(DEV).to(DEV) is the GPU tensor itself:", on_gpu.to(DEV) is on_gpu)
else:
    print('x.to("cuda") skipped: this machine has no GPU. The float64 row shows the same rule: a change means a copy.')

# %% [markdown]
# ### 2.1 A copy is independent of the original
#
# The cell changes one element of the copy and prints both tensors. Then it shows the classic mistake: calling
# `x.to(...)` and throwing the result away.
#
# **Say it aloud:** "`.to` does not change `x`; it returns a new tensor, and I must keep the result."
#
# **Predict first:** after `x.to(torch.float64)` on a line of its own, what is `x.dtype`?

# %%
copy = x.to(DEV) if ON_GPU else x.to(torch.float64)
copy[0] = 99.0                                 # <- edit me
print("copy    :", copy)
print("original:", x, " <- unchanged")

x.to(torch.float64)                            # result thrown away: x is not changed
print("after a bare x.to(torch.float64), x.dtype is still", x.dtype)

m = torch.nn.Linear(3, 2)
before = m.weight.device
returned = m.to(DEV)                           # a module is different: .to moves its parameters in place
print("nn.Module.to returns the module itself:", returned is m, "| weight device:", before, "->", m.weight.device)

# %% [markdown]
# **What to notice.**
# - For a **tensor**, write `x = x.to(DEV)`. A bare `x.to(DEV)` does nothing useful.
# - For a **module**, `model.to(DEV)` moves the parameters in place and returns the same module, so the bare call works.
# - An operation needs all its tensors on one device. Mixing a CPU tensor with a GPU tensor raises a `RuntimeError`.
#   The next cell provokes that error on a GPU machine and catches it.

# %%
if ON_GPU:
    try:
        torch.ones(2) + torch.ones(2, device=DEV)
    except RuntimeError as err:
        print("RuntimeError, as expected:", str(err).splitlines()[0])
else:
    print("CPU path: there is only one device here, so two tensors cannot disagree about it.")
    print("On the Spark this cell adds a CPU tensor to a GPU tensor and prints the RuntimeError.")

# %% [markdown]
# ## 3. Asynchronous execution: why a stopwatch lies on a GPU
#
# §31.4 of the chapter: when Python calls a GPU operation, PyTorch **enqueues** the work on the GPU and returns at once.
# The GPU does the work later, while Python continues. So `time.perf_counter()` stopped right after `c = a @ b` measures
# the enqueue, not the matrix product.
#
# ### 3.1 The mechanism, as a pure-Python model
#
# This model runs on every machine. `ToyGPU` owns a worker thread and a queue.
#
# - `enqueue(job)` puts a job on the queue and returns immediately. That is what a CUDA operation does.
# - `synchronize()` blocks until the queue is empty. That is what `torch.cuda.synchronize()` does.
#
# One job here is `time.sleep(job_seconds)`: a stand-in for a kernel that takes that long.
#
# **Say it aloud:** "Enqueue returns before the work is done; synchronize waits until the work is done."
#
# **Predict first:** the job takes `job_seconds`. Roughly what will the stopwatch show without `synchronize`? With it?

# %%
class ToyGPU:
    """A worker thread with a queue: a model of a CUDA stream. NOT a GPU; it only shows the timing logic."""

    def __init__(self):
        self.q = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            job = self.q.get()
            job()
            self.q.task_done()

    def enqueue(self, job):
        self.q.put(job)          # returns at once

    def synchronize(self):
        self.q.join()            # blocks until every enqueued job has finished


job_seconds = 0.05                             # <- edit me: how long one "kernel" takes
toy = ToyGPU()

t0 = time.perf_counter()
toy.enqueue(lambda: time.sleep(job_seconds))
toy_nosync = time.perf_counter() - t0          # stopwatch stopped too early
toy.synchronize()

t0 = time.perf_counter()
toy.enqueue(lambda: time.sleep(job_seconds))
toy.synchronize()
toy_sync = time.perf_counter() - t0            # stopwatch stopped after the work

print(f"job length                      : {job_seconds * 1e3:8.3f} ms")
print(f"stopwatch WITHOUT synchronize   : {toy_nosync * 1e3:8.3f} ms   <- the cost of enqueueing only")
print(f"stopwatch WITH synchronize      : {toy_sync * 1e3:8.3f} ms")
print(f"the wrong number is {toy_sync / toy_nosync:,.0f} times too small")

# %% [markdown]
# **What to notice.** The first stopwatch reading has nothing to do with the job length. Change `job_seconds` and rerun:
# the first reading stays tiny, the second follows the job.

# %% [markdown]
# ### 3.2 The real thing
#
# Now a real matrix product, `c = a @ b`, with `n × n` matrices.
#
# - **GPU path:** the cell times it without and with `torch.cuda.synchronize()`, after a warm-up.
# - **CPU path:** a CPU operation is synchronous, so both stopwatches are honest here; the cell shows that. Then it
#   prints the chapter's recorded Spark output for the same experiment and reads the two numbers from it.
#
# **Say it aloud:** "Synchronize, start the clock, do the work, synchronize, stop the clock."
#
# **Predict first:** on a CPU, will the two timings differ by a large factor? On a GPU?

# %%
n = 1024                                       # <- edit me: matrix size

a = torch.randn(n, n, device=DEV)
b = torch.randn(n, n, device=DEV)


def sync():
    """Wait for the GPU to finish everything it was given. On a CPU there is nothing to wait for."""
    if ON_GPU:
        torch.cuda.synchronize()


for _ in range(3):                             # warm-up: the first calls pay one-off start-up costs
    a @ b
sync()

t0 = time.perf_counter(); c = a @ b; here_nosync = (time.perf_counter() - t0) * 1e3
sync()
t0 = time.perf_counter(); c = a @ b; sync(); here_sync = (time.perf_counter() - t0) * 1e3

print(f"this machine ({DEV}), matmul {n}^3 float32")
print(f"  stopwatch WITHOUT synchronize: {here_nosync:9.3f} ms")
print(f"  stopwatch WITH synchronize   : {here_sync:9.3f} ms")
print(f"  ratio with / without         : {here_sync / here_nosync:9.1f}")

if ON_GPU:
    gpu_n, gpu_nosync, gpu_sync, source = n, here_nosync, here_sync, "measured on this GPU"
else:
    print("\nCPU path: both readings are honest here, because a CPU matmul finishes before Python continues.")
    print("The chapter's recorded Spark output for the same experiment (section `sync` of cuda_basics.py):\n")
    block = recorded_block("WITHOUT synchronize")
    print(block)
    gpu_n = int(re.search(r"matmul (\d+)\^3", block).group(1))
    gpu_nosync = number_on_line(block, "WITHOUT synchronize :", "ms")
    gpu_sync = number_on_line(block, "synchronize() before stopping        :", "ms")
    source = "recorded on the Spark (read from the chapter)"

# %% [markdown]
# ### 3.3 A sanity check that catches the lie
#
# A matrix product of two `n × n` matrices costs about `2·n³` floating-point operations (FLOP): `n²` outputs, each a sum
# of `n` products. Divide by the time and you get a speed in FLOP per second. If the speed is absurd, the time was wrong.
#
# **Say it aloud:** "Two n cubed, divided by seconds, is FLOP per second."
#
# **Predict first:** which of the two timings gives a speed no real GPU has?

# %%
flop = 2 * gpu_n**3
print(f"GPU numbers: {source}")
print(f"matmul {gpu_n}^3 = 2 * {gpu_n}^3 = {flop:.3e} FLOP = {flop / 1e12:.2f} TFLOP")
for label, ms in [("WITHOUT synchronize", gpu_nosync), ("WITH synchronize", gpu_sync)]:
    rate = flop / (ms * 1e-3)
    print(f"  {label:20s}: {ms:9.3f} ms -> {rate / 1e12:12,.1f} TFLOPS = {rate / 1e15:8.3f} PFLOPS")
print(f"the unsynchronised stopwatch is {gpu_sync / gpu_nosync:,.0f} times too optimistic")

fig, ax = plt.subplots(figsize=(5.5, 2.6))
ax.barh(["without synchronize", "with synchronize"], [gpu_nosync, gpu_sync], color=["#c44e52", "#4878a8"])
ax.set_xscale("log"); ax.set_xlabel("stopwatch reading, ms (log scale)")
ax.set_title(f"matmul {gpu_n}^3 on a GPU: {source}", fontsize=9)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The first line's speed is far beyond any real machine. The chapter's §31.3 measures the Spark's real peak
# with the `peak` section; the honest line is in that range. A timing that implies an impossible machine is a timing
# taken before the work ran.

# %% [markdown]
# ### 3.4 The chapter's own section, called from here
#
# `cb.section_sync()` is the function behind `python code/nvidia/cuda_basics.py --section sync`. It also times CUDA
# events and `.item()`. On a GPU it runs the full measurement. Without a GPU it prints `needs CUDA` and returns, exactly
# as the chapter says.
#
# **Predict first:** what does this cell print on your machine?

# %%
cb.section_sync()
print("\n(path: " + ("ran on the GPU" if ON_GPU else "no GPU, so the section skipped itself") + ")")

# %% [markdown]
# ### 3.5 Hidden synchronisation points, and the cost of one launch
#
# Any call that needs a **value on the CPU** forces a wait: `.item()`, `.cpu()`, `.tolist()`, `print(tensor)`,
# `if tensor > 0`. One of these inside a training loop makes the loop wait for the GPU at every step.
#
# The cell runs many tiny operations (`x = x + 1` on one number) twice: plain, and with `.item()` after each one. It
# reports microseconds per operation on **this** device. On the CPU path it then shows the Spark's recorded line.
#
# **Say it aloud:** "`.item()` copies one number to Python, so it must wait for the GPU."
#
# **Predict first:** on a CPU, does `.item()` add much? On a GPU?

# %%
N = 2000                                       # <- edit me: number of tiny operations

x1 = torch.zeros(1, device=DEV)
sync()
t0 = time.perf_counter()
for _ in range(N):
    x1 = x1 + 1
sync()
plain_us = (time.perf_counter() - t0) * 1e6 / N

x1 = torch.zeros(1, device=DEV)
t0 = time.perf_counter()
for _ in range(N):
    x1 = x1 + 1
    x1.item()                                  # a hidden synchronisation point
item_us = (time.perf_counter() - t0) * 1e6 / N

print(f"this machine ({DEV}): {N} tiny ops: {plain_us:6.2f} us/op plain, {item_us:6.2f} us/op with .item() after each")
print(f"final value {x1.item():.0f} (must equal N = {N})")
if not ON_GPU:
    line = recorded_block("tiny kernels")
    print("\nrecorded on the Spark:\n" + line)
    print(f"-> on the Spark .item() after each op costs "
          f"{number_on_line(line, 'with .item() after each:', 'us/op') / number_on_line(line, 'float):', 'us/op'):.1f}x "
          f"the plain enqueue")

# %% [markdown]
# **What to notice.** A tiny operation costs microseconds of pure overhead on any device: Python, the dispatcher, and on
# a GPU the kernel launch. A model made of many tiny operations is limited by that overhead, not by arithmetic. On a
# GPU, `.item()` in the loop adds a wait per step on top.

# %% [markdown]
# ## 4. Pinned memory and non-blocking copies
#
# **Vocabulary.**
# - **Pageable** memory: ordinary host memory. The operating system may move it or write it to swap.
# - **Pinned** (page-locked) memory: host memory the operating system promises not to move. The GPU's copy engine can
#   read it directly.
# - `non_blocking=True`: "start the copy and return; do not wait." It is only truly asynchronous from pinned memory.
#
# The cell makes a host tensor and asks `is_pinned()`. On a GPU it pins the tensor and times three host-to-device
# copies of `copy_mib` MiB with the chapter's event timer `cb.cuda_time_ms`. On a CPU, pinning needs a CUDA driver, so
# the cell prints the Spark's recorded table instead.
#
# **Say it aloud:** "Pin the buffer once, then copy with non-blocking equals true."
#
# **Predict first:** the Spark has *unified* memory: host and GPU share the same chips. Is a host-to-device copy free
# there?

# %%
copy_mib = 64                                  # <- edit me: size of the test buffer in MiB
host = torch.randn(copy_mib * MiB // 4)        # float32 = 4 bytes each
print(f"host tensor: {host.numel() * host.element_size() / MiB:.0f} MiB, is_pinned() = {host.is_pinned()}")

if ON_GPU:
    t0 = time.perf_counter(); pinned = host.pin_memory(); pin_ms = (time.perf_counter() - t0) * 1e3
    print(f"pinned copy: is_pinned() = {pinned.is_pinned()}, pin_memory() itself took {pin_ms:.2f} ms")
    dst = torch.empty_like(host, device=DEV)
    nbytes = host.numel() * 4
    rates = {}
    for label, src, kw in [("pageable -> cuda", host, {}),
                           ("pinned   -> cuda", pinned, {}),
                           ("pinned   -> cuda non_blocking", pinned, {"non_blocking": True})]:
        ms = cb.cuda_time_ms(lambda: dst.copy_(src, **kw), iters=5)
        rates[label] = nbytes / (ms * 1e-3) / 1e9
        print(f"  H2D {label:30s}: {ms:7.2f} ms = {rates[label]:6.1f} GB/s")
    rate_pageable, rate_pinned = rates["pageable -> cuda"], rates["pinned   -> cuda"]
    torch.cuda.synchronize()
    t0 = time.perf_counter(); dst.copy_(pinned, non_blocking=True); ret_pinned = (time.perf_counter() - t0) * 1e3
    torch.cuda.synchronize()
    t0 = time.perf_counter(); dst.copy_(host, non_blocking=True); ret_pageable = (time.perf_counter() - t0) * 1e3
    torch.cuda.synchronize()
    rate_d2d = None
    source = "measured on this GPU"
    del dst, pinned
else:
    print("CPU path: pin_memory() needs a CUDA driver, so nothing is pinned here.")
    print("The chapter's recorded Spark output (section `pinned`, 256 MiB each way):\n")
    block = recorded_block("H2D pageable -> cuda")
    print(block)
    rate_pageable = number_on_line(block, "H2D pageable -> cuda", "GB/s")
    rate_pinned = number_on_line(block, "H2D pinned   -> cuda   ", "GB/s")
    rate_d2d = number_on_line(block, "D2D cuda -> cuda (clone)", "GB/s")
    ret_pinned = number_on_line(block, "returned to Python after", "ms")
    ret_pageable = number_on_line(block, "(pinned, non_blocking) vs", "ms")
    source = "recorded on the Spark (read from the chapter)"

# %% [markdown]
# ### 4.1 Read the table with arithmetic
#
# Three questions, three divisions.
#
# 1. How much faster is a pinned copy than a pageable copy?
# 2. Is a host-to-device copy as fast as a copy inside GPU memory? (Only the recorded table has this row.)
# 3. Did `non_blocking=True` return early from pinned memory, and from pageable memory?
#
# **Say it aloud:** "Speed-up equals the faster rate divided by the slower rate."
#
# **Predict first:** from which kind of memory does `non_blocking=True` return in microseconds?

# %%
print(f"numbers: {source}")
print(f"1. pinned / pageable copy rate      : {rate_pinned:.1f} / {rate_pageable:.1f} = {rate_pinned / rate_pageable:.1f}x")
if rate_d2d is not None:
    print(f"2. device-to-device / pageable rate : {rate_d2d:.1f} / {rate_pageable:.1f} = {rate_d2d / rate_pageable:.1f}x "
          f"-> a host-to-device copy is NOT free on unified memory")
print(f"3. non_blocking returned after      : {ret_pinned * 1e3:.0f} us from pinned, {ret_pageable * 1e3:.0f} us from pageable "
      f"({ret_pageable / ret_pinned:,.0f}x longer)")

# %% [markdown]
# **What to notice.** Pinned copies are faster, and only a pinned source lets `non_blocking=True` return before the copy
# is done. From pageable memory the driver must copy synchronously, because the pages could move. Pinning costs time
# too, so pin a buffer once and reuse it. `DataLoader(pin_memory=True)` does exactly that, and the training loop then
# writes `batch = batch.to(DEV, non_blocking=True)`.

# %% [markdown]
# ## 5. Memory accounting: allocated versus reserved
#
# PyTorch does not ask the GPU driver for memory every time you create a tensor. It keeps freed blocks in a **cache**
# and hands them out again (§31.7). Two counters describe the state.
#
# - `torch.cuda.memory_allocated()`: bytes held by live tensors.
# - `torch.cuda.memory_reserved()`: bytes the allocator holds from the driver = live tensors + cached free blocks.
#   `nvidia-smi` shows this larger number.
#
# So `reserved ≥ allocated` always, and `del x` lowers `allocated` but not `reserved`.
#
# ### 5.1 One interface, two back ends
#
# The experiments below talk to a small object `mem` with four methods: `alloc(mib)`, `free(handle)`, `empty_cache()`
# and `counters()`.
#
# - **GPU path:** `RealCudaMemory` creates real GPU tensors and reads the two real counters.
# - **CPU path:** `ToyCachingAllocator` is a pure-Python **model** with three rules taken from the chapter's text:
#   (1) a request is served from a cached free block if one is big enough, and the block is split;
#   (2) otherwise a new segment is reserved: small requests (up to 1 MiB) get a 2 MiB segment, large ones their own;
#   (3) `empty_cache()` returns completely free segments to the driver.
#   It is a model of the bookkeeping, not PyTorch's allocator. The next cells check it against the Spark's record.
#
# **Say it aloud:** "Allocated is what my tensors hold; reserved is what the allocator holds."
#
# **Predict first:** after `del x`, which counter drops?

# %%
class RealCudaMemory:
    """The real thing: GPU tensors and torch.cuda's counters (MiB)."""
    name = "torch.cuda (real counters)"

    def __init__(self):
        self.live = {}
        self.count = 0
        torch.cuda.empty_cache()
        self.base = self._raw()

    def _raw(self):
        return torch.cuda.memory_allocated() / MiB, torch.cuda.memory_reserved() / MiB

    def alloc(self, mib):
        self.count += 1
        handle = self.count
        self.live[handle] = torch.empty(int(mib * MiB), dtype=torch.uint8, device="cuda")
        return handle

    def free(self, handle):
        del self.live[handle]

    def empty_cache(self):
        torch.cuda.empty_cache()

    def counters(self):
        """(allocated, reserved) in MiB above the level at the start."""
        a, r = self._raw()
        return a - self.base[0], r - self.base[1]


class ToyCachingAllocator:
    """A pure-Python MODEL of a caching allocator. Sizes in MiB. Each segment is a list of [size, handle-or-None]."""
    name = "toy caching allocator (a model)"
    SMALL_REQUEST, SMALL_SEGMENT = 1, 2      # requests up to 1 MiB share 2 MiB segments

    def __init__(self):
        self.segments = []
        self.next_handle = 0
        self.driver_calls = 0

    def alloc(self, mib):
        self.next_handle += 1
        best = None                           # rule 1: best-fitting cached free block
        for seg in self.segments:
            for blk in seg:
                if blk[1] is None and blk[0] >= mib and (best is None or blk[0] < best[1][0]):
                    best = (seg, blk)
        if best is None:                      # rule 2: nothing fits -> reserve a new segment from the driver
            seg_size = self.SMALL_SEGMENT if mib <= self.SMALL_REQUEST else mib
            seg = [[seg_size, None]]
            self.segments.append(seg)
            self.driver_calls += 1
            best = (seg, seg[0])
        seg, blk = best
        if blk[0] > mib:                      # split: the remainder stays cached
            seg.insert(seg.index(blk) + 1, [blk[0] - mib, None])
            blk[0] = mib
        blk[1] = self.next_handle
        return self.next_handle

    def free(self, handle):
        for seg in self.segments:
            for blk in seg:
                if blk[1] == handle:
                    blk[1] = None
            i = 0                             # merge neighbouring free blocks
            while i + 1 < len(seg):
                if seg[i][1] is None and seg[i + 1][1] is None:
                    seg[i][0] += seg.pop(i + 1)[0]
                else:
                    i += 1

    def empty_cache(self):                    # rule 3
        self.segments = [seg for seg in self.segments if any(blk[1] is not None for blk in seg)]

    def counters(self):
        allocated = sum(blk[0] for seg in self.segments for blk in seg if blk[1] is not None)
        reserved = sum(blk[0] for seg in self.segments for blk in seg)
        return allocated, reserved


def new_mem():
    return RealCudaMemory() if ON_GPU else ToyCachingAllocator()


print("memory back end on this machine:", new_mem().name)

# %% [markdown]
# ### 5.2 Replay the chapter's sequence
#
# The sequence is the chapter's: a big tensor `x`, a small tensor `y`, delete `x`, a medium tensor `z`, delete
# everything and empty the cache. After each step the cell records both counters.
#
# **Say it aloud:** "Delete lowers allocated. Only `empty_cache` lowers reserved."
#
# **Predict first:** write down both counters after each of the five steps before you run the cell.

# %%
big, small, medium = 1024, 1, 512              # <- edit me: sizes in MiB (x, y, z)

mem = new_mem()
trace = [("start", *mem.counters())]
x_h = mem.alloc(big);    trace.append((f"x = {big} MiB", *mem.counters()))
y_h = mem.alloc(small);  trace.append((f"y = {small} MiB", *mem.counters()))
mem.free(x_h);           trace.append(("del x", *mem.counters()))
z_h = mem.alloc(medium); trace.append((f"z = {medium} MiB", *mem.counters()))
mem.free(y_h); mem.free(z_h); mem.empty_cache()
trace.append(("del all + empty_cache()", *mem.counters()))

print(f"back end: {mem.name}; MiB above the starting level")
print(f"{'step':26s} {'allocated':>10s} {'reserved':>10s} {'cached = reserved - allocated':>32s}")
for step, alloc, res in trace:
    print(f"{step:26s} {alloc:10.0f} {res:10.0f} {res - alloc:32.0f}")

fig, ax = plt.subplots(figsize=(7, 3))
steps = range(len(trace))
ax.step(steps, [t[2] for t in trace], where="mid", label="reserved (allocator holds)", color="#c44e52")
ax.step(steps, [t[1] for t in trace], where="mid", label="allocated (tensors hold)", color="#4878a8")
ax.set_xticks(list(steps)); ax.set_xticklabels([t[0] for t in trace], rotation=25, ha="right", fontsize=8)
ax.set_ylabel("MiB above start"); ax.legend(fontsize=8); ax.set_title(mem.name, fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.**
# - `del x` empties `allocated` almost completely. `reserved` does not move: the block is cached.
# - `z` fits inside the cached block of `x`, so `reserved` still does not move. No driver call was needed.
# - Only `empty_cache()` gives memory back. The gap between the two lines is cached, reusable memory.

# %% [markdown]
# ### 5.3 Compare with the Spark's record
#
# The chapter recorded the same sequence on the Spark. The cell prints that table, turns it into changes from the
# `start` row, and compares them with the trace above. (The comparison is exact only when `big, small, medium` are the
# chapter's sizes. On a GPU the real allocator may round sizes differently, so the cell prints both and marks
# differences.)
#
# **Predict first:** the recorded `start` row is not zero. Does that change the *differences* between rows?

# %%
block = recorded_block("del x (cached, not returned)")
print(block, "\n")
rows = [l for l in block.splitlines() if "allocated" in l and "reserved" in l][:6]
rec = [(float(re.search(r"allocated\s+(\d+)", l).group(1)), float(re.search(r"reserved\s+(\d+)", l).group(1)))
       for l in rows]
print(f"{'step':26s} {'recorded on the Spark':>24s} {'this notebook':>20s}")
agree = True
for (step, alloc, res), (ra, rr) in zip(trace, rec):
    d = (ra - rec[0][0], rr - rec[0][1])
    ok = (round(alloc), round(res)) == (round(d[0]), round(d[1]))
    agree &= ok
    print(f"{step:26s} {d[0]:10.0f} / {d[1]:10.0f}   {alloc:8.0f} / {res:8.0f}   {'same' if ok else 'differs'}")
print("\nallocated / reserved, MiB above start. All rows the same:", agree)

# %% [markdown]
# ### 5.4 Fragmentation: plenty reserved, nothing that fits
#
# The chapter's pattern (`cb._alloc_pattern`): a sequence of **growing** tensors, each freed before the next. No cached
# block is ever big enough for the next request, so each step reserves a new segment and the old ones sit idle.
#
# **Say it aloud:** "The cache holds many free blocks, but each one is too small for the next request."
#
# **Predict first:** the sizes are `first, 2·first, …` for `count` steps. What is `reserved` at the end? What is the
# largest amount ever *allocated* at one time?

# %%
first, count = 16, 32                          # <- edit me: sizes first, 2*first, ..., count*first (MiB)


def run_pattern(sizes):
    m = new_mem()
    peak = 0
    for s in sizes:
        h = m.alloc(s)
        peak = max(peak, m.counters()[0])
        m.free(h)
    allocated, reserved = m.counters()
    m.empty_cache()
    return allocated, reserved, peak


growing = [first * i for i in range(1, count + 1)]
alloc_now, reserved_now, peak = run_pattern(growing)
print(f"back end: {new_mem().name}")
print(f"growing pattern {growing[0]}..{growing[-1]} MiB: allocated now {alloc_now:.0f} MiB, "
      f"reserved {reserved_now:.0f} MiB, peak allocated {peak:.0f} MiB")
print(f"sum of all sizes = {sum(growing)} MiB; reserved / peak = {reserved_now / peak:.1f}x")

block = recorded_block("growing-size pattern")
print("\nrecorded on the Spark:\n" + block)
rec_default = block.splitlines()[1]
rec_expand = block.splitlines()[3]
rec_reserved = number_on_line(rec_default, "reserved", "MiB") - number_on_line(rec_default, "allocated now", "MiB")
print(f"\nrecorded default allocator: reserved above the leftover = {rec_reserved:.0f} MiB "
      f"(this notebook: {reserved_now:.0f} MiB)")
print(f"recorded with expandable_segments:True: reserved {number_on_line(rec_expand, 'reserved', 'MiB'):.0f} MiB "
      f"for a peak of {number_on_line(rec_expand, 'peak allocated', 'MiB'):.0f} MiB")

# %% [markdown]
# **What to notice.** `reserved` ends at the **sum** of all the sizes, although only the largest one was ever in use.
# That is the "out of memory with memory to spare" failure. The recorded second run shows the fix from the chapter:
# `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` lets one segment grow instead of reserving new ones.

# %% [markdown]
# ### 5.5 The chapter's own allocator section
#
# `cb.section_allocator()` is the function behind `--section allocator`. On a GPU it prints the real table (and starts
# one short subprocess for the expandable-segments run). Without a GPU it prints `needs CUDA`.

# %%
cb.section_allocator()
cb.section_pinned()
print("\n(path: " + ("both sections ran on the GPU" if ON_GPU else "no GPU, so both sections skipped themselves") + ")")

# %% [markdown]
# ## Try it
#
# Each exercise: change something, **write your prediction first**, then run the answer cell below it.
#
# ### Try it 1: how big is the attention score matrix?
#
# Attention scores have shape `(batch, heads, T, T)`. Take `batch = 4`, `heads = 8`, `T = 2048`. Predict the size in MiB
# in `float32` and in `bfloat16`. Then double `T` and predict again.

# %%
# Worked answer 1
def tensor_mib(shape, dtype):
    numel = 1
    for s in shape:
        numel *= s
    return numel * torch.empty(0, dtype=dtype).element_size() / MiB


for T in (2048, 4096):                         # <- edit me
    shape = (4, 8, T, T)
    print(f"T = {T}: float32 {tensor_mib(shape, torch.float32):8.0f} MiB, bfloat16 {tensor_mib(shape, torch.bfloat16):8.0f} MiB")
print("Doubling T multiplies the size by", tensor_mib((4, 8, 4096, 4096), torch.float32) / tensor_mib((4, 8, 2048, 2048), torch.float32),
      "(T appears twice in the shape).")

# %% [markdown]
# ### Try it 2: five jobs on the toy GPU
#
# Enqueue `jobs = 5` jobs of `job_seconds` each on `ToyGPU`, then stop the clock (a) at once, (b) after
# `synchronize()`. Predict both readings. A stream runs its jobs in order, one at a time.

# %%
# Worked answer 2
jobs, job_seconds = 5, 0.02                    # <- edit me
toy = ToyGPU()
t0 = time.perf_counter()
for _ in range(jobs):
    toy.enqueue(lambda: time.sleep(job_seconds))
early = time.perf_counter() - t0
toy.synchronize()
total = time.perf_counter() - t0
print(f"expected work: {jobs} x {job_seconds * 1e3:.0f} ms = {jobs * job_seconds * 1e3:.0f} ms")
print(f"(a) stopped at once      : {early * 1e3:8.3f} ms")
print(f"(b) stopped after sync   : {total * 1e3:8.3f} ms  (a little over the expected work: sleep is never early)")

# %% [markdown]
# ### Try it 3: which `.to` calls copy?
#
# For `v = torch.zeros(3, dtype=torch.float32)`, predict `result is v` for: `v.to(torch.float32)`, `v.to(torch.int64)`,
# `v.to("cpu", torch.float32)`, `v.to(torch.float32, copy=True)`.

# %%
# Worked answer 3
v = torch.zeros(3, dtype=torch.float32)
for label, r in [("v.to(torch.float32)", v.to(torch.float32)),
                 ("v.to(torch.int64)", v.to(torch.int64)),
                 ('v.to("cpu", torch.float32)', v.to("cpu", torch.float32)),
                 ("v.to(torch.float32, copy=True)", v.to(torch.float32, copy=True))]:
    print(f"{label:32s} result is v: {r is v}")
print("Rule: nothing changes -> the same tensor; anything changes, or copy=True -> new memory.")

# %% [markdown]
# ### Try it 4: turn the fragmentation pattern around
#
# Run the same sizes in **shrinking** order (largest first). Predict `reserved` at the end. Does the order matter if
# the total is the same?

# %%
# Worked answer 4
shrinking = growing[::-1]
_, reserved_shrinking, peak_shrinking = run_pattern(shrinking)
print(f"growing  : reserved {reserved_now:.0f} MiB, peak allocated {peak:.0f} MiB")
print(f"shrinking: reserved {reserved_shrinking:.0f} MiB, peak allocated {peak_shrinking:.0f} MiB")
print("Largest first: every later request fits in the first cached block, so nothing new is reserved.")
print("Practical use: run your longest sequence / largest batch first, and the cache is sized once.")

# %% [markdown]
# ### Try it 5: write the honest timer
#
# Write `time_ms(fn, repeats)` that works on both devices: warm up, synchronise, start the clock, run `fn` `repeats`
# times, synchronise, stop the clock, divide. Use it on `a @ b` and report GFLOP per second. Predict: does a larger
# `repeats` change the *mean* much, or only make it steadier?

# %%
# Worked answer 5
def time_ms(fn, repeats=10, warmup=3):
    for _ in range(warmup):
        fn()
    sync()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
    sync()
    return (time.perf_counter() - t0) * 1e3 / repeats


for repeats in (1, 5, 20):                     # <- edit me
    ms = time_ms(lambda: a @ b, repeats)
    print(f"repeats = {repeats:2d}: {ms:8.3f} ms per matmul {n}^3 on {DEV} -> {2 * n**3 / (ms * 1e-3) / 1e9:8.1f} GFLOP/s")
print("On a GPU the chapter's cb.cuda_time_ms does the same job with CUDA events (timestamps inside the stream).")

# %% [markdown]
# ## Where to go next
#
# - Run the chapter's full script on the Spark: `python code/nvidia/cuda_basics.py --section sync pinned allocator`
#   (wrapped in `flock` as the chapter shows), and compare its table with this notebook's GPU path.
# - §31.5 (streams) explains when a non-blocking copy overlaps with compute.
# - Notebook 32 uses the honest timer from Try it 5 to profile and optimise a model.
