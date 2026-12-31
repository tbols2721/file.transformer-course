# Day 0 primer: your GPU in 90 minutes

> **Time:** ~90 min, with your first measurement within the first hour · **You need:** a laptop terminal, existing SSH access to `learner@192.0.2.11`, `~/file.transformer`, and its shared `.venv` · **Deep dive:** Chapters 28, 29, 31, and 32.

**SSH**, Secure Shell, opens an encrypted remote shell. **Throughput** is completed work per unit time.

Today you will identify the Spark's GPU, send a small array to it, measure completed work, and keep your own throughput result. You will also watch a tiny training program. You do not need to understand a Transformer yet. This is machine operation before Chapter 0, not a lesson in model architecture.

A **GPU**, graphics processing unit, runs many arithmetic operations in parallel. A **CPU**, central processing unit, runs your shell and Python control flow and dispatches GPU work. **PyTorch** is the Python library used here to create arrays and request calculations. An array managed by PyTorch is called a **tensor**. In this primer a tensor is simply a list or rectangular table of numbers, with a shape describing how many entries it has along each direction.

**CUDA** is NVIDIA's GPU programming platform. In PyTorch, `"cuda"` selects a CUDA device; `"cpu"` selects CPU storage and execution. A **driver** is the system software that gives programs access to the hardware. You will inspect the working driver, not install or change it. A **virtual environment**, here `.venv`, selects a project's Python interpreter and packages. Always use the supplied interpreter rather than an unrelated `python` found on your shell's search path.

The author ran the demonstrations directly on Linux `example-gpu-host`, an aarch64 DGX Spark with NVIDIA GB10, on 2026-10-06. **[run on the Spark]** labels identify fresh captured evidence. **[expected]** identifies reader steps that were not performed on the author's laptop. The older summary measurements are explicitly identified as archived, so you can distinguish a reference number from today's observations.

## 1. Mental model

> ```text
> laptop terminal ── SSH ──> Spark shell
>                            │ starts .venv Python on CPU
>                            v
>                       PyTorch queues CUDA work
>                            │
>                            v
>                       GB10 executes it
>                            │ synchronize / return result
>                            v
>                       Python reports completed work
> CPU + GPU + desktop share the Spark's system-memory pool.
> ```
> **One-sentence model:** Python asks the GPU to work on device tensors, and you must wait for that work to finish before timing it.
> **Misconception:** the GPU has a separate empty memory bank that is unaffected by CPU programs. On this Spark, CPU and GPU allocations draw on shared system memory.
> **One-command proof [run on the Spark]:** `flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py --mode transfer`
> **Observed output:** `x=cpu y=cuda:0 result=[2.0, 4.0, 6.0]`

In the proof, `x` is the original CPU tensor. `.to("cuda")` returns a CUDA tensor `y`; it does not secretly change `x` into a CUDA object. The result is copied back to CPU before printing. Even with shared physical memory, these are different device allocations and different execution routes. “Unified memory” does not mean you can ignore device choices or mix CPU and CUDA tensors in one operation.

The wrapper is part of the command. **`flock`** obtains an advisory file lock: cooperating jobs wait for the same lock before using the GPU. **`timeout`** stops a command after its limit. `300` is the tutorial wrapper's outer ceiling; these Day 0 demonstrations must actually finish within two minutes, and the training rehearsal gets an additional thirty-second limit. Never use the ceiling as permission for a longer demo. Check the machine first, wait for other owners' compute jobs, and interrupt a stuck demo before two minutes.

## 2. The 20 things you will use every day

Each entry has a real command, real output or an explicitly identified excerpt, and one mistake to avoid.

### 1. Know which shell you are using

`hostname` identifies the host; `uname -m` identifies the CPU architecture.  
**[run on the Spark]** `hostname; uname -m`  
**Output:** `example-gpu-host` then `aarch64` on separate lines.  
**Gotcha:** a laptop terminal becomes a Spark shell only after SSH connects.

### 2. Inspect GPU health

`nvidia-smi` reports driver, device, activity, and visible GPU processes.  
**[run on the Spark]** `nvidia-smi`  
**Output excerpt:** `| N/A   37C    P8              5W /  N/A  | Not Supported          |      0%      Default |`  
**Gotcha:** `Not Supported` in the memory column is normal for this integrated GPU.

### 3. Enumerate devices

`-L` lists devices and their stable unique identifiers, called UUIDs.  
**[run on the Spark]** `nvidia-smi -L`  
**Output:** `GPU 0: NVIDIA GB10 (UUID: GPU-00000000-0000-0000-0000-000000000000)`  
**Gotcha:** device zero is a local index; other machines can have different devices and UUIDs.

### 4. Monitor the shared memory pool

`free -g` reports system RAM in binary gigabytes, GiB, rounded down (`man free`: `-g, --gibi`).  
**[run on the Spark]** `free -g`  
**Output excerpt:** `Mem:             121           6          99           0          16         115`  
**Gotcha:** `available` is more useful for capacity than `free`, which excludes reclaimable cache.

### 5. Check competing load

`uptime` reports uptime, logged-in users, and recent load averages.  
**[run on the Spark]** `uptime`  
**Output:** ` 14:05:05 up  5:48,  3 users,  load average: 0.60, 0.50, 0.44`  
**Gotcha:** CPU load is not a GPU-utilization percentage; also read the GPU process list.

### 6. Select the intended Python

An explicit interpreter path avoids accidentally using system Python.  
**[run on the Spark]** `.venv/bin/python -c "import sys; print(sys.executable)"`  
**Output:** `/home/learner/file.transformer/.venv/bin/python`  
**Gotcha:** activating another environment can change plain `python`; this path stays explicit.

### 7. Check whether PyTorch can use CUDA

`torch.cuda.is_available()` checks CUDA availability to this Python process.  
**[run on the Spark]** `flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py --mode info`  
**Output excerpt:** `available=True count=1`  
**Gotcha:** Docker or `nvidia-smi` working does not prove your chosen Python has CUDA PyTorch.

### 8. Count visible CUDA devices

`torch.cuda.device_count()` returns the number visible to this process.  
**[run on the Spark]** `flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py --mode info`  
**Output excerpt:** `available=True count=1`  
**Gotcha:** environment variables can hide devices without changing the installed hardware.

### 9. Read the device name

`torch.cuda.get_device_name(0)` identifies the first visible GPU.  
**[run on the Spark]** `flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py --mode info`  
**Output excerpt:** `name=NVIDIA GB10`  
**Gotcha:** do not assume a machine called “Spark” has the expected hardware without checking.

### 10. Move a tensor

`.to("cuda")` returns device storage suitable for GPU operations.  
**[run on the Spark]** `flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py --mode transfer`  
**Output:** `x=cpu y=cuda:0 result=[2.0, 4.0, 6.0]`  
**Gotcha:** keep the returned tensor; calling `.to(...)` without assigning it discards your reference.

### 11. Record runtime versions

The info probe prints the PyTorch build and its bundled CUDA runtime version.  
**[run on the Spark]** `flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py --mode info`  
**Output excerpt:** `torch=2.14.1+cu130 runtime_cuda=13.0`  
**Gotcha:** runtime CUDA 13.0 and `nvidia-smi`'s driver capability 13.2 describe different layers.

### 12. Time completed work

`torch.cuda.synchronize()` waits for queued CUDA work to finish; GPU operations are asynchronous by default ([from docs](https://docs.pytorch.org/docs/2.15/notes/cuda.html)).  
**[run on the Spark]** `flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py --mode timing`  
**Output:** `queued_ms=0.488 completed_ms=162.353 reps=100`  
**Gotcha:** timing only Python's queue submission gives a misleadingly short duration.

### 13. Share the lock

The lock file makes cooperating tutorial GPU jobs take turns.  
**[run on the Spark]** `flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py --mode info`  
**Output excerpt:** `capability=12.1 total_GiB=121.69`  
**Gotcha:** lock wait happens before the inner timeout; silence can mean waiting, not broken Python.

### 14. Measure matrix multiplication throughput

A **matrix multiplication**, or **matmul**, combines two tables using row/column products.  
**[run on the Spark]** `flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py --sizes 1024 2048 4096`  
**Output excerpt:** `n=4096 dtype=bf16 median_ms=1.6631 TFLOPS=82.64 reps=100 trials=5`  
**Gotcha:** this is a warmed dense matmul measurement, not whole-model training throughput.

### 15. Force a CPU check

An empty `CUDA_VISIBLE_DEVICES` hides CUDA devices from the launched process.  
**[run on the Spark]** `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py --mode cpu`  
**Output:** `cuda_available=False` then `device=cpu sum=2.0`.  
**Gotcha:** set the variable before Python starts, not after CUDA has initialized.

### 16. Watch a short job

`dmon` samples device activity; `-c 5` stops after five samples.  
**[run on the Spark]** `nvidia-smi dmon -c 5`  
**Output excerpt:** `    0     79     57      -     96      0      0      0      0      0      -   2431 `  
**Gotcha:** a sample can miss a tiny job; the `mem` activity column is not allocated GiB.

### 17. See live tensor memory

`memory_allocated()` counts storage currently allocated through PyTorch's CUDA allocator.  
**[run on the Spark]** `flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py --mode memory`  
**Output excerpt:** `alive: allocated_MiB=32.0 reserved_MiB=32.0`  
**Gotcha:** it describes this process's allocator, not every user's shared-memory consumption.

### 18. Release unused cached blocks

`del` drops a reference; `empty_cache()` returns unused allocator cache for other uses ([from docs](https://docs.pytorch.org/docs/2.15/notes/cuda.html)).  
**[run on the Spark]** `flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py --mode memory`  
**Output excerpt:** `deleted: allocated_MiB=0.0 reserved_MiB=32.0` then `cache_released: allocated_MiB=0.0 reserved_MiB=0.0`.  
**Gotcha:** emptying cache cannot free tensors that still have live references.

### 19. Recognize an allocation failure safely

**OOM**, out of memory, means an allocation request could not be satisfied.  
**[run on the Spark]** `flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py --mode oom`  
**Output excerpt:** `OutOfMemoryError: CUDA out of memory. Tried to allocate 64.00 MiB.`  
**Gotcha:** this probe deliberately limits its own allocator; it does not exhaust the machine.

### 20. Run the tutorial's first training script briefly

Training changes model parameters using examples; this script learns digit reversal.  
**[run on the Spark]** `flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 timeout 30 .venv/bin/python -u code/02_train_reverse_task.py`  
**Output excerpt:** `step  2500  loss 0.601  lr 2.50e-03  exact-match 100.0%  (24s)`  
**Gotcha:** timeout exit 124 is a deliberate rehearsal cutoff, not proof that training failed.

## 3. Do it now

### Minutes 0–5: connect and survey

From your laptop, **[expected: this laptop action is unverified]**:

```bash
ssh -o BatchMode=yes learner@192.0.2.11
cd ~/file.transformer
```

Use the existing key setup. If login fails, stop at Chapter 27 §27.5 rather than changing SSH or GPU settings. On the Spark, **[run on the Spark]**:

```bash
hostname
uname -m
nvidia-smi
free -g
uptime
```

The host and architecture appeared in entry 1. Here is the complete captured `nvidia-smi` output:

**[run on the Spark: captured output]**

```text
Tue Oct  6 14:05:05 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 595.91.07              Driver Version: 595.91.07      CUDA Version: 13.2     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GB10                    On  |   0000000F:01:00.0 Off |                  N/A |
| N/A   37C    P8              5W /  N/A  | Not Supported          |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A          362939      G   /usr/lib/xorg/Xorg                       34MiB |
+-----------------------------------------------------------------------------------------+
```

Read it in order. The top date timestamps this snapshot. `NVIDIA-SMI` is the management tool version; `Driver Version` is the installed driver. `CUDA Version: 13.2` is the driver's supported CUDA level, not the runtime installed in your venv. The first row names GPU index `0` and `NVIDIA GB10`. `Persistence-M` reports persistence mode; leave it alone. `Bus-Id` identifies the device's bus location. `Disp.A` reports display activity. `ECC` refers to memory-error correction reporting; `N/A` means this field is unavailable here.

The next row reports fan information, temperature, **performance state** (`P8` in this idle snapshot), and power. `Pwr:Usage/Cap` has measured use but an unavailable cap. `Memory-Usage` is `Not Supported` because this is an integrated GPU with shared memory. `GPU-Util` reports sampled activity. `Compute M.` is compute mode, and `MIG M.` concerns partitioning features not available here. No setting needs adjustment for this lesson.

The process table identifies which programs use the GPU. The captured `Xorg` entry is the desktop display server, type `G` for graphics. It is expected, not a training job to kill. A type `C` compute process belonging to another owner is a reason to wait. An idle sample alone cannot prove that nobody is about to start work; the shared lock protects cooperating tutorial jobs across that race.

For the shared-memory view:

**[run on the Spark: captured output]**

```text
               total        used        free      shared  buff/cache   available
Mem:             121           6          99           0          16         115
Swap:             15           0          15
```

**RAM** is working memory. `total` is the system-visible pool; `used` is occupied memory; `free` is immediately unused memory; `buff/cache` is data the operating system keeps for faster access. `available` estimates how much can be allocated without swapping after reclaiming cache. **Swap** is storage used to supplement RAM; it is not fast GPU memory. These are rounded system counters, so do not expect arithmetic on the displayed integers to reconcile perfectly.

`free -g` is your basic capacity monitor for the Spark's GPU workloads. Use it together with per-process PyTorch counters. Shared RAM does not make every program's allocations show up in your Python counters. NVIDIA also documents the integrated-GPU memory reporting limitation in its [DGX Spark known issues](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html).

### Minutes 5–10: prove the Python route

**[run on the Spark]**

```bash
flock ~/file.transformer/.gpu.lock timeout 300 \
  env OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py --mode info
```

**[run on the Spark: captured output]**

```text
torch=2.14.1+cu130 runtime_cuda=13.0
available=True count=1
name=NVIDIA GB10
capability=12.1 total_GiB=121.69
```

`OMP_NUM_THREADS=4` limits CPU parallel work so other users can operate the machine. The script also selects four PyTorch CPU threads. **Compute capability**, here `12.1`, identifies a CUDA hardware feature level. You do not need to compile a kernel or install a CUDA toolkit to run this probe. Chapter 29 §29.2 explains driver, toolkit, and runtime versions separately.

The first sandboxed-shell `nvidia-smi` attempt during authoring could not communicate with the driver; the same host command with host device access succeeded. This is an execution-surface difference. If your SSH shell succeeds while an automated restricted runner fails, investigate that runner's device access before diagnosing the installed driver. Preserve both outputs. Do not reinstall a working driver based on one confined process's failure.

### Minutes 10–15: move data and understand timing

Run entries 10 and 12. The transfer mode implements this small calculation:

```python
x = torch.tensor([1., 2., 3.])       # (3,) CPU
# .to returns another tensor; assign it.
y = x.to("cuda")                    # (3,) CUDA
result = (y * 2).cpu().tolist()      # (3,) copied to CPU, then a Python list
```

**[run on the Spark: executed by `--mode transfer`]** It printed the devices and result shown in entry 10. **Shape** `(3,)` means one direction with three entries. The trailing comma is Python's notation for a one-item tuple. Multiplying by `2` applies to each entry; the observed doubled list is your proof that arithmetic and a return copy worked.

The timing probe warms the matrix operation, waits for previous work, submits repeated operations, records submission time, then waits for completion:

**[run on the Spark: captured output]**

```text
queued_ms=0.488 completed_ms=162.353 reps=100
```

**Asynchronous** means submission can return before execution finishes. The short `queued_ms` measurement mainly covers Python dispatch. `completed_ms` includes waiting until the requested work is actually done. These are total times for the batch of repetitions, not a per-matmul result. A **warm-up** performs a few untimed operations so initialization and initial library setup do not dominate the timed region.

A **dtype**, data type, determines the numerical representation. **bf16**, bfloat16, is a compact floating-point type used for these matmuls. **Floating point** approximates real numbers using limited storage. Today you only need to record the dtype; Chapters 28 §28.9 and 40 teach its numerical limits. Fast arithmetic with bf16 is not proof that a learning algorithm converges correctly.

### Minutes 15–20: watch training without committing to a long run

Open a second Spark SSH terminal. Run `nvidia-smi dmon -c 5` there while the first terminal runs the command in entry 20. The monitor reads activity; it does not start a compute job, so it can observe the lock holder. The author's separate bounded monitor snapshot was:

**[run on the Spark: captured output]**

```text
# gpu    pwr  gtemp  mtemp     sm    mem    enc    dec    jpg    ofa   mclk   pclk 
# Idx      W      C      C      %      %      %      %      %      %    MHz    MHz 
    0     79     57      -     96      0      0      0      0      0      -   2431 
    0     11     40      -      1      0      0      0      0      0      -   2418 
    0     12     41      -     21      0      0      0      0      0      -   2418 
    0     13     41      -     30      0      0      0      0      0      -   2437 
    0     13     41      -     13      0      0      0      0      0      -   2418
```

`pwr` is watts, `gtemp` is GPU temperature, and `sm` samples GPU compute activity. An **SM**, streaming multiprocessor, is one group of GPU execution hardware. Dashes identify unsupported metrics. A busy compute sample followed by quieter samples is not a promise about which exact Python operation was active; sample timing and other system activity matter. Use the training log for training progress.

**[run on the Spark]** The thirty-second training rehearsal began and ended with these excerpts:

```text
device: cuda
model: 234,304 parameters
step   250  loss 1.190  lr 3.92e-03  exact-match  41.8%  (3s)
step  2500  loss 0.601  lr 2.50e-03  exact-match 100.0%  (24s)
```

A **parameter** is a stored number the model learns. **Loss** scores prediction error; **lr** is the learning rate controlling update size. **Exact match** here counts whole reversed sequences that were correct in the script's generated evaluation batch. Do not generalize this perfect batch score to language understanding. The task is deliberately tiny, and the displayed time is the script's training clock, not SSH or startup latency.

The full training transcript (local/historical artifact omitted) includes reversed samples and attention values. This script completed with exit zero before the rehearsal limit. On a slower or busy machine, exit `124` means `timeout 30` stopped the foreground process. That bounded partial run is acceptable today. Do not lengthen it into an unattended capstone. After completion, inspect `nvidia-smi` again; the author's compute process disappeared, leaving the expected display process.

### Minutes 20–25: handle memory gently

Run entry 17's memory mode once:

**[run on the Spark: captured output]**

```text
before: allocated_MiB=0.0 reserved_MiB=0.0
alive: allocated_MiB=32.0 reserved_MiB=32.0
deleted: allocated_MiB=0.0 reserved_MiB=32.0
cache_released: allocated_MiB=0.0 reserved_MiB=0.0
```

A **MiB**, mebibyte, is a binary memory unit. The script allocates a small float32 tensor and writes ones into it, then synchronizes. **float32** uses a larger numerical representation than bf16. `allocated` counts live tensor storage; `reserved` includes unused blocks PyTorch keeps for reuse. An **allocator** manages these blocks. `del x` removes the script's last reference, reducing allocated memory; the cache remains reserved until `empty_cache()`.

Do not put `empty_cache()` into every training step. Repeatedly returning and reacquiring cached blocks can add overhead, and clearing the cache does not change the amount required by live tensors. Exiting your Python process normally releases its own allocations; stopping another user's process is not a memory-management technique for this lesson.

The OOM probe is optional but safe to inspect: it imposes a process-local allocator allowance of 32 MiB and requests 64 MiB. It never tries to consume all shared RAM. **[run on the Spark: error excerpt]**:

```text
OutOfMemoryError: CUDA out of memory. Tried to allocate 64.00 MiB.
```

The complete error in gpu_oom.json (local/historical artifact omitted) also reports the process-local allowance, free memory, and allocator statistics. The probe catches this deliberate exception, restores its limit, and prints **[run on the Spark]**:

```text
process-local limit restored; allocated_MiB=0.0
```

A real OOM is not a request to retry a larger allocation. Reduce your own workload, release your own live references, or end your process; first check the shared pool. If the operating system prints only `Killed`, system memory pressure may have killed the process before Python could handle an exception. That is a different symptom; Chapter 28b §28b.13 and Chapter 32 §32.8 cover the deeper diagnosis.

### Minutes 25–30: measure and save your first TFLOPS number

A **FLOP** is a floating-point arithmetic operation. **TFLOPS** counts trillions of such operations per second. The conventional dense square matmul count is `2 × n³`: for each result entry, multiply and add contributions across the inner dimension. “4096³ matmul” means two 4096-by-4096 input matrices, not a three-dimensional tensor.

The runnable [gpu_hello.py](../code/day0/gpu_hello.py) uses `torch.mm`, preallocates its output, fixes seed zero (the random-number sequence), warms the operation, and times completed repetitions. Run the command in the next experiment block. Copy your `n=4096` lines into the log entry below. Your visible result is your own throughput number, recorded together with shape, dtype, and raw output. Treat that number as the answer to a question, not a score: how close does a plain PyTorch matmul get to the Spark's archived 98 TFLOPS? One sweep answers it with a single value per size; it cannot tell you which differences between sizes are real. That is what the experiment adds. The author creates evidence under `runs/day0/`; your personal research log is intentionally yours to append.

## 4. A tiny measurement and a log

### 🔬 Do: matmul at three sizes

**Question.** Does increasing matrix size raise achieved arithmetic throughput (TFLOPS) on the Spark, and is any change between sizes larger than the sweep-to-sweep variation?

**Research move: a replication that tests a pattern, not just a number.** One sweep gives one ordering of three sizes. Repeating the sweep three times tells you which parts of that ordering are stable. A pattern you would build an explanation on (for example, "throughput peaks in the middle") must survive every repeat before you explain it.

**Hypothesis and prediction (write both in your log before running).** Predict the direction from `n=1024` to `n=4096` (rises / falls / rises then falls), and predict yes/no: "the ordering of the three sizes is the same in all three sweeps."

**Design.** Change only `n` across 1024, 2048 and 4096. Held fixed: bf16, five warm-up operations, five timed batches of 100 repetitions each, the timing method, the machine and the code. The smallest shape is the comparison baseline. The script divides batch time by repetition count, takes the median per-operation time, and computes `2*n**3 / seconds / 1e12`. Reusing the output tensor avoids timing a fresh allocation in every repetition. Timing includes submission overhead and the final synchronization; it is an achieved rate for this exact workload.

**Metric.** TFLOPS per size per sweep.

**Variance source (the error bar).** The range of each size's TFLOPS across the three sweeps. Each sweep's value is already a median of five batches, so the sweep-to-sweep range captures what changes between processes: kernel selection, clock state, and what else the GPU was doing.

**Command [run on the Spark]** (about 20–30 seconds under the lock, most of it Python and CUDA startup):

```bash
mkdir -p work/day0
flock ~/file.transformer/.gpu.lock timeout 120 bash -c \
  'for i in 1 2 3; do OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py --sizes 1024 2048 4096; done' \
  | tee work/day0/gpu_hello.txt
awk '/^n=/{split($1,a,"="); split($4,b,"="); t[a[2]]=t[a[2]]" "b[2]} END{for (n in t) print "n=" n " TFLOPS:" t[n]}' \
  work/day0/gpu_hello.txt | sort -t= -k2 -n
```

`tee` prints the lines and also keeps them as your raw output on the Spark; the `awk` line groups the three sweeps' TFLOPS by size.

| n | Sweep 1 TFLOPS | Sweep 2 | Sweep 3 | Range | Rank stable? |
|---|---|---|---|---|---|
| 1024 | | | | | |
| 2048 | | | | | |
| 4096 | | | | | |

<details><summary>Author's reference output (open after you have written your prediction and run yours)</summary>

One sweep on the Spark, 2026-10-06 **[run on the Spark: captured output]**:

```text
n=1024 dtype=bf16 median_ms=0.0295 TFLOPS=72.68 reps=100 trials=5
n=2048 dtype=bf16 median_ms=0.1856 TFLOPS=92.58 reps=100 trials=5
n=4096 dtype=bf16 median_ms=1.6631 TFLOPS=82.64 reps=100 trials=5
```

The captured rates rose from 1024 to 2048, then fell at 4096. **[run on the Spark]** The CPU-only count check printed `137438953472` for `2*4096**3`; dividing by the unrounded measured seconds gives the reported rate (this count treats multiplication and addition as separate operations, an accounting convention). The new three-sweep replication is pasted below.

</details>

**Analysis questions.** Is the 2048-versus-4096 gap larger than both sizes' ranges? Which size varies most between sweeps, and is it the smallest (where launch overhead is a larger share of 0.03 ms)?

**What would change your mind.** If 4096 matches or beats 2048 in any sweep, the "peak in the middle" pattern of the single sweep was noise, and no explanation of it is needed. If the ordering holds in all three sweeps with non-overlapping ranges, the dip is real for this workload, and Chapter 31 §31.3's model is where to look for why.

**What this does not show.** That "larger always means higher TFLOPS" (or lower), anything about other shapes, dtypes or the archived 8192³ measurement, or a theoretical peak. Matrix shapes, kernel selection, clock state and overhead can all change achieved throughput.

Three reference numbers help interpret later chapters:

| Number to remember | Meaning and evidence |
|---|---|
| **98 TFLOPS bf16** | Archived warmed 8192³ measurement, raw 97.65; Chapter 28 §28.8 and the canonical table in `AUTHORING.md`. This is achievable measured throughput, not a theoretical peak or today's 4096 result. |
| **262 GB/s** | Rounded archived read-bandwidth measurement, raw 261.9; Chapter 28 §28.4. **Bandwidth** is bytes moved per second, a different quantity from arithmetic throughput. |
| **121 GB** | Tutorial shorthand for the shared pool reported as `121` by `free -g`; its actual unit is GiB. Today's PyTorch device report was 121.69 GiB. It is total capacity, not all available for your model. |

The two performance references were not remeasured by this Day 0 task. Keep their workload conditions attached. No principle says your small matmul must reach the larger archived matmul's result. Likewise, a memory-heavy program can be limited by bytes moved rather than arithmetic operations. Chapter 31 §31.3 develops that comparison with a proper model.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** Measured output from the new reference folder (local/historical artifact omitted); 0.1018 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
day0-gpu1 (exit 0):
n=1024 dtype=bf16 median_ms=0.0298 TFLOPS=72.15 reps=100 trials=5
n=2048 dtype=bf16 median_ms=0.1859 TFLOPS=92.44 reps=100 trials=5
n=4096 dtype=bf16 median_ms=1.6391 TFLOPS=83.85 reps=100 trials=5
day0-gpu2 (exit 0):
n=1024 dtype=bf16 median_ms=0.0298 TFLOPS=72.09 reps=100 trials=5
n=2048 dtype=bf16 median_ms=0.1878 TFLOPS=91.47 reps=100 trials=5
n=4096 dtype=bf16 median_ms=1.5843 TFLOPS=86.75 reps=100 trials=5
day0-gpu3 (exit 0):
n=1024 dtype=bf16 median_ms=0.0298 TFLOPS=72.12 reps=100 trials=5
n=2048 dtype=bf16 median_ms=0.1873 TFLOPS=91.72 reps=100 trials=5
n=4096 dtype=bf16 median_ms=1.5972 TFLOPS=86.05 reps=100 trials=5
```

### 📓 Act: the researcher's log

**[expected: reader action]** Keep **one Day 0 log, on the laptop**: append an entry to `work/day0/log.md` there (the same file the Linux primer started; `mkdir -p work/day0` first if it does not exist), in the [research log format](../code/research/research_log_template.md). The raw output stays on the Spark in `work/day0/gpu_hello.txt`; bring it home with the Linux primer's copy step, run on the laptop: `rsync -ai learner@192.0.2.11:~/file.transformer/work/day0/ work/day0/from-spark/`. Do not create a second shared environment or edit anyone else's log entry.

```text
### Day 0: GPU quickstart, matmul at three sizes
Date (with timezone):
Question: does bf16 matmul TFLOPS rise with n, and is the ordering stable across three sweeps?
Prediction (written before running): direction 1024 -> 4096 ____ ; same ordering in 3/3 sweeps: yes / no
Result: n=1024 ____ ; n=2048 ____ ; n=4096 ____ TFLOPS (ranges ____); reps=100; trials=5; raw: work/day0/from-spark/gpu_hello.txt
Surprise:
Prediction score (hit = direction and yes/no both right; near = one right; miss = neither): ____
Next (repeat or extend one condition only, e.g. add n=8192, keeping everything else fixed):
Critique and my response:
```

**Score the prediction** against what you wrote before running. If you wrote "always" after one sweep, say so in the Surprise line.

**Open questions** (one line each):

1. Why can a 4096³ matmul reach fewer TFLOPS than a 2048³ one on the same GPU? [Chapter 31 §31.3](31_cuda_for_pytorch_users.md) and [Chapter 32](32_profiling_and_optimization.md)'s profiler show which kernel ran.
2. How close does 8192³ get to the archived 98 TFLOPS, and is the gap inside the range you measured? [Chapter 28 §28.8](28_dgx_spark_and_nvidia_platform.md).
3. What is the training-throughput consequence of a matmul's achieved TFLOPS? Chapter 28 §28.8's 10M-config run connects the two.

**Submit for critique.** Render the prompt on the laptop, replace its `TASK:` line with the Day 0 variant from [critique_prompt.md](../code/research/critique_prompt.md), and ask for a review against [rubric.md](../code/research/rubric.md) dimensions 1 and 5; ask especially whether your claim matches three sweeps:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: GPU quickstart/,$p' work/day0/log.md)" ABSTRACT=none RESULTS=none \
  RAW=work/day0/from-spark/gpu_hello.txt > work/day0/gpu_quickstart_critique_prompt.txt
```

Record the critique and a three-line response (agree / disagree with evidence / next step) in the entry. The next useful action should change or test one condition, not several at once.

**Done when** this prints `ok` on the laptop (it fails on a fresh clone):

```bash
test "$(grep -sc '^n=4096' work/day0/from-spark/gpu_hello.txt)" -ge 3 2>/dev/null \
  && test -s work/day0/gpu_quickstart_critique_prompt.txt \
  && sed -n '/^### Day 0: GPU quickstart/,/^### /p' work/day0/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

## 5. When it breaks

| Symptom | Likely distinction | Small next action |
|---|---|---|
| `nvidia-smi` cannot communicate with driver | Host problem or confined runner lacks device access | Compare your real SSH shell with the failing shell; record both; change no driver settings. |
| PyTorch CUDA availability is false | Wrong Python/build or hidden devices | Check `.venv/bin/python`, its info output, and whether `CUDA_VISIBLE_DEVICES` is intentionally empty. |
| Device mismatch error | An operation received CPU and CUDA tensors | Inspect `.device` on its operands; keep the returned `.to("cuda")` tensor. |
| GPU command waits silently | Another cooperating job holds the lock | Inspect existing activity; wait; never remove `.gpu.lock` to bypass ownership. |
| Implausibly high measured rate | Timed submission without completion | Synchronize before starting and after timed repetitions; use the supplied script. |
| CUDA out-of-memory exception | Live allocations, allocator limits, or shared pressure | Read the actual error and `free -g`; reduce your own workload; inspect allocated/reserved memory. |
| Only `Killed`, no Python exception | Possible operating-system memory pressure | Stop growing the workload; preserve output and inspect system health with Chapter 28b §28b.13. |
| Training exits 124 | The rehearsal timeout expired | Keep the partial log and inspect GPU cleanup; do not extend today's bounded run. |

Do not use a system restart, a package reinstall, or someone else's process termination as your first experiment. Begin with the failing command and its execution context. A diagnosis should explain why one route works while another fails.

## 6. Go deeper

| Need | Continue at |
|---|---|
| Shared RAM and its units | [Chapter 28 §28.4–§28.5](28_dgx_spark_and_nvidia_platform.md) |
| Matmul references and monitoring | Chapter 28 §28.8 and §28.11 |
| Driver, runtime, and correct Python | [Chapter 29 §29.2–§29.6](29_nvidia_dev_environment.md) |
| GPU execution and synchronization | [Chapter 31 §31.1 and §31.4](31_cuda_for_pytorch_users.md) |
| Memory allocator and bandwidth | Chapter 31 §31.3, §31.6–§31.7 |
| Profile a real training bottleneck | [Chapter 32 §32.2–§32.4 and §32.8](32_profiling_and_optimization.md) |

## 7. ✅ Check yourself

1. **Why do you read `free -g` during GPU work on the Spark?** *CPU and GPU share the system-memory pool, and the device-level `nvidia-smi` memory column is unsupported here. Use PyTorch counters for your own allocator too.*
2. **What does `y = x.to("cuda")` change?** *It gives `y` CUDA tensor storage. The original CPU tensor `x` remains alive until you release its references; unified physical memory does not erase device identity.*
3. **Why synchronize a timed matmul?** *Python can finish submitting work before the GPU finishes it. Synchronization before and after isolates completed timed work from earlier pending work.*
4. **Why can reserved memory remain after `del x`?** *PyTorch keeps freed blocks for reuse. `empty_cache()` can return unused blocks; it cannot free live tensors.*
5. **Can today's 4096 result disprove the archived 98 TFLOPS reference?** *No. They have different sizes and measurement conditions. Compare the same workload and preserve repeat measurements before making a broader claim.*

## Sources

Every page below was read on 2026-12-08, except source 4, where only the programming-model sections were read. The Spark outputs are the author's captures; the sources below support the statements about how the tools behave.

**Primary sources**

1. PyTorch, [CUDA semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html) (PyTorch 2.15 notes). "By default, GPU operations are asynchronous"; "time measurements without synchronizations are not accurate"; the caching allocator, `memory_allocated()`, `memory_reserved()`, `empty_cache()`; "Cross-GPU operations are not allowed by default" (§1; §2 entries 10, 12, 17, 18; §3 minutes 10–15 and 20–25).
2. NVIDIA, [DGX Spark known issues](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html). "On iGPU platforms, `nvidia-smi` will display 'Memory-Usage: Not Supported'" because integrated GPUs have no dedicated framebuffer memory (§2 entry 2; §3 minutes 0–5).
3. `free(1)`, `uptime(1)`, `flock(1)` and `timeout(1)` manual pages on the laptop (procps-ng, util-linux, GNU coreutils; read with `man`). `free -g` displays gibibytes; `available` estimates memory for new applications without swapping; `uptime` prints load averages for 1, 5 and 15 minutes; `timeout` exits 124 when the command times out (§1; §2 entries 4, 5, 13, 20).
4. NVIDIA, [CUDA C++ Programming Guide 13.0](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html). Kernels, threads and asynchronous launches behind the "queue, then synchronize" model (§1).

**Secondary sources to expand with**

- NVIDIA, `nvidia-smi` manual (`man nvidia-smi` on the Spark): every column of the status table and the `dmon` columns.
- PyTorch, `torch.cuda` API reference: `memory_summary`, `max_memory_allocated`, `set_per_process_memory_fraction`.
- Chapters 28, 29, 31 and 32 of this program for the measured Spark references.

**Unverified claims**

- The reading of the `nvidia-smi` header ("`CUDA Version` is the driver's supported CUDA level") and of the `dmon` columns (`sm`, `mem`) follows `nvidia-smi`'s own manual on the Spark; that manual is not installed on the laptop and was not opened on 2026-12-08 (unverified here).
- None of the `[run on the Spark]` outputs were re-run on 2026-12-08. The `awk` grouping command and the done-when check were tested on the laptop against the saved reference outputs.

Next: [Chapter 0: Foundations: what AI, machine learning and deep learning actually are →](00_foundations_ai_ml_deep_learning.md) (you have finished the required Day 0 chain; the other primers are reference, read when a chapter needs them).
