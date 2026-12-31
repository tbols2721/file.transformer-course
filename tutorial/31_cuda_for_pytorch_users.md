# Chapter 31: CUDA for PyTorch users: what the GPU actually does, and writing your own kernels with Triton

> **Level:** 301–401. Assumes Chapters 8 (attention algebra, FLOP counts), 15 (what backward stores), 22 (MFU, `torch.compile`, your Spark) and 25 (the tiled FlashAttention forward in PyTorch).
> **Goal:** Reason about why a GPU kernel is fast or slow from the execution model and the memory hierarchy (the roofline); use PyTorch's CUDA facilities (synchronization, events, streams, pinned memory, the caching allocator, TF32, cuDNN and the attention backends) correctly and measure each one; write, test and benchmark three Triton kernels, the third being a FlashAttention-style fused attention forward; compile and run one CUDA C++ kernel; and read the Triton code that `torch.compile` generates.
> **Code:** `code/nvidia/cuda_basics.py` (every measured demo of §31.1–31.8 and §31.13–31.14; without a GPU each section prints `needs CUDA`), `code/nvidia/triton_kernels.py` (the three kernels, their checks, benchmarks, a block-size sweep, and the inductor dump), `code/nvidia/test_triton_kernels.py` (real kernels on the Spark; Triton's CPU interpreter elsewhere). · notebook: [notebooks/nb31_cuda_for_pytorch_users.ipynb](../notebooks/nb31_cuda_for_pytorch_users.ipynb)

---

Everything in this chapter was run on the reader's DGX Spark unless a line is labelled otherwise; every number comes from the two scripts above and the logs are kept under `runs/ch31/`. The two commands that produced them:

```bash
# on the Spark, from ~/file.transformer (GPU jobs are wrapped in flock, one at a time)
flock .gpu.lock .venv/bin/python code/nvidia/cuda_basics.py --out work/chapters/ch31
flock .gpu.lock .venv/bin/python code/nvidia/triton_kernels.py --sweep --dump-inductor --out work/chapters/ch31
```

Local, on the x86 CPU machine, Triton's interpreter ran the same three kernels for correctness (`TRITON_INTERPRET=1 python code/nvidia/triton_kernels.py`); that is noted where it matters.

---

### 🧠 Think: the question behind this chapter

Can moving fewer bytes accelerate exactly the same arithmetic? Dao and colleagues asked that question for attention; read the [FlashAttention explainer](../paper/explainers/dao_flashattention_2205.14135.md). Counting only FLOPs misses intermediate tensors written to memory. Your narrower question is whether removing one intermediate helps this Spark after accounting for an extra input read. Treat “fusion is faster” as a hypothesis about this shape, not a property of every expression. The test case is $1+2x$ on a $4096\times4096$ bf16 tensor: computed as `x*2+1` it moves four tensors' worth of bytes (read $x$, write the intermediate, read it back, write the output); as one call that also reads a tensor of ones it moves three. If the operation is limited purely by memory bandwidth, time should scale with bytes.

Prediction: ____ (write it in your log before continuing): (a) eager time ÷ fused time = ___× (at, above or below the byte ratio 4/3?); (b) the effective bandwidth each arm reaches (logical bytes ÷ time) = ___ GB/s, compared with Chapter 28's measured copy bandwidth.

## 31.1 The execution model: plain words, then precise

**Plain words.** A CPU core is a fast, clever worker who finishes one task before starting the next. A GPU is a hall of 48 workshops (the *streaming multiprocessors*, SMs), each holding up to 1,536 slow, identical workers. The workers are organised in rows of 32 (a *warp*) that must all execute the same instruction at the same time. A workshop keeps dozens of rows resident and switches between them every cycle: while one row waits for data from memory (hundreds of cycles away), another row computes. The GPU is fast not because any worker is fast, but because nothing ever waits idle if there is enough independent work.

**Precise.** The CUDA Programming Guide defines the hierarchy you program against ([from docs](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html): §1.2 "Programming Model", with "Thread Blocks and Grids" and "Warps and SIMT"; the limits are in the ["Compute Capabilities"](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html) table: 1,024 threads per block, warp size 32; accessed 2026-12-08. The older address `docs.nvidia.com/cuda/cuda-c-programming-guide/` now redirects to this guide):

| level | what it is | how many on GB10 |
|---|---|---|
| **thread** | one instance of the kernel function, with its own registers | up to 1,536 resident per SM |
| **warp** | 32 threads scheduled together; one instruction stream (SIMT) | 48 resident per SM |
| **block** (thread block) | up to 1,024 threads that share an SM, its shared memory, and can `__syncthreads()` | you choose; limited by registers and shared memory |
| **grid** | all the blocks of one kernel launch; blocks execute independently, in any order, on any SM | you choose, often thousands |
| **SM** | the unit that holds blocks, issues warps, owns registers, shared memory and L1 | 48 |

The guide's rule, "the CUDA programming model requires that it be possible to execute thread blocks in any order, in parallel or in series", is the contract that makes the grid scale: a kernel written for 4 SMs runs unchanged on 48, the scheduler just drains the blocks faster. **SIMT** (single instruction, multiple threads) is what the warp enforces: all 32 threads run the same instruction; an `if` that splits a warp runs both branches with threads masked off, so divergent branches cost both paths.

**Occupancy and latency hiding.** A memory load takes hundreds of cycles. The SM hides that by switching to another resident warp, so throughput depends on how many warps are resident, the *occupancy*. What limits it is what each thread consumes. `torch.cuda.get_device_properties(0)` reports the budget [run on the Spark]:

```
  name                               NVIDIA GB10
  major 12  minor 1                                  (compute capability 12.1)
  multi_processor_count              48
  warp_size                          32
  max_threads_per_multi_processor    1536
  max_threads_per_block              1024
  regs_per_multiprocessor            65536
  shared_memory_per_multiprocessor   102400  = 100 KiB
  shared_memory_per_block            49152  = 48 KiB
  shared_memory_per_block_optin      101376  = 99 KiB
  L2_cache_size                      25165824  = 24 MiB
  total_memory                       130661138432  = 121.7 GiB
  memory_bus_width                   256
  memory_clock_rate                  8533000  kHz = 8.533 GHz
  clock_rate                         2418000  kHz = 2.418 GHz
  is_integrated                      1
  -> max resident warps per SM = 48; registers per thread at full occupancy = 42
  -> whole GPU: 73,728 resident threads max
```

**Worked example.** A kernel compiled to 64 registers per thread: $65{,}536 / 64 = 1{,}024$ resident threads $= 32$ warps of the 48 possible, so 67 % occupancy. At 128 registers: 512 threads, 16 warps, 33 %. Shared memory limits the same way: a block that asks for 48 KiB of the SM's 100 KiB allows two resident blocks (each block also costs 1 KiB that the system reserves, which is why the opt-in maximum is 99 KiB; a 50 KiB block would allow only one). That is the whole reason Triton exposes `num_warps` and the block sizes (§31.11): bigger tiles mean more registers per thread, fewer resident warps, less latency hiding; smaller tiles mean more trips to memory. Neither extreme wins, so you measure.

Three more facts to carry from the printout. The GPU holds at most 73,728 threads at once, so a problem with fewer independent elements than that cannot fill it (the $128\times128$ matrices of Chapter 22.5's 1.1M model are 16,384 elements). The GPU clock is 2.4 GHz, slower than your CPU's. And `is_integrated = 1`: this GPU shares its memory with the CPU, which §31.2 and §31.6 return to.

---

## 31.2 The memory hierarchy

From the registers outward, with sizes from the printout above and from NVIDIA's Blackwell tuning guide (https://docs.nvidia.com/cuda/blackwell-tuning-guide/, §1.4.2):

| level | scope | size on GB10 | rough speed | who manages it |
|---|---|---|---|---|
| registers | per thread | 65,536 × 32-bit per SM (256 KiB per SM, 12 MiB total) | one per cycle per thread | the compiler |
| shared memory / L1 | per block / per SM | 100 KiB per SM reported by the driver (the tuning guide lists 128 KB for CC 12.0; we report the measured figure); 48 KiB per block by default, 99 KiB opt-in | tens of TB/s aggregate | you (shared), hardware (L1) |
| L2 | whole GPU | 24 MiB | roughly 1–2 TB/s **(unverified; not measured here)** | hardware |
| DRAM | whole machine | 121.7 GiB visible to CUDA, of 128 GB LPDDR5x unified memory | 273 GB/s nominal (256-bit × 8.533 GT/s; NVIDIA's DGX Spark page quotes 273 GB/s: https://www.nvidia.com/en-us/products/workstations/dgx-spark/) | the caching allocator (§31.7) |

Two of these numbers organise the rest of the chapter. **273 GB/s** is small: an H100's HBM3 is about 3.3 TB/s (NVIDIA's published figure; **(unverified)** here), so every byte that leaves the chip takes the Spark twelve times longer to move than a data-centre GPU (the H100's arithmetic is also about eight times faster, 802 against 98 TFLOPS measured, so the two ridge points of §31.3 end up within a factor of 1.5 of each other). And **100 KiB of shared memory per SM** is the tile budget of every fused kernel: FlashAttention's tiles (Chapter 25.4) are sized so that a $Q$ tile, a $K$ tile, a $V$ tile and the $b_q\times b_k$ score block fit in it. With $d=64$ in bf16, 64-row tiles are $8$ KiB each; $128\times 128$ scores in fp32 are 64 KiB. That is why the sweep in §31.11 stops at 128.

**What "unified" changes.** On a discrete GPU, host RAM and GPU memory are separate chips joined by PCIe (about 25–50 GB/s). On the Spark they are the same LPDDR5x. `total_memory` is 121.7 GiB because the driver reserves part of the 128 GB for the CPU side. A copy "from host to device" is still a copy, one DRAM region to another, and it still goes through the copy engine; §31.6 measures what that costs and finds it is far from free.

---

## 31.3 Arithmetic intensity and the roofline

**Plain words.** Every kernel does some arithmetic and moves some bytes. If the arithmetic takes longer, it is *compute-bound*; if the bytes take longer, *memory-bound*. The ratio FLOPs per byte is the kernel's **arithmetic intensity**, and the machine has one number, the *ridge point*, that separates the two regimes: peak FLOP/s divided by peak bytes/s.

[Chapter 40](40_numerics_and_mixed_precision.md) shows how the number format changes both the arithmetic intensity and the error.

**The two ceilings, measured** (`--section peak`) [run on the Spark]:

```
  matmul 4096^3 float32 :     7.24 ms  =   19.0 TFLOPS
  matmul 4096^3 bfloat16:     1.65 ms  =   83.3 TFLOPS
  matmul 8192^3 bfloat16:    11.66 ms  =   94.3 TFLOPS
  matmul 8192^3 float16 :    11.66 ms  =   94.3 TFLOPS
  copy 1 GiB -> 1 GiB :    8.68 ms =  247.5 GB/s moved (read+write)
  sum  1 GiB (read)   :    4.46 ms =  240.8 GB/s
  -> peak used for the roofline: 94.3 TFLOPS (bf16/fp16), 248 GB/s; ridge point = 381 FLOP/byte
```

So the bf16 tensor cores deliver 94 TFLOPS on a large matmul in this run (100.0 in an earlier run the same morning; the GPU's clock moves with temperature and with whatever else is on the machine, the canonical large-GEMM figure is 98 TFLOPS, Chapter 28 §28.8; Chapter 22.1 guessed 125 from the FP4 marketing figure, and this measurement replaces that guess), fp32 without TF32 gets 19, and a streaming copy reaches 248 GB/s, 91 % of the 273 GB/s nominal (the earlier run's copy was 246 GB/s and its read-only sum 265 GB/s; the canonical figures are 246 copy / 262 read, Chapter 28 §28.4). The ridge point is $94.3\cdot10^{12} / 247.5\cdot10^{9} = 381$ FLOP per byte: a kernel must do about 380 flops for every byte it moves, or it is waiting on memory.

**Worked example, by hand.** Softmax over the rows of a $4096\times4096$ bf16 matrix. Bytes: read 16.8 M elements × 2 B and write them back, $67.1$ MB. At 248 GB/s that is $0.271$ ms at best. FLOPs: about five per element (max, subtract, exp, sum, divide), $83.9$ MFLOP; at 94 TFLOPS that is $0.0009$ ms. Intensity $83.9\text{M}/67.1\text{M} = 1.25$ FLOP/B, three hundred times below the ridge. The kernel is memory-bound by a wide margin and the best it can do is the 0.27 ms the bytes take. Now the matmul $4096^3$: $2\cdot4096^3 = 137.4$ GFLOP, three matrices of 33.5 MB each = 100.7 MB, intensity 1,365. At peak it needs 1.46 ms of arithmetic and 0.41 ms of traffic: compute-bound.

**Measured points** (same section; each row times the op with CUDA events and divides the analytic FLOP and byte counts by the time):

```
  op                                   FLOP/byte   ms     TFLOPS   GB/s   bound
  matmul 4096^3 bf16                     1365.3   1.667    82.44    60.4  compute
  bmm 64 x 512^3 bf16                     170.7   0.429    40.00   234.4  memory
  softmax rows (4096 x 4096) bf16           1.2   0.282     0.30   238.0  memory
  layernorm (4096 x 4096) bf16              2.0   0.303     0.44   221.3  memory
  x * 2 + 1 eager, 2 kernels (4096^2) bf16      0.2   0.556     0.06   241.3  memory
  torch.add(x, 1, alpha=2) 1 kernel bf16      0.5   0.282     0.12   238.2  memory
  attention naive T=2048 (B4 H8 d64)       31.0   7.422     4.63   149.2  memory
  attention SDPA T=2048 (B4 H8 d64)      1024.0   0.383    89.65    87.5  compute
```

![Roofline of the Spark](figures/ch31_roofline.png)

To draw the figure from your own measurements, run `.venv/bin/python code/nvidia/cuda_basics.py --section figure` after the `peak` section has written `work/chapters/ch31/roofline.json`. It writes `work/chapters/ch31/ch31_roofline.png`; `--figure` names another file.

Read the figure with the table. The big matmul sits under the flat roof at 82 of 94 TFLOPS. The softmax and LayerNorm sit on the sloped roof at 220–240 GB/s: they are at the memory ceiling, there is nothing left to optimise in them except the number of bytes; the softmax's 0.282 ms is the hand calculation's 0.271 ms plus 4 %. The $64\times512^3$ batched matmul, the shape of a per-token FFN at $d=512$, has intensity 171, below the ridge, and indeed runs at 234 GB/s and 40 TFLOPS: on this machine a $512$-wide matmul is memory-bound. (Chapter 22.5's rule "matmuls are compute-bound" needs the qualifier "when $d$ is a few thousand"; with 273 GB/s the ridge is high.) Naive attention is the instructive point: its FLOP count equals SDPA's, but it writes and reads the $T\times T$ score and probability matrices (four passes of $B\cdot H\cdot T^2$ elements), so its intensity drops from 1,024 to 31 and it runs at 4.6 TFLOPS, 19× slower than the fused kernel. Same arithmetic, 19× the time: that is Chapter 25.4's IO argument measured.

**What fusion buys.** The historical rows above time different functions: `x * 2 + 1` and `torch.add(x, 1, alpha=2)`, which computes `x + 2`. They do not establish an equal-function speedup. The corrected comparison (`code/research/experiments/ch31_fusion.py`, the 🔬 Do block below) allocates `ones = torch.ones_like(x)` outside timing and uses `torch.add(ones, x, alpha=2)` for $1+2x$, counting two input reads and one output write; on the Spark it measured 0.551 ms eager against 0.417 ms for the single call, 1.32×. A chain `y = relu(x * a + b)` is three kernels and six passes; fused, it is two passes and, at the memory ceiling, up to three times faster. The arithmetic never changes; the intensity rises because the denominator shrinks. This is the 🧠 question answered on one shape: the measured 1.32× sits next to the 4/3 = 1.33 ratio of logical bytes, and both arms move their bytes at about 242–244 GB/s, close to the 246 GB/s copy ceiling of Chapter 28. Bytes, not launches or arithmetic, explain the gain here; that rules out "fewer kernels" as the whole story (the fused call still reads the extra tensor of ones). It does not show the same on a small tensor, where launch overhead can dominate; the 🔬 Do block repeats the measurement and the open questions point at that shape. §31.12 shows `torch.compile` doing exactly this to RMSNorm (6.4× measured), and §31.10–31.11 do it by hand for softmax and attention.

---

## 31.4 How a PyTorch op becomes a kernel, and why `time.time()` lies

**The path.** `torch.matmul(a, b)` on CUDA tensors goes: Python binding → the **dispatcher**, which picks an implementation by the tensors' device and dtype keys (`CUDA`, `BFloat16`, plus `Autograd` wrapping it) → the **ATen** function `at::matmul` → for a plain matmul, a call into **cuBLAS** (`cublasGemmEx` or cuBLASLt); for a convolution, **cuDNN**; for softmax, LayerNorm, index operations and most element-wise work, a hand-written CUDA kernel in ATen's own `native/cuda/` directory; for `scaled_dot_product_attention`, one of four backends (§31.14). The C++ side *enqueues* the kernel on a CUDA **stream** and returns. Nothing has run yet.

**Asynchronous execution.** PyTorch's CUDA semantics note (https://docs.pytorch.org/docs/stable/notes/cuda.html, "Asynchronous execution") states it plainly: "When you call a function that uses the GPU, the operations are enqueued to the particular device, but not necessarily executed until later." So a wall clock stopped right after `c = a @ b` measures the enqueue, not the matmul. The section `--section sync` shows this on an $8192^3$ bf16 matmul [run on the Spark]:

```
  matmul 8192^3 bf16, time.perf_counter() WITHOUT synchronize :    0.009 ms  <- launch cost only
  same, with torch.cuda.synchronize() before stopping        :   15.132 ms
  same, CUDA events (start.record / end.record / elapsed)     :   11.860 ms
  same, followed by c[0,0].item() (an implicit sync)          :   12.029 ms
```

Nine microseconds for 1.1 TFLOP would be a 120 PFLOPS GPU, which does not exist; the matmul had not run. The three honest methods agree at 12–15 ms (the `synchronize` version also includes the host's wait-and-wake overhead (unverified: the 3 ms gap was not investigated); events and `.item()` agree to 1.5 %). The pattern used by every timing in this chapter:

```python
start = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
start.record()                      # a marker in the stream, timestamped when the GPU reaches it
for _ in range(iters): fn()
end.record()
torch.cuda.synchronize()            # wait for the GPU to pass `end`
ms = start.elapsed_time(end) / iters
```

Events are timestamps placed *in the stream*, so they measure GPU time without the host's launch gaps. The `.item()` line is the one to remember for the other direction: any call that needs a value on the CPU (`.item()`, `.cpu()`, `print(tensor)`, `if tensor > 0`, `tensor.tolist()`) blocks until the GPU catches up. One of those inside a training loop turns an asynchronous pipeline into a synchronous one.

**How much a launch costs.** The same section runs 2,000 one-element additions:

```
  2000 tiny kernels (x = x + 1 on one float):    3.6 us/op to enqueue,    3.6 us/op including the GPU; with .item() after each:    8.7 us/op
```

Each launch costs about 3.6 µs of host time and the GPU keeps up, so the queue never fills; a `.item()` after every op more than doubles it. A kernel that does less than ~4 µs of work is launch-bound, which is the fate of every element-wise op on Chapter 22.5's 1.1M model and the second reason (after bytes) that fusion matters.

---

## 31.5 Streams: when two jobs overlap, and when they do not

A **stream** is a queue of GPU work that executes in order; work on different streams may execute concurrently if the hardware has room. PyTorch runs everything on the default stream unless you say otherwise:

```python
s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
s1.wait_stream(torch.cuda.current_stream())    # a and b were made on the default stream: wait for them
s2.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s1): job(a)
with torch.cuda.stream(s2): job(b)
torch.cuda.current_stream().wait_stream(s1)   # make the default stream wait for both
torch.cuda.current_stream().wait_stream(s2)
```

The CUDA note warns that a tensor used on a second stream must outlive that stream's work (`tensor.record_stream(s)` tells the allocator), and that backward runs on the streams its forward ran on. The measurement (`--section streams`) asks whether two independent matmuls get faster on two streams [run on the Spark]:

```
  job                      one stream   two streams   ratio
  matmul 512^3 bf16 x2         0.013 ms     0.034 ms    0.38x
  matmul 2048^3 bf16 x2        0.366 ms     0.331 ms    1.11x
  matmul 8192^3 bf16 x2       22.047 ms    21.823 ms    1.01x
  sum of 4 MiB vector x2       0.017 ms     0.032 ms    0.52x
  D2H copy 256 MiB + matmul 4096^3: serial 6.019 ms, copy on a side stream 4.981 ms (1.21x)
```

Honest reading: no speedup to speak of. The tiny jobs got *slower* (the stream switches and the two `wait_stream` events cost more than the 13 µs of work). The $2048^3$ pair gained 11 %, because one $2048^3$ matmul does not quite fill 48 SMs and the second fills the gaps. The $8192^3$ pair gained nothing because each one already saturates the GPU; there is nothing to overlap with. The one real win is the last line: a copy runs on the copy engine, not the SMs, so a host-device transfer on a side stream overlaps with compute, and that is the pattern data loaders use (`DataLoader(pin_memory=True)` plus `non_blocking=True`). Streams buy concurrency only between jobs that use different resources or leave the SMs partly idle.

---

## 31.6 Pinned memory and `non_blocking` on a unified-memory machine

The CUDA note: "Host to GPU copies are much faster when they originate from pinned (page-locked) memory", and "if you overuse pinned memory, it can cause serious problems when running low on RAM." Pinned memory is host memory the OS promises not to page out, so the copy engine can read it by DMA without the driver staging it through a pinned bounce buffer. On the Spark the host and device memory are the same chips, so is any of this still true? `--section pinned` copies 256 MiB each way [run on the Spark]:

```
  H2D pageable -> cuda              :   11.04 ms =   24.3 GB/s
  H2D pinned   -> cuda              :    4.55 ms =   59.0 GB/s
  H2D pinned   -> cuda non_blocking :    4.54 ms =   59.1 GB/s
  D2H cuda -> pageable              :   12.39 ms =   21.7 GB/s
  D2H cuda -> pinned                :    4.55 ms =   59.0 GB/s
  D2D cuda -> cuda (clone)             :    2.18 ms =  246.1 GB/s moved
  pin_memory() of 256 MiB itself cost 5.5 ms (page-locking + copy)
  returned to Python after 0.017 ms (pinned, non_blocking) vs 11.088 ms (pageable, non_blocking)
```

Three things to see. First, unified memory does **not** make host-device copies free: a pageable copy runs at 24 GB/s, a device-to-device copy at 246 GB/s. The copy engine path for pageable host memory is the same staged path as on a discrete GPU. Second, pinning gives 2.4× (59 GB/s), still a quarter of DRAM bandwidth; and pinning itself costs 5.5 ms for 256 MiB, most of what the copy saves (pin plus pinned copy is 10.1 ms against 11.0 ms pageable), so pin once and reuse (which is what the DataLoader's pinned buffers do), never pin per batch. Third, `non_blocking=True` is only asynchronous from pinned memory: the pageable copy returned to Python after the full 11 ms, the pinned one after 17 µs. The driver has to copy pageable memory synchronously because the pages could move. So the rule is unchanged on the Spark: pin the buffer once, copy with `non_blocking=True`, and let the copy overlap with compute on a side stream (§31.5). The research question here was whether unified memory makes host-device copies free; the measurement answers *no*, with a tenfold gap (24 versus 246 GB/s) between pageable copies and device-to-device copies, and it rules out skipping pinned buffers on the Spark. Each row is one timing of 256 MiB, so read a difference of a few percent, such as 59.0 versus 59.1 GB/s, as no difference.

---

## 31.7 The caching allocator

`torch.empty(..., device="cuda")` does not call `cudaMalloc` every time. `cudaMalloc` and `cudaFree` are slow and synchronise the device, so PyTorch keeps freed blocks in a cache and hands them out again. The CUDA note ("Memory management") gives the vocabulary: `memory_allocated()` is what tensors hold, `memory_reserved()` is what the allocator holds from the driver, and "unused memory managed by the allocator will still show as if used in `nvidia-smi`." `--section allocator` [run on the Spark]:

```
  start                                    allocated      96 MiB  reserved      96 MiB
  x = 1 GiB tensor                         allocated    1120 MiB  reserved    1120 MiB
  y = 1 MiB tensor                         allocated    1121 MiB  reserved    1122 MiB
  del x (cached, not returned)             allocated      97 MiB  reserved    1122 MiB
  z = 512 MiB (reuses x's block)           allocated     609 MiB  reserved    1122 MiB
  del all + empty_cache()                  allocated      96 MiB  reserved      96 MiB
  small tensors (<1 MiB) come from 2 MiB segments:
  10 x 4 KB tensors                        allocated      96 MiB  reserved      98 MiB
```

(The 96 MiB at "start" is the roofline section's leftover workspace.) `del x` drops `allocated` by a gigabyte and leaves `reserved` alone; `z` is carved out of x's old block without a driver call; `empty_cache()` returns the cache to the driver. Small tensors share 2 MiB segments, large ones get their own.

**Fragmentation.** The cache can hold plenty of free memory and still fail an allocation, when no single cached block is big enough. The script provokes it with the classic pattern, a sequence of growing tensors each freed before the next (a generation loop whose KV cache grows every step, a validation pass with a longer sequence):

```
  growing-size pattern (32 tensors of 16..512 MiB, each freed before the next), default allocator:
    allocated now      96 MiB, reserved    8544 MiB, peak allocated   1121 MiB, segments 35, cudaMalloc calls 65
  same pattern in a subprocess with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True:
    allocated now       0 MiB, reserved     520 MiB, peak allocated    512 MiB, segments 0, cudaMalloc calls 26
```

With the default allocator, no cached block ever fits the next, larger request, so every step calls `cudaMalloc` for a new segment and the old ones sit idle: 8,544 MiB (8.3 GiB) reserved to hold a peak of 1.1 GiB. That "OOM with memory to spare" is fragmentation, and the symptom in `torch.cuda.memory_stats()` is `num_alloc_retries` climbing. The fix the note documents, `expandable_segments:True`, lets a segment grow by mapping more pages into it instead of allocating a new one: 520 MiB reserved for a 512 MiB peak. There is no reason not to set it in `~/.bashrc` on the Spark (`export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; the note for PyTorch 2.15 documents the variable as `PYTORCH_ALLOC_CONF` and says the older name "is its alias and is provided only for backward compatibility" [from docs]). The other knobs the note lists: `max_split_size_mb` (stop splitting big blocks into small ones), `garbage_collection_threshold` (reclaim before OOM), `backend:cudaMallocAsync` (hand the job to the driver's own pool).

---

## 31.8 TF32, cuDNN benchmark mode, and the price of determinism

For a unified treatment of rounding, accumulation, master weights, loss scaling and per-device autocast behavior, see Chapter 40 §§40.1–6 (TF32 is §40.5, fp8 §40.6); Chapter 18 §18.9 is the shorter version.

**TF32.** Tensor cores run fp32 matmuls by rounding the inputs to a 10-bit significand ("TensorFloat-32"; the products and sums are still fp32). The CUDA note ("TensorFloat-32 (TF32) on Ampere (and later) devices") says PyTorch leaves it **off** for matmuls by default and on for cuDNN convolutions, and names `torch.set_float32_matmul_precision("high")` as the broader way to turn it on. The note for PyTorch 2.15 says the old `allow_tf32` flags are "going to be deprecated" in favour of the `torch.backends.fp32_precision` settings; `torch.backends.cuda.matmul.allow_tf32` still exists in torch 2.15 [run here]. `--section tf32` [run on the Spark]:

```
  set_float32_matmul_precision('highest') allow_tf32=False:    7.25 ms =   19.0 TFLOPS, max rel err vs fp64 3.05e-06
  set_float32_matmul_precision('high'   ) allow_tf32=True :    3.68 ms =   37.4 TFLOPS, max rel err vs fp64 3.04e-04
  bf16 inputs (fp32 accumulate)                       :    2.50 ms, max rel err vs fp64 3.92e-03
  256 x (1 + 2^-11): fp32 = 256.125 (exact 256.125), TF32 = 256.0  (TF32 rounds 1 + 2^-11 to 1.0 before multiplying)
```

TF32 is 2.0× faster on this GPU and 100× less accurate ($3.0\cdot10^{-4}$ relative, against $3.1\cdot10^{-6}$ for true fp32); bf16 inputs are faster still and another 13× less accurate. The last line shows the mechanism with a number you can check: $1 + 2^{-11}$ needs 11 significand bits, fp32 has 23 and keeps it, TF32 has 10 and rounds it to $1.0$ (round-half-to-even; truncation would give the same result, so this demo cannot tell which the hardware does), so a row of 256 of them sums to 256.0 instead of 256.125. (The demo uses a $256\times256$ matmul because cuBLAS runs a $1\times1$ product on ordinary fp32 units, where TF32 never applies.) The note's own figure for an A100 is 7× speed and "2 orders of magnitude" of error. For training, TF32's error is below bf16's and nobody has shown it to hurt; the chapter's view is: set `"high"` on any fp32 training run, keep `"highest"` when you are checking gradients (Chapter 15.9) or reproducing a CPU number to the last digit.

**cuDNN benchmark.** `torch.backends.cudnn.benchmark = True` makes cuDNN time every available convolution algorithm on the first call of each new shape and reuse the winner (https://docs.pytorch.org/docs/stable/notes/randomness.html explains the interaction with determinism). `--section cudnn` on a $32\times64\times128\times128$ bf16 input, $3\times3$ to 128 channels:

```
  cudnn.benchmark=False: first call  160.81 ms (includes algorithm search), steady  2.575 ms
  cudnn.benchmark=True : first call    2.58 ms (includes algorithm search), steady  2.581 ms
```

Here the heuristic already picked the fastest algorithm, so the steady times tie; the 161 ms first call is cuDNN loading its kernels, paid once either way (the benchmark=True run came second and found them loaded). The flag matters for unusual shapes and costs a re-search for every new input shape, so it is wrong for variable-size inputs. Transformers do no convolutions, so for this tutorial it only matters in Chapter 26's ViT patch embedding.

**Determinism.** Some CUDA kernels sum in an order decided by which thread arrives first (atomic adds), so two runs differ in the last bits. `torch.use_deterministic_algorithms(True)` switches to deterministic kernels where they exist and raises an error where they do not; the randomness note documents it, and cuBLAS additionally needs `CUBLAS_WORKSPACE_CONFIG=:4096:8` in the environment before it starts (the CUDA note's "cuBLAS workspaces" section). `--section determinism` runs in a subprocess with that variable set [run on the Spark]:

```
    deterministic=False index_add_ (4M rows -> 1024)          :  16.245 ms, two runs bitwise equal: False
    deterministic=False embedding backward                    :  82.164 ms, two runs bitwise equal: True
    deterministic=False SDPA backward (B4 H8 T2048 d64 bf16)  :   1.724 ms, two runs bitwise equal: False
    deterministic=True  index_add_ (4M rows -> 1024)          :  57.141 ms, two runs bitwise equal: True
    deterministic=True  embedding backward                    : 128.143 ms, two runs bitwise equal: True
    deterministic=True  SDPA backward (B4 H8 T2048 d64 bf16)  :   2.956 ms, two runs bitwise equal: True
```

The nondeterminism is real (`index_add_` and the FlashAttention backward gave different bits on two identical calls) and the deterministic versions cost 1.6–3.5× on these ops. The embedding backward happened to be bitwise stable here without the flag; that is luck, not a guarantee. Chapter 22.1's observation that two identical GPU runs of the lab GPT differ in the fourth decimal most likely comes from these kernels: the attention backward and the embedding gradient's scatter (unverified: the lab GPT runs were not repeated under the deterministic flag).

---

## 31.9 Triton from zero: the programming model and kernel 1

**What Triton is.** The Triton documentation (https://triton-lang.org/) describes it as "a language and compiler for parallel programming" that provides "a Python-based programming environment for productively writing custom DNN compute kernels capable of running at maximal throughput on modern GPU hardware." The idea that makes it teachable: you do not write what one *thread* does, as in CUDA C++; you write what one *program* (one block of the grid) does to a *block of elements*, as array operations. Triton's compiler decides how the block's elements map onto the warps and threads, which values live in registers, when to use shared memory, and how to coalesce the loads. It is also what `torch.compile` emits for GPUs (§31.12), so reading Triton is reading inductor's output.

**The model, in five primitives.**
- `tl.program_id(axis)`: which block of the grid this program is (like `blockIdx.x`).
- `tl.arange(0, BLOCK)`: a vector of `BLOCK` consecutive indices; `BLOCK` must be a compile-time constant (`tl.constexpr`) and a power of two.
- Pointer arithmetic: `x_ptr + offs` is a *vector* of addresses.
- `tl.load(ptrs, mask=, other=)` / `tl.store(ptrs, vals, mask=)`: gather and scatter a block, with a mask for the lanes that fall outside the data.
- Reductions and matmuls on blocks: `tl.max`, `tl.sum`, `tl.dot`, `tl.exp`, and so on, each applied to a whole block.

**Kernel 1: vector add**, line by line (this is Triton's own first tutorial, https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html, with the comments made longer):

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)                     # which block of the grid am I?
    offs = pid * BLOCK + tl.arange(0, BLOCK)        # the BLOCK element indices this program owns
    mask = offs < n                                 # the last block may run past the end
    x = tl.load(x_ptr + offs, mask=mask)            # (BLOCK,) gather from global memory
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x + y, mask=mask)      # one fused read-read-add-write

def triton_add(x, y, BLOCK=1024):
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, BLOCK),)                 # one program per BLOCK elements
    add_kernel[grid](x, y, out, n, BLOCK=BLOCK)     # tensors are passed as pointers
    return out
```

- `@triton.jit` compiles the function the first time it is called with a new combination of `constexpr` values and argument dtypes; later calls reuse the binary.
- `pid * BLOCK + tl.arange(0, BLOCK)`: program 0 owns elements 0…1023, program 1 owns 1024…2047. The grid has `cdiv(n, 1024)` programs; for $n = 10{,}000$ that is 10, and the tenth owns indices 9216…10239, of which only 9216…9999 exist. Hence the mask.
- `tl.load(..., mask=mask)`: masked lanes are not read (reading past the end of the buffer is the "illegal memory access" of §31.15). An `other=` value fills them if you need one.
- `x + y` is a block operation. Triton compiles it so that consecutive lanes are consecutive threads reading consecutive addresses, the *coalesced* pattern that gets full bandwidth; you did not have to think about it.
- `add_kernelgrid (not included in public edition)`: the launch. PyTorch tensors become pointers, Python ints become scalar arguments.

Checked and timed [run on the Spark]:

```
  add     n=16,777,216: max |triton - torch| = 0.0e+00
  add 64M bf16     : triton 1.674 ms (240 GB/s)   torch 1.664 ms (242 GB/s)
```

Bit-identical, and both at 240 GB/s: the memory ceiling of §31.3. There is no faster vector add on this machine; the roofline says so.

**The same kernel on the CPU.** Set `TRITON_INTERPRET=1` and Triton runs kernels in a NumPy-based interpreter (https://triton-lang.org/main/programming-guide/chapter-3/debugging.html: it lets you "run Triton programs on the CPU and inspect the intermediate results of each operation"; it does not support bf16 and is slow). That is what `test_triton_kernels.py` uses when there is no GPU, and it worked on the authoring machine (torch 2.14 CPU, `triton` 3.8.0 installed with `uv pip install triton`) [run here]:

```
triton 3.8.0, torch 2.14.1+cpu, device cpu, interpreter=True
--- correctness (device=cpu, interpreter=True, dtype=torch.float32) ---
  add     n=   10,000: max |triton - torch| = 0.0e+00
  softmax (64 x 1000, non-power-of-2 cols=True): max |triton - torch| = 3.7e-09
  attention B1 H2 T100 D32 causal=True  tiles 16x16: max |triton - sdpa(fp32)| = 5.4e-07, ...
  attention B1 H2 T100 D32 causal=False tiles 16x16: max |triton - sdpa(fp32)| = 5.4e-07, ...
```

So you can develop and unit-test a kernel on a laptop and only benchmark on the Spark. Put a Python `print(x)` inside the kernel and the interpreter prints the block.

---

## 31.10 Kernel 2: fused row softmax

**Why eager softmax is memory-bound.** Triton's softmax tutorial (https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) counts: a naive five-step softmax over an $M\times N$ matrix "requires reading $5MN + 2M$ elements from DRAM and writing back $3MN + 2M$ elements". PyTorch's `torch.softmax` is already a single fused kernel, so the honest comparison is fused versus fused; what the exercise teaches is how to write a reduction.

**One program per row.** The kernel loads an entire row into registers (so `BLOCK` must be at least the row length, rounded up to a power of two), reduces across it, and writes it back: one read, one write.

```python
@triton.jit
def softmax_kernel(x_ptr, out_ptr, n_cols, stride_row, BLOCK: tl.constexpr):
    row = tl.program_id(0)                          # one program per row
    cols = tl.arange(0, BLOCK)                      # BLOCK >= n_cols, power of two
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_row + cols, mask=mask, other=-float("inf"))  # (BLOCK,)
    x = x.to(tl.float32)                            # do the math in fp32 whatever the storage dtype
    m = tl.max(x, axis=0)                           # row max (a reduction across the block)
    e = tl.exp(x - m)                               # masked lanes: exp(-inf) = 0
    s = tl.sum(e, axis=0)
    y = e / s
    tl.store(out_ptr + row * stride_row + cols, y.to(out_ptr.dtype.element_ty), mask=mask)
```

The `other=-inf` is the Chapter 2 trick: padding lanes contribute $e^{-\infty}=0$ to the sum and never win the max. `x.to(tl.float32)` is the mixed-precision discipline of Chapter 18.9 applied inside a kernel: bf16 in, fp32 arithmetic, bf16 out. The wrapper picks `BLOCK = triton.next_power_of_2(n_cols)` and `num_warps` by row length (4 warps up to 2,048 columns, 8 up to 8,192, 16 beyond): a longer row needs more threads to hold it in registers.

Checked and timed against `torch.softmax` [run on the Spark]:

```
  softmax (4096 x 4096, non-power-of-2 cols=False): max |triton - torch| = 6.0e-05
  softmax  4096x4096 : triton 0.274 ms (245 GB/s)   torch 0.286 ms (235 GB/s)
  softmax  8192x1024 : triton 0.138 ms (243 GB/s)   torch 0.149 ms (225 GB/s)
  softmax 32768x128  : triton 0.051 ms (330 GB/s)   torch 0.021 ms (796 GB/s)
```

On long rows the twenty-line kernel matches or slightly beats PyTorch, and both are at the 245 GB/s ceiling; the error of $6\cdot10^{-5}$ is bf16 output rounding. The last row is the lesson in the other direction: with 128-column rows, the 8 MB input and 8 MB output fit in the 24 MiB L2, so PyTorch's kernel, which packs several rows per block, runs at an L2-fed "796 GB/s"; ours assigns four warps (128 threads) to 128 elements, one element per thread, with a full launch and two reductions per row, and is 2.4× slower. Occupancy (§31.1) is the diagnosis: 32,768 programs of 128 threads each doing almost nothing. The fix would be a second `constexpr`, rows-per-program, which is the first thing to try when a kernel's per-program work is small.

---

## 31.11 Kernel 3: fused attention forward with the online softmax

This is Chapter 25.2's `flash_forward` moved from PyTorch loops into one Triton program per query tile. The recurrence is unchanged (Chapter 12.8): per query row keep the running max $m$, the running sum $\ell$ and the unnormalised accumulator $\text{acc}$; for each key tile, $m' = \max(m, \text{rowmax}\,S)$, $\ell' = e^{m-m'}\ell + \text{rowsum}\,e^{S-m'}$, $\text{acc}' = e^{m-m'}\text{acc} + e^{S-m'}V$. Chapter 25 ran it on $32\times32$ tiles in float64 with a max error of $1.1\cdot10^{-15}$; the kernel below runs it on $64\times64$ tiles in bf16 with fp32 accumulators.

**The grid.** `(cdiv(T, BLOCK_M), B*H)`: program `(i, bh)` owns query rows `i*BLOCK_M …` of batch-head `bh`. `Q_i` is loaded once and stays in registers for the whole loop; the output tile and the per-row log-sum-exp are written once at the end. This is FlashAttention-2's loop order (Chapter 25.4), and the same structure as Triton's fused-attention tutorial (https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html), which adds `exp2` tricks, FP8 and a backward pass that we leave out.

```python
@triton.jit
def attn_fwd_kernel(q_ptr, k_ptr, v_ptr, o_ptr, lse_ptr, T, sm_scale,
                    CAUSAL: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr):
    start_m = tl.program_id(0)                      # which query tile
    bh = tl.program_id(1)                           # which (batch, head)
    base = bh.to(tl.int64) * T * D                  # offset of this head's (T, D) slab
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)   # query rows
    offs_n = tl.arange(0, BLOCK_N)                  # key rows within a tile
    offs_d = tl.arange(0, D)
    q = tl.load(q_ptr + base + offs_m[:, None] * D + offs_d[None, :],
                mask=offs_m[:, None] < T, other=0.0)          # (BLOCK_M, D), stays in registers
    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)        # running max per query row
    l_i = tl.zeros([BLOCK_M], tl.float32)                      # running sum of exp(s - m)
    acc = tl.zeros([BLOCK_M, D], tl.float32)                   # running sum of p @ V
    if CAUSAL:
        hi = tl.minimum((start_m + 1) * BLOCK_M, T)            # keys after this tile's last query are masked anyway
    else:
        hi = T
    for start_n in range(0, hi, BLOCK_N):
        cols = start_n + offs_n
        k = tl.load(k_ptr + base + cols[:, None] * D + offs_d[None, :],
                    mask=cols[:, None] < T, other=0.0)        # (BLOCK_N, D)
        s = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale   # (BLOCK_M, BLOCK_N) scores, fp32
        valid = cols[None, :] < T
        if CAUSAL:
            valid = valid & (cols[None, :] <= offs_m[:, None])
        s = tl.where(valid, s, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))             # (BLOCK_M,)
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)  # fully-masked rows (beyond T): avoid inf - inf
        alpha = tl.exp(m_i - m_safe)                           # rescale factor for the old totals
        p = tl.exp(s - m_safe[:, None])                        # (BLOCK_M, BLOCK_N) unnormalised weights
        l_i = l_i * alpha + tl.sum(p, axis=1)
        v = tl.load(v_ptr + base + cols[:, None] * D + offs_d[None, :],
                    mask=cols[:, None] < T, other=0.0)        # (BLOCK_N, D)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        m_i = m_new
    o = acc / l_i[:, None]
    tl.store(o_ptr + base + offs_m[:, None] * D + offs_d[None, :], o.to(o_ptr.dtype.element_ty),
             mask=offs_m[:, None] < T)
    tl.store(lse_ptr + bh * T + offs_m, m_i + tl.log(l_i), mask=offs_m < T)   # log-sum-exp per row, for backward
```

Notes on the lines that differ from the PyTorch version:
- `tl.dot` is the tensor-core matmul on blocks. Its operands must be at least $16\times16$, so the interpreter tests use $16\times16$ tiles and the GPU uses $64\times64$. `input_precision="ieee"` matters only for fp32 inputs (otherwise Triton would use TF32, §31.8, and the fp32 tests would fail their $10^{-4}$ tolerance); for bf16 inputs the products are exact and the accumulation is fp32 either way.
- `p.to(v.dtype)`: the probabilities are rounded to bf16 before the second matmul so it, too, runs on tensor cores. This is the one place the kernel loses accuracy relative to the fp32 reference, and it is what FlashAttention does.
- The causal mask is applied *inside* the diagonal tile with `tl.where`, and the loop stops at `hi` so tiles entirely above the diagonal are never loaded: half the work, as Chapter 25.2 said.
- `m_safe`: a query row beyond `T` (the last, partial tile) sees only $-\infty$ scores; without the guard `m_i - m_new` would be $-\infty - (-\infty)$ = NaN. The row's output is masked out of the store anyway, but NaN in a register is a habit to avoid.
- `lse`: $m + \log\ell$ per row, the "one float per row" that the backward pass of Chapter 25.3 rebuilds the tiles from. We do not write that backward here; the point of the chapter is the forward kernel.

**Correctness** against `F.scaled_dot_product_attention` in fp32 and Chapter 19 Step 3's naive version (`naive_attention` in the script is that code with the projections removed) [run on the Spark]:

```
  attention B2 H4 T1000 D64 causal=True  tiles 64x64: max |triton - sdpa(fp32)| = 7.2e-03, max |naive - sdpa(fp32)| = 1.0e-02, max |lse - logsumexp| = 9.5e-07
  attention B2 H4 T1000 D64 causal=False tiles 64x64: max |triton - sdpa(fp32)| = 9.3e-04, max |naive - sdpa(fp32)| = 3.1e-03, max |lse - logsumexp| = 9.5e-07
```

$T = 1000$ is deliberately not a multiple of 64, so the last tile is partial in both directions. The Triton kernel is *closer* to the fp32 answer than the naive bf16 PyTorch code (which rounds the scores to bf16 before the softmax), and the log-sum-exp matches to $10^{-6}$. The tests (`test_triton_kernels.py`, 26 passed on the Spark in 1.35 s, 16 passed locally under the interpreter) also check that different tile sizes give the same answer to $10^{-5}$ in fp32, which is the statement that the recurrence is exact.

**Speed**, causal, $B=4$, $H=8$, $d=64$, bf16; TFLOPS counts the useful causal half, $2\cdot T^2\cdot d$ per head [run on the Spark]:

```
  T      naive torch      SDPA (flash)     triton 64x64 w4    triton autotuned
  1024    5.203 ms   0.8T    0.072 ms  59.6T    0.083 ms  51.9T     0.076 ms  56.4T  (best: BLOCK_M=64 BLOCK_N=32 warps=4 stages=3)
  4096   83.837 ms   0.8T    0.807 ms  85.1T    1.050 ms  65.4T     0.946 ms  72.6T  (best: BLOCK_M=64 BLOCK_N=32 warps=4 stages=3)
         max |triton - sdpa| (both bf16) = 3.9e-03
```

Honest summary: our first kernel is **80 × faster than the naive PyTorch attention and 15–25 % slower than the FlashAttention kernel** behind SDPA. At $T=4096$ it reaches 65 TFLOPS with the default tiles and 73 after autotuning, against 85 for FlashAttention-2 and the 94 TFLOPS matmul ceiling of §31.3 (98 canonical, Chapter 28 §28.8). The naive version at 0.8 TFLOPS is the 100× that fusion buys on this machine for attention, and it is why Chapter 19's `attn_weights` version is for looking inside, not for long contexts.

**Why slower than FlashAttention, and what the knobs do.** Three things, in decreasing order of importance.
1. *Pipelining.* Inside the loop, the load of tile $j{+}1$ should be in flight while tile $j$'s two `tl.dot`s run. Triton's `num_stages` is the depth of that software pipeline (how many tiles are prefetched into shared memory); FlashAttention-2 hand-schedules it, and FlashAttention-3 goes further with asynchronous warp specialisation. Our kernel leaves it to the compiler.
2. *The non-matmul work.* Per tile we compute `exp` on a $64\times64$ block, two reductions, a rescale of `acc`, and the mask `tl.where`; these run on the CUDA cores while the tensor cores idle. FlashAttention-2 reduces them (rescale lazily, skip the mask off the diagonal); the Triton tutorial uses `exp2` with the scale folded in, because the hardware exponential is base 2.
3. *Tile shape, warps and registers.* The sweep (`--sweep`, $T = 4096$) shows the space [run on the Spark]:

```
  BLOCK_M BLOCK_N warps stages      ms
       64      32     4      2    1.054
       64      32     4      3    0.954
       64      32     8      2    1.990
       64      32     8      3    1.947
       64      64     4      2    1.159
       64      64     4      3    1.112
       64      64     8      2    2.247
       64      64     8      3    1.997
       64     128     4      2    1.263
       64     128     4      3    1.641
       64     128     8      2    2.119
       64     128     8      3    1.920
      128      32     4      2    1.310
      128      32     4      3    1.317
      128      32     8      2    1.117
      128      32     8      3    1.151
      128      64     4      2    1.137
      128      64     4      3    1.165
      128      64     8      2    1.205
      128      64     8      3    1.072
      128     128     4      2    1.559
      128     128     4      3    2.139
      128     128     8      2    1.246
      128     128     8      3    1.247
  triton.autotune picked BLOCK_M=64 BLOCK_N=32 warps=4 stages=3: 1.056 ms;  SDPA flash: 0.896 ms
```

The spread is 2.3× between the best and worst of 24 reasonable configurations. The pattern is readable: with `BLOCK_M = 64`, 8 warps is always bad (64 rows over 256 threads leaves each warp with a sliver of the tile and doubles the shared-memory shuffles), and with `BLOCK_M = 128`, 8 warps is needed (4 warps at 128 rows means too many registers per thread; §31.1's occupancy arithmetic). Deeper pipelining (`stages=3`) helps the small-tile configurations and hurts the large ones, whose extra stage of shared memory leaves room for fewer resident blocks (unverified: occupancy was not measured; a config that truly ran out of shared memory would have failed to compile). `BLOCK_N = 32` wins on this GPU, plausibly because the smaller score block keeps the `exp` work per iteration short relative to the loads (an interpretation, not measured).

**`triton.autotune`** runs this search for you (https://triton-lang.org/main/python-api/generated/triton.autotune.html): decorate the kernel with a list of `triton.Config`s and a `key` of argument names; whenever a keyed argument changes value (here `T`, `D`, `CAUSAL`) every config is timed once and the best is cached. The script builds the autotuned variant as `triton.autotune(configs=SWEEP_CONFIGS, key=["T", "D", "CAUSAL"])(attn_fwd_kernel)`, and the "autotuned" column above is its result: it found the same winner as the sweep (times vary by about 10 % run to run, so 0.946 ms in one and 1.056 ms in the other). The cost is that the first call at each new $T$ runs 24 configurations; for a model with a fixed context length that is paid once.

---

## 31.12 Reading what `torch.compile` generates

Chapter 22.8 described inductor as "fuses chains of element-wise ops into single kernels and generates ... Triton (GPU) code for them" and could not run it on the CPU machine. On the Spark it runs, and you can read its output. The switches: `TORCH_LOGS="output_code"` (the logging docs, https://docs.pytorch.org/docs/stable/logging.html: "Prints the code that Inductor generates, either Triton or C++"), or `TORCH_COMPILE_DEBUG=1` to dump everything under `torch_compile_debug/`, or, from Python, `torch._inductor.utils.run_and_get_triton_code(compiled_fn, *args)`, which is what `--dump-inductor` uses. It compiles an RMSNorm and a SwiGLU on $(8192, 4096)$ bf16 inputs [run on the Spark]:

```
  rmsnorm: 1 Triton kernel(s) generated, 175 lines -> runs/ch31/inductor_rmsnorm.py
     eager 3.554 ms, compiled 0.556 ms (6.39x)
     @triton_heuristics.reduction(
     @triton.jit
     def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0(in_ptr0, in_ptr1, out_ptr1, xnumel, r0_numel, XBLOCK : ...
  swiglu: 1 Triton kernel(s) generated, 153 lines -> runs/ch31/inductor_swiglu.py
     eager 18.841 ms, compiled 17.557 ms (1.07x)
     @triton_heuristics.pointwise(
     @triton.jit
     def triton_poi_fused_mul_silu_0(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
```

The kernel names are the fusion log: `fused__to_copy_add_mean_mul_pow_rsqrt` is the whole RMSNorm (cast, square, mean, add eps, rsqrt, multiply, multiply by weight) in one reduction kernel; eager PyTorch ran it as seven kernels with six round trips through DRAM, hence 6.4×. SwiGLU became two cuBLAS matmuls (inductor leaves those to the library) plus one `fused_mul_silu` kernel for $\text{silu}(a)\odot b$; the matmuls are 95 % of the time, so fusion gains 7 %. That split is the general rule: compile pays on the element-wise glue, not on the matmuls.

The generated RMSNorm kernel, abridged from the author's `inductor_rmsnorm.py` (your own run writes `work/chapters/ch31/inductor_rmsnorm.py`), is recognisably the softmax kernel of §31.10 with two passes:

```python
@triton.jit
def triton_red_fused__to_copy_add_mean_mul_pow_rsqrt_0(in_ptr0, in_ptr1, out_ptr1, xnumel, r0_numel,
                                                        XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 8192
    r0_numel = 4096
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]          # XBLOCK rows per program
    r0_base = tl.arange(0, R0_BLOCK)[None, :]                 # R0_BLOCK columns per step
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):         # pass 1: sum of squares, in chunks
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        tmp0 = tl.load(in_ptr0 + (r0_index + 4096*xindex), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp2 = tmp0 * tmp0
        _tmp4 = tl.where(r0_mask, _tmp4 + tmp2, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):         # pass 2: x * rsqrt(mean + eps) * w
        ...
        tmp6 = tl.load(in_ptr0 + (r0_index + 4096*xindex), r0_mask, eviction_policy='evict_first', other=0.0).to(tl.float32)
        tmp14 = tl.load(in_ptr1 + (r0_index), r0_mask, eviction_policy='evict_last', other=0.0).to(tl.float32)
        tmp11 = libdevice.rsqrt(tmp4 / 4096.0 + 1e-06)
        tmp16 = tmp6 * tmp11 * tmp14
        tl.store(out_ptr1 + (r0_index + 4096*xindex), tmp16.to(tl.bfloat16), r0_mask)
```

Everything in it has appeared in this chapter: a program per `XBLOCK` rows, a `constexpr` column block, a masked chunked reduction, fp32 math, a bf16 store. Two details are worth stealing. `eviction_policy='evict_last'` on the first pass and `'evict_first'` on the second tell the cache to keep the row around between the two passes and then drop it. And inductor's row is *not* held whole in registers: it loops over `R0_BLOCK` columns twice, re-reading the row from L2, because a 4,096-wide row at `XBLOCK` rows per program would not fit. That is a different trade from §31.10's one-row-per-program, and for this shape inductor's is the better one.

---

## 31.13 CUDA C++ in one page

Triton writes the block; CUDA C++ writes the thread. The same vector add, in full, is `vector_add.cu` (the script writes it to its `--out` folder and compiles it; the recorded run below used `runs/ch31/`, and the command at the top of this chapter uses `work/chapters/ch31/`):

```cpp
__global__ void vector_add(const float* x, const float* y, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // global index of this thread
    if (i < n) out[i] = x[i] + y[i];                 // the mask: the last block is partial
}
// ... host side:
int threads = 256, blocks = (n + threads - 1) / threads;  // grid = ceil(n / 256) blocks of 256 threads
vector_add<<<blocks, threads>>>(dx, dy, dout, n);          // launch
```

`__global__` marks a kernel; `blockIdx`, `blockDim`, `threadIdx` are the built-in coordinates (Triton's `program_id` is `blockIdx`; Triton's `arange` over a block is what `threadIdx` enumerates, one lane per thread); `<<<blocks, threads>>>` is the launch with the grid and block sizes; the host code around it is explicit `cudaMalloc`, `cudaMemcpy` and `cudaEvent` calls, thirty lines of bookkeeping that PyTorch and Triton hide. Compile with `nvcc`, which on the Spark lives at `/usr/local/cuda-13.0/bin/nvcc` (on `PATH` only in login shells, not in `ssh spark 'cmd'` one-shots; Chapter 27 §27.2 and Chapter 29) and needs the target architecture. `nvcc --list-gpu-arch` on the Spark lists `compute_75 … compute_120 compute_121`, and the GB10's compute capability 12.1 means `-arch=sm_121` [run on the Spark]:

```
  $ /usr/local/cuda/bin/nvcc -arch=sm_121 -O2 -o runs/ch31/vector_add runs/ch31/vector_add.cu
  compile: 0.8 s, returncode 0
  $ runs/ch31/vector_add
  vector_add: n=1048576, grid=4096 blocks x 256 threads, 0 wrong, 0.0069 ms per launch, 1820.9 GB/s
  last CUDA error: no error
  vector_add: n=67108864, grid=262144 blocks x 256 threads, 0 wrong, 3.2401 ms per launch, 248.5 GB/s
  last CUDA error: no error
```

"1821 GB/s" on a 273 GB/s machine is not a mistake: three arrays of 4 MB are 12 MB, which fits in the 24 MiB L2, so the hundred timed launches read from L2, not DRAM, and this is the only L2 bandwidth figure in the chapter (a lower bound; the kernel also pays launch overhead). The second run, $2^{26}$ floats and 768 MiB (805 MB) of traffic, is §31.3's regime and lands at 248.5 GB/s, the DRAM ceiling to the decimal. `cudaGetLastError()` after the launch is the CUDA habit that PyTorch does for you: without it, a failed launch is silent.

**A custom op from Python.** `torch.utils.cpp_extension.load_inline` (https://docs.pytorch.org/docs/stable/cpp_extension.html) takes C++ and CUDA source strings, compiles them with `nvcc` and `g++` through `ninja`, and imports the result as a module. The CUDA half is the kernel above plus a wrapper that checks the tensors and launches it:

```python
CUDA_SRC = r"""
__global__ void fma_kernel(const float* x, const float* y, float* out, float alpha, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = alpha * x[i] + y[i];
}
torch::Tensor fma_cuda(torch::Tensor x, torch::Tensor y, double alpha) {
    TORCH_CHECK(x.is_cuda() && y.is_cuda(), "inputs must be CUDA tensors");
    auto out = torch::empty_like(x);
    int n = x.numel(), threads = 256, blocks = (n + threads - 1) / threads;
    fma_kernel<<<blocks, threads>>>(x.data_ptr<float>(), y.data_ptr<float>(), out.data_ptr<float>(), (float)alpha, n);
    return out;
}
"""
ext = load_inline(name="ch31_fma", cpp_sources="torch::Tensor fma_cuda(torch::Tensor, torch::Tensor, double);",
                  cuda_sources=CUDA_SRC, functions=["fma_cuda"], build_directory=str(build))
```

It needs `ninja` in the venv (`uv pip install ninja`; done on the Spark for this chapter) and `CUDA_HOME` pointing at the toolkit if `nvcc` is not on `PATH` (the script sets it). [run on the Spark]:

```
  built in 10.8 s (cached in runs/ch31/inline_build)
  max |fma_cuda - (2x + y)| = 0.0e+00
  16M floats: custom kernel 0.836 ms (241 GB/s), torch.add(alpha=) 0.843 ms (239 GB/s)
```

Eleven seconds to build, then a kernel that matches `torch.add` bit for bit and byte for byte: 241 GB/s, the DRAM ceiling again.

**When to write which.**

| you want | reach for | because |
|---|---|---|
| element-wise chains, norms, activations fused | `torch.compile` | inductor already generates the Triton of §31.12; you write nothing |
| a fused pattern compile does not find (a custom attention variant, a new normalisation with an odd reduction, quantised matmuls) | Triton | block-level, Python, interpreter for tests, autotune; 80 % of hand-CUDA speed for a day's work, as §31.11 showed |
| warp-level control: shuffles, explicit shared-memory layouts, tensor-core instructions by name, asynchronous copies | CUDA C++ (and CUTLASS for matmul-shaped things) | Triton does not expose them; FlashAttention-2/3 are CUDA for this reason |
| a library already does it | cuBLAS / cuDNN / SDPA | §31.14; a library kernel took a team months |

---

## 31.14 The libraries behind the scenes

**cuBLAS.** Every `torch.matmul`, `@`, `nn.Linear`, `bmm` and `einsum` that reduces to a GEMM dispatches to cuBLAS (or cuBLASLt for the fused-epilogue variants PyTorch uses for `addmm`). The §31.3 and §31.8 numbers are cuBLAS's: 94–100 TFLOPS on a large bf16 GEMM (98 canonical), 19 on fp32, 37–41 with TF32. Batched matmuls (`bmm`, the attention scores for $B\cdot H$ heads) use the strided-batched GEMM entry point, one launch for the whole batch.

**cuDNN.** Convolutions, and on recent versions an attention implementation (the `CUDNN_ATTENTION` backend below). `torch.backends.cudnn.version()` on the Spark reports 92400 (cuDNN 9.24).

**The attention backends.** `F.scaled_dot_product_attention` chooses among four implementations; `torch.nn.attention.sdpa_kernel` (https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html) is the context manager that restricts the choice, "beta and subject to change". `--section sdpa` times each, bf16, causal, $B=4$, $H=8$, $d=64$, forward and forward+backward [run on the Spark]:

```
  forward ms (fwd+bwd ms)
  T                        math                 flash             efficient                 cudnn
  512         1.828 (   3.876)     0.026 (   1.361)     0.048 (   1.119)     0.034 (   1.499)
  1024        7.355 (  14.677)     0.074 (   1.478)     0.137 (   1.264)     0.091 (   1.353)
  2048       30.698 (  58.151)     0.244 (   1.393)     0.454 (   2.515)     0.286 (   1.703)
  4096      121.593 ( 227.986)     0.799 (   4.206)     1.625 (   8.772)     0.942 (   4.925)
  causal T=4096 forward useful FLOPs 68.7 GFLOP -> flash 86.0 TFLOPS
  default enabled: flash=True mem_efficient=True math=True cudnn=True
```

`MATH` is Chapter 19 Step 3 written in ATen ops (it materialises the $T\times T$ matrix; 150× slower than flash at $T=4096$ and quadratic in memory); `FLASH_ATTENTION` is FlashAttention-2, the fastest here at every size and 86 TFLOPS at $T=4096$; `EFFICIENT_ATTENTION` is the xFormers memory-efficient kernel, half flash's speed but the one that supports arbitrary `attn_mask` tensors; `CUDNN_ATTENTION` is cuDNN 9's fused attention, 15 % behind flash on this GPU. The default dispatcher tries them in priority order and picks the first whose constraints the inputs satisfy (dtype bf16/fp16, head dim ≤ 256, contiguous last dim, no arbitrary mask for flash). The small forward+backward times at $T \le 2048$ are dominated by a fixed host-side cost of about 1.3 ms per call (the autograd engine plus launches; unverified: not profiled), which is why they barely move between 512 and 2048.

**NCCL.** The collective-communication library behind `DistributedDataParallel`'s all-reduce (Chapter 22.9); on a single-GPU Spark it only appears when two Sparks are joined over the ConnectX-7 link (Chapter 33).

**CUTLASS and Transformer Engine.** CUTLASS is NVIDIA's C++ template library of tensor-core GEMM building blocks; FlashAttention-2/3, xFormers and Transformer Engine are built on it. **Transformer Engine** is, per its README (https://github.com/NVIDIA/TransformerEngine), "an NVIDIA library for accelerating Transformer model training on NVIDIA GPUs" with "FP8 training on NVIDIA Hopper, Ada, Blackwell, and Rubin GPUs": drop-in `te.Linear`, `te.LayerNormLinear`, `te.TransformerLayer` modules and an `fp8_autocast` context with a scaling recipe (`DelayedScaling`, or MXFP8 block scaling on Blackwell) that keeps per-tensor scale factors so that values fit fp8's narrow range (e4m3: 3 significand bits, largest value 448; e5m2: 2 bits, 57,344) without overflowing or underflowing. It installed into the Spark's venv on the second try: `uv pip install "transformer_engine[pytorch]"` resolves to the prebuilt `transformer-engine-cu13 2.20.2` plus `transformer-engine-torch 2.20.2`, which has no aarch64 wheel and compiles its PyTorch extension from source; the first attempt failed with `fatal error: nccl.h: No such file or directory`, and pointing the compiler at the headers that PyTorch's own wheels carry fixed it (the second build log, `runs/ch31/install2.log` on the Spark, records `Prepared 1 package in 2m 05s` with 16 jobs):

```bash
SP=~/file.transformer/.venv/lib/python3.12/site-packages/nvidia
CUDA_HOME=/usr/local/cuda-13.0 CPLUS_INCLUDE_PATH=$SP/nccl/include:$SP/cudnn/include:$SP/cuda_runtime/include \
  LIBRARY_PATH=$SP/nccl/lib:$SP/cudnn/lib MAX_JOBS=16 \
  uv pip install --python ~/file.transformer/.venv/bin/python "transformer_engine[pytorch]"
```

`--section fp8` then measures two things: this GPU's fp8 tensor cores through PyTorch's own `torch._scaled_mm` (the cuBLASLt fp8 GEMM with per-tensor scales), and a `te.Linear` under TE's autocast with the `DelayedScaling` recipe (e4m3 forward, e5m2 gradients) [run on the Spark]:

```
  8192^3 bf16 GEMM  :   15.32 ms =   71.8 TFLOPS, max rel err 3.80e-03
  8192^3 fp8  GEMM  :    6.01 ms =  183.0 TFLOPS, max rel err 3.87e-02 (e4m3 inputs, per-tensor scale 1.0)
  transformer_engine  te.Linear 4096x4096 on (8192, 4096): bf16 nn.Linear 2.939 ms, te.Linear under fp8_autocast 2.234 ms, max rel err 3.69e-02
```

The raw GEMM runs at 2.5× the bf16 rate, 183 TFLOPS (201 in an earlier run), with ten times the error at a fixed scale of 1.0. The TE layer gains only 1.3× on the same shape, because it also quantises the input and weight to fp8 on every call (two extra memory-bound passes) and tracks the scale history; the recipe is what keeps the error at the $4\cdot10^{-2}$ of the raw GEMM instead of overflowing. That is the arithmetic that makes fp8 training attractive and the bookkeeping that it costs; Chapter 33 picks it up with the inference stacks that use fp8 and fp4 weights.

---

## 31.15 Troubleshooting

| symptom | what it usually is | what to do |
|---|---|---|
| `CUDA error: an illegal memory access was encountered` | a kernel read or wrote past a buffer; in Triton, a missing or wrong `mask`; in CUDA, a missing `if (i < n)`. The error is reported *later*, at the next synchronising call, so the traceback points at an innocent line | rerun with `CUDA_LAUNCH_BLOCKING=1` so the traceback points at the kernel; for Triton, rerun under `TRITON_INTERPRET=1` with a small input and `print` inside the kernel; `compute-sanitizer python script.py` catches the exact address |
| `CUDA error: device-side assert triggered` | an index out of range inside a kernel: a label ≥ vocab size in cross-entropy, an embedding index ≥ `num_embeddings`, a gather with a bad index | same `CUDA_LAUNCH_BLOCKING=1`; then move the suspect tensors to CPU and run the op there, where the error message names the index |
| `CUDA out of memory` while `nvidia-smi` or `memory_reserved()` shows room | fragmentation (§31.7): the cache holds free blocks, none large enough | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; check `memory_stats()["num_alloc_retries"]`; `torch.cuda.memory._dump_snapshot` (Chapter 32) to see the blocks |
| `CUDA out of memory` for real | the activations of Chapter 22.3; on the Spark, also other processes (the vLLM container, your other notebook) sharing the one 128 GB pool | smaller batch, activation checkpointing, bf16; `nvidia-smi` to find the other tenant |
| the GPU is "fast" but `tok/s` is low; `nvidia-smi` shows low utilisation | sync points: `.item()`, `print`, `.cpu()`, `tolist()`, `if tensor:` in the loop (§31.4); or a launch-bound model (§31.4's 3.6 µs per kernel) | the profiler (Chapter 32) shows gaps between kernels; log the loss every $n$ steps, not every step; `torch.compile` to cut launches |
| Triton: `ValueError: ... must be a power of 2` / `tl.dot` shape errors | `tl.arange` sizes and `tl.dot` operand dims must be powers of two, `tl.dot` dims at least 16 | `triton.next_power_of_2`, mask the excess; use $16\times16$ minimum tiles |
| Triton: `OutOfResources: shared memory` | the tile set does not fit the SM's 100 KiB (§31.2); too many `num_stages` for the block sizes | smaller `BLOCK_*`, fewer stages; let `autotune` prune (`prune_configs_by`) |
| Triton: wrong results only on the GPU, right in the interpreter | TF32 in `tl.dot` on fp32 inputs; a race through an un-masked store; a `constexpr` that depends on a runtime value | `input_precision="ieee"`; check masks; make the dependency a kernel argument |
| `torch.compile` recompiles every step | a changing shape (the generation loop) or a Python value captured in the graph | `dynamic=True`, `torch._dynamo.mark_dynamic`; `TORCH_LOGS=recompiles` names the guard that failed |
| timings do not reproduce between runs | the GPU clock boosts and throttles; another tenant on the GPU; the first call includes compilation or cuDNN's algorithm search | warm up, time many iterations with events, check `nvidia-smi` for other processes, report medians |

---

### 🔬 Do: an experiment, end to end

**Research move: a prediction with a quantitative threshold, tested against a physical ceiling.** A memory-bound model of the kernel predicts not only *that* the fused form is faster but *by how much* (the byte ratio) and *at what rate* (the copy bandwidth). Two numbers that can each miss make a much stronger test than a direction.

**Question and hypotheses.** Can moving fewer bytes accelerate the same arithmetic on this Spark? (H1) The single-call form of $1+2x$ is faster than `x*2+1` in every run. (H2) Both arms are memory-bound: the speedup lies within ±10 % of the logical-byte ratio 4/3 (that is, 1.20–1.47), and each arm's effective bandwidth (logical bytes ÷ median time) lies within 15 % of the canonical 246 GB/s copy bandwidth (209–283 GB/s).

**Design.** The driver reuses `cuda_basics.cuda_time_ms` (CUDA events, warm-up excluded) and varies only the expression. Seed 0 supplies one bf16 `(4096, 4096)` input; the candidate is `torch.add(ones, x, alpha=2)` with `ones` allocated before timing. It checks that the two outputs are identical before timing anything. Each run times five repeats of thirty calls per arm, alternating arm order between repeats. Logical traffic: four tensor transfers for eager, three for the candidate (analytic counts, not hardware counters). You run the driver **three times**, each a separate locked job. **Metrics:** median ms per arm, speedup = eager ÷ fused, effective GB/s per arm. **Variance source:** the min–max over five repeats inside a run, and the spread of the three runs' medians. **Reference:** the author's run below, and the canonical 246 GB/s copy bandwidth (Chapter 28 §28.4; §31.6 measured 246.1 for a device-to-device clone).

Check `nvidia-smi` and `uptime`; wait if another GPU job is active. From the repository root on the Spark (a few seconds of GPU per run):

```bash
for r in 1 2 3; do
  OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 flock ~/file.transformer/.gpu.lock timeout 300 \
    .venv/bin/python code/research/experiments/ch31_fusion.py --device cuda --out work/chapters/ch31/repeat0$r
done
grep -H "eager\|fused\|speedup" work/chapters/ch31/repeat0*/raw.txt
```

Each run needs a new directory (the driver refuses to write into an existing one; its default is `work/chapters/ch31/mine`). For CPU practice, add `--smoke` and an `--out` under `work/chapters/ch31/extra/`; see the [driver guide](../code/research/experiments/README.md).

| Run | Eager median ms (min–max) | Fused median ms (min–max) | Speedup | Eager GB/s | Fused GB/s |
|---|---|---|---|---|---|
| repeat01–03 | ___ | ___ | ___× | ___ | ___ |
| median of runs (range) | | | ___× (___–___) | ___ | ___ |

**[run on the Spark]** Author's reference, 2026-10-06, `example-gpu-host`; NVIDIA GB10, torch 2.14.1+cu130 (`runs/research/reference/ch31/reference/raw.txt`):

```text
device=cuda shape=4096x4096 dtype=bf16 seed=0 max_abs_diff=0.0e+00
arm median_ms min_ms max_ms logical_bytes
eager 0.5508 0.5507 0.5516 134217728
fused 0.4172 0.4171 0.4179 100663296
median_speedup=1.320x repeats=5 iterations=30
```

Derived from it: eager 134,217,728 B ÷ 0.5508 ms = 243.7 GB/s; fused 100,663,296 B ÷ 0.4172 ms = 241.3 GB/s; speedup 1.320 against the byte ratio 1.333. Compute the same three numbers for each of your runs.

**What would change your mind.** H1 fails if any run has the fused arm no faster, or an output mismatch appears (that invalidates the comparison outright). H2 fails if the speedup leaves 1.20–1.47 or either arm's effective bandwidth falls below 209 GB/s: then something other than bytes (launch overhead, a slow kernel, a shared GPU) sets the time, and the "it's all memory traffic" explanation is wrong for your run. **What this does not show:** physical DRAM traffic (logical bytes are a model; caches can change the real count), any other shape (a small tensor may be launch-bound), or a training-step speedup.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** Measured output from the new reference folder (local/historical artifact omitted); 0.0537 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
31-trial1 (exit 0):
device=cuda shape=4096x4096 dtype=bf16 seed=0 max_abs_diff=0.0e+00
arm median_ms min_ms max_ms logical_bytes
eager 0.5506 0.5499 0.5512 134217728
fused 0.4161 0.4159 0.4165 100663296
median_speedup=1.323x repeats=5 iterations=30
31-trial2 (exit 0):
device=cuda shape=4096x4096 dtype=bf16 seed=0 max_abs_diff=0.0e+00
arm median_ms min_ms max_ms logical_bytes
eager 0.5546 0.5542 0.5550 134217728
fused 0.4156 0.4153 0.4161 100663296
median_speedup=1.334x repeats=5 iterations=30
31-trial3 (exit 0):
device=cuda shape=4096x4096 dtype=bf16 seed=0 max_abs_diff=0.0e+00
arm median_ms min_ms max_ms logical_bytes
eager 0.5556 0.5550 0.5557 134217728
fused 0.4183 0.4180 0.4189 100663296
median_speedup=1.328x repeats=5 iterations=30
```

### 🛠 Build: the artefact

Your artefact is the **measurement table** `work/chapters/ch31/results.md`: one row per run (`repeat01`–`repeat03`) with both arms' medians and ranges, the speedup, both effective bandwidths, the equality check, and a reference column (the author's run and the 246 GB/s ceiling), plus a one-line verdict on each hypothesis. Under it, draw the byte-traffic diagram: every input, intermediate and output of both expressions, including the tensor of ones. Add your device and torch version and the source hashes from `result.json` to the log. Compare with `runs/research/reference/ch31/reference/` (local/historical artifact omitted); do not copy it.

**Done when** this prints `ch31 done` (it fails on a fresh clone, where `work/chapters/ch31/` does not exist yet; the author's run is in `runs/research/reference/ch31/reference/`):

```bash
test -f work/chapters/ch31/repeat03/result.json && grep -q "repeat03" work/chapters/ch31/results.md \
  && grep -qi "GB/s" work/chapters/ch31/results.md \
  && grep -Eq "^Prediction score: (hit|near|miss)" work/chapters/ch31/log.md && echo "ch31 done"
```

### 🗣 Speak: explain it out loud

Record a two-minute version, without reading, from this skeleton:

- **Claim:** “On a 4096² bf16 tensor, computing $1+2x$ in one call was ___× faster than `x*2+1`.”
- **Why:** “Both are memory-bound: the eager form writes and rereads an intermediate, so it moves 4 tensors' worth of bytes against 3.”
- **Evidence:** “Three runs gave speedups ___–___, next to the 1.33 byte ratio, with both arms near ___ GB/s, close to the 246 GB/s copy ceiling.”
- **Caveat:** “Logical bytes are a model, and a small tensor may be launch-bound instead.”

**Whiteboard:** draw the two expression graphs and label every logical read and write; distinguish the tensor of ones from a scalar constant, then write time = bytes ÷ bandwidth for each and predict the ratio.

**Model abstract (150 words):** use this measured reference to check scope; write your own abstract from your runs before requesting feedback.

We measured an equal-function fusion comparison on an NVIDIA GB10 using PyTorch bf16 tensors with shape 4096 by 4096. Both expressions computed one plus twice the input, and their maximum absolute output difference was zero. Across five warmed timing repeats, the eager expression had a median latency of 0.5508 milliseconds, compared with 0.4172 milliseconds for the single-call expression, giving a measured speedup of 1.320. The implementations imply 134217728 and 100663296 bytes of logical tensor traffic, respectively. These counts include the candidate's separate tensor of ones and do not measure physical memory transactions. The result supports reducing intermediate traffic for this workload. It does not show that every fusion reaches the same speedup, nor that mathematically different expressions provide valid baselines. Cache behavior, launch overhead and shape may change the comparison. A follow-up should vary tensor size while preserving equality checks, warmup, alternating measurement order and all timing samples for inspection.

**The senior researcher's follow-up question:** “Your speedup matches the byte ratio almost exactly. What experiment would show that this agreement is not a coincidence?” *A good answer changes the byte ratio and predicts the new speedup before measuring: for example, let `torch.compile(lambda x: x * 2 + 1)` fuse the expression with the constants inside the kernel, so it moves two tensors' worth of bytes (read $x$, write the output: predicted speedup 2 over eager), or shrink the tensor until launch overhead dominates (predicted speedup toward the ratio of kernel launches); the model survives only if it predicts each new number.* Two more: “Why not report only kernel count?” *Kernel count omits bytes; one kernel can read more inputs.* “What breaks the equality argument?” *Different rounding or overflow can separate real-number-equivalent expressions; test the actual dtype and inputs.*

### 📓 Act: the researcher's log

Create `work/chapters/ch31/log.md` from the [research log template](../code/research/research_log_template.md): **date / question / prediction / setup / result / interpretation / surprise / prediction score / decision / next experiment**. Link the three `raw.txt` files, your table, your abstract and the recording.

**Score the prediction** on its own line: `Prediction score: hit — ...`, `near — ...` or `miss — ...`. Criterion: **hit** if your predicted speedup (a) is within 10 % of the measured median speedup *and* your bandwidth estimate (b) within 15 % of the measured effective bandwidth; **near** if you got the direction (fused faster) and one of the two magnitudes; **miss** otherwise. Explain the score without rewriting the prediction. State one next experiment with a stopping condition (for example the compiled two-transfer variant above, one locked minute).

**Spaced practice:** redraw the whiteboard tomorrow and next week without notes; revisit your weakest critique dimension when re-scoring the five skills monthly ([mentor loop](../MENTOR.md)).

**Open questions:**

- At what tensor size does launch overhead outweigh traffic savings? [Chapter 32](32_profiling_and_optimization.md) shows how to see launches on a timeline.
- Which intermediates can attention recompute instead of storing? [FlashAttention](../paper/explainers/dao_flashattention_2205.14135.md).
- How close does a fused Triton kernel (§31.10's softmax) get to the same 246 GB/s ceiling? [Chapter 32 §32.9](32_profiling_and_optimization.md#329-the-fixes-measured-on-the-10m-model) measures fusion inside a whole training step.

**Submit for critique:** render the fixed prompt with your files and paste it, with the [rubric](../code/research/rubric.md), into Claude or Codex; include the raw evidence:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch31/log.md ABSTRACT=work/chapters/ch31/abstract.md \
  RESULTS=work/chapters/ch31/results.md RAW=work/chapters/ch31/repeat01/raw.txt \
  > work/chapters/ch31/critique_prompt.txt
```

Save the critique in your log. After the protocol's reflection interval, record **agree / disagree with evidence / next step**, then revise the weakest part.

## ✅ Check yourself

1. A kernel compiles to 96 registers per thread. How many warps can be resident on one GB10 SM, and what fraction of the maximum is that? *(65,536 / 96 = 682 threads, rounded down to whole warps: at most 21 warps of the 48 possible, about 44 % occupancy before block/warp register-allocation granularity and other resource limits; this quotient is an upper bound, not achieved occupancy. Register pressure is the first thing to check when a kernel is slow and memory traffic is not the reason.)*
2. A bf16 LayerNorm over $(8192, 4096)$ runs in 0.55 ms. Is that good? *(Bytes: read and write $33.5$M elements × 2 B = 134 MB; at §31.3's 248 GB/s read+write ceiling the floor is 0.54 ms. It is at 98 % of the memory ceiling: good, and nothing but fewer bytes could improve it.)*
3. Why does `t0 = time.time(); y = model(x); t1 = time.time()` report 0.3 ms for a forward pass that takes 30 ms? *(Launches are asynchronous; `time.time()` measured the enqueue. Add `torch.cuda.synchronize()` before `t1`, or use CUDA events.)*
4. Two independent $8192^3$ matmuls on two streams took the same time as on one. Why, and when would two streams help? *(Each matmul already fills all 48 SMs; there is no idle hardware to overlap with. Streams help when jobs use different resources (a copy engine and the SMs) or when each job underfills the GPU, as the $2048^3$ pair's 11 % showed.)*
5. On a unified-memory machine, does `pin_memory()` still matter? *(Yes: the measured host-to-device copy was 24 GB/s pageable and 59 GB/s pinned, and `non_blocking=True` only returned early from pinned memory. Pin once and reuse; pinning 256 MiB cost 5.5 ms.)*
6. `memory_allocated()` is 1 GB, `memory_reserved()` is 9 GB, and a 2 GB allocation fails. What happened and what is the one-line fix? *(Fragmentation of the caching allocator: the 8 GB of cached blocks are each smaller than 2 GB. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which brought the demo's reservation from 8.3 GiB to 520 MiB.)*
7. In the attention kernel, why is `acc` rescaled by $\alpha = e^{m - m'}$ before adding the new tile, and why is the result still exact? *(All previous terms were accumulated relative to the old max $m$; the new tile is relative to $m'$. Multiplying the old totals by $e^{m-m'}$ converts them to the new reference, after which $\text{acc}/\ell$ is exactly $\sum_j e^{s_j - m'} v_j / \sum_j e^{s_j - m'}$, the softmax-weighted sum; Chapter 25.2's worked example checks it on three scores.)*
8. Your Triton attention runs at 65 TFLOPS and FlashAttention at 85. Name the three reasons, in order of importance. *(No explicit software pipelining of the next tile's loads under the current tile's matmuls; the non-matmul work per tile (exp, reductions, rescaling, masking) runs on CUDA cores while the tensor cores wait; tile shape and `num_warps` interact with register and shared-memory limits, and the sweep spanned 2.3× between configurations.)*

## Sources

Accessed 2026-12-08. PyTorch "stable" links resolved to the 2.15 documentation on that date.

**Primary sources**

1. *CUDA Programming Guide*, NVIDIA: §1.2 "Programming Model" <https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html> and "Compute Capabilities" <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html>. Used in §31.1 (thread, warp, block, grid, SIMT; 1,024 threads per block; warp size 32), §31.13.
2. *CUDA semantics*, PyTorch documentation. <https://docs.pytorch.org/docs/stable/notes/cuda.html>. Used in §31.4 (asynchronous execution), §31.5 (streams; backward runs on the forward's stream), §31.6 (pinned memory), §31.7 (memory management, allocator options, `PYTORCH_ALLOC_CONF`), §31.8 (TF32 defaults, the A100 figures, cuBLAS workspaces).
3. *Reproducibility*, PyTorch documentation. <https://docs.pytorch.org/docs/stable/notes/randomness.html>. Used in §31.8 (`cudnn.benchmark`, `use_deterministic_algorithms`).
4. `torch.nn.attention.sdpa_kernel`, PyTorch documentation. <https://docs.pytorch.org/docs/stable/generated/torch.nn.attention.sdpa_kernel.html>. Used in §31.14 ("This function is beta and subject to change").
5. `torch._logging`, PyTorch documentation. <https://docs.pytorch.org/docs/stable/logging.html>. Used in §31.12 and §31.15 (`output_code`, `recompiles`).
6. Triton documentation, triton-lang.org: front page <https://triton-lang.org/main/index.html>; "Fused Softmax" tutorial <https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html>; "Debugging Triton" <https://triton-lang.org/main/programming-guide/chapter-3/debugging.html>. Used in §31.9 (definition; the interpreter and its bf16 limit), §31.10 (the $5MN+2M$ / $3MN+2M$ count).
7. Triton "Vector Addition" and "Fused Attention" tutorials and the `triton.autotune` reference (links in §31.9 and §31.11). Cited by the lesson when written; not reopened on 2026-12-08.
8. *NVIDIA DGX Spark* product page, NVIDIA. <https://www.nvidia.com/en-us/products/workstations/dgx-spark/>. Used in §31.2 (128 GB LPDDR5x, 256-bit interface, 273 GB/s).
9. *Transformer Engine* README, NVIDIA. <https://github.com/NVIDIA/TransformerEngine>. Used in §31.14.
10. *Blackwell Tuning Guide*, NVIDIA. <https://docs.nvidia.com/cuda/blackwell-tuning-guide/>. Used in §31.2. The address answered on 2026-12-08; the §1.4.2 figures were not re-read.
11. `torch.utils.cpp_extension`, PyTorch documentation (link in §31.13). Not reopened on 2026-12-08.
12. Dao, Fu, Ermon, Rudra and Ré, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", NeurIPS 2022, arXiv:2205.14135; Dao, "FlashAttention-2", arXiv:2307.08691. Used in §31.3, §31.11 (see the repository's [explainer](../paper/explainers/dao_flashattention_2205.14135.md)). The arXiv pages were not opened in this review; the explainer was the source.

**Secondary sources to expand with**

- Williams, Waterman and Patterson, "Roofline: An Insightful Visual Performance Model for Multicore Architectures", Communications of the ACM 52(4), 2009: the model behind §31.3.
- Hwu, Kirk and El Hajj, *Programming Massively Parallel Processors* (4th ed., Morgan Kaufmann): the execution model, occupancy and memory hierarchy of §31.1–31.2 at textbook length.
- Tillet, Kung and Cox, "Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations", MAPL 2019: the design behind §31.9–31.11.
- Hennessy and Patterson, *Computer Architecture: A Quantitative Approach*, the chapter on data-level parallelism and GPUs.
- Ansel et al., "PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation", ASPLOS 2024: TorchDynamo and Inductor (§31.12).

**Unverified claims**

- §31.2: the H100 HBM3 bandwidth of about 3.3 TB/s and the L2 bandwidth estimate (both already labelled in place).
- §31.2: the Blackwell tuning guide's 128 KB shared-memory figure for compute capability 12.0 was not re-read.
- §31.8: `CUBLAS_WORKSPACE_CONFIG=:4096:8`. The CUDA note documents the variable's `:[SIZE]:[COUNT]` format; the page that names this exact value (`torch.use_deterministic_algorithms`) was not opened.
- §31.11: the minimum $16\times16$ operand size for `tl.dot` and the FlashAttention-3 "warp specialisation" description were not checked against a page.
- §31.14: the fp8 format limits (e4m3 largest value 448, e5m2 57,344) and the description of which library each SDPA backend wraps were not checked against a page.

Previous: [Chapter 30: Containers: Docker, the NVIDIA Container Toolkit, and the NGC catalog ←](30_containers_and_ngc.md)

Next: [Chapter 32: Profiling and optimizing training and inference on the GPU →](32_profiling_and_optimization.md)
