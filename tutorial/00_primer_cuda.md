# Day 0 primer: CUDA

> **Time:** ~90 min · **You need:** your laptop terminal, the Spark, `~/file.transformer`, its `.venv`, and the installed CUDA toolkit; basic arrays and functions from the Python/C primers. · **Deep dive:** Chapter 31 §§31.1–31.14, Chapter 32 §§32.2–32.7, Chapter 28 §28.9.

CUDA programs run calculations on NVIDIA's **GPU**, the graphics processing unit. The **CPU**, central processing unit, runs your shell and Python. Today you will compile three GPU programs, check their answers, measure their work, and call a kernel from Python. Read for forty minutes, do the thirty-minute sequence, then spend twenty on the experiment and questions.

Commands marked **[run on the Spark]** belong in the Spark terminal. **[run here]** means the laptop. **[expected]** describes a condition you should check, not an observed transcript. **[from docs]** identifies a documented claim. Every displayed terminal output below comes from a real run on `example-gpu-host`, an `aarch64` Linux host, on 2026-10-06. Your timings will differ. The files behind the examples are under `code/day0/cuda/`; the author's complete transcripts are tracked under runs/day0/p0g/ (local/historical artifact omitted). Your own binaries and outputs go under `work/day0/p0g/` and `work/day0/cuda/`.

## 1. Mental model

> ```text
> CPU: choose data, allocate memory, submit a kernel, wait, check
>                      |
>                      v
> GPU grid: [block 0: thread 0 ... thread T-1]
>           [block 1: thread 0 ... thread T-1] ...
>                      |
>              each thread owns an index
>              out[index] = x[index] + y[index]
> ```
>
> **One-sentence model:** a GPU runs thousands of threads through the same kernel on different data; moving that data through memory is often its main cost.
>
> **Misconception:** launching a kernel means its answer is already ready for the CPU. A launch usually submits work and returns; you must wait before reading the result.
>
> **One-command proof, after compiling in §3:** run the following small add; its final block has extra threads, but the checked output is correct.

[run on the Spark]

```bash
flock ~/file.transformer/.gpu.lock timeout 300 timeout 120 work/day0/p0g/bin/vector_add 1003 128
```

[run on the Spark — real output, 2026-10-06]

```text
vector_add mode=managed n=1003 blocks=8 threads=128 wrong=0 ms=0.002112 GB/s=5.70 GFLOP/s=0.47
```


A **kernel** is a function that runs on the GPU. A **thread** is one execution of that function, with its own index and temporary values. A **block** is a group of threads that can cooperate. A **grid** is the collection of blocks in one launch. These are programming groups, not a list of physical cores. The hardware schedules the blocks; you must not assume block zero completes before block one. [from docs: CUDA 13.0 programming model](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#programming-model).

Read the actual first kernel:

[run on the Spark]

```bash
sed -n '1,5p' code/day0/cuda/vector_add.cu
```

[run on the Spark — real output, 2026-10-06]

```text
#include "common.cuh"
__global__ void add(const float* x, const float* y, float* out, int n) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i < n) out[i] = x[i] + y[i];
}
```


`#include` asks the compiler to read another file; `common.cuh` supplies CUDA declarations and our checked timing helper. `__global__` says this is a GPU kernel callable through launch syntax. `void` means it returns no value directly. `const float* x` is a pointer, an address of single-precision floating-point values that the kernel will read without modifying. `out` is another pointer, where it writes the answer. `n` is the number of valid elements.

`threadIdx.x` is this thread's position inside its block. `blockIdx.x` identifies the block, and `blockDim.x` is the number of threads per block. Their combination gives a unique global index. For a partial-block example, the CPU arithmetic script prints:

[run on the Spark]

```bash
.venv/bin/python code/day0/cuda/measurements.py
```

[run on the Spark — real output, excerpt, 2026-10-06]

```text
n=1003 threads=128 blocks=8 padded_threads=21
block=7 thread=106 global_index=1002 valid=True
block=7 thread=107 global_index=1003 valid=False
add n=16777216 logical_bytes=201326592 logical_flops=16777216
```


The **bounds check**, `if (i < n)`, rejects indices outside the array. The grid must round upward to cover the final valid element, so some launched threads may have no work. `out[i] = x[i] + y[i]` performs one addition at the assigned index. Nobody needs to communicate: each thread writes a different element. This is a good first parallel program because you can understand its ownership rules without learning coordination barriers.

## 2. The 20 things you will use every day

These are reminders, not twenty labs. Source-reading commands use the CPU; GPU commands take the lock. Compile the ladder before invoking its binaries.

1. **Identify the host.** Check where the shell runs before targeting hardware.  
    [run on the Spark] `hostname; uname -m; pwd`  
    [run on the Spark — real output, excerpt] `example-gpu-host`  
    **Gotcha:** A familiar prompt does not prove you are on the GPU host.

2. **Identify the GPU.** Read the hardware and driver properties together.  
    [run on the Spark] `flock ~/file.transformer/.gpu.lock timeout 300 .venv/bin/python code/day0/nvidia_inventory.py metadata`  
    [run on the Spark — real output, excerpt] `device=NVIDIA GB10 capability=12.1 SMs=48 warp=32 max_block=1024`  
    **Gotcha:** A successful Python import alone does not prove CUDA works.

3. **Find the compiler.** Ask the actual toolkit compiler for its version.  
    [run on the Spark] `/usr/local/cuda/bin/nvcc --version`  
    [run on the Spark — real output, excerpt] `Cuda compilation tools, release 13.0, V13.0.88`  
    **Gotcha:** The CUDA number in nvidia-smi is not this compiler version.

4. **Target the instruction architecture.** List code targets supported by this compiler.  
    [run on the Spark] `/usr/local/cuda/bin/nvcc --list-gpu-code | tail -4`  
    [run on the Spark — real output, excerpt] `sm_121`  
    **Gotcha:** CPU aarch64 and GPU sm_121 are different architectures.

5. **Read the kernel.** See the complete thread-level add before its host scaffolding.  
    [run on the Spark] `sed -n '1,5p' code/day0/cuda/vector_add.cu`  
    [run on the Spark — real output, excerpt] `__global__ void add(const float* x, const float* y, float* out, int n) {`  
    **Gotcha:** A .cu file contains both host code and device code.

6. **Read the index.** Recognize local thread and global block coordinates.  
    [run on the Spark] `sed -n '1,5p' code/day0/cuda/vector_add.cu`  
    [run on the Spark — real output, excerpt] `  int i = threadIdx.x + blockIdx.x * blockDim.x;`  
    **Gotcha:** Using threadIdx alone repeats indices in every block.

7. **Read the bounds guard.** Reject padded threads in the final block.  
    [run on the Spark] `sed -n '1,5p' code/day0/cuda/vector_add.cu`  
    [run on the Spark — real output, excerpt] `  if (i < n) out[i] = x[i] + y[i];`  
    **Gotcha:** A divisible test size can hide a missing guard.

8. **Calculate the grid.** Reproduce round-up arithmetic on the CPU.  
    [run on the Spark] `.venv/bin/python code/day0/cuda/measurements.py`  
    [run on the Spark — real output, excerpt] `n=1003 threads=128 blocks=8 padded_threads=21`  
    **Gotcha:** Integer division without round-up misses valid final elements.

9. **Allocate managed arrays.** Locate allocation calls accessible to host and device.  
    [run on the Spark] `rg -n cudaMallocManaged code/day0/cuda/vector_add.cu`  
    [run on the Spark — real output, excerpt] `19:    CHECK(cudaMallocManaged(&x,bytes)); CHECK(cudaMallocManaged(&y,bytes)); CHECK(cudaMallocManaged(&out,bytes));`  
    **Gotcha:** Managed means access management, not free memory traffic.

10. **Recognize explicit copies.** Locate a host-to-device transfer and its direction.  
    [run on the Spark] `rg -n cudaMemcpy code/day0/cuda/vector_add.cu`  
    [run on the Spark — real output, excerpt] `16:    CHECK(cudaMemcpy(x,hx.data(),bytes,cudaMemcpyHostToDevice));`  
    **Gotcha:** A copy still moves bytes on this unified-memory machine.

11. **Launch the grid.** Recognize angle-bracket launch parameters.  
    [run on the Spark] `rg -n 'add<<<' code/day0/cuda/vector_add.cu`  
    [run on the Spark — real output, excerpt] `23:  float ms=measure([&] { add<<<blocks,threads>>>(x,y,out,n); });`  
    **Gotcha:** Submitting the launch does not mean it completed.

12. **Wait for completion.** Locate the host wait before timing begins.  
    [run on the Spark] `rg -n cudaDeviceSynchronize code/day0/cuda/common.cuh`  
    [run on the Spark — real output, excerpt] `18:  CHECK(cudaDeviceSynchronize());`  
    **Gotcha:** A synchronization in the wrong queue or place can mislead timing.

13. **Check errors.** Inspect the error-return test instead of ignoring it.  
    [run on the Spark] `sed -n '7,9p' code/day0/cuda/common.cuh`  
    [run on the Spark — real output, excerpt] `#define CHECK(call) do { cudaError_t e = (call); if(e != cudaSuccess) { \`  
    **Gotcha:** Launch errors and later execution errors need checks at different moments.

14. **Use GPU event time.** Locate milliseconds measured on the GPU queue.  
    [run on the Spark] `rg -n cudaEventElapsedTime code/day0/cuda/common.cuh`  
    [run on the Spark — real output, excerpt] `23:  float ms; CHECK(cudaEventElapsedTime(&ms,start,stop));`  
    **Gotcha:** CPU submission time is not GPU execution time.

15. **Compile and verify the ladder.** Build and run the three teaching kernels.  
    [run on the Spark] `flock ~/file.transformer/.gpu.lock timeout 300 timeout 120 bash code/day0/cuda/run_ladder.sh`  
    [run on the Spark — real output, excerpt] `compiled vector_add sm_121`  
    **Gotcha:** Check wrong=0 before interpreting speed.

16. **Count SAXPY work.** Read the multiply-plus-add at each valid index.  
    [run on the Spark] `sed -n '2,5p' code/day0/cuda/saxpy_bandwidth.cu`  
    [run on the Spark — real output, excerpt] `  if(i<n) out[i]=2.0f*x[i]+y[i];`  
    **Gotcha:** A fused multiply-add counts as two floating-point operations.

17. **Count matmul work.** Read the serial inner accumulation loop.  
    [run on the Spark] `sed -n '6,9p' code/day0/cuda/matmul_naive.cu`  
    [run on the Spark — real output, excerpt] `    for(int k=0;k<n;++k) sum+=a[row*n+k]*b[k*n+col];`  
    **Gotcha:** min_GB/s is not measured memory-controller traffic.

18. **Bridge into PyTorch.** Compile and import the guarded CUDA extension.  
    [run on the Spark] `flock ~/file.transformer/.gpu.lock timeout 300 timeout 120 .venv/bin/python code/day0/cuda/inline_extension.py`  
    [run on the Spark — real output, excerpt] `inline n=1003 max_error=0.0 last=1003.0 nondefault_stream=PASS`  
    **Gotcha:** This forward example does not register an autograd backward.

19. **Call Triton.** Run the small add from the existing Chapter 31 module.  
    [run on the Spark] `flock ~/file.transformer/.gpu.lock timeout 300 timeout 120 .venv/bin/python code/day0/cuda/triton_small.py`  
    [run on the Spark — real output, excerpt] `triton n=1003 BLOCK=128 max_error=0.0 last=1003.0`  
    **Gotcha:** Triton kernel language is different from Triton Inference Server.

20. **Release owned storage.** Inspect explicit cudaFree calls on success.  
    [run on the Spark] `rg -n cudaFree code/day0/cuda/vector_add.cu`  
    [run on the Spark — real output, excerpt] `30:  CHECK(cudaFree(x)); CHECK(cudaFree(y)); CHECK(cudaFree(out));`  
    **Gotcha:** Never free storage while another operation still uses it.



### Host memory, device memory, and this Spark

The **host** is the CPU side of the program; the **device** is the GPU side. On a typical separate GPU card, host and device memory live on different hardware. CUDA's `cudaMalloc` allocates device storage, and `cudaMemcpy` copies bytes between host and device allocations. `cudaMemcpyHostToDevice` names the direction explicitly. You still need this vocabulary to read library code and to work on rented GPUs later.

The Spark has **unified physical memory**: its CPU and GB10 GPU share system memory. That does not turn every Python CPU tensor into a CUDA tensor or remove ordering rules. A device allocation and a host allocation can still be different regions of that same memory. Copying between them still moves bytes. **Managed memory**, requested by `cudaMallocManaged`, is a CUDA allocation accessible through a pointer from CPU and GPU code, with access management handled by the platform. Physical sharing and this allocation API are related ideas, not interchangeable names. [from docs: Spark memory behavior](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html#guidance-for-reporting-memory-resources-with-unified-memory-architecture), [CUDA memory APIs](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__MEMORY.html).

Our default programs allocate managed arrays, initialize them on the CPU, launch work, wait, and then check on the CPU. The vector program's `--copy` option instead uses host vectors, device allocations, and explicit transfers. Run it with the small partial-block case in the ladder. Both modes produce the same mathematical answer. Their displayed kernel timings exclude setup and transfers, so they are **not** a comparison of total managed-versus-copy performance. Chapter 31 §31.6 makes that separate measurement.

### Launch, wait, check, time

`add<<<blocks, threads>>>(x, y, out, n)` launches a grid: angle brackets specify sizes; parentheses pass arguments. `blocks = (n + threads - 1) / threads` rounds upward using integer division. CUDA's `dim3` type describes multi-dimensional sizes; matmul uses two dimensions to assign output rows and columns.

An **asynchronous** launch lets the CPU continue before GPU completion. `cudaGetLastError()` catches launch errors; `cudaDeviceSynchronize()` waits and checks execution errors. Our `CHECK` helper prints the call, location, and readable error, then exits unsuccessfully. Check both submission and completion. [from docs: CUDA error handling](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__ERROR.html).

A **CUDA event** marks a position in a GPU queue. We record start, repeat kernels, record stop, wait, then obtain milliseconds from `cudaEventElapsedTime`. A **millisecond** is one thousandth of a second. Three untimed launches warm each program; add/SAXPY average twenty timed launches, matmul ten. Setup and verification are excluded. [from docs: event API](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__EVENT.html).

**Bandwidth** is bytes moved per second. For add, each output requires reading two `float` values and writing one; each float occupies four bytes here. We report logical traffic divided by event time. **FLOP** means floating-point operation; **GFLOP/s** means billions of operations per second and **TFLOPS** means trillions per second. SAXPY, short for single-precision scalar times X plus Y, computes `2*x+y`, two operations per element even when hardware combines them in a fused multiply-add instruction. Matrix multiplication conventionally counts approximately `2*n*n*n` operations. `measurements.py` reproduces every rate calculation from the captured sizes and durations.

The vector arrays exceed the small on-chip caches at the default size. A **cache** stores recently used data close to compute hardware. Tiny repeated adds may measure cache rather than system-memory traffic. Matmul's `min_GB/s` counts minimum input/output bytes, not actual traffic: the loop rereads values and caches may supply them. Chapter 32 investigates that distinction.

### What the libraries do differently

**cuBLAS** supplies optimized linear algebra, including general matrix multiplication, **GEMM**. Kernels reuse **tiles**, small matrix portions, near compute units and can use **tensor cores**, hardware for supported matrix arithmetic. Layouts, dimensions, and precision influence algorithm selection; not every small matmul reaches the large-matrix reference. Our naive loop lacks these optimizations. Chapter 31 §31.14. [from docs: cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html).

**cuDNN** supplies deep-learning operations and graph execution. A **graph** describes operations and data dependencies. Execution plans can combine supported operations, reducing intermediate storage and launches. **Fusion** means computing several operations together to avoid repeated memory trips. Frameworks may delegate convolution or supported attention paths to this library. Chapter 31 §31.14. [from docs: cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/developer/overview.html).

**FlashAttention** reuses tiles and running softmax statistics to compute attention without storing its full large matrix externally. **Softmax** converts scores into normalized weights, taught in Chapter 2. Equivalent mathematics can move fewer bytes. PyTorch may select a flash-style backend; today we neither installed nor benchmarked the separate package. Chapter 31 §§31.10–31.11. [Implementation documentation](https://github.com/Dao-AILab/flash-attention).

### From Python to your kernel

PyTorch is a Python tensor framework; a **tensor** is a shaped array. For CUDA tensors, `x+y` submits GPU work; `x@y` requests matrix multiplication, often through a CUDA library. `torch.cuda.synchronize()` waits for completion. Reading a scalar with `.item()` also requires its answer. Chapter 31 §31.4 explains why timing only submission misleads.

A **stream** is an ordered GPU queue. Different streams need coordination before sharing results; extra streams do not guarantee overlap. Our extension launches on PyTorch's current stream and checks the input device, shape, data type, and contiguous layout. **Contiguous** means the elements use the ordinary consecutive storage layout. The test uses a non-default stream, waits for it, and checks the complete answer. These details prevent a small demo from teaching a race. Go deeper: Chapter 31 §31.5.

Here is the ten-line calling pattern used by `inline_extension.py`; `CPP` and `CUDA` are the source strings defined above `main` in that file, and `build` is its project-local build directory. This excerpt is a reading aid; run the complete script rather than copying it without its definitions.

```python
from torch.utils.cpp_extension import load_inline
ext = load_inline(name="day0_p0g_add", cpp_sources=CPP,
                 cuda_sources=CUDA, functions=["day0_add"],
                 build_directory=str(build), extra_cuda_cflags=["-O2"])
x = torch.arange(1003, device="cuda", dtype=torch.float32)  # (1003,)
y = torch.ones_like(x)  # (1003,)
z = ext.day0_add(x, y)  # (1003,)
torch.cuda.synchronize()
torch.testing.assert_close(z, x+y, rtol=0, atol=0)
print(z[-1].item())
```

An **extension** is a compiled module imported into Python. `load_inline` uses CUDA and the Ninja build tool. The script sets `CUDA_HOME=/usr/local/cuda`, GPU target `TORCH_CUDA_ARCH_LIST=12.1`, and compiler limit `MAX_JOBS=2`. Compilation time is not kernel time. [from docs: PyTorch C++ extensions](https://docs.pytorch.org/docs/stable/cpp_extension.html).

**Triton**, the kernel language, writes GPU programs through Python syntax. A Triton program handles a tile of indices; the compiler decides how to map its operations to hardware threads. It is different from NVIDIA's similarly named Triton Inference Server. Here is the ten-line small caller; the import uses the existing Chapter 31 module. The complete wrapper also sets its project cache and search path.

```python
import torch
from triton_kernels import triton_add
# The wrapper imports code/nvidia/triton_kernels.py.
torch.manual_seed(0)
x = torch.arange(1003, device="cuda", dtype=torch.float32)  # (1003,)
y = torch.ones_like(x)  # (1003,)
z = triton_add(x, y, BLOCK=128)  # (1003,)
torch.cuda.synchronize()
torch.testing.assert_close(z, x+y, rtol=0, atol=0)
print(f"last={z[-1].item():.1f}")
```

The original module contains add, softmax, and attention kernels; we call only the small add. Chapter 31 §31.9 explains its program indices and masked access. The mask serves the C++ bounds check's purpose.

**Nsight Systems**, invoked as `nsys`, records an application timeline: CPU activity, launches, transfers, and GPU work. **Nsight Compute**, `ncu`, investigates individual kernels, including memory and execution metrics. They answer different questions, and collecting hardware counters may require administrator-enabled permissions. Today we only read their versions. Do not change driver settings to obtain a Day 0 profile; Chapter 32 §32.7 explains both tools and the counter-permission limitation. [from docs: Nsight Systems](https://docs.nvidia.com/nsight-systems/), [Nsight Compute](https://docs.nvidia.com/nsight-compute/).

### Vocabulary to recognize, not memorize

| Term | One-line meaning | Go deeper |
|---|---|---|
| SM | Streaming multiprocessor: a GPU unit that runs the blocks assigned to it and schedules their warps. | Chapter 31 §31.1 |
| Warp | A group of 32 hardware threads scheduled together on this GPU. | Chapter 31 §31.1 |
| Occupancy | Fraction of supported resident warps currently resident; more is not always faster. | Chapter 31 §31.1 |
| Coalescing | Neighboring thread accesses combine into efficient memory transactions. | Chapter 31 §31.2 |
| Shared memory | Programmer-controlled local storage shared by threads in a block. | Chapter 31 §31.2 |
| Registers | Fast per-thread storage for temporary values, with a limited hardware budget. | Chapter 31 §31.2 |
| Tensor core | Hardware that performs matrix operations with supported numerical formats. | Chapter 28 §28.9 |
| Latency hiding | Run ready warps while other warps wait for data or instructions. | Chapter 31 §31.1 |

## 3. Do it now: the three-kernel ladder and Python bridge

**Minutes 0–5: reach the correct terminal.** On your laptop, use its terminal and connect. This connection command is **[run here; laptop connection (unverified)]**:

```bash
ssh -o BatchMode=yes learner@192.0.2.11
```

[expected] A Spark shell. If authentication fails, use Chapter 27; if already on Spark, skip SSH. [run on the Spark]: `cd ~/file.transformer`, then check `hostname`, `uname -m`, `nvidia-smi`, and `uptime`. We observed `example-gpu-host` and `aarch64`. Wait if another compute job is active; the display process alone is normal.

**Minutes 5–15: compile and climb.** Export the small CPU worker limit, then run the ladder. `flock` takes the shared lock so cooperating tutorial jobs cannot use the GPU together. `timeout 300` bounds the command after it acquires the lock; the inner `timeout 120` gives this demo its two-minute execution ceiling. Waiting for the lock is not GPU execution. Never bypass it because a terminal seems quiet.

```bash
export OMP_NUM_THREADS=4
```

[run on the Spark]

```bash
flock ~/file.transformer/.gpu.lock timeout 300 timeout 120 bash code/day0/cuda/run_ladder.sh
```

[run on the Spark — real output, 2026-10-06]

```text
compiled vector_add sm_121
compiled saxpy_bandwidth sm_121
compiled matmul_naive sm_121
vector_add mode=managed n=16777216 blocks=65536 threads=256 wrong=0 ms=1.207152 GB/s=166.78 GFLOP/s=13.90
saxpy n=16777216 threads=256 wrong=0 ms=1.210720 GB/s=166.29 GFLOP/s=27.71
matmul_naive n=512 block=16x16 wrong=0 ms=0.148790 GFLOP/s=1804.12 min_GB/s=21.14 percent_of_98TF=1.841
vector_add mode=copy n=1003 blocks=8 threads=128 wrong=0 ms=0.002197 GB/s=5.48 GFLOP/s=0.46
matmul_naive n=33 block=16x16 wrong=0 ms=0.002461 GFLOP/s=29.21 min_GB/s=5.31 percent_of_98TF=0.030
```


The script uses `/usr/local/cuda/bin/nvcc -arch=sm_121 -O2` and saves binaries under `work/day0/p0g/bin/`. `-O2` enables compiler optimization; `sm_121` targets this GPU's instruction architecture, compute capability 12.1. Require `wrong=0` before comparing speed. The final checks use uneven dimensions.

**Minutes 15–20: read the numbers.** Run the CPU calculation helper; it reads the author's saved evidence, not your live GPU. Your new ladder output should be kept separately with `tee`, the shell tool that copies output into a file while displaying it. Use `... | tee work/day0/p0g/my_ladder.txt` when repeating the ladder command above. Keep the original transcript for comparison.

[run on the Spark]

```bash
.venv/bin/python code/day0/cuda/measurements.py
```

[run on the Spark — real output, excerpt, 2026-10-06]

```text
add: logical_GB/s=166.78 GFLOP/s=13.90 reference_fraction=0.6366
saxpy: logical_GB/s=166.29 GFLOP/s=27.71 reference_fraction=0.6347
matmul: logical_GB/s=21.14 GFLOP/s=1804.12 reference_fraction=0.0184
```


Add/SAXPY reached roughly 64% of the archived 262-GB/s read reference, with logical read-plus-write accounting (against the 246-GB/s copy reference, which also counts reads and writes, it is about 68%). Chapter 28 §28.4 used a different workload; our lower result has no isolated cause. Read it as the answer to a research question: does a one-line kernel get close to the machine's memory bandwidth? The measurement that answers it is the 166.78 GB/s row set against the archived 262 GB/s reference. It rules out the idea that this kernel is limited by arithmetic (13.90 GFLOP/s is a tiny fraction of what the GPU can compute) and leaves open where the remaining third of the bandwidth goes. Section 4's experiment tests the first explanation most people reach for, the block size. Naive matmul measured 1,804.12 GFLOP/s, about 1.84% of Chapter 28 §28.8’s archived **98 TFLOPS achievable BF16 GEMM** (BF16 is bfloat16, a 16-bit numerical format). This is a percent-scale illustration, not theoretical-peak efficiency: precision and shape differ.

Why the naive loop trails the library, in five lines:

1. Each thread computes one output with a serial loop over the inner dimension.
2. It has no explicit shared-memory tiling to reuse input portions across its block.
3. It uses ordinary FP32 (32-bit floating-point) arithmetic, not a tensor-core matrix instruction.
4. Repeated loads, loop dependencies, and finite parallelism leave work unhidden.
5. A large BF16 library GEMM has a different shape and precision, so the ratio illustrates a gap, not controlled efficiency against an FP32 ceiling.

**Minutes 20–27: call your own kernel from PyTorch.** Run the complete extension file.

[run on the Spark]

```bash
flock ~/file.transformer/.gpu.lock timeout 300 timeout 120 .venv/bin/python code/day0/cuda/inline_extension.py
```

[run on the Spark — real output, 2026-10-06]

```text
inline build_or_load_s=13.517
inline n=1003 max_error=0.0 last=1003.0 nondefault_stream=PASS
inline dtype_guard=PASS
```


`max_error=0.0` checks all values. `nondefault_stream=PASS` checks correct stream use. `dtype_guard=PASS` means the wrapper rejected a deliberately wrong numerical type before launching. This forward-only educational extension does not define gradient computation; using it in a training model requires more work in Chapter 31. The visible result today is a verified tensor produced by your compiled kernel.

**Minutes 27–30: compare the Python kernel route.**

[run on the Spark]

```bash
flock ~/file.transformer/.gpu.lock timeout 300 timeout 120 .venv/bin/python code/day0/cuda/triton_small.py
```

[run on the Spark — real output, 2026-10-06]

```text
triton n=1003 BLOCK=128 max_error=0.0 last=1003.0
```


Keep the checked executables and timing evidence in `work/day0/p0g/`. No installation or container was needed.

## 4. Research practice

### 🔬 Do: change only the block size

**Question.** Will a larger block reliably improve vector-add time, or is there no winner at this size?

**Research move: an order-reversal control.** A sweep that always runs 32 → 128 → 256 → 1024 confounds block size with *position in the sequence* (clocks ramp, caches and the page-migration state of managed memory change as the run goes on). Running the same sizes in reverse order separates the two: a real block-size effect keeps its winner when the order flips; an order effect moves with the position.

**Hypothesis and prediction (write both in your log before running).** Name the size you expect to be fastest, and predict yes/no: "its median beats the slowest size's median by more than the largest within-size range, in *both* orders."

**Design.** Change only threads per block: 32, 128, 256 and 1024. Held fixed: element count (16,777,216), `float32`, managed allocation, kernel source, timing helper and the `wrong=0` correctness check. Three trials per order. This is a small comparison, not a full statistical study.

**Metric.** Median kernel milliseconds per block size and order (and the GB/s the program prints, which is the same number in a different unit).

**Variance source (the error bar).** The min–max range across the three trials for each size and order. A difference smaller than that range is not a difference.

**Commands [run on the Spark]** (about 10–20 seconds of GPU time in total, under the lock):

```bash
mkdir -p work/day0/cuda
flock ~/file.transformer/.gpu.lock timeout 120 bash code/day0/cuda/block_sweep.sh \
  | tee work/day0/cuda/sweep_forward.txt
flock ~/file.transformer/.gpu.lock timeout 120 bash -c \
  'for t in 1 2 3; do printf "trial=%s\n" "$t"; for b in 1024 256 128 32; do work/day0/p0g/bin/vector_add 16777216 "$b"; done; done' \
  | tee work/day0/cuda/sweep_reversed.txt
```

Then summarise both files on the CPU **[run on the Spark]**:

```bash
.venv/bin/python - <<'EOF' | tee work/day0/cuda/summary.txt
import collections, re, statistics
for name in ("forward", "reversed"):
    ms = collections.defaultdict(list)
    for line in open(f"work/day0/cuda/sweep_{name}.txt"):
        m = re.search(r"threads=(\d+) wrong=0 ms=([\d.]+)", line)
        if m:
            ms[int(m[1])].append(float(m[2]))
    for threads, v in sorted(ms.items()):
        print(f"{name:8s} threads={threads:<4} n={len(v)} median_ms={statistics.median(v):.4f} range={min(v):.4f}..{max(v):.4f}")
EOF
```

**Results table** (copy into your log):

| Threads | Forward median ms (range) | Reversed median ms (range) | Same rank in both orders? |
|---|---|---|---|
| 32 | | | |
| 128 | | | |
| 256 | | | |
| 1024 | | | |

<details><summary>Author's reference (open after you have written your prediction and run yours)</summary>

The earlier reference ran the forward order, on the Spark on 2026-10-06; the full three-trial transcript (local/historical artifact omitted) is saved. The first trial:

```text
trial=1
vector_add mode=managed n=16777216 blocks=524288 threads=32 wrong=0 ms=1.210013 GB/s=166.38 GFLOP/s=13.87
vector_add mode=managed n=16777216 blocks=131072 threads=128 wrong=0 ms=1.208576 GB/s=166.58 GFLOP/s=13.88
vector_add mode=managed n=16777216 blocks=65536 threads=256 wrong=0 ms=1.210925 GB/s=166.26 GFLOP/s=13.85
vector_add mode=managed n=16777216 blocks=16384 threads=1024 wrong=0 ms=1.213213 GB/s=165.95 GFLOP/s=13.83
```

The summary script applied to that saved transcript **[run here]** (a recomputation of the archived numbers, not a new GPU run):

```text
forward  threads=32   n=3 median_ms=1.2100 range=1.2088..1.2116
forward  threads=128  n=3 median_ms=1.2086 range=1.2079..1.2133
forward  threads=256  n=3 median_ms=1.2109 range=1.2083..1.2236
forward  threads=1024 n=3 median_ms=1.2153 range=1.2132..1.2174
```

The `.venv/bin/python code/day0/cuda/measurements.py` helper prints the same medians from the archived JSON. The fastest-to-slowest gap (1.2086 vs 1.2153 ms, 0.0067 ms) is smaller than the 256-thread range alone (0.0153 ms). The new forward and reversed-order measurements are pasted below.

</details>

**Analysis questions.** Did the fastest size keep its rank when the order flipped? Is any gap larger than the ranges? The program reports about 166 GB/s for every size: what does a nearly constant bandwidth suggest about what limits this kernel (compare with the Spark's 262 GB/s read reference in Chapter 28 §28.4)?

**What would change your mind.** A gap larger than every size's range, with the same winner in both orders and `wrong=0` throughout, would support a real block-size effect for this kernel. A winner that changes with the order says the sequence, not the block size, was being measured.

**What this does not show.** Anything about kernels that reuse data (matmul), other element counts, explicit (non-managed) memory, or other GPUs. Bigger blocks reduce the block count but can limit how blocks fit on an SM; for a memory-bound kernel that moves the same bytes either way, a flat result is the expected outcome, not a failed experiment.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** Measured output from the new reference folder (local/historical artifact omitted); 0.1037 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
day0-cuda-forward (exit 0):
trial=1
vector_add mode=managed n=16777216 blocks=524288 threads=32 wrong=0 ms=1.207219 GB/s=166.77 GFLOP/s=13.90
vector_add mode=managed n=16777216 blocks=131072 threads=128 wrong=0 ms=1.206885 GB/s=166.82 GFLOP/s=13.90
vector_add mode=managed n=16777216 blocks=65536 threads=256 wrong=0 ms=1.206024 GB/s=166.93 GFLOP/s=13.91
vector_add mode=managed n=16777216 blocks=16384 threads=1024 wrong=0 ms=1.211757 GB/s=166.14 GFLOP/s=13.85
trial=2
vector_add mode=managed n=16777216 blocks=524288 threads=32 wrong=0 ms=1.206642 GB/s=166.85 GFLOP/s=13.90
vector_add mode=managed n=16777216 blocks=131072 threads=128 wrong=0 ms=1.206101 GB/s=166.92 GFLOP/s=13.91
vector_add mode=managed n=16777216 blocks=65536 threads=256 wrong=0 ms=1.206851 GB/s=166.82 GFLOP/s=13.90
vector_add mode=managed n=16777216 blocks=16384 threads=1024 wrong=0 ms=1.205702 GB/s=166.98 GFLOP/s=13.91
trial=3
vector_add mode=managed n=16777216 blocks=524288 threads=32 wrong=0 ms=1.206341 GB/s=166.89 GFLOP/s=13.91
vector_add mode=managed n=16777216 blocks=131072 threads=128 wrong=0 ms=1.207472 GB/s=166.73 GFLOP/s=13.89
vector_add mode=managed n=16777216 blocks=65536 threads=256 wrong=0 ms=1.206091 GB/s=166.92 GFLOP/s=13.91
vector_add mode=managed n=16777216 blocks=16384 threads=1024 wrong=0 ms=1.206674 GB/s=166.84 GFLOP/s=13.90
day0-cuda-reversed (exit 0):
trial=1
vector_add mode=managed n=16777216 blocks=16384 threads=1024 wrong=0 ms=1.206475 GB/s=166.87 GFLOP/s=13.91
vector_add mode=managed n=16777216 blocks=65536 threads=256 wrong=0 ms=1.205901 GB/s=166.95 GFLOP/s=13.91
vector_add mode=managed n=16777216 blocks=131072 threads=128 wrong=0 ms=1.206618 GB/s=166.85 GFLOP/s=13.90
vector_add mode=managed n=16777216 blocks=524288 threads=32 wrong=0 ms=1.205762 GB/s=166.97 GFLOP/s=13.91
trial=2
vector_add mode=managed n=16777216 blocks=16384 threads=1024 wrong=0 ms=1.207002 GB/s=166.80 GFLOP/s=13.90
vector_add mode=managed n=16777216 blocks=65536 threads=256 wrong=0 ms=1.207240 GB/s=166.77 GFLOP/s=13.90
vector_add mode=managed n=16777216 blocks=131072 threads=128 wrong=0 ms=1.206362 GB/s=166.89 GFLOP/s=13.91
vector_add mode=managed n=16777216 blocks=524288 threads=32 wrong=0 ms=1.206536 GB/s=166.86 GFLOP/s=13.91
trial=3
vector_add mode=managed n=16777216 blocks=16384 threads=1024 wrong=0 ms=1.207038 GB/s=166.79 GFLOP/s=13.90
vector_add mode=managed n=16777216 blocks=65536 threads=256 wrong=0 ms=1.206070 GB/s=166.93 GFLOP/s=13.91
vector_add mode=managed n=16777216 blocks=131072 threads=128 wrong=0 ms=1.218776 GB/s=165.19 GFLOP/s=13.77
vector_add mode=managed n=16777216 blocks=524288 threads=32 wrong=0 ms=1.206909 GB/s=166.81 GFLOP/s=13.90
day0-cuda-forward threads=32 n=3 median_ms=1.2066 range=1.2063..1.2072
day0-cuda-forward threads=128 n=3 median_ms=1.2069 range=1.2061..1.2075
day0-cuda-forward threads=256 n=3 median_ms=1.2061 range=1.2060..1.2069
day0-cuda-forward threads=1024 n=3 median_ms=1.2067 range=1.2057..1.2118
day0-cuda-reversed threads=32 n=3 median_ms=1.2065 range=1.2058..1.2069
day0-cuda-reversed threads=128 n=3 median_ms=1.2066 range=1.2064..1.2188
day0-cuda-reversed threads=256 n=3 median_ms=1.2061 range=1.2059..1.2072
day0-cuda-reversed threads=1024 n=3 median_ms=1.2070 range=1.2065..1.2070
```

### 📓 Act: the researcher's log

Append an entry to your one Day 0 log, `work/day0/log.md` on the laptop, in the [research log format](../code/research/research_log_template.md). Bring the Spark files home first: `rsync -ai learner@192.0.2.11:~/file.transformer/work/day0/ work/day0/from-spark/`. Use actual numbers and units.

```text
### Day 0: CUDA primer, block size
Date (with timezone), machine:
Question: does any block size beat the others by more than the trial-to-trial range, in both orders?
Prediction (written before running): fastest ____ ; beats slowest beyond the range in both orders: yes / no
Result: forward medians ____ ms; reversed medians ____ ms; largest range ____ ms; ladder add ____ GB/s, SAXPY ____ GFLOP/s, matmul ____ GFLOP/s; raw: work/day0/from-spark/cuda/
Surprise:
Prediction score (hit = size and yes/no both right; near = one right; miss = neither): ____
Next (one controlled comparison, e.g. explicit cudaMalloc instead of managed memory, everything else fixed):
Critique and my response:
```

**Score the prediction** against the line you wrote before running. Predicting "no winner" and being right is a hit.

**Open questions** (one line each):

1. Why is 166 GB/s well below the 262 GB/s read reference, and what would a copy-only kernel reach? [Chapter 31 §31.3](31_cuda_for_pytorch_users.md) builds the bandwidth model.
2. Does managed memory add page-migration cost to the first trial? Chapter 31 §31.2 separates host and device storage.
3. When does block size matter (shared memory, occupancy)? [Chapter 32](32_profiling_and_optimization.md)'s profiler measures occupancy directly.

**Submit for critique.** Render the prompt, replace its `TASK:` line with the Day 0 variant from [critique_prompt.md](../code/research/critique_prompt.md), and ask for a review against [rubric.md](../code/research/rubric.md) dimensions 1 and 5; ask especially whether your conclusion follows from the spread:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: CUDA primer/,$p' work/day0/log.md)" ABSTRACT=none RESULTS=none \
  RAW=work/day0/from-spark/cuda/summary.txt > work/day0/cuda_critique_prompt.txt
```

Record the critique and a three-line response (agree / disagree with evidence / next step) in the entry. Do not turn a narrow measurement into a claim about all GPU programs.

**Done when** this prints `ok` (it fails on a fresh clone):

```bash
test -s work/day0/from-spark/cuda/sweep_reversed.txt && test -s work/day0/cuda_critique_prompt.txt \
  && sed -n '/^### Day 0: CUDA primer/,/^### /p' work/day0/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

## 5. When it breaks

| Symptom | Likely explanation | First useful action |
|---|---|---|
| `nvcc: command not found` | Toolkit binary is outside the shell search path. | Use `/usr/local/cuda/bin/nvcc --version`; Chapter 29 §29.2. |
| Driver cannot be reached | Wrong shell surface or host driver issue. | Confirm hostname and real host terminal; read `nvidia-smi`; Chapter 29 §29.9. |
| Unsupported `sm_121` | You selected an older toolkit. | Read the compiler version and supported GPU codes; do not guess a replacement. |
| `invalid configuration argument` | Launch sizes exceed hardware limits. | Inspect threads and check `cudaGetLastError`; Chapter 31 §31.1. |
| `wrong` is nonzero | Indexing, initialization, or waiting is incorrect. | Stop timing claims; examine the bounds checks and synchronization. |
| Illegal memory access | A kernel accessed storage outside its allocation. | Start with the partial-block checks; restart the failed process after fixing it. |
| Extension cannot find Ninja/toolkit | Build dependencies or `CUDA_HOME` are wrong. | Read build stderr and the shared venv packages; Chapter 31 §31.13. |
| Lock waits or timeout exits | Another tutorial job holds the lock, or this job exceeded its limit. | Wait for the other job; keep the lock and small sizes; Chapter 32 §32.14. |

## 6. Go deeper

| What you want next | Exact place |
|---|---|
| Thread scheduling, warps, and occupancy | [Chapter 31 §31.1](31_cuda_for_pytorch_users.md#311-the-execution-model-plain-words-then-precise) |
| Memory hierarchy and arithmetic per byte | Chapter 31 §§31.2–31.3 |
| Accurate PyTorch timing and streams | Chapter 31 §§31.4–31.5 |
| Copies on this unified-memory machine | Chapter 31 §31.6; Chapter 28 §28.5 |
| Triton add, softmax, then attention | Chapter 31 §§31.9–31.11 |
| Custom CUDA extensions and library dispatch | Chapter 31 §§31.13–31.14 |
| Timeline and kernel profiling | [Chapter 32 §§32.2–32.7](32_profiling_and_optimization.md) |
| Numerical types used by Blackwell tensor cores | [Chapter 28 §28.9](28_dgx_spark_and_nvidia_platform.md#289-blackwell-precisions-what-the-tensor-cores-accept) |

Stop today when you can launch, wait, check, and explain a timing denominator. Save tiling for Chapter 31.

## 7. ✅ Check yourself

1. **What makes thread indices unique across blocks?** *The block index multiplied by block size supplies the block's starting offset; the thread index adds its local position. The bounds check protects the final partial block.*
2. **Why wait after a launch?** *Submission and completion are different events. The CPU must wait before reading GPU-written results; synchronization can also report execution errors.*
3. **Does shared physical memory eliminate `cudaMemcpy`?** *No. Separate allocations can still require byte copies, and CUDA device placement and ordering remain meaningful. Managed allocation is an explicit API choice.*
4. **Why does SAXPY report twice add's operations per element?** *It performs a multiplication and an addition. The FLOP convention counts both even when one hardware instruction fuses them.*
5. **Does 1.84% prove the Spark is inefficient?** *No. It compares a small untiled FP32 teaching kernel with an archived large BF16 library benchmark. It demonstrates why implementation, shape, precision, and the chosen reference must accompany every speed claim.*

## Sources

Every link below was checked to load on 2026-12-08. A quoted phrase means the page was read that day and the phrase is on it; an entry without a quoted phrase was checked to load but not re-read line by line. The Spark outputs are the author's captures; the sources below support the statements about CUDA and the libraries.

**Primary sources**

1. NVIDIA, [CUDA C++ Programming Guide 13.0](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html). Kernels and `__global__`; `threadIdx`, `blockIdx`, `blockDim`; "a thread block may contain up to 1024 threads"; "Thread blocks are required to execute independently"; the `<<<...>>>` execution configuration (§1; §2 "Launch, wait, check, time"; vocabulary table).
2. NVIDIA, CUDA Runtime API 13.0: [memory management](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__MEMORY.html), [error handling](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__ERROR.html), [event management](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__EVENT.html). `cudaMalloc`, `cudaMallocManaged`, `cudaMemcpy`, `cudaFree`, `cudaGetLastError`, `cudaDeviceSynchronize`, `cudaEventElapsedTime` (§2).
3. NVIDIA, [DGX Spark known issues](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html). Unified memory and memory reporting on the Spark (§2 "Host memory, device memory, and this Spark").
4. NVIDIA, [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html) and [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/developer/overview.html) documentation (§2 "What the libraries do differently").
5. PyTorch, [`torch.utils.cpp_extension`](https://docs.pytorch.org/docs/stable/cpp_extension.html) and [CUDA semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html). `load_inline`; asynchronous execution and `torch.cuda.synchronize()` (§2 "From Python to your kernel").
6. NVIDIA, [Nsight Systems](https://docs.nvidia.com/nsight-systems/) and [Nsight Compute](https://docs.nvidia.com/nsight-compute/) documentation (§2).
7. Dao-AILab, [flash-attention repository](https://github.com/Dao-AILab/flash-attention); the method is from Dao, Fu, Ermon, Rudra and Ré, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", NeurIPS 2022, arXiv:2205.14135 (§2).

**Secondary sources to expand with**

- Kirk and Hwu, *Programming Massively Parallel Processors* (Morgan Kaufmann): the standard textbook for kernels, tiling and occupancy.
- NVIDIA, CUDA C++ Best Practices Guide: memory coalescing and bandwidth reasoning.
- Triton language documentation (triton-lang.org) for the Python kernel route.
- Chapters 31 and 32 of this program.

**Unverified claims**

- The warp size of 32 and the SM count of 48 are read from the author's Spark output (`warp=32`, `SMs=48`); the programming guide section that defines warps was not reached in the pages opened on 2026-12-08.
- The paper citation for FlashAttention is given from the repository's own README, not re-read on 2026-12-08.
- No GPU output was re-run on 2026-12-08. The CPU helper `measurements.py`, the summary script and the done-when check were run on the laptop against the saved transcripts.
