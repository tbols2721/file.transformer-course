# Chapter 28: The DGX Spark and the NVIDIA platform: what you have and how it fits together

> **Level:** 201. Assumes Chapters 4 (terminal, venv, torch tensors) and 22 (memory and FLOP arithmetic, the Spark plan). Chapter 27 covers SSH and Linux on the box; Chapter 18.9 covers the number formats.
> **Goal:** Know exactly what your DGX Spark is, measured rather than quoted: how many SMs, how much memory is really usable and why the numbers disagree, how fast the memory and the tensor cores really are, which precision formats this Blackwell GPU supports and what each delivers, what every layer of the NVIDIA software stack does, how to read `nvidia-smi`, and which models you can realistically train and run on it.
> **Code:** `code/nvidia/check_gpu.py` (prints the stack and the GPU, exits cleanly without CUDA), `code/nvidia/bench_matmul.py` (matmul TFLOPS per precision and memory bandwidth), `code/nvidia/test_nvidia_scripts.py`.

---

Chapter 22 did the arithmetic for this machine from the vendor's figures and marked every one of them **(unverified)**. This chapter was written on the machine. Everything labelled **[run on the Spark]** below is the real output of the command above it, produced on 2026-10-06 on `example-gpu-host` (driver 595.91.07, torch 2.14.1+cu130). Everything labelled **[from docs]** is a product fact we did not measure, with the page it comes from. Where the two disagree, the chapter says so.

The two scripts are deliberately small. Run them first on whatever machine you are sitting at, from the repository root with its venv (a bare `python` does not exist on a stock Debian/Ubuntu laptop: `python: command not found`); both detect the absence of a GPU and say so:

```bash
.venv/bin/python code/nvidia/check_gpu.py
.venv/bin/python code/nvidia/bench_matmul.py          # --device cpu --sizes 512 1024 on a laptop
```

---

### 🧠 Think: the question behind this chapter

Our question when choosing workloads for the Spark: how much does precision change measured matrix throughput at a fixed shape? A naive prior treats a hardware headline as a workload-independent training rate. [Mixed-precision research](../paper/explainers/micikevicius_mixed_precision_1710.03740.md) motivates separating arithmetic format, numerical behavior and speed; this lab tests only speed. We ask it as experiment designers deciding which precision merits a later training comparison, and with a sharper second question: is the achievable rate a property of the GPU, or of the GPU *and the matrix shape*? Section 28.8 gives the reference you will measure against: about 98 TFLOPS bf16 for a large 8192³ multiply. Before reading it, predict two numbers for a smaller, more typical shape.

Prediction: ____ (write it in your log before continuing): bf16 median throughput at 4096³ = ___ TFLOPS (above or below 90 % of 98, i.e. 88.2?); bf16 ÷ fp32 throughput ratio at 4096³ = ___×.

## 28.1 The one-page map

Here is the hardware, as documented and as the machine reports it. Every row's source is given; the rest of the chapter measures the rows that matter.

```
                 +------------------------------------------------------------------+
                 |  NVIDIA GB10 "Grace Blackwell" superchip        (one package)     |
                 |                                                                  |
                 |   CPU: 20 Arm cores             NVLink-C2C        GPU: Blackwell  |
                 |   10x Cortex-X925 (3.9 GHz)   <============>     48 SMs          |
                 |   10x Cortex-A725 (2.8 GHz)   coherent, same      6,144 CUDA cores|
                 |   L3 24 MiB                    address space      192 tensor cores|
                 |         |                                              |          |
                 |         +------------------+  +------------------------+          |
                 |                            |  |                                   |
                 |                 128 GB LPDDR5x unified memory, 256-bit, 273 GB/s |
                 |                 (kernel sees 121.7 GiB; torch sees the same)      |
                 +------------------------------------------------------------------+
                        |                   |                      |
                  NVMe 3.7 TB         ConnectX-7 (2x QSFP,     10 GbE, Wi-Fi 7
                  (Samsung, /)        200 Gb/s: 2nd Spark)
                  power: 240 W supply, 140 W SoC TDP                      [from docs]
```

| component | documented [from docs] | measured [run on the Spark] |
|---|---|---|
| CPU | "20-core Arm processor (10 Cortex-X925 + 10 Cortex-A725)" ([hardware.html](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)) | `lscpu`: 20 CPUs, two models, X925 max 3900 MHz, A725 max 2808 MHz, L2 25 MiB (20×), L3 24 MiB (2×) |
| GPU | "NVIDIA Blackwell Architecture with 5th Generation Tensor Cores", "CUDA Cores: 6,144" (hardware.html) | `get_device_properties`: `NVIDIA GB10`, capability 12.1, **48 SMs**, L2 24 MB, 1536 threads/SM, 100 KB shared/SM, `is_integrated=1` |
| memory | "128 GB LPDDR5x unified system memory", "256-bit interface, 4266 MHz, 273 GB/s bandwidth" (hardware.html) | `free -b`: 130,661,138,432 bytes total; `total_memory` the same bytes = 121.7 GiB; **sum() 262–264 GB/s, copy 246 GB/s canonical (245.4 in this run)** (§28.4) |
| CPU–GPU link | "connected via NVLink-C2C chip-to-chip interconnect" ([press release](https://nvidianews.nvidia.com/news/nvidia-puts-grace-blackwell-on-every-desk-and-at-every-ai-developers-fingertips)) | not separately measurable from PyTorch; §28.5 shows its consequence (one pool) |
| storage | "1 TB or 4 TB NVMe M.2 with self-encryption" (hardware.html) | `df -h /`: `/dev/nvme0n1p2 3.7T`, Samsung `MZALC4T0HBL1-00B07` |
| network | "2x QSFP Network connectors (ConnectX-7)", "1x RJ-45 (10 GbE)", "Wi-Fi 7, Bluetooth 5.4" (hardware.html) | `ip -br link`: `enP7s7` up (10 GbE, the SSH path), `wlP9s9` down, `docker0` |
| power | "240W external power supply", "SoC TDP: 140W" (hardware.html) | `nvidia-smi -q`: 5.2 W idle, **36–41 W** during a bf16 matmul loop (§28.6); no power cap reported |
| peak AI | "up to 1 PFLOP at FP4 precision with sparsity" (hardware.html) | **bf16 97.7 TFLOPS, fp8 192 TFLOPS** at 8192³ (§28.8) |

---

## 28.2 The CPU: twenty cores of two kinds

`lscpu` [run on the Spark] prints two blocks, one per core type (abridged; Chapter 27 is where you learn to read the rest):

```
Architecture:            aarch64
CPU(s):                  20
Model name:              Cortex-X925     Core(s) per socket: 10   CPU max MHz: 3900.0000
Model name:              Cortex-A725     Core(s) per socket: 10   CPU max MHz: 2808.0000
Flags: ... sve sve2 svebf16 i8mm bf16 ...
L1d cache: 1.3 MiB (20 instances)   L2 cache: 25 MiB (20 instances)   L3 cache: 24 MiB (2 instances)
```

Two things matter for this tutorial. First, **aarch64**: this is an Arm machine, so x86 wheels and containers do not run, and the torch wheel is the `linux_aarch64` CUDA-13 build (Chapter 22.1's "route 1" worked: `torch 2.14.1+cu130`). Second, the ten X925 "performance" cores and ten A725 "efficiency" cores are one NUMA node with a shared 24 MiB L3; the scheduler mixes them. CPU-side work in a training loop (the Python interpreter, the data pipeline, `tokenizer.encode`) runs here; the `bf16` and `i8mm` flags mean the CPU has bf16 vector instructions too, which is why CPU-only runs of the tutorial's scripts on the Spark are not slow.

---

## 28.3 The GPU: 48 SMs, documented and counted

**Simple version.** A GPU is a grid of identical small processors called *streaming multiprocessors* (SMs). Each SM holds ordinary arithmetic units ("CUDA cores": one fp32 multiply-add per clock each) and *tensor cores*, which do a small matrix multiply-accumulate per clock. Peak FLOPS is SMs × (per-SM rate) × clock.

**What NVIDIA documents.** The DGX Spark hardware page gives "6,144 CUDA cores" and "5th Generation Tensor Cores" but not the SM count [from docs]. The RTX Blackwell architecture whitepaper describes the Blackwell SM: "each SM includes 128 CUDA Cores, one Blackwell Fourth-Generation RT Core, four Blackwell Fifth-Generation Tensor Cores, 4 Texture Units, a 256 KB Register File, and 128 KB of L1/Shared Memory" ([whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf), "SM Architecture", p. 10) [from docs]. The CUDA Programming Guide's technical-specifications table gives, for compute capability 12.x, 1536 resident threads per SM, 100 KB maximum shared memory per SM and 64 K 32-bit registers ([compute capabilities](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html)) [from docs].

**What torch reports** [run on the Spark], from `check_gpu.py`:

```
== GPU ==
name            NVIDIA GB10
capability      12.1   (torch.cuda.get_arch_list(): ['sm_80', 'sm_90', 'sm_100', 'sm_110', 'sm_120'])
SMs             48
properties      L2_cache_size=25165824, max_threads_per_multi_processor=1536, regs_per_multiprocessor=65536, shared_memory_per_multiprocessor=102400, warp_size=32, is_integrated=1
```

The arithmetic closes: 48 SMs × 128 CUDA cores = **6,144**, the documented figure, and 48 × 4 = **192 tensor cores**. The per-SM limits (1536 threads, 65,536 registers, 102,400 B = 100 KB shared memory) match the programming guide's 12.x column exactly. `is_integrated=1` is the flag that says "this GPU has no memory of its own" (§28.5). The L2 is 24 MiB. `get_arch_list` shows the torch wheel ships compiled kernels for `sm_120`, which is why nothing needs `nvcc` (§28.10).

**Compute capability 12.1.** Capability numbers name the instruction set the GPU runs (Chapter 31 goes into it). Data-centre Blackwell (B200) is 10.0; the GeForce RTX 50 series is 12.0; GB10 reports **12.1**, and NVIDIA's list has the row "NVIDIA GB10 (DGX Spark)" at 12.1 [from docs: [CUDA GPU compute capability](https://developer.nvidia.com/cuda/gpus)]. The CUDA Programming Guide groups 12.0 and 12.1 under "12.x" with the same per-SM limits, and torch's `sm_120` kernels run on it, which `check_gpu.py` confirms.

---

## 28.4 Memory: why 128, 121, 121.7 and 124608 are the same number

Four different figures describe one pool of LPDDR5x:

| where | prints | means |
|---|---|---|
| spec sheet [from docs] | 128 GB | the chips: 128 × 2³⁰ bytes (137.4 × 10⁹ bytes) |
| `free -b` [run on the Spark] | `Mem: 130661138432` total | what the kernel can hand out: 121.69 GiB = 130.66 GB (decimal) |
| `free -g` [run on the Spark] | `Mem: 121` | the same, in GiB, rounded **down** |
| `torch.cuda.get_device_properties(0)` [run on the Spark] | `total_memory=124608MB` (repr) / `130,661,138,432` bytes (attribute) | the same bytes again; the repr's "MB" is MiB (130,661,138,432 ÷ 2²⁰ = 124,608.17; the repr drops the fraction) |
| `torch.cuda.mem_get_info()` [run on the Spark] | `free 87.1 GiB of 121.7 GiB` (first run), `98.2 GiB` (later) | total = the same bytes; free = the kernel's *MemFree*, see §28.5 |

So "128 GB" versus "121.7 GiB" is two effects. Binary versus decimal units account for nothing here, because 128 GiB and 121.7 GiB are both binary; the missing **6.3 GiB** (137,438,953,472 − 130,661,138,432 = 6,777,815,040 bytes) is memory the firmware and the kernel reserve before user space starts (the GPU's own carve-outs, the display, the kernel image). We measured the gap; the exact split of those 6.3 GiB is not published and we did not find a document for it **(unverified)**. `torch.cuda.get_device_properties(0).total_memory` equals `MemTotal` to the byte: on this machine the GPU's "total memory" *is* system RAM.

**Bandwidth, measured.** `bench_matmul.py` ends with a bandwidth test: a 4 GB fp32 tensor is copied device-to-device (every byte read once and written once, so 8 GB of traffic per copy) and summed (4 GB read):

```bash
flock ~/file.transformer/.gpu.lock .venv/bin/python code/nvidia/bench_matmul.py
```
```
copy_    4.00 GB tensor:    32.61 ms ->   245.4 GB/s (read+write counted)
sum()    4.00 GB tensor:    15.28 ms ->   261.9 GB/s (read only)
vendor figure for the DGX Spark: 273 GB/s -> copy 90%, sum 96% of it
```
[run on the Spark]. A second run with a 2 GB tensor gave 245.0 and 263.9 GB/s (90 % and 97 %). The vendor's 273 GB/s is the bus limit (256 bits × 8533 MT/s ÷ 8 = 273 × 10⁹ B/s, which is where the number comes from); a reduction reaches 96–97 % of it, a copy 90 % (reads and writes on the same bus turn around). Chapter 22.11’s original decode ceilings used 273; their canonical summaries now use 262; §28.12 recomputes them with **262 GB/s**, the number a real kernel sees. The question here was whether the spec sheet's bandwidth is reachable; the measurement answers "90–97 % of it, depending on whether the bus also carries writes", and it rules out using 273 as a planning number for any bandwidth-bound workload, such as batch-1 decoding in Chapter 33.

First-touch writes are slower: the 100 GiB fill in §28.5 ran at 197 GB/s because the kernel was mapping pages as the GPU wrote them.

---

## 28.5 Unified memory in practice

**Simple version.** On a data-centre GPU there are two memories, and "does it fit" means "does it fit in the GPU's". On the Spark there is one, shared by the operating system, your Python process, the model, the KV cache and the desktop. Three consequences: a single tensor can be as large as the free RAM; `nvidia-smi` cannot report "GPU memory" because there is no such separate thing; and "offload to CPU" does not free anything.

**A 100 GiB tensor on `cuda`.** The test allocates 100 GiB, writes every byte, prints what the system sees, and frees it (`runs/28/big_alloc.py` on the Spark, a file this repository does not track; the full script is twelve lines of `torch.empty`, `fill_`, `mem_get_info`, `nvidia-smi`, `free -g`, `memory_summary`):

```python
x = torch.empty(100 * 1024**3, dtype=torch.uint8, device="cuda")     # (100 GiB,) uninitialized
x.fill_(1)                                                            # touch every byte
```
```
before: free 98.2 GiB of 121.7 GiB
alloc 2.44 s, fill 100 GiB 0.55 s = 197 GB/s write
with tensor alive: free 8.8 GiB; torch allocated 100.0 GiB, reserved 100.0 GiB
```
[run on the Spark]. While the tensor was alive, `nvidia-smi` and `free -g` saw this:

```
| N/A   49C    P0             20W /  N/A  | Not Supported          |     96%      Default |
|    0   N/A  N/A          144523      C   .venv/bin/python                      10260... |
               total        used        free      shared  buff/cache   available
Mem:             121         103           8           0          10          17
```

The per-process column shows the 102,400 MiB (truncated to `10260...` by the column width); the "Memory-Usage" column says `Not Supported`; and `free -g` counts the same 100 GiB as ordinary *used* RAM. `torch.cuda.memory_summary(abbreviated=True)` reported `Allocated memory 102400 MiB`, `GPU reserved memory 102400 MiB`, one allocation, one segment, zero OOMs and zero `cudaMalloc retries`. After `del x; torch.cuda.empty_cache()`: `free 109.5 GiB; allocated 0.0 GiB, reserved 0.0 GiB`. Allocation took 2.4 s (the driver maps 100 GiB of pages), the fill 0.55 s.

**Why `nvidia-smi` prints "Not Supported".** The DGX Spark known-issues page states it: "On iGPU platforms, `nvidia-smi` will display 'Memory-Usage: Not Supported' even though per-process GPU memory is listed", because an integrated GPU has no dedicated framebuffer ([known-issues.html](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html)) [from docs]. `nvidia-smi -q` accordingly prints `FB Memory Usage Total/Used/Free: N/A` and `BAR1 Memory Usage: N/A` [run on the Spark]. Use `free -g` (or `htop`, which is installed; `nvtop` is not) for the pool, and `torch.cuda.memory_allocated()` for your process.

**Why `mem_get_info` says less than `free`.** Before the test, `free -g` showed 97 GiB free plus 20 GiB of page cache ("buff/cache"), 116 GiB *available*; `torch.cuda.mem_get_info()` said 98.2 GiB free. The same page documents this: `cudaMemGetInfo` "does not account for memory that could potentially be reclaimed from SWAP", and developers "should consider the possibility of DRAM reclamation ... and not rely solely on the values returned by cudaMemGetInfo" [from docs]. The page names swap. The page-cache case is our measurement. Read `mem_get_info`'s free as a floor: the kernel will drop page cache to satisfy a larger allocation, as the 100 GiB allocation above shows (it succeeded with only 98.2 GiB "free").

**"Offload" buys nothing here.** ZeRO-Offload and `device_map="auto"`-style spilling (Chapter 22.10) move optimizer state or layers to "CPU memory" to make room in GPU memory. On the Spark both are the same 121.7 GiB, so offloading only adds copies. The one real lever is *bytes per parameter*: bf16 instead of fp32, LoRA instead of full fine-tuning, 4-bit bases (Chapter 22.12's table, restated in §28.12).

---

## 28.6 Storage, networking, power and clocks

**Storage** [run on the Spark]: `df -h /` → `/dev/nvme0n1p2  3.7T  322G  3.2T  10% /`; `lsblk` names the drive `SAMSUNG MZALC4T0HBL1-00B07`. The documented option is "1 TB or 4 TB NVMe M.2 with self-encryption" [from docs]; 4 TB decimal is 3.6 TiB, and `df`'s "3.7T" is that same drive after partitioning. A 70B model in bf16 is 140 GB; the disk holds twenty of them.

**Networking.** The RJ-45 port (`enP7s7`, 10 GbE) is what SSH uses. The two QSFP ports are the ConnectX-7 NIC, "200 Gbps" on the product page [from docs]. The clustering guide says each Spark has "two QSFP ports (sometimes called 'ConnectX-7 ports') on the back of the device", that approved "Quad Small Form-factor Pluggable (QSFP) cables" (direct-attach, Amphenol and Luxshare models are listed) carry "up to 200 Gigabits per second", that "each QSFP port has two PCIe addresses", so "plugging in two cables shows a total of four Linux Ethernet interfaces" (two per cable), and that the link is a RoCE (RDMA over Converged Ethernet) interface configured through "NVIDIA Sync Cluster Assistant" ([spark-clustering.html](https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html)) [from docs]. The product page's claim for the pair: its "2x 128 GB DGX Spark" column lists "Up to 400B parameters" ([product page](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)); the January 2025 press release, written when the product was called Project DIGITS, said two units "can be linked to run up to 405-billion-parameter models" [from docs]. Nothing is plugged into the QSFP ports on this machine (`lspci` shows no Mellanox device enumerated; the ConnectX-7 appears only when a link is configured **(unverified)** — we see the NVMe controller and NVIDIA bridges only). We have one Spark, so everything two-Spark in this chapter is [from docs].

**Power and thermals** [run on the Spark], `nvidia-smi -q -d POWER,TEMPERATURE,CLOCK` on the idle machine (abridged to the lines that are not `N/A`):

```
    Temperature
        GPU Current Temp                               : 36 C
        GPU T.Limit Temp                               : 61 C
    GPU Power Readings
        Average Power Draw                             : 5.22 W
        Instantaneous Power Draw                       : 5.22 W
        Current Power Limit                            : N/A
    Clocks
        Graphics                                       : 208 MHz
        SM                                             : 208 MHz
        Memory                                         : N/A
    Max Clocks
        Graphics                                       : 3003 MHz
        SM                                             : 3003 MHz
```

Idle, the SM clock drops to 208 MHz and the chip draws 5 W. Under a bf16/fp8 matmul loop (`nvidia-smi dmon`, §28.11) it held **2554 MHz** at 36–41 W and 48–51 °C; during the 10M-parameter training run, 2502 MHz at 39 W and 55 °C. The power limit is `N/A` because the GPU is one part of a 140 W SoC budget [from docs] that `nvidia-smi` does not expose; the "T.Limit" of 61 °C is how far the current temperature is from the throttle point, not the point itself (NVIDIA's newer "T.Limit" convention; we did not reach it). The 3003 MHz "Max Clocks" is a ceiling we never saw under sustained load; §28.7 uses the clock we measured.

---

## 28.7 Reading the spec sheet: from "1 PFLOP" to a usable bf16 number

**What the headline means.** "Up to 1 PFLOP at FP4 precision with sparsity" [from docs] counts 4-bit tensor-core operations and assumes *2:4 structured sparsity* (half the weights in every group of four are zero and the hardware skips them), which doubles the quoted rate. Transformer training uses dense bf16 matmuls. The tensor-core rates on NVIDIA GPUs halve as the format widens: FP4 → FP8 → bf16/fp16 is 4 : 2 : 1 (the H100 page lists FP8 at exactly twice its bf16 figure; the RTX 5090's "3352 AI TOPS" is its FP4-sparse number, and the Blackwell whitepaper's Appendix A lists that card at 1676 / 838 / 419 dense TFLOPS for FP4 / FP8 / FP16 [from docs]). So:

$$1000\ \text{(FP4, sparse)} \to 500\ \text{(FP4, dense)} \to 250\ \text{(FP8)} \to \mathbf{125\ TFLOPS\ (bf16, dense)}.$$

That is the inference Chapter 22.1 made ("near 125 TFLOPS"). A second route gives the same number from the hardware: per SM, four 5th-generation tensor cores deliver 1024 dense fp16/bf16 FLOPs per clock (derived from the RTX 5090 spec: 3352 TOPS ÷ (170 SMs × 2.407 GHz) = 8192 FP4-sparse ops per SM-clock, ÷ 8 = 1024 [from docs, our arithmetic]); at the 2554 MHz we measured under load, 48 × 1024 × 2.554 × 10⁹ = **125.5 TFLOPS** dense bf16, and 251 TFLOPS fp8. The spec's 1 PFLOP therefore assumes a sustained clock near 2.54 GHz, which is what the chip actually ran at, not the 3003 MHz maximum. For fp32 on the CUDA cores: 6,144 × 2 FLOPs × 2.554 GHz = 31.4 TFLOPS.

**What we reached** (§28.8): 97.7–99.8 TFLOPS bf16 (**78–80 %** of 125.5), 192 TFLOPS fp8 (77 % of 251), 19.3 TFLOPS fp32 (61 % of 31.4). cuBLAS reaching 75–80 % of the tensor-core peak on a large square matmul is normal; the rest is memory traffic and tiles that do not divide evenly. So the honest numbers for this GPU are: **peak 125 TFLOPS bf16, achievable 98**.

**Comparison** (cited specs; dense figures derived from the sparse ones where the vendor quotes only sparse):

| GPU | memory | bandwidth | dense bf16 TFLOPS | power | source |
|---|---|---|---|---|---|
| **DGX Spark (GB10)** | 128 GB LPDDR5x (121.7 GiB usable) | 273 GB/s (262 measured) | 125 implied, **98 measured** | 140 W SoC | hardware.html; this chapter |
| RTX 4090 (Ada) | 24 GB GDDR6X, 384-bit | 1 TB/s (whitepaper) | ≈330 (1321 "AI TOPS" = FP8 sparse ÷ 4; whitepaper: 330.3 with FP16 accumulate, 165.2 for BF16 with FP32 accumulate) | 450 W | [RTX 4090 page](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/), whitepaper p. 13 and Appendix A (p. 46–47) |
| RTX 5090 (Blackwell) | 32 GB GDDR7, 512-bit | 1.792 TB/s (whitepaper) | ≈419 (3352 FP4-sparse ÷ 8; whitepaper: 419 with FP16 accumulate, 209.5 for BF16 with FP32 accumulate) | 575 W | [RTX 5090 page](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/), whitepaper p. 13–14 and Appendix A (p. 46–47) |
| H100 SXM (Hopper) | 80 GB HBM3 | 3.35 TB/s | 989 (page: "1,979" with sparsity) | up to 700 W | [H100 page](https://www.nvidia.com/en-us/data-center/h100/) |
| B200 (Blackwell, data centre) | 180 GB HBM3e (1,440 GB ÷ 8) | 8 TB/s (64 TB/s ÷ 8) | ≈2,250 (FP4 "144 PFLOPS \| 72 dense" ÷ 8 GPUs ÷ 4) | ~1.8 kW/GPU (14.3 kW ÷ 8) | [DGX B200 page](https://www.nvidia.com/en-us/data-center/dgx-b200/), per-GPU = system ÷ 8 |

The two GeForce rows and the Spark's 125 use the same convention: the tensor-core rate with FP16 accumulate. The whitepaper also lists a BF16 rate with FP32 accumulate, which is half of it. The Spark has **more memory than an H100** (121.7 GiB versus 80 GB) and four to five times a gaming card's, at **one twelfth of the H100's bandwidth** and one tenth of its dense bf16 compute. Read the table by workload (Chapter 22.5 and 22.11 derive why): training speed depends on shape, kernels and memory traffic; Chapter 32 finds bandwidth-bound eager training, and Chapter 34 provides H100 workload measurements rather than a universal GEMM-to-step ratio; batch-1 inference is bandwidth-bound, so the Spark decodes about 12× slower than an H100 *for a model that fits in both*, but it can hold a 70B model in 4-bit or a 7B model with full fp32 Adam state, which a 32 GB card cannot. Capacity is what you are buying; bandwidth is what you give up.

---

## 28.8 Measured compute: `bench_matmul.py`

**What it does.** For each size $n \in \{2048, 4096, 8192\}$ and each format, three untimed matmuls (warm-up: cuBLAS picks its kernel, the clock ramps), then ten timed ones between `torch.cuda.synchronize()` calls, and TFLOPS $= 2n^3 / t$. fp32 is timed with `torch.set_float32_matmul_precision("highest")`, TF32 with `"high"` on the *same* fp32 tensors; fp8 uses `torch._scaled_mm` (E4M3 inputs, fp32 scales, bf16 output) when it works on the device (`check_gpu.py` showed `fp8 _scaled_mm ok`; `int8 _int_mm ok` too).

```bash
flock ~/file.transformer/.gpu.lock .venv/bin/python code/nvidia/bench_matmul.py
```
```
GPU: _CudaDeviceProperties(name='NVIDIA GB10', major=12, minor=1, total_memory=124608MB, multi_processor_count=48, ...)
device cuda; fp8 via torch._scaled_mm: yes
dtype       n  ms/matmul   TFLOPS
fp32     2048      0.991    17.33
tf32     2048      0.425    40.43
bf16     2048      0.172    99.79
fp16     2048      0.175    98.44
fp8      2048      0.104   164.57
fp32     4096      7.141    19.25
tf32     4096      3.301    41.63
bf16     4096      1.644    83.60
fp16     4096      1.650    83.28
fp8      4096      0.777   176.96
fp32     8192     57.641    19.08
tf32     8192     24.839    44.27
bf16     8192     11.260    97.65
fp16     8192     11.425    96.23
fp8      8192      5.725   192.06
best: fp8 at n=8192: 192.06 TFLOPS
```
[run on the Spark]. **Your numbers will differ by a few percent.** Re-runs on the same Spark (walkthrough 3, same day) gave bf16 8192³ **90.4** TFLOPS with another user's job on the GPU and **92.2** alone (`--sizes 8192 --reps 30`; fp8 176.7), with SM clocks between 2236 and 2561 MHz, against the 97.65 above. Treat roughly **85–98 TFLOPS** bf16 at 8192³ as normal for a short benchmark on an otherwise idle GPU. Sustained or hot runs read lower: Chapter 28b.12's 60-repetition run gave 80.8, and its five-minute loop right after it started at 71 °C with SM clocks settling near 1.9 GHz. If you are well below that, look for other GPU work first: `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv` lists every process on the GPU, including jobs that did not take `.gpu.lock`. Summarised, with the ratios:

| format | 2048³ | 4096³ | 8192³ | vs fp32 (8192) | fraction of implied peak |
|---|---|---|---|---|---|
| fp32 (CUDA cores) | 17.3 | 19.3 | 19.1 | 1× | 61 % of 31.4 |
| TF32 (tensor cores, fp32 tensors) | 40.4 | 41.6 | 44.3 | 2.3× | — |
| bf16 | 99.8 | 83.6 | 97.7 | 5.1× | 78 % of 125.5 |
| fp16 | 98.4 | 83.3 | 96.2 | 5.0× | 77 % |
| fp8 E4M3 | 164.6 | 177.0 | 192.1 | 10.1× | 77 % of 251 |

**TF32 and the fp32 switch.** TF32 is a tensor-core mode that takes fp32 inputs, rounds the mantissa to 10 bits (fp16's), multiplies on the tensor cores and accumulates in fp32 (Chapter 18.9's table: TF32 has fp32's 8 exponent bits and fp16's 10 fraction bits). PyTorch turns it **off** by default for matmuls (`torch.backends.cuda.matmul.allow_tf32 = False`; the flag "defaults to False in PyTorch 1.12 and later" [from docs: [CUDA semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html)]; `check_gpu.py` printed `float32 matmul precision: 'highest'; allow_tf32 (matmul) False, (cudnn) True`, so convolutions already use it). One line changes it:

```python
torch.set_float32_matmul_precision("high")      # fp32 matmuls may use TF32: 19 -> 42 TFLOPS here
# equivalent, older spelling: torch.backends.cuda.matmul.allow_tf32 = True
```

The cost, measured on a 1024² matmul against an fp64 reference (`runs/28/precision_demo.py` on the Spark, not tracked in this repository) [run on the Spark]:

```
fp32 matmul  rel err 3.33e-07
TF32 matmul  rel err 2.94e-04   (same fp32 tensors, set_float32_matmul_precision('high'))
bf16 matmul  rel err 2.87e-03
fp16 matmul  rel err 3.60e-04
```

TF32 is a thousand times less precise than fp32 and ten times *more* precise than bf16, for 2.3× the speed; bf16 is 2.2× faster again. If a script of yours runs fp32 on the Spark (the Chapter 9 lab, `transformer.py`), `"high"` is the free speed-up and the usual choice; use `"highest"` when you are checking gradients (Chapter 15) or comparing against the CPU numbers in this tutorial.

**bf16 versus fp16.** Within 1–2 % of each other at every size: same tensor-core rate. Choose bf16 for training (no loss scaling, Chapter 18.9) and fp16 only when a pre-trained checkpoint or kernel requires it.

**Why 2048³ and the 4096³ bf16 dip.** A $2048^3$ matmul is 17 GFLOP, 0.17 ms: launch latency and the clock ramp are a visible fraction, which is why Chapter 22.5 warned that small matmuls underperform (on this CPU a $128^3$ ran at 0.138 versus 0.179 TFLOPS). Here 2048³ already reaches 99.8 TFLOPS because 2048 divides the kernel's tile sizes evenly. The 4096³ bf16/fp16 result (83.6) is **lower** than both neighbours in two separate runs (`train_gpu.py --bench-matmul` got 84.5 at 4096³); the fp8 and TF32 rows do not dip. We did not find the cause; a different cuBLAS kernel choice at that shape is the likely one **(unverified)**; Chapter 32's profiler is the tool for the question. The practical reading: this GPU's bf16 matmul rate is **≈98 TFLOPS** on large shapes and 84 on an unlucky one, and the 1.1M lab model's $128 \times 128$ matrices get nowhere near either.

**The research question this section answers, and what it leaves open.** The 🧠 question was whether achievable throughput belongs to the GPU or to the GPU and the shape. The table answers it for this machine: the same bf16 tensor cores gave 99.8, 83.6 and 97.7 TFLOPS at three sizes, so a single "TFLOPS of the Spark" is a shape-specific number, and any ratio between two machines (Chapter 34 compares the H100 at two shapes and gets 9.6× and 7.6×) inherits that dependence. It rules out reading the 4096³ result as a slower GPU; it does not yet rule out clock or load effects as the cause of the dip, which is why the 🔬 Do block repeats the measurement.

**The training scripts, as Chapter 22.12 asked.** Chapter 22's own benchmark and its first two steps, on the paper's text:

```bash
flock ~/file.transformer/.gpu.lock .venv/bin/python code/train_gpu.py --bench-matmul
flock ~/file.transformer/.gpu.lock .venv/bin/python code/train_gpu.py --steps 100 --batch 32 --data paper/attention_is_all_you_need.txt
flock ~/file.transformer/.gpu.lock .venv/bin/python code/train_gpu.py --steps 100 --batch 64 --block 512 \
    --d-model 384 --layers 6 --heads 6 --kv-heads 2 --d-ff 1024 --data paper/attention_is_all_you_need.txt
```
```
cuda torch.float32   4096^3 matmul:     7.19 ms =    19.12 TFLOPS
cuda torch.bfloat16  4096^3 matmul:     1.63 ms =    84.52 TFLOPS

world 1, device cuda:0, matmul dtype bfloat16 (autocast), single process; 1,120,896 params; 4,096 tokens/step (1 ranks x 32 x 128 x accum 1)
step    10 loss 3.6821 lr 1.00e-03 |g|  1.582    0.6s     72540 tok/s   0.57 TFLOPS achieved
step    50 loss 2.7374 lr 6.44e-04 |g|  0.502    1.1s    190666 tok/s   1.51 TFLOPS achieved
step   100 loss 2.4420 lr 1.00e-04 |g|  0.886    1.7s    239867 tok/s   1.90 TFLOPS achieved

world 1, device cuda:0, matmul dtype bfloat16 (autocast), single process; 9,482,112 params; 32,768 tokens/step (1 ranks x 64 x 512 x accum 1)
step    10 loss 3.0804 lr 1.00e-03 |g|  1.571    5.7s     57563 tok/s   4.09 TFLOPS achieved
step    50 loss 2.2740 lr 6.44e-04 |g|  0.789   26.1s     62835 tok/s   4.46 TFLOPS achieved
step   100 loss 1.5841 lr 1.00e-04 |g|  1.099   51.6s     63524 tok/s   4.51 TFLOPS achieved
```
[run on the Spark], abridged to three of the ten log lines each. Against Chapter 22.5's estimate table:

| config | Historical Chapter 22 estimate (5–30 % MFU of 125) | measured | MFU vs 97.7 achievable |
|---|---|---|---|
| 1.1M, $T$=128, $B$=32 | 790K–4.7M tok/s | **240K tok/s**, 1.90 TFLOPS, 17 ms/step | 1.9 % |
| 10M, $T$=512, $B$=64 | 88K–528K tok/s | **63.5K tok/s**, 4.51 TFLOPS, 516 ms/step | 4.6 % |

The 1.1M result is what Chapter 22 predicted ("overhead-bound; expect the low end or below"): 17 ms for a step whose matmuls would take well under a millisecond. The 10M result is *below* Chapter 22's low estimate, and the cause is not the GPU: at 100 steps of 32,768 tokens the step costs 2.3 TFLOP of model arithmetic, 23 ms at the measured matmul rate, yet it takes 516 ms with the GPU reporting 96 % busy and 39 W, a similar reported GPU draw to the matmul loop. The kernel profile, rather than this power comparison, identifies the memory-bound work: the Chapter 19 model materialises its $(B, H, T, T)$ attention scores (Chapter 22.4), the character vocabulary makes the output matmul tiny, and the elementwise work (norms, SwiGLU, softmax, AdamW) moves bytes without multiplying. Chapter 32 profiles exactly this step; Chapter 25's fused attention is the fix. The loss did what Chapter 19 said it would: 1.58 after 100 steps on a 62 KB text is the start of memorisation.

**What Chapter 22 should use.** Replace its "~125 TFLOPS bf16 (inference)" with: **peak 125 TFLOPS (now consistent with the measured clock), achievable 98 TFLOPS bf16 (`bench_matmul.py`, 8192³), 192 TFLOPS fp8**. For the estimate table in §22.5, use 98 as the denominator: then the measured 10M run is 4.6 % MFU, and a 20-tokens-per-parameter run of the 10M model (190M tokens) takes 190M ÷ 63.5K = **50 minutes** as the script stands, not 6–36. The 100M config, whose matrices are large enough to be compute-bound, is the one for which the 30 % end of the range becomes plausible; measure it with `--steps 20` before committing to a 1.5B-token run.

---

## 28.9 Blackwell precisions: what the tensor cores accept

For a unified treatment of rounding, accumulation, master weights, loss scaling and per-device autocast behavior, see Chapter 40 §§40.1–6 once that chapter is delivered. For now, use Chapters 18 §18.9 and 31 §31.8 together.

[Chapter 40](40_numerics_and_mixed_precision.md) measures what each of these precisions does to a training step.

Chapter 18.9 defined fp32, bf16 and fp16 (sign/exponent/fraction bits, range, eps). Blackwell's 5th-generation tensor cores add fp8 and fp4 to the list. Every row below was exercised on the Spark by `check_gpu.py` or `precision_demo.py` except the NVFP4 row, which is [from docs].

| format | bits (s/e/f) | max | eps | tensor-core rate here | used for |
|---|---|---|---|---|---|
| fp32 | 1/8/23 | 3.4e38 | 1.2e-7 | 19 TFLOPS (CUDA cores) | master weights, optimizer state, losses, norms, gradient checks |
| TF32 | 1/8/10 (in fp32 storage) | 3.4e38 | 9.8e-4 | 42–44 | fp32 code made faster with one switch (§28.8) |
| bf16 | 1/8/7 | 3.4e38 | 7.8e-3 | 98 | autocast training and inference: the default |
| fp16 | 1/5/10 | 65,504 | 9.8e-4 | 96 | legacy checkpoints; needs loss scaling |
| fp8 E4M3 | 1/4/3 | 448 | 0.125 | 192 | forward/backward matmuls in fp8 recipes (Transformer Engine, `torchao`); weights and activations |
| fp8 E5M2 | 1/5/2 | 57,344 | 0.25 | (same unit) | gradients in fp8 recipes: range over precision |
| NVFP4 (E2M1 + scales) | 1/2/1 per element, one E4M3 scale per 16 values, one fp32 per tensor | ±6 per element | — | "up to 1 PFLOP" sparse [from docs] | inference weights and activations (TensorRT-LLM, vLLM, NIM) |
| int8 | integer | 127 | 1 | `_int_mm` ok (not timed) | weight-only or weight+activation quantization (Chapter 22.11) |
| int4 | integer | 7 | 1 | no native matmul; unpacked to bf16/int8 by kernels | QLoRA bases, GPTQ/AWQ checkpoints |

The `max` and `eps` values are `torch.finfo` on the Spark [run on the Spark]: `E4M3 max 448.0, eps 0.125; E5M2 max 57344.0, eps 0.25`, and the demo's two rounding examples: `0.1 -> E4M3 0.1016, E5M2 0.0938`. Three significant bits leave 0.1 with a 1.6 % error in E4M3 and 6 % in E5M2; that is why fp8 is never used without a **scale**: each tensor (or block) is divided by a scale so its largest value lands near the format's maximum, the fp8 matmul is done, and the result is multiplied back. The demo does exactly that with per-tensor scales:

```python
f8 = torch.float8_e4m3fn
sa = a.abs().amax() / torch.finfo(f8).max              # fp32 scalar: largest |a| maps to 448
sb = b.abs().amax() / torch.finfo(f8).max
a8 = (a / sa).to(f8)                                   # (1024, 1024) fp8, row-major
b8 = (b / sb).to(f8).t().contiguous().t()              # (1024, 1024) fp8, column-major view (cuBLASLt wants this)
c8 = torch._scaled_mm(a8, b8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)   # (1024, 1024) = (a8 @ b8) * sa * sb
```
```
fp8 E4M3 _scaled_mm rel err 3.74e-02   (finfo: max 448.0, eps 0.125)
```
[run on the Spark]. The relative error against fp64 sits where the eps predicts, an order of magnitude above bf16's 2.9e-3; the speed is 2× bf16 (§28.8). Production fp8 training (Transformer Engine, §28.10) keeps weights in bf16/fp32, casts to E4M3 for the forward and backward matmuls with per-tensor scales updated from the history of maxima ("delayed scaling"), and uses E5M2 for gradients. It is a 301-level recipe; nothing in this tutorial needs it.

**NVFP4** [from docs]. NVIDIA's blog describes NVFP4 as "1 sign bit, 2 exponent bits, and 1 mantissa bit" per element (values "approximately −6 to 6"), "one shared FP8 scale per 16 value block" in E4M3, plus "one FP32 per tensor second-level scaling factor"; "NVIDIA Blackwell fifth-generation Tensor Core architecture implements NVFP4", and it "reduces the model memory footprint by approximately 3.5x relative to FP16, and approximately 1.8x compared to FP8" at "1% or less accuracy degradation" on their benchmarks ([NVFP4 blog](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)). It is the format behind the "1 PFLOP" and the "200B parameters" claims, and it is an *inference* format: the torch wheel has the storage dtype (`fp4 dtype in torch: True`, `float4_e2m1fn_x2`, two values per byte) but no plain matmul for it; the kernels live in TensorRT-LLM, vLLM and the NIM containers (Chapter 33).

---

## 28.10 The software stack, layer by layer

```
 your code          code/train_gpu.py, lab_gpt/, this chapter's scripts
 ------------------------------------------------------------------------------
 frameworks         PyTorch 2.14.1+cu130 (aarch64 wheel)        [Hugging Face transformers 5.18 on top]
                    torch.compile -> Triton 3.8 (writes its own GPU kernels, Chapter 31)
 ------------------------------------------------------------------------------
 CUDA libraries     cuBLAS/cuBLASLt 13.1  matmuls, _scaled_mm        -> F.linear, @, autocast
 (shipped INSIDE    cuDNN 9.24            convolutions, fused attention -> F.scaled_dot_product_attention, conv2d
  the torch wheel,  NCCL 2.30             collectives                   -> DDP/FSDP all-reduce (Chapter 22.9)
  pip "nvidia-*")   cuSPARSE/cuSPARSELt   sparse, 2:4 sparsity         -> torch.sparse
                    cuFFT, cuRAND, cuSOLVER, CUPTI (profiler, Chapter 32), NVRTC, nvJitLink
                    CUDA runtime 13.0 (libcudart.so.13)
 ------------------------------------------------------------------------------
 CUDA toolkit       /usr/local/cuda-13.0: nvcc 13.0.88, cuda-gdb, compute-sanitizer, headers, static libs
 (system, optional) used only to COMPILE kernels; PyTorch wheels never call it
 ------------------------------------------------------------------------------
 driver             nvidia-driver-595 (595.91.07): kernel module + libcuda.so;  "CUDA Version: 13.2"
                    = the newest CUDA this driver can run
 ------------------------------------------------------------------------------
 DGX OS 7.6         Ubuntu 24.04.5 LTS, kernel 7.0.0-1019-nvidia, Docker 29 + NVIDIA Container Toolkit
                    (Chapter 30), DGX Dashboard, NVIDIA Sync
 ------------------------------------------------------------------------------
 hardware           GB10: 20 Arm cores + 48-SM Blackwell GPU, 128 GB unified LPDDR5x
```

**DGX OS.** NVIDIA's description: "a customized Linux distribution that provides a stable, tested, and supported operating system foundation for running AI, machine learning, and analytics applications on DGX systems", "based on Ubuntu", with "pre-configured drivers and system settings for NVIDIA hardware" ([dgx-os.html](https://docs.nvidia.com/dgx/dgx-spark/dgx-os.html)) [from docs]. On this box [run on the Spark]: `/etc/os-release` → `Ubuntu 24.04.5 LTS (Noble Numbat)`; `uname -r` → `7.0.0-1019-nvidia` (a kernel NVIDIA builds and ships, newer than Ubuntu's own); `/etc/dgx-release` → `DGX_SWBUILD_VERSION="7.4.0"` with over-the-air updates recorded to `DGX_OTA_VERSION="7.5.0"` (April 2026) and `"7.6.0"` (September 2026). Updates: the update page names the DGX Dashboard as "the primary and recommended" method and gives the manual path `sudo apt update && sudo apt dist-upgrade && sudo fwupdmgr refresh && sudo fwupdmgr upgrade && sudo reboot`, and notes "The Ubuntu Pro OS license in DGX Spark includes 10-year OS support from Canonical" ([os-and-component-update.html](https://docs.nvidia.com/dgx/dgx-spark/os-and-component-update.html)) [from docs]. In other words the driver, kernel and CUDA packages arrive through `apt` from NVIDIA's repository like any other package; you do not download a driver from a website. (Coordinate system updates with the machine’s administrator.)

**The driver.** `nvidia-smi` [run on the Spark] prints `NVIDIA-SMI 595.91.07  Driver Version: 595.91.07  CUDA Version: 13.2`; `/proc/driver/nvidia/version` → `NVRM version: NVIDIA UNIX aarch64 Kernel Module 595.91.07`. The driver is the kernel module plus `libcuda.so`, the user-space library every CUDA program ultimately calls. Its "CUDA Version" is **the newest CUDA that this driver supports**, not something installed: the compatibility guide shows a driver reporting "CUDA Version: 13.0" while running an application built with a newer toolkit, and explains the rule, *minor version compatibility*: "Applications compiled with a CUDA Toolkit release from within a CUDA major release family can run, with limited feature-set, on systems having at least the minimum required driver version", which for CUDA 13.x on Linux is "≥ 580" ([minor-version-compatibility.html](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)) [from docs]. Two limits from the same page: code that ships only PTX (an intermediate form the driver compiles) "will not work on older drivers", and a program may hit `cudaErrorCallRequiresNewerDriver` if it uses a feature that spans toolkit and driver.

So the three CUDA numbers on this machine are consistent, not conflicting:

| number | where | meaning |
|---|---|---|
| **13.2** | `nvidia-smi` | the driver (595.91) can run any 13.x application up to 13.2 |
| **13.0** | `torch.version.cuda`, `libcudart.so.13` in the venv | the toolkit the torch wheel was *built with*; needs driver ≥ 580 ✓ |
| **13.0** | `/usr/local/cuda-13.0`, `nvcc V13.0.88`, `cuda-toolkit-13-0 13.0.3-1` | the system toolkit, for compiling your own kernels; PyTorch does not use it |

**When `nvcc` is on `PATH`.** It depends on the kind of shell (Chapter 27.2's measured table). In a one-shot `ssh spark 'which nvcc'`, in cron and in scripts started from them, `which nvcc` prints nothing; in an interactive `ssh spark` login or a tmux window it prints `/usr/local/cuda/bin/nvcc`, because DGX OS ships `/etc/profile.d/nv_paths.sh` (`export PATH=/usr/local/cuda/bin:/opt/bin/:$PATH`), which `/etc/profile` runs in every login shell [run on the Spark]. The full path always works: `/usr/local/cuda-13.0/bin/nvcc --version` → `Cuda compilation tools, release 13.0, V13.0.88` [run on the Spark]. The CUDA installation guide lists adding the toolkit to `PATH` as a post-installation action the user performs ("The `PATH` variable needs to include `export PATH=/usr/local/cuda-13.5/bin${PATH:+:${PATH}}`"; the version in the example follows the current release), and notes "The `/usr/local/cuda` symbolic link points to the location where the CUDA Toolkit was installed" ([installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html)) [from docs]. DGX OS does that step for login shells only (the `nv_paths.sh` above), and nothing in the default stack needs it elsewhere: the torch wheel carries compiled `sm_120` kernels (§28.3), `torch.compile` uses Triton, which bundles its own `ptxas`, and only building C++/CUDA extensions needs `nvcc`. Chapter 29.1 shows how to get it in the other shells when a build needs it. Note the guide's remark that "Starting with CUDA 13.4, the CUDA Toolkit and the NVIDIA driver are versioned and installed independently" [from docs]; the 595 driver and the 13.0 toolkit on this box are an example.

**The libraries, and who calls them.** `pip list` in the venv [run on the Spark] shows them as ordinary packages: `nvidia-cublas 13.1.1.3`, `nvidia-cudnn-cu13 9.24.0.43`, `nvidia-nccl-cu13 2.30.7`, `nvidia-cusparse 12.6.3.3`, `nvidia-cusparselt-cu13 0.8.1`, `nvidia-cuda-runtime 13.0.96`, `nvidia-cuda-cupti 13.0.85`, `nvidia-cuda-nvrtc 13.0.88`, `nvidia-cufft`, `nvidia-curand`, `nvidia-cusolver`, `nvidia-nvjitlink`, `nvidia-nvshmem-cu13`, `nvidia-nvtx`, `triton 3.8.0`; `ldd` on `libtorch_cuda.so` resolves `libcublas.so.13`, `libcublasLt.so.13`, `libcudnn.so.9`, `libnccl.so.2`, `libcusparse.so.12`, `libcudart.so.13` to files inside `.venv/lib/python3.12/site-packages/nvidia/`. This is why `torch.backends.cudnn.version()` prints `92400` (9.24.0) whether or not the system has cuDNN (it does not: `dpkg -l` lists no cudnn package). Which PyTorch operation goes where:

| you write | PyTorch calls | library |
|---|---|---|
| `x @ w`, `F.linear`, `nn.Linear`, autocast matmuls | `cublasGemmEx` / cuBLASLt matmul (TF32/bf16/fp16) | cuBLAS |
| `torch._scaled_mm` (fp8) | cuBLASLt with scales | cuBLASLt |
| `F.scaled_dot_product_attention` | FlashAttention / cuDNN fused attention / math fallback, chosen per shape and dtype | cuDNN or torch's own kernels |
| `conv2d`, `batch_norm` (Chapter 26's ViT patch embedding) | cuDNN | cuDNN |
| `dist.all_reduce`, DDP, FSDP (Chapter 22.9) | NCCL | NCCL |
| `torch.sparse`, 2:4 semi-structured sparsity | cuSPARSE / cuSPARSELt | cuSPARSE(Lt) |
| softmax, LayerNorm, RMSNorm, SwiGLU, AdamW, `.sum()` | torch's own CUDA kernels (ATen); fused ones from `torch.compile` via Triton | none of the above |
| `torch.profiler` (Chapter 32) | CUPTI | CUPTI |

Two names you will meet are **CUTLASS**, NVIDIA’s C++ template library for matmul and attention, and **Transformer Engine**, NVIDIA’s low-precision training library. TE was subsequently installed and measured in Chapter 31 §31.14. CUTLASS is a source/library dependency, not necessarily a standalone installed package.

**NVIDIA's higher-level stacks**, one line each, all expanded in Chapter 33: **NeMo** (training/fine-tuning framework over Megatron-Core: tensor/pipeline parallelism, fp8, data curation); **TensorRT-LLM** (compiles a model into fused, quantized inference kernels; NVFP4 lives here); **NIM** (a NVIDIA-built inference container per model with an OpenAI-style API; the DGX Spark [software page](https://docs.nvidia.com/dgx/dgx-spark/software.html) lists "Access NVIDIA NIM Containers" under NGC and "NIM Access and NVIDIA AI Enterprise Entitlement" [from docs]); **Triton Inference Server** (serves many models/frameworks behind one endpoint; unrelated to the Triton compiler); **NGC** (the registry of NVIDIA containers and models, Chapter 30); **Nsight Systems / Nsight Compute** (timeline and kernel profilers, Chapter 32; the software page lists Nsight as part of the stack [from docs]); **DGX Dashboard** ("Integrated JupyterLab", updates) and **NVIDIA Sync** (desktop pairing and the cluster assistant) [from docs]. Containers: Docker 29.6.2 and NVIDIA Container Toolkit 1.20.1 are installed (Chapter 30 covers how `--gpus all` injects the driver's libraries into a container and why the container must still bring a CUDA ≤ 13.2 runtime).

Chapter 29.2 distinguishes the installed driver, toolkit and runtime versions; Chapter 29.9 diagnoses failures at these layers.


---

## 28.11 Reading `nvidia-smi`, and watching a job

The default view, taken while the 10M training run was in progress [run on the Spark]:

```
Tue Oct  6 11:23:13 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 595.91.07              Driver Version: 595.91.07      CUDA Version: 13.2     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GB10                    On  |   0000000F:01:00.0 Off |                  N/A |
| N/A   55C    P0             39W /  N/A  | Not Supported          |     96%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A            2964      G   /usr/lib/xorg/Xorg                       34MiB |
|    0   N/A  N/A          144834      C   .venv/bin/python                       9465MiB |
+-----------------------------------------------------------------------------------------+
```

Field by field:

| field | here | meaning |
|---|---|---|
| `NVIDIA-SMI` / `Driver Version` | 595.91.07 | the tool and the kernel driver, always the same number |
| `CUDA Version` | 13.2 | newest CUDA this driver runs (§28.10); not what is installed |
| `GPU`, `Name` | 0, NVIDIA GB10 | index for `CUDA_VISIBLE_DEVICES`; there is one GPU |
| `Persistence-M` | On | the driver stays loaded between jobs, so the first CUDA call does not pay a multi-second init |
| `Bus-Id` | 0000000F:01:00.0 | PCI address (domain 0xF); matches `pci_domain_id=15` in torch's properties |
| `Disp.A` | Off | no display is driven *through this reporting path*; Xorg still appears as a `G` process |
| `Volatile Uncorr. ECC` | N/A | LPDDR5x here has no ECC reporting through NVML |
| `Fan` | N/A | the fan is the system's, not the GPU's |
| `Temp` | 55C | GPU die; 36 °C idle, 48–55 °C under load; "T.Limit" 61 °C in `-q` is the headroom to throttling |
| `Perf` | P0 | performance state; P0 = full clocks, P8 = idle (`check_gpu.py` saw `pstate P8` on the idle box) |
| `Pwr:Usage/Cap` | 39W / N/A | 5 W idle, ~40 W in a matmul loop; no separate GPU cap on an SoC (140 W is the whole chip [from docs]) |
| `Memory-Usage` | Not Supported | unified memory, §28.5; use `free -g` and torch's counters |
| `GPU-Util` | 96% | fraction of the last sample period in which *any* kernel was running. It is **not** "SMs busy": the 10M run showed 96 % at 39 W, the matmul loop 81 % at 41 W; the second did far more arithmetic |
| `Compute M.` | Default | several processes may share the GPU (here Xorg and python do) |
| `MIG M.` | N/A | multi-instance GPU partitioning, a data-centre feature |
| Processes | `G` Xorg 34 MiB, `C` python 9465 MiB | graphics and compute clients with their allocations: the only memory figure `nvidia-smi` gives here |

The 9,465 MiB of the training process is Chapter 22.3's prediction plus overhead: 5.8 GB of activations for batch 64 × 512, the model and optimizer state (0.15 GB), the caching allocator's reserve, and the CUDA context.

**`nvidia-smi -q`** is the long form; the useful sections on this machine are `Temperature`, `GPU Power Readings`, `Clocks`/`Max Clocks` (§28.6), `Product Architecture: Blackwell`, `Persistence Mode: Enabled`, `VBIOS Version`, `PCIe Link Width Max: 16x`. Everything about memory, fans and power limits is `N/A`.

**Sampling during a job: `nvidia-smi dmon`.** `-s pucm` selects power, utilisation, clocks and memory; `-d 1` samples every second; `-c 12` stops after twelve. Taken while `bench_matmul.py --sizes 8192 --reps 30` ran [run on the Spark]:

```
# gpu    pwr  gtemp  mtemp     sm    mem    enc    dec    jpg    ofa   mclk   pclk     fb   bar1   ccpm
# Idx      W      C      C      %      %      %      %      %      %    MHz    MHz     MB     MB     MB
    0     36     48      -     82      0      0      0      0      0      -   2554      -      -      0
    0     41     48      -     82      0      0      0      0      0      -   2554      -      -      0
    0     41     49      -     81      0      0      0      0      0      -   2554      -      -      0
    0     41     50      -     81      0      0      0      0      0      -   2554      -      -      0
    0     41     51      -     82      0      0      0      0      0      -   2554      -      -      0
```

(5 of the 12 rows.) `pclk` is the SM clock, 2554 MHz steady: the number §28.7's peak calculation used. `sm` is the same "kernel running" fraction as `GPU-Util`; the 18 % gap is the Python loop between matmuls (the timed loop has no Python between launches, but the bandwidth test and the allocations do). `mem`, `mclk`, `fb`, `bar1` are `0`/`-`: the memory counters are the unified-memory `N/A` again. `mtemp` is the memory temperature, also unreported.

**`nvtop`** is not installed (`which nvtop` is empty; `apt list --installed` shows `htop` only) [run on the Spark]; it would need `sudo apt install nvtop`, which is the author's call. `htop` shows the CPU side and the unified memory bar, which, on this machine, *is* the GPU memory bar.

**From inside PyTorch.** The counters you will use most, all exercised in §28.5:

```python
torch.cuda.memory_allocated()        # bytes in live tensors
torch.cuda.memory_reserved()         # bytes the caching allocator holds (>= allocated; returned by empty_cache())
torch.cuda.max_memory_allocated()    # high-water mark since the last reset_peak_memory_stats()
torch.cuda.mem_get_info()            # (free, total) as the driver sees it: a floor, §28.5
torch.cuda.memory_summary(abbreviated=True)
```

`reserved` minus `allocated` is the allocator's cache; an "out of memory" with large reserved-but-unallocated memory is fragmentation, and `torch.cuda.empty_cache()` or `PYTORCH_ALLOC_CONF=expandable_segments:True` is the first thing to try (Chapter 31.4). The older name `PYTORCH_CUDA_ALLOC_CONF` "is its alias and is provided only for backward compatibility" [from docs: [CUDA semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html)].

---

## 28.12 What you can and cannot do locally

Measured ceilings first, then the vendor's claims, then the honest list.

**Decode ceilings at 262 GB/s** (Chapter 22.11's formula, bytes of weights ÷ measured bandwidth, batch 1, KV cache ignored):

| model | bytes/param | weights | ceiling tokens/s | Chapter 22's figure at 273 |
|---|---|---|---|---|
| 7B bf16 | 2 | 14 GB | 18.7 | 19.5 |
| 7B int4 | 0.5 | 3.5 GB | 75 | 78 |
| 13B bf16 | 2 | 26 GB | 10.1 | 10.5 |
| 70B int4 | 0.5 | 35 GB | 7.5 | 7.8 |
| 200B NVFP4 | ≈0.56 | ≈112 GB | **2.3** | — |

**What fits, against 121.7 GiB.** Chapter 22.12's state-only table assumed 128 GB. The real pool is 130.7 GB decimal of which `mem_get_info` reported 98–110 GiB (105–118 GB) free with the desktop and other users' processes running; take **≈115 GB** as the budget on a quiet machine and **≈100 GB** on a busy one, and remember activations come on top:

| params | full FT bf16 + Adam (16 B) | LoRA (bf16 base, ≈2 B) | QLoRA (4-bit base, ≈0.56 B) |
|---|---|---|---|
| 1B | 16 GB ok | 2 GB ok | 0.6 GB ok |
| 7B | 112 GB: **does not fit in practice** (3 GB left for activations; and there is no "CPU" to offload to, §28.5) | 14 GB ok | 4 GB ok |
| 13B | 208 GB no | 26 GB ok | 7 GB ok |
| 70B | 1,120 GB no | 141 GB **no** | 39 GB ok (plus activations; needs a small batch and checkpointing) |
| 200B | no | no | ≈112 GB: inference only, barely, at 2.3 tokens/s |

**The vendor's claims** [from docs], from the product page: "inference with AI models up to 200 billion parameters", "Fine-tune AI models up to 70 billion parameters", and, for "2x 128 GB DGX Spark", "Up to 400B parameters". All three are consistent with the arithmetic above *if* you read them as: 200B at NVFP4 (112 GB, 2–3 tokens/s), 70B with QLoRA (39 GB of base), and two machines holding two halves of a 400B NVFP4 model over the 200 Gb/s link, where every decode step moves activations across the cable (the slowdown depends on activation payload, collective latency and compute overlap; the link/local-bandwidth ratio alone does not predict it). We did not run any of the three.

**What you can do here, with this tutorial.** Everything in Chapters 1–26 (the largest model trained in the tutorial is the 63M-parameter paper model, 1 GB of state); the 100M configuration with a measured backend-specific batch (Chapter 32 §32.8; the old 29-GB CPU-factor forecast is not a CUDA capacity measurement); DistilBERT and GPT-2 fine-tuning (Chapter 11); LoRA on 7B–13B models in bf16 (Chapter 17.10/11, 14–26 GB of base) at the compute rate of §28.8, which for a 7B LoRA step over 4K tokens is about 7B × 6 × 4096 ÷ 98e12 ≈ 1.7 s of matmul time at 100 % MFU, so a few seconds per step; QLoRA on 70B; int4/fp8 inference of 7B–70B at the rates in the first table; the WMT14 reproduction of Chapter 23 (no canonical Spark step time is established; measure a matched short rehearsal before planning a full run).

**What needs a cloud GPU.** Full fine-tuning of anything above ~3B (16 B/param); pre-training at Chinchilla scale beyond the 100M config (the 10M throughput cannot predict the 100M rate; measure that configuration first); serving at more than a handful of tokens per second for 70B-class models; anything that needs HBM-class bandwidth (long-context decode, large-batch serving); and multi-node training beyond two Sparks.

---

## 28.13 Troubleshooting

| symptom | cause | fix |
|---|---|---|
| `torch.cuda.is_available()` is `False` on the Spark | the venv has the CPU wheel (`torch 2.14.1+cpu`), or you are in the wrong venv | `~/file.transformer/.venv/bin/python -c "import torch; print(torch.__version__)"` must end in `+cu130`; reinstall from the `cu130` index (Chapter 22.1, Chapter 29) |
| `nvidia-smi` shows `Memory-Usage: Not Supported` | unified memory, integrated GPU | normal; read `free -g` and `torch.cuda.memory_allocated()` (§28.5) |
| `mem_get_info` says 90 GiB free but `free -g` says 110 available | `cudaMemGetInfo` ignores reclaimable page cache | normal; large allocations still succeed (§28.5) |
| `CUDA out of memory` while `free -g` shows memory | the caching allocator's reserve is fragmented, or another process holds it | `torch.cuda.empty_cache()`, `expandable_segments:True`, check `nvidia-smi`'s process list |
| `nvcc: command not found` | a non-login shell (`ssh spark 'cmd'`, cron, a script launched from one): only login shells get `/usr/local/cuda/bin` from `/etc/profile.d/nv_paths.sh` | call `/usr/local/cuda/bin/nvcc`, run the build under `bash -lc`, or `export PATH=/usr/local/cuda/bin:$PATH` in the build script (§28.10, Chapters 27.2 and 29.1) |
| `cudaErrorCallRequiresNewerDriver` or "CUDA driver version is insufficient" | a wheel/container built with a CUDA newer than the driver's 13.2 | use a ≤ 13.2 build, or the machine administrator updates the driver through DGX Dashboard/apt |
| fp32 training is 5× slower than bf16 | fp32 runs on CUDA cores (19 TFLOPS), bf16 on tensor cores (98) | `torch.set_float32_matmul_precision("high")` for TF32 (42), or autocast bf16 |
| `GPU-Util 96%` but `tok/s` is far below the §28.8 numbers | memory-bound kernels (unfused attention, elementwise ops), Python overhead | profile (Chapter 32); use `F.scaled_dot_product_attention` (Chapter 25), `torch.compile` (Chapter 22.8), bigger matrices |
| the first step of every run takes seconds | CUDA context creation, cuBLAS kernel selection, Triton compilation | time from the second step; keep Persistence-M on (it is) |
| another user's job is on the GPU | one GPU, shared | `nvidia-smi` process list; `flock ~/file.transformer/.gpu.lock` serialises jobs on this box (Chapter 27) |
| `torch._scaled_mm` raises about layouts | fp8 matmul wants the second operand column-major | `b.t().contiguous().t()` (§28.9) |
| `bench_matmul.py` gives 84 TFLOPS at 4096³ but 98 at 8192³ | kernel-choice dip at that shape, reproducible here | report the best large size; investigate with the profiler if it matters to you |

---

## 28.14 Run it

On the Spark (all GPU work under the lock, as this tutorial's rules require; Chapter 27):

```bash
cd ~/file.transformer
flock .gpu.lock .venv/bin/python code/nvidia/check_gpu.py
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv          # anyone else on the GPU?
flock .gpu.lock .venv/bin/python code/nvidia/bench_matmul.py                       # ~4 s when the GPU is idle
nvidia-smi -q -d POWER,TEMPERATURE,CLOCK
# dmon needs a job that lasts longer than its 12 samples: in terminal 1
flock .gpu.lock .venv/bin/python code/nvidia/bench_matmul.py --sizes 8192 --reps 30
nvidia-smi dmon -s pucm -d 1 -c 12                                                  # terminal 2, while terminal 1 runs
```

The default benchmark took about 4 s of wall time on an idle GPU in walkthrough 3's re-run [run on the Spark], too short for twelve one-second `dmon` samples, hence the longer §28.11 recipe. Expect bf16 at 8192³ in roughly 85–98 TFLOPS and SM clocks of 2.2–2.56 GHz during a short benchmark (§28.8; under sustained load the clock settles lower, near 1.9 GHz in Chapter 28b.12); a lower result with a process listed by the first command means the GPU was shared.

Here (CPU; the scripts fall back and the tests pin the CPU):

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nvidia/check_gpu.py
OMP_NUM_THREADS=4 .venv/bin/python code/nvidia/bench_matmul.py --device cpu --sizes 512 1024 --reps 3 --bandwidth-gb 0.25
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/nvidia/test_nvidia_scripts.py -q
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

```
7 passed in 2.21s
```

On this x86 CPU [run here] `bench_matmul.py` reported bf16 1.64–1.71 TFLOPS, fp32 0.39–0.41, fp8 0.19–0.26 (a software path, not tensor cores), fp16 0.00 (76 ms for 512³: no fast fp16 kernel on this CPU), and 36 GB/s copy / 50 GB/s sum: a useful reminder that the Spark's "slow" 262 GB/s is five times a workstation CPU's. The tests check that both scripts import and run without CUDA, that `check_gpu.main()` returns 0 and prints the no-CUDA message, that the matmul table has no TF32 row on CPU and positive TFLOPS, the $2n^3/t$ formula, the bandwidth function, and both command-line entry points.

---

### 🔬 Do: an experiment, end to end

**Research move: a replication with a stated threshold.** §28.8 reports a "4096³ dip" from two runs. A replication repeats the measurement under the same protocol and states in advance what result would fail to reproduce it.

**Question and hypothesis.** Is the achievable bf16 rate a property of the GPU or of the GPU and the shape? Hypotheses: (H1) bf16's median throughput exceeds the fp32 baseline at both 2048³ and 4096³; (H2) the 4096³ bf16 dip is real: its median stays below 90 % of the canonical 98 TFLOPS, i.e. below 88.2 TFLOPS.

**Design.** The driver reuses `code/nvidia/bench_matmul.py::bench_one`: square matrices of side 2048 and 4096, fp32 at highest precision versus bf16, seed 0 before every case. Each run has three timing trials per case, each averaging ten synchronized calls after three warm-up calls; the middle trial reverses the case order to expose a simple order effect. You run the driver **three times** (each run its own lock window, so the GPU cools and other users' jobs may come and go between them). **Metric:** median TFLOPS $=2n^3/(t\cdot10^{12})$ with $t$ in seconds. **Variance source:** the min–max of the three trials inside each run and the spread of the medians across your three runs. **Reference:** the author's driver run (`runs/research/reference/ch28/raw.txt`, below), §28.8's 83.6 at 4096³, and the canonical 98 TFLOPS at 8192³.

Check `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv` and `uptime`; wait if the GPU is already in use. Then, from the repository root on the Spark (about 10 s of GPU time per run):

```bash
for r in 1 2 3; do
  flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
    .venv/bin/python code/research/experiments/ch28_gemm_shapes.py --device cuda --out work/chapters/ch28/repeat0$r
done
grep -H " bf16 \| fp32 " work/chapters/ch28/repeat0*/raw.txt
```

Each run writes `raw.txt` and `results.json` (every trial) into its own `repeatNN/`; the driver refuses every output path under `runs/`. CPU practice: `--smoke --out work/chapters/ch28/practice` exercises the code path on tiny shapes; it says nothing about Spark throughput.

| Run | 2048 fp32 | 2048 bf16 | 4096 fp32 | 4096 bf16 | bf16 ÷ fp32 at 4096 |
|---|---|---|---|---|---|
| repeat01–03 (median TFLOPS, trial range) | ___ | ___ | ___ | ___ | ___ |
| median of the three runs (range) | ___ | ___ | ___ | ___ | ___ |

[run on the Spark] Author reference (`runs/research/reference/ch28/raw.txt`, one run); it does not replace §28.8's archived measurement:

```text
device=cuda torch=2.14.1+cu130 trials=3 reps=10
n dtype median_ms min_ms max_ms median_TFLOPS
2048 fp32 1.031 0.997 2.430 16.67
2048 bf16 0.184 0.172 0.276 93.17
4096 fp32 7.374 7.112 7.671 18.64
4096 bf16 1.614 1.614 1.623 85.13
```

Check one row by hand: $2\cdot4096^3/(1.614\cdot10^{-3})/10^{12}=85.15$, matching the printed 85.13 to rounding (the driver takes the median of per-trial TFLOPS, not TFLOPS of the median time). Why can throughput fall at a larger size? Keep the 2048 fp32 trial range (0.997–2.430 ms in the reference) in your table: one slow trial is exactly what a single number hides.

**What would change your mind.** H1 fails if any of your runs shows bf16 no faster than fp32 at a shape. H2 fails if your 4096³ bf16 median is at or above 88.2 TFLOPS in all three runs: then the dip did not replicate on your machine, and the honest report is "not reproduced", with your clocks and load recorded beside it. **What this does not show:** which kernel cuBLAS selected (that needs the profiler, Chapter 32), numerical accuracy (§28.8's precision demo), or training speed (the 10M run in §28.8 reached 4.5 TFLOPS, a few percent of these numbers).

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** An author-only path adapter redirects the unchanged driver into the reference tree; the reader command above is unchanged. Measured output from the new reference folder (local/historical artifact omitted); 0.0813 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
28-trial1 (exit 0):
device=cuda torch=2.14.1+cu130 trials=3 reps=10
n dtype median_ms min_ms max_ms median_TFLOPS
2048 fp32 1.135 1.007 2.375 15.13
2048 bf16 0.187 0.173 0.190 91.65
4096 fp32 7.455 7.112 7.705 18.44
4096 bf16 1.615 1.610 1.625 85.13
28-trial2 (exit 0):
device=cuda torch=2.14.1+cu130 trials=3 reps=10
n dtype median_ms min_ms max_ms median_TFLOPS
2048 fp32 1.031 1.004 1.033 16.66
2048 bf16 0.187 0.171 0.189 91.75
4096 fp32 7.674 7.121 7.741 17.91
4096 bf16 1.613 1.603 1.621 85.21
28-trial3 (exit 0):
device=cuda torch=2.14.1+cu130 trials=3 reps=10
n dtype median_ms min_ms max_ms median_TFLOPS
2048 fp32 1.039 1.002 1.039 16.53
2048 bf16 0.190 0.175 0.190 90.45
4096 fp32 7.690 7.114 7.743 17.87
4096 bf16 1.596 1.583 1.612 86.12
```

### 🛠 Build: the artefact

Your artefact is the **measurement table** `work/chapters/ch28/results.md`: one row per run (`repeat01`, `repeat02`, `repeat03`) with the four median TFLOPS and trial ranges, a summary row (median and range across runs), the bf16 ÷ fp32 ratio, a reference column (author's driver run, §28.8's 83.6 and the canonical 98), and a one-line verdict on H2 (replicated or not, with the threshold). Add a plot that shows every trial as a point, not only bars, and record `nvidia-smi --query-gpu=clocks.sm --format=csv` from right after a run. Compare with `runs/research/reference/ch28/` (local/historical artifact omitted); do not copy it.

**Done when** this prints `ch28 done` (it fails on a fresh clone; the run directories and table exist only after your work):

```bash
test -f work/chapters/ch28/repeat03/results.json && grep -q "repeat03" work/chapters/ch28/results.md \
  && grep -qi "88.2" work/chapters/ch28/results.md \
  && grep -Eq "^Prediction score: (hit|near|miss)" work/chapters/ch28/log.md && echo "ch28 done"
```

Also check by eye: your caption says these are matrix-multiply rates, not training rates.

### 🗣 Speak: explain it out loud

Record two minutes from this skeleton, with your numbers:

- **Claim:** “On this Spark, bf16 matrix throughput is ___ at 2048³ and ___ at 4096³: achievable throughput depends on shape.”
- **Why:** “bf16 runs on the tensor cores while highest-precision fp32 runs on the CUDA cores; at some shapes the tiles ___.”
- **Evidence:** “Three runs of three trials each; the 4096³ medians ranged ___–___, against a 88.2 threshold.”
- **Caveat:** “Timing alone does not identify the kernel, and none of this is a training speed.”

**Whiteboard task:** from memory, derive why an $n\times n$ by $n\times n$ multiply costs $2n^3$ operations, convert 1.614 ms at $n=4096$ into TFLOPS, and mark allocation, warm-up and synchronization on a timeline of one trial.

**150-word abstract:** write your own from your table. Model (measured reference, one run):

We measured matrix multiplication throughput on the DGX Spark using the chapter's synchronized benchmark under PyTorch 2.14.1+cu130. Square matrices with sides 2048 and 4096 were evaluated in fp32 and bf16 across three timing trials per case. Each trial averaged ten multiplications after warmup. Median throughput was 16.67 and 18.64 TFLOPS for fp32, compared with 93.17 and 85.13 TFLOPS for bf16 at the respective shapes. Thus bf16 exceeded the fp32 baseline in both tested cases, but throughput did not increase monotonically with matrix size. The 2048 fp32 trial means ranged from 0.997 to 2.430 milliseconds, indicating variation that a single summary would hide. Alternating case order reduced an ordering confound without controlling clocks or concurrent host activity. These measurements characterize this multiplication workload, not numerical accuracy or complete training efficiency. A matched training experiment must additionally measure convergence and time spent outside matrix multiplication before choosing precision for a research run.

**The senior researcher's follow-up question:** “Your 4096³ number is below your 2048³ number. Before you call that a property of the shape, what have you ruled out?” *A good answer lists what the design controls (warm-up, order reversal, three separate runs) and what it does not (SM clock and temperature, other processes on the GPU, the kernel cuBLAS picked), names the evidence for each (`nvidia-smi` clocks, `--query-compute-apps`, a profiler trace from Chapter 32), and says which one it would check first and why.* Two more: “Why not claim a training speedup?” *The timer omits data, backward, optimizer and accuracy.* “What does the fastest case tell us about tensor cores?” *It is consistent with a faster arithmetic path; naming the kernel needs a profiler.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch28/log.md` with [the log template](../code/research/research_log_template.md): date with timezone; question; your two predicted numbers from the 🧠 block; setup (the loop above, the `bench_matmul.py` hash from `results.json`, three runs, the SM clock you saw, other GPU users if any); result (link the three `raw.txt` files and `results.md`); interpretation; surprise; prediction score; decision; next.

**Score the prediction** on its own line: `Prediction score: hit — ...`, `near — ...` or `miss — ...`. Criterion: **hit** if your predicted 4096³ bf16 number is within 10 % of your measured median *and* on the correct side of 88.2; **near** if only one of those holds; **miss** if neither. One sentence of reason; do not edit the prediction.

Next-step candidate: one locked profiler trace of the 4096³ bf16 multiply (Chapter 32 §32.7) to name the kernel, capped at a two-minute run; stop if the trace shows the same kernel as 8192³, because then the dip is not kernel selection. Revisit the whiteboard weekly (`code/research/anki_export.py`); re-score the five skills monthly with `code/research/skills_matrix.md`.

Open questions:

- Which kernel runs at 4096³, and why is it slower? [Chapter 32](32_profiling_and_optimization.md) has the profiler.
- Which shape should a Spark-versus-H100 ratio use, given that the ratio changes with shape? [Chapter 34 §34.4](34_brev_cloud_gpus.md) (portable overview).
- What numerical checks should precede adopting bf16 for training? [Chapter 40](40_numerics_and_mixed_precision.md).

**Submit for critique:** render the fixed prompt with your files and paste it with [rubric.md](../code/research/rubric.md) into Claude or Codex, following [MENTOR.md](../MENTOR.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch28/log.md ABSTRACT=work/chapters/ch28/abstract.md \
  RESULTS=work/chapters/ch28/results.md RAW=work/chapters/ch28/repeat01/raw.txt \
  > work/chapters/ch28/critique_prompt.txt
```

Keep the critique (model and date) in the log, then three lines: agree; disagree, with evidence; next step.

## ✅ Check yourself

1. `free -g` prints 121, the spec sheet says 128 GB, and torch prints `total_memory=124608MB`. Reconcile them. *(All binary units. 128 GiB of chips; the kernel reserves 6.3 GiB before user space, leaving 130,661,138,432 bytes = 121.69 GiB, which `free -g` rounds down to 121 and torch prints as 124,608 MiB (its "MB" is MiB). `MemTotal` and `total_memory` are the same bytes: there is one memory.)*
2. The spec says "1 PFLOP"; what dense bf16 rate does that imply, and what did we measure? *(FP4-with-sparsity ÷ 2 (sparsity) ÷ 2 (FP8) ÷ 2 (bf16) = 125 TFLOPS; equivalently 48 SMs × 1024 FLOP/clock × 2.554 GHz = 125.5. Measured 97.7 TFLOPS at 8192³, 78 %.)*
3. Why does `nvidia-smi` print "Not Supported" for memory on this machine, and where do you look instead? *(Integrated GPU with no framebuffer of its own, documented on the known-issues page; use `free -g` for the pool, the per-process column of `nvidia-smi`, and `torch.cuda.memory_allocated()` / `mem_get_info()` in your process, remembering `mem_get_info` ignores reclaimable page cache.)*
4. `nvidia-smi` says CUDA 13.2, torch says 13.0, `/usr/local/cuda-13.0` exists. Which one does a PyTorch program use, and could a `cu134` wheel run here? *(The wheel's bundled 13.0 runtime and libraries; the system toolkit is only for compiling. A 13.4 wheel is in the same major family and needs driver ≥ 580, so by minor-version compatibility it runs, unless it uses a feature that needs a newer driver or ships PTX only.)*
5. What is TF32, how do you turn it on, and what did it cost in accuracy here? *(Tensor-core fp32: 10-bit mantissa inputs, fp32 accumulate; `torch.set_float32_matmul_precision("high")`; 19 → 42 TFLOPS; relative error 2.9e-4 instead of 3.3e-7 on a 1024² matmul, still ten times better than bf16's 2.9e-3.)*
6. The 10M training run showed 96 % GPU utilisation but 4.5 TFLOPS. Is the GPU the bottleneck? *(No. "Utilisation" means a kernel was running 96 % of the time; the Chapter 32 kernel profile identifies memory-bound work; 39 W versus 41 W alone does not establish the bottleneck (materialised attention scores, elementwise ops). Fix the kernels (fused attention, `torch.compile`), not the hardware.)*
7. A 7B model with full bf16 Adam training needs 112 GB. Chapter 22 called it "fits on paper"; does ZeRO-Offload rescue it on the Spark? *(No: offload moves optimizer state to CPU memory, which here is the same 121.7 GiB pool. With ~115 GB usable there are 3 GB left for activations. Use LoRA (14 GB) or QLoRA.)*
8. What single-stream rate can a 70B int4 model reach here, and what does the "2× Spark → 400B" claim imply for speed? *(35 GB per token ÷ 262 GB/s = 7.5 tokens/s at best. Two Sparks hold the weights of a 400B NVFP4 model (≈224 GB) but each token's activations cross a 200 Gb/s = 25 GB/s link, a tenth of local bandwidth, so the pair runs at a small fraction of a single box's already low rate.)*

## Sources

Every page below was opened on 2026-12-08 and compared with the sentence that cites it. Measurements labelled [run on the Spark] have no outside source; their receipts are under `runs/`.

**Primary sources**

1. NVIDIA, *DGX Spark User Guide: Hardware Overview*. <https://docs.nvidia.com/dgx/dgx-spark/hardware.html> (accessed 2026-12-08). CPU, GPU, 6,144 CUDA cores, 128 GB LPDDR5x at 273 GB/s, storage, ports, 240 W supply, 140 W SoC TDP, "up to 1 PFLOP (petaFLOP) at FP4 precision with sparsity". Used in §28.1, §28.3, §28.4, §28.6, §28.7.
2. NVIDIA, *DGX Spark User Guide: Known Issues*. <https://docs.nvidia.com/dgx/dgx-spark/known-issues.html> (accessed 2026-12-08). `nvidia-smi` "Memory-Usage: Not Supported" on iGPU platforms; `cudaMemGetInfo` and memory reclaimable from swap. Used in §28.5, §28.11, §28.13.
3. NVIDIA, *DGX Spark User Guide: ConnectX-7 Networking*. <https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html> (accessed 2026-12-08). Two QSFP ports, approved cables, 200 Gb/s per port, two PCIe addresses per port, RoCE, NVIDIA Sync Cluster Assistant. Used in §28.6.
4. NVIDIA, *DGX Spark User Guide: DGX OS*, *Software* and *DGX Dashboard*. <https://docs.nvidia.com/dgx/dgx-spark/dgx-os.html>, <https://docs.nvidia.com/dgx/dgx-spark/software.html>, <https://docs.nvidia.com/dgx/dgx-spark/dgx-dashboard.html> (accessed 2026-12-08). The DGX OS description, the software list (NIM through NGC, Nsight, Dashboard with integrated JupyterLab, NVIDIA Sync). Used in §28.10.
5. NVIDIA, *DGX Spark User Guide: OS and Component Update Guide*. <https://docs.nvidia.com/dgx/dgx-spark/os-and-component-update.html> (accessed 2026-12-08). Dashboard as "the primary and recommended way", the manual `apt` and `fwupdmgr` commands, 10-year Ubuntu Pro support. Used in §28.10.
6. NVIDIA, DGX Spark product page. <https://www.nvidia.com/en-us/products/workstations/dgx-spark/> (accessed 2026-12-08). The 200B inference, 70B fine-tune and 2× Spark 400B claims; "ConnectX-7 NIC @ 200 Gbps". Used in §28.6, §28.12.
7. NVIDIA, press release "NVIDIA Puts Grace Blackwell on Every Desk and at Every AI Developer's Fingertips", 6 January 2025 (Project DIGITS). <https://nvidianews.nvidia.com/news/nvidia-puts-grace-blackwell-on-every-desk-and-at-every-ai-developers-fingertips> (accessed 2026-12-08). NVLink-C2C, the 405-billion-parameter pair. Used in §28.1, §28.6.
8. NVIDIA, *NVIDIA RTX Blackwell GPU Architecture* (whitepaper). <https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf> (accessed 2026-12-08; text extracted with `pdftotext`). "SM Architecture" (p. 10): 128 CUDA cores and four tensor cores per SM. Memory bandwidth (p. 13). Appendix A (p. 46–47): SM counts, boost clocks and the peak tensor rates per precision for the RTX 3090, 4090 and 5090. Used in §28.3, §28.7.
9. NVIDIA, *CUDA Programming Guide: Compute Capabilities*. <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html> (accessed 2026-12-08). Per-SM limits for 12.x (100 KB shared memory, 64 K registers); 12.0 and 12.1 share one feature set. Used in §28.3.
10. NVIDIA, *CUDA GPU Compute Capability*. <https://developer.nvidia.com/cuda/gpus> (accessed 2026-12-08). GB10 (DGX Spark) 12.1, RTX 50 series 12.0, B200 10.0, H100 9.0. Used in §28.3.
11. NVIDIA, *CUDA Compatibility: Minor Version Compatibility*. <https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html> (accessed 2026-12-08). CUDA 13.x needs driver ≥ 580; PTX-only code; `cudaErrorCallRequiresNewerDriver`. Used in §28.10, §28.13.
12. NVIDIA, *CUDA Installation Guide for Linux*. <https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html> (accessed 2026-12-08). The `PATH` post-install step, the `/usr/local/cuda` link, toolkit and driver versioned independently from 13.4. Used in §28.10.
13. NVIDIA Developer Blog, "Introducing NVFP4 for Efficient and Accurate Low-Precision Inference". <https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/> (accessed 2026-12-08). The NVFP4 layout, scales and footprint figures. Used in §28.9.
14. NVIDIA, product pages for the [H100](https://www.nvidia.com/en-us/data-center/h100/), [DGX B200](https://www.nvidia.com/en-us/data-center/dgx-b200/), [RTX 4090](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/) and [RTX 5090](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/) (accessed 2026-12-08). The comparison table in §28.7.
15. PyTorch, *CUDA semantics* and *torch.set_float32_matmul_precision*. <https://docs.pytorch.org/docs/2.15/notes/cuda.html>, <https://docs.pytorch.org/docs/2.15/generated/torch.set_float32_matmul_precision.html> (accessed 2026-12-08). TF32 defaults, `"highest"` as the default precision, `PYTORCH_ALLOC_CONF` and `expandable_segments`. Used in §28.8, §28.11.
16. Micikevicius et al., "Mixed Precision Training", arXiv:1710.03740 ([explainer](../paper/explainers/micikevicius_mixed_precision_1710.03740.md)). Used in the 🧠 block.

**Secondary sources to expand with**

- Hennessy and Patterson, *Computer Architecture: A Quantitative Approach*: memory hierarchy, bandwidth and data-level parallelism.
- Kirk and Hwu, *Programming Massively Parallel Processors*: SMs, warps and CUDA kernels.
- Stanford CS149 (Parallel Computing) lecture notes: throughput, bandwidth-bound workloads.
- Sze et al., *Efficient Processing of Deep Neural Networks*: number formats and accelerator arithmetic.
- NVIDIA, *nvidia-smi* manual (`nvidia-smi -h`, `man nvidia-smi` on the Spark): every field in §28.11.

**Unverified claims**

- The split of the 6.3 GiB the firmware and kernel reserve (§28.4): no published breakdown found.
- The ConnectX-7 appearing in `lspci` only when a link is configured (§28.6).
- The cause of the 4096³ bf16 dip (§28.8).
- The CUDA Programming Guide's value of 1536 resident threads per SM for 12.x: the fetched table could not be read column by column; the machine reports 1536 (§28.3).
- The Transformer Engine fp8 recipe summary (§28.9) and the one-line descriptions of NeMo, TensorRT-LLM and Triton Inference Server (§28.10) were not checked against their documentation in this pass.
- The meaning of "T.Limit" in `nvidia-smi -q` (§28.6).

Previous: [Chapter 27b: Networking for ML engineers: Linux networking, file transfer, port forwarding, Docker and Compose ←](27b_networking_for_ml.md)

Next: [Chapter 28b: The working development environment: configuring the DGX Spark from first boot →](28b_spark_workstation_setup.md)
