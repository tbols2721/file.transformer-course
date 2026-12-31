# GPU optimization checklist (Chapter 32)

Work top to bottom. Each line says what to measure first, what to try, and the measurement that tells you whether it worked. All times below were measured on the DGX Spark with the Chapter 19 GPT (`runs/ch32/`); your numbers will differ, the order will not.

## 0. Before touching anything: measure three numbers

| number | how | what it tells you |
|---|---|---|
| ms/step and tok/s at two batch sizes (B and 2B) | `bench_optimizations.py sweep --batches B,2B` (or `train_gpu.py`, skip the first logged line) | tok/s roughly doubles → **overhead-bound** (go to §3); tok/s flat → **GPU-bound** (go to §1–2) |
| MFU = achieved TFLOPS / bf16 matmul peak | `train_gpu.py --bench-matmul` once; `TFLOPS achieved` from `train_gpu.py` | < 10 %: something other than matmuls fills the GPU; 30–50 %: you are done |
| GPU busy % and kernels per step | `profile_train.py` then `trace_stats.py <trace>` | busy < 70 % with thousands of 5 µs kernels → overhead; busy ≈ 100 % → look at which kernels |

Then read the kernel-category line of `trace_stats.py`: if `gemm` is under half of the kernel time you are **memory-bound on element-wise work**, and that is where the fixes in §1 pay.

## 1. GPU-bound: cut bytes, not FLOPs (10M model, B=64, T=512, measured)

| try | expect | measurement that proves it | result here |
|---|---|---|---|
| bf16 autocast instead of fp32 | 1.3–2× | tok/s; `aten::mm` kernels change name to `*bf16*`/`nvjet` | 675 → 511 ms/step (1.32×) |
| `F.scaled_dot_product_attention` instead of hand-written scores/softmax | 1.5–2× at T ≥ 512, and 2–3× less activation memory | the `softmax_warp_*` and `masked_fill` kernels disappear; `max_memory_allocated` per token drops | 511 → 287 ms (1.78×); 1,493 → 523 KB/token on the 100M model |
| `torch.compile(model)` | 1.5–3× more (fuses RMSNorm, RoPE, SwiGLU, casts) | kernel count per step falls (1,255 → a few hundred); `copy/cast` category shrinks | 287 → 104 ms (2.76×); 14 s compile |
| `mode="max-autotune"` | 0–15 % on top, minutes of autotuning | compare steady-state ms/step; on the Spark inductor prints `Not enough SMs to use max_autotune_gemm mode` (48 SMs) | see chapter |
| fused / foreach AdamW | only matters when the optimizer is a visible slice of the step (big model, tiny batch) | `5_optimizer` phase in `profile_train.py`; `optimizer` benchmark | 10M: 3.5 ms of a 511 ms step, invisible |
| activation checkpointing (Chapter 22.6) | memory ÷ 5–15 at +33 % compute | `max_memory_allocated` | not needed below batch 128 with SDPA |

## 2. Memory

| check | how | fix |
|---|---|---|
| peak per step vs batch | `memory_snapshot.py --sweep` | linear in B·T; the slope is your KB/token |
| what stays allocated *after* a step | `torch.cuda.memory_allocated()` after `opt.step()` should be ≈ 16 B/param | anything else is a tensor you kept (Chapter 19's `self.attn_weights`: 38.6 GB on the 100M model at batch 64) |
| which lines allocate | `memory_snapshot.py` → `.pickle` → https://pytorch.org/memory_viz | saw-tooth = activations; flat floors = weights/grads/Adam |
| OOM | `torch.OutOfMemoryError` names the failed size and the free bytes | halve `--batch`, double `--accum`; SDPA; checkpointing; bf16 |

## 3. Overhead-bound: fewer and cheaper launches (1.1M model, B=32, T=128, measured)

| try | expect | measurement | result here |
|---|---|---|---|
| bigger batch | free throughput until the GPU is busy | tok/s vs batch sweep; stop where ms/step starts growing linearly | 8 → 32: same 11 ms/step, 3.9× tok/s |
| remove per-step `.item()` / `print(loss)` | 5–15 % | ms/step with logging every 50 steps | 11.23 → 9.82 ms (1.14×) |
| `torch.compile(model)` | fewer kernels | kernel count in the trace | 12.2 → 6.6 ms (1.84×) |
| `torch.compile(model, mode="reduce-overhead")` (CUDA graphs) | removes launch gaps | gaps in the trace vanish; `cudaGraphLaunch` replaces thousands of `cudaLaunchKernel` | 4.84 ms (2.52×) |
| hand-captured `torch.cuda.CUDAGraph` of the whole step | same gaps removed, kernels unchanged | | 9.26 ms (1.32×): static shapes, `capturable=True` AdamW, tensor lr |
| gradient accumulation | does **not** help throughput; use it only for the effective batch (Chapter 22.7) | | |

## 4. Data loading

| check | how | verdict here |
|---|---|---|
| time of `get_batch` + `.to(device)` alone | time it outside the step | 0.44 ms of a 508 ms step: nothing to gain |
| if it is visible | `pin_memory()` + `non_blocking=True`, prefetch on a side stream, or keep the token tensor on the device and gather there | all three within 0.2 % here |
| real datasets (tokenize on the fly, images) | `DataLoader(num_workers=…, pin_memory=True, persistent_workers=True)` | profile with `record_function("data")` |

## 5. Inference

| check | measurement | result here |
|---|---|---|
| is decode launch-bound? | ms per decode step flat as batch grows | 10M: 1.84 ms/token from batch 1 to 64 |
| KV cache | tok/s with vs without `use_cache` | 1.05–1.09× for the lab models on the GPU (launch-bound), 2.8× on the CPU |
| batching | tok/s (all sequences) vs batch | 10M: 545 → 60,435 tok/s at batch 1,024 |
| bandwidth ceiling | bytes read per step ÷ ms vs 273 GB/s | 7B-shape: 184 GB/s (67 %) at batch 1, 14 tok/s |
| `torch.compile` for decode | tok/s at batch 1; `unique graphs` count stays small | 548 → 1,615 tok/s (2.95×) |
| beyond that | Chapter 33: vLLM / TensorRT-LLM (paged KV cache, continuous batching, CUDA graphs built in) | |

## 6. Tools, in the order to reach for them

1. `time.perf_counter()` around `torch.cuda.synchronize()` — always first.
2. `torch.profiler` (`profile_train.py`) — table, trace, `with_stack=True` once.
3. `nsys profile --stats=true` — when you need the whole process (several streams, data workers, NCCL) or NVTX ranges.
4. `ncu` — one kernel at a time, needs `NVreg_RestrictProfilingToAdminUsers=0` (admin) on the Spark.
5. `torch.cuda.memory._record_memory_history` + memory_viz — for memory.
