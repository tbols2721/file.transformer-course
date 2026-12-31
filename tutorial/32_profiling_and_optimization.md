# Chapter 32: Profiling and optimizing training and inference on the GPU

> **Level:** 301–401. Assumes Chapters 19 (the lab GPT and its training loop), 22 (memory and FLOP arithmetic, MFU, `torch.compile`, the Spark plan) and 31 (kernels, streams, launches); Chapter 28 for the matmul peak.
> **Goal:** Find where a training or inference loop spends its time and memory on the GPU, using `torch.profiler`, Nsight Systems / Nsight Compute and PyTorch's memory tools, and apply the standard fixes in the right order: bigger batches, mixed precision, fused attention and `torch.compile`, data-loading overlap, removing sync points, CUDA graphs, and the KV cache and batching for inference. Every number in this chapter was measured on the DGX Spark.
> **Code:** `code/nvidia/profile_train.py` (torch.profiler around the Chapter 19 step), `code/nvidia/memory_snapshot.py` (memory history + batch sweeps), `code/nvidia/bench_optimizations.py` (every training fix, measured), `code/nvidia/bench_inference.py` (generate: cache, batch, compile), `code/nvidia/trace_stats.py` (reads a Chrome trace), `code/nvidia/oom_probe.py`, `code/nvidia/make_figures_ch32.py`, `code/nvidia/optimize_checklist.md`, tests in `code/nvidia/test_profiling.py`. All shared pieces (the three model presets, one `train_step`, the SDPA attention) are in `code/nvidia/ch32_common.py`. The raw outputs from the Spark are kept in `code/nvidia/runs_ch32/`. · notebook: [notebooks/nb32_profiling_and_optimization.ipynb](../notebooks/nb32_profiling_and_optimization.ipynb)

---

Chapter 22 did the arithmetic: how many bytes and FLOPs a step needs. This chapter measures what the GPU actually does with them, and the two numbers rarely agree. The honest summary of what we found on the Spark: the Chapter 19 model as written reaches **5.5 % utilization versus this run’s 82.87-TFLOPS 4096³ reference** on the 10M configuration, because four fifths of its GPU time goes to element-wise kernels, dtype casts and an fp32 softmax that each read and write every activation once, and the Spark's 273 GB/s memory bus, not this run’s 83-TFLOPS matmul reference (canonical large-GEMM figure: 98, Chapter 28 §28.8), sets the pace. Three changes that do not touch the mathematics (fused attention, `torch.compile`, bf16) take the same step from 675 ms to 104 ms, 27 % MFU. Finding that out, not guessing it, is the skill this chapter teaches.

Everything marked **[run on the Spark]** was executed on `example-gpu-host` on 2026-10-06, one GPU job at a time behind `flock`, and the exact output is pasted. Other agents were using the machine; the few runs we repeated agreed to 1–5 % on the GPU-bound 10M model but only to about 15 % on the launch-bound 1.1M one (its batch-32 step measured 10.97, 12.66 and 12.22 ms in three runs), so read differences below 10 % (10M) or 15 % (1.1M) as noise.

---

### 🧠 Think: the question behind this chapter

Does the attention implementation change the cost of a complete training step while retaining its intended computation? Dao and colleagues' [FlashAttention work](../paper/explainers/dao_flashattention_2205.14135.md) challenged the assumption that writing the attention matrix is unavoidable. Here, “the GPU is busy” is insufficient evidence that matmul throughput is the limit. Predict a step-level outcome, where the unchanged optimizer and feed-forward work dilute any attention-only gain. The introduction above reports what three changes together did to a large batch; your prediction is about one change, fused attention alone, on a small batch (8 sequences of 256 characters, the 🔬 Do block's workload), where attention is a smaller share of the step.

Prediction: ____ (write it in your log before continuing): with SDPA instead of explicit attention, (a) median step latency falls by ___ %; (b) peak allocated memory falls by ___ %; (c) training throughput becomes ___ tokens/s (2,048 tokens per step).

## 32.1 Three regimes, one method

A GPU program is slow for one of three reasons, and each has a different cure, so the first job is to decide which one you are in.

1. **Overhead-bound.** The GPU finishes each kernel faster than the CPU can launch the next one. Symptom: the step time does not change when you double the batch; the timeline shows a GPU row that is mostly empty. Cure: fewer launches (fusion, `torch.compile`, CUDA graphs), bigger batches, no host round trips.
2. **Memory-bound.** The GPU is busy but is waiting on its memory bus: kernels that do one or two operations per byte they read. Symptom: the GPU row is full, but matmul kernels are a small share of it and the achieved TFLOPS are far below peak. Cure: fewer bytes (bf16, fused kernels that keep intermediates in registers, FlashAttention, not materializing things you do not need).
3. **Compute-bound.** The matmuls dominate and run near peak. Symptom: MFU in the 30–50 % range. Cure: none needed, or a bigger GPU.

Two numbers of the Spark decide where the boundaries lie. The bf16 matmul peak we measured with Chapter 22's benchmark, and the vendor's 273 GB/s of memory bandwidth (Chapter 22.1; we measure it indirectly in §32.12):

**[run on the Spark]**
```bash
flock ~/file.transformer/.gpu.lock python code/train_gpu.py --bench-matmul
```
```
cuda torch.float32   4096^3 matmul:     7.11 ms =    19.32 TFLOPS
cuda torch.bfloat16  4096^3 matmul:     1.66 ms =    82.87 TFLOPS
```

Dividing, $82.87\cdot10^{12} / 273\cdot10^{9} \approx 303$: a kernel must do about 300 floating-point operations per byte it moves to be limited by arithmetic rather than by memory. A $4096^3$ matmul does $2\cdot4096^3 / (3\cdot4096^2\cdot2)$ ≈ 1,365 FLOP per byte and is compute-bound. An element-wise multiply of two bf16 tensors does 1 FLOP per 6 bytes and is memory-bound by a factor of 1,800. RMSNorm, RoPE, SwiGLU's gate product, the softmax, every autocast dtype cast, and AdamW's update are all in the second class. That is why the roofline for *this* model looks the way it does: the matmuls are a minority of the bytes.

The method, then, is always the same three steps: **measure** (wall time with the GPU synchronized, tok/s, MFU), **attribute** (which kernels, launched from which lines, and is the GPU idle or busy), **fix in order** (the cheap, certain fixes first; the checklist of §32.13). We use `torch.profiler` for attribution because it needs no installation and understands PyTorch's operators; Nsight Systems when we need the whole process; Nsight Compute for one kernel's hardware counters.

---

## 32.2 Where does the time go? A first measurement

**The Chapter 19 run, on the GPU.** Chapter 22.12 Step 1 as written: 300 steps of the 1.1M model (6 blocks, $d=128$, $T=128$, batch 32), on the paper text.

**Transcript note.** The archived transcript (`runs_ch32/train_gpt_1.1M.txt`) reads vocabulary 104 and 39,652 characters, the same data line Chapter 19 prints, and 1,120,896 parameters is the V=104 count. An earlier version of this block showed a mistyped data line (vocab 90); the block below is the transcript as recorded.


**[run on the Spark]**
```bash
cd ~/file.transformer/code/lab_gpt
flock ~/file.transformer/.gpu.lock /usr/bin/time -f "WALL %e s" ../../.venv/bin/python train_gpt.py --steps 300
```
```
device: cuda
39,652 characters, vocab 104; train 35,686 / val 3,966 tokens
model: 1,120,896 parameters; 4,096 tokens per step
 step   train     val       lr   time
   50   3.058   3.141 5.00e-04     1s  *best
  100   2.384   2.655 1.00e-03     2s  *best
  150   1.884   2.411 8.73e-04     2s  *best
  200   1.334   2.275 5.57e-04     3s  *best
  250   1.213   2.278 2.37e-04     4s
  300   1.034   2.332 1.00e-04     5s
best val loss 2.275 (perplexity 9.7) at step 200
WALL 6.83 s
```

**Sampler version (2026-10-09).** The transcript above is historical v1 evidence; its seeded batches do not replay under the v2 sampler (see the note in [Chapter 19](19_build_a_modern_gpt.md)). Today the same command does not print one value on the Spark: four CUDA runs on 2026-12-08 printed a best validation loss between 2.377 and 2.390 (2.390 in `spotcheck_today.log` (local/historical artifact omitted), block 12; 2.383, 2.384 and 2.377 in run 1 (local/historical artifact omitted), run 2 (local/historical artifact omitted) and run 3 (local/historical artifact omitted)), and the laptop CPU prints `best val loss 2.381` (v2 validation log (local/historical artifact omitted)), all at step 200. CPU and GPU still agree to about 0.01, as they did under v1.

Best validation loss 2.275 against 2.277 on the CPU (Chapter 19 Step 9): same data, same model, different hardware numerics. 6.8 s against Chapter 22.12's 19 s on the CPU, which is not the hundredfold a 83-TFLOPS chip suggests; §32.5 shows why.

**`train_gpu.py`'s own accounting** (Chapter 22.9): it prints tokens per second and the achieved TFLOPS, computed as tok/s × (6N + 12LTd) (Chapter 22.5), for the 1.1M and the 10M configuration (Chapter 22.12 Step 2: $d=384$, 6 blocks, 6 heads, 2 KV heads, $d_\text{ff}=1024$, $T=512$, batch 64):

**[run on the Spark]**
```bash
python code/train_gpu.py --steps 100 --batch 32 --log-every 20
python code/train_gpu.py --steps 60 --batch 64 --block 512 --d-model 384 --layers 6 --heads 6 --kv-heads 2 --d-ff 1024 --log-every 20
```
```
cuda: _CudaDeviceProperties(name='NVIDIA GB10', major=12, minor=1, total_memory=124608MB, multi_processor_count=48, uuid=..., L2_cache_size=24MB)
world 1, device cuda:0, matmul dtype bfloat16 (autocast), single process; 1,120,896 params; 4,096 tokens/step (1 ranks x 32 x 128 x accum 1)
step    20 loss 3.0785 lr 9.78e-04 |g|  0.909    0.7s    119824 tok/s   0.95 TFLOPS achieved
step    40 loss 2.7158 lr 7.88e-04 |g|  0.525    0.9s    172627 tok/s   1.36 TFLOPS achieved
step    60 loss 2.5540 lr 4.87e-04 |g|  0.577    1.2s    209642 tok/s   1.66 TFLOPS achieved
step    80 loss 2.4468 lr 2.16e-04 |g|  0.707    1.4s    234735 tok/s   1.86 TFLOPS achieved
step   100 loss 2.4437 lr 1.00e-04 |g|  0.875    1.6s    253110 tok/s   2.00 TFLOPS achieved
...
world 1, device cuda:0, matmul dtype bfloat16 (autocast), single process; 9,482,112 params; 32,768 tokens/step (1 ranks x 64 x 512 x accum 1)
step    20 loss 2.7702 lr 9.30e-04 |g|  1.467   10.9s     60148 tok/s   4.27 TFLOPS achieved
step    40 loss 2.4639 lr 4.38e-04 |g|  0.537   21.2s     61765 tok/s   4.39 TFLOPS achieved
step    60 loss 2.2583 lr 1.01e-04 |g|  0.515   31.6s     62314 tok/s   4.43 TFLOPS achieved
```

The script's tok/s averages from the start of the run, so it climbs as the first (slow) steps are amortized; the 10M number has settled at **62K tok/s, 4.43 TFLOPS** in this earlier run; the canonical eager summary is **63.5K tok/s**, Chapter 28 §28.8. MFU is that number divided by the bf16 peak: $4.43 / 82.87 =$ **5.3 %** for the 10M model and $2.00 / 82.87 = 2.4$ % for the 1.1M one. Chapter 22.5 estimated 5–30 %; we are at the floor of that range, and the reason is not what Chapter 22 expected for the 10M model.

**The batch-size sweep.** `bench_optimizations.py sweep` builds the model fresh at each batch size, runs 5 untimed steps, then times 30 steps between two `torch.cuda.synchronize()` calls (the step function returns the loss as a device tensor, so the loop itself never waits on the GPU). `--peak 82.87` is the bf16 number above.

**[run on the Spark]**
```bash
python code/nvidia/bench_optimizations.py sweep --config 1.1M --batches 8,16,32,64,128,256,512
python code/nvidia/bench_optimizations.py sweep --config 10M  --batches 8,16,32,64,128,256
```
```
config 1.1M on cuda: tok/s vs batch (T=128, bf16 autocast, eager, AdamW default)
  batch    8 (  1,024 tokens)                          11.57 ms/step      88,503 tok/s    0.70 TFLOPS  MFU   0.8%
  batch   16 (  2,048 tokens)                          11.82 ms/step     173,256 tok/s    1.37 TFLOPS  MFU   1.7%
  batch   32 (  4,096 tokens)                          12.66 ms/step     323,592 tok/s    2.56 TFLOPS  MFU   3.1%
  batch   64 (  8,192 tokens)                          21.27 ms/step     385,168 tok/s    3.04 TFLOPS  MFU   3.7%
  batch  128 ( 16,384 tokens)                          48.37 ms/step     338,740 tok/s    2.68 TFLOPS  MFU   3.2%
  batch  256 ( 32,768 tokens)                         117.53 ms/step     278,813 tok/s    2.20 TFLOPS  MFU   2.7%
  batch  512 ( 65,536 tokens)                         256.31 ms/step     255,692 tok/s    2.02 TFLOPS  MFU   2.4%
config 10M on cuda: tok/s vs batch (T=512, bf16 autocast, eager, AdamW default)
  batch    8 (  4,096 tokens)                          56.56 ms/step      72,425 tok/s    5.15 TFLOPS  MFU   6.2%
  batch   16 (  8,192 tokens)                         116.55 ms/step      70,288 tok/s    4.99 TFLOPS  MFU   6.0%
  batch   32 ( 16,384 tokens)                         250.75 ms/step      65,341 tok/s    4.64 TFLOPS  MFU   5.6%
  batch   64 ( 32,768 tokens)                         508.98 ms/step      64,380 tok/s    4.57 TFLOPS  MFU   5.5%
  batch  128 ( 65,536 tokens)                        1027.03 ms/step      63,811 tok/s    4.53 TFLOPS  MFU   5.5%
  batch  256 (131,072 tokens)                        2079.89 ms/step      63,019 tok/s    4.48 TFLOPS  MFU   5.4%
```

![ms per step and tok/s versus batch for the two configurations](figures/ch32_batch_sweep.png)

Read the two models against the regimes of §32.1:

- **1.1M is overhead-bound up to batch 32.** The step costs 11.6–12.7 ms whether it processes 1,024 or 4,096 tokens; tok/s grows 3.7× for free. From batch 64 on, time grows linearly with tokens: the GPU is now busy. The best point is batch 64 at 385K tok/s. Chapter 22.5's "expect tok/s to barely change when you double the batch" was right, with the boundary at batch 32–64.
- **1.1M gets *slower* per token at large batch** (385K → 256K tok/s from batch 64 to 512), in two independent runs. A common interpretation, which we did not verify: at batch 64 one activation tensor is 8,192 × 128 × 2 B = 2 MB and the whole step's working set fits in the GB10's 24 MB L2 cache (printed by `get_device_properties` above), so the memory-bound kernels run at L2 speed; at batch 512 the tensors are 16 MB each and spill to the 273 GB/s DRAM **(unverified)**.
- **10M is GPU-bound from batch 8.** Time is linear in tokens from the first row (56.6 ms for 4K tokens, 2,080 ms for 131K), and tok/s is flat at 63–72K. A bigger batch buys nothing here. Yet MFU is 5.5 %: the GPU is busy doing something other than matmuls. The profiler says what.

Read this sweep as the first answer to the chapter's question. The question was *which regime is this step in?*; the measurement that answered it is the shape of each curve: flat time with growing batch means overhead-bound, time proportional to tokens means the GPU is saturated. It rules out "buy a bigger batch" as the fix for the 10M model. It cannot yet say *what* saturates the GPU; §32.4's profile does, and the single-run caveat above (differences under 10 % are noise for 10M) applies to every row.

---

## 32.3 `torch.profiler`: how it works

**Plain words.** The profiler hooks two places. On the CPU it records every PyTorch operator call (`aten::mm`, `aten::softmax`, …) with its start and end time, and on the GPU it asks CUPTI, the CUDA Profiling Tools Interface that ships with the toolkit, for the start and end of every kernel and memory copy, with a correlation id that ties each kernel back to the operator that launched it. The result is a list of events you can aggregate into a table or draw as a timeline.

The pieces, as `profile_train.py` uses them (semantics from the profiler documentation, https://docs.pytorch.org/docs/stable/profiler.html):

```python
from torch.profiler import profile, ProfilerActivity, schedule, tensorboard_trace_handler, record_function

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             schedule=schedule(wait=1, warmup=2, active=3),
             on_trace_ready=tensorboard_trace_handler("work/chapters/ch32/prof_10M"),
             record_shapes=True, profile_memory=False, with_stack=False) as prof:
    for step in range(6):
        x, y = get_batch_cpu(train, T, B, generator=g)
        x, y = x.to(device), y.to(device)
        train_step(model, opt, x, y, ctx)      # five record_function phases inside
        prof.step()                            # "Signals the profiler that the next profiling step has started"
```

- `activities`: CPU only is the fallback on a machine without CUDA (the script picks it automatically).
- `schedule(wait, warmup, active)`: the profiler "will skip the first `skip_first` steps, then wait for `wait` steps, then do the warmup for the next `warmup` steps, then do the active recording for the next `active` steps and then repeat the cycle" [from docs]. The warmup steps let the CUPTI buffers and the caching allocator settle so the recorded steps are steady-state ones. We record 3.
- `on_trace_ready=tensorboard_trace_handler(dir)`: when an active window ends, write a `<host>_<pid>.<time>.pt.trace.json` file into `dir`, "then that directory can be directly delivered to tensorboard as logdir" [from docs]. The file is a Chrome trace, so you do not need TensorBoard: §32.5 opens it in Perfetto.
- `record_function("name")`: a context manager that adds a named span to the CPU timeline; the five phases of `train_step` (`1_forward`, `2_loss`, `3_backward`, `4_clip`, `5_optimizer`) are such spans, and they show up both in the table and as rows in the trace.
- `record_shapes=True` "save[s] information about operator's input shapes"; `profile_memory=True` tracks allocations per operator (slower; we use the dedicated tool of §32.8 instead); `with_stack=True` "record[s] source information (file and line number)" [from docs], which §32.6 uses once.

After the context exits, `prof.key_averages()` aggregates events by name and `.table(sort_by=..., row_limit=...)` prints them. `sort_by` accepts `cpu_time_total`, `cuda_time_total`, their `self_` variants, and in recent versions the device-neutral `device_time_total`.

**Overhead.** Recording every operator is not free. Under the profiler the 1.1M step takes 22 ms instead of 12–13 (CPU-side bookkeeping doubles the launch cost, and this model is launch-bound), while the 10M step takes 511 ms instead of 509 (its GPU time is unaffected and dominates). So: trust the GPU-side numbers (kernel durations, Self CUDA) absolutely; read CPU-side numbers of an overhead-bound model as upper bounds; and never leave the profiler on for a real run.

---

## 32.4 Reading `key_averages()`

**[run on the Spark]**
```bash
python code/nvidia/profile_train.py --config 1.1M --out work/chapters/ch32/prof_1.1M
```
```
device cuda; config 1.1M: 1,120,896 params, B=32, T=128, 4,096 tokens/step; profiling 6 steps (wait 1, warmup 2, active 3); with_stack=False
--- key_averages().table(sort_by='cuda_time_total', row_limit=15) (totals over the 3 active steps) ---
                                                        Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls
                                                   1_forward         0.00%       0.000us         0.00%       0.000us       0.000us      17.004ms        58.78%      17.004ms       5.668ms             3
                                               ProfilerStep*         1.68%       1.646ms        67.90%      66.546ms      22.182ms       0.000us         0.00%      10.280ms       3.427ms             3
                                                   1_forward         3.43%       3.360ms        18.00%      17.639ms       5.880ms       0.000us         0.00%       9.354ms       3.118ms             3
                                                 aten::copy_         1.84%       1.808ms         5.23%       5.122ms       4.865us       6.462ms        22.34%       6.462ms       6.136us          1053
                                                   aten::mul         2.26%       2.217ms         4.27%       4.182ms       6.575us       5.674ms        19.61%       5.674ms       8.922us           636
                                                    aten::to         0.51%     499.393us         7.01%       6.868ms       6.138us       0.000us         0.00%       4.588ms       4.100us          1119
                                              aten::_to_copy         1.30%       1.278ms         6.50%       6.369ms       8.165us       0.000us         0.00%       4.588ms       5.882us           780
                                                    aten::mm         3.36%       3.296ms         4.90%       4.798ms      12.399us       4.146ms        14.33%       4.146ms      10.713us           387
                                                aten::linear         0.36%     348.933us         7.27%       7.126ms      27.620us       0.000us         0.00%       3.324ms      12.885us           258
            autograd::engine::evaluate_function: MmBackward0         0.59%     580.802us         5.46%       5.349ms      41.464us       0.000us         0.00%       2.876ms      22.295us           129
                                                 MmBackward0         0.61%     593.795us         4.86%       4.768ms      36.962us       0.000us         0.00%       2.876ms      22.295us           129
           autograd::engine::evaluate_function: MulBackward0         0.87%     852.518us         4.94%       4.845ms      24.105us       0.000us         0.00%       2.864ms      14.248us           201
        autograd::engine::evaluate_function: ToCopyBackward0         0.73%     717.906us         3.86%       3.787ms      12.752us       0.000us         0.00%       2.641ms       8.892us           297
                                                aten::matmul         0.56%     544.947us         4.16%       4.078ms      22.286us       0.000us         0.00%       2.525ms      13.800us           183
           autograd::engine::evaluate_function: DivBackward0         0.27%     267.715us         2.43%       2.387ms      41.870us       0.000us         0.00%       2.432ms      42.674us            57
Self CPU time total: 98.012ms
Self CUDA time total: 28.930ms
--- GPU kernels only, by self CUDA time (total 9.6 ms per step) ---
 self CUDA ms/step      %  calls/step  kernel
             0.795    8.2          99  void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{la
             0.794    8.2          45  void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<float, float, float, at::native::b
             0.732    7.6         159  void at::native::vectorized_elementwise_kernel<4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase
             0.485    5.0          52  void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float
             0.482    5.0          68  void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul>,
             0.376    3.9          18  void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<c10::BFloat16, c10::BFloat16, c10:
             0.354    3.7          74  void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float
             0.343    3.6           6  void (anonymous namespace)::softmax_warp_backward<float, float, float, 7, false, false, 32>(float*, float cons
             0.337    3.5          25  Memcpy DtoD (Device -> Device)
             0.289    3.0          37  nvjet_sm121_tst_mma_64x184x64_3_16x184x64_tmaAB_bz_NNNN
             0.288    3.0          66  void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_
             0.269    2.8           6  void (anonymous namespace)::softmax_warp_forward<float, float, float, 7, false, false, 32>(float*, float const
             0.258    2.7          48  void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::native::BinaryFunctor<float, float
             0.250    2.6          12  void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_tn_align8>(cutlass_80_wmma_ten
             0.185    1.9          12  void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x128_64x3_tn_align8>(cutlass_80_tensoro
--- per phase (record_function labels), per step ---
  1_forward    CPU total    5.880 ms   device total    3.118 ms
  2_loss       CPU total    0.074 ms   device total    0.027 ms
  3_backward   CPU total   13.220 ms   device total    0.001 ms
  4_clip       CPU total    0.875 ms   device total    0.046 ms
  5_optimizer  CPU total    1.106 ms   device total    0.233 ms
trace: runs/ch32/prof_1.1M/spark-dd86_213378.1791305516390739542.pt.trace.json  (16.7 MB) -> open at https://ui.perfetto.dev or chrome://tracing
```

**The columns.** Each row is one operator name (or one of our `record_function` labels, or, further down, one GPU kernel name), aggregated over the 3 recorded steps:

- **# of Calls**: how many times it ran in those 3 steps. `aten::mm` 387 = 129 per step: 6 blocks × (4 attention + 3 SwiGLU matrices) = 42 forward matmuls, each with two backward matmuls (Chapter 15.13), plus the head.
- **Self CPU**: time the CPU spent in this operator itself, excluding children it called. **CPU total** includes the children. `aten::linear` has a tiny self time and a large total because all it does is call `aten::mm` (and a transpose).
- **Self CUDA / CUDA total**: the same two for the GPU kernels this operator launched. For leaf operators like `aten::mm` the two are equal. `Self CUDA %` is the share of all kernel time.
- **CUDA time avg** = CUDA total ÷ calls: the mean kernel time behind one call of this operator. For `aten::mm` on the 1.1M model it is **10.7 µs**. A $(4096 \times 128)\times(128\times128)$ bf16 matmul is 134 MFLOP, which at 83 TFLOPS would take 1.6 µs; the 10.7 µs is mostly the fixed cost of getting a kernel started and finished on 48 SMs. That one number is the whole story of the 1.1M model: its kernels are too small to be anything but overhead.
- Rows that start with a digit are our `record_function` labels, and they appear **twice**: once as a CPU span (with CPU time, no self CUDA) and once as a *GPU user annotation* (zero CPU time, Self CUDA equal to all kernels launched inside the span). The GPU copy of `1_forward` shows 59 % of the kernel time; `3_backward` has no GPU copy because autograd runs the backward kernels from its own thread, outside our Python span (nsys in §32.7 attributes it correctly). Do not add these rows to the kernel rows; the "Self CUDA time total" line at the bottom already excludes them.
- **ProfilerStep\***: the whole step, as the schedule saw it: 22.2 ms of CPU per step here, against 12.7 ms unprofiled (the overhead of §32.3).

Below the standard table the script prints the **GPU kernels only**, by self CUDA time per step, which answers "what is the GPU actually running?" without the `aten::` wrappers. For the 1.1M model the top entries are copy kernels (`direct_copy_kernel_cuda`, `bfloat16_copy_kernel_cuda`: the autocast casts of weights and the `.float()`/`.type_as()` in RMSNorm, RoPE and the loss), fp32 element-wise `BinaryFunctor<float, float, float, …>` kernels (RMSNorm's arithmetic, RoPE's rotations), and only then the first matmul: `nvjet_sm121_tst_mma_64x184x64_…` with 37 calls per step. `nvjet` is cuBLAS's kernel family for this architecture (`sm121` is the GB10's compute capability 12.1); the other matmuls run `cutlass_80_wmma_tensorop_bf16_s161616gemm_…` kernels, CUTLASS templates written for the Ampere (`sm80`) generation that the library still picks for these small shapes. The 6-call `softmax_warp_forward/backward<…, 7, …>` kernels are the attention softmax (one per block; the `7` is $\log_2 128$, the row length).

Now the 10M model, where the GPU is busy:

**[run on the Spark]**
```bash
python code/nvidia/profile_train.py --config 10M --out work/chapters/ch32/prof_10M
```
```
device cuda; config 10M: 9,482,112 params, B=64, T=512, 32,768 tokens/step; profiling 6 steps (wait 1, warmup 2, active 3); with_stack=False
--- key_averages().table(sort_by='cuda_time_total', row_limit=15) (totals over the 3 active steps) ---
                                                        Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg     Self CUDA   Self CUDA %    CUDA total  CUDA time avg    # of Calls
                                               ProfilerStep*         0.19%       4.108ms        70.91%        1.533s     511.107ms       0.000us         0.00%     533.029ms     177.676ms             3
                                                   1_forward         0.00%       0.000us         0.00%       0.000us       0.000us     520.702ms        26.73%     520.702ms     173.567ms             3
                                                   1_forward         0.32%       6.971ms         1.58%      34.119ms      11.373ms       0.000us         0.00%     520.392ms     173.464ms             3
                                                 aten::copy_         0.16%       3.397ms        60.17%        1.301s       1.236ms     376.429ms        19.32%     376.429ms     357.483us          1053
                                                   aten::mul         0.18%       3.784ms         2.36%      51.072ms      80.302us     303.054ms        15.56%     303.054ms     476.499us           636
                                                    aten::to         0.03%     725.496us        59.66%        1.290s       1.153ms       0.000us         0.00%     273.841ms     244.719us          1119
                                              aten::_to_copy         0.13%       2.790ms        59.62%        1.289s       1.653ms       0.000us         0.00%     273.841ms     351.078us           780
void at::native::vectorized_elementwise_kernel<4, at::nat...         0.00%       0.000us         0.00%       0.000us       0.000us     220.642ms        11.33%     220.642ms       1.226ms           180
void at::native::vectorized_elementwise_kernel<4, at::nat...         0.00%       0.000us         0.00%       0.000us       0.000us     186.132ms         9.55%     186.132ms     318.719us           584
       autograd::engine::evaluate_function: SoftmaxBackward0         0.00%      51.232us         0.05%       1.139ms      63.301us       0.000us         0.00%     185.260ms      10.292ms            18
                                            SoftmaxBackward0         0.00%      80.115us         0.05%       1.088ms      60.455us       0.000us         0.00%     185.260ms      10.292ms            18
                                aten::_softmax_backward_data         0.01%     179.905us         0.05%       1.008ms      56.004us      94.453ms         4.85%     185.260ms      10.292ms            18
        autograd::engine::evaluate_function: ToCopyBackward0         0.05%       1.076ms         0.89%      19.274ms      64.895us       0.000us         0.00%     157.988ms     531.945us           297
void at::native::unrolled_elementwise_kernel<at::native::...         0.00%       0.000us         0.00%       0.000us       0.000us     156.919ms         8.06%     156.919ms     399.286us           393
           autograd::engine::evaluate_function: DivBackward0         0.01%     314.483us         0.95%      20.460ms     358.941us       0.000us         0.00%     146.599ms       2.572ms            57
Self CPU time total: 2.162s
Self CUDA time total: 1.948s
--- GPU kernels only, by self CUDA time (total 649.4 ms per step) ---
 self CUDA ms/step      %  calls/step  kernel
            73.547   11.3          60  void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<float, float, float, at::native::b
            62.044    9.6         195  void at::native::vectorized_elementwise_kernel<4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase
            52.306    8.1         131  void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{la
            41.981    6.5           8  void (anonymous namespace)::softmax_warp_backward<float, float, float, 9, false, false, 32>(float*, float cons
            40.509    6.2          86  void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<float>, std::array<char*, 3ul>,
            32.809    5.1          15  void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::(anonymous namespac
            32.104    4.9          32  Memcpy DtoD (Device -> Device)
            26.588    4.1          67  void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float
            24.625    3.8          96  void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float
            24.535    3.8          15  void at::native::vectorized_elementwise_kernel<4, at::native::BUnaryFunctor<c10::BFloat16, c10::BFloat16, c10:
            23.239    3.6           7  void (anonymous namespace)::softmax_warp_forward<float, float, float, 9, false, false, 32>(float*, float const
            19.088    2.9          23  void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<c10::BFloat16, c10::BFloat16, c10:
            16.710    2.6          15  void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_tn_align8>(cutlass_80_wmma_ten
            16.477    2.5          15  void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_nn_align8>(cutlass_80_wmma_ten
            11.420    1.8          85  void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_
--- per phase (record_function labels), per step ---
  1_forward    CPU total   11.373 ms   device total  173.464 ms
  2_loss       CPU total    0.134 ms   device total    0.152 ms
  3_backward   CPU total   74.664 ms   device total    0.001 ms
  4_clip       CPU total    2.581 ms   device total    0.480 ms
  5_optimizer  CPU total    3.262 ms   device total    3.568 ms
trace: runs/ch32/prof_10M/spark-dd86_213411.1791305522642078231.pt.trace.json  (19.0 MB) -> open at https://ui.perfetto.dev or chrome://tracing
```

The picture changes completely. `aten::mm` is not in the top 15 by CUDA total at all. The top rows are `aten::copy_` (19 % of kernel time, 125 ms per step), `aten::mul` (16 %), two anonymous `vectorized_elementwise_kernel` rows (11 % and 10 %), `SoftmaxBackward0` (10 %, 62 ms per step in just 6 calls), `aten::to`/`aten::_to_copy` (the autocast and explicit casts, 91 ms per step). The kernel-only list makes it concrete: a single fp32 `BinaryFunctor<float,float,float>` kernel runs 60 times per step at 1.23 ms each (74 ms: that is the RMSNorm arithmetic on $64\times512\times384$ fp32 numbers, forward and backward), the bf16 copy kernel 195 times, the `direct_copy` kernel 131 times, the 512-wide softmax backward 8 times at 5.3 ms. The largest matmul kernel, a `cutlass_80_wmma` GEMM at 1.1 ms, is 2.6 % of the step. (The list's total, 649 ms per step, exceeds the 511 ms step: kernels queued during the warm-up steps were still draining when the recording window opened, and `key_averages` counts every kernel it saw. `trace_stats.py` below counts only kernels inside each step's span.)

`trace_stats.py` (§32.5) sums the same trace by category: **element-wise 49 %, copies and casts 21.5 %, GEMM 15.8 %, softmax 10.6 %, reductions 2.4 %, optimizer 0.9 %**. The matmuls that Chapter 22's $6ND$ counts are a sixth of the GPU's time; the rest is bytes. This is the memory-bound regime of §32.1, and the fixes of §32.9 all attack bytes: bf16 halves them, SDPA never writes the $(B,H,T,T)$ softmax matrix (10.6 % + its `masked_fill` and the casts around it), `torch.compile` fuses the RMSNorm/RoPE/SwiGLU chains and their casts into single kernels that read each activation once.

---

## 32.5 The trace: opening it, and what you will see

The `.pt.trace.json` written by the handler (16–19 MB for our 3 steps) is a Chrome trace. Open https://ui.perfetto.dev in a browser, click "Open trace file", choose the JSON; or type `chrome://tracing` in Chrome and "Load". Either way you get a timeline with time on the horizontal axis and one row per thread or GPU stream:

- A **CPU row per thread** (the Python thread, and autograd's backward thread) with nested boxes: your `record_function` labels at the top, `aten::` operators under them, and, at the bottom, the `cudaLaunchKernel` calls. With `with_stack=True` the Python frames appear as further rows above.
- A **GPU row per stream** (`stream 7` is PyTorch's default) with one box per kernel. Click a kernel and the "Flow events" link draws an arrow back to the `cudaLaunchKernel` on the CPU that queued it; that arrow's length is the queueing delay.
- **Gaps in the GPU row** are the diagnostic. Empty space between kernels means the GPU had nothing queued: the CPU had not launched the next kernel yet (launch overhead), or was waiting on a host sync (`.item()`, `print`, `cudaDeviceSynchronize`).

`trace_stats.py` measures what you would otherwise eyeball: for each recorded step, the CPU span, the number of GPU operations, the time the GPU row was busy, the sum and median of the idle gaps, and the number and cost of the launch calls:

**[run here]** (on the two traces copied back from the Spark)
```bash
python code/nvidia/trace_stats.py work/chapters/ch32/prof_1.1M/*.pt.trace.json
python code/nvidia/trace_stats.py work/chapters/ch32/prof_10M/*.pt.trace.json
```
```
            step  CPU span ms  GPU ops  GPU busy ms  busy %  idle gaps ms  median gap us  launches  us/launch
  ProfilerStep#3        22.78     1255         9.61    42.2         11.93            4.3      1047        3.2
  ProfilerStep#4        22.48     1255         9.64    42.9         11.97            4.3      1047        3.2
  ProfilerStep#5        21.29     1255         9.68    45.4         10.76            4.4      1047        3.1
kernel time by category: elementwise 43.1%, copy/cast 20.9%, gemm 20.1%, softmax 6.7%, reduce 5.8%, optimizer (multi_tensor) 2.9%, other 0.4%, index/embedding 0.1%

            step  CPU span ms  GPU ops  GPU busy ms  busy %  idle gaps ms  median gap us  launches  us/launch
  ProfilerStep#3       511.54     1252       511.11    99.9          0.56            0.3      1047       51.5
  ProfilerStep#4       511.74     1263       512.22   100.1          0.53            0.3      1047       51.6
  ProfilerStep#5       510.04     1253       508.83    99.8          0.50            0.3      1047       52.6
kernel time by category: elementwise 48.8%, copy/cast 21.5%, gemm 15.8%, softmax 10.6%, reduce 2.4%, optimizer (multi_tensor) 0.9%, other 0.1%, index/embedding 0.0%
```

The same step, 1,255 GPU operations from 1,047 launch calls (the multi-tensor AdamW kernels launch several each), in both models. Then:

- **1.1M**: the GPU is busy 9.6 ms of a 21–23 ms span, **42–45 %**, with about 1,200 gaps of a few microseconds each adding up to 11–12 ms. Each `cudaLaunchKernel` costs the CPU 3.2 µs, and each kernel runs for 7.7 µs on average: the GPU is executing a parade of kernels too short to hide the next launch. (Without the profiler the CPU span is 12.7 ms, so the GPU is idle about a quarter of the time; the remaining three quarters are kernels that are themselves mostly fixed cost, as the 10.7 µs `aten::mm` average showed.)
- **10M**: busy **100 %**, gaps total 0.5 ms. And look at the launch cost: **52 µs per call** instead of 3. That is the CPU *blocking*: the launch queue is full, so `cudaLaunchKernel` waits for a slot. A high per-launch cost in a trace is not CPU slowness; it is the signature of a GPU-bound program, and no amount of CPU work will change it.

What you see in Perfetto matches: for 1.1M, a dense CPU row and a GPU row of thin slivers with white between them; for 10M, a GPU row that is solid colour, with the CPU row showing wide `cudaLaunchKernel` boxes.

---

## 32.6 Which Python line? `with_stack=True`

Kernel names tell you *what* ran; stacks tell you *which line of your code* caused it. `with_stack=True` makes the profiler record the Python call stack of every operator; the trace then contains `python_function` spans and the table can be grouped by them. The trace is bigger (23.5 MB instead of 19) and the CPU overhead higher, so do this once, not routinely.

`trace_stats.py --by-line` walks each kernel back to its launch call (through the `correlation` id CUPTI attaches to both), to the operator being executed on that thread, and, for backward kernels launched on the autograd thread, through the operator's `Sequence number` to the forward operator that created the graph node, then charges the kernel to the innermost `python_function` frame of `my_gpt.py` or `ch32_common.py` enclosing that launch. PyTorch records one frame per *function call*, named by the function's `def` line, so the attribution is per function, not per statement.

**[run on the Spark]** `python code/nvidia/profile_train.py --config 10M --with-stack --out work/chapters/ch32/prof_10M_stack`, then **[run here]**:
```bash
python code/nvidia/trace_stats.py work/chapters/ch32/prof_10M_stack/*.pt.trace.json --by-line --top 12
```
```
GPU kernel time by Python function (4613 kernels; 399.2 ms launched before the recording window ignored; 489.1 ms per step over 3 steps). 'file(line): name' is the function's def line:
   34.6%    169.06 ms/step  [backward of] my_gpt.py(61): forward
   20.4%     99.97 ms/step  my_gpt.py(61): forward
   16.7%     81.55 ms/step  [backward of] my_gpt.py(24): forward
    7.8%     38.04 ms/step  [backward of] my_gpt.py(93): forward
    5.2%     25.62 ms/step  [backward of] my_gpt.py(40): apply_rope
    4.2%     20.50 ms/step  my_gpt.py(93): forward
    4.0%     19.39 ms/step  my_gpt.py(40): apply_rope
    3.9%     18.85 ms/step  my_gpt.py(24): forward
    1.3%      6.42 ms/step  my_gpt.py(106): forward
    0.8%      4.12 ms/step  ch32_common.py(125): train_step
    0.8%      3.86 ms/step  [backward of] my_gpt.py(106): forward
    0.1%      0.68 ms/step  my_gpt.py(149): forward
```

Line 61 is `CausalSelfAttention.forward`, 24 is `RMSNorm.forward`, 93 is `SwiGLU.forward`, 40 is `apply_rope`, 106 is `Block.forward` (the two residual adds), 149 is `GPT.forward` (embedding and head), and `train_step` line 125 is the loss. So, per step: **attention 55 %** (and its backward costs 1.7× its forward), **RMSNorm 21 %**, SwiGLU 12 %, RoPE 9 %, residuals 2.1 %, loss 0.8 %. RMSNorm is twelve lines of code that do no matmul, and it costs twenty-four times the loss and more than the whole SwiGLU block with its three matrices. Its `.float()`, the `pow(2).mean`, the `sqrt`, the divide, the `.type_as` and the gain multiply are six memory-bound kernels forward and more backward, over a $64\times512\times384$ tensor, thirteen times per step (two per block plus the final norm). The "399 ms launched before the recording window" are kernels from the warm-up steps that were still queued on the 100 %-busy GPU when CPU recording began; the tool ignores them rather than misattribute them.

That table is the to-do list for §32.9, in order: attention (a fused kernel), then the norm/RoPE/SwiGLU chains (compilation).

---

## 32.7 Nsight Systems and Nsight Compute

`torch.profiler` sees PyTorch. **Nsight Systems** (`nsys`) sees the whole process and the whole machine: every CUDA API call and kernel from any library (cuBLAS, cuDNN, NCCL, your Triton kernels of Chapter 31), the threads, the CPU sampling, and NVTX ranges. It is the tool for "is my data loader thread starving the GPU", "are the two streams overlapping", "what is NCCL doing during backward". **Nsight Compute** (`ncu`) does the opposite: it replays *one kernel* many times and reads the hardware counters (achieved occupancy, memory throughput as a fraction of peak, warp stall reasons) and tells you whether that kernel is bound by memory, by latency or by compute. Timeline first, then counters, is the workflow: `nsys` to find the kernel that matters, `ncu` to understand it.

**Are they on the Spark?** **[run on the Spark]**
```bash
which nsys ncu; ls /usr/local/cuda-13.0/bin | grep -E "nsys|ncu"; nsys --version; ncu --version | tail -1
```
```
/usr/local/bin/nsys
ncu ncu-ui nsight-sys nsys nsys-ui
NVIDIA Nsight Systems version 2025.3.2.474-253236389321v0
Version 2025.3.1.0 (build 36398880) (public-release)
```

Both are installed with the toolkit (`/usr/local/cuda-13.0/bin/ncu` is not on `PATH`; `nsys` is). The GUI versions (`nsys-ui`, `ncu-ui`) need a display; use them on your laptop on the `.nsys-rep` file you copy back (Chapter 27), or from the Spark over X forwarding.

**NVTX ranges.** `torch.cuda.nvtx.range_push("name")` / `range_pop()` mark a region on the timeline that nsys shows as a bar; `torch.cuda.nvtx.range("name")` is the context-manager form. `ch32_common.train_step` adds them around its five phases when `CH32_NVTX=1` is set (they cost nothing when nsys is not attached). `torch.autograd.profiler.emit_nvtx()` goes further and emits one range per operator, which is how to see `aten::` names inside nsys.

**Running it.** The CPU sampler needs `perf_event` access that this kernel denies to users (`nsys status -e` reports `Linux Kernel Paranoid Level = 4` and `CPU Profiling Environment: Fail`), so pass `--sample=none --cpuctxsw=none`; CUDA tracing works without privileges. `--stats=true` "generate[s] summary statistics after the collection" (default false) [from docs, https://docs.nvidia.com/nsight-systems/UserGuide/, v2026.6 read on 2026-12-08]; `-o` names the report; `--trace=cuda,nvtx` restricts the APIs traced (the default set is `cuda, opengl, nvtx, osrt`). 23 steps of the 10M model (3 warm-up, 20 timed):

**[run on the Spark]**
```bash
CH32_NVTX=1 nsys profile --stats=true --sample=none --cpuctxsw=none --trace=cuda,nvtx \
    -o work/chapters/ch32/nsys_10M python code/nvidia/bench_optimizations.py sweep --config 10M --batches 64 --steps 20 --warmup 3
```
```
  batch   64 ( 32,768 tokens)                         511.82 ms/step      64,023 tok/s    4.55 TFLOPS  MFU   5.5%
[3/7] Executing 'nvtx_sum' stats report
 Time (%)  Total Time (ns)  Instances    Avg (ns)       Med (ns)      Min (ns)    Max (ns)     StdDev (ns)    Style                  Range
     59.6    6,972,887,184         23  303,169,008.0  321,108,384.0  75,313,424  393,385,472   72,903,273.7  PushPop  :3_backward
     37.7    4,413,763,552         23  191,902,763.1  183,517,168.0   8,157,744  720,835,936  125,643,582.2  PushPop  :1_forward
      1.0      115,601,216         23    5,026,139.8    2,709,200.0   2,353,872   55,577,424   11,020,922.1  PushPop  :5_optimizer
      0.9      106,835,424         23    4,645,018.4    2,354,960.0   2,066,992   53,333,872   10,618,309.4  PushPop  :4_clip
      0.2       27,780,448         23    1,207,845.6      787,920.0      81,264   12,521,024    2,475,039.5  PushPop  :2_loss
[4/7] Executing 'cuda_api_sum' stats report
 Time (%)  Total Time (ns)  Num Calls    Avg (ns)       Med (ns)      Min (ns)     Max (ns)    StdDev (ns)                    Name
     71.5    8,354,220,688     23,486      355,710.7      105,944.0        2,240   14,970,928     732,885.8  cudaLaunchKernel
      7.2      836,501,632          2  418,250,816.0  418,250,816.0  417,822,720  418,678,912     605,419.2  cudaDeviceSynchronize
      6.4      748,875,424      1,817      412,149.4       43,696.0        2,192    2,827,888     780,600.1  cuLaunchKernelEx
      4.5      524,377,856      1,978      265,105.1       36,168.0        2,272    2,534,336     567,592.1  cuLaunchKernel
      4.3      502,928,816         54    9,313,496.6    4,474,008.0       18,112   70,196,912  13,721,365.9  cuLibraryLoadData
      2.6      299,924,400         96    3,124,212.5    1,253,120.0        1,856   12,393,568   3,795,600.2  cudaMalloc
[5/7] Executing 'cuda_gpu_kern_sum' stats report
 Time (%)  Total Time (ns)  Instances   Avg (ns)     Med (ns)    Min (ns)   Max (ns)   StdDev (ns)                                                  Name
     11.4    1,277,256,704      1,035  1,234,064.4    641,312.0    630,720  5,176,256  1,512,395.7  void at::native::vectorized_elementwise_kernel<(int)4, at::native::BinaryFunctor<float, float, floa…
     10.4    1,165,655,072      3,657    318,746.3    141,184.0      2,176  2,553,984    636,355.3  void at::native::vectorized_elementwise_kernel<(int)4, at::native::bfloat16_copy_kernel_cuda(at::Te…
      8.4      938,632,160      2,277    412,223.2     68,160.0      3,360  2,531,648    756,215.4  void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIterator…
      6.5      725,433,280        138  5,256,762.9  5,254,464.0  5,171,616  5,340,000     16,150.7  void <unnamed>::softmax_warp_backward<float, float, float, (int)9, (bool)0, (bool)0, (int)32>(T2 *,…
      6.4      717,710,752      1,564    458,894.3    593,584.0      1,888    663,328    231,799.5  void at::native::vectorized_elementwise_kernel<(int)4, at::native::CUDAFunctor_add<float>, std::arr…
      5.7      633,317,536        276  2,294,628.8  2,286,160.0  2,267,712  2,676,736     52,085.4  void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::n…
      4.2      475,011,712      1,196    397,167.0    403,840.0    365,696    430,464     15,238.9  void at::native::elementwise_kernel<(int)128, (int)2, void at::native::gpu_kernel_impl_nocast<at::n…
      4.1      462,227,872        138  3,349,477.3  3,345,200.0  3,334,400  3,431,712     16,744.6  void <unnamed>::softmax_warp_forward<float, float, float, (int)9, (bool)0, (bool)0, (int)32>(T2 *, …
      ...
      2.8      316,532,864        276  1,146,858.2  1,143,744.0  1,118,336  1,245,632     17,461.9  void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_tn_align8>(T1::Para…
```

Three things nsys adds to §32.4. The **NVTX summary** is the per-phase time with the backward correctly charged (`torch.profiler` could not, §32.4). `nvtx_sum` reports CPU-side push/pop durations; they equal GPU time here only because the full launch queue makes the CPU wait for the GPU (`nvtx_gpu_proj_sum` is the GPU-side projection): backward **303 ms** per step, forward **192 ms** (its max, 721 ms, is the first step: kernel loading), optimizer 5.0 ms, clipping 4.6 ms, loss 1.2 ms. The **API summary** shows the same blocked-launch signature as §32.5 (23,486 `cudaLaunchKernel` calls averaging 356 µs) and two things `torch.profiler` hid: `cuLibraryLoadData`, 54 calls costing 0.5 s in total (the lazy loading of kernel code on first use, the reason the first step is slow), and the two `cudaDeviceSynchronize` calls of our timing loop at 418 ms each (the queue draining). The **kernel summary** agrees with §32.4 kernel for kernel (the fp32 `BinaryFunctor` at 1.23 ms average, the 5.3 ms softmax backward), now over 20 steps. The full report, with `cuda_gpu_mem_time_sum` and the rest, is in `runs_ch32/nsys_10M.txt`; `nsys stats --report cuda_gpu_kern_sum work/chapters/ch32/nsys_10M.nsys-rep` re-prints any one report from the `.nsys-rep`, and `nsys-ui` opens it as a timeline.

For a long training run, do not trace all of it: `--capture-range=cudaProfilerApi` makes nsys start recording only when the program calls `torch.cuda.cudart().cudaProfilerStart()` (and stop at `cudaProfilerStop()`), so you can wrap steps 100–105 [from docs].

**Nsight Compute on the Spark.** `ncu` needs the GPU performance counters, which the driver restricts to administrators by default. The Spark has that default:

**[run on the Spark]**
```bash
grep RmProfilingAdminOnly /proc/driver/nvidia/params
flock ~/file.transformer/.gpu.lock /usr/local/cuda-13.0/bin/ncu --kernel-name "regex:Kernel2|nvjet" --launch-count 1 \
    python -c "import torch; a=torch.randn(1024,1024,device='cuda',dtype=torch.bfloat16); print((a@a).sum().item())"
```
```
RmProfilingAdminOnly: 1
==PROF== Connected to process 166415 (/usr/bin/python3.12)
==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM
-17920.0
==PROF== Disconnected from process 166415
```

The program ran, the profiler did not. The fix is an administrator's: a file in `/etc/modprobe.d/` containing `options nvidia NVreg_RestrictProfilingToAdminUsers=0`, then a reboot ("A reboot may be required for the change to take effect") [from docs, the URL in the error]. We did not change the author's system settings, so `ncu` output is **(unverified)** here. When it works, the two commands worth knowing are `ncu --set basic` (occupancy, throughput, a "Speed of Light" section that says what fraction of memory and compute peak the kernel reached) and `ncu --set full` on one kernel chosen with `--kernel-name` and `--launch-skip/--launch-count`, since each profiled launch is replayed dozens of times and a whole step would take minutes.

---

## 32.8 Memory

**Three numbers, from the allocator.** `torch.cuda.memory_allocated()` is what your tensors occupy now; `torch.cuda.max_memory_allocated()` the high-water mark since the last `reset_peak_memory_stats()`; `torch.cuda.memory_reserved()` what the caching allocator holds from the driver (it keeps freed blocks for reuse, so reserved ≥ allocated, and `nvidia-smi` reports reserved). `memory_snapshot.py` resets the peak before each step, runs `train_step`, synchronizes, and prints all three.

**The memory history.** `torch.cuda.memory._record_memory_history(max_entries=200_000)` makes the allocator log every allocation and free with its size and the Python stack that requested it; `_dump_snapshot("file.pickle")` writes the log; `_record_memory_history(enabled=None)` stops it. The viewer is a web page: open https://pytorch.org/memory_viz and drag the `.pickle` onto it. It offers an "Active Memory Timeline" ("all the live tensors over time", hover for "stack trace for when that block was allocated") and an "Allocator State History" of the individual events [from docs, https://docs.pytorch.org/docs/stable/torch_cuda_memory.html]. The docs warn that entries cost "several KB per entry" and that long runs reach "GB range", hence `max_entries`; our 3-step snapshot is 2.2 MB. The underscore in the names means the API is not frozen.

**[run on the Spark]**
```bash
python code/nvidia/memory_snapshot.py --config 10M --out work/chapters/ch32/mem_10M.pickle
```
```
cuda: NVIDIA GB10, total 130.7 GB
config 10M: recording 3 steps
  step 0: loss 4.861  allocated after step  2.600 GB (weights 0.039 + Adam state)  peak during step  8.552 GB  reserved  9.678 GB
  step 1: loss 4.194  allocated after step  2.600 GB (weights 0.039 + Adam state)  peak during step  8.629 GB  reserved  9.689 GB
  step 2: loss 3.680  allocated after step  2.600 GB (weights 0.039 + Adam state)  peak during step  8.629 GB  reserved  9.689 GB
  snapshot: runs/ch32/mem_10M.pickle (2.2 MB) -> drag it onto https://pytorch.org/memory_viz
  state (weights+grads+Adam, 16 B/param): 0.152 GB predicted, 2.600 GB allocated after the step; activations formula 5.737 GB; peak 8.629 GB
```

`make_figures_ch32.py` replays the snapshot's event log (`device_traces`: `alloc` and `free_completed` with sizes) into the same curve the viewer draws:

![Allocated bytes over three training steps of the 10M model](figures/ch32_memory_timeline.png)

The shape is the one Chapter 22.3 predicts: a **saw-tooth**. The forward pass climbs as autograd saves activations (the first step's climb is stretched by one-time costs: cuBLAS workspaces, kernel loading, the allocator growing its pool), the backward frees them block by block in reverse order, and between steps the curve rests on a **floor**. The floor should be the weights, the Adam moments and the gradients. With `zero_grad(set_to_none=True)` the gradients are gone after the step, so the floor should be 12 B/param = 0.11 GB for this model. It is **2.60 GB**.

**The 2.45 GB that should not be there.** Chapter 19 Step 3 stores `self.attn_weights = scores.softmax(dim=-1)` on every attention module so that Step 10 can look at the heads. On the CPU nobody noticed. Here it keeps, after every step, six fp32 tensors of shape $(64, 6, 512, 512)$: $6\times64\times6\times512^2\times4$ B $= 2.416$ GB. The "allocated after step" line is how you catch this class of bug: anything above 12–16 B/param after `opt.step()` is a tensor you kept. `ch32_common.use_no_store(model)` swaps in an attention that is identical except for that line:

**[run on the Spark]** `python code/nvidia/memory_snapshot.py --config 10M --attn no-store` → `allocated after step 0.182 GB`, peak unchanged at 8.629 GB. Unchanged, because the stored matrices are overwritten one block at a time during the next forward, so they never coexist with a full set of new activations; on the 100M model they are 38.65 GB of resident memory ($12\times64\times12\times1024^2\times4$ B), which is what you would hit the moment you tried to run evaluation or a second model next to it. (The autograd graph behind them is *not* kept: backward frees saved tensors as it consumes them. Only the twelve outputs survive.)

**Chapter 22.3's formula, on the GPU.** `--sweep` runs two steps at each batch size and reports the peak, the formula's activation bytes (fp32 count × 0.65, the bf16 factor Chapter 22.3 measured on the CPU), and the measured slope in KB per token:

**[run on the Spark]**
```bash
python code/nvidia/memory_snapshot.py --config 10M --attn no-store --sweep 16,32,64,128
python code/nvidia/memory_snapshot.py --config 100M --attn no-store --sweep 8,16,32,48,64,96
python code/nvidia/memory_snapshot.py --config 100M --attn sdpa --sweep 8,16,32,64,96,128
```
```
config 10M, attention=no-store: peak memory per training step vs batch (bf16 autocast; formula = Chapter 22.3 x 0.65)
 batch   tokens  state GB  act formula GB  predicted GB  measured peak GB  ratio  KB/token meas  KB/token formula
    16    8,192     0.182           1.435         1.617             2.314   1.43            nan             175.2
    32   16,384     0.182           2.869         3.051             4.418   1.45          256.9             175.1
    64   32,768     0.184           5.737         5.920             8.629   1.46          257.0             175.1
   128   65,536     0.184          11.472        11.656            17.051   1.46          257.0             175.1
config 100M, attention=no-store: ...
     8    8,192     0.979           7.258         8.236            13.417   1.63            nan             885.9
    16   16,384     0.981          14.507        15.487            25.643   1.66         1492.3             885.4
    32   32,768     0.981          29.006        29.986            50.111   1.67         1493.4             885.2
    48   49,152     0.977          43.504        44.481            74.580   1.68         1493.5             885.1
    64   65,536     0.976          58.003        58.978            99.049   1.68         1493.5             885.1
config 100M, attention=sdpa: ...
     8    8,192     0.975           7.258         8.232             5.441   0.66            nan             885.9
    16   16,384     0.977          14.507        15.484             9.712   0.63          521.4             885.4
    32   32,768     0.981          29.006        29.987            18.284   0.61          523.2             885.2
    64   65,536     0.977          58.003        58.980            35.422   0.60          523.0             885.1
    96   98,304     0.978          87.000        87.979            52.564   0.60          523.1             885.0
   128  131,072     0.980         115.997       116.977            69.706   0.60          523.1             885.0
```

The peak is exactly linear in tokens (the slope is constant to four digits), as Chapter 22.3 said. The slope is not what Chapter 22.3's bf16 factor said: **257 KB/token** for the 10M model and **1,493 KB/token** for the 100M one, against the *fp32* formula's 269 and 1,362 KB (the table's formula column divided by 0.65). Mixed precision saved almost nothing on the GPU, and on the 100M model it costs *more* than fp32 would. The reason is the term that grows with $T$. Under CUDA autocast `softmax` runs in fp32 (it is in the list "CUDA Ops that can autocast to `float32`" [from docs](https://docs.pytorch.org/docs/stable/amp.html)), so the saved attention rows $A$ are 4 bytes each; then `A @ v` is a bf16 matmul, so autocast makes a *bf16 copy* of $A$ and saves that too: **6 bytes per attention entry**, not the 2.6 the 0.65 factor assumes. At $T=1024$ those entries are 43 % of the fp32 count, and $6/4 = 1.5$ on 43 % of the bytes plus $0.65$ on the rest is $1.5\times0.43 + 0.65\times0.57 = 1.02$ times the fp32 number; measured 1.10. On the CPU, where Chapter 22.3 measured, `softmax` is on neither CPU list, so it runs in the type of its bf16 input (same page), hence 0.65 there. The per-device cast lists are the kind of detail that only measurement catches.

With **SDPA** (§32.9) the attention rows are never stored: 523 KB/token on the 100M model, **2.85× less**, and the formula without its $HT$ term, $L(10d + 4d_\text{ff} + 2) + 3d + 1 + V = 192{,}897$ numbers per token at $0.65\times4$ B $= 501$ KB, is within 4 %. The 100M model at batch 128 × 1,024, which Chapter 22.12 said "does not fit", trains in **69.7 GB**.

**OOM on unified memory.** The Spark's 128 GB is shared between the CPU and the GPU (Chapter 22.1), and `total_memory` reports 130.7 GB to CUDA. The no-store sweep tried batch 96 (predicted 148 GB at 1,493 KB/token) after batch 64's 99 GB:

**[run on the Spark]** (the end of `runs_ch32/mem_sweep_100M_nostore.txt`)
```
[W1006 11:36:01.981918706 CUDACachingAllocator.cpp:3934] memory allocation failed with OOM on device 0 while trying to allocate 4831838208 bytes (free: 4034473984, total: 130661138432).
[W1006 11:36:03.957929243 CUDACachingAllocator.cpp:3934] memory allocation failed with OOM on device 0 while trying to allocate 4831838208 bytes (free: 1576079360, total: 130661138432).
```

The allocator warned twice (a 4.8 GB request against 4.0 GB, then 1.6 GB free), and then nothing: no `OOM:` line from the script's `except torch.OutOfMemoryError`, no traceback, and the shell went on to the next command. We could not tell from that run whether the exception was lost or the process was killed. To find out what, `oom_probe.py` allocates 1 GiB tensors until something gives:

**[run on the Spark]**
```bash
free -g | head -2; flock ~/file.transformer/.gpu.lock timeout 120 python code/nvidia/oom_probe.py; echo "exit $?"
```
```
               total        used        free      shared  buff/cache   available
Mem:             121           8         108           0           5         112
start: free 113.9 GiB of 121.7 GiB
    10 GiB allocated: free  103.8 GiB, allocated   10.0 GiB
    ...
   100 GiB allocated: free   12.9 GiB, allocated  100.0 GiB
   110 GiB allocated: free    6.4 GiB, allocated  110.0 GiB
[W1006 11:43:58.828679186 CUDACachingAllocator.cpp:3934] memory allocation failed with OOM on device 0 while trying to allocate 1073741824 bytes (free: 1486004224, total: 130661138432).
[W1006 11:43:59.701002891 CUDACachingAllocator.cpp:3934] memory allocation failed with OOM on device 0 while trying to allocate 1073741824 bytes (free: 1435631616, total: 130661138432).
torch.OutOfMemoryError after 118 GiB:
  CUDA out of memory. Tried to allocate 1024.00 MiB. GPU 0 has a total capacity of 121.69 GiB of which 1.33 GiB is free. Including non-PyTorch memory, this process has 118.20 GiB memory in use. Of the allocated memory 118.00 GiB is allocated by PyTorch, and 0 bytes is reserved by PyTorch but unallocated. ...
released; exiting normally
exit 0
```

So the normal path exists and is clean: with the whole 121.7 GiB visible to CUDA, allocation after allocation succeeds until **118 GiB**, then `torch.OutOfMemoryError` is raised, is catchable, and names the request, the free bytes and what PyTorch holds; after `del` and `empty_cache()` the memory is back (`free -g` shows 120 GB free afterwards). Note the "free" the OS reported before the probe, 108 GB, is the same pool: a CUDA tensor on the Spark takes host memory away, and host memory (the data loader, a second process, a Jupyter kernel) takes CUDA memory away. Repeating the batch-96 run on its own gave the clean path:

**[run on the Spark]**
```bash
python code/nvidia/memory_snapshot.py --config 100M --attn no-store --sweep 96; echo "exit $?"
```
```
[W1006 11:51:02.100442248 CUDACachingAllocator.cpp:3934] memory allocation failed with OOM on device 0 while trying to allocate 4831838208 bytes (free: 3950747648, total: 130661138432).
[W1006 11:51:04.160886795 CUDACachingAllocator.cpp:3934] memory allocation failed with OOM on device 0 while trying to allocate 4831838208 bytes (free: 1559785472, total: 130661138432).
[W1006 11:51:06.904528337 CUDACachingAllocator.cpp:3934] memory allocation failed with OOM on device 0 while trying to allocate 4831838208 bytes (free: 1525719040, total: 130661138432).
    96  OOM: CUDA out of memory. Tried to allocate 4.50 GiB. GPU 0 has a total capacity of 121.69 GiB of which 1.41 GiB is free. Incl
exit 0
```

The warnings are the allocator's retries (it frees its cached blocks and tries again, twice) before it raises. Why the first attempt printed nothing we do not know **(unverified)**; it happened once in a chain of four commands and did not recur. The practical rules for unified memory: budget for the *sum* of host and device use, keep 5–10 % of the 128 GB free, and if a process dies silently near the limit, suspect the OS rather than CUDA and check `free -g`.

What to do when it happens is Chapter 22's list, in order of cost: SDPA (free, 2.85× on this model); halve `--batch` and double `--accum` (Chapter 22.7, same update); activation checkpointing (Chapter 22.6); and watch the *floor*, not just the peak: a stored tensor like `attn_weights` or a list of per-step losses kept as device tensors (not `.item()`'d) raises the floor every step until the run dies hours in.

---

## 32.9 The fixes, measured on the 10M model

`bench_optimizations.py fixes` builds the model fresh for each variant (same seed), times 30 steps after 5 warm-up steps, and prints utilization against the matching measured GEMM reference (fp32 rows against 19.32 TFLOPS, bf16 rows against 82.87).

**[run on the Spark]**
```bash
python code/nvidia/bench_optimizations.py fixes --config 10M
```
```
config 10M on cuda: B=64, T=512, 32,768 tokens/step; 30 timed steps
  fp32, AdamW default                                 674.96 ms/step      48,548 tok/s    3.45 TFLOPS  MFU  17.9%
  bf16 autocast (baseline)                            510.88 ms/step      64,141 tok/s    4.56 TFLOPS  MFU   5.5%
  bf16 + AdamW(foreach=False)                         510.05 ms/step      64,245 tok/s    4.56 TFLOPS  MFU   5.5%
  bf16 + AdamW(fused=True)                            536.19 ms/step      61,112 tok/s    4.34 TFLOPS  MFU   5.2%
  bf16 + fused + SDPA attention                       287.10 ms/step     114,136 tok/s    8.11 TFLOPS  MFU   9.8%
  [bf16 + fused + SDPA + compile] first step incl. compile: 14.0 s
  bf16 + fused + SDPA + compile                       104.17 ms/step     314,564 tok/s   22.35 TFLOPS  MFU  27.0%
```
A second run of the same list with `--max-autotune` appended, after the first had filled inductor's cache on disk (which is why its `compile` step took 1.1 s instead of 14):

**[run on the Spark]**
```bash
python code/nvidia/bench_optimizations.py fixes --config 10M --max-autotune
```
```
  fp32, AdamW default                                 671.21 ms/step      48,819 tok/s    3.47 TFLOPS  MFU  18.0%
  bf16 autocast (baseline)                            508.84 ms/step      64,398 tok/s    4.58 TFLOPS  MFU   5.5%
  bf16 + AdamW(foreach=False)                         507.78 ms/step      64,532 tok/s    4.58 TFLOPS  MFU   5.5%
  bf16 + AdamW(fused=True)                            506.42 ms/step      64,705 tok/s    4.60 TFLOPS  MFU   5.5%
  bf16 + fused + SDPA attention                       274.50 ms/step     119,375 tok/s    8.48 TFLOPS  MFU  10.2%
  [bf16 + fused + SDPA + compile] first step incl. compile: 1.1 s
  bf16 + fused + SDPA + compile                       101.50 ms/step     322,823 tok/s   22.94 TFLOPS  MFU  27.7%
W1006 11:41:18.452000 186008 torch/_inductor/utils.py:1806] [0/0] Not enough SMs to use max_autotune_gemm mode
  [... + compile(max-autotune)] first step incl. compile: 136.3 s
  ... + compile(max-autotune)                         100.15 ms/step     327,187 tok/s   23.25 TFLOPS  MFU  28.1%
```

The two runs agree to 1–5 % on every row (the fused-AdamW row's 536 ms in the first run was noise: 506 ms here). `max-autotune` bought **1.3 %** (101.5 → 100.2 ms) for 136 s of autotuning.

| step | ms/step | tok/s | speedup over previous | cumulative |
|---|---|---|---|---|
| fp32 (Chapter 19 with `--no-bf16`) | 675 | 48.5K | | 1.00× |
| bf16 autocast (Chapter 19 default) | 511 | 64.1K | 1.32× | 1.32× |
| + `F.scaled_dot_product_attention` | 287 | 114K | 1.78× | 2.35× |
| + `torch.compile(model)` | 104 | 315K | 2.76× | **6.48×** |

**bf16 autocast: 1.32×.** Less than the 2× of "half the bytes" because, as §32.4 showed, autocast *adds* kernels: every weight is cast to bf16 on every use (the `bfloat16_copy_kernel`, 195 launches per step), and the fp32 islands (RMSNorm, softmax, the loss) cast in and out. Note that fp32 ran at 17.9 % of the *fp32* peak and bf16 at 5.5 % of the bf16 peak: the matmuls got 4× faster, everything else did not, Chapter 22.5's CPU story again.

**SDPA: 1.78×, and the biggest memory win.** `ch32_common.SDPAAttention` keeps Chapter 19's projections, RoPE and KV cache and replaces the scores / mask / softmax / `A @ v` lines by one call:

```python
out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)   # (B, H, T, Dk)
```

`enable_gqa=True` (the page requires the number of query heads to be a multiple of the number of key/value heads [from docs, same page as below]) lets the kernel read each KV head for its group of query heads, so the `repeat_interleave` copies go too; `is_causal=True` replaces the explicit mask (for decoding with a cache the class passes no mask when $T=1$, and an explicit one for a partial prefill). `test_sdpa_attention_equals_hand_written_with_and_without_cache` checks the logits agree to $10^{-5}$ with and without the cache. On the Spark the dispatcher picked the **FlashAttention** kernels: the profile of this variant (`runs_ch32/prof_10M_sdpa.txt`) shows `pytorch_flash::flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel<…>` at 9.6 ms per step where the softmax forward and backward (65 ms) and the `masked_fill` (33 ms) used to be, and `trace_stats.py` on that trace counts about 1,130 GPU operations per step from 958 launches instead of 1,255 from 1,047, with the GPU still 99.9 % busy: the step is shorter because it moves fewer bytes, not because it launches less. This is the 🧠 question answered at batch 64 × 512: the same model, the same optimizer, one attention call changed, and the step fell from 511 to 287 ms. The profile rules out the alternative that fewer launches explain it (958 versus 1,047), and it rules out reading "GPU 99.9 % busy" as "compute-bound": the GPU was busy moving the score matrix. It does not tell you the gain at a smaller batch or shorter context, where attention's share of the step is smaller; that is what the 🔬 Do block measures. The documented price [from docs](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html): the function returns only the attention output, so there are no `attn_weights` to look at (Chapter 20's tools need the hand-written version). It also "attempts to automatically select the most optimal implementation based on the inputs" among FlashAttention-2, memory-efficient attention and a plain C++ implementation, and it does not tell you which one it chose. The page gives no list of the shapes the fused kernels accept; the limits we had in mind ($D_k$ a multiple of 8, ≤ 256) are **(unverified)**. `torch.nn.attention.sdpa_kernel` restricts the choice to the backends you name, and PyTorch then warns with the reason when that fused kernel cannot run. Use it to check which one you are getting.

**`torch.compile`: 2.76× more, 14 s to pay once.** Chapter 22.8 explained what it does; here it finally runs, with the inductor backend generating Triton kernels for the GB10. The RMSNorm chain, the RoPE rotations, SwiGLU's `silu(w1 x) * w3 x`, the residual adds and the autocast casts become a few fused kernels that read each activation once. `mode="max-autotune"` additionally benchmarks several Triton matmul templates against cuBLAS for every matmul shape; inductor printed `Not enough SMs to use max_autotune_gemm mode` on the Spark (its threshold is above the GB10's 48 SMs), so only the non-GEMM autotuning applies. The compile-time pitfalls of Chapter 22.8 all apply: shapes must stay fixed (the sweep script compiles once per batch size), and `.item()` in the model is a graph break.

**Fused and foreach AdamW: real, but invisible here.** Three implementations exist (https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html): the per-tensor loop (`foreach=False`), `foreach=True` (the default on CUDA, "we will attempt defaulting to the foreach implementation when the tensors are all on CUDA" [from docs]: one kernel per *operation* over the whole parameter list), and `fused=True` (one kernel does the whole update). The step-level table cannot see them: the optimizer is 3.5 ms of a 511 ms step (`5_optimizer` in §32.4), and the 5 % swing between the fused and foreach rows is run-to-run noise at that scale. Timing `opt.step()` alone shows what they do:

**[run on the Spark]**
```bash
python code/nvidia/bench_optimizations.py optimizer --config 100M --steps 20
python code/nvidia/bench_optimizations.py optimizer --config 10M --steps 50
```
```
config 100M on cuda: AdamW step alone over 75,596,544 parameters (20 timed steps)
  AdamW(foreach=False): one kernel per tensor per op     16.936 ms/step     71.4 GB/s of state traffic (16 B/param read+write)
  AdamW(foreach=True): default on CUDA                   28.727 ms/step     42.1 GB/s of state traffic (16 B/param read+write)
  AdamW(fused=True)                                      10.025 ms/step    120.7 GB/s of state traffic (16 B/param read+write)
config 10M on cuda: AdamW step alone over 9,482,112 parameters (50 timed steps)
  AdamW(foreach=False): one kernel per tensor per op      2.072 ms/step     73.2 GB/s of state traffic (16 B/param read+write)
  AdamW(foreach=True): default on CUDA                    3.535 ms/step     42.9 GB/s of state traffic (16 B/param read+write)
  AdamW(fused=True)                                       1.246 ms/step    121.8 GB/s of state traffic (16 B/param read+write)
```

Fused is 1.7× faster than the loop and 2.9× faster than foreach, and on this machine with this PyTorch the foreach default is the *slowest* of the three (we report it; we did not find out why). The "GB/s" column is the state traffic the update implies at 16 B/param read and written; the fused kernel moves it at 121 GB/s, 44 % of the bus. When does it matter? When the optimizer is a visible slice: a big model at a small batch. For a 7B model (112 GB of state, Chapter 22.2) the fused step would take about a second and the foreach one three, against a per-step compute of several seconds. Use `fused=True`; it also needs fewer launches, which helps the 1.1M regime.

**Bigger batch and gradient accumulation.** For the 10M model, §32.2's sweep already answered: nothing, tok/s is flat from batch 8. Gradient accumulation never raises throughput; it only buys the effective batch of Chapter 22.7 within a memory budget.

---

## 32.10 Data loading and sync points

**Does the data path matter?** For Chapter 19's setup, the training split is a 35,686-element int64 tensor and a batch is 64 random windows. Three ways to deliver it: Chapter 19's (a Python loop of slices, `torch.stack`, then `.to(device)`, which copies from pageable host memory and blocks until done); pinned host memory with `non_blocking=True`, which lets the copy overlap with GPU work (https://docs.pytorch.org/docs/stable/notes/cuda.html, "Use pinned memory buffers"); or keeping the token tensor on the GPU and gathering the windows there with one indexing kernel (`get_batch_device`).

**[run on the Spark]**
```bash
python code/nvidia/bench_optimizations.py data --config 10M
```
```
config 10M on cuda: B=64, T=512; data path for an in-memory token tensor (train = 35,686 int64 tokens)
  cpu stack + .to(device) (Chapter 19)                507.61 ms/step      64,554 tok/s    4.59 TFLOPS  MFU   5.5%
  pinned + non_blocking=True                          507.77 ms/step      64,534 tok/s    4.59 TFLOPS  MFU   5.5%
  token tensor on device, one gather                  508.50 ms/step      64,440 tok/s    4.58 TFLOPS  MFU   5.5%
  get_batch_cpu + .to(cuda) alone: 0.44 ms
```

Identical to 0.2 %, because the data step costs **0.44 ms** of a 508 ms step. That is the general rule: time the loader alone before optimizing it. Where it does matter is a real pipeline (tokenizing text on the fly, decoding images, reading from disk), and then the tools are `DataLoader(num_workers=…, pin_memory=True, persistent_workers=True)` [from docs](https://docs.pytorch.org/docs/stable/data.html) so the work happens in other processes while the GPU runs the previous batch, a `record_function("data")` span to see it in the profile, and a prefetch of the next batch on a side stream (Chapter 31) if the copy itself shows up.

**Sync points.** `loss.item()` makes the CPU wait until the GPU has finished everything queued so far, then copies four bytes. Chapter 19's loop calls it every step (for the log line); `train_gpu.py` does too. In a GPU-bound loop that wait is already there in disguise (the launch queue is full, §32.5), so it costs nothing; in an overhead-bound loop it drains the queue the CPU had just managed to fill, and the GPU then idles while the CPU launches the next step from zero.

**[run on the Spark]**
```bash
python code/nvidia/bench_optimizations.py sync --config 1.1M --steps 100 --warmup 10
python code/nvidia/bench_optimizations.py sync --config 10M --steps 50
```
```
config 1.1M on cuda: B=32, T=128; host syncs in the loop (100 steps)
  loss.item() every step (Chapter 19 loop)             11.23 ms/step     364,584 tok/s    2.88 TFLOPS  MFU   3.5%
  loss.item() every 50 steps                            9.82 ms/step     416,981 tok/s    3.30 TFLOPS  MFU   4.0%
  never (keep loss on device, log a running sum)        9.83 ms/step     416,759 tok/s    3.29 TFLOPS  MFU   4.0%
config 10M on cuda: B=64, T=512; host syncs in the loop (50 steps)
  loss.item() every step (Chapter 19 loop)            509.15 ms/step      64,358 tok/s    4.57 TFLOPS  MFU   5.5%
  loss.item() every 50 steps                          508.34 ms/step      64,461 tok/s    4.58 TFLOPS  MFU   5.5%
  never (keep loss on device, log a running sum)      508.94 ms/step      64,385 tok/s      4.57 TFLOPS  MFU   5.5%
```

**14 % for the 1.1M model, 0 % for the 10M one**, exactly as the regimes predict. The fix is cheap: accumulate the loss into a device tensor (`running.add_(loss)`) and call `.item()` on it when you log. Other hidden syncs to know: `print(tensor)`, `tensor.cpu()`, `tensor.tolist()`, `if loss.isnan():` (a boolean of a device tensor), `torch.nn.utils.clip_grad_norm_(..., error_if_nonfinite=True)`, and any `torch.cuda.synchronize()` you left in from timing.

---

## 32.11 CUDA graphs for the overhead-bound model

The 1.1M model launches 1,255 kernels per step at 3 µs of CPU each and runs them for 7.7 µs each. Two ways to attack that: launch *fewer* kernels (fusion: `torch.compile`), or make launching *free* by recording the whole step's kernel sequence once as a **CUDA graph** and replaying it with a single `cudaGraphLaunch` (it removes the per-kernel launch cost Chapter 31 §31.4 measured). PyTorch exposes both: `torch.compile(model, mode="reduce-overhead")` wraps the compiled graphs in CUDA graphs automatically ("reduces the overhead of python with CUDA graphs, useful for small batches" [from docs](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)), and `torch.cuda.CUDAGraph` lets you capture any sequence yourself, following the "whole-network capture" recipe of the CUDA semantics notes (https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs): warm up on a side stream, then capture the forward, loss, backward and optimizer step with static input tensors, and on each step `copy_` new data into those tensors and `replay()`. The constraints follow from "replay the same kernels with the same pointers": fixed shapes, no host syncs or CPU-side control flow inside (those three are the notes' own list), an optimizer built with `capturable=True` and (if the learning rate changes) a tensor `lr` that you `.fill_()` between replays. The last two come from the optimizer page, not the notes: `capturable` says "whether this instance is safe to capture in a graph", and a tensor `lr` needs `fused=True` or `capturable=True` [from docs](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html). `cmd_graphs` in `bench_optimizations.py` does all four variants:

**[run on the Spark]**
```bash
python code/nvidia/bench_optimizations.py graphs --config 1.1M --steps 100 --warmup 10
```
```
config 1.1M: B=32, T=128, 4,096 tokens/step; 100 timed steps
  eager (bf16, fused AdamW)                            12.22 ms/step     335,115 tok/s    2.65 TFLOPS  MFU   3.2%
  [compile mode=default] first step incl. compile: 12.1 s
  torch.compile(model, mode=default)                    6.63 ms/step     617,575 tok/s    4.88 TFLOPS  MFU   5.9%
  [compile mode=reduce-overhead] first step incl. compile: 5.9 s
  torch.compile(model, mode=reduce-overhead)            4.84 ms/step     845,645 tok/s    6.68 TFLOPS  MFU   8.1%
  [CUDAGraph] capture of forward+loss+backward+clip+AdamW: 0.04 s
  torch.cuda.CUDAGraph (whole step)                     9.26 ms/step     442,208 tok/s    3.50 TFLOPS  MFU   4.2%
  (loss after replays: 2.059; lr tensor 1.0e-03 can be .fill_()'d between replays)
  speedups vs eager: eager 1.00x, torch.compile 1.84x, torch.compile 2.52x, torch.cuda.CUDAGraph 1.32x
```

| variant | ms/step | what it removed |
|---|---|---|
| eager | 12.22 | |
| hand-captured `CUDAGraph` of the whole step | 9.26 (1.32×) | the launch gaps; the 1,255 kernels are unchanged, and each still has its fixed cost on the GPU |
| `torch.compile` | 6.63 (1.84×) | most of the kernels (fusion), launches still eager |
| `torch.compile(mode="reduce-overhead")` | **4.84 (2.52×)** | both: fewer kernels, launched as one graph |

The hand-captured graph is the cleanest demonstration of what launch overhead was: 3 ms of a 12 ms step, nothing else changed. (The second compile was faster because the first had warmed inductor's on-disk cache.) At 4.84 ms per 4,096 tokens the 1.1M model runs at 846K tok/s, 2.6× the eager batch-32 figure of §32.2 (2.2× its eager best, batch 64); Chapter 22.5's estimate for this row was 790K at 5 % MFU, and we are at 8.1 %.

---

## 32.12 Inference profiling

Generation is a different workload: one token per step at batch 1 means every matrix is multiplied by a single vector, $2N$ FLOPs for $2N$ bytes read, so the arithmetic intensity is 1 and decoding is **bandwidth-bound** at best, and *launch-bound* when the model is small (Chapter 22.11). `bench_inference.py` casts the model to bf16 (one decode step then reads 2 bytes per parameter), decodes greedily, synchronizes around every timing, and reports bytes read per decode step (weights, plus the KV cache so far for every sequence) divided by the measured step time as an achieved bandwidth against 273 GB/s.

**The KV cache on the GPU.** Chapter 19 Step 10 measured 2.8× on the CPU.

**[run on the Spark]**
```bash
python code/nvidia/bench_inference.py cache --config 1.1M
python code/nvidia/bench_inference.py cache --config 10M
```
```
config 1.1M on cuda: 1,120,896 params, bf16, batch 1, 256 new tokens, max_seq_len 128 (Chapter 19 Step 7 restarts the window at that length)
  cache=False 256 tokens in  0.504 s (   508.3 tok/s,   1.97 ms/token)
  cache=True  256 tokens in  0.462 s (   554.5 tok/s,   1.80 ms/token)
  same tokens: True; speedup 1.09x (Chapter 19 Step 10 measured 2.8x on the CPU)
config 10M on cuda: 9,482,112 params, bf16, batch 1, 256 new tokens, max_seq_len 512 (...)
  cache=False 256 tokens in  0.493 s (   518.9 tok/s,   1.93 ms/token)
  cache=True  256 tokens in  0.469 s (   546.0 tok/s,   1.83 ms/token)
  same tokens: True; speedup 1.05x (Chapter 19 Step 10 measured 2.8x on the CPU)
```

**1.05–1.09×**, and the two models decode at the same speed although one is eight times bigger. Both facts say the same thing: a decode step here is about 200 kernel launches (6 blocks × ~30 operators, plus sampling) at ~9 µs each, 1.8 ms, regardless of what the kernels do. Recomputing 128 or 512 tokens of context instead of 1 costs the GPU nothing it can notice, so the cache cannot show its $O(T)$ vs $O(T^2)$ advantage. On the CPU every operator was expensive, so the cache's work saving showed; on the GPU it will show only once the kernels are bigger than their launches, which is the next table.

**Tokens per second versus batch.** Prompt of 64 tokens, 128 new tokens, the KV cache on:

**[run on the Spark]**
```bash
python code/nvidia/bench_inference.py batch --config 10M --batches 1,4,16,64,256,1024 --new 128
```
```
config 10M on cuda: 9,482,112 params = 0.019 GB bf16; KV cache 3.1 KB/token; prompt 64 tokens, 128 new tokens; bandwidth ceiling at batch 1 = 14,396 tok/s (273 GB/s / weights)
 batch  prefill ms  ms/decode step  tok/s (all seqs)  bytes read/step     GB/s  % of 273
     1        2.20           1.836               545         0.019 GB     10.5      3.9%
     4        2.09           1.864             2,146         0.021 GB     11.0      4.0%
    16        2.11           1.886             8,484         0.025 GB     13.4      4.9%
    64        5.31           1.943            32,942         0.044 GB     22.7      8.3%
   256       29.66           4.506            56,818         0.120 GB     26.6      9.7%
  1024      141.01          16.944            60,435         0.422 GB     24.9      9.1%
```

From batch 1 to 64 the decode step costs the same **1.84–1.94 ms** and the throughput grows 60×: batching is free until the GPU has something to do. By batch 1,024 the step is 17 ms and tok/s saturate at 60K, with the model reading only 25 GB/s: a 19 MB model cannot make a 273 GB/s bus the bottleneck; it is still launches plus, at large batch, the hand-written attention over a growing cache (`torch.cat` per step per layer, Chapter 22.11's "the opposite of paged attention").

**The bandwidth regime, made visible.** To see Chapter 22.11's ceiling you need a model whose weights take longer to read than 200 launches take to issue. `--config 7B-shape` builds a Llama-2-7B-shaped model ($d = 4096$, 32 blocks, 32 heads, $d_\text{ff} = 11008$; 6.48B parameters, 12.95 GB in bf16) with random weights, directly on the GPU (the timing does not depend on the values):

**[run on the Spark]**
```bash
python code/nvidia/bench_inference.py batch --config 7B-shape --batches 1,4,16 --new 32 --prompt-len 32
```
```
config 7B-shape on cuda: 6,476,697,600 params = 12.953 GB bf16; KV cache 524.3 KB/token; prompt 32 tokens, 32 new tokens; bandwidth ceiling at batch 1 = 21 tok/s (273 GB/s / weights)
 batch  prefill ms  ms/decode step  tok/s (all seqs)  bytes read/step     GB/s  % of 273
     1       66.61          70.497                14        12.979 GB    184.1     67.4%
     4      102.07          65.321                61        13.054 GB    199.8     73.2%
    16      131.11          68.435               234        13.356 GB    195.2     71.5%
```

**14 tokens per second at batch 1**, against the ceiling of 21 that Chapter 22.11 computed from the vendor's 273 GB/s (it said 19.5 tok/s for a 14 GB model); the decode step reads 13 GB in 70.5 ms, **184 GB/s, 67 % of the vendor's number**, with the Chapter 19 code and no tuning. And batch 16 costs the *same* 68 ms per step for 16× the tokens, 234 tok/s: the weights are read once per step whatever the batch, which is why serving systems batch (Chapter 22.11) and why the KV cache, the only per-sequence bytes, is what they manage so carefully. The prefill of 32 tokens costs about one decode step, as the arithmetic says it should (32 vectors instead of 1 through the same 13 GB).

**`torch.compile` for decoding.** The cache grows by one token per step, so every step has a new shape; `dynamic=True` asks inductor to compile symbolic-shape kernels, and the default (`dynamic=None`) compiles the first shape statically, notices the second, and recompiles dynamically ("we automatically detect if dynamism has occurred and compile a more dynamic kernel upon recompile" [from docs](https://docs.pytorch.org/docs/stable/generated/torch.compile.html); Chapter 22.8's trap, handled):

**[run on the Spark]**
```bash
python code/nvidia/bench_inference.py compile --config 10M --new 128
```
```
config 10M on cuda: batch 1, prompt 64, 128 new tokens
  eager:                         0.234 s  (   547.6 tok/s)
  torch.compile(dynamic=None ): first call   12.4 s, then  0.079 s (  1615.3 tok/s), unique graphs 3
  torch.compile(dynamic=True ): first call   17.2 s, then  0.083 s (  1536.3 tok/s), unique graphs 6
```

**2.95×** on the launch-bound 10M decode (548 → 1,615 tok/s), three compiled graphs in total (prefill, the first decode step, the dynamic one), and a 12 s first call. `mode="reduce-overhead"` would add CUDA graphs, but a cache that `torch.cat`s itself to a new size each step defeats graph replay (every shape needs its own graph), which is why production decoders pre-allocate a static cache and write into it, so that one graph serves every step. That, with paged KV caches, continuous batching and fused kernels for everything above, is what Chapter 33's serving stacks (vLLM, TensorRT-LLM) provide; this section is the measurement that tells you what they are buying you.

---

## 32.13 The order to try things

`code/nvidia/optimize_checklist.md` is the full list with the measurement that proves each item. Condensed, with the numbers of this chapter:

| # | measure first | if you see | do | measured here |
|---|---|---|---|---|
| 1 | tok/s at batch B and 2B | tok/s doubles | bigger batch | 1.1M: 3.7× from batch 8 to 32 |
| 2 | MFU vs bf16 peak; GPU busy % and kernels/step from the trace | busy < 70 %, thousands of 5 µs kernels | remove `.item()`s; `torch.compile`; `mode="reduce-overhead"` | 1.1M: 12.2 → 4.84 ms (2.52×) |
| 3 | kernel categories from `trace_stats.py` | GEMM < 50 % of kernel time | bf16 autocast | 10M: 675 → 511 ms |
| 4 | `softmax_*` and `masked_fill` kernels present | | `F.scaled_dot_product_attention` | 511 → 287 ms; 2.85× less activation memory |
| 5 | `copy/cast` and element-wise categories large | | `torch.compile(model)` | 287 → 104 ms; 14 s compile |
| 6 | `5_optimizer` phase visible | big model, small batch | `AdamW(fused=True)` | 2.9× on the optimizer step, invisible at 10M |
| 7 | `memory_allocated()` after `opt.step()` > 16 B/param | a kept tensor | find it in memory_viz; drop it | 2.4 GB (10M), 38.6 GB (100M) |
| 8 | peak per step | OOM | SDPA, `--accum`, checkpointing | 100M batch 128: 69.7 GB with SDPA |
| 9 | data step timed alone | > 5 % of the step | workers, pinned + `non_blocking`, prefetch | 0.44 ms of 508: nothing |
| 10 | decode ms/step vs batch | flat | batch; `torch.compile(dynamic=True)`; a serving stack (Chapter 33) | 10M: 60× free throughput; compile 2.95× |

**Before and after, the 10M model:** 675 ms (fp32, Chapter 19 code) → 104 ms per 32,768-token step, 48.5K → 315K tok/s, 17.9 % of the measured fp32 reference → 27.0 % of this run’s measured bf16 reference, with the same mathematics and the same loss curve; the 100M model's batch-128 run goes from "does not fit" to 70 GB. Chapter 22.12's 10M plan (190M tokens) projects to about 10 minutes at 315K tok/s, versus about 50 minutes at the canonical eager 63.5K tok/s.

---

## 32.14 Troubleshooting

| symptom | cause | fix |
|---|---|---|
| Profiled step is 2× slower than unprofiled | CPU-side recording of every operator; worst for launch-bound models | use `schedule()` with few active steps; trust GPU-side numbers; compare tok/s *unprofiled* |
| `.pt.trace.json` is hundreds of MB; Perfetto hangs | too many active steps, or `with_stack` / `record_shapes` on a long window | `active=1..3`; `with_stack` only once; `trace_stats.py` for numbers without a browser |
| `CUPTI_ERROR_…` / "CUPTI initialization failed" / no CUDA rows in the table | another profiler is attached to the process (nsys and torch.profiler both use CUPTI; only one may own it), or a toolkit/driver mismatch | one profiler at a time; `python -c "import torch; print(torch.version.cuda)"` must be ≤ the driver's CUDA version (13.0 ≤ 13.2 here) |
| `record_function` label shows `3_backward` with 0 CUDA time | backward kernels are launched by autograd's thread outside the Python span | read `nvtx_sum` in nsys, or `trace_stats.py --by-line` |
| `nsys`: `CPU Profiling Environment: Fail`, `perf_event_open syscall: Fail` | kernel `perf_event_paranoid = 4`; needs an admin to lower it | `--sample=none --cpuctxsw=none`; CUDA and NVTX tracing still work |
| `nsys` report is huge / the run is 10× slower under nsys | tracing from process start, including library loading | `--capture-range=cudaProfilerApi` + `cudaProfilerStart/Stop` around a few steps; `--trace=cuda,nvtx` only |
| `ncu`: `ERR_NVGPUCTRPERM` | `RmProfilingAdminOnly: 1` | an admin sets `options nvidia NVreg_RestrictProfilingToAdminUsers=0` in `/etc/modprobe.d/` and reboots [from docs]; until then, no `ncu` |
| `ncu` profiles nothing: `No kernels were profiled` | `--kernel-name` regex did not match the mangled name (CUTLASS kernels are called `Kernel2`) | run once without a filter and `--launch-count 5`, read "Available Kernels" |
| memory_viz shows an empty page or "could not load" | the snapshot was dumped before any allocation, or the browser blocked a 1 GB file | record 2–3 steps with `max_entries`; dump after `synchronize()`; keep snapshots small |
| `_record_memory_history` has no effect | called after the tensors of interest were allocated, or on CPU | call it before building the model if you want the weights in the timeline; it is CUDA-only |
| `torch.OutOfMemoryError` with plenty of memory "reserved" | fragmentation: the allocator holds blocks of the wrong sizes | `torch.cuda.empty_cache()` between phases; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| Process disappears with no traceback near the memory limit | probably the OS, not CUDA, ran out of the unified pool (unverified, §32.8) | leave headroom; watch `free -g` as well as `max_memory_allocated` |
| `torch.compile` recompiles every step ("recompile" in logs), slow decode | changing shapes (a growing KV cache, variable batch) | `dynamic=True`, or static shapes (pre-allocated cache, fixed batch); `torch._dynamo.config.recompile_limit` (default 8 in torch 2.15; `cache_size_limit` is its old name and still works as an alias **[run here]**) |
| `CUDAGraph` capture fails: "operation not permitted when stream is capturing" | a sync, a CPU-side `.item()`, or an allocation pattern the capture cannot record | warm up on a side stream; `capturable=True` on the optimizer; no host syncs inside |

---

## 32.15 Run it

On the Spark, with the lock (everything below is a few seconds to two minutes each):

```bash
cd ~/file.transformer && export PYTHONPATH=code/nvidia
flock .gpu.lock python code/train_gpu.py --bench-matmul
flock .gpu.lock python code/nvidia/bench_optimizations.py sweep --config 1.1M --batches 8,16,32,64,128
flock .gpu.lock python code/nvidia/profile_train.py --config 10M --out work/chapters/ch32/prof_10M
flock .gpu.lock python code/nvidia/profile_train.py --config 10M --with-stack --out work/chapters/ch32/prof_10M_stack
python code/nvidia/trace_stats.py work/chapters/ch32/prof_10M/*.pt.trace.json
python code/nvidia/trace_stats.py work/chapters/ch32/prof_10M_stack/*.pt.trace.json --by-line
flock .gpu.lock env CH32_NVTX=1 nsys profile --stats=true --sample=none --cpuctxsw=none --trace=cuda,nvtx -o work/chapters/ch32/nsys_10M \
    python code/nvidia/bench_optimizations.py sweep --config 10M --batches 64 --steps 20 --warmup 3
flock .gpu.lock python code/nvidia/memory_snapshot.py --config 10M --out work/chapters/ch32/mem_10M.pickle
flock .gpu.lock python code/nvidia/memory_snapshot.py --config 100M --attn sdpa --sweep 8,16,32,64,128
flock .gpu.lock python code/nvidia/bench_optimizations.py fixes --config 10M
flock .gpu.lock python code/nvidia/bench_optimizations.py graphs --config 1.1M --steps 100 --warmup 10
flock .gpu.lock python code/nvidia/bench_inference.py batch --config 7B-shape --batches 1,4,16 --new 32 --prompt-len 32
```

On the CPU, everything runs with `--device cpu` (the profiler records CPU activities only, `memory_snapshot.py` prints `needs CUDA`, the CUDA-graph and fused-optimizer variants are skipped, and `torch.compile` fails on this machine for Chapter 22.8's reason), and the tests take a few seconds:

```bash
OMP_NUM_THREADS=4 python code/nvidia/profile_train.py --config 1.1M --device cpu --batch 8 --out /tmp/prof_cpu
OMP_NUM_THREADS=4 python -m pytest code/nvidia/test_profiling.py -q
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

```
7 passed in 4.93s
```

The tests: the FLOP count of §32.2 against Chapter 22.5 (7,905,024 per token), SDPA attention against the hand-written one with and without the KV cache ($10^{-5}$), the on-device batch gather, that `train_step` reduces the loss and returns a device tensor, that `profile_train.py` on CPU writes a Chrome trace containing the `3_backward` span, the `needs CUDA` fallback, and the 10M preset's parameter count (9,482,112).

---

### 🔬 Do: an experiment, end to end

**Research move: an ablation of one component, with a noise threshold declared in advance.** Change exactly one thing in a complete training step (the attention implementation), keep everything else identical, and decide before running how big a difference must be to count, using the noise level this chapter measured (10 % for the 10M model).

**Question and hypotheses.** Does the attention implementation change the cost of a complete training step while computing the same function? (H0) The two implementations agree numerically: fp32 logits within an absolute and relative tolerance of `2e-5`. (H1) SDPA lowers median complete-step latency by at least 10 % in every run, and (H2) lowers peak allocated memory.

**Design.** The driver reuses `ch32_common`'s model builder, `use_no_store`, `use_sdpa`, `make_opt`, `train_step` and synchronized `time_steps`. The 10M preset runs at batch 8, length 256 (2,048 tokens per step). Seed 0 fixes the weights and one paper-text batch; both arms start from the same weights and a fresh AdamW. The baseline already avoids keeping attention maps alive, so the comparison is not against an accidental leak. Each run: the fp32 equality check, then bf16 training with three warm-up and ten timed updates, three repetitions, the middle one in reversed arm order. You run the driver **three times**. **Metrics:** median step ms, tokens/s = 2,048 ÷ step time, peak allocated MiB, last training loss. **Variance source:** the min–max over three repetitions inside a run, and the spread of the three runs' medians. **Reference:** the author's run below; for scale, Chapter 28's canonical eager rate for the same 10M model at batch 64 × 512 is 63.5K tok/s and §32.9 reached about 315K with SDPA and compile, a different shape and timing window, so do not compare your numbers to those directly.

Check `nvidia-smi` and `uptime`; wait if another GPU job is active. From the repository root on the Spark (well under a minute per run):

```bash
for r in 1 2 3; do
  OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 flock ~/file.transformer/.gpu.lock timeout 300 \
    .venv/bin/python code/research/experiments/ch32_attention.py --device cuda --out work/chapters/ch32/repeat0$r
done
grep -H "fp32_max\|no-store\|sdpa" work/chapters/ch32/repeat0*/raw.txt
```

Each run needs a new directory (the default holds the author's reference). For CPU practice, add `--smoke` and an `--out` under `work/chapters/ch32/extra/`; see the [driver guide](../code/research/experiments/README.md).

| Run | No-store median ms (min–max) | SDPA median ms (min–max) | Latency reduction | tok/s no-store / SDPA | Peak MiB no-store / SDPA |
|---|---|---|---|---|---|
| repeat01–03 | ___ | ___ | ___ % | ___ | ___ |
| median of runs (range) | | | ___ % (___–___) | | |

**[run on the Spark]** Author's reference, 2026-10-06, `example-gpu-host`; NVIDIA GB10, torch 2.14.1+cu130 (`runs/research/reference/ch32/reference/raw.txt`):

```text
device=cuda params=9482112 B=8 T=256 bf16=True seed=0
fp32_max_abs_logit_diff=1.907e-06
arm median_ms min_ms max_ms last_loss peak_MiB
no-store 19.441 19.390 19.765 3.162678 581.6
sdpa 14.943 14.891 14.946 3.162261 468.6
```

Derived from it: latency reduction 1 − 14.943/19.441 = 23.1 % (a 1.30× speedup); throughput 105.3K → 137.1K tok/s; peak memory reduction 19.4 %. Compare §32.9's 44 % reduction (511 → 287 ms) at batch 64 × 512: with a shorter context, attention is a smaller part of the step, so the same change saves less.

**What would change your mind.** H0 failing (logits differ beyond `2e-5`) stops the experiment: investigate the semantics before timing anything. H1 fails if any run's reduction is below 10 % or the two arms' min–max ranges overlap; then the attention change is within this chapter's noise at this shape. H2 fails if peak memory does not fall. **What this does not show:** which SDPA backend ran (§32.9's profile showed FlashAttention at batch 64; this driver does not trace it), convergence equivalence (one fixed batch, ten updates; matching final losses are not a learning experiment), or the effect at other shapes. Peak MiB is allocator-tracked tensor memory, not all process memory.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** Measured output from the new reference folder (local/historical artifact omitted); 0.1875 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
32-trial1 (exit 0):
device=cuda params=9482112 B=8 T=256 bf16=True seed=0
fp32_max_abs_logit_diff=1.907e-06
arm median_ms min_ms max_ms last_loss peak_MiB
no-store 19.458 19.448 19.486 3.162678 581.6
sdpa 14.866 14.835 14.874 3.162261 468.6
32-trial2 (exit 0):
device=cuda params=9482112 B=8 T=256 bf16=True seed=0
fp32_max_abs_logit_diff=1.907e-06
arm median_ms min_ms max_ms last_loss peak_MiB
no-store 19.449 19.435 19.462 3.162678 581.6
sdpa 14.899 14.884 14.918 3.162261 468.6
32-trial3 (exit 0):
device=cuda params=9482112 B=8 T=256 bf16=True seed=0
fp32_max_abs_logit_diff=1.907e-06
arm median_ms min_ms max_ms last_loss peak_MiB
no-store 19.505 19.390 19.569 3.162678 581.6
sdpa 14.795 14.793 14.817 3.162261 468.6
```

### 🛠 Build: the artefact

Your artefact is the **measurement table** `work/chapters/ch32/results.md`: one row per run (`repeat01`–`repeat03`) with both arms' medians and ranges, the reduction, tokens/s, peak MiB and final losses, the fp32 agreement, a median-and-range row, and a reference column (the author's run, and §32.9's 511 → 287 ms at a different shape, labelled as such). State the measurement boundary in the caption: warm-up excluded, ten timed updates, B8 × T256, bf16, complete step including optimizer. Add a diagram of where explicit attention's intermediates live, and circle the parts of the step SDPA does not touch. Compare with `runs/research/reference/ch32/reference/` (local/historical artifact omitted); do not copy it.

**Done when** this prints `ch32 done` (it fails on a fresh clone, which contains only the author's `reference/` and the README):

```bash
test -f work/chapters/ch32/repeat03/result.json && grep -q "repeat03" work/chapters/ch32/results.md \
  && grep -qi "tok/s" work/chapters/ch32/results.md \
  && grep -Eq "^Prediction score: (hit|near|miss)" work/chapters/ch32/log.md && echo "ch32 done"
```

### 🗣 Speak: explain it out loud

Record two minutes from this skeleton:

- **Claim:** “At batch 8 × 256, replacing explicit attention with SDPA cut the complete training step by ___ % and peak memory by ___ %.”
- **Why:** “Explicit attention writes and rereads the score and probability matrices; the fused kernel keeps them in on-chip memory, so the step moves fewer bytes.”
- **Evidence:** “Three runs, medians ___ and ___ ms, non-overlapping ranges; logits agreed to ___ in fp32.”
- **Caveat:** “One shape, one fixed batch; at batch 64 × 512 the same change saved 44 %, so the gain depends on attention's share of the step.”

**Whiteboard:** sketch explicit attention's saved intermediates beside a tiled implementation, then circle the portions of a training step this substitution does not accelerate (feed-forward, norms, optimizer, casts).

**Model abstract (150 words):** use this measured reference to check scope; write your own abstract from your runs before requesting feedback.

We compared explicit attention without retained attention maps against scaled dot product attention in the chapter's lab GPT on an NVIDIA GB10. The model contained 9482112 parameters and processed batches of eight sequences with length 256. Before training, fp32 logits differed by at most 1.907e-06. With bf16 autocast, median complete-step latency across three repeats was 19.441 milliseconds for explicit attention and 14.943 milliseconds for SDPA. Peak allocated memory was 581.6 and 468.6 MiB, respectively. Both arms began from identical weights, used one fixed batch and fresh optimizer state, and excluded three warmup updates from ten-update timings. Final training losses were 3.162678 and 3.162261. The observations support a performance improvement for this workload without a large loss discrepancy. They do not establish identical convergence, identify the selected kernel backend, or predict results at other shapes. Independent data and longer matched training would test whether the practical benefit persists beyond this benchmark.

**The senior researcher's follow-up question:** “You saved 23 % here and the chapter saved 44 % at a longer context. Can you predict the saving at length 1,024 before you measure it?” *A good answer models the step as attention time plus everything else, estimates attention's share from a profile at one shape (or from the two measured points), scales the attention part with $T^2$ and the rest with $T$, and states the prediction and its uncertainty before running; a model that cannot predict the third point is not yet an explanation.* Two more: “Why not optimize AdamW first?” *Measure its share; a 3.5 ms optimizer cannot explain a large step change.* “Does SDPA imply FlashAttention ran?” *No; trace the backend before naming the kernel.*

### 📓 Act: the researcher's log

Create `work/chapters/ch32/log.md` from the [research log template](../code/research/research_log_template.md): **date / question / prediction / setup / result / interpretation / surprise / prediction score / decision / next experiment**. Link the three `raw.txt` files, your table, abstract and recording.

**Score the prediction** on its own line: `Prediction score: hit — ...`, `near — ...` or `miss — ...`. Criterion: **hit** if your predicted latency reduction (a) is within 5 percentage points of the measured median *and* your memory prediction (b) has the right direction and is within 10 points; **near** if the directions are right but a magnitude missed; **miss** if you predicted no gain or a slowdown. Explain without rewriting the prediction. State one next experiment with a stopping condition (for example the length-1,024 prediction above: write the number first, then one locked run).

**Spaced practice:** redraw the whiteboard tomorrow and next week without notes; revisit your weakest critique dimension when re-scoring the five skills monthly ([mentor loop](../MENTOR.md)).

**Open questions:**

- How do we trade inference throughput against per-request latency? [Chapter 33](33_nvidia_ai_frameworks.md).
- When does numerical agreement of logits need a task-level test as well? [Chapter 40](40_numerics_and_mixed_precision.md).
- Which backend did SDPA select at batch 8, and does it change with length? [§32.7](#327-nsight-systems-and-nsight-compute)'s tools answer it.

**Submit for critique:** render the fixed prompt with your files and paste it, with the [rubric](../code/research/rubric.md), into Claude or Codex; include the raw evidence:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch32/log.md ABSTRACT=work/chapters/ch32/abstract.md \
  RESULTS=work/chapters/ch32/results.md RAW=work/chapters/ch32/repeat01/raw.txt \
  > work/chapters/ch32/critique_prompt.txt
```

Save the critique in your log. After the protocol's reflection interval, record **agree / disagree with evidence / next step**, then revise the weakest part.

## ✅ Check yourself

1. A training step's time does not change when you double the batch. Which regime is it in, and which two fixes apply? *(Overhead-bound: the GPU finishes each kernel before the CPU launches the next. Fewer launches (`torch.compile`, CUDA graphs via `mode="reduce-overhead"`) and more work per launch (bigger batch); the 1.1M model went from 12.2 to 4.84 ms.)*
2. In the 10M profile the per-call cost of `cudaLaunchKernel` was 52 µs instead of 3 µs. Is the CPU slow? *(No. The launch queue is full and the call blocks until the GPU frees a slot. It is the signature of a GPU-bound step; the GPU row in the trace is 100 % busy.)*
3. `aten::mm` is not in the top 15 of the 10M table, yet Chapter 22's $6ND$ counts only matmuls. Reconcile. *(The GEMMs are 15.8 % of kernel time; element-wise kernels, casts and the fp32 softmax are 80 %. They do few FLOPs per byte and the step is limited by the 273 GB/s bus, so MFU is 5.5 %. Fixes that remove bytes (SDPA, compile) gave 4.9× without changing a FLOP.)*
4. Why does the `3_backward` label show 0 CUDA time in `torch.profiler`'s table, and where do you read it instead? *(Autograd launches backward kernels from its own thread, outside the Python `record_function` span. nsys's `nvtx_sum` (303 ms of 511) or `trace_stats.py --by-line`, which follows the operators' sequence numbers to the forward call.)*
5. After `opt.step()` and `zero_grad(set_to_none=True)`, `memory_allocated()` for the 10M model was 2.60 GB. What should it be, and what was the rest? *(Weights plus Adam's two moments, 12 B/param = 0.11 GB. The rest, 2.42 GB, was six stored fp32 `attn_weights` of shape (64, 6, 512, 512) from Chapter 19 Step 3; removing the attribute gave 0.18 GB.)*
6. Chapter 22.3's bf16 factor was 0.65; on the GPU the 100M model used 1.10× the fp32 count. Why, and what fixed it? *(CUDA autocast runs softmax in fp32, saving 4-byte attention rows, then saves a bf16 copy of them for `A @ v`: 6 bytes per entry on the term that dominates at $T=1024$. SDPA never materializes the rows: 1,493 → 523 KB/token, and batch 128 fits in 70 GB.)*
7. A 7B-shaped model decoded at 14 tok/s at batch 1 and 234 tok/s at batch 16, with the same 68–70 ms per step. What bound it, and what would a 4-bit version do? *(Memory bandwidth: each step reads the 13 GB of weights once, 184 GB/s achieved against 273 GB/s. A 3.5 GB int4 model would be read in a quarter of the time, so about 4× the tokens per second at batch 1 (Chapter 22.11's 78 tok/s ceiling), until launches dominate.)*
8. `ncu` printed `ERR_NVGPUCTRPERM` on the Spark while `nsys` worked. Why the difference, and what does each tool answer? *(ncu reads hardware performance counters, restricted to admins by `RmProfilingAdminOnly=1`; nsys's CUDA/NVTX tracing uses CUPTI's activity API, which needs no privilege (only its CPU sampler failed). nsys answers "where does the whole process spend time, is the GPU idle, what do the streams and threads do"; ncu answers "why is this one kernel slow: occupancy, memory vs compute bound, stall reasons".)*

## Sources

Checked on 2026-12-08. The PyTorch `stable` links resolved to the 2.15 documentation on that day; the Spark runs used torch 2.14.1.

**Primary sources**

1. *torch.profiler*, PyTorch documentation. https://docs.pytorch.org/docs/stable/profiler.html. The `schedule`, `tensorboard_trace_handler`, `record_shapes`, `profile_memory`, `with_stack` and `step()` wording quoted in §32.3. The page lists `self_cuda_time_total` as a sort key; `device_time_total` is in the torch 2.15 source (`torch/autograd/profiler_util.py`, checked locally), not on the page.
2. *scaled_dot_product_attention*, PyTorch documentation. https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html. Signature with `is_causal` and `enable_gqa`, the three implementations, automatic selection, `torch.nn.attention.sdpa_kernel` (§32.9).
3. *Automatic Mixed Precision package (torch.amp)*, PyTorch documentation. https://docs.pytorch.org/docs/stable/amp.html. The CUDA float32 list contains `softmax`, `pow`, `rsqrt`, `norm`, `cross_entropy`; the CPU lists do not contain `softmax` (§32.8, §32.9).
4. *Understanding CUDA Memory Usage*, PyTorch documentation. https://docs.pytorch.org/docs/stable/torch_cuda_memory.html. `_record_memory_history`, `_dump_snapshot`, the memory_viz page, entry cost (§32.8).
5. *CUDA semantics*, PyTorch notes. https://docs.pytorch.org/docs/stable/notes/cuda.html. "Use pinned memory buffers" (§32.10); CUDA graphs, "Whole-network capture" and its constraints (§32.11); `expandable_segments`, cached memory shown in `nvidia-smi` (§32.8, §32.14).
6. *torch.compile*, PyTorch documentation. https://docs.pytorch.org/docs/stable/generated/torch.compile.html. `dynamic`, `mode="reduce-overhead"`, `mode="max-autotune"` (§32.9, §32.11, §32.12).
7. *AdamW*, PyTorch documentation. https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html. `foreach`, `fused`, `capturable`, tensor `lr` (§32.9, §32.11).
8. *torch.utils.data*, PyTorch documentation. https://docs.pytorch.org/docs/stable/data.html. `num_workers`, `pin_memory`, `persistent_workers` (§32.10).
9. *Nsight Systems User Guide* (v2026.6), NVIDIA. https://docs.nvidia.com/nsight-systems/UserGuide/. `--stats`, `--trace` default `cuda, opengl, nvtx, osrt`, `--capture-range=cudaProfilerApi`, `--sample=none`, `--cpuctxsw=none` (§32.7). The Spark ran nsys 2025.3.2.
10. *ERR_NVGPUCTRPERM: Permission issue with Performance Counters*, NVIDIA Developer. https://developer.nvidia.com/ERR_NVGPUCTRPERM. `NVreg_RestrictProfilingToAdminUsers`, `/etc/modprobe.d`, `RmProfilingAdminOnly`, the reboot sentence (§32.7, §32.14).
11. Dao, Fu, Ermon, Rudra, Ré, *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, 2022. https://arxiv.org/abs/2205.14135 (the 🧠 block; in-repo [explainer](../paper/explainers/dao_flashattention_2205.14135.md)). Not re-read for this check.

**Secondary sources to expand with**

- PyTorch Performance Tuning Guide (pytorch.org tutorials): the same fixes as a checklist.
- Williams, Waterman, Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures* (CACM 2009): the model behind §32.1's FLOP-per-byte boundary.
- NVIDIA Nsight Compute documentation: the "Speed of Light" sections §32.7 names.
- Chapter 22 and Chapter 31 of this program: the arithmetic and the kernel-launch measurements this chapter builds on.

**Unverified claims**

- §32.9: the shape limits of the fused SDPA kernels ($D_k$ a multiple of 8, ≤ 256). The documentation page does not state them.
- §32.2: the L2-cache explanation for the 1.1M model slowing at large batch (already labelled).
- §32.7: every statement about `ncu` output (the counters are admin-only on the Spark; already labelled).
- §32.8: why the first batch-96 run printed nothing (already labelled).
- §32.4: that `nvjet` names cuBLAS's kernel family and that `cutlass_80` kernels are Ampere-generation templates. No NVIDIA page was found for either name.

Previous: [Chapter 31: CUDA for PyTorch users: what the GPU actually does, and writing your own kernels with Triton ←](31_cuda_for_pytorch_users.md)

Next: [Chapter 33: NVIDIA's AI frameworks and the inference stack: NeMo, TensorRT-LLM, Triton Inference Server, NIM, vLLM, NCCL →](33_nvidia_ai_frameworks.md)
