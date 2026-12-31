# FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning
**Tri Dao, 2023** · arXiv 2307.08691 · `paper/05_efficiency_and_systems/dao_flashattention2_2307.08691.pdf`
**Read this when you reach:** Chapter 25 (understand how an exact algorithm can still underuse a GPU) · **Difficulty:** 4/5 · **Time:** ~12 min

## The problem (what was broken before)

FlashAttention already avoids the full attention matrix in large GPU memory. Yet its performance remains below optimized matrix multiplication. The bottleneck has shifted: it now matters how much work each group of GPU threads receives and how much those groups communicate.

A thread block is a cooperating group of GPU threads. A warp is a smaller group scheduled together within it. Occupancy describes how much work is available to keep the hardware occupied. If a batch has few sequences or heads, assigning work only along those dimensions can leave much of the GPU idle, even for a long sequence.

## The key idea, in plain words

Keep exact tiled attention, but distribute it better. FlashAttention-2 reduces arithmetic outside matrix multiplication, assigns independent query-row tiles to different thread blocks, and changes the work split among warps to avoid combining unnecessary intermediate results.

The point is that a GPU does not execute all kinds of arithmetic equally fast. Its Tensor Cores are specialized units for matrix multiplication. Softmax exponentials, scaling, and reductions use other resources. Reducing apparently small amounts of this work can matter even when matrix products dominate the operation count.

## The method, step by step

The mathematical target is still \(O=\operatorname{softmax}(QK^\top)V\). The paper suppresses the usual scale in this expression; the tutorial inserts \(1/\sqrt{d_k}\) into the scores.

The forward pass retains an unnormalized numerator until the end:
\[
u'=e^{m-m'}u+\widetilde P V_j,\qquad
o=u/\ell.
\]

- \(Q,K,V\): per-head queries, keys, and values.
- \(O\), \(o\): complete output and one output row.
- \(u\): running unnormalized weighted value sum; this corresponds to the running output accumulator in Algorithm 1.
- \(m,m'\): old and new row maxima.
- \(\widetilde P\): exponentials of the new score tile after subtracting \(m'\).
- \(V_j\): values in key/value tile \(j\).
- \(\ell\): final sum of all rescaled exponentials.

The first FlashAttention algorithm repeatedly normalizes a partial output. Delaying that division saves non-matrix work. The row maximum and denominator still update on every tile, so numerical stability is preserved.

Next, distribute query-row tiles over thread blocks. Each block owns its output rows and loops through keys and values. Within a block, use a “sliced-Q” arrangement: warps own different query rows while sharing key/value tiles. In the earlier “sliced-K” arrangement, warps calculate pieces that must be combined to obtain the same output rows. Avoiding that combination saves reads, writes, and synchronization through shared memory, storage accessible to the cooperating threads.

A **toy scheduling example**: divide four query rows into two independent pairs. Each pair can compute its own softmax denominator and output without adding another pair's results. By contrast, splitting the keys for the same query requires merging maxima, denominators, and numerators. Both are valid algorithms, but their communication requirements differ. This example illustrates ownership rather than prescribing real hardware tile sizes.

Causal attention can skip whole tiles lying entirely in the future. Only tiles crossing the causal boundary require an elementwise mask.

## What they showed (numbers)

Table 1 compares complete GPT-style training on eight A100 GPUs:

| Model/context | Without FlashAttention | FlashAttention | FlashAttention-2 |
|---|---:|---:|---:|
| 1.3B / 2k | 142 | 189 | 196 |
| 1.3B / 8k | 72 | 170 | 220 |
| 2.7B / 8k | 80 | 175 | 225 |

Units are TFLOPs/s per GPU, meaning trillions of floating-point operations per second. The paper counts model operations using a stated formula; its causal-attention accounting is discussed in Section 4.2. The 225 result corresponds to 72% model FLOPs utilization.

The main design comparison is sliced-Q versus sliced-K in Section 3.3. It explains reduced warp communication; this is not a separate model-quality ablation. The abstract's roughly 2× improvement concerns attention performance. The table shows a smaller whole-model gain over FlashAttention. Section 4.2 also contains a self-comparison typo; use the table to identify the actual baseline.

## Why it matters and what came after

[FlashAttention](dao_flashattention_2205.14135.md) is the prerequisite. [FlashAttention-3](shah_flashattention3_2407.08608.md) continues the hardware-specific optimization. [Megatron-LM](shoeybi_megatron_lm_1909.08053.md) uses a related principle at a different scale: assign tensor pieces so communication happens only when needed.

For the learner, work ownership is as important as the algebra. Independent output rows are a natural source of parallelism, whereas partial answers to the same row require a merge.

## Where it shows up in this tutorial

[Chapter 25.4](../../tutorial/25_efficient_attention_and_ssms.md#254-why-the-real-thing-is-faster-memory-traffic-not-flops) discusses FlashAttention-2 and GPU work partitioning. `code/17_efficient_attention.py` teaches the mathematics but does not implement warp scheduling. Chapter 32.9 and `code/nvidia/ch32_common.py` provide the tutorial's optimized attention integration.

## How to read the paper

Read the abstract, Section 3.1, and the work-partitioning diagrams before the benchmark plots. Then compare Table 1's short and long contexts. Skip low-level tuning details initially. By hand, draw which output rows each warp owns and determine whether their partial results must be added.

## Common misreadings

More parallelism is not necessarily more useful computation. The method does not remove quadratic dense attention arithmetic. Delayed normalization is not omitted normalization. A kernel-level speedup is not a promise that every training job speeds up by that factor.

## ✅ Check yourself (3 questions, answers in italics)

1. Why can query tiles run independently? *Each owns separate output rows and their normalization statistics.*
2. What is saved by sliced-Q? *Communication to combine partial outputs for the same rows.*
3. Why defer division? *The running numerator can be normalized once at the end.*
