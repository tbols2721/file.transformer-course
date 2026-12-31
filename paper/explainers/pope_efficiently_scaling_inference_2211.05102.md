# Efficiently Scaling Transformer Inference
**Reiner Pope, Sholto Douglas, Aakanksha Chowdhery, Jacob Devlin, James Bradbury, Anselm Levskaya, Jonathan Heek, Kefan Xiao, Shivani Agrawal, Jeff Dean, 2022** · arXiv 2211.05102 · `paper/05_efficiency_and_systems/pope_efficiently_scaling_inference_2211.05102.pdf`
**Read this when you reach:** Chapter 22 (separate prompt processing, decoding, memory, and communication) · **Difficulty:** 4/5 · **Time:** ~12 min

## The problem (what was broken before)

Training a large Transformer efficiently does not imply serving it efficiently. Training processes many known tokens together; generation must repeatedly wait for the previous token. A large model also needs several devices, so splitting work adds communication.

Applications care about different objectives. Latency is how long an answer takes; throughput is how much useful work completes per unit time. A configuration that maximizes throughput can make a single user wait longer. The paper develops an analytical model to reason about these tradeoffs, then tests distributed inference on TPU v4 accelerators.

## The key idea, in plain words

Analyze prompt processing and generation separately. Prefill processes the supplied prompt in parallel. Decode generates output tokens sequentially. The best tensor layout and batch size can differ between these phases.

Estimate time spent on arithmetic, loading weights and the key/value cache, and exchanging tensors between devices. Then choose a partitioning layout that addresses the limiting term. Partitioning means assigning pieces of tensors or layers to different chips. The goal is a Pareto frontier: configurations where improving latency cannot be achieved without worsening cost or efficiency.

## The method, step by step

A useful beginner form of the paper's cost reasoning is
\[
F_{\text{weights}}\approx 2NB,\qquad
I_{\text{weights}}\approx\frac{2NB}{Nb}=\frac{2B}{b}.
\]

- \(N\): parameter count involved in the weight matrix products.
- \(B\): sequences in a decode batch, one new token each.
- \(b\): bytes per stored weight scalar.
- \(F\): approximate floating-point operation count; multiplication and addition count separately.
- \(I\): arithmetic intensity, operations per byte loaded.

This accounting assumes weights are reused across the batch and excludes attention, cache traffic, and communication. It is a teaching simplification of the paper's separate compute and memory models. A **toy example** with two-byte weights and batch one gives about one operation per weight byte. Batch four gives about four operations per byte, using the same weight load for more tokens. Cache reads also grow with batch, so this is not an unlimited efficiency gain.

A lower-bound style estimate compares compute time with memory time: operation count divided by hardware arithmetic rate versus bytes moved divided by bandwidth. Communication adds another constraint. Do not blindly add or maximize these terms without specifying which operations overlap in the actual implementation.

The paper defines deployment cost as
\[
\text{chip-seconds per token}=\frac{n_{\text{chips}}\,t}{BL}.
\]

- \(n_{\text{chips}}\): number of chips used.
- \(t\): elapsed time for the workload.
- \(B\): batch size; \(L\): token count processed per sequence in that measured phase.

More chips can lower elapsed time while raising resource cost. For a **toy cost calculation**, four chips running two seconds for eight sequences of ten tokens use one-tenth chip-second per token.

Next consider attention-cache layout. Multi-query attention shares a single key/value head among query heads. This reduces cache size, but a poor distributed layout can duplicate that shared cache across chips. The paper redistributes it to exploit its smaller logical size. Finally, weight quantization, storing weights with fewer bits, reduces loading cost; it is distinct from changing the attention architecture.

## What they showed (numbers)

Table 1 studies PaLM-540B on 64 chips with 30% memory reserved for the cache. At batch 128, maximum context is 1,320 for multihead attention, 660 for baseline multi-query layout, and 43,000 for optimized multi-query layout. The surprising baseline result shows why logical sharing alone is insufficient without appropriate partitioning.

Table 2 reports separate low-latency and high-throughput configurations. Low-latency decode uses batch 64 and int8 weights, taking 1.82 seconds to generate 64 tokens. High-throughput prefill uses batch 512, bfloat16 weights, and reaches 76% model FLOPs utilization. Bfloat16 is a sixteen-bit floating-point format. These are different operating points, not simultaneous properties of one request.

The paper compares with FasterTransformer benchmarks, but architecture and hardware differ; the appendix discusses matching and differences. Its layout comparisons are the central controlled evidence. Treat the reported frontier as measured for those systems, not a universal ranking of chips.

## Why it matters and what came after

[Orca](yu_orca_web.md) improves request scheduling; [PagedAttention](kwon_vllm_pagedattention_2309.06180.md) improves cache allocation; [GPTQ](frantar_gptq_2210.17323.md) reduces weight storage. [Speculative decoding](leviathan_speculative_decoding_2211.17192.md) reduces serial target calls.

These papers explain different ways of improving the same resource balance. The analytical method transfers to the tutorial, while TPU-specific partitioning numbers need new measurements on the DGX Spark.

## Where it shows up in this tutorial

[Chapter 22.11](../../tutorial/22_scaling_and_systems.md#2211-inference-systems) develops inference bandwidth reasoning; Chapter 22.4 explains the cache. `code/15_systems_memory_and_flops.py` supplies memory and compute experiments. Chapter 32.12 measures decoding through `code/nvidia/bench_inference.py`. These illustrate bottlenecks without reproducing PaLM's distributed layouts.

## How to read the paper

Read Section 2's performance model, then Table 1 and Table 2. Study partitioning diagrams once you can distinguish bytes from operations. Skip detailed layout notation initially. Compute intensity for a tiny matrix-vector versus matrix-matrix workload, then account for cache traffic separately.

## Common misreadings

High utilization does not mean low latency. A shared key/value head can still be replicated wastefully by the distributed layout. Prefill and decode measurements must not be mixed. Faster wall time on more chips need not mean lower resource cost.

## ✅ Check yourself (3 questions, answers in italics)

1. Why can batching help weight loading? *One load serves more token computations.*
2. Why split prefill and decode? *Their parallelism and bottlenecks differ.*
3. What does chip-seconds measure? *Resource consumption per useful token, including chip count.*
