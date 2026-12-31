# Efficient Memory Management for Large Language Model Serving with PagedAttention
**Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Learner E. Gonzalez, Hao Zhang, Ion Stoica, 2023** · arXiv 2309.06180 · `paper/05_efficiency_and_systems/kwon_vllm_pagedattention_2309.06180.pdf`
**Read this when you reach:** Chapter 22 (manage the growing cache of many concurrent requests) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

A decoder keeps earlier keys and values so it does not recompute them for every new token. This key/value cache grows as an answer grows, and different requests need different lengths. Reserving a large contiguous cache for every possible answer wastes unused space.

Fragmentation means free memory is split or reserved in ways that prevent useful allocation. Internal fragmentation wastes space inside an allocated chunk; external fragmentation leaves separated holes that cannot satisfy a contiguous request. These losses limit how many requests a server can batch, even when the actual token histories would fit. Copying shared prompts separately wastes more memory.

## The key idea, in plain words

Store each request's cache in fixed-size blocks that can live anywhere in GPU memory. A block table maps logical token order to physical storage. Attention follows that table to read the correct keys and values.

This borrows the idea of paging from operating systems, where a program sees orderly addresses while the underlying memory can be scattered. It does not mean transferring the cache to disk. vLLM combines this allocation with scheduling and specialized GPU kernels. The central gain is fitting more useful requests, not changing their attention probabilities.

## The method, step by step

The paper's blockwise attention can be written as
\[
o_i=\frac{\sum_j\exp(q_i^\top k_j/\sqrt{d_k})v_j}
{\sum_j\exp(q_i^\top k_j/\sqrt{d_k})}.
\]

- \(q_i\): query for the current token; \(k_j,v_j\): cached key and value for logical position \(j\).
- \(d_k\): head width; \(o_i\): output.
- \(j\): logical order, regardless of where the cache block is stored physically.

Paging changes how the key/value addresses are obtained, not which positions participate in this sum. A causal decoder includes only the permitted prefix. The full model repeats the calculation over heads and layers.

For cache allocation, a useful accounting expression is
\[
\text{allocated slots}=B_s\left\lceil T/B_s\right\rceil,
\qquad 0\le\text{unused slots}<B_s.
\]

- \(B_s\): token slots per block; this is unrelated to batch size.
- \(T\): current request length; \(\lceil\cdot\rceil\): round upward to an integer.
- The unused-slot bound applies to the last block of one sequence, apart from other system overheads.

A **toy request** with ten cached tokens and four slots per block needs three blocks, or twelve slots, leaving two unused. A contiguous reservation for a much longer maximum answer could waste far more. Its block table might map logical blocks to physical blocks numbered seven, two, and nine; attention still reads the first, second, and third logical blocks in the correct positional order.

When requests share an identical prefix, they can point to the same physical blocks. Reference counts record how many sequences still use each block. Copy-on-write means a shared block is copied only when one branch must modify it. This is particularly useful for branching generation such as beam search, which maintains several candidate continuations.

The scheduler allocates blocks as needed and frees them when requests finish. Under pressure it may suspend work and reconstruct or move cache state according to its policy. A practical implementation must coordinate the allocator, block tables, kernels, and scheduler; a Python list of blocks by itself is not a complete serving system.

## What they showed (numbers)

The abstract reports 2–4× higher throughput at comparable latency than FasterTransformer and Orca across the evaluated workloads. Most performance results are figures; Table 1 lists model/server configurations rather than a single universal speed table.

The most revealing ablation is Section 7.1 and Figure 18a: the paging kernels have 20–26% higher attention-kernel latency than FasterTransformer. End-to-end throughput still improves because better memory use permits more concurrent requests. That distinction directly tests the paper's systems argument.

Section 6.4's prefix-sharing comparison reports 1.67× throughput over Orca (Oracle) with a one-example shared prefix and 3.58× with five examples. Oracle is a strong comparison with advance length information, not a production prediction mechanism. Section 7.2 tests block sizes: small blocks add overhead, while large blocks waste more last-block space and reduce sharing opportunities. The evaluated ShareGPT trace performs best with sizes from 16 to 128.

## Why it matters and what came after

[Orca](yu_orca_web.md) supplies iteration-level scheduling. [Pope's inference analysis](pope_efficiently_scaling_inference_2211.05102.md) explains why cache and batch size matter. [FlashAttention](dao_flashattention_2205.14135.md) also changes attention execution but focuses on avoiding intermediate matrices rather than allocating persistent request caches.

These ideas are complementary in principle. A server can use efficient attention kernels and a paged cache, but the numerical gains depend on which memory and execution bottlenecks remain.

## Where it shows up in this tutorial

[Chapter 22.11](../../tutorial/22_scaling_and_systems.md#2211-inference-systems) names paged attention and contrasts it with the cache in `code/lab_gpt/my_gpt.py`. Chapter 32.12's `code/nvidia/bench_inference.py` measures cache and batch behavior. Neither is a local implementation of vLLM's allocator; the tutorial uses the paper to explain production serving design.

## How to read the paper

Read Figures 2–6 and Section 4 before the benchmark curves. Then read Figure 18 so you see the kernel overhead. Skip distributed control-message details initially. Allocate a short sequence into blocks by hand, branch it into two continuations, and mark when a copy becomes necessary.

## Common misreadings

Paged attention does not change positional order or shrink the logical history. Paging is not automatically CPU offload. “Near-zero waste” is not literally zero overhead: the final block and metadata still occupy space. Higher throughput does not imply every individual kernel is faster.

## ✅ Check yourself (3 questions, answers in italics)

1. What does the block table map? *Logical cache blocks to physical GPU blocks.*
2. When is a shared block copied? *When a branch must modify it independently.*
3. How can slower attention kernels help throughput? *Better memory use supports larger useful batches.*
