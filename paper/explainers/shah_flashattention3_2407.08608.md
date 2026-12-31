# FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision
**Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao, 2024** · arXiv 2407.08608 · `paper/05_efficiency_and_systems/shah_flashattention3_2407.08608.pdf`
**Read this when you reach:** Chapter 25 (see what hardware-specific attention optimization changes) · **Difficulty:** 5/5 · **Time:** ~12 min

## The problem (what was broken before)

FlashAttention-2 improved tiling and parallelism, but newer H100 GPUs provide capabilities its earlier implementation does not fully exploit. Faster matrix multiplication alone leaves the GPU waiting during data movement and softmax. The paper reports only 35% utilization for FlashAttention-2 on H100.

Hopper is the GPU architecture used by H100. Asynchrony means an operation can be started while other work proceeds before its result is needed. The challenge is to overlap useful work while preserving the dependency order: softmax needs scores, and the next matrix product needs the softmax output. Incorrect coordination can read unfinished data.

## The key idea, in plain words

Build a pipeline inside the attention kernel. Some warps move future tiles into fast storage while others calculate the current tile. Overlap matrix multiplication with softmax whenever dependencies permit. Also use FP8, an eight-bit floating-point format, with techniques that reduce its numerical error.

These are two related but distinct improvements: scheduling makes arithmetic units busier; reduced precision increases matrix throughput but changes rounding. The FP16 implementation and the FP8 implementation should therefore be assessed separately. Mathematical attention is the same target, while low-precision evaluation needs an explicit accuracy check.

## The method, step by step

The target remains
\[
O=\operatorname{softmax}(QK^\top/\sqrt{d_k})V.
\]

- \(Q,K,V\): query, key, and value matrices for one head.
- \(d_k\): per-head query/key width, rather than the full residual-stream width \(d_{\text{model}}\).
- \(O\): attention output; \(\top\) denotes transpose.

First, use warp specialization: producer warps load tiles while consumer warps calculate. TMA, the Tensor Memory Accelerator, supports asynchronous tensor transfers. WGMMA, warpgroup matrix multiply-accumulate, supports asynchronous matrix products. A synchronization barrier records when required work has finished. The producer must not overwrite a buffer still used by a consumer.

Second, interleave the score matrix product for one tile with the softmax and output work of another tile. This requires multiple stages and careful tracking of which statistics belong to which query rows. Online softmax still merges maxima and sums; overlapping execution does not remove that normalization.

Third, use block quantization, choosing a scale for a local tensor block rather than one scale for an entire tensor. A large outlier then affects fewer ordinary entries. The paper also uses incoherent processing, an orthogonal mixing transform that spreads a large component across coordinates before quantization. The key algebra is
\[
(QR)(KR)^\top=QRR^\top K^\top=QK^\top.
\]

- \(R\): an orthogonal matrix, satisfying \(RR^\top=I\).
- \(I\): identity matrix; applying it leaves a vector unchanged.
- The equality holds before rounding; FP8 quantization can still introduce error.

A **toy illustration** uses \(q=(2,0)\), \(k=(1,1)\), and an orthogonal Hadamard transform \(R=\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}\). Then \(qR=(\sqrt2,\sqrt2)\) and \(kR=(\sqrt2,0)\). Both dot products equal two. The query's concentrated value is spread across coordinates without changing the exact score. This demonstrates the transform, not a realistic quantization benchmark.

## What they showed (numbers)

The abstract reports H100 FP16 speedups of 1.5–2.0× over FlashAttention-2, up to 740 TFLOPs/s and 75% utilization. FP8 reaches close to 1.2 PFLOPs/s, where a petaflop is a quadrillion floating-point operations per second.

Table 2's scheduling ablation is more informative than a peak alone: the full kernel takes 3.538 ms; removing GEMM-softmax pipelining gives 4.021 ms; removing warp specialization gives 4.105 ms. Both overlap mechanisms contribute.

Table 3 uses inputs containing outliers. FP8 root mean squared error, the square root of average squared output error, falls from 2.4e-2 in the baseline to 9.1e-3. Without incoherent processing it returns to 2.4e-2. Without block quantization it is 9.3e-3. These are numerical experiments, not downstream language-quality measurements.

## Why it matters and what came after

Read [FlashAttention](dao_flashattention_2205.14135.md) and [FlashAttention-2](dao_flashattention2_2307.08691.md) first. [AWQ](lin_awq_2306.00978.md) also manages quantization sensitivity, but targets model weights. [Pope's inference study](pope_efficiently_scaling_inference_2211.05102.md) explains why hardware bottlenecks must be measured separately.

For the DGX Spark tutorial, this paper teaches how to reason about hardware-dependent kernels. Its H100 results do not establish performance on the Spark's different GPU architecture.

## Where it shows up in this tutorial

[Chapter 25.4](../../tutorial/25_efficient_attention_and_ssms.md#254-why-the-real-thing-is-faster-memory-traffic-not-flops) mentions FlashAttention-3. `code/17_efficient_attention.py` implements educational attention, not Hopper's asynchronous instructions. Chapter 32's `code/nvidia/profile_train.py` is the relevant place to measure the backend actually running on your machine.

## How to read the paper

Start with Figure 1 and the producer/consumer explanation, then Sections 3.2–3.3 and Tables 2–3. Skip instruction-level layouts on a first reading. Compute the orthogonal dot-product example by hand; it separates algebraic invariance from quantization accuracy.

## Common misreadings

FP8 does not mean exact real-number arithmetic or automatic training stability. Asynchronous operations still have dependencies. The error comparison uses a specified synthetic input distribution. Peak H100 throughput is not a speed prediction for every GPU or every sequence shape.

## ✅ Check yourself (3 questions, answers in italics)

1. What do producer warps do? *Move upcoming data while consumer warps calculate.*
2. Why transform both queries and keys? *The shared orthogonal transform preserves their exact dot product.*
3. Does the numerical table prove equal language quality? *No; it measures attention-output error.*
