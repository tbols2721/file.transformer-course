# Training Deep Nets with Sublinear Memory Cost
**Tianqi Chen, Bing Xu, Chiyuan Zhang, Carlos Guestrin, 2016** · arXiv 1604.06174 · `paper/05_efficiency_and_systems/chen_activation_checkpointing_1604.06174.pdf`
**Read this when you reach:** Chapter 22 (understand why training needs more memory than inference) · **Difficulty:** 2/5 · **Time:** ~12 min

## The problem (what was broken before)

Backpropagation needs intermediate values from the forward pass. For example, a matrix multiplication needs its input to calculate the weight gradient. An activation is one of these intermediate tensors. A deep network normally keeps many activations until backward reaches them, so activation storage grows with depth.

The paper studies this storage cost, rather than primarily shrinking the weights. That distinction matters for a Transformer: Adam state, parameters, attention matrices, and block activations occupy different parts of memory. Reducing one part does not automatically reduce the others. The authors also examine how a computation graph, the dependency diagram of tensor operations, can reuse storage after a tensor is no longer needed.

## The key idea, in plain words

Keep selected intermediate results and recreate the missing ones when backward needs them. A checkpoint is a saved boundary activation from which a stretch of forward computation can be replayed. This exchanges extra arithmetic for less storage.

Imagine following a route while recording only a few landmarks. To reconstruct a missing stretch, return to the last landmark and follow the same directions. The neural-network version must repeat the same computation: randomness and state changes need careful handling. This is still ordinary backpropagation through the same model, provided replay reconstructs the required values.

## The method, step by step

Split a chain of layers into segments. Save the boundaries during forward, discard most interiors, then process segments in reverse order during backward. Replay a segment, differentiate it, and release its interior before moving to the previous segment.

The paper's Equation (1) summarizes the storage balance:
\[
\text{cost-total}=O(n/k)+O(k).
\]

- \(n\): number of layers in the simplified chain.
- \(k\): number of segments and hence the scale of boundary storage.
- \(n/k\): layers whose interior values are live during one replay.
- \(O(\cdot)\): how a cost grows, ignoring constants and fixed overheads.

Choose \(k\) near \(\sqrt n\): both terms then grow like \(\sqrt n\). This assumes roughly equal activation sizes; it is not a universal byte count for every architecture. In a **toy calculation**, sixteen equal layers divided into four segments require roughly four boundaries plus four layers of temporary interior storage, rather than sixteen saved interiors. Endpoints and framework overhead alter the actual total.

The recursive version, Equations (2)–(3), applies the same idea inside each segment:
\[
g(n)=k+g(n/(k+1))=k\log_{k+1}n.
\]

- \(g(n)\): activation-storage cost of the recursive schedule.
- Here \(k\) counts retained intermediate results at each recursive level.
- \(\log_{k+1}\): logarithm with base \(k+1\).

Recursion can save more memory but repeats more work. Start with the nonrecursive method when implementing it.

## What they showed (numbers)

There is no main numerical table; Figures 5–7 provide the memory and runtime comparisons. The abstract reports reducing a 1,000-layer residual network from 48G to 7G on ImageNet. A residual network adds each block's input to its output, like the skip connections you know from Transformers.

The key controlled comparison separates storage reuse from recomputation. Figure 6 reports more than 4× reduction for the sublinear plan over an already optimized LSTM memory plan. An LSTM is a recurrent model with a gated state. Section 5 reports roughly 30% additional runtime for sublinear allocation. Thus the gain is not merely a comparison against an unnecessarily wasteful allocator, and it is not free computation.

## Why it matters and what came after

This provides the recomputation principle behind [FlashAttention](dao_flashattention_2205.14135.md), which recreates attention tiles during backward. [GPipe](huang_gpipe_1811.06965.md) combines replay with distributing layers; [ZeRO](rajbhandari_zero_1910.02054.md) instead removes duplicated model state across workers. These methods address different memory terms and can be combined.

For a single-device learner, checkpointing is useful before distributed training enters the picture. Its relevance to the tutorial's large-batch experiments follows directly from which tensors backward retains.

## Where it shows up in this tutorial

[Chapter 22.6](../../tutorial/22_scaling_and_systems.md#226-activation-checkpointing-trade-compute-for-memory) uses `CheckpointedGPT` in `code/15_systems_memory_and_flops.py` and the call `checkpoint(block, ..., use_reentrant=False)`. That is block-level replay, not a full implementation of the paper's recursive scheduler. Chapter 11 also introduces the training-memory issue.

## How to read the paper

Read the abstract, Figure 2, Section 4.3, and Figure 5 first. Then read Section 4.4 for the more aggressive recursive tradeoff. Skip the graph-construction algorithm on your first pass unless you are building an automatic differentiation framework. Compute the two storage terms for a short chain by hand and draw which tensors remain live during backward.

## Common misreadings

“Checkpoint” here means an activation boundary, not a model file saved to disk. The square-root result concerns intermediate storage under the stated model; parameter storage does not disappear. One extra forward pass is not twice the total training time, because training also includes backward. Replay with different dropout samples would require additional care to preserve the original gradient.

## ✅ Check yourself (3 questions, answers in italics)

1. Why can an interior activation be discarded? *It can be reconstructed from a saved boundary and the same forward computation.*
2. What balances the two memory terms? *Choosing the number of segments near the square root of the number of layers.*
3. Does checkpointing shrink Adam's moments? *No; it targets saved activations.*
