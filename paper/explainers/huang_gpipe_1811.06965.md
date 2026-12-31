# GPipe: Easy Scaling with Micro-Batch Pipeline Parallelism
**Yanping Huang, Youlong Cheng, Ankur Bapna, Orhan Firat, Mia Xu Chen, Dehao Chen, HyoukJoong Lee, Jiquan Ngiam, Quoc V. Le, Yonghui Wu, Zhifeng Chen, 2018** · arXiv 1811.06965 · `paper/05_efficiency_and_systems/huang_gpipe_1811.06965.pdf`
**Read this when you reach:** Chapter 22 (train across layer stages without leaving most devices idle) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

A neural network too large for one accelerator can be split into consecutive layer groups on different devices. But if one full batch traverses those groups in sequence, later devices wait for earlier ones, and earlier devices wait during later computation.

This is pipeline parallelism's utilization problem. A pipeline stage is one group of consecutive layers on a device. A pipeline bubble is an interval when a stage has no work. GPipe asks how to keep stages occupied while retaining a coherent training update, rather than letting different micro-batches use inconsistent versions of the weights.

## The key idea, in plain words

Split one training batch into smaller micro-batches and send them through the stages in overlapping order. While stage two processes the first micro-batch, stage one can process the second. After forward and backward work completes for every micro-batch, sum the gradients and perform one optimizer update.

This is synchronous training: all micro-batches in that update use the same parameter version. GPipe also recomputes intermediate activations inside stages during backward, reducing memory. Thus the method combines layer placement, scheduling, and recomputation; merely moving alternating layers between devices would not reproduce it.

## The method, step by step

For stage \(k\), the paper composes consecutive layer functions:
\[
F_k=f_j\circ\cdots\circ f_i,\qquad
\nabla\mathcal L=\frac1M\sum_{m=1}^{M}\nabla\mathcal L_m.
\]

- \(f_i,\ldots,f_j\): consecutive layer transformations in stage \(k\).
- \(F_k\): stage forward function; \(\circ\) denotes function composition.
- \(M\): equal-sized micro-batches per training batch.
- \(\mathcal L_m\): mean loss of micro-batch \(m\); \(\nabla\): gradient with respect to model parameters.
- \(\mathcal L\): full-batch mean loss. Unequal micro-batches require size-weighted averaging instead.

The gradient average follows from adding independent example losses. Operations depending on batch statistics require additional care; splitting a batch is not universally invisible to every architecture.

For balanced stage times, the idealized bubble fraction is
\[
\text{bubble fraction}\approx\frac{K-1}{M+K-1}.
\]

- \(K\): number of pipeline stages and assigned accelerators.
- \(M\): micro-batches; the expression describes the simplified schedule, excluding communication and stage imbalance.

A **toy forward pipeline** has three stages and four micro-batches. It requires six time slots: stage one starts micro-batch one in the first slot; stage three receives it in the third. Each stage performs four useful slots out of six, giving utilization two-thirds and bubble fraction one-third. Increasing micro-batches amortizes fill and drain time. Backward also needs its own schedule; this toy timeline is not a complete runtime model.

A conceptual update is:

```python
zero_grad()
for microbatch in pipeline_forward_and_backward(batch):
    accumulate_gradient(microbatch, scale=1 / M)
optimizer_step()
```

The loop represents overlapping execution, not sequential Python calls that magically pipeline themselves. The optimizer step must wait for all micro-batches. Stage boundaries transmit activations forward and their gradients backward; local parameters stay on their owning stages.

The paper partitions stages using estimated computation costs to balance time. Equal layer counts are insufficient when layers differ substantially. Re-materialization, another name for recreating discarded activations, stores stage-boundary inputs and reconstructs interior values for backward. It reduces storage but adds arithmetic. Memory, communication, and balance therefore remain constraints even when the bubble formula looks favorable.

## What they showed (numbers)

Table 2 varies both stage count and micro-batch count on TPUs. For Transformer, normalized throughput with one micro-batch is 1, 1.07, and 1.3 across two, four, and eight stages. The text notes that one micro-batch effectively removes useful pipeline overlap. More micro-batches improve scaling; the authors report near-negligible bubble overhead when micro-batches are at least four times stage count in their experiments.

Table 2's larger micro-batch setting, M = 32, gives normalized Transformer throughput 1.8, 3.4, and 6.3 across those same stage counts, illustrating the benefit of filling the pipeline. Section 3 reports a capacity study up to 83.9B Transformer parameters across 128 partitions, with a 298× increase relative to the unmodified single-accelerator limit. This is a fit/capacity result, distinct from the trained six-billion-parameter multilingual model in the abstract.

The abstract reports the trained image classifier at 557M parameters and ImageNet top-1 accuracy 84.4%. The strongest scheduling ablation is the micro-batch sweep, rather than comparing only the largest models. Table 3 also tests slower GPU interconnects, showing that pipeline communication conditions matter.

## Why it matters and what came after

[Activation checkpointing](chen_activation_checkpointing_1604.06174.md) supplies the recomputation background. [Megatron-LM](shoeybi_megatron_lm_1909.08053.md) partitions within a layer; [ZeRO](rajbhandari_zero_1910.02054.md) shards persistent state across data workers.

GPipe establishes a straightforward synchronous pipeline schedule. Other schedules can interleave forward and backward differently, but should not be silently substituted when explaining this paper. Its central guarantee is one coherent batch update rather than per-micro-batch weight changes.

## Where it shows up in this tutorial

[Chapter 22.10](../../tutorial/22_scaling_and_systems.md#2210-beyond-data-parallelism-zero-fsdp-tensor-pipeline-expert) explains pipeline stages and bubbles. Chapter 22.7 and `code/train_gpu.py` demonstrate gradient accumulation, the update principle behind micro-batching, but do not implement GPipe's distributed stage schedule. `code/15_systems_memory_and_flops.py` supplies the checkpointing connection.

## How to read the paper

Read Figure 2, Section 2.2, and Table 2 first. Then separate the capacity study from trained-model accuracy results. Skip multilingual task details initially. Draw a small stage-by-micro-batch timeline and calculate the idle fraction before adding communication costs.

## Common misreadings

More stages do not ensure proportional speedup if there are too few micro-batches. Micro-batches are not separate optimizer updates. Capacity to fit an enormous model is not evidence it was trained to convergence. The downloaded revision has a different title from the README's earlier GPipe title.

## ✅ Check yourself (3 questions, answers in italics)

1. Why split the batch? *To overlap useful work across stages.*
2. When are weights updated? *After accumulating the entire batch's micro-batch gradients.*
3. Why balance stages by time? *The slowest stage can bottleneck the pipeline.*
