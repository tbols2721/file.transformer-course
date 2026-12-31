# ZeRO: Memory Optimizations Toward Training Trillion Parameter Models
**Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, Yuxiong He, 2019** · arXiv 1910.02054 · `paper/05_efficiency_and_systems/rajbhandari_zero_1910.02054.pdf`
**Read this when you reach:** Chapter 22 (remove duplicated training state across workers) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

In ordinary data-parallel training, each worker has a complete model and optimizer. Workers process different examples, then combine gradients. This improves throughput, but adding workers does not reduce the model-state memory needed on any one worker.

Adam stores extra state for each parameter: moments, which track recent gradient statistics, and often a full-precision master weight. Gradients and model weights add more storage. A model can therefore fail to fit even if its inference weights appear manageable. ZeRO targets this redundancy while trying to retain the convenient programming model of data parallelism.

## The key idea, in plain words

Give different workers ownership of different parts of the training state. Each worker stores and updates only its assigned portion, while communication makes the necessary data available for the computation.

Sharding means dividing a tensor or state into pieces across workers. The stages progressively shard optimizer state, gradients, then parameters. The paper calls these partitions optimizer-state, gradient, and parameter optimizations. Its broader ZeRO-R component also manages activations, temporary buffers, and fragmented memory; model-state sharding is not the entire memory story.

## The method, step by step

For the paper's mixed-precision Adam accounting, a useful summary is
\[
M_0=16\Psi,\quad
M_1=4\Psi+12\Psi/N_d,\quad
M_2=2\Psi+14\Psi/N_d,\quad
M_3=16\Psi/N_d.
\]

- \(\Psi\): number of parameters.
- \(N_d\): data-parallel worker count.
- \(M_0\): replicated model-state bytes per worker.
- \(M_1,M_2,M_3\): persistent-state bytes after progressively sharding optimizer state, gradients, and parameters.
- These formulas exclude activations, temporary gathered weights, buffers, and other overheads.

The sixteen-byte baseline uses two-byte parameters, two-byte gradients, and twelve bytes of optimizer-associated state: a four-byte master weight and two four-byte Adam moments. Different precision and optimizer choices give different coefficients.

A **toy accounting example** takes one thousand parameters on four workers. The baseline occupies sixteen thousand state bytes per worker. Sharding optimizer state gives seven thousand; adding gradient sharding gives five-and-a-half thousand; full sharding gives four thousand. These are arithmetic examples, not measured GPU allocation. Real workers temporarily need tensors larger than their permanent shard.

For the first stage, each worker updates its assigned parameters using its optimizer shard, then shares the updated values. For gradient sharding, reduce-scatter sums gradient contributions and sends each summed piece to its owner. “Reduce” means combine values, typically by addition; “scatter” means distribute different pieces to different workers.

For parameter sharding, all-gather temporarily collects the parameter pieces needed by a layer. Compute with those weights, then release the gathered copy when safe. The paper analyzes how communication schedules can reduce persistent memory without excessive traffic. Full sharding may increase communication relative to ordinary data parallelism, so it is not costless.

A conceptual lifecycle is:

```python
weights = all_gather(local_weight_shard)
output = layer(inputs, weights)
# backward reconstructs the needed weights and computes gradients
local_grad = reduce_scatter(gradient_contributions)
update_owned_parameters(local_grad)
```

This illustrates ownership and collectives, not a complete implementation or a prescription to retain gathered weights through the whole step. Backward timing, autograd, and overlap need careful integration.

## What they showed (numbers)

Table 1 is an analytical memory table. For 7.5B parameters and 64 workers, optimizer-only sharding needs 31.4GB per device; optimizer-plus-gradient sharding needs 16.6GB; full state sharding needs 1.88GB. The baseline row needs 120GB. These are model-state calculations rather than total measured runtime memory.

The abstract reports training models over 100B parameters on 400 GPUs at 15 petaflops, with an 8× model-size increase and 10× performance improvement over the stated earlier capability. It describes trillion-parameter scale as potential from analysis, not an already completed trillion-parameter training run.

The important variant study uses the configurations in Table 3 and Figures 4–7. It separates optimizer/gradient sharding from activation partitioning and CPU placement. Section 10.4 reports training up to 13B without tensor model parallelism on 128 GPUs, above 40 TFLOPs per GPU. Those measured gains combine several implementation decisions; they are not proof that every stage always produces its ideal memory ratio.

## Why it matters and what came after

[Activation checkpointing](chen_activation_checkpointing_1604.06174.md) reduces saved intermediates, a separate term. [Megatron-LM](shoeybi_megatron_lm_1909.08053.md) partitions matrix computations; [GPipe](huang_gpipe_1811.06965.md) partitions layers. These approaches can be composed because they distribute different aspects of training.

The tutorial connects this ownership model to fully sharded data parallelism (FSDP). FSDP is a software mechanism with the same broad full-state-sharding idea, not the identical implementation evaluated in the original paper.

## Where it shows up in this tutorial

[Chapter 22.10](../../tutorial/22_scaling_and_systems.md#2210-beyond-data-parallelism-zero-fsdp-tensor-pipeline-expert) explains ZeRO/FSDP; `code/train_gpu.py` includes an FSDP path. Chapter 22.2 and `code/15_systems_memory_and_flops.py` explain the byte accounting. On one worker there is no cross-worker redundancy to eliminate, so the paper mainly prepares you for the multi-GPU chapters.

## How to read the paper

Read Figure 1 and Section 5, then Table 1 and the measured results in Section 10. Skip buffer-management detail initially. Compute each memory stage for a small parameter count and write down where one gradient shard ends up after reduction.

## Common misreadings

ZeRO does not mean zero memory or zero communication. Persistent state formulas are not peak memory formulas. Sharding parameters does not mean each layer processes only a fraction of the examples. The trillion-parameter title describes a scaling objective supported by analysis, not the size of every demonstrated model.

## ✅ Check yourself (3 questions, answers in italics)

1. What does ordinary data parallelism duplicate? *Parameters, gradients, and optimizer state.*
2. What operation delivers owned summed gradients? *Reduce-scatter.*
3. Why can peak memory exceed the full-shard formula? *Gathered weights, activations, and buffers remain necessary.*
