# Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism
**Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, Bryan Catanzaro, 2019** · arXiv 1909.08053 · `paper/05_efficiency_and_systems/shoeybi_megatron_lm_1909.08053.pdf`
**Read this when you reach:** Chapter 22 (split Transformer matrix products while minimizing communication) · **Difficulty:** 4/5 · **Time:** ~12 min

## The problem (what was broken before)

A very large Transformer can exceed one GPU's memory. Data parallelism duplicates the whole model, so it cannot by itself solve that limit. Splitting layers across devices is one option, but splitting individual matrix products is another.

The challenge is not simply dividing a weight matrix into equal pieces. The chosen split determines where devices must combine partial results. If they must communicate before every nonlinearity, communication can erase much of the benefit. Megatron-LM exploits the structure of attention heads and paired feed-forward projections to avoid unnecessary synchronization.

## The key idea, in plain words

Partition the first feed-forward projection by output features and the second by input features. Each device computes its own expanded hidden channels, applies the activation locally, then contributes to a sum that reconstructs the output.

Likewise, assign complete attention heads to devices. Heads can compute their scores and weighted values independently before the output projection combines their contributions. This is tensor parallelism: devices collaborate on one layer's tensors. It differs from data parallelism, where devices evaluate the whole model on different examples.

## The method, step by step

The paper writes the first feed-forward computation as \(Y=\operatorname{GeLU}(XA)\). Its two-device partition is
\[
A=[A_1\ A_2],\quad
Y_i=\operatorname{GeLU}(XA_i),\qquad
Z=Y_1B_1+Y_2B_2.
\]

- \(X\): token representations arranged in rows.
- \(A\): first projection from model width to feed-forward width.
- \(A_i\): device \(i\)'s output-column shard.
- \(Y_i\): local expanded features after activation.
- \(B_i\): matching input-row shard of the second projection.
- \(Z\): complete output after summing device contributions.
- GeLU: Gaussian error linear unit, a smooth activation that scales inputs by a Gaussian cumulative probability.

Here \(A\) maps the tutorial's \(d_{\text{model}}\) to \(d_{\text{ff}}\), and \(B\) maps back. The letters are weight matrices, not attention probabilities. The paper uses mathematical right-multiplication; PyTorch usually stores the corresponding transposed linear weights.

A **toy algebra example** uses one scalar input two, first projection columns one and minus one, and a ReLU activation purely to simplify hand arithmetic. Local activations are two and zero. With second projection contributions weighted by three and four, the combined output is six. This illustrates channel partitioning, not a claim that the paper substitutes ReLU for GeLU.

Why choose columns first? Elementwise activations act independently on output channels. If instead devices produce additive pieces of the same preactivation, they must sum before activation because, generally,
\[
\operatorname{GeLU}(a+b)\ne\operatorname{GeLU}(a)+\operatorname{GeLU}(b).
\]

- \(a,b\): partial contributions to the same preactivation.
- The inequality states that the activation is nonlinear.

An all-reduce sums the output contributions and makes the result available to every participating device. Its backward counterpart combines the input-gradient contributions. The paper defines paired communication operators: one is identity in forward and all-reduce in backward; the other reverses those roles.

Attention follows the same ownership principle. Partition query, key, and value projections so each device owns entire heads; softmax stays local within each head. Partition the output projection so only the final contributions need combining. Several such model-parallel groups can then train on separate batches through data parallelism.

## What they showed (numbers)

Table 3's GPT-style results show the 8.3B model at WikiText103 perplexity 10.81 versus previous reported best 15.79, and LAMBADA accuracy 66.51% versus 63.24%. The 355M model scores 19.31 and 45.18%, respectively. Perplexity is lower-is-better token prediction loss expressed exponentially; LAMBADA tests predicting a final word from context.

The abstract and scaling study report 15.1 petaflops across 512 V100 GPUs, with 76% scaling efficiency relative to a single-GPU baseline sustaining 39 teraflops. Scaling efficiency is performance relative to ideal growth from that measured baseline, not 76% of hardware peak. The baseline itself is reported as 30% of peak.

The important architecture ablation is Figure 7: moving normalization to the input of sublayers stabilizes larger BERT-style models and lowers training loss. Communication alone does not explain successful scaling. This local PDF's revised results and original submission year should be distinguished.

## Why it matters and what came after

[GPipe](huang_gpipe_1811.06965.md) splits whole layer groups; [ZeRO](rajbhandari_zero_1910.02054.md) shards duplicated training state. [GPT-2](radford_gpt2_web.md) explains the decoder model lineage. [Layer-normalization analysis](xiong_on_layer_normalization_2002.04745.md) develops the normalization stability issue.

The lasting coding lesson is to choose tensor boundaries around operations that can remain local. Communication requirements follow from the algebra, especially the placement of nonlinearities.

## Where it shows up in this tutorial

[Chapter 22.10](../../tutorial/22_scaling_and_systems.md#2210-beyond-data-parallelism-zero-fsdp-tensor-pipeline-expert) describes tensor parallelism and Megatron. `code/lab_gpt/my_gpt.py` contains the unsplit projections you can map to these equations; `code/train_gpu.py` provides data/FSDP training, not Megatron tensor-parallel layers. Chapter 33.9 discusses the larger training frameworks.

## How to read the paper

Read Section 3 and Figures 3–4 first. Then read scaling Figure 5, Table 3, and normalization Figure 7. Skip the detailed evaluation appendices initially. Split a tiny two-projection feed-forward layer on paper and mark precisely where sums are required.

## Common misreadings

A head split must retain each head's full key comparison for its softmax. Scaling efficiency is not hardware utilization. The initial implementation is not the entirety of the later Megatron software ecosystem. Tensor parallelism still communicates; it chooses a cheaper communication schedule.

## ✅ Check yourself (3 questions, answers in italics)

1. Why split the first projection's output channels? *Its activation can then run independently on each device.*
2. Where is the forward sum needed? *After the second projection's partial outputs.*
3. Can tensor and data parallelism coexist? *Yes; tensor-parallel groups can process different data batches.*
