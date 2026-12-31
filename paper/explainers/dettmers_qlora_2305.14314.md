# QLoRA: Efficient Finetuning of Quantized LLMs
**Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer, 2023** · arXiv 2305.14314 · `paper/04_post_training_and_reasoning/dettmers_qlora_2305.14314.pdf`
**Read this when you reach:** Chapter 17 (compressing LoRA's frozen base) · **Difficulty:** 4/5 · **Time:** ~13 min

## The problem (what was broken before)

LoRA reduces trainable parameters, but still needs the pretrained model in memory. For a very large base, those frozen weights alone can be expensive. Quantization stores numbers using fewer bits, usually by mapping a range of original values to a small set of representative values. That reduces memory but introduces rounding error.

Methods that work for low-memory inference do not automatically work for adaptation. The authors ask whether a frozen low-precision base can support useful gradient-based fine-tuning through higher-precision adapters.

The problem is memory for the whole training job: base weights, adapters, optimizer state, temporary computations, and activations, meaning the intermediate values produced by network layers.

## The key idea, in plain words

Store the frozen base in 4-bit form, reconstruct blocks into a higher-precision format when computing, and train LoRA adapters. Improve the 4-bit representation and compress its scale metadata as well. Use a paged optimizer to handle temporary memory pressure.

QLoRA means quantized low-rank adaptation. Four-bit storage does not imply that every arithmetic operation, activation, or trainable parameter has four-bit precision.

## The method, step by step

First quantize the base weights in small blocks. Each block has a scale that maps its values into the quantizer's range. The proposed NormalFloat4 (NF4) representation allocates its representative values to suit approximately normally distributed weights. A normal distribution is the familiar bell-shaped distribution. NF4 represents dense regions more finely than a uniform integer grid and includes an exact zero.

Second apply double quantization: quantize the block scales themselves. Many small blocks need many scales, so this metadata can be a meaningful fraction of the total memory.

Third attach LoRA factors to linear layers, keeping the quantized base frozen. Reconstruct a block of base weights into 16-bit BrainFloat, abbreviated BF16, for the matrix multiplication. Train adapter weights through the resulting computation. BF16 is a floating-point format with a wide exponent range and reduced numerical precision.

The paper's Equation 5 is:

\[
Y_{\rm BF16}=X_{\rm BF16}
\operatorname{doubleDequant}(c_1^{\rm FP32},c_2^{\rm FP8},W^{\rm NF4})
+X_{\rm BF16}L_1^{\rm BF16}L_2^{\rm BF16}.
\]

- \(X,Y\): input and output activation matrices.
- \(W^{\rm NF4}\): stored 4-bit frozen base weights.
- \(c_2\): first-level weight-block scales, stored after further quantization.
- \(c_1\): second-level scales used to reconstruct the first-level scales.
- FP32 and FP8: 32-bit and 8-bit floating-point storage formats.
- BF16: computation format here.
- \(\operatorname{doubleDequant}\): reconstruct scales, then reconstruct weights using them.
- \(L_1,L_2\): trainable low-rank adapter factors, using the paper's row-vector multiplication order.

Compared with LoRA's column-vector notation, \(L_1\) serves the input-to-narrow role of A and \(L_2\) serves the narrow-to-output role of B. The factor order follows the input convention; it is not a different adaptation principle.

The paper gives this scale-storage calculation:

\[
\frac{32}{64}=0.5\quad\longrightarrow\quad
\frac8{64}+\frac{32}{64\cdot256}\approx0.127
\quad\text{bits per weight}.
\]

- 64: weight-block size for the first scales.
- 256: number of those scales per second-level scale block.
- 32 and 8: respective stored scale bit widths.

The saving is about 0.373 bits per weight. Four base bits plus about 0.127 scale bits gives roughly 4.127 bits per weight for this accounting. That is weight storage, not total training memory. This is a numeric example explicitly supplied by the paper, rather than an invented benchmark.

Paged optimizers move optimizer-state memory between CPU and GPU when needed on the discrete-GPU setup described in the paper. They address memory spikes; they do not make the optimizer state disappear. On the DGX Spark's shared memory pool, CPU placement does not create a separate larger pool (my inference from the tutorial's memory model).

Gradients must still propagate through frozen layers to reach adapters in earlier layers. The base has no trainable weight gradients, but its computation remains part of backpropagation. Attention's \(Q,K,V\) projections retain their roles, with compressed storage and adapter updates changing their implementation.

## What they showed (numbers)

The abstract reports fine-tuning a **65B model on one 48 GB GPU**. Table 4 compares 16-bit LoRA with 4-bit variants on MMLU, a multiple-choice knowledge benchmark:

| Data type | Mean 5-shot MMLU accuracy |
|---|---:|
| BFloat16 | 53.0 |
| Float4 | 52.2 |
| NormalFloat4 + double quantization | 53.1 |

The mean covers the listed model sizes and two tuning datasets. Five-shot means five examples appear in the evaluation prompt. The precision ablation supports NF4 plus double quantization matching the 16-bit LoRA comparison under those settings; it does not prove exact equivalence everywhere.

Table 6 gives Guanaco-65B a GPT-4-judged Vicuna score of **99.3% relative to ChatGPT**, compared with **70.7% for the listed Alpaca-65B**. Its reported 95% confidence interval is **4.4%**. This score ratio is not a 99.3% win rate or a universal accuracy result. The same paper warns about chatbot benchmark reliability.

Section 8 explicitly says full 16-bit fine-tuning was not compared at 33B and 65B because of resource costs. Claims about matching full fine-tuning must retain that limitation; the largest-scale baseline is 16-bit LoRA.

## Why it matters and what came after

[LoRA](hu_lora_2106.09685.md) supplies the trainable update. [Mixed Precision Training](micikevicius_mixed_precision_1710.03740.md) explains separating numerical roles. [GPTQ](https://arxiv.org/pdf/2210.17323) supplies related weight-quantization context, with a different objective. [InstructGPT](ouyang_instructgpt_2203.02155.md) explains why instruction data is useful for adaptation.

The engineering lesson is to count both values and metadata. The evaluation lesson is to distinguish compact training, instruction quality, and the judging protocol.

## Where it shows up in this tutorial

[Chapter 17.11](../../tutorial/17_linear_algebra_deeper.md) introduces QLoRA after the LoRA derivation. [Chapter 22.11](../../tutorial/22_scaling_and_systems.md) discusses quantization, and Chapter 22.12 estimates memory. `code/11_linear_algebra_lora.py` implements LoRA, not NF4 training. Chapter 28.12 revisits practical model fitting on Spark; its hardware memory model differs from the paper's discrete-GPU experiment.

## How to read the paper

Read Section 3, Equation 5, Tables 3–4, and Section 8 first. Then inspect Table 6's evaluation definition before citing its percentage. Leave codebook construction and long qualitative examples until later. Recompute the scale-storage arithmetic and list which other allocations are excluded.

## Common misreadings

Four-bit storage is not four-bit backpropagation. NF4 is not ordinary uniformly spaced int4. A relative judge score is not objective correctness. Paged state still occupies memory, and the reported 48 GB result is not a memory guarantee for arbitrary sequence lengths or hardware.

## ✅ Check yourself (3 questions, answers in italics)

1. Which parameters are updated? *The adapters; the quantized base stays frozen.*
2. What is quantized twice? *Weights first, then their block-scale metadata.*
3. What does 99.3% mean here? *A benchmark judge-score ratio relative to ChatGPT, not a win rate.*
