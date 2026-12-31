# LoRA: Low-Rank Adaptation of Large Language Models
**Edward Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, 2021** · arXiv 2106.09685 · `paper/04_post_training_and_reasoning/hu_lora_2106.09685.pdf`
**Read this when you reach:** Chapter 17 (derive and implement inexpensive adaptation) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

Fine-tuning means starting from pretrained weights and continuing training for a particular task. Updating every parameter requires gradients and optimizer state for those weights. With Adam, the optimizer also keeps running estimates of first and second moments. Large models therefore need much more training memory than the weights alone occupy.

Full fine-tuning also produces a full-sized checkpoint for every task. If several tasks share the same pretrained model, storing a separate copy for each repeats almost all the same information.

The authors ask whether the task-specific change can be represented by a much smaller set of trainable parameters, without adding permanent computation at inference.

## The key idea, in plain words

Keep the original matrix fixed. Learn an added update by multiplying two narrow matrices. The narrow middle limits the update's rank, meaning the number of independent directions it can produce.

The crucial assumption concerns the update, not the pretrained matrix. A full-rank pretrained weight can remain intact while the task-specific change uses only a small number of directions. LoRA stands for Low-Rank Adaptation.

## The method, step by step

Take a pretrained linear layer. Freeze its original weight. Add a small branch that first maps the input into a narrow vector and then maps that vector back to the output width. Train only the two branch matrices.

The paper's Equation 3, with its subsequently stated scaling made explicit, is:

\[
\Delta W=BA,\qquad
h=W_0x+\frac{\alpha}{r}BAx.
\]

- \(W_0\in\mathbb R^{d\times k}\): frozen pretrained weight.
- \(x\in\mathbb R^k\): input vector.
- \(A\in\mathbb R^{r\times k}\): trainable matrix narrowing the input.
- \(B\in\mathbb R^{d\times r}\): trainable matrix expanding it to output size.
- \(\Delta W\): unscaled low-rank update; the effective update includes \(\alpha/r\).
- \(r\): chosen adapter rank; the product's rank is at most \(r\).
- \(d,k\): output and input widths.
- \(\alpha\): scaling parameter; \(h\): output activation, not the tutorial's attention-head count.

The paper uses column-vector notation. For a square attention projection, \(d\) and \(k\) can both correspond to the tutorial's \(d_{\rm model}\), its hidden width. The LoRA rank \(r\) is independent of attention head width \(d_k\). Do not confuse the paper's input-width letter \(k\) with attention keys \(K\).

Here is an illustrative example with input and output widths 4 and rank 1. Let \(W_0=I\), the identity matrix, \(A=[1,0,1,0]\), \(B=[1,2,0,-1]^\top\), and \(x=[1,2,3,4]^\top\). With scaling 1, \(Ax=4\), so \(BAx=[4,8,0,-4]^\top\). Adding \(W_0x\) gives \(h=[5,10,3,0]^\top\). A single scalar in the middle controls a whole output direction.

A full update has \(dk\) parameters; the factors have \(r(k+d)\). In this example, that is 16 versus 8. The saving becomes substantial when rank is much smaller than both widths.

Initialize A randomly and B to zero so the branch starts with no effect. Both must not start at zero: each factor's gradient depends on the other, so that would prevent learning. The initial zero B does not prevent B from learning because A is already nonzero.

```python
# x uses PyTorch's batch-by-input convention
base = torch.nn.functional.linear(x, frozen_weight)
update = torch.nn.functional.linear(
    torch.nn.functional.linear(x, A), B
)
y = base + (alpha / rank) * update
```

After training, form the merged weight \(W_0+(\alpha/r)BA\). A single ordinary matrix multiplication then reproduces the adapted layer. The original study mainly adapts attention projections, especially query and value weights, while freezing the feed-forward network. LoRA can target other linear layers, but that is broader than the main experiment here.

## What they showed (numbers)

Table 2 reports the GLUE language-understanding benchmark average for RoBERTa-base:

| Method | Trainable parameters | GLUE average |
|---|---:|---:|
| Full fine-tuning | 125.0M | 86.4 |
| LoRA | 0.3M | 87.2 |

GLUE averages several tasks and metrics; this is not one universal accuracy percentage. The full-fine-tuning baseline is taken from prior work, as the table's asterisk indicates. The result supports competitive adaptation with few trainable parameters, not guaranteed improvement on every task.

Section 4.2 reports GPT-3 175B training memory decreasing from **1.2 TB to 350 GB**, and an adapter checkpoint of **35 MB** versus **350 GB** for the model in its stated rank-4 query/value setup. The full pretrained model is still required to use that adapter.

Table 6's rank ablation is especially useful: query/value adaptation on WikiSQL gives **73.4** at rank 1 and **73.8** at rank 8. Higher rank is not automatically much better. Table 5 further shows that distributing a parameter budget across query and value updates can beat placing it all in one projection type.

## Why it matters and what came after

[QLoRA](dettmers_qlora_2305.14314.md) additionally compresses the frozen base. [GPT-3](brown_gpt3_2005.14165.md) gives the large-model context. [Adam](https://arxiv.org/pdf/1412.6980) explains the optimizer states that make trainable parameters costly. [InstructGPT](ouyang_instructgpt_2203.02155.md) supplies a different question: what training data and objective to use.

LoRA changes how an update is parameterized. It does not decide whether the training task should be instruction following, classification, or preference optimization.

## Where it shows up in this tutorial

[Chapter 17.9](../../tutorial/17_linear_algebra_deeper.md) derives LoRA; Chapter 17.10 implements `LoRALinear`, adapts DistilBERT, and verifies merging. The code is `code/11_linear_algebra_lora.py`, with checks in `code/test_lora.py`. [Chapter 11.5](../../tutorial/11_using_transformers_in_practice.md) introduces practical fine-tuning; Chapter 22.12 uses LoRA in memory estimates for the Spark.

## How to read the paper

Read Figure 1, Section 4.1, Table 2, and Sections 7.1–7.2. Return to subspace analyses only after understanding rank and matrix shapes. Skip detailed hyperparameter grids initially. Compute the rank-1 branch above, then explicitly form BA and verify the merged result.

## Common misreadings

LoRA does not assume the base weights are low-rank. Freezing weights does not eliminate the backward computation needed through those layers. A tiny adapter checkpoint is not a standalone model. The no-extra-latency statement concerns merging into the base weight, not every dynamic adapter-serving setup.

## ✅ Check yourself (3 questions, answers in italics)

1. What matrix is constrained to low rank? *The learned update BA, not the pretrained weight.*
2. Why initialize only one factor to zero? *To preserve initial outputs while allowing nonzero gradients.*
3. What must accompany an adapter checkpoint? *The compatible pretrained base model.*
