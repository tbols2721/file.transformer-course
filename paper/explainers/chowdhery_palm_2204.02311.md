# PaLM: Scaling Language Modeling with Pathways
**Aakanksha Chowdhery, Sharan Narang, Jacob Devlin et al., 2022** · arXiv 2204.02311 · `paper/03_pretraining_and_scaling/chowdhery_palm_2204.02311.pdf`
**Read this when you reach:** Chapter 12 (connect few-shot learning to the modern block recipe) · **Difficulty:** 3 · **Time:** ~10 min

## The problem (what was broken before)

GPT-3 showed that a large frozen language model could perform tasks from prompt examples. It remained unclear how far that trend continued and what infrastructure could efficiently train an even larger dense model. A **dense** model uses its full layer computations for each token, rather than routing the token to a small subset of experts.

PaLM studies scale together with practical architecture and systems decisions. The report is broad: language understanding, reasoning, code, translation, memorization and bias. Its contribution is a demonstrated training-and-evaluation recipe, not a single replacement for the attention equation.

## The key idea, in plain words

Train a large causal Transformer using Pathways, a system coordinating computation across accelerator groups. Combine established block components with a parallel arrangement of attention and feed-forward branches. Then evaluate the pretrained model using prompts, including prompts that demonstrate intermediate reasoning.

**Chain of thought** is text describing intermediate steps before the answer. Here it is supplied in demonstrations and generated as part of the continuation. It is an evaluation technique layered on ordinary language-model pretraining, not a new requirement in every training example.

## The method, step by step

Pretrain model sizes of **8B**, **62B** and **540B** parameters. The flagship sees **780B** tokens. The report uses **6,144 TPU v4 chips**, Google's accelerator hardware, with Pathways spanning multiple TPU groups. This hardware count describes the reported experiment; it is not a requirement for understanding or implementing a tiny decoder.

The architecture's central rearrangement is:

\[
y=x+\operatorname{MLP}(\operatorname{LayerNorm}(x))
+\operatorname{Attention}(\operatorname{LayerNorm}(x)).
\]

- $x$: input hidden states for a Transformer block.
- $y$: output hidden states with the residual addition.
- $\operatorname{LayerNorm}$: normalization across a token's hidden coordinates.
- $\operatorname{Attention}$: causal attention over token positions.
- $\operatorname{MLP}$: the position-wise feed-forward network, using SwiGLU here.

Both branches read normalized $x$. In a sequential block, the feed-forward branch instead receives the result after the attention residual update. **SwiGLU** is a gated feed-forward transformation: one learned projection is passed through a smooth activation and multiplied elementwise by another projection.

An illustrative scalar reduction, not a paper measurement: if attention contributes $a$ and the feed-forward branch contributes $b$, the output is $x+a+b$. The subtlety is that $b$ was computed from the original normalized input, not from $x+a$. In the real model these are vectors of tutorial width $d_\text{model}$.

PaLM also uses **multi-query attention**: several query heads share a single set of keys and values. This shrinks the stored **KV cache**, the past keys and values reused during token-by-token generation. Rotary position embeddings encode position by rotating query and key coordinates. The report shares input and output embeddings and removes biases from dense layers and normalization.

Its attention notation uses $k$ for head count and $h$ for head width. These correspond to tutorial $h$ and $d_k$, respectively. Keep that mapping explicit: the same letter does not always name the same dimension.

Training still minimizes next-token cross-entropy. To reproduce the block idea in code, compute both branches before updating the residual stream, the sequence of hidden vectors carried through the stack.

## What they showed (numbers)

Table 6 reports five-shot MMLU averages of **25.3** for PaLM-8B, **53.7** for PaLM-62B and **69.3** for PaLM-540B, against **67.5** for Chinchilla-70B in that table. These scores support continued benefits from scale in this family; Chinchilla remains a much smaller competitive comparison.

Table 4's few-shot LAMBADA exact-match result is **89.7** with **8** demonstrations, compared with the previous **87.2** using **15**. Prompt settings differ, so this is not a controlled comparison of model size alone. The conclusion reports improvements over earlier per-task LM results on **28 of 29** English benchmarks.

Section 2 says parallel branches yield roughly **15%** faster training at large scale. Its architecture ablation finds a small quality degradation at **8B**, but none at **62B**. Quality neutrality at **540B** is an extrapolation stated by the authors, not a measured isolated ablation at that size.

## Why it matters and what came after

[GPT-3](brown_gpt3_2005.14165.md) supplies the few-shot evaluation pattern. [Chinchilla](hoffmann_chinchilla_2203.15556.md) contrasts dense scale with token allocation. [LLaMA](touvron_llama_2302.13971.md) adopts several similar components in smaller models. [The SwiGLU paper](shazeer_glu_variants_swiglu_2002.05202.md) explains the feed-forward gate separately, so read it when the branch's internal computation feels unfamiliar.

## Where it shows up in this tutorial

The README gives no substantive PaLM citation. It belongs alongside [Chapter 12.3 and 12.7](../../tutorial/12_after_the_paper.md), on modern blocks and shared keys/values, and Chapter 22.5's compute accounting in `code/15_systems_memory_and_flops.py`. `code/lab_gpt/my_gpt.py` provides related building blocks but uses its own residual layout; it does not reproduce PaLM's parallel block.

## How to read the paper

Read the abstract and Section 2 before the infrastructure detail. Then inspect Table 6 and one reasoning example with its prompt. Read the conclusion and memorization discussion before treating benchmark gains as general reliability. Save the long multilingual tables for later.

Draw the sequential and parallel residual blocks by hand. Mark exactly which tensor each branch receives; that is the architectural change hidden inside a short equation.

## Common misreadings

PaLM is not a mixture-of-experts model. Parallel branches do not change the causal mask or allow future-token leakage. Reasoning demonstrations are part of the prompt, not proof that the generated explanation faithfully describes internal computation. Finally, results at different shot counts should not be presented as a matched experiment.

## ✅ Check yourself (3 questions, answers in italics)

1. What input does the parallel feed-forward branch receive? *The normalized original block input.*
2. Why share keys and values? *To reduce decoding cache and memory traffic while retaining multiple query heads.*
3. Was parallel-block quality neutrality tested directly at 540B? *No; the report extrapolates from the smaller-scale ablations.*
