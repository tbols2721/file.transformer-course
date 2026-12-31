# LLaMA: Open and Efficient Foundation Language Models
**Hugo Touvron, Thibaut Lavril, Gautier Izacard et al., 2023** · arXiv 2302.13971 · `paper/03_pretraining_and_scaling/touvron_llama_2302.13971.pdf`
**Read this when you reach:** Chapter 19 (understand the compact modern decoder recipe) · **Difficulty:** 3 · **Time:** ~10 min

## The problem (what was broken before)

The largest language models were costly to run and often trained on inaccessible or poorly documented data. A compute-optimal training choice does not necessarily produce the cheapest model to serve repeatedly. **Inference** means using trained weights to make predictions; its recurring cost can dominate deployment decisions.

LLaMA asks whether models trained exclusively on publicly available sources can compete while staying smaller. It deliberately spends more training on small models to improve their performance at a limited inference budget.

## The key idea, in plain words

Use a mostly familiar decoder, combine several established block improvements and train it on a large mixture of text. The main design target is a useful model at each inference size, rather than the lowest training loss for one fixed training budget.

The report says its small model keeps improving after a trillion tokens. That motivates longer pretraining. It is not a claim that repeating any tiny corpus indefinitely will produce the same benefits. Data sources, filtering and the amount of distinct information remain part of the recipe.

## The method, step by step

Prepare a mixture of CommonCrawl, C4, code, Wikipedia, books, scientific text and question-answer discussions. Tokenize with SentencePiece BPE, a method that learns subword merges, while preserving important text details and using byte fallback for unknown characters.

The model uses **pre-normalization**: normalize hidden states before a sub-block. Its normalization is **RMSNorm**, which scales a vector using its root mean square, without subtracting its coordinate mean:

\[
\operatorname{RMSNorm}(x)_i=
\frac{x_i}{\sqrt{\frac1d\sum_{j=1}^{d}x_j^2+\epsilon}}\,g_i.
\]

- $x$: one token's hidden vector.
- $i,j$: coordinate indices; $d$: vector width, tutorial $d_\text{model}$.
- $g_i$: learned scale for coordinate $i$.
- $\epsilon$: a small numerical stabilizer.
- $\operatorname{RMSNorm}(x)_i$: normalized, scaled coordinate.

This formula explains the named component; the report cites its original paper rather than deriving it. For an illustrative check, a vector with every coordinate equal to a positive constant becomes approximately all ones before learned scaling, when the stabilizer is negligible. Unlike LayerNorm, RMSNorm has not centered that vector to zero.

The feed-forward branch uses **SwiGLU**, a gated function multiplying one activated projection by another. Its intermediate width is reduced relative to a naive gated replacement to control parameter count. **RoPE**, rotary position embeddings, rotates query and key coordinates according to position, allowing their dot product to carry relative-position information.

Use causal self-attention and AdamW, which decays weights separately from Adam's gradient normalization. The reported optimizer uses $\beta_1=\mathbf{0.9}$ and $\beta_2=\mathbf{0.95}$. These coefficients control averaging of gradients and squared gradients. Cosine learning-rate decay gradually lowers the step size after warmup.

Table 2 maps directly onto code configuration: model dimension is $d_\text{model}$; “n heads” is $h$; “n layers” is stack depth. The first LLaMA uses ordinary multi-head attention, not the grouped-query attention of later relatives. A faithful architecture explanation should not silently add that later feature.

## What they showed (numbers)

Table 2 gives the nominal 7B model's actual listed size as **6.7B**, width **4,096**, **32** heads and **32** layers, trained on **1.0T** tokens. The largest row is **65.2B**, trained on **1.4T** tokens. Labels such as “7B” are rounded names, not exact counts.

Table 3's zero-shot HellaSwag accuracy is **79.2%** for LLaMA-13B against GPT-3's **78.9%**. On PIQA, physical commonsense questions, LLaMA-13B scores **80.1%** against GPT-3's **81.0%**. Thus “outperforms GPT-3 on most benchmarks” should not become “wins every task.” The 65B model reaches **84.2%** on HellaSwag.

The report bundles data, architecture and optimization choices; it does not offer a full controlled removal study of each modern component. The model-size comparisons and training curves are useful evidence, but they do not prove RMSNorm or RoPE alone caused the performance gains.

## Why it matters and what came after

[Chinchilla](hoffmann_chinchilla_2203.15556.md) explains the training-compute background and the distinction from inference-aware choices. [PaLM](chowdhery_palm_2204.02311.md) provides a much larger dense comparison. [Llama 2](touvron_llama2_2307.09288.md) extends the recipe with longer context and chat training. [Mistral](jiang_mistral_7b_2310.06825.md) later targets small-model deployment with restricted attention and shared KV heads.

## Where it shows up in this tutorial

[Chapter 18.11](../../tutorial/18_optimization_deep_dive.md) explicitly compares Llama 1's optimizer settings. [Chapter 19](../../tutorial/19_build_a_modern_gpt.md), Steps 1, 2 and 4, implements RMSNorm, RoPE and SwiGLU in `code/lab_gpt/my_gpt.py`. The tutorial also adds GQA, so its modern GPT is a synthesis, not an exact original-LLaMA reproduction.

## How to read the paper

Read the introduction's inference-budget argument, Section 2 and Tables 1–3 first. Then inspect the longer training curves and one benchmark protocol. Read the conclusion and bias evaluation before assuming public data imply neutral behavior. Skip the long related-work list initially.

By hand, normalize a constant vector with RMSNorm and compare with mean-subtracting LayerNorm. Then trace which configuration values control width, head size and feed-forward capacity.

## Common misreadings

LLaMA's original research release should not be described as an unrestricted commercial license. Publicly available data do not guarantee freedom from duplication or bias. The original model does not use GQA. Finally, training longer for cheaper inference does not contradict Chinchilla: it optimizes a different cost objective.

## ✅ Check yourself (3 questions, answers in italics)

1. Why train a smaller model longer? *Better performance at a fixed inference size can justify extra training cost.*
2. Does RMSNorm subtract the mean? *No; it normalizes using squared-coordinate magnitude.*
3. Is the tutorial's GQA part of original LLaMA? *No; it is a later component added to the tutorial's combined recipe.*
