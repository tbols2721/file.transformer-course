# Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation
**Ofir Press, Noah A. Smith, Mike Lewis, 2021; ICLR 2022** · arXiv 2108.12409 · `paper/02_architecture/press_alibi_2108.12409.pdf`
**Read this when you reach:** Chapter 25 (compare alternatives for handling longer contexts) · **Difficulty:** 3/5 · **Time:** ~8 min

## The problem (what was broken before)
A Transformer can evaluate a positional formula at a new position without necessarily making useful predictions there. The authors show that models using sinusoidal or rotary positions can deteriorate when evaluation sequences exceed training length. **Extrapolation** means operating beyond the range seen during training.

Training on long sequences costs more memory and time. The paper asks whether a model can train on shorter sequences and use longer ones at evaluation. This concerns both predictive quality and efficiency. Writing down angles or embeddings for extra positions is only the beginning of the problem.

## The key idea, in plain words
Remove position embeddings and subtract a distance-dependent penalty from each attention score. Farther-away tokens receive larger penalties. Each head uses its own fixed slope, so some heads prefer very local information and others have a gentler preference.

The method is called **attention with linear biases**, or ALiBi. A **bias** here is an additive score adjustment, not a learned offset in a linear layer. Its distance rule remains defined at any length without extending a position table.

## The method, step by step
For a causal attention head, a tutorial-scaled expression is:

\[
a_{ij}=\operatorname{softmax}_{j\le i}
\left(\frac{q_i^\top k_j}{\sqrt{d_k}}-m(i-j)\right).
\]

- \(i\): current query position.
- \(j\): an accessible key position at or before \(i\).
- \(q_i,k_j\): query and key vectors for this head.
- \(d_k\): key-vector width.
- \(m\): this head's fixed positive slope.
- \(a_{ij}\): normalized attention weight assigned to position \(j\).
- \(\operatorname{softmax}_{j\le i}\): softmax over only the unmasked positions.

The paper describes adding its linear bias to the attention scores; the expression above makes the tutorial's usual dot-product scaling explicit. Apply the bias to the score before softmax. Do not subtract it from the resulting probabilities, because that can produce negative values and destroy normalization.

First compute ordinary attention logits, meaning the numbers that softmax will convert to probabilities. Build a matrix of query-minus-key distances. Multiply it by a head-specific slope and subtract it. Apply the causal mask and then softmax. Future tokens must remain inaccessible even though a naive distance formula could assign them a favorable score.

Teaching example: consider three accessible keys at distances two, one, and zero. If their content scores are all zero and the illustrative slope is one-half, biased scores become minus one, minus one-half, and zero. Their softmax weights are approximately **0.186, 0.307, 0.506**, rounded hand calculations rather than experimental results. The model favors the nearest token but can still attend farther away when a content score is sufficiently strong.

```python
# positions: [tokens]; slopes: [heads]
distance = positions[:, None] - positions[None, :]
scores = scores - slopes[:, None, None] * distance
scores = scores.masked_fill(distance < 0, float('-inf'))
weights = scores.softmax(dim=-1)
```

The actual slope recipe spreads heads across different scales. Slopes are fixed rather than learned. This creates an **inductive bias**, a preference built into the architecture before data fitting: nearby information is preferred unless content outweighs the distance penalty.

Longer evaluation also changes the distribution of available context. Early predictions in an ordinary evaluation chunk have little left context; later predictions have more. The appendix investigates this effect using sliding-window evaluation, so read the evaluation protocol alongside any perplexity comparison.

## What they showed (numbers)
Appendix Table 12 evaluates **1.3 billion** parameter models on CC100+RoBERTa after **50,000** updates. An ALiBi model trained at length **1024**, evaluated at **2048**, has validation perplexity **8.92**. A sinusoidal model trained at **1024** gets **48.85** at that evaluation length. A sinusoidal model trained directly at **2048** gets **8.83**.

The shorter ALiBi run uses **26.2 GB** and **5.9k hours**, compared with **29.3 GB** and **6.7k hours** for the longer sinusoidal run. Those are reported training-resource quantities from this setup, not a hardware-independent prediction.

The revealing length comparison also shows a limit: ALiBi trained at **512** has perplexity **9.30** at evaluation length **1024**, but **9.54** at **2048**. More context does not automatically improve predictions forever. Appendix B's evaluation ablations distinguish benefits from additional usable context and benefits from fewer early predictions with almost no history.

## Why it matters and what came after
[RoPE](su_roformer_rope_2104.09864.md) encodes relative position through rotations rather than penalties. [YaRN](peng_yarn_2309.00071.md) extends existing RoPE models. [StreamingLLM](xiao_streamingllm_attention_sinks_2309.17453.md) maintains stable streaming with a bounded cache. These answer related but different questions: positional representation, extending usable context, and surviving a long-running stream.

## Where it shows up in this tutorial
[Chapter 12.1](../../tutorial/12_after_the_paper.md) lists ALiBi in the architecture timeline. Chapter 25.7 explicitly summarizes ALiBi in the “Two more tricks” paragraph. `code/17_efficient_attention.py` implements the chapter's RoPE extension experiments; the brief ALiBi discussion does not amount to a full ALiBi implementation or reproduction. The Python block above is explanatory pseudocode.

## How to read the paper
Read Section 3's method, the main extrapolation plots, and Appendix Table 12. Then inspect Appendix B's sliding-window analysis. Compute the distance penalties and softmax for a few keys by hand. Skip the full benchmark grid initially, but never skip the evaluation lengths attached to quoted perplexities.

## Common misreadings
ALiBi is not a hard sliding window. Distant tokens remain accessible. Fixed slopes are not learned positional embeddings. A formula defined at all lengths is not evidence of perfect long-range retrieval. Training and evaluation length must be reported separately.

## ✅ Check yourself (3 questions, answers in italics)
1. Where is the distance term added? *To attention logits before softmax.*
2. Can content overcome a distance penalty? *Yes; the final score combines both.*
3. Does longer evaluation always improve ALiBi? *No. Its useful extrapolation depends on the trained model and evaluation setup.*
