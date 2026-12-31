# YaRN: Efficient Context Window Extension of Large Language Models
**Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole, 2023; saved revision 2026** · arXiv 2309.00071 · `paper/02_architecture/peng_yarn_2309.00071.pdf`
**Read this when you reach:** Chapter 25 (extend a RoPE model beyond its training window) · **Difficulty:** 4/5 · **Time:** ~8 min

## The problem (what was broken before)
RoPE rotates query and key feature pairs at different rates. Its relative-position identity remains mathematically valid at any position, yet a trained model can fail beyond its original context. **Context window** means the range of tokens the model can attend to in one computation.

One extension method, **position interpolation**, compresses positions so a longer sequence fits into the old positional range. This also compresses distances between nearby tokens. YaRN asks how to stretch long-distance behavior while preserving the fine positional detail that the model already learned.

## The key idea, in plain words
Treat fast and slow rotations differently. Keep fast rotations, which completed many turns during training, largely unchanged. Slow rotations that covered little of a turn need stretching. Blend between those choices for intermediate feature pairs.

Then adjust the strength of attention logits to account for the longer context. YaRN combines this frequency adjustment with **attention scaling**. It is a recipe for modifying an existing RoPE model and fine-tuning it, not a new attention layer that bypasses the cost of reading long inputs.

## The method, step by step
The paper uses a feature pair's wavelength, the number of token steps needed for a complete turn. Its construction can be written:

\[
r_i=\frac{L\theta_i}{2\pi},\quad
\gamma_i=\operatorname{clip}\left(\frac{r_i-\alpha}{\beta-\alpha},0,1\right),\quad
\theta'_i=(1-\gamma_i)\frac{\theta_i}{s}+\gamma_i\theta_i.
\]

- \(i\): rotary feature-pair index.
- \(L\): original pretraining context length.
- \(\theta_i\): original radians of rotation per token for this pair.
- \(r_i\): number of complete turns across the original window.
- \(\alpha,\beta\): lower and upper transition thresholds.
- \(\operatorname{clip}\): limit a value to the specified interval.
- \(\gamma_i\): fraction of the unchanged-frequency component.
- \(s\): target context extension factor.
- \(\theta'_i\): adjusted rotation frequency.

This follows the PDF's ramp in turn-count space. Some software expresses the transition using feature-index bounds; inspect the actual implementation before assuming every ramp is identical. The paper recommends \(\alpha=1\) and \(\beta=32\) for the Llama family, while saying thresholds should be tuned case by case.

The second component scales logits by \(1/t\), where:

\[
\sqrt{1/t}=1+0.1\ln s,\qquad
A=\operatorname{softmax}\left(\frac{QK^\top}{t\sqrt{d_k}}\right).
\]

- \(t\): attention temperature; decreasing it sharpens attention probabilities.
- \(\ln\): natural logarithm.
- \(Q,K\): position-adjusted queries and keys.
- \(d_k\): head width, corresponding to the paper's attention dimension.
- \(A\): attention-weight matrix.

A **temperature** is a divisor applied to logits before softmax. Multiply both queries and keys by \(\sqrt{1/t}\) to get the required dot-product multiplier. Scaling only one by that square root would give the wrong factor.

Teaching example: let the extension factor be two. A slow pair below the lower threshold halves its frequency; a fast pair above the upper threshold keeps it. A pair halfway through the ramp uses three-quarters of its original frequency. These fractions follow directly from the interpolation equation and are not benchmark measurements. The attention multiplier can be computed separately from the logarithm, so it should not be confused with the frequency stretch.

```python
turns = old_length * theta / (2 * math.pi)
blend = ((turns - alpha) / (beta - alpha)).clamp(0, 1)
new_theta = theta / stretch * (1 - blend) + theta * blend
# Build rotary tables with new_theta, then apply the attention scale.
```

After modifying frequencies and scaling, continue training on longer examples. This lets the model adapt to changed geometry. It still needs suitable data and memory for long sequences. A low-cost positional adjustment does not remove attention's computational burden.

## What they showed (numbers)
Table 1 evaluates ten long Proof-pile documents. For Llama 2 **7B**, YaRN with extension scale **16**, trained for **400** steps, gets perplexity **2.42** at **65,536** tokens but **greater than 10¹** at **131,072**. After another **200** steps with scale **32**, it gets **2.37** at **131,072**. The corresponding **13B** result is **2.24**. Perplexity is lower when prediction is better.

Appendix Table 5's controlled comparison uses LLaMA **7B**, scale **16**, and **400** fine-tuning steps. At **32,768** tokens, position interpolation scores **3.57**, NTK-aware interpolation **8.49**, NTK-by-parts **2.81**, and YaRN **2.77**. Comparing YaRN with NTK-by-parts is the important component ablation: it shows the extra contribution of attention scaling in that setting.

The abstract reports **10×** fewer tokens and **2.5×** fewer training steps than previous methods. These are the paper's comparisons, not guaranteed savings for arbitrary checkpoints. The PDF prints some large perplexities as superscripts; “greater than 10¹” preserves the extracted magnitude without guessing a flattened string.

## Why it matters and what came after
[RoPE](su_roformer_rope_2104.09864.md) is the prerequisite. [ALiBi](press_alibi_2108.12409.md) offers another positional rule. [FlashAttention 2](https://arxiv.org/pdf/2307.08691) addresses execution efficiency for long attention. [StreamingLLM](xiao_streamingllm_attention_sinks_2309.17453.md) keeps memory bounded by forgetting most old tokens, which is a different objective from making them all available.

## Where it shows up in this tutorial
[Chapter 25.7](../../tutorial/25_efficient_attention_and_ssms.md) derives interpolation and YaRN and measures them in `code/17_efficient_attention.py`. Chapter 12.6 previews frequency stretching. The chapter explicitly warns that its tiny training window has different frequency coverage from a large pretrained model, so its results should not be substituted for this paper's table.

## How to read the paper
Read Sections 3.2 and 3.3, Table 1, and Appendix Table 5. Leave dynamic scaling and broader benchmark comparisons for later. Compute a slow pair, a fast pair, and an intermediate pair by hand, then check why scaling both query and key squares the multiplier.

## Common misreadings
YaRN is more than uniformly dividing all frequencies. Its temperature changes logits, not token positions. A larger configured window is not proof of reliable retrieval everywhere. Fine-tuning remains central to many reported results.

## ✅ Check yourself (3 questions, answers in italics)
1. Which pairs are most compressed? *Slow pairs that completed few turns during training.*
2. Why multiply both Q and K by a square root? *Their dot product receives the full desired multiplier.*
3. Does YaRN make long attention free? *No; it changes positional behavior, not the need to process the retained context.*
