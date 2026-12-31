# Root Mean Square Layer Normalization
**Biao Zhang, Rico Sennrich, 2019** · arXiv 1910.07467 · `paper/02_architecture/zhang_sennrich_rmsnorm_1910.07467.pdf`
**Read this when you reach:** Chapter 12 (replace LayerNorm in the modern block) · **Difficulty:** 2/5 · **Time:** ~8 min

## The problem (what was broken before)
Layer normalization computes a mean, subtracts it, and divides by a standard deviation for each feature vector. This helps stabilize training, but those reductions and elementwise operations cost time. A **reduction** combines many numbers into one, such as computing a mean.

The authors ask whether subtracting the mean is necessary. Their concern is not that LayerNorm fails. It is that a useful operation might include work that can be removed without sacrificing model quality. They test both recurrent models, which update their state one step at a time, and Transformers.

## The key idea, in plain words
Normalize the overall size of a vector without moving its center. The **root mean square**, or RMS, is the square root of the mean of squared feature values. RMSNorm divides by that quantity and applies a learned gain.

This retains **rescaling invariance**: multiplying an input by a positive constant largely cancels when both numerator and denominator scale together. It drops **recentering invariance**: adding the same constant to every feature can change the result. These are different properties, and the paper argues that the first is sufficient in its experiments.

## The method, step by step
For the paper's summed input vector \(a\), its core equations are:

\[
\operatorname{RMS}(a)=\sqrt{\frac{1}{n}\sum_{i=1}^{n}a_i^2},
\qquad \bar a_i=\frac{a_i}{\operatorname{RMS}(a)}g_i.
\]

- \(a\): the vector to normalize, usually one token's features in a Transformer.
- \(a_i\): feature at index \(i\).
- \(n\): number of features; the tutorial calls this \(d_{\text{model}}\).
- \(\operatorname{RMS}(a)\): one shared size estimate for that vector.
- \(g_i\): learned gain for feature \(i\).
- \(\bar a_i\): normalized and rescaled output feature.

The paper distinguishes this normalization from a subsequent learned bias or activation in a layer. The tutorial's implementation uses a gain without a bias and adds a small positive \(\epsilon\) inside the square root to avoid dividing by zero. That numerical safeguard slightly changes exact invariance near zero.

Teaching example: take \(a=(1,1,3,3)\), with every gain equal to one. The mean square is \((1+1+9+9)/4=5\). RMSNorm returns \((1,1,3,3)/\sqrt5\). Its mean is still positive. LayerNorm instead subtracts the mean of two and, ignoring its numerical safeguard, returns \((-1,-1,1,1)\). This is a real behavioral difference, not merely another way to calculate the same answer.

Now multiply the original vector by two. Its RMS also doubles, so its normalized direction is unchanged. Add two to each feature instead, and the result changes. Computing these two cases is a useful way to understand what the method preserves.

```python
# x: [batch, tokens, features]; weight: [features]
z = x.float()  # keep the reduction in full precision
scale = (z.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
y = (z * scale).to(x.dtype) * weight
```

The axis matters: normalize features within each token, not across different tokens or examples. `keepdim=True` preserves an axis of length one so multiplication broadcasts correctly.

The authors also propose **partial RMSNorm**, or pRMSNorm: estimate RMS from a subset of features. The goal is to reduce the size-estimation work further. It is an approximation to full RMSNorm, and faster arithmetic does not guarantee a faster framework implementation.

## What they showed (numbers)
Table 4 reports Transformer translation on WMT14 English-to-German. LayerNorm achieves **26.6** on Test14 and **27.7** on Test17; RMSNorm achieves **26.8** and **27.7**. These are SacreBLEU scores, computed with a standardized BLEU tool.

Time per thousand training steps falls from **248 ± 1.31 seconds** for LayerNorm to **231 ± 0.04 seconds** for RMSNorm, reported as **6.9%** faster. pRMSNorm reaches **26.5/27.8** and **225 ± 1.63 seconds**, a reported **9.3%** reduction. These Transformer timings use a Tesla V100. The unnormalized Transformer fails to train.

The important ablation estimates RMS from only **6.25%** of features. It often preserves quality, but the authors note that tensor slicing can make the partial version slower in some implementations. The abstract's **7%–64%** running-time reduction spans different models; it is not a universal Transformer speedup.

## Why it matters and what came after
[LayerNorm](https://arxiv.org/pdf/1607.06450) is the starting point. [Xiong's normalization analysis](xiong_on_layer_normalization_2002.04745.md) explains where to put a normalization operation. [LLaMA](touvron_llama_2302.13971.md) uses RMSNorm in a later language-model recipe. Together they separate three questions: what statistic to compute, where to normalize, and how to implement it efficiently.

## Where it shows up in this tutorial
[Chapter 12.4](../../tutorial/12_after_the_paper.md) introduces RMSNorm. Chapter 19, Step 1 builds `RMSNorm` in `code/lab_gpt/my_gpt.py`; `code/07_modern_blocks.py` contains the shorter demonstration. Chapter 31.12 discusses generated GPU code for RMSNorm in `code/nvidia/triton_kernels.py`. Those hardware measurements are separate from this paper's results.

## How to read the paper
Read Section 3's definition, Table 1's invariance comparison, and Table 4 first. Then read the partial-normalization proposal and conclusion. Skip the recurrent-model implementation details on the first pass. Compute RMSNorm and LayerNorm on the same nonzero-mean vector by hand.

## Common misreadings
RMSNorm does not force a zero mean. Comparable BLEU does not mean identical activations. Removing one reduction does not guarantee the abstract's largest speedup on another GPU. Partial RMSNorm is optional, not part of every RMSNorm implementation.

## ✅ Check yourself (3 questions, answers in italics)
1. Which statistic is removed? *The mean used for recentering.*
2. Which axis should a Transformer normalize? *The feature axis within each token.*
3. Why can pRMSNorm fail to be faster? *Subset selection and framework overhead can outweigh the saved reduction work.*
