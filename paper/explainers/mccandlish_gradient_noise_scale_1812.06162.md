# An Empirical Model of Large-Batch Training
**Sam McCandlish, Jared Kaplan, Dario Amodei, and the OpenAI Dota Team, 2018** · arXiv 1812.06162 · `paper/03_pretraining_and_scaling/mccandlish_gradient_noise_scale_1812.06162.pdf`
**Read this when you reach:** Chapter 18 (measure the signal and noise behind useful batch size) · **Difficulty:** 4 · **Time:** ~10 min

## The problem (what was broken before)

A larger batch averages more examples, making its gradient less noisy. That can reduce the number of updates needed. But it also processes more examples per update, and eventually extra averaging buys little progress. The useful batch size differs dramatically across training problems.

The paper asks whether a measurable gradient statistic can predict where diminishing returns begin. It distinguishes being efficient in total examples or compute from being efficient in the number of sequential optimizer steps.

## The key idea, in plain words

Compare the size of the average gradient with the variability of individual-example gradients. If variability is large relative to the useful signal, a larger batch helps average away noise. If the signal is already clear, extra examples mostly repeat the same direction.

The **gradient noise scale** quantifies this comparison. It is not simply the gradient norm and not the final prediction error. The paper also distinguishes an easily measured simplified scale from a version that accounts for local loss curvature.

## The method, step by step

At fixed parameters, define $G$ as the true mean gradient and $\Sigma$ as the covariance of per-example gradients. A **covariance matrix** records how gradient components vary together. For independent examples, the minibatch-gradient covariance is $\Sigma/B$, where $B$ is batch size. Independence matters: strongly correlated tokens or repeated examples need more care.

The simplified statistic is:

\[
B_{\mathrm{simple}}=\frac{\operatorname{tr}(\Sigma)}{\lVert G\rVert^2}.
\]

- $B_{\mathrm{simple}}$: simplified gradient noise scale.
- $G$: mean gradient over the underlying data distribution.
- $\Sigma$: per-example gradient covariance.
- $\operatorname{tr}(\Sigma)$: trace, the sum of coordinate variances.
- $\lVert G\rVert^2$: squared length of the mean gradient.

This is noise magnitude divided by signal magnitude. You do not need to store the full covariance matrix just to estimate its trace. Measurements from differently sized batches can separate mean-gradient magnitude from sampling variability, as described in Appendix A.1.

The local theory predicts:

\[
\Delta L_{\mathrm{opt}}(B)=
\frac{\Delta L_{\max}}{1+B_{\mathrm{noise}}/B},
\qquad
B_{\mathrm{noise}}=\frac{\operatorname{tr}(H\Sigma)}{G^\top HG}.
\]

- $\Delta L_{\mathrm{opt}}$: expected loss decrease at the locally optimal step size.
- $\Delta L_{\max}$: ideal local decrease from a noiseless gradient.
- $B$: batch size.
- $B_{\mathrm{noise}}$: curvature-weighted noise scale.
- $H$: Hessian, the matrix describing local second derivatives of loss.
- $G^\top HG$: curvature measured along the mean-gradient direction.

If curvature is equally scaled in every direction, the weighted statistic reduces to the simplified one. Real networks do not exactly satisfy this assumption. The paper treats the theory as an approximate guide and tests its predictions empirically.

A worked check directly implied by the equation: at $B=B_{\mathrm{noise}}$, progress is **50%** of the ideal maximum, as Figure 3 describes. Smaller batches lie in the noise-limited regime; much larger batches approach the maximum and offer little extra progress per step.

For a coding experiment, freeze model parameters, sample fresh batches, collect gradients and measure their mean and variability. Do not update weights between the samples if you want noise at one point. In a Transformer, the gradients belong to all trainable parameters, including the $Q,K,V$ projections; attention-head width alone does not determine the useful batch.

## What they showed (numbers)

The main comparison is predicted versus measured batch behavior, not beating a language benchmark. Appendix B, Table 1 lists ImageNet's average critical batch size as **15,000** and average simple noise scale as **30,000**. For Billion Word, measured per token, the corresponding values are **100,000** and **150,000**. The table headings use “Average,” while its caption describes critical batches early and at the end of training; do not silently relabel those numbers as a precisely defined end-only statistic.

These values are approximate predictors, not exact equality. The table also contains weaker cases, including autoencoders, so the heuristic is not uniformly accurate.

The model-size comparison in Figure 8 matters: when comparing language models at similar perplexity, noise scale is roughly independent of size. It is more closely tied to achieved performance than parameter count alone. The discussion reports that these batch limits vary over **six orders of magnitude** across the studied domains.

## Why it matters and what came after

[Goyal](goyal_linear_scaling_rule_1706.02677.md) supplies the earlier practical large-batch recipe. [Kaplan](kaplan_scaling_laws_2001.08361.md) incorporates efficient batch and compute allocation into scaling analysis. [GPT-3](brown_gpt3_2005.14165.md) explicitly uses noise measurements to guide batch choices. Together they connect an optimizer statistic to decisions about how much parallel work is useful.

## Where it shows up in this tutorial

[Chapter 18.1](../../tutorial/18_optimization_deep_dive.md) cites the noise scale and measures gradient variance in block B of `code/12_optimization_experiments.py`. Chapter 22.7 discusses effective batch size and gradient accumulation in `code/train_gpu.py`. The tutorial's formula is a simplified intuition; this paper supplies the curvature-aware derivation and its limitations.

## How to read the paper

Read Figures 3–4 and Section 2.2 first. Understand the simple scale before following the Hessian-weighted derivation. Then read Figure 8, Table 1 in Appendix B and Section 5's discussion. Skip reinforcement-learning details initially; their sampling units differ from language tokens.

Substitute batch equal to the noise scale into the progress equation. Then explain why doubling an already huge batch can increase examples processed without appreciably lowering update count.

## Common misreadings

The simple statistic and measured critical batch are related, not identical. A large gradient is not necessarily a noisy gradient. Batches measured in images, tokens and game observations are not interchangeable. The derivation's local optimal step size is also not a guarantee that an arbitrary Adam schedule will achieve its predicted progress.

## ✅ Check yourself (3 questions, answers in italics)

1. What does the covariance trace measure? *The sum of per-coordinate gradient variances.*
2. What happens at batch equal to the weighted noise scale? *Expected local progress reaches half its ideal maximum.*
3. Why estimate noise at fixed weights? *Otherwise variation in gradients also includes changes in the model itself.*
