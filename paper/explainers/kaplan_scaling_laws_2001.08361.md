# Scaling Laws for Neural Language Models
**Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, Dario Amodei, 2020** · arXiv 2001.08361 · `paper/03_pretraining_and_scaling/kaplan_scaling_laws_2001.08361.pdf`
**Read this when you reach:** Chapter 12 (turn model size and training budget into measurable choices) · **Difficulty:** 3 · **Time:** ~10 min

## The problem (what was broken before)

Training a large model consumes limited compute: arithmetic operations performed by processors. Before spending that budget, you must choose parameter count, dataset size and training duration. Trial and error at the final scale is expensive.

The paper asks whether small experiments reveal regular relationships that predict larger runs. Its target is held-out language-model cross-entropy, not a direct measure of reasoning or human preference. A held-out set contains text excluded from training and checks whether predictions generalize.

## The key idea, in plain words

Loss falls approximately along smooth power-law curves as the limiting resource grows. A **power law** means multiplying a resource by a fixed factor multiplies the predicted loss by another fixed factor. On logarithmic axes, it looks like a straight line.

The surprising practical conclusion is that, under this paper's fitted compute-allocation recipe, relatively large models trained for a comparatively modest duration can be efficient. You need not train every candidate all the way to its best attainable loss. This is a result within the experiments and assumptions, not a universal instruction to prefer the biggest model.

## The method, step by step

Train families of causal Transformer language models while varying model size, data and available training compute. Separate regimes where one resource limits performance. Section 1.2 summarizes the model-limited and data-limited fits:

\[
L(N)=\left(\frac{N_c}{N}\right)^{\alpha_N},\qquad
L(D)=\left(\frac{D_c}{D}\right)^{\alpha_D}.
\]

- $L$: held-out cross-entropy loss.
- $N$: non-embedding parameter count; embedding tables are excluded here.
- $D$: dataset size measured in tokens.
- $N_c,D_c$: fitted resource scales for these data and conventions.
- $\alpha_N,\alpha_D$: positive fitted exponents specifying the slope of improvement.

The summary gives $\alpha_N\approx\mathbf{0.076}$ and $\alpha_D\approx\mathbf{0.095}$. The compute-limited exponent is approximately **0.050** when compute is allocated optimally. These are fitted regularities, not constants of nature. The first curve assumes enough data and sufficient training; the second addresses sufficiently large models with restricted data. Do not use both independently when neither assumption holds.

A worked calculation quoted in the paper: doubling $N$ multiplies the predicted model-limited loss by $2^{-\alpha_N}\approx\mathbf{0.95}$. That means a modest proportional loss improvement despite doubling parameters. It does not mean accuracy rises by the same proportion. Derivation: divide the formula at twice the model size by the formula at the original size; $N_c$ cancels.

For a practical miniature study, keep tokenization and evaluation text fixed, train several capacities, and compare validation loss at matched budgets. A schematic fitting loop is:

```python
# Fit only a regime where one resource is the bottleneck.
log_resource = log(measured_parameter_counts)
log_loss = log(measured_validation_losses)
slope, intercept = linear_fit(log_resource, log_loss)
alpha = -slope
```

The tutorial's $d_\text{model}$, head count $h$ and feed-forward width $d_\text{ff}$ affect $N$, but $N$ is not one of those dimensions. $Q,K,V$ determine attention computation; scaling laws summarize complete training runs rather than replacing attention's equations.

## What they showed (numbers)

This paper's headline evidence is curves, not a task leaderboard. Equations 1.1–1.3 summarize exponents **0.076**, **0.095** and **0.050** for model size, data and optimally allocated compute. The paper reports trends spanning more than **seven orders of magnitude** for some relationships. That refers to resource ranges, not seven orders of improvement in loss.

Table 1 provides parameter and forward-compute accounting, which makes the fits reproducible. The architecture comparisons show relatively weak effects from depth and width over a substantial tested range at comparable size. That is the ablation most relevant to the headline: scale explains much of the variation within these families.

There is no single baseline score “beaten.” Later [Chinchilla](hoffmann_chinchilla_2203.15556.md) explicitly contrasts compute-optimal parameter and token allocation with this work. Preserve that historical distinction rather than mixing their recommendations.

## Why it matters and what came after

[GPT-2](radford_gpt2_web.md) supplies a decoder scaling example. [GPT-3](brown_gpt3_2005.14165.md) explores task behavior at larger scale. [Chinchilla](hoffmann_chinchilla_2203.15556.md) revises the resource balance using different experiments. [McCandlish's batch study](mccandlish_gradient_noise_scale_1812.06162.md) explains why batch size also affects efficient allocation. These papers connect loss prediction to training decisions, with different scopes and assumptions.

## Where it shows up in this tutorial

[Chapter 12.11](../../tutorial/12_after_the_paper.md) directly introduces Kaplan's power law. Chapter 19 Step 11 exposes capacity choices in `code/lab_gpt/my_gpt.py`. Chapter 22.5 computes training cost with `code/15_systems_memory_and_flops.py`. The tutorial lets you change the relevant quantities; its tiny runs are not enough to establish these large-scale empirical laws.

## How to read the paper

Read Section 1.2 and Figure 1 first, then Section 2's counting conventions and Table 1. Follow the separate model-limited and data-limited experiments before reading the compute frontier, the best achievable loss at each budget. Skip detailed fitting appendices on a first pass.

Compute the doubling ratio by hand. Then identify which resource is assumed plentiful in the curve you are using. That second step matters as much as the arithmetic.

## Common misreadings

A power law in loss is not a power law in every benchmark score. “Architecture matters less” applies within tested choices, not arbitrary networks. $N$ excludes embeddings here. Finally, the compute allocation is an empirical historical result; Chinchilla's later near-equal scaling of tokens and parameters is a different fit.

## ✅ Check yourself (3 questions, answers in italics)

1. What does the exponent control? *The proportional rate at which loss improves when the resource grows.*
2. Why can a fit fail for your run? *Its data, tokenizer, optimization or bottleneck may differ from the fitted regime.*
3. Does doubling parameters halve predicted loss? *No; the paper's model-limited doubling factor is about 0.95.*
