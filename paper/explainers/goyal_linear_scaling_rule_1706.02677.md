# Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour
**Priya Goyal, Piotr Dollár, Ross Girshick, Pieter Noordhuis, Lukasz Wesolowski, Aapo Kyrola, Andrew Tulloch, Yangqing Jia, Kaiming He, 2017 (preprint; revised 2018)** · arXiv 1706.02677 · `paper/03_pretraining_and_scaling/goyal_linear_scaling_rule_1706.02677.pdf`
**Read this when you reach:** Chapter 18 (understand batch-size changes and learning-rate warmup) · **Difficulty:** 3 · **Time:** ~10 min

## The problem (what was broken before)

Adding more processors does not automatically make training faster. Each processor needs enough work, but using a larger global batch means fewer optimizer updates per pass through the dataset. Reusing the old learning rate can therefore change the learning trajectory.

This paper studies image classification with ResNet-50, a convolutional residual network, rather than a Transformer. Its connection to the tutorial is optimization: how to preserve useful progress when batch size grows and how to stabilize the start of training.

## The key idea, in plain words

When batch size grows by a factor, grow the stochastic gradient descent learning rate by that factor, and increase it gradually during the first part of training. **Stochastic gradient descent**, or SGD, updates weights using the average gradient from a minibatch. A **global batch** contains all examples contributing to one synchronized update across workers.

The proposed linear scaling rule approximates the effect of several smaller updates with one larger update. **Warmup** means beginning with a smaller step size and ramping toward the desired rate. It addresses the period when the model changes too quickly for the approximation to be reliable.

## The method, step by step

Let a small batch contain $n$ examples. Compare $k$ SGD updates on successive small batches with one update on their union. In the paper's notation, the large-batch update is:

\[
\widehat w_{t+1}=w_t-\widehat\eta\frac1{kn}
\sum_{j<k}\sum_{x\in\mathcal B_j}\nabla l(x,w_t),
\qquad\widehat\eta=k\eta.
\]

- $w_t$: model parameters before updating at step $t$.
- $\widehat w_{t+1}$: parameters after the large-batch update.
- $n$: examples in one small batch.
- $k$: number of small batches merged into the large batch.
- $\mathcal B_j$: small batch indexed by $j$.
- $x$: a training example.
- $l(x,w)$: loss for that example at parameters $w$.
- $\nabla l$: gradient of that loss with respect to weights.
- $\eta$: original learning rate; $\widehat\eta$: scaled rate.

Why does the factor make sense? Averaging over $kn$ examples introduces an extra divisor of $k$ compared with summing the small-batch updates. Multiplying the step size by $k$ cancels it. But cancellation alone is not enough: all gradients in the large update are evaluated at $w_t$, whereas small updates recompute gradients after each change. The approximation assumes those gradients stay similar.

A worked calculation using the report's actual settings: the baseline has batch **256** and rate **0.1**. Increasing to **8,192** examples gives a factor of **32**, so the target learning rate becomes **3.2**. During the first **five** epochs, the proposed gradual warmup ramps from the starting rate toward the target. An **epoch** is one pass through the training dataset.

In synchronous data parallelism, each worker computes a local gradient and the workers combine them before updating. The result must represent a mean over the global batch. A coding sketch is:

```python
# Schematic: aggregate sums, then normalize once globally.
local_sum = sum_example_gradients(local_examples)
global_sum = sum_across_workers(local_sum)
grad = global_sum / global_example_count
weights -= current_learning_rate * grad
```

Frameworks may average gradients automatically, so avoid dividing twice. Gradient accumulation, collecting gradients from several microbatches before updating, can mimic a larger effective batch but does not create more hardware parallelism. This rule has no direct dependence on tutorial $d_\text{model}$, $Q,K,V$ or head count: it concerns the optimizer around the network.

## What they showed (numbers)

Table 1 reports ImageNet top-1 validation error of **23.60% ±0.12** for the batch-256 baseline and **23.74% ±0.09** for batch-8k training with gradual warmup. Top-1 error counts images whose highest-scored class is wrong. The table reports means and standard deviations over **five** runs, not confidence intervals.

The decisive ablation is warmup: without warmup, the large batch gives **24.84% ±0.37**; constant warmup gives **25.88% ±0.56**. Gradually increasing the rate is materially better in this setting.

The abstract reports training with **256 GPUs** in about **one hour**, with roughly **90%** scaling efficiency from **8** to **256 GPUs**. The method maintains comparable error up to batch **8,192**, but the paper does not establish unlimited linear batch scaling. Its benchmark and optimizer differ from the tutorial's Adam-trained decoder.

## Why it matters and what came after

[McCandlish's noise-scale study](mccandlish_gradient_noise_scale_1812.06162.md) explains why useful batch size eventually saturates. [GPT-3](brown_gpt3_2005.14165.md) discusses large token batches with a different optimizer. [Adam](kingma_adam_1412.6980.md) gives the adaptive optimizer used in the tutorial. This history explains why a useful SGD heuristic should not be copied blindly into every language-model training run.

## Where it shows up in this tutorial

[Chapter 18.1](../../tutorial/18_optimization_deep_dive.md) explicitly cites Goyal's rule; Chapter 18.4 studies warmup in `code/12_optimization_experiments.py`. [Chapter 22.7 and 22.9](../../tutorial/22_scaling_and_systems.md) connect effective batch size and distributed execution in `code/train_gpu.py`. Those lab experiments illustrate the concepts; they are not reproductions of the ImageNet result.

## How to read the paper

Read Section 2's update comparison and warmup subsection first. Then inspect Table 1 and Figure 1's batch-size limit. Leave networking and reduction algorithms until Chapter 22 makes distributed execution familiar.

Compute the reported batch multiplier and learning rate by hand. Then write where the small updates evaluate gradients versus where the large update evaluates them. That difference is the condition behind the rule.

## Common misreadings

Linear scaling is an approximation, not an identity. A large global batch is not the same as a large per-worker batch. Warmup does not guarantee stability at arbitrary rates. Finally, SGD on images and Adam on token sequences need not share the same learning-rate scaling behavior.

## ✅ Check yourself (3 questions, answers in italics)

1. What rate follows from the reported batch multiplier? *The target is 3.2, obtained by multiplying 0.1 by 32.*
2. Why does early training challenge the rule? *Gradients can change substantially between the small updates being approximated.*
3. Does accumulation itself accelerate computation? *No; it changes effective batch size without adding parallel hardware.*
