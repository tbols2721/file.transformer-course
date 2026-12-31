# Decoupled Weight Decay Regularization
**Ilya Loshchilov, Frank Hutter, 2017; ICLR 2019** · arXiv 1711.05101 · `paper/02_architecture/loshchilov_hutter_adamw_1711.05101.pdf`
**Read this when you reach:** Chapter 18 (separate Adam updates from weight shrinkage) · **Difficulty:** 3/5 · **Time:** ~8 min

## The problem (what was broken before)
**Regularization** is a training choice intended to improve predictions on unseen examples, often by discouraging overly large parameters. Two familiar choices are an L2 penalty added to the loss and weight decay applied directly to parameters. **L2** refers to the squared Euclidean length, the sum of squared parameter values.

For ordinary stochastic gradient descent, these choices can produce equivalent updates after adjusting their coefficients. That equivalence does not hold for Adam, which scales each coordinate using its gradient history. Libraries and discussions had often used “weight decay” for an L2 loss penalty anyway. The paper shows that this naming hides a meaningful algorithmic difference.

## The key idea, in plain words
Let Adam handle the data-loss gradient. Separately shrink the parameters. Do not send the shrinkage term through Adam's running averages and coordinate-dependent denominator.

The modified optimizer is **AdamW**, where W refers to decoupled weight decay. **Decoupled** means the decay term is separate from the adaptive gradient calculation. It does not mean that learning rate, training duration, and regularization strength become completely independent in practical tuning.

## The method, step by step
An L2-regularized gradient and the paper's AdamW update are:

\[
g_t^{\mathrm{L2}}=\nabla f_t(\theta_{t-1})+\lambda\theta_{t-1},
\qquad
\theta_t=\theta_{t-1}-\eta_t\left(
\alpha\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}
+\lambda\theta_{t-1}\right).
\]

- \(t\): training-step index.
- \(f_t\): data loss on the selected minibatch.
- \(\theta\): vector of trainable parameters.
- \(\nabla\): gradient, or derivatives of the loss with respect to parameters.
- \(g_t^{\mathrm{L2}}\): gradient when an L2 penalty is included.
- \(\widehat m_t,\widehat v_t\): Adam's bias-corrected moving averages of gradients and squared gradients.
- \(\alpha\): base learning rate in the paper.
- \(\eta_t\): schedule multiplier shared by the adaptive update and decay.
- \(\lambda\): paper's decay coefficient.
- \(\epsilon\): small positive denominator safeguard.

For AdamW, compute the moving averages from \(\nabla f_t\) alone. For L2-regularized Adam, the added penalty enters those averages and changes future updates as well. This historical effect is another reason the two methods are not equivalent.

Pay attention to coefficient conventions. The paper writes decay as \(\eta_t\lambda\theta\), separate from \(\alpha\). The tutorial's usual optimizer convention writes direct shrinkage as learning-rate times weight-decay times parameter. Map coefficients before comparing numerical settings across these conventions. The same spelling of “weight decay” does not ensure the same shrinkage per step.

Teaching example: ignore moving-average details for a moment and imagine an adaptive denominator of one on the first coordinate and ten on the second. With parameters \((2,2)\), an L2 gradient term \((0.2,0.2)\) becomes unequal corrections \((0.2,0.02)\) after that division, before any shared learning-rate factor. Direct decay treats both equally. These illustrative values are a local calculation, not a full Adam trajectory or a paper result.

```python
# Teaching update using the common lr-times-decay convention.
# adam_direction uses moments of the data gradient only.
old_parameter = parameter.clone()
parameter -= lr * adam_direction
parameter -= lr * weight_decay * old_parameter
```

A production optimizer handles this without cloning every tensor. The example uses the old parameter explicitly to make the intended update unambiguous. The model may also use parameter groups to exclude biases or normalization gains from decay; such grouping is a training policy beyond the paper's basic distinction.

## What they showed (numbers)
This paper presents its main results as figures, not a main results table. Section 4.4 reports **15% relative improvement in test error** for AdamW over Adam at default learning rate **0.001** on CIFAR-10 and ImageNet32x32. Relative error reduction means the decrease divided by the original error; it is not a fifteen-percentage-point accuracy increase.

Figure 2's learning-rate/decay sweeps are the central ablation. They compare L2 regularization with direct weight decay under the same optimizer family and show a different tuning landscape. Figure 3 compares training and test behavior over longer runs. The authors report better generalization even at similar training losses.

Section 4.4 also reports up to a factor of **10** improvement in early progress for AdamWR at the first restart. **AdamWR** adds warm restarts of the learning-rate schedule. That result belongs to the restart extension, not to an inherent tenfold speedup in the arithmetic of AdamW itself.

## Why it matters and what came after
[Adam](https://arxiv.org/pdf/1412.6980) supplies the adaptive update. [Mixed precision training](micikevicius_mixed_precision_1710.03740.md) addresses how accurately updates are represented. [LLaMA](touvron_llama_2302.13971.md) uses AdamW in a later model-training recipe. These papers address different failure modes: gradient scaling, numerical precision, and regularization.

## Where it shows up in this tutorial
[Chapter 18.3](../../tutorial/18_optimization_deep_dive.md) derives optimizer updates, and Chapter 18.7 examines weight decay in `code/12_optimization_experiments.py`. Chapter 19, Step 9 applies AdamW in `code/lab_gpt/train_gpt.py`. Check the actual parameter groups there: the tutorial's policy for which parameters decay is separate from the core AdamW equation.

## How to read the paper
Read Section 2's equivalence argument and Algorithm 2 first. Then inspect Figure 2 and Section 4.4. Skip normalized-decay and restart details on a first pass. Compute unequal L2 shrinkage under two different adaptive denominators by hand, then compare it with direct equal shrinkage.

## Common misreadings
AdamW is not Adam with the L2 term merely renamed. Its decay does not pass through moment estimates. Decoupling does not eliminate all tuning interactions. Relative test-error reduction is not the same number as an absolute accuracy improvement.

## ✅ Check yourself (3 questions, answers in italics)
1. What gradient enters AdamW's moments? *The data-loss gradient without the direct decay term.*
2. Why does L2 differ under Adam? *Adaptive scaling and moment history act on the penalty gradient.*
3. Why check coefficient conventions? *Different formulations attach learning-rate factors to decay differently.*
