# Adam: A Method for Stochastic Optimization
**Diederik P. Kingma and Jimmy Lei Ba, 2014** · arXiv 1412.6980; ICLR 2015 · `paper/01_foundations/kingma_adam_1412.6980.pdf`
**Read this when you reach:** Chapter 10 (the training update); Chapter 18 (deriving optimizers) · **Difficulty:** 3 · **Time:** ~8 min

## The problem (what was broken before)

A minibatch gradient is noisy: it depends on which examples happened to be sampled. Its magnitude also varies across parameters. Plain stochastic gradient descent uses a common learning rate for every coordinate, which can make one coordinate's update too large while another barely moves.

Earlier optimizers address parts of this problem. Momentum smooths gradients over time. AdaGrad adapts scales using accumulated squared gradients, and RMSProp uses a moving average of squared gradients. Adam combines a smoothed direction with a smoothed magnitude estimate and explicitly corrects the estimates' initialization bias. It is an update rule, not a new neural architecture.

## The key idea, in plain words

For each parameter, remember two running quantities: the recent average gradient and the recent average squared gradient. Use the first to choose direction and the square root of the second to scale the step. Because both memories start at zero, divide out their initial bias before using them.

A moment is a statistical average such as the average value or average square. Adam's second raw moment is an average square, not a centered variance. Keeping that distinction prevents a misleading interpretation that Adam divides by the gradient's standard deviation.

## The method, step by step

Algorithm 1 updates the moment estimates:
\[
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.
\]
It then corrects and applies them:
\[
\hat m_t=\frac{m_t}{1-\beta_1^t},\quad
\hat v_t=\frac{v_t}{1-\beta_2^t},\quad
\theta_t=\theta_{t-1}-\alpha\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.
\]

- \(t\): update count, beginning at one; \(\theta_t\): parameter vector.
- \(g_t\): current gradient evaluated at the previous parameters.
- \(m_t,v_t\): running first and second raw moment estimates, initially zero.
- \(\beta_1,\beta_2\): decay factors controlling memory duration.
- \(\hat m_t,\hat v_t\): bias-corrected estimates.
- \(\alpha\): learning rate; \(\epsilon\): small denominator stabilizer.
- Squares, square roots, and divisions act separately on each parameter coordinate.

First compute the minibatch gradient, then update both memories, correct them using the current update count, and change the parameter. Do not reset the memories at each batch. A checkpoint intended to resume training should retain them as optimizer state.

Illustrative first-step calculation using the paper's defaults: let the scalar gradient be 2, \(\beta_1=0.9\), and \(\beta_2=0.999\). Then \(m_1=0.2\), \(v_1=0.004\), and the corrected estimates are 2 and 4. Ignoring the tiny \(\epsilon\), the update is \(-\alpha\), or −0.001 at the default learning rate. This is teaching arithmetic, not an experiment from the paper.

```python
m = beta1*m + (1-beta1)*grad
v = beta2*v + (1-beta2)*grad.square()
mhat = m / (1-beta1**step)
vhat = v / (1-beta2**step)
parameter -= lr * mhat / (vhat.sqrt() + eps)
```

The operation applies equally to Transformer embedding, attention, and feed-forward weights. There is no special role for \(Q,K,V\) in the optimizer. Their learned matrices each have their own coordinatewise histories. Learning-rate scheduling is an additional choice: Adam does not itself imply the Transformer's warmup schedule.

## What they showed (numbers)

Algorithm 1 recommends \(\alpha=0.001\), \(\beta_1=0.9\), \(\beta_2=0.999\), and \(\epsilon=10^{-8}\). These are recommended settings, not accuracy results. §6 compares optimization curves for logistic regression, multilayer networks, and convolutional networks against methods including SGD, AdaGrad, and RMSProp. The main experimental evidence is plotted curves rather than a headline results table; no precise final accuracies are quoted here because the extracted plots do not provide dependable numeric endpoints.

§6.4 and its figure study bias correction, especially for large \(\beta_2\). That is the relevant ablation: omitting correction can distort early updates when the squared-gradient memory accumulates slowly. The paper's favorable empirical results and theoretical discussion do not establish that Adam always converges or always generalizes better than SGD on every nonconvex neural problem.

## Why it matters and what came after

The [Transformer](attention_is_all_you_need_1706.03762.md) uses Adam with a different second-moment decay and a scheduled learning rate. [AdamW](loshchilov_hutter_adamw_1711.05101.md) separates weight decay from the adaptive gradient update. [Glorot initialization](glorot_bengio_init_web.md) controls the starting weights rather than the update rule. These choices interact, but knowing one does not specify the others.

## Where it shows up in this tutorial

[Chapter 10.4](../../tutorial/10_training_and_inference.md) introduces Adam; §10.5 adds the Transformer learning-rate schedule. Chapter 18.3 derives the moment updates and compares implementations in `code/12_optimization_experiments.py`. `code/transformer.py` supplies the original translation training recipe, while `code/lab_gpt/train_gpt.py` uses a modern training setup. Check whether a particular script chooses Adam or AdamW.

## How to read the paper

Read Algorithm 1 before the prose. Work through §3's zero-initialization correction, then examine §6's curves and bias-correction experiment. Save the online-convex proof and AdaMax variant for a later pass. Online convex optimization is a restricted mathematical setting; its guarantees should not be transferred automatically to a Transformer. By hand, compute two scalar updates and compare corrected with uncorrected estimates.

## Common misreadings

The squared-gradient memory is not the variance around a running mean. Adam's adaptive denominator is not a guarantee that parameter updates are independent of all gradient histories. Its \(\epsilon\) is not label smoothing. Finally, adding an L2 penalty to Adam's loss is not generally the same update as decoupled weight decay.

## ✅ Check yourself (3 questions, answers in italics)

1. Why correct the moments? *Their zero initialization makes early estimates too small.*
2. Does Adam determine warmup? *No; a learning-rate schedule is a separate choice.*
3. Which history should survive a training restart? *Both moment vectors and the update count.*
