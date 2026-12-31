# Yes you should understand backprop
**Andrej Karpathy, 2016-12-19** · [source](https://karpathy.medium.com/yes-you-should-understand-backprop-e2f06eab496b) · HTML original (web only); local print/status: [essay shelf](../README.md)
**Read this when you reach:** [Chapter 15](../../tutorial/15_backprop_by_hand.md) · **Difficulty:** 2/5 · **Time:** ~10 min

> Added curriculum explanation; source claims are attributed, and proposed exercises are editorial.

## The problem (what was broken before)

Automatic differentiation computes derivatives of the program you wrote. It does not determine whether that program expresses the learning problem you meant to solve. Karpathy's essay challenges the idea that knowing how to invoke backward is a sufficient replacement for understanding gradient flow.

This is a research-craft issue because a faulty learning setup can still improve its objective. A researcher who watches only the final scalar may spend time adjusting learning rates when the actual problem is a disconnected path, saturation, or an inappropriate local operation. The software reports no error because it has differentiated the computation correctly.

## The key idea, in plain words

Understand the local derivative well enough to predict where the learning signal can travel and where it can disappear. Backpropagation applies the chain rule along a computational graph. The graph matters: changing an intermediate operation changes the factors multiplied along a path to a parameter.

The right level of understanding is operational. You should be able to inspect a small expression, anticipate a gradient's sign and possible scale, and design a diagnostic when the measured gradient violates that expectation. You need not replace a production differentiation engine to exercise that judgment.

## The method, step by step

Read the essay's worked examples as debugging exercises. At each operation, identify the input, output, local derivative, and upstream derivative. Predict the resulting parameter gradient before using the framework to inspect it. Track branches explicitly: when a value influences the loss through several routes, the contributions accumulate.

The essay’s DQN example makes the distinction concrete: clipping a residual before squaring can erase gradients outside the clipping range, while the intended robust loss keeps a bounded nonzero slope. Compare the functions and their derivatives instead of treating similar-looking forward outputs as equivalent training behavior.

Then connect local behavior to the whole network. A path can become ineffective even when its operations are legal. Saturating nonlinearities and zeroed activation paths are examples worth investigating, not explanations to assume without inspection.

Tutorial adaptation: use the existing Chapter 15 implementation to compare analytic and automatic gradients on the same tiny graph. Keep the forward values beside the backward values. A wrong sign, a missing accumulated contribution, and an unstable numerical check are different failures and require different repairs.

## What they measured (and what they did not)

This is an explanatory essay about abstraction boundaries, not a controlled study of researcher productivity. Its examples show mechanisms by which derivative behavior matters to learning. They do not measure how much better all practitioners become after studying backpropagation.

A gradient check establishes agreement at the tested input and parameter values. It does not prove every branch is correct, and a finite-difference discrepancy near a nondifferentiable point needs careful interpretation. Conversely, agreement with autograd cannot establish that the loss matches the intended task: both implementations may be differentiating the same mistaken objective.

## What to take away

Treat gradients as observables. Record their norms and whether important parameters receive any signal, but do not reduce diagnosis to a single global norm. A healthy aggregate can hide a disconnected component. Compare branches or layers when you have a concrete hypothesis about where the signal should change.

Keep derivative correctness distinct from optimization quality. A correct gradient can lead to poor learning under a bad parameterization or unsuitable step size. A strong explanation says which mechanism the evidence supports and what it leaves unresolved. This makes your debugging report useful to another researcher rather than a collection of successful incantations.

## Where it connects

[The Hacker's guide](karpathy_hacker.md) supplies the historical scalar-gate teaching approach, with its current deprecation notice made explicit. [Chapter 15](../../tutorial/15_backprop_by_hand.md) provides the program's maintained hand-derivative lab. [The Recipe](karpathy_recipe.md) places gradient inspection inside a larger sequence of data and training checks.

Together these readings explain why understanding an implementation is a means of making better experimental decisions, rather than an obligation to rewrite every dependency.

## Questions to ask yourself

If a parameter's gradient is zero, what competing explanations should you consider? It may be disconnected, locally inactive, canceled across examples, or already at a stationary point. Inspecting only its update cannot distinguish these.

If a numerical derivative disagrees with the analytic result, which assumptions did the numerical check make? Think about step size, floating-point precision, stochastic operations, and whether the function was evaluated on the same branch.

## One thing to try

Choose one gate in Chapter 15 and predict how a controlled change to its input will change its backward signal. Write the prediction before running the existing lab. Preserve forward values, analytic gradients, automatic gradients, and the finite-difference comparison in your research log.

Finish with a short diagnosis that rules out at least one alternative explanation. For example, show why a difference came from the numerical approximation rather than an incorrect chain rule. The artifact to keep is the argument linking observation to cause, along with the command that produced the observation. All experiment instructions here are editorial additions; no new benchmark result is claimed.
