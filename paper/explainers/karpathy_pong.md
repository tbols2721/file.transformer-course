# Deep Reinforcement Learning: Pong from Pixels
**Andrej Karpathy, 2016-05-31** · [source](https://karpathy.github.io/2016/05/31/rl/) · HTML original (web only); local print/status: [essay shelf](../README.md)
**Read this when you reach:** [Chapter 43](../../tutorial/43_rl_for_post_training.md) · **Difficulty:** 2/5 · **Time:** ~10 min

> Added curriculum explanation; source claims are attributed, and proposed exercises are editorial.

## The problem (what was broken before)

In supervised learning, a target can identify the desired output for each input. In a game, the agent chooses actions and receives rewards whose relationship to an earlier choice may be delayed. Pong from Pixels explains how a policy can learn from this sparse feedback without receiving a correct action label at every frame.

The essay also addresses a common research temptation: choosing reinforcement learning because a task can be described with rewards. Its practical discussion makes the cost and fragility of that choice visible. A working game demonstration is useful precisely because the whole feedback loop can be inspected.

## The key idea, in plain words

A policy assigns probabilities to actions. Sample actions, observe their consequences, and adjust the probabilities using the returns associated with the sampled trajectory. Actions followed by comparatively favorable outcomes receive a learning signal that makes similar choices more likely under similar observations.

The important distinction is between differentiating the policy and differentiating the environment. The game need not expose a differentiable path from an action to the final reward. The policy-gradient estimator instead relates sampled action log probabilities to observed returns. That estimator has sampling noise, so interpreting a single successful episode as learning would be a mistake.

## The method, step by step

Follow the pixel preprocessing before examining the network. The representation determines which aspects of successive frames reach the policy. Then trace observation, action probability, sampled action, environment step, reward, and episode storage.

Read the return computation and the gradient weighting together. An action's immediate reward may be uninformative, while later events change the return assigned to it. Understand the role of baselines or normalization in controlling the scale and variability of the update.

Tutorial adaptation: map a game trajectory onto a generated language-model response. A token is a sampled action, a prompt supplies context, and a checker may provide a terminal reward. This analogy clarifies the estimator, but it does not make the reward definitions or environment dynamics interchangeable.

## What they measured (and what they did not)

The post reports a Pong learning demonstration and explains the accompanying policy-gradient implementation. It is not a controlled comparison establishing policy gradients as the best method for every interactive task. Its training narrative illustrates both what can be learned and how much experience may be required.

Read implementation-specific transformations as part of the experimental definition. Preprocessing, reward handling, and the action space alter the learning problem. A reproduction that changes those details may be useful, but it should not claim to match the original setup. No Pong training was performed for this explainer, and the historical environment dependencies are not installed here.

## What to take away

When moving from Pong to post-training, inspect the reward program as carefully as the policy. An agent can optimize a flawed score while moving away from the intended behavior. A reward curve alone cannot distinguish improved task performance from exploitation of a proxy.

The estimator's noise also changes experimental design. Track the number of sampled episodes or responses, compare matched budgets, and preserve variability across runs. A clever update rule tested with a larger sampling budget has more than one explanation for improvement. These are editorial applications of the research-craft curriculum to the mechanism the essay explains.

## Where it connects

[Chapter 43](../../tutorial/43_rl_for_post_training.md) develops the policy-gradient connection to language-model post-training. [Chapter 24](../../tutorial/24_post_training.md) distinguishes supervised adaptation, preference learning, and reward optimization. [Henderson et al.](henderson_deep_rl_matters_1709.06560.md) explains why reinforcement-learning comparisons need careful treatment of variance.

The [nanochat companion](https://github.com/karpathy) makes the connection concrete through its current optional GSM8K reinforcement-learning script.

## Questions to ask yourself

Where does the gradient come from if the environment is not differentiable? It comes from the policy's log probability of sampled actions, weighted by observed returns. The environment supplies observations and rewards rather than a backward pass.

Why can increasing reward be bad news? The reward may encode an incomplete proxy. Inspect independently defined task success and examples of behavior before deciding whether the policy improved in the intended sense.

## One thing to try

Take the tiny post-training task already available in Chapter 43 and draw its trajectory as a sequence of decisions. Mark which tokens are sampled, which are supplied by the prompt, and where the reward is computed. Predict which positions should receive an update.

Then inspect the existing masking and return calculations. Write one failure case in which a masking bug would train on context rather than decisions, and one in which a flawed checker would reward the wrong answer. Keep both as concrete falsifiers for your future implementation. This exercise requires code reading and a small existing CPU lab, not an Atari environment or a new installation.
