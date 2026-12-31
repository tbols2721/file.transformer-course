# Deep Reinforcement Learning from Human Preferences
**Paul F. Christiano, Jan Leike, Tom B. Brown, Miljan Martic, Shane Legg, Dario Amodei, 2017** · arXiv 1706.03741 · `paper/04_post_training_and_reasoning/christiano_rl_from_human_preferences_1706.03741.pdf`
**Read this when you reach:** Chapter 12 (where human feedback enters training) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

Cross-entropy trains a model to imitate supplied targets. But what if you cannot write the target action for every situation? A robot doing a backflip is a useful example: a person can recognize a good attempt more easily than specify every motor command.

Reinforcement learning (RL) trains an agent by rewarding its actions. An agent is the program choosing actions; a policy is its rule for choosing them. A reward is a scalar score. Conventional RL assumes someone can provide a reward function that captures the task. A badly chosen function can reward the wrong behavior. The authors ask whether people can instead compare short recordings, and a neural network can learn the scoring rule.

The experiments concern games and simulated robots, not language models. The connection to assistant training comes later: comparing two replies resembles comparing two behavior clips.

## The key idea, in plain words

Separate learning what people want from learning how to achieve it. A person picks the better of two short clips. A reward model learns to predict those choices. The policy then practices using that model's scores, while people continue judging selected new clips.

A trajectory is a sequence of observations and actions. A trajectory segment is a short piece of that sequence. Comparing segments gives the person enough context to judge behavior without watching an entire training run.

## The method, step by step

First collect trajectories from the current policy. Next choose pairs of segments and ask for preferences. Fit a reward predictor to those comparisons. Then update the policy using predicted rewards. These processes run together: the policy's changing behavior supplies new comparison candidates.

The central preference model is the paper's Equation 1:

\[
\hat P(\sigma^1\succ\sigma^2)=
\frac{\exp\left(\sum_{(o,a)\in\sigma^1}\hat r(o,a)\right)}
{\exp\left(\sum_{(o,a)\in\sigma^1}\hat r(o,a)\right)+
 \exp\left(\sum_{(o,a)\in\sigma^2}\hat r(o,a)\right)}.
\]

- \(\sigma^1,\sigma^2\): the two trajectory segments.
- \(\succ\): “is preferred to.”
- \(o,a\): an observation and the action taken there.
- \(\hat r\): the learned reward predictor, with the hat meaning an estimate.
- \(\hat P\): predicted preference probability.
- \(\sum\): add predicted rewards over the segment; \(\exp\) exponentiates that total.

This is a two-way softmax over segment totals. The reward predictor minimizes cross-entropy against the human choice. Indifference can be represented by equal target probabilities rather than forcing a winner. The implementation also accounts for occasional labeling mistakes.

Here is an illustrative calculation, not a measured result. Suppose one segment has predicted rewards adding to 2, and the other to 1. The preference probability is \(e^2/(e^2+e^1)\approx0.731\). If the person chooses the first segment, its loss is \(-\log(0.731)\approx0.313\). These are the same softmax and cross-entropy operations you already know, applied to behavior rather than vocabulary tokens.

The authors train an ensemble, meaning several independently trained reward predictors. Disagreement among them helps select informative questions for people. They use existing RL optimizers to train the policy; preference learning supplies the reward rather than replacing the optimizer.

For a language-model implementation, observations would include a prompt and previous tokens, and actions would be next tokens. That is a later adaptation, not this paper's experiment. It changes the training signal around the Transformer; it does not change its attention matrices \(Q,K,V\).

## What they showed (numbers)

There is no headline results table: Figures 2 and 3 contain learning curves. Section 3.1 reports that 700 synthetic comparisons nearly match training with the real reward on the simulated robotics tasks. “Synthetic” means an oracle uses the known reward to choose clips, so this is not a claim about 700 human labels universally being sufficient.

Atari runs use 5,500 human queries. Human-feedback performance does not match ordinary RL on every game. The abstract states that feedback covers less than 1% of interactions. Section 3.2 reports backflips learned with 900 queries in less than an hour, and one-legged forward movement with 800 queries in under an hour.

The crucial ablation—an experiment removing one component—is “no online queries” in Section 3.3. A predictor trained only on early behavior can later be exploited: in Pong, the agent sometimes sustains long volleys without scoring. The measured lesson is that continued feedback matters as behavior changes.

## Why it matters and what came after

This paper establishes the reward-model-from-comparisons pattern used by [InstructGPT](ouyang_instructgpt_2203.02155.md). [PPO](schulman_ppo_1707.06347.md) addresses policy updates, a separate part of the pipeline. [DPO](rafailov_dpo_2305.18290.md) later uses preference pairs without a separately trained reward model or online RL loop.

Keeping these responsibilities separate helps explain why a better optimizer cannot repair an inaccurate judge. The policy can become more effective at earning a proxy score without becoming better at the intended task.

## Where it shows up in this tutorial

[Chapter 12.12](../../tutorial/12_after_the_paper.md) introduces RLHF, reinforcement learning from human feedback. [Chapter 24.4](../../tutorial/24_post_training.md) derives the comparison model; Chapter 24.6 demonstrates reward exploitation. `code/16_post_training.py` implements `bradley_terry_loss` and the scalar reward head for a tiny language task, rather than reproducing the robotics experiments.

## How to read the paper

Read the abstract, Section 2.2, Figures 2–3, then the offline-feedback ablation in Section 3.3. Read Section 3.2 for tasks whose reward is difficult to hand-code. Leave environment details and hyperparameters in the appendix for a second pass. Compute the two-segment softmax above by hand, then reverse the human label and see how the loss changes.

## Common misreadings

A reward model is an estimate of collected preferences, not direct access to human intentions. Feedback is sparse, but policy practice is extensive. Also, “learned from preferences” does not mean trained without human choices or without a pretrained policy in later language-model applications.

## ✅ Check yourself (3 questions, answers in italics)

1. What is the human labeling? *Which of two behavior segments is preferable, with ties allowed.*
2. Why collect labels during training? *New behavior can expose errors in an early reward model.*
3. Does this paper train a Transformer assistant? *No; its experiments use simulated robots and Atari games.*
