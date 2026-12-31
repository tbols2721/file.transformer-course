# Proximal Policy Optimization Algorithms
**John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, Oleg Klimov, 2017** · arXiv 1707.06347 · `paper/04_post_training_and_reasoning/schulman_ppo_1707.06347.pdf`
**Read this when you reach:** Chapter 12 (the optimizer behind RLHF) · **Difficulty:** 4/5 · **Time:** ~13 min

## The problem (what was broken before)

Reinforcement learning (RL) trains a policy, a probability distribution over actions, to earn reward. Unlike supervised learning, the policy helps determine which training examples arrive: it chooses actions, observes outcomes, and learns from them. A big update can abruptly replace useful behavior with poor behavior.

A policy gradient is a gradient that increases the probability of rewarding actions. Older approaches often use collected samples for just one update. Reusing them many times can be unstable because the new policy no longer resembles the one that collected them. Trust Region Policy Optimization (TRPO) limits distribution changes, but requires a more complicated optimization procedure.

PPO asks for a simpler way to reuse a batch while discouraging excessive changes. Its original tests involve robotic control and games. Its role in language-model post-training is a subsequent use of the algorithm.

## The key idea, in plain words

Compare how likely an action is under the updated policy with how likely it was when sampled. If an update has already increased the probability of a good action enough, stop rewarding further increases for that sample. Likewise, stop rewarding excessive decreases for a bad action.

The word “proximal” signals an attempt to stay near the previous policy. This is an objective-level incentive, not a guarantee that every probability stays within a fixed interval.

## The method, step by step

Collect a batch of actions using the old policy. Estimate an advantage for each action: its outcome was better or worse than the expected outcome from that situation. Positive advantage suggests increasing the action's probability; negative advantage suggests decreasing it.

The paper's probability ratio and clipped objective are:

\[
r_t(\theta)=\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\rm old}}(a_t\mid s_t)},\qquad
L^{\rm CLIP}(\theta)=\hat{\mathbb E}_t\left[
\min\left(r_t(\theta)\hat A_t,
\operatorname{clip}(r_t(\theta),1-\epsilon,1+\epsilon)\hat A_t\right)\right].
\]

- \(t\): an action's time step in a collected trajectory.
- \(s_t,a_t\): the state and sampled action.
- \(\pi_\theta\): current policy, parameterized by neural-network weights \(\theta\).
- \(\theta_{\rm old}\): weights used to collect the batch, held fixed during its updates.
- \(r_t\): new probability divided by old probability; not a reward despite the letter.
- \(\hat A_t\): estimated advantage, meaning estimated improvement over the baseline outcome.
- \(\epsilon\): chosen clipping width.
- \(\operatorname{clip}\): restrict its input to the stated interval.
- \(\hat{\mathbb E}_t\): average over sampled time steps; \(\min\) takes the smaller term.

The optimizer maximizes this objective, or minimizes its negative. The minimum makes it pessimistic about favorable probability changes.

For an illustrative example, use \(\epsilon=0.2\), the setting discussed in the paper. An action's old probability is 0.2 and new probability is 0.3, so the ratio is 1.5. With advantage 2, the unclipped term is 3; the clipped term is \(1.2\times2=2.4\). The objective contributes 2.4, removing the incentive for this favorable increase beyond the threshold.

Now use advantage −2 with the same ratio. The terms are −3 and −2.4, so the minimum is −3. Increasing the probability of a bad action remains penalized. This sign check explains why clipping alone, without the minimum, would change the method.

```python
ratio = (new_logprob - old_logprob).exp()
a = ratio * advantage
b = ratio.clamp(1 - eps, 1 + eps) * advantage
policy_loss = -torch.minimum(a, b).mean()
```

This is just the policy term. Practical PPO also learns a value function, which predicts future reward and helps estimate advantages, and can include an entropy bonus encouraging exploration. Batch samples are reused for several passes, then fresh samples are collected. Old log probabilities and advantage targets must remain fixed during those passes.

## What they showed (numbers)

Table 1 compares objective variants on seven continuous-control environments, averaging 21 runs. Scores are normalized per environment relative to random behavior and the best result; they are not success percentages.

| Objective setting | Average normalized score |
|---|---:|
| No clipping or penalty | −0.39 |
| Clipping, ε = 0.1 | 0.76 |
| Clipping, ε = 0.2 | 0.82 |
| Clipping, ε = 0.3 | 0.70 |
| Adaptive KL, target = 0.01 | 0.74 |

This objective ablation is the most useful first result: unconstrained reuse can be harmful, and clipping width matters. KL means Kullback–Leibler divergence, a measure of difference between probability distributions.

Table 2 compares Atari algorithms over 49 games. PPO wins 30 games by average reward across training, versus ACER's 18 and A2C's 1. By reward over the last 100 episodes, ACER wins 28 and PPO 19, with one tie. PPO's strongest result here concerns learning efficiency, not winning every final-performance comparison.

## Why it matters and what came after

[InstructGPT](ouyang_instructgpt_2203.02155.md) combines PPO with a reward model and a reference-policy penalty. [Christiano et al.](christiano_rl_from_human_preferences_1706.03741.md) explain learning rewards from comparisons. [DeepSeekMath](shao_deepseekmath_grpo_2402.03300.md) introduces group-relative advantages to avoid a learned value model in its language-model setting.

A Transformer policy still computes token probabilities using its usual attention and output softmax. PPO changes how gradients are obtained from sampled outputs, not the dimensions of \(Q,K,V\).

## Where it shows up in this tutorial

[Chapter 24.5](../../tutorial/24_post_training.md), under “PPO, at the level of the objective,” explains clipping and the value model. The chapter explicitly says it does not implement full PPO. `code/16_post_training.py` uses a simpler group-normalized policy-gradient loop. Chapter 12.12 provides the assistant-training context.

## How to read the paper

Read Sections 1 and 3, Figure 1, Algorithm 1, and Tables 1–2. Return to advantage estimation after you understand the clipping sign cases. Skip the detailed TRPO derivation initially. Compute both positive and negative advantage examples by hand, including a ratio below the lower threshold.

## Common misreadings

PPO does not clip model weights or gradients in this equation. Clipping does not enforce a hard trust region. The old sampling policy and the fixed reference model used in later RLHF pipelines have different jobs: one stabilizes batch reuse, while the other discourages drift from the starting assistant.

## ✅ Check yourself (3 questions, answers in italics)

1. What does a ratio of 1 mean? *The sampled action has the same probability under both policies.*
2. Why take a minimum? *To remove incentives for excessive favorable changes while retaining penalties for unfavorable changes.*
3. Is the tutorial's RL loop full PPO? *No; the chapter explains PPO but implements a simpler loop.*
