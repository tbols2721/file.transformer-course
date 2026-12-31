# DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models
**Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, Daya Guo, 2024** · arXiv 2402.03300 · `paper/04_post_training_and_reasoning/shao_deepseekmath_grpo_2402.03300.pdf`
**Read this when you reach:** Chapter 24 (group-relative policy updates) · **Difficulty:** 4/5 · **Time:** ~14 min

## The problem (what was broken before)

Mathematical reasoning needs both relevant knowledge and the ability to produce a correct sequence of steps. General web pretraining does not guarantee either. The authors investigate selecting better math data, continuing pretraining, teaching worked solutions, and improving the resulting model with reinforcement learning (RL).

RL updates a policy, a probability distribution over generated tokens, using scores for its outputs. A typical PPO setup also trains a value model to predict future reward. That extra network costs memory and computation, particularly when it is comparable in size to the language model.

The paper therefore has two connected contributions: a math-oriented model-training recipe and Group Relative Policy Optimization (GRPO), an RL method that avoids the value model.

## The key idea, in plain words

For a given question, sample several answers. Compare each answer's score with the scores of its siblings. Answers better than the group average receive positive advantages; answers worse than average receive negative advantages.

An advantage measures how much better an output is than a baseline. Using the group as the baseline removes the need to train a separate network for that baseline. It does not remove the need to generate answers or evaluate their quality.

## The method, step by step

Begin from DeepSeek-Coder-Base-v1.5 7B. Select math-related web text, continue pretraining, and fine-tune on mathematical instruction examples. Instruction examples include natural-language reasoning and tool-integrated solutions, meaning solutions that can call a computational tool.

For RL, freeze an old sampling policy, generate a group per question, and score the outputs. Under outcome supervision, each complete answer receives one score, which supplies the same group-relative advantage to its tokens. Process supervision instead supplies scores for intermediate steps; the paper discusses both.

The outcome advantage and a compact restatement of Equation 3 are:

\[
\hat A_i=\frac{r_i-\operatorname{mean}(r_1,\ldots,r_G)}
{\operatorname{std}(r_1,\ldots,r_G)},
\]
\[
J_{\rm GRPO}=\mathbb E\left[\frac1G\sum_{i=1}^G\frac1{|o_i|}
\sum_{t=1}^{|o_i|}\left\{
\min\left(\rho_{i,t}\hat A_i,
\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\hat A_i\right)
-\beta D_{\rm KL}(\pi_\theta\Vert\pi_{\rm ref})\right\}\right].
\]

- \(q\): question, implicit in the policy probabilities.
- \(G\): number of sampled outputs for that question.
- \(o_i\): output \(i\); \(|o_i|\): its token length; \(t\): token position.
- \(r_i\): score for output \(i\); \(\hat A_i\): normalized outcome advantage.
- \(\rho_{i,t}=\pi_\theta(o_{i,t}\mid q,o_{i,<t})/\pi_{\theta_{\rm old}}(o_{i,t}\mid q,o_{i,<t})\): new-to-old token-probability ratio.
- \(\pi_\theta\): current policy; \(\pi_{\theta_{\rm old}}\): policy that sampled the group.
- \(\pi_{\rm ref}\): reference policy used for regularization.
- \(\epsilon\): clipping width; \(\beta\): penalty strength.
- \(D_{\rm KL}\): Kullback–Leibler divergence, measuring distribution change, estimated per token in this objective.
- \(\mathbb E\): average over questions and sampled groups; \(\operatorname{std}\): standard deviation.

The paper's notation \(\hat A_{i,t}\) also covers process supervision. The form above specializes it to one outcome score per answer.

For an illustrative group with rewards [0, 0, 1, 1], the mean is 0.5. Using population standard deviation gives 0.5 and advantages [−1, −1, 1, 1]. Using sample standard deviation gives about 0.577 and advantages about [−0.866, −0.866, 0.866, 0.866]. State that convention in code: the PDF's shorthand alone does not identify a numerical library's default.

If every reward is equal, the standard deviation is zero. A practical implementation must handle that case explicitly, for example by skipping its reward-gradient contribution. That is implementation advice (my inference), not a new result from the paper.

GRPO retains PPO-style clipping and a reference penalty. Its main architectural saving is removing the value model. The Transformer attention operations \(Q,K,V\) remain the same.

## What they showed (numbers)

Table 5 separates natural-language chain-of-thought reasoning from tool-integrated reasoning. For the former:

| Model | GSM8K | MATH | CMATH |
|---|---:|---:|---:|
| DeepSeekMath-Instruct 7B | 82.9% | 46.8% | 84.6% |
| DeepSeekMath-RL 7B | 88.2% | 51.7% | 88.8% |

The tool-integrated MATH scores are 57.4% for Instruct and 58.8% for RL; do not compare those directly with tool-free scores. The abstract also reports 60.9% MATH accuracy with self-consistency over 64 samples. Self-consistency chooses a final answer by aggregating multiple generated answers, so it spends more inference computation than a single answer.

The data ablation in Section 5.1 tests math sources and code-training order. The conclusion emphasizes useful math web pages and disappointing gains from arXiv-only training. This matters because the final score cannot be credited to GRPO alone. The conclusion specifies 500B continued-training tokens, with 120B math tokens; the latter is not the total training budget.

## Why it matters and what came after

[PPO](schulman_ppo_1707.06347.md) supplies the clipped update machinery. [Chain-of-thought prompting](wei_chain_of_thought_2201.11903.md) explains the intermediate-text format. [DPO](rafailov_dpo_2305.18290.md) is compared conceptually in the paper's unified gradient discussion. [DeepSeek-R1](guo_deepseek_r1_2501.12948.md) subsequently uses GRPO for larger-scale reasoning training.

Avoid equating GRPO with rule-based correctness rewards. This paper explicitly uses reward models; the baseline calculation and the source of scores are separate choices.

## Where it shows up in this tutorial

Despite the README's dash, [Chapter 24.5](../../tutorial/24_post_training.md) names Shao et al. and defines group normalization. Chapter 24.8 replaces the learned proxy with a verifiable sorting checker. `code/16_post_training.py` implements a simpler GRPO-style policy-gradient loop, not the complete clipped algorithm described here.

## How to read the paper

Read Figure 4, Section 4.1, Equation 3, and Table 5 first. Then read the data pipeline and Section 5's ablations. Skip the unified gradient derivations until the advantage calculation feels familiar. Compute a group's mean, standard deviation, and advantages by hand, including an all-equal group.

## Common misreadings

GRPO does not remove all auxiliary models. Relative advantages do not tell you whether the best answer is actually correct. Better math scores reflect data, SFT, and RL together. Group size and multiple-sample evaluation are different quantities.

## ✅ Check yourself (3 questions, answers in italics)

1. Which network does GRPO avoid? *The separately learned value model.*
2. What happens to below-average answers? *They receive negative advantages.*
3. Is 120B the whole continued-training budget? *No; the conclusion reports 500B total, including 120B math tokens.*
