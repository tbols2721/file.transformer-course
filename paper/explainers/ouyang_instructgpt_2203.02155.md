# Training Language Models to Follow Instructions with Human Feedback
**Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin et al., 2022** · arXiv 2203.02155 · `paper/04_post_training_and_reasoning/ouyang_instructgpt_2203.02155.pdf`
**Read this when you reach:** Chapter 12 (how a text predictor becomes an assistant) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

A pretrained language model learns to continue text. That objective does not explicitly ask it to follow a user's instruction, tell the truth, or avoid harmful responses. A plausible continuation of “Explain this simply” can still ignore the request.

The authors distinguish capability from alignment with user intent: being better at text prediction does not automatically make a model better at giving the response a person wants. They test whether changing the training signal improves instruction following more efficiently than increasing model size alone.

Their users, hired labelers, and prompts define a particular evaluation population. “Aligned” here is a claim about better behavior under that process, not a proof that everyone's preferences have been represented.

## The key idea, in plain words

Teach the model the answer format through examples, teach a separate model which answers people prefer, then improve the answering model using that learned score.

The stages are supervised fine-tuning (SFT), reward modeling, and reinforcement learning from human feedback (RLHF). Fine-tuning means continuing training from pretrained weights. Supervised means the desired output is supplied. A reward model assigns a scalar quality score; a policy is the answering model's probability distribution over replies.

## The method, step by step

First collect prompts from API users and labeler-written tasks. People write desirable answers, and GPT-3 learns them through ordinary next-token cross-entropy. This establishes a usable starting policy.

Next generate several candidate replies for a prompt and ask labelers to rank them. Rankings yield pairs: a preferred reply and a less preferred one. A separate network learns scores that predict those comparisons. Comparisons sharing a prompt are grouped during training to avoid repeatedly updating on strongly correlated examples.

Finally use PPO, Proximal Policy Optimization, to update the policy from sampled replies and reward-model scores. PPO is an RL algorithm for discouraging overly large policy updates. The paper also penalizes movement away from the SFT policy and experiments with mixing in the original pretraining objective.

Here are the comparison loss and the PPO-ptx objective, with the comparison average written compactly:

\[
\mathcal L_{\rm RM}=-\mathbb E_{(x,y_w,y_l)\sim D}
\log\sigma\left(r_\theta(x,y_w)-r_\theta(x,y_l)\right),
\]
\[
J(\phi)=\mathbb E_{(x,y)\sim D_{\pi_\phi}}
\left[r_\theta(x,y)-\beta\log\frac{\pi_\phi(y\mid x)}{\pi_{\rm SFT}(y\mid x)}\right]
+\gamma\mathbb E_{x\sim D_{\rm pretrain}}\log\pi_\phi(x).
\]

- \(x\): a prompt in the first expectation; in the last term, a pretraining text sequence.
- \(y,y_w,y_l\): a sampled reply, preferred reply, and less preferred reply.
- \(D\): comparison data; \(D_{\pi_\phi}\): prompts paired with policy samples.
- \(r_\theta\): reward model, with weights \(\theta\).
- \(\pi_\phi\): policy being trained, with weights \(\phi\).
- \(\pi_{\rm SFT}\): frozen SFT reference policy.
- \(\sigma(u)=1/(1+e^{-u})\): sigmoid, turning a score difference into a probability.
- \(\beta,\gamma\): weights for the reference penalty and pretraining term.
- \(\mathbb E\): average over the indicated data distribution; \(\log\): natural logarithm.
- \(\mathcal L_{\rm RM}\): minimized loss; \(J\): maximized policy objective.

The paper's Equation 1 additionally normalizes over comparisons from each ranking. The compact form above shows one pair's contribution.

For an illustrative pair, reward scores 2 and 1 imply preference probability \(\sigma(1)\approx0.731\) and loss about 0.313 if the higher-scored reply is preferred. For the policy penalty, a reply twice as likely as under SFT contributes \(\beta\log2\) as a subtraction. This discourages concentrating probability merely to exploit the reward model.

A reply's log probability is a sum over its generated tokens. The Transformer architecture does not change: \(Q,K,V\) still implement attention, and the output softmax still predicts tokens. Training changes which generated sequences produce useful gradients. The reward model instead adds a scalar scoring output.

## What they showed (numbers)

The headline evaluation is Figure 1 and Section 4.1, rather than a single accuracy table. On the study's prompt distribution, outputs from the 175B InstructGPT model are preferred to 175B GPT-3 outputs **85 ± 3%** of the time, and to few-shot prompted GPT-3 **71 ± 4%** of the time. These are human preference rates, not percentages of objectively correct answers.

The abstract's striking size comparison is that 1.3B InstructGPT is preferred to 175B GPT-3. Here B means billion parameters. This supports the value of post-training on this evaluation, not the claim that a small model surpasses a large one on every capability.

The important ablation is PPO versus PPO-ptx: the latter mixes in pretraining gradients to reduce regressions on public language tasks. Appendix E.3 explores this mixture. A stronger reference penalty alone does not substitute straightforwardly for those gradients. The paper also documents remaining mistakes and biases.

## Why it matters and what came after

The paper makes assistant training concrete by combining [human preference learning](christiano_rl_from_human_preferences_1706.03741.md) and [PPO](schulman_ppo_1707.06347.md). [Constitutional AI](bai_constitutional_ai_2212.08073.md) changes how some preference labels are produced. [DPO](rafailov_dpo_2305.18290.md) simplifies optimization from preference pairs.

These papers tackle different parts of the pipeline. Learning the distinction helps you debug whether bad behavior comes from the data, the judge, or the policy update.

## Where it shows up in this tutorial

[Chapter 12.12](../../tutorial/12_after_the_paper.md) introduces the three stages. [Chapter 24.3–24.6](../../tutorial/24_post_training.md) develops SFT, reward modeling, and policy optimization in `code/16_post_training.py`. Chapter 24.9 discusses the alignment tax, meaning lost performance after steering behavior. The lab loop is simpler than full InstructGPT PPO.

## How to read the paper

Start with Figure 2's pipeline, Sections 3.1 and 3.5, and Figure 1. Then read Section 4.1 and the limitations in Section 5.3. Leave detailed dataset accounting and benchmark appendices until later. Calculate a comparison probability and a reference penalty by hand; keep their different purposes clear.

## Common misreadings

Human preference is not ground-truth factual accuracy. SFT and reward modeling are separate training jobs. PPO-ptx is not simply PPO with a bigger penalty. Also, the paper studies InstructGPT; it does not document every training detail of later chat products.

## ✅ Check yourself (3 questions, answers in italics)

1. Which stage teaches an answer format directly? *Supervised fine-tuning on demonstrations.*
2. Why freeze an SFT reference? *To measure and discourage policy drift while optimizing reward.*
3. What does the 85% figure measure? *How often labelers prefer InstructGPT over GPT-3 on the evaluated prompts.*
