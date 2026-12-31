# Direct Preference Optimization: Your Language Model Is Secretly a Reward Model
**Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn, 2023** · arXiv 2305.18290 · `paper/04_post_training_and_reasoning/rafailov_dpo_2305.18290.pdf`
**Read this when you reach:** Chapter 12 (a simpler preference-training route) · **Difficulty:** 4/5 · **Time:** ~13 min

## The problem (what was broken before)

An assistant can learn from pairs of replies labeled “preferred” and “less preferred.” The usual reinforcement learning from human feedback (RLHF) route first fits a reward model, then generates new replies and improves the policy using reinforcement learning. A policy is the language model's probability distribution over outputs.

That pipeline requires coordinating multiple models and a sampling loop. Its reward model can also be exploited. The authors ask whether the same preference assumptions permit training the policy directly with a supervised loss.

You already know cross-entropy. DPO's surprise is that a preference-learning objective can look like ordinary classification, even though its derivation begins with reward optimization.

## The key idea, in plain words

Measure how much the current model increases a reply's probability relative to a frozen reference model. Treat that relative increase as an implicit reward. Train the preferred reply to receive a larger implicit reward than the rejected reply.

“Implicit” means the score is computed from the language model's probabilities; there is no separate learned scoring network. The reference accounts for how probable each answer was before preference training.

## The method, step by step

Start with a reference policy, usually a supervised fine-tuned (SFT) assistant. Freeze it. Obtain prompts with preferred and rejected completions. Initialize the trainable policy from the reference, compute both models' completion log probabilities, and update only the trainable policy.

The derivation starts with maximizing expected reward while penalizing Kullback–Leibler (KL) divergence from the reference. KL measures distribution change. The optimal policy under that objective satisfies:

\[
\pi_r(y\mid x)=\frac{1}{Z(x)}\pi_{\rm ref}(y\mid x)
\exp\left(\frac{r(x,y)}{\beta}\right).
\]

Substituting its rearranged reward into a pairwise preference model gives Equation 7:

\[
\mathcal L_{\rm DPO}=-\mathbb E_{(x,y_w,y_l)\sim D}
\log\sigma\left(
\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\rm ref}(y_w\mid x)}
-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\rm ref}(y_l\mid x)}\right).
\]

- \(x\): prompt; \(y\): a completion; \(y_w,y_l\): preferred and rejected completions.
- \(D\): labeled preference dataset; \(\mathbb E\): its average loss.
- \(\pi_\theta\): policy with trainable weights \(\theta\).
- \(\pi_{\rm ref}\): frozen reference policy.
- \(r\): reward in the starting optimization problem; \(\pi_r\): its optimal policy.
- \(Z(x)\): normalization sum making that policy's probabilities add to one.
- \(\beta>0\): strength of reference regularization in the starting objective.
- \(\sigma(u)=1/(1+e^{-u})\): sigmoid; \(\log\): natural logarithm.
- \(\mathcal L_{\rm DPO}\): minimized preference-classification loss.

The pairwise model is Bradley–Terry: the probability of preferring one reply is a sigmoid of their reward difference. The prompt-dependent \(\beta\log Z(x)\) cancels when taking that difference. This cancellation makes the simple loss possible.

For an illustrative calculation, suppose the reference probabilities of preferred and rejected replies are 0.1 and 0.2. The current probabilities are both 0.2. With \(\beta=1\), their relative increases are 2 and 1, so the margin is \(\log2\). The predicted preference probability is \(\sigma(\log2)=2/3\); loss is about 0.405. Equal absolute probabilities do not imply equal implicit rewards.

In code, sum token log probabilities only over the completion. Padding and prompt tokens should not contribute to that sum.

```python
chosen_gain = chosen_logp - ref_chosen_logp
rejected_gain = rejected_logp - ref_rejected_logp
loss = -torch.nn.functional.logsigmoid(
    beta * (chosen_gain - rejected_gain)
).mean()
```

No policy samples are required during this optimization loop. Samples may still have been needed to construct the dataset. Attention remains unchanged: DPO modifies the loss around the Transformer, not \(Q,K,V\) or head count \(h\).

## What they showed (numbers)

The local PDF is revision v3, dated July 2024, of the 2023 paper. Table 1 reports GPT-4-judged win rates against reference summaries on CNN/DailyMail after training on Reddit TL;DR:

| Method | Temperature 0 | Temperature 0.25 |
|---|---:|---:|
| DPO | 0.36 | 0.31 |
| PPO | 0.26 | 0.23 |

Temperature controls sampling randomness. The comparison is against the dataset summary, not DPO directly against PPO. Table 2 separately reports a **58% human win rate** for DPO at temperature 0.25 against greedy PPO, versus **54%** using the concise GPT-4 judging prompt.

The useful ablation is removing the adaptive weighting implicit in the sigmoid gradient. The text and Appendix Table 3 show that a naive unlikelihood alternative can produce degenerate summaries. Increasing preferred likelihood and decreasing rejected likelihood indiscriminately is not equivalent to DPO.

## Why it matters and what came after

[InstructGPT](ouyang_instructgpt_2203.02155.md) explains the longer pipeline DPO simplifies. [PPO](schulman_ppo_1707.06347.md) explains its online-policy comparator. [Constitutional AI](bai_constitutional_ai_2212.08073.md) changes label generation rather than deriving this loss. [DeepSeekMath](shao_deepseekmath_grpo_2402.03300.md) places preference and RL methods in a shared gradient framework.

The theoretical mapping depends on the specified preference model and regularized objective. It does not make finite-data training immune to bad labels or distribution shifts.

## Where it shows up in this tutorial

[Chapter 12.12](../../tutorial/12_after_the_paper.md) introduces DPO. [Chapter 24.7](../../tutorial/24_post_training.md) derives the optimum, cancellation, loss, and gradient. `code/16_post_training.py` implements DPO on the same preference pairs used for the reward-model experiment, making the comparison concrete.

## How to read the paper

Read Sections 3–4 and Equations 4–7 first. Then inspect Tables 1–2 and Section 6. Read Appendix A only after reproducing the cancellation yourself. Leave extensive sample summaries until later. Compute the illustrative probability ratios, then check that adding the same constant to both rewards cannot change a preference probability.

## Common misreadings

DPO does not mean “no reward concept”: it has an implicit reward. The reference must stay frozen. The derivation does not prove universal superiority over RL. Dividing log probabilities by answer length changes the original sequence-probability objective.

## ✅ Check yourself (3 questions, answers in italics)

1. Why does Z disappear? *Both answers share the prompt, so the same normalization term cancels.*
2. Which network receives gradients? *The current policy, not the frozen reference.*
3. Does DPO require no generated text anywhere? *No; it avoids online generation during preference optimization, not necessarily during data creation.*
