# DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning
**DeepSeek-AI, 2025; local PDF revision v2 dated January 2026** · arXiv 2501.12948 · `paper/04_post_training_and_reasoning/guo_deepseek_r1_2501.12948.pdf`
**Read this when you reach:** Chapter 24 (learning from verifiable answers) · **Difficulty:** 4/5 · **Time:** ~14 min

## The problem (what was broken before)

Worked examples can teach a language model to produce reasoning text, but preparing high-quality solutions is expensive. Imitating those solutions also limits the kinds of behavior training directly rewards. The authors ask whether scoring final answers can instead encourage useful reasoning behaviors through reinforcement learning (RL).

A second problem emerges after that experiment. A model can become good at difficult math while writing awkwardly or mixing languages. Mathematical correctness and a usable assistant are different goals. The paper therefore distinguishes the exploration model, R1-Zero, from the multi-stage assistant, R1.

This explainer follows the actual local PDF: arXiv v2 dated 4 January 2026. Its main table compares developmental checkpoints. Do not silently combine it with figures remembered from the earlier release.

## The key idea, in plain words

Start with a strong pretrained model. Generate attempts at questions whose answers can be checked. Reward correct attempts and update the model so similar successful behavior becomes more likely. The model can discover longer solutions, verification, and strategy changes without first copying human-written reasoning demonstrations.

That is the R1-Zero experiment. R1 then adds supervised preparation and more training stages to improve readability, language consistency, and general assistant behavior. “Pure RL” applies to Zero's post-training route, not to the entire history of pretraining or every stage of R1.

## The method, step by step

R1-Zero starts from DeepSeek-V3-Base. For each question, generate a group of outputs, score them with rule-based accuracy and format rewards, and use Group Relative Policy Optimization (GRPO). A format reward checks required output structure; an accuracy reward checks a final result or program behavior.

The group advantage in Equation 3 is:

\[
A_i=\frac{r_i-\operatorname{mean}(\{r_1,\ldots,r_G\})}
{\operatorname{std}(\{r_1,\ldots,r_G\})}.
\]

Equation 1 presents the update compactly at output level:

\[
J_{\rm GRPO}(\theta)=\mathbb E\left[\frac1G\sum_{i=1}^G
\left\{\min\left(\rho_i A_i,
\operatorname{clip}(\rho_i,1-\epsilon,1+\epsilon)A_i\right)
-\beta D_{\rm KL}(\pi_\theta\Vert\pi_{\rm ref})\right\}\right].
\]

- \(q\): question being answered.
- \(o_i\): generated output \(i\), drawn from the old policy.
- \(G\): outputs per question; \(r_i\): each output's reward.
- \(A_i\): group-relative advantage, a score above or below the baseline.
- \(\pi_\theta\): current policy with weights \(\theta\).
- \(\rho_i=\pi_\theta(o_i\mid q)/\pi_{\theta_{\rm old}}(o_i\mid q)\): current-to-old output probability ratio.
- \(\pi_{\theta_{\rm old}}\): policy that generated the training batch.
- \(\pi_{\rm ref}\): reference policy for regularization.
- \(\epsilon\): clipping width; \(\beta\): reference-penalty coefficient.
- \(D_{\rm KL}\): Kullback–Leibler divergence, a measure of distribution change.
- \(\mathbb E\): average over questions and sampled groups; \(\operatorname{std}\): standard deviation.

The supplement gives token-level implementation details. Old-policy ratios stabilize sample reuse; reference regularization serves a different purpose. This revision also describes updating the reference during training, so “reference” need not mean one checkpoint held fixed forever.

For an illustrative group with correctness rewards [1, 0, 0, 1], mean reward is 0.5 and population standard deviation is 0.5. Correct outputs get advantage +1; incorrect outputs get −1. This relative signal does not explicitly prescribe a sentence such as “check my arithmetic.” It rewards that behavior indirectly when it helps produce successful answers. An all-equal group needs special handling to avoid division by zero.

For R1, collect a small cold-start set of readable reasoning examples, meaning initial supervised examples before reasoning RL. Train R1-Dev1 on them, apply reasoning RL to obtain Dev2, generate and filter new examples, and perform supervised fine-tuning (SFT) on reasoning plus general tasks to obtain Dev3. A final mixed RL stage adds broader preference objectives. Rejection sampling here means retaining generated examples that pass quality criteria. Distillation means training smaller models to imitate outputs from the larger model.

None of these stages replaces attention's \(Q,K,V\). They change data, losses, and generated response behavior around the pretrained network.

## What they showed (numbers)

Section 2.3 reports R1-Zero's AIME 2024 pass@1 improving from **15.6% to 77.9%**. Pass@1 measures correctness of a single sampled attempt under the evaluation protocol. Combining multiple attempts is a different metric.

Table 3 in this revision reports:

| Benchmark | R1-Zero | R1-Dev1 | R1 |
|---|---:|---:|---:|
| AIME 2024, pass@1 | 77.9 | 59.0 | 79.8 |
| MATH-500, pass@1 | 95.9 | 94.2 | 97.3 |
| IF-Eval, prompt strict | 46.6 | 71.7 | 83.3 |
| LiveCodeBench, pass@1-CoT | 50.0 | 57.5 | 65.9 |

These scores are percentages. IF-Eval tests following specified instructions. The cold-start checkpoint's lower AIME score and higher instruction score illustrate that stages trade off behaviors rather than improving everything monotonically.

The checkpoint comparison is staged, not a clean experiment changing only one ingredient. Supplementary B.6 supplies a specific ablation on DeepSeek-R1-Distill-Qwen-7B: adding a language-consistency reward maintains readable language, with comparable math performance and slightly worse coding performance. This is a smaller-model ablation, not a direct isolation of the full R1 pipeline. The reported “aha moment” is an example trace, not by itself statistical proof of a mental process.

## Why it matters and what came after

[DeepSeekMath](shao_deepseekmath_grpo_2402.03300.md) introduces GRPO. [Chain-of-thought prompting](wei_chain_of_thought_2201.11903.md) supplies the earlier prompting approach. [InstructGPT](ouyang_instructgpt_2203.02155.md) explains assistant preference training. [DeepSeek-V3](deepseek_v3_2412.19437.md) describes the base-model family.

The practical lesson is to distinguish a reliable answer checker from a learned preference judge. Both can guide RL, but they make different mistakes and address different goals.

## Where it shows up in this tutorial

[Chapter 24.8](../../tutorial/24_post_training.md) explicitly cites the DeepSeek-R1 recipe while demonstrating reinforcement learning with verifiable rewards. `code/16_post_training.py` uses an exact sorting checker and group-normalized gradients. It does not reproduce R1-scale training or the full clipped GRPO implementation. The README's missing chapter link should be updated.

## How to read the paper

Read Sections 2.1–2.3, Figure 1, Figure 2, and Table 3, then Section 6. Read the token-level supplement only after understanding group advantages. Skip infrastructure and extensive safety tables on a first pass. Compute one mixed-correctness group's advantages by hand and list what its checker cannot assess.

## Common misreadings

R1 is not R1-Zero. “Without human reasoning demonstrations” does not mean without pretraining data. A long trace is not automatically a correct trace. Distillation and RL are different training procedures, even when their final models solve similar tasks.

## ✅ Check yourself (3 questions, answers in italics)

1. What distinguishes Zero's starting route? *It skips reasoning SFT before RL.*
2. Why add later R1 stages? *To improve readability, instruction following, and broader assistant behavior.*
3. Can pass@1 be compared directly with a multi-attempt vote? *No; they use different inference budgets and aggregation rules.*
