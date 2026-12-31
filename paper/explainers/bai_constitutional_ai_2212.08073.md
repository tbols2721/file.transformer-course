# Constitutional AI: Harmlessness from AI Feedback
**Yuntao Bai, Saurav Kadavath, Sandipan Kundu, Amanda Askell et al., 2022** · arXiv 2212.08073 · `paper/04_post_training_and_reasoning/bai_constitutional_ai_2212.08073.pdf`
**Read this when you reach:** Chapter 12 (another source of preference feedback) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

Human-feedback training requires people to judge many model outputs. For harmful requests, that work can also involve repeatedly reading unpleasant content. More subtly, a collection of choices may obscure the principles behind those choices. What exactly is the assistant being taught?

Another problem is evasiveness: an assistant can avoid harmful answers by refusing almost everything. That may score well on a crude measure of harmlessness while making it less helpful. The authors want a system that explains objections and offers appropriate help rather than simply dodging difficult questions.

“Harmless” is an evaluation goal defined through instructions and judgments in this study. It is not a mathematical guarantee about every possible response.

## The key idea, in plain words

Write a constitution: a list of natural-language principles describing desirable behavior. Use an existing assistant to critique and revise answers according to those principles. Then use a model to compare answers according to the same principles, producing labels for another round of training.

Reinforcement learning from AI feedback (RLAIF) means the comparison labels come from an AI model. The policy still learns from a scoring model through reinforcement learning. This changes the source of supervision rather than making supervision unnecessary.

## The method, step by step

The first phase is supervised learning. Start from a helpful assistant already trained with human feedback. Give it prompts designed to elicit harmful behavior. Ask it to critique each response under a chosen constitutional principle, then revise the response. Repeating this process with different principles can produce successive revisions. Train a language model on the revised answers through next-token cross-entropy.

The second phase creates preference data. Generate two replies to a prompt. Present a principle and both replies to a judging model as a multiple-choice question. Its preference probabilities become targets for a preference model, a network assigning scalar scores to prompt–reply pairs.

Mix AI-generated harmlessness comparisons with human helpfulness comparisons. Finally improve the supervised policy using reinforcement learning against the preference model. The combined training signal seeks both usefulness and reduced harm.

The paper emphasizes this pipeline rather than introducing a new attention equation. The following is an explanatory expression for its soft comparison targets, not a new numbered equation from the paper:

\[
p_\theta(A\succ B\mid x)=\sigma\big(r_\theta(x,A)-r_\theta(x,B)\big),
\qquad
\ell=-q\log p_\theta-(1-q)\log(1-p_\theta).
\]

- \(x\): the user's prompt.
- \(A,B\): candidate responses, presented in a controlled order.
- \(\succ\): “is preferred to.”
- \(r_\theta\): preference model's scalar score, with weights \(\theta\).
- \(\sigma\): sigmoid, \(1/(1+e^{-u})\), converting a difference to probability.
- \(p_\theta\): predicted probability that A is preferable.
- \(q\): judging model's target probability for A under the principle.
- \(\ell\): binary cross-entropy to minimize; \(\log\) is the natural logarithm.

A soft target retains uncertainty instead of forcing every judgment to be an absolute winner. For an illustrative calculation, let the judge assign \(q=0.8\) and the preference model predict \(p_\theta=0.6\). The loss is \(-0.8\log0.6-0.2\log0.4\approx0.592\). Predicting 0.8 yields about 0.500. Even at the best prediction, a genuinely uncertain target has nonzero cross-entropy.

```python
reply = assistant(prompt)
for principle in chosen_principles:
    critique = assistant(prompt, reply, principle, task="critique")
    reply = assistant(prompt, reply, critique, task="revise")
supervised_examples.append((prompt, reply))
```

This sketches the data-generation phase, not the complete training system. The critique is used to construct a better answer; it need not be a permanent part of every user-facing response. No new \(Q,K,V\) operation is required. Ordinary Transformer generation creates critiques, revisions, and judgments.

## What they showed (numbers)

The headline results are plots, especially Figures 2–3, rather than a main numerical table. Figure 2 compares 52B-parameter RL policies using helpfulness and harmlessness Elo scores. Elo is a relative rating inferred from pairwise wins; differences matter more than its arbitrary origin. The authors report RL-CAI matching or exceeding the human-feedback harmlessness comparison while remaining non-evasive. Exact plotted rating values are not recoverable reliably from the layout extraction, so they are not quoted here.

Section 4.2 gives verified data counts: **135,296 human helpfulness comparisons** and **182,831 constitutionally generated harmlessness comparisons**. Section 2 describes **221** earlier evaluation comparisons and **217** newly written, harder comparisons. These are dataset sizes, not success rates.

The most informative ablation is Section 3.5 and Figure 7: critiques followed by revisions are compared with direct revisions. Critiques generally help smaller models; larger models perform similarly, with qualifications discussed in the text. This prevents the simplistic conclusion that merely adding a critique always improves every model.

## Why it matters and what came after

[InstructGPT](ouyang_instructgpt_2203.02155.md) provides the human-feedback pipeline that this work modifies. [Christiano et al.](christiano_rl_from_human_preferences_1706.03741.md) explain comparison-based reward learning. [Chain-of-thought prompting](wei_chain_of_thought_2201.11903.md) supplies the related idea of generating intermediate text, here used for critiques and judgments. [DPO](rafailov_dpo_2305.18290.md) offers a different optimization route for labeled pairs.

Using model-generated labels with DPO would combine choices about labeling and optimization (my inference); it is not the specific RL-CAI experiment reported here.

## Where it shows up in this tutorial

[Chapter 12.12](../../tutorial/12_after_the_paper.md) names Constitutional AI. [Chapter 24.9](../../tutorial/24_post_training.md), “RLAIF and Constitutional AI,” explains the source of AI preferences. `code/16_post_training.py` implements preference-learning machinery but does not implement the constitutional critique/revision pipeline.

## How to read the paper

Read Figure 1 and Section 1.2 first. Then read Sections 3.1 and 4.1 to distinguish supervised revisions from AI preference labeling. Inspect Figures 2, 3, and 7, then Section 6's limitations. Skip long example conversations initially. Compute a soft-target comparison loss by hand and identify who supplied each target.

## Common misreadings

“No human harmlessness labels” does not mean no human involvement: people choose principles, supply helpfulness labels, and evaluate outputs. A constitution is not an enforced logical constraint. Model critiques are generated text, and can themselves be mistaken.

## ✅ Check yourself (3 questions, answers in italics)

1. What trains the first constitutional policy? *Supervised learning on revised responses.*
2. What human labels remain in the RL phase? *Helpfulness comparisons.*
3. Does the constitution guarantee compliance? *No; it guides data generation and preference judgments.*
