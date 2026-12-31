# Chain-of-Thought Prompting Elicits Reasoning in Large Language Models
**Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed H. Chi, Quoc V. Le, Denny Zhou, 2022** · arXiv 2201.11903 · `paper/04_post_training_and_reasoning/wei_chain_of_thought_2201.11903.pdf`
**Read this when you reach:** Chapter 24 (reasoning as generated text) · **Difficulty:** 2/5 · **Time:** ~10 min

## The problem (what was broken before)

A language model may know arithmetic facts yet fail a word problem. The difficulty can lie in turning words into a sequence of operations, keeping track of quantities, and combining intermediate results. Asking only for the final answer gives the model little opportunity to express those intermediate operations.

Ordinary few-shot prompting places several solved examples before a new question. “Few-shot” means learning the task from a small number of examples in the prompt, without changing model weights. The baseline examples contain questions and final answers. The authors ask whether showing worked solutions instead improves the model's answers.

This is an inference-time intervention: inference means running an already trained model. It is not a new optimizer or a new Transformer block.

## The key idea, in plain words

Provide examples that show question, intermediate reasoning, and answer. The model then continues in that format for the new question. A chain of thought is the generated series of intermediate natural-language steps.

Those steps become additional context for later tokens. A model that first writes “two cans contain six balls” can use that statement when calculating the total. The proposal does not require access to a private internal reasoning state; it works with ordinary text generation.

## The method, step by step

Choose worked examples for a task. Put them in the prompt using a consistent question–reasoning–answer format. Append the new question and let the model generate. Extract its final answer and compare with the dataset's correct answer. Compare with a standard prompt that supplies the same task examples without intermediate reasoning.

The paper does not introduce a central training-loss equation. The relevant mathematical operation is the autoregressive probability factorization you already know, here written to make the extra reasoning tokens visible:

\[
p_\theta(c,a\mid x,E)=
\prod_{t=1}^{|c|}p_\theta(c_t\mid x,E,c_{<t})
\prod_{j=1}^{|a|}p_\theta(a_j\mid x,E,c,a_{<j}).
\]

- \(x\): new question.
- \(E\): worked examples in the prompt.
- \(c\): generated chain of thought; \(c_t\): its token at position \(t\).
- \(a\): generated final answer; \(a_j\): its token at position \(j\).
- \(c_{<t},a_{<j}\): earlier tokens of the indicated sequence.
- \(|c|,|a|\): token counts, not character counts.
- \(p_\theta\): next-token distribution from the fixed model with weights \(\theta\).
- \(\prod\): multiply conditional probabilities.

This equation is an explanatory restatement of standard generation, not a numbered contribution of the paper. It shows exactly what changes: answer tokens condition on the reasoning text. No gradient update occurs during prompting.

Figure 1 supplies a worked arithmetic example: Roger has 5 tennis balls and buys 2 cans with 3 balls each. Compute \(2\times3=6\), then \(5+6=11\). Its second example starts with 23 apples, uses 20, and buys 6: \(23-20=3\), then \(3+6=9\). These operations are small; correctly selecting them from language is the task.

```python
prompt = worked_examples + "\nQ: " + question + "\nA:"
completion = generate(model, prompt)
answer = extract_final_answer(completion)
correct = answer == reference_answer
```

The helper names are schematic. In an experiment, answer extraction must be consistent across prompt styles so a formatting difference does not masquerade as reasoning improvement.

The Transformer still applies causal attention, meaning each token can attend only to preceding positions. Reasoning tokens occupy positions like any other text. Their presence changes the context seen by \(Q,K,V\); it does not change \(d_{\rm model}\), the hidden width, or \(h\), the number of attention heads.

## What they showed (numbers)

Appendix Table 2 reports arithmetic-task accuracies. GSM8K is a dataset of grade-school math word problems.

| Model | GSM8K standard | GSM8K chain of thought |
|---|---:|---:|
| GPT 175B | 15.6 | 46.9 |
| PaLM 62B | 9.6 | 29.9 |
| PaLM 540B | 17.9 | 56.9 |
| PaLM 8B | 4.9 | 4.1 |

Values are percentages; B means billion parameters. PaLM 540B also improves on SVAMP from 69.4 to 79.0. The small PaLM result is essential: the intervention is not uniformly helpful across model sizes.

Section 3.3 and Figure 5 test alternatives: equations without prose, dots supplying extra generation, and reasoning placed after the answer. On GSM8K, these do not reproduce the full benefit. Equations alone help some simpler datasets, so the lesson is task-dependent. Reasoning after the answer cannot serve as prior context for that answer in causal generation.

The abstract highlights eight worked exemplars for PaLM 540B. It does not claim that merely appending one universal phrase reproduces every result.

## Why it matters and what came after

[ReAct](yao_react_2210.03629.md) combines intermediate reasoning with actions that obtain outside information. [DeepSeekMath](shao_deepseekmath_grpo_2402.03300.md) trains mathematical behavior beyond prompting. [DeepSeek-R1](guo_deepseek_r1_2501.12948.md) studies reasoning changes under reinforcement learning. [PaLM](chowdhery_palm_2204.02311.md) describes a model tested here.

Prompting a chain and training a policy to produce useful chains are different interventions. Keeping them separate helps explain why later reasoning papers need more than a prompt template.

## Where it shows up in this tutorial

The README lists no dedicated citation. Its natural home is [Chapter 24.8](../../tutorial/24_post_training.md), on verifiable rewards and the DeepSeek-R1 recipe, with Chapter 12.12 supplying the post-training overview. `code/16_post_training.py` demonstrates generated answers and correctness checks, but does not reproduce these few-shot reasoning benchmarks or PaLM experiments.

## How to read the paper

Read Figure 1, Section 2, the GSM8K discussion in Section 3, Figure 5, and Appendix Table 2. Then read the limitations in Section 6 and the conclusions in Section 8. Leave full prompt lists for when you want to reproduce a task. Compute the tennis-ball example and ask which generated step supplies useful context to the next.

## Common misreadings

A plausible explanation is not proof of correctness or a faithful account of every internal computation. The paper studies worked exemplars, not only “think step by step.” Extra tokens alone do not explain all the gains, and smaller models may do worse.

## ✅ Check yourself (3 questions, answers in italics)

1. Are model weights changed by this method? *No; examples change the prompt.*
2. Why place reasoning before the answer? *The answer can condition on those preceding tokens.*
3. What does the PaLM 8B row caution against? *Assuming chain-of-thought prompting improves every model.*
