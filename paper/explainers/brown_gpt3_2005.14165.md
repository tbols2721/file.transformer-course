# Language Models are Few-Shot Learners
**Tom B. Brown et al., 2020** · arXiv 2005.14165 · `paper/03_pretraining_and_scaling/brown_gpt3_2005.14165.pdf`
**Read this when you reach:** Chapter 12 (understand examples in the prompt and scaling) · **Difficulty:** 3 · **Time:** ~10 min

## The problem (what was broken before)

Pretraining followed by fine-tuning still requires task-specific labeled data, gradient updates and often separate adapted models. A person can sometimes infer a new task from a few examples. Can a language model do something similar through its input alone?

GPT-3 tests that question across many tasks while scaling the same broad model family. The problem is not just obtaining a better average language-model loss. It is whether a frozen model can use examples in its context to perform a task it is not explicitly fine-tuned to solve.

## The key idea, in plain words

Put demonstrations before the question and ask the model to continue. A **demonstration** is an example input paired with a desired output. **In-context learning** means task performance changes because of those input examples, while the learned weights stay fixed.

The paper distinguishes zero-shot, one-shot and few-shot evaluation: an instruction without demonstrations, one demonstration, or several. These are evaluation formats, not three separate training algorithms. A large causal decoder is pretrained with next-token prediction in all cases.

## The method, step by step

Train a family of language models on a mixture of filtered web text, books and other sources. The largest model has **175B** trainable parameters. Table 2.1 says all models see **300B** training tokens. Use GPT-2-like blocks, with alternating dense and locally banded sparse attention in the reported architecture. Sparse attention restricts which earlier positions participate in a layer.

Next construct the task prompt. For example, a schematic translation prompt contains several source-target pairs followed by a new source and an unfinished target label. For answer selection, compare continuation probabilities. A mathematical summary is:

\[
p_\theta(a\mid E,q)=\prod_{t=1}^{m}p_\theta(a_t\mid E,q,a_{<t}).
\]

- $\theta$: fixed pretrained parameters.
- $E$: demonstrations and task instructions formatted as text.
- $q$: the new query.
- $a$: a candidate answer containing $m$ tokens.
- $a_t$: answer token at position $t$; $a_{<t}$: previous answer tokens.
- $p_\theta$: the usual causal next-token distribution.

This formula explains inference; it is not a new numbered training objective in the paper. The prompt and answer are just one token stream. During generation, earlier answer tokens come from the model. During likelihood scoring of a supplied candidate, earlier candidate tokens are known.

Illustrative arithmetic, not a paper measurement: if a two-token answer gives each target probability one half, its joint probability is one quarter. Its log probability is the sum of the token log probabilities. A longer candidate tends to accumulate more negative log probability, so task-specific normalization and scoring rules matter.

In code, the important absence is an optimizer step:

```python
# Schematic inference; demonstrations are input tokens.
model.eval()
with no_grad():
    prompt = format_examples_and_query(examples, query)
    answer = generate(model, tokenize(prompt))
```

Table 2.1's $d_\text{model}$ matches the tutorial's width; $n_\text{heads}$ maps to $h$, and $d_\text{head}$ to $d_k$. Changing these dimensions changes parameter count, but adding demonstrations changes sequence length instead.

## What they showed (numbers)

Table 3.2 gives LAMBADA last-word accuracy of **76.2%** zero-shot, **72.5%** one-shot and **86.4%** few-shot, against the listed previous best **68.0%**. The one-shot decline is useful evidence that adding a demonstration is not automatically beneficial.

The same table shows limits: HellaSwag, a plausible-continuation task, reaches **79.3%** few-shot against the prior **85.6%**; StoryCloze reaches **87.7%** against **91.8%**. Large gains on one benchmark do not imply superiority everywhere.

The main controlled comparisons vary model size and demonstration count. Performance often improves with scale, and examples tend to help more for larger models, but task-specific exceptions remain. Section 4 investigates **contamination**, evaluation material appearing in training data. This is essential when broad internet text and public benchmarks overlap.

## Why it matters and what came after

[GPT-2](radford_gpt2_web.md) tests transfer through task cues without explicit fine-tuning. [Kaplan](kaplan_scaling_laws_2001.08361.md) supplies the resource-allocation background. [PaLM](chowdhery_palm_2204.02311.md) extends large-scale few-shot evaluation. [Chain-of-thought prompting](wei_chain_of_thought_2201.11903.md) later adds intermediate reasoning demonstrations. The latter connection is about prompt format; it should not be described as GPT-3's basic pretraining method.

## Where it shows up in this tutorial

[Chapter 12.1](../../tutorial/12_after_the_paper.md) places GPT-3 in the lineage. Chapter 11.6 demonstrates prompting in `code/04_use_pretrained.py`. Chapter 18.11 compares the paper's training hyperparameters, while Chapter 19's `code/lab_gpt/my_gpt.py` exposes corresponding decoder dimensions. The small lab is not evidence that a tiny model will reproduce GPT-3's few-shot results.

## How to read the paper

Read Figure 1.2's evaluation formats, Table 2.1 and Section 2.4 first. Pick one task in Section 3 and inspect its exact prompt and scoring. Then read contamination analysis and limitations before the conclusion. Leave the many generated samples for later.

By hand, write an example-query prompt and mark which tokens are demonstrations versus evaluated output. Then compute a candidate's summed log probability. This separates learning in the input from learning through parameter updates.

## Common misreadings

Few-shot here does not mean fine-tuning on a few examples. Frozen weights do not mean the computation ignores the examples: attention reads them. The paper also does not demonstrate uniformly reliable reasoning or superiority to every fine-tuned system. Always keep task, prompt format and metric attached to the reported number.

## ✅ Check yourself (3 questions, answers in italics)

1. Where are demonstrations stored during evaluation? *In the context tokens, not in a newly trained weight update.*
2. Does one-shot always beat zero-shot? *No; Table 3.2's LAMBADA result is a counterexample.*
3. Why check contamination? *A supposedly new evaluation example may already have appeared in training text.*
