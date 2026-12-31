# Improving Language Understanding by Generative Pre-Training
**Alec Radford, Karthik Narasimhan, Tim Salimans, Ilya Sutskever, 2018** · OpenAI technical report · `paper/03_pretraining_and_scaling/radford_gpt1_web.pdf`
**Read this when you reach:** Chapter 12 (the decoder-only pretraining lineage) · **Difficulty:** 2 · **Time:** ~10 min

## The problem (what was broken before)

A language classification system needs labeled examples: sentences paired with the answer a person wants it to learn. Those labels are expensive. Meanwhile, books already contain long stretches of ordinary text. Earlier systems often borrowed pretrained word vectors, but a word vector cannot change its meaning when the surrounding sentence changes.

The question here is whether an entire Transformer can learn useful sentence-processing behavior from books, then reuse that behavior across different labeled tasks. The paper does not claim to invent pretraining. It tests a particularly simple combination: a Transformer language model, followed by supervised adaptation.

## The key idea, in plain words

First teach the model to continue text. Then teach the same model to answer a particular kind of question. **Pretraining** is the initial learning phase on a broad text corpus. **Fine-tuning** is further training on the task you actually want to solve. **Transfer learning** means reusing what was learned in the first phase.

GPT uses only the decoder-like, causally masked stack. A causal mask prevents a position from attending to future tokens. There is no separate encoder and no attention over an encoder's outputs. Structured tasks are converted into token sequences rather than handled by a different architecture for each task.

## The method, step by step

Start with BooksCorpus. Tokenize the text, add learned token and position embeddings, and pass the sequence through masked attention and feed-forward blocks. The paper maximizes:

\[
L_1(U)=\sum_i\log P(u_i\mid u_{i-k},\ldots,u_{i-1};\Theta).
\]

- $U$: the unlabeled token corpus.
- $u_i$: the token being predicted.
- $i$: its position; the sum covers training predictions.
- $k$: the available context-window length.
- $P$: the model's softmax probability for the target token.
- $\Theta$: all learned model parameters.
- $L_1$: summed log likelihood; its negative is the cross-entropy loss you minimize in code.

Next add an output layer for the task label. For sentence pairs, concatenate the sentences with a delimiter. For multiple-choice questions, process a separate context-question-answer sequence for each candidate. Fine-tuning can retain the language-model objective:

\[
L_3(C)=L_2(C)+\lambda L_1(C).
\]

- $C$: labeled task examples, also available as token sequences.
- $L_2$: summed log probability of correct task labels.
- $L_3$: the combined objective to maximize.
- $\lambda$: the weight on the auxiliary language-model objective.

A tiny illustrative calculation, not a paper measurement: if the correct next token has probability one half, its negative log likelihood is $\log 2$. Making that probability larger lowers the loss. Fine-tuning applies the same logic to the correct class while allowing gradients to change the pretrained stack.

The paper's embedding width maps to the tutorial's $d_\text{model}$; its masked attention still uses the familiar $Q,K,V$. The conceptual coding change is the loss and output head, not a new attention formula.

## What they showed (numbers)

Table 3 reports Story Cloze accuracy of **86.5%**, against **77.6%** for the Hidden Coherence Model. This task asks for a plausible story ending. On RACE, an exam-style reading-comprehension task, GPT reaches **59.0%**, against **53.3%** for the BiAttention MRU ensemble.

The most informative ablation, a controlled removal of a component, is Table 5. The full Transformer with auxiliary language modeling averages **74.7**, while training without pretraining gives **59.9**. The LSTM alternative, a recurrent network, gives **69.1**. However, removing the auxiliary LM objective gives **75.0** overall. Thus pretraining is clearly important in these experiments; retaining the auxiliary loss does not improve every task or the aggregate score.

These averages mix task metrics. They are not one universal accuracy percentage.

## Why it matters and what came after

[BERT](devlin_bert_1810.04805.md) changes the pretraining objective and lets tokens use both sides of context. [GPT-2](radford_gpt2_web.md) asks how far the decoder can transfer without supervised task adaptation. [GPT-3](brown_gpt3_2005.14165.md) later supplies examples inside the prompt. Read these as different ways to use pretrained weights, not merely a sequence of larger parameter counts.

## Where it shows up in this tutorial

[Chapter 12.1–12.2](../../tutorial/12_after_the_paper.md) places GPT in the history and compares pretraining objectives. `code/03_train_tiny_gpt.py` demonstrates next-token training; it is a small conceptual relative, not a reproduction of GPT's book pretraining and task evaluation. Chapter 11.5's `code/06_finetune_classifier.py` demonstrates fine-tuning with a BERT-family model, so compare the training phases while keeping the architectural difference clear.

## How to read the paper

Read the abstract, Section 3 and Figure 1 first. Follow one multiple-choice example through the input transformation and final scoring layer. Then inspect Tables 3 and 5, followed by the conclusion. Skip the long related-work bibliography on a first pass.

Compute one target token's negative log probability by hand, then draw where the label loss enters the same pretrained stack. The essential insight is that an output layer can change while most of the processing machinery is reused.

## Common misreadings

“Unsupervised” does not mean there is no target: the text supplies the next token. “Task-agnostic” does not mean there is no task-specific training: the main results use fine-tuning. Finally, a language model is not automatically a conversational assistant. This report evaluates transfer to particular benchmarks, not an instruction-following product.

## ✅ Check yourself (3 questions, answers in italics)

1. Why must pretraining hide future tokens? *Otherwise the target can leak through attention and continuation training becomes trivial.*
2. What changes during fine-tuning? *The output layer is added, and gradients adapt the pretrained parameters too.*
3. Does Table 5 prove the auxiliary LM loss always helps? *No; its value depends on the task, and the aggregate is slightly higher without it.*
