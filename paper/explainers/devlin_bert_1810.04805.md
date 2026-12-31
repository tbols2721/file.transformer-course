# BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding
**Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova, 2018 (preprint; NAACL 2019)** · arXiv 1810.04805 · `paper/03_pretraining_and_scaling/devlin_bert_1810.04805.pdf`
**Read this when you reach:** Chapter 12 (compare masked and causal pretraining) · **Difficulty:** 2 · **Time:** ~10 min

## The problem (what was broken before)

A left-to-right language model must decide what a token means without seeing later words. That is appropriate for continuation, but restrictive when the whole sentence is already available for classification or extracting an answer. The word “bank” can be disambiguated by words that come after it.

Simply allowing unrestricted attention during ordinary next-token training fails: the model can see the answer. BERT asks how to train a deep Transformer that uses both directions without that shortcut. It also aims to reuse one pretrained architecture across many language-understanding tasks.

## The key idea, in plain words

Hide selected tokens, and train an encoder to recover them from the remaining sentence. **Bidirectional** means that a token representation can depend on context to its left and right in every layer. An **encoder** here is a stack of self-attention and feed-forward blocks without the causal restriction.

BERT also learns whether a second text segment really follows the first. This **next sentence prediction**, or NSP, is a separate classification objective. After pretraining, a small output layer and task-specific labels turn BERT into a classifier or an answer-span predictor. A span is a contiguous run of tokens.

## The method, step by step

Build the input from token, position and segment embeddings. Segment embeddings identify which of the paired text segments a token belongs to. `[CLS]` is a special initial token whose final representation supplies a classification summary; `[SEP]` separates segments.

Select **15%** of tokens for prediction. Of selected tokens, **80%** become `[MASK]`, **10%** become a random token, and **10%** stay unchanged. This last detail reduces dependence on a special token that is absent at fine-tuning time. A loss notation expressing the paper's objective is:

\[
\mathcal L_{\mathrm{MLM}}=-\sum_{i\in M}\log p_\theta(x_i\mid\widetilde x).
\]

- $x_i$: the original token at position $i$.
- $M$: positions selected for prediction, including those left unchanged.
- $\widetilde x$: the corrupted input sequence.
- $p_\theta$: vocabulary probabilities produced by the encoder and prediction head.
- $\theta$: trainable parameters.
- $\mathcal L_{\mathrm{MLM}}$: masked language-model loss; this notation summarizes the described objective rather than quoting a numbered equation.

Only selected positions contribute. In “the cat `[MASK]` on the mat,” predicting “sat” may use “on the mat.” An illustrative calculation, not a measurement: a correct-token probability of one half contributes $\log 2$ to the loss. An unselected word contributes no MLM target loss even though its representation affects other predictions.

For sequence classification, the paper gives:

\[
p(y\mid x)=\operatorname{softmax}(CW^\top)_y.
\]

- $C$: final hidden vector at `[CLS]`.
- $W$: learned classifier weights, one row per label.
- $x$: input sequence; $y$: a candidate label.
- $p(y\mid x)$: probability assigned to that label.

The paper's hidden width $H$ maps to $d_\text{model}$, attention-head count $A$ to tutorial $h$, and feed-forward width to $d_\text{ff}$. Do not confuse this $C$ with the compute budget in scaling-law papers.

## What they showed (numbers)

Table 1 reports a GLUE task average of **82.1** for BERT-Large, **79.6** for BERT-Base, and **75.1** for OpenAI GPT. GLUE collects different understanding tasks. The table excludes WNLI, so this average differs from the abstract's official GLUE score of **80.5**. Matched MultiNLI accuracy is **86.7%** for BERT-Large against GPT's **82.1%**; MultiNLI tests whether one statement follows from another.

Table 5 isolates pretraining choices on development data. BERT-Base's SQuAD answer-overlap F1 is **88.5**; removing NSP yields **87.9**; left-to-right training without NSP yields **77.8**. That comparison strongly supports bidirectional pretraining for answer extraction. It does not show that NSP is essential for every future encoder recipe.

## Why it matters and what came after

[GPT-1](radford_gpt1_web.md) supplies the causal fine-tuning comparison. [T5](raffel_t5_1910.10683.md) later predicts missing spans with an encoder–decoder and makes outputs text. [The ViT paper](dosovitskiy_vit_2010.11929.md) borrows the classification-token pattern for images. These connections show that the reusable contribution is a way to form representations and train them, not a requirement that all Transformers generate text.

## Where it shows up in this tutorial

[Chapter 11.1 and 11.5](../../tutorial/11_using_transformers_in_practice.md) distinguish model families and fine-tune DistilBERT in `code/06_finetune_classifier.py`. DistilBERT is a smaller relative, not this paper's exact model. Chapter 14.6 discusses WordPiece in `code/08_bpe_from_scratch.py`; the BPE implementation is a comparison, not a complete BERT tokenizer. Chapter 26's classification token connects the idea to image encoders.

## How to read the paper

Start with Figure 1 and Section 3. Read the input-representation paragraph and both pretraining tasks carefully. Then compare Table 1 with its footnote and Table 5 with its development-set label. Leave appendices on alternative corruption choices until you understand the basic loss.

By hand, list which positions contribute to MLM loss after corruption. Then draw which visible words can influence the hidden position. That makes the difference from causal attention concrete.

## Common misreadings

BERT does not predict every input token during MLM. “Masked” refers to hiding selected input tokens, not imposing GPT's triangular attention mask. A bidirectional encoder also does not directly supply a left-to-right text generator. Finally, `[CLS]` becomes useful through training; it is not an automatic average of word vectors.

## ✅ Check yourself (3 questions, answers in italics)

1. Why corrupt the input? *To prevent a bidirectional model from simply reading its targets.*
2. Is every selected target replaced by `[MASK]`? *No; some are randomized or kept unchanged.*
3. Is Table 1's average the abstract's GLUE score? *No; the table excludes WNLI and uses a different aggregate.*
