# Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates
**Taku Kudo, 2018** · arXiv 1804.10959 · `paper/01_foundations/kudo_subword_regularization_1804.10959.pdf`
**Read this when you reach:** Chapter 14 (unigram tokenization); Chapter 16 (sampling distributions) · **Difficulty:** 3 · **Time:** ~8 min

## The problem (what was broken before)

A word or sentence can have several valid subword segmentations. A deterministic tokenizer chooses one, so the translation model may learn brittle associations with that exact token sequence. When a spelling or domain changes, the segmentation may change too, exposing combinations the model rarely saw during training.

The paper asks whether segmentation ambiguity can become useful training noise. Data augmentation means producing varied training inputs that preserve the intended task. Here the underlying text and its translation stay the same, while their token boundaries vary. This is different from adding random misspellings or dropping arbitrary words.

## The key idea, in plain words

Build a probability model over subword pieces and sample a valid segmentation each time a training sentence is used. The translation model therefore sees several tokenizations of the same text. A unigram language model assigns probabilities independently to pieces within a segmentation; the requirement that they concatenate to the sentence couples the valid choices.

“Unigram” describes this tokenizer's probability model. It does not mean that the translation network ignores context. That network can still be recurrent or attention-based and can model long dependencies between the sampled tokens.

## The method, step by step

The tokenizer assigns a segmentation probability:
\[
P(\mathbf{x})=\prod_{i=1}^{M}p(x_i),\qquad \sum_{x\in V}p(x)=1.
\]
Sampling from a candidate list uses:
\[
P_\alpha(\mathbf{x}^{(r)})=
\frac{P(\mathbf{x}^{(r)})^\alpha}{\sum_{q=1}^{l}P(\mathbf{x}^{(q)})^\alpha}.
\]

- \(\mathbf{x}\): one segmentation; \(x_i\): its \(i\)-th piece; \(M\): number of pieces.
- \(V\): tokenizer vocabulary; \(p(x)\): learned piece probability.
- \(r,q\): candidate indices; \(l\): number of candidate segmentations.
- \(\alpha\): smoothing parameter controlling how sharply sampling favors likely candidates.
- \(P_\alpha\): normalized sampling probability over the candidate list.

First form an initial inventory of possible pieces. Estimate their probabilities using expectation–maximization, a procedure alternating estimated hidden segmentation choices and parameter updates. Iteratively remove pieces whose deletion has little effect on the training objective, while keeping necessary basic characters. Repeat toward the desired vocabulary size.

Next obtain candidate segmentations of each sentence. The best segmentation can be found by dynamic programming: solve shorter prefixes and reuse their results. During neural training, sample a candidate rather than always taking the best. The paper also describes sampling over the full segmentation space, avoiding a fixed candidate-list limit.

Illustrative calculation: suppose two candidates have unnormalized probabilities 0.09 and 0.01. With \(\alpha=1\), their normalized probabilities are 0.9 and 0.1. With \(\alpha=0.5\), the square roots are 0.3 and 0.1, yielding 0.75 and 0.25. Smaller positive \(\alpha\) spreads probability toward less likely segmentations; these are teaching numbers, not paper results.

```python
pieces = tokenizer.sample_segmentation(text, alpha=alpha)
ids = tokenizer.pieces_to_ids(pieces)
loss = translation_model(ids, sampled_target_ids)
```

At decoding, the paper compares a single source segmentation with scoring over several source segmentation candidates. Those are separate inference experiments. Merely using a unigram tokenizer does not enable subword regularization unless training actually samples segmentations.

## What they showed (numbers)

Table 3 reports IWSLT15 English–Vietnamese BLEU of 25.61 for the BPE baseline, 25.49 for deterministic unigram segmentation, and 27.68 for sampling from 64 candidates with \(\alpha=0.1\), all under one-best decoding. Full-space sampling reaches 27.71. With n-best decoding, the full-space setting reaches 28.48.

For WMT14 English–German, the corresponding one-best BPE result is 24.53, deterministic unigram is 24.50, and 64-candidate sampling reaches 25.04. The smaller gain matters: the method is not equally beneficial everywhere. Table 3's English–Czech setting does not show the same statistically significant improvement. The deterministic-unigram versus sampled-unigram comparison is the key ablation because it distinguishes vocabulary modeling from training-time sampling.

## Why it matters and what came after

[Sennrich BPE](sennrich_bpe_1508.07909.md) provides the deterministic merge baseline. [SentencePiece](kudo_richardson_sentencepiece_1808.06226.md) exposes unigram models and sampling in a toolkit. [Dropout](srivastava_dropout_web.md) provides a different source of training noise. These techniques regularize different objects: token boundaries, activations, or parameters constrained by sharing. Combining them requires evaluating the whole training recipe.

## Where it shows up in this tutorial

[Chapter 14.6](../../tutorial/14_tokenization_from_scratch.md#146-wordpiece-and-unigram-sentencepiece) discusses unigram segmentation. Chapter 16.9 explains sampling from a distribution with `code/10_information_theory.py`. `code/08_bpe_from_scratch.py` implements BPE, so it does not reproduce the unigram estimator or sampling method. This paper belongs beside those sections as a tokenizer-training extension, not as an already demonstrated experiment in the tutorial.

## How to read the paper

Read Table 1's alternate segmentations, §3's unigram model, and the sampling subsection. Then read Table 3 with one-best and n-best decoding kept separate. Save the out-of-domain experiments until the in-domain comparisons are clear. Compute the two-candidate normalization above and verify that \(\alpha=0\) gives equal weight to candidates with positive probability.

## Common misreadings

Multiple token sequences can represent one unchanged sentence. Sampling is not permission to change its meaning. A small \(\alpha\) does not make the vocabulary larger; it changes candidate probabilities. Finally, the term “language model” here describes the tokenizer's piece model, not a pretrained Transformer used to generate translations.

## ✅ Check yourself (3 questions, answers in italics)

1. What stays fixed during segmentation augmentation? *The text being represented and the intended translation.*
2. What does lowering positive \(\alpha\) do? *It makes sampling less concentrated on the most likely segmentation.*
3. Is a deterministic unigram tokenizer already subword regularization? *No; training-time sampling is the extra step.*
