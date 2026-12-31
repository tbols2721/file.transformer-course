# Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer
**Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, Peter J. Liu, 2019 (preprint; JMLR 2020)** · arXiv 1910.10683 · `paper/03_pretraining_and_scaling/raffel_t5_1910.10683.pdf`
**Read this when you reach:** Chapter 12 (compare encoder–decoder pretraining with BERT and GPT) · **Difficulty:** 3 · **Time:** ~10 min

## The problem (what was broken before)

Pretraining papers changed many things at once: model architecture, text source, objective and adaptation method. If one system won a benchmark, it was difficult to tell which choice caused the improvement. Tasks also used different output machinery: a class label for sentiment, a span for question answering and generated text for translation.

T5 asks whether these tasks can share an input-output format, allowing more systematic comparisons. It is both a model recipe and a large experimental study. Understanding the controlled comparisons is more useful than memorizing its largest model's scores.

## The key idea, in plain words

Express every task as text entering and text leaving a Transformer. For sentiment, the output can literally be “positive.” For translation, prepend an instruction identifying the language pair and generate the translated sentence. **Text-to-text** describes this common interface, not a claim that task datasets or metrics are identical.

Pretrain by damaging some text and asking an encoder–decoder to reconstruct missing pieces. **Denoising** means learning to recover clean content from corrupted input. The encoder reads visible context in both directions; the decoder generates target tokens causally while attending to the encoder.

## The method, step by step

First prepare C4, the Colossal Clean Crawled Corpus, from cleaned web text. Then run controlled comparisons at a manageable baseline scale. Compare architectures, objectives, corruption choices, data sources and fine-tuning strategies before combining the favorable choices into larger T5 models.

For the span-corruption objective, a **span** is a contiguous group of tokens. Replace each missing span with a distinct **sentinel**, a special token marking a gap. The decoder target contains the sentinels and missing content, rather than a copy of the whole visible input. Schematic example, not a benchmark observation:

```text
original: the clever cat sat on the warm mat
input:    the <extra_id_0> sat on the <extra_id_1> mat
target:   <extra_id_0> clever cat <extra_id_1> warm <extra_id_2>
```

This packs reconstruction into a shorter target. A formal expression of the described training loss is:

\[
\mathcal L=-\sum_{t=1}^{m}\log p_\theta(y_t\mid y_{<t},\widetilde x).
\]

- $\widetilde x$: corrupted text read by the encoder.
- $y$: target sequence of missing spans and sentinels.
- $m$: target length; $t$: a target position.
- $y_t$: the correct target token; $y_{<t}$: earlier target tokens.
- $p_\theta$: decoder softmax distribution with trainable parameters $\theta$.
- $\mathcal L$: summed negative log likelihood; this is explanatory notation for the method.

During training, supply the correct previous target tokens. This is **teacher forcing**. During generation, feed back the decoder's own outputs. As an illustrative calculation, a target token assigned probability one half contributes $\log 2$ to the loss; visible encoder tokens are context, not automatically targets.

T5 changes some block details, including relative position information and its normalization convention. Keep the tutorial's $Q,K,V$ distinction: decoder self-attention uses target states, while cross-attention obtains keys and values from encoder states. Sharing a text interface does not remove cross-attention.

## What they showed (numbers)

Table 14 reports T5-11B's GLUE average of **90.3**, versus the previous best **89.4**; SuperGLUE average of **88.9**, versus **84.6**; and SQuAD F1 of **96.22**, versus **95.5**. GLUE and SuperGLUE are collections of language tasks; SQuAD tests answer extraction, and F1 measures overlap between predicted and reference answer tokens. These are different metrics, not comparable percentages of a common skill. Table 14 reports SQuAD on validation data, unlike the other final test-set results.

A central comparison is Table 2. The denoising encoder–decoder achieves **83.28** on GLUE and **71.36** on SuperGLUE; the causal language-model architecture with a language-model objective achieves **73.78** and **56.51**. Parameter count and compute differ across rows, so inspect the table's “Params” and “Cost” columns before attributing all improvement to attention direction.

The study also finds several denoising variants perform similarly. Its preferred span corruption is partly about efficient target construction, not a huge isolated accuracy breakthrough.

## Why it matters and what came after

[BERT](devlin_bert_1810.04805.md) predicts selected hidden tokens with an encoder. [GPT-1](radford_gpt1_web.md) transfers a causal decoder. [GPT-3](brown_gpt3_2005.14165.md) adapts through prompt examples instead of task-specific gradient updates. T5 makes a useful third reference point: one sequence-to-sequence interface can serve generation and classification while retaining supervised fine-tuning.

## Where it shows up in this tutorial

[Chapter 12.2](../../tutorial/12_after_the_paper.md) compares the three pretraining families. [Chapter 11.1 and 11.4](../../tutorial/11_using_transformers_in_practice.md) use encoder–decoder models through `code/04_use_pretrained.py`. The original encoder–decoder machinery lives in `code/transformer.py`. These are connections to the model family; the tutorial does not implement C4 preparation or T5's full span-corruption pretraining pipeline.

## How to read the paper

Read Figure 1 and Section 2's text-to-text examples first. Next read Section 3.2's architecture comparison, Section 3.3's objectives and the input-target examples in Table 3. Only then inspect the final combined recipe and Table 14. Skip the exhaustive task-by-task appendix initially.

By hand, corrupt a sentence and write the exact decoder target. Count what the decoder predicts. This exercise exposes the difference between recovering spans and reproducing the entire input.

## Common misreadings

Text-to-text does not mean all tasks share a dataset or evaluation metric. T5 is not just BERT with a larger classifier: it has a generating decoder. Also distinguish experimental validation results from the final test results in Table 14. The publication year is 2020, while the initial arXiv submission was 2019.

## ✅ Check yourself (3 questions, answers in italics)

1. What does a sentinel identify? *A particular missing span in the corrupted input and its reconstruction target.*
2. Can classification be text generation? *Yes; the model can generate a label word such as “positive.”*
3. Why inspect compute columns in Table 2? *Architecture comparisons otherwise mix efficiency and capacity with objective changes.*
