# A Call for Clarity in Reporting BLEU Scores
**Matt Post, 2018** · arXiv 1804.08771 · `paper/01_foundations/post_clarity_bleu_1804.08771.pdf`
**Read this when you reach:** Chapter 10 (evaluation); Chapter 23 (reporting a reproduction) · **Difficulty:** 2 · **Time:** ~8 min

## The problem (what was broken before)

Two translation papers can report BLEU scores on the same named dataset yet measure different things. Splitting punctuation, changing capitalization, splitting compounds, or altering reference words changes overlap counts. A score labeled only “BLEU” hides these choices.

Post argues that the ambiguity makes comparisons expensive and sometimes invalid. A reproduction can appear better or worse because of a scoring pipeline rather than a model change. This is especially relevant when reproducing the Transformer: tokenized BLEU and a standardized detokenized evaluation cannot be assumed numerically identical merely because both use the same test-set name.

## The key idea, in plain words

Keep reference processing inside a standardized metric implementation. Supply detokenized system output, obtain the official reference data through a controlled mechanism, and report a compact signature describing the evaluation settings.

The paper introduces SacreBLEU as a way to make this routine. A metric signature records details such as case handling, tokenizer, and reference setup. The goal is comparable measurement. It does not claim that BLEU perfectly measures translation quality or that a new model beats previous systems.

## The method, step by step

The familiar BLEU calculation explains why preprocessing matters:
\[
\operatorname{BLEU}=BP\exp\left(\sum_{n=1}^{N}w_n\log p_n\right),\qquad
BP=\begin{cases}1,&c>r,\\\exp(1-r/c),&c\le r.\end{cases}
\]
This is the underlying metric summarized for the tutorial, rather than Post's central new equation; his contribution is evaluation control.

- \(p_n\): modified precision for token sequences of length \(n\), clipping matches to reference counts.
- \(n\): n-gram order; an n-gram is a consecutive token sequence.
- \(w_n\): weights across orders; \(N\): largest order evaluated.
- \(c\): total system-output token count; \(r\): effective reference token count.
- \(BP\): brevity penalty; \(\exp\), \(\log\): exponential and natural logarithm.

First generate translations. Undo the model's internal subword representation to recover text. Provide the metric with that text and unchanged official reference sentences in corresponding order. Let the metric's documented tokenizer operate on both. Aggregate overlap counts across the corpus, calculate the score, and save the signature and test-set identification with it.

Illustrative counting example: reference `blue car` and candidate `blue car` have two matching unigram tokens. If a preprocessing pipeline rewrites only the reference to `bluecar`, the apparent overlap disappears although the visible words originated from the same string. This toy explains sensitivity; it is not a valid full BLEU benchmark because higher-order counts and corpus size also matter.

```python
# Conceptual workflow, not a version-specific CLI command.
hypotheses = detokenize(generated_piece_sequences)
score, signature = standardized_bleu(hypotheses, official_references)
save(score, signature, test_set_name)
```

Lowercasing both sides can make formerly distinct tokens match. Replacing unknown reference words can change the task itself. Compound splitting alters both sequence length and n-gram structure. Even applying the same transformation to both sides defines a particular metric configuration that should be recorded.

A model's tokenizer and the metric's tokenizer have separate jobs. BPE or SentencePiece provides neural token IDs; metric tokenization determines evaluation units after generated text is reconstructed. There are no \(Q,K,V\) tensors in the metric pipeline.

## What they showed (numbers)

Table 1 varies processing of the same WMT17 `online-B` system output and references. Cased English–German BLEU is 25.8 under basic tokenization, 26.1 with compound splitting, and 26.6 under metric-supplied tokenization. English–Finnish is 22.2 under basic processing but 25.4 under unknown-word masking. That latter difference illustrates why altering references can inflate a score.

The table's range row excludes the unknown-word condition. German–English varies from 31.2 to 33.0, a 1.8-point spread. Table 2 finds unclear or differing configurations in several influential papers, including the Transformer. The important controlled comparison changes preprocessing while holding the translation system fixed. There is no architecture ablation, new neural baseline, or claim of improved translation from the metric software itself.

## Why it matters and what came after

The [Transformer](attention_is_all_you_need_1706.03762.md) supplies the headline translation scores whose comparison requires care. [BPE](sennrich_bpe_1508.07909.md) and [SentencePiece](kudo_richardson_sentencepiece_1808.06226.md) explain why model output must be reconstructed before scoring. [GNMT](wu_gnmt_1609.08144.md) offers another historically important translation recipe. Reading their evaluation settings is part of understanding their numerical results.

## Where it shows up in this tutorial

[Chapter 23.9](../../tutorial/23_reproducing_the_paper.md#239-scoring-bleu-done-right) implements scoring with `code/wmt14/translate.py`. Chapter 10.9 introduces BLEU and other metrics. Chapter 23.1 frames the reproduction's limits. Save the metric signature alongside output text so a later run can inspect both the generated translations and how their score was computed.

## How to read the paper

Read the abstract, §2's sources of ambiguity, Table 1, and Figure 1's proper pipeline. Then read the tool and reporting recommendation. Save the comparison with parsing evaluation for later; it makes the broader methodological point but is not needed to score a translation. By hand, tokenize the same short sentence two ways and list which unigram and bigram matches change.

## Common misreadings

A standardized scorer does not make differently processed historical numbers directly comparable after the fact. A higher BLEU number is not a percentage of sentences translated correctly. The signature describes metric settings, not all training choices. Finally, keeping references unchanged matters: they are evaluation data, not another batch to preprocess using the model's unknown-word rules.

## ✅ Check yourself (3 questions, answers in italics)

1. What changes in Table 1's controlled comparison? *Scoring and reference processing, while the underlying system output is held fixed.*
2. Should BPE pieces be scored as ordinary words? *Reconstruct text first, then use the stated metric tokenization.*
3. Does SacreBLEU improve the translator? *No; it improves the clarity and reproducibility of measurement.*
