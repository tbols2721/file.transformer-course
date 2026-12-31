# SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer for Neural Text Processing
**Taku Kudo and John Richardson, 2018** · arXiv 1808.06226 · `paper/01_foundations/kudo_richardson_sentencepiece_1808.06226.pdf`
**Read this when you reach:** Chapter 14 (raw-text tokenization); Chapter 23 (the translation pipeline) · **Difficulty:** 2 · **Time:** ~8 min

## The problem (what was broken before)

A neural architecture may be language-independent while its preprocessing is not. Many subword tools assume that text has already been split into words. That assumption fits whitespace-separated languages better than languages whose word boundaries require a separate segmenter. It also introduces extra software and rules that must be reproduced at deployment.

The paper asks how to train and use a tokenizer directly from raw sentences. Its concern is a complete, reproducible processing pipeline: normalization, segmentation, token IDs, and reconstruction. These choices change the neural model's inputs, so they belong in the saved model specification rather than in undocumented shell commands.

## The key idea, in plain words

Treat a sentence as a character stream, including spaces. Encode whitespace as a visible marker that can occur inside pieces. Then apply a subword algorithm without requiring an external word segmenter. Save the vocabulary, piece scores, and normalization settings in a model file used at both training and inference.

SentencePiece is the toolkit, not a single segmentation algorithm. The paper supports BPE and unigram models. It also provides APIs for token IDs, reconstruction, and sampled segmentations. Its claim is practical simplicity and comparable translation accuracy, rather than a new Transformer block.

## The method, step by step

The paper expresses reconstruction as joining pieces and replacing its whitespace marker. We can write that operation explicitly as:
\[
\operatorname{decode}(s_1,\ldots,s_M)
=\operatorname{replace}(s_1\Vert\cdots\Vert s_M,\text{▁},\text{space}).
\]
This is a notation for the paper's string operation, not a numbered mathematical equation.

- \(s_i\): a string-valued piece; \(M\): number of pieces.
- \(\Vert\): string concatenation, with no automatically inserted spaces.
- `▁`: the visible whitespace marker.
- \(\operatorname{replace}\): replace marker occurrences with spaces.
- \(\operatorname{decode}\): reconstruct normalized text from the pieces, subject to tokenizer boundary conventions.

First normalize the raw text. Normalization is a deterministic rewrite of character representations; the paper uses Unicode normalization and allows custom rules. Then represent spaces with the marker, train a selected subword model, and assign stable integer IDs. During encoding, load that same saved model and convert text into pieces or IDs. During decoding, recover piece strings and reconstruct the normalized sentence.

Illustrative example: normalized text `New York` may be represented as `▁New`, `▁York`, or as several smaller pieces. Joining the strings and replacing the marker preserves the internal word boundary. Splitting only on ordinary spaces after segmentation would lose this information. Initial-space handling is a tokenizer convention, so inspect it when writing exact round-trip tests.

```python
# Conceptual API sketch; model is a trained tokenizer artifact.
ids = model.encode(text)
normalized_text = model.decode(ids)
```

No neural \(Q,K,V\) matrices occur in this process. The resulting integer IDs select rows of the Transformer's embedding matrix. Tokenizer vocabulary size controls how many rows exist; \(d_{model}\) controls how many numbers are in each row. Save the tokenizer beside the neural checkpoint: reassigning IDs after training would silently select different embeddings.

The paper's self-contained design also matters for deployment. A training pipeline that remembers only the vocabulary but loses normalization or segmentation rules cannot reliably recreate the same inputs. These are part of the artifact, not incidental conveniences.

## What they showed (numbers)

Table 1 uses English–Japanese translation with a unigram SentencePiece model. Japanese–English BLEU is 28.24 for the word baseline with 80,000 source and target vocabulary entries, 29.55 for raw-text SentencePiece with an 8,000 shared vocabulary, and 29.85 with pre-tokenization. English–Japanese gives 20.06, 21.62, and 20.86 respectively. The raw-text approach is therefore competitive, but pre-tokenization is not uniformly worse.

Table 2 compares processing time on the stated KFTT corpus and Xeon hardware. Japanese segmentation without pre-tokenization takes 216.2 seconds for subword-nmt and 5.9 for SentencePiece. This is a tool benchmark under the paper's settings, not a general speed guarantee. The mixed word/subword rows in Table 1 are the useful ablation: changing only source or target tokenization can affect directions differently.

## Why it matters and what came after

[BPE](sennrich_bpe_1508.07909.md) explains the merge algorithm supported by the toolkit. [Subword regularization](kudo_subword_regularization_1804.10959.md) explains the unigram sampling option. [BLEU clarity](post_clarity_bleu_1804.08771.md) explains why detokenization and scoring must be documented. Together they show why a translation pipeline needs both a trained tokenizer and a clearly specified evaluation procedure.

## Where it shows up in this tutorial

[Chapter 23.4](../../tutorial/23_reproducing_the_paper.md#234-a-shared-subword-vocabulary-with-sentencepiece) uses SentencePiece in `code/wmt14/prepare_data.py`. Chapter 23.5 follows IDs into batching, and `code/wmt14/translate.py` reconstructs generated text. Chapter 14.6 distinguishes WordPiece and unigram tokenization. The reproduction uses the toolkit's BPE mode; the paper's translation validation uses unigram mode, so those configurations must not be conflated.

## How to read the paper

Read §2's design principles, especially whitespace and normalization, then the API examples and Table 1. Read Table 2 only after understanding which preprocessing steps are included in each timing. Skip the TensorFlow integration details on a first pass. By hand, join a piece list containing whitespace markers, reconstruct its text, and compare that result with joining pieces using spaces.

## Common misreadings

“Lossless” reconstruction concerns the represented, normalized text. Normalization can discard distinctions in the original input. SentencePiece and WordPiece are different names for different things. Shared token vocabulary does not automatically imply shared model embeddings. Finally, using SentencePiece alone does not imply that segmentation sampling is enabled.

## ✅ Check yourself (3 questions, answers in italics)

1. Why preserve spaces with a marker? *To reconstruct boundaries after subword segmentation.*
2. Is SentencePiece synonymous with unigram tokenization? *No; it supports multiple algorithms, including BPE.*
3. What must accompany a neural checkpoint? *The exact tokenizer artifact and its processing settings.*
