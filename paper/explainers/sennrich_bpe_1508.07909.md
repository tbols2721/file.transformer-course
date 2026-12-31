# Neural Machine Translation of Rare Words with Subword Units
**Rico Sennrich, Barry Haddow, and Alexandra Birch, 2015** · arXiv 1508.07909; ACL 2016 · `paper/01_foundations/sennrich_bpe_1508.07909.pdf`
**Read this when you reach:** Chapter 05 (representing rare words); Chapter 14 (implementing BPE) · **Difficulty:** 2 · **Time:** ~8 min

## The problem (what was broken before)

A word-level translation model has a fixed vocabulary. Words outside it become an unknown token, losing the distinctions between names, compounds, and inflected forms. A dictionary fallback can help, but assumes correspondences that often fail: one source word may translate into several target words, and a newly formed word may not appear in any dictionary.

Making every character a token avoids many vocabulary problems but lengthens sequences. The paper asks for an intermediate unit that preserves a manageable vocabulary while allowing uncommon words to be represented and generated. The target is open-vocabulary translation, meaning a model can handle word forms beyond a fixed list of complete words.

## The key idea, in plain words

Represent text with pieces smaller than words. Common sequences can become single pieces; rare words can remain sequences of smaller pieces. The authors adapt byte-pair encoding, or BPE, from compression: repeatedly merge the most frequent adjacent pair of symbols.

Their translation adaptation starts with characters and word boundaries. Despite the algorithm's name, this paper is not GPT-2's later byte-level tokenizer. A merge rule says how to combine adjacent symbols; the ordered collection of rules determines segmentation at inference.

## The method, step by step

A compact formal description of the merge choice is:
\[
(a^*,b^*)=\arg\max_{a,b} C(a,b),\qquad
C(a,b)=\sum_{w\in D}f(w)\,n_w(a,b).
\]
This notation summarizes the paper's frequency-counting algorithm; it is not a numbered equation from the PDF.

- \(D\): dictionary of training word types.
- \(w\): one word type; \(f(w)\): its corpus frequency.
- \(n_w(a,b)\): count of adjacent symbols \(a,b\) in the current representation of \(w\).
- \(C(a,b)\): corpus-weighted pair count.
- \(\arg\max\): select a pair attaining the largest count; \(a^*,b^*\): selected symbols.

Start by splitting each word into characters and adding an end-of-word marker. Count adjacent pairs, weighted by each word's frequency. Merge the most frequent pair wherever it occurs, update counts, and repeat until the chosen merge budget is exhausted. New symbols can participate in later merges. At encoding time, apply the learned rules in their learned order; do not recalculate corpus frequencies from the new sentence.

Illustrative arithmetic: a toy dictionary contains `low` with frequency 3 and `lot` with frequency 2. Initially `(l,o)` has weighted count 5, `(o,w)` has count 3, and `(o,t)` has count 2. Merging `(l,o)` creates `lo`, leaving `lo w </w>` and `lo t </w>`. This toy does not reproduce the paper's example or its results.

```python
for _ in range(merge_budget):
    counts = weighted_adjacent_pair_counts(dictionary)
    pair = max(counts, key=counts.get)
    dictionary = merge_everywhere(dictionary, pair)
    rules.append(pair)
```

Joint BPE learns merges from both languages together. Shared spellings then tend to get consistent segmentation. This can help copying names across languages. It does not force related meanings to share a spelling. In Transformer code, token IDs index rows of an embedding matrix; changing the tokenizer changes sequence length and vocabulary size, not \(d_{model}\) by itself.

## What they showed (numbers)

Table 2 evaluates English–German on newstest2015. The dictionary-backed word baseline, WDict, reaches 22.0 BLEU for a single model and 24.2 for an eight-model ensemble. Joint BPE with the listed 90,000 vocabulary reaches 22.8 and 24.7. Separately learned BPE-60k reaches 21.5 and 24.5. Character-bigram segmentation with a 50,000-word shortlist reaches 22.8 and 25.3, so BPE is not the best BLEU row in every comparison.

The rare-word analysis is particularly relevant: ensemble rare-word unigram F1 is 36.8 for WDict and 41.8 for joint BPE. F1 combines precision and recall for correctly translated word occurrences. The paper also uses CHRF3, a character-based overlap score, because whole-word BLEU can understate improvements in rare-word handling. This comparison supports subword representation without claiming every unseen character is automatically covered.

## Why it matters and what came after

[GNMT](wu_gnmt_1609.08144.md) uses wordpieces, another subword design. [SentencePiece](kudo_richardson_sentencepiece_1808.06226.md) packages raw-text subword training and encoding. [Subword regularization](kudo_subword_regularization_1804.10959.md) samples alternative segmentations. The [Transformer](attention_is_all_you_need_1706.03762.md) uses shared BPE for its English–German experiment, making tokenization part of the reproducible recipe rather than a neutral preprocessing detail.

## Where it shows up in this tutorial

[Chapter 14.2](../../tutorial/14_tokenization_from_scratch.md#142-the-bpe-training-algorithm-step-by-step) develops the merge algorithm, and §14.4 covers applying learned rules. `code/08_bpe_from_scratch.py` implements the teaching tokenizer. Chapter 23.4 trains a shared SentencePiece BPE model using `code/wmt14/prepare_data.py`. That toolkit choice is a later implementation choice, not the exact original paper's software.

## How to read the paper

Read the abstract, §3's segmentation discussion, and the BPE algorithm listing. Then inspect Table 1's vocabulary and unknown-token counts and Table 2's rare-word results. Save the detailed English–Russian examples for later. By hand, perform two merges on a frequency-weighted toy dictionary and then encode a new word using the same ordered rules.

## Common misreadings

BPE pieces need not be linguistic roots or meaningful units. The merge count is not always equal to final vocabulary size. Character BPE and byte-level BPE have different coverage properties. Joint segmentation also does not mean the neural translation model must share every source and target parameter.

## ✅ Check yourself (3 questions, answers in italics)

1. Why weight pair counts by word frequency? *The algorithm should reflect occurrences in the corpus, not just distinct word types.*
2. Do we relearn merges for each sentence? *No; inference applies the trained rules.*
3. Does this paper establish BPE as best in every metric? *No; other subword variants win some rows.*
