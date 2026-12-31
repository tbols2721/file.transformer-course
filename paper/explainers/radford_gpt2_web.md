# Language Models are Unsupervised Multitask Learners
**Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever, 2019** · OpenAI technical report · `paper/03_pretraining_and_scaling/radford_gpt2_web.pdf`
**Read this when you reach:** Chapter 19 (connect broad text training to the modern GPT build) · **Difficulty:** 2 · **Time:** ~10 min

## The problem (what was broken before)

GPT-1 transferred from books but usually required a separately fine-tuned model for each task. Could a language model perform useful tasks simply by being shown text that makes the desired continuation clear? That would reduce reliance on labeled task-specific datasets.

There is also a practical tokenization problem. A model that lowercases text, discards whitespace or replaces unfamiliar characters with an unknown token cannot faithfully represent every input. Web text and code make those losses particularly noticeable.

## The key idea, in plain words

Train a larger causal Transformer on varied web pages. At evaluation, present a document, question or task cue as text and let the ordinary continuation probabilities do the work. **Zero-shot transfer** means using the model on a target task without training it on that task's labeled examples.

The hypothesis is that natural text already contains many demonstrations of tasks: translations, questions and answers, summaries and explanations. A single language-model objective can therefore encourage several useful behaviors. The paper supplies evidence for this claim, but performance varies widely across tasks.

## The method, step by step

Collect WebText from outbound Reddit links subject to the paper's filtering. Train different model sizes on the same broad source. Use byte-level BPE: convert text into UTF-8 bytes, then merge frequent byte sequences into tokens. This gives a complete base alphabet rather than a list of only previously seen characters.

The central probabilistic factorization is:

\[
p(x)=\prod_{i=1}^{n}p(s_i\mid s_1,\ldots,s_{i-1}).
\]

- $x$: a complete text sequence.
- $s_i$: its token at position $i$.
- $n$: sequence length.
- $p(x)$: the probability assigned to the complete sequence.
- $p(s_i\mid s_{<i})$: the next-token softmax probability given earlier tokens.

A task prompt is just part of the earlier tokens. For an illustrative example, not a paper result, write “English: cat; French:” and compare candidate continuation probabilities. No classifier layer or optimizer step is needed to choose the more probable continuation. Whether the model has learned the translation is an empirical question.

The architecture moves layer normalization before each sub-block and adds final normalization. **Pre-norm** means normalizing a sub-block's input before attention or the feed-forward computation. Learned positions remain; this is not yet the rotary-position recipe of newer models. The vocabulary has **50,257** entries, the context grows to **1,024** tokens, and the largest model has **48** layers with $d_\text{model}=\mathbf{1,600}$.

A schematic evaluation loop is:

```python
# Schematic: task formatting matters; weights remain fixed.
prompt_ids = tokenize(document + question + answer_cue)
answer_ids = generate(model, prompt_ids)
score(detokenize(answer_ids), reference_answer)
```

For perplexity, sum token log probabilities and normalize by the evaluation dataset's specified units. Perplexity is the exponential of average negative log probability. Byte tokens and benchmark words are different units, so the paper uses reversible transformations when comparing word-based datasets.

## What they showed (numbers)

Table 3 reports LAMBADA last-word accuracy of **63.24%** for the **1,542M** model, versus the prior **59.23%**. Its perplexity is **8.63**, against **99.8** in the listed earlier perplexity baseline. WikiText-103 perplexity is **17.48**, compared with **18.3** previously. Lower perplexity is better; higher accuracy is better.

The exception matters: on the One Billion Word benchmark GPT-2 has perplexity **42.16**, worse than the baseline's **21.8**. The abstract also reports CoQA question-answering performance around **55 F1**, not parity with the strongest supervised systems.

The main controlled comparison is model capacity rather than removal of a new objective. LAMBADA accuracy rises from **45.99%** at **117M** to **63.24%** at **1,542M**, though individual metrics are not perfectly monotonic. This supports scaling within the recipe; it does not isolate every architectural change.

## Why it matters and what came after

[GPT-1](radford_gpt1_web.md) gives the supervised-transfer starting point. [GPT-3](brown_gpt3_2005.14165.md) tests examples inside prompts at larger scale. [Kaplan scaling laws](kaplan_scaling_laws_2001.08361.md) study how language-model loss varies with resources. Read the results together: broad next-token training supports transfer, while neither a larger decoder nor lower average loss guarantees every task improves.

## Where it shows up in this tutorial

[Chapter 14.5](../../tutorial/14_tokenization_from_scratch.md) explicitly implements byte-level BPE ideas in `code/08_bpe_from_scratch.py`. Chapter 18.11 compares GPT-2's optimizer choices. [Chapter 19](../../tutorial/19_build_a_modern_gpt.md), especially Steps 5–9, builds a causal language model in `code/lab_gpt/my_gpt.py` and `code/lab_gpt/train_gpt.py`. That lab adopts later block components; it is not the exact GPT-2 architecture.

## How to read the paper

Read Sections 2.1–2.3 for data, input representation and model changes. Then study Table 3 and one task-specific evaluation description before the conclusion. Skip the long generated samples initially: entertaining samples are weaker evidence than a specified evaluation.

Compute a short candidate continuation's log probability by adding its token log probabilities. Check whether the evaluation compares complete strings, final words or normalized likelihoods; these are different scoring rules.

## Common misreadings

“Unsupervised multitask” does not mean task labels never occur in the corpus: web text can contain examples naturally. “Zero-shot” also does not guarantee absence of benchmark overlap, which the paper investigates. Byte-level BPE is not one token per byte after merging. Finally, GPT-2's pre-norm blocks should not be silently replaced by Llama's RMSNorm and rotary positions when describing this report.

## ✅ Check yourself (3 questions, answers in italics)

1. What changes when switching zero-shot tasks? *The text prompt and scoring procedure; model weights stay fixed.*
2. Why use bytes before BPE? *They provide a complete alphabet for encoding arbitrary text.*
3. Did GPT-2 beat every listed LM baseline? *No; the One Billion Word result is a clear counterexample.*
