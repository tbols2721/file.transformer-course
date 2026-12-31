# Neural Machine Translation by Jointly Learning to Align and Translate
**Dzmitry Bahdanau, Kyunghyun Cho, and Yoshua Bengio, 2014** · arXiv 1409.0473; ICLR 2015 · `paper/01_foundations/bahdanau_nmt_align_translate_1409.0473.pdf`
**Read this when you reach:** Chapter 05 (attention escapes the fixed-vector bottleneck) · **Difficulty:** 3 · **Time:** ~8 min

## The problem (what was broken before)

Early neural encoder–decoder systems compress a source sentence into one fixed-length vector. The decoder must recover every needed detail from that vector while generating the translation. This becomes especially demanding for long sentences. The issue is access: the decoder cannot return to a particular source position once the encoder has finished.

The paper proposes learning where to look while learning what to translate. Alignment means a correspondence between source and target positions. Traditional translation systems often estimate it in a separate stage. Here the alignment mechanism is part of the neural computation and receives gradients from translation loss.

## The key idea, in plain words

Keep a sequence of encoder annotations, one vector per source position. For each new target word, score those annotations using the decoder's previous state. Turn scores into weights with softmax, then form a weighted average. This average is the context vector for that decoding step.

The model can change its focus as it writes. “Soft” alignment means several positions can contribute, rather than selecting one hard position. This is useful when translation needs a phrase or when grammatical agreement depends on neighboring words. The encoder still uses recurrence; attention changes retrieval, not all sequence computation.

## The method, step by step

The central computation is:
\[
e_{ij}=a(s_{i-1},h_j),\qquad
\alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{k=1}^{T_x}\exp(e_{ik})},\qquad
c_i=\sum_{j=1}^{T_x}\alpha_{ij}h_j.
\]
The appendix implements the alignment score with an additive network:
\[
a(s,h)=v_a^\top\tanh(W_a s+U_a h).
\]

- \(i\): target position; \(j,k\): source positions; \(T_x\): source length.
- \(s_{i-1}\): previous decoder hidden state; \(h_j\): source annotation.
- \(a\), \(e_{ij}\): learned compatibility function and its scalar score.
- \(\alpha_{ij}\): normalized source weight; \(c_i\): context vector.
- \(W_a,U_a\): learned projection matrices; \(v_a\): learned vector reducing hidden features to a score.
- \(\tanh\): bounded elementwise activation; \(\exp\): exponential function.

First run a bidirectional encoder: one recurrent network reads forward and another reads backward. Concatenate their states at each source position. Thus an annotation can contain information about words on both sides. Next score every annotation against the previous decoder state. Normalize across source positions, construct context, and use it with the previous target token to update the decoder and predict the next token.

Illustrative example: two scores are 0 and \(\ln 3\), giving softmax weights 0.25 and 0.75. For annotations \((2,0)\) and \((0,4)\), context is \((0.5,3)\). The average is a vector, not a chosen word. Gradients flow through both the annotation vectors and the weights.

```python
scores = alignment(previous_decoder_state, annotations)
weights = softmax(scores, axis="source")
context = sum(w * h for w, h in zip(weights, annotations))
```

To map to the tutorial, the decoder state plays the query role; annotations supply matching information analogous to keys and content analogous to values. This is a conceptual mapping, not the Transformer's separate learned \(Q,K,V\) projections. The additive scorer also has no \(1/\sqrt{d_k}\) divisor.

## What they showed (numbers)

Table 1 reports English–French BLEU. RNNencdec-50 gets 17.82 on all test sentences, while RNNsearch-50, the attention model, gets 26.75. The longer-trained RNNsearch-50 variant reaches 28.45. Moses, the phrase-based translation baseline, reaches 33.30 on that full set, so attention does not beat it there.

On the subset without unknown words, the longer-trained attention model gets 36.15 versus Moses's 35.63. This is a different evaluation subset, not a reversal of the full-test result. Figure 2's sentence-length comparison is the most relevant diagnostic: attention deteriorates less on long sentences than the fixed-vector baseline. The comparison changes a model design rather than isolating every component in a modern large ablation grid.

## Why it matters and what came after

[Seq2seq](sutskever_seq2seq_1409.3215.md) explains the fixed-vector architecture. [Luong attention](luong_effective_attention_1508.04025.md) studies dot-product and local alternatives. The [Transformer](attention_is_all_you_need_1706.03762.md) uses attention within the encoder and decoder as well as between them. These papers make a useful progression: encode once, retrieve repeatedly, then make retrieval the main sequence-mixing operation.

## Where it shows up in this tutorial

[Chapter 5.8](../../tutorial/05_sequences_before_transformers.md#58-the-first-attention-let-the-decoder-look-back-20142015) introduces the learned look-back mechanism. Chapter 6.4 contrasts encoder–decoder attention with self-attention. `code/01_attention_numpy.py` demonstrates the later scaled dot-product operation; it is not an implementation of this additive recurrent model. Chapter 21.7 compares the two scoring families while annotating the Transformer.

## How to read the paper

Read the introduction's bottleneck argument, Figure 1, and §3.1's context equations. Then inspect Table 1 and the sentence-length and alignment figures. The recurrent-cell details in the appendix can wait until the retrieval operation is clear. Compute the two-position weighted context above, then change one score and watch how both weights change because they share a denominator.

## Common misreadings

The paper is an early central NMT attention contribution, not a claim that no previous neural attention existed. Its decoder remains sequential. An attention plot shows the model's weighted retrieval, not guaranteed linguistic word alignment or a complete explanation of its prediction. The no-unknown-word subset must never be presented as the full benchmark.

## ✅ Check yourself (3 questions, answers in italics)

1. What changes as each target word is generated? *The source weights and therefore the context vector.*
2. Why can this mechanism be trained end to end? *Soft scores, normalization, and weighted sums are differentiable.*
3. Does it remove recurrence? *No; both encoding and decoding still use recurrent networks.*
