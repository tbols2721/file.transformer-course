# Effective Approaches to Attention-based Neural Machine Translation
**Minh-Thang Luong, Hieu Pham, and Christopher D. Manning, 2015** · arXiv 1508.04025 · `paper/01_foundations/luong_effective_attention_1508.04025.pdf`
**Read this when you reach:** Chapter 05 (dot-product and local attention) · **Difficulty:** 3 · **Time:** ~8 min

## The problem (what was broken before)

Attention had made neural translation less dependent on a single source vector. But “use attention” still leaves design choices. Which decoder state should score source states? How should compatibility be computed? Must every step examine every source word? And should the decoder remember its previous attention-derived context?

This paper examines those choices in LSTM translation models. The problem is both quality and computation: global retrieval can help, but its work grows with source length. The authors explore a restricted local lookup without turning selection into a nondifferentiable hard decision.

## The key idea, in plain words

Global attention scores all source positions. Local attention restricts retrieval to a window, whose center is either tied to the target position or predicted by a learned function. A local predicted center can move as translation reorders words.

The paper also feeds the previous attention-enriched representation into the next decoder input. This input-feeding mechanism lets later decisions depend on earlier contexts. It resembles tracking translation history, though it is not an explicit guarantee that each source word gets translated exactly once.

## The method, step by step

For global attention:
\[
a_t(s)=\frac{\exp(\operatorname{score}(h_t,\bar h_s))}{\sum_{s'}\exp(\operatorname{score}(h_t,\bar h_{s'}))},\qquad
c_t=\sum_s a_t(s)\bar h_s.
\]
Two score options are:
\[
\operatorname{score}(h_t,\bar h_s)=h_t^\top\bar h_s\quad\text{(dot)},\qquad
h_t^\top W_a\bar h_s\quad\text{(general)}.
\]

- \(t\): target step; \(s,s'\): source positions.
- \(h_t\): current top decoder state; \(\bar h_s\): encoder state.
- \(a_t(s)\): source weight; \(c_t\): weighted context.
- \(W_a\): learned matrix for the general scorer; \(\top\): transpose.
- \(\operatorname{score}\): scalar compatibility function.

Run the source encoder and current decoder step. Score the source states, normalize, and calculate context. Concatenate context with the current decoder state, transform them through a learned layer with tanh, and produce vocabulary probabilities. With input feeding, retain that transformed representation as part of the next step's input.

Illustrative dot-product example: let the decoder state be \((1,0)\), with source states \((0,2)\) and \((\ln3,0)\). Their scores are 0 and \(\ln3\), so the weights are 0.25 and 0.75. Context becomes \((0.75\ln3,0.5)\). These are invented teaching inputs, not measurements.

For local-p attention, a learned sigmoid predicts a center between the beginning and end of the source. Scores within the surrounding window are weighted by a Gaussian centered there. A Gaussian is a smooth bell-shaped weighting function: nearby positions receive a stronger spatial preference. Read the paper's local equations before assuming they are identical to a masked global softmax.

In tutorial notation, \(h_t\) serves as a query and \(\bar h_s\) supplies keys and values. The Transformer generalizes this arrangement to learned projections and multiple heads, and scales its dot products by \(\sqrt{d_k}\). The unscaled dot product here is its predecessor, not the full Transformer formula.

## What they showed (numbers)

Table 1 reports tokenized WMT14 English–German BLEU. The reversed-source, dropout baseline gets 14.0. Adding global location attention reaches 16.8, input feeding reaches 18.1, and local-p general attention reaches 19.0. Unknown-word replacement raises that model to 20.9; an eight-model ensemble with replacement reaches 23.0.

The useful ablation is the incremental comparison: 14.0 to 19.0 concerns attention and input feeding, while 19.0 to 20.9 adds a separate replacement procedure. Table 4 compares score choices. Global dot attention gets 18.6 before replacement and 20.5 afterward; local-p general gets 19.0 and 20.9. Local-m dot has perplexity above 7.0 in both tested runs. Thus the experiment does not establish that dot attention is best under every architecture.

## Why it matters and what came after

[Bahdanau](bahdanau_nmt_align_translate_1409.0473.md) provides additive recurrent attention. [ConvS2S](gehring_convs2s_1705.03122.md) uses dot-product retrieval with convolutional sequence representations. The [Transformer](attention_is_all_you_need_1706.03762.md) makes global self-attention central. Local attention also supplies a conceptual route toward restricted attention, but modern local Transformer schemes should not be treated as implementations of this specific predicted-window model.

## Where it shows up in this tutorial

[Chapter 5.8](../../tutorial/05_sequences_before_transformers.md#58-the-first-attention-let-the-decoder-look-back-20142015) mentions Luong's dot-product step. Chapter 21.7 discusses the Transformer's scoring choice. `code/01_attention_numpy.py` lets you compute dot scores and weighted values, with the later scaling factor. The tutorial does not implement Luong's predicted Gaussian window; Chapter 25's restricted-attention discussion is a conceptual continuation.

## How to read the paper

Read Figures 2–4, §3.1's global model, and the score definitions first. Then read Table 1 in order rather than jumping to the ensemble result. Use Table 4 to inspect which combinations succeed. Leave the alignment-error analysis for a second pass. By hand, compare dot scores before and after changing only the query vector; the values stay fixed while their mixture changes.

## Common misreadings

Local attention is not hard attention: its weighting is designed to support gradient training. Input feeding is not the Transformer's residual connection. Unknown-word replacement is an additional decoding operation. Finally, a gain attributed to a whole attention recipe should not be attributed only to the dot-product scorer.

## ✅ Check yourself (3 questions, answers in italics)

1. What distinguishes global and local attention? *The source positions considered at each decoding step.*
2. What does input feeding retain? *The previous attention-enriched decoder representation.*
3. Does the dot scorer include Transformer scaling? *No; the Transformer adds the square-root divisor.*
