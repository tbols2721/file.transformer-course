# Convolutional Sequence to Sequence Learning
**Jonas Gehring, Michael Auli, David Grangier, Denis Yarats, and Yann N. Dauphin, 2017** · arXiv 1705.03122 · `paper/01_foundations/gehring_convs2s_1705.03122.pdf`
**Read this when you reach:** Chapter 05 (parallel alternatives to recurrence); Chapter 07 (the comparator) · **Difficulty:** 4 · **Time:** ~8 min

## The problem (what was broken before)

An RNN's next hidden state depends on the previous one. Even during teacher-forced training, that dependency limits parallel computation across sequence positions. GPUs are efficient when many similar operations can run together, so the model's dependency structure affects how useful the hardware is.

The paper explores convolutional encoder–decoder models. A convolution computes features from a local neighborhood using shared weights. Stacking layers lets information travel farther. The challenge is to build a translation model that combines this parallel training with source retrieval and prevents the decoder from accessing future target tokens.

## The key idea, in plain words

Process local token windows with convolutions instead of recurrent state updates. Use gated linear units, or GLUs, to control what each convolution passes onward. Add residual shortcuts to train deep stacks and a separate source-attention module at each decoder layer.

Local convolutions create a hierarchy: nearby words interact in lower layers, more distant words in higher layers. Unlike full self-attention, a single convolutional layer cannot directly mix every source position. Attention still supplies the decoder with direct retrieval from the encoder output.

## The method, step by step

A GLU splits a convolution's output into two halves:
\[
v([A\ B])=A\odot\sigma(B).
\]
The layerwise source attention is:
\[
a_{ij}^l=\frac{\exp(d_i^l\cdot z_j^u)}{\sum_t\exp(d_i^l\cdot z_t^u)},\qquad
c_i^l=\sum_j a_{ij}^l(z_j^u+e_j).
\]

- \(A,B\): two equally sized halves of the convolution output.
- \(\sigma\): sigmoid producing gate values; \(\odot\): elementwise multiplication.
- \(l\): decoder layer; \(u\): final encoder layer; \(i\): target position.
- \(j,t\): source indices; \(d_i^l\): projected decoder summary including the target embedding.
- \(z_j^u\): final encoder representation; \(e_j\): source embedding including position information.
- \(a_{ij}^l\): normalized attention weight; \(c_i^l\): source context added to that decoder layer.

First embed tokens and add learned position embeddings. Run padded encoder convolutions, with GLUs and residual additions. Run decoder convolutions arranged so each position can depend only on its known prefix. For every decoder layer, calculate source attention and add its context. Produce next-token logits from the final layer.

Illustrative gate calculation: if \(A=(2,-1)\) and \(B=(0,0)\), sigmoid gates are \((0.5,0.5)\), giving \((1,-0.5)\). The gate does not force outputs to be positive: it scales the unrestricted \(A\) branch. This is a teaching example.

Attention's keys and values differ here. The matching score uses \(z_j^u\), but the averaged content is \(z_j^u+e_j\). That makes the key/value distinction concrete before the Transformer's separate learned projections. The paper's \(d_i^l\) is a vector; it is not tutorial \(d_{model}\), a feature count.

```python
features, gate_logits = convolution(x).chunk(2, dim="features")
x = shortcut + features * sigmoid(gate_logits)
```

This sketch omits the paper's scaling, projection, and attention details. Training can compute all known-prefix positions together. Inference still generates tokens sequentially because future target tokens are not yet known. Parallelizable training should not be mistaken for predicting an entire unknown translation in one operation.

## What they showed (numbers)

Table 1 gives WMT14 English–German BLEU of 25.16 for ConvS2S with BPE, versus 24.61 for GNMT with wordpieces. English–French ConvS2S reaches 40.51 in this PDF's table, compared with 39.92 for GNMT with reinforcement-learning refinement. The later Transformer comparison table lists ConvS2S English–French as 40.46; report the numbers as belonging to their respective tables rather than silently substituting one.

Table 4's smaller ablation setup gets 21.7 BLEU with positions, 21.3 without source positions, 21.5 without target positions, and 21.2 without either. Table 5 compares attention placement: all five decoder layers reach 21.63 BLEU and validation perplexity 6.65; only the last layer reaches 20.24 and 7.66. These are a different experimental configuration from the main BPE benchmark, so the lower absolute scores are not contradictory.

## Why it matters and what came after

[Luong](luong_effective_attention_1508.04025.md) supplies recurrent dot-product retrieval comparisons. [ResNet](he_resnet_1512.03385.md) supplies residual shortcuts. The [Transformer](attention_is_all_you_need_1706.03762.md) replaces the convolutional mixing path with full self-attention. [GLU variants](shazeer_glu_variants_swiglu_2002.05202.md) later explore gating inside Transformer feed-forward blocks; those are related mechanisms, not the same convolutional architecture.

## Where it shows up in this tutorial

[Chapter 5.9](../../tutorial/05_sequences_before_transformers.md#59-convolutional-sequence-models) introduces this alternative. Chapter 21.10 annotates the Transformer's complexity and path-length table, using `code/14_paper_checks.py` for calculations. Chapter 7.11 compares translation results. The tutorial does not implement ConvS2S; `code/transformer.py` supplies the later model for comparison.

## How to read the paper

Read Figure 1, the GLU definition, and §3.3's attention equations. Then inspect Table 1 and the attention-placement ablation. Save detailed CPU/GPU speed measurements until you can distinguish generation from training. By hand, compute a GLU output and count how many layers of a local window are needed before two distant tokens can communicate through convolution alone.

## Common misreadings

“Entirely convolutional” describes the sequence-processing backbone, not the absence of attention. GLUs are not LSTM cells: there is no carried recurrent memory in the gate formula. Convolutional causality still matters during teacher forcing. Finally, the same-size window at each layer does not imply the whole network sees only that one window.

## ✅ Check yourself (3 questions, answers in italics)

1. Why are training positions parallelizable? *Convolutions do not require a previous-position hidden-state update.*
2. Are keys and values identical in its attention? *No; values additionally include the source embedding.*
3. Is generation fully parallel? *No; new target tokens still depend on the generated prefix.*
