# Attention Is All You Need
**Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, and Illia Polosukhin, 2017** · arXiv 1706.03762 · `paper/attention_is_all_you_need_1706.03762.pdf`
**Read this when you reach:** Chapter 07 (the whole architecture); Chapter 21 (close reading); Chapter 23 (reproduction) · **Difficulty:** 4 · **Time:** ~8 min

## The problem (what was broken before)

Translation models already used attention, but recurrent or convolutional layers still built their sequence representations. Recurrence requires one position's state before computing the next. Convolutions allow parallel training, but distant positions communicate through multiple local layers. The authors ask whether attention itself can do the sequence mixing.

Their task is sequence transduction: turn an input sequence into an output sequence, here principally translation. The model retains an encoder that reads the source and an autoregressive decoder that predicts each target token given the preceding target tokens. The change is inside those networks, not abandonment of the translation probability model.

## The key idea, in plain words

At every layer, let each token retrieve information from other allowed tokens using learned compatibility scores. Multiple attention heads perform separate retrievals, then combine their results. A feed-forward network transforms each position's features independently. Residual addition and layer normalization surround these operations.

The encoder can inspect the entire source. Decoder self-attention sees only its known target prefix, while encoder–decoder attention retrieves from the source. Since attention alone does not encode order, position information is added to embeddings. These pieces together form the Transformer; attention by itself is not the complete model.

## The method, step by step

The two central computations are:
\[
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V,
\qquad
\operatorname{FFN}(x)=\max(0,xW_1+b_1)W_2+b_2.
\]

- \(Q,K,V\): matrices of query, key, and value vectors; rows correspond to positions.
- \(d_k\): number of features in each query/key; \(d_v\): value width.
- \(\top\): transpose; softmax operates across keys separately for each query.
- \(x\): one position's input to the feed-forward network.
- \(W_1,W_2,b_1,b_2\): learned weights and biases; \(\max(0,\cdot)\): ReLU.
- \(d_{model}\): shared representation width; \(d_{ff}\): intermediate feed-forward width.
- \(h\): number of attention heads; each head has separate learned query/key/value projections.

1. Embed source and shifted target IDs, multiply embeddings by \(\sqrt{d_{model}}\), and add positional encodings. The paper uses sine and cosine coordinates at different frequencies; learned positions are tested too.
2. Project representations separately for each head. Compute scaled query–key products, apply masks to forbidden logits, normalize, and multiply by values. Concatenate head outputs and project back to \(d_{model}\).
3. In an encoder layer, run source self-attention then the feed-forward network. Wrap each sublayer with the original post-LN operation `LayerNorm(x + dropout(sublayer(x)))`. Post-LN means normalization follows the residual sum.
4. In a decoder layer, run causal self-attention, source cross-attention, then the feed-forward network. Causal means no access to future target positions. Cross-attention obtains queries from decoder states and keys/values from the final encoder output.
5. Project decoder states to vocabulary logits. Train on correct next tokens using shifted targets; generate sequentially at inference.

The base architecture has six encoder and six decoder layers, \(d_{model}=512\), \(h=8\), \(d_k=d_v=64\), and \(d_{ff}=2048\). “Identical layers” means repeated structure, not shared parameters. A target length \(T\) and source length \(S\) give cross-attention scores of shape \(T\times S\) per head.

Illustrative calculation: take a four-feature query \((2,0,0,0)\) and keys \((1,0,0,0)\), \((0,1,0,0)\). Raw scores are 2 and 0; dividing by \(\sqrt4=2\) gives 1 and 0. Softmax weights are approximately 0.731 and 0.269. Values \((10,0)\), \((0,10)\) yield output \((7.31,2.69)\). These are teaching vectors. Values supply content; keys determine its weighting.

```python
scores = Q @ K.transpose(-2, -1) / sqrt(d_k)
scores = scores.masked_fill(forbidden, float('-inf'))
output = softmax(scores, dim=-1) @ V
```

With independent zero-mean unit-variance query/key coordinates, the dot product has variance \(d_k\). Scaling counters that growth before softmax. It is an initialization-scale argument, not a claim that every trained score has unit variance.

Training uses Adam with \(\beta_1=0.9,\beta_2=0.98,\epsilon=10^{-9}\), a learning rate rising for 4,000 warmup steps then decaying with inverse square root of step, dropout, and label smoothing of 0.1. Source–target embeddings and output weights are shared. The schedule is \(lrate=d_{model}^{-0.5}\min(t^{-0.5},t\,w^{-1.5})\), where \(t\) is the update number and \(w\) is the warmup-step count. Use \(t\ge1\) to avoid the inverse-square-root singularity. At \(t=w\), its peak is \(1/\sqrt{d_{model}w}\) (derived from the paper’s formula). Decoding also uses checkpoint averaging and beam search with length penalty; those matter to the reported scores.

## What they showed (numbers)

Table 2 reports WMT14 English–German BLEU of 27.3 for base and 28.4 for big. GNMT plus reinforcement learning gets 24.6; ConvS2S gets 25.16; the ConvS2S ensemble gets 26.36. English–French base is 38.1 and big is 41.8 in Table 2. **The abstract also says 41.8, but §6.1 says 41.0; the PDF is internally inconsistent.**

The base trains for 100,000 steps, described as 12 hours; big trains for 300,000 steps, 3.5 days, on eight NVIDIA P100 GPUs. These are historical measurements, not DGX Spark timing predictions. Reported training costs are estimates based on runtime and assumed GPU throughput.

Table 3 uses development data, without checkpoint averaging: base is 25.8 BLEU and perplexity 4.92. One head gives 24.9 BLEU; 32 heads gives 25.4, so more heads is not monotonically better. Without label smoothing, perplexity improves to 4.67 but BLEU falls to 25.3. Learned positions give 25.7, near the sinusoidal result. These development scores must not be compared as though they were Table 2's test scores.

## Why it matters and what came after

[Bahdanau](bahdanau_nmt_align_translate_1409.0473.md) explains learned source retrieval; [Luong](luong_effective_attention_1508.04025.md) develops dot-product attention. [ResNet](he_resnet_1512.03385.md) and [LayerNorm](ba_layer_normalization_1607.06450.md) explain the surrounding training stack. The tutorial later builds decoder-only models, but this paper's main architecture is encoder–decoder. Removing the encoder is a subsequent specialization, not the original translation design.

## Where it shows up in this tutorial

[Chapter 7.5–7.8](../../tutorial/07_transformer_architecture.md#75-step-3-the-encoder-layer-31-6) traces the architecture. Chapter 6.3 computes attention; Chapter 21.7–21.12 annotates equations, training, and results with `code/14_paper_checks.py`. `code/transformer.py` implements the model. Chapter 23.4–23.9 uses `code/wmt14/prepare_data.py`, `train_translation.py`, and `translate.py` for the reproduction pipeline. DGX Spark execution belongs to the later hardware chapters, not the 2017 evidence.

## How to read the paper

Read Figure 1 with §3.1, then Figure 2 and §3.2. Trace tensor shapes before §3.3–3.5. Read §5 and Table 2 together; follow with Table 3's ablations. Save parsing and appendix attention plots for later. Compute the tiny attention example, then mask one key and verify its weight becomes zero. Next trace where each decoder sublayer obtains its inputs.

## Common misreadings

“All you need” does not mean no feed-forward layers, positions, or training recipe. Parallel training does not imply parallel autoregressive generation. The original uses post-LN, not the pre-LN common in later models. Attention plots are suggestive behavior, not guaranteed causal explanations. Perplexity is per BPE wordpiece, not per word. Finally, the paper's quadratic attention cost remains relevant for long contexts.

## ✅ Check yourself (3 questions, answers in italics)

1. What supplies cross-attention keys and values? *The final encoder representations, projected for each head.*
2. Why shift targets as well as mask? *Each prediction must receive known preceding tokens rather than its own answer.*
3. Why can smoothing improve BLEU but worsen perplexity? *It discourages certainty while potentially improving decoded translation quality.*
