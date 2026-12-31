# Chapter 21: The annotated paper: "Attention Is All You Need", read line by line

> **Level:** 301 (readable at 201 if you follow the links). Assumes the whole tutorial, Chapters 1–13.
> **Goal:** Read the original paper fluently: for every paragraph, know what it says, why it is there, what it quietly assumes, and where this tutorial proves or demonstrates it. Spot the paper's known quirks without being thrown by them.
> **Code:** `code/14_paper_checks.py` recomputes every number this chapter comments on (parameter counts, FLOP estimates, BLEU margins, learning rates, wavelengths). No training; it runs in seconds. · notebook: [notebooks/nb21_annotated_paper_checks.ipynb](../notebooks/nb21_annotated_paper_checks.ipynb)

---

## 21.1 How to use this chapter

Keep `paper/attention_is_all_you_need.txt` (or the PDF in `paper/`) open beside this file. The paper is 10 pages of text plus references and three pages of attention pictures. This chapter walks through it in the paper's own order, one section at a time. For each passage you get:

- a short **verbatim quotation** in a `>` block (or a *(paraphrase)*, marked as such, for long passages),
- **What this means** in plain words,
- **Why it's there**: what the authors are responding to or defending against,
- **Easy to miss**: subtle points, hedges, and quirks,
- **Tutorial pointer**: the chapter and section that explains the idea in depth.

**One note on quotations.** The text file is a `pdftotext` extraction of [arXiv 1706.03762v7](https://arxiv.org/abs/1706.03762v7), and the extraction mangles math: subscripts are flattened (`dmodel`, `dk`), square roots float on their own line, and a few figure captions come out with their lines shuffled. Quotations here are copied from that file and then cleaned in the obvious way only: `dmodel` becomes $d_\text{model}$, `√dk` becomes $\sqrt{d_k}$, hyphenated line breaks are joined, and caption lines are put back in order. Nothing else is changed, including the paper's own typos.

### A suggested first-reading order

The paper is written for 2017 readers who already knew the recurrent translation systems it replaces. If you read it top to bottom, you hit three pages of context before the first idea. A better first pass:

| Step | Read | Why first |
|---|---|---|
| 1 | §3.2 (Attention, 3.2.1–3.2.3) | the core mechanism; you already computed it by hand in Chapter 6.3 |
| 2 | §3.1 and Figure 1 | how attention is stacked into encoder and decoder layers (Chapter 7.1) |
| 3 | §3.3–3.5 | the other three ingredients: FFN, embeddings, positions |
| 4 | §4 and Table 1 | the argument for *why* self-attention |
| 5 | §5 | how it was trained |
| 6 | §6 and Tables 2–4 | what came out |
| 7 | §1–2 and the Abstract | now the historical framing makes sense |
| 8 | §7 and the appendix | what they predicted, and what the heads learned |

### Ten terms to know before opening the paper

| Term | One-line meaning | Tutorial |
|---|---|---|
| **sequence transduction** | mapping an input sequence to an output sequence (translation, parsing, summarization); "transduce" just means "convert one form into another" | 5.7 |
| **encoder / decoder** | the half that reads the input / the half that writes the output | 5.7, 7.1 |
| **auto-regressive** | generating one token at a time, each conditioned on the ones already produced | 5.4 |
| **BPE / word-piece vocabulary** | subword tokens learned by merging frequent pairs; "shared" means one vocabulary for both languages | 5.2 |
| **residual connection** | $x + f(x)$: the layer learns a change, the input passes straight through | 3.10b |
| **layer normalization** | rescale each token's vector to mean 0, variance 1, then learned scale and shift | 3.10c |
| **dropout** | randomly zero a fraction of activations during training | 3.9 |
| **BLEU** | translation score from n-gram overlap with references; 0–100, higher is better | 10.9 |
| **perplexity** | $e^{\text{cross-entropy}}$; "as confused as choosing among this many tokens" | 2.12, 10.9 |
| **beam search** | decoding that keeps the $k$ best partial outputs instead of one | 10.8 |

If any of these is new, read the linked section first. The paper uses all ten without definition.

### 🧠 Think: the question behind this chapter

What makes a paper claim reproducible when its implementation details are incomplete? [Vaswani and colleagues](../paper/explainers/attention_is_all_you_need_1706.03762.md) reported architecture settings and rounded parameter totals in Table 3. A natural first belief is that a vocabulary correction reconciles the counts. Treat that as a hypothesis with predictions for both base and big, rather than an explanation inferred from base alone. Predict whether increasing the shared vocabulary will reduce the absolute count discrepancy in both models.

Prediction: ____ (write it in your log before continuing)

---

## 21.2 Every symbol in the paper, decoded

The paper introduces notation as it goes and reuses some letters. This table collects all of it, with the base-model value where one exists.

| Symbol | Where | Meaning | Base value | Tutorial |
|---|---|---|---|---|
| $x_1,\dots,x_n$ / $z_1,\dots,z_n$ / $y_1,\dots,y_m$ | §3 | input tokens / encoder outputs / output tokens; $n$ = source length, $m$ = target length | | 7.8 |
| $h_t$ | §1 | an RNN's hidden state at step $t$ (not to be confused with the head count $h$) | | 5.5 |
| $N$ | §3.1 | number of identical layers in the encoder and in the decoder | 6 | 7.2 |
| $d_\text{model}$ | §3.1 | width of every vector between sub-layers, and of the embeddings | 512 | 7.2 |
| $Q, K, V$ | §3.2.1 | matrices of queries, keys, values, one row per token | | 6.2, 2.13 |
| $d_k$ | §3.2.1 | width of each query and key (per head) | 64 | 6.6, 8.2 |
| $d_v$ | §3.2.1 | width of each value (per head) | 64 | 6.6 |
| $h$ | §3.2.2 | number of attention heads | 8 | 6.6 |
| $W_i^Q, W_i^K \in \mathbb R^{d_\text{model}\times d_k}$, $W_i^V\in\mathbb R^{d_\text{model}\times d_v}$ | §3.2.2 | per-head projection matrices for head $i$ | $512\times64$ each | 8.8 |
| $W^O\in\mathbb R^{hd_v\times d_\text{model}}$ | §3.2.2 | output projection after concatenating heads | $512\times512$ | 8.8 |
| $W_1, b_1, W_2, b_2$ | §3.3, Eq. 2 | the two linear maps of the feed-forward network | $512\times2048$, $2048\times512$ | 7.5 |
| $d_{ff}$ | §3.3 | inner width of the feed-forward network | 2048 | 7.5 |
| $PE_{(pos,2i)}, PE_{(pos,2i+1)}$ | §3.5 | positional encoding at position $pos$, dimension pair $i$ ($i=0,\dots,d_\text{model}/2-1$) | | 7.4, 8.7 |
| $k$ (offset) | §3.5 | a fixed position offset in "$PE_{pos+k}$" | | 8.7 |
| $k$ (kernel) | Table 1, §4 | convolution kernel width; **same letter, different meaning** | | 5.9 |
| $n, d$ | Table 1, §4 | sequence length, representation width ($=d_\text{model}$) | | 8.13 |
| $r$ | Table 1, §4 | neighbourhood size of restricted self-attention | | 12.9 |
| $P_\text{drop}$ | §5.4 | dropout rate | 0.1 | 10.6 |
| $\epsilon_{ls}$ | §5.4 | label-smoothing mass taken from the correct token | 0.1 | 10.3 |
| $\beta_1, \beta_2, \epsilon$ | §5.3 | Adam's moment decays and its denominator constant | 0.9, 0.98, $10^{-9}$ | 10.4 |
| $lrate$, $step\_num$, $warmup\_steps$ | §5.3, Eq. 3 | learning rate, current step, warmup length | peak $7.0\times10^{-4}$ at step 4000 | 10.5 |
| $\alpha$ | §6.1, §6.3 | beam-search length penalty exponent | 0.6 (translation), 0.3 (parsing) | 10.8 |
| PPL | Table 3 | per-wordpiece perplexity on the dev set | 4.92 | 10.9 |

Two conventions matter. First, the paper writes vectors as **rows** and multiplies on the right ($xW$, not $Wx$); Chapter 8.1 uses the same convention. Second, only **three equations are numbered**: (1) is scaled dot-product attention, (2) is the feed-forward network, (3) is the learning-rate schedule. The multi-head and positional-encoding formulas are unnumbered, so "Equation 1" in later papers always means attention.

---

## 21.3 The Abstract

> The dominant sequence transduction models are based on complex recurrent or convolutional neural networks that include an encoder and a decoder. The best performing models also connect the encoder and decoder through an attention mechanism.

**What this means.** In 2017 the best translation systems were LSTM-based (Google's GNMT) or convolution-based (Facebook's ConvS2S), always with an encoder reading the source and a decoder writing the target, and the good ones used attention as a bridge between the two (Chapter 5.5–5.9).

**Why it's there.** Two sentences of status quo so that the third can announce the departure. Three ingredients are named: recurrence, convolution, attention. The paper keeps the third and drops the first two.

> We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely.

**What this means.** The title, restated. The claim is architectural: attention is not an add-on to an RNN, it *is* the model.

**Easy to miss.** "Simple" is doing work. The model has fewer kinds of parts than an LSTM (no gates, no cell state), and every layer is the same two or three sub-layers. Chapter 7.1 fits the whole thing on one screen.

> Our model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task, improving over the existing best results, including ensembles, by over 2 BLEU.

**What this means.** On the standard English–German benchmark the big model scores 28.4, and the best previous number, even from ensembles of several models, was lower by more than 2 points.

**Easy to miss.** "Over 2" is tight: the best previous ensemble in Table 2 is the ConvS2S Ensemble at 26.36, and $28.4-26.36=2.04$ (`14_paper_checks.py`, block 3). The claim is correct, but by 0.04 BLEU. Also, BLEU is reported to one decimal for the Transformer and to two for most baselines (GNMT's 24.6 and Deep-Att's 39.2 and 40.4 have one), which is just how each source reported it.

> On the WMT 2014 English-to-French translation task, our model establishes a new single-model state-of-the-art BLEU score of 41.8 after training for 3.5 days on eight GPUs, a small fraction of the training costs of the best models from the literature.

**Easy to miss.** The careful phrase is **"single-model"**. On English–French the big Transformer at 41.8 is the best single model, and in Table 2 it also edges the best ensemble (41.29) by 0.51, but the abstract does not claim to beat ensembles here. It claims that only for English–German. Keep this sentence in mind for §6.1, where the same result is reported as **41.0**, not 41.8; see 21.12.

> We show that the Transformer generalizes well to other tasks by applying it successfully to English constituency parsing both with large and limited training data.

**What this means.** A second task, producing parse trees as output sequences, to show the architecture is not a translation-only trick (Chapter 7.11; §6.3 below).

**The author footnote.** Below the author list, the $\ast$ footnote says "Equal contribution. Listing order is random." and then assigns credit by name. One line is worth knowing when you read §3.2 and §3.5: "Noam proposed scaled dot-product attention, multi-head attention and the parameter-free position representation". "Parameter-free position representation" is the sinusoidal encoding of §3.5, so called because it has no learned weights (Chapter 8.12: "Positional encodings have no parameters").

---

## 21.4 §1 Introduction

> Recurrent neural networks, long short-term memory [13] and gated recurrent [7] neural networks in particular, have been firmly established as state of the art approaches in sequence modeling and transduction problems such as language modeling and machine translation [35, 2, 5].

**What this means.** LSTMs [13] and GRUs [7] were the standard tools. "Sequence modeling" means predicting the next token in one sequence (language modeling); "transduction" means producing a second sequence from a first (translation).

**Tutorial pointer.** Chapter 5.5–5.7. The three citations are the seq2seq trio: Sutskever et al. [35], Bahdanau et al. [2], Cho et al. [5].

> Recurrent models typically factor computation along the symbol positions of the input and output sequences. Aligning the positions to steps in computation time, they generate a sequence of hidden states $h_t$, as a function of the previous hidden state $h_{t-1}$ and the input for position $t$.

**What this means.** An RNN's work is sliced by position: to compute the state at word 50 you must first compute word 49. That is the formula $h_t = f(h_{t-1}, x_t)$ in Chapter 5.5.

> This inherently sequential nature precludes parallelization within training examples, which becomes critical at longer sequence lengths, as memory constraints limit batching across examples.

**What this means.** The only way to keep a GPU busy with an RNN is to process many *different* sentences at once (a batch). But long sentences use more memory, so the batch must shrink, and the GPU idles. Within one sentence there is no parallelism at all.

**Why it's there.** This is the paper's central complaint, and the thing self-attention fixes: Chapter 10.1 ("Training is parallel; generation is sequential") and Chapter 5.5, Problem 1.

> The fundamental constraint of sequential computation, however, remains.

**Easy to miss.** The preceding sentence credits "factorization tricks [21] and conditional computation [32]" with speeding up RNNs. [32] is the sparsely-gated mixture-of-experts paper by Shazeer and colleagues, the "MoE" row of Table 2, and an idea that returns in modern LLMs (Chapter 12.10). Such tricks shrink the per-step work; they cannot remove the chain of steps.

> Attention mechanisms have become an integral part of compelling sequence modeling and transduction models in various tasks, allowing modeling of dependencies without regard to their distance in the input or output sequences [2, 19]. In all but a few cases [27], however, such attention mechanisms are used in conjunction with a recurrent network.

**What this means.** Attention (Chapter 5.8) already lets a decoder reach any source word in one step, distance notwithstanding. But in 2017 it was always bolted onto an RNN.

**Easy to miss.** The exception [27] is Parikh et al.'s decomposable attention model, co-authored by Jakob Uszkoreit, one of this paper's authors. That model used attention without recurrence for sentence-pair classification; this paper extends the idea to generation.

> In this work we propose the Transformer, a model architecture eschewing recurrence and instead relying entirely on an attention mechanism to draw global dependencies between input and output. The Transformer allows for significantly more parallelization and can reach a new state of the art in translation quality after being trained for as little as twelve hours on eight P100 GPUs.

**What this means.** The thesis sentence. "Global dependencies" = any position can read any other in one step (Chapter 5.10: $O(1)$ path length). The twelve hours is the base model's budget from §5.2.

---

## 21.5 §2 Background

> The goal of reducing sequential computation also forms the foundation of the Extended Neural GPU [16], ByteNet [18] and ConvS2S [9], all of which use convolutional neural networks as basic building block, computing hidden representations in parallel for all input and output positions.

**What this means.** Others had already attacked the sequential bottleneck with convolutions, which look at a window of $k$ neighbours and are parallel across positions (Chapter 5.9).

> In these models, the number of operations required to relate signals from two arbitrary input or output positions grows in the distance between positions, linearly for ConvS2S and logarithmically for ByteNet. This makes it more difficult to learn dependencies between distant positions [12].

**What this means.** A convolution only connects words within $k$ of each other per layer. To relate words 100 apart you stack $100/k$ layers (ConvS2S) or $\log_k 100$ with dilated convolutions (ByteNet). The signal, and the gradient, must cross all of them.

**Why it's there.** This sets up Table 1's "maximum path length" column. [12] is Hochreiter et al. on gradient flow in recurrent nets, the vanishing-gradient paper (Chapter 5.5, Problem 2).

> In the Transformer this is reduced to a constant number of operations, albeit at the cost of reduced effective resolution due to averaging attention-weighted positions, an effect we counteract with Multi-Head Attention as described in section 3.2.

**What this means.** Attention connects any two positions in one step. The price: attention's output is a weighted *average* of many positions, and averaging blurs. Multi-head attention is the stated remedy: several averages with different weights, side by side.

**Easy to miss.** This is the paper's only real justification for multi-head attention, and it is stated as a fix for a side effect, not as a feature. Chapter 6.6 gives the intuition and Chapter 8.8 the algebra (each head is a rank-$\le d_k$ reader that writes into the shared output by addition).

> Self-attention, sometimes called intra-attention is an attention mechanism relating different positions of a single sequence in order to compute a representation of the sequence.

**What this means.** The definition of self-attention: queries, keys and values all come from the same sequence (Chapter 6.2, 6.4). The paper did not invent it; the next sentence cites four prior uses [4, 27, 28, 22]. A further paragraph *(paraphrase)* credits end-to-end memory networks [34] with replacing position-by-position recurrence by repeated attention over a memory. Then the line is drawn:

> To the best of our knowledge, however, the Transformer is the first transduction model relying entirely on self-attention to compute representations of its input and output without using sequence-aligned RNNs or convolution.

**Easy to miss.** The novelty claim is precise: first *transduction* model (input sequence to output sequence), *entirely* on self-attention, for *both* input and output. Each qualifier excludes one piece of prior work.

---

## 21.6 §3 Model Architecture, and §3.1 Encoder and Decoder Stacks

> Most competitive neural sequence transduction models have an encoder-decoder structure [5, 2, 35]. Here, the encoder maps an input sequence of symbol representations $(x_1, ..., x_n)$ to a sequence of continuous representations $z = (z_1, ..., z_n)$. Given $z$, the decoder then generates an output sequence $(y_1, ..., y_m)$ of symbols one element at a time.

**What this means.** Same shape as every seq2seq model (Chapter 5.7), with one difference from 2014: the encoder output $z$ is a *sequence* of $n$ vectors, one per source token, not a single bottleneck vector. Chapter 7.5 calls $z$ the "memory".

> At each step the model is auto-regressive [10], consuming the previously generated symbols as additional input when generating the next.

**Tutorial pointer.** Chapter 5.4 derives this from the chain rule of probability. [10] is Graves (2013), the standard citation for auto-regressive generation with neural nets.

> Figure 1: The Transformer - model architecture.

**What this means.** The diagram everyone reproduces: encoder stack on the left, decoder stack on the right with a masked block at the bottom and cross-attention in the middle, then Linear → Softmax. Chapter 7.1 redraws it with the shapes written in; Chapter 7.8 traces a batch through it.

**Easy to miss.** The label "Outputs (shifted right)" on the decoder input is the whole training trick: the decoder is fed the true target shifted one position, so position $i$ sees tokens $<i$ and must predict token $i$ (Chapter 7.6).

> Encoder: The encoder is composed of a stack of $N = 6$ identical layers. Each layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is a simple, position-wise fully connected feed-forward network.

**Easy to miss.** "Identical" means identical in *structure*. Each of the 6 layers has its own weights; §3.3 says so explicitly ("they use different parameters from layer to layer"). Chapter 8.12 counts them: 3,152,384 per encoder layer.

> We employ a residual connection [11] around each of the two sub-layers, followed by layer normalization [1]. That is, the output of each sub-layer is LayerNorm($x$ + Sublayer($x$)), where Sublayer($x$) is the function implemented by the sub-layer itself.

**What this means.** Every sub-layer is wrapped as "add the input back, then normalize". [11] is ResNet, [1] is Ba, Kiros and Hinton's LayerNorm.

**Easy to miss, and important.** The normalization comes **after** the residual addition. This is **post-LN**. Nearly every model since GPT-2 instead uses **pre-LN**, $x + \text{Sublayer}(\text{LayerNorm}(x))$, because post-LN is harder to train deep and depends on the warmup of §5.3. Chapter 7.12 states the difference, Chapter 8.10 explains why the gradient behaves differently, and `TransformerConfig(pre_norm=True)` in `code/transformer.py` gives you the modern version. Dropout is also applied inside this wrapper, but the paper only says so in §5.4.

> To facilitate these residual connections, all sub-layers in the model, as well as the embedding layers, produce outputs of dimension $d_\text{model} = 512$.

**What this means.** $x + \text{Sublayer}(x)$ only type-checks if both sides have the same width. So one width everywhere, including the embeddings. Chapter 7.2 calls this the key design choice that lets layers stack.

> Decoder: The decoder is also composed of a stack of $N = 6$ identical layers. In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, which performs multi-head attention over the output of the encoder stack.

**What this means.** Three sub-layers per decoder layer: masked self-attention, cross-attention to the encoder output, feed-forward. Chapter 7.6. Note "inserts": the cross-attention goes in the *middle*, between self-attention and FFN.

> We also modify the self-attention sub-layer in the decoder stack to prevent positions from attending to subsequent positions. This masking, combined with fact that the output embeddings are offset by one position, ensures that the predictions for position $i$ can depend only on the known outputs at positions less than $i$.

**What this means.** The causal mask (Chapter 6.5) plus the one-position shift (Chapter 7.6) together guarantee no peeking. Either alone is not enough: without the shift, position $i$ would see token $i$ itself; without the mask, it would see token $i+1$.

**Easy to miss.** "combined with fact that" is a typo in the paper (missing "the"); quoted as printed. Chapter 9, Steps 6 and 8 make you build both pieces.

---

## 21.7 §3.2 Attention

> An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. The output is computed as a weighted sum of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key.

**What this means.** The soft dictionary lookup of Chapter 6.1, word for word: compare a query to every key, turn the comparisons into weights, return the weighted blend of values.

**Easy to miss.** "Compatibility function" is deliberately generic. §3.2.1 then picks the dot product, and the surrounding paragraphs defend that choice against the alternative (a small neural network).

> Figure 2: (left) Scaled Dot-Product Attention. (right) Multi-Head Attention consists of several attention layers running in parallel.

**What this means.** Left: the pipeline MatMul ($QK^\top$) → Scale → optional Mask → SoftMax → MatMul (with $V$). Right: $h$ copies of the left diagram fed by $h$ linear projections, then Concat and one more Linear. §3.2.3 points back to this figure for where the mask sits: between the scaling and the softmax.

### §3.2.1 Scaled Dot-Product Attention

> We call our particular attention "Scaled Dot-Product Attention" (Figure 2). The input consists of queries and keys of dimension $d_k$, and values of dimension $d_v$. We compute the dot products of the query with all keys, divide each by $\sqrt{d_k}$, and apply a softmax function to obtain the weights on the values.

**What this means.** Score = dot product (Chapter 2.3), scaled, then softmax (Chapter 2.9). Keys and queries must share a width ($d_k$) because they are dotted together; values can have another width ($d_v$) because they are only averaged.

> In practice, we compute the attention function on a set of queries simultaneously, packed together into a matrix $Q$. The keys and values are also packed together into matrices $K$ and $V$. We compute the matrix of outputs as:
>
> $$\text{Attention}(Q, K, V) = \text{softmax}\!\Big(\frac{QK^T}{\sqrt{d_k}}\Big)V \qquad (1)$$

**What this means.** The one equation to memorize. Chapter 2.13 reads it inside-out with shapes; Chapter 6.3 computes it by hand for three tokens; Chapter 9 Step 1 has you implement and test it; Chapter 8.5 differentiates it.

**Easy to miss.** The softmax is applied **row by row** (each query gets its own distribution over keys). The equation does not say so; you have to know it. Also, the matrix form is what makes attention fast: "packed together" means one matmul instead of $n^2$ dot products in a loop (Chapter 2.6).

> Dot-product attention is identical to our algorithm, except for the scaling factor of $\frac{1}{\sqrt{d_k}}$.

**What this means.** *(paraphrase of the surrounding paragraph)* Two scoring functions were in use: additive attention [2], Bahdanau's tiny network $v^\top\tanh(W_1 s + W_2 h)$, and the dot product (Chapter 5.8 shows both). Same big-O, but the dot product "can be implemented using highly optimized matrix multiplication code", so it is much faster in practice. The paper's only novelty here is the scaling.

> While for small values of $d_k$ the two mechanisms perform similarly, additive attention outperforms dot product attention without scaling for larger values of $d_k$ [3]. We suspect that for large values of $d_k$, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients. To counteract this effect, we scale the dot products by $\frac{1}{\sqrt{d_k}}$.

**What this means.** A dot product of 64-dimensional vectors is a sum of 64 terms and tends to be about $\sqrt{64}=8$ times larger than one term. Large scores make the softmax nearly one-hot, and a one-hot softmax has almost zero slope, so nothing learns. Dividing by $\sqrt{d_k}$ undoes the growth.

**Easy to miss.** Note the hedge: "We suspect". The footnote that follows is a variance argument about *random* vectors, which holds at initialization; the trained model is free to make scores large where it wants sharp attention (Chapter 8.2, Remark). [3] is Britz et al.'s large hyperparameter study, the empirical source of "additive beats unscaled dot-product".

> $^4$ To illustrate why the dot products get large, assume that the components of $q$ and $k$ are independent random variables with mean 0 and variance 1. Then their dot product, $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$, has mean 0 and variance $d_k$.

**Tutorial pointer.** Chapter 8.2 proves it in four lines, Chapter 2.9 gives the softmax-temperature intuition, and `code/01_attention_numpy.py` measures it. `14_paper_checks.py` block 4 draws 200,000 random pairs with `default_rng(0)`:

```
d_k=  4: mean +0.001  var 4.0  var after /sqrt(d_k): 0.999
d_k= 64: mean +0.020  var 63.8  var after /sqrt(d_k): 0.997
d_k=512: mean +0.040  var 510.9  var after /sqrt(d_k): 0.998
```

### §3.2.2 Multi-Head Attention

> Instead of performing a single attention function with $d_\text{model}$-dimensional keys, values and queries, we found it beneficial to linearly project the queries, keys and values $h$ times with different, learned linear projections to $d_k$, $d_k$ and $d_v$ dimensions, respectively.

**What this means.** Run $h=8$ small attentions (each on a 64-wide projection) instead of one 512-wide attention, then *(paraphrase of the next two sentences)* concatenate the 8 outputs and project once more with $W^O$. Chapter 6.6 has the picture; Chapter 9 Step 2 builds it.

> Multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions. With a single attention head, averaging inhibits this.

**What this means.** One softmax gives one opinion about who is relevant. Eight heads can hold eight (one for subject, one for the nearest noun, one for the previous word...). Chapter 6.6's "sat" example.

> $$\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, ..., \text{head}_h)W^O \qquad\text{where } \text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$
>
> Where the projections are parameter matrices $W_i^Q \in \mathbb R^{d_\text{model}\times d_k}$, $W_i^K \in \mathbb R^{d_\text{model}\times d_k}$, $W_i^V \in \mathbb R^{d_\text{model}\times d_v}$ and $W^O \in \mathbb R^{hd_v\times d_\text{model}}$.

**Easy to miss.** (1) This formula is unnumbered. (2) $Q, K, V$ here are the *un-projected* inputs (the $d_\text{model}$-wide token vectors), unlike in Eq. 1 where they are already projected. The letters are overloaded. (3) In code, the 8 matrices $W_i^Q$ are stored as one $512\times512$ matrix and split by reshaping; Chapter 8.8(a) proves this is the same computation, and `test_multihead_equals_separate_heads` checks it.

> In this work we employ $h = 8$ parallel attention layers, or heads. For each of these we use $d_k = d_v = d_\text{model}/h = 64$. Due to the reduced dimension of each head, the total computational cost is similar to that of single-head attention with full dimensionality.

**What this means.** $8\times64=512$, so the projections are the same size whether you call them one head or eight. Chapter 8.8(d) counts the multiply-adds: $4nd^2$ for projections and $n^2d$ for scores, both independent of $h$. The parameter count is also independent of $h$ as long as $h\cdot d_k=d_\text{model}$, which is why Table 3 rows (A) leave the "params" column blank (`14_paper_checks.py` block 1 confirms 63.08M for $h=1,4,16,32$).

### §3.2.3 Applications of Attention in our Model

Three bullets, one per use. First, cross-attention:

> In "encoder-decoder attention" layers, the queries come from the previous decoder layer, and the memory keys and values come from the output of the encoder.

Second *(paraphrase)*: encoder self-attention, where keys, values and queries all come from the previous encoder layer and every position sees every other. Third, decoder self-attention:

> We need to prevent leftward information flow in the decoder to preserve the auto-regressive property. We implement this inside of scaled dot-product attention by masking out (setting to $-\infty$) all values in the input of the softmax which correspond to illegal connections. See Figure 2.

**What this means.** The same function wired three ways; Chapter 6.4 tabulates exactly these three rows. "Leftward information flow" is information moving from a later position to an earlier one, which would let position $i$ read its own answer.

**Easy to miss.** "Memory keys and values": the paper's word for the encoder output is *memory*, and `code/transformer.py` uses the same name. Cross-attention scores are $T\times S$ (target queries against source keys), not square (Chapter 6.4, last paragraph). Masking with $-\infty$ gives weights that are *exactly* zero because $e^{-\infty}=0$ (Chapter 2.9).

---

## 21.8 §3.3 Position-wise Feed-Forward Networks and §3.4 Embeddings and Softmax

> In addition to attention sub-layers, each of the layers in our encoder and decoder contains a fully connected feed-forward network, which is applied to each position separately and identically. This consists of two linear transformations with a ReLU activation in between.
>
> $$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2 \qquad (2)$$

**What this means.** A two-layer MLP (Chapter 3.3–3.4) run on each token's vector on its own, with the same weights for every token. It widens 512 → 2048, applies ReLU, and narrows back. Chapter 7.5 and Chapter 9 Step 3.

**Why it's there.** Attention moves information between tokens but is nearly linear in the values; the FFN is where per-token non-linear computation happens. Chapter 6.7: attention communicates, the FFN computes. Chapter 8.11 reads it as a key–value memory with 2048 slots.

> While the linear transformations are the same across different positions, they use different parameters from layer to layer. Another way of describing this is as two convolutions with kernel size 1.

**Easy to miss.** "Kernel size 1" convolutions see only one position; that is what "position-wise" means. The sentence is for readers coming from ConvS2S. Also note the two uses of "point-wise" (§3) and "position-wise" (§3.3) for the same thing.

> The dimensionality of input and output is $d_\text{model} = 512$, and the inner-layer has dimensionality $d_{ff} = 2048$.

**Easy to miss.** $d_{ff}=4d_\text{model}$ is a convention that stuck for years. The FFN holds two thirds of each encoder layer's parameters (Chapter 7.5; Chapter 8.12: 2,099,712 of 3,152,384).

> Similarly to other sequence transduction models, we use learned embeddings to convert the input tokens and output tokens to vectors of dimension $d_\text{model}$. We also use the usual learned linear transformation and softmax function to convert the decoder output to predicted next-token probabilities.

**Tutorial pointer.** Chapter 3.10a (embedding = lookup table), Chapter 7.3 and 7.7.

> In our model, we share the same weight matrix between the two embedding layers and the pre-softmax linear transformation, similar to [30]. In the embedding layers, we multiply those weights by $\sqrt{d_\text{model}}$.

**What this means.** One $37000\times512$ matrix does three jobs: source embedding, target embedding, and output projection (score each vocabulary word by its dot product with the final decoder vector). [30] is Press and Wolf's weight-tying paper. Chapter 7.3 explains why the three-way sharing is possible only because the EN–DE vocabulary is shared between languages, and why it saves about 38M parameters.

**Easy to miss.** The $\sqrt{d_\text{model}}=22.6$ multiplier is easy to skip and matters: embedding weights are initialized small, the positional encodings are in $[-1,1]$, and without the scale the position signal would drown the word identity (Chapter 7.3). The paper gives no reason; Chapter 7.3's explanation is the standard interpretation, not the authors' statement.

---

## 21.9 §3.5 Positional Encoding (and Table 1's placement)

Table 1 is printed on the same page, before §3.5, but belongs to §4; it is discussed in 21.10.

> Since our model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, we must inject some information about the relative or absolute position of the tokens in the sequence.

**What this means.** Attention compares content only; shuffle the tokens and every output just shuffles the same way. Chapter 8.6 proves this permutation equivariance, and `test_self_attention_without_positions_is_permutation_equivariant` checks it. So position must be added by hand.

> To this end, we add "positional encodings" to the input embeddings at the bottoms of the encoder and decoder stacks. The positional encodings have the same dimension $d_\text{model}$ as the embeddings, so that the two can be summed. There are many choices of positional encodings, learned and fixed [9].

**Easy to miss.** *Added*, not concatenated, and only at the bottom of each stack. Later layers see position only through what attention has mixed in. [9] (ConvS2S) used learned position vectors; this paper tries both (row (E)).

> In this work, we use sine and cosine functions of different frequencies:
>
> $$PE_{(pos,2i)} = \sin(pos/10000^{2i/d_\text{model}}) \qquad PE_{(pos,2i+1)} = \cos(pos/10000^{2i/d_\text{model}})$$
>
> where $pos$ is the position and $i$ is the dimension. That is, each dimension of the positional encoding corresponds to a sinusoid. The wavelengths form a geometric progression from $2\pi$ to $10000 \cdot 2\pi$.

**What this means.** Dimensions come in 256 (sine, cosine) pairs. Pair $i$ is a wave whose wavelength grows geometrically with $i$: fast hands and slow hands of a clock (Chapter 7.4). Chapter 9 Step 7 implements it.

**Easy to miss.** "$i$ is the dimension" is loose: $i$ indexes the *pair*, $0\le i<d_\text{model}/2$; the dimension index is $2i$ or $2i+1$. And the range "$2\pi$ to $10000\cdot2\pi$" is an open interval at the top. `14_paper_checks.py` block 6 (excerpt):

```
pair i=  0: wavelength          6.3 positions
pair i=255: wavelength     60,611.5 positions
upper limit 10000*2*pi = 62,831.9 (never reached: 2i/d_model < 1)
```

> We chose this function because we hypothesized it would allow the model to easily learn to attend by relative positions, since for any fixed offset $k$, $PE_{pos+k}$ can be represented as a linear function of $PE_{pos}$.

**What this means.** Moving $k$ positions forward rotates each (sin, cos) pair by a fixed angle that does not depend on $pos$. A linear layer can therefore implement "look 3 words back" the same way everywhere. Chapter 8.7 proves it with the angle-addition formulas and `test_positional_encoding_values_and_shift_property` checks it to $10^{-5}$.

**Easy to miss.** Here $k$ is an *offset*; in Table 1 and §4, $k$ is a convolution *kernel width*. Note also "hypothesized": a design rationale, not a measured effect. The idea that scores should depend only on relative offset was later built directly into the attention dot product by RoPE (Chapter 12.6).

> We also experimented with using learned positional embeddings [9] instead, and found that the two versions produced nearly identical results (see Table 3 row (E)). We chose the sinusoidal version because it may allow the model to extrapolate to sequence lengths longer than the ones encountered during training.

**What this means.** Row (E): learned positions give 25.7 BLEU and perplexity 4.92, versus 25.8 and 4.92 for sinusoids. Identical perplexity, 0.1 BLEU apart. The tie-breaker is a hope ("may allow") about longer sequences at test time, which the paper does not test. Chapter 7.4 covers the comparison; Chapter 12.1 and 12.6 note that length extrapolation became its own research line (RoPE, ALiBi and RoPE-scaling variants).

---

## 21.10 §4 Why Self-Attention, and Table 1

> Motivating our use of self-attention we consider three desiderata.

**What this means.** The comparison *(paraphrase of the opening sentence)* is per *layer*, for any layer that maps a sequence of $n$ vectors in $\mathbb R^d$ to another sequence of $n$ vectors. Three criteria follow.

> One is the total computational complexity per layer. Another is the amount of computation that can be parallelized, as measured by the minimum number of sequential operations required.
>
> The third is the path length between long-range dependencies in the network. *(paraphrase of the rest of the paragraph: learning long-range dependencies is hard; what matters is how far forward and backward signals must travel between two positions; shorter paths make it easier [12]; so the authors compare the maximum path length between any two positions.)*

**Easy to miss.** "Sequential operations" is **not** wall-clock time. It counts the longest chain of steps that cannot be overlapped, assuming unlimited parallel hardware. $O(1)$ sequential operations means "everything can happen at once *if* you have the hardware"; the actual time still depends on the total work ($n^2 d$) and on the GPU. This is why the paper also reports total complexity, and why §6.1 and Table 2 then measure real training cost in FLOPs.

> Table 1: Maximum path lengths, per-layer complexity and minimum number of sequential operations for different layer types. $n$ is the sequence length, $d$ is the representation dimension, $k$ is the kernel size of convolutions and $r$ the size of the neighborhood in restricted self-attention.

| Layer Type | Complexity per Layer | Sequential Operations | Maximum Path Length |
|---|---|---|---|
| Self-Attention | $O(n^2\cdot d)$ | $O(1)$ | $O(1)$ |
| Recurrent | $O(n\cdot d^2)$ | $O(n)$ | $O(n)$ |
| Convolutional | $O(k\cdot n\cdot d^2)$ | $O(1)$ | $O(\log_k(n))$ |
| Self-Attention (restricted) | $O(r\cdot n\cdot d)$ | $O(1)$ | $O(n/r)$ |

**What this means.** Chapter 5.10 reads this table row by row, and Chapter 8.13 derives the self-attention row by counting multiply-adds.

**Easy to miss.** (1) The self-attention row counts only the attention part. The $Q,K,V,O$ projections and the FFN cost $O(n\cdot d^2)$ as well, exactly $12nd^2$ per layer (Chapter 8.13), which for short sentences dwarfs the $2n^2d$ of attention. (2) The convolutional row's $O(\log_k n)$ path assumes *dilated* convolutions; contiguous kernels give $O(n/k)$, as the text says below. (3) The restricted row is a proposal, not something they ran.

> As noted in Table 1, a self-attention layer connects all positions with a constant number of sequentially executed operations, whereas a recurrent layer requires $O(n)$ sequential operations. In terms of computational complexity, self-attention layers are faster than recurrent layers when the sequence length $n$ is smaller than the representation dimensionality $d$, which is most often the case with sentence representations used by state-of-the-art models in machine translations, such as word-piece [38] and byte-pair [31] representations.

**What this means.** $n^2d<nd^2$ exactly when $n<d$. For a 30-token sentence and $d=512$, attention's quadratic term is a small fraction of an RNN's cost. `14_paper_checks.py` block 7 (excerpt):

```
n=   30, d=512: n^2*d =       460,800   n*d^2 =     7,864,320   ratio attn/rnn = 0.06
n=  512, d=512: n^2*d =   134,217,728   n*d^2 =   134,217,728   ratio attn/rnn = 1.00
n= 3072, d=512: n^2*d = 4,831,838,208   n*d^2 =   805,306,368   ratio attn/rnn = 6.00
```

**Easy to miss.** The argument is explicitly conditional on **short sequences**. Modern context windows of $10^5$–$10^6$ tokens violate $n<d$ by orders of magnitude, which is why the $O(n^2)$ cost became the central engineering problem of the 2020s (Chapter 8.13, last paragraph; Chapter 12.8–12.9).

> To improve computational performance for tasks involving very long sequences, self-attention could be restricted to considering only a neighborhood of size $r$ in the input sequence centered around the respective output position. This would increase the maximum path length to $O(n/r)$. We plan to investigate this approach further in future work.

**What this means.** Let each token attend only to a window of $r$ neighbours. This is the last row of Table 1. It became **sliding-window (local) attention**, used in Longformer, BigBird and Mistral (Chapter 12.9). The paper proposed it in 2017 and did not run it.

*(paraphrase of the convolution paragraph)* A convolution of width $k<n$ needs a stack of $O(n/k)$ layers (or $O(\log_k n)$ dilated ones [18]) to connect all positions, and costs $k$ times more than a recurrent layer; separable convolutions [6] bring that down to $O(k\cdot n\cdot d + n\cdot d^2)$. Then:

> Even with $k = n$, however, the complexity of a separable convolution is equal to the combination of a self-attention layer and a point-wise feed-forward layer, the approach we take in our model.

**What this means.** Set $k=n$ so one separable convolution sees the whole sentence: $O(n^2d + nd^2)$, exactly attention plus FFN. So the Transformer layer costs no more than the cheapest convolution with the same reach, and gets $O(1)$ paths for any $n$.

**Easy to miss.** This is the paper's only acknowledgement that the FFN's $nd^2$ belongs in the per-layer cost.

> As side benefit, self-attention could yield more interpretable models. We inspect attention distributions from our models and present and discuss examples in the appendix. Not only do individual attention heads clearly learn to perform different tasks, many appear to exhibit behavior related to the syntactic and semantic structure of the sentences.

**Easy to miss.** Hedged twice ("could", "appear to"). The appendix (21.14) shows pictures, not measurements. Whether attention weights are faithful explanations became a debated question later; this paper only claims they look structured.

---

## 21.11 §5 Training

> This section describes the training regime for our models.

Chapter 7.10 is a one-screen summary of all of §5; Chapter 10 has the math. Chapter 9 Step 10 is a scaled-down version you run yourself.

### §5.1 Training Data and Batching

> We trained on the standard WMT 2014 English-German dataset consisting of about 4.5 million sentence pairs. Sentences were encoded using byte-pair encoding [3], which has a shared source-target vocabulary of about 37000 tokens. For English-French, we used the significantly larger WMT 2014 English-French dataset consisting of 36M sentences and split tokens into a 32000 word-piece vocabulary [38].

**What this means.** Two benchmarks, two tokenizers (Chapter 5.2): BPE with one vocabulary for both languages on EN–DE; Google's word-pieces on EN–FR. "About 37000" is why `code/transformer.py` uses `src_vocab = 37000` and why the parameter count cannot be matched exactly (21.12).

**Easy to miss.** BPE is cited to [3] (Britz et al.'s hyperparameter study), not to the BPE paper itself, Sennrich et al. [31], which §4 does cite for "byte-pair representations". It reads like a slip, but [3] is where the *data* comes from: [Britz et al.](https://arxiv.org/abs/1703.03906) tokenized WMT English–German with Moses and learned shared BPE "using 32,000 merge operations for a final vocabulary size of approximately 37k", the same 37,000 as here.

> Sentence pairs were batched together by approximate sequence length. Each training batch contained a set of sentence pairs containing approximately 25000 source tokens and 25000 target tokens.

**What this means.** Batches are measured in tokens, not sentences, and sentences of similar length are grouped to waste little compute on padding. Chapter 10.7 explains both choices and how to emulate a 25,000-token batch on one GPU with gradient accumulation.

### §5.2 Hardware and Schedule

> We trained our models on one machine with 8 NVIDIA P100 GPUs. For our base models using the hyperparameters described throughout the paper, each training step took about 0.4 seconds. We trained the base models for a total of 100,000 steps or 12 hours. For our big models,(described on the bottom line of table 3), step time was 1.0 seconds. The big models were trained for 300,000 steps (3.5 days).

**What this means.** These four numbers (steps, seconds per step, for base and big) are the inputs to the FLOP estimate in Table 2. `14_paper_checks.py` block 2 checks they are self-consistent:

```
base: 100,000 steps x 0.4 s = 40,000 s = 11.1 h   (paper: 12 hours)
big : 300,000 steps x 1.0 s = 300,000 s = 3.47 days (paper: 3.5 days)
```

Both round as stated ("about 0.4 seconds"). The base model sees $100{,}000\times25{,}000=2.5\times10^9$ target tokens in total.

### §5.3 Optimizer

> We used the Adam optimizer [20] with $\beta_1 = 0.9$, $\beta_2 = 0.98$ and $\epsilon = 10^{-9}$.

**Tutorial pointer.** Chapter 10.4 gives Adam's four update lines and explains the unusual $\beta_2=0.98$ (versus the default 0.999): the second-moment estimate adapts over roughly 50 steps instead of 1000.

> We varied the learning rate over the course of training, according to the formula:
>
> $$lrate = d_\text{model}^{-0.5}\cdot\min(step\_num^{-0.5},\ step\_num\cdot warmup\_steps^{-1.5}) \qquad (3)$$
>
> This corresponds to increasing the learning rate linearly for the first $warmup\_steps$ training steps, and decreasing it thereafter proportionally to the inverse square root of the step number. We used $warmup\_steps = 4000$.

**What this means.** A ramp up, then a slow decay, with the peak at step 4000. Chapter 10.5 tabulates it and plots it. `14_paper_checks.py` block 5, using `noam_lr` from `code/transformer.py` (excerpt):

```
step       1: 1.75e-07
step    4000: 6.99e-04
step  100000: 1.40e-04
step  300000: 8.07e-05
peak = (512*4000)^-0.5 = 6.99e-04
big model peak = (1024*4000)^-0.5 = 4.94e-04
```

**Easy to miss.** (1) The $d_\text{model}^{-0.5}$ factor gives the big model a smaller learning rate automatically; there is no separate "base learning rate" at all. (2) Warmup is not optional for this architecture: with post-LN, gradients near the output are large at initialization and a full-size first step can wreck training (Chapter 8.10; Chapter 10.5, "Why warm up?"). The schedule is often called the "Noam schedule": the authors' code names the scheme [`noam`](https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/models/transformer.py), presumably after co-author Noam Shazeer (the paper does not credit the schedule to anyone).

### §5.4 Regularization

> We employ three types of regularization during training:

**Easy to miss, a famous quirk.** Three are announced; **two** headings follow (Residual Dropout, Label Smoothing). The third is never named in §5.4. Reading on, §6.3 mentions "the dropout, both attention and residual (section 5.4)", so the authors apparently count **attention dropout** (dropout on the softmax weights) as a kind of regularization described here, although §5.4 never says where it is applied. The authors' tensor2tensor code has a setting for it, though whether it was nonzero in the paper's runs is **(unverified)**: in the public code, the [`transformer_base_v1`](https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/models/transformer.py) hyperparameters set attention and ReLU dropout to 0.0 and the later `transformer_base_v2` set raises both to 0.1, and the paper does not say which set its runs used; `code/transformer.py` applies it (`scaled_dot_product_attention(..., dropout=...)`), and most reimplementations also apply dropout inside the FFN after the ReLU, which the paper never mentions at all. Chapter 10.6.

> Residual Dropout We apply dropout [33] to the output of each sub-layer, before it is added to the sub-layer input and normalized. In addition, we apply dropout to the sums of the embeddings and the positional encodings in both the encoder and decoder stacks. For the base model, we use a rate of $P_\text{drop} = 0.1$.

**What this means.** The full sub-layer wrapper is therefore $\text{LayerNorm}(x + \text{Dropout}(\text{Sublayer}(x)))$, as drawn in Chapter 7.5 and built in Chapter 9 Step 4, plus one dropout right after embedding + position (Chapter 7.4, last line).

> Label Smoothing During training, we employed label smoothing of value $\epsilon_{ls} = 0.1$ [36]. This hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score.

**What this means.** The target distribution puts 0.9 on the correct token and spreads 0.1 over the other 36,999. Chapter 10.3 has a worked example with $V=4$. [36] is the Inception-v3 paper, where label smoothing was introduced for image classification.

**Easy to miss.** "Hurts perplexity" is visible in Table 3 row (D): perplexity 4.92 with smoothing versus 4.67 without, while BLEU goes the other way (25.8 vs 25.3). The smoothed objective also has a floor: with $V=37000$ and $\epsilon=0.1$ the entropy of the smoothed target is 1.377 nats, so the smoothed training loss cannot fall below that (`14_paper_checks.py` block 9; the same effect at $V=4$ is in Chapter 10.3).

---

## 21.12 §6 Results

### Table 2 and §6.1 Machine Translation

> Table 2: The Transformer achieves better BLEU scores than previous state-of-the-art models on the English-to-German and English-to-French newstest2014 tests at a fraction of the training cost.

**What this means.** The table lists eight prior systems and the two Transformers, with BLEU on both language pairs and an estimated training cost in FLOPs. Chapter 7.11 reproduces the important rows. The Transformer rows: base 27.3 / 38.1 at $3.3\cdot10^{18}$ FLOPs, big 28.4 / 41.8 at $2.3\cdot10^{19}$.

**Easy to miss.** The Transformer's FLOP column is one centred number per row: the *same* cost for EN–DE and EN–FR, because cost = time × GPUs × TFLOPS (below) and both runs took the same time. Also, the base model's EN–FR 38.1 is *below* every prior EN–FR system in Table 2 (the lowest is Deep-Att + PosUnk at 39.2; GNMT 39.92, ConvS2S 40.46); only EN–DE is a clean sweep for the base model.

> On the WMT 2014 English-to-German translation task, the big transformer model (Transformer (big) in Table 2) outperforms the best previously reported models (including ensembles) by more than 2.0 BLEU, establishing a new state-of-the-art BLEU score of 28.4. The configuration of this model is listed in the bottom line of Table 3. Training took 3.5 days on 8 P100 GPUs. Even our base model surpasses all previously published models and ensembles, at a fraction of the training cost of any of the competitive models.

**What this means.** As in the abstract, with the margin now written "more than 2.0": $28.4-26.36=2.04$. The base model's EN–DE 27.3 beats the best ensemble (26.36) by 0.94. "A fraction of the training cost": base $3.3\cdot10^{18}$ is 0.34 of ConvS2S, 0.14 of GNMT, 0.04 of the ConvS2S ensemble (`14_paper_checks.py` block 2).

> On the WMT 2014 English-to-French translation task, our big model achieves a BLEU score of 41.0, outperforming all of the previously published single models, at less than 1/4 the training cost of the previous state-of-the-art model. The Transformer (big) model trained for English-to-French used dropout rate $P_\text{drop} = 0.1$, instead of 0.3.

**The known inconsistency.** This sentence says **41.0**; the abstract and Table 2 say **41.8**. This survives in arXiv v7 (2023). The usual reading is that 41.8 is the final number (it is the one in the table and the one universally cited) and 41.0 is a leftover from an earlier draft. The version history supports it: [v4](https://arxiv.org/abs/1706.03762v4) (30 June 2017) has 41.0 in the abstract, in Table 2 and in this sentence; [v5](https://arxiv.org/abs/1706.03762v5) (6 December 2017) changed the abstract and the table to 41.8 and left this sentence as it was. Both versions are consistent with "outperforming all of the previously published single models" (best prior single model: MoE at 40.56; `14_paper_checks.py` block 3: $41.8-40.56=1.24$, $41.0-40.56=0.44$), but only 41.8 also beats the best ensemble (41.29). Chapter 7.11 flags the same discrepancy.

**Also here.** "Less than 1/4": $2.3\cdot10^{19}/1.0\cdot10^{20}=0.23$ against the cheapest prior EN–FR system, 0.15–0.19 against the others. And the big model used **dropout 0.1 on EN–FR**, not the 0.3 of Table 3's big row; Chapter 7.2 lists both. More data, less regularization.

> For the base models, we used a single model obtained by averaging the last 5 checkpoints, which were written at 10-minute intervals. For the big models, we averaged the last 20 checkpoints. We used beam search with a beam size of 4 and length penalty $\alpha = 0.6$ [38].

**What this means.** Inference-time choices, all in Chapter 10.6 and 10.8: checkpoint averaging (the last 50 minutes of training for base, 7,500 steps; the last 200 minutes for big, 12,000 steps, if the big checkpoints were also 10 minutes apart, which the paper states only for the base models; `14_paper_checks.py` block 10, which counts one 10-minute interval per checkpoint: the five base checkpoints themselves are 40 minutes apart from first to last), 4-beam search, and GNMT's length penalty $lp(Y)=((5+|Y|)/6)^\alpha$, which at $\alpha=0.6$ is 1.36, 1.73, 2.35 for lengths 5, 10, 20 (block 8). `beam_search` in `code/transformer.py` implements this penalty. The paragraph also caps output length at input length + 50.

**Easy to miss.** Table 2's numbers use *averaged* checkpoints and the test set (newstest2014); Table 3's use neither (dev set newstest2013, "no checkpoint averaging"). Those simultaneous changes prevent attributing the 27.3 versus 25.8 difference to averaging or decoding alone.

> We estimate the number of floating point operations used to train a model by multiplying the training time, the number of GPUs used, and an estimate of the sustained single-precision floating-point capacity of each GPU.
>
> $^5$ We used values of 2.8, 3.7, 6.0 and 9.5 TFLOPS for K80, K40, M40 and P100, respectively.

**What this means.** The FLOP column is not measured; it is *time × GPUs × assumed throughput*, assuming full utilization, applied to the baselines too using their reported hardware. Chapter 8.14 redoes the arithmetic and compares with the modern $6ND$ rule. `14_paper_checks.py` block 2:

```
base: 12 h  x 3600 s x 8 GPUs x 9.5e12 = 3.28e+18
big : 3.5 d x 86400 s x 8 GPUs x 9.5e12 = 2.30e+19
```

Both match Table 2 after rounding.

### §6.2 Model Variations and Table 3

> Table 3: Variations on the Transformer architecture. Unlisted values are identical to those of the base model. All metrics are on the English-to-German translation development set, newstest2013. Listed perplexities are per-wordpiece, according to our byte-pair encoding, and should not be compared to per-word perplexities.

**What this means.** The ablation table, run with beam search but "no checkpoint averaging" (§6.2). Chapter 7.2 reads the base and big rows as the model's hyperparameters; Chapter 7.11 reads the lettered rows as lessons. Each row changes one or two things from base (6 layers, $d_\text{model}=512$, $d_{ff}=2048$, $h=8$, $d_k=d_v=64$, $P_\text{drop}=0.1$, $\epsilon_{ls}=0.1$, 100K steps, PPL 4.92, BLEU 25.8, 65M params).

**Easy to miss.**
- "Unlisted values are identical to those of the base model" applies to the big row too: it lists $h=16$ but not $d_k$, and $1024/16=64$, so the per-head width is unchanged.
- The perplexity warning: perplexity is per token, so it depends on the tokenizer; a model scored per wordpiece and one scored per word are not comparable, and 4.92 cannot be set against older per-word numbers (Chapter 10.9).
- Row (D) is two separate sub-experiments printed in one block: $P_\text{drop}\in\{0.0, 0.2\}$ (PPL 5.77 / 4.95, BLEU 24.6 / 25.5) and $\epsilon_{ls}\in\{0.0, 0.2\}$ (PPL 4.67 / 5.47, BLEU 25.3 / 25.7).
- Row (E) is a text row, "positional embedding instead of sinusoids": PPL 4.92, BLEU 25.7.

> In Table 3 rows (A), we vary the number of attention heads and the attention key and value dimensions, keeping the amount of computation constant, as described in Section 3.2.2. While single-head attention is 0.9 BLEU worse than the best setting, quality also drops off with too many heads.

**What this means.** $h\cdot d_k=512$ in every (A) row: $(1,512), (4,128), (16,32), (32,16)$ around the base $(8,64)$. BLEU 24.9, 25.5, 25.8, 25.4 around 25.8. One head loses 0.9; 32 heads of width 16 lose 0.4. Chapter 6.6.

> In Table 3 rows (B), we observe that reducing the attention key size $d_k$ hurts model quality. This suggests that determining compatibility is not easy and that a more sophisticated compatibility function than dot product may be beneficial.

**What this means.** Rows (B) shrink only $d_k$ (to 16 and 32) while keeping $h=8$ and $d_v=64$: BLEU 25.1 and 25.4. Chapter 8.8(c) gives the algebraic reason: a head's score is a bilinear form of rank at most $d_k$, so a smaller $d_k$ can only compare tokens along fewer directions.

**Easy to miss.** The "params" column for (B) reads 58 and 60 (versus 65), which confirms that only $W^Q$ and $W^K$ shrank: `14_paper_checks.py` block 1 gets 56.0 and 58.4 with $d_v$ fixed at 64, the same ~2M below the paper as the base row (see the 65M discussion below).

> We further observe in rows (C) and (D) that, as expected, bigger models are better, and dropout is very helpful in avoiding over-fitting. In row (E) we replace our sinusoidal positional encoding with learned positional embeddings [9], and observe nearly identical results to the base model.

**What this means.** (C): fewer layers hurt (N=2: 23.7). More layers lower perplexity but not BLEU (N=8: PPL 4.88 vs 4.92, BLEU 25.5 vs 25.8). Wider helps ($d_\text{model}=1024$: 26.0; $d_{ff}=4096$: 26.2). (D): no dropout costs 1.2 BLEU; no label smoothing costs 0.5. Chapter 7.11 notes that "bigger models are better" is the first glimpse of the scaling laws in Chapter 12.11.

**The "65M" quirk.** Table 3 says 65M parameters. Counting the architecture exactly as described, with a 37,000-token tied vocabulary, gives **63,082,496** (Chapter 8.12; `test_parameter_counts`). The 1.9M gap is usually attributed to the vocabulary being "about 37000". `14_paper_checks.py` block 1 recomputes every Table 3 row that lists a count:

```
row                      paper      ours  paper-ours
base                        65      63.1         1.9
(B) d_k=16 (d_v=64)         58      56.0         2.0
(B) d_k=32 (d_v=64)         60      58.4         1.6
(C) N=2                     36      33.7         2.3
(C) N=4                     50      48.4         1.6
(C) N=8                     80      77.8         2.2
(C) d_model=256             28      26.8         1.2
(C) d_model=1024           168     163.9         4.1
(C) d_ff=1024               53      50.5         2.5
(C) d_ff=4096               90      88.3         1.7
big                        213     214.2        -1.2
```

The gap is ~2M for every $d_\text{model}=512$ row, halves at $d_\text{model}=256$ and doubles at $d_\text{model}=1024$: what an extra $\approx4{,}000\times d_\text{model}$ embedding parameters would do, consistent with a vocabulary contribution. The big row is the exception: our count is 1.2M *above* the paper's 213M, which the vocabulary story cannot explain (the 🔬 Do audit below makes this concrete). We do not know why **(unverified: no original configuration or parameter inventory is available to check)**. Treat "65M" and "213M" as round numbers.

**Where this leaves the 🧠 question.** The question was what makes a claim reproducible when the paper leaves details out. This table is the evidence for one such claim. The paper's rounded counts can be recomputed from its architecture to within 1.6M–2.5M for every row at width 512, which supports the architecture description. The *cause* of the residual is not identified, because one free variable (vocabulary size) moves base and big in the same direction while their gaps have opposite signs. It rules out "a larger vocabulary explains both"; it does not rule out an undocumented implementation detail. That is what a discrepancy ledger records.

### §6.3 English Constituency Parsing and Table 4

> To evaluate if the Transformer can generalize to other tasks we performed experiments on English constituency parsing. This task presents specific challenges: the output is subject to strong structural constraints and is significantly longer than the input. Furthermore, RNN sequence-to-sequence models have not been able to attain state-of-the-art results in small-data regimes [37].

**What this means.** Parsing as translation: input a sentence, output its bracketed parse tree as a token sequence, following "Grammar as a Foreign Language" [37] (Vinyals, Kaiser et al.). The output must be well-formed brackets and is much longer than the input, and [37] had needed lots of data to work.

> We trained a 4-layer transformer with $d_\text{model} = 1024$ on the Wall Street Journal (WSJ) portion of the Penn Treebank [25], about 40K training sentences.

**What this means.** A different shape of model (4 layers, width 1024) and *(paraphrase)* two data regimes: the 40K parsed WSJ sentences with a 16K vocabulary, or a semi-supervised set of about 17M automatically parsed sentences [37] with a 32K vocabulary.

> We performed only a small number of experiments to select the dropout, both attention and residual (section 5.4), learning rates and beam size on the Section 22 development set, all other parameters remained unchanged from the English-to-German base translation model.

**Easy to miss.** This is the sentence that names **attention dropout** and points to §5.4 for it, where it is not described (21.11). The next sentences set inference very differently from translation: output length cap "input length + 300" (trees are long), "a beam size of 21 and $\alpha = 0.3$", a weaker length penalty ($lp$ at length 50 is 1.94 instead of 3.78; `14_paper_checks.py` block 8).

> Table 4: The Transformer generalizes well to English constituency parsing (Results are on Section 23 of WSJ)

*(paraphrase of the table)* F1 on WSJ Section 23. WSJ-only, discriminative: four prior parsers from 88.3 to Dyer's 91.7; **Transformer (4 layers) 91.3**. Semi-supervised: four prior parsers from 91.3 to 92.1; **Transformer (4 layers) 92.7**. Two rows outside those categories: Luong et al. multi-task 93.0, Dyer et al. generative 93.3.

> Our results in Table 4 show that despite the lack of task-specific tuning our model performs surprisingly well, yielding better results than all previously reported models with the exception of the Recurrent Neural Network Grammar [8].

**Easy to miss.** Read Table 4 yourself. WSJ-only: the Transformer (91.3) trails Dyer's RNN Grammar (91.7), as the text says. Semi-supervised: it is the best (92.7). But Luong et al.'s multi-task 93.0 is also above 92.7, and the sentence names only RNNG as the exception; the claim holds per training regime, not literally across the whole table. Chapter 7.11 reports the same two Transformer scores.

> In contrast to RNN sequence-to-sequence models [37], the Transformer outperforms the BerkeleyParser [29] even when training only on the WSJ training set of 40K sentences.

**What this means.** 91.3 vs 90.4 with small data, where the RNN seq2seq of [37] had managed only 88.3. This is the "limited training data" claim from the abstract.

---

## 21.13 §7 Conclusion

> In this work, we presented the Transformer, the first sequence transduction model based entirely on attention, replacing the recurrent layers most commonly used in encoder-decoder architectures with multi-headed self-attention.

**What this means.** The novelty claim from §2, restated in one sentence.

> On both WMT 2014 English-to-German and WMT 2014 English-to-French translation tasks, we achieve a new state of the art. In the former task our best model outperforms even all previously reported ensembles.

**Easy to miss.** Again the careful split: state of the art on both; ensembles beaten only on EN–DE ("the former task").

> We are excited about the future of attention-based models and plan to apply them to other tasks. We plan to extend the Transformer to problems involving input and output modalities other than text and to investigate local, restricted attention mechanisms to efficiently handle large inputs and outputs such as images, audio and video. Making generation less sequential is another research goals of ours.

**What this means.** Three predictions: other modalities (Chapter 12.13: ViT, Whisper, AlphaFold), local attention (Chapter 12.9: sliding windows), and non-sequential generation. ("research goals" is as printed.) 21.17 scores them.

> The code we used to train and evaluate our models is available at https://github.com/tensorflow/tensor2tensor.

**Why it matters.** This code is where the undocumented details live (attention dropout, FFN dropout, the exact vocabulary), which is why Chapter 10.6 and `code/transformer.py` refer to it rather than to the paper's text. For the 🧠 question this sentence matters most: when the paper's text underdetermines a number, such as the 65M count, the released code and its configuration are the evidence that could settle it. Until someone inspects them, the honest status of the 65M residual is *unresolved*, which is how the 🔬 Do block records it.

---

## 21.14 Appendix: Attention Visualizations (Figures 3–5)

The three appendix pages contain no new method, only pictures of attention weights from the trained EN–DE model's encoder, labelled "Input-Input Layer5" (encoder self-attention, layer 5 of 6). The `pdftotext` extraction scatters the words of the two example sentences across the page and shuffles the caption lines; the captions below are reassembled.

> Figure 3: An example of the attention mechanism following long-distance dependencies in the encoder self-attention in layer 5 of 6. Many of the attention heads attend to a distant dependency of the verb 'making', completing the phrase 'making...more difficult'. Attentions here shown only for the word 'making'. Different colors represent different heads. Best viewed in color.

**What this means.** The sentence is "It is in this spirit that a majority of American governments have passed new laws since 2009 making the registration or voting process more difficult ." (followed by `<EOS>` and padding). For the query token *making*, several heads put weight on *more difficult*, six and seven tokens away. This is the §4 claim that path length is $O(1)$, made visible: one attention step bridges the gap.

> Figure 4: Two attention heads, also in layer 5 of 6, apparently involved in anaphora resolution. Top: Full attentions for head 5. Bottom: Isolated attentions from just the word 'its' for attention heads 5 and 6. Note that the attentions are very sharp for this word.

**What this means.** Sentence: "The Law will never be perfect , but its application should be just - this is what we are missing , in my opinion ." *Anaphora resolution* is working out what a pronoun refers to; here *its* should point to *Law*. Heads 5 and 6 send most of *its*'s attention to *Law* (and *application*). Chapter 5.1 opened with exactly this problem ("it" = the animal or the street), and Chapter 6.6 mentioned this figure.

> Figure 5: Many of the attention heads exhibit behaviour that seems related to the structure of the sentence. We give two such examples above, from two different heads from the encoder self-attention at layer 5 of 6. The heads clearly learned to perform different tasks.

**Easy to miss.** The language stays hedged ("apparently", "seems related to") until the last sentence, which is firm: the heads are *different*. That is the one thing the pictures establish, and it is the empirical counterpart of the multi-head rationale in §2 and §3.2.2. The `<pad>` tokens in the pictures are a reminder that the padding mask (Chapter 6.5) has removed them as keys.

**Try it.** Chapter 9 Step 12 prints attention weights from the model you built; `code/02_train_reverse_task.py` prints the reversal model's cross-attention, a clean anti-diagonal (Chapter 10.10).

---

## 21.15 The cited works that matter

The paper has 40 references. These are the ones you need to understand the text, and what the paper takes from each.

| Ref | Work | What the paper takes from it (where) | Tutorial |
|---|---|---|---|
| [1] | Ba, Kiros, Hinton 2016, Layer Normalization | the Norm in "Add & Norm" (§3.1) | 3.10c, 8.10 |
| [2] | Bahdanau, Cho, Bengio 2014 | attention for translation; "additive attention" (§1, §3.2.1) | 5.8 |
| [3] | Britz et al. 2017, Massive exploration of NMT architectures | unscaled dot-product loses to additive for large $d_k$ (§3.2.1); cited for BPE (§5.1), because its data preparation gives the shared 37k vocabulary | 8.2 |
| [5], [35] | Cho et al. 2014; Sutskever, Vinyals, Le 2014 | the encoder–decoder framing (§1, §3) | 5.7 |
| [6] | Chollet 2016, Xception | separable convolutions in the §4 cost comparison | |
| [7], [13] | Chung et al. 2014 (GRU); Hochreiter & Schmidhuber 1997 (LSTM) | the recurrent baselines being replaced (§1) | 5.6 |
| [8] | Dyer et al. 2016, RNN Grammars | the one parser the Transformer does not beat (§6.3) | |
| [9] | Gehring et al. 2017, ConvS2S | convolutional rival; learned positional embeddings, row (E); Table 2 baseline | 5.9 |
| [10] | Graves 2013 | the term "auto-regressive" (§3) | 5.4 |
| [11] | He et al. 2016, ResNet | residual connections (§3.1) | 3.10b |
| [12] | Hochreiter et al. 2001, gradient flow in recurrent nets | why long paths make long-range dependencies hard (§2, §4) | 5.5 |
| [16], [17], [18] | Neural GPU papers; Kalchbrenner et al. 2017, ByteNet | earlier parallel sequence models; dilated convolutions with $O(\log_k n)$ paths (§2, §4) | 5.9 |
| [20] | Kingma & Ba 2015, Adam | the optimizer (§5.3) | 10.4 |
| [27] | Parikh et al. 2016, Decomposable attention | the rare prior case of attention without an RNN (§1, §2) | |
| [30] | Press & Wolf 2016 | tying the embedding and output matrices (§3.4) | 7.3 |
| [31] | Sennrich et al. 2015, BPE | subword vocabularies (§4) | 5.2 |
| [32] | Shazeer et al. 2017, Sparsely-gated MoE | "conditional computation" (§1); Table 2 baseline | 12.10 |
| [33] | Srivastava et al. 2014, Dropout | regularization (§5.4) | 3.9, 10.6 |
| [34] | Sukhbaatar et al. 2015, End-to-end memory networks | a related design, distinguished from the Transformer (§2) | |
| [36] | Szegedy et al. 2015, Inception-v3 | label smoothing (§5.4) | 10.3 |
| [37] | Vinyals, Kaiser et al. 2015, Grammar as a foreign language | parsing as sequence transduction; the semi-supervised data (§6.3) | |
| [38] | Wu et al. 2016, GNMT | word-pieces; beam search, length penalty $\alpha$, early termination (§5.1, §6.1); Table 2's LSTM baseline | 10.8 |
| [39] | Zhou et al. 2016, Deep-Att | a Table 2 EN–FR baseline (39.2 BLEU; the cheapest prior EN–FR system, $1.0\cdot10^{20}$ FLOPs); the strongest prior single model is MoE [32] | |

Chapter 13.3 has full bibliographic entries for most of these.

---

## 21.16 Checklist of quirks and easily-missed points

Everything flagged above, in one place, so you can tick them off while reading.

| # | Where | Quirk | Discussed in |
|---|---|---|---|
| 1 | Abstract vs §6.1 | EN–FR BLEU is 41.8 in the abstract and Table 2, 41.0 in the §6.1 text | 21.3, 21.12; Chapter 7.11 |
| 2 | Table 3 | "65M" parameters; the architecture as described counts to 63,082,496; the big row goes the other way | 21.12; Chapter 8.12 |
| 3 | §5.4 | "three types of regularization", two listed; attention dropout is named only in §6.3; FFN dropout only in the code | 21.11; Chapter 10.6 |
| 4 | §3.1 | LayerNorm *after* the residual add (post-LN); modern models use pre-LN | 21.6; Chapter 7.12, 8.10 |
| 5 | §4, Table 1 | "sequential operations" is a parallelism measure, not wall-clock | 21.10; Chapter 8.13 |
| 6 | Table 1 | the self-attention row omits the $O(nd^2)$ projections and FFN | 21.10; Chapter 8.13 |
| 7 | §6.1, footnote 5 | training FLOPs are time × GPUs × assumed TFLOPS, not measured | 21.12; Chapter 8.14 |
| 8 | Abstract, §1 | "sequence transduction" = input sequence to output sequence | 21.1; Chapter 5.7 |
| 9 | whole paper | only Eqs. (1) attention, (2) FFN, (3) learning rate are numbered | 21.2 |
| 10 | Table 3 row (E) | learned positions: 25.7 vs 25.8 BLEU, same perplexity | 21.9; Chapter 7.4 |
| 11 | §4, Table 1 | restricted self-attention, proposed and not run, became sliding-window attention | 21.10; Chapter 12.9 |
| 12 | §3.5 vs Table 1 | $k$ means offset in one place and kernel width in the other | 21.2 |
| 13 | §3.4 | the $\sqrt{d_\text{model}}$ embedding scale is stated without a reason | 21.8; Chapter 7.3 |
| 14 | §6.1 | the EN–FR big model used dropout 0.1, not Table 3's 0.3 | 21.12; Chapter 7.2 |
| 15 | Table 2 vs Table 3 | 27.3 vs 25.8 for the same base model: test set with checkpoint averaging vs dev set without | 21.12 |
| 16 | §6.3, Table 4 | "all previously reported models with the exception of" RNNG, but Luong et al. multi-task (93.0) also exceeds 92.7 | 21.12 |

---

## 21.17 What held up and what didn't (2017 → 2026)

This section stays within what Chapter 12 documents. Claims about today's models are about the common recipe described there, not about every system.

**Held up.**
- **The block.** Attention + position-wise FFN + residuals + normalization, stacked $N$ times, is still the unit of every large model (Chapter 12.1).
- **Scaled dot-product attention, Eq. 1,** unchanged. FlashAttention (Chapter 12.8) computes exactly it, in tiles.
- **Multi-head attention.** Grouped-query attention (Chapter 12.7) shares key/value heads among query heads: a refinement of §3.2.2, not a replacement.
- **Parallel training with teacher forcing and a causal mask** (§3.1, §3.2.3; Chapter 10.1), the property that made training on trillions of tokens possible.
- **"Bigger models are better"** (Table 3 row C) became the scaling laws (Chapter 12.11).
- **Warmup** (§5.3) is in every modern schedule, though the decay is now usually cosine (Chapter 10.5, 12.3).
- **The three predictions of §7.** Other modalities: yes (Chapter 12.13). Local, restricted attention for large inputs: yes, as sliding-window attention (Chapter 12.9). Less sequential generation: in the standard recipe, generation is still one token per step, made fast by the KV cache (Chapter 10.8); Chapter 12 documents no replacement for autoregressive decoding.
- **Heads do different things** (Appendix). The "heads write into a shared residual stream" view (Chapter 8.8(b)) underlies interpretability work, though attention maps alone are no longer taken as explanations.

**Changed.**
- **Encoder–decoder → decoder-only** for general-purpose models (Chapter 11.1, 12.2, 12.3); the encoder half survives in BERT-style models and ViT, the full pair in translation and speech.
- **Post-LN → pre-LN**, LayerNorm → RMSNorm (Chapter 7.12, 12.4).
- **Sinusoidal positions → RoPE** (Chapter 12.6), which keeps the paper's frequencies $10000^{-2i/d}$ but rotates inside the dot product so that scores depend on relative offset exactly. The §3.5 extrapolation hope was not realised by sinusoids alone; length extrapolation became its own research line (Chapter 12.1).
- **ReLU FFN, $d_{ff}=4d$ → SwiGLU, $d_{ff}\approx\frac83 d$** (Chapter 12.5).
- **Dropout 0.1 → often 0** in pre-training, and biases usually dropped (Chapter 12.3).
- **The $n<d$ argument of §4 flipped.** With contexts of $10^5$ tokens and more, the $O(n^2)$ term dominates; most attention engineering since 2020 is about that term (Chapter 8.13, 12.8–12.9).
- **Adam → AdamW** with gradient clipping and bf16 mixed precision (Chapter 10.4, 12.3).
- **Scale.** 65M parameters and $2.5\times10^9$ target tokens, versus billions of parameters and trillions of tokens (Chapter 12.3).

**What the paper did not claim.** Nothing in it predicts in-context learning, instruction following, or next-token prediction on web text as the dominant objective (Chapter 12.2, 12.12). Those came from what was *done* with the architecture. Read in 2026, the striking thing is how little of the mechanism had to change.

---

### 🔬 Do: an experiment, end to end

**Research move: a replication with a stated tolerance, testing one explanation against two observations at once.** An explanation that fixes one number by tuning a free variable proves little. It earns credibility only if the same setting also fits the observations it was not tuned on. The tolerance comes from the report itself: "65M" is a rounded number.

**Hypothesis:** one larger tied vocabulary explains both Table 3 totals. **Prediction:** the one you wrote in 🧠: does increasing the shared vocabulary reduce the absolute count discrepancy in *both* base and big? Write it, and your decision rule, in `work/chapters/ch21/log.md` before running.

**Design.** Execute the actual `params` function in `14_paper_checks.py` at vocabularies 37,000 and 41,000, holding every other base/big setting fixed. The driver extracts that function's syntax tree because importing the original file also launches its unguarded large-model and variance demonstrations. No function body is copied or altered. Compare signed gaps against the rounded reported totals, not an invented exact historical count.

**Metrics:** the exact computed count, the signed gap (rounded report minus computed), and the sensitivity (parameters added per extra vocabulary row) for each model. **Error bar and variance source:** no seeds and no training: the count is exact arithmetic, and a repeat gives identical output. The uncertainty lives in the *report*. Assume Table 3 rounds to the nearest million (the paper does not say), so "65M" means any count from 64.5M up to 65.5M, an interval of ±0.5M. That interval is the tolerance any explanation must hit.

**[run here]** on your CPU (under a second; no GPU). Author evidence lives in `runs/research/reference/ch21/reference/`; your run goes to `my_run/`. The second command turns the rounding tolerance into the range of vocabulary sizes each model would accept:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch21_count_audit.py --out work/chapters/ch21/my_run
.venv/bin/python -c "import json,math;r=json.load(open('work/chapters/ch21/my_run/results.json'))
for m,rep in (('base',65e6),('big',213e6)):
    a,b=[x for x in r if x['model']==m]; k=(b['computed']-a['computed'])//(b['vocab']-a['vocab'])
    lo=a['vocab']+math.ceil((rep-0.5e6-a['computed'])/k); hi=a['vocab']+math.floor((rep+0.5e6-1-a['computed'])/k)
    print(m,'params per vocab row',k,'| vocab sizes whose count rounds to',int(rep/1e6),'M:',lo,'to',hi)" | tee work/chapters/ch21/my_run/vocab_ranges.txt
```

Reference output **[run here]**: x86 CPU, four threads; complete rows (`runs/research/reference/ch21/reference/raw.txt`):

```text
model | vocab | computed | table3_rounded | gap
base | 37000 | 63082496 | 65000000 | 1917504
big | 37000 | 214245376 | 213000000 | -1245376
base | 41000 | 65130496 | 65000000 | -130496
big | 41000 | 218341376 | 213000000 | -5341376
```

Use this results-table template: `arm/seed | prediction | measured value (units) | baseline difference | interpretation`. Keep the driver's full table and manifest beside your filled table; `--smoke` is a code check, not reference evidence. Your rows must match exactly (this is arithmetic); a mismatch means `code/14_paper_checks.py` changed, so check `manifest.json`. Why does a repair of base worsen big? Distinguish an implementation count, a rounded paper report, and a historical explanation.

**What would change your mind:** if the two vocabulary ranges in `vocab_ranges.txt` overlap, one vocabulary size *can* explain both totals within rounding, and the hypothesis survives this test. If they do not overlap, it is refuted under the stated sharing and architecture assumptions. Only original configuration or checkpoint evidence (different vocabulary sizes per model, or another parameter-sharing convention) could change the conclusion about the historical *cause*. **What this does not show:** what the original vocabulary or implementation was. Matching a rounded number by tuning a free variable is insufficient evidence, and the residual's cause stays unresolved.

### 🛠 Build: the artefact

Keep a discrepancy ledger (assumption, exact count, rounded report, residual, tolerance, unresolved cause) in `work/chapters/ch21/my_run/`: the driver's `raw.txt`, `results.json` and `manifest.json`, your `vocab_ranges.txt`, plus `results.md` (the ledger for both base and big, both sensitivities, and a line that marks the historical cause **unresolved**) and `abstract.md`. Link the driver rather than copying code. Compare with `runs/research/reference/ch21/reference/`; it is author evidence, not your completed portfolio. Your log stays at `work/chapters/ch21/log.md`.

**Done when** this prints `ok` (it fails on a fresh clone, and passes only after your own run, write-up and scored log):

```bash
d=work/chapters/ch21; test -f $d/my_run/results.json && grep -q '"smoke": false' $d/my_run/manifest.json \
  && .venv/bin/python -c "import json;r=json.load(open('$d/my_run/results.json'));assert {x['model'] for x in r}=={'base','big'} and len(r)==4" \
  && grep -q 'params per vocab row' $d/my_run/vocab_ranges.txt && grep -qi 'unresolved' $d/my_run/results.md \
  && test "$(wc -w < $d/my_run/abstract.md)" -ge 120 \
  && grep -Eqi '^Prediction score[^:]*: *(hit|near|miss)' $d/log.md && echo ok
```

### 🗣 Speak: explain it out loud

Record a two-minute explanation of **your** audit, filling this skeleton: **claim**: "under the chapter's tied-embedding count, no single shared vocabulary brings both base and big within rounding of Table 3" (or the opposite, if your ranges overlap). **Why**: adding vocabulary rows raises both counts, but base is below its report and big is above its report. **Evidence**: your two sensitivities (parameters per vocabulary row) and your two vocabulary ranges. **Caveat**: the rounding rule is assumed, and an undocumented implementation detail remains possible.

**Whiteboard, from memory:** draw which embedding matrices share storage; explain why adding vocabulary rows changes each unique matrix only once. Redraw it tomorrow and a week later; keep a prompt/answer card for the spaced-practice deck.

**Write your own 150-word abstract** (130–170 words) in `work/chapters/ch21/my_run/abstract.md`, including your vocabulary ranges. The author's paper-voice abstract below shows the structure; use it for structure, not text:

We audited the hypothesis that vocabulary size explains the parameter-count discrepancies in the original Transformer report. Using the chapter’s exact tied-embedding formula, a vocabulary of 37,000 gives 63,082,496 base parameters and 214,245,376 big parameters, compared with rounded Table 3 reports of 65 and 213 million. Increasing the vocabulary to 41,000 moves the base count to 65,130,496 but raises the big count to 218,341,376. The same correction therefore brings base closer while moving big farther away. This is a deterministic implementation audit, not a reconstruction of the original checkpoints. It rules out a single upward vocabulary correction as a simultaneous reconciliation under the stated sharing and architecture assumptions. Rounding alone does not identify the missing implementation detail. Historical configuration files or parameter inventories would be needed to distinguish vocabulary differences from other explanations. The unresolved discrepancy belongs in the reproduction record, alongside the assumptions that make each computed total independently checkable.

- “Why not choose separate vocabulary sizes until both counts match?” *That can fit the observations but does not identify the settings actually used; we need independent provenance.*
- “Is the discrepancy evidence that the architecture is wrong?” *No. Rounding and undocumented implementation settings remain alternatives; the audit limits an explanation rather than proving an error.*

**The senior-researcher follow-up question:** “Suppose the vocabulary really was 37,000. Without the original code, how would you test the other candidate explanations?” *A good answer uses the rest of Table 3 as extra equations. Each candidate detail (for example, separate source and target embeddings, extra bias or normalization parameters, or a different count convention) predicts a specific gap for every row, because each scales differently with width, depth and FFN size. Compute each candidate's predicted gap for all rows in §21.12's table, keep only candidates that land every row inside its rounding interval, and report how many survive. If more than one survives, the cause stays unresolved.*

### 📓 Act: the researcher's log

Use [the research-log template](../code/research/research_log_template.md) in `work/chapters/ch21/log.md`: date/timezone; question above; prediction recorded before execution; setup (command, hashes, assumptions, rounding rule); result linked to raw rows; surprise; prediction score; decision; next test, cost ceiling and stopping rule. Separate your observation from its explanation.

**Score the prediction** you wrote in 🧠 against your rows and ranges. Keep the template's `Prediction score` line and start the answer with one word: **hit** if you predicted that a larger vocabulary would *not* reduce both gaps (base closer, big farther); **near** if you predicted the base gap would shrink but did not commit on big; **miss** if you predicted both gaps would shrink. Add one sentence on why: most misses come from checking the base model only, which is the trap the 🧠 block names.

Open questions (real ones; the chapter does not settle them):

- [What evidence should a discrepancy report retain?](49_reproducing_papers.md)
- [How does tying change the count and the model’s constraint?](../paper/explainers/press_wolf_weight_tying_1608.05859.md)
- [Which other Table 3 rows does a candidate explanation have to fit, and does any candidate fit them all?](../paper/explainers/attention_is_all_you_need_1706.03762.md)

**Submit for critique:** render the fixed prompt with your files, then paste it into Claude or Codex with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/chapters/ch21/log.md ABSTRACT=work/chapters/ch21/my_run/abstract.md RESULTS=work/chapters/ch21/my_run/results.md RAW=work/chapters/ch21/my_run/raw.txt > work/chapters/ch21/critique_prompt.txt
```

Ask for evidence-based scores, not praise ([critique_prompt.md](../code/research/critique_prompt.md) explains the protocol); keep the critique and a three-line response (agree / disagree with evidence / next step) in `work/chapters/ch21/log.md`, following [MENTOR.md](../MENTOR.md). At the weekly review, put this artefact in the portfolio index; at the monthly review, use it as evidence for your skills self-score.

## ✅ Check yourself

1. Which three equations are numbered in the paper, and what is each? *(Eq. 1 scaled dot-product attention; Eq. 2 the position-wise FFN; Eq. 3 the learning-rate schedule)*
2. In the abstract, which translation result is claimed to beat ensembles, and which is claimed only as "single-model"? *(EN–DE beats ensembles; EN–FR is single-model state of the art)*
3. §6.1 says 41.0 and Table 2 says 41.8. Which claim in §6.1 is true under both numbers, and which only under 41.8? *(beating all single models holds for both; beating the ensemble at 41.29 holds only for 41.8)*
4. Why does Table 3 leave the parameter count blank in rows (A)? *(all rows keep $h\cdot d_k=512$, so the projection matrices have the same size; the count is 63.08M in every case)*
5. What does "$O(1)$ sequential operations" promise, and what does it not promise? *(all positions can be computed at once given enough hardware; it says nothing about wall-clock time or total work)*
6. Where in the paper is attention dropout mentioned, and where is it described? *(mentioned in §6.3; described nowhere; it is in the code)*
7. Reconstruct Table 2's base-model FLOP figure from §5.2 and footnote 5. *($12\,\text{h}\times3600\times8\times9.5\cdot10^{12}=3.3\cdot10^{18}$)*
8. What does $k$ denote in §3.5, and what in Table 1? *(a position offset; a convolution kernel width)*
9. Which Table 1 row describes an experiment the paper did not run, and what is it called today? *(restricted self-attention; sliding-window or local attention)*
10. Name two changes between the paper and the typical modern decoder-only model, and one thing that is unchanged. *(e.g. pre-LN instead of post-LN, RoPE instead of sinusoids; Eq. 1 is unchanged)*

← Back to the [README](../README.md)

## Sources

All URLs were opened on 2026-12-08. Every quotation, table entry and hyperparameter that this chapter attributes to the paper was compared with the text of arXiv 1706.03762v7 (the PDF, its `pdftotext` extraction, and page images for Figures 1 and 2). The claim-by-claim record is in `runs/review_20261208/cite-d/sources_checked_21_annotated_paper.md` (local/historical artifact omitted).

**Primary sources**

1. A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser and I. Polosukhin, “Attention Is All You Need”, *31st Conference on Neural Information Processing Systems (NIPS 2017)*; arXiv:1706.03762, v1 12 June 2017, v7 2 August 2023. <https://arxiv.org/abs/1706.03762> (every quotation, Tables 1 to 4, footnotes 4 and 5, the 40 references and Figures 1 to 5; 21.2 to 21.16). The earlier versions [v1](https://arxiv.org/abs/1706.03762v1), [v4](https://arxiv.org/abs/1706.03762v4) and [v5](https://arxiv.org/abs/1706.03762v5) show when 41.0 became 41.8 (21.12).
2. tensor2tensor, the authors' code, <https://github.com/tensorflow/tensor2tensor>: [`models/transformer.py`](https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/models/transformer.py) (`transformer_base_v1`: attention and ReLU dropout 0.0, scheme `noam`, no gradient clipping, Adam 0.9 / 0.98 / 1e-9, warmup 4000, label smoothing 0.1; `transformer_base_v2`: both dropouts 0.1; 21.11, 21.13) and [`layers/common_layers.py`](https://github.com/tensorflow/tensor2tensor/blob/master/tensor2tensor/layers/common_layers.py) (label smoothing puts `1 - label_smoothing` on the correct token and spreads the rest over the other `vocab_size - 1` tokens; 21.11). The repository was archived by its owner on 7 July 2023; the files were read as they stand on `master`.
3. D. Britz, A. Goldie, M.-T. Luong and Q. Le, “Massive Exploration of Neural Machine Translation Architectures”, arXiv:1703.03906, 2017. <https://arxiv.org/abs/1703.03906> (reference [3]: additive attention “slightly but consistently outperformed the multiplicative one”; Moses tokenization and shared BPE with 32,000 merges “for a final vocabulary size of approximately 37k”; 21.7, 21.11, 21.15).
4. Y. Wu and 30 others, “Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation”, arXiv:1609.08144, 2016. <https://arxiv.org/abs/1609.08144> (reference [38]: the length penalty, Eq. 14; an LSTM system with wordpieces; 21.3, 21.12).
5. J. Gehring, M. Auli, D. Grangier, D. Yarats and Y. N. Dauphin, “Convolutional Sequence to Sequence Learning”, arXiv:1705.03122, 2017. <https://arxiv.org/abs/1705.03122> (reference [9]: a convolutional model from Facebook AI Research; 21.3, 21.5).
6. A. P. Parikh, O. Täckström, D. Das and J. Uszkoreit, “A Decomposable Attention Model for Natural Language Inference”, arXiv:1606.01933, 2016. <https://arxiv.org/abs/1606.01933> (reference [27]: attention without recurrence for a sentence-pair task; 21.4).
7. N. Kalchbrenner, L. Espeholt, K. Simonyan, A. van den Oord, A. Graves and K. Kavukcuoglu, “Neural Machine Translation in Linear Time”, arXiv:1610.10099, 2016. <https://arxiv.org/abs/1610.10099> (reference [18]: ByteNet “uses dilation in the convolutional layers”; 21.5, 21.10).
8. C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens and Z. Wojna, “Rethinking the Inception Architecture for Computer Vision”, arXiv:1512.00567, 2015. <https://arxiv.org/abs/1512.00567> (reference [36]: Section 7, “Model Regularization via Label Smoothing”; 21.11).
9. D. P. Kingma and J. Ba, “Adam: A Method for Stochastic Optimization”, arXiv:1412.6980, 2014 (ICLR 2015). <https://arxiv.org/abs/1412.6980> (reference [20]: the default β2 = 0.999; 21.11).
10. The other cited works whose abstract pages were opened to confirm authors, title and what the paper takes from them (21.4, 21.8, 21.12, 21.15): [Press and Wolf 2016](https://arxiv.org/abs/1608.05859) (weight tying, [30]); [Shazeer et al. 2017](https://arxiv.org/abs/1701.06538) (sparsely-gated mixture of experts, [32]); [Sennrich, Haddow and Birch 2015](https://arxiv.org/abs/1508.07909) (BPE, [31]); [Vinyals, Kaiser et al. 2014](https://arxiv.org/abs/1412.7449) (“Grammar as a Foreign Language”, [37]); [Zhou et al. 2016](https://arxiv.org/abs/1606.04199) (Deep-Att, [39]); [Bahdanau, Cho and Bengio 2014](https://arxiv.org/abs/1409.0473) ([2]); [Ba, Kiros and Hinton 2016](https://arxiv.org/abs/1607.06450) ([1]); [He et al. 2015](https://arxiv.org/abs/1512.03385) ([11]); [Graves 2013](https://arxiv.org/abs/1308.0850) ([10]).
11. Later work named in 21.6, 21.9, 21.10 and 21.17: A. Radford, J. Wu, R. Child, D. Luan, D. Amodei and I. Sutskever, “Language Models are Unsupervised Multitask Learners” (GPT-2), OpenAI, [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (“Layer normalization … was moved to the input of each sub-block”); [Xiong et al. 2020](https://arxiv.org/abs/2002.04745) (post-LN needs warmup, pre-LN does not); [Su et al. 2021](https://arxiv.org/abs/2104.09864) (RoPE keeps θ = 10000^(−2i/d)); [Shazeer 2020](https://arxiv.org/abs/2002.05202) (SwiGLU, hidden width cut by 2/3); [Dao et al. 2022](https://arxiv.org/abs/2205.14135) (FlashAttention is exact attention); [Ainslie et al. 2023](https://arxiv.org/abs/2305.13245) (grouped-query attention); [Beltagy et al. 2020](https://arxiv.org/abs/2004.05150), [Zaheer et al. 2020](https://arxiv.org/abs/2007.14062) and [Jiang et al. 2023](https://arxiv.org/abs/2310.06825) (windowed attention in Longformer, BigBird and Mistral 7B); [Press et al. 2021](https://arxiv.org/abs/2108.12409) (ALiBi and length extrapolation); [Dosovitskiy et al. 2020](https://arxiv.org/abs/2010.11929) and [Radford et al. 2022](https://arxiv.org/abs/2212.04356) (ViT and Whisper).

**Secondary sources to expand with**

- Sasha Rush and others, *The Annotated Transformer* (Harvard NLP; revised 2022), <https://nlp.seas.harvard.edu/annotated-transformer/>: the paper's text interleaved with a working PyTorch implementation.
- A. Vaswani and others, “Tensor2Tensor for Neural Machine Translation”, arXiv:1803.07416, 2018, <https://arxiv.org/abs/1803.07416>: the authors' short description of the library that holds the reference implementation.
- M. Popel and O. Bojar, “Training Tips for the Transformer Model”, arXiv:1804.00247, 2018, <https://arxiv.org/abs/1804.00247>: measured effects of batch size, warmup, checkpoint averaging and the tensor2tensor settings the paper leaves out.
- Daniel Jurafsky and James H. Martin, *Speech and Language Processing*, 3rd ed. draft, <https://web.stanford.edu/~jurafsky/slp3/>: textbook chapters on transformers and on machine translation (chapter 13 in the draft opened).
- Philipp Koehn, *Neural Machine Translation* (Cambridge University Press, 2020), [author's page](https://www.statmt.org/nmt-book/): a full textbook on the field the paper's experiments belong to.

**Unverified claims**

- Whether attention dropout was nonzero in the paper's runs (21.11): the public code has both a `v1` set (0.0) and a `v2` set (0.1); nothing opened says which produced Table 2. Labelled (unverified) in the text.
- Why Table 3 says 65M and 213M (21.12): no parameter inventory was found. “Usually attributed to the vocabulary” is this program's summary of common explanations; no source was opened for it, and the chapter's own audit shows it cannot explain both rows.
- That `noam` in the code refers to Noam Shazeer (21.11): the code gives the name only.
- That the big models' checkpoints were also written every 10 minutes (21.12): the paper states the interval for the base models only.
- Chapter 7.3's reason for the $\sqrt{d_\text{model}}$ factor (21.8): the paper gives none, and the chapter already says the explanation is an interpretation.
- The statements about models after 2017 in 21.17 that have no entry above (dropout often 0 in pre-training, biases usually dropped, cosine decay, AdamW with clipping and bf16, AlphaFold, the scale comparison): they summarise Chapter 12 and were not rechecked for this chapter.
- “Whether attention weights are faithful explanations became a debated question” (21.10) and “attention maps alone are no longer taken as explanations” (21.17): Chapter 20 and its sources cover this; no page was opened here.

Next: [Chapter 22: Scaling and systems: memory, compute, parallelism, and training on your DGX Spark →](22_scaling_and_systems.md)
