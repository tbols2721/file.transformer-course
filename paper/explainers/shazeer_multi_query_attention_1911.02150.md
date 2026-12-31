# Fast Transformer Decoding: One Write-Head is All You Need
**Noam Shazeer, 2019** · arXiv 1911.02150 · `paper/02_architecture/shazeer_multi_query_attention_1911.02150.pdf`
**Read this when you reach:** Chapter 12 (understand why sharing keys and values speeds decoding) · **Difficulty:** 3/5 · **Time:** ~8 min

## The problem (what was broken before)
An autoregressive model generates one token at a time. **Autoregressive** means its next prediction depends on earlier tokens. During generation, each attention head needs keys and values for those earlier tokens. The **KV cache** stores these tensors so the model need not recompute the entire prefix every time.

Caching saves computation, but the growing cache must still be read. In ordinary multi-head attention, each query head has its own key and value head. Moving that data from device memory can dominate the time needed to generate a token. **Memory bandwidth** is the amount of data hardware can move per unit time. Fast matrix arithmetic alone does not remove a bandwidth bottleneck.

## The key idea, in plain words
Keep multiple query heads, but give all of them one shared key head and one shared value head. Each head still asks its own question of the past, but they search the same stored descriptions and retrieve the same stored value vectors.

This is **multi-query attention**, or MQA. The title's “write-head” refers to writing the shared keys and values to memory. It does not mean that only one query or one attention distribution remains.

## The method, step by step
First project the current token into multiple queries, but only one key and one value. Append the new key and value to the cache. Then compute a separate attention distribution for each query head:

\[
o_r=\operatorname{softmax}\left(\frac{q_rK^\top}{\sqrt{d_k}}\right)V,
\qquad N_{\text{cache}}=BT(d_k+d_v).
\]

- \(r\): query-head index, from the model's \(h\) heads.
- \(q_r\): current query vector for head \(r\).
- \(K,V\): shared cached key and value matrices for one sequence.
- \(d_k,d_v\): key and value widths per head.
- \(o_r\): retrieved output for query head \(r\).
- \(B\): number of sequences in a batch.
- \(T\): number of cached token positions.
- \(N_{\text{cache}}\): number of stored scalar entries per layer, across the batch.

The cache-count equation is bookkeeping derived from tensor shapes, not a new attention equation asserted by the paper. Ordinary multi-head attention stores \(h\) times as many entries at equal dimensions. Multiply entries by bytes per stored number to obtain memory use. The tutorial normally uses \(d_k=d_v=d_{\text{model}}/h\), but those equalities are configuration choices.

Toy example: use four query heads, three cached tokens, key and value widths two, and batch size one. MQA stores twelve entries; ordinary multi-head attention stores forty-eight. These are hand calculations, not benchmark numbers. The attention output still has four head outputs. Queries can therefore produce different weights despite seeing shared keys.

For example, shared keys \((1,0)\) and \((0,1)\) give opposite preferences to queries \((1,0)\) and \((0,1)\). Sharing memory has not made the two questions identical.

```python
# One sequence; q: [heads, d_k], K/V: [tokens, d_k/d_v]
scores = q @ K.T / math.sqrt(d_k)
weights = scores.softmax(dim=-1)
heads = weights @ V
```

Concatenate the head outputs and apply the usual output projection. During training, all positions can be processed together. During decoding, the model repeatedly reads the cached prefix. This distinction explains why the main benefit concerns incremental inference rather than an equally dramatic training speedup.

The paper compensates for removed attention parameters by widening the FFN in its comparisons. That is a fair-model-design detail: results do not compare two models identical in every remaining dimension.

## What they showed (numbers)
Table 1 reports WMT14 English-to-German test BLEU. Ordinary multi-head attention gets **27.7/28.4** with beam sizes **1/4**; MQA gets **27.5/28.5**. A **beam search** retains several candidate continuations rather than only the most likely immediate token. Thus the quality change is small and not uniformly an improvement.

Table 2 gives amortized TPUv2 microseconds per output token at sequence length **128**. Greedy decoder cost falls from **46** to **3.8**, while training costs are **13.2** and **13.0**. These are specific workload measurements, not promised DGX Spark timings.

The important ablation tries reducing ordinary attention's heads or head width instead. Table 3's language-model development perplexity is **29.9** for the multi-head baseline, **30.2** for MQA, and **31.2** for a single ordinary head. Perplexity measures predictive uncertainty; lower is better. Retaining multiple queries helps preserve quality compared with simply collapsing the entire attention mechanism.

## Why it matters and what came after
[GQA](ainslie_gqa_2305.13245.md) relaxes full sharing into groups. [PaLM](chowdhery_palm_2204.02311.md) uses MQA in a later large model. [FlashAttention](https://arxiv.org/pdf/2205.14135) tackles memory traffic by changing how attention is executed. Cache sharing and efficient execution address different parts of the cost and can be combined.

## Where it shows up in this tutorial
[Chapter 12.7](../../tutorial/12_after_the_paper.md) compares MQA and GQA. Chapter 19, Step 3 implements grouped attention and caching in `code/lab_gpt/my_gpt.py`; choosing one KV head gives MQA. `code/07_modern_blocks.py` contains a simpler grouped-attention demonstration. Its training-style forward pass is not a full reproduction of the incremental TPU benchmark.

## How to read the paper
Read the introduction and the incremental attention pseudocode, then Tables 1–3 and the conclusion. Skip detailed arithmetic-intensity analysis initially. Count the cache entries for one layer by hand, and separately count how many attention distributions remain.

## Common misreadings
MQA keeps multiple queries. It reduces stored key/value heads, not the number of previous positions attended to. Repeating shared tensors in memory can erase practical savings. Quality need not match ordinary multi-head attention exactly.

## ✅ Check yourself (3 questions, answers in italics)
1. Which heads are shared? *Keys and values; query heads remain separate.*
2. Why is decoding the main target? *Each new token repeatedly reads the growing cached prefix.*
3. Does MQA shorten the context? *No. It changes the representation stored for each retained position.*
