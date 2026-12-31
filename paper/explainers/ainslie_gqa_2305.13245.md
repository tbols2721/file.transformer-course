# GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints
**Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, Sumit Sanghai, 2023** · arXiv 2305.13245 · `paper/02_architecture/ainslie_gqa_2305.13245.pdf`
**Read this when you reach:** Chapter 19 (build grouped attention and its cache) · **Difficulty:** 3/5 · **Time:** ~8 min

## The problem (what was broken before)
Ordinary multi-head attention gives every query head separate keys and values. That preserves flexibility but creates a large **KV cache**, the stored key and value tensors for previously processed tokens. Multi-query attention shares one key/value head across all queries, reducing memory traffic during generation, but can lose quality.

There is another practical problem: a useful pretrained model may already use multi-head attention. Training a completely separate fast model from scratch is expensive. The authors want a compromise between cache size and model quality, plus a way to obtain it from an existing checkpoint. A **checkpoint** is a saved set of trained parameters.

## The key idea, in plain words
Divide query heads into groups. Each group shares a key head and a value head; other groups keep their own. This is **grouped-query attention**, or GQA.

Then convert an existing checkpoint by averaging its key and value projection matrices within each group. Continue pretraining so the model can adjust to the changed architecture. The authors call this **uptraining**. It is additional learning after conversion, not a guarantee that averaging alone leaves the model's predictions unchanged.

## The method, step by step
The paper uses \(H\) query heads and \(G\) groups. For equal contiguous groups, a convenient implementation is:

\[
o_r=\operatorname{softmax}\left(\frac{q_rK_{g(r)}^\top}{\sqrt{d_k}}\right)V_{g(r)},
\qquad g(r)=\left\lfloor\frac{rG}{H}\right\rfloor.
\]

- \(H\): number of query heads, called \(h\) in the tutorial.
- \(G\): number of key/value heads, or `n_kv_heads` in the tutorial.
- \(r\): zero-based query-head index.
- \(g(r)\): the group assigned to query head \(r\).
- \(q_r\): current query vector from that head.
- \(K_{g(r)},V_{g(r)}\): cached keys and values shared by its group.
- \(d_k\): per-head key width; commonly \(d_{\text{model}}/H\).
- \(o_r\): output for query head \(r\).

This equation writes the grouping mechanism explicitly in tutorial notation. It assumes that \(H\) is divisible by \(G\). GQA with one group is MQA. GQA with one group per query head is ordinary multi-head attention.

Teaching example: four query heads and two groups assign heads zero and one to the first KV head, and heads two and three to the second. At three cached positions and key/value width two, the grouped cache stores twenty-four entries, versus forty-eight for ordinary attention and twelve for MQA. These counts come from shapes, not an experimental table.

For conversion, average corresponding entries of key projection matrices in each group, then do the same for value projections. If two scalar matrix entries are one and three, their pooled entry is two. Do not average the query matrices: the distinct query heads are the capacity the method retains.

```python
# Teaching layout: projection blocks are [G, H // G, d_model, d_k].
new_key_weights = old_key_blocks.mean(dim=1)
new_value_weights = old_value_blocks.mean(dim=1)
# Keep the query weights; continue pretraining after conversion.
```

A real checkpoint may pack projection blocks differently. Inspect its dimensions before reshaping, because an incorrect head ordering can silently combine unrelated entries.

The paper converts decoder self-attention and cross-attention in T5, an encoder–decoder model. **Cross-attention** queries encoder representations from the decoder. Encoder self-attention remains multi-head because it is computed in parallel and is less constrained by the incremental cache bottleneck. This scope differs from the tutorial's decoder-only GPT implementation.

## What they showed (numbers)
Table 1 compares original T5-XXL with converted models uptrained using **5%** of original pretraining compute. Its average development score is **47.2** for MHA-XXL, **46.6** for MQA-XXL, and **47.1** for GQA-8-XXL. These averages combine several task metrics, including summarization overlap, translation BLEU, and question-answering F1; they are not perplexities.

The table reports inference times of **1.51 seconds**, **0.24 seconds**, and **0.28 seconds**, respectively. The table labels seconds; Figure 3 inconsistently labels its axis milliseconds, so use the table's units and Section 3.1's timing description. Measurements are time per sample per TPUv4 chip under their optimized setup, not portable single-user latency guarantees.

Figure 4's conversion ablation favors mean pooling over selecting the first head or random initialization. Figure 5 shows improvement after **5%** uptraining, with diminishing returns at **10%**. Figure 6 supports their choice of **8** groups as a useful intermediate tradeoff. These are experiments on their models, not a rule that every architecture should use eight KV heads.

## Why it matters and what came after
[MQA](shazeer_multi_query_attention_1911.02150.md) establishes the sharing idea. [T5](raffel_t5_1910.10683.md) supplies the evaluated checkpoints. [Llama 2](https://arxiv.org/pdf/2307.09288) provides a later decoder-model application of GQA. Read each model's actual configuration before assuming every size uses the same attention layout.

## Where it shows up in this tutorial
[Chapter 19, Step 3](../../tutorial/19_build_a_modern_gpt.md) implements causal GQA with a cache in `code/lab_gpt/my_gpt.py`. Chapter 12.7 gives the overview; `code/07_modern_blocks.py` provides a compact example. The tutorial builds a grouped model from scratch, so it does not reproduce this paper's checkpoint-conversion experiment.

## How to read the paper
Start with Figures 1 and 2, Section 2, and Table 1. Then examine Figures 4–6. Compute group assignment and cache size by hand. Skip benchmark-specific fine-tuning settings until the conversion procedure makes sense.

## Common misreadings
GQA shares key/value heads, not query heads. Conversion is not lossless. Five percent describes this uptraining recipe, not a universal budget. An aggregate task score should not be treated as a probability or compared with another paper's perplexity.

## ✅ Check yourself (3 questions, answers in italics)
1. What are GQA's two endpoints? *One KV group gives MQA; one per query head gives MHA.*
2. What is averaged during conversion? *Key and value projection weights within each group.*
3. Why train again? *The model must adapt to information lost or changed by sharing.*
