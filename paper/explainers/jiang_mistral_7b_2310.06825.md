# Mistral 7B
**Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch et al., 2023** · arXiv 2310.06825 · `paper/03_pretraining_and_scaling/jiang_mistral_7b_2310.06825.pdf`
**Read this when you reach:** Chapter 25 (implement sliding-window attention and bounded caching) · **Difficulty:** 3 · **Time:** ~10 min

## The problem (what was broken before)

A small language model is cheaper to run, but it must still deliver useful answers. Long sequences create another cost: full attention compares many token pairs, and generation keeps a growing cache of past keys and values. Reducing parameters alone does not solve that context-memory problem.

Mistral asks how to combine strong performance at a modest model size with more efficient attention. Its short report mainly documents architecture and evaluations, rather than a complete pretraining-data recipe.

## The key idea, in plain words

Keep multiple query heads but share keys and values through grouped-query attention. Also restrict each layer to a nearby causal window. **Sliding-window attention**, or SWA, means that the allowed earlier positions move forward as the current token position advances.

A token outside the current window can still influence a later token indirectly: information passes through intermediate hidden states across layers. That is different from retrieving that distant token's original key/value directly. The distinction explains both why local attention can work and why a theoretical receptive field is not perfect long-range recall.

## The method, step by step

Use a causal decoder with the architecture in Table 1: width **4,096**, **32** layers, head width **128**, **32** query heads and **8** KV heads. The feed-forward hidden width is **14,336**. Table 1 lists a sliding window of **4,096** and context length **8,192** tokens.

A mathematical description of the attention restriction is:

\[
o_i=\sum_{j\in\mathcal W_i}
\frac{\exp(q_i^\top k_j/\sqrt{d_k})}
{\sum_{r\in\mathcal W_i}\exp(q_i^\top k_r/\sqrt{d_k})}\,v_j.
\]

- $i$: the current token position.
- $\mathcal W_i$: allowed causal positions in its local window.
- $j,r$: positions inside that window.
- $q_i,k_j,v_j$: query, key and value vectors, corresponding to rows of tutorial $Q,K,V$.
- $d_k$: query/key head width.
- $o_i$: output for one query head.

This rewrites familiar scaled dot-product attention with a restricted position set; it is explanatory notation, not a newly quoted equation. Outside-window scores are masked before softmax. Masking after softmax would waste probability mass unless you renormalize.

The PDF describes the range from $i-W$ to $i$ and a span growing as $kW$ across $k$ layers. Implementations differ over whether the current position counts inside the named window width. For coding, specify the inequality explicitly; do not let a one-position convention change pass unnoticed.

Maintain a **rolling KV cache**, a fixed-size buffer storing recent keys and values. Older entries are overwritten as the window advances. The paper's storage rule is:

\[
\operatorname{slot}(i)=i\bmod W.
\]

- $\operatorname{slot}(i)$: buffer slot used for position $i$.
- $W$: buffer capacity.
- $\bmod$: remainder after division.

Use the real absolute token position for rotary positions, not the reused buffer slot. Otherwise reusing memory would accidentally reset positional information. For an illustrative exercise, draw a ring of slots and advance a token until it wraps; content location repeats while token position continues increasing.

During **prefill**, processing the prompt before incremental generation, split a long prompt into chunks and combine the recent cache with each chunk using the correct window and causal masks. GQA reduces cache heads; SWA bounds stored positions. They reduce different dimensions of the same memory object.

## What they showed (numbers)

Table 2 reports Mistral at **60.1%** on MMLU against **55.6%** for Llama 2-13B, and **30.5%** on HumanEval against **18.9%**. Code-Llama-7B gets **31.1%** on HumanEval, so Mistral approaches that specialized code model rather than beating it there. Mistral's GSM8K result is **52.2%**, versus Llama 2-13B's **34.3%**, under the report's evaluation protocol.

One exception contradicts the table caption's “all metrics” phrase: NaturalQuestions is **28.8%** for Mistral and **29.0%** for Llama 2-13B. Preserve the actual row values.

The paper reports **8×** less cache memory on a **32k** sequence with the rolling buffer. That is an efficiency result for the attention state, not an eightfold reduction in all model memory. There is no full SWA-versus-full-attention training ablation here, so the quality gain cannot be attributed to the window alone.

## Why it matters and what came after

[Llama 2](touvron_llama2_2307.09288.md) provides the main model-size baseline. [GQA](ainslie_gqa_2305.13245.md) isolates shared-head design. [FlashAttention](dao_flashattention_2205.14135.md) reduces attention memory traffic through a different mechanism. [Mixtral](jiang_mixtral_of_experts_2401.04088.md) later explores routed feed-forward experts. Local attention, faster attention kernels and expert routing should be understood separately.

## Where it shows up in this tutorial

[Chapter 25.5](../../tutorial/25_efficient_attention_and_ssms.md) explicitly discusses Mistral and implements a `WindowedAttention` comparison using the Chapter 19 decoder in `code/lab_gpt/my_gpt.py`. Chapter 19 Step 3 explains GQA and caching. The tutorial's small-data window experiment is its own measurement; do not present its loss values as results from this paper.

## How to read the paper

Read Table 1, Figures 1–3 and Section 2 first. Draw the chunked-prefill mask, then inspect Table 2 and the evaluation differences. Read the short conclusion about training versus inference costs. Skip instruction-tuning comparisons until the base-model distinctions are clear.

By hand, trace one old token through successive local layers and separately trace where its cache entry is overwritten. Indirect influence and direct cache access are different paths.

## Common misreadings

A theoretical long receptive field is not proof of accurate unlimited context. A bounded cache does not retain every original token vector. The benchmark gains combine multiple recipe choices; this report does not establish that SWA alone improves quality. The caption's “all metrics” statement also has a numerical exception.

## ✅ Check yourself (3 questions, answers in italics)

1. When should a position be masked? *Before softmax, so forbidden positions receive no probability.*
2. Does a reused buffer slot reset RoPE position? *No; absolute position must continue increasing.*
3. Did Mistral beat Llama 2-13B on NaturalQuestions in Table 2? *No; its listed score is slightly lower.*
