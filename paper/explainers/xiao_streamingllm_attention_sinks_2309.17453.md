# Efficient Streaming Language Models with Attention Sinks
**Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis, 2023; ICLR 2024** · arXiv 2309.17453 · `paper/02_architecture/xiao_streamingllm_attention_sinks_2309.17453.pdf`
**Read this when you reach:** Chapter 20 (understand attention sinks before changing the cache) · **Difficulty:** 3/5 · **Time:** ~8 min

## The problem (what was broken before)
Keeping every past key and value makes a language model's cache grow without bound during a long conversation or text stream. A **sliding window** retains only recent tokens and evicts older ones. This seems reasonable, but the authors find that applying this policy to models trained with full attention can sharply worsen predictions after the window fills.

The surprising issue is not merely losing useful distant facts. Removing the very first tokens can disrupt attention patterns even when those tokens contain little meaningful information. The paper investigates that failure and proposes a cache policy that preserves stable streaming behavior.

## The key idea, in plain words
Keep a small set of initial tokens permanently, alongside a window of recent tokens. Some heads send substantial attention to these initial positions even when their content is unimportant. The authors call them **attention sinks**.

Softmax must distribute a total weight of one among available positions. The paper's explanation is that some heads learn to place otherwise unnecessary attention on positions that are visible throughout training. Initial positions are convenient because later tokens can all attend to them. This is an explanation of observed learned behavior, not a theorem that softmax always creates sinks.

## The method, step by step
First inspect attention maps and compare cache policies. Then preserve initial key/value states while evicting only the middle history. A compact expression for the retained position set is:

\[
\mathcal C_u=\{0,\ldots,a-1\}\cup\{\max(a,u-w+1),\ldots,u\},
\qquad
p_j=\frac{e^{z_j}}{\sum_{k\in\mathcal C_u}e^{z_k}}.
\]

- \(u\): latest processed token position.
- \(a\): number of initial tokens retained as sinks.
- \(w\): maximum number of recent positions retained.
- \(\mathcal C_u\): retained cache positions; the union avoids duplicate entries.
- \(z_j\): current query's attention logit for retained position \(j\).
- \(p_j\): its normalized attention weight.
- \(k\): index used to sum over retained positions.

The set equation is explanatory bookkeeping for the cache policy, not an equation numbered in the paper. The softmax equation captures why removing positions changes all remaining weights: the denominator changes, even if their logits stay fixed.

Teaching example: let an initial sink have exponentiated score eight, and two useful recent keys have exponentiated scores one each. Softmax assigns weights eight-tenths, one-tenth, and one-tenth. Remove the sink and the remaining weights become one-half each. Those fractions are a hand calculation, not a measured attention head. The head now mixes recent values much more strongly, potentially changing the residual update.

```python
# Policy sketch; production code also manages positional encoding.
initial = cache[:sink_count]
recent = cache[max(sink_count, len(cache) - recent_count):]
kept = initial + recent
```

A real cache stores tensors for every layer rather than a simple Python token list. Positional handling is also essential. For RoPE models the paper assigns positions according to locations in the retained cache, avoiding indefinitely growing position distances. Keep original token chronology distinct from the positions used by attention. Simply slicing already rotated keys without accounting for position shifts does not fully implement the method.

The authors also investigate pretraining with a dedicated sink token. **Pretraining** is the initial broad learning stage before a model is adapted to specific uses. Teaching the model a consistent placeholder sink can reduce how many initial tokens it needs later.

## What they showed (numbers)
Table 1 evaluates the first **65K** tokens of a PG19 test book with Llama-2-13B. A recent-only cache of **1024** tokens has perplexity **5158.07**. Keeping **4** initial tokens plus **1020** recent tokens gives **5.40**. Replacing those initial tokens with line breaks gives **5.60**. Lower perplexity means better predictive performance. The line-break experiment is important because it tests whether semantic content explains the recovery.

Table 2 varies the number of initial tokens for Llama-2-7B. At a total cache size of **4096**, recent-only perplexity is **3359.95**; retaining **1**, **2**, **4**, or **8** initial tokens gives **11.88**, **10.51**, **9.59**, and **9.54**, respectively. Four is a useful choice here, not a universal mathematical constant.

The abstract reports stable language modeling over **4 million** tokens and more, and speedup of up to **22.2×** over sliding-window recomputation. **Recomputation** rebuilds the recent window's states rather than reusing all cached states. These are streaming comparisons, not proof that the model can recall any fact from the entire stream.

## Why it matters and what came after
[GQA](ainslie_gqa_2305.13245.md) shrinks each retained token's KV representation. [YaRN](peng_yarn_2309.00071.md) extends the positional range of an available context. [Longformer](https://arxiv.org/pdf/2004.05150) uses a different sparse-attention architecture. These methods manage different constraints and should not be described as interchangeable long-memory solutions.

## Where it shows up in this tutorial
[Chapter 20.4](../../tutorial/20_inside_a_trained_transformer.md) detects sink-like head patterns using `code/13_interpretability.py`. Chapter 25.7 summarizes StreamingLLM in its “Two more tricks” paragraph. That paragraph explains the cache idea, but `code/17_efficient_attention.py` is not a complete reproduction of StreamingLLM's streaming framework.

## How to read the paper
Read the motivation figure, Section 3, and Tables 1 and 2 before the broad model comparisons. Then read the dedicated-sink training experiment and limitations. Compute how a softmax denominator changes when a sink is removed. Skip serving-library details until the distinction between stream length and retained history is clear.

## Common misreadings
“Millions of tokens” describes processed stream length, not simultaneously accessible memory. Sink attention is not necessarily evidence that initial words are semantically important. Evicted facts are unavailable. The most recent cache states can still reflect their earlier context, so bounded caching is not identical to freshly recomputing a window.

## ✅ Check yourself (3 questions, answers in italics)
1. What does the cache retain? *A few initial tokens plus recent tokens.*
2. What does the line-break ablation test? *Whether sink behavior depends mainly on meaningful initial content.*
3. Can the model retrieve any evicted fact? *No. Stable streaming does not restore removed keys and values.*
