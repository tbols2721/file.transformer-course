# Fast Inference from Transformers via Speculative Decoding
**Yaniv Leviathan, Matan Kalman, Yossi Matias, 2022** · arXiv 2211.17192 · `paper/05_efficiency_and_systems/leviathan_speculative_decoding_2211.17192.pdf`
**Read this when you reach:** Chapter 25 (generate faster while preserving the target distribution) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

An autoregressive model normally generates one token, feeds it back, and generates the next. A large model repeats this expensive sequence for the entire answer. During small-batch inference, memory traffic and communication can limit speed even when arithmetic units have spare capacity.

A small model is faster but less accurate. Simply accepting its answer changes the output distribution, the probabilities assigned to possible generated sequences. The paper asks whether a small model can help a large model generate faster while retaining the large model's distribution. That requires a correction rule, not merely a confidence threshold.

## The key idea, in plain words

Let a fast draft model propose several tokens. Evaluate the target model on that complete draft in parallel using a causal forward pass. Then inspect proposals in order, accepting as many as possible with a carefully chosen probability.

At the first rejection, draw a replacement from a corrected distribution and discard the remaining draft. If all proposals pass, take an extra token from the target. The target can score an already proposed sequence in parallel even though it could not have independently sampled those positions without earlier tokens. This distinction is the source of the speed opportunity.

## The method, step by step

The paper calls the target distribution \(p\) and the draft distribution \(q\), both conditional on the same accepted prefix. For a proposed token \(x\), use
\[
a(x)=\min(1,p(x)/q(x)),\qquad
p'(x)=\frac{\max(0,p(x)-q(x))}{\sum_z\max(0,p(z)-q(z))}.
\]

- \(x,z\): vocabulary tokens; \(z\) runs through the normalization sum.
- \(p,q\): target and draft token probabilities after the chosen sampling transformations.
- \(a\): acceptance probability; \(p'\): replacement distribution after rejection.
- The proposed token has positive draft probability, so its acceptance ratio is defined.

Accepted proposal mass is \(q(x)a(x)=\min(p(x),q(x))\). The rejected probability mass is assigned to tokens the draft under-proposed. Together they recover \(p\).

A **toy vocabulary** has target probabilities \((0.2,0.8)\) and draft probabilities \((0.5,0.5)\). A proposal of the first token is accepted with probability 0.4; the second is always accepted. Accepted mass is \((0.2,0.5)\). The remaining mass, 0.3, goes entirely to the second token, restoring \((0.2,0.8)\). Without the replacement correction, the accepted proposals would have the wrong normalized distribution.

The paper also models speed. Under its independent, identically distributed acceptance assumption,
\[
\text{speedup}=\frac{1-\alpha^{\gamma+1}}{(1-\alpha)(1+\gamma c)}.
\]

- \(\alpha\): expected draft acceptance probability.
- \(\gamma\): number of draft tokens proposed in one round.
- \(c\): one draft-step time divided by one target-step time.
- The numerator ratio is the expected committed token count; the denominator includes draft overhead.

In a **toy cost model**, acceptance one-half, two proposals, and draft cost one-tenth give expected committed count \(1+1/2+1/4=1.75\), round cost 1.2 target-step units, and speedup about 1.46. Real acceptance varies with the prefix and task, and target verification time can increase with draft length. Cache rollback must keep only the accepted prefix before starting the next round.

## What they showed (numbers)

Table 2 accelerates T5-XXL, an 11B encoder-decoder model, relative to standard T5X inference. English-to-German translation with T5-small as draft, temperature zero, and seven proposals gives 3.4× speedup with acceptance 0.75. Temperature one gives 2.6× with acceptance 0.62.

A useful controlled comparison changes draft size. T5-large gives greater greedy acceptance, 0.82, but only 1.7× speedup, because drafting costs more. Thus a more accurate draft can be a worse accelerator. The experiment uses batch size one on a TPU v4. Those timings should not be generalized to a different target, batch size, or device.

Tables 3–4 compare measured acceptance and the analytical speed prediction. They help explain the tradeoff rather than establish a hardware-independent guarantee. Kernel parallelism and batch size still determine whether the target's parallel scoring is cheap enough.

## Why it matters and what came after

[Chen's speculative sampling](chen_speculative_sampling_2302.01318.md) independently develops the correction and evaluates Chinchilla. [Pope's inference study](pope_efficiently_scaling_inference_2211.05102.md) explains memory-bound decoding. [PagedAttention](kwon_vllm_pagedattention_2309.06180.md) tackles cache management across requests rather than proposal acceptance.

These mechanisms can complement one another, but their improvements should not be multiplied without measurement: they can shift the bottleneck and compete for memory.

## Where it shows up in this tutorial

[Chapter 25.11](../../tutorial/25_efficient_attention_and_ssms.md#2511-speculative-decoding) implements `speculative_step`, `speculative_output_distribution`, and `speculative_generate` in `code/17_efficient_attention.py`. Chapter 22.11 provides the inference setting. The tutorial distinguishes target-call reduction from measured wall-clock speedup on its small CPU models.

## How to read the paper

Read Algorithm 1 and the acceptance proof before Section 3's speed formula. Then read Table 2 and Appendix A's implementation details. Skip extended lenience experiments initially because they alter the exactness discussion. Compute the two-token corrected distribution by hand.

## Common misreadings

Equal distribution is not identical random text under an arbitrary shared random seed. Greedy equivalence is a separate special case. A draft with higher accuracy can be too slow. Accepting all tokens whose target probability is merely “high” does not preserve the target law.

## ✅ Check yourself (3 questions, answers in italics)

1. Why correct after rejection? *Accepted proposal mass alone does not equal the target distribution.*
2. Can later draft tokens survive an earlier rejection unchanged? *No; their conditioning prefix is no longer valid.*
3. What limits larger draft blocks? *Diminishing accepted-prefix gains and growing draft/verification cost.*
