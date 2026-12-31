# Accelerating Large Language Model Decoding with Speculative Sampling
**Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper, 2023** · arXiv 2302.01318 · `paper/05_efficiency_and_systems/chen_speculative_sampling_2302.01318.pdf`
**Read this when you reach:** Chapter 25 (verify exact speculative sampling and its distributed cost) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

Large language-model generation repeatedly loads parameters and cached attention state to produce the next token. At small batches, the limited rate of data transfer can constrain generation more than the number of arithmetic operations. Splitting a model over devices also introduces communication delays.

A small model could cheaply propose a continuation, but its distribution differs from the target's. Chen and colleagues study how to use those proposals without substituting the small model's behavior for the target's. They also examine a practical issue: a draft that is small in parameter count may still be too slow on the target's distributed hardware.

## The key idea, in plain words

Draft a short continuation, ask the target to score it in one parallel pass, and accept a prefix using modified rejection sampling. Rejection sampling is a method that accepts or rejects proposals so the retained results follow a desired distribution. Here the rejected mass is handled with an explicit residual distribution.

The method is lossless within numerical precision in the sense of preserving the target's sampling law. It does not avoid all target computation, and it can do additional arithmetic on draft tokens that later get discarded. Its advantage is fewer serial target calls and better use of available parallel work.

## The method, step by step

Be careful with notation: this paper uses \(p\) for the draft and \(q\) for the target, the reverse of Leviathan's paper. At the same accepted prefix,
\[
a(x)=\min(1,q(x)/p(x)),\qquad
r(x)=\frac{(q(x)-p(x))_+}{\sum_z(q(z)-p(z))_+}.
\]

- \(x,z\): vocabulary tokens; \(z\) indexes the normalizing sum.
- \(p,q\): draft and target conditional probabilities.
- \(a\): acceptance probability; \(r\): normalized replacement law.
- \((v)_+=\max(0,v)\): positive part, clipping negative differences to zero.

Algorithm 2 drafts \(K\) tokens sequentially, then computes \(K+1\) target probability vectors. Here \(K\) is lookahead length, not an attention key matrix. Check proposals left to right. Stop at the first rejection and sample from \(r\). If all proposals are accepted, sample one extra token from the final target vector. The prefix must match for both models at each check.

A **toy calculation** uses draft probabilities \((0.6,0.4)\) and target probabilities \((0.3,0.7)\). The first token is accepted with probability one-half; the second is always accepted. Accepted masses are \((0.3,0.4)\), leaving 0.3 replacement mass entirely on the second token. The final distribution is exactly \((0.3,0.7)\).

For nucleus sampling, keep the smallest set of high-probability tokens whose cumulative mass reaches the chosen threshold, then renormalize. Temperature rescales logits before softmax. Apply the actual sampling transformations consistently before using the ratio and residual; raw untransformed probabilities are generally not the desired sampling law.

A minimal one-position illustration is:

```python
# p: draft probabilities; q: target probabilities
x = sample(p)
if uniform() < min(1.0, q[x] / p[x]):
    return x
residual = maximum(q - p, 0.0)
return sample(residual / residual.sum())
```

`sample` draws a categorical token; `uniform` draws a number between zero and one. The full algorithm repeats this logic along the drafted prefix and manages both models' caches.

The paper favors a shallow, wide draft on its distributed setup. “Shallow” means fewer layers; “wide” means larger representations per layer. Fewer sequential layers can reduce communication overhead, so parameter count alone is insufficient for draft selection.

## What they showed (numbers)

Table 1 uses Chinchilla-70B, batch size one, and lookahead four. XSum nucleus sampling takes 14.1 ms/token ordinarily and 7.52 ms/token speculatively, a 1.92× speedup. ROUGE-2, an overlap measure for summary word pairs, is 0.112 versus 0.114.

For greedy XSum, token time falls to 7.00 ms, a 2.01× speedup. HumanEval nucleus sampling falls to 5.73 ms, a 2.46× speedup; the listed task result is 45.1% versus 47.0%. Those small result differences are empirical samples, not evidence that the correction intentionally improves the target distribution.

The key sensitivity study varies lookahead length and observes task-dependent acceptance and total time. Larger lookahead is not automatically better. The distributed comparison notes a Chinchilla-optimal 7B model takes 5 ms/token on four TPU v4s but becomes slower on sixteen. That observation motivates changing draft shape rather than choosing solely by model size.

## Why it matters and what came after

[Leviathan's speculative decoding](leviathan_speculative_decoding_2211.17192.md) supplies a complementary analysis and T5 experiments. [Chinchilla](hoffmann_chinchilla_2203.15556.md) explains the target model's training context. [Pope's inference study](pope_efficiently_scaling_inference_2211.05102.md) develops the distributed inference tradeoffs.

The contribution is both a probability correction and an execution strategy. Understanding only one half makes it easy either to write a biased sampler or to build an exact sampler that is slower than ordinary generation.

## Where it shows up in this tutorial

[Chapter 25.11](../../tutorial/25_efficient_attention_and_ssms.md#2511-speculative-decoding) implements the acceptance mechanism in `code/17_efficient_attention.py`. Its `p_draft` and `p_target` variable names make roles explicit, so map those roles rather than copying letter names from another paper. The lab experiments use much smaller models and report target calls separately from time.

## How to read the paper

Read Algorithms 1–2, the losslessness proof, and Table 1. Then read the draft-model and lookahead discussions. Skip benchmark hyperparameter appendices initially. Compute accepted mass plus residual mass over a tiny vocabulary, checking every probability sums correctly.

## Common misreadings

“Lossless” refers to the output distribution within numerics, not recovering the same random sample under arbitrary seeds. Extra proposed tokens still require target scoring. The draft must use the same token vocabulary for this simple tokenwise algorithm. Swapping the letters without swapping their roles breaks the acceptance rule.

## ✅ Check yourself (3 questions, answers in italics)

1. Which model is \(q\) here? *The target.*
2. What happens after all draft tokens pass? *Draw one additional token from the target.*
3. Why can a wider, shallower draft help? *Its execution can reduce sequential communication overhead on the chosen devices.*
