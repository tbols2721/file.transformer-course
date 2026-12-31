# microgpt
**Andrej Karpathy, 2026-02-12** · [source](https://karpathy.github.io/2026/02/12/microgpt/) · HTML original (web only); local print/status: [essay shelf](../README.md)
**Read this when you reach:** [Chapter 19](../../tutorial/19_build_a_modern_gpt.md) · **Difficulty:** 2/5 · **Time:** ~10 min

> Added curriculum explanation; source claims are attributed, and proposed exercises are editorial.

## The problem (what was broken before)

Modern language-model repositories mix a small set of mathematical ideas with substantial engineering. That makes it difficult for a learner to see which parts are necessary for learning and which parts make the same computation efficient. The microgpt essay isolates a complete training and generation path in dependency-free Python.

This is the qualifying newer essay found in the requested blog indexes, dated February 12, 2026. Its place on the research-craft shelf comes from its method of explanation: remove infrastructure until the causal chain from examples to gradients to generated output is visible.

## The key idea, in plain words

Build the whole mechanism with scalar operations and an automatic-differentiation object, then explain the efficiency gap to larger systems. A dataset becomes tokens, tokens enter a Transformer, predictions receive a loss, backpropagation computes derivatives, and an optimizer updates parameters. Generation uses the resulting distribution to sample a new sequence.

The small implementation is a conceptual reference. It is not a claim that pure Python scalar arithmetic is competitive training infrastructure. Understanding that distinction helps a researcher use a tiny model to test semantics while using tensor libraries and accelerators for larger experiments.

## The method, step by step

Follow the article's data preparation and tokenization before reading the model. Identify the boundary token and what counts as one training document. Then inspect the scalar value class: forward arithmetic records the local relationships needed to accumulate gradients backward through the computation.

Trace embeddings, attention, the feed-forward computation, and residual connections. Locate where a token can use earlier context and where computation acts only on the current position. Connect the predicted next-token probability to the loss and the parameter update.

Finally, inspect sampling. The trained model is reused, but observed next tokens are replaced by samples from its predictions. Tutorial adaptation: compare this transition with Chapter 19's generate method and KV-cache tests. Keep mathematical equivalence separate from whether the implementations use identical architecture choices.

## What they measured (and what they did not)

The article presents a compact educational implementation, a names dataset, a training trace, and generated names. Its claim concerns how little machinery is needed to express the algorithm. It does not establish a benchmark for assistant quality or an estimate of how production systems scale from this exact program.

The post's minimal line-count framing should not become the main learning metric. A learner who can explain the state, loss, gradient accumulation, and sampling process has gained more than a learner who merely runs a short file. No new microgpt training result is claimed in this explainer; source demonstrations are explicitly distinguished from the CPU runs in the repository shelf.

## What to take away

Use the minimal program as an executable explanation of dependencies. If you remove the optimizer, learning disappears; if you remove past-context access, the sequence model changes; if you remove sampling, generation becomes a different procedure. These interventions give you precise questions to ask about a larger implementation.

Do not transfer architecture details by name alone. The program's simplifications differ from the modern GPT in Chapter 19 and from the current nanochat model. Compare actual normalization, positional information, activation, and parameter-sharing choices. That comparison is a useful antidote to assuming that all programs called GPT implement the same computation.

## Where it connects

[Chapter 19](../../tutorial/19_build_a_modern_gpt.md) provides the tensor implementation and practical training loop. [Chapter 15](../../tutorial/15_backprop_by_hand.md) explains the derivative foundation. [The Hacker's guide](karpathy_hacker.md) gives historical context for the scalar-gate teaching style.

The [nanochat companion](https://github.com/karpathy) shows the later engineering layers: tokenizer artifacts, distributed training, evaluation, post-training, and inference. Read that progression as an increase in operational scope rather than evidence that the small example is obsolete.

## Questions to ask yourself

Which part of attention allows information from earlier positions to affect the current prediction? Identify the stored keys and values and how the query selects among them. Which parts act locally on the current representation?

Why can the same trained model be used for both teacher-forced evaluation and sampling? Its output remains a next-token distribution; what changes is the source of the next input token. That change can make errors accumulate during generation even when local predictions look reasonable.

## One thing to try

Draw an artifact map from raw names to one generated name, labeling each transformation and whether it uses learned parameters. Add the backward path from loss to a single reused parameter. Predict where gradient contributions must accumulate.

Then compare one design choice with Chapter 19 and write a proposed equivalence test for a component whose mathematics should match. State the shapes, inputs, tolerance policy, and scope of the claim. If architecture choices differ, describe the difference instead of forcing an equality test. This editorial exercise uses minimalism to produce a checkable explanation rather than a performance claim.
