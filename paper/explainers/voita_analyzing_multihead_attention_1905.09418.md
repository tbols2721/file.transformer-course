# Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting
**Elena Voita, David Talbot, Fedor Moiseev, Rico Sennrich, Ivan Titov, 2019** · arXiv 1905.09418 · `paper/06_interpretability/voita_analyzing_multihead_attention_1905.09418.pdf`
**Read this when you reach:** Chapter 20 (head importance and ablation) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

Multi-head attention computes several separate weighted sums and combines their outputs. But why does a translation model need all those heads? Looking at an average over heads can hide distinct jobs, while looking at one attractive heatmap can overstate that head's importance.

This paper studies encoder heads in translation models and then removes heads systematically. The encoder reads the source sentence before the decoder generates the translated sentence. The central question is practical and explanatory: which heads matter for translation quality, and do their measurable behaviors tell us why they matter?

## The key idea, in plain words

Some heads have repeatable jobs: look at an adjacent token, follow a grammatical relationship, or attend to a rare word. Many other heads can disappear while translation quality remains close to the original model.

The authors first estimate each head's contribution, then learn gates that turn unnecessary heads off. A gate is a scalar multiplier: an open gate lets the head contribute; a closed gate suppresses it. Rather than decide entirely from pictures, the model pays a penalty for keeping heads and must retain enough computation to translate well.

## The method, step by step

Measure confidence by how concentrated a head's attention is, and relevance using layer-wise relevance propagation, a procedure that distributes a prediction's score backward among contributing components. Inspect the most relevant heads for positional, grammatical, and rare-word patterns.

Then insert a gate into each head and fine-tune with a sparsity objective:
\[
\mathrm{MultiHead}(Q,K,V)=\mathrm{Concat}_i(g_i\,\mathrm{head}_i)W^O,
\qquad L=L_{\mathrm{translation}}+\lambda\sum_i\Pr(g_i\ne0).
\]

- $Q,K,V$: the tutorial's query, key, and value matrices.
- $\mathrm{head}_i$: the attention output of head $i$.
- $g_i$: that head's stochastic, or randomly sampled, gate during training.
- $W^O$: the output projection combining heads.
- $L_{\mathrm{translation}}$: translation training loss.
- $\lambda$: strength of the cost for retained heads.
- $\Pr(g_i\ne0)$: probability the head remains active.

The second expression summarizes the expected head-count penalty. Counting nonzero gates directly would block ordinary differentiation. The paper uses a continuous approximation based on the hard-concrete distribution, whose sampled values can be driven to exact endpoints. At test time gates become keep-or-remove decisions.

**Teaching example:** two head outputs are [2, 0] and [0, 3]. With gates [1, 0], concatenation is [2, 0, 0, 0], before $W^O$ mixes it. Closing a gate removes a writer to the layer output; it does not remove the entire layer because residual connections still carry information forward.

## What they showed (numbers)

The abstract's English–Russian WMT result removes 38 of 48 encoder heads with only a 0.15 BLEU drop. BLEU is a translation score based on overlap with reference translations; higher is better, but comparisons require the same evaluation setup. On OpenSubtitles, keeping only 4 of 48 encoder heads loses 0.25 BLEU.

Table 2 separately prunes all attention types. On WMT the full 48/48/48 encoder/decoder/cross-attention configuration scores 29.6 BLEU. A 14/31/30 configuration scores 29.62 when obtained from the trained model and 29.47 when trained from scratch. At 8/13/15, the scores are 29.06 and 28.56 respectively.

That training comparison is the important ablation: a small configuration discovered by pruning is not necessarily equally easy to learn from scratch. Specialized heads tend to survive longest. This supports their importance under this procedure, rather than proving that every other head has no function.

## Why it matters and what came after

The paper joins descriptions of head behavior to a controlled change in model structure. It motivates testing groups of heads and distinguishes removing components from learning a smaller model. Later circuit work makes a related caution explicit: redundant heads can compensate for one another, so a small single-head effect can hide a large group effect.

Read alongside [BERT heads](clark_what_does_bert_look_at_1906.04341.md), [Induction heads](olsson_induction_heads_2209.11895.md), [IOI circuit](wang_interpretability_in_the_wild_ioi_2211.00593.md).

## Where it shows up in this tutorial

Chapter 20.4 cites Voita when discussing previous-token heads. [Chapter 20.6](../../tutorial/20_inside_a_trained_transformer.md#206-tool-4-ablation) and 20.9 provide the intervention connection. `code/13_interpretability.py` implements `ablate_heads`, including zero and mean ablation. It does not implement learned stochastic gates or the translation pruning experiment; those would require a fine-tuning extension.

## How to read the paper

Read the abstract and the three head categories in Section 5. Next inspect Figure 7 and Table 2, carefully separating encoder-only pruning from pruning all attention types. Read Section 6's gate construction after the goal is clear. Skip the distribution derivation initially. Compute a gated concatenation by hand, then ask which residual paths still operate after a head disappears.

## Common misreadings

Pruning after fine-tuning is not the same experiment as abruptly zeroing a head. A nearly unchanged BLEU score does not prove that all rare cases are unchanged. The smallest successful encoder does not determine the right number of heads for every decoder or task. Confidence, relevance, and grammatical accuracy are different measurements, even if important heads often score well on several.

## ✅ Check yourself (3 questions, answers in italics)

1. What does a gate do? *It multiplies one head's output before heads are combined.*
2. Why use a continuous approximation? *To optimize a head-count penalty with gradients.*
3. Why report training from scratch? *It tests whether the discovered smaller structure can be learned without the original model's training history.*
