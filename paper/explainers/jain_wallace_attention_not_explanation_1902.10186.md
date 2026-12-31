# Attention is not Explanation
**Sarthak Jain, Byron C. Wallace, 2019** · arXiv 1902.10186 · `paper/06_interpretability/jain_wallace_attention_not_explanation_1902.10186.pdf`
**Read this when you reach:** Chapter 20 (limits of attention heatmaps) · **Difficulty:** 2/5 · **Time:** ~12 min

## The problem (what was broken before)

Suppose a classifier colors a word brightly because it receives high attention. It is tempting to say that word caused the prediction. But attention weights multiply hidden vectors, and those vectors already contain information from the rest of the sentence. A large weight on one position need not mean that the original word at that position was decisive.

Jain and Wallace test this common explanatory use of attention. Their experiments focus on standard attention-based classification and question-answering setups, including recurrent encoders. They do not establish a universal theorem about every Transformer head. The title states a strong warning about a particular inference: turning a heatmap directly into an explanation of a decision.

## The key idea, in plain words

If attention explains importance, its ranking should bear some relationship to other importance measurements. Also, moving attention to very different positions should usually change the prediction. The authors test both expectations.

They compare attention with gradients and with leaving out individual tokens. A gradient measures local sensitivity to a small change. Leaving one token out tests a larger change but also changes the input itself. Neither is perfect ground truth. Finally, they construct alternative attention distributions that differ greatly while keeping output probabilities nearly unchanged.

## The method, step by step

Run the model and save its attention distribution. Rank tokens by attention, gradient sensitivity, and leave-one-out effects. Compare rankings using Kendall's tau, a statistic that counts agreement versus disagreement in pairwise ordering. Then permute attention or optimize adversarial attention: weights deliberately chosen to challenge the original interpretation while the remaining model is fixed.

The key measurements are
\[
c=\sum_i\alpha_i h_i,\qquad
\mathrm{TVD}(p,q)=\frac12\sum_{k=1}^{|Y|}|p_k-q_k|.
\]

- $c$: context vector passed to the classifier.
- $\alpha_i$: nonnegative attention weight at input position $i$, with weights summing to one.
- $h_i$: encoded hidden vector at position $i$.
- $p,q$: original and perturbed output probability distributions.
- $Y$: set of possible output labels; $k$ indexes a label.
- TVD: total variation distance, a measure of changed probability mass.

The adversarial search seeks attention far from the original distribution, measured using Jensen–Shannon divergence, while restricting TVD. Jensen–Shannon divergence compares two distributions through their average and is zero when they match.

**Teaching example:** let $h_1=h_2=[2,0]$. Attention [0.9,0.1] and [0.1,0.9] both give $c=[2,0]$. Any unchanged downstream classifier returns the same output. This constructed example explains non-uniqueness; it is not a measured dataset result. In a Transformer, the same basic issue applies to $AV$: changing $A$ need not change the useful output if value vectors are redundant.

## What they showed (numbers)

Table 2 measures attention–importance correlation rather than a new benchmark winner. For the SST class-0 examples, gradient correlation is $0.40\pm0.21$ for the bidirectional recurrent encoder, compared with $0.69\pm0.15$ for the averaging encoder. The leave-one-out correlation for the recurrent encoder is $0.34\pm0.20$. For 20 Newsgroups class 0, gradient correlation is $0.08\pm0.15$, versus $0.65\pm0.09$ for the averaging encoder.

The averaging encoder comparison matters: contextual encoding changes what a position represents and how easily attention can be interpreted. These numbers are correlation means and standard deviations, not accuracies.

Figure 1 gives a concrete adversarial example: two visibly different maps both produce the negative-review prediction 0.01. The permutation and adversarial experiments extend the point across examples. They show that alternative maps can exist, not that a trained attention module would naturally produce every alternative.

## Why it matters and what came after

The lasting lesson is to specify what an explanation must establish. A heatmap faithfully records where a module assigned weight. Explaining why the whole model chose an answer is a stronger claim. The subsequent rebuttal proposes model-based controls that preserve more of the original computation. Later circuit studies combine attention inspection with interventions rather than relying on either alone.

Read alongside [The rebuttal](wiegreffe_pinter_attention_not_not_explanation_1908.04626.md), [BERT head measurements](clark_what_does_bert_look_at_1906.04341.md), [IOI interventions](wang_interpretability_in_the_wild_ioi_2211.00593.md).

## Where it shows up in this tutorial

[Chapter 20.13, limits](../../tutorial/20_inside_a_trained_transformer.md#2013-limits-what-these-tools-do-not-tell-you), explicitly summarizes this paper and its rebuttal. `code/13_interpretability.py` supplies attention extraction and `ablate_heads`; Chapter 20.6 explains why interventions also need controls. The tutorial does not reproduce the adversarial attention optimizer or these classification datasets.

## How to read the paper

Read Figure 1 before the technical sections. Then read Section 4.1 and Table 2, paying attention to encoder type and whether the statistic is correlation or predictive performance. Read the counterfactual tests next and the limitations in the discussion last. Skip individual dataset descriptions on the first pass. Compute the equal-hidden-vector example and one TVD between two binary distributions.

## Common misreadings

The paper does not say attention is useless for prediction. It does not prove gradients are the correct explanation. Finding an alternative weighting does not mean the original model ever produces it. Most importantly for this tutorial, do not transfer every result from attention over recurrent hidden states to every internal Transformer circuit without testing the relevant setting.

## ✅ Check yourself (3 questions, answers in italics)

1. Why can different maps give the same answer? *Their weighted hidden-vector sums can contain the same useful information.*
2. Is $0.40$ an accuracy? *No; it is a ranking correlation in Table 2.*
3. What stronger evidence should accompany a heatmap? *A controlled intervention showing how the relevant computation affects the output.*
