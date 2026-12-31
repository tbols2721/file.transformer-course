# What Does BERT Look At? An Analysis of BERT's Attention
**Kevin Clark, Urvashi Khandelwal, Omer Levy, Christopher D. Manning, 2019** · arXiv 1906.04341 · `paper/06_interpretability/clark_what_does_bert_look_at_1906.04341.pdf`
**Read this when you reach:** Chapter 20 (attention heatmaps and head detectors) · **Difficulty:** 2/5 · **Time:** ~12 min

## The problem (what was broken before)

BERT is an encoder Transformer: its tokens can attend to both earlier and later tokens. Its pretraining teaches it to predict hidden words, but does that also teach it grammar? A successful prediction alone does not tell us which internal parts learned which relationships.

Earlier studies often inspected hidden vectors with a separate classifier. This paper instead inspects attention maps, the matrices of weights assigned between token positions. A colorful example can suggest a pattern, but the pattern needs measurement across many sentences. The authors ask whether particular heads consistently track nearby words, special tokens, grammatical links, or repeated references to the same entity.

## The key idea, in plain words

Treat a head as a candidate relationship finder. For each word, take the word receiving its largest attention weight and compare that choice with a human annotation. A dependency is a grammatical link between a dependent word and its governing word: in “the dog,” the determiner “the” depends on “dog.” Coreference means two expressions refer to the same thing, such as “Mary” and “she.”

Different heads can specialize in different links. The paper also finds heads that attend to separator tokens rather than useful content. That behavior is a reminder that a softmax must put its weight somewhere, even when a head has little useful work to do.

## The method, step by step

First, collect attention from a pretrained BERT model. Average attention by relative position and by token type. Next, evaluate grammatical links separately; an overall average could hide specialization. Finally, combine heads in a trained probe, a classifier used to measure what their outputs make recoverable.

For one head, the relationship prediction and accuracy are
\[
\hat j(i)=\arg\max_j A_{ij},\qquad
\mathrm{accuracy}=\frac{1}{N}\sum_{i=1}^{N}\mathbf1[\hat j(i)=j^*(i)].
\]

- $A_{ij}$: attention from word $i$ to word $j$, derived from the tutorial's $QK^\top$ scores and softmax.
- $\hat j(i)$: the head's predicted partner for word $i$.
- $j^*(i)$: the annotated correct partner.
- $N$: number of evaluated relationships.
- $\mathbf1$: one when its condition holds, zero otherwise.

This is a compact statement of the evaluation, not a new model-training equation. Wordpieces, the subword tokens used by BERT, need aggregation before word-level comparisons. Some relationships also require reversing the direction of evaluation.

**Teaching example:** if a determiner's attention to [“the”, “dog”, “ran”] is [0.1, 0.8, 0.1], the predicted partner is “dog.” One correct link is evidence about this example; it is not evidence that this head understands every grammatical construction. A fixed-offset baseline always selects, for example, the next word without examining content.

## What they showed (numbers)

Table 1 reports 94.3% determiner-link accuracy versus 51.7% for the best fixed-offset baseline, and 86.8% direct-object accuracy versus 40.0%. Preposition-object links reach 76.3% versus 34.6%. These are the best heads for individual relations, not one head's performance on all relations.

Indeed, the best individual head gets only 34.5 unlabeled attachment score, the percentage of words assigned the correct governing word regardless of relation label, compared with 26.3 for a right-branching baseline, which assigns each word to the word immediately to its right. Specialized success therefore does not make one head a complete parser.

The important diagnostic intervention appears in the separator analysis: gradients with respect to separator attention become small in later layers, supporting the interpretation that attending there can function as a no-op. This is a sensitivity test, not a full proof that deleting those heads preserves all behavior.

## Why it matters and what came after

The contribution is a measurable vocabulary for head behavior. It separates “looks at the previous token” from “follows a grammatical relation,” and encourages evaluating patterns over a dataset. It complements later causal work, which asks whether those patterns actually affect outputs. Applying the same detector idea to GPT-2 is useful, but BERT's bidirectional training and GPT-2's causal mask differ.

Read alongside [Head pruning](voita_analyzing_multihead_attention_1905.09418.md), [Attention caution](jain_wallace_attention_not_explanation_1902.10186.md), [IOI circuit](wang_interpretability_in_the_wild_ioi_2211.00593.md).

## Where it shows up in this tutorial

[Chapter 20.4, head-type detectors](../../tutorial/20_inside_a_trained_transformer.md#204-tool-2-head-type-detectors), explicitly cites Clark for previous-token and separator behavior. `code/13_interpretability.py` supplies `get_attentions`, `prev_token_score`, and `first_token_score`. Chapter 20.3 displays patterns; these detectors make their interpretation testable. The code studies GPT-2, rather than reproducing the BERT dependency evaluation.

## How to read the paper

Read the abstract, Section 3's positional and separator analyses, Figure 5's linguistic examples, then Table 1. Read the coreference section after understanding why a fixed-offset baseline matters. Save the combined probe and clustering details for a second pass. By hand, turn a short attention row into an argmax prediction, then compare it with the grammatical partner and the next-word baseline.

## Common misreadings

A head tracking a grammatical link does not establish that the model uses that link for its final decision. A high score on one relation does not imply high scores on every relation. Separator attention is not automatically wasted computation: it may be a learned way to avoid adding content. Finally, the paper's head numbering should not be copied blindly into code with a different indexing convention.

## ✅ Check yourself (3 questions, answers in italics)

1. What does 94.3% measure? *The best head's determiner-link accuracy in the paper's evaluation.*
2. Why compare with fixed offsets? *Nearby words can create high scores without content-sensitive syntax.*
3. Does a heatmap establish causal importance? *No; that requires an intervention and an appropriate control.*
