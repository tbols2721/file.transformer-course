# In-context Learning and Induction Heads
**Catherine Olsson, Nelson Elhage, Neel Nanda, Nicholas Learner, Nova DasSarma, Tom Henighan, Ben Mann, Amanda Askell, Yuntao Bai, Anna Chen, Tom Conerly, Dawn Drain, Deep Ganguli, Zac Hatfield-Dodds, Danny Hernandez, Scott Johnston, Andy Jones, Jackson Kernion, Liane Lovitt, Kamal Ndousse, Dario Amodei, Tom Brown, Jack Clark, Jared Kaplan, Sam McCandlish, Chris Olah, 2022** · arXiv 2209.11895 · `paper/06_interpretability/olsson_induction_heads_2209.11895.pdf`
**Read this when you reach:** Chapter 20 (repeated-token copying and its ablation) · **Difficulty:** 4/5 · **Time:** ~12 min

## The problem (what was broken before)

A language model often predicts later tokens better than earlier ones because the current context supplies useful patterns. This is in-context learning: behavior improves using the prompt without changing model weights. But what internal computation could create it?

This paper studies induction heads, attention heads that complete patterns like “A B … A” by predicting “B.” Its central hypothesis is ambitious: such heads may explain much of in-context learning. The evidence is deliberately separated by model type. Small attention-only models receive strong causal tests; larger models with FFNs receive mainly correlational evidence.

## The key idea, in plain words

The head should look at the token after an earlier match, rather than at the match itself. For “A B … A,” the final A needs information from B. A previous-token head can first write information about A into B's representation. A later head then matches its current A query against the A information now present at B, and copies B's token information toward the output.

A circuit is a set of components whose interactions implement a behavior. Here the circuit joins a previous-token writer with a later matching-and-copying head. The familiar attention equation stays unchanged; training discovers parameters that make this pattern useful.

## The method, step by step

Identify heads that match prefixes and increase the output score of attended tokens. Test them on repeated random sequences so ordinary language associations cannot explain success. Track when their behavior appears during training. Finally, remove heads and measure the loss of the in-context advantage.
\[
[A][B]\ldots[A]\longrightarrow[B],\qquad
\mathrm{ICL}=\mathbb E[\ell_{50}-\ell_{500}].
\]

- $A,B$: token identities in the schematic copying pattern, not attention matrices.
- $\ell_t$: next-token cross-entropy loss at token position $t$.
- $50,500$: the positions used for the paper's in-context-learning measurement.
- $\mathbb E$: averaging over evaluated sequences.
- ICL: improvement in prediction loss later in context; positive means later prediction is easier.

The schematic is the paper's central algorithm, while the second expression states its operational learning score. Head computation still uses the tutorial's $Q,K,V,d_k$. The key complication is composition: an earlier head modifies the representation from which a later head constructs its keys.

**Teaching example:** in [A, B, C, A], the final A should attend to position B, whose earlier prefix is A. If it instead attends to the first A and copies A, it fails the induction rule. This is why a diagonal offset matters in the repeated-token detector. In implementation terms:
```python
# Schematic, with zero-based positions:
for j in range(1, current):
    if tokens[j - 1] == tokens[current]:
        candidate_next_token = tokens[j]
```
This loop expresses the behavioral pattern; a trained head implements a soft, parallel version through matrix multiplication, not this Python search.

## What they showed (numbers)

The paper's training analysis finds a transition at roughly 2.5–5 billion tokens. Before it, the in-context score is below 0.15 nats; afterward it is roughly 0.4 nats in the models described. A nat is a loss unit using natural logarithms. These are observed ranges, not a universal training threshold.

The large-model example table reports a literal-copying head at layer depth 21/40 with copying score 0.89 and prefix-matching score 0.75. A translation example at 7/40 scores 0.20 and 0.85; a pattern-matching example at 8/40 scores 0.69 and 0.94. These are selected examples with the paper's specialized scores, not benchmark translation accuracies.

The decisive ablation evidence comes from small attention-only models: removing induction heads damages in-context learning. Larger-model training co-occurrence is weaker evidence because other mechanisms may develop simultaneously. There is no single main benchmark table showing that induction accounts for all capabilities.

## Why it matters and what came after

The paper supplies a concrete algorithm that connects head composition to a learning phenomenon. It also models good epistemic discipline: distinguish a mechanism established in a small setting from a hypothesis about a larger setting. Subsequent natural-language circuit studies use induction-like components among several interacting head classes.

Read alongside [IOI circuit](wang_interpretability_in_the_wild_ioi_2211.00593.md), [Head pruning](voita_analyzing_multihead_attention_1905.09418.md), [Superposition](elhage_toy_models_superposition_2209.10652.md).

## Where it shows up in this tutorial

[Chapter 20.8](../../tutorial/20_inside_a_trained_transformer.md#208-induction-heads-a-two-head-circuit-for-copying), explains the two-head circuit. Chapter 20.9 tests copying ablations, and 20.11 discusses the absence of induction behavior in its briefly trained tiny GPT. `code/13_interpretability.py` provides `induction_score` and `ablate_heads`. These tutorial results are separate from the paper's training-transition numbers.

## How to read the paper

Read the abstract and Key Concepts, then the evidence-strength tables. Study the phase-change figures and small-model ablations before the large-model anecdotal examples. Save the detailed weight analysis for a second pass. By hand, mark which position each head must read in [A, B, C, A], and explain why previous-token information belongs at B.

## Common misreadings

In-context learning here is measured using loss across token positions; it is broader and differently measured than one few-shot task's accuracy. A head that attends to repeated tokens is not necessarily an induction head unless it also performs the right copying behavior. The paper does not causally prove its majority hypothesis for all large models.

## ✅ Check yourself (3 questions, answers in italics)

1. Which earlier position supplies B? *The token after the earlier A.*
2. Do prompt examples update weights? *No; the computation changes through context.*
3. Where is causal evidence strongest? *In the small attention-only models tested with interventions.*
