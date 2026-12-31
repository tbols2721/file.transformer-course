# Locating and Editing Factual Associations in GPT
**Kevin Meng, David Bau, Alex Andonian, Yonatan Belinkov, 2022** · arXiv 2202.05262 · `paper/06_interpretability/meng_rome_2202.05262.pdf`
**Read this when you reach:** Chapter 20 (causal tracing as a step beyond ablation) · **Difficulty:** 5/5 · **Time:** ~12 min

## The problem (what was broken before)

A language model can complete “The Eiffel Tower is located in …” with a factual association. Where does that association influence the computation, and can it be changed without broadly damaging other predictions? Ordinary fine-tuning may change many behaviors, while a successful edit on one wording may fail on a paraphrase.

The paper combines localization with editing. Causal tracing asks which hidden states restore a prediction after the input is disrupted. Rank-One Model Editing, or ROME, changes a selected FFN output matrix. The work concerns model associations, which can be true or false; inserting a new association does not validate it as a real-world fact.

## The key idea, in plain words

First create a damaged run by adding noise to the subject's input representation. Then restore selected internal states from a clean run and measure whether the correct answer returns. Restoration near a middle-layer FFN at the final subject token is especially influential in the studied models.

Treat the FFN output projection as a memory mapping a key to a value. Choose a key representing the subject and a desired value that makes the new answer likely. Then add the smallest structured update consistent with inserting that association while preserving other observed keys. Rank one means the update is an outer product of two vectors.

## The method, step by step

Causal tracing narrows the location. The editing procedure then averages subject-key activations across contexts, optimizes a target value with a preservation term, and inserts it through a closed-form update:
\[
\hat W=W+\Lambda(C^{-1}k_*)^\top,\qquad
\Lambda=\frac{v_*-Wk_*}{(C^{-1}k_*)^\top k_*}.
\]

- $W$: original FFN output projection.
- $\hat W$: edited projection.
- $k_*$: selected subject key, the activation after the FFN nonlinearity.
- $v_*$: desired output value, optimized to favor the new association.
- $C=KK^\top$: estimated uncentered key covariance, capturing typical key directions.
- $K$: matrix of sampled keys; unrelated to attention's sequence key matrix.
- $\Lambda$: scaled error vector for the desired key–value mapping.
- $\top$: transpose.

For the tutorial's FFN, the key has width $d_{\mathrm{ff}}$ and the value width $d_{\mathrm{model}}$. The display follows the paper's column-vector convention, so $W$ maps the former into the latter. A row-vector implementation transposes the stored matrices. The preservation weighting through $C$ matters; blindly treating every direction equally is a different update.

**Teaching example:** let $C=I$, $W=I$, $k_*=[1,0]^\top$, and $v_*=[2,0]^\top$. The current value is [1,0], the denominator is one, and $\Lambda=[1,0]^\top$. The update adds one only to the first diagonal entry. Thus $\hat Wk_*=v_*$ while the perpendicular key [0,1] is unchanged. Real keys overlap, so real edits cannot promise this perfect separation.

The target value is optimized using output probabilities and a KL penalty intended to limit changes to other statements about the subject. That optimization identifies the value; the subsequent matrix update changes the model.

## What they showed (numbers)

Table 4's CounterFact results on GPT-2 XL show ROME's aggregate score 89.2, compared with 65.1 for ordinary fine-tuning and 57.9 for MEND, a learned editing method. ROME's efficacy success is 100.0%, paraphrase success 96.4%, and neighborhood success 75.4%. Fine-tuning reaches 100.0%, 87.9%, and 40.4% respectively. Neighborhood prompts test related facts that should remain unchanged.

On GPT-J, ROME's aggregate score is 91.5 versus fine-tuning's 25.5. ROME's neighborhood success is 78.9%, while fine-tuning's is 10.3%. These figures show why edit success alone is insufficient.

Table 1's separate zsRE benchmark reports ROME efficacy 99.8 and paraphrase accuracy 88.1; MEND trained for zsRE gets 99.4 and 99.3. ROME is not best on every column or benchmark. The editing-layer experiments matter most mechanistically: editing in the middle-layer region identified by tracing supports better behavior than arbitrary placement. The interpretation remains conditional on these models and interventions.

## Why it matters and what came after

ROME connects FFN memory language with a concrete causal and algebraic procedure. It shows that focused changes can generalize across phrasing while preserving many nearby associations better than unrestricted fine-tuning. It also exposes evaluation requirements: efficacy, paraphrases, neighboring facts, and fluent generation must be checked together. Successful editing does not imply that every fact exists in one isolated slot.

Read alongside [FFN memories](geva_ffn_key_value_memories_2012.14913.md), [IOI patching](wang_interpretability_in_the_wild_ioi_2211.00593.md), [Tuned lens](belrose_tuned_lens_2303.08112.md).

## Where it shows up in this tutorial

[Chapter 20.6](../../tutorial/20_inside_a_trained_transformer.md#206-tool-4-ablation), cites Meng for activation patching. Chapter 20.12 and Chapter 8.11 supply the FFN memory connection. `code/13_interpretability.py` offers `ablate_heads` as a place to add patching; it does not implement causal tracing with subject noise or ROME's weight editor. A full editing lab would belong after those sections (my inference).

## How to read the paper

Read the causal-tracing overview and Figure 1, then the three editing steps in Section 3.1. Inspect Table 4 before diving into the derivation. Read Appendix A only after you can multiply the update by $k_*$ and see why the constraint holds. Compute the identity-covariance example by hand, then imagine two nonorthogonal keys to understand possible collateral changes.

## Common misreadings

Restoring a state is not the same as proving all information is stored exclusively there. A factual association is not necessarily a verified fact. A rank-one edit is small in algebraic rank, not guaranteed small in every behavioral effect. Efficacy on one wording is not enough; generalization and preservation must also be measured.

## ✅ Check yourself (3 questions, answers in italics)

1. What does causal tracing restore? *Clean internal states in a run whose subject representation was corrupted.*
2. Why is the update rank one? *It is an outer product of two vectors.*
3. Why evaluate neighborhood prompts? *To detect unintended changes to related associations.*
