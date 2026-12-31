# Eliciting Latent Predictions from Transformers with the Tuned Lens
**Nora Belrose, Igor Ostrovsky, Lev McKinney, Zach Furman, Logan Smith, Danny Halawi, Stella Biderman, Jacob Steinhardt, 2023 (PDF revised 2025)** · arXiv 2303.08112 · `paper/06_interpretability/belrose_tuned_lens_2303.08112.pdf`
**Read this when you reach:** Chapter 20 (understanding and improving the logit lens) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

The logit lens applies the model's final vocabulary decoder to intermediate hidden vectors. This lets us watch possible next-token predictions form across layers. But the final decoder was trained to read final-layer vectors, not every earlier representation. Early vectors can encode useful information in a form the decoder reads badly.

The paper finds that the logit lens can be brittle, strongly biased toward certain tokens, or uninformative for some model families. Its solution is to train a small translator for each layer while freezing the language model. The library PDF is version 6, dated November 2025; the original arXiv identifier dates to 2023, so the explainer reports the supplied revision's results.

## The key idea, in plain words

Imagine several layers expressing useful information in different coordinate systems. Rather than demand that the final reader understand each system directly, learn a conversion into a form it can decode. An affine map is a matrix multiplication followed by an added bias vector. It is more flexible than a pure rotation but simpler than a new deep network.

Each translator produces a vocabulary distribution from an intermediate state. The sequence of distributions is a prediction trajectory. It is a measurement of information recoverable through trained translators, not a literal transcript of conscious beliefs or an exact forecast of later computation.

## The method, step by step

Collect hidden vectors and final output distributions from a frozen model. For each layer train an affine translator before the existing final normalization and unembedding. The unembedding is the matrix that maps a hidden vector to one score per vocabulary token.
\[
q_l=\mathrm{softmax}\!\left(\mathrm{LayerNorm}(A_lh_l+b_l)W_U\right),
\quad L_l=\mathbb E[D_{\mathrm{KL}}(p\|q_l)].
\]

- $h_l$: hidden vector at layer $l$, width $d_{\mathrm{model}}$.
- $A_l,b_l$: that layer's learned matrix and bias.
- $W_U$: frozen output unembedding.
- $q_l$: tuned-lens vocabulary distribution.
- $p$: frozen model's final vocabulary distribution on the same input.
- $D_{\mathrm{KL}}$: Kullback–Leibler divergence, $\sum_v p_v\log(p_v/q_{l,v})$.
- $\mathbb E$: average over training examples; $v$ indexes vocabulary tokens.

The paper's Equation 8 states the translator as an input to the logit lens; the display above includes the softmax to make its distribution explicit. Training matches the model's final distribution, not a hand-assigned grammatical label. The original logit lens corresponds to no learned translation.

**Teaching example:** ignoring normalization just to isolate translation, suppose $h=[2,1]$ and the final reader expects [1,2]. A matrix swapping the coordinates gives the expected vector. With an identity toy unembedding, the uncorrected softmax favors token one, while the corrected softmax favors token two. This constructed example shows why failure of an untuned decoder need not mean absent information.

The authors also intervene on directions identified by the lens to test whether they affect the model itself. This addresses the familiar probe concern: a decoder might exploit information that later model computation does not use.

## What they showed (numbers)

The models studied reach 20 billion parameters. For GPT-Neo-2.7B, the logit lens's marginal-distribution bias is around 4–5 bits for most layers. This is a divergence measurement, not token error rate. Figure 1 illustrates how the tuned lens produces interpretable predictions earlier than the untuned lens.

Table 1 evaluates prompt-injection detection on Pythia 12B. A prompt injection is input designed to redirect the model away from its intended task. For BoolQ, the tuned lens with a local-outlier-factor detector, which flags examples unlike their nearby training examples, gets AUROC 1.00 versus 0.61 for the logit lens with that detector. AUROC measures ranking quality for distinguishing normal and injected prompts; one is ideal and chance is one-half. On SciQ, however, the same tuned detector gets 0.64 versus 0.70 for the logit lens. The tuned method does not win everywhere.

For interpreting internal computation, I would prioritize the translator and causal-direction comparisons over the detection application (my inference). Ablating important lens directions and comparing their effects with model effects supplies evidence of shared features, while remaining a targeted experimental test.

## Why it matters and what came after

The tuned lens improves a simple visualization by acknowledging representation changes across depth. It connects layer-by-layer decoding with probe methodology and causal checks. Its learned translators require training data and introduce their own estimation error, so a trajectory is still an instrument that needs validation. The detection experiments show one use of that instrument, not a general prompt-injection defense.

Read alongside [Probe cautions](belinkov_probing_classifiers_survey_2102.12452.md), [FFN memories](geva_ffn_key_value_memories_2012.14913.md), [ROME tracing](meng_rome_2202.05262.md).

## Where it shows up in this tutorial

[Chapter 20.5, the logit lens](../../tutorial/20_inside_a_trained_transformer.md#205-tool-3-the-logit-lens), explicitly cites Belrose and explains its affine correction. `code/13_interpretability.py` implements `residual_stream` and `logit_lens`. It implements the untuned baseline, not learned translators. A tuned-lens extension belongs directly after that section and should train with the language model frozen (my inference about tutorial placement).

## How to read the paper

Start with Figure 1, then the failure analysis in Section 2 and the translator in Section 3. Read the causal experiments before treating decoded predictions as model mechanisms. Read Table 1 with its detector columns separately; the same lens can behave differently under different detectors. Save the causal-basis optimization for later. Compute a coordinate-swap example and a small KL divergence by hand.

## Common misreadings

Early-layer gibberish under the logit lens does not prove an early layer knows nothing. The tuned lens does not alter the original model's answers. High detection AUROC on one attack setup does not establish broad attack robustness. A prediction trajectory is a trained interpretation of vectors, not guaranteed evidence that the network explicitly represents every displayed token as an internal candidate.

## ✅ Check yourself (3 questions, answers in italics)

1. Which parameters are trained? *The per-layer affine translators; the language model stays frozen.*
2. What is the training target? *The model's final output distribution.*
3. Why include causal experiments? *To check whether lens-visible directions also affect the model's computation.*
