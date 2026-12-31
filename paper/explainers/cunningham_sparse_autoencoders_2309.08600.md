# Sparse Autoencoders Find Highly Interpretable Features in Language Models
**Hoagy Cunningham, Aidan Ewart, Logan Riggs, Robert Huben, Lee Sharkey, 2023** · arXiv 2309.08600 · `paper/06_interpretability/cunningham_sparse_autoencoders_2309.08600.pdf`
**Read this when you reach:** Chapter 20 (beyond individual neurons) · **Difficulty:** 4/5 · **Time:** ~12 min

## The problem (what was broken before)

A neuron can activate for several unrelated patterns, making it hard to label with one meaning. Superposition offers a possible explanation: a model may represent more features than it has dimensions, so meaningful directions overlap and need not line up with individual coordinates.

This paper asks whether those directions can be recovered from real language-model activations. It uses a sparse autoencoder, a network trained to reconstruct its input through a hidden representation with few active entries. The language model stays frozen. The new model learns a dictionary of candidate features from its internal vectors without requiring manual feature labels.

## The key idea, in plain words

Replace the fixed coordinate axes with a learned set of directions. For each activation vector, select a small combination of those directions that reconstructs it well. A dictionary can have more directions than the original vector has dimensions; this is overcomplete. The requirement that few directions activate for any one example is what makes the decomposition useful.

The authors evaluate whether the learned features are easier to describe than neurons or other decompositions. They also intervene on features to test whether the finer description corresponds to a finer causal handle on behavior. A readable description is valuable, but it is not by itself proof that the feature decomposition is complete or unique.

## The method, step by step

Collect internal activations $x$ from frozen Pythia language models. Train the paper's tied-weight autoencoder:
\[
c=\mathrm{ReLU}(Mx+b),\quad \hat x=M^\top c,
\qquad L(x)=\|x-\hat x\|_2^2+\alpha\|c\|_1.
\]

- $x$: input activation, width $d_{\mathrm{in}}$; for a residual vector this is $d_{\mathrm{model}}$.
- $M$: learned dictionary matrix with $d_{\mathrm{hid}}$ rows.
- $b$: encoder bias vector.
- $c$: nonnegative feature coefficients.
- $\hat x$: reconstructed activation.
- $d_{\mathrm{hid}}=R d_{\mathrm{in}}$: dictionary width; $R$ is the expansion ratio.
- $\alpha$: strength of the sparsity penalty.
- $\|\cdot\|_2^2$: sum of squared entries.
- $\|c\|_1$: sum of absolute coefficients.

Rows of $M$ are normalized so the model cannot evade the coefficient penalty by enlarging dictionary vectors. Tied weights mean the decoder is the encoder's transpose. This is the specific paper architecture; it should not be silently replaced with every later SAE variant.

**Teaching example:** let dictionary rows be [1,0], [0,1], and [1,1]/$\sqrt2$. If $c=[2,0,0]$, reconstruction is [2,0]. If $c=[0,0,\sqrt2]$, reconstruction is [1,1]. Both use one active feature, although the second feature spans two coordinates. This illustrates why a single coordinate and a single learned feature need not coincide. The coefficients here are chosen to illustrate decoding, not claimed outputs of a trained encoder.

After training, inspect the strongest activating contexts. Use automated interpretation to generate a description and test how well it predicts held-out activations. Then patch selected features while preserving the rest of the activation, including the reconstruction residual, to measure task effects.

## What they showed (numbers)

Table 1 shows the first five layer-1 features and their automated interpretability scores: names 0.33, actions −0.11, “W” contexts 0.55, number “5” contexts 0.57, and legal contexts 0.19. These are scores for how well generated descriptions predict activations, not feature-classification accuracies. The negative score is a useful reminder that not every learned feature receives a successful explanation.

Figure 2 compares 150 features per method against individual coordinates, random directions, principal component analysis, and independent component analysis. Principal components capture high-variance directions; independent components seek statistically independent signals. The learned dictionary scores better on the automated measure. The figure's caption specifies 10 training epochs, $lpha=0.00086$, and $R=2$. Exact mean heights are not quoted because the text extraction does not supply them.

The IOI intervention comparison is the important causal test: dictionary features localize the relevant behavior more finely than broader activation components and PCA directions. This is a finer decomposition for the tested task, not proof of a complete feature inventory.

## Why it matters and what came after

The paper connects the toy superposition hypothesis to a practical method on language models. It supports moving from neuron descriptions to learned feature directions, while requiring both reconstruction checks and behavioral interventions. Its limitations include dependence on sparsity settings and automated interpretation quality. More interpretable on one metric does not automatically mean fully faithful to every computation.

Read alongside [Superposition foundations](elhage_toy_models_superposition_2209.10652.md), [IOI head circuit](wang_interpretability_in_the_wild_ioi_2211.00593.md), [Probe limitations](belinkov_probing_classifiers_survey_2102.12452.md).

## Where it shows up in this tutorial

[Chapter 20.13](../../tutorial/20_inside_a_trained_transformer.md#2013-limits-what-these-tools-do-not-tell-you), explicitly cites Cunningham in the sparse-autoencoder discussion. `code/13_interpretability.py` provides `residual_stream` and `top_contexts`, useful ingredients for collecting and inspecting activations. It does not train an SAE or patch dictionary coefficients. That extension belongs after the chapter's neuron and superposition cautions (my inference).

## How to read the paper

Read Section 2's four equations and Table 1 first. Then inspect Figure 2's baselines and Section 4's feature patching. Read individual-feature case studies before the limitations. Skip training-detail appendices initially. By hand, decode a sparse coefficient vector, compute its squared reconstruction error, and add the coefficient penalty to see why reconstruction and sparsity compete.

## Common misreadings

Sparse means few active coefficients per example, not necessarily few dictionary entries overall. A feature description is a hypothesis tested against activations. An SAE does not guarantee it found the model's unique true features. Replacing an entire activation by an imperfect reconstruction can change behavior through reconstruction error; feature interventions must account for that issue.

## ✅ Check yourself (3 questions, answers in italics)

1. Why normalize dictionary rows? *To stop vector scaling from artificially reducing the sparsity penalty.*
2. What does increasing $lpha$ encourage? *Smaller or fewer active coefficients, potentially at a reconstruction cost.*
3. Why intervene after interpreting? *To test whether a readable feature also affects the behavior of interest.*
