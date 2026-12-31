# Toy Models of Superposition
**Nelson Elhage, Tristan Hume, Catherine Olsson, Nicholas Schiefer, Tom Henighan, Shauna Kravec, Zac Hatfield-Dodds, Robert Lasenby, Dawn Drain, Carol Chen, Roger Grosse, Sam McCandlish, Jared Kaplan, Dario Amodei, Martin Wattenberg, Christopher Olah, 2022** · arXiv 2209.10652 · `paper/06_interpretability/elhage_toy_models_superposition_2209.10652.pdf`
**Read this when you reach:** Chapter 17 (directions and subspaces, then Chapter 20 neuron interpretation) · **Difficulty:** 4/5 · **Time:** ~12 min

## The problem (what was broken before)

It would be convenient if every neuron represented one concept. In practice, a neuron may respond to several unrelated patterns. This is polysemanticity: one measured unit appears to have multiple meanings. Why would training produce such confusing representations?

The paper studies deliberately tiny networks with known input features. A feature here is an independently controlled property in synthetic data, not a meaning inferred from a real-language neuron. The model compresses those features into a smaller vector and reconstructs them. Because the ground truth is known, the authors can examine exactly how many features are represented and how their directions interfere.

## The key idea, in plain words

A vector space has only as many mutually perpendicular directions as dimensions, but it has many more possible nonperpendicular directions. If features rarely activate together, a network can reuse dimensions by assigning them overlapping directions. This is superposition: representing more features than dimensions through overlapping encodings.

The cost is interference. A signal for one feature can partly resemble another. A nonlinear filter such as ReLU, which removes negative values, can reject some interference. Sparse inputs, meaning most features are zero on each example, make this tradeoff favorable in the toy setting. Sparsity describes activation frequency here, not a matrix full of permanently zero weights.

## The method, step by step

Sample nonnegative features with independently controlled activation frequencies and importance weights. Train a bottleneck model, a network whose hidden vector has fewer dimensions than its input, to reconstruct them. Compare a linear decoder with one followed by ReLU:
\[
h=Wx,\qquad x'=\mathrm{ReLU}(W^\top h+b),
\quad L=\sum_x\sum_i I_i(x_i-x'_i)^2.
\]

- $x\in\mathbb R^n$: input containing $n$ known features.
- $W\in\mathbb R^{m\times n}$: encoder, with bottleneck width $m<n$.
- $h$: compressed representation.
- $x'$: reconstruction.
- $b$: decoder bias.
- $I_i$: importance weight for feature $i$.
- $L$: weighted squared reconstruction error over examples and features.
- $i$: feature index; $\top$ denotes transpose.

The tied decoder uses the transpose of the encoder so a column of $W$ gives an unambiguous feature direction. Inspect $W^\top W$: diagonal entries measure representation strength; off-diagonal entries expose overlap. Vary activation sparsity and importance, holding the architecture fixed. In a Transformer analogy, the compressed space resembles a $d_{\mathrm{model}}$-wide residual vector; these toy features are not attention heads or FFN slots.

**Teaching example:** encode two mutually exclusive features into one dimension with $W=[1,-1]$ and zero bias. Input [1,0] gives $h=1$, then decoding gives [1,−1], and ReLU recovers [1,0]. Input [0,1] similarly recovers [0,1]. But [1,1] gives $h=0$ and loses both features. This constructed case shows why co-occurrence frequency changes whether overlap is tolerable.

## What they showed (numbers)

The opening demonstration places five features into two dimensions. With dense features, the model represents the most important two and drops the others; increasing sparsity allows additional features to be represented in overlapping directions. There is no main language-model benchmark table: the evidence is synthetic experiments and geometric figures.

A larger basic experiment uses $n=20$, $m=5$, and importance $I_i=0.7^i$. The linear model represents the most important features, while the ReLU-output model develops superposition as features become sparse. The decoder nonlinearity is the central ablation, because it can suppress interference that linear reconstruction cannot remove in the same way.

The authors also observe abrupt regime changes and geometric arrangements such as opposing pairs and polygon-like structures. Those geometries are outcomes of specified toy objectives, not a claim that all Transformer features form identical polygons. Additional experiments show some simple computation can occur in superposition, while connections to adversarial examples and larger-model behavior remain qualified.

## Why it matters and what came after

The paper gives a mechanism for why interpreting individual neurons can be misleading. A meaningful direction can combine several coordinates, while one coordinate can mix several features. This motivates learning a larger dictionary of directions rather than treating the neuron basis as privileged. Generalizing from synthetic features to real model activations remains a research hypothesis, explicitly acknowledged by the authors.

Read alongside [FFN neuron view](geva_ffn_key_value_memories_2012.14913.md), [Sparse autoencoders](cunningham_sparse_autoencoders_2309.08600.md), [IOI circuits](wang_interpretability_in_the_wild_ioi_2211.00593.md).

## Where it shows up in this tutorial

[Chapter 17.7, projections and subspaces](../../tutorial/17_linear_algebra_deeper.md#177-projections-and-subspaces-what-a-head-reads-and-writes), cites this paper in its superposition discussion. Chapter 20.12 cautions that neurons can have multiple triggers; 20.13 introduces sparse autoencoders. `code/13_interpretability.py` implements `top_contexts` for neuron inspection, not this toy training objective. A synthetic bottleneck experiment would make a useful extension after Chapter 17.7 (my inference).

## How to read the paper

Read the abstract, definitions, and opening five-feature illustration. Then read the toy model and basic linear-versus-ReLU results. Study feature geometry only after you can explain an off-diagonal entry of $W^	op W$. Skip the advanced geometry and theoretical appendices initially. Compute the one-dimensional, two-feature example for all three inputs and identify exactly where simultaneous activation breaks reconstruction.

## Common misreadings

Superposition is not quantum superposition. Nonperpendicular directions do not magically permit arbitrary simultaneous recovery of unlimited information. Polysemanticity and superposition are related but not identical definitions. A demonstration in a synthetic network does not prove that every confusing real-model neuron arises for the same reason.

## ✅ Check yourself (3 questions, answers in italics)

1. Why does sparsity help? *Overlapping features interfere less often when they rarely co-occur.*
2. What does an off-diagonal entry measure? *Overlap between two feature directions.*
3. What fails for [1,1] in the example? *The opposing encodings cancel, so neither feature is recovered.*
