# Transformer Feed-Forward Layers Are Key-Value Memories
**Mor Geva, Roei Schuster, Jonathan Berant, Omer Levy, 2020 (preprint; 2021 version)** · arXiv 2012.14913 · `paper/06_interpretability/geva_ffn_key_value_memories_2012.14913.pdf`
**Read this when you reach:** Chapter 08 (the FFN memory derivation, then Chapter 20 experiments) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

Attention receives much of the credit for Transformer behavior, yet feed-forward networks contain much of the model's learned machinery. An FFN processes each token vector separately using two learned matrices and a nonlinear activation. What do those matrices represent after language-model training?

The paper asks whether their rows and outputs have recognizable roles. Rather than calling the FFN a generic nonlinear black box, the authors look for input patterns that activate individual units and examine which vocabulary predictions their output vectors favor. The result connects the familiar matrix multiplication to an interpretable hypothesis about stored patterns.

## The key idea, in plain words

The first matrix supplies keys: learned directions that detect patterns in the current token's contextual vector. The activation determines how strongly each key fires. The second matrix supplies values: vectors written into the model's running representation when those keys activate.

These are fixed learned memory slots, unlike attention keys and values computed from the current sequence. Several slots can activate simultaneously. Their outputs combine, then join the residual stream, the running vector carried through the model. A value's favored token is a clue to its effect, not a promise that this token will be the final prediction.

## The method, step by step

Rewrite the paper's bias-free FFN as
\[
\mathrm{FF}(x)=f(xK^\top)V
 =\sum_{i=1}^{d_m}f(x\cdot k_i)v_i.
\]

- $x\in\mathbb R^d$: contextual token vector.
- $K,V\in\mathbb R^{d_m\times d}$: learned key and value matrices.
- $k_i,v_i$: row $i$ of those matrices.
- $d$: the tutorial's $d_{\mathrm{model}}$.
- $d_m$: number of memory slots, the tutorial's $d_{\mathrm{ff}}$.
- $f$: elementwise nonlinearity, such as ReLU.

Biases are omitted as in the paper's equation. Map $K^\top$ to the tutorial's first FFN matrix and $V$ to its second. Do not identify these with the sequence-dependent $K,V$ inside $\mathrm{softmax}(QK^\top/\sqrt{d_k})V$.

Collect many text prefixes and rank them by their activation for a chosen key. Human annotators identify recurring patterns in the most active prefixes. Then project the paired value toward the output vocabulary and ask whether its highest-scoring tokens plausibly follow those patterns. Finally, examine how multiple memories and the residual input jointly form predictions.

**Teaching example:** $x=[1,2]$, $k_1=[1,0]$, $k_2=[0,1]$, $v_1=[2,0]$, and $v_2=[0,3]$. ReLU gives coefficients [1,2], so the FFN output is $[2,0]+2[0,3]=[2,6]$. The coefficients are not probabilities and sum to three. There is no softmax over memory slots. Adding the output to $x$ would yield [3,8], illustrating why the FFN output alone is not the complete residual representation.

## What they showed (numbers)

Table 1 is a table of annotated trigger examples, not a benchmark comparison. The authors report at least one recognizable pattern for every key in the annotated sample, averaging 3.6 identified patterns per key. That average itself cautions against treating every neuron as a single clean concept.

The value analysis finds that upper-layer values more often favor tokens matching their keys' triggering contexts. The paper's figures show this layer trend; they are not evidence that every value stores one explicit fact.

For 100 manually analyzed final-layer composition cases, 66 changes move to a semantically distant word and 34 to a related word. Composition means the FFN contribution and incoming residual jointly create a prediction that cannot be understood by reading only one part. The key diagnostic also removes tokens from triggering prefixes, showing lower-layer keys depend more strongly on shallow patterns, especially the final input token. This is the useful ablation: it tests which part of a prefix produces the apparent detector behavior.

## Why it matters and what came after

The paper makes FFN interpretation concrete without changing the architecture. Its memory view later supports factual editing: modify an association in an FFN matrix rather than retrain the whole network. Superposition work adds a qualification: many meaningful features need not align with individual FFN units, so neuron inspection is one useful view rather than a complete inventory.

Read alongside [ROME editing](meng_rome_2202.05262.md), [Superposition](elhage_toy_models_superposition_2209.10652.md), [Sparse autoencoders](cunningham_sparse_autoencoders_2309.08600.md).

## Where it shows up in this tutorial

[Chapter 8.11, the FFN as a key–value memory](../../tutorial/08_math_deep_dive.md#811-the-feed-forward-network-as-a-keyvalue-memory), derives this view and cites Geva as 2021. Chapter 20.12 examines one GPT-2 neuron with `code/13_interpretability.py`, especially `top_contexts` and the activation hook before `mlp.c_proj`. It inspects triggering inputs; the chapter explicitly suggests adding value-vector vocabulary projection as an extension.

## How to read the paper

Read Figure 1 and Equation 1 first. Then read Table 1 and the key-pattern analysis before the value-distribution section. Finish with intra-layer and inter-layer composition. Skip annotation logistics initially. Compute a two-slot FFN and check that coefficients need not sum to one; then add its output to an incoming residual and observe how the interpretation changes.

## Common misreadings

These keys and values are learned parameters, not an external database and not attention's dynamic keys and values. Coefficients are not a probability distribution. A top token under a value projection does not determine the final answer. The paper's sampled patterns do not show that every FFN neuron stores a single fact, and its conclusions depend on the models analyzed.

## ✅ Check yourself (3 questions, answers in italics)

1. Which tutorial dimension is $d_m$? *$d_{\mathrm{ff}}$, the hidden FFN width.*
2. Why can several values contribute? *Several key activations can be nonzero at once.*
3. Why inspect the residual too? *The FFN contribution combines with information already present before the layer.*
