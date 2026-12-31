# Adaptive Mixtures of Local Experts
**Robert A. Jacobs, Michael I. Jordan, Steven J. Nowlan, Geoffrey E. Hinton, 1991** · Neural Computation · `paper/08_mixture_of_experts/jacobs_adaptive_mixtures_local_experts_web.pdf`
**Read this when you reach:** Chapter 12 (the origin of learned expert routing) · **Difficulty:** 2/5 · **Time:** ~8 min

Source note: the local PDF has no extractable text. This explainer uses a text-readable [author copy](https://people.eecs.berkeley.edu/~jordan/papers/mixtures-of-experts.pdf), saved as `runs/papers_08/jacobs_author_copy.pdf`; all experimental numbers below come from its extracted text.

## The problem (what was broken before)

Suppose one network must learn several different subtasks. Changing its weights to improve one subtask can damage another. The authors call this interference. Their alternative is to give separate networks different jobs and learn which network should handle each input.

An **expert** is one of those separate networks. A **gating network** produces input-dependent probabilities for choosing experts. The difficulty is learning this division without somebody labeling the subtasks beforehand. Ordinary backpropagation can train a collection of networks, but the choice of training objective determines whether they specialize or keep depending on one another.

This paper predates the Transformer. Its inputs are measurements used to distinguish vowel sounds, rather than token vectors. Read it to understand the learning principle before worrying about GPU dispatch.

## The key idea, in plain words

Train each expert to give a complete answer. Give it more responsibility for cases it already answers well. Let the gate learn the same preference.

This differs from judging only a weighted average of expert answers. Two bad answers can average into a good answer. Then each expert learns to compensate for the others, and changing one expert changes what the others need to do. The paper instead imagines a probabilistic selector choosing an expert and evaluates how plausibly the mixture could have generated the target.

## The method, step by step

First, send an input to the gate and the experts. The gate applies softmax to produce nonnegative probabilities that sum to one. Second, each expert produces an output vector. Third, compare each expert separately with the desired output. Finally, update the experts and gate by gradient descent on the mixture objective.

The paper's equation (3), with its case index preserved, is:

\[
E^c=-\log\sum_i p_i^c\exp\left(-\tfrac12\|\mathbf d^c-\mathbf o_i^c\|^2\right).
\]

- \(c\): one training case.
- \(i\): an expert index; the sum covers all experts.
- \(E^c\): the loss for that case, which training minimizes.
- \(p_i^c\): the gate's probability for expert \(i\) on case \(c\).
- \(\mathbf d^c\): the desired output vector.
- \(\mathbf o_i^c\): expert \(i\)'s output vector.
- \(\|\cdot\|^2\): squared Euclidean distance, the sum of squared coordinate differences.
- \(\exp\) and \(\log\): exponential and natural logarithm.

This corresponds to a **Gaussian mixture**: a probability model that combines bell-shaped distributions centered on the expert outputs. The displayed loss omits constant normalization terms, as in the paper. It is not cross-entropy on a blend of class probabilities.

The derivative assigns each expert a **responsibility**, meaning its share of the explanation after seeing the target:

\[
r_i^c=\frac{p_i^c\exp(-\|\mathbf d^c-\mathbf o_i^c\|^2/2)}
{\sum_j p_j^c\exp(-\|\mathbf d^c-\mathbf o_j^c\|^2/2)}.
\]

- \(r_i^c\): the target-informed responsibility for expert \(i\).
- \(j\): another expert index used in the denominator; other symbols retain their definitions.

For a constructed example, let two gates be equally likely. Let one expert match the target exactly and the other have squared error \(2\log 3\). Their unnormalized responsibilities are \(1/2\) and \(1/6\), so the normalized responsibilities are \(3/4\) and \(1/4\). These are teaching values, not experimental measurements. The better expert receives more learning responsibility even though the gate began undecided.

In tutorial notation, the input could later become a token vector of width \(d_{\text{model}}\). Here the gate does not use attention's \(Q,K,V\), head count \(h\), or key width \(d_k\). Modern experts often become FFNs with hidden width \(d_{\text{ff}}\), but that is a later architectural choice.

## What they showed (numbers)

The vowel experiment trains on the first 50 speakers and tests on the remaining 25. An **epoch** is one pass through the training set. Table 1 reports averages over 25 simulations:

| System | Training correct | Test correct | Average epochs |
|---|---:|---:|---:|
| Four experts | 88% | 90% | 1124 |
| Eight experts | 88% | 90% | 1083 |
| Backpropagation, six hidden units | 88% | 90% | 2209 |
| Backpropagation, twelve hidden units | 88% | 90% | 2435 |

The headline improvement is learning speed measured in epochs, not improved test accuracy. Training stops at average squared error 0.08. The network sizes were chosen to have roughly equal parameter counts.

The important architecture comparison is that adding experts modestly reduces epochs, whereas adding hidden units to the ordinary network increases them. This is not a modern wall-clock or energy benchmark. The final discussion also reports that only two or three experts remain effectively active in the mixtures. Unused experts are possible even when many were supplied.

## Why it matters and what came after

The lasting idea is a learned division of labor. [Hierarchical mixtures](jordan_jacobs_hierarchical_mixtures_experts_web.md) organize that division into a tree. [Sparsely-gated MoE](shazeer_sparsely_gated_moe_1701.06538.md) makes selecting only a few experts a practical computation-saving layer. [Switch Transformers](fedus_switch_transformers_2101.03961.md) later make single-expert routing work inside Transformers. These papers share a lineage, but their losses and routing rules differ.

## Where it shows up in this tutorial

[Chapter 12.10, Mixture of Experts](../../tutorial/12_after_the_paper.md#1210-mixture-of-experts-moe) explains expert FFNs without naming Jacobs. Chapter 21.4 discusses conditional computation through the later Shazeer paper. Jacobs belongs before those discussions as historical background.

`MoEFFN` in `code/19_moe_rag_agents.py` implements later sparse routing, not this Gaussian-mixture training objective. The script labels its MoE demonstration as planned Chapter 35.2–35.5; no Chapter 35 Markdown file was present when this explainer was written.

## How to read the paper

Start with the abstract and Figure 1. Read equations (1), (2), and (3) together: they explain why blending predictions and rewarding complete expert answers are different objectives. Then read Table 1 and the decision-line figures. Skip the detailed probability interpretation on a first pass. Compute the two-expert responsibility example by hand before following the derivatives.

## Common misreadings

“Expert” does not mean a person or an independently trained language model. Nor does this paper promise that every supplied expert becomes useful. Its main result is faster convergence on a small vowel task. Modern sparse token dispatch is a later development; a soft mixture objective alone does not guarantee cheap computation.

## ✅ Check yourself (3 questions, answers in italics)

1. Why can averaging expert answers discourage specialization? *An expert can learn to compensate for the other experts instead of solving a case itself.*
2. Does the gate know the target during prediction? *No. The target informs training responsibilities, while the gate predicts from the input.*
3. What improved in Table 1? *The average epochs required to reach the stopping criterion; test accuracy stayed the same.*
