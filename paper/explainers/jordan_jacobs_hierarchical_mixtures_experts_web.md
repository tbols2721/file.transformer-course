# Hierarchical Mixtures of Experts and the EM Algorithm
**Michael I. Jordan, Robert A. Jacobs, 1993** · International Joint Conference on Neural Networks · `paper/08_mixture_of_experts/jordan_jacobs_hierarchical_mixtures_experts_web.pdf`
**Read this when you reach:** Chapter 12 (tree-shaped mixtures before sparse Transformer layers) · **Difficulty:** 3/5 · **Time:** ~9 min

Version note: the local PDF identifies itself as the 1993 conference proceedings. The README lists the better-known 1994 journal version. This explainer follows the PDF actually supplied.

## The problem (what was broken before)

A complicated input-to-output relationship can sometimes be described by simple rules in different regions. For example, a robot arm's motion depends on its current state, but one simple linear rule may not fit the whole range of states. **Regression** means predicting continuous numerical outputs. A linear regression predicts them by multiplying an input by learned weights.

Decision trees divide the input space into regions and fit simple rules in each. Their boundaries are usually hard: an input goes to one branch. The authors ask whether a neural network can learn a similar hierarchy with soft boundaries and a statistical training procedure.

## The key idea, in plain words

Put gates at the internal nodes of a tree and experts at its leaves. Each gate assigns probabilities to its branches. Multiply the probabilities along a path to obtain that leaf's weight. A case can partly belong to several regions.

The second contribution is a training method called **expectation-maximization**, or **EM**. It alternates between estimating which experts explain the observed targets and fitting the experts and gates using those estimates. An expert assignment is hidden during training: the dataset contains inputs and targets, not the correct leaf of the tree.

## The method, step by step

First, construct the hierarchy. Each expert is a **generalized linear model**: a linear weighted input followed by an output function appropriate to the task. For continuous regression that function can be the identity. Gates apply softmax to linear scores. The paper includes a constant input coordinate to allow an intercept, also called a bias.

Second, define a probability distribution for each expert's possible outputs. A Gaussian distribution is one choice for regression. For a two-level hierarchy, the central probability model is:

\[
P(y\mid x,\theta)=\sum_i\sum_j g_i(x)g_{j\mid i}(x)
P_{ij}(y\mid x,\theta_{ij}).
\]

- \(x\): the input vector.
- \(y\): the observed output vector.
- \(i\): a branch at the root gate.
- \(j\): a branch within group \(i\), identifying leaf expert \((i,j)\).
- \(g_i(x)\): the root's probability for branch \(i\).
- \(g_{j\mid i}(x)\): the lower gate's probability for branch \(j\), conditional on entering \(i\).
- \(P_{ij}\): expert \((i,j)\)'s output probability density.
- \(\theta\): all model parameters; \(\theta_{ij}\) denotes the expert's parameters.
- \(P\): the mixture's output probability density; \(\mid\) means “given.”

Third, compute **posterior responsibilities**, probabilities of expert assignments after observing both input and target:

\[
h_{ij}=\frac{g_i g_{j\mid i}P_{ij}(y\mid x,\theta_{ij})}
{\sum_a\sum_b g_a g_{b\mid a}P_{ab}(y\mid x,\theta_{ab})}.
\]

- \(h_{ij}\): the responsibility of leaf \((i,j)\); input dependence of the gates is suppressed for readability.
- \(a,b\): indices over all leaves in the denominator; remaining symbols are defined above.

For a constructed example, root probabilities are 0.6 and 0.4. The lower gates give probabilities (0.5, 0.5) and (0.25, 0.75). Leaf weights are therefore (0.3, 0.3, 0.1, 0.3). Suppose their target densities are (2, 1, 1, 1). Multiply to obtain (0.6, 0.3, 0.1, 0.3), then divide by 1.3 to get responsibilities. A density can exceed one; it is not itself a discrete probability.

Fourth, perform the M step: fit experts with responsibility-weighted examples and gates with responsibility-weighted branch assignments. The paper solves coupled weighted fitting problems, including **iteratively reweighted least squares**, a procedure that repeatedly updates weights in a least-squares fit. Repeat the E and M steps.

This is different from taking an Adam update on the whole network. Exact EM updates improve likelihood, but that does not imply finding the best possible global solution. In tutorial notation, \(x\) could have width \(d_{\text{model}}\); neither attention's \(Q,K,V\) nor its head dimensions appear in this tree model.

## What they showed (numbers)

The experiment predicts simulated robot dynamics, mapping twelve input variables to four outputs. It uses 15,000 training cases and 5,000 test cases. The tested tree has sixteen expert networks and fifteen gates. The comparison backpropagation network has sixty hidden units and approximately the same parameter count.

Table 1's prose supplies the key convergence comparison: backpropagation takes 5,500 passes to reach relative error 0.09; HME reaches a similar error in 35 passes. **Relative error** here divides the mean squared prediction error by that of always predicting the mean target. Some corresponding table cells are missing from extraction, so these two claims use the adjacent prose instead.

The readable table rows give CART relative error 0.17, oblique CART 0.13, and MARS 0.16. These are tree or piecewise regression baselines. The paper says their CPU times are similar to HME, with less accurate fits.

The important algorithm comparison is Table 2:

| Online algorithm | Relative error | Epochs to convergence |
|---|---:|---:|
| Backpropagation | 0.08 | 63 |
| HME | 0.12 | 2 |

**Online** means updating incrementally as cases arrive. Here HME converges faster but has worse final error. Calling it uniformly more accurate would hide the tradeoff. These are algorithm comparisons, rather than a modern controlled component-removal ablation.

## Why it matters and what came after

[Adaptive mixtures](jacobs_adaptive_mixtures_local_experts_web.md) introduced learned expert specialization. This paper adds a hierarchy and explicit statistical fitting. [Sparsely-gated MoE](shazeer_sparsely_gated_moe_1701.06538.md) later uses sparse gates, including hierarchical configurations, to save computation. [GShard](lepikhin_gshard_2006.16668.md) tackles distributing expert computation across accelerators. A hierarchy alone does not mean experts are skipped during computation.

## Where it shows up in this tutorial

The PDF is not named in the existing chapters. It belongs before [Chapter 12.10, Mixture of Experts](../../tutorial/12_after_the_paper.md#1210-mixture-of-experts-moe). Chapter 22.10 explains expert parallelism, a later systems concern. `MoEFFN` in `code/19_moe_rag_agents.py` is a flat sparse layer trained by backpropagation; it does not implement this tree or EM. The script's Chapter 35 labels are planned sections, with no matching chapter file currently present.

## How to read the paper

Read Figure 1, then Sections 2.1 and 2.2 for the probability model and responsibilities. Read the simulation results and both tables before the EM derivation. Save the weighted fitting derivation and recursive online updates for a second pass. Compute the four leaf weights above and verify that they sum to one.

## Common misreadings

Gate probabilities use the input; responsibilities also use the target. They are different quantities. Soft branches do not require hard region boundaries. EM's likelihood improvement is not a guarantee of global optimality or lower test error. Finally, the conference PDF here is not the 1994 journal article advertised by the README.

## ✅ Check yourself (3 questions, answers in italics)

1. How do you obtain a leaf's initial weight? *Multiply the gate probabilities along its path.*
2. What changes between the E and M steps? *The E step estimates responsibilities; the M step fits parameters using them.*
3. Did online HME beat online backpropagation on both metrics? *No. It required fewer epochs but had higher relative error.*
