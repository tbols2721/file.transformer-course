# Dropout: A Simple Way to Prevent Neural Networks from Overfitting
**Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever, and Ruslan Salakhutdinov, 2014** · Journal of Machine Learning Research · `paper/01_foundations/srivastava_dropout_web.pdf`
**Read this when you reach:** Chapter 07 (regularization); Chapter 09 (training versus evaluation) · **Difficulty:** 2 · **Time:** ~8 min

## The problem (what was broken before)

A large neural network can learn a training set too specifically. This overfitting appears when training performance improves without comparable held-out improvement. Combining several independently trained networks can reduce this problem, but training and serving a large ensemble costs more memory and computation.

The paper proposes a way to train many overlapping thinned networks within one parameter set. A thinned network contains only a random subset of the original units. The goal is to reduce dependence on particular collaborators: a useful feature should continue helping even when other features are temporarily missing.

## The key idea, in plain words

During training, randomly omit units by multiplying their activations by independent binary masks. Repeat with a new mask for each use. At evaluation, use the full network with a compensating scale instead of sampling missing units.

The paper motivates this as an efficient approximation to combining many subnetworks. It is not exactly the arithmetic average of their predictions for every nonlinear network. The key practical fact is that one trained set of weights can produce a deterministic prediction at evaluation time.

## The method, step by step

The paper's training convention is:
\[
r_j\sim\operatorname{Bernoulli}(p),\qquad \tilde y_j=r_jy_j.
\]
A common modern, inverted-dropout convention is:
\[
\tilde y_j=\frac{r_j}{p}y_j\quad\text{during training},\qquad
\tilde y_j=y_j\quad\text{during evaluation}.
\]

- \(j\): unit or activation index; \(y_j\): original activation.
- \(r_j\): mask equal to one with probability \(p\), otherwise zero.
- \(p\): keep probability, not drop probability.
- \(\tilde y_j\): activation passed to the next computation.
- Bernoulli: a distribution with two possible outcomes, zero and one.

First compute the activations. Draw the mask and suppress dropped activations. Backpropagate through the surviving paths; dropped paths have zero contribution for that use. At evaluation, turn off random masking. In the paper's convention, outgoing weights are scaled by the keep probability. In the inverted convention, survivors are scaled during training, so evaluation needs no additional scale.

Illustrative example: take activations \((2,4)\) with keep probability 0.5. If the mask is \((1,0)\), inverted dropout returns \((4,0)\). Across independent masks, the expected output is the original \((2,4)\). This is expectation preservation, not preservation of each realization or of the entire nonlinear network's output distribution.

```python
if training:
    mask = random_uniform(x.shape) < keep_probability
    x = x * mask / keep_probability
```

In the Transformer, dropout can be applied to residual-branch outputs and to embedding-plus-position representations. Attention-weight dropout applies noise to the weights after softmax. Those sampled weights need not sum to one after dropout. The original Transformer text explicitly details residual and embedding dropout, and mentions attention dropout in its parsing discussion; do not assume every common implementation location is fully documented there.

The tutorial's `P_drop` or library dropout argument usually names the drop probability. If it is 0.1, the keep probability in the equations above is 0.9. Confusing these conventions changes the model drastically. Calling evaluation mode matters just as much as specifying the probability.

## What they showed (numbers)

Table 9 compares regularizers on MNIST, an image dataset of handwritten digits. L2 regularization gets 1.62% test classification error; max-norm gets 1.35%; dropout plus L2 gets 1.25%; dropout plus max-norm gets 1.05%. Max-norm limits weight-vector length, while L2 penalizes squared weight magnitude.

These rows show both dropout's contribution and its interaction with another constraint. The best number is a combined recipe, not “dropout alone.” The paper also studies image, speech, document, and biological tasks. §7 and later analyses inspect learned features and dropout variants. For a first pass, Table 9 is the most direct regularization comparison; it does not predict an identical gain in a Transformer trained on a different amount of text.

## Why it matters and what came after

[Label smoothing](szegedy_inception_v3_label_smoothing_1512.00567.md) changes training targets rather than hiding activations. [Subword regularization](kudo_subword_regularization_1804.10959.md) varies token boundaries. The [Transformer](attention_is_all_you_need_1706.03762.md) combines dropout with other training choices. These sources of variation operate at different points in the pipeline, so their effects should be evaluated rather than assumed additive.

## Where it shows up in this tutorial

[Chapter 10.6](../../tutorial/10_training_and_inference.md#106-regularization-and-averaging) describes the translation model's regularization. Chapter 9 builds dropout into the model, and `code/transformer.py` exposes it in attention and residual computation. Chapter 18.7 studies regularization using `code/12_optimization_experiments.py`. Use `model.train()` for fitting and `model.eval()` for ordinary deterministic evaluation.

## How to read the paper

Read the overview, the training/test scaling explanation, and Figure 2's thinned-network picture. Then inspect Table 9 before the detailed benchmark tables. Save the approximate ensemble derivation and Gaussian-dropout comparison for later. By hand, enumerate the masks for a tiny two-unit layer and check the expected activation under inverted dropout.

## Common misreadings

Dropping an activation does not permanently delete its parameter. Keep probability and drop probability are complements. Matching expected activations is not exact ensemble averaging through nonlinear layers. Finally, evaluation mode turns off dropout but does not itself disable gradient computation; those are separate framework controls.

## ✅ Check yourself (3 questions, answers in italics)

1. Why divide survivors by keep probability? *To preserve each activation's expectation during training.*
2. Does a dropped parameter disappear forever? *No; another mask can use it on the next pass.*
3. Why disable dropout for standard evaluation? *To use the trained full network deterministically.*
