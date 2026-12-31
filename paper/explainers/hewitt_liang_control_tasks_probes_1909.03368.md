# Designing and Interpreting Probes with Control Tasks
**John Hewitt, Percy Liang, 2019** · arXiv 1909.03368 · `paper/06_interpretability/hewitt_liang_control_tasks_probes_1909.03368.pdf`
**Read this when you reach:** Chapter 20 (probing hidden representations) · **Difficulty:** 3/5 · **Time:** ~12 min

## The problem (what was broken before)

A probe is a supervised model trained to predict an external property from another model's hidden vectors. For example, it may predict whether a token is a noun or verb. If the probe succeeds, we often say the original representation contains grammatical information. But a sufficiently flexible probe might learn much of the labeling rule itself.

This creates an attribution problem: are we measuring the original network or the new classifier? The paper studies this question using ELMo, a contextual representation model based on recurrent networks. The lesson transfers to Transformer probes, but the reported measurements are not GPT-2 or BERT results.

## The key idea, in plain words

Give the probe a second task designed to reward memorization without meaningful grammar. Assign each word type a random label and use that same label for every occurrence of the word. A word type is a vocabulary entry, such as “cat”; a token is one occurrence of that entry in a sentence.

Compare accuracy on real labels with accuracy on these control labels. The gap is selectivity. A probe is selective when it reads the real property well but does not also memorize arbitrary word-label associations equally well. This is a comparison between tasks, not a guarantee of causality.

## The method, step by step

Freeze the original representation model. Build a real part-of-speech task, which labels words with grammatical categories. Build a control task by sampling one label per word type. Train probes of different complexity on both tasks and evaluate using the same general protocol. Also vary rank, hidden size, training data, and regularization, a constraint intended to discourage overly flexible fitting.
\[
p(z\mid h)=\mathrm{softmax}(Ah+b),\qquad
\mathrm{selectivity}=\mathrm{Acc}_{\mathrm{linguistic}}-\mathrm{Acc}_{\mathrm{control}}.
\]

- $h$: frozen token representation, dimension $d$; for a Transformer, $d=d_{\mathrm{model}}$.
- $z$: grammatical label to predict.
- $A$: learned probe matrix, one row per label.
- $b$: learned probe bias; biases are omitted in some paper formulas.
- $p$: probe probability distribution.
- $\mathrm{Acc}$: held-out accuracy on the indicated task.

The first equation illustrates the paper's linear probe family. A multilayer perceptron, or MLP, adds hidden layers and nonlinear functions; it can learn more complicated decision boundaries. A control label stays fixed across contexts. Resampling labels for each token would create a different task and remove the word-identity memorization route.

**Worked paper example:** the linear probe's real accuracy is 97.2% and control accuracy 71.2%, so selectivity is 26.0 percentage points. The one-hidden-layer MLP gets 97.3% and 92.8%, giving only 4.5 points. Nearly equal real accuracies therefore support very different conclusions about the probes.

## What they showed (numbers)

Table 1 supplies those central comparisons. The two-hidden-layer MLP similarly reaches 97.3% part-of-speech accuracy, but 93.2% control accuracy and 4.2 selectivity. For dependency-edge prediction, the bilinear probe achieves 89.0 real accuracy versus 82.4 control accuracy, a gap of 6.6. The one-hidden-layer MLP gets 92.3 real accuracy but 93.0 control accuracy, yielding negative selectivity, −0.7.

The dropout ablation matters because it tests a common attempted remedy. Dropout randomly suppresses training activations. With 0.4 dropout, the linear part-of-speech probe reaches 97.1 real accuracy, 67.3 control accuracy, and 29.8 selectivity; the one-hidden-layer MLP still has only 4.1 selectivity. Adding dropout does not automatically make a flexible probe selective.

The headline is not that linear probes win every task. It is that predictive accuracy alone fails to tell us how much the probe learned independently.

## Why it matters and what came after

Control tasks give representation studies a missing baseline. They encourage reporting both accuracy and learning capacity, rather than rewarding the most expressive classifier automatically. The later probing survey places this problem alongside dataset design, compression-based measurements, and causal intervention. In a tutorial experiment, a matched random-label control is a useful extension, but its interpretation should stay limited to the memorization route it tests.

Read alongside [Probing survey](belinkov_probing_classifiers_survey_2102.12452.md), [Tuned lens](belrose_tuned_lens_2303.08112.md), [IOI causal tests](wang_interpretability_in_the_wild_ioi_2211.00593.md).

## Where it shows up in this tutorial

[Chapter 20.7, probing](../../tutorial/20_inside_a_trained_transformer.md#207-tool-5-probing), explicitly cites Hewitt and Liang. `code/13_interpretability.py` implements `linear_probe`, using hidden vectors as inputs. It does not implement this paper's word-type control-label task. Adding that matched task would make the tutorial probe comparison more informative (my inference); it would still not prove the Transformer uses the probed property.

## How to read the paper

Read Figure 1's control-label construction and Figure 2's selectivity picture first. Then study Table 1, computing the gaps yourself. Read the complexity-control experiments after understanding why similar real accuracy can be misleading. Skip detailed dependency-probe architecture on a first pass. The one hand calculation to remember is 97.2 minus 71.2, interpreted in percentage points rather than percent improvement.

## Common misreadings

Selectivity is not a causal-use score. Low control accuracy can also reflect a probe that is simply too weak, so real accuracy must remain visible. Random labels are fixed by word type, not freshly randomized per occurrence. The paper's recurrent representation results motivate Transformer controls; they are not direct measurements of the tutorial's GPT-2 model.

## ✅ Check yourself (3 questions, answers in italics)

1. What remains frozen? *The model that produces the representations.*
2. Why assign control labels by word type? *To expose memorization of arbitrary word-identity associations.*
3. What does high selectivity establish? *Better real-task performance than control-task performance under that probe setup, not causal use by the original model.*
