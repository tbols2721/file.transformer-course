# Probing Classifiers: Promises, Shortcomings, and Advances
**Yonatan Belinkov, 2021 (preprint; tutorial cites 2022)** · arXiv 2102.12452 · `paper/06_interpretability/belinkov_probing_classifiers_survey_2102.12452.pdf`
**Read this when you reach:** Chapter 20 (what probe accuracy can establish) · **Difficulty:** 2/5 · **Time:** ~12 min

## The problem (what was broken before)

A probe predicts a property, such as grammatical category, from a network's intermediate vectors. This appears to answer “what has the model learned?” But a probe result depends on the representation, classifier, labels, dataset, and evaluation procedure together. A high score can arise for reasons unrelated to the interpretation we wanted.

Belinkov's article is a critical survey: it organizes existing methods and objections rather than proposing a new benchmark-winning model. The PDF is a revised 2021 preprint; the tutorial cites the later 2022 publication. Its goal is to make the hidden assumptions of probing explicit, so that a beginner can recognize which question an experiment actually answers.

## The key idea, in plain words

Separate “information can be recovered” from “the original model uses that information.” A representation may retain a property that the final output ignores. Conversely, a weak probe may fail to recover a property that is encoded in a complicated way.

Think of the probe as a measuring instrument with adjustable power. Its expressivity, meaning the complexity of functions it can learn, affects what it detects. Its training set may also contain shortcuts. Good probing therefore needs comparison models, controls, careful splits, and a claim proportional to the experiment. There is no single accuracy threshold that converts a probe into a complete explanation.

## The method, step by step

The paper's formal setup is
\[
f:x\mapsto\hat y,\qquad g:f_l(x)\mapsto\hat z,
\quad \mathrm{PERF}(g,f,D_O,D_P).
\]

- $x$: original input.
- $f$: original model, trained on original dataset $D_O$.
- $\hat y$: its predicted task output.
- $f_l(x)$: intermediate representation at layer $l$; a Transformer may supply a token's $d_{\mathrm{model}}$-dimensional residual vector.
- $g$: probing classifier.
- $\hat z$: predicted external property.
- $D_P$: probing dataset with property labels.
- $\mathrm{PERF}$: chosen performance measure, dependent on all these ingredients.

Start by choosing the property and extracting frozen representations. Choose a classifier whose capacity matches the question. Separate probe training and evaluation data. Compare with simpler representations or untrained networks, and consider control tasks with random word-type labels. Report what changes when the classifier's capacity changes.

**Teaching example:** a representation $h=[s,t]$ stores a grammatical signal $s$ and a word-identity signal $t$. A probe can exploit either. Suppose $s$ predicts the intended property, but the original output reads only $t$. A successful probe on $s$ establishes availability, while the original decision remains independent of it. For a numeric version, take $h=[1,0]$: a probe reading the first coordinate reports the grammatical signal, while an original output reading only the second coordinate receives zero. This constructed example explains the correlation-versus-causation distinction.

For causal questions, change or remove the relevant representation component and measure the original model's output. Such intervention must be controlled: changing a vector into an unfamiliar state can damage behavior for reasons unrelated to the property. The survey also discusses minimum description length, which measures how many bits are needed to communicate labels using a probe and its learned structure.

## What they showed (numbers)

There is no main results table or new ablation suite: this is a survey. Section 4.1 deliberately asks whether a probe performance of 87.8 is high or low, using it as an illustrative score rather than a reported new experimental achievement. The point is that the number has no interpretation until its comparisons are specified.

The article reviews controls for word identity and probe complexity, and explains why higher accuracy can reflect greater classifier capacity. It also reviews causal work showing that information availability and model use need not coincide. Those are findings synthesized from cited studies; the survey does not provide a universal numerical estimate of how often probes mislead.

The central comparison to carry away is conceptual: compare a trained representation against appropriate baselines, and compare the real property against controls under the same probe family. A leaderboard that reports only the largest probe accuracy leaves out the experiment's main interpretive uncertainty.

## Why it matters and what came after

This is the methodological companion to specific probing papers. It gives a vocabulary for dataset shortcuts, classifier capacity, and intervention, helping a reader evaluate new probing results without assuming every decoded label is a mechanism. It also points toward methods that go beyond predefined labels, while recognizing that those methods bring their own assumptions.

Read alongside [Control tasks](hewitt_liang_control_tasks_probes_1909.03368.md), [Tuned lens](belrose_tuned_lens_2303.08112.md), [IOI circuit](wang_interpretability_in_the_wild_ioi_2211.00593.md).

## Where it shows up in this tutorial

[Chapter 20.7](../../tutorial/20_inside_a_trained_transformer.md#207-tool-5-probing), names Belinkov's survey and distinguishes recoverable information from used information. `code/13_interpretability.py` provides `linear_probe`. Chapter 20.6 supplies ablation as a separate tool. The survey is a guide to designing and interpreting those experiments, rather than a procedure already reproduced by one tutorial function.

## How to read the paper

Read Section 2's formal definition, then Section 4.1 on comparisons and Section 4.3 on causation. Return to classifier choice, datasets versus tasks, and predefined properties afterward. The historical catalog and full bibliography can wait. By hand, draw the two arrows from input to representation to original output, then add the separate probe arrow; label which parameters each experiment changes.

## Common misreadings

A probe's failure is not proof of absent information. A probe's success is not proof of original-model use. A dataset is not the full abstract task it represents: a narrow split can reward shortcuts. Finally, stronger classifiers do not automatically produce stronger scientific conclusions; they answer a different recoverability question unless capacity is controlled.

## ✅ Check yourself (3 questions, answers in italics)

1. What are $D_O$ and $D_P$? *The original training dataset and the property-labeled probing dataset.*
2. Why can a stronger probe be harder to interpret? *It can learn more of the labeling task itself.*
3. What extra evidence is needed for a use claim? *A controlled effect on the original model's behavior.*
