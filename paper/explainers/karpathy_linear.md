# Breaking Linear Classifiers on ImageNet
**Andrej Karpathy, 2015-03-30** · [source](https://karpathy.github.io/2015/03/30/breaking-convnets/) · HTML original (web only); local print/status: [essay shelf](../README.md)
**Read this when you reach:** [Chapter 47.3](../../tutorial/47_how_research_works.md) · **Difficulty:** 2/5 · **Time:** ~10 min

> Added curriculum explanation; source claims are attributed, and proposed exercises are editorial.

## The problem (what was broken before)

Images that fool a sophisticated neural network can invite an unnecessarily sophisticated explanation. Breaking Linear Classifiers on ImageNet asks whether deep architecture is even required for this behavior. Karpathy uses a simple classifier to show why a phenomenon observed in a complex system may have a more basic cause.

That move is valuable research craft. Before explaining an effect through every detail of a modern architecture, build a stripped-down case that preserves the effect. A simpler counterexample can rule out a broad explanation much more clearly than another elaborate demonstration.

## The key idea, in plain words

Small input changes can add coherently across many dimensions. For a linear score, changing each coordinate in a direction aligned with its weight can move the total score substantially even when each individual change is small.

This separates ordinary prediction accuracy from robustness to deliberately chosen perturbations. A model can behave reasonably on naturally encountered inputs and still be sensitive along directions that the training objective did not constrain. The essay argues that depth itself is not necessary to obtain the effect; it does not claim that every adversarial phenomenon has one complete explanation.

## The method, step by step

Follow the distinction between changing parameters during training and changing inputs while holding parameters fixed. Both operations can use derivatives, but they answer different questions. Training asks how to adjust the model; the demonstration asks how to change an example so the model's score moves.

Then examine the linear-classifier examples and the small logistic-regression illustration. The linear case makes the accumulation across coordinates explicit. Finally, read the regularization discussion as a tradeoff observed in the demonstrated setup, not a universal defense.

Tutorial adaptation: when investigating surprising model behavior, identify the smallest function family that can exhibit it. Write which proposed explanations are ruled out by that construction and which remain possible. This makes simplification part of the argument rather than merely a way to save compute.

## What they measured (and what they did not)

The post reports ImageNet linear-classifier experiments, visual perturbations, and a numerical toy example. It explicitly notes that these classifiers have poor ordinary ImageNet accuracy compared with the ConvNets motivating the discussion. The demonstration is therefore about the existence and mechanism of vulnerability, not competitive recognition performance.

The regularization examples show changes in template appearance, validation performance, and ease of fooling under the tested settings. Those observations do not establish a general guarantee for deeper networks. No adversarial ImageNet experiment was rerun for this explainer; the archived post remains the source for the historical observations.

## What to take away

Ask whether an apparent paradox combines two different evaluation distributions. Ordinary held-out examples and deliberately optimized perturbations are selected differently. A high score on one does not imply a guarantee on the other, especially when the training objective never encoded that guarantee.

Also distinguish an existence result from a prevalence claim. Constructing an input that causes failure shows that such a failure is possible under the specified constraints. It does not estimate how frequently the deployed system will encounter it. A strong research report states the threat model, perturbation constraint, and selection procedure instead of letting an image carry the entire argument.

## Where it connects

[The ImageNet human-comparison essay](karpathy_imagenet.md) asks what ordinary benchmark accuracy measures. [Chapter 47](../../tutorial/47_how_research_works.md) supplies the method for making a hypothesis lose. [Yes you should understand backprop](karpathy_backprop.md) provides the derivative perspective used to reason about input sensitivity.

Together they distinguish the target of evaluation, the mechanism being tested, and the evidence needed for a broader claim.

## Questions to ask yourself

Why does an effect in a linear classifier matter to an explanation about deep networks? It shows that depth is not a necessary condition for that effect. It does not imply that architectural details never change the effect's magnitude.

Why is increasing confidence not the same as improving correctness? A classifier's score is determined by its learned function. Outside the conditions tested during evaluation, that score need not be calibrated to the probability that a human-defined label is correct.

## One thing to try

On paper, write a linear score and an input perturbation aligned with its weight vector. Derive the change in score as an inner product. Keep this symbolic derivation separate from any claim about natural images or perceptual similarity.

Then write an experiment card comparing random perturbations and aligned perturbations under the same coordinate-wise bound. Specify the statistic, repetition scheme, and a result that would contradict your prediction. Use only a tiny synthetic model if you implement the card. The exercise is an editorial extension aimed at understanding a mechanism, not a reproduction of the essay's ImageNet experiments or a test of a deployed service.
