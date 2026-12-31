# A Recipe for Training Neural Networks
**Andrej Karpathy, 2019-04-25** · [source](https://karpathy.github.io/2019/04/25/recipe/) · HTML original (web only); local print/status: [essay shelf](../README.md)
**Read this when you reach:** [Chapter 37.1](../../tutorial/37_capstone_training_runs.md) · **Difficulty:** 2/5 · **Time:** ~10 min

> Added curriculum explanation; source claims are attributed, and proposed exercises are editorial.

## The problem (what was broken before)

A training program can finish without implementing the intended experiment. The Recipe essay begins with this practical failure: library abstractions conceal details that still determine whether learning works. A mistaken target shift or an inconsistent transformation can produce plausible losses instead of a useful exception. Debugging only crashes therefore leaves the most expensive mistakes untouched.

The essay addresses the gap between understanding an individual layer and producing a trustworthy result. That gap matters in the capstone, where a longer run can make an unchecked assumption more expensive without making it more correct. The useful unit of progress is an assumption tested, rather than a larger model launched.

## The key idea, in plain words

Build confidence through a sequence of small experiments whose outcomes you can anticipate. Start with the actual examples, establish an end-to-end baseline, make a small model fit a small sample, and only then increase capacity and regularization. Each stage supplies evidence needed to interpret the next.

This is a debugging strategy, not a universal optimization theorem. It reduces the number of possible explanations for a surprising result. If an elaborate pipeline fails, many components are suspect; if a deliberately simple baseline fails a specific check, the investigation has a much narrower target.

## The method, step by step

In the essay's numbered recipe, inspect the dataset before changing the network. Look at examples and outliers, labels, duplicates, class balance, and the information needed to solve the task. Establish the training and evaluation skeleton with a simple model and meaningful baselines.

Next, check initialization, label alignment, tiny-sample fitting, and input dependence. Inspect predictions as well as aggregate losses. Turn off unnecessary complications while testing correctness. Add capacity until the training fit demonstrates the model can represent the task, then introduce regularization and tuning with a clear comparison.

Tutorial adaptation: the copyable checklist below the shelf's Recipe link records an artifact for each gate. A check mark without a saved observation does not establish that the gate passed. Preserve the configuration that failed as well as the one that succeeded.

## What they measured (and what they did not)

The post is practical experience organized into a procedure. It does not report a randomized comparison between engineers who followed the recipe and engineers who did not. Its examples illustrate silent failures and useful diagnostic interventions; they do not estimate the average improvement from using a checklist.

The initialization-loss discussion provides a mathematical expectation for uniform classification probabilities. Apply that expectation only when the output distribution and loss reduction match the assumptions. A language model with ignored positions, nonuniform initialization, or a changed vocabulary requires its own calculation. Likewise, fitting one batch is evidence about a narrow training path, not evidence of generalization.

## What to take away

Keep correctness work separate from hyperparameter selection in your notes. Both can lower loss, but they support different claims. Fixing a shifted label bug repairs the experiment; choosing the best learning rate from several trials consumes a tuning budget. Reporting them as the same kind of improvement obscures what the result means.

The essay's historical use of test-loss terminology should not become permission to repeatedly tune on your final held-out test. In this program, make diagnostic comparisons on training and validation data, preserve a final evaluation set, and record when inspecting an example affects later decisions. That is an editorial adaptation based on the research-craft curriculum.

## Where it connects

[Yes you should understand backprop](karpathy_backprop.md) explains why derivative knowledge remains useful beneath an automatic differentiation API. [Chapter 47](../../tutorial/47_how_research_works.md) turns individual debugging checks into hypotheses, comparisons, and records. [Chapter 37](../../tutorial/37_capstone_training_runs.md) applies those habits to larger training runs.

Read the Recipe before spending the capstone budget; return to it after a result becomes unexpectedly good, since success can conceal leakage as easily as failure can conceal a broken optimizer.

## Questions to ask yourself

What would a perfectly runnable but scientifically invalid training loop look like? Consider a future token included in the input or a duplicate example across splits. Which small intervention would expose each mistake?

Why is a small-batch overfit useful but insufficient? It verifies that a particular model, loss, and update path can memorize the selected examples. It does not validate the data distribution, the evaluation protocol, or claims about unseen examples.

## One thing to try

Copy [the one-page checklist](https://github.com/karpathy) to `runs/research/recipe_checklist.md` when you begin your own experiment. This destination is a reader action; the template is kept with this course shelf.

Before each run, predict one observable outcome and name its falsifier. Afterward, attach the exact command, output location, and interpretation. If the observation differs from the prediction, investigate before progressing to the next gate. At the end, ask another reader to reconstruct why your final configuration deserved a longer run. Missing reasoning is a documentation defect even when every command succeeds.
