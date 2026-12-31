# Show Your Work: Improved Reporting of Experimental Results
**Jesse Dodge, Suchin Gururangan, Dallas Card, Roy Schwartz, and Noah A. Smith, 2019** · arXiv 1909.03004 · `paper/09_research_craft/dodge_show_your_work_1909.03004.pdf`
**Read this when you reach:** [Chapter 49.6](../../tutorial/49_reproducing_papers.md) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

A published test score hides the search that produced it. A model family tried many times has more opportunities to yield a good configuration than one tried briefly. If papers report only the selected models, readers cannot distinguish a better method from a larger development budget.

Dodge and colleagues address reporting rather than demanding that every researcher run an enormous new benchmark. The validation results generated during ordinary model development already contain useful evidence. Preserving and presenting those results can change how a comparison is interpreted and make the work more useful to readers with different computational resources.

## The key idea, in plain words

Report expected best validation performance as a function of search budget. The question becomes: if I can afford this many trials from the declared search procedure, how good a selected model should I expect?

This differs from plotting the best score encountered in one arbitrary ordering of runs. The expectation summarizes possible selections from the observed performance distribution. It also differs from an estimate of final test performance: validation drives model selection, and an independent test set still has a separate role. Keeping those roles distinct prevents a useful development diagnostic from becoming another way to tune on the test set.

## The method, step by step

First, record every trial's hyperparameters, validation score, and resource use. The search space and sampling procedure matter because they determine which configurations the results represent.

Second, treat the collected validation scores as an empirical performance distribution. The paper derives the expected maximum and its variance for a specified number of draws. This provides a curve rather than a single winning observation.

Third, compare curves over budgets supported by the available trials. The paper explicitly leaves extrapolation beyond the observed search size to future work. A small sample should not be presented as evidence about unlimited tuning.

Finally, report both the development process and the final evaluation. Include ranges, selection criteria, and computational budget so another researcher can repeat the procedure or judge its relevance to a smaller machine. A family that wins after extensive search may lose when only a modest search is affordable.

## What they measured (and what they did not)

Figure 1 uses **five-way SST** sentiment classification to compare logistic regression and a convolutional network. Its caption reports that logistic regression has higher expected validation performance through budgets of **10 hyperparameter assignments**, while the CNN becomes preferable at larger budgets. The illustrated CNN target accuracy of **0.395** corresponds to an estimated budget of **16 trials**.

The introduction reports an audit of **50 randomly chosen EMNLP 2018 papers**: none reported every item in the authors' proposed reporting set. This is a statement about that sample and that checklist, not proof that none of the papers was reproducible.

The paper also estimates unreported computation for earlier results; those are reconstructions under its assumptions, not observed accounting records. Its central evidence is that conclusions about preferred models can depend on budget. It does not establish a universal ranking or eliminate uncertainty caused by dataset sampling, changing search spaces, or adaptive decisions.

## What to take away

Keep the unglamorous validation logs. They are evidence about the cost and reliability of obtaining the result, not disposable debris after choosing a checkpoint. If you change the search range after examining outcomes, record that change as part of the development history.

For a transformer project, describe both the selected configuration and the procedure that found it. A reader with limited GPU time may care more about reliable performance under a small budget than your most expensive optimum. This is an application to the tutorial's experiments, not a transformer result reported in the paper.

Avoid turning the curve into a stronger claim than it supports. It is conditional on the evaluated model family, search distribution, validation set, and training setup. A different tuning algorithm can change that distribution.

## Where it connects

[Lucic et al.](lucic_gans_created_equal_1711.10337.md) show why best-of-search comparisons can obscure GAN similarities. [Melis et al.](melis_language_model_evaluation_1707.05589.md) demonstrate how extensive tuning strengthens a language-model baseline.

[Bouthillier et al.](bouthillier_benchmark_variance_2103.03098.md) add uncertainty from data and the tuning process itself. Read these alongside [Chapter 49](../../tutorial/49_reproducing_papers.md) when designing the experiment ledger, so reporting requirements shape what you save from the start.

## Questions to ask yourself

What distribution of configurations does your collection of trials represent? Did all model families receive comparable budgets and equally thoughtful search ranges?

Is the budget measured in trials, training time, or another relevant resource? Could a reader reconstruct failed runs and early stops? Are you reporting validation-selection behavior or claiming independent test performance? Which conclusion changes if the available computation is much smaller?

## One thing to try

Build a development-results table from an existing experiment, with one row per attempted configuration. Include validation score, runtime, failure status, and selection rule. Identify missing rows or undocumented changes before drawing a curve. Then write a results paragraph that states both the best observed score and the budget used to obtain it, without pretending that one search trajectory is an expected-value estimate.
