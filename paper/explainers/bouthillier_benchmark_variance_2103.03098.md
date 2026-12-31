# Accounting for Variance in Machine Learning Benchmarks
**Xavier Bouthillier et al., 2021** · arXiv 2103.03098 · `paper/09_research_craft/bouthillier_benchmark_variance_2103.03098.pdf`
**Read this when you reach:** [Chapter 49.5](../../tutorial/49_reproducing_papers.md) · **Difficulty:** 4/5 · **Time:** ~10 min

## The problem (what was broken before)

Running the same training code with several initialization seeds is a useful start, but it may leave the largest uncertainties untouched. The dataset split can be favorable, the hyperparameter search can be lucky, and augmentation or data ordering can influence the result. A narrow interval over initialization seeds does not describe all those possibilities.

Bouthillier and colleagues model the benchmark as an entire randomized learning pipeline. Their problem is practical: the ideal experiment repeats everything, including hyperparameter optimization, but that can be prohibitively expensive. They investigate what less expensive procedures estimate and which omissions distort the comparison.

## The key idea, in plain words

Specify the population of experiments your average is supposed to describe. If the claim concerns a learning procedure, its randomness includes more than the final training run. Fixing one selected hyperparameter configuration changes the estimand: the quantity being estimated.

The surprising lesson is that introducing more relevant variation into repeated experiments can improve estimation of the broader target. This does not mean individual runs become less variable. It means the average is less dependent on an arbitrary collection of fixed choices. Precision about a narrow conditional result and reliability about the full procedure are different goals.

## The method, step by step

First, describe a pipeline containing data sampling, training randomness, hyperparameter optimization, validation selection, and evaluation. Separate the sources of randomness so the comparison target is explicit.

Second, vary individual sources while holding the others fixed. This diagnoses their contributions in the chosen tasks; it does not assume every domain has the same variance structure.

Third, compare an expensive ideal estimator, which repeats the broader procedure, with cheaper estimators that fix hyperparameter optimization and randomize different subsets of the remaining factors. Examine bias and variance rather than treating additional repetitions as automatically sufficient.

Finally, study decision rules for claiming improvement. The authors discuss the probability that one algorithm outperforms another, as well as resampling approaches. The practical decision should account for variability and the magnitude of improvement worth caring about, not merely whether two reported means differ.

## What they measured (and what they did not)

Section 2.2 studies **five task/architecture combinations**: CIFAR-10/VGG11, Pascal VOC/FCN with a ResNet18 backbone, SST-2/BERT, RTE/BERT, and peptide–MHC binding prediction with a shallow MLP. For individual variance sources it uses **200 randomizations**, and also **200 runs with fixed seeds** to examine numerical noise.

The hyperparameter study performs **20 independent optimization procedures**, each with up to **200 trials**. In the estimator comparison, the paper reports **1,070 hours** for the ideal estimator at **100 samples**, versus **21 hours** for a corresponding cheaper fixed-search estimator. This is the source of the approximately **51-fold** compute comparison highlighted in the abstract.

Those savings belong to the studied estimation setup. They are not a promised speedup for arbitrary training code. The paper finds substantial effects from data sampling and hyperparameter choice; it does not establish a universal ordering of variance sources for all ML problems. Its assumptions about sampling must also be checked before applying the procedure to dependent or grouped data.

## What to take away

Decide what your uncertainty bars include, and label them accordingly. An interval over retraining seeds at one fixed split and selected configuration should not silently become an interval over new datasets and new tuning campaigns.

On limited hardware, use the paper to prioritize a narrower, honest question. If full pipeline repetition is unaffordable, identify what remains fixed and why. Consider whether resampling data is scientifically appropriate for the task before copying an experimental recipe. Temporal sequences, multiple observations from one subject, and other dependencies require design choices beyond naive resampling.

The strongest practical habit is to write the target of inference before running experiments. That makes it possible to explain what additional compute would buy and what uncertainty remains outside the current study.

## Where it connects

[Henderson et al.](henderson_deep_rl_matters_1709.06560.md) provide concrete examples of seed and implementation sensitivity. [Dodge et al.](dodge_show_your_work_1909.03004.md) expose tuning effort in the reported result.

[Demšar](demsar_classifier_comparisons_2006.md) addresses comparisons across datasets, where the unit of analysis changes again. [Lakens](lakens_sample_size_2022.md) helps justify the amount of evidence needed for a particular scientific objective. Together they make experimental budgets answerable to a question rather than a customary seed count.

## Questions to ask yourself

What would be resampled if another laboratory repeated your entire study? Which of those choices does your current uncertainty estimate include?

Are repeated observations independent at the level your analysis assumes? Does the reported mean describe one tuned configuration or the procedure that selected it? Would adding more seeds resolve the dominant uncertainty, or merely estimate a conditional quantity more precisely?

## One thing to try

Draw your planned benchmark as a sequence from raw data to final table. Mark every randomized choice, every choice selected using validation data, and every choice held fixed. Under the diagram, define the exact average performance you want to estimate. Use that statement to select a feasible repetition plan and to write an honest caption for its eventual uncertainty bars.
