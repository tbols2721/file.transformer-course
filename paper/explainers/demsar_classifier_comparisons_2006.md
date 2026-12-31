# Statistical Comparisons of Classifiers over Multiple Data Sets
**Janez Demšar, 2006** · 2006 · [source](https://jmlr.org/papers/volume7/demsar06a/demsar06a.pdf) · `paper/09_research_craft/demsar_classifier_comparisons_web.pdf`
**Read this when you reach:** [Chapter 63.4](../../tutorial/63_evaluating_research_claims.md) · **Difficulty:** 4/5 · **Time:** ~10 min

## The problem (what was broken before)

A table compares several classifiers on several datasets. Some wins favor one method, other wins favor another, and the author declares overall superiority from a collection of pairwise tests or a favorable average. But repeated testing and differences between datasets complicate that conclusion.

Demšar addresses statistical comparisons across datasets. This is a different problem from estimating uncertainty for repeated runs on one dataset. The distinction is fundamental: the independent units in the cross-dataset analysis are the datasets, not all their examples or all the cross-validation folds. Confusing those units can make evidence look much larger than it is.

## The key idea, in plain words

Use procedures matched to the comparison and its assumptions. The paper recommends the Wilcoxon signed-ranks test for two classifiers across datasets, and the Friedman test followed by appropriate post-hoc comparisons for multiple classifiers.

Ranks reduce dependence on the absolute scale of performance measures, but they do not remove every assumption or answer every scientific question. The datasets must support the intended inference, the within-dataset estimates must be reliable, and the comparison family must be handled honestly. Statistical significance is evidence about a specified null hypothesis, not a complete account of practical value.

## The method, step by step

First, obtain trustworthy performance estimates for each algorithm on each dataset. Prefer comparable sampling procedures across algorithms. The paper assumes these estimates are sufficiently reliable; it does not solve all within-dataset estimation problems inside the cross-dataset test.

Second, decide whether the question compares two algorithms, one control against several alternatives, or all pairs. These are different multiplicity structures, so choosing the analysis after seeing favorable differences is risky.

Third, apply the relevant rank-based procedure. For two methods, signed ranks use the direction and ordering of paired differences. For several methods, Friedman analysis uses within-dataset ranks to test an overall difference before suitable follow-up comparisons.

Finally, present the result so readers can inspect the comparison. Critical-difference diagrams summarize average ranks and which differences meet the chosen procedure's criterion. They should accompany the underlying scores and interpretation, not replace them. Methods connected as not significantly different have not thereby been proved equivalent.

## What they measured (and what they did not)

Section 2 reviews practice in **five ICML proceedings, 1999–2003**. The paper then supplies theoretical discussion, worked examples, and empirical comparisons of statistical procedures. It is not simply a leaderboard report.

In Section 3.1.3 and Table 2, the worked AUC comparison uses **14 datasets** and compares C4.5 with its leaf parameter fixed at zero against a tuned version. The tuned parameter is selected using **five-fold internal cross-validation**. The signed-rank sums are **93** and **12**; the source gives a critical value of **21** at **alpha = 0.05** for that example, leading to rejection of the null hypothesis under its stated procedure.

These are the paper's worked-example numbers, not results from experiments run for this tutorial. The example illustrates a test; it does not establish that tuning C4.5 is the central scientific finding. The general recommendations depend on assumptions such as independent datasets and reliable per-dataset estimates. Closely related benchmark variants should not automatically be counted as independent evidence.

## What to take away

Write down the unit of analysis before selecting a test. Increasing training seeds on one corpus does not create new independent datasets. Conversely, combining diverse datasets can answer a broader question while introducing choices about which tasks represent the intended application domain.

Report effect sizes or actual score differences alongside ranks when they are meaningful. A rank comparison can distinguish consistent ordering without telling a practitioner whether the gain justifies the compute or implementation cost.

For a small transformer study, do not force this framework onto a single-dataset experiment. Read it to understand why cross-dataset claims need a different design. If the available benchmark collection is narrow or dependent, state that limitation and avoid treating a statistical procedure as a substitute for representative evidence.

## Where it connects

[Bouthillier et al.](bouthillier_benchmark_variance_2103.03098.md) examine variability within the broader training and tuning pipeline. [Dehghani et al.](dehghani_benchmark_lottery_2107.07002.md) explain why dataset selection and aggregation influence rankings.

[Wasserstein and Lazar](wasserstein_asa_pvalues_2016.md) clarify what a p-value can and cannot establish. Together these readings prevent a common mistake: selecting a sophisticated test while leaving the scientific question, sampling unit, and practical interpretation unspecified.

## Questions to ask yourself

Are your datasets independent enough for the proposed comparison? What population of tasks do they represent?

Are you comparing every pair or testing against a prespecified control? Did all methods receive comparable tuning? Does a nonsignificant result reflect similarity or limited information? Can a reader recover the size and direction of differences from your presentation, rather than only a significance label?

## One thing to try

Take a published multi-dataset table and annotate its intended unit of analysis, comparison family, and selection of tasks. Write an analysis plan identifying which assumptions you can check and which remain uncertain. Sketch the accompanying results table and interpretation before calculating a test. Include a sentence explaining why failure to reject a difference would not establish equivalence.
