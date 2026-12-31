# The New Statistics: Why and How
**Geoff Cumming, 2014** · 2014 · [source](https://uopsych.github.io/psy611/readings/Cumming_2014.pdf) · `paper/09_research_craft/cumming_new_statistics_web.pdf`
**Read this when you reach:** [Chapter 63.4](../../tutorial/63_evaluating_research_claims.md) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

A significant/nonsignificant label compresses an estimate and its uncertainty into a binary verdict. That can obscure how large an effect is, how precisely it was measured, and how new evidence should combine with previous work. Cumming argues for a research culture centered on estimation and cumulative evidence.

The paper links statistical practice to research integrity. Complete reporting, prespecification, and replication matter because even a sophisticated estimate can mislead when selected from a hidden set of analyses. Replacing a p-value with a confidence interval is therefore only part of the proposed change.

## The key idea, in plain words

Ask how much, with what uncertainty, and how the evidence accumulates. The new statistics refers to an emphasis on effect sizes, confidence intervals, and meta-analysis. An effect size quantifies a difference or association; a confidence interval describes uncertainty through a procedure with specified long-run coverage.

A confidence interval is not a range containing the true parameter with a frequentist probability assigned after seeing this particular sample. Its interpretation depends on the procedure and assumptions. Cumming also stresses the variability of intervals themselves across repetitions: an interval is an estimate, not a fixed boundary delivered by nature.

## The method, step by step

1. Specify the effect of interest in meaningful units or with a clearly defined standardization.
2. Estimate it and display uncertainty appropriate to the design.
3. If the question concerns a difference, analyze the interval for that difference rather than casually comparing separate error bars.
4. Interpret the size and uncertainty in scientific context, avoiding an automatic threshold verdict.
5. Plan studies for useful precision or justified power, rather than selecting a conventional sample size without reference to an effect.
6. Report results so later studies can combine them in meta-analysis, while examining heterogeneity and potential moderators.

Table 1 collects the article's guidelines. The simulations and figures make repeated-sampling variability concrete. For ML, specify whether an interval concerns examples, training runs, or tasks. An error bar is not interpretable until the source of variation and aggregation procedure are known.

## What they measured (and what they did not)

Figure 1 simulates **25 replications**, each with **two independent groups of 32** observations. The generating populations have standard deviation **20** and means differing by **10**, corresponding to standardized effect **0.50**. The text gives statistical power **.50** for this setup.

Despite the fixed generating effect, displayed p-values range from **less than .001** to approximately **.75**. These are simulated demonstrations of sampling variability, not empirical results from a psychological treatment. The figure also shows how **95% confidence intervals** move across repetitions. Table 1 presents **25 guidelines**; that count describes recommendations rather than measured improvements from following them.

## What to take away

A precise estimate of an unimportant effect and an imprecise estimate of an important effect require different decisions. Binary significance language can make them look more similar than they are. Keep effect size, uncertainty, and practical relevance separate in your report.

Intervals can also be selected, miscomputed, or misinterpreted. An interval after an undisclosed search does not automatically have the advertised interpretation. Cumming's research-integrity recommendations belong alongside the estimation advice, not in an optional appendix.

For a model-comparison plot, label the bars explicitly and explain the unit of repetition. Avoid giving readers a visual impression of replication across datasets when the bars only summarize random seeds on a single dataset. This application follows the article's broader emphasis on clear quantitative meaning, not a specific ML experiment in the source.

## Where it connects

[Wasserstein and Lazar](wasserstein_asa_pvalues_2016.md) clarify what p-values do and do not mean. [Lakens](lakens_sample_size_2022.md) develops precision and power as distinct planning goals. [Chapter 58.6](../../tutorial/58_building_evals_from_scratch.md) connects uncertainty to the construction of an evaluation instrument.

## Questions to ask yourself

- Does a confidence interval eliminate selection bias? *No; the design and selection procedure still matter.*
- Why estimate the difference directly? *Its uncertainty depends on the relationship between the compared measurements.*
- Are the figure's changing p-values evidence that the true effect changes? *No; the generating effect is fixed while the samples vary.*

## One thing to try

Redesign one result table to include the estimated difference, its units, and an explicitly labeled interval. State which observations or runs are resampled or modeled.

Write an interpretation that would remain informative if the interval crossed zero. Include the effect sizes still compatible with the evidence and the decision they would imply. Ask another reader whether the table communicates precision and scope without relying on a significance symbol.
