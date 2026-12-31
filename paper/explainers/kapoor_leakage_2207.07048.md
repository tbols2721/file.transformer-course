# Leakage and the Reproducibility Crisis in ML-based Science
**Sayash Kapoor and Arvind Narayanan, 2022** · arXiv 2207.07048 · `paper/09_research_craft/kapoor_leakage_2207.07048.pdf`
**Read this when you reach:** [Chapter 58.2](../../tutorial/58_building_evals_from_scratch.md) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

A model can appear remarkably predictive because its evaluation gives it information that would not be available in the intended prediction setting. This leakage can occur through preprocessing, duplicated or related observations, inappropriate features, or a mismatch between the test distribution and the scientific question.

Kapoor and Narayanan examine ML-based science: work that uses predictive performance as evidence for a scientific claim. Their concern extends beyond whether published code produces the same score. If the analysis leaks information, faithfully rerunning that code can reproduce the mistake. Scientific validity requires examining what the prediction experiment actually represents.

## The key idea, in plain words

Start with the intended use of the prediction, then trace the flow of information. For every input and processing step, ask whether it could legitimately be available when the prediction must be made. For every split, ask whether it represents the population, time period, and independence assumptions in the claim.

The authors organize leakage into a taxonomy and propose model info sheets that force these assumptions into the open. The goal is to make methodological errors detectable before publication. A complete model description is insufficient if it never explains how the data became training and evaluation examples.

## The method, step by step

First, survey studies that document methodological errors in fields adopting ML. This gathers evidence of recurring failure modes rather than drawing a random prevalence sample of all scientific ML papers.

Second, categorize leakage. The taxonomy includes failures to separate training from test information, illegitimate features, and mismatches between evaluation data and the distribution relevant to the claim. Some cases are straightforward coding errors; others require domain knowledge about prediction timing or sampling.

Third, investigate civil-war prediction as a detailed reproduction case. Reconstruct the published analyses, identify the information crossing the intended evaluation boundary, and compare corrected complex models with logistic-regression baselines.

Finally, use model info sheets to document the scientific target, data provenance, preprocessing, splits, and feature legitimacy. These records should make the connection between the scientific claim and evaluation procedure inspectable. A checklist cannot replace substantive judgment about the domain, but it can expose assumptions that otherwise remain hidden.

## What they measured (and what they did not)

The downloaded **2022 arXiv v1** reports evidence of errors in **17 fields**, affecting **329 papers**, and presents **eight leakage types**. These counts refer to the literature assembled in that version. They should not be replaced with numbers from later versions or interpreted as a population-wide error rate.

Table 2 summarizes the civil-war reproduction cases. For the Wang study, the reported difference in AUC between AdaBoost and logistic regression falls from **0.14 to 0.01** after corrections. Other cases lose the claimed advantage of complex models over logistic regression. The point is the consequence of repairing the evaluation, not a theorem that simple models always win.

The literature survey identifies documented failures and therefore has a selection mechanism. It does not estimate how often leakage occurs among all ML-based scientific studies. Likewise, the civil-war results cannot establish the performance ordering in unrelated domains without new evidence.

## What to take away

Treat data preparation as part of the scientific method. Fitting preprocessing on all available data before splitting can reveal information from evaluation examples. Repeated measurements from the same entity can also cross a split even when individual rows differ. Whether a feature is legitimate may depend on when it becomes available.

For language-model research, apply the same reasoning to corpus overlap, benchmark contamination, document grouping, and selection decisions. These are tutorial applications of the framework; the paper's detailed reproduction concerns civil-war prediction.

A clean execution log cannot repair a flawed prediction target. Before investing in larger training, state who or what is being predicted, at what time, from which available information, and for which population. Then make the split and preprocessing respect that statement.

## Where it connects

[Raji et al.](raji_everything_benchmark_2111.15366.md) examine the broader gap between benchmark scores and capability claims. [Pineau et al.](pineau_reproducibility_2003.12206.md) explain how reporting practices support independent scrutiny.

[Chapter 58](../../tutorial/58_building_evals_from_scratch.md) develops evaluation questions, and [Feynman](feynman_cargo_cult_science_1974.md) supplies the broader obligation to investigate explanations that undermine an attractive result. Leakage audits are one concrete way to practice that obligation.

## Questions to ask yourself

At prediction time, could the model really know every feature it receives? Was any transformation fitted using evaluation data?

Are rows independent, or do shared people, documents, locations, or time periods connect the partitions? Does the test split represent the intended future use? If performance collapses after correcting a split, which scientific conclusion must change, and which narrower observation remains valid?

## One thing to try

Write a model info sheet for one existing dataset before training. Trace each field from its original source through cleaning, feature construction, splitting, and evaluation. Mark when it becomes available and which entities it can link across partitions. Have another reader challenge the split using only this sheet. Resolve the ambiguities in the design rather than explaining them away after seeing the score.
