# The garden of forking paths
**Andrew Gelman and Eric Loken, 2013** · 2013 · [source](https://www.stat.columbia.edu/~gelman/research/unpublished/p_hacking.pdf) · `paper/09_research_craft/gelman_forking_paths_web.pdf`
**Read this when you reach:** [Chapter 63.4](../../tutorial/63_evaluating_research_claims.md) · **Difficulty:** 4/5 · **Time:** ~10 min

## The problem (what was broken before)

A researcher can run a single statistical test and still face a multiple-comparisons problem. Gelman and Loken explain why the defense that only one analysis was performed is insufficient when its details were chosen after seeing the data.

The choices may feel natural: remove an unusual observation, emphasize a subgroup, transform an outcome, or interpret an interaction. Another dataset could have prompted different choices. The reported test then belongs to a larger data-dependent procedure, even without consciously searching through a stack of p-values. The problem concerns the procedure's behavior, not a judgment about the researcher's intentions.

## The key idea, in plain words

Imagine the analyses you might have chosen under different observed data. Those unrealized branches matter because a frequentist error rate describes what a procedure would do across hypothetical repetitions, not just what happened in the realized dataset.

Section 1.2 distinguishes a fixed analysis from one whose specification is a function of the data. Its notation $T(y;\varphi(y))$ means that both the test input $y$ and the chosen analysis $\varphi(y)$ depend on the observations. Printing a conventional test result afterward does not remove that dependency.

## The method, step by step

1. Describe the data-processing and analysis decisions, including exclusions, coding, transformations, controls, and the contrast to emphasize.
2. Ask which decisions were fixed independently of the outcome and which responded to it.
3. Consider what you would have done if the data had looked different. The relevant alternatives need not have been executed.
4. Interpret the result using the actual selection procedure. Do not use the fixed-test reference distribution as if selection never occurred.
5. Preserve exploratory interpretation while seeking an independent test of the resulting prediction.

The paper uses published examples to show how broad theoretical expectations can accommodate many specific analyses. Having a theory in advance therefore does not establish that a particular test was specified in advance. For an ML study, predicting that a method helps robustness leaves many choices about datasets, corruptions, metrics, and aggregation. That analogy is a teaching application of the procedural distinction.

## What they measured (and what they did not)

This is a methodological critique, not a new survey estimating the prevalence of p-hacking. Section 1.2 describes **four** testing procedures, separating fixed tests, prespecified choices, data-dependent single analyses, and explicit selection among multiple executed tests.

In §4.2, the authors discuss a reported precognition result with **100 sessions**, **53.1%** correct guesses, and **p = .01**, against a **50%** chance reference. These numbers are quoted from the criticized study, not independently collected by Gelman and Loken. Their argument is that the selected comparison and its nominal p-value do not, by themselves, establish the claimed evidential strength. The surrounding selection process and relevant prior knowledge matter.

## What to take away

Intentional dishonesty is not required for an invalid inference. This is useful because it turns the response from defending your character into improving the protocol. Write down decisions early enough that another person can see which were data-independent.

Preregistration is one response, but a vague registration does not resolve all analytic branches. Exploration remains legitimate when labeled and followed by appropriately independent evaluation. Bayesian analysis is also not an automatic escape: the paper notes that inference should account for relevant information and selection rather than condition only on a highlighted comparison.

For a beginner, the practical lesson is to record the decision rule as well as the final analysis. A clean script captures what happened; a protocol helps establish why that script, outcome, and comparison were chosen.

## Where it connects

[Simmons and colleagues](simmons_false_positive_psychology_2011.md) quantify error inflation under specified flexible procedures. [Nosek and colleagues](nosek_preregistration_2018.md) explain how to distinguish predictions from postdictions. [Chapter 63.5](../../tutorial/63_evaluating_research_claims.md) applies that distinction to an experimental registration and visible amendments.

## Questions to ask yourself

- Must multiple analyses have been run? *No; data-dependent choice among potential analyses can be enough.*
- Does a broad prior hypothesis fix a statistical test? *No; its operational details may still be chosen after inspection.*
- Is every exploratory observation useless? *No; its evidential role differs from a prespecified test on independent evidence.*

## One thing to try

Take an analysis script and annotate every decision that could have changed after looking at the data. Write an alternative dataset pattern beside each annotation and explain what you would have done then.

Move the important decisions into a protocol for the next experiment. Keep exploratory branches available, but label their outputs separately. Ask whether another person could reconstruct both the selected analysis and the rule that selected it.
