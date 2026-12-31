# The preregistration revolution
**Brian A. Nosek, Charles R. Ebersole, Alexander C. DeHaven, and David T. Mellor, 2018** · 2018 · [source](https://osf.io/download/594344b4b83f690229b9dc86/) · `paper/09_research_craft/nosek_preregistration_web.pdf`
**Read this when you reach:** [Chapter 63.5](../../tutorial/63_evaluating_research_claims.md) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

Research progresses by inventing explanations and testing their predictions. The difficulty is that, after seeing results, an explanation can feel as though it had been expected all along. Nosek and colleagues describe how this confusion between prediction and postdiction can inflate confidence in a finding.

Preregistration records a research question and analysis plan before the relevant outcomes are known. Its purpose is to preserve a distinction that memory and a polished final narrative can blur. The downloaded source is an OSF author manuscript of the work later published in PNAS; page locators here refer to that manuscript.

## The key idea, in plain words

Make it possible for another person to tell which conclusions came from a prediction tested against new evidence and which came from interpreting evidence already seen. Both activities are valuable. Their evidential roles differ, and a single project can contain both.

Preregistration does not require pretending research is perfectly linear. The paper's practical scenarios address changes in procedure, assumption violations, existing data, and complex analyses. A visible amendment is more informative than silently rewriting the original plan to match what happened.

## The method, step by step

1. Specify the question and operational prediction. State which measurement would support or challenge it.
2. Record sampling, exclusions, variables, statistical models, and decision rules in enough detail to constrain important analytic choices.
3. Place the plan in an independent time-stamped registry before inspecting the relevant outcomes.
4. Execute the study and preserve deviations, including when they occurred and what information was available at that time.
5. Report the planned analyses alongside explicitly labeled additional analyses.
6. Use exploratory observations to generate predictions for a later test.

A local dated protocol is a useful training step, but it should not be described as public preregistration if it was never registered. In an ML project with an already familiar benchmark, disclose prior access and separate the novel evaluation evidence as carefully as possible. Reusing existing data requires more explanation than merely posting a plan before rerunning a script.

## What they measured (and what they did not)

The manuscript's page 6 summarizes a cited audit of preregistered studies: **40%** of published papers omitted at least one manipulation and **70%** omitted at least one outcome. It also reports selective inclusion of significant results. These are findings attributed to Franco and colleagues, not a new audit conducted in this paper.

The services discussion reports **more than 7,000** preregistrations on the Open Science Framework at that manuscript's time of writing. This is a historical count, not a current usage figure. The evidence discussion explicitly says experimental evidence establishing preregistration's superiority for reproducibility was not yet sufficient. The argument combines inferential reasoning, practical examples, and correlational evidence rather than a definitive causal test of the whole practice.

## What to take away

Registration improves transparency only when the plan is informative and the eventual report can be compared with it. A vague hypothesis followed by unrestricted outcome choice leaves much of the original problem untouched. Conversely, a documented deviation can be scientifically justified without making the registration worthless.

Do not use preregistration to outlaw discovery. Labeling an unexpected result as exploratory is a statement about how it arose, not a judgment that it is uninteresting. Its most productive next role may be to motivate a sharper independent test.

A useful ML registration also identifies the unit of uncertainty: evaluation examples, training seeds, data splits, or tasks. Otherwise a promise to report error bars leaves unresolved what those bars are supposed to characterize. This is a tutorial application of the paper's demand for operational detail.

## Where it connects

[Kerr](kerr_harking_1998.md) identifies the misrepresentation of post hoc hypotheses as prior ones. [Gelman and Loken](gelman_forking_paths_2013.md) show why analytic choices need specificity. [Chapter 63.5](../../tutorial/63_evaluating_research_claims.md) provides a concrete place to practice a protocol and record amendments.

## Questions to ask yourself

- Does preregistration forbid new analyses? *No; it makes their exploratory status visible.*
- Can a justified deviation be reported? *Yes; preserve the original plan and explain the change and its timing.*
- Does a registered study automatically have a sound design? *No; transparency and design validity are separate requirements.*

## One thing to try

Write the primary analysis for your next experiment before running it. Include the comparison, metric, stopping rule, exclusions, variability source, and interpretation of an inconclusive outcome.

Give the document to someone who has not seen your intended result. Ask them to list decisions they would still need to make. Resolve the important ambiguities, then freeze a version and keep an amendment log. Describe accurately whether this is a local practice protocol or an externally registered study.
