# Sample Size Justification
**Daniël Lakens, 2022** · 2022 · [source](https://pure.tue.nl/ws/files/214011492/collabra_2022_8_1_33267.pdf) · `paper/09_research_craft/lakens_sample_size_web.pdf`
**Read this when you reach:** [Chapter 63.4](../../tutorial/63_evaluating_research_claims.md) · **Difficulty:** 4/5 · **Time:** ~10 min

## The problem (what was broken before)

A sample-size statement often gives a number without explaining what that number allows the study to learn. Lakens argues that the justification should connect available data to the researcher's inferential goal. A familiar convention is not automatically an informative design.

This is useful for ML because sample can mean several things: test examples, independently trained models, datasets, or participants in a human evaluation. The relevant unit depends on the claim. A large count at one level cannot automatically compensate for little evidence at another. Identify the target of inference before borrowing a sample-size rule.

## The key idea, in plain words

Explain the information your planned sample can provide. The paper reviews several legitimate routes, including studying an entire finite population, acknowledging resource constraints, planning for precision, and conducting an a priori power analysis.

Different routes answer different questions. Power planning asks whether a specified effect can be detected with a stated probability under assumptions. Precision planning asks how narrowly a parameter can be estimated. A budget constraint can be honest and relevant, but it should be accompanied by an account of what remains unresolved at that budget.

## The method, step by step

1. Define the inferential goal and the population or process to which the result should apply.
2. Identify the smallest effect that would matter scientifically or practically, if that concept suits the question.
3. Choose a justification appropriate to the goal and constraints. Table 1 provides the overview.
4. State assumptions about effect sizes, variability, error rates, and the analysis model.
5. Examine sensitivity across plausible effects or assumptions instead of treating an uncertain estimate as known.
6. Explain the resulting limits. If the study cannot distinguish negligible from meaningful effects, say what evidence it can still contribute.

For an ML experiment, a useful adaptation is to separate the number of evaluation items from training repetitions and to specify the dependence structure. Planning software cannot repair a mistaken assumption that correlated outputs are independent observations. The paper's general principle is informational value; this ML-specific warning is an application of it.

## What they measured (and what they did not)

Table 1 describes **six** justification categories, including an explicit no-justification category for cases where researchers should acknowledge that a reason was absent. This taxonomy is not a measured ranking of methods.

In the section on a priori power analysis, the paper gives an example targeting standardized effect **d = 0.4**, **90% power**, and **alpha = 0.05**. It reports **133 participants per condition** for a two-sided independent t-test and **136 per condition** for the planned equivalence test, leading to **272 participants total** to support both objectives. These are design calculations under specified assumptions, not observed participant outcomes and not recommended counts for ML runs.

## What to take away

A good justification is an argument another researcher can inspect. It should reveal why the chosen design is informative, what assumptions drive the calculation, and how conclusions change if those assumptions are wrong.

Avoid observed or retrospective power as a substitute for interpreting an already obtained estimate and interval. Also avoid using a selected large published effect as unquestioned planning truth. The broader lesson is to examine uncertainty about the effect you are planning around.

When resources are limited, explain the constraint directly and narrow the claim. A small pilot may estimate variability or reveal feasibility problems without settling a scientific comparison. Describe that contribution accurately. Conversely, having access to many observations does not eliminate the need to define the question and its relevant practical effect.

The paper also distinguishes heuristics from tailored calculations. A heuristic can have an identifiable rationale and domain of use, but repeating a number because neighboring papers use it is weak justification.

## Where it connects

[Button and colleagues](button_power_failure_2013.md) explain the consequences of weakly powered designs. [Cumming](cumming_new_statistics_2014.md) emphasizes precision and cumulative evidence. [Chapter 63.4](../../tutorial/63_evaluating_research_claims.md) links effect sizes, practical thresholds, and statistical comparisons in this tutorial.

## Questions to ask yourself

- Is a resource limit a sample-size justification? *It can be, if stated honestly with the design's information limits.*
- Are power and precision the same objective? *No; detecting a specified effect and estimating it accurately are distinct goals.*
- Does a calculated sample guarantee success? *No; it depends on assumptions and remains probabilistic.*

## One thing to try

Write a sample-size paragraph for your next study without starting with a number. Start with the decision, effect of interest, and independent unit of evidence.

Then state the available resources and the analysis that could justify the planned sample. Identify a plausible assumption change that would make the design inadequate. Your final paragraph should explain both what the study can resolve and what an inconclusive result would leave open.
