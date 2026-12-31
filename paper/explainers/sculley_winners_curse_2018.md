# Winner’s Curse? On Pace, Progress, and Empirical Rigor
**D. Sculley, Jasper Snoek, and Ali Rahimi, 2018** · 2018 · [source](https://openreview.net/references/pdf?id=ByyQG51Df) · `paper/09_research_craft/sculley_winners_curse_web.pdf`
**Read this when you reach:** [PhD §P3.5](../../tutorial/00_phd_research_3_phd_research_in_ai.md) · **Difficulty:** 2/5 · **Time:** ~10 min

## The problem (what was broken before)

Fast progress and rapid publication can encourage researchers to seek a clear benchmark win before they understand why it occurred. A result may reflect weak tuning of the baseline, an unexamined component, or a fortunate choice among many attempted experiments. The field can accumulate impressive-looking improvements without a matching accumulation of reliable knowledge.

Sculley, Snoek, and Rahimi examine this tension in a short ICLR workshop position paper. The downloaded version lists those three authors. It draws on contemporary empirical studies and proposes changes to research incentives, reporting, and review. Its contribution is an argument about how ML research should learn from experiments.

## The key idea, in plain words

Reward experiments that explain behavior, not only experiments that produce a winning score. Strong baselines, ablations, analysis of data subsets, sanity checks, and documented failures can reveal whether a method's apparent advantage is real and where it applies.

The paper also shifts attention from individual intentions to collective conditions. Many well-intentioned researchers exploring related ideas can collectively create selection effects. Publication pressure, unequal compute, and reviewer workload influence which findings become visible. Improving rigor therefore involves both personal habits and the structures that decide what work receives attention and credit.

## The method, step by step

First, examine case studies where deeper empirical analysis changed the interpretation of recent progress. The paper discusses tuning studies in language modeling and GANs, implementation variability in reinforcement learning, and comparisons with simple baselines.

Second, identify incentives that can discourage such investigations. A quick positive result is easier to frame as a contribution than a careful account of limitations. Large differences in available compute can also make nominally similar comparisons unequal.

Third, make the experimental record more complete. The authors propose documenting tuning methodology, testing components through ablations, examining meaningful slices of data, and using counterfactual or unusual inputs as sanity checks.

Finally, change how findings are communicated and evaluated. Suggestions include sharing timestamped experiment notes, supporting richer publication formats, recognizing contributions within collaborations, and improving review tools and standards. These are proposals for discussion, not interventions whose effects the paper experimentally measures.

## What they measured (and what they did not)

The paper reports **no new controlled model benchmark** and no measured effect size for adopting its recommendations. Section 2 is an informal synthesis of other studies, and Section 3 supplies contextual examples about the scale and incentives of the field.

For numerical specificity, Section 3 cites an architecture-search example using **450 GPUs for seven days**. This is a cited resource example, not computation performed for this position paper and not a current resource requirement. Section 4 explicitly proposes reporting **at least one negative result** and suggests an additional review per extra empirical-results page as a possible publication mechanism. Those numbers are prescriptions, not validated optimum policies.

The source also contains a citation mismatch in its language-model case-study paragraph: the LSTM/Penn Treebank tuning result belongs to the Melis study discussed in this shelf. When checking the underlying result, consult that primary paper. A useful methodological essay should itself be read critically, with claims traced to the evidence rather than accepted because its recommendations sound reasonable.

## What to take away

Define the knowledge your project should add even if the new method does not win. A carefully controlled explanation of a failure, a boundary condition, or an unexpectedly strong baseline can be scientifically informative. It still requires a clear question and evidence, rather than an unstructured list of unsuccessful experiments.

For a beginner, preserve a chronological research notebook alongside cleaned-up results. It records which decisions preceded observations and which were responses to them. This helps separate discovery from confirmation and makes the final narrative more honest.

Use ablations thoughtfully. Removing a component may change optimization, capacity, or compute as well as the intended mechanism. Explain what each intervention isolates and what remains confounded. More rows in a table do not automatically mean a stronger causal explanation.

## Where it connects

[Lipton and Steinhardt](lipton_troubling_trends_1807.03341.md) examine related problems in scholarship and explanation. [Melis et al.](melis_language_model_evaluation_1707.05589.md) provide a concrete strong-baseline study, while [Lucic et al.](lucic_gans_created_equal_1711.10337.md) investigate tuning and GAN evaluation.

[Bourne and Korngreen](bourne_reviewers_2006.md) help translate these lessons into constructive reviewing. A reviewer can ask what a comparison establishes and what evidence would strengthen it without demanding an arbitrary collection of additional experiments.

## Questions to ask yourself

What would remain informative if your proposed method lost? Which experimental choice could explain the win without the mechanism you propose?

Have you preserved negative outcomes and tuning history? Does an ablation isolate a component or change several relevant factors at once? Are you requesting more experiments because they distinguish explanations, or simply because additional results make a paper look more substantial?

## One thing to try

Write a contribution statement for a project without using a leaderboard ranking. State the question, the uncertainty being reduced, the experiment that reduces it, and a possible result that would contradict your expectation. Then design one focused negative control or ablation. Record its rationale before running it and commit to reporting the outcome even if it weakens your preferred explanation.
