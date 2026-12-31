# Estimating the reproducibility of psychological science
**Open Science Collaboration, 2015** · 2015 · [source](https://uopsych.github.io/psy611/readings/OSC_2015.pdf) · `paper/09_research_craft/osc_reproducibility_web.pdf`
**Read this when you reach:** [Chapter 64.5](../../tutorial/64_ai_research_as_science.md) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

A literature full of statistically significant findings does not directly reveal how often comparable studies recover them. The Open Science Collaboration organized a coordinated replication project to examine that question in a defined sample of psychology research.

The word reproducibility is used here for new studies intended to reproduce earlier findings. Other ML discussions reserve that word for rerunning the same code and data. Keep the operational procedure in view instead of assuming that the same word always denotes the same task. This project collected new evidence; it was not simply an audit of whether analysis scripts execute.

## The key idea, in plain words

Evaluate reproducibility using several complementary criteria and transparent replication procedures. A result can be compared by direction, significance, effect size, confidence interval, and informed judgment. These criteria address related but different questions, so reducing the project to one success percentage loses information.

The paper also makes the sampling frame visible. Its results concern selected experimental and correlational studies from particular journals and publication years. A coordinated project can provide substantial evidence without constituting a random census of all psychology or science.

## The method, step by step

1. Define eligible original studies and organize replication teams around the available expertise and resources.
2. Consult original materials and, where possible, original authors to improve fidelity to the original procedures.
3. Develop protocols and analyses before collecting the replication outcomes, with internal review and public documentation.
4. Conduct the replications and convert results into comparable effect-size representations where appropriate.
5. Compare original and replication findings using multiple criteria rather than relying solely on whether a p-value crosses a threshold.
6. Explore which characteristics predict replication outcomes, while distinguishing these correlational analyses from causal explanations.

For ML, a corresponding protocol should state whether it repeats training on new seeds, reimplements a method, changes the data, or repeats a downstream claim in a new setting. These changes test different forms of robustness. Calling all of them a replication without specifying the change makes disagreement harder to interpret.

## What they measured (and what they did not)

The abstract reports **100 replications** of studies from **three psychology journals**, with originals published in **2008**. **97%** of original studies had statistically significant results, compared with **36%** of replications. **47%** of original effect sizes fell within the replication's **95% confidence interval**, and **39%** of effects were subjectively judged to replicate.

For the subset expressed on the correlation scale, the paper reports mean original effect size **0.403** and mean replication effect size **0.197**. Table 1 and the effect-size discussion give the relevant subsets and dispersion. These criteria are not interchangeable estimates of a single binary truth rate. A nonsignificant replication is not automatically proof that the original effect was absent.

## What to take away

Replications update evidence rather than deliver infallible verdicts. Differences can arise from sampling variation, inflated original estimates, contextual differences, or limitations of either study. The paper discusses uncertainty about the causes of reproducibility outcomes and the need for cumulative evidence.

Do not translate the headline into a claim that most scientists fabricated results. The project measures outcomes, not motives. Nor does close procedural fidelity guarantee that every relevant contextual variable was preserved. These limitations are reasons to inspect protocols and effects, not reasons to disregard replication evidence.

For a beginner, the constructive lesson is to make the comparison legible: what was repeated, what changed, what criterion was specified, and how much uncertainty remains? Reporting that structure is more informative than a dramatic replicated/failed label alone.

## Where it connects

[Button and colleagues](button_power_failure_2013.md) explain why noisy selected original effects can be difficult to recover. [Pineau and colleagues](pineau_reproducibility_2003.12206.md) discuss institutional practices supporting reproducibility in ML. [Chapter 49](../../tutorial/49_reproducing_papers.md) teaches how to scope a reproduction and investigate disagreement without overclaiming its cause.

## Questions to ask yourself

- Are the reported percentages contradictory? *No; they use different criteria for comparing results.*
- Does nonsignificance establish no effect? *No; effect estimates and their uncertainty remain necessary.*
- Does this project measure all of psychology? *No; its sampling frame and feasible study selection limit generalization.*

## One thing to try

Design a replication card for a paper you can run. Specify the original claim, the procedure you will preserve, deliberate differences, and the criteria you will use to compare results.

Include effect estimates and uncertainty alongside any binary success label. Write in advance how you will describe a result that agrees in direction but is too imprecise to resolve the claimed effect. That sentence prevents a threshold alone from deciding your scientific interpretation.
