# The ASA's Statement on p-Values: Context, Process, and Purpose
**Ronald L. Wasserstein and Nicole A. Lazar, 2016** · 2016 · [source](https://errorstatistics.com/wp-content/uploads/2019/01/wasserstein-lazar-asa-statement-pub.pdf) · `paper/09_research_craft/wasserstein_asa_pvalues_web.pdf`
**Read this when you reach:** [Chapter 63.4](../../tutorial/63_evaluating_research_claims.md) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

A p-value is often asked to answer questions it was not designed to answer: whether a hypothesis is true, whether an effect is important, or whether a study should be believed. Wasserstein and Lazar introduce the American Statistical Association's statement to clarify common ground about interpretation and practice.

The article combines context about the statement's development with the statement itself. Read the definition and principles together. Removing a single sentence from that context can produce another mechanical rule, which is precisely the problem the statement seeks to address.

## The key idea, in plain words

A p-value describes how incompatible a statistical summary is with a specified model, under that model's assumptions. It is not the probability that the null hypothesis is true, and it is not the probability that the observed data arose from chance alone.

Scientific judgment requires the study design, measurement quality, effect size, uncertainty, assumptions, and other relevant evidence. A numerical threshold can be part of a decision procedure, but it cannot replace that broader reasoning. The statement also emphasizes that selective reporting prevents valid interpretation of the reported analyses.

## The method, step by step

Use the statement's principles as questions for a result, rather than a new pass/fail checklist:

1. What model and assumptions define the p-value? Identify the null and the statistic, and ask what model failures could produce the observed incompatibility.
2. Is the prose incorrectly converting a probability about data under a model into a probability about the model itself?
3. Is a conclusion based only on crossing a threshold, or does the evidence support the claimed scientific importance?
4. Were the analyses and reporting choices disclosed? Selection can make an isolated p-value misleading.
5. What effect magnitude and uncertainty accompany the test? Statistical significance does not measure effect size.
6. What does the result say in context? Neither a large nor a small p-value supplies a complete measure of evidence by itself.

For a model comparison, first specify the independent unit and comparison procedure. A p-value from treating correlated predictions as independent can be numerically precise while answering the wrong statistical question.

## What they measured (and what they did not)

This is a professional statement and explanatory editorial, not a new empirical benchmark. It presents **six principles**. The frequently discussed threshold **0.05** appears as an example of an overused bright line, not as a recommended universal decision rule.

The statement says that a p-value near **0.05**, considered alone, offers only weak evidence against a null hypothesis. It also explains why a very small p-value can accompany a scientifically minor effect in a sufficiently precise study, while an important effect may fail a threshold in an imprecise one. No new sample, estimated treatment effect, or measured improvement from adopting the statement is reported in this PDF.

## What to take away

Avoid probability reversal. To interpret a p-value, keep the assumed model in the sentence. To make a claim about an effect, report the estimate and its uncertainty in units that matter for the research question.

A nonsignificant result is not a demonstration of equivalence. If your goal is to show that a new method is close enough to a baseline, the relevant tolerance and design need to be specified. Similarly, a significant improvement is not automatically worth its compute, memory, or deployment cost. These are consequences for research design, not additional findings of the statement.

The article does not settle every disagreement about statistical foundations or demand a single replacement method. Its conclusion emphasizes that no numerical index should stand in for scientific reasoning. Switching to confidence intervals or Bayesian quantities without learning their meanings can preserve the same ritual under a new name.

## Where it connects

[Gigerenzer](gigerenzer_mindless_statistics_2004.md) examines the history and psychology of statistical rituals. [Cumming](cumming_new_statistics_2014.md) develops estimation and cumulative evidence as a practical alternative emphasis. [Chapter 63.4](../../tutorial/63_evaluating_research_claims.md) connects statistical procedures to specific model-comparison questions.

## Questions to ask yourself

- Is p the probability the null is true? *No; it is calculated under a specified model rather than assigning that model a probability.*
- Does significance measure importance? *No; magnitude, uncertainty, and the practical question are separate.*
- Does a large p-value prove equality? *No; it can also reflect an uninformative or unsuitable study.*

## One thing to try

Find a sentence in your writing that uses significant or nonsignificant. Rewrite it to name the comparison, effect estimate, uncertainty, and the scope of the inference.

Add a separate sentence explaining the decision you would make and why the effect matters for that decision. Check that the second sentence does not smuggle practical importance into a statistical threshold. Keep the numerical test only where its assumptions and role are clear.
