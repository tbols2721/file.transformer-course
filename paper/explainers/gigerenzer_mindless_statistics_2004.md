# Mindless statistics
**Gerd Gigerenzer, 2004** · 2004 · [source](https://www.ime.usp.br/~abe/lista/pdfVZSdqrML7E.pdf) · `paper/09_research_craft/gigerenzer_mindless_statistics_web.pdf`
**Read this when you reach:** [Chapter 63.4](../../tutorial/63_evaluating_research_claims.md) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

Researchers can learn the steps of a statistical ritual without learning what the resulting numbers mean. Gigerenzer examines a common hybrid practice: test a null hypothesis, compare with a conventional threshold, and treat rejection as support for an often unspecified research hypothesis.

The paper argues that this routine blends ideas from different statistical traditions while hiding their differences. The consequence is not merely a technical vocabulary problem. It changes what researchers believe a result establishes, what they teach students, and what editors expect to see in a publishable article.

## The key idea, in plain words

Choose statistical tools by the question and their meaning, rather than assuming that one ritual constitutes statistical reasoning. The historical discussion separates Fisherian significance testing from Neyman–Pearson decision theory and points toward a broader statistical toolbox.

The purpose is not to replace every p-value with another mandatory number. It is to recover judgment about hypotheses, alternatives, error rates, estimation, and the scientific context. A method used automatically can become misleading even when the computation itself is correct.

## The method, step by step

1. Identify the inferential question. Are you quantifying compatibility, making a repeated-use decision, estimating an effect, or comparing specified explanations?
2. State the assumptions and hypotheses needed by the chosen method. An unspecified alternative cannot inherit support merely because a null is rejected.
3. Distinguish the observed p-value from a preselected long-run error threshold.
4. Check the interpretation for probability reversal and exaggerated certainty.
5. Examine the reporting culture that encourages the interpretation. The paper discusses teaching, textbooks, researchers, and editors rather than treating misunderstanding as an isolated student error.
6. Choose informative summaries and methods appropriate to the problem, while explaining their limits.

For a beginner in ML, the exercise is to explain a reported statistical quantity without using the words proves or significant. If you cannot say what varies across hypothetical repetitions or what the model assumes, consult the method before borrowing its terminology.

## What they measured (and what they did not)

In “Collective Illusions,” the paper reports Haller and Krauss's survey of **30 statistics teachers**, **39 other psychology professors and lecturers**, and **44 students** from **six German universities**. Participants evaluated **six statements** about a significant test result; none of the statements followed from the given information.

The reported proportions endorsing at least one erroneous interpretation were **100%** of students, **90%** of the other professors and lecturers, and **80%** of statistics teachers. These figures describe that cited survey, not a new representative audit of all researchers by Gigerenzer. They illustrate that completing or teaching a statistics course did not ensure correct interpretation in this sample.

## What to take away

Learning formulas is not enough if the surrounding inference is wrong. A p-value does not give the probability that a favored explanation is true, a guarantee that the null is false, or the probability of obtaining significance in a replication.

Read the historical account with the same care you bring to other methodological arguments. The paper advocates a position and interprets disciplinary practice; its examples are not a complete history of every statistical school. The practical lesson is strongest when you can connect a criticized interpretation to the exact quantity being misread.

For research communication, define error bars and test statistics instead of relying on familiar visual conventions. A reader should not have to infer whether a bar denotes standard deviation, standard error, or a confidence interval. The paper's discussion of editorial practice shows why changing norms requires more than publishing a recommendation once.

## Where it connects

[Wasserstein and Lazar](wasserstein_asa_pvalues_2016.md) provide a later professional statement about p-values. [Cumming](cumming_new_statistics_2014.md) explains an estimation-centered approach. [Chapter 63.4](../../tutorial/63_evaluating_research_claims.md) supplies concrete comparisons in which you can practice matching the statistical tool to the claim.

## Questions to ask yourself

- Does rejecting a null identify the correct mechanism? *No; other explanations and model failures can remain.*
- Is a small p-value a replication probability? *No; replication depends on the generating effect, design, and variability.*
- Would mandating one replacement statistic solve the problem? *Not if researchers continue using it without understanding its meaning.*

## One thing to try

Choose a statistical result from your notes and write its interpretation in ordinary language. Then list three stronger claims that do not follow from it.

Ask a peer to identify whether your interpretation concerns data under a model, an estimated parameter, or a decision rule. If the categories blur, rewrite the sentence and state the missing assumption. Preserve this as a short glossary entry beside the analysis code you use.
