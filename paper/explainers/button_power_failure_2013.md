# Power failure: why small sample size undermines the reliability of neuroscience
**Katherine S. Button et al., 2013** · 2013 · [source](https://www.stat.columbia.edu/~gelman/communication/Button2013.pdf) · `paper/09_research_craft/button_power_failure_web.pdf`
**Read this when you reach:** [Chapter 63.4](../../tutorial/63_evaluating_research_claims.md) · **Difficulty:** 4/5 · **Time:** ~10 min

## The problem (what was broken before)

Small studies have difficulty detecting real effects, but the damage is not limited to missed discoveries. When only statistically significant outcomes are emphasized, the surviving estimates can be exaggerated and the positive findings less reliable. Button and colleagues connect these consequences to evidence about study power in neuroscience.

Power is the probability that a specified test detects an effect of a specified size under its assumptions. It is not the probability that an observed significant finding is true. The paper explains why these probabilities are related while keeping them distinct. That distinction is essential before applying its lessons to repeated ML experiments.

## The key idea, in plain words

Study size should be justified by the information the design can produce. An underpowered experiment is a noisy filter: it misses many real effects, and unusually favorable noise helps some estimates pass the significance threshold.

The authors combine methodological explanation with a review of meta-analyses. A meta-analysis combines results from studies addressing a related question. Here its summary effect supplies a reference effect size for estimating the power of contributing studies. That reference is itself uncertain and potentially biased, which limits the resulting power estimates.

## The method, step by step

1. Search for neuroscience meta-analyses within the stated sampling frame and apply eligibility criteria.
2. Extract summary effects and information about the individual studies, including their sample sizes.
3. Avoid counting overlapping study samples repeatedly when selecting among meta-analyses.
4. Estimate each study's power to detect the corresponding meta-analytic effect at the specified significance level.
5. Summarize the power distribution and compare the number of significant studies with the number expected under the model.
6. Examine additional evidence in particular subfields and discuss consequences for study design and reporting.

For an ML application, define what varies across repetitions before planning a sample size. More test examples do not substitute for more independent training runs when the uncertainty of interest is training variability. Conversely, repeating training on one fixed dataset does not characterize variation across data populations. This is an application of design reasoning, not a calculation reported in the neuroscience paper.

## What they measured (and what they did not)

The Results section reports **48 eligible articles**, containing **49 meta-analyses** and **730 primary studies**. Estimated median statistical power was **21%**, using a nominal significance level of **5%** and the meta-analytic reference effects.

The analysis found **349** nominally significant studies where **254** were expected, with **p < 0.0001** for the excess-significance comparison. Excluding a group of unusually high-power meta-analyses reduced median power to **18%**. These are results for the selected literature and assumptions, not universal power estimates for neuroscience, psychology, or ML. The authors warn that inflated meta-analytic effects can make the power estimates optimistic.

## What to take away

Do not use a published significant effect uncritically as the target for planning a new study. If selection inflated it, a replication planned around that estimate can also be too small. State the scientifically relevant effect and the basis for expecting or detecting it.

A small experiment can still be useful as a pilot or a deliberately narrow measurement. Its value depends on the question and the uncertainty it leaves. Avoid converting an imprecise estimate into a strong null conclusion or treating significance as proof of practical importance.

The paper's ethical and resource discussion also applies to compute planning: an experiment that cannot distinguish the outcomes relevant to a decision may spend resources without answering its question. The response is better design, honest scope, or collaboration, rather than automatically demanding the largest possible run.

## Where it connects

[Ioannidis](ioannidis_false_findings_2005.md) provides the model connecting power and credibility among positive findings. [Lakens](lakens_sample_size_2022.md) explains several ways to justify sample size. [Bouthillier and colleagues](bouthillier_benchmark_variance_2103.03098.md) show why ML benchmark uncertainty requires attention to several sources of variation.

## Questions to ask yourself

- Does low power only increase false negatives? *No; selection among significant results can also exaggerate estimates and reduce positive findings' credibility.*
- Is 21% a direct property of every neuroscience study? *No; it summarizes estimates from a selected review with reference-effect assumptions.*
- Is a small pilot worthless? *No; its claim must match the information it can provide.*

## One thing to try

Write the effect that would matter for your next model comparison and identify the independent unit of evidence. List the variability sources your design includes and excludes.

Before choosing more runs, decide whether you need greater precision for a mean, a reliable directional comparison, or evidence across datasets. Record why the planned sample answers that goal and what an inconclusive result would mean.
