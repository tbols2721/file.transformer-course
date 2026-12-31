# Improving Reproducibility in Machine Learning Research
**Joelle Pineau et al., 2020** · arXiv 2003.12206 · `paper/09_research_craft/pineau_reproducibility_2003.12206.pdf`
**Read this when you reach:** [Chapter 49.6](../../tutorial/49_reproducing_papers.md) · **Difficulty:** 2/5 · **Time:** ~10 min

## The problem (what was broken before)

Reliable ML results require more than a runnable repository. Papers can omit essential training details, use unclear metrics, compare weak baselines, or claim more than the experiments establish. These problems also depend on incentives: authors, reviewers, and conferences influence what information becomes routine to provide.

Pineau and colleagues report on the NeurIPS 2019 reproducibility program. This is a study of a community intervention and its implementation, rather than a new learning algorithm. It is particularly useful when preparing a first public research artifact because it connects everyday documentation choices to the larger process of scientific scrutiny.

## The key idea, in plain words

Make reproducibility part of the research workflow and publication process. The program combines code availability, independent reproduction attempts, and a reporting checklist. Each addresses a different obstacle: inaccessible artifacts, untested empirical claims, or missing methodological information.

A checklist makes omissions visible, but completing one does not prove correctness. Code helps others inspect and rerun a method, but its presence does not guarantee the claim will survive. Independent reports can reveal what is reproducible, what depends on interpretation, and what remains unresolved. The components work best when treated as aids to investigation rather than badges of scientific quality.

## The method, step by step

First, state which meaning of reproducibility is in use. The paper distinguishes repeating work with the same data and analytical tools from changing data, analysis, or both. Other papers use these words differently, so concrete descriptions matter more than labels alone.

Second, encourage authors to provide code and supporting artifacts. Record whether they are available at submission and final publication, and examine how authors and reviewers perceive that availability.

Third, organize a community challenge in which participants investigate accepted papers and publish their findings. The reports preserve practical knowledge about missing details and reproduction difficulties instead of leaving each new reader to rediscover them.

Finally, integrate the ML reproducibility checklist into submission. Its questions cover the specification and reporting needed to understand experiments. Analyze participation and responses to learn what the process achieves and where its limitations remain. This is a feedback loop for improving scientific practice, not a guarantee that a policy causes every observed change.

## What they measured (and what they did not)

Table 1 in the downloaded arXiv v4 reports **6,743 submissions** and a **21.1% acceptance rate** for NeurIPS 2019. It lists code availability as **40% at submission** and **74.4% at camera-ready**. These are reporting and availability measures, not percentages of findings successfully reproduced.

Section 4 reports **173 papers claimed for reproduction** and participation from **73 institutions**, including **63 universities and 10 industrial labs**. Claiming a paper is not the same as completing a successful reproduction. The authors emphasize that reports often provide nuanced accounts rather than a simple pass/fail verdict.

Section 3 also notes that reviewers confirmed code availability for **71.5%** of submissions whose authors reported providing it. That discrepancy illustrates why self-reported checklist answers and independently observed artifacts should be distinguished. The program is not a randomized trial isolating the causal effect of each policy component, and its historical conference figures should not be read as current submission rules.

## What to take away

Use reproducibility questions while designing the study, when they can change what you save and document. Waiting until the paper is complete can reveal that important configurations, intermediate outputs, or data-processing decisions were never preserved.

For a tutorial project, prepare a compact artifact with a clear scope: which claim it supports, which command reproduces the relevant result, expected resource needs, and known limitations. Include enough information to distinguish a successful execution from a successful scientific check. A script exiting normally does not establish that the experimental comparison is valid.

When writing a reproduction report, describe exactly what you attempted and what evidence you obtained. A partial mismatch can be valuable if its cause and uncertainty are documented. Avoid reducing a complex investigation to an unsupported verdict about the original authors.

## Where it connects

[Gundersen and Kjensmo](gundersen_reproducibility_ai_2018.md) study whether AI papers provide the information needed for reproduction. [Raff](raff_independent_reproducibility_1909.06674.md) examines independent implementation attempts.

[Munafò et al.](munafo_manifesto_2017.md) place reporting and incentives within a broader reproducible-science agenda. [Chapter 49](../../tutorial/49_reproducing_papers.md) turns these ideas into an individual project workflow. Read the chapter with the checklist beside your experiment notes, not only beside a finished manuscript.

## Questions to ask yourself

Can another researcher identify the exact claim your artifact is intended to verify? Is the data-processing pipeline documented as carefully as the model?

Which checklist answers can a reviewer confirm directly? Does your code release include a usable entry point and expected outputs? If an independent reproduction differs, what evidence would distinguish an implementation mismatch from a fragile scientific conclusion?

## One thing to try

Perform a dry run of your artifact documentation from a clean project directory or a written simulation of that process. List every unstated input, path, configuration, and interpretation needed to reach the claimed result. Turn each omission into a concrete documentation change. Then ask a reader to summarize what the artifact establishes without relying on a conversation with you.
