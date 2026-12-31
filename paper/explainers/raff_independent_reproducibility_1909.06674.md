# A Step Toward Quantifying Independently Reproducible Machine Learning Research
**Edward Raff, 2019** · arXiv 1909.06674 · `paper/09_research_craft/raff_independent_reproducibility_1909.06674.pdf`
**Read this when you reach:** [Chapter 49.1](../../tutorial/49_reproducing_papers.md) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

Code release is valuable, but it does not answer whether a paper describes its method well enough for an independent implementation. The code may contain essential details absent from the text, or its behavior may differ from the stated algorithm. Reusing it can conceal those discrepancies.

Raff studies independent reproduction by examining a substantial collection of implementation attempts made without reading the original authors' code. The paper asks which observable features of a publication are associated with success. It is valuable both for its data and for its explicit limitations: this is a retrospective observational study with judgment calls, not a randomized experiment on writing practices.

## The key idea, in plain words

Measure actual implementation outcomes rather than assuming that a particular reporting feature guarantees reproducibility. Then examine which paper characteristics are associated with those outcomes.

The word independent has a concrete meaning here: the implementation does not borrow the original source code. It does not mean the researcher has no background knowledge, never uses standard libraries, or cannot ask authors questions. The success criteria also tolerate differences where the underlying claim is reproduced. Understanding those operational definitions is necessary before interpreting the headline percentage.

## The method, step by step

First, select eligible historical implementation attempts. The study excludes cases where the original code was inspected before successful reproduction and cases involving close relationships with the original authors. Papers cover topics arising from the researcher's interests, rather than a random sample of all ML.

Second, define reproduction success. The paper uses criteria based on confirming most claims, approximate quantitative agreement, and preservation of comparative rankings, with flexibility for different types of contribution.

Third, record paper characteristics such as descriptions of hyperparameters, pseudocode, experimental details, and author responses. Some features are relatively objective; others require explicit subjective coding rules.

Finally, analyze associations with reproduction outcomes and discuss alternative explanations. A feature correlated with success may stand in for clarity, topic difficulty, researcher expertise, or other unmeasured factors. The analysis can motivate better reporting and further studies, but it does not prove that adding a particular feature causes a paper to become reproducible.

## What they measured (and what they did not)

Section 2 reports **255 papers**, published from **1984 through 2017**, with first implementation attempts during **2012–2017**. Of these, **162**, or **63.5%**, were successfully reproduced under the study's criteria; **93** were not.

The main success definition requires confirmation of **at least 75% of claims**. For comparative rankings, the paper describes agreement with **at least 90%** of the reported rankings; it also allows other criteria, including results within **10%** as a last resort. These are the study's operational choices, not universal standards for reproduction.

The researcher records **26 attributes** per paper. The feature-coding section estimates about **20 minutes per paper** for recording them, while noting that preparation and data collection extended over approximately **six months**. That is not the time required to implement each method.

The reported success rate is conditional on selected topics, a particular reproducer's expertise, available effort, and flexible judgment rules. It is not a representative estimate for all ML publications, and an unsuccessful attempt does not establish that the original claim is false.

## What to take away

Write for a reader who must reconstruct the method from the paper. Specify the assumptions, algorithm, preprocessing, tuning, and evaluation decisions that determine behavior. Code should make the description easier to inspect, not serve as the only place essential scientific choices exist.

For a first reproduction project, adopt explicit success criteria before seeing the outcome. A claim about relative ordering differs from a claim about an exact numerical score or computational complexity. State which one you will investigate and what tolerance is scientifically justified.

Keep an ambiguity log. Record what the source says, what it leaves unspecified, how you resolved the gap, and whether another plausible resolution could change the conclusion. This makes the reproduction useful even when it remains incomplete and reduces the temptation to reinterpret success after results arrive.

## Where it connects

[Gundersen and Kjensmo](gundersen_reproducibility_ai_2018.md) provide the documentation-based framework that this study helps interrogate. [Pineau et al.](pineau_reproducibility_2003.12206.md) describe how independent reports can support community learning.

[Whitesides](whitesides_writing_paper_2004.md) treats writing as part of clarifying the research, and [Chapter 49](../../tutorial/49_reproducing_papers.md) supplies a practical reproduction workflow. Together these readings connect readable methods, executable artifacts, and explicit criteria for what a result establishes.

## Questions to ask yourself

What exactly would count as reproducing the main claim? Is your criterion numerical agreement, ranking agreement, or qualitative behavior?

Which implementation details came from the paper, and which came from your experience? Did you inspect original code before claiming independence? How might topic selection and your expertise affect success? Can you describe an unsuccessful attempt without turning uncertainty into an unsupported accusation?

## One thing to try

Before implementing a paper, write a reproduction contract containing the main claim, evidence needed, allowed information sources, resource budget, and success criteria. Add a table for ambiguities and decisions. When the work ends, evaluate the original contract without silently changing its criteria. Report any justified revisions separately, along with the evidence that prompted them.
