# State of the Art: Reproducibility in Artificial Intelligence
**Odd Erik Gundersen and Sigbjørn Kjensmo, 2018** · 2018 · [source](https://cdn.aaai.org/ojs/11503/11503-13-15031-1-2-20201228.pdf) · `paper/09_research_craft/gundersen_reproducibility_ai_web.pdf`
**Read this when you reach:** [Chapter 49.1](../../tutorial/49_reproducing_papers.md) · **Difficulty:** 2/5 · **Time:** ~10 min

## The problem (what was broken before)

Researchers frequently call for reproducible AI, but the term can mean several different things. Running the original program again, independently implementing the method, and testing the method on new data require different evidence and documentation.

Gundersen and Kjensmo develop a framework for those distinctions and survey what published AI papers document. Their study makes missing information measurable. It also presents an important interpretive challenge: a documentation score is a proxy for reproducibility, not an observed outcome from actually rebuilding every experiment. Keeping that distinction clear is essential when using the paper's results.

## The key idea, in plain words

Separate the method, the data, and the complete experiment. A research claim can concern a conceptual algorithm rather than only one program on one dataset. Independent implementation and new data can test whether the conclusion extends beyond that original setup.

The authors define degrees of reproducibility and corresponding documentation measures. These measures help identify which information is available for another team. They are useful planning tools, but availability alone cannot establish that the experiment is correct or that an independent attempt will succeed. A beautifully documented error remains an error, while missing details can sometimes be recovered through additional investigation.

## The method, step by step

First, define the reproduction target. The paper's R1 category uses the same implementation and data. R2 uses an alternative implementation on the same data. R3 uses an alternative implementation and different data, asking whether the broader conclusion persists.

Second, identify documentation variables for experiment, data, and method. These include the information needed to understand what was run and how the result supports the claim.

Third, inspect a sample of conference papers and record the variables using the proposed metrics. Compare documentation levels and changes across conference years. Because the measurements depend on the coding framework, the definitions should be read alongside the reported scores.

Finally, interpret the findings as evidence about documentation practices. The authors argue that incomplete reporting impedes reproduction. To establish actual reproduction success, a separate study must attempt the implementations and evaluate their results. This distinction also helps a beginner choose between a documentation audit and a reproduction experiment as two different research projects.

## What they measured (and what they did not)

The survey examines **400 papers**, with **100** from each of IJCAI **2013 and 2016** and AAAI **2014 and 2016**. The research-method section notes that **50 IJCAI 2013 papers** were an exception to otherwise random selection. That sampling detail matters when interpreting the study's coverage.

The abstract reports that none of the surveyed papers documents every variable in the framework, and that the factor-level metrics indicate roughly **20–30%** of the variables are documented. It also reports a statistically significant increase over time for **one** metric, while the others show no change. The framework contains **six metrics** spanning **three degrees** of reproducibility.

These are documentation findings. They do not mean that an attempted independent reimplementation failed for every paper, because the study did not perform that experiment. Nor do the historical conference samples describe current AI reporting. Read the paper as a framework and a dated empirical snapshot, with its measurement assumptions visible.

## What to take away

State precisely what your reproduction will test. Matching the original implementation's output can reveal execution problems, but it does not independently verify the method description. An independent implementation can expose discrepancies between prose and code. New data can test a broader claim, while introducing additional reasons results may differ.

For your own paper, document all three layers even if the project tests only one reproduction target. Explain the conceptual method, identify the data and transformations, and preserve the executable experiment. Readers should not have to infer the algorithm solely from a repository or infer the preprocessing solely from a performance table.

Use missing documentation as a concrete observation, not an accusation. Record which detail is absent, why it matters, and which reasonable interpretations remain. That creates a useful basis for clarification and a transparent account of your own implementation decisions.

## Where it connects

[Raff](raff_independent_reproducibility_1909.06674.md) explicitly studies implementation attempts, providing a valuable contrast to documentation proxies. [Pineau et al.](pineau_reproducibility_2003.12206.md) describe reporting checklists and a community reproduction program.

[Chapter 49](../../tutorial/49_reproducing_papers.md) helps turn the taxonomy into a scoped project. [Feynman](feynman_cargo_cult_science_1974.md) reminds you that transparent reporting is useful because it enables searching criticism, not because a complete artifact automatically proves the conclusion.

## Questions to ask yourself

Are you checking a program, a method description, or a conclusion across data? Which parts of the original setup will be retained and which changed?

Does your claimed reproducibility rate come from actual attempts or from a documentation rubric? Could a missing detail plausibly change the result? If a new implementation disagrees, what checks would distinguish your own bug from an ambiguity or error in the original description?

## One thing to try

Choose a paper and produce a documentation map with separate method, data, and experiment columns. For each item, cite where it is specified or mark it missing. Then define one feasible reproduction target and list the assumptions required to proceed. Keep this map with the final report so readers can distinguish source information from choices introduced during the reproduction.
