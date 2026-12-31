# AI and the Everything in the Whole Wide World Benchmark
**Inioluwa Deborah Raji, Emily M. Bender, Amandalynne Paullada, Emily Denton, and Alex Hanna, 2021** · arXiv 2111.15366 · `paper/09_research_craft/raji_everything_benchmark_2111.15366.pdf`
**Read this when you reach:** [Chapter 58.1](../../tutorial/58_building_evals_from_scratch.md) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

A benchmark score can be precise and reproducible while supporting a much narrower conclusion than the surrounding language suggests. A finite collection of image labels or language tasks is often treated as a stand-in for visual understanding, language understanding, or even broadly general capability.

Raji and colleagues ask whether that inference is justified. Their position paper examines the history and framing of influential benchmarks, including ImageNet and GLUE-style task collections. The problem is construct validity: how well the operational measurement represents the ability being claimed. Repeating the same benchmark more carefully cannot by itself close that conceptual gap.

## The key idea, in plain words

A benchmark is a particular dataset, metric, task formulation, and community practice. It is not the capability itself. Its usefulness depends on explaining which inference from performance to capability is warranted, in which context, and with what limitations.

The paper uses the image of a museum claiming to contain everything to expose the mismatch between a finite selection and an unbounded category. The analogy is a reasoning device, not empirical evidence. The substantive argument comes from examining how datasets and tasks were selected, what they omit, and how their scores acquire broader meaning in research discourse.

## The method, step by step

First, distinguish the intended construct from its operationalization. A phrase such as language understanding needs a more explicit account of the behavior and context it is meant to cover.

Second, inspect benchmark history. The Common Task Framework made shared quantitative comparison possible through common data, a common task, and scoring. The authors ask what changes when this practical comparison framework is treated as a measure of general capability.

Third, examine concrete benchmark construction choices. Labels, task availability, licensing, formats, and remaining difficulty can influence what enters a suite. Those choices may be reasonable engineering decisions without yielding comprehensive coverage of an abstract ability.

Finally, limit the claim or improve the evaluation argument. Describe the specific observed behavior, the settings in which it matters, and the untested dimensions. Broader claims require additional conceptual and empirical support. The authors do not deny that benchmarks are useful; they challenge the expansive framing attached to their results.

## What they measured (and what they did not)

This is a **position paper**, not a newly trained model comparison or a controlled intervention. It reports no new accuracy improvement, participant sample, or experimental effect size for its central thesis. Supplying such a number would misrepresent the kind of evidence it offers.

For a concrete numerical detail, the GLUE/SuperGLUE discussion in Section 3 describes the final collections as **eight or nine tasks**, selected through practical filters as well as high-level criteria. These are counts of constituent tasks discussed in the source, not measurements of how much language understanding a model possesses.

The historical account describes the Common Task Framework through **three components**: public training data, participants producing prediction rules, and a scoring referee. That structure explains comparability, not universal validity. The paper's evidence consists of benchmark histories, construction choices, and arguments about the relationship between measurements and claims. Evaluate the argument on those terms rather than demanding a nonexistent leaderboard experiment.

## What to take away

Before reporting a transformer result, complete the sentence: this score is evidence of which behavior, on which data, under which conditions? If the answer is only a broad label such as intelligence or understanding, the interpretation needs more work.

A benchmark can remain useful after its claim is narrowed. It may reveal relative performance on a defined task, expose a specific failure, or support an engineering choice. The mistake is allowing convenience and community prestige to substitute for an argument about what the measurement means.

For a beginner, this creates tractable research opportunities. Carefully documenting an evaluation's scope, constructing diagnostic examples, or identifying a missing domain can contribute knowledge without training the largest model. The contribution still needs evidence that the proposed diagnostic addresses the intended question.

## Where it connects

[Dehghani et al.](dehghani_benchmark_lottery_2107.07002.md) show how changing task selection changes model rankings. [Schaeffer et al.](schaeffer_emergent_mirage_2304.15004.md) investigate how metric choices can alter apparent capability transitions.

[Lipton and Steinhardt](lipton_troubling_trends_1807.03341.md) warn about language that obscures the connection between evidence and claims. Read these together when drafting the motivation and limitations of a benchmark study: methodological precision and conceptual precision are complementary requirements.

## Questions to ask yourself

What is your benchmark intended to measure beyond its literal scoring rule? Which behaviors would count as evidence against that interpretation?

Why were these tasks included and others omitted? Does a high aggregate score hide failures in a context important to your claim? Are you borrowing a benchmark's familiar name as a substitute for explaining its relevance? Which narrower conclusion would remain defensible if the broad capability interpretation were rejected?

## One thing to try

Choose one capability claim from a paper you are reading. Make a claim-to-measurement map containing the abstract construct, operational task, dataset population, scoring rule, and inference connecting the score to the claim. Identify a plausible system that scores well while lacking part of the intended ability. Use that counterexample to propose a narrower claim or a complementary evaluation, clearly labeling it as your own proposal.
