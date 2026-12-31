# The Benchmark Lottery
**Mostafa Dehghani et al., 2021** · arXiv 2107.07002 · `paper/09_research_craft/dehghani_benchmark_lottery_2107.07002.pdf`
**Read this when you reach:** [Chapter 63.7](../../tutorial/63_evaluating_research_claims.md) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

A method can rise to the top of a benchmark because its strengths happen to match the selected tasks. Another reasonable task mixture may favor a different method. Even when every individual score is correct, an aggregate ranking can therefore encourage a stronger claim of general superiority than the evidence supports.

Dehghani and colleagues call this the benchmark lottery. They examine task selection, aggregation, community preferences, and the changing state of benchmarks. Their argument is not that measurement is pointless. It is that shared evaluation choices shape which methods appear successful and, over time, which directions researchers pursue.

## The key idea, in plain words

A benchmark embeds a judgment about what matters. Choosing tasks, weights, metrics, and evaluation conventions creates an implicit target. An algorithm that aligns well with that target may look broadly superior even when its advantages are conditional.

The paper combines empirical sensitivity analyses with discussion of research practice. Recomputing rankings under different task subsets reveals one source of fragility. Examining a benchmark's history reveals another: available techniques, familiar tricks, saturation, and repeated reuse change what a score means. A benchmark is part of an evolving research process, not a timeless neutral instrument.

## The method, step by step

First, collect per-task results rather than only the published aggregate. Without that detail, it is impossible to inspect which tasks drive a ranking.

Second, recompute rankings under different subsets or categories. Compare top-ranked methods and rank correlations to see whether the preferred method is stable. The subsets are diagnostic probes; selecting whichever subset favors your model would recreate the problem.

Third, examine aggregation rules. A simple mean assigns implicit importance through task selection, scale, and available headroom. Related tasks can give some domains more influence than intended. Alternative aggregation rules also encode assumptions and should be justified.

Finally, connect the sensitivity analysis to benchmark governance. The paper discusses guidelines, statistical evaluation, and living benchmarks that evolve as weaknesses become clear. Documenting benchmark versions and evaluation choices makes this evolution interpretable rather than silently changing the target.

## What they measured (and what they did not)

Section 3.1.1 analyzes **eight SuperGLUE tasks** and produces rankings of **55 models**, examining top-k entries for **k = 1, 3, 5, and 10**. The purpose is to test how task combinations change which models appear best, not to declare a new universally superior architecture.

Section 3.1.2 evaluates **32 models** on **19 VTAB tasks**, grouped into natural, specialized, and structured categories. The structured category's ranking has approximately **0.7 Kendall correlation** with the full VTAB ranking. That numerical result illustrates substantial agreement alongside meaningful differences; it is not evidence that rankings are completely random.

The paper also studies Long Range Arena and RL Unplugged and discusses examples from other fields. Its broader claims about community incentives combine these analyses with argument and cited literature. The measured ranking sensitivity does not by itself quantify how much scientific progress has been lost or establish that every task selection is equally defensible.

## What to take away

Report the per-task evidence behind an aggregate. Explain why those tasks represent the question you want to answer, and distinguish a prespecified primary comparison from exploratory sensitivity analyses. A reader should be able to see whether an apparent gain is broad or concentrated.

For a transformer project, a useful question is whether the proposed mechanism predicts improvement on particular task properties. If it does, design the evaluation around that prediction and explain its scope. Averaging unrelated tasks may obscure the mechanism rather than test it.

Do not respond to ranking instability by searching for a favorable presentation. Treat it as evidence about the limits of the original conclusion. Sometimes the correct result is that methods have different strengths, and the preferred choice depends on a clearly specified use case.

## Where it connects

[Raji et al.](raji_everything_benchmark_2111.15366.md) ask whether a benchmark represents the claimed construct. [Demšar](demsar_classifier_comparisons_2006.md) provides tools for comparing classifiers across datasets while respecting the unit of analysis.

[Musgrave et al.](musgrave_metric_learning_2003.08505.md) show how evaluation details can distort a field's apparent progress. [Chapter 63](../../tutorial/63_evaluating_research_claims.md) helps separate the observed result from the broader claim being made about it.

## Questions to ask yourself

Which tasks carry the largest influence in your aggregate, and why? Are closely related datasets effectively receiving extra weight?

Would a reasonable alternative task mixture change the preferred method? Was the primary evaluation chosen before results were inspected? Do changes in benchmark version, preprocessing, or community practice make older scores directly comparable? What scientific question is answered by the aggregate that is not already clearer in the per-task results?

## One thing to try

Take a published results table with per-task scores and write a sensitivity-analysis plan before recomputing anything. Specify which task groupings are scientifically meaningful and which aggregation choices you will inspect. Afterward, report every planned comparison and explain where the conclusion changes. Preserve the original primary result alongside the sensitivity analysis so readers can distinguish diagnosis from selective reframing.
