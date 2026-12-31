# Are GANs Created Equal? A Large-Scale Study
**Mario Lucic et al., 2017** · arXiv 1711.10337 · `paper/09_research_craft/lucic_gans_created_equal_1711.10337.pdf`
**Read this when you reach:** [Chapter 63.2](../../tutorial/63_evaluating_research_claims.md) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

Generative adversarial networks produced many new objectives and impressive sample images, but that did not make their relative merits easy to establish. Different papers used different architectures, hyperparameters, search budgets, and evaluation measures. A better-looking gallery could reflect selective examples; a better score could reflect more attempts.

Lucic and colleagues investigate these confounds through a large comparative study. Their question is deliberately practical: when competing GAN formulations receive systematic evaluation, how much of the apparent progress survives? For a beginner, the paper is an example of research that contributes by improving comparison rather than inventing another model.

## The key idea, in plain words

A method's observed performance depends on the resources spent finding a good configuration. Report how results change with that budget, and examine the distribution of outcomes rather than only its most favorable point.

Evaluation also needs more than a convenient scalar. Fréchet Inception Distance, or FID, compares feature distributions of generated and real images, but it cannot answer every question about a generator. The paper studies its behavior and introduces controlled synthetic tasks where sample quality and coverage can be assessed separately. Better experimental instruments can reveal distinctions that a leaderboard compresses away.

## The method, step by step

First, select several GAN objectives and use a common architecture to reduce architectural confounding. This is a pragmatic control, not proof that the same architecture is optimal for every objective.

Second, vary training and method-specific hyperparameters through random search. Explore both broadly chosen ranges and ranges informed by another dataset. Repeat and summarize the resulting performance as the available search budget changes.

Third, examine the metric. Compare real-data subsets to estimate the FID expected from sampling alone, remove classes to test sensitivity to missing modes, and change the feature encoder to inspect ranking stability.

Finally, construct simpler generative tasks with known structure. These permit approximate precision and recall measurements: whether generated samples fit the target family, and whether the generator covers that family. The controlled tasks complement the image benchmarks rather than replacing them. A metric is useful when its interpretation matches the research question.

## What they measured (and what they did not)

The downloaded v4 reports comparisons on **four** image datasets: MNIST, Fashion-MNIST, CIFAR-10, and CelebA. The footnote on PDF page 2 estimates the experimental workload at approximately **6.85 NVIDIA P100 GPU-years**. This is study cost, not a minimum budget for every useful GAN experiment.

Figure 1(a) gives empirical real-data FID reference values: CelebA **2.27** with deviation **0.02**, CIFAR-10 **5.19/0.02**, Fashion-MNIST **2.60/0.03**, and MNIST **1.25/0.02**. Section 5 describes repeated sampling **50 times**, with CelebA's test sample limited to **10,000**. Nonzero reference values illustrate finite-sample behavior; they are not generator scores.

The study finds no evidence that a tested algorithm consistently outperforms the original non-saturating GAN across its comparisons. That is a qualified empirical finding. It does not prove that all GANs are equivalent, nor that later architectures or training procedures cannot improve results. The controlled architecture and finite search define its scope.

## What to take away

For transformer experiments, the transferable practice is to include search effort in the comparison. A best checkpoint is the outcome of a selection process. Report that process and investigate whether an apparent gain remains when the baseline receives comparable attention.

The second lesson concerns metric validity. A text-generation score can improve without improving the property your application values. Write down what each metric detects, what it misses, and which additional observations would challenge a misleading interpretation. This is an application of the paper's reasoning, not a result it measured on language models.

Small resources can support valuable controlled studies. Choose a narrower question whose main confound can actually be tested instead of imitating the scale of the original experiment.

## Where it connects

[Melis et al.](melis_language_model_evaluation_1707.05589.md) show why a carefully tuned familiar language model can reverse an apparent architecture ranking. [Dodge et al.](dodge_show_your_work_1909.03004.md) provide a way to report performance as a function of search effort.

[Raji et al.](raji_everything_benchmark_2111.15366.md) ask whether the benchmark itself supports the broader capability claim. These readings separate three questions: was the comparison fair, was its uncertainty represented, and did the measurement address the intended construct?

## Questions to ask yourself

Are you comparing algorithms or the amount of effort spent tuning them? Would a method with fewer hyperparameters be preferable under your actual budget even if another has a better theoretical optimum?

What behavior could produce a good score while failing your intended goal? Are your qualitative examples representative or chosen after inspection? Which conclusions depend on the common architecture used in the comparison?

## One thing to try

Draft a metric audit for a planned generative-model experiment. For each proposed score, record the target property, sampling procedure, a plausible failure case, and a complementary check. Add a search-budget column to the planned results table. Use this document to decide which claim your available measurements can support before investing in longer training runs.
