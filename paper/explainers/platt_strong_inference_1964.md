# Strong Inference
**John R. Platt, 1964** · 1964 · [source](https://www.whoi.edu/cms/files/platt64sci_72743.pdf) · `paper/09_research_craft/platt_strong_inference_web.pdf`
**Read this when you reach:** [Chapter 64.3](../../tutorial/64_ai_research_as_science.md) · **Difficulty:** 3/5 · **Time:** ~10 min

## The problem (what was broken before)

A research program can produce abundant measurements without sharply changing what anyone believes. Platt's opening asks why some fields appeared to advance much faster than others. He proposes that part of the difference lies in how consistently researchers make competing explanations explicit and design experiments that discriminate among them.

The target is method-centered activity that becomes an end in itself: equipment, calculations, and repeated procedures without a clear question about what their outcomes exclude. For an ML beginner, the corresponding danger is adding experiments because they are easy to launch while remaining unable to say which explanation a result would challenge.

## The key idea, in plain words

Strong inference organizes investigation around alternatives. Instead of asking only whether an observation fits your preferred hypothesis, ask which plausible hypotheses make different predictions and what experiment could distinguish them.

Platt uses a branching tree as the organizing image. Each result should narrow the live possibilities or expose a need to reformulate them. The tree is not guaranteed to contain the truth, and inventing useful alternatives remains creative work. The procedure supplies discipline for that creativity; it does not replace it with a mechanical recipe.

## The method, step by step

1. Devise alternative hypotheses. State the differences that matter for the phenomenon, rather than giving several names to the same prediction.
2. Design a crucial experiment, or a sequence of experiments, whose possible outcomes exclude alternatives as nearly as possible.
3. Carry out the experiment cleanly enough that a result is interpretable. Instrument failure or an uncontrolled condition can prevent the intended inference.
4. Recycle the procedure, refining surviving explanations and designing the next discriminating test.

This sequence appears on the article's first substantive page, printed page 347. Later examples from molecular biology illustrate how explicit alternatives guide experimental choices. Platt also discusses Chamberlin's multiple working hypotheses and the difficulty of relinquishing a favored explanation.

A tutorial application is to distinguish a model improvement caused by an architectural change from one caused by a more favorable training recipe. A comparison that changes both at once does not discriminate between those explanations. Write the predicted outcomes before running the comparison, and include the possibility that your instrument cannot resolve the difference. That last safeguard matters when measurements are noisy rather than logically decisive.

## What they measured (and what they did not)

The article supplies historical examples and methodological argument, not a controlled comparison of laboratories assigned to different research styles. The opening suggestion of an **order-of-magnitude** difference in progress is explicitly speculative, not a measured productivity ratio.

The formal sequence has **three** numbered steps followed by a recycling step labeled **1′**. Those numbers describe the procedure, not experimental results. Platt discusses actual scientific experiments, including work on DNA replication, but does not offer a new benchmark of his own method. There is no effect size establishing how much faster a reader will progress by adopting it.

## What to take away

Before launching an experiment, finish the sentence: an outcome of this kind would count against this explanation because of this prediction. If you cannot finish it, the run may still be useful exploration, but its role should be named honestly.

Strong inference can become misleading if alternatives are artificially exhaustive or if a messy observation is described as a clean refutation. In ML, dataset artifacts, optimization behavior, and measurement choices can interact. A failed prediction can expose a faulty auxiliary assumption rather than eliminate an entire theory. Use Platt's demand for discriminating tests while preserving uncertainty about what the test actually distinguishes.

Read the opening procedure first, then the biological examples, then the discussion of resistance to analytical methodology. Ask where your own habits resemble the busywork he criticizes and where his sharp-exclusion model needs adaptation.

## Where it connects

[Chamberlin](chamberlin_multiple_working_hypotheses_1890.md) explains attachment to a favorite theory and the possibility of multiple contributing causes. [Chapter 64](../../tutorial/64_ai_research_as_science.md) separates measurement from inference in AI. [Chapter 63](../../tutorial/63_evaluating_research_claims.md) adds the controls, uncertainty estimates, and ablations needed when outcomes are statistical rather than decisive branches.

## Questions to ask yourself

- Is a better benchmark score a discriminating experiment? *Only if the design separates the explanations relevant to the claim.*
- Does rejecting an alternative prove the favorite? *Only within the adequacy and scope of the alternatives and the experiment; unconsidered explanations can remain.*
- Why recycle the procedure? *A surviving hypothesis usually needs finer predictions and further tests.*

## One thing to try

Draw a decision tree for a surprising result already in your notebook. Put competing explanations at the top and a feasible comparison below them. For each possible outcome, write what becomes less plausible and what remains unresolved.

Then add an instrument-failure branch. Specify the control that would reveal it. Ask another reader to find an outcome your tree handles ambiguously, and revise the experiment before spending more compute.
