# Cargo Cult Science
**Richard P. Feynman, 1974** · 1974 · [source](https://calteches.library.caltech.edu/51/2/CargoCult.pdf) · `paper/09_research_craft/feynman_cargo_cult_science_web.pdf`
**Read this when you reach:** [Chapter 64.9](../../tutorial/64_ai_research_as_science.md) · **Difficulty:** 2/5 · **Time:** ~10 min

## The problem (what was broken before)

An investigation can resemble science while failing to test its own interpretation. Feynman's commencement address uses the image of imitating an airport's visible forms without the mechanism that brings aircraft. Applied to research, the danger is copying the outward apparatus of experiments while omitting the habits that expose error.

The address is especially relevant when a project already looks professional: code, graphs, equations, and a confident abstract. None of these alone establishes that the claimed explanation survived serious checks. The central discussion on printed page 11 concerns the information another person needs to judge a contribution, including information that weakens it.

## The key idea, in plain words

Scientific integrity demands more than making literally true statements. Give readers the relevant evidence against your interpretation, alternative explanations, and the controls used to examine them. A selective report can mislead even when each reported sentence is individually accurate.

Feynman's advertising example illustrates that distinction: a property can sound distinctive when it is shared by the comparison products under the same conditions. For an ML paper, the analogous question is whether a claimed advantage persists against a properly configured baseline. That analogy is a tutorial application, not an experiment reported in the address.

## The method, step by step

1. Identify what could invalidate the conclusion. Include methodological limitations and other possible causes of the observed result.
2. Explain the checks already performed. A reader needs to know how alternatives were excluded, not simply that the authors considered them.
3. Separate observations that inspired a theory from additional predictions it successfully tests. Page 11 explicitly raises this distinction.
4. Repeat the relevant baseline under your own conditions before attributing a difference to an intervention. The rat-experiment anecdote on pages 12–13 illustrates why importing another laboratory's baseline can obscure the comparison.
5. Report outcomes regardless of whether they support the desired conclusion. The publication discussion on page 12 connects selective reporting to misleading scientific advice.
6. Preserve freedom to acknowledge unwelcome evidence. The closing discussion treats institutional pressure as a constraint on maintaining integrity.

You can implement these habits in a small project without claiming to reproduce the historical examples. Link each caveat to a concrete design decision or missing check. A generic limitations paragraph is less useful than showing exactly which competing account remains possible.

## What they measured (and what they did not)

This **1974** address, reproduced on printed pages **10–13**, contains examples and personal recollections rather than a new controlled study. The original Caltech PDF is image-only; its pages were inspected visually for this explainer.

On page 13, Feynman describes Young's **1937** rat-corridor experiment and the intended choice of the **third** door relative to the starting position. The account says that controlling visual, odor, and floor-sound cues was necessary to study the intended behavior. It does not provide sample sizes, an accuracy table, or an effect size. Those numbers therefore cannot be supplied from this PDF. The historical date and door position identify the example; they do not quantify the effectiveness of Feynman's recommendations.

## What to take away

The most useful reading is self-directed: where could your own report make a result appear stronger than it is? Turning the address into a label for disliked fields misses the practical discipline it advocates. The text itself discusses problems in physics as well as psychology.

Its anecdotes are not substitutes for consulting original historical studies if you want to evaluate those studies. Here they support a lesson about control conditions and disclosure. Keep that evidential level clear, just as you would distinguish a model developer's anecdote from a replicated evaluation.

A good caveat changes the reader's interpretation. State whether a limitation concerns the metric, the comparison, the sampled data, or the proposed explanation, and what additional evidence would address it.

## Where it connects

[Gelman and Loken](gelman_forking_paths_2013.md) show how sincere analytic choices can undermine statistical evidence without deliberate deception. [Kapoor and Narayanan](kapoor_leakage_2207.07048.md) examine a concrete ML failure mechanism: leakage. [Chapter 64](../../tutorial/64_ai_research_as_science.md) connects integrity to measurement and the limits of inference.

## Questions to ask yourself

- Can accurate sentences create a misleading report? *Yes, if relevant comparisons or contrary evidence are omitted.*
- Why rerun a baseline locally? *It helps distinguish the intended intervention from differences in apparatus or procedure.*
- Does this address quantify a field's reliability? *No; it offers examples and an argument about scientific practice.*

## One thing to try

Audit a result paragraph you have written. Add an evidence-against column beside every substantive claim. Record which alternative explanations you tested and which remain open.

Rewrite the paragraph so an interested critic could locate the main weakness without asking you privately. Then specify the next control that would most improve the inference. Keep the original paragraph to make visible how disclosure changed the claim's scope.
