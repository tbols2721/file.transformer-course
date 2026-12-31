# Studying mathematics and keeping a research notebook

> **In this repository (note of 2026-12-09).** This page was written for the author's copy of the course, where
> the reader's files went under `learner/`. Here your files go under `work/` at the repository root. Where the
> page below says "Create `learner/notes/`", keep your dated entries in `work/prereq/` instead: one log,
> `work/prereq/log.md`, and a folder per lesson such as `work/prereq/002/` (make it with
> `mkdir -p work/prereq/002`, typed in the repository root). The [course README](../README.md#where-your-own-work-goes)
> says what a useful entry holds.

Use this method to turn reading into skills you can retrieve, implement, and question. The schedule below is a practical starting point, not a experimentally established optimum for every learner.

## The learning loop

Start with a concrete question. For example, why does doubling a model's dimension more than double some parameter counts? First calculate a tiny instance. Give every symbol a meaning and every measurement a unit. Derive a general relationship only after the tiny case makes sense.

Write code that implements your derivation. Test a known answer, a boundary case, and an invalid input. Compare independent approaches: a formula and a loop, exact rational arithmetic and floating point, an analytical gradient and a finite difference. Agreement increases confidence; shared assumptions can still make both approaches wrong.

Finish by explaining where the result stops applying. A mean of five synthetic observations describes those observations; it does not establish a population law. A lower training loss can coexist with worse performance on unseen data. This habit starts with arithmetic and continues through research.

## Review without rereading everything

After a session, write three questions that you can answer later without opening the lesson. Review them the next day, several days later, and again after a longer gap. Adjust the gaps when retrieval is too easy or consistently fails. Alternate mathematical work, implementation, and explanation; do not spend every session watching examples run.

Keep an error log with the problem, your first answer, the exact mistaken step, a corrected explanation, and a fresh example. Useful entries include “added denominators,” “forgot the negative sign,” “used the test set to pick a model,” and “averaged batch means with unequal batch sizes.”

## A notebook entry

Create `learner/notes/` and use a dated text or Markdown file. A useful entry contains:

1. **Question.** What am I trying to establish?
2. **Assumptions.** What inputs, units, domains, and simplifications am I using?
3. **Prediction.** What do I expect before calculating or running code?
4. **Method.** Derivation, command, dataset version, and important settings.
5. **Observation.** Actual numbers, including unexpected outcomes.
6. **Interpretation.** What is supported, and what remains uncertain?
7. **Next experiment.** One action that would distinguish competing explanations.

In later projects, record random seeds, software versions, hardware, checkpoints, dataset hashes, evaluation settings, and elapsed time. A seed alone does not recreate an experiment. Preserve the data and execution details too.

## Using assistance

Ask for a hint about the step where you are stuck. Then finish the derivation yourself. If you receive a solution, close it and reconstruct it from a new input. Use tools to challenge your reasoning: request a counterexample, an alternative derivation, or an edge case. Verify citations and execute code yourself.

## Knowing when to advance

Advance when you can solve the checkpoint without looking up the procedure, read and explain its notation aloud, translate a fresh example into code, and explain an invalid or misleading case. Use [the mental model guide](LANGUAGE_AND_MENTAL_MODELS.md) and [language assessment](../assessments/01_language.md). In the early stage, entering an arithmetic expression is enough implementation; the later Python sequence teaches full programs. If a lesson is easy, do its checkpoint and move on. If it is difficult, make the problem smaller. Research ability includes knowing which claim you have actually checked.
