# Teaching standards for the course

The course must teach how to reason, speak, and write mathematics and Python. A reader should be able to explain the objects and assumptions behind a formula, translate the formula into code, and describe what the program actually does. Correct answers alone are insufficient.

## Requirements for every lesson

Each delivered lesson needs prerequisites, learning goals, a mental model with its limitations, terminology and spoken readings, a translation practice section, worked examples, exercises, worked solutions, and a checkpoint. Define new terms locally before relying on them. References may reinforce an explanation but cannot stand in for an untaught prerequisite.

The mental model should connect an idea to an operation the learner can inspect: grouping, scaling, preserving a solution set, mapping inputs to outputs, tracing changing program state, accumulating quantities, or comparing evidence with a claim. State where an analogy breaks. A balance metaphor helps with an equation; it does not justify a nonreversible transformation or replace the equation's domain.

## Language practice

For each important notation form, give a spoken reading and a semantic reading. “a over b” names symbols; “a divided by nonzero b” expresses the operation and restriction. “f of x” names notation; “the output of function f at allowed input x” expresses its meaning. Require the learner to use both.

Include at least one translation among ordinary language, mathematical notation, and Python. Include at least one misleading sentence or notation choice to repair. The worked solution should model a complete, precise explanation rather than only provide the numerical answer.

Distinguish objects, names, values, operations, relations, and evidence. In Python, distinguish assignment, comparison, rebinding, mutation, return values, and effects as soon as they become relevant. In mathematical research, distinguish definitions, assumptions, identities, equations to solve, theorems, estimates, observations, and hypotheses.

## Checking understanding

Ask the learner to predict before executing, explain aloud afterward, and test a boundary or counterexample. A formula that works for one input does not establish a universal identity. A successful program run does not prove data validity. A descriptive statistic does not automatically describe a population. Introduce these distinctions progressively with examples rather than relying on a warning at the end.

Use independent mathematical and execution review where practical. Check every answer, unit, denominator, domain, and code example. Automated checks must state their scope and fail when required inputs or artifacts are missing. Match documented outputs against actual outputs; successful execution alone is weaker evidence.

## Course priorities

Mathematics is the primary sequence. Python supports and eventually implements the mathematics. The C, memory management, AArch64, and GDB refreshers explain numerical computation and systems behavior after their prerequisites. The 30 research document recreations depend on the relevant mathematics and code skills. None may silently replace the original full research curriculum.
