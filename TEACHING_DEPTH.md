# Teaching depth across the course

A chapter should let a learner explain and reconstruct an idea, rather than merely recognize its formula. [Arithmetic one idea at a time](tutorial/00_math_foundations_1a_arithmetic.md) is the first implemented example of this standard. The targets below describe future editorial work. They do not certify untouched chapters as complete or make mathematics the course's permanent priority.

## Contract for one teachable unit

Give the unit one central operation or distinction. State its prerequisites in terms of things the learner can do, and link them. Define vocabulary before using it. Start with a concrete situation and identify the quantities and units. Introduce notation with a spoken reading: “we say …”. Derive the calculation with a reason for each equality, including the assumptions under which it holds. Separate an example from a general proof.

Include a boundary or failure case that challenges the tempting shortcut. Give a small standalone Python check with observed output, and an explicit shell entry point when the terminal lesson reader needs one. Checks should verify the calculation without deciding the learner's interpretation for them. Provide independent exercises using changed inputs or a changed situation, then explained solutions hidden until an attempt. End with a next step and a readiness criterion that requires an explanation, not just a matching number.

Split a unit when its worked calculation needs a term that its prerequisites do not define, when two representations are introduced together without an explicit bridge, or when a learner could perform one component while failing another. More labels or quizzes alone do not resolve conceptual compression. Length follows the explanation, with no word, heading or snippet-line quotas. Required teaching stages must contain material; numeric length thresholds do not establish depth. A short sitting can cover one small idea while the complete route remains a substantial textbook.

## Prerequisite and depth map

| Area | Separate the ideas in this order when editing | Evidence of depth | Current status |
|---|---|---|---|
| Math 1 opening | Quantity → numeral/digit → place → operations → signed values → fractions → ratios/percent → weighted populations/units → powers/roots → scale → exact/stored values | Explain regrouping, compatible parts, changed percentage bases, pooled denominators and representation counterexamples | Implemented in Arithmetic 1A; main-book algebra/proofs unchanged |
| Math 2 | Coordinate and ordered list → vector addition/scaling → geometric vector → linear combination → span → independence → basis → vector-space axioms → functions as vectors; separately scalar/list/array → shape → axis → broadcasting | A learner can name each object and explain why a proposed operation is or is not defined before using NumPy | Editorial target; current chapter remains available |
| Calculus | Changing quantity → average rate → nearby values → limit intuition → function domain → accumulation point → quantifiers → epsilon–delta → proof → derivative → accumulation/integral | Explain the dependence of a chosen delta on epsilon before attempting a formal proof | Math 3A implements a bounded change → gradient bridge for smooth learning; existing rigorous Math 3 and protected sources remain unchanged |
| CS | Value and reference → sequence access → counting primitive operations → input size → growth → asymptotic bound; separately state → invariant → algorithm → correctness → data structure tradeoff | Trace a small input, identify the invariant, count work, then distinguish complexity from measured wall time | Editorial target; choose concrete learner gaps rather than postponing CS until all math is finished |
| NN foundations | One input/weight → weighted sum → bias → threshold → prediction → loss → one update; geometry follows coordinates and boundaries; XOR follows truth tables and linear separability | Calculate one prediction and one update by hand, then explain the precise capability limit | NN1A prediction/update opening implemented; XOR, geometry, activations and existing labs retained; broader editing remains a target |
| Transformer | Token and index → embedding lookup → one dot-product score → score scaling → normalization → weighted value → mask → multiple queries → heads → residual → normalization → full block | Follow one token with explicit shapes and units, then reconstruct how the batched formula represents that calculation | Editorial target; existing rigorous derivations remain linked |

These are dependency sequences within topics, not a global study schedule. Continue conceptual, programming or research chapters whenever their local prerequisites are met. Diagnose the next gap from the learner's explanation and edit that topic.

## Preservation and verification

Do not edit preserved `prereq/`, notebook or research-note source lessons; adapt with attribution and links. Never write learner work. Keep author outputs under a new `runs/` evidence directory and retain historical reports. Preserve existing anchors or add explicit redirects when material moves.

The terminal reader stores numeric section indices. Adding a heading in the middle of an existing file silently changes what a saved index means. Prefer a separately cataloged direct `tutorial/*.md` file and links inside existing sections. If a restructure genuinely needs stable IDs, design and test the migration before moving headings. Do not auto-execute arbitrary Python fences. Keep exact numeric tests; add coverage for new units and compatibility instead of loosening a packaging test to accommodate missing material.

A review should examine prerequisite closure, mathematical or program correctness, transfer exercises, failure cases and next steps separately. Record which gates actually ran, their environment, and any baseline blockers. Test counts establish coverage of executed assertions; they do not certify comprehension or prove theorems. Independent external pedagogical review remains useful even after automated checks pass.
