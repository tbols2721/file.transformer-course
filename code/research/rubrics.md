# Communication self-assessment rubrics (Chapter 54)

Five short rubrics, one per communication act the 6-week plan (`communication_plan.md`) trains. Each has five criteria scored **0 / 1 / 2** from evidence you can point at (a recording, a page, a timer). Total out of 10. Write the score and the one thing you will change in your log the same day.

These rubrics grade *how you communicate*. The research itself is graded with `rubric.md` (5 dimensions × 5 levels) through `critique_prompt.md`. Use both: a beautifully delivered talk about a confounded experiment scores 9/10 here and 2/5 on design validity there, and the second number matters more.

**Mapping totals to the skills matrix (`skills_matrix.md`, Chapter 38) "speak" row:** median of the last 4 scores 0–3 → level 1, 4–5 → 2, 6–7 → 3, 8–9 → 4, 10 on three consecutive *different* topics with an external listener → 5.

---

## A. The 2-minute explanation (record it; listen back once)

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| Claim in the first 20 s | absent or after 1 min | present but vague ("it scales badly") | one sentence with a number and its condition |
| Why (mechanism) | none | named but not explained ("communication overhead") | one causal chain the listener could repeat |
| Evidence | none | a number without its comparison | the comparison, with the conditions that make it fair |
| Caveat | none or a reflexive "but more work is needed" | a real limitation, not ranked | the limitation that most threatens the claim |
| Time and fillers | > 2:30 or > 10 "um/like/basically" | 2:00–2:30 or 5–10 fillers | ≤ 2:00 and < 5 fillers |

## B. The whiteboard derivation (timer on; camera or a friend watching)

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| Goal stated first | no | stated after starting | "We want X in terms of Y" before the first symbol |
| Objects named with shapes/units | no | some | every symbol defined with shape or unit when introduced |
| Steps | stalls or skips a step | complete but wandering (> 7 steps) | ≤ 5 named steps, each one line of reasoning |
| Check | none | one check | units **and** a limit/special case (e.g. W = 1, T = 1, uniform softmax) |
| Narration | silent writing | narrates symbols ("then we multiply") | narrates meaning ("this term is the gradient that flows back through the weights") |

## C. The written abstract / write-up paragraph

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| Structure | chronological | claim present but buried | claim → evidence → implication |
| Precision | intensifiers, no numbers | numbers without conditions or units | every number with unit, condition, comparison |
| Hedging | none, or hedge on everything | hedges not matched to evidence | observed vs interpreted separated; scope stated |
| Lint | `claim_tools.py lint` shows ≥ 2 forbidden words | 1 | 0, or each remaining one justified (e.g. "prove" for a theorem) |
| Proportion | Important content obscured by repetition | Some redundancy or missing context | Claim, evidence and limits stated clearly |

## D. The 10-minute talk (rehearse with `talk_outline_template.md`)

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| One claim | several competing claims | one claim, stated late | one claim by minute 3, repeated at the end |
| Figures | text slides or > 2 figures/min | figures without "where to look" | each figure: title = its conclusion; you say where to look |
| So what | absent | generic ("this is important for scaling") | specific consequence for this audience |
| Time | > 12 min or < 7 | 11–12 min or 7–8 | 9–10:30 |
| Questions (rehearsed with a friend or the AI drill) | "good question" then a non-answer | answers but rambles > 60 s | ≤ 30 s, direct, "I don't know + what would tell us" used when needed |

## E. The research discussion (the AI drill in `critique_prompt.md`, or a real meeting)

| Criterion | 0 | 1 | 2 |
|---|---|---|---|
| Clarify before answering | answers a different question | asks after answering | restates the question in one sentence first |
| Evidence | opinions | evidence named but not quantified | a number, a run, or a paper section |
| Disagreement | defensive or capitulates at once | disagrees without proposing a test | "here is what would distinguish our views: …" |
| Uncertainty | bluffs | "I don't know" and stops | "I don't know; the closest fact is …; the experiment is …" |
| Follow-up | none | promised, not written | action item with owner and date in the log within 1 hour |

---

## Score log (append a row each time)

| Date | Rubric | Topic | Score /10 | Weakest criterion | Change for next time |
|---|---|---|---|---|---|
| | | | | | |
