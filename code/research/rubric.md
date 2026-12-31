# Research critique rubric (5 dimensions × 5 levels)

Used by `code/research/critique_prompt.md` after every 🔬 Do experiment, every 🗣 abstract and every write-up in this tutorial. Chapter 54 teaches it in full (§54.6 has a worked critique scored with it).

**How to score.** For each dimension pick the highest level whose *every* descriptor is visible in the submitted text. If a descriptor is not visible, it does not count, even if you "did it" in your head. Quote the sentence or number that justifies the level. A score without a quote is not a score.

**Levels.** 1 = novice, 2 = developing, 3 = competent junior researcher, 4 = strong (what a research lab expects from a new hire), 5 = exemplary (what a senior reviewer would hold up as a model). Most good work by a learner sits at 3; a 4 on any dimension is earned, not given.

---

## 1. Claim precision: does the text say exactly what was found, and no more?

| Level | Observable descriptors |
|---|---|
| 1 | No single sentence states the result. Words like "works", "better", "significantly", "clearly" carry the claim. No numbers, or numbers without units. |
| 2 | A result sentence exists and contains a number, but the comparison is missing ("loss 1.76"), or the conditions (model, data, hardware, steps) are missing. Hedges are absent or reflexive ("might possibly perhaps"). |
| 3 | One sentence states metric, value, unit, comparison and the main condition ("1→4 GPUs on 4×L40S, 9.5M-param GPT: 0.33 weak-scaling efficiency"). Intensifiers are gone. Scope is stated at least once ("at this scale", "on this hardware"). |
| 4 | Every claim is tied to a specific number and condition; observed facts ("we measured") are separated from interpretations ("consistent with", "suggests") and from beliefs. Hedges are calibrated: strong where the evidence is strong, weak where it is weak. Uncertainty is quantified where it can be (seeds, timer resolution, ±). |
| 5 | As 4, plus the claim is the *strongest true* statement the evidence supports (not under-claimed either), the boundary of the claim is explicit ("we do not know whether this holds above 1 node / for a 100M model"), and a reader could write the falsifying experiment from the claim alone. |

## 2. Design validity: could this experiment have told you that you were wrong?

| Level | Observable descriptors |
|---|---|
| 1 | No prediction recorded before running. No baseline. One run. The variable of interest changed together with others. |
| 2 | A baseline exists but is not matched (different steps, batch, data or tuning budget); prediction written after the fact or vague ("should improve"). |
| 3 | Prediction with a number written before running; one variable changed with others held fixed and *listed*; a matched baseline; the confounders the author knows about are named. |
| 4 | As 3, plus repeats (seeds or repeated timings) sized to the effect, a control that rules out the most likely alternative explanation, and the comparison is matched on the right axis (tokens, FLOPs, wall-clock, or updates, chosen and justified). |
| 5 | As 4, plus the design includes a *killing* experiment (one whose outcome would overturn the main interpretation), a stopping rule fixed in advance, and the measurement itself is validated (timers synchronised, warm-up excluded, metric computed the same way in every arm). |

## 3. Evidence and analysis: do the numbers support the reading?

| Level | Observable descriptors |
|---|---|
| 1 | Conclusions are not traceable to outputs; numbers are typed, not pasted; raw outputs absent. |
| 2 | Raw outputs present, but the analysis reads one summary number and ignores contradicting rows (for example the loss column, the timing at step 25, the train/val gap). |
| 3 | The table shows all arms with the same metric, raw outputs are linked, the main number is recomputed from raw data by a script, and at least one alternative explanation is examined. |
| 4 | Variation is shown (seed spread, interval vs cumulative rate, resolution of the timer); effect size is compared with that variation; anomalies are reported rather than smoothed over; the figure or table answers exactly the question asked. |
| 5 | As 4, plus the analysis distinguishes what the data rule out from what they merely fail to support, includes a back-of-envelope model (a formula with units) that the measurement is checked against, and explains every gap between model and measurement or labels it unexplained. |

## 4. Communication: could a busy researcher get it in one minute and check it in ten?

| Level | Observable descriptors |
|---|---|
| 1 | Chronological narrative ("first I did… then…"); the result appears late or not at all; jargon undefined. |
| 2 | Result appears, but the reader must hunt for setup; tables lack units or captions; abbreviations undefined. |
| 3 | Claim first, then evidence, then implication (one paragraph each); tables have units and a caption that says what to look at; commands to reproduce are given. |
| 4 | A stranger could reproduce from the methods text alone; figure captions stand alone; the limitations paragraph is specific; length is proportionate to the claim, evidence and limitations. |
| 5 | As 4, plus the text anticipates the reader's first two objections and answers them in place, uses one precise term per concept throughout, and every sentence earns its place (deleting any sentence would lose information). |

## 5. Next-step quality: does the author know what to do next, and why?

| Level | Observable descriptors |
|---|---|
| 1 | No next step, or "train bigger / run more". |
| 2 | Next steps listed but not ranked, and not linked to the uncertainty that matters most. |
| 3 | One next step chosen because it resolves the largest uncertainty in the current claim, with its cost (minutes, GPU-hours, dollars). |
| 4 | Next step is a decisive experiment: the author states what result would make them do A and what would make them do B, and the cost is proportionate to the value of the information. |
| 5 | As 4, plus the next step is placed in a short plan (2–3 experiments, each conditional on the last) and the author says what they will *stop* doing, and what result would make them abandon the line of work. |

---

## Score sheet (copy into your log)

```
Rubric scores (1–5), each with the quoted evidence:
  Claim precision:  _  because "..."
  Design validity:  _  because "..."
  Evidence/analysis:_  because "..."
  Communication:    _  because "..."
  Next step:        _  because "..."
Highest-leverage fix (one): ...
My response (agree / disagree with evidence / next step): ...
```

## Calibration anchors from this tutorial

- *Claim precision 1*: "DDP scaling works well on Brev."
- *Claim precision 3*: "On 4×L40S, data-parallel weak scaling of a 9.5M-parameter GPT reached 0.85 efficiency at 2 GPUs and 0.33 at 4 GPUs (cumulative tokens/s at step 100)."
- *Claim precision 5*: the §54.6 abstract, which separates cumulative from interval efficiency, names the timer resolution, and states that the cause of the 4-GPU drop is unknown and what would decide it.
- *Design validity 2*: comparing the 4-GPU loss at step 100 (1.76) with the 1-GPU loss (2.33) as evidence that "more GPUs train better", when the 4-GPU run saw 4× the tokens.
- *Evidence 4*: noticing that the 4-GPU per-step time (96 ms) is 3.6× the 1-GPU time (26.7 ms) in the steady interval, so the drop is not a start-up artefact.
