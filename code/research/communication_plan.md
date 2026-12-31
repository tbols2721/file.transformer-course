# A 6-week communication training plan (Chapter 54.10)

**Cadence.** Daily: a 10-minute explanation (record 2 min, listen, re-record once). Weekly: one whiteboard derivation (Friday). Every two weeks: one written write-up (state the claim, evidence and limits) submitted for critique. Every month (weeks 3 and 6 here): one 10-minute talk to a real listener. Score with `code/research/rubrics.md`; research content with `rubric.md` via `critique_prompt.md`.

**Time budget.** About 15 min/day + 45 min Friday + 2 h per write-up + 3 h per talk, roughly 3 h/week. It runs *alongside* the chapters, not instead of them: every topic below is something you already built or measured.

**Where things go.** `work/chapters/ch54/` — `recordings.md` (date, topic, duration, score, one fix; the audio files can stay on your phone), `whiteboard/` (a photo per derivation), `writeups/`, `talks/`, `scores.md` (the score log from `rubrics.md`).

**Rule of the plan.** Every artefact states one claim with a number from *your* runs. If a day's topic has no measured number yet, explain the measurement you would make instead.

---

## Week 1 — claims and precision (§54.1)

| Day | 10-minute explanation (2-min recording) | Other |
|---|---|---|
| Mon | Attention in one sentence + the 3-token example (Ch 6.3) | Lint 3 of your old log entries with `claim_tools.py lint`; fix every hit |
| Tue | Why divide by √d_k (Ch 8.2), with the variance number | Classify the sentences of 2 library abstracts (claim/evidence/scope/limitation) |
| Wed | Cross-entropy = −log p(correct) (Ch 2.12, 16.4) | Rewrite 5 vague sentences from your own notes (§54.1 method) |
| Thu | Your Ch 36 LR sweep result: best LR, the gap, one seed | — |
| Fri | **Whiteboard:** scaled dot-product attention with shapes (Ch 6, 8) | Self-score rubric B |
| Sat/Sun | rest or catch-up | — |

**Week-1 gate:** 4 recordings scored; median rubric A ≥ 5; one log entry with 0 forbidden words.

## Week 2 — explanation at three lengths (§54.2)

| Day | Explanation | Other |
|---|---|---|
| Mon | 2-min version of the DDP scaling result (Ch 36.8 / §54.2) | — |
| Tue | Same result, to an engineer (what to change in the launch) | — |
| Wed | Same result, to a manager (cost, decision, risk) | — |
| Thu | Softmax + CE gradient = p − y (Ch 8.4) | Write the 10-minute version as notes (≤ 1 page) |
| Fri | **Whiteboard:** backprop through softmax, Jacobian form (Ch 8.3, 15.6) | — |
| Sun | **Write-up #1** (state the claim, evidence and limits): one measured result from Ch 34 or 36; submit with `critique_prompt.md`; respond after 24 h | Rubric C |

**Week-2 gate:** write-up #1 scores ≥ 3 on rubric dimensions 1 and 4; the three audience versions differ in what they omit, not only in vocabulary.

## Week 3 — derivations out loud + first talk (§54.3, §54.7)

| Day | Explanation | Other |
|---|---|---|
| Mon | Training memory: 16 B/param + activations (Ch 22.2–22.3) | — |
| Tue | Ring all-reduce bytes 2(W−1)/W·S (Ch 22.9) | — |
| Wed | Why the 10M lab GPT's val loss rose after step 100 on the H100 (Ch 34) | — |
| Thu | KV cache size formula (Ch 22.4) | Fill `talk_outline_template.md` for your best result so far |
| Fri | **Whiteboard:** the memory formula for a 7B model, end to end, 10 min | Rubric B |
| Sat | **Talk #1** to a friend/colleague (10 min) + 5 min questions; record | Rubric D; write the 3 questions you fumbled |

**Week-3 gate:** talk #1 lands within 9–10:30 min; you can answer "what would change your mind?" for its claim in ≤ 30 s.

## Week 4 — discussions and questions (§54.4, §54.5)

| Day | Explanation | Other |
|---|---|---|
| Mon | Weak vs strong scaling, and why the 4-GPU loss is lower (Ch 36.8) | AI discussion drill (variant in `critique_prompt.md`), rubric E |
| Tue | MFU: from tok/s to % of peak (Ch 22.5; the H100 WMT14 run) | Write 5 questions for a paper you are reading (§54.5 shapes) |
| Wed | Pre-LN vs post-LN gradients at init (Ch 18.5) | Steelman a claim you disagree with, in writing |
| Thu | Induction heads: what the evidence is and is not (Ch 20) | Post one well-formed question in a community (§54.8) or an issue (Ch 51) |
| Fri | **Whiteboard:** all-reduce cost model + predicted step time for your run (Ch 22.9) | Rubric B |
| Sun | **Write-up #2**: the result of your week-4 discussion drill, revised | `critique_prompt.md`; respond after 24 h |

**Week-4 gate:** one discussion drill scored ≥ 7/10; one public question asked; write-up #2 improves the weakest rubric dimension of write-up #1 by ≥ 1.

## Week 5 — writing for researchers (§54.6)

| Day | Explanation | Other |
|---|---|---|
| Mon | LoRA's parameter count (Ch 17.9) | Write a stand-alone figure caption for one of your figures |
| Tue | The label-smoothing BLEU/perplexity trade (Ch 10.3) | Methods test: give your methods paragraph to someone; can they list every setting? |
| Wed | DPO in one equation (Ch 24) | Write a limitations section (5 specific items) for write-up #2 |
| Thu | FlashAttention: IO not FLOPs (Ch 25.4) | Practise a review response with `review_response_template.md` on your last critique |
| Fri | **Whiteboard:** Var(q·k) = d_k proof (Ch 8.2) | Rubric B |
| Sun | **Write-up #3** (or the Ch 49 reproduction write-up, if done) | `critique_prompt.md` |

**Week-5 gate:** a stranger reproduces one number from your methods text alone (or the AI critic finds no missing setting).

## Week 6 — the talk, and the habit (§54.7, §54.9)

| Day | Explanation | Other |
|---|---|---|
| Mon | Your Ch 49 reproduction claim, 2 min | Update the talk outline from talk #1's feedback |
| Tue | The same, to a manager | Rehearsal 1 with timer |
| Wed | The strongest objection to your claim, answered | Rehearsal 2; cut 20 % of slides |
| Thu | Your one-week plan for next month, 2 min | Rehearsal 3 with a listener who asks questions |
| Fri | **Whiteboard:** your choice of the 12 tasks (§54.3), timed, cold | Rubric B |
| Sat | **Talk #2** (10 min) to the most senior listener you can find, or a reading group | Rubric D; `critique_prompt.md` talk variant |
| Sun | **Six-week review**: re-score the skills matrix speak row; compare week-1 and week-6 recordings of the same topic | Plan the next 6 weeks |

**Week-6 gate (exit criteria):** median rubric A over the last 10 recordings ≥ 7; three whiteboard derivations at ≥ 8/10 without notes; three write-ups critiqued and answered in the log; two talks given to real listeners; talk #2 ≥ 8/10.

---

## Weekly self-assessment (Friday, 10 minutes)

```
Week _:  recordings _ / 5   median A _ /10   whiteboard B _ /10   write-up C _ /10   talk D _ /10   discussion E _ /10
The criterion I scored lowest on most often:
The one drill I will add next week to fix it:
Evidence I can show someone (file paths):
```
