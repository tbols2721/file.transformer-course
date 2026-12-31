# Skills matrix: think · do · build · speak · act (Chapter 38 §38.7)

The owner's standard: "I need to be trained how to think, speak, communicate, act, build, do." This matrix turns that sentence into five rows you can score. Each level is described by something **observable**: a file, a recording, a timed result, a public link. Re-score on the first weekend of every month, give one evidence link per row, and ask the mentor where the evidence is weakest ([MENTOR.md](../../MENTOR.md), monthly prompt).

**Scoring rules.**
1. A level counts only with evidence you can link (a path under `runs/`, a recording, a URL). No link, no level.
2. Score the highest level whose descriptor you met **twice in the last 60 days**, on two different chapters or projects.
3. Levels are cumulative: level 4 assumes level 3 still holds.
4. The **speak** row is computed, not estimated: take the median of your last four totals on any of the five rubrics in [`rubrics.md`](rubrics.md) (Chapter 54): 0–3 → 1, 4–5 → 2, 6–7 → 3, 8–9 → 4, and 10 on three consecutive *different* topics with an outside listener → 5.
5. The **research quality** of an experiment is scored separately by [`rubric.md`](rubric.md) through [`critique_prompt.md`](critique_prompt.md); a critique level ≥ 3 on "design validity" is required evidence for **do** level 3 and above.

## The matrix

| Skill | 1 · follows | 2 · reproduces | 3 · controls | 4 · designs | 5 · leads |
|---|---|---|---|---|---|
| **Think** (questions, predictions, models) | Writes the 🧠 prediction before running, even if vague | Predictions are numbers or directions with a reason; ≥ 50% scored "hit" or "near" over a month | States a falsifiable question with a decision rule *before* the run (Ch 47); names the most likely alternative explanation | Chooses among several candidate questions by expected information per GPU-hour (Ch 48 portfolio); predictions calibrated (hit rate tracks stated confidence) | Sets a multi-month question agenda others find worth joining; their critiques cite your framing |
| **Do** (experiments, measurement) | Runs a chapter's 🔬 command and gets the reference output | Changes one variable and reruns with fixed seeds; keeps raw output | Baseline, control and ≥ 2 seeds; reports spread; critique "design validity" ≥ 3 | Designs a sweep or ablation under a stated budget; uses the Spark/Brev under the lock without waste; paired comparisons with intervals (Ch 42) | Runs a program of experiments (Ch 52) whose pilots change the plan; others rerun your results |
| **Build** (code, artefacts) | Types the chapter's code and makes it run | Rebuilds a lab from an empty folder with the chapter closed (Ch 9 in < 2 h) | Extends code with tests that fail first (gradient checks, `diagnostic_check.py`, chapter tests); §38.10 items 1–6 done | Designs a component others use: a training harness, a kernel, a data pipeline (Ch 31, 36, 39), with docs and tests | Maintains public code others depend on; reviews others' PRs (Ch 51) |
| **Speak** (explain, write, discuss) | Rubric median 0–3 | 4–5 | 6–7 | 8–9 | 10 on three consecutive different topics, outside listener |
| **Act** (habits, log, feedback, publishing) | Keeps a log entry for most chapters | Every 🔬 has a scored prediction and a critique | Responds to every critique within a week (agree / disagree with evidence / next step); weekly portfolio update | Monthly pattern review of the log changes what you do next; one public artefact per month (Ch 50) | Publishes, answers public criticism with evidence, and mentors someone else through the loop |

## Which chapters and blocks train each cell

| Skill | Level 1–2 | Level 3 | Level 4 | Level 5 |
|---|---|---|---|---|
| Think | 🧠 Think in every chapter; Ch 0, 1 | Ch 47 (questions and decision rules); Ch 9 and 19 🔬 | Ch 48 (taste, portfolio of questions); Track R weeks 1–2 | Ch 52, 53 |
| Do | 🔬 Do in Ch 1–13; `code/research/experiments/` | Ch 18, 19, 36 sweeps; Ch 42 (uncertainty) | Ch 36 multi-GPU, 37 capstone, 49 reproduction | Ch 52 project |
| Build | Chapters' "Run it"; Day 0 primers; Ch 4 | Ch 9, 15, 19 labs; §38.10 list; diagnostic part B | Ch 31 (kernels), 32 (profiling), 36 (harness), 39 (data) | Ch 50, 51 |
| Speak | 🗣 Speak scripts and abstracts in every chapter | 🗣 whiteboard tasks; rubrics A–C; Ch 54 weeks 1–3 | Ch 54 talk (rubric D), discussion drill (rubric E) | Ch 50 talks, Ch 53 interviews |
| Act | 📓 Act log entries; MENTOR.md loop | Critique protocol (§38.6) after every 🔬 | Monthly reviews; Ch 50 public work | Ch 51, 53 |

The entry diagnostic ([`tutorial/00b_diagnostic.md`](../../tutorial/00b_diagnostic.md), "Scoring") gives starting levels: part D (research literacy) → think; parts B and C → do and build; part D's written items → speak (until you have rubric scores); act starts at 1.

## Monthly self-score (copy this table into `work/skills/YYYY-MM-DD.md`)

| Month | Think | Do | Build | Speak | Act | Evidence links (one per skill) | Weakest row → next month's focus |
|---|---|---|---|---|---|---|---|
| YYYY-MM (baseline from diagnostic) | | | | | | | |
| YYYY-MM | | | | | | | |
| YYYY-MM | | | | | | | |

Ask the mentor monthly: "Here is my skills-matrix self-score and the evidence links. Where is the evidence weakest? What should next month's work be?" Record the answer under the table.
