# MENTOR.md — how to use Claude (or Codex) as your research mentor while working through this repo

This repo is a training program, not a reference. A program needs feedback. This file is the protocol for getting it from an AI mentor every time you finish an experiment, a chapter, or an artefact. It is deliberately short; the templates it points to do the work.

## The loop (every chapter)

Start with `OMP_NUM_THREADS=4 .venv/bin/python code/research/start.py ch07` (replace `ch07` with your chapter). Read and write in `work/chapters/chNN/`. Put reading questions and Check-yourself answers in `notes.md`, your scripts in `code/`, explorations in `notebooks/`, and plots in `figures/`. Keep the chapter's named artefact files where its instructions specify. Link each dated session from `work/journal.md`.

1. Open `OMP_NUM_THREADS=4 .venv/bin/python code/research/lesson.py ch07` to read, run, log and check in the terminal. **Before** you run anything: write the 🧠 Think prediction in your log (`work/chapters/chNN/log.md`, template in `code/research/research_log_template.md`).
2. **Do** the chapter's 🔬 experiment. Keep the raw outputs.
3. **Build** the artefact under `work/chapters/chNN/` and make its "done when" test pass.
4. **Speak**: record the 2-minute explanation (phone voice memo is fine) and write the concise abstract in `speak/abstract.md`. Keep the recording in `speak/`; audio files are gitignored.
5. **Act**: finish the log entry (result, surprise, scored prediction, open questions).
6. **Submit for critique**: paste `code/research/critique_prompt.md` + your log entry + abstract + results table into Claude Code (this session or a new one in this repo) or Codex. Ask for a critique *against the rubric* (`code/research/rubric.md`), not praise.
   Use the communication-specific variants in [critique_prompt.md](code/research/critique_prompt.md) and the [communication rubrics](code/research/rubrics.md) for Chapter 54’s caption, abstract, whiteboard and talk exercises.
7. Save the critique verbatim with the model and date in `critique.md`. Add your 3-line response (agree / disagree with evidence / next step), and record the next step in the log. Commit your chapter work, then move on.

## What to ask the mentor for (copy these)

- "Critique this experiment against the rubric. Be specific; cite my numbers; tell me the one thing that would most improve it." (after every 🔬 block)
- "Review my abstract for claim precision and honest hedging; rewrite one sentence as a researcher would." (after every 🗣 block)
- "Ask me three research-discussion questions about this result, one at a time, and grade my answers." (weekly)
- "Here is my skills-matrix self-score (`code/research/skills_matrix.md`). Where is the evidence weakest? What should next week's work be?" (monthly)
- "Here is my research log for the last 4 weeks. What patterns do you see in my predictions vs results? What am I systematically wrong about?" (monthly)
- "I'm stuck on X. Don't give me the answer; ask me the question that unblocks me." (any time)

## What the mentor should do (instructions for Claude/Codex reading this)

Act as a senior researcher reviewing a junior colleague's work: precise, evidence-based, kind, and demanding. Use the rubric. Never rewrite the whole thing; point at the highest-leverage fix. Ask for the raw numbers when a claim lacks them. Score predictions. Track the skills matrix over time if given history. When the reader asks for new material, infer the intent (see the researcher-thread section of `AUTHORING.md`) and design what the goal requires, then say what you added and why.

## Cadence

- Daily (30–90 min): one chapter block, one log entry.
- Weekly (Friday, 30 min): the three discussion questions; update `work/journal.md` (your dated portfolio index); one thing shipped (a figure, a script, a post draft).
- Monthly: skills-matrix re-score; the "patterns in my log" review; pick next month's reproduction (Ch49) or project milestone (Ch52).
