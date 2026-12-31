# Author response (rebuttal) for a conference review cycle

Use with PhD research 3, §P3.3 (`tutorial/00_phd_research_3_phd_research_in_ai.md`). Save your filled copy as `work/phd/rebuttal.md`; the author's example lives in `runs/research/reference/phd/part3/` and is for comparison after you write yours.

This template covers the **mechanics of a conference author-response phase**. The **sentence patterns** for each kind of answer (reviewer right / misunderstanding / fair request you cannot meet / disagreement) live in `code/research/review_response_template.md` (Chapter 54.6). Use both: this file to plan and budget, that one to write each answer.

## 0. Read the rules of this venue and year first

Fill these from the venue's current author guide and call for papers; they change every year and differ between venues. Write the URL and the date you read it.

| Rule | This venue, this year | Source URL, date read |
|---|---|---|
| Response window (dates, time zone) | ___ | ___ |
| Length limit (characters or words; per review or global) | ___ | ___ |
| Can you revise the PDF during the response? | ___ | ___ |
| Are external links allowed (anonymity)? | ___ | ___ |
| Is there a global response box (for figures/tables shared by all reviewers)? | ___ | ___ |
| Who sees the response (reviewers, AC, public later)? | ___ | ___ |
| Discussion phase after the response (can reviewers reply?) | ___ | ___ |

Examples of how much these differ, **[from docs]**, read 2026-10-06 (re-read them for your year):

- NeurIPS 2026: "The per-review rebuttal limit is 10,000 characters"; "authors may not submit revisions of their paper or supplemental material" (https://neurips.cc/Conferences/2026/MainTrackHandbook).
- ICML 2026: three discussion rounds, "rebuttal, reviewer follow-up, author follow-up", "each limited to 5000 characters" (https://icml.cc/Conferences/2026/ReviewerInstructions).
- ICLR 2027: "Authors can also revise their paper until the end of the public discussion period", with the page limit raised to 10 pages in that phase (https://iclr.cc/Conferences/2027/AuthorGuidelines).
- CVPR 2026: the rebuttal is "limited to a one-page PDF file"; reviews and responses "will never be made public" (https://cvpr.thecvf.com/Conferences/2026/AuthorGuidelines).

## 1. Triage before writing (day 1; do not write answers yet)

Wait 24 hours after reading the reviews. Then build this table for every point in every review.

| Reviewer.point | Quote (exact) | Type: misunderstanding / fair + cheap / fair + expensive / disagree | Score-moving? (would answering it change their score or the AC's view?) | Action | Owner | Done |
|---|---|---|---|---|---|---|
| R1.1 | ___ | ___ | ___ | ___ | ___ | ___ |

Rules of thumb (my estimate, not a venue rule): answer every point; spend most of the length on the score-moving ones; run only the experiments that fit the window *and* address a score-moving point; when you cannot run one, narrow the claim (Pattern C).

## 2. The global response (if the venue has one)

- One paragraph: the two or three concerns shared across reviewers and what you did about each, with numbers.
- New table or figure, if allowed, with conditions (model, data, seeds, compute) in its caption.

## 3. Per-reviewer responses

For each reviewer, in their order:

> **R1.1** "___" (quote)
> Answer: lead with the change or the evidence. Name where the manuscript changed (§, Table, line). Use Pattern A/B/C/D from `review_response_template.md`.

## 4. Discussion phase

- Read every reviewer reply the day it arrives; answer only new questions, briefly.
- If a reviewer's remaining concern is factual and you have the evidence, give the locator once; do not repeat the whole argument.
- Never contact reviewers or area chairs outside the platform.

## 5. Self-check before submitting

- [ ] Every reviewer point appears in the triage table and has an answer.
- [ ] Every "we added/ran" names the result with its conditions and where it will appear.
- [ ] Nothing de-anonymizes you (no lab names, no personal URLs, no "our previous paper [X]" that identifies you).
- [ ] Within the length limit, counted with the venue's own counter.
- [ ] Tone: you would be comfortable if the reviewer turned out to be your future collaborator.
