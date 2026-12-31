# PhD research 3: PhD research in AI

> **Level:** 301–401. PhD research course, Part 3 of 5. Assumes the [PhD research primer](00_primer_phd_research.md), Parts [1](00_phd_research_1_what_a_phd_is.md) and [2](00_phd_research_2_the_craft_of_doctoral_research.md), and [Chapter 47](47_how_research_works.md); uses Chapters 22, 34, 36, 49–55 and 58–64 by section.
> **Goal:** Know how AI research actually runs (arXiv, the conference cycle, OpenReview, journals, reviewing, reproducibility, compute, benchmarks, artifacts, negative results, industry versus academia) well enough to plan a year of submissions, write a review a programme committee would accept, and answer "do I need a PhD for a top lab?" from the labs' own pages.
> **Code:** [`code/research/phd/review_form.py`](../code/research/phd/review_form.py) (structured NeurIPS-style review with a completeness checker and an objection-recall scorer), [`test_phd_3.py`](../code/research/phd/test_phd_3.py); templates [`paper_review.md`](../code/research/phd/templates/paper_review.md), [`rebuttal.md`](../code/research/phd/templates/rebuttal.md), [`conference_calendar.md`](../code/research/phd/templates/conference_calendar.md); author reference in `runs/research/reference/phd/part3/` (local/historical artifact omitted).
> **Time:** about 12 hours: 5 reading, 4 for the worked review and your own, 3 for the calendar, the recall experiment and the critique.

---

Parts 1 and 2 described the doctorate as an institution and as a craft; this part is about the field. AI and machine learning (ML) run on arXiv preprints, conferences with fixed deadlines, often-public OpenReview reviews, supporting journals, compute, and companies that also publish (primer §0.4). You can learn these rules without enrolling, and you need to: the same machinery decides whether your work is read.

Conventions. **[from docs]** facts were fetched on 2026-10-06 (venues revise pages yearly); **[run here]** commands ran on the x86 laptop CPU with `.venv/bin/python`, output pasted; **(my estimate)** marks judgment; **(unverified)** a fact I could not fetch. The code and tests use no GPU, cloud or network. Your own work goes in `work/phd/`; the author's reference artefacts are in `runs/research/reference/phd/part3/` and the scripts refuse to write there.

### 🧠 Think: the question behind this chapter

**The question:** what does a conference review actually test, and how much of a careful reviewer's judgment can you reproduce on your own? Reviewing is the field's quality filter and the skill a PhD trains most quietly: every student reviews for workshops and conferences long before they sit on a committee. The case we use is a real public dispute. Jain and Wallace argued in 2019 that attention weights are not explanations ([explainer](../paper/explainers/jain_wallace_attention_not_explanation_1902.10186.md)); Wiegreffe and Pinter answered the same year with a paper whose title, "Attention is not not Explanation", says what it thinks of the argument ([explainer](../paper/explainers/wiegreffe_pinter_attention_not_not_explanation_1908.04626.md)). **[from docs]** The first appeared at NAACL 2019 ([ACL Anthology N19-1357](https://aclanthology.org/N19-1357/)), the second at EMNLP-IJCNLP 2019 ([ACL Anthology D19-1002](https://aclanthology.org/D19-1002/)). The second paper is, in effect, a published review of the first. That gives you something rare: an external answer key against which to score a review.

What is commonly believed (my estimate): reviewing is opinion; a good reviewer is someone senior; you cannot predict what experts will object to without being one.

**Prediction:** you will write a blind review of a paper that has a published critique, then count how many of the critique's main objections your review anticipated. Write down the fraction you expect to anticipate (0–1), how wide you expect the 95% interval around it to be when a critique lists about five objections, and the one objection you are most likely to miss. ____ (write it in your log before continuing)

## P3.1 How the field runs: arXiv first, conferences as the archive

> **Mental model**
>
> ```text
> idea → experiments → arXiv preprint (public, unreviewed, citable)
>                    → conference submission (anonymous, reviewed on a fixed calendar)
>                    → accept: camera-ready + talk/poster   reject: revise → next deadline
>                    → (optionally) journal: rolling, slower, longer
> ```
>
> **Model:** In AI the preprint is the announcement and the conference acceptance is the certification; most careers are read through the second.
> **Misconception replaced:** "A paper on arXiv has been published." It has been posted; nobody reviewed it.
> **Do now:** Pick one explainer in `paper/explainers/`, find its arXiv id in the header, and look up where (if anywhere) the paper was eventually accepted.

**What actually happens, step by step.** A group posts a result to arXiv, submits it to the next deadline, and months later uploads a camera-ready version (the final, de-anonymized PDF) or revises for the next venue. The arXiv version is updated throughout, which is why every explainer here records a version (the `jain_wallace` explainer cites v3, revised after a public critique; P3.7).

**arXiv is a preprint server with moderation, not peer review.** **[from docs]** arXiv requires "that users be endorsed before submitting their first paper to arXiv or a new category", and says plainly that "The endorsement process is not peer review" ([endorsement](https://info.arxiv.org/help/endorsement.html)); its moderation page adds that "the arXiv moderation process is not a peer-review process" ([moderation](https://info.arxiv.org/help/moderation/index.html)). The norm changed in one respect in late 2025: **[from docs]** in the CS categories, "review articles and position papers must now be accepted at a journal or a conference and complete successful peer review", because generative AI made papers "not introducing new research results" fast to write; ordinary research papers are not affected ([arXiv blog, 31 Oct 2025](https://blog.arxiv.org/?p=1740)). For you this means: a survey or opinion piece from an independent researcher needs a venue first; an empirical result can still go straight to arXiv once you are endorsed (Part 4 covers getting there; [Chapter 50.4](50_producing_public_work.md#504-the-arxiv-note-or-workshop-paper-make-an-argument-not-a-costume) covers writing it).

**Why conferences, not journals?** (primer §0.4) ML conference papers are full archival publications (eight to ten pages plus appendices), not abstracts as in many sciences, so a PhD is planned around three or four deadlines a year (P3.2) and journals serve longer or slower work (P3.4).

**Preprints and anonymity coexist.** Review is double-blind (reviewers do not see authors' names), yet arXiv posting is allowed. **[from docs]** NeurIPS 2026: "The existence of non-anonymous preprints (on arXiv or other online repositories, personal websites, social media) will not result in rejection" ([handbook](https://neurips.cc/Conferences/2026/MainTrackHandbook)); ICML 2026 allows preprints but "under no circumstances should the work be advertised as an ICML submission" ([CFP](https://icml.cc/Conferences/2026/CallForPapers)). Anonymity protects against casual bias, not against a reviewer who searches arXiv; reviewers are expected not to look (my estimate).

**Workshops are a lower-stakes tier.** A workshop is a one- or two-day event attached to a conference, with short papers and light review; most are **non-archival** (the full version can go to a main track later). **[from docs]** NeurIPS 2026: "dual submissions to nonarchival workshops are permitted" ([handbook](https://neurips.cc/Conferences/2026/MainTrackHandbook)); CVPR 2026, by contrast, counts "peer-reviewed workshop papers" as publications "if their length is more than four pages (excluding references)" ([author guidelines](https://cvpr.thecvf.com/Conferences/2026/AuthorGuidelines)). Read each call for the word "archival". A workshop is a natural first external review (Part 4).

Citing a preprint means citing a specific version: [PhD research 5 §P5.3](00_phd_research_5_citations_and_sources.md#p53-versions-errata-retractions-and-withdrawals) shows how to pin an arXiv version and check for errata, withdrawals and retractions before the citation reaches your paper.

## P3.2 The conference cycle: one year on a page

> **Mental model**
>
> ```text
> CVPR (Nov) → ACL/ARR (Jan) → ICML (Jan) → NeurIPS (May) → ICLR (Sep) → CVPR (Nov) ...
>   each: abstract → paper → reviews out → rebuttal → discussion → decision → camera-ready → conference
>   gap from submission to decision: about 3–4 months; to the talk: 5–8 months
> ```
>
> **Model:** The year has a fixed rhythm; a rejection at one venue is usually a resubmission to the next one three to four months later.
> **Misconception replaced:** "Deadlines are when you start writing." Deadlines are when you stop; the experiments were finished weeks earlier.
> **Do now:** Copy [`conference_calendar.md`](../code/research/phd/templates/conference_calendar.md) to `work/phd/` and circle the next two deadlines.

**What actually happens, step by step.** Every venue runs the same pipeline. You register an **abstract** a few days before the **paper deadline** so reviewers can be matched, then upload the anonymized PDF (with, depending on the venue, supplementary material and a checklist). Reviewers **bid** on papers, are assigned three or more, and write reviews over several weeks. Reviews are released; authors write a **rebuttal** (author response). Reviewers and the **area chair** (AC, a senior researcher responsible for a batch of papers) discuss; the AC writes a **meta-review** and recommends; **senior area chairs** and **programme chairs** decide. Accepted papers produce a camera-ready version; the conference follows months later.

The current cycle, read from the official pages on 2026-10-06 **[from docs]**:

| Venue | Paper deadline | Reviews out → response | Decision | Conference | Source |
|---|---|---|---|---|---|
| ICML 2026 | Jan 28, 2026 (abstract Jan 23) | Mar 24 → response by Mar 30; author–reviewer discussion to Apr 7 | Apr 30, 2026 | Seoul, Jul 6–11, 2026 | [dates](https://icml.cc/Conferences/2026/Dates), [CFP](https://icml.cc/Conferences/2026/CallForPapers) |
| NeurIPS 2026 | May 6, 2026 (abstract May 4) | Jul 22 → author + reviewer + AC discussion Jul 27–Aug 3 | Sep 24, 2026 | Dec 2026 at three sites: Sydney, Atlanta, Paris | [dates](https://neurips.cc/Conferences/2026/Dates) |
| ICLR 2027 | Sep 25, 2026 (abstract Sep 18) | Nov 5 → discussion Nov 5–18 | Dec 16, 2026 | Apr 26–28 (main), city not yet posted | [dates](https://iclr.cc/Conferences/2027/Dates) |
| CVPR 2027 | Nov 16, 2026 (registration Nov 10; supplement Nov 23) | Jan 25 → rebuttal to Feb 1, 2027 | Feb 25, 2027 | Jun 20–25, 2027, location not posted | [dates](https://cvpr.thecvf.com/Conferences/2027/Dates) |
| ACL 2026 (via ARR) | ARR submission Jan 5, 2026 | ARR reviews and meta-reviews Mar 10; commit by Mar 14 | Apr 4, 2026 | San Diego, Jul 2–7, 2026 | [ACL 2026](https://2026.aclweb.org/calls/main_conference_papers/) |
| ACL 2027 (via ARR) | Jan 4, 2027 (ACL site); "January, 2027" (ARR site) | TBA | TBA | Kyoto, Aug 17–22, 2027 | [ACL 2027](https://2027.aclweb.org/calls/main/), [ARR dates](https://aclrollingreview.org/dates) |

All deadlines are Anywhere on Earth (UTC−12). NeurIPS 2026, ICML 2026 and ICLR 2027 take supplementary material on the paper deadline; CVPR gives it a week. ACL does not review papers itself: authors submit to **ACL Rolling Review** (ARR) and then **commit** the reviewed paper to a venue (ACL, EMNLP, NAACL, EACL…) whose chairs decide; **[from docs]** ARR runs 10-week cycles, opening in 2026 on Mar 16, May 25, Aug 3 and Oct 12 ([ARR dates](https://aclrollingreview.org/dates)). NeurIPS 2026 introduced a declared **contribution type**, "General, Theory, Use-Inspired, Concept & Feasibility, and Negative Results"; "The review form is the same for all Contribution Types, but the way that reviewing criteria should be interpreted differ across Types" ([reviewer guidelines](https://neurips.cc/Conferences/2026/ReviewerGuidelines)).

**Page limits are strict.** **[from docs]** Nine content pages at NeurIPS 2026 and ICLR 2027, eight at ICML 2026, ARR (long papers; four for short) and CVPR 2026, each plus references and (except CVPR) appendices (sources in the table and [`conference_calendar.md`](../code/research/phd/templates/conference_calendar.md)). An overlength or non-anonymous PDF is **desk rejected**: rejected without review.

**Acceptance statistics, official sources only.** These are the numbers each venue published itself **[from docs]**; I did not mix in third-party trackers, which disagree with the official figures in at least one case (ICML 2026).

| Venue | Submissions | Accepted | Rate as published or computed | Source |
|---|---:|---:|---|---|
| NeurIPS 2025 main track | 21,575 valid | 5,290 | 24.52% (published) | [NeurIPS blog, 30 Sep 2025](https://blog.neurips.cc/2025/09/30/reflections-on-the-2025-review-process-from-the-program-committee-chairs/) |
| ICML 2026 main track | 24,661 | 6,552 | 26.6% (my division; no rate printed) | [ICML 2026 fact sheet](https://media.icml.cc/Conferences/ICML2026/ICML2026_Fact_Sheet.pdf) |
| ICLR 2026 | 19,525 valid (779 desk-rejected, 5,042 withdrawn, 13,763 decided) | 5,355 | 27.4% (published; equals accepted ÷ all valid submissions) | [ICLR blog, 31 Mar 2026](https://blog.iclr.cc/2026/03/31/a-retrospective-on-the-iclr-2026-review-process/) |
| ACL 2026 | 12,148 unique (two ARR cycles) | 2,296 main + 2,163 Findings | 18.9% main, 17.8% Findings (published) | [ACL 2026 front matter](https://aclanthology.org/2026.acl-long.0.pdf) |
| CVPR 2026 | 16,092 | 4,089 | "about one-quarter" (published wording) | [CVPR 2026 press release](https://cvpr.thecvf.com/Conferences/2026/News/Technical_Program) |

**[run here]** The divisions behind the table:

```bash
.venv/bin/python -c "print(f'{6552/24661:.4f} {5355/19525:.4f}')"; .venv/bin/python -c "print(f'{5355/13763:.4f}')"
```

```text
0.2657 0.2743
0.3891
```

The ICLR blog states that "5,355 papers were accepted and 8,408 were rejected, representing an acceptance rate of 27.4%". Accepted plus rejected is 13,763 papers, and 5,355 of those is 38.9%; the published 27.4% is accepted over all 19,525 valid submissions, counting withdrawn and desk-rejected papers in the denominator. Both are true statements about different populations. A rate is only meaningful with its denominator, and "acceptance rate" means different denominators at different venues and in different years; when you compare venues, recompute from counts. **Findings** at ACL is a companion proceedings for papers judged sound but not selected for the main conference. NeurIPS 2026 main-track numbers had not been published officially when this was written **(unverified)**.

For you (my estimate): about three in four submissions are rejected per round, many good papers get in on a second or third attempt, and single decisions are noisy; plan a paper as a sequence of two or three venues.

## P3.3 OpenReview, rebuttals and the decision

> **Mental model**
>
> ```text
> reviews (3–6) ──► rebuttal (author) ──► discussion (reviewers ↔ AC, sometimes authors)
>                                            ──► meta-review (AC) ──► decision (SAC/PC)
> who can see what: set per venue (ICLR: everything public; NeurIPS/ICML: public if accepted; CVPR, ARR: never)
> ```
>
> **Model:** The rebuttal is an argument addressed to the area chair, written through the reviewers.
> **Misconception replaced:** "The rebuttal is where you win the argument with a reviewer." It is where you give the AC grounds to trust your paper.
> **Do now:** Open [`rebuttal.md`](../code/research/phd/templates/rebuttal.md) and fill section 0 for the next venue you might target.

**What actually happens, step by step.** On OpenReview, every paper is a forum page of threaded notes, each with its own visibility. **[from docs]** OpenReview "aims to promote openness in scientific communication, particularly the peer review process" and lets chairs "control structure of review/comment forms, read/write access, and its timing" ([about](https://openreview.net/about)). NeurIPS, ICML, ICLR, CVPR and ARR all run on it, with very different openness settings:

| Venue | What becomes public **[from docs]** | Source |
|---|---|---|
| ICLR 2027 | "Official reviews are anonymous and publicly visible"; logged-in users can comment publicly; all submissions and reviews, accepted, rejected or withdrawn, released after notification | [author guidelines](https://iclr.cc/Conferences/2027/AuthorGuidelines) |
| NeurIPS 2026 | "Reviews, meta-reviews, and any discussion with the authors will be made public for accepted papers"; rejected papers can opt in | [handbook](https://neurips.cc/Conferences/2026/MainTrackHandbook) |
| ICML 2026 | For accepted papers: the submitted version, anonymized reviews, meta-reviews, rebuttal and discussion | [CFP](https://icml.cc/Conferences/2026/CallForPapers) |
| ARR | "reviews on ARR will not be made publicly visible" | [ACL 2026 call](https://2026.aclweb.org/calls/main_conference_papers/) |
| CVPR 2026 | "The reviews and author responses will never be made public" | [author guidelines](https://cvpr.thecvf.com/Conferences/2026/AuthorGuidelines) |

Before your first review or rebuttal, read twenty ICLR forums in your area, accepted and rejected, and note which objections moved scores (my estimate).

**Rebuttal rules differ sharply.** **[from docs]** NeurIPS 2026: "The per-review rebuttal limit is 10,000 characters" and "authors may not submit revisions of their paper or supplemental material". ICML 2026 runs three rounds, "rebuttal, reviewer follow-up, author follow-up", "each limited to 5000 characters" ([reviewer instructions](https://icml.cc/Conferences/2026/ReviewerInstructions)). ICLR 2027 lets authors "revise their paper until the end of the public discussion period". CVPR 2026's rebuttal is "limited to a one-page PDF file". The [`rebuttal.md`](../code/research/phd/templates/rebuttal.md) template turns these into a planning table, then routes each answer through the four patterns of `review_response_template.md` (not included in public edition) (Chapter 54.6): reviewer right, misunderstanding, fair request you cannot meet, disagreement. The author's worked example, answering weakness W2 of the P3.7 review, is in `rebuttal_example.md` (local/historical artifact omitted): when the requested experiment does not fit the window, it narrows the claim instead of arguing.

**Reviewing now comes with submitting.** **[from docs]** ICML 2026: "All submissions must have at least one author who agrees to serve as a reviewer". ICLR 2027: "All authors who are on 3 or more papers must serve as a reviewer for at least 6 papers", and a group of authors none of whom has had a paper accepted may submit at most one ([author guidelines](https://iclr.cc/Conferences/2027/AuthorGuidelines)). CVPR 2027: "All authors commit to serve as reviewers, area chairs, or senior area chairs when invited" ([CFP](https://cvpr.thecvf.com/Conferences/2027/CallForPapers)). ARR, from October 2026, guarantees review only to submissions that "contribute a qualified service contributor" ([ARR CFP](https://aclrollingreview.org/cfp)).

**LLM policies are venue-specific and strict.** **[from docs]** NeurIPS 2026 reviewers "must not use LLMs except for papers where this is specifically allowed, and must only use the sanctioned LLM" ([handbook](https://neurips.cc/Conferences/2026/MainTrackHandbook)); ICML 2026 lets authors require "Policy A (Conservative): Use of LLMs for reviewing is strictly prohibited" ([LLM policy](https://icml.cc/Conferences/2026/LLM-Policy)); ICLR 2027 permits limited use with mandatory disclosure ([reviewer policy](https://iclr.cc/Conferences/2027/AIPolicyForReviewers)); CVPR 2026: "LLMs are NOT allowed to be used to write reviews or meta-reviews" ([reviewer guidelines](https://cvpr.thecvf.com/Conferences/2026/ReviewerGuidelines)). The tutorial's critique loop ([`MENTOR.md`](../MENTOR.md)) uses an LLM on *your own* work; never paste a confidential submission into one unless that venue's policy for that paper permits it.

## P3.4 Journals: JMLR and TMLR

> **Mental model**
>
> ```text
> conference: fixed deadline → one shot of reviews → accept/reject → next venue
> journal:    submit any day → action editor → reviews → revise → (decision) → no conference
>             TMLR: rolling, ~2-month target, "claims supported by evidence" criterion
> ```
>
> **Model:** ML journals are where work goes when it needs space, time or a correctness-first criterion, and they are now a route back into the conferences.
> **Misconception replaced:** "Journals are where ML papers go to die." TMLR's criterion is closer to good science than a conference's.
> **Do now:** Read the two TMLR acceptance questions below and apply them to your last write-up.

**JMLR.** **[from docs]** The *Journal of Machine Learning Research* is free to read and publish in; an action editor "assigns the paper to three reviewers", decisions are Accept and Reject ([author info](https://www.jmlr.org/author-info.html)), and "The current average time to decision is around 3 months" ([FAQ](https://www.jmlr.org/faq.html)). It takes substantially extended conference papers. Its **MLOSS track** publishes software papers: an open-source licence, a four-page description, and reviewers looking for "Evidence of an active user community" and "Extensive unit and integration testing" ([MLOSS](https://www.jmlr.org/mloss/mloss-info.html)). A well-tested tool you maintain (Chapter 51) can be a JMLR paper.

**TMLR.** **[from docs]** *Transactions on Machine Learning Research* "emphasizes technical correctness over subjective significance", takes conference-length papers with "fast turnarounds and double blind reviewing", and runs its review on OpenReview ([TMLR](https://www.jmlr.org/tmlr/index.html)). Its acceptance criteria are two questions: "Are the claims made in the submission supported by accurate and convincing evidence?" and "Would some individuals in TMLR's audience be interested in the findings of this paper, and does the paper communicate those findings clearly to its intended audience?" ([acceptance criteria](https://www.jmlr.org/tmlr/acceptance-criteria.html)). An action editor is assigned "within a week" and at least three reviewers ([editorial policies](https://www.jmlr.org/tmlr/editorial-policies.html)); reviews are due within two weeks for papers up to 12 pages ([reviewer guide](https://www.jmlr.org/tmlr/reviewer-guide.html)); the process "aims to deliver a final decision approximately 9 weeks after submission" without guarantees ([FAQ](https://jmlr.org/tmlr/faq.html)). TMLR awards certifications, including Reproducibility ("papers whose primary purpose is reproduction of other published work") and Survey.

**The journal-to-conference track.** **[from docs]** Since October 2025, JMLR and TMLR papers published from January 1, 2025 (TMLR ones with a J2C, Featured or Outstanding certification) can be presented at NeurIPS, ICML or ICLR ([J2C](https://neurips.cc/public/JournalToConference); [TMLR news](https://jmlr.org/tmlr/news/)).

Why this matters (my estimate): TMLR's first question is the rubric's evidence dimension as an acceptance rule, so a careful reproduction or negative result is what it exists to publish, often the right first venue for a self-directed researcher (Part 4).

## P3.5 What reviewers actually check

Turn review concerns into a rebuttal with [Writing 3 §W3.9](00_writing_3_from_draft_to_published.md#w39-read-reviews-as-a-set-of-testable-concerns).

For evaluating ML scholarship, benchmarks, and reviews, read [Lipton and Steinhardt](../paper/explainers/lipton_troubling_trends_1807.03341.md), [Sculley et al.](../paper/explainers/sculley_winners_curse_2018.md), [Raji et al.](../paper/explainers/raji_everything_benchmark_2111.15366.md), [Dehghani et al.](../paper/explainers/dehghani_benchmark_lottery_2107.07002.md), [Bourne and Korngreen](../paper/explainers/bourne_reviewers_2006.md).

> **Mental model**
>
> ```text
> reviewer form:   summary → strengths/weaknesses (quality, clarity, significance, originality)
>                  → questions → limitations → overall (1–6) + confidence (1–5) → ethics
> paper checklist: claims · limitations · reproducibility · code/data · error bars · compute · ethics ...
> critique rubric: claim precision · design validity · evidence · communication · next step
> ```
>
> **Model:** The form tells you what the venue values; the checklist tells you what evidence the authors promised; the rubric tells you how to score whether it is there.
> **Misconception replaced:** "Reviewers judge whether the paper is impressive." They are asked to judge whether its claims are supported, clear, significant and original, and to say why.
> **Do now:** Open the [paper checklist](https://neurips.cc/public/PaperChecklist) and answer item 7 for your Chapter 47 or 49 result.

**What actually happens, step by step.** A reviewer fills the venue's form. The NeurIPS 2026 form, **[from docs]** from the "Review Form" section of the [Main Track Handbook](https://neurips.cc/Conferences/2026/MainTrackHandbook):

| Field | What it asks (quoted where short) |
|---|---|
| Summary | "Briefly summarize the paper and its contributions. This is not the place to critique the paper" |
| Contribution type | confirm you read the guidelines for the declared type |
| Strengths and weaknesses | a narrative "addressing the four dimensions of Quality, Clarity, Significance, and Originality" |
| Quality, Clarity, Significance, Originality | each "4 excellent / 3 good / 2 fair / 1 poor" |
| Questions | "(ideally 3-5)… state the clear criteria under which your evaluation score could increase or decrease" |
| Limitations | whether limitations and societal impact are adequately addressed ("If so, simply leave 'yes'") |
| Overall | 6 Strong Accept · 5 Accept · 4 Borderline accept · 3 Borderline reject · 2 Reject · 1 Strong Reject; 4 and 3 carry "Please use sparingly" |
| Confidence | 5 "absolutely certain" … 1 "an educated guess" |
| Ethical concerns | none/minor, or a major concern in one of eight categories (human subjects, privacy/copyright/consent, data quality, safety and security, bias, deception, environment, human rights) |
| Paper formatting concerns | noted, but "your overall reviewing score should not be decreased" for them |
| Code of conduct, responsible reviewing | acknowledgements, "including the policies for LLM use" |

The 2025 form used the same scales without the contribution-type and formatting fields ([2025 guidelines](https://neurips.cc/Conferences/2025/ReviewerGuidelines)). ICML 2026 is nearly identical: it names the four axes Soundness, Presentation, Significance and Originality, and labels overall scores 4 and 3 "Weak accept" and "Weak reject" ([reviewer instructions](https://icml.cc/Conferences/2026/ReviewerInstructions)). ARR separates soundness from excitement (each 1–5) and makes the overall score a destination, from 4 "Conference" and 3 "Findings" to 1 "Do not resubmit" ([ARR review form](https://aclrollingreview.org/reviewform)); copy that separation in your head, because whether claims are supported is a different question from whether the result matters. ICLR's and CVPR's numeric scales were not on any page I could fetch (OpenReview blocked automated access) **(unverified)**.

**The paper checklist is the reviewer's evidence list.** **[from docs]** NeurIPS requires a 16-item [paper checklist](https://neurips.cc/public/PaperChecklist) in every submission ("papers not including the checklist will be desk rejected"); it does not count toward the page limit, and "answering 'no' or 'n/a' is not grounds for rejection". The items: Claims; Limitations; Theory, Assumptions and Proofs; Experimental Result Reproducibility; Open Access to Data and Code; Experimental Setting/Details; Experiment Statistical Significance; Experiments Compute Resource; Code of Ethics; Broader Impacts; Safeguards; Licenses; Assets; Crowdsourcing and Research with Human Subjects; IRB Approvals; Declaration of LLM usage. Two items carry the most weight in this program's terms. Item 7: answer yes "if the results are accompanied by error bars, confidence intervals, or statistical significance tests, at least for the experiments that support the main claims", and "It should be clear whether the error bar is the standard deviation or the standard error of the mean" (the Chapter 47.6 distinction). Item 8 asks for "type of compute workers, memory, time of execution" and whether "the full research project required more compute than the experiments reported" (P3.9). The ACL equivalent is the [Responsible NLP checklist](https://aclrollingreview.org/responsibleNLPresearch/), whose section C asks for parameter counts, "total computational budget (e.g., GPU hours)", hyperparameters and whether results are "max, mean, etc. or just a single run"; ARR desk-rejects papers without a limitations section ([ARR CFP](https://aclrollingreview.org/cfp)).

**How the three instruments line up.** The form is the output format, the checklist a list of promises to verify, and the rubric ([`rubric.md`](../code/research/rubric.md)) the scoring procedure: "no quote, no score". A score without the missing control is an opinion; a control without the claim it undermines is a complaint.

| Rubric dimension | Form field it informs | Checklist items to verify |
|---|---|---|
| Claim precision | Quality, Clarity; the claims table | 1 Claims, 2 Limitations |
| Design validity | Quality; Weaknesses | 3 Theory, 4 Reproducibility, 6 Setting |
| Evidence and analysis | Quality, Significance | 7 Statistical significance, 5 Code/data |
| Communication | Clarity | 4, 6 (could a stranger rerun it?) |
| Next-step quality | Questions ("score could increase or decrease") | 2 Limitations |

**Separate validity from extension.** [Chapter 63.8](63_evaluating_research_claims.md#638-reviewing-turn-uncertainty-into-an-actionable-request) shows how to turn your uncertainty into a request the authors can answer; [Chapter 47.9](47_how_research_works.md#479-collaboration-and-review-make-disagreement-productive) separates fatal validity problems from interesting extensions. Demanding every possible extension as if it were a correctness issue is the most common failure of new reviewers (my estimate).

## P3.6 Becoming a reviewer

> **Mental model**
>
> ```text
> workshop reviewer (invited by organizers / volunteer form)
>      → TMLR volunteer reviews (any OpenReview user, AE's discretion)
>      → reciprocal reviewer at a main conference (as an author)
>      → invited reviewer → area chair (years later)
> ```
>
> **Model:** Reviewing is the cheapest way to see a hundred papers' worth of research decisions, and it is open to you before any acceptance.
> **Misconception replaced:** "You have to be senior to review." Venues recruit tens of thousands of reviewers a year; the bottleneck is reliability, not seniority.
> **Do now:** Make an OpenReview profile with your real name, your public work and your areas, today.

**What actually happens, step by step.** Become visible on OpenReview, volunteer where that is accepted, write careful reviews, get invited again. **[from docs]** TMLR: "you can volunteer to review any individual submission via OpenReview (a 'Volunteer to Review' button should be visible if you are logged in)"; accepting is "up to the discretion of the action editor" ([FAQ](https://jmlr.org/tmlr/faq.html), [editorial policies](https://www.jmlr.org/tmlr/editorial-policies.html)). NeurIPS 2026 requires "an active OpenReview profile" of all authors and reviewers. Workshop organizers usually post reviewer calls with their announcements (my estimate), and once you are an author at ICML, ICLR, CVPR or an ARR venue, reciprocal reviewing makes you a reviewer.

**How to write a review, as a procedure (my estimate, built from the forms above).**

1. **Conflicts and policy.** Collaborator, same institution, personal tie: decline. Read the LLM and confidentiality rules.
2. **First pass:** abstract, figures, tables, conclusion; write the summary. If you cannot, that is a clarity finding.
3. **Claims table:** two to five claims, each with a locator and the evidence offered (Chapter 47.2's evidence map).
4. **Second pass:** for each claim, the design question: could this experiment have shown the authors were wrong? Baseline, variance source, confounder?
5. **Checklist pass:** verify the answers that matter for the claims; a "yes" without a matching section is a finding.
6. **Weaknesses as requests:** what is missing, where, which claim it affects, what would resolve it, major or minor.
7. **Questions with stakes, then scores, then the justification;** last, a tone check: the authors may be students.

`review_form.py` enforces steps 3–7 (locators, severities, resolutions, score conditions, quoted rubric scores, a major weakness behind any reject-side score). It checks form, not judgment. Whether your reading catches what experts later raised is what P3.7's experiment measures, one paper at a time and with a wide interval. Nothing in this chapter certifies you as a reviewer; venues decide that by inviting you again.

## P3.7 A full worked review: "Attention is not Explanation" in the NeurIPS form

> **Mental model**
>
> ```text
> PDF ──3 passes──► claims table ──► checklist pass ──► rubric scores (quoted)
>                                      ──► weaknesses as requests ──► questions with stakes ──► scores ──► justification
> then: compare with a published critique of the same paper → which objections did you anticipate?
> ```
>
> **Model:** A review is a measurement of a paper's evidence; like any measurement, it can be checked against an independent one.
> **Misconception replaced:** "There is no right answer in reviewing." There are better and worse reviews, and published critiques let you see which.
> **Do now:** Before reading the review below, read the paper's abstract and Table 2 in `paper/06_interpretability/jain_wallace_attention_not_explanation_1902.10186.pdf` and write your overall score (1–6). The PDFs under `paper/` are not tracked; if the file is missing, fetch the shelf with `python3 paper/download_papers.py --only 06_interpretability`, or read [arXiv 1902.10186v3](https://arxiv.org/abs/1902.10186v3).

**What actually happens, step by step.** I read the arXiv v3 PDF of Jain and Wallace (2019) in full, filled `runs/research/reference/phd/part3/review.yaml` with the form's fields, and rendered it. **[run here]**:

```bash
.venv/bin/python code/research/phd/review_form.py runs/research/reference/phd/part3/review.yaml --out work/phd/reference_review.md
.venv/bin/python code/research/phd/review_form.py runs/research/reference/phd/part3/review.yaml --check --out work/phd/reference_review.md
```

```text
complete: runs/research/reference/phd/part3/review.yaml passes every check (render current: work/phd/reference_review.md)
```

This replays the reference review into your reader directory. It is a demonstration, not your completion artifact. Do not redirect output into `runs/research/reference/`: shell redirection bypasses the script’s output guard.

Three disclosures (a reviewer states what they did not do): the paper is reviewed **as if** it were a NeurIPS 2026 submission (it was published at NAACL 2019); the review was drafted by the tutorial's authoring model, the kind of tool venue LLM policies regulate, on a public paper as a teaching artefact; and the reviewer had read the rebuttal's explainer first, so the review is **not blind**.

The full review, as rendered (`review.md` (local/historical artifact omitted)):

---

#### The review: Attention is not Explanation

- **Authors:** Sarthak Jain, Byron C. Wallace · **arXiv:** 1902.10186 (v3, 8 May 2019) · **Venue of record:** NAACL-HLT 2019, pages 3543-3556, doi 10.18653/v1/N19-1357
- **Reviewed as:** Practice review in the NeurIPS 2026 main-track form, written as if the arXiv v3 were a new submission. The paper was actually reviewed and published at NAACL 2019; this review has no connection to that process.
- **Local copies:** `paper/06_interpretability/jain_wallace_attention_not_explanation_1902.10186.pdf`, `paper/explainers/jain_wallace_attention_not_explanation_1902.10186.md`
- **What I read:** The full arXiv v3 PDF: §1-§6, Algorithms 1-3, Tables 1-2, Figures 1-8 and Appendices A-D, plus the local explainer. About three hours, in the three-pass order of Chapter 47.2.
- **What I did not check:** I did not run the released code, browse the online plot interface, read the ConvNet results in the supplement, or verify dataset preprocessing. Contamination: before writing, I had read the explainer of the later rebuttal (Wiegreffe and Pinter 2019), so this review is not blind; the recall score computed from it in P3.7 is an upper bound, not a measurement of blind skill.

#### Summary

The paper asks whether attention weights in standard attentive NLP models can be read as faithful explanations of a prediction. It operationalizes faithfulness as two properties: attention should correlate with established feature-importance measures (input gradients and leave-one-out), and substantially different attention distributions should produce different predictions. Across ten-plus classification, question-answering and inference datasets with a BiLSTM encoder and additive attention, the Kendall correlation between attention and gradient importance is weak (Table 2; for example 0.08 ± 0.15 on 20 Newsgroups class 0), randomly permuting attention often changes the output little (Figure 6), and per-instance optimized adversarial attention distributions with near-maximal Jensen-Shannon divergence keep the output within a total-variation tolerance of 0.01 (Figure 7). A simple averaging encoder shows much higher agreement (Figure 5). The authors conclude that attention weights should not be treated as explanations, at least for recurrent encoders, and release code.

**Contribution type (as declared, read with its criteria):** General

#### Strengths and weaknesses

**Strengths**

S1. Turns a vague practice ("the heatmap explains the decision") into two explicit, testable properties, so a reader can disagree with a definition rather than with an impression. *(§1, research questions 1-2)*
S2. Breadth with consistent direction: the pattern holds across classification, QA and NLI datasets of very different lengths, and the exceptions (the Diabetes positive class) are reported rather than smoothed over. *(Table 1, Table 2, §4.2.1)*
S3. A built-in contrast condition: the non-contextual averaging encoder shows much higher attention-importance agreement, which points at contextual mixing in the hidden states as the mechanism rather than at attention per se. *(Figure 5, Table 2 (Average column), §4.1)*
S4. Reproducibility support beyond the norm of its year: code, an interactive browser of every plot, hyperparameters, and the gradient-detachment choice explained. *(abstract, §4, Appendix A, Appendix B)*
S5. A specific limitations paragraph that names the ground-truth problem of gradient/LOO measures, Kendall-tau noise from irrelevant tokens, the small set of attention variants and the absence of seq2seq tasks. *(§6)*

**Weaknesses**

W1 [major]. The counterfactual tests intervene on the attention vector with the hidden states and decoder fixed and optimize a new distribution per instance. Such a distribution need not be producible by any trained attention module, so its existence shows that a sufficient weighting is not unique; it does not show that the trained model's own attention is unfaithful. The authors note this themselves ("the adversarial weights themselves may be scored as unlikely under the attention module parameters") but the abstract's conclusion does not carry the caveat. *(§4.2.2, Eq. 1, Algorithm 3, §6)* **Would be resolved by:** A model-consistent adversary (a model trained end to end to differ in attention while matching predictions), or reporting how likely each adversarial distribution is under the trained attention parameters.
W2 [major]. No baseline establishes that attention matters for each prediction at all. If a model with attention frozen to uniform weights performs about as well, then small output changes under permutation are expected and say nothing about explanation; the permutation and adversarial results are only informative on datasets where attention is necessary. *(§4.2.1, Figure 6, Table 1 (only attentive-BiLSTM performance reported))* **Would be resolved by:** Per-dataset test performance with uniform attention; restrict the counterfactual conclusions to datasets where learned attention clearly beats it.
W3 [major]. "Very different" is not calibrated. Adversarial Jensen-Shannon divergences are compared with the 0.69 upper bound, not with the divergence between attention maps of the same architecture trained from different random seeds; and no result reports variation across training runs. *(Figure 7, Figure 8, Appendix A (no seeds or run counts))* **Would be resolved by:** Train several seeds per dataset; report seed-to-seed attention JSD as the reference distribution against which adversarial JSD is read.
W4 [minor]. The correlation test needs a ground truth it does not have. Gradient and leave-one-out scores are themselves imperfect, and the gradient is computed with the attention module detached, which defines one particular quantity. Low agreement is consistent with attention being right and the importance measures wrong. *(§4.1, Algorithm 1, Appendix B, §6)* **Would be resolved by:** Add a task with known rationales (synthetic, or human-annotated) or the top-k agreement analysis the authors mention in §6.
W5 [minor]. The scope of the abstract exceeds the evidence. Experiments use single-layer recurrent encoders with additive attention (dot-product "generally comparable"), while the abstract says "standard attention modules do not provide meaningful explanations"; multi-head self-attention is not tested. *(abstract, §2, §6)* **Would be resolved by:** State the tested architectures in the abstract and title-level claims, as the introduction already does ("at least for RNN-based models").

#### Ratings

| Field | Score | Label |
|---|---:|---|
| Quality | 2 | fair |
| Clarity | 3 | good |
| Significance | 4 | excellent |
| Originality | 3 | good |
| Overall | 4 | Borderline accept |
| Confidence | 4 | You are confident in your assessment, but not absolutely certain. It is unlikely, but not impossible, that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work. |

#### Questions for the authors

Q1. What test performance does each model reach with attention frozen to uniform weights? **My score would change if:** If learned attention clearly beats uniform on every dataset, weakness W2 dissolves and quality rises to 3; if uniform matches it on most datasets, I would ask that the counterfactual claims be restricted to the remainder.
Q2. How do adversarial JSDs compare with the JSD between attention maps of identical models trained from different seeds? **My score would change if:** Small seed-to-seed divergence would strengthen the adversarial result and move me toward Accept; seed divergence comparable to the adversaries would mean "very different" needs recalibration.
Q3. Can any setting of the attention parameters, with the encoder fixed, produce the adversarial distributions, or a model trained end to end with a divergence objective? **My score would change if:** A model-consistent adversary that preserves predictions would resolve W1 and move my overall score to 5.
Q4. How many trained models underlie each dataset's results in Table 2 and Figures 6-8? **My score would change if:** Results over several seeds with their spread would raise my confidence in the direction of the correlations, which is the paper's most robust finding.

#### Limitations

Adequately addressed: **yes**. §6 is specific and honest about ground truth, Kendall-tau noise, attention variants and seq2seq. The problem is placement: none of these limits reaches the abstract, whose last two sentences are the ones readers will quote.

#### Ethics

Flag for ethics review: **no**. No concern requiring ethics review. Two MIMIC-III tasks use credentialed-access clinical notes; the paper does not describe the data-use agreement, which the licenses item of the checklist would ask the authors to state.

#### Justification of the overall score

The question is important and the paper's most robust contribution is real: across many datasets, attention over contextual recurrent states agrees only weakly with standard importance measures, much less than attention over a non-contextual encoder. That alone is a useful warning against reading heatmaps as explanations. The counterfactual half is weaker than the abstract implies: per-instance adversaries with frozen hidden states establish non-uniqueness of a sufficient weighting, not unfaithfulness of the trained model, and without a uniform-attention baseline and seed-variance calibration the reader cannot tell how surprising the observed divergences are. I lean to accept because the claims can be narrowed to what the evidence shows without losing the contribution, and two of the three missing controls are cheap. I would move to Accept if the abstract is scoped to the tested encoders and the uniform-attention and seed-variance controls are added.

#### Claims and evidence (reviewer's working table)

| # | Claim | Locator | Evidence | Verdict |
|---|---|---|---|---|
| C1 | learned attention weights are frequently uncorrelated with gradient-based measures of feature importance | abstract; §4.1, Table 2 | BiLSTM gradient Kendall tau means range from 0.08 (20News class 0) to 0.47 (Diabetes class 0); the Table 2 caption itself says "correlation does tend to exist, just weakly". | partly supported |
| C2 | one can identify very different attention distributions that nonetheless yield equivalent predictions | abstract; §4.2.2, Figure 7 | Per-instance optimized adversaries reach high JSD within TVD 0.01 (classification) or 0.05 (QA) for many instances; the existence claim holds for the tested setup. | supported |
| C3 | attention over a simple averaging encoder agrees better with importance measures | Figure 5, Table 2 | Average-encoder gradient tau 0.48-0.84 across datasets versus 0.08-0.47 for the BiLSTM. | supported |
| C4 | standard attention modules do not provide meaningful explanations and should not be treated as though they do | abstract | Tested only on single-layer recurrent (and supplementary convolutional) encoders with additive or dot-product attention; "meaningful explanation" is operationalized by two properties whose failure the counterfactual design cannot fully establish (W1-W3). | unsupported |

#### Paper-checklist items and reviewer conduct

The checklist pass (claims *partly*, limitations *yes*, reproducibility *partly*, code and data *yes*, statistical significance *partly*, compute *no*, each with a locator) and the conduct statements (conflicts, LLM use, confidentiality) are in the rendered `review.md` (local/historical artifact omitted).

#### The paper scored against the critique rubric (`code/research/rubric.md`)

| Dimension | Level (1–5) | Quoted evidence |
|---|---:|---|
| claim precision | 2 | “Our findings show that standard attention modules do not provide meaningful explanations and should not be treated as though they do.” |
| design validity | 2 | “ŷ (i) ← Dec(h, α(i)) . h is not changed” |
| evidence | 3 | “Were low correlations due simply to noise, we would not expect this.” |
| communication | 3 | “There are important limitations to this work and the conclusions we can draw from it.” |
| next step | 2 | “we hope this work motivates further development of principled attention mechanisms.” |

---

**Reading the review as a reviewer would.** Four decisions in it are the craft.

*The summary contains no judgment. The weaknesses separate validity from extension:* W1–W3 are major because each, unresolved, leaves a headline claim (the counterfactual half) unsupported; W4–W5 are minor (a limitation the authors discuss, and an edit). "Test multi-head self-attention in Transformers" is deliberately *not* a weakness: it is an extension to a different object (Chapter 47.9). *Every request says what would resolve it and what it would do to the score* (Q3 moves the overall to 5), giving the authors a target and the AC a way to read the rebuttal. *The score follows from the justification:* a robust half and an over-read half make a 4 (to be used sparingly); weighting significance more could defend 5, treating the overclaim as a correctness problem 3.

**Scoring the paper with the critique rubric.** The rubric forces a quoted sentence per dimension, and the quotes are uncomfortable: the abstract sentence "standard attention modules do not provide meaningful explanations" scores 2 on claim precision because the scope ("at least for RNN-based models") exists in §1 but not in the sentence everyone quotes; Algorithm 3's comment "h is not changed" is the whole of weakness W1 in five words.

**The answer key: what the field actually objected to.** Wiegreffe and Pinter's paper is a published critique of exactly this paper. **[from docs]** Its abstract proposes "four alternative tests to determine when/whether attention can be used as explanation: a simple uniform-weights baseline; a variance calibration based on multiple random seed runs; a diagnostic framework using frozen weights from pretrained models; and an end-to-end adversarial attention training protocol", and argues that the original claim "depends on one's definition of explanation" (arXiv 1908.04626 v2, local PDF `paper/06_interpretability/wiegreffe_pinter_attention_not_not_explanation_1908.04626.pdf`). Its §2.1 states the argument under two headings, "Attention Distribution is not a Primitive" and "Existence does not Entail Exclusivity", and ends: "they haven't provided a baseline of how much variation is to be expected in learned attention distributions". The original authors had seen an earlier version of the argument: the v3 acknowledgements thank Pinter and Wiegreffe "for helpful comments on previous versions of this paper", and the rebuttal's footnote 1 says the critique first appeared as a blog post, after which the authors posted v3 "which addresses some of the issues".

### 🔬 Do: an experiment, end to end

**Question.** How many of the objections that experts later raised against a paper does a careful first review anticipate?

**Hypothesis and prediction.** Your 🧠 prediction, made precise. Before you choose the paper, write three things in the log: (1) your strict recall, as a number; (2) the Wilson 95% interval you expect around it (Table 1 below lists it for every possible count out of five, so check your guess against it after writing); (3) your practice gate (next paragraph). You are predicting a measurement and how uncertain it will be. You are not predicting whether you are "ready to review": this experiment cannot measure that, and the rest of this block shows why.

**Metric.** *Objection recall*: the published critique is coded into a fixed list of objections (the unit is decided before coding: for a critique paper, the tests its abstract enumerates plus its central argument; for a public review forum, each distinct weakness marked as major by any official reviewer). Each objection is marked **yes** (your review raises the same concern), **partial** (an adjacent concern) or **no**. `review_form.py recall` reports credit (yes = 1, partial = ½) over the number of objections, the strict count of yes, a Wilson 95% interval on the strict count, and the range across coders.

**Variance sources and error bar.** Two for a single paper, reported separately, and a third once you have several. (1) *Few objections*: with five, one objection moves recall by 0.2; the Wilson interval states that uncertainty. (2) *Coding judgment*: code the list under a lenient and a strict rule written down in advance, or have a second person (or a fresh LLM session given only the two documents and the rule) code it; the between-coder range is the second error bar. (3) *Paper difficulty*, once you review more than one paper: some papers hide their design flaws better than others, so your recall varies from paper to paper beyond what five coin-flips would give. One paper cannot show this source; Table 3 below shows what it does to the interval once you pool papers.

**Practice gate (set it now, before choosing the paper).** You will have to decide what to practise next, and deciding after you see the number invites rationalizing it. So fix the decision rule in advance. This chapter suggests: strict blind recall of at least 0.6 on each of two different papers → move from practice reviews of public papers to volunteering (P3.6), and keep the log running; below 0.4 on a paper → spend the next practice cycle on the design-validity pass before the next review (see "With a low number" below); anything else → review one more practice paper. Copy those cutoffs or write your own, but write them before you code. You may revise them between papers, with the reason written in the log, never after seeing the number they would judge.

Be exact about what these cutoffs are. They are an **exploratory practice threshold** that you set for yourself: 0.6 is three of five (where the reference run's strict count landed), 0.4 is two of five, and both are round numbers picked for convenience. Nothing in this chapter validates 0.6 against reviewing quality, and no venue asks for it. You may volunteer before passing the gate; the gate decides where your practice time goes, not whether you are allowed to review. This is the same move as [Chapter 63.4](63_evaluating_research_claims.md#effect-size-practical-thresholds-and-power)'s practical reference threshold, which that chapter calls "a design choice, not an empirically established application benefit", and it is pre-registration in miniature ([Chapter 63.5](63_evaluating_research_claims.md#635-pre-registration-for-yourself)).

**Design.** Choose a paper with a public expert critique **that you have not read**:

- *Option A (library pair):* review Kaplan et al.'s scaling laws ([explainer](../paper/explainers/kaplan_scaling_laws_2001.08361.md), PDF in `paper/03_pretraining_and_scaling/`) and use Chinchilla's discussion of why its conclusions differ ([explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md)) as the critique. Contamination warning: Chapters 47–50 discuss Chinchilla; record what you already know in the log before starting.
- *Option B (cleaner):* pick an ICLR 2026 submission in your area on OpenReview, download only the PDF, write your review blind, then open the forum and code the official reviewers' major weaknesses as the objections. The forum is public because ICLR releases all reviews (P3.3).

Control: the reference run below, on Jain and Wallace (2019), uses the same coding procedure. Do not use that pair for yourself; you have now read the critique.

**Commands. [run here]** Reference run:

```bash
.venv/bin/python code/research/phd/review_form.py recall runs/research/reference/phd/part3/objections.yaml
```

```text
objections in the published critique: 5
coder=lenient_rule credit=3.5/5 recall=0.700 strict_yes=3/5 wilson95(strict)=[0.231, 0.882]
coder=strict_rule credit=3.0/5 recall=0.600 strict_yes=3/5 wilson95(strict)=[0.231, 0.882]
between-coder range of recall: 0.600–0.700
```

The coding is in `objections.yaml` (local/historical artifact omitted): the review anticipated the uniform-weights baseline (W2, Q1), the seed-variance calibration (W3, Q2) and the end-to-end adversary (W1, Q3); it partly anticipated the definitional argument ("existence does not entail exclusivity") under the lenient rule only; and it missed the diagnostic test entirely (using a model's attention as frozen weights to guide a simpler classifier). Your run:

```bash
.venv/bin/python code/research/phd/review_form.py init work/phd/review.yaml
# ... write the review blind, then:
.venv/bin/python code/research/phd/review_form.py work/phd/review.yaml          # -> work/phd/review.md
.venv/bin/python code/research/phd/review_form.py work/phd/review.yaml --check
cp runs/research/reference/phd/part3/objections.yaml work/phd/objections.yaml   # then replace every entry with your critique's objections
.venv/bin/python code/research/phd/review_form.py recall work/phd/objections.yaml
```

**Results table (copy into your log).**

| Paper | Critique / forum | Objections (n) | Coder A recall | Coder B recall | Strict yes | Wilson 95% | Blind? | Prediction (recall; interval) | Gate set before coding |
|---|---|---:|---:|---:|---:|---|---|---|---|
| Jain & Wallace 2019 (reference) | Wiegreffe & Pinter 2019 | 5 | 0.700 (lenient rule) | 0.600 (strict rule) | 3 | [0.231, 0.882] | **no** | — | — |
| yours | | | | | | | | | |

**Analysis questions.** Which *kind* of objection did you miss: a missing baseline, a variance estimate, an alternative explanation, a definitional argument, or a new diagnostic test? (The reference missed the one that required inventing an experiment rather than noticing a missing control.) Was any coder disagreement about the rule or about reading your own review?

**How wide is the interval?** Before you read anything into your number, see what five objections can and cannot tell you. The script below uses the same `wilson` function as `review_form.py recall`, plus a small seeded simulation. **[run here]**:

```bash
OMP_NUM_THREADS=4 .venv/bin/python runs/research/reference/phd/part3/calibration_width/calibration_width.py
```

```text
Table 1. One paper, n = 5 objections, Wilson 95% interval on strict recall
strict yes  recall     lo     hi  width
         0   0.000  0.000  0.434  0.434
         1   0.200  0.036  0.624  0.588
         2   0.400  0.118  0.769  0.652
         3   0.600  0.231  0.882  0.652
         4   0.800  0.376  0.964  0.588
         5   1.000  0.566  1.000  0.434

Table 2. p papers x 5 objections pooled, observed mean recall 0.6, Wilson 95% (best case: objections independent, papers equally hard)
papers    N    k     lo     hi  width  lo > 0.4?
     1    5    3  0.231  0.882  0.652         no
     2   10    6  0.313  0.832  0.519         no
     5   25   15  0.407  0.766  0.359        yes
    10   50   30  0.462  0.724  0.262        yes
    20  100   60  0.502  0.691  0.189        yes
    40  200  120  0.531  0.665  0.135        yes

Table 3. Simulated reader histories, true mean recall 0.6, 5 objections per paper, 20000 histories per row, seed 0
  tau papers  t-int median width  t-int coverage  pooled-Wilson coverage  P(t-int lo > 0.4)
 0.00      2               1.000           0.871                   0.982              0.194
 0.00      5               0.497           0.953                   0.934              0.346
 0.00     10               0.303           0.954                   0.943              0.710
 0.00     20               0.204           0.947                   0.949              0.969
 0.00     40               0.140           0.949                   0.948              1.000
 0.15      2               1.000           0.868                   0.954              0.160
 0.15      5               0.566           0.944                   0.884              0.267
 0.15     10               0.358           0.949                   0.889              0.567
 0.15     20               0.238           0.950                   0.905              0.907
 0.15     40               0.164           0.950                   0.905              0.997
```

Read it in three steps.

- *One paper (Table 1).* Every count from one to four out of five gives an interval that contains both cutoffs: 2/5 gives [0.118, 0.769], 3/5 gives [0.231, 0.882]. One paper cannot tell a reader whose long-run recall is 0.4 from one whose recall is 0.6. Two papers at 3/5 each, pooled as 6/10, give [0.313, 0.832] (Table 2, second row), which still contains 0.4. So "0.6 on two papers" is a decision rule, not a test that separates the cutoffs.
- *Many papers, best case (Table 2).* Suppose every objection were an independent coin flip with the same chance on every paper. Then pooling is legitimate and the interval narrows with the total count, N = 5 × papers: of the rows computed, five papers is the first whose lower bound clears 0.4 ([0.407, 0.766]); ten papers give [0.462, 0.724]; twenty give [0.502, 0.691], width 0.189; forty give width 0.135.
- *Many papers that differ in difficulty (Table 3).* Each simulated paper gets its own true recall, drawn around a mean of 0.6 with between-paper standard deviation τ. τ = 0.15 is my assumption for illustration, not a measurement; your own log will estimate it. Five objections are coded per paper, and the interval treats the *paper* as the unit: compute each paper's recall, then a Student t interval over the p papers, mean ± t × SD / √p, where SD is the standard deviation of the per-paper recalls and t is the 97.5th percentile of the t distribution with p − 1 degrees of freedom (12.706 for two papers, 2.093 for twenty; the script's `T975` table, which matches `scipy.stats.t.ppf(0.975, df)`). *Coverage* is the fraction of simulated histories whose interval contains the true mean; a 95% interval should cover 0.95. When papers differ, pooled Wilson pretends the 5p objections are independent and covers the true mean only 0.884–0.905 of the time instead of 0.95, so once you have several papers, use the paper as the unit ([Chapter 63.4](63_evaluating_research_claims.md#paired-bootstrap-preserve-the-unit-preserve-the-estimand) makes the same point as "preserve the unit"). For a reader whose true mean is 0.6, the paper-level lower bound clears 0.4 in 0.267 of histories at five papers, 0.567 at ten and 0.907 at twenty (τ = 0.15); with τ = 0 the figures are 0.346, 0.710 and 0.969. At two papers the t-interval has one degree of freedom, its median width (clipped to [0, 1]) is 1.000, and two papers say almost nothing.

The table's answer: **at about twenty papers (a hundred coded objections), the paper-level interval reliably says which side of 0.4 you are on**: for a reader whose true mean is 0.6, its lower bound clears 0.4 in 0.907–0.969 of simulated histories. At ten papers it does so in 0.567–0.710, roughly a coin flip weighted towards yes; at two papers, in 0.160–0.194. "Reliably" here means about nine histories in ten, my choice of bar; with τ larger than 0.15 you need more papers.

**Why a threshold without an external criterion is a practice gate, not a credential.** A credential is a claim other people can rely on, something like "readers above this bar write reviews that catch the flaws that matter". To support that claim, the threshold has to be checked against something it did not produce. A validated calibration of the 0.6 cutoff would need three things this experiment does not have:

1. *Many papers:* enough for the interval on your mean recall to separate the cutoffs, about twenty by Table 3, not two.
2. *Blind coding by a second person:* someone who has not seen your prediction codes the same objections from the two documents and your written rule. You report on how many of the objections the two codings agree and, once you have many papers, a chance-corrected agreement such as Cohen's kappa ([Chapter 59.9](59_evaluating_systems.md#599-human-evaluation-annotation-is-an-experiment)). A fresh LLM session is a useful practice coder; for a calibration claim, at least one coder should be a person, because the claim is about what human experts consider the same concern (my estimate).
3. *An external criterion:* a signal about the paper that neither you nor your coder produced. Candidates are the meta-review (on an OpenReview forum, the area chair's summary of which concerns decided the paper) and flaws established later (a published critique you had not read, an erratum, a failed reproduction, a retraction). Calibration means showing that your recall predicts that criterion, for example that your reviews above 0.6 catch the meta-review's decisive concern more often than your reviews below it.

Without the third item, even a hundred papers would show only that you agree with the critiques you happened to code against, and a single critique can itself be wrong or incomplete (senior question 1 in the 🗣 Speak block). Passing your gate therefore means "I met the bar I set, on my own measurement". That is what a practice gate is for: it stops you drifting, and it stops you deciding by mood. It does not mean "my reviews are good", and it does not belong on a CV or in an application.

**What would change your mind.** These are about the measurement, and you decide each before you code.

- *The coding, not the reading.* If a second coder, given only the two documents and your written rule, differs from your coding by two or more of the five objections, what you learned about is the coding rule, not your reading. Rewrite the rule, have both coders recode blind, and report both numbers before interpreting either.
- *The answer key.* If, after rereading the paper, you judge one of the critique's objections to be wrong, your recall was scored against a flawed key. Keep the objection, record your reason in a comment in `objections.yaml`, and report recall with and without it (score a copy of the file with that entry removed).
- *The interval.* If your Wilson interval contains both cutoffs (Table 1: it does for every count from one to four out of five), the data have not decided the gate. The gate's decision is then a practice choice you made in advance, and the log should say so in those words.

The reference result is weak by construction (n = 5, one coder applying two rules, a contaminated reviewer); its interval [0.231, 0.882] supports almost no conclusion about reviewing skill. It demonstrates the procedure.

**With a low number.** Strict recall below your lower cutoff on one paper is weak evidence about you (2/5 has an upper bound of 0.769) and useful evidence about where to look. Classify each miss with the analysis questions above. If the misses are missing controls or unmeasured variance, run the rubric's design-validity pass ([`rubric.md`](../code/research/rubric.md) §2, "could this experiment have told you that you were wrong?", with [Chapter 47.4](47_how_research_works.md#474-design-the-comparison-before-writing-the-launch-command)'s comparison design) over the paper you just reviewed: for each claim in your claims table, write the comparison that could have refuted it, then set that list beside the critique's. If the misses are tests nobody had run (like the reference's frozen-attention diagnostic), practise inventing them: for each claim, write one new experiment that would separate the authors' explanation from the critic's. Then review the next paper blind and add a row. A low number is a reason to do more practice reviews, not fewer; stopping leaves you with one noisy point.

**From practice gate to calibration: a year-long log.** Keep one running file, `work/phd/calibration_log.csv`, with one row per practice review: date; paper; critique or forum; blind (yes/no); objections n; your strict yes; your lenient credit; the second coder's strict yes; the gate you had set; and two external-signal columns you fill in later, the meta-review's decisive concerns your review caught (k of m) and any later-established flaw (caught / missed / none known yet), with the date you checked. Each month, plot per-paper strict recall against paper number, with the running mean and its paper-level interval as a band ([graphing primer](00_primer_graphing.md)): the trend says whether practice is moving the number, and the band says when the trend can be read. By Table 3, the band around a true mean of 0.6 clears 0.4 in about nine histories in ten only at twenty papers; at two practice reviews a month that is ten months, which is why this is a year's project (my estimate of a sustainable pace). Only then is the calibration question worth asking: across your papers, does your recall predict the external signal? Twenty points are enough to see a strong relation and too few to establish a weak one (my estimate). At the end of the year you can write a sentence other people can check: "Over p blind reviews, strict recall against the official reviewers' major weaknesses was m [lo, hi] (paper-level 95% interval), coded by two people who agreed on a of b objections; my reviews caught the meta-review's decisive concern in c of d papers." That is a calibration statement. The gate was the scaffolding that got you there.

### 🛠 Build: the artefact

Your artefacts live in `work/phd/`; `review_form.py` refuses to write under `runs/research/reference/`:

- `review.yaml` and `review.md`: your blind review of the Do paper, in the NeurIPS 2026 form, with claims table, checklist pass and rubric scores.
- `objections.yaml`: the coded critique, with two coders or two pre-declared rules.
- `conference_calendar.md`: the template from [`conference_calendar.md`](../code/research/phd/templates/conference_calendar.md) with **every date re-read on the venue's page by you**, the "Verified on" column set to the day you checked, and your plan table filled. Append `Verification: YYYY-MM-DD — ...` with at least ten words describing the sources you checked and any unresolved dates. Verification on the same day as the author is valid; the checker tests completion, not whether you actually read the pages.
- One line per artefact in `work/chapters/README.md`.

**Done when** (fails on a fresh clone, passes only after your work):

```bash
.venv/bin/python code/research/phd/review_form.py work/phd/review.yaml --check \
  && .venv/bin/python code/research/phd/review_form.py recall work/phd/objections.yaml \
  && .venv/bin/python code/research/phd/calendar_check.py \
  && echo DONE
```

`--check` fails until every field is filled with locators, quotes and valid scores, `review.md` is rendered from the current YAML, and no long passage is copied from the reference review; `recall` refuses a byte copy of the author's `objections.yaml`; the last test fails until your own verification dates replace the author's (if you verify on 2026-10-06 itself, write `6 Oct 2026`).

## P3.8 Reproducibility and the field's replication record

> **Mental model**
>
> ```text
> same code + same data → repeatable?        (rerun)
> new code  + same data → reproducible?      (reimplement from the paper)
> new code  + new data  → does the claim hold? (replicate / generalize)
> each step loses information the paper did not write down
> ```
>
> **Model:** The field's replication record is mixed and measurable; most failures are missing information and uncontrolled variance, not fraud.
> **Misconception replaced:** "Released code means the result is reproduced." Released code makes a rerun possible; it does not check the claim.
> **Do now:** For your last result, write which of the three rows above anyone else could currently do.

**What actually happens, step by step.** A reproducer finds what the paper did not write down (hyperparameters, preprocessing, seeds, selection rules), fills gaps, compares numbers, and decides whether a gap is noise, a missing detail or a wrong claim. [Chapter 49.1](49_reproducing_papers.md#491-why-reproduction-teaches-research) teaches the practice and [Chapter 64.5](64_ai_research_as_science.md#645-reproducibility-and-the-replication-problem-in-ml) the epistemics. What a PhD student needs on top is the record: what the surveys found.

| Study **[from docs]** | What was measured | Finding (quoted) |
|---|---|---|
| Gundersen & Kjensmo, AAAI 2018 ([AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/11503)) | documentation of 400 IJCAI/AAAI papers | "Between 20% and 30% of the variables for each factor are documented." "None of the papers document all of the variables." |
| Raff, NeurIPS 2019 ([arXiv 1909.06674](https://arxiv.org/abs/1909.06674)) | one person reimplementing 255 papers without the authors' code | "162 (63.5%) were successfully replicated and 93 were not" (body of the paper; reproducible meant "the majority (75%+) of the claims") |
| Pineau et al., JMLR 2021 ([JMLR](https://jmlr.org/papers/v22/20-303.html)) | the NeurIPS 2019 reproducibility programme: code policy, challenge, checklist | code submission rose "from less than 50% a year ago, to nearly 75%"; "a total of 173 papers were claimed for reproduction" |
| Henderson et al., AAAI 2018 ([arXiv 1709.06560](https://arxiv.org/abs/1709.06560)) | deep RL baselines across seeds and implementations | "Without significance metrics and tighter standardization of experimental reporting, it is difficult to determine whether improvements over the prior state-of-the-art are meaningful." |
| Melis, Dyer & Blunsom, ICLR 2018 ([arXiv 1707.05589](https://arxiv.org/abs/1707.05589)) | language-model architectures under equal tuning | "standard LSTM architectures, when properly regularised, outperform more recent models" |
| Lucic et al., NeurIPS 2018 ([arXiv 1711.10337](https://arxiv.org/abs/1711.10337)) | GAN variants under equal tuning | "most models can reach similar scores with enough hyperparameter optimization and random restarts" |
| Bouthillier et al., MLSys 2021 ([arXiv 2103.03098](https://arxiv.org/abs/2103.03098)) | variance in benchmark comparisons | "variance due to data sampling, parameter initialization and hyperparameter choice impact markedly the results" |
| Kapoor & Narayanan, Patterns 2023 ([arXiv 2207.07048](https://arxiv.org/abs/2207.07048)) | data leakage in ML-based science | "17 fields where errors have been found, collectively affecting 329 papers" |

Two patterns (my reading): *tuning asymmetry*, a new method tuned harder than its baselines (Melis, Lucic; the cure is Chapter 47.4's matched tuning budget), and *unreported variance*, one seed, one split, one run (Henderson, Bouthillier; the cure is Chapter 47.6's paired seeds and [Chapter 63.4](63_evaluating_research_claims.md#634-statistical-tests-for-research-comparisons)'s statistics). Raff's 63.5% is one reimplementer's success on a self-selected set, not "the reproducibility rate of ML".

**The institutional response.** The NeurIPS checklist (P3.5) and code policy came out of the 2019 programme. **[from docs]** The ML Reproducibility Challenge (MLRC), "an annual event promoting research into reproducibility of Machine Learning literature" ([reproml.org](https://reproml.org/)), began at ICLR 2018, moved its reports to TMLR in 2023, and for 2026 accepted reproducibility papers "will be presented in person at NeurIPS 2026 in Sydney" after TMLR acceptance and "a light compatibility review" ([NeurIPS blog, 4 May 2026](https://blog.neurips.cc/2026/05/04/mlrc-2026-reproducibility-as-an-official-track-at-neurips/)); the same post says "Reproducibility is not a binary outcome". For you this is a concrete route: a Chapter 49 reproduction written to TMLR's standard can go to TMLR with a Reproducibility certification and to MLRC (Part 4 plans it). **[from docs]** The NeurIPS code policy: "If any of the main contributions of your paper depends on an experimental result, you are strongly encouraged to submit code" ([code submission policy](https://neurips.cc/public/guides/CodeSubmissionPolicy)), but "Papers cannot be rejected simply for not including code, unless this is central to the contribution" ([checklist](https://neurips.cc/public/PaperChecklist)).

## P3.9 Compute and its politics

> **Mental model**
>
> ```text
> question  →  FLOPs needed (6ND)  →  hardware rate actually achieved  →  hours  →  dollars
>   frontier pre-training: 1e24–1e26 FLOPs   ←→   this program: Spark 98 TFLOPS, H100 802 TFLOPS (GEMM)
>   so choose questions whose decisive experiment fits in 1e17–1e19 FLOPs
> ```
>
> **Model:** Compute decides which questions an individual can answer; the craft is choosing questions whose decisive experiment is small.
> **Misconception replaced:** "Without a cluster there is no research to do." Most of the replication record in P3.8 was produced on modest hardware.
> **Do now:** Compute the FLOPs of your Chapter 52 project's decisive experiment with $C\approx6ND$ (Chapter 22.5).

**What actually happens, step by step.** Estimate an experiment's FLOPs, convert to hours with a measured (not vendor) rate and to money, then shrink the question or find compute. The politics: who has the compute decides who can ask which questions.

**The divide, from the record.** **[from docs]** AI Index 2025: "Nearly 90% of notable AI models in 2024 came from industry, up from 60% in 2023, while academia remains the top source of highly cited research" ([AI Index 2025](https://hai.stanford.edu/ai-index/2025-ai-index-report)); AI Index 2026: "Industry produced over 90% of notable frontier models in 2025" ([2026](https://hai.stanford.edu/ai-index/2026-ai-index-report)). Epoch AI: "Training compute for frontier language models has been growing at 5× per year since 2020" ([trends](https://epoch.ai/trends)). Besiroglu et al.: "a compute divide has coincided with a reduced representation of academic-only research teams in compute intensive research topics, especially foundation models" ([arXiv 2401.02452](https://arxiv.org/abs/2401.02452)); Ahmed and Wahed find firms and elite universities "crowded out" mid- and lower-tier universities ([arXiv 2010.15581](https://arxiv.org/abs/2010.15581)). The US NAIRR pilot "aims to connect U.S. researchers and educators to computational, data, and training resources" ([NAIRR](https://nairrpilot.org/); [NSF](https://www.nsf.gov/focus-areas/ai/nairr)), and fellowships now attach compute directly (P3.13).

**Where this program sits, in its own measured numbers** (AUTHORING's canonical table; Chapters 28, 34, 36, 54). Spark: bf16 GEMM **98 TFLOPS** (8192³), **246/262 GB/s** copy/read, the 10M lab GPT at **63.5K tokens/s**. H100: GEMM **802 TFLOPS** (4096³), **2767 GB/s** copy, WMT14 base at **0.143 s/step**, which Chapter 54 converts to 66.2 TFLOPS achieved (8.9% of GEMM). A rented 4×L40S node: data-parallel weak-scaling efficiency **0.85 at 2 GPUs and 0.33 at 4** for a 9.5M-parameter GPT (Chapter 36.8), because with no NVLink and P2P disabled the gradient exchange was host-staged. Prices on 2026-10-06: H100 SXM5 $5.15/h, the 4×L40S node $4.22/h (Chapters 34.5, 36.8). **[run here]**, arithmetic from those numbers (saved as `compute.txt` (local/historical artifact omitted)):

```bash
.venv/bin/python - <<'EOF'
spark_gemm, h100_gemm, h100_wmt, h100_price, spark_10m_tok, day = 98e12, 802e12, 66.2e12, 5.15, 63.5e3, 86400
C7b = 6 * 7e9 * 140e9   # illustrative 7B model on 140B tokens (Chapter 53.5)
print(f"7B x 140B tokens, 6ND             : {C7b:.3e} FLOPs")
print(f"  Spark at GEMM ceiling            : {C7b/spark_gemm/day:,.0f} days")
print(f"  one H100 at GEMM ceiling         : {C7b/h100_gemm/day:,.1f} days, ${C7b/h100_gemm/3600*h100_price:,.0f}")
print(f"  one H100 at WMT14-measured rate  : {C7b/h100_wmt/day:,.0f} days, ${C7b/h100_wmt/3600*h100_price:,.0f}")
budget = 50 / h100_price
print(f"$50 of H100 time                  : {budget:.1f} h = {budget*3600*h100_gemm:.2e} FLOPs at ceiling, {budget*3600*h100_wmt:.2e} at WMT14 rate")
print(f"Spark, one 24 h day at ceiling    : {spark_gemm*day:.2e} FLOPs")
print(f"10M lab GPT, 1.5B tokens on Spark : {1.5e9/spark_10m_tok/3600:.1f} h at 63.5K tok/s")
print(f"EU AI Act presumption 1e25 FLOPs  : {1e25/spark_gemm/day/365:,.0f} Spark-years at ceiling; {1e25/h100_gemm/day/365:,.0f} H100-years at ceiling")
EOF
```

```text
7B x 140B tokens, 6ND             : 5.880e+21 FLOPs
  Spark at GEMM ceiling            : 694 days
  one H100 at GEMM ceiling         : 84.9 days, $10,488
  one H100 at WMT14-measured rate  : 1,028 days, $127,064
$50 of H100 time                  : 9.7 h = 2.80e+19 FLOPs at ceiling, 2.31e+18 at WMT14 rate
Spark, one 24 h day at ceiling    : 8.47e+18 FLOPs
10M lab GPT, 1.5B tokens on Spark : 6.6 h at 63.5K tok/s
EU AI Act presumption 1e25 FLOPs  : 3,236 Spark-years at ceiling; 395 H100-years at ceiling
```

The GEMM ceiling is a best case no training job reaches; the WMT14 rate is one unoptimized job (Chapter 54.6), so a tuned run lies between the two rows. The EU AI Act threshold of Chapter 55.7, 10²⁵ FLOPs, is centuries of this hardware. Pre-training a 7B model is out of reach (about 85 to 1,000 H100-days); a Spark day is about 10¹⁹ FLOPs at the ceiling and $50 of H100 buys 10¹⁸–10¹⁹. That is enough for scaling studies (Chapter 49), evaluation (58–63), interpretability on small open models (20), fine-tuning and LoRA (17, 24), systems measurement (32) and small reproductions; not for "train a bigger model". The 4×L40S result adds: measure scaling efficiency before renting more GPUs.

**What compute-poor labs do (my estimate).** They pick questions whose decisive experiment is small and whose conclusion transfers, and they get compute through collaborations, internships (P3.13), credits and national resources. Report your compute even when it is a laptop (NeurIPS checklist item 8; ACL C1): readers need to know whether a result required a cluster.

## P3.10 Benchmarks, evals and leaderboards as scientific instruments

> **Mental model**
>
> ```text
> construct (what you care about) → instrument (benchmark items + scorer + protocol) → reading (score ± error)
>   validity: does the reading track the construct?   reliability: does it repeat?   contamination: was it seen?
> ```
>
> **Model:** A benchmark is a measuring instrument; a leaderboard is a sequence of readings taken under protocols you have not seen.
> **Misconception replaced:** "A higher number on a famous benchmark is progress." It is a reading; whether it is progress depends on validity, variance and contamination.
> **Do now:** For one benchmark you have used, write its construct in one sentence and one way the score could rise without the construct improving.

**What actually happens, step by step.** Numbers on an adopted test set climb until the climb stops measuring the ability: leakage, protocol overfitting or saturation. **[from docs]** Raji et al. argue that "State-of-the-art performance on these benchmarks is widely understood as indicative of progress towards these long-term goals" and set out to "reveal the construct validity issues in their framing" ([arXiv 2111.15366](https://arxiv.org/abs/2111.15366)); Kiela et al. observe that "contemporary models quickly achieve outstanding performance on benchmark tasks but nonetheless fail on simple challenge examples" ([arXiv 2104.14337](https://arxiv.org/abs/2104.14337)). The conferences have institutionalized evaluation as research: **[from docs]** NeurIPS 2026 renamed its Datasets & Benchmarks track to Evaluations & Datasets, "evaluation becomes an object of scientific study in its own right" ([call](https://neurips.cc/Conferences/2026/CallForEvaluationsDatasets)), with datasets required to carry machine-readable Croissant metadata and be accessible to reviewers.

This program teaches the instrument view in depth: [Chapter 64.2](64_ai_research_as_science.md#642-measurement-an-evaluation-is-an-instrument) (measurement theory), [Chapter 58.1](58_building_evals_from_scratch.md#581-what-an-evaluation-is) (building one), [Chapter 59](59_evaluating_systems.md) (judges, agents), [Chapters 60–62](60_testing_ml_code.md) (tests and infrastructure), [Chapter 63.7](63_evaluating_research_claims.md#637-leaderboard-forensics-investigate-the-ranking-process) (leaderboard forensics). Evaluation is one of the few areas where modest compute can change how frontier labs measure models (my estimate): inference-only experiments, a contribution of design and statistics. Chapter 52's project L is thesis-scale.

## P3.11 Open-source and artifact norms

> **Mental model**
>
> ```text
> paper ─┬─ code (training + eval + dependencies + README with results table + commands)
>        ├─ weights / data (with a card: intended use, limits, licence, provenance)
>        └─ licence and release decision (open / staged / write-up only / none)
> ```
>
> **Model:** In AI the artifact is part of the claim; a paper whose code cannot be run asks to be trusted instead of checked.
> **Misconception replaced:** "Open-sourcing is a courtesy after publication." Venues ask for it at submission, and reviewers use it.
> **Do now:** Score your Chapter 50 repository against the five-item list below.

**What actually happens, step by step.** Anonymized code at submission; public repository, weights and data with cards and a licence at camera-ready; issues answered afterwards. **[from docs]** The Papers with Code release guidelines, which NeurIPS adopted as official guidance in 2021, list five items: "Specification of dependencies", "Training code", "Evaluation code", "Pre-trained models", "README file including table of results accompanied by precise commands" ([releasing-research-code](https://github.com/paperswithcode/releasing-research-code)). The NeurIPS 2026 handbook encourages code in the supplement and requires that work be "accompanied by the information sufficient for the reproduction of results described" ([handbook](https://neurips.cc/Conferences/2026/MainTrackHandbook)). Systems venues go further with artifact evaluation: badges for artifacts that are available, functional, reusable, and results reproduced. **[from docs, secondary]** I could not fetch the ACM badging policy (HTTP 403); a conference call that reproduces its wording defines "Results Reproduced" as "the main results of the paper have been successfully obtained by a person or team other than the author" ([CGO 2025 artifact evaluation](https://2025.cgo.org/track/cgo-2025-artifact-evaluation)); the ACM page itself and its definitions of repeatability, reproducibility and replicability are **(unverified)** here.

The rest is in this program already: repository standard and licences ([Chapter 50.2](50_producing_public_work.md#502-the-repository-standard-make-the-evidence-executable)), model cards and datasheets ([Chapter 55.6](55_safety_alignment_and_responsible_research.md#556-documentation-model-cards-datasheets-system-cards), [`model_card_template.md`](../code/research/model_card_template.md)), dual-use release decisions ([Chapter 55.8](55_safety_alignment_and_responsible_research.md#558-dual-use-and-publication-norms)) and open-source contribution ([Chapter 51](51_contributing_to_open_source.md)). One PhD-specific norm (my estimate): release, tagged, the code that produced the paper's numbers, even if you later refactor (Chapter 50.6b).

## P3.12 Negative results and the file drawer

> **Mental model**
>
> ```text
> 100 studies of an ineffective idea → 5 pass p < 0.05 by chance → those 5 are written up
>                                    → 95 stay in the file drawer → the literature says "it works"
> ```
>
> **Model:** What does not get published distorts what does; a field that cannot publish negative results overestimates its methods.
> **Misconception replaced:** "A negative result is a failed project." A well-designed negative result removes a wrong belief at the cost of one paper.
> **Do now:** Find the negative result in your own log (Chapter 47.7 had one) and write the one-sentence claim it supports.

**What actually happens, step by step.** A well-powered failure is evidence, but incentives that score novelty push it into a drawer. Rosenthal named this: **[from docs]** "The file drawer problem and tolerance for null results", *Psychological Bulletin* 86(3), 638–641, 1979 (citation via [Crossref](https://api.crossref.org/works/10.1037/0033-2909.86.3.638); abstract not retrievable). In ML it is the method that did not beat the baseline, or the trend that vanished under matched tuning (Melis, Lucic in P3.8).

Three channels now exist. **[from docs]** NeurIPS 2026 made "Negative Results" a declared contribution type, read with its own criteria (P3.2). TMLR judges claims and evidence, not novelty (P3.4). And the "I Can't Believe It's Not Better" initiative aims to "re-value unexpected negative results, question well-established default practices", including "negative results/failed attempts", through workshops, a seminar series and a repository ([ICBINB](https://icbinb.cc/)). See also [Chapter 47.7](47_how_research_works.md#477-negative-results-stop-the-claim-before-it-consumes-the-project) and [Chapter 64.7](64_ai_research_as_science.md#647-negative-results-failure-and-honesty). Reviewing one (my estimate), ask the power question of Chapter 58.6: could the experiment have found the effect if it existed?

## P3.13 Industry labs and academia: roles, residencies, fellowships, internships

> **Mental model**
>
> ```text
> academia: advisor + students + grants + papers; publishes by default; compute scarce
> industry lab: team + product/roadmap + clusters; publishes by decision; compute abundant
> bridges: internships (PhD students → labs), fellowships (labs → PhD students), residencies and fellows programs (non-PhDs → labs)
> ```
>
> **Model:** The two sectors trade people, money, compute and problems continuously; a modern AI PhD is usually spent in both.
> **Misconception replaced:** "Industry research is product work; academic research is pure science." Both publish at the same venues; they differ in what they may release and who chooses the problem.
> **Do now:** Write which bridge you are eligible for today, using the table below.

**What actually happens, step by step.** PhD students intern at company labs and win company fellowships; people without a PhD enter through fellows programmes, research engineer roles or open-source work ([Chapter 53.2](53_path_to_a_research_lab.md#532-on-ramps-without-a-phd-inspect-the-mechanism)).

**Where PhDs go** (Part 1 §P1.7 has the SED and Taulbee faculty data). **[from docs]** CRA Taulbee 2025: a record 1,351 CS doctorates; "Industry remained the top destination for new PhDs… industry's share grew from 60.4% † in 2020 to 61.4% † in 2025" ([Taulbee 2025](https://datavisualization.cra.org/TaulbeeReports/2025/doctoral.html)). AI Index 2024: new AI PhDs split evenly in 2011 (industry 40.9%, academia 41.6%), but by 2022 "70.7%" went to industry and "20.0%" to academia ([2024](https://hai.stanford.edu/ai-index/2024-ai-index-report/education)); AI Index 2026 puts industry at 62.75% in 2024 ([2026](https://hai.stanford.edu/ai-index/2026-ai-index-report/education)). Different populations and definitions: read them as "most AI PhDs go to industry", not as one rate.

**Roles.** Labs separate the person who chooses and frames research questions from the person who makes research run, with overlap. **[from docs]** Google DeepMind: research scientists "normally hold a PhD, may plan and execute both large- and small-scale research projects"; research engineers "are software engineers with a deep understanding of machine learning and deep learning" ([careers](https://deepmind.google/careers/)). Chapter 53.1 maps the evidence each role asks for.

**Publication norms differ** (my estimate): academia publishes by default, industry by decision (confidentiality, product timing, safety review; Chapter 55.6–55.8). Interns should agree what can be published beforehand.

**Bridges you can check today** **[from docs]** for people without a PhD, fetched 2026-10-06 (re-read before acting). Company PhD fellowships are in Part 1 §P1.5's table: [Google](https://research.google/programs-and-events/phd-fellowship/) ("US $85K per year", 2026 cycle closed), [NVIDIA](https://research.nvidia.com/graduate-fellowships) ("up to $60,000 per award", after year 1, internship required, deadline October 30, 2026), also [MSR](https://www.microsoft.com/en-us/research/academic-program/2026-microsoft-research-fellowship/) and [Apple](https://machinelearning.apple.com/updates/apple-scholars-aiml-2026).

| Programme | Who | PhD required? | Terms and status as stated |
|---|---|---|---|
| [Anthropic Fellows](https://alignment.anthropic.com/2025/anthropic-fellows-program-2026/) | safety researchers | No: "You don't need a PhD, prior ML experience, or published papers." | 4 months; compute funding "(~15k USD/month)"; "apply by October 18 to be considered for our January cohort" (no year on the page); the [job post](https://job-boards.greenhouse.io/anthropic/jobs/5183044008) lists a weekly stipend and US/UK/Canada work authorization |
| [MATS](https://www.matsprogram.org/) | safety researchers | none stated | 12 weeks, "$1250 stipend per week", "$2k per week of compute"; "Winter 2027 applications are closed"; program begins January 19, 2027 ([apply](https://www.matsprogram.org/apply)) |
| [Cohere Labs Scholars](https://cohere.com/research/scholars-program) | early researchers | none stated; publications not required ("limited experience or no experience with published papers") | "full-time, paid position"; closed, "expected to open in Fall 2026" |
| [Google DeepMind Student Researcher](https://deepmind.google/student-researcher-program/) | students | enrollment: "Bachelor's, Master's, or PhD program" | 12–24 weeks, five days a week, paid |

The OpenAI Residency page returned HTTP 403 to every fetch on 2026-10-06, so its current terms are **(unverified)** here; Chapter 53.2 records what its page said when fetched earlier. Meta's career pages could not be fetched either **(unverified)**.

**Internships during a PhD.** **[from docs]** Current postings require PhD enrollment: Google's Research Intern and Student Researcher (PhD) roles for 2027 require "Currently enrolled in a PhD degree in Computer Science… or a related technical field", a "full-time, 12-14 week paid internship" ([Google research intern](https://www.google.com/about/careers/applications/jobs/results/104496653687235270-research-intern-phd-summer-2027)); Microsoft Research interns must be "Currently enrolled in a Doctorate Degree program", for a 12-week internship with two reference letters ([MSR posting](https://apply.careers.microsoft.com/careers/job/1970393557022480)); NVIDIA's 2027 PhD research interns are "Pursuing a Ph.D. program" and are asked for a "Strong publication record at top ML venues such as NeurIPS, CVPR, ICLR, ICML" ([NVIDIA posting](https://nvidia.wd5.myworkdayjobs.com/NVIDIAExternalCareerSite/job/US-CA-Santa-Clara/Research-Intern--Fundamental-Generative-AI---2027_JR2025406)). That last line is the publish-or-perish mechanism in one sentence: papers at the P3.2 venues are the currency for internships, internships produce more papers and the letters for jobs.

**The AI PhD timeline and publish-or-perish (my estimate, from the cycle above).** Year 1: requirements (Part 1), a first project, a workshop paper. Year 2: a first main-conference submission, often rejected and resubmitted. Years 2–4: one or two first-author papers and an internship a year, reviewing. Final year: job market and a thesis assembled from the papers (Part 1 §P1.4). The pressure shows in the data (three-quarters rejected per round, internships asking for top-venue papers); the counterweights are a thesis-level question (Part 2), journals and negative-result channels (P3.4, P3.12), and judging work by the rubric rather than the count.

## P3.14 Do I need a PhD for a top lab?

> **Mental model**
>
> ```text
> posting says "PhD required"           → you need it or an explicitly allowed equivalent
> posting says "PhD or equivalent"      → evidence of independent research can substitute
> posting states no degree / "Bachelor's or equivalent" → evidence decides
> ```
>
> **Model:** Read the qualification line of the actual posting, not the biographies of people who got the job.
> **Misconception replaced:** "Top labs only hire PhDs." Some roles require one; many state they do not; most accept an equivalent.
> **Do now:** Open three current postings for the role you want and copy their degree lines into your log.

**What actually happens, step by step.** You find the postings for the role, read required versus preferred qualifications, and separate degree requirements from evidence requirements. These are the degree lines from live pages on 2026-10-06 **[from docs]**:

| Lab | Role | Degree line (quoted) |
|---|---|---|
| Anthropic ([careers](https://www.anthropic.com/careers)) | all technical staff | "About half our technical staff had no prior ML experience; about half have PhDs, but plenty of brilliant colleagues never went to college." |
| Anthropic | Research Scientist / Research Engineer, Interpretability ([RS](https://job-boards.greenhouse.io/anthropic/jobs/4980427008), [RE](https://job-boards.greenhouse.io/anthropic/jobs/4980430008)) | "Minimum education: Bachelor's degree or an equivalent combination of education, training, and/or experience" |
| Anthropic | Research Engineer/Scientist, Pre-training ([posting](https://job-boards.greenhouse.io/anthropic/jobs/4616971008)) | "Advanced degree (MS or PhD) in Computer Science, Machine Learning, or a related field" |
| OpenAI | Research Scientist ([posting](https://jobs.ashbyhq.com/openai/5f0c6579-0bfb-4a06-8a43-1dd371499e10)) | no degree line; asks for "a track record of coming up with new ideas or improving upon existing ideas in machine learning, demonstrated by accomplishments such as first author publications or projects" |
| OpenAI | Research Engineer ([posting](https://jobs.ashbyhq.com/openai/240d459b-696d-43eb-8497-fab3e56ecd9b)) | no degree line; "strong programming skills", "experience working in large distributed systems" |
| Google DeepMind | Research Scientist, Gemini Vision ([posting](https://www.google.com/about/careers/applications/jobs/results/123047855462982342-research-scientist-gemini-vision-deepmind)) | "PhD degree in Computer Science, a related field, or equivalent practical experience." |
| Google DeepMind | Research Engineer, Gemini Omni ([posting](https://www.google.com/about/careers/applications/jobs/results/75480114480980678-research-engineer-gemini-omni-deepmind)) | "Master's degree in computer science, mathematics, applied statistics, machine learning or equivalent practical experience." |
| Microsoft | Principal Researcher ([posting](https://apply.careers.microsoft.com/careers/job/1970393556991764)) | "Doctorate in relevant field AND 6+ years related research experience. OR Master's Degree… AND 7+ years… OR Bachelor's Degree… AND 9+ years… OR equivalent experience." |

The fetch also scanned OpenAI's whole board: 8 of 32 research-titled postings mention a degree, each with an alternative such as "a PhD or equivalent experience" (a count made while fetching, not re-audited: **(unverified)**). Meta's postings could not be fetched **(unverified)**.

**The honest answer (my estimate, from these lines and Chapter 53).** No: for most research roles whose postings I could read, a PhD is not a formal requirement; Anthropic and OpenAI state none for most, and Google DeepMind and Microsoft add "or equivalent practical experience" where a PhD is listed. Two qualifications: "equivalent" means equivalent *evidence* (OpenAI asks for "first author publications or projects", so a self-taught applicant must show the same in public; Chapters 50–53, Part 4), and some roles require an advanced degree (Anthropic's pre-training line) while DeepMind's research scientists "normally" hold a PhD; research engineering is the wider door. The paid bridges in P3.13 (Anthropic Fellows, MATS, Cohere Labs Scholars) exist to produce the missing evidence. [Chapter 53.2](53_path_to_a_research_lab.md#532-on-ramps-without-a-phd-inspect-the-mechanism) is the operational version; Part 4 is the plan.

A PhD is the better route anyway (my estimate) when you want years of supervised research, need the academic market, target a role that requires it, or your evidence would otherwise stay at "reproduction" (Chapter 53.1); Part 4's month-18 decision makes the choice with data.

### 🗣 Speak: explain it out loud

**2-minute explanation (claim → why → evidence → caveat).** Fill and record:

- *Claim:* "A careful first review of [paper] anticipated __ of the __ objections in its published critique (strict rule __, lenient rule __). Against the practice gate I set before coding (__), that result says: next, I __."
- *Why it matters:* reviewing is the field's quality filter, and its main failure is missing design-level objections, not missing typos.
- *Evidence:* name the objections you caught and the one you missed, with locators in both documents.
- *Caveat:* n is small (state the Wilson interval), coding is a judgment (state the coder range), whether your review was blind, and that the gate is a threshold you chose, not a validated measure of reviewing skill.

**Whiteboard task.** From memory, draw the conference pipeline from abstract registration to camera-ready, mark where the rebuttal sits, and write next to each stage who sees what at ICLR versus CVPR. Then draw the three instruments of P3.5 (form, checklist, rubric) and connect each rubric dimension to one form field.

**150-word abstract about a measured result (study, then write yours).**

> We tested whether a structured first review anticipates the objections later raised in a published critique of the same paper. A practice review of Jain and Wallace (2019), written in the NeurIPS 2026 form with a claims table, checklist pass and rubric scores, was compared with the five objections we coded from Wiegreffe and Pinter (2019): a definitional argument and four proposed tests. Under a lenient rule giving half credit to adjacent concerns, recall was 0.70; under a strict rule, 0.60, with three of five objections fully anticipated (Wilson 95% interval 0.23–0.88). The review raised the uniform-attention baseline, seed-variance calibration and a model-consistent adversary, and missed the frozen-attention diagnostic. The reviewer had read a summary of the critique before writing, so these values are an upper bound and do not measure blind reviewing skill. With five objections and one coder, the result demonstrates the procedure rather than estimating accuracy.

**Research-discussion questions (a senior researcher would ask).**

1. "Why should recall against one critique measure review quality at all?" *It measures one thing: overlap with what experts later found important. A critique can itself be wrong or incomplete, so recall is a lower bound on usefulness and says nothing about objections the critique missed. Two or more critiques per paper, or full public review forums, make it better.*
2. "Your interval runs from 0.23 to 0.88. What would you need to say anything?" *More objections per paper and more papers. Pooling ten blind reviews with five objections each gives n = 50, which narrows a Wilson interval near 0.6 to roughly ±0.13: **[run here]** `wilson(30, 50)` in `review_form.py` returns `[0.462, 0.724]`. That best case assumes every paper is equally hard; if papers differ, the paper-level interval is wider (a median width of 0.358 at ten papers in my simulation with between-paper SD 0.15, an assumed value). And a second human coder.*
3. "You passed your 0.6 bar on two papers. Does that make you a calibrated reviewer?" *No. I set 0.6 before coding as a practice gate: it decides what I practise next. Nobody has validated it against anything, and two papers pooled (6/10) give a Wilson interval of [0.313, 0.832], which still contains my lower cutoff of 0.4. Calibration would need about twenty papers, a blind second coder, and an external criterion such as whether my reviews catch the meta-review's decisive concern. I am keeping that log; ask me again in a year.*

### 📓 Act: the researcher's log

Use [`research_log_template.md`](../code/research/research_log_template.md) in `work/phd/log.md`:

```text
Date:
Question: how many of a published critique's objections does my blind review anticipate?
Prediction (from 🧠, written before choosing the paper): recall = ___ ; expected Wilson 95% [___, ___] ; most likely miss: ___
Practice gate (set before choosing the paper; exploratory, not validated): move on if >= ___ on two papers ; design-validity pass first if < ___
Setup: paper ___ ; critique/forum ___ ; coding unit ___ ; coders/rules ___ ; blind? ___
Result: strict ___/___ ; lenient ___ ; Wilson 95% [___, ___] ; coder range ___
Surprise:
Prediction score: hit / near (right direction, wrong size) / miss
Gate result: passed / not passed / not decided by the data (interval contains both cutoffs)
Decision (a practice choice, not a credential): another practice review / design-validity pass first / recode first / start volunteering
Calibration log: row appended to work/phd/calibration_log.csv (papers so far: ___ ; external signal due: ___)
Next: calendar verified; first venue chosen: ___ ; fallback: ___
```

Open questions this part leaves, each with where it continues: Does your recall predict anything outside your own coding, such as the meta-review's decisive concern (only the year-long calibration log in P3.7 can answer; [Chapter 59.9](59_evaluating_systems.md#599-human-evaluation-annotation-is-an-experiment) for the agreement statistics)? Is objection recall stable across papers and areas, or does it depend on how close the paper is to your expertise (test with Option B on two areas; [Chapter 63.8](63_evaluating_research_claims.md#638-reviewing-turn-uncertainty-into-an-actionable-request))? What is the smallest decisive experiment for your thesis question given the compute in P3.9 ([Chapter 52](52_your_research_project.md), Part 4)? Which venue's criterion fits your first paper, TMLR's evidence criterion or a conference's significance criterion (Part 4)? Which critiques in the interpretability shelf of the library (for example [control tasks for probes](../paper/explainers/hewitt_liang_control_tasks_probes_1909.03368.md)) would change how you read Chapter 20's results?

**Submit for critique.** Render the prompt and paste it into Claude Code or Codex with [`critique_prompt.md`](../code/research/critique_prompt.md) and [`rubric.md`](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/phd/log.md ABSTRACT=work/phd/abstract.md \
  RESULTS=work/phd/review.md RAW=work/phd/objections.yaml \
  > work/phd/critique_prompt.txt
```

Ask specifically: "Score my review as you would score a paper, and name the most important objection to the paper that neither my review nor the critique raised. Then tell me whether anything in my log treats my practice gate as a measurement of reviewing skill." Record the critique and your three-line response (agree / disagree with evidence / next step) in the log, per [`MENTOR.md`](../MENTOR.md). If the venue you review for forbids LLM use, run the critique only on reviews of public papers, never on a confidential submission.

## FAQ and troubleshooting

| Symptom or question | Cause | What to do |
|---|---|---|
| `--check` says "rendered from a different version" | you edited the YAML after rendering | rerun `review_form.py work/phd/review.yaml`, then `--check` |
| `--check` says a field "copies the reference review" | more than half of a 12-plus-word field's five-word phrases occur in the author's review | rewrite it in your own words; review a different paper |
| `refusing to write under runs` | `--out` or `init` pointed at author evidence | write to `work/phd/` |
| Locator rejected | the checker wants §, Table, Figure, Eq., Algorithm, Appendix, p. or line | write where in the paper, e.g. "§4.2, Figure 6" |
| A venue's date on my calendar differs from this chapter | the venue changed it or a new cycle is out | the venue's page wins; that is why the calendar says verify each year |
| Can I use an LLM to help write a real review? | depends on venue, year and sometimes the paper | read that venue's LLM policy (P3.3); when unsure, do not |

## ✅ Check yourself

1. Is a paper on arXiv published? *It is publicly posted and citable but not peer reviewed; arXiv's endorsement and moderation are explicitly not peer review.*
2. Your blind strict recall is 3 of 5 on each of two papers, so you pass the 0.6 gate. Are you now a calibrated reviewer? *No. The gate is an exploratory practice threshold you set before coding, which decides what you practise next; nothing validated 0.6. Pooled, 6/10 has a Wilson interval of [0.313, 0.832], which still contains 0.4. Calibration would need about twenty papers, blind coding by a second person, and an external criterion such as the meta-review's decisive concerns or flaws established later.*
3. ICLR 2026 reported 27.4% acceptance; 5,355 accepted and 8,408 rejected gives 38.9%. Which is right? *Both: 27.4% divides by all 19,525 valid submissions including withdrawn and desk-rejected papers; 38.9% divides by papers that received a decision. Always ask for the denominator.*
4. What does TMLR ask instead of "is this significant?" *Whether claims are supported by accurate and convincing evidence, and whether some of its audience would be interested and the paper communicates clearly.*
5. Which NeurIPS checklist item corresponds to the rubric's evidence dimension, and what must it state? *Item 7, statistical significance: error bars, intervals or tests for the main claims, and whether an error bar is a standard deviation or a standard error.*
6. In the worked review, why is "test multi-head self-attention" not listed as a weakness? *It is an extension to a different object, not a flaw in the evidence for the paper's claims; treating extensions as mandatory sets an unfalsifiable bar. The scope problem is handled instead by asking the abstract to state the tested architectures (W5).*
7. Roughly how much compute does $50 of H100 time buy, and what does that rule out? *About 9.7 hours, 2.8×10¹⁹ FLOPs at the measured GEMM ceiling and 2.3×10¹⁸ at the measured WMT14 rate; it rules out pre-training multi-billion-parameter models (5.9×10²¹ FLOPs for 7B on 140B tokens) but not small-scale scaling, evaluation, interpretability or fine-tuning studies.*
8. Does a top lab require a PhD for research roles? *Not for most roles whose postings could be fetched: Anthropic and OpenAI state none for most research roles and Google DeepMind and Microsoft accept equivalent experience, but some roles (e.g. Anthropic pre-training) list an advanced degree, and "equivalent" means equivalent public evidence such as first-author work.*

## Sources

Every **[from docs]** fact above links its page inline, first fetched 2026-10-06. The entries below were opened again on 2026-12-08; each quoted phrase was found on the page or in the paper as written here. Venue pages change every cycle: the venue's page wins.

**Primary sources**

1. arXiv, "The arXiv endorsement system", <https://info.arxiv.org/help/endorsement.html>; arXiv blog, "Attention Authors: Updated Practice for Review Articles and Position Papers in arXiv CS Category", 31 October 2025, <https://blog.arxiv.org/?p=1740>. Accessed 2026-12-08. Support §P3.1.
2. NeurIPS 2026, *Main Track Handbook*. <https://neurips.cc/Conferences/2026/MainTrackHandbook>. Accessed 2026-12-08. Supports §P3.1 (preprints; nonarchival workshops), §P3.2 (nine content pages), §P3.3 (10,000-character rebuttal; no revisions; public reviews for accepted papers; reviewer LLM rule), §P3.5 (overall scale 6–1 with "Please use sparingly" on 4 and 3), §P3.6 (OpenReview profile) and §P3.11.
3. NeurIPS, *Paper Checklist Guidelines*. <https://neurips.cc/public/guides/PaperChecklist>. Accessed 2026-12-08. Supports §P3.5 (the 16 items and the quoted wording of items 7 and 8) and §P3.8 ("Papers cannot be rejected simply for not including code, unless this is central to the contribution").
4. ICML 2026, *Call for Papers*, <https://icml.cc/Conferences/2026/CallForPapers>; *Reviewer Instructions*, <https://icml.cc/Conferences/2026/ReviewerInstructions>. Accessed 2026-12-08. Support §P3.1, §P3.2 (deadlines; eight pages), §P3.3 (three 5,000-character rounds; reciprocal reviewing; what becomes public) and §P3.5.
5. NeurIPS blog, "Reflections on the 2025 Review Process from the Program Committee Chairs", 30 September 2025, <https://blog.neurips.cc/2025/09/30/reflections-on-the-2025-review-process-from-the-program-committee-chairs/>; ICLR blog, "A Retrospective on the ICLR 2026 Review Process", 31 March 2026, <https://blog.iclr.cc/2026/03/31/a-retrospective-on-the-iclr-2026-review-process/>. Accessed 2026-12-08. Support the NeurIPS 2025 and ICLR 2026 rows of the acceptance table in §P3.2.
6. *Journal of Machine Learning Research*: author information, <https://www.jmlr.org/author-info.html>; FAQ, <https://www.jmlr.org/faq.html>. *Transactions on Machine Learning Research*: acceptance criteria, <https://www.jmlr.org/tmlr/acceptance-criteria.html>; editorial policies, <https://www.jmlr.org/tmlr/editorial-policies.html>; FAQ, <https://jmlr.org/tmlr/faq.html>. Accessed 2026-12-08. Support §P3.4 and §P3.6. The Reproducibility and Survey certifications are defined on the editorial-policies page.
7. Jain, S., and Wallace, B. C. (2019). Attention is not Explanation. *Proceedings of NAACL-HLT 2019*, pages 3543–3556. <https://doi.org/10.18653/v1/N19-1357>; arXiv:1902.10186v3. Wiegreffe, S., and Pinter, Y. (2019). Attention is not not Explanation. *Proceedings of EMNLP-IJCNLP 2019*, pages 11–20. <https://doi.org/10.18653/v1/D19-1002>; arXiv:1908.04626v2. Both arXiv PDFs and both Crossref records read on 2026-12-08. Support §P3.7; the sentences quoted from §2 and footnote 1 of the critique, and from the abstract, body, acknowledgements and Table 2 caption of the paper, are verbatim.
8. Reproducibility record in §P3.8. Raff, E. (2019), NeurIPS, arXiv:1909.06674v1 (the "162 (63.5%)" and "75%+" sentences are in the body, read in the PDF). Pineau, J., et al. (2021), *JMLR* 22(164):1–20, <https://jmlr.org/papers/v22/20-303.html> (both quotations are in the body, read in the PDF). Henderson, P., et al. (2018), AAAI, arXiv:1709.06560v3. Melis, G., Dyer, C., and Blunsom, P. (2018), ICLR, arXiv:1707.05589v2. Lucic, M., et al. (2018), NeurIPS, arXiv:1711.10337v4. Bouthillier, X., et al. (2021), MLSys, arXiv:2103.03098v1. Kapoor, S., and Narayanan, A. (2023), *Patterns* 4(9):100804, <https://doi.org/10.1016/j.patter.2023.100804>, arXiv:2207.07048v1. Abstracts read through the arXiv API on 2026-12-08; each quotation is verbatim.
9. NeurIPS blog, "MLRC 2026: Reproducibility as an Official Track at NeurIPS", 4 May 2026, <https://blog.neurips.cc/2026/05/04/mlrc-2026-reproducibility-as-an-official-track-at-neurips/>; ML Reproducibility Challenge, <https://reproml.org/>. Accessed 2026-12-08. Support §P3.8 (first challenge at ICLR 2018; publication through TMLR from 2023; the 2026 track).
10. Compute and benchmarks. Stanford HAI, *AI Index Report 2025*, <https://hai.stanford.edu/ai-index/2025-ai-index-report>; Epoch AI, "Trends", <https://epoch.ai/trends>; Besiroglu, T., et al. (2024), arXiv:2401.02452v2; Ahmed, N., and Wahed, M. (2020), arXiv:2010.15581v1; Raji, I. D., et al. (2021), NeurIPS Datasets and Benchmarks, arXiv:2111.15366v1; Kiela, D., et al. (2021), NAACL, arXiv:2104.14337v1. Accessed 2026-12-08. Support §P3.9 and §P3.10.
11. Papers with Code, *Tips for Publishing Research Code*. <https://github.com/paperswithcode/releasing-research-code>. Accessed 2026-12-08. Supports §P3.11 (the five checklist items; the README says "now official guidelines at NeurIPS 2021", while the repository description says NeurIPS 2020).
12. Rosenthal, R. (1979). The file drawer problem and tolerance for null results. *Psychological Bulletin* 86(3):638–641. <https://doi.org/10.1037/0033-2909.86.3.638>. Crossref record checked on 2026-12-08; the article text was not read. Supports §P3.12.
13. Computing Research Association, *CRA Taulbee Survey 2025*, doctoral degrees. <https://datavisualization.cra.org/TaulbeeReports/2025/doctoral.html>. Accessed 2026-12-08. Supports §P3.13 (1,351 doctorates; industry share 60.4% in 2020 and 61.4% in 2025).

**Secondary sources to expand with**

- Lipton, Z. C., and Steinhardt, J. (2018). Troubling Trends in Machine Learning Scholarship. arXiv:1807.03341 ([explainer](../paper/explainers/lipton_troubling_trends_1807.03341.md)).
- Sculley, D., et al. (2018). Winner's Curse? On Pace, Progress, and Empirical Rigor. ICLR workshop ([explainer](../paper/explainers/sculley_winners_curse_2018.md)).
- Dehghani, M., et al. (2021). The Benchmark Lottery. arXiv:2107.07002 ([explainer](../paper/explainers/dehghani_benchmark_lottery_2107.07002.md)).
- The organisers' reports on the NeurIPS 2014 and 2021 consistency experiments (two committees reviewing the same papers), for how noisy single decisions are.

**Unverified claims**

- Not opened again on 2026-12-08, so still dated 2026-10-06: the ICLR 2027, CVPR 2026/2027, ACL and ARR pages; the ICML 2026 fact sheet, ACL 2026 front matter and CVPR press release behind three rows of the acceptance table; the ICML and ICLR 2027 LLM-policy pages; the AI Index 2024 and 2026 education chapters; NAIRR; ICBINB; the J2C page; every programme, fellowship, internship and job posting in §P3.13 and §P3.14. Postings close and change: read the live posting.
- Gundersen and Kjensmo (AAAI 2018): the Crossref record confirms authors, title and venue (<https://doi.org/10.1609/aaai.v32i1.11503>), but the AAAI page refused the fetch on 2026-12-08, so the two quoted sentences are from the 2026-10-06 reading.
- The items already marked (unverified) in the text stay unverified.

Next: [PhD research 4: A self-directed PhD →](00_phd_research_4_a_self_directed_phd.md)
