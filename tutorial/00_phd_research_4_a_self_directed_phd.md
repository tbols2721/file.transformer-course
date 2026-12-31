# PhD research 4: A self-directed PhD

> **Level:** 401. PhD research course, Part 4 of 5. Assumes the [PhD research primer](00_primer_phd_research.md), Parts [1](00_phd_research_1_what_a_phd_is.md), [2](00_phd_research_2_the_craft_of_doctoral_research.md) and [3](00_phd_research_3_phd_research_in_ai.md), and [Chapter 47](47_how_research_works.md). Uses Chapters 32, 34, 36–38, 47–64 by section; Path D of the [hub](00_START_HERE.md) complete, or planned inside months 0–6.
> **Goal:** Design and run a 24–36-month research program equivalent in rigor to a PhD: write a thesis statement and a three-project agenda, replace the advisor and committee with named people and communities, turn every doctoral milestone into a gate someone else can check, plan compute and public outputs, decide at month 18 between a PhD application, a lab application and continuing, and keep the plan honest with a script.
> **Code:** [`code/research/phd/self_phd_plan.py`](../code/research/phd/self_phd_plan.py) (plan, `--check`, `--simulate`, `--init`), [`test_phd_4.py`](../code/research/phd/test_phd_4.py); templates [`self_phd.yaml`](../code/research/phd/templates/self_phd.yaml), [`thesis_statement.md`](../code/research/phd/templates/thesis_statement.md), [`annual_review.md`](../code/research/phd/templates/annual_review.md); author reference in `runs/research/reference/phd/part4/` (local/historical artifact omitted).
> **Time:** about 10 hours: 4 reading, 3 for your plan and thesis statement, 1 for the experiment, 2 for finding the people in §P4.4. The program it plans takes 24–36 months.

---

Parts 1–3 described a degree you do not hold, a craft you are learning, and a field that runs on arXiv, conferences and compute. This part answers the practical question that follows: if you are not enrolled anywhere, what do you do on Monday, and how will you and other people know, two years from now, whether it worked?

The answer here is a program built from this tutorial. It keeps what makes doctoral training rigorous: a thesis that one body of work defends, supervision, examinations that can be failed, annual reviews, public defense of results. It replaces the institution that enforces those things with three substitutes: named people who agree to read your work, external deadlines you do not control, and a plan file whose gates a script can check. The script cannot judge quality. It can stop you from telling yourself that a gate passed when its evidence does not exist.

Labels: **[from docs]** facts were fetched on 2026-10-06 and rechecked against the same pages on 2026-12-08 (recheck before acting; the pages are listed in [Sources](#sources)); **[run here]** commands ran on the x86 laptop CPU, output pasted; **(my estimate)** marks planning judgment; **(unverified)** anything not checked. Your work goes to `work/phd/`; the author's reference artefacts are in `runs/research/reference/phd/part4/`, and the script refuses to write there.

### 🧠 Think: the question behind this chapter

The question: **can a self-directed program reach its month-18 decision on time, and which planning policy makes that likely?** It matters because a PhD has an institution that notices when you are late; you do not.

Buehler, Griffin and Ross asked a version of it (1994). **[from docs]** In their Study 1, thirty-seven final-semester honors-thesis students predicted when they would submit; the 33 who finished within the records window predicted 33.9 days on average and took 55.5, and fewer than one third (29.7%) finished by their own best estimate ([Buehler, Griffin & Ross 1994, J. Pers. Soc. Psychol. 67(3):366–381](https://bear.warrington.ufl.edu/brenner/mar7588/Papers/buehler-et-al-1994.pdf)). They called this the planning fallacy: a confident belief that one's own project will go as planned while knowing most similar projects ran late. **[run here]** The ratio of their averages:

```bash
.venv/bin/python -c "print(f'{55.5/33.9:.3f}')"
```

```text
1.637
```

The common belief **(my estimate)** is that a careful plan plus a 20% buffer handles slippage. Your plan will have seven sequential segments between eight gates, and a late segment delays every gate after it.

**Two meanings of an "honest" estimate.** A segment's **overrun factor** $F$ is its actual length divided by its planned length: 1.5 means it took 50% longer than planned. There are two different ways an estimate can be free of optimism, and this chapter keeps them apart:

- **median-one**: the *median* of $F$ is 1. The typical segment takes exactly its planned length; half run long, half run short. There is no systematic optimism in the typical segment.
- **mean-one**: the *mean* (expected value) of $F$ is 1. Long and short segments cancel on average, so the expected total equals the plan. There is no systematic optimism in the expected total.

They differ because durations are **right-skewed**: a segment can run late by more than it can run early. A small example by hand, **[run here]**: let a 3-month segment take either $e^{0.4}$ or $e^{-0.4}$ times its plan, with equal chance. In log terms the two cases are the same distance from zero, but in months they are not:

```text
factors 1.492 and 0.670; 3-month segment: 4.48 or 2.01 months (late by 1.48, early by 0.99); average 3.24 months, factor 1.081
```

Running long and running short are equally likely and equally far from the plan as ratios (×1.492 versus ÷1.492), yet the late case costs 1.48 months and the early case saves only 0.99, so the average segment is late. The 🔬 Do block models $F$ as **log-normal**: $\ln F$ is normally distributed with mean $\ln m$ and standard deviation $\sigma$ (the log-sd). Then the median of $F$ is $m$ and its mean is $m\,e^{\sigma^2/2}$, which exceeds $m$ whenever $\sigma > 0$. A mean-one factor therefore needs $m = e^{-\sigma^2/2}$, slightly below 1. **[run here]** for the conditions the Do block uses:

```bash
.venv/bin/python -c "
import math
for m, s in [(1.0, 0.2), (1.0, 0.4), (1.5, 0.2), (1.5, 0.4)]:
    print(f'm={m} sigma={s}: median {m:.3f}  mean {m*math.exp(s*s/2):.3f}  P(F>1) {0.5*math.erfc(-math.log(m)/s/math.sqrt(2)):.3f}')
for s in (0.2, 0.4):
    print(f'mean-one at sigma={s}: m = exp(-sigma^2/2) = {math.exp(-s*s/2):.4f}')
"
```

```text
m=1.0 sigma=0.2: median 1.000  mean 1.020  P(F>1) 0.500
m=1.0 sigma=0.4: median 1.000  mean 1.083  P(F>1) 0.500
m=1.5 sigma=0.2: median 1.500  mean 1.530  P(F>1) 0.979
m=1.5 sigma=0.4: median 1.500  mean 1.625  P(F>1) 0.845
mean-one at sigma=0.2: m = exp(-sigma^2/2) = 0.9802
mean-one at sigma=0.4: m = exp(-sigma^2/2) = 0.9231
```

So a median-one factor is not **unbiased** in the statistical sense. An estimate is unbiased when its expected value equals the quantity it estimates (bias = expected value minus target, [Math Foundations 4 §22](00_math_foundations_4_probability_statistics_information.md)); with a median-one factor the expected segment runs 2.0% longer than planned at $\sigma = 0.2$ (mean 1.020) and 8.3% longer at $\sigma = 0.4$ (mean 1.083), so as an estimate of the expected length the plan is biased low. This chapter says "median-one" for $m = 1$ and never calls it unbiased.

The honors-thesis ratio, 1.637, is a ratio of two *averages* (mean actual days over mean predicted days). If a student's overrun factor does not depend on how long they predicted (an assumption), that ratio estimates the *mean* factor, not the median. The Do block's optimistic condition, $m = 1.5$ with $\sigma = 0.4$, is matched to the study on the mean (1.625 against 1.637); its median, 1.5, is a modelling choice. This chapter uses only the study's two averages; the per-student median ratio is **(unverified)**.

**Prediction: ____ (write it in your log before continuing).** Two numbers. (a) If your time estimates are median-one but noisy (each segment takes its planned length times a factor whose median is 1, so the typical segment is on time), what is the probability that the month-18 gate is met on time without a buffer? (b) If your estimates are as optimistic as those honors students' (median factor 1.5), does a 20% buffer bring that probability above 0.5? Write both in `work/phd/log.md`. The 🔬 Do block after §P4.9 measures them under stated assumptions.

## P4.1 What "equivalent in rigor" means

> **Mental model**
>
> ```text
> PhD function ──► mechanism inside a university ──► substitute you can build ──► evidence a stranger can check
>  supervision        advisor meetings                 mentors + critique loop       feedback ledger
>  standards          committee, exams                 external examiners + gates     examiner notes, --check
>  deadlines          program calendar                 venue deadlines + gates        submission records
> ```
>
> **Model:** Rigor is a set of functions a doctoral program performs; you match the rigor when each function has a substitute that produces checkable evidence.
> **Misconception replaced:** "Rigor means the degree" or "rigor means working hard alone for three years."
> **Do now:** Mark which row of the table below you have the weakest substitute for today.

**What actually happens, step by step.** List what a program's structures (Part 1) *do* for the student; for each function, build a substitute that leaves evidence; where nothing substitutes, say so and plan around it.

| Function a PhD program performs | Mechanism in a program (Part 1) | Substitute in this program | Evidence it leaves | Substitutable? |
|---|---|---|---|---|
| Problem selection with an expert's taste | Advisor suggests and vetoes problems | Thesis statement reviewed by a human mentor; Chapter 48 pitches; reading program | `thesis_statement.md` versions with critiques | Partly: a mentor who reads one page a quarter is weaker than weekly meetings |
| Standards of evidence | Advisor and committee reject weak claims | `code/research/standards.md`, the [rubric](../code/research/rubric.md), Chapter 63 audits, external examiners | Critiques scored against the rubric; examiner notes | Yes, if the examiners are real people |
| Breadth before depth | Coursework, qualifying exam | Chapters 0–46 and 58–63, gate G2 with an external examiner | Chapter artefacts, written and oral quals | Yes |
| A plan someone approves | Thesis proposal and its defense | Chapter 52 plan + Part 2 proposal + external critique (G3) | `proposal.md`, `proposal_review.md` | Yes |
| Accountability over years | Annual reviews, funding renewals | Annual review with an external reviewer (G4, G6); `--check` | `annual_review_N.md` | Yes, but only if you give someone the right to say "this is not progress" |
| Deadlines | Program calendar, conference cycle | Workshop and journal deadlines (Part 3 calendar), MLRC, gates | Submission records | Yes |
| Community and peers | Lab, cohort, seminars | Reading groups, open-source projects, research communities (§P4.4) | Attendance log, posts, PRs | Partly |
| Sponsorship | Advisor's letters and introductions | People who have seen your work closely (Chapter 53.6) | None until you have it | Weakly: this takes years of visible work |
| Compute and data access | Department clusters, cloud credits | DGX Spark + rented Brev GPUs (§P4.8) | Budget ledger | Partly: the Spark bounds the questions you can ask |
| Ethics oversight | Institutional review board (IRB) | Chapter 55's checklist; avoiding human-subject research you cannot get reviewed | Safety checklist | Partly: some studies need an IRB you do not have |
| The credential | The degree itself | None | — | No |
| A salary | Stipend, assistantship | None | — | No |

Two rows say "No". Some routes require the credential or current enrollment (**[from docs]** Google DeepMind's Student Researcher program requires enrollment: [Chapter 53.2](53_path_to_a_research_lab.md#532-on-ramps-without-a-phd-inspect-the-mechanism)); a self-directed program changes only the evidence you bring to the routes that do not. Nothing here pays you; §P4.10 makes runway part of the month-18 decision. One row is newly harder in 2026: without an affiliation, your first arXiv preprint needs a person who will endorse you (§P4.6), another reason the human substitutes in §P4.4 are not optional.

Equivalent in rigor does not mean equivalent in outcome. It means that a PhD examiner who read your gate evidence would recognize the same standards: a defended thesis, original contributions, honest negative results, and claims that survived criticism from people who were not you. The rest of this part builds each substitute.

## P4.2 The thesis statement and the three-project agenda

> **Mental model**
>
> ```text
>            thesis: one falsifiable sentence
>            ┌───────────┼───────────┐
>           P1          P2          P3        each project = one paper-sized contribution
>      (extends what   (new system,  (the instrument
>       you have)       same question) the others need)
> ```
>
> **Model:** A thesis is one claim that three connected projects jointly support; the projects are chosen because of the claim, not collected and then explained.
> **Misconception replaced:** "Three good projects make a thesis."
> **Do now:** Write the sentence your last three experiments would jointly support, if any.

**What actually happens, step by step.** Write one sentence; test it against five criteria; choose three projects that each support a different clause and reuse something from the one before; write the result that would falsify it; revise it at every annual review, keeping old versions.

A **thesis statement** is the single proposition a dissertation defends (primer §0.7). A self-directed program fits the papers-based form of Part 1 §P1.4: three papers, each public on its own, plus a synthesis paper and talk at the defense.

Five tests for a thesis sentence **(my estimate; they compress Part 2's research-question test and Chapter 47's falsifiability rule)**:

1. **It names a phenomenon, a regime and a kind of evidence.** "Small-budget decisions on one workstation are reversed by unreported variation" names all three. "I study efficient LLMs" names none.
2. **It can be false.** Write the result that would make you rewrite it. If no result could, it is a topic.
3. **Three projects can each support a different clause.** If one project would settle it, the thesis is a paper. If it needs ten, it is a career.
4. **Your resources can reach it.** Chapter 48's constraint test: the regime must fit a DGX Spark plus a small cloud budget (§P4.8).
5. **Someone would change what they do if it is true.** Name them.

The three projects should be **connected** in a specific way **(my estimate)**:

- **P1 extends work you have already done.** Its infrastructure exists, so it can start at month 0, run its pilot while you prepare for the qualifying exam, and produce your first public output by month 12.
- **P2 asks the same question of a different system.** It reuses P1's method (design, statistics, release pattern) but needs new infrastructure, so it starts once P1 is in analysis.
- **P3 builds the instrument both need,** or turns P1 and P2's shared weakness into the object of study. It is the most independent project and lands near the defense.

The test of connection is concrete: write one sentence for each pair (P1→P2, P2→P3) naming what is reused. If the sentence is "both use transformers", the projects are not connected.

The [thesis statement template](../code/research/phd/templates/thesis_statement.md) has seven sections: the sentence; a table of three contributions with the smallest result that still counts; why the three belong together; scope; falsifiers; who would change what they do; nearest existing work. The G0 gate requires at least 150 words, no unfilled slots, and your own words: `--check` rejects a statement whose five-word phrases are more than half copied from the author's worked example. The worked example (local/historical artifact omitted) is in §P4.12; read it after writing your first draft, not before.

Expect the sentence to change: at month 12 you know what P1 showed. Rewrite, keep the diff, and explain it in the annual review (§8 of [`annual_review.md`](../code/research/phd/templates/annual_review.md)). A thesis that never changes over 30 months was either right from the start or never tested.

## P4.3 The reading program

> **Mental model**
>
> ```text
> 100 papers in year 1 ≈ 60 first passes + 30 second passes + 10 reconstructions
>    foundation (paper/ library) → thesis-adjacent (forward search) → current (weekly arXiv)
>                     every paper = one line in reading_log.md
> ```
>
> **Model:** Reading is measured in decisions and evidence maps per paper, not in pages; most papers deserve a first pass and a sentence.
> **Misconception replaced:** "A hundred papers means a hundred careful reads," or its opposite, "I'll read when I need something."
> **Do now:** Create `work/phd/reading_log.md` and add the last paper you read as its first list item.

**What actually happens, step by step.** Read in three tiers, log every paper in one line, keep a literature map current and present papers to people. The gates count log entries; your examiners judge the review.

**The target** (my estimate; programs publish no count): 100 papers in year 1, then 4 per month. **[run here]** The generated reference plan states the monthly rate: "Reading target: 100 papers in year 1 … (8.3 per month), then 4 per month."

**The depth budget.** Chapter 47.2 teaches the three-pass method with teaching allocations of 15, 60 and 180 minutes per pass **(Chapter 47's estimate)**. Split the 100 papers as 60 first passes, 30 second passes and 10 full reconstructions **(my estimate)**. **[run here]**:

```bash
.venv/bin/python -c "m=60*15+30*60+10*180; print('reading minutes', m, 'hours', m/60, 'hours/week', round(m/60/52,2)); print('share of 20 h/week', round(m/60/52/20,3))"
```

```text
reading minutes 4500 hours 75.0 hours/week 1.44
share of 20 h/week 0.072
```

About 1.4 hours a week, 7% of a 20-hour week (Part 2 §P2.6 gets 1.7 by giving all 100 papers a first pass); much more suggests reading has replaced producing (§P4.9).

**Three tiers.**

1. **Foundation** — the program's [paper library](../paper/README.md): **[run here]** `ls paper/explainers/*.md | grep -v '/_' | wc -l` printed `167` explainers on 2026-12-08 (114 when this part was first written), organized by nine reading-path indexes. Most of your first 30 papers come from here, because each has an explainer you can check your reading against. Part 2's `lit_map.py` builds a link and topic map over these explainers (not a citation map; §P2.2 explains why); use that map to choose which foundation papers each project needs first.
2. **Thesis-adjacent** — the nearest work for each project, found by Chapter 52.4's adversarial search: search for your intended conclusion as if it were a title, then follow references backward and citations forward. This tier is where the gap claims in your thesis statement live or die.
3. **Current** — a weekly scan of new arXiv listings in your categories (for this reader cs.LG and cs.CL, §P4.6) and of the papers your communities discuss. Most get a first pass and a one-line log entry; a few get promoted to tier 2.

**The log format.** One Markdown list item per paper, so `--check`'s entry counter (`min_entries`) can count it:

```text
- 2026-11-03 · arXiv:2103.03098 · Bouthillier et al. 2021 · pass 2 · P1 · Establishes that randomizing more variance sources improves benchmark comparisons; does not test single-workstation decisions.
```

The sentence states what the paper's evidence *established* and leaves open, not a summary of its abstract.

**The literature review.** G1 (month 3) requires `literature_review.md` of at least 1,500 words, built from Part 2's [`literature_review.md` template](../code/research/phd/templates/literature_review.md). It says which papers supply your mechanism, your method and your strongest competing result; ten rows of "this paper is useful" are not a review (Chapter 52.4).

**Reading with people.** Present one paper per quarter to a reading group (§P4.4). Chapter 54.8 gives the 60-minute format. Presenting is the fastest test of whether a second pass was really a second pass.

## P4.4 Advisor substitutes: build the committee you do not have

> **Mental model**
>
> ```text
>  daily ── AI mentor (MENTOR.md): fast, tireless, can be confidently wrong
>  weekly ── reading group: peers who ask the obvious question
>  monthly ── project communities + office hours: practitioners who know the system
>  quarterly ── human mentor: knows which problems matter this year
>  annually ── external examiners: can say "this is not progress"
> ```
>
> **Model:** An advisor is five functions; distribute them across people with different cadences, and make each one cheap to perform.
> **Misconception replaced:** "Without an advisor I need one person who will mentor me," or "the AI mentor is enough."
> **Do now:** Write the names (or community names) for each row of your plan's `advisors:` list, even if some are "not yet found".

**What actually happens, step by step.** Assign each advisor function to a substitute with a matching cadence, approach each with something they can evaluate in minutes, and ledger every piece of feedback with your response.

An advisor performs five functions **(my estimate, condensing Part 1's account of the advisor relationship)**: (1) picks and vetoes problems; (2) holds the standard of evidence; (3) unblocks you when you are stuck; (4) sponsors you: letters, introductions, co-authorship; (5) holds you accountable over years. Map them:

| Function | Primary substitute | Cadence | What makes it work |
|---|---|---|---|
| Problem selection | Human mentor; reading group | Quarterly; weekly | A one-page memo with one specific question |
| Standard of evidence | AI mentor against the rubric; external examiners | After every experiment; annually | The [critique prompt](../code/research/critique_prompt.md) scored against [`rubric.md`](../code/research/rubric.md); examiners with permission to fail a gate |
| Unblocking | Project communities and office hours; AI mentor | As needed | A minimal reproduction, not "it doesn't work" |
| Sponsorship | Collaborators and maintainers who have seen your work | Builds over years | Chapter 53.6: ask only people who know the work |
| Accountability | Gates + `--check` + annual reviews read by examiners | Monthly; annually | Written commitments someone else can read |

**The AI mentor.** [MENTOR.md](../MENTOR.md) is the fast daily loop. Its limits are in [Chapter 64.8](64_ai_research_as_science.md#648-open-science-and-the-research-community): it is not an independent laboratory, it can repeat your mistake or invent a plausible explanation, and its agreement is not replication. Treat its critique as advice, verify its factual objections, and never let it fill the "external reviewer" section of an annual review.

**Communities, office hours and reading groups.** These are real, open entry points, each checked on 2026-10-06 **[from docs]**:

| Community | What it offers, in its own words or from its page | How to join | Fits |
|---|---|---|---|
| [ML Collective, DLCT](https://mlcollective.org/dlct/) | "Deep Learning: Classics and Trends (DLCT) is a paper reading group run by Rosanne (and sometimes Jason) since 2018"; one paper per week from a speaker; sessions generally not recorded, "to create a safe space that allows 'stupid questions'"; "Self-nominations are welcome and encouraged!" | Subscribe by email for a weekly Zoom link | Weekly reading; presenting P1 later |
| [EleutherAI](https://www.eleuther.ai/) | Builds "open-source AI infrastructure" and helps "researchers without frontier-lab resources do frontier work" | "Join the community" links to its Discord | P1 and P3 (evaluation, open models) |
| [Cohere Labs Open Science Community](https://cohere.com/research/open-science) | "5,000+ researchers" in "100+ countries"; subgroups, events, collaborations | Application; "Applications are reviewed on a weekly basis" | Peers; collaboration |
| [GPU MODE](https://github.com/gpu-mode/lectures) | Lecture materials from CUDA basics to FlashAttention, quantization and multi-GPU; lectures on its YouTube channel | Discord at `discord.gg/gpumode` (linked from the repository) | P2 systems questions |
| [vLLM](https://github.com/vllm-project/vllm) | README "Contact Us": GitHub issues for technical questions, the forum at `discuss.vllm.ai` for user discussion, Slack at `slack.vllm.ai` "for coordinating contributions"; events at [vllm.ai/events](https://vllm.ai/events), whose filter includes an "Office Hours" category | Forum account; Slack | P2 (the serving engine Chapter 56–57 use) |
| [NVIDIA DGX Spark / GB10 user forum](https://forums.developer.nvidia.com/c/accelerated-computing/dgx-spark-gb10/dgx-spark-gb10/721) | Setup, performance, model-deployment threads; posts from NVIDIA-badged staff accounts were visible on the fetched page | NVIDIA developer account | P2 (hardware-specific behaviour) |
| [Hugging Face forums](https://discuss.huggingface.co/) | Categories include Research, Models, Transformers, Datasets, Course | Forum account; read the guidelines | P3 (models, datasets, eval tooling) |
| [PyTorch dev-discuss](https://dev-discuss.pytorch.org/) | "A place for development discussions related to PyTorch" — for people working on PyTorch itself | Read before posting; it is not a user help forum | Only once you contribute to PyTorch (Chapter 51) |

Two cautions. First, the vLLM events page listed no upcoming office hours when fetched; their cadence is **(unverified)**. Second, these are communities, not supervisors. [Chapter 53.8](53_path_to_a_research_lab.md#538-honest-risks-and-alternatives) says it directly: joining a community does not transfer responsibility for your progress to its members. Chapter 54.8's entry rule applies **(Chapter 54's estimate)**: read a week before posting, contribute something small and concrete, keep showing up.

**The human mentor.** One researcher whose published work your thesis extends, recruited by a specific question (Chapter 53.6's outreach form), not by a request for mentorship; Chapter 54.8 estimates that three rounds of question, action and report-back is how most mentoring starts **(Chapter 54's estimate)**. Ask for 30 minutes a quarter with a one-page memo a week before. Make declining easy.

**External examiners.** Two people, one per domain, asked by month 10 to read the first annual review (month 12) and, if willing, the defense paper (month 30). This is the committee. Their role is narrow: read the evidence, answer three questions (is the progress real; is next year's plan credible; what is the weakest piece of evidence), and allow you to paste their words into §9 of the annual review. Good candidates have already responded substantively to your public work (a maintainer who reviewed your PR, a researcher who answered your question). If no one agrees, that is a finding about your work's visibility; §P4.7 is the repair.

**The feedback ledger.** Every substantive response goes in `work/phd/feedback_ledger.md` as one list item: date, who, which artefact, what they said (quoted), your agree / disagree-with-evidence / next-step response, and what changed. G4 requires at least five entries by month 12. The ledger is how the annual review's §5 gets written and how you notice that all your feedback comes from one source.

## P4.5 Milestones with observable gates

> **Mental model**
>
> ```text
> M0 G0 matriculation ─ M3 G1 reading ─ M6 G2 quals ─ M9 G3 proposal ─ M12 G4 annual review
>   ─ M18 G5 DECISION ─ M24 G6 annual review ─ M30 G7 defense
>  each gate = files at fixed paths + a person who reads them; --check verifies the files exist and are filled
> ```
>
> **Model:** A milestone is real when its evidence is a file someone else can open and a person other than you has read it.
> **Misconception replaced:** "I'll know when I've passed quals."
> **Do now:** Open the gate table below and find the first gate whose evidence you could not produce today.

**What actually happens, step by step.** Each milestone from Part 1 becomes a gate: a month, evidence files with checkable properties, the chapters that prepare you, and a checker. The script dates gates and flags missing evidence; you and your examiners judge quality.

An **observable gate** has three parts: (1) evidence at fixed paths; (2) properties a script can check (exists, not an unfilled template, minimum size, required strings, not a copy); (3) a named checker for what a script cannot check. Chapter 38.3's gates use the same idea for the program's Parts: "a set of things you can *do*, under a clock, that someone else could check" ([§38.3](38_study_guide.md#383-gates-you-may-proceed-when)).

**[run here]** The gate table the script generates from the worked example's gates (start date 2026-11-01, 30 months), with evidence paths as [`templates/self_phd.yaml`](../code/research/phd/templates/self_phd.yaml) writes them. The archived reference plan, `self_phd_plan.md` (local/historical artifact omitted), has the same gates, months and dates; it was generated before reader work moved to `work/`, so its paths read `runs/research/phd/…` and `runs/research/chNN/…` where this table reads `work/phd/…` and `work/chapters/chNN/…`. Use the paths in this table and in the template.

| Gate | PhD analogue | Month | Date | Program chapters | Evidence that must exist | Checked by |
|---|---|---:|---|---|---|---|
| G0 Matriculation | enrolment; first advisor meeting | 0 | 2026-11-01 | 38, 64 | `work/phd/self_phd.yaml`<br>`work/phd/thesis_statement.md`<br>`work/phd/standards.md`<br>`work/phd/log.md` | script |
| G1 Reading checkpoint | first-term coursework and literature survey | 3 | 2027-02-01 | 47, 48 | `work/phd/reading_log.md`<br>`work/phd/literature_review.md` | script + AI mentor |
| G2 Qualifying exam | quals / candidacy exam | 6 | 2027-05-01 | 0-46, 58-63 | `work/chapters/ch38/skills.md`<br>`runs/capstone/NOTES.md`<br>`work/chapters/ch58/log.md`<br>`work/chapters/ch63/log.md`<br>`work/phd/quals/written.md`<br>`work/phd/quals/oral.md`<br>`work/phd/quals/examiner.md` | script + one external examiner |
| G3 Thesis proposal | proposal defense | 9 | 2027-08-01 | 52, 63 | `work/phd/proposal.md`<br>`work/phd/P1/plan.md`<br>`work/phd/proposal_review.md` | script + external critique with written response |
| G4 First annual review | annual progress review with the committee | 12 | 2027-11-01 | 49, 50, 54 | `work/phd/annual_review_1.md`<br>`work/phd/reading_log.md`<br>`work/phd/P1/public.md`<br>`work/phd/feedback_ledger.md` | external examiner |
| G5 Month-18 decision **(decision point)** | mid-candidacy review; go / change / leave | 18 | 2028-05-01 | 53 | `work/phd/decision_m18.md`<br>`work/phd/P1/submission.md`<br>`work/phd/P2/pilot.md` | you, from the evidence; one external reader of the memo |
| G6 Second annual review | annual review; publication record | 24 | 2028-11-01 | 51, 55 | `work/phd/annual_review_2.md`<br>`work/phd/P2/public.md`<br>`work/phd/reviewing_log.md`<br>`work/phd/oss.md` | external examiner |
| G7 Defense | dissertation defense / viva | 30 | 2029-05-01 | 50, 54 | `work/phd/defense/paper.md`<br>`work/phd/defense/talk.md`<br>`work/phd/defense/examiners.md`<br>`work/phd/P3/public.md` | two external examiners, in public |

The months are a design choice **(my estimate)**, not a claim about any university's calendar; Part 1 compares real handbooks. Edit them in your YAML if your life needs a different shape (24 to 36 months are allowed; exactly one gate must be the decision gate, and the last gate must fall at the end).

**G0 Matriculation (month 0).** You commit in writing: plan, thesis statement, adopted [`standards.md`](../code/research/standards.md) and a first log prediction. This is the chapter's done-when (🛠 Build).

**G1 Reading checkpoint (month 3).** 25 logged papers and a 1,500-word literature review (§P4.3). The AI mentor critiques the review; an examiner is not yet needed.

**G2 Qualifying exam (month 6).** A **qualifying exam** (Part 1) tests whether a student has the breadth to begin independent research. Here the syllabus is the program itself: Chapters 0–46 and 58–63, examined through the evidence those chapters already require. The gate checks four program artefacts as anchors — your skills matrix (Chapter 38.7), your capstone notes (`runs/capstone/NOTES.md`, the file [Chapter 37](37_capstone_training_runs.md) has you create from `code/capstone/notes_template.md`; it does not exist until you have done that chapter, and it is the one piece of reader evidence that Chapter 37 keeps under `runs/`), your Chapter 58 and Chapter 63 logs with scored predictions — plus three new files:

- `quals/written.md` (≥2,000 words): answers, closed-book and timed, to a written exam you assemble from §38.8's self-assessment questions, three derivations from §38.9's table (for example item 6, attention backward; item 13, training FLOPs $\approx 6ND$; item 25, the bandwidth bound on decode speed), and one claim audit of a paper outside your projects (Chapter 63).
- `quals/oral.md`: a recorded 30-minute oral **(my estimate of a useful length)** in which someone else asks the questions — your examiner, a reading-group peer, or, at minimum, the AI mentor in Chapter 54's discussion-drill mode — scored with the [communication rubrics](../code/research/rubrics.md). The file must contain your rubric scores.
- `quals/examiner.md`: one external person's notes, beginning `Examiner:` with their name, stating pass, conditional pass with named repairs, or fail.

The Part I–VII gates of [§38.3](38_study_guide.md#383-gates-you-may-proceed-when) are the detailed checklist; G2 asks someone outside your head to confirm them. If you fail, the examiner's notes name the chapter sections to repeat, and you retake within six weeks **(my estimate)**. Failing quals in a self-directed program costs a few weeks; passing a quals you graded yourself costs the program's credibility.

**G3 Thesis proposal (month 9).** A **proposal** is the plan a committee approves before the bulk of the work. Yours is `proposal.md` (≥2,500 words) from Part 2's [`research_proposal.md` template](../code/research/phd/templates/research_proposal.md), P1's detailed plan from Chapter 52's [`project_plan_template.md`](../code/research/project_plan_template.md), and `proposal_review.md`: one external critique of the proposal with your written `Response`. The pre-registration habit enters here: each project's primary comparison, practical threshold and stop rule are frozen in the proposal ([Chapter 63.5](63_evaluating_research_claims.md#635-pre-registration-for-yourself)).

**G4 First annual review (month 12).** The [annual review template](../code/research/phd/templates/annual_review.md) asks for planned versus actual, gate status (paste `--check`), public outputs, feedback and changes, the skills matrix then and now, compute spent, the thesis sentence now, and §9, the external reviewer's response in their words. The gate also requires 100 reading-log entries, P1 public (a URL in `P1/public.md`), and five feedback-ledger entries.

**G5 Decision (month 18).** §P4.10.

**G6 Second annual review (month 24).** The same template, plus P2 public, at least two reviews you wrote for a venue (§P4.7), and an open-source contribution link (Chapter 51).

**G7 Defense (month 30).** A **defense** (or viva) is the public examination of the dissertation. Here: a synthesis paper posted to arXiv (`defense/paper.md` must contain the arxiv.org link), a public talk with recorded questions and your answers (`defense/talk.md`, containing `Questions`), the examiners' written responses (`defense/examiners.md`, at least two entries), and P3 public. The talk follows Chapter 54.7; announce it in the communities you have been part of, so that the questions come from people who did not help you prepare.

**What `--check` establishes, and what it does not.** On a fresh clone it fails (output in 🛠 Build). With a plan in place, a check dated after G1 lists every gate and its files. **[run here]** on the simulated reader of the 🛠 Build block, `--check --as-of 2027-03-01`, last lines:

```text
G7 Defense  due 2029-05-01  not met (not due)
    [ ] work/phd/defense/paper.md  <- missing
    [ ] work/phd/defense/talk.md  <- missing
    [ ] work/phd/defense/examiners.md  <- missing
    [ ] work/phd/P3/public.md  <- missing
as of 2027-03-01: gates met 1/8; overdue 1
```

The exit code is 1 while any due gate is unmet or the plan is stale (generated from a different config). It checks existence, filled-ness (no `TODO`, `____` or `{{...}}` markers), size, required strings and copying; it cannot tell a good review from filler or a real examiner from a typed name, which is why every gate from G2 on names a human checker.

## P4.6 Public outputs

> **Mental model**
>
> ```text
> log ─► post ─► repo + reproduction report ─► workshop paper ─► arXiv preprint ─► journal / conference
>  private   public, unreviewed          lightly reviewed       public, moderated     peer reviewed
>   each rung needs the rung before; none substitutes for the evidence underneath
> ```
>
> **Model:** Public outputs are a ladder of increasing scrutiny; each project climbs as far as its evidence allows.
> **Misconception replaced:** "Research becomes real when it's on arXiv," or "I'll publish once it's finished."
> **Do now:** For P1, write which rung you will reach by month 12 and which by month 18.

**What actually happens, step by step.** Each project climbs the ladder as far as its evidence allows, with open-source work (Chapter 51) alongside, and every object states its status honestly: "accepted" only when true ([Chapter 50.4](50_producing_public_work.md#504-the-arxiv-note-or-workshop-paper-make-an-argument-not-a-costume)).

| Output | Chapter | When in the plan | What it lets a stranger check |
|---|---|---|---|
| Technical post + versioned repository | 50.2–50.3 | Within a month of each main result | The claim, figure, command and raw data |
| Reproducibility report | 49, 63.6 | P1, months 6–12 | Whether a published claim survives your rerun, with a discrepancy ledger |
| Open-source contribution | 51 | From month 6; G6 requires one | That you can change shared code under review |
| Workshop paper | 50.4; Part 3 | P1 by month 18; P2 by month 24 | A bounded argument that passed light review |
| arXiv preprint | 50.4; this section | Each project's full result; the defense paper | The full argument, publicly timestamped |
| Journal (for example TMLR) or main-track paper | Part 3 | Where a project's evidence warrants it | That reviewers accepted the claims as supported |
| Released dataset, eval or model card | 50.2, 55, 58 | P3 | That others can use the instrument |
| Public talk | 54.7 | Defense; reading-group presentations before | That you can defend the argument live |

**arXiv: what the rules say now.** Three rule changes in the last year affect an unaffiliated author directly. All **[from docs]**:

- **Endorsement.** First-time submitters must be endorsed for a category ([endorsement help page](https://info.arxiv.org/help/endorsement.html); not peer review, Part 3 §P3.1). As of January 21, 2026, automatic endorsement requires *both* "an institutional email address from an academic/research institution" *and* "previous authorship on an existing paper which has been accepted to the arXiv" endorsement domain they wish to submit to; everyone else needs "personal endorsement directly from an established arXiv author in the same endorsement domain", and "arXiv staff cannot waive endorsement requirements" ([arXiv blog, 2026-01-21](https://blog.arxiv.org/2026/01/21/attention-authors-updated-endorsement-policy/)). For endorsers, arXiv counts only "papers that have been submitted between three months and five years ago"; you start a submission, receive a six-character endorsement code, find endorsers via a relevant paper's "Which authors of this paper are endorsers?" link, and send them the code.
- **Review articles and position papers in CS** must first pass peer review at a journal or conference ([arXiv blog, 2025-10-31](https://blog.arxiv.org/2025/10/31/attention-authors-updated-practice-for-review-articles-and-position-papers-in-arxiv-cs-category/); Part 3 §P3.1). Your literature review is not an arXiv paper; your empirical projects are unaffected.
- **Rate limit.** Effective October 1, 2026: "up to two submissions per calendar month" with "a limit of three total active submissions at any given time", for all submitters; rejected submissions count toward the monthly limit; the post also names "thin papers of narrow scope", "salami" papers and "dense, AI-written papers" as problems it is responding to ([arXiv blog, 2026-10-01](https://blog.arxiv.org/2026/10/01/updated-rate-limit-policy/)).

**[from docs]** The [moderation page](https://info.arxiv.org/help/moderation/index.html) has a "Policy for authors' use of generative AI language tools" under its format requirements: authors must "report in their work any significant use of sophisticated tools", arXiv includes "text-to-text generative AI among those that should be reported", and such tools "should not be listed as an author"; the [ML classification guide](https://blog.arxiv.org/2019/12/05/arxiv-machine-learning-classification-guide/) sends statistics-focused ML to stat.ML (cross-listed to cs.LG automatically) and application papers to the application's category. For this reader: P1 is cs.LG; P2 plausibly cs.LG or cs.DC **(my estimate)**; P3 cs.CL or cs.LG.

How to get endorsed without abusing the system **(my estimate, consistent with Chapter 50.4's warning)**: finish the manuscript first; ask one or two endorsers whose papers you cite as nearest work, in one short message (manuscript, category, code, one sentence on the relation); accept no. Better, ask someone who already knows your work: an examiner or collaborator from §P4.4, built before month 12.

**Venues that fit an independent author.** **[from docs]**:

- **TMLR** judges correctness and evidence, not significance ([TMLR](https://jmlr.org/tmlr/), [reviewer guide](https://jmlr.org/tmlr/reviewer-guide.html); Part 3 §P3.4), which describes the bounded empirical studies this program trains **(my estimate)**. A preprint does not prevent submission "as long as it's not in official proceedings for some other publishing venue" ([TMLR FAQ](https://jmlr.org/tmlr/faq.html)).
- **The ML Reproducibility Challenge (MLRC)** (Part 3 §P3.8): for MLRC 2026, a track at NeurIPS 2026, each paper "was first accepted at the Transactions on Machine Learning Research (TMLR)" and then had "a light compatibility review by the MLRC committee"; authors shared their intent by June 4, 2026 and needed a TMLR decision by September 30, 2026 ([reproml.org](https://reproml.org/), fetched 2026-12-08; the page now lists the 16 accepted papers), so plan for the next edition. For P1: reproducibility-style paper → TMLR → MLRC nomination if accepted.
- **Workshops**, including short-paper tracks. **[from docs]** ICLR 2027's workshop guidance encourages "a tiny or short paper track" to make workshops "more accessible to potential authors outside the ML conference publication circuit", welcoming "an implementation and evaluation of an unpublished but simple idea" or "a follow-up experiment or re-analysis of a previously published paper"; it adds that "AI-generated papers are not allowed for these formats" ([ICLR 2027 workshop guidelines](https://iclr.cc/Conferences/2027/WorkshopGuidelines)). Each workshop's own call sets its page limit and archival status.
- **Main-track conferences.** **[from docs]** ICLR 2027: "Each author may appear as a co-author on at most one paper in which no author is an eligible reciprocal reviewer" ([ICLR 2027 author guidelines](https://www.iclr.cc/Conferences/2027/AuthorGuidelines)). An independent author's first main-track paper is possible there; the second, without a qualified co-author, is not. Part 3 §P3.2–P3.3 covers the cycle.

**Open source and reproduction reports** count as public outputs in their own right ([Chapter 51](51_contributing_to_open_source.md), [Chapter 49](49_reproducing_papers.md)). In the worked example, P2's natural output is an issue with a minimal reproduction in vLLM's tracker, and P3's is a released evaluation with a card.

## P4.7 Getting real feedback

> **Mental model**
>
> ```text
> artefact ──► specific question ──► competent reader ──► ledger entry ──► change (or reasoned refusal)
>   workshop review · journal review · reviewing others · authors of the nearest paper · reproductions
> ```
>
> **Model:** Feedback is real when someone competent who owes you nothing reads your evidence and you change something because of it.
> **Misconception replaced:** "Posting it is getting feedback," or "AI critique is enough."
> **Do now:** Name the one person whose objection to P1 you most need to hear, and the artefact you would send them.

**What actually happens, step by step.** Submit where the reviews teach you, review others' work, send specific questions to the authors you extend, and count only feedback that changed something or that you refused with evidence.

**Submit to workshops early.** **[from docs]** NeurIPS's FAQ (2024 edition fetched) says work that is in submission to, accepted at or published in "a non-archival venue (e.g. arXiv or a workshop without any official proceedings)" can still be submitted "as long as this does not violate the other venue's policy on dual submissions" ([NeurIPS 2024 FAQ](https://neurips.cc/Conferences/2024/PaperInformation/NeurIPS-FAQ)). A non-archival workshop (Part 3 §P3.1) gives you reviews without spending the main-track or journal chance; check both venues' policies.

**Review.** Part 3 teaches how to write a review. Here the question is how to get invited **[from docs]**:

- TMLR: volunteer through its forms or OpenReview's "Volunteer to Review" button (Part 3 §P3.6), or "ask a current Action Editor that can vouch for your qualifications to add you as a reviewer" ([TMLR FAQ](https://jmlr.org/tmlr/faq.html)); default maximum "six reviews per year" ([reviewer guide](https://jmlr.org/tmlr/reviewer-guide.html)).
- ICLR 2027 defines reviewer eligibility by accepted publications at listed venues ([author guidelines](https://www.iclr.cc/Conferences/2027/AuthorGuidelines)); you become eligible after your first acceptance.
- NeurIPS 2026 recruited volunteer *ethics* reviewers by self-nomination, for people with experience evaluating risks in machine learning research ([NeurIPS newsletter, June 2026](https://blog.neurips.cc/2026/07/03/neurips-newsletter-june-2026/)). Relevant only if you have built that experience (Chapter 55).
- Workshops often recruit reviewers through their organizers' calls **(my estimate)**; offering to review for a workshop you attend is a reasonable first step.

G6 requires two reviews you wrote (`reviewing_log.md`, two entries: venue, date, paper, your recommendation, what you learned). Treat the review you receive and the review you write as one skill.

**Share with authors.** The authors of your nearest work may care that you extended, contradicted or failed to reproduce them; use Chapter 53.6's outreach form. A reproduction that disagrees with a paper is not an accusation; Chapter 64's FAQ says to "distinguish an unavailable artifact from a contradictory result" and not to infer misconduct from failure to match an underspecified setup. Paper discussion platforms are another route; Chapter 52.6 cites alphaXiv's comment guidelines, which require personally written, non-AI-generated comments **[from docs, via Chapter 52.6]**.

**What counts.** A ledger entry counts when it is specific (quotes a sentence or a number), from someone competent in that topic, and produced a change or a reasoned refusal with evidence. "Looks great!" does not count. Thirty stars do not count (Chapter 50.5: attention counts are diagnostic, not validation). Count entries per source each quarter; if one source dominates, you have one advisor, not a committee.

## P4.8 Compute planning

> **Mental model**
>
> ```text
> hours = runs × tokens per run ÷ measured tok/s × overhead        cost = hours × quoted $/h
>   Spark: development, pilots, most main runs (no meter)      Brev: confirmations the Spark cannot run
> ```
>
> **Model:** A compute plan is arithmetic from measured throughputs plus an honest overhead factor, checked against a ceiling before the work starts.
> **Misconception replaced:** "I'll rent big GPUs when I need them," or "a vendor peak tells me how long my run takes."
> **Do now:** For your P1 main experiment, write runs × tokens per run and divide by 63,500.

**What actually happens, step by step.** List each project's jobs (runs, tokens or minutes per run, machine); the script multiplies by measured throughputs and an overhead factor and refuses a plan over your ceilings; each annual review records actual against planned.

**The measured numbers** this program uses, from [AUTHORING.md](../AUTHORING.md)'s canonical table and Chapter 34 **[run on the Spark / H100, archived 2026-10-06]**: Spark bf16 GEMM 98 TFLOPS achievable (8192³; 83–100 across shapes and runs), 246 GB/s copy / 262 GB/s read, and 63.5K target tok/s for the 10M config in eager bf16 (Chapter 28 §28.4, §28.8); H100 bf16 GEMM 802 TFLOPS (4096³), 2,767 GB/s copy, 86K tokens/s for the 100M lab GPT (100 steps, batch 32 × 1024) and WMT14 base at 0.143 s/step (300-step rehearsal) (Chapter 34 §34.7); Nemotron 3.5 Lightning on the Spark at 97.82 tok/s with DSpark / 79.80 without, acceptance 45.06% (Chapter 57 §57.5); Brev H100 SXM5 at $5.15/h, a historical quote of 2026-10-06 (Chapter 34 §34.5). Do not substitute Chapter 32's ≈315K tok/s (SDPA + compile, after warmup) for the eager number unless your runs use that path, and requote prices before renting ([Chapter 34.5](34_brev_cloud_gpus.md) (portable overview)).

**[run here]** The compute section of the generated reference plan (the YAML's `jobs` lists, overhead 1.5 as a stated assumption):

```bash
.venv/bin/python code/research/phd/self_phd_plan.py --config runs/research/reference/phd/part4/self_phd.yaml --out -
```

```text
| Project | Job | Machine | Basis | Hours (x1.5 overhead) | Cost (USD) |
|---|---|---|---|---:|---:|
| P1 | pilot: 2 LRs x 6 paired seeds, 10M config | spark | 12 x 2e+07 tok @ 63,500 tok/s | 1.6 | 0 |
| P1 | main: 3 LRs x 20 paired seeds, 10M config | spark | 60 x 5e+07 tok @ 63,500 tok/s | 19.7 | 0 |
| P1 | confirmation: 2 LRs x 3 seeds, 100M config | h100 | 6 x 3e+08 tok @ 86,000 tok/s | 8.7 | 45 |
| P2 | paired sessions: DSpark vs none, 3 workloads | spark | 60 x 5 min | 7.5 | 0 |
| P2 | second model (Qwen MTP) contrast | spark | 40 x 5 min | 5.0 | 0 |
| P2 | discrete-memory contrast on a rented H100 | h100 | 6 x 30 min | 4.5 | 23 |
| P3 | 4 models x 4 protocols x 3 seeds | spark | 48 x 20 min | 24.0 | 0 |
| **total** | | Spark (local) | | **57.8** of 300 ceiling | 0 |
| **total** | | cloud | | **13.2** | **68** of 250 ceiling |
```

Read it as a plan, not a measurement. One 50M-token P1 run is 13.1 minutes of training (**[run here]** `python -c "print(round(5e7/63500/60,2))"` printed `13.12`), which is why a 60-run main experiment fits in a weekend of Spark time even after the 1.5× overhead. P2's 5-minute lifecycles are padded from Chapter 57's measurement that each lifecycle "took about two minutes" with a 600-second hard deadline. P3's 20-minute evaluation runs are **(my estimate)** until its pilot measures them.

**Rules.**

1. **Spark first.** Develop, pilot and run most experiments locally: no meter, and the machine your results describe. Rent only for a comparison the Spark cannot make (a 100M model at many tokens, discrete versus unified memory), and only after the pilot shows the comparison is worth buying.
2. **A ceiling per program and per project.** The script refuses a plan over its ceilings. Change the ceiling deliberately, in the YAML, with a log entry saying why.
3. **One GPU job at a time on the Spark, under a timeout**, as the program's Part III rules require; long training is resumable segments, not one unattended job.
4. **Track actual against planned** in every annual review (§7 of the template), including failed runs and idle rental time ([Chapter 52.3](52_your_research_project.md#523-the-twelve-week-plan-is-a-sequence-of-decisions)). Feed the ratio back into the next plan's overhead factor.
5. **Know where the box ends.** Chapter 34.5's table puts a 1B-parameter GPT from scratch at about 40 H100-hours and "roughly 13–17 days on the Spark", and a full 7B fine-tune beyond both an 80 GB and a 96 GB card. A thesis whose central experiment needs either is not a thesis for this machine (§P4.2, test 4).

## P4.9 Failure modes of self-directed research, and their countermeasures

> **Mental model**
>
> ```text
> no institution ──► nobody notices drift ──► failure is silent and late
> countermeasure  =  an external clock + a written rule made in advance + a person who reads it
> ```
>
> **Model:** Every failure mode of self-directed research is a missing external check; the countermeasure installs one before you need it.
> **Misconception replaced:** "Discipline is a personality trait; I'll just be disciplined."
> **Do now:** Pick the row below you recognise from your own history and schedule its countermeasure this week.

**What actually happens, step by step.** For each silent failure mode, name a symptom visible in your own files, a countermeasure that does not rely on willpower, and where it lives; look for the symptoms each quarter.

| Failure mode | Observable symptom | Countermeasure | Where it lives |
|---|---|---|---|
| No deadlines | Gates pass their dates with nothing submitted | External deadlines: workshop calls, TMLR, MLRC, Part 3's conference calendar; gates with dates | `self_phd.yaml`; `--check` exit code |
| No committee | Annual review written, no one else has read it | Examiners named by month 10; G4 requires their words | `annual_review_N.md` §9 |
| Isolation | Feedback ledger has fewer than one entry a month, or one source | Weekly reading group; monthly community question | `advisors:`; ledger |
| Scope creep | A project's question has grown since the proposal; no week-4-style decision recorded | Chapter 52.3's go / narrow / stop checkpoint inside every project; kill rule in the YAML | `kill_rule:`; P*/plan.md |
| Confirmation bias | Predictions written after results; only favourable seeds reported | Pre-registration of the primary comparison and stop rule (Chapter 63.5, 64); [`standards.md`](../code/research/standards.md) | `proposal.md`; log timestamps |
| Planning fallacy | Every gate slips by a similar factor | Calibrate from your own past ratios and replan (🔬 Do) | `--simulate --calibrate` |
| AI-mentor agreement | Critiques that always score 3–4 and never change the plan | Require one human ledger entry per quarter; ask the AI to argue the opposite case | Ledger |
| The tutorial treadmill | Reading and chapter-completing hours grow; public outputs do not | Reading budget (§P4.3: about 1.4 h/week); one shipped artefact per month (MENTOR.md cadence) | Log; skills matrix "act" row |
| Overclaiming status | "Researcher at…" with no affiliation; a preprint called a paper | Chapter 50.4: "Independent researcher"; status words only when true | Every public output |
| Compute temptation | Renting before a pilot; budget exceeded without a log entry | Ceilings in the YAML; rule 1 of §P4.8 | `compute:` |
| Burn-out | Exhaustion, cynicism, reduced efficacy in the weekly review | Chapter 54.9: sustainable pace, a day off a week, ask a professional if it persists | Weekly review |
| Runway | Savings or job hours shrinking research hours below the plan | `hours_per_week` set to what you can sustain; runway is a month-18 criterion | `person:`; decision memo |

**Confirmation bias** is the failure the institution catches best and you catch worst, because the advisor did not want your hypothesis to be true. The countermeasure is procedural: freeze the primary comparison, the practical threshold and the stop rule before the main runs, with a date (Chapter 63.5); report every planned seed (standards item 4); score predictions against what you wrote, not what you remember. The program already shows why: Chapter 47's original prediction failed when one of two seeds reversed the effect (paired improvements of 0.057597 and −0.207475 nats/char), and reporting the favourable seed alone "would reverse the decision suggested by the complete primary table" (`runs/47/result_note.md` (local/historical artifact omitted)).

**The planning fallacy** compounds in a sequential plan. The 🔬 Do block measures how much, and which countermeasure works.

### 🔬 Do: an experiment, end to end

**Hypothesis.** In a plan of eight sequential gates, median-one but noisy time estimates (the typical segment on time) already make an on-time month-18 gate a coin flip or worse; a fixed 20% buffer repairs median-one noise but not an optimistic bias like the planning-fallacy study's; calibrating the plan from your own past overrun ratios repairs both, at the price of committing to less scope.

**Prediction.** Use the two numbers you wrote in 🧠 Think.

**Design.** [Part 1's 🔬 block](00_phd_research_1_what_a_phd_is.md#-do-an-experiment-end-to-end) (`milestones.py simulate`) asks how long a formal degree takes when its milestones slip, calibrated to national statistics; this experiment asks which *planning policy* keeps a self-directed calendar on time, calibrated to your own history. The two agree where they overlap: a plan without slack is met on time less than half the time (0.14 there, 0.38–0.44 here with median-one estimates). The model is an assumption, stated so it can be attacked. Each segment between consecutive gates is planned to take $d_i$ months (3, 3, 3, 3, 6, 6, 6 for the reference plan; the first five sum to the 18 months before G5). Its realized length is $d_i F_i$, with $F_i$ drawn independently from a log-normal distribution with median $m$ and log-standard-deviation $\sigma$, so its mean is $m\,e^{\sigma^2/2}$ (🧠 Think). Work toward a gate starts when the previous gate is met, so slips accumulate. Four policies:

- **plan**: scope each segment to fill its full $d_i$;
- **buffer**: scope each segment to $d_i / 1.2$, keeping the calendar (20% slack);
- **narrow**: scope to $d_i$, but at each gate cut scope so no segment runs past $1.25\,d_i$ (Chapter 52's "narrow" decision applied mechanically);
- **calib**: estimate your median overrun $\hat m$ from 5 past tasks drawn from the same distribution, scope each segment to $d_i / (1.2\,\hat m)$.

Conditions: $m \in \{1.0, 1.5\}$ (median-one; optimistic like the study's), $\sigma \in \{0.2, 0.4\}$. With $m=1.5,\sigma=0.4$ the mean factor is $1.5\,e^{\sigma^2/2}$ **[run here]** `= 1.625`, close to the study's ratio of averages 55.5/33.9 = 1.637: this condition matches the study on the mean, not the median. The output's `mean_F` column is the sample mean of the simulated factors (1.624 for that condition; the exact mean is 1.625). One contrast condition, run separately with the same flags, isolates mean versus median: **mean-one** factors, $m = e^{-\sigma^2/2}$ (0.9802 at $\sigma = 0.2$, 0.9231 at $\sigma = 0.4$). Control: the plan policy. Common random numbers across policies (same seed, same draws) so policy differences are not sampling noise. **Metric:** probability the decision gate G5 is met by month 18, and median slip in months. **Uncertainty:** Monte Carlo standard error $\sqrt{p(1-p)/n}$ with $n = 20{,}000$ trials (column `mc_se`), plus the spread across the four $(m,\sigma)$ conditions, which is the larger and more important source because the true $(m,\sigma)$ are unknown. **Scope column:** the share of the naive plan's work you actually commit to.

**[run here]** CPU, under a second:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/phd/self_phd_plan.py \
  --config runs/research/reference/phd/part4/self_phd.yaml --simulate
```

Reference output, saved in `simulate.txt` (local/historical artifact omitted):

```text
gate-slip simulation: trials=20000 seed=0 segments=7 decision=G5 (month 18) final=G7 (month 30) buffer=20% cap=1.25x history=5  [overrun model is an assumption]
median sigma mean_F policy  P(decision on time)  mc_se   median_slip_dec  P(final on time)  median_slip_final  narrowed_frac  scope
  1.00  0.20  1.020 plan                 0.4362  0.0035            0.28            0.4222               0.47          0.000  1.000
  1.00  0.20  1.020 buffer               0.9623  0.0013           -2.77            0.9794              -4.61          0.000  0.833
  1.00  0.20  1.020 narrow               0.4849  0.0035            0.06            0.4902               0.06          0.131  0.988
  1.00  0.20  1.020 calib                0.9005  0.0021           -2.78            0.9155              -4.61          0.000  0.835
  1.00  0.40  1.083 plan                 0.3791  0.0034            1.12            0.3478               1.98          0.000  1.000
  1.00  0.40  1.083 buffer               0.7402  0.0031           -2.07            0.7625              -3.35          0.000  0.833
  1.00  0.40  1.083 narrow               0.5730  0.0035           -0.43            0.6027              -0.81          0.289  0.941
  1.00  0.40  1.083 calib                0.6804  0.0033           -2.11            0.6882              -3.35          0.000  0.830
  1.50  0.20  1.530 plan                 0.0000  0.0000            9.41            0.0000              15.71          0.000  1.000
  1.50  0.20  1.530 buffer               0.0056  0.0005            4.84            0.0011               8.09          0.000  0.833
  1.50  0.20  1.530 narrow               0.0000  0.0000            4.31            0.0000               7.06          0.818  0.829
  1.50  0.20  1.530 calib                0.9005  0.0021           -2.78            0.9155              -4.61          0.000  0.557
  1.50  0.40  1.624 plan                 0.0069  0.0006           10.68            0.0014              17.98          0.000  1.000
  1.50  0.40  1.624 buffer               0.0673  0.0018            5.90            0.0373               9.98          0.000  0.833
  1.50  0.40  1.624 narrow               0.0401  0.0014            3.21            0.0210               5.21          0.675  0.796
  1.50  0.40  1.624 calib                0.6804  0.0033           -2.11            0.6882              -3.35          0.000  0.564
```

**The mean-one contrast [run here]** (same script and seed; only the median changes, to $e^{-0.4^2/2}$; the `median` column prints two decimals). The σ 0.2 run (`--median 0.980199 --sigma 0.2`) is saved beside it in `mean_vs_median/simulate_mean_one.txt` (local/historical artifact omitted); its plan row gives 0.5189.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/phd/self_phd_plan.py \
  --config runs/research/reference/phd/part4/self_phd.yaml --simulate --median 0.923116 --sigma 0.4
```

```text
gate-slip simulation: trials=20000 seed=0 segments=7 decision=G5 (month 18) final=G7 (month 30) buffer=20% cap=1.25x history=5  [overrun model is an assumption]
median sigma mean_F policy  P(decision on time)  mc_se   median_slip_dec  P(final on time)  median_slip_final  narrowed_frac  scope
  0.92  0.40  1.000 plan                 0.5414  0.0035           -0.35            0.5400              -0.47          0.000  1.000
  0.92  0.40  1.000 buffer               0.8545  0.0025           -3.29            0.8820              -5.40          0.000  0.833
  0.92  0.40  1.000 narrow               0.7208  0.0032           -1.38            0.7637              -2.38          0.223  0.957
  0.92  0.40  1.000 calib                0.6804  0.0033           -2.11            0.6882              -3.35          0.000  0.881
```

**Results table for your log** (copy, then add your calibrated row):

| Condition | plan P(G5) | buffer P(G5) | narrow P(G5) | calib P(G5), scope | Your prediction |
|---|---:|---:|---:|---|---|
| median-one (m 1.0, mean 1.083), σ 0.4 | 0.379 | 0.740 | 0.573 | 0.680, 0.830 | ____ |
| optimistic (m 1.5, mean 1.625), σ 0.4 | 0.007 | 0.067 | 0.040 | 0.680, 0.564 | ____ |
| contrast: mean-one (m 0.923, mean 1.000), σ 0.4 | 0.541 | 0.855 | 0.721 | 0.680, 0.881 | — |
| your calibration | | | | | |

**Analysis questions.**

1. Why is the unbuffered plan below 0.5 even when the median factor is exactly 1? (Each segment alone is on time with probability exactly 0.5, but G5 needs the *sum* of five segments to fit in 18 months. Means add across segments; medians do not. Each factor's mean, 1.083 at σ 0.4, exceeds its median, so the expected total is 19.50 months, and the total's median, 19.12, sits above the 18-month plan even though the five segment medians sum to exactly 18. The check below measures this.)
2. Why are the calib rows identical for $m = 1.0$ and $m = 1.5$, and for the mean-one contrast too? (Dividing by your own estimated median removes the median bias whatever it is, so the calibrated plan is median-one again; only your estimation noise and σ remain. Calibration restores the median, not the mean, which is why the calib policy keeps the 20% buffer as well. With median-one estimates, calibration costs a little relative to the plain buffer — 0.680 against 0.740 at σ 0.4 — because five past tasks estimate the median with noise.)
3. Why does "narrow" look acceptable in the median-one case but fail under the optimistic bias? (Capping each segment at 1.25 × still lets every segment run 25% long when the median overrun is 1.5; 67.5–81.8% of segments get narrowed and the decision gate still slips by a median of 3.2–4.3 months.)
4. What is the price of calibration in the optimistic world? (You commit to about 56% of the naive plan's scope. The honest version of "I'll do P1, P2 and P3 in 30 months" may be "I'll do P1 and P2 well and P3 as a pilot.")

**Checking answer 1: the mean, the median and the sum [run here].** The script `mean_vs_median.py` (local/historical artifact omitted) draws the factors exactly as `self_phd_plan.simulate` does (same seed and construction) and calls `simulate` for its last column, so its probabilities match the tables above; CPU, under a second:

```bash
OMP_NUM_THREADS=4 .venv/bin/python runs/research/reference/phd/part4/mean_vs_median/mean_vs_median.py
```

Its last two tables (full output (local/historical artifact omitted)):

```text
(2) decision gate G5: total of 5 segments [3.0, 3.0, 3.0, 3.0, 6.0], plan 18 months; unbuffered plan policy
 label        m      sigma  sum_of_medians  expected_total  sim_mean  sim_median  P(total<=plan)  self_phd_plan P(G5)
 median-one   1.0000   0.2           18.00           18.36     18.36       18.28          0.4362               0.4362
 mean-one     0.9802   0.2           17.64           18.00     17.99       17.91          0.5189               0.5189
 optimistic   1.5000   0.2           27.00           27.55     27.54       27.41          0.0000               0.0000
 median-one   1.0000   0.4           18.00           19.50     19.48       19.12          0.3791               0.3791
 mean-one     0.9231   0.4           16.62           18.00     17.99       17.65          0.5414               0.5414
 optimistic   1.5000   0.4           27.00           29.25     29.23       28.68          0.0069               0.0069

(3) P(gate on time), unbuffered plan, sigma 0.4 (gate k needs segments 1..k)
 label            G1      G2      G3      G4      G5      G6      G7
 median-one   0.5024  0.4459  0.4150  0.3888  0.3791  0.3639  0.3478
 mean-one     0.5785  0.5605  0.5503  0.5406  0.5414  0.5439  0.5400
```

Read it in three steps.

1. **One segment.** With median-one factors, G1 (one segment) is on time with probability 0.5024, which is 0.5 within Monte Carlo error (standard error about 0.0035). The median is exactly what "median-one" promises, for one segment.
2. **A sum of segments.** The expected total is the sum of the expected segment lengths: $18\,e^{\sigma^2/2}$, 18.36 months at $\sigma = 0.2$ and 19.50 at $\sigma = 0.4$ (simulated 18.36 and 19.48). The median of a sum is not the sum of the medians. A sum of several independent skewed terms is less skewed than any one of them (it moves toward the symmetric bell shape of the central limit theorem, [Math Foundations 4 §20](00_math_foundations_4_probability_statistics_information.md#clt)), and in a nearly symmetric distribution the median sits close to the mean. So as segments accumulate, the total's median moves away from the sum of the medians (18) toward the expected total: 18.28 at $\sigma = 0.2$, 19.12 at $\sigma = 0.4$. Both are above the plan, so the plan is met in fewer than half the trials (0.4362 and 0.3791), and the shortfall grows with every segment added: 0.5024, 0.4459, 0.4150, 0.3888, 0.3791 for G1–G5, down to 0.3478 at G7.
3. **The mean-one contrast.** Lower the median to $e^{-\sigma^2/2}$ and the expected total equals the plan (17.99 simulated against 18.00 exact). The total is still right-skewed, so now its median (17.91 and 17.65) sits *below* the plan and the plan is met slightly more than half the time: 0.5189 at $\sigma = 0.2$, 0.5414 at $\sigma = 0.4$. Even an estimate that is right on average leaves the month-18 gate close to a coin flip, so the buffer is needed under either definition; median-one makes it worse than a coin flip.

What this establishes is narrow: it holds for this model (independent log-normal segments, this 3-3-3-3-6 plan). That the sum's median lies above the sum of the medians is a property measured here, not a general theorem for every skewed distribution.

**What would change your mind.** If your own measured median ratio is near 1 and σ below 0.2, a plain buffer is enough and calibration is overhead. If your past overruns are strongly correlated (one bad quarter makes every task late), the independence assumption understates risk and every policy here is optimistic; test it by checking whether your ratios cluster by period. If gates are not really sequential in your plan, the compounding is weaker. None of these rows is a measurement of your future; the calibration step is the measurement.

**Your run.** Collect at least five past tasks with a planned and an actual duration in the same unit — chapters from your Chapter 38 plan (`work/chapters/ch38/my_plan.md`) against when you actually finished them is the natural source — one per line, `| task | planned | actual |` (keep dates out of these lines; the parser reads the first two numbers on each line). Then:

```bash
set -o pipefail
OMP_NUM_THREADS=4 .venv/bin/python code/research/phd/self_phd_plan.py --simulate \
  --calibrate work/phd/estimates.md | tee work/phd/simulate.txt
```

The first line prints your measured `median_ratio` and `log_sd`; the table then uses them. Your mean overrun is larger than your median one, about `median_ratio` × $e^{\text{log\_sd}^2/2}$ under the log-normal model (🧠 Think); the `mean_F` column shows it. If `calib` is the only policy above 0.5, divide your segment scopes by your median ratio in the YAML (fewer runs, a narrower P3) before G0, regenerate the plan, and log the change.

## P4.10 The month-18 decision point

> **Mental model**
>
> ```text
>         month 12: write the decision RULE (pre-registered)
>         month 18: apply it to the gate evidence
>   ┌──────────────────┬──────────────────────┬────────────────────────┐
>   apply to a PhD      apply to a lab          continue to month 30
>   (Part 1 materials)  (Chapter 53)            (G6, G7)
> ```
>
> **Model:** The decision is an analysis of evidence you committed to in advance, not a reading of your mood in month 18.
> **Misconception replaced:** "I'll know what I want when I get there," or "continuing is the default."
> **Do now:** Write one sentence for each option: "I will choose this if…".

**What actually happens, step by step.** At month 12 you write the decision rule (per option, the evidence that would make you choose it) into the YAML's `options:` and `decision_m18.md`; by month 18 you write the memo (evidence, rule, then a line beginning `Decision:`), and one external reader reads it.

The three options and the evidence each needs by month 18 **(my estimate; the criteria in the worked example are this reader's, not universal)**:

| Option | Choose it when (evidence by month 18) | Materials | Next step |
|---|---|---|---|
| **Apply to PhD programs** | You want sustained supervision in one area for 4–6 more years; P1 is public with external critique; you can name three advisors whose recent papers your P1 or P3 extends; the cost–benefit of Part 1 holds for your finances | Part 1's [`statement_of_purpose.md`](../code/research/phd/templates/statement_of_purpose.md) and [`advisor_email.md`](../code/research/phd/templates/advisor_email.md); your thesis statement as the research statement's spine; examiners as potential referees | Part 1's application timeline for each target program, from its own pages |
| **Apply to research labs** | P1 public; P2 piloted with an upstream issue or PR under review; [Chapter 53.7](53_path_to_a_research_lab.md#537-an-eighteen-month-roadmap-with-observable-gates)'s readiness criteria hold for the role you name (RE: implement, test, diagnose, explain, with a substantial inspectable contribution; RS: additionally defend a question against alternatives) | Chapter 53's [CV](../code/research/cv_template.md), [research statement](../code/research/research_statement_template.md), [application workbook](../code/research/application_workbook_53.md); the portfolio (§P4.11) | Chapter 53.6 |
| **Continue independently** | G0–G4 met within two months of their dates; at least one outside person engaging with the work; runway for the remaining 12 months | This plan; G6 and G7 | Revise the plan from the month-18 calibration |

The options can run together in time (you continue while applications resolve), but the memo names one primary choice.

Three properties make the decision honest.

1. **The rule precedes the evidence,** like a pre-registered decision rule; a later change is recorded with what you had seen (standards item 5).
2. **The evidence is in files.** Each criterion points to gate evidence: a URL in `P1/public.md`, examiner notes, the ledger. "I feel ready" is not evidence; "an examiner who reviewed for TMLR read P1 and called the claims supported" is.
3. **Someone else reads the memo.** An examiner or the human mentor answers, in the memo: does the decision follow from the evidence?

Chapter 53.7's eighteen-month roadmap ends at this gate ("package", "focused applications"); if you followed it first, shift the months so the decision lands where your evidence will be.

## P4.11 The portfolio and how labs read it

> **Mental model**
>
> ```text
> gate evidence ──► five artefacts ──► landing page: claim · contribution · result · reproduction · limitation
>                       (Chapter 53.4)        recruiter view → technical reviewer → collaborator
> ```
>
> **Model:** The portfolio is the subset of your gate evidence that answers a specific role's questions fastest.
> **Misconception replaced:** "The portfolio is everything I made."
> **Do now:** Map each of your planned public outputs to one row of Chapter 53.3's signal table.

**What actually happens, step by step.** By month 18 the gates have produced more than a portfolio needs; select Chapter 53.4's five artefacts from them, order by the role, and make each inspectable in minutes.

For this program's gates the mapping is direct **(my estimate)**:

| Chapter 53.4 artefact | Comes from | Signal (Chapter 53.3) |
|---|---|---|
| Reproduction package | P1's reproducibility-style report (G4) | Can reproduce a paper; evaluates responsibly |
| Systems investigation | P2's session-replicated measurement (G6) | Understands systems |
| Original research report | The defense paper, or P1's TMLR submission | Has research taste |
| Collaborative contribution | `oss.md` (G6), reviews written (`reviewing_log.md`) | Collaborates |
| Explanatory piece and talk | Workshop talk, defense talk (G7) | Writes clearly |

What a self-directed program adds to that design is the frame: a thesis statement that explains why these five things belong together, and annual reviews read by named people. "Three projects testing one claim, each public, each critiqued, two examiners' responses linked" gives a reader more to check than five unrelated repositories; whether a role values that frame is decided by its posting (Chapter 53.1).

## P4.12 A complete worked example for this reader

> **Mental model**
>
> ```text
> thesis: small-budget workstation decisions are reversed by unreported variation
>   P1 seeds (Ch 36/37/47/64) ──► P2 sessions (Ch 56/57) ──► P3 protocols (Ch 58–63)
>   M0–14                          M10–24                       M16–30
> ```
>
> **Model:** The worked example builds on numbers this program has already measured; each project starts from a result you have in your own files.
> **Misconception replaced:** "My thesis has to be about something I have not touched yet."
> **Do now:** Open the reference `self_phd.yaml` (local/historical artifact omitted) beside this section. Read it; do not copy it as your plan: its evidence paths predate the move to `work/` (they read `runs/research/phd/…`), so start from `--init` and type the projects in.

**What actually happens, step by step.** This is a plan for a reader who has done the capstone and learning-rate experiments (Chapters 36, 37, 47, 64), local models (56, 57) and evaluations (58–63); the plan, calendar and thesis statement are in `runs/research/reference/phd/part4/` (local/historical artifact omitted). Adopt the projects if they are yours; write the thesis statement in your own words regardless.

**The thesis.** From the reference YAML:

> Decisions that an independent researcher makes from small-budget measurements on one workstation (which learning rate, which serving configuration, which local model) are frequently reversed by variation that a single-run report omits (training seed, workload mix and evaluation protocol), and each of these sources can be measured, bounded and exposed by instruments cheap enough to run on a DGX Spark.

It passes §P4.2's five tests: phenomenon, regime and evidence named; falsifiers pre-registered below; one clause per project; fits the Spark; audience named (anyone choosing settings or models from one benchmark run).

**Why this thesis for this reader.** The program already holds the first observations, all **[archived in this repository]**:

- Chapter 47: two paired seeds gave learning-rate improvements of 0.057597 and −0.207475 nats/char; the pre-registered prediction failed on the sign reversal (result note (local/historical artifact omitted)).
- Chapter 64: three fresh seeds gave a paired mean of 0.052355 and SD 0.047837, with one seed negative ([§64.9](64_ai_research_as_science.md#649-the-researchers-standards)).
- Chapter 57: DSpark 97.82 versus 79.80 delivered tok/s (1.226×), acceptance 45.06%, per-request range 80.9–130.1 tok/s with DSpark, from two repeats per prompt in one session, which "do not capture session-to-session variance" (§57.5).
- Chapter 58: Qwen3 scored 73/200 under the strict parser and 184/200 after a post-hoc bold-marker diagnostic; Qwen2.5 scored 120/200; "The ranking reverses" (§58.5).
- Chapter 57: a local judge placed 6 of 7 non-tie verbosity votes on position B, "whichever answer sat there" (§57.7).

Each of those is a single study with an explicit limitation. The thesis turns the limitations into the research.

### P1: How often does a small-budget learning-rate decision survive a new seed? (months 0–14)

- **Question.** For the lab GPT at the 10M configuration, how large is the training-seed variance of the paired final-loss difference between neighbouring peak learning rates, how often does the sign reverse, and how much of the apparent ranking change comes from evaluation documents rather than training?
- **Builds on.** Chapters 19 (lab GPT), 36 (run contract, sweeps), 37 (capstone Run A grid on the Spark), 42 (uncertainty), 47 and 64 (the paired LR experiments), 49 (reproduction practice), 52 (candidate L, the evaluation-variance design in §52.8).
- **Design.** Pilot: 2 rates × 6 paired seeds at 20M tokens per run, to measure paired SD and runtime. Main: 3 rates × 20 paired seeds at 50M tokens, with document-level evaluation records (Chapter 52.8's estimand: total loss over total targets; resample whole documents). Confirmation: 2 rates × 3 seeds at the 100M configuration on a rented H100. Metric: paired final validation NLL difference (nats/char). Uncertainty: seed-level SD and a document-bootstrap interval reported separately, because they answer different questions (Chapter 52.5).
- **Pre-registered kill rule.** From the YAML: "Stop the decomposition if the week-4 pilot shows the paired SD below 0.01 nats/char with no sign reversal in 12 pairs; publish a short negative note instead."
- **Compute.** 21.3 Spark-hours and $45 of H100 time, from the plan table in §P4.8.
- **Outputs and feedback.** A reproducibility-style report and repository by month 12 (G4: `P1/public.md`), a workshop tiny-paper submission, an arXiv note in cs.LG (needs an endorser: ask an examiner), then TMLR, then MLRC nomination if accepted. Feedback: EleutherAI Discord for the measurement question; DLCT presentation; the authors of Bouthillier et al. (2021) and Dodge et al. (2020), the nearest work, with one specific question each.

### P2: When does speculative decoding pay on a unified-memory workstation? (months 10–24)

- **Question.** Across workload types and sessions, how stable is Chapter 57's DSpark speedup, how well does draft acceptance predict it, and does speculation change structured-output and tool-call behaviour?
- **Builds on.** Chapters 22 (bandwidth arithmetic), 25 (speculative decoding), 32 (profiling), 33 and 41 (serving stack, formats), 56 (local deployments, the validation method), 57 (the Nemotron deployment and its benchmark client).
- **Design.** 60 paired server sessions (DSpark versus none) across three workloads, alternating mode order to remove the order confound Chapter 57's Do block identifies; per-session acceptance from the `/metrics` counters; 40 sessions of a second speculative model (Qwen's MTP, Chapter 56) as a contrast; a 3-hour rented-H100 contrast for discrete memory. Unit of replication: the session. Metric: delivered tok/s ratio; model: speedup against acceptance with session as a random effect **(my estimate of a suitable analysis; to be fixed in the proposal)**.
- **Kill rule.** "Narrow to a measurement note if 10 paired sessions show the speedup ratio varying less than its within-session range, since there is then no session effect to model."
- **Compute.** 12.5 Spark-hours, $23 of H100 time.
- **Outputs and feedback.** A measurement report with raw records; if any behaviour difference appears, a minimal reproduction on the vLLM forum or issue tracker (G6's `oss.md`); a workshop paper. Feedback: vLLM forum and Slack; the NVIDIA DGX Spark forum, where NVIDIA staff post; GPU MODE for profiling questions.

### P3: Evaluation protocol as a source of ranking reversals among local models (months 16–30)

- **Question.** For the small and local models of Chapters 57–58, how often does a pre-registered change of evaluation protocol (output-format parsing, judge position, prompt template) reverse a pairwise ranking, compared with resampling items under a fixed protocol?
- **Builds on.** Chapters 42, 55 (responsible release), 58 (harness, the format reversal), 59 (judges), 60–62 (testing the instrument as software; this repository's suite), 63 (pre-registration, claim audits, leaderboard forensics).
- **Design.** 4 models × 4 protocol arms × 3 sampling seeds, item-level records, one fixed item bank; the protocol arms are frozen in the proposal before any model is run (the lesson of Chapter 58's post-hoc diagnostic). Metric: rate of pairwise ranking reversals per protocol change, against the reversal rate from item resampling alone. Uncertainty: item bootstrap within protocol; the comparison between the two rates is the result.
- **Kill rule.** "If no protocol change reverses any ranking among four models after the pilot, report the bound and fold the instrument into P1 and P2 as their evaluation appendix."
- **Compute.** 24 Spark-hours; no rental.
- **Outputs and feedback.** A released eval with a card (Chapter 55's checklist; [`model_card_template.md`](../code/research/model_card_template.md) adapted to an eval), a paper, the defense talk. Feedback: Hugging Face forum, EleutherAI (evaluation harness contributors), the authors of Zheng et al. (2023) on judge position bias.

### The calendar, quarter by quarter

From the generated plan's month-by-month table **[run here]**, condensed:

| Months | Dates | Work | Gates | Reading (cumulative target) |
|---|---|---|---|---:|
| 0–2 | 2026-11 → 2027-01 | P1 pilot; standards; start reading log; find a reading group | G0 (2026-11-01) | 0 → 17 |
| 3–5 | 2027-02 → 2027-04 | P1 main runs; quals preparation from §38.3 | G1 (2027-02-01) | 25 → 42 |
| 6–8 | 2027-05 → 2027-07 | P1 analysis; written and oral quals; examiner | G2 (2027-05-01) | 50 → 67 |
| 9–11 | 2027-08 → 2027-10 | P1 write-up; proposal; P2 pilot from month 10 | G3 (2027-08-01) | 75 → 92 |
| 12–14 | 2027-11 → 2028-01 | P1 public, H100 confirmation, workshop submission; annual review 1 | G4 (2027-11-01) | 100 → 108 |
| 15–17 | 2028-02 → 2028-04 | P2 main sessions; P3 protocol design from month 16; decision rule applied | — | 112 → 120 |
| 18–23 | 2028-05 → 2028-10 | Decision memo; P2 analysis and report; P3 pilot; reviewing | G5 (2028-05-01) | 124 → 144 |
| 24–29 | 2028-11 → 2029-04 | Annual review 2; P3 main runs and release; synthesis paper | G6 (2028-11-01) | 148 → 168 |
| 30 | 2029-05 | Defense talk; synthesis paper on arXiv | G7 (2029-05-01) | 172 |

**Feedback system.** The reference YAML's `advisors:` list assigns §P4.4's rows: AI mentor per experiment, DLCT weekly, EleutherAI (P1) and the vLLM and DGX Spark forums (P2) monthly, GPU MODE as needed, one human mentor quarterly, two examiners asked by month 10.

**The decision rule** is §P4.10's table, written into G5's options at month 0 in the worked example (you would revisit it at month 12); its "continue" criterion asks for twelve months of runway.

**What the Do block says about this calendar.** Its segments are the ones simulated. Without calibration, if this reader's estimates are as optimistic as the planning-fallacy study's, the month-18 gate is essentially never on time (0.0069 at σ 0.4). The worked example therefore makes its first quarterly task a calibration from the reader's own Chapter 38 plan, and treats P3 as the scope to cut if the calibrated plan commits to about 56% of the naive scope.

### 🛠 Build: the artefact

Your artefact is the plan itself, under `work/phd/` (the script refuses `--out` anywhere under `runs/`):

```bash
.venv/bin/python code/research/phd/self_phd_plan.py --init      # copies self_phd.yaml, thesis_statement.md, annual_review_template.md
# fill every placeholder in work/phd/self_phd.yaml and thesis_statement.md (your words)
sed -e "s/{{NAME}}/Your Name/" -e "s/{{DATE}}/$(date +%F)/" -e "s/{{REVIEW_DATE}}/$(date -d '+1 year' +%F)/" \
    code/research/standards.md > work/phd/standards.md    # then read and edit every commitment
.venv/bin/python code/research/phd/self_phd_plan.py               # validates, writes work/phd/self_phd_plan.md
.venv/bin/python code/research/phd/self_phd_plan.py --check --gate G0
```

Add your log entry (📓 Act) to `work/phd/log.md` before the last command; G0 requires a `Prediction` line in it.

**Done when** `self_phd_plan.py --check --gate G0` prints `G0 Matriculation … MET` and `plan: current`, and exits 0. It fails on a fresh clone (no `work/phd/self_phd.yaml`), fails while any placeholder remains in your YAML, thesis statement or standards, fails if your thesis statement is under 150 words or mostly copies the worked example, and fails if you edit the YAML without regenerating the plan.

**[run here]** The check on a fresh clone (copy of the repository with this part's files, no `work/phd/`):

```text
self_phd_plan.py: error: work/phd/self_phd.yaml not found; run --init first (it copies templates/self_phd.yaml there)
```

After `--init` but before filling (first lines; exit 1):

```text
config: INVALID
  - person.name is not filled
  - thesis is not filled (one sentence, at least 12 words)
  - project P1: title is not filled
  - project P1: question is not filled
  - project P1: contribution is not filled
```

After a simulated reader filled the YAML (adopting the worked example's projects under their own name), wrote a thesis statement in their own words, filled `standards.md`, wrote a log entry and generated the plan:

```text
wrote work/phd/self_phd_plan.md: 8 gates, 3 projects, 57.8 local-machine hours, $68 cloud
config: valid (work/phd/self_phd.yaml)
plan: current (work/phd/self_phd_plan.md)
G0 Matriculation  due 2026-11-01  MET
    [x] work/phd/self_phd.yaml
    [x] work/phd/thesis_statement.md
    [x] work/phd/standards.md
    [x] work/phd/log.md
as of 2026-10-06: gates met 1/1; overdue 0
```

And with the author's thesis statement copied in place of theirs (exit 1):

```text
    [ ] work/phd/thesis_statement.md  <- more than half of its 5-word phrases copy runs/research/reference/phd/part4/thesis_statement.md; write it in your own words
```

Add one line to `work/chapters/README.md` (local/historical artifact omitted): "phd: `self_phd.yaml`, `self_phd_plan.md`, `thesis_statement.md`, `standards.md`, `log.md`; done when `self_phd_plan.py --check --gate G0` exits 0." Then run `--check` with no `--gate` on the first of every month; its exit code is your committee's first question.

The tests **[run here]**:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/research/phd/test_phd_4.py -q -p no:cacheprovider
```

```text
....................                                                     [100%]
20 passed in 0.24s
```

### 🗣 Speak: explain it out loud

1. **2-minute script** (claim → why → evidence → caveat). Claim: "My 30-month plan has eight gates, each with evidence files and a named checker; with segments scoped by my own measured median overrun ratio plus 20% slack, the month-18 gate is met on time with probability ____." Why: sequential gates compound slips, and nobody else will notice mine. Evidence: your `--simulate --calibrate` row and the reference table. Caveat: the overrun model is an assumption (independent log-normal segments); five past tasks estimate my median overrun with noise; calibrating to the median still leaves the expected total above the plan, which is why the slack stays; on-time is not the same as good.
2. **Whiteboard, from memory.** Draw the eight gates on a 30-month line with their PhD analogues; under each, the evidence file and the checker. Then draw the five advisor functions and connect each to its substitute and cadence.
3. **Abstract (150 words, paper voice), about the measured simulation.** Model: "We simulated a 30-month self-directed research plan of eight sequential gates in which each of seven segments takes its planned length times an independent log-normal factor. Across 20,000 trials per condition, with median-one factors (median 1.0, mean 1.083) and log-sd 0.4, the month-18 decision gate was met on time in 37.9% of trials without slack and 74.0% with 20% slack; mean-one factors gave 54.1% without slack. With an optimistic bias (median 1.5, mean 1.625, close to the 1.637 ratio of mean actual to mean predicted completion time in one honors-thesis study), slack alone gave 6.7%. Scoping each segment by an overrun ratio estimated from five past tasks, plus 20% slack, gave 68.0% at either median, at the cost of committing to 56.4% of the naive scope in the optimistic case. These results depend on the assumed independence and distribution of overruns; they motivate measuring one's own planning bias before fixing a multi-year scope." Rewrite it with your calibrated row.
4. **Follow-up questions from a senior researcher.**
   - "Why not just plan for 36 months instead of 30?" *A longer calendar with the same scope is a buffer; under an optimistic bias the Do block shows buffers alone fail. The bias scales with the plan. Measuring the bias and cutting scope works whatever the calendar.*
   - "Your past estimates were right on average, so why add slack at all?" *Right on the median is not right on average: a median-one factor with log-sd 0.4 has mean 1.083, and the unbuffered plan met the month-18 gate in 37.9% of simulated trials. Even factors whose mean is exactly 1 gave 54.1%, because the gate needs the sum of five segments, and that sum is right-skewed. Which of the two my history shows is a measurement, not a feeling: the calibration file gives the median ratio and the log-sd.*
   - "Isn't a script checking files a bureaucratic substitute for an advisor?" *It substitutes for one function, noticing that a milestone passed without evidence. Quality judgments stay with the examiners; the script makes sure there is something for them to judge, on time.*
   - "What would convince you the self-directed route failed?" *Pre-registered: two consecutive gates overdue by more than three months, or an annual review whose external reviewer says the progress is not real. Either triggers the month-18 options early.*

### 📓 Act: the researcher's log

Add an entry to `work/phd/log.md` ([`research_log_template.md`](../code/research/research_log_template.md) format):

- **Date** (with timezone) · **Question:** will my plan reach its month-18 gate on time, and which policy makes it likely? · **Prediction:** the two numbers from 🧠 Think · **Setup:** reference plan and your plan, `--simulate` with and without `--calibrate`, seed 0, 20,000 trials · **Result:** the four P(G5) values for your calibrated condition and the scope column · **Surprise** · **Prediction score:** met / failed / unresolved, against what you wrote · **Decision:** the scope change you made to your YAML, if any · **Next:** the gate due next and its first missing file.

Open questions this part leaves: How do you choose examiners whose judgement you trust before you have a track record ([Chapter 54.8](54_communicating_like_a_researcher.md#548-reading-groups-feedback-and-finding-your-people))? Which of your three projects has the weakest falsifier ([Chapter 63.5](63_evaluating_research_claims.md#635-pre-registration-for-yourself))? Does seed variance at 10M parameters predict it at 100M ([Kaplan explainer](../paper/explainers/kaplan_scaling_laws_2001.08361.md), [Chinchilla explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md))? How variable is speculative acceptance across prompts ([speculative-decoding explainer](../paper/explainers/leviathan_speculative_decoding_2211.17192.md))?

**Submit for critique.** Paste your log entry, abstract, simulation table and your filled thesis statement into Claude or Codex with [`critique_prompt.md`](../code/research/critique_prompt.md) and [`rubric.md`](../code/research/rubric.md); add the line "Also critique the thesis statement against the five tests of Part 4 §P4.2 and name the weakest project connection." Record the critique and your three-line response (agree / disagree with evidence / next step). Then send the thesis statement, not the critique, to one human from §P4.4 with one question. Their answer is your first feedback-ledger entry.

## Troubleshooting and FAQ

| Symptom or question | Cause | What to do |
|---|---|---|
| `--check` says `plan: STALE` | The YAML changed after the plan was generated | Rerun the script with no flags; the plan embeds the config's SHA-256 |
| `config: INVALID … still a placeholder` | A value still contains `TODO`, `____` or `{{…}}` | Fill it; the message gives the key path (for example `gates[G5].options[0].when`) |
| A filled file fails with "unfilled template marker" | A copied template line still has a slot | Search the file for `{{`, `TODO`, `____` |
| `thesis_statement.md … copy` | More than half of your five-word phrases match the worked example | Rewrite in your own words; adopting the projects is fine, adopting the prose is not |
| `--calibrate` reads wrong numbers | Dates or chapter numbers in the same line as planned/actual values | One task per line, two numbers, no dates; `ch47` is ignored because a letter precedes the digits |
| `compute: … exceed the ceiling` | Jobs sum past `spark_hours_ceiling` or `cloud_usd_ceiling` | Cut runs or raise the ceiling deliberately, with a log entry saying why |
| PyYAML missing | Different environment | Convert the YAML to JSON with the same keys and pass `--config file.json` |
| "Can I start before finishing Path D?" | — | Yes: put the remaining chapters in months 0–6 and keep G2's date; the quals examine them |
| "Is 24 months enough?" | — | Allowed; the Do block will show what scope fits. Below 24 the program is a project, not a PhD equivalent, and the script refuses it |
| "Do I need a human examiner for every gate?" | — | From G2 on, yes. If you cannot find one by month 10, that is the first problem to solve (§P4.7) |
| "Can the AI mentor be an examiner?" | — | No. It is advice, not independent review ([Chapter 64.8](64_ai_research_as_science.md#648-open-science-and-the-research-community)) |

## ✅ Check yourself

1. Name three functions of a PhD program that this plan substitutes and two it cannot. *(Substitutes: standards of evidence via examiners and the rubric; breadth via the qualifying gate; accountability via annual reviews and `--check`; deadlines via venues. Cannot: the credential and the stipend.)*
2. What makes a thesis sentence a thesis rather than a topic? *(It names a phenomenon, regime and kind of evidence, can be falsified by a stated result, and is supported by three projects that each address a different clause.)*
3. Under the January 2026 arXiv policy, what does a first-time author without an institutional affiliation need? *(A personal endorsement from an established arXiv author in the same endorsement domain; automatic endorsement now requires both an institutional email and prior authorship in that domain.)*
4. Why does an unbuffered 30-month plan miss its month-18 gate more often than not even with median-one estimates (the typical segment on time)? *(Overrun factors are right-skewed, so each factor's mean exceeds its median (1.083 against 1.000 at log-sd 0.4). Means add across the five segments before G5, so the expected total is 19.50 months, and the total's median, 19.12, sits above the 18-month plan although the segment medians sum to exactly 18. The reference simulation gives 0.379; mean-one factors give 0.541.)*
5. Why are the calibrated rows the same at median 1.0 and 1.5? *(Dividing scope by your own estimated median removes the median bias whatever it is and returns you to a median-one plan; only estimation noise and spread remain. The mean is still above the plan, so the 20% slack stays.)*
6. What can `--check` not verify, and who does? *(Quality: whether a review, proposal or examiner note is substantive. The named external examiners and reviewers do.)*
7. What three properties make the month-18 decision honest? *(The rule is written before the evidence, the evidence is in gate files, and someone else reads the memo.)*
8. How can an independent author get reviewing experience at TMLR? *(Volunteer through TMLR's forms or the "Volunteer to Review" button on OpenReview, or ask an Action Editor who can vouch for them.)*

## Sources

Every page below was opened on 2026-12-08 and the quoted words were found on it; the phrase-by-phrase record is in `sources_checked_phd4.md` (local/historical artifact omitted). Venue and arXiv rules change within a year: open the page again before you act on one.

**Primary sources**

1. Buehler, R., Griffin, D., & Ross, M. (1994). Exploring the "planning fallacy": Why people underestimate their task completion times. *Journal of Personality and Social Psychology*, 67(3), 366–381. https://doi.org/10.1037/0022-3514.67.3.366 ([PDF copy read](https://bear.warrington.ufl.edu/brenner/mar7588/Papers/buehler-et-al-1994.pdf)). Study 1, Method and Results: 37 students, 33 in the analysis, 33.9 predicted and 55.5 actual days, 29.7%. Used in 🧠 Think, 🔬 Do, 🗣 Speak.
2. arXiv. "Endorsement." https://info.arxiv.org/help/endorsement.html. Used in §P4.1, §P4.6.
3. arXiv blog (Kat Boboris), "Attention Authors: updated endorsement policy," 2026-01-21. https://blog.arxiv.org/2026/01/21/attention-authors-updated-endorsement-policy/. Used in §P4.6 and Check yourself 3.
4. arXiv blog, "Attention Authors: Updated Practice for Review Articles and Position Papers in arXiv CS Category," 2025-10-31. https://blog.arxiv.org/2025/10/31/attention-authors-updated-practice-for-review-articles-and-position-papers-in-arxiv-cs-category/. Used in §P4.6.
5. arXiv blog, "Updated rate limit policy," 2026-10-01. https://blog.arxiv.org/2026/10/01/updated-rate-limit-policy/. Used in §P4.6.
6. arXiv. "arXiv moderation" (section "Policy for authors' use of generative AI language tools"). https://info.arxiv.org/help/moderation/index.html. Used in §P4.6.
7. arXiv blog, "arXiv Machine Learning Classification Guide," 2019-12-05. https://blog.arxiv.org/2019/12/05/arxiv-machine-learning-classification-guide/. Used in §P4.6.
8. Transactions on Machine Learning Research: [home page](https://jmlr.org/tmlr/) ("emphasizes technical correctness over subjective significance"), [acceptance criteria](https://jmlr.org/tmlr/acceptance-criteria.html), [FAQ](https://jmlr.org/tmlr/faq.html), [reviewer guide](https://jmlr.org/tmlr/reviewer-guide.html). Used in §P4.6, §P4.7 and Check yourself 8.
9. ML Reproducibility Challenge. https://reproml.org/. Used in §P4.6.
10. ICLR 2027, [Workshop Guidelines](https://iclr.cc/Conferences/2027/WorkshopGuidelines) and [Author Guidelines](https://www.iclr.cc/Conferences/2027/AuthorGuidelines). Used in §P4.6, §P4.7.
11. NeurIPS 2024, "NeurIPS FAQ" (dual submission and non-archival venues). https://neurips.cc/Conferences/2024/PaperInformation/NeurIPS-FAQ. Used in §P4.7.
12. NeurIPS blog, "NeurIPS Newsletter – June 2026," 2026-07-03. https://blog.neurips.cc/2026/07/03/neurips-newsletter-june-2026/. Used in §P4.7.
13. Community pages quoted in §P4.4: [ML Collective DLCT](https://mlcollective.org/dlct/), [EleutherAI](https://www.eleuther.ai/), [Cohere Labs Open Science](https://cohere.com/research/open-science), [GPU MODE lectures](https://github.com/gpu-mode/lectures), [vLLM README](https://github.com/vllm-project/vllm) and [events](https://vllm.ai/events), [NVIDIA DGX Spark forum](https://forums.developer.nvidia.com/c/accelerated-computing/dgx-spark-gb10/dgx-spark-gb10/721), [Hugging Face forums](https://discuss.huggingface.co/), [PyTorch dev-discuss](https://dev-discuss.pytorch.org/).
14. Bouthillier, X., Delaunay, P., et al. (2021). Accounting for Variance in Machine Learning Benchmarks. arXiv:2103.03098 (arXiv comment: "Submitted to MLSys2021"). https://arxiv.org/abs/2103.03098. Nearest work for P1 (§P4.3, §P4.12).
15. Dodge, J., Ilharco, G., et al. (2020). Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping. arXiv:2002.06305. https://arxiv.org/abs/2002.06305. Nearest work for P1 (§P4.12).
16. Zheng, L., Chiang, W.-L., et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS 2023 Datasets and Benchmarks Track. arXiv:2306.05685. https://arxiv.org/abs/2306.05685. Judge position bias, P3 (§P4.12).

Items 14–16 were checked for title, authors and identifier only (arXiv record); this lesson quotes nothing from them.

**Secondary sources to expand with**

- Kahneman, D., & Tversky, A. (1982). Intuitive prediction: Biases and corrective procedures. In D. Kahneman, P. Slovic & A. Tversky (Eds.), *Judgment under Uncertainty: Heuristics and Biases*. Cambridge University Press. https://doi.org/10.1017/CBO9780511809477.031. Background for correcting a forecast from past cases, which the calib policy imitates. (Bibliographic record checked at Crossref; the text was not opened for this lesson.)
- Karpathy, A. (2016). A Survival Guide to a PhD. http://karpathy.github.io/2016/09/07/phd/ (quoted in [Part 2 §P2.1](00_phd_research_2_the_craft_of_doctoral_research.md)).
- Chapters [52](52_your_research_project.md), [53](53_path_to_a_research_lab.md) and [63](63_evaluating_research_claims.md) of this program, for project planning, lab routes and pre-registration.

**Unverified claims**

- The cadence of vLLM office hours (§P4.4): the events page has an "Office Hours" filter; no schedule was confirmed.
- The per-student median overrun ratio in Buehler et al. (1994) is not reported in the two averages this lesson uses (🧠 Think).

Next: [PhD research 5: Citations and sources at the doctoral level →](00_phd_research_5_citations_and_sources.md)
