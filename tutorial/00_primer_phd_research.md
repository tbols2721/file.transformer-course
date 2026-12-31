# Day 0 primer: What a PhD is, in 90 minutes

> **Level:** 101. Assumes the Day 0 primers you needed to get here and [Chapter 47](47_how_research_works.md) (at least §47.1–47.2). No degree, no publications, no prior contact with a university.
> **Goal:** Define the seventeen words doctoral research runs on, draw the lifecycle of a PhD in the US and in the UK/Europe from memory, explain four ways an AI PhD differs from the textbook picture, and write the one-sentence thesis statement of a real AI dissertation after reading it for 60 minutes.
> **Code:** [milestones.py](../code/research/phd/milestones.py) (`reading`, `check-reading`), [reading sheet](../code/research/phd/templates/thesis_reading.md), [tests](../code/research/phd/test_phd_1.py). Shared notes: [code/research/phd/README.md](../code/research/phd/README.md).
> **Time:** ~90 min: 30 minutes for this page, 60 minutes for the thesis exercise in §0.7.

This primer is the on-ramp to a five-part course on doctoral research. Labs, papers and job pages use the doctorate's vocabulary whether or not you ever enrol. "She's post-quals." "That's a thesis-sized question." "It got in after the rebuttal." "He's a third-year with two first-author NeurIPS papers." Each of these sentences encodes a stage, a standard or a status. This primer gives you the vocabulary, one picture of the process, and one real thesis read with purpose.

You have two routes in view, and the course serves both. Route (a): do research to doctoral standard without enrolling, with the same rigour and the same public outputs. Part 4 builds it from this tutorial's chapters. Route (b): decide, with full information, to apply; Part 1 gives the facts and the application materials. Either way, you must know the standard before you can meet it.

Labels used here. **[from docs]** marks a fact about an institution, programme, policy or statistic, with the URL that was fetched on 2026-10-06; pages change, so re-read the live page before acting. **[run here]** marks a command run on the x86 laptop, with its real output. **[expected]** marks a step for you to carry out that the author did not run in your place. **(my estimate)** marks judgement, not fact. Your own work goes under `work/phd/`; the author's reference copies live under `runs/research/reference/phd/` and the checker refuses a byte copy of them.

### 🧠 Think: the question behind this chapter

The question is: **what does a doctorate certify, and can you see it in a single document?** Universities answer it in their regulations: the degree is awarded for an original contribution to knowledge, judged by examiners (§0.1 cites the UK's official statement of this). The thesis is the document that makes that claim inspectable. You will test the idea on one real thesis: Ilya Sutskever's *Training Recurrent Neural Networks* (University of Toronto, 2013). Its author went on to co-write the sequence-to-sequence paper the tutorial explains in the [seq2seq explainer](../paper/explainers/sutskever_seq2seq_1409.3215.md), the encoder–decoder design that [Chapter 5 §5.7](05_sequences_before_transformers.md#57-sequence-to-sequence-seq2seq-and-its-bottleneck) shows the Transformer replaced.

What was believed before you read it: probably that a thesis is a long book about one idea. The misconception this primer replaces is that a thesis is a single result. Most AI theses are an argument that joins several published results.

**Prediction: ____ (write it in your log before continuing).** Before you open the PDF, predict how many distinct contributions the thesis claims (a whole number). Then predict the direction of one comparison: will a sentence written after reading *only the abstract* cover more or fewer of those contributions than a sentence written after the full 60 minutes? Write both predictions in `work/phd/log.md` now.

## 0.1 A PhD is an apprenticeship in producing new knowledge

> **Mental model**
>
> ```text
> year 1:  advisor chooses problem ──► you execute ──► advisor judges
> year 3:  you and advisor choose  ──► you execute ──► committee judges
> final:   you choose and defend   ──► examiners certify: "independent researcher"
> ```
>
> **Model:** A PhD is an apprenticeship whose product is a person who can produce accepted new knowledge without supervision; the thesis is the evidence.
> **Misconception replaced:** "A PhD is advanced coursework with a long essay at the end."
> **Do now:** Write one sentence naming a piece of work you did *without* being told what to do. That sentence is your current evidence of independence.

A **doctorate** is the highest academic degree. A **PhD** (Doctor of Philosophy; Oxford calls it a DPhil) is the research doctorate: it is awarded for research, not for passing courses. "Philosophy" is historical; the degree exists in physics, history and computer science alike. Part 1 §P1.1 tells the history.

**[from docs]** Two official texts say what the degree certifies. The UK Quality Assurance Agency's characteristics statement says that all UK doctorates require the candidate's work to demonstrate "an original contribution to knowledge in their subject, field or profession", through original research or the original application of existing knowledge: [QAA, Characteristics Statement: Doctoral Degree (2020)](https://www.qaa.ac.uk/docs/qaa/quality-code/doctoral-degree-characteristics-statement-2020.pdf). ETH Zurich's implementation provisions put it as a certificate of ability: the doctoral degree certifies the ability to conduct high-quality scientific research and is conferred on the basis of an original thesis and an oral examination: [ETH Zurich, RSETHZ 340.311](https://ethz.ch/content/dam/ethz/main/eth-zurich/organisation/rechtssammlung/340.311en.pdf). One standard is about the *work*, the other about the *person*; the degree certifies both.

Read that standard as three tests you can apply to anyone's work, including your own:

| Test | Question to ask | Where you will see it pass or fail |
|---|---|---|
| Original | Did this add something nobody had established before? | The thesis's "contributions" list; the related-work section |
| Accepted | Did experts check it and agree it holds? | Peer-reviewed papers; the defense or viva |
| Independent | Could this person have chosen and run the project without a supervisor? | The late chapters; the proposal; the defense questions |

**Apprenticeship** means learning a craft by doing it next to someone who already can. The craft here is the research loop of [Chapter 47 §47.1](47_how_research_works.md#471-the-research-loop-a-chain-of-accountable-transformations): question, hypothesis, design, run, analyse, claim, write, review. Early on, the advisor chooses the question and you execute. Later you co-choose. By the end you choose and defend. Sutskever's acknowledgements say his adviser "taught me how to really do research". The degree is a slow transfer of the *choosing* role. Everything else (courses, exams, papers) is either preparation for that transfer or evidence that it happened.

This is why the self-directed route in Part 4 is possible and also why it is hard. Execution can be self-taught; this tutorial has been teaching it. The choosing, judged by people who know the field, is what you must find substitutes for: [Chapter 48](48_research_taste.md) on taste, [MENTOR.md](../MENTOR.md) for an always-available critic, and the human communities Part 4 lists.

## 0.2 Seventeen words, one sentence each

> **Mental model**
>
> ```text
> people:    advisor/supervisor · committee · PI · postdoc
> gates:     qualifying exam/candidacy · proposal · defense/viva · tenure
> outputs:   thesis/dissertation · preprint · camera-ready
> judgement: peer review · rebuttal · venue · h-index · grant
> ```
>
> **Model:** Every word below is a person, a gate, an output or a judgement; sort each new word you meet into one of those four bins.
> **Misconception replaced:** "Academic vocabulary is jargon I can skip." Each term names a decision someone makes about your work.
> **Do now:** Cover the right-hand column and define five terms aloud; check yourself.

| Term | One-sentence definition | You will meet it in |
|---|---|---|
| **Thesis** | (1) The central claim a body of research defends; (2) in the UK and much of Europe, also the document that defends it. | §0.7 of this primer; Part 2 |
| **Dissertation** | The book-length document submitted for the doctorate; US usage, where "thesis" often means the claim or a master's document. | Part 1 §P1.4 |
| **Advisor / supervisor** | The faculty member responsible for training and judging your research; "advisor" in the US, "supervisor" in the UK and Europe. This course says *advisor* except when describing a UK or European programme. | Part 1 §P1.2 |
| **Committee** | The group of faculty, usually three to five, who approve your proposal and examine your dissertation; in the UK the final judges are called examiners. | Part 1 §P1.3 |
| **Qualifying exam / candidacy** | The early gate (usually in years one to three) that tests whether you can do research in the field; passing it makes you a *candidate* for the degree. Informally "quals"; UK programmes call their probation gates *transfer* and *confirmation* of status (§0.3). | §0.3; Part 1 §P1.3 |
| **Proposal** | A document and talk, usually mid-programme, stating the thesis question, what you have done and what remains; approval records the committee's agreement to that plan. | Part 2 |
| **Defense / viva** | The oral examination of the finished dissertation: a public talk plus questions in the US; a closed oral examination (viva voce) with examiners in the UK. | Part 1 §P1.3 |
| **Postdoc** | A fixed-term research job after the PhD, in someone else's group, to build an independent record. | Part 1 §P1.7 |
| **PI** | Principal investigator: the person who leads a research group and is responsible for its grants; usually a faculty member. | Part 1 §P1.2 |
| **Tenure** | A permanent academic appointment granted after a multi-year probationary period and a review of research, teaching and service. | Part 1 §P1.2 |
| **Grant** | Money awarded by a funder to a PI for a defined project; it often pays PhD students' salaries as research assistants. | Part 1 §P1.5 |
| **h-index** | The largest number *h* such that *h* of a researcher's papers each have at least *h* citations. | Below |
| **Venue** | The conference or journal where a paper is published; in AI the top venues are conferences such as NeurIPS, ICML and ICLR. | §0.4; Part 3 |
| **Peer review** | Anonymous evaluation of a submitted paper by other researchers, who recommend acceptance or rejection. | [Chapter 47 §47.9](47_how_research_works.md#479-collaboration-and-review-make-disagreement-productive); Part 3 |
| **Preprint** | A paper made public before (or without) peer review, usually on arXiv. | §0.4 |
| **Camera-ready** | The final version of an accepted paper, revised after review and submitted for publication. | Part 3 |
| **Rebuttal** | The authors' written reply to reviewers during review, correcting misreadings and offering clarifications or new results. | Part 3 |

**[from docs]** The h-index was proposed by J. E. Hirsch in 2005 as a single number to characterise a researcher's output: [arXiv:physics/0508025](https://arxiv.org/abs/physics/0508025), published as *Proceedings of the National Academy of Sciences* 102(46):16569–16572, [doi:10.1073/pnas.0507655102](https://doi.org/10.1073/pnas.0507655102). Compute one by hand. Sort the citation counts from high to low; walk down the list; *h* is the last rank at which the count is still at least the rank.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python - <<'EOF'
citations = [52, 17, 9, 6, 6, 3, 1, 0]          # one researcher's papers, citation counts
ranked = sorted(citations, reverse=True)
h = sum(1 for i, c in enumerate(ranked, 1) if c >= i)
print("ranked:", ranked)
print("h-index:", h)
EOF
```

**[run here; observed output]**

```text
ranked: [52, 17, 9, 6, 6, 3, 1, 0]
h-index: 5
```

At rank 5 the count is 6 (≥ 5); at rank 6 it is 3 (< 6). So *h* = 5. Notice what the number throws away: the 52-citation paper counts exactly as much as the 6-citation ones. The h-index also grows with career length and differs by field. Use it to read a CV, never to judge a single piece of work. [Chapter 64 §64.2](64_ai_research_as_science.md#642-measurement-an-evaluation-is-an-instrument) treats every metric as an instrument with a validity question; the h-index is one more instrument.

## 0.3 The lifecycle on one page

> **Mental model**
>
> ```text
> US (Stanford CS)  apply ─► M0 rotations ─► M12 advisor ─► M24 candidacy ─► M33 quals ─► M45 proposal ─► M57 oral exam ─► M60 dissertation
> UK (Oxford CS)    supervisor + apply ─► M0 probationer ─► M12 transfer ─► M30 confirmation ─► M45 submit ─► viva
> CH (ETH Zurich)   contact professor + hired ─► M0 doctoral plan ─► M12 aptitude colloquium ─► yearly reviews ─► thesis ─► exam (≤ M72)
>                   (M = months after starting; US and UK rows from the handbooks cited below)
> ```
>
> **Model:** Every doctorate is apply → admitted → probation gate → research years with reviews → thesis → oral exam; countries differ in how long the front end is and who the gates are.
> **Misconception replaced:** "A PhD is the same thing everywhere, and always takes five or six years."
> **Do now:** Find the one gate that would come first for you in each system, and the month it falls in.

The three rows are real programmes, read from their own pages. Each has the same skeleton: admission, a **probation gate** (a point at which the programme decides whether you continue), research years punctuated by reviews, a thesis, and an oral examination. What differs is the front end and who sits at each gate.

**United States (example: Stanford Computer Science).** **[from docs]** First-year students rotate through one to three research groups and choose a permanent advisor by the end of year one; they file for candidacy by the end of the second year, pass a qualifying examination by spring of the third year (two attempts allowed), form a reading committee (the advisor plus at least two readers), present a thesis proposal by spring of the fourth year, and pass a university oral examination with at least five members: [Stanford Bulletin, CS PhD](https://bulletin.stanford.edu/programs/CS-PHD). Stanford says the programme takes five to six years on average: [Stanford CS, PhD requirements](https://www.cs.stanford.edu/phd-program-requirements). The US front end is long: coursework, rotations and a qualifying gate come before most of the research. Other US departments use different names for the same gates (Berkeley's preliminary and qualifying exams; MIT's TQE and RQE; Part 1 §P1.3 compares four).

**United Kingdom (example: Oxford Computer Science).** **[from docs]** Students start as Probationer Research Students, apply for Transfer of Status in their fourth term (with a literature review, a thesis proposal and an interview), apply for Confirmation of Status by their ninth term (an oral examination with two assessors), and submit the thesis in the twelfth term, in a programme of twelve terms: [Oxford CS, DPhil overview](https://www.cs.ox.ac.uk/teaching/dphil/), [Transfer](https://www.cs.ox.ac.uk/teaching/dphil/Transfer.html), [Confirmation](https://www.cs.ox.ac.uk/teaching/dphil/Confirmation.html). The final exam is the **viva**. **[from docs]** The QAA describes it as a closed oral examination with two or even three examiners, at least one of them external, and notes that the UK doctorate is pass/fail, not graded: [QAA statement](https://www.qaa.ac.uk/docs/qaa/quality-code/doctoral-degree-characteristics-statement-2020.pdf). The UK front end is short: you arrive with a project and a supervisor, and research starts at once (my estimate).

**Continental Europe (example: ETH Zurich).** **[from docs]** Candidates are hired into a position, agree a doctoral plan, must pass an aptitude colloquium within twelve months of provisional admission, report progress in writing every year, and take a doctoral examination of at least one hour, with at least one external co-examiner, no later than six years after provisional admission: [ETH Ordinance on the Doctorate](https://ethz.ch/content/dam/ethz/main/eth-zurich/organisation/rechtssammlung/340.31en.pdf). **[from docs]** The European University Association's Salzburg Principles describe doctoral candidates as early-stage researchers to be recognised as professionals and set three to four years full-time as the rule: [EUA, Doctoral Education – Taking Salzburg Forward](https://eua.eu/downloads/publications/doctoral%20education%20-%20taking%20salzburg%20forward%20implementation%20and%20new%20challenges.pdf). Germany has two routes: the individual doctorate with one professor and the structured programme with a committee and courses (Part 1 §P1.1).

| | US | UK | Continental Europe (ETH example) |
|---|---|---|---|
| You arrive with | Interests; the advisor is often chosen after arrival | A project and a named supervisor | A position offered by a professor |
| First gate | Qualifying exam / candidacy (years 2–3) | Transfer of status (about month 12) | Aptitude colloquium (within month 12) |
| Who judges at the end | A committee chosen with your advisor | Internal and external examiners | Supervisor, external co-examiner, chair |
| Final exam | Defense: often public talk + questions | Viva: closed, pass/fail | Oral examination, at least one hour |
| Typical length | Five to six years (Stanford's stated average) | Twelve terms at Oxford | Three to four years as the European rule; six-year limit at ETH |
| Your status | Student, paid as RA/TA/fellow | Student, often on a studentship | Often an employee with a contract |

Part 1 §P1.3 turns these handbooks into a dated plan with `milestones.py plan`, and §P1.7 compares the designed length with what graduates actually take.

## 0.4 How an AI PhD differs from the textbook picture

> **Mental model**
>
> ```text
> textbook picture: journal papers ─► monograph thesis ─► academic job
> AI today:         arXiv preprint ─► conference paper ─► thesis = papers + glue ─► industry or academia
>                         ▲                   ▲
>                    compute budget      internships, industry fellowships
> ```
>
> **Model:** An AI PhD is conference-driven, arXiv-first, compute-bound and industry-adjacent.
> **Misconception replaced:** "Research is published slowly in journals and judged mainly by professors."
> **Do now:** Open the thesis's "Relationship to Published Work" page in §0.6 and count how many chapters map to a conference paper.

**Conference-driven.** In most sciences the journal article is the unit of credit. In computer science, the main unit is the paper at a refereed conference. **[from docs]** The Computing Research Association's 1999 best-practice memo on tenure says that for experimentalists conference publication is preferred to journal publication, and that the premier conferences are generally more selective than the premier journals: [CRA, Evaluating Computer Scientists and Engineers for Promotion and Tenure](https://archive.cra.org/reports/tenure_review.html). AI inherited this. The consequence for a PhD is a calendar set by deadlines (NeurIPS, ICML, ICLR, ACL, CVPR), each followed by review, rebuttal and camera-ready. Part 3 covers the cycle with official dates.

**arXiv-first.** **[from docs]** arXiv describes itself as a curated research-sharing platform open to anyone, hosting more than three million articles, and states that material is not peer-reviewed by arXiv: [arXiv, About](https://info.arxiv.org/about/index.html). In AI, a preprint usually appears on arXiv at or before submission, so a result circulates and is built on months before any reviewer accepts it. Two consequences. First, "published" in conversation often means "on arXiv", which is not the same as "accepted". Second, you can read the field's newest work today, free. The [paper library](../paper/README.md) of this tutorial is mostly arXiv preprints.

**Compute-bound.** Many AI questions can only be answered by training models, and training costs GPU time. The thesis you will read states that its character-level language models were trained with 8 GPUs for 5 days (Chapter 1, page 1). The thesis calls them among the largest RNNs to date. Frontier industry runs now use far more, and a group's compute allocation constrains which questions a student can ask (my estimate). You have a DGX Spark and access to rented H100/H200-class GPUs ([Chapter 34](34_brev_cloud_gpus.md)). That is more than the 2013 thesis had and far less than a frontier lab. Part 3 discusses what questions fit that budget.

**Industry-adjacent.** AI PhD students commonly intern at company labs and hold company-funded fellowships (my estimate; Part 1 §P1.5 lists two such fellowships), and most leave for industry. **[from docs]** In the US Survey of Earned Doctorates for 2024, 65.4% of new computer and information sciences doctorates with a definite (non-postdoc) US job commitment were headed to industry or business, and 27.6% to academia; the academic share was 53% in 2004: [NCSES, Doctorate Recipients from U.S. Universities: 2024, post-graduation trends](https://ncses.nsf.gov/pubs/nsf26315/report/postgraduation-trends) and [Table 2-6](https://ncses.nsf.gov/pubs/nsf25349/assets/data-tables/tables/nsf25349-tab002-006.pdf). The adjacency cuts both ways: it funds students and gives them compute, and it pulls research agendas toward what companies need. Part 1 §P1.7 and Part 3 give the numbers.

The thesis in §0.6 shows all four features on one page. Its "Relationship to Published Work" maps chapters 3 to 5 to papers at AISTATS, NIPS (now NeurIPS) and ICML; chapters 6 and 7 to joint work in progress. It then lists fifteen more papers the author co-wrote that are *not* in the thesis, including the 2012 ImageNet paper with Krizhevsky and Hinton. A thesis is a curated argument, not a bibliography.

## 0.5 The three questions this course answers

> **Mental model**
>
> ```text
> What is it?            ─► Part 1  (people, milestones, funding, applications, cost)
> How is it done?        ─► Part 2  (question, literature, proposal, rigour, writing)
>                           Part 3  (the same, in AI: conferences, review, compute, labs)
> How do I do it,        ─► Part 4  (a 24–36-month self-directed programme with gates,
>   without or with one?             and a decision point at month 18)
> ```
>
> **Model:** Part 1 tells you what the institution is; Parts 2–3 teach the craft it certifies; Part 4 turns the craft into your own programme.
> **Misconception replaced:** "I must decide now whether to apply." You decide at a dated point, with evidence (Part 4's month-18 decision).
> **Do now:** Write which of the three questions you most need answered; the reading sheet asks for it.

| Part | Question it answers | The artefact you keep | File |
|---|---|---|---|
| Primer (this page) | What words and stages does doctoral research run on? | A scored thesis statement for a real dissertation | `work/phd/primer/thesis_reading.md` |
| 1 | What is a PhD, who are the people, how is it funded, how do you get in, and is it worth it for you? | A dated milestone plan with your route, funding and opportunity cost | `work/phd/plan.md` |
| 2 | How is doctoral research done, day to day and year to year? | A literature map over the tutorial's paper explainers; proposal and meeting templates | Part 2 |
| 3 | How does research work in AI specifically: venues, review, compute, labs? | A structured review of a real paper; a conference calendar | Part 3 |
| 4 | How do you run a PhD-standard programme yourself, and when do you decide to apply? | A gated 24–36-month plan with evidence checks | Part 4 |

The course links rather than repeats: the research loop ([Chapter 47](47_how_research_works.md)), taste ([48](48_research_taste.md)), reproduction ([49](49_reproducing_papers.md)), public work ([50](50_producing_public_work.md)), your first project ([52](52_your_research_project.md)), and labs ([53](53_path_to_a_research_lab.md)), including [§53.2 on-ramps without a PhD](53_path_to_a_research_lab.md#532-on-ramps-without-a-phd-inspect-the-mechanism) and the [§53.7 roadmap](53_path_to_a_research_lab.md#537-an-eighteen-month-roadmap-with-observable-gates). Standards are [Chapter 64](64_ai_research_as_science.md). This course adds the institution of the doctorate, its standard, and a way to hold yourself to it.

## 0.6 How to read a thesis without reading the thesis

> **Mental model**
>
> ```text
> title page ─► abstract ─► introduction ─► contributions summary ─► "published work" map
>   (who/where/when) (the claim, short) (the story)   (the claim, careful)   (the evidence trail)
>                         skip on the first pass: background chapter, proofs, appendices
> ```
>
> **Model:** A thesis states its argument four times at four lengths; read the short versions first and use the long chapters only to check them.
> **Misconception replaced:** "To understand a thesis you read it front to back."
> **Do now:** Download the PDF below and record its hash before you read a word.

A 100-page thesis takes days to read properly. You do not need that today. Its claim is stated in four places: the abstract (one page), the introduction (a few pages), the conclusion's summary of contributions (one or two pages), and, in theses built from papers, a list mapping chapters to publications. [Chapter 47 §47.2](47_how_research_works.md#472-a-paper-is-an-argument-with-a-navigation-system) teaches the same strategy for papers; a thesis is a longer argument with the same navigation system.

The thesis for this exercise is openly available from its author's university web page. **[from docs]** Ilya Sutskever, *Training Recurrent Neural Networks*, PhD thesis, Graduate Department of Computer Science, University of Toronto, 2013: [ilya_sutskever_phd_thesis.pdf](https://www.cs.utoronto.ca/~ilya/pubs/ilya_sutskever_phd_thesis.pdf). It suits a first reading for three reasons. It is short (about 100 pages), it is directly in this tutorial's lineage (recurrent networks, [Chapter 5 §5.5](05_sequences_before_transformers.md#55-recurrent-neural-networks-rnns); momentum, [Chapter 18 §18.3](18_optimization_deep_dive.md#183-deriving-the-optimizers-block-c)), and it has both an explicit contributions summary (§8.1) and a page mapping chapters to papers.

Fetch it and record what you read. Keep the PDF and your notes under `work/phd/`; downloaded PDFs are not tracked. If `pdftotext` is missing on your machine (it ships in the `poppler-utils` package on Debian/Ubuntu), open the PDF in a browser and use its page numbers instead.

**[run here]** (from the repository root; `D` is your reader download directory)

```bash
D=work/phd/downloads; mkdir -p "$D"
curl -fSL -o "$D/sutskever_2013.pdf" https://www.cs.utoronto.ca/~ilya/pubs/ilya_sutskever_phd_thesis.pdf
sha256sum "$D/sutskever_2013.pdf" | cut -c1-16
pdfinfo "$D/sutskever_2013.pdf" | grep -E '^Pages'
for r in "2 2" "7 8" "9 10" "92 93"; do set -- $r
  printf 'pdf pages %s-%s: %s words; first line: %s\n' $1 $2 \
    "$(pdftotext -f $1 -l $2 "$D/sutskever_2013.pdf" - | wc -w)" \
    "$(pdftotext -f $1 -l $2 "$D/sutskever_2013.pdf" - | grep -m1 -v '^\s*$')"
done
```

**[run here; observed output]**

```text
9fba9ee362887805
Pages:           101
pdf pages 2-2: 219 words; first line: Abstract
pdf pages 7-8: 614 words; first line: 0.1
pdf pages 9-10: 652 words; first line: Chapter 1
pdf pages 92-93: 1003 words; first line: Chapter 8
```

What these four ranges are. PDF page 2 is the abstract. PDF pages 7–8 are §0.1 "Relationship to Published Work". PDF pages 9–10 hold the two-page introduction, Chapter 1 (page 10 also carries the opening of Chapter 2, which you skip). PDF pages 92–93 hold Chapter 8's §8.1 "Summary of Contributions" and the start of §8.2 "Future Directions". The PDF page numbers differ from the printed page numbers because the front matter is numbered in roman numerals: printed page 1 is PDF page 9.

The counts are whole-page `wc -w` counts, including headers and neighbouring sections: the *size of the reading* (roughly 2,500 words, 15–20 careful minutes), not exact section lengths. If your hash prefix differs, the file on the server changed since 2026-10-06; record your hash and read the version you have.

## 0.7 The 60-minute exercise: one thesis, one sentence

> **Mental model**
>
> ```text
> min 0–2    predict the number of contributions
> min 2–8    abstract only ─► sentence A (arm A)
> min 8–40   intro + contributions + published-work map ─► count contributions
> min 40–55  sentence B: one arguable sentence, ≤ 45 words (arm B)
> min 55–60  score A and B for coverage; note who will rescore
> ```
>
> **Model:** A thesis statement is the single arguable claim that the contributions jointly support, not a list of the contributions.
> **Misconception replaced:** "The best summary is the one that mentions everything."
> **Do now:** Run `milestones.py reading` and start the timer.

A **thesis statement**, in the sense used here, is one sentence that (1) states what the work established, (2) is specific enough that a competent stranger could disagree with it, and (3) is supported by the contributions you counted. "This thesis studies RNNs" fails (2). A sentence that lists five results passes (3) but may fail (2): nobody disputes a list. Your job is to find the claim that makes the five results one argument.

Create your sheet:

**[run here]**

```bash
.venv/bin/python code/research/phd/milestones.py reading
```

```text
wrote work/phd/primer/thesis_reading.md
```

**[expected]** Follow the mental-model timeline, filling the sheet as you go: URL, hash prefix and page count (§0.6); arm A after the abstract only; then the introduction, contributions summary and published-work map, counting contributions one line each with their chapter; finally arm B. Rules for both sentences: one sentence, at most 45 words, ending in a full stop. Do not open the solution below until both sentences are written.

**Scoring coverage.** For each contribution you counted, ask: would a reader of my sentence alone know this was part of the work? Count the yes answers. Coverage is *k*/*n*, with *n* your count of contributions. It is a judgement with a variance (see 🔬): rescore after 24 hours without looking, and have a second rater (a friend, or an LLM given only your sentence and §8.1) score it independently.

<details>
<summary>Author's reference sheet (open only after writing both sentences)</summary>

The author's filled sheet is runs/research/reference/phd/primer/thesis_reading.md (local/historical artifact omitted). Summary of it:

- Predicted contributions: 3. Counted: 5 (Chapters 3–7: the RTRBM sequence model; Hessian-free optimisation with structural damping; character-level language modelling; delayed-feedback control; momentum plus careful initialisation).
- Arm A (abstract only, 35 words): *This thesis makes recurrent networks trainable and useful through a new RBM–RNN sequence model, a Hessian-free optimiser for long-range dependencies applied to character-level text and delayed-feedback control, and an initialisation that lets momentum train them.* Coverage 5/5. Arguable? Barely: it is a list.
- Arm B (full read, 39 words): *Recurrent neural networks, widely believed too hard to train on long-range dependencies, can be trained to exploit them, by Hessian-free optimisation with structural damping or by momentum with careful initialisation, and then model text and control a delayed-feedback arm.* Coverage 4/5 (it drops the RTRBM of Chapter 3). Arguable? Yes: it contradicts a published belief that the thesis itself cites.

The reference shows the tension to expect. This abstract already enumerates all five contributions, so arm A can cover them; the full reading adds the *argument*: the field believed RNNs untrainable on long-range dependencies, and the thesis says it was wrong, by two mechanisms. Coverage alone ranks the list higher. You defend the thesis statement in a viva; the list goes on a CV.

</details>

### 🔬 Do: an experiment, end to end

**Question.** Does reading beyond the abstract change the thesis statement you can write, and in which direction?

**Hypothesis and prediction.** Your 🧠 prediction stands: arm B covers more, fewer or the same number of contributions as arm A. Write a second prediction now about *arguability*: will arm B be disputable where arm A is not?

**Design.** One reader (you), one thesis, two arms in a fixed order (A then B). The variable is how much of the thesis you have read. Held fixed: the thesis, the sentence rules (one sentence, at most 45 words), and the scoring rule (coverage against the contributions you counted). The order is forced (you cannot un-read the introduction), which confounds information with practice; name that in your log. The **baseline** is arm A. The **control** for scorer bias is the second rater, who sees only your sentences and the thesis's §8.1, not your arm labels.

**Metric.** Coverage *k*/*n* for each arm; word count for each arm (`wc -w`); and a yes/no "a competent stranger could disagree" judgement per arm, with the disagreement written out.

**Error bar / variance source.** Coverage is a human judgement. Its variance comes from raters. Measure it three ways: your score now, your score after 24 hours without looking at the first, and the second rater's score. Report the range for each arm (for example "A: 4–5/5; B: 3–4/5"). A difference between arms smaller than this range is not a difference.

**Commands.** After filling your reading sheet, run `.venv/bin/python code/research/phd/milestones.py check-reading` (the Build gate below), then count both sentences:

**[run here]**

```bash
grep -E '^(Abstract-only sentence|Thesis statement)' work/phd/primer/thesis_reading.md \
  | sed 's/^[^:]*: //' | while read -r s; do echo "$s" | wc -w; done
```

On the author's reference sheet (the same command with the reference path in place of yours) the output is:

```text
35
39
```

**Results table** (copy into your log):

| Arm | Words | Coverage now | Coverage +24 h | Second rater | Range | Arguable? (with what) |
|---|---|---|---|---|---|---|
| A: abstract only | | | | | | |
| B: full 60 minutes | | | | | | |

**Analysis questions.** Did the contributions you counted match the abstract's enumeration, or did the introduction reveal one the abstract hid? Did arm B lose coverage because you chose an argument over a list? Which contribution did you drop, and is it the one the author treats as least central (look at the order of the introduction)?

**What would change your mind.** If arm B is not more arguable than arm A, the extra 30 minutes bought you nothing for *this* thesis, and for triage you could stop at the abstract. If your three coverage scores for the same sentence differ by two or more, the scoring rule is too vague to support any comparison; rewrite each contribution as a sentence a rater can tick, and rescore.

### 🛠 Build: the artefact

The artefact is your filled reading sheet at `work/phd/primer/thesis_reading.md` (your work goes under `work/phd/`; `milestones.py` refuses to write under `runs/research/reference/`). Add one line to `work/chapters/README.md`: "phd/primer: thesis reading sheet; done when `check-reading` passes."

**Done when** this command prints `PASS`:

**[run here]**

```bash
.venv/bin/python code/research/phd/milestones.py check-reading
```

On a fresh clone, before you do the exercise, it fails:

```text
FAIL (1): work/phd/primer/thesis_reading.md
  - work/phd/primer/thesis_reading.md: not found. Create it with `milestones.py reading`.
```

After a simulated reader filled the sheet on that same fresh clone, it printed `PASS: work/phd/primer/thesis_reading.md`; a byte copy of the author's sheet prints `FAIL (1)` with "this is identical to the author's reference sheet".

The check requires every blank filled; a URL and a 16-hex hash prefix; both sentences to be exactly one sentence of at most 45 words; both coverage scores in the form *k*/*n* with *n* equal to the number of contributions you counted; at least that many numbered contribution lines, each naming its chapter; and a file that is not a copy of the author's reference. It cannot check that your sentences are good. That is what the critique step in 📓 is for.

### 🗣 Speak: explain it out loud

**Two-minute explanation (record it).** Fill the skeleton, then talk for two minutes without notes:

- **Claim:** "A PhD certifies that a person can ____; the thesis is the evidence, and the thesis I read claims ____."
- **Why:** "That claim mattered because, before it, people believed ____."
- **Evidence:** "The thesis supports it with ____ contributions; the strongest is ____ because ____."
- **Caveat:** "My one-sentence version drops ____, and my coverage score ranged from ____ to ____ across raters."

**Whiteboard task.** From memory, draw the US and the UK lifecycles of §0.3 on one page, with the first gate and its month on each. Then label every arrow with who makes the decision.

**Written abstract (150 words, paper voice).** Study this example about the author's measured result, then write your own about yours:

> **Abstract.** We examined whether reading beyond a thesis abstract changes the one-sentence thesis statement a reader writes. One reader read Sutskever's 2013 University of Toronto thesis on training recurrent neural networks, a 101-page PDF. The reader wrote a sentence after the abstract alone, then a second after the introduction, the contributions summary and the published-work map. Both sentences were scored for coverage of the five contributions the reader counted. The abstract-only sentence used 35 words and covered five of five. The full-reading sentence used 39 words and covered four of five, omitting the first sequence model. Only the second stated a claim a competent reader could dispute: that recurrent networks thought untrainable on long-range dependencies can be trained. Coverage was judged by one rater, without a delayed rescore, so its variance is unmeasured. The fixed reading order confounds practice with information. Further readers and theses would test whether this pattern generalises.

**Research-discussion questions** (the senior researcher's follow-ups):

1. "Why should coverage be the metric at all?" *It should not be the only one. Coverage rewards lists; a thesis statement is judged by whether the contributions support one arguable claim. Report coverage and arguability together, and expect them to trade off.*
2. "How do you know your count of five is right?" *I do not, independently. The abstract and §8.1 enumerate the same five items, which is agreement between two parts of the same author's text, not validation. A second reader's independent count would test it.*
3. "What would make this experiment worth running on twenty theses?" *A pre-registered scoring sheet, raters blind to arm, and a randomised order across readers where possible (for example, some readers start from the introduction). Then the practice confound could be estimated rather than named.*

### 📓 Act: the researcher's log

Append an entry to `work/phd/log.md` using [research_log_template.md](../code/research/research_log_template.md). Your work, including the log, goes under `work/phd/`.

```text
Date (include timezone):
Question: does reading beyond the abstract change the thesis statement I can write?
Prediction (written before reading): contributions = ____; arm B coverage vs arm A = more / fewer / same; arm B more arguable = yes / no
Setup: thesis URL ____; sha256 prefix ____; pages ____; minutes per stage ____
Result: arm A ____ words, coverage ____ (range ____); arm B ____ words, coverage ____ (range ____)
Interpretation (observation versus explanation):
Surprise:
Prediction score (met / failed / unresolved, with criterion):
Decision: which Part of the course I read next and why
Next (one action, with a date): ____
```

Score the prediction against what you wrote before reading; do not rewrite it. Then answer three open questions in a line each; each links forward:

1. How did a project that started as "extend RBMs to sequences" end as "momentum works if you initialise well"? How questions change during a thesis is [Part 2](00_phd_research_2_the_craft_of_doctoral_research.md).
2. Which of the five chapters would a 2026 committee accept as a contribution, given what came later (LSTMs at scale, the [seq2seq explainer](../paper/explainers/sutskever_seq2seq_1409.3215.md), the Transformer)? Originality is relative to the literature at the time; [Chapter 48 §48.2](48_research_taste.md#482-ten-case-studies-reconstruct-the-question-not-the-legend) reconstructs questions this way.
3. What does your own one-sentence thesis look like today, and what would its first chapter be? [Part 4](00_phd_research_4_a_self_directed_phd.md) asks you to write it; [Chapter 52](52_your_research_project.md) is where its first project starts.

**Submit for critique.** Use the Day 0 variant in [critique_prompt.md](../code/research/critique_prompt.md), scored against [rubric.md](../code/research/rubric.md) dimensions 1 (claim precision) and 5 (next step). Fill `LOG_ENTRY=work/phd/log.md ABSTRACT=<your 150 words> RESULTS=<your results table> RAW=work/phd/primer/thesis_reading.md` and save the prompt to `work/phd/critique_prompt.txt`. Paste both sentences and ask the critic, as a second rater, to score coverage against §8.1 without seeing your scores. Record the critique and a three-line response (agree / disagree with evidence / next step) in the log.

## When it breaks

| Symptom | Likely cause | What to do |
|---|---|---|
| `curl` saves a small HTML file, not a PDF | The server redirected or blocked the request | Run `file "$D/sutskever_2013.pdf"`; open the URL in a browser and save the PDF by hand |
| `pdftotext: command not found` | poppler-utils is not installed | Read the PDF in a browser; use the printed page numbers (abstract = page ii; Chapter 1 = page 1; §8.1 = page 84) |
| Your hash prefix differs from `9fba9ee362887805` | The hosted file changed since 2026-10-06 | Record your hash; your page numbers may shift; check that page 2 is still the abstract |
| `check-reading` says the statement is not one sentence | A full stop inside it (e.g. "e.g." or "et al.") | Rephrase without internal full stops; the checker counts sentence ends |
| `check-reading` says the coverage denominator is wrong | *n* in "k/n" differs from "Contributions counted" | Count contributions once, then use that same *n* in both coverage lines |
| You counted more than three contributions but the sheet has three lines | The template shows three as an example | Add numbered lines `4. … (ch N)` as needed |
| You cannot find a second rater | Working alone | Use the critique step: an LLM given only the sentence and §8.1; record that the rater was a model |

## Go deeper

| Need | Where | What it adds |
|---|---|---|
| The institution in detail: history, people, milestones, funding, applications, cost | [Part 1](00_phd_research_1_what_a_phd_is.md) | Handbook-sourced timelines and a dated plan of your own |
| How a question becomes a thesis | [Part 2](00_phd_research_2_the_craft_of_doctoral_research.md) | Problem finding, literature mastery, the proposal |
| Reading papers as arguments | [Chapter 47 §47.2](47_how_research_works.md#472-a-paper-is-an-argument-with-a-navigation-system) | The navigation system a thesis also uses |
| Choosing questions worth a thesis | [Chapter 48](48_research_taste.md) | Taste as a portfolio of bets |
| Routes into labs without a PhD | [Chapter 53 §53.2](53_path_to_a_research_lab.md#532-on-ramps-without-a-phd-inspect-the-mechanism) | Fellowships and residencies, with fetched requirements |
| Standards of evidence | [Chapter 64 §64.9](64_ai_research_as_science.md#649-the-researchers-standards) | What "accepted" should mean |

## ✅ Check yourself

1. **What does a doctorate certify, in one sentence?** *That the holder produced original knowledge accepted by experts, and can conceive and carry out such research independently; the thesis is the evidence.*
2. **What is the difference between a qualifying exam and a defense?** *The qualifying exam is an early gate on whether you can do research in the field (it makes you a candidate); the defense examines the finished dissertation at the end.*
3. **Compute the h-index of citation counts [10, 8, 5, 4, 3].** *4: at rank 4 the count is 4 (≥ 4); at rank 5 it is 3 (< 5).*
4. **Why does "it's on arXiv" not mean "it passed peer review"?** *arXiv states that it does not peer-review submissions; a preprint can be posted before or without acceptance at any venue.*
5. **Name the four ways an AI PhD differs from the textbook picture.** *Conference-driven, arXiv-first, compute-bound, industry-adjacent.*
6. **Why is a list of contributions a weak thesis statement?** *Nobody can disagree with a list; a thesis statement is the arguable claim the contributions jointly support.*
7. **Why does the published-work page of the Sutskever thesis list papers that are not in the thesis?** *A thesis is a curated argument; work that does not support its claim (here, the ImageNet paper among others) is related but excluded.*
8. **What is the variance source in the 🔬 experiment, and how is it measured?** *Rater judgement of coverage; measured by a delayed self-rescore and an independent second rater, reported as a range per arm.*

## Sources

Every **[from docs]** fact above links its page inline, first fetched 2026-10-06. The entries below were opened again on 2026-12-08 and still say what this primer reports. Re-read a live page before you act on it.

**Primary sources**

1. Quality Assurance Agency for Higher Education (QAA), *Characteristics Statement: Doctoral Degree* (2020). <https://www.qaa.ac.uk/docs/qaa/quality-code/doctoral-degree-characteristics-statement-2020.pdf>. Accessed 2026-12-08. Supports §0.1 (the quoted "original contribution to knowledge in their subject, field or profession") and §0.3 (the closed oral examination "with two or even three examiners"; the UK doctorate is pass/fail).
2. Hirsch, J. E. (2005). An index to quantify an individual's scientific research output. *Proceedings of the National Academy of Sciences* 102(46):16569–16572. <https://doi.org/10.1073/pnas.0507655102>; preprint arXiv:physics/0508025v5, <https://arxiv.org/abs/physics/0508025>. Accessed 2026-12-08 (arXiv record and Crossref record). Supports §0.2.
3. Computing Research Association, *Evaluating Computer Scientists and Engineers for Promotion and Tenure*, Best Practices Memo (1999). <https://archive.cra.org/reports/tenure_review.html>. Accessed 2026-12-08. Supports §0.4 ("For experimentalists conference publication is preferred to journal publication"; "the premier conferences are generally more selective than the premier journals").
4. arXiv, *About arXiv*. <https://info.arxiv.org/about/index.html>. Accessed 2026-12-08. Supports §0.4 ("a curated research-sharing platform open to anyone"; "more than three million scholarly articles"; "Material is not peer-reviewed by arXiv").
5. National Center for Science and Engineering Statistics (NCSES), *Doctorate Recipients from U.S. Universities: 2024* (NSF 26-315), section "Postgraduation trends", <https://ncses.nsf.gov/pubs/nsf26315/report/postgraduation-trends>; and Survey of Earned Doctorates 2024 data tables (NSF 25-349), Table 2-6, <https://ncses.nsf.gov/pubs/nsf25349/assets/data-tables/tables/nsf25349-tab002-006.pdf>. Accessed 2026-12-08. Supports §0.4 (computer and information sciences, 2024: industry or business 65.4%, academe 27.6%; academe 52.7% in 2004).
6. Sutskever, I. (2013). *Training Recurrent Neural Networks*. PhD thesis, Graduate Department of Computer Science, University of Toronto. <https://www.cs.utoronto.ca/~ilya/pubs/ilya_sutskever_phd_thesis.pdf>. Fetched 2026-10-06 (SHA-256 prefix `9fba9ee362887805`, 101 pages); not downloaded again on 2026-12-08. Supports §0.1, §0.4, §0.6 and §0.7.

**Secondary sources to expand with**

- Phillips, E. M., and Pugh, D. S. *How to Get a PhD: A Handbook for Students and Their Supervisors*. Open University Press. A UK-centred account of the process.
- Feibelman, P. J. *A PhD Is Not Enough! A Guide to Survival in Science*. Basic Books. Career stages after the degree.
- Council of Graduate Schools, *Ph.D. Completion Project* reports (Part 1 §P1.7 cites one). Completion and attrition data.

**Unverified claims**

- The Stanford, Oxford, ETH Zurich and EUA pages cited in §0.3 were fetched on 2026-10-06 and were not opened again on 2026-12-08. Treat the months and term numbers in §0.3 as dated readings of those pages.

Next: [PhD research 1: What a PhD is →](00_phd_research_1_what_a_phd_is.md)
