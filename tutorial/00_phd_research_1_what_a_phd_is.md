# PhD research 1: What a PhD is

> **Level:** 101–201. PhD research course, Part 1 of 5. Assumes the [Day 0 primer: What a PhD is, in 90 minutes](00_primer_phd_research.md) and [Chapter 47](47_how_research_works.md). [Chapter 53](53_path_to_a_research_lab.md) is useful but not required.
> **Goal:** Explain what the research doctorate certifies and who the people in it are; turn a real handbook into a dated plan; compare funding with real numbers; draft a statement of purpose and an advisor email; and decide, with official data on time, attrition, money and mental health, whether a PhD is right for you now.
> **Code:** [milestones.py](../code/research/phd/milestones.py) (`plan`, `check`, `simulate`, `calibrate`), [statement of purpose template](../code/research/phd/templates/statement_of_purpose.md), [advisor email template](../code/research/phd/templates/advisor_email.md), [tests](../code/research/phd/test_phd_1.py), [notes](../code/research/phd/README.md).
> **Time:** Two to three sessions of about two hours: §P1.1–P1.4 in the first, §P1.5–P1.7 and the experiment in the second, the plan and templates in the third.

The primer gave you the vocabulary and one thesis. This part treats the doctorate as an institution: a set of people, rules, gates, money and outcomes that you can inspect the way you would inspect a codebase. Every rule and every number about programmes and outcomes comes from an official page or a dataset, with the link. Where the course gives judgement instead of fact, it says **(my estimate)**.

Why this matters if you never enrol: Part 4 borrows the doctorate's structure (gates, reviews, a committee, a thesis) because it solves real problems (drift, isolation, unexamined claims), and you cannot borrow a structure you have not read.

Labels: **[from docs]** facts were fetched on 2026-10-06 from the linked page; handbooks are revised every year, so re-read the live page for your cycle. **[run here]** commands ran on the x86 laptop; their output is pasted unedited. **[expected]** steps are yours to carry out. Your work goes under `work/phd/`; the author's filled plan is at runs/research/reference/phd/part1/plan.md (local/historical artifact omitted), and the checker refuses a byte copy of it.

### 🧠 Think: the question behind this chapter

The question is: **how long does a PhD actually take, and why is the official number different from the handbook number**? Departments publish a *normative* length (the length a programme is designed for). National surveys publish a *median* (what graduates actually took). Students plan by the first and live the second. The gap is where the cost of a PhD hides.

Who asked it: the Council of Graduate Schools' PhD Completion Project (completion and attrition at about 30 US universities) and the NSF's Survey of Earned Doctorates (2024) (how long every new US doctorate took). Both appear in §P1.7. Like Sutskever's Chapter 7, you will test a belief by measuring it.

What was believed before: probably that a PhD takes as long as the brochure says, with some people being slow. The alternative is that delay is structural: each gate has some probability of slipping, slips add up, and few people finish on the planned date.

**Prediction: ____ (write it in your log before continuing).** Write two numbers. (1) The median time from entering a US computer-science doctoral programme to the degree, in years. (2) The percentage of students who finish on or before the programme's normative date, under a model in which each milestone sometimes slips.

## P1.1 History and purpose: a licence to do independent research

> **Mental model**
>
> ```text
> 1810 Berlin: teaching + research in one institution (Humboldt)
>    └─► research doctorate = proof you can add to knowledge, under examination
>          ├─ 1861 US: first PhDs (Yale) → later: coursework + qualifying gate + committee
>          ├─ UK: research from day one, probation, viva (pass/fail)
>          └─ continental Europe: employed early-stage researcher, 3–4 years as the rule
> ```
>
> **Model:** The research doctorate certifies one ability, adding examined knowledge to a field, and each country wraps that certificate in different machinery.
> **Misconception replaced:** "A PhD is the top rung of a teaching ladder (bachelor's, master's, doctorate)." It is a different kind of degree: the first step of a research career.
> **Do now:** Write one sentence saying which country's machinery you are most likely to enter, and why.

**Where the research doctorate came from.** **[from docs]** The Stanford Encyclopedia of Philosophy's entry on Wilhelm von Humboldt credits his idea of combining teaching and research in one institution with guiding the founding of the University of Berlin in 1810, and says its structures became the model for the modern university in most Western countries: [SEP, Wilhelm von Humboldt](https://plato.stanford.edu/entries/wilhelm-humboldt/). This **Humboldtian model** is the idea that a university is where knowledge is made, not only passed on, and that students learn by taking part in making it. The research doctorate is its certificate: evidence that a person has made some.

The United States imported the degree in the nineteenth century. **[from docs]** Yale's Graduate School of Arts and Sciences states that at its 1861 Commencement Yale awarded three PhD degrees, the first in the United States: [Yale GSAS, mission and history](https://gsas.yale.edu/about/mission-history).

**What the degree certifies today.** The primer quoted the QAA (an original contribution to knowledge) and ETH Zurich (the ability to conduct high-quality research). **[from docs]** The European University Association's Salzburg Principles (2005) put it as a career stage: the core of doctoral training is the advancement of knowledge through original research, doctoral candidates are early-stage researchers who should be recognised as professionals with commensurate rights, and doctoral education is the first step in a research career: [EUA, Doctoral Education – Taking Salzburg Forward](https://eua.eu/downloads/publications/doctoral%20education%20-%20taking%20salzburg%20forward%20implementation%20and%20new%20challenges.pdf).

Put together: a doctorate is a **licence to do independent research**. Not a legal licence (anyone may do research, and Part 4 is built on that fact), but a credential that tells other researchers, employers and funders that examiners have checked your ability. That is why it is required for some jobs (faculty posts; some research-scientist roles) and irrelevant for others (my estimate; §P1.7 cites one lab).

**Variants by country.** The certificate is the same; the machinery differs. The primer's [§0.3](00_primer_phd_research.md#03-the-lifecycle-on-one-page) compares the US (Stanford: five to six years on average), UK (Oxford: twelve terms; viva with an external examiner, pass/fail) and Swiss (ETH: hired as an employee; exam within six years) lifecycles, and the EUA sets three to four years full-time as the European rule; §P1.3 reads seven handbooks in detail. Cambridge CST expects submission during the fourth year, and most scholarships end after nine terms ([Cambridge CST research student guide 2025–26](https://www.cst.cam.ac.uk/files/cpgs_guide_2025-26.pdf)). Germany adds a distinction the others lack:

| System | Structure | Length (from the cited pages) | Status of the candidate | Sources [from docs] |
|---|---|---|---|---|
| Germany | Individual: one professor supervises, few formal requirements. Structured: a team of advisors or thesis committee and a curriculum of courses | DAAD: individual usually 3 to 5 years, structured 3 to 4; Research in Germany (edited by DAAD): individual five to six years (followed by over three quarters of doctoral students), structured three to five | Not stated on the fetched pages | [DAAD](https://www.daad.de/en/studying-in-germany/phd-studies-research/ways-to-your-phd/), [Research in Germany](https://www.research-in-germany.org/your-goal/phd/two-ways-to-get-your-phd.html) |

Two DAAD-edited pages disagree about the German lengths. When official sources disagree, report both and the range, not the convenient one.

For planning: a US PhD includes coursework a UK student is often expected to bring from a master's (my estimate), while a UK or Swiss PhD expects you to arrive with a project and a supervisor. For a self-taught applicant, that decides which evidence you need first (§P1.6).

## P1.2 The people, and what each of them wants

> **Mental model**
>
> ```text
>                 funders (NSF, UKRI, companies) ── money + rules ──┐
>                                                                    ▼
> department ── gates, TA jobs ──► YOU ◄── project, RA pay, letters ── advisor (PI)
>      ▲                           ▲  ▲                                   │
>      └── committee: approves ────┘  └── lab: postdocs, senior students, cohort
> ```
>
> **Model:** Every person in a PhD controls one resource you need and has an incentive of their own; most friction is incentives that do not line up.
> **Misconception replaced:** "My advisor's job is to help me, so what is good for me is what they will want."
> **Do now:** For one real research group you might join, write what its PI's next grant or paper needs from a student.

A PhD is a small economy. Map it before you enter it, the way you would read the module graph of an unfamiliar codebase before editing it.

| Person | Controls | Wants (my estimate, except where cited) | What you should ask them for |
|---|---|---|---|
| **Advisor** (US) / **supervisor** (UK) | Your project, often your pay (as an RA), your letters, the date they say you are ready | Results that advance the group's agenda and grants; students who become independent and do well afterwards; for junior faculty, a record that earns tenure | Scheduled meetings, written feedback on drafts, introductions, an honest view of your progress |
| **Committee** (US) / **examiners** (UK) | The proposal, the defense, sometimes the qualifying exam | A defensible standard at modest cost to their own time | Early agreement on scope, so the defense is not the first time they see it |
| **Lab** (postdocs, senior students) | Daily know-how, code, compute queue etiquette | Collaborators who save them time; co-authorship | The "how we actually do things here" that no handbook writes down |
| **Cohort** (students who started with you) | Nothing formal; a great deal informally | Company, study partners, shared information | Reading groups, mock exams, honest comparisons |
| **Department** | Course requirements, qualifying exams, the funding guarantee, TA assignments | Students who finish in normative time, rankings, teaching coverage | Written funding terms; the handbook; an ombudsperson when things go wrong |
| **Funders** (government, foundations, companies) | Fellowships and grants, with eligibility rules | Research aligned with their mission; reportable outcomes | The freedom a fellowship gives (it pays you, not your advisor's grant) |

Four relationships deserve detail.

**Advisor and money.** In the US, many students are paid as a **research assistant (RA)** from the advisor's grant. **[from docs]** Stanford Computer Science describes a 50% research assistantship as 20 hours a week that covers the 8–10 unit tuition rate and pays a salary: [Stanford CS, PhD research assistantship](https://www.cs.stanford.edu/phd-research-assistantship). A **grant** is money awarded to a PI for a specific project. When your salary is on a grant, your time is partly committed to that project's deliverables. That is not sinister; it is the contract. It does mean that "what my thesis needs" and "what the grant reports need" can diverge, and you should know which one pays you (§P1.5).

**Advisor seniority and tenure** (my estimate). A junior professor, still before tenure, tends to have more time, more urgency and less money; their students' papers are part of their tenure record, which aligns incentives and adds pressure. A senior professor tends to have more money, more students and less time. Ask current students which one you would actually get.

**The committee's time.** Committee members are judging your work in addition to their own jobs. They want to see a proposal that defines "done" so the defense holds no surprises. The proposal in Part 2 is, among other things, a contract with them.

For a self-directed reader, every row has a weaker substitute in Part 4: a mentor network (no salary, so no obligation), public review (no binding verdict), a reading group. Knowing what each original provides tells you what its substitute must replace.

## P1.3 Milestones and timelines, read from real handbooks

> **Mental model**
>
> ```text
> handbook sentence                     → milestone row
> "By spring quarter of the third year,  → quals | due month 33 | gate: passed | source: bulletin URL
>  a student should pass a Qualifying
>  Examination"
> ```
>
> **Model:** A programme handbook is a specification; each milestone is a deadline with a deliverable and a pass condition, and you can compile it into a dated plan.
> **Misconception replaced:** "The milestones are formalities; the real work is research." Each milestone is a point where the programme can stop you.
> **Do now:** Open one handbook below and find the sentence that defines its first gate; copy the sentence and its month into your log.

A **handbook** (or "degree requirements", "regulations", "student guide") is the document a department publishes to say what you must do and by when. It is the closest thing a PhD has to a specification. Read it before you apply, not after.

Seven real programmes, side by side. Everything in the table is **[from docs]**, fetched on 2026-10-06 from the page linked in the first column; "—" means the fetched page did not say.

| Programme | Coursework | First gate | Proposal | Formal reviews | Final committee / examiners | Length |
|---|---|---|---|---|---|---|
| [Stanford CS](https://bulletin.stanford.edu/programs/CS-PHD) ([milestones](https://www.cs.stanford.edu/phd-milestones-progress-guidelines)) | 135 units; breadth in three of four areas by spring of year 2 | Candidacy by end of year 2; qualifying exam by spring of year 3, two attempts | By spring of year 4 | Annual Progress Reviews in years 2, 3 and 4 | Reading committee: advisor + at least two readers; oral exam: at least five members | Five to six years on average ([requirements](https://www.cs.stanford.edu/phd-program-requirements)) |
| [CMU Machine Learning](https://ml.cmu.edu/current-students/mld-doctoral-student-handbook-f24.pdf) ([requirements](https://ml.cmu.edu/current-students/phd-requirements)) | Seven 12-unit courses (84 units); speaking and writing skills; two TA semesters | Coursework, skills and TA requirement by end of year 3 | Third or fourth year; at most 15 pages; public talk of at least two hours including the examination | The whole faculty reviews every doctoral student every fall and spring | At least four members including the adviser and one external | Dissertation and defense by end of year 5; five funded years |
| [Berkeley EECS](https://eecs.berkeley.edu/book/phd/exam-prep/) ([quals](https://eecs.berkeley.edu/book/phd/quals/), [review](https://eecs.berkeley.edu/book/phd/review/)) | 12+ major units (GPA ≥ 3.5), 6+ minor units, three breadth courses | Preliminary oral exam by the third semester, two attempts; qualifying exam within six semesters | 99% choose the qualifying-exam format that is a thesis proposal and defence | Spring review for every student; fall review for first-years | Quals: at least four members, one from outside EECS | — (a "5.5–6 years" figure appeared only in search snippets: unverified) |
| [MIT EECS](https://www.eecs.mit.edu/wp-content/uploads/2025/04/Academic-Milestones-for-PhD-in-EECS-Apr-24-2025.pdf) ([road to the PhD](https://www.eecs.mit.edu/academics/graduate-programs/materials-and-forms-for-graduate-students/phd-academic-progress-i)) | "Relatively minimal": four TQE subjects, two minor subjects, two professional-perspective requirements | TQE complete in five terms; SM thesis by end of term 4; RQE applied for in term 5 | End of term 8 | Thesis committee convened every year | — | — |
| [Oxford CS DPhil](https://www.cs.ox.ac.uk/teaching/dphil/) | — | Transfer of Status: application in term 4 (literature review + proposal + interview) | Part of transfer | Confirmation of Status by term 9: oral exam with two assessors | Viva (see QAA) | Twelve terms |
| [Cambridge CST](https://www.cst.cam.ac.uk/files/cpgs_guide_2025-26.pdf) | — | First-year report (at most 10,000 words) and viva with two assessors; PhD registration then backdated | — | Second-year report (2,000–4,000 words) | Viva | PhD expected "substantially completed by the end of the third year"; submission during the fourth |
| [ETH Zurich](https://ethz.ch/content/dam/ethz/main/eth-zurich/organisation/rechtssammlung/340.31en.pdf) ([provisions](https://ethz.ch/content/dam/ethz/main/eth-zurich/organisation/rechtssammlung/340.311en.pdf)) | At least 12 ECTS of doctoral studies, including ethics | Aptitude colloquium within twelve months; one retry within three months | The doctoral plan (research objectives, teaching and other duties) | Written progress report and status conversation at least yearly | Chair, supervisor and at least one external co-examiner | Exam within six years of provisional admission |

Read across the rows and four kinds of milestone appear in every system:

1. **Coursework** builds breadth. In the US it is substantial (Stanford requires 135 units, CMU MLD seven courses). In the UK and at ETH it is light (ETH: 12 ECTS) or absent, presumably because the programme assumes a master's-level background (my estimate).
2. **The probation gate** decides whether you continue: qualifying exams and candidacy (US), transfer of status or a first-year report (UK), the aptitude colloquium (ETH). Its content varies: Berkeley's preliminary exam is oral; Oxford's transfer is a literature review, a proposal and an interview; ETH's colloquium discusses your plan. Failing it has consequences. **[from docs]** Berkeley says students who cannot pass the preliminary exam are ineligible to continue: [Berkeley EECS, prelim](https://eecs.berkeley.edu/book/phd/exam-prep/). ETH says that missing its colloquium deadline means no second attempt and dematriculation: [ETH, doctoral plan and aptitude colloquium](https://ethz.ch/students/en/doctorate/doktoratsplan.html).
3. **The proposal** fixes the thesis question and the remaining work with the committee. It sits around the middle (Stanford: year 4; MIT: term 8; Oxford: part of transfer in year 2).
4. **Reviews, then the thesis and the oral exam.** Reviews range from a yearly form and a 20-minute meeting (Berkeley) to the whole faculty discussing every student each semester (CMU MLD). The oral exam is where the "independent" part of the certificate is tested in person.

**Committees and examiners.** In the US you assemble a committee with your advisor; the advisor is usually on it (at Berkeley the advisor chairs the dissertation committee but may not chair the qualifying exam). In the UK the final judges are examiners, at least one external, and Oxford's confirmation assessors may not include your supervisors. At the Max Planck research school for intelligent systems, **[from docs]** a thesis advisory committee of three or more members, spanning at least two partner institutions, is agreed within the first six to nine months and meets at least three times: [IMPRS-IS, thesis advisory committee](https://imprs.is.mpg.de/tac). The design principle is the same everywhere: someone other than your supervisor must agree that your work meets the standard.

**Part-time study.** **[from docs]** Edinburgh's Informatics PhD is 36 months full-time; its regulations set "between 48 and 72 months" part-time, and a part-time PhD in another Edinburgh programme has a prescribed period of 72 months: [Edinburgh DRPS, Informatics PhD](https://www.drps.ed.ac.uk/24-25/dpt/prphdinfmtbf.htm), [Edinburgh DRPS, part-time PhD](https://www.drps.ed.ac.uk/26-27/dpt/prphdsctst1p.htm). That 36-to-72 ratio is why `milestones.py --part-time` doubles post-start durations. Not every programme offers it: **[from docs]** CMU's Machine Learning PhD is a full-time, in-person commitment and is not offered online or part-time: [CMU MLD PhD](https://www.ml.cmu.edu/academics/machine-learning-phd.html).

**From handbook to plan.** `milestones.py` encodes three archetypes compiled from these pages: `us-cs` (Stanford's gates with CMU MLD's five-year length), `uk-dphil` (Oxford's terms and status changes, with the QAA's viva) and `eu-ch` (the ETH ordinance). Every row carries the URL its timing came from, or "(my estimate)" where no fetched page gave a month (for example, when to shortlist programmes). `milestones.py styles` lists the three with every source URL.

Two design decisions are worth copying into any hand-made plan. The planner stores **month offsets, not dates** ("month 33 after start"), so changing the start date moves every row together; month ends clamp (31 January plus one month is 28 or 29 February), which the tests check. And the **application year** is part of the plan as negative months: shortlisting, letters, the GRFP and applications fall nine to fifteen months before you start.

The generated timeline for a September 2027 start is in the 🛠 block. Read its dates as deadlines you would be held to, then compare them with what graduates actually take (§P1.7).

## P1.4 What a dissertation is

> **Mental model**
>
> ```text
> monograph:     one question ─► chapters that build one argument ─► conclusion
> three papers:  intro (the thesis) ─► paper 1 ─► paper 2 ─► paper 3 ─► conclusion (what they add up to)
>                       ▲ framing text written last; papers usually already peer-reviewed
> ```
>
> **Model:** A dissertation is an argument for one thesis, built either as a single book or as papers joined by framing chapters; either way the framing is what makes it a thesis.
> **Misconception replaced:** "A thesis by papers is just the papers stapled together." Regulations forbid exactly that.
> **Do now:** Open the Sutskever thesis's "Relationship to Published Work" page again and mark which chapters are papers and which are not.

**Contribution and originality.** The **contribution** is what your work adds to the field: a method, a result, a dataset, a proof, a refutation. **Originality** means that nobody had established it before, judged against the literature at the time you did the work. The examiners' question is whether the contribution is original, significant enough to merit a doctorate, and yours. Chapter 47's [§47.3](47_how_research_works.md#473-hypotheses-that-can-lose) on hypotheses that can lose applies: a contribution is a claim that could have turned out false.

The UK QAA's statement shows how broadly "original contribution" is read: original research, or the original application of existing knowledge or understanding (the primer quotes it). That breadth matters for AI, where many strong theses apply known methods to a new problem in a way that changes what the field believes.

**Two forms.** A **monograph** is a book-length document written for the degree, with one argument across all its chapters. A **thesis by papers** (also called cumulative, compilation, or article-based) consists of published or publishable papers, framed by an introduction and a conclusion that state the single thesis they jointly support. In AI the papers model dominates in practice, because students publish at conferences throughout the PhD (Part 3).

**[from docs]** ETH Zurich lets the doctoral student decide between a monograph and a cumulative thesis with the supervisor's consent, and says that a succession of already-published articles in the publishers' various layouts is not permitted: [ETH, doctoral thesis and examination](https://ethz.ch/students/en/doctorate/doctoral-thesis-examination.html). Its implementation provisions allow published or submitted manuscripts to be merged in a suitable framework text with an introduction and summary: [RSETHZ 340.311](https://ethz.ch/content/dam/ethz/main/eth-zurich/organisation/rechtssammlung/340.311en.pdf). A department can set a minimum: **[from docs]** ETH's mechanical and process engineering department requires at least two first-author publications published or accepted in peer-reviewed journals for a cumulative thesis: [ETH D-MAVT, cumulative thesis](https://mavt.ethz.ch/doctoral-studies/doctoral-examination/cumulative-thesis.html). In the UK, **[from docs]** the QAA lists doctorates by publication (retrospective, or prospective/concurrent) as one of three forms: [QAA statement](https://www.qaa.ac.uk/docs/qaa/quality-code/doctoral-degree-characteristics-statement-2020.pdf). "Three papers" is a common informal description, not a rule found in these regulations; requirements are set by each institution.

**Two real examples, read for structure.** The primer's thesis, **[from docs]** [Sutskever (Toronto, 2013)](https://www.cs.utoronto.ca/~ilya/pubs/ilya_sutskever_phd_thesis.pdf), maps Chapter 3 to three publications (a master's thesis, an AISTATS paper and a NIPS paper), Chapter 4 to an ICML paper, Chapter 5 to another ICML paper, and Chapters 6 and 7 to joint work; it then lists fifteen related papers left out. Its introduction is the framing: it tells the story of how the projects led into one another and ends with the chapter that overturned the beliefs that had motivated the earlier ones. **[from docs]** [Karpathy (Stanford, 2016)](https://cs.stanford.edu/people/karpathy/main.pdf), *Connecting Images and Natural Language*, does the same in its §1.3 "Contributions and Outline": each chapter is "based primarily on" a named paper, with co-authorship stated. Its signature page shows the Stanford reading committee in practice: a primary adviser and two further readers each certify that the dissertation is "fully adequate in scope and quality", matching the bulletin's "advisor plus at least two readers".

**[run here]** Check the second example yourself (the PDF is about 15 MB; keep it outside the repository):

```bash
D=work/phd/downloads; mkdir -p "$D"; curl -fSL -o "$D/karpathy_2016.pdf" https://cs.stanford.edu/people/karpathy/main.pdf
pdfinfo "$D/karpathy_2016.pdf" | grep -E '^Pages'
pdftotext "$D/karpathy_2016.pdf" - | grep -c 'fully adequate'
```

**[run here; observed output]**

```text
Pages:           95
3
```

Three certifications, one per reader: the count confirms structure, not quality.

**What examiners check** (my estimate, consistent with the regulations above). Is there one thesis, stated early, that the chapters support? Is each contribution original against the literature of its time, and is the candidate's own share clear where work was co-authored? Is the evidence adequate for each claim, with limitations stated? Can the candidate defend it in person, including questions outside the papers? The dissertation exists to make an original, independent contribution checkable by people who did not watch you do it; Part 2 treats it as a written artefact.

**What this means for a self-directed reader.** A thesis by papers is the format you can reproduce outside a programme: three connected pieces of public work (Chapter 52's project, a reproduction from Chapter 49, a contribution from Chapter 51) and a framing essay that states what they add up to. Part 4 builds exactly that. What you cannot reproduce alone is the examination; Part 4's substitutes for it are public review and a public talk.

## P1.5 Funding: who pays you controls your time

> **Mental model**
>
> ```text
> source            pays           in return you        your freedom over topic
> fellowship   ──► you         ──► (mostly) nothing    ██████████ high
> RA (grant)   ──► you via PI  ──► grant's project     ██████░░░░ medium
> TA           ──► you via dept──► teaching hours      ████████░░ high topic, less time
> studentship / employment (UK, EU) ──► the project or contract you were hired for
> ```
>
> **Model:** The source of your stipend decides who can make claims on your hours.
> **Misconception replaced:** "PhD students pay tuition like other students." In CS and AI, admitted PhD students are usually paid.
> **Do now:** Find your target programme's funding page and write down the stipend, the months it covers, and whether summers are included.

In CS and AI, a funded PhD means two things: your tuition is covered, and you receive a **stipend** (a living allowance, usually below a salary). Unfunded CS PhDs exist but are uncommon at research universities; treat an unfunded offer as a warning (my estimate).

**US departmental support.** **[from docs]** Berkeley EECS states that all incoming students to its doctoral programmes are offered support: [Berkeley EECS graduate FAQ](https://eecs.berkeley.edu/academics/graduate/faq-3/). CMU's Computer Science Department offers all admitted PhD students comprehensive support (stipend, tuition, university fees and health insurance), the same for domestic and international students: [CMU CSD doctoral admissions](https://www.csd.cs.cmu.edu/academics/doctoral/admissions). MIT EECS says support comes as a fellowship, RA or TA covering full tuition, a monthly living stipend and medical insurance: [MIT EECS funding](https://www.eecs.mit.edu/academics/graduate-programs/funding/).

Two departments publish numbers. **[from docs]** CMU's Machine Learning Department: in academic year 2026–2027 the base stipend is $3,650 per month, plus $365 per month per dependent, with tuition, fees and individual health insurance covered: [CMU MLD incoming PhD student information](https://ml.cmu.edu/current-students/incoming-phd-student-information). The University of Washington's Allen School: currently $3,855 per month or $34,695 for the nine-month academic year, with three years of support guaranteed, and the guarantee does not cover summers: [UW Allen School program funding](https://visitdays.cs.washington.edu/program-funding/). Read the second one twice. "Guaranteed for three years, nine months a year" means summers and years four onward depend on your advisor's grants, internships or fellowships.

**Fellowships** pay you directly and move with you, which gives you freedom to choose (or change) an advisor whose grants do not cover your topic. All figures **[from docs]**, fetched 2026-10-06:

| Fellowship | Amount and length | Who can apply | Timing | Source |
|---|---|---|---|---|
| NSF Graduate Research Fellowship (GRFP) | $37,000 stipend plus $16,000 cost-of-education allowance to the institution per year, for three years of support within a five-year period; no service requirement | US citizens, nationals and permanent residents; seniors, graduates not yet enrolled, and first-year graduate students only (second-year students are no longer eligible) | Computer science deadline October 20, 2026; about 1,500 awards estimated, down from "up to 2,300" in the 2024 solicitation | [NSF GRFP](https://www.nsf.gov/funding/initiatives/grfp), [solicitation NSF 26-526](https://www.nsf.gov/funding/opportunities/grfp-nsf-graduate-research-fellowship-program/nsf26-526/solicitation), [NSF 24-591](https://www.nsf.gov/funding/opportunities/grfp-nsf-graduate-research-fellowship-program/nsf24-591/solicitation) |
| Hertz Fellowship | Up to $250,000: a $38,000 nine-month stipend plus tuition equivalent, renewable up to five years | Citizens or permanent residents enrolled as first- or second-year PhD students in fall 2027, in applied sciences, mathematics or engineering | Applications close October 30, 2026 | [Benefits](https://www.hertzfoundation.org/hertz-fellowship/fellowship-benefits/), [who can apply](https://www.hertzfoundation.org/hertz-fellowship/who-can-apply/) |
| DOE Computational Science Graduate Fellowship | $45,000 yearly stipend, tuition and fees, $1,000 professional development allowance; up to four years; a 12-week practicum at a DOE laboratory | US citizens or permanent residents; seniors, master's students, first-year graduate students | Deadline not stated on the fetched page (unverified) | [Benefits](https://www.krellinst.org/csgf/about-doe-csgf/benefits-opportunities), [eligibility](https://www.krellinst.org/csgf/about-doe-csgf/eligibility-program-requirements) |
| NDSEG (US Department of Defense) | $43,200 a year; three-year fellowship | US citizens or nationals | FY2027 window August 3 to October 30, 2026 | [NDSEG](https://ndseg.sysplus.com/), [stipends](https://ndseg.sysplus.com/NDSEG/fellows/Stipends-Travel) |
| Google PhD Fellowship | US/Canada: US $85,000 a year for up to two years, toward tuition, fees, living costs, travel and equipment | Students must be **nominated by their university** (up to four per university in US/Canada); direct applications are not accepted | 2026 cycle ran March 5 to April 30, 2026 | [Google Research PhD Fellowship](https://research.google/programs-and-events/phd-fellowship/) |
| NVIDIA Graduate Fellowship | Up to $60,000 for a nine-month award year; an in-person internship precedes the award year | PhD students who have completed their first year; apply directly with proposal, CV and letters | Deadline October 30, 2026 | [NVIDIA Graduate Fellowships](https://research.nvidia.com/graduate-fellowships) |

Three patterns. The large US government fellowships are closed to non-citizens, so international applicants rely on departmental and company support. Timing is early: the GRFP closes about seven weeks before most December admission deadlines. Company fellowships mostly start after the first year, some by nomination only, so they reward students already enrolled.

**UK studentships.** **[from docs]** UK Research and Innovation sets a minimum doctoral stipend: £20,780 (£22,780 with London weighting) for 2025 to September 2026, rising to £21,805 (£23,805 London) from 1 October 2026; it covers fees up to the home rate (minimum £5,238 for 2026–27), and does not pay for visas or the immigration health surcharge: [UKRI, get a studentship](https://www.ukri.org/what-we-do/developing-people-and-skills/find-studentships-and-doctoral-training/get-a-studentship-to-fund-your-doctorate/). Many UKRI-funded places are in **Centres for Doctoral Training (CDTs)**: **[from docs]** EPSRC describes them as cohort-based doctoral education on a four-year doctorate, with an average cohort of ten students a year: [EPSRC CDT call](https://www.ukri.org/opportunity/epsrc-centres-for-doctoral-training/). A "home rate" fee cap means international students may need extra funding.

**European employment.** In several European systems a doctoral candidate is an employee. **[from docs]** ETH Zurich's computer science department says admitted students receive an employment contract together with provisional admission: [ETH D-INFK application and admission](https://inf.ethz.ch/doctorate/doctoral-study-program/application-and-admission.html). The EU's Marie Skłodowska-Curie Doctoral Networks recruit researchers of any nationality, for 3 to 36 months (up to 48 in joint doctorates), and the MSCA financial guide requires an employment contract or equivalent: [MSCA Doctoral Networks](https://marie-sklodowska-curie-actions.ec.europa.eu/actions/doctoral-networks), [MSCA financial guide](https://ec.europa.eu/info/funding-tenders/opportunities/docs/2021-2027/horizon/guidance/horizon-msca-financial-guide_en.pdf). For AI specifically, **[from docs]** the ELLIS PhD Program offers co-supervision across two European countries with a six-month exchange, one central application to many institutions, and a deadline of 31 October 2026 for 2027; it is a meta-programme that does not itself fund students, whose PhD is funded through the advisors' resources: [ELLIS PhD & Postdoc](https://ellis.eu/research/phd-postdoc), [FAQ](https://ellis.eu/research/phd-postdoc/phd-postdoc-faq).

## P1.6 How applications work

> **Mental model**
>
> ```text
> Sep–Oct  fellowships (GRFP Oct 20) · ask letter writers · shortlist advisors
> Nov–Dec  applications due (CMU Nov 18 early / Dec 9; MIT Dec 1; Stanford Dec 8; UW Dec 15)
> Jan–Mar  interviews, visit days · decisions (Stanford: Feb; Berkeley: by Apr 1)
> Apr–May  accept one offer, in writing, with funding terms · Sep: start
> ```
>
> **Model:** An application is a bet a committee makes on your future research, placed with three kinds of evidence: what you did, who vouches for it, and whether the department has someone who wants to supervise it.
> **Misconception replaced:** "Grades and test scores get you in." At the programmes cited here the GRE is not used, or optional.
> **Do now:** For one programme, list its deadline, essay prompts, number of letters, and its stated policy on contacting faculty.

**The materials.** All **[from docs]** for the 2026–27 cycle (entry in 2027):

| Programme | Deadline | Letters | Essays | GRE | Contacting faculty first |
|---|---|---|---|---|---|
| [Stanford CS](https://www.cs.stanford.edu/admissions/graduate-application-checklists) ([deadlines](https://www.cs.stanford.edu/admissions-graduate-application-deadlines)) | December 8, 2026; decisions February 2027 | Three (at least two academic) | Statement of purpose, at most two pages | Not required and not considered | No guidance on the fetched pages |
| [CMU SCS](https://www.cs.cmu.edu/education/graduate-admissions) / [CSD](https://www.csd.cs.cmu.edu/academics/doctoral/admissions) | Early November 18, final December 9, 2026 | Three (up to five) | A one- or two-page statement of purpose | Set per programme; optional for CSD | Not expected; matching to advisors happens after admission (CSD) |
| [MIT EECS](https://www.eecs.mit.edu/academics/graduate-programs/admission-process/graduate-admissions-faqs/) | December 1 | Three | Two essays: "Research Activities and Goals" and "Academic and Intellectual Journey" | Not used | No guidance on the fetched page |
| [Berkeley EECS](https://eecs.berkeley.edu/academics/graduate/faq-3/) | Not on the fetched FAQ | At least three | Statements (see Berkeley Graduate Division below) | No longer required nor accepted | "you do not need to contact faculty or establish an advisor in order to apply" |
| [UW Allen School](https://cs.washington.edu/academics/phd/admissions/faq) | December 15 | (see page) | Statement of purpose | No longer required or accepted | Not needed and not expected; you may name up to three faculty |

**What the statement of purpose is for.** It is not an autobiography. **[from docs]** Berkeley's Graduate Division asks applicants to introduce their interests and motivations, summarise their previous career, discuss the relevance of recent activities, and elaborate on academic interests, and for research experience to say with whom, the project's title, your responsibilities, and the outcome; it suggests roughly 500 to 1,000 well-selected words: [Berkeley Graduate Division, writing your statements](https://grad.berkeley.edu/admissions/application-process/writing-your-statements/). The [statement of purpose template](../code/research/phd/templates/statement_of_purpose.md) forces that last structure for each project; it is [Chapter 54 §54.1](54_communicating_like_a_researcher.md#541-the-language-of-research-claims-precision-honest-hedges)'s claim discipline applied to yourself.

**Letters.** Three letters are standard. A letter's value is the writer's first-hand knowledge of your research ability, stated with specifics, from someone the committee trusts to calibrate (my estimate). For a self-taught applicant this is the hardest component and cannot be fixed in the final month; the fix is to work with people who can later write about your research. Supervised programmes ([Chapter 53 §53.2](53_path_to_a_research_lab.md#532-on-ramps-without-a-phd-inspect-the-mechanism) lists several), open-source maintainers who reviewed your contributions ([Chapter 51](51_contributing_to_open_source.md)), and collaborators on a workshop paper all qualify. Part 4 schedules this a year ahead.

**Fit.** Committees admit students their faculty want to supervise. "Fit" means that someone in the department works on questions close to yours and has room for a student (my estimate). Name specific people and specific connections in the statement; the template has a slot for each.

**Prior research and access.** A record of prior research is the strongest evidence that you can do research (my estimate). **[from docs]** UW's Allen School says its holistic review considers "access to research opportunities (or lack thereof)": [UW Allen admissions FAQ](https://cs.washington.edu/academics/phd/admissions/faq). For you, the portfolio from this tutorial is that record: reproductions ([Chapter 49](49_reproducing_papers.md)), public write-ups ([Chapter 50](50_producing_public_work.md)), and the project of [Chapter 52](52_your_research_project.md).

**The "reach out to the advisor" norm differs by system.** In the US, several departments say outright that it is unnecessary (table above). In the UK and much of Europe it is close to required. **[from docs]** Edinburgh Informatics says that applications submitted without a named supervisor are rarely successful, and advises targeted, brief messages with one to two weeks before a follow-up: [Edinburgh Informatics application guidance](https://informatics.ed.ac.uk/study-with-us/our-degrees/postgraduate-research-and-cdts/application-guidance-postgraduate-research-1). **[from docs]** ETH Zurich says each potential supervisor recruits their own doctoral students and that the best way to apply is to contact the professorship directly: [ETH, finding a doctoral position](https://ethz.ch/en/doctorate/finding-a-place.html). The ELLIS FAQ tells applicants to check each advisor's own email policy and follow it. Use the [advisor email template](../code/research/phd/templates/advisor_email.md) only where contact is the norm, and only after reading the person's recent work.

**Free feedback from current students.** **[from docs]** Stanford CS's SASP gives one round of feedback on CV and statement from a current PhD student (capacity limited; it does not guarantee admission): [Stanford CS admissions student resources](https://www.cs.stanford.edu/admissions-student-resources). UW's PAMS pairs applicants with mentors in October and gives one round of statement and CV feedback in November, and participation is not disclosed to the committee: [UW PAMS](https://www.cs.washington.edu/academics/graduate/phd-program/phd-admissions/pams/). MIT EECS's student-run [GAAP](https://www.eecs.mit.edu/community-equity/graduate-application-assistance-program-gaap/) serves applicants from underrepresented groups. Sign-ups close early (UW's in early October).

A rule that matters for anything you generate with a model: some application processes prohibit AI-written content ([Chapter 53 §53.2](53_path_to_a_research_lab.md#532-on-ramps-without-a-phd-inspect-the-mechanism) cites one). The templates here structure your thinking; they do not write for you. Use the critique loop on your draft, not a generator.

## P1.7 The honest cost–benefit

> **Mental model**
>
> ```text
> cost   = (salary forgone − stipend) × years  +  P(not finishing) × years spent  +  health risk
> benefit= credential (for roles that require it) + 5–6 years of supervised apprenticeship
>          + network + freedom to pick a question  ─  none of which is guaranteed
> ```
>
> **Model:** A PhD is an expensive, slow, uncertain apprenticeship; it is worth it when the apprenticeship or the credential is something you cannot get another way.
> **Misconception replaced:** "A PhD is a free degree because you are paid." The stipend is real; so is the salary you are not earning.
> **Do now:** Put your own numbers into the cost line before reading the data.

**Money.** **[from docs]** The US Bureau of Labor Statistics gives a median annual wage of $140,300 (May 2025) for computer and information research scientists, lists a master's degree as the typical entry-level education, and notes that some employers prefer candidates with a PhD: [BLS Occupational Outlook Handbook, computer and information research scientists](https://www.bls.gov/ooh/computer-and-information-technology/computer-and-information-research-scientists.htm). Software developers' median was $135,980: [BLS, software developers](https://www.bls.gov/ooh/computer-and-information-technology/software-developers.htm). Both are medians across all experience levels; frontier-lab pay is higher, and early-career pay is lower.

A worked opportunity cost, with every input sourced and every assumption stated:

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python - <<'EOF'
stipend_month = 3650          # CMU MLD base stipend, AY 2026-27, per month
stipend = 12 * stipend_month  # assumes the stipend is paid all 12 months
salary = 140_300              # BLS median, computer & information research scientists, May 2025
years = 5.7                   # SED 2024 median, CS, since entering the doctoral programme
gap = salary - stipend
print(f"stipend/yr = {stipend:,}")
print(f"gap/yr     = {gap:,}")
print(f"gap x {years} years = {gap*years:,.0f}")
uw = 34_695                   # UW Allen, 9-month academic-year stipend; summers not guaranteed
print(f"UW 9-month stipend as share of BLS median = {uw/salary:.1%}")
EOF
```

**[run here; observed output]**

```text
stipend/yr = 43,800
gap/yr     = 96,500
gap x 5.7 years = 550,050
UW 9-month stipend as share of BLS median = 24.7%
```

Read it as an order of magnitude: it ignores taxes, raises, paid summer internships, any later PhD salary premium, and whether you could get the $140,300 job without the degree. The size is the point: about half a million dollars of forgone income at these inputs. Your plan's cost table asks for your own.

**Time.** **[from docs]** The US Survey of Earned Doctorates for 2024 gives medians for computer and information sciences of 5.7 years from entering the doctoral programme, 7.0 years from entering graduate school, and 8.3 years from the bachelor's degree; the median age at the doctorate was 30.8: [NCSES Table 3-5](https://ncses.nsf.gov/pubs/nsf25349/assets/data-tables/tables/nsf25349-tab003-005.pdf), [Table 3-7](https://ncses.nsf.gov/pubs/nsf25349/assets/data-tables/tables/nsf25349-tab003-007.pdf). (The footnote: "doctoral programme" time starts at master's entry when that master's was a prerequisite or at the same institution in the same field.) The survey counts people who finished; it cannot see those who left.

**Attrition.** **[from docs]** The Council of Graduate Schools' PhD Completion Project found that 57% of doctoral candidates in its sample completed within ten years, ranging by broad field from 64% in engineering to 49% in the humanities: [CGS, Ph.D. Completion and Attrition: Analysis of Baseline Demographic Data](https://cgsnet.org/wp-content/uploads/2022/01/phd_completion_and_attrition_analysis_of_baseline_demographic_data-2.pdf). The CGS report gives 59% for science, engineering and mathematics combined, against 53% for social sciences and humanities; a contemporary news report of the same data gives 54.7% for mathematics and physical sciences: [Inside Higher Ed, 2007](https://insidehighered.com/node/83880). Caveats: the cohorts entered in 1992–95, the sample was about 30 volunteer universities, there is no CS-specific rate, and no newer national completion study was found. The honest statement: in the best large study available, about two in five science and engineering doctoral students had not finished after ten years, and no current CS figure exists.

**Mental health.** Four sources, each with its limits:

| Study | Finding [from docs] | Population and method | Limits |
|---|---|---|---|
| [Evans et al., 2018, *Nature Biotechnology*](https://www.vauz.uzh.ch/dam/jcr:cf1e805d-feba-449d-a36e-48b42ebebcd5/Evidence%20for%20a%20mental%20health%20crisis%20in%20graduate%20education_March_2018.pdf) (full-text copy hosted by the University of Zurich) | 41% of graduate students scored moderate-to-severe anxiety and 39% moderate-to-severe depression | 2,279 respondents (90% PhD), 26 countries, recruited by social media and email; engineering only 2% of the sample | The authors call it a convenience sample in which people with a history of anxiety or depression may have been more likely to respond; general-population comparisons come from other studies |
| [Levecque et al., 2017, *Research Policy*](https://cgsper.ulb.be/wp-content/uploads/2018/08/Levecque-et-al-2017-Research-Policy.pdf) | 32% of PhD students at risk of having or developing a common psychiatric disorder (GHQ-12, four or more symptoms); 2.43 times the rate in highly educated people in the general population | 3,659 PhD students in Flanders, Belgium, all disciplines, 2013 web survey, 33% response | Cross-sectional (no causation; self-selection possible); a screening threshold, not a diagnosis; Flemish students are salaried |
| [Satinsky et al., 2021, *Scientific Reports*](https://www.nature.com/articles/s41598-021-93687-7) (meta-analysis) | Pooled prevalence of clinically significant depression 24% (95% CI 18–31%, 16 studies, 23,469 students); anxiety 17% (95% CI 12–23%, 9 studies) | Systematic review of PhD-student studies | Very high heterogeneity (I² ≈ 98%); 20 of 29 studies US-based; screening tools over-identify depression by about a factor of two; no discipline breakdown |
| [Nature editorial on its 2019 survey](https://www.nature.com/articles/d41586-019-03489-1); [2022 survey report](https://www.nature.com/articles/d41586-022-03394-0) | 2019: 71% generally satisfied with their research experience; 36% had sought help for anxiety or depression related to their PhD; one fifth reported bullying. 2022: 62% satisfied with their programme | Self-selected international online respondents, all fields; 2022 included master's students | Not CS-specific; the 2019 methods article is paywalled (unverified beyond the editorial) |

What these support, stated precisely: across several countries and methods, screening rates for depression and anxiety among PhD students are high (roughly one in four to one in three on the more careful measures), and a large minority seek help for problems they attribute to the PhD. What they do not support: any CS- or AI-specific rate, or a causal claim that the PhD produces the problems. The Levecque study, the most careful of the four, is framed around work organisation (its title; see the paper for the specific factors). If that framing holds, the advisor and lab you choose are part of your health risk (my estimate).

**Outcomes.** **[from docs]** Of 2024 US computer and information sciences doctorates with a definite non-postdoc US job, 65.4% were going to industry and 27.6% to academia ([NCSES Table 2-6](https://ncses.nsf.gov/pubs/nsf25349/assets/data-tables/tables/nsf25349-tab002-006.pdf)). The CRA's 2025 Taulbee survey of US and Canadian departments counted 691 faculty positions filled among responding units (all types, including teaching faculty, researchers and postdocs), 303 of them assistant professorships, against 1,351 CS doctorates awarded; new PhDs were 17% of the new assistant professors, with recent postdocs at 38%: [Taulbee 2025, faculty](https://datavisualization.cra.org/TaulbeeReports/2025/faculty_ga.html), [Taulbee 2025, doctoral](https://datavisualization.cra.org/TaulbeeReports/2025/doctoral.html). (A total of 1,909 doctorates across all three Taulbee disciplines was not found on either page: (unverified).) The Stanford AI Index 2026 reports that 62.75% of new AI PhDs in the US and Canada went to industry in 2024 (31.59% to academia), and that the recent growth in AI PhDs has gone to academia: [AI Index 2026, education chapter](https://hai.stanford.edu/ai-index/2026-ai-index-report/education). Taulbee counts responding departments only (a 62.3% response rate, not shown on these pages: (unverified)), so these are counts among respondents, not national totals.

**Benefits** (my estimate, except where cited). The credential: some research-scientist roles normally require a PhD ([Chapter 53 §53.1](53_path_to_a_research_lab.md#531-the-landscape-choose-the-work-before-the-logo) cites one lab's role description), and academic faculty jobs effectively require one. The apprenticeship: five or six years of protected time with feedback from people who know the field, which is hard to buy any other way. The network: advisor, committee and cohort become your reviewers and collaborators for decades. Freedom: you choose the question, which few early-career jobs allow.

**Who should not do one now** (my estimate). Do not start a PhD:

- to delay a career decision; the cost table above is the price of the delay;
- if the job you want (research engineer, ML engineer, many applied-scientist roles) does not require it and you can get that job now; check by reading postings, as §53.1 teaches;
- without a question you would still want to work on after two years of failures; motivation from the credential alone does not survive the middle years;
- with an advisor whose current students you have not spoken to;
- without funding in writing for the whole normative length, including summers;
- if you have no support (people, money, health care) to carry you through a bad year, until you have built it.

None of these say "never". They say "not yet, or not there".

### 🔬 Do: an experiment, end to end

**Question.** The handbook designs a US CS PhD for 60 months; the national median is 5.7 years (68.4 months). How much milestone slip does that gap imply, and what does it say about your chance of finishing on time?

**Hypothesis and prediction.** The gap is structural: if each gate has a modest chance of slipping, and slips accumulate, the median lands above the plan and most students finish late. Your 🧠 prediction stands (median years; on-time percentage). Add one more before running: the **slip scale** (a multiplier on every slip's average length) needed to make the model's median equal 68.4 months. Is it above or below 1.0?

**Design.** `milestones.py simulate` draws, for each post-start milestone in the `us-cs` style, whether it slips (probability `slip`) and by how much (an exponential with mean `slip_mean` months). Slips add up because the gates are sequential. Completion is the 60-month plan plus the total slip. The probabilities and means are written in `milestones.py` and labelled **(my estimate)**: for example the qualifying exam slips with probability 0.25 by 4 months on average, and the proposal with probability 0.35 by 6 months. Honesty note: the author set these after reading the 5.7-year median, so the author's scale-1.0 run is not a blind test. The calibration step is designed so that this does not matter: it reports the multiplier the data require, whatever the starting guesses.

- **Variable:** slip scale (multiplies every `slip_mean`).
- **Baseline:** scale 1.0 (the written estimates).
- **Control:** zero slip, which must reproduce the plan exactly (`test_simulate_without_slips_is_exactly_planned` checks it).
- **Target:** the SED 2024 median for CS, 5.7 years from entering the doctoral programme (68.4 months); sensitivity target 7.0 years from entering graduate school (84 months). Both [from docs] in §P1.7.
- **Seeds:** 0–4; draws 2,000 for `simulate`, 20,000 for `calibrate`.

**Metric.** Median completion (months), p10 and p90 (the 10th and 90th percentiles), the on-time share (completion ≤ plan), and the implied slip scale.

**Error bar / variance source.** Two sources, of very different size. Monte Carlo error: the spread of the result across seeds, which shrinks as draws grow. Target choice: which official clock you calibrate against. Report both; only the first is reduced by computing more.

**[run here]** (each command takes about a second or less; the 20,000-draw calibration about 3 seconds)

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/phd/milestones.py simulate --style us-cs --draws 2000 --seeds 0 1 2 3 4
OMP_NUM_THREADS=4 .venv/bin/python code/research/phd/milestones.py calibrate --style us-cs --target-months 68.4 --draws 20000 --seeds 0 1 2 3 4
OMP_NUM_THREADS=4 .venv/bin/python code/research/phd/milestones.py calibrate --style us-cs --target-months 84 --draws 20000 --seeds 0 1 2
```

**[run here; observed output]** (also saved in runs/research/reference/phd/part1/ (local/historical artifact omitted))

```text
style=us-cs (full-time) draws=2000 slip_scale=1  [slip probabilities and means: my estimates]
seed  planned  median    p10    p90  on_time
   0     60.0    65.7   60.0   78.7    0.134
   1     60.0    65.2   60.0   77.3    0.145
   2     60.0    65.3   60.0   79.3    0.136
   3     60.0    65.2   60.0   77.3    0.133
   4     60.0    65.2   60.0   77.2    0.137
across seeds: median of medians 65.2 months, spread 0.53 months (Monte Carlo error, not real-world uncertainty)
style=us-cs target median=68.4 months draws=20000
seed  slip_scale  median    p10    p90  on_time
   0       1.577    68.4   60.0   88.6    0.142
   1       1.592    68.4   60.0   89.1    0.142
   2       1.618    68.4   60.0   88.8    0.139
   3       1.639    68.4   60.0   89.3    0.141
   4       1.590    68.4   60.0   89.0    0.141
implied slip_scale across seeds: 1.577–1.639 (1.0 = the slip estimates written in milestones.py)
style=us-cs target median=84 months draws=20000
seed  slip_scale  median    p10    p90  on_time
   0       4.505    84.0   60.0  141.6    0.142
   1       4.548    84.0   60.0  143.1    0.142
   2       4.623    84.0   60.0  142.2    0.139
implied slip_scale across seeds: 4.505–4.623 (1.0 = the slip estimates written in milestones.py)
```

Rerun with `--draws 2000` and the implied scale spans 1.475–1.627 over the same seeds (the author's run); ten times the draws shrank that spread from 0.152 to 0.062.

**Results table** (copy into your log and fill with your own runs):

| Run | Target (months) | Draws | Implied scale (range over seeds) | Median | p10–p90 | On-time share |
|---|---|---|---|---|---|---|
| Baseline, scale 1.0 | — | | 1.0 | | | |
| Calibrated, doctoral-entry clock | 68.4 | | | | | |
| Calibrated, graduate-entry clock | 84 | | | | | |

**Analysis.**

1. The written estimates undershoot the official median: scale 1.0 gives about 65 months, and matching 68.4 months needs every slip to be about 1.6 times longer on average. Your first guess of how late gates run is likely to be optimistic too (my estimate).
2. **The on-time share did not move** (about 0.14 in every row) while the scale went from 1.0 to 4.6. That is not a coincidence: finishing on time means *no* milestone slipped, which depends only on the slip probabilities, never on the slip lengths. Calibrating to a median cannot tell you the on-time share. To learn it you need a different measurement: a programme's distribution of completion times, which the national surveys do not publish.
3. The target choice matters more than forty times as much as Monte Carlo error: the implied scale moves by about 2.9 between the two official clocks, against a seed spread of 0.062. The 84-month target gives a p90 near twelve years, beyond what programmes allow (ETH's exam must fall within six years of admission). The model has no attrition; real students who would take that long leave. So 68.4 months is the better target, and the 84-month run shows where the model breaks.

**What would change your mind.** If a programme you are considering publishes its own time-to-degree distribution, replace the national median with its median and rerun `calibrate`; a scale near 1.0 would mean that programme's gates rarely slip. If its on-time share differs from the model's 0.14, the slip probabilities (not the lengths) are wrong, and you should edit them in a copy of the style rather than the scale. Per-milestone data (say, first-attempt pass rates for the qualifying exam) would replace an estimate with a measurement. This model asks how long an institution's calendar runs given national data; [Part 4's 🔬 block](00_phd_research_4_a_self_directed_phd.md#-do-an-experiment-end-to-end) asks the complementary question, which planning policy keeps your own self-directed gates on time, calibrated to your own past overruns.

## P1.8 Alternatives: the same apprenticeship by other doors

> **Mental model**
>
> ```text
> what you need          full-time PhD   MRes   industrial PhD   residency/fellowship   RE job   self-directed (Part 4)
> supervision            ███████         █████  ██████           █████                  ███      █ (substitutes)
> credential             ███████         ██     ███████          ░                      ░        ░
> salary                 ██              ░      █████            █████                  ███████  ░ (your savings)
> time to first evidence ██              █████  ███              █████                  ███      ████
> ```
>
> **Model:** Each route sells a different mix of supervision, credential, salary and speed; choose the mix your weakest capability needs.
> **Misconception replaced:** "The choice is PhD or no research career."
> **Do now:** Mark which of the four rows you most need; that row picks your shortlist.

The bars are **(my estimate)**, a way to compare routes, not a measurement.

**Industry residencies and fellowships.** Paid, fixed-term research programmes at labs, some open to people without a PhD. [Chapter 53 §53.2](53_path_to_a_research_lab.md#532-on-ramps-without-a-phd-inspect-the-mechanism) lists several with fetched requirements (Anthropic Fellows, OpenAI Residency, MATS, Cohere Labs Scholars, DeepMind's student researcher programme, which requires enrolment), and [Part 3](00_phd_research_3_phd_research_in_ai.md) compares industry and academic research roles. They give supervision and salary for months, not years, and no credential.

**Research engineer tracks.** A research engineer implements, scales and measures research ideas inside a lab ([Chapter 53 §53.1](53_path_to_a_research_lab.md#531-the-landscape-choose-the-work-before-the-logo)). It pays from day one, and working beside researchers can become an apprenticeship in choosing questions (my estimate).

**Master's by research (MRes).** **[from docs]** The University of Bath describes an MRes as a master's degree with a focus on research, usually one year full-time or two part-time, and describes the "1+3" model of an MRes followed by a three-year PhD: [University of Bath, MRes](https://www.bath.ac.uk/campaigns/study-a-master-of-research-mres-degree-at-bath/). An AI-specific example: **[from docs]** Imperial College London's MRes in Artificial Intelligence and Machine Learning is one year full-time, with core and optional modules and an extensive research project running throughout, assessed by thesis, poster and viva: [Imperial, MRes AI and ML](https://www.imperial.ac.uk/study/pg/computing/ai-machine-learning-mres/). An MRes is a one-year trial of supervised research and produces a letter writer who has seen your research, which is the hardest component of a PhD application for a self-taught applicant (§P1.6). It costs fees and a year's income.

**Part-time PhD.** The same degree over roughly twice the time (§P1.3: Edinburgh's 36 versus 72 months), usually alongside a job. It keeps your salary and halves your research hours; not every programme offers it.

**Industrial doctorates.** A doctorate done while employed by a company, with a university supervisor. Three official schemes:

| Scheme | How it works [from docs] | Source |
|---|---|---|
| Denmark: Industrial PhD (Innovation Fund Denmark) | The student is employed by a company in Denmark and enrolled at a university at the same time, with company and university supervisors; three years; salary support up to DKK 17,000 per month, capped at 50% of salary | [Programme page](https://danmarksinnovationsfond.dk/en/programmes/industrial-researcher/), [guidelines, 07.07.2026](https://danmarksinnovationsfond.dk/wp-content/uploads/2026/08/Industrial-ph.d.-Guidelines-07.07.2026.pdf) |
| France: CIFRE (ANRT) | An employer hires the doctoral candidate (permanent or fixed-term contract) who splits time between the employer and an academic lab; €14,000 annual subsidy to the employer; salary at least €27,600 gross per year from 2026 | [ANRT, le dispositif CIFRE](https://www.anrt.asso.fr/fr/le-dispositif-cifre-7844) (in French) |
| UK: Industrial CASE (UKRI/EPSRC) | Four-year studentships with an industrial partner contributing at least £42,000 and offering at least three months of placements; a part-time option must be offered | [UKRI, Industrial CASE terms](https://www.ukri.org/what-we-do/developing-people-and-skills/how-we-invest-in-research-and-innovation-careers/industrial-doctoral-landscape-awards-idla/industrial-case-training-grants-terms-and-conditions/) |

These schemes are national and suit someone already employed by a research-active company.

**Doctorate by publication.** In the UK, the QAA lists retrospective doctorates by publication: a doctorate awarded for work already published (§P1.4). If you build a strong publication record self-directed, this route can convert it into the credential. Eligibility rules (for example, whether you must be staff or alumni of the institution) vary by university and were not fetched for this chapter (unverified); read the specific university's regulations.

**Self-directed research to doctoral standard.** [Part 4](00_phd_research_4_a_self_directed_phd.md) builds it from this tutorial: a thesis statement, three connected projects, advisor substitutes, gates mapped to the milestones of §P1.3, and a decision point at month 18 where you apply to a programme (with this part's plan and templates), apply to a lab ([Chapter 53](53_path_to_a_research_lab.md)), or continue. Its gate-slip experiment uses the same idea as this part's 🔬 block, applied to your own gates.

**How to choose** (my estimate). Name the capability you most lack, then pick the cheapest route that supplies it. Lacking supervised feedback on a research question: an MRes, a residency or a mentored fellowship. Lacking the credential for a role that truly requires it: a PhD, full-time or industrial. Lacking salary: an RE job plus a live side project. Lacking only evidence: Part 4.

### 🛠 Build: the artefact

The artefact is your dated plan, `work/phd/plan.md`, generated by the planner and then filled with decisions only you can make. Your work goes under `work/phd/` (`milestones.py` refuses `--out` anywhere under `runs/`); the author's filled plan at `runs/research/reference/phd/part1/plan.md` is an example, and `check` refuses a byte copy of it.

**[run here]** Generate the plan (choose your own start date and style; `styles` lists them with their sources):

```bash
.venv/bin/python code/research/phd/milestones.py styles
.venv/bin/python code/research/phd/milestones.py plan --start 2027-09-01 --style us-cs
```

**[run here; observed output of the second command, on a fresh clone]**

```text
wrote work/phd/plan.md (28 blanks to fill)
```

The plan opens with a header line recording the style, start date and a fingerprint of the timeline, then the timeline. Its first and last rows for this start date:

```text
| 1 | Read handbooks; shortlist programmes and advisors | 2026-06-01 | 2026-09-01 | -12 | ... | (my estimate) |
| 14 | Dissertation submitted | 2031-09-01 | 2032-09-01 | +60 | the dissertation | reading committee signs | https://ml.cmu.edu/current-students/mld-doctoral-student-handbook-f24.pdf |
```

Note the first row: to start in September 2027 you begin reading handbooks in June 2026, fifteen months earlier.

**[expected]** Open the plan and fill every blank: your route (apply / self-directed / lab / not-now) and the date you will revisit it; two programmes you compared with the URL of the handbook you actually read; your funding route; the cost table, with the arithmetic consistent; your honest answers to the three "who should not" questions; your prediction from the 🧠 block; and one dated next action. Do not edit the timeline table; regenerate with `--force` if you change the start date or style.

Optional, same folder: fill the [statement of purpose](../code/research/phd/templates/statement_of_purpose.md) and [advisor email](../code/research/phd/templates/advisor_email.md) templates with `render_template.py` into `work/phd/sop_draft.md` and `work/phd/advisor_email_draft.md`. Add one line to `work/chapters/README.md`: "phd/plan.md: dated PhD plan with route, funding and opportunity cost; done when `milestones.py check` passes."

**Done when** this prints `PASS`:

```bash
.venv/bin/python code/research/phd/milestones.py check
```

**[run here; observed output on a fresh clone, before and after a simulated reader filled the plan]**

```text
$ milestones.py check
FAIL (1): work/phd/plan.md
  - work/phd/plan.md: not found. Generate it with `milestones.py plan --start YYYY-MM-DD --style STYLE`.
$ milestones.py check   # generated, not yet filled
FAIL (5): work/phd/plan.md
  - 28 blank(s) ____ remain in your decisions
  - route '____' is not one of ['apply', 'lab', 'not-now', 'self-directed']
  - revisit date '____' is not YYYY-MM-DD
  - programmes table lists 0 distinct URL(s); need at least two handbooks you read
  - cost table needs a number in every Value cell
$ milestones.py check   # a byte copy of the author's reference plan
FAIL (1): work/phd/plan.md
  - this is byte-identical to the author's reference plan; make your own decisions
$ milestones.py check   # after filling every decision
PASS: work/phd/plan.md
```

The check fails while any blank remains, if the timeline table differs from what the header's style and start date generate (so dates cannot be hand-edited), if the route is not one of the four, if the revisit date is not a date, if fewer than two distinct handbook URLs are listed, if the opportunity cost does not equal (income instead − stipend) × years within 2%, or if the file is a byte copy of the author's reference. It cannot check that your decisions are wise; the critique step does that.

### 🗣 Speak: explain it out loud

**2-minute explanation (record it).**

- **Claim:** "A US CS PhD is designed for ____ years; the official median is ____ years; my plan assumes ____."
- **Why:** "The gap comes from ____, and it matters because each year costs about ____ in forgone income."
- **Evidence:** "The Survey of Earned Doctorates gives ____; my slip model needs a slip scale of ____ to reproduce it, which means ____."
- **Caveat:** "The slip model is my estimate, the completion data are thirty years old, and none of the mental-health data are CS-specific."

**Whiteboard task.** From memory, draw the US and UK milestone sequences of §P1.3 on a time axis in months, mark the first formal gate in each, and write next to every gate who decides.

**Written abstract (150 words, paper voice).** The author's, about the measured result in the 🔬 block:

> **Abstract.** We examined how much milestone slip is implied by the gap between the designed and observed length of a US computer-science PhD. A Monte Carlo model compiled fourteen milestones, mostly from Stanford and CMU handbooks, into a 60-month plan, with nine post-start milestones that slip independently, with estimated probabilities and exponential delays. With the written estimates, median completion across five seeds was 65.2 to 65.7 months. Matching the 2024 Survey of Earned Doctorates median for computer science, 68.4 months from doctoral entry, required multiplying every mean slip by 1.577 to 1.639 (20,000 draws, five seeds). Calibrating instead to 84 months from graduate entry required 4.505 to 4.623 and implied a 90th percentile near twelve years. The on-time share stayed near 0.14 in every run, because it depends only on slip probabilities. The slip estimates were set after reading the median, and the model ignores attrition and correlated delays between milestones.

**Follow-up questions from a senior researcher.**

1. "Why model slips as independent?" *It is the simplest model that can fail against data. Real slips are probably correlated (a weak advisor relationship delays every gate); testing that needs per-student milestone data, which public surveys do not release.*
2. "Your target median includes master's time for some students. Does that bias the calibration?" *Yes, upward: that clock sometimes starts at master's entry, so the implied slip is an upper bound for direct entrants.*
3. "What would make you trust the on-time percentage?" *A programme publishing its own distribution of time to degree. The model's on-time number is a consequence of assumed slip probabilities, not a measurement.*

### 📓 Act: the researcher's log

Append to `work/phd/log.md` using [research_log_template.md](../code/research/research_log_template.md). Your work, including the log, goes under `work/phd/`.

```text
Date (include timezone):
Question: how long would my PhD take, and what does the gap between normative and median length cost me?
Prediction (from the Think block): median ____ years; on-time ____%
Setup: style ____; draws ____; seeds ____; target median ____ months (source URL ____)
Result: planned ____ months; simulated median ____ (p10 ____, p90 ____); on-time ____; implied slip scale ____–____
Interpretation (observation versus explanation):
Surprise:
Prediction score (met / failed / unresolved, with criterion):
Decision: route ____; revisit on ____
Next (one action, with a date):
```

Open questions this part leaves, each with where it goes next:

1. What does the advisor relationship look like week to week, and how do you disagree with one? [Part 2](00_phd_research_2_the_craft_of_doctoral_research.md).
2. How many conference papers does an AI PhD now produce, and how does that interact with the "three papers" thesis model? [Part 3](00_phd_research_3_phd_research_in_ai.md).
3. Which of the milestones in your plan can be reproduced outside a programme, and what counts as passing them? [Part 4](00_phd_research_4_a_self_directed_phd.md), with the roadmap in [Chapter 53 §53.7](53_path_to_a_research_lab.md#537-an-eighteen-month-roadmap-with-observable-gates).

**Submit for critique.** Fill [critique_prompt.md](../code/research/critique_prompt.md) with `LOG_ENTRY=work/phd/log.md ABSTRACT=<your abstract> RESULTS=<your simulate and calibrate output> RAW=work/phd/plan.md`, save it as `work/phd/critique_prompt.txt`, and ask for a critique against [rubric.md](../code/research/rubric.md). Add one more instruction: "Find the weakest decision in my plan's decisions section and ask me the question that would test it." Record the critique and your three-line response (agree / disagree with evidence / next step) in the log.

## When it breaks

| Symptom | Likely cause | What to do |
|---|---|---|
| `plan` says the file exists | You already generated a plan; overwriting would lose your decisions | Move it aside, or pass `--force` deliberately |
| `check`: timeline table differs | You edited a date, or changed the header | Regenerate with `--force` and re-fill the decisions (copy them first) |
| `check`: fewer than two URLs | Programme names without links, or the same URL twice | Paste the handbook or requirements page you actually read for each |
| `check`: opportunity cost mismatch | Arithmetic or units differ (monthly vs yearly) | Put yearly figures in every row; recompute |
| Your programme fits none of the styles | Styles are three archetypes | Pick the closest, then record the differences in your programme row and log |

## ✅ Check yourself

1. **What does "normative time" mean, and how does it differ from the median time to degree?** *Normative time is the length a programme is designed for; the median is what graduates actually took. For 2024 US CS doctorates the median from doctoral-programme entry was 5.7 years.*
2. **Who usually pays a US CS PhD student, and why does it matter?** *The department, the advisor's grants (as an RA), teaching (TA) or a fellowship. The payer can make claims on your time: an RA works partly on the grant's project; a fellowship gives the most freedom.*
3. **Name two differences between a US and a UK doctorate.** *The US front-loads coursework and a qualifying gate, with a committee; the UK starts research immediately, with a probationary transfer of status and a final viva with internal and external examiners. UK funded periods are shorter.*
4. **What is the "three papers" model?** *A dissertation built from (typically three or more) published or publishable papers plus an introduction and conclusion that join them into one argument, as opposed to a single monograph.*
5. **Why might an international applicant's funding plan differ from a US citizen's?** *The largest US government fellowships (GRFP, Hertz, CSGF, NDSEG) are restricted to citizens, nationals or permanent residents; departmental and company support are the main routes.*
6. **Is contacting a potential advisor before applying required?** *It depends on the system: several US departments say it is unnecessary; Edinburgh warns that applications without a named supervisor are rarely successful; ETH supervisors recruit directly.*
7. **Why can't the CGS completion data answer "what fraction of AI PhD students finish"?** *The cohorts entered in 1992–95, the sample was about 30 volunteer universities, and CS is not reported as its own field.*
8. **What does the slip model's calibration tell you, and what does it not?** *It tells you how much average slip per milestone the official median implies under the model's assumptions; it does not measure real slip probabilities or your own risk.*

## Sources

Every **[from docs]** fact above links its page inline, first fetched 2026-10-06. The entries below were opened again on 2026-12-08 and still say what this part reports. Handbooks, stipends and deadlines change every cycle: re-read the live page before you act.

**Primary sources**

1. Stanford Encyclopedia of Philosophy, "Wilhelm von Humboldt". <https://plato.stanford.edu/entries/wilhelm-humboldt/>. Accessed 2026-12-08. Supports §P1.1 ("combining both teaching and research in one institution"; the University of Berlin in 1810; "the model … for the modern university in most Western countries").
2. Yale Graduate School of Arts and Sciences, "Mission and History". <https://gsas.yale.edu/about/mission-history>. Accessed 2026-12-08. Supports §P1.1 ("Yale University awarded three PhD degrees, not only the first ever awarded at Yale, but also the first in the United States", 1861).
3. Quality Assurance Agency for Higher Education (QAA), *Characteristics Statement: Doctoral Degree* (2020). <https://www.qaa.ac.uk/docs/qaa/quality-code/doctoral-degree-characteristics-statement-2020.pdf>. Accessed 2026-12-08. Supports §P1.4 and §P1.8 ("Category 2: Doctorates by publication"; original research "or the original application of existing knowledge").
4. U.S. National Science Foundation, *Graduate Research Fellowship Program (GRFP)*, solicitation NSF 26-526. <https://www.nsf.gov/funding/opportunities/grfp-nsf-graduate-research-fellowship-program/nsf26-526/solicitation>. Accessed 2026-12-08. Supports the GRFP row in §P1.5 ($37,000 stipend; $16,000 cost-of-education allowance; three years within five; second-year graduate students not eligible; Computer and Information Science and Engineering deadline October 20, 2026; 1,500 awards estimated).
5. U.S. Bureau of Labor Statistics, *Occupational Outlook Handbook*, "Computer and Information Research Scientists". <https://www.bls.gov/ooh/computer-and-information-technology/computer-and-information-research-scientists.htm>. Accessed 2026-12-08. Supports §P1.7 (median annual wage $140,300, May 2025; master's degree typical at entry; "Some employers prefer to hire candidates who have a Ph.D.").
6. National Center for Science and Engineering Statistics (NCSES), Survey of Earned Doctorates 2024 data tables (NSF 25-349): Table 3-5, <https://ncses.nsf.gov/pubs/nsf25349/assets/data-tables/tables/nsf25349-tab003-005.pdf>; Table 3-7, <https://ncses.nsf.gov/pubs/nsf25349/assets/data-tables/tables/nsf25349-tab003-007.pdf>; Table 2-6, <https://ncses.nsf.gov/pubs/nsf25349/assets/data-tables/tables/nsf25349-tab002-006.pdf>. Accessed 2026-12-08. Supports §P1.7 and the 🔬 target (computer and information sciences: medians 8.3, 7.0 and 5.7 years; median age 30.8; industry or business 65.4%, academe 27.6%) and footnote a of Table 3-5 (when the doctoral-programme clock starts at master's entry).
7. Council of Graduate Schools. *Ph.D. Completion and Attrition: Analysis of Baseline Demographic Data from the Ph.D. Completion Project*. <https://cgsnet.org/wp-content/uploads/2022/01/phd_completion_and_attrition_analysis_of_baseline_demographic_data-2.pdf>. Accessed 2026-12-08. Supports §P1.7 (ten-year completion 57%; "from a high of 64% in Engineering to a low of 49% in Humanities"; SEM fields 59% versus SSH fields 53%).
8. Evans, T. M., Bira, L., Gastelum, J. B., Weiss, L. T., and Vanderford, N. L. (2018). Evidence for a mental health crisis in graduate education. *Nature Biotechnology* 36(3):282–284. <https://doi.org/10.1038/nbt.4089>. Bibliographic record checked through Crossref on 2026-12-08; the findings in §P1.7 are from the full-text copy read on 2026-10-06.
9. Levecque, K., Anseel, F., De Beuckelaer, A., Van der Heyden, J., and Gisle, L. (2017). Work organization and mental health problems in PhD students. *Research Policy* 46(4):868–879. <https://doi.org/10.1016/j.respol.2017.02.008>. Bibliographic record checked through Crossref on 2026-12-08; findings from the copy read on 2026-10-06.
10. Satinsky, E. N., Kimura, T., Kiang, M. V., et al. (2021). Systematic review and meta-analysis of depression, anxiety, and suicidal ideation among Ph.D. students. *Scientific Reports* 11(1). <https://doi.org/10.1038/s41598-021-93687-7>. Bibliographic record checked through Crossref on 2026-12-08 (published 13 July 2021; the Crossref record carries no page or article number); findings from the journal page read on 2026-10-06.
11. Computing Research Association, *CRA Taulbee Survey 2025*, doctoral degrees. <https://datavisualization.cra.org/TaulbeeReports/2025/doctoral.html>. Accessed 2026-12-08. Supports §P1.7 (1,351 CS doctorates among the longitudinal cohort of responding units).

**Secondary sources to expand with**

- Clark, W. *Academic Charisma and the Origins of the Research University*. University of Chicago Press. The history behind §P1.1.
- Phillips, E. M., and Pugh, D. S. *How to Get a PhD*. Open University Press. People, milestones and supervision in the UK system.
- Karpathy, A. "A Survival Guide to a PhD" (2016 essay). One AI graduate's account of §P1.2–P1.7.
- Lovitts, B. E. *Leaving the Ivory Tower: The Causes and Consequences of Departure from Doctoral Study*. Rowman & Littlefield. A book-length study of attrition.

**Unverified claims**

- Not opened again on 2026-12-08, so still dated 2026-10-06: the seven programme handbooks in §P1.3; the IMPRS-IS, Edinburgh, DAAD and EUA pages; every funding row in §P1.5 except the GRFP; the UKRI, EPSRC, ETH, MSCA and ELLIS pages; the application table in §P1.6; the AI Index 2026 and Taulbee faculty figures in §P1.7; and the MRes and industrial-doctorate pages in §P1.8.
- The items already marked (unverified) in the text stay unverified: Berkeley's "5.5–6 years", the DOE CSGF deadline, the 1,909 Taulbee total, the 62.3% Taulbee response rate, the 2019 *Nature* survey methods, and eligibility rules for doctorates by publication.

Next: [PhD research 2: The craft of doctoral research →](00_phd_research_2_the_craft_of_doctoral_research.md)
