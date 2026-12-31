# Chapter 53: The path to a top research lab: roles, signals, preparation

> **Level:** 401. Assumes Chapters 19, 31–32, 36–37 and the research work of Chapters 47–52.
> **Goal:** Choose a research role, build evidence that matches its work, prepare for technical discussions, and make applications grounded in things you can demonstrate.
> **Code:** [CPU evidence experiment](../code/research/ch53_evidence.py), [interview bank](../code/research/interview_bank.md), [research statement](../code/research/research_statement_template.md), [CV](../code/research/cv_template.md), [application workbook](../code/research/application_workbook_53.md), [tests](../code/research/test_research_53.py).

---

You have built transformers. The next problem is making your ability useful to a research team and legible to someone who has never met you. A repository is evidence only when a reader can understand the question, identify your contribution, and check the result. Finishing this tutorial does not establish that you can independently choose valuable research questions or operate a production training system. Those require additional work with external feedback.

This chapter treats hiring as a matching problem under uncertainty, not a reward for completing lessons. Career judgments, suggested preparation schedules, workplace descriptions and readiness criteria are **(my estimate)** throughout; they are advice, not measured hiring laws. Employer and program facts carry **[from docs]** links fetched on **2026-10-06** and rechecked on **2026-12-08**; the [Sources](#sources) section lists each page and what changed. A fetched page can itself be stale. Check the live posting before acting. **[run here]** means the local x86 CPU; **[expected]** marks reader work not executed by the author. No GPU or cloud job was used.

### 🧠 Think: the question behind this chapter

The question is: what evidence lets a stranger check whether I can do research? It is live in the field, not only in hiring. [Pineau et al. (2020)](../paper/explainers/pineau_reproducibility_2003.12206.md) introduced the NeurIPS reproducibility checklist; whether a complete checklist predicts that others can actually understand and rerun a result is still argued. The [FlashAttention explainer](../paper/explainers/dao_flashattention_2205.14135.md) supplies this chapter's technical case: a question with a mechanism and a test. The tempting prior is that a packet with every field filled in is one someone can follow; you will test it on your own portfolio.

**Prediction: ____ (write it in your log before continuing)**. For three of your own artefacts: (a) how many will pass a nine-field evidence audit as you first write them up; (b) your cold readers' total reconstruction score, out of 18 (three packets, three elements, two readers); (c) whether every packet that passes 9/9 is reconstructed at least 2 times in 3.

## 53.1 The landscape: choose the work before the logo

> **Mental model**
>
> ```text
> organization's mission + resources + constraints
>                      ↓
> team's current problem → role → work product → evidence you can show
> ```
>
> **Model:** Choose a team by the work you want to become good at and the feedback it can provide.
> **Misconception replaced:** A famous institution or impressive title specifies your daily work.
> **Do now:** Open a role description and underline its verbs; translate one into a concrete artefact.

What actually happens, step by step: you identify a problem you can contribute to, inspect the role's requirements, compare them with your evidence, and decide which gaps are teachable on the job. Do not begin by collecting company names. Begin with verbs such as diagnose, implement, evaluate, maintain, formulate and deploy. They imply different preparation.

Here is a working taxonomy. The categories overlap: a big-tech organization can also do frontier research; a startup can publish openly. The workplace expectations in this table are **(my estimate)**, offered as questions to verify with a team, not descriptions of every organization in the category.

| Setting | What the category means here | Work experience to investigate (my estimate) |
|---|---|---|
| Frontier lab | An organization pursuing models near the leading edge of capability | Access to ambitious problems may come with confidentiality, expensive dependencies and changing priorities. Ask how junior researchers get feedback and experiment access. |
| Big-tech research organization | Research situated inside a larger technology business | Shared infrastructure and product access may coexist with coordination costs and product obligations. Ask how exploratory work is protected when product deadlines change. |
| Academic lab | A university research group, usually organized around an adviser or principal investigator | Adviser fit, funding and peer feedback can dominate the experience. Ask current members about actual supervision, authorship and project selection. |
| Startup | A smaller organization building a business around a technical opportunity | Broad ownership may accelerate engineering judgment; urgent customer work can displace research. Ask what research means in the team's budget and roadmap. |
| Open-science collective | A community coordinating research through accessible artefacts and collaboration | Public review can build credibility; mentorship and resources may be uneven. Ask what work is active and who can review your contribution. |

**[from docs]** Google DeepMind describes research engineers as combining software, mathematical and research skills to implement and evaluate ideas; its research scientists formulate hypotheses and normally hold a PhD. [Careers and role descriptions](https://deepmind.google/careers/). These are that organization's descriptions, not universal definitions.

Treat job titles as labels whose meaning must be recovered from responsibilities. **Research scientist (RS)** and **research engineer (RE)** are tracks used in this chapter to emphasize different evidence, not a ranking of intellectual worth. **Member of technical staff (MTS)** is especially uninformative without the actual team scope. The following evaluation expectations are **(my estimate)**; confirm the specific interview rubric with recruiting.

| Role | Core contribution to demonstrate | Evidence I would prepare (my estimate) |
|---|---|---|
| Research scientist | Turn uncertainty into a useful research question and a defensible answer | Original question, strongest prior work, discriminating experiments, limitations and next hypotheses |
| Research engineer | Make research ideas work correctly, repeatedly and efficiently | Faithful implementation, debugging record, experiment infrastructure, measured systems improvement |
| Member of technical staff | Whatever the particular role description assigns | A portfolio matched to its actual research, engineering or product responsibilities |
| Applied scientist | Connect a scientific method with a concrete application objective | Baseline, valid evaluation, domain constraints, deployment tradeoff and error analysis |
| ML engineer | Build and operate the model/data/application lifecycle | Reliable pipelines, testing, rollout, monitoring, reproducibility and incident diagnosis |
| Infrastructure/performance engineer | Make computation reliable and efficient | Profiles, bottleneck model, correctness checks, memory accounting and maintenance judgment |
| Alignment/safety researcher or engineer | Define and investigate a specific failure mode or mitigation | Threat model, sound measurement, adversarial tests, utility tradeoffs and carefully bounded claims |

An example: “optimize training” could mean writing a kernel, improving input throughput, diagnosing collective communication, or choosing a better data mixture. Those are distinct jobs. A portfolio showing only a kernel microbenchmark does not establish data judgment. A novel loss function does not establish that you can maintain a cluster. Translate each posting into an evidence request before choosing your lead project.

The PhD question deserves a direct answer. **[from docs]** Anthropic explicitly invites independent research, thoughtful writing and open-source contributions, and describes research and engineering as overlapping work. [Careers](https://www.anthropic.com/careers). That establishes the existence of routes that do not depend exclusively on credentials. It does not establish that every role waives a degree requirement or that self-study has equal odds.

My assessment **(my estimate)**: a PhD can provide structured supervision, sustained research practice, collaborators and references. Public work must supply convincing substitutes for those functions, not merely substitute a blog URL for a degree. An independent researcher applying for RS work needs evidence of question selection and original contribution; a faithful reproduction alone usually leaves that question unanswered. An RE application can lead with implementation and experimental judgment while building a more independent research record.

Read “required” and “preferred” separately. If a posting explicitly requires a qualification you lack, either establish that an equivalent route is allowed or choose another role. Do not use this chapter to rationalize ignoring eligibility. Conversely, do not infer a hard restriction from the educational backgrounds of people whose biographies you happen to find. A biography is not an application policy.

## 53.2 On-ramps without a PhD: inspect the mechanism

> **Mental model**
>
> ```text
> current skill → supervised project / maintained contribution
>                                ↓
>                    feedback + checked output + collaborators
>                                ↓
>                         stronger next application
> ```
>
> **Model:** An on-ramp is valuable when it changes your ability and produces evidence others can inspect.
> **Misconception replaced:** A fellowship name is a ticket into permanent research employment.
> **Do now:** For one program below, record eligibility, current status and the work sample you could submit.

What actually happens, step by step: distinguish a paid position from a grant, a cohort from an open community, and an opportunity from a current opening. Then check eligibility and practical constraints. Finally, assess whether the program supplies what you lack: supervision, research time, technical peers, compute or a chance to collaborate.

[Chapter 55 §55.10](55_safety_alignment_and_responsible_research.md#5510-how-to-get-into-safety-work) maps the on-ramps into safety work specifically.

The snapshot below deliberately avoids acceptance-rate estimates. The “signal to prepare” column is **(my estimate)**, inferred from the work involved, not an official scoring rubric. Dates and eligibility in the middle column are **[from docs]** from the linked pages.

| Route | Fetched requirements and timing [from docs] | Signal to prepare (my estimate) |
|---|---|---|
| [Anthropic Fellows](https://alignment.anthropic.com/2025/anthropic-fellows-program-2026/) | The current announcement describes four-month empirical safety projects; no PhD, prior ML experience or publications required. It says applications are rolling, with October 18 for its January cohort (fetched 2026-10-06, twelve days before that date). The deadline sentence does not give a year; verify the linked application. | Technical fundamentals, ability to make progress on ambiguous problems, and a concrete reason to work on safety |
| [OpenAI Residency](https://openai.com/residency/) | As fetched on 2026-10-06: six-month program; 2026 applications closed. Welcomes self-taught/nontraditional applicants with a building record. Residents are full-time employees and cannot remain actively enrolled in school; San Francisco-based, with no remote residency. On 2026-12-08 this URL redirected to OpenAI's general research page, which does not describe a residency, so every detail in this cell is **(unverified)** today. Look for a current posting on OpenAI's careers site before you plan around it. | Rapid learning demonstrated by working prototypes and a defensible research direction |
| [Google DeepMind Student Researcher](https://deepmind.google/student-researcher-program/) | Requires enrollment in a bachelor's, master's or PhD program. Paid, in-person, 12–24 weeks, five days weekly; the directly fetched page labels its cycle 2026–2027 and directs applicants to current location/degree postings. | Strong relevant coursework or equivalent demonstrated skill, plus a focused project |
| [MATS FAQ](https://www.matsprogram.org/faq) | Applicants must be at least 18 by the start; all backgrounds and US/non-US citizens eligible. Winter 2027 deadline was September 6, 2026; program January 19–April 10, with a stated 12-week, 40-hour weekly commitment, in person in Berkeley, CA and London, UK; remote or part-time participation is possible depending on circumstances and mentor (fetched 2026-10-06). | A tractable safety question, technical execution and fit to a mentor's research stream |
| [Cohere Labs Scholars](https://cohere.com/research/scholars-program), now [Cohere internships](https://cohere.com/careers/internships) | On 2026-12-08 the Scholars URL redirected to Cohere's internship page, and that page does not name a Scholars program. The internship page lists status "Open", says "Applications for summer internships will open January 2027", requires applicants to be "Currently enrolled undergrad, Master's or PhDs, or recent grads", prefers "full-time internships (40 hours per week)" and calls Cohere "remote-friendly". The October description of the Scholars program (remote-first, paid, full-time, no prior research experience required) is **(unverified)** today. | Engineering strength, creative thinking and ability to complete a mentored investigation |
| [EleutherAI evaluation-harness contributions](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/CONTRIBUTING.md) | The fetched contribution guide describes contributions to evaluation tasks and maintained integrations. This is an open-source contribution route, not an enrollment offer or funded fellowship. It does not establish a cohort deadline. | Correct evaluation implementations, useful tests and responsiveness to review |
| [ML Collective](https://mlcollective.org/community/) | Open Collab offers informal participation. Its Lab asks prospective members to bring a specific project and commit to progress presentations; the page directs them to arrange an entry presentation. No cohort deadline is stated there. | A concrete question, visible progress and useful collaboration |

**[from docs]** The [Anthropic Fellows job description](https://job-boards.greenhouse.io/anthropic/jobs/5183044008) additionally requires Python fluency and full-time availability, plus work authorization and physical presence in the US, UK or Canada. It says the fellowship cannot sponsor visas and does not guarantee a permanent offer. Its listed assessment includes technical interviews and a research discussion. Read the fellowship-specific logistics; the page explicitly separates them from permanent-employee policies.

These programs solve different problems. The DeepMind student route is a route without a *completed PhD*, not without enrollment. An open-source project offers a chance to contribute, not a mentor or salary. Cohere's route changed between the two fetches: in October it was a Scholars program open to people outside education, and in December the same address led to internships that require enrollment or recent graduation. Treat that as the normal rate of change for every row.

Fatima Fellowship's fetched [page](https://fatima.institute/about) exposed no readable current eligibility or dates, so it is **(unverified)** and not listed. An honest blank in your opportunity spreadsheet is better than a deadline reconstructed from old announcements.

**[from docs]** MATS says applicants may not use LLMs to write application content unless a specific form or work test permits it. [FAQ, LLM usage](https://www.matsprogram.org/faq). The templates in this chapter are learning aids, not permission to submit generated answers. Read every program's current rules yourself.

For open-source maintainership, start with a problem you can reproduce: read the contribution instructions, propose a bounded fix, respond to review, and stay available when the change causes trouble. **Maintainership** is continuing responsibility for quality and users, not a title earned by one merge **(my estimate)**; [Chapter 51](51_contributing_to_open_source.md) is the companion.

Standout public work needs a point. Reproducing a compute-allocation trend from the [Chinchilla explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md) and showing it disappears after matching learning-rate schedules in a small setting can be useful if the comparison is trustworthy; calling the tiny study a new scaling law would make it less credible.

**PhD research.** What a doctorate requires, pays and costs is [PhD research 1 §P1.5–P1.8](00_phd_research_1_what_a_phd_is.md#p15-funding-who-pays-you-controls-your-time); what lab postings say about needing one, and the industry–academia bridges, is [PhD research 3 §P3.13–P3.14](00_phd_research_3_phd_research_in_ai.md#p313-industry-labs-and-academia-roles-residencies-fellowships-internships).

## 53.3 Hiring signals mapped to this tutorial

> **Mental model**
>
> ```text
> capability → observable behavior → saved evidence → independent check
>       ↑                                                 |
>       +---------------- feedback -----------------------+
> ```
>
> **Model:** A signal is useful when it reduces uncertainty about a particular capability.
> **Misconception replaced:** Finishing chapters, listing tools or collecting stars demonstrates research ability.
> **Do now:** Replace one skill on your CV with a link to behavior that demonstrates it.

What actually happens, step by step: list the target role's responsibilities, select evidence for each, and ask what a skeptical reviewer still cannot infer. A **signal** here is an observable fact used to reason about otherwise hidden ability. There is no universal conversion from repositories to hiring probability. All signal-to-role judgments below are **(my estimate)**.

| Signal | Evidence the reader can produce | Chapters that build it |
|---|---|---|
| Can reproduce a paper | Configuration, baseline, divergence from the original, seeds and a write-up someone can rerun | [23](23_reproducing_the_paper.md), [36](36_experiments_one_gpu_to_many.md), [49](49_reproducing_papers.md) |
| Understands systems | Correctness-checked kernel, profiler trace, bottleneck model and end-to-end measurement | [31](31_cuda_for_pytorch_users.md), [32](32_profiling_and_optimization.md), [36](36_experiments_one_gpu_to_many.md) |
| Has research taste | Ranked pitches with falsifiers, rejected alternatives and a finished investigation | [48](48_research_taste.md), [52](52_your_research_project.md) |
| Writes clearly | Claim-first post with labelled figures, methods and limitations | [50](50_producing_public_work.md), [54](54_communicating_like_a_researcher.md) |
| Collaborates | Reviewed PRs, issue diagnosis, review responses and follow-through | [51](51_contributing_to_open_source.md) |
| Owns training behavior | Resume test, learning curves, diagnosis log and failed hypotheses | [19](19_build_a_modern_gpt.md), [36](36_experiments_one_gpu_to_many.md), [37](37_capstone_training_runs.md) |
| Evaluates responsibly | Preserved predictions, matched comparisons, uncertainty and failure slices | [37](37_capstone_training_runs.md), [42](42_evaluation.md) |
| Understands mechanisms | Derivation, small implementation and an intervention that could refute an explanation | [8](08_math_deep_dive.md), [15](15_backprop_by_hand.md), [20](20_inside_a_trained_transformer.md) |
| Exercises safety judgment | Threat model, adaptive test, benign utility comparison and bounded conclusions | [24](24_post_training.md), [42](42_evaluation.md), [52](52_your_research_project.md) |

The chapter numbers identify preparation, not credentials. A copied tutorial implementation proves you followed instructions. Your contribution becomes visible when you diagnose a new failure, design a meaningful comparison, explain an unexpected result, or improve code in response to another person's needs. Preserve attribution. “I reproduced and extended this tutorial's experiment” is both accurate and useful.

Use the [Chapter 36.1 run contract](36_experiments_one_gpu_to_many.md#361-an-experiment-starts-with-a-question): resolved configuration, logs, metrics, environment and completion state belong together. For training, include restart state. For a numerical toy, explain why there is no checkpoint. A filename containing “best” is not a selection policy; record how it was chosen. Do not let an application deadline turn your best validation sample into a general performance claim.

A useful audit asks whether a stranger can move backward from a CV bullet to the figure, from the figure to the raw observations, and from the observations to the command and inputs. Then ask whether that chain actually answers the question. Provenance without design validity is organized confusion. Design validity without accessible evidence asks the reader to trust you unnecessarily.

That audit is a research question with a measurable answer: can a stranger walk the chain? The chapter's control (the 🔬 block after §53.8) shows only that a checker detects missing fields and an altered hash; it does not show that anyone could follow a complete packet. Your cold-read table does.

## 53.4 The portfolio: make inspection easy

> **Mental model**
>
> ```text
> landing page → claim + contribution → result → reproduction → limitations
>       recruiter view          technical reviewer view          collaborator view
> ```
>
> **Model:** A portfolio is a short route from a relevant claim to inspectable work.
> **Misconception replaced:** More projects, badges and architecture names make a stronger application.
> **Do now:** Open your strongest repository logged out and find its central claim and run command.

What actually happens, step by step: choose a role, select a small set of artefacts, order them by relevance, and provide increasing depth. The first page answers what you investigated and what you learned. A deeper page explains how. Raw data and code let someone check the work. Do not make every visitor read your entire lab notebook before learning the result.

Use the following five-artefact portfolio as a design target **(my estimate)**. These are evidence functions; several can live in one coherent project. A finished, focused investigation is preferable to manufacturing unrelated repositories to fill the table.

| Artefact | RE emphasis (my estimate) | RS emphasis (my estimate) |
|---|---|---|
| Reproduction package | Faithful implementation, tests, reproducible environment and diagnosed mismatches | Which claim was tested, what assumptions mattered, where the evidence supports transfer |
| Systems investigation | Profiles, controlled change, correctness, realistic workload and operational limits | An explanatory hypothesis connecting the bottleneck to a broader research question |
| Original research report | Useful implementation plus clear experiments and failure analysis | Novel question or insight, strong alternatives, ablations and a defensible conclusion |
| Collaborative contribution | Review history, maintainability, integration and follow-through | Intellectual contribution, changed judgment after critique and honest attribution |
| Explanatory piece and talk | Teach the implementation and debugging decisions from first principles | Explain the problem's importance, competing explanations and a discriminating next test |

Consider a tiled-attention project. An RE presentation leads with a correct implementation, numerical tests, memory behavior and the boundary between a teaching loop and a production kernel. An RS presentation leads with the question about resource use, competing explanations and what the experiment establishes. Both must understand the other side. Merely replacing one title with another does not change the evidence.

Your GitHub profile should point to these artefacts with sentences describing their purpose. **[from docs]** GitHub supports a profile README through a public repository matching your username with a README in its root. [Profile README documentation](https://docs.github.com/en/account-and-profile/how-tos/profile-customization/managing-your-profile-readme). The documentation explains the mechanism; my recommendation **(my estimate)** is to use the space for a research focus, selected work and a contact link rather than a wall of tool logos.

On a personal site, make the same work readable without cloning: stable URLs, dates, a concise result, captioned figures, limitations and source links. Label corrections, and never present a blog post as a paper or a submitted paper as accepted.

The [research statement template](../code/research/research_statement_template.md) is for a one-page explanation of your direction. Start with a question, explain why resolving it would matter, summarize what you have measured, and propose the next experiment. An independent researcher can write this without pretending to have a formal lab affiliation. The point is to connect work already completed to a direction someone might support.

For example, a statement about evaluation might ask whether a model ranking survives changes in prompt format, name the fixed models, items and prompts behind the observed sensitivity, and propose a held-out prompt family that could contradict it. “I want to make AI better” tells a collaborator nothing about what to do next.

Use the [CV template](../code/research/cv_template.md) to write evidence-first bullets. State the observable outcome, your action, the comparison conditions and the link. For this chapter's exercise, a truthful bullet would say: “Implemented a CPU attention-equivalence check and evidence-packet audit; reproduced the recorded numerical results and detected an altered output hash.” If you only ran the provided code, replace “implemented” with “ran and inspected.” Ownership words carry technical meaning.

Do not invent impact numbers because a résumé guide demands them. A shipped behavior with a regression test is concrete without a percentage; a speedup needs hardware, workload, baseline, timing method and tolerance; a research contribution needs your insight separated from others'.

Before sharing, use the [portfolio audit in the workbook](../code/research/application_workbook_53.md). It exists as a file so you can reuse it without treating a chapter paragraph as a form. Have a technically capable reader attempt the reproduction. Record where they got stuck; those failures reveal missing assumptions that you can no longer see because the project is familiar.

Framed as a research result: the question is whether your portfolio makes inspection easy, and your own reading cannot answer it, because familiarity hides the gaps. The answering measurement is a cold reader's reconstruction of claim, command and limitation, set beside the mechanical audit. If complete packets fail the cold read, more fields are not the fix; order and wording are.

## 53.5 Interviews: rehearse reasoning under constraints

> **Mental model**
>
> ```text
> unfamiliar prompt → clarify → model the problem → implement or design
>                                                 ↓
>                           test → explain tradeoffs → revise with feedback
> ```
>
> **Model:** Interview preparation trains you to expose competent reasoning while producing correct work.
> **Misconception replaced:** Memorizing enough answers substitutes for understanding or guarantees an offer.
> **Do now:** Solve a small problem aloud, then identify where your explanation hid an assumption.

What actually happens, step by step: obtain the role-specific interview description, identify the abilities each stage samples, practice those abilities with feedback, and retain a record of errors. Do not assume every organization uses the same loop. A take-home might replace a live exercise; a research presentation might be central for one role and absent for another.

Rehearse the whiteboard and discussion parts with [Chapter 54 §54.3](54_communicating_like_a_researcher.md#543-whiteboard-skills-deriving-out-loud) (deriving out loud) and [§54.4](54_communicating_like_a_researcher.md#544-research-discussions) (research discussions).

**[from docs]** OpenAI's published guide describes application review, introductory calls, team-dependent skills assessments, final interviews and a decision. Assessments can include pair coding, take-homes or technical tests; permitted AI tools vary by interview. Engineering assessment includes code quality, performance and testing. [Interview guide](https://openai.com/interview-guide/). **[from docs]** Anthropic describes technical live coding with tools such as Colab and CodeSignal, and conversations about experience and motivation. [Careers](https://www.anthropic.com/careers). Neither page establishes a universal list of questions.

The table below is a preparation map **(my estimate)**, not a claim that every named lab uses all these stages.

| Stage | What to practice (my estimate) | A concrete failure to avoid |
|---|---|---|
| Recruiter screen | Brief account of your background, target work and practical constraints | Giving an autobiography without explaining relevance |
| Coding | Correct implementation, invariants, complexity, tests and response to hints | Silent guessing or premature optimization |
| ML/system design | Requirements, resource estimates, architecture, failure modes and validation | Listing fashionable components without a workload |
| Research discussion | Question, alternatives, methods, result, ownership and falsifiers | Presenting a correlation as a mechanism |
| Take-home | Scope control, baseline, tests, measured improvement and handoff | Spending unlimited time on presentation while the core result is broken |
| Collaboration/values conversation | Specific decisions, disagreements, feedback and accountability | Reciting value statements or claiming never to have made a mistake |

### An eight-week coding plan

The duration is a planning estimate, not a factual hiring timeline. Use this eight-week sequence **(my estimate)** alongside research work; compress only topics you can demonstrate, and repeat weeks where gaps remain. **[from docs]** MIT's [Introduction to Algorithms](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/) provides lectures and problem sets. Python's [collections documentation](https://docs.python.org/3/library/collections.html) and [heapq documentation](https://docs.python.org/3/library/heapq.html) provide the standard-library reference. These are named resources, not a promise that their exercises match an employer's questions.

| Week | Focus | Evidence of understanding to keep (my estimate) |
|---|---|---|
| 1 | Arrays, strings, dictionaries, sets and asymptotic cost | Explain a frequency-counting solution, its memory cost and malformed-input behavior |
| 2 | Sorting, binary search, two pointers and interval reasoning | State the search invariant and test boundaries before executing |
| 3 | Stacks, queues, linked structures and heaps | Implement a bounded top-k stream and explain why the heap's root matters |
| 4 | Trees, graph representations, breadth/depth-first search | Diagnose a disconnected graph and avoid revisiting cycles |
| 5 | Dynamic programming and recursive subproblems | Derive state, transition and base cases before writing a table |
| 6 | Testing, API design and debugging unfamiliar code | Repair a parser or scheduler from a failing test, with a narrow patch |
| 7 | ML-flavored implementation | Build stable softmax, batching, masking and metric aggregation; explain shapes |
| 8 | Mixed mock interviews and targeted repair | Re-solve previously failed problems from a blank file while narrating decisions |

For each practice problem, first restate inputs, outputs and assumptions. Work a tiny example. Describe a simple solution, then improve it only when the constraints justify improvement. Write tests for empty inputs, ties, boundary values and an adversarial case. Explain time and space complexity in terms of meaningful variables. Finish by revisiting the assumptions rather than merely announcing that the code runs.

An error log is more useful than a solved-problem count **(my estimate)**. Separate “did not know the algorithm” from “knew it but violated the invariant,” “could not translate it into code,” and “failed to communicate.” Each requires a different fix. Repeating easy familiar problems can make practice feel fluent while preserving the exact failure that will recur under pressure.

### ML system design: make every component answer a requirement

Use the framework in the [application workbook](../code/research/application_workbook_53.md): requirement and metric, workload, resource arithmetic, architecture, failure handling, validation, unresolved question. It is my proposed framework **(my estimate)**. Define **service-level objective (SLO)** as a measurable target for service behavior, such as a latency limit under a specified load. Define **tail latency** as latency in the slow end of the distribution, not the mean.

The following numerical assumptions are deliberately illustrative **(my estimate)**. They are not measured performance of a Spark, a cloud GPU or an employer's system. Arithmetic was executed locally:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/ch53_evidence.py numbers
```

**[run here]** Arithmetic from stated assumptions; saved in numbers.txt (local/historical artifact omitted):

```text
Illustrative design assumptions; decimal GB; not hardware measurements.
7B bf16 weights GB: 14.0
7B specified Adam state budget GB: 112.0
7B at 140B tokens training FLOPs (6ND): 5.88e+21
70B bf16 weights GB: 140.0
70B ideal 4-bit weights GB: 35.0
KV bytes/token (80 layers, 8 KV heads, d=128, bf16): 327,680
KV GB for 32 requests x 4096 tokens: 42.95
Concurrent decoders for 1000 output tok/s at 25 tok/s each: 40
Paired eval accuracy A/B: 80%/84%; net gain: 4%
Paired discordant counts: B-only=12, A-only=8; both-correct=72, neither=8
Ten-minute talk segments: 1+2+3+2+1+1 = 10 minutes
```

**Worked prompt: design a training pipeline for a 7B model.** First ask whether this means pretraining or adapting existing weights. Establish the objective, tokenizer, data rights, sequence distribution, evaluation and available compute. For an illustrative pretraining design, choose a dense decoder and define the data/token budget before discussing accelerators.

The weight calculation is parameter count times bytes per parameter. Under the specified optimizer layout, count bf16 weights and gradients plus fp32 master weights and two fp32 Adam moments: that produces the printed 112.0 decimal GB before activations, temporary buffers, allocator overhead or communication. Some implementations use a different layout; inspect the actual optimizer. This accounting is not proof that the training job fits a machine.

Approximate training compute with $C\approx6ND$, where $N$ is parameters and $D$ is training tokens. **[from docs]** This dense-model allocation approximation is used in the [Chinchilla paper](https://arxiv.org/abs/2203.15556); read the [local explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md) for its assumptions. Our token budget is an illustrative design input, not a universal optimum. Converting FLOPs into elapsed time requires sustained throughput for the actual workload, plus non-compute overhead. A vendor peak does not supply that measurement.

Then draw ingestion, validation, deduplication, tokenization, immutable shards, training, checkpoints and evaluation. Each boundary should have a versioned contract. Explain how workers partition data and how resume restores both optimizer and data position. Choose parallelism only after the memory model identifies what does not fit. Explain how you would test the distributed reduction against a small reference calculation.

A good handoff includes a CPU smoke test, a small accelerator correctness run, a measured capacity/profiling run, and a gated longer run operated under the project's compute rules. **[expected]** These are proposed design stages, not runs performed for this chapter. Name the decision each stage enables. If data quality dominates held-out error, improving a kernel may not be the highest-value next step.

**Worked prompt: serve a 70B model at 1k tok/s.** Clarify whether the target is aggregate output tokens per second, per-request speed, or input processing. Specify context lengths, output lengths, concurrent arrivals, latency targets, quality constraints and uptime expectations. A requirement without these distinctions is underspecified, and noticing that is part of the solution.

The printed weight budgets give a starting point. The ideal four-bit budget excludes scales, metadata and runtime working space. For an illustrative architecture with the stated layers and KV heads, cache bytes per stored token are

$$m_{KV}=2L H_{KV} d_h b,$$

where the leading factor counts keys and values, $L$ is layers, $H_{KV}$ is KV heads, $d_h$ is head width and $b$ is bytes per element. The recorded cache example shows why fitting weights alone is insufficient. This architecture is an assumption, not an assertion about every model described as 70B.

At an assumed average decode rate of 25 output tokens per second per active request, aggregate 1000 requires roughly 40 actively decoding requests by arithmetic. That does not prove a device can sustain that batch, that arrivals keep it occupied, or that users receive acceptable latency. The rate itself must be benchmarked under realistic prompt/output lengths and scheduling.

Propose a queue with admission control, a scheduler, separate measurement of prefill and decode, bounded KV allocation and cancellation handling. **[from docs]** PagedAttention addresses cache allocation and sharing in serving; it is not a universal throughput guarantee. [Paper](https://arxiv.org/abs/2309.06180), [local explainer](../paper/explainers/kwon_vllm_pagedattention_2309.06180.md). Explain what happens when the cache fills and when a worker fails. Preserve model/tokenizer revisions, monitor quality after quantization, and use load tests before choosing a replica count.

**Worked prompt: design an evaluation system.** Start with the decision the evaluation supports. Comparing research variants requires controlled comparisons; a release gate also needs explicit unacceptable failures and responsible reviewers. Specify the unit of analysis, sampling population, reference labels and scoring rule. Store item-level outputs rather than only aggregate scores.

The illustrative paired example has 100 items: 72 both-correct, 12 correct only for B, 8 correct only for A and 8 neither-correct. Thus A scores 80% and B 84%; the difference is four **percentage points**, not evidence by itself of a reliable general improvement. Preserving disagreements reveals what changed. This is arithmetic on a constructed example, not a sampled model evaluation.

Build a versioned dataset registry, execution workers, immutable predictions, scoring code, paired comparisons and a report. Keep development and final evaluation separate. Resample at the appropriate independent unit when estimating uncertainty; related prompts from one document may require cluster treatment. Training-seed variation and evaluation-item variation answer different questions. [Chapter 42](42_evaluation.md) is the statistical treatment; the [BLEU explainer](../paper/explainers/post_clarity_bleu_1804.08771.md) supplies a case study in reproducible metric reporting. **[from docs]** The [original paper](https://arxiv.org/abs/1804.08771) examines sensitivity to reporting and preprocessing choices.

If model judging is involved, validate against human judgments, inspect disagreements and retain judge prompts/revisions. If safety is involved, state the threat model and include benign utility. Specify what triggers escalation and who owns the decision. A dashboard is the final presentation layer; the hard work is making its numbers mean what the decision-maker thinks they mean.

### Fundamentals, research discussion and take-homes

The [interview bank](../code/research/interview_bank.md) contains **60 questions with model answers**, grouped into attention/transformers, optimization, numerics, data, distributed training, inference, evaluation, post-training and safety. These are original practice prompts, not reports of employer interview questions. Cover the answer, explain the mechanism, derive a small case, and describe a test that would expose your own misunderstanding. Knowing “FlashAttention is exact” is incomplete if you cannot distinguish mathematical equivalence from floating-point equality or explain what memory is saved.

Prepare your project as a ten-minute discussion **(my estimate)** using the timing allocation above (only its sum was checked): one minute for question and stakes, two for prior work and hypothesis, three for design and result, two for alternatives, one for limitations and one for next work. Rehearse with someone allowed to interrupt. Keep a deeper appendix containing raw curves, exact configurations, negative results and attribution.

Anticipate “why not X?” by explaining the reason for a comparison, not defending your project emotionally. For the attention exercise: why not simply use the optimized library? Because the teaching experiment tests understanding of the online normalization invariant; production performance requires a different implementation and measurement. Why not call numerical agreement a reproduction of the whole paper? Because it tests only forward equivalence on tiny inputs, not the paper's performance claims. Why those seeds? They make a small controlled check repeatable, not representative of every possible input.

For take-homes, first confirm the deliverable, time expectation, allowed libraries and AI policy. Build the smallest correct baseline. Add tests that challenge likely failures. Make one justified improvement and retain the comparison. End with a readable handoff naming what works, what does not, and what you would do with more time. That ordering is my recommendation **(my estimate)**; follow the actual instructions when they differ.

A collaboration conversation deserves similar specificity. Describe a disagreement about a baseline, what evidence each person had, what test resolved it, and what you changed. If you caused a failure, state the impact and correction. Do not fabricate a team story because your work has been independent. A thoughtful response to an external issue or review can show how you handle feedback without inventing employment history.

## 53.6 Applications: connect evidence to a real need

> **Mental model**
>
> ```text
> team need ← short relevant claim ← linked artefact ← your actual contribution
>      ↓
> application → conversation → mutual assessment → decision → next evidence
> ```
>
> **Model:** An application helps someone decide whether a specific conversation is worth having.
> **Misconception replaced:** Strong adjectives, repeated messages or a referral can substitute for relevant work.
> **Do now:** Delete a self-description from a draft note and replace it with an observable contribution.

What actually happens, step by step: choose a current role, identify its central need, link your closest evidence, explain your ownership, and state practical availability. Keep the cover note short enough that the main connection is visible immediately. Use the [workbook outline](../code/research/application_workbook_53.md) to draft in your own words, subject to the recipient's rules.

My suggested structure **(my estimate)** is a specific role and problem, a relevant result with an artefact link, your personal contribution and its scope, and why the team's next problem fits. A useful example would connect an evaluation-infrastructure role to a reviewed fix for incorrect sample weighting, with a regression test and explanation of impact. “Passionate about cutting-edge AI” communicates neither competence nor relevance.

A referral is best understood as someone attaching their judgment to your work **(my estimate)**. Ask a collaborator who has actually seen you contribute whether they know the work well enough to recommend you. Give them the role and a compact evidence summary; make declining easy. Do not ask strangers to vouch for abilities they cannot assess. A name in a form is not equivalent to a substantive recommendation.

Cold outreach can be worthwhile when it contains something the recipient can evaluate **(my estimate)**. Read their relevant public work, make a specific observation, provide a single useful artefact and ask an answerable question. For example, ask whether your controlled small-model test misses an assumption in their comparison, rather than asking broadly how to become a researcher. The technical detail should demonstrate that you did the work, not create homework for them.

Do not attach large unsolicited archives or require a meeting to understand the question. Keep follow-up restrained; no response is not permission for repeated contact. Public issue trackers should contain project-relevant information, not job requests disguised as bug reports. These are collaboration recommendations, not claims about any organization's referral policy. This chapter sends no messages or applications.

Timelines are uncertain. **[from docs]** OpenAI's guide describes roughly week-scale responses at several stages and a typical final interview block of four to six hours over one to two days. [Interview guide](https://openai.com/interview-guide/). Those are stated expectations, not guarantees. Record the recruiter's actual dates. My planning advice **(my estimate)** is to maintain several appropriate options rather than make your finances depend on one process finishing on schedule.

When discussing an offer, first understand role scope, manager support, research access, location expectations and publication constraints. Then compare compensation components separately: base pay, variable pay and equity are not interchangeable. My negotiating advice **(my estimate)** is to make a clear request with a reason, ask which components can change, and get the final terms in writing. Do not invent competing offers. No salary benchmark or equity valuation is asserted here; role, location and contract terms require current evidence and, where needed, qualified advice.

Rejection supplies incomplete information. Separate stages in your log: no response, screen rejection, coding failure, research-discussion mismatch, or a stated eligibility constraint. Some failures suggest a concrete repair; others reveal little about ability. **[from docs]** Anthropic says it cannot provide résumé/interview feedback and permits reapplication after twelve months, or sooner after material changes in experience or skills. [Careers FAQ](https://www.anthropic.com/careers). Do not generalize that interval to other employers.

Before reapplying, write what has materially changed: a completed investigation, sustained open-source work, a repaired technical weakness, or a better-matched role. Reformatting the same evidence is not necessarily an improvement. Avoid trying to infer hidden hiring rules from a single rejection; there are many unobserved variables, including what the team currently needs.

## 53.7 An eighteen-month roadmap with observable gates

> **Mental model**
>
> ```text
> foundations → reliable experiments → independent question → outside critique
>      ↖                   repair gaps                          ↓
>       +------------------------------------------------ applications
> ```
>
> **Model:** Advance when you can demonstrate the next capability; use the calendar to organize work, not certify readiness.
> **Misconception replaced:** Studying for a fixed duration guarantees a research job.
> **Do now:** Mark the first gate below you cannot yet demonstrate and choose its smallest missing artefact.

What actually happens, step by step: diagnose your current level, reserve sustainable time, sequence dependencies and seek feedback before scaling effort. The eighteen-month roadmap is entirely **(my estimate)**. It is neither a required duration nor a forecast of employment. A reader with substantial software experience may start later in the sequence; someone learning programming may need longer. Your constraints matter more than matching the table.

The Gantt-style columns are month ranges. A filled cell indicates the activity receives deliberate attention; a dash means it is not the main scheduled focus, not that it is forbidden. The table stitches the entire tutorial together for a reader planning from the beginning.

| Activity | M1–3 | M4–6 | M7–9 | M10–12 | M13–15 | M16–18 |
|---|---|---|---|---|---|---|
| Parts I–II: foundations and models | █ | █ | repair | — | — | — |
| Part III: Spark, CUDA and profiling | — | █ | █ | use | use | use |
| Part IV: experiment contract/capstone | — | start | █ | repeat | — | — |
| Part V: data, numerics, eval, code | — | — | █ | █ | targeted | targeted |
| Part VI: research craft | log | read | taste | reproduce | project | package |
| Paper reproductions | — | small | █ | █ | confirm | maintain |
| Open-source collaboration | observe | small fix | review | █ | own area | maintain |
| Independent project | questions | — | pitches | pilot | █ | finish |
| Write-ups and spoken explanation | notes | notes | report | report | critique | portfolio |
| Interview preparation | — | — | diagnose | coding | mocks | targeted |
| Applications and conversations | map | — | learn | eligible routes | focused | focused |

At the early gate, rebuild and train the small transformer, explain the loss and masking, and diagnose an intentionally broken example. The output should be an explanation plus a working test, not screenshots of successful cells. [Chapter 15](15_backprop_by_hand.md) and [Chapter 19](19_build_a_modern_gpt.md) support this foundation. If you cannot explain why a gradient is wrong, adding more model names to your reading list is unlikely to fix the gap.

At the experiment gate, run and resume a controlled job, preserve configuration and data identity, and compare variants under a declared budget. Use [Chapter 36](36_experiments_one_gpu_to_many.md) and the reader-operated [capstone](37_capstone_training_runs.md). Separate “I can operate the script” from “I understand why this comparison answers the question.” Explain both to another person.

At the research gate, complete a reproduction and show a discrepancy or limitation you investigated honestly. Formulate an original follow-up whose result could change your belief. The [Chapter 48](48_research_taste.md) pitches and [Chapter 52](52_your_research_project.md) project should connect: the final project should reveal why you selected that question over alternatives.

You are ready to apply to a well-matched RE role when you can implement, test, diagnose and explain relevant work, and someone else can inspect a substantial contribution **(my estimate)**. You are ready for an RS-oriented conversation when you can additionally defend a research question, situate it against strong alternatives and explain what your evidence adds **(my estimate)**. Neither criterion says you are guaranteed to pass a specific hiring bar.

Keep an external feedback loop. Ask a collaborator to review a claim, attempt a reproduction or challenge your baseline. Review your think/do/build/speak/act skills monthly using the study guide's matrix ([Chapter 38](38_study_guide.md), `code/research/skills_matrix.md`). A calendar packed with solitary reading can conceal the missing capability: responding productively when another person finds a flaw.

**A longer horizon.** [PhD research 4](00_phd_research_4_a_self_directed_phd.md) extends this roadmap into a gated 24–36-month self-directed program whose month-18 decision is this roadmap's final column.

## 53.8 Honest risks and alternatives

> **Mental model**
>
> ```text
> goal: do valuable research
>     ├─ research lab role
>     ├─ adjacent engineering role + growing research responsibility
>     ├─ academic training / research employment
>     └─ independent work + collaborators + sustainable resources
> ```
>
> **Model:** Preserve several ways to develop the same capabilities while testing which environment fits.
> **Misconception replaced:** Missing one prestigious hiring outcome makes the entire research path worthless.
> **Do now:** Name an adjacent role that would strengthen your weakest relevant skill and identify its actual work product.

What actually happens, step by step: identify constraints you cannot ignore, compare routes by the work and feedback they provide, and keep enough financial and personal stability to continue. These judgments are **(my estimate)**. Selectivity, hiring needs and mentorship quality are not under your full control. This chapter provides no acceptance probability and no claim that effort overrides structural barriers.

Adjacent roles can build the same skills: backend engineering for reliable experiment services, data engineering for provenance, performance engineering for memory and communication, evaluation engineering for measurement, applied ML for deployment judgment. Choose by actual responsibilities; an “AI” title with little technical ownership may teach less than a demanding systems role.

Remaining independent is a real option if you can sustain it **(my estimate)**: keep projects small enough to finish, obtain external criticism, and count time and uncertainty as costs, not only compute.

Academic training can be appropriate when you need sustained supervision in a particular area **(my estimate)**; judge the adviser, project, funding and current members' experience, not the institution's name, and check each program's official pages.

| Symptom | Likely issue to investigate (my estimate) | Concrete response |
|---|---|---|
| Many applications, no conversations | Role mismatch, missing eligibility, weak presentation or simply an opaque process | Compare postings with evidence and obtain an independent CV review |
| Screens pass, coding fails | Implementation fluency or reasoning under constraints | Replay errors by category and practice targeted blank-file solutions |
| Research talks become defensive | Weak baseline rationale or unclear scope | Write the strongest alternative explanation before the next rehearsal |
| Projects never finish | Question exceeds resources or stop rule is absent | Narrow the claim and define the smallest decisive result |
| Public work gets little feedback | Artefact hard to inspect or no specific audience | Ask a relevant collaborator one bounded technical question |
| Strong work, no offer | Unobserved fit or hiring constraints may dominate | Maintain alternatives; seek actionable feedback without inventing a cause |

No table can diagnose a person from an outcome. Use it to generate tests, not labels. Preserve the work that remains valuable across outcomes: reproducible experiments, clear explanations, maintained software and relationships grounded in collaboration.

**The doctoral routes in full** (full-time, MRes, part-time, industrial, by publication) are compared in [PhD research 1 §P1.8](00_phd_research_1_what_a_phd_is.md#p18-alternatives-the-same-apprenticeship-by-other-doors).

### 🔬 Do: an experiment, end to end

**Research move: validating a measuring instrument.** You test whether the packet audit's score predicts what it stands for (a stranger can reconstruct your claim) on your own portfolio, with a second rater as the variance check.

**Control first [run here]:** the chapter's evidence ablation confirms the checker detects missing fields and an altered hash.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/ch53_evidence.py experiment --out work/chapters/ch53/evidence
```

Reference output, saved in stdout.txt (local/historical artifact omitted):

```text
seed max_abs_error
0 5.551e-16
1 3.331e-16
2 3.331e-16
packet checks_passed/total missing_or_inconsistent
abridged 3/9 seeds,command,environment,limitations,source_sha256,result_sha256
complete 9/9 -
tampered 8/9 result_sha256
Scope: evidence completeness and hash consistency, not hiring probability.
```

**Hypothesis.** On your own portfolio, a packet that passes 9/9 is reconstructed by a cold reader (claim, command, limitation) at least 2 of 3 times. **Prediction.** Copy your 🧠 prediction into `work/chapters/ch53/log.md` as a `Prediction:` line before writing any packet.

**Design.** Choose three artefacts from your `work/chapters/chNN/` (for example Chapters 51, 52 and 42). For each, write `work/chapters/ch53/packets/<name>.json` with the nine fields of [`ch53_evidence.py`](../code/research/ch53_evidence.py) plus `source_path` and `result_path`; take the two hashes from `sha256sum`. Before any cold read, write `key.md`: one line each for claim, command and limitation. Then give each packet *alone* to two raters who have not seen the project (two fresh Claude or Codex sessions, or a peer and one session) with: "Using only this packet, state in one line each the claim, the command that reproduces it, and its main limitation." Save replies in `coldread/`; score each element 1 or 0 against your key in `scores.csv` (`packet,rater,claim,command,limitation`). **[run here]** once scored:

```bash
.venv/bin/python - <<'PY' | tee work/chapters/ch53/validation.txt
import csv, json, pathlib, sys; sys.path.insert(0, 'code/research'); from ch53_evidence import audit
d = pathlib.Path('work/chapters/ch53'); S = list(csv.DictReader(open(d / 'scores.csv')))
for f in sorted((d / 'packets').glob('*.json')):
    c = json.loads(f.read_text()); a = audit(c, c['source_path'], c['result_path'])
    r = [sum(int(s[k]) for k in ('claim', 'command', 'limitation')) for s in S if s['packet'] == f.stem]
    print(f"{f.stem} audit={sum(a.values())}/9 coldread={r} mean={sum(r)/len(r):.1f}/3 "
          f"raters_agree={len(set(r)) == 1} missing={','.join(k for k, ok in a.items() if not ok) or '-'}")
PY
```

**Metric:** audit checks passed (of 9) and cold-read score (of 3) per packet. **Error bar / variance source:** rater variation, seen as the spread between your two raters; with three packets you report every row, not a correlation. **What would change your mind:** a 9/9 packet with a mean cold-read score below 2 means completeness does not buy checkability (the hypothesis fails); an incomplete packet scoring 3/3 means the audit demands fields readers do not need. If raters disagree on most packets, you measured the raters. **What this does not show:** how a hiring team reads, whether the claims are true (a false claim can be perfectly reconstructable), or your ability; the sample is tiny.

| Packet | Audit /9 | Rater 1 /3 | Rater 2 /3 | Agree? | What the readers missed |
|---|---:|---:|---:|---|---|
**[run here]** CPU verification:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest -q code/research/test_research_53.py
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

```text
.....................                                                    [100%]
21 passed in 0.12s
```

### 🛠 Build: the artefact

Keep in `work/chapters/ch53/`: `evidence/` (the control), `packets/`, `key.md`, `coldread/`, `scores.csv`, `validation.txt`, a `README.md` line per artefact stating your contribution, and `log.md` and `abstract.md`. Compare with the author's control in `runs/53/evidence/`; compare, do not copy. Check:

```bash
d=work/chapters/ch53  # the done-when check; packets/ is empty until you do the 🔬 block
test -f $d/evidence/stdout.txt && [ "$(ls $d/packets/*.json 2>/dev/null | wc -l)" -ge 3 ] \
  && [ "$(grep -Ec 'coldread=\[[0-3], [0-3]' $d/validation.txt)" -ge 3 ] \
  && test $d/key.md -ot $d/scores.csv \
  && grep -Eq '^Prediction:[[:blank:]]*[^_[:space:]]' $d/log.md \
  && grep -Eiq '^Prediction score:.*\b(hit|near|miss)\b' $d/log.md \
  && [ "$(wc -w < $d/abstract.md)" -ge 120 ] && ! grep -q 'We examined whether evidence packaging' $d/abstract.md \
  && echo 'Chapter 53 done-when: PASS' || echo 'Chapter 53 done-when: FAIL'
```

**Done when:** it prints PASS: on a fresh clone it fails (no packets), and it stays failing until three packets are audited and cold-read, the key predates the scores, the log holds a scored prediction, and the abstract is your own.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* validation: **claim** — whether complete packets were reconstructed by cold readers; **why** — a checklist measures presence, a reader needs a route from claim to command; **evidence** — your table, rater by rater; **caveat** — three packets, two raters, no hiring outcome. Whiteboard the chain claim → result → command → inputs; mark where a reader got lost although every hash matched.

Write your own 150-word abstract in `work/chapters/ch53/abstract.md`. The author's abstract on the control experiment is a model of structure, not text to copy:

> We examined whether evidence packaging changes the mechanical checkability of a fixed numerical result. A CPU implementation compared dense and online tiled attention using float64 arithmetic and three seeded inputs. Maximum absolute differences ranged from 3.331e-16 to 5.551e-16. We then constructed abridged, complete, and inconsistent evidence packets around the same results. An audit checked seven descriptive fields and consistency of source and result hashes. The abridged packet passed three of nine checks, the complete packet passed nine, and the inconsistent packet passed eight. These results demonstrate detection of omitted metadata and an altered result hash under a predetermined schema. They do not measure reviewer comprehension, research originality, runtime performance, or hiring outcomes. Because field presence does not establish scientific validity, a packet can pass while containing an unsupported interpretation. Independent reproduction and substantive review remain necessary. Future work should test whether reviewers can reconstruct the claim from unfamiliar project records.

**The senior-researcher follow-up** — what a hiring manager who is also a researcher asks: “Your cold readers were language models. Why should that tell me anything about my team?” *A good answer concedes the rater population differs, says what a model reader shows (the text alone carries the claim) and does not (domain judgement), and proposes one human reader on the weakest packet, scored with the same key.*

### 📓 Act: the researcher's log

Write `work/chapters/ch53/log.md` with the [template](../code/research/research_log_template.md) fields (date, question, prediction, setup, result linking `validation.txt`, surprise, decision, next). **Score the prediction** on a `Prediction score:` line: **hit** if your audit count and your call on part (c) were both right, **near** if one was, **miss** if neither. Open questions: does a reproducibility checklist predict actual reproduction ([Pineau et al.](../paper/explainers/pineau_reproducibility_2003.12206.md))? Which experiment would establish performance rather than numerical agreement ([FlashAttention](../paper/explainers/dao_flashattention_2205.14135.md))? How do you state a limitation without obscuring the result ([Chapter 54](54_communicating_like_a_researcher.md))?

**Submit for critique** with [critique_prompt.md](../code/research/critique_prompt.md) and [rubric.md](../code/research/rubric.md), then record the critique and a three-line response in the log; this does not authorize AI-written application content:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/chapters/ch53/log.md \
  ABSTRACT=work/chapters/ch53/abstract.md RESULTS=work/chapters/ch53/validation.txt RAW=work/chapters/ch53/scores.csv \
  > work/chapters/ch53/critique_prompt.txt
```

## ✅ Check yourself

1. Does “MTS” tell you which portfolio to submit? *No. Read the responsibilities and identify the evidence they require.*
2. Does a program accepting non-PhDs necessarily accept people outside education? *No. A student program can require current enrollment without requiring a completed PhD.*
3. What additional evidence distinguishes an RS-oriented portfolio from a reproduction alone? *Independent question selection, positioning against alternatives and a defensible contribution.*
4. Why is fitting model weights insufficient for a serving design? *KV cache, runtime buffers, workload, latency and scheduling also determine feasibility.*
5. Why does aggregate tokens/second need a workload definition? *Input/output lengths, concurrency and latency constraints change what that throughput means.*
6. What should replace an unsupported percentage on your CV? *A concrete shipped behavior or result with a verification link and accurate ownership.*
7. When should you revise the roadmap? *When demonstrated capability, constraints or feedback show that its next activity no longer addresses the main gap.*
8. What makes reapplication substantively different? *New relevant evidence, repaired weaknesses or a better-matched role, within the employer's actual reapplication rules.*

## Sources

Every page below was opened on 2026-12-08. The quoted phrase or fact is recorded in `runs/review_20261208/aud-47-55/sources_checked_53_55.md`. Program pages change often; open the page again before you act.

**Primary sources**

1. Google DeepMind, "Careers" (role descriptions for Research Engineer and Research Scientist). https://deepmind.google/careers/ — §53.1.
2. Anthropic, "Careers" (independent work on a résumé, live-coding tools, reapplication after 12 months). https://www.anthropic.com/careers — §53.1, §53.5, §53.6.
3. Anthropic Alignment Science, "Anthropic Fellows Program". https://alignment.anthropic.com/2025/anthropic-fellows-program-2026/ — §53.2.
4. Anthropic, Fellows job description (Python fluency, work authorization and location in the US, UK or Canada, no visa sponsorship, no guaranteed full-time offer, interview stages). https://job-boards.greenhouse.io/anthropic/jobs/5183044008 — §53.2.
5. Google DeepMind, "Student Researcher Program" (enrollment required, paid, in person, 12 to 24 weeks, 2026-2027 cycle). https://deepmind.google/student-researcher-program/ — §53.2.
6. MATS, "Frequently Asked Questions" (eligibility, Winter 2027 dates, time commitment, LLM-usage rule). https://www.matsprogram.org/faq — §53.2.
7. Cohere, "Internship Program" (the page the Scholars URL now redirects to). https://cohere.com/careers/internships — §53.2.
8. EleutherAI, lm-evaluation-harness `CONTRIBUTING.md`. https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/CONTRIBUTING.md — §53.2.
9. ML Collective, "Community" (Open Collab and Lab). https://mlcollective.org/community/ — §53.2.
10. GitHub Docs, "Managing your profile README". https://docs.github.com/en/account-and-profile/how-tos/profile-customization/managing-your-profile-readme — §53.4.
11. OpenAI, "Interview guide" (stages, assessment formats, 4–6 hours of final interviews over 1–2 days). https://openai.com/interview-guide/ — §53.5, §53.6.
12. MIT OpenCourseWare, 6.006 Introduction to Algorithms, Spring 2020. https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-spring-2020/ — §53.5.
13. Python Software Foundation, `collections` and `heapq` library references. https://docs.python.org/3/library/collections.html, https://docs.python.org/3/library/heapq.html — §53.5 (link targets only; no claim depends on their content).
14. Hoffmann et al., "Training Compute-Optimal Large Language Models" (2022). https://arxiv.org/abs/2203.15556 — §53.2, §53.5.
15. Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (2023). https://arxiv.org/abs/2309.06180 — §53.5.
16. Post, "A Call for Clarity in Reporting BLEU Scores" (2018). https://arxiv.org/abs/1804.08771 — §53.5.

**Secondary sources to expand with**

- Pineau et al., "Improving Reproducibility in Machine Learning Research" (2020): the checklist behind the 🧠 question ([explainer](../paper/explainers/pineau_reproducibility_2003.12206.md)).
- Schulman, "An Opinionated Guide to ML Research" (2017): choosing problems and making progress; used in Chapter 54.
- Cormen, Leiserson, Rivest and Stein, *Introduction to Algorithms*: the textbook behind the eight-week coding plan's topics.
- Huyen, *Designing Machine Learning Systems* (2022): a book-length treatment of the system-design prompts in §53.5.
- [PhD research 1](00_phd_research_1_what_a_phd_is.md) and [PhD research 3](00_phd_research_3_phd_research_in_ai.md) in this tutorial: the doctoral route and industry–academia bridges.

**Unverified claims**

- OpenAI Residency details (§53.2): the linked URL no longer serves a residency page (redirect to `openai.com/research/` on 2026-12-08).
- Cohere Labs Scholars details as described in October (§53.2): the URL now redirects to the internship page.
- Fatima Fellowship (§53.2): the page returned no readable content on 2026-10-06 or 2026-12-08.
- The Anthropic Fellows deadline "October 18" carries no year on the page (§53.2).

Previous: [Chapter 52: Your first original research project: a 12-week plan ←](52_your_research_project.md)

Next: [Chapter 54: Thinking and communicating like a researcher: claims, explanations, talks, discussions →](54_communicating_like_a_researcher.md)
