# Chapter 50: Producing public work: repos, write-ups, posts, talks

> **Level:** 301–401. Assumes Chapters 19, 32, 36–37 and the reproduction practice of Chapter 49.
> **Goal:** Turn an experiment into a claim another person can inspect, rerun, criticize and build on. Package a small GPT, write an evidence-led post, and plan a portfolio whose contents demonstrate specific skills.
> **Code:** [`code/research/`](../code/research/), especially `analyze_scaling_50.py`, `build_public_50.py`, `render_public_50.py` and `test_research_50.py`. Worked artefacts: `runs/50/` (local/historical artifact omitted).

---

You have trained a model. Someone who was not beside you now needs to understand what you did, whether the result means anything, and which part was your contribution. This transfer is a technical problem. Missing configuration, an ambiguous denominator or an unsupported headline can break it just as effectively as a broken import.

This chapter builds that transfer around two distinct pieces of evidence. We reanalyze the archived Chapter 36 multi-GPU logs and run a new CPU learning-path experiment. **[run here]** always means this x86 workstation, including arithmetic performed on old logs. It does not mean we reran their GPU workloads. **[expected]** marks unexecuted workflows; **[from docs]** marks externally documented behavior. No Spark or cloud GPU was used for this chapter.

[Chapter 49.4](49_reproducing_papers.md) and its write-up (local/historical artifact omitted) supply the executed reproduction; the paper skeleton is a protocol template whose results you fill from verified receipts.

### 🧠 Think: the question behind this chapter

How can a stranger distinguish a checked research claim from a fluent story? It is a live problem: [Pineau et al. (2020)](../paper/explainers/pineau_reproducibility_2003.12206.md) report on the NeurIPS 2019 reproducibility program, which added a code submission policy, a reproducibility challenge and a checklist for submitted papers, "to improve the standards across the community for how we conduct, communicate, and evaluate" research. **[from docs: [arXiv 2003.12206](https://arxiv.org/abs/2003.12206)]** The [Megatron explainer](../paper/explainers/shoeybi_megatron_lm_1909.08053.md) shows the other half: a parallelism result needs a workload and a baseline before “efficiency” means anything.

The tempting prior belief is that successful execution proves a training script works. Our CPU experiment challenges it with a program that executes normally but never updates its weights. **Prediction: ____ (write it in your log before continuing).** Answer two parts: (a) will a test based on loss reduction distinguish that broken arm from the real optimizer arm for every tested seed? (b) When you audit the chapter's published package as a stranger would, will it still match the source it declares, and will its passing check hold on twenty seeds it never published? Name what would count as a miss, before reading §50.6b.

## 50.1 Why public work is currency: a verifiable claim about you

> **Mental model**
>
> ```text
> you do work -> artefact contains evidence -> stranger checks it
>             -> justified belief about a specific skill
> ```
>
> **Model:** An artefact is a verifiable claim about what you can do.
> **Replaces:** “A polished profile or many repositories demonstrates research ability.”
> **Do now:** Open a previous run and point to the exact file that supports its headline.

**What actually happens, step by step.** A reader encounters a claim, decides whether it concerns their problem, checks the evidence, and updates their view of your judgment. They may then use the work, ask a question or consider working with you. You control the quality of that evidence and the cost of inspecting it. You do not control the reader's needs or hiring decision.

“Labs hire on artefacts” is useful shorthand, not a universal hiring rule. A concrete documented example: Anthropic's careers page asks applicants to emphasize independent research, thoughtful blog posts and open-source contributions. **[from docs: [careers, hiring section](https://www.anthropic.com/careers)]** That supports taking public work seriously. It does not establish that public work replaces every credential, interview or role-specific requirement. The portfolio-to-signal mapping below is our planning judgment, not a promise from an employer.

An **artefact** is a durable object another person can inspect: a repository, report, dataset, recorded demonstration or reviewed change. **Provenance** is its history: where the inputs came from, which code transformed them, and who contributed what. A **claim** is the specific proposition the object supports. “I understand distributed systems” is hard to inspect. “I found that the four-rank run processed fewer training tokens per second than the two-rank run, preserved the logs, and separated possible causes from measurements” is inspectable.

| Public object | Claim it can support | Evidence needed beyond its existence |
|---|---|---|
| Merged pull request | I can improve shared code and respond to review | Discussion, regression test, final change and precise contribution |
| Reproduction with write-up | I can translate a paper claim into a controlled comparison | Scope mapping, raw runs, discrepancies, uncertainty |
| Technical post | I can make a difficult result understandable | Accurate figure, causal restraint, accessible source trail |
| arXiv note | I can sustain a research argument | Methods, related work, results, limitations; posting alone establishes none |
| Model or dataset release | I can deliver something another person can use | Versioned files, provenance, rights, evaluation and maintenance |
| Talk or demo | I can explain and defend a result live | Clear claim, readable evidence and substantive answers |
| Well-run open experiment | I can expose a research process to scrutiny | Prediction, controls, failures, decisions and final disposition |

A tutorial-following repository is evidence of practice. It becomes stronger evidence of independent judgment when you identify and resolve a question the tutorial did not answer. Keep the upstream credit visible. Explain your delta: a cache correctness test, a controlled ablation, a profiler finding, or a carefully diagnosed failed reproduction. Renaming files and removing attribution does not create a contribution.

Unreproducible claims fail for different reasons. Sometimes the original experiment was sound but its evidence was lost. Sometimes the result only exists because the comparison was unfair. A reader cannot reliably distinguish these from your confidence. Your job is to preserve enough information to separate them. Negative results count when they narrow a question under clear conditions. “It did not work” without a baseline or diagnosis is not yet a research result.

Consider our archived scaling run. The statement “DDP gets faster with more GPUs” hides the most informative observation: throughput rises and then falls. The defensible object is a table with all measured arms and an explicit weak-scaling denominator. Public work rewards your willingness to keep that inconvenient row. It gives a reader evidence of judgment that a success-only demo would conceal.

Do not make every object prove every skill. A clean package can demonstrate engineering discipline without claiming a new algorithm. A short reproduction note can demonstrate experimental care without claiming a field-changing discovery. Select the claim first, then the smallest object that allows someone to check it. This also makes feedback actionable: reviewers can challenge a defined assertion instead of reacting to your identity as a “researcher.”

## 50.2 The repository standard: make the evidence executable

> **Mental model**
>
> ```text
> README claim -> exact command -> config + data + environment
>              -> raw observations -> analysis -> result table
> ```
>
> **Model:** A research repository is an executable chain from inputs to claims.
> **Replaces:** “If the source is online, the work is reproducible.”
> **Do now:** Follow one README number backward to a raw observation and forward to its plotting command.

**What actually happens, step by step.** A new reader first decides what the repository is for. Then they establish an environment, obtain inputs, execute a named procedure and compare the result with a reference. Finally they inspect limits and attribution. Organize the repository around this sequence. A file tree organized only around the order in which you wrote the code makes strangers reconstruct your memory.

A good README starts with **what** and **why**. State the task, contribution and comparison before installation. Next put a small results table with units and conditions. Follow with exact commands, limitations, provenance, license and citation. The reusable [README template](../code/research/readme_template_50.md) has those fields. A template forces omissions into view; it cannot decide whether your comparison is valid.

The result table is a contract. If it says “validation loss,” the command must evaluate held-out data. If it says “throughput,” define counted tokens and timed work. If a row came from a different device or precision, label that difference in the table rather than hiding it in a notebook. A screenshot of a terminal is useful corroboration, but structured raw records are easier to inspect and regenerate.

Reproducibility has layers. The source revision identifies code. A resolved configuration identifies choices after defaults and overrides. A data fingerprint identifies the inputs and preprocessing. Seeds control particular random generators. Package versions identify software dependencies. Hardware and numerical settings constrain what equality to expect. None alone means “deterministic.” A seed cannot repair changed example ordering, and a requirements file cannot recover a missing validation split.

Use [Chapter 36's run contract](36_experiments_one_gpu_to_many.md) and [Chapter 37's capstone audit](37_capstone_training_runs.md): retain config, raw metrics, execution status and environment with the run. Capture exceptions and partial completion too. If the process dies, an incomplete directory must not look like a successful result. Name the expected comparison: exact hashes for immutable inputs, tolerances for numerical invariants, or a distribution of results for stochastic experiments.

### The local public-repo skeleton

We apply this to [`code/lab_gpt/`](../code/lab_gpt/). The original model is a teaching implementation with useful visible intermediate tensors. Its trainer also assumes a paper-text path relative to the larger tutorial. Copying that trainer into an unrelated repository would silently break the data contract.

[`build_public_50.py`](../code/research/build_public_50.py) copies the model unchanged and extracts the optimizer-grouping function from the original trainer. The standalone package adds a small configuration-driven experiment, tests and command interface. It deliberately uses generated cyclic tokens, so checking the learning path requires no external corpus. This is a concrete refactoring of reusable components plus a new harness, not a claim that the entire original training/resume CLI was preserved.

**[run here]** from the tutorial root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/build_public_50.py
make -C work/chapters/ch50/lab_gpt_public PYTHON="$PWD/.venv/bin/python" reproduce test lint
```

The first command records hashes of the source files. The second reruns the learning diagnostic, its tests and lint. The full output (local/historical artifact omitted) records the measured losses and successful checks. The meaningful learning comparison is explained in §50.6b; do not mistake it for a language-quality benchmark.

The reviewable tree is:

```text
lab_gpt_public/
  README.md                 README.html
  LICENSE                   upstream.json
  pyproject.toml            requirements-cpu.txt
  environment-freeze.txt    Makefile
  .gitignore                .github/workflows/cpu.yml
  configs/smoke.json
  src/lab_gpt_public/
    __init__.py   model.py   optim.py   experiment.py
  tests/test_contract.py
  results/smoke.json         # generated, excluded from Git by default
```

Read the actual README (local/historical artifact omitted) and its rendered HTML (local/historical artifact omitted). It opens with the fixed-batch claim, shows the measured result table, gives both clean-environment and local commands, and discloses missing portability checks. These are completed documents, not fields waiting for persuasive prose. The HTML was rendered locally; its appearance in GitHub's renderer was not separately verified. We also built and installed the package into a separate target directory, then ran it from `/tmp`; it reproduced the recorded losses. That verifies package extraction, while a clean dependency installation remains unverified.

Initialize a repository only inside the extraction directory. **[expected; not executed here]**:

```bash
cd work/chapters/ch50/lab_gpt_public
git init -b main
git status --short
```

The expected effect is local Git metadata and a list of untracked source files, not a public upload. We leave that initialization to the reader so this exercise remains ordinary files in the parent repository. Before publishing, inspect ignored results: a command that regenerates data is valuable, but the measured reference record should also be included in an intentional release asset or archival snapshot.

### Tests and CI are witnesses with limited scope

A **test** checks a particular property. **Continuous integration**, CI, runs checks automatically for changes. Neither proves the scientific conclusion. The supplied tests check causal-prefix invariance, cache agreement, tied weights, invalid configuration and learning against a negative control. Their names tell a reviewer which regressions they could catch.

GitHub documents Python workflows using checkout, Python setup, dependency installation and test execution. **[from docs: [building and testing Python](https://docs.github.com/en/actions/tutorials/build-and-test-code/python)]** Our CPU workflow (local/historical artifact omitted) follows that structure and runs the Makefile targets. It has a timeout, read-only repository permissions and no deployment step. **[expected; unverified]** A future hosted run should execute the same checks, but we have not uploaded or run it on GitHub.

The direct requirements are pinned. The workstation freeze is also retained. These are useful records, but not a tested portable dependency lock: transitive resolution and platform-specific wheels can still differ. A proper release should validate a clean install, retain the resolved dependency set for each supported platform, and record the installer/index choices. Claim “tested on this environment” until that additional evidence exists. The Spark's ARM environment should not inherit an x86 CPU lock by assumption.

### Permission to reuse is part of usability

**[from docs]** MIT permits broad reuse subject to retaining its notice and license conditions; Apache-2.0 includes explicit patent provisions and redistribution obligations. Read the actual [MIT text](https://opensource.org/license/mit) or [Apache-2.0 text](https://www.apache.org/licenses/LICENSE-2.0), rather than choosing by badge appearance. Choose a License gives a one-screen summary of each: [MIT](https://choosealicense.com/licenses/mit/) has one condition, keeping the licence and copyright notice; [Apache-2.0](https://choosealicense.com/licenses/apache-2.0/) adds a patent grant and a second condition, stating your changes, and does not grant trademark use. These summaries are not a complete account of their terms.

For text and figures you control, CC BY can permit reuse with attribution under its conditions. **[from docs: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)]** Keep code, prose, weights and data licensing distinct. A software license does not grant rights to a scraped dataset or to reproduce someone else's figure. Citing a source and obtaining permission are different operations.

This repository had no root license to copy. Consequently the skeleton's `LICENSE` (local/historical artifact omitted) states that the source-rights decision is pending; it is explicitly not an open-source grant. The engineering skeleton is ready for review, but distribution is not cleared. Do not fill the gap by assigning yourself ownership of inherited code. Once authority and attribution are confirmed, use the actual chosen license and correct copyright holder. No publication occurred here.

### Cards, versions and stable citations

**[from docs]** Hugging Face model cards use a repository README with metadata and explanatory content; dataset cards document datasets similarly. See [model cards](https://huggingface.co/docs/hub/model-cards) and [dataset cards](https://huggingface.co/docs/hub/datasets-cards). Our draft [model card](../code/research/model_card_50.md) and [dataset card](../code/research/dataset_card_50.md) make intended use, construction, evaluation and limitations explicit. Neither is uploaded.

Write a card for the actual object. The synthetic dataset has no held-out split because it diagnoses memorization. Stating that fact is more useful than inventing a benchmark description. A model card should distinguish architecture, training procedure, released weights and evaluation; those are separate things. Include harmful or misleading uses that follow specifically from the object, such as interpreting a smoke-test model as a useful language model.

A repository URL points at a moving project. A release tag identifies an intended version; an archived record gives a durable citation target. **[from docs]** GitHub documents archiving a public repository with Zenodo, which issues a DOI for the archive: see [Referencing and citing content](https://docs.github.com/en/repositories/archiving-a-github-repository/referencing-and-citing-content). (Zenodo's own GitHub help pages moved; the two addresses this chapter used before returned 404 on 2026-12-08, so start from <https://help.zenodo.org/docs/>.) Archive after checking the release contents and metadata. A DOI preserves identity; it does not certify correctness. Never invent one in a template. Our README explicitly claims no DOI.

## 50.3 Writing a technical post that people can check

> **Mental model**
>
> ```text
> result -> figure -> setup -> interpretation -> limits -> usable next step
>                every number points back to saved evidence
> ```
>
> **Model:** A technical post helps a reader make a better decision using your evidence.
> **Replaces:** “A post is a diary of everything I tried.”
> **Do now:** Rewrite a run's headline so it includes the comparison and the boundary of the claim.

**What actually happens, step by step.** You select the decision the post should inform, state its strongest supported result, show the evidence, explain the setup needed to interpret it, and separate observations from explanations. The reader should not have to reproduce your entire learning journey to understand the result. Keep the journey only where it explains a surprising observation or a methodological choice.

[Chapter 54 §54.6](54_communicating_like_a_researcher.md#546-writing-for-other-researchers) covers the paragraph, caption and methods craft behind a checkable post.

Use this order: result first, one main figure, setup, surprise, limitations, code link and next decision. The code link belongs near the evidence as well as near the end. A figure caption should identify the workload, axes, comparison and missing uncertainty even when separated from the article. Avoid a title that promises a broader conclusion than the figure supports.

Our worked post is `post_ddp_scaling.md` (local/historical artifact omitted): **“Four L40S GPUs underperformed two in this small GPT weak-scaling run.”** It is a completed local draft, with a figure and checklist critique (local/historical artifact omitted). Its measured whitespace word count is 1,200, including headings, table and command. That is this exercise's constraint, not a universal publishing rule. In practice, choose length by the evidence the reader needs; move secondary traces and setup details into linked appendices.

The result is stronger than “distributed training is complicated” and narrower than “four GPUs are bad.” We computed it directly from the archived files:

**[run here: CPU reanalysis of archived Brev logs]**

```bash
OMP_NUM_THREADS=4 MPLCONFIGDIR=/tmp/ch50-mpl .venv/bin/python code/research/analyze_scaling_50.py \
  --out work/chapters/ch50/scaling --figure work/chapters/ch50/scaling/ddp_scaling.png
```

```text
GPUs tokens/update tokens/s speedup efficiency interval_efficiency
   1          1024    29913 1.000   1.000      1.000
   2          2048    50682 1.694   0.847      0.800
   4          4096    39556 1.322   0.331      0.278
four_vs_two_rate_ratio 0.780
```

![Archived DDP throughput peaks at two L40S GPUs; four-GPU weak-scaling efficiency remains low in both cumulative and interval estimates.](figures/50_ddp_scaling.png)

The figure's dashed ideal line is a reference calculated from the measured baseline. It is not another run. No error bars appear because repeated trials are unavailable. The interval series uses the printed elapsed times between updates 25 and 100; their rounding limits precision. Raw text inputs and hashes appear in `scaling.json` (local/historical artifact omitted). The parser rejects missing headers and incomplete runs instead of drawing a plausible curve from whatever happened to load.

Here is the numeric reasoning. If $R_w$ is total tokens per second using $w$ GPUs, speedup is $S_w=R_w/R_1$ and weak-scaling efficiency is $E_w=S_w/w$. The script computes $39556/29913$, then divides by the GPU count, producing the displayed 1.322 and 0.331. The input header records fixed per-rank batch and sequence length, so global work grows with GPU count. That determines the interpretation of the ratio.

The key surprise is not merely imperfect scaling. It is that the four-GPU aggregate rate is lower than the two-GPU rate. That observation changes the next experiment: first repeat and profile the slower configuration. It does not establish whether communication, device placement or host scheduling caused the change. Keep “consistent with communication overhead” distinct from “a communication bottleneck was measured.” The latter needs a trace or a controlled intervention.

**Framed as a research result:** the question the post answers is whether adding GPUs bought throughput for this workload. The measurement is the table's `four_vs_two_rate_ratio 0.780`: four GPUs processed fewer tokens per second than two. That rules out the headline “more GPUs, more throughput” for this configuration and makes a quality claim from the larger runs inadmissible (they saw more tokens per update). It does not show why; one archived run per world size carries no error bar, so the post's next step is a repeat and a profile, not an explanation. (Your rerun writes to `work/chapters/ch50/scaling/`; the defaults would overwrite the chapter's figure and `work/chapters/ch50/`.)

Likewise, the lower final training loss at larger world sizes is not a matched-budget quality result. The runs process more global tokens per update. The post explicitly rejects the tempting convergence claim. This is where [Chapter 36's batch accounting](36_experiments_one_gpu_to_many.md) becomes writing discipline: accurate nouns and denominators prevent scientific errors from entering a headline.

### Apply the “so what?” test

Ask what a reader should do differently after reading. Our answer is: do not commit a long job to the larger configuration solely because more devices are available; repeat this workload's timing and investigate the observed decline. That recommendation is conditional on the local evidence. It is not a hardware buying guide.

Compare three possible titles. “My DDP journey” hides the result. “DDP does not scale” overstates it. The chosen title identifies the device count, comparison and small-workload scope. A title is a compressed claim; compression should remove background, not qualifiers that make the claim true.

Use [`post_checklist.md`](../code/research/post_checklist.md) after writing, then revise the weakest sentence. Our critique checks the claim, controls, figure, uncertainty, provenance, code links and decision. It flags missing public URLs and source licensing as release work. Passing a prose checklist cannot substitute for rerunning the analysis. Conversely, green tests cannot tell you whether your headline is misleading. Both checks are necessary because they catch different failures.

## 50.4 The arXiv note or workshop paper: make an argument, not a costume

Before submission, use [PhD research 5 §P5.10](00_phd_research_5_citations_and_sources.md#p510-auditing-your-citations-before-submission) to audit citations and [Writing 3](00_writing_3_from_draft_to_published.md#w38-submission-mechanics-and-the-public-preprint) to prepare the submission.

> **Mental model**
>
> ```text
> question + prior work -> method -> comparison -> evidence -> bounded conclusion
>          manuscript records reasoning; venue adds a separate review process
> ```
>
> **Model:** A paper is a durable research argument whose evidence survives close reading.
> **Replaces:** “Putting a post into LaTeX makes it research.”
> **Do now:** Write the exact question and the result that would make your proposed answer wrong.

**What actually happens, step by step.** Decide whether the finding warrants a sustained argument. Identify the closest prior work and what your experiment adds. Choose comparisons that could defeat your interpretation. Write methods that let a reader recover those comparisons. Only then choose the dissemination format and its formatting requirements.

A note is warranted when the work answers a defined question with evidence someone else can reuse: a careful discrepancy in a reproduction, a controlled negative result, a diagnostic method or a small but well-supported new finding. A tutorial summary may be useful without being a paper. The distinction is not whether the work is prestigious; it is whether the manuscript contributes an argument beyond explaining existing material.

For this exercise, draft a **4–8 page** narrative as a proposed writing budget. This range is our instructional choice, not a claim about any venue's limit. The paper should stand alone: a reviewer must not need to read this tutorial to understand the method. A useful structure is title and abstract; question and contribution; related work; methods; results and checks; limitations; conclusion; references, with secondary details in an appendix if permitted.

| Part | Question it must answer | Common failure |
|---|---|---|
| Abstract | What was tested, found and bounded? | Motivation fills all the space; result stays vague |
| Introduction | Why is this comparison informative? | A broad history replaces a concrete gap |
| Related work | What did nearby work establish under which conditions? | A citation list implies a distinction without stating it |
| Methods | Could a reader recreate the treatment and controls? | Defaults and selection rules are omitted |
| Results | What observations support or weaken the claim? | Only the favorable configuration appears |
| Limitations | Which inference would exceed the design? | Generic apologies instead of consequential boundaries |
| Conclusion | What should be believed or tested next? | New unsupported claims arrive at the end |

### A filled skeleton, with an honest missing dependency

The LaTeX skeleton (not included in public edition) uses Chapter 49's requested compute-allocation reproduction as content. The protocol specifies a grid of model sizes and token budgets and comparison of a loss-versus-compute frontier. The template leaves the result fields for your verified evidence. We therefore fill the question, related work, methods contract, limitations and next experiment, while marking the results unavailable. This is a useful draft protocol, **not a completed reproduction paper**. Chapter 49's runs have since completed: filling the results section from `runs/49/grid/summary.json` (local/historical artifact omitted) and its write-up (local/historical artifact omitted), with the scope limits stated there, is your exercise.

The distinction matters. A graph of minimum observed validation loss at each budget is an empirical frontier among sampled configurations. It is not automatically a continuous optimum or a universal scaling law. A sparse grid, repeated data or insufficient training can change that curve. The [Kaplan explainer](../paper/explainers/kaplan_scaling_laws_2001.08361.md) discusses this scope, while its linked Chinchilla discussion distinguishes competing compute-allocation conclusions. **[from docs: [scaling-law paper](https://arxiv.org/abs/2001.08361), [compute-optimal training paper](https://arxiv.org/abs/2203.15556)]**

Do not borrow our CPU loss-reduction table to fill Chapter 49's result section. The synthetic fixed-batch experiment answers a software question. Chapter 49 asks a scientific question about resource allocation and validation loss. The existence of numbers is not enough; the numbers must come from a design that addresses the claim. The skeleton encodes this distinction in its abstract and evidence-status table.

Before completing it, recover actual model configurations, token counts, splits, seeds, evaluator and termination status. Then regenerate the source table and figure. Compare conditions to the original papers in a discrepancy table. State which differences prevent a quantitative reproduction and which still permit a qualitative comparison. If the source runs never happened, the correct next step is a bounded experiment under Chapter 49's rules, not a more polished manuscript.

### LaTeX is structured source

LaTeX turns source text and commands into a typeset document. `\section` expresses structure; `\label` names an object and `\ref` refers to it; `\cite` ties a claim to a bibliography entry. `\includegraphics` embeds a figure. Learn these relationships before changing margins. A broken citation or stale figure can misrepresent evidence even when the PDF looks professional.

Our scaffold uses the standard `article` class and a local bibliography so it does not require a venue download to explain the structure. The [README beside it](../code/research/paper_skeleton/README.md) gives the compile command. **[expected; unverified]** `pdflatex` was absent here. On a machine where it exists, compile twice to resolve references, inspect the log for warnings, and visually check tables and captions. A successful exit is insufficient if references remain unresolved or a figure obscures its axis labels.

**[from docs]** The [NeurIPS 2025 call](https://nips.cc/Conferences/2025/CallForPapers) points authors to its required style and describes a preprint option. The [ICLR 2026 author guide](https://iclr.cc/Conferences/2026/AuthorGuide) links its LaTeX template and specifies anonymity and submission requirements. These are year-specific examples, not current instructions for an unspecified future submission. Start from the exact target's current template, then move the content. Do not reuse an old template merely because it compiles.

### Fair related work and real authorship

A related-work paragraph should identify the closest claim, method or regime, acknowledge what it establishes, then state your difference without implying priority you have not checked. For example, our note contrasts studying broad scaling relationships with auditing a small-data frontier under a bounded budget. It does not say prior work ignored small models merely because our corpus contains no such result. Search the exact question and its closest alternatives before making that claim.

Read the original source as well as the local [paper-library index](../paper/README.md). Explainers help orient you, but citing one does not excuse misunderstanding the experiment it explains. Include relevant negative or conflicting results. Do not pad a bibliography with names you cannot explain. If an apparent disagreement comes from different budgets, say that before presenting it as a scientific conflict.

For an independent author, use an accurate affiliation such as “Independent researcher”; do not imply employment or endorsement by a lab whose code you used. This is practical integrity guidance, not a universal submission-field rule. Agree on contributions and author order with collaborators before release, obtain their approval of the final manuscript, and distinguish authorship from acknowledgment. Follow the target venue's authorship rules where they apply.

**[from docs]** arXiv may require endorsement for submission to a subject area; its [endorsement guide](https://info.arxiv.org/help/endorsement.html) explains the process and explicitly distinguishes endorsement from peer review. Consult its [submission overview](https://info.arxiv.org/help/submit/index.html) for source preparation and moderation. Prepare a real, relevant manuscript and use the specified process. Do not treat endorsement as a favor to collect through indiscriminate messages.

A **preprint** is a publicly shared manuscript before the relevant formal publication process; posting one is not equivalent to acceptance at a venue. Venue submissions have separate rules for anonymity, prior versions and simultaneous submissions. Verify those rules before posting or submitting. The ICLR guide above is one documented example, not a transferable policy for every workshop. State the document's actual status prominently: draft, preprint, under review or accepted only when that status is true.

**Venues.** How arXiv endorsement, the conference cycle, OpenReview and the journals (JMLR, TMLR) work is [PhD research 3 §P3.1–P3.4](00_phd_research_3_phd_research_in_ai.md#p31-how-the-field-runs-arxiv-first-conferences-as-the-archive).

## 50.5 Sharing: help the right people find the evidence

> **Mental model**
>
> ```text
> relevant community <- concise claim + figure + durable link
>                    -> criticism -> correction or new experiment
> ```
>
> **Model:** Sharing recruits scrutiny and useful reuse around a stable artefact.
> **Replaces:** “Attention is the result, and every platform needs the same post.”
> **Do now:** Name one reader who could use your result and one concrete question they could help resolve.

**What actually happens, step by step.** Put the durable object in a suitable home, verify that a stranger can access it, prepare a short summary for a relevant audience, and remain available to correct mistakes. Choose a channel because the work answers a question there. A distribution plan cannot compensate for missing evidence.

| Place | Appropriate object or purpose | Documentation and boundary |
|---|---|---|
| GitHub | Code, issues, reproducible analysis and review | [Python workflow guide](https://docs.github.com/en/actions/tutorials/build-and-test-code/python), **[from docs]**; a green badge is not scientific review |
| HF Hub | Versioned model or dataset with a card | [Model](https://huggingface.co/docs/hub/model-cards) and [dataset](https://huggingface.co/docs/hub/datasets-cards) card docs, **[from docs]** |
| X/Twitter | Short claim, figure and link to complete evidence | [Thread instructions](https://help.x.com/en/using-x/create-a-thread), **[from docs]**; keep the caveat with the claim |
| LessWrong / Alignment Forum | Work relevant to their reasoning or alignment discussions | [LessWrong about](https://www.lesswrong.com/about), [Alignment Forum about](https://www.alignmentforum.org/about), **[from docs]**; read participation rules |
| Research Discords | Focused technical discussion where permitted | Verify the community's official entry point and channel rules before posting |

EleutherAI is a relevant place to inspect open research projects; its [official GitHub organization](https://github.com/EleutherAI) links its project repositories and website. **[from docs]** Its website and participation page did not load through our documentation fetch, so current Discord access and posting rules are **(unverified)** here. Do not circulate a guessed invite. This is a concrete example of preserving uncertainty even in a list of resources.

A thread should stand on its own without inflating the result. Begin with the bounded claim. Attach the figure and a sentence explaining its axes. Explain the setup and the most important limitation. Finish with the durable evidence link and a specific unresolved question. If a reader shares only the opening message, that message should remain true. “Four GPUs underperformed two in our archived small-GPT run” survives that test; “more GPUs make training slower” does not.

Post when the artefact is inspectable and you can respond thoughtfully. There is no timing formula established by this chapter. Checking a link while logged out is more valuable than guessing a favorable posting hour. For a draft, label it and ask for a particular kind of feedback, such as whether the token-budget accounting is clear. Do not ask strangers to audit an entire repository with no question or entry point.

When criticized, first recover the critic's technical claim. Can you restate the alleged error precisely? If they identify a wrong denominator, fix the table and all derived prose, document the correction and credit the useful report if appropriate. If they propose an alternative cause, distinguish what existing evidence rules out from what requires another experiment. You can disagree while identifying exactly which observation would settle the disagreement.

Measure impact as diagnostic feedback. Stars can indicate discovery; citations can indicate scholarly use; direct messages can reveal an unclear setup or an actual user; invitations can reflect interest in a result. None is a calibrated measure of research quality. Log the useful event and what it taught you rather than optimizing every project for the largest count. A quiet bug report that exposes a mistaken claim may improve your work more than a popular thread. No accounts were contacted and no posts were published during this chapter.

## 50.6 Talks and demos: guide attention through an argument

> **Mental model**
>
> ```text
> audience question -> spoken claim -> visible evidence -> interpretation
>                   -> objection -> answer or proposed test
> ```
>
> **Model:** A talk is a timed path through evidence, not a repository read aloud.
> **Replaces:** “Slides should contain everything I know.”
> **Do now:** Explain the scaling figure without pointing at any code.

**What actually happens, step by step.** Choose the audience's starting knowledge, decide what they should understand afterward, and select the smallest sequence of visuals that supports that change. Rehearse the transitions between claim, evidence and caveat. Then test comprehension by asking a listener to restate the conclusion and its boundary.

[Chapter 54 §54.7](54_communicating_like_a_researcher.md#547-talks) builds the 10-minute talk step by step.

For a proposed **10-minute** talk, the [slide source](../code/research/slides_50.md) allocates an opening minute to the result, then setup, figure, limitations, reproduction and next experiment, with the final minute for questions. Those are rehearsal targets, not measured delivery times. Time yourself. If you overrun, cut background before cutting the caveat that makes the conclusion accurate.

The slides come directly from the post, but each slide has one job. The setup slide makes growing global batch visible. The figure slide supports the throughput claim. The limitations slide rejects an unsupported causal story. Speaker notes explain what to say between them. Do not shrink the entire post onto slides and expect the audience to read while listening.

**[from docs]** [Marp](https://marp.app/) uses Markdown slide sources and can export presentations; horizontal separators divide slides. A local render command is **[expected; unverified here]**:

```bash
marp code/research/slides_50.md -o work/chapters/ch50/slides.html
```

Marp was not installed here. Inspect the rendered figure path and readability before presenting; relative paths are interpreted by the renderer and resulting document. Keep the source and exported version together so the audience can later recover details. The same argument could be implemented in another presentation tool without changing the evidence.

A demo should show a claim becoming observable. For this chapter, show the config, run the CPU diagnostic, then point to the unchanged frozen-control loss. Explain what the control catches. A moving terminal is not inherently evidence of correctness; the meaning comes from the prediction and comparison.

**[from docs]** [asciinema's quick start](https://docs.asciinema.org/manual/cli/quick-start/) documents local terminal recording and playback. **[expected; unverified here]**, from the tutorial root with asciinema installed:

```bash
asciinema rec work/chapters/ch50/demo.cast
# In the recorded shell:
make -C work/chapters/ch50/lab_gpt_public PYTHON="$PWD/.venv/bin/python" reproduce
exit
asciinema play work/chapters/ch50/demo.cast
```

Recording and uploading are separate actions. Review the local recording for accidental credentials, irrelevant output and unreadable text before deciding to share it. A demo should include enough context to distinguish a real execution from a pasted reference. If execution fails during a talk, show the saved reference, label it as such, and explain the failure rather than pretending the live run succeeded.

## 50.6b Engineering practice for research code

> **Mental model**
>
> ```text
> scientific question -> small components -> explicit contracts -> tests
>                    -> recorded run -> reviewed claim -> next change
> ```
>
> **Model:** Engineering practices protect the experiment's meaning while the code changes.
> **Replaces:** “Research code can be unreliable as long as the final curve looks right.”
> **Do now:** Name a bug that could produce a plausible curve, then write the check that would expose it.

**What actually happens, step by step.** Establish a small working baseline, state invariants, introduce one change, and check whether the implementation still has the intended behavior. Record the changed configuration and source. Review the scientific comparison separately from software correctness. A perfectly implemented unfair comparison is still an unfair comparison.

An **invariant** is a property that should remain true under a defined transformation. For a causal model, changing future tokens must not change earlier logits. For incremental decoding, cached and full-prefix evaluation should agree within tolerance under matching conditions. A shape check confirms that logits have batch, sequence and vocabulary axes in the expected order. These tests are small enough to run before an expensive experiment.

Do not test only whether an output exists. A training function can return finite losses without updating parameters. A checkpoint can load successfully while omitting optimizer state needed for equivalent continuation. A dataloader can return the right shape with validation examples in training. Choose tests by the failure that would invalidate your conclusion.

The package's `test_contract.py` checks shapes, causal-prefix behavior, weight tying, cache agreement and loss reduction with a negative control. Its fixed-batch check is often called a tiny overfit test: remove generalization as a complication and ask whether the learning machinery can memorize easy examples. Failure means debug the learning path before interpreting a large training run. Passing means only that this narrow diagnostic succeeded.

### Refactor the experiment, not its history

The original trainer combined data preparation, model construction, optimization, evaluation, checkpointing and command parsing. Our extraction separates model, optimizer and experiment entry point. Importing the package does not start training. The callable `run(config, update=...)` returns data; `main()` handles arguments, saving and presentation. This gives tests a direct interface without scraping printed output.

Small functions should correspond to responsibilities you can explain and test. Avoid splitting every expression into a helper; that merely makes the execution path harder to follow. Configuration should describe the experiment in a saved object, rather than spreading choices across shell flags, defaults and edited constants. The command line should select that object and its output destination. Validate nonsensical settings before doing work.

Type hints document interfaces (`Config`, `Path`, returned records) but do not validate tensor shapes or statistics, so the experiment also checks shape and finite loss at runtime. Raise informative exceptions for bad inputs; assertions suit internal invariants but can be disabled by optimized Python.

**[from docs]** [Ruff](https://docs.astral.sh/ruff/) provides Python linting and formatting tools. Here `make lint` checks a selected rule set for the package. It catches code-quality mistakes, not unsupported scientific claims. Logging supplies operational messages such as the output path, while the structured JSON preserves measurements. Human-readable result tables may still go to standard output; replacing every print with logging does not create a run record.

The [review checklist](../code/research/code_review_checklist.md) asks you to trace one batch, inspect masking and loss denominators, verify provenance, check a negative control and state an alternative explanation. Review your own diff as if you did not write it. Separate mechanical moves from changed mathematics so a future reviewer can focus their attention. Preserve source hashes before moving files; do not call something “unchanged” without checking.

Use a Makefile or justfile to give repeated procedures stable names; this package has `reproduce`, `test` and `lint`. A short name is not a specification: say whether a target trains, evaluates or only reanalyzes saved logs. Ours reruns a CPU diagnostic; the scaling analysis rerenders archived evidence.

Before optimizing, return to [Chapter 32](32_profiling_and_optimization.md): measure the critical path with representative input, and test semantics before celebrating a speedup. A speedup obtained by skipping optimizer updates is easy to produce and scientifically worthless, which is what our negative control demonstrates.

| Symptom or smell | First inspection | Repair or narrower claim |
|---|---|---|
| Works only from the tutorial root | Relative imports and hidden data paths | Package imports; explicit input config |
| README table survives every code change | Whether analysis reads current raw records | Regenerate table and record source hashes |
| Loss is finite but does not improve | Optimizer step, targets and gradient flow | Fixed-batch test with no-update control |
| Same seed gives unexpected changes | Data order, environment and numerical settings | Record them; choose justified tolerance |
| “Resume works” means file loads | Optimizer, scheduler and RNG/iterator state | Test continuation or state the missing restoration |
| More flags than understood comparisons | Defaults and configuration precedence | One resolved saved config per experiment |
| Profiling begins after a rewrite | Whether baseline is preserved | Retain baseline and measure before changing it |

### 🔬 Do: an experiment, end to end

**The reference experiment. Hypothesis:** a fixed-batch learning check will distinguish real updates from a loop with updates disabled. **Prediction:** the updated arm ends below half its initial loss for every tested seed; the frozen arm stays unchanged.

**Design:** vary only whether `optimizer.step()` executes. Pair model initialization, inputs, targets, optimizer settings and update count within each seed. Use seeds `0, 1, 2`. The baseline is the identical no-update arm; repeated cyclic tokens intentionally remove data acquisition and generalization from the question. The threshold is a diagnostic choice, not a paper-derived constant.

The reference was made with `make reproduce` inside the package (output in its gitignored `results/`; the tracked copy is `runs/50/installed_smoke.json` (local/historical artifact omitted)).

Reference output:

```text
seed arm       initial    final      ratio
   0 update    2.210347  0.208291  0.094234
   0 frozen    2.210347  2.210347  1.000000
   1 update    2.192563  0.627811  0.286336
   1 frozen    2.192563  2.192563  1.000000
   2 update    2.204160  0.298961  0.135635
   2 frozen    2.204160  2.204160  1.000000
```

A “finite loss” check would pass the broken arm too; the paired loss check does not.

**Your experiment. Research move: an independent-reproduction audit of a public artefact, with a generalization test beyond the published seeds.** **Hypothesis:** the package regenerates its published table exactly, its extracted code still matches its declared upstream, and its 0.5 threshold holds on seeds it never showed. **Prediction:** your 🧠 part (b) is in `work/chapters/ch50/log.md`; add the maximum update-arm ratio you expect over twenty fresh seeds. **Design:** (A) rebuild from today's source with the chapter's own extractor and compare; (B) rerun the published command unchanged; (C) call the package's `run()` on seeds 3–22.

**[run here]** (CPU, under 10 s):

```bash
mkdir -p work/chapters/ch50
# A. provenance: rebuild from today's upstream, compare with what was published
.venv/bin/python code/research/build_public_50.py --out work/chapters/ch50/rebuild
{ diff runs/50/lab_gpt_public/upstream.json work/chapters/ch50/rebuild/upstream.json
  for f in model.py optim.py; do
    cmp -s runs/50/lab_gpt_public/src/lab_gpt_public/$f work/chapters/ch50/rebuild/src/lab_gpt_public/$f \
      && echo "$f identical" || echo "$f DIFFERS"
  done; } | tee work/chapters/ch50/provenance.txt
# B. a stranger's rerun of the published table; C. twenty seeds the package never published
OMP_NUM_THREADS=4 PYTHONPATH=runs/50/lab_gpt_public/src .venv/bin/python -m lab_gpt_public.experiment \
  --config runs/50/lab_gpt_public/configs/smoke.json --out work/chapters/ch50/repro/smoke.json
OMP_NUM_THREADS=4 PYTHONPATH=runs/50/lab_gpt_public/src .venv/bin/python - <<'EOF' | tee work/chapters/ch50/seeds.txt
import json
from lab_gpt_public.experiment import Config, run
pub = json.load(open('runs/50/installed_smoke.json'))['rows']
mine = json.load(open('work/chapters/ch50/repro/smoke.json'))['rows']
print(f"max |published - rerun| final loss: {max(abs(a['final_loss'] - b['final_loss']) for a, b in zip(pub, mine)):.3e}")
c = json.load(open('runs/50/lab_gpt_public/configs/smoke.json'))
up = [run(Config(**{**c, 'seed': s}))['ratio'] for s in range(3, 23)]
frozen = [run(Config(**{**c, 'seed': s}), update=False)['ratio'] for s in range(3, 23)]
print('seeds 3-22 update ratios:', ' '.join(f'{r:.3f}' for r in up))
print(f'max_ratio={max(up):.6f} failures_at_0.5={sum(r >= 0.5 for r in up)} frozen_all_one={all(f == 1.0 for f in frozen)}')
EOF
```

**Metric:** byte identity of extracted files and upstream hashes; maximum absolute final-loss difference against the published rows; final/initial loss ratio per seed. **Error bar / variance source:** the twenty fresh seeds (initialization) give the spread of the ratio; the task, inputs and update count stay fixed. **What would change your mind:** a nonzero rerun difference on the same CPU type means the package is not deterministic as published; any fresh seed at or above `0.5` means “passes for every tested seed” was seed luck and the threshold or step count must change; a changed `model.py` or `optim.py` means the package no longer contains what it says. A hash mismatch with identical extracted files is the interesting middle case: the declared provenance is stale, the code is not. **What this does not show:** language quality, other hardware, or detection of any bug but missing updates.

Fill `work/chapters/ch50/results.md`: **check | prediction | observed | verdict**, one row each for provenance, rerun and fresh seeds (the [experiment record](../code/research/experiment_record_50.md) gives the fields).

The complete chapter verification uses:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/research/test_research_50.py -q
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

**[run here]** final verification output:

```text
..........                                                               [100%]
10 passed in 3.49s
```

The report (local/historical artifact omitted) preserves commands and limitations. The standalone package suite separately reports six passing tests; the chapter suite invokes it as one integration check.

## 50.7 A portfolio plan: five artefacts over twelve months

> **Mental model**
>
> ```text
> skill gap -> scoped project -> checked artefact -> critique -> repair
>           -> portfolio evidence -> next skill gap
> ```
>
> **Model:** A portfolio is a sequence of demonstrated abilities, not a posting quota.
> **Replaces:** “More links automatically create a stronger application.”
> **Do now:** Assign one existing artefact a specific skill claim and identify its weakest evidence.

**What actually happens, step by step.** Choose the role-relevant abilities you need to demonstrate, inspect current evidence, and select projects that close distinct gaps. Finish each with an external-facing object and a critique. Repair weak evidence before adding another object. Periodically update the plan using what you learned about your interests, available time and project scope.

The following **five-artefact, twelve-month** schedule is a proposed planning exercise, not an estimate of hiring probability or a promised development timeline. The [tracker](../code/research/portfolio_tracker.md) records evidence and unfinished work. Its signal categories map to [Chapter 53.3](53_path_to_a_research_lab.md): reproduction, systems understanding, research taste, clear writing and collaboration. Use that chapter to connect your evidence to specific roles.

| Proposed window | Artefact | Hiring signal to make inspectable | Completion criterion |
|---|---|---|---|
| Months 1–2 | Chapter 49 reproduction and report | Experimental judgment | A reader regenerates the claim table and understands discrepancies |
| Months 3–4 | Chapter 32/36 systems investigation and post | Systems understanding and clear writing | A trace tests a named bottleneck hypothesis |
| Months 5–6 | Chapter 51 upstream contribution | Collaboration and software quality | Review discussion, regression test and maintainer disposition are linked |
| Months 7–9 | Chapter 52 independent project | Research taste | Baseline, ablation and potentially falsifying result are public |
| Months 10–12 | Maintained package/model/dataset release and talk | Reliability and communication | An external user succeeds and limitations remain visible |

These objects can share infrastructure and questions. The systems post can motivate the independent project. A reproduction bug can become an upstream contribution. Shared work reduces duplicated setup, but credit the relationship: a thread, post and talk about the same experiment are multiple communication forms, not independent discoveries.

For a research-engineering direction, make operational correctness, profiling, maintainability and collaboration easy to inspect. For a research-scientist direction, emphasize question choice, alternative hypotheses, fair comparisons and what the result changes. This is our judgment about evidence design, not a factual claim that all employers use those categories identically. [Chapter 53](53_path_to_a_research_lab.md) connects them to documented role requirements.

A useful portfolio landing page begins with the strongest supported claim for each project, your contribution, the evidence link and its limitations. Do not make a reviewer open every notebook to learn what changed. Include failed or inconclusive work if it demonstrates a sound diagnosis. Retire broken demos or clearly label them as historical; maintaining a misleading public artefact creates evidence against the reliability you meant to demonstrate.

Review the tracker monthly as a practice prescription. Record which skill improved and cite the object that shows it. If a project expands beyond its budget, reduce the claim or defer it explicitly. Do not replace a missing result with a broader title. A clean stop with preserved evidence can be a better engineering decision than an indefinite project whose final state nobody understands.

### 🛠 Build: the artefact

Keep in `work/chapters/ch50/`: `provenance.txt`, `repro/`, `seeds.txt`, `scaling/`, `results.md`, `log.md`, `abstract.md`, and a `README.md` naming the claim, command and source paths for each artefact you would make public. Compare with the author's `runs/50/` (package, post, critique); compare, do not copy. Check your work:

```bash
.venv/bin/python - <<'PY'  # the done-when check
import json, pathlib, re
d = pathlib.Path('work/chapters/ch50')
prov, seeds = (d / 'provenance.txt').read_text(), (d / 'seeds.txt').read_text()  # made by your 🔬 run
assert 'model.py' in prov and 'optim.py' in prov, 'provenance.txt must compare both extracted files'
assert len(json.loads((d / 'repro/smoke.json').read_text())['rows']) == 6, 'rerun the published command'
ratio = re.search(r'max_ratio=(\S+)', seeds).group(1)
res, log, ab = (open(d / f).read() for f in ('results.md', 'log.md', 'abstract.md'))
assert ratio in res and 'upstream' in res.lower(), 'results.md: your max ratio and the provenance verdict'
assert re.search(r'^Prediction:[ \t]*[^_\s]', log, re.M), 'log.md: the prediction you wrote before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md: score it'
assert 120 <= len(ab.split()) <= 180 and 'We evaluated a publication harness' not in ab, 'abstract: your own'
print('Chapter 50 done-when: PASS; max_ratio', ratio)
PY
```

**Done when:** that command prints `Chapter 50 done-when: PASS` and a fresh reader can follow your README to each result and see what you contributed beyond the tutorial. On a fresh clone it fails at `provenance.txt`; it keeps failing until the audit has run, your table records the fresh-seed maximum and the provenance verdict, your prediction is written and scored, and the abstract is yours. Include earlier `work/chapters/chNN/` work selectively, after checking its evidence and rights.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your audit* using **claim → why → evidence → caveat**: “I checked whether a stranger could ____. This matters because ____. The rerun differed by ____; twenty fresh seeds gave a maximum ratio of ____; the provenance check found ____. This establishes ____, but leaves ____ untested.” Fill the blanks from `seeds.txt` and `provenance.txt`, not memory.

Whiteboard task: draw config → model → logits → loss → backward → optimizer update → next loss. Cross out the update and explain why execution can still finish. Then draw the evidence path from raw JSON to the README table.

Write a 150-word abstract of your audit in `work/chapters/ch50/abstract.md`. The author's abstract of the reference experiment ([run here]) models the structure; do not copy it:

We evaluated a publication harness for the tutorial's decoder-only Transformer using a fixed synthetic next-token task on CPU. The comparison paired normal optimization with a negative control that performed backward passes but omitted optimizer updates. Across seeds zero, one and two, ten updates reduced cross-entropy from 2.210347, 2.192563 and 2.204160 to 0.208291, 0.627811 and 0.298961 respectively. All negative controls retained their initial loss. The updated final-to-initial ratios were below the predeclared diagnostic threshold, whereas each control ratio was one. These measurements show that the proposed learning check detects this specific missing-update failure under the tested configuration. They do not establish held-out language quality, distributed correctness or robustness across hardware. The package also checks causal-prefix invariance, incremental-cache agreement and weight tying. We preserve configuration, source hashes and loss trajectories so readers can audit the claim. A useful next check would introduce a target-shift bug while preserving optimizer execution and tensor shapes.

“Why not just test gradients?” *Gradients can exist even when updates never execute; the paired loss check tests a later part of the path.*

“What could make this result misleading?” *Easy repeated data can be memorized by a system that generalizes poorly; we explicitly test plumbing, not language quality.*

**The senior-researcher follow-up** — the question a senior colleague asks after your two minutes: “Your package's upstream hash no longer matches. Would you still publish it, and what would you change first?” *A good answer separates provenance from correctness: the diff shows the extracted code is identical, so the results stand, but the declared upstream is stale and must be updated, or pinned to a commit rather than to a moving file, before release. It names the mechanism that prevents recurrence: a CI job that rebuilds from the pinned source and fails on any byte difference.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch50/log.md` with the [log template](../code/research/research_log_template.md) fields (date, question, prediction, result, surprise, next), linking `provenance.txt`, `seeds.txt` and the rerun JSON. **Score the prediction** on a `Prediction score:` line: **hit** if you called all three audit outcomes (rerun exact, provenance verdict, any fresh-seed failure) correctly, **near** if two, **miss** if fewer; if you predicted only a direction, do not retroactively claim a number. **After scoring**, compare with the author's audit **[run here]** on an x86 laptop: rerun difference `0.000e+00`; `max_ratio=0.308194`, no failures, every frozen ratio `1.0`; `model.py` and `optim.py` identical, but the recorded `train_gpt.py` hash no longer matches, because the trainer was later fixed outside the extracted `make_optimizer`.

Open questions: which additional control catches label misalignment without changing shapes ([Transformer explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md); [Chapter 60](60_testing_ml_code.md) tests exactly this)? Which trace would distinguish communication delay from host overhead ([Chapter 32](32_profiling_and_optimization.md))? Should a public package pin its upstream to a commit or to file hashes ([Pineau explainer](../paper/explainers/pineau_reproducibility_2003.12206.md))?

**Submit for critique.** Render the fixed prompt with your files and paste it into Claude or Codex with [`rubric.md`](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch50/log.md ABSTRACT=work/chapters/ch50/abstract.md \
  RESULTS=work/chapters/ch50/results.md RAW=work/chapters/ch50/seeds.txt > work/chapters/ch50/critique_prompt.txt
```

Record the critique and your response in the log; correct wrong claims, dispute unsupported criticism with evidence, and choose the next experiment explicitly.

## ✅ Check yourself

1. What makes an artefact a verifiable claim? *(A reader can trace its specific assertion to inspectable evidence and identify its scope and your contribution.)*
2. Why is a seed insufficient for reproducibility? *(Code, inputs, example order, environment and numerical behavior can still change.)*
3. What does `make reproduce` establish here? *(The package reruns a CPU fixed-batch diagnostic; the separate scaling script only reanalyzes archived logs.)*
4. Why does the DDP post avoid claiming improved convergence? *(Global tokens per update grow, and the reported losses are training losses at unmatched token budgets.)*
5. Is an arXiv endorsement scientific peer review? *(No; the documented endorsement process is distinct from peer review.)*
6. Why does the local skeleton leave its license decision pending? *(No source license was available to carry over, so it cannot assert redistribution rights for copied code.)*
7. What does the frozen-control experiment add beyond a successful exit? *(It shows that finite loss and completed backward passes can coexist with missing learning updates.)*
8. When should a portfolio project count as finished? *(When its bounded claim is checkable, provenance and limitations are visible, and the intended user can use or reproduce its evidence.)*

## Sources

Accessed 2026-12-08. The check notes are in `runs/review_20261208/aud-47-55/sources_checked_49_51.md`.

**Primary sources**

1. Pineau et al., "Improving Reproducibility in Machine Learning Research (A Report from the NeurIPS 2019 Reproducibility Program)" (2020), <https://arxiv.org/abs/2003.12206>. Used in the 🧠 block.
2. Anthropic, careers page, <https://www.anthropic.com/careers>. Used in §50.1.
3. GitHub Docs, "Building and testing Python", <https://docs.github.com/en/actions/tutorials/build-and-test-code/python>. Used in §50.2 and §50.5.
4. Choose a License (GitHub), MIT License <https://choosealicense.com/licenses/mit/> and Apache License 2.0 <https://choosealicense.com/licenses/apache-2.0/>; licence texts at <https://opensource.org/license/mit> and <https://www.apache.org/licenses/LICENSE-2.0>. Used in §50.2.
5. Creative Commons, CC BY 4.0 deed, <https://creativecommons.org/licenses/by/4.0/>. Used in §50.2.
6. Hugging Face Hub docs, "Model Cards" <https://huggingface.co/docs/hub/model-cards> and "Dataset Cards" <https://huggingface.co/docs/hub/datasets-cards>. Used in §50.2 and §50.5.
7. GitHub Docs, "Referencing and citing content" (Zenodo archiving and DOIs), <https://docs.github.com/en/repositories/archiving-a-github-repository/referencing-and-citing-content>. Used in §50.2.
8. arXiv, "Endorsement" <https://info.arxiv.org/help/endorsement.html> and "Submission overview" <https://info.arxiv.org/help/submit/index.html>. Used in §50.4.
9. NeurIPS 2025 Call for Papers <https://nips.cc/Conferences/2025/CallForPapers> and ICLR 2026 Author Guide <https://iclr.cc/Conferences/2026/AuthorGuide>. Year-specific examples in §50.4; the audit confirmed that the pages load and did not re-read their rules.
10. Kaplan et al. (2020) <https://arxiv.org/abs/2001.08361> and Hoffmann et al. (2022) <https://arxiv.org/abs/2203.15556>. Used in §50.4.
11. Marp <https://marp.app/>, asciinema quick start <https://docs.asciinema.org/manual/cli/quick-start/>, Ruff <https://docs.astral.sh/ruff/>. Used in §50.6 and §50.6b.

**Secondary sources to expand with**

- Wilson et al., "Good Enough Practices in Scientific Computing" (2017): repository layout, data and provenance habits.
- Mitchell et al., "Model Cards for Model Reporting" (2019), and Gebru et al., "Datasheets for Datasets" (2021): the papers behind the card formats.
- The Open Source Definition and the licence list of the Open Source Initiative: what "open source" permits and requires.
- Chapter 54 of this tutorial and its references: paragraph, figure and talk craft.

**Unverified claims**

- X/Twitter thread instructions (<https://help.x.com/en/using-x/create-a-thread>): the page refused the automated fetch on 2026-12-08 (HTTP 403).
- EleutherAI's Discord access and posting rules (already labelled in §50.5).
- The LessWrong and Alignment Forum "about" pages load; this audit did not re-read their participation rules.

Previous: [Chapter 49: Reproducing papers: the fastest way to learn, and your first public work ←](49_reproducing_papers.md)

Next: [Chapter 51: Contributing to open-source ML: PyTorch, vLLM, Hugging Face, llama.cpp, Triton →](51_contributing_to_open_source.md)
