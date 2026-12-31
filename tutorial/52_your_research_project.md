# Chapter 52: Your first original research project: a 12-week plan

> **Level:** 301–401. Assumes Chapters 19, 34, 36 and 37; follows the research craft of Chapters 47–51.
> **Goal:** Choose a question your resources can resolve, run a pilot that can disprove its premise, and turn a bounded experiment into a reproducible public contribution.
> **Code:** [`power_sim.py`](../code/research/power_sim.py), [`project_plan_template.md`](../code/research/project_plan_template.md), [`litreview_template.md`](../code/research/litreview_template.md), and [`test_research_52.py`](../code/research/test_research_52.py). · notebook: [notebooks/nb52_your_research_project.ipynb](../notebooks/nb52_your_research_project.ipynb)

---

You can now build and train a Transformer. The next task is deciding what deserves to be trained, what observation would answer your question, and what somebody else could responsibly conclude from your results. This chapter turns those decisions into a project with an end date.

The schedule is a proposed working allocation, **(my estimate)**, not a promise about research speed or publication. All menu sizes, budgets, thresholds and week assignments below are **[expected] design choices (my estimate; unverified)** unless labelled otherwise. The only new measured results are the CPU simulation in §52.5. No Spark job, cloud rental, model training or publication was performed for this chapter.

Chapters [38](38_study_guide.md) and [42](42_evaluation.md) provide the study paths and evaluation statistics in depth. Chapters [47](47_how_research_works.md) and [50](50_producing_public_work.md) supply the research loop and public-work structure. The necessary procedures are also explained here. Existing [Chapter 36](36_experiments_one_gpu_to_many.md) supplies the run contract; [Chapter 37](37_capstone_training_runs.md) supplies the training foundations.

### 🧠 Think: the question behind this chapter

Can the repetitions you can afford distinguish a useful improvement from seed noise, and how would you know before spending twelve weeks? The field still argues about it: [Bouthillier et al. (2021)](../paper/explainers/bouthillier_benchmark_variance_2103.03098.md) showed benchmark comparisons decided by unmeasured variance, and [Dodge et al. (2019)](../paper/explainers/dodge_show_your_work_1909.03004.md) showed that a reported winner partly reflects how many configurations were tried. The tempting prior is that a few seeds and a broad search make a small study informative. This chapter's pilot tests it on a comparison you know: Chapter 47's screen, peak LR 0.001 against 0.003 in the lab GPT at 120 updates.

Prediction: ____ (write it in your log before continuing). Write (a) the standard deviation, in nats per character, of the paired seed difference (loss at 0.001 minus loss at 0.003) over three seeds; (b) the paired seeds needed for 80% power to detect a 0.05-nat improvement at that noise; (c) whether a ten-pair budget earns **GO**, **NARROW** or **STOP** under the 🔬 rule. Your own Chapter 47 seeds are a fair prior.

## 52.1 What “original” means at your scale

> **Mental model**
> ```text
> existing claim -> unresolved decision -> controlled observation
>                -> scoped claim -> reusable evidence
> ```
> **Model:** A small, sharp, reproducible contribution beats a big vague one.
> **Replaces:** Originality requires a new architecture or a leaderboard record.
> **Do now:** Name one decision a reader could change after seeing your result.

**What actually happens, step by step.** First identify an uncertainty. Next describe who needs it resolved and under which conditions. Then choose an observation that separates competing answers. Finally package that observation so another person can inspect or repeat it. “I used LoRA” is an activity. “At a fixed adapter parameter budget, this placement is less sensitive to data order on this task” is a candidate contribution.

Originality concerns what the work adds to public knowledge. A new measurement can establish a previously undocumented hardware boundary. A new ablation can reveal that a benefit came from preprocessing rather than the proposed mechanism. A cleaner explanation can connect an equation to an implementation and expose a consequential ambiguity. A negative result can make a specific expensive search less attractive. None needs a new state of the art, meaning the strongest published score under a particular benchmark protocol.

The burden is to demonstrate the addition. An explanation that merely restates a familiar tutorial is educational work; it becomes a research contribution when it resolves a real ambiguity, establishes a new equivalence, or tests an interpretation others could get wrong. A negative result needs a functioning baseline, adequate sensitivity and a stated domain. A broken implementation cannot tell us that a method fails. An imprecise experiment cannot tell us that its effect is negligible.

Consider the [LoRA explainer](../paper/explainers/hu_lora_2106.09685.md), particularly its discussion of the original rank and placement ablations. “Does rank matter?” is already too broad and too familiar. A better candidate asks whether a placement preference persists under matched trainable parameter counts, a fixed data regime and repeated seeds in your chosen small model. Your addition might be an interaction: changing rank has a different consequence depending on where adapters are placed. That requires comparing differences across conditions, rather than announcing that one setting won.

Before writing code, write the strongest claim the design could support, then a plausible result that would force a weaker claim. If the two sentences are identical, the experiment cannot challenge your belief. “Adapter placement matters” survives almost every observation; “under this parameter budget, distributing adapters reduces held-out loss consistently across independently trained pairs” can fail through reversals, tiny differences or unusably wide uncertainty.

A useful project has several possible endings. The effect may replicate; the effect may disappear after matching compute; a measurement bug may explain the earlier impression; the question may already have been answered. Each ending changes your next action. Only the first ending depends on your favored hypothesis winning. The public artifact should preserve the actual ending rather than manufacture a success story.

Use the question and pitch fields of the [project template](../code/research/project_plan_template.md): beneficiary, uncertain decision, evidence, and claim boundary. “Understand quantization” has no finish line; “measure whether this calibration rule changes the size-dependent loss penalty for this model family” does.

## 52.2 Twelve project candidates with novelty potential

> **Mental model**
> ```text
> nearest paper + local constraint -> possible gap
>     -> pilot -> feasible contrast -> current-literature check
> ```
> **Model:** A project idea is a conditional bet on an unanswered comparison.
> **Replaces:** An experiment absent from one paper must be globally novel.
> **Do now:** Choose one candidate and write the closest result that could make it redundant.

**What actually happens, step by step.** Read the nearest case study, locate its actual evidence, narrow the proposed comparison, and search forward through later work before claiming novelty. “Open” below means **not settled by the cited library case study in the proposed regime**. It does not mean nobody has studied it. Global novelty remains **unverified** for every candidate. A small hardware port alone may be useful engineering without enough new understanding for a research paper.

The following are proposed experiment designs, not executed workloads. Spark-hours mean elapsed reservation time on the Spark, including overhead; they are not an architectural FLOP measure. Brev-dollar figures are spending ceilings **(my estimate)**, not provider quotes. Check the live quote using [Chapter 34](34_brev_cloud_gpus.md) before deciding whether the cloud design fits. No paid instance is authorized by this chapter. Each budget includes a limited pilot and repetitions, but actual feasibility must be measured.

### A. Small-model scaling laws under repeated data

**Question and gap.** Does changing the fraction of repeated training data shift the best parameter/token allocation at tiny scale? [Chinchilla](../paper/explainers/hoffmann_chinchilla_2203.15556.md) fits compute allocation over a different size/data regime; its fitted recommendation does not establish your repeated-data optimum. Read [Kaplan](../paper/explainers/kaplan_scaling_laws_2001.08361.md) as the competing allocation model.

**Design.** Train approximately 1M, 3M and 10M lab GPTs on document-separated licensed prose. Vary unique-data fraction while keeping total token exposures explicit. Compare fixed estimated FLOP budgets, held-out nats/token and residuals from the fitted curve. Budget: 18 Spark-hours **(my estimate)**. Fit only after inspecting individual runs; hold out a compute budget to test prediction.

**Risk and meaning.** Optimizer mismatch or too narrow a scale range can masquerade as a new exponent. A positive result is a reproducible allocation shift within this regime; a negative result is a bound on detectable shifts, not confirmation of a universal scaling law. Kill the exponent-fitting ambition if the pilot cannot distinguish curvature from seed noise.

### B. Quantization × model-size interactions

**Question and gap.** Does calibration diversity change quantization damage more for smaller members of the same family? [GPTQ](../paper/explainers/frantar_gptq_2210.17323.md) studies compensated weight quantization; it does not settle your calibration-diversity-by-size interaction under a common local protocol.

**Design.** Use fixed checkpoints near 100M, 300M and 1B parameters, one tokenizer family, and disjoint calibration/evaluation prose. Compare a floating-point reference with supported 4-bit and 8-bit weight paths. Measure loss increase, artifact size, peak memory and actual latency separately. Budget: 8 Spark-hours **(my estimate)**. Hold calibration token count fixed and vary its source diversity.

**Risk and meaning.** Different kernels or checkpoint training histories can confound the size interaction. A positive result identifies a calibration policy worth choosing at a particular size. A negative result narrows the useful policy difference. If only fake quantization runs, report numerical sensitivity; do not claim deployment compression or speed.

### C. When cheap multi-GPU training stops helping

**Question and gap.** At what model and batch sizes does communication erase the gain from adding affordable GPUs? [ZeRO](../paper/explainers/rajbhandari_zero_1910.02054.md) establishes sharded-state mechanisms; its large-scale results do not determine a crossover on your rented topology.

**Design.** Benchmark approximately 10M and 100M decoders on synthetic batches, then verify loss behavior on fixed text batches. Compare single-GPU, DDP and FSDP at fixed global batch. Record steady-step latency, tokens/second, peak memory and communication traces. Use one and two GPUs within the same node where possible. Ceiling: $40 Brev **(my estimate)**, contingent on a current quote and explicit rental authorization.

**Risk and meaning.** An interconnect difference can dominate the method difference. A positive result maps a useful crossover; a negative speedup is still a useful deployment constraint. Separate memory feasibility from throughput. Follow [Chapter 36.8](36_experiments_one_gpu_to_many.md) for distributed controls and include idle rental time in cost.

### D. Choosing a speculative-decoding draft

**Question and gap.** Is the smallest draft actually cheapest when prompts shift domain? The [speculative-decoding case study](../paper/explainers/leviathan_speculative_decoding_2211.17192.md) explains proposal and verification; it does not choose your draft for your prompt mixture and device.

**Design.** Fix a roughly 1B target and compare approximately 30M and 100M compatible drafts with the same tokenizer. Use held-out prose and structured-code prompts. Measure acceptance, end-to-end latency, output-token throughput and peak memory against ordinary target decoding. Keep sampling settings and requested lengths fixed. Budget: 6 Spark-hours **(my estimate)**.

**Risk and meaning.** Draft overhead or an incorrect rejection correction can invalidate the apparent gain. Distribution checks and tiny exact probability tests precede timing. A positive result changes the draft choice by workload; a negative result gives a boundary where plain decoding wins. Higher acceptance alone is not success: it can cost more to obtain.

### E. LoRA rank and placement under a fixed adapter budget

**Question and gap.** Does distributing capacity across attention and feed-forward projections improve robustness on small-data adaptation? The [LoRA paper's rank and placement analyses](../paper/explainers/hu_lora_2106.09685.md) already address related questions. The candidate extension is the matched-budget interaction with your task's data size, not rediscovering those analyses.

**Design.** Adapt one approximately 300M decoder on licensed instruction or structured-output examples. Compare query/value-only placement with a wider set of projections, choosing ranks to approximately match total trainable parameters. Report exact counts, supervised-token loss, task accuracy and seed spread. Budget: 12 Spark-hours **(my estimate)**.

**Risk and meaning.** Equal rank is not equal capacity; adapter scaling and learning-rate tuning can dominate. A positive result supports an allocation choice under the stated budget. A negative result may favor the simpler placement. Report the full-finetuning or frozen-model baseline appropriate to your question, with its compute cost visible.

### F. RoPE scaling and length generalisation

**Question and gap.** Does a context-extension rule preserve retrieval while harming ordinary continuation at short lengths? [YaRN](../paper/explainers/peng_yarn_2309.00071.md) studies frequency and attention scaling; its evidence does not guarantee the tradeoff for a tiny decoder trained on your length distribution.

**Design.** Train or reuse a roughly 10M RoPE decoder at length 256. Compare unchanged RoPE, position interpolation and a carefully implemented YaRN-style variant at 256, 512 and 1024 tokens. Use synthetic retrieval plus document-separated prose; report retrieval accuracy and position-binned loss. Budget: 16 Spark-hours **(my estimate)**.

**Risk and meaning.** Retrieval can reward shortcuts, and changed attention temperature is an additional intervention. Ablate temperature separately. A positive result identifies a task-dependent extension tradeoff. A negative result bounds useful extrapolation for this model, not the general validity of RoPE. Test masks and cache positions before attributing failure to positional geometry.

### G. Induction-head emergence versus training data

**Question and gap.** Does controlled repetition in training shift when copying behavior emerges? [Induction heads](../paper/explainers/olsson_induction_heads_2209.11895.md) links training transitions and small-model ablations; it does not establish the response to your controlled repetition schedule.

**Design.** Train two-layer attention-only models on synthetic sequences with matched token marginals but different repeated-span frequencies. Track copying accuracy, induction scores and loss at fixed checkpoints, across seeds. Ablate detected heads and use a matched random-head ablation. Budget: 10 Spark-hours **(my estimate)**.

**Risk and meaning.** A detector can respond to a positional shortcut. A positive result requires both behavior and causal ablation evidence. A negative detector result is not proof that the network lacks a copying mechanism. If the synthetic data make next-token prediction trivial, redesign the generator before scaling the experiment.

### H. GRPO versus DPO sample efficiency

**Question and gap.** At a fixed verifier-call budget, which procedure learns a simple verifiable task more reliably? [GRPO](../paper/explainers/shao_deepseekmath_grpo_2402.03300.md) and [DPO](../paper/explainers/rafailov_dpo_2305.18290.md) motivate different learning procedures; neither case study settles this matched acquisition-cost comparison in a tiny task.

**Design.** Start both from the same approximately 100M supervised checkpoint on generated arithmetic. Keep train/test problem templates disjoint. Charge DPO for generating and verifying preference pairs; charge GRPO for every sampled rollout, including failures. Plot held-out exact-match accuracy against verifier calls, generated tokens and wall time. Budget: 20 Spark-hours **(my estimate)**.

**Risk and meaning.** Offline versus on-policy data access is part of the comparison, not a hidden free resource. A positive result identifies an efficiency advantage under a named acquisition policy. A negative result may reveal that supervision or exploration is the bottleneck. First prove both implementations can improve a tiny task.

### I. Tokenizers evaluated in bits per byte

**Question and gap.** Does a vocabulary advantage survive when both quality and training exposure are measured in raw-text units? [BPE](../paper/explainers/sennrich_bpe_1508.07909.md) addresses subword translation; it does not rank decoder tokenizers under your byte-normalized budget.

**Design.** Train approximately 10M decoders with byte and learned BPE tokenizers on the same licensed documents. Match non-embedding capacity and disclose total parameters. Evaluate total negative log probability divided by raw UTF-8 byte count and by log two, with identical document boundaries. Compare both fixed-byte exposure and fixed-compute conditions. Budget: 18 Spark-hours **(my estimate)**.

**Risk and meaning.** Context measured in tokens covers different text lengths; vocabulary changes output-layer cost. A positive result changes a tokenizer decision under explicit constraints. A negative result can expose that a token-perplexity advantage was a unit mismatch. Keep boundary-token treatment explicit and verify every document round-trips to its original bytes.

### J. Deduplication at small data scale

**Question and gap.** Does removing near-duplicates help when the remaining corpus is small enough to be repeatedly reused? The [Llama 3 data recipe](../paper/explainers/dubey_llama3_herd_2407.21783.md) includes deduplication; a bundled large-scale recipe does not isolate your small-data tradeoff.

**Design.** Train a roughly 10M decoder on a licensed document collection with controlled duplicate injection. Compare no deduplication, exact deduplication and a declared near-duplicate rule. Keep validation uncontaminated and report both fixed-token exposure and fixed-unique-document views. Measure held-out loss, memorized continuation rate and retained-data composition. Budget: 14 Spark-hours **(my estimate)**.

**Risk and meaning.** Deduplication may remove a domain disproportionately; extra epochs may compensate for removed data. A positive result supports a threshold under your mixture. A negative result may show harmful data removal or insufficient sensitivity. It does not establish that contamination is harmless. Audit cluster assignments before training.

### K. bf16 versus fp8 stability

**Question and gap.** Which activation or gradient outliers predict instability in a supported fp8 training path? [Mixed precision](../paper/explainers/micikevicius_mixed_precision_1710.03740.md) explains precision management; [DeepSeek-V3](../paper/explainers/deepseek_v3_2412.19437.md) provides an fp8 training case study. Neither settles your small-model/kernel combination.

**Design.** Compare bf16 and a verified native fp8 path for approximately 10M and 100M decoders, on fixed text and identical updates. Record loss, nonfinite events, clipping frequency, scale histories and gradient norms. Budget: 10 Spark-hours, or a $30 Brev ceiling if supported kernels require another machine **(my estimate)**.

**Risk and meaning.** Hardware capability does not establish library support. Gate the project on a correct forward/backward pilot. CPU rounding emulation can test numerical hypotheses but cannot support a native-fp8 performance claim. A positive result identifies a diagnostic or mitigation; a negative result bounds observed instability within the tested run length.

### L. Evaluation variance as the research object

**Question and gap.** When does an inexpensive evaluation subset reverse a small-model ranking, and how much uncertainty comes from training seeds? The [BLEU reporting study](../paper/explainers/post_clarity_bleu_1804.08771.md) isolates metric-procedure sensitivity. It does not provide this document/seed decomposition for local decoder loss.

**Design.** Compare two fixed training recipes of a roughly 10M lab GPT. Preserve per-document summed loss and target counts on disjoint held-out prose. Vary evaluation document count and analyze independent paired training seeds. Measure paired nats/token differences, conditional ranking reversals and evaluation time. Budget: 12 Spark-hours **(my estimate)**, with cheaper entry if checkpoints already exist.

**Risk and meaning.** Token windows from one document are correlated, and reused checkpoints are not new seeds. A positive result establishes where evaluation changes a decision. A negative result can justify a cheaper evaluator within this domain. If seed variation dominates, the useful finding is that more evaluation cannot substitute for more training replicates. Section 52.8 develops this candidate.

## 52.3 The twelve-week plan is a sequence of decisions

> **Mental model**
> ```text
> W1 question -> W2 feasibility -> W3–6 evidence -> W7–8 challenge
>       -> W9 draft -> W10 reproduction -> W11 critique -> W12 release
>                         W4: go / narrow / stop
> ```
> **Model:** Milestones buy information before they commit more resources.
> **Replaces:** A research plan is a calendar of training jobs.
> **Do now:** Put the week-four decision and maximum loss of compute in your plan.

**What actually happens, step by step.** Start from the [week-by-week template](../code/research/project_plan_template.md). Give each week an inspectable output, an exit condition and a fallback. The schedule below is a proposed allocation **(my estimate)**. If life or compute access changes, move dates while preserving the order of decisions. A delayed pilot should not be compensated for by deleting independent verification.

| Week | Milestone | What must exist at the end |
|---|---|---|
| W1 | Question, pitch, literature review of ten papers | Comparison table; nearest competing result; falsifiable claim |
| W2 | Pilot | Correct measurement path; runtime range; variance estimate; stop decision |
| W3 | Main experiments begin | Frozen primary comparison; completed baseline/treatment pairs |
| W4 | Main experiments and kill-or-pivot checkpoint | Written decision with evidence and remaining budget |
| W5 | Main experiments continue | New independent repetitions; visible failure ledger |
| W6 | Main experiments close | Planned versus completed matrix, with exclusions explained |
| W7 | Analysis | Effect sizes, uncertainty, raw-data inspection and candidate figures |
| W8 | Ablations | A test of the strongest alternative explanation |
| W9 | Write-up draft | Complete argument, limitations and mock-review response |
| W10 | Repo and reproducibility | Clean-checkout attempt and documented compute requirement |
| W11 | Feedback round | Specific critiques and a response ledger |
| W12 | Publish and thread | Versioned artifact, scoped public claim and follow-up decision |

Week one removes hidden assumptions. “Same compute” could mean tokens, approximate FLOPs, GPU wall time or money; choose the one that answers your question and record the others.

Week two must exercise the whole path: load data, train or load the baseline, measure, save, aggregate, and regenerate a small table. Do not leave evaluation to week seven. Include a deliberately obvious control your metric should detect and an identical-checkpoint comparison that should show no difference.

During weeks three through six, launch complete comparison blocks: for a paired design, finish both arms for a seed before inspecting a growing leaderboard. Preserve the [Chapter 36.1 run contract](36_experiments_one_gpu_to_many.md#361-an-experiment-starts-with-a-question) plus dataset hashes and the exact command, and never mix an interrupted run with completed runs at their final horizon.

At week four, ask whether the remaining study can answer the original decision. **Go** if the pipeline is trustworthy and useful precision fits the remaining budget. **Pivot** if a narrower question is both interesting and identifiable. **Stop** if the key intervention is unavailable, the comparison is already settled, or the required precision is unaffordable. Stopping should produce a small report explaining the feasibility result. It is not permission to rebrand a bug as a negative scientific finding.

A pivot creates a new dated hypothesis and separates exploratory observations from fresh confirmation. Suppose you notice that one document source dominates the effect. You may formulate a source-specific question, but the same observations that suggested it cannot also serve as independent confirmation. Keep them as discovery data; reserve new source material or seeds where feasible. If you cannot, clearly call the result exploratory.

The research-log cadence follows [Chapter 47.5](47_how_research_works.md#475-the-research-log-preserve-the-decision-not-just-the-terminal): before each run, the prediction and decision rule; afterward, what changed your belief; each week, a decision memo (evidence, ambiguity, spent resources, next deciding experiment). Use the [chapter-local log form](../code/research/ch52_research_log_template.md), which extends the shared [research-log form](../code/research/research_log_template.md) with prediction scoring.

Budget tracking is part of inference: failed jobs, calibration, compilation, evaluation and retries all consume resources. Track allocated, elapsed and remaining Spark-hours and the projected cost to finish; [Chapter 34](34_brev_cloud_gpus.md) adds cloud rates and verified shutdown, and [Chapter 36's matched-budget rules](36_experiments_one_gpu_to_many.md#364-track-observations-then-compare-like-with-like) govern comparisons.

## 52.4 Do the literature review as an adversarial search

Manage references with [§P5.5](00_phd_research_5_citations_and_sources.md#p55-reference-management-a-bibliography-you-can-regenerate).

> **Mental model**
> ```text
> question -> synonyms -> nearest papers -> references + citing papers
>          -> comparison table -> surviving gap -> revised question
> ```
> **Model:** A literature review tries to defeat your novelty claim before compute does.
> **Replaces:** Collecting supportive abstracts establishes a research gap.
> **Do now:** Search for your intended conclusion phrased as if it were already a paper title.

**What actually happens, step by step.** Translate your question into mechanism words, task words and measurement words. Search combinations, inspect the nearest papers, then follow references backward and citations forward. Record the query and date. Separate “not found in this search” from “does not exist.” Read apparently redundant papers especially carefully: discovering redundancy now is cheaper than discovering it after training.

| Search tool | Documented capability | How to use it for this project |
|---|---|---|
| arXiv | **[from docs]** Search title, author or abstract words; open a paper directly by entering a known identifier. [Guide](https://info.arxiv.org/help/find/index.html) | Find exact versions and search alternative names for the mechanism. |
| Semantic Scholar | **[from docs]** Sort results by relevance, citation count, influential papers or recency. [Official FAQ](https://webflow.semanticscholar.org/faq/ranking-function) | Compare relevant and recent results; do not let citation counts exclude recent counterevidence. |
| Google Scholar | **[from docs]** Use “Cited by,” “Related articles,” date filters, alerts and citation export. [Help](https://scholar.google.com/intl/en/scholar/help.html) | Follow work that builds on or challenges your nearest baseline. |
| alphaXiv | **[from docs]** A research discovery and discussion platform. [Discovery](https://www.alphaxiv.org/) and [discussion guide](https://www.alphaxiv.org/commentguidelines) | Discover candidate papers and questions, then verify claims in the original paper. |

For evaluation variance, initial search phrases might be “language model evaluation subset ranking,” “paired training seeds loss variance,” and “document bootstrap perplexity.” Search “benchmark reliability” too: the literature may use a different name for your problem. These are proposed queries, not a claim that a comprehensive novelty search was completed here. The [filled local reading table](../code/research/ch52_example_litreview.md) explicitly distinguishes library evidence from the still-required current search.

Ten papers in a week means ten structured records, not ten papers understood equally deeply. Use Chapter 47's three-pass method; the first pass decides which papers deserve the third. Write down what you skipped so a shallow pass never becomes an authoritative citation.

The [review template](../code/research/litreview_template.md) asks for the exact version, claim location, models, data, compute, unresolved comparison and reading depth. A useful row for LoRA says that the original work already includes rank and placement ablations, points to those tables, and narrows your proposed extension. A weak row says “low-rank methods are efficient.” The former can prevent a redundant project; the latter only decorates a related-work section.

Citation is a provenance operation: attach it to the sentence it supports, cite the original result rather than a summary, and pin any repository you followed separately from its paper. **BibTeX** stores bibliographic fields under a citation key; the checked example is `ch52_references.bib` (not included in public edition), whose entry for the BLEU reporting paper names the [arXiv version](https://arxiv.org/abs/1804.08771) actually consulted. Never silently turn a preprint into an accepted paper.

The related-work paragraph says what the prior method establishes, what your study changes, and what comparison remains. If the current search finds the same experiment, reproduce a disputed result, test a genuinely different boundary, or stop; “they used another GPU” needs a reason to matter.

**At thesis scale.** Keeping this review alive for years as a mapped, logged literature is [PhD research 2 §P2.2](00_phd_research_2_the_craft_of_doctoral_research.md#p22-literature-mastery-search-maps-and-the-hundred-paper-year).

## 52.5 The pilot: the smallest experiment that could kill the idea

> **Mental model**
> ```text
> useful effect X + plausible noise -> simulated study -> detection probability
>                  real pilot -> revised noise/time -> go / narrow / stop
> ```
> **Model:** A pilot purchases a decision about the full experiment.
> **Replaces:** A pilot is a small run selected because its curve looks promising.
> **Do now:** Write the failure that would stop your main experiment before running it.

**What actually happens, step by step.** Verify measurement identity, show that the baseline works, measure the cost of a complete comparison, and estimate whether your useful effect is distinguishable from variation. A pilot is allowed to reveal that the intended study is too expensive. It is not allowed to hide that finding behind an expanding hyperparameter sweep.

Define the **estimand**, the quantity your study intends to estimate. Here it is the mean loss improvement across independently trained paired seeds, under a fixed training and evaluation protocol. Within seed $s$, let $D_s=L_{A,s}-L_{B,s}$, so positive means treatment B has lower loss. Pairing uses the same underlying random conditions where possible. It helps only insofar as those conditions create shared variation; matching seed integers does not guarantee useful correlation.

**Power** is the probability that a specified test detects a specified real effect under a specified data-generating model. It is not the probability that your favored hypothesis is true. The script assumes independent Gaussian seed differences with mean $\delta$ and **known** standard deviation $\sigma$. Then $\bar D$ has standard deviation $\sigma/\sqrt n$. A two-sided normal test rejects zero when $|\bar D|/(\sigma/\sqrt n)$ exceeds its chosen cutoff.

The known-standard-deviation assumption makes this a transparent planning model, not a ready-made analysis of real training. With a small real pilot, your estimate of standard deviation can itself be very uncertain. A paired t procedure, a justified randomization test, or an appropriate bootstrap may be needed for the actual data. Heavy tails, dependence, failed runs and nonstationary data can change the answer substantially. Simulate plausible low and high noise, not just the most favorable pilot estimate.

Our design inputs are an improvement of 0.01 nats/token and a paired-seed standard deviation of 0.02 nats/token. These are **assumptions**, not measurements from a Transformer. The script also tests searching several configurations. **Family-wise false-positive probability** means the chance of at least one false rejection across that family. A Bonferroni correction divides the family's error allowance by the number of comparisons; it protects against false discoveries at the price of lower detection power per contrast.

### The planning simulation: search breadth against repetitions

**Hypothesis:** broad uncorrected search increases false discoveries, while few paired seeds often miss a useful effect. Before reading the table, write in your log which way the false-positive frequency moves when one comparison becomes eight uncorrected comparisons. **Design:** vary paired-seed count and configuration count; hold effect, noise, test level and simulation seed fixed. The control is zero effect; the baseline is a single comparison. In the power calculation only the first contrast carries the planted effect. Configurations are independent in this teaching model.

Run from the repository root **[run here]**:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/power_sim.py --out work/chapters/ch52/power_default
```

Without `--out` the script writes to `work/chapters/ch52/power` and replaces the `config.json` and `results.csv` already there; name a directory per run, as here. The reference output, saved in `power_output.txt` (local/historical artifact omitted), is **[run here; synthetic studies, not trained models]**:

```text
Gaussian known-SD simulation; delta=0.01 sigma=0.02 trials=20000 seed=0
 n  k correction   power null_any analytic mc_se
 3  1 none       0.1393 0.0482 0.1393 0.0024
 3  1 bonferroni 0.1393 0.0482 0.1393 0.0024
 3  8 none       0.1380 0.3396 0.1393 0.0024
 3  8 bonferroni 0.0321 0.0503 0.0310 0.0012
10  1 none       0.3572 0.0482 0.3526 0.0034
10  1 bonferroni 0.3572 0.0482 0.3526 0.0034
10  8 none       0.3510 0.3396 0.3526 0.0034
10  8 bonferroni 0.1229 0.0503 0.1244 0.0023
40  1 none       0.8898 0.0482 0.8854 0.0022
40  1 bonferroni 0.8898 0.0482 0.8854 0.0022
40  8 none       0.8851 0.3396 0.8854 0.0023
40  8 bonferroni 0.6689 0.0503 0.6656 0.0033
```

Copy results into the [results template](../code/research/ch52_results_template.md). Columns are seeds, configurations, correction, planted-effect detection, any null rejection and Monte Carlo uncertainty. `analytic` is an independent mathematical check; `mc_se` measures uncertainty from finite simulated trials, not uncertainty in your real-world noise assumption.

**Analysis questions:** Which allocation buys more power? Which false-positive rate matters if you publish whichever configuration wins? What happens when you double `--sigma`? **What would change your mind:** simulated null rejection far outside its sampling tolerance, disagreement with analytic power, or pilot evidence that the independence/normality assumptions fail. The last finding changes the model, not merely its random seed.

Framed as a research result: the question was how much search breadth and how few seeds a small project can afford. Under stated assumptions this table answers it: eight uncorrected comparisons raise the chance of a false rejection from 0.0482 to 0.3396, Bonferroni restores 0.0503 at a cost in power, and only forty pairs reach usable power at σ = 0.02. That rules out "more configurations are free". It does not show that σ = 0.02 describes real training; the 🔬 block below measures σ.

### Read the mechanism, not just the table

The script generates the distribution of study means directly. Under its Gaussian assumptions, that is equivalent to drawing every individual seed difference and averaging, but cheaper. The null study compares standardized noise with the cutoff. The alternative study shifts the first contrast by $\delta\sqrt n/\sigma$. Both use the same draws, reducing irrelevant Monte Carlo variation when comparing corrections.

**[run here]** The full output gives `independent_null_any_k8=0.3366`, obtained from $1-(1-\alpha)^k$ with the selected error level and configuration count. Compare that with measured `0.3396`. The repeated null values across seed counts are intentional: the standardized null distribution does not depend on sample size, and the script reuses the simulation seed. They are not independent replications of the simulation.

**[run here]** The approximate single-contrast sample-size calculation gives `approx_n_for_80pct_single_contrast=32`. It uses

$$
n\approx\left\lceil\left(\frac{(z_{1-\alpha/2}+z_{0.8})\sigma}{|\delta|}\right)^2\right\rceil,
$$

where $z_p$ is a standard-normal quantile. This approximation neglects the small opposite-tail contribution. The simulation reports exact normal-model power beside the empirical frequency, so you can inspect that distinction. Treat the result as a planning sensitivity calculation, not a universal instruction to use that many ML seeds.

More configurations do not replace independent training repetitions. Real sweeps share a baseline and have correlated outcomes, so the independence formula may be wrong (Bonferroni's bound still holds). Predeclare which observations select a configuration and which evaluate it.

For candidate L, repeated evaluation documents measure uncertainty conditional on saved checkpoints; training seeds measure a different source. Resample whole documents (or source clusters), never overlapping token windows; [Chapter 42](42_evaluation.md) expands this.

| Pilot symptom | Likely problem | Next deciding action |
|---|---|---|
| Same checkpoint gets different deterministic loss | Evaluation state, masking or aggregation error | Compare per-document sums and target counts |
| Apparent effect vanishes across seeds | Training variation dominates | Narrow claim or budget more independent pairs |
| Narrow intervals from overlapping windows | Pseudoreplication | Resample documents or source clusters |
| Fast kernel fails correctness control | Implementation mismatch | Stop timing and repair the comparison |
| Budget consumed before baseline completes | Runtime assumption failed | Reduce scope before confirmatory collection |
| Every new search produces a new winner | Selection noise or shifting question | Freeze the primary contrast and confirm afresh |

A nonsignificant difference is inconclusive unless precision rules out effects large enough to matter. If you want to argue practical equivalence, state the equivalence margin before seeing results and use an appropriate interval or equivalence procedure. A pilot with low power cannot establish “no effect.” Its honest conclusion may be “this budget cannot resolve the question.”

### 🔬 Do: an experiment, end to end

**Research move: a pilot with a pre-registered decision rule.** You measure a real paired comparison's noise and let a rule written *before* the runs decide go, narrow or stop: not whether the treatment works, but whether the full study could tell.

**Hypothesis.** At three paired seeds, the Chapter 47 comparison (peak LR 0.001 against 0.003, lab GPT, 120 updates, CPU) is too noisy for a ten-pair study to reach 80% power at δ = 0.05 nats. **Prediction.** Copy your 🧠 prediction into `work/chapters/ch52/log.md` as a `Prediction:` line before running; 📓 scores it.

**Design.** Unit: one pair (same seed and batch order, two learning rates). δ = 0.05 is Chapter 47's pre-registered threshold; ten pairs is §52.8's provisional budget. **Rule, fixed in `prereg.json`:** GO if the pairs needed at the pilot SD fit the budget; NARROW if they fit only at the optimistic end of the SD's 95% interval; STOP otherwise. A project with its own paired pilot uses the same layout.

**Run it** **[run here]** (six CPU runs of about 5 s). Output goes to `work/chapters/ch52/`; the author's stays in `runs/52/`.

```bash
mkdir -p work/chapters/ch52/pilot
cat > work/chapters/ch52/prereg.json <<'EOF'
{"control_lr": "0.001", "candidate_lr": "0.003", "seeds": [0, 1, 2], "delta": 0.05,
 "budget_pairs": 10, "rule": "GO / NARROW / STOP as in Chapter 52", "written": "PUT THE DATE HERE"}
EOF
for s in 0 1 2; do for lr in 0.001 0.003; do
  OMP_NUM_THREADS=4 .venv/bin/python code/research/ch47_experiment.py train \
    --lr $lr --seed $s --out work/chapters/ch52/pilot/lr$lr-s$s > /dev/null
done; done
.venv/bin/python - <<'PY' | tee work/chapters/ch52/pilot/decision.txt
import json, math, pathlib, statistics as st
z, d = st.NormalDist().inv_cdf, pathlib.Path('work/chapters/ch52')
P = json.loads((d / 'prereg.json').read_text())
v = lambda lr, s: json.loads((d / f'pilot/lr{lr}-s{s}/done.json').read_text())['final_val']
D = [v(P['control_lr'], s) - v(P['candidate_lr'], s) for s in P['seeds']]
sd, k = st.stdev(D), len(D) - 1
sd_low = sd * math.sqrt(k / (k * (1 - 2/(9*k) + z(.975) * math.sqrt(2/(9*k))) ** 3))  # Wilson-Hilferty
n80 = lambda s: math.ceil(((z(.975) + z(.8)) * s / P['delta']) ** 2)
dec = 'GO' if n80(sd) <= P['budget_pairs'] else 'NARROW' if n80(sd_low) <= P['budget_pairs'] else 'STOP'
json.dump(dict(diffs=D, sd=sd, sd_low95=sd_low, decision=dec), open(d / 'pilot/pilot.json', 'w'))
print('paired differences:', ', '.join(f'{x:+.6f}' for x in D), f'mean={st.mean(D):+.6f}')
print(f'sd={sd:.6f} sd_low95~{sd_low:.6f} pairs_for_80pct: point={n80(sd)} optimistic={n80(sd_low)}')
print(f"budget={P['budget_pairs']} decision={dec}")
PY
OMP_NUM_THREADS=4 .venv/bin/python code/research/power_sim.py --delta 0.05 --n 3 10 40 --configs 1 \
  --sigma $(.venv/bin/python -c "import json; print(round(json.load(open('work/chapters/ch52/pilot/pilot.json'))['sd'], 6))") \
  --out work/chapters/ch52/power_pilot > work/chapters/ch52/pilot/power_output.txt
```

**[run here]** Author's laptop output (x86, four threads). Seeds 0 and 1 reproduced Chapter 47's archived losses to six decimals; seed 2 is new. The power table (`power_output.txt`) gave power 0.2062 at ten pairs and 0.6147 at forty.

```text
paired differences: +0.057597, -0.207475, +0.005733 mean=-0.048048
sd=0.140482 sd_low95~0.073351 pairs_for_80pct: point=62 optimistic=17
budget=10 decision=STOP
```

**Metric:** final validation loss at 0.001 minus loss at 0.003 (nats/character; positive favours 0.003), and the pairs needed for 80% power at δ. **Error bar / variance source:** training seeds (initialization and batch order), via the SD of the paired differences; `sd_low95` is the optimistic end of an approximate 95% chi-square interval, because an SD from three pairs is itself very uncertain. **What would change your mind:** a GO outcome refutes the hypothesis, as would further seeds pulling the SD below about 0.056, where ten pairs suffice. **What this does not show:** which learning rate is better (three pairs cannot say, which is the finding), anything beyond 120 updates of this model and corpus, or that seed noise is Gaussian. A STOP is a result about the budget, not about learning rates.

Fill this table in your log (one row per pilot; add rows for more seeds, never overwrite):

| Pilot | Pairs | Differences | SD | SD low 95% | Pairs for 80% (point / optimistic) | Budget | Decision |
|---|---:|---|---:|---:|---|---:|---|

If your pairs disagree in sign, which §52.5 pilot-symptom row does that match?
## 52.6 Write the paper, then review it as an opponent

> **Mental model**
> ```text
> claim -> figure -> raw records -> method -> limitations
>    reviewer attacks link -> revision or new deciding experiment
> ```
> **Model:** A paper is an auditable argument connecting evidence to a bounded claim.
> **Replaces:** Writing is a final cosmetic layer after the experiments.
> **Do now:** Point from your strongest sentence to the exact observation supporting it.

**What actually happens, step by step.** Start with the central figure and its claim. Write the methods needed to interpret it, related work needed to assess its addition, and limitations needed to avoid misuse. Only then compress the argument into the abstract. [Chapter 50.4](50_producing_public_work.md#504-the-arxiv-note-or-workshop-paper-make-an-argument-not-a-costume) and its paper skeleton (not included in public edition) provide the public-work structure; a self-contained order is title, abstract, introduction, related work, method, results, limitations, conclusion and reproducibility appendix.

The introduction should establish a decision, not recite the history of machine learning. Methods should distinguish intended design from what actually ran. Results should contain all primary comparisons, including failures that affect interpretation. Discussion should explain competing mechanisms without upgrading plausible stories into demonstrated causes. The appendix should make recovery possible: configurations, identities, excluded runs and exact analysis commands.

Use the [mock-review form](../code/research/ch52_review_template.md), alongside Chapter 47's review template (not included in public edition) for claim, evidence and alternative-explanation review. The [filled self-review and response](../code/research/ch52_example_review.md) shows the correction applied here. First summarize your own result without promotional language. Then identify the strongest confounder, the weakest evidence link and the cheapest decisive correction. Writing the response is part of the exercise: agree and change the draft, disagree with evidence, or narrow the claim because the concern remains unresolved.

For the simulation, an unacceptable draft sentence is “Small-model research requires many seeds”: no trained model supplied its noise. The repair is “Under an assumed Gaussian paired-difference model, this useful effect was rarely detected with the smallest seed budget.” Your measured pilot can justify a stronger, scoped claim; more confident language cannot.

External feedback should target a specific uncertainty. Ask a peer to reproduce the aggregate table, a practitioner to challenge the operational comparison, or someone familiar with the nearest paper to assess whether you have missed an existing result. Include the artifact, the precise question, what you already checked and the cost of answering. Do not send an entire codebase with “thoughts?” and expect the recipient to invent your review plan.

**[from docs]** [GitHub's discussion guidance](https://docs.github.com/en/discussions/guides/best-practices-for-community-conversations-on-github) and [alphaXiv's comment guidelines](https://www.alphaxiv.org/commentguidelines) (personally written, non-AI-generated comments) describe where research discussion fits; a correctness bug belongs in a reproducible issue. Neither route guarantees a response.

Keep a feedback ledger using the [release checklist](../code/research/ch52_release_checklist.md). Separate taste preferences from validity concerns. “The title is too long” and “the comparison leaks test data” do not have the same priority. If feedback reveals a material error, fix the analysis before polishing the thread. If reviewers disagree, identify the empirical question behind the disagreement and what result would settle it.

## 52.7 After publishing, keep the research loop open

> **Mental model**
> ```text
> versioned result -> readers test/use/challenge -> response ledger
>                 -> correction / replication / talk / next question
> ```
> **Model:** Publication creates a shared object that can be corrected and extended.
> **Replaces:** Publishing ends the project, or attention determines whether it mattered.
> **Do now:** Write the policy for correcting a result without erasing its history.

**What actually happens, step by step.** Release an identifiable version, collect substantive responses, reproduce reported problems, and record changes. Distinguish an arithmetic correction from a new experiment: the latter changes the evidence base. Preserve enough history for readers to understand which claim their downloaded version supports. Avoid silently replacing a plot whose interpretation changed.

Track useful responses: a reproduction attempt, a downstream use, a missing baseline, a credible alternative explanation, or a request for a clearer method. Attention counts can help you find an audience, but they do not validate the inference. A carefully reproduced contradiction deserves more work than a large number of approving reactions. Put unresolved criticism beside the next experiment, not in a separate emotional category.

**[from docs]** [arXiv's submission overview](https://info.arxiv.org/help/submit/index.html) gives the current requirements; a versioned repo and technical note can be your first release. This chapter makes no venue or timing prediction.

If someone publishes overlapping work, compare the actual claims before declaring yourself scooped. Their models, controls, measurement uncertainty or released artifacts may differ materially. Cite the overlap promptly. You can contribute an independent replication, a boundary condition, an explanation of disagreement or a better reproducibility artifact. If your remaining addition is too small, publish a scoped note and move on. Earlier private work does not justify implying public priority you cannot document.

Choose the second project from the hardest unresolved question in the first. Prefer a question for which your existing infrastructure reduces cost without forcing you to defend the first conclusion. If the first study found seed noise dominates, the next might test variance reduction through genuinely paired data schedules. If a purported improvement disappeared after deduplication, the next might study which duplication patterns created it. The connection should be intellectual, not just reuse of a fashionable method name.

**Beyond one project.** Joining this project to two others under one thesis statement, with gates someone else checks, is [PhD research 4 §P4.2](00_phd_research_4_a_self_directed_phd.md#p42-the-thesis-statement-and-the-three-project-agenda).

## 52.8 A complete worked plan: how much evaluation changes a ranking

> **Mental model**
> ```text
> fixed recipes -> paired trained checkpoints -> document loss records
>      -> seed uncertainty + conditional evaluation sensitivity
>      -> resource recommendation within this measured regime
> ```
> **Model:** The finished project connects a question to a decision through preserved records.
> **Replaces:** A filled calendar and plausible plots constitute experimental evidence.
> **Do now:** Open the filled plan and identify the first observation that could stop it.

**What actually happens, step by step.** The [filled plan](../code/research/ch52_example_plan.md) chooses candidate L. Its pitch is: before spending more compute choosing between two small-model recipes, determine whether disagreement comes mainly from training randomness or from how much held-out text is evaluated. The proposed scientific output is a measured variance decomposition and decision boundary. Completed so far: the planning simulation and a related three-pair pilot (§52.5).

The primary comparison is a fixed baseline learning-rate schedule against a fixed lower-scale schedule in the same approximately 10M decoder. Those settings are deliberately provisional until the pilot checks learning behavior. Model architecture, tokenizer, optimizer family, training-token exposures and evaluation positions remain fixed. The goal is not a learning-rate benchmark; it is the reliability of the comparison produced by a bounded evaluator.

Use licensed or reader-owned documents split by source before tokenization. Preserve document IDs, content hashes, summed negative log probabilities and target counts. The corpus loss is total loss divided by total scored targets, not an unweighted mean of document means unless that is the deliberately chosen estimand. If short documents receive equal weight to long ones, you have changed the question. Record boundary masks so every target is accounted for once.

At the pilot, train complete pairs with controlled data order where possible. Check that evaluating a checkpoint in chunks yields the same total as evaluating the same scored positions through the reference path, within stated numerical tolerance. Check an identical-checkpoint difference. Estimate cost and plausible seed-difference variation. Use that range in the power simulation. Do not infer a population effect from the assumed values printed in §52.5.

**The 🧠 question, answered for one comparison.** The question was whether ten paired seeds can resolve a learning-rate difference a small project would care about. Your `pilot/decision.txt` from §52.5 answers it: on the author's laptop the paired SD was 0.140482 nats per character, so 80% power at 0.05 nats needs 62 pairs (17 at the optimistic bound) against a budget of ten. That rules out running this plan as written and reading a ten-pair null as "no difference". It does not condemn candidate L, whose noise lives in a different estimand; it shows the week-four decision must use a measured SD.

The provisional main design requests ten paired seeds **[expected]**: a resource allocation, not a declaration of adequate power. The week-four decision must choose among better precision, a larger meaningful-effect threshold justified by the decision (never by the result), or a narrower conditional-evaluation study.

The budget arithmetic is reproduced by `power_sim.py`. **[run here; arithmetic on assumed durations]**:

```text
example_10_pairs_x_2_arms_x_0.25h=5.00 Spark-hours (assumed run time)
example_project_ceiling=12.00 Spark-hours (planning allocation)
```

| Allocation | Proposed Spark-hours **(my estimate; unverified)** | Decision it buys |
|---|---:|---|
| Pilot and setup | 2 | Correctness, runtime and variance range |
| Main paired runs | 5 | Training-seed comparisons under assumed run duration |
| Analysis and ablation evaluation | 2 | Document sensitivity and competing explanations |
| Reproduction attempt | 1 | Recoverability of the result |
| Contingency | 2 | Diagnosed failures without hiding their cost |
| Ceiling | 12 | Stop or renegotiate scope before exceeding it |

The assumed per-run duration is not a benchmark of this model on the Spark. Measure the pilot, include initialization and evaluation, and recompute the table. Use resumable segments under the authoring rules if executing any permitted Spark pilot. The main project budget is a reader proposal; none of it was consumed here. Existing checkpoints can reduce training cost, but their provenance must match the question.

The [filled literature table](../code/research/ch52_example_litreview.md) contains ten local case-study records. It says which ones are direct measurement precedents, which supply experimental controls, and which are adjacent applications. It does not pretend the local library exhausts evaluation research. Week one is incomplete until a current search checks direct competitors and the required data permissions are resolved. “Pending” is a useful field when it prevents a false claim of readiness.

At analysis time, plot paired seed differences first. Then, within each fixed pair, sample held-out documents and recompute the aggregate loss difference. Measure how often its sign disagrees with the full held-out reference. That reference is itself a finite sample; calling it “ground truth” would overstate the analysis. Separate conditional ranking stability from evidence about the population of future documents.

The [expected figure sketches](../code/research/ch52_figure_sketches.md) specify axes and questions without invented curves: paired seed effects, ranking sensitivity versus evaluated documents, and uncertainty reduction against resource use. If the study stops early, the feasibility boundary replaces the effect figure.

A likely mock-review concern is that correlated windows made the evaluation look more certain than it was. The response should show the document/source-level resampling change and quantify its effect, or narrow the conclusion if that analysis is unavailable. Another concern is that a larger evaluation set was selected after seeing favorable rankings. Resolve it by preserving a fixed held-out protocol and reporting the exploration separately. Your response must name a change, not just thank the reviewer.

The release would contain the plan, dataset manifest, configuration matrix, raw loss/count records, analysis code, figure commands, limitations and a smoke test. A thread would state the measured decision boundary, show its central figure, link the reproducible artifact, and state which uncertainty remains. Until real model observations exist, its honest title concerns a **power-planning simulation**, not the reliability of any trained Transformer.

The CPU checks exercise null calibration, analytic power, correction behavior, template rendering and the recorded command output. **[run here]**:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest -q code/research/test_research_52.py
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

```text
...........                                                              [100%]
11 passed in 0.14s
```

### 🛠 Build: the artefact

Keep in `work/chapters/ch52/`: `prereg.json`, the `pilot/` directory, your filled [plan](../code/research/project_plan_template.md) as `plan.md` with its week-four row citing the pilot decision, a `README.md` line separating what you measured (the pilot) from what you assumed (δ, budget, Gaussian noise), and `log.md` and `abstract.md`. Compare with the author's records in `runs/52/` (local/historical artifact omitted); compare, do not copy. Check your work:

```bash
d=work/chapters/ch52  # the done-when check; pilot.json is absent until you run the 🔬 block
test -f $d/pilot/pilot.json && test $d/prereg.json -ot $d/pilot/lr0.001-s0/config.json \
  && ! grep -q 'PUT THE DATE' $d/prereg.json \
  && grep -qf <(.venv/bin/python -c "import json; print(json.load(open('$d/pilot/pilot.json'))['decision'])") $d/plan.md \
  && grep -Eq '^Prediction:[[:blank:]]*[^_[:space:]]' $d/log.md \
  && grep -Eiq '^Prediction score:.*\b(hit|near|miss)\b' $d/log.md \
  && [ "$(wc -w < $d/abstract.md)" -ge 120 ] && [ "$(wc -w < $d/abstract.md)" -le 180 ] \
  && ! grep -q 'We ran a three-pair pilot of a learning-rate comparison' $d/abstract.md \
  && echo 'Chapter 52 done-when: PASS' || echo 'Chapter 52 done-when: FAIL'
```

**Done when:** that command prints `Chapter 52 done-when: PASS`. On a fresh clone it fails at once (no `pilot.json` until you run the 🔬 block), and it keeps failing until the pre-registration predates the runs, the plan cites the decision, the log holds your prediction and its score, and the abstract is your own.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* pilot: **claim** — at three pairs this comparison needs about N pairs for 80% power at 0.05 nats, so ten pairs earn GO / NARROW / STOP; **why** — power grows with the square root of the pairs and shrinks with the paired SD; **evidence** — your differences, SD, optimistic bound and both pair counts; **caveat** — an SD from three pairs is very uncertain, the model is Gaussian, and the scope is this model, corpus and update count. Whiteboard task: draw separate training-seed and evaluation-document branches, then derive from memory $n \approx ((z_{1-\alpha/2}+z_{0.8})\sigma/\delta)^2$ and plug in your σ.

Write your own 150-word abstract in `work/chapters/ch52/abstract.md`; the author's is a model of structure, not text to copy. A 150-word abstract about the measured result:

> We ran a three-pair pilot of a learning-rate comparison to decide whether a ten-pair study could resolve it. Each pair trained the Chapter 47 lab GPT for 120 CPU updates at peak learning rates 0.001 and 0.003 with a shared seed. The paired differences in final validation loss were +0.057597, −0.207475 and +0.005733 nats per character; two favoured the higher rate, while the mean favoured the lower. Their standard deviation, 0.140482, implies 62 pairs for 80% power to detect a 0.05-nat improvement, and 17 even at the optimistic end of an approximate 95% interval. Under a decision rule written before training, the ten-pair budget therefore earns STOP. This is a statement about the budget, not about learning rates: three pairs cannot say which of the two rates is better. The SD estimate is imprecise, and the power model assumes Gaussian, independent pair differences at this model size and update count.

**The senior-researcher follow-up** — the question an advisor asks next: “Your SD came from three numbers. Why believe 62 more than 17, and what do you do on Monday?” *A good answer says the decision only needed to know whether ten pairs could suffice, and even the optimistic bound says no. It names the cheapest information that would move the decision (more pilot pairs, or a lower-noise estimand such as more updates), and refuses to raise δ unless the practical decision, not the pilot, justifies it.*

### 📓 Act: the researcher's log

Write `work/chapters/ch52/log.md` with the [chapter log form](../code/research/ch52_research_log_template.md) (date, question, prediction, setup with the code hashes in `pilot/lr*/config.json`, result linking `pilot/decision.txt`, surprise, decision, next). **Score the prediction** on a `Prediction score:` line: **hit** if your SD was within a factor of 1.5 of the measured SD *and* your GO/NARROW/STOP call matched; **near** if only the call matched; **miss** otherwise. Score the pair count separately; never rewrite the prediction afterwards.

Open questions: is seed-to-seed spread in small Transformer training Gaussian or heavy-tailed ([gradient noise case study](../paper/explainers/mccandlish_gradient_noise_scale_1812.06162.md), [Bouthillier et al.](../paper/explainers/bouthillier_benchmark_variance_2103.03098.md), [Chapter 64](64_ai_research_as_science.md))? Which estimand cuts noise most cheaply: more updates, several checkpoints, or document-level evaluation ([Chapter 58](58_building_evals_from_scratch.md))? What should your next public artefact show ([Chapter 53](53_path_to_a_research_lab.md))?

**Submit for critique.** Render the prompt and paste it into Claude or Codex with [the rubric](../code/research/rubric.md); record the critique and your three-line response (agree / disagree with evidence / next step) in the log:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch52/log.md ABSTRACT=work/chapters/ch52/abstract.md \
  RESULTS=work/chapters/ch52/pilot/decision.txt RAW=work/chapters/ch52/pilot/pilot.json \
  > work/chapters/ch52/critique_prompt.txt
```

## ✅ Check yourself

1. What makes a small negative result useful? *(A working baseline, enough sensitivity to constrain a meaningful effect, and a clearly bounded regime.)*
2. Why does an omission from your nearest paper not establish novelty? *(Later or differently named work may already answer the question; search forward and test the gap claim.)*
3. What must the week-four checkpoint decide? *(Whether valid, useful evidence fits the remaining budget; continue, narrow with a dated new hypothesis, or stop.)*
4. What is the independent unit when comparing training recipes? *(Usually independently trained runs or paired runs, not batches, checkpoints from one trajectory, or repeated evaluation samples.)*
5. What does Bonferroni change? *(The rejection threshold for each comparison, to bound the chance of any false rejection across the declared family.)*
6. Why is a full held-out score not ground truth? *(It is still a finite sample from a target population, even when it is the reference for subset comparisons.)*
7. When is a cleaner explanation original research? *(When it establishes or tests something new, resolves a consequential ambiguity, or contributes a demonstrable insight beyond restatement.)*
8. How should you respond to overlapping new work? *(Cite it, compare actual claims and evidence, then replicate, narrow, extend or stop without overstating priority.)*

## Sources

Checked on 2026-12-08. Open the page before you cite it; a page can change after this date.

**Primary sources**

1. Bouthillier et al., "Accounting for Variance in Machine Learning Benchmarks" (2021). <https://arxiv.org/abs/2103.03098>. Used in 🧠 Think and 📓 Act: data sampling, initialization and hyperparameter choice change benchmark results.
2. Dodge, Gururangan, Card, Schwartz and Smith, "Show Your Work: Improved Reporting of Experimental Results" (2019). <https://arxiv.org/abs/1909.03004>. Used in 🧠 Think: report expected validation performance as a function of computation budget.
3. arXiv, "To find a paper" (help page). <https://info.arxiv.org/help/find/index.html>. Used in §52.4: search by title, author or abstract words, or enter a known identifier.
4. Semantic Scholar, "How are documents ranked?" (FAQ). <https://webflow.semanticscholar.org/faq/ranking-function>. Used in §52.4: sort by relevance, citation count, most influential papers and recency.
5. Google Scholar, "Search tips" (help page). <https://scholar.google.com/intl/en/scholar/help.html>. Used in §52.4: "Cited by", "Related articles", "Since Year", email alerts and BibTeX export.
6. alphaXiv, comment guidelines. <https://www.alphaxiv.org/commentguidelines>. Used in §52.4 and §52.6: comments are written by you personally and are not generated by AI tools.
7. GitHub Docs, "Best practices for community conversations on GitHub". <https://docs.github.com/en/discussions/guides/best-practices-for-community-conversations-on-github>. Used in §52.6: Discussions hold big-picture ideas; issues hold bug reports and planned improvements.
8. arXiv, "Submission overview" (help page). <https://info.arxiv.org/help/submit/index.html>. Used in §52.7: registration, licence, endorsement and accepted formats.
9. Post, "A Call for Clarity in Reporting BLEU Scores" (2018). <https://arxiv.org/abs/1804.08771>. Used in §52.2 candidate L and §52.4.
10. The papers behind the twelve candidates in §52.2 are cited through their explainers in `paper/explainers/`; each explainer names the arXiv version it follows. The candidate designs, budgets and gaps are the author's proposals, not results from those papers.

The power formulas in §52.5 are standard normal-theory results. This lesson checks them by simulation (`power_sim.py`, column `analytic` beside column `power`) instead of by citation.

**Secondary sources to expand with**

- Cohen, *Statistical Power Analysis for the Behavioral Sciences* (2nd ed., 1988): power, effect size and sample size.
- Wasserman, *All of Statistics* (2004), chapters 10–11: tests, p-values and multiple testing (Bonferroni).
- Lakens, *Improving Your Statistical Inferences* (free online course text): equivalence tests and sample-size justification.
- Booth, Colomb and Williams, *The Craft of Research*: from a topic to a question to a claim.
- Chapter 42 and Chapter 63 of this book: bootstrap intervals, resampling units and sample-size reasoning.

**Unverified claims**

- Global novelty of every candidate in §52.2 (stated in the section).
- Every Spark-hour budget, Brev ceiling and week assignment: design estimates, not measurements (stated in the header).

Previous: [Chapter 51: Contributing to open-source ML: PyTorch, vLLM, Hugging Face, llama.cpp, Triton ←](51_contributing_to_open_source.md)

Next: [Chapter 53: The path to a top research lab: roles, signals, preparation →](53_path_to_a_research_lab.md)
