# Chapter 61: Eval and test infrastructure — CI, gates, flakiness, data tests, monitoring, cost

> **Level:** 301–401. Assumes Chapter 42 §§42.1–42.9, Chapter 47 §47.4, and the test-building work in Chapters 58–60.
> **Goal:** Turn an evaluation into an auditable decision pipeline: validate its inputs, quantify uncertainty, enforce budgets, preserve failed attempts, and trace a result to code, data, and model versions.
> **Code:** `code/evals/data_checks.py`, `code/evals/infra61/`, and `code/evals/test_ch61.py`. Author evidence: `runs/61/`; author portfolio: `runs/research/reference/ch61/` (local/historical artifact omitted); yours: `work/chapters/ch61/`. · notebook: [notebooks/nb61_eval_and_test_infrastructure.ipynb](../notebooks/nb61_eval_and_test_infrastructure.ipynb)

For CPU and opt-in GPU test commands, follow the [test contract](../code/README.md).
> **Time:** Work through one section per session; the machine timings below are measurements, not estimates of reading time.

A test suite becomes research infrastructure when another person can determine what ran, what failed, what was omitted, and what conclusion the evidence supports. A green badge alone cannot answer those questions. It might mean a strong candidate cleared a demanding evaluation. It might mean an empty dataset accidentally passed. It might mean somebody retried a stochastic failure until it disappeared.

Chapter 42 explained evaluation quantities and their limitations. Here we put those quantities into a pipeline with explicit state transitions. We will build a gate, reject incompatible comparisons, measure a generation test repeatedly, execute a notebook in a fresh kernel, audit text data, query a result store, and send a canary through the actual local model server. These are small experiments with inspectable records. They are also building blocks for the repository suite in Chapter 62.

**Evidence convention.** Every execution in this chapter is **[run here: x86 CPU, not run on the Spark]**, using the project Python and `OMP_NUM_THREADS=4`. No GPU was used. The label **[run on the Spark]** belongs only to an actual Spark execution; none is claimed here. **[from docs]** identifies fetched primary documentation. **[expected; unverified]** identifies a deployment or integration that was not executed. Constructed fixtures are real executed arithmetic, explicitly distinguished from model measurements.

Scope: the experiments use GPT-2 and Qwen3-0.6B from the local Hugging Face cache, on CPU. The paired gate is demonstrated on constructed fixtures in §61.2 and applied to Chapter 58's real per-item Qwen records in the 🔬 block. CI files are runnable templates under `code/evals/infra61/templates/`; Chapter 62 builds the repository's active suite. Your runs go to `work/chapters/ch61/` by default (every script refuses every output path under `runs/`; `--out` accepts another directory under `work/`). Create it once with `mkdir -p work/chapters/ch61`.

### 🧠 Think: the question behind this chapter

Does a release gate tell you which model is better, or was its verdict largely fixed by its design before any model ran? This is a live question. [Bouthillier et al. (2021)](../paper/explainers/bouthillier_benchmark_variance_2103.03098.md) showed that a benchmark comparison inherits variance from data splits, data order, augmentation and hyperparameter search, not only from seeds, so a claimed improvement needs a decision rule that accounts for that variability; and [Lakens (2022)](../paper/explainers/lakens_sample_size_2022.md) argues that every study must justify its sample size by what it can detect. An automated gate inherits both problems and adds one of its own: nobody reads it closely. It prints PASS or FAIL in a CI log, and people act on that one bit. Chapter 47 §47.4 asked you to design a comparison before seeing outcomes. This chapter asks whether that discipline survives being automated, and how you would know.

You will answer it on real records. Chapter 58 saved per-item results for Qwen3-0.6B and Qwen2.5-0.5B-Instruct on three tasks: 200 arithmetic items, 60 instruction-following items and 40 paper-question items. In the 🔬 block you will put Qwen3 (the candidate) against Qwen2.5 (the baseline) through this chapter's frozen gate on each task. The policy is fixed in §61.2: absolute-accuracy floor 0.7, regression margin 0.1, total α 0.05. You will also run the gate on Qwen2.5 against *itself*.

Prediction: ____ (write it in your log before continuing). On one `Prediction:` line write: (a) for each of the three tasks, PASS or FAIL, and if FAIL, which condition fails (the floor, the margin, or both); (b) what the gate says when Qwen2.5 is compared with itself; (c) a number: how many paired items the gate would need before an exact copy of the baseline could pass the margin condition. Guess (c) now; §61.2 gives you the formula to check it later. The 📓 block scores all three parts.

## 61.1 The mental model: a pipeline with budgets

> **Mental model**
>
> `edit → pre-commit → PR CI → nightly → release → production → revised eval`
>
> **One sentence:** Each stage purchases a different kind of evidence under a declared resource budget.
>
> **Replace:** “We have a tests folder, so the project is tested.”
>
> **Do now:** Write the claim that each stage is allowed to make; include what it cannot establish.

A pipeline is a sequence of transformations with contracts between them. A contract states what the input must contain, what the operation promises, and how failure is represented. Continuous integration, or CI, runs some of these transformations automatically when code changes. It does not make the transformations correct. A workflow can reliably execute an invalid evaluation.

Think of the pipeline as a series of increasingly expensive questions. Can this file be parsed? Does attention preserve its shape contract? Does the scorer reject malformed answers? Does the candidate behave acceptably on held-out examples? Does the deployed service preserve that behavior under its actual prompt template and timeout policy? These questions overlap, but none replaces all the others.

The table describes our intended routing. Its budgets are categories rather than invented performance claims. Actual local timings are retained in the run transcripts. A team should set numerical limits after observing its own workload and deciding how much delay it can tolerate.

| Stage | Evidence it should buy | Typical inputs | What stops progression |
|---|---|---|---|
| Pre-commit | Cheap feedback about edited code | Changed Python and shell files | Syntax, formatting, obvious static errors |
| Pull request | Reproducible software contracts | Small CPU fixtures; representative notebook | Any required assertion fails |
| Nightly | Broader compatibility and model plumbing | Pinned tiny model, expanded fixtures | Broken execution or missing artifacts |
| Release | Evidence about the intended product change | Frozen paired suite and candidate | Confidence bounds or hard budgets fail |
| Production | Detection of changed serving behavior | Canaries and appropriately sampled traffic | Alert policy triggers investigation |

A **budget** is a limit on a resource, such as elapsed time, generated tokens, GPU occupancy, or paid requests. A **gate** is a rule that decides whether progression is allowed. A **result artifact** is the stored evidence from which somebody else can reconstruct that decision. These definitions matter because people often call a score a gate even when no decision rule was specified.

The first implementation choice is separation of roles. The evaluation runner produces per-item observations. The scorer converts outputs into measurements. The gate interprets those measurements under a policy. The artifact writer preserves observations and policy together. Changing the gate threshold should not require rerunning generation. Changing the scorer may require rescoring retained outputs. Changing the prompt requires new generations and changes the meaning of comparison.

There is a second separation: a software contract and an empirical quality claim have different uncertainty. If an empty dataset is invalid, it is invalid on every run. If a stochastic model answers correctly on a sampled item, that is one observation of behavior. We can test the scorer deterministically while evaluating the model statistically. Confusing these levels creates both brittle tests and overconfident releases.

A useful failure taxonomy is `PASS`, `FAIL`, and `ERROR`. `FAIL` means the evaluation ran and did not establish the required condition. `ERROR` means the evidence could not be interpreted: mismatched IDs, missing metadata, corrupt JSON, or incompatible protocols. Both block progression. Their remedies differ. A quality failure may require a model change; an error may require fixing the experiment before saying anything about the model.

The current environment is recorded rather than inferred from a filename. Run the evidence viewer after generating the environment artifact. This is a replay of stored measurements; it does not probe a different machine.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/infra61/show.py environment
```

**[run here: x86 CPU]**, `runs/61/show-environment.log`:

```text
x86_64 OMP_NUM_THREADS=4
torch 2.14.1+cpu
transformers 5.18.0
numpy 2.5.3
pandas 3.0.6
duckdb 1.5.6
pytest 9.1.1
nbclient 0.11.0
nbformat 5.11.1
ruff 0.15.6
```

This inventory constrains the claim. CPU success does not establish CUDA kernel correctness. An installed package version does not establish a reproducible clean installation. A cached model name does not establish which revision was used. Later sections add the missing provenance, while keeping these distinctions visible.

The pipeline also needs ownership. A failing release gate without an owner becomes an ignored warning. Assign an owner to the suite, the scoring rule, the infrastructure, and the exception process. An exception should record who accepted which risk and why. It should not silently modify the historical result from failure to success.

Finally, choose what a green badge means before creating it. Our bounded local CI tier means that selected core tests, infrastructure tests, a representative notebook, and a tiny model smoke completed. It does not mean every tutorial environment, external benchmark, GPU kernel, or deployment was exercised. The broader repository suite remains a distinct target. Naming that boundary is part of honest infrastructure design.

## 61.2 Evals as gates: confidence bounds, pairing, and budgets

> **Mental model**
>
> `same items + same protocol → paired observations → uncertainty bounds → policy → decision`
>
> **One sentence:** A release gate asks whether the evidence clears a predeclared boundary, not whether a rounded average looks attractive.
>
> **Replace:** “The new score is larger, therefore ship it.”
>
> **Do now:** Freeze the suite, acceptable regression margin, absolute floor, and resource limits before collecting candidate outputs.

Chapter 42 §42.1 introduces accuracy and bootstrap intervals. Here the central question is a decision: how much regression can we rule out? Suppose the score is binary, with correct responses encoded as one and every incorrect or failed item encoded as zero. Write the candidate score on item $i$ as $c_i$, the baseline score as $b_i$, and the paired difference as $d_i=c_i-b_i$.

The unit of pairing is the item, not the row position. If the runner changes completion order, pairing by row number compares different questions. The gate therefore joins by item ID and checks the hash of item content. An ID reused for an edited question is still a changed item. The scorer and protocol must also match. Without these checks, a nominal model comparison can accidentally become a comparison of prompts, parsers, or datasets.

Let the allowed regression be $m$. A noninferiority gate passes when a lower confidence bound on the population mean difference is at least $-m$. An absolute-quality gate passes when a lower confidence bound on candidate accuracy is at least a floor $a$. Both conditions are necessary in our policy. Otherwise a candidate can preserve the performance of a baseline that was already unacceptable.

“Noninferior within a margin” is narrower than “better.” A candidate may pass while its difference interval still includes negative values. The product owner accepts a limited potential regression because other benefits may matter. The researcher must preserve that wording. Do not translate a passing noninferiority gate into a claim of statistically established improvement.

We use a deliberately conservative bound that is easy to inspect. For independent observations in an interval of width $w$, Hoeffding's inequality gives a two-sided radius

$$
r_n=w\sqrt{\frac{\log(2/\alpha)}{2n}}.
$$

The interval is the sample mean plus or minus this radius, intersected with the possible parameter range. Candidate correctness lies in $[0,1]$, so its width is one. Paired differences lie in $[-1,1]$, so their width is two. The method does not estimate variance from the sample. Consequently it remains wide even when the observed scores look unusually consistent.

Why not use the Chapter 42 percentile bootstrap everywhere? It is useful for exploration and many sufficiently rich samples. But a naive bootstrap of an all-correct tiny sample repeatedly resamples the same value and can produce a zero-width interval. That is a poor default release guarantee. A conservative bounded-data method makes this teaching gate harder to fool at the boundary. In a production system, a justified paired method with better power may be appropriate; its assumptions and error allocation still belong in the result card.

We need simultaneous coverage for an absolute interval and a paired interval. The policy sets a total error allowance of 0.05 and allocates half to each interval. The union bound then limits the chance that either interval misses its target to the total allowance, under the sampling assumptions. This is not permission to add unlimited slices while leaving the same allocation unchanged. More claims require an explicit family of tests or a different simultaneous procedure.

Here is the executed policy, stored as JSON in `runs/61/evidence/gate_config.json`. These numbers are illustrative design choices, not an externally endorsed standard.

| Policy field | Value | Meaning |
|---|---:|---|
| `alpha` | 0.05 | Total error allocation for the two intervals |
| `floor` | 0.7 | Required lower bound on absolute accuracy |
| `margin` | 0.1 | Largest permitted decrease in mean binary score |
| `max_seconds` | 60 | Maximum declared candidate runtime |
| `max_tokens` | 10000 | Maximum declared candidate token use |

The worked data are explicitly **constructed binary fixtures**, not Qwen results. The baseline succeeds on 800 of 1000 rows. The candidate changes 50 baseline failures to successes, for 850 successes. All other outcomes agree. The mean difference is therefore 0.05. `experiments.py arithmetic` creates the rows, hashes, policy, and computed results. The transcript and complete arrays are retained under `runs/61/`. `show.py` is a read-only viewer: by default it prints the author's evidence in `runs/61/evidence/`; after you run an experiment, `--dir work/chapters/ch61/evidence` prints yours.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/infra61/show.py arithmetic
```

**[run here: x86 CPU]**, `runs/61/show-arithmetic.log`:

```text
fixture accuracy / CI: [0.85, 0.8031917387917801, 0.8968082612082199]
paired delta / CI: [0.05, -0.04361652241643972, 0.14361652241643974]
gate: PASS
PSI: 1.3967683975984788 KS: 0.5
sequential: {'n': 176, 'mean': 1.0, 'low': 0.8003162074840836, 'high': 1, 'alpha_n': 1.6050333846944017e-06, 'decision': 'PASS'}
assumed API dollars: 0.35
retry all-fail: 0.008000000000000002
stratified: 0.8200000000000001 unweighted: 0.7
```

We will interpret the drift, sequential, and cost lines in later sections. For now, inspect the gate. Its lower accuracy bound exceeds the floor. Its lower paired bound exceeds the negative margin. Its constructed budget fields meet the limits. It passes. Yet the paired interval extends below zero, so these bounds do not establish improvement. This is precisely why a decision and a scientific claim should be recorded separately.

The CLI implements `--ci --baseline <json>` in `code/evals/infra61/gate.py`. Its positional input is the candidate record; `--config` provides the frozen policy; `--output` preserves the decision. It returns process status zero for pass, one for fail, and two for error. The executable tests invoke all three paths. This lets a shell or workflow treat both failure modes as blocking without losing their diagnostic distinction.

The record format contains `suite_hash`, `scorer_hash`, `protocol_hash`, `model`, `elapsed_s`, `tokens`, and `rows`. Each row contains `id`, `item_hash`, and binary `score`. The suite hash identifies the frozen selection. The protocol hash identifies generation and prompt settings that must be comparable. The scorer hash identifies interpretation of outputs. The model field differs between candidate and baseline; model identity is what we intentionally change.

Chapter 58 saved per-item records for both Qwen models: `runs/58/qwen25/<task>/report.json` and `runs/58/qwen3/<task>/report.json`, each row with an ID, an item hash and a binary score. [`code/evals/export_ch58.py`](../code/evals/export_ch58.py) is the adapter into this contract. It reads those files without modifying them and writes one gate record per model to `work/chapters/ch61/ch58/`. The suite hash is the task file's SHA-256; the scorer hash covers `scorers.py`, the scorer name and the task version; the protocol hash covers the generation parameters, batch size and task file. It refuses aggregate-only files, because a mean and standard error do not reconstruct which items changed outcomes, and it keeps errors in the denominator as score 0. One judgement is recorded rather than hidden. The two reference runs used different harness revisions. We diffed the archived sources in `runs/58/source_versions/`, and they differ only in how a cached model snapshot is located. So the harness hash goes into `provenance`, not into the protocol hash. A difference that could change a token, such as prompt, decoding or batching, changes the protocol hash, and the gate refuses the pair. The 🔬 block at the end of the chapter runs this gate on all three Chapter 58 tasks. The Qwen3 canary in §61.6 is a separate service check, not a paired benchmark comparison.

**Where this meets the chapter's question.** The 🧠 asked whether a gate's verdict was fixed by its design before any model ran. The formula above already contains the answer, and it is worth reading it as a measurement instrument rather than a rule. Nothing in the paired radius depends on the models: with the policy's α split in two, the paired interval's half-width is $2\sqrt{\ln(80)/(2n)}$ for every comparison of $n$ items. A candidate identical to the baseline has a paired mean of exactly zero, so its lower bound is minus that half-width, and it clears the margin only when the half-width is at most $m=0.1$. Solve for $n$ and you have part (c) of your prediction. The instrument that tests the solution empirically is an **A/A comparison**: run the gate with the baseline as its own candidate. A decision rule that fails an A/A comparison cannot pass a candidate of equal quality, whatever the candidate is. The 🔬 block runs it. What the formula cannot tell you is how the two real models differ; for that you need the paired records.

There are limits even with perfect bookkeeping. The interval assumes independent sampling units. A thousand paraphrases of one source question are not a thousand independent observations. If examples share a document, user, or generated template, the resampling or bound must respect that grouping. If the suite is a fixed exhaustive set, its measured mean is exact for that set; the uncertainty concerns generalization to a population, which requires a defensible sampling story.

The gate's resource check is retrospective: it checks declared consumption after generation. It does not stop an uncontrolled process. A runner must separately cap output tokens, set request deadlines, and enforce a process timeout. Record measured consumption, not the configured allowance, and retain partial attempts when the runner is killed. A timeout that erases its partial log turns a budget failure into missing evidence.

## 61.3 Flakiness: measure the failure process

> **Mental model**
>
> `unchanged system + repeated attempts → sequence of outcomes → failure-rate estimate`
>
> **One sentence:** A flaky test is an observation process to diagnose, not a red badge to hide with retries.
>
> **Replace:** “It passed after rerunning, so nothing was wrong.”
>
> **Do now:** Preserve the first attempt and classify whether variation comes from sampling, infrastructure, or the test predicate.

A test is flaky when it can both pass and fail without a relevant intentional change to the system under test. This definition includes more than model sampling. A network deadline can race with a slow response. Concurrent requests can contend for memory. A kernel may choose an implementation whose rounding changes a near-tie. A test can depend on process order or a global random generator advanced by an earlier test.

Distinguish a flaky result from a consistently bad test. A predicate can fail almost always because it encodes the wrong expectation. Retrying such a predicate until it passes is especially misleading: it transforms rare lucky outputs into evidence of reliability. Our generation experiment deliberately makes this danger visible.

Before reading the result, write two more predictions in your log (they are not scored by the Done-when check, but they are the point of this section): the fraction of 50 sampled attempts that will fail the predicate below, and whether greedy decoding will fix it. These are separate predictions: consistency and correctness need not move together.

The checkpoint, prompt, token limit, sampling temperature, and exact-match rule stay fixed. The seed varies across the prescribed attempts. GPT-2 is used as a continuation model, with a single generated token. The target is the literal token text “Paris” after stripping surrounding whitespace. This is not a broad factual-knowledge benchmark. It tests one exact continuation requirement under one decoding distribution.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/infra61/show.py flakes
```

**[run here: x86 CPU]**, `runs/61/show-flakes.log`; underlying generations and timing are in `runs/61/evidence/flakes.json`:

```text
model: gpt2
revision: 607a30d783dfa663caf39e06633721c8d4cfcd7e
n: 50
failures: 48
failure_rate: 0.96
wilson_95: [0.8653990931249297, 0.9889611156723802]
sampled_seconds: 1.4837628310015134
greedy_seconds: 1.415480594998371
greedy_unique: [' the']
greedy_failures: 50
```

The sampled predicate failed on 48 attempts and passed on the remaining attempts. Thus it does exhibit pass/fail variation, but describing it as “an occasional flake” would conceal the main result: the literal requirement is poorly met. Greedy generation is perfectly consistent in this run and consistently fails the same predicate. Determinism did not repair the expectation.

The failure-rate estimate is $\hat p=k/n$. For this experiment, $k=48$ and $n=50$, producing the recorded fraction. An error bar describes uncertainty about the underlying attempt distribution; it does not describe uncertainty about the already counted failures. We use the Wilson interval rather than the symmetric normal approximation because binomial rates near a boundary make the latter unreliable.

With normal quantile $z$, Wilson's center and half-width are

$$
\text{center}=\frac{\hat p+z^2/(2n)}{1+z^2/n},\qquad
\text{half}=\frac{z\sqrt{\hat p(1-\hat p)/n+z^2/(4n^2)}}{1+z^2/n}.
$$

The function `wilson()` reproduces the reported endpoints. Its other worked boundary case is zero failures in 50 attempts, whose upper bound is about 0.07135 in `arithmetic.json`. Even a clean repeated run would not establish that the failure probability is zero. At a boundary, “nothing happened” is still a finite amount of evidence.

Seeds are reproducibility inputs, not magical independent universes. Here they index repeated pseudo-random draws from a fixed implementation. The interval is a working description of sampling variability conditional on this prompt, model, and configuration. It does not include checkpoint training variation, different prompts, machine differences, or a changed sampler implementation. Report the conditional scope explicitly.

The elapsed times compare complete loops of sampled and greedy generation after loading the model. They are not estimates of server latency, and they do not isolate the cost of deterministic kernels. Both loops ran on the same CPU process and workload. There was no repeated timing study or randomization of loop order, so the timing difference should not be advertised as a general speed advantage.

**[from docs]** PyTorch distinguishes seeding from deterministic algorithm selection and cautions that reproducibility can differ across platforms and releases. Deterministic algorithms can also change performance. Our CPU greedy experiment tests decoding consistency, not every backend guarantee. See the [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html). If you later enable deterministic algorithms, measure that setting separately and record any unsupported operation failures.

A useful diagnosis table separates what should be fixed from what should be measured:

| Variation source | Observable clue | Appropriate response |
|---|---|---|
| Intended sampling | Same prompt produces varied valid outputs | Evaluate a distribution; avoid brittle exact strings |
| Seed management | Results depend on unrelated test order | Use explicit generators or isolate the process |
| Timeout | Missing response near a deadline | Preserve timeout status and inspect latency |
| Remote dependency | Failure correlates with service availability | Separate service health from model quality |
| Numerical backend | Near-tied choices change across environments | Record backend and test justified tolerances |
| Wrong expectation | Almost every attempt fails | Reconsider the requirement, not just the seed |

A **quarantine** is a visible, temporary removal from a blocking tier while diagnosis proceeds. It needs an owner, a reason, an expiry condition, and a separate reporting path. Otherwise it becomes deletion by another name. The quarantined test should still run somewhere, with its first-attempt outcome retained. Passing the remaining suite must not be described as evidence about the quarantined requirement.

Retries can be honest when the estimand includes them. If the product itself retries a request, evaluate that policy, including its added latency and tokens. If the test runner retries only to suppress red badges, report both first-attempt and final outcomes. The arithmetic fixture assumes independent failure probability 0.2 and three attempts; all attempts fail with probability $0.2^3$, printed as `0.008000000000000002`. That dramatic reduction says nothing about an improvement in the underlying single-attempt model.

Independence is essential to that arithmetic. Repeated requests during an outage can all fail together. A malformed prompt remains malformed across retries. A rate limit may become worse when retried immediately. Thus an operational retry policy also needs bounded backoff and a total budget. There is no universal rule that retrying a fixed number of times is safe or statistically neutral.

Framed as a research result: the question was whether this test's failures are flakes (rare, random) or a wrong expectation (systematic). The measurement is the attempt sequence above: 48 of 50 sampled attempts fail, with a Wilson interval of [0.865, 0.989] for the failure rate, and greedy decoding fails all 50 in the same way. That rules out "an occasional flake that a retry would absorb", because even the interval's lower end means most attempts fail; and it rules out "nondeterminism is the cause", because removing nondeterminism kept the failure. It does not show that GPT-2 lacks the fact: the predicate demands one exact next token, and a model that would say "the city of Paris" fails it.

The actionable conclusion from our experiment is modest: do not make this exact GPT-2 next-token expectation a required model-quality test. Keep it as an instructional stochastic experiment. Test the sampling and scoring software separately with controlled fixtures. If factual response quality matters, construct a held-out item distribution and a scoring rule that matches the intended output format.

## 61.4 CI for this repository: make the contract executable

> **Mental model**
>
> `local target = CI target → logs + artifacts → reviewable outcome`
>
> **One sentence:** CI should automate a command you already understand locally, then preserve enough evidence to explain its failure.
>
> **Replace:** “A workflow file is proof that the tests ran.”
>
> **Do now:** Run the supplied Makefile locally and read the entire transcript, including skips and warnings.

Chapter 50 §50.6b introduces engineering practice for research code. The concrete addition here is a bounded CPU tier with named entry points. It runs infrastructure contracts, existing transformer tests, existing Chapter 42 eval tests, a small notebook, and an initialized tiny model. The broad suite in `code/README.md` remains available through a separate target because it includes environment-sensitive course drills and other chapters' integration contracts.

| Target | Local action | Claim it supports |
|---|---|---|
| `test-fast` | Chapter 61 tests | Gate and data contracts behave on positive and negative controls |
| `test` | Fast tests, notebook, tiny model, core tests | The selected CPU CI tier completed |
| `test-repo` | All tests below `code/` | Broader repository snapshot, including environment dependencies |
| `eval-smoke` | Tiny GPT forward pass | Model plumbing produces finite logits of the intended shape |
| `lint` | Ruff checks and formatting; ShellCheck | Selected static checks and formatting contracts pass |
| `goldens` | Compare fixed drift expectations | Reviewed expected values still match; no automatic updates |

The Makefile exports a CPU-only environment and the prescribed thread limit. The `PYTHON` variable defaults to `.venv/bin/python`. Its output directory, `OUT`, defaults to your `work/chapters/ch61/local`; override it so a nightly artifact does not overwrite a local run. The author's copy is in `runs/61/local`; the smoke script refuses an `OUT` under `runs/`, so you cannot overwrite it. The tiny model uses a fixed initialization seed and requires no downloaded weights. It is intentionally a plumbing smoke: its finite logits are not a quality measurement.

The source lives in the allowed scope at `code/evals/infra61/templates/Makefile`. Invoke it explicitly with `-f`: the root `Makefile` is Chapter 62's suite and the repository gates, with different targets of the same names. This is an actual local invocation, not a sketch of a command somebody might run later.

```bash
OMP_NUM_THREADS=4 make -f code/evals/infra61/templates/Makefile lint test goldens
```

**[run here: x86 CPU]**, selected exact output from `runs/61/make.log`; the full transcript includes notebook-kernel warnings:

```text
All checks passed!
7 files already formatted
...............                                                          [100%]
15 passed in 0.27s
PASS notebooks/nb06_attention_by_hand.ipynb: 8 code cells executed
{"finite": true, "kind": "random-initialized tiny model plumbing smoke; not quality", "parameters": 2608, "shape": [1, 4, 16]}
......................................                                   [100%]
38 passed in 2.91s
PASS reviewed drift golden; no files rewritten
```

A later final verification includes the added provenance and evidence-viewer scripts in lint; it is retained as `make-final.log`. The historical transcript above is not rewritten to disguise that development sequence. Timing is machine- and workload-specific, and the notebook warnings remain available for inspection.

The notebook check opens the existing Chapter 6 notebook with `nbformat`, then executes every cell through `nbclient` in a fresh kernel using the project interpreter. It sets the working directory to the notebook directory because that is part of this notebook's import contract. It writes the executed copy into the run directory, preserving the authored notebook. Saved notebook output alone would be weaker evidence: cells can be stale or executed out of order.

This is a representative notebook execution, not validation of every companion notebook. Expanding coverage should be deliberate. Some notebooks load pretrained models; others perform training or choose GPU paths when CUDA is visible. A CI matrix should identify those resource contracts before including them. The CPU tier explicitly hides CUDA to prevent an apparently harmless notebook test from taking a shared GPU.

The broad repository command also ran. Give it ten minutes: on a fresh clone the full CPU suite needs a little over two minutes, and the count grows as chapters are added. A tight `timeout` kills the run partway and reports nothing useful. `-rfEs` prints the FAILED, ERROR and SKIPPED lines with their reasons at the end.

```bash
OMP_NUM_THREADS=4 timeout 600 .venv/bin/python -m pytest code/ -q -p no:cacheprovider -rfEs
```

**[run here: x86 CPU], historical**, the author's run (then with `timeout 180`), `runs/61/full-suite.log`:

```text
5 failed, 1623 passed, 5 skipped in 167.24s (0:02:47)
```

The failing tests were in the Bash course, Linux course, and study-guide hub contracts, not in Chapter 61. The checkout was being written concurrently, and the hub test observed a new chapter without its hub link. **[run here: x86 CPU]** A later fresh-clone run printed `6 failed, 1807 passed, 13 skipped, 1 xfailed in 136.39s`. Expect your counts to differ. To read a red result, go through the FAILED list one line at a time. Some failures are environmental. Large checkpoints (`*.pt`) are gitignored, so tests that load a saved run fail on a fresh clone until you regenerate it; tests that load a model fail until it is downloaded. The hub test fails while a chapter is unlinked. Skips name a missing tool, an opt-in GPU flag, or a Spark-only condition. Every other failure is a finding: open its traceback before deciding. Never relabel a non-green full-suite run as success because a smaller tier passed.

The workflow template declares push, pull-request, schedule, and manual triggers. It creates a CPU Python environment, installs explicitly listed dependencies, runs the same Make targets, and uploads artifacts even after failure. The schedule also exercises the tiny-model smoke. **[from docs]** GitHub requires workflow files in `.github/workflows/`; trigger, permission, timeout, and concurrency syntax is defined in its [workflow reference](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax). A YAML file stored in our template directory is not an active workflow.

The template's installation path is **[expected; unverified]** on a clean hosted runner. We ran its substantive targets in the existing project environment, not a fresh GitHub machine. The pinned direct requirements record measured package versions; they do not guarantee future wheel availability or lock every dependency. Before making this a required remote check, execute a clean installation and retain that installation log as a separate artifact.

Static checks have their own boundaries. Ruff's selected rules check correctness hazards such as undefined names and invalid constructs. Formatting is checked independently. ShellCheck examines the Spark wrapper without executing it. **[from docs]** These integration mechanisms are documented by [Ruff](https://docs.astral.sh/ruff/integrations/), [Black](https://black.readthedocs.io/en/stable/integrations/source_version_control.html), and [ShellCheck's hook project](https://github.com/koalaman/shellcheck-precommit). The pre-commit template includes Ruff, Black, and ShellCheck as local system hooks.

Black was not installed in the local environment, so the Black hook and actual pre-commit invocation are **unverified**. The local formatting check used Ruff's formatter. Do not claim those tools are interchangeable in every detail. If Black becomes the team's chosen formatter, install and pin it, reconcile any formatting difference explicitly, then use the same check locally and remotely. No hidden package installation is performed by the local hook template.

A golden file is a reviewed expected result. `goldens.py` checks a tiny deterministic distribution-distance fixture. It never updates that fixture during a test. This is essential: a command that overwrites expected results and then compares against them can bless the regression it was intended to catch. Golden updates should display a diff and explain whether behavior changed intentionally or a previous expectation was wrong.

The Spark self-hosted pattern is **[expected; unverified]** here. A self-hosted runner is an agent on an owner-managed machine that accepts jobs from the CI service. Registration and runner placement require administrative decisions beyond writing a workflow. **[from docs]** GitHub describes registration and warns about untrusted public-fork code on self-hosted machines in [Adding self-hosted runners](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/add-runners).

Our checked shell wrapper illustrates the local resource discipline: enter the trusted checkout, use the shared project venv, acquire `~/file.transformer/.gpu.lock` with `flock`, then place the execution timeout inside the lock. Its execution cap is 480 seconds, matching the shorter per-run constraint for this Part. A lock wait also has a bound. The wrapper presently names a trusted test command; a GPU-specific suite would replace that command only after its resource use is understood.

The lock protects against other cooperating local jobs, including work started outside GitHub. Workflow concurrency alone cannot do that. Conversely, the lock does not protect the workstation from malicious code or prevent secrets from being read by a trusted process. Keep the trust boundary separate from the scheduling boundary. Never make arbitrary fork code a Spark job merely because a CPU workflow succeeded.

What cannot this CI tier do? It does not validate GPU kernels, exercise Docker, access production secrets, run paid judge models, or validate a public benchmark harness that is not installed. It also does not commit or publish itself. A useful report states these limits explicitly instead of letting a badge imply them away.

## 61.5 Data tests and drift: validate what the model sees

> **Mental model**
>
> `raw records → schema checks → identity/leakage audit → distribution comparison → evaluation`
>
> **One sentence:** An evaluation can be perfectly implemented and still be invalid because its data changed meaning.
>
> **Replace:** “The file loaded, so the dataset is fine.”
>
> **Do now:** Make empty data, duplicate IDs, and missing required fields fail before generation begins.

A **schema** specifies the structure and allowed values of data. Here each text record has an ID, text, and slice label. A **slice** is a named subset used for analysis, such as an input-length group or task category. A **distribution check** examines how observations are spread across values. A **leakage audit** asks whether information intended to be held out appears in a source that could influence the system.

The pandas implementation in `code/evals/data_checks.py` is deliberately small. It rejects empty tables, missing required columns, null required fields, empty strings, and duplicate IDs. It also rejects text that becomes empty after normalization. Loading a CSV or JSON successfully establishes syntax, not these semantic conditions.

The audit then returns duplicate normalized-text counts, exact normalized matches against training text, slice counts, and content hashes. It reports rather than silently deletes duplicates. Deletion can change sample weights and mask a data-production bug. Whether duplication is invalid depends on the intended sampling process; the evaluation owner should decide before seeing model results.

The normalization rule lowercases text and joins word tokens. Thus “SHORT text!” can match “short text.” This is an explicit choice to ignore case and punctuation for the audit. It is not the canonical scoring normalization for every task. A code task or punctuation-sensitive output contract may require preserving exactly those distinctions. Keep audit normalization separate from task scoring unless the task definition justifies sharing it.

The constructed reference slice contains ten records but only two distinct text strings. The audit finds eight duplicates after the first occurrences and six matches against the supplied training string. These are positive controls: deliberately inserted problems that confirm the detector fires. They are not evidence that the actual model's training corpus contains our evaluation items. We do not have such a corpus here.

Chapter 42 §42.4 and `code/eval/contamination.py` add word n-gram overlap as another audit signal. Exact normalized matching is narrower and easier to interpret. N-gram overlap catches partial reuse but can flag ordinary shared phrases. Neither method proves absence of contamination when no match is found. Hidden training data, paraphrases, translated duplicates, and answer leakage can escape both.

A good data-test suite therefore combines structural assertions with investigation signals. Structural failures can block immediately. Ambiguous overlap signals should produce an auditable review queue. If you automatically drop every flagged item, the benchmark becomes an evolving selection process; preserve both the original manifest and the exclusion decisions. Otherwise future comparisons may silently evaluate a different population.

Now compare the two constructed slices by whitespace word count. These are word counts, not model token counts; the name of the feature is part of the result. The reference values are six occurrences of length two and four of length five. The current slice has two of length two, three of length five, and five of length ten. The arrays are saved in `drift.json`, so the counts can be checked directly.

We use fixed bins defined by edges at negative infinity, three, seven, and positive infinity. Bins must cover every valid observation. If values outside finite edges were discarded, the resulting proportions would hide the very outliers we wanted to detect. The implementation therefore requires exhaustive increasing edges and finite input values.

| Bin description | Reference count | Current count | Smoothed reference fraction | Smoothed current fraction |
|---|---:|---:|---:|---:|
| Below three words | 6 | 2 | 0.5652173913 | 0.2173913043 |
| Three through below seven | 4 | 3 | 0.3913043478 | 0.3043478261 |
| Seven or more | 0 | 5 | 0.0434782609 | 0.4782608696 |

The **population stability index**, or PSI, summarizes differences between fixed-bin proportions:

$$
\operatorname{PSI}(p,q)=\sum_j(q_j-p_j)\log(q_j/p_j).
$$

Zero counts would make the logarithm problematic. Our declared smoothing adds a pseudocount of 0.5 to each bin on both sides, then renormalizes. For example, the first reference fraction is the adjusted count divided by the adjusted total, matching the table. Smoothing is a modeling choice, not a harmless implementation detail; it can strongly influence tiny samples.

The calculated PSI is `1.3967683975984788`, as printed in §61.2. It is a descriptive shift measure, not a calibrated probability that drift occurred. There is no universal threshold in this chapter that converts PSI into model failure. Bin choices, feature definition, reference window, and sample size all affect its interpretation. A monitoring threshold should be calibrated on historical stable periods and relevant incidents.

The **Kolmogorov–Smirnov distance**, abbreviated KS here, compares empirical cumulative distributions without selecting bins:

$$
D=\sup_x|F_{\mathrm{reference}}(x)-F_{\mathrm{current}}(x)|.
$$

An empirical cumulative distribution is the fraction of observations at or below a value. At length five, every reference record is included but only half of the current records are. The absolute difference is 0.5, which is the computed maximum. `ks_distance()` evaluates both cumulative distributions at every observed support value, including ties consistently with right-sided search.

We report the distance, not an asymptotic KS p-value. Word counts are discrete and heavily tied in this tiny example; casually applying a continuous-distribution reference law would add an assumption we have not justified. A permutation test or other appropriate calibration could be added if a formal test were needed. For this lab, the descriptive result already demonstrates the monitoring mechanism.

Drift does not imply degradation. Longer prompts may still be answered correctly, and a model improvement can coincide with changing traffic. Conversely, quality can collapse while a coarse length histogram remains stable. Use drift to route investigation, not to substitute for task outcomes. The model-quality gate and data-distribution monitor answer different questions.

Dataset versioning closes the loop. Store original bytes, a manifest of item IDs and hashes, the selection procedure, normalization version, slice definitions, and any exclusions. A human-readable version name helps navigation; a content hash makes identity checkable. A changed order need not change task meaning, but it can change a sequential stopping procedure. Decide whether the manifest hash covers an ordered sequence or an unordered set and document that choice.

For a release comparison, freeze the baseline reference distribution as well as the candidate suite. Automatically updating the reference after every alert can normalize away a persistent regression. Conversely, refusing ever to update a reference can make an evolving product permanently red. Updating it is a reviewed measurement decision, with old and new references retained side by side.

## 61.6 Monitoring and canaries: from offline evidence to a running service

> **Mental model**
>
> `request → transport → model → response contract → telemetry → alert → investigation`
>
> **One sentence:** Monitoring checks whether the deployed measurement chain still behaves as expected under observed conditions.
>
> **Replace:** “HTTP success means the model is correct.”
>
> **Do now:** Log transport status and task outcome as separate fields.

A **canary** is a small, known probe sent through a deployed path to detect a change. Its value is sensitivity to a narrow contract: model loading, request parsing, prompt templating, generation, response schema, or a known task behavior. It is not automatically representative of real user traffic. A canary can stay green while an untested capability fails.

We used the actual local server from [Chapter 33 §33.3](33_nvidia_ai_frameworks.md#333-serving-a-model-locally-for-real-run-on-the-spark), `code/nvidia/serve_hf_model.py`, with cached Qwen3-0.6B on CPU in full precision. The server was started with offline Hub access and bound to loopback. No production endpoint, external model API, or GPU was involved. Its startup and request logs are retained in `runs/61/server.log`.

The benign request asks for exactly the word “blue.” The output cap is eight new tokens and greedy decoding is requested. The client sends three requests and records status, prompt tokens, completion tokens, wall-clock latency, and exact-match outcome. It stores a prompt hash rather than arbitrary user content. The implementation is in `canary.py`; the case is a fixed synthetic probe, not a sample from live users.

Run it yourself on CPU. The server needs Qwen3-0.6B in your Hugging Face cache (offline mode never downloads). If Chapter 58's one-time download put it in `work/chapters/ch59/model_cache`, prefix the server line with `HF_HUB_CACHE=$PWD/work/chapters/ch59/model_cache`. The loop waits up to two minutes for `/health`; `kill` stops the server when the probes are done.

```bash
mkdir -p work/chapters/ch61/evidence
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 .venv/bin/python code/nvidia/serve_hf_model.py \
  --model Qwen/Qwen3-0.6B --device cpu --dtype fp32 --port 8061 --max-new-tokens 8 \
  > work/chapters/ch61/server.log 2>&1 &
SERVER=$!
for i in $(seq 120); do curl -sf http://127.0.0.1:8061/health >/dev/null && break; sleep 1; done
OMP_NUM_THREADS=4 .venv/bin/python code/evals/infra61/canary.py --url http://127.0.0.1:8061 \
  --out work/chapters/ch61/evidence/canary.jsonl
kill $SERVER
OMP_NUM_THREADS=4 .venv/bin/python code/evals/infra61/show.py canary --dir work/chapters/ch61/evidence
```

**[run here: x86 CPU]**, fresh-clone rerun of exactly this block:

```text
{"alert": true, "n": 3, "reasons": ["canary_contract"], "scope": "fixed benign canary; no claim about live user quality"}
0 ok 15 8 0.7733 False
1 ok 15 8 0.759 False
2 ok 15 8 0.7577 False
```

The author's original run (`show.py canary` with no `--dir` prints it) is below.

**[run here: x86 CPU]**, `runs/61/show-canary.log`. Columns are request index, status, prompt tokens, completion tokens, latency seconds, exact match:

```text
0 ok 15 8 0.6203 False
1 ok 15 8 0.6324 False
2 ok 15 8 0.6569 False
```

Every request returned an interpretable response, and every response failed the exact-output requirement. The monitor produced this actual decision in `runs/61/canary.log`:

```text
{"alert": true, "n": 3, "reasons": ["canary_contract"], "scope": "fixed benign canary; no claim about live user quality"}
```

Do not repair the record by loosening the assertion after observing the response. First investigate why the contract failed. Possible causes include the chat template, model-specific reasoning behavior, insufficient output allowance, or ordinary instruction-following failure. Our minimal record establishes the failed requirement, not which causal explanation is correct. An authorized diagnostic run could preserve the benign output and alter one factor at a time.

**Latency telemetry.** The client measures elapsed time around the entire HTTP operation, including transport and response parsing. The server separately reports generation timing. These quantities need not match. An overloaded service can spend time queuing before generation starts. With only these few canary observations, we report individual latencies rather than a grand claim about tail latency. A production latency distribution needs an explicit observation window, denominator, request mix, and treatment of timeouts.

**Tokens and cost telemetry.** Preserve input and generated token counts separately because they affect both cost and performance. Here each response used the full configured output allowance, which is relevant to diagnosing the failed content check. Do not substitute character counts for tokenizer counts. Chapter 42 §42.2 already explains why token units depend on the tokenizer; monitoring inherits that constraint.

**Refusals and judge spot-checks.** A refusal label requires a defined classifier or human rubric. Our monitor records `refusal: null`, `judge_score: null`, and `judge_version: null` because none was measured. Null is different from a false refusal flag or a perfect judge score. If a judge is added, sample requests by a declared policy, preserve judge version and uncertainty, and audit agreement with human decisions as in Chapter 42 §42.6. Safety cases should remain category-level in public telemetry.

**Canaries on traffic samples.** A fixed synthetic request is convenient for detecting service changes, but real traffic evaluation requires sampling from the actual population. Record the sampling probability, time window, model version, and slice labels. Remove or transform sensitive content under the product's retention policy before adding it to a research dataset. The current implementation does not claim to have collected live user traffic. It provides the transport and logging path into which an authorized sampler could feed records.

**Alert thresholds.** The minimal policy alerts on any transport/schema error, any exact-match failure, or latency above its declared limit. This is a contract monitor, not a statistical population-quality gate. The release gate in §61.2 uses confidence intervals; an individual malformed response can instead violate a deterministic API contract directly. For noisy aggregate metrics, use a justified window and uncertainty rule rather than applying the canary's “any failure” policy indiscriminately.

**Feedback loops.** An alert should create an investigation record linked to the relevant observations. If the case reveals a real product requirement, add a reviewed regression item to a development suite and reserve fresh held-out cases for later release decisions. Continually adding observed failures to the only test set turns it into training feedback. Keep the roles of diagnosis, development, and final evaluation distinct even when they share infrastructure.

The calculator and retrieval systems from Chapter 35 §§35.8–35.10 require additional telemetry. A final answer can look correct while retrieval missed the supporting document or a tool call failed. Log retrieval identities, tool status, and end-to-end success separately. Chapter 59's system evaluations should supply those semantics; this chapter supplies scheduling, storage, and alert plumbing without redefining the underlying task.

## 61.7 Cost and budgets: decide what evidence to buy

> **Mental model**
>
> `decision risk → required evidence → sampling plan → resource cap → measured consumption`
>
> **One sentence:** Spend evaluation resources according to the decision they can change, while keeping stopping rules independent of convenient results.
>
> **Replace:** “More examples are always better, and stopping when the score looks good is harmless.”
>
> **Do now:** Write the maximum request count, token allowance, and stopping rule before starting the run.

Evaluation cost has several units. API cost is usually monetary. Local inference consumes time and memory even when no external bill is generated. GPU occupancy can delay somebody else's work. Human review consumes attention that should also be budgeted. A single dollar estimate cannot summarize all of these, so the result card should preserve the units separately.

For a simple token-priced API, let $N$ be item count, $I$ mean input tokens per item, $O$ mean output tokens per item, and $p_I,p_O$ the assumed prices per million tokens. The estimated charge is

$$
C=N(Ip_I+Op_O)/10^6.
$$

The executed arithmetic fixture uses 1000 items, 200 input tokens and 50 output tokens per item, with assumed prices of one and three currency units per million input and output tokens. It computes 0.35. These prices are hypothetical inputs, not current vendor prices. The actual API charge incurred by this chapter was zero because no paid model API was used.

Real accounting should include retries, judge requests, failed requests if billed, cache behavior, and prompt growth in multi-turn tasks. An agent that makes tool calls may consume several model requests for one evaluated item. Counting only final answers underestimates usage. Conversely, a tokenizer estimate made before inference may differ from the server's reported tokenization. Preserve estimates and observed counts under different field names.

The GPU accounting here is also straightforward: zero GPU minutes. The cached Qwen model used CPU memory; its full-precision in-memory footprint is not a new weight download. No weights were downloaded for the experiment. Do not convert CPU wall time into Spark GPU minutes by assumption. Chapter 36 §36.4 teaches recording the actual execution environment; cost accounting should inherit it.

A **stratified subset** samples within named groups so important slices are represented. If traffic is mostly common tasks but a smaller slice is difficult, a uniform tiny sample may miss the difficult slice. Oversampling that slice improves its diagnostic resolution. However, the final aggregate must use the intended population weights if the claim concerns population-average performance.

The arithmetic fixture uses population weights 0.8 and 0.2 with slice accuracies 0.9 and 0.5. The population-weighted score is `0.8200000000000001`; averaging the two slice scores equally gives 0.7. Both calculations are valid for different questions. The first estimates the specified traffic mixture. The second treats the slices as equally important. Neither weighting scheme should be selected after seeing which one flatters the candidate.

This also changes uncertainty estimation. If items are sampled with unequal probabilities, a plain pooled mean can misrepresent the population. If sampling is clustered, an item-level interval can be too optimistic. Carry selection probabilities and cluster identities through the result format before attempting a more elaborate gate. A small but honestly defined smoke set is preferable to a larger number presented under the wrong estimand.

**Early stopping** ends data collection before a fixed maximum. It can save resources when evidence is already decisive. But repeatedly checking an ordinary fixed-sample confidence interval and stopping at the first favorable result does not generally preserve its advertised coverage. The procedure now has many opportunities to produce an unusually favorable fluctuation.

Our simple sequential implementation uses **alpha spending**. Allocate a total error allowance $\alpha$ across looks using

$$
\alpha_n=\frac{\alpha}{n(n+1)}.
$$

The sum over all positive integer looks equals the total allowance because the terms telescope. At each look, compute a Hoeffding interval for scores in $[0,1]$ using that look's allocation. A union bound then controls the probability that any reported interval misses its target, under independent bounded observations. This is conservative but transparent enough to rebuild from scratch.

The decision rule is explicit. Pass when the lower bound reaches the target. Fail when the upper bound falls below it. Otherwise continue. If the resource budget expires while the decision is `CONTINUE`, the result is inconclusive, not a pass. The full trace records every look, its allocation, bounds, and decision. `test_ch61.py` checks passing, failing, and inconclusive examples.

The worked stream is **constructed**, containing only successful outcomes, with a target of 0.8. The first passing look is item 176, where the lower bound is `0.8003162074840836`; its per-look allocation is `1.6050333846944017e-06`. Those values appear in §61.2 and `sequential.json`. The result demonstrates the procedure's mechanics. It does not show that any model achieved this success rate.

Why can it still take many observations when every observed item passes? Because an all-success prefix is compatible with a less-than-perfect population, especially if we insist on validity across arbitrary stopping times. The conservatism is a design tradeoff. More efficient sequential methods exist, but they require equally careful assumptions and implementation review. Do not improve apparent efficiency by quietly reverting to an invalid repeated fixed-sample test.

An ordered benchmark is another complication. If easy items come first, an all-success prefix may not represent later items. The sequential procedure assumes a sampling process consistent with its target mean. Randomizing order once can help for an appropriate finite-population analysis, but it does not automatically prove the independent-draw assumptions used here. Document whether the stream consists of fresh draws, an ordered finite suite, or repeated variants.

Caching is a separate cost tool. A valid generation cache key must include model revision, prompt bytes, tokenizer and template identity, decoding settings, relevant seed, and adapter or quantization configuration. A scorer cache additionally needs scorer version and reference answer identity. Using only the item ID permits stale outputs after a prompt edit. Using only a model name permits stale outputs after a moving revision changes.

A cache hit should remain visible in the result record. Cached latency is not a new inference latency observation. Cached stochastic completions are not new independent samples. Reusing one completion across repeated attempts invalidates a flake-rate experiment even if it makes the job very fast. In contrast, caching a deterministic expensive reference artifact can be sensible when its identity is verified and the evaluation question does not require new sampling.

Budget enforcement should happen at multiple layers. Preflight checks reject missing data and impossible configurations before loading weights. Request caps bound individual generations. Process deadlines prevent hanging jobs. A total resource ledger stops a sweep from launching another model when the remaining allocation cannot cover it. Preserve an explicit budget-exhausted state rather than dropping incomplete models from the comparison table.

Run frequency should follow change risk. A parser edit deserves parser tests immediately. A prompt edit deserves the affected task suite. A backend change deserves numerical and latency checks. A release candidate deserves the predeclared release evaluation. Running an expensive benchmark on every documentation change spends resources without proportionate evidence; never running it after a serving change leaves a relevant uncertainty unresolved.

## 61.8 Reproducibility infrastructure: identify, store, compare

> **Mental model**
>
> `result = observations + identities + policy + environment + execution history`
>
> **One sentence:** A reproducible result is a traceable bundle, not a score attached to a model nickname.
>
> **Replace:** “Same seed and same repository name means the experiment is reproducible.”
>
> **Do now:** Verify a model revision and dataset hash before comparing two result cards.

Chapter 36 §36.3 defines a run contract. Chapter 42 §42.8 already writes evaluation cards for training directories. This section extends that pattern to recurring jobs. A recurring run must be distinguishable from its predecessor even when its human-readable name remains the same. Otherwise a dashboard can display apparent progress caused by a hidden change in data or interpretation.

The local provenance script records installed distribution versions, model snapshot revisions, and SHA-256 hashes of cached model files. It streams file contents into the hash function instead of loading an entire weight file into memory. The revision is useful for referring to the source snapshot; the file hashes verify the local bytes actually available for the experiment.

The run captured GPT-2 revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` and Qwen3 revision `c1899de289a04d12100db370d81485cdf75e47ca`. Each recorded snapshot contained seven cached files. The environment inventory contained 163 installed distribution versions. These observations are preserved in `provenance.json`, `environment-freeze.txt`, and `provenance.log`. They are not assertions that every cached file was consumed by every code path.

A **pinned environment** names exact dependency versions. A **lock file** additionally resolves the dependency graph, often with platform constraints and distribution hashes. A package freeze is an inventory of what was installed; it does not necessarily describe how to reproduce that installation on another operating system. These distinctions prevent a common mistake: treating an environment snapshot as a portable guarantee.

Our `requirements-ci.txt` pins direct dependencies to observed versions and explicitly says it is not a transitive hash lock. The full environment snapshot complements it. A production installation would resolve an appropriate lock for the target architecture, retain wheel hashes, and test a clean rebuild. That clean rebuild is **unverified** here. The existing environment was used so the chapter could run its experiments without replacing shared dependencies.

Model hashes are only part of model identity. Tokenizer files, chat templates, generation defaults, adapters, quantization settings, and server code can change effective behavior. The Qwen canary illustrates why serving semantics belong in the card: an output token cap and chat formatting can determine whether a short exact-output request succeeds. A checkpoint alone is not the deployed system.

A useful eval card answers these questions in connected prose, with machine-readable fields backing it:

| Card component | What the reviewer needs to reconstruct |
|---|---|
| Question and estimand | Which population and behavior the score describes |
| Dataset identity | Exact bytes, item IDs, selection and exclusion rules |
| Model identity | Snapshot, local file hashes, adapters and numerical mode |
| Protocol identity | Prompt/template, decoding, seeds, limits, error handling |
| Scorer identity | Code version, normalization, rubric, judge if any |
| Statistical policy | Pairing unit, interval method, error allocation, stopping rule |
| Resource accounting | Actual tokens, runtime, GPU minutes, paid usage |
| Execution status | Completed, failed, timed out, skipped, or inconclusive |
| Limitations | Missing integrations and assumptions not tested |

For a general project, `runs/evals/<date>/<run-id>/` is a sensible result-store convention. This chapter keeps the author's artifacts below `runs/61/` and yours below `work/chapters/ch61/`. The transferable property is not the folder spelling; it is an immutable run identity, discoverable metadata, and preservation of earlier attempts. A date alone is insufficient if multiple runs occur that day.

The small DuckDB store in `experiments.py database` demonstrates ingestion and comparison. It stores a run-content hash as a primary key, observation timestamp, model label, suite hash, scorer hash, protocol hash, score, and sample count. Insertion uses parameters rather than constructing SQL from arbitrary text. Re-ingesting the same record does not create another independent observation; the primary key makes the operation idempotent.

Here the records are the baseline and candidate **fixtures** from §61.2. Their observation timestamps are actual ingestion times. The data are not historical model evaluations, and the plot is not a claim about model improvement over calendar time. This small store establishes the mechanism to which later genuine repeated evaluations can be added.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/infra61/experiments.py arithmetic
OMP_NUM_THREADS=4 MPLCONFIGDIR=/tmp/ch61-mpl .venv/bin/python code/evals/infra61/experiments.py database
```

Both write to your `work/chapters/ch61/evidence/` by default; `database` ingests the `baseline.json` and `candidate.json` that `arithmetic` wrote there.

**[run here: x86 CPU]**, `runs/61/database.log`:

```text
{"database_rows": [["fixture-baseline", 0.8, 1000], ["fixture-candidate", 0.85, 1000]]}
```

![Two ingested fixture records on the same suite, with accuracy values; this is not a model-progress claim.](figures/evals/ch61_results.png)

The figure intentionally uses a full accuracy axis and names the constructed fixture. A dashboard designer might be tempted to zoom tightly around the two values and title the line “progress.” That presentation would omit the uncertainty and provenance that determine whether the change means anything. A plot should make its comparison unit visible before asking the reader to interpret the slope.

Comparing runs over time requires a compatibility query before a trend query. Filter or group by suite, scorer, protocol, and population definition. If any changes, draw a visible series break or report separate panels. Keeping a constant metric name does not make incompatible runs comparable. For example, changing an exact-match normalizer can increase a score without changing a single model output.

The database is an index and analysis convenience, not the sole evidence store. Preserve per-item records and raw run manifests outside it. If a migration corrupts a table or a query changes, the original artifacts should allow rebuilding the index. Store a content digest in both places so a row can be traced back to its source artifact.

Repeated ingestion also differs from repeated measurement. The store's content hash prevents duplicate fixture rows from being mistaken for new evidence. For real stochastic runs, include attempt identity and seeds in the hashed record. Otherwise distinct runs with identical aggregate values may collapse together, or identical cached observations may appear as independent samples. Decide the record's identity at the observation level before choosing a database key.

For longer-lived infrastructure, add a migration version, atomic artifact publication, and clear failure states around partial uploads. A result should become eligible for gating only after its manifest and required artifacts are complete. A half-written JSON file or a database row pointing to a missing sample file must produce an error, not a default score. Chapter 42's atomic evaluation-card writer is a useful pattern to reuse.

## 61.9 What public evaluation projects document

> **Mental model**
>
> `public artifact → documented mechanism → local adaptation → verified local claim`
>
> **One sentence:** Learn from published evaluation systems without inventing private release practices behind them.
>
> **Replace:** “A well-known lab uses this benchmark, therefore we know its internal gate.”
>
> **Do now:** Attach a fetched primary source to each external capability claim and distinguish it from your own recommendation.

The heading “what top labs do” can invite unsupported storytelling. Public repositories and papers show specific mechanisms, not a complete view of internal release decisions. This section therefore stays **[from docs]** throughout. None of these external suites was executed in this chapter, and `lm_eval` was not installed locally. The table is a map of relevant public artifacts, not a leaderboard or an endorsement of one universal stack.

| Public artifact | Documented idea relevant here | Infrastructure implication for our project |
|---|---|---|
| [EleutherAI lm-evaluation-harness interface](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md) | A model interface supports standardized evaluation requests | Pin the task and model protocol; do not compare only model names |
| [HELM paper](https://arxiv.org/abs/2211.09110) | Evaluation is organized across scenarios and multiple metrics | Keep coverage and metric tradeoffs visible instead of collapsing everything into one score |
| [Inspect AI](https://inspect.aisi.org.uk/) | An evaluation framework separates task data, model interaction, and scoring | Preserve those roles in the runner and result format |
| [OpenAI Evals](https://github.com/openai/evals) | A framework and registry support evaluating models and model-based systems | Version the eval definition alongside the system under test |
| [BIG-bench](https://github.com/google/BIG-bench) | A collaborative collection expresses diverse tasks | Task diversity requires explicit selection and coverage reporting |
| [HumanEval](https://github.com/openai/human-eval) | Generated code is evaluated through functional tests | Executable evaluation needs a separate containment and dependency plan |
| [MT-Bench and Chatbot Arena paper](https://arxiv.org/abs/2306.05685) | Model judging and human preference comparisons are studied together | Judge scores need validation; a rubric is a measurement instrument |
| [SWE-bench](https://www.swebench.com/) | Evaluation concerns resolving repository issues | Repository state and executable environments are part of the task |
| [Ragas](https://docs.ragas.io/en/stable/) | Evaluation tooling addresses LLM applications, including retrieval systems | Keep intermediate system measurements alongside final answers |
| [promptfoo assertions](https://www.promptfoo.dev/docs/configuration/expected-outputs/) | Output checks can be expressed as assertions and metrics | Separate deterministic output contracts from probabilistic quality estimates |
| [Hypothesis](https://hypothesis.readthedocs.io/en/latest/) | Property-based testing explores input spaces and reduces failing cases | Use generated inputs to probe scorer contracts, not to replace held-out model evaluation |

The local adaptation column is our inference about how these ideas fit this repository. It is not a claim that the named organization uses our CI policy. The distinction matters especially for releases: a public benchmark score does not reveal private thresholds, reviewer procedures, safety assessments, or operational exception handling.

A recurring pattern is separation between task definition, execution, and scoring. That pattern supports controlled changes. You can test a scorer against known outputs without loading a model. You can test a transport adapter with a small benign request without running a whole benchmark. You can rerun an unchanged protocol on a new checkpoint without changing item selection. The modularity is scientifically useful because it helps isolate what changed.

Another pattern is retaining richer evidence than an aggregate number. System evaluations need intermediate actions and errors. Code evaluations need an executable environment. Preference evaluations need judge or rater identity and protocol. This is why our tiny result contract includes provenance fields even though its scores are only binary. The same habit scales to more complicated evaluations without assuming they share the same statistical model.

Do not import a large framework merely to obtain the appearance of rigor. Begin with the question and failure modes. If the public framework already implements a needed protocol, using it can reduce accidental divergence from that protocol. If the local task is a small deterministic contract, a directly inspectable test may be easier to validate. In either case, run negative controls that prove the evaluation can detect a known failure.

The next research step is not to collect every public benchmark into one nightly job. It is to define which change each benchmark could detect, what population it represents, how much it costs, and what you would do if it failed. A benchmark with no decision attached can still support exploratory research, but it should not masquerade as a release gate.

## 61.10 Troubleshooting: diagnose the layer before changing the threshold

> **Mental model**
>
> `symptom → preserved evidence → responsible layer → smallest discriminating check`
>
> **One sentence:** Repair the broken measurement chain before interpreting its score.
>
> **Replace:** “A failing job needs a looser threshold.”
>
> **Do now:** Locate the first failed contract and preserve its original artifact before rerunning.

| Symptom | Likely layer | First check and response |
|---|---|---|
| Empty suite appears successful | Input validation | Reject empty rows before any mean or interval calculation |
| Candidate and baseline counts differ | Pairing | Compare ID sets; do not silently intersect them |
| IDs match but questions changed | Data identity | Compare per-item content hashes and suite manifests |
| Perfect tiny sample passes a demanding release gate | Statistics | Inspect interval method; avoid degenerate naive bootstrap certainty |
| Point score improves but gate fails | Decision policy | Read lower bounds and margin; gather evidence under the planned design |
| Gate changes after an unrelated test | Randomness | Inspect shared generators, process state, and collection order |
| Rerun passes after an HTTP failure | Transport | Retain first-attempt failure and classify retry policy explicitly |
| Greedy outputs repeat but remain wrong | Requirement/model | Consistency is established; reconsider task fit and output contract |
| Notebook works interactively but fails in CI | Execution state | Use a fresh kernel, correct interpreter, and explicit working directory |
| PSI explodes around an empty bin | Drift definition | Check smoothing, exhaustive edges, and small-sample sensitivity |
| KS alarm disagrees with task accuracy | Metric scope | Distribution distance and quality measure different properties |
| Canary returns HTTP success but alerts | Response semantics | Inspect exact-match contract, token cap, template, and model behavior |
| Result-store trend jumps after a scorer edit | Provenance | Split series by scorer/protocol identity; rescore if justified |
| Spark job hangs waiting for resources | Scheduling | Inspect lock ownership and bounded lock wait; do not bypass the lock |
| Hosted CI or hook has never executed | Verification scope | Mark unverified; run a clean environment before claiming deployment |

A debugging session should change one hypothesis at a time. If you alter prompt, scorer, model, timeout, and threshold together, a passing rerun does not identify the cause. Chapter 44 §44.2's bug-gallery method applies here: construct a positive control, construct a known failure, and verify that the instrumentation distinguishes them. Preserve the pre-fix record so the change can be reviewed.

### 🔬 Do: an experiment, end to end

**Research move: a pre-registered decision rule, replicated across tasks, with an A/A control.** You apply one frozen gate to a real model comparison, repeat it on two more tasks without changing anything, and run the same gate with the baseline as its own candidate. The A/A run is the control that tells you what the gate *can* say before you interpret what it *did* say — the decision-rule equivalent of checking a test's power (Chapter 60's mask mutant asked whether a test can fail; this asks whether a gate can pass).

**Question.** On Chapter 58's real per-item records, does the §61.2 gate distinguish "Qwen3 is worse", "Qwen3 is better but not good enough" and "we cannot tell"? **Hypothesis.** At suite sizes of 200, 60 and 40 items the gate returns FAIL on every task, including the A/A comparison, so the PASS/FAIL bit carries almost no information about the models; the information is in *which* condition fails and where the paired interval sits. **Prediction.** Copy the `Prediction:` line you wrote in 🧠 into `work/chapters/ch61/log.md` now, before running anything. 📓 scores it against that line.

**Design.** Candidate Qwen3-0.6B, baseline Qwen2.5-0.5B-Instruct, strict scorers, Chapter 58's saved responses (nothing is regenerated). The policy is the frozen `gate_config.json` from §61.2 (floor 0.7, margin 0.1, α 0.05 split across two intervals, budget 60 s and 10,000 tokens). The primary, pre-registered comparison is arithmetic (200 items). The replication applies the identical policy to instruction following (60) and paper questions (40). The control is the A/A comparison, Qwen2.5 against itself, on each task. **Metric:** the gate decision; the lower bound of the candidate-accuracy interval against the floor; the lower bound of the paired-difference interval against −margin. **Error bar / variance source:** item sampling, bounded by Hoeffding's inequality with the item as the resampling unit (§61.2). The bound assumes independent items; it is conservative, and it says nothing about generation seeds, which Chapter 58 did not vary.

**Run it [run here: x86 CPU; a few seconds].** The commands read Chapter 58's records and write only under `work/chapters/ch61/ch58/`.

```bash
mkdir -p work/chapters/ch61/ch58
P=runs/research/reference/ch61/gate_config.json
for t in arithmetic instructions papers; do
  OMP_NUM_THREADS=4 .venv/bin/python code/evals/export_ch58.py --task $t
done
# primary, pre-registered comparison
OMP_NUM_THREADS=4 .venv/bin/python code/evals/infra61/gate.py work/chapters/ch61/ch58/qwen3-arithmetic.json \
  --ci --baseline work/chapters/ch61/ch58/qwen25-arithmetic.json --config $P --output work/chapters/ch61/ch58/gate.json
echo "exit=$?"
# replication on the other two tasks, and the A/A control on all three
for t in instructions papers; do
  .venv/bin/python code/evals/infra61/gate.py work/chapters/ch61/ch58/qwen3-$t.json --ci \
    --baseline work/chapters/ch61/ch58/qwen25-$t.json --config $P --output work/chapters/ch61/ch58/gate-$t.json > /dev/null
done
for t in arithmetic instructions papers; do
  .venv/bin/python code/evals/infra61/gate.py work/chapters/ch61/ch58/qwen25-$t.json --ci \
    --baseline work/chapters/ch61/ch58/qwen25-$t.json --config $P --output work/chapters/ch61/ch58/aa-$t.json > /dev/null
done
.venv/bin/python -c "import math; print('items for an A/A pass:', math.ceil(2*math.log(2/0.025)/0.1**2))"
```

**Reference output [run here: x86 CPU]** (the records themselves are **[run on the Spark, GPU]** outputs from Chapter 58). The arithmetic export summary (the loop prints one such line per task), the primary gate and the A/A threshold:

```text
{"qwen25": {"file": "work/chapters/ch61/ch58/qwen25-arithmetic.json", "harness_sha256": "b853125c5063", "n": 200, "protocol_hash": "ed349f877e7e", "successes": 120}, "qwen3": {"file": "work/chapters/ch61/ch58/qwen3-arithmetic.json", "harness_sha256": "792d412adaa4", "n": 200, "protocol_hash": "ed349f877e7e", "successes": 73}}
{"accuracy_ci": [0.365, 0.2603335460298539, 0.46966645397014606], "baseline_hash": "8338602052ae39af98fad5550c27e335c79759d0113bd4243dd537bf4018ba88", "budget_ok": true, "candidate_hash": "5515d18ca41438b126c20b9cfeba99d820b907768e1bb6f96035a625dfaf1f59", "decision": "FAIL", "method": "fixed-sample Hoeffding, alpha split across two intervals", "n": 200, "paired_ci": [-0.235, -0.4443329079402921, -0.02566709205970788], "policy": {"alpha": 0.05, "floor": 0.7, "margin": 0.1, "max_seconds": 60, "max_tokens": 10000}, "policy_hash": "089107959f3d36838ef378411e61d523156fce7a71d33e32b9f107037ec4c2e4"}
exit=1
items for an A/A pass: 877
```

The full table, read from the six `gate*.json` and `aa-*.json` files (rounded to three decimals; the files hold full precision). Fill the last two columns from your own files before reading the analysis.

| Comparison | n | Successes cand. / base. | Accuracy interval (floor 0.7) | Paired interval (margin −0.1) | Decision, failing condition | Yours |
|---|---:|---|---|---|---|---|
| arithmetic, Qwen3 vs Qwen2.5 (primary) | 200 | 73 / 120 | 0.365 [0.260, 0.470] | −0.235 [−0.444, −0.026] | FAIL: floor and margin | |
| instructions, Qwen3 vs Qwen2.5 | 60 | 39 / 20 | 0.650 [0.459, 0.841] | +0.317 [−0.066, 0.699] | FAIL: floor only | |
| papers, Qwen3 vs Qwen2.5 | 40 | 12 / 14 | 0.300 [0.066, 0.534] | −0.050 [−0.518, 0.418] | FAIL: floor and margin | |
| A/A arithmetic, Qwen2.5 vs itself | 200 | 120 / 120 | 0.600 [0.495, 0.705] | 0 [−0.209, 0.209] | FAIL: floor and margin | |
| A/A instructions | 60 | 20 / 20 | 0.333 [0.142, 0.524] | 0 [−0.382, 0.382] | FAIL: floor and margin | |
| A/A papers | 40 | 14 / 14 | 0.350 [0.116, 0.584] | 0 [−0.468, 0.468] | FAIL: floor and margin | |

Budgets passed in every row (Qwen3 arithmetic: 15.8 s and 5,353 completion tokens; Chapter 58's reports record no prompt tokens, and the exported record says so). Exit status 1 means the gate ran and said FAIL; 2 would mean it refused the pair. Each pair shares one protocol hash, so every comparison is admissible.

**Analysis.** Six FAILs, three different situations. On arithmetic the paired interval lies entirely below zero: under this conservative bound Qwen3 is worse than Qwen2.5 on this strict-format task, a stronger statement than "not noninferior". On instructions Qwen3 gains 32 points (39 against 20 items), clears the margin condition, and fails only because its accuracy cannot be shown to reach 0.7; the paired interval still includes zero, so even the gain is not established. On papers the paired interval spans almost a full point in each direction: the comparison is uninformative. The A/A rows explain why: at 200 items an identical model needs a 0.109 *improvement* to pass the margin condition (0.282 at 60 items, 0.368 at 40), and an exact copy of the baseline only passes at 877 items or more. Read the arithmetic verdict with Chapter 58 §58.5 in hand: the strict scorer rejects Qwen3's bold-formatted final lines, and the post-hoc diagnostic there, which removes bold markers, reverses the ranking. So the verdict is about the protocol as frozen, not about arithmetic ability. A new scorer would be a new protocol with a new scorer hash, decided before looking.

**What would change your mind.** If any Qwen3 row returns PASS, or if any A/A row returns PASS, the hypothesis that the gate cannot pass anything at these sizes is refuted (check the policy file first: you may be using a different one). If all three Qwen3 rows fail for the *same* reason with intervals in the same position, the claim that one bit hides three different situations is refuted. If your successes or interval endpoints differ from the table, your Chapter 58 records are not the ones this chapter used; compare the protocol hashes before interpreting anything. For the models themselves: a new, predeclared sample of at least 877 items showing a paired lower bound above −0.1 would support a narrower positive claim. Rerunning these same attempts until they pass would not.

**What this does not show.** It does not show that Qwen3 is worse at arithmetic (only at this strict output contract); it does not show the instruction-following gain is real (its interval includes zero); it does not show anything about generation-seed variance (Chapter 58 ran each item once); and the Hoeffding bound's coverage depends on the items being independent draws, which a hand-written 60-item suite only approximates. It also does not show that 877 items would be enough for *your* project: that number is for this margin, this α and this bound only.

The flake experiment of §61.3 is the second half of this chapter's evidence and the Done-when check requires it. Run it now if you have not (it loads cached GPT-2 weights):

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/infra61/experiments.py flakes
OMP_NUM_THREADS=4 .venv/bin/python code/evals/infra61/show.py flakes --dir work/chapters/ch61/evidence
```

Your attempts go to `work/chapters/ch61/evidence/flakes.json`; the author's are in `runs/61/evidence/` (the script refuses `--out` under `runs/`, so you cannot overwrite them). **[run here: x86 CPU]**, the author's final output line:

```text
{"failure_rate": 0.96, "failures": 48, "greedy_failures": 50, "greedy_seconds": 1.415480594998371, "greedy_unique": [" the"], "model": "gpt2", "n": 50, "revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e", "sampled_seconds": 1.4837628310015134, "wilson_95": [0.8653990931249297, 0.9889611156723802]}
```

### 🛠 Build: the artefact

Your portfolio is `work/chapters/ch61/`. It holds `ch58/` (the six exported records and the six gate decisions from the 🔬 block), `evidence/` (written by the `arithmetic`, `database` and `flakes` commands: gate fixtures and `gate_config.json`, `results.duckdb`, `flakes.json`), the canary record if you ran it, a copy of the workflow template `code/evals/infra61/templates/ci.yml`, a `results.md` with your filled table from the 🔬 block, your `log.md` with the 🧠 prediction and its score, your own `abstract.md` (about 150 words; the abstract below is the author's and the check rejects a copy), and a `README.md` linking the transcripts. The README must separate measured execution from unverified deployment. The Makefile and hooks stay under `code/evals/infra61/templates/`. The author's bundle, for comparison only, is `runs/research/reference/ch61/` (local/historical artifact omitted) — compare, do not copy.

**Done when** `OMP_NUM_THREADS=4 make -f code/evals/infra61/templates/Makefile lint test goldens` passes, and both of these print their pass line:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/check_ch61.py
.venv/bin/python - <<'PY'  # the real-records gate done-when
import json, pathlib, re
d = pathlib.Path('work/chapters/ch61')
g = {'arithmetic': json.loads((d / 'ch58/gate.json').read_text())}  # absent until you run the 🔬 block
for t in ('instructions', 'papers'):
    g[t] = json.loads((d / f'ch58/gate-{t}.json').read_text())
aa = {t: json.loads((d / f'ch58/aa-{t}.json').read_text()) for t in g}
assert [g[t]['n'] for t in g] == [200, 60, 40], 'export all three Chapter 58 tasks'
assert all(a['paired_ci'][0] == 0 for a in aa.values()), 'aa-*.json: the baseline compared with itself'
results = (d / 'results.md').read_text()
for t, r in g.items():
    assert f"{r['paired_ci'][1]:.3f}" in results, f'results.md: your {t} paired lower bound (3 decimals)'
log = (d / 'log.md').read_text()
assert re.search(r'^Prediction:[ \t]*[^_\s]', log, re.M), 'log.md needs the prediction you wrote before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md needs a scored prediction'
print('Chapter 61 real-records gate: PASS', {t: r['decision'] for t, r in g.items()})
PY
```

`check_ch61.py` reads only your `work/chapters/ch61/`, so on a fresh clone it prints `NOT DONE` with a list of what is missing. It checks 50 sampled and 50 greedy attempts in your `flakes.json`; makes a fresh gate call that must refuse a record with a changed protocol hash; checks that your result store holds both fixture records exactly once; and checks for a README, a `Prediction:` line with a number and a `Prediction score:` line in `log.md`, and a 120–180-word `abstract.md` of your own that states a measured number. It reports your arithmetic gate decision. The second check fails on a fresh clone at its first line, because `ch58/gate.json` does not exist until you run the 🔬 block; it keeps failing until all three tasks and all three A/A controls are gated, `results.md` carries your own paired lower bounds, and your log holds a scored prediction. Do not weaken either check to "the files exist". An artifact becomes useful when its meaning and limits survive being handed to another reader.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* run using this skeleton: **claim** — on Chapter 58's records the frozen gate failed Qwen3 on all three tasks, but for three different reasons, and it also failed the baseline against itself; **why** — at 200, 60 and 40 items the Hoeffding half-widths exceed the 0.1 margin, so the decision rule cannot pass a model of equal quality; **evidence** — your six rows, the 877-item A/A threshold, and the arithmetic paired interval lying wholly below zero; **caveat** — strict scorer only (Chapter 58's bold diagnostic reverses arithmetic), one generation per item, and a conservative bound that assumes independent items. Fill the transitions with your own numbers, then name the strongest extension of the claim your evidence does not support.

Whiteboard task: draw candidate and baseline rows joined by item ID. Derive the difference range, the Hoeffding radius, and the alpha split across the two required claims; then derive, from memory, the number of items an A/A comparison needs to pass a margin of 0.1. Then explain why a generation timeout is preserved as a failed item rather than omitted from the denominator.

Write a 150-word abstract of your own result in `work/chapters/ch61/abstract.md`: the precise claim, your numbers, and its hedge. The author's, as a model of structure rather than text to copy:

**Measured-result abstract:**

We examined whether an automated paired release gate distinguishes model comparisons at realistic suite sizes. A frozen policy (accuracy floor 0.7, regression margin 0.1, total α 0.05 with fixed-sample Hoeffding bounds) compared Qwen3-0.6B with Qwen2.5-0.5B-Instruct on Chapter 58's saved per-item records. All three tasks failed, for different reasons: on 200 arithmetic items the paired interval, −0.444 to −0.026, lay wholly below zero; on 60 instruction items Qwen3 gained 0.317 and cleared the margin but not the floor; on 40 paper questions the interval spanned −0.518 to 0.418. Comparing the baseline with itself also failed on every task, because an identical model passes the margin only at 877 items or more. A separate GPT-2 predicate failed forty-eight of fifty sampled attempts and all greedy attempts, separating determinism from correctness. The strict scorer, single generations and assumed item independence bound these conclusions.

“Why not gate on the point estimate?” *Because sampling uncertainty can leave substantial plausible regression despite a favorable mean.* “What breaks your interval?” *Dependent items or selection informed by the observed outcomes can invalidate its coverage interpretation.* “Why keep a mostly failing stochastic test?” *As a diagnostic experiment about the predicate, not as a sensible blocking model-quality test.*

**The senior-researcher follow-up** — the one question a senior colleague asks after your two minutes: "If an identical model can't pass, should we lower the bar, add items, or change the bound?" *A good answer refuses to loosen the margin after seeing the result, because that would be choosing the policy to fit the data. It separates the options by what they cost and what they assume: more items (877 for this margin, a known cost); a tighter, variance-adaptive paired method such as an exact test on the discordant items, which uses the fact that most items agree but must be declared before looking; or a larger margin justified by what regression the project can actually tolerate, written down with a reason. It ends with a decision that could be pre-registered for the next comparison.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch61/log.md` with the fields of [the research-log template](../code/research/research_log_template.md): date and timezone, question, prediction (the `Prediction:` line you wrote in 🧠, unchanged), setup (policy hash from any `gate*.json`, the two models, task files, the protocol hashes the export printed), result (your filled table, with links to the six gate files and `flakes.json`), surprise, decision and next. **Score the prediction** on a `Prediction score:` line, part by part: (a) **hit** if you called all three task decisions *and* their failing conditions, **near** if you called the three FAILs but not which conditions, **miss** if you predicted any PASS; (b) **hit** if you predicted the A/A comparison fails; (c) **hit** if your item count was within a factor of 1.5 of 877 (585 to 1,315), **near** within a factor of 3, **miss** otherwise. Score each part, then give one overall word. Do not replace a numerical prediction with "roughly what I expected". Record the flake predictions from §61.3 and their outcomes in the same entry.

Separate observation from explanation. "Qwen3 failed the arithmetic gate" is measured. "Bold formatting caused it" is supported by Chapter 58's post-hoc diagnostic but was not the pre-registered protocol. Record protocol amendments with the old rule, new rule, reason, and results already seen.

**When this applies to your own project.** If your Chapter 52 project has a go/no-go comparison, run an A/A comparison of your decision rule on your actual suite size *before* collecting candidate outputs, and write the minimum detectable difference into your plan ([Chapter 52](52_your_research_project.md)). If it cannot pass an identical model, the plan must change before the experiment, not after.

Open questions (real ones; each is a next experiment):

- How much smaller is the A/A threshold under an exact paired test on discordant items than under Hoeffding, and what does it assume that Hoeffding does not? [Chapter 63](63_evaluating_research_claims.md) and [Chapter 58 §58.6](58_building_evals_from_scratch.md) give the tools; [Lakens (2022)](../paper/explainers/lakens_sample_size_2022.md) the framing.
- Which task distribution should the release suite represent? Continue in [Chapter 62](62_project_test_and_eval_suite_for_this_repo.md).
- How should clustered data and repeated research comparisons alter our inference? Continue in [Chapter 63](63_evaluating_research_claims.md).
- How does a judge's calibration change the interpretation of a gate? Return to [Chapter 42 §42.6](42_evaluation.md#426-chat-models-and-llm-as-judge), Chapter 16 §16.10 and [Chapter 59](59_evaluating_systems.md).

**Submit for critique.** Render the fixed prompt with your own files, then paste it into Claude or Codex together with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch61/log.md ABSTRACT=work/chapters/ch61/abstract.md \
  RESULTS=work/chapters/ch61/results.md RAW=work/chapters/ch61/ch58/gate.json \
  > work/chapters/ch61/critique_prompt.txt
```

Save the exact critique, then write an evidence-based response stating what you accept, what you dispute, and the next test ([`critique_prompt.md`](../code/research/critique_prompt.md) explains why to wait before answering). The supplied portfolio log leaves that critique pending rather than fabricating a mentor response.

## ✅ Check yourself

> **Mental model:** `question → explanation from memory → evidence check`. Replace recognition with reconstruction. Do now: answer before reading the italic text.

1. Why can a passing noninferiority gate fail to establish improvement? *Its lower bound can exceed the allowed negative margin while still lying below zero.*
2. Why pair by item ID and content hash? *Completion order can change, and an unchanged ID can conceal edited content. Both identity and meaning must match.*
3. What does zero observed flakiness establish? *Only that no failure occurred in the observed attempts; a finite sample still permits a positive underlying failure probability.*
4. Why does a deterministic greedy failure matter? *It shows that repeatability and correctness are distinct. Removing randomness can preserve the wrong behavior.*
5. Why can retry-until-pass corrupt an evaluation? *It selects favorable outcomes and hides first-attempt reliability, latency, and cost unless retries are the declared product policy.*
6. Does a large PSI prove quality degradation? *No. It describes a shift under selected bins and smoothing; task outcomes must establish quality effects.*
7. Why spend alpha across sequential looks? *Repeated opportunities to stop require controlling error over the entire procedure, not treating each look as the only analysis.*
8. What is missing from a score plus a model name? *Dataset and model identities, protocol, scorer, sampling and uncertainty policy, resource use, execution status, and per-item evidence.*

## Sources

Every page below was opened on 2026-12-08 unless its entry says otherwise. Chapter-internal evidence (run logs, receipts) is cited where it is used and is not repeated here.

**Primary sources**

1. PyTorch, [Reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html) (resolves to the 2.15 notes), accessed 2026-12-08. “Completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms”; deterministic operations are often slower. Used in §61.3.
2. GitHub, [Workflow syntax for GitHub Actions](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax), accessed 2026-12-08. “You must store workflow files in the `.github/workflows` directory of your repository”; `on`, `permissions`, `concurrency`. Used in §61.4.
3. EleutherAI, lm-evaluation-harness, [`docs/interface.md`](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md), accessed 2026-12-08. Used in §61.9.
4. Liang et al., [“Holistic Evaluation of Language Models”](https://arxiv.org/abs/2211.09110), accessed 2026-12-08 (abstract: scenarios; seven metrics). Used in §61.9.
5. UK AI Security Institute, [Inspect](https://inspect.aisi.org.uk/), accessed 2026-12-08. A task combines datasets, solvers and scorers. Used in §61.9.
6. OpenAI, [evals README](https://github.com/openai/evals), accessed 2026-12-08. “A framework for evaluating LLMs and LLM systems, and an open-source registry of benchmarks.” Used in §61.9.
7. Google, [BIG-bench README](https://github.com/google/BIG-bench), accessed 2026-12-08. A collaborative benchmark with more than 200 tasks. Used in §61.9.
8. OpenAI, [human-eval README](https://github.com/openai/human-eval), accessed 2026-12-08. “This program exists to run untrusted model-generated code”; the execution call ships commented out. Used in §61.9.
9. Zheng et al., [“Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena”](https://arxiv.org/abs/2306.05685), accessed 2026-12-08 (abstract: position, verbosity and self-enhancement biases; over 80% agreement for strong judges). Used in §61.9.
10. [Ragas documentation](https://docs.ragas.io/en/stable/), accessed 2026-12-08. Evaluation tooling for LLM applications. Used in §61.9.
11. Hypothesis project, [API reference: settings](https://hypothesis.readthedocs.io/en/latest/reference/api.html), accessed 2026-12-08. `max_examples` default 100; `deadline` default 200 ms (none on CI); `derandomize` seeds from a hash of the test function; `database=None` stores nothing; failing cases are shrunk to a minimal example. Used in §61.9.

**Secondary sources to expand with**

- Hoeffding (1963), “Probability inequalities for sums of bounded random variables” (JASA 58): the bound behind §61.2 and §61.7.
- Wilson (1927), “Probable inference, the law of succession, and statistical inference” (JASA 22): the interval in §61.3.
- Wasserman, *All of Statistics*, chapters 4 and 6, for concentration bounds and intervals; Howard et al., “Time-uniform, nonparametric, nonasymptotic confidence sequences” (Annals of Statistics 2021), for better sequential methods than the alpha-spending rule of §61.7.
- Luo et al., “An Empirical Analysis of Flaky Tests” (FSE 2014).
- Breck et al., “The ML Test Score” (IEEE Big Data 2017), and Sculley et al., “Hidden Technical Debt in Machine Learning Systems” (NeurIPS 2015), for production ML test practice.

**Unverified claims**

- GitHub's self-hosted-runner page and the Ruff, Black and ShellCheck integration pages linked in §61.4 were not re-opened in this pass, and `timeout-minutes` was beyond the part of the workflow-syntax page that was read: (unverified) today. The SWE-bench site loaded only its leaderboard header in this pass, and the promptfoo pages were not opened; the one-line descriptions of those two in the public-tools table are (unverified) here.

Previous: [Chapter 60: Testing ML code — unit, property, regression, training and inference tests ←](60_testing_ml_code.md)

Next: [Chapter 62: Project — the test and eval suite for this repository, built →](62_project_test_and_eval_suite_for_this_repo.md)
