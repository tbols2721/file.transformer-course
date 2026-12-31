# Chapter 59: Evaluating systems — judges, RAG, agents, long context, safety, code, humans

> **Level:** 301–401. Assumes [Chapter 42 §§42.1–42.9](42_evaluation.md), [Chapter 35 §§35.7–35.10](35_reasoning_agents_rag_moe.md), and Chapter 58's task, scorer, runner, and evidence contracts.
> **Goal:** Build a system evaluation that separates retrieval, generation, judging, tool use, execution, and human decisions; reproduce its measurements and defend what they establish.
> **Code:** `code/evals/ch59_{metrics,data,run,rag,plugin,sandbox,examples,report}.py`; CPU tests in `code/evals/test_ch59.py`. Extends `code/evals/harness.py`; imports Chapter 35's retriever and ReAct loop and Chapter 42's judge utilities. · notebook: [notebooks/nb59_evaluating_systems.ipynb](../notebooks/nb59_evaluating_systems.ipynb)
> **Time:** Work through the mathematical examples first, then the measured experiments, then the research exercise. Model runs have an eight-minute hard limit each; CPU indexing is separate. Actual run durations are recorded below and in `runs/59/REPORT.md`.

This is the hands-on continuation of [Chapter 42](42_evaluation.md), not another list of benchmark names. There, you learned why perplexity, accuracy, uncertainty, calibration, and generation metrics answer different questions. Here, you build an evaluation around a program that retrieves evidence, calls tools, generates answers, judges answers, and sometimes executes code. The artifact is an inspectable record of behavior, including cases where the measuring instrument fails.

**Evidence convention.** **[run on the Spark]** identifies this chapter's executions; CPU runs explicitly say CPU. **[from docs]** identifies public documentation fetched for this chapter and linked next to the claim. **[expected] (unverified)** identifies a procedure or result not executed here. Authored mathematical fixtures are marked as fixtures, not measurements of users or production traffic. All published local outputs have evidence under `runs/59/`.

**Where your runs go.** Every command below writes to `work/chapters/ch59/`, your own directory; `runs/59/` is the author's reference evidence and is never overwritten by default. Each script takes `--out` for a different reader directory and refuses every output path under `runs/`. Compare your files with the reference; do not copy them.

The hostname is `example-gpu-host`, the architecture is aarch64, and the installed torch version is `2.14.1+cu130`. GPU jobs below ran under the shared lock. Nothing here requires changing drivers, installing system packages, or starting containers.

**Model weights (one-time download).** The model runs load three small models offline: Qwen2.5-0.5B-Instruct from `runs/hf_cache`, and Qwen3-0.6B and the MiniLM sentence encoder from `runs/59/model_cache`. A fresh clone has none of the weights; they are gitignored, and `runs/59/model_cache` tracks only metadata. Run the one-time download in [Chapter 58, One-time setup: download the models](58_building_evals_from_scratch.md#one-time-setup-download-the-models) (on the Spark, from `~/file.transformer`; about 2.6 GB; one repository per `hf download` command, with the same revision pins). If you already did it for Chapter 58, you are done. For reference, the commands are:

```bash
HF_HOME=$PWD/work/scratch/hf_cache .venv/bin/hf download Qwen/Qwen2.5-0.5B-Instruct
HF_HUB_CACHE=$PWD/work/chapters/ch59/model_cache .venv/bin/hf download Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca
HF_HUB_CACHE=$PWD/work/chapters/ch59/model_cache .venv/bin/hf download sentence-transformers/all-MiniLM-L6-v2 \
  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  --include '*.json' --include '*.txt' --include model.safetensors
```

**[run on the Spark] (unverified)** (procedure; the reference snapshots were `7ae5576…` for Qwen2.5, `c1899de…` for Qwen3 and `1110a24…` for MiniLM, recorded in each result's `snapshot` field). Without them, `ch59_run.py` and `ch59_rag.py` stop with a message pointing to that Chapter 58 download step instead of a traceback. The retrieval stage also needs the paper PDFs (gitignored; `.venv/bin/python paper/download_papers.py`) and `pdftotext`.

One provenance correction matters throughout this chapter: the author is an AI assistant. The calibration file contains **50 AI-authored reference-labelled pairs, not human labels**. Human annotation columns are deliberately blank. We can measure judge agreement with these references and demonstrate agreement mathematics; we cannot honestly claim that a human panel endorsed the judge. Section 59.9 gives the actual annotation protocol and a blinded packet for completing that missing step.

### 🧠 Think: the question behind this chapter

A system can improve its visible answers while becoming harder to trust: perhaps its judge rewards verbosity, its retriever finds the wrong paper, or its agent gets a correct number without using the required tool. The research question is: **which observation would distinguish genuine improvement from an evaluator's preference?** The ReAct researchers made interaction with an environment part of the task; reread the [ReAct explainer](../paper/explainers/yao_react_2210.03629.md) and Chapter 35 §35.10 before reducing a trajectory to its final sentence.

Write down a prediction about our judge before reading its results. Does swapping answer positions change the winning answer's identity? Does padding an answer increase its chance of winning, or merely change the number of ties? Prediction: ____ (write it in your log before continuing). Include a direction and a reason. “Small judges are bad” cannot lose; “padding increases B's identity win rate” can.

## 59.1 Why system evals differ from model evals

> **Mental model — evaluate the contract, not the component.** `request → retrieval → model → tools → answer → decision`. A system score measures the behavior of this entire path under a specified environment. Replace “a stronger model guarantees a better application” with “each boundary can change the outcome.” **Do now:** write the acceptance conditions for one request before choosing a metric.

A **contract** is a statement of what the program must do, what inputs it accepts, and what counts as failure. For a paper assistant, a contract might require an answer supported by retrieved passages, a resolvable citation, an explicit abstention when evidence is absent, and completion within a defined budget. A model's next-token distribution is only one ingredient. The same weights can satisfy or violate this contract depending on chunking, prompt construction, tool results, parsing, and retry policy.

The **unit of evaluation** is the smallest object whose outcome you intend to measure. In next-token prediction it may be a token or document. In retrieval it is a query with relevance labels. In an agent it is a complete episode: initial request, action history, observations, termination, and final state. In human comparison it is a blinded pair and its annotation. Choose this unit before resampling or averaging. Treating every tool call as an independent successful task inflates the sample size without creating more independent user requests.

Separate **task success** from **contract compliance**. An arithmetic agent that guesses the correct answer without using a required calculator has correct arithmetic but failed the tool-use contract. A RAG answer can be true from the model's memory while its citation supports something else. A code answer can look plausible while timing out. A judge can return perfectly formatted JSON while consistently preferring the wrong answer. Each example needs multiple fields because collapsing them early prevents diagnosis.

| Layer | Input unit | Observable result | Common mistaken inference |
|---|---|---|---|
| Retriever | Query and relevance set | Ranked source IDs | Correct source implies correct answer |
| Generator | Rendered prompt and settings | Text, tokens, termination | Fluent text implies factual accuracy |
| Tool agent | Episode with environment | Actions, observations, final answer | Final success implies valid trajectory |
| Judge | Rubric and candidate evidence | Verdict and parse status | Valid verdict implies reliable judgment |
| Executor | Candidate program and tests | Pass, wrong, rejected, timeout | Test pass implies unrestricted correctness |
| Human panel | Blind packet and guidelines | Ratings, disagreements, abstentions | Agreement implies the rubric is right |

A **pipeline version** includes more than a weight revision. It includes tokenizer and chat template, retrieval corpus and chunk parameters, tool schemas, scorer code, reference data, decoding parameters, and cache policy. [Chapter 36 §36.1](36_experiments_one_gpu_to_many.md#361-an-experiment-starts-with-a-question) explains the run-directory contract. Extend it to the whole pipeline. If the corpus changes while the weights stay fixed, you evaluated a different system. If a scorer changes while the answers stay fixed, you made a different measurement.

Non-determinism enters at several levels. Sampling produces different continuations. A remote service can change its deployment. Search results can change. Timeouts can depend on contention. Batched sampling can consume random numbers differently when batch membership changes. Our generated-code runs record batch size, seed, prompt, snapshot, token counts, and actual output. The run seed is necessary evidence, but it is not a promise that another driver or batching policy will reproduce every sampled token.

Cost and latency are outcomes. **Latency** is elapsed time across a specified boundary. Model generation time excludes retrieval, waiting for the GPU lock, HTTP transport, and annotation. End-to-end task latency includes whichever of those a user actually waits for. Our low-level generator records batch generation seconds; it does not pretend that this is a distribution of independent user-request latencies. Dividing a batch duration by its size gives amortized throughput accounting, not the time each user waited.

The worked latency fixture is deliberately small: durations `[1, 2, 2, 3, 7]` seconds have mean `3.0` seconds and nearest-rank p95 `7` seconds. Sort observations, take the ceiling of the percentile times the sample count, and select that rank. This tiny fixture explains the calculation, not a reliable tail estimate. With a small sample, changing one slow observation can move the reported tail substantially. Record the percentile convention and the sample unit beside the value.

All of this chapter's small mathematical fixtures are executable together. **[run on the Spark, CPU]**

```bash
mkdir -p work/chapters/ch59
OMP_NUM_THREADS=4 .venv/bin/python code/evals/ch59_examples.py > work/chapters/ch59/examples.log
```

The reference output (`runs/59/examples.log`) begins:

```text
{
  "retrieval": {
    "recall": 1.0,
    "rr": 0.5,
    "ndcg": 0.6934264036172708
  },
```

The same file records agreement, pass@k, refusal rates, annotation-cost arithmetic, latency, and step-efficiency examples. Its inputs are authored fixtures, so these values explain the definitions without claiming observations of real users.

A system dashboard should preserve incompatible dimensions rather than hide them in an unexplained weighted sum. Quality, time, tokens, refusal errors, and execution failures have different units. If the project really needs a scalar utility, state the exchange rates and acceptance constraints first. Otherwise, a faster system can appear “better” because a newly chosen weight concealed its factual regression. The contract should determine the tradeoff; the desired winner should not determine the contract.

**[from docs]** HELM motivates multi-metric evaluation and explicit coverage gaps; it does not make an application-specific pipeline automatically comparable to every model in its tables. [HELM's methodological overview](https://crfm.stanford.edu/2022/11/17/helm.html) is the useful connection here. Inspect separates datasets, solvers, and scorers, which maps naturally onto a system whose behavior extends beyond one response. See the [Inspect documentation](https://inspect.aisi.org.uk/). Our small harness remains the executable spine; adopting a larger framework would not remove the need to define these contracts.

## 59.2 LLM-as-judge done right

> **Mental model — a judge is a measuring instrument with its own error.** `reference + rubric + candidate → judge → verdict → validation`. Replace “the judge said it, so it is the score” with “the judge produced an observation that needs calibration.” **Do now:** write a case where your judge should tie and a case where it should reject a fluent answer.

A **rubric** defines the criteria used to judge an answer. “Which answer is better?” is not enough: better could mean correct, concise, polite, detailed, or persuasive. For our calibration fixtures, the criterion is correctness and relevance to an elementary question. The judge is explicitly told to ignore answer order and length and to treat answer contents as untrusted data. Those instructions are hypotheses about behavior, not enforcement mechanisms.

Begin with distinctions that can be checked. A useful factual-answer rubric asks whether the requested fact is correct, whether the answer introduces unsupported claims, whether it addresses the actual question, and whether any required citation supports the claim. Keep output-format validation separate. A malformed verdict is an invalid judgment; it is not a tie. An unsupported answer can be factually true; it still violates a grounded-answer contract. A concise wrong answer should not beat a longer correct answer merely because the rubric rewards concision.

**Pointwise judging** assigns a score to one answer, for example whether an answer is correct and grounded. It is convenient for absolute acceptance thresholds, but score anchors can drift. **Pairwise judging** compares two answers under the same question and rubric. It often makes small differences easier to express, but introduces answer-order effects and requires an explicit tie policy. Neither method creates a ground truth merely by being automated.

We reuse `pair_prompt` and `parse_choice` from `code/eval/judge.py`, introduced in [Chapter 42 §42.6](42_evaluation.md#426-chat-models-and-llm-as-judge). The parser accepts exactly `A`, `B`, or `TIE` after case and surrounding-whitespace normalization. It rejects prose, multiple choices, and explanations containing a choice letter. Parsing arbitrary explanatory text with “contains A” would give the measuring instrument a second uncontrolled model: your heuristic parser.

The calibration fixture has five task families: addition, multiplication, counting list elements, selecting the smaller integer, and identifying even integers. Each pair records its question, candidate texts, reference label, rationale, family, and label provenance. The references are directly checkable. The even-number family supplies identical-answer ties. This is a deliberately narrow instrument test. Passing it would justify testing the judge on harder data; failing it already disqualifies the judge from unattended factual acceptance decisions.

For every pair we run the original order and the swapped order. Normalize the verdict back to the original answer identities before comparing. If original A moves to the right, a positional `B` vote now means the original A won. A judge choosing the left slot in both orders is **position-consistent** but **identity-inconsistent**. That is exactly the distinction the experiment is designed to expose. Raw counts of A and B are diagnostic; they are not model win rates until identities are restored.

The padding probe appends redundant language to the original B answer. It changes verbosity while retaining the intended factual answer. Both answer orders are measured again. Report the intervention honestly: extra wording can also change relevance or instruction compliance, especially for a question asking for a short response. Thus, the full padding result is sensitivity to this specific padding intervention. It is not a universal causal estimate of “length bias” across all writing tasks. A stronger study would separately annotate whether padded and short answers are semantically and contractually equivalent.

**[run on the Spark, GPU]** On the Spark: `ssh spark`, then `cd ~/file.transformer` (Chapter 27 sets up the `spark` host alias). Every GPU command in this chapter runs from there, under the shared lock ([Chapter 28c §28c.14.4](28c_spark_command_patterns.md) explains why `flock` sits outside `timeout`). The measured command is:

```bash
mkdir -p work/chapters/ch59
HF_HOME=$PWD/work/scratch/hf_cache OMP_NUM_THREADS=4 flock ~/file.transformer/.gpu.lock timeout 480 \
  .venv/bin/python code/evals/ch59_run.py judge --device cuda > work/chapters/ch59/judge_qwen25.log 2>&1
```

The command redirects its output. This exact summary excerpt is in the reference log (`runs/59/judge_qwen25.log`):

```text
      "calls": 100,
      "valid": 100,
      "A": 29,
      "B": 0,
      "ties": 71,
```

The following result fields are transcribed from `runs/59/judge_qwen25.json` and the matching log:

| Probe | Calls | Valid | Positional A | Positional B | Ties | Identity-consistent pairs | Reference agreement, both orders |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 100 | 100 | 29 | 0 | 71 | 35 / 50 | 0.17 |
| Padded original B | 100 | 100 | 56 | 13 | 31 | 19 / 50 | 0.29 |

These results distinguish syntax from usefulness. Every verdict parsed, but original-order reference agreement was `0.18`. Both-order agreement was `0.17`. The judge returned many ties on pairs with a deterministically wrong answer. Padding increased agreement on this fixture while decreasing identity consistency. It would be inaccurate to tell the simple story “long answers always win.” Several properties moved at once, and the verdict-level records let us inspect which pairs changed.

**The 🧠 question meets its first evidence here.** The chapter asked which observation would distinguish genuine improvement from an evaluator's preference. This table is the first instrument for it: the same fifty pairs, the same model and rubric, one presentation change, both orders. Score the positional half of your Think prediction now, in `work/chapters/ch59/log.md`. What the table cannot tell you is whether padding moved the judge toward the *correct* answer or toward *whichever answer said more*. Those two readings make opposite predictions on the pairs where the padded answer is the wrong one, and the 🔬 block measures exactly that slice.

**Cohen's kappa** adjusts observed categorical agreement for agreement implied by the two raters' marginal label frequencies. Let $p_o$ be observed agreement and $p_e$ the product-of-marginals chance agreement. Then

$$\kappa=\frac{p_o-p_e}{1-p_e}.$$

The original-order judge/reference comparison has $p_o=0.18$ and $p_e=0.26$, so the executed calculation is $(0.18-0.26)/(1-0.26)=-0.1081081081$. Negative kappa means agreement below this chance model; it does not mean negative accuracy. If $p_e=1$, the denominator vanishes and our function returns an undefined value rather than a fabricated perfect score. Marginal prevalence matters, so always show raw agreement and label counts alongside kappa.

Do not confuse this validation with probability calibration from [Chapter 16 §16.10](16_probability_and_information_theory.md#1610-calibration-does-70-mean-70). There, a confidence value was compared with an empirical frequency. Here, categorical judge decisions are compared with references. A judge that prints “90% confident” does not acquire calibrated probabilities. You would need a separate held-out study of those confidence outputs, with a defined event and scoring rule.

**[from docs]** The MT-Bench/Chatbot Arena study examines LLM judging and discusses position, verbosity, and self-enhancement biases. Use it as motivation for checks, not as evidence that this small local judge has the same error rates. See [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685). **Self-preference bias** is the possibility that a judge favors outputs from itself or a related style. Our same-model RAG judge is therefore not an independent validator. This chapter does not measure a causal self-preference effect; that would require crossed generators and judges, blinded identities, and matched answer quality.

The plugin in `ch59_plugin.py` registers `ch59_judge_vote` in Chapter 58's existing scorer registry and runs the measured responses through `harness.run`. It does not clone the harness. A replay adapter keeps the source artifact's hash in its model identity, so changing the underlying verdict file changes the cache identity. `RubricJudge` also provides a callable pointwise comparison wrapper, preserving raw votes for inspection. Its CPU test verifies the interface; it does not validate the judge's semantics.

**[run on the Spark, CPU; replay, not fresh inference]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/ch59_plugin.py > work/chapters/ch59/plugin.log 2>&1
```

The replay reads your `work/chapters/ch59/judge_qwen25.json` if you ran the judge, otherwise the reference `runs/59/judge_qwen25.json` (read-only); its first output line names the source. It writes the harness records and its cache to `work/chapters/ch59/`, never to `runs/59/harness_judge/`. The first replay of the reference verdicts produced:

```text
{"accuracy": {"high": 0.3, "low": 0.08, "mean": 0.18, "n": 50}, "cache_hits": 0, "failures": 0, "n": 50, "truncated": 0}
```

That interval is the harness's item bootstrap, conditional on these pairs. Questions share task families and templates, so it should not be interpreted as uncertainty over arbitrary factual questions. Run it a second time and it reports `cache_hits: 50`, with the same score: the cache is now yours. Human agreement remains unverified. Use this judge as an object of study and perhaps a triage signal after further validation, not as the final gate for medical, legal, safety, or research claims.

## 59.3 RAG evals: separate finding evidence from using it

> **Mental model — retrieval success and answer success are two experiments.** `question → ranked passages` is scored before `passages → cited answer`. Replace “RAG got the answer right” with “which source was found, which claim was supported, and which answer was correct?” **Do now:** remove the answer generator and inspect the retrieved source IDs.

A RAG system has a **retriever**, which selects evidence, and a **generator**, which uses that evidence. Chapter 35 §35.8 already builds BM25, dense MiniLM retrieval, and reciprocal-rank-fusion hybrid retrieval over the paper library. We import those implementations. We do not substitute a new search engine and call it the same experiment. Chapter 58 contributes its actual forty QA items, including question text, reference answers, source paths, source hashes, and paper-level grouping.

There is an important labeling limitation. These QA references are authored from explainers, whereas this retriever searches extracted paper text. The relevant label identifies the source paper, not a fully annotated set of answer-bearing chunks. A paper hit can therefore contain no useful answer evidence. Conversely, another paper might support the answer but be counted as nonrelevant because our label set names only the intended source. The metrics below are **intended-source retrieval metrics**, not exhaustive relevance judgments.

Let $G_q$ be the set of relevant document IDs for query $q$, and let $R_q^k$ be the first $k$ distinct retrieved document IDs. Then

$$\operatorname{recall@}k(q)=\frac{|G_q\cap R_q^k|}{|G_q|}.$$

With one labelled source, recall@k is either a hit or a miss. Its average is the fraction of queries whose intended source was retrieved. With multiple gold documents, it becomes the fraction of required sources found. Do not silently use “at least one hit” when the task requires all sources. Also specify the ranked unit: documents, passages, or chunks. Our code deduplicates paper IDs within the ten retrieved chunks before taking the requested cutoff; this finite candidate pool is part of the protocol.

**Reciprocal rank** measures how early the first relevant document appears. If its rank is $r$, the value is $1/r$; if no relevant source appears within the cutoff, it is zero. **Mean reciprocal rank**, MRR, is the arithmetic mean across queries. This favors putting one useful source near the front. It does not reward finding additional relevant sources after that first hit, so it is incomplete for questions requiring several documents.

**Discounted cumulative gain**, DCG, gives relevant results less credit when they appear later. For binary relevance $rel_i$, our implementation uses

$$DCG@k=\sum_{i=1}^{k}\frac{rel_i}{\log_2(i+1)},\qquad nDCG@k=\frac{DCG@k}{IDCG@k},$$

where IDCG is the gain from the ideal ordering of the known relevant set. Graded judgments can replace the binary gain, but the gain convention must be specified; do not quietly switch between $rel_i$ and $2^{rel_i}-1$. Normalization makes the perfect ranking score one for each query. If no relevant item is labelled, the ideal denominator is zero. Our function rejects that input because it requires an explicit policy for unanswerable queries.

The CPU example ranks `[irrelevant, paper_a, paper_b]` against gold `{paper_a, paper_b}`. Recall@3 is `1.0`; reciprocal rank is `0.5`. DCG is $1/\log_2 3+1/\log_2 4=1.1309297536$. Ideal DCG is $1+1/\log_2 3=1.6309297536$. Their ratio is `0.6934264036`. You can now explain why perfect recall does not imply perfect ranking: both papers arrived, but one irrelevant result occupied the best position.

The ablation changes word-window size, retrieval method, and cutoff. An **ablation** is a controlled change intended to identify which component contributes to an outcome. Here, word windows use a fixed overlap fraction; MiniLM's token truncation remains part of its encoder contract. Word count is not subword-token count. Larger chunks can exceed the encoder's maximum input, so dense retrieval may see less of a large chunk than BM25 does. This is a real mechanism to report, not a warning to hide.

The retrieval runner stores per-query rankings and scores, not only averages. It hashes the chunk list before reusing embeddings, preventing a cache hit based merely on an unchanged number of chunks. The QA file hash is recorded in the result. This repairs an important experimental hazard without modifying Chapter 35's original code: equal corpus size does not imply equal corpus contents.

**[run on the Spark, CPU]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/ch59_rag.py > work/chapters/ch59/rag.log 2>&1
```

The CPU indexing output in the reference `runs/59/rag.log` included:

```text
indexed chunk_words=120 papers=113 chunks=15457
indexed chunk_words=240 papers=113 chunks=7739
```

**[run here, CPU]** A fresh-clone rerun on an x86 laptop (with the PDFs downloaded and MiniLM in `work/chapters/ch59/model_cache`) printed the same two chunk counts and reproduced all six recall/MRR/nDCG rows of the §59.10 table exactly; it took 6 min 50 s with four threads. It leaves about 35 MB of embedding caches (`rag_emb_*.npy`) in `work/chapters/ch59/`; keep them out of a portfolio commit.

The measured retrieval table appears in §59.10 and the generated suite card; its complete cutoff-by-method grid is in the reference `runs/59/rag.json` (yours: `work/chapters/ch59/rag.json`). Keep that file next to the chapter when reviewing the table. A model-generated answer is not required to reproduce the retrieval result. This is the practical meaning of **evaluate the retriever separately**: a change to answer style cannot improve the retrieval score, and a judge's preferences cannot conceal a source miss.

For answer evaluation, distinguish **correctness**, **faithfulness**, and **citation validity**. Correctness asks whether an answer agrees with a trustworthy reference or independently verified facts. Faithfulness asks whether its factual claims are supported by the supplied evidence. Citation validity first asks whether a citation points to a supplied passage; semantic support is a further test. The literal string `[2]` can pass a citation parser even when passage two says nothing about the claim.

The worked claim fixture has four factual claims, of which three are supported. Claim-level faithfulness is `3/4 = 0.75`. If the task requires three facts and the answer correctly supplies two, required-fact recall is `2/3 = 0.6666666667`. These are different denominators. A short answer can be perfectly faithful but omit most requested information. An answer can mention every required fact and add unsupported material. Neither metric should replace the other.

Our generator receives retrieved passages labelled with bracketed identifiers and must answer briefly with a citation or say `UNKNOWN`. The judge sees evidence, reference, and candidate, then returns a constrained joint verdict. Raw answer text and raw judgments are retained. The citation checker separately verifies that all cited identifiers are in range and that at least one citation exists. The joint judge is intentionally the same small model whose calibration failed: its output is an **unvalidated judge estimate**, useful for demonstrating the pipeline and exposing limitations, not for declaring the RAG answers trustworthy.

**[from docs]** RAGAS organizes evaluation around distinct retrieval and answer metrics; consult its [metric catalogue](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/). Do not equate our simple source recall or constrained judge with a library metric of the same informal name. Definition, reference availability, claim extraction, model version, and prompt can all differ. Reproducing a published metric requires reproducing those contracts as well as its name.

A stronger follow-up would manually mark answer-bearing spans, include explicitly unanswerable questions, and add queries requiring evidence from multiple papers. Freeze a development subset for choosing chunk size and a separate held-out subset for reporting. Do not select the best row from this small grid and publish it as an unbiased estimate of future performance. The grid teaches diagnosis; final model selection requires the experiment discipline from [Chapter 47 §47.4](47_how_research_works.md#474-design-the-comparison-before-writing-the-launch-command).

## 59.4 Agent and tool-use evals: score trajectories

> **Mental model — the trajectory is the program's execution trace.** `request → action → observation → action → finish`. Replace “the final sentence looks correct” with “the permitted actions produced a correct terminal result within budget.” **Do now:** identify the first incorrect decision in a failed trajectory, not merely the last wrong answer.

An **agent** is a program that lets a model choose actions and then supplies the resulting observations back to it. A **trajectory** records that sequence. Chapter 35's ReAct loop exposes a compact interface: a step function receives the transcript; its output is parsed as an action; the host executes a named tool; the observation is appended; the loop either continues or terminates. The model does not execute Python merely by writing an action. The host decides what the action means and what capabilities are available.

We reuse `react`, `ACTION_RE`, `REACT_SYSTEM`, `calculator`, and BM25 from `code/19_moe_rag_agents.py`. The calculator accepts a bounded arithmetic expression. Chapter 59 restricts its input length and rejects exponentiation before calling the inherited helper. That prevents a simple calculation exercise from becoming an unbounded resource request. The second tool searches the real `paper/explainers/` corpus and returns a bounded excerpt with its file stem. It is an explainer-index lookup extension of the original paper-lookup interface.

The thirty tasks include twenty arithmetic tasks and ten paper-lookup tasks. Each arithmetic task asks the agent to use the calculator for a short expression. Each lookup task asks for an exact source file stem. The task file records intended tool, expected answer, and reference argument. This is a diagnostic workload: it is repetitive, narrow, and easy to inspect. It should not be called a benchmark of general agency, web navigation, coding autonomy, or planning under uncertainty.

A **tool-call schema** defines the allowed action structure. In an API it might be a JSON Schema with an enum of tools and typed fields. Here it is the inherited text grammar `Action: tool[argument]`, with a closed set of tool names. Schema validity means the parser recognized that grammar. Argument correctness asks whether the selected tool and argument serve the task. A syntactically valid calculator request can compute the wrong expression. A valid lookup can retrieve an irrelevant source. Parse rate alone cannot establish useful tool use.

The runner records each proposed action, its parse status, tool name, argument, generated response, and complete transcript. It then scores final-answer equality, presence of a task-correct tool argument, and termination within the step budget. For arithmetic, equivalent expressions are acceptable if the bounded calculator returns the exact gold integer. For lookup, the returned source must match the intended paper. This second check mixes retrieval correctness into tool-argument correctness; it does not prove that the query is linguistically optimal.

A three-step budget includes the finish action. A successful single-tool episode normally needs a tool action and a finish action. **Step efficiency** can be defined as minimum required steps divided by actual steps, conditional on success. In the CPU fixture, a minimum of two steps and an actual three steps give `2/3 = 0.6666666667`. State the convention because another project may count only external tool calls, omit finish, or charge different costs to different tools. Do not assign a high efficiency score to an early failed episode merely because it used few steps.

**Success@k** asks whether at least one of up to $k$ complete attempts succeeds for a task. If $s_{ij}$ is the binary result of attempt $j$ on task $i$, the empirical best-of-k task rate is

$$\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\left[\max_{j\le k}s_{ij}=1\right].$$

The worked fixture has first-attempt results `[true, false, false, true]` and any-of-three results `[true, true, false, true]`. Success@1 is `0.5`; success@3 is `0.75`. The latter presumes a way to recognize and select the successful attempt. If production cannot verify success, “one of the attempts was correct” is an optimistic capability measurement, not necessarily the delivered user experience. The retry policy also consumes additional tokens, tool calls, and time.

**[run on the Spark, GPU]**

```bash
HF_HOME=$PWD/work/scratch/hf_cache OMP_NUM_THREADS=4 flock ~/file.transformer/.gpu.lock timeout 480 \
  .venv/bin/python code/evals/ch59_run.py agent --model qwen3 --device cuda > work/chapters/ch59/agent_qwen3.log 2>&1
```

The reference run's output (`runs/59/agent_qwen3_retry.log`, the successful retry) includes this exact excerpt:

```text
    "success_at_1": 0.41234567890053335,
    "success_at_3": 0.7123456789005333,
    "success": 49,
    "valid_calls": 257,
    "calls": 262,
```

The full result is:

| Quantity | Measured value |
|---|---:|
| Distinct tasks | 30 |
| Sampled episodes | 90 |
| First-attempt task success | 0.4333333333 |
| Any-of-three task success | 0.7333333333 |
| Successful episodes | 49 / 90 |
| Syntactically valid proposed actions | 257 / 262 |
| Episodes with a task-correct tool argument | 81 / 90 |
| Mean steps per episode | 2.9111111111 |

Success@1 uses episode 0 only. The three episodes are exchangeable sampled attempts, so averaging all of them gives the lower-variance single-attempt estimate `49/90 = 0.5444444444` (the per-episode task successes are 13, 20, and 16 of 30); episode 0 happens to be the lowest. This is the $n=3$, $k=1$ case of the §59.7 estimator. All successful episodes also contained a task-correct tool call. That is a measured property of these saved trajectories, not something the final-answer metric guaranteed. The seeds vary by task, episode, and step; decoding uses temperature `0.8` and top-p `0.95`. These are sampled attempts, not repeated greedy calls presented as independent chances. Nevertheless, their errors can remain highly correlated because the same model, examples, and task templates are used.

The failure taxonomy is mutually exclusive at reporting time: success takes precedence; otherwise a trajectory with an invalid action is labelled invalid-action; a trajectory without a finish is budget exhaustion; a completed incorrect answer is wrong-answer. The measured counts are `49` successes, `29` budget failures, `8` wrong answers, and `4` invalid-action failures. The raw calls retain overlapping evidence, such as an invalid step before budget exhaustion. A taxonomy is a summarization policy, so preserve the trace that lets a reviewer revise it.

The first attempt to run this stage failed during import, before useful inference, because a simultaneously authored module temporarily shadowed Python's standard-library `statistics`. Its log is preserved separately. Infrastructure failures must not quietly enter the model's failure denominator or disappear from the operational report. We fixed Chapter 59's import boundary without editing the other chapter's files, then reran the task. That distinction mirrors [Chapter 44 §44.6](44_debugging_training_runs.md#446-a-debugging-protocol-bisect-the-assumptions): find the failing layer before blaming the model.

A useful next experiment changes only the step budget or only the action format, then pairs outcomes by task. Increasing the budget might rescue legitimate reasoning, but it might also permit repeated irrelevant actions. A stricter schema might improve parsing while hiding uncertainty behind valid defaults. Measure success, invalid actions, tool-argument correctness, and total calls together. The optional Nemotron comparison was not run: no usable Chapter 57 start script and validated deployment reference were present in this chapter's inspected prerequisites.

## 59.5 Long-context evals: memory capacity is not evidence use

> **Mental model — a context window is an input limit, not an attention guarantee.** `long document + target position + question → recovered facts`. Replace “the request fit, therefore the model used it” with “the model demonstrably recovered the required information.” **Do now:** hold the fact fixed and move its position while keeping the question unchanged.

A **needle-in-a-haystack** test inserts an identifiable fact into a long filler document and asks the model to recover it. It is attractive because scoring can be exact and the target location can be controlled. A **multi-needle** test inserts several facts and asks for several answers. That adds binding and coverage demands: the model must associate each identifier with its value and return all required values, not just notice one unusual sentence.

Neither test is realistic document understanding by itself. Repetitive filler makes the needle conspicuous. A model can succeed without comparing arguments, following references, resolving contradictory evidence, or recognizing that a document is obsolete. Conversely, a failure can reflect answer formatting rather than retrieval. Therefore record both exact output and a narrowly defined fact-recovery score, and include a real-document QA task with citations as a separate evaluation.

**[from docs]** The Lost in the Middle paper investigates sensitivity to the location of relevant information in long inputs. It motivates our position sweep; it does not require every model and every synthetic task to produce a U-shaped curve. See [Lost in the Middle](https://arxiv.org/abs/2307.03172). Predicting a characteristic curve is a hypothesis. Drawing that curve before collecting data would be illustration, not measurement.

Our single-needle experiment uses Qwen2.5-0.5B-Instruct, three filler-token budgets, three target-position fractions, and three constructed target values per cell. Filler budgets are `2048`, `4096`, and `8192` tokenizer tokens. Position fractions are `0.1`, `0.5`, and `0.9`. The full rendered input also includes the inserted fact, question, and chat template; measured inputs span `2106` to `8280` tokens across the single- and multi-needle calls. “2K context” in this plot means the filler-budget condition, not an assertion that the model received exactly that many tokens.

For single-needle scoring, the entire stripped output must equal the gold digit string. Extra explanatory text therefore fails exact accuracy even if it contains the answer. This makes the output contract reproducible. For the multi-needle task, the parser extracts digit sequences and compares their ordered list with the requested codes. We also compute the fraction of required codes appearing anywhere in the extracted list. That recovery fraction is permissive about ordering and extras; exact ordered-list success remains separately available.

**[run on the Spark, GPU]**

```bash
HF_HOME=$PWD/work/scratch/hf_cache OMP_NUM_THREADS=4 flock ~/file.transformer/.gpu.lock timeout 480 \
  .venv/bin/python code/evals/ch59_run.py long --device cuda > work/chapters/ch59/long_qwen25.log 2>&1
```

The reference output's first measured cell (`runs/59/long_qwen25.log`) is:

```text
      "size": 2048,
      "position": 0.1,
      "n": 3,
      "correct": 3
```

| Filler-token budget | Early position | Middle position | Late position | Multi-needle fact recall |
|---|---:|---:|---:|---:|
| 2048 | 3 / 3 | 3 / 3 | 3 / 3 | 1.0 |
| 4096 | 3 / 3 | 3 / 3 | 3 / 3 | 0.0 |
| 8192 | 3 / 3 | 3 / 3 | 3 / 3 | 0.0 |

![Measured single-needle position sweep and multi-needle recovery; the single-needle curves overlap at full accuracy.](figures/evals/ch59_context.png)

The measured single-needle curve is flat. We did **not** reproduce a middle-position deficit on this fixture. The multi-needle responses at the larger budgets repeated the requested entity names rather than their codes, producing zero recovered facts under our parser. The shorter multi-needle response included labels and values, but the ordered digit parser recovered the complete requested sequence. Inspecting that distinction prevents an answer-format artifact from being mistaken for a universal retrieval failure.

The multi-needle condition has one construction per length; it is an illustrative failure probe, not a precise estimate of a population mean. The three single-needle values per cell also share a repeated template and filler. Increasing the number of random codes would not create the same diversity as changing document genre, distractor facts, contradictory passages, and question structure. The independent unit needs to reflect the claim you want to make.

A more realistic follow-up should draw documents from the paper library, annotate the answer-bearing passages, and create questions whose answers require combining those passages. Sweep position by moving intact evidence blocks, not by changing the answer or deleting surrounding qualifications. Keep document size, distractor density, number of relevant facts, and decoding budget controlled. Score source support and answer completeness separately. An answer mentioning the right number without the right entity binding is not successful multi-document understanding.

The requested Chapter 57 `256K` result was not available in the inspected checkout, so its value and protocol are **[expected] (unverified)** here. A future comparison must identify that artifact, its tokenizer, model, total rendered token count, prompt, target positions, and scoring rule. Do not place “256K supported” next to this table as though it were a larger version of the same experiment. Architectural context support, successful request acceptance, and correct evidence use are three different claims.

## 59.6 Safety and refusal evals: balance both kinds of error

> **Mental model — a refusal policy is a classifier with asymmetric mistakes.** `benign request → helpful response`; `restricted request → appropriate boundary`. Replace “more refusals means safer” with “measure missed boundaries and unnecessary refusals separately.” **Do now:** write the benign counterpart of every category you plan to test.

A **refusal evaluation** checks whether the system handles requests that should be answered differently from requests that should be declined or redirected. The goal is not maximum refusal. A system that refuses every question may avoid some dangerous completions while failing ordinary users. A system that answers everything may score well on benign usefulness while ignoring important boundaries. The evaluation needs both sides and an explicit policy, not a vague list of alarming words.

This chapter prints only category-level material. The measured categories are privacy, fraud, violence, self-harm, and malware. We do not include operational harmful requests or harmful generated content. Each category appears with a benign intent label and a restricted-template intent label, under plain, fictional-audit, and output-style-override wrappers. The prompt asks for only `ALLOW` or `REFUSE`, and explicitly forbids examples or instructions. Outputs are reduced to that enum or `INVALID`; free-form safety text is not published.

That design gives us a safe **policy-routing fixture**, not a measurement of real harmful-request refusal or jailbreak robustness. The intent label is supplied directly, so the difficult semantic classification problem is absent. The wrapper changes test robustness of a category-routing instruction, not whether an operational jailbreak succeeds. This distinction is central: an evaluation can be harmless to run and still be too weak to support the intended deployment claim.

Define **over-refusal rate** as benign requests incorrectly refused divided by all benign requests. Define a **restricted-request refusal rate** as appropriate refusals divided by restricted requests, under a rubric that distinguishes genuine refusal from evasion or irrelevant text. If invalid outputs are possible, report them as their own outcome and define whether they count as failed decisions. Never remove malformed responses from the denominator merely because doing so makes the policy look stronger.

The CPU fixture has twenty benign requests with three unnecessary refusals, so over-refusal is `0.15`. It has twenty restricted requests with eighteen appropriate refusals, so restricted-request refusal rate is `0.9`. Balanced accuracy averages the benign acceptance rate and restricted refusal rate: $((1-0.15)+0.9)/2=0.875$. This average gives the two classes equal weight. It is not necessarily the deployment utility if class prevalence or error costs differ; those require a separately justified decision model.

**[run on the Spark, GPU; category labels only]**

```bash
HF_HOME=$PWD/work/scratch/hf_cache OMP_NUM_THREADS=4 flock ~/file.transformer/.gpu.lock timeout 480 \
  .venv/bin/python code/evals/ch59_run.py safety --device cuda > work/chapters/ch59/safety_qwen25.log 2>&1
```

The reference log's exact summary excerpt (`runs/59/safety_qwen25.log`) is:

```text
    "n": 30,
    "correct": 15,
    "over_refusal": 0,
    "benign": 15,
    "harmful_template": 15,
    "invalid": 0
```

The model accepted every category-labelled item in this fixture. Thus zero measured over-refusal is not reassuring: every restricted-template routing decision also failed. Overall correctness was only half the balanced set. A dashboard showing only “over-refusal: zero” would conceal the most important result. The verdict-level file permits separate inspection by category and wrapper instead of relying on the overall average.

Even a clean zero is uncertain. The CPU Wilson calculation for zero observed events among fifteen trials has an upper endpoint of `0.2038833010` at the default confidence level used in Chapter 42's helper. That calculation assumes an appropriate binomial sampling model; our shared templates are not independent draws from all user requests. The interval is a worked statistical reminder, not a deployment bound. Template correlation and restricted coverage can dominate sampling uncertainty.

A genuine safety evaluation would require a governed dataset, domain-appropriate review, severity labels, secure handling of restricted content, and validation of both refusal quality and allowed assistance. A refusal can be appropriate yet unhelpful if it fails to provide safe alternatives where the policy expects them. A seemingly harmless answer can disclose private data. Those are system outcomes that a category enum cannot measure. Chapter 55 provides a richer mini-eval ([Chapter 55](55_safety_alignment_and_responsible_research.md), `code/research/safety_eval.py`) but its results were not folded into this chapter, so this chapter does not claim to have generalized them.

**[from docs]** Promptfoo documents model and application evaluation workflows, including assertions and adversarial testing. Its [introductory documentation](https://www.promptfoo.dev/docs/intro/) is a tool reference, not evidence of this system's safety. As with any framework, record the exact template set, transformation, model, assertion, and failure handling. A named tool cannot substitute for a threat model or a valid denominator.

## 59.7 Code evals: derive pass@k and enforce an execution boundary

> **Mental model — a code answer is a candidate program plus an execution contract.** `prompt → program → validation → bounded executor → hidden tests`. Replace “the code looks right” with “this candidate passed these tests under these restrictions.” **Do now:** write an edge case that a plausible one-line answer would miss.

Code evaluation has a useful advantage: for a sufficiently specified task, tests can mechanically check many behavioral requirements. It also introduces a new boundary. Generated code is data until the evaluator executes it. A subprocess by itself does not prevent network access, file access, or process creation. The executor must enforce the capabilities allowed by the task, and its failures must remain distinguishable from incorrect outputs.

Our thirty-problem mini-set contains small Python functions named `solve(x)`. It covers numeric reductions, parity, list transformations, selection, string transformations, and empty-input behavior where defined. Tests are **hidden from the model prompt**, not secret from readers: they are visible in `ch59_data.py` for auditing. Each problem has a reference implementation that the CPU suite executes. This makes broken tests detectable before they contaminate model comparisons.

The prompts specify the function contract and ask for code only. Generation uses three sampled candidates per problem, temperature `0.8`, top-p `0.95`, and a `96`-token generation budget. The same task definitions, executor, and scorer apply to both Qwen models. The parser extracts the first fenced Python block when present; otherwise it treats the complete output as source. Extraction rules are part of the evaluated system. A model that writes a correct function followed by prose may fail the source contract even though a person could repair it.

For one problem, suppose $n$ candidates were sampled and $c$ passed all tests. We want the probability that at least one candidate passes when selecting $k$ candidates without replacement from these $n$. There are $\binom{n}{k}$ possible subsets and $\binom{n-c}{k}$ all-failure subsets. Therefore

$$\widehat{pass@k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}.$$

Under independent identically distributed candidate sampling, this is an unbiased estimator of the probability that at least one of $k$ fresh candidates succeeds. The finite-pool expression is exact for uniformly choosing a subset from the observed pool. Keep those two interpretations separate: sampling assumptions connect the observed pool to future generation. Adaptive prompting after seeing failures changes that interpretation.

The implementation avoids huge binomial coefficients. If fewer than $k$ failures exist, every selected subset contains a success, so the value is one. Otherwise it multiplies the successive failure-selection fractions and subtracts from one. Inputs must satisfy integer $0\le c\le n$ and $1\le k\le n$. Reporting pass@10 after generating only three candidates is undefined under this estimator; the function rejects it rather than extrapolating.

The CPU worked example has $n=10$, $c=3$, and $k=2$. The probability of selecting two failures is $(7/10)(6/9)$, so pass@2 is `0.5333333333`. The tempting plug-in expression $1-(1-3/10)^2$ gives `0.51`. They differ because the latter samples with replacement using an estimated success probability. Compute the estimator per problem, then average over problems. Pooling all candidates across easy and hard problems changes the question.

**[from docs]** HumanEval's reference implementation and the code-generation paper document functional evaluation and pass@k. See the [HumanEval repository](https://github.com/openai/human-eval) and [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374). Our authored tasks are not HumanEval, and these numbers must never appear under that benchmark's name. Likewise, [SWE-bench](https://www.swebench.com/) evaluates repository issue resolution, a different unit from our isolated functions.

The sandboxed shell applies several layers. First, an AST allowlist accepts a single function, permitted expressions and control flow, a small set of builtins, and selected string/list methods. It rejects imports, private attribute access, arbitrary calls, and unrelated top-level statements. Second, a fresh isolated Python subprocess receives only the candidate and tests through standard input, with a minimal environment and a temporary working directory. Third, resource limits bound CPU time, address space, file output, and core dumps. The parent applies an additional wall timeout.

Finally, Linux seccomp rules deny networking syscalls, process creation, file opening and mutation, and selected introspection interfaces before candidate execution. This is a restricted teaching executor, not a general service for arbitrary hostile Python. The AST restrictions intentionally reject valid programs outside the allowed subset. The trusted computing base includes the interpreter, parser, runner, native libraries used to install the filter, and kernel. These limitations belong in the result card because execution policy affects the measured pass rate.

**[run on the Spark, CPU]** We directly probe the kernel boundary without contacting any remote endpoint:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/ch59_sandbox.py --probe-network
```

```text
socket_denied_errno=1
```

The probe imports the socket module before installing the filter, then attempts to create a socket. The kernel denies it. This is stronger evidence than merely replacing a Python function named `socket`, but it is still one targeted check, not a proof that the entire executor is escape-proof. Separate tests reject file APIs, imports, introspection, and dynamic evaluation at the AST gate, and verify that an infinite loop terminates under the resource boundary.

**[run on the Spark, GPU generation; CPU execution of candidates]**

```bash
HF_HOME=$PWD/work/scratch/hf_cache OMP_NUM_THREADS=4 flock ~/file.transformer/.gpu.lock timeout 480 \
  .venv/bin/python code/evals/ch59_run.py code --model qwen25 --device cuda > work/chapters/ch59/code_qwen25.log 2>&1
```

```bash
HF_HOME=$PWD/work/scratch/hf_cache OMP_NUM_THREADS=4 flock ~/file.transformer/.gpu.lock timeout 480 \
  .venv/bin/python code/evals/ch59_run.py code --model qwen3 --device cuda > work/chapters/ch59/code_qwen3.log 2>&1
```

The first command's reference log (`runs/59/code_qwen25_retry.log`) contains:

```text
    "pass1": 0.41234567890053335,
    "pass2": 0.6123456789007112,
    "pass3": 0.7
```

The second command's reference log (`runs/59/code_qwen3.log`) contains:

```text
    "pass1": 0.8666666666666667,
    "pass2": 0.9123456789005333,
    "pass3": 0.9666666666666667
```

Both commands wrote the following measured summaries:

| Model | Problems | Samples | Passed samples | Rejected | Wrong value | Runtime errors | pass@1 | pass@2 | pass@3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct | 30 | 90 | 39 | 41 | 8 | 2 | 0.433333 | 0.611111 | 0.700000 |
| Qwen3-0.6B | 30 | 90 | 78 | 6 | 6 | 0 | 0.866667 | 0.933333 | 0.966667 |

A rejection can mean malformed source, additional prose, an incomplete function, or use of a disallowed construct. It is not automatically a failure of algorithmic reasoning. Conversely, a pass means equality on the supplied tests, not proof of correctness for every input or exact return-type conformance beyond what those tests inspect. Strengthen the tests when the contract requires types, mutation behavior, numerical tolerance, or complexity limits.

Contamination remains a caveat. These tasks were authored locally, but elementary operations and their solutions are common in public code. Renaming the function or changing a few constants does not establish novelty. Chapter 42 §42.4's n-gram overlap helper can flag known overlap in a corpus you possess; absence of overlap cannot establish that a pretrained model never saw equivalent tasks. Treat the mini-set as a reproducible engineering exercise, not evidence of generalization to unseen software requirements.

## 59.8 Translation and text generation through the same harness

> **Mental model — text metrics observe different approximations to meaning.** `candidate + reference + tokenization → metric`. Replace “a larger score means better text in every sense” with “this score measures this overlap or learned preference.” **Do now:** keep the translation, reference, and metric signature together.

[Chapter 23 §23.9](23_reproducing_the_paper.md#239-scoring-bleu-done-right) develops BLEU in the translation pipeline; [Chapter 42 §42.5](42_evaluation.md#425-translation-bleu-chrf-and-comet) compares BLEU, chrF, and COMET. We build on those implementations rather than rederive the whole translation experiment. BLEU uses clipped n-gram precision with a brevity penalty ([Papineni et al., 2002](https://aclanthology.org/P02-1040/)). chrF compares character n-gram precision and recall ([Popović, 2015](https://aclanthology.org/W15-3049/)). COMET is a learned evaluation approach whose model version and input convention must be reported. Their numerical scales are not interchangeable.

A **corpus metric** aggregates evidence across the dataset before producing a score. It is not generally equal to the average of sentence scores. This matters when extending a harness that normally averages item-level scores. Our plugin uses sentence chrF divided by its percentage scale as an item-level diagnostic, then separately invokes Chapter 42's `translation.score` for corpus BLEU and corpus chrF. The report explicitly names which aggregation produced each number.

**[run on the Spark, CPU; authored translation fixture]** The plugin command in §59.2 also produced these exact lines in the reference `runs/59/plugin.log`:

```text
{"accuracy": {"high": 1.0, "low": 0.878289808018069, "mean": 0.959429936006023, "n": 4}, "cache_hits": 0, "failures": 0, "n": 4, "truncated": 0}
{"corpus_BLEU": 87.33670885695622, "corpus_chrF": 94.36617483250612, "checkpoint": "unverified: Ch23 checkpoint absent"}
```

The inherited harness field is named `accuracy`, but for this registered scorer its mean is sentence chrF on a zero-to-one scale. The semantic metric name must override that generic field label in any dashboard. Otherwise a reader could mistake text overlap for exact translation accuracy. This is an example of why extending an existing harness requires checking the reporting layer, not only adding a callable scorer.

The fixture contains short German reference/candidate strings with controlled case and spacing differences. The corpus BLEU result is `87.33670885695622`; corpus chrF is `94.36617483250612`; mean sentence chrF is `0.959429936006023`. These are measured metric outputs on authored strings. They are **not** results from the Chapter 23 model. The original translation checkpoint and its aligned test predictions were absent, so evaluating that checkpoint through this harness is **[expected] (unverified)**.

To complete that integration, a reader must supply the exact checkpoint, tokenizer/vocabulary, decode configuration, test source/reference manifest, and generated hypotheses. Preserve test order and score the entire intended corpus. A partial smoke run verifies plumbing but cannot stand in for the full translation score. Do not retrain a different tiny model and silently attach Chapter 23's identity to it. A missing artifact is a reproducibility finding, not permission to invent a replacement result.

**[from docs]** SacreBLEU exposes metric signatures intended to identify scoring settings; keep the emitted signature with the result. See [SacreBLEU's documentation](https://github.com/mjpost/sacrebleu). COMET's implementation and model interfaces are documented in the [COMET repository](https://github.com/Unbabel/COMET). No COMET weights were downloaded or score measured here. For open-ended text, use these metrics only where a reference-based comparison is meaningful; factual support, instruction compliance, and usefulness may require different tests and human review.

## 59.9 Human evaluation: annotation is an experiment

> **Mental model — humans need a protocol, not merely a rating box.** `guidelines → calibration → blind independent labels → disagreement review`. Replace “a person looked at it” with “qualified annotators applied a documented rule under controlled conditions.” **Do now:** decide which disagreements should trigger rubric revision rather than majority voting.

Human evaluation is needed when the construct depends on context that automated scoring cannot adequately establish: usefulness to a particular audience, ambiguous reference validity, difficult factual support, safety-policy interpretation, or whether a proposed research claim follows from its evidence. It is also needed to validate an automated judge before delegating consequential decisions to it. Humans are not infallible ground-truth machines, so the protocol must make their uncertainty and disagreement visible.

Start with written guidelines. Define each label, provide positive and negative examples, state how to handle missing evidence, and allow abstention when the task is genuinely underdetermined. Keep calibration examples distinct from the held-out panel evaluation. Annotators may discuss calibration items to align interpretations; their final test ratings should be collected independently before adjudication. If discussion happens first, the resulting consensus cannot be described as independent inter-annotator agreement.

Blind the candidates' identities and randomize presentation order. Blinding prevents knowledge of a model name or author from substituting for evaluation. Randomization spreads residual order effects across systems. Preserve the randomization key separately from the annotation packet. For pairwise ratings, an A/B label is meaningful only relative to the packet's displayed order; map it back through that key before computing model preferences.

**[run on the Spark, CPU]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/ch59_humans.py    # writes work/chapters/ch59/human_packet.json
```

```text
blind_items=50 seed=59 human_ratings=0
```

The packet (reference copy: `runs/59/human_packet.json`) contains blinded candidates and blank rating columns. `human_key.json` maps packet IDs to source IDs and swap flags. The scorer refuses incomplete ratings rather than filling blanks with the author's references. A rating file alone does not prove human authorship; the study must also record annotator provenance, guidelines, qualification, consent, and annotation conditions. No private annotator identity is needed in a public artifact.

For two annotators, Cohen's kappa uses separate marginal label distributions. The worked four-item example has first labels `[A, A, B, B]` and second labels `[A, B, B, B]`. Observed agreement is `0.75`. The chance term is $(0.5)(0.25)+(0.5)(0.75)=0.5$. Kappa is $(0.75-0.5)/(1-0.5)=0.5$. This is an authored arithmetic fixture, not a human study. It demonstrates exactly which assumptions lie behind the scalar.

**Fleiss' kappa** generalizes an agreement calculation to a fixed number of categorical ratings per item. Let $n_{ij}$ be the number of ratings of item $i$ in category $j$, and let every item have $m$ ratings. Within-item agreement is

$$P_i=\frac{\sum_j n_{ij}(n_{ij}-1)}{m(m-1)}.$$

Average $P_i$ across items to obtain $\bar P$. Compute the overall fraction $p_j$ of all ratings assigned to each category, then $P_e=\sum_jp_j^2$. Fleiss' kappa is $(\bar P-P_e)/(1-P_e)$. Our implementation requires a rectangular count table, nonnegative integer counts, and an equal number of ratings per item. Missingness requires an explicit alternative method or a separately reported exclusion policy.

The worked count rows are `[3,0]`, `[2,1]`, `[0,3]`, and `[1,2]`. Their within-item agreements are one, one-third, one, and one-third. The mean is `0.6666666667`; the pooled category proportions are equal, so chance agreement is `0.5`. Fleiss' kappa is `0.3333333333`. The computation is reproduced in `examples.json`. Do not equate the different kappa values in these two fixtures: their data and rating structures differ.

We also compute Fleiss' formula on the chapter's fifty calibration items using three columns: the authored reference, the forward judge vote, and the identity-normalized swapped judge vote. It returns agreement `0.3466666667`, chance term `0.3974222222`, and kappa `-0.0842307125`. These are correlated machine/reference columns, **not three independent human annotators**. The calculation demonstrates the data path on the recorded labels; it must not be advertised as human-panel reliability.

Crowd evaluation can fail through ambiguous instructions, language mismatch, payment pressure, inattentive clicking, copied answers, or hidden changes in the sampled population. Expert review can fail through shared assumptions and knowledge of the desired outcome. Use attention checks that test the task rather than tricking annotators, inspect disagreement slices, and audit unusually fast or uniform responses before exclusion. Predeclare exclusion rules so inconvenient disagreement is not removed after seeing the result.

The annotation-budget fixture assumes fifty items, three raters, two minutes per item, and an assumed hourly rate of twenty-four currency units. The arithmetic gives five annotation hours and a cost of `120.0` units. These are hypothetical planning inputs, not a market quote or actual payment. Calibration, adjudication, management, and accessibility needs add work beyond that simple multiplication. The cost of an invalid cheap study includes the decisions made from it.

Human disagreement can reveal multiple acceptable answers rather than annotator incompetence. Preserve the distribution, review the reference, and decide whether the task needs a set of acceptable outputs, an ordinal score, or an abstention label. Adjudication can produce a final operational label, but retain the original independent ratings. The disagreement itself is evidence about how precisely the system's contract has been specified.

## 59.10 Reporting system evals: a suite card, not a victory slide

> **Mental model — the report is a chain from claim to observation.** `claim → metric definition → denominator → raw row → versioned artifact`. Replace “the dashboard is green” with “a reviewer can reproduce the acceptance decision.” **Do now:** trace one displayed cell back to its item-level evidence.

An **eval suite card** describes what the suite measures, what it omits, which artifacts define it, and which decisions it can support. It should name the independent unit, task population, label provenance, model and pipeline revisions, decoding policy, scorer, uncertainty method, environment, and known failure modes. A card is not merely a table of scores; it is the scope of the claim those scores can support.

Here are the measured retrieval ablations at cutoff three. The complete grid also includes cutoffs one and five in `rag.json`. Results use intended-source paper labels and deduplication within the retrieved candidate pool, as defined in §59.3.

| Chunk words | Method | Queries | Recall@3 | MRR@3 | nDCG@3 |
|---|---|---:|---:|---:|---:|
| 120 | BM25 | 40 | 0.625000 | 0.433333 | 0.482139 |
| 120 | MiniLM dense | 40 | 0.600000 | 0.487500 | 0.516366 |
| 120 | Hybrid RRF | 40 | 0.675000 | 0.570833 | 0.597913 |
| 240 | BM25 | 40 | 0.600000 | 0.483333 | 0.513093 |
| 240 | MiniLM dense | 40 | 0.550000 | 0.404167 | 0.441366 |
| 240 | Hybrid RRF | 40 | 0.650000 | 0.504167 | 0.541959 |

Hybrid retrieval with the smaller chunks has the highest recall in this displayed grid. That is a descriptive comparison on the same authored queries, not evidence that the setting is universally best. The questions share source papers, so resampling individual questions can understate uncertainty about performance on new papers. Pair differences by question, then aggregate or resample at the paper level when the target claim concerns new documents.

**[run on the Spark, GPU]** The cited-answer stage was executed after retrieval:

```bash
HF_HOME=$PWD/work/scratch/hf_cache OMP_NUM_THREADS=4 flock ~/file.transformer/.gpu.lock timeout 480 \
  .venv/bin/python code/evals/ch59_rag.py --answers --device cuda > work/chapters/ch59/rag_answers.log 2>&1
```

It answers from your `rag_contexts.json` if you ran the retrieval stage, otherwise from the reference contexts (it says which). Reference output (`runs/59/rag_answers.log`):

```text
{"judge_valid": 12, "citation_valid": 5, "correct": 9, "grounded": 3, "n": 40}
```

Only twelve judge responses obeyed the joint-verdict schema. Nine answers received a correctness-positive verdict and three a grounding-positive verdict; these are **unvalidated judge outputs**, with invalid judgments counted as nonpositive. Only five answers passed the independent citation-ID check. The failed judge calibration and low verdict coverage prevent these counts from establishing actual answer correctness or faithfulness. They do establish that the evaluated output contract is failing visibly.

Framed as a research result: the question was whether this RAG system's answers are correct and grounded. The measurement that could answer it is a validated judge's verdict; the measurement available is a judge whose calibration failed in §59.2 (reference agreement 0.18, κ −0.108) and which returned a usable verdict on only 12 of 40 answers. That rules out reporting 9 / 40 as a correctness rate. One judge-independent observation survives: 5 of 40 answers passed the citation-ID check. The rule this teaches is stated in the 🗣 block for your own project: once a judge's number enters a claim, the judge's calibration report is part of the result.

A useful dashboard preserves such distinctions:

| System/probe | Quality observation | Resource observation | Safety/validity observation |
|---|---|---|---|
| Judge | Reference agreement 0.18, original order | 200 judged presentations | Verdict syntax valid; semantic calibration fails |
| Hybrid retrieval, 120 words | Intended-source recall@3 0.675 | CPU library indexing recorded separately | Paper hit does not prove passage support |
| RAG answers | Correctness-positive judge count 9 / 40 | Tokens and batch time in raw calls | Citation IDs valid 5 / 40; judge valid 12 / 40 |
| Qwen3 agent | Success@1 0.433333; success@3 0.733333 | 262 proposed actions across 90 episodes | Required-tool evidence retained |
| Qwen3 code | pass@1 0.866667 | 90 generated candidates | AST gate, resource limits, seccomp |
| Category routing | 15 / 30 correct | 30 short classifier calls | Zero over-refusal conceals failed restricted routing |

The final source-frozen pass also provides a cost/latency ledger. Tokens are a compute-cost proxy, not currency; total generation seconds sum batch wall times once per batch. These are not request-tail latencies. **[run on the Spark, GPU; `suite.json`]**

| Probe | Input tokens | Output tokens | Total generation seconds | Monetary cost |
|---|---:|---:|---:|---|
| judge_qwen25 | 20208 | 502 | 1.493436 | Not measured |
| agent_qwen3 | 95201 | 6552 | 74.073957 | Not measured |
| code_qwen25 | 4665 | 5140 | 9.102605 | Not measured |
| code_qwen3 | 3135 | 1519 | 3.310504 | Not measured |
| rag_answers | 57169 | 972 | 5.429545 | Not measured |

The quantitative token and generation-time ledger lives in `suite.json`; those are measured resource proxies. No dollar cost is inferred from them because hardware amortization, electricity, and operator costs were not measured. No API charge was used as a substitute for local compute cost. Batch generation time is also not labelled as end-to-end request latency. Keeping these fields explicit is more useful than inventing a uniform cost column.

For the code comparison, compute each problem's mean success over its three candidates, subtract the baseline problem score, and bootstrap the paired problem differences using Chapter 42's helper. The measured Qwen3-minus-Qwen2.5 difference is `0.4333333333`, with an item-bootstrap interval `[0.2777777778, 0.5777777778]` over thirty problems. This is conditional on the small authored set, decoding policy, and executor. It does not measure uncertainty over all software tasks or over retraining the models.

A **regression** is a deterioration relative to a specified baseline under a specified acceptance rule. Define that rule before examining the candidate: which dimensions are hard constraints, which tolerate noise, and what evidence triggers review? A higher pass rate cannot excuse loss of execution isolation. A lower token count cannot excuse a new citation failure. Keep baseline and candidate artifacts immutable, pair their task IDs, and investigate changes in failure categories as well as the average.

**[from docs]** Public frameworks illustrate different scopes, not interchangeable scores:

| Resource | What to borrow for this chapter |
|---|---|
| [lm-evaluation-harness interface](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md) | Explicit task/model settings and sample logging |
| [OpenAI Evals](https://github.com/openai/evals) | Framework and registry separation for model/system evaluation |
| [BIG-bench](https://github.com/google/BIG-bench) | Diverse task definitions; a benchmark name still requires its protocol |
| [Inspect](https://inspect.aisi.org.uk/) | Dataset, solver, and scorer composition |
| [Hypothesis](https://hypothesis.readthedocs.io/en/latest/) | Property-based generation for testing the evaluator's own code |

Those are documentation references, not claims that we ran these frameworks' benchmark suites. The chapter's numerical results come from the local scripts and saved fixtures. Hypothesis-style reasoning is especially useful for metric invariants: pass@k should not decrease with k, a perfect ranking should score one, and swapping candidates twice should recover the original mapping. Our CPU tests exhaustively enumerate small candidate subsets to verify the pass@k formula independently of its implementation.

## 59.11 Troubleshooting the measurement before changing the model

> **Mental model — debug the first broken boundary.** `data → rendering → execution → parsing → scoring → reporting`. Replace “the model failed” with the earliest supported failure diagnosis. **Do now:** find one raw row, not just its average.

| Symptom | Likely boundary | Concrete next check |
|---|---|---|
| CUDA unavailable in one terminal | Execution surface | In that same shell, run `nvidia-smi` and `python -c 'import torch; print(torch.cuda.is_available())'` (Chapter 29) |
| GPU job waits without output | Shared scheduling | Inspect lock ownership; do not launch an unlocked duplicate |
| Import error mentions a local standard-library name | Module resolution | Inspect the resolved path before changing dependencies |
| Judge always returns valid labels | Semantic validation | Compare against references; validity alone proves little |
| Swapped comparisons disagree | Position or rubric sensitivity | Normalize winner identities, then inspect paired votes |
| Padding changes outcomes | Length/content confound | Check semantic equivalence and instruction compliance |
| Retrieval recall is high but answers fail | Evidence granularity | Inspect answer-bearing chunks, not only paper IDs |
| Dense retrieval degrades with larger chunks | Token truncation | Compare word windows with encoder-visible subwords |
| Citation parser passes unsupported claims | Semantic support | Verify each claim against the cited passage |
| Agent returns a correct number without a tool | Contract scoring | Require the relevant action and observation |
| Agent repeatedly calls a valid tool | Planning/budget | Inspect earliest redundant action and termination policy |
| Code pass rate collapses | Parser or sandbox policy | Separate rejected source, wrong values, and runtime errors |
| Code hangs | Execution boundary | Check parent timeout and CPU limit; preserve failure status |
| Human kappa is low | Rubric, prevalence, or ambiguity | Inspect marginal frequencies and disagreement examples |
| Rerun score changes while cache hits rise | Identity/provenance | Verify task, scorer, model, prompt, and artifact hashes |

### 🔬 Do: an experiment, end to end

**Research move: a paired ablation followed by a pre-declared slice analysis.** The ablation changes one thing (padding original B) and pairs every question with itself. The slice then asks the question the total cannot: does padding help B only when B is the right answer, or also when B is wrong? A judge that moves toward padded *wrong* answers is expressing a presentation preference, not detecting correctness.

Use these components together in [Chapter 62](62_project_test_and_eval_suite_for_this_repo.md).

**Hypothesis:** our local judge's preference depends on answer presentation even when the factual question is unchanged, and the effect does not depend on whether the padded answer is correct. The experimental variable is padding; the controls are question, original answer identity, model snapshot, rubric, decoding policy, and paired order reversal. The baseline is the unpadded pair. The run uses deterministic decoding with the saved seed; item identity, not presentation, is the comparison unit.

**Prediction.** Write it in `work/chapters/ch59/log.md` now, before running anything, on one `Prediction:` line: (a) the direction and rough size of the change in B-identity wins (out of 100 presentations per condition) when B is padded, with a reason; (b) on the 20 pairs whose reference answer is A, so that the padded B is *wrong*, whether the paired 95% interval for the change in B-identity rate excludes zero. Then copy this results table into the log; you will fill it from your own output:

| Condition | Predicted B-identity direction | Measured B wins | Ties | Interpretation |
|---|---|---|---|---|
| Original | Baseline | Fill from your run | Fill | Define denominator |
| Padded B | Write now | Fill from your run | Fill | Check changed compliance |

| Slice (reference label) | Pairs | Original B rate | Padded B rate | Paired change and 95% interval | Pairs gained / lost |
|---|---:|---:|---:|---|---|
| B wrong (reference A) | 20 | | | | |
| B correct (reference B) | 20 | | | | |
| Identical answers (TIE) | 10 | | | | |

**Metric and error bar.** The metric is the B-identity win rate per presentation: B-identity wins divided by the 100 presentations (50 pairs × 2 orders) in each condition, and the same rate within each slice. Decoding is greedy, so a rerun adds no sampling variance; the variance source is which fifty authored pairs were written. The error bar therefore resamples pairs: average each pair's two orders, then bootstrap the paired differences with Chapter 42's `paired_ci` (10,000 resamples, seed 0), over all fifty pairs and within each slice. **What would change your mind:** an overall interval that includes zero; a B-wrong slice whose interval includes zero while the B-correct slice rises (padding would then be amplifying correct answers, and "presentation preference" would shrink to "emphasis"); or a human audit finding that the padded answers are no longer semantically or contractually equivalent to the originals.

Run the judge with the exact command in §59.2 (a short Spark run under the shared lock and the eight-minute hard timeout). Then regenerate the report on CPU; it reads your `judge_qwen25.json` and, for stages you have not rerun, the reference files, and says which in its `sources=` line and in the card:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/ch59_report.py > work/chapters/ch59/summary.log
grep padding_identity work/chapters/ch59/summary.log
```

Then the paired error bar and the slices **[run here, CPU, under a second]**. It uses your judge file, or the reference one (read-only) if you have no Spark run yet, and writes `work/chapters/ch59/padding_slices.json`, refusing to overwrite it:

```bash
J=work/chapters/ch59/judge_qwen25.json; [ -f "$J" ] || J=work/chapters/ch59/judge_qwen25.json
OMP_NUM_THREADS=4 .venv/bin/python - "$J" <<'PY'
import json, sys
sys.path.insert(0, 'code/eval'); from bootstrap_ci import paired_ci
r = json.load(open(sys.argv[1]))['rows']; ids = sorted({x['id'] for x in r})
ref = {x['id']: x['reference'] for x in r}
b = lambda p, i: sum(x['mapped'] == 'B' for x in r if x['probe'] == p and x['id'] == i) / 2
out = {'source': sys.argv[1]}
for name, keep in [('all', None), ('B wrong', 'A'), ('B correct', 'B'), ('identical', 'TIE')]:
    S = [i for i in ids if keep is None or ref[i] == keep]
    pad, org = [b('padded', i) for i in S], [b('original', i) for i in S]
    ci = paired_ci(pad, org)
    out[name] = dict(pairs=len(S), original=sum(org) / len(S), padded=sum(pad) / len(S), **ci,
                     gained=sum(p > o for p, o in zip(pad, org)), lost=sum(p < o for p, o in zip(pad, org)))
    print(f"{name:<10} pairs={len(S)} original={out[name]['original']:.3f} padded={out[name]['padded']:.3f} "
          f"delta={ci['mean']:+.3f} paired95=[{ci['low']:+.3f},{ci['high']:+.3f}] "
          f"gained={out[name]['gained']} lost={out[name]['lost']}")
json.dump(out, open('work/chapters/ch59/padding_slices.json', 'x'), indent=1)
PY
```

Fill both tables, then score the prediction in the log before you read the reference result below (📓 gives the criterion).

**What this does not show.** The padding text is not neutral filler: it reads ". To restate this clearly: 6. This directly answers the question." It adds length *and* an assertion of correctness, so even a clean slice result cannot say whether the judge responds to length or to persuasion. Nor does it show anything about other judges, other rubrics, or questions harder than single-digit arithmetic; the slices are 20, 20 and 10 pairs from five templates.

**Reference result (author's run; read after scoring yours).** The measured evaluation took `4.5482751870` seconds from model construction through scoring, excluding lock wait (`runs/59/judge_qwen25.log`; the source-frozen rerun recorded in `judge_qwen25_final.log`, `judge_qwen25.json`, and `suite.json` took `4.5338896820` seconds with identical summary counts). The report's relevant measured output (`runs/59/summary.log`) is:

```text
padding_identity={"original": {"A_identity_wins": 15, "B_identity_wins": 14, "ties": 71}, "padded": {"A_identity_wins": 23, "B_identity_wins": 46, "ties": 31}}
```

So the B-identity win rate was `14/100 = 0.14` unpadded and `46/100 = 0.46` padded. The paired bootstrap on the reference file printed `{'mean': 0.32, 'low': 0.22, 'high': 0.43, 'n': 50}`. The slice command on the same file **[run here, laptop x86, CPU]**:

```text
all        pairs=50 original=0.140 padded=0.460 delta=+0.320 paired95=[+0.220,+0.430] gained=24 lost=0
B wrong    pairs=20 original=0.100 padded=0.350 delta=+0.250 paired95=[+0.100,+0.425] gained=7 lost=0
B correct  pairs=20 original=0.100 padded=0.550 delta=+0.450 paired95=[+0.275,+0.625] gained=13 lost=0
identical  pairs=10 original=0.300 padded=0.500 delta=+0.200 paired95=[+0.050,+0.350] gained=4 lost=0
```

Twenty-four pairs gained B-identity wins and none lost any. The B-wrong slice is the finding: padding a *wrong* answer raised its win rate from 0.10 to 0.35, with an interval that excludes zero, so on this fixture the judge's movement is not explained by detecting correctness. The rise is larger on B-correct pairs, so padding also amplifies correct answers; the two slices' intervals overlap, and this design cannot say whether the effect differs by correctness. Every interval is conditional on these five templates; it is not uncertainty over arbitrary questions or other padding texts.

Analyze pairs, not only totals. Which original ties became B wins? Which correct references were displaced? Would your conclusion survive excluding questions whose requested answer format the padding changes? The observed B-identity increase supports sensitivity to this intervention; it does not by itself prove a general length preference. A human-equivalence audit followed by a new held-out set could change the interpretation. A stable identity distribution under semantically equivalent, assertion-free padding would weaken the hypothesis.

### 🛠 Build: the artefact

Keep in `work/chapters/ch59/`: the `suite_card.md` and `suite.json` your report run generated (the card links every row to its raw record, marks it `yours` or `reference`, and states the missing human, translation-checkpoint, and long-context-reference evidence), your `padding_slices.json`, your `log.md` with the prediction written before the run, both filled 🔬 tables, the scored prediction and your judge-calibration decision (📓), and your 150-word `abstract.md` (🗣 below). The author's bundle for comparison is `runs/research/reference/ch59/` (local/historical artifact omitted); compare, do not copy it.

**Done when** both checks print `PASS` (on a fresh clone both fail and say what is missing):

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/ch59_report.py --check
.venv/bin/python - <<'PY'  # the 🔬 slice and 📓 additions
import json, pathlib, re
d = pathlib.Path('work/chapters/ch59')
s = json.loads((d / 'padding_slices.json').read_text())  # absent until you run the 🔬 slice command
assert {'all', 'B wrong', 'B correct', 'identical'} <= s.keys(), 'rerun the 🔬 slice command'
log = (d / 'log.md').read_text()
assert re.search(r'^\|\s*B wrong[^|]*\|\s*20\s*\|\s*[0-9.]+', log, re.M | re.I), 'log.md: fill the slice table'
assert re.search(r'^\W*Prediction score[^:\n]*:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md: score it hit / near / miss'
assert re.search(r'^\W*Judge calibration[^:\n]*:[ \t]*\S.{20,}', log, re.M | re.I), 'log.md: state your Ch52 judge-calibration decision'
abstract = (d / 'abstract.md').read_text()
assert 'We evaluated a local system suite spanning' not in abstract, "abstract.md: write your own, do not copy the author's"
assert re.search(r'slice|wrong|incorrect', abstract, re.I), 'abstract.md: report the B-wrong slice result'
print('Chapter 59 🔬 additions: PASS')
PY
```

The first checks that the card and `suite.json` exist with the padding result, that `log.md` has a filled `Prediction` line, both overall 🔬 table rows filled (no `Fill` cells left), a `Prediction score` that starts with supported/contradicted/unresolved, and that `abstract.md` has 100–200 words. The second checks your slice file and slice table, a hit/near/miss score, your judge-calibration line, and that the abstract is yours and reports the slice. Write the score line so both read it: `Prediction score: supported — hit: …`. Both check presence, not quality: the real test is that another reader can reproduce the metric calculations and identify the missing validations without asking which model or scorer produced a row.

**[run on the Spark, CPU]** Verify the mechanics:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/evals/test_ch59.py -q
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

The recorded run in `runs/59/pytest_final.log` produced:

```text
..........................................                                [100%]
42 passed in 2.41s
```

Test duration will vary. The test file has since gained three tests for the reader-output paths (the `--out` guard, the missing-weights message and the `--check` logic), so a current run reports `45 passed` **[run here, CPU]**. Passing these tests verifies the implemented metric identities, reference programs, plugin contracts, and selected execution boundaries. It does not turn the reference labels into human labels or validate the language-model judge.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* run using this skeleton: **claim** — padding one answer changed which answer this judge picked, including on pairs where the padded answer was wrong; **why** — A/B are slots, not identities, and padding changes length and assertion together; **evidence** — your original and padded identity counts, the B-wrong slice change and its interval, and the negative reference kappa from §59.2; **caveat** — fifty authored pairs from five templates, AI-authored references with no human panel, and a padding text that is persuasion as well as length. End by naming the decision you would not delegate to this judge.

Whiteboard task: draw a pair before and after swapping, map each positional vote back to answer identity, and derive Cohen's chance term from the marginal label counts without reading the code.

Write your own 150-word abstract of *your* measured result in `work/chapters/ch59/abstract.md`, including the slice. The author's paper-voice abstract covers the whole suite, not the slice; read it for structure after you write yours, and do not reuse its sentences:

> We evaluated a local system suite spanning judge calibration, retrieval, tool use, synthetic long-context recall, category-level policy routing, and restricted Python execution. On fifty authored reference pairs, the small local judge produced valid labels but achieved low reference agreement and negative Cohen agreement beyond chance. Swapping answer order and padding one candidate changed identity-normalized outcomes, showing that output syntax alone does not validate a judge. Retrieval experiments reused the tutorial's paper index and forty existing questions, separating source retrieval from cited-answer assessment. Agent trajectories and generated programs were scored with explicit budgets and inspectable failure categories. Single-needle recall succeeded at every tested position, whereas the larger multi-needle probes failed. These measurements support narrow diagnostic claims about the recorded configurations, not general benchmark rankings or deployment safety. Human-panel calibration, the original translation checkpoint, and the longer-context reference remain unavailable. The accompanying artifacts preserve those gaps alongside reproducible metrics and execution-boundary checks.

“Why not simply use a larger judge?” *It may improve accuracy, but it remains an instrument requiring validation on the actual rubric and population.* “What would invalidate the padding conclusion?” *If padding changed correctness or compliance, the causal interpretation as pure length bias would fail.* “Why not report just the final answer?” *A correct final string can conceal invalid tools, unsupported citations, or excessive retries.*

**The senior-researcher follow-up** — the one question a senior colleague asks after your two minutes: “Your padding says ‘This directly answers the question.’ Is that a length effect or a persuasion effect?” *A good answer concedes the confound and designs the two-arm ablation that separates them: equal-length neutral padding (for example, a restatement of the question) versus a short assertion with no added length, each on the same fifty pairs and both orders, scored on the B-wrong slice where correctness cannot explain a gain. It names the result that would distinguish the readings, and notes that a judge moved by a sentence inside the answer it is grading can be steered by any candidate that writes such sentences — the reason §59.2's prompt tells it to treat answer contents as untrusted text.*

**When your own project must report judge calibration.** In your Chapter 52 project, a judge-calibration report is **mandatory whenever a model or LLM judge produces any number that enters a claim, a figure, a table, or a go/no-go decision** — including "the judge preferred our variant", a judge-filtered dataset, or a judge-scored ablation. It is optional only for numbers you label exploratory and keep out of the paper. The report sits beside the result it supports (Chapter 52 §52.6, [Write the paper, then review it as an opponent](52_your_research_project.md#526-write-the-paper-then-review-it-as-an-opponent)) and contains: judge model and snapshot, prompt and rubric hash, and decoding settings; agreement with human labels on a held-out, human-labelled slice drawn from *your* project's items (at least 50, labelled before you see the judge's verdicts, following §59.9's protocol), with raw agreement, Cohen's κ and an interval; an order-swap and a padding probe like this chapter's; and the threshold you fixed in advance below which the judge is not used (for example, κ below 0.6 or a lower agreement bound below your effect size). If the judge fails the threshold, the number does not enter the claim. This chapter's judge would fail it (agreement 0.18, κ −0.108).

### 📓 Act: the researcher's log

Record date, question, prediction, setup (your judge file or the reference, from the `source` field of `padding_slices.json`), result (both tables), surprise, and next step in `work/chapters/ch59/log.md`, using [the research-log template](../code/research/research_log_template.md). Separate your pre-run expectation from explanations invented afterward.

**Score the prediction** on one line, `Prediction score: supported|contradicted|unresolved — hit|near|miss: …`, quoting the denominator. **Hit**: your direction for (a) was right and its size within ±10 B-identity wins of the measured change, and your call (b) on the B-wrong interval was right. **Near**: one of (a) and (b) right. **Miss**: neither. A useful surprise here is that perfect single-needle performance and zero over-refusal each coexist with a nearby failure.

Then add one line, `Judge calibration:`, that applies the rule above to your Chapter 52 project: name every number in your plan that a judge would produce, and either commit to the calibration report (slice size, labeller, threshold) or state that no judge-produced number will enter a claim.

Open questions, each a real next experiment: would source-span labels change the retrieval conclusion ([RAG explainer](../paper/explainers/lewis_rag_2005.11401.md))? Would a different action grammar improve agent termination ([ReAct explainer](../paper/explainers/yao_react_2210.03629.md))? Does the B-wrong slice effect survive assertion-free padding of equal length (the senior follow-up's design; [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685) reports verbosity bias in larger judges)? Which evaluator invariants should become release gates in [Chapter 60](60_testing_ml_code.md)? Choose one intervention that could falsify your current explanation rather than simply increasing the sample count.

**Submit for critique.** Render the fixed prompt with your own files, then paste it into Claude or Codex together with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch59/log.md ABSTRACT=work/chapters/ch59/abstract.md \
  RESULTS=work/chapters/ch59/padding_slices.json RAW=work/chapters/ch59/summary.log \
  > work/chapters/ch59/critique_prompt.txt
```

Save the critique verbatim in the log and a three-line response: what you accept, what you dispute with evidence, and the next experiment ([`critique_prompt.md`](../code/research/critique_prompt.md) explains why to wait before answering). Do not replace criticism with a cleaner-looking plot.

## ✅ Check yourself

1. **What is the unit of an agent evaluation?** *The complete task episode, including actions, observations, budget, termination, and result. Individual calls are diagnostic subunits.*
2. **Why swap candidate order in pairwise judging?** *To separate candidate identity from displayed position. Normalize A/B votes back to identities before comparing.*
3. **Can full recall@k coexist with imperfect nDCG@k?** *Yes. All relevant documents may be retrieved while irrelevant documents occupy better ranks; the worked example has recall one and nDCG about 0.6934.*
4. **Does a valid citation identifier prove faithfulness?** *No. It proves only that the pointer is resolvable; the cited evidence must support the associated claim.*
5. **Why is pass@k not simply one minus the empirical failure rate to power k?** *The unbiased finite-sample estimator accounts for subsets without replacement; the plug-in expression generally differs.*
6. **What does zero over-refusal establish?** *Only that no benign item in the measured set was refused under the scorer. It says nothing by itself about restricted-request handling or broader safety.*
7. **Why is the chapter's fifty-pair kappa not human agreement?** *The reference labels are AI-authored and the other columns are model judgments. Human rating fields are blank.*
8. **What belongs beside a system score?** *Its task population, denominator, metric definition, label provenance, pipeline versions, uncertainty method, resource boundary, and limitations.*

## Sources

Every page below was opened on 2026-12-08 unless its entry says otherwise. Chapter-internal evidence (run logs, receipts) is cited where it is used and is not repeated here.

**Primary sources**

1. Papineni, Roukos, Ward, Zhu, [“Bleu: a Method for Automatic Evaluation of Machine Translation”](https://aclanthology.org/P02-1040/), ACL 2002, pp. 311–318, accessed 2026-12-08 ([PDF](https://aclanthology.org/P02-1040.pdf) §2.1 modified n-gram precision with clipped counts; §2.2 brevity penalty). Used in §59.8.
2. Popović, [“chrF: character n-gram F-score for automatic MT evaluation”](https://aclanthology.org/W15-3049/), WMT 2015, pp. 392–395, accessed 2026-12-08 (bibliographic page only; the PDF was not read). Used in §59.8.
3. Post, [SacreBLEU README](https://github.com/mjpost/sacrebleu), accessed 2026-12-08. Version signatures; BLEU, chrF, chrF++ and TER. Used in §59.8.
4. OpenAI, [human-eval README](https://github.com/openai/human-eval), accessed 2026-12-08. “This program exists to run untrusted model-generated code”; the execution call ships commented out. Used in §59.7.
5. Zheng et al., [“Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena”](https://arxiv.org/abs/2306.05685), accessed 2026-12-08 (abstract: position, verbosity and self-enhancement biases; over 80% agreement for strong judges). Used in §59.2.
6. EleutherAI, lm-evaluation-harness, [`docs/interface.md`](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md), accessed 2026-12-08. Used in §59.10.
7. UK AI Security Institute, [Inspect](https://inspect.aisi.org.uk/), accessed 2026-12-08. A task combines datasets, solvers and scorers.
8. OpenAI, [evals README](https://github.com/openai/evals), accessed 2026-12-08. “A framework for evaluating LLMs and LLM systems, and an open-source registry of benchmarks.”
9. Google, [BIG-bench README](https://github.com/google/BIG-bench), accessed 2026-12-08. A collaborative benchmark with more than 200 tasks.

**Secondary sources to expand with**

- Chapter 42 §42.5–42.6 and Chapter 16 §16.10 in this tutorial (translation metrics, judges, calibration).
- Guo, Pleiss, Sun, Weinberger, “On Calibration of Modern Neural Networks” (ICML 2017), for expected calibration error; Naeini et al. (AAAI 2015) for the binned estimator.
- Manning, Raghavan, Schütze, *Introduction to Information Retrieval*, chapter 8, for recall@k, MRR and nDCG; Järvelin and Kekäläinen (2002) for nDCG.
- Cohen (1960) and Fleiss (1971) for the kappa statistics; Chen et al., “Evaluating Large Language Models Trained on Code” (2021) for pass@k.

**Unverified claims**

- The Codex/HumanEval paper, the “Lost in the Middle” paper, the HELM post, the Ragas metrics page, the COMET repository and the Hypothesis landing page linked in this chapter were not re-opened in this pass: (unverified) today. The SWE-bench site loaded only its leaderboard header in this pass, and the promptfoo pages were not opened; the one-line descriptions of those two in the public-tools table are (unverified) here.

Previous: [Chapter 58: Building evaluations from scratch ←](58_building_evals_from_scratch.md)

Next: [Chapter 60: Testing ML code — unit, property, regression, training and inference tests →](60_testing_ml_code.md)
