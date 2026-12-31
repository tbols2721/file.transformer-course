# Chapter 63: Evaluating research claims — audits, ablations, statistics, pre-registration, leaderboard forensics

> **Level:** 401. Assumes Chapters 42, 47, 49 and 52; continues the evaluation and testing work of Part VII.
> **Goal:** Reconstruct the argument behind an evaluation table, run a controlled ablation, distinguish statistical evidence from useful effects, and produce an auditable research review.
> **Code:** [`code/evals/claims63.py`](../code/evals/claims63.py), [`factorial63.py`](../code/evals/factorial63.py), [`test_ch63.py`](../code/evals/test_ch63.py), plus the audit, arithmetic and registration files in that directory. · notebook: [notebooks/nb63_evaluating_research_claims.ipynb](../notebooks/nb63_evaluating_research_claims.ipynb)
> **Time:** Work in separate reading, experiment and review sessions. Training durations below are measured CPU times, not estimates of how long thoughtful review takes.

---

An evaluation produces a measurement. A research paper turns that measurement into a claim. These are different operations. You can implement a scorer correctly and still draw a conclusion the experiment does not support. You can also find an implementation discrepancy that changes no scientific conclusion. Learning to tell those cases apart is the point of this chapter.

[Chapter 42 §42.1](42_evaluation.md#421-what-are-we-measuring-and-how-uncertain-is-it) introduced measurement and uncertainty. Here we inspect the next link: what justifies moving from measured outputs to a statement about a method? The continuation is practical. We train the Chapter 19 GPT in a factorial experiment, execute an external repository, audit this repository's earlier scaling reproduction, and write reviews that name the precise evidence they need.

**Evidence labels:** **[run here: CPU, x86 workstation]** means executed with the repository's `.venv/bin/python` and `OMP_NUM_THREADS=4`. **[from docs]** means an attributed claim from fetched documentation or a paper. **[expected; unverified]** means work not executed. Nothing in this chapter was **[run on the Spark]**; using that label on these CPU measurements would misstate their provenance. GPU time was zero. The raw record is `runs/63/` (local/historical artifact omitted), and the author's research portfolio is `runs/research/reference/ch63/` (local/historical artifact omitted). Your own runs and portfolio go to `work/chapters/ch63/`; every command below writes there, so the reference evidence is never overwritten. Use `--out work/chapters/ch63/<new name>` for a separate run.

Chapters 58 and 59 were run after this chapter's measurements, so the multiple-comparison examples below use this chapter's own factorial contrasts rather than their scores; applying the corrections to Chapter 58's per-item records is left as an open question in the 📓 block. The review template lives beside the other evaluation code as `code/evals/eval_review_template.md`.

### 🧠 Think: the question behind this chapter

The [Chinchilla explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md) asks how to spend a fixed training budget. Its answer required separating model size from token allocation. Our smaller question is similar: when two training choices change together, which choice deserves the credit? It is still a live question: [Melis et al. (2017)](../paper/explainers/melis_language_model_evaluation_1707.05589.md) found that a carefully tuned standard LSTM matched or beat newer recurrent architectures, so credit that papers had given to architecture partly belonged to tuning; every recipe paper that changes several things at once inherits the same problem.

Write a prediction **before** reading the factorial results: will the interaction between warmup and label smoothing pass the registered two-sided sign test? Also predict the direction of the smoothing effect on hard-label held-out loss. Freeze the prediction and the protocol in `work/chapters/ch63/prereg_factorial.md` before you run anything; the factorial script in §63.3 hashes that file into its run record. The author's own frozen record is compared with the outcome only in the 📓 block. Prediction: ____ (write it in your log before continuing).

## 63.1 The mental model: a claim is a measurement plus an inference

> **Mental model**
> `examples → outputs → scores → estimate → inference → scoped claim`
> **Model:** a research claim is a measurement with an argument about what it implies.
> **Replace:** “the score improved, therefore the proposed mechanism works.”
> **Do now:** underline a paper's main conclusion and circle the experimental comparison that supports it.

A **measurement** is an observation under a specified procedure. For a language model, the procedure includes the input bytes, tokenizer, checkpoint, prompting, decoding, scoring and aggregation. An **inference** is the step beyond those observations: that another training run will behave similarly, that an architectural component caused the improvement, or that the result will transfer to an application.

An **estimand** is the quantity you intend to estimate. This definition matters because apparently contradictory analyses often estimate different quantities. The mean loss difference across training seeds is not the probability that a seed favors the treatment. Accuracy on a frozen benchmark is not accuracy on tomorrow's user questions. A ranking conditional on two checkpoints is not a ranking averaged over independently trained checkpoints.

Write the estimand in a sentence before choosing a statistical test. For this chapter: “the mean difference in hard-label held-out negative log likelihood when we change a training factor, averaged over paired initialization and data-order seeds, conditional on one corpus split and one training budget.” That sentence identifies both the sampling unit and the limits. It does not claim anything about instruction following, translation quality or production reliability.

**Negative log likelihood**, abbreviated NLL, is the average negative log probability assigned to the actual next token. It is measured in nats when using natural logarithms. Lower is better for this scoring rule. [Chapter 16 §16.7](16_probability_and_information_theory.md#167-perplexity-precisely) explains its relationship to perplexity. We retain NLL rather than averaging exponentiated losses, because the additive quantity makes paired differences straightforward.

A **validity threat** is a reason the inference might fail even if the arithmetic is correct. Separate four families:

| Validity question | Example threat | Evidence that would help |
|---|---|---|
| Did we measure the intended property? | A formatting score is described as reasoning ability | Failure analysis and an independent task definition |
| Did the intervention cause the difference? | The treatment received more tuning or training | A controlled comparison with equal budget definitions |
| Does uncertainty match the sampling process? | Correlated tokens are treated as independent subjects | Resampling or analysis at the actual experimental unit |
| Where can the result transfer? | A single technical document stands in for all language | New documents, domains, checkpoints and operating conditions |

Do not turn this checklist into automatic rejection. Every experiment has boundaries. The useful question is whether its conclusion respects them. A small CPU experiment can establish that an implementation computes an interaction correctly. It cannot establish that warmup is harmful for large-model pretraining. A deterministic unit test can catch a denominator bug. It cannot certify an evaluation dataset's representativeness.

Consider the numerical statement we will obtain: the warmup marginal contrast is **+0.150748 nats/token**. The plus sign means worse held-out loss under our convention. The measurement is conditional on a very short horizon and a small model. The inference “warmup should be removed from transformer training” does not follow. The narrower inference “this particular warmup allocation reduced early progress at this token budget” is consistent with the design, though even that should be described as an observed recipe comparison rather than a proven optimization mechanism.

The distinction also protects you from false dismissal. Suppose an audit finds that a README command relies on an installed package. That is a reproducibility problem for a fresh environment. It does not by itself show the mathematical result is false. State the discrepancy, its likely effect and the evidence needed to decide whether it changes the conclusion.

Use a **claim ledger** with a row for each sentence that carries scientific weight. Put the exact claim, supporting artifact, required assumption, plausible alternative explanation and proposed discriminating test in separate columns. A discriminating test is one whose possible outcomes distinguish explanations. “Run more benchmarks” is often too vague. “Keep the checkpoint fixed and change only the parser to measure how much of the gain is answer-format compliance” is a discriminating test.

For system claims, apply this decomposition to the whole system. [Chapter 35 §35.10](35_reasoning_agents_rag_moe.md#3510-acting-react-and-toolformer) distinguishes a model from a tool-using agent. If a calculator becomes available only in the treatment, the result is evidence for the tool-enabled system, not automatically for better internal arithmetic. Similarly, [Chapter 33 §33.3](33_nvidia_ai_frameworks.md#333-serving-a-model-locally-for-real-run-on-the-spark) supplies a local serving path, but starting a server is not an evaluation of its request isolation, latency distribution or failure policy.

The practical habit is to keep verbs precise. “Observed,” “estimated,” “supports,” “is consistent with,” and “rules out under these assumptions” have different meanings. Avoid replacing them all with “proves.” An honest claim can be strong while remaining narrow: the confidence comes from a clean evidence chain, not from the breadth of its wording.

## 63.2 Reading an evaluation table critically

> **Mental model**
> `table cell = dataset × protocol × model × budget × scorer × aggregation`
> **Model:** a table compresses an experiment; reviewing it means restoring the omitted dimensions.
> **Replace:** “boldface identifies the scientifically superior method.”
> **Do now:** pick one bold cell and find its denominator, prompt protocol and comparison budget.

We apply the same twenty questions to three real tables. The aim is not to score famous papers against an imagined perfect experiment. It is to identify what each table can support and what additional evidence a stronger claim would require. “Not reported in this table” is different from “not done.” Search the methods and appendix before upgrading a local omission into a criticism of the whole study.

The first source is the local `paper/attention_is_all_you_need.txt`, Table 2 and §6.1. **[from docs]** The Transformer big row reports **28.4** English–German BLEU and **41.8** English–French BLEU; the ConvS2S ensemble row reports **26.36** and **41.29**. These are reported translation results, not runs performed here. The source is [Attention Is All You Need](https://arxiv.org/abs/1706.03762). Our arithmetic script computes the English–German difference as **2.04 BLEU**. This is a difference in a corpus metric, not a percentage-point accuracy improvement.

The second is Chinchilla Table 6. **[from docs]** It reports average five-shot MMLU accuracy over **57** tasks, including **67.6%** for Chinchilla, **60.0%** for Gopher and **43.9%** for GPT-3. The abstract says **67.5%**. Preserve that discrepancy rather than silently harmonizing it. The local PDF and extracted text agree on the table entry. See [Hoffmann et al.](https://arxiv.org/abs/2203.15556), Table 6 and §4.2.2. The measured arithmetic difference between the first two table entries is **7.6 percentage points**.

The third is the fetched Llama 3.2 model card's instruction-tuned English table. **[from docs]** The bf16 columns report MMLU **49.3** for the 1B model and **63.4** for the 3B model, with five shots and `macro_avg/acc`. The same table distinguishes other protocols, including GSM8K with chain-of-thought prompting. We inspect the [official model card](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md) (a live main-branch link; our fetched copy is archived), not a live leaderboard ranking. Our extraction is in `runs/63/sources/llama32.txt`, with its content hash in the source manifest.

Here is the critique matrix. “Ask” identifies missing evidence for a stronger inference, not an accusation. “Table” deliberately limits the observation to the table and its immediate protocol description.

| # | Audit question | Transformer Table 2 | Chinchilla Table 6 | Llama 3.2 instruction table |
|---|---|---|---|---|
| 1 | What property is measured? | Corpus translation overlap | Subject-question accuracy | Several capabilities, separately scored |
| 2 | What is the population? | Named translation test sets | Named MMLU tasks | Each listed benchmark, not all users |
| 3 | What is the denominator? | BLEU corpus computation | Average across tasks | Macro accuracy for the MMLU row |
| 4 | Is metric direction clear? | Higher BLEU | Higher accuracy | Read each metric column |
| 5 | Are protocols comparable? | Inspect decoding and preprocessing | Five-shot label is explicit | Shot count and metric vary by row |
| 6 | What is the experimental unit? | Sentences for test resampling; runs for training | Questions/tasks versus training runs | Items versus checkpoint replicas |
| 7 | How many training seeds? | Not a seed-distribution table | Not a seed-distribution table | Not a seed-distribution table |
| 8 | Are uncertainty intervals supplied? | No intervals in selected table | No intervals in selected table | No intervals in selected table |
| 9 | Are comparisons paired? | Shared test name; need sentence outputs | Need matched item predictions | Need matched item records |
| 10 | Is training compute matched? | Costs reported, budgets differ | Chinchilla/Gopher comparison designed around compute | Model-size columns are not equal-compute ablations |
| 11 | Is inference compute matched? | Ensemble versus single-model distinction matters | Prompt and scoring cost need accounting | Generation settings and model size matter |
| 12 | Is tuning effort matched? | Table does not establish equality | Ask how recipes were selected | Ask about prompt and recipe searches |
| 13 | Are baselines strong? | Includes competitive and ensemble systems | Gopher is the key allocation comparison | Useful size/precision comparisons; not all possible baselines |
| 14 | Was data exposure controlled? | Ask about training/test overlap | More training data complicates exposure | Card alone cannot certify unseen items |
| 15 | Are scorer versions fixed? | Recover historical BLEU protocol | Recover exact answer scoring | Metric names help; require implementation revision |
| 16 | Were failures retained? | Table alone cannot reveal unsuccessful experiments | Need sweep/run accounting | Need evaluation failure policy |
| 17 | Was reporting selective? | Check all tasks and ablations | Check appendices and benchmark breadth | Distinguish selected capabilities from complete logs |
| 18 | Are differences practically useful? | Deployment-specific quality/cost judgment | Accuracy gain is not deployment utility | Compare the intended application's constraints |
| 19 | Can the mechanism be isolated? | Architecture plus recipe comparison | Allocation study is broader than one MMLU row | Size/precision changes need controlled interpretation |
| 20 | What would reproduce the claim? | Exact outputs, scorer and training recipe | Item records plus compute/schedule audit | Checkpoint, prompts, decoding and scorer manifests |

### Critique A: what the Transformer table establishes

The evidence supports a historical performance comparison under the reported translation settings. Its cost column adds information that a quality-only table would hide. However, a comparison to previously reported systems is not the same experiment as training every architecture under a common search budget. A reviewer should separate the two claims: competitiveness of the submitted system, and causal superiority of a particular architectural ingredient.

To investigate an ingredient, move from Table 2 to ablations and implementation details. Do not infer the effect of attention head count, smoothing or residual normalization from a table where many choices differ. The request should be concrete: which change, which fixed recipe, which training horizon and which evaluation procedure? This avoids demanding an expensive but scientifically unfocused “fair comparison.”

The metric also constrains the interpretation. [Chapter 23 §23.9](23_reproducing_the_paper.md#239-scoring-bleu-done-right) explains why BLEU's text processing and corpus aggregation belong in the result. You cannot apply a Bernoulli standard error to the number printed in Table 2. A paired sentence bootstrap must resample aligned hypotheses and references and recompute corpus BLEU. Averaging sentence BLEU is a different statistic. The missing raw outputs prevent us from calculating that interval here.

### Critique B: what the Chinchilla table establishes

The MMLU comparison is an external check of a broader training-allocation argument. Our review should not pretend that one downstream row derives a scaling law. The important audit bridge is from the controlled scaling analyses to the chosen large run, then from that run to the downstream protocol.

A subtle accounting issue is useful to calculate. Using the rounded parameter/token quantities in the paper, the simple dense-training proxy gives **5.88e23** for Chinchilla and **5.04e23** for Gopher. That does not refute the paper's compute-matching claim: rounded budgets and a coarse proxy are not exact executed FLOP accounting. It tells us not to use `6ND` as if it were a hardware profiler. Read the paper's compute treatment and other recipe differences before making a causal statement.

The strongest criticism is not “there are no error bars, therefore the result is worthless.” It is that the table does not identify variance across independently trained large models or isolate every recipe difference. Those limitations matter if the reader wants a universal allocation rule. They matter less for the narrow observation that the reported checkpoint scored higher under the stated evaluation. The distinction lets us credit evidence without granting a claim beyond it.

### Critique C: what the model-card table establishes

The **14.1 percentage-point** MMLU difference is useful descriptive information about the reported 3B and 1B instruction models. It is not an estimate of the effect of adding parameters while holding data, training cost and post-training fixed. Those controls are required for that causal question, but they are not required merely to report available checkpoints' measured performance.

A model-card reader should distinguish base-model results from instruction-tuned results before comparing any number. They should also avoid averaging across rows with incompatible scales. A composite score can be constructed, but its weights represent a value judgment. If those weights are selected after looking at the models, the composite becomes another avenue for result selection.

The most useful follow-up request is an evaluation bundle: item IDs, prompt templates, generation settings, exact model revision, scorer code and exclusions. That bundle permits a conditional checkpoint comparison. Repeated training is a separate and much more expensive request. A careful reviewer states which one is needed for the contested claim.

Keep the written critiques in your portfolio. The author's version in `three_tables.md` (local/historical artifact omitted) makes the permitted conclusions explicit. A table audit is successful when it changes a sentence you would otherwise have written, not when every box is mechanically ticked.

## 63.3 Ablation protocols: remove the thing you claim matters

> **Mental model**
> `baseline → change W; baseline → change S; baseline → change W and S`
> **Model:** an ablation identifies a contribution only relative to controls and a stated resource budget.
> **Replace:** “two changed systems tell us which component caused the gain.”
> **Do now:** draw all cells needed to distinguish your two proposed changes.

An **ablation** changes or removes a component to test its contribution. “Remove the thing you claim matters” is a strong starting question because it forces the proposed mechanism to face a counterfactual. If your claim is that retrieval supplies needed evidence, evaluate with retrieval removed or with deliberately irrelevant retrieved material. If your claim is that a scoring rule improves factuality, evaluate factuality with an independent scorer rather than the optimized reward itself. [Chapter 24 §24.6](24_post_training.md#246-measured-reward-goes-up-kl-goes-up-and-the-truth-goes-down) demonstrates why that distinction matters.

But removal alone can be misleading. Removing a module may lower parameter count, alter depth, reduce inference time or break an interface. You must decide what is being held fixed. The engineering question “does this whole component justify its latency?” differs from the mechanistic question “does its information pathway matter at equal capacity?” Both are legitimate. They need different controls and different wording.

**One-factor-at-a-time** changes one factor while keeping the others at a chosen reference setting. It is easy to interpret locally, but it can miss interactions. A **factorial design** includes every combination of the selected factor levels. An **interaction** means the effect of one factor depends on the level of another. It is not merely that both factors have an effect.

Let $L_{ws,r}$ be held-out NLL for warmup level $w$, smoothing level $s$ and seed $r$. Both factors have levels off and on. Define the per-seed interaction:

$$I_r=(L_{11,r}-L_{10,r})-(L_{01,r}-L_{00,r}).$$

The first parenthesis is the smoothing effect when warmup is on. The second is the smoothing effect when warmup is off. Subtracting gives the change in smoothing's effect. Negative interaction here means smoothing reduces NLL more, or raises it less, when warmup is enabled.

The marginal warmup effect averages its two conditional effects. The marginal smoothing effect does the same across warmup settings. These averages are useful summaries of this deliberately balanced design. They are not automatically the effects expected under a deployment distribution where one factor setting is much more common than another.

### The frozen CPU design

We train the actual `GPT` from `code/lab_gpt/my_gpt.py`, not a simulated response surface. It has **12,704** parameters: model width **32**, one block, four query heads, two key/value heads and feed-forward width **64**. Each cell receives **32** updates with batch **8** and context length **32**, or **8,192** target-token predictions. Eight seeds and four cells give **262,144** target predictions in total. These counts are configuration choices checked by the recorded arithmetic, not claims about an optimal training recipe.

Warmup uses eight linear ramp steps or no ramp. Label smoothing uses **0.1** or **0**. AdamW's peak learning rate is **0.003** and weight decay is **0.01**. We hold architecture, target-token budget, clipping and evaluation positions fixed. The same seed initializes each cell in a pair and generates its training windows. Thus changes in initialization and sampled batches do not confound the within-seed comparison.

The dataset is the local Transformer paper text. The first **80%** of characters form the training segment; the remaining **20%** form the evaluation segment. The character inventory is constructed from the full text, a declared transductive vocabulary choice. No evaluation targets enter the gradient updates. However, this is still one document with shared style and subject matter, not a clean study of generalization to independent source documents. Evaluation windows may overlap. We therefore use training seed, not token or window, as the independent unit in the registered comparison.

All cells are evaluated with hard-label cross-entropy. Label smoothing changes the **training objective**, but must not change the primary **evaluation objective**. That separation prevents a metric switch from masquerading as a training effect. We also retain each cell's smoothed or unsmoothed objective as a diagnostic to demonstrate the mistake.

### 🔬 Do: an experiment, end to end

**Research move: a pre-registered 2×2 factorial ablation, then a replication with a stated tolerance.** The factorial separates two bundled changes; the registration fixes the decision rule before the outcome exists.

Hypothesis: warmup changes the effect of smoothing on final hard-label NLL. Prediction: ____ (record your decision at the registered **0.05** threshold, the smoothing direction, and your replication tolerance for the cell means in `prereg_factorial.md` and as a `Prediction:` line in `work/chapters/ch63/log.md`, before running). Design: the frozen eight-seed factorial above; control each factor with its disabled version. Metric: hard-label nats/token. Variance source: initialization and training-window order across paired seeds. The primary test is the exact two-sided sign test; the mean bootstrap interval is a separate descriptive analysis.

Run from the repository root. Your run goes to `work/chapters/ch63/`; the reference is `runs/63/factorial*`. The output directory must be new: the script refuses an existing directory (and anything under `runs/research/reference/`), so neither your earlier run nor the reference evidence can be overwritten. The reference training loop took 1.488 s for all 32 cells (`total_training_loop_seconds` in `runs/63/numbers.txt`), plus interpreter start-up.

```bash
mkdir -p work/chapters/ch63
OMP_NUM_THREADS=4 .venv/bin/python code/evals/factorial63.py \
  --out work/chapters/ch63/factorial > work/chapters/ch63/factorial.txt 2>&1
```

The shell empties the named log before the script starts, so a repeat run needs both a new `--out` and a new log name. If `prereg_factorial.md` is missing, the script still runs but prints a warning and records the run as unregistered. Training is deterministic on CPU (`torch.use_deterministic_algorithms(True)`, fixed seeds), so your cell values should match the reference to the printed digits; a mismatch is a finding to investigate (library version, thread count), not a reason to rerun until it agrees.

**[run here: CPU, x86 workstation]** Selected literal output from the reference `runs/63/factorial.txt`; all cells and full-precision results are retained there:

```text
seed=0 W=0 S=0 NLL=1.340005 seconds=0.055
seed=0 W=0 S=1 NLL=1.338696 seconds=0.051
seed=0 W=1 S=0 NLL=1.550992 seconds=0.048
seed=0 W=1 S=1 NLL=1.550765 seconds=0.057
```

The measured mean across seeds is:

| Warmup | Smoothing | Hard-label NLL | Cell's own objective |
|---|---|---:|---:|
| Off | Off | 1.472264 | 1.472264 |
| Off | On | 1.470221 | 1.907400 |
| On | Off | 1.627165 | 1.627165 |
| On | On | 1.616816 | 2.024164 |

The full-precision arithmetic gives smoothing effects of **−0.002043** without warmup and **−0.010349** with warmup. Their difference is the interaction, **−0.008306**. Do not subtract heavily rounded displayed values and expect every final digit to match. The script computes contrasts before formatting.

Fill `work/chapters/ch63/results.md` with all four cell means (yours beside the reference), every seed's contrast, the registered test and the interval. Ask: does the direction match the prediction? Does the magnitude cross the practical threshold of **0.01** nats/token registered in the protocol? Is the interaction consistent in sign, or does its mean depend on large values from a few seeds?

**What would change your mind:** the registered rule decides, not the look of the table. A sign test with p below **0.05** would support an interaction claim; p at or above it means the interaction is not established at eight seeds, whatever the interval says. For the replication: if any cell mean differs from the reference by more than the tolerance you registered, the environment differs (library version, thread count, CPU), and that difference is the first thing to investigate before interpreting any contrast. A new, independently registered longer-horizon study on separate documents could change the interpretation; merely rerunning bootstrap seeds cannot create new training evidence. **What this does not show:** anything about longer training, other documents or larger models; that smoothing or warmup is good practice; or that the factors interact in general. It shows how this design, at this budget, attributes credit.

### How a wrong protocol produces a wrong conclusion

First, compare only the diagonal: both factors off versus both on. That difference is **+0.144552 nats/token**. Calling it “the smoothing penalty” would be wrong. It bundles warmup and smoothing. Within each warmup condition, smoothing's measured mean effect is actually negative. This is not a hypothetical warning: the same recorded cells yield the incorrect diagonal attribution and the correct conditional comparisons. Put in terms of the 🧠 question: which choice deserves the credit? The measurement that answers it is the four-cell table, and what it rules out is crediting the diagonal's loss increase to smoothing; the credit for that increase belongs mostly to warmup at this 32-update budget.

Second, compare each model using its own training objective. The smoothed model without warmup has objective **1.907400**, while the unsmoothed model has **1.472264**. That does not establish worse hard-label prediction: the hard-label scores are **1.470221** and **1.472264**, respectively. The target distribution changed. A common evaluator is essential whenever training objectives differ.

Third, choose an analysis after seeing its answer. The interaction's percentile interval excludes zero, but the registered sign test does not reject. Selecting the interval as the “real” primary result because it looks favorable changes the protocol after observing the outcome. The correct response is to report both analyses, explain their different estimands and acknowledge the small seed sample.

Fourth, treat the evaluation tokens as independent repetitions of training. The script retains token correctness for diagnostics. On the first seed's no-warmup comparison, there are four token positions correct only for each model, with **1,016** ties. The exact discordance arithmetic gives **p=1.0**, but its usual independent-item interpretation is not justified for overlapping windows from one document. A mathematically correct function does not validate its inputs' sampling model.

### What “compute matched” means here

Every cell has the same model size and target-token count. The coarse `6ND` proxy is **624,427,008** operations per cell. This supports a token-budget-controlled recipe comparison. It does not prove exactly equal executed FLOPs, because smoothing adds some loss computation, and it does not equalize total search cost or integrated learning-rate exposure. Warmup deliberately changes the update sizes.

Record elapsed cost as well. The measured training loop over all cells took **1.488 seconds**, and the longest cell took **0.057 seconds**, excluding interpreter startup from the total loop measurement. These unusually small times belong to this tiny workload on this workstation; they are not estimates for the reader's capstone. There was no GPU work and no checkpoint download.

For a more expensive ablation, decide whether the constraint is tokens, arithmetic operations, wall time, money, energy or deployment latency. Matching one does not automatically match the others. If an architectural change reduces cost per token, equal-token and equal-compute experiments answer different questions. Report both when the claim requires both, with the tuning allowance included in the budget ledger.

## 63.4 Statistical tests for research comparisons

For statistical credibility and prospective analysis, read [Ioannidis](../paper/explainers/ioannidis_false_findings_2005.md), [Gelman and Loken](../paper/explainers/gelman_forking_paths_2013.md), [Simmons et al.](../paper/explainers/simmons_false_positive_psychology_2011.md), [Button et al.](../paper/explainers/button_power_failure_2013.md), [Nosek et al.](../paper/explainers/nosek_preregistration_2018.md).

> **Mental model**
> `paired observations → explicit null → statistic → uncertainty → decision`
> **Model:** a test is meaningful only when its null and sampling unit match the claim.
> **Replace:** “any small p-value proves the method is better.”
> **Do now:** write what is random in your experiment and what remains fixed.

A **null hypothesis** is the reference claim used to calculate a test's probability. A **p-value** is the probability, under that null and its assumptions, of a statistic at least as extreme as the observed one. It is not the probability the null is true, the probability the experiment will replicate or the size of the improvement.

A **paired comparison** aligns outcomes on the same experimental units. Pairing removes variation shared by the two systems. For model evaluations, the key may be an item ID. For repeated training, it may be a seed with common initialization and data order. A missing output must not silently shift the alignment: join by identifiers, validate one record per key, and decide how failures enter the score before calculating differences.

Our code uses treatment minus baseline. Positive means higher NLL and therefore worse. Chapter 42's `paired_ci` uses first argument minus second argument; the regression test explicitly checks the corresponding argument reversal. This small sign convention is worth testing because a correct confidence interval with the wrong interpretation can reverse an entire paper's conclusion.

### Exact McNemar: compare discordant binary outcomes

**McNemar's test** compares paired binary outcomes. Each independent item has two correctness indicators. Items both systems answer correctly or both answer incorrectly do not provide directional evidence. The informative counts are “only A correct” and “only B correct.” Under equal marginal success probabilities, each discordant item favors either side with probability one half.

For a hand-checkable example, the code constructs a teaching fixture of **20** independent items: **10** both correct, **8** only B correct and **2** only A correct. This is **synthetic teaching data**, not an observed benchmark. A scores **0.60**, B scores **0.90**, and the absolute gain is **0.30**. The relative error reduction is **0.75**, a different quantity because its denominator is A's error rate.

Condition on the **10** disagreements. The exact two-sided test sums the equally or more extreme binomial tails. Here it is twice the probability of at most two wins for the minority side:

$$p=2\sum_{j=0}^{2}\binom{10}{j}2^{-10}=0.109375.$$

The large observed accuracy difference is not enough to cross the conventional threshold with this small discordant sample. That is a useful contrast between effect size and evidence. It does not mean the systems are equivalent. It means this test, with this sample and null, did not establish a directional difference at the chosen level.

The paired bootstrap on the same fixture estimates a mean accuracy difference of **0.30**, with percentile interval **[0.00, 0.55]**. Each resample draws item pairs together. Drawing A and B independently would destroy the pairing and estimate a different variance. All figures come from `numbers63.py`, and the synthetic label stays attached whenever this fixture is reused.

### Sign test: compare directions across training seeds

The **sign test** asks whether positive and negative nonzero paired differences are equally likely. It ignores their magnitudes. Exact zero differences are excluded from the directional count and reported as ties. Under the null, the positive count has a binomial distribution with success probability one half. With a continuous difference distribution, this can also be viewed as a test concerning the median; with ties, state the conditional sign-probability target explicitly.

Our interaction has two positive and six negative seed contrasts. Therefore:

$$p=2(1+8+28)/256=0.2890625.$$

The terms count outcomes with zero, one or two minority signs among eight nonzero contrasts. The warmup contrast is positive in all eight seeds, so its exact two-sided value is **2/256 = 0.0078125**. The smoothing marginal contrast has the same sign counts as the interaction, so it has the same sign-test p-value despite different magnitudes.

Framed as a research result: the registered question was whether warmup changes smoothing's effect. The measurement that answers it is this sign test on eight seed contrasts, and at p = 0.2890625 it does not establish an interaction; the warmup main effect, positive in all eight seeds, is established for this design. What the test rules out is a confident interaction claim from a mean that two seeds contradict. It does not show that the interaction is zero: eight seeds give little power for an effect this small, a limit the power discussion below makes explicit.

The test does not assume Gaussian loss differences. It does assume the independent seeds are meaningful repetitions of a common protocol. Repeating the same seed does not create new experimental units. Choosing seeds because a pilot made them favorable also breaks the sampling story. Seed pairing is a variance-control device, not a license to count arbitrarily many deterministic reruns.

### Paired bootstrap: preserve the unit, preserve the estimand

A **bootstrap** resamples observed units with replacement to approximate sampling variability. For our descriptive mean interval, a resampled unit is one seed's entire factorial contrast. The code draws eight seed contrasts per resample, averages them and takes the **2.5th** and **97.5th** percentiles over **10,000** resamples. The resampling RNG seed is **0** and is recorded separately from training seeds.

| Contrast, treatment minus control | Mean nats/token | Seed SD | Mean SE | Percentile interval | Sign-test p |
|---|---:|---:|---:|---|---:|
| Warmup marginal | +0.150748 | 0.058040 | 0.020520 | [0.112532, 0.187585] | 0.0078125 |
| Smoothing marginal | −0.006196 | 0.011116 | 0.003930 | [−0.013291, 0.000899] | 0.2890625 |
| Interaction | −0.008306 | 0.010044 | 0.003551 | [−0.014776, −0.001856] | 0.2890625 |

The **standard deviation**, SD, describes variation among seed contrasts. The **standard error**, SE, is SD divided by the square root of the number of independent seeds; it estimates the variability of their average under the usual independent-repetition model. It does not include uncertainty from choosing a different corpus or training horizon.

Why does the interaction interval exclude zero when the sign test does not reject? They use different information and target different properties. The mean responds to magnitudes; the sign test counts directions. The observed negative contrasts tend to carry more magnitude. In addition, a percentile bootstrap with eight observations can have unreliable tail coverage. These results are not interchangeable numerical encodings of one decision.

Do not call the bootstrap interval a simultaneous interval over all searched settings. It is pointwise and descriptive. To study a mean interaction confirmatorily, register a test and interval appropriate to that mean before collecting the main experiment, and plan enough seed replication to assess their behavior. The choice should follow the scientific question rather than whichever method declares success.

For multi-document studies, distinguish resampling seeds from resampling documents. If both arms evaluate the same documents, resample document IDs together across arms. If those same documents are used across every seed, preserve that shared document selection across seeds too. Recompute token-weighted loss from loss sums and token counts. Averaging document means equally changes the estimand when document lengths differ. [Chapter 42 §42.2](42_evaluation.md#422-perplexity-done-right) establishes the denominator contract.

### Multiple comparisons: the family belongs in the protocol

If you test many null hypotheses, the chance of at least one false rejection can exceed the nominal level for an individual test. With **20** independent true nulls and level **0.05**, the arithmetic is **1−0.95²⁰ = 0.641514**. This calculation is an illustrative independent-test model, not a measurement of misconduct or of the dependence among our factorial contrasts.

**Bonferroni** controls the family-wise error rate by multiplying each p-value by the number of hypotheses, capped at one. Equivalently, compare each raw p-value to alpha divided by that count. **Holm** sorts p-values, applies successively smaller multipliers and enforces monotonic adjusted values. It also controls family-wise error under arbitrary dependence. **Benjamini–Hochberg**, abbreviated BH, targets the expected false-discovery proportion among rejections under independence or appropriate positive dependence. It is not a general guarantee for arbitrary dependence.

A worked unsorted fixture is **[0.01, 0.04, 0.03]**. Sorting gives **[0.01, 0.03, 0.04]**. Bonferroni gives **[0.03, 0.12, 0.09]** in original order. Holm's ordered products are **0.03, 0.06, 0.04**; monotonic accumulation makes the last value **0.06**, producing **[0.03, 0.06, 0.06]** in original order. BH's reverse cumulative minima give **[0.03, 0.04, 0.04]**. The tests check these hand answers and unsorted input handling.

Here are the corrections applied to the **measured Chapter 63** contrast family:

| Contrast | Raw | Bonferroni | Holm | BH, illustrative dependence caveat |
|---|---:|---:|---:|---:|
| Warmup | 0.0078125 | 0.0234375 | 0.0234375 | 0.0234375 |
| Smoothing | 0.2890625 | 0.8671875 | 0.5781250 | 0.2890625 |
| Interaction | 0.2890625 | 0.8671875 | 0.5781250 | 0.2890625 |

The registration names the interaction as the primary test and Holm for the family containing all three reported sign tests. Showing BH teaches the calculation; we do not assert its dependence conditions for this family. The raw primary result and the corrected family result answer different reporting questions, so both are labeled.

**[expected; unverified]** The same corrections apply to Chapter 58's model comparisons, whose per-item records (`runs/58/qwen25/*/report.json`, `runs/58/qwen3/*/report.json`) were produced after this chapter's runs; that analysis was not executed here. Define the comparison family first, align item records by ID and compute the paired tests before correcting. Do not replace a missing p-value with zero or generate a plausible score. A list of aggregate accuracies alone is insufficient to reconstruct paired discordances.

### Effect size, practical thresholds and power

An **effect size** describes magnitude. The raw NLL difference is often the most useful effect size because it retains the scoring unit. A standardized paired effect, $d_z=\bar d/s_d$, expresses the mean in units of seed-contrast SD. Here it is **2.597316** for warmup, **−0.557373** for smoothing and **−0.827010** for interaction. Standardization does not make effects equally valuable across tasks, and a noisy SD estimate makes the standardized value noisy too.

We assumed **0.01 nats/token** as a practical reference threshold before the run. This is a design choice, not an empirically established application benefit. Its perplexity ratio is **exp(0.01)=1.010050**. The warmup effect is large relative to that reference; the smoothing mean is smaller in absolute value. Neither observation establishes how users would value the difference. A practical threshold should eventually come from a downstream cost or quality requirement.

**Power** is the probability a specified test rejects under a specified alternative. It depends on effect size, variation, sample size, significance level and test choice. Planning power means making those assumptions visible, not promising a future result. We reuse [`code/research/power_sim.py`](../code/research/power_sim.py) from [Chapter 52 §52.5](52_your_research_project.md#525-the-pilot-the-smallest-experiment-that-could-kill-the-idea).

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/power_sim.py --n 8 32 --configs 1 3 --delta .01 --sigma .02 --trials 20000 --out work/chapters/ch63/power
```

**[run here: CPU, x86 workstation]** Excerpt from the reference `runs/63/power.txt` (the author's run wrote `--out runs/63/power`):

```text
Gaussian known-SD simulation; delta=0.01 sigma=0.02 trials=20000 seed=0
 n  k correction   power null_any analytic mc_se
 8  1 none       0.2988 0.0482 0.2930 0.0032
 8  1 bonferroni 0.2988 0.0482 0.2930 0.0032
 8  3 none       0.2942 0.1427 0.2930 0.0032
 8  3 bonferroni 0.1617 0.0515 0.1637 0.0026
32  1 none       0.8091 0.0482 0.8074 0.0028
32  1 bonferroni 0.8091 0.0482 0.8074 0.0028
32  3 none       0.8075 0.1427 0.8074 0.0028
32  3 bonferroni 0.6671 0.0515 0.6680 0.0033
```

This simulates a **Gaussian mean test with known SD**, not our sign test and not the uncertainty of real GPT training. Under its assumed difference **0.01** and SD **0.02**, increasing sample size from eight to thirty-two materially improves power. Correcting a family of three reduces power for each alternative while controlling the chance of any null rejection. `mc_se` is simulation error from finite Monte Carlo trials, not training uncertainty.

The approximate single-contrast planning calculation is:

$$n\approx\left[(z_{1-\alpha/2}+z_{0.8})\sigma/|\delta|\right]^2,$$

rounded upward, giving **32** under these assumptions. A sign-test study needs sign-test power planning instead. Do not paste this sample size into a different test without checking its operating characteristics. Also avoid “observed power” computed from the same noisy estimated effect as if it added independent evidence; use intervals and prospective sensitivity analysis instead.

### One Bayesian comparison, with an explicit prior

A **Bayesian posterior** combines a likelihood with a prior distribution. Here the parameter is the probability that the interaction is positive for a nonzero seed contrast. Start with a uniform Beta(1,1) prior. Two positive and six negative contrasts yield Beta(3,7). The posterior mean is **0.3**, its central interval is **[0.074855, 0.600094]**, and its probability above one half is **0.089844**.

Those statements depend on the Bernoulli sign model and chosen prior. They concern direction probability, not the mean interaction's magnitude and not the probability that a universal warmup–smoothing mechanism exists. The calculation illustrates how Bayesian language differs from a p-value. Changing inferential framework does not remove the need to choose an estimand or account for selective analysis.

### Run the arithmetic and the tests

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/numbers63.py > work/chapters/ch63/numbers.txt
```

By default the script reads your factorial in `work/chapters/ch63/factorial`; `--factorial runs/63/factorial` replays the reference instead.

**[run here: CPU, x86 workstation]** Exact excerpt from the reference `runs/63/numbers.txt`:

```text
interaction_sign_p=2*(1+8+28)/256=0.2890625
warmup_sign_p=2/256=0.0078125
TOY independent 20-item classification fixture (not a benchmark run)
McNemar={"wins": 8, "losses": 2, "ties": 10, "p": 0.109375, "b_only": 8, "a_only": 2, "delta": 0.3}
bootstrap={"mean": 0.3, "low": 0.0, "high": 0.55}
A=0.60 B=0.90 relative_error_reduction=0.75
```

These are selected lines; the full file also includes the Bayesian result, all corrections, source-table arithmetic and the invalid-independent-token diagnostic. Tests exercise exact values, swapped pairs, shape errors, ties, nonfinite inputs, additive factorial identities and agreement with Chapter 42's bootstrap implementation.

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/evals/test_ch63.py -q -p no:cacheprovider
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

**[run here: CPU, x86 workstation]** `runs/63/tests.txt`:

```text
..................                                                       [100%]
18 passed in 0.38s
```

Passing these tests establishes software contracts under their fixtures. It does not establish that every future input is independent, that a chosen test is scientifically appropriate or that a benchmark measures the intended ability. Testing the calculator and validating the argument are complementary responsibilities.

## 63.5 Pre-registration for yourself

> **Mental model**
> `question → frozen decisions → collection → registered analysis → labeled exploration`
> **Model:** pre-registration preserves which choices were made before outcomes could influence them.
> **Replace:** “writing the methods afterward is equivalent to deciding them beforehand.”
> **Do now:** list every decision you could change after seeing a disappointing result.

A **pre-registration** is a time-stamped plan recorded before the relevant outcomes are observed. It is useful even when nobody requires it and even when the study is too small for a formal publication. Its purpose is to preserve the boundary between predictions and explanations. You can still explore; you must label exploration honestly.

The plan should make the final analysis executable in principle. “We will evaluate performance” is not enough. Specify the metric formula, direction, denominator, aggregation, sample unit, pairing key, handling of missing outputs, uncertainty procedure and stopping rule. Name the primary comparison and the family of secondary comparisons. Decide whether a numerical failure is an exclusion, an outcome or a reason to stop the entire study.

A **stopping rule** defines when data collection ends. In a fixed-sample design, stop after the registered number of independent units, not when a p-value first becomes favorable. If compute runs out, report the incomplete design and reason. If safety or data-integrity checks fail, stop and preserve the failure records. Statistical convenience is not the only legitimate stopping consideration, but it should not be disguised as an infrastructure problem.

The reusable [`prereg_template.md`](../code/evals/prereg_template.md) asks for the claim's scope as well as its hypothesis. This prevents a narrow protocol from acquiring a broad conclusion during writing. It also asks which budget is matched. A baseline given one default configuration and a treatment selected from an extensive search are not equally tuned merely because their final training runs took the same time.

### Worked registration for the Chapter 52 project

[Chapter 52 §52.8](52_your_research_project.md#528-a-complete-worked-plan-how-much-evaluation-changes-a-ranking) proposes studying how document subsampling changes a small-model ranking. The author's completed worked document is `prereg_ch52.md` (local/historical artifact omitted). Its status is **proposed**, because the main training study has not been run and its data manifest, final architecture and token horizon are not yet frozen.

The project compares two roughly 10M-parameter GPT recipes, with proposed learning rates **0.001** and **0.0005**. The plan reserves a separate three-pair pilot, followed by ten new main-study seed pairs. Pilot observations inform runtime and feasibility; they do not become confirmatory observations merely because including them improves the final result. These are planning choices inherited from Chapter 52, not measurements made by this chapter.

The primary quantity is baseline minus treatment token-weighted held-out NLL, averaged across seed pairs on a fixed test-document set. Positive favors treatment, explicitly opposite the factorial display convention. That sign choice is written in the plan. Document-subsampling ranking reversal is secondary and conditional on the trained checkpoints. Keeping the two outcomes separate prevents “ranking instability” from silently replacing “better average loss” as the headline when the latter disappoints.

Before freezing, fill the unresolved design fields. Which documents are licensed? What identifies a source document? What subsample fractions will be used? How many resamples? Which seeds are new? What is the resource ceiling after the pilot? A template with unanswered fields is a proposed plan, not a complete registration. The artifact says this directly so it cannot be mistaken for a finished confirmatory protocol.

The proposed Spark budget in Chapter 52 is a reader project estimate. It does not authorize this chapter to consume GPU time. This distinction belongs in a research plan because resource assumptions influence what evidence is feasible. A truthful small study is better than presenting an unexecuted expensive design as completed work.

### Amendments without rewriting history

Sometimes a registration contains a bug. Suppose the intended scorer weights by target tokens, but the implementation averages batches equally despite different lengths. Correcting that error is necessary. Preserve the original plan, record when the bug was discovered, say whether outcomes had been seen, and identify which conclusions were recomputed. Do not retain a known wrong analysis merely to claim compliance.

Other changes are scientific rather than corrective. Replacing the primary metric after seeing its result starts a new exploratory analysis. Extending the training horizon because the treatment looks promising changes the experiment. Those analyses can be valuable, but they need new labels and usually fresh confirmation. The goal is not bureaucratic immobility; it is an honest history of how evidence affected decisions.

For the factorial, the preregistration hash was recorded in the run configuration before results were produced. That is useful local provenance, though not equivalent to an independently time-stamped public registry. A private file and its hash can show internal consistency; they cannot alone prove when an author first learned an outcome. State the strength of the evidence rather than overselling the mechanism.

## 63.6 Reproducibility audits: execute the evidence chain

See [§P5.1](00_phd_research_5_citations_and_sources.md#p51-what-a-citation-claims)/[§P5.10](00_phd_research_5_citations_and_sources.md#p510-auditing-your-citations-before-submission).

> **Mental model**
> `claimed result → pinned source → environment → command → outputs → recomputation`
> **Model:** a reproduction audit tests specific links in the evidence chain and reports each link separately.
> **Replace:** “the repository imports, therefore the paper is reproduced.”
> **Do now:** write the exact scope of the result you will attempt to reproduce.

A **reproducibility audit** checks whether a result can be traced and, where feasible, regenerated from specified materials. It should distinguish artifact inspection, rerunning released code, independently implementing a method and testing generalization. These are different levels of evidence. [Chapter 49 §49.1](49_reproducing_papers.md#491-why-reproduction-teaches-research) introduces that distinction; here we apply it to two concrete repositories.

**[from docs]** The historical [ML Reproducibility Challenge instructions](https://reproml.org/iclr_2019/) ask reports to explain their target questions, methodology, implementation, findings and reproducibility conclusions rather than reduce the investigation to pass/fail. We borrow that report structure, not a claim that our exercise is an official challenge submission or follows a current submission deadline.

### A ten-step audit protocol

| Step | Action | Evidence to preserve |
|---|---|---|
| 1 | Identify the exact claim and smallest executable slice | A scoped sentence and source location |
| 2 | Pin the repository and source version | Commit ID, relevant file hashes and license |
| 3 | Inventory environment assumptions | Interpreter, packages, architecture and device |
| 4 | Read the setup and command literally | README excerpt and any adaptation |
| 5 | Verify data or example inputs | Bytes, source and transformation rules |
| 6 | Execute the documented path within a resource bound | Command, exit status, stdout and stderr |
| 7 | Compare outputs at the correct precision | Expected versus observed values and tolerances |
| 8 | Run independent checks or upstream tests | Test output and what those tests actually cover |
| 9 | Investigate discrepancies without erasing them | Failure record, minimal explanation and scope impact |
| 10 | Publish a bounded verdict | Reproduced links, unresolved links and next decisive check |

An audit is an experiment about an artifact. Its adaptation choices need the same care as model experiments. If you skip an installation step because the dependency is already present, say so. If you use the source checkout instead of a package release, pin the source. If you cannot access data, classify the missing link rather than substituting a convenient dataset while retaining the original claim.

### External audit: micrograd

We chose [karpathy/micrograd](https://github.com/karpathy/micrograd), a small scalar automatic-differentiation implementation. The scope is its README arithmetic/gradient example and upstream CPU tests. It is not a reproduction of a large-model paper, a training-curve claim or the notebook's plotted classifier. This narrow scope makes a complete, inexpensive audit possible.

Clone the source into your chapter directory. It is a separate Git repository, so keep it out of this repository's commits; it is listed in `.gitignore` for that reason.

```bash
git clone --depth 1 https://github.com/karpathy/micrograd.git work/chapters/ch63/micrograd
```

**[run here: CPU, x86 workstation]** The author's clone, recorded in `runs/63/clone.txt` (it used `runs/63/micrograd`):

```text
Cloning into 'runs/63/micrograd'...
```

The recorded commit is `7bc720e951fe422b8f8814aa5aa1b64121d26b4c`. A shallow clone of a moving branch alone is not a reproducibility identifier; the recorded commit and archived README hash supply the missing identity. The audit script extracts the first Python example directly from that README, executes it from the source checkout and then runs the upstream test command using the existing interpreter.

The README's package-install instruction was not executed. We made the checkout importable through the subprocess working directory and `PYTHONPATH`, with dependencies already in the repository environment. This is a declared source-execution adaptation. It tests the pinned source, not the installability of a published package or a fresh dependency resolution. No dependency installation was needed.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/audit63.py --repo work/chapters/ch63/micrograd \
  --out work/chapters/ch63/audit > work/chapters/ch63/audit.txt 2>&1
```

If your clone has moved on from the recorded commit, your `commit=` line will differ; that difference is itself an audit finding. To check out exactly the audited source, run `git -C work/chapters/ch63/micrograd fetch --depth 1 origin 7bc720e951fe422b8f8814aa5aa1b64121d26b4c` and then `git -C work/chapters/ch63/micrograd checkout 7bc720e951fe422b8f8814aa5aa1b64121d26b4c`.

**[run here: CPU, x86 workstation]** Excerpt from the reference `runs/63/audit.txt`:

```text
micrograd commit=7bc720e951fe422b8f8814aa5aa1b64121d26b4c README example exit=0
24.7041
138.8338
645.5773
..                                                                       [100%]
2 passed in 0.47s
Chapter 49 legacy audit exit=1
Chapter 49 jobs=12 successful=12
Chapter 49 cells=12 complete=12 token_checks=12 compute_checks=12 source_checks=0
```

The three displayed values agree with the README's forward result and two gradients at the displayed precision. The upstream tests compare gradients with PyTorch. This supports the audited example and test cases. It does not prove every possible expression graph is correct. Repeated backward calls, unsupported operations or other graph structures need their own contracts before stronger claims are made.

The environment record reports Python **3.13.5**, PyTorch **2.14.1+cpu**, NumPy **2.5.3**, SciPy **1.18.1** and pytest **9.1.1**, on x86_64. These are observed package strings, not installation recommendations. `lm_eval` was not installed on this workstation; Chapter 58 uses it on the Spark. The cache inspection found GPT-2, but not Qwen2.5-0.5B; Qwen3-0.6B was present. The audit and factorial required none of those pretrained weights.

The discrepancy ledger has a modest verdict: the README example and upstream tests reproduce in the existing source environment; package installation and notebooks were not attempted. Reporting the omissions is part of completing the audit, because otherwise “we ran the README” would imply more than actually happened.

### Internal audit: Chapter 49's scaling reproduction

The Chapter 49 audit found two distinct problems. First, its existing checker raises an assertion because it expects a link to Chapter 50 to remain missing. That chapter now exists. This is a stale documentation assumption, not evidence that the scaling measurements are false. The exact traceback is retained in `audit49-legacy.txt`; the audit does not patch someone else's chapter to make the historical check green.

Second, every archived cell's `train_gpt.py` hash differs from the current source. The stored hashes for `scaling49.py` and `my_gpt.py` match. Consequently, none of the **12** cells passes the combined all-source-hashes-unchanged check. This is stronger than a missing-link issue: it means the current checkout is not byte-identical to the recorded execution environment. It still does not tell us whether the source change affects the claimed measurement.

Other evidence passes. All **12** archived jobs have successful exit codes. All **12** result records say complete. For every cell, the token count equals steps times batch times block length, and the compute proxy equals `6 × parameters × tokens`. Those checks establish internal arithmetic consistency of the recorded study. They do not rerun training or independently validate every archived loss.

The appropriate next step is to recover the historical source corresponding to the stored hash, diff the changed trainer and identify whether the imported functions used by the scaling run changed. If only unrelated code changed, the scientific consequence may be small; if batching or scheduling changed, reproducing with current code may answer a different question. Until that analysis is performed, mark exact current-source reproduction unresolved.

This is why an audit report needs separate columns for artifact identity, execution success, metric consistency and scientific replication. A single green/red badge would either conceal real source drift or imply the entire study failed because a documentation assertion aged badly. The useful report preserves both facts and prioritizes the next discriminating check.

### What a release should make easy

For your own project, release the configuration used by the run, per-unit outcomes, aggregation code and an exact source identifier. Keep timestamps and hardware information, but do not treat them as substitutes for data identity. A checkpoint filename called `best` is not a selection rule. Record what was monitored, which checkpoints were considered and how the chosen one was selected.

A fresh-checkout smoke test should be small and explicit about its scope. It may verify that a released scorer recomputes a table from archived predictions without retraining. That is a valuable result. A full training reproduction is a different target with a different budget. [Chapter 50 §50.6b](50_producing_public_work.md#506b-engineering-practice-for-research-code) connects this distinction to engineering practice: CI protects contracts, while research validation examines the inference those contracts support.

## 63.7 Leaderboard forensics: investigate the ranking process

> **Mental model**
> `training exposure + evaluation protocol + selection process → leaderboard score`
> **Model:** a ranking is the outcome of a measurement and selection process, not a context-free ordering of intelligence.
> **Replace:** “a higher leaderboard position is a universal capability claim.”
> **Do now:** find the leaderboard's comparison population, uncertainty definition and submission-selection rules.

A **leaderboard** orders systems by a scoring procedure. Its usefulness depends on how closely that procedure matches your question and on whether the submitted systems were selected using the same test. A model can be excellent for the benchmark and mediocre for your application without either measurement being fraudulent. Different populations, scoring rules and operating budgets can produce different rankings.

**Benchmark saturation** means the measured scores become too concentrated near a ceiling to distinguish improvements usefully. A saturated benchmark may still catch regressions. It may no longer measure the frontier behavior researchers want to compare. Before replacing it, inspect whether the ceiling reflects solved tasks, easy scoring, narrow coverage or exposure to the test material.

**Goodhart's law**, in this context, is the warning that optimizing a proxy can weaken its relationship to the intended objective. You can observe the problem locally: if you repeatedly change prompts against a held-out set, that set becomes part of development. Calling the final prompt “zero training” does not restore the set's independence. Prompt search consumed information from the evaluation just as parameter search would.

### Contamination: evidence of exposure is not a binary oracle

**Contamination** is overlap or information leakage between evaluation material and the process used to develop a system. It may involve exact test examples, paraphrases, answer explanations, related source documents or repeated feedback from the evaluation itself. Distinguish possible exposure, observed overlap, memorization evidence and causal score inflation. These are related but not identical claims.

[Chapter 42 §42.4](42_evaluation.md#424-contamination-and-goodharts-law) provides the local n-gram scanner in `code/eval/contamination.py`. An **n-gram** is a contiguous sequence of tokens. Exact overlap is interpretable and inexpensive, but common phrases create false alarms and paraphrases evade exact matching. Report normalization, tokenization, n-gram length and what corpus was searchable. “No match” means no match under that search, not proof that a closed training corpus was clean.

**[from docs]** [Rethinking Benchmark and Contamination for Language Models with Rephrased Samples](https://arxiv.org/abs/2311.04850) examines why surface-form matching can miss rephrased contamination and studies semantic detection. Embedding retrieval can identify candidate semantic neighbors, but similarity is not proof of training membership. Inspect candidates and calibrate thresholds with known matches and unrelated examples before reporting an exposure rate.

**[from docs]** [Investigating Data Contamination in Modern Benchmarks for Large Language Models](https://arxiv.org/abs/2311.09783) proposes test-set slot guessing: mask part of benchmark material and investigate whether the model can recover it. This is a guided-prompting probe. Unexpectedly exact reconstruction can motivate further investigation, but a correct completion may also follow from task structure or public knowledge. Negative controls and a clearly specified reference distribution are essential to the inference.

These methods answer different access situations. With the training corpus available, direct overlap inspection is possible. With only a model endpoint, behavioral probes provide indirect evidence. With neither, you can assess disclosure quality but cannot certify absence of contamination. Do not represent a disclosure audit as a measurement of hidden data.

A strong contamination report preserves candidate IDs, matching method, thresholds and manual adjudication policy. It separates category-level descriptions from unnecessary reproduction of sensitive examples. For safety evaluations, describe categories and scoring decisions without publishing harmful test content. The same principle supports reproducibility while keeping harmful material out of the published record.

### The evaluation-gaming catalogue

| Practice | Why the displayed score can mislead | Audit response |
|---|---|---|
| Prompt tuning on the test | The final prompt incorporates test feedback | Separate development and final evaluation; disclose trials |
| Selective seeds | A favorable realization is presented as the method | Retain all registered seeds and failure records |
| Metric switching | The headline metric is chosen after outcomes | Preserve primary/secondary labels and amendments |
| Checkpoint selection on test results | Repeated test queries become model selection | Use validation for selection and a fresh final test |
| Dropping timeouts | Quality is calculated only on completed easy cases | Score availability and task quality with a declared policy |
| Unequal generation budgets | More sampled attempts buy apparent capability | Report attempts, tokens, tools and selection procedure |
| Judge-aligned style | Polished responses exploit evaluator preferences | Validate judges against independent human/task evidence |
| Selective benchmark slices | The system's favorable domain becomes the headline | Publish the selection rule and complete slice results |

Not every instance is deliberate gaming. A researcher may tune a prompt to repair a formatting bug and forget that the test is now development data. The correction is the same: disclose the interaction with the benchmark, narrow the claim and collect fresh evidence where needed. Accusations about intent require evidence beyond a score anomaly.

### Arena and Elo-style ratings

**[from docs]** [Chatbot Arena](https://arxiv.org/abs/2403.04132) studies pairwise human-preference comparisons and statistical ranking. A reader should inspect the rating model and uncertainty procedure used by the specific leaderboard snapshot. Do not assume every board labeled “Arena” implements classical online Elo updates or keeps the same estimator over time.

For the familiar Elo logistic mapping, a rating difference $d$ implies predicted pairwise win probability

$$P(A\text{ beats }B)=\frac{1}{1+10^{-d/400}}.$$

Our arithmetic example gives **0.640065** for a **100-point** difference. This is a worked property of that mapping, not an observed probability for any named models. The arbitrary location of the rating scale does not imply an absolute capability unit. The transformation also does not make the preference population representative of your users.

Confidence intervals on ratings and confidence intervals on rank answer different questions. Rank is affected by every nearby competitor and by which systems entered the pool. A wide range of possible ranks can coexist with a reasonably precise rating if many models are close. Conversely, a visually decisive ranking can depend on a narrow prompt mixture. Ask whether uncertainty comes from resampling votes, users or conversations, and whether repeated contributions create dependence.

Do not use overlap of two separate marginal intervals as the definitive test of their difference. Ratings fitted jointly share uncertainty. A paired or joint comparison needs that covariance. Similarly, model A's rank this month and last month may differ because the competitor set or vote distribution changed, not because A's weights changed.

### What a trustworthy report exposes

**[from docs]** The [NeurIPS paper checklist](https://neurips.cc/public/guides/PaperChecklist) asks authors to address claims, limitations, reproducibility details, statistical reporting and compute resources, among other topics. Treat it as a disclosure aid. A checked box is not independent verification, and an honest “not applicable” is better than an unsupported claim of completeness.

For this chapter's purposes, a trustworthy report permits another person to identify the protocol, recompute an aggregate, understand the variance source and distinguish planned from exploratory conclusions. It also states what cannot be inspected. That is more informative than insisting every artifact must be public when licensing, privacy or infrastructure prevent full release.

### Frameworks are infrastructure, not exemptions from audit

The following descriptions are **[from docs]**, fetched and archived in the source manifest. They identify what evidence to inspect; no framework below was installed or benchmarked by this chapter.

| Resource | Relevant role | What the reviewer still needs |
|---|---|---|
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | Task configurations and language-model evaluation | Exact revision, task settings and per-item records |
| [HELM](https://crfm.stanford.edu/2022/11/17/helm.html) | Scenario-based evaluation across multiple dimensions | Chosen scenarios and aggregation rationale |
| [Inspect AI](https://inspect.aisi.org.uk/) | Dataset, solver and scorer evaluation workflows | Task code, logs and scorer validation |
| [OpenAI Evals](https://github.com/openai/evals) | Evaluation framework and registry | Concrete evaluation implementation and data version |
| [BIG-bench](https://github.com/google/BIG-bench) | Broad task collection | Task selection and protocol consistency |
| [HumanEval](https://github.com/openai/human-eval) | Functional evaluation of generated code | Sampling budget, tests and execution isolation |
| [MT-Bench](https://github.com/lm-sys/FastChat/tree/main/fastchat/llm_judge) | Multi-turn evaluation with judge tooling | Judge identity, prompts and order controls |
| [SWE-bench](https://www.swebench.com/) | Repository issue-resolution evaluation | Dataset variant, environment and patch execution evidence |
| [Ragas](https://docs.ragas.io/en/stable/) | Evaluation tooling including retrieval/generation workflows | Metric definition and judge/model dependencies |
| [promptfoo](https://www.promptfoo.dev/docs/intro/) | Configured prompt and model evaluation | Assertions, providers, inputs and stored outputs |
| [Hypothesis](https://hypothesis.readthedocs.io/en/latest/) | Property-based software testing | Properties that encode meaningful contracts |

A familiar harness name can reduce implementation burden. It cannot establish that the selected task supports the intended claim. Likewise, a property-testing library can discover edge cases, but it cannot choose the scientific property for you. That boundary is the connection between software testing and evaluation research throughout this Part.

## 63.8 Reviewing: turn uncertainty into an actionable request

> **Mental model**
> `claim → supporting evidence → limiting assumption → smallest decisive request`
> **Model:** a useful review identifies the inference at risk and the evidence that would resolve it.
> **Replace:** “a good review lists every possible experiment the authors did not run.”
> **Do now:** rewrite one vague criticism as a request with interpretable possible outcomes.

A review is not a search for enough weaknesses to sound sophisticated. It is an assessment of whether the evidence supports the claims, how valuable the supported result is, and what unresolved issue most affects that judgment. A reviewer should be able to state the strongest supported conclusion before criticizing the stronger unsupported one.

Use [`eval_review_template.md`](../code/evals/eval_review_template.md). It asks for a source location and a recomputed quantity before the recommendation. That order discourages criticism based only on remembered summaries. The template also separates an implementation correction from a request for broader generalization, because their cost and scientific importance differ.

### Worked review: the Chinchilla explainer against its PDF

The reviewed passage is “What they showed (numbers)” in the local [Chinchilla explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md). We checked it against the local PDF's Table 2, Table 6 and surrounding discussion. The explainer's allocation exponents and its distinction between the MMLU abstract and table agree with the extracted paper text. This is a source-fidelity check, not an independent reproduction of those model runs.

**Strength:** the explainer distinguishes a compute-allocation claim from deployment optimality, and it does not silently replace Table 6's **67.6%** with the abstract's **67.5%**. This preserves a discrepancy that a reader might otherwise mistake for our transcription error. It also points toward the scaling sweeps rather than treating the downstream table as the whole argument.

**Limitation:** a casual reader could still compress “comparable training compute” into “all other factors were identical.” The review should request a sentence directing readers to the paper's recipe differences and explaining that rounded `6ND` arithmetic is not exact compute accounting. This is a modest editorial correction tied to a concrete inferential risk.

**Permitted conclusion:** the reported scaling analyses and large-model comparison support a different parameter/token allocation under the studied recipes and budget model. The evidence does not establish a universal optimum for every tokenizer, repeated-data regime, inference workload or small training run. That narrower sentence remains scientifically meaningful.

**Requested next experiment:** if the author's new claim is about tiny repeated-data training, run an explicitly scoped allocation sweep in that regime with matched schedule horizons and source-separated evaluation. Do not demand another enormous model merely because the original study used one. The size of the follow-up should follow the disputed inference.

The author's full review artifact is `eval_review.md` (local/historical artifact omitted). Its status is a worked editorial/source review. It does not claim that we independently reran Chinchilla or resolved every discrepancy in the original paper.

### Responding to critiques of your own work

A response should say whether you agree, identify the relevant evidence and explain what changed. Avoid treating every criticism as a request for an additional benchmark. Some criticisms require a narrower sentence, a missing denominator or an archived configuration. Others invalidate the comparison and require new data.

For our factorial, a reviewer might say: “Your interval excludes zero, so why do you report no significant interaction?” A sound response is: “The preregistered primary test concerned sign probability and gave **p=0.2890625**. The descriptive interval concerns the mean and may have poor small-sample coverage. We now state that distinction beside both results.” This addresses the actual confusion without changing the test after the fact.

Another reviewer might say: “Your paper-text split does not test document generalization.” Agree. It does not. The correction is to limit the claim and propose a new document-separated study. Rebranding windows as independent documents would make the statistical story worse, even if it produced narrower intervals.

A third might challenge equal compute. Respond with the actual budget definition: equal architecture and target-token count, a recorded proxy and elapsed costs, with smoothing overhead and learning-rate exposure not equalized. If their scientific question requires a different resource constraint, specify the additional experiment rather than insisting one definition of fairness answers every question.

**Reviewing for a venue.** The NeurIPS review form, its paper checklist and a full worked review scored against a published critique are [PhD research 3 §P3.5–P3.7](00_phd_research_3_phd_research_in_ai.md#p35-what-reviewers-actually-check).

### 🛠 Build: the artefact

Keep your factorial run, `prereg_factorial.md`, `results.md`, three-table critique, proposed Chapter 52 registration, worked review, abstract and completed log under `work/chapters/ch63/`, with a `README.md` line for each. Compare with the author's bundle in `runs/research/reference/ch63/`; do not copy it. The artifact is done when another reader can identify the primary estimand, recover every quoted measurement and explain at least one conclusion the experiment does **not** support. Check your work with the chapter's checker plus three stricter lines:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/check_ch63.py && .venv/bin/python - <<'PY'  # stricter check
import json, pathlib, re
d = pathlib.Path('work/chapters/ch63')
assert json.loads((d / 'factorial/config.json').read_text()).get('preregistration'), 'unregistered run: keep it renamed (factorial_unregistered/), write prereg_factorial.md, rerun into factorial/'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', (d / 'log.md').read_text(), re.M | re.I), 'score the prediction hit / near / miss'
ref = pathlib.Path('runs/research/reference/ch63/abstract.md').read_text().split('. ')
assert not any(len(x) > 40 and x in (d / 'abstract.md').read_text() for x in ref), 'abstract.md reuses a sentence of the model abstract'
print('Chapter 63 done-when: PASS')
PY
```

**Done when** that prints `Chapter 63 done-when: PASS`. On a fresh clone `check_ch63.py` fails and lists what is missing; the stricter lines then reject an unregistered run, an unscored log and an abstract that reuses the model's sentences. It does not assign scientific merit. The author's chapter and evidence checks run with `--reference` (authoring-time output in `runs/63/chapter_check.txt`); it now also reports source drift in `factorial63.py`, whose output defaults changed after the reference run, which is the distinction §63.6 draws: drift is reported, then assessed, not hidden.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of why compute-matched comparisons matter, using *your* cell means. Skeleton: **claim**—an improvement must be interpreted under a resource constraint; **why**—more training, tuning or inference can explain a gain; **evidence**—your four-cell table separates smoothing from warmup while holding target tokens fixed, and your registered test; **caveat**—equal tokens are not exact equal operations or equal search cost, and eight seeds on one document is a narrow base.

Whiteboard task: draw the four cells, label both conditional smoothing effects, subtract them to form the interaction, and mark which resources were controlled. Then explain why the diagonal contrast cannot identify smoothing alone.

Write a 150-word abstract of your own run in `work/chapters/ch63/abstract.md`, with your prediction's fate. The author's measured abstract, as a model of structure rather than text to copy:

> We evaluated whether warmup changes the effect of label smoothing in a small character language model using a paired factorial design. Eight seeds covered all combinations while architecture, target tokens, and evaluation positions remained fixed. The mean interaction was negative, but the preregistered exact sign test did not reject equal directional probability. A descriptive bootstrap interval for the mean excluded zero, illustrating that different estimands and procedures can support different summaries. Comparing only diagonal cells would incorrectly attribute a loss increase to smoothing, whereas its conditional mean effects were negative. Comparing each model's training objective also changed the apparent result because smoothing changes the scoring target. External repository tests reproduced their documented example, while an internal audit exposed stale documentation assumptions and source drift. These findings support careful protocol reconstruction, not general recommendations about transformer optimization. Broader claims require independent documents, justified horizons, replication, and explicitly defined resource constraints first.

Discussion questions: **Why not train only the two diagonal cells?** *Because a bundled difference cannot separate the factors or identify their interaction.* **Why not call the bootstrap interval the primary test?** *Because that would change the registered analysis after seeing the outcome, and the mean and sign probability are different estimands.* **What would most improve generalization evidence?** *A new, registered experiment with separate source documents and a justified training horizon, not more resampling of the same observations.*

**The senior-researcher follow-up:** “Your interval excludes zero and your sign test does not reject. Which one goes in the abstract's first sentence, and what would you run next to make the disagreement go away?” *A good answer leads with the registered test, names the two estimands (mean versus sign probability), and proposes a power-planned replication on new seeds with the same registered rule, not a switch of primary analysis.*

### 📓 Act: the researcher's log

Write `work/chapters/ch63/log.md` with the [log template](../code/research/research_log_template.md) fields: date, question, prediction (as frozen), design, result (link `results.md` and `factorial.txt`), surprise and next. **Score the prediction** on a `Prediction score:` line: **hit** if both your interaction call at the registered threshold and your smoothing direction match the result, **near** if one does, **miss** if neither; add the word `correct` or `wrong` for each part, which `check_ch63.py` looks for. Only then compare with the author's `log.md` (local/historical artifact omitted). The author's prediction, frozen in `prereg_factorial.md` (local/historical artifact omitted) before the run, was no significant interaction and higher hard-label loss with smoothing. Scored honestly, the predicted non-rejection was correct, while the predicted positive smoothing mean was wrong: a near. The surprising disagreement between mean interval and sign test is a reason to examine the estimand, not a reason to erase one result.

Open questions: would longer training reverse the warmup effect ([Chapter 47 §47.7](47_how_research_works.md#477-negative-results-stop-the-claim-before-it-consumes-the-project))? How much uncertainty comes from new documents rather than new seeds ([Chapter 52 §52.8](52_your_research_project.md#528-a-complete-worked-plan-how-much-evaluation-changes-a-ranking))? Which schedule and corpus assumptions govern allocation rules ([Chinchilla explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md))? Does Holm-correcting the Chapter 58 Qwen comparisons across its three tasks change any conclusion ([Chapter 58](58_building_evals_from_scratch.md); per-item records in `runs/58/qwen*/`)?

**Submit for critique:** render the prompt with `.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/chapters/ch63/log.md ABSTRACT=work/chapters/ch63/abstract.md RESULTS=work/chapters/ch63/results.md RAW=work/chapters/ch63/factorial.txt > work/chapters/ch63/critique_prompt.txt` and paste it with [`rubric.md`](../code/research/rubric.md) ([`critique_prompt.md`](../code/research/critique_prompt.md)). Record the critique and a three-line response: agree; disagree with evidence; next decisive step. Our portfolio contains an explicitly labeled author self-critique, not an invented independent reviewer endorsement.

## 63.9 Troubleshooting and FAQ

> **Mental model**
> `unexpected finding → check contract → locate discrepancy → repair or narrow claim`
> **Model:** a failed check identifies a question to investigate, not a result to hide.
> **Replace:** “rerun until the table looks plausible.”
> **Do now:** preserve the failing output before changing either the code or the interpretation.

| Symptom or question | Likely issue | Next action |
|---|---|---|
| 1. Bootstrap excludes zero but sign test does not reject | Different estimands and small-sample behavior | Report both; retain the registered primary analysis |
| 2. Smoothed loss appears much worse | Different target distributions were scored | Recompute every model with the same primary scorer |
| 3. A diagonal comparison reverses the story | Two factors changed together | Evaluate all factorial cells |
| 4. Thousands of tokens give implausibly narrow intervals | Tokens/windows treated as independent units | Identify seed/document clustering before resampling |
| 5. More bootstrap draws do not stabilize the scientific conclusion | Too few independent observations | Collect new units, not merely more resamples |
| 6. A corrected p-value exceeds one | Missing cap or wrong implementation | Use tested adjustment code and preserve input ordering |
| 7. BH appears less conservative than Holm | Different error targets | State FDR assumptions and family-wise requirements |
| 8. The baseline was less tuned | Unequal search budget | Match or disclose tuning effort; scope the comparison |
| 9. An audit fails after documentation grows | Stale structural expectation | Preserve failure and distinguish it from numerical validity |
| 10. Archived source hashes differ | Current code is not execution-identical | Recover historical source and inspect the relevant diff |
| 11. A clone runs but installation was skipped | Source execution is narrower than package reproduction | Record the adaptation and untested installation path |
| 12. No n-gram matches were found | Search coverage may be incomplete | Report corpus access, normalization and detection limits |
| 13. Arena rank changes with fixed weights | Pool, prompt mixture or uncertainty changed | Compare dated protocols and joint rating evidence |
| 14. A comparison you need has no per-item records | Only aggregate scores were saved | Mark the analysis pending and rerun with item-level output; never synthesize observed scores |
| 15. The factorial refuses its output directory | Deliberate overwrite protection | Choose a new `--out` and log name; retain the original record |

A negative result is not the same as an equivalence result. To establish that an effect is small enough to ignore, register an equivalence margin and an appropriate procedure with sufficient precision. Failing to reject a zero-effect null does not place the true effect inside that margin. In our example, the small sample and conditional corpus limit the strength of both positive and negative interpretations.

A final review habit is to write the conclusion before adding adjectives. State the quantity, unit, comparison and condition. Then state the uncertainty and the unresolved alternative. If you cannot write those sentences without relying on the leaderboard's boldface, return to the protocol rather than polishing the prose.

## ✅ Check yourself

1. **What does an interaction measure?** *How the effect of one factor changes across levels of another; here the difference between two conditional smoothing effects.*
2. **Why is the diagonal difference not the smoothing effect?** *Warmup also changed, so the difference bundles both interventions.*
3. **What does exact McNemar use?** *The two discordant counts among paired independent binary outcomes, conditional on their total.*
4. **Why can the sign test and mean bootstrap disagree?** *They target different properties and use different information; small-sample interval coverage also matters.*
5. **What does Holm control?** *The family-wise probability of one or more false rejections, given valid individual p-values.*
6. **Does a failed Chapter 49 documentation assertion refute its scaling result?** *No. It identifies a stale checker; source drift and arithmetic consistency require separate assessment.*
7. **Does no detected contamination establish no exposure?** *No. The conclusion is limited by corpus access, matching method and detection sensitivity.*
8. **What makes a registration prospective?** *Its consequential decisions are fixed before observing the relevant outcomes, with amendments and exploratory analyses disclosed.*

## Sources

Every page below was opened on 2026-12-08 unless its entry says otherwise. Chapter-internal evidence (run logs, receipts) is cited where it is used and is not repeated here.

**Primary sources**

1. Vaswani et al., [“Attention Is All You Need”](https://arxiv.org/abs/1706.03762), accessed 2026-12-08 (abstract: 28.4 BLEU English-to-German, 41.8 English-to-French; the Table 2 rows are read from the local `paper/attention_is_all_you_need.txt`). Used in §63.2.
2. NeurIPS, [Paper Checklist Guidelines](https://neurips.cc/public/guides/PaperChecklist), accessed 2026-12-08. Items include Limitations, Experimental Setting/Details and Experiment Statistical Significance. Used in §63.7.
3. [ML Reproducibility Challenge](https://reproml.org/), accessed 2026-12-08 (home page; the chapter links the ICLR 2019 edition page, not re-opened).
4. UK AI Security Institute, [Inspect](https://inspect.aisi.org.uk/), accessed 2026-12-08. A task combines datasets, solvers and scorers.
5. OpenAI, [evals README](https://github.com/openai/evals), accessed 2026-12-08. “A framework for evaluating LLMs and LLM systems, and an open-source registry of benchmarks.”
6. Google, [BIG-bench README](https://github.com/google/BIG-bench), accessed 2026-12-08. A collaborative benchmark with more than 200 tasks.
7. [Ragas documentation](https://docs.ragas.io/en/stable/), accessed 2026-12-08. Evaluation tooling for LLM applications.
8. Hypothesis project, [API reference: settings](https://hypothesis.readthedocs.io/en/latest/reference/api.html), accessed 2026-12-08. `max_examples` default 100; `deadline` default 200 ms (none on CI); `derandomize` seeds from a hash of the test function; `database=None` stores nothing; failing cases are shrunk to a minimal example.

**Secondary sources to expand with**

- Benjamini and Hochberg (1995), Holm (1979) and McNemar (1947): the corrections and paired test replayed in this chapter.
- Dror et al., “The Hitchhiker's Guide to Testing Statistical Significance in NLP” (ACL 2018); Dietterich, “Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms” (Neural Computation 1998).
- Lakens, “Sample Size Justification” (Collabra 2022), and Nosek et al., “The preregistration revolution” (PNAS 2018).

**Unverified claims**

- Not re-opened in this pass, so (unverified) today: the Chinchilla paper, arXiv 2311.04850, 2311.09783 and 2403.04132, the Llama 3.2 model card, the FastChat judge directory, the HELM post and the micrograd repository. The SWE-bench site loaded only its leaderboard header in this pass, and the promptfoo pages were not opened; the one-line descriptions of those two in the public-tools table are (unverified) here.

Previous: [Chapter 62: Project — the test and eval suite for this repository, built ←](62_project_test_and_eval_suite_for_this_repo.md)

Next: [Chapter 38: Study guide: how to learn all of this →](38_study_guide.md)
