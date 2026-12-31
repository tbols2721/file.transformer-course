# Chapter 58: Building evaluations from scratch

> **Level:** 301. Assumes Chapter 42, Chapter 47 §47.4, and the Python and probability foundations.
> **Goal:** Design a measurement question, write and inspect its items, implement its scorers and harness, run local models, and defend the resulting estimate with appropriate uncertainty.
> **Code:** [`code/evals/harness.py`](../code/evals/harness.py), [`scorers.py`](../code/evals/scorers.py), [`build_items.py`](../code/evals/build_items.py), and [`test_ch58.py`](../code/evals/test_ch58.py). Evidence: `runs/58/REPORT.md` (local/historical artifact omitted) · notebook: [notebooks/nb58_building_evals.ipynb](../notebooks/nb58_building_evals.ipynb)
> **Time:** A multi-session laboratory. Read and implement the measurement contract before spending model compute. Actual reference-run durations are recorded below; they are not estimates of your learning time.

---

Chapter 42 taught you to interpret evaluation results. This chapter makes you the person responsible for producing them. That responsibility begins before inference. Someone must decide which ability matters, choose examples that expose it, establish accepted answers, specify failure behavior, and make the experiment recoverable. A command that prints a benchmark score performs only part of that work.

We build three local teaching evaluations: arithmetic with an optional scratchpad, instruction following with mechanically checkable constraints, and answering questions from supplied paper explainers. These are deliberately small enough to inspect. They are not replacements for public benchmarks. Their value is that you can account for every item, response, scoring decision, and denominator.

The reference execution used the Linux CLI on `example-gpu-host`, an aarch64 DGX Spark. The installed environment reported PyTorch `2.14.1+cu130`, Transformers `5.18.0`, lm-eval `0.4.13`, datasets `5.1.0`, and sacrebleu `2.6.0`. These are **[run on the Spark]** observations, preserved in the report. The reference run downloaded no new weights: Qwen2.5 was already in `runs/hf_cache`, Qwen3 and MiniLM in `runs/59/model_cache`. Weights are not in git, so on a fresh clone you download them once. The adapter then loads those snapshots offline.

### One-time setup: download the models

On the Spark: `ssh spark`, then `cd ~/file.transformer`. **[run on the Spark] (unverified)**: the author's checkout already held these files, so the commands were checked against `hf download --help` and the MiniLM filter with `--dry-run`, not executed.

```bash
HF_HOME=$PWD/work/scratch/hf_cache .venv/bin/hf download Qwen/Qwen2.5-0.5B-Instruct
HF_HUB_CACHE=$PWD/work/chapters/ch59/model_cache .venv/bin/hf download Qwen/Qwen3-0.6B \
  --revision c1899de289a04d12100db370d81485cdf75e47ca
HF_HUB_CACHE=$PWD/work/chapters/ch59/model_cache .venv/bin/hf download sentence-transformers/all-MiniLM-L6-v2 \
  --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  --include '*.json' --include '*.txt' --include model.safetensors
```

About 2.6 GB (999.6 + 1519.2 + 91.6 MB by the Hub's file metadata **[from docs]**; the filter skips 885 MB of MiniLM's other formats). The pins are the reference snapshots; Qwen2.5 follows `main` (reference snapshot `7ae557604adf…`), and every report records the snapshot it loaded. Scripts that need a missing model point back here.

**Where your outputs go.** Every Chapter 58 script writes to `work/chapters/ch58/` (`--out`) and reads saved model reports from `runs/58/` (`--runs`). `runs/58/` and `runs/research/reference/ch58/` are author evidence: compare, never write. `--out` refuses every output path under `runs/`; choose another directory under `work/` for a new run.

### 🧠 Think: the question behind this chapter

A score is only as trustworthy as the instrument that produced it, and most published comparisons never show theirs. The research question is: **How much of a measured model difference survives an explicit task definition, a checked scorer, and a paired comparison?** [The chain-of-thought explainer](../paper/explainers/wei_chain_of_thought_2201.11903.md) supplies a useful motivation: changing how a model expresses an answer can change arithmetic performance without changing its weights. Chapter 42 §42.1 already challenged the belief that an accuracy is a property of a model alone. Here you construct the instrument that makes the accuracy exist. Put concretely: when two small open models answer the same 200 arithmetic items, does the gap between them measure arithmetic, or the way each model writes its final line? The answer matters beyond this chapter, because every leaderboard comparison you will read makes the same silent choice of parser.

Prediction: Qwen2.5 will correctly answer ____ percent of this chapter's arithmetic items; Qwen3 will do better / similarly / worse. Write the prediction and a reason in your log before reading the result table. Also predict whether allowing an answer letter will help. Keep that second prediction separate: it concerns the measurement interface, not just the model.

## 58.1 What an evaluation is

> **Mental model**
>
> `question → task → items → outputs → scorer → item scores → aggregation → uncertainty → report`
>
> **Model:** An eval is a measurement instrument with its own error.
>
> **Replace:** “The model has an accuracy” with “This protocol estimates performance on this item distribution.”
>
> **Do now:** Finish the sentence “I would make a different decision if this score were higher.”

An evaluation is a procedure that turns observations into evidence about a question. A **task** specifies what the model must do. An **item** is one instance of that task: an input, any provided context, accepted references or constraints, and metadata describing its origin. A **runner** presents the input to a model and records its output. A **scorer** maps that output and the item's grading information to a result. A **metric** gives the result a defined mathematical meaning. **Aggregation** combines results across items. **Uncertainty** describes how the estimate could change under a stated repetition of the experiment. A **report** preserves enough detail for somebody else to challenge the interpretation.

Do not collapse these layers. “Accuracy” is a metric, not a task. “Ask a model to judge” describes a scorer, not a target population. “Use a local server” specifies part of the runner, not the evaluation question. “We tested arithmetic” is incomplete until you say which operations, operands, response format, and scoring rules were used.

Consider the worked arithmetic expression in `ch58_stats.py`: $(27+18)\times3$. The generated example records the intermediate sum as $45$ and the reference answer as $135$. The task might ask for the integer alone, a short scratchpad ending in a designated answer line, or a choice among alternatives. Those tasks share a mathematical problem, but their observable requirements differ. A model can calculate correctly and fail to follow the output contract. Conversely, a model can emit a correctly formatted answer while calculating incorrectly.

For binary item scores, define $y_i=1$ when item $i$ passes and $y_i=0$ otherwise. With $n$ evaluated items, the sample accuracy is

$$
\widehat p=\frac{1}{n}\sum_{i=1}^{n}y_i.
$$

The hat means this is an estimate. In the Qwen2.5 arithmetic reference run, the numerator is $120$ and the denominator is $200$, so $\widehat p=0.60$. Those counts come from saved response records, not from counting lines containing the expected answer. An extraction failure remains a failed item. An infrastructure failure also remains visible, with its own error field and a failed main score. The harness never quietly shrinks the denominator to completed successes.

### Validity and reliability answer different questions

**Validity** concerns whether the measurement supports the intended interpretation. If you want to measure arithmetic reasoning but your scorer rewards any response containing a reference digit, the instrument has poor validity. The model could enumerate many answers and accidentally include the right one. If you want to measure general instruction following but all prompts use the same rigid template, the task covers a narrow part of the construct.

A **construct** is the ability or property you intend to measure, such as obeying explicit formatting constraints. It is not directly observable. You observe behaviors that provide evidence about it. **Construct validity** is the argument connecting those behaviors to that ability. It requires reasoning about what a model could exploit and what important behaviors are absent.

**Reliability** concerns stability under appropriate repetitions. A deterministic scorer can return exactly the same result on the same response every time and still measure the wrong thing. A semantically sensible model judge can vary between runs and therefore be unreliable. Reliability helps, but it cannot repair a mistaken construct. A broken ruler that consistently adds an offset is reliable in one sense and inaccurate in another.

Different repetitions reveal different errors. Resampling items asks what another sample from the same item population might show. Changing generation seeds asks how stochastic decoding changes responses. Changing annotators probes label disagreement. Changing prompt wording probes interface sensitivity. Changing hardware or software probes execution reproducibility. None of these is a substitute for the others.

| Layer | An error it can introduce | Evidence that exposes it |
|---|---|---|
| Task definition | Measures formatting while claiming reasoning | Explicit construct and exclusions |
| Item writing | Ambiguous question or wrong reference | Source-linked review and challenge items |
| Sampling | Easy examples dominate | Coverage table and slice results |
| Runner | Prompt truncation or incorrect chat template | Rendered protocol, finish reasons, configuration |
| Scorer | Accepts a contradictory answer | Negative unit tests |
| Aggregation | Changes denominator or weights | Per-item records and counted totals |
| Uncertainty | Treats correlated items as independent | Group identifiers and group resampling |
| Report | Generalizes beyond observed conditions | Narrow claim and limitations |

A number can summarize what happened under a contract. It cannot, by itself, reveal why an item failed, prove absence of contamination, establish a deployment guarantee, or certify a broad capability. Read Chapter 47 §47.8 for the transition from result to claim. Here the claim will remain attached to these local items and these model settings.

### Public evaluation projects occupy different layers

The following is a map of purposes, **[from docs]**, not a ranking or a claim that we executed these suites. [HELM](https://crfm.stanford.edu/helm/) organizes broad model evaluation. [BIG-bench](https://github.com/google/BIG-bench) collects varied tasks. [HumanEval](https://github.com/openai/human-eval) evaluates generated programs through execution, while [SWE-bench](https://www.swebench.com/) concerns resolving software issues in repository environments. Their units of work differ from our arithmetic items.

[Inspect AI](https://inspect.aisi.org.uk/) provides task, model interaction, scoring, and evaluation-log machinery. [OpenAI Evals](https://github.com/openai/evals) provides evaluation framework and registry components. [Ragas](https://docs.ragas.io/en/stable/) addresses evaluation workflows including retrieval-augmented systems. [promptfoo](https://www.promptfoo.dev/docs/intro/) supports declarative tests and comparisons of model applications. [Hypothesis](https://hypothesis.readthedocs.io/en/latest/) generates examples for property-based software testing. The last tool helps test your evaluation implementation; it does not determine whether your item bank represents the intended population.

Use established tools when their contracts match your question. Build a small harness here to learn what those tools must account for. The from-scratch exercise should make you a more skeptical user of mature harnesses, not persuade you to replace every mature component.

## 58.2 Designing a task before generating answers

> **Mental model**
>
> `decision → construct → observable behavior → sampling plan → frozen protocol`
>
> **Model:** A task is an operational definition of the question you want answered.
>
> **Replace:** “Collect some hard prompts” with “Specify which population and failure modes these prompts represent.”
>
> **Do now:** Write one supported claim and one tempting claim your task cannot support.

Start with the decision. Suppose you want to know whether a local model can answer short arithmetic questions without a calculator. You must decide whether copying a correct number from visible alternatives counts, whether a scratchpad is allowed, whether failure to produce a designated final line matters, and which operations belong to the population. These are not cosmetic choices to settle after seeing the results. They define the measurement.

Our arithmetic construct is **successful integer calculation and compliant final-answer emission under a fixed short generation budget**. We permit a scratchpad, but do not require one. We do not grade the correctness or faithfulness of its explanation. We cover addition, subtraction, multiplication, and a parenthesized addition followed by multiplication. The generator selects operands and computes references with Python arithmetic. It rejects duplicate expressions.

The instruction construct is **satisfying explicit checkable surface constraints**. It includes word counts, exact keywords, uppercase, line prefixes, a compact numeric format, and JSON fields. It excludes factual quality and literary merit. A strange sentence can pass if it satisfies the declared surface requirements. That is acceptable only because the claim names those requirements.

The paper task asks **whether the model can extract a short factual answer from a supplied explainer**. Each prompt includes the relevant source excerpt. This is neither closed-book recall nor retrieval quality. A retriever is absent by design. Chapter 35 §35.8 measured retrieval over a library; Chapter 59 will evaluate system components together. Here, removing retrieval isolates the answer-production and grading layers.

### Coverage is a design artifact

A **coverage matrix** crosses the conditions you intend to represent. A **difficulty curve** plots performance as some controlled difficulty changes. Difficulty can mean more operations, larger operands, misleading distractors, more simultaneous constraints, or longer evidence. Do not call a random assortment of prompts a difficulty curve unless the x-axis has a defined meaning.

| Local task | Designed coverage | Count | Grouping caveat |
|---|---|---:|---|
| Arithmetic | Add, subtract, multiply, two-step expression | 200 total; 50 per operation | Distinct expressions still share templates |
| Instructions | Six constraint templates, varied topic words | 60 total; 10 per template | Strong dependence within each template |
| Paper QA | Four questions from each of ten explainers | 40 total | Questions share documents and subject matter |

These counts are outputs of `build_items.py` and schema tests. They are design counts, not claims about a natural deployment distribution. Equal allocation makes comparisons across arithmetic operations easy. It also means the overall mean corresponds to an equally weighted mixture of those operations. If real traffic is mostly addition, the deployment-weighted score would differ.

Interleave the arithmetic operations in item order. Then a small `--limit` covers all operation families instead of accidentally selecting only easy addition. This is a convenience for smoke tests, not a random sampling procedure. A limited prefix is still a fixed diagnostic subset. Record its exact IDs and do not silently report it as the full task.

An **independent item** has an outcome whose dependence on other selected items is negligible for the inference you want. Distinct strings are not automatically independent. Rephrasing a question several ways can create useful robustness tests, but those variants share a parent. Assign them one group and resample the parent group if estimating uncertainty across underlying questions. Our instruction and paper reports include a second interval based on template or source-group means. The item interval remains useful as a description of this finite bank, but its population interpretation is weaker when correlations are ignored.

### Held-out means held out from a particular process

A held-out set is withheld from a named optimization process. Separate training data from development data used to select prompts, scorers, and hyperparameters. Keep a final test set inaccessible until those choices are fixed. Once you repeatedly inspect failures and adjust the system to them, that set has become development feedback even if the directory is still named `test`.

The local files use `split: test` to enforce the harness contract. They are also public teaching artifacts whose references can be read. Consequently, they are not a permanently secret acceptance test. Their useful claim is a reproducible instructional comparison, not immunity to future tuning. Before a deployment decision, write fresh held-out items, freeze them, and define who can access the answers.

The **training distribution** is the population from which training examples arise. The **evaluation distribution** is the population your test intends to represent. Distribution shift occurs when these differ. A model trained on paper prose may have useful next-token statistics without being an instruction-following assistant. Chapter 24's post-training discussion separates those abilities; do not declare that such a model “cannot reason” merely because it ignores a chat-style format.

### Leakage audit: useful evidence with a hard boundary

**Contamination** means evaluation information entered the model-development process in a way that weakens the intended holdout. Direct item copying is one mechanism. Paraphrases, near duplicates, solution explanations, and repeated prompt selection against the test are others. Chapter 42 §42.4 introduces the problem; here we execute two concrete checks.

The lexical audit reuses `code/eval/contamination.py`. It converts each document into normalized word n-grams, preserving document boundaries, and searches the item text for shared sequences. The semantic audit uses the cached MiniLM encoder on CPU. It mean-pools token representations with the attention mask, normalizes the resulting vectors, and compares them by dot product. For unit vectors that dot product is cosine similarity.

The corpus is the actual text named by the Chapter 36 `seed-0` training configuration: `paper/attention_is_all_you_need.txt`. We compare arithmetic prompts, instruction prompts, and paper questions; we deliberately do not feed the entire supplied QA evidence into the overlap query. The latter would test whether intentionally supplied context overlaps training material, a different question. The report names both the corpus and the query construction.

A positive control inserts an identical phrase into both corpus and query. A negative control uses unrelated text. Without a positive control, a clean report could simply mean the detector never matches anything. The embedding self-comparison is also saved. The observed audit summary is:

```text
leakage {"items": 300, "ngram_flags": 0, "embedding_flags": 0, "max_cosine": 0.682701, "positive_control": 1}
```

**[run on the Spark, CPU]**, excerpt from `runs/58/audit_cpu.log`. The embedding threshold was configured as `0.8`; it is a screening policy, not a calibrated probability of leakage. The encoder truncates long inputs at its configured token limit, another reason absence of a flag is weak evidence. Seventeen queries are shorter than the eight-word window and therefore cannot produce a lexical flag. A high similarity deserves inspection; a low similarity cannot exclude paraphrased or unseen contamination.

Most importantly, the audit covers the local lab corpus. We do not possess Qwen's complete pretraining data. “No local flags” must never become “Qwen is uncontaminated.” The latter is **unverified**, and the eval card says so.

### Same problem, different observation format

Generation asks the model to produce an answer string. Multiple-choice generation asks it to emit a label for one of the supplied alternatives. Log-probability scoring asks which candidate continuation receives the largest conditional probability. The final method can select an answer even when greedy generation produces introductory prose or refuses the requested label.

For a candidate token sequence $c_1,\ldots,c_m$ and prompt $x$, the unnormalized continuation score is

$$
L(c\mid x)=\sum_{t=1}^{m}\log p(c_t\mid x,c_{<t}).
$$

We compare labels `A`, `B`, `C`, `D` on the same multiple-choice prompt. The implementation scores all tokens of each label and does not divide by length. This avoids quietly changing the metric to average log probability. The probabilities are obtained from teacher-forced model outputs, not from an API's verbal confidence. Revisit Chapter 16 §16.4 and §16.7 for the probability and token-unit distinction.

The log-probability adapter tokenizes the rendered chat prefix and each continuation separately, then concatenates their IDs. That boundary is explicit. It is suitable for these answer labels; arbitrary textual continuations can have tokenization-boundary effects and need a tested boundary contract. The model's choice log scores are preserved per item so you can inspect ties and margins.

We take the same initial arithmetic subset and compare its original free generation, generated choice label, and highest-likelihood choice label. The prompt changes with the format, so this is an intervention on the evaluation protocol. It is not a pure causal estimate of a model's underlying mathematical ability.

| Response format, same Qwen3 items | N | Accuracy and item-bootstrap 95% CI |
|---|---:|---|
| free generation score | 32 | 31.2% [15.6%, 46.9%] |
| mc generation score | 32 | 0.0% [0.0%, 0.0%] |
| logprob score | 32 | 21.9% [9.4%, 37.5%] |


**[run on the Spark, GPU]**; raw rows: `runs/58/formats.json`. Free generation uses the main run's 96-token allowance; the choice-generation probe uses 16 tokens. Thus this diagnostic changes both response format and output allowance, and does not isolate a pure format effect. The table is deliberately paired by ID. Choice position is randomized at dataset construction and frozen thereafter. Distractors are near the correct answer, but their exact construction remains a feature of this task. A better distractor generator could change the result without changing any weights.

## 58.3 Writing the items

> **Mental model**
>
> `draft → reference → provenance → review → negative control → frozen item`
>
> **Model:** An item is executable evidence, not just a prompt.
>
> **Replace:** “The prompt sounds reasonable” with “Its reference and failure cases are inspectable.”
>
> **Do now:** Find one item and identify the exact source of its accepted answer.

Items can be written manually, generated from templates, proposed by a language model, or derived by perturbing existing examples. These methods trade off coverage, cost, independence, and ease of verification. None removes the need to inspect labels.

**Manual writing** is useful when the question depends on a particular source or subtle distinction. The paper QA bank was authored from named files in `paper/explainers/`. Each record stores the source path, a SHA-256 of its content, the supplied excerpt, the question, and accepted short answers. This is a reviewable draft bank. The metadata explicitly says it was authored for the chapter and has not received independent human verification. Do not convert the author's own consistency checks into a claim of human validation.

**Templated writing** makes references cheap and exact when the underlying task is formal. Arithmetic is a good fit: draw operands, construct an expression, calculate its value, and write a prompt. The generator uses a fixed random seed and rejects repeated expressions. The instruction bank varies topic words within a small set of templates. That gives controlled variation but limited linguistic diversity. The group metadata makes this limitation visible to the statistics code.

**Model-generated writing** is a proposal mechanism. Ask a generator to suggest a question, an answer, supporting evidence, and an explanation of possible ambiguity. Then hide the proposed answer from a human reviewer until they independently answer from the source. Compare answers, resolve disagreements, and only then admit the item into a release. Otherwise generator mistakes can become the ground truth against which another model is penalized.

The repository includes a review-queue example with an intentionally vague instruction: “Write a short response about attention.” “Short” has no executable boundary. The revised draft asks for an exact whitespace-delimited word count and an exact keyword. The example is labeled an authored draft, not a claim that a separate model generated and a human verified it. You should preserve that distinction in your own provenance records.

**Adversarial or perturbed items** test a specific suspected weakness. Change spacing, reorder irrelevant context, add a harmless distractor, or replace a phrase with an equivalent expression. First state the invariance you expect. If the mathematical expression and required answer are unchanged, the scorer reference should remain unchanged. If the perturbation changes meaning, it needs a new reference. Store a parent ID rather than treating variants as unrelated observations.

Run the deterministic authoring pass:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/build_items.py
```

```text
{"arithmetic": 200, "instructions": 60, "papers": 40}
```

**[run on the Spark, CPU]**; `runs/58/items.log`. Rebuilding writes exactly this chapter's task files and registry. The generator is not a training procedure. It never imports a model or touches the GPU. If you edit the generator after publishing a task, increment the task version and preserve the prior item bytes before rebuilding.

### Read the schema as a contract

The complete schema is [`code/evals/schema.md`](../code/evals/schema.md). JSONL means one JSON object per line. It permits streaming inspection and stable item boundaries without loading a large array. A registry maps task names to their files and scorer names. It includes the exact file digest, so accidental edits fail before inference.

| Field | Why it exists | What goes wrong without it |
|---|---|---|
| `id` | Joins results across models | Paired analysis silently compares different questions |
| `task`, `version`, `split` | Names the measurement contract | Training and test rows can be mixed |
| `prompt` | Preserves the exact user input | A later “equivalent” prompt cannot reproduce the run |
| `references` | Lists accepted lexical answers | Scoring depends on unstated author preference |
| `metadata.group` | Identifies shared parents or sources | Confidence intervals can be too narrow |
| `metadata.constraints` | Makes instruction checks explicit | Scorer and prompt drift apart |
| Source path and digest | Records documentary evidence | Source edits silently change the intended label |
| Author/review status | Names label provenance | Automated drafting is mistaken for expert validation |

The reference list is not a bag of hints. Each entry must be an independently acceptable answer to the actual question. For a question asking what NSP stands for, the expanded phrase is accepted. For a question asking for the special classification token, the token string is accepted. Accepting every related term would make the scorer easier while weakening the task.

Avoid asking a broad question and then grading it against one short phrase. “Explain BERT” does not have a unique normalized exact-match answer. “What does NSP stand for?” can. Task wording and scoring method must be designed together. When the construct genuinely requires synthesis, use a rubric or structured decomposition instead of pretending exact string equality measures semantic quality.

### Arithmetic and the scratchpad boundary

The arithmetic prompt says that a short scratchpad is allowed and asks for a final line beginning with `FINAL:`. This separates the observable answer from incidental numbers in the work. We neither require a long explanation nor infer hidden reasoning from generated prose. An answer with a correct final number can pass even if intermediate prose is unhelpful; a separate process-quality evaluation would be needed to judge the explanation.

The scorer accepts a plain integer as a fallback. This is intentional and documented. It gives models that comply with “answer only” a reasonable path even if they omit the marker. It does not search arbitrary text for the last number. That tempting convenience would turn unrelated trailing numbers into answers. Repeated final markers fail rather than letting the scorer select whichever one is correct.

The arithmetic choices are stored in metadata, not shown in the main generation prompt. Format experiments can therefore present the same mathematical item differently without using a second independently generated set. Keep this distinction in a future ablation: the item identity refers to the underlying problem, while the rendered prompt identifies the experimental treatment.

### Instruction following without subjective labels

The [IFEval paper](https://arxiv.org/abs/2311.07911) motivates verifiable instruction constraints **[from docs]**. Our bank is IFEval-style, not an execution or reproduction of IFEval. Its prompts, checks, and counts are local designs.

Define “word” operationally. Here the length constraints count whitespace-separated units. They do not use the model tokenizer. A hyphenated form without spaces counts as one unit, and punctuation attached to a word does not create another unit. Keyword checks use lexical word boundaries, with the case policy explicitly defined by each check. These conventions may differ from a reader's intuition, so the prompt uses “whitespace-separated words.”

For JSON, the response must parse as an object with exactly the declared keys and required values. Markdown fences do not count as JSON. Duplicate keys fail, even though some JSON parsers silently keep the final occurrence. This is a useful example of why choosing a parser is not enough: you must also define the accepted language around the parser.

An item passes only if all its constraints pass. The report also records each component check. If a response meets three of four constraints, its component fraction is $3/4=0.75$, but its strict item score is zero. Those are different metrics. Our main comparison uses strict item success; diagnostic component checks help explain failures without changing the published metric after the fact.

### Paper QA and evidence inspection

The paper bank covers the Transformer, LoRA, BERT, RAG, chain-of-thought prompting, ReAct, Switch Transformers, grouped-query attention, FlashAttention, and QLoRA. These subjects already have explainers in the repository. The questions target explicit definitions and facts in the supplied excerpts. They do not require the model to infer a benchmark result from memory.

Some accepted answers have aliases: a spelled-out count and its numeral, an abbreviation and its expansion, or a hyphenated and unhyphenated phrase. Aliases should be reviewed before the run. If you discover a valid missing alias afterward, preserve the original score, document the adjudication, revise the bank, and report both versions. Editing references until a preferred model wins is evaluation overfitting.

A model judge will later provide a second view of the answers. That does not retroactively certify the reference bank. The programmatic result is a lexical contract; the judge estimates semantic acceptance under a rubric. Their disagreements are evidence to inspect, not an automatic instruction to prefer the judge.

Run the authoring controls:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/authoring_examples.py
```

```text
{"human_review": "pending", "negative_score": 0.0, "parent": "arithmetic-000", "positive_score": 1.0, "variants": 2}
```

**[run on the Spark, CPU]**; `runs/58/authoring_examples.log`. Your run writes `work/chapters/ch58/authoring_examples.json`. The positive control uses the true reference; the negative control changes it and confirms rejection. The variants are saved, but no robustness accuracy is claimed for them. An artifact can demonstrate authoring mechanics without pretending an unexecuted experiment produced results.

## 58.4 Scorers are software that need tests

> **Mental model**
>
> `response + grading contract → extraction → checks → score + explanation`
>
> **Model:** A scorer defines what evidence counts as success.
>
> **Replace:** “Close enough is obvious” with “Normalization and tolerance are part of the released task.”
>
> **Do now:** Write one response your scorer must reject even though it contains the correct answer.

A scorer should be small enough to inspect and strict enough to resist obvious shortcuts. It should return a defined value for every ordinary model response. Malformed input must have an explicit policy. Unknown constraint names should raise an implementation error rather than quietly pass. The unit tests in `test_ch58.py` target these boundaries.

**Exact match** compares raw strings. It is appropriate when exact bytes matter, but brittle when harmless spacing or capitalization is irrelevant. **Normalized match** first applies a specified transformation, then compares equality. Our transformation uses Unicode compatibility normalization, case folding, punctuation handling, and whitespace collapse. It does not remove arbitrary words or accept a substring.

The worked scorer input is ` LayerNorm. ` with reference `layernorm`. Raw exact match is `0.0`; normalized match is `1.0`. “Not LayerNorm” still fails. This small example explains why normalization can remove irrelevant surface variation while preserving an important semantic difference. Nevertheless, no simple normalizer guarantees semantic equivalence. A punctuation policy appropriate for natural-language phrases can be wrong for code or mathematical expressions.

**Regex extraction** identifies a structured answer region. A regular expression describes a pattern in text. Our arithmetic extractor recognizes one complete final-answer line or a bare integer. Commas are accepted only in a well-formed grouped integer. It rejects a malformed numeric string instead of deleting all punctuation and hoping the remainder is correct. The scorer tests include contradictory final lines, decimal answers to integer questions, unrelated surrounding numbers, and signed values.

**Numeric tolerance** compares values when numerical approximation is part of the task. The contract is

$$
|a-b|\leq \mathrm{atol}+\mathrm{rtol}|b|,
$$

where $b$ is the reference, `atol` is an absolute tolerance, and `rtol` is a relative tolerance. The worked example compares `1.000001` with `1`, using the defaults in `scorers.py`. The observed absolute difference is approximately $10^{-6}$ and the allowed threshold is $0.000011$, so the check passes. The exact floating-point values are in `statistics.json`. Non-finite numbers such as NaN and infinity fail explicitly. Do not let exceptional floating-point values sneak into a supposedly ordinary accuracy.

**Set F1** measures overlap when order and duplicates are irrelevant. If predicted set $P$ and reference set $G$ have overlap $P\cap G$, then

$$
F_1=\frac{2|P\cap G|}{|P|+|G|}.
$$

The worked sets are `{a,b}` and `{b,c}`. Their intersection contains one element, each set contains two, and the result is $2/(2+2)=0.5$. If both are empty, this implementation returns full agreement. If repetition matters, use a multiset or token-level formulation instead. Calling a metric F1 without naming what is counted leaves its meaning incomplete.

### Text metrics belong to a specified use

BLEU uses clipped n-gram precision with a brevity penalty ([Papineni et al., 2002](https://aclanthology.org/P02-1040/), §§2.1–2.2); chrF combines character n-gram precision and recall ([Popović, 2015](https://aclanthology.org/W15-3049/)). Chapter 23's translation evaluation and Chapter 42 §42.5 already derive their translation use. Here we use them to show why a fluent near match differs from exact match, not to grade arithmetic or paper facts.

The CPU example compares “the cat sat on the mat” with “the cat is on the mat.” SacreBLEU reports BLEU `37.99178428257963` and chrF `64.5779420625287`. Both are on the library's score scale, not probabilities. The script saves the full metric signatures: tokenizer, smoothing, effective-order setting, character-order settings, and package version. A score without these choices is difficult to reproduce.

This sentence is a controlled metric example, not a model-quality result. A small lexical change can preserve most overlap while changing a crucial fact. Conversely, a correct paraphrase can have low overlap. Choose a metric because its errors are acceptable for the construct, not because the library makes it convenient.

### Code execution: isolation has a scope

Some tasks ask whether generated code behaves correctly. A subprocess gives the evaluation process separation from the tested program, permits a timeout, and lets you capture an exit status. It is useful, but it is not automatically a security sandbox.

The teaching helper runs **only trusted chapter-authored fixtures**. It starts isolated Python in a temporary working directory, limits CPU time, address space and output-file size, captures bounded output, and kills the process group on timeout. A correct assertion passes, a false assertion fails, and a nonterminating fixture times out. This demonstrates the execution and scoring mechanics without executing model-generated code.

The helper does not deny network access or host filesystem access. Therefore it is not suitable for hostile candidate programs. For a real code benchmark, use an externally enforced sandbox that restricts filesystem visibility, network, credentials, child processes, and resource use. HumanEval's repository explicitly warns about executing generated programs **[from docs]**; see [its execution guidance](https://github.com/openai/human-eval). Chapter 59 develops system-level execution boundaries. Do not teach the reader that a timeout is a security boundary.

### A model judge is another fallible model

A **rubric** is an explicit grading rule. Our judge receives a question, accepted references, and a quoted candidate answer. It is instructed to output `PASS` only when the candidate supplies the same fact without contradiction, otherwise `FAIL`. Invalid outputs remain invalid; they are not coerced into acceptance.

The rubric frames the candidate as data, not instructions. This reduces one obvious confusion but does not prove resistance to prompt injection. The judge also lacks a human's guarantee of correct semantic interpretation. [MT-Bench and Chatbot Arena's judge study](https://arxiv.org/abs/2306.05685) discusses judge agreement and biases **[from docs]**. Chapter 42 §42.6 already demonstrates why position and presentation effects deserve auditing.

We use Qwen3 as a small local judge over the saved paper answers from both models. That means part of the audit is self-grading; it is not an independent human evaluation. The relevant question is narrower: how does this rubric-driven judge agree with the released programmatic contract on these responses?

| Programmatic decision | Judge PASS | Judge FAIL |
|---|---:|---:|
| Pass | 16 | 10 |
| Fail | 21 | 33 |

Valid judgments: 80; invalid: 0. Agreement: 61.3% [51.2%, 71.2%]. Marginal chance agreement: 0.513125; kappa: 0.204108.

**[run on the Spark, GPU]**; `runs/58/judge.json` and `statistics.json`. “Gold” in this table means the programmatic normalized-match result. It does not mean a human established semantic truth. A judge acceptance of a lexical failure might be a useful paraphrase rescue or an incorrect acceptance; inspect the candidate before deciding. Save every disagreement for adjudication.

Agreement is the fraction of valid judgments matching the programmatic decision. Cohen's kappa subtracts agreement expected from the two graders' marginal acceptance rates:

$$
\kappa=\frac{p_o-p_e}{1-p_e}.
$$

The calculation uses the displayed confusion counts, with $p_o$ the observed agreement and $p_e$ the product-of-marginals agreement. Kappa can be informative when many answers share the same label, but it does not establish validity and can behave unintuitively under strong class imbalance. Invalid judgments need their own denominator and rate, even if they are excluded from this agreement calculation.

Run the CPU scorer and harness checks:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/evals/test_ch58.py -q
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

```text
...................                                                      [100%]
19 passed in 0.29s
```

**[run on the Spark, CPU]**; `runs/58/pytest.log`. These tests check extraction failures, normalization, numeric exceptional values, JSON duplicate handling, task identity, cache invalidation, resumability, failure accounting, and trusted subprocess timeout behavior. They do not prove the item labels are correct or the models are good. That distinction is the bridge to Chapter 60.

## 58.5 The harness, built from scratch

> **Mental model**
>
> `registry → validated items → runner → response cache → scorer → records → reports`
>
> **Model:** The harness is a small data pipeline whose intermediate observations must survive failure.
>
> **Replace:** “A loop over prompts is enough” with “A recoverable measurement needs identities, records, and explicit failure policies.”
>
> **Do now:** Trace one item ID from its JSONL line to its saved response and final score.

The harness is intentionally compact and dependency-light at its core. JSON, hashing, HTTP, argument parsing, paths, and atomic file replacement use the standard library. NumPy enters through the reused Chapter 42 bootstrap helper. The HF runner imports PyTorch and Transformers only when instantiated. A dry run and fake-runner unit tests need no model load. YAML support is optional through a safe loader; JSON is the default registry format.

Read the implementation in dependency order: `digest`, `atomic_json`, `load_task`, `cache_key`, the runners, `run`, then `main`.

### The task registry and validation boundary

The registry supplies a file, scorer name, version, item count, and file digest for each task. `load_task` reads the bytes, checks their digest, parses the lines, rejects duplicate IDs and empty prompts, and requires the intended test split. Validation happens before a model is loaded. This ordering prevents expensive inference from being the first place a malformed dataset is discovered.

The `--limit` option chooses a prefix for a quick smoke run. It is explicit in the resulting item count. `--dry-run` validates and describes the selection without executing inference:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/harness.py --task arithmetic --dry-run
```

```text
{"first_id": "arithmetic-000", "n": 200, "scorer": "arithmetic", "task": "arithmetic"}
```

**[run on the Spark, CPU]**; `work/chapters/ch58/dry_run.log`. This output proves that the task can be selected and parsed. It does not prove that generation works. Use the smallest model smoke only after this boundary passes.

The scorer registry is a mapping from names to callables. Each scorer accepts `(response_text, item)` and returns a scalar. Adding a plugin means implementing that contract, adding it to `SCORERS`, and testing its positive and negative cases. A callable has no special authority merely because it is called a plugin. In this local implementation, plugin code is trusted repository code; task files must not be allowed to name arbitrary Python code from untrusted sources.

### The HF runner: batching without losing the contract

`HFRunner` resolves a cached snapshot, loads its tokenizer and weights, places the model on the explicitly selected device, and enters evaluation mode. CPU is the default. CUDA must be requested by the caller under the shared lock. Inference mode prevents autograd graph construction; evaluation mode changes modules such as dropout. They address different concerns, as Chapter 44 §44.2's train/eval bug demonstrates.

The runner renders a chat prompt when the tokenizer has a chat template. It requests `enable_thinking=False` for the Qwen3 reference protocol. That is a prompt-template policy, not a claim that the model performs no internal computation. The paper task's evidence is already part of the user message. Reference answers remain outside the runner input unless the task itself intentionally supplies them, as in the separate judge audit.

Batched decoder-only generation uses **left padding**: shorter prompts get padding before their actual text. The attention mask identifies meaningful tokens. The adapter slices newly generated tokens after the common padded input width, rather than after each unpadded prompt length. Getting that boundary wrong can leak prompt text into the candidate response or delete part of the answer. The tokenizer's padding and model EOS behavior are therefore part of the measurement machinery.

The adapter rejects a prompt-plus-output budget exceeding the model's context window. It does not silently truncate the question or source. Silent truncation is especially damaging to paper QA: the model could be blamed for missing evidence that the runner removed. If the task needs truncation, make its policy explicit and record which material was removed.

For greedy decoding, `do_sample=False`. For sampled decoding, temperature and top-p are explicit. **Temperature** rescales logits before sampling; **top-p** limits sampling to a probability-mass prefix. Chapter 16's sampling discussion covers their mathematical meaning. Here their importance is procedural: they belong in the cache key and report.

Sampled responses run one item at a time with an item-derived seed. That choice sacrifices some throughput so that an item receives the same random seed when a run resumes or its neighbors change. Simply setting a global seed once and skipping cached items would consume the random-number stream differently, changing later samples. Greedy batching can still expose small numerical differences across kernels or batch arrangements; a seed does not prove universal bitwise determinism.

The response contains text, generated-token count, and finish reason. A length finish is not automatically an incorrect answer: a complete final answer may appear before the cap. It is nevertheless recorded because truncation changes interpretation and can expose inadequate budgets. The main scorer evaluates the recorded text exactly as specified.

### An endpoint runner with the same downstream contract

`EndpointRunner` sends an ordinary non-streaming chat-completions request using the standard library. It accepts a base URL, model name, and deployment revision. It requires that revision because a server can keep the same public model name while changing weights, templates, or generation settings. A URL alone is not a model identity.

The runner can use an API key from an environment variable, but never stores that key in the report. The example needs no remote service or paid request. `endpoint_smoke.py` starts Chapter 33 §33.3's server on localhost and CPU, sends the selected items, then shuts down the server in a `finally` block. The recorded endpoint test is:

```bash
HF_HOME=$PWD/work/scratch/hf_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 \
  .venv/bin/python code/evals/endpoint_smoke.py
```

```text
{"accuracy": {"high": 1.0, "low": 1.0, "mean": 1.0, "n": 2}, "cache_hits": 0, "failures": 0, "n": 2, "truncated": 0}
```

**[run on the Spark, CPU]**, summary excerpt from `work/chapters/ch58/endpoint.log`; model-loading and HTTP request logs are also preserved. Your run writes `work/chapters/ch58/endpoint/`; without the cached Qwen2.5 weights it stops and points you to the one-time setup instead of printing a traceback. This verifies request/response integration with the actual local server. It is not evidence of high general accuracy: the tiny selected sample and degenerate bootstrap interval are unsuitable for that claim.

“OpenAI-compatible” is an interface claim, not identical generation semantics. Some endpoints ignore seeds, use different templates, clamp output budgets, or omit usage fields. The Chapter 33 server does not implement the same item-derived random-seed policy as our HF adapter. The smoke therefore uses greedy generation. Before claiming sampled reproducibility on another server, verify its documented and observed behavior. Missing usage stays missing rather than becoming a fabricated token count.

### Why cache responses, not just scores?

A response cache saves expensive model observations. Its key combines model or deployment identity, the complete item, generation parameters, and an adapter version. After the batching probe, we also include the ordered batch context for greedy responses, so changed neighbors do not reuse an incompatible observation. HF identity includes snapshot revision, tokenizer and template digests, device, dtype, and relevant package versions. Changing the prompt, reference, seed, model identity, or decoding parameters changes the key.

Caching the full item is conservative. A reference-only edit could reuse a response if model input were provably identical, but this implementation invalidates the entry. That costs inference while avoiding a hidden coupling between task revisions. Scorers rerun on cached responses, so a scorer-code change does not silently reuse an old scalar result. The report stores scorer and harness source hashes.

The cache is not a claim that local weights can be mutated under the same snapshot identity. Use immutable snapshots or a new deployment revision. If you evaluate a mutable local checkpoint directory, add a weight-file digest to its identity before relying on persistent caching. The shipped measurements use named cached snapshot revisions.

Resumability follows from saving each completed response atomically. A temporary file is written, flushed, and replaced into its final path. If execution stops later, the next invocation loads completed entries and regenerates missing ones. If a greedy batch is only partially cached, the final harness retries the original complete batch, preserving its padding neighbors; a CPU regression test covers this behavior. Sampled singleton responses can be recovered independently. A partial report is checkpointed after each batch. The final report is a newly constructed ordered list, so restarting does not append duplicate item scores.

A cache hit is a reused observation, not a new replicate. Counting repeated cached runs as independent samples would manufacture confidence. Similarly, a failure is not cached as a successful empty response. A timeout may recover on retry, while a completed empty string is a genuine model response and can be cached and scored.

This compact harness assumes a single process owns each output directory and cache writer set. Use separate directories for simultaneous jobs. It does not implement distributed scheduling, transactional multiwriter caches, adaptive retries, or production observability. Those features belong after the measurement contract is correct (Chapters 59 and 61).

### Run all three tasks on the cached models

The reference driver loads one model and evaluates the three tasks sequentially. Arithmetic gets a larger output allowance than short instruction and paper responses. Batch sizes and exact generation parameters are saved with each report. The outer shell owns the GPU lock and timeout; the model code never assumes it can take the GPU implicitly.

Write your 🧠 Think prediction now if you have not: the outputs below answer it. On the Spark (`ssh spark`, then `cd ~/file.transformer`):

```bash
HF_HOME=$PWD/work/scratch/hf_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 \
  flock ~/file.transformer/.gpu.lock timeout 480 \
  .venv/bin/python code/evals/run_models.py Qwen/Qwen2.5-0.5B-Instruct qwen25 --device cuda
```

```text
{"accuracy": {"high": 0.665, "low": 0.53, "mean": 0.6, "n": 200}, "cache_hits": 0, "failures": 0, "n": 200, "truncated": 0}
{"accuracy": {"high": 0.45, "low": 0.21666666666666667, "mean": 0.1234567890053333, "n": 60}, "cache_hits": 0, "failures": 0, "n": 60, "truncated": 14}
{"accuracy": {"high": 0.5, "low": 0.2, "mean": 0.35, "n": 40}, "cache_hits": 0, "failures": 0, "n": 40, "truncated": 0}
```

**[run on the Spark, GPU]**, summary lines from `runs/58/qwen25.log`. The lock waits outside the timeout, so waiting for another chapter's GPU job does not consume the model run's bounded execution interval. Your run writes `work/chapters/ch58/qwen25/` with a fresh response cache in `work/chapters/ch58/cache` (`--cache`), so it also starts at `cache_hits: 0`. Do not point `--cache` at the tracked `runs/58/cache`: it is author evidence, and its keys predate the batch-context key above, so the final harness matches 0 of its 600 responses **[run here: keys recomputed]** and would add entries to it.

```bash
HF_HOME=$PWD/work/scratch/hf_cache HF_HUB_CACHE=$PWD/work/chapters/ch59/model_cache \
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 \
  flock ~/file.transformer/.gpu.lock timeout 480 \
  .venv/bin/python code/evals/run_models.py Qwen/Qwen3-0.6B qwen3 --device cuda
```

```text
{"accuracy": {"high": 0.43, "low": 0.3, "mean": 0.365, "n": 200}, "cache_hits": 0, "failures": 0, "n": 200, "truncated": 7}
{"accuracy": {"high": 0.7666666666666667, "low": 0.5123456789005333, "mean": 0.65, "n": 60}, "cache_hits": 0, "failures": 0, "n": 60, "truncated": 3}
{"accuracy": {"high": 0.45, "low": 0.175, "mean": 0.3, "n": 40}, "cache_hits": 0, "failures": 0, "n": 40, "truncated": 0}
```

**[run on the Spark, GPU]**, summary lines from `work/chapters/ch58/qwen3.log`. Qwen3 is read from `work/chapters/ch59/model_cache` because the one-time setup put it there; Chapter 59 uses the same cache.

| Model | Task | Correct / N | Accuracy and item-bootstrap 95% CI | Length finishes |
|---|---|---:|---|---:|
| qwen25 | arithmetic | 120 / 200 | 60.0% [53.0%, 66.5%] | 0 |
| qwen3 | arithmetic | 73 / 200 | 36.5% [30.0%, 43.0%] | 7 |
| qwen25 | instructions | 20 / 60 | 33.3% [21.7%, 45.0%] | 14 |
| qwen3 | instructions | 39 / 60 | 65.0% [53.3%, 76.7%] | 3 |
| qwen25 | papers | 14 / 40 | 35.0% [20.0%, 50.0%] | 0 |
| qwen3 | papers | 12 / 40 | 30.0% [17.5%, 45.0%] | 0 |


The intervals above resample items. Instruction templates and paper sources create dependence, so the report additionally provides group-mean intervals:

| Model | Task | Group-mean accuracy and 95% CI | Groups |
|---|---|---|---:|
| qwen25 | instructions | 33.3% [5.0%, 63.3%] | 6 |
| qwen3 | instructions | 65.0% [36.7%, 85.0%] | 6 |
| qwen25 | papers | 35.0% [22.5%, 50.0%] | 10 |
| qwen3 | papers | 30.0% [10.0%, 52.5%] | 10 |


With only six or ten groups, a percentile bootstrap has few distinct resamples and tends to cover less often than its nominal 95%; read these group intervals as optimistic lower bounds on the uncertainty, not exact ones.

All six main runs have zero infrastructure failures. Truncation counts remain visible in the table. Do not optimize the output cap after looking at which model benefits and then present the revised comparison as preplanned. A budget ablation is useful, but it is another experiment.

**The 🧠 question meets its first evidence here.** The chapter asked how much of a measured model difference survives an explicit task definition, a checked scorer and a paired comparison. The arithmetic row is the first answer: 120 against 73 correct on identical items, a 23.5-point gap in favour of Qwen2.5. Score your Think prediction against that row now, in `work/chapters/ch58/log.md`, before reading further. What the table cannot tell you is *what* the gap measures. The scorer is part of the instrument, and the next subsection opens it; what it finds decides whether the gap is about calculation or about the final line.

### The most important failure analysis: formatting reverses the story

> **Predict before reading on.** This subsection answers the 🔬 Do experiment in §58.9. Write that block's prediction in `work/chapters/ch58/log.md` first, then continue.

Inspect arithmetic failures before calling the result a reasoning comparison. One Qwen3 response calculates the correct product and then writes a bold `FINAL` line. The frozen parser rejects that line because the Markdown markers are outside its accepted grammar. Many failures have this pattern.

We added an explicitly **post-hoc diagnostic** that removes only `**` markers from the saved responses before applying the same arithmetic scorer. It performs no new generation and does not overwrite the strict result:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/eval_diagnostics.py
```

```text
{"qwen25": {"posthoc_remove_bold": 0.6, "rescued": 0, "strict": 0.6}, "qwen3": {"posthoc_remove_bold": 0.92, "rescued": 111, "strict": 0.365}}
```

**[run on the Spark, CPU]**; `work/chapters/ch58/format_diagnostic.log`. It reads the saved reports in `work/chapters/ch58/` (`--runs`) and writes your copy to `work/chapters/ch58/format_diagnostic.json`. Removing bold markers rescues $111$ Qwen3 items, changing its score from $73/200$ to $184/200$. Qwen2.5 remains $120/200$. The ranking reverses.

This is not a license to choose the flattering score. It shows that the strict task measures formatting compliance strongly enough to obscure a different question about calculation. If your application genuinely requires an exact final-line format, that requirement belongs in the primary metric. If your construct is arithmetic correctness with harmless Markdown normalized away, the next task version should declare that policy before comparing new systems.

Preserve both results and label the diagnostic. Do not call the original score wrong merely because a broader scorer changes it; call the original interpretation too broad if it claimed pure arithmetic ability. Conversely, do not claim the diagnostic proves general reasoning ability. It only demonstrates this particular parser sensitivity on this particular bank.

The generated-choice diagnostic has a similar lesson. Its strict letter-only score is zero because Qwen3 frequently emits explanatory prose or decorated labels. The log-probability selector still chooses among the alternatives. A zero strict score therefore does not establish that the model selected a mathematically wrong choice on every item.

### The lab GPT belongs where its interface is meaningful

The trusted Chapter 36 lab checkpoint is a character model trained on paper text, not an instruction-tuned assistant. We use Chapter 42's exact-token likelihood machinery on a short in-domain string. The CPU result is:

```text
lab_gpt {"tokens": 25, "ppl": 8.583460799175114, "bits_per_byte": 3.101559450886029}
```

**[run on the Spark, CPU]**; `runs/58/audit_cpu.log` and `lab_gpt.json`. This is a training-domain likelihood smoke, not a held-out capability score. The checkpoint and source text are hashed. We do not add its perplexity to the Qwen accuracy table or average unlike metrics. See Chapter 42 §42.2 and §42.8 for the proper likelihood evaluation of such checkpoints.

## 58.6 Statistics you must do

> **Mental model**
>
> `finite observations + assumptions → estimate and interval → decision with limits`
>
> **Model:** Uncertainty quantifies a specified repetition, not every possible way your conclusion could be wrong.
>
> **Replace:** “Error bars certify the experiment” with “Error bars depend on sampling, dependence, and measurement assumptions.”
>
> **Do now:** Name the random unit in your interval: item, template, source, generation seed, or something else.

Start with the mathematics before choosing a statistical function. For independent Bernoulli item outcomes with common success probability $p$, the variance of one outcome is $p(1-p)$. Averaging $n$ independent outcomes divides that variance by $n$. Replacing unknown $p$ with the measured proportion gives the estimated standard error:

$$
\operatorname{SE}(\widehat p)\approx\sqrt{\frac{\widehat p(1-\widehat p)}{n}}.
$$

Standard error describes variation in the estimate across hypothetical samples. It is not the standard deviation of the individual binary outcomes. The familiar normal interval adds and subtracts a normal quantile times this standard error, but behaves poorly near the boundaries and for small samples.

The worked examples fix $p=0.5$, where Bernoulli variance is largest. `ch58_stats.py` computes:

| Items | SE | Approximate normal 95% half-width |
|---:|---:|---:|
| 100 | 0.0500 | 0.097998 |
| 400 | 0.0250 | 0.048999 |
| 1600 | 0.0125 | 0.024500 |

**[run on the Spark, CPU]**; `statistics.json`, `worked.se_examples`. Multiplying sample size by four halves the standard error under these assumptions. More items do not remove scorer bias, contamination, or a mismatched target population. Repeating nearly identical templates also does not supply the same information as independent new cases.

### Bootstrap by rebuilding the sample

The **bootstrap** approximates sampling variation by drawing new samples from the observed sample, with replacement. With replacement means an observed item may appear several times or not at all in one resample. Compute the statistic on each resample, then take quantiles of those statistics. Our reused Chapter 42 helper performs a seeded percentile bootstrap and records the mean and interval bounds.

The worked score vector is `[1,1,0,0]`, with mean $0.5$. A resample containing only successes has mean $1$; a mixed resample with the same counts has mean $0.5$; a resample containing only failures has mean $0$. The actual seeded bootstrap over the vector returns a percentile interval from $0$ to $1$, illustrating how little information such a small bank supplies.

The reference helper uses `10000` resamples and seed `0`. These are algorithm settings, not additional observations. Increasing the number of bootstrap draws reduces simulation noise in the reported quantiles. It does not increase the number of independent evaluation items.

Resample the unit that was sampled. For paper QA, source-level uncertainty should resample source groups and preserve the questions attached to each source. The compact report bootstraps group means, which is equivalent to equal-source weighting here because each source contributes the same number of questions. For unequal group sizes, decide whether the target metric weights sources equally or weights individual questions equally; those estimands differ.

A percentile bootstrap cannot invent an unobserved outcome. If every observed item fails, every resample also fails and the interval is `[0,0]`. This does not prove that population accuracy is exactly zero. Qwen3's strict two-step slice and strict generated-choice subset make this boundary failure concrete.

### Wilson handles binary boundaries more usefully

For binary outcomes, the Wilson interval comes from inverting a score test instead of plugging the observed variance directly into a symmetric interval. With $z$ the selected normal quantile, its center and half-width are

$$
\text{center}=\frac{\widehat p+z^2/(2n)}{1+z^2/n},\qquad
\text{half}=\frac{z\sqrt{\widehat p(1-\widehat p)/n+z^2/(4n^2)}}{1+z^2/n}.
$$

The interval is center plus or minus half-width. For the worked example of zero successes in twenty independent trials, the percentile bootstrap returns `[0,0]`, while Wilson returns `[0,0.16112515805281938]`. This is a direct computation in `statistics.json`, not a model result. The wider Wilson upper bound reflects the fact that observing no successes in a small sample does not rule out a modest success probability.

The main results also include Wilson intervals in `statistics.log`. For Qwen2.5 arithmetic, Wilson is approximately `[0.5308,0.6654]`, close to the item bootstrap `[0.5300,0.6650]`. Agreement between methods in that case does not validate the independence assumption. Both still depend on how the items were selected.

### Compare paired outcomes, not two isolated error bars

The models answered the same item IDs. That makes the comparison **paired**. Let $d_i=y_i^{(A)}-y_i^{(B)}$. The mean of these differences estimates the accuracy gap on the shared item population. A paired bootstrap resamples item IDs and keeps the two model outcomes together. Resampling the models independently throws away information about which questions both solve.

For binary results, only discordant pairs distinguish the models. Let $w$ be items where A succeeds and B fails, and $l$ items where A fails and B succeeds. Under a symmetric null, conditional on $w+l$, either model wins a discordant item with probability one half. An exact two-sided sign test sums the appropriate binomial tail. For paired binary outcomes this is also the conditional exact McNemar test.

A worked toy with eight wins and two losses produces a two-sided p-value of `0.109375`, computed by summing binomial probabilities and doubling the smaller tail. A p-value is the probability, under the null and test assumptions, of outcomes at least as extreme as observed. It is not the probability that the null is true and not the probability your preferred model is better.

| Task | Qwen3 wins | Qwen3 losses | Ties | Paired difference and 95% CI | Exact two-sided p |
|---|---:|---:|---:|---|---:|
| arithmetic | 13 | 60 | 127 | -23.5% [-31.0%, -16.0%] | 2.3070739e-08 |
| instructions | 29 | 10 | 21 | 31.7% [13.3%, 50.0%] | 0.0033778479 |
| papers | 8 | 10 | 22 | -5.0% [-25.0%, 15.0%] | 0.81452942 |


Here A is Qwen3 and B is Qwen2.5. The arithmetic difference is $-0.235$, derived from thirteen wins and sixty losses over the full bank. That is a difference in strict task success, with the parser sensitivity already established. Reporting a tiny p-value as proof of poorer mathematical ability would attach a strong statistical result to an invalid interpretation.

Framed as a research result: the question was whether Qwen3's strict arithmetic deficit could be an accident of which 200 items were drawn. The measurement that answers it is the arithmetic row: 13 wins against 60 losses, paired interval [-31.0%, -16.0%]. Item sampling does not explain the strict gap away. What the row does not rule out is the instrument explanation from §58.5: a tight interval around a formatting effect is still a formatting effect. Whether the *reversed* ranking under the post-hoc bold-removal policy survives the same paired test has not been computed anywhere in this chapter; that is the 🔬 block's job, and you run it.

The instruction and paper item-level tests also assume independent pairs. Their shared templates and sources weaken that assumption. Treat those p-values as conditional descriptive calculations for this bank, and use grouped analysis or a broader independently sampled bank before making population claims. A paired method fixes alignment; it does not fix dependence or biased item selection.

### Multiple comparisons: define the family first

If you run many tests and highlight only favorable ones, the chance of a misleading discovery grows. A **family** is the set of comparisons you want to control together. Define it before inspecting the p-values. Hiding failed experiments changes the effective family while making the final table look smaller.

For ten independent tests whose nulls are all true, each tested at `0.05`, the probability of at least one false positive is

$$
1-(1-0.05)^{10}=0.4012630607616213.
$$

This worked probability assumes independent tests. Real evals can be correlated, so it is an illustration rather than a universal rate. Bonferroni controls the family-wise error probability without requiring independence by comparing each p-value with $0.05/10=0.005$.

Holm's method sorts p-values and applies progressively less stringent thresholds while respecting earlier decisions. The worked p-values and adjusted values are:

| Raw p | Holm-adjusted p |
|---:|---:|
| 0.001 | 0.010 |
| 0.004 | 0.036 |
| 0.009 | 0.072 |
| 0.015 | 0.105 |
| 0.024 | 0.144 |
| 0.040 | 0.200 |
| 0.060 | 0.240 |
| 0.120 | 0.360 |
| 0.300 | 0.600 |
| 0.800 | 0.800 |

**[run on the Spark, CPU]**; generated teaching inputs and outputs in `statistics.json`. These are not p-values from ten hidden model experiments. Multiplicity adjustment addresses selection among tests, not post-hoc changes to item labels or scoring definitions. Those changes require versioned disclosure too.

### Power: how many items to detect a five-point gap?

**Power** is the probability that a test detects an effect of a specified size under a specified alternative. It depends on effect size, baseline rates, sample size, dependence, test threshold, and the test itself. There is no universal item count for a five-percentage-point improvement.

For an approximate independent two-proportion design, use baseline $p_0=0.50$, alternative $p_1=0.55$, gap $\Delta=0.05$, two-sided significance level $0.05$, and target power $0.80$. With $\bar p=(p_0+p_1)/2$, the planning approximation is

$$
n\approx\frac{\left[z_{0.975}\sqrt{2\bar p(1-\bar p)}+z_{0.80}\sqrt{p_0(1-p_0)+p_1(1-p_1)}\right]^2}{\Delta^2}.
$$

`NormalDist` supplies the quantiles, approximately `1.959964` and `0.841621`. Rounding the computed requirement upward gives **1565 items per model** for this independent design. This is a normal-approximation planning calculation, not a guarantee of exact finite-sample power.

For paired binary outcomes, the discordance probability $q=P(d_i\ne0)$ matters. Since $d_i^2$ is one exactly on discordant pairs, $\operatorname{Var}(d_i)=q-\Delta^2$. Using assumed discordance $q=0.30$, the corresponding approximation is

$$
n\approx\frac{\left[z_{0.975}\sqrt q+z_{0.80}\sqrt{q-\Delta^2}\right]^2}{\Delta^2}.
$$

The script rounds this to **940 paired items**. The different answer comes from exploiting pair structure and assuming a particular discordance rate. Pilot data can help estimate that rate, but uncertainty in the pilot must inform planning. A multiplicity-adjusted threshold or clustered sampling usually changes the requirement. Do not present either number as the universal budget for model selection.

### Seeds and temperature create another axis

The sampling audit keeps the same arithmetic prefix, uses temperature `0.7`, top-p `0.9`, and repeats with seeds `58`, `59`, and `60`. It records per-item outputs, rather than only aggregate accuracies. Its measured accuracies are `0.55`, `0.30`, and `0.20`; their mean is `0.35` and their sample standard deviation is approximately `0.180278`.

That standard deviation is across run-level accuracies on the same items. It is not the item standard error. The runs share item difficulty, and only the generation randomness changes. The small number of seeds makes the variance estimate itself uncertain. Report the individual rates instead of letting a single averaged number hide the instability.

A nested design could resample items and then sampled responses within items. A crossed design could evaluate each seed on every item and estimate both components. This chapter preserves the required observations but does not claim a well-powered variance decomposition. The immediate lesson is simpler: one sampled run does not determine the system's expected score.

### Reporting rules that prevent accidental exaggeration

Report the numerator, denominator, task version, model revision, generation settings, score definition, and uncertainty method together. Label whether an interval covers item sampling, group sampling, or generation randomness. Preserve failed and truncated items. Report paired differences on common IDs. Name exploratory analyses and post-hoc repairs. Separate a statistically detectable difference from a practically important difference.

Finally, state the supported decision. “Qwen3 has lower strict arithmetic task success under this parser” is supported. “Qwen3 is worse at arithmetic” is contradicted by the formatting diagnostic's narrower evidence. Good statistics sharpen the claim you actually measured; they cannot choose the construct for you.

## 58.7 Cross-checking against lm-eval

> **Mental model**
>
> `same items + same prompts + same scorer ≠ automatically identical generated responses`
>
> **Model:** A cross-check localizes disagreement between measurement pipelines.
>
> **Replace:** “A mature harness must give the same number” with “Compare intermediate observations until the differing layer is identified.”
>
> **Do now:** Compare item IDs, rendered prompts, raw responses, and scores in that order.

The [lm-eval task guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/task_guide.md) describes YAML task configuration, generation tasks, document formatting, and custom result processing **[from docs]**. Our local task uses the same arithmetic JSONL, a `generate_until` output type, the stored prompt as `doc_to_text`, and a custom `process_results` function that calls the released arithmetic scorer. It has no few-shot examples. The generation budget and greedy policy match the main run.

Inspect `code/evals/lm_tasks/ch58_arithmetic.yaml` beside its `utils.py`. The YAML describes data and orchestration; the Python hook defines the task-specific interpretation of the response. Keeping the same scorer is deliberate: first compare runners while holding grading fixed. This is not an independent validation of the scorer's correctness; the scorer unit tests and item review serve that purpose.

Run the full custom task:

```bash
HF_HOME=$PWD/work/scratch/hf_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 \
  flock ~/file.transformer/.gpu.lock timeout 480 \
  .venv/bin/python code/evals/lm_crosscheck.py
```

```text
{"lm_eval_accuracy": 0.62, "n": 200, "own_accuracy": 0.6, "score_disagreements": ["arithmetic-008", "arithmetic-024", "arithmetic-025", "arithmetic-109"], "text_differences": 10}
```

**[run on the Spark, GPU]**, final summary from `work/chapters/ch58/lm_eval.log`. The installed harness emits a Git metadata warning because this repo copy has no `.git` directory; the evaluation itself completes. The complete lm-eval result and samples are saved in `lm_eval.json`, including its configuration and version metadata.

The initial difference is real: lm-eval obtains `0.62`, while our original item-order run obtains `0.60`. Do not round those into agreement. `reconcile.py` verifies that all rendered prompts match and rescoring lm-eval's saved responses with our scorer yields exactly its reported accuracy. There are no scorer disagreements. The discrepancy is in generated text, not in denominator or grading.

```bash
HF_HOME=$PWD/work/scratch/hf_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 \
  .venv/bin/python code/evals/reconcile.py
```

```text
{"lm_eval_accuracy": 0.62, "n": 200, "own_accuracy": 0.6, "prompt_disagreements": [], "rescored_lm_accuracy": 0.62, "score_disagreements": ["arithmetic-008", "arithmetic-024", "arithmetic-025", "arithmetic-109"], "scorer_disagreements": 0, "text_differences": 10}
```

**[run on the Spark, CPU]**; `work/chapters/ch58/reconciliation.log`. The installed HF adapter sorts generation requests by decreasing tokenized prompt length, breaking ties with prompt text. Our main run uses dataset order. Sorting changes which prompts share padded batches. We therefore perform one controlled follow-up: keep our model, tokenizer, scorer, and generation settings, but order its batches like the installed lm-eval adapter.

```bash
HF_HOME=$PWD/work/scratch/hf_cache HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 \
  flock ~/file.transformer/.gpu.lock timeout 480 \
  .venv/bin/python code/evals/batch_probe.py
```

```text
{"accuracy": 0.62, "text_differences_from_lm_eval": []}
```

**[run on the Spark, GPU]**; `runs/58/batch_probe.log`. Changing only item ordering makes our runner obtain 0.62 accuracy and match every lm-eval response. The ordering intervention therefore accounts for the observed cross-tool difference in this run.

This is why reproducibility needs more than a seed. Greedy decoding chooses the highest logit, and small execution differences can change a near-tie, after which autoregressive continuations diverge. That mechanism is a plausible explanation for batching sensitivity; we did not trace individual kernel-level rounding errors. The report distinguishes the controlled ordering result from that lower-level hypothesis.

Keep the original measurements as the primary run and the ordering probe as a follow-up. If you want a cross-tool comparison whose score is insensitive to batching, test that requirement explicitly. Do not edit saved observations to make an attractive agreement table.

## 58.8 Eval hygiene and the evaluation card

> **Mental model**
>
> `versioned instrument + provenance + controls + known limits = reusable evidence`
>
> **Model:** An eval card is the operating manual for interpreting one released measurement.
>
> **Replace:** “The JSON score is the deliverable” with “The score and its interpretation contract travel together.”
>
> **Do now:** Fill the “claims this evidence does not support” field before writing your headline.

An **eval card** describes what an evaluation measures, how it was constructed, and where it can mislead. The template in `code/evals/eval_card_template.md` includes the construct, target population, item sampling, independent unit, source provenance, human-review status, contamination scope, model identity, prompt policy, generation budget, scorer contract, uncertainty method, and known failure modes.

The filled reference card, `runs/research/reference/ch58/eval_card.md` (local/historical artifact omitted), identifies these as local authored teaching tasks. Human verification remains pending. Qwen pretraining contamination is unverified. Paper QA is supplied-context answer extraction. The instruction bank has a small template family. Arithmetic strict success includes the final-line formatting requirement. These statements are part of the evidence, not boilerplate to hide at the bottom of a benchmark release.

Version the task when prompts, references, normalization, constraints, group assignments, or aggregation rules change. Version the runner when chat templates, tokenization boundaries, precision, truncation policy, or decoding behavior change. Record source hashes even when a friendly version string is present.

Keep train, development, and test responsibilities separate. A leakage audit can find overlap against accessible corpora, but it cannot reverse information already used to optimize a system. If a team repeatedly investigates the same failures, reserve a fresh confirmation set. If an evaluation becomes a target for optimization, regularly inspect whether improvements reflect the intended construct or a shortcut through its scoring rules. This is the practical continuation of Chapter 42 §42.4's Goodhart discussion and Chapter 24's reward over-optimization lesson.

Release per-item records when permitted by the data's privacy and licensing constraints. This local bank contains arithmetic, benign instruction topics, and repository explainer excerpts. For sensitive deployments, a public report may need aggregate evidence plus a controlled audit path. Never assume that “for evaluation” grants permission to publish private inputs.

The final cache policy was hardened after the batch-order experiment. The original run-specific harness versions are archived by their source hashes, and the final code has an additional regression test for batch-context cache identity. The report also lists unsuccessful development attempts. A cache-resolution error, an unsupported constructor argument, a standard-library filename collision, and a serialization problem were fixed during this chapter's execution. They remain in `runs/58/` rather than being replaced with a polished transcript. Chapter 36 §36.1's run contract and Chapter 50 §50.6b's engineering practice apply to evaluation code too.

## 58.9 Troubleshooting the instrument

> **Mental model**
>
> `unexpected score → inspect observations → isolate layer → change one thing → preserve both runs`
>
> **Model:** Debug the measurement before explaining the model.
>
> **Replace:** “The model got worse” with “Which layer first differs from the intended protocol?”
>
> **Do now:** Open a failed item and compare its raw text with the scoring contract.

| Symptom | Likely layer | Concrete next check |
|---|---|---|
| Every item scores zero | Scorer or output contract | Feed one known-good answer directly to the scorer |
| Correct arithmetic is rejected | Extraction grammar | Inspect Markdown and final-line boundaries; preserve strict and revised scores |
| Dry run works but inference fails | Runner/model availability | Check snapshot files and selected device before changing task data |
| `--device cuda` fails with no CUDA device | Execution surface | Check `hostname` (Spark, not laptop) and the project venv; do not conclude the driver is broken |
| Run waits without output | Shared GPU lock | Inspect ownership; waiting is different from a hung model |
| Qwen3 cache is reported incomplete | Snapshot resolver | Resolve available model files; missing README is not missing weights |
| Only long paper questions fail | Context/output budget | Check prompt length, overflow rejection, and finish reason |
| Repeated run changes sampled outputs | Seed policy | Check item-derived seeds and whether cache misses consume a shared RNG stream |
| Resumed results contain duplicate IDs | Persistence logic | Rebuild ordered reports from unique item keys instead of appending scores |
| Report improves after timeouts | Denominator policy | Count failures and ensure they remain in the main denominator |
| JSON answer looks right but fails | Format contract | Check fences, extra keys, duplicate keys, and exact values |
| Bootstrap interval is `[0,0]` | Boundary behavior | Use Wilson for binary boundary evidence; do not claim certainty |
| Judge always accepts plausible prose | Rubric/model validity | Inspect false acceptances against programmatic and human review |
| Import error mentions partially initialized statistics | Python module shadowing | Avoid naming a local module after the standard library |
| lm-eval and local accuracy differ | Protocol or generation | Compare prompts, raw responses, per-item scores, then batch ordering |

### 🔬 Do: an experiment, end to end

**Research move: re-test the chapter's own headline under a second, declared scoring policy, with a paired interval and an audit of what the broader policy accepts.** §58.5 claims that removing bold markers reverses the ranking; §58.6 resolved the *strict* gap with a paired interval. Nobody has yet put the reversal through the same paired test, or checked whether the broader parser credits responses it should not. A claim the author has not tested is exactly what a reviewer tests first.

Use these components together in [Chapter 62](62_project_test_and_eval_suite_for_this_repo.md).

**Hypothesis.** Under the remove-bold policy Qwen3 beats Qwen2.5 with a paired 95% interval that excludes zero, and the policy credits no response that states two different final answers. **Prediction.** Before running anything, write a `Prediction:` line in `work/chapters/ch58/log.md` with three entries: (a) of the 60 items Qwen3 lost to Qwen2.5 under the strict parser, how many are *still* Qwen3 losses after bold removal; (b) whether the remove-bold paired 95% interval for Qwen3 − Qwen2.5 excludes zero; (c) how many of the 111 rescued Qwen3 responses contain two `FINAL:` lines with different integers. 📓 scores against this line.

**Design.** Independent variable: the extraction policy (strict versus remove-bold). Control: the same saved response text, item IDs, weights and prompts; nothing is regenerated. Baseline: the frozen strict scorer. By default both commands read the author's saved responses in `runs/58/` (read-only). If you ran both models yourself on the Spark in §58.5, add `--runs work/chapters/ch58` to the first command and set `RUNS=work/chapters/ch58` in the second, so the experiment is about *your* responses.

**Run it** **[run here]** (CPU, a few seconds; no model is loaded). Both write only to `work/chapters/ch58/`, and the second refuses to overwrite an earlier result:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/eval_diagnostics.py
RUNS=work/chapters/ch58 OMP_NUM_THREADS=4 .venv/bin/python - <<'PY'
import json, os, re, sys
sys.path[:0] = ['code/evals', 'code/eval']
from bootstrap_ci import paired_ci
from ch58_stats import exact_sign
d, runs = 'work/chapters/ch58', os.environ['RUNS']
diag = json.load(open(f'{d}/format_diagnostic.json'))
a, b = diag['qwen3']['rows'], diag['qwen25']['rows']
assert [r['id'] for r in a] == [r['id'] for r in b], 'item IDs must align'
out = {}
for policy in ['strict', 'remove_bold_markers']:
    x, y = [r[policy] for r in a], [r[policy] for r in b]
    wins = sum(p > q for p, q in zip(x, y)); losses = sum(p < q for p, q in zip(x, y))
    ci = paired_ci(x, y)  # Qwen3 minus Qwen2.5, item bootstrap, seed 0, 10,000 resamples
    out[policy] = dict(wins=wins, losses=losses, ties=len(x) - wins - losses, diff=ci['mean'],
                       low=ci['low'], high=ci['high'], sign_p=exact_sign(wins, losses))
    print(f"{policy:<20} qwen3-qwen25={ci['mean']:+.3f} paired95=[{ci['low']:+.3f},{ci['high']:+.3f}] "
          f"wins={wins} losses={losses} ties={out[policy]['ties']} sign_p={out[policy]['sign_p']:.3g}")
rows = json.load(open(f'{runs}/qwen3/arithmetic/report.json'))['rows']
rescued = [i for i, r in enumerate(a) if r['remove_bold_markers'] > r['strict']]
finals = [set(re.findall(r'FINAL:\s*(-?\d+)', rows[i]['response']['text'].replace('**', ''))) for i in rescued]
out['rescue_audit'] = dict(rescued=len(rescued), contradictory=sum(len(f) != 1 for f in finals),
                           read_by_hand=[a[i]['id'] for i in rescued[::11]])
print(f"rescued={len(rescued)} with_conflicting_FINAL_lines={out['rescue_audit']['contradictory']}")
print('read these by hand:', ' '.join(out['rescue_audit']['read_by_hand']))
json.dump(out, open(f'{d}/paired_policy.json', 'x'), indent=1)
PY
```

Then read the listed rescued responses yourself (search their IDs in `work/chapters/ch58/qwen3/arithmetic/report.md`, or in your own report) and note in the log whether each is a correct calculation with a single final answer. The mechanical audit catches conflicting `FINAL:` lines; only reading catches a correct final line under a wrong scratchpad.

Fill this table in your log from your output:

| Policy | Qwen3 wins | Qwen3 losses | Ties | Qwen3 − Qwen2.5 | Paired 95% interval | Exact sign p |
|---|---:|---:|---:|---:|---|---:|
| strict | | | | | | |
| remove-bold (post-hoc) | | | | | | |

Rescued Qwen3 responses: ___; with conflicting `FINAL:` lines: ___; read by hand and judged correct: ___ / ___.

**Metric:** the paired difference in item success, Qwen3 minus Qwen2.5, on the same 200 IDs, with its discordant counts; and the count of rescued responses that state conflicting answers. **Error bar / variance source:** item sampling only, estimated by a seeded paired percentile bootstrap over items (seed 0, 10,000 resamples) and an exact sign test on discordant items. No generation is rerun, so generation randomness is *not* in this interval; §58.6's sampled runs (accuracies 0.55, 0.30, 0.20 across three seeds) show how large that other source can be. **What would change your mind:** if the remove-bold interval includes zero, the §58.5 sentence "The ranking reverses" is not supported and should become "the gap closes"; if even one rescued response states two different final integers, the remove-bold policy over-credits and 0.92 is an upper bound, not a score; if more than ten of the 60 strict losses survive bold removal, Qwen3's strict deficit is not mainly formatting. **What this does not show:** that Qwen3 is better at arithmetic in general (one authored bank, greedy decoding, one prompt), that remove-bold is the right construct (that is a decision to declare before the next task version, §58.5), or anything about seeds, temperature or the seven truncated Qwen3 responses.

**Reference result (compare after filling your table).** **[run here]**, laptop x86, author's archived responses in `runs/58/`:

```text
strict               qwen3-qwen25=-0.235 paired95=[-0.310,-0.160] wins=13 losses=60 ties=127 sign_p=2.31e-08
remove_bold_markers  qwen3-qwen25=+0.320 paired95=[+0.255,+0.390] wins=67 losses=3 ties=130 sign_p=9.69e-17
rescued=111 with_conflicting_FINAL_lines=0
```

The strict row reproduces the §58.6 table exactly. Under the post-hoc policy only 3 of the 60 strict losses survive, the interval excludes zero, and no rescued response contradicts itself, so on this bank the reversal survives the test it had not yet faced. The per-model diagnostic is `runs/58/format_diagnostic.json` **[run on the Spark, CPU]**: Qwen2.5 strict 0.600 and remove-bold 0.600 (0 rescued); Qwen3 strict 0.365 [0.300, 0.430] and remove-bold 0.920 [0.880, 0.955]; the laptop replay reproduces these values exactly. A downstream consumer that requires the exact strict format would still justify strict success as the application metric: the test settles what the gap is *about*, not which policy an application should use.

Next inspect arithmetic slices in `statistics.json`: Qwen3 strict accuracy is `0.84` on addition, `0.46` on subtraction, `0.16` on multiplication, and `0.00` on two-step items. These are operation slices, not a calibrated scalar difficulty scale. Relate them to formatting and truncation before inventing a cognitive explanation.

### 🛠 Build: the artefact

Keep a reproducible portfolio bundle under `work/chapters/ch58/`: the three item sets, registry, harness and scorer source snapshots, the measured summaries, your 🔬 results (`format_diagnostic.json`, `paired_policy.json`), an eval card, your abstract and your log. The bundle script hashes its copied files and verifies source/destination equality. It refuses to start before your 🔬 result exists, and never overwrites an existing `eval_card.md`, `README.md` or `log.md`. It does not copy model weights or create a claim of human review.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/portfolio.py
```

```text
{"copied_files": 13, "hashes_match": true, "kept_existing": ["log.md"], "portfolio": "work/chapters/ch58"}
```

**[run here]**, after the 🔬 run, with a log already started. The fourteenth manifest entry is your `format_diagnostic.json`. The author's bundle (`runs/58/portfolio.log`: 14 copied files) is `runs/research/reference/ch58/` (local/historical artifact omitted); compare, do not copy. Edit `eval_card.md` to describe your run (its "claims this evidence does not support" field must now include what your paired test leaves open), write your abstract (🗣 Speak) and score your prediction (📓 Act). Then run both checks:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/check_ch58.py
.venv/bin/python - <<'PY'  # the 🔬 additions to the done-when
import json, pathlib, re
d = pathlib.Path('work/chapters/ch58')
p = json.loads((d / 'paired_policy.json').read_text())  # absent until you run the 🔬 analysis
assert {'strict', 'remove_bold_markers', 'rescue_audit'} <= p.keys(), 'rerun the 🔬 analysis'
log = (d / 'log.md').read_text()
assert re.search(r'^Prediction:[ \t]*[^_\s\[]', log, re.M), 'log.md: write your prediction, not a blank ____ line'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md: score it hit / near / miss'
ref = pathlib.Path('runs/research/reference/ch58/abstract.md').read_text()
mine = (d / 'abstract.md').read_text()
copied = [s for s in re.split(r'(?<=[.!?])\s+', ref) if len(s.split()) > 6 and s.strip() in mine]
assert not copied, f'abstract.md reuses a reference sentence: {copied[0][:60]}...'
assert re.search(r'paired', mine, re.I), 'abstract.md: report the paired result from your 🔬 run'
print('Chapter 58 🔬 additions: PASS')
PY
```

**Done when:** `check_ch58.py` ends with `Chapter 58 done-when: PASS` and the second command prints `Chapter 58 🔬 additions: PASS`. Together they require your diagnostic over all 200 stable item IDs, matching manifest hashes, an eval card, your own 130–170-word abstract that names the strict result, the post-hoc diagnostic and the paired result without reusing any sentence of the reference abstract, your `paired_policy.json`, and a log with a written prediction and a score that uses both vocabularies (`Prediction score: near (partly met) — …`, because `check_ch58.py` reads met / failed / partly and the second check reads hit / near / miss). On a fresh clone both fail. Chapter 50 §50.2 explains how to package this evidence for another reader.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* run using this skeleton: **claim**—under the strict parser Qwen2.5 leads on this arithmetic bank, and under the declared post-hoc remove-bold policy the paired result reverses; **why**—the strict parser scores the final-line format as well as the calculation; **evidence**—your two paired rows (wins, losses, interval) and the rescue audit count; **caveat**—the second policy was chosen after reading failures, item sampling is the only variance source in your interval, and the bank is one authored set. Explain why a result can be statistically precise and answer the wrong question.

Whiteboard task: draw the evaluation pipeline from memory, then derive $\widehat p$ and its Bernoulli standard error. Mark where item sampling enters and where scorer bias enters. Draw a second arrow for generation-seed variance rather than hiding it inside the item interval. Then derive, from the discordant counts alone, why the paired difference equals (wins − losses)/200.

Write a 150-word abstract of your own result in `work/chapters/ch58/abstract.md` (the check accepts 130–170 words): the precise claim, your paired numbers, and its hedge. The author's abstract (also in `runs/research/reference/ch58/abstract.md`) is a model of structure, not text to reuse; it predates the paired test of the reversal:

We constructed local evaluations for arithmetic, instruction following, and supplied-context paper question answering. The item banks contained 200, 60, and 40 examples, respectively. A dependency-light harness preserved model responses, scoring contracts, failures, and uncertainty estimates. Under the frozen arithmetic parser, Qwen2.5 achieved 60.0% accuracy and Qwen3 achieved 36.5%. A post-hoc diagnostic removing bold Markdown markers left Qwen2.5 unchanged but raised Qwen3 to 92.0%, demonstrating strong construct sensitivity to answer formatting. The local model judge agreed with programmatic paper-answer decisions on 61.25% of valid judgments. An lm-eval cross-check produced different responses despite matching prompts; matching its batching order reproduced its outputs. These findings characterize specific authored tasks and execution settings, rather than general model capability. Item dependence, limited coverage, incomplete contamination knowledge, and pending independent human verification constrain broader interpretation. The artifacts support auditable replication and motivate preregistered normalization policies, source-aware uncertainty, and fresh confirmation items before real world deployment decisions.

Research discussion: “Why not publish only the normalized score?” *Because the normalization was selected after failure inspection; retaining the original protocol exposes the intervention and prevents retroactive hypothesis selection.* “What would establish semantic answer quality?” *A reviewed rubric and independent adjudication of disagreements, not agreement between two imperfect automatic graders alone.* “Does matching lm-eval prove correctness?” *It checks consistency across pipeline components; shared scorer defects can survive both implementations.*

**The senior-researcher follow-up** — the one question a senior colleague asks after your two minutes: “You chose remove-bold after reading Qwen3's failures. How do you know the policy is not tuned to Qwen3?” *A good answer admits the selection effect and proposes the test that removes it: freeze the remove-bold policy now, then apply it unchanged to a model you have not inspected (or to a fresh confirmation bank written before looking at any responses), and report whether rescues stay near zero for models that do not use bold. It notes that Qwen2.5's 0 rescued is weak evidence of neutrality, because Qwen2.5 simply never writes bold.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch58/log.md` with the fields of [the research-log template](../code/research/research_log_template.md): date and timezone, question, prediction (both the 🧠 line and the 🔬 line, as written before you ran anything), setup (which `--runs` directory you read, source hashes from the manifest), result (your filled table and a link to `paired_policy.json`), surprise, decision and next. Record whether your 🧠 prediction was meant to concern calculation alone or calculation plus format; do not silently reinterpret it after seeing the diagnostic.

**Score the predictions** on `Prediction score:` lines. 🧠: **hit** if your Qwen2.5 figure was within 5 points of the measured 60.0% and you called the direction of Qwen3's strict difference; **near** if only one of the two; **miss** otherwise. 🔬: **hit** if (a) is within 3 of the measured count and (b) and (c) are right; **near** if two of the three are right; **miss** otherwise. Write each as e.g. `Prediction score: near (partly met) — …` so both checks can read it.

Leave yourself these open questions: would new, independently written instruction templates preserve the observed ranking? Would human adjudication change the paper-QA conclusion? Would a longer answer budget reduce formatting failures? Would the frozen remove-bold policy rescue anything for a third model you have not inspected? Link the first to [Chapter 47 §47.4](47_how_research_works.md#474-design-the-comparison-before-writing-the-launch-command), the second to [Chapter 42 §42.6](42_evaluation.md#426-chat-models-and-llm-as-judge) and [Chapter 59 §59.2](59_evaluating_systems.md#592-llm-as-judge-done-right), the third to [the chain-of-thought explainer](../paper/explainers/wei_chain_of_thought_2201.11903.md), and the fourth to [Chapter 63](63_evaluating_research_claims.md) on post-hoc analysis.

**Submit for critique.** Render the fixed prompt with your own files, then paste it into Claude or Codex together with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch58/log.md ABSTRACT=work/chapters/ch58/abstract.md \
  RESULTS=work/chapters/ch58/paired_policy.json RAW=work/chapters/ch58/format_diagnostic.json \
  > work/chapters/ch58/critique_prompt.txt
```

Ask especially for claim precision and design validity. Record the critique verbatim in the log, then your three-line response: agree / disagree with evidence / next step ([`critique_prompt.md`](../code/research/critique_prompt.md) explains why to wait before answering). A successful script run completes the artefact; defending and revising the claim completes this learning loop.

## ✅ Check yourself

> **Mental model:** Retrieval from memory exposes gaps that rereading hides. Replace recognition with explanation. Do now: answer before uncovering the italic text.

1. What does a task define that “accuracy” does not? *The inputs, accepted behaviors, sampling population, and grading contract to which accuracy refers.*
2. Can an eval be reliable but invalid? *Yes. A deterministic scorer can consistently measure the wrong construct.*
3. Why are paraphrases not automatically independent items? *They share underlying content and likely failure causes; preserve their parent group.*
4. Why did strict arithmetic favor Qwen2.5 while the bold-removal diagnostic favored Qwen3? *The strict parser rejected many correct Qwen3 answers with Markdown formatting.*
5. Why cache responses rather than only scores? *Responses can be audited and rescored; cached scalar scores hide extraction and scorer changes.*
6. What does an all-zero bootstrap interval fail to establish? *It does not establish zero population success probability; the empirical resamples contain no unseen successes.*
7. Why use a paired comparison? *Both models answered the same items, so their within-item differences preserve shared difficulty information.*
8. Does model-judge agreement establish ground truth? *No. The programmatic contract and judge can agree or disagree while both remain fallible; human adjudication and construct validity are separate questions.*

## Sources

Every page below was opened on 2026-12-08 unless its entry says otherwise. Chapter-internal evidence (run logs, receipts) is cited where it is used and is not repeated here.

**Primary sources**

1. Papineni, Roukos, Ward, Zhu, [“Bleu: a Method for Automatic Evaluation of Machine Translation”](https://aclanthology.org/P02-1040/), ACL 2002, pp. 311–318, accessed 2026-12-08 ([PDF](https://aclanthology.org/P02-1040.pdf) §2.1 modified n-gram precision with clipped counts; §2.2 brevity penalty). Used in §58.4.
2. Popović, [“chrF: character n-gram F-score for automatic MT evaluation”](https://aclanthology.org/W15-3049/), WMT 2015, pp. 392–395, accessed 2026-12-08 (bibliographic page only; the PDF was not read). Used in §58.4.
3. Post, [SacreBLEU README](https://github.com/mjpost/sacrebleu), accessed 2026-12-08. Version signatures; BLEU, chrF, chrF++ and TER. Used in §58.4.
4. OpenAI, [human-eval README](https://github.com/openai/human-eval), accessed 2026-12-08. “This program exists to run untrusted model-generated code”; the execution call ships commented out. Used in §58.1 and §58.4.
5. EleutherAI, lm-evaluation-harness, [`docs/interface.md`](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md) and [`docs/API_guide.md`](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/API_guide.md), accessed 2026-12-08. CLI flags (`--tasks`, `--limit`, `--log_samples`, `--apply_chat_template`); current command form `lm-eval run`. Used in §58.7.
6. Zheng et al., [“Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena”](https://arxiv.org/abs/2306.05685), accessed 2026-12-08 (abstract: position, verbosity and self-enhancement biases; over 80% agreement for strong judges).
7. UK AI Security Institute, [Inspect](https://inspect.aisi.org.uk/), accessed 2026-12-08. A task combines datasets, solvers and scorers.
8. OpenAI, [evals README](https://github.com/openai/evals), accessed 2026-12-08. “A framework for evaluating LLMs and LLM systems, and an open-source registry of benchmarks.”
9. Google, [BIG-bench README](https://github.com/google/BIG-bench), accessed 2026-12-08. A collaborative benchmark with more than 200 tasks.
10. [Ragas documentation](https://docs.ragas.io/en/stable/), accessed 2026-12-08. Evaluation tooling for LLM applications.
11. Hypothesis project, [API reference: settings](https://hypothesis.readthedocs.io/en/latest/reference/api.html), accessed 2026-12-08. `max_examples` default 100; `deadline` default 200 ms (none on CI); `derandomize` seeds from a hash of the test function; `database=None` stores nothing; failing cases are shrunk to a minimal example.

**Secondary sources to expand with**

- Chapter 42 (evaluation) and Math Foundations 4 in this tutorial, for intervals and tests.
- Wilson (1927), “Probable inference, the law of succession, and statistical inference”; Efron and Tibshirani, *An Introduction to the Bootstrap*; Holm (1979); Cohen (1960): the original statements of the interval, resampling, correction and agreement statistics used in §58.6.
- Dror et al., “The Hitchhiker's Guide to Testing Statistical Significance in NLP” (ACL 2018).

**Unverified claims**

- The lm-eval `docs/task_guide.md` page cited in §58.7, the IFEval paper and the HELM site were not re-opened in this pass: (unverified) today. The SWE-bench site loaded only its leaderboard header in this pass, and the promptfoo pages were not opened; the one-line descriptions of those two in the public-tools table are (unverified) here.

Previous: [Chapter 38: Study guide: how to learn all of this ←](38_study_guide.md)

Next: [Chapter 59: Evaluating systems — judges, RAG, agents, long context, safety, code, humans →](59_evaluating_systems.md)
