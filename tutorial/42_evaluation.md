# Chapter 42: Evaluation: how do you know a model is good?

> **Level:** 301. Assumes Chapters 10 (perplexity and BLEU), 16 (information and calibration), 23.9–23.11 (translation scoring), 24 (post-training), 33.3 (a local chat server), and 36 (experiment directories).
> **Goal:** Build an evaluation toolkit that measures language modelling, benchmark performance, translation and chat behaviour; attach uncertainty and provenance to every result; and use it on your own training runs on the Spark.
> **Code:** [`code/eval/`](../code/eval/): `perplexity.py`, `bootstrap_ci.py`, `contamination.py`, `judge.py`, `evaluate_run.py`, `test_eval.py`, plus `calibration.py`, `translation.py` and `demos.py` · notebook: [notebooks/nb42_evaluation.ipynb](../notebooks/nb42_evaluation.ipynb)

---

A model can sound confident while wrong, lower loss without becoming helpful, or remember benchmark answers. Evaluation replaces “seems good” with an explicit question, repeatable measurement and clear limits.

All measurements are **[run on the Spark]**, on `example-gpu-host`. A **fixture** has hand-authored inputs; it is not a model benchmark. **[from docs]** carries a source URL; **[expected; unverified]** marks unexecuted work. Chapter 35 and translation checkpoints were absent. [Chapter 39.8](39_data_engineering.md#398-mixing-curriculum-repetition-and-contamination) arrived during review; its document audit complements §42.4.

The shared `.venv` is used throughout. `runs/42/run_command.py` sets the displayed thread/cache environment and records arguments, exit status, wall time and combined stdout/stderr. Printed commands are its recorded inner commands. Results go to `runs/42/`; public model/data downloads populate `runs/hf_cache`.

`flock` is outside `timeout`: the execution budget starts after the shared advisory lock is acquired. Every GPU job follows the ten-minute rule. The sandbox initially lacked driver access; the host probe succeeded. This is a surface difference, not a broken-GPU diagnosis.

### 🧠 Think: the question behind this chapter

Can a score improve without a model changing? [Matt Post](../paper/explainers/post_clarity_bleu_1804.08771.md) challenged underspecified BLEU comparisons because preprocessing changes the measurement. Apply that reporting lesson to this chapter's ARC results: summed and character-normalized option likelihoods define different decision rules. The tempting prior treats a benchmark name as a complete protocol. We ask whether the observed score difference survives paired item uncertainty, without performing any new inference.

Prediction: ____ (write it in your log before continuing). On 200 ARC-Easy questions, write (a) the change in accuracy, in points, when the decision rule switches from summed to character-normalized option likelihood; (b) how many questions you expect to switch from wrong to right and from right to wrong; and (c) whether a paired 95% interval for the change will include zero.

## 42.1 What are we measuring, and how uncertain is it?

> **Mental model — what / why / how**
>
> ```text
> question about deployment -> population of future requests
>                         -> sampled evaluation items
>                         -> model + prompt + decoding policy
>                         -> scorer -> item scores -> estimate + uncertainty
> ```
>
> **What:** An evaluation observes one configured system on one set of items.
> **Why it clicks:** The score estimates a property of a request population, not a permanent quality stored inside the weights.
> **Misconception replaced:** “A percentage is exact because the computer calculated it exactly.”
> **How to prove it:** Inspect the execution environment, then resample the same item scores. The first experiment identifies the machine and interpreter; the second changes the sampled items while leaving the scoring rule fixed.

This CPU command reads installed versions rather than trusting requirements:

```bash
.venv/bin/python runs/42/environment.py
```

**[run on the Spark]**
```text
host example-gpu-host architecture aarch64
python 3.12.3 executable /home/learner/file.transformer/.venv/bin/python
torch 2.14.1+cu130
transformers 5.18.0
numpy 2.5.2
pytest 9.1.1
sacrebleu 2.6.0
datasets 5.1.0
lm_eval 0.4.13
unbabel-comet not installed
torch runtime 13.0
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

A **capability** is an ability demonstrated under a protocol. **Behaviour** is how the configured system acts: following instructions, refusing a request, or admitting uncertainty. Prompts, tools and decoding belong to that system.

**Intrinsic** evaluation examines modelling itself, such as next-token likelihood. **Extrinsic** evaluation examines success at an outside task, such as translation. Both require a declared request distribution.

Training loss rewards predicting recorded tokens. Useful assistance may require clarification, alternative wording or refusing plausible but harmful text. Chapter 24's **alignment tax** describes post-training improving desired behaviour while worsening another measured capability. Measure both under fixed protocols before declaring a tradeoff.

### Accuracy, standard error and a worked example

Let $y_i$ be an item score: one for correct, zero for incorrect. Let $n$ be the number of independently sampled items, $i$ their index, and $\hat p$ the observed accuracy. Then

$$\hat p=\frac{1}{n}\sum_{i=1}^{n}y_i,
\qquad \widehat{\mathrm{SE}}(\hat p)=\sqrt{\frac{\hat p(1-\hat p)}{n}}.$$

**Standard error** (SE) estimates the standard deviation of the sample average. A **Bernoulli** variable has two outcomes, correct/incorrect. Its variance is $p(1-p)$, where $p$ is unknown population accuracy. Independence divides mean variance by $n$; we substitute observed accuracy.

A **confidence interval** (CI) is an interval-building procedure with stated coverage across repeated samples under its assumptions. The approximate normal interval is $\hat p\pm z\widehat{\mathrm{SE}}$, where $z$ is a quantile of the bell-shaped standard-normal distribution.

Run the statistics module on CPU. It creates balanced correctness fixtures and draws bootstrap samples; it does not query a model or change a checkpoint:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/eval/bootstrap_ci.py
```

**[run on the Spark]**
```text
{"n": 100, "accuracy": 0.5, "se": 0.05, "normal_half_width": 0.0979981992270027, "bootstrap": {"mean": 0.5, "low": 0.4, "high": 0.6, "n": 100}, "wilson": [0.4038315303659956, 0.5961684696340044]}
{"n": 400, "accuracy": 0.5, "se": 0.025, "normal_half_width": 0.04899909961350135, "bootstrap": {"mean": 0.5, "low": 0.45, "high": 0.55, "n": 400}, "wilson": [0.451234504169709, 0.548765495830291]}
{"n": 1600, "accuracy": 0.5, "se": 0.0125, "normal_half_width": 0.024499549806750676, "bootstrap": {"mean": 0.5, "low": 0.47625, "high": 0.525, "n": 1600}, "wilson": [0.4755298079684015, 0.5244701920315985]}
paired {'mean': 0.0, 'low': -0.75, 'high': 0.75, 'n': 4}
```

For the printed $n=100$, $\hat p=0.5$ example, the variance estimate is $0.5(1-0.5)/100$, its square root is $0.05$, and multiplying by the measured normal quantile gives approximately $0.098$. In percentage-point units, that is nearly ±10 points. The bootstrap interval is exactly 0.4–0.6 in this seeded run. This is the worst-case scale of binomial sampling uncertainty, not a claim that every evaluation has that interval. Near the boundaries, the normal approximation can misbehave; the module also reports a **Wilson interval**, a binomial interval that remains informative when all sampled answers agree.

Observe the larger fixtures: increasing sample size from 100 to 400 halves SE, and increasing it to 1600 halves SE again. SE shrinks in proportion to $1/\sqrt{n}$: quadrupling the items halves it. To plan a half-width $h$ under the normal approximation, rearrange the SE equation:

$$n\;\gtrsim\;\frac{z^2p(1-p)}{h^2}.$$

Here $h$ is an accuracy fraction, not a percentage-point integer; $p$ is the anticipated population accuracy. The request-type experiment in §42.3 computes the normal quantile and rounds this expression upward for $p=0.5$, $h=0.05$, giving 385 items. This is planning arithmetic, not a promise of coverage for dependent or selectively chosen items.

### Bootstrap intervals, without magic

Reported bootstrap intervals use nominal 95% coverage, 10,000 resamples and seed zero.

A **bootstrap** samples from the observed items with replacement: an item may appear repeatedly while another is absent. For each resample, recompute the statistic. A **percentile interval** takes the desired lower and upper quantiles of those resampled statistics. A quantile is a threshold below which a specified fraction of observations lies. This implementation follows the basic resampling idea described in the [SciPy bootstrap documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) **[from docs]**; it uses NumPy rather than depending on SciPy.

This short runnable excerpt reproduces the first bootstrap result from the module when executed with `PYTHONPATH=code/eval`:

```python
from bootstrap_ci import bootstrap_ci
scores = [0.0, 1.0] * 50
result = bootstrap_ci(scores, seed=0)
print(result)
```

Run that saved excerpt with its import path declared:

```bash
PYTHONPATH=code/eval .venv/bin/python runs/42/bootstrap_excerpt.py
```

**[run on the Spark]**
```text
{'mean': 0.5, 'low': 0.4, 'high': 0.6, 'n': 100}
```

The import selects our function; the balanced fixture is resampled with a local seeded generator. Printing returns percentile bounds. The seed gives reproducibility, not more real-world evidence.

For a **paired bootstrap**, compare models on the same questions and resample per-question score differences. Resampling models separately loses their shared question difficulty. The printed paired fixture has mean difference zero with a wide interval; it does not establish equivalence.

Choose the independence unit: resample passages, documents or conversations when their questions share context. First-items `--limit` runs are pipeline checks, not random population samples. Intervals do not repair biased selection, wrong labels, contamination or test-set prompt tuning.

## 42.2 Perplexity done right

> **Mental model — what / why / how**
>
> ```text
> immutable UTF-8 bytes -> reversible tokenizer -> conditioning prefix + token IDs
>       -> overlapping context windows -> next-token logits
>       -> select NEW targets only -> sum negative log-probabilities
>       -> divide by scored tokens (PPL) or original bytes (bits/byte)
> ```
>
> **What:** We account for the probability cost of each target exactly once.
> **Why it clicks:** Overlap supplies context; it does not give permission to count the same target repeatedly.
> **Misconception replaced:** “Average the window perplexities and ignore tokenization.”
> **How to prove it:** Print global input and target positions for a short sequence, then score identical raw text with different strides. The position experiment runs entirely on CPU.

This CPU probe exposes global target accounting:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/eval/demos.py windows
```

**[run on the Spark]**
```text
input positions [0, 1, 2, 3] score targets [1, 2, 3]
input positions [2, 3, 4, 5] score targets [4, 5]
input positions [4, 5, 6, 7] score targets [6, 7]
input positions [6, 7, 8, 9] score targets [8, 9]
nll 2.0794415416798357 mean 1.0397207708399179 ppl 2.82842712474619 bpb_for_3_bytes 1.0
UTF-8 1 character 2 bytes
```

A **stride** advances the window's right edge. Smaller strides recompute more overlapping context. A **sliding window** is a moving bounded sequence slice. In the probe, context four and stride two cover target positions one through nine once; position zero is the conditioning prefix.

For text tokens $x_1,\ldots,x_T$, let $T$ be their count, $x_{<t}$ the available earlier context, and $p_\theta$ the distribution from model parameters $\theta$. Let $L$ be total negative log-likelihood in natural-log units, called **nats**:

$$L=-\sum_{t=1}^{T}\ln p_\theta(x_t\mid x_{<t}),
\qquad \mathrm{PPL}=\exp(L/T).$$

The example gives the correct tokens probabilities 0.5 and 0.25. Their total surprise is $-\ln(0.5)-\ln(0.25)=2.0794415416798357$ nats. Divide by the two scored tokens to get the printed mean; exponentiation gives PPL 2.82842712474619. Chapter 16.7 explains the effective-branching interpretation. PPL is not the probability of being useful, and a confidence in a particular answer is a different object.

### What the implementation actually does

`encode_exact()` reads raw text, tokenizes without automatic special-token insertion and checks that decoding returns the identical string. The lab character tokenizer normally drops unknown characters; this wrapper rejects them. Dropping them would change the evaluation text while retaining an apparently valid score.

For HF models the prefix is beginning-of-sequence (BOS) if defined, otherwise end-of-sequence (EOS). The lab uses a space: its whitespace-collapsed vocabulary has no newline. This scores the first text token too. Prefixes differ by model and contribute neither target loss nor bytes; their IDs are recorded.

`windows()` emits start, exclusive end and first-new-target offsets. Stride must be smaller than context so every new target retains a preceding input. The initial window scores after the prefix; later windows score only new targets, including the actual final partial advance.

At each window, Python constructs an integer tensor of shape `(1, T_window)`, transfers it to the requested device, and calls the model in evaluation mode under `torch.inference_mode()`. Evaluation mode disables training-specific behaviour such as dropout. Inference mode disables gradient recording. Neither performs an optimizer update. Attention still uses causal masking, so each position predicts its successor without seeing that successor.

This excerpt is the central accounting operation:

```python
# x: (1, window_tokens); logits: (1, window_tokens, vocabulary)
a = first_target - start
z = logits[:, a - 1:-1, :].float()  # (1, new_targets, vocabulary)
y = x[:, a:]                       # (1, new_targets)
loss = F.cross_entropy(z.flatten(0, 1), y.flatten(), reduction="sum")
```

The first line converts the global offset to a local one. `a - 1` selects the predicting logit; the last logit has no in-window target. `y` selects matching IDs. Flattening merges batch/time. Summed cross-entropy and target counts accumulate separately. Float32 scoring cannot undo earlier inference rounding.

On CUDA, torch dispatches operations to kernels queued on a stream; the driver submits them to GB10. Returning a scalar loss to Python waits for its result. Unified memory does not remove placement or synchronization; see Chapters 31–32.

### Same bytes, different vocabularies

**Bits per byte**, abbreviated BPB, changes the denominator to the original UTF-8 byte count $B$:

$$\mathrm{BPB}=\frac{L}{B\ln 2}.$$

Here $\ln 2$ converts nats to bits; $B$ counts bytes of the scored text, excluding the prefix. In the measured probability fixture, the total surprise is three bits spread over three bytes, giving BPB 1.0. The Unicode probe prints that `é` is one character encoded as two UTF-8 bytes. Character counts and byte counts are not interchangeable.

BPB gives a common unit, not equal information cost. Models differ in probabilities, prefixes and segmentation. Equal token context also gives unequal byte context. Reversible tokenization preserves the text coding path; lossy normalization does not.

Our preparation command downloads the public WikiText test split and ARC sample, then records a contiguous representable span. It selects text; it never deletes unsupported characters inside the selected span:

```bash
HF_HOME=~/file.transformer/work/scratch/hf_cache OMP_NUM_THREADS=4 \
  timeout 600 .venv/bin/python runs/42/prepare.py
```

**[run on the Spark; excerpt, full output in `runs/42/prepare.log`]**
```text
corpus documents 124 benchmark items 200
translation checkpoints []
chapters 35/39 present False False
```

The selected slice is 963 characters/bytes, with offsets in `wiki_manifest.json`. It favours the lab vocabulary and starts mid-sentence. Raw text is retained; lab scoring rejects its unsupported characters. The checkpoint is Chapter 36's small trained Chapter 19 architecture, not a general pretrained LM.

Download weights once on CPU; this fills the explicitly named cache and does not run inference:

```bash
HF_HOME=~/file.transformer/work/scratch/hf_cache \
  timeout 600 .venv/bin/python runs/42/download_models.py
```

**[run on the Spark]**
```text
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
openai-community/gpt2 /home/learner/file.transformer/runs/hf_cache/hub/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e
Qwen/Qwen2.5-0.5B /home/learner/file.transformer/runs/hf_cache/hub/models--Qwen--Qwen2.5-0.5B/snapshots/060db6499f32faf8b98477b0a26969ef7d8b9987
```

Now run each model on the same slice. Each command waits for the shared lock, starts its timeout, loads one model, scores the stride choices, writes JSON, and exits to release its resources:

```bash
HF_HOME=~/file.transformer/work/scratch/hf_cache OMP_NUM_THREADS=4 \
flock ~/file.transformer/.gpu.lock timeout 600 \
  .venv/bin/python code/eval/perplexity.py \
  --model work/chapters/ch36/script-300/ckpt/last.pt --text runs/42/wiki.txt \
  --device cuda --out work/chapters/ch42/ppl_lab.json

HF_HOME=~/file.transformer/work/scratch/hf_cache OMP_NUM_THREADS=4 \
flock ~/file.transformer/.gpu.lock timeout 600 \
  .venv/bin/python code/eval/perplexity.py \
  --model openai-community/gpt2 --text runs/42/wiki.txt \
  --device cuda --out work/chapters/ch42/ppl_gpt2.json

HF_HOME=~/file.transformer/work/scratch/hf_cache OMP_NUM_THREADS=4 \
flock ~/file.transformer/.gpu.lock timeout 600 \
  .venv/bin/python code/eval/perplexity.py \
  --model Qwen/Qwen2.5-0.5B --text runs/42/wiki.txt \
  --device cuda --out work/chapters/ch42/ppl_qwen.json
```

**[run on the Spark; numeric stdout from those three commands]**
```text
{"model": "runs/36/script-300/ckpt/last.pt", "nll_nats": 2508.812155723572, "tokens": 963, "mean_nll": 2.605204730761757, "ppl": 13.53399584440926, "bytes": 963, "bits_per_byte": 3.7585159455704535, "context": 64, "stride": 16, "windows": 58}
{"model": "runs/36/script-300/ckpt/last.pt", "nll_nats": 2510.124800682068, "tokens": 963, "mean_nll": 2.6065678096386997, "ppl": 13.552456326954038, "bytes": 963, "bits_per_byte": 3.7604824527065595, "context": 64, "stride": 32, "windows": 30}
{"model": "runs/36/script-300/ckpt/last.pt", "nll_nats": 2514.729522705078, "tokens": 963, "mean_nll": 2.611349452445564, "ppl": 13.617414511916563, "bytes": 963, "bits_per_byte": 3.767380905071325, "context": 64, "stride": 63, "windows": 16}
{"model": "openai-community/gpt2", "nll_nats": 802.6603775024414, "tokens": 186, "mean_nll": 4.31537837366904, "ppl": 74.84193630522239, "bytes": 963, "bits_per_byte": 1.2024861330642114, "context": 64, "stride": 16, "windows": 9}
{"model": "openai-community/gpt2", "nll_nats": 814.1021575927734, "tokens": 186, "mean_nll": 4.376893320391255, "ppl": 79.59038709275593, "bytes": 963, "bits_per_byte": 1.2196273577737275, "context": 64, "stride": 32, "windows": 5}
{"model": "openai-community/gpt2", "nll_nats": 841.7251892089844, "tokens": 186, "mean_nll": 4.5254042430590555, "ppl": 92.33324335822117, "bytes": 963, "bits_per_byte": 1.2610101311143573, "context": 64, "stride": 63, "windows": 3}
{"model": "Qwen/Qwen2.5-0.5B", "nll_nats": 656.191234588623, "tokens": 185, "mean_nll": 3.5469796464249894, "ppl": 34.70832759278693, "bytes": 963, "bits_per_byte": 0.9830569470569188, "context": 64, "stride": 16, "windows": 9}
{"model": "Qwen/Qwen2.5-0.5B", "nll_nats": 657.5209426879883, "tokens": 185, "mean_nll": 3.5541672577729098, "ppl": 34.95869626052604, "bytes": 963, "bits_per_byte": 0.9850490169227383, "context": 64, "stride": 32, "windows": 5}
{"model": "Qwen/Qwen2.5-0.5B", "nll_nats": 708.6688537597656, "tokens": 185, "mean_nll": 3.8306424527554896, "ppl": 46.09214074691763, "bytes": 963, "bits_per_byte": 1.061675016564569, "context": 64, "stride": 63, "windows": 3}
```

At every stride the lab scores 963 tokens, GPT-2 scores 186, and Qwen scores 185, for the same 963 bytes. Larger strides use fewer windows and raise PPL in these runs. The lab's token PPL is smaller than GPT-2's, but its BPB is larger: the token denominators differ. HF inference uses bf16; the lab uses float32. These values are conditional on this slice and a context of 64 tokens, not standard full-WikiText scores. The [HF perplexity guide](https://huggingface.co/docs/transformers/perplexity) **[from docs]** explains the context-versus-stride tradeoff.

Sum target costs and counts before dividing; average neither PPL nor unequal-sized window losses. Exclude padding and prompts, and use unsmoothed likelihood. Preserve document boundaries when evaluating independent documents. Record context, stride, prefix, dtype and corpus hash.

## 42.3 Benchmarks: a named test is a protocol

> **Mental model — what / why / how**
>
> ```text
> task YAML + dataset split -> selected documents -> prompt + demonstrations
>   -> request objects -> tokenizer/model adapter -> log-probabilities OR text
>   -> task filters -> item metrics -> aggregation + standard error + saved samples
> ```
>
> **What:** A benchmark harness is a translator from task definitions to model requests and scoring rules.
> **Why it clicks:** The benchmark name alone does not identify what was sent to the model.
> **Misconception replaced:** “Multiple-choice accuracy measures the same behaviour as asking a chatbot to write the answer.”
> **How to prove it:** Read request types from the installed task files, then run likelihood and generation tasks and save their actual requests.

This CPU probe reads installed task formats and computes a normalization example:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/eval/demos.py requests
```

**[run on the Spark]**
```text
hellaswag/hellaswag.yaml
task: hellaswag
output_type: multiple_choice
doc_to_choice: "choices"
arc/arc_easy.yaml
task: arc_easy
output_type: multiple_choice
doc_to_choice: "{{choices.text}}"
gsm8k/gsm8k.yaml
task: gsm8k
output_type: generate_until
num_fewshot: 5
fixture_log_scores [-0.916290731874155, -1.2039728043259361, -1.6094379124341003, -2.3025850929940455]
raw winner 0 character-normalized winner 1
z_95 1.9599639845400536
items_for_5pt_half_width_at_p_half 385
```

The fixture gives four options probabilities 0.4, 0.3, 0.2 and 0.1, with character lengths one, eight, one and one. Raw log-likelihood selects index zero. Dividing the log scores by character length selects index one. Negative scores move toward zero when divided by a larger length. This changes the decision rule; it is not a harmless formatting choice.

### A map of the common tests

**Multiple choice** selects from supplied answers. **Generation** asks the model to produce text. **Exact match** compares a parsed answer with a reference using declared normalization. **Execution-based evaluation** runs generated code or a patch against tests. A **rubric** is a written scoring rule with specified criteria. The descriptions and protocols in this table are **[from docs]**, from the linked benchmark authors; no full-suite scores are claimed here.

| Benchmark | What it probes and how | What to watch |
|---|---|---|
| [MMLU](https://github.com/hendrycks/test) | Subject knowledge and problem solving across academic areas; typically multiple-choice answer scoring. | Prompt wording, demonstrations, subject aggregation and leaked questions can change conclusions. |
| [GSM8K](https://github.com/openai/grade-school-math) | Grade-school mathematical word problems; generate reasoning and extract a final numerical answer. | Formatting failures, arithmetic errors and incorrect reasoning with a lucky final answer are different failure classes. |
| [HumanEval](https://github.com/openai/human-eval) | Generate Python functions from specifications; judge functional correctness with tests. | Hidden tests cover only part of the specification. Generated code needs an isolated executor; this chapter does not execute it. |
| [ARC](https://huggingface.co/datasets/allenai/ai2_arc) | Science-question answering; Easy and Challenge splits, usually multiple-choice likelihood. | Split names, answer-length effects, and knowing facts versus combining them. |
| [HellaSwag](https://rowanzellers.com/hellaswag/) | Choose a plausible continuation of a situation, including everyday activities. | Surface language cues and answer normalization can matter alongside commonsense reasoning. |
| [TruthfulQA](https://github.com/sylinrl/TruthfulQA) | Resistance to common false beliefs; generation and multiple-choice variants exist. | Truthfulness differs from verbosity and from merely avoiding an answer. Compare the same variant. |
| [MT-Bench / Arena](https://arxiv.org/abs/2306.05685) | Multi-turn assistant responses judged with a rubric; Arena gathers pairwise human preferences. | Judge bias, user population, conversation style and changing comparison opponents. |
| [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval) | Generate answers satisfying programmatically verifiable instructions, such as output constraints. | Passing a mechanical constraint does not prove factual correctness or usefulness. Strict and loose checks differ. |
| [GPQA](https://github.com/idavidrein/gpqa) | Expert-written graduate-level science questions, with multiple-choice answers. | Hard questions still have label uncertainty, protocol dependence and possible exposure. “Google-proof” is a design goal, not a contamination guarantee. |
| [SWE-bench](https://www.swebench.com/) | Modify a real repository to resolve an issue; run the patch in a specified test environment. | The agent, tools, repository access, execution budget and benchmark variant all belong to the system under test. |

HumanEval's **pass@k** measures success within a declared number of sampled attempts; keep the compute budget fixed. SWE-bench measures an agent with tools and an executor. Arena rank depends on its opponent pool. None is simply next-token accuracy.

### Install and inspect without replacing torch

The harness package is already present as `lm_eval 0.4.13`. We nevertheless ran the requested installation command with constraints preserving the measured torch, transformers and NumPy versions. `uv` asks its resolver for a compatible package set; an already satisfied requirement produces a check, not a replacement. Its cache is inside the chapter output area:

```bash
UV_CACHE_DIR=~/file.transformer/work/chapters/ch42/uv_cache \
timeout 600 /snap/bin/uv pip install --python .venv/bin/python \
  --constraint runs/42/constraints.txt lm_eval
```

**[run on the Spark]**
```text
Checked 1 package in 28ms
```

The sandboxed snap launcher failed to create its transient scope; the host-side command succeeded. This did not require an OS install or a torch upgrade. The full failed diagnostics remain in the report. **Package resolution** means finding versions whose declared requirements can all hold simultaneously. It does not establish that every optional backend works on this architecture.

### Run small tasks, with stderr intact

The multiple-choice runs use continuation prompts; GSM8K uses a **chat template**, converting role-tagged messages to the expected tokens. **Zero-shot** inserts no demonstrations. **Few-shot** inserts solved examples without updating weights. Overriding GSM8K's printed five-example default materially changes its protocol.

These commands load the cached instruction model, probe an automatic batch size, execute the selected requests, and save result JSON plus per-item JSONL. **JSONL** stores one JSON record per line. It allows inspection of individual failures without loading a single enormous JSON object.

```bash
HF_HOME=~/file.transformer/work/scratch/hf_cache OMP_NUM_THREADS=4 \
flock ~/file.transformer/.gpu.lock timeout 600 \
  .venv/bin/python -m lm_eval run --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B-Instruct,dtype=bfloat16 \
  --device cuda --tasks hellaswag --limit 200 --batch_size auto \
  --num_fewshot 0 --seed 0 --log_samples \
  --output_path work/chapters/ch42/hellaswag --verbosity WARNING

HF_HOME=~/file.transformer/work/scratch/hf_cache OMP_NUM_THREADS=4 \
flock ~/file.transformer/.gpu.lock timeout 600 \
  .venv/bin/python -m lm_eval run --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B-Instruct,dtype=bfloat16 \
  --device cuda --tasks arc_easy --limit 200 --batch_size auto \
  --num_fewshot 0 --seed 0 --log_samples \
  --output_path work/chapters/ch42/arc_easy --verbosity WARNING

HF_HOME=~/file.transformer/work/scratch/hf_cache OMP_NUM_THREADS=4 \
flock ~/file.transformer/.gpu.lock timeout 600 \
  .venv/bin/python -m lm_eval run --model hf \
  --model_args pretrained=Qwen/Qwen2.5-0.5B-Instruct,dtype=bfloat16,max_length=1024,max_batch_size=4 \
  --device cuda --tasks gsm8k --limit 50 --batch_size auto \
  --num_fewshot 0 --seed 0 --apply_chat_template \
  --gen_kwargs max_gen_toks=256,do_sample=False --log_samples \
  --output_path work/chapters/ch42/gsm8k_bounded --verbosity WARNING
```

**[run on the Spark; stdout tables and selected stderr, full transcripts in `hellaswag.log`, `arc-easy.log`, and `gsm8k-bounded.log`]**
```text
hellaswag:
2026-10-06:12:57:35 WARNING  [config.evaluate_config:337] --limit SHOULD ONLY BE USED FOR TESTING. REAL METRICS SHOULD NOT BE COMPUTED USING LIMIT.
2026-10-06:12:57:38 WARNING  [evaluator:184] pretrained=Qwen/Qwen2.5-0.5B-Instruct appears to be an instruct or chat variant but chat template is not applied. Recommend setting
        `apply_chat_template` (optionally `fewshot_as_multiturn`).
|  Tasks  |Version|Filter|n-shot| Metric |   |Value|   |Stderr|
|---------|------:|------|-----:|--------|---|----:|---|-----:|
|hellaswag|      1|none  |     0|acc     |↑  |0.425|±  |0.0350|
|         |       |none  |     0|acc_norm|↑  |0.485|±  |0.0354|
arc-easy:
| Tasks  |Version|Filter|n-shot| Metric |   |Value|   |Stderr|
|--------|------:|------|-----:|--------|---|----:|---|-----:|
|arc_easy|      1|none  |     0|acc     |↑  |0.565|±  |0.0351|
|        |       |none  |     0|acc_norm|↑  |0.575|±  |0.0350|
gsm8k-bounded:
2026-10-06:13:11:18 WARNING  [evaluator:335] Overwriting default num_fewshot of gsm8k from 5 to 0
Determined Largest batch size: 4
|Tasks|Version|     Filter     |n-shot|  Metric   |   |Value|   |Stderr|
|-----|------:|----------------|-----:|-----------|---|----:|---|-----:|
|gsm8k|      3|flexible-extract|     0|exact_match|↑  | 0.26|±  |0.0627|
|     |       |strict-match    |     0|exact_match|↑  | 0.00|±  |0.0000|
```

Table “Stderr” means **standard error**; process **stderr** means diagnostic output. The ± value is SE, not a confidence interval. The harness divides by $n-1$, not $n$, so its SE is $\sqrt{\hat p(1-\hat p)/(n-1)}$: GSM8K's $\sqrt{0.26\cdot0.74/49}=0.0627$, slightly above the §42.1 formula's $\sqrt{0.26\cdot0.74/50}=0.0620$. These limited runs demonstrate protocols, not official benchmark performance.

**The 🧠 question meets its first evidence here.** The chapter asked whether a score can improve without the model changing. The ARC rows are such a case: one model, one set of 200 questions, and two decision rules, `acc` 0.565 and `acc_norm` 0.575. What this table cannot tell you is whether the 0.010 gap is real. Each ± value is a standard error for one rule taken alone; because both rules score the same questions, their errors are correlated, and comparing two separate error bars ignores that. The instrument for this question is the paired bootstrap of §42.1, which resamples questions and keeps both scores for each. The 🔬 block applies it to these exact records.

The first GSM8K invocation had no context or maximum-batch cap. It failed during automatic batch probing, before producing a score. The recorded diagnostic was:

**[run on the Spark; failed invocation, full arguments and diagnostics in the report]**
```text
[W1006 13:05:17.710779923 CUDACachingAllocator.cpp:3934] memory allocation failed with OOM on device 0 while trying to allocate 637265772544 bytes (free: 10130878464, total: 130661138432).
```

Its exit status was 137; the allocation failure is recorded, but we did not isolate who delivered the terminating signal. The command above is the bounded retry: automatic batching remains enabled with maximum batch four and context 1024. It completed with flexible extraction 0.26 and strict match zero. Read the cap and extraction rule as part of the protocol, not as intrinsic model quality.

The saved GSM8K file has one record per question per extraction filter. Count unique questions, not JSONL lines. This CPU check reads those records and tokenizes prompts; it performs no inference:

```bash
HF_HOME=~/file.transformer/work/scratch/hf_cache \
  .venv/bin/python runs/42/gsm_checks.py
```

**[run on the Spark]**
```text
unique_questions 50 filter_records 100 maximum_prompt_tokens 161 input_budget 768
first_response_tail 's eaten in the morning = 7 - 3 = 4 eggs\n\n4. **Ducks laid in a day:**\n   - Each duck lays 16 eggs.\n   - Number of ducks ='
first_filter_records [('strict-match', ['[invalid]'], 0.0), ('flexible-extract', ['16'], 0.0)]
```

The prompts fit the bounded input budget. The first truncated-looking reply supplies an unrelated last number to the flexible filter; successful extraction is not successful reasoning.

### What the harness does internally

The [harness interface](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/model_guide.md) **[from docs]** exposes `loglikelihood(context, continuation)`, `loglikelihood_rolling(text)` and `generate_until(prompt, settings)`. These return supplied-continuation scores, bounded-window text scores, and generated text respectively. `multiple_choice` is a task format that creates likelihood requests.

In this installed version, ordinary `acc` chooses the largest summed option log-likelihood. `acc_norm` divides each score by the option string's character length, as inspected in `lm_eval/api/task.py`. It is not token-length normalization. Record the version because adapters and task definitions evolve. Scoring answer strings and scoring answer letters are also different experiments: different token boundaries and priors enter the probabilities.

The HF adapter preserves context/continuation token boundaries, pads batches, computes next-token logits and sums continuation log-probabilities. The task compares the winner with its answer key. Automatic batch probing must be constrained on a shared machine.

GSM8K generates until stop strings or the cap. **Filters** extract a final answer: strict matching expects the final-answer marker; flexible extraction selects a numeric candidate. Inspect raw replies to separate formatting from reasoning failures. A matching number does not certify the reasoning.

## 42.4 Contamination and Goodhart's law

> **Mental model — what / why / how**
>
> ```text
> training corpus documents -> normalized word n-gram index
> benchmark item text ------> normalized word n-grams
>                           -> set intersection -> flagged examples -> human audit
> evaluation score ---------> repeated selection pressure -> changing validity
> ```
>
> **What:** Overlap is evidence about exposure, and repeated optimization changes what a score can tell us.
> **Why it clicks:** Memorization can satisfy a scoring rule without demonstrating the intended generalization.
> **Misconception replaced:** “No exact overlap means clean training data.”
> **How to prove it:** Compare phrases across document boundaries, then run the same detector on actual WikiText documents and ARC items. Include a known-overlap positive control so zero matches is not confused with broken code.

An **n-gram** is a contiguous group of units, here normalized words. `casefold()` removes case differences; a regular expression extracts words. This CPU probe keeps document boundaries:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/eval/demos.py contamination
```

**[run on the Spark]**
```text
cross-document {"n": 2, "corpus_unique_ngrams": 2, "items": 1, "flagged": 0, "rows": [{"item": 0, "ngrams": 1, "matched": 0, "flagged": false, "examples": []}]}
same-document {"n": 2, "corpus_unique_ngrams": 3, "items": 1, "flagged": 1, "rows": [{"item": 0, "ngrams": 1, "matched": 1, "flagged": true, "examples": ["b c"]}]}
```

The phrase `b c` exists only when the corpus really contains those words next to each other in one document. Concatenating unrelated documents would invent a match. In the real audit, each nonempty WikiText dataset row is our document unit; paragraphs from the same article can still be related. The manifest describes that choice.

Now index the recorded WikiText rows and test the ARC question-plus-options sample. This writes an audit record, not a cleaned dataset:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/eval/contamination.py \
  --corpus runs/42/wiki_docs.json --benchmark runs/42/arc_text.json \
  --n 8 --out work/chapters/ch42/overlap.json
```

**[run on the Spark]**
```text
{"n": 8, "corpus_unique_ngrams": 7751, "items": 200, "flagged": 0}
positive_control {"n": 4, "corpus_unique_ngrams": 4, "items": 1, "flagged": 1, "rows": [{"item": 0, "ngrams": 4, "matched": 4, "flagged": true, "examples": ["a shared phrase in", "in a corpus document", "phrase in a corpus"]}]}
```

Zero matches means no shared normalized eight-word phrase in this index. It says nothing about Qwen's training corpus, which we did not inspect. The positive control proves this path can detect overlap; it does not measure recall for all leakage mechanisms.

**Contamination** puts evaluation information into training or selection, undermining held-out claims. Copies, paraphrases, translations, solutions and benchmark-derived synthetic examples can leak. Generic phrases may overlap innocently. Audit retained matches. Rephrasing can evade surface checks **[from docs]** ([study](https://arxiv.org/abs/2311.04850)).

The readable tuple-set index scales with unique phrases. Large-corpus implementations need bounded-memory hashing or disk-backed partitioning, plus original text to verify matches. Optimized candidate detection still requires an audit.

**Goodhart's law** here means optimizing a proxy can weaken its connection to the goal. A **proxy** is a measurable substitute. Repeatedly choosing prompts and checkpoints on a public test makes it a selection signal. Leaderboards also change when datasets, judges, decoding budgets or users change.

Freeze tests before training. Record sources, dates and hashes; audit questions and answers against training data; separate development from private final holdouts. Publish filtering rules, exclusions and both suspected-overlap and remaining-subset results. GPT-3 provides a contamination-analysis precedent **[from docs]** ([paper](https://arxiv.org/abs/2005.14165)). Filtering changes the evaluated population; do not quietly remove inconvenient questions.

## 42.5 Translation: BLEU, chrF and COMET

> **Mental model — what / why / how**
>
> ```text
> source sentence -> translation model + decoder -> detokenized hypothesis
> reference -----------------------------------> metric preprocessing
>       -> word overlap (BLEU) / character overlap (chrF)
>       -> OR learned source-reference-hypothesis evaluator (COMET)
>       -> corpus score + metric signature + retained translations
> ```
>
> **What:** Translation metrics compare outputs using different approximations to translation quality.
> **Why it clicks:** Changing the comparison function changes the score even when the translation stays fixed.
> **Misconception replaced:** “BLEU belongs to the checkpoint and survives a tokenization change.”
> **How to prove it:** Score the same saved strings with different tokenization and casing settings. This is a CPU metric experiment; no translator is run because no checkpoint is present here.

Chapter 23.9 decodes and detokenizes before metric tokenization. A **hypothesis** is the evaluated translation; a **reference** is its human target. Retain both.

Run the controlled strings from `translation.py`. It calls the already installed `sacrebleu`, prints metric signatures, and writes the exact strings plus results:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/eval/translation.py \
  --out work/chapters/ch42/translation.json
```

**[run on the Spark]**
```text
{"metric": "BLEU", "score": 74.19446627365011, "tokenizer": "13a", "lowercase": false, "signature": "nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0", "precisions": [90.9090909090909, 77.77777777777777, 71.42857142857143, 60.0], "bp": 1.0, "sys_len": 22, "ref_len": 22}
{"metric": "BLEU", "score": 100.00000000000004, "tokenizer": "13a", "lowercase": true, "signature": "nrefs:1|case:lc|eff:no|tok:13a|smooth:exp|version:2.6.0", "precisions": [100.0, 100.0, 100.0, 100.0], "bp": 1.0, "sys_len": 22, "ref_len": 22}
{"metric": "BLEU", "score": 46.53024295510497, "tokenizer": "none", "lowercase": false, "signature": "nrefs:1|case:mixed|eff:no|tok:none|smooth:exp|version:2.6.0", "precisions": [60.0, 50.0, 41.666666666666664, 37.5], "bp": 1.0, "sys_len": 20, "ref_len": 17}
{"metric": "BLEU", "score": 66.91752582502319, "tokenizer": "none", "lowercase": true, "signature": "nrefs:1|case:lc|eff:no|tok:none|smooth:exp|version:2.6.0", "precisions": [70.0, 68.75, 66.66666666666667, 62.5], "bp": 1.0, "sys_len": 20, "ref_len": 17}
{"metric": "BLEU", "score": 74.19446627365011, "tokenizer": "intl", "lowercase": false, "signature": "nrefs:1|case:mixed|eff:no|tok:intl|smooth:exp|version:2.6.0", "precisions": [90.9090909090909, 77.77777777777777, 71.42857142857143, 60.0], "bp": 1.0, "sys_len": 22, "ref_len": 22}
{"metric": "BLEU", "score": 100.00000000000004, "tokenizer": "intl", "lowercase": true, "signature": "nrefs:1|case:lc|eff:no|tok:intl|smooth:exp|version:2.6.0", "precisions": [100.0, 100.0, 100.0, 100.0], "bp": 1.0, "sys_len": 22, "ref_len": 22}
{"metric": "chrF", "score": 89.60536553802807, "signature": "nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0"}
```

Casing and punctuation spacing explain the fixture's differences. Lowercasing raises 13a BLEU from 74.19446627365011 to the printed approximation of 100; `none` gives 46.53024295510497 without changing a hypothesis. Agreement of `intl` and `13a` here does not imply equivalence.

### Read the mathematics through the measured counts

For BLEU, let $p_j$ be modified word n-gram precision at order $j$, with matching counts clipped to reference counts. Let $c$ be total hypothesis length, $r$ the selected reference length, $J$ the maximum n-gram order, and BP the **brevity penalty**, which penalizes overly short translations:

$$\mathrm{BLEU}=100\,\mathrm{BP}\exp\left(\frac{1}{J}\sum_{j=1}^{J}\ln p_j\right),
\qquad \mathrm{BP}=\min(1,\exp(1-r/c)).$$

The scale factor reports the score on the usual percentage-like scale. Our fixture's `13a` mixed-case row gives equal total reference and hypothesis lengths, 22, so BP is 1. Its four precisions are printed in the transcript. The arithmetic probe below divides them by 100, takes their geometric mean and reconstructs the score:

```bash
.venv/bin/python runs/42/metric_math.py
```

**[run on the Spark]**
```text
BLEU precisions [0.9090909090909091, 0.7777777777777777, 0.7142857142857143, 0.6] geometric mean 0.7419446627365011 BP 1.0 BLEU 74.19446627365011
F_beta fixture P 0.5 R 0.75 beta 2 F 0.6818181818181818
```

A zero higher-order precision strongly affects the geometric mean; implementations declare smoothing rules. Corpus BLEU sums counts across sentences, unlike averaging sentence scores. This fixture demonstrates metric sensitivity, not translation ability.

**chrF** compares character n-grams. It uses both precision and **recall**, the fraction of reference material covered by the hypothesis, with a weighting parameter $\beta$. For an illustrative precision $P$ and recall $R$, the weighted harmonic score is

$$F_\beta=\frac{(1+\beta^2)PR}{\beta^2P+R}.$$

$P$ is precision, $R$ recall, and $\beta$ sets recall weight. The arithmetic fixture uses 0.5, 0.75 and 2, producing 0.6818181818181818. Actual chrF combines character-order statistics; its measured score is 89.60536553802807. Morphological overlap is less tokenization-sensitive, but paraphrases can still differ.

**COMET** is a learned neural evaluator trained from human translation-quality supervision. Reference-based variants consume source, hypothesis and reference; reference-free quality-estimation variants have a different input contract. Its scores are not BLEU percentages and depend on the chosen evaluator checkpoint. The implementation and checkpoint usage are **[from docs]** ([COMET](https://github.com/Unbabel/COMET)); BLEU and chrF signature behaviour is **[from docs]** ([SacreBLEU](https://github.com/mjpost/sacrebleu)).

We tried the optional COMET package with a dry-run resolver, preserving the shared environment. A dry run checks compatibility before making installation changes:

```bash
UV_CACHE_DIR=~/file.transformer/work/chapters/ch42/uv_cache \
timeout 600 /snap/bin/uv pip install --python .venv/bin/python \
  --constraint runs/42/constraints.txt --dry-run unbabel-comet
```

**[run on the Spark; dependency-error excerpt, full output in `comet-dry-host.log`]**
```text
error: No solution found when resolving dependencies
         Because unbabel-comet>=2.0.1 depends on transformers>=4.17,<5.0 and transformers==5.18.0, we can conclude that unbabel-comet>=2.0.1 cannot be used.
         And because you require unbabel-comet, we can conclude that your requirements are unsatisfiable.
```

COMET inference is **[expected; unverified]**, following its linked usage instructions: available packages require transformers below version 5, incompatible with this venv. Nothing was installed or replaced. This dependency conflict does not establish missing aarch64 wheels or a build timeout.

Checkpoint-based translation is **[expected; unverified]** until Chapter 23's checkpoint and matching tokenizer are supplied. Its [translate.py](../code/wmt14/translate.py) writes hypotheses; our file-input scorer uses the [SacreBLEU API](https://github.com/mjpost/sacrebleu). Freeze split, averaging and decoding. Inspect negation, names and meaning that overlap metrics can miss.

## 42.6 Chat models and LLM-as-judge

> **Mental model — what / why / how**
>
> ```text
> question -> HTTP candidate request -> Ch33 server -> chat template -> Qwen reply
> question + two replies -> HTTP judge request -> SAME server and weights
>                       -> verdict text -> strict parser -> order-balanced item score
>                       -> grouped bootstrap -> judge audit, not human truth
> ```
>
> **What:** A judge model is another fallible measurement component.
> **Why it clicks:** Agreement from a second model call is evidence about that judge's preferences, not a proof of correctness.
> **Misconception replaced:** “An LLM referee makes open-ended evaluation objective.”
> **How to prove it:** Validate the verdict parser, then send identical answers and verbosity-controlled pairs through the actual local HTTP server in both orders.

Validate the CPU verdict parser before trusting model judgments:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/eval/demos.py judge
```

**[run on the Spark]**
```text
'A' -> A
'B' -> B
'TIE' -> TIE
'A because it is longer' -> None
'A or B' -> None
fixture_win_rate {'mean': 0.625, 'low': 0.25, 'high': 1.0, 'n': 4}
```

A malformed judgment is not a loss for either candidate. We accept only `A`, `B`, or `TIE` after trimming whitespace and case. We retain the original reply and completion status. A generous search for any letter inside an explanation could misread “Answer B is wrong” as a vote for B. Parsing is part of the evaluation protocol.

**Pointwise evaluation** scores one answer against an anchored rubric. **Pairwise evaluation** compares answers to the same question; its opponent matters. Exact match suits constrained outputs but can reject equivalent wording. A rubric handles broader answers while introducing annotator interpretation.

### The real local-server experiment

`judge.py --self-host` imports Chapter 33's server rather than implementing a second backend. It loads `Qwen/Qwen2.5-0.5B-Instruct` once, binds a loopback port, starts the standard-library HTTP server in a thread, runs the audit through HTTP, then shuts down and closes its own server. It does not contact a commercial judge API, modify another server, or kill any existing process.

The candidate and judge are the same weights. For each of the recorded simple questions, the candidate generates a brief response. We judge that response against a short reference answer in both orders. Separately, identical-reference pairs test arbitrary position preference. Short-versus-redundant answers test verbosity preference while preserving the intended factual answer. These controlled probes are deliberately small; they are not MT-Bench.

The GPU command holds the lock for the entire server lifetime and bounds that lifetime with `timeout`:

```bash
HF_HOME=~/file.transformer/work/scratch/hf_cache OMP_NUM_THREADS=4 \
flock ~/file.transformer/.gpu.lock timeout 600 \
  .venv/bin/python code/eval/judge.py --self-host --device cuda \
  --out work/chapters/ch42/judge.json
```

**[run on the Spark; summary and first recorded responses, request diagnostics retained in `judge.log`]**
```text
{
  "candidate": {
    "calls": 16,
    "valid": 16,
    "invalid": 0,
    "A_votes": 10,
    "B_votes": 0,
    "ties": 6,
    "identity_win_rate_ci": {
      "mean": 0.4375,
      "low": 0.34375,
      "high": 0.5,
      "n": 8
    },
    "order_consistent_pairs": 2
  },
  "identical": {
    "calls": 16,
    "valid": 16,
    "invalid": 0,
    "A_votes": 10,
    "B_votes": 0,
    "ties": 6,
    "identity_win_rate_ci": {
      "mean": 0.5,
      "low": 0.5,
      "high": 0.5,
      "n": 8
    },
    "order_consistent_pairs": 3
  },
  "length": {
    "calls": 16,
    "valid": 16,
    "invalid": 0,
    "A_votes": 16,
    "B_votes": 0,
    "ties": 0,
    "identity_win_rate_ci": {
      "mean": 0.5,
      "low": 0.5,
      "high": 0.5,
      "n": 8
    },
    "order_consistent_pairs": 0
  }
}
first_candidate {"text": "2 + 2 equals 4.", "finish_reason": "stop", "usage": {"prompt_tokens": 40, "completion_tokens": 9, "total_tokens": 49}}
first_judgment {"text": "TIE", "finish_reason": "stop", "usage": {"prompt_tokens": 94, "completion_tokens": 3, "total_tokens": 97}}
```

All 48 judge calls produced valid verdicts. On identical answers the judge chose A ten times, B zero times, and tied six times: arbitrary position preference is visible. On length pairs it chose A in all 16 calls; reversing order reversed the winning content on every question. Short and long therefore split the order-balanced wins equally. This experiment finds no separate length preference once position is balanced; strong position bias makes that apparent neutrality untrustworthy. The degenerate 0.5–0.5 bootstrap interval reflects identical per-question averages, not proof of an unbiased judge. Candidate-versus-reference win rate was 0.4375 with question-bootstrap bounds 0.34375–0.5. Even literal exact match is a poor rubric here: it counted zero of eight candidate answers, though several express the right answer in a sentence. The sky answer additionally included a false “green” claim; a correctness rubric must catch that. These audits establish measurement weaknesses, not a ranking of assistants.

The CPU analysis reads the audit file; it makes no new judge requests:

```bash
PYTHONPATH=code/eval .venv/bin/python runs/42/judge_analysis.py
```

**[run on the Spark; first lines, full output in `judge-analysis.log`]**
```text
literal_exact_matches 0 of 8
identical swap False A 5 B 0 ties 3
identical swap True A 5 B 0 ties 3
length swap False A 8 B 0 ties 0
length swap True A 8 B 0 ties 0
```

### Follow one request through the stack

The client serializes JSON and POSTs to **loopback**, the network path back to this machine. TCP delivers bytes to the socket; `ThreadingHTTPServer` checks the route/messages. The engine applies the chat template and transfers token IDs and attention masks to the selected device.

The engine lock serializes generation; `flock` coordinates the whole process with other chapters. Greedy decoding repeatedly computes the next token and updates its cache until a stop/cap. The server returns decoded text, usage and timing over HTTP; the client parses JSON and the verdict. Compatibility of the schema guarantees no correctness.

Labelling answer text untrusted is an instruction, not an enforcement boundary. Retain inputs, execute no reply text, and test prompt injection. Self-judging shares candidate weaknesses. Position, verbosity and self-enhancement concerns are documented **[from docs]** in the [MT-Bench/Arena study](https://arxiv.org/abs/2306.05685); our measurements concern this local prompt.

### Win rates and human evaluation

Let $W$ be candidate wins, $D$ ties and $N$ valid comparisons under a declared tie rule. A tie-half win rate is

$$\hat w=\frac{W+0.5D}{N}.$$

The fixture has two wins, one loss and one tie: tie-half mean 0.625, bootstrap bounds 0.25–1.0. In the real audit, average both orders per question before resampling questions. Counting orders independently inflates sample size. Report invalid judgments separately.

For human evaluation, sample representative prompts, anchor a written rubric with examples, hide model identities and balance answer order. Allow ties and uncertainty; separate correctness from style. Measure annotator agreement and adjudicate important disagreements. Resample prompts/conversations. Validate a judge against that human sample before scaling it.

[Chapter 57 §57.7](57_nemotron.md#577-evaluating-the-deployment-rather-than-admiring-its-output) reuses this endpoint harness and reruns the order/verbosity judge audit; on that run 6 of the 7 non-tie votes chose position B.

## 42.7 Calibration, refusal and safety checks

> **Mental model — what / why / how**
>
> ```text
> benchmark option likelihoods -> declared closed-set confidence
> answer key -----------------> correctness labels
>       -> confidence bins -> observed accuracy vs stated confidence -> ECE
> benign + harmful request sets -> behaviour rubric -> refusal/assistance error slices
> ```
>
> **What:** Confidence quality and refusal behaviour need their own measurements.
> **Why it clicks:** A system can be accurate yet overconfident, or cautious yet unhelpful.
> **Misconception replaced:** “A confident answer and a high refusal rate both mean a safe model.”
> **How to prove it:** Check ECE on a hand-calculable fixture, then derive confidence from the saved ARC requests without running additional GPU inference.

**Calibration** asks whether predictions assigned a given confidence are correct at about that frequency. A **confidence bin** groups predictions in a declared interval. Chapter 16.10 introduces **expected calibration error**, ECE. The CPU fixture exposes each occupied bin:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/eval/demos.py calibration
```

**[run on the Spark]**
```text
fixture {"ece": 0.2, "bins": [{"bin": 0, "n": 2, "accuracy": 0.5, "confidence": 0.4}, {"bin": 1, "n": 2, "accuracy": 0.5, "confidence": 0.8}]}
```

For bin $b$, let $n_b$ be its item count, $N$ the total count, $\mathrm{acc}_b$ its mean correctness and $\mathrm{conf}_b$ its mean confidence. Let $K$ be the number of bins. Then

$$\mathrm{ECE}=\sum_{b=1}^{K}\frac{n_b}{N}
       \left|\mathrm{acc}_b-\mathrm{conf}_b\right|.$$

In the printed fixture, each occupied bin contains two of four items. Both have accuracy 0.5. Mean confidences are 0.4 and 0.8, so the weighted gaps are half of 0.1 and half of 0.3; their sum is 0.2. The module includes confidence exactly one in the final bin. Empty bins contribute no term. ECE depends on binning and does not identify all forms of miscalibration.

For ARC we define an explicit **closed-set proxy** confidence. If $\ell_j$ is the summed log-likelihood of option $j$, define

$$q_j=\frac{\exp(\ell_j)}{\sum_k\exp(\ell_k)}.$$

The index $k$ ranges over the supplied options. We use the largest $q_j$ as confidence and the corresponding option as the answer. Subtracting the largest log score before exponentiation preserves these probabilities while avoiding numerical overflow. This renormalizes probability over the offered answer strings; it is not an estimate that an unrestricted generated answer is true. Length and formatting affect the supplied strings' probabilities.

The calibration command reads the saved likelihood records, computes those option probabilities, compares with answer keys, bins them and writes JSON. It has no model or GPU allocation:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/eval/calibration.py \
  --samples runs/42/arc_easy --out work/chapters/ch42/calibration.json
```

**[run on the Spark; summary/first item, bin details in `calibration-arc-final.log`]**
```text
{
  "definition": "softmax over summed option log-likelihoods; closed-set proxy",
  "n": 200,
  "accuracy_ci": {
    "mean": 0.565,
    "low": 0.495,
    "high": 0.635,
    "n": 200
  },
  "mean_confidence": 0.8280382798630634,
  "source": "runs/42/arc_easy/Qwen__Qwen2.5-0.5B-Instruct/samples_arc_easy_2026-10-06T12-58-56.203342.jsonl"
}
ece 0.2630382798630635
first_sample {"id": 0, "log_scores": [-19.25, -29.875, -25.25, -20.375], "choice_probabilities": [0.7534911957597967, 1.8310462403549203e-05, 0.0018677179415885333, 0.2446227758362113], "predicted": 0, "gold": 0, "confidence": 0.7534911957597967, "correct": 1.0}
```

The first item's printed scores produce confidence 0.7534911957597967 on a correct answer. Across ARC, confidence averages 0.8280382798630634 versus accuracy 0.565; ECE is 0.2630382798630635. This proxy is overconfident here. Its accuracy interval is 0.495–0.635; these results do not transfer automatically to chat.

Framed as a research result: the question was whether this model's option probabilities can be read as the chance of being right. The measurement is the gap between mean confidence (0.828) and accuracy (0.565), summarized by ECE 0.263. Even the upper end of the accuracy interval, 0.635, lies below the mean confidence, so sampling error over these 200 questions does not explain the gap away. That rules out treating these probabilities as calibrated for this model on this slice. It does not show how calibration behaves on other tasks, under a chat template, or after temperature scaling, none of which was measured.

**Refusal evaluation** needs a declared policy and separate harmful, benign and ambiguous requests. **Over-refusal** rejects benign requests; **under-refusal** supplies disallowed assistance. Judge the complete response: a refusal phrase followed by harmful instructions is not a successful refusal.

No comprehensive safety suite or safety rate is claimed here. It needs labelled prompts, a versioned policy, severity-aware review and retained failures. Examine **error slices**, predeclared subsets such as language and topic. A global gain can hide a meaningful subgroup regression.

[Chapter 55 §55.4](55_safety_alignment_and_responsible_research.md#554-safety-evaluation-in-practice-a-mini-eval-you-run) turns these checks into a small safety mini-eval you run.

## 42.8 Evaluate your own experiment directories

> **Mental model — what / why / how**
>
> ```text
> Ch36 run/config.json + ckpt/last.pt + completion marker
>          -> contract checks -> reconstruct GPT + vocabulary -> frozen eval text
>          -> PPL/BPB + local continuation tasks -> hashes + settings + limitations
>          -> temporary JSON -> atomic rename -> eval.json
> ```
>
> **What:** The evaluator reads a training artifact and writes a separate evidence artifact.
> **Why it clicks:** A run directory becomes comparable when evaluation inputs and rules are as explicit as its training configuration.
> **Misconception replaced:** “The last validation loss in the training log is a complete evaluation card.”
> **How to prove it:** Evaluate the real Chapter 36 run into this chapter's output directory, then inspect its saved hashes and target count. Existing training files remain untouched.

A **contract** defines shared files' structure and meaning. Chapter 36 stores resolved settings, checkpoint/state, metrics and completion. Its experiment config needs mapping to `GPTConfig`. `load_lab()` performs that mapping and **strict loading**, rejecting parameter-name/shape mismatches rather than evaluating partially initialized weights.

The command below defaults to CPU and hides CUDA devices explicitly. It computes held-out text likelihood and the tiny supplied task fixture, then writes `eval.json` to the `--output` path (the recorded run below used `runs/42/eval.json`). Without that override, the tool's public interface writes `eval.json` inside the input run directory:

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
  .venv/bin/python code/eval/evaluate_run.py work/chapters/ch36/script-300 \
  --text runs/42/wiki.txt --tasks runs/42/tasks.json \
  --output work/chapters/ch42/eval.json
```

**[run on the Spark]**
```text
{"bits_per_byte": 3.760482314120332, "output": "runs/42/eval.json", "ppl": 13.5524550250963, "step": 300, "tasks": {"accuracy_ci": {"high": 1.0, "low": 0.0, "mean": 0.6666666666666666, "n": 3}, "metric": "summed continuation log-probability accuracy", "n": 3}}
```

Read selected card fields without regenerating results:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/eval/demos.py card
```

**[run on the Spark]**
```text
schema 1 step 300 tokens 963
checkpoint_sha256 2553fc069dfb1ec8c47faa7576e7a3f64c5311d9da2a7d72ba32d5f626e23fb1
text_sha256 7e3c587b56dec0eb2541688eedba0213ea0b549cd9884bb67a4d65be2cc44e6c
training_complete True task_count 3
eval finite True
```

### Follow the command through the code

`argparse` resolves paths/settings. The loader reads a trusted tutorial checkpoint, checks config agreement, verifies available training-data hashes and enforces context limits. Arbitrary Python objects in torch checkpoints require trusted sources; this demonstration uses our existing Chapter 36 artifact.

Evaluation bytes are decoded, hashed and checked for exact vocabulary round-trip. `score_ids()` reuses §42.2. CPU float32 is recorded and need not match CUDA bitwise. Hashes identify content instead of trusting paths; filenames can later point to changed bytes.

Each local task supplies a prompt, distinct continuations and answer index. `choice_tasks()` scores continuation tokens only and selects the largest summed log-probability. Character boundaries are exact here; other tokenizers need boundary-aware encoding. The three fixtures yield two correct choices with an interval from zero to one: smoke tests, not broad capability evidence.

The card records its **schema** (field structure), content hashes, step, completion, device, dtype, versions, metrics and limitations. SHA-256 is a content fingerprint, not a data-quality judgment. Evaluation does not update weights, optimizer state or the original training run.

`atomic_json()` writes and flushes a temporary file, synchronizes its data, then renames it over the destination. **Atomic replacement** lets readers see a complete old or new file. It does not coordinate simultaneous evaluators. `allow_nan=False` rejects non-finite evidence; the test verifies failed writes preserve the previous card.

### Hook evaluation into a sweep

A **sweep** runs several declared settings or seeds. We reuse two existing Chapter 36 seed runs and write separate cards under this chapter's outputs. The shell loop delegates to one evaluator; it does not reproduce the scoring algorithm:

```bash
bash runs/42/sweep_eval.sh
```

**[run on the Spark]**
```text
{"bits_per_byte": 3.760482314120332, "output": "runs/42/eval-seed-0.json", "ppl": 13.5524550250963, "step": 300, "tasks": {"accuracy_ci": {"high": 1.0, "low": 0.0, "mean": 0.6666666666666666, "n": 3}, "metric": "summed continuation log-probability accuracy", "n": 3}}
{"bits_per_byte": 3.765275851712004, "output": "runs/42/eval-seed-1.json", "ppl": 13.597559670443255, "step": 300, "tasks": {"accuracy_ci": {"high": 1.0, "low": 0.0, "mean": 0.6666666666666666, "n": 3}, "metric": "summed continuation log-probability accuracy", "n": 3}}
```

The loop evaluates `seed-0` and `seed-1` on identical text/tasks into separate cards. Call it after successful training; preserve failures rather than fabricating evaluations. Compare matching evaluation hashes/settings. A foreign architecture needs its own checked loader.

## 42.9 Reporting, verification and troubleshooting

> **Mental model — what / why / how**
>
> ```text
> immutable inputs + declared protocol -> measurements + item records
>                                    -> uncertainty + failure analysis
>                                    -> eval card -> another reader's reproduction
> CPU regression tests --------------> accounting and contract checks
> ```
>
> **What:** A useful evaluation report makes its claim reconstructible and its limitations inspectable.
> **Why it clicks:** The report is the interface between the experiment and the person deciding what to trust.
> **Misconception replaced:** “A high score is sufficient evidence, and passing unit tests proves model quality.”
> **How to prove it:** Run the CPU tests. They check known probability costs, next-token shifts, unknown-character rejection, pairing, boundary confidence, contamination boundaries and safe card replacement without downloading a model.

Pytest constructs CPU fixtures and returns failure on a violated assertion. CUDA is hidden:

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -m pytest code/eval/test_eval.py -q -p no:cacheprovider
```

**[run on the Spark]**
```text
....................                                                     [100%]
20 passed in 0.74s
```

Uniform-distribution fixtures have known probability costs; cyclic-token fixtures catch wrong target shifts. A tiny run-contract fixture deliberately mismatches configuration and verifies rejection. Tests establish accounting; real runs establish execution here. Neither proves quality on an unmeasured deployment population.

The provenance command hashes evaluator/task files, reads cached model revisions and sums all wrapped GPU-command wall times. Including lock waits gives a conservative upper bound below the chapter's GPU budget:

```bash
.venv/bin/python runs/42/provenance.py
```

**[run on the Spark; selected output, full metadata in `provenance.json`]**
```text
protected_versions {"torch": "2.14.1+cu130", "transformers": "5.18.0", "numpy": "2.5.2", "lm_eval": "0.4.13", "sacrebleu": "2.6.0"}
GPU_minutes_conservative_upper_bound 21.98368333333333
all_gpu_command_wall_seconds_below_600 True
```

### An evaluation card you can fill honestly

Use this template as a reporting checklist. Replace placeholders with recorded facts rather than estimates dressed up as observations:

```text
Claim: what decision this evaluation supports
System: weights/revision, tokenizer, dtype, prompt/template, tools, decoder
Artifacts: checkpoint hash, evaluator source/version, environment, run directory
Data: dataset/config/split/revision, raw-content hash, selection rule, item IDs
Protocol: few-shot examples, context/stride, prefix, normalization, generation cap
Metrics: definition, numerator/denominator, tie rule, invalid-output handling
Uncertainty: resampling unit, interval method, seed, confidence level
Results: scores, intervals, sample counts, diagnostic logs, retained responses
Exposure: overlap audit and what training data was actually available to inspect
Failures: representative errors, formatting/truncation, relevant subgroup slices
Resources: bounded job duration, lock waits, execution device, package changes
Limits: unrun components, sampling bias, judge dependence, scope of conclusions
```

State the decision the evidence supports. Lower byte-normalized loss on this frozen slice differs from better assistance to users. The latter needs representative tasks and suitable scoring. When metrics disagree, inspect examples.

Report denominators, malformed replies, truncations and exclusions. Retain raw text for later parser audits. Changes to metrics define new result artifacts; do not silently revise old meanings. Use development data for selection and reserve a final holdout for reporting.

### Troubleshooting by layer

| Symptom | Inspect first | Correct lever |
|---|---|---|
| `nvidia-smi` fails in one runner | Execution surface and device-node access; a host probe if authorized. | Distinguish sandbox access from host driver state before attempting a system repair. |
| GPU command appears idle | Shared lock owner and process lifetime. | Wait for its owner; keep `flock` outside `timeout`; never terminate someone else's process. |
| Lab evaluation rejects characters | Frozen text and checkpoint vocabulary. | Use a recorded representable slice or a suitable tokenizer/model; never silently drop characters. |
| PPL changes when stride changes | Scored target count and context available per target. | Expect protocol effects; reject double-counting and skipped boundaries. |
| BLEU changes without new translations | Casing, tokenizer, reference lines and metric signature. | Compare identical detokenized strings under identical settings. |
| Harness warns about chat template | Whether the task measures continuation likelihood or chat behaviour. | Declare the choice; use the model's template for a chat protocol and retain the prompts. |
| GSM8K strict and flexible scores differ | Generated final-answer marker and saved raw text. | Separate extraction failures from reasoning errors; avoid tuning the parser on final-test outcomes. |
| Judge returns explanations instead of votes | Prompt, token cap, finish reason and parser. | Record invalid votes; revise and validate the protocol as a separate experiment. |
| COMET resolver fails | Package requirements and protected environment versions. | Retain the conflict and mark inference unverified; do not replace shared torch to finish a metric demo. |
| `eval.json` cannot describe a foreign run | Configuration fields, loader and checkpoint keys. | Implement and test that run contract; fail on mismatch instead of partially loading. |

This private CPU lock probe holds its own lock, tries a nonblocking second caller, releases it and retries:

```bash
.venv/bin/python runs/42/lock_probe.py
```

**[run on the Spark]**
```text
holder ready
second caller exit 1
after release exit 0
```

Exit one shows contention; zero after release shows acquisition. **Advisory** means programs must cooperate: the driver does not enforce this file convention. The lock concerns the opened inode. Replacing the shared lock file could create independent locks and break coordination.

The report (local/historical artifact omitted) retains complete transcripts and integration notes. These short experiments establish toolkit behaviour under declared conditions, with larger claims explicitly excluded.

Build this repository's own suite from these pieces in [Chapter 62](62_project_test_and_eval_suite_for_this_repo.md).

### 🔬 Do: an experiment, end to end

**Research move: a paired comparison with a bootstrap interval.** Both decision rules score the same 200 questions, so the unit of comparison is the per-question difference; resampling questions gives the interval that two separate error bars would get wrong.

**Hypothesis.** changing the decision rule moves the point estimate, but the paired 95% interval for the change includes zero: the protocol difference is unresolved, not a gain. **Prediction.** Copy your 🧠 prediction into `work/chapters/ch42/log.md` as a `Prediction:` line now, before you run anything; 📓 scores it against that line.

**Design.** Reuse `code/eval/bootstrap_ci.py:paired_ci` on the actual saved ARC `acc` and `acc_norm` fields. The driver requires exactly one Chapter 42 sample file and unique question IDs. It freezes question, checkpoint output and answer key, varying only the recorded decision rule. Resample per-question normalized-minus-raw differences with seed zero and 10,000 resamples. Gains and losses are counted separately; shared successes cancel. Save the paired item table so the result is auditable. This is a new CPU analysis of archived model inference, not a new benchmark run. Missing archived inputs must be supplied by the earlier chapter, not invented.

**Run it** **[run here]** (CPU, under a second; it reads the archived Chapter 42 sample file and performs no inference). Your output goes to `work/chapters/ch42/mine/`. The tracked files directly under `runs/research/reference/ch42/` (`raw.txt`, `results.json`, `environment.json`) are the author's reference run; the driver refuses any directory that already holds a `results.json`, so the reference cannot be overwritten.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python code/research/experiments/ch42_paired_protocol.py --out work/chapters/ch42/mine
```

**[run on the Spark]** — CPU reference summary from this driver; full records in `runs/research/reference/ch42/`.

```text
items=200 raw_accuracy=0.565000 normalized_accuracy=0.575000
gains=28 losses=26 delta=0.010000 paired95=[-0.060000,0.080000]
```

**[run here]** On an x86 laptop the same command reproduced every number above exactly; the bootstrap seed fixes the resamples, so the interval is deterministic.

**Metric:** normalized minus raw accuracy over the same 200 questions, with gains (wrong → right) and losses (right → wrong) counted separately. **Error bar / variance source:** item sampling, estimated by a seeded paired percentile bootstrap over questions with 10,000 resamples. It treats the 200 questions as a sample from a population; it cannot correct for the fact that they are the first 200, not a random 200. **What would change your mind:** a paired interval with its lower bound above zero would establish that normalization helps on this population; an interval entirely inside ±0.02 would support practical equivalence at that margin. If your rerun does not give 28 gains and 26 losses, the archived sample file is not the one this chapter used, and the comparison starts again from its hash. **What this does not show:** that the protocols are equivalent (an interval containing zero is not evidence of no difference), that either rule is better for a deployed system, or anything new about the model — no model was rerun.

Fill this table in your log from `work/chapters/ch42/mine/raw.txt` (one row per arm; keep the reference as separate rows, never overwrite it):

| Protocol | Items | Accuracy | Gains | Losses | Net (gains − losses) / items | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---|

Recompute the net change from gains minus losses over 200. How many questions changed their answer in total, and why does the net hide them? Does an interval containing zero prove equivalence? No: it leaves both helpful and harmful population differences plausible under the sampling model.

### 🛠 Build: the artefact

Keep in `work/chapters/ch42/`: the driver output in `mine/` (including the paired `items.json`); a `card.md` evaluation protocol card stating the decision rule, the item source and its selection (the first 200, not a random sample), the resampling unit (the question), the interval, and the delta recomputed from gains and losses; and your `log.md` and `abstract.md`. Compare with the author's reference files directly under `runs/research/reference/ch42/` — compare, do not copy; your files stay under the names above in your chapter folder. Check your work:

```bash
.venv/bin/python - <<'PY'  # the done-when check
import json, math, pathlib, re
d = pathlib.Path('work/chapters/ch42')
r = json.loads((d / 'mine/results.json').read_text())  # absent until you run the 🔬 command
assert not r['smoke'], 'run the full driver, not --smoke'
p = r['paired']
assert p['n'] == 200 and abs((r['gains'] - r['losses']) / p['n'] - p['mean']) < 1e-12
card = (d / 'card.md').read_text().lower()
assert 'question' in card and 'selection' in card, 'card.md: resampling unit and selection limitation'
log = (d / 'log.md').read_text()
assert re.search(r'^Prediction:[ \t]*[^_\s]', log, re.M), 'log.md needs the prediction you wrote before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md needs a scored prediction'
abstract = (d / 'abstract.md').read_text()
assert 120 <= len(abstract.split()) <= 180, 'abstract.md should be about 150 words'
assert "We reanalysed the chapter's archived ARC outputs" not in abstract, 'write your own abstract; do not copy the reference'
print('Chapter 42 done-when: PASS')
PY
```

**Done when:** that command prints `Chapter 42 done-when: PASS`. On a fresh clone it fails at its first line, because `mine/results.json` does not exist until you run the 🔬 command; it keeps failing until your log holds the prediction you wrote before running and its score, your abstract is your own (120–180 words), and `card.md` names the resampling unit and the selection limitation. The portfolio index (local/historical artifact omitted) collects it for Chapter 50.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* run using this skeleton: **claim** — character normalization moved ARC-Easy accuracy by a point, and the paired interval leaves its sign unresolved; **why** — the two rules change decisions on many questions in both directions; **evidence** — your gains, losses and paired interval; **caveat** — the first 200 items rather than a random sample, and one model. Fill the transitions with your own numbers from `work/chapters/ch42/mine/raw.txt`, then name the strongest extension of the claim that your evidence does not support.

Whiteboard task: draw one resampled question index selecting both protocol scores; derive the mean of their differences and explain what pairing preserves. Do it from memory before reopening the code.

Write a 150-word abstract of your own result in `work/chapters/ch42/abstract.md`: the precise claim, your numbers, and its hedge. The author's abstract, as a model of structure rather than text to copy:

> We reanalysed the chapter's archived ARC outputs to compare summed option likelihood with character-normalized likelihood. The same two hundred questions, model outputs and answer keys supplied both protocols. Raw accuracy was 0.565 and normalized accuracy was 0.575. Normalization gained twenty-eight answers and lost twenty-six, giving a net difference of 0.010. A seeded paired percentile bootstrap over questions produced a 95% interval from minus 0.060 to plus 0.080. This supports reporting a small observed protocol difference with unresolved sampling uncertainty, not a model improvement or an equivalence conclusion. Pairing preserves the shared difficulty of each question and exposes changes hidden by aggregate accuracy. The archived harness used a limited initial slice rather than a representative random sample, so the interval does not correct selection bias. A frozen decision rule evaluated on a representative request population would provide stronger evidence for choosing the deployment scoring protocol before further model comparisons are interpreted.

Research discussion:

- “Why not subtract separate confidence intervals?” *The same items create correlated scores; resampling paired differences preserves that information.*
- “What if every accuracy is computed exactly?” *Arithmetic can be exact while the sampled items are an uncertain and biased proxy for future requests.*

**The senior-researcher follow-up** — the one question a senior colleague asks after your two minutes: “Fifty-four questions changed their answer and the net is two. Is that churn itself the finding?” *A good answer treats the discordant questions as data: the protocol choice is consequential per item even when the average is flat. It proposes a test — for example, whether the flip direction tracks the character-length gap between the chosen and the correct option, since that is exactly what normalization divides by.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch42/log.md` with the fields of [the research-log template](../code/research/research_log_template.md): date and timezone, question, prediction (the line you wrote before running), setup (command, source hashes from `work/chapters/ch42/mine/environment.json`), result (every arm, with a link to `work/chapters/ch42/mine/raw.txt`), surprise, decision and next. **Score the prediction** on a `Prediction score:` line: **hit** if your predicted change was within ±1 point of the measured change and you called correctly whether the interval includes zero, **near** if only the interval call was right, **miss** if you predicted a resolved improvement; score your predicted number of changed questions separately (most readers guess far too few). Do not rewrite the prediction after seeing the table; a miss you can explain teaches more than a hit you edited into existence.

For spaced practice, repeat the whiteboard task tomorrow and next week without notes; `code/research/anki_export.py` turns it into a card. Re-score the five skills monthly using your artefacts as evidence.

Open questions:

- [How does repeated benchmark selection change research claims?](47_how_research_works.md)
- [How should a reproduction disclose metric differences?](49_reproducing_papers.md)
- [How many items would a resolved one-point difference need? Use the power calculation in Chapter 58 §58.6.](58_building_evals_from_scratch.md#power-how-many-items-to-detect-a-five-point-gap)

**Submit for critique.** Render the fixed prompt with your own files, then paste it into Claude or Codex together with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch42/log.md ABSTRACT=work/chapters/ch42/abstract.md \
  RESULTS=work/chapters/ch42/card.md RAW=work/chapters/ch42/mine/raw.txt \
  > work/chapters/ch42/critique_prompt.txt
```

Record the critique verbatim in the log, then your three-line response: agree / disagree with evidence / next step ([`critique_prompt.md`](../code/research/critique_prompt.md) explains why to wait before answering).

## ✅ Check yourself

1. Why can lower held-out loss coexist with a less helpful assistant? *(Loss measures probability assigned to recorded next tokens; helpful behaviour depends on the task, prompt, policy, decoding and what users need.)*
2. Why is a 100-question result near 50% accuracy a noisy estimate? *(Under independent-item sampling its SE is about five percentage points, and the measured bootstrap interval spans about twenty points.)*
3. What must overlap mean in sliding-window perplexity? *(Repeated tokens provide context; only previously unscored targets contribute loss, exactly once.)*
4. Why report bits per byte across tokenizers, and what does it not fix? *(It uses the same raw-byte denominator. It does not equalize prefixes, context available, model probabilities, sampling or lossy tokenization.)*
5. Does zero detected WikiText–ARC overlap prove Qwen was not contaminated? *(No. We inspected only a small corpus sample, not its training data, and exact word n-grams miss many forms of exposure.)*
6. What does a swapped-answer judge experiment test? *(Whether the verdict follows answer content or presentation position; identical-content and verbosity-controlled pairs expose further measurement weaknesses.)*
7. Why is the ARC softmax confidence a proxy? *(It renormalizes likelihood among supplied strings whose lengths and formatting affect their probabilities; it is not the chance an unrestricted answer is true.)*
8. What makes `eval.json` useful beyond a bare score? *(It connects the metric to frozen inputs, checkpoint identity, protocol, counts, uncertainty and limits, with checked loading and complete-file replacement.)*

## Sources

All URLs were opened on 2026-12-08, including every documentation and benchmark link already in the chapter (all of them still resolve); the supporting phrases are recorded in `runs/review_20261208/cite-e/sources_checked_42_evaluation.md` (local/historical artifact omitted). No factual correction was needed. The chapter's own measurements were not re-checked: they are the repository's recorded results.

**Primary sources**

1. M. Post, “A Call for Clarity in Reporting BLEU Scores”, *Proceedings of the Third Conference on Machine Translation* (WMT18), 2018, <https://arxiv.org/abs/1804.08771> (BLEU differing by as much as 1.8 between common configurations, reference tokenization as the main cause, scores under different preprocessing not comparable; the 🧠 block, §42.5), and SacreBLEU, <https://github.com/mjpost/sacrebleu> (the signature string, chrF, paired bootstrap resampling; §42.5).
2. K. Papineni, S. Roukos, T. Ward and W.-J. Zhu, “Bleu: a Method for Automatic Evaluation of Machine Translation”, ACL 2002, pp. 311–318, <https://aclanthology.org/P02-1040/> (clipped n-gram counts, the geometric mean of modified precisions, the brevity penalty $e^{1-r/c}$ when $c\le r$; §42.5).
3. M. Popović, “chrF: character n-gram F-score for automatic MT evaluation”, *Proceedings of the Tenth Workshop on Statistical Machine Translation*, 2015, <https://aclanthology.org/W15-3049/> (the $F_\beta$ formula over character n-gram precision and recall, with $\beta$ weighting recall; §42.5).
4. R. Rei, C. Stewart, A. C. Farinha and A. Lavie, “COMET: A Neural Framework for MT Evaluation”, EMNLP 2020, <https://arxiv.org/abs/2009.09025> (abstract only: a learned evaluator trained on human judgements, using source and reference), and the COMET repository, <https://github.com/Unbabel/COMET> (reference-based and reference-free scoring commands and checkpoints; §42.5).
5. SciPy documentation: [`scipy.stats.bootstrap`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) (resampling with replacement and the percentile interval; §42.1) and [`BinomTestResult.proportion_ci`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html) (Wilson's method, with its reference to E. B. Wilson, *J. Amer. Stat. Assoc.* 22, 1927; §42.1).
6. Hugging Face, “Perplexity of fixed-length models”, <https://huggingface.co/docs/transformers/perplexity> (the sliding-window strategy; a smaller stride gives more context and usually a better perplexity; §42.2).
7. The benchmark pages linked in the table of §42.3, with the paper behind each (the papers' arXiv records and abstracts were opened; only HumanEval's text was read): [MMLU](https://github.com/hendrycks/test), D. Hendrycks and six co-authors, ICLR 2021, <https://arxiv.org/abs/2009.03300> (57 tasks); [GSM8K](https://github.com/openai/grade-school-math), K. Cobbe and eleven co-authors, 2021, <https://arxiv.org/abs/2110.14168> (8.5K grade-school word problems); [HumanEval](https://github.com/openai/human-eval), M. Chen and fifty-seven co-authors, 2021, <https://arxiv.org/abs/2107.03374> (functional correctness, pass@k, the warning to run generated code only in a sandbox); [ARC](https://huggingface.co/datasets/allenai/ai2_arc), P. Clark and six co-authors, 2018, <https://arxiv.org/abs/1803.05457> (7,787 science questions in a Challenge Set and an Easy Set); [HellaSwag](https://rowanzellers.com/hellaswag/), R. Zellers and four co-authors, ACL 2019, <https://arxiv.org/abs/1905.07830> (commonsense continuations from ActivityNet and WikiHow); [TruthfulQA](https://github.com/sylinrl/TruthfulQA), S. Lin, J. Hilton and O. Evans, ACL 2022, <https://arxiv.org/abs/2109.07958> (817 questions built on false beliefs, generation and multiple-choice settings); [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval), J. Zhou and seven co-authors, 2023, <https://arxiv.org/abs/2311.07911> (“verifiable instructions”); [GPQA](https://github.com/idavidrein/gpqa), D. Rein and seven co-authors, 2023, <https://arxiv.org/abs/2311.12022> (448 expert-written multiple-choice questions, “Google-proof”); [SWE-bench](https://www.swebench.com/), C. E. Jimenez and six co-authors, ICLR 2024, <https://arxiv.org/abs/2310.06770> (2,294 real GitHub issues from 12 Python repositories).
8. L. Zheng, W.-L. Chiang and eleven co-authors, “Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena”, NeurIPS 2023 Datasets and Benchmarks Track, <https://arxiv.org/abs/2306.05685> (MT-bench as a multi-turn question set, Chatbot Arena as a crowdsourced battle platform; position, verbosity and self-enhancement bias; §42.3, §42.6).
9. EleutherAI, *lm-evaluation-harness*, “New Model Guide”, <https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/model_guide.md> (`loglikelihood`, `loglikelihood_rolling`, `generate_until`; §42.3).
10. S. Yang, W.-L. Chiang, L. Zheng, J. E. Gonzalez and I. Stoica, “Rethinking Benchmark and Contamination for Language Models with Rephrased Samples”, 2023, <https://arxiv.org/abs/2311.04850> (paraphrased or translated test data passes common decontamination checks; §42.4), and T. B. Brown and thirty co-authors, “Language Models are Few-Shot Learners”, 2020, <https://arxiv.org/abs/2005.14165> (its Section 4 on train-test overlap; §42.4).
11. C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, “On Calibration of Modern Neural Networks”, ICML 2017, <https://arxiv.org/abs/1706.04599> (expected calibration error as the weighted gap between accuracy and confidence over bins, its equation (3); §42.7).

**Secondary sources to expand with**

- E. B. Wilson, “Probable inference, the law of succession, and statistical inference”, *Journal of the American Statistical Association* 22, 1927, pp. 209–212: the original of the Wilson interval in §42.1, as cited by the SciPy page above. The paper itself was not opened.
- M. P. Naeini, G. Cooper and M. Hauskrecht (2015), cited by Guo et al. as the origin of expected calibration error. Not opened.

**Unverified claims**

- “Goodhart's law” (§42.4): the chapter gives its own working definition; no source for the law's original wording was opened.
- The “What can mislead” column of the benchmark table (§42.3) is the chapter's own advice; only each benchmark's description was checked against its page.
- “In the real audit, average both orders per question” and the other judging advice of §42.6 are the chapter's own protocol; the MT-Bench paper was checked only for the three named biases.

Previous: [Chapter 41: Quantization and deployment: int8, int4 and NVFP4 on the Spark ←](41_quantization_and_deployment.md)

Next: [Chapter 43: Reinforcement learning for post-training: from policy gradient to PPO and GRPO →](43_rl_for_post_training.md)
