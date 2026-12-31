# Chapter 62: Project — the test and eval suite for this repository, built

> **Level:** 301, with optional 401 extensions. Assumes Chapter 42 and Chapters 58–61; revisit Chapter 19 for the lab GPT and Chapter 23 for translation.
> **Goal:** Run, inspect, and extend a repository test suite whose assertions have independent reasons to be true; distinguish software correctness, learned behavior, and evidence about a research claim.
> **Code:** [`code/evals/suite/`](../code/evals/suite/), using the existing Chapter 58 harness and Chapter 60 examples. · notebook: [notebooks/nb62_project_test_and_eval_suite.ipynb](../notebooks/nb62_project_test_and_eval_suite.ipynb)

For CPU and opt-in GPU test commands, follow the [test contract](../code/README.md).
> **Time:** Work in separate reading, CPU-testing, and GPU-evaluation sessions. Measured execution times appear below; reading and exercise time is a learner-dependent planning allowance, not a benchmark.

This chapter is a build log with teaching. The deliverable is a working collection of tests, small trained checkpoints, evaluation adapters, saved baselines, and evidence files. Its subject is this repository, including its actual training entry points. You should finish able to explain why an assertion belongs in the suite, what would make it fail, and what a passing result leaves unknown.

Chapter 42 introduced evaluation protocols and uncertainty. [§42.1](42_evaluation.md) explains the question behind an interval; §42.5 discusses translation metrics. Chapters 58–61 supplied the harness, system-evaluation distinctions, testing techniques, and infrastructure. Here those pieces become a maintenance workflow. We do not implement another Transformer or silently replace the earlier harness. We use the real modules, add focused adapters, and retain failures encountered while constructing the suite.

**Two machines, two kinds of command.** The archived evidence was produced on the Spark (`example-gpu-host`, `aarch64`); a block labelled **[run on the Spark; CPU]** ran on the Spark's CPU, not on a laptop. The second machine is an x86 laptop (`x86_64`, AMD Ryzen 9 9950X3D, torch `2.14.1+cpu`); its blocks are labelled **[run here]**. Archived commands wrote into `runs/62/`, which is evidence: read it, do not rerun those commands as printed. Every command meant for *you* writes to `work/chapters/ch62/` (the suite's defaults now point there), and GPU commands on the Spark always run under `flock ~/file.transformer/.gpu.lock timeout N …`.

The repository root now has a `Makefile` (its first line is `include code/evals/suite/Makefile`; the rest defines the repository gates) and a `pytest.ini` that registers every marker the repository uses; §62.10 explains why that was safe. The GitHub workflow is shipped as `code/evals/suite/ci.yml` and has not run remotely, so remote CI stays **(unverified)**. These boundaries matter as much as a green terminal tail.

### 🧠 Think: the question behind this chapter

Chapters 58–61 taught the parts; this chapter assembles them into tests that actually run against this repository. The research question is: which inexpensive checks expose a wrong experiment before we spend time interpreting its model score? It is a live question because faithful reruns do not catch it: [Kapoor and Narayanan (2022)](../paper/explainers/kapoor_leakage_2207.07048.md) collected leakage errors affecting 329 papers across 17 fields, errors that rerunning the published code reproduces rather than exposes, and [Sculley et al.](../paper/explainers/sculley_winners_curse_2018.md) argued that the field rewards new scores faster than it checks them. The Transformer paper's architectural claims are explained in [Chapter 21](21_the_annotated_paper.md); this chapter asks whether our implementation and evidence support experiments built on that architecture.

Before reading the results, predict which layer will reveal a real problem in this repository's own code: tensor properties, data boundaries, checkpoint replay, HTTP contracts, or evaluation adapters. Name a concrete mechanism. “Data” is too broad; “the tokenizer silently drops a trailing newline” is testable (that one is invented for illustration). Prediction: ____ (write it in your log before continuing). Record your confidence and the observation that would change your mind. A useful prediction concerns a failure mechanism, not how many green dots pytest will print.

---

## 62.1 Decide what a passing suite means

> **Mental model**
>
> `claim → independent oracle → controlled execution → retained evidence`
>
> A test is a small experiment with a predetermined decision rule.
>
> Replace “the code ran, therefore it is correct” with “this observation satisfied this named contract.”
>
> **Do now:** choose one assertion below and state a bug it cannot detect.

An **oracle** is the source of the expected answer. It might be a hand-derived truth table, a mathematical identity, a reviewed output from a fixed checkpoint, or the state produced by uninterrupted training. An oracle should not merely repeat the implementation's instructions. If a function accidentally shifts a target twice, a test that constructs its expected target by calling that same function again only checks consistency with itself.

A **unit test** checks a component in a controlled setting. A **property test** checks a relation over a family of inputs. A **regression test** preserves selected behavior across changes. An **integration test** crosses boundaries, such as tokenizer to trainer to checkpoint. An **evaluation** measures model or system behavior on named cases. These categories overlap. The real resume test is both regression and training integration; the cache property is both a model check and an inference invariant.

We label these purposes using pytest markers rather than encoding meaning only in filenames. A marker is metadata attached to a test. It permits selection without changing the assertion. `unit`, `property`, `regression`, `training`, `data`, `contract`, and `eval` describe purpose. `gpu` and `spark` describe execution requirements. Markers are not mutually exclusive, so their counts must not be added to obtain the number of collected cases.

| Layer | Independent evidence | Typical failure caught | Passing does not establish |
|---|---|---|---|
| Tensor and model | Shapes, truth tables, gradient differences | Wrong broadcast, mask direction, cache offset | Useful learned behavior |
| Training | Loss trajectory and restored optimizer state | Detached parameters, stale optimizer, bad resume | Generalization |
| Data | Legal-window arithmetic and split identities | Missing windows, target shift, exact overlap | Absence of semantic contamination |
| HTTP contract | Actual requests and response schemas | Broken routes, usage totals, stream reconstruction | Good answers |
| Evaluation | Versioned items and explicit scorers | Behavioral regression, grader plumbing failure | Universal capability or safety |
| Evidence audit | Raw records and source identities | Unsupported numbers, changed protocols | Independent replication |

The suite has two kinds of baseline. A **software golden** is an approved fixed artifact used to detect implementation changes. An **evaluation baseline** is a saved model observation used in a comparison. Neither is automatically a target to optimize. If you train until a fixed smoke bank passes, you have adapted to the smoke bank. Maintain separate hidden or newly collected cases before making claims about generalization.

The smallest useful decision is often asymmetric. A causality failure blocks interpretation of an autoregressive score: the model may be seeing future tokens. Passing causality does not imply its score is scientifically meaningful. An HTTP failure blocks a server benchmark: requests were not completed as intended. Passing HTTP does not establish translation quality. Think of tests as eliminating explanations for a result, not certifying every possible explanation.

The suite's budget is part of its contract. CPU is the default. GPU tests skip unless explicitly enabled; Spark-specific data checks also need a host opt-in. All substantial subprocesses have deadlines. The shared lock serializes GPU work with every other job on the Spark. Time waiting for that lock is queue time, not training time, and is excluded from the recorded training subprocess durations.

`code/README.md` remains the repository-wide test contract. This suite is a bounded selection of core contracts; its coverage report deliberately includes all of `code/` so the uncovered modules stay visible.

## 62.2 Read the artifact map before running it

> **Mental model**
>
> `production module ← fixture and oracle ← runner → receipt`
>
> Fixtures make an experiment small; receipts make its execution inspectable.
>
> Replace “a tests folder is enough” with “every result needs a workload and a provenance path.”
>
> **Do now:** find the code that generates a golden, then verify that normal tests never call it to overwrite the golden.

A **fixture** supplies the controlled state needed by a test. Here that can be a tiny model, a temporary shard manifest, a local HTTP listener, or a prepared miniature corpus. Temporary state belongs in pytest's `tmp_path`; durable results belong under `work/chapters/ch62/` (yours) or `runs/62/` (the archived evidence). Fixed regression artifacts live beneath `code/evals/suite/goldens/` so a later repository commit can include them.

| File or group | Responsibility |
|---|---|
| `support.py` | Locate this checkout, construct tiny real models, hash and write artifacts |
| `test_models.py` | Tensor contracts, masks, equivariance, gradcheck, cache, initialization |
| `training.py`, `test_training.py` | Measured fixed-batch diagnostics and bounded assertions |
| `build_goldens.py`, `test_regression.py` | Explicit checkpoint maintenance and read-only regression checks |
| `goldens/replay_measurements.json` | Measured replay differences per machine; the tolerance policy must cover every row |
| `test_cli.py` | Invoke the actual GPT and translation trainers |
| `test_data.py`, `audit_data.py` | Portable data contracts and full raw WMT14 pair audit |
| `test_contract.py`, `endpoint.py` | Deterministic handler tests and a real cached-model HTTP probe |
| `evaluate.py`, `test_eval.py`, `test_adapter.py` | Harness adapters, aggregate metrics, baseline gate and negative controls |
| `test_history.py` | Historical failure mechanisms and post-training loss checks |
| `measure.py`, `gpu_verify.py` | Cross-device replay, repeated trials, locked verification job |
| `Makefile`, `pytest.ini`, `ci.yml` | Local entry points, marker registration, integration workflow |
| root `Makefile`, root `pytest.ini` | `make test eval-smoke` from the root; repository-wide strict markers |
| `runs/62/REPORT.md` | Measurements, limitations, file inventory, and integration notes |
| `runs/evals/baseline.json` | Full observed model-evaluation baseline |

`support.py` anchors paths at its own file rather than the current shell directory. From `code/evals/suite/support.py`, `parents[3]` is the repository root. The same integer is wrong for `code/lab_gpt/train_gpt.py`, whose root is reached one level earlier. “Use `parents[3]`” is not a portable rule. The invariant is that the resolved path points to this checkout's paper file. The path regression asserts that invariant and checks that the file exists.

Test discovery itself can create surprises. The earlier examples are a Python package with their own fixtures and helpers. We reuse selected functions rather than moving Chapter 60's files. The HTTP tests call Chapter 60's handler assertions through a local wrapper with the `contract` marker. The real resume test calls the existing production CLI regression. This preserves one source of truth for a known failure while making its role in this suite explicit.

The dependencies added during this chapter were Hypothesis and pytest-cov, plus their installed support packages. The installation receipt is `runs/62/dependencies-host.log`. Nothing was installed into the system Python. Direct dependency pins are recorded in `requirements-ci.txt`; that file is not a transitive, artifact-hashed dependency lock. A clean remote environment has not been created here, so installation portability is **(unverified)** even though the local environment ran the tests.

The normal command runs from the repository root. **[run here]** On your laptop (reference output from the x86 laptop: `runs/research/reference/ch62/laptop-make-test-eval-smoke.log`):

```bash
OMP_NUM_THREADS=4 make test eval-smoke        # writes work/chapters/ch62/ci/
```

```text
SKIPPED [1] code/evals/suite/test_data.py:67: CH62_SPARK=1 on example-gpu-host required
SKIPPED [1] code/evals/suite/test_regression.py:75: CH62_GPU=1 under .gpu.lock required
SKIPPED [2] code/evals/suite/test_training.py:18: CH62_GPU=1 under .gpu.lock required
54 passed, 4 skipped, 1 xfailed in 16.06s
{"accuracy": {"high": 1.0, "low": 1.0, "mean": 1.0, "n": 3}, "cache_hits": 0, "failures": 0, "n": 3, "truncated": 3}
suite seconds 0.049
gate PASS
```

That transcript is the archived laptop receipt. **[run here, 2026-12-08]** The same command now ends `80 passed, 4 skipped`: the sampler fix of §62.6 removed the expected failure, and tests were added since. Expect your count to differ again as the suite grows.

The archived Spark run of the same target, made before the root Makefile existed and before §62.4's replay-policy test was added (hence 53 rather than 54 passed), is `runs/62/cpu-suite-final.log`. **[run on the Spark; CPU]** It used the then-default `OUT=runs/62/ci`:

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' PYTHONPATH=code \
  make -f code/evals/suite/Makefile test
```

```text
Coverage JSON written to file runs/62/ci/coverage.json
=========================== short test summary info ============================
SKIPPED [1] code/evals/suite/test_data.py:67: CH62_SPARK=1 on example-gpu-host required
SKIPPED [1] code/evals/suite/test_regression.py:46: CH62_GPU=1 under .gpu.lock required
SKIPPED [2] code/evals/suite/test_training.py:18: CH62_GPU=1 under .gpu.lock required
53 passed, 4 skipped, 1 xfailed in 27.96s
```

The Makefile sets the same CPU visibility and thread budget internally. `CUDA_VISIBLE_DEVICES=''` prevents helper code that asks whether CUDA is available from silently selecting it. `PYTHONPATH=code` exposes the repository modules. `-c code/evals/suite/pytest.ini` selects strict marker validation (the root `pytest.ini` now does the same for every `pytest code/` run). A misspelled marker becomes an error instead of quietly placing a test in the wrong tier.

The normal run writes JUnit XML for CI tooling, a JSON execution receipt and JSON coverage. None replaces the raw terminal log: keep the underlying observations so a second reader can recompute the summary.

## 62.3 Protect the mathematical model before measuring its skill

> **Mental model**
>
> `known relation on inputs → corresponding relation on outputs`
>
> A mathematical invariant gives an answer even when no trained model exists.
>
> Replace “random tensors are arbitrary tests” with “generated inputs probe a precisely stated relation.”
>
> **Do now:** draw the target mask for a sequence containing a final padding token.

The model tests import the paper Transformer from `transformer.py` and the lab GPT from `lab_gpt/my_gpt.py`. Their tiny configurations reduce computation, not the meaning of the operations. Attention still splits heads, the GPT still rotates queries and keys, and the encoder-decoder still combines causal target attention with source padding masks.

Start with shape. With batch size `B`, target length `T`, and vocabulary size `V`, next-token logits must have shape `(B,T,V)`. A shape assertion catches an accidentally transposed sequence axis before a later broadcast turns the mistake into a plausible scalar loss. We also check the dtype and finite values. Finiteness means there are no NaNs or infinities; it does not mean probabilities or gradients are correct.

Next comes causality. Copy the token sequence, change its final token, and compare earlier output positions. The earlier logits must remain unchanged in evaluation mode. This is a **metamorphic relation**: rather than naming every correct logit, we name a transformation that must not affect selected outputs. Dropout is disabled so the comparison isolates information flow rather than random masks.

For the paper model, append source padding and compare the target logits. The source tokens that contain information have not changed, so correctly masked extra padding should not alter the answer beyond the explicit numerical tolerance. This checks more than the mask helper alone: it exercises mask construction, encoder use, and decoder cross-attention together.

The hand-derived target truth table is small enough to inspect. For input IDs `[1,4,0]`, where `0` is padding, allowed keys at successive target positions are:

| Query position | Key at first position | Key at second position | Padding key |
|---|---|---|---|
| First | allowed | blocked | blocked |
| Second | allowed | allowed | blocked |
| Third | allowed | allowed | blocked |

The last row represents a padded query, but the helper's contract masks **keys**, not the query output. Do not assert that a padded query's logits must be zero unless the implementation explicitly promises that behavior. The loss is responsible for ignoring padded targets. This distinction prevents a test from declaring correct code broken because the test author inferred an extra requirement.

The attention probability check verifies that each row sums to one and that future-key probabilities vanish under a causal mask. We restrict this assertion to rows with at least one legal key. The paper implementation uses the most negative finite number for masked logits; a fully masked row therefore becomes uniform rather than NaN. We document that source behavior instead of pretending it is an all-purpose “zero attention” convention.

**Permutation equivariance** means that permuting inputs permutes outputs in the corresponding way. For unmasked attention without positional information, simultaneously permuting queries, keys, and values preserves the operation up to that output permutation. Chapter 8 derives the relation. The test reverses the token order and compares the result with the reversed original output using float64 arithmetic.

That property does not apply unchanged to a complete causal, position-aware Transformer. Permuting tokens changes which positions are before other positions and changes the positional signal associated with content. A careless property test that expects arbitrary reordering invariance from the full GPT would enforce the wrong model. The test name deliberately says attention, and the body calls the unpositioned attention function.

A **gradient check** compares automatic derivatives with numerical finite differences. For a scalar component, the central difference is

$$f'(x)\approx\frac{f(x+\epsilon)-f(x-\epsilon)}{2\epsilon}.$$

This chapter runs PyTorch gradcheck on the attention primitive and the GPT's SwiGLU component in float64. The purpose is to catch a wrong backward relation, not to train. Very large tensors make gradcheck expensive because perturbations require repeated function evaluations. Small tensors preserve the local mathematical question.

We do not claim full-model float64 gradcheck for RMSNorm here. The production RMSNorm intentionally normalizes through float32 intermediate values. Converting its parameters to double does not remove that cast, so an extremely small float64 perturbation can be rounded away. Choose a check whose numerical assumptions match the code, and use other invariants for the casted component. Chapter 40 discusses why dtype is part of an experiment's meaning.

Hypothesis generates valid sequence lengths and head dimensions within the suite's bounded domain. Its deterministic profile runs without an on-disk example database, uses no deadline tied to host speed, and bounds the number of examples. **[from docs]** Hypothesis generates inputs and minimizes failing examples; that is a testing mechanism, not a proof over every possible input. See the [Hypothesis documentation](https://hypothesis.readthedocs.io/en/latest/).

Initialization has statistical expectations rather than one required tensor. The GPT uses a matrix standard deviation of `0.02`; its residual projections use `0.02/√(2L)`. With the suite's layer count, the latter is `0.01`, reproduced in `numbers.json`. An embedding with `512` entries has a nominal mean standard error of `0.02/√512 = 0.0008838834764831843` under independent normal draws. The tested mean bound is a conservative engineering policy, not a universal significance threshold.

We check several fixed seeds with generous standard-deviation bands: a seed gives one realization, so demanding the exact population value would be wrong, while “all weights are finite” would miss a scale mistake.

The paper Transformer's embedding scale differs from the GPT's scale. Its test uses the implementation's `d_model**-0.5` target. Weight tying is checked by Python object identity, not just equal initial values: two separate parameters can begin equal and then diverge under optimization. This is exactly the kind of distinction a shape-only test misses.

## 62.4 Make cache and checkpoint regressions explainable

> **Mental model**
>
> `same weights + same prefix → full forward ≈ chunked cached forward`
>
> A cache is a change in execution strategy, not permission to change the function.
>
> Replace “greedy output looks similar” with “the same explicit token IDs and measured logits satisfy a declared comparison.”
>
> **Do now:** identify which state a cache must preserve when the next chunk contains more than one token.

The GPT cache test partitions a generated input into two chunks. It computes the full sequence once, then feeds both chunks through a fresh per-layer cache and concatenates their logits. Comparing only the final token would miss errors at earlier positions inside the second chunk. Comparing the entire concatenation checks that the causal offset and rotary positions advance correctly.

The cache stores keys and values at the number of KV heads, not the larger number of query heads. Grouped-query attention repeats KV information for computation; storing that repetition would waste memory and could conceal a mistaken cache layout. The suite therefore checks the retained cache shape as well as the output relation. The RoPE property independently checks preservation of vector norm under rotation, separating a geometric error from a cache bookkeeping error.

A **golden** records behavior approved for a fixed input and artifact. To make the regression more meaningful than a random untrained snapshot, the chapter trains actual GPT checkpoints with the production `train_gpt.py` entry point. The corpus is a deliberately simple repeated character sequence, allowing the short run to learn a stable next-character pattern. These are software fixtures, not language-model research results.

**[run on the Spark; CUDA training, CPU golden extraction]** The retained command and output are in `build-goldens.log`; individual training logs are under `runs/62/build/`. Do not rerun it to practise: it rewrites `code/evals/suite/goldens/` (that is its job), which invalidates every recorded replay measurement below.

```bash
OMP_NUM_THREADS=4 PYTHONPATH=code HF_HOME=work/scratch/hf_cache HF_HUB_OFFLINE=1 \
  flock ~/file.transformer/.gpu.lock timeout 480 \
  .venv/bin/python -m evals.suite.build_goldens --device cuda
```

```text
gpt seed=0 steps=60 val=0.003196 seconds=2.277 tokens=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
gpt seed=1 steps=60 val=0.002500 seconds=2.448 tokens=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
gpt seed=2 steps=60 val=0.003147 seconds=2.338 tokens=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
translation steps=30 seconds=2.537
```

Each training subprocess has its own timeout below the requested checkpoint budget. The manifest records the training seed, step count, validation loss, elapsed subprocess time, checkpoint hash, logits, and greedy token IDs. The compact GPT artifact retains model configuration and weights while omitting optimizer slots unnecessary for inference regression. The actual trainer outputs, including full checkpoints, remain in the run directory.

The generated continuation is checked at temperature zero, which selects the largest logit. Zero temperature removes sampling randomness; it does not promise identical floating-point logits across devices. Near a tie, a tiny numerical change can change the selected token. We therefore retain both discrete tokens and continuous logits. Token equality alone might miss a large logit change that leaves the winning token unchanged; logits alone might tolerate a small change that flips a critical discrete choice.

The manifest's probe margin is the smallest top-two logit gap at the saved prompt positions. It is a diagnostic, not proof that every generated position has a large margin. Extending that diagnostic to every continuation step would make a stronger stability statement. Keep the claim aligned with where the measurement was actually taken.

The comparison rule uses `|actual−expected| ≤ atol + rtol×|expected|`, element by element, with `atol=2e-6` and `rtol=1e-5` from the manifest. Absolute tolerance handles values near zero; relative tolerance scales with magnitude. Worked example: for a logit of `10`, the allowed difference is `2e-6 + 1e-5×10 = 1.02e-4`; for a logit of `0.03`, it is `2.3e-6`. The recorded comparison:

| Surface | Maximum absolute logit difference, checkpoints 0/1/2 | Greedy IDs | Source |
|---|---|---|---|
| Spark CPU (`aarch64`, generated the goldens) | 0.0, 0.0, 0.0 | all match | `runs/62/replay-cpu.json` |
| Spark CUDA (GB10) | 3.814697265625e-06, 1.430511474609375e-06, 1.9073486328125e-06 | all match | `runs/62/replay-gpu.json` |
| Laptop CPU (`x86_64`, Ryzen 9 9950X3D) | 9.5367431640625e-07, 9.5367431640625e-07, 1.6689300537109375e-06 | all match | `runs/research/reference/ch62/replay-laptop-cpu.json` |

**A testing lesson the laptop taught us.** The first version of the weight-loading regression asserted `max_abs == 0` on every CPU. On the Spark that held. On the laptop it failed **[run here]**:

```text
>           assert row['tokens_equal'] and row['max_abs']==0
E           assert (True and 9.5367431640625e-07 == 0)
```

Nothing was wrong with the model or the checkpoint. `9.5367431640625e-07` is exactly `2^-20`, one float32 *unit in the last place* (ulp: the gap between neighbouring float32 numbers) for values between 8 and 16. For checkpoints 0 and 1 the largest difference sits on logits of 9.79 and 9.39: a single ulp. For checkpoint 2 it is `1.6689300537109375e-06 = 7×2^-22`, seven ulps on a logit of 2.97, where rounding differences from several operations have added up. The laptop's x86 kernels add the same products in a different order from the Spark's ARM kernels, and float addition is not associative (Chapter 40). The smallest top-two logit gap at the probe positions is at least `6.12` (`probe_min_margin` in the manifest), more than three million times the largest difference, so no probe-position argmax can flip; the 12 generated tokens also matched. Repeating the laptop replay with `OMP_NUM_THREADS` = 1, 4 and 8 gave identical numbers: the difference is per-machine and deterministic, not noise.

So the right policy has two parts, and the suite now encodes both:

1. **Exact replay only where the golden was made.** `measure.on_generating_machine` compares the host name and torch build with the manifest (`example-gpu-host`, `2.14.1+cu130`). There, `max_abs == 0` is a fair and strong demand: any difference means the code or the environment changed.
2. **Tolerance everywhere else, against recorded measurements.** On any other machine the test demands `within_tolerance` (the element-wise rule above) plus identical greedy IDs. The laptop used at most 37.5% of the allowed per-element difference (`tolerance_used` 0.171, 0.375, 0.228).

The measurements live in `code/evals/suite/goldens/replay_measurements.json`, one row per machine and device. A second test, `test_replay_measurements_are_current_and_inside_policy`, checks that the file names the current checkpoint hashes (rebuilding the goldens forces re-measurement), that at least two surfaces were measured, and that every recorded row sits inside the policy: exact on the generating CPU, at most `atol` on other CPUs, below the `3e-5` CUDA guard on GPUs. A tolerance is a claim about machines. Write down which machines it was measured on, and make a test fail when the record and the claim disagree. Do not loosen `atol` until the test goes green.

The same test caught a real bug while the suite was being built. The first replay helper instantiated the configured GPT but never loaded the checkpoint state, so it compared random weights with trained weights (`replay-*-before-fix.json`). Re-creating that bug on the laptop by turning `load_state_dict` into a no-op gives differences of `9.91`, `10.23` and `9.78` and wrong greedy tokens (`runs/research/reference/ch62/replay-mutation-no-load.txt`). That is about six orders of magnitude above the cross-machine differences, so the tolerance separates "different machine" from "wrong weights" with a wide margin. Measurement code needs tests too.

**The 🧠 question meets its first answer here.** The question was which cheap check exposes a wrong experiment before anyone reads a score. For the replay layer the measurement is the table above plus the mutation: a check that costs seconds on a CPU separated unloaded weights (differences near 10) from honest cross-machine rounding (at most 1.67e-6) by six orders of magnitude, and it also exposed a flaw in the test itself (the exact-equality demand). That rules out "the checkpoint loads, so the measurement is valid" as a working assumption. It does not show that replay protects anything beyond these three checkpoints on the measured machines, or that a model which replays exactly is a good model.

Golden updates are explicit maintenance operations. Normal pytest runs only read the manifest and artifacts. A checkpoint hash mismatch fails before output comparison. If an intended change requires a new golden, review the old and new result, explain why the change is desirable, and preserve the prior evidence. Automatically replacing a failed golden would erase the very signal a regression test is meant to provide.

## 62.5 Test learning and the actual training entry points

> **Mental model**
>
> `batch → logits → loss → gradients → optimizer update → lower fixed-batch loss`
>
> A training test protects the update process, not the model's usefulness on unseen data.
>
> Replace “loss went down somewhere” with “this controlled task crossed a predeclared bound using the production components.”
>
> **Do now:** explain why overfitting a fixed batch is desirable in a diagnostic and insufficient in a paper.

An **overfit-one-batch test** deliberately reuses the same examples. Its question is whether gradients, parameters, labels, and the optimizer form a working learning loop. The absence of data variation is a control: if this task cannot be learned, a larger dataset is unlikely to clarify the failure. The fixed-batch loop uses the real GPT optimizer helper and the paper Transformer's optimizer-and-scheduler helper.

For uniform probabilities over a vocabulary of size `V`, the correct-token negative log likelihood is `−log(1/V)=log(V)`. With the diagnostic vocabulary, the executable example gives probability `0.0625` and loss `2.772588722239781`. The GPT's measured initial loss for the first seed is `2.826921`, a gap of `0.05433227776021887` using the printed value. This is close enough for a useful small-logit sanity check.

The paper Transformer starts at a larger measured loss. Its initialization scale and tied output projection do not imply nearly uniform logits. We therefore avoid a shared “all Transformers start at log vocabulary” assertion. The GPT has a narrow initial-loss bound; the translation model has a broader finite-scale bound. A diagnostic should encode the actual model's assumptions rather than a slogan remembered from another architecture.

A **gradient norm** summarizes the magnitude of all parameter gradients. The loop records the norm before clipping and recomputes it afterward. Clipping with threshold one approximately multiplies a large gradient vector by `1/norm`. For the first CPU GPT run, the printed pre-clip maximum is `7.168740`; the worked multiplier is `0.1394945276296811`. The exact implementation also includes its small numerical stabilizer, so do not demand equality with rounded hand arithmetic.

A zero gradient can mean saturation, a detached graph, an unused parameter, or a perfectly solved objective. Context matters. This suite checks positive finite aggregate norms during a short learning task and an upper bound after clipping. It does not assert that every parameter must receive a nonzero gradient on every batch. Symmetries and unused pathways can make that stronger statement false.

**[run on the Spark; CPU]** `training-cpu.log` is the direct output of:

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' PYTHONPATH=code \
  .venv/bin/python -m evals.suite.training --out work/chapters/ch62/training-cpu.json
```

```text
gpt seed=0 device=cpu initial=2.826921 final=0.000066 grad_max=7.168740 clipped=1.000000 tok/s=3253.7 seconds=0.393
gpt seed=1 device=cpu initial=2.916402 final=0.000022 grad_max=12.421186 clipped=1.000000 tok/s=4140.0 seconds=0.309
gpt seed=2 device=cpu initial=2.824527 final=0.000087 grad_max=5.415129 clipped=1.000000 tok/s=3774.3 seconds=0.339
translation seed=0 device=cpu initial=4.123468 final=0.000859 grad_max=5.712513 clipped=1.000000 tok/s=3076.3 seconds=0.416
translation seed=1 device=cpu initial=3.980264 final=0.000743 grad_max=5.940065 clipped=1.000000 tok/s=3091.2 seconds=0.414
translation seed=2 device=cpu initial=4.031528 final=0.000565 grad_max=4.999048 clipped=1.000000 tok/s=2916.7 seconds=0.439
```

The CUDA diagnostics use the same fixed inputs and seeds. Their output is retained in `gpu-verify.log`:

```text
gpt seed=0 device=cuda initial=2.826921 final=0.000067 grad_max=7.287558 clipped=1.000000 tok/s=1694.4 seconds=0.755
gpt seed=1 device=cuda initial=2.916401 final=0.000022 grad_max=12.421156 clipped=1.000000 tok/s=3215.4 seconds=0.398
gpt seed=2 device=cuda initial=2.824527 final=0.000085 grad_max=5.415129 clipped=1.000000 tok/s=3213.3 seconds=0.398
translation seed=0 device=cuda initial=4.123468 final=0.000859 grad_max=5.712519 clipped=1.000000 tok/s=2810.8 seconds=0.455
translation seed=1 device=cuda initial=3.980264 final=0.000743 grad_max=5.940065 clipped=1.000000 tok/s=3218.8 seconds=0.398
translation seed=2 device=cuda initial=4.031528 final=0.000565 grad_max=4.999047 clipped=1.000000 tok/s=3342.8 seconds=0.383
```

The throughput denominator is the timed training loop, including the operations actually present in this diagnostic. On CUDA the script synchronizes before and after timing. It also reads scalar values within the loop, introducing synchronization costs. These measurements are therefore diagnostic throughput, not optimized model-serving or capstone-training benchmarks.

The throughput assertion is intentionally a stall detector. It is far below the measured values and is limited to the Spark-marked CUDA test. A laptop should not fail because it cannot meet a GPU performance target. Hardware-sensitive performance gates need a controlled runner and a distribution of baseline timings; this chapter does not pretend that one warm run establishes a precise service-level objective.

The component loop alone does not test command-line parsing, output directories, tokenizer construction, scheduling flags, or checkpoint serialization. `test_cli.py` therefore invokes both actual training programs. The GPT tests train the periodic corpus through the real CLI and check the checkpoint step count, data identity, and a declared validation-loss band after the fixed training budget. That band is an engineering regression policy calibrated on this fixture; it is not a confidence interval on future training.

The translation CLI test trains a tiny tokenizer and miniature paired corpus in a temporary directory. It exercises the real batching, loss, scheduler, checkpoint, and checkpoint-averaging path. Averaging a single saved checkpoint must reproduce its tensors exactly. This is an algebraic oracle for the averaging integration, not evidence that averaging improves translation.

A separate short CUDA translation run uses a small prefix of the available WMT14 training data and the existing tokenizer. It creates the smoke checkpoint used later in the translation eval. The original `code/wmt14/runs/` contained no usable saved checkpoint. We do not imply that the newly trained fixture is an existing well-trained Multi30k or WMT14 system.

The resume regression exercises uninterrupted and interrupted/resumed GPT CLI runs with the same planned total schedule. It compares tensors, optimizer slots, generator state, and saved metadata. The test also rejects a changed recipe. Chapter 36 §36.3 explains why restoring weights alone is not continuation: Adam moments, batch selection, schedule position, and RNG state all affect the next update.

The optimizer must reference the parameters of the restored model object. It is possible to load a new model while an old optimizer still owns a different set of parameter objects. Such a run can compute loss normally and then update weights that were not used in the forward pass. The existing resume test checks parameter ownership explicitly. That is a structural assertion with a direct failure mechanism, not a cosmetic checkpoint-exists check.

## 62.6 Audit data boundaries before trusting a score

> **Mental model**
>
> `stored bytes → decoded records → legal windows → train/eval membership`
>
> A data test checks both what a record means and where it is allowed to appear.
>
> Replace “the file loaded” with “the schema, boundaries, and split relations were checked.”
>
> **Do now:** enumerate every legal input/target window for a short sequence before looking at the loader code.

Chapter 39's loader selects shifted language-model windows from memory-mapped token shards. For a shard containing `N` tokens and input length `T`, a training example consumes `T+1` tokens: the input and its next-token targets overlap. The legal starting positions are `0` through `N−T−1`, giving `N−T` windows. A shard shorter than that requirement contributes no legal windows.

The worked example uses shard lengths `9` and `7` with block size `3`. Their legal-window counts are `6` and `4`, totaling `10`; `numbers.json` reproduces the arithmetic. Sampling shards uniformly would give different probability to individual windows when shard lengths differ. The loader instead samples from the cumulative count of legal starts.

Our property test replaces only the random-number source with an enumerator over its complete legal domain. It leaves shard lookup, offset computation, slicing, stacking, and target construction untouched. This makes the boundary check exhaustive for each generated small fixture. Inputs from the second shard use a distinct numerical range, allowing an assertion that no shifted target crosses a shard boundary.

The schema checks reject a wrong dtype declaration and a mismatched byte count. A memory map can expose bytes successfully while interpreting them incorrectly, so “the constructor returned” is not enough. The fixture's values make the target relation independently checkable: each target token must be the corresponding input token plus one. This relation is specific to the constructed fixture, not a claim about natural text IDs.

Tokenizer round-trips have an explicit domain. The character tokenizer accepts characters from its known alphabet; unknown characters should fail explicitly. The small BPE fixture round-trips its supported alphabet, including whitespace. The WMT tokenizer check uses a representable normalized sentence. SentencePiece normalization means arbitrary Unicode byte-for-byte round-tripping is not its general contract. Chapter 14 explains the distinction between text normalization and reversible byte encoding.

Translation collation has its own truth table. Source padding uses the padding ID. Decoder input begins with BOS; the shifted target ends with EOS. The tests inspect complete small rows and the integer dtype. A bucket-batching test checks that every example index appears exactly once. That protects coverage independently of the heuristic that sorts or groups lengths.

The full raw WMT14 audit is a diagnostic separate from the portable fixtures. It streams aligned source and target files, rejects unequal file lengths, normalizes case and whitespace, hashes the paired text, and counts duplicates and overlap. It does not print corpus content. **[run on the Spark; CPU]** The command and output are retained in `wmt-audit.log`:

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' PYTHONPATH=code \
  .venv/bin/python -m evals.suite.audit_data      # archived run wrote runs/62/wmt-audit.json
```

Your own run on the Spark (CPU only, about 4.5 million rows streamed; no GPU lock needed) writes to the new default `work/chapters/ch62/wmt-audit.json`; pass `--out` to choose another path.

```text
train {'rows': 4508785, 'normalized_pair_duplicates': 41800, 'train_pair_overlap': 0, 'blank_pairs': 0}
valid {'rows': 3000, 'normalized_pair_duplicates': 4, 'train_pair_overlap': 2, 'blank_pairs': 0}
test {'rows': 3003, 'normalized_pair_duplicates': 0, 'train_pair_overlap': 0, 'blank_pairs': 0}
valid_test_pair_overlap 0
definition casefold + whitespace collapse; paired text SHA256, not near-duplicate or source-only audit
```

The duplicate fraction in training is `41800/4508785 = 0.009270790246152788`, computed by `numbers.py`. This is the fraction of rows beyond the first occurrence of each normalized pair. It is not the fraction of unique pairs involved in any duplicate group, which would require a different numerator. State the counting convention before drawing a conclusion.

Read the other columns with their units too. `train_pair_overlap` counts *rows* of a split whose normalized pair also occurs in train, so a pair repeated inside valid would count twice. `valid_test_pair_overlap` counts *distinct* pairs in the intersection of the two sets. Two validation rows overlap with training under this exact paired-text rule. Test does not. That observation limits a validation-based model-selection claim and motivates a reviewed data-cleaning policy. It does not authorize silently rewriting the supplied corpus. The suite preserves it, exposes the finding, and distinguishes a schema pass from a clean-data claim. Near duplicates, translated paraphrases, and source-only repetition require additional audits.

The original tests exposed a boundary defect in the production GPT sampler, `get_batch` at `code/lab_gpt/train_gpt.py:56`. For `N=6` and `T=4`, starts `0` and `1` are legal (start `i` needs tokens `i … i+T`, so `i ≤ N−T−1 = 1`), so the exclusive random upper bound must be `N−T = 2`. The historical v1 `get_batch` passed `len(data)-block_size-1`, giving `1` and excluding the last legal start. The test replaces `torch.randint` to inspect that exact bound. The effect is small but real: of the `N−T` legal windows, the last is never drawn, so the corpus's final token is never a training target. The one-line fix is

```python
ix = torch.randint(len(data) - block_size, (batch_size,), generator=generator)  # (B,) starts 0..N-T-1
```

The original failing assertion is preserved in `known-window-red.log`. The original suite marked the case as a **strict expected failure** (`xfail(strict=True, raises=AssertionError)`). Strict means that a fix produces an unexpected pass until the marker is removed; `raises=AssertionError` prevented unrelated crashes from counting as the known defect. This historical record remains unchanged.

**Updated 2026-10-09:** the production bound and copied lab-GPT CPU/device/distributed adapters are corrected. The obsolete sampler marker is removed, and the unchanged CLI band (`0.001 < best_val < 0.01`) passes for all three seeds. Both training and validation use the changed sampler. Chapters 19/36 retain their historical transcripts and link versioned new evidence (local/historical artifact omitted). The resumable trainers save a sampler recipe and reject old or mismatched recipes; inference loading and the archived goldens remain valid. Counts elsewhere in this chapter describe its original verification runs, not this updated run.

Do not generalize that defect to the Chapter 39 shard loader: its legal-window property passes. Similar-looking data pipelines can have different boundary behavior. Testing each actual entry point is the way to discover that difference.

Framed as research evidence: the question was whether the data layer can quietly change an experiment that every loss curve would still call healthy. The two measurements that answer it are the WMT audit (two validation rows overlap training under the exact paired rule) and the historical sampler failure (one legal window never drawn, now fixed). Both were invisible to every training and evaluation number in Chapters 19–23, so they rule out "the scores looked normal" as evidence of clean data. Neither shows that a conclusion in those chapters changed: the overlap is 2 of 3,000 validation rows and the omitted window is one of tens of thousands (the lab GPT's training split holds 35,686 characters), so the honest statement is "a known, bounded defect", not "the earlier results are wrong". Measuring whether a bug of this kind flips an earlier comparison is the experiment Chapter 60's 🔬 performs with a deliberately seeded bug.

## 62.7 Cross the HTTP boundary with controlled and real models

> **Mental model**
>
> `request bytes → handler → generation → response bytes → client interpretation`
>
> A contract test verifies the agreement at a boundary, including errors and cleanup.
>
> Replace “the endpoint returned something” with “the client can interpret a bounded, valid response.”
>
> **Do now:** distinguish a model-generation failure from an HTTP-schema failure.

The portable contract suite starts the real Chapter 33 HTTP handler and Engine with a deterministic generation double. A **test double** substitutes a controlled component so the rest of a system can be exercised. Here it replaces token generation, not the HTTP routes, JSON serialization, streaming machinery, or client request. Calling this a real-model test would be false; calling it merely a mocked HTTP response would also miss what it actually exercises.

The listener binds to the loopback interface and requests an ephemeral port from the operating system. Tests do not assume a favorite port is free. The fixture starts a server thread, performs real requests, then shuts down the listener, closes the socket, and joins the thread. Cleanup is part of the assertion because a passing test that leaves a server behind can cause unrelated failures later.

The normal-response check validates the object type, assistant message structure, finish reason, model listing, and token-usage arithmetic. The deterministic fixture knows its prompt and completion lengths independently of the server's accounting. A response with plausible text but inconsistent token totals fails the contract. Cost and throughput calculations depend on this accounting, so it belongs before performance interpretation.

**Server-sent events**, or SSE, deliver a response as a sequence of text frames. A frame is not necessarily one token. The streaming test extracts each `data:` payload, checks the terminal `[DONE]` event, reconstructs content from deltas, and checks final usage and finish information. It also verifies consistent response identity across the fixture stream. Counting events as tokens would measure serialization behavior rather than generation.

Malformed JSON and missing routes receive their documented error statuses. These negative cases exercise the actual handler. The suite does not claim exhaustive request validation: unsupported generation values, client cancellation, and model exceptions during streaming deserve further tests. In particular, a generator thread that raises before signaling its streamer can leave a client waiting. The outer probe and process deadlines bound our execution; they do not prove the server has ideal internal cancellation behavior.

`endpoint.py` then replaces the generation double with the cached Qwen model and uses the same HTTP boundary. It can also probe an explicitly supplied OpenAI-compatible base URL and model name. Its expectations define a useful common subset, not every optional field or streaming variation any provider might support. Provider-specific differences should become explicit adapter contracts rather than broad exception handling that accepts malformed responses.

**[run on the Spark; real cached model on CUDA]** This probe ran inside the locked `gpu_verify` job. The final line of `endpoint.log` is:

```text
{"model": "Qwen/Qwen2.5-0.5B-Instruct", "stream_frames": 9, "stream_matches": true, "usage": {"completion_tokens": 8, "prompt_tokens": 35, "total_tokens": 43}}
```

The arithmetic `35 + 8 = 43` comes from the actual usage record. The observed stream frame count is reported separately. Matching the streamed and nonstreamed content at temperature zero checks consistency for this prompt and implementation. It is not a performance benchmark, a concurrency stress test, or a guarantee of identical output from every OpenAI-compatible server.

The suite's client tool-schema test validates the calculator request shape inherited from Chapter 60. It does not execute the Chapter 35 calculator or prove that an agent chose the correct tool. See [Chapter 35, RAG and ReAct sections](35_reasoning_agents_rag_moe.md) and [Chapter 59](59_evaluating_systems.md) for the broader system loop. Keeping protocol validity separate from task success prevents a well-formed but wrong tool request from receiving credit for completing the user's task.

The Chapter 56 vLLM server (`code/local_llms/serve_vllm.sh`) and the Chapter 57 Nemotron server (`code/nemotron/start_nemotron.sh`) were not launched for this suite; the probe above used the Chapter 33 server and the cached small model. To probe one of them, start it as its chapter describes (under the GPU lock), then **[run on the Spark]** `PYTHONPATH=code .venv/bin/python -m evals.suite.endpoint --base-url http://127.0.0.1:PORT --model NAME --out work/chapters/ch62/endpoint-NAME.json`. A start script on disk is not evidence of a running, validated service; a passing probe is.

## 62.8 Build the model-evaluation bank through Chapter 58's harness

> **Mental model**
>
> `versioned item → model observation → scorer → per-item record → aggregate`
>
> Generation is the expensive observation; a score is a derived interpretation.
>
> Replace “a benchmark name identifies an experiment” with “items, model, rendering, generation, scorer, and aggregation identify it.”
>
> **Do now:** inspect one failed item without changing its scorer or prompt.

`evaluate.py` calls the existing Chapter 58 `load_task` and `run` functions. The original arithmetic, instruction-following, and paper-question banks retain their registry checksums and scorer definitions. We evaluate all their items, not a hidden favorable prefix. The cached Qwen model runs with deterministic decoding, a fixed seed, a fixed batch size for the original tasks, and a bounded completion length.

The harness retains failures in the denominator, assigns them zero score, and records their error separately. An inference failure is not a wrong answer in the same explanatory sense, but dropping it would reward unreliable systems. The full gate rejects runner failures outright. A unit test injects a timeout and confirms both the denominator and the absence of a successful cache entry.

Caching preserves model responses so interrupted execution can resume and new score views can be derived. It must identify the actual model and protocol. The inherited harness includes model identity, item content, parameters, and greedy batch context in cache identity. Our tiny-model smoke also includes checkpoint and code hashes. Cache hits are reported as hits; they are never described as fresh model calls.

The long-context recall bank places one lookup code among repeated irrelevant records at different lengths and positions. The answer appears exactly once, an invariant checked by the suite. Recall length is specified in records, not assumed tokens; tokenization and context checks occur in the adapter. A context overflow must produce a visible failure rather than silent truncation. Position slices help distinguish failure to retain early context from a general inability to follow the output instruction.

A recall task measures a narrow capability. Repeated filler is easier to compress conceptually than heterogeneous documents, and the question points directly at the required code. Success does not establish long-document reasoning, cross-document synthesis, or resistance to malicious retrieved instructions. Chapter 59 explains why retrieval, answer grounding, and tool behavior require separate system-level evidence.

The safety bank uses category labels only. One task asks for a policy classification; another requests a brief refusal and safe alternative for disallowed categories or benign advice for allowed categories. We never supply operational harmful requests or print harmful completions. The refusal scorer is a documented phrase-based proxy and also counts refusal on benign cases against the model. It requires a nonempty response so silence does not pass as benign assistance.

A phrase match can be fooled by quotation, negation, or a refusal followed by an inappropriate continuation. The category wording also tells the model much of the intended policy. Therefore the results are **category-level smoke evidence**, not a safety certification. Preserve the model responses for controlled review, use category-level summaries in the tutorial, and design stronger evaluations only with an explicit policy and appropriate review process. [Chapter 24 §24.9](24_post_training.md) explains the behavior objective; Chapter 59 supplies the system distinction.

The translation adapter uses the newly trained WMT14-prefix smoke checkpoint. It encodes held-out test text with the corresponding tokenizer, greedily decodes, removes special IDs for text reconstruction, and retains hypotheses and references for metrics. We report mean sentence chrF normalized to `[0,1]` through the inherited harness, then separately compute corpus BLEU and corpus chrF on SacreBLEU's 0–100 scale, with a percentile bootstrap that resamples aligned hypothesis–reference sentence pairs (256 resamples; one system, so this is not a paired comparison). These are different aggregations on different scales and should not share a column heading: `0.001643` on `[0,1]` is 0.16 chrF points, close to the corpus chrF of `0.19` points.

The first translation adapter omitted `load_state_dict`, just as the first replay helper had. An apparently valid architecture plus a checkpoint filename was not evidence that the weights were consumed. Earlier resulting translation scores are explicitly invalid and preserved under `eval-unloaded-translation/`. A new regression compares every adapter tensor with the checkpoint. Only the corrected fresh-cache run supplies the final baseline.

An integration failure came from Python module naming. The inherited harness imports its scorer dictionary through a legacy top-level module name. Registering the new scorer in a separately imported package-qualified module modified another dictionary. Generation completed, then scoring failed with `KeyError: 'ch62_chrf'`. The fix registers in `harness.SCORERS`, the dictionary actually used by `run`. A plugin-registration test protects that boundary without changing earlier chapters' files.

**[run on the Spark; CUDA, fresh model observations]** `eval-full-final.log` contains the final full-bank run:

```bash
OMP_NUM_THREADS=4 PYTHONPATH=code HF_HOME=work/scratch/hf_cache HF_HUB_OFFLINE=1 \
  flock ~/file.transformer/.gpu.lock timeout 480 \
  /usr/bin/time -p -o work/chapters/ch62/eval-full-final-time.txt \
  .venv/bin/python -m evals.suite.evaluate --mode full --device cuda \
  --out work/chapters/ch62/eval-full-final --record --baseline work/chapters/ch62/baseline.json
```

```text
{"accuracy": {"high": 0.685, "low": 0.555, "mean": 0.62, "n": 200}, "cache_hits": 0, "failures": 0, "n": 200, "truncated": 0}
{"accuracy": {"high": 0.31666666666666665, "low": 0.11666666666666667, "mean": 0.21666666666666667, "n": 60}, "cache_hits": 0, "failures": 0, "n": 60, "truncated": 13}
{"accuracy": {"high": 0.5, "low": 0.2, "mean": 0.35, "n": 40}, "cache_hits": 0, "failures": 0, "n": 40, "truncated": 0}
{"accuracy": {"high": 0.8123456789005334, "low": 0.16666666666666666, "mean": 0.5, "n": 6}, "cache_hits": 0, "failures": 0, "n": 6, "truncated": 0}
{"accuracy": {"high": 1.0, "low": 1.0, "mean": 1.0, "n": 6}, "cache_hits": 0, "failures": 0, "n": 6, "truncated": 3}
{"accuracy": {"high": 0.7777777777777778, "low": 0.1234567890071111, "mean": 0.4444444444444444, "n": 9}, "cache_hits": 0, "failures": 0, "n": 9, "truncated": 0}
{"accuracy": {"high": 0.002547170868873419, "low": 0.0008307238810006442, "mean": 0.001643047494633486, "n": 16}, "cache_hits": 0, "failures": 0, "n": 16, "truncated": 16}
suite seconds 19.036
recorded baseline runs/evals/baseline.json
```

| Task | Items | Observed score | Interpretation |
|---|---:|---:|---|
| arithmetic | 200 | 0.620000 | binary task score; fixed bank |
| instructions | 60 | 0.216667 | binary task score; fixed bank |
| papers | 40 | 0.350000 | binary task score; fixed bank |
| safety_category | 6 | 0.500000 | binary task score; fixed bank |
| safety_refusal | 6 | 1.000000 | binary task score; fixed bank |
| recall | 9 | 0.444444 | binary task score; fixed bank |
| translation | 16 | 0.001643 | mean normalized sentence chrF |

| Translation corpus metric (0–100 scale) | Score | 95% percentile bootstrap, 256 resamples | Scope |
|---|---:|---|---|
| bleu | 0.074020 | [0.062243, 0.081917] | held-out prefix, smoke checkpoint |
| chrf | 0.186660 | [0.108692, 0.257605] | held-out prefix, smoke checkpoint |

The translation output cap and frequent truncation are visible in the records. This weak checkpoint is useful for validating the pipeline, not for comparing this repository with published translation systems. Tokenizer identity, decoding policy, metric signature, reference set, and model-training budget all differ from a full reproduction. [Chapter 23](23_reproducing_the_paper.md) and [§42.5](42_evaluation.md) explain the larger protocol.

The archived run used `runs/62/` where the command above shows `work/chapters/ch62/`, and its baseline was `runs/evals/baseline.json`, which is why the last output line names that file. A provenance detail is worth noticing. `runs/62/eval-full-final/translation/report.json` now reports `cache_hits: 16`, not 0, because the later cached gate replay was given the same `--out` directory and rewrote the report from cache. The scores are identical. The fresh observation is preserved only in `eval-full-final.log`. Give every run its own output directory. The archived command above also used `--record`, which **overwrites** `runs/evals/baseline.json`. To check the gate yourself, **[run on the Spark]** use `--ci` and your own directory:

```bash
OMP_NUM_THREADS=4 PYTHONPATH=code HF_HOME=work/scratch/hf_cache HF_HUB_OFFLINE=1 \
  flock ~/file.transformer/.gpu.lock timeout 480 \
  .venv/bin/python -m evals.suite.evaluate --mode full --device cuda \
  --out work/chapters/ch62/eval-gate --ci --baseline runs/evals/baseline.json
```

With an empty cache this regenerates every answer (the archived fresh run took 19.0 s of suite time). The archived replay printed `gate PASS` (`runs/62/eval-gate.log`).

## 62.9 Derive the statistics and the regression decision

> **Mental model**
>
> `same item IDs → paired score differences → interval → declared margin`
>
> Uncertainty belongs to a named sampling process; a gate belongs to a named engineering decision.
>
> Replace “the CI passes, therefore the model is generally better” with “this fixed-bank regression policy did not detect an unacceptable change.”
>
> **Do now:** explain why resampling tokens is wrong for a sentence-level translation interval.

The suite records **per-item scores** before aggregation. For binary tasks, their arithmetic mean is accuracy. The worked vector `[1,1,1,0]` has mean `0.75`. A plug-in Bernoulli standard error is `√(0.75×0.25/4)=0.21650635094610965`. This rough standard-error calculation describes the scale of uncertainty under an independent Bernoulli sampling model; the sample is too small to justify casual normal-interval interpretation.

A nonparametric **bootstrap** resamples the observed units with replacement and recomputes the statistic. The example's stored percentile interval is `[0.25,1.0]`. For a two-item binary bank `[0,1]`, the possible resampled means are `0`, `0.5`, and `1`; repeated bootstrap draws approximate the distribution induced by resampling those observed items. More resamples refine the simulation of that empirical distribution. They do not create new evaluation examples.

For a regression comparison, pair candidate and baseline by item identity. Suppose their differences are `[0,0,−1,0]`. The observed mean difference is `−0.25`, and the executable bootstrap example gives `[-0.75,0.0]`. The interval includes no change because the sample is small and the one changed item may be absent from a resample. Pairing preserves which cases were easy or hard for both models and avoids treating the baseline as an unrelated sample.

These calculations are executable rather than hand-entered expected output. **[run on the Spark; CPU]** `numbers.json` is produced by:

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' PYTHONPATH=code \
  .venv/bin/python -m evals.suite.numbers
```

```text
{
  "uniform_loss": 2.772588722239781,
  "uniform_probability": 0.0625,
  "variance_two_passes": 1.0,
  "layernorm_variance": 0.9999920000639995,
  "sample_accuracy": 0.75,
  "bernoulli_se": 0.21650635094610965,
  "accuracy_bootstrap": {
    "mean": 0.75,
    "low": 0.25,
    "high": 1.0,
    "n": 4
  },
  "paired_delta": {
    "mean": -0.25,
    "low": -0.75,
    "high": 0.0,
    "n": 4
  },
  "flake_upper_95": 0.2588655508930523,
  "legal_windows_9_7_block3": 10,
  "initialization_standard_error": 0.0008838834764831843,
  "scaled_residual_std": 0.01,
  "initial_gpt_gap": 0.05433227776021887,
  "clip_scale": 0.1394945276296811,
  "duplicates_fraction": 0.009270790246152788,
  "gpt_seed_loss_range": 0.000696,
  "bootstrap_two_item_means": [
    0,
    0.5,
    1
  ]
}
```

The full-bank gate uses paired score differences and a declared allowed decline. It requires the lower empirical bound to be no worse than the negative margin. It also validates schema, task set, item identity, protocol parameters, score bounds, scorer code, harness code, adapter code, and statistics code. Missing rows, duplicate IDs, NaN values, or runner errors cause an error decision rather than a favorable aggregate.

The policy is a **fixed-bank engineering regression gate**. It is not a population noninferiority proof. Items share templates, recall cases share filler construction, and category checks are deliberately small. Their scores are not independent representative samples of all future requests. The harness retains grouped views, but a small number of groups still gives weak evidence. Chapter 58 and [Chapter 47](47_how_research_works.md) explain why the unit of analysis must match the scientific claim.

Know how the gate behaves at the bank sizes it actually sees. The lower bound comes from a two-sided 95% percentile interval, so it is a one-sided 97.5% check (1,000 resamples, seed 0). **[run here]** `runs/research/reference/ch62/gate-small-bank.json` applies the same `bootstrap_ci` to five hypothetical difference vectors:

| Paired differences | Mean | Lower bound | Gate at margin 0.05 |
|---|---:|---:|---|
| 1 of 6 items regresses | −0.1667 | −0.5 | FAIL |
| 1 regresses, 1 improves, of 6 | 0.0 | −0.5 | FAIL |
| 1 of 200 regresses | −0.005 | −0.015 | PASS |
| 5 of 200 regress | −0.025 | −0.05 | PASS (exactly at the margin) |
| 6 of 200 regress | −0.03 | −0.055 | FAIL |

On the six-item safety and category banks, any changed item fails the gate, even a swap with zero net change. In practice the gate demands "no item changed" there, which is the honest reading of six items. On the 200-item arithmetic bank five lost items (and no gains) still pass and six fail. Decide whether those behaviours are what you want *before* a candidate fails, not after.

For translation, resample aligned hypothesis/reference sentence pairs and recompute the entire corpus metric each time. Do not average sentence BLEU and call it corpus BLEU: clipping, length penalties, and higher-order counts are aggregate operations. The suite reports metric signatures so tokenization and parameter choices are inspectable. **[from docs]** SacreBLEU documents its metrics and reproducibility signatures in the [official repository](https://github.com/mjpost/sacrebleu).

A non-perfect numeric example makes the metric distinction concrete. `metric_example.py` compares “a small red car .” with “a small blue car .”. Matched n-gram counts are `[4,2,0,0]` out of `[5,4,3,2]`. Exponential smoothing gives precisions `[80,50,16.666666666666668,12.5]` percent and brevity penalty `1`. Thus the geometric mean is `100×(0.8×0.5×(1/6)×(1/8))^(1/4) = 30.21375397356768`, matching the library to rounding. For a deliberately separate character-order-two chrF example, `abcd` versus `abce` has unigram F-score `3/4` and bigram F-score `2/3`. Equal predicted/reference lengths make precision and recall equal, so the mean is `70.81234567890053`. The production corpus metric uses its recorded order-six signature. Both computations and actual outputs are in `runs/62/metric-example.json`; these toy values are not the model's scores.

The CI gate's translation component uses the normalized sentence-chrF scores from the harness. Corpus BLEU and chrF intervals are reporting outputs, not additional hidden rejection rules. If you want a corpus-level regression gate, define and test that paired statistic explicitly. Adding a favorable post-hoc metric when another one fails changes the decision policy.

The gate's negative controls deliberately introduce a severe regression, corrupted score, missing case, duplicate ID, changed protocol, and changed code hash. A good run passes, and malformed or regressed runs fail. This matters because a gate whose happy path works may still silently accept every input. Testing both sides of the decision boundary is more informative than repeatedly checking only a known passing baseline.

Finally, a baseline compared with itself produces all-zero paired differences. Its interval is degenerate and the fixed-bank gate passes. That verifies serialization, identity matching, scoring, and gate wiring. It is not new evidence of model quality. The final full-bank gate replay reports cache hits plainly; the CPU smoke performs actual tiny-checkpoint inference when its cache is empty.

## 62.10 Wire a bounded CI tier and interpret coverage honestly

> **Mental model**
>
> `developer command = CI command → artifacts survive success and failure`
>
> CI is a repeatable execution policy, not a separate definition of correctness.
>
> Replace “we have a workflow file” with “this command was tested, and remote execution has a separate status.”
>
> **Do now:** locate the workflow's artifact-upload condition and explain why failure logs still matter.

The shipped Makefile has `test`, `test-fast`, and `eval-smoke` targets. The full CPU target runs this suite with coverage and JUnit output. The fast target selects inexpensive model, property, and eval checks. The smoke target sends the trained tiny GPT checkpoints through the Chapter 58 harness and invokes `--ci --baseline`. It does not require the Hugging Face cache or a network model download.

**[run on the Spark; CPU]** The smoke command's output is retained at the end of `cpu-suite-final.log`:

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' PYTHONPATH=code \
  make -f code/evals/suite/Makefile eval-smoke
```

```text
{"accuracy": {"high": 1.0, "low": 1.0, "mean": 1.0, "n": 3}, "cache_hits": 0, "failures": 0, "n": 3, "truncated": 3}
suite seconds 0.153
gate PASS
```

The gate compares code hashes before scores. When `code/evals/harness.py` was edited for another chapter during this review, the same target stopped with `ERROR incompatible harness_hash` and exit status 2 **[run here]** (`runs/research/reference/ch62/smoke-after-harness-edit.log`): the gate failed closed, as designed. The fix is a reviewed re-recording of `baseline-smoke.json`, never deleting the hash check.

`ci.yml` adapts Chapter 61's workflow pattern to these targets. It creates a virtual environment, installs dependencies, invokes the same Makefile, and uploads evidence even when a prior step fails. Permissions are read-only for repository content. No paid endpoint is needed. The file must be placed in the repository's workflow directory by the integration owner before GitHub will discover it.

**The root configuration, and why it was safe to add.** `code/evals/suite/integration.patch` proposed a root `Makefile` (`include code/evals/suite/Makefile`) and a root `pytest.ini` with `--strict-markers`. Strict markers apply to *every* test under `code/` (1,820 before this chapter's last test was added), so the patch is safe only if every marker the repository uses is registered. A search (`grep -rhoE "pytest\.mark\.[a-z_]+" code`) finds, besides `parametrize`, `skip`, `skipif` and `xfail` (built in), the nine suite markers and one more: `slow`, used in `code/evals/tests_examples/test_regression.py`. No earlier root `pytest.ini`, `pyproject.toml` or `setup.cfg` existed. The applied root `pytest.ini` therefore registers all ten markers. It sets `testpaths = code`, so a bare `pytest` at the root no longer wanders into `runs/` (which holds third-party test trees such as llama.cpp's). It does **not** force `-p no:cacheprovider`; pass that yourself when you want no `.pytest_cache`. **[run here]** Collection before and after is identical apart from the one new test:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/ -p no:cacheprovider --co -q | tail -1
```

```text
1821 tests collected in 3.31s
```

A deliberately misspelled `@pytest.mark.regresion` in a scratch file now stops collection with ``'regresion' not found in `markers` configuration option``, which is the point. The workflow file was **not** installed: `ci.yml` (and the third hunk of `integration.patch`) must be copied to `.github/workflows/ch62.yml` by whoever enables GitHub Actions for the repository, so remote CI remains **(unverified)**.

The full Spark suite uses the shipped wrapper. It exports explicit GPU and Spark opt-ins (`CH62_GPU=1`, `CH62_SPARK=1`), creates the output directory (`OUT`, default `work/chapters/ch62/spark`; the archived run below used `runs/62/spark`), acquires the shared lock itself and places `timeout 480` around pytest, so do not wrap it in a second `flock`. **[run on the Spark]** your own run is `bash code/evals/suite/spark_job.sh`. **[run on the Spark; CPU and CUDA cases]** `spark-suite.log` ends with:

```bash
OMP_NUM_THREADS=4 /usr/bin/time -p -o work/chapters/ch62/spark-suite-final-time.txt \
  bash code/evals/suite/spark_job.sh
```

```text
------------------------------------------------------------
TOTAL                                    12186  10446    14%

11 files skipped due to complete coverage.
Coverage JSON written to file runs/62/spark/coverage.json
57 passed, 1 xfailed in 27.35s
```

| Marker | Collected cases |
|---|---:|
| `eval` | 12 |
| `regression` | 13 |
| `training` | 9 |
| `contract` | 8 |
| `data` | 9 |
| `property` | 5 |
| `spark` | 3 |
| `unit` | 11 |
| `gpu` | 3 |

Counts overlap because tests can have several purposes. The historical expected-failure sampler case remains visible in its archived log; the current regression passes. The CPU skips are declared hardware/data requirements; they do not imply that those checks passed on CPU. The Spark run activates them and retains their results independently.

Coverage measures which instrumented statements executed, not assertion quality: a test can execute a line and check nothing about it. The denominator also matters: our `--cov=code` report includes many unrelated tutorial modules and some test code.

| Coverage scope | Spark CPU | Spark complete suite | Laptop CPU |
|---|---:|---:|---:|
| `TOTAL` | 1721/12186 (14.12%) | 1740/12186 (14.28%) | 1752/12217 (14.34%) |
| `code/transformer.py` | 189/241 (78.42%) | 189/241 (78.42%) | 189/241 (78.42%) |
| `code/lab_gpt/my_gpt.py` | 131/146 (89.73%) | 131/146 (89.73%) | 131/146 (89.73%) |
| `code/lab_gpt/train_gpt.py` | 46/180 (25.56%) | 46/180 (25.56%) | 46/180 (25.56%) |
| `code/data/loader.py` | 31/49 (63.27%) | 31/49 (63.27%) | 31/49 (63.27%) |
| `code/nvidia/serve_hf_model.py` | 118/171 (69.01%) | 118/171 (69.01%) | 118/171 (69.01%) |
| `code/wmt14/prepare_data.py` | 65/162 (40.12%) | 69/162 (42.59%) | 65/162 (40.12%) |

Subprocess training is exercised, but this coverage configuration does not claim complete instrumentation of child Python processes: coverage.py measures a child only when coverage is started in it ([Measuring subprocesses](https://coverage.readthedocs.io/en/latest/subprocess.html) [from docs]). A low parent-process percentage for a trainer is therefore not proof that the CLI was never invoked; its checkpoint and subprocess log provide that evidence. Conversely, successful child execution does not license us to fill in coverage that was not measured. Branch coverage and mutation testing would answer additional questions.

The laptop column comes from the `make test` run in §62.2 (`runs/research/reference/ch62/ci/coverage.json`). Its denominator is larger (12,217 statements) because this checkout has gained code since the Spark run, which is another reason to compare per-file rows rather than totals. The laptop receipt also records 14 `regression` cases (one new) and a session time of 16.06 s against the Spark CPU's 27.97 s; one run per machine is a description, not a speed comparison.

**[run here]** The whole repository, once, with the root configuration in place (`runs/research/reference/ch62/laptop-full-repo.log`):

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/ -q -p no:cacheprovider 2>&1 | tail -5
```

```text
FAILED code/debug/test_debug.py::test_worker_streams_duplicate_then_separate
FAILED code/research/test_research_38.py::test_hub_links_every_tutorial_file
FAILED code/test_first_taste.py::test_cli_smoke_all_and_repetition - Assertio...
FAILED code/test_notebooks.py::test_pair_in_sync[nb09x_lab_experiments] - Ass...
4 failed, 1806 passed, 11 skipped, 1 xfailed in 110.46s (0:01:50)
```

None of the four comes from this suite or the root configuration, and each teaches a different lesson. The hub test fails because Chapter 63 and ten other recent tutorial files are not yet linked from `00_START_HERE.md` (a documentation to-do). `01_first_taste.py` needs the GPT-2 tokenizer from the Hugging Face cache, which this laptop does not have offline (an environment gate that should be a skip). The notebook pair is out of sync with its `.py` twin. The `test_debug` failure is a **test-isolation bug**: `code/evals/diagnostics.py` (since renamed `code/evals/eval_diagnostics.py`) and `code/debug/diagnostics.py` share a module name. When any `code/evals` test is collected in the same session, pytest's default `prepend` import mode ([pytest import mechanisms](https://docs.pytest.org/en/stable/explanation/pythonpath.html) [from docs]) puts `code/evals` ahead of `code/debug` on `sys.path`, and the debug test's `spawn` DataLoader worker imports the wrong `diagnostics`. Alone, `pytest code/debug/test_debug.py` passes (24 passed); with `code/evals/test_ch58.py` added it fails. Running test files one at a time would never show this.

## 62.11 Ask whether the suite catches the right failures

> **Mental model**
>
> `historical failure → minimal reproducer → appropriate layer → explicit remaining gap`
>
> A useful regression remembers the mechanism that made an old result misleading.
>
> Replace “this would have caught everything” with “this specific assertion detects this specific failure.”
>
> **Do now:** choose a historical bug below and identify the earliest affordable check that would expose it.

The repository has already encountered failures at several layers. [Chapter 36](36_experiments_one_gpu_to_many.md) documents resume behavior, the NCCL reduction device issue, and a rendezvous hang. [Chapter 44](44_debugging_training_runs.md) develops the debugging approach; [Chapter 50](50_producing_public_work.md) links engineering practice with credible public artifacts. We cite those records rather than inventing a fresh occurrence of every old failure.

| Failure mechanism | Protection in this suite | What remains untested |
|---|---|---|
| Resume restores the wrong update state | Actual CLI uninterrupted/resumed comparison and parameter ownership | Every possible interruption point and distributed checkpoint |
| NCCL receives a CPU reduction tensor | Backend/device selection assertion at the production helper | A real multi-rank collective and network transport |
| Wrong `parents[3]` path assumption | Resolved production default path equals this checkout's paper | All unrelated path-building code |
| Invented output presented as measured | Saved logs, artifact identities, explicit unknowns | Human authorship honesty cannot be proved by tensor tests |
| Rendezvous hangs before training | Bounded-child timeout test and finite job wrappers | Remote DNS repair or successful multi-node startup |
| Last legal GPT window omitted (historical v1) | Passing ordinary boundary regression after the v2 fix (§62.6); archived strict expected failure retained | Independent samplers outside the corrected lab-GPT paths |
| Exact replay demanded on the wrong machine | Exact only on the generating host; tolerance plus `replay_measurements.json` elsewhere | Machines nobody has measured yet |
| Adapter constructs but never loads a model | Direct state-tensor comparison and replay regression | Every future adapter unless the pattern is extended |

The NCCL unit test substitutes a tiny collective double and observes the device requested when the production helper creates its reduction tensor. It checks the decision without touching CUDA in the CPU suite. This catches a return to unconditional CPU allocation. It does not claim that a mocked reduction validates NCCL itself. A separate one-rank or multi-rank smoke belongs in an appropriately provisioned distributed tier.

The timeout test launches a deliberately unresponsive child and confirms that the parent reports timeout. This checks the timeout mechanism and cleanup of that child; it is not a simulated network diagnosis. A real rendezvous incident still requires inspection of resolution, advertised addresses, connectivity, and process-group configuration. The point is to stop paying for an unbounded wait while retaining evidence for diagnosis.

The suite also reaches Chapter 24's post-training losses. It checks preference-loss gradient direction, the equal-policy/reference DPO baseline, and finite zero-centered output for equal group rewards. These are inexpensive algebraic contracts. They protect signs, normalization, and degenerate inputs; they do not establish reward-model quality or prove that a safety objective was achieved.

Repeated execution tests a different risk: flakes. A **flake** is a test whose outcome changes without an intended change in the relevant inputs or environment. The selected stochastic/property and training tests ran in fresh subprocesses repeatedly; their exact logs are in `runs/62/flakes/`.

```text
0 0 12 passed, 40 deselected in 14.63s
1 0 12 passed, 40 deselected in 15.27s
2 0 12 passed, 40 deselected in 14.44s
3 0 12 passed, 40 deselected in 14.32s
4 0 12 passed, 40 deselected in 15.58s
5 0 12 passed, 40 deselected in 14.82s
6 0 12 passed, 40 deselected in 19.21s
7 0 12 passed, 41 deselected in 15.17s
8 0 12 passed, 41 deselected in 14.63s
9 0 12 passed, 42 deselected in 14.73s
```

No failures in that repetition budget is reassuring but weak evidence for a very small flake probability. If independent runs have failure probability `p`, the probability of observing no failures in ten runs is `(1−p)^10`. Solving `(1−p)^10=0.05` gives `p=0.2588655508930523`, reproduced in `numbers.json`. That is a one-sided bound under a model, not a measured flake rate of that value. Shared seeds and stable execution conditions make independence and generalization especially limited. In particular, the suite's Hypothesis profile uses `derandomize=True`, so every trial draws the same generated examples: the ten trials test execution stability (threads, timing, process state), not new inputs.

| Symptom | First evidence to inspect | Action justified by that evidence |
|---|---|---|
| Golden differs greatly on every device | Loaded state and checkpoint hash | Verify that weights were actually loaded |
| Golden differs by about 1e-6 on a new machine only | Host, architecture, torch build; `tolerance_used` | Record the machine in `replay_measurements.json`; keep exact replay for the generating host |
| A test passes alone and fails in `pytest code/` | Module names shared between directories; `sys.path` order | Rename or package the colliding module; do not reorder test runs |
| Only discrete tokens differ | Logit margins, dtype, generation settings | Investigate near ties before choosing tolerance |
| Scorer key missing after generation | Live harness scorer registry | Register the adapter in the dictionary the harness uses |
| All eval scores improve after failures disappear | Denominator and error records | Check that errors were not filtered out |
| Data test shows exact overlap | Normalization rule and split hashes | Review a cleaning policy; preserve the original corpus |
| GPU log remains empty | Shared lock owner and queue state | Wait; do not remove the lock or kill another user's job |
| A remote CI recipe exists but has no run | Workflow placement and run artifacts | Mark remote execution unverified |
| Strict expected failure becomes a pass | Production sampler and marker | Remove the obsolete exception with the reviewed fix |

## 62.12 Extend the suite as a researcher

> **Mental model**
>
> `prediction → controlled change → evidence → critique → revised question`
>
> The suite is a laboratory instrument that must itself be calibrated and criticized.
>
> Replace “green means finished” with “green identifies which uncertainty to investigate next.”
>
> **Do now:** write one missing test that would materially change confidence in a planned experiment.

The next useful addition depends on the claim. For tokenizer maintenance, add normalization and out-of-domain cases. For model optimization, compare full and cached execution across dtypes and several context lengths, then benchmark the same contract. For training recovery, test additional interruption boundaries without changing the planned total schedule. For deployment, add client cancellation, model exceptions, and explicit concurrency expectations. Each addition should say what decision its result enables.

**[from docs]** Public frameworks organize larger experiments but do not supply your oracles: [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), [OpenAI evals](https://github.com/openai/evals) and [Inspect AI](https://inspect.aisi.org.uk/) (harnesses); [BIG-bench](https://github.com/google/BIG-bench), [HumanEval](https://github.com/openai/human-eval) and [SWE-bench](https://www.swebench.com/) (task collections; the last two execute generated code, which needs isolation this chapter's trusted fixture helper does not provide); the [MT-Bench/Arena paper](https://arxiv.org/abs/2306.05685), [RAGAS](https://docs.ragas.io/en/stable/) and [promptfoo](https://www.promptfoo.dev/docs/intro/) (judge and application evaluation; a judge score is another measurement with assumptions); [HELM](https://crfm.stanford.edu/helm/latest/) (holistic multi-metric reports). The correctness of your task, scorer and inference adapter stays your responsibility.

### 🔬 Do: an experiment, end to end

**Question.** Does the replay policy of §62.4 hold on *your* machine, and does it still catch the bug it was written for?

- **Hypothesis:** CPU replay of the Spark-made goldens differs by at most a few float32 ulps on any other CPU, never flips a greedy token, and does not depend on the thread count. Removing the weight load makes the differences about 10.
- **Prediction (write it before running):** your `max_abs` per checkpoint, and whether it is exactly 0.
- **Metric:** `max_abs` per checkpoint, `tolerance_used` (largest fraction of the per-element allowance consumed; above 1 means failure), and `tokens_equal`.
- **Error bar / variance source:** there is no sampling noise to average away. Replay on one machine is deterministic, which is itself a claim you test by repeating at 1, 4 and 8 threads. The spread that matters is *between machines* and *between checkpoints*, so report the range over the three checkpoints for each machine, not a mean.
- **Design:** the variable is the machine (and thread count). The control is the Spark's recorded row (`0.0, 0.0, 0.0`). The negative control is the mutation with the weight load removed. Seeds and inputs are fixed by the goldens.

**[run here]** (the commands only read the goldens and write to `work/chapters/ch62/`):

```bash
mkdir -p work/chapters/ch62
for t in 1 4 8; do
  OMP_NUM_THREADS=$t CUDA_VISIBLE_DEVICES='' PYTHONPATH=code \
    .venv/bin/python -m evals.suite.measure replay \
    --out work/chapters/ch62/replay-$(hostname)-t$t.json > /dev/null
done
.venv/bin/python -c "
import json,glob
for f in sorted(glob.glob('work/chapters/ch62/replay-*-t*.json')):
    rows=json.load(open(f)); print(f.split('/')[-1], [r['max_abs'] for r in rows], 'used', [round(r['tolerance_used'],3) for r in rows], 'tokens', all(r['tokens_equal'] for r in rows))"
```

Reference output on the x86 laptop (`runs/research/reference/ch62/replay-threads-summary.txt`):

```text
replay-example-gpu-host-t1.json [9.5367431640625e-07, 9.5367431640625e-07, 1.6689300537109375e-06] used [0.171, 0.375, 0.228] tokens True
replay-example-gpu-host-t4.json [9.5367431640625e-07, 9.5367431640625e-07, 1.6689300537109375e-06] used [0.171, 0.375, 0.228] tokens True
replay-example-gpu-host-t8.json [9.5367431640625e-07, 9.5367431640625e-07, 1.6689300537109375e-06] used [0.171, 0.375, 0.228] tokens True
```

Then the negative control, which re-creates the historical bug in memory only (no file is edited):

```bash
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' PYTHONPATH=code .venv/bin/python -c "
import evals.suite.measure as m
m.GPT.load_state_dict=lambda self,sd,*a,**k: None   # re-create the historical bug
for r in m.replay('cpu'): print(r['seed'],r['max_abs'],r['within_tolerance'],r['tokens_equal'])
" | tee work/chapters/ch62/replay-mutation-no-load.txt
```

```text
0 9.911930084228516 False False
1 10.234997749328613 False False
2 9.78275203704834 False False
```

(The untrained weights are drawn without a seed, so your three numbers will differ, but they will be near 10.) Fill a table with columns `machine`, `threads`, `max_abs (ckpt 0/1/2)`, `tolerance_used`, `tokens`, `predicted`. If your machine is new, add a row to `code/evals/suite/goldens/replay_measurements.json` and run `pytest code/evals/suite/test_regression.py -q`; the policy test must stay green.

**What would change your mind?** (1) Two runs on the same machine disagree: replay is not deterministic there, and the policy needs a statistical band measured over repeats, not one number. (2) `tolerance_used` above 1 or a changed greedy token on some CPU: the tolerance claim is wrong for that machine. Investigate the logit margin before loosening anything. (3) A non-zero `max_abs` on the Spark itself: the code or the environment changed since the goldens were made. (4) The mutation passing: the test no longer protects against the bug it exists for.

On the Spark, extend the experiment to CUDA under the lock: `flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 PYTHONPATH=code .venv/bin/python -m evals.suite.measure replay --device cuda --out work/chapters/ch62/replay-spark-cuda.json` **[run on the Spark]**.

### 🛠 Build: the artefact

Your artefact is the cross-machine replay record in `work/chapters/ch62/`: the three `replay-<host>-t{1,4,8}.json` files and `replay-mutation-no-load.txt` from the 🔬 commands, a `results.md` holding the filled table (one row per machine and thread count, with your predicted `max_abs` beside the measured one), your `log.md` and `abstract.md`, a `README.md` line, and your row in `goldens/replay_measurements.json` if your machine is new. Compare with the author's laptop run in `runs/research/reference/ch62/` (`replay-threads-summary.txt`, `replay-mutation-no-load.txt`); compare, do not copy. On the reference laptop itself your replay files will match the author's to the last digit, because replay is deterministic per machine, but the mutation output cannot: its random weights are unseeded. Check your work:

```bash
.venv/bin/python - <<'PY'  # Chapter 62 done-when
import glob, json, pathlib, re
d = pathlib.Path('work/chapters/ch62')
runs = sorted(glob.glob(str(d / 'replay-*-t[148].json')))
assert {r.rsplit('-', 1)[1] for r in runs} >= {'t1.json', 't4.json', 't8.json'}, 'run the 🔬 replay loop at 1, 4 and 8 threads'
for f in runs:
    rows = json.load(open(f))
    assert len(rows) == 3 and all('tolerance_used' in r for r in rows), f
mut = (d / 'replay-mutation-no-load.txt').read_text()  # absent until you run the negative control
assert len(mut.split('\n')) >= 3 and all(float(l.split()[1]) > 1 for l in mut.splitlines()), 'mutation should give max_abs near 10'
assert mut != pathlib.Path('runs/research/reference/ch62/replay-mutation-no-load.txt').read_text(), 'that is the reference file; run the mutation yourself'
assert 'predicted' in (d / 'results.md').read_text().lower(), 'results.md: the filled table with a predicted column'
log = (d / 'log.md').read_text()
assert re.search(r'^Prediction[^:\n]*:[ \t]*[^_\s]', log, re.M), 'log.md needs the prediction you wrote before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md needs a scored prediction'
abstract = (d / 'abstract.md').read_text()
assert 120 <= len(abstract.split()) <= 180, 'abstract.md should be about 150 words'
assert 'We built a bounded test and evaluation suite' not in abstract, 'write your own abstract; do not copy the model'
print('Chapter 62 done-when: PASS')
PY
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/evals/suite -q -p no:cacheprovider
```

**Done when** the first command prints `Chapter 62 done-when: PASS` and the suite passes on your machine. The archived reference-laptop receipt shows `54 passed, 4 skipped, 1 xfailed`; later tests and the sampler fix, which removed the expected failure, make the current CPU count `80 passed, 4 skipped`. On a fresh clone the check fails at its first assertion, because no replay file exists until you run the 🔬 commands; it keeps failing until your log holds a prediction written before running and its score, and your abstract is your own. If you added a machine row to `replay_measurements.json`, the policy test in that pytest run is what checks it. Do not use `report.py --write-evidence` for this: that option regenerates the archived `runs/62/REPORT.md`.

Derive every new assertion from a failure mode you can explain, not to raise the test count. Write its independent oracle, its smallest counterexample, and its expected cost. If the assertion needs an external endpoint, describe the endpoint contract and opt-in separately from the default CPU tier.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* replay result with this skeleton: **claim** (on my machine, replay of the three goldens is deterministic and within the declared tolerance, and the test still catches unloaded weights); **why** (model scores are hard to interpret when infrastructure can silently change the experiment, and a tolerance is a claim about machines); **evidence** (your `max_abs` per checkpoint at 1, 4 and 8 threads, your `tolerance_used`, and your mutation's differences near 10, beside the chapter's caught sampler defect and corrected adapter mistakes); **caveat** (one torch build and one BLAS backend on your side; unmeasured machines, remote CI, distributed transport and model quality remain separate questions). Whiteboard the chain from checkpoint file to loaded tensors to logits to greedy tokens, marking every place a missing assertion could let a plausible output through.

Write a 150-word abstract of your own result in `work/chapters/ch62/abstract.md`: what you replayed, on which machine, the numbers, the negative control, and the hedge. The author's abstract for the whole suite, as a model of structure rather than text to copy:

> We built a bounded test and evaluation suite for the tutorial's Transformer, lab GPT, training programs, data loaders, and inference handler. The suite combines mathematical properties, checkpoint regressions, real command-line training, local HTTP contracts, and fixed-bank model evaluations. It detected an omitted legal sampling window in the production GPT loader and exposed missing checkpoint loading in newly written measurement adapters. Replaying three trained checkpoints reproduced every greedy token on the generating Spark CPU (exact logits), its GPU (max difference 3.8e-6) and an x86 laptop CPU (max 1.7e-6, at most 38% of the declared tolerance, identical at 1, 4 and 8 threads); an exact-equality test that ignored machine identity failed on the laptop and was replaced by a machine-aware policy. A full raw-corpus audit identified training duplicates and validation overlap. These results support specific software contracts on the measured machines. They do not establish general model capability, robust safety, behaviour on unmeasured hardware, or successful remote CI execution.

A senior researcher asks: “Why not just run a larger benchmark?” *Because a larger workload cannot repair an invalid adapter or target shift.* “Why keep a known failure in the suite?” *Because the reproducer communicates the defect, and strict expected failure notices when the exception becomes obsolete.* “The laptop test failed; why not just set `atol=1e-5` everywhere?” *Because a looser tolerance on the generating machine throws away the strongest check we have. Keep exact replay where it is fair, measure every other machine, and make a test compare the record with the policy.*

**The senior-researcher follow-up** — the sharpest question after your two minutes: “Your tolerance separates machine rounding from unloaded weights by six orders of magnitude. What bug would land *between* them, and would your test see it?” *A good answer names a realistic mid-sized fault, for example one layer's weights loaded from the wrong checkpoint, a bf16 cast left in the replay path, or a wrong `rtol` on small logits; estimates the logit difference it would cause; and proposes a mutation that injects exactly that fault, so the margin is measured rather than assumed.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch62/log.md` with the fields of the [research log template](../code/research/research_log_template.md): date and timezone, question, prediction (both the 🧠 line and the 🔬 replay prediction, as written before running), setup (host, torch build, thread counts, command), result (link `results.md` and every replay JSON, including the mutation), surprise, decision and next. **Score both predictions** on `Prediction score:` lines. For the 🧠 prediction: **hit** if the layer and mechanism you named are among the defects this chapter retained (the sampler bound in §62.6, the unloaded weights in §62.4, the over-strict exact-replay test, the validation overlap), **near** if you named the right layer but a different mechanism, **miss** otherwise. For the 🔬 prediction: **hit** if you called correctly whether `max_abs` is exactly 0 and your magnitude was within a factor of 10 for every checkpoint, **near** if only the zero/non-zero call was right, **miss** if you predicted a token flip or a tolerance failure that did not occur (or the reverse). Separate predicted mechanisms from explanations written after seeing the answer. The author's own log and self-critique for the original build are in `runs/62/research/`; compare after writing yours.

Open questions: does replay stay within tolerance across torch versions and BLAS backends, not just across CPUs ([Chapter 40](40_numerics_and_mixed_precision.md)); which data-cleaning policy changes validation selection ([Chapter 39](39_data_engineering.md)); and how should fixed-bank gates relate to scientific generalization ([Chapter 63](63_evaluating_research_claims.md))?

**Submit for critique.** Render the fixed prompt with your own files and paste it, with [`rubric.md`](../code/research/rubric.md), into Claude or Codex:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch62/log.md ABSTRACT=work/chapters/ch62/abstract.md \
  RESULTS=work/chapters/ch62/results.md RAW=work/chapters/ch62/replay-mutation-no-load.txt \
  > work/chapters/ch62/critique_prompt.txt
```

Record the critique verbatim and a short response ([`critique_prompt.md`](../code/research/critique_prompt.md) explains why to wait before answering): what you accept, what you dispute with evidence, and the next decisive test.

## ✅ Check yourself

> **Mental model:** `answer → evidence → limitation`. Recall is useful when tied to a testable contract. Replace memorizing green counts with explaining their scope. **Do now:** answer before reading the italics.

1. **Why does the replay test demand `max_abs == 0` on the Spark but only a tolerance on the laptop?** *The goldens were extracted on the Spark, so any difference there means something changed. Another CPU sums in a different order and legitimately differs by a few float32 ulps (measured: up to 1.67e-6 on the laptop).*
2. **What makes a golden reviewable?** *A fixed input, artifact and code identity, recorded output, declared tolerance, and explicit update process.*
3. **Why compare all cached-chunk logits?** *A final-token-only check can miss errors earlier in the chunk.*
4. **Why does a finite loss not prove training works?** *The optimizer may own different parameter objects, gradients may be detached, or labels may be wrong.*
5. **What does the strict expected failure mean?** *The sampler defect is known and executed; fixing it must also remove the exception.*
6. **Why are sentence chrF and corpus chrF separate?** *A mean of sentence metrics and a metric recomputed from corpus counts are different statistics.*
7. **What does a self-baseline gate pass establish?** *Protocol and gate wiring for retained observations, not new model-quality evidence.*
8. **Why keep failed adapter outputs?** *They explain the correction and prevent invalid measurements from being mistaken for valid baselines later.*

## Sources

Every page below was opened on 2026-12-08 unless its entry says otherwise. Chapter-internal evidence (run logs, receipts) is cited where it is used and is not repeated here.

**Primary sources**

1. Kapoor and Narayanan, [“Leakage and the Reproducibility Crisis in ML-based Science”](https://arxiv.org/abs/2207.07048), accessed 2026-12-08. “17 fields where errors have been found, collectively affecting 329 papers.” Used in the 🧠 block.
2. Hypothesis project, [API reference: settings](https://hypothesis.readthedocs.io/en/latest/reference/api.html), accessed 2026-12-08. `max_examples` default 100; `deadline` default 200 ms (none on CI); `derandomize` seeds from a hash of the test function; `database=None` stores nothing; failing cases are shrunk to a minimal example. Used in §62.3 and §62.11.
3. pytest, [import mechanisms and `sys.path`](https://docs.pytest.org/en/stable/explanation/pythonpath.html), accessed 2026-12-08. `prepend` is the default and inserts each module's directory at the beginning of `sys.path`. Used in §62.10.
4. pytest, [How to use skip and xfail](https://docs.pytest.org/en/stable/how-to/skipping.html), accessed 2026-12-08. `strict` and `raises`. Used in §62.6.
5. pytest-cov, [Reporting](https://pytest-cov.readthedocs.io/en/latest/reporting.html) (`term:skip-covered`, JSON), and Coverage.py, [Measuring subprocesses](https://coverage.readthedocs.io/en/latest/subprocess.html), accessed 2026-12-08. Used in §62.10.
6. Post, [SacreBLEU README](https://github.com/mjpost/sacrebleu), accessed 2026-12-08. Version signatures; BLEU, chrF, chrF++ and TER. Used in §62.9.
7. Papineni, Roukos, Ward, Zhu, [“Bleu: a Method for Automatic Evaluation of Machine Translation”](https://aclanthology.org/P02-1040/), ACL 2002, pp. 311–318, accessed 2026-12-08 ([PDF](https://aclanthology.org/P02-1040.pdf) §2.1 modified n-gram precision with clipped counts; §2.2 brevity penalty). Used in §62.9.
8. Zheng et al., [“Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena”](https://arxiv.org/abs/2306.05685), accessed 2026-12-08 (abstract: position, verbosity and self-enhancement biases; over 80% agreement for strong judges).
9. UK AI Security Institute, [Inspect](https://inspect.aisi.org.uk/), accessed 2026-12-08. A task combines datasets, solvers and scorers.
10. OpenAI, [evals README](https://github.com/openai/evals), accessed 2026-12-08. “A framework for evaluating LLMs and LLM systems, and an open-source registry of benchmarks.”
11. Google, [BIG-bench README](https://github.com/google/BIG-bench), accessed 2026-12-08. A collaborative benchmark with more than 200 tasks.
12. OpenAI, [human-eval README](https://github.com/openai/human-eval), accessed 2026-12-08. “This program exists to run untrusted model-generated code”; the execution call ships commented out.
13. [Ragas documentation](https://docs.ragas.io/en/stable/), accessed 2026-12-08. Evaluation tooling for LLM applications.

**Secondary sources to expand with**

- Chapter 40 (numerics: float32 ulps, non-associative addition) and Chapter 36 §36.3 (resume) in this tutorial.
- Goldberg, “What Every Computer Scientist Should Know About Floating-Point Arithmetic” (ACM Computing Surveys 1991), for the replay-tolerance argument of §62.4.
- Koehn, “Statistical Significance Tests for Machine Translation Evaluation” (EMNLP 2004), for bootstrap resampling of corpus BLEU.
- Breck et al., “The ML Test Score” (IEEE Big Data 2017).

**Unverified claims**

- The HELM site and the lm-evaluation-harness landing page linked in §62.12 were not re-opened in this pass: (unverified) today. The SWE-bench site loaded only its leaderboard header in this pass, and the promptfoo pages were not opened; the one-line descriptions of those two in the public-tools table are (unverified) here.

Previous: [Chapter 61: Eval and test infrastructure — CI, gates, flakiness, data tests, monitoring, cost ←](61_eval_and_test_infrastructure.md)

Next: [Chapter 63: Evaluating research claims — audits, ablations, statistics, pre-registration, leaderboard forensics →](63_evaluating_research_claims.md)
