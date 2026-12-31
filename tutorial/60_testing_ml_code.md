# Chapter 60: Testing ML code — unit, property, regression, training and inference tests

> **Level:** 301; assumes Chapters 8, 19, 36, 42 and 47, with Chapters 58–59 as the evaluation-design continuation.
> **Goal:** Build a runnable CPU test suite for this repository, explain what each assertion establishes, and distinguish a software defect from sampling variation or a bad test.
> **Code:** `code/evals/tests_examples/`, `code/evals/train_checks.py`, and the Chapter 60 measurement scripts in `code/evals/`. · notebook: [notebooks/nb60_testing_ml_code.ipynb](../notebooks/nb60_testing_ml_code.ipynb)
> **Time:** Work through the sections in separate sessions. The reference tests are short CPU jobs; deriving the assertions and investigating deliberate failures is the substantial work.

---

A model can train while its targets are shifted incorrectly. A server can return valid JSON while miscounting tokens. An evaluation can produce an impressive score while comparing a prediction with the wrong reference. None of these failures requires an exception. That is why testing belongs inside the research method: before interpreting a result, establish that the apparatus performs the operation you think it performs.

[Chapter 42 §42.1](42_evaluation.md#421-what-are-we-measuring-and-how-uncertain-is-it) introduced measurement uncertainty, and §§42.2–42.8 implemented evaluation components. Chapters 58–59 turn those ideas into evaluations and system experiments. Here we test the machinery underneath them. A benchmark estimates capability on a defined population. A software test checks a narrower claim with a deliberately chosen witness. Both need a question, a controlled input, an oracle, and an interpretation.

**Evidence labels.** Every new run in this chapter is **[run here: x86 CPU]**, using the repository virtual environment and `OMP_NUM_THREADS=4`. None is **[run on the Spark]**. That label is reserved for actual Spark execution; relabelling a workstation result would make the evidence false. Documentation claims carry **[from docs]** and fetched source links. Proposed Spark comparisons and GPU capacity measurements are **[expected; unverified]**. The author's raw receipts live in `runs/60/` and the author's reference portfolio in `runs/research/reference/ch60/` (local/historical artifact omitted). Your own runs go to `work/chapters/ch60/`: every script below writes there by default, refuses every output path under `runs/`, and accepts `--out` (or `--output`) for another directory under `work/`. Create the directory once with `mkdir -p work/chapters/ch60`.

### 🧠 Think: the question behind this chapter

Can a green test suite protect a research conclusion, or only the code it happens to touch? This is a live question, not a rhetorical one. [Kapoor and Narayanan (2022)](../paper/explainers/kapoor_leakage_2207.07048.md) collected documented leakage errors affecting 329 papers across 17 fields; in their civil-war reproduction, the claimed advantage of complex models over logistic regression largely disappeared once the information crossing the evaluation boundary was removed (one AUC gap fell from 0.14 to 0.01), although the original analyses reran faithfully. A rerun reproduces a bug as faithfully as it reproduces a result. The engineering question for this chapter is therefore sharper than "do my tests pass?": **which test, placed where, would have stopped a wrong conclusion before you wrote it down?** This continues [Chapter 47 §47.3](47_how_research_works.md#473-hypotheses-that-can-lose): a passing test is not proof of a hypothesis, but a missing one can make a hypothesis lose for the wrong reason.

You will test that on your own Chapter 47 learning-rate screen. In Chapter 47 you compared peak LRs `0.0003`, `0.001` and `0.003` for 120 updates on two seeds and read off which one gave the lowest validation loss. In the 🔬 block you will make one deliberate, one-line mistake in that screen's evaluation path: the validation targets are taken from the *same* positions as the inputs instead of one character later (the target shift is forgotten). Training is untouched. Everything still runs, every loss is finite, and `measure_ch60.py` still checks the ten model-level invariants (output shape, dtype, CPU device, finite logits, tied embedding/head identity, parameter count, no future-token influence, cached/full agreement, seeded repeatability, normalized attention rows).

**Prediction: ____ (write it in your log before continuing).** Write three things on one `Prediction:` line: (a) how many of the ten model invariants pass on the initial model (a number out of 10); (b) which of the three peak LRs the *buggy* screen ranks best, and whether that differs from your Chapter 47 ranking; (c) whether any of those ten invariants can detect the forgotten target shift. Also name the assertion you think is easiest to write incorrectly. The 📓 block scores all three parts.

## 60.1 Why ML code needs more tests, not fewer

> **Mental model:** `known input → operation → independently justified answer`.
> A test is a cheap experiment with a known answer.
> **Replace:** “A decreasing loss means the implementation is correct.”
> **Do now:** Name one failure that could decrease training loss while invalidating the intended experiment.

A test has an **oracle**: the rule that decides whether an outcome is acceptable. For integer token IDs, the oracle may be exact equality. For attention, it may be a mathematical identity within a floating-point tolerance. For a training smoke, it may be a predeclared loss band. For an HTTP endpoint, it may be a status code and a response schema. These oracles have different strengths. Do not treat them as interchangeable just because pytest prints the same green dot.

The cheapest useful test usually isolates a small component. A **unit test** exercises one behavior in controlled circumstances. An **integration test** exercises the connection between components. A **regression test** protects behavior that was previously checked and accepted. A **property test** generates inputs and checks a relationship across them. These categories overlap: a generated test of a loader is both a unit test and a property test. The useful distinction is what evidence the test obtains, not which label wins.

The ML test pyramid is a planning device. Put many fast, diagnostic checks near the bottom; spend fewer executions on expensive, noisy whole-system claims. Its order here is:

```text
monitoring: does the deployed distribution still resemble the tested one?
eval gates: does measured task performance satisfy the release policy?
inference contract: can a client depend on the request/response behavior?
training smoke: can the assembled learner execute and learn a tiny task?
regression: did an accepted behavior change?
integration: do connected components agree on their contract?
property: does a relationship hold across generated valid inputs?
unit: does a chosen operation have the known answer?
```

This is an ordering of feedback cost, not a theorem that all integration checks are slower than all property checks. A tiny HTTP fixture can be cheaper than a numerical Jacobian. A statistical gate can be inexpensive if it reuses saved predictions. Select the lowest layer that can expose the defect, then add a higher-layer witness if the interface itself matters.

| Layer | A useful question in this repo | What a pass does not establish |
|---|---|---|
| Unit | Do masked attention weights exclude the future? | Translation quality |
| Property | Does the loader preserve the target shift across legal shapes? | Corpus representativeness |
| Integration | Does the real HTTP handler serialize Engine output correctly? | Production concurrency capacity |
| Regression | Does a checkpoint resume the next update exactly here? | Equality on every architecture |
| Training smoke | Can the small lab GPT overfit a fixed batch? | Generalization |
| Inference contract | Are stream termination and usage counts consistent? | Helpfulness of the text |
| Eval gate | Does a held-out metric satisfy an uncertainty-aware policy? | Absence of contamination |
| Monitoring | Are observed failures or inputs changing? | Their causal explanation |

The existing repository convention is in [`code/README.md`](../code/README.md). Default tests run on CPU. Tests that may touch a GPU on the Spark require the machine-wide lock; selected suites additionally require their opt-in environment variables. This chapter imports the real `transformer.py`, `lab_gpt/my_gpt.py`, `data/loader.py`, and serving handler. It does not create alternate implementations merely to make assertions easy.

The new examples are grouped by the contract they teach. `test_models.py` holds mathematical and tensor assertions; `test_data.py` holds fixtures and data checks; `test_properties.py` varies inputs; `test_regression.py` covers goldens, checkpoint state, and training; `test_api_contract.py` covers the serving boundary. Shared constructors live in `support.py`. They select CPU explicitly and never download a model during ordinary tests.

A green suite is conditional evidence. The conditions include source revision, dependencies, fixtures, selected tests, numerical policies, and environment. [Chapter 36 §36.1](36_experiments_one_gpu_to_many.md#361-an-experiment-starts-with-a-question) already gives a run-directory contract. Apply it to tests too. Preserve the command, exit status, output, and version metadata, especially when a failing run leads to a code change. A transcript of the final pass alone conceals the most informative part of debugging.

There is also an economic reason to test lower layers. If a target-shift assertion fails immediately, it prevents an expensive training result from becoming evidence for a false claim. The exact cost saved depends on the run; we do not invent a universal multiplier. The general principle is dependency ordering: verify prerequisites before interpreting their downstream output. A learned behavior cannot validate every hidden assumption of the pipeline that produced it.

Finally, distinguish a test failure from a product failure. The first version of our model test inspected attention weights after a cached suffix call as though they came from a full sequence. It failed, but the implementation was correct. The experiment was badly specified. Testing does not remove the need to reason; it creates a reproducible place to do that reasoning.

## 60.2 Unit tests for tensors and models

> **Mental model:** `tensor contract = shape + dtype + device + meaning`.
> A tensor that has the right dimensions can still represent the wrong operation.
> **Replace:** “It runs without a shape error, so attention works.”
> **Do now:** Write which axis softmax must normalize before opening the implementation.

Begin with the contract at an interface. In the attention helper, query, key, and value use batch, head, sequence, and per-head feature axes. The output preserves the query sequence length. The attention weights use query position and key position as their last axes. For this repository's mask, `True` means keep and `False` means block. A test must use this convention, not a remembered convention from a different library.

The test uses random but seeded tensors and asserts the output's shape, dtype, and device. The GPT invariant test and the attention property test separately check finiteness. Shape equality alone does not detect an operation that accidentally returns all zeros, all NaNs, or a copy of its input. Dtype equality catches an unexpected conversion; device equality catches an unwanted transfer. These checks are especially useful at component boundaries where downstream operations may silently accommodate an error.

For softmax weights, sum along the key axis. With dropout disabled, each row should sum approximately to one, and masked future entries should be exactly zero for this implementation. “Approximately” applies to a floating-point reduction, while the exact zero comes from underflow: this implementation fills blocked scores with the dtype's most negative finite number (`torch.finfo(dtype).min`, not negative infinity), and its exponential underflows to exactly `0`. The test avoids an all-masked row: that would require a separately specified policy, since an attention distribution with no allowed key is undefined by the ordinary formula. (This implementation's finite fill turns such a row into a uniform distribution rather than NaN; a negative-infinity fill would give NaN.)

The strongest causal check here is behavioral. Compute outputs, change later inputs, and recompute. Earlier outputs must remain unchanged within the contract's numerical policy. This catches an implementation that builds a correct-looking mask but never applies it. It is also independent of whether attention weights are exposed. Later, the mutation experiment deliberately removes the mask and verifies that this assertion fails.

The encoder–decoder test applies the same idea to `Transformer.forward`. Its source includes padding and its target uses ordinary non-padding tokens. It checks finite logits with the expected vocabulary dimension, changes the last target token, and checks that earlier target outputs do not change. This is an interface-level causal witness. It does not exhaustively validate every source-padding configuration; the pre-existing transformer tests remain relevant.

### LayerNorm: test the formula you actually implement

[Chapter 8 §8.10](08_math_deep_dive.md#810-residual-stream-layernorm-and-why-depth-trains) derives normalization. For a feature vector with population variance $v$, normalization without learned affine parameters produces variance

$$
\operatorname{Var}(y)=\frac{v}{v+\epsilon}.
$$

The population variance divides by the number of features, not by one fewer. For our input `[1, 2, 3, 4]`, the measured variance is `1.25`. With the test's epsilon, output mean is `0.0` and output variance is `0.9999920000639994`. These values come from `measurements.json`. Asserting exact unit variance would encode a false mathematical claim. Asserting sample variance would encode a different normalization convention.

The affine parameters matter too. If a learned gain and bias are active, zero mean and the variance formula need not hold for the final output. The test explicitly disables them. A separate affine test could compare the result before and after assigning a known gain and bias. The point is to expose assumptions in the fixture rather than hide them in a generous tolerance.

The lab GPT uses RMSNorm, which normalizes the root mean square and does not subtract the mean. Feeding a constant positive vector is a useful distinguishing case: LayerNorm without affine parameters centers it, whereas RMSNorm keeps it positive. The suite checks this difference. A test that demanded zero-mean RMSNorm would punish a correct implementation for failing a LayerNorm specification.

### Equivariance has conditions

[Chapter 8 §8.6](08_math_deep_dive.md#86-self-attention-is-permutation-equivariant-so-we-need-positions-) proves permutation equivariance for unpositioned self-attention: consistently reordering tokens reorders outputs. The test permutes query, key, and value along their sequence axis, computes attention, and compares with the original outputs in the same new order.

This is a **metamorphic test**: instead of knowing every output value, we know how the output must change under a transformation. It is valuable when an explicit numerical oracle is cumbersome. The test excludes positions and causal masks. Arbitrarily reordering tokens while retaining an unchanged causal mask changes the allowed information flow. A positional GPT should not be required to satisfy the unpositioned theorem.

A useful review question is, “What assumptions make this invariant true?” Include them in the test name. `test_unpositioned_unmasked_attention_permutation_equivariance` is verbose but prevents a future maintainer from extending it to the wrong object. Brevity is less valuable than a name that exposes the contract.

### Parameter counts and parameter identity

The tiny GPT has vocabulary size `16`, model width `16`, a single block, query-head count `2`, KV-head count `1`, and feed-forward width `32`. Its calculated and measured unique parameter count is `2608`. The formula in the test sums embeddings, attention matrices, SwiGLU matrices, normalization gains, and the final normalization gain. Because the output head is tied, it does not add an independent vocabulary projection.

Count and identity are separate tests. Two distinct matrices initialized to equal values could have the expected initial outputs while breaking weight tying during training. The assertion `model.head.weight is model.embed.weight` checks sharing itself. Checkpoint round-trips must preserve the architecture that creates that sharing; a saved array equality is not a substitute for a tied parameter object.

### Gradients: an independent numerical experiment

A central finite difference estimates a derivative by perturbing an input in opposite directions:

$$
\frac{\partial f}{\partial x_i}\approx\frac{f(x+h e_i)-f(x-h e_i)}{2h}.
$$

Here $f$ is the sum of attention outputs. The direct check perturbs one query element; `torch.autograd.gradcheck` extends the comparison across the differentiable inputs. **[from docs]** PyTorch's gradcheck documentation describes its comparison of analytical and numerical derivatives and the role of floating-point precision. We use float64 tensors with ordinary, non-overlapping storage. [Gradcheck mechanics](https://docs.pytorch.org/docs/2.14/notes/gradcheck.html).

The measured analytical derivative is `0.15680627817750165`; the finite difference is `0.15680627807324043`. Their absolute discrepancy is `1.0426121077600214e-10`. The direct test uses a perturbation of `1e-6`, absolute tolerance `1e-8`, and relative tolerance `1e-5`. Those are explicit test policies; the observed discrepancy is evidence that this case lies well within them.

Do not make the perturbation arbitrarily small. Subtraction loses information when the outputs become indistinguishable at the working precision. A very large perturbation instead measures an average slope over a wide interval, biased by the function's higher-order terms (for the central difference, the error grows as $h^2$ times the third derivative). Float64 gives more room between these problems than float32. For bf16 or fp16, use a higher-precision reference and a separately justified forward/backward tolerance rather than reusing a tiny double-precision finite-difference step.

The lab RMSNorm explicitly converts its input to float32. Calling `.double()` on the module does not turn that internal operation into a float64 normalization. Consequently, a double-precision finite-difference test with a tiny step is not automatically appropriate there. Test the documented mixed-precision behavior, or gradient-check a deliberately high-precision mathematical reference and separately compare the implementation. Avoid “fixing” a test by deleting the very cast it should evaluate.

### Determinism: fix the source of randomness and the operation

A seed chooses a pseudorandom sequence. It does not promise that different backends execute the same arithmetic. Our constructor resets the PyTorch seed before initialization, chooses CPU, and uses the same architecture. Under these conditions the repeated output's maximum difference was `0.0`. The cached/full output difference was `2.9802322387695312e-08`, although both paths used the same weights. Different operation shapes can change rounding without changing the mathematical function.

This distinction connects [Chapter 29 §29.8](29_nvidia_dev_environment.md#298-project-hygiene-for-ml-experiments) to [Chapter 40 §40.8](40_numerics_and_mixed_precision.md#408-deterministic-versus-fast-math-and-choosing-each-tensors-format). Record seeds, modes, dtype, device, library version, and thread policy. A test's promise should be no broader than its controlled conditions.

## 60.3 Data and tokenizer tests

> **Mental model:** `document → split → tokens → windows → shifted targets`.
> A data test protects the meaning of the training examples at each boundary.
> **Replace:** “The loader returned integers, so the dataset is valid.”
> **Do now:** Identify the unit that must stay together when your corpus is split.

A dataset test needs a definition of sameness. Row identifiers are not enough: two different IDs can contain identical text. Exact bytes are not always enough either: case or whitespace normalization may make two records effectively identical for a particular task. Conversely, aggressively normalizing all text can collapse distinct examples. Define the comparison appropriate to the use case, then test that comparison with examples whose answer you know.

Our small split validator requires precisely the `id` and `text` fields, both strings. It normalizes case and whitespace before checking for repeated content across and within splits. The passing fixture uses different texts. Negative fixtures include repeated content with altered capitalization, repeated rows, and a non-string text. Each must raise a `ValueError`. These are tests of the validator, not a claim that the entire repository corpus is leakage-free.

For a real benchmark, split at the unit of independence. If multiple questions come from one document, randomly assigning questions can leak the document across splits. If the task is author recognition, an author-level grouping may be essential. If deployment is temporal, a future-held-out split may better express the intended claim. The test should inspect the relevant group ID and enforce the declared policy. It cannot infer the scientific unit from an arbitrary CSV column.

Keep exact duplicate detection distinct from near-duplicate detection and contamination. [Chapter 42 §42.4](42_evaluation.md#424-contamination-and-goodharts-law) discusses contamination; this chapter tests the code implementing a chosen rule. A passing exact-content check says nothing about paraphrases. A near-duplicate threshold requires separate evaluation of false matches and missed matches. Do not hide those decisions inside a “clean data” Boolean.

### Tokenizer contracts are domain-dependent

For a tokenizer, the tempting assertion is `decode(encode(text)) == text`. First specify the input domain. The educational BPE learns a finite character alphabet. It can round-trip strings made from that known alphabet, including the fixture's whitespace. An unseen character maps to the unknown token, so exact recovery is not promised. The character tokenizer used by the lab GPT instead raises `KeyError` on an unknown character. These are different contracts, and the suite checks both.

Special tokens are part of the interface. The BPE test checks that padding, beginning-of-sequence, end-of-sequence, and unknown IDs are distinct. It checks that encoding with special tokens adds the expected boundary IDs and that default decoding removes the removable special tokens while recovering the original known-alphabet text. It does not assume the unknown marker disappears: losing an unknown token during decoding would conceal information loss.

A tokenizer round-trip also does not prove that the model and data use the same vocabulary. Two vocabularies can each round-trip their own strings while assigning different IDs to the same token. The integration contract should preserve the tokenizer revision or content hash beside the checkpoint, and compare it on load. That belongs to the run metadata introduced in Chapter 36 and the infrastructure developed in Chapter 61.

### The loader's arithmetic is the oracle

`ShardLoader` stores token IDs in read-only unsigned little-endian integer memmaps and widens selected windows to NumPy `int64`. The model receives PyTorch integer tensors. The test verifies the dtype deliberately; a floating tensor containing integral-looking values is still the wrong embedding-index contract. It also checks the manifest's declared dtype and byte lengths. An incorrect file length must fail before a training loop consumes ambiguous data.

For a shard with $N$ tokens and input block length $T$, a supervised window needs $T+1$ tokens: the extra token is the final next-token target. There are $\max(0,N-T)$ legal random starts. Our fixture has shard lengths `9` and `7` with block length `3`. Therefore its legal starts total `(9-3)+(7-3)=10`, and the cumulative counts are `[6, 10]`. The output arrays have shape `(8, 3)` under the fixture's batch policy.

The fixture encodes position directly in token values. One shard contains consecutive small integers; the next begins at a separated range. This lets the oracle check that every target equals its input plus one and that a window never crosses between shards. It is easier to diagnose than a random corpus, where both a correct shift and an accidental shard boundary may look plausible.

Determinism is tested by creating two loaders with the same seed and consuming the same sequence of batches. Resetting the global PyTorch seed would not reset this loader's NumPy generator. Conversely, two consecutive calls to the same loader should advance its generator; they are not required to return identical windows. State ownership is part of the contract.

Random sampling does not guarantee complete coverage in a short run. To test legal window coverage without probability, the property test replaces only the random-start selector with an enumerator. It leaves the actual shard selection, slicing, stacking, and target construction intact. Every legal start then appears, and the oracle can inspect the first input token. This is a focused test double: it removes incidental randomness while exercising the implementation that matters.

Sequential loading has a different contract. It walks by block length, emits only complete input/target pairs, and may leave a tail. In this fixture it emits `4` windows with starts represented by `[0, 3, 100, 103]`. That is not a bug merely because random mode permits `10` starts. Overlapping random windows and nonoverlapping sequential windows answer different sampling requirements. State the denominator whenever you report coverage.

### Translation fixtures and local data

[Chapter 23 §23.5](23_reproducing_the_paper.md#235-encoding-length-filtering-token-bucketed-batching) explains translation preprocessing. The tests here import the actual `code/wmt14/prepare_data.py` collation and bucketing functions. A tiny pair fixture makes padding and special-token placement visible. Source rows become `[[4,5],[6,0]]`; target inputs become `[[1,7,0],[1,8,9]]`; target outputs become `[[7,2,0],[8,9,2]]`. These expected arrays are asserted in the passing suite.

The test catches a subtle distinction: targets include the end token, while target inputs begin with the beginning token. “Shift target by one” is incomplete unless you specify these boundaries and padding positions. It also checks that bucketing emits every example exactly once in this small fixture. A throughput-oriented bucketer must still preserve the dataset's contents.

Prepared Multi30k outputs were present locally in the directory used by the WMT preparation code; prepared WMT14 training outputs were not used. `local_data_ch60.py` reads the available train, validation, and test files and checks paired nonnegative integer-list schemas. Its receipt is `local-data.json`. The ordinary suite remains based on small fixtures, so a clean checkout does not require the local corpus. This audit does not claim that Multi30k is deduplicated or that its labels were independently checked.

## 60.4 Property-based testing with Hypothesis

> **Mental model:** `input strategy + invariant → generated counterexample → smaller explanation`.
> Property testing searches for an input that makes a general claim false.
> **Replace:** “Many random examples are equivalent to a proof.”
> **Do now:** State both the invariant and the domain on which it should hold.

An example test chooses a witness in advance. A property test describes a family of witnesses. For attention, vary sequence length and head-feature width. For the loader, vary block length and the number of extra tokens. For BPE, vary strings over the known alphabet. For LayerNorm, vary feature values and an additive shift. The property should still have an independent justification; a generator cannot rescue a circular assertion.

**[from docs]** Hypothesis uses strategies to generate inputs for functions decorated with `given`. Its failure reporting seeks a simplified failing example. The suite uses this mechanism with bounded strategies and records the actual failure output below. [Hypothesis quickstart](https://hypothesis.readthedocs.io/en/latest/quickstart.html).

Install once: `uv pip install --python .venv/bin/python hypothesis pytest-cov` (both are listed in `requirements.txt`, so a fresh `uv pip install -r requirements.txt` already has them; without Hypothesis, the property file is skipped with this install hint rather than failing to collect). **[run here: x86 CPU]** The author's environment initially lacked both, and `.venv/bin/pip` was absent; `runs/60/install.txt` preserves the failed pip attempt and `install-uv.txt` the successful `uv pip` installation: Hypothesis `6.168.5`, pytest-cov `7.1.0`, coverage `7.16.2`, and sortedcontainers `2.4.0`. No model download was needed.

Our profile chooses `30` examples, disables Hypothesis timing deadlines, uses deterministic generation, and disables the on-disk example database for this receipt-producing suite ([Hypothesis settings](https://hypothesis.readthedocs.io/en/latest/reference/api.html) [from docs]: the defaults are 100 examples, a 200 ms deadline and a `.hypothesis/examples` directory). These are resource and reproducibility choices, not estimates of how much testing is universally sufficient. Timing deadlines would mix functional assertions with scheduling noise on a shared workstation. In a development project, retaining the example database can be useful; promote important counterexamples into explicit regression fixtures as well.

### Generate valid inputs by construction

The attention strategy generates positive lengths and widths. Tensor values are a deterministic function of those dimensions, so a failure identifies the shape rather than an unrelated random seed. The test checks finite output, the output shape, zero future weight, and row sums. This broadens shape coverage without making interpretation difficult. A separate strategy could vary extreme values to study overflow, but that would be a distinct numerical experiment with distinct expected behavior.

The LayerNorm property checks additive-shift invariance with affine parameters disabled. It includes constant vectors, where epsilon controls the degenerate variance case. The BPE strategy uses the trained alphabet, including spaces, tabs, and line breaks. Its property is exact string equality because this educational tokenizer preserves those known characters. An arbitrary Unicode strategy would test a false universal claim about an unknown-character tokenizer.

Avoid constructing an enormous invalid space and discarding almost every example. If query heads must be divisible by KV heads, generate a KV-head count and an integer multiplier. If a loader window needs an extra target token, generate block length and a positive surplus. Such strategies express the mathematical precondition directly and let failures concentrate on implementation behavior.

### Test the scorers as software

A scorer is part of the measuring instrument. It needs its own tests before its outputs can support a model comparison. The suite currently imports the existing Chapter 42 `bootstrap_ci` and `ece` functions. For binary score lists, bootstrap bounds must stay in the score range and be ordered; perfectly matching binary confidence/outcome lists have zero calibration error under the implemented bins. These tests run against the actual existing functions.

The Chapter 58 scorers ship in [`code/evals/scorers.py`](../code/evals/scorers.py), with example-based tests in [`code/evals/test_ch58.py`](../code/evals/test_ch58.py). This suite does **not** yet test them with generated properties, and this chapter claims no such test. **Exercise:** connect Hypothesis properties to `code/evals/scorers.py`. The applicable properties depend on the scorer: normalized exact match should be reflexive over its supported inputs; set-based scores need an explicit empty-set policy; structured-answer scores must reject malformed records rather than silently award credit. Import the real scorer functions; a test that silently substitutes another scorer would conceal a missing integration.

The distinction matters for continuity with [Chapter 16 §16.10](16_probability_and_information_theory.md#1610-calibration-does-70-mean-70) and Chapter 58. A bounds check establishes an arithmetic property, not calibration of a deployed model. A perfectly bounded but systematically misaligned scorer could still rank models incorrectly. Add hand-worked examples that exercise semantic decisions, and connect every scorer to its dataset schema.

### Shrinking an actual failed property

`shrink_demo.py` contains an intentionally false window-count claim: it counts legal supervised windows as `N-T+1`. The correct loader requires the extra target token, giving `N-T`. This file sits outside pytest's normal test discovery. Running it must fail; the green suite should not absorb a deliberate false property as a normal passing test.

**[run here: x86 CPU]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/shrink_demo.py
```

Actual output excerpt from `runs/60/shrink.txt`; the process exits unsuccessfully:

```text
AssertionError: an input window needs one additional target token
Failing test case: wrong_window_count(
    tokens=[0],  # or any other generated value
)
```

The smallest reported list has a single token. With block length one, it supplies an input but no next-token target. The wrong formula predicts a legal window; the correct formula does not. Shrinking turned a general failure into a case small enough to inspect mentally. This is a deliberately planted specification error, not a newly discovered defect in `ShardLoader`.

After finding such a case, write a named example test that rejects a shard without a target. The suite already does so. The property keeps searching across the domain; the example preserves the explanation. Neither replaces the other. A failure is most valuable when it becomes a durable, easily understood contract rather than a mysterious seed in a transient terminal buffer.

## 60.5 Regression tests: goldens, training bands and checkpoints

> **Mental model:** `accepted reference + explicit comparison policy → change detector`.
> A regression test asks whether an intended behavior survived a change.
> **Replace:** “The old output is automatically the correct output.”
> **Do now:** Write why a proposed golden deserves to become a reference.

A **golden** is a stored reference result. It is useful when an output is expensive to derive by hand but has been independently reviewed. It is dangerous when generated from unexamined code and treated as truth. A golden can preserve a defect indefinitely. Pair it with mathematical invariants, semantic examples, and a documented update process.

Our golden is a small JSON file under `tests_examples/goldens/`. It stores logits for a fixed prompt from a seed-fixed, randomly initialized tiny GPT, the greedy token sequence, and the PyTorch version used to create it. This fixture is intentionally small enough for a code reviewer to inspect. It is a regression witness for initialization and computation; it is not a language-quality benchmark or a pretrained-model reference.

The normal test loads the golden and compares current logits with an explicit numerical tolerance. It also requires exact token equality for greedy generation. A separate `--update-goldens` option deliberately writes a new candidate. The option does not make the candidate scientifically justified. Review the source change, run the independent tests, inspect the changed values, and record why the intended behavior changed before accepting that new reference.

Routine use never passes the flag. Run the suite first, against the reviewed golden that ships with the code:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/evals/tests_examples -q -p no:cacheprovider
```

**[run here: x86 CPU]**, fresh clone, final suite:

```text
...............................                                          [100%]
31 passed in 4.19s
```

Now see what the flag does, on a scratch copy so the reviewed reference is never rewritten. `CH60_GOLDEN` points the golden test at another file; `-k golden` selects only that test:

```bash
mkdir -p work/chapters/ch60
cp code/evals/tests_examples/goldens/tiny_cpu.json work/chapters/ch60/golden_candidate.json
CH60_GOLDEN=work/chapters/ch60/golden_candidate.json OMP_NUM_THREADS=4 \
  .venv/bin/python -m pytest code/evals/tests_examples -q -p no:cacheprovider -k golden --update-goldens
cmp code/evals/tests_examples/goldens/tiny_cpu.json work/chapters/ch60/golden_candidate.json \
  && echo "identical: the reviewed golden still describes this code"
```

**[run here: x86 CPU]**:

```text
.                                                                        [100%]
1 passed, 30 deselected in 0.60s
identical: the reviewed golden still describes this code
```

The candidate equals the reviewed golden because nothing changed. After an intentional model change, `cmp` reports a difference instead: inspect the changed logits and tokens, explain the change in your log, and only then copy the candidate over the tracked golden in a reviewed commit. A golden test that passes immediately after `--update-goldens` proves nothing; it compared the file with itself.

**[run here: x86 CPU], historical.** The author's initial accepted candidate was produced with `--update-goldens` on the real golden path, before the later translation-fixture additions (so the count is not the final one); `runs/60/goldens-update.txt`:

```text
.............................                                            [100%]
29 passed in 4.12s
```

Keep updating separate from routine CI. If a CI job regenerates the reference before comparing it, the test becomes a comparison with itself. If the source revision changes intentionally, produce a candidate and review it alongside the implementation diff. Chapter 61 turns this discipline into an infrastructure workflow. This chapter provides the actual local update mechanism.

### Floating-point comparison is a policy, not a ritual

For a reference scalar $b$ and observed scalar $a$, a common comparison accepts

$$
|a-b|\leq \text{atol}+\text{rtol}|b|.
$$

Absolute tolerance protects near-zero values; relative tolerance scales with the reference magnitude. The golden uses `atol=1e-6` and `rtol=1e-5`. At a reference magnitude of `0.2`, the allowed absolute discrepancy is `3e-6`, reproduced in `measurements.json`. This is a worked policy example, not a measurement of hardware variation.

The actual local repeated-initialization discrepancy was zero. The actual cached/full discrepancy was approximately `2.98e-08`. Neither establishes an x86-versus-Spark tolerance distribution. The historical review notes mention cross-platform float differences, but do not provide a matched measurement for this exact fixture. Accordingly, this golden's Spark tolerance calibration is **[expected; unverified]**. A generic chapter about numerical accuracy cannot supply missing measurements for a particular model and input.

To calibrate that comparison properly, preserve one set of weights and inputs, run the same operation on each supported platform, and record maximum absolute error, errors relative to non-negligible references, output decisions, dtype, and library versions. Compare repeated runs within each platform as well. Otherwise a difference in random initialization could be mistaken for a kernel difference. Use saved weights rather than hoping equal seeds imply equal initialization across every environment.

A tolerance should exceed explained arithmetic variation while remaining small enough to reject meaningful mistakes. If a changed attention scale creates much larger errors than the measured backend variation, a useful band separates them. If no such band exists, the golden may be an inappropriate oracle. Compare higher-level invariants or establish backend-specific references with explicit scope. Do not repeatedly widen a band until a regression disappears.

### Greedy snapshots are discrete and fragile near ties

Greedy decoding selects an argmax. A tiny logit perturbation near a tie can change a token, which changes the next input and therefore the entire continuation. This makes token snapshots sensitive witnesses, but their failures need interpretation. Compare the first divergent step, its leading logits, and the margin between candidate tokens. A different continuation alone does not reveal whether the problem is numerical drift, a tokenizer change, a masking defect, or an intentional model change.

The stored snapshot uses token IDs, not only decoded text. Decoding can hide differences in special tokens or whitespace. Also preserve the prompt IDs and generation settings in the test. A snapshot without those controls is not a reproducible experiment. The fixed fixture here uses temperature zero and the lab GPT's own generation function.

### A checkpoint is the state of a computation

Saving model weights preserves one part of training state. Continuing the same run additionally requires optimizer moments, update count, schedule state or its equivalent, random-generator state, and data progress. The exact list depends on the trainer. A loader with its own generator is not restored by saving only PyTorch's global RNG. Distributed training adds rank-specific state and sampler progress.

The local round-trip test takes an update, saves model, AdamW state, and PyTorch RNG, then executes the next update. It constructs a fresh model and optimizer, restores the checkpoint and RNG, and repeats that next update. It checks the sampled input, loss, every parameter, and the optimizer slots exactly on this CPU configuration. Checking only the immediate post-load logits would miss a lost Adam moment that affects the following update.

For the actual training CLI, we also run `code/lab_gpt/test_resume.py`. That pre-existing regression compares uninterrupted training with a split-and-resumed execution, checks complete checkpoint equality, verifies optimizer parameter attachment, and rejects a conflicting resumed learning-rate setting. This is the relevant integration witness for the Chapter 19 resume problem and [Chapter 44 §44.2](44_debugging_training_runs.md#442-the-gallery-symptom-diagnostic-fix-rerun). The simpler local round-trip explains the mechanism; the CLI test checks the application.

Do not transfer exact local equality into an unsupported portability claim. Cross-device resume may legitimately change arithmetic, and some distributed schedules are not bitwise reproducible. State the intended contract: exact continuation on the same environment, bounded numerical agreement on another environment, or merely successful loading for inference. Those are different tests.

### Training bands protect behavior at a chosen scale

A seed-fixed training smoke can serve as a regression test if its data, update count, optimizer, and loss reduction are fixed. This chapter's smoke checks that final loss falls below the declared overfit threshold. Its purpose is to catch broken learning, disconnected gradients, and severe numerical instability. It deliberately does not freeze wall-clock time or every intermediate loss value.

A wider band buys portability but loses sensitivity. A narrow band detects small changes but may fail on harmless arithmetic differences. Use the recorded seed table in the next section to understand what has actually been measured. Changing architecture, optimizer, or data invalidates the old band unless the test contract explicitly permits that change. A test policy needs versioning just as an evaluation rubric does.

## 60.6 Training-run tests

> **Mental model:** `data + model + loss + backward + optimizer → a tiny learnable experiment`.
> A training smoke establishes that the assembled loop can perform a controlled update and learn its fixture.
> **Replace:** “A finished run proves the gradients are useful.”
> **Do now:** Choose a batch whose correct next-token mapping you can inspect.

`train_checks.py` uses the real lab GPT with the same small configuration as the unit tests. Inputs are repeated consecutive token IDs; targets are the next IDs. The batch is held fixed. AdamW runs with a declared learning rate, no weight decay, and gradient clipping. This is intentionally easier than language modeling: if the system cannot fit this fixture, interpreting a large training run would be premature.

An **overfit-one-batch test** asks whether the learner can memorize a fixed training batch. Remove complications that obscure that question: stochastic data order, augmentation, dropout, mixed precision, distributed execution, and changing batch contents. Keep the actual model, loss, backward pass, and optimizer. Once the smallest assembled loop works, add complexity in separate tests so a failure can be localized.

### Initial loss near the uniform baseline

For a uniform categorical distribution over $V$ tokens, the target probability is $1/V$, so negative log likelihood is $-\ln(1/V)=\ln V$. [Chapter 16 §16.4](16_probability_and_information_theory.md#164-maximum-likelihood-why-cross-entropy-is-the-objective) explains this connection. In our vocabulary, `ln(16)=2.772588722239781`. A randomly initialized GPT does not produce perfectly uniform probabilities, so the test uses a band rather than exact equality.

The observed initial losses are near that value in all three recorded seeds. The policy allows absolute deviation below `0.3`. This margin is a deliberately broad diagnostic choice, not a confidence interval derived from a large seed study. A loss far below the baseline before training could indicate target leakage; a loss far above it could indicate unstable logits, a mismatched vocabulary, or a loss-reduction mistake. None of those diagnoses follows from the scalar alone. Inspect the data and logits.

**Where this meets the chapter's question.** The 🧠 question asked which test, placed where, would stop a wrong conclusion before it is written down. This band is a candidate, and notice what it is placed on: not the model, but the *pairing of model and targets* at the moment an experiment starts. Every Chapter 47 run records its own initial validation loss in `done.json`, and its vocabulary in `config.json`, so the same policy can be applied after the fact to a real screen rather than to this fixture. The 🔬 block does exactly that, on a correct screen and on one with a seeded target bug. What the band cannot do is say anything about the *ranking* of learning rates; it only says whether the evaluation was asking the question you meant. A result that passes it can still be wrong for other reasons.

The uniform baseline is also inappropriate if your initial model is pretrained, if output probabilities are deliberately biased, or if the task uses a different loss. Label smoothing and ignored positions change what must be compared. First derive the loss for the actual objective, including its reduction denominator. Then write the assertion.

### Gradient norms before and after clipping

A gradient norm summarizes the magnitude of a collection of gradients. The script records the value returned by `clip_grad_norm_`, which represents the total norm before clipping. This is important: comparing that returned value with the clipping threshold as though it were the post-clipping norm would create a false test. The implementation then updates using the clipped gradients.

The test requires finite, positive norms inside a broad declared band. A zero norm could indicate disconnected computation or a solved fixture; a large norm could indicate unstable scale. Because this smoke's full training trajectory is fixed and short, the observed positive range is useful evidence. In a general trainer, some parameters legitimately have zero or absent gradients on a step, so requiring every parameter to receive a nonzero gradient would be wrong.

For a model with conditional execution, inspect expected active modules separately. For tied weights, avoid counting the same parameter twice in a hand-built norm. For gradient accumulation, decide whether the observation is before or after accumulation and loss scaling. [Chapter 44 §44.1](44_debugging_training_runs.md#441-the-diagnostic-toolkit-observe-the-whole-update) provides the broader debugging context; the test should narrow that context into an explicit contract.

### The measured smoke

Your run writes `work/chapters/ch60/training.json` (the default `--output`):

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/train_checks.py
```

**[run here: x86 CPU]** The author's reference run used `--output runs/60/training.json`; its output is preserved verbatim in `runs/60/training.txt`:

```text
[
  {
    "seed": 0,
    "steps": 60,
    "initial_loss": 2.7854084968566895,
    "uniform_loss": 2.772588722239781,
    "final_loss": 0.0008250442333519459,
    "grad_min": 0.0030934603419154882,
    "grad_max": 2.04058575630188,
    "seconds": 0.045946922997245565,
    "tokens_per_second": 20893.673338202654
  },
  {
    "seed": 1,
    "steps": 60,
    "initial_loss": 2.799229621887207,
    "uniform_loss": 2.772588722239781,
    "final_loss": 0.00035821995697915554,
    "grad_min": 0.0016051619313657284,
    "grad_max": 2.6774113178253174,
    "seconds": 0.044536366000102134,
    "tokens_per_second": 21555.41832932212
  },
  {
    "seed": 2,
    "steps": 60,
    "initial_loss": 2.8047568798065186,
    "uniform_loss": 2.772588722239781,
    "final_loss": 0.0006207233527675271,
    "grad_min": 0.002090024994686246,
    "grad_max": 2.8081960678100586,
    "seconds": 0.04416829200272332,
    "tokens_per_second": 21735.04920545283
  }
]
```

This compact view reads that receipt without rerunning the timing:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/receipts_ch60.py training
```

```text
seed initial_loss final_loss grad_min grad_max tokens/s
0 2.785408 0.000825044 0.003093 2.040586 20893.67
1 2.799230 0.000358220 0.001605 2.677411 21555.42
2 2.804757 0.000620723 0.002090 2.808196 21735.05
```

Each seed executed `60` updates. Final losses are well below the policy threshold `0.05`; initial losses lie within the uniform-baseline band; pre-clipping gradient norms remain finite and positive. The three seeds are a small sensitivity check, not a representative estimate of all initialization outcomes. The arithmetic result is stronger than the timing claim because scheduling conditions are not fully controlled.

Throughput is processed target tokens divided by elapsed training-loop time. The script counts `steps × x.numel()`, that is, steps times the `2 × 8 = 16` target positions in the batch, not unique corpus tokens. This fixture repeats data, which is exactly what an overfit test should do. The timer includes forward, backward, and optimizer operations in the loop, but excludes model construction. Do not compare its rate with a large-model benchmark whose timing boundaries or sequence lengths differ.

The automated floor is `10` target tokens per second. It is a conservative hang-scale guard, not a promised workstation performance level. A strict speed regression should use warmed repeated trials, a stable environment, and a baseline distribution for the same workload. On a shared CPU, a one-off slowdown is an observation requiring investigation, not proof of a code regression.

### OOM probes without crashing the host

An out-of-memory probe asks whether a chosen workload fits under an allocation budget. Actual GPU capacity depends on parameters, optimizer states, activations, temporary workspaces, sequence length, precision, and allocator behavior. [Chapter 32](32_profiling_and_optimization.md) and the OOM examples in Chapter 44 explain those mechanisms. A CPU chapter should not exhaust host memory merely to demonstrate exception handling.

`bounded_probe` therefore has an explicitly limited test. A small real allocation must return `fits`; an injected `torch.OutOfMemoryError` must return `oom`; an unrelated shape-error `RuntimeError` must propagate. Catching all runtime errors and calling them OOM would misdiagnose bugs and could hide incorrect tensor logic. This fault-injection test verifies the classification boundary.

Actual GPU capacity probing is **[expected; unverified]** here. A later probe should choose bounded candidate workloads, clean up between attempts, and preserve both success and failure metadata. On the Spark every GPU execution must use the shared lock and a timeout, with the part's run-budget limits. No GPU job or GPU-minute measurement is claimed in this chapter; GPU usage for this work is zero.

## 60.7 Inference and API contract tests

> **Mental model:** `request bytes → validation → generation → response bytes → client interpretation`.
> A server contract includes what happens around the model, not only the generated text.
> **Replace:** “A successful curl request proves API compatibility.”
> **Do now:** List what a client needs to know before it can safely parse a response.

[Chapter 33 §33.3](33_nvidia_ai_frameworks.md#333-serving-a-model-locally-for-real-run-on-the-spark) introduced `serve_hf_model.py`. It uses a real HTTP handler around a Hugging Face generation engine. Its self-test is valuable because it exercises a request through the server, but one successful request cannot establish every endpoint, error, streaming, and usage behavior. This section turns those behaviors into separate assertions.

The ordinary contract tests start the actual `ThreadingHTTPServer` and actual handler on loopback. The operating system assigns an available port. The fixture starts a serving thread and, after the test, shuts the server down, closes its socket, joins the thread, and checks that the thread stopped. Teardown is part of test correctness. Leaked servers can make later tests flaky by consuming ports or answering requests intended for another fixture.

Only tokenizer and generation are replaced by deterministic doubles. The tokenizer returns a known prompt length; the model appends a known number of output IDs. The real Engine still builds responses and computes usage. The real handler still serializes JSON, assigns status codes, and frames server-sent events. This arrangement isolates protocol correctness while avoiding model downloads and arbitrary natural-language outputs.

A **mock** or **test double** is a controlled substitute for a dependency. It is useful when the dependency's incidental behavior would obscure the question. It is dangerous when it reproduces the same mistake as the code under test or bypasses the very boundary you intend to test. A mocked HTTP client that returns a hand-written response cannot establish that the real server serializes that response. Our fixture crosses the actual HTTP boundary.

### Schema and usage accounting

The non-streaming test checks the object type, response ID prefix, assistant role, content, finish reason, and usage block. The fixture's prompt contains `3` IDs and generation adds `2`, so total usage must be `5`. These numbers come from the controlled tensors, not from splitting the decoded string on spaces. A tokenizer may map one visible word to several tokens, and decoding may hide special tokens entirely.

That distinction appears in the real tiny-model self-test. The randomly initialized model generated special-token IDs whose decoded content was empty. The response still correctly reported `64` new tokens and `75` total tokens. An empty string therefore did not mean zero generation work. Never estimate usage by counting characters or displayed words when the engine has the actual token IDs.

Finish reasons also require care. This server distinguishes reaching the requested length from returning fewer tokens. That is a deliberately simple policy; it does not validate every finish-reason nuance of a production API. A contract test should document the supported subset. “OpenAI-compatible” is not an all-or-nothing badge supplied by a single smoke test.

### Streaming is a sequence contract

Server-sent events contain frames separated by blank lines. Our test reads the actual stream, extracts `data:` frames, requires a final `[DONE]`, parses preceding frames as JSON, checks a stable response ID, concatenates content deltas, and verifies the final usage and finish reason. This protects both framing and reconstruction. A JSON-only unit test could pass while the HTTP stream omitted its terminal frame.

There are separate failure modes beyond the passing fixture: a generation thread can fail, a client can disconnect, a stream can terminate early, or a request can wait behind another generation. The existing server's streaming generator does not provide a comprehensive production error protocol for these cases. Those behaviors remain limitations. In particular, successful fixture streaming is not evidence of cancellation handling or exception propagation from arbitrary model failures.

The tests include bounded client timeouts so an ordinary protocol failure does not wait indefinitely. For broader adversarial stream testing, isolate each server in a subprocess and enforce a process deadline as well. A client timeout alone does not prove that a background worker has stopped. Treat timeout behavior as a contract in its own right.

### Handled errors and unsupported tools

The suite verifies the errors the current handler explicitly handles: unknown routes return `404`; malformed JSON returns `400`; an empty message list returns `400`. It parses the error body too. A status code without a usable body may still break a client that expects structured failure information.

This does not establish complete input validation. The handler assumes a decoded JSON object when it calls `.get`; malformed top-level types and other generation errors are not comprehensively caught. These are documented gaps, not passing robustness claims. The chapter's allowed edit scope excludes the shared server, so the suite records the boundary rather than silently redesigning that implementation.

Tool-call parsing is another boundary. The current Engine emits assistant content and does not turn tool syntax into structured `tool_calls`. The example parser in `test_api_contract.py` is therefore explicitly client-side. It accepts only a JSON object with the declared calculator name and an arguments object containing a string expression. It rejects plain text, wrong top-level shapes, unknown tool names, and malformed arguments. It does not execute the expression.

This connects to the calculator and ReAct examples in [Chapter 35 §35.10](35_reasoning_agents_rag_moe.md#3510-acting-react-and-toolformer). A parsed request is not yet a successful tool action. An agent evaluation must separately test selection, argument validity, execution, result consumption, and the final answer. Here the narrow claim is that the parser distinguishes the fixture's supported schema from invalid content. No native server tool support is implied.

### A real model path, still offline

The local Hugging Face cache contained GPT-2, but no Qwen2.5-0.5B snapshot. `lm_eval` was not installed. Neither is needed for protocol testing. `api_probe_ch60.py --create` constructs a seeded tiny GPT-2 architecture and a tiny local tokenizer, saves them under `work/chapters/ch60/tiny_hf/` (the author's copy is `runs/60/tiny_hf/`; pass `--model` to choose another directory), and lets the unchanged server load them through its usual Auto classes. The model has `5440` parameters. It is a fixture, not a useful language model.

**[run here: x86 CPU]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/api_probe_ch60.py --create
```

Actual output excerpt from `runs/60/tiny-create.txt`, excluding progress-bar control characters:

```text
tiny model parameters 5440
```

**[run here: x86 CPU]**

```bash
OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 .venv/bin/python code/nvidia/serve_hf_model.py --selftest --device cpu --dtype fp32 --model work/chapters/ch60/tiny_hf --port 18660
```

Actual output excerpt from `runs/60/selftest.txt`:

```text
request: 11 prompt + 64 new tokens in 0.01s = 4585.23 tok/s
```

The raw receipt includes the full JSON response and a Transformers attention-mask warning. We preserve that warning rather than presenting the fixture as a production serving configuration. The earlier attempt with port zero failed: the server bound an ephemeral port, but its self-test client still requested port zero. `selftest-port-zero-failure.txt` preserves the traceback. The contract fixture avoids this by reading `httpd.server_port` after binding; the unchanged CLI self-test uses a fixed local port for its successful receipt.

### Latency: define the sample before computing percentiles

Latency here means elapsed client time from sending a request to reading its complete response over loopback. It includes HTTP handling and generation; it excludes initial model loading. This is not time to first token, and it is not the engine's internal generation timer. Comparing these quantities without naming the boundary would make the statistic ambiguous.

The probe performs `3` warmup requests followed by `20` measured requests, sequentially, with the same prompt and generation settings. It stores every duration in `latency.json` (yours: `work/chapters/ch60/latency.json`; `--out` changes it). The SLO policy requires the nearest-rank p95 to remain below `1000` milliseconds. This is a loose method demonstration on a tiny model, not a service guarantee for a real deployment.

For sorted durations $x_{(1)},\ldots,x_{(n)}$, our nearest-rank quantile uses rank $\lceil pn\rceil$. In the worked list `[10,11,12,13,14,15,16,17,18,30]`, p50 is the fifth item, `14`, and p95 is the tenth item, `30`. The example is explicitly synthetic arithmetic, reproduced by the measurement script. Other libraries may interpolate; choose and record the convention before comparing reports.

**[run here: x86 CPU]** The probe's full output and request logs are in `runs/60/latency.txt`:

```bash
OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 .venv/bin/python code/evals/api_probe_ch60.py
```

Actual final summary fields from that output:

```text
{
  "warmup": 3,
  "n": 20,
  "milliseconds": [
    1.9248559983680025,
    2.775279001070885,
    2.3980020014278125,
    2.382582999416627,
    2.3285019997274503,
    2.1496739973372314,
    2.3345930021605454,
    2.2250840011110995,
    2.3454530019080266,
    2.640909999172436,
    2.267012998345308,
    2.35082200015313,
    2.5527710022288375,
    2.311083000677172,
    2.167643997381674,
    2.2888429994054604,
    2.3541329974250402,
    2.4260320024040993,
    2.2830929992778692,
    2.2724330010532867
  ],
  "p50_ms": 2.3285019997274503,
  "p95_ms": 2.640909999172436,
  "mean_ms": 2.3389401500025997,
  "sd_ms": 0.17865220543191818,
  "slo_ms": 1000
}
```

The sample mean is the sum of durations divided by the sample count. Sample standard deviation divides the sum of squared deviations from that mean by one fewer than the count before taking the square root. For these stored requests, the mean is `2.3389401500025997` milliseconds and sample standard deviation is `0.17865220543191818` milliseconds. Both are descriptive statistics of this run. Neither estimates a production tail under concurrent traffic.

Warmup removes one specified source of startup variation; it does not eliminate scheduler noise, thermal effects, competing processes, or correlation between consecutive requests. A deployment SLO experiment needs a workload distribution, concurrency policy, enough tail observations, and repeated runs. Report the raw observations and failed requests, not only a favorable percentile. A timeout excluded from the sample would bias latency downward.

## 60.8 Test design: reliable evidence, not a wall of green dots

> **Mental model:** `specific name + minimal fixture + independent oracle + bounded resources`.
> A good test tells a future researcher what failed and why the answer matters.
> **Replace:** “More assertions or higher coverage automatically mean better evidence.”
> **Do now:** Pick a test and identify a plausible mutation it should reject.

Name tests after observable behavior. A name such as `test_checkpoint_resume_next_update` tells the reader more than `test_save`. Prefer fixtures that make errors visible: consecutive token IDs for target shifts, distinct shard ranges for boundary checks, constant vectors for RMSNorm versus LayerNorm, and fixed token counts for API accounting. Random inputs are useful when their variability is part of the experiment, not as decoration.

A **fixture** supplies controlled setup and cleanup. Keep mutable fixtures scoped narrowly unless sharing is intentional and safe. An optimizer, RNG, cache, or HTTP server can leak state across tests. If a test passes alone but fails after another test, suspect shared state before blaming numerical noise. Test-order dependence is a defect in the evidence-producing process even when the product code is correct.

**Parametrization** runs the same contract over named cases. Our attention unit test uses float32 and float64; loader rejection tests use different invalid length/block combinations; HTTP tests enumerate routes and bodies. Name cases when the default rendering would be unclear. Avoid a combinatorial grid whose failures are expensive to interpret and whose cases add little independent information.

### Markers and environment gates

**[from docs]** Pytest markers attach metadata that can be used for test selection; custom markers can be registered. A marker alone does not prevent execution. [Pytest marker documentation](https://docs.pytest.org/en/stable/how-to/mark.html).

The examples register `gpu`, `slow`, and `spark`; the training smoke carries `slow`. All delivered cases execute on CPU by default. A future GPU test must additionally enforce an opt-in environment variable, check capability, and skip with a specific reason when its environment is unavailable. The runner still needs the Spark lock. A `gpu` label is not a lock, and detecting CUDA is not user authorization to consume a shared accelerator.

Use skips for unavailable conditions, not for known failures you want to hide. A missing optional local corpus can justify a skip in a corpus-specific integration test. A small deterministic fixture should remain available so the underlying behavior is still exercised. A known bug can justify a narrowly documented expected-failure test, but unexpected passes should attract attention; otherwise the suite may keep carrying obsolete exceptions. By default pytest only reports an unexpected pass as `XPASS`; `@pytest.mark.xfail(strict=True)` (or `xfail_strict = true` in the configuration) turns it into a failure ([pytest: skip and xfail](https://docs.pytest.org/en/stable/how-to/skipping.html) [from docs]).

This chapter's ordinary examples have no skip-based claims (the one designed skip is the install hint when Hypothesis is absent). The unwritten generated-property tests for the Chapter 58 scorers (an exercise: connect Hypothesis properties to `code/evals/scorers.py`) and the unmeasured Spark tolerances are described as gaps. That is more honest than showing a passing suite whose most important cases quietly disappeared behind environment checks. Always inspect the selected tests and skip reasons when interpreting a CI result.

### Small data in version control; large data by identity

Keep tiny, non-sensitive fixtures and reviewed goldens with the code. Large corpora and pretrained weights should be identified by revision, path policy, and content metadata rather than copied into every test directory. A clean checkout should explain which tests are offline and which require external artifacts. Never let a normal unit test silently download a model because a library defaults to network access.

For this suite, the ordinary tests use an in-memory model and temporary files. The separate real-server demonstration creates small local weights deterministically. The existing cache inspection is a receipt, not a dependency. This separation makes the tests usable on a CPU machine without reproducing the author's cache contents.

Test data also has scientific meaning. Fixtures demonstrate particular contracts; they should not be marketed as held-out evaluation sets. A training smoke deliberately reuses its batch, while a task-performance evaluation must protect held-out information. Calling both “tests” does not make their data policies interchangeable. Preserve the distinction in directory names, reports, and claims.

### Testing stochastic code without testing your luck

First ask whether randomness is necessary for the property. A sampler's allowed support can often be checked structurally or with a controlled random source. A loader's legal starts can be enumerated. If the question concerns the distribution itself, repeated samples and a statistical assertion are appropriate, but the null model, sample size, dependence, and rejection rule must be specified.

Repeatedly rerunning a failed statistical test until it passes invalidates the original procedure. So does changing the threshold after seeing the result without reporting that adaptation. [Chapter 47 §47.4](47_how_research_works.md#474-design-the-comparison-before-writing-the-launch-command) applies to software experiments too. Preserve the initial failure and treat a revised test as a revised experiment.

A simple arithmetic example shows why flakes compound. If each of `100` independent tests fails spuriously with probability `0.01`, the probability of at least one false failure is $1-(1-0.01)^{100}=0.6339676587267709$. The measurement script computes this value. The independence assumption is explicit; shared-machine failures may be correlated. The example explains why individually rare false alarms can make a suite unusable.

Likewise, a hypothetical set of `30` independent runs with no observed failure does not prove a zero failure probability. Passing those binomial counts to the existing Wilson interval function gives `[0.0, 0.11351339317396876]` at its default confidence setting. This is a worked statistical example, not a claim that we executed thirty repeated suites. Dependence between runs would further limit that interpretation.

Use fixed-seed tests to reproduce a particular trajectory and distributional tests to evaluate a population claim. Report which one you ran. A seed-fixed smoke is not a confidence interval over training outcomes. The three-seed table adds limited sensitivity evidence, while leaving many possible initialization and data-order effects unmeasured.

### Coverage: measure execution, then ask about assertions

Coverage records which code executed. It can reveal unvisited error branches, but cannot establish that assertions were meaningful. An assertion-free test may execute an entire function. A focused invariant may exercise fewer lines and catch a more important bug.

**[from docs]** pytest-cov can report terminal coverage, including missing lines. [Coverage reporting](https://pytest-cov.readthedocs.io/en/latest/reporting.html). We target the imported module name `evals.train_checks`, not a filename passed as though it were a module. An initial wrong target produced a no-data warning; that receipt is retained in `coverage-wrong-target.txt`.

**[run here: x86 CPU]**

```bash
OMP_NUM_THREADS=4 COVERAGE_FILE=work/chapters/ch60/.coverage .venv/bin/python -m pytest code/evals/tests_examples code/evals/test_ch60.py code/lab_gpt/test_resume.py -q -p no:cacheprovider --cov=evals.train_checks --cov-report=term-missing
```

Actual output from `runs/60/pytest-final.txt`:

```text
....................................                                     [100%]
================================ tests coverage ================================
_______________ coverage: platform linux, python 3.13.5-final-0 ________________

Name                         Stmts   Miss  Cover   Missing
----------------------------------------------------------
code/evals/train_checks.py      52     11    79%   10-11, 53-61
----------------------------------------------------------
TOTAL                           52     11    79%
36 passed in 20.69s
```

**[run here: x86 CPU]** A fresh-clone rerun after the reader-path change prints `55 14 75%` (missing `10-11, 53-66`) and `37 passed`: `main()` gained the output-path guard, and `test_ch60.py` gained one test that checks it. The denominator moved; the covered training code did not.

The report's denominator is this selected helper module, not the entire repository. Its unvisited command-line paths remain visible. The actual command-line script was run separately, but that execution was not collected into this coverage session. Do not inflate the reported percentage by pretending separate uninstrumented execution was counted.

### Mutation testing: make a defect and demand detection

A **mutation** is a small deliberate change to behavior. It asks whether a test can distinguish correct behavior from a plausible defect. Our single mutation wraps the real attention helper and discards its mask. The future-token perturbation assertion must reject it. This is a narrow, concrete demonstration, not a mutation-coverage percentage for the repository.

**[run here: x86 CPU]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/mutation_ch60.py
```

Actual output from `runs/60/mutation.txt`:

```text
original causal attention: PASS
mutant ignores mask: KILLED by future-token perturbation
```

The original must pass before the mutant is meaningful. Otherwise the assertion might reject everything. A surviving mutant is evidence to inspect: perhaps the test is weak, perhaps the mutation is behaviorally equivalent on the domain, or perhaps the intended contract is underspecified. Mutation testing improves the question you ask of your suite; it does not replace reasoning about the oracle.

**Framed as a research result.** The question this section answers is whether the future-token test has the power to detect the defect it exists for. The measurement is the two-line receipt above: the original passes and the mutant is killed. That rules out the possibility that the assertion is vacuous for this one defect. It does not measure the suite's power against defects it was not designed for — and the 🔬 block shows the important case: a mutation placed in the *experiment* (the screen's validation targets) rather than the model leaves every model-level test green. Mutation testing scales from code to conclusions only when the mutant is placed where the conclusion is computed.

### Where public evaluation tools fit

The following map is **[from docs]**. These tools and benchmark families are context, not locally executed results. `lm_eval` was not installed, and this chapter does not fabricate a harness transcript. The table shows which test boundary to protect if you use each system; it does not repeat the benchmark survey in Chapter 42.

| Project | Documented role | A software contract to test around it |
|---|---|---|
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | Language-model evaluation framework | Request formatting, task configuration, score aggregation |
| [HELM](https://crfm.stanford.edu/2022/11/17/helm.html) | Evaluation across scenarios and metrics | Scenario identity and metric denominators |
| [Inspect AI](https://inspect.aisi.org.uk/) | Tasks composed from datasets, solvers, and scorers | State transitions and scorer inputs |
| [OpenAI Evals](https://github.com/openai/evals) | Evaluation framework and benchmark registry | Sample-schema and evaluator behavior |
| [BIG-bench](https://github.com/google/BIG-bench) | Collaborative benchmark tasks | Task-specific targets and supported scoring semantics |
| [HumanEval](https://github.com/openai/human-eval) | Functional evaluation of generated code | Execution-result classification and timeouts |
| [MT-Bench/Arena paper](https://arxiv.org/abs/2306.05685) | Model judging and human-preference comparison | Order, pairing, rubric, and judge-output parsing |
| [SWE-bench](https://www.swebench.com/) | Evaluation of software issue resolution | Repository state, test execution, and result collection |
| [Ragas](https://docs.ragas.io/en/stable/) | Evaluation tooling and metrics for LLM applications | Required metric fields and missing-data handling |
| [promptfoo](https://www.promptfoo.dev/docs/intro/) | Prompt and application evaluation/testing | Configuration expansion and assertion semantics |

A benchmark name is not a substitute for an execution contract. Code-evaluation tasks also require an appropriate isolated execution environment; none of those benchmark execution paths was run here. A judge can be syntactically valid but systematically biased, and a reward model can increase its own score while the intended behavior deteriorates, as [Chapter 24 §24.6](24_post_training.md#246-measured-reward-goes-up-kl-goes-up-and-the-truth-goes-down) demonstrates. Software tests establish a necessary layer beneath evaluation validity, not its completion.

## 60.9 Troubleshooting and the research experiment

> **Mental model:** `failure → smallest reproducer → competing explanations → discriminating check`.
> Diagnose the violated contract before changing the tolerance or the implementation.
> **Replace:** “Rerun until green, then move on.”
> **Do now:** Preserve a failure receipt before making your first repair.

A useful failure report includes the failing input, configuration, environment, assertion, and exact mismatch. Keep expected and observed values distinct. If the expected value came from an assumption, make that assumption visible. A misleading oracle can be more damaging than an obvious implementation exception because it encourages you to “repair” correct code.

| Symptom | Likely explanation to investigate | First discriminating check |
|---|---|---|
| Shape passes but output contains NaNs | All-masked rows or unstable logits | Inspect allowed keys and the first nonfinite operation |
| Softmax row sum differs | Wrong axis, dropout, or numerical policy | Disable dropout and sum across keys explicitly |
| Future-token change alters the prefix | Missing or reversed causal mask | Inspect a minimal attention matrix and run the mutation witness |
| Cached weights fail a triangular assertion | Query positions have a past-token offset | Compare full and chunked outputs before judging the mask |
| LayerNorm variance is not exactly one | Epsilon or sample/population variance confusion | Compare with $v/(v+\epsilon)$ using population variance |
| RMSNorm mean is nonzero | RMSNorm does not center | Use a constant positive input and read the contract |
| Gradcheck fails only in a low precision | Finite-difference cancellation or an internal cast | Use a genuine float64 path and inspect casts |
| Same seed gives different batches | Different RNG owner or consumed state | Reconstruct the loader's own generator |
| Tokenizer round-trip loses characters | Input outside the trained alphabet | Check unknown IDs and define the supported domain |
| Loader crosses a shard boundary | Incorrect cumulative-index mapping | Use separated consecutive-value shards |
| Resume loads but the next update differs | Optimizer, schedule, RNG, or data state missing | Compare next inputs and optimizer slots before final weights |
| Training loss stays near uniform | Broken targets, gradients, or update | Overfit one fixed batch and inspect gradient flow |
| HTTP stream hangs | Worker failure or missing termination | Preserve frames and enforce client plus process deadlines |
| Self-test fails only with port zero | Client uses requested port instead of bound port | Inspect `server_port`; use a fixed port for this CLI |
| Coverage reports no data | Wrong target or uninstrumented process | Target the imported module and inspect coverage warnings |

Do not turn this table into a sequence of guesses applied blindly. Each row suggests an experiment that distinguishes explanations. If the test is wrong, correct the test and preserve why. If the implementation is wrong, add the smallest regression before fixing it. If the environment is wrong, record that condition instead of changing the mathematical expectation.

The cached-mask incident is worth reconstructing. A full sequence has matching query and key lengths, so the future region lies above the ordinary main diagonal. A suffix call queries only new positions while keys include the past. Its permitted region is shifted. The initial test retrieved the most recent attention weights after the suffix call and applied the full-sequence assertion. Refreshing the full forward before checking the square mask corrected the test without altering the model. The failed transcript remains in `pytest-first.txt`.

This is also why a test suite is research software. It contains hypotheses about the object being measured and can be wrong about that object. Require the same clarity from an assertion as from a paper claim: scope, assumptions, evidence, and an observation that would falsify it.

### 🔬 Do: an experiment, end to end

**Research move: fault injection against a conclusion.** You seed one realistic bug into a real experiment you already ran, rerun it with everything else held fixed, and ask two questions of the result: did the *conclusion* change, and which test, if any, would have stopped you from writing the wrong one? This is mutation testing (§60.8) aimed at a research conclusion instead of a function. It is also a controlled comparison: the correct screen is the control, the mutant screen is the treatment, and the seeds pair them.

**Question.** Does a forgotten target shift in the evaluation path of your Chapter 47 learning-rate screen change which learning rate you would recommend, and do the chapter's tests catch it? **Hypothesis.** The ten model-level invariants stay green (the bug is not in the model), the screen's ranking changes, and two experiment-boundary tests — the next-token target contract and the §60.6 initial-loss band — both fail on the mutant and both pass on the correct screen. **Prediction.** Copy the `Prediction:` line you wrote in 🧠 into `work/chapters/ch60/log.md` now, before running anything. 📓 scores it against that line.

**Design.** Three steps, all CPU. *Step 1 (control for the model):* `measure_ch60.py` checks the ten invariants on the initial tiny GPT. *Step 2 (the screen, twice):* run the Chapter 47 sweep (peak LR `0.0003`, `0.001`, `0.003` × seeds 0 and 1, 120 updates each) unchanged, then run it again from a copy of the script with one line changed — the validation targets `va[i+1:i+65]` become `va[i:i+64]`. Model, data, seeds, training batches, budget and analysis are identical; only what the validation loss is scored against differs. *Step 3 (the tests):* write a small pytest file that applies two oracles to each screen's own receipts — `raw.json` (decoded context and target windows) and `done.json`/`config.json` (initial validation loss and vocabulary) — and run it against both screens. **Metric:** the LR with the lowest mean final validation loss, and the paired per-seed difference $L_{0.0003}-L_{0.001}$ (positive means `0.001` is better); for the tests, pass/fail counts. **Pre-registered flip criterion:** the conclusion has flipped if the best LR differs between the two screens *and* the paired difference changes sign in both seeds.

**Step 1 [run here: x86 CPU].** The model-level invariants:

```bash
mkdir -p work/chapters/ch60
OMP_NUM_THREADS=4 .venv/bin/python code/evals/measure_ch60.py
```

The script prints the JSON and saves it as `work/chapters/ch60/measurements.json` (your receipt; the Done-when check reads it). Reference: actual output excerpt from the author's `runs/60/measurements.json`:

```text
{
  "machine": "x86_64",
  "python": "3.13.5",
  "torch": "2.14.1+cpu",
  "threads": 4,
  "parameters": 2608,
  "invariants": {
    "shape": true,
    "dtype": true,
    "device": true,
    "finite": true,
    "tied": true,
    "count": true,
    "causal": true,
    "cached": true,
    "repeat": true,
    "probability": true
  },
  "passed": 10,
  "total": 10,
  "prefix_delta": 0.0,
  "repeat_delta": 0.0,
  "cached_delta": 2.9802322387695312e-08,
  "layernorm_mean": 0.0,
  "layernorm_variance": 0.9999920000639994,
  "input_variance": 1.25,
  "finite_difference": 0.15680627807324043,
  "analytic": 0.15680627817750165,
  "gradient_error": 1.0426121077600214e-10,
  "uniform_loss": 2.772588722239781,
  "tolerance_example": 3e-06,
  "flake_family_probability": 0.6339676587267709,
  "zero_failures_wilson": [
    0.0,
    0.11351339317396876
  ],
  "nearest_rank_example": {
    "sorted_ms": [
      10,
      11,
      12,
      13,
      14,
      15,
      16,
      17,
      18,
      30
    ],
    "p50": 14,
    "p95": 30
  },
  "legal_random_windows": 10,
  "sequential_windows": 4
}
```

For the complete named list, inspect the JSON receipt. The measured count was `10/10`; the cached path differed slightly in floating-point values while satisfying the declared tolerance. The result supports these fixture-level invariants. It does not establish language quality, broad architecture correctness, or backend portability. Notice that `measure_ch60.py` never imports the Chapter 47 script: whatever it reports, it cannot see a bug there.

**Step 2 [run here: x86 CPU; about 40 s per screen].** Make the mutant by copying the screen script into your directory and changing exactly one line. The copy sits one directory deeper than the original, so its repository-root line changes too; `diff` must show exactly those two changes before you trust anything it produces. Then run both screens and analyse each into its own directory. Pass `--figure` explicitly: the default writes into `tutorial/figures/`.

```bash
sed -e 's/parents\[2\]/parents[3]/' -e 's/va\[i+1:i+65\]/va[i:i+64]/' \
  code/research/ch47_experiment.py > work/chapters/ch60/ch47_mutant.py
diff code/research/ch47_experiment.py work/chapters/ch60/ch47_mutant.py   # exactly lines 21 and 67
OMP_NUM_THREADS=4 .venv/bin/python code/research/ch47_experiment.py sweep --out work/chapters/ch60/screen_correct
OMP_NUM_THREADS=4 .venv/bin/python work/chapters/ch60/ch47_mutant.py sweep --out work/chapters/ch60/screen_mutant
for s in correct mutant; do
  .venv/bin/python code/research/ch47_experiment.py analyze --out work/chapters/ch60/screen_$s \
    --figure work/chapters/ch60/screen_$s.png > work/chapters/ch60/screen_$s.txt
done
```

**Step 3 [run here: x86 CPU; under a second].** Write the experiment-boundary tests yourself in `work/chapters/ch60/test_screen_contracts.py`. Type them rather than pasting: deciding what each oracle is, and why it is independent of the thing it checks, is the exercise.

```python
"""Experiment-boundary contracts for a Chapter 47 LR screen (Chapter 60 🔬)."""
import json, math, os, pathlib
import pytest

SCREEN = pathlib.Path(os.environ['SCREEN'])
RUNS = sorted(p for p in SCREEN.iterdir() if (p / 'done.json').is_file())

def test_screen_is_complete():
    assert len(RUNS) == 6, [p.name for p in RUNS]

@pytest.mark.parametrize('run', RUNS, ids=lambda p: p.name)
def test_targets_are_inputs_shifted_by_one(run):
    # Oracle: next-token supervision. The target window is the context moved one character left.
    for w in json.loads((run / 'raw.json').read_text()):
        assert w['target'][:-1] == w['context'][1:]

@pytest.mark.parametrize('run', RUNS, ids=lambda p: p.name)
def test_initial_loss_near_uniform(run):
    # §60.6 policy: an untrained model scores within 0.3 nats of ln V on correct targets.
    V = len(json.loads((run / 'config.json').read_text())['vocabulary'])
    initial = json.loads((run / 'done.json').read_text())['initial_val']
    assert abs(initial - math.log(V)) < 0.3, f'initial {initial:.3f} vs ln V {math.log(V):.3f}'
```

```bash
for s in correct mutant; do
  SCREEN=work/chapters/ch60/screen_$s OMP_NUM_THREADS=4 .venv/bin/python -m pytest \
    work/chapters/ch60/test_screen_contracts.py -q -p no:cacheprovider > work/chapters/ch60/contracts_$s.txt
  tail -n 1 work/chapters/ch60/contracts_$s.txt
done
```

**Reference output [run here: x86 CPU]** — the author's run on a fresh clone; compare after you have your own. The correct screen reproduced the Chapter 47 table to all six printed decimals (the screen is deterministic on this machine). The mutant's `analyze` output:

```text
lr       seed final_val initial_val unigram_val seconds cpu_seconds
0.0003      0 3.825436 2.904830 3.482839 4.95 21.01
0.001       0 4.403312 2.904830 3.482839 5.41 23.02
0.003       0 4.901958 2.904830 3.482839 5.32 22.62
0.0003      1 3.815327 2.958604 3.482839 5.29 22.53
0.001       1 4.442933 2.958604 3.482839 5.17 22.10
0.003       1 4.463140 2.958604 3.482839 4.75 20.27
lr=0.0003 mean=3.820382 sample_sd=0.007148
lr=0.001 mean=4.423122 sample_sd=0.028017
lr=0.003 mean=4.682549 sample_sd=0.310292
```

and the tests: `13 passed` on `screen_correct`; `12 failed, 1 passed` on `screen_mutant` (both oracles fail in all six runs; only the completeness test passes). The vocabulary has $V=104$ characters, so $\ln V=4.644391$.

| Screen | Best LR (mean) | $L_{0.0003}-L_{0.001}$, seed 0 / seed 1 | SD of `0.003` | initial − ln V, seed 0 / 1 | Contract tests |
|---|---|---|---|---|---|
| correct (control) | `0.001` (2.712722) | +0.284785 / +0.300796 | 0.178097 | +0.010833 / +0.087549 | 13 passed |
| mutant (eval targets unshifted) | `0.0003` (3.820382) | −0.577876 / −0.627606 | 0.310292 | −1.739561 / −1.685787 | 12 failed, 1 passed |
| yours, correct | | | | | |
| yours, mutant | | | | | |

**Analysis.** By the pre-registered criterion the conclusion flips: the buggy screen recommends the smallest LR, and the paired difference reverses sign in both seeds by roughly twice its correct-screen size. Nothing crashed, every loss is finite, and all ten model invariants are green. Two signals were visible to anyone who looked: every mutant final loss is *worse* than its own initial loss (training made the score worse), and the initial loss sits 1.7 nats *below* the uniform baseline — an untrained model doing far better than chance, which §60.6 names as a leakage signature. One plausible mechanism, which this experiment does not test: with tied embeddings (`my_gpt.py` reuses the token embedding as the output head), an untrained model's logits already favour the current input character, so "predict the same position" is easy before training and gets harder as the model learns the real next-character task.

**Error bar / variance source.** Two seeds per arm, paired by seed (same initialization and training batches across LRs and across screens). The bug's effect on the paired difference (about −0.86 to −0.93 nats of change per seed) is several times the largest seed spread in either screen (SD 0.310 for `0.003` in the mutant), so seed noise does not explain the flip. Run-to-run variance on one machine is zero: the screen is deterministic, which you can check by comparing your correct screen with Chapter 47's table. Cross-machine variance is unmeasured.

**What would change your mind.** If your mutant screen still ranks `0.001` best and the paired difference keeps its sign in both seeds, this bug does not reverse this conclusion and the hypothesis is refuted for it (the bug is still a bug). If either oracle *passes* on the mutant, that test does not protect the conclusion and the claim "the tests catch it" is wrong. If either oracle *fails* on the correct screen, the test is wrong, not the code: fix the oracle, keep the failing receipt, and say so in the log. If your correct screen does not reproduce Chapter 47's six final losses, stop: you are not comparing against the screen you think you are.

**What this does not show.** It does not show that the tests catch other bugs: one mutant is a witness, not a mutation score. It does not show that the correct screen's recommendation is right beyond Chapter 47's own scope (two seeds, 120 updates, one corpus). It does not identify the mechanism behind the below-uniform initial loss. And it does not show that a target bug always flips a ranking — in the author's extension below, it did not.

**Extension (measured, optional; another 40 s).** Forget the shift in *both* paths (also append `; y=x` to the `get_batch` line, so training learns to copy too). The author's run [run here: x86 CPU]: final losses near 0.066 for both `0.001` and `0.003` — far below the 3.48-nat unigram baseline — with `0.001` still ranked first (0.066232 vs 0.067526). The ranking survives, but a different conclusion flips: the seed instability of `0.003` that Chapter 47 reported (SD 0.178097) vanishes (SD 0.001681). Both oracles still fail. Which conclusion a bug flips depends on where it sits.

### 🛠 Build: the artefact

Your portfolio is `work/chapters/ch60/`: the receipts the commands above wrote there (`measurements.json`, and from §§60.6–60.7 `training.json` and `latency.json`), the two screens (`screen_correct/`, `screen_mutant/`, their `.txt` analyses and figures), `ch47_mutant.py`, your `test_screen_contracts.py` with its two receipts `contracts_correct.txt` and `contracts_mutant.txt`, a `results.md` holding your filled table above, your `log.md` with the prediction you wrote in 🧠 and its score, and your own `abstract.md` (about 150 words, from your numbers; the abstract below is the author's and the check rejects a copy). The author's version, for comparison only, is `runs/research/reference/ch60/` (local/historical artifact omitted) — compare, do not copy. A reviewer should be able to trace a sentence about a measured value back to a receipt and then to a command.

**Done when:** the coverage command in §60.8 passes (CPU examples plus the CLI resume regression), and both of these print their pass line:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/evals/check_ch60.py
.venv/bin/python - <<'PY'  # the fault-injection done-when
import json, pathlib, re, statistics
d = pathlib.Path('work/chapters/ch60')
mutant = (d / 'ch47_mutant.py').read_text()  # absent until you run Step 2
assert 'va[i:i+64]' in mutant and 'va[i+1:i+65]' not in mutant, 'ch47_mutant.py: seed the target bug'
best = {}
for s in ('correct', 'mutant'):
    rows = json.loads((d / f'screen_{s}/summary.json').read_text())
    assert len(rows) == 6, f'screen_{s}: all six runs (3 LRs x 2 seeds)'
    best[s] = min({r['lr'] for r in rows}, key=lambda lr: statistics.mean(r['final_val'] for r in rows if r['lr'] == lr))
ok, bad = (d / 'contracts_correct.txt').read_text(), (d / 'contracts_mutant.txt').read_text()
assert re.search(r'\b\d+ passed', ok) and 'failed' not in ok, 'your tests must pass on the correct screen'
assert re.search(r'\b\d+ failed', bad), 'your tests must fail on the mutant screen'
results = (d / 'results.md').read_text()
assert all(f'{best[s]:g}' in results for s in best), 'results.md: both screens\' best LR from your own runs'
log = (d / 'log.md').read_text()
assert re.search(r'^Prediction:[ \t]*[^_\s]', log, re.M), 'log.md needs the prediction you wrote before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md needs a scored prediction'
print(f"Chapter 60 fault injection: PASS (best LR correct={best['correct']:g}, mutant={best['mutant']:g})")
PY
```

`check_ch60.py` prints `DONE` only for *your* `work/chapters/ch60/` (never the reference): your `measure_ch60.py` receipt, a `Prediction:` line with a number and a `Prediction score:` line in `log.md`, a 120–180-word `abstract.md` of your own that states a measured number and is not the author's, and fresh reruns of the two deliberate failures (shrinking must fail with `tokens=[0]`; the mask mutant must be killed). The second check fails on a fresh clone at its first line, because `ch47_mutant.py` does not exist until you make it; it keeps failing until both screens are complete, your own tests pass on the correct screen and fail on the mutant, and `results.md` names each screen's best LR from your runs. Do not substitute a screenshot of green dots for the runnable artefact.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* run using this skeleton: **claim** — a one-line target bug in the evaluation path reversed my learning-rate recommendation while every model-level test stayed green, and two experiment-boundary tests caught it; **why** — the model invariants test the model, but the conclusion is computed from the model *and* its targets; **evidence** — your best-LR row for each screen, the paired per-seed differences, the initial-minus-ln V gap, and your two pytest receipts; **caveat** — one mutant, two seeds, one 120-update budget; the mechanism is untested. Fill the transitions with your own numbers, then name the strongest extension of the claim your evidence does not support.

Whiteboard task: draw a full causal attention mask and a cached suffix mask with past keys. Label the query and key positions. Explain why applying the same unshifted triangular assertion to both is wrong. Then, from memory, draw one 8-character validation window with its context and its *correct* target window, and the window the mutant scores instead.

Write a 150-word abstract of your own result in `work/chapters/ch60/abstract.md`: the precise claim, your numbers, and its hedge. A measured-result abstract to revise:

> We tested whether this repository's tests protect a research conclusion rather than only the code they touch. The initial tiny GPT passed all ten named model invariants. We then seeded one realistic defect into the Chapter 47 learning-rate screen: validation targets taken from the input positions instead of one character later. With seeds, data, budget and analysis unchanged, the correct screen ranked peak learning rate 0.001 best, beating 0.0003 by 0.285 and 0.301 nats in the two seeds; the mutant ranked 0.0003 best, with those paired differences reversed to −0.578 and −0.628. No model invariant could detect the defect. Two tests written against the screen's own receipts did: a next-token target contract and an initial-loss band of 0.3 nats around ln V, which passed all thirteen checks on the correct screen and failed twelve on the mutant. One mutant and two seeds bound this claim; the below-uniform initial loss is unexplained here.

Research-discussion questions:

- **Why not test everything through training loss?** *A loss failure localizes poorly, and a decreasing loss can coexist with leakage. Lower-level contracts make the assembled experiment interpretable — and in the mutant, the training loss was perfectly healthy.*
- **What would invalidate the cached/full tolerance?** *A different dtype or backend without calibration, or a changed computation whose discrepancy exceeds explained rounding. The numerical policy must be revisited with matched inputs and weights.*
- **Why is a flaky test a bug?** *It is a defect in the measurement process unless the stochastic rejection rate is intentional and accounted for. Unexplained flakes teach maintainers to ignore genuine failures.*

**The senior-researcher follow-up** — the one question a senior colleague asks after your two minutes: "Your initial-loss band caught this mutant. Would it have caught a training-only target bug, where validation is correct but the model learns to copy?" *A good answer says no, probably not: the band is computed before any update, so it only sees the evaluation path; a training-path bug shows up instead as a final loss that never beats the unigram baseline, or as a target contract on the training batches (`get_batch`'s `y == x` shifted). It then proposes the cheapest test that would decide it — seed the training-only mutant (`; y=x` on the `get_batch` line alone) and run both oracles — and says which result would mean the suite has a blind spot.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch60/log.md` with the fields of [the research-log template](../code/research/research_log_template.md): date and timezone, question, prediction (the `Prediction:` line you wrote in 🧠, unchanged), setup (the two commands, the `diff` of the mutant, seeds, `git rev-parse HEAD`), result (your filled table, with links to `screen_correct.txt`, `screen_mutant.txt` and both `contracts_*.txt`), surprise, decision and next. **Score the prediction** on a `Prediction score:` line, part by part: (a) **hit** if your invariant count was 10; (b) **hit** if you predicted the mutant would rank `0.0003` best (a reversal), **near** if you predicted the ranking would change but named `0.003`, **miss** if you predicted no change; (c) **hit** if you predicted that none of the ten model invariants could detect the bug. Score each part, then give one overall word (hit if all three hit, miss if (b) missed, near otherwise). Separate an incorrect prediction from an invalid test: both teach something, but they are different outcomes. The author's reference log under `runs/research/reference/ch60/` (local/historical artifact omitted) records the actual authoring observations and does not pretend to be your pre-run prediction.

Open questions (real ones; each is a next experiment):

- Does untying the output head remove the below-uniform initial loss on the mutant, as the tied-embedding explanation predicts? [Chapter 15 §15.9](15_backprop_by_hand.md) derives what tying shares; deleting the tying line (`my_gpt.py:133`) in a second copy and rerunning the mutant screen answers it in 40 seconds.
- What fraction of plausible one-line mutants of `ch47_experiment.py` change the recommendation, and what fraction do your two oracles kill? That is a mutation score for a conclusion; [Chapter 62](62_project_test_and_eval_suite_for_this_repo.md) is where such tests would join the repository suite, and [Chapter 61](61_eval_and_test_infrastructure.md) where they would run on every change.
- Which leakage types in [Kapoor and Narayanan's taxonomy](../paper/explainers/kapoor_leakage_2207.07048.md) would neither oracle detect (for example duplicated text across the train/validation split)? [Chapter 58 §58.2](58_building_evals_from_scratch.md) builds the contamination checks.
- How should numerical tolerances change across hardware? Return to [Chapter 40](40_numerics_and_mixed_precision.md) and obtain matched measurements; when a passing evaluation justifies a claim is [Chapter 63](63_evaluating_research_claims.md)'s question.

**Submit for critique.** Render the fixed prompt with your own files, then paste it into Claude or Codex together with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch60/log.md ABSTRACT=work/chapters/ch60/abstract.md \
  RESULTS=work/chapters/ch60/results.md RAW=work/chapters/ch60/screen_mutant.txt \
  > work/chapters/ch60/critique_prompt.txt
```

Ask especially for design validity: is the correct screen a fair control for the mutant? Record the critique verbatim in the log, then your three-line response: agree / disagree with evidence / next step ([`critique_prompt.md`](../code/research/critique_prompt.md) explains why to wait before answering). No external critique is claimed merely because the template exists.

## ✅ Check yourself

1. **Why can a decreasing loss coexist with broken ML code?** *The learner may optimize a leaked, shifted, or otherwise unintended objective. A scalar trend does not validate its data and computation contracts.*
2. **Why does the LayerNorm test use $v/(v+\epsilon)$?** *Epsilon remains in the normalization denominator. Exact unit variance is generally false, and population variance is the relevant convention.*
3. **When does attention permutation equivariance apply?** *For the unpositioned, unmasked operation tested here, with the same permutation applied consistently. Unchanged causal masks or positional information change the claim.*
4. **Why is a shard of input-block length insufficient?** *Next-token supervision needs one additional token for the final target; legal starts number $\max(0,N-T)$.*
5. **What does a shrinking result establish?** *It supplies a simpler counterexample to the stated property over its generated domain. It does not prove other properties or diagnose the implementation automatically.*
6. **Why compare the next update after checkpoint restoration?** *Equal loaded logits can conceal missing optimizer or RNG state. The next update exercises continuation rather than just deserialization.*
7. **Why can empty decoded text have nonzero completion usage?** *The engine may generate special-token IDs removed during decoding. Usage counts token IDs, not visible words.*
8. **Why is coverage insufficient evidence of test quality?** *Execution coverage does not show whether an assertion distinguishes correct from defective behavior. Independent oracles and mutation witnesses supply different evidence.*

## Sources

Every page below was opened on 2026-12-08 unless its entry says otherwise. Chapter-internal evidence (run logs, receipts) is cited where it is used and is not repeated here.

**Primary sources**

1. pytest, [How to use skip and xfail](https://docs.pytest.org/en/stable/how-to/skipping.html), accessed 2026-12-08. “Both XFAIL and XPASS don't fail the test suite by default”; `strict=True` makes XPASS fail; `raises` limits the expected exception. Used in §60.8.
2. Hypothesis project, [API reference: settings](https://hypothesis.readthedocs.io/en/latest/reference/api.html), accessed 2026-12-08. `max_examples` default 100; `deadline` default 200 ms (none on CI); `derandomize` seeds from a hash of the test function; `database=None` stores nothing; failing cases are shrunk to a minimal example. Used in §60.4.
3. pytest-cov, [Reporting](https://pytest-cov.readthedocs.io/en/latest/reporting.html), accessed 2026-12-08. Terminal (with missing lines), HTML, XML, JSON and LCOV reports. Used in §60.8.
4. Coverage.py, [Measuring subprocesses](https://coverage.readthedocs.io/en/latest/subprocess.html), accessed 2026-12-08. Child processes are measured only when coverage is started in them. Background for §60.8.
5. OpenAI, [human-eval README](https://github.com/openai/human-eval), accessed 2026-12-08. “This program exists to run untrusted model-generated code”; the execution call ships commented out.
6. Zheng et al., [“Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena”](https://arxiv.org/abs/2306.05685), accessed 2026-12-08 (abstract: position, verbosity and self-enhancement biases; over 80% agreement for strong judges).
7. UK AI Security Institute, [Inspect](https://inspect.aisi.org.uk/), accessed 2026-12-08. A task combines datasets, solvers and scorers.
8. OpenAI, [evals README](https://github.com/openai/evals), accessed 2026-12-08. “A framework for evaluating LLMs and LLM systems, and an open-source registry of benchmarks.”
9. Google, [BIG-bench README](https://github.com/google/BIG-bench), accessed 2026-12-08. A collaborative benchmark with more than 200 tasks.
10. [Ragas documentation](https://docs.ragas.io/en/stable/), accessed 2026-12-08. Evaluation tooling for LLM applications.

**Secondary sources to expand with**

- Chapter 44 (debugging training runs) and Chapter 40 (numerics) in this tutorial.
- Claessen and Hughes, “QuickCheck” (ICFP 2000), for property-based testing; MacIver et al., “Hypothesis: A new approach to property-based testing” (JOSS 2019).
- Chen et al., “Metamorphic Testing: A Review of Challenges and Opportunities” (ACM Computing Surveys 2018); Jia and Harman, “An Analysis and Survey of the Development of Mutation Testing” (IEEE TSE 2011).
- Karpathy, “A Recipe for Training Neural Networks” (2019), for overfit-one-batch and initial-loss checks.

**Unverified claims**

- The pytest marker page, the PyTorch 2.14 gradcheck note, the Hypothesis quickstart and the HELM post linked in this chapter were not re-opened in this pass: (unverified) today. The SWE-bench site loaded only its leaderboard header in this pass, and the promptfoo pages were not opened; the one-line descriptions of those two in the public-tools table are (unverified) here.

Previous: [Chapter 59: Evaluating systems — judges, RAG, agents, long context, safety, code, humans ←](59_evaluating_systems.md)

Next: [Chapter 61: Eval and test infrastructure — CI, gates, flakiness, data tests, monitoring, cost →](61_eval_and_test_infrastructure.md)
