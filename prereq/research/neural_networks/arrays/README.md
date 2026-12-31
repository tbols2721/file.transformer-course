# Batched dense network with NumPy

**Status: executed and verified on 2026-10-04.** On Linux aarch64 `example-gpu-host`, CPython 3.14.8 and NumPy 2.5.3 passed all ten tests, all 148 declared comparison groups, all four wrong controls, and all five XOR training gates. The actual results.json (not included in this public edition) contains source hashes and runtime metadata; replay from `/tmp` exactly matched it. See the experiment report (not included in public edition) for measured errors and limits.

The implementation moves the existing one-hidden-layer scalar network to actual NumPy matrix operations on CPU arrays. It keeps the same tanh hidden units, one binary logit, mean binary cross-entropy, and hidden-major parameter order. It computes gradients manually with array operations. The existing [scalar autodiff engine](../autodiff/README.md) is a separate verification reference; this lab does not implement array-valued autodiff.

## Prerequisites and files

Read the [course map](../../../COURSE_MAP.md), matrix multiplication, tensor shapes, the [scalar neural-network lab](../README.md), and [the frozen protocol](PROTOCOL.md). After this lab, you should be able to translate a scalar network into array shapes, derive both bias reductions, and distinguish a numerical correctness gate from a training or generalization claim. Dependency setup belongs to the project environment; these scripts do not install packages or replace missing NumPy with list arithmetic.

| File | Role |
| --- | --- |
| [network.py](network.py) | Functional array model, validation, forward, gradients, and update |
| [experiment.py](experiment.py) | Fixed references, finite differences, controls, and actual training experiment |
| [test_network.py](test_network.py) | Ten meaningful test methods, including an external-directory CLI check |
| [PROTOCOL.md](PROTOCOL.md) | Inputs, tolerances, gates, and limits fixed before execution |
| REPORT.md (not included in public edition) | Observed numerical errors, controls, training, commands, and limits |
| results.json (not included in this public edition) | Actual source-hashed experiment record, including raw gradients and final parameters |

An **ndarray** is NumPy's multidimensional numeric container. Its **shape** lists the lengths of its axes; `(N,D)` means N rows and D columns. Its **dtype** specifies how each number is stored; `float64` uses 64-bit binary floating point. A **batch** places several examples in one array. A two-dimensional **transpose**, written `.T`, swaps rows and columns. A **reduction** combines values along an axis, such as summing contributions across examples. **Broadcasting** reuses a length-one axis when shapes are compatible: a `(1,H)` bias row is added to all N example rows without storing N separate parameter copies.

## Array shapes and the public contract

The model is a plain dictionary with exactly four keys. Every stored value, input batch, and target batch must be a plain NumPy ndarray with dtype float64. Array subclasses, float32, integer, Boolean, complex, object, ragged, and implicit list inputs are rejected. Convert deliberately at the boundary before calling the model; the API will not silently choose a dtype or broadcast an incorrectly shaped target.

| Object | Shape | Meaning |
| --- | --- | --- |
| X | (N,D) | N example rows, D features |
| y | (N,1) | Numeric binary targets, exactly zero or one |
| W1 | (H,D) | Hidden-major input weights |
| b1 | (1,H) | Hidden bias row, broadcast across examples |
| W2 | (H,1) | Hidden-to-logit weights |
| b2 | (1,1) | Output bias |

N,D,H must be positive. Every input number must be finite. Intermediate overflow is rejected, including an infinite hidden affine value that tanh could otherwise turn into an apparently finite saturation. Stable exponential tails may underflow to zero. Finite input does not promise a finite result for every extreme magnitude.

`pack(flat, D, H)` accepts a list or tuple of finite nonboolean Python integers/floats with exactly D·H+2H+1 entries. It creates independent float64 array storage in the scalar lab's order: W1 row by row, b1, W2, b2. `unpack(model)` validates and copies back to a fresh Python list. It also accepts the identically shaped gradient dictionary.

`forward(model, X)` returns fresh `affine`, `hidden`, and `logits` arrays. `loss_and_gradients(model, X, y)` returns a dictionary containing the Python-float `loss`, four-array `gradient`, and `(N,1)` `logits`. `step(model, X, y, learning_rate)` returns `(new_model, pre_update_loss)` and requires a finite positive nonboolean Python numeric learning rate. These operations preserve caller arrays, including read-only or noncontiguous arrays. Returned model/gradient arrays do not share storage with caller parameter arrays.

`sigmoid(logits)` is a stable elementwise helper on a nonempty rank-two float64 array. `binary_losses(logits,y)` requires matching `(N,1)` shapes and returns individual losses. A target of shape `(N,)` is an error even if its values look correct.

## The forward and backward equations

The forward arrays are A=X@W1.T+b1, T=tanh(A), and Z=T@W2+b2. Their shapes are `(N,H)`, `(N,H)`, and `(N,1)`. `@` is matrix multiplication; elementwise products below use `*`. These follow NumPy's documented [matrix multiplication rules](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html).

Each binary loss is `max(z,0)−z·y+log1p(exp(−abs(z)))`. This avoids taking a logarithm of a probability rounded to zero. The mean loss is the sum of these N losses divided by N. Starting with dZ=(sigmoid(Z)−y)/N incorporates the batch mean once. The remaining derivatives are

| Derivative | Array expression | Shape |
| --- | --- | --- |
| dW2 | T.T @ dZ | (H,1) |
| db2 | sum(dZ, axis=0, keepdims=True) | (1,1) |
| dA | (dZ @ W2.T) * (1−T*T) | (N,H) |
| dW1 | dA.T @ X | (H,D) |
| db1 | sum(dA, axis=0, keepdims=True) | (1,H) |

A bias used by every example receives the sum of every example's contribution. `keepdims=True` preserves the row shape required by its parameter; see NumPy's [sum reduction documentation](https://numpy.org/doc/stable/reference/generated/numpy.sum.html). Dividing these gradients by N again would change the objective's derivative. Shape checks prevent rank-one targets from producing a false `(N,N)` pairwise broadcast.

For a hand calculation, take X rows (1,2,−1),(3,−2,4), zero W1/b1, W2=(2,−3)ᵀ, b2=0, and targets 0,1. Both hidden rows and logits are zero, so loss=log(2) and dZ=(1/4,−1/4)ᵀ. Multiplying by W2.T gives hidden derivative rows (1/2,−3/4),(−1/2,3/4). Thus dW1 rows are (−1,2,−5/2),(3/2,−3,15/4); all other parameter gradients are zero. The executed hand-gradient test matches all eleven values exactly in this runtime. Derive them on paper before using the code as your check.

## Observed verification and commands

The protocol declares four input fixtures covering 44 parameter coordinates, including N=1 and nonsquare matrices. Each is compared with a separately built graph using the existing scalar tape, the old manual scalar network, and finite differences of a separate Python/math objective. One-update, duplicated-batch, reversed-batch, and hand-derived checks supplement those comparisons. Four deliberately wrong controls exercise missing bias reduction, a misplaced transpose, double averaging, and a target broadcast error.

The five executed XOR runs preserve seeds 0–4, H=4, learning rate 0.5, and 4000 full-batch updates. At five selected array-trained states per seed, both scalar references evaluate the same parameter values. All 148 comparison groups, four controls, and five training criteria passed. Final training losses range from 0.000602141 to 0.001300311; each seed classified all four training rows correctly. Ordinary comparison errors are at most 2.23×10⁻¹⁶ absolute, and finite-difference gradient errors are at most 1.29×10⁻¹¹ absolute. See the report for the separate scaled-error gates.

With the course environment installed, run from the repository root:

```bash
.venv/bin/python -B -m unittest discover -s research/neural_networks/arrays -p 'test_network.py' -v
.venv/bin/python -B research/neural_networks/arrays/experiment.py
```

The second command prints the full JSON without writing files. To check the delivered record:

```bash
.venv/bin/python -B research/neural_networks/arrays/experiment.py --check
```

These commands were executed successfully for the delivered record. To create a separate record deliberately, use `--output /tmp/numpy-array-results.json`, then `--check /tmp/numpy-array-results.json`. An absolute script path works from another directory; the test suite executes this and the delivered record was also checked from `/tmp`. The CLI reports failed numerical gates separately from runtime/source provenance differences and numerical-record differences. Exact record equality is scoped to its recorded Python, NumPy, platform, and source hashes; it is stronger than tolerance-based numerical agreement. A different environment may pass the mathematics but fail exact replay. Preserve the old evidence while investigating; do not overwrite it merely to make the check green.

## Exercises, solutions, and checkpoint

Try these before reading the answers:

1. Say aloud what `(N,D) @ (H,D).T` does. For N=4, D=3, H=2, give the result shape and explain which feature index is summed.
2. Starting with dZ=(sigmoid(Z)−y)/N, explain why db1 sums over axis zero without another division by N. What would duplicating the entire batch do to the objective?
3. A target with shape `(4,)` contains four correct binary values. Explain why the API rejects it when logits have shape `(4,1)`.
4. If every XOR row is trained on and correctly classified, what measured evidence would still be missing for a generalization claim?

Answers:

1. “Four rows of three input features times the transpose of two rows of three hidden weights.” The transpose has shape `(3,2)`, so the result is `(4,2)`: each example gets two hidden affine values, each formed by summing three input-times-weight products.
2. Each shared hidden bias affects every example, so its gradient adds those contributions. dZ already includes the mean factor 1/N. Duplicating the batch doubles the contribution count and the denominator, preserving the mean loss and gradient in real arithmetic; finite arithmetic can differ within tolerance.
3. Broadcasting aligns axes from the right. `(4,)` behaves like `(1,4)`, so subtracting it from `(4,1)` creates `(4,4)` pairwise differences. The correct target shape is `(4,1)`, aligning each row with its own label.
4. Performance on genuinely held-out examples under a stated sampling and evaluation procedure. Repeating seeds on the same four training rows does not create held-out data.

Checkpoint: explain the hand gradient and both bias reductions without running code; then run the tests and locate the independent scalar, finite-difference, hand-derived, and wrong-control evidence in `results.json`. The checkpoint checks your understanding; the automated gates alone do not establish learner mastery.

## What this lab establishes

Successful execution checked this fixed batch implementation against several complementary oracles. Scalar AD and finite differences still share the intended objective and can share conceptual mistakes. Hand calculations and negative controls add independent structure; passing them cannot prove correctness for every input.

No timing benchmark was performed. Matrix operations are genuine NumPy CPU operations; optimized internal kernels do not constitute a measured speedup. GPU execution, large-network scaling, mixed precision, array autodiff, optimizers beyond a plain gradient step, and checkpoint/resume behavior remain separate work. Every XOR row is training data, so training success supplies no held-out generalization evidence.
