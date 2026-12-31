# Document 04 — Learning representations by back-propagating errors

Reconstruct Nature 1986 Figure 1's six-bit mirror-symmetry task through a sigmoid 6–2–1 network, summed squared error and momentum. The entire domain contains 64 inputs, 8 symmetric. This is a small published-task recreation with explicit local seeds and bias draws, separate from a generic XOR lab or the paper's family-tree experiment. Read the [source boundary](SOURCE.md) and [frozen protocol](PROTOCOL.md) first. The observed report (not included in public edition) retains every declared outcome: one seed learned all cases and four predicted only nonsymmetric.

## Learn and inspect

1. Read the [tutorial](TUTORIAL.md), including its math prerequisites, forward equations, all 17 derivatives, momentum recurrence and limits of the evidence.
2. Attempt the [24 exercises](EXERCISES.md), then compare your reasoning with the [complete solutions](SOLUTIONS.md).
3. Open the offline textbook tutorial and visual panels (not included in public edition). The supplied rounded-network panel evaluates published parameters; the small momentum panel explores an adjustable recurrence. Neither trains the frozen Python study. The separately labeled recorded-study view presents all five retained seeds and fixed snapshots from results.json (not included in public edition).
4. Trace the implementation in [model.py](model.py) and audits/runner in [recreate.py](recreate.py), then read the report (not included in public edition) and run an exact replay below.

The textbook is local and works offline. Follow its launch guide (not included in public edition) if your browser needs the documented loopback-server route. Adjustable educational outputs and frozen experimental observations answer different questions; keep their labels when discussing a result.

The complete manual implementation is in [model.py](model.py); the separate tape/finite-difference audits, controls, frozen seed study and evidence/history writer are in [recreate.py](recreate.py). [test_model.py](test_model.py) supplies 15 named boundary/numerical/state tests. They use the existing root CPython 3.14.8/NumPy 2.5.3 environment and existing array tape, with no new dependencies, GPU or data download.

## Run from the repository root

Preflight executes only tests, declared derivative/recurrence/representation checks and small negative-control fixtures. It does not train the principal five-seed study:

```console
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -B documents/04_backpropagation/recreate.py --preflight
```

Replay the exact recorded study:

```console
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -B documents/04_backpropagation/recreate.py --check
```

The runner sets its process thread declarations before importing NumPy and records the observed OpenBLAS thread count. It regenerates every fixed observation and compares the complete source/runtime/result record; it never merely reads saved pass flags. A replay leaves canonical records unchanged. Exact comparison is scoped to the saved runtime/platform; numerical correctness can hold on another runtime while exact floating-point traces differ.

External-directory replay:

```console
cd /tmp
/home/learner/file.oai/.venv/bin/python -B /home/learner/file.oai/documents/04_backpropagation/recreate.py --check
```

An explicit `--output /tmp/symmetry-new-observation.json` writes a fresh full observation only if that path does not already exist. Principal output also retains a timestamped attempt, per-seed observations and completion/failure evidence in `execution_history/`. It preserves the first principal record and refuses to overwrite existing output. `--preflight --output /tmp/symmetry-preflight.json` writes only a preflight record. Routine use is `--check`; changing seeds/budget after reading outcomes is outside this protocol.

## Claims and parameter contract

Flat coordinates: W1(6,2) row-major first 12, b1(2,) indices 12–13, W2(2,1) indices 14–15, b2(1,) index 16. `forward(theta,x)` returns hidden activations and sigmoid probabilities. `loss_gradient(theta,x,y)` computes half **sum** squared error and all 17 shared-case derivative sums. `momentum_step(theta,velocity,gradient)` returns fresh parameter/velocity arrays using alpha .9 and epsilon .1. State snapshots own arrays; invalid updates are rejected before commit.

Recorded snapshots mean that many completed sweeps. Trace fields distinguish `loss_before`/`gradient_norm_before` at old parameters from `loss_after`/`velocity_norm_after` at new parameters. JSON resumes at sweep 500 must match all 925 remaining rows and final state exactly. The supplied rounded Figure 1 snapshot is evaluated separately from learned seeds.

Correct numerical mechanisms and fixed-budget execution are delivery gates; accuracy is an observation. Always predicting nonsymmetric already gets 87.5% accuracy, so examine positive recall, negative recall and confusion counts. Training all 64 cases permits exhaustive evaluation of that finite function; it supplies no held-out or real-data inference. This document does not complete the broader course or the 30-paper program.
