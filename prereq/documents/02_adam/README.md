# Document 02 — Adam

This is a tutorial and scoped recreation of Kingma and Ba's Adam Algorithm 1, pinned to the version in [SOURCE.md](SOURCE.md). It connects the delivered array-gradient engine to a real stateful optimizer. The recreation covers the published update mechanism, independent numerical references, a deterministic quadratic, and a small dense XOR training demonstration. It does not reproduce the paper's benchmark suite or establish optimizer superiority.

Read the [tutorial](TUTORIAL.md), work through all 18 [exercises](EXERCISES.md), and compare with the [solutions](SOLUTIONS.md). Read the frozen [protocol](PROTOCOL.md) before the observed report (not included in public edition) and machine-readable evidence (not included in public edition).

## Run

Use the existing repository environment with NumPy. No network, API, new dependency, or external dataset is needed. From the repository root:

```console
.venv/bin/python -B -m unittest discover -s documents/02_adam -p test_recreate.py -v
.venv/bin/python -B documents/02_adam/recreate.py --check
```

The saved record includes all declared test results, 240 numerical comparison groups, six defect controls, complete loss trajectories, source hashes, and runtime metadata. The check runs the experiments afresh; it does not merely inspect saved success booleans. Another runtime can meet the mathematical tolerances while differing from the exact saved record.

To record a separate observation explicitly, run:

```console
.venv/bin/python -B documents/02_adam/recreate.py --output /tmp/adam-observed.json
```

Without either flag, the script runs all gates and prints a summary without writing evidence. It also works outside the repository:

```console
cd /tmp
/home/learner/file.oai/.venv/bin/python -B /home/learner/file.oai/documents/02_adam/recreate.py --check
```

## Code map and contract

[adam.py](adam.py) implements the optimizer. `Adam(parameters, alpha=.001, beta1=.9, beta2=.999, epsilon=1e-8)` owns a nonempty flat float64 parameter array. `step(gradient)` requires its exact shape and returns copies of all updated quantities. `parameters` returns a copied array. `state_dict()` and `from_state_dict()` preserve parameters, moments, time, and hyperparameters through JSON. Invalid inputs and nonfinite updates fail before changing state.

[recreate.py](recreate.py) contains the 80-digit weighted-history oracle, indexed Python reference, fixed studies, controls, source-hashed evidence, and CLI. [test_recreate.py](test_recreate.py) checks hand arithmetic, type/shape boundaries, mutation, overflow recovery, state restoration, time, comparison validation, and the six deliberately faulty controls.

This is Algorithm 1's corrected-moment denominator `sqrt(vhat)+epsilon`. It has no weight decay, schedule, clipping, AMSGrad, sparse update, mixed precision, or automatic differentiation through optimizer steps. The tutorial derives why moving epsilon or restarting moments changes the procedure, and qualifies convergence claims using the primary follow-up literature.
