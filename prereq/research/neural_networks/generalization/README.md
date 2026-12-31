# Minibatches and held-out evaluation laboratory

Read [chapter 07](../07_minibatches_and_held_out_evaluation.md) and the declared [protocol](PROTOCOL.md) before the observed report (not included in public edition). This experiment trains on 257 synthetic draws, selects one of three completed dense networks using 257 validation draws, then opens a 738-draw test partition once. Two train-only baselines are frozen before test access. It teaches experimental roles, minibatch normalization, optimizer/sampler recovery, and the limits of a finite-sample error bound.

The task is a finite 4096-point sign-product distribution with varied input magnitudes. It goes beyond fitting the same four XOR rows, but remains synthetic. Equal coordinate values may recur under sampling with replacement. Draw identities are disjoint; coordinate uniqueness is not an iid requirement. There is one initialization and one data-seed plan; seed robustness and real-world generalization remain untested.

## Run

From the repository root using the existing Python 3.14/NumPy environment:

```console
.venv/bin/python -B -m unittest discover -s research/neural_networks/generalization -p test_learning.py -v
.venv/bin/python -B research/neural_networks/generalization/verify.py --check
```

The check executes the full declared experiment and compares every recorded value and source hash with results.json (not included in this public edition). It checks 24 named unit tests without skips, 11 numerical comparisons, eight deliberate faults, three exact interrupted/uninterrupted continuations, batch coverage, fixed budgets, partition identities, baseline freezing, and delayed test access. Accuracy is an observation, not a pass condition. No network, model API, package installation, or external dataset is required.

An independent observation can be written explicitly:

```console
.venv/bin/python -B research/neural_networks/generalization/verify.py --output /tmp/held-out-observed.json
```

Without either flag, the runner checks all gates and prints its result without writing evidence. It resolves local imports from its own path and also works outside the repository:

```console
cd /tmp
/home/learner/file.oai/.venv/bin/python -B /home/learner/file.oai/research/neural_networks/generalization/verify.py --check
```

Exact replay is scoped to the recorded runtime. Another NumPy/platform combination can pass numerical tolerances while differing in floating-point traces and therefore failing exact evidence comparison.

## Code map

[learning.py](learning.py) implements copied role-labeled datasets, sampling, taped gradients, training, complete checkpoints, validation selection, a frozen selection snapshot, and one-use test evaluation. [baselines.py](baselines.py) fits a constant-frequency predictor and an affine logistic model. [experiment.py](experiment.py) holds the declared candidate list, comparison rules, fault controls, training/resume experiment, and evidence gates. [test_learning.py](test_learning.py) checks boundaries with small fixtures; [verify.py](verify.py) checks the explicit test inventory and hashes all executable dependencies.

The role labels and selection seal are workflow checks inside a trusted Python process. They do not prevent a person relabeling arrays, reading a public test seed, changing private attributes, or rewriting source. A digest identifies exact bytes; it is not a signature or proof of when they were produced. The process ordering and factory-count checks are useful evidence about this runner's behavior, within that scope.
