# Document 03 — Attention Is All You Need

A mathematics-first tutorial and scoped recreation of the original post-normalization encoder–decoder Transformer. The [source record](SOURCE.md) pins the primary paper and states deviations. The implementation uses NumPy float64 and a manual reverse pass; it does not depend on an autodiff framework. A frozen tiny reversal study supplies actual held-out evidence across three fixed seeds.

Read the [tutorial](TUTORIAL.md), work all24 [exercises](EXERCISES.md), compare the fully worked [solutions](SOLUTIONS.md), then read the [protocol](PROTOCOL.md) before the observed report (not included in public edition). The interactive textbook study (not included in public edition) teaches attention mixtures and the relationship between shifting and masking. Its supplied examples do not train a model.

For an extensive line-by-line rebuild, follow the separate
[twelve-notebook Jupyter reconstruction](notebooks/README.md). It exposes the
implementations from token preparation through complete manual backward
propagation, training state, held-out diagnostics, and greedy/beam EOS-aware
decoding, with exercises, worked solutions, and a learner capstone. Its isolated
environment and separately frozen demonstration preserve this paper study.

## Run the recorded study

From the repository root, using the existing environment:

```console
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B -m unittest discover -s documents/03_transformer -p 'test*.py' -q
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B documents/03_transformer/recreate.py --check
```

Expected replay stdout:

```text
Transformer mechanism recreation: 3 seeds, 1800 updates, 256 unique sources
seed 0: test CE=0.000782; greedy token=1.000000; exact=1.000000
seed 1: test CE=0.000614; greedy token=1.000000; exact=1.000000
seed 2: test CE=0.009709; greedy token=0.994792; exact=0.979167
Saved deterministic evidence matches.
```

The unit command passes17 tests with no skips. Replay regenerates the frozen training/evaluation record and compares exact deterministic evidence; it does not merely inspect success flags. It needs no network, API key, download, GPU, or new dependency. The principal study took1.523 seconds on the recorded host; runtime on another host can differ. The runner sets BLAS/OMP thread limits before importing NumPy.

Run from an unrelated directory:

```console
cd /tmp
/home/learner/file.oai/.venv/bin/python -B /home/learner/file.oai/documents/03_transformer/recreate.py --check
```

`--output` deliberately replaces this folder's results.json and run_metadata.json with a fresh observation of the same frozen study. Preserve the delivered artifacts before doing that; routine verification uses `--check`.

## Code and evidence map

[model.py](model.py) implements scaled attention, head projection/split/join, fixed sinusoidal positions, embedding scaling, residual additions, layer normalization, FFN, encoder/decoder forward, loss, every parameter derivative, and greedy fixed-length generation. Axis conventions and missing features are in its module documentation.

[test_model.py](test_model.py) contains12 mechanism tests, including an independent attention oracle and all395 coordinates of one tiny whole-model finite-difference check. [test_recreate.py](test_recreate.py) contains five split/metrics/optimizer-adapter/structural/generated-prefix checks. [recreate.py](recreate.py) owns only the frozen dataset/training/evaluation policy and uses [document02's Adam](../02_adam/adam.py). The accepted source/protocol hashes are in results.json (not included in public edition); timings/versions/counts are in run_metadata.json (not included in public edition). example_stdout.json (not included in public edition) preserves the exact outputs of four self-contained tutorial Python blocks.

All three training runs reached perfect training generation; test exact accuracy was48/48,48/48,47/48. Matching-source corruption reduced test exact accuracy to0/48. These are length-four combinatorial results. Original WMT/BLEU results, language understanding, longer-length extrapolation, and production inference are outside the recreation.
