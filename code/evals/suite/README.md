# Chapter 62 repository suite

From the repository root (the root `Makefile` includes this directory's `Makefile`):

```bash
OMP_NUM_THREADS=4 make test eval-smoke          # CPU: suite + coverage + JUnit, then tiny-GPT eval gate
OMP_NUM_THREADS=4 make test-fast                # unit, property and eval markers only
bash code/evals/suite/spark_job.sh              # Spark only: CH62_GPU=1 CH62_SPARK=1, own flock + timeout 480
```

`make` hides CUDA and needs no HF model download. Outputs go to `OUT`, default `work/chapters/ch62/ci` (`spark_job.sh`: `work/chapters/ch62/spark`). The archived evidence in `runs/62/` was produced with `OUT=runs/62/ci` and `runs/62/spark`; do not overwrite it. `spark_job.sh` takes `~/file.transformer/.gpu.lock` itself; do not nest it inside another flock on the same lock. Plain `pytest` skips `gpu` and `spark` tests unless `CH62_GPU=1` / `CH62_SPARK=1` are set.

## Markers and configuration

Markers: `unit`, `property`, `regression`, `training`, `data`, `contract`, `eval` (purpose) and `gpu`, `spark` (execution requirement); counts overlap. This directory's `pytest.ini` (used by the Make targets via `-c`) and the root `pytest.ini` both use `--strict-markers`. The root file also registers `slow` (Chapter 60 examples) and sets `testpaths = code`. It does not force `-p no:cacheprovider`. Before the root file was added, collection of `pytest code/` was checked to be unchanged (1,820 tests; 1,821 with the replay-policy test).

## Goldens and tolerances

`build_goldens.py` is an explicit maintenance operation that rewrites `goldens/`; tests never regenerate their own oracle. Replay policy (`test_regression.py`, `measure.py`):

- on the generating machine (manifest `host` and `torch`: `example-gpu-host`, `2.14.1+cu130`) CPU replay must be bitwise exact (`max_abs == 0`);
- on any other CPU it must satisfy `atol=2e-6, rtol=1e-5` element-wise with identical greedy tokens;
- on CUDA `max_abs < 3e-5`.

`goldens/replay_measurements.json` records every measured machine (Spark CPU 0.0/0.0/0.0; Spark CUDA up to 3.8e-6; x86 laptop CPU 9.5367431640625e-07, 9.5367431640625e-07, 1.6689300537109375e-06). `test_replay_measurements_are_current_and_inside_policy` fails if the goldens were rebuilt without re-measuring, or if any recorded row falls outside the policy. Add a row for each new machine (`python -m evals.suite.measure replay --out work/chapters/ch62/replay-$(hostname).json`).

## Sampler boundary regression

`test_gpt_sampler_includes_last_legal_start` now passes with the corrected exclusive bound `len(data) - block_size`. Only its obsolete strict expected-failure marker was removed. The unchanged CLI loss band passes for seeds 0, 1 and 2. Both training and validation windows change; historical inference goldens and their manifests remain intact. See the v2 evidence and checkpoint continuation policy (local/historical artifact omitted).

## Workflow

`ci.yml` is derived from Chapter 61's pattern and runs `make test eval-smoke`. It has not been installed or run remotely: copy it to `.github/workflows/ch62.yml` to enable it. `integration.patch` holds the root `Makefile`, the root `pytest.ini` (both applied) and that workflow (not applied).

## Evidence and the full model bank

Full evidence: `runs/62/REPORT.md`; accepted baseline: `runs/evals/baseline.json` (on the Spark). `report.py` only validates by default; `--write-evidence` regenerates `runs/62/REPORT.md` and derived JSON (author only). Full-bank gate check on the Spark, writing to your own directory:

```bash
OMP_NUM_THREADS=4 PYTHONPATH=code HF_HOME=runs/hf_cache HF_HUB_OFFLINE=1 \
flock ~/file.transformer/.gpu.lock timeout 480 .venv/bin/python -m evals.suite.evaluate \
  --mode full --device cuda --out work/chapters/ch62/eval-gate \
  --ci --baseline runs/evals/baseline.json
```

Never pass `--record` unless you mean to replace the baseline. Do not interpret category refusal smoke as safety certification or the tiny translation checkpoint as a quality baseline. Earlier translation runs outside `eval-full-final/` used an adapter missing the weight load and are retained as INVALID evidence.
