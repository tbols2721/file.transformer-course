# A bounded lab-GPT scaling reproduction

Status: local public-work scaffold; no repository has been published.

Claim: With one initialization seed and fixed byte-level validation windows,
longer training lowered loss for all four tested sizes. At nearby approximate
compute the small model trained longer beat the medium model trained briefly.
This is a trend reproduction, not a recovery of a compute-optimal exponent.

| Pair | Parameters | Steps | Validation nats/byte |
|---|---:|---:|---:|
| Small, longer | 771200 | 128 | 1.948392 |
| Medium, shorter | 3016960 | 32 | 2.287876 |
| Best observed endpoint | 3016960 | 512 | 1.320017 |

[run on the Spark] See results/table.txt for all twelve rows and figures/frontier.png.
The exact source results are runs/49/grid in the tutorial checkout. Final weights,
raw source text and third-party code are not duplicated into this scaffold.

## Dependency contract

This scaffold requires the existing tutorial checkout containing
code/research/scaling49.py, run_scaling49.py, code/lab_gpt/my_gpt.py,
code/lab_gpt/train_gpt.py and paper/attention_is_all_you_need.txt. It is not a
standalone vendored distribution. For a standalone release, include legally
reviewed dependencies and notices, and preserve source hashes. See results/source_hashes.json.

requirements.txt records the measured versions. Use an already compatible
Python/PyTorch environment; no installation was tested for this scaffold.
The model runner defaults to CPU unless the bounded grid launcher selects CUDA.

## Exact commands from the tutorial root

CPU-only regeneration of the existing evidence:

```bash
MPLCONFIGDIR="$PWD/runs/49/mpl" OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python code/research/repro_repo_skeleton/scripts/reproduce.py \
  --tutorial-root . --analyze-only --runs runs/49/grid \
  --figure runs/49/skeleton-check.png
```

[expected] To repeat training after checking GPU availability, omit
--analyze-only and use a new --runs directory. The wrapper calls the fixed
12-job launcher, which uses flock and 140-second timeouts per job and refuses
existing output directories. Never overwrite evidence to make a README work.

CPU software checks:

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python -m pytest code/research/test_research_49.py -q \
  -o cache_dir=runs/49/pytest-cache --basetemp=runs/49/pytest-tmp
```

## Interpretation

All points and the descriptive frontier fit are supplied. A selected running
minimum is nonincreasing by definition. The independent comparisons provide
the evidence; the envelope alone does not. There is one training seed, repeated
small-corpus data, horizon-specific scheduling and no seed confidence interval.
The untouched test split was not evaluated. Read runs/49/WRITEUP.md in the
tutorial checkout for the complete short report.

## Licensing and provenance

LICENSE is a draft status notice, not an open-source grant. Proposed choice:
MIT for original code, after authorship and dependency rights are confirmed.
[from docs] https://choosealicense.com/licenses/mit/ describes MIT permissions
and notice requirements. https://choosealicense.com/ explains alternatives.
Third-party code, paper text and Gutenberg text require separate provenance
and applicable notices; do not apply this project's future license to them.

## Reader portfolio action

[expected; not executed] Copy your reviewed artifacts under work/chapters/ch49/
and add one README line: "Chapter 49 — local compute-allocation trend; report,
figure, configs, complete results and critique response linked here."
This assignment wrote its authoring artifacts only under runs/49/.
