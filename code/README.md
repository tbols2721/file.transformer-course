# code/ — how to run the tests (CPU anywhere; GPU on the Spark, under the lock)

Every chapter ships code and tests. Two rules keep them safe on a shared machine:

1. **The default suite is CPU-only and runs anywhere:**
   ```bash
   OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/ -q
   ```
   On a machine without CUDA (your laptop), GPU-only cases report as *skipped*; that is expected, not a failure.

2. **On the DGX Spark, anything that may touch the GPU goes through the lock**, so you never collide with another job (yours, an agent's, a long run):
   ```bash
   flock ~/file.transformer/.gpu.lock timeout 1500 \
     .venv/bin/python -m pytest code/ -q
   ```
   `flock` waits for the lock, `timeout` is the safety net; the order (`flock` outside `timeout`) matters — see Chapter 28c §28c.14.4.

3. **Opt-in GPU tests.** A few suites have GPU cases that are *off by default* even on the Spark, so that `pytest` never grabs the GPU unannounced. Turn them on with an environment variable for that one command:

   | Suite | Variable | What it runs |
   |---|---|---|
   | `code/nn/` (NN foundations course) | `NN1_GPU_TEST=1 NN2_GPU_TEST=1 NN3_GPU_TEST=1` | short GPU training smokes (≈2 s) |
   | `code/nvidia/test_triton_kernels.py` (Chapter 31) | none — runs real kernels automatically when CUDA is present, the CPU interpreter otherwise | Triton add/softmax/attention |
   | `code/evals/suite/` (Chapter 62) | `CH62_GPU=1` (GPU cases) and `CH62_SPARK=1` (needs host `example-gpu-host` and the WMT14 data) | CUDA replay of the goldens, CUDA training floor, local WMT14 schema |
   | everything else | none — CPU paths only | — |

   The full, GPU-inclusive run on the Spark is therefore:
   ```bash
   NN1_GPU_TEST=1 NN2_GPU_TEST=1 NN3_GPU_TEST=1 CH62_GPU=1 CH62_SPARK=1 OMP_NUM_THREADS=4 \
   flock ~/file.transformer/.gpu.lock timeout 1500 \
     .venv/bin/python -m pytest code/ -q -rs
   ```
   `-rs` prints the reason for every skip, so you can see which cases are environment gates (no CUDA, no tmux, no shellcheck binary) rather than failures.

4. **Markers and the Chapter 62 suite.** The root `pytest.ini` registers every marker used under `code/` and turns on `--strict-markers`, so a misspelled marker is a collection error. Register a new marker there before using it. It also sets `testpaths = code`; it does not force `-p no:cacheprovider` (add it yourself when you want no `.pytest_cache`).

   | Marker | Meaning |
   |---|---|
   | `unit`, `property` | component contract; generated-input or metamorphic relation |
   | `regression` | saved goldens, checkpoint replay, real resume |
   | `training`, `data`, `contract`, `eval` | bounded training; data schema/windows/leakage; HTTP contracts; scorers and the baseline gate |
   | `gpu`, `spark` | skipped unless `CH62_GPU=1` / `CH62_SPARK=1` (Chapter 62 suite) |
   | `slow` | explicitly selected long workload (Chapter 60 examples) |

   Select a tier with `-m`, e.g. `OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/evals/suite -q -m "unit or property"`. Chapter 62 entry points, from the repository root:
   ```bash
   OMP_NUM_THREADS=4 make test eval-smoke          # suite + coverage + JUnit + tiny-model eval gate -> work/chapters/ch62/ci/
   OMP_NUM_THREADS=4 make test-fast                # unit, property and eval markers only
   bash code/evals/suite/spark_job.sh              # on the Spark: sets CH62_GPU=1 CH62_SPARK=1, takes flock ~/file.transformer/.gpu.lock itself, timeout 480; do not wrap it in another flock
   ```
   Golden replay is exact only on the machine that generated the goldens; elsewhere it uses the manifest tolerance, and every measured machine is recorded in `code/evals/suite/goldens/replay_measurements.json` (Chapter 62 §62.4).

5. **Course drill sets** (`code/day0/bash/drills`, `code/day0/linux/drills`, `code/cs/drills*`) have their own runners (`./drill.sh N`, `--check`, `--solution`); their pytest files check every solution. A few Linux/bash drills assume the Spark (hostname, `nvidia-smi`, `tmux`) and skip or fail elsewhere — run those on the Spark.

Where the chapters tell you to run tests ("Run it" sections, the ✅ blocks, the capstone), this file is the contract they refer to. Reference results are kept under `runs/gpu_tests/` (full suite on the Spark, dated).

`code/research/phd/` (the PhD research primer and five-part course, including Part 5's `cite_tool.py`) has 129 CPU-only, offline tests that finish in under a second: `OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/research/phd -q -p no:cacheprovider`.

Further course suites, all CPU-only and offline (counts and times measured 2026-10-06 on the x86 laptop):

- `code/writing/` (Writing course, parts 1–3: prose linter, paper, submission and figure checkers, drills): 82 tests, about 2 s — `OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/writing -q -p no:cacheprovider`.
- `code/reading/test_explainers_09.py` (research-craft explainers) and `code/reading/test_courses.py` (outside-courses manifest and guide): 61 tests, under a second (including the ten Theme E essay cases). `code/reading/test_cited.py` (4 tests) checks the cited-in-chapters shelf's manifest, index and extraction map (`paper/10_cited_in_chapters/`).
- `code/day0/test_courses_a.py`, `test_courses_b.py`, `test_courses_c.py` (the `courses/<slug>/` mirrors: layout, licence and provenance, MAPs, local links, download manifests): 119 tests, about 3 s.
- `code/day0/test_missing_semester.py` (the self-contained Missing Semester folder: exercises, local solutions, drills): 280 tests, about 17 s.
- `code/day0/test_pattis.py`: 190 collected cases (185 passed, 5 expected failures for missing source material and sheet quotas) for UCI mirrored notes, worked assessments and original practice; `code/day0/test_cs61a.py`: 9 tests for the published CS 61A mirror and worked solutions.
- `code/day0/test_karpathy.py`: 55 tests for per-lecture companions and checked assets; `code/day0/test_karpathy_repos.py`: 18 tests for repository courses and essay provenance (also run `code/reading/test_explainers_09.py` for Theme E coverage).

- `code/day0/git/test_git_course.py`: 38 offline tests (drill scenarios in temp repos, `repo_audit.py` on a fixture, the course contract, the CI example parses) — `OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/day0/git -q -p no:cacheprovider`; the `gh` live lifecycle is a separate opt-in script, not part of pytest.
- `code/nvidia/test_whisper_transcribe.py`: 16 CPU/offline tests for the lecture transcription pipeline — `OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/nvidia/test_whisper_transcribe.py -q -p no:cacheprovider`.

**On a fresh clone** every gitignored file is absent: course PDFs, images and other binaries over 100 KB under `courses/`, the Missing Semester history bundle, the UCI raw mirrors, paper PDFs, `prereq/textbook/`, `*.pt` checkpoints and model caches. The suite still passes; the tests that need those files **skip**, and `-rs` prints what to run:

| Skip reason names | Restore with |
|---|---|
| `courses/<slug>/…` PDFs, images, `assets/` (course-shelf tests in `code/day0/`) | `bash courses/<slug>/fetch.sh`; binaries over 100 KB come from the source commit that folder's README names |
| `courses/missing_semester/assets/course-history.bundle` (20 replays and drills) | `bash courses/missing_semester/fetch.sh` |
| `courses/pattis_uci/mirror/`, `courses/thornton_uci/mirror/` | `bash courses/uci_mirror.sh` |
| `runs/47/…/last.pt`, `runs/48/…/ckpt/last.pt` | only the checkout that ran those references has them; your own run under `--out` writes its own |
| `gpt2 is not in the local HF cache` | run `code/01_first_taste.py generate` once online |

A link to a missing file that git would track still **fails** (`code/day0/course_assets.py` tells the two apart with `git check-ignore`). Environment gates also skip: no CUDA, no `tmux`, no pinned `shellcheck`. Measured on a fresh clone (2026-12-08, Python 3.13, torch 2.15 CPU): 0 failures; the touched course and research files gave 1045 passed, 84 skipped, 3 xfailed.

The link gate behaves the same way: `code/research/check_links.py` lists gitignored targets with their refill command and fails only on truly missing ones (`--strict` fails on any absence). It also checks every Markdown file under `prereq/`, in lines that begin with `prereq:`; a link into `prereq/staging/` or `prereq/verification/`, which were not imported, is counted and does not fail. `make gates` runs all four repository gates; `make venv` documents the CPU-torch install.

Tests never write into the tracked tree or under `work/`: build products, drill workspaces, lock files and Matplotlib caches go to temporary directories (the bash course honours `BASH_COURSE_OUT`; the dotfile installer honours `SPARK_DOTFILES_BACKUP`; `tunnel.sh` honours `RUNS_DIR`). A reader's own run still saves where the lesson says.

`code/nemotron/` has 17 CPU-only tests; its GPU launcher runs only by hand under the shared lock. The full CPU suite takes about three minutes, depending on host load. Every package the CPU suite imports is listed in `requirements.txt`; Spark-only packages are listed there as comments.

## Recover inputs from an existing local checkout

Offline input recovery (not included in public edition) checks and copies a bounded set of original checkpoints and paper PDFs from an explicitly selected local `file.transformer` directory. It verifies size/SHA-256, preserves existing files, and performs no downloads or training. Its scope, provenance limits, commands and unrecoverable-input requirements are documented there. It does not make socket-dependent tests runnable in a restricted environment or supply every omitted course asset.

## Reader work

Your outputs belong in `work/`. Start a chapter with `OMP_NUM_THREADS=4 .venv/bin/python code/research/start.py ch07`. Keep modified script copies in `work/chapters/ch07/code/`, notes and logs beside them, plots in `figures/`, and notebooks in `notebooks/`. Author evidence stays in `runs/`; guarded tools refuse every output below that tree. See the work guide (local/historical artifact omitted).
