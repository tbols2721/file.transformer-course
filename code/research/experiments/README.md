# Researcher-thread experiments

Run from the repository root with the existing CPU environment. These drivers reuse chapter code; they do not download models, use CUDA, or require new packages. Reference artifacts include a results table, full-precision JSON, raw stdout, and environment/source-hash metadata. Use a fresh `--out` directory to preserve earlier evidence. `--smoke` uses the same invariant checks; only Chapter 09 reduces its training budget (120 to 2 updates), so smoke output is not reference evidence. Chapters 03 and 04 execute the original XOR scripts' top-level training, capturing that transcript as `chapter_stdout.txt`.

| Chapter / question | Reference command |
|---|---|
| 02: shift versus scale | `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch02_softmax_controls.py --out work/chapters/ch02` |
| 03: finite differences near ReLU boundaries | `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch03_gradient_probe.py --out work/chapters/ch03` |
| 04: gradient buffer accumulation | `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch04_gradient_accumulation.py --out work/chapters/ch04` |
| 05: BPE recombination versus character coverage | `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch05_bpe_transfer.py --out work/chapters/ch05` |
| 06: value intervention and causal routing | `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch06_value_intervention.py --out work/chapters/ch06` |
| 07: encoder permutation controls | `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch07_position_intervention.py --out work/chapters/ch07` |
| 08: backward audit and missing-scale control | `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch08_backward_audit.py --out work/chapters/ch08` |
| 09: reversal memorization versus held-out generation | `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch09_reversal_generalization.py --out work/chapters/ch09` |

Append `--smoke` to any command and change `--out` to `runs/rt1/smoke/chNN` to keep smoke results separate. To exercise every driver through its CLI parser from pytest (each has a 10-second ceiling):

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/research/test_experiments_rt1.py -q
```

Chapter 05 lacks a Code header; its driver uses the Chapter 14 BPE implementation explicitly referenced by §5.2, including the exact toy corpus and expected merges. Chapter 07 likewise lacks a Code header and uses its named `code/transformer.py`. Chapter 08 invokes the chapter's existing mathematical tests as well as its own negative control. Chapter 09 uses the lab model but deliberately replaces the streaming, variable-length training workload with a fixed length-four batch to isolate fitting versus transfer; it retains BOS/shifted targets/EOS and measures generated exact match, not only teacher-forced loss.

These scripts are small starting points for the reader's modifications. Before changing an intervention, record its prediction and decision criterion; retain unsuccessful arms in the table. `rt1_common.py` only handles local module loading and artifact formatting; experimental logic lives in each chapter driver.

<!-- RT3 chapters 19–26 -->
Run from the repository root with the local venv and four CPU threads. Add `--smoke` for a tiny code check (not a research result); add `--out PATH` to save `raw.txt`, `results.json` and a source/environment manifest. Normal runs need no downloads and complete within minutes. Each driver imports the chapter implementation; Chapter 21 safely extracts its original pure count function.

- Ch19, `lr_sweep`: `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch19_lr_sweep.py --out work/chapters/ch19/my_run`
- Ch20, `head_intervention`: `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch20_head_intervention.py --out work/chapters/ch20/my_run`
- Ch21, `count_audit`: `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch21_count_audit.py --out work/chapters/ch21/my_run`
- Ch22, `saved_memory`: `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch22_saved_memory.py --out work/chapters/ch22/my_run`
- Ch23, `batch_audit`: `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch23_batch_audit.py --out work/chapters/ch23/my_run`
- Ch24, `preference_audit`: `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch24_preference_audit.py --out work/chapters/ch24/my_run`
- Ch25, `window_sweep`: `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch25_window_sweep.py --out work/chapters/ch25/my_run`
- Ch26, `spatial_control`: `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch26_spatial_control.py --out work/chapters/ch26/my_run`

<!-- RT2: chapters 10–18 -->
Run from the repo root with `OMP_NUM_THREADS=4 .venv/bin/python`. All RT2 drivers are offline CPU experiments. `--smoke` reduces the budget and checks mechanics; it does not reproduce the reference claim. `--out` saves raw text, JSON metrics and environment/source hashes. Chapters 11, 17 and 18 load named original definitions with `rt2_common.definitions` to avoid top-level downloads, figure writes or full demos.

- Ch10: `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch10_smoothing.py --out work/chapters/ch10/` (add `--smoke` for the short check).
- Ch11: `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch11_padding.py --out work/chapters/ch11/` (add `--smoke` for the short check).
- Ch12: `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch12_online_softmax.py --out work/chapters/ch12/` (add `--smoke` for the short check).
- Ch13: `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch13_causal_control.py --out work/chapters/ch13/` (add `--smoke` for the short check).
- Ch14: `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch14_bpe_budget.py --out work/chapters/ch14/` (add `--smoke` for the short check).
- Ch15: `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch15_gradient_audit.py --out work/chapters/ch15/` (add `--smoke` for the short check).
- Ch16: `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch16_ngram_sweep.py --out work/chapters/ch16/` (add `--smoke` for the short check).
- Ch17: `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch17_lora_rank.py --out work/chapters/ch17/` (add `--smoke` for the short check).
- Ch18: `OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch18_warmup_sweep.py --out work/chapters/ch18/` (add `--smoke` for the short check).

<!-- RT6: chapters 37, 39–46 -->
## RT6: capstone and advanced contracts

The earlier CPU-only statements describe the earlier retrofit groups. RT6 has **two optional CUDA drivers (37 and 40)**; their reference measurements used the Spark GPU under the shared lock. Other RT6 references and every `--smoke` check use CPU. Run from the repository root with the existing `.venv`; no downloads or installation are needed here. Choose a fresh output directory, since existing `results.json` is never overwritten. A driver saves `raw.txt`, `results.json`, `environment.json` (host, versions, source hashes) and captured original-program stdout in `upstream.txt`.

Chapter 37 needs the repository paper text. The full Chapter 41 probe needs `runs/41/layer.pt`; the full Chapter 42 reanalysis needs exactly one `samples_arc_easy*.jsonl` under `runs/42/arc_easy/`. These inputs already existed on this host and their hashes are recorded. Complete the respective chapter first if absent; the smoke fixtures need neither archive. The other drivers construct their own bounded inputs. Smoke reduces shapes, updates, prefixes or bootstrap draws; it checks mechanics and is not reference research evidence.

- Ch37: `OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 flock ~/file.transformer/.gpu.lock timeout 300 .venv/bin/python code/research/experiments/ch37_lr_rehearsal.py --device cuda --out work/chapters/ch37/repeat01`
- Ch39: `OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/research/experiments/ch39_shard_sampling.py --out work/chapters/ch39/repeat01`
- Ch40: `OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 flock ~/file.transformer/.gpu.lock timeout 300 .venv/bin/python code/research/experiments/ch40_precision_replay.py --device cuda --out work/chapters/ch40/repeat01`
- Ch41: `OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/research/experiments/ch41_calibration_shift.py --out work/chapters/ch41/repeat01`
- Ch42: `OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/research/experiments/ch42_paired_protocol.py --out work/chapters/ch42/repeat01`
- Ch43: `OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/research/experiments/ch43_kl_tradeoff.py --out work/chapters/ch43/repeat01`
- Ch44: `OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/research/experiments/ch44_resume_intervention.py --out work/chapters/ch44/repeat01`
- Ch45: `OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/research/experiments/ch45_cache_contract.py --out work/chapters/ch45/repeat01`
- Ch46: `OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/research/experiments/ch46_completion_contract.py --out work/chapters/ch46/repeat01`

For a CPU smoke run, omit `--device cuda`, set `CUDA_VISIBLE_DEVICES=''`, and add `--smoke --out runs/rt6/smoke/chNN` with a fresh destination. Each driver also exposes `main(argv)` for the import-based tests. To keep Python/pytest scratch files inside RT6's scope:

```bash
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export PYTEST_ADDOPTS='-p no:cacheprovider --basetemp runs/rt6/pytest-tmp'
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/research/test_experiments_rt6.py -q
```

Each smoke case has a ten-second assertion. CUDA experiments must retain the lock and 300-second timeout; CPU defaults do not silently promote to GPU. See `runs/rt6/REPORT.md` for actual outputs, insertion lines, budget accounting and preserved failed attempts. Reader logs, abstracts and recordings remain exercises; author measurements do not claim those exercises are complete.
