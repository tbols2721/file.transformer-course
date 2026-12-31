# Chapter 57: bounded Nemotron deployment lab

Run from `~/file.transformer` on the DGX Spark. No package installation or new weights are needed. The target, DSpark draft and ARM64 vLLM image are pinned in `start_nemotron.sh`. The GPU lifecycle always holds `.gpu.lock`, uses a 600-second timeout, publishes only `127.0.0.1:8020`, reserves 0.50 of device memory, and stops/removes its labeled container on exit. No daemon is installed.

## CPU verification

```bash
# Anywhere (laptop or Spark), no GPU, no weights:
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/nemotron -q -p no:cacheprovider
# On the Spark only (reads headers of the weights in ~/data/models; CPU, no GPU):
OMP_NUM_THREADS=4 .venv/bin/python code/nemotron/inspect_checkpoint.py   # -> work/chapters/ch57/checkpoint.json
# Re-derives the reference tables from runs/57/{dspark-01,none-01,dspark-followup}:
OMP_NUM_THREADS=4 .venv/bin/python code/nemotron/summarize.py            # -> work/chapters/ch57/summary.json
```

The inspector reads headers and index mappings, not GPU tensors. It also reports each model's quantization: as declared by `config.json` or `hf_quant_config.json`, or `not exposed` when neither declares it, plus what the tensor dtypes show (NVFP4 packing: U8 values, F8_E4M3 per-16 scales, F32 global scale). The reference `runs/57/checkpoint.json` predates this report and shows the draft's `quant_groups` as empty; its headers show 20 NVFP4-packed and 52 BF16 weights, and the vLLM log names the draft W4A16_NVFP4. What the draft's config files declare is unverified until you rerun the inspector on the Spark. Neither script writes `runs/57/` unless you pass `--out runs/57/...`. `summarize.py --out runs/57/summary.json --labels dspark-followup,none-01,dspark-01` reproduces the committed `runs/57/summary.json` byte for byte (the label order sets the key order of `lifecycle_seconds`; the default order gives the same content). For your own runs: `summarize.py --runs-dir work/chapters/ch57/runs --labels my-none-01,my-dspark-01 --out work/chapters/ch57/my-summary.json`.

## Preparation

The launcher mounts `CACHE_DIR` (default `runs/57/cache/`, Git-ignored, writable) so chapter runs never write into your everyday cache. The reference runs seeded it once from that cache:

```bash
# Only when runs/57/cache does not already exist:
cp -a --reflink=auto ~/data/runtimes/nemotron35-lightning-cache runs/57/cache
```

The full lab uses `runs/57/rag/text/`, a Git-ignored copy of the tracked `runs/59/library/rag_index/text/`. If it is missing, recreate it with `mkdir -p runs/57/rag && cp -a runs/59/library/rag_index/text runs/57/rag/text`. It reuses Chapter 35's chunker/BM25 implementation. It does not load or download an embedding model. Local arithmetic task data and YAML are under `runs/57/tasks/`. Keep the working directory at the repository root for the custom-command examples.

## Full bounded sessions

These host environment values were verified for UID 1000 on this Spark. Verify the actual user bus on another host. Each run writes to `$RUN_ROOT/<label>/`. `RUN_ROOT` defaults to `work/chapters/ch57/runs`; the reference evidence in `runs/57/` was produced with `RUN_ROOT=runs/57`. Relative values resolve against the repository root, and the script refuses an existing label. Check where a run will go, without locking or starting anything, with `bash code/nemotron/start_nemotron.sh --print-paths 32k dspark my-dspark`. Matplotlib and Hugging Face caches go beside the run directories (`$RUN_ROOT/matplotlib`, `$RUN_ROOT/hf-cache`). If another job holds `.gpu.lock`, the script waits silently; the 600-second timeout starts only once the lock is acquired.

```bash
OMP_NUM_THREADS=4 XDG_RUNTIME_DIR=/run/user/1000 \
DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus \
bash code/nemotron/start_nemotron.sh 32k dspark my-dspark

OMP_NUM_THREADS=4 XDG_RUNTIME_DIR=/run/user/1000 \
DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus \
bash code/nemotron/start_nemotron.sh 32k none my-baseline
```

Do not add a second `flock` around this wrapper or call its internal `--locked` entry point yourself. It holds the lock across server startup, all requests and cleanup. A foreground command can replace the full lab after the third argument:

```bash
# With the verified host environment above:
bash code/nemotron/start_nemotron.sh 32k dspark my-chat \
  .venv/bin/python code/nemotron/nemotron_client.py --think --max-tokens 768 \
  'A box has 3 rows of 7 marbles; four are removed. How many remain?'
```

The optional `256k` preset exists but was not executed in this chapter. The publisher's 1M capacity is unverified here. Interactive chat supports `/clear`, `/quit`, and `/exit`; reasoning prints on stderr. The enclosing session still expires at its deadline.

## Files and responsibilities

| File | Responsibility |
|---|---|
| `start_nemotron.sh` | Preflight, immutable image selection, lock, timeout, readiness, owned requests, cleanup |
| `stop.sh` | Label-checked stop, log preservation and removal of `ch57-nemotron` only |
| `nemotron_client.py` | Parameterized HTTP client, complete SSE parsing and terminal history |
| `validate_nemotron.py` | Seven functional checks; optional saved required-tool failure probe |
| `bench_nemotron.py` | Exact archived three prompts, fixed sampler/token budget, complete-stream timing |
| `lab.py` | Orchestrates checks, chat, benchmark, Ch35 RAG/calculator, Ch42 judge and harness |
| `extras.py` | Targeted retrieval/citation follow-up and timed decode-power probe |
| `inspect_checkpoint.py` | Tensor-header inventory, quantization report, logical weight and cache arithmetic (`--out`) |
| `summarize.py` | Derives results from named run directories (`--runs-dir`, `--labels`, `--out`) |
| `test_nemotron.py` | CPU fixtures for shell syntax, launcher path resolution, SSE completion, tools, measurement validation, summary reproduction, quantization inference and arithmetic |

To invoke validator/benchmark against a server already owned by a locked lifecycle (pass them as the launcher's client command, as in the chat example above, wrapping both in `bash -c '…'`, so they run while the server is up):

```bash
.venv/bin/python code/nemotron/validate_nemotron.py \
  --url http://127.0.0.1:8020 --out work/chapters/ch57/my-validation \
  --context 32768 --long-tokens 20500 --probe-required
.venv/bin/python code/nemotron/bench_nemotron.py \
  --url http://127.0.0.1:8020 --mode dspark --out work/chapters/ch57/my-bench.json
```

`--mode` labels an already-running mode; it does not reconfigure the server. The validator saves the known failing unconstrained required-tool diagnostic without turning the supported seven-check suite into a false failure. Other functional failures return nonzero. Throughput accepts an intentional `length` finish only when usage proves the exact output budget; functional tool/JSON/recall checks reject truncation.

Emergency cleanup, after confirming the chapter owns the container (logs go to `work/chapters/ch57/runs/manual-stop-<timestamp>/` unless `REPORT_DIR` is set):

```bash
bash code/nemotron/stop.sh
docker ps -a
```

The normal wrapper invokes that helper automatically. The chapter never modifies the original scripts under `research_notes/`, your everyday weights and cache, or installed Codex/client settings. See [the chapter](../../tutorial/57_nemotron.md) and report (local/historical artifact omitted) for measured results and limitations.
