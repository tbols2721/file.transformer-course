# Lab inputs for Chapters 27, 27b and 28b

These files were written during the chapters' authoring runs and lived only in the author's Spark run directories (`~/file.transformer/runs/...`, which `sync.sh` does not copy). They were pulled read-only on 2026-10-06 so a reader can run the labs from a fresh clone. Run everything from the repository root.

| File | Origin on the author's Spark | sha256 of the original | Used in |
|---|---|---|---|
| `train.log` | `runs/ch27/train.log` (the §27.6 `remote_run.sh` run, 2026-10-06 11:10–11:11) | `b8038b13…f0bfb3e2` | §27.2 text-tool toolbox: `mkdir -p work/chapters/ch27 && cp -n code/nvidia/lab/train.log work/chapters/ch27/` |
| `nc-source.txt` | `runs/27b/nc-source.txt` | `0663d6b3…d0a6c00e` | §27b.3 `nc` copy: `mkdir -p work/chapters/ch27b && cp -n code/nvidia/lab/nc-source.txt work/chapters/ch27b/` |
| `http_demo.py` | `runs/27b/http_demo.py` | `2f5d90f7…01b5f696` | §27b.3 `curl` lab (loopback port 8274) |
| `local_transfer.py` | `runs/27b/local_transfer.py` | `5ab91d92…9e2752fb` | §27b.6 local copy timings; writes `work/chapters/ch27b`, `RUNS_DIR` names another folder |
| `loader_probe.py` | `runs/28b/loader_probe.py` | `76dc5e4e…61dd60b8` | §28b.6 which CUDA libraries the process maps |
| `download_tools.py` | `runs/28b/download_tools.py` | `3b61593d…8d2dcc33` | §28b.6 checksum-verified tool downloads; writes `work/chapters/ch28b`, `RUNS_DIR` names another folder |

`train.log` and `nc-source.txt` are byte-identical to the originals (their chapter outputs, such as `wc -l` and `sha256sum`, depend on that). The Python files carry a provenance header; `local_transfer.py` and `download_tools.py` write to the reader's lesson folder (`work/chapters/ch27b`, `work/chapters/ch28b`) and take a `RUNS_DIR` override; the author's originals wrote `runs/27b` and `runs/28b`.

The historical `service_demo.py`, `gpu_checks.py`, and `pyspy_demo.py` are copied from the Chapter 28b archive with provenance headers. They retain the original host paths; `service_demo.py` and `gpu_checks.py` now write their output to `work/chapters/ch28b` (`RUNS_DIR` names another folder), while `pyspy_demo.py` still reads and writes `runs/28b/`. Inspect and adapt a copy before a reader run. They were not executed during CPU integration.
