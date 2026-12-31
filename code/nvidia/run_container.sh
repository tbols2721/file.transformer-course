#!/usr/bin/env bash
# run_container.sh -- start the NGC PyTorch container for this tutorial on the DGX Spark.
#
# Chapter 30.6 explains every flag. Examples (run from anywhere on the Spark):
#
#   bash ~/file.transformer/code/nvidia/run_container.sh                # bash inside the container
#   bash ~/file.transformer/code/nvidia/run_container.sh --dry-run      # print the docker command only
#   bash ~/file.transformer/code/nvidia/run_container.sh --jupyter      # JupyterLab on 127.0.0.1:8888
#   bash ~/file.transformer/code/nvidia/run_container.sh --user -- python -m pytest code/test_transformer.py -q
#
# Environment overrides (all optional):
#   IMAGE         image to run          (default nvcr.io/nvidia/pytorch:26.09-py3)
#   REPO          host path of the repo (default ~/file.transformer) -> /workspace
#   HF_CACHE      host Hugging Face cache (default ~/.cache/huggingface) -> /hf_cache
#   JUPYTER_PORT  host port for Jupyter  (default 8888; bound to 127.0.0.1 only)
#   SHM           if set (e.g. 16g) use --shm-size=$SHM instead of --ipc=host
#   GPUS          value for --gpus      (default all; "" = no GPU)
#   NAME          container name        (default tutorial)
set -euo pipefail

IMAGE="${IMAGE:-nvcr.io/nvidia/pytorch:26.09-py3}"
REPO="${REPO:-$HOME/file.transformer}"
HF_CACHE="${HF_CACHE:-$HOME/.cache/huggingface}"
JUPYTER_PORT="${JUPYTER_PORT:-8888}"
SHM="${SHM:-}"
GPUS="${GPUS-all}"
NAME="${NAME:-tutorial}"

DRY_RUN=0
AS_USER=0
MODE=shell

usage() {
    sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run)  DRY_RUN=1 ;;
        --user)     AS_USER=1 ;;
        --jupyter)  MODE=jupyter ;;
        --no-gpu)   GPUS="" ;;
        --image)    IMAGE="$2"; shift ;;
        --port)     JUPYTER_PORT="$2"; shift ;;
        --shm-size) SHM="$2"; shift ;;
        -h|--help)  usage; exit 0 ;;
        --)         shift; MODE=cmd; break ;;
        *)          echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

# Create the cache dir as *you* first; if Docker creates a missing bind-mount
# source, it is owned by root (Chapter 30.9).
[[ $DRY_RUN -eq 1 ]] || mkdir -p "$HF_CACHE"

cmd=(docker run --rm --name "$NAME")

# A pseudo-TTY only when we actually have a terminal (pytest/cron have none).
if [[ -t 0 ]]; then cmd+=(-it); fi

# --- GPU access: Docker's --gpus flag -> NVIDIA Container Toolkit (CDI on this box)
if [[ -n "$GPUS" ]]; then cmd+=(--gpus "$GPUS"); fi

# --- shared memory for DataLoader workers: whole host IPC namespace, or a fixed /dev/shm
if [[ -n "$SHM" ]]; then cmd+=(--shm-size "$SHM"); else cmd+=(--ipc=host); fi

# --- limits NVIDIA's framework-container docs recommend (pinned memory, big stacks)
cmd+=(--ulimit memlock=-1 --ulimit stack=67108864)

# --- bind mounts: the repo (read-write) and the Hugging Face cache
cmd+=(-v "$REPO:/workspace" -w /workspace)
cmd+=(-v "$HF_CACHE:/hf_cache" -e HF_HOME=/hf_cache)

# --- Jupyter port, published on the Spark's loopback only; reach it via ssh -L (Chapter 27)
cmd+=(-p "127.0.0.1:${JUPYTER_PORT}:8888")

# --- environment: keep CPU threads modest on the 20-core Spark, pass the lock dir
cmd+=(-e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false)

# --- run as your uid:gid so files you create are yours (HOME must be writable)
if [[ $AS_USER -eq 1 ]]; then cmd+=(--user "$(id -u):$(id -g)" -e HOME=/tmp); fi

cmd+=("$IMAGE")

case "$MODE" in
    shell)   cmd+=(bash) ;;
    jupyter) cmd+=(jupyter lab --ip 0.0.0.0 --port 8888 --no-browser --notebook-dir /workspace) ;;
    cmd)     cmd+=("$@") ;;
esac

if [[ $DRY_RUN -eq 1 ]]; then
    printf '%q ' "${cmd[@]}"; echo
    exit 0
fi
exec "${cmd[@]}"
