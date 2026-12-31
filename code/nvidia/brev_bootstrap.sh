#!/usr/bin/env bash
# brev_bootstrap.sh -- bring this tutorial up on a FRESH NVIDIA Brev instance. Chapter 34.
#
# Runs ON the instance (after `brev shell <name>` or `ssh <name>`), never on the Spark.
# Its index rule mirrors the worker that ran on a Lambda H100 SXM5 (driver 570 / CUDA 12.8 -> torch 2.11.0+cu128)
# on 2026-10-06 (runs/brev/h100_session.sh on the Spark); this script itself was only dry-run (on the Spark).
# It is the Brev counterpart of code/nvidia/setup_spark.sh (Chapter 29): same idea, two
# differences. (1) The instance is x86_64, so PyTorch comes from the CUDA wheel index matching the driver
# (step 2) as an x86_64 wheel, never copied from the Spark's aarch64 venv. (2) In Brev's "container" mode
# (an NGC PyTorch image) the container already has a CUDA PyTorch; then we keep it and install
# only the tutorial's extras, pinned so pip cannot replace it (same trick as code/nvidia/Dockerfile).
#
# What it does, in order (every step is safe to re-run):
#   0. print the facts: architecture, CPU, RAM, disk, GPU (nvidia-smi), container or VM
#   1. find the repo (synced from the Spark with brev_sync.sh, or `--git URL` to clone)
#   2. pick the Python: `container` (image's torch) or `venv` (uv + CUDA wheels; the index is chosen
#      from the driver's CUDA version in nvidia-smi: 13.x -> cu130, 12.8 -> cu128, 12.6 -> cu126)
#   3. install the tutorial's requirements
#   4. verify: torch sees the GPU; code/nvidia/check_gpu.py; optional bench_matmul.py
#   5. write <repo>/.brev_env.sh (HF_HOME on the persistent disk, PATH, venv) and a runs/ dir
#
# Usage (on the instance):
#   bash ~/workspace/file.transformer/code/nvidia/brev_bootstrap.sh            # auto-detect everything
#   bash brev_bootstrap.sh --dry-run                                             # print, change nothing
#   bash brev_bootstrap.sh --git https://github.com/<you>/file.transformer.git  # clone instead of rsync
#   bash brev_bootstrap.sh --mode venv|container                                # force the Python choice
#   bash brev_bootstrap.sh --bench                                               # also run bench_matmul.py
#   bash brev_bootstrap.sh --dir /some/other/path                               # repo location
#
# Environment: BREV_DIR (default $HOME/workspace/file.transformer: /home/ubuntu/workspace is the
# directory Brev keeps across stop/start [docs: GPU Instances, "Data persistence"]).
# No sudo, no apt. Nothing outside the repo directory except uv itself (~/.local/bin) and its cache.
set -euo pipefail

# ---- options -----------------------------------------------------------------
DRY_RUN=0
GIT_URL=""
MODE="auto"                 # auto | venv | container
BENCH=0
DIR="${BREV_DIR:-$HOME/workspace/file.transformer}"
PYTHON_VERSION="3.12"
INDEX_URL=""                # empty = pick from the driver's CUDA version (see step 2); --index-url overrides
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)   DRY_RUN=1 ;;
    --git)       GIT_URL="$2"; shift ;;
    --dir)       DIR="$2"; shift ;;
    --mode)      MODE="$2"; shift ;;
    --bench)     BENCH=1 ;;
    --python)    PYTHON_VERSION="$2"; shift ;;
    --index-url) INDEX_URL="$2"; shift ;;
    -h|--help)   sed -n '2,31p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
case "$MODE" in auto|venv|container) ;; *) echo "--mode must be auto, venv or container" >&2; exit 2 ;; esac

run() {                       # print the command; run it unless --dry-run
  echo "+ $*"
  [[ $DRY_RUN -eq 1 ]] || "$@"
}
run_resolver() {              # pip/uv with their own --dry-run: they resolve and print, install nothing
  echo "+ $*"
  "$@"
}
say() { echo; echo "== $*"; }

# ---- 0. facts ------------------------------------------------------------------
say "0. this machine ($( [[ $DRY_RUN -eq 1 ]] && echo 'DRY RUN: nothing will be changed' || echo 'live' ))"
ARCH="$(uname -m)"
echo "host      $(hostname)   user $(whoami)   arch $ARCH   kernel $(uname -r)"
echo "cpu       $(nproc) cores"
free -g 2>/dev/null | awk 'NR==2 {printf "ram       %s GB total, %s GB free\n", $2, $7}' || true
df -h "$HOME" 2>/dev/null | awk 'NR==2 {printf "disk      %s total, %s free on %s (%s)\n", $2, $4, $6, $1}' || true
IN_CONTAINER=0
# /.dockerenv exists in every Docker container; NGC images also export NVIDIA_PYTORCH_VERSION.
# (/opt/nvidia is NOT a sign: DGX OS has it on the host too.)
if [[ -f /.dockerenv || -n "${NVIDIA_PYTORCH_VERSION:-}" ]] || grep -qE 'docker|containerd' /proc/1/cgroup 2>/dev/null; then
  IN_CONTAINER=1
  echo "where     inside a container (NVIDIA_PYTORCH_VERSION=${NVIDIA_PYTORCH_VERSION:-unset})"
else
  echo "where     a VM or bare host (no /.dockerenv, no NVIDIA_PYTORCH_VERSION)"
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader 2>/dev/null \
    | awk -F', ' '{printf "gpu       %s, %s, driver %s, compute capability %s\n", $1, $2, $3, $4}' \
    || echo "gpu       nvidia-smi present but failed (driver not loaded?)"
else
  echo "gpu       nvidia-smi NOT found: a VM without the driver, or a container without --gpus"
fi
if [[ "$ARCH" == "aarch64" ]]; then
  echo "NOTE: aarch64. This is a Spark-like machine, not an x86 Brev instance; setup_spark.sh (Chapter 29) is the right script."
fi

# ---- 1. the repo ---------------------------------------------------------------------
say "1. repo at $DIR"
if [[ -f "$DIR/requirements.txt" && -d "$DIR/code" ]]; then
  echo "found (requirements.txt and code/ present)"
elif [[ -n "$GIT_URL" ]]; then
  run mkdir -p "$(dirname "$DIR")"
  run git clone "$GIT_URL" "$DIR"
else
  cat <<EOF
not found. Either clone it:      bash $0 --git <url>
or, from the Spark or laptop:    code/nvidia/brev_sync.sh push <instance> --data
(brev_sync.sh rsyncs the repo without .venv, then the prepared WMT14 data; Chapter 34.6)
EOF
  [[ $DRY_RUN -eq 1 ]] && echo "(dry run: continuing as if it were there)" || exit 1
fi
[[ $DRY_RUN -eq 1 && ! -d "$DIR" ]] && DIR="$PWD"      # dry run on a bare machine: stay put
cd "$DIR" 2>/dev/null || true

# ---- 2. which Python ------------------------------------------------------------------
say "2. Python"
CONTAINER_TORCH=0
if python3 -c "import torch" >/dev/null 2>&1 && [[ $IN_CONTAINER -eq 1 ]]; then CONTAINER_TORCH=1; fi
if [[ "$MODE" == "auto" ]]; then
  if [[ $CONTAINER_TORCH -eq 1 ]]; then MODE="container"; else MODE="venv"; fi
fi
echo "mode      $MODE  (container torch importable: $CONTAINER_TORCH)"

if [[ "$MODE" == "container" ]]; then
  # The NGC image's torch is built for this CUDA and this GPU; keep it. A constraints file pins
  # torch/torchvision to the installed versions so `pip install -r requirements.txt` cannot swap
  # them for PyPI's build (code/nvidia/Dockerfile does the same at build time).
  PY=python3
  CONSTRAINTS="/tmp/brev_torch_constraints.txt"
  echo "+ pip freeze | grep -iE '^(torch|torchvision)==' > $CONSTRAINTS"
  $PY -m pip freeze 2>/dev/null | grep -iE '^(torch|torchvision)==' > "$CONSTRAINTS" || true
  cat "$CONSTRAINTS"
  PIP=("$PY" -m pip install --no-cache-dir -c "$CONSTRAINTS")
  [[ $DRY_RUN -eq 1 ]] && PIP+=(--dry-run)
  say "3. tutorial requirements (PyPI, torch pinned)"
  run_resolver "${PIP[@]}" -r requirements.txt
else
  # VM mode: uv + a project venv, exactly as Chapter 29 did on the Spark, but the wheel the index
  # serves is cp312-manylinux_2_28_x86_64 this time. --index-url replaces PyPI for that command,
  # so the resolver cannot fall back to a CPU wheel.
  export PATH="$HOME/.local/bin:$PATH"
  if ! command -v uv >/dev/null 2>&1; then
    echo "uv not found; installing into ~/.local/bin (no sudo)"
    run bash -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'
    export PATH="$HOME/.local/bin:$PATH"
  fi
  command -v uv >/dev/null 2>&1 && echo "uv        $(command -v uv) ($(uv --version 2>/dev/null))"
  # The wheel's CUDA runtime must not be newer than the driver (Chapter 29.2). Cloud images lag:
  # tutorial-h100 (Lambda, 2026-10-06) had driver 570 = CUDA 12.8, where a cu130 wheel does not load.
  # So read "CUDA Version" from nvidia-smi and choose the index from it, unless --index-url was given.
  if [[ -z "$INDEX_URL" ]]; then
    DRIVER_CUDA="$( (nvidia-smi 2>/dev/null || true) | sed -n 's/.*CUDA Version: \([0-9]*\.[0-9]*\).*/\1/p' | head -1)"
    case "${DRIVER_CUDA:-none}" in
      13.*)        INDEX_URL="https://download.pytorch.org/whl/cu130" ;;
      12.8|12.9)   INDEX_URL="https://download.pytorch.org/whl/cu128" ;;
      12.6|12.7)   INDEX_URL="https://download.pytorch.org/whl/cu126" ;;
      12.*)        INDEX_URL="https://download.pytorch.org/whl/cu126"; echo "WARNING: driver CUDA $DRIVER_CUDA is old; cu126 may still fail to load" ;;
      *)           INDEX_URL="https://download.pytorch.org/whl/cu130"; echo "WARNING: no nvidia-smi CUDA version found; defaulting to cu130" ;;
    esac
    echo "driver    CUDA ${DRIVER_CUDA:-?} -> torch index $INDEX_URL"
  fi
  if [[ -x .venv/bin/python ]]; then
    if [[ "$(.venv/bin/python -c 'import platform; print(platform.machine())' 2>/dev/null)" != "$ARCH" ]]; then
      echo "ERROR: .venv was built for another architecture (copied from the Spark?). Remove it: rm -rf .venv" >&2
      [[ $DRY_RUN -eq 1 ]] || exit 1
    fi
    echo ".venv     exists: $(.venv/bin/python --version) (kept)"
  else
    run uv venv .venv --python "$PYTHON_VERSION" --seed
  fi
  PY=".venv/bin/python"
  UV_PIP=(uv pip install --python "$PY")
  [[ $DRY_RUN -eq 1 ]] && UV_PIP+=(--dry-run)
  say "3. PyTorch ($ARCH, $INDEX_URL) and the tutorial requirements"
  if [[ -x "$PY" ]]; then
    run_resolver "${UV_PIP[@]}" torch torchvision --index-url "$INDEX_URL"
    run_resolver "${UV_PIP[@]}" -r requirements.txt
  else
    run "${UV_PIP[@]}" torch torchvision --index-url "$INDEX_URL"     # (dry run without a venv: only printed)
    run "${UV_PIP[@]}" -r requirements.txt
  fi
fi

# ---- 4. verify ---------------------------------------------------------------------------
say "4. verify"
if [[ $DRY_RUN -eq 1 ]]; then
  echo "+ $PY -c 'import torch; ...'        (skipped: dry run)"
  echo "+ $PY code/nvidia/check_gpu.py       (skipped: dry run)"
  [[ $BENCH -eq 1 ]] && echo "+ $PY code/nvidia/bench_matmul.py --sizes 4096 8192 --reps 10   (skipped: dry run)"
else
  "$PY" - <<'EOF'
import platform, torch
print(f"torch {torch.__version__}  python {platform.python_version()}  machine {platform.machine()}")
print(f"cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"gpu: {p.name}, {p.total_memory / 2**30:.1f} GiB, {p.multi_processor_count} SMs, capability {p.major}.{p.minor}")
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    print(f"bf16 matmul ok: {(a @ a).float().abs().mean().item():.3f}")
else:
    raise SystemExit("ERROR: torch does not see a GPU. VM: wrong wheel (CPU build?) or no driver. Container: missing --gpus all.")
EOF
  "$PY" code/nvidia/check_gpu.py
  if [[ $BENCH -eq 1 ]]; then
    "$PY" code/nvidia/bench_matmul.py --sizes 4096 8192 --reps 10
  fi
fi

# ---- 5. environment file ----------------------------------------------------------------
say "5. environment"
ENV_FILE="$DIR/.brev_env.sh"
ENV_BODY="# source this in every shell on the instance:  source $ENV_FILE
export HF_HOME=\"$DIR/runs/hf_cache\"        # Hugging Face downloads on the persistent disk, not in ~/.cache
export PYTHONUNBUFFERED=1                    # logs appear at once when stdout is a file or tee (Chapter 27)
export PATH=\"\$HOME/.local/bin:\$PATH\"
cd \"$DIR\"
[[ -f .venv/bin/activate ]] && source .venv/bin/activate"
if [[ $DRY_RUN -eq 1 ]]; then
  echo "+ would write $ENV_FILE:"; echo "$ENV_BODY" | sed 's/^/    /'
else
  mkdir -p "$DIR/runs/hf_cache"
  printf '%s\n' "$ENV_BODY" > "$ENV_FILE"
  echo "wrote $ENV_FILE"
fi

say "done. Next (Chapter 34.7):"
cat <<EOF
  source $ENV_FILE
  tmux new -s train                     # the run must survive a dropped connection (Chapter 27.6)
  python code/wmt14/train_translation.py --data code/wmt14/data/wmt14 --base --device cuda \\
      --max_tokens 25000 --accum 1 --steps 300 --warmup 4000 --eval_every 300 --ckpt_every 300 \\
      --out code/wmt14/runs/wmt14_timing     # 300-step timing run first; read elapsed_s, then the real run
EOF
