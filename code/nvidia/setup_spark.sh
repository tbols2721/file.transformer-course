#!/usr/bin/env bash
# setup_spark.sh -- create or update the tutorial's Python environment on a DGX Spark
# (or any Linux box with an NVIDIA GPU). Chapter 29.
#
# What it does, in order (every step is safe to re-run):
#   1. find uv (the fast pip/venv replacement; on DGX OS it is the snap at /snap/bin/uv)
#   2. create .venv with Python 3.12 if it does not exist yet (never recreates an existing one)
#   3. install torch + torchvision from the CUDA 13 wheel index (aarch64 wheels exist since torch 2.9)
#   4. install the rest of requirements.txt from PyPI (torch is already satisfied, so it is kept)
#   5. verify with code/nvidia/verify_env.py (versions table + 1-second GPU matmul)
#
# Usage:
#   bash code/nvidia/setup_spark.sh                      # the real thing, from the repo root
#   bash code/nvidia/setup_spark.sh --dry-run            # print what would be installed, change nothing
#   bash code/nvidia/setup_spark.sh --torch 2.9.1        # pin torch (and let uv pick the matching torchvision)
#   bash code/nvidia/setup_spark.sh --freeze work/chapters/ch29/requirements-spark.txt   # also write a lock-style list
#   (code/nvidia/requirements-spark.txt is the author's tracked freeze; write yours under work/chapters/ch29/)
#   bash code/nvidia/setup_spark.sh --cpu                # CPU wheels instead (a laptop without a GPU)
#
# No sudo, no apt, nothing outside the project directory except uv's own cache (~/.cache/uv).
set -euo pipefail

# ---- options -----------------------------------------------------------------
DRY_RUN=0
TORCH_PIN=""            # e.g. "==2.9.1"; empty = newest on the index
PYTHON_VERSION="3.12"
INDEX_URL="https://download.pytorch.org/whl/cu130"
FREEZE_TO=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --torch)   TORCH_PIN="==$2"; shift ;;
    --python)  PYTHON_VERSION="$2"; shift ;;
    --cpu)     INDEX_URL="https://download.pytorch.org/whl/cpu" ;;
    --index-url) INDEX_URL="$2"; shift ;;
    --freeze)  FREEZE_TO="$2"; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

# ---- 0. where are we ----------------------------------------------------------
# The script lives in code/nvidia/; the project root is two levels up. cd there so that
# .venv and requirements.txt are the project's, whatever directory you called it from.
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR"
echo "== project: $PROJECT_DIR"
[[ -f requirements.txt ]] || { echo "requirements.txt not found in $PROJECT_DIR" >&2; exit 1; }

run() {                       # print the command, then run it
  echo "+ $*"
  "$@"
}

# ---- 1. find uv --------------------------------------------------------------
# /snap/bin is on PATH in SSH sessions on DGX OS (via /etc/environment), but launchers such as
# cron set their own PATH, so add it explicitly.
export PATH="/snap/bin:$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  cat >&2 <<'EOF'
uv not found. Install it without sudo:
  curl -LsSf https://astral.sh/uv/install.sh | sh      # puts uv in ~/.local/bin
or, with sudo, as the snap DGX OS ships:  sudo snap install astral-uv --classic
EOF
  exit 1
fi
echo "== uv: $(command -v uv) ($(uv --version))"

# ---- 2. the venv ---------------------------------------------------------------
# `uv venv` would refuse to overwrite an existing .venv (or, with --clear, wipe it), so we only
# create when the interpreter is missing. --seed adds pip (setuptools/wheel only below Python 3.12) so `python -m pip` works too.
if [[ -x .venv/bin/python ]]; then
  echo "== .venv exists: $(.venv/bin/python --version) (kept)"
elif [[ $DRY_RUN -eq 1 ]]; then
  echo "== dry run: would create .venv with Python $PYTHON_VERSION; the install steps below need it, stopping here"
  exit 0
else
  run uv venv .venv --python "$PYTHON_VERSION" --seed
fi
PY=".venv/bin/python"
# With --dry-run, uv resolves and prints "Would install ..." but changes nothing.
UV_PIP=(uv pip install --python "$PY")
[[ $DRY_RUN -eq 1 ]] && UV_PIP+=(--dry-run)

# ---- 3. PyTorch from the CUDA index -----------------------------------------------
# --index-url REPLACES PyPI for this command, so only the PyTorch index is consulted and the
# resolver cannot fall back to a CPU wheel from PyPI. Without a version, uv takes the newest
# wheel the index has for this Python/platform (cp312, manylinux_2_28_aarch64 on the Spark).
# Re-running with the same pin is a no-op: uv sees the requirement satisfied and installs nothing.
echo "== PyTorch from $INDEX_URL (torch${TORCH_PIN:-, newest})"
run "${UV_PIP[@]}" "torch${TORCH_PIN}" torchvision --index-url "$INDEX_URL"

# ---- 4. the tutorial's other requirements --------------------------------------------
# requirements.txt lists torch>=2.1 and torchvision>=0.20 too; they are already satisfied by the
# CUDA wheels, and uv does not upgrade or replace a satisfied requirement unless asked (-U),
# so this step cannot swap the CUDA build for PyPI's CPU build.
echo "== tutorial requirements (PyPI)"
run "${UV_PIP[@]}" -r requirements.txt

# ---- 5. verify ---------------------------------------------------------------------------
if [[ $DRY_RUN -eq 1 ]]; then
  echo "== dry run: nothing was installed"
  exit 0
fi
echo "== verify"
"$PY" code/nvidia/verify_env.py

if [[ -n "$FREEZE_TO" ]]; then
  # The exact versions that are installed now, for reproducing this environment elsewhere:
  #   uv pip install --python .venv/bin/python -r requirements-spark.txt --extra-index-url <INDEX_URL> \
  #     --index-strategy unsafe-best-match   # uv otherwise takes each package only from the first index that has it
  mkdir -p "$(dirname "$FREEZE_TO")"
  uv pip freeze --python "$PY" > "$FREEZE_TO"
  echo "== wrote $(wc -l < "$FREEZE_TO") pinned packages to $FREEZE_TO"
fi
echo "== done. Activate with: source $PROJECT_DIR/.venv/bin/activate"
