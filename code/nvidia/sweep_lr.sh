#!/usr/bin/env bash
# sweep_lr.sh — a learning-rate sweep of the Chapter 19 GPT, as a shell script
# (Chapter 27.8). Run ON the Spark from ~/file.transformer:
#
#   bash code/nvidia/sweep_lr.sh [STEPS] [LR ...]
#   e.g. bash code/nvidia/sweep_lr.sh 30 1e-3 3e-4 1e-4
#
# One run per learning rate, each in its own date-stamped output directory,
# each GPU-locked, each logged, and a one-line summary at the end.
# Output goes to work/chapters/ch27/sweep-STAMP/ (your lesson folder); RUNS_DIR names another
# parent, e.g. RUNS_DIR=runs/ch27 bash code/nvidia/sweep_lr.sh 30 (the author's evidence folder).
set -euo pipefail                     # stop on error, on unset variable, on a failing pipe

STEPS="${1:-30}"; shift || true       # $1 = steps (default 30); the rest = learning rates
LRS=("$@")                            # remaining arguments = learning rates
[[ ${#LRS[@]} -eq 0 ]] && LRS=(1e-3 3e-4 1e-4)   # default list if none given

ROOT="$HOME/file.transformer"
cd "$ROOT"
source .venv/bin/activate
export OMP_NUM_THREADS=4              # be polite to the CPU; the GPU does the work
export PYTHONUNBUFFERED=1             # print lines reach the log immediately, not in 4 KB blocks

STAMP="$(date +%Y%m%d-%H%M%S)"        # 20261006-113000: sorts chronologically
SWEEP="${RUNS_DIR:-work/chapters/ch27}/sweep-$STAMP"   # RUNS_DIR overrides the parent directory
mkdir -p "$SWEEP"
SUMMARY="$SWEEP/summary.txt"

# If the script is interrupted (Ctrl-C) or fails, say where the partial results are.
trap 'echo "[sweep] stopped early; partial results in $SWEEP" >&2' ERR
trap 'echo "[sweep] stopped early; partial results in $SWEEP" >&2; exit 130' INT   # exit, or the loop moves on

echo "[sweep] $STAMP  steps=$STEPS  lrs=${LRS[*]}  host=$(hostname)" | tee "$SUMMARY"
for LR in "${LRS[@]}"; do
    OUT="$SWEEP/lr-$LR"
    echo "[sweep] lr=$LR -> $OUT"
    # flock: wait for the machine-wide GPU lock. timeout: never run away.
    # tee: watch it AND keep it. The `if` makes a failed run a reported
    # result instead of a dead sweep (set -e would otherwise stop here).
    if flock "$ROOT/.gpu.lock" timeout 600 \
         python code/lab_gpt/train_gpt.py --steps "$STEPS" --lr "$LR" --eval-every "$STEPS" \
                --out "$OUT" 2>&1 | tee "$OUT.log"; then
        BEST=$(grep -o 'best val loss [0-9.]*' "$OUT.log" | tail -1)
        echo "lr=$LR  $BEST" | tee -a "$SUMMARY"
    else
        echo "lr=$LR  FAILED (exit ${PIPESTATUS[0]})" | tee -a "$SUMMARY"
    fi
done
echo "[sweep] done. summary:"; cat "$SUMMARY"
