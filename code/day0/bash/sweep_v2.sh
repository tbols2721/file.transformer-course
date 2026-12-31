#!/usr/bin/env bash
# Idempotent completion markers, serial runs, failures aggregated.
set -Eeuo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
# Readers write under work/day0/bash; tests point BASH_COURSE_OUT at a temporary directory.
course_out=${BASH_COURSE_OUT:-$ROOT/work/day0/bash}
mkdir -p "$course_out/tmp"
# shellcheck source=code/day0/bash/lib.sh
source "$ROOT/code/day0/bash/lib.sh"
dry=1; cpu=0; steps=30
while (($#)); do
    case $1 in
        --execute) dry=0; shift;; --dry-run) dry=1; shift;; --cpu-demo) cpu=1; shift;;
        --steps) (($# >= 2)) || die '--steps needs a value'; steps=$2; shift 2;;
        --) shift; break;;
        --help) printf 'Usage: sweep_v2.sh [--execute] [--cpu-demo] [--steps N] -- [LR ...]\n'; exit 0;;
        *) die "unknown option $1";;
    esac
done
small_uint "$steps" || die 'invalid steps'
steps=$((10#$steps))
lrs=("$@"); ((${#lrs[@]})) || lrs=(1e-3 3e-4 1e-4)
for lr in "${lrs[@]}"; do
    [[ $lr =~ ^[0-9]+([.][0-9]+)?(e-[0-9]{1,3})?$ && ${#lr} -le 20 ]] || die 'invalid LR text'
done
cd "$ROOT"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
base="$course_out/sweeps/cpu$cpu-steps$steps"
if ((dry == 0)); then
    mkdir -p "$base"
    exec 9>"$base/sweep.lock"
    flock -n 9 || exit 75
fi
failed=0
for lr in "${lrs[@]}"; do
    out="$base/lr-$lr"
    if [[ -f $out/done ]]; then printf 'resume: skip %s\n' "$lr"; continue; fi
    cmd=(flock "$ROOT/.gpu.lock" timeout --kill-after=5 600 "$ROOT/.venv/bin/python"
        code/lab_gpt/train_gpt.py --steps "$steps" --lr "$lr" --eval-every "$steps" --out "$out")
    if ((cpu)); then cmd=(printf 'cpu demo lr=%s steps=%s\n' "$lr" "$steps"); fi
    show "${cmd[@]}"
    ((dry == 0)) || continue
    mkdir -p "$out"
    if "${cmd[@]}" 9>&- 2>&1 | tee "$out/log.txt"; then
        printf 'success\n' > "$out/done"
    else
        states=("${PIPESTATUS[@]}")
        printf 'FAILED lr=%s statuses=%s\n' "$lr" "${states[*]}" >&2
        failed=1
    fi
done
exit "$failed"
