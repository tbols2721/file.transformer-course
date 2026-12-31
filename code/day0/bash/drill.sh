#!/usr/bin/env bash
set -euo pipefail
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ${1:-} == --all-solutions ]]; then
    passed=0
    for n in {1..50}; do
        printf -v nn '%02d' "$n"
        bash "$base/drills/$nn.sh" "$base/drills/solutions/$nn.sh"
        passed=$((passed+1))
    done
    printf '%s/50 pass\n' "$passed"
    exit 0
fi
[[ ${1:-} =~ ^[0-9]{1,2}$ ]] || { echo 'Usage: drill.sh N [--check [FILE]|--solution]'; exit 64; }
n=$((10#$1)); ((n >= 1 && n <= 50)) || exit 64
printf -v nn '%02d' "$n"
case ${2:-} in
    '') sed -n 's/^# TASK: /Task: /p; s/^# LIMIT: /Limit: /p' "$base/drills/$nn.sh";;
    --solution) cat "$base/drills/solutions/$nn.sh";;
    --check) exec bash "$base/drills/$nn.sh" "${3:-$base/drills/work/$nn.sh}";;
    *) exit 64;;
esac
