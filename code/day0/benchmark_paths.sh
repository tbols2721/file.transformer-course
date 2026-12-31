#!/usr/bin/env bash
# CPU only. Measures display-line counts, NOT equivalent filename inventories.
set -euo pipefail
TIMEFORMAT='elapsed=%3R seconds'
# The checkout that holds this script, wherever it lives (laptop or Spark). BENCH_ROOT names another tree.
root=${BENCH_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
[[ -d $root ]] || { printf 'Missing tree: %s\n' "$root" >&2; exit 1; }
for order in first second; do
    printf '\n%s pair\n' "$order"
    if [[ $order == first ]]; then
        printf 'ls -R | wc -l\n'
        time ls -R "$root" | wc -l
        printf 'find | wc -l\n'
        time find "$root" | wc -l
    else
        printf 'find | wc -l\n'
        time find "$root" | wc -l
        printf 'ls -R | wc -l\n'
        time ls -R "$root" | wc -l
    fi
done
