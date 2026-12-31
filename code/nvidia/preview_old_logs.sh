#!/usr/bin/env bash
# Print ONLY old .log files in one owned run directory. --delete needs review.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
[[ $# == 1 || ( $# == 2 && "$2" == --delete ) ]] || { echo 'Usage: preview_old_logs.sh RUN_DIR [--delete]' >&2; exit 2; }
target=$(realpath -e -- "$1")
case "$target" in "$root/runs/"*) ;; *) echo 'Must be below this repo runs/' >&2; exit 2;; esac
args=("$target" -xdev -type f -name '*.log' -mtime +30 -print)
[[ "${2:-}" != --delete ]] || args+=(-delete)
find "${args[@]}"
