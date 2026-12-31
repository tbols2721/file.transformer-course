#!/usr/bin/env bash
# wait_for.sh LOG LITERAL_PATTERN TIMEOUT_SECONDS; bounded fixed-string polling.
set -euo pipefail
[[ $# == 3 && "$3" =~ ^[1-9][0-9]*$ ]] || { echo 'Usage: wait_for.sh LOG PATTERN SECONDS' >&2; exit 2; }
log=$1; pattern=$2; deadline=$((SECONDS + $3))
while :; do
    if [[ -f "$log" ]] && grep -Fq -- "$pattern" "$log"; then echo 'Pattern found'; exit 0; fi
    ((SECONDS < deadline)) || { echo 'Timed out waiting for pattern' >&2; exit 124; }
    sleep 1
done
