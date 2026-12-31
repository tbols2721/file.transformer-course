#!/usr/bin/env bash
set -Eeuo pipefail
# Fixed CPU jobs demonstrate wait -n -p ownership and failure aggregation.
[[ ${1:-2} =~ ^[1-9][0-9]?$ ]] || exit 64
limit=${1:-2}; failed=0
declare -A live=()
# Invoked indirectly by EXIT.
# shellcheck disable=SC2329
cleanup() {
    local pid
    for pid in "${!live[@]}"; do kill "$pid" 2>/dev/null || :; done
    for pid in "${!live[@]}"; do wait "$pid" 2>/dev/null || :; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
reap() {
    local done_pid rc
    if wait -n -p done_pid "${!live[@]}"; then rc=0; else rc=$?; fi
    [[ -n ${done_pid:-} ]] || return "$rc"
    unset 'live[$done_pid]'
    ((rc == 0)) || failed=1
}
for value in 1 2 3 4 5; do
    bash -c 'sleep 0.02; exit 0' &
    live[$!]=$value
    if ((${#live[@]} >= limit)); then reap; fi
done
while ((${#live[@]})); do reap; done
printf 'pool failures=%s\n' "$failed"
exit "$failed"
