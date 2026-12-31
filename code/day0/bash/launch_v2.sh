#!/usr/bin/env bash
# Foreground launcher: default preview; caller owns any background lifetime.
set -Eeuo pipefail
IFS=$'\n\t'
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
# Readers write under work/day0/bash; tests point BASH_COURSE_OUT at a temporary directory.
course_out=${BASH_COURSE_OUT:-$ROOT/work/day0/bash}
mkdir -p "$course_out/tmp"
# shellcheck source=code/day0/bash/lib.sh
source "$ROOT/code/day0/bash/lib.sh"
usage() { printf 'Usage: launch_v2.sh [-n|--dry-run] [--execute] [-r NAME] [-t SECONDS] -- COMMAND [ARG ...]\n'; }
dry=1; name=demo; seconds=30
normalized=()
while (($#)); do
    case $1 in
        --dry-run) normalized+=(-n);;
        --execute) normalized+=(-e);;
        --help) normalized+=(-h);;
        --) normalized+=("$@"); break;;
        --*) die "unknown option $1";;
        *) normalized+=("$1");;
    esac
    shift
done
set -- "${normalized[@]}"
while getopts ':ner:t:h' opt; do
    case $opt in
        n) dry=1;; e) dry=0;; r) name=$OPTARG;; t) seconds=$OPTARG;;
        h) usage; exit 0;;
        :) die "option -$OPTARG needs a value";;
        \?) die "unknown option -$OPTARG";;
    esac
done
shift "$((OPTIND - 1))"
[[ $name =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}$ ]] || die 'invalid run name'
small_uint "$seconds" || die 'seconds must be 1..999999'
seconds=$((10#$seconds))
(($#)) || die 'missing command'
cmd=("$@")
show timeout --kill-after=2 "$seconds" "${cmd[@]}"
((dry == 0)) || exit 0
require timeout; require flock; require tee
mkdir -p "$course_out/launches"
exec 9>"$course_out/launches/$name.lock"
flock -n 9 || { log "run $name busy"; exit 75; }
run=$(mktemp -d "$course_out/launches/$name.XXXXXX")
tmp=''
# Invoked by the EXIT trap.
# shellcheck disable=SC2329
cleanup() {
    local rc=$?
    trap - EXIT
    if [[ -n $tmp ]]; then rm -f -- "$tmp"; fi
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'log "failure at ${BASH_SOURCE[0]}:$LINENO"' ERR
tmp=$(mktemp "$run/status.XXXXXX")
log "run directory: $run"
# Explicit handling preserves both training and log-writer failures.
if timeout --kill-after=2 "$seconds" "${cmd[@]}" 9>&- 2>&1 | tee "$run/output.log"; then
    states=("${PIPESTATUS[@]}")
else
    states=("${PIPESTATUS[@]}")
fi
rc=${states[0]}
if ((rc == 0 && states[1] != 0)); then rc=${states[1]}; fi
printf '%s\n' "$rc" > "$tmp"
mv -- "$tmp" "$run/status"; tmp=''
exit "$rc"
