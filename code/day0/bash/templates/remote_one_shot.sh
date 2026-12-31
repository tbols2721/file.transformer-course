#!/usr/bin/env bash
set -Eeuo pipefail
# Preview by default; remote login shell must understand Bash %q quoting.
mode=${1:---dry-run}; shift || :
host=${1:-example-host}; shift || :
[[ $host =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || exit 64
(($#)) || set -- printf '%s\n' 'hello remote'
printf -v remote '%q ' "$@"
if [[ $mode == --execute ]]; then
    exec ssh -o BatchMode=yes -o ConnectTimeout=5 "$host" "$remote"
elif [[ $mode == --dry-run ]]; then printf 'remote source: %s\n' "$remote"
else exit 64; fi
