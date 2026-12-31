#!/usr/bin/env bash
# Read-only host survey. Only flock's shared project lock may be created.
set -euo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
for tool in hostname uname uptime free df flock timeout nvidia-smi; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        printf 'hello_spark: required command missing: %s\n' "$tool" >&2
        exit 127
    fi
done
printf '== host ==\n'
hostname
uname -m
printf '\n== uptime ==\n'
uptime
printf '\n== memory (GiB, rounded down) ==\n'
free -g
printf '\n== GPU identity (no training) ==\n'
# Bounded lock acquisition; query itself takes far less than two minutes.
flock -w 10 "$repo/.gpu.lock" timeout 300 nvidia-smi -L
printf '\n== disk containing the repo ==\n'
df -h "$repo"
