#!/usr/bin/env bash
set -Eeuo pipefail
# Demonstration children only. The PID identifies our child, never a pattern.
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
course_out=${BASH_COURSE_OUT:-$root/work/day0/bash}
mkdir -p "$course_out/tmp"
d=$(mktemp -d "$course_out/tmp/nohup.XXXXXX")
trap 'rm -rf -- "$d"' EXIT
nohup bash -c 'read -r value || printf "stdin EOF\n"' </dev/null >"$d/log" 2>&1 &
pid=$!; wait "$pid"; cat "$d/log"
