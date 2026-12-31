#!/usr/bin/env bash
set -Eeuo pipefail
# No packages: demonstrate a repeatable desired-state operation.
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
course_out=${BASH_COURSE_OUT:-$root/work/day0/bash}
mkdir -p "$course_out/tmp"
mkdir -p "$course_out/setup-demo"
if [[ ! -f $course_out/setup-demo/config ]]; then
    printf 'threads=4\n' > "$course_out/setup-demo/config"
fi
cat "$course_out/setup-demo/config"
