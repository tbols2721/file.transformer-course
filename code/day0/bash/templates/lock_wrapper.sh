#!/usr/bin/env bash
set -Eeuo pipefail
# CPU demonstration lock; do not substitute it for the machine GPU lock.
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
course_out=${BASH_COURSE_OUT:-$root/work/day0/bash}
mkdir -p "$course_out/tmp"
(($#)) || set -- printf 'locked CPU demo\n'
exec flock -w 2 "$course_out/demo.lock" timeout --kill-after=1 5 "$@"
