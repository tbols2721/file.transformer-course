#!/usr/bin/env bash
set -Eeuo pipefail
# Local fixture only; no delete flag; arbitrary filenames retained.
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
course_out=${BASH_COURSE_OUT:-$root/work/day0/bash}
mkdir -p "$course_out/tmp"
d=$(mktemp -d "$course_out/tmp/sync.XXXXXX")
trap 'rm -rf -- "$d"' EXIT
mkdir "$d/src" "$d/dst"; printf 'evidence\n' > "$d/src/a b"
rsync -ani -- "$d/src/" "$d/dst/"
[[ ! -e $d/dst/'a b' ]]
