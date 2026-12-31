#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
# Same folder as run_ladder.sh: work/day0/p0g unless P0G_OUT names another.
OUT="${P0G_OUT:-work/day0/p0g}"
for trial in 1 2 3; do
  printf 'trial=%s\n' "$trial"
  for block in 32 128 256 1024; do
    "$OUT"/bin/vector_add 16777216 "$block"
  done
done
