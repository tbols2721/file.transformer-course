#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Count each first whitespace-delimited word in stdin, output word then count sorted by word.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Associative keys aggregate records; sorting makes output deterministic.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 47 "${1:?candidate script path required}"
