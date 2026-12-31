#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print IDs common to two newline-delimited files, sorted and unique.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: comm requires the same sort convention on both streams.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 44 "${1:?candidate script path required}"
