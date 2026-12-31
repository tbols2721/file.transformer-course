#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print the final tok/s value from real L40S log stdin.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Match the unit, then take its preceding field.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 38 "${1:?candidate script path required}"
