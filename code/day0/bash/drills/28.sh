#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Capture statuses of a 7 | 3 | 0 pipeline immediately; print the three codes.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: From assessment question 7: save the status vector before any command overwrites it.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 28 "${1:?candidate script path required}"
