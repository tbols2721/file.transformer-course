#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Accept exactly run-N with one or more digits; print the digits; else exit 64.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Anchors require the whole string to match.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 21 "${1:?candidate script path required}"
