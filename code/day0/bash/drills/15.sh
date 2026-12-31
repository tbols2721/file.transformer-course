#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Sort unique run labels received as newline-delimited stdin.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Sorting makes equal records adjacent and -u suppresses duplicates.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 15 "${1:?candidate script path required}"
