#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print mean and maximum loss to four decimal places from real L40S log stdin.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: The first observation initializes maximum; zero is not an implicit data point.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 37 "${1:?candidate script path required}"
