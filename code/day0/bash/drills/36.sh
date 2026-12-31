#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Filter real L40S log stdin to lines beginning step and print their step numbers.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Use the declared field schema instead of extracting every number.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 36 "${1:?candidate script path required}"
