#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Create an array from arguments; append --cpu; print one element per line.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: An array represents argv without a second parser.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 13 "${1:?candidate script path required}"
