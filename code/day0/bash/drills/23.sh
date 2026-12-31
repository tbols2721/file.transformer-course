#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Parse -n NAME with getopts and print NAME; reject missing/unknown options with 64.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: A leading colon lets the parser handle both error types deliberately.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 23 "${1:?candidate script path required}"
