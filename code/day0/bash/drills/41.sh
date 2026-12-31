#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print the number of Bash blocks containing a literal pipe character in the command log.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: This measures text occurrence, not parsed pipeline operators.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 41 "${1:?candidate script path required}"
