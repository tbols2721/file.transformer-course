#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print the number of Bash fenced blocks in the real command log supplied as argument.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Count commands as fenced entries, not physical lines.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 40 "${1:?candidate script path required}"
