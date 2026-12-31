#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print the final positional argument; at least one is supplied.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: The final parameter number is itself expanded by indirection.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 4 "${1:?candidate script path required}"
