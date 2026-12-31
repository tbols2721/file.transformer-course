#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print the last array element after assigning arguments to an array.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Negative array indices are available on this Bash runtime.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 14 "${1:?candidate script path required}"
