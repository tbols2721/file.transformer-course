#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print the basename of the repository path in $REPO.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Parameter trimming removes the longest prefix ending in slash.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 1 "${1:?candidate script path required}"
