#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print changed after a brace group assigns label=changed.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Grouping alone does not create a child environment.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 30 "${1:?candidate script path required}"
