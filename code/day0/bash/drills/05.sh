#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print first argument, defaulting to runs/36 when unset or empty.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: The colon makes the default apply to empty as well as unset.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 5 "${1:?candidate script path required}"
