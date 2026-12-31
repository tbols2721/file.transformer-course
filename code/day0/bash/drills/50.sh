#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Run the owned bounded-pool template with limit 2 and preserve its result.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Fluency includes reading the pool and explaining child ownership, not merely invoking it.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 50 "${1:?candidate script path required}"
