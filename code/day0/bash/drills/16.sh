#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Count all text records from stdin, including a final nonempty unterminated record.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Do not lose the final assigned fragment when read returns EOF status.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 16 "${1:?candidate script path required}"
