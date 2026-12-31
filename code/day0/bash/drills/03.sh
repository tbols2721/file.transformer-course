#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print the argument count only.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Count before joining; text cannot reliably recover original argument boundaries.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 3 "${1:?candidate script path required}"
