#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Define a function with a local label=inner; print inner, then unchanged outer.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: A local binding shadows the caller variable for this call.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 25 "${1:?candidate script path required}"
