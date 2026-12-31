#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Replace every slash in a run name with a dash.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: The first escaped slash is a literal pattern slash.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 11 "${1:?candidate script path required}"
