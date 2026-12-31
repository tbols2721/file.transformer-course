#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Build run-YYYYMMDD-seedN from two validated arguments (date text, digits); else exit 64.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: This validates representation, not calendar validity; declare that limit.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 48 "${1:?candidate script path required}"
