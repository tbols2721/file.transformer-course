#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print each checkpoint argument with its final .pt suffix removed.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Suffix matching leaves internal .pt text unchanged.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 6 "${1:?candidate script path required}"
