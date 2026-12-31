#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print remaining positional arguments after shifting the first two.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Check zero arguments because printf with only a format still prints once.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 24 "${1:?candidate script path required}"
