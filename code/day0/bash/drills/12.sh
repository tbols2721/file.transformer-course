#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print the length of argument one.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: The test uses ASCII so bytes and characters coincide.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 12 "${1:?candidate script path required}"
