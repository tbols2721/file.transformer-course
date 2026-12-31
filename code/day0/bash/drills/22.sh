#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print even decimal integers in arguments; inputs are 0..99 without leading zeros.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Control flow observes arithmetic status, not an output string.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 22 "${1:?candidate script path required}"
