#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print parent after a subshell assigns label=child.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: A child state change cannot propagate into the parent shell.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 29 "${1:?candidate script path required}"
