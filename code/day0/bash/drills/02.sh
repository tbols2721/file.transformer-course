#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print each supplied argument on its own line, preserving blanks, spaces and stars.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Quoted at-sign preserves the argument vector, including empty fields.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 2 "${1:?candidate script path required}"
