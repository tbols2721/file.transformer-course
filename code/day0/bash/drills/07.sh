#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Read the exact contents of the supplied filename, which may contain spaces and a star.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Quoting prevents splitting and globbing; -- ends option parsing.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 7 "${1:?candidate script path required}"
