#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Read three colon-delimited fields from argument one; print each on its own line.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: A command-local IFS does not change later argument splitting.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 34 "${1:?candidate script path required}"
