#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Send data newline to stdout and note newline to stderr.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Data and diagnostics form separate interfaces.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 27 "${1:?candidate script path required}"
