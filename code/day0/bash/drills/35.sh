#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Read lines on descriptor 3 from a supplied file; print their count.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: A descriptor is an open connection, independent of its original pathname.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 35 "${1:?candidate script path required}"
