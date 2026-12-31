#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Use mapfile to count newline-delimited stdin records.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: mapfile creates one array element per record, not per word.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 33 "${1:?candidate script path required}"
