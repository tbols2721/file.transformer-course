#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Read stdin preserving spaces and backslashes; wrap each record in angle brackets.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Empty IFS and read -r protect distinct data properties.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 17 "${1:?candidate script path required}"
