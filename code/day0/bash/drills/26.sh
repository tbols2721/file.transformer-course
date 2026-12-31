#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: A producer prints partial and returns 7. Publish nothing and return its status.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: From assessment questions 9/11: data is provisional until producer success.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 26 "${1:?candidate script path required}"
