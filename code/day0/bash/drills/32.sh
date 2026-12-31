#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: On exit 7, print cleanup to stderr with an EXIT trap and preserve status 7.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: From assessment question 10: capture status at entry to cleanup.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 32 "${1:?candidate script path required}"
