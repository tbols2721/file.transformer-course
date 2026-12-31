#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Launch an owned child exiting 7, wait for it, then exit with exactly its status.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: A successful background launch does not establish successful completion.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 31 "${1:?candidate script path required}"
