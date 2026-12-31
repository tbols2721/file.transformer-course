#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Classify .json/.jsonl as metrics, .log/.txt as text, otherwise other.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Case patterns are globs, not regular expressions.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 20 "${1:?candidate script path required}"
