#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Use jq to print the smallest val_loss from metrics JSONL stdin.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: JSON is parsed structurally; whitespace in serialization does not matter.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 39 "${1:?candidate script path required}"
