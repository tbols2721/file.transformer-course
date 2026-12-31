#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: List basenames of *.json files directly inside the supplied directory; sorted; no output when empty.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: nullglob turns a missing match into zero words.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 42 "${1:?candidate script path required}"
