#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Replace every textual loss= with val= in stdin using sed.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: The g flag affects all matches in each input record.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 46 "${1:?candidate script path required}"
