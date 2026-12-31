#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Copy argv unchanged through a wrapper function to a JSON-printing Python child.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Provenance: assessment question 1 and mini-shell argv tests; verify the actual child boundary.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 49 "${1:?candidate script path required}"
