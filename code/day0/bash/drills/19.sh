#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print yes when the argument names a regular file, otherwise no.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: File tests answer a property question at the instant they run.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 19 "${1:?candidate script path required}"
