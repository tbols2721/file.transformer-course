#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Uppercase the supplied run label.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: Case conversion is Bash syntax, with locale fixed by the checker.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 9 "${1:?candidate script path required}"
