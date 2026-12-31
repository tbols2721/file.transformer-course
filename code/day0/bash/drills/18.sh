#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print decimal value of one to six ASCII digits, or exit 64 with empty stdout.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: From prereq/linux/assessments/01_bash.md question 5: validate before arithmetic.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 18 "${1:?candidate script path required}"
