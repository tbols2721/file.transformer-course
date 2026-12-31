#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print the supplied path basename without an external basename command.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: The longest slash-terminated prefix is the directory component.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 8 "${1:?candidate script path required}"
