#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print characters at zero-based offset 2, length 3, from argument one.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: A substring is an expansion, not a subprocess.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 10 "${1:?candidate script path required}"
