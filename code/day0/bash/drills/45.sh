#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Print sha256 digest only for a supplied ordinary filename.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: The fixture has no backslash/newline; checksum output escaping is a separate protocol.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 45 "${1:?candidate script path required}"
