#!/usr/bin/env bash
set -Eeuo pipefail
# TASK: Count files directly inside a supplied directory using NUL-framed find output.
# LIMIT: five minutes; run from anywhere; REPO is supplied by the checker.
# REASON: NUL framing supports newlines in filenames; producer status needs a separate policy.
base=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
repo=$(cd -- "$base/../../.." && pwd)
exec "$repo/.venv/bin/python" "$base/checks.py" 43 "${1:?candidate script path required}"
