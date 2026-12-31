#!/usr/bin/env bash
set -euo pipefail
cs_drill_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cs_repo_root="$(cd -- "$cs_drill_dir/../../.." && pwd)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONDONTWRITEBYTECODE=1
exec "$cs_repo_root/.venv/bin/python" "$cs_drill_dir/runner.py" "$@"
