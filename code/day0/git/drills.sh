#!/usr/bin/env bash
# All mutations occur in a newly allocated scratch directory.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${DAY0_PYTHON:-"$script_dir/../../../.venv/bin/python"}
[[ -x "$python_bin" ]] || python_bin="$script_dir/../../../../.venv/bin/python"
exec "$python_bin" "$script_dir/drills.py" "$@"
