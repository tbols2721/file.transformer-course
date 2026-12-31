#!/usr/bin/env bash
set -Eeuo pipefail
# Invoke from cron or a systemd service with an absolute script path.
export PATH=/usr/bin:/bin
export LC_ALL=C OMP_NUM_THREADS=4
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)
cd "$root"
exec bash code/day0/bash/launch_v2.sh --dry-run -r scheduled -- /usr/bin/printf '%s\n' 'scheduled demo'
