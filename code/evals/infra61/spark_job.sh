#!/usr/bin/env bash
set -euo pipefail
# Template only: caller supplies a trusted checkout and installed shared venv.
cd "$HOME/file.transformer"
export OMP_NUM_THREADS=4
flock --wait 60 "$HOME/file.transformer/.gpu.lock" timeout 480 \
  .venv/bin/python -m pytest code/test_transformer.py -q
