#!/usr/bin/env bash
# Health is readiness, not proof of generation, JSON or tool correctness.
set -euo pipefail
base=${1:-http://127.0.0.1:8019}; base=${base%/}; base=${base%/v1}
curl --noproxy '*' --fail --silent --show-error --max-time 5 "$base/health"
printf '\n'
curl --noproxy '*' --fail --silent --show-error --max-time 5 "$base/v1/models"
printf '\n'
