#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=4 PYTHONPATH=code CH62_GPU=1 CH62_SPARK=1
# OUT defaults to your research directory; the archived evidence used OUT=runs/62/spark.
OUT=${OUT:-work/chapters/ch62/spark}
export CH62_RECEIPT=$OUT/pytest.json COVERAGE_FILE=$OUT/.coverage
mkdir -p "$OUT"
exec flock "$PWD/.gpu.lock" timeout 480 .venv/bin/python -m pytest \
  -c code/evals/suite/pytest.ini code/evals/suite -q -rs --cov=code \
  --cov-report=json:"$OUT"/coverage.json --cov-report=term:skip-covered \
  --junitxml="$OUT"/junit.xml
