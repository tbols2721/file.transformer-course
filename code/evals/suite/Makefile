# Execute from the repository root: `make test eval-smoke` (the root Makefile includes this file)
# or `make -f code/evals/suite/Makefile test eval-smoke`.
# OUT defaults to your own research directory; the archived Spark evidence in runs/62/
# was produced with OUT=runs/62/ci and must not be overwritten.
PYTHON ?= .venv/bin/python
OUT ?= work/chapters/ch62/ci
export OMP_NUM_THREADS := 4
export CUDA_VISIBLE_DEVICES :=
export PYTHONPATH := code
export COVERAGE_FILE := $(OUT)/.coverage
.PHONY: test eval-smoke test-fast

test:
	mkdir -p $(OUT)
	CH62_RECEIPT=$(OUT)/pytest.json $(PYTHON) -m pytest -c code/evals/suite/pytest.ini code/evals/suite -q -rs --cov=code --cov-report=json:$(OUT)/coverage.json --cov-report=term:skip-covered --junitxml=$(OUT)/junit.xml

test-fast:
	$(PYTHON) -m pytest -c code/evals/suite/pytest.ini code/evals/suite -q -m 'unit or property or eval'

eval-smoke:
	$(PYTHON) -m evals.suite.evaluate --out $(OUT)/eval-smoke --ci --baseline code/evals/suite/baseline-smoke.json
