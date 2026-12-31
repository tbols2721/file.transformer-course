PYTHON ?= .venv/bin/python
# Your runs; the scripts refuse an OUT under runs/, so the reference portfolio is never a target.
OUT ?= work/chapters/ch61/local
export OMP_NUM_THREADS := 4
export CUDA_VISIBLE_DEVICES :=
export MPLCONFIGDIR := /tmp/ch61-mpl
OWN_PY := code/evals/infra61/*.py code/evals/data_checks.py code/evals/test_ch61.py
.PHONY: test test-fast test-repo eval-smoke lint goldens notebooks
# This bounded CI tier covers core transformer + eval infrastructure.
# test-repo is the full repository CPU suite from code/README.md.
test: test-fast notebooks eval-smoke
	$(PYTHON) -m pytest code/test_transformer.py code/eval/test_eval.py -q -p no:cacheprovider
test-fast:
	$(PYTHON) -m pytest code/evals/test_ch61.py -q -p no:cacheprovider
test-repo:
	$(PYTHON) -m pytest code/ -q -p no:cacheprovider
notebooks:
	$(PYTHON) code/evals/infra61/notebooks.py --out $(OUT)/nb06.ipynb
eval-smoke:
	$(PYTHON) code/evals/infra61/experiments.py smoke --out $(OUT)
lint:
	$(PYTHON) -m ruff check --select E9,F63,F7,F82 $(OWN_PY)
	$(PYTHON) -m ruff format --check $(OWN_PY)
	shellcheck code/evals/infra61/spark_job.sh
goldens:
	$(PYTHON) code/evals/infra61/goldens.py
