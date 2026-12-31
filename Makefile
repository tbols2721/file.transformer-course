include code/evals/suite/Makefile

# ---- Repository gates (AGENTS.md section 4) ----------------------------------------------
# `make gates` runs the four gates in order and stops at the first failure; each also runs
# alone. The included Chapter 62 file exports PYTHONPATH=code, COVERAGE_FILE and an empty
# CUDA_VISIBLE_DEVICES for its own targets; GATE_ENV removes them so every gate sees the
# documented environment. The default goal is still the included `test` target.
GATE_ENV := env -u PYTHONPATH -u COVERAGE_FILE -u CUDA_VISIBLE_DEVICES OMP_NUM_THREADS=4
.PHONY: gates gate-hub gate-links gate-thread gate-suite venv

gates: gate-hub gate-links gate-thread gate-suite

gate-hub:     ## hub links every tutorial file
	$(GATE_ENV) $(PYTHON) -m pytest code/research/test_research_38.py -q -p no:cacheprovider

gate-links:   ## 0 truly missing targets; gitignored refillable files are listed, not failed
	$(GATE_ENV) $(PYTHON) code/research/check_links.py

gate-thread:  ## mean 100
	$(GATE_ENV) $(PYTHON) code/research/thread_audit.py --min 95

gate-suite:   ## full CPU suite, about 3 min
	$(GATE_ENV) HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $(PYTHON) -m pytest code/ -q -p no:cacheprovider --ignore=code/hf

# One-time setup on a new machine (needs the network). The CPU torch wheels come from the
# PyTorch index; install them first so requirements.txt does not pull the CUDA build.
venv:
	python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
	.venv/bin/python -m pip install -r requirements.txt
