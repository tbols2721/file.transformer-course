# Small prerequisite demonstrations

Three standard-library examples fill gaps in the main tutorial's compact foundations and manual model-specific backprop. Source: OpenAI Astra and Sol-6.1, `~/file.oai` on the DGX Spark, 2026-10-03..06. Originals remain under `prereq/`; exact source hashes and adaptations are recorded in PROVENANCE.json (local/historical artifact omitted).

| Copy | Original | Added use |
|---|---|---|
| [fractions_demo.py](fractions_demo.py) | [fraction lab](../../prereq/labs/foundations/02_fractions.py) | Exact changing-base arithmetic and decimal-text versus float representation, before Chapter 2 |
| [resource_growth.py](resource_growth.py) | [resource analysis](../../prereq/projects/02_resource_growth/analyze.py) | Enumerated linear/pair/subset counts and first budget crossing, before Chapter 22 |
| [scalar_autodiff.py](scalar_autodiff.py) | [scalar engine](../../prereq/research/neural_networks/autodiff/engine.py) | A generic tape with repeated edges and fresh seeded adjoints, before Chapter 15 |

Every copy adds a provenance comment. Only the scalar engine adds code: a short executable shared-graph demonstration. Its original functions are unchanged. No package installation, data download, training or GPU is needed. `resource_growth.first_exceeding` uses a simple loop for teaching; use its tiny supplied budget, not huge production budgets.

From the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/prereq/fractions_demo.py
OMP_NUM_THREADS=4 .venv/bin/python code/prereq/resource_growth.py
OMP_NUM_THREADS=4 .venv/bin/python code/prereq/scalar_autodiff.py
OMP_NUM_THREADS=4 .venv/bin/python -m pytest -q code/prereq/test_prereq.py
```

Verified with Python 3.13.5: **5 passed in 0.05s**. Tests execute every CLI outside the repository with isolated imports, check combinatorial counts by enumeration and shared-graph derivatives by a hand formula, and check invalid inputs. These are integration smoke tests, not the original historical replay suites.
