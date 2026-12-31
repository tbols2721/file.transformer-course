"""
test_notebooks.py -- the companion notebooks in notebooks/ are kept as jupytext
pairs: nbNN_slug.py (percent format, the source of truth) + nbNN_slug.ipynb
(generated, executed, outputs stored). These tests check, for every nb*.py:

  1. the .ipynb exists;
  2. the pair is in sync: the cells jupytext reads from the .py (type + source)
     equal the cells of the .ipynb;
  3. the .ipynb was executed: every code cell has an execution count, at least
     one cell has stored outputs, and no output is an error (no tracebacks).

Run:  python -m pytest code/test_notebooks.py -q
"""

from pathlib import Path

import jupytext
import nbformat
import pytest

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"
SCRIPTS = sorted(NOTEBOOKS.glob("nb[0-9]*.py"))     # nbNN_slug.py, not nbhelpers.py


def _cells(nb):
    """(cell_type, source) for every non-empty cell, with trailing whitespace stripped."""
    return [(c.cell_type, c.source.rstrip()) for c in nb.cells if c.source.strip()]


@pytest.mark.parametrize("script", SCRIPTS, ids=[s.stem for s in SCRIPTS])
def test_ipynb_exists(script):
    assert script.with_suffix(".ipynb").exists(), f"{script.name}: missing paired .ipynb (run jupytext --sync)"


@pytest.mark.parametrize("script", SCRIPTS, ids=[s.stem for s in SCRIPTS])
def test_pair_in_sync(script):
    nb_py = jupytext.read(script, fmt="py:percent")
    nb_ipynb = nbformat.read(script.with_suffix(".ipynb"), as_version=4)
    assert nb_py.metadata.get("jupytext", {}).get("formats") == "ipynb,py:percent", \
        f"{script.name}: header does not declare formats = ipynb,py:percent"
    py_cells, nb_cells = _cells(nb_py), _cells(nb_ipynb)
    assert len(py_cells) == len(nb_cells), \
        f"{script.name}: {len(py_cells)} cells in .py vs {len(nb_cells)} in .ipynb (run jupytext --sync)"
    for i, (a, b) in enumerate(zip(py_cells, nb_cells)):
        assert a == b, f"{script.name}: cell {i} differs between .py and .ipynb (run jupytext --sync)"


@pytest.mark.parametrize("script", SCRIPTS, ids=[s.stem for s in SCRIPTS])
def test_ipynb_executed_without_errors(script):
    nb = nbformat.read(script.with_suffix(".ipynb"), as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code" and c.source.strip()]
    assert code_cells, f"{script.name}: no code cells"
    n_with_outputs = 0
    for i, c in enumerate(code_cells):
        assert c.execution_count is not None, f"{script.name}: code cell {i} was never executed"
        n_with_outputs += bool(c.outputs)
        for o in c.outputs:
            assert o.output_type != "error", f"{script.name}: cell {i} raised {o.ename}: {o.evalue}"
            if o.output_type == "stream":
                assert "Traceback (most recent call last)" not in o.text, \
                    f"{script.name}: cell {i} printed a traceback"
    assert n_with_outputs > 0, f"{script.name}: no stored outputs (execute with nbconvert --execute --inplace)"
