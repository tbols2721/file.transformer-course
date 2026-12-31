"""CPU smoke tests with hand or enumerated oracles, including invalid inputs."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('name,expected', [
    ('fractions_demo', 'All included fraction checks passed.'),
    ('scalar_autodiff', 'dL/dx: 17; seed=2: 34'),
    ('resource_growth', 'exact operation counts'),
])
def test_cli_from_other_directory(name, expected, tmp_path):
    result = subprocess.run([sys.executable, '-I', str(HERE / (name + '.py'))],
                            cwd=tmp_path, capture_output=True, text=True, timeout=10,
                            env={**os.environ, 'OMP_NUM_THREADS': '4'})
    assert result.returncode == 0, result.stderr
    assert expected in result.stdout
    if name == 'resource_growth':
        report = json.loads(result.stdout)
        assert report['first_n_exceeding_budget'] == {
            'linear': 101, 'ordered_pairs': 11, 'unordered_pairs': 15, 'subsets': 7}


def test_resource_counts_against_enumeration():
    from itertools import combinations, product
    m = load('resource_growth')
    for n in range(7):
        row = m.counts(n)
        assert row['ordered_pairs'] == len(list(product(range(n), repeat=2)))
        assert row['unordered_pairs'] == len(list(combinations(range(n), 2)))
        assert row['subsets'] == sum(len(list(combinations(range(n), k))) for k in range(n+1))
    for invalid in (-1, True, 1.5):
        with pytest.raises(ValueError):
            m.counts(invalid)


def test_shared_graph_seeds_and_domain():
    m = load('scalar_autodiff')
    tape = []
    x = m.leaf(tape, 2)
    unrelated = m.leaf(tape, 99)
    q = m.mul(tape, x, x)
    loss = m.add(tape, m.mul(tape, m.leaf(tape, 3), q), m.add(tape, q, x))
    saved = list(tape)
    first = m.backward(tape, loss)
    assert m.value(tape, loss) == 18
    assert first[x] == 17 and first[unrelated] == 0  # d(4x²+x)/dx = 8x+1
    assert m.backward(tape, loss, -2)[x] == -34
    assert first[x] == 17 and tape == saved
    with pytest.raises(ValueError):
        m.log(tape, m.leaf(tape, 0))
    with pytest.raises(ValueError):
        m.leaf(tape, True)
