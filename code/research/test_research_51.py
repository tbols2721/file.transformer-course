"""CPU checks for Chapter 51's reproducer, harness, CLI and local draft."""
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from ch51_bench import benchmark
from ch51_repro import experiment


@pytest.mark.parametrize('script', ['ch51_repro.py', 'ch51_bench.py', 'ch51_fetch_issues.py'])
def test_cli_help(script):
    result = subprocess.run([sys.executable, str(HERE / script), '--help'], capture_output=True, text=True)
    assert result.returncode == 0
    assert 'usage:' in result.stdout


def test_experiment_distinguishes_output_from_metadata():
    rows = experiment()['rows']
    assert all(row['numerical_equal'] for row in rows)
    assert rows[0]['user_lines_in_raw_stacks'] == 0
    assert rows[0]['user_lines_in_readable'] == 0
    assert rows[1]['user_lines_in_raw_stacks'] == 2
    # Do not require the upstream defect to persist forever.
    assert rows[2]['user_lines_in_readable'] == 2


def test_benchmark_records_pairs_and_correctness():
    result = benchmark(rows=3, cols=7, pairs=3, repeats=2)
    assert result['device'] == 'cpu'
    assert len(result['samples']) == 3
    assert max(result['max_abs_error'].values()) < 1e-7
    for row in result['samples']:
        assert row['baseline_ms'] > 0 and row['candidate_ms'] > 0
        assert row['speedup'] == row['baseline_ms'] / row['candidate_ms']
    json.dumps(result)


def test_pr_template_renders_all_fields():
    template = (HERE / 'ch51_pr_template.md').read_text()
    keys = set(re.findall(r'{{([A-Z_]+)}}', template))
    assert {'PROBLEM', 'REGRESSION', 'LIMITS', 'AI_USE'} <= keys
    rendered = template
    for key in keys:
        rendered = rendered.replace('{{' + key + '}}', 'Filled: ' + key)
    assert '{{' not in rendered
    assert 'LOCAL LEARNING DRAFT' in rendered


def test_documentation_diff_matches_worktree():
    clone = ROOT / 'runs/51/llama.cpp'
    if not clone.exists():
        pytest.skip('Optional source checkout not present')
    patch = ROOT / 'runs/51/docs.patch'
    result = subprocess.run(['git', '-C', str(clone), 'apply', '--reverse', '--check', str(patch)], capture_output=True)
    assert result.returncode == 0, result.stderr.decode()
