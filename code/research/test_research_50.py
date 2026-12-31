"""CPU checks for Chapter 50's evidence chain and publication artefacts."""
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from runs_artefacts import require_runs

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PACKAGE = ROOT / 'runs/50/lab_gpt_public'
sys.path.insert(0, str(PACKAGE / 'src'))


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('name', ['build_public_50', 'analyze_scaling_50', 'render_public_50'])
def test_help(name):
    result = subprocess.run([sys.executable, str(HERE / f'{name}.py'), '--help'],
                            capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert 'usage:' in result.stdout


def test_strict_readme_render():
    render = load('render_public_50').render
    template = (HERE / 'readme_template_50.md').read_text()
    keys = set(re.findall(r'\{\{([A-Z_]+)\}\}', template))
    result = render(template, {key: f'filled {key}' for key in keys})
    assert '{{' not in result
    with pytest.raises(ValueError):
        render(template, {})


def test_archived_arithmetic():
    require_runs('runs/multigpu')
    parse = load('analyze_scaling_50').parse
    rows = [parse(ROOT / f'runs/multigpu/ddp-{n}.txt') for n in (1, 2, 4)]
    assert [r['tokens_per_update'] for r in rows] == [1024, 2048, 4096]
    assert rows[2]['rate'] / rows[0]['rate'] / 4 == pytest.approx(0.331, abs=0.0005)
    assert rows[2]['rate'] < rows[1]['rate']


def test_parser_rejects_incomplete_run(tmp_path):
    parse = load('analyze_scaling_50').parse
    path = tmp_path / 'incomplete.txt'
    path.write_text('world 1; 100 params; 8 tokens/step\nstep 25 loss 2.0 1.0s 200 tok/s\n')
    with pytest.raises(ValueError, match='incomplete'):
        parse(path)


def test_extraction_preserves_model(tmp_path):
    load('build_public_50').build(tmp_path)
    assert (tmp_path / 'src/lab_gpt_public/model.py').read_bytes() == (ROOT / 'code/lab_gpt/my_gpt.py').read_bytes()


def test_standalone_command_from_foreign_directory(tmp_path):
    require_runs('runs/50')
    env = {**os.environ, 'PYTHONPATH': str(PACKAGE / 'src'), 'OMP_NUM_THREADS': '4', 'PYTHONDONTWRITEBYTECODE': '1'}
    output = tmp_path / 'measurement.json'
    result = subprocess.run([sys.executable, '-m', 'lab_gpt_public.experiment',
                             '--config', str(PACKAGE / 'configs/smoke.json'), '--out', str(output)],
                            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    data = json.loads(output.read_text())
    assert data['device'] == 'cpu'
    for row in data['rows']:
        if row['update']:
            assert row['ratio'] < .5
        else:
            assert row['ratio'] == 1.


def test_package_invariants():
    require_runs('runs/50')
    # Reuse the actual standalone suite rather than asserting only file presence.
    # no:cacheprovider: the recorded package under runs/ must not gain a .pytest_cache.
    result = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'tests'], cwd=PACKAGE,
                            env={**os.environ, 'OMP_NUM_THREADS': '4', 'PYTHONDONTWRITEBYTECODE': '1'}, capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_documents_and_workflow():
    chapter = (ROOT / 'tutorial/50_producing_public_work.md').read_text()
    for marker in ('🧠 Think:', '🔬 Do:', '🛠 Build:', '🗣 Speak:', '📓 Act:'):
        assert marker in chapter
    for name in ('post_checklist.md', 'code_review_checklist.md', 'portfolio_tracker.md'):
        assert (HERE / name).read_text().strip()
    assert 'results not imported into this template' in (HERE / 'paper_skeleton/main.tex').read_text()
    require_runs('runs/50')
    assert len((ROOT / 'runs/50/post_ddp_scaling.md').read_text().split()) == 1200
    assert '<table>' in (PACKAGE / 'README.html').read_text()
    workflow = (PACKAGE / '.github/workflows/cpu.yml').read_text()
    assert 'make test lint reproduce' in workflow
    assert 'contents: read' in workflow
