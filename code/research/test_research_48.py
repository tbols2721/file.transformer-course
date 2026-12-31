"""CPU tests for forecast preservation, arithmetic and reusable Chapter 48 artifacts."""
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import pytest

from runs_artefacts import require_ignored_files, require_runs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

exp = load('taste_experiment')
render = load('render_template')


def test_brier_scoring_and_invalid_inputs():
    assert exp.brier(.8, 1) == pytest.approx(.04)
    assert exp.brier(.8, 0) == pytest.approx(.64)
    assert exp.brier(1, 1) == 0
    with pytest.raises(ValueError): exp.brier(1.2, 1)


def test_prediction_refuses_overwrite(tmp_path):
    exp.register(tmp_path)
    before = (tmp_path / 'prediction.json').read_bytes()
    with pytest.raises(FileExistsError): exp.register(tmp_path)
    assert (tmp_path / 'prediction.json').read_bytes() == before


def test_summary_uses_final_not_best(tmp_path):
    exp.register(tmp_path)
    for seed in [0, 1, 2]:
        for lr, val in [(.001, 4.0), (.003, 3.5)]:
            d = tmp_path / f'lr{lr}-s{seed}'
            d.mkdir()
            (d / 'done.json').write_text(json.dumps({'step':60, 'best_val':1.0}))
            rows = [{'step':20, 'val_loss':1.0}, {'step':60, 'val_loss':val}]
            (d / 'metrics.jsonl').write_text('\n'.join(map(json.dumps, rows)))
    assert exp.summarize(tmp_path) == pytest.approx(-.5)
    assert 'interval_hit=False' in (tmp_path / 'summary.txt').read_text()
    (tmp_path / 'lr0.001-s0/done.json').write_text('{"step": 20}')
    with pytest.raises(AssertionError, match='incomplete'): exp.summarize(tmp_path)


@pytest.mark.parametrize('name', ['taste_experiment', 'taste_inventory'])
def test_cli_help(name):
    p = subprocess.run([sys.executable, str(HERE / f'{name}.py'), '--help'],
                       capture_output=True, text=True, timeout=10)
    assert p.returncode == 0
    assert 'usage:' in p.stdout


@pytest.mark.parametrize('name', ['pitch_template', 'taste_log', 'calibration_results_template',
                                 'taste_portfolio_readme', 'taste_speaking_template'])
def test_templates_render(name):
    text = (HERE / f'{name}.md').read_text()
    slots = render.slots(text)
    assert slots
    rendered = render.render(text, {slot: f'filled-{slot.lower()}' for slot in slots})
    assert not render.slots(rendered)
    assert all(f'filled-{slot.lower()}' in rendered for slot in slots)


def test_funnel_and_inventory():
    require_runs('runs/48')
    rows = json.loads((ROOT / 'runs/48/questions.json').read_text())
    assert len(rows) == len({r['id'] for r in rows}) == 30
    for prefix in 'GQD': assert sum(r['id'].startswith(prefix) for r in rows) == 10
    assert all(len(r['scores']) == 4 and all(0 <= s <= 3 for s in r['scores']) for r in rows)
    inventory = load('taste_inventory').newest()
    assert len(inventory) == 10
    assert all((ROOT / 'paper/explainers' / name).is_file() for name in inventory)


def test_chapter_contract():
    s = (ROOT / 'tutorial/48_research_taste.md').read_text()
    assert len(re.findall(r'^> \*\*Mental model\*\*', s, re.M)) == 7
    for icon in ['🧠 Think:', '🔬 Do:', '🛠 Build:', '🗣 Speak:', '📓 Act:']:
        assert s.count('### ' + icon) == 1
    assert s.rstrip().endswith('Next: [Chapter 49: Reproducing papers: the fastest way to learn, and your first public work →](49_reproducing_papers.md)')
    require_runs('runs/48')
    raw = (ROOT / 'runs/48/calibration/summary.txt').read_text().strip()
    assert raw in s
    abstract = (ROOT / 'runs/48/abstract.md').read_text().strip()
    assert len(abstract.split()) == 150


def test_reference_run_contract_and_matched_controls():
    require_runs('runs/48')
    base = ROOT / 'runs/48/calibration'
    checkpoints = []
    for seed in [0, 1, 2]:
        configs = []
        for lr in [.001, .003]:
            run_dir = base / f'lr{lr}-s{seed}'
            cfg = json.loads((run_dir / 'config.json').read_text())
            assert cfg['device'] == 'cpu' and cfg['seed'] == seed
            assert cfg['steps'] == 60 and not cfg['bf16']
            rows = [json.loads(line) for line in (run_dir / 'metrics.jsonl').read_text().splitlines()]
            assert [row['step'] for row in rows] == [20, 40, 60]
            assert (run_dir / 'env.txt').is_file()
            checkpoints.append(str((run_dir / 'ckpt/last.pt').relative_to(ROOT)))
            cfg.pop('lr'); cfg.pop('name')
            configs.append(cfg)
        assert configs[0] == configs[1]
    # runs/**/ckpt/ is gitignored: present where the reference ran, absent on a fresh clone.
    require_ignored_files(*checkpoints, how='runs/**/ckpt/ is gitignored and exists only in the checkout '
                          'that ran the reference; your own run under --out writes its own ckpt/last.pt')


def test_register_keeps_reader_forecast_and_rejects_invalid(tmp_path):
    exp.register(tmp_path/'reader', probability=.35, predicted_delta=.07, interval=(-.1, .2))
    record = json.loads((tmp_path/'reader/prediction.json').read_text())
    assert (record['probability'], record['predicted_delta'], record['interval']) == (.35, .07, [-.1, .2])
    for probability, delta, interval in [(1.1, 0, (0, 1)), (.5, float('nan'), (0, 1)), (.5, 0, (1, 0))]:
        with pytest.raises(ValueError):
            exp.register(tmp_path/'bad', probability, delta, interval)
    assert not (tmp_path/'bad').exists()
