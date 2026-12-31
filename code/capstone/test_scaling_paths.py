"""scaling.py: the plot lands in the reader's folder and --root moves the capA-* runs (CPU only)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load():
    spec = importlib.util.spec_from_file_location('capstone_scaling_paths', ROOT / 'code/capstone/scaling.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_defaults_and_chapter_agree():
    module = load()
    args = module.build_parser().parse_args(['plot'])
    assert args.out == 'work/chapters/ch37' and args.root is None
    chapter = (ROOT / 'tutorial/37_capstone_training_runs.md').read_text()
    assert f'cat {args.out}/A_throughput.csv' in chapter
    assert f'writes `{args.out}/A_loss.png`' in chapter
    assert 'cat runs/capstone/A_throughput.csv' not in chapter


def test_train_and_plot_stay_under_the_given_folders(tmp_path, monkeypatch):
    pytest.importorskip('matplotlib')
    monkeypatch.delenv('EXPERIMENT_ROOT', raising=False)
    tracked = [ROOT / 'runs/capstone/A_loss.png', ROOT / 'runs/capstone/A_throughput.csv']
    before = [(p.stat().st_mtime_ns, p.stat().st_size) for p in tracked]
    author_runs = sorted(p.name for p in (ROOT / 'runs/36').iterdir())
    module = load()
    runs, out = tmp_path / 'runs', tmp_path / 'plots'
    import nvidia.run_experiment as runner
    monkeypatch.setattr(runner, 'make_run_dir', runner.make_run_dir)  # restored after the test
    module.main(['train', '--steps', '2', '--tag', 'unit', '--root', str(runs)])
    run = runs / 'capA-small-lr0.001-unit'
    assert (run / 'done.json').exists() and (run / 'ckpt/last.pt').exists()
    module.main(['plot', '--root', str(runs), '--out', str(out)])
    table = (out / 'A_throughput.csv').read_text().splitlines()
    assert table[0].startswith('run,tokens_per_step') and table[1].startswith('capA-small-lr0.001-unit,4096,2,')
    assert (out / 'A_loss.png').stat().st_size > 1000
    assert [(p.stat().st_mtime_ns, p.stat().st_size) for p in tracked] == before
    assert sorted(p.name for p in (ROOT / 'runs/36').iterdir()) == author_runs


def test_small_lab_output_root_is_the_readers():
    script = ROOT / 'code/local_llms/small_lab.sh'
    text = script.read_text()
    assert 'runs/56/$label' not in text and '--output_path runs/56' not in text and 'mkdir -p runs/56' not in text
    shown = subprocess.run(['bash', str(script), '--print-out'], capture_output=True, text=True, timeout=20,
                           env={'PATH': '/usr/bin:/bin'})
    assert shown.stdout.strip() == str(ROOT / 'work/chapters/ch56')
    shown = subprocess.run(['bash', str(script), '--print-out'], capture_output=True, text=True, timeout=20,
                           env={'PATH': '/usr/bin:/bin', 'CH56_OUT': 'elsewhere/x'})
    assert shown.stdout.strip() == str(ROOT / 'elsewhere/x')
    assert '`work/chapters/ch56/`' in (ROOT / 'tutorial/56_running_local_llms.md').read_text()
