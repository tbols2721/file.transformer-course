"""Chapters 47-49: default outputs stay out of tracked figures and the runs/ references."""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'code/lab_gpt'))


def load(name):
    spec = importlib.util.spec_from_file_location(f'output_defaults_{name}', ROOT / f'code/research/{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stamp(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def test_ch47_analyze_default_figure_goes_beside_the_readers_output(tmp_path):
    pytest.importorskip('matplotlib')
    module = load('ch47_experiment')
    tracked = ROOT / 'tutorial/figures/47_lr_screen.png'
    before = stamp(tracked)
    out = tmp_path / 'sweep'
    out.mkdir()
    shutil.copy(ROOT / 'runs/47/sweep/summary.json', out / 'summary.json')
    module.main(['analyze', '--out', str(out)])
    assert (out / 'lr_screen.png').stat().st_size > 5_000
    assert stamp(tracked) == before
    module.main(['analyze', '--out', str(out), '--figure', str(tmp_path / 'named.png')])
    assert (tmp_path / 'named.png').exists() and stamp(tracked) == before
    chapter = (ROOT / 'tutorial/47_how_research_works.md').read_text()
    assert "the default rewrites the chapter's figure" not in chapter
    assert 'saves `lr_screen.png` inside `--out`' in chapter


def test_ch49_analyze_default_figure_is_the_readers(tmp_path, capsys):
    pytest.importorskip('matplotlib')
    module = load('scaling49')
    tracked = ROOT / 'tutorial/figures/49_scaling_frontier.png'
    before = stamp(tracked)
    captured = {}
    original = module.analyze
    module.analyze = lambda args: captured.update(vars(args))
    try:
        module.main(['analyze'])
    finally:
        module.analyze = original
    assert captured['figure'] == ROOT / 'work/chapters/ch49/frontier.png'
    assert captured['runs'] == ROOT / 'work/chapters/ch49/grid'
    module.main(['analyze', '--runs', str(ROOT / 'runs/49/grid'), '--out', str(tmp_path / 'a'),
                 '--figure', str(tmp_path / 'frontier.png')])
    assert (tmp_path / 'frontier.png').stat().st_size > 5_000 and (tmp_path / 'a/summary.json').exists()
    assert stamp(tracked) == before
    chapter = (ROOT / 'tutorial/49_reproducing_papers.md').read_text()
    assert '`analyze` saves its figure as `work/chapters/ch49/frontier.png`' in chapter
    assert 'still writes the tracked' not in chapter


def test_ch48_summarize_never_rewrites_an_existing_summary(tmp_path, capsys):
    module = load('taste_experiment')
    reference = ROOT / 'runs/48/calibration'
    before = stamp(reference / 'summary.txt')
    # The recorded metrics reproduce the recorded summary, which is left untouched.
    module.main(['summarize'])
    assert stamp(reference / 'summary.txt') == before
    assert capsys.readouterr().out == (reference / 'summary.txt').read_text()

    mine = tmp_path / 'mine'
    shutil.copytree(reference, mine)
    (mine / 'summary.txt').write_text('an earlier, different summary\n')
    with pytest.raises(SystemExit, match='exists and differs'):
        module.main(['summarize', '--out', str(mine)])
    assert (mine / 'summary.txt').read_text() == 'an earlier, different summary\n'
    module.main(['summarize', '--out', str(mine), '--summary', str(tmp_path / 'copy.txt')])
    assert (tmp_path / 'copy.txt').read_text() == (reference / 'summary.txt').read_text()
    (mine / 'summary.txt').unlink()
    module.main(['summarize', '--out', str(mine)])
    assert (mine / 'summary.txt').read_text() == (reference / 'summary.txt').read_text()
    assert 'All three steps refuse to overwrite' in (ROOT / 'tutorial/48_research_taste.md').read_text()
