"""Starter contracts: safe destinations, retained work, and journal receipts."""
import importlib.util
from pathlib import Path
import shutil

import pytest

spec = importlib.util.spec_from_file_location('research_start', Path(__file__).with_name('start.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def root(tmp_path):
    source = Path(__file__).parent
    templates = tmp_path / 'code/research'
    templates.mkdir(parents=True)
    for name in ('notes_template.md', 'research_log_template.md'):
        shutil.copy(source / name, templates / name)
    index = tmp_path / 'work/chapters/README.md'
    index.parent.mkdir(parents=True)
    index.write_text('- ch07: results.md; done when controls pass.\n')
    return tmp_path


@pytest.mark.parametrize(('kind','name','relative'), [
    ('ch07', None, 'chapters/ch07'), ('ch27b', None, 'chapters/ch27b'),
    ('day0/git', None, 'day0/git'), ('phd', None, 'phd'),
    ('diagnostic', None, 'diagnostic/2026-10-07'),
    ('paper', '1706.03762', 'papers/1706.03762'), ('project', 'my-study', 'projects/my-study')])
def test_start_layout_and_journal(root, kind, name, relative):
    target = module.start(kind, name, root=root, today='2026-10-07')
    assert target == root / 'work' / relative
    assert kind in (root / 'work/journal.md').read_text()
    if kind == 'diagnostic':
        # A test, not a lesson: one score sheet, no lesson scaffold.
        sheet = (root / 'work/diagnostic/2026-10-07/scores.md').read_text()
        assert 'Prediction (before starting)' in sheet and '/40' in sheet
        assert not (root / 'work/diagnostic/2026-10-07/log.md').exists()
        assert not (root / 'work/diagnostic/2026-10-07.md').exists()
        return
    assert 'Prediction (write before running' in (target / 'log.md').read_text()
    assert '2026-10-07' in (target / 'notes.md').read_text()
    for folder in ('code', 'notebooks', 'figures', 'speak'):
        assert (target / folder / 'README.md').is_file()
    assert (target / 'critique.md').is_file()
    assert (target / 'speak/abstract.md').is_file()


def test_existing_work_never_overwritten(root, capsys):
    target = module.start('ch07', root=root)
    assert 'done when controls pass' in capsys.readouterr().out
    (target / 'log.md').write_text('My prediction')
    journal = (root / 'work/journal.md').read_bytes()
    with pytest.raises(FileExistsError):
        module.start('ch07', root=root)
    assert (target / 'log.md').read_text() == 'My prediction'
    assert (root / 'work/journal.md').read_bytes() == journal


@pytest.mark.parametrize(('kind','name'), [('project','../escape'),('day0/../../escape',None),('ch07','extra'),('paper','/tmp/escape')])
def test_invalid_destination(root,kind,name):
    with pytest.raises(ValueError):
        module.start(kind,name,root=root)
    assert not (root / 'work/journal.md').exists()


def test_symlink_cannot_write_author_evidence(root):
    evidence = root / 'runs/example'
    evidence.mkdir(parents=True)
    (root / 'work/chapters/ch07').symlink_to(evidence, target_is_directory=True)
    with pytest.raises(ValueError):
        module.start('ch07', root=root)
    assert not list(evidence.iterdir())
