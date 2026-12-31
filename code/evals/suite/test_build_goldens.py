"""Check maintenance CLI parsing without training or replacing any oracle."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from . import build_goldens
from .support import ROOT

pytestmark = [pytest.mark.unit, pytest.mark.regression]


def test_help_exits_without_writing(tmp_path):
    result = subprocess.run(
        [sys.executable, '-m', 'evals.suite.build_goldens', '--help'],
        cwd=tmp_path, capture_output=True, text=True, timeout=30,
        env={**os.environ, 'PYTHONPATH': str(ROOT / 'code'), 'OMP_NUM_THREADS': '4'},
    )
    assert result.returncode == 0, result.stderr
    assert '--out' in result.stdout and '--device' in result.stdout
    assert list(tmp_path.iterdir()) == []


def test_help_exits_before_filesystem_or_training_calls(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['build_goldens', '--help'])

    def unexpected(*args, **kwargs):
        pytest.fail('help must exit before filesystem or training calls')

    for name in ('mkdir', 'open', 'write_text'):
        monkeypatch.setattr(Path, name, unexpected)
    for name in ('command', 'tiny_translation_data', 'snapshot', 'write'):
        monkeypatch.setattr(build_goldens, name, unexpected)
    monkeypatch.setattr(build_goldens.shutil, 'copyfile', unexpected)
    for name in ('load', 'save'):
        monkeypatch.setattr(build_goldens.torch, name, unexpected)
    with pytest.raises(SystemExit) as error:
        build_goldens.main()
    assert error.value.code == 0


@pytest.mark.parametrize('output', [None, 'scratch/build', 'absolute',
                                  'work/chapters/ch62/custom', 'runs-not-evidence/build',
                                  'safe-symlink'])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_output_and_device_reach_training(tmp_path, monkeypatch, output, device):
    # Redirect ROOT as well as --out: the canonical destination is independent of --out.
    root = tmp_path / 'repo'
    (root / 'code/evals/suite').mkdir(parents=True)
    monkeypatch.setattr(build_goldens, 'ROOT', root)
    expected = root / 'work/chapters/ch62/build'
    argv = ['build_goldens', '--device', device]
    if output is not None:
        if output == 'safe-symlink':
            target = tmp_path / 'temporary-output'
            target.mkdir()
            (root / 'safe-output').symlink_to(target, target_is_directory=True)
            expected = target / 'build'
            argv += ['--out', 'safe-output/build']
        else:
            expected = tmp_path / 'absolute' if output == 'absolute' else root / output
            argv += ['--out', str(expected) if output == 'absolute' else output]
    monkeypatch.setattr(sys, 'argv', argv)

    class TrainingReached(Exception):
        pass

    def stop_before_training(args, log):
        assert args[args.index('--data') + 1] == expected / 'periodic.txt'
        assert args[args.index('--out') + 1] == expected / 'gpt-0'
        assert args[args.index('--device') + 1] == device
        assert log == expected / 'gpt-0.log'
        raise TrainingReached

    monkeypatch.setattr(build_goldens, 'command', stop_before_training)
    with pytest.raises(TrainingReached):
        build_goldens.main()
    assert (expected / 'periodic.txt').read_text() == ('abcdefghijklmnop ' * 100) + '\n'
    assert list((root / 'code/evals/suite/goldens').iterdir()) == []


@pytest.mark.parametrize('output', ['runs-root', 'direct', 'relative', 'absolute',
                                  'traversal', 'symlink-relative', 'symlink-absolute',
                                  'dangling-symlink'])
def test_author_evidence_output_rejected_before_side_effects(tmp_path, monkeypatch,
                                                           capsys, output):
    root = tmp_path / 'repo'
    author = root / 'runs/research/reference/ch62'
    author.mkdir(parents=True)
    (root / 'work').mkdir()
    (root / 'work/author-alias').symlink_to(author, target_is_directory=True)
    external_alias = tmp_path / 'author-alias'
    external_alias.symlink_to(author, target_is_directory=True)
    (root / 'work/dangling-alias').symlink_to(author / 'missing', target_is_directory=True)
    paths = {
        'runs-root': 'runs',
        'direct': 'runs/research/reference/ch62/build',
        'relative': './runs/research/reference/ch62/build',
        'absolute': str(author / 'build'),
        'traversal': 'work/../runs/research/reference/ch62/build',
        'symlink-relative': 'work/author-alias/build',
        'symlink-absolute': str(external_alias / 'build'),
        'dangling-symlink': 'work/dangling-alias/build',
    }
    monkeypatch.setattr(build_goldens, 'ROOT', root)
    monkeypatch.setattr(sys, 'argv', ['build_goldens', '--out', paths[output]])
    before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob('*'))
    calls = []

    def unexpected(*args, **kwargs):
        calls.append((args, kwargs))
        pytest.fail('author-evidence output reached a filesystem or training call')

    # Setup above uses only synthetic temporary roots. No write/training operation
    # may be reached below, including canonical destination creation or checkpoint IO.
    for name in ('mkdir', 'open', 'write_text'):
        monkeypatch.setattr(Path, name, unexpected)
    for name in ('command', 'tiny_translation_data', 'snapshot', 'write'):
        monkeypatch.setattr(build_goldens, name, unexpected)
    monkeypatch.setattr(build_goldens.shutil, 'copyfile', unexpected)
    for name in ('load', 'save'):
        monkeypatch.setattr(build_goldens.torch, name, unexpected)
    with pytest.raises(SystemExit) as error:
        build_goldens.main()
    assert error.value.code == 2
    assert 'runs/ (author evidence)' in capsys.readouterr().err
    assert calls == []
    assert sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob('*')) == before


@pytest.mark.parametrize('args', [['--out'], ['--device', 'invalid'], ['--unknown']])
def test_invalid_arguments_exit_before_writing(tmp_path, monkeypatch, args):
    monkeypatch.setattr(build_goldens, 'ROOT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['build_goldens', *args])
    with pytest.raises(SystemExit) as error:
        build_goldens.main()
    assert error.value.code == 2
    assert list(tmp_path.iterdir()) == []
