"""Offline restoration must preserve provenance and existing files."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / 'courses/missing_semester/restore_static.py'
spec = importlib.util.spec_from_file_location('restore_static', SCRIPT)
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


@pytest.fixture
def sample(tmp_path, monkeypatch):
    source, root = tmp_path / 'source', tmp_path / 'course'
    source.mkdir()
    subprocess.run(['git', 'init', '-q', str(source)], check=True)
    (source / 'static').mkdir()
    (source / 'static/a.txt').write_bytes(b'authored test fixture\n')
    subprocess.run(['git', '-C', str(source), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(source), '-c', 'user.name=Test', '-c',
                    'user.email=test@example.invalid', 'commit', '-qm', 'fixture'], check=True)
    pin = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD']).decode().strip()
    monkeypatch.setattr(recovery, 'PIN', pin)
    digest = hashlib.sha256(b'authored test fixture\n').hexdigest()
    for edition in ('', '2026/'):
        manifest = root / edition / 'provenance/assets-sha256.json'
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({'assets/static/a.txt': digest}))
    return root, source


def test_restore_plan_apply_and_repeat(sample):
    root, source = sample
    assert recovery.restore(root, source)['missing'] == 2
    assert not (root / 'assets').exists()
    assert recovery.restore(root, source, True)['missing'] == 2
    assert recovery.restore(root, source, True)['missing'] == 0


def test_existing_mismatch_prevents_all_writes(sample):
    root, source = sample
    target = root / '2026/assets/static/a.txt'
    target.parent.mkdir(parents=True)
    target.write_text('keep me')
    with pytest.raises(ValueError, match='Existing hash mismatch'):
        recovery.restore(root, source, True)
    assert target.read_text() == 'keep me'
    assert not (root / 'assets').exists()


def test_upstream_mismatch_prevents_writes(sample):
    root, source = sample
    manifest = root / '2026/provenance/assets-sha256.json'
    manifest.write_text(json.dumps({'assets/static/a.txt': '0' * 64}))
    with pytest.raises(ValueError, match='Upstream hash mismatch'):
        recovery.restore(root, source, True)
    assert not (root / 'assets').exists()


@pytest.mark.parametrize('relative', ['assets/static/../../../../escape', 'assets/static/a.txt'])
def test_unsafe_destination_rejected(sample, relative):
    root, source = sample
    (root / 'assets').symlink_to(source, target_is_directory=True)
    manifest = root / 'provenance/assets-sha256.json'
    manifest.write_text(json.dumps({relative: '0' * 64}))
    with pytest.raises(ValueError, match='Unsafe manifest path|Symlink destination'):
        recovery.restore(root, source, True)


def test_missing_object_fails_offline(sample, monkeypatch):
    root, source = sample
    monkeypatch.setattr(recovery, 'PIN', '0' * 40)
    with pytest.raises(subprocess.CalledProcessError):
        recovery.restore(root, source, True)
    assert not (root / 'assets').exists()


def test_size_limit_prevents_writes(sample, monkeypatch):
    root, source = sample
    monkeypatch.setattr(recovery, 'MAX_BYTES', 1)
    with pytest.raises(ValueError, match='size limit'):
        recovery.restore(root, source, True)
    assert not (root / 'assets').exists()


def test_publish_never_overwrites_a_new_destination(sample, monkeypatch):
    root, source = sample
    real_link = recovery.os.link

    def concurrent_create(temporary, destination):
        destination.write_text('concurrent writer')
        real_link(temporary, destination)

    monkeypatch.setattr(recovery.os, 'link', concurrent_create)
    with pytest.raises(FileExistsError):
        recovery.restore(root, source, True)
    target = root / 'assets/static/a.txt'
    assert target.read_text() == 'concurrent writer'
    assert list(target.parent.iterdir()) == [target]


def test_promisor_missing_blob_does_not_invoke_remote_helper(sample, tmp_path, monkeypatch):
    root, source = sample
    oid = subprocess.check_output(
        ['git', '-C', str(source), 'rev-parse', f'{recovery.PIN}:static/a.txt']
    ).decode().strip()
    # Simulate a partial clone with a promised but unavailable loose blob.
    for key, value in [('core.repositoryformatversion', '1'),
                       ('extensions.partialclone', 'origin'),
                       ('remote.origin.promisor', 'true'),
                       ('remote.origin.partialclonefilter', 'blob:none'),
                       ('remote.origin.url', 'sentinel::unused')]:
        subprocess.run(['git', '-C', str(source), 'config', key, value], check=True)
    (source / '.git/objects' / oid[:2] / oid[2:]).unlink()
    marker = tmp_path / 'remote-was-invoked'
    helper = tmp_path / 'git-remote-sentinel'
    helper.write_text('#!/bin/sh\n: > "$RECOVERY_FETCH_MARKER"\nexit 99\n')
    helper.chmod(0o755)
    monkeypatch.setenv('RECOVERY_FETCH_MARKER', str(marker))
    monkeypatch.setenv('PATH', str(tmp_path) + recovery.os.pathsep + recovery.os.environ['PATH'])
    with pytest.raises(subprocess.CalledProcessError):
        recovery.restore(root, source, True)
    assert not marker.exists()
    assert not (root / 'assets').exists()
    # Positive control: the fixture really would invoke its local sentinel
    # if lazy fetching and this fake protocol were allowed. No network code runs.
    control = subprocess.run(
        ['git', '-C', str(source), 'cat-file', '-t', oid],
        env=dict(recovery.os.environ, GIT_ALLOW_PROTOCOL='sentinel', GIT_NO_LAZY_FETCH='0'),
        capture_output=True, timeout=10,
    )
    assert control.returncode != 0
    assert marker.exists()
