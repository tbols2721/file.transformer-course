"""Skip guard for tests that check recorded chapter artefacts under runs/.

runs/ holds the outputs a chapter was written from (sweeps, checkpoints, logs).
It lives in the authoritative local checkout and is not mirrored to every
machine (e.g. the DGX Spark copy is rsynced without it). A test that compares
against those recordings can only mean something where they exist, so it
skips -- with the reason printed by `pytest -rs` -- when the artefact
directory is absent. If the directory IS present, nothing is skipped: a
missing or changed file inside it still fails the test.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def require_runs(*dirs):
    """Skip the calling test unless every runs/<dir> artefact directory exists."""
    missing = [d for d in dirs if not (ROOT / d).is_dir()]
    if missing:
        caller = sys._getframe(1).f_code.co_name  # name the test: -rs reports this file's line
        pytest.skip(f"{caller}: recorded artefacts {', '.join(missing)} absent on this machine "
                    "(runs/ is not mirrored here; this check runs in the checkout "
                    "where the chapter's runs were recorded)")


def _gitignored(paths):
    """The subset of repo-relative ``paths`` that git ignores (empty outside a checkout)."""
    import subprocess
    try:
        result = subprocess.run(['git', 'check-ignore', '--stdin'], cwd=ROOT, text=True,
                                input=''.join(p + '\n' for p in paths), capture_output=True)
        if result.returncode == 128 and (ROOT / '.gitignore').is_file():
            # A copy of the tree without .git (git archive, rsync of tracked files) still carries
            # .gitignore. Ask git to apply it through an empty throwaway repository.
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                subprocess.run(['git', 'init', '-q', tmp], check=True, capture_output=True)
                result = subprocess.run(['git', '--git-dir', f'{tmp}/.git', '--work-tree', str(ROOT),
                                         'check-ignore', '--stdin'], cwd=ROOT, text=True,
                                        input=''.join(p + '\n' for p in paths), capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        return set()
    return set(result.stdout.splitlines()) if result.returncode in (0, 1) else set()


def require_ignored_files(*paths, how):
    """Skip when gitignored recorded files (checkpoints, ``*.pt``) are absent; fail otherwise.

    A fresh clone has the tracked JSON and logs of a run but not its ignored checkpoints.
    A missing file that git would track is a real defect and fails the test; ``how`` tells
    the reader where the ignored file comes from.
    """
    absent = [p for p in paths if not (ROOT / p).exists()]
    if not absent:
        return
    ignored = _gitignored(absent)
    tracked_missing = [p for p in absent if p not in ignored]
    assert not tracked_missing, f'missing recorded files git should track: {tracked_missing}'
    caller = sys._getframe(1).f_code.co_name
    pytest.skip(f'{caller}: {len(absent)} gitignored checkpoint(s) absent on this checkout '
                f'(first: {absent[0]}); {how}')
