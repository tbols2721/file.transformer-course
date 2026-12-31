"""
test_brev_scripts.py -- Chapter 34: the two Brev shell scripts parse, print help, and dry-run without
touching the network, a GPU or any cloud account.

Run:
    python -m pytest code/nvidia/test_brev_scripts.py -q
"""

import os
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
BOOTSTRAP = HERE / "brev_bootstrap.sh"
SYNC = HERE / "brev_sync.sh"


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120, **kw)


@pytest.mark.parametrize("script", [BOOTSTRAP, SYNC])
def test_bash_syntax_is_clean(script):
    r = run(["bash", "-n", str(script)])
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("script", [BOOTSTRAP, SYNC])
def test_help_prints_usage_and_exits_zero(script):
    r = run(["bash", str(script), "--help"])
    assert r.returncode == 0, r.stderr
    assert "Chapter 34" in r.stdout
    assert "--dry-run" in r.stdout


def test_sync_without_arguments_prints_usage_and_exits_2():
    r = run(["bash", str(SYNC)])
    assert r.returncode == 2
    assert "push" in r.stdout and "pull" in r.stdout


def test_sync_rejects_unknown_action():
    r = run(["bash", str(SYNC), "--dry-run", "frobnicate", "some-instance"])
    assert r.returncode == 2
    assert "push or pull" in r.stderr


def test_bootstrap_dry_run_on_an_empty_directory_changes_nothing(tmp_path):
    """No repo, no GPU, no network: the dry run must still walk every step and write nothing."""
    before = sorted(p.name for p in tmp_path.iterdir())
    env = dict(os.environ, BREV_DIR=str(tmp_path / "nothing-here"))
    r = run(["bash", str(BOOTSTRAP), "--dry-run"], env=env, cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert "DRY RUN" in out
    assert "not found" in out                      # step 1: no repo
    assert "would write" in out                    # step 5: .brev_env.sh only printed
    assert "HF_HOME" in out
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert not (tmp_path / ".brev_env.sh").exists()


def test_bootstrap_rejects_bad_mode():
    r = run(["bash", str(BOOTSTRAP), "--dry-run", "--mode", "conda"])
    assert r.returncode == 2
    assert "--mode" in r.stderr


def test_default_pull_brings_the_lesson_folders_home(tmp_path):
    """A stand-in rsync records its arguments: the default pull asks for code/wmt14/runs, runs and work/chapters."""
    import shutil
    repo = tmp_path / "repo"
    (repo / "code/nvidia").mkdir(parents=True)
    script = repo / "code/nvidia/brev_sync.sh"
    shutil.copy2(SYNC, script)
    stand_ins = tmp_path / "bin"
    stand_ins.mkdir()
    (stand_ins / "rsync").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "${@: -2:1} -> ${@: -1}" >> "$RSYNC_LOG"\n')
    (stand_ins / "rsync").chmod(0o755)
    log = tmp_path / "rsync.log"
    env = dict(os.environ, PATH=f"{stand_ins}:{os.environ['PATH']}", RSYNC_LOG=str(log))
    env.pop("BREV_DIR", None)
    r = run(["bash", str(script), "--dry-run", "pull", "box"], env=env)
    assert r.returncode == 0, r.stderr
    dest = f"{repo}/runs/brev/box"
    assert log.read_text().splitlines() == [
        f"box:workspace/file.transformer/code/wmt14/runs/ -> {dest}/wmt14_runs/",
        f"box:workspace/file.transformer/runs/ -> {dest}/runs/",
        f"box:workspace/file.transformer/work/chapters/ -> {dest}/work/chapters/",
    ]
    assert not (repo / "runs").exists()                                # a dry run creates no folder
    log.unlink()
    r = run(["bash", str(script), "pull", "box", "runs/capstone/B-full"], env=env)   # explicit paths: only those
    assert log.read_text().splitlines() == [f"box:workspace/file.transformer/runs/capstone/B-full/ -> {dest}/runs/capstone/B-full/"]
    assert (repo / "runs/brev/box/runs/capstone/B-full").is_dir()
    help_text = run(["bash", str(script), "--help"]).stdout
    assert "work/chapters" in help_text and "set -euo pipefail" not in help_text
