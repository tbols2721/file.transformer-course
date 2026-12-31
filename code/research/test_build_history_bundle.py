"""Synthetic Git repositories test packaging, never stand in for course history."""
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "courses/missing_semester/build_history_bundle.py"
if not SCRIPT.is_file():
    # courses/ is tracked, but a partial copy of the tree (the Spark mirror) leaves it out.
    # In a full checkout a missing packaging script is a defect: say so instead of skipping.
    if (ROOT / "courses").is_dir():
        raise FileNotFoundError(f"{SCRIPT.relative_to(ROOT)} is missing from a checkout that has courses/")
    pytest.skip("history-bundle packaging tests not run: this copy has no courses/ directory, and the script "
                "under test is courses/missing_semester/build_history_bundle.py; restore the tracked shelf "
                "from a clone with `git archive HEAD courses | tar -x -C <copy>`", allow_module_level=True)
spec = importlib.util.spec_from_file_location("history_bundle", SCRIPT)
history = importlib.util.module_from_spec(spec)
spec.loader.exec_module(history)


def command(*args, cwd=None):
    return subprocess.run(["git", *map(str, args)], cwd=cwd, check=True,
                          capture_output=True, text=True).stdout.strip()


def snapshot(path):
    return {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in path.rglob("*") if p.is_file()}


@pytest.fixture
def original(tmp_path):
    source = tmp_path / "original"
    command("init", "--quiet", source)
    command("config", "user.name", "Packaging Test", cwd=source)
    command("config", "user.email", "test@example.invalid", cwd=source)
    pins = []
    for content in ("first\n", "second\n", "later unrelated version\n"):
        (source / "lesson.txt").write_text(content)
        command("add", "lesson.txt", cwd=source)
        command("commit", "--quiet", "-m", content.strip(), cwd=source)
        pins.append(command("rev-parse", "HEAD", cwd=source))
    command("remote", "add", "origin", "https://example.invalid/never-contact", cwd=source)
    return source, pins


@pytest.mark.parametrize("bare", [False, True])
def test_exact_pinned_history_is_standalone_and_source_unchanged(original, tmp_path, bare):
    source, pins = original
    if bare:
        mirror = tmp_path / "mirror.git"
        command("clone", "--quiet", "--bare", source, mirror)
        source = mirror
    before = snapshot(source)
    output = tmp_path / "result.bundle"
    history.build(source, output, pinned=pins[1])
    assert snapshot(source) == before
    restored = tmp_path / "restored"
    command("clone", "--quiet", output, restored)
    assert command("rev-list", "--count", "HEAD", cwd=restored) == "2"
    assert command("rev-parse", "HEAD", cwd=restored) == pins[1]
    assert (restored / "lesson.txt").read_text() == "second\n"
    command("fsck", "--full", "--strict", cwd=restored)
    assert not list(tmp_path.glob(".history-*"))


def test_existing_output_is_preserved(original, tmp_path):
    source, pins = original
    output = tmp_path / "existing"
    output.write_bytes(b"authentic existing payload")
    with pytest.raises(FileExistsError):
        history.build(source, output, pinned=pins[1])
    assert output.read_bytes() == b"authentic existing payload"


@pytest.mark.parametrize("dangling", [False, True])
def test_existing_symlink_is_preserved(original, tmp_path, dangling):
    source, pins = original
    target = tmp_path / "original-payload"
    if not dangling:
        target.write_bytes(b"preserve")
    output = tmp_path / "symlink.bundle"
    output.symlink_to(target)
    with pytest.raises(FileExistsError):
        history.build(source, output, pinned=pins[1])
    assert output.is_symlink()
    assert not target.exists() if dangling else target.read_bytes() == b"preserve"


def test_no_matching_pinned_commit_creates_no_output(original, tmp_path):
    source, _ = original
    output = tmp_path / "absent.bundle"
    with pytest.raises(ValueError):
        history.build(source, output)  # Production pin, not a fixture SHA.
    assert not output.exists()


def test_shallow_source_is_rejected(original, tmp_path):
    source, pins = original
    shallow = tmp_path / "shallow"
    command("clone", "--quiet", "--depth", "1", source.as_uri(), shallow)
    with pytest.raises(ValueError, match="shallow"):
        history.build(shallow, tmp_path / "absent.bundle", pinned=pins[-1])
    assert not (tmp_path / "absent.bundle").exists()


def test_missing_ancestor_objects_are_rejected(original, tmp_path):
    source, pins = original
    missing = source / ".git/objects" / pins[0][:2] / pins[0][2:]
    missing.unlink()  # Intentionally corrupt a disposable unit-test repository.
    with pytest.raises(ValueError):
        history.build(source, tmp_path / "absent.bundle", pinned=pins[1])
    assert not (tmp_path / "absent.bundle").exists()


def test_existing_output_race_does_not_overwrite(original, tmp_path, monkeypatch):
    source, pins = original
    output = tmp_path / "race.bundle"
    link = os.link

    def competing_link(staged, target):
        output.write_bytes(b"another process published first")
        return link(staged, target)

    monkeypatch.setattr(history.os, "link", competing_link)
    with pytest.raises(FileExistsError):
        history.build(source, output, pinned=pins[1])
    assert output.read_bytes() == b"another process published first"
    assert not list(tmp_path.glob(".history-*"))


def test_all_git_commands_disallow_network_protocols(monkeypatch):
    observed = []

    def run(args, **kwargs):
        observed.append(kwargs["env"])
        return subprocess.CompletedProcess(args, 0, "ok\n", "")

    monkeypatch.setattr(history.subprocess, "run", run)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "https:ssh:ext")
    assert history.git("version") == "ok"
    assert observed[0]["GIT_ALLOW_PROTOCOL"] == "file"
    assert observed[0]["GIT_NO_LAZY_FETCH"] == "1"
    assert observed[0]["GIT_NO_REPLACE_OBJECTS"] == "1"


@pytest.mark.parametrize("source", ["https://example.invalid/repo", "ssh://example.invalid/repo"])
def test_url_source_is_not_accepted_as_a_local_path(tmp_path, source):
    with pytest.raises(FileNotFoundError):
        history.build(Path(source), tmp_path / "absent.bundle")
    assert not (tmp_path / "absent.bundle").exists()


def test_cli_has_no_commit_override(original, tmp_path):
    source, pins = original
    result = subprocess.run(["python3", str(SCRIPT), "--source-repo", str(source),
                             "--output", str(tmp_path / "absent.bundle"),
                             "--pinned", pins[1]], capture_output=True, text=True)
    assert result.returncode == 2
    assert "unrecognized arguments" in result.stderr
    assert not (tmp_path / "absent.bundle").exists()
