"""Recovery safety tests use small synthetic byte strings, never stand-in source documents."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("offline_inputs", Path(__file__).with_name("restore_offline_inputs.py"))
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


def item(payload=b"recovery unit test bytes", path="paper/test.pdf"):
    return {"path": path, "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


@pytest.fixture
def copies(tmp_path):
    target, source = tmp_path / "target", tmp_path / "source"
    target.mkdir(); source.mkdir()
    row = item()
    path = source / row["path"]
    path.parent.mkdir(); path.write_bytes(b"recovery unit test bytes")
    return target, source, row


def test_inventory_does_not_copy_then_exact_restore_is_idempotent(copies):
    target, source, row = copies
    assert tool.recover(target, None, [row])[0]["status"] == "missing"
    assert tool.recover(target, source, [row])[0]["status"] == "available-locally"
    assert list(target.iterdir()) == []
    assert tool.recover(target, source, [row], restore=True)[0]["status"] == "restored"
    result = target / row["path"]
    assert result.read_bytes() == (source / row["path"]).read_bytes()
    before = result.stat().st_mtime_ns
    assert tool.recover(target, source, [row], restore=True)[0]["status"] == "present"
    assert result.stat().st_mtime_ns == before


def test_existing_different_target_is_never_replaced(copies):
    target, source, row = copies
    path = target / row["path"]; path.parent.mkdir(); path.write_bytes(b"keep existing bytes")
    assert tool.recover(target, source, [row], restore=True)[0]["status"] == "existing-differs"
    assert path.read_bytes() == b"keep existing bytes"


@pytest.mark.parametrize("payload", [b"wrong same length bytes!", b"short"])
def test_source_mismatch_is_not_promoted_to_a_recovery_pin(copies, payload):
    target, source, row = copies
    (source / row["path"]).write_bytes(payload)
    assert tool.recover(target, source, [row], restore=True)[0]["status"] == "source-differs"
    assert not (target / row["path"]).exists()


def test_missing_source_is_reported_without_creating_target(copies):
    target, source, row = copies
    (source / row["path"]).unlink()
    assert tool.recover(target, source, [row], restore=True)[0]["status"] == "source-missing"
    assert list(target.iterdir()) == []
    with pytest.raises(ValueError):
        tool.recover(target, None, [row], restore=True)


@pytest.mark.parametrize("root_side", ["source", "target"])
@pytest.mark.parametrize("leaf", [False, True])
def test_symlink_components_in_either_tree_are_refused(copies, tmp_path, root_side, leaf):
    target, source, row = copies
    outside = tmp_path / "outside"; outside.mkdir()
    root = source if root_side == "source" else target
    path = root / "paper"
    if root_side == "source":
        (path / "test.pdf").unlink(); path.rmdir()
    if leaf:
        path.mkdir(); (path / "test.pdf").symlink_to(outside / "absent")
    else:
        path.symlink_to(outside, target_is_directory=True)
    assert tool.recover(target, source, [row], restore=True)[0]["status"] == "error"
    assert list(outside.iterdir()) == []


def test_changed_source_is_rechecked_after_copy_and_temporary_file_removed(copies):
    target, source, row = copies
    (source / row["path"]).write_bytes(b"source changed after inventory")
    with pytest.raises(ValueError):
        tool.copy_verified(source / row["path"], target / row["path"], row)
    assert not (target / row["path"]).exists()
    assert list((target / "paper").iterdir()) == []


def test_racing_target_creation_is_preserved(copies, monkeypatch):
    target, source, row = copies
    link = tool.os.link
    def competitor(a, b):
        b.write_bytes(b"concurrent existing target")
        return link(a, b)
    monkeypatch.setattr(tool.os, "link", competitor)
    assert tool.recover(target, source, [row], restore=True)[0]["status"] == "error"
    assert (target / row["path"]).read_bytes() == b"concurrent existing target"
    assert [p.name for p in (target / "paper").iterdir()] == ["test.pdf"]


@pytest.mark.parametrize("path", ["../paper/test.pdf", "/paper/test.pdf", "paper/../test.pdf",
                                "paper//test.pdf", "paper/./test.pdf", "paper\\test.pdf",
                                "work/notes.pdf", "code/test.py", "runs/47/test.py"])
def test_manifest_rejects_escape_noncanonical_and_unrelated_paths(tmp_path, path):
    file = tmp_path / "manifest.json"
    file.write_text(json.dumps({"schema_version": 1, "entries": [item(path=path)]}))
    with pytest.raises(ValueError):tool.load_manifest(file)


@pytest.mark.parametrize("edit", [{"bytes": True}, {"bytes": -1}, {"sha256": "bad"}, {"sha256": "A" * 64}])
def test_manifest_requires_real_size_and_digest(tmp_path, edit):
    file = tmp_path / "manifest.json"
    file.write_text(json.dumps({"schema_version": 1, "entries": [{**item(), **edit}]}))
    with pytest.raises(ValueError):tool.load_manifest(file)


def test_duplicate_pins_and_noninteger_schema_rejected(tmp_path):
    file = tmp_path / "manifest.json"
    for data in ({"schema_version": 1, "entries": [item(), item()]},
                 {"schema_version": True, "entries": [item()]}):
        file.write_text(json.dumps(data))
        with pytest.raises(ValueError):tool.load_manifest(file)


def test_shipped_manifest_has_only_known_ignored_recovery_inputs():
    entries = tool.load_manifest(tool.MANIFEST)
    assert {row["kind"] for row in entries} == {"recorded-checkpoint", "paper-pdf"}
    assert all(row["bytes"] > 0 for row in entries)


def test_cli_inventory_and_restore_receipts_require_explicit_source(copies, tmp_path, monkeypatch, capsys):
    target, source, row = copies
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "entries": [row]}))
    monkeypatch.setattr(tool, "ROOT", target)
    monkeypatch.setattr(tool, "MANIFEST", manifest)
    assert tool.main(["--source-root", str(source), "--json"]) == 1
    receipt = json.loads(capsys.readouterr().out)
    assert not receipt["restore_requested"] and not receipt["all_present"]
    assert receipt["inputs"][0]["status"] == "available-locally"
    assert list(target.iterdir()) == []
    assert tool.main(["--source-root", str(source), "--restore", "--json"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["restore_requested"] and receipt["all_present"]
    assert receipt["inputs"][0]["status"] == "restored"
    assert tool.main(["--json"]) == 0
    assert json.loads(capsys.readouterr().out)["inputs"][0]["status"] == "present"


def test_cli_restore_without_source_exits_before_recovery(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Recovery must not run without an explicit source")
    monkeypatch.setattr(tool, "recover", unexpected)
    with pytest.raises(SystemExit) as result:
        tool.main(["--restore"])
    assert result.value.code == 2
