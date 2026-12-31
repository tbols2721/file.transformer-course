"""Canonical exports obey the browser's serialized file-size budget."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import trace as replay


def test_export_rejects_oversized_replay_with_valid_input_bounds():
    text = ("abcdefghijklmnopqrstuvwxyz" * 5)[:128]
    with pytest.raises(ValueError, match="512,000 bytes.*shorten"):
        replay.export_trace(text, text, 12)
    result = subprocess.run(
        [sys.executable, str(Path(replay.__file__)), "--training", text,
         "--heldout", text, "--merges", "12"], capture_output=True, text=True)
    assert result.returncode == 2
    assert result.stdout == ""
    assert "reduce --merges" in result.stderr


def test_serialized_budget_counts_trailing_newline(monkeypatch):
    trace = replay.export_trace("abababcccc", "abcccc", 2)
    document = replay.serialize_trace(trace)
    size = len(document.encode("utf-8"))
    monkeypatch.setattr(replay, "MAX_FILE_BYTES", size)
    assert replay.serialize_trace(trace) == document
    monkeypatch.setattr(replay, "MAX_FILE_BYTES", size - 1)
    with pytest.raises(ValueError, match="trace file exceeds"):
        replay.serialize_trace(trace)


@pytest.mark.parametrize("label,training,heldout,budget", replay.PRESETS)
def test_successful_exports_parse_with_browser(label, training, heldout, budget):
    trace = replay.export_trace(training, heldout, budget, label)
    document = replay.serialize_trace(trace)
    assert len(document.encode("utf-8")) <= replay.MAX_FILE_BYTES
    assert json.loads(document) == trace
    model = Path(__file__).resolve().parents[2] / "interactive/tokenizer-lab/source/model.js"
    if shutil.which("node") is None:
        pytest.skip("Node.js is not installed; install Node 18 or later to run the page's validator")
    result = subprocess.run(
        ["node", "-e", "require(process.argv[1]).parse(require('fs').readFileSync(0,'utf8'))", str(model)],
        input=document, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
