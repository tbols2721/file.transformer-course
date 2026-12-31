"""Script-level import checks for the offline Tokenizer Workshop, run under Node.

These tests run the JavaScript that ships inside `interactive/tokenizer-lab/tokenizer-lab.html`
against a stand-in for the page (see `interactive/tokenizer-lab/tests/test_import.cjs`). They cover
valid, invalid, repeated, stale and long-label imports. No browser is opened: layout, text wrapping,
the native file picker and assistive-technology output are outside what these tests observe.
"""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
LAB_TESTS = HERE.parents[1] / "interactive/tokenizer-lab/tests"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None,
    reason="Node.js is not installed; install Node 18 or later, then rerun "
           "OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/tokenizer_build/test_lab_import.py -q")


def export(tmp_path, name, *arguments):
    result = subprocess.run([sys.executable, "-B", str(HERE / "trace.py"), *arguments],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    path = tmp_path / name
    path.write_text(result.stdout, encoding="utf-8")
    return path


def test_view_model_accepts_fixtures_and_rejects_malformed_replays():
    result = subprocess.run(["node", str(LAB_TESTS / "test_model.cjs")], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("Verified 9 Python fixtures, 174 projected snapshots")


def test_page_script_import_valid_invalid_repeated_stale_and_long_labels(tmp_path):
    longest_label = "L" * 80
    wide_label = "\N{OCTOPUS}" * 80  # 80 code points, 160 UTF-16 units
    fresh = [
        export(tmp_path, "default.json", "--training", "abababcccc", "--heldout", "abcccc", "--merges", "2"),
        export(tmp_path, "label80.json", "--training", "abababcccc", "--heldout", "abcccc", "--merges", "2",
               "--label", longest_label),
        export(tmp_path, "label-wide.json", "--training", "aaaa", "--heldout", "aaaaa", "--merges", "4",
               "--label", wide_label),
        # 128 UTF-8 bytes of training text and literal markup in the held-out text.
        export(tmp_path, "unicode128.json", "--training", "\N{LATIN SMALL LETTER E WITH ACUTE}" * 64,
               "--heldout", "</script><img src=x onerror=alert(1)>\N{LATIN SMALL LETTER E WITH ACUTE}\N{OCTOPUS}",
               "--merges", "4", "--label", "<b>markup</b> label"),
    ]
    assert json.loads(fresh[1].read_text(encoding="utf-8"))["label"] == longest_label
    assert json.loads(fresh[2].read_text(encoding="utf-8"))["label"] == wide_label
    assert len(json.loads(fresh[3].read_text(encoding="utf-8"))["training"]["bytes"]) == 128
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    result = subprocess.run(["node", str(LAB_TESTS / "test_import.cjs"), *map(str, fresh)],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("Import script checks passed: 13 valid, ")
    assert "no browser was opened" in result.stdout
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_exporter_and_page_agree_on_the_label_limit():
    too_long = subprocess.run([sys.executable, "-B", str(HERE / "trace.py"), "--training", "ab", "--heldout", "ab",
                               "--label", "L" * 81], capture_output=True, text=True, timeout=30)
    assert too_long.returncode == 2 and too_long.stdout == ""
    assert "at most 80 code points" in too_long.stderr
    model = LAB_TESTS.parent / "source/model.js"
    script = ("const R=require(process.argv[1]),t=JSON.parse(require('fs').readFileSync(0,'utf8'));"
              "const out=[];for(const n of [80,81]){t.label='\\u{1F419}'.repeat(n);"
              "try{R.validate(t);out.push('ok');}catch(e){out.push(e.message);}}console.log(JSON.stringify(out));")
    from trace import export_trace, serialize_trace
    result = subprocess.run(["node", "-e", script, str(model)], input=serialize_trace(export_trace("ab", "ab", 1)),
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == ["ok", "Invalid trace label."]
