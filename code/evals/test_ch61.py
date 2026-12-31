"""CPU negative controls and contract tests for Chapter 61 infrastructure."""

import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "infra61"))
# Explicit loading avoids collisions with other chapter modules.
spec = importlib.util.spec_from_file_location("ch61_data", HERE / "data_checks.py")
data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(data)
from gate import gate
from canary import alerts, probe


def fixture():
    rows = [{"id": str(i), "item_hash": str(i), "score": 1} for i in range(2000)]
    base = {
        "rows": rows,
        "suite_hash": "s",
        "scorer_hash": "c",
        "protocol_hash": "p",
        "model": "m",
        "elapsed_s": 1,
        "tokens": 0,
    }
    policy = {
        "alpha": 0.05,
        "floor": 0.8,
        "margin": 0.1,
        "max_seconds": 5,
        "max_tokens": 10,
    }
    return base, copy.deepcopy(base), policy


def test_gate_pass_and_negative_control():
    c, b, p = fixture()
    assert gate(c, b, p)["decision"] == "PASS"
    for row in c["rows"]:
        row["score"] = 0
    assert gate(c, b, p)["decision"] == "FAIL"


@pytest.mark.parametrize(
    "mutation",
    ["missing", "duplicate", "hash", "nan", "fractional", "protocol", "empty"],
)
def test_fail_closed(mutation):
    c, b, p = fixture()
    if mutation == "missing":
        c["rows"].pop()
    elif mutation == "duplicate":
        c["rows"][0]["id"] = c["rows"][1]["id"]
    elif mutation == "hash":
        c["rows"][0]["item_hash"] = "different"
    elif mutation == "nan":
        c["elapsed_s"] = float("nan")
    elif mutation == "fractional":
        c["rows"][0]["score"] = 0.5
    elif mutation == "protocol":
        c["protocol_hash"] = "different"
    else:
        c["rows"] = []
    with pytest.raises(ValueError):
        gate(c, b, p)


def test_pairing_uses_ids_and_budgets():
    c, b, p = fixture()
    c["rows"].reverse()
    assert gate(c, b, p)["paired_ci"][0] == 0
    c["tokens"] = 11
    assert gate(c, b, p)["decision"] == "FAIL"


def test_small_perfect_sample_is_not_release_evidence():
    c, b, p = fixture()
    c["rows"], b["rows"] = c["rows"][:2], b["rows"][:2]
    assert gate(c, b, p)["decision"] == "FAIL"


def test_cli_exit_codes(tmp_path):
    c, b, p = fixture()
    paths = [tmp_path / f"{name}.json" for name in ("c", "b", "p")]
    for path, obj in zip(paths, (c, b, p)):
        path.write_text(json.dumps(obj))
    cmd = [
        sys.executable,
        str(HERE / "infra61/gate.py"),
        str(paths[0]),
        "--ci",
        "--baseline",
        str(paths[1]),
        "--config",
        str(paths[2]),
    ]
    assert subprocess.run(cmd, capture_output=True).returncode == 0
    c["tokens"] = 999
    paths[0].write_text(json.dumps(c))
    assert subprocess.run(cmd, capture_output=True).returncode == 1
    paths[0].write_text("{}")
    assert subprocess.run(cmd, capture_output=True).returncode == 2


def test_data_leak_and_empty_normalization():
    result = data.audit(
        [{"id": "a", "text": "Hello WORLD!", "slice": "x"}], ["hello world"]
    )
    assert result["leaks"] == ["a"]
    with pytest.raises(ValueError):
        data.audit([{"id": "a", "text": "!!!", "slice": "x"}], [])


def test_drift_known_limits():
    assert data.ks_distance([1, 2], [1, 2]) == 0
    assert data.ks_distance([1, 1], [2, 2]) == 1
    assert data.psi([1, 2], [1, 2], [-float("inf"), 1.5, float("inf")])["psi"] == 0
    with pytest.raises(ValueError):
        data.psi([1], [1], [0, 2, 3])


def test_sequential_stops_and_has_inconclusive_state():
    assert data.sequential([1] * 500, 0.8)["last"]["decision"] == "PASS"
    assert data.sequential([0] * 500, 0.8)["last"]["decision"] == "FAIL"
    assert data.sequential([0, 1], 0.5)["last"]["decision"] == "CONTINUE"
    assert sum(0.05 / (n * (n + 1)) for n in range(1, 10000)) < 0.05


def test_canary_transport_failure_and_alert():
    # A malformed URL fails locally without depending on a real listening port.
    row = probe("bad-scheme://local", "fixture", timeout=0.1)
    assert row["status"] == "error"
    assert alerts([row])["alert"]
    assert "content" not in row


def test_done_when_fails_on_fresh_dir_and_rejects_reference_text(tmp_path):
    sys.path.insert(0, str(HERE))
    from check_ch60 import abstract_problems, chapter_abstract, log_problems

    result = subprocess.run(
        [sys.executable, str(HERE / "check_ch61.py"), "--dir", str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 1 and "flakes.json missing" in result.stdout
    chapter = HERE.parents[1] / "tutorial/61_eval_and_test_infrastructure.md"
    reference = chapter_abstract(
        chapter, "**Measured-result abstract:**", "“Why not gate"
    )
    assert 120 <= len(reference.split()) <= 180
    assert any(
        "reference abstract" in p for p in abstract_problems(reference, reference)
    )
    ref_log = HERE.parents[1] / "runs/research/reference/ch61/log.md"
    if ref_log.is_file():
        assert log_problems(ref_log.read_text())
