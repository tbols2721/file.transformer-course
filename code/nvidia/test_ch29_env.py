"""Tests for the Chapter 29 scripts. CPU-only; they pass with or without a GPU.

    python -m pytest code/nvidia/test_ch29_env.py -q
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import verify_env  # noqa: E402


def test_collect_has_the_keys_the_chapter_reads():
    info = verify_env.collect()
    for key in ["python", "machine", "torch", "torch.version.cuda", "cuda available", "triton", "transformers"]:
        assert key in info, key
    assert info["cuda available"] in ("True", "False")
    assert all(isinstance(v, str) for v in info.values())        # --json must serialize


def test_verify_env_exits_zero_without_requiring_gpu():
    r = subprocess.run([sys.executable, str(HERE / "verify_env.py"), "--no-smoke"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "torch" in r.stdout


def test_setup_script_parses_and_has_a_dry_run():
    script = HERE / "setup_spark.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    text = script.read_text()
    assert "--dry-run" in text and "set -euo pipefail" in text
    assert "--index-url" in text and "cu130" in text


def test_determinism_check_is_identical_on_cpu():
    r = subprocess.run([sys.executable, str(HERE / "determinism_check.py"), "--device", "cpu", "--steps", "5"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("identical") == 2 and "DIFFER" not in r.stdout
