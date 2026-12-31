"""Import each RT5 driver and exercise its real CPU --smoke path in <=10 s."""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

EXPERIMENTS = Path(__file__).parent / "experiments"
DRIVERS = ["ch31_fusion", "ch32_attention", "ch33_decode", "ch34_transfer", "ch35_balance", "ch36_accumulation"]


@pytest.mark.parametrize("driver", DRIVERS)
def test_cpu_smoke(driver, tmp_path):
    out = tmp_path / driver
    program = (
        "import importlib,sys; "
        f"sys.path.insert(0, {str(EXPERIMENTS.resolve())!r}); "
        f"m=importlib.import_module({driver!r}); "
        f"m.main(['--smoke', '--out', {str(out)!r}]); "
        "import torch; assert not torch.cuda.is_initialized()"
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1",
               MPLCONFIGDIR=str(tmp_path / "mpl"), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    proc = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, env=env, timeout=10)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    result = json.loads((out / "result.json").read_text())
    assert result["environment"]["device"] == "cpu"
    assert (out / "raw.txt").read_text().strip()


def test_ch33_default_model_is_the_readers_cache_and_is_checked_before_out(tmp_path, monkeypatch):
    """Chapter 33 Do block: the default snapshot is under work/scratch/hf_cache, and a missing
    model stops the driver before begin() creates --out (the folder name stays free for the retry)."""
    monkeypatch.syspath_prepend(str(EXPERIMENTS.resolve()))
    driver = importlib.import_module("ch33_decode")
    snapshots = tmp_path / driver.SNAPSHOTS
    assert driver.SNAPSHOTS.startswith("work/scratch/hf_cache/") and "runs/" not in driver.SNAPSHOTS
    assert driver.default_model(tmp_path) == snapshots / driver.PINNED          # nothing cached: the pinned path
    (snapshots / "ffff").mkdir(parents=True)
    assert driver.default_model(tmp_path) == snapshots / "ffff"                 # another revision was downloaded
    (snapshots / driver.PINNED).mkdir()
    assert driver.default_model(tmp_path) == snapshots / driver.PINNED          # the measured revision wins
    out = tmp_path / "repeat01"
    with pytest.raises(FileNotFoundError, match="no local Hugging Face snapshot"):
        driver.main(["--device", "cpu", "--model", str(tmp_path / "absent"), "--out", str(out)])
    assert not out.exists()
