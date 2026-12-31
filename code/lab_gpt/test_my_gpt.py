"""pytest wrapper around checkpoints.py so `python -m pytest code/lab_gpt -q` runs every lab step."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import checkpoints  # noqa: E402


@pytest.mark.parametrize("step", range(1, len(checkpoints.STEPS) + 1))
def test_step(step):
    checkpoints.STEPS[step - 1]()
