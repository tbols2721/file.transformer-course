"""Put torch's print options back after each test file of this folder.

The lesson programs set `torch.set_printoptions(...)` so that their transcripts have a fixed
number of decimals; `part6.py` sets six. The setting is global to the process, and a pytest
session runs every test file in one process. Left in place, it changes what a later test file
prints: `code/math/test_math_chance_steps.py` failed when it ran after `test_part6.py`.
"""
from __future__ import annotations

import pytest

NAMES = ("precision", "threshold", "edgeitems", "linewidth", "sci_mode")


@pytest.fixture(autouse=True, scope="module")
def torch_print_options_put_back():
    import torch

    options = torch._tensor_str.PRINT_OPTS          # torch has no public reader for these
    before = {name: getattr(options, name) for name in NAMES}
    yield
    torch.set_printoptions(**before)
