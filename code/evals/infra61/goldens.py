"""Reviewable golden: assert the deterministic drift fixture, never overwrite it."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_checks import ks_distance

if __name__ == "__main__":
    path = Path(__file__).with_name("golden.json")
    actual = {
        "ks_disjoint": ks_distance([1, 1], [2, 2]),
        "ks_identical": ks_distance([1, 2], [1, 2]),
    }
    assert actual == json.loads(path.read_text()), (actual, path)
    print("PASS reviewed drift golden; no files rewritten")
