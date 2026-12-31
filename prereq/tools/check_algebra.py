"""Check exact resource-count formulas against independent small enumerations."""

import importlib.util
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "projects/02_resource_growth/analyze.py"


def main():
    spec = importlib.util.spec_from_file_location("resource_growth", PROJECT)
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    for n in range(9):
        actual = model.counts(n)
        expected = {
            "n": n,
            "linear": len(list(range(n))),
            "ordered_pairs": len(list(product(range(n), repeat=2))),
            "unordered_pairs": len(list(combinations(range(n), 2))),
            "subsets": sum(len(list(combinations(range(n), k))) for k in range(n + 1)),
        }
        assert actual == expected, (n, actual, expected)
    for invalid in (-1, 1.5, True, "4", None):
        for function in (model.counts, lambda n: model.first_exceeding(n, "linear")):
            try:
                function(invalid)
            except ValueError:
                pass
            else:
                raise AssertionError(f"accepted invalid input: {invalid!r}")
    expected_limits = {"linear": 101, "ordered_pairs": 11,
                       "unordered_pairs": 15, "subsets": 7}
    assert model.report()["first_n_exceeding_budget"] == expected_limits
    for budget in (0, 1, 2, 3, 4, 8, 16, 100):
        for name in expected_limits:
            boundary = model.first_exceeding(budget, name)
            assert model.counts(boundary)[name] > budget
            assert all(model.counts(n)[name] <= budget for n in range(boundary))
    try:
        model.first_exceeding(4, "undefined")
    except ValueError:
        pass
    else:
        raise AssertionError("accepted unknown model")
    result = subprocess.run([sys.executable, "-I", str(PROJECT)], cwd="/tmp",
                            capture_output=True, text=True, timeout=10, check=True)
    assert json.loads(result.stdout) == model.report()
    print("Algebra project passed: independent enumeration at n=0..8; 32 threshold")
    print("boundaries; invalid input rejection; and CLI execution outside the course.")


if __name__ == "__main__":
    main()
