"""Execute the fixed protocol and compare complete source-hashed evidence."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import platform
import sys
import unittest

import numpy as np

import experiment
import test_learning


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TEST_NAMES = (
    "test_affine_gradient", "test_baseline_training_and_frequency", "test_coverage_faults",
    "test_dataset_contract", "test_dataset_snapshot", "test_defect_controls", "test_gradient_route",
    "test_hoeffding_contract", "test_sampler_invalid", "test_sampler_restore", "test_sampler_short_batch",
    "test_sampling_provenance", "test_selection_completed", "test_selection_lowest_loss", "test_selection_snapshot",
    "test_selection_tie_order", "test_selection_validation_only", "test_test_factory_failure",
    "test_test_requires_seal_and_once", "test_trainer_atomic_failure", "test_trainer_budget",
    "test_trainer_invalid", "test_trainer_restore", "test_training_roles",
)
SOURCES = tuple(HERE / name for name in (
    "learning.py", "baselines.py", "experiment.py", "test_learning.py", "verify.py", "PROTOCOL.md", "README.md",
)) + tuple(ROOT / path for path in (
    "research/neural_networks/07_minibatches_and_held_out_evaluation.md",
    "research/neural_networks/array_autodiff/engine.py", "research/neural_networks/arrays/network.py",
    "documents/02_adam/adam.py",
))


def test_ids(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from test_ids(item)
        else:
            yield item.id()


def record():
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_learning)
    inventory = sorted(test_ids(suite))
    expected = ["test_learning.LearningTests." + name for name in TEST_NAMES]
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=0).run(suite)
    tests = {"declared_count": len(expected), "discovered_count": len(inventory), "inventory": inventory,
             "inventory_matches": inventory == expected, "tests_run": result.testsRun,
             "failures": len(result.failures), "errors": len(result.errors), "skipped": len(result.skipped),
             "expected_failures": len(result.expectedFailures), "unexpected_successes": len(result.unexpectedSuccesses)}
    tests["passed"] = (inventory == expected and result.testsRun == len(expected) and result.wasSuccessful()
                       and not result.skipped and not result.expectedFailures)
    if not tests["passed"]:
        print(stream.getvalue(), file=sys.stderr)
    numerical = experiment.run()
    evidence = {"schema": "held_out_evaluation_v1",
                "runtime": {"python": platform.python_version(), "numpy": np.__version__, "system": platform.system(),
                            "machine": platform.machine(), "python_implementation": platform.python_implementation()},
                "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in SOURCES},
                "tests": tests, "experiment": numerical, "passed": tests["passed"] and numerical["passed"]}
    # Reject any nonfinite float anywhere, including every trace and prediction.
    return json.loads(json.dumps(evidence, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--output", type=Path, help="write newly observed evidence only to this explicit path")
    action.add_argument("--check", nargs="?", const=HERE / "results.json", type=Path,
                        help="rerun and compare entire saved evidence (default adjacent results.json)")
    args = parser.parse_args()
    try:
        actual = record()
        if args.output:
            args.output.write_text(json.dumps(actual, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        if not actual["passed"]:
            print("FAIL: declared held-out experiment gates failed", file=sys.stderr)
            return 1
        if args.check and json.loads(args.check.read_text(encoding="utf-8")) != actual:
            print("FAIL: saved evidence differs from current sources, runtime, tests, or results", file=sys.stderr)
            return 1
    except (OSError, ValueError, TypeError, AssertionError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print("PASS: 24 tests, 11 numerical groups, 8 defect controls, 3 exact resumes, 1 principal test access")
    if args.check:
        print("PASS: exact saved evidence replay")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
