"""Rerun the frozen protocol and compare complete source-hashed evidence."""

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
import test_engine


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TEST_NAMES = (
    "test_axis_validation",
    "test_backward_fresh_arrays_and_signed_seed",
    "test_backward_overflow_and_recovery",
    "test_binary_loss_extremes_and_target_snapshot",
    "test_binary_loss_shape_and_target_validation",
    "test_dense_manual_scalar_and_finite_difference_agreement",
    "test_disconnected_nodes_are_zero_and_do_not_propagate",
    "test_finite_difference_rejects_invalid_stencils",
    "test_forward_domains_overflow_and_underflow",
    "test_generic_manual_scalar_and_finite_difference_agreement",
    "test_handles_and_atomic_failed_forward",
    "test_identity_and_scalar_reductions",
    "test_leaf_contract",
    "test_matmul_scope_and_transpose",
    "test_ownership_noncontiguous_readonly_and_returned_values",
    "test_rank2_matmul_indexed_adjoint",
    "test_rank3_broadcast_both_parents_and_scalar",
    "test_reduction_nonsquare_axes_keepdims_and_mean_count",
    "test_seed_exact_shape_and_scalar_distinction",
    "test_seed_snapshot_and_gradient_independence",
    "test_shared_parent_and_diamond_accumulate",
    "test_subtraction_unbroadcasts_negative_right_edge",
    "test_wrong_controls_are_detected",
)
SOURCE_PATHS = tuple(HERE / name for name in (
    "engine.py", "experiment.py", "test_engine.py", "verify.py", "demo.py", "PROTOCOL.md", "README.md",
)) + tuple(HERE.parent / name for name in (
    "arrays/experiment.py", "arrays/network.py", "arrays/PROTOCOL.md",
    "autodiff/engine.py", "from_scratch/network.py",
))


def test_ids(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from test_ids(item)
        else:
            yield item.id()


def record():
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_engine)
    inventory = sorted(test_ids(suite))
    expected = ["test_engine.TapeTests." + name for name in TEST_NAMES]
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=0).run(suite)
    tests = {"declared_count": len(expected), "discovered_count": len(inventory),
             "inventory": inventory, "inventory_matches": inventory == expected,
             "tests_run": result.testsRun, "failures": len(result.failures),
             "errors": len(result.errors), "skipped": len(result.skipped),
             "expected_failures": len(result.expectedFailures),
             "unexpected_successes": len(result.unexpectedSuccesses)}
    tests["passed"] = (inventory == expected and result.testsRun == len(expected)
                       and result.wasSuccessful() and not result.skipped and not result.expectedFailures)
    if not tests["passed"]:
        print(stream.getvalue(), file=sys.stderr, end="")
    numerical = experiment.run_experiment()
    evidence = {"schema": "array_reverse_mode_evidence_v1",
                "runtime": {"python": platform.python_version(), "numpy": np.__version__,
                            "system": platform.system(), "machine": platform.machine(),
                            "python_implementation": platform.python_implementation()},
                "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in SOURCE_PATHS},
                "tests": tests, "experiment": numerical,
                "passed": tests["passed"] and numerical["passed"]}
    # Normalize tuples before either returning or writing; disallow NaN JSON.
    return json.loads(json.dumps(evidence, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--output", type=Path, help="write the freshly observed JSON to this explicit path")
    action.add_argument("--check", nargs="?", const=HERE / "results.json", type=Path,
                        help="rerun and compare the entire saved record (default: adjacent results.json)")
    args = parser.parse_args()
    try:
        actual = record()
        if args.output:
            args.output.write_text(json.dumps(actual, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        if not actual["passed"]:
            print("FAIL: declared mathematical or test gates failed", file=sys.stderr)
            return 1
        if args.check:
            saved = json.loads(args.check.read_text(encoding="utf-8"))
            if saved != actual:
                print("FAIL: saved evidence differs from fresh runtime, source, tests, or numerical results", file=sys.stderr)
                return 1
    except (OSError, ValueError, TypeError, AssertionError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print("PASS: 23 tests, 84 numerical comparison groups, 5 defect controls")
    if args.check:
        print("PASS: exact saved evidence replay")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
