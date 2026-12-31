"""Replay the protocol tests and record their exact scope and source hashes."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import platform
import sys
import unittest


ROOT = Path(__file__).resolve().parent
EXPECTED_TESTS = ('test_budgets_count_attempts_and_stop_before_work', 'test_cancellation_boundaries', 'test_duplicate_id_rejected_before_second_tool', 'test_exact_trace_and_arithmetic', 'test_final_claim_does_not_prove_task_success', 'test_invalid_user_and_budget_contracts', 'test_model_cannot_mutate_saved_transcript', 'test_model_failure_is_not_a_tool_result', 'test_protocol_failures_never_dispatch', 'test_unknown_tool_and_invalid_tool_arguments_are_observable')


def run_record():
    sys.path.insert(0, str(ROOT))
    import test_runtime

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(test_runtime.RuntimeTests)
    names = [test._testMethodName for test in suite]
    if names != list(EXPECTED_TESTS):
        raise ValueError("declared test inventory differs from actual test methods")
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=0).run(suite)
    passed = (result.wasSuccessful() and result.testsRun == len(EXPECTED_TESTS)
              and not result.skipped and not result.expectedFailures)
    if not passed:
        print(stream.getvalue(), file=sys.stderr, end="")
    sources = ("runtime.py", "test_runtime.py", "verify.py")
    return {
        "schema_version": 1,
        "runtime": {"python": platform.python_version(), "system": platform.system(),
                    "machine": platform.machine()},
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in sources},
        "test_names": names,
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "all_passed": passed,
        "scope": "deterministic protocol simulator and pure addition; no model API, OS tools, sandbox, durability, or task-success evaluator",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--output", type=Path)
    action.add_argument("--check", nargs="?", const=ROOT / "results.json", type=Path)
    args = parser.parse_args()
    record = run_record()
    rendered = json.dumps(record, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.write_text(rendered, encoding="utf-8")
    if not record["all_passed"]:
        print(rendered, end="")
        return 1
    if args.check is not None:
        saved = json.loads(args.check.read_text(encoding="utf-8"))
        if saved != record:
            print("record differs from current runtime, sources, or test evidence", file=sys.stderr)
            return 1
        print(f"PASS: {record['tests_run']} tests; saved runtime and source hashes match")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
