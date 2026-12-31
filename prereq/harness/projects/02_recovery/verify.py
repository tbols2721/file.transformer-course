"""Replay the protocol tests and record their exact scope and source hashes."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import platform
import sqlite3
import sys
import unittest


ROOT = Path(__file__).resolve().parent
EXPECTED_TESTS = ('test_01_receipts_are_original_results_not_current_balance', 'test_02_all_named_crash_boundaries_and_repeated_resume', 'test_03_journal_rejects_changed_arguments', 'test_04_ledger_also_binds_key_to_arguments', 'test_05_invalid_inputs_have_no_persisted_intent', 'test_06_pending_calls_resume_in_journal_order', 'test_07_python_baseexception_rolls_back_open_effect', 'test_08_result_exception_does_not_undo_committed_effect', 'test_09_persisted_budget_includes_pending_calls_and_allows_retries', 'test_10_missing_store_is_not_silently_recreated', 'test_11_replacement_ledger_identity_is_rejected', 'test_12_wrong_roles_versions_and_corrupt_files_are_rejected', 'test_13_initialization_does_not_overwrite_existing_directory', 'test_14_competing_processes_return_one_effect', 'test_15_changed_retry_key_control_exposes_duplicate_effect', 'test_16_split_effect_and_receipt_control_exposes_orphan_effect', 'test_17_sqlite_lock_failure_is_observable_and_recoverable')


def run_record():
    sys.path.insert(0, str(ROOT))
    import test_recovery

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(test_recovery.RecoveryTests)
    names = [test._testMethodName for test in suite]
    if names != list(EXPECTED_TESTS):
        raise ValueError("declared test inventory differs from actual test methods")
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=0).run(suite)
    passed = (result.wasSuccessful() and result.testsRun == len(EXPECTED_TESTS)
              and not result.skipped and not result.expectedFailures
              and set(test_recovery.CRASH_OBSERVATIONS) == set(test_recovery.CRASH_STAGES)
              and len(test_recovery.CONTROL_OBSERVATIONS) == 2)
    if not passed:
        print(stream.getvalue(), file=sys.stderr, end="")
    sources = ("recovery.py", "test_recovery.py", "verify.py", "PROTOCOL.md")
    return {
        "schema_version": 1,
        "runtime": {"python": platform.python_version(), "system": platform.system(),
                    "machine": platform.machine(), "sqlite": sqlite3.sqlite_version},
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in sources},
        "test_names": names,
        "crash_observations": test_recovery.CRASH_OBSERVATIONS,
        "defect_controls": test_recovery.CONTROL_OBSERVATIONS,
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "all_passed": passed,
        "scope": "local SQLite journal and keyed toy counter; seven named subprocess exits, two defect controls; no model API, power-loss simulation, arbitrary tool idempotency, or hostile-path isolation",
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
