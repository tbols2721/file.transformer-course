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
EXPECTED_TESTS = ('test_01_literal_argv_is_not_shell_source', 'test_02_both_full_output_pipes_are_drained', 'test_03_binary_input_output_backpressure', 'test_04_exact_and_zero_output_budgets', 'test_05_output_overflow_retains_only_bounded_prefix', 'test_06_timeout_is_separate_from_exit_status', 'test_07_eof_does_not_mean_child_exit', 'test_08_descendant_writer_and_closed_descriptors', 'test_09_new_session_group_and_explicit_environment', 'test_10_closed_child_stdin_is_not_runner_failure', 'test_11_cancellation_before_launch_has_no_effect', 'test_12_cancel_ready_child_that_ignores_term', 'test_13_callback_exception_after_spawn_reaps_child', 'test_14_post_spawn_setup_failure_reaps_child', 'test_15_real_sigint_during_spawn_is_deferred_until_registration', 'test_16_worker_thread_and_sigchld_policy_rejected', 'test_17_validation_precedes_launch', 'test_18_inheritable_unrelated_descriptor_is_closed', 'test_19_starting_cwd_checks_do_not_claim_filesystem_isolation', 'test_20_nonzero_and_signal_returncodes_are_preserved', 'test_21_missing_executable_and_nonexecutable_are_spawn_results', 'test_22_result_encoding_does_not_render_control_bytes', 'test_23_call_inputs_are_snapshotted_before_callbacks', 'test_24_callbacks_must_return_bool', 'test_25_no_descriptor_leak_and_cli_exit_contract', 'test_26_group_signals_precede_reaping', 'test_27_lost_ownership_refuses_numeric_group_signal', 'test_28_deferred_handler_oserror_is_not_spawn_failure')


def run_record():
    sys.path.insert(0, str(ROOT))
    import test_runner

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(test_runner.RunnerTests)
    names = [test._testMethodName for test in suite]
    if names != list(EXPECTED_TESTS):
        raise ValueError("declared test inventory differs from actual test methods")
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=0).run(suite)
    passed = (result.wasSuccessful() and result.testsRun == len(EXPECTED_TESTS)
              and not result.skipped and not result.expectedFailures
              and set(test_runner.OBSERVATIONS) == {"descendant_open", "descendant_closed", "cwd_not_sandbox"})
    if not passed:
        print(stream.getvalue(), file=sys.stderr, end="")
    sources = ("runner.py", "test_runner.py", "process_fixture.py", "verify.py", "PROTOCOL.md")
    return {
        "schema_version": 1,
        "runtime": {"python": platform.python_version(), "system": platform.system(),
                    "machine": platform.machine()},
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in sources},
        "test_names": names,
        "observations": test_runner.OBSERVATIONS,
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "all_passed": passed,
        "scope": "Linux argv execution with bounded binary capture, cancellation and original-group cleanup; no sandbox, escaped-descendant containment, hard real-time guarantee, persistent jobs, or model integration",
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
