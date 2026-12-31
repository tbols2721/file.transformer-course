"""Replay the real-process tests and record their exact scope and source hashes."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import platform
import sys
import unittest


ROOT = Path(__file__).resolve().parent
EXPECTED_TESTS = (
    "test_cd_failure_preserves_state_and_missing_home_is_rejected",
    "test_cd_persists_in_shell_and_preserves_callers_directory",
    "test_defective_whitespace_splitter_is_rejected",
    "test_early_reader_exit_closes_parent_copy",
    "test_exit_validation_last_status_and_ignored_suffix",
    "test_grammar_rejects_before_any_launch",
    "test_ignored_sigint_disposition_is_preserved_in_child",
    "test_large_three_stage_pipeline_drains_and_delivers_eof",
    "test_lexer_preserves_empty_adjacent_and_escaped_words",
    "test_missing_and_nonexecutable_commands",
    "test_non_main_thread_execution_is_rejected_without_launch",
    "test_partial_launch_failure_stops_and_reaps_started_child",
    "test_pipeline_last_status_and_wait_for_all_stages",
    "test_real_argv_spaces_empty_quotes_and_literal_metacharacters",
    "test_sigint_during_spawn_registers_and_reaps_real_child",
    "test_standalone_nonzero_and_signal_status",
    "test_stdin_script_is_separate_from_command_data",
    "test_successful_pipeline_reaps_every_direct_child",
    "test_uncooperative_child_is_killed_after_grace_and_reaped",
    "test_unquoted_dollar_glob_and_hash_are_literal_not_expanded",
)


def run_record():
    sys.path.insert(0, str(ROOT))
    import test_mini_shell

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(test_mini_shell.MiniShellTests)
    names = [test._testMethodName for test in suite]
    if names != list(EXPECTED_TESTS):
        raise ValueError("declared test inventory differs from actual test methods")
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=0).run(suite)
    passed = (result.wasSuccessful() and result.testsRun == len(EXPECTED_TESTS)
              and not result.skipped and not result.expectedFailures)
    if not passed:
        print(stream.getvalue(), file=sys.stderr, end="")
    sources = ("mini_shell.py", "test_mini_shell.py", "verify.py", "PROTOCOL.md")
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
        "scope": "foreground direct children; no PTY, job control, descendants, or Bash compatibility",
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
