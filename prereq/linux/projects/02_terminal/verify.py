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
EXPECTED_TESTS = ('PtyTests.test_eof_does_not_shorten_child_completion_deadline', 'PtyTests.test_group_signal_is_sent_before_identifier_is_reaped', 'PtyTests.test_interactive_ctrl_c_becomes_child_signal', 'PtyTests.test_interactive_external_term_restores_terminal', 'PtyTests.test_interactive_keyboard_and_terminal_restoration', 'PtyTests.test_interactive_local_escape_restores_terminal', 'PtyTests.test_interactive_setup_failure_reaps_child_and_closes_master', 'PtyTests.test_launch_rejects_invalid_requests_before_forking', 'PtyTests.test_missing_executable_and_limits', 'PtyTests.test_outside_directory_cli', 'PtyTests.test_real_child_cursor_and_status', 'PtyTests.test_real_terminal_flags_size_and_controlling_session', 'ScreenTests.test_fragmentation_equivalence_and_hand_result', 'ScreenTests.test_ignored_attributes_do_not_cancel_pending_wrap', 'ScreenTests.test_invalid_contracts', 'ScreenTests.test_lf_is_not_cr_and_delayed_wrap', 'ScreenTests.test_osc_bell_terminates_even_after_embedded_escape', 'ScreenTests.test_overwrite_cursor_and_erase', 'ScreenTests.test_parser_bounds_unsupported_and_deterministic_random_bytes', 'ScreenTests.test_scroll_backspace_tab_and_resize')


def run_record():
    sys.path.insert(0, str(ROOT))
    import test_terminal

    groups = [unittest.defaultTestLoader.loadTestsFromTestCase(cls) for cls in (test_terminal.ScreenTests, test_terminal.PtyTests)]
    tests = [test for group in groups for test in group]
    names = sorted(type(test).__name__ + "." + test._testMethodName for test in tests)
    suite = unittest.TestSuite(tests)
    if names != list(EXPECTED_TESTS):
        raise ValueError("declared test inventory differs from actual test methods")
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=0).run(suite)
    passed = (result.wasSuccessful() and result.testsRun == len(EXPECTED_TESTS)
              and not result.skipped and not result.expectedFailures)
    if not passed:
        print(stream.getvalue(), file=sys.stderr, end="")
    sources = ("terminal.py", "test_terminal.py", "verify.py")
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
        "scope": "ASCII grid, real Linux PTY, nested curses keyboard/signal/restoration; original child group only; not full VT or Unicode",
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
