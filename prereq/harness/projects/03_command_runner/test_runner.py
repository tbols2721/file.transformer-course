"""Real Linux process, stream, failure, and lifetime tests in owned directories."""

import base64
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import runner


ROOT = Path(__file__).resolve().parent
OBSERVATIONS = {}


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="command-runner-test-")
        self.addCleanup(self.temporary.cleanup)
        self.workspace = Path(self.temporary.name) / "workspace"
        self.workspace.mkdir()

    def run_python(self, source, *args, **kwargs):
        settings = {"workspace": self.workspace, "grace": 0.01, "timeout": 3}
        settings.update(kwargs)
        return runner.run([sys.executable, "-B", "-c", source, *args], **settings)

    def assert_reaped(self, pid):
        with self.assertRaises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)

    def test_01_literal_argv_is_not_shell_source(self):
        arguments = ["two words", "", "*.txt", "$(touch injected)", "; exit 8", "-n", "a\nb"]
        result = self.run_python("import json,sys; print(json.dumps(sys.argv[1:]))", *arguments)
        self.assertTrue(result.ok)
        self.assertEqual(json.loads(result.stdout), arguments)
        self.assertEqual(result.stderr, b"")
        self.assertEqual(list(self.workspace.iterdir()), [])
        self.assertTrue(result.capture_eof)
        self.assert_reaped(result.pid)

    def test_02_both_full_output_pipes_are_drained(self):
        source = ("import os\nfor _ in range(4):\n"
                  " os.write(2,b'E'*32768)\n os.write(1,b'O'*32768)\n")
        result = self.run_python(source, output_limit=131072)
        self.assertTrue(result.ok)
        self.assertEqual(result.stdout, b"O" * 131072)
        self.assertEqual(result.stderr, b"E" * 131072)
        self.assertEqual((result.stdout_read, result.stderr_read), (131072, 131072))

    def test_03_binary_input_output_backpressure(self):
        payload = bytes(range(256)) * 2048
        source = ("import sys\nwhile True:\n data=sys.stdin.buffer.read(32768)\n"
                  " if not data: break\n sys.stdout.buffer.write(data)\n sys.stdout.buffer.flush()\n")
        result = self.run_python(source, input_data=payload, output_limit=len(payload))
        self.assertTrue(result.ok)
        self.assertEqual(result.stdout, payload)
        self.assertEqual(result.stdin_written, len(payload))
        self.assertFalse(result.stdin_closed_early)

    def test_04_exact_and_zero_output_budgets(self):
        exact = self.run_python("import os; os.write(1,b'12345')", output_limit=5)
        self.assertTrue(exact.ok)
        self.assertFalse(exact.stdout_truncated)
        empty = self.run_python("pass", output_limit=0)
        self.assertTrue(empty.ok)
        over = self.run_python("import os; os.write(1,b'x')", output_limit=0)
        self.assertEqual((over.state, over.stdout, over.stdout_read), ("output_limit", b"", 1))
        self.assertTrue(over.stdout_truncated)

    def test_05_output_overflow_retains_only_bounded_prefix(self):
        for fd, field in ((1, "stdout"), (2, "stderr")):
            with self.subTest(stream=field):
                result = self.run_python(f"import os; os.write({fd},b'x'*100000)", output_limit=17)
                self.assertEqual(result.state, "output_limit")
                self.assertEqual(getattr(result, field), b"x" * 17)
                self.assertEqual(getattr(result, field + "_read"), 18)
                self.assertTrue(getattr(result, field + "_truncated"))
                self.assertFalse(result.capture_eof)
                self.assert_reaped(result.pid)

    def test_06_timeout_is_separate_from_exit_status(self):
        result = self.run_python("import time; time.sleep(30)", timeout=0.1)
        self.assertEqual(result.state, "timeout")
        self.assertEqual(result.returncode, -signal.SIGTERM)
        self.assertFalse(result.ok)
        self.assert_reaped(result.pid)

    def test_07_eof_does_not_mean_child_exit(self):
        result = self.run_python("import os,time; os.close(1); os.close(2); time.sleep(30)", timeout=0.2)
        self.assertEqual(result.state, "timeout")
        self.assertTrue(result.capture_eof)
        self.assert_reaped(result.pid)

    def test_08_descendant_writer_and_closed_descriptors(self):
        for mode, expected_state, eof in (("open", "timeout", False), ("closed", "exited", True)):
            with self.subTest(mode=mode):
                directory = self.workspace / mode
                directory.mkdir()
                child = subprocess.run([sys.executable, "-B", str(ROOT / "process_fixture.py"), mode,
                                        str(directory)], capture_output=True, text=True, timeout=8)
                self.assertEqual((child.returncode, child.stderr), (0, ""))
                observed = json.loads(child.stdout)
                self.assertEqual(observed, {"runner_state": expected_state, "leader_returncode": 0,
                                           "capture_eof": eof, "descendant_signal": -signal.SIGKILL,
                                           "descendant_reaped": True})
                OBSERVATIONS["descendant_" + mode] = observed

    def test_09_new_session_group_and_explicit_environment(self):
        nested = self.workspace / "nested"
        nested.mkdir()
        with patch.dict(os.environ, {"COURSE_PRIVATE_MARKER": "not inherited"}):
            result = self.run_python(
                "import os,json; print(json.dumps([os.getpid(),os.getpgrp(),os.getsid(0),"
                "os.getcwd(),dict(os.environ)]))", cwd="nested", env={"FIXTURE": "owned", "LC_ALL": "C"})
        self.assertTrue(result.ok)
        pid, pgid, sid, cwd, env = json.loads(result.stdout)
        self.assertEqual((pid, pgid, sid), (result.pid,) * 3)
        self.assertEqual(cwd, str(nested.resolve()))
        self.assertNotIn("COURSE_PRIVATE_MARKER", env)
        self.assertEqual(env["FIXTURE"], "owned")

    def test_10_closed_child_stdin_is_not_runner_failure(self):
        result = self.run_python("import os,time; os.close(0); time.sleep(0.05); print('done')",
                                 input_data=b"x" * 1048576)
        self.assertTrue(result.ok)
        self.assertLess(result.stdin_written, 1048576)
        self.assertTrue(result.stdin_closed_early)
        self.assertEqual(result.stdout, b"done\n")

    def test_11_cancellation_before_launch_has_no_effect(self):
        result = self.run_python("from pathlib import Path; Path('bad').touch()", cancelled=lambda: True)
        self.assertEqual(result.state, "cancelled")
        self.assertIsNone(result.pid)
        self.assertFalse((self.workspace / "bad").exists())

    def test_12_cancel_ready_child_that_ignores_term(self):
        ready = self.workspace / "ready"
        source = ("import signal,time\nfrom pathlib import Path\n"
                  "signal.signal(signal.SIGTERM,signal.SIG_IGN)\nPath('ready').touch()\n"
                  "while True: time.sleep(10)\n")
        result = self.run_python(source, cancelled=ready.exists, grace=0.03)
        self.assertEqual((result.state, result.returncode), ("cancelled", -signal.SIGKILL))
        self.assert_reaped(result.pid)

    def test_13_callback_exception_after_spawn_reaps_child(self):
        original = subprocess.Popen
        pids = []
        calls = 0
        def spawn(*args, **kwargs):
            child = original(*args, **kwargs)
            pids.append(child.pid)
            return child
        def callback():
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected callback failure")
            return False
        with patch.object(runner.subprocess, "Popen", side_effect=spawn):
            with self.assertRaisesRegex(RuntimeError, "injected callback"):
                self.run_python("import time; time.sleep(30)", cancelled=callback)
        self.assertEqual(len(pids), 1)
        self.assert_reaped(pids[0])

    def test_14_post_spawn_setup_failure_reaps_child(self):
        original = subprocess.Popen
        pids = []
        def spawn(*args, **kwargs):
            child = original(*args, **kwargs)
            pids.append(child.pid)
            return child
        with patch.object(runner.subprocess, "Popen", side_effect=spawn), \
                patch.object(runner.os, "set_blocking", side_effect=OSError("injected setup error")):
            with self.assertRaisesRegex(OSError, "injected setup error"):
                self.run_python("import time; time.sleep(30)")
        self.assert_reaped(pids[0])

    def test_15_real_sigint_during_spawn_is_deferred_until_registration(self):
        original = subprocess.Popen._execute_child
        pids = []
        previous = signal.getsignal(signal.SIGINT)
        def interrupt(child, *args, **kwargs):
            original(child, *args, **kwargs)
            pids.append(child.pid)
            os.kill(os.getpid(), signal.SIGINT)
        with patch.object(subprocess.Popen, "_execute_child", interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_python("import time; time.sleep(30)")
        self.assertEqual(signal.getsignal(signal.SIGINT), previous)
        self.assertEqual(len(pids), 1)
        self.assert_reaped(pids[0])

    def test_16_worker_thread_and_sigchld_policy_rejected(self):
        observed = []
        def worker():
            try:
                self.run_python("pass")
            except ValueError as error:
                observed.append(str(error))
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(observed), 1)
        self.assertIn("main thread", observed[0])
        previous = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
        try:
            with self.assertRaisesRegex(ValueError, "SIGCHLD"):
                self.run_python("pass")
        finally:
            signal.signal(signal.SIGCHLD, previous)
        previous = signal.signal(signal.SIGINT, signal.SIG_DFL)
        try:
            with self.assertRaisesRegex(ValueError, "SIGINT"):
                self.run_python("pass")
        finally:
            signal.signal(signal.SIGINT, previous)

    def test_17_validation_precedes_launch(self):
        cases = [
            {"argv": "echo a"}, {"argv": []}, {"argv": ["relative"]},
            {"argv": [sys.executable, "a\0b"]}, {"argv": [sys.executable, 4]},
            {"argv": [sys.executable, "a" * 32769]}, {"argv": [sys.executable] * 129},
            {"timeout": 0}, {"timeout": float("nan")}, {"timeout": True}, {"timeout": 61},
            {"timeout": 10**1000},
            {"grace": -1}, {"grace": 2}, {"output_limit": True}, {"output_limit": -1},
            {"output_limit": 1048577}, {"input_data": "text"}, {"input_data": b"x" * 1048577},
            {"env": {"bad=key": "x"}}, {"env": {"a": "x\0"}}, {"env": {"": "x"}},
            {"env": {"a": 1}}, {"env": {"a": "x" * 16385}}, {"cancelled": 4},
            {"cwd": str(self.workspace)},
        ]
        with patch.object(runner.subprocess, "Popen", side_effect=AssertionError("must not spawn")):
            for case in cases:
                with self.subTest(case=list(case)):
                    settings = {"argv": [sys.executable, "-B", "-c", "pass"], "workspace": self.workspace}
                    settings.update(case)
                    with self.assertRaises((ValueError, TypeError)):
                        runner.run(**settings)

    def test_18_inheritable_unrelated_descriptor_is_closed(self):
        fixture = self.workspace / "private_fd"
        fixture.write_bytes(b"not inherited")
        source = ("import os,sys\ntry: os.fstat(int(sys.argv[1]))\n"
                  "except OSError: print('closed')\nelse: print('inherited')\n")
        with fixture.open("rb") as stream:
            fd = fcntl.fcntl(stream.fileno(), fcntl.F_DUPFD, 200)
            try:
                os.set_inheritable(fd, True)
                result = self.run_python(source, str(fd))
            finally:
                os.close(fd)
        self.assertTrue(result.ok)
        self.assertEqual(result.stdout, b"closed\n")

    def test_19_starting_cwd_checks_do_not_claim_filesystem_isolation(self):
        outside = Path(self.temporary.name) / "outside"
        outside.mkdir()
        (outside / "owned.txt").write_text("scope demonstration")
        (self.workspace / "escape").symlink_to(outside, target_is_directory=True)
        for cwd in ("..", "escape"):
            with self.subTest(cwd=cwd), self.assertRaises(ValueError):
                self.run_python("pass", cwd=cwd)
        result = self.run_python("from pathlib import Path; import sys; print(Path(sys.argv[1]).read_text())",
                                 str(outside / "owned.txt"))
        self.assertTrue(result.ok)
        self.assertEqual(result.stdout, b"scope demonstration\n")
        OBSERVATIONS["cwd_not_sandbox"] = {"starting_escape_rejected": True,
                                          "owned_outside_file_readable": True}

    def test_20_nonzero_and_signal_returncodes_are_preserved(self):
        failed = self.run_python("raise SystemExit(7)")
        killed = self.run_python("import os,signal; os.kill(os.getpid(),signal.SIGUSR1)")
        self.assertEqual((failed.state, failed.returncode, failed.ok), ("exited", 7, False))
        self.assertEqual((killed.state, killed.returncode, killed.ok), ("exited", -signal.SIGUSR1, False))

    def test_21_missing_executable_and_nonexecutable_are_spawn_results(self):
        nonexecutable = self.workspace / "noexec"
        nonexecutable.write_text("no execute permission")
        for executable in (self.workspace / "missing", nonexecutable):
            result = runner.run([str(executable)], workspace=self.workspace, grace=0)
            self.assertEqual(result.state, "spawn_error")
            self.assertIsNone(result.pid)
            self.assertIsNone(result.returncode)
            self.assertFalse(result.ok)

    def test_22_result_encoding_does_not_render_control_bytes(self):
        payload = b"\x00\xff\x1b[2J\r\n"
        result = self.run_python("import os; os.write(1,bytes([0,255,27,91,50,74,13,10]))")
        protocol = result.protocol()
        self.assertEqual(base64.b64decode(protocol["stdout_base64"]), payload)
        rendered = json.dumps(protocol)
        self.assertNotIn("\x1b", rendered)
        self.assertNotIn("\x00", rendered)
        self.assertNotIn("pid", protocol)

    def test_23_call_inputs_are_snapshotted_before_callbacks(self):
        argv = [sys.executable, "-B", "-c", "import os,sys; print(os.environ['A'],sys.argv[1])", "original"]
        env = {"A": "before", "LC_ALL": "C"}
        def mutate():
            argv[-1] = "changed"
            env["A"] = "after"
            return False
        result = runner.run(argv, workspace=self.workspace, env=env, cancelled=mutate, grace=0)
        self.assertTrue(result.ok)
        self.assertEqual(result.stdout, b"before original\n")

    def test_24_callbacks_must_return_bool(self):
        with self.assertRaisesRegex(TypeError, "return a bool"):
            self.run_python("pass", cancelled=lambda: 0)

    def test_25_no_descriptor_leak_and_cli_exit_contract(self):
        before = set(os.listdir("/proc/self/fd"))
        for _ in range(4):
            self.assertTrue(self.run_python("pass", grace=0).ok)
        self.assertEqual(set(os.listdir("/proc/self/fd")), before)
        child = subprocess.run([sys.executable, "-B", str(ROOT / "runner.py"), "--workspace",
                                str(self.workspace), "--", sys.executable, "-B", "-c", "raise SystemExit(9)"],
                               capture_output=True, text=True, timeout=5)
        self.assertEqual((child.returncode, child.stderr), (1, ""))
        payload = json.loads(child.stdout)
        self.assertEqual((payload["state"], payload["returncode"], payload["ok"]), ("exited", 9, False))

    def test_26_group_signals_precede_reaping(self):
        original = runner._group_signal
        observations = []
        def checked(child, number):
            # This fails if a future implementation polls/reaps before signaling.
            os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            self.assertIsNone(child.returncode)
            observations.append(number)
            original(child, number)
        with patch.object(runner, "_group_signal", side_effect=checked):
            result = self.run_python("pass")
        self.assertTrue(result.ok)
        self.assertEqual(observations, [signal.SIGTERM, signal.SIGKILL])
        self.assert_reaped(result.pid)

    def test_27_lost_ownership_refuses_numeric_group_signal(self):
        original = subprocess.Popen
        children = []
        def spawn(*args, **kwargs):
            child = original(*args, **kwargs)
            children.append(child)
            return child
        def bad_reaper():
            if children:
                os.waitpid(children[0].pid, 0)  # Deliberate ownership-contract violation.
            return False
        with patch.object(runner.subprocess, "Popen", side_effect=spawn), \
                patch.object(runner.os, "killpg", side_effect=AssertionError("unsafe group signal")):
            with self.assertRaisesRegex(RuntimeError, "lost child ownership"):
                self.run_python("pass", cancelled=bad_reaper)
        children[0].returncode = 0  # The test, not Popen, consumed this known status.
        self.assert_reaped(children[0].pid)
    def test_28_deferred_handler_oserror_is_not_spawn_failure(self):
        original = subprocess.Popen._execute_child
        pids = []
        def interrupt(child, *args, **kwargs):
            original(child, *args, **kwargs)
            pids.append(child.pid)
            os.kill(os.getpid(), signal.SIGINT)
        def handler(number, frame):
            raise OSError("injected handler error")
        previous = signal.signal(signal.SIGINT, handler)
        try:
            with patch.object(subprocess.Popen, "_execute_child", interrupt):
                with self.assertRaisesRegex(OSError, "injected handler error"):
                    self.run_python("import time; time.sleep(30)")
            self.assertIs(signal.getsignal(signal.SIGINT), handler)
            self.assertEqual(len(pids), 1)
            self.assert_reaped(pids[0])
        finally:
            signal.signal(signal.SIGINT, previous)


if __name__ == "__main__":
    unittest.main(verbosity=2)
