"""Real local process tests. No installs, root, network, or shell=True."""

import io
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
from unittest import mock

import mini_shell


SCRIPT = Path(mini_shell.__file__).resolve()
PYTHON = sys.executable


def quote(text):
    """Encode one literal word in this project's grammar, including apostrophes."""
    return "'" + text.replace("'", "'\\''") + "'"


def python_command(source, *arguments):
    return " ".join(quote(value) for value in (PYTHON, "-c", source, *arguments))


class MiniShellTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="mini-shell-test-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)

    def run_shell(self, command=None, script=None, data=None, env=None):
        argv = [PYTHON, "-B", str(SCRIPT)]
        if command is not None:
            argv += ["-c", command]
        child = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, cwd=self.directory, env=env,
                                 text=True, start_new_session=True)
        try:
            stdout, stderr = child.communicate(script if script is not None else data, timeout=8)
        except subprocess.TimeoutExpired:
            # The harness owns this new session and these fixed child fixtures.
            # Kill its process group so a broken shell cannot leave a writer
            # holding our output pipe open after the shell itself is killed.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.communicate()
            self.fail("owned CLI fixture exceeded its eight-second deadline")
        return subprocess.CompletedProcess(argv, child.returncode, stdout, stderr)

    def assert_reaped(self, children):
        self.assertTrue(children)
        for child in children:
            self.assertIsNotNone(child.returncode)
            with self.assertRaises(ChildProcessError):
                os.waitpid(child.pid, os.WNOHANG)
            if child.stdout is not None:
                self.assertTrue(child.stdout.closed)

    def test_lexer_preserves_empty_adjacent_and_escaped_words(self):
        self.assertEqual(mini_shell.parse("tool a' b'\" c\" '' x\\ y '|'"),
                         [["tool", "a b c", "", "x y", "|"]])
        self.assertEqual(mini_shell.parse('tool "a\\q"'), [["tool", "aq"]])
        self.assertEqual(mini_shell.parse("tool 'a\\q'"), [["tool", "a\\q"]])
        self.assertEqual(mini_shell.parse("one|two\targ"), [["one"], ["two", "arg"]])

    def test_grammar_rejects_before_any_launch(self):
        invalid = ["| x", "x |", "x || y", "x ; y", "x && y", "x > file",
                   "x < file", "(x)", "x `y`", "x '", 'x "', "x \\",
                   "'' argument", "x\ny", "x\ry", "x\x00y", "cd / | x", "x | exit"]
        shell = mini_shell.Shell(diagnostic=io.StringIO())
        with mock.patch.object(mini_shell.subprocess, "Popen") as launch:
            for line in invalid:
                with self.subTest(line=line):
                    self.assertEqual(shell.run_line(line).status, 2)
            launch.assert_not_called()

    def test_real_argv_spaces_empty_quotes_and_literal_metacharacters(self):
        arguments = ["two words", "", "a'b", 'a"b', "|", ";", "&", "<", ">",
                     "$HOME", "*.txt", "~", "#", "-leading", "snowman ☃"]
        command = python_command("import json,sys; print(json.dumps(sys.argv[1:]))", *arguments)
        result = self.run_shell(command)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stderr, "")
        self.assertEqual(json.loads(result.stdout), arguments)

    def test_defective_whitespace_splitter_is_rejected(self):
        source = "tool 'two words' ''"
        expected = [["tool", "two words", ""]]
        self.assertEqual(mini_shell.parse(source), expected)
        self.assertNotEqual([source.split()], expected)
        self.assertEqual(len(source.split()), 4)

    def test_unquoted_dollar_glob_and_hash_are_literal_not_expanded(self):
        (self.directory / "found.txt").write_text("fixture")
        command = python_command("import json,sys; print(json.dumps(sys.argv[1:]))")
        result = self.run_shell(command + " $HOME *.txt ~ #tag")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stdout), ["$HOME", "*.txt", "~", "#tag"])
        self.assertEqual(result.stderr, "")

    def test_large_three_stage_pipeline_drains_and_delivers_eof(self):
        read_end, write_end = os.pipe()
        try:
            amount = fcntl.fcntl(write_end, fcntl.F_GETPIPE_SZ) + 1048576
        finally:
            os.close(read_end)
            os.close(write_end)
        first = python_command("import sys; sys.stdout.buffer.write(b'x'*int(sys.argv[1]))", str(amount))
        middle = python_command("import sys; d=sys.stdin.buffer.read(); sys.stdout.buffer.write(d)")
        last = python_command("import sys; print(len(sys.stdin.buffer.read()))")
        result = self.run_shell(" | ".join((first, middle, last)))
        self.assertEqual((result.stdout, result.stderr, result.returncode), (str(amount) + "\n", "", 0))

    def test_early_reader_exit_closes_parent_copy(self):
        source = ("import os\ntry:\n while True: os.write(1,b'x'*4096)\n"
                  "except BrokenPipeError: pass")
        writer_file = self.directory / "writer.py"
        writer_file.write_text(source)
        writer = quote(PYTHON) + " " + quote(str(writer_file))
        reader = python_command("import sys; print(len(sys.stdin.buffer.read(1)))")
        result = self.run_shell(writer + " | " + reader)
        self.assertEqual((result.stdout, result.stderr, result.returncode), ("1\n", "", 0))

    def test_pipeline_last_status_and_wait_for_all_stages(self):
        marker = self.directory / "finished"
        first = python_command("import pathlib,time,sys; time.sleep(.05); "
                               "pathlib.Path(sys.argv[1]).write_text('done'); sys.exit(7)", str(marker))
        last = python_command("import sys; sys.exit(3)")
        result = self.run_shell(first + " | " + last)
        self.assertEqual((result.stdout, result.stderr, result.returncode), ("", "", 3))
        self.assertEqual(marker.read_text(), "done")
        result = self.run_shell(python_command("import sys; sys.exit(7)") + " | " +
                                python_command("import sys; sys.exit(0)"))
        self.assertEqual(result.returncode, 0)

    def test_standalone_nonzero_and_signal_status(self):
        self.assertEqual(self.run_shell(python_command("import sys; sys.exit(7)")).returncode, 7)
        result = self.run_shell(python_command("import os,signal; os.kill(os.getpid(),signal.SIGTERM)"))
        self.assertEqual((result.stdout, result.stderr, result.returncode), ("", "", 143))

    def test_missing_and_nonexecutable_commands(self):
        missing = str(self.directory / "absent")
        result = self.run_shell(quote(missing))
        self.assertEqual(result.returncode, 127)
        self.assertEqual(result.stdout, "")
        self.assertEqual(result.stderr, f"mini-shell: command not found: {missing!r}\n")
        blocked = self.directory / "not-executable"
        blocked.write_text("plain data")
        blocked.chmod(0o600)
        result = self.run_shell(quote(str(blocked)))
        self.assertEqual(result.returncode, 126)
        self.assertEqual(result.stdout, "")
        self.assertIn("cannot execute", result.stderr)

    def test_cd_persists_in_shell_and_preserves_callers_directory(self):
        before = os.getcwd()
        subdirectory = self.directory / "two words"
        subdirectory.mkdir()
        report = python_command("import os; print(os.path.basename(os.getcwd()))")
        child_cd = python_command("import os; os.chdir('/')")
        result = self.run_shell(script=f"cd 'two words'\n{report}\n{child_cd}\n{report}\n")
        self.assertEqual((result.stdout, result.stderr, result.returncode),
                         ("two words\ntwo words\n", "", 0))
        self.assertEqual(os.getcwd(), before)

    def test_cd_failure_preserves_state_and_missing_home_is_rejected(self):
        report = python_command("import os; print(os.path.basename(os.getcwd()))")
        result = self.run_shell(script=f"cd no-such-directory\n{report}\n")
        self.assertEqual(result.stdout, self.directory.name + "\n")
        self.assertIn("cd: cannot enter", result.stderr)
        self.assertEqual(result.returncode, 0)
        environment = dict(os.environ)
        environment.pop("HOME", None)
        self.assertEqual(self.run_shell("cd", env=environment).returncode, 1)
        environment["HOME"] = str(self.directory)
        result = self.run_shell(script=f"cd\n{report}\n", env=environment)
        self.assertEqual((result.stdout, result.stderr, result.returncode),
                         (self.directory.name + "\n", "", 0))

    def test_exit_validation_last_status_and_ignored_suffix(self):
        later = python_command("print('must not run')")
        result = self.run_shell(script=f"exit 7\n{later}\n")
        self.assertEqual((result.stdout, result.stderr, result.returncode), ("", "", 7))
        fail = python_command("import sys; sys.exit(9)")
        self.assertEqual(self.run_shell(script=f"{fail}\n   \nexit\n").returncode, 9)
        for value in ("-1", "256", "bad", "1 2", "'١'", "'" + "9" * 5000 + "'"):
            with self.subTest(value=value):
                self.assertEqual(self.run_shell("exit " + value).returncode, 2)
        self.assertEqual(self.run_shell("exit " + "0" * 5000).returncode, 0)

    def test_stdin_script_is_separate_from_command_data(self):
        reader = python_command("import sys; print('bytes',len(sys.stdin.buffer.read()))")
        later = python_command("print('later')")
        result = self.run_shell(script=f"{reader}\n{later}\n")
        self.assertEqual((result.stdout, result.stderr, result.returncode),
                         ("bytes 0\nlater\n", "", 0))
        result = self.run_shell(reader, data="input data")
        self.assertEqual((result.stdout, result.stderr, result.returncode), ("bytes 10\n", "", 0))

    def test_successful_pipeline_reaps_every_direct_child(self):
        shell = mini_shell.Shell(diagnostic=io.StringIO(), child_stdin=subprocess.DEVNULL)
        command = python_command("import sys; sys.exit(0)")
        result = shell.run_line(command + " | " + command)
        self.assertEqual(result.status, 0)
        self.assert_reaped(shell.last_children)

    def test_partial_launch_failure_stops_and_reaps_started_child(self):
        shell = mini_shell.Shell(diagnostic=io.StringIO())
        self.addCleanup(lambda: mini_shell.stop_and_reap(shell.last_children))
        command = python_command("import time; time.sleep(60)")
        missing = quote(str(self.directory / "missing-stage"))
        self.assertEqual(shell.run_line(command + " | " + missing).status, 127)
        self.assertEqual(len(shell.last_children), 1)
        self.assert_reaped(shell.last_children)


    def test_sigint_during_spawn_registers_and_reaps_real_child(self):
        shell = mini_shell.Shell(diagnostic=io.StringIO())
        created = []
        self.addCleanup(lambda: mini_shell.stop_and_reap(created))
        real_popen = subprocess.Popen
        previous_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, previous_handler)

        class SignalAfterSpawn(real_popen):
            def _execute_child(child_self, *args, **kwargs):
                super()._execute_child(*args, **kwargs)
                created.append(child_self)
                # Actual parent SIGINT, synchronized after real OS process
                # creation but before Popen returns to the shell executor.
                os.kill(os.getpid(), signal.SIGINT)

        first = python_command("import time; time.sleep(60)")
        next_stage = python_command("raise AssertionError('must not launch')")
        with mock.patch.object(mini_shell.subprocess, "Popen", SignalAfterSpawn):
            result = shell.run_line(first + " | " + next_stage)
        self.assertEqual(result.status, 130)
        self.assertEqual(len(created), 1)
        self.assertEqual(shell.last_children, created)
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)
        self.assert_reaped(created)

    def test_ignored_sigint_disposition_is_preserved_in_child(self):
        previous_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            result = self.run_shell(python_command(
                "import signal; print(signal.getsignal(signal.SIGINT) == signal.SIG_IGN)"))
            self.assertEqual((result.stdout, result.stderr, result.returncode), ("True\n", "", 0))
            self.assertEqual(signal.getsignal(signal.SIGINT), signal.SIG_IGN)
        finally:
            signal.signal(signal.SIGINT, previous_handler)

    def test_non_main_thread_execution_is_rejected_without_launch(self):
        shell = mini_shell.Shell(diagnostic=io.StringIO())
        outcomes = []
        with mock.patch.object(mini_shell.subprocess, "Popen") as launch:
            worker = threading.Thread(target=lambda: outcomes.append(shell.run_line("unused")))
            worker.start()
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())
            launch.assert_not_called()
        self.assertEqual([outcome.status for outcome in outcomes], [2])
        self.assertIn("main thread", shell.diagnostic.getvalue())

    def test_uncooperative_child_is_killed_after_grace_and_reaped(self):
        ready = self.directory / "ready"
        shell = mini_shell.Shell(diagnostic=io.StringIO())
        self.addCleanup(lambda: mini_shell.stop_and_reap(shell.last_children))
        first = python_command("import signal,pathlib,time,sys; signal.signal(signal.SIGTERM,signal.SIG_IGN); "
                               "pathlib.Path(sys.argv[1]).write_text('ready'); time.sleep(60)", str(ready))
        missing = str(self.directory / "missing-stage")
        real_popen = subprocess.Popen

        def launch(argv, **kwargs):
            if argv[0] == missing:
                deadline = time.monotonic() + 3
                while not ready.exists():
                    if time.monotonic() > deadline:
                        raise AssertionError("child did not install its signal handler")
                    time.sleep(.005)
            return real_popen(argv, **kwargs)

        with mock.patch.object(mini_shell.subprocess, "Popen", side_effect=launch):
            self.assertEqual(shell.run_line(first + " | " + quote(missing)).status, 127)
        self.assertEqual(shell.last_children[0].returncode, -9)
        self.assert_reaped(shell.last_children)


if __name__ == "__main__":
    unittest.main()
