#!/usr/bin/env python3
"""Independent hand-grid, byte-stream, real PTY and cleanup checks."""
import os
import curses
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import termios
import time
import unittest
from unittest import mock

import terminal
from terminal import Screen, capture, finish, launch, read_master, interactive


class ScreenTests(unittest.TestCase):
    def test_overwrite_cursor_and_erase(self):
        s = Screen(3, 8)
        s.feed(b"hello\rJ\x1b[2;3Hxy\x1b[1;3H\x1b[K")
        self.assertEqual(s.lines(), ["Je      ", "  xy    ", "        "])
        self.assertEqual((s.row, s.col), (0, 2))

    def test_lf_is_not_cr_and_delayed_wrap(self):
        s = Screen(2, 4)
        s.feed(b"abcd")
        self.assertEqual((s.row, s.col, s.wrap), (0, 3, True))
        s.feed(b"e")
        self.assertEqual(s.lines(), ["abcd", "e   "])
        s.feed(b"\nf")
        self.assertEqual(s.lines(), ["e   ", " f  "])

    def test_scroll_backspace_tab_and_resize(self):
        s = Screen(2, 10)
        s.feed(b"a\tZ\r\nsecond\r\nthird\b!")
        self.assertEqual(s.lines(), ["second    ", "thir!     "])
        s.resize(3, 6)
        self.assertEqual(s.lines(), ["second", "thir! ", "      "])

    def test_fragmentation_equivalence_and_hand_result(self):
        data = b"secret\x1b[2J\x1b[Hok\x1b]0;not rendered\x07!"
        whole = Screen(2, 8)
        whole.feed(data)
        self.assertEqual(whole.lines(), ["ok!     ", "        "])
        for cut in range(len(data) + 1):
            split = Screen(2, 8)
            split.feed(data[:cut])
            split.feed(data[cut:])
            self.assertEqual(split.lines(), whole.lines())

    def test_parser_bounds_unsupported_and_deterministic_random_bytes(self):
        import random
        s = Screen(2, 8)
        s.feed(b"\x1b[" + b"1" * 5000 + b"mX")
        self.assertEqual(s.lines()[0], "X       ")
        self.assertLessEqual(len(s.sequence), 64)
        s.feed(b"\x1b]" + b"q" * 10000 + b"\x1b\\Y")
        self.assertEqual(s.lines()[0], "XY      ")
        rng = random.Random(37)
        for _ in range(100):
            s.feed(bytes(rng.randrange(256) for _ in range(100)))
            self.assertLessEqual(len(s.sequence), 64)
            self.assertEqual(len(s.cells), 2)
            self.assertTrue(all(len(row) == 8 for row in s.cells))
            self.assertTrue(0 <= s.row < 2 and 0 <= s.col < 8)

    def test_invalid_contracts(self):
        for dims in ((0, 80), (24, 1), (201, 80), (24, 301), (True, 80)):
            with self.assertRaises(ValueError):
                Screen(*dims)
        with self.assertRaises(TypeError):
            Screen().feed("text")

    def test_ignored_attributes_do_not_cancel_pending_wrap(self):
        for ignored in (b"\x1b[0m", b"\x1b[1q", b"\x1b[?25h"):
            with self.subTest(sequence=ignored):
                screen = Screen(2, 4)
                screen.feed(b"abcd" + ignored + b"X")
                self.assertEqual(screen.lines(), ["abcd", "X   "])

    def test_osc_bell_terminates_even_after_embedded_escape(self):
        data = b"A\x1b]title\x1b\x07B"
        for cut in range(len(data) + 1):
            screen = Screen(2, 4)
            screen.feed(data[:cut])
            screen.feed(data[cut:])
            self.assertEqual(screen.lines(), ["AB  ", "    "])


class PtyTests(unittest.TestCase):
    def test_launch_rejects_invalid_requests_before_forking(self):
        with mock.patch("terminal.pty.fork") as fork:
            for command in ("bash", [], [""], ["ok", "bad\0argument"], [1]):
                with self.subTest(command=command), self.assertRaises(ValueError):
                    launch(command, 6, 40)
            for rows, cols in ((True, 40), (1, 40), (6, 65536)):
                with self.assertRaises(ValueError):
                    launch(["true"], rows, cols)
            for timeout in (True, "1", float("nan"), float("inf"), 0):
                with self.assertRaises(ValueError):
                    capture(["true"], timeout=timeout)
            fork.assert_not_called()

    def test_real_terminal_flags_size_and_controlling_session(self):
        code = (
            "import os,termios; a=termios.tcgetattr(0); "
            "print(os.isatty(0),os.isatty(1),os.isatty(2)); "
            "print(bool(a[3]&termios.ICANON),bool(a[3]&termios.ECHO)); "
            "print(os.get_terminal_size(0).lines,os.get_terminal_size(0).columns); "
            "print(os.getsid(0)==os.getpid(),os.tcgetpgrp(0)==os.getpgrp())"
        )
        s, status, count = capture([sys.executable, "-c", code], 6, 40)
        self.assertEqual(status, 0)
        self.assertGreater(count, 0)
        self.assertEqual([x.rstrip() for x in s.lines()][:4],
                         ["True True True", "True True", "6 40", "True True"])

    def test_real_child_cursor_and_status(self):
        code = "import os; os.write(1,b'old\\rnew\\x1b[2;1Hrow'); raise SystemExit(7)"
        s, status, _ = capture([sys.executable, "-c", code], 3, 8)
        self.assertEqual(status, 7)
        self.assertEqual(s.lines(), ["new     ", "row     ", "        "])

    def test_missing_executable_and_limits(self):
        s, status, _ = capture(["/nonexistent-course-terminal-fixture"], 3, 50)
        self.assertEqual(status, 127)
        self.assertEqual(s.lines()[0].rstrip(), "terminal: child launch failed")
        with self.assertRaises(TimeoutError):
            capture([sys.executable, "-c", "import time; time.sleep(10)"], timeout=0.1)
        with self.assertRaises(ValueError):
            capture([sys.executable, "-c", "print('x'*2000)"], max_bytes=100)
        with self.assertRaises(ChildProcessError):
            os.waitpid(-1, os.WNOHANG)  # All direct children launched by these calls reaped.

    def test_outside_directory_cli(self):
        script = Path(__file__).with_name("terminal.py")
        r = subprocess.run([sys.executable, str(script), "--rows", "2", "--cols", "8",
                            "--", "/usr/bin/printf", "hi"], cwd="/tmp", text=True,
                           capture_output=True, timeout=5)
        self.assertEqual((r.returncode, r.stdout, r.stderr), (0, "hi\n\n[child status 0]\n", ""))

    def test_eof_does_not_shorten_child_completion_deadline(self):
        code = "import os,time; [os.close(fd) for fd in (0,1,2)]; time.sleep(0.35); os._exit(7)"
        _, status, count = capture([sys.executable, "-c", code], timeout=2)
        self.assertEqual((status, count), (7, 0))
        with self.assertRaises(TimeoutError):
            capture([sys.executable, "-c", code], timeout=0.05)
        with self.assertRaises(ChildProcessError):
            os.waitpid(-1, os.WNOHANG)

    def test_group_signal_is_sent_before_identifier_is_reaped(self):
        pid, master = launch([sys.executable, "-c", "raise SystemExit(7)"], 6, 40)
        deadline = time.monotonic() + 2
        while os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
            if time.monotonic() >= deadline:
                finish(pid, master)
                self.fail("child did not reach an inspectable exited state")
            time.sleep(0.005)
        actual_killpg = os.killpg
        checked = []

        def checked_killpg(group, number):
            # The unreaped direct child prevents reuse of this group ID.
            self.assertIsNotNone(os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT))
            checked.append((group, number))
            return actual_killpg(group, number)

        with mock.patch("terminal.os.killpg", side_effect=checked_killpg):
            self.assertEqual(finish(pid, master), 7)
        self.assertEqual(checked, [(pid, signal.SIGKILL)])
        with self.assertRaises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)

    def test_interactive_setup_failure_reaps_child_and_closes_master(self):
        window = mock.Mock()
        window.getmaxyx.return_value = (10, 60)
        window.nodelay.side_effect = curses.error("injected setup failure")
        resources = []
        old_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}

        def tracked_launch(*args):
            owned = launch(*args)
            resources.append(owned)
            return owned

        with mock.patch("terminal.launch", side_effect=tracked_launch), \
                mock.patch("terminal.curses.wrapper", side_effect=lambda main: main(window)):
            with self.assertRaises(curses.error):
                interactive([sys.executable, "-c", "import time; time.sleep(10)"])
        self.assertEqual(len(resources), 1)
        pid, master = resources[0]
        with self.assertRaises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)
        with self.assertRaises(OSError):
            os.fstat(master)
        self.assertEqual(old_handlers, {sig: signal.getsignal(sig) for sig in old_handlers})

    def interactive_fixture(self, child_source, response=None, send_signal=None, expected_exit=0):
        script = str(Path(__file__).with_name("terminal.py"))
        command = [sys.executable, script, "--interactive", "--", sys.executable, "-c", child_source]
        wrapper = ("import subprocess,termios; original=termios.tcgetattr(0); "
                   f"p=subprocess.Popen({command!r}); print('FRONTENDPID',p.pid,flush=True); r=p.wait(); "
                   "print('RESTORED',original==termios.tcgetattr(0),r)")
        pid, master = launch([sys.executable, "-c", wrapper], 10, 60)
        observed = bytearray()
        sent = False
        deadline = time.monotonic() + 5
        try:
            while time.monotonic() < deadline:
                if select.select([master], [], [], 0.05)[0]:
                    data = read_master(master)
                    if data == b"":
                        break
                    if data:
                        observed.extend(data)
                if not sent and b"READY" in observed:
                    if send_signal is not None:
                        identified = re.search(rb"FRONTENDPID (\d+)", observed)
                        self.assertIsNotNone(identified)
                        os.kill(int(identified.group(1)), send_signal)
                    else:
                        self.assertEqual(os.write(master, response), len(response))
                    sent = True
            else:
                self.fail("interactive fixture deadline exceeded")
        finally:
            finish(pid, master)
        self.assertTrue(sent)
        self.assertIn(f"RESTORED True {expected_exit}".encode(), observed)
        return bytes(observed)

    def test_interactive_keyboard_and_terminal_restoration(self):
        data = self.interactive_fixture(
            "import time; print('READY',flush=True); s=input(); "
            "print('GOT:'+s,flush=True); time.sleep(0.1)", b"abc\r")
        self.assertIn(b"GOT:abc", data)

    def test_interactive_ctrl_c_becomes_child_signal(self):
        code = ("import time\nprint('READY',flush=True)\n"
                "try:\n time.sleep(10)\n"
                "except KeyboardInterrupt:\n print('CHILD-SIGINT',flush=True); time.sleep(0.1)\n")
        self.assertIn(b"CHILD-SIGINT", self.interactive_fixture(code, b"\x03"))

    def test_interactive_external_term_restores_terminal(self):
        self.interactive_fixture("import time; print('READY',flush=True); time.sleep(10)",
                                 send_signal=signal.SIGTERM, expected_exit=143)

    def test_interactive_local_escape_restores_terminal(self):
        self.interactive_fixture("import time; print('READY',flush=True); time.sleep(10)", b"\x1d")


if __name__ == "__main__":
    unittest.main(verbosity=2)
