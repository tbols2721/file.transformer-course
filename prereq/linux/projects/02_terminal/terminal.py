#!/usr/bin/env python3
"""Educational PTY terminal: bounded ASCII screen, snapshot and curses frontends.

Not a security sandbox or a full VT implementation. See README for the grammar.
"""
from __future__ import annotations

import argparse
import curses
import errno
import fcntl
import math
import os
import pty
import select
import signal
import struct
import sys
import termios
import time


class TerminalSignal(Exception):
    """An external termination request handled through normal cleanup."""

    def __init__(self, number):
        super().__init__(f"received signal {number}")
        self.number = number


def validate_size(rows, cols):
    if type(rows) is not int or type(cols) is not int or not (2 <= rows <= 200 and 2 <= cols <= 300):
        raise ValueError("screen dimensions must be integers: rows 2..200, columns 2..300")


class Screen:
    """A bounded character grid. Each accepted printable byte occupies one cell."""

    def __init__(self, rows=24, cols=80):
        validate_size(rows, cols)
        self.rows, self.cols = rows, cols
        self.cells = [[" "] * cols for _ in range(rows)]
        self.row = self.col = 0
        self.wrap = False
        self.state = "text"
        self.sequence = bytearray()
        self.ignored = 0

    def resize(self, rows, cols):
        new = Screen(rows, cols)
        for r in range(min(rows, self.rows)):
            for c in range(min(cols, self.cols)):
                new.cells[r][c] = self.cells[r][c]
        self.rows, self.cols, self.cells = rows, cols, new.cells
        self.row, self.col = min(self.row, rows - 1), min(self.col, cols - 1)
        self.wrap = False

    def lines(self):
        return ["".join(row) for row in self.cells]

    def _down(self):
        if self.row == self.rows - 1:
            self.cells.pop(0)
            self.cells.append([" "] * self.cols)
        else:
            self.row += 1

    def _csi(self, final):
        try:
            text = self.sequence.decode("ascii")
            if any(ch not in "0123456789;" for ch in text):
                raise ValueError("private or intermediate sequence")
            params = [int(x) if x else 0 for x in text.split(";")]
            if len(params) > 4 or any(x > 10000 for x in params):
                raise ValueError("out of range")
        except ValueError:
            self.ignored += 1
            return
        n = params[0] or 1
        if final in "ABCD" and len(params) == 1:
            self.wrap = False
            dr, dc = {"A": (-n, 0), "B": (n, 0), "C": (0, n), "D": (0, -n)}[final]
            self.row = max(0, min(self.rows - 1, self.row + dr))
            self.col = max(0, min(self.cols - 1, self.col + dc))
        elif final in "Hf" and len(params) <= 2:
            self.wrap = False
            self.row = min(self.rows - 1, (params[0] or 1) - 1)
            self.col = min(self.cols - 1, ((params[1] if len(params) == 2 else 0) or 1) - 1)
        elif final == "G" and len(params) == 1:
            self.wrap = False
            self.col = min(self.cols - 1, n - 1)
        elif final == "J" and params == [2]:
            self.wrap = False
            self.cells = [[" "] * self.cols for _ in range(self.rows)]
        elif final == "K" and len(params) == 1 and params[0] in (0, 1, 2):
            self.wrap = False
            lo = self.col if params[0] == 0 else 0
            hi = self.col + 1 if params[0] == 1 else self.cols
            self.cells[self.row][lo:hi] = [" "] * (hi - lo)
        elif final == "m":
            self.ignored += 1  # Attributes deliberately omitted from this grid.
        else:
            self.ignored += 1

    def feed(self, data):
        if not isinstance(data, bytes):
            raise TypeError("feed requires bytes")
        for byte in data:
            if self.state == "osc":
                if byte == 7:
                    self.state = "text"
                elif byte == 27:
                    self.state = "osc_escape"
                continue
            if self.state == "osc_escape":
                self.state = "text" if byte in (7, 92) else ("osc_escape" if byte == 27 else "osc")
                continue
            if self.state == "discard_csi":
                if 64 <= byte <= 126:
                    self.state = "text"
                continue
            if self.state == "escape":
                if byte == 91:
                    self.state = "csi"
                    self.sequence.clear()
                elif byte == 93:
                    self.state = "osc"
                    self.ignored += 1
                else:
                    self.state = "text"
                    self.ignored += 1
                continue
            if self.state == "csi":
                if 64 <= byte <= 126:
                    self._csi(chr(byte))
                    self.sequence.clear()
                    self.state = "text"
                elif len(self.sequence) < 64:
                    self.sequence.append(byte)
                else:
                    self.sequence.clear()
                    self.state = "discard_csi"
                    self.ignored += 1
                continue
            if byte == 27:
                self.state = "escape"
            elif byte == 13:
                self.col = 0
                self.wrap = False
            elif byte == 10:
                self._down()
                self.wrap = False
            elif byte == 8:
                self.col = max(0, self.col - 1)
                self.wrap = False
            elif byte == 9:
                self.col = min(self.cols - 1, (self.col // 8 + 1) * 8)
                self.wrap = False
            elif 32 <= byte <= 126:
                if self.wrap:
                    self.col = 0
                    self._down()
                self.cells[self.row][self.col] = chr(byte)
                self.wrap = self.col == self.cols - 1
                if not self.wrap:
                    self.col += 1
            elif byte >= 128:
                self.ignored += 1  # ASCII subset; no UTF-8 decoding claim.


def set_size(fd, rows, cols):
    validate_size(rows, cols)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


def launch(command, rows, cols):
    validate_size(rows, cols)
    if (not isinstance(command, (list, tuple)) or not command or not command[0]
            or any(not isinstance(x, str) or "\0" in x for x in command)):
        raise ValueError("command must be a nonempty argv without NUL")
    pid, master = pty.fork()
    if pid == 0:
        try:
            set_size(0, rows, cols)
            env = dict(os.environ, TERM="vt100")
            os.execvpe(command[0], command, env)
        except BaseException:
            try:
                os.write(2, b"terminal: child launch failed\n")
            finally:
                os._exit(127)  # Never resume the parent's controller on error.
    try:
        os.set_blocking(master, False)
    except BaseException:
        finish(pid, master)
        raise
    return pid, master


def read_master(master):
    try:
        return os.read(master, 4096)
    except BlockingIOError:
        return None
    except OSError as error:
        if error.errno == errno.EIO:  # Linux PTY slave closed.
            return b""
        raise


def finish(pid, master):
    """Close the PTY and reap our direct child; bounded escalation on cleanup.

    Child has not previously been reaped: its PID cannot be reused during this.
    Before reaping, also terminate remaining members of its original process
    group. Job-control groups and escaped sessions are not supervised here.
    """
    os.close(master)
    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGKILL):
        observed = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if observed is not None:
            # Keep the terminal child's PID allocated until the last group
            # signal. Reaping first would permit identifier reuse.
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            _, status = os.waitpid(pid, 0)
            return os.waitstatus_to_exitcode(status)
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 0.2
        while time.monotonic() < deadline:
            observed = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            if observed is not None:
                break
            time.sleep(0.005)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


def capture(command, rows=6, cols=40, timeout=3.0, max_bytes=1_000_000):
    screen = Screen(rows, cols)
    if (type(timeout) not in (int, float) or not math.isfinite(timeout)
            or not (0 < timeout <= 60) or type(max_bytes) is not int or max_bytes < 1):
        raise ValueError("invalid capture limits")
    pid, master = launch(command, rows, cols)
    deadline, count = time.monotonic() + timeout, 0
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("terminal capture deadline exceeded")
            if not select.select([master], [], [], min(remaining, 0.05))[0]:
                continue
            data = read_master(master)
            if data is None:
                continue
            if not data:
                break
            count += len(data)
            if count > max_bytes:
                raise ValueError("terminal capture byte limit exceeded")
            screen.feed(data)
        # An EOF means all slave descriptors closed, not that wait has completed.
        # Closing all slave descriptors is allowed before child completion.
        # Honor the configured deadline rather than imposing a hidden 200ms one.
        while True:
            observed = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            if observed is not None:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("terminal capture deadline exceeded while waiting for child exit")
            time.sleep(min(0.005, remaining))
        status = finish(pid, master)
        master = None
        return screen, status, count
    finally:
        if master is not None:
            finish(pid, master)


def interactive(command):
    def main(window):
        rows, cols = window.getmaxyx()
        rows, cols = min(rows, 200), min(cols, 300)
        screen = Screen(rows, cols)
        pid, master = launch(command, rows, cols)
        try:
            pending = bytearray()
            window.nodelay(True)
            window.keypad(True)
            curses.raw()  # Ctrl-C goes as a byte to the child's line discipline.
            keys = {curses.KEY_UP: b"\x1b[A", curses.KEY_DOWN: b"\x1b[B",
                    curses.KEY_RIGHT: b"\x1b[C", curses.KEY_LEFT: b"\x1b[D",
                    curses.KEY_BACKSPACE: b"\x7f", curses.KEY_ENTER: b"\r"}
            while True:
                readable, writable, _ = select.select([master], [master] if pending else [], [], 0.02)
                if readable:
                    data = read_master(master)
                    if data == b"":
                        break
                    if data:
                        screen.feed(data)
                if writable:
                    try:
                        written = os.write(master, pending)
                        del pending[:written]
                    except BlockingIOError:
                        pass
                try:
                    key = window.get_wch()
                except curses.error:
                    key = None
                if key == "\x1d":  # Local Ctrl-] escape.
                    break
                if key == curses.KEY_RESIZE:
                    rows, cols = window.getmaxyx()
                    rows, cols = min(rows, 200), min(cols, 300)
                    screen.resize(rows, cols)
                    set_size(master, rows, cols)
                    window.erase()
                elif isinstance(key, str) and (ord(key) < 128):
                    pending.extend(b"\r" if key == "\n" else key.encode("ascii"))
                elif key in keys:
                    pending.extend(keys[key])
                if len(pending) > 65536:
                    raise ValueError("terminal input backlog exceeded")
                for r, line in enumerate(screen.lines()):
                    try:
                        window.addnstr(r, 0, line, cols)
                    except curses.error:
                        pass  # Curses reports an error after filling bottom-right.
                window.move(screen.row, screen.col)
                window.refresh()
        finally:
            finish(pid, master)
    def interrupted(number, frame):
        # A second ordinary termination request must not abort the first
        # request's descriptor, process, and curses cleanup halfway through.
        for watched in previous:
            signal.signal(watched, signal.SIG_IGN)
        raise TerminalSignal(number)

    previous = {}
    try:
        for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous[number] = signal.signal(number, interrupted)
        curses.wrapper(main)
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interactive", action="store_true", help="curses frontend; Ctrl-] exits locally")
    parser.add_argument("--rows", type=int, default=6)
    parser.add_argument("--cols", type=int, default=40)
    parser.add_argument("--timeout", type=float, default=3.0)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("supply a command after --")
    try:
        if args.interactive:
            interactive(command)
            return 0
        screen, status, _ = capture(command, args.rows, args.cols, args.timeout)
        for line in screen.lines():
            print(line.rstrip())
        print(f"[child status {status}]")
        return status if status >= 0 else 128 - status
    except TerminalSignal as error:
        return 128 + error.number
    except (OSError, ValueError, TimeoutError, curses.error) as error:
        print(f"terminal: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(cli())
