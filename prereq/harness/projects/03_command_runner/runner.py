"""A bounded Linux foreground-command runner, not an execution sandbox.

Only execute authorized commands. cwd checks choose a starting directory; they
do not restrict the program's filesystem, network, or process authority.
"""

import argparse
import base64
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import threading
import time


@dataclass(frozen=True)
class Result:
    state: str
    returncode: int | None
    stdout: bytes
    stderr: bytes
    stdout_read: int
    stderr_read: int
    stdout_truncated: bool
    stderr_truncated: bool
    stdin_written: int
    stdin_closed_early: bool
    capture_eof: bool
    pid: int | None
    error: str | None = None

    @property
    def ok(self):
        return self.state == "exited" and self.returncode == 0

    def protocol(self):
        """Encode byte streams without rendering terminal control characters."""
        return {
            "state": self.state, "ok": self.ok, "returncode": self.returncode,
            "stdout_base64": base64.b64encode(self.stdout).decode("ascii"),
            "stderr_base64": base64.b64encode(self.stderr).decode("ascii"),
            "stdout_read": self.stdout_read, "stderr_read": self.stderr_read,
            "stdout_truncated": self.stdout_truncated, "stderr_truncated": self.stderr_truncated,
            "stdin_written": self.stdin_written, "stdin_closed_early": self.stdin_closed_early,
            "capture_eof": self.capture_eof, "error": self.error,
        }


def _text(value, name, *, empty=True):
    if type(value) is not str or "\x00" in value or (not empty and not value):
        raise ValueError(f"{name} must be a NUL-free string" + ("" if empty else " with content"))
    try:
        return len(os.fsencode(value))
    except UnicodeEncodeError as error:
        raise ValueError(f"{name} is not encodable for this operating system") from error


def _validate(argv, workspace, cwd, env, input_data, timeout, output_limit, grace):
    if sys.platform != "linux":
        raise ValueError("this implementation requires Linux waitid/process-group semantics")
    if threading.current_thread() is not threading.main_thread():
        raise ValueError("run must be called in Python's main thread")
    if signal.getsignal(signal.SIGCHLD) != signal.SIG_DFL:
        raise ValueError("run requires the default SIGCHLD disposition and exclusive child ownership")
    interrupt_handler = signal.getsignal(signal.SIGINT)
    if interrupt_handler != signal.SIG_IGN and not callable(interrupt_handler):
        raise ValueError("SIGINT must have a Python handler or be ignored during this operation")
    if type(argv) not in (list, tuple) or not 1 <= len(argv) <= 128:
        raise ValueError("argv must contain 1..128 strings")
    argv = tuple(argv)
    lengths = [_text(item, "argument") for item in argv]
    if not argv[0] or not os.path.isabs(argv[0]):
        raise ValueError("argv[0] must name an absolute executable path")
    if any(n > 32768 for n in lengths) or sum(n + 1 for n in lengths) > 65536:
        raise ValueError("argument byte budget exceeded")
    if env is None:
        env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
    if type(env) is not dict or len(env) > 64:
        raise ValueError("env must be a mapping of at most 64 explicit string pairs")
    env = dict(env)
    total = 0
    for key, value in env.items():
        total += _text(key, "environment key", empty=False) + _text(value, "environment value") + 2
        if "=" in key:
            raise ValueError("environment key cannot contain =")
    if total > 16384:
        raise ValueError("environment byte budget exceeded")
    if type(input_data) is not bytes or len(input_data) > 1048576:
        raise ValueError("input_data must be bytes of length at most 1048576")
    for value, name, lower, upper in ((timeout, "timeout", 0.001, 60), (grace, "grace", 0, 1)):
        if type(value) not in (int, float) or not lower <= value <= upper or not math.isfinite(value):
            raise ValueError(f"{name} outside finite interval [{lower},{upper}]")
    if type(output_limit) is not int or not 0 <= output_limit <= 1048576:
        raise ValueError("per-stream output_limit must be a plain integer from 0 through 1048576")
    _text(cwd, "cwd")
    if os.path.isabs(cwd):
        raise ValueError("cwd must be relative to workspace")
    root = Path(workspace).resolve(strict=True)
    target = (root / cwd).resolve(strict=True)
    if not root.is_dir() or not target.is_dir() or not target.is_relative_to(root):
        raise ValueError("starting cwd must resolve to a directory inside workspace")
    return argv, target, env


@contextmanager
def _register_before_sigint():
    """A caught signal resets at exec; a blocked signal mask would be inherited."""
    previous = signal.getsignal(signal.SIGINT)
    if previous == signal.SIG_IGN:
        yield
        return
    pending = False

    def remember(signum, frame):
        nonlocal pending
        pending = True

    signal.signal(signal.SIGINT, remember)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
        if pending:
            signal.raise_signal(signal.SIGINT)


def _observe(child):
    # Do not call Popen.poll(): it reaps the leader, releasing its numeric PID.
    return os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)


def _group_signal(child, number):
    # The caller still owns an unreaped leader, so this PGID cannot be reused.
    try:
        _observe(child)
    except ChildProcessError as error:
        raise RuntimeError("lost child ownership; refusing numeric process-group signal") from error
    try:
        os.killpg(child.pid, number)
    except ProcessLookupError:
        pass


def _cleanup(child, grace):
    """Close pipes, stop the original process group, then reap its direct child.

    Escaped sessions/groups are outside this mechanism. A SIGKILL cannot ensure
    a hard wait deadline for a task stuck in uninterruptible kernel sleep.
    """
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        for stream in (child.stdin, child.stdout, child.stderr):
            if stream is not None:
                stream.close()
        # No wait/poll occurs before the last group signal; preserve PID identity.
        _group_signal(child, signal.SIGTERM)
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            time.sleep(min(0.01, max(0, deadline - time.monotonic())))
        _group_signal(child, signal.SIGKILL)
        return child.wait()
    finally:
        signal.signal(signal.SIGINT, previous)


def run(argv, *, workspace, cwd=".", env=None, input_data=b"", timeout=5.0,
        output_limit=65536, grace=0.1, cancelled=lambda: False):
    """Run one foreground command with explicit argv and bounded captured bytes.

    Validation errors and unexpected Python/callback errors raise. Spawn errors
    are results. Other terminal states are exited, timeout, output_limit, and
    cancelled. None of these states proves the user's larger task succeeded.
    The cancellation callback must return a bool promptly. No other code may
    reap this runner's direct child. There is no persistent job/resume protocol.
    """
    argv, target, env = _validate(argv, workspace, cwd, env, input_data, timeout, output_limit, grace)
    if not callable(cancelled):
        raise ValueError("cancelled must be callable")

    def cancellation():
        value = cancelled()
        if type(value) is not bool:
            raise TypeError("cancellation callback must return a bool")
        return value

    if cancellation():
        return Result("cancelled", None, b"", b"", 0, 0, False, False, 0, False, False, None)
    child = None
    selector = selectors.DefaultSelector()
    captured = {"stdout": bytearray(), "stderr": bytearray()}
    counts = {"stdout": 0, "stderr": 0}
    truncated = {"stdout": False, "stderr": False}
    remaining_outputs = {"stdout", "stderr"}
    written = 0
    input_closed_early = False
    state = "exited"
    deadline = time.monotonic() + timeout
    try:
        with _register_before_sigint():
            try:
                child = subprocess.Popen(argv, cwd=target, env=env, stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         shell=False, close_fds=True, start_new_session=True,
                                         bufsize=0)
            except OSError as error:
                return Result("spawn_error", None, b"", b"", 0, 0, False, False, 0,
                              False, False, None, f"{type(error).__name__}: {error}")

        for name in ("stdout", "stderr"):
            stream = getattr(child, name)
            os.set_blocking(stream.fileno(), False)
            selector.register(stream, selectors.EVENT_READ, name)
        if input_data:
            os.set_blocking(child.stdin.fileno(), False)
            selector.register(child.stdin, selectors.EVENT_WRITE, "stdin")
        else:
            child.stdin.close()

        while True:
            if cancellation():
                state = "cancelled"
                break
            left = deadline - time.monotonic()
            if left <= 0:
                state = "timeout"
                break
            exited = _observe(child) is not None
            if exited and not remaining_outputs:
                if written < len(input_data):
                    input_closed_early = True
                break
            events = selector.select(min(0.02, left))
            for key, mask in events:
                stream, name = key.fileobj, key.data
                if name == "stdin":
                    try:
                        amount = os.write(stream.fileno(), input_data[written:written + 65536])
                        written += amount
                    except BlockingIOError:
                        continue
                    except BrokenPipeError:
                        input_closed_early = True
                        amount = None
                    if amount is None or written == len(input_data):
                        selector.unregister(stream)
                        stream.close()
                    continue
                room = output_limit - len(captured[name])
                try:
                    data = os.read(stream.fileno(), min(65536, room + 1))
                except BlockingIOError:
                    continue
                if not data:
                    selector.unregister(stream)
                    stream.close()
                    remaining_outputs.remove(name)
                    continue
                counts[name] += len(data)
                captured[name].extend(data[:room])
                if len(data) > room:
                    truncated[name] = True
                    state = "output_limit"
                    break
            if state == "output_limit":
                break
    finally:
        selector.close()
        if child is not None:
            returncode = _cleanup(child, grace)

    return Result(state, returncode, bytes(captured["stdout"]), bytes(captured["stderr"]),
                  counts["stdout"], counts["stderr"], truncated["stdout"], truncated["stderr"],
                  written, input_closed_early, not remaining_outputs, child.pid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--cwd", default=".")
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--limit", type=int, default=65536)
    parser.add_argument("--input", default="", help="UTF-8 text sent on stdin; library also accepts binary bytes")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    try:
        result = run(command, workspace=args.workspace, cwd=args.cwd, input_data=args.input.encode("utf-8"),
                     timeout=args.timeout, output_limit=args.limit)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result.protocol(), sort_keys=True))
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
