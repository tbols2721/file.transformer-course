"""Owned subprocess fixtures. The subreaper setting affects this worker only."""

import ctypes
import json
import os
from pathlib import Path
import signal
import sys
import time

from runner import run


def descendant_worker(mode, directory):
    # PR_SET_CHILD_SUBREAPER: adopt our own orphaned fixture descendants so this
    # worker, rather than the host's PID 1, can verify and reap them explicitly.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot set fixture subreaper")
    source = """
import os, signal, time
from pathlib import Path
pid = os.fork()
if pid == 0:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if MODE == 'closed':
        os.close(1)
        os.close(2)
    Path('descendant.pid.pending').write_text(str(os.getpid()))
    Path('descendant.pid.pending').replace('descendant.pid')
    while True:
        time.sleep(10)
else:
    while not Path('descendant.pid').exists():
        time.sleep(0.001)
    os._exit(0)
""".replace("MODE", repr(mode))
    pid = None
    try:
        result = run([sys.executable, "-B", "-c", source], workspace=directory,
                     timeout=0.5, grace=0.03)
        pid = int((Path(directory) / "descendant.pid").read_text())
        end = time.monotonic() + 3
        observed = None
        while observed is None and time.monotonic() < end:
            observed = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            if observed is None:
                time.sleep(0.01)
        if observed is None:
            raise AssertionError("original-group descendant survived runner cleanup")
        _, status = os.waitpid(pid, 0)
        pid = None
        print(json.dumps({"runner_state": result.state, "leader_returncode": result.returncode,
                          "capture_eof": result.capture_eof,
                          "descendant_signal": os.waitstatus_to_exitcode(status),
                          "descendant_reaped": True}, sort_keys=True))
    finally:
        marker = Path(directory) / "descendant.pid"
        if pid is None and marker.exists():
            candidate = int(marker.read_text())
            try:
                os.waitid(os.P_PID, candidate, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            except ChildProcessError:
                pass
            else:
                pid = candidate
        if pid is not None:
            # It is our direct unreaped child now; do not signal a reaped PID.
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(pid, 0)


if __name__ == "__main__":
    descendant_worker(sys.argv[1], sys.argv[2])
