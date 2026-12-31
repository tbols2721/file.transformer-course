import os
import sys
print("parent:", os.getpid(), flush=True)
child = os.fork()
if child == 0:
    print("child before exec:", os.getpid(), "ppid:", os.getppid(), flush=True)
    os.execv(sys.executable, [sys.executable, "-c",
             "import os; print('child after exec:', os.getpid(), flush=True)"])
else:
    pid, status = os.waitpid(child, 0)
    print("wait collected:", pid)
    print("exit code:", os.waitstatus_to_exitcode(status))
    print("parent still:", os.getpid())
# exec replaces the child; wait collects its termination status.
# Run before importing threaded numerical libraries.
