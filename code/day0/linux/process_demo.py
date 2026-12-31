#!/usr/bin/env python3
"""Own one child; waitid observes a zombie before waitpid reaps it."""
import os, pathlib, signal, subprocess
pid=os.fork()
if pid==0: os._exit(7)
try:
 os.waitid(os.P_PID,pid,os.WEXITED|os.WNOWAIT)
 print(next(x for x in pathlib.Path(f'/proc/{pid}/status').read_text().splitlines() if x.startswith('State:')),flush=True)
finally:
 got,status=os.waitpid(pid,0)
 print('reaped exit=',os.waitstatus_to_exitcode(status),sep='')
 print('proc entry after reap=',pathlib.Path(f'/proc/{pid}').exists(),sep='')
p=subprocess.Popen(['sleep','5'])
try:
 os.kill(p.pid,signal.SIGSTOP); os.waitpid(p.pid,os.WUNTRACED)
 print(next(x for x in pathlib.Path(f'/proc/{p.pid}/status').read_text().splitlines() if x.startswith('State:')),flush=True)
 os.kill(p.pid,signal.SIGCONT); p.terminate(); print('terminated returncode=',p.wait(timeout=2),sep='')
finally:
 if p.poll() is None: p.kill(); p.wait()
