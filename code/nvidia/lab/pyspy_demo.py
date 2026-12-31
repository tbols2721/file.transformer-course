# Historical Chapter 28b demo, copied from runs/28b/pyspy_demo.py on 2026-10-06.
# Host-specific reference; inspect before running. GPU demos require the shared lock.
import subprocess
from pathlib import Path
p=subprocess.Popen(['.venv/bin/python','-c','import time; time.sleep(15)'])
try:
 r=subprocess.run(['runs/28b/tool-bin/py-spy','dump','--pid',str(p.pid)],capture_output=True,text=True,timeout=8)
 Path('runs/28b/pyspy.txt').write_text('Owned Python sleep subprocess; py-spy dump --pid '+str(p.pid)+'\n'+r.stdout+r.stderr+'exit='+str(r.returncode)+'\n')
finally:
 p.terminate(); p.wait()
