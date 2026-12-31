# Historical Chapter 28b demo, copied from runs/28b/service_demo.py on 2026-10-06.
# Host-specific reference; inspect before running. GPU demos require the shared lock.
# Changed since: service.txt goes to work/chapters/ch28b (the reader's lesson folder);
# RUNS_DIR=DIR names another folder (the author's run wrote runs/28b). The three
# Jupyter state folders are fixed: they must be the ones jupyter.service names.
import json,os,subprocess,time,urllib.request
from pathlib import Path
root=Path.cwd(); home=Path.home(); service=home/'.config/systemd/user/jupyter.service'
runs=Path(os.environ.get('RUNS_DIR',root/'work/chapters/ch28b'))
state=root/'work/chapters/ch28b'
env=dict(os.environ,XDG_RUNTIME_DIR='/run/user/1000',DBUS_SESSION_BUS_ADDRESS='unix:path=/run/user/1000/bus')
def ctl(*args,check=True):
 r=subprocess.run(['systemctl','--user',*args],env=env,capture_output=True,text=True)
 if check and r.returncode: raise RuntimeError(r.stderr)
 return r.stdout+r.stderr
if service.exists() or service.is_symlink(): raise SystemExit('Existing jupyter.service preserved; demo skipped')
# Refuse to interfere with an existing listener.
import socket
s=socket.socket(); result=s.connect_ex(('127.0.0.1',8888)); s.close()
if result==0: raise SystemExit('Port 8888 already owned; demo skipped')
report=[]
try:
 for name in ('jupyter-config','jupyter-data','jupyter-runtime'):
  (state/name).mkdir(mode=0o700,parents=True,exist_ok=True)
 report.append(ctl('link',str(root/'code/nvidia/jupyter.service')))
 report.append(ctl('enable','--now','jupyter.service'))
 for _ in range(30):
  try:
   with urllib.request.urlopen('http://127.0.0.1:8888/api',timeout=1) as r:
    report.append('HTTP probe: '+str(r.status));
    report.append('curl localhost:8888/api: '+subprocess.check_output(['curl','--fail','--silent','http://localhost:8888/api'],text=True)); break
  except Exception: time.sleep(.5)
 else: raise RuntimeError('No HTTP response on 8888')
 report.append('active='+ctl('is-active','jupyter.service').strip())
 journal=subprocess.run(['journalctl','--user','-u','jupyter.service','-n','4','--no-pager'],env=env,capture_output=True,text=True).stdout
 import re
 report.append('journal excerpt (tokens redacted):\n'+re.sub(r'token=[^\s]+','token=<redacted>',journal))
finally:
 report.append(ctl('disable','--now','jupyter.service',check=False))
 if service.is_symlink() and service.resolve()==root/'code/nvidia/jupyter.service': service.unlink()
 ctl('daemon-reload',check=False)
 report.append('after cleanup: '+ctl('is-active','jupyter.service',check=False).strip())
 report.append('unit exists='+str(service.exists() or service.is_symlink()))
 runs.mkdir(parents=True,exist_ok=True); (runs/'service.txt').write_text('\n'.join(report)+'\n')
print('\n'.join(report))
