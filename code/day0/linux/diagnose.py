#!/usr/bin/env python3
"""Small owned reproductions, not invented production incident history."""
import os,pathlib,subprocess,tempfile
root=pathlib.Path(__file__).resolve().parents[3]
(root/'work/day0/linux').mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=root/'work/day0/linux',prefix='diagnose-') as tmp:
 p=pathlib.Path(tmp)
 def run(args,**kw):
  r=subprocess.run(args,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,**kw); print(r.stdout,end=''); print('status='+str(r.returncode))
 print('CASE cron-like PATH (controlled)')
 run(['/usr/bin/env','-i','PATH=/usr/bin:/bin','/bin/sh','-c','python -V'])
 run(['/usr/bin/env','-i',str(root/'.venv/bin/python'),'-c','print("explicit project interpreter works")'])
 print('CASE mode denial (owned analogue of bind mount permission failure)')
 f=p/'model'; f.write_text('weights\n'); f.chmod(0)
 run(['/bin/cat',str(f)])
 f.chmod(0o600); run(['/bin/cat',str(f)])
 print('CASE deleted open file (controlled, not a full disk)')
 f=p/'unlinked'; f.write_bytes(b'x'*1048576)
 with f.open('rb') as held:
  f.unlink(); st=os.fstat(held.fileno())
  print(f'pathname exists={f.exists()} held links={st.st_nlink} held bytes={st.st_size}')
  print('fd target='+os.readlink(f'/proc/self/fd/{held.fileno()}'))
  run(['lsof','-a','-p',str(os.getpid()),'+L1','-Fn'])
 print('descriptor closed; no owned pathname remains')
