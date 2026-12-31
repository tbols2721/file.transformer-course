#!/usr/bin/env python3
"""Replay reference solutions; this is author verification, not learner progress."""
import json,os,pathlib,subprocess,tempfile
ROOT=pathlib.Path(__file__).resolve().parents[3]
HERE=ROOT/'code/day0/linux/drills'
rows=json.loads((HERE/'catalog.json').read_text())
passed=0
(ROOT/'work/day0/linux').mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=ROOT/'work/day0/linux',prefix='solutions-') as tmp:
 env={'PATH':'/usr/bin:/bin','HOME':str(pathlib.Path.home()),'LC_ALL':'C','LINUX_DRILL_ROOT':tmp}
 for d in rows:
  cmd=['bash',str(HERE/'drill.sh'),str(d['n'])]
  subprocess.run(cmd,env=env,check=True,stdout=subprocess.DEVNULL)
  solution=subprocess.check_output(cmd+['--solution'],env=env,text=True)
  subprocess.run(['bash','--noprofile','--norc','-c',solution],cwd=pathlib.Path(tmp)/f"{d['n']:02}",env=env,check=True,stdout=subprocess.DEVNULL)
  p=subprocess.run(cmd+['--check'],env=env,text=True,capture_output=True)
  print(p.stdout.strip()); passed+=p.returncode==0
print(f'{passed}/60')
raise SystemExit(0 if passed==60 else 1)
