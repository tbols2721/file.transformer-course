#!/usr/bin/env python3
"""Trusted course exercises; never a sandbox for untrusted shell code."""
import argparse,json,os,pathlib,subprocess,sys,tempfile
HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parents[3]
CAT=json.loads((HERE/'catalog.json').read_text())
def workspace(n):
 # The learner can isolate replays but cannot accidentally target home or /etc.
 base=pathlib.Path(os.environ.get('LINUX_DRILL_ROOT',str(ROOT/'work/day0/linux/practice'))).resolve()
 allowed=(ROOT/'work/day0/linux').resolve()
 # Tests and replays may also use a fresh folder inside the system temp dir (never the temp dir itself).
 scratch=pathlib.Path(tempfile.gettempdir()).resolve()
 if not (base.is_relative_to(allowed) or (base.is_relative_to(scratch) and base!=scratch)):
  raise ValueError('LINUX_DRILL_ROOT must stay under work/day0/linux or inside a fresh temp folder')
 base.mkdir(parents=True,exist_ok=True)
 target=base/f'{n:02}'
 if target.is_symlink(): raise ValueError('refusing symlink drill directory')
 target.mkdir(exist_ok=True)
 return target

def main():
 p=argparse.ArgumentParser(); p.add_argument('number',type=int,choices=range(1,61)); g=p.add_mutually_exclusive_group(); g.add_argument('--check',action='store_true'); g.add_argument('--solution',action='store_true'); a=p.parse_args()
 d=CAT[a.number-1]
 if a.solution: print(d['solution']); return 0
 work=workspace(a.number)
 if not a.check:
  print(f"Drill {a.number:02}: {d['title']} (level {d['level']}, L.{d['section']})\n{d['task']}\nWorkspace: {work}\nProvenance: {d['provenance']}"); return 0
 env={'PATH':'/usr/bin:/bin','LC_ALL':'C','HOME':str(pathlib.Path.home())}
 result=subprocess.run(['/bin/bash','--noprofile','--norc','-c',d['check']],cwd=work,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=10)
 print(f"{'PASS' if result.returncode==0 else 'FAIL'} {a.number:02}: {d['title']}")
 if result.returncode: print('Inspect the task and your artifact; --solution explains a reproducible repair.')
 return 0 if result.returncode==0 else 1
if __name__=='__main__':
 try: sys.exit(main())
 except (ValueError,subprocess.TimeoutExpired) as e: print(str(e),file=sys.stderr); sys.exit(2)
