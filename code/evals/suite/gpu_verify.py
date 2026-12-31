"""One bounded host job; invoke only under flock .gpu.lock timeout 480.

Writes to --out (default work/chapters/ch62); the archived evidence used --out runs/62.
"""
import argparse
import os
import subprocess
import sys
import time
from .support import ROOT,write
from .training import measure
from .measure import replay


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',default='work/chapters/ch62'); a=p.parse_args()
    out=ROOT/a.out; rel=a.out.rstrip('/')
    start=time.perf_counter(); rows=[]
    for kind in ('gpt','translation'):
        for seed in range(3): rows.append(measure(kind,seed,'cuda'))
    write(out/'training-gpu.json',rows)
    for r in rows: print(f"{r['kind']} seed={r['seed']} device=cuda initial={r['initial']:.6f} final={r['final']:.6f} grad_max={r['grad_max']:.6f} clipped={r['clipped_max']:.6f} tok/s={r['tokens_per_second']:.1f} seconds={r['seconds']:.3f}",flush=True)
    result=replay('cuda'); write(out/'replay-gpu.json',result)
    for row in result: print('replay',row,flush=True)
    env={**os.environ,'CH62_GPU':'1','CH62_SPARK':'1',
         'CH62_RECEIPT':str(out/'spark/pytest.json'),
         'COVERAGE_FILE':str(out/'spark/.coverage')}
    (out/'spark').mkdir(parents=True,exist_ok=True)
    cmds=[(['-m','pytest','-c','code/evals/suite/pytest.ini','code/evals/suite','-q','-rs',
            '--cov=code',f'--cov-report=json:{rel}/spark/coverage.json','--cov-report=term:skip-covered',
            f'--junitxml={rel}/spark/junit.xml'],'spark-suite.log'),
          (['-m','evals.suite.endpoint','--device','cuda','--out',f'{rel}/endpoint.json'],'endpoint.log')]
    for cmd,log in cmds:
        with (out/log).open('w') as f:
            subprocess.run([sys.executable,*cmd],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=150,check=True)
        print('completed',log,flush=True)
    write(out/'gpu-verify-time.json',dict(seconds=time.perf_counter()-start))

if __name__=='__main__': main()
