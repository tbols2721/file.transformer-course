"""Launch the fixed 12-job grid sequentially with machine-wide flock and timeouts."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'work/chapters/ch49/grid')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    env={**os.environ,'OMP_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1'}
    records=[]
    for size in ['s','m','l','xl']:
        for steps in [32,128,512]:
            name=f'{size}-{steps}'
            cmd=['flock','-w','60',str(ROOT/'.gpu.lock'),'timeout','140',sys.executable,
                 str(ROOT/'code/research/scaling49.py'),'train','--size',size,'--steps',str(steps),
                 '--device','cuda','--seconds','120','--out',str(args.out/name)]
            begin=time.monotonic()
            with (args.out/f'{name}.log').open('w') as log:
                result=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
            record={'name':name,'returncode':result.returncode,'wall_seconds_including_lock_wait':time.monotonic()-begin,'command':cmd}
            records.append(record)
            (args.out/'jobs.json').write_text(json.dumps(records,indent=2)+'\n')
            print(json.dumps(record),flush=True)
            if result.returncode: raise SystemExit(f'Stopped after failed job {name}; inspect log; no automatic rerun.')
if __name__=='__main__': main()
