"""Separate, prospectively declared seed replication of the frozen LR contrast."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    runner=Path(__file__).with_name('ch47_experiment.py')
    for seed in [2,3]:
        for lr in [0.001,0.003]:
            out=args.out/f'lr{lr:g}-s{seed}'
            result=subprocess.run([sys.executable,str(runner),'train','--out',str(out),
                '--seed',str(seed),'--lr',str(lr)],capture_output=True,text=True,timeout=180,
                env=dict(os.environ,OMP_NUM_THREADS='4'))
            (args.out/f'{out.name}.stdout.txt').write_text(result.stdout+result.stderr)
            result.check_returncode()
            row=json.loads((out/'done.json').read_text());rows.append(row)
            print(f"lr={lr:g} seed={seed} final_val={row['final_val']:.6f} cpu_seconds={row['cpu_seconds']:.2f}",flush=True)
    (args.out/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
    for seed in [2,3]:
        r=[x for x in rows if x['seed']==seed]
        print(f"seed={seed} improvement={r[0]['final_val']-r[1]['final_val']:.6f}")

if __name__=='__main__':
    main()
