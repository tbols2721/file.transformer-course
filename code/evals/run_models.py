"""Bounded run: one model, all three tasks; caller owns GPU lock and timeout.

Writes <out>/<label>/<task>/ (default work/chapters/ch58) with the response cache in
--cache (default work/chapters/ch58/cache). The author's reference run is runs/58;
--out runs/58 --cache runs/58/cache reproduces that location (and its cache hits).
"""
import argparse
import json
import time
from pathlib import Path
from harness import HFRunner,load_task,run,ROOT,atomic_json,io_args,parse_io

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('model'); ap.add_argument('label'); ap.add_argument('--device',default='cpu')
    a=parse_io(io_args(ap,cache=True))
    start=time.perf_counter(); runner=HFRunner(a.model,a.device)
    summaries={}
    for name in ['arithmetic','instructions','papers']:
        task,items=load_task(ROOT/'code/evals/tasks/registry.json',name)
        params={'max_new_tokens':96 if name=='arithmetic' else 48,'temperature':0.0,'top_p':1.0,'seed':58}
        result=run(task,items,runner,params,a.out/a.label/name,a.cache,16 if name!='papers' else 4)
        summaries[name]={k:result[k] for k in ['accuracy','group_mean_ci','failures','truncated','seconds']}
        if result['failures']: raise RuntimeError('generation failed; inspect report')
    elapsed=time.perf_counter()-start
    atomic_json(a.out/a.label/'timing.json',{'seconds':elapsed,'gpu_minutes':elapsed/60 if a.device=='cuda' else 0,'summaries':summaries})
    print(f'total_seconds={elapsed:.3f}; device={a.device}',flush=True)
if __name__=='__main__': main()
