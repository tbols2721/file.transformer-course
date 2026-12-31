"""CPU replay, cross-device comparison, and ten subprocess flake trials."""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
import torch
from .support import ROOT,write
from .build_goldens import snapshot
from lab_gpt.my_gpt import GPT,GPTConfig,generate


# Absolute guard for CUDA replay of the CPU-extracted goldens: a policy above the
# observed Spark CUDA maximum (3.8e-06), not a measured bound for other GPUs.
CUDA_ATOL=3e-5
MEASUREMENTS=ROOT/'code/evals/suite/goldens/replay_measurements.json'


def machine():
    """Identity of the executing environment, recorded beside every replay row."""
    return dict(host=platform.node(),machine=platform.machine(),torch=torch.__version__)


def on_generating_machine(manifest):
    """Bitwise replay is a fair demand only where the golden logits were extracted."""
    return platform.node()==manifest['host'] and torch.__version__==manifest['torch']


def replay(device):
    manifest=json.loads((ROOT/'code/evals/suite/goldens/manifest.json').read_text())
    atol,rtol=manifest['logit_atol'],manifest['logit_rtol']
    rows=[]
    for r in manifest['gpt']:
        path=ROOT/'code/evals/suite/goldens'/r['checkpoint']
        ck=torch.load(path,map_location=device,weights_only=True)
        model=GPT(GPTConfig(**ck['config'])).to(device).eval()
        model.load_state_dict(ck['model'])
        ids=torch.tensor([[0,1,2,3]],device=device)  # (B,T)
        with torch.no_grad():
            logits=model(ids).cpu()  # (B,T,V)
            tokens=generate(model,ids,12,temperature=0).cpu().tolist()
        expected=torch.tensor(r['logits'])  # (B,T,V)
        diff=(logits-expected).abs()  # (B,T,V)
        allowed=atol+rtol*expected.abs()  # (B,T,V) per-element allclose bound
        rows.append(dict(seed=r['seed'],device=device,max_abs=diff.max().item(),
            tolerance_used=(diff/allowed).max().item(),within_tolerance=bool((diff<=allowed).all()),
            tokens_equal=tokens==r['tokens'],atol=atol,rtol=rtol,**machine()))
    return rows


def flakes(out):
    rows=[]; out=Path(out); out.mkdir(parents=True,exist_ok=True)
    for repeat in range(10):
        cmd=[sys.executable,'-m','pytest','-c','code/evals/suite/pytest.ini','code/evals/suite',
             '-q','-m','(property or training) and not gpu']
        started=time.perf_counter()
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'4'}
        env.pop('CH62_RECEIPT',None)
        result=subprocess.run(cmd,cwd=ROOT,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
        (out/f'{repeat}.log').write_text(result.stdout)
        rows.append(dict(repeat=repeat,returncode=result.returncode,seconds=time.perf_counter()-started,tail=result.stdout.splitlines()[-1]))
        print(repeat,result.returncode,rows[-1]['tail'],flush=True)
    write(out/'report.json',rows)
    if any(r['returncode'] for r in rows): raise SystemExit(1)


def main():
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['replay','flakes']); p.add_argument('--device',default='cpu');p.add_argument('--out',required=True)
    a=p.parse_args()
    if a.mode=='flakes': flakes(a.out)
    else:
        result=replay(a.device);write(a.out,result)
        for row in result: print(json.dumps(row,sort_keys=True))

if __name__=='__main__': main()
