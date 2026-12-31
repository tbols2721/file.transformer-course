"""Frozen Chapter 63 lab-GPT factorial. CPU only, each cell bounded internally."""
import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'code/lab_gpt'))
from my_gpt import GPT, GPTConfig
from claims63 import factorial, sign_test, paired_bootstrap, adjust, beta_win


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(q):
    q = Path(q).resolve()
    return str(q.relative_to(ROOT)) if q.is_relative_to(ROOT) else str(q)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT/'work/chapters/ch63/factorial',
                   help='new directory for your run (default: work/chapters/ch63/factorial). '
                        'The author reference is runs/63/factorial; --out runs/63/<new name> writes beside it.')
    p.add_argument('--prereg', type=Path, default=ROOT/'work/chapters/ch63/prereg_factorial.md',
                   help='your preregistration, hashed into config.json if it exists '
                        '(the author run hashed runs/research/reference/ch63/prereg_factorial.md)')
    a = p.parse_args()
    a.out = a.out.resolve(); a.prereg = a.prereg.resolve()
    if a.out.is_relative_to(ROOT/'runs'):
        p.error('--out must not be under runs/ (author evidence)')
    if a.out.exists():
        p.error(f'{a.out} already exists; choose a new --out so earlier evidence is never overwritten')
    a.out.mkdir(parents=True)
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    source = ROOT/'paper/attention_is_all_you_need.txt'
    text = source.read_text(); chars = sorted(set(text)); ids = {c:i for i,c in enumerate(chars)}
    data = np.array([ids[c] for c in text], dtype=np.int64)
    cut = int(.8*len(data)); train, val = data[:cut], data[cut:]
    def windows(arr, rng, n):
        starts = rng.integers(0, len(arr)-32, n)
        block = np.stack([arr[i:i+33] for i in starts])
        return torch.from_numpy(block[:, :-1].copy()), torch.from_numpy(block[:, 1:].copy()) # (B,T)
    vx, vy = windows(val, np.random.default_rng(12345), 32) # (32,32) each
    registered = [a.prereg] if a.prereg.is_file() else []
    if not registered:
        print(f'WARNING: no preregistration at {a.prereg}; this run is recorded as unregistered '
              '(write your prediction and protocol first, or pass --prereg PATH)', file=sys.stderr, flush=True)
    cfg = GPTConfig(len(chars), d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=32)
    meta = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, host=platform.node(),
                arch=platform.machine(), device='cpu', threads=4, steps=32, batch=8, block=32,
                train_characters=len(train), val_characters=len(val), vocabulary=len(chars),
                sha256={rel(q):sha(q) for q in [source, Path(__file__), ROOT/'code/lab_gpt/my_gpt.py']+registered},
                preregistration=rel(a.prereg) if registered else None)
    (a.out/'config.json').write_text(json.dumps(meta, indent=2)+'\n')
    rows=[]; losses=np.zeros((8,2,2)); started=time.monotonic()
    for seed in range(8):
        for w in range(2):
            for s in range(2):
                begin=time.monotonic(); torch.manual_seed(seed); rng=np.random.default_rng(seed)
                model=GPT(cfg).cpu(); opt=torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
                for step in range(32):
                    if time.monotonic()-begin > 150: raise TimeoutError('cell exceeded 150 seconds')
                    lr=.003*(min((step+1)/8,1) if w else 1)
                    for group in opt.param_groups: group['lr']=lr
                    x,y=windows(train,rng,8) # (B,T)
                    logits=model(x) # (B,T,V)
                    objective=F.cross_entropy(logits.flatten(0,1),y.flatten(),label_smoothing=.1*s) # scalar
                    if not torch.isfinite(objective): raise ValueError('nonfinite objective')
                    opt.zero_grad(set_to_none=True); objective.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
                model.eval()
                with torch.no_grad():
                    logits=model(vx) # (B,T,V)
                    per=F.cross_entropy(logits.flatten(0,1),vy.flatten(),reduction='none').reshape(32,32) # (B,T)
                    smoothed=F.cross_entropy(logits.flatten(0,1),vy.flatten(),label_smoothing=.1*s) # scalar
                    correct=(logits.argmax(-1)==vy) # (B,T)
                loss=float(per.mean()); losses[seed,w,s]=loss
                row=dict(seed=seed,warmup=w,smoothing=s,nll=loss,own_objective=float(smoothed),
                         accuracy=float(correct.float().mean()),window_nll=per.mean(1).tolist(),
                         correct=correct.int().flatten().tolist(),params=model.num_params(),tokens=32*8*32,
                         seconds=time.monotonic()-begin)
                rows.append(row)
                with (a.out/'cells.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
                print(f'seed={seed} W={w} S={s} NLL={loss:.6f} seconds={row["seconds"]:.3f}',flush=True)
    contrasts=factorial(losses); stats={}
    for name,d in contrasts.items():
        stats[name]=dict(values=d.tolist(),test=sign_test(d),ci=paired_bootstrap(np.zeros(8),d),bayes=beta_win(d))
    result=dict(cells_mean=losses.mean(0).tolist(),contrasts=stats,adjusted=adjust([v['test']['p'] for v in stats.values()]),
                total_seconds=time.monotonic()-started,params=rows[0]['params'],tokens_per_cell=rows[0]['tokens'])
    (a.out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__': main()
