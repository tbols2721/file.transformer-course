"""Bounded Chapter 49 scaling experiment; CPU smoke and offline analysis supported."""
import argparse
import contextlib
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/lab_gpt'))
import numpy as np
import torch
import torch.nn.functional as F
from my_gpt import GPT, GPTConfig
from train_gpt import make_optimizer, lr_at

SIZES = {'s': (128, 4, 352), 'm': (256, 4, 704),
         'l': (384, 6, 1024), 'xl': (512, 8, 1376), 'smoke': (16, 1, 32)}
BOOK_URL = 'https://www.gutenberg.org/ebooks/11.txt.utf-8'

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')

def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    book = out / 'alice.txt'
    if not book.exists():
        with urllib.request.urlopen(BOOK_URL, timeout=45) as r:
            book.write_bytes(r.read())
    raw = book.read_text(encoding='utf-8')
    # Remove Gutenberg wrapper, preserving original download for audit.
    start = raw.index('*** START OF THE PROJECT GUTENBERG EBOOK')
    start = raw.index('\n', start) + 1
    end = raw.index('*** END OF THE PROJECT GUTENBERG EBOOK')
    sources = [ROOT / 'paper/attention_is_all_you_need.txt', book]
    texts = [sources[0].read_text(encoding='utf-8'), raw[start:end]]
    splits = {'train': [], 'val': [], 'test': []}
    counts = []
    for txt in texts:
        data = txt.encode('utf-8')
        a, b = int(.8 * len(data)), int(.9 * len(data))
        splits['train'].append(data[:a]); splits['val'].append(data[a:b]); splits['test'].append(data[b:])
        counts.append({'bytes': len(data), 'train': a, 'val': b-a, 'test': len(data)-b})
    # Separate source arrays so no training/evaluation window crosses a source boundary.
    for split, arrays in splits.items():
        np.savez(out / f'{split}.npz', **{f'source{i}': np.frombuffer(x, dtype=np.uint8) for i,x in enumerate(arrays)})
    manifest = {'book_url': BOOK_URL, 'retrieved_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'sources': [{'path': os.path.relpath(p.resolve(), ROOT), 'sha256': digest(p)} for p in sources],
                'split': 'per source contiguous 80/10/10 bytes; no cross-source windows',
                'tokenizer': 'UTF-8 bytes, vocabulary 256; no learned tokenizer', 'counts': counts,
                'split_sha256': {s: digest(out / f'{s}.npz') for s in splits}}
    write_json(out / 'manifest.json', manifest)
    print(json.dumps(manifest, indent=2))

def windows(arrays, batch, block, rng):
    # Weight sources by available start positions rather than oversampling the shorter one.
    weights = np.array([len(a)-block for a in arrays], dtype=float)
    if np.any(weights <= 0):
        raise ValueError('every source must exceed block length')
    source_ids = rng.choice(len(arrays), batch, p=weights / weights.sum())
    xx, yy = [], []
    for s in source_ids:
        a = arrays[s]; i = rng.integers(0, len(a)-block)
        xx.append(a[i:i+block]); yy.append(a[i+1:i+block+1])
    return torch.tensor(np.stack(xx).astype(np.int64)), torch.tensor(np.stack(yy).astype(np.int64)) # (B,T) each

def load_arrays(path):
    with np.load(path) as data:
        return [data[k].copy() for k in sorted(data.files)]

def train(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    started = time.monotonic()
    width, layers, ff = SIZES[args.size]
    cfg = GPTConfig(256, width, layers, 4, 2, ff, args.block)
    model = GPT(cfg).to(args.device)
    optimizer = make_optimizer(model, .001, .1)
    ctx = (lambda: torch.autocast('cuda', dtype=torch.bfloat16)) if args.device == 'cuda' else contextlib.nullcontext
    arrays = load_arrays(args.data / 'train.npz')
    val_arrays = load_arrays(args.data / 'val.npz')
    validation = [windows(val_arrays, args.batch, args.block, r) for r in [np.random.default_rng(2026+i) for i in range(args.eval_batches)]]
    config = {**vars(args), 'out': str(out), 'data': str(args.data), 'model': dataclasses.asdict(cfg),
              'params': model.num_params(), 'peak_lr': .001, 'min_lr': .0001, 'warmup_steps': 10,
              'weight_decay': .1, 'betas': [.9,.95], 'clip': 1., 'schedule': 'warmup then cosine per horizon',
              'train_sha256': digest(args.data/'train.npz'), 'val_sha256': digest(args.data/'val.npz'),
              'source_sha256': {'scaling49.py': digest(__file__), 'my_gpt.py': digest(ROOT/'code/lab_gpt/my_gpt.py'), 'train_gpt.py': digest(ROOT/'code/lab_gpt/train_gpt.py')},
              'environment': {'host': platform.node(), 'arch': platform.machine(), 'python': platform.python_version(), 'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
                              'device': torch.cuda.get_device_name(0) if args.device == 'cuda' else 'cpu'}}
    write_json(out/'config.json', config)
    @torch.no_grad()
    def evaluate():
        model.eval()
        losses = []
        for x,y in validation:
            x,y = x.to(args.device), y.to(args.device) # (B,T) each
            with ctx():
                logits = model(x) # (B,T,V)
                loss = F.cross_entropy(logits.float().flatten(0,1), y.flatten()) # scalar
            losses.append(loss.item())
        model.train()
        return losses
    initial = evaluate()
    losses = []
    with (out/'metrics.jsonl').open('w') as log:
        for step in range(args.steps):
            if time.monotonic()-started > args.seconds:
                raise TimeoutError('internal time budget exhausted; incomplete run retained')
            x,y = windows(arrays, args.batch, args.block, rng) # (B,T) each
            x,y = x.to(args.device), y.to(args.device) # (B,T) each
            lr = lr_at(step, .001, .0001, 10, args.steps)
            for group in optimizer.param_groups: group['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            with ctx():
                logits = model(x) # (B,T,V)
                loss = F.cross_entropy(logits.float().flatten(0,1), y.flatten()) # scalar
            if not torch.isfinite(loss): raise ValueError('nonfinite loss')
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            losses.append(loss.item())
            if step % 32 == 0 or step+1 == args.steps:
                log.write(json.dumps({'step':step+1,'train_loss':losses[-1],'lr':lr,'grad_norm':float(grad)})+'\n'); log.flush()
    final = evaluate()
    if args.device == 'cuda': torch.cuda.synchronize()
    seconds = time.monotonic()-started
    tokens = args.steps*args.batch*args.block
    result = {'size':args.size,'seed':args.seed,'params':model.num_params(),'steps':args.steps,'tokens':tokens,
              'compute_proxy':6*model.num_params()*tokens, 'initial_loss':float(np.mean(initial)),
              'val_loss':float(np.mean(final)), 'val_batch_losses':final,
              'seconds':seconds, 'training_last_loss':losses[-1], 'status':'complete'}
    # Final weights support independent scoring; this script does not promise exact resume.
    torch.save({'model':model.state_dict(),'config':dataclasses.asdict(cfg)}, out/'final.pt')
    write_json(out/'result.json', result)
    print(json.dumps(result), flush=True)

def frontier(rows):
    best = float('inf'); selected=[]
    for row in sorted(rows, key=lambda r:(r['compute_proxy'],r['val_loss'])):
        if row['val_loss'] < best:
            selected.append(row); best=row['val_loss']
    return selected

def analyze(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows = [json.loads(p.read_text()) for p in sorted(args.runs.glob('*/result.json'))]
    if not rows: raise ValueError('no completed runs')
    fr = frontier(rows)
    x=np.log([r['compute_proxy'] for r in fr]); y=np.log([r['val_loss'] for r in fr])
    slope, intercept = np.polyfit(x,y,1) if len(fr)>1 else (float('nan'),float('nan'))
    r2=1-float(np.sum((y-(intercept+slope*x))**2)/np.sum((y-y.mean())**2)) if len(fr)>1 else None
    summary={'runs':len(rows),'frontier_points':len(fr),'slope_log_loss_log_compute':float(slope),'r2_descriptive':r2,
             'total_measured_seconds':sum(r['seconds'] for r in rows),'frontier':fr,
             'warning':'selected observed envelope; no irreducible-loss offset, no seed CI, not a paper exponent estimate'}
    out = args.out if args.out is not None else args.runs
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/'summary.json',summary)
    fig,axes=plt.subplots(1,2,figsize=(12,4.7))
    for size in SIZES:
        subset=sorted([r for r in rows if r['size']==size],key=lambda r:r['tokens'])
        if not subset: continue
        axes[0].plot([r['compute_proxy'] for r in subset],[r['val_loss'] for r in subset],'o-',label=f"{size}: {subset[0]['params']/1e6:.2f}M")
        axes[1].plot([r['tokens'] for r in subset],[r['val_loss'] for r in subset],'o-',label=size)
    axes[0].plot(np.exp(x),np.exp(intercept+slope*x),'k--',label=f'observed envelope fit: {slope:.3f}')
    axes[0].scatter(np.exp(x),np.exp(y),s=95,facecolors='none',edgecolors='black',zorder=5)
    axes[0].set(xscale='log',yscale='log',xlabel='6 N D (approximate training FLOPs)',ylabel='Validation cross-entropy (nats / UTF-8 byte)')
    axes[1].set(xscale='log',xlabel='Training byte-token presentations D',ylabel='Validation cross-entropy (nats / byte)')
    for ax in axes: ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.suptitle('12 runs, one seed: observed trade-offs, not a compute-optimal law')
    fig.tight_layout(); args.figure.parent.mkdir(parents=True,exist_ok=True); fig.savefig(args.figure,dpi=160); plt.close(fig)
    lines=['size params steps tokens val_loss seconds']
    for r in rows: lines.append(f"{r['size']:>2} {r['params']:>9} {r['steps']:>3} {r['tokens']:>6} {r['val_loss']:.6f} {r['seconds']:.2f}")
    lines.append(f"frontier_points={len(fr)} slope={slope:.6f} R2={r2:.6f} seconds={summary['total_measured_seconds']:.2f}")
    report='\n'.join(lines)+'\n'; (out/'table.txt').write_text(report); print(report)

def arithmetic():
    for name in ['s','m','l','xl']:
        w,l,f=SIZES[name]; model=GPT(GPTConfig(256,w,l,4,2,f,128))
        print(name, 'params=',model.num_params())
    print('tokens:',*[s*8*128 for s in (32,128,512)])
    print('illustrative_20D_per_N:',20*30_000_000,'tokens; steps=',math.ceil(20*30_000_000/(8*128)))
    print('hypothetical_cloud:', 600_000_000/100_000/3600,'hours;',600_000_000/100_000/3600*2,'USD at assumed $2/h; NOT a quote')

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare'); p.add_argument('--out',type=Path,default=ROOT/'work/chapters/ch49/data')
    p=sub.add_parser('train'); p.add_argument('--data',type=Path,default=ROOT/'work/chapters/ch49/data'); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--size',choices=SIZES,default='s'); p.add_argument('--steps',type=int,default=32); p.add_argument('--batch',type=int,default=8)
    p.add_argument('--block',type=int,default=128); p.add_argument('--seed',type=int,default=0); p.add_argument('--eval-batches',type=int,default=16)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--seconds',type=float,default=120)
    p=sub.add_parser('analyze'); p.add_argument('--out',type=Path,default=None,help='directory for summary and table; use --figure for a separate figure path'); p.add_argument('--runs',type=Path,default=ROOT/'work/chapters/ch49/grid'); p.add_argument('--figure',type=Path,default=ROOT/'work/chapters/ch49/frontier.png',help='PNG to write; the tracked tutorial/figures/49_scaling_frontier.png changes only if you name it here')
    sub.add_parser('arithmetic')
    args=ap.parse_args(argv)
    if args.command=='prepare': prepare(args.out)
    elif args.command=='train':
        if min(args.steps,args.batch,args.block,args.eval_batches,args.seconds)<=0: ap.error('positive budgets required')
        train(args)
    elif args.command=='analyze': analyze(args)
    else: arithmetic()
if __name__=='__main__': main()
