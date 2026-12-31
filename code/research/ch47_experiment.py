"""Bounded CPU learning-rate study using the Chapter 19 lab GPT.

Every trial is a fresh process; existing output directories are never overwritten.
This adapts Chapter 36's grid, not its fixed runs/36 destination or 99K defaults.
"""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/lab_gpt'))


def stamp():
    return datetime.now(timezone.utc).isoformat()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state():
    """Commit and working-tree status of this checkout, for env.json.

    A copy without .git (a `git archive`, the Spark mirror) has no commit to name. The run still
    counts: the record says 'unknown' and why, and code_sha256 in config.json identifies the code.
    """
    def ask(*command):
        try:
            return subprocess.check_output(['git', *command], cwd=ROOT, text=True, stderr=subprocess.PIPE), None
        except FileNotFoundError:
            return None, 'git is not installed'
        except subprocess.CalledProcessError as error:
            return None, f"`git {' '.join(command)}` exit {error.returncode}: {error.stderr.strip()}"
    head, why = ask('rev-parse', 'HEAD')
    if head is None:
        print(f'[ch47] commit unknown ({why}); env.json records git_head "unknown"', file=sys.stderr)
        return dict(git_head='unknown', git_status=f'unknown: {why}')
    status, why = ask('status', '--short')
    return dict(git_head=head.strip(), git_status=status if status is not None else f'unknown: {why}')


def paired_summary(a, b):
    """Positive differences mean candidate b has lower loss than control a."""
    if len(a) != len(b) or len(a) < 2:
        raise ValueError('need at least two paired observations')
    d = [x-y for x, y in zip(a, b)]
    return {'differences': d, 'mean': statistics.mean(d), 'sample_sd': statistics.stdev(d)}


def train(args):
    import torch
    import torch.nn.functional as F
    from my_gpt import GPT, GPTConfig
    from train_gpt import CharTokenizer, load_text, lr_at, make_optimizer, split_data  # get_batch: this file's copy, below
    resource.setrlimit(resource.RLIMIT_CPU, (160, 165))
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    source = ROOT / 'paper/attention_is_all_you_need.txt'
    text = load_text(source)
    tok = CharTokenizer(sorted(set(text)))
    tr, va = split_data(tok.encode(text))  # (N_train,), (N_val,)
    cfg = GPTConfig(tok.vocab_size, n_layers=6, max_seq_len=64)
    model = GPT(cfg).cpu()
    opt = make_optimizer(model, args.lr, 0.1)
    g = torch.Generator().manual_seed(args.seed)
    # Fixed, non-overlapping windows: every scored target appears once.
    starts = list(range(0, len(va)-64, 64))
    vx = torch.stack([va[i:i+64] for i in starts])  # (W, T)
    vy = torch.stack([va[i+1:i+65] for i in starts])  # (W, T)
    config = dict(model=asdict(cfg), peak_lr=args.lr, seed=args.seed, steps=args.steps,
                  batch=16, block=64, warmup=12, min_lr=args.lr/10, weight_decay=0.1,
                  betas=[0.9,0.95], clip=1.0, dtype='float32', device='cpu',
                  data_sha256=sha(source), normalized_chars=len(text), train_chars=len(tr),
                  val_chars=len(va), val_targets=vy.numel(), eval_starts=starts,
                  vocabulary=tok.chars, params=model.num_params(), started=stamp(),
                  code_sha256={str(p.relative_to(ROOT)):sha(p) for p in
                      [Path(__file__), ROOT/'code/lab_gpt/my_gpt.py', ROOT/'code/lab_gpt/train_gpt.py']})
    dump(out/'config.json', config)
    dump(out/'env.json', dict(python=sys.version, torch=torch.__version__, platform=platform.platform(),
         machine=platform.machine(), threads=torch.get_num_threads(), **git_state()))
    @torch.no_grad()
    def evaluate():
        model.eval()
        losses=[]
        for x,y in zip(vx.split(16),vy.split(16)):  # each (<=B,T)
            z=model(x)  # (<=B,T,V)
            losses.append(F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none').reshape(y.shape))  # (<=B,T)
        model.train()
        return torch.cat(losses)  # (W,T)
    initial=float(evaluate().mean())
    counts=torch.bincount(tr,minlength=tok.vocab_size).float()+1  # (V,)
    probs=counts/counts.sum()  # (V,)
    unigram=float(-probs[vy].log().mean())
    t0=time.perf_counter()
    with (out/'metrics.jsonl').open('x') as log:
        for step in range(args.steps):
            lr=lr_at(step,args.lr,args.lr/10,12,args.steps)
            for group in opt.param_groups:
                group['lr']=lr
            x,y=get_batch(tr,64,16,generator=g)  # (B,T), (B,T)
            opt.zero_grad(set_to_none=True)
            z=model(x)  # (B,T,V)
            loss=F.cross_entropy(z.flatten(0,1),y.flatten())  # scalar
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite loss; preserve failed trial')
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            if not torch.isfinite(norm):
                raise RuntimeError('nonfinite gradient; preserve failed trial')
            opt.step()
            row=dict(step=step+1,lr=lr,train_loss=float(loss.detach()),grad_norm=float(norm))
            if (step+1)%30==0 or step+1==args.steps:
                row['val_loss']=float(evaluate().mean())
            log.write(json.dumps(row)+'\n'); log.flush()
    per_token=evaluate()  # (W,T)
    raw=[]
    for i in range(min(3,len(vx))):
        with torch.no_grad():
            pred=model(vx[i:i+1]).argmax(-1)[0]  # (T,)
        raw.append(dict(context=tok.decode(vx[i].tolist()),target=tok.decode(vy[i].tolist()),
                        teacher_forced_argmax=tok.decode(pred.tolist()),loss=float(per_token[i].mean())))
    dump(out/'raw.json',raw)
    dump(out/'window_losses.json',per_token.mean(-1).tolist())
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),batch_rng=g.get_state(),
                    torch_rng=torch.get_rng_state(),config=config,step=args.steps),out/'last.pt')
    result=dict(lr=args.lr,seed=args.seed,steps=args.steps,params=model.num_params(),
                final_val=float(per_token.mean()),initial_val=initial,unigram_val=unigram,
                tokens=args.steps*16*64,seconds=time.perf_counter()-t0,
                cpu_seconds=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime,
                finished=stamp())
    dump(out/'done.json',result)
    print(json.dumps(result),flush=True)


def get_batch(data, block_size, batch_size, generator=None):
    """Random (B, T) windows and their shifted targets, with the window range this script's numbers
    were recorded with: starts 0..N-T-2. Chapter 19's `train_gpt.get_batch` later widened the range
    by one (sampler v2, starts 0..N-T-1, adding the last legal window). One extra start changes every
    seeded draw, so Chapters 47, 52, 60 and 64 (and ch47_followup.py, which runs `train`) keep this
    copy. Under v2 the registered prediction that fails in Chapter 47 passes and Chapter 52's pilot
    decision flips; the recorded evidence in runs/47 was made with this range. One window out of
    tens of thousands is irrelevant to what the model learns. It sits below `train` so that the
    line numbers Chapter 60's mutation exercise names stay where they are."""
    import torch
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)  # (B,)
    x = torch.stack([data[i:i + block_size] for i in ix])                               # (B, T)
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])                       # (B, T)
    return x, y


def sweep(args):
    args.out.mkdir(parents=True,exist_ok=False)
    records=[]
    for seed in [0,1]:
        for lr in [0.0003,0.001,0.003]:
            name=f'lr{lr:g}-s{seed}'
            with (args.out/'events.jsonl').open('a') as log:
                log.write(json.dumps(dict(time=stamp(),event='start',name=name,prediction='0.003 beats 0.001 by >=0.05 nats in both seeds'))+'\n')
            cmd=[sys.executable,str(Path(__file__).resolve()),'train','--out',str(args.out/name),
                 '--lr',str(lr),'--seed',str(seed),'--steps',str(args.steps)]
            result=subprocess.run(cmd,timeout=180,capture_output=True,text=True,env=dict(os.environ,OMP_NUM_THREADS='4'))
            (args.out/f'{name}.stdout.txt').write_text(result.stdout+result.stderr)
            if result.returncode:
                raise RuntimeError(f'{name} failed; see preserved stdout')
            row=json.loads((args.out/name/'done.json').read_text()); records.append(row)
            print(result.stdout.strip(),flush=True)
            with (args.out/'events.jsonl').open('a') as log:
                log.write(json.dumps(dict(time=stamp(),event='finish',name=name,result=row,
                    decision='keep fixed design; inspect all six before interpreting'))+'\n')
    dump(args.out/'summary.json',records)


def analyze(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=json.loads((args.out/'summary.json').read_text())
    groups={lr:sorted([r for r in rows if r['lr']==lr],key=lambda r:r['seed']) for lr in [0.0003,0.001,0.003]}
    lines=['lr       seed final_val initial_val unigram_val seconds cpu_seconds']
    for r in rows:
        lines.append(f"{r['lr']:<8g} {r['seed']:4d} {r['final_val']:.6f} {r['initial_val']:.6f} {r['unigram_val']:.6f} {r['seconds']:.2f} {r['cpu_seconds']:.2f}")
    for lr,rr in groups.items():
        vals=[r['final_val'] for r in rr]
        lines.append(f'lr={lr:g} mean={statistics.mean(vals):.6f} sample_sd={statistics.stdev(vals):.6f}')
    effect=paired_summary([r['final_val'] for r in groups[0.001]], [r['final_val'] for r in groups[0.003]])
    dump(args.out/'effect.json',effect)
    lines.append(f"paired improvement 0.003 vs 0.001: mean={effect['mean']:.6f} sd={effect['sample_sd']:.6f} differences="+','.join(f'{x:.6f}' for x in effect['differences']))
    lines.append(f"total trial CPU seconds={sum(r['cpu_seconds'] for r in rows):.2f}")
    lines.append(f"tokens/run={rows[0]['tokens']} approximate training FLOPs/run={(6*rows[0]['params']+12*6*64*128)*rows[0]['tokens']}")
    report='\n'.join(lines)+'\n'
    (args.out/'analysis.txt').write_text(report);print(report,end='')
    fig,ax=plt.subplots(figsize=(7,4))
    for seed in [0,1]:
        ax.plot(list(groups),[next(r['final_val'] for r in groups[lr] if r['seed']==seed) for lr in groups],'.--',alpha=.55,label=f'seed {seed}')
    ax.errorbar(list(groups),[statistics.mean(r['final_val'] for r in rr) for rr in groups.values()],
                yerr=[statistics.stdev(r['final_val'] for r in rr) for rr in groups.values()],
                fmt='ko',capsize=5,label='mean ± sample SD (2 seeds)')
    ax.set(xscale='log',xlabel='Peak learning rate',ylabel='Final validation NLL (nats/character)',title='Fixed 120-update CPU screen; lower is better')
    ax.legend();fig.tight_layout()
    args.figure.parent.mkdir(parents=True,exist_ok=True);fig.savefig(args.figure,dpi=160);plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['train','sweep','analyze'])
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=120)
    p.add_argument('--lr',type=float,default=0.001)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--figure',type=Path,default=None,help='PNG that analyze writes (default: lr_screen.png inside --out; the tracked tutorial/figures/47_lr_screen.png changes only if you name it here)')
    args=p.parse_args(argv)
    if args.figure is None: args.figure=args.out/'lr_screen.png'
    if args.steps<1 or args.lr<=0 or not math.isfinite(args.lr):
        p.error('steps and finite lr must be positive')
    {'train':train,'sweep':sweep,'analyze':analyze}[args.action](args)

if __name__=='__main__':
    main()
