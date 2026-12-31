"""Explicit maintenance command. Tests NEVER regenerate their own oracle."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import torch
from .support import ROOT, sha, write
from lab_gpt.my_gpt import GPT, GPTConfig, generate
from wmt14.prepare_data import load_spm, encode_split


def command(args, log, seconds=115):
    started = time.perf_counter()
    with Path(log).open('w') as stream:
        subprocess.run([sys.executable, *map(str,args)], cwd=ROOT, stdout=stream,
                       stderr=subprocess.STDOUT, check=True, timeout=seconds,
                       env={**os.environ, 'OMP_NUM_THREADS':'4'})
    return time.perf_counter()-started


def tiny_translation_data(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    original = ROOT/'code/wmt14/data/wmt14'
    shutil.copyfile(original/'spm.model', out/'spm.model')
    sp = load_spm(out/'spm.model')
    for split, n in [('train',32), ('valid',4), ('test',16)]:
        lines = {}
        for lang in ('en','de'):
            with (original/f'{split}.{lang}').open() as f:
                lines[lang] = [next(f).rstrip('\n') for _ in range(n)]
            (out/f'{split}.{lang}').write_text('\n'.join(lines[lang])+'\n')
        obj, _ = encode_split(sp, lines['en'], lines['de'])
        torch.save(obj, out/f'{split}.pt')
    return out


def snapshot(path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    model = GPT(GPTConfig(**ck['config'])).eval()
    model.load_state_dict(ck['model'])
    ids = torch.tensor([[0, 1, 2, 3]])  # (B=1,T=4)
    with torch.no_grad():
        logits = model(ids)  # (B,T,V)
        tokens = generate(model, ids, 12, temperature=0)  # (B,T+12)
    margins = logits.topk(2, dim=-1).values.diff(dim=-1).abs().min().item()
    return dict(logits=logits.tolist(), tokens=tokens.tolist(), probe_min_margin=margins)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--device', choices=['cpu','cuda'],default='cpu')
    p.add_argument('--out', default='work/chapters/ch62/build')  # archived: work/chapters/ch62/build
    a=p.parse_args()
    out=(ROOT/a.out).resolve()
    if out.is_relative_to((ROOT/'runs').resolve()):
        p.error('--out must not be under runs/ (author evidence)')
    out.mkdir(parents=True,exist_ok=True)
    dest=ROOT/'code/evals/suite/goldens'; dest.mkdir(exist_ok=True)
    corpus=out/'periodic.txt'; corpus.write_text(('abcdefghijklmnop '*100)+'\n')
    records=[]
    for seed in range(3):
        target=out/f'gpt-{seed}'
        argv=['code/lab_gpt/train_gpt.py','--data',corpus,'--device',a.device,'--no-bf16',
            '--seed',seed,'--steps',60,'--block',16,'--batch',4,'--d-model',32,
            '--layers',2,'--heads',4,'--kv-heads',2,'--d-ff',64,'--warmup',5,
            '--lr',.015,'--min-lr',.002,'--eval-every',60,'--eval-batches',2,'--out',target]
        seconds=command(argv,out/f'gpt-{seed}.log')
        ck=torch.load(target/'last.pt',map_location='cpu',weights_only=True)
        # Small inference artefact excludes Adam slots but retains exact trained tensors.
        path=dest/f'gpt-{seed}.pt'
        torch.save({k:ck[k] for k in ['config','model','step','chars','best_val','training_state']},path)
        records.append(dict(seed=seed,steps=ck['step'],validation_loss=ck['best_val'],
            seconds=seconds,training_device=a.device,checkpoint=path.name,sha256=sha(path),
            **snapshot(path)))
    td=tiny_translation_data(out/'translation-data')
    argv=['code/wmt14/train_translation.py','--data',td,'--out',out/'translation',
          '--device',a.device,'--no_bf16','--steps',30,'--warmup',10,'--factor',.2,
          '--d_model',16,'--n_layers',1,'--n_heads',2,'--d_ff',32,'--dropout',0,
          '--max_tokens',256,'--eval_every',30,'--ckpt_every',30,'--bleu_sentences',4,'--keep',1]
    seconds=command(argv,out/'translation.log')
    shutil.copyfile(out/'translation/averaged.pt',dest/'translation.pt')
    translation=dict(seconds=seconds, training_device=a.device, steps=30,
        checkpoint='translation.pt',sha256=sha(dest/'translation.pt'),
        status='WMT14-prefix smoke training; not a translation-quality baseline')
    write(dest/'manifest.json',dict(gpt=records,translation=translation,
        host=os.uname().nodename,torch=torch.__version__,logit_atol=2e-6,logit_rtol=1e-5,
        tolerance_status='exact replay on the generating host only; measured per-machine differences in replay_measurements.json'))
    for r in records: print(f"gpt seed={r['seed']} steps={r['steps']} val={r['validation_loss']:.6f} seconds={r['seconds']:.3f} tokens={r['tokens'][0]}")
    print(f"translation steps=30 seconds={seconds:.3f}")

if __name__=='__main__': main()
