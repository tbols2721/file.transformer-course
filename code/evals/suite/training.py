"""Measured one-batch diagnostics using the production models and optimizer recipes."""
import argparse
import math
import time
import torch
import torch.nn.functional as F
from .support import gpt, translation, write
from lab_gpt.train_gpt import make_optimizer
from transformer import label_smoothed_loss, make_optimizer_and_scheduler


def measure(kind='gpt', seed=0, device='cpu', steps=80):
    model = (gpt if kind == 'gpt' else translation)(seed, device).train()
    x = torch.arange(3, 11, device=device).repeat(2, 1)  # (B=2,T=8)
    y = (x+1) % 16  # (B,T)
    if kind == 'gpt':
        opt = make_optimizer(model, .025, 0)
        sched = None
    else:
        opt, sched = make_optimizer_and_scheduler(model, 32, warmup=10, factor=.3)
    def loss():
        logits = model(x) if kind == 'gpt' else model(x, x)  # (B,T,V)
        return F.cross_entropy(logits.flatten(0,1), y.flatten()) if kind == 'gpt' else label_smoothed_loss(logits, y, eps=0)
    if device == 'cuda': torch.cuda.synchronize()
    started = time.perf_counter()
    losses, norms, clipped = [], [], []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        value = loss()  # scalar
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)  # scalar before clipping
        after = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]))
        losses.append(value.item()); norms.append(norm.item()); clipped.append(after.item())
        opt.step()
        if sched: sched.step()
    if device == 'cuda': torch.cuda.synchronize()
    seconds = time.perf_counter()-started
    with torch.no_grad(): final = loss().item()
    return dict(kind=kind, seed=seed, device=device, steps=steps, initial=losses[0],
        final=final, uniform=math.log(16), grad_min=min(norms), grad_max=max(norms),
        clipped_max=max(clipped), seconds=seconds, tokens_per_second=steps*x.numel()/seconds)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--device', default='cpu'); p.add_argument('--out', required=True)
    a = p.parse_args()
    rows = [measure(kind, seed, a.device) for kind in ('gpt','translation') for seed in range(3)]
    write(a.out, rows)
    for r in rows: print(f"{r['kind']} seed={r['seed']} device={r['device']} initial={r['initial']:.6f} final={r['final']:.6f} grad_max={r['grad_max']:.6f} clipped={r['clipped_max']:.6f} tok/s={r['tokens_per_second']:.1f} seconds={r['seconds']:.3f}")

if __name__ == '__main__': main()
