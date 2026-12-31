"""Bounded CPU training diagnostics for Chapter 60; thresholds are local policies."""
import argparse
import json
import math
import time
import torch
import torch.nn.functional as F
try:
    from .tests_examples.support import tiny
except ImportError:
    from tests_examples.support import tiny


def train(seed=0, steps=60):
    model = tiny(seed).train()
    x = torch.arange(8).repeat(2,1)  # (B=2,T=8)
    y = (x+1) % 16  # (B,T)
    opt = torch.optim.AdamW(model.parameters(), lr=.025, weight_decay=0)
    losses, norms = [], []
    start = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = model(x)  # (B,T,V)
        loss = F.cross_entropy(logits.flatten(0,1), y.flatten())  # scalar
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)  # scalar, before clipping
        losses.append(loss.item())
        norms.append(norm.item())
        opt.step()
    seconds = time.perf_counter()-start
    with torch.no_grad():
        final = F.cross_entropy(model(x).flatten(0,1), y.flatten()).item()
    result = dict(seed=seed, steps=steps, initial_loss=losses[0], uniform_loss=math.log(16),
                  final_loss=final, grad_min=min(norms), grad_max=max(norms),
                  seconds=seconds, tokens_per_second=steps*x.numel()/seconds)
    assert abs(result['initial_loss']-math.log(16)) < .3, result
    assert result['final_loss'] < .05, result
    assert 0 < result['grad_min'] <= result['grad_max'] < 10, result
    assert result['tokens_per_second'] > 10, result  # hang-scale floor, not a performance benchmark
    return result


def bounded_probe(attempt):
    """Only swallow the allocator's OOM class, not arbitrary RuntimeError."""
    try:
        attempt()
    except torch.OutOfMemoryError:
        return 'oom'
    return 'fits'


def main():
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    # Your run goes to work/chapters/ch60/; --output runs/60/training.json reproduces the
    # reference location (the author's receipt). The reference bundle is never a target.
    parser.add_argument('--output', type=Path, default=root/'work/chapters/ch60/training.json')
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(root/'runs'):
        parser.error('--output must not be under runs/ (author evidence)')
    rows = [train(seed) for seed in range(3)]
    output = json.dumps(rows, indent=2)
    print(output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output+'\n')

if __name__ == '__main__': main()
