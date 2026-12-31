"""Chapter 48: preregister, run and score a bounded Chapter 36 CPU comparison."""
from __future__ import annotations
import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
DEFAULT = ROOT / 'runs/48/calibration'


def brier(probability, outcome):
    if not 0 <= probability <= 1 or outcome not in (0, 1):
        raise ValueError('need a probability and binary outcome')
    return (probability - outcome) ** 2


def register(out, probability=.8, predicted_delta=-.15, interval=(-.30, -.05)):
    if not all(math.isfinite(x) for x in (probability, predicted_delta, *interval)) or not 0 <= probability <= 1 or interval[0] > interval[1]:
        raise ValueError("need a finite probability in [0, 1], delta and ordered interval")
    out.mkdir(parents=True, exist_ok=True)
    record = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                  event='mean final loss at lr=.003 is below lr=.001', probability=probability,
                  predicted_delta=predicted_delta, interval=list(interval), seeds=[0, 1, 2],
                  steps=60, eval_every=20, eval_batches=4, warmup=6,
                  batch=4, block=32, d_model=32, layers=1, heads=4, kv_heads=2, d_ff=80,
                  lrs=[.001, .003], device='cpu', bf16=False,
                  endpoint='final val_loss, paired higher minus baseline',
                  prior_exposure='Read Chapter 36 published LR sweep before predicting; not a blinded discovery.',
                  stop='six runs only; no retuning after results')
    with (out / 'prediction.json').open('x') as f:
        json.dump(record, f, indent=2)
        f.write('\n')
    print('saved prediction.json before training')


RECORDED_SAMPLER_RECIPE = 'shifted-windows-v1'


def get_batch(data, block_size, batch_size, generator=None):
    """Random (B, T) windows and their shifted targets, with the window range Chapter 48's numbers
    were recorded with: starts 0..N-T-2. Chapter 19's `train_gpt.get_batch` later widened the range
    by one (sampler v2, starts 0..N-T-1, adding the last legal window). One extra start changes every
    seeded draw, so `run` hands this copy to the Chapter 36 runner for its training and validation
    windows. The runner itself stays on v2: Chapter 36 marks its own retained numbers as historical
    v1 evidence and records fresh v2 measurements. Checkpoints written here are labelled
    `shifted-windows-v1`, so the v2 runner refuses to resume them. One window out of tens of
    thousands is irrelevant to what the model learns."""
    import torch
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)  # (B,)
    x = torch.stack([data[i:i + block_size] for i in ix])                               # (B, T)
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])                       # (B, T)
    return x, y


def run(out):
    from nvidia.experiment import ExperimentConfig, make_run_dir
    from nvidia import run_experiment
    record = json.loads((out / 'prediction.json').read_text())
    fields = ['steps', 'eval_every', 'eval_batches', 'warmup', 'batch', 'block',
              'd_model', 'layers', 'heads', 'kv_heads', 'd_ff', 'device', 'bf16']
    # Redirect the imported runner's directory factory and give it the recorded window range
    # (see get_batch above); the optimizer loop is the runner's own.
    old_factory = run_experiment.make_run_dir
    old_sampler, old_recipe = run_experiment.get_batch, run_experiment.SAMPLER_RECIPE
    run_experiment.make_run_dir = lambda cfg: make_run_dir(cfg, root=out)
    run_experiment.get_batch, run_experiment.SAMPLER_RECIPE = get_batch, RECORDED_SAMPLER_RECIPE
    try:
        for seed in record['seeds']:
            for lr in record['lrs']:
                cfg = ExperimentConfig(name=f'lr{lr}-s{seed}', seed=seed, lr=lr,
                                       **{k: record[k] for k in fields})
                with (out / f'{cfg.name}.stdout.txt').open('x') as f, contextlib.redirect_stdout(f):
                    run_experiment.train(cfg)
                print(f'completed {cfg.name}', flush=True)
    finally:
        run_experiment.make_run_dir = old_factory
        run_experiment.get_batch, run_experiment.SAMPLER_RECIPE = old_sampler, old_recipe
    manifest = {'prediction_sha256': hashlib.sha256((out / 'prediction.json').read_bytes()).hexdigest(),
                'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'trainer_sha256': hashlib.sha256((ROOT / 'code/nvidia/run_experiment.py').read_bytes()).hexdigest()}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def summarize(out, summary=None):
    """Print the summary and save it. An existing summary.txt is never rewritten:
    a different result stops with an error unless ``summary`` names another file."""
    p = json.loads((out / 'prediction.json').read_text())
    deltas, arms = [], [[], []]
    lines = ['seed baseline_0.001 higher_0.003 delta_nats']
    for seed in p['seeds']:
        vals = []
        for lr in p['lrs']:
            run_dir = out / f'lr{lr}-s{seed}'
            done = json.loads((run_dir / 'done.json').read_text())
            rows = [json.loads(s) for s in (run_dir / 'metrics.jsonl').read_text().splitlines()]
            assert done['step'] == rows[-1]['step'] == p['steps'], 'incomplete endpoint'
            vals.append(rows[-1]['val_loss'])
        delta = vals[1] - vals[0]
        for a, v in zip(arms, vals): a.append(v)
        deltas.append(delta)
        lines.append(f'{seed} {vals[0]:.6f} {vals[1]:.6f} {delta:+.6f}')
    mean = statistics.mean(deltas)
    outcome = int(mean < 0)
    score = brier(p['probability'], outcome)
    hit = p['interval'][0] <= mean <= p['interval'][1]
    lines.extend([f'mean_losses={statistics.mean(arms[0]):.6f},{statistics.mean(arms[1]):.6f}',
                  f'mean_delta={mean:+.6f} paired_sample_sd={statistics.stdev(deltas):.6f}',
                  f'predicted_delta={p["predicted_delta"]:+.6f} absolute_error={abs(mean-p["predicted_delta"]):.6f}',
                  f'event={outcome} probability={p["probability"]:.2f} brier={score:.6f} interval_hit={hit}',
                  'scope=CPU, tiny GPT, fixed validation windows; no test-set or GPU claim'])
    text = '\n'.join(lines) + '\n'
    print(text, end='')
    target = Path(summary) if summary is not None else out / 'summary.txt'
    if summary is None and target.exists():
        if target.read_text() != text:
            raise SystemExit(f'{target} exists and differs; it is kept. Pass --summary PATH to save this result elsewhere.')
        return mean
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    return mean


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['register', 'run', 'summarize'])
    ap.add_argument('--out', type=Path, default=DEFAULT)
    ap.add_argument('--probability', type=float, default=.8, help='your direction forecast (register)')
    ap.add_argument('--predicted-delta', type=float, default=-.15, help='your paired loss forecast (register)')
    ap.add_argument('--interval', type=float, nargs=2, default=[-.30, -.05], metavar=('LOW', 'HIGH'))
    ap.add_argument('--summary', type=Path, default=None,
                    help='where summarize saves its text (default: summary.txt in --out, never overwritten)')
    args = ap.parse_args(argv)
    if args.action == 'register':
        register(args.out, args.probability, args.predicted_delta, args.interval)
    elif args.action == 'summarize':
        summarize(args.out, args.summary)
    else:
        run(args.out)


if __name__ == '__main__': main()
