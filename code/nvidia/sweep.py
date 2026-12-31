"""Sequential, restartable LR grid; no shell interpolation and no cloud calls.

Runs and `sweep_summary.json` go under `experiment.run_root()`: EXPERIMENT_ROOT if
set (for example EXPERIMENT_ROOT=work/chapters/ch36), otherwise the chapter's
recorded run area. The children inherit the variable, so they write the same place.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys

from .experiment import ExperimentConfig, ROOT, run_root


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--lrs', type=float, nargs='+', default=[0.0003, 0.001, 0.003])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    args = ap.parse_args(argv)
    root = run_root()
    rows = []
    failed = False
    for seed in args.seeds:
        for lr in args.lrs:
            name = f'sweep-lr{lr:g}-s{seed}'
            run = root / name
            expected = ExperimentConfig(name=name, device=args.device, bf16=args.device == 'cuda',
                                        steps=args.steps, lr=lr, seed=seed)
            if run.exists():
                saved = ExperimentConfig.from_json(run / 'config.json')
                if asdict(saved) != asdict(expected):
                    raise ValueError(f'{name}: existing config differs; use a new sweep name')
            if (run / 'done.json').exists():
                print(f'skip complete {name}', flush=True)
            else:
                cmd = [sys.executable, '-m', 'nvidia.run_experiment', '--name', name,
                       '--steps', str(args.steps), '--lr', str(lr), '--seed', str(seed),
                       '--device', args.device, '--bf16', str(args.device == 'cuda').lower()]
                if run.exists():
                    ck = run / 'ckpt/last.pt'
                    if not ck.exists():
                        raise RuntimeError(f'{name}: incomplete with no checkpoint; preserve and inspect')
                    cmd += ['--resume', str(ck)]
                if args.device == 'cuda':
                    cmd = ['flock', str(ROOT / '.gpu.lock'), 'timeout', '600', *cmd]
                result = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT / 'code'),
                                             OMP_NUM_THREADS='4', PYTHONUNBUFFERED='1'))
                if result.returncode:
                    print(f'FAILED {name} exit={result.returncode}', flush=True)
                    failed = True
                    continue
            data = json.loads((run / 'done.json').read_text())
            metrics = [json.loads(s) for s in (run / 'metrics.jsonl').read_text().splitlines()]
            rows.append({'name':name, 'lr':lr, 'seed':seed, 'best_val':data['best_val'],
                         'seconds':metrics[-1]['seconds']})
    root.mkdir(parents=True, exist_ok=True)
    (root / 'sweep_summary.json').write_text(json.dumps(rows, indent=2) + '\n')
    print('lr       seed best_val seconds')
    for r in rows:
        print(f"{r['lr']:<8g} {r['seed']:4d} {r['best_val']:.4f} {r['seconds']:.2f}")

    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
