"""Read JSONL, draw held-out losses, and optionally export TensorBoard scalars.

Reads `<run root>/sweep-lr*-s*`, where the run root is `experiment.run_root()`:
EXPERIMENT_ROOT if set, otherwise the chapter's recorded runs. Writes only what
you name: `--figure` (default: your lesson folder, work/chapters/ch36) and, with
`--tensorboard`, event files under `--tb-dir`. The author redraws the tracked
figure with `--figure tutorial/figures/36_lr_sweep.png`.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

try:
    from .experiment import ROOT, run_root
except ImportError:                      # run as a file: python code/nvidia/plot_experiments.py
    from experiment import ROOT, run_root

DEFAULT_FIGURE = 'work/chapters/ch36/36_lr_sweep.png'
DEFAULT_TB_DIR = 'work/chapters/ch36/tb'


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tensorboard', action='store_true')
    ap.add_argument('--figure', default=DEFAULT_FIGURE,
                    help='PNG to write; a relative path starts at the repository root')
    ap.add_argument('--tb-dir', default=DEFAULT_TB_DIR,
                    help='folder for TensorBoard event files (one sub-folder per run)')
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    root = run_root()
    runs = sorted(root.glob('sweep-lr*-s*'))
    if not runs:
        raise SystemExit(f'no sweep-lr*-s* runs under {root}')
    tb_dir = ROOT / args.tb_dir
    fig, ax = plt.subplots(figsize=(8, 4.5))
    count = 0
    for run in runs:
        cfg = json.loads((run / 'config.json').read_text())
        df = pd.read_json(run / 'metrics.jsonl', lines=True)
        ax.plot(df.step, df.val_loss, marker='o', label=f"LR {cfg['lr']:g}, seed {cfg['seed']}")
        count += len(df)
        if args.tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            with SummaryWriter(str(tb_dir / run.name)) as writer:
                for row in df.itertuples():
                    writer.add_scalar('loss/validation', row.val_loss, row.step)
                    writer.add_scalar('loss/train', row.train_loss, row.step)
                    writer.add_scalar('lr', row.lr, row.step)
    ax.set(xlabel='Optimizer step', ylabel='Held-out cross-entropy (nats/character)',
           title='Lab GPT on the paper: learning-rate sweep')
    ax.grid(alpha=0.25); ax.legend(); fig.tight_layout()
    path = ROOT / args.figure
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'plotted {count} observations -> {args.figure}')
    if args.tensorboard:
        print(f'TensorBoard scalars written under {args.tb_dir}/sweep-*')


if __name__ == '__main__':
    main()
