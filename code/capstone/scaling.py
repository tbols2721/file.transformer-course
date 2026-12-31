"""Reader-operated scaling grid using Chapter 36's unmodified run contract."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from nvidia.experiment import ExperimentConfig

SHAPES = {'small': (128, 6, 4, 2, 352, 128, 32),
          'medium': (384, 6, 6, 2, 1024, 512, 8),
          'large': (768, 12, 12, 4, 2048, 1024, 4)}

DEFAULT_PLOT_OUT = 'work/chapters/ch37'


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['grid', 'train', 'plot'])
    ap.add_argument('--size', choices=SHAPES, default='small')
    ap.add_argument('--data', default=str(ROOT / 'paper/attention_is_all_you_need.txt'))
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--steps', type=int, default=300)
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    ap.add_argument('--tag', default='v1')
    ap.add_argument('--sdpa', action='store_true')
    ap.add_argument('--compile', action='store_true')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--root', default=None,
                    help='folder holding the capA-* run folders (default: runs/36, the Chapter 36 contract, '
                         'or EXPERIMENT_ROOT when set)')
    ap.add_argument('--out', default=DEFAULT_PLOT_OUT,
                    help='folder where plot writes A_loss.png and A_throughput.csv (default: %(default)s; '
                         'the tracked runs/capstone copies change only if you name that folder)')
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    from nvidia.experiment import run_root
    root = ROOT / args.root if args.root else run_root()
    if args.action == 'plot':
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        out = ROOT / args.out
        out.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots()
        rows = ['run,tokens_per_step,steps,seconds,tok_s,MFU_percent']
        for run in sorted(root.glob('capA-*')):
            cfg = ExperimentConfig.from_json(run / 'config.json')
            records = [json.loads(x) for x in (run / 'metrics.jsonl').read_text().splitlines()]
            if not records:
                continue
            ax.plot([r['step'] for r in records], [r['val_loss'] for r in records], label=run.name, marker='.')
            ck = __import__('torch').load(run / 'ckpt/last.pt', map_location='cpu', weights_only=False)
            # GPT ties head.weight to embed.weight; state_dict contains both names.
            n = sum(v.numel() for k, v in ck['model'].items() if k != 'head.weight')
            fpt = 6*n + 12*cfg.layers*cfg.block*cfg.d_model
            r = records[-1]
            tps = r['tokens_per_second']
            rows.append(f"{run.name},{cfg.batch*cfg.block*cfg.accum},{r['step']},{r['seconds']:.3f},{tps:.1f},{100*fpt*tps/98e12:.4f}")
        ax.set(xlabel='optimizer steps', ylabel='validation loss (nats/character)')
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(out / 'A_loss.png')
        (out / 'A_throughput.csv').write_text('\n'.join(rows)+'\n')
        print('\n'.join(rows))
        return
    if args.action == 'grid':
        for lr in [0.0003, 0.001, 0.003]:
            cmd = [sys.executable, str(Path(__file__).resolve()), 'train', '--size', 'small',
                   '--lr', str(lr), '--steps', str(args.steps), '--device', args.device,
                   '--tag', args.tag, '--data', args.data]
            if args.root:
                cmd += ['--root', args.root]
            if args.resume:
                cmd.append('--resume')
            subprocess.run(cmd, check=True)
        return
    d, layers, heads, kv, ff, block, batch = SHAPES[args.size]
    name = f'capA-{args.size}-lr{args.lr:g}-{args.tag}'
    cfg = ExperimentConfig(name=name, d_model=d, layers=layers, heads=heads,
        kv_heads=kv, d_ff=ff, block=block, batch=batch, steps=args.steps,
        warmup=min(30, args.steps//10), device=args.device, bf16=args.device=='cuda',
        compile=args.compile, lr=args.lr, data=str(Path(args.data).resolve()))
    run = root / name
    if args.resume:
        cfg.resume = str(run / 'ckpt/last.pt')
    # A variant tag must identify SDPA, since the inherited config has no SDPA field.
    if args.sdpa and 'sdpa' not in args.tag:
        ap.error('use a tag containing sdpa to record the attention implementation')
    from nvidia import run_experiment as runner
    if args.sdpa:
        sys.path.insert(0, str(ROOT / 'code/nvidia'))
        from ch32_common import use_sdpa
        OriginalGPT = runner.GPT
        def factory(*a, **kw):
            return use_sdpa(OriginalGPT(*a, **kw))
        runner.GPT = factory
    if args.root:
        # Redirect only the imported runner's directory factory; the trainer is unchanged.
        from nvidia.experiment import make_run_dir
        runner.make_run_dir = lambda c: make_run_dir(c, root=root)
    runner.train(cfg)

if __name__ == '__main__':
    main()
