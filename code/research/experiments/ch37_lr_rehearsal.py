"""Reuse capstone shapes and the Chapter 36 trainer with a scoped output root."""
from rt6_common import ROOT, chapter, cli, digest
import json
from unittest.mock import patch


def experiment(out, smoke, device):
    """Matched LR/seed rehearsal, not the complete capstone."""
    cap = chapter('capstone', 'scaling')
    from nvidia import run_experiment as runner
    from nvidia.experiment import make_run_dir
    d, layers, heads, kv, ff, _, _ = cap.SHAPES['small']
    if smoke:
        d, layers, heads, kv, ff = 32, 1, 4, 2, 80
    rows = []
    steps = 2 if smoke else 40
    for seed in ([0] if smoke else [0, 1, 2]):
        for lr in ([.0003, .003] if smoke else [.0003, .001, .003]):
            cfg = cap.ExperimentConfig(name=f's{seed}-lr{lr:g}', seed=seed, steps=steps, lr=lr,
                d_model=d, layers=layers, heads=heads, kv_heads=kv, d_ff=ff,
                batch=2 if smoke else 4, block=16 if smoke else 32,
                warmup=0 if smoke else 4, eval_every=steps, eval_batches=2,
                device=device, bf16=device == 'cuda')
            with patch.object(runner, 'make_run_dir',
                              lambda c: make_run_dir(c, root=out / 'arms')):
                run = runner.train(cfg)
            row = json.loads((run / 'metrics.jsonl').read_text().splitlines()[-1])
            rows.append(dict(seed=seed, lr=lr, val=row['val_loss'], train=row['train_loss'],
                             targets=steps*cfg.batch*cfg.block, seconds=row['seconds']))
    return dict(steps=steps, rows=rows, data_sha256=digest(ROOT/'paper/attention_is_all_you_need.txt'),
                shape=dict(d=d, layers=layers, heads=heads, kv=kv, ff=ff))


def summarize(r):
    return 'seed lr targets train_nats val_nats\n' + '\n'.join(
        f"{v['seed']} {v['lr']:.4f} {v['targets']} {v['train']:.6f} {v['val']:.6f}" for v in r['rows'])


def main(argv=None):
    return cli(37, experiment, summarize, argv, gpu=True)


if __name__ == '__main__':
    main()
