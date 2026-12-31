"""Reproduce Chapter 36 tables/figure on CPU from archived JSON + terminal logs.

JSON records contain step/loss/lr/gnorm, not time. Validate their final step
and loss against session.log, then use that line's cumulative rate.

The figure goes to the reader's chapter folder. Only the author rewrites the
tracked copy, by naming it: --figure tutorial/figures/36_ddp_scaling.png
"""
import argparse
import json
from pathlib import Path
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
P = 9_482_112
DEFAULT_FIGURE = 'work/chapters/ch36/36_ddp_scaling.png'


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--figure', default=DEFAULT_FIGURE,
                        help='PNG to write (default: %(default)s; relative paths start at the repository root)')
    return parser.parse_args(argv)

def read_runs():
    runs = []
    for directory, prefix, batch, block, steps in [('multigpu', '', 8, 128, 100), ('multigpu2', 'big-', 32, 512, 60)]:
        base = ROOT / 'runs' / directory
        log = (base / 'session.log').read_text()
        rows = []
        for world in (1, 2, 4):
            records = json.loads((base / f'{prefix}ddp-{world}.json').read_text())
            section = log.split(f'=== DDP weak scaling world={world} ===')[1].split('===')[0]
            matches = re.findall(r'step\s+(\d+) loss ([\d.]+).*?\s(\d+) tok/s\s+([\d.]+) TFLOPS', section)
            step, loss, rate, tf = matches[-1]
            assert len(records) == steps == int(step) == records[-1]['step']
            assert abs(records[-1]['loss'] - float(loss)) < 0.000051
            rate = int(rate)
            assert abs(rate * (6 * P + 12 * 6 * block * 384) / 1e12 - float(tf)) < .006
            rows.append(dict(world=world, rate=rate, tf=float(tf), time=world*batch*block/rate))
        fs = json.loads((base / f'{prefix}fsdp-2.json').read_text())
        assert len(fs) == 20 and fs[-1]['step'] == 20
        runs.append((batch*block, rows))
    return runs

def main(argv=None):
    args = parse_args(argv)
    runs = read_runs()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout='constrained')
    for tokens, rows in runs:
        baseline = rows[0]['rate']
        c = rows[0]['time']
        print(f'\n{tokens} tokens/GPU/step: compute proxy C={1000*c:.6f} ms')
        for row in rows:
            w, r, t = row['world'], row['rate'], row['time']
            traffic = 2*(w-1)/w * P*4
            overhead = t-c
            bw = traffic/overhead/1e9 if w > 1 else 0
            print(f"W={w} rate={r} speedup={r/baseline:.6f} efficiency={r/(w*baseline):.6f} TFLOPS={row['tf']:.2f} step_ms={1000*t:.6f} overhead_ms={1000*overhead:.6f} traffic_MB={traffic/1e6:.6f} effective_GBps={bw:.6f}")
        worlds = [r['world'] for r in rows]
        label = f'{tokens:,} tokens/GPU/step'
        axes[0].plot(worlds, [r['rate']/1000 for r in rows], 'o-', label=label)
        axes[1].plot(worlds, [r['rate']/(r['world']*baseline) for r in rows], 'o-', label=label)
    for small, large in zip(runs[0][1][1:], runs[1][1][1:]):
        w = small['world']
        overhead = small['time']-runs[0][1][0]['time']
        pred = w*runs[1][0]/(runs[1][1][0]['time']+overhead)
        print(f'W={w} run2 prediction={pred:.3f} tok/s, speedup={pred/runs[1][1][0]["rate"]:.6f}, error={(pred/large["rate"]-1)*100:.3f}%')
    print(f'payload={P*4:,} bytes; fp32 Adam state={P*16/1e6:.6f} MB; 4B model={4e9*16/1e9:g} GB, two shards={4e9*16/2/1e9:g} GB')
    print(f'FSDP throughput fraction={198240/358191:.6f}, time factor={358191/198240:.6f}; matched 20-step DDP fraction={198240/291174:.6f}')
    print(f'Costs: 15 min=${4.22*15/60:.3f}; 40 min=${4.22*40/60:.3f}; 41 min=${4.22*41/60:.3f}')
    print(f'HTTP={117624704/1e6:.6f} MB/s={117624704*8/1e9:.6f} Gb/s; train MiB={778922977/2**20:.3f}')
    for ms in (6934,6967,3974,3949):
        print(f'train transfer {ms} ms: {778922977/(ms/1000)/1e6:.3f} MB/s')
    axes[0].set(ylabel='Aggregate throughput (thousand tokens/s)', xlabel='World size (GPUs)', ylim=(0, 450))
    axes[1].set(ylabel='Efficiency = throughput / (GPUs × one-GPU rate)', xlabel='World size (GPUs)', ylim=(0, 1.08))
    axes[1].axhline(1, color='gray', linestyle=':', label='Ideal efficiency')
    for ax in axes:
        ax.set_xticks([1, 2, 4]); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle('4×L40S: measured weak scaling, cumulative rates including warmup')
    target = ROOT / args.figure
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180)
    plt.close(fig)
    print(target.relative_to(ROOT) if target.is_relative_to(ROOT) else target)

if __name__ == '__main__':
    main()
