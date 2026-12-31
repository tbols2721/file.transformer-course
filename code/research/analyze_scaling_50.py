"""Regenerate Chapter 50's table and figure from archived timing text."""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
LINE = re.compile(r'step\s+(\d+) loss\s+([\d.]+).*?\s([\d.]+)s\s+(\d+) tok/s')


def parse(path: Path) -> dict:
    text = path.read_text()
    header = re.search(r'world (\d+).*?([\d,]+) params; ([\d,]+) tokens/step', text)
    if header is None:
        raise ValueError(f'missing run header: {path}')
    rows = [(int(s), float(loss), float(t), int(rate)) for s, loss, t, rate in LINE.findall(text)]
    if len(rows) < 2 or rows[-1][0] != 100:
        raise ValueError(f'incomplete timing run: {path}')
    first, last = rows[0], rows[-1]
    tokens = int(header[3].replace(',', ''))
    if last[2] <= first[2]:
        raise ValueError('nonincreasing elapsed time')
    return {'world': int(header[1]), 'params': int(header[2].replace(',', '')),
            'tokens_per_update': tokens, 'steps': last[0], 'rate': last[3],
            'loss': last[1], 'interval_rate': (last[0]-first[0])*tokens/(last[2]-first[2]),
            'source': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logs', type=Path, default=ROOT/'runs/multigpu')
    parser.add_argument('--out', type=Path, default=ROOT/'work/chapters/ch50')
    parser.add_argument('--figure', type=Path, default=ROOT/'tutorial/figures/50_ddp_scaling.png')
    args = parser.parse_args()
    rows = [parse(args.logs / f'ddp-{n}.txt') for n in (1, 2, 4)]
    for row in rows:
        row['speedup'] = row['rate']/rows[0]['rate']
        row['efficiency'] = row['speedup']/row['world']
        row['interval_efficiency'] = row['interval_rate']/rows[0]['interval_rate']/row['world']
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'scaling.json').write_text(json.dumps(rows, indent=2)+'\n')
    print('GPUs tokens/update tokens/s speedup efficiency interval_efficiency')
    for r in rows:
        print(f"{r['world']:4d} {r['tokens_per_update']:13d} {r['rate']:8d} {r['speedup']:.3f}   {r['efficiency']:.3f}      {r['interval_efficiency']:.3f}")
    print('four_vs_two_rate_ratio', f"{rows[2]['rate']/rows[1]['rate']:.3f}")
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    n = [r['world'] for r in rows]
    axes[0].plot(n, [r['rate']/1000 for r in rows], 'o-', label='Archived cumulative rate')
    axes[0].plot(n, [rows[0]['rate']*w/1000 for w in n], '--', color='gray', label='Ideal linear reference')
    axes[0].set(xlabel='L40S GPUs', ylabel='Thousands of training tokens/s', title='Fixed work per GPU; global work grows')
    axes[0].legend(fontsize=8)
    axes[1].plot(n, [r['efficiency'] for r in rows], 'o-', label='Cumulative through update 100')
    axes[1].plot(n, [r['interval_efficiency'] for r in rows], 's--', label='Updates 25–100 (rounded timers)')
    axes[1].set(xlabel='L40S GPUs', ylabel='Weak-scaling efficiency', ylim=(0, 1.1), title='Single run per GPU count; no error bars')
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set_xticks(n)
        ax.grid(alpha=.2)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=160)
    plt.close(fig)

if __name__ == '__main__':
    main()
