"""CPU plots from archived evidence. Writes only work/day0/p0d by default."""
import argparse
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'work/day0/p0d'
if __name__ == '__main__':
    # A reader's run keeps the Matplotlib cache beside its figures. Importers (the tests)
    # leave the environment alone, so a test session never writes under work/.
    os.environ.setdefault('MPLCONFIGDIR', str(OUT / 'mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def scaling_rows(base=ROOT / 'runs/multigpu2'):
    """JSON is not timing data: join each final observation to its terminal log."""
    rows = []
    for world in (1, 2, 4):
        records = json.loads((base / f'big-ddp-{world}.json').read_text())
        matches = re.findall(r'step\s+(\d+) loss ([\d.]+).*?\s(\d+) tok/s',
                             (base / f'big-ddp-{world}.txt').read_text())
        if not matches or not records:
            raise ValueError('missing observations or timing log')
        step, loss, rate = matches[-1]
        if int(step) != records[-1]['step'] or abs(float(loss)-records[-1]['loss']) > 0.000051:
            raise ValueError('JSON and log do not match')
        rows.append({'gpus': world, 'tokens_per_second': int(rate), 'step': int(step)})
    frame = pd.DataFrame(rows)
    frame['ideal'] = frame.gpus * frame.tokens_per_second.iloc[0]
    frame['efficiency'] = frame.tokens_per_second / frame.ideal
    return frame


def metrics_frame():
    paths = sorted((ROOT / 'runs/36').glob('**/metrics.jsonl'))
    if not paths:
        paths = sorted((ROOT / 'work').glob('**/metrics.jsonl'))
    frames = []
    for path in paths:
        frame = pd.read_json(path, lines=True)
        if {'step', 'val_loss'} <= set(frame.columns):
            frame['run'] = str(path.parent.relative_to(ROOT))
            frames.append(frame)
    if frames:
        return pd.concat(frames, ignore_index=True), 'real archived metrics'
    # Explicit illustrative fallback; never present this as measured training.
    return pd.DataFrame({'step': [0,1,2], 'val_loss':[3.,2.5,2.], 'run':['synthetic']}), 'synthetic demonstration'


def ten_lines(target):
    # Ten executable lines, shared verbatim with the primer.
    import matplotlib.pyplot as plt
    x = [1, 2, 4]
    fig, ax = plt.subplots()
    ax.plot(x, [2, 3, 5], 'o-', label='illustrative')
    ax.set_xlabel('Input size (items)')
    ax.set_ylabel('Time (s)')
    ax.set_ylim(bottom=0)
    ax.legend()
    fig.savefig(target, dpi=150, bbox_inches='tight')
    plt.close(fig)


def draw_all(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    ten_lines(out / 'line.png')
    rng = np.random.default_rng(0)
    values = rng.normal(size=100)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout='constrained')
    axes[0,0].scatter(np.arange(len(values)), values, s=12)
    axes[0,0].set(xlabel='Observation index', ylabel='Synthetic value (unitless)', title='Scatter: individual observations')
    axes[0,1].loglog([1,2,4], [1,4,16], 'o-')
    axes[0,1].set(xlabel='Input size (items)', ylabel='Work (operations)', title='Log-log: illustrative square growth')
    axes[1,0].hist(values, bins=10)
    axes[1,0].set(xlabel='Synthetic value (unitless)', ylabel='Count', title='Histogram: a distribution')
    axes[1,1].errorbar([1,2,4], [2,3,5], yerr=[.2,.3,.5], fmt='o', capsize=4)
    axes[1,1].set(xlabel='Input size (items)', ylabel='Time (s)', title='Illustrative bars; not measured uncertainty', ylim=(0,6))
    fig.savefig(out / 'types.png', dpi=150); plt.close(fig)
    scaling = scaling_rows()
    fig, axes = plt.subplots(1, 2, figsize=(10,4), layout='constrained')
    for ax in axes:
        ax.plot(scaling.gpus, scaling.tokens_per_second, 'o-', label='Archived cumulative rate')
        ax.plot(scaling.gpus, scaling.ideal, '--', label='Ideal: one-GPU rate × GPUs')
        ax.set(xlabel='GPUs (count)', ylabel='Aggregate throughput (tokens/s)')
        ax.set_xticks([1,2,4]); ax.legend(fontsize=8); ax.grid(alpha=.2)
    axes[0].set(title='Linear axes', ylim=(0,850000))
    axes[1].set(xscale='log', yscale='log', title='Log axes: identical observations')
    fig.savefig(out / 'scaling.png', dpi=150); plt.close(fig)
    metrics, provenance = metrics_frame()
    fig, ax = plt.subplots(layout='constrained')
    for name, group in metrics.groupby('run'):
        group = group.sort_values('step')
        ax.plot(group.step, group.val_loss, 'o-', label=name)
    ax.set(xlabel='Optimizer step (count)', ylabel='Validation cross-entropy (nats/token)', title=provenance)
    ax.legend(fontsize=6)
    fig.savefig(out / 'metrics.png', dpi=150); plt.close(fig)
    print(scaling.to_string(index=False, float_format=lambda v: f'{v:.6f}'))
    print(f'metrics: {len(metrics)} rows; {metrics.run.nunique()} run(s); {provenance}')
    for name in ['line','types','scaling','metrics']:
        print(f'saved {(out / (name + ".png")).relative_to(ROOT)}')


def lesson(number):
    # Small real checks of plotting operations, not invented terminal transcripts.
    frame = scaling_rows()
    fig, ax = plt.subplots()
    if number == 1: print('GPUs (count) -> Aggregate throughput (tokens/s)')
    elif number == 2: print(frame[['gpus','tokens_per_second']].to_string(index=False))
    elif number == 3: print(frame.tokens_per_second.tolist())
    elif number == 4: print(f'{frame.tokens_per_second.iloc[0] / 1000:.3f} thousand tokens/s')
    elif number == 5:
        ax.plot([1,2,4],[2,3,5]); print('line points:', len(ax.lines[0].get_xdata()))
    elif number == 6:
        c=ax.scatter([1,2,4],[2,3,5]); print('scatter shape:', c.get_offsets().shape)
    elif number == 7:
        ax.set_yscale('log'); print('scale:', ax.get_yscale(), '; log10:', np.log10([1,10,100]).tolist())
    elif number == 8:
        ax.loglog([1,2,4],[1,4,16]); print('scales:', ax.get_xscale(), ax.get_yscale())
    elif number == 9:
        counts, _, _=ax.hist([1,1,2,3], bins=[.5,1.5,2.5,3.5]); print('bin counts:', counts.tolist())
    elif number == 10:
        ax.errorbar([1],[2],yerr=[.5]); print('illustrative interval:', [2-.5,2+.5])
    elif number == 11:
        print('fixed seed values:', np.random.default_rng(0).integers(0,10,5).tolist())
    elif number == 12:
        ax.set_ylim(0,10); print('y limits:', ax.get_ylim())
    elif number == 13:
        ax.plot([1,2],[2,3],label='measured'); ax.legend(); print('legend:', ax.get_legend_handles_labels()[1])
    elif number == 14:
        ax.set(xlabel='GPUs (count)',ylabel='Throughput (tokens/s)'); print(ax.get_xlabel(), '/', ax.get_ylabel())
    elif number == 15:
        panels, axs=plt.subplots(1,2); print('panels:', axs.shape); plt.close(panels)
    elif number == 16:
        OUT.mkdir(parents=True,exist_ok=True); ax.plot([1,2],[2,3]); fig.savefig(OUT/'save_check.png',dpi=150); print('PNG signature:', (OUT/'save_check.png').read_bytes()[:8].hex())
    elif number == 17:
        metrics, provenance=metrics_frame(); print(provenance, '; columns:', ', '.join(sorted(metrics.columns)))
    elif number == 18:
        metrics,_=metrics_frame(); print('rows per run:', sorted(metrics.groupby('run').size().tolist()))
    elif number == 19: print('ideal tokens/s:', frame.ideal.tolist())
    elif number == 20: print('efficiency:', [round(v,6) for v in frame.efficiency])
    plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lesson',type=int,choices=range(1,21))
    args=parser.parse_args()
    if args.lesson: lesson(args.lesson)
    else: draw_all()
