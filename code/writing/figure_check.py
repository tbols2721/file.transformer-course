"""Conservative figure audit and reproducible teaching examples; never executes inputs."""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
from pathlib import Path
import struct
import sys


def safe_out(path):
    path = Path(path)
    resolved = path.resolve()
    if 'runs' in resolved.parts:
        raise ValueError('refusing to write under runs/')
    return path


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit_live(fig):
    """Inspect artists before export; report facts separately from editorial judgement."""
    axes = []
    for ax in fig.axes:
        if ax.get_label() == '<colorbar>':
            continue
        texts = [ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]
        if ax.get_legend():
            texts += ax.get_legend().get_texts()
        caps = {line for c in ax.containers if hasattr(c, 'has_yerr') for line in c.lines[1]}
        axes.append(dict(xlabel=ax.get_xlabel(), ylabel=ax.get_ylabel(),
                         min_font_pt=min(t.get_fontsize() for t in texts),
                         series=sum(line not in caps for line in ax.lines), legend=ax.get_legend() is not None,
                         colormaps=[im.get_cmap().name for im in ax.images],
                         xscale=ax.get_xscale(), yscale=ax.get_yscale()))
    return dict(size_inches=list(map(float, fig.get_size_inches())),
                dpi=float(fig.dpi), axes=axes)


def metadata_issues(meta):
    issues = []
    if not meta.get('axes'):
        return ['axis metadata unavailable; inspect the source and rendered figure']
    for i, ax in enumerate(meta['axes']):
        for label in ('xlabel', 'ylabel'):
            if not ax.get(label):
                issues.append(f'axis {i}: missing {label}')
        if ax.get('min_font_pt', 0) < 8:
            issues.append(f'axis {i}: font below 8 pt at native size')
        if ax.get('series', 0) > 1 and not ax.get('legend'):
            issues.append(f'axis {i}: multiple lines without legend; verify direct labels')
        if set(ax.get('colormaps', [])) & {'jet', 'rainbow'}:
            issues.append(f'axis {i}: rainbow colormap; inspect perceptual ordering')
    if not meta.get('size_inches') or min(meta['size_inches']) < 2:
        issues.append('figure dimension below 2 inches; inspect final placement')
    return issues


def audit_script(path):
    """Static hints only: do not import/run someone else's plotting program."""
    tree = ast.parse(Path(path).read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    names = [getattr(n.func, 'attr', getattr(n.func, 'id', '')) for n in calls]
    keywords = {k.arg for n in calls for k in n.keywords}
    hints = []
    for field, funcs in [('xlabel', {'xlabel', 'set_xlabel'}), ('ylabel', {'ylabel', 'set_ylabel'})]:
        if not set(names) & funcs and field not in keywords:
            hints.append(f'no explicit {field} found')
    for key in ('fontsize', 'figsize', 'dpi'):
        if key not in keywords:
            hints.append(f'no explicit {key} found (may be configured elsewhere)')
    if 'legend' not in names:
        hints.append('no legend call found; inspect direct labels')
    if any(isinstance(n, ast.Constant) and n.value in ('jet', 'rainbow')
           for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)):
        hints.append('rainbow colormap literal found')
    return dict(kind='static script hints; not a semantic proof', issues=hints)


def audit_saved(path):
    path = Path(path)
    info = dict(path=str(path), format=path.suffix.lower(), issues=[])
    if not path.is_file():
        info['issues'].append('missing figure file')
        return info
    ext = path.suffix.lower()
    if ext not in {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.pdf', '.svg'}:
        info['issues'].append('unsupported figure format')
        return info
    if ext in {'.pdf', '.svg'}:
        data = path.read_bytes()
        if ext == '.pdf' and not data.startswith(b'%PDF-'):
            info['issues'].append('invalid PDF header')
        if ext == '.svg' and b'<svg' not in data:
            info['issues'].append('invalid SVG header')
        info['dpi'] = 'vector container: embedded raster DPI needs manual inspection'
    else:
        try:
            from PIL import Image
            with Image.open(path) as im:
                im.load()
                info['pixels'] = list(im.size)
                dpi = im.info.get('dpi')
                info['dpi'] = list(dpi) if dpi else None
                if dpi:
                    info['size_inches'] = [round(n/d, 3) for n, d in zip(im.size, dpi)]
                    if min(dpi) < 149:
                        info['issues'].append('raster DPI below 150; check placed-size resolution')
                else:
                    info['issues'].append('DPI unavailable; verify pixels / placed inches manually')
        except ImportError:
            data = path.read_bytes()
            if data.startswith(b'\x89PNG\r\n\x1a\n') and len(data) >= 24:
                info['pixels'] = list(struct.unpack('>II', data[16:24]))
            info['issues'].append('PIL unavailable: size heuristic only; DPI unverified')
            info['bytes'] = path.stat().st_size
        except (OSError, ValueError) as exc:
            info['issues'].append(f'unreadable raster: {exc}')
    sidecar = path.with_suffix(path.suffix + '.json')
    if sidecar.exists():
        try:
            meta = json.loads(sidecar.read_text())
            if meta.get('sha256') != file_hash(path):
                info['issues'].append('stale metadata: figure hash mismatch')
            else:
                info['artist_metadata'] = meta
                info['issues'] += metadata_issues(meta)
        except (ValueError, TypeError, KeyError):
            info['issues'].append('invalid metadata sidecar')
    else:
        info['manual'] = 'axis labels, fonts, legend and colormap unknown without artist sidecar'
    return info


def save_figure(fig, stem):
    meta = audit_live(fig)
    for ext in ('.png', '.pdf'):
        path = Path(str(stem) + ext)
        fig.savefig(path, dpi=300)  # no tight bounding box: retain declared physical size
        exported = {**meta, 'dpi': 300 if ext == '.png' else 'vector', 'sha256': file_hash(path)}
        path.with_suffix(ext + '.json').write_text(json.dumps(exported, indent=2) + '\n')


def demo(out, root=None):
    """Six constructed failures; first three use real program observations when available."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    out = safe_out(out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(root or Path(__file__).resolve().parents[2])
    source = root / 'runs/39/paper_control/metrics.jsonl'
    if source.exists():
        rows = [json.loads(s) for s in source.read_text().splitlines() if s.strip()]
        x = np.array([r['step'] for r in rows])
        train = np.array([r['train_loss'] for r in rows])
        val = np.array([r['val_loss'] for r in rows])
        provenance = {'source': str(source.relative_to(root)), 'sha256': file_hash(source)}
    else:
        x = np.arange(11)*100
        train = 9*np.exp(-x/80)+.05
        val = 7+1.8*x/1000
        provenance = {'source': 'constructed fallback; not program measurements'}
    rng = np.random.default_rng(0)
    observations = rng.normal([2.9, 3.0], [.09, .12], size=(5, 2))
    print('source', provenance['source'])
    print(f'final step={x[-1]:g} train={train[-1]:.4f} validation={val[-1]:.4f}')
    print('constructed seed means', ' '.join(f'{v:.4f}' for v in observations.mean(axis=0)))
    print('constructed seed SD', ' '.join(f'{v:.4f}' for v in observations.std(axis=0, ddof=1)))
    names = ['labels', 'colour', 'size', 'uncertainty', 'log_axis', 'heatmap']
    for index, name in enumerate(names):
        for fixed in (False, True):
            fig, ax = plt.subplots(figsize=(5.4, 3.5) if fixed or name != 'size' else (12, 7))
            if index < 3:
                for y, label, colour, marker, style in zip(
                    (train, val), ('Training', 'Validation'),
                    ('#0072B2', '#D55E00') if fixed else ('red', 'green'),
                    ('o', 's'), ('-', '--')):
                    ax.plot(x, y, label=label, color=colour,
                            marker=marker if fixed else None, linestyle=style if fixed else '-')
                if fixed or name != 'labels':
                    ax.set(xlabel='Optimizer step', ylabel='Loss (nats / subword token)')
                    ax.legend(fontsize=9 if fixed else 6)
                if name == 'size' and not fixed:
                    ax.tick_params(labelsize=5)
                    ax.xaxis.label.set_size(5)
                    ax.yaxis.label.set_size(5)
                ax.set_title('Training and validation diverge' if fixed else 'Results', fontsize=11)
            elif name == 'uncertainty':
                mean = observations.mean(axis=0)
                if fixed:
                    ax.errorbar([0, 1], mean, yerr=observations.std(axis=0, ddof=1),
                                fmt='o', color='#0072B2', capsize=4)
                    for row in observations:
                        ax.scatter([0, 1], row, color='#777777', s=12)
                else:
                    ax.bar([0, 1], mean, color=['red', 'green'])
                    ax.set_ylim(2.85, 3.05)
                ax.set(xticks=[0, 1], xticklabels=['A', 'B'], xlabel='Constructed configuration',
                       ylabel='Loss (nats / token)', title='Constructed seeds: mean ± sample SD' if fixed else 'A wins')
            elif name == 'log_axis':
                budgets = np.array([1e3, 1e4, 1e5, 1e6])
                ax.plot(budgets, [4.0, 3.2, 2.7, 2.4], 'o-', color='#0072B2')
                if fixed:
                    ax.set_xscale('log')
                ax.set(xlabel='Constructed training tokens', ylabel='Loss (nats / token)',
                       title='Equal horizontal distances show token ratios' if fixed else 'Scaling')
            else:
                grid = np.arange(25).reshape(5, 5)/24
                im = ax.imshow(grid, cmap='cividis' if fixed else 'jet', vmin=0, vmax=1)
                if fixed:
                    fig.colorbar(im, ax=ax, label='Constructed value (arbitrary units)')
                ax.set(xlabel='Key position', ylabel='Query position', title='Constructed diagnostic heatmap')
            fig.tight_layout()
            stem = out / f'{index+1:02d}_{name}_{"fixed" if fixed else "bad"}'
            save_figure(fig, stem)
            plt.close(fig)
    (out/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print('rendered 6 bad/fixed pairs; 12 PNG + 12 PDF; Agg backend')


def program_audits(out):
    """Rerender two additional archived figures without retraining or digitization."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(__file__).resolve().parents[2]
    out = safe_out(out)
    out.mkdir(parents=True, exist_ok=True)
    sources = []
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    for lr, color, marker, style in zip(('0.0003', '0.001', '0.003'),
            ('#0072B2', '#D55E00', '#009E73'), ('o', 's', '^'), ('-', '--', ':')):
        source = root/f'runs/36/sweep-lr{lr}-s0/metrics.jsonl'
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        ax.plot([r['step'] for r in rows], [r['val_loss'] for r in rows],
                color=color, marker=marker, linestyle=style, label=f'LR {lr}')
        sources.append({'path': str(source.relative_to(root)), 'sha256': file_hash(source)})
        print(f'Ch36 LR={lr} final validation={rows[-1]["val_loss"]:.4f}')
    ax.set(xlabel='Optimizer step', ylabel='Held-out loss (nats / character)',
           title='Observed learning-rate screen (seed 0)')
    ax.legend(fontsize=9)
    fig.tight_layout()
    save_figure(fig, out/'program36_fixed')
    plt.close(fig)
    source = root/'runs/49/grid/summary.json'
    rows = json.loads(source.read_text())['frontier']
    sources.append({'path': str(source.relative_to(root)), 'sha256': file_hash(source)})
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    ax.plot([r['compute_proxy'] for r in rows], [r['val_loss'] for r in rows],
            'o--', color='#0072B2')
    ax.set_xscale('log')
    ax.set(xlabel='6ND training-compute proxy (FLOPs)',
           ylabel='Validation loss (nats / UTF-8 byte)',
           title='Observed envelope only; one seed')
    fig.tight_layout()
    save_figure(fig, out/'program49_fixed')
    plt.close(fig)
    print(f'Ch49 observed envelope points={len(rows)}; no fitted law or seed error bars')
    (out/'program_sources.json').write_text(json.dumps(sources, indent=2)+'\n')


def timeline():
    from datetime import date, timedelta
    deadline = date(2026, 11, 16)
    for days, action in [(42, 'evidence inventory'), (35, 'zero draft'),
                         (28, 'claim revision'), (21, 'external read'),
                         (14, 'figures and template'), (7, 'submission rehearsal'),
                         (6, 'registration deadline'), (2, 'internal freeze'),
                         (0, 'paper deadline'), (-7, 'supplement deadline')]:
        print((deadline-timedelta(days=days)).isoformat(), action)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', nargs='?', type=Path)
    p.add_argument('--demo', action='store_true')
    p.add_argument('--program', action='store_true')
    p.add_argument('--timeline', action='store_true')
    p.add_argument('--out', type=Path, default=Path('work/writing/figures'))
    args = p.parse_args(argv)
    try:
        safe_out(args.out)
        if args.timeline:
            timeline()
            return 0
        if args.program:
            program_audits(args.out)
            return 0
        if args.demo:
            demo(args.out)
            return 0
        if not args.input:
            p.error('supply a plotting script or saved figure, or --demo')
        result = audit_script(args.input) if args.input.suffix == '.py' else audit_saved(args.input)
        print(json.dumps(result, indent=2))
        return int(bool(result['issues']))
    except (ValueError, OSError, SyntaxError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
