"""Small local-only harness for Chapter 02–09 researcher experiments."""
from pathlib import Path
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import platform
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]

def load(relative):
    """Execute the actual chapter module, including legacy top-level demos."""
    path = ROOT / relative
    name = '_rt1_' + path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    with contextlib.redirect_stdout(io.StringIO()) as captured:
        spec.loader.exec_module(module)
    module._rt1_stdout = captured.getvalue()
    return module

def main(run, chapter, sources, argv=None):
    parser = argparse.ArgumentParser(description=run.__doc__)
    parser.add_argument('--smoke', action='store_true', help='small CPU correctness check, not reference evidence')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    if args.out and args.out.resolve().is_relative_to((ROOT / "runs").resolve()):
        parser.error("--out must not be under runs/ (author evidence)")
    result = run(smoke=args.smoke)
    columns, rows = result['columns'], result['rows']
    def cell(value):
        return f'{value:.6g}' if isinstance(value, float) else str(value)
    table = '\n'.join([' | '.join(columns)] + [' | '.join(map(cell, row)) for row in rows])
    transcript = f"[run here] CPU; chapter {chapter}; mode={'smoke' if args.smoke else 'reference'}\n{table}\n"
    print(transcript, end='')
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        (args.out / 'raw.txt').write_text(transcript)
        markdown = '| ' + ' | '.join(columns) + ' |\n| ' + ' | '.join(['---'] * len(columns)) + ' |\n'
        markdown += '\n'.join('| ' + ' | '.join(map(cell, row)) + ' |' for row in rows) + '\n'
        (args.out / 'results.md').write_text(markdown)
        files = sources + [str(Path(run.__code__.co_filename).resolve().relative_to(ROOT)), 'code/research/experiments/rt1_common.py']
        metadata = dict(date=datetime.now(timezone.utc).isoformat(), python=sys.version, machine=platform.machine(), device='cpu', threads=os.environ.get('OMP_NUM_THREADS'), smoke=args.smoke,
                        command=[sys.executable, sys.argv[0]] + (sys.argv[1:] if argv is None else argv),
                        sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in files})
        for name in ('numpy', 'torch'):
            if name in sys.modules:
                metadata[name] = sys.modules[name].__version__
        (args.out / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        if result.get('chapter_stdout'):
            (args.out / 'chapter_stdout.txt').write_text(result['chapter_stdout'])
    return result
