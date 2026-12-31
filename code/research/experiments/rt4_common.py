"""Small RT4 helpers; imports never execute an experiment."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True

def chapter_module(name):
    path = ROOT / 'code/nvidia' / (name + '.py')
    spec = importlib.util.spec_from_file_location('rt4_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def cli(chapter, argv):
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true', help='small CPU-only validation')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--out', type=Path, default=ROOT / 'work/chapters' / ('ch' + chapter))
    args = parser.parse_args(argv)
    if args.smoke:
        args.device = 'cpu'
    args.out = args.out.resolve()
    # Readers write under work/; tests use a fresh folder inside the system temp dir.
    scratch = Path(tempfile.gettempdir()).resolve()
    inside_repo = args.out.is_relative_to(ROOT)   # a checkout may itself live under the temp dir
    allowed = args.out.is_relative_to(ROOT / 'work') if inside_repo else (args.out.is_relative_to(scratch) and args.out != scratch)
    if not allowed:
        parser.error('--out must be under work/')
    # The default is the reader's own work/chapters/chNN; the author's reference
    # runs live in runs/research/reference/chNN and are never overwritten.
    if args.out.is_relative_to(ROOT / 'runs'):
        parser.error('--out must not be under runs/ (author evidence); '
                     'use the default work/chapters/ch' + chapter)
    args.out.mkdir(parents=True, exist_ok=True)
    return args

def run(cmd, **kwargs):
    return subprocess.run([str(x) for x in cmd], capture_output=True, text=True,
                          timeout=kwargs.pop('timeout', 8), check=True, **kwargs)

def finish(args, chapter, rows, output, sources, extra=None):
    result = dict(chapter=chapter, device=args.device, smoke=args.smoke, rows=rows,
                  timestamp=datetime.now(timezone.utc).isoformat(), host=platform.node(),
                  machine=platform.machine(), python=sys.version.split()[0],
                  sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources})
    if extra:
        result.update(extra)
    (args.out/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    (args.out/'raw.txt').write_text(output)
    print(output, end='')
    return result
