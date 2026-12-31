"""Local-only runner and provenance for researcher-thread chapters 19–26."""
import argparse
import hashlib
import importlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT / 'code', ROOT / 'code/lab_gpt'):
    sys.path.insert(0, str(path))


def module(name):
    return importlib.import_module(name)


def paper_data():
    t = module('train_gpt')
    text = t.load_text(t.DEFAULT_TXT)
    tok = t.CharTokenizer(sorted(set(text)))
    return tok, *t.split_data(tok.encode(text))


def cli(run, chapter, sources, argv=None):
    import torch
    ap = argparse.ArgumentParser(description=run.__doc__)
    ap.add_argument('--smoke', action='store_true', help='tiny execution, not reference evidence')
    ap.add_argument('--out', type=Path)
    args = ap.parse_args(argv)
    if args.out and args.out.resolve().is_relative_to((ROOT / "runs").resolve()):
        ap.error("--out must not be under runs/ (author evidence)")
    torch.set_num_threads(4)
    rows = run(smoke=args.smoke)
    keys = list(rows[0])
    lines = [' | '.join(keys), *[' | '.join(str(r[k]) for k in keys) for r in rows]]
    output = '\n'.join(lines) + '\n'
    print(output, end='')
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / 'raw.txt').write_text(output)
        (args.out / 'results.json').write_text(json.dumps(rows, indent=2) + '\n')
        paths = [Path(__file__), Path(sys.modules[run.__module__].__file__)]
        paths += [ROOT / s for s in sources]
        meta = dict(chapter=chapter, smoke=args.smoke, command=sys.argv,
                    python=platform.python_version(), torch=torch.__version__,
                    machine=platform.machine(), device='cpu', threads=torch.get_num_threads(),
                    sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in paths})
        (args.out / 'manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
    return rows
