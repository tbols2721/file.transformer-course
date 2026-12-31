"""Small, offline experiment harness; never executes a chapter's top-level demo."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / 'code'


def module(filename):
    """Import a guarded chapter module without running its main()."""
    sys.path.insert(0, str(CODE)) if str(CODE) not in sys.path else None
    spec = importlib.util.spec_from_file_location('rt2_' + Path(filename).stem, CODE / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def definitions(filename, names, namespace):
    """Compile the ORIGINAL named AST nodes, excluding downloads/plots/training.

    Dependencies are supplied explicitly by the caller. Missing names fail loudly.
    Source line numbers and filename are retained for inspect/tracebacks.
    """
    path = CODE / filename
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    ns = dict(namespace, __file__=str(path), __name__='rt2_selected_definitions')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), ns)
    return SimpleNamespace(**{name: ns[name] for name in names})


def finish(chapter, run, sources, argv=None):
    parser = argparse.ArgumentParser(description=run.__doc__)
    parser.add_argument('--smoke', action='store_true', help='Reduced budget; validates mechanics, not chapter claims')
    parser.add_argument('--out', type=Path, help='Save raw.txt, results.json, and environment.json here')
    args = parser.parse_args(argv)
    rows = run(smoke=args.smoke)
    assert rows and all(set(row) == set(rows[0]) for row in rows)
    keys = list(rows[0])
    def show(value):
        return f'{value:.6g}' if isinstance(value, float) else str(value)
    raw = f'[run here] x86 CPU; OMP_NUM_THREADS=4; ch{chapter}; smoke={args.smoke}\n'
    raw += ' | '.join(keys) + '\n' + '\n'.join(' | '.join(show(row[k]) for k in keys) for row in rows) + '\n'
    print(raw, end='')
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / 'raw.txt').write_text(raw)
        (args.out / 'results.json').write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
        import numpy as np
        import torch
        files = [CODE / s for s in sources] + [Path(run.__code__.co_filename), Path(__file__)]
        env = dict(python=sys.version, platform=platform.platform(), machine=platform.machine(),
                   numpy=np.__version__, torch=torch.__version__, threads=torch.get_num_threads(),
                   omp=os.environ.get('OMP_NUM_THREADS'), smoke=args.smoke,
                   source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
        (args.out / 'environment.json').write_text(json.dumps(env, indent=2) + '\n')
    return rows
