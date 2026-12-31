"""Bounded RT6 drivers: explicit devices, scoped artifacts, preserved provenance."""
import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]


def chapter(folder, name):
    sys.path.insert(0, str(ROOT / 'code' / folder))
    return importlib.import_module(name)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cli(number, experiment, summarize, argv=None, gpu=False):
    parser = argparse.ArgumentParser(description=experiment.__doc__)
    parser.add_argument('--smoke', action='store_true', help='tiny CPU contract check')
    parser.add_argument('--out', type=Path, default=ROOT / f'work/chapters/ch{number}')
    if gpu:
        parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args(argv)
    device = getattr(args, 'device', 'cpu')
    if args.smoke and device != 'cpu':
        parser.error('--smoke requires CPU')
    out = args.out.resolve()
    # Readers write under work/; tests use a fresh folder inside the system temp dir.
    scratch = Path(tempfile.gettempdir()).resolve()
    # Inside the repository only work/ is allowed, even when the checkout itself lives under the
    # system temp dir (a scratch worktree); outside it, only a fresh folder in the temp dir.
    inside_repo = out.is_relative_to(ROOT)
    allowed = out.is_relative_to(ROOT / 'work') if inside_repo else (out.is_relative_to(scratch) and out != scratch)
    if not allowed:
        parser.error('--out must stay inside work/')
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'results.json').exists():
        parser.error('results already exist; preserve them and choose a fresh --out')
    os.environ.setdefault('MPLCONFIGDIR', str(out / 'mpl'))
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import torch
    torch.set_num_threads(4)
    started = time.perf_counter()
    transcript = io.StringIO()
    try:
        with contextlib.redirect_stdout(transcript):
            result = experiment(out, args.smoke, device)
    finally:
        (out / 'upstream.txt').write_text(transcript.getvalue())
    result.update(chapter=number, device=device, smoke=args.smoke)
    (out / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    environment = dict(host=platform.node(), architecture=platform.machine(),
                       python=platform.python_version(), torch=torch.__version__,
                       seconds=time.perf_counter()-started, argv=sys.argv,
                       source_sha256={str(p.relative_to(ROOT)): digest(p)
                           for p in (Path(__file__), Path(experiment.__code__.co_filename))})
    for module in list(sys.modules.values()):
        path = getattr(module, '__file__', None)
        if path and Path(path).resolve().is_relative_to(ROOT/'code') and Path(path).is_file():
            environment['source_sha256'][str(Path(path).resolve().relative_to(ROOT))] = digest(path)
    if device == 'cuda':
        environment['gpu'] = torch.cuda.get_device_name(0)
    (out / 'environment.json').write_text(json.dumps(environment, indent=2) + '\n')
    output = summarize(result).rstrip() + '\n'
    (out / 'raw.txt').write_text(output)
    print(output, end='')
    return result
