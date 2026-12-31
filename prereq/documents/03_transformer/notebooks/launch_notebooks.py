"""Launch this notebook project's JupyterLab without installing a global kernel."""
import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROJECT_PYTHON = HERE / '.venv/bin/python'
PROJECT_DATA = HERE / '.venv/share/jupyter'
KERNEL = PROJECT_DATA / 'kernels/transformer-reconstruction/kernel.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-browser', action='store_true', help='Print the local URL without opening a browser')
    parser.add_argument('--port', type=int, default=8888, help='Local server port (default 8888)')
    parser.add_argument('--check', action='store_true', help='Show validated project paths without launching a server')
    args = parser.parse_args()
    if not PROJECT_PYTHON.exists() or not KERNEL.exists():
        raise SystemExit('Missing project environment or kernel. Follow the setup commands in notebooks/README.md.')
    specification = json.loads(KERNEL.read_text())
    if Path(specification['argv'][0]).absolute() != PROJECT_PYTHON:
        raise SystemExit('Kernel points to a different interpreter. Reinstall it with the project-prefix command in README.md.')
    if not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535')
    environment = dict(os.environ)
    existing = environment.get('JUPYTER_PATH')
    environment['JUPYTER_PATH'] = str(PROJECT_DATA) + (os.pathsep + existing if existing else '')
    # These paths belong to this project; no ~/.jupyter, kernelspec, or shell config is written.
    print('Project interpreter:', PROJECT_PYTHON, flush=True)
    print('Project kernel:', KERNEL.parent, flush=True)
    print('Server root:', ROOT, flush=True)
    print('Initial notebook:', HERE / '00_reconstruction_map.ipynb', flush=True)
    if args.check:
        return
    command = [str(PROJECT_PYTHON), '-m', 'jupyterlab', '--ServerApp.ip=127.0.0.1',
               '--ServerApp.root_dir=' + str(ROOT), '--ServerApp.port=' + str(args.port),
               '--ServerApp.default_url=/lab/tree/documents/03_transformer/notebooks/00_reconstruction_map.ipynb']
    if args.no_browser:
        command.append('--no-browser')
    os.execve(str(PROJECT_PYTHON), command, environment)


if __name__ == '__main__':
    main()
