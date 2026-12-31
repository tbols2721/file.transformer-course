#!/usr/bin/env bash
# First-hour rebuild orchestrator. No sudo; reviewed host dotfiles only with
# --dotfiles. --bootstrap explicitly allows setup_spark.sh to install packages.
# Writes go to work/chapters/ch28b/ (your lesson folder); RUNS_DIR=DIR (relative
# to the repo root) redirects them. The author's recorded runs wrote runs/28b.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"
runs=$(realpath -m -- "${RUNS_DIR:-$root/work/chapters/ch28b}")
dry=0; bootstrap=0; dotfiles=0
while (($#)); do
    case "$1" in --dry-run) dry=1;; --bootstrap) bootstrap=1;; --dotfiles) dotfiles=1;; *) echo "Unknown option: $1" >&2; exit 2;; esac
    shift
done
run() { printf '+ '; printf '%q ' "$@"; printf '\n'; if ((dry == 0)); then "$@"; fi; }
# Everything downloaded/written by optional bootstrap remains in this repo.
export UV_CACHE_DIR="$runs/uv-cache"
export UV_PYTHON_INSTALL_DIR="$runs/python"
export TMPDIR="$runs/tmp"
export PATH="$runs/uv-bin:/snap/bin:$HOME/.local/bin:$PATH"
export JUPYTER_PATH="$runs/kernel-prefix/share/jupyter${JUPYTER_PATH:+:$JUPYTER_PATH}"
export JUPYTER_DATA_DIR="$runs/jupyter-data"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
if ((dotfiles)); then
    if ((dry)); then bash code/nvidia/dotfiles/install_dotfiles.sh --dry-run
    else bash code/nvidia/dotfiles/install_dotfiles.sh; fi
fi
if ((bootstrap)); then
    # Fresh-image fallback: pinned official installer, confined to $runs.
    if ! command -v uv >/dev/null 2>&1; then
        run mkdir -p "$runs/downloads" "$TMPDIR"
        run curl --fail --location --silent --show-error \
            https://astral.sh/uv/0.12.21/install.sh \
            --output "$runs/downloads/uv-install.sh"
        run env UV_UNMANAGED_INSTALL="$runs/uv-bin" \
            sh "$runs/downloads/uv-install.sh"
    fi
    # setup_spark verifies CUDA at its end, so the whole bootstrap is locked.
    run flock "$root/.gpu.lock" timeout 600 bash code/nvidia/setup_spark.sh --torch 2.14.1
fi
if [[ ! -x .venv/bin/python ]]; then
    echo 'No .venv: use --bootstrap after reviewing setup_spark.sh; install uv manually if absent.' >&2
    ((dry)) && { echo 'Preview: register venv kernel, inspect network, run setup tests after bootstrap.'; exit 0; }
    exit 1
fi
run .venv/bin/python code/nvidia/print_env.py
if .venv/bin/python -c 'import ipykernel' >/dev/null 2>&1; then
    run .venv/bin/python -m ipykernel install --prefix "$runs/kernel-prefix" --name spark-tutorial --display-name 'Spark tutorial (Python 3.12)'
else echo 'ipykernel absent: uv pip install --python .venv/bin/python ipykernel jupyterlab (after review)'; fi
# Inspect network and list existing helper-owned tunnels; never open/close them.
run bash code/nvidia/net_check.sh
run bash code/nvidia/tunnel.sh list
run .venv/bin/python -m pytest code/nvidia/test_workstation_setup.py -q
printf 'First-hour checks finished; services are deliberately installed separately.\n'
