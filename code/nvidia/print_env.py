#!/usr/bin/env python3
"""Allowlisted workstation environment reference; credentials are never printed."""
import argparse
import json
import os
from urllib.parse import urlsplit

# NAME|purpose|recommendation|scope|chapter
SPEC = '''PATH|Executable search order|cuda/bin + ~/.local/bin + /snap/bin; keep inherited paths|profile/launcher|27.2
CUDA_HOME|Extension build toolkit root|/usr/local/cuda|profile/launcher|29.2
CUDA_PATH|Alternate toolkit-root spelling|unset; CUDA_HOME sufficient here|per-build|29.2
LD_LIBRARY_PATH|Loader override directories|unset for pip torch|per-command only|29.9
CUDA_VISIBLE_DEVICES|Select/reorder physical GPUs|unset; 0 for an isolated one-GPU run|run|36.7
CUDA_LAUNCH_BLOCKING|Synchronize CUDA calls for error locations|unset; 1 only to debug|run|31
CUDA_DEVICE_ORDER|Device enumeration order|unset; PCI_BUS_ID on multi-GPU machines|run|36.7
CUBLAS_WORKSPACE_CONFIG|Deterministic cuBLAS workspace|unset; :4096:8 for deterministic runs|run|29.8
PYTORCH_ALLOC_CONF|Current allocator tuning variable|unset; test expandable_segments:True|run|31/32
PYTORCH_CUDA_ALLOC_CONF|Backward-compatible allocator alias|unset; use current name above|run|31/32
TORCH_CUDNN_V8_API_LRU_CACHE_LIMIT|Bound cuDNN execution-plan cache|unset; default 10000 plans; tune if measured|run|32
TORCH_LOGS|Select torch compiler/runtime log categories|unset; +dynamo when diagnosing|run|32
TORCH_COMPILE_DEBUG|Write compiler debug artefacts|unset; 1 only while diagnosing|run|32
TORCHINDUCTOR_CACHE_DIR|Compiler output cache|default temporary cache or large writable cache|.envrc|32
TRITON_CACHE_DIR|Triton compiled-kernel cache|default ~/.triton/cache; optional relocation|.envrc|31/32
TORCH_DISTRIBUTED_DEBUG|Distributed diagnostic level|unset; DETAIL when diagnosing|run|36.7
NCCL_DEBUG|Collective transport diagnostics|unset; INFO when diagnosing|run|36.7
NCCL_SOCKET_IFNAME|NCCL interface selection filter|unset; exact actual interface only if needed|run|27b.10
NCCL_IB_DISABLE|Disable RDMA transport|unset; 1 only for transport isolation|run|27b.10
NCCL_P2P_DISABLE|Disable intra-node peer transfers|unset; 1 only for transport isolation|run|36.7
MASTER_ADDR|Rendezvous address|torchrun sets; loopback for standalone|torchrun|36.7
MASTER_PORT|Rendezvous port|torchrun sets; unused private port for manual launch|torchrun|36.7
RANK|Global process index|torchrun sets; never global export|torchrun|36.7
WORLD_SIZE|Total distributed process count|torchrun sets|torchrun|36.7
LOCAL_RANK|Process GPU index on this node|torchrun sets|torchrun|36.7
OMP_NUM_THREADS|OpenMP CPU pool size|4 shared-host default; measure 4/10/20|.envrc/service|28b.13
MKL_NUM_THREADS|Intel MKL CPU pool size|unset on this Arm build|run|28b.13
TOKENIZERS_PARALLELISM|Rust tokenizer thread pools|false with forked workers|.envrc/service|29.8
PYTHONUNBUFFERED|Immediate stdout/stderr writes|1 for run logs|.envrc/service|27.6
PYTHONPATH|Additional import directories|unset; package or python -m|run only|29.8
PYTHONDONTWRITEBYTECODE|Suppress .pyc cache files|unset; 1 for read-only source mounts|run/container|30.9
PYTHONHASHSEED|Hash randomization seed|unset; fixed 0 in reproducibility experiments|run before Python|36.1
PYTHONFAULTHANDLER|Trace Python stacks on fatal signals|1 for training|.envrc/service|28b.13
PYTHONIOENCODING|Override Python stream encoding|unset; utf-8 if required by log consumer|run|28b.13
VIRTUAL_ENV|Activated environment location|activate sets; do not hand-export|activation|29.3
UV_CACHE_DIR|uv cache directory|default ~/.cache/uv or large disk|.envrc|29.5
UV_PYTHON|Requested Python interpreter/version|unset; pass --python 3.12|project/command|29.3
UV_INDEX_URL|Legacy primary uv package index|unset; explicit command/project index|command/project|29.4
UV_EXTRA_INDEX_URL|Legacy additional uv indexes|unset; explicit per-package sources preferred|command/project|29.4
PIP_INDEX_URL|pip primary package index|unset unless approved mirror|command|29.4
HF_HOME|Hub state root including tokens|default ~/.cache/huggingface|.envrc|29.8
HF_HUB_CACHE|Hub repository cache|default $HF_HOME/hub|.envrc|46.1
HF_TOKEN|Override cached Hub credential|on-demand; never in tracked files|secret file/process|46.1
HF_HUB_OFFLINE|Disable Hub HTTP calls|unset; 1 after prefetch|run|46.1
HF_HUB_ENABLE_HF_TRANSFER|Obsolete hf_transfer toggle|unset; deprecated with Xet backend|never new setup|46.1
TRANSFORMERS_VERBOSITY|Transformers logging level|default warning; info while diagnosing|run|46.4
HF_DATASETS_CACHE|Arrow/preprocessing dataset cache|default ~/.cache/huggingface/datasets|.envrc|46.2
WANDB_API_KEY|Experiment tracker credential|on-demand only|secret file/process|36.4
WANDB_MODE|Online/offline/disabled tracking|offline until online tracking is intended|run|36.4
TENSORBOARD_LOGDIR|Convention used by OUR launcher, not universal TB setting|pass --logdir runs instead|launcher|36.4
TENSORBOARD_PORT|Convention used by OUR launcher|pass --port 6006|launcher|36.4
JUPYTER_CONFIG_DIR|Jupyter configuration directory|default ~/.jupyter; demo in runs/28b|service|29.7
DOCKER_HOST|Docker daemon endpoint override|unset; use docker context|command|30.4
DOCKER_BUILDKIT|Select BuildKit for docker build|default enabled on modern Docker|build|30.10
NVIDIA_VISIBLE_DEVICES|Toolkit container GPU selection|all only in intended GPU container|Dockerfile/run|30.4
NVIDIA_DRIVER_CAPABILITIES|Driver libraries injected into container|compute,utility for ML|Dockerfile/run|30.4
TZ|Process time zone|America/Chicago interactively; UTC for shared logs|run/service|28b.13
LANG|Default locale|C.UTF-8 or installed en_US.UTF-8|profile|28b.13
LC_ALL|Override all locale categories|unset; C only for a specific text-processing command|command|28b.13
EDITOR|Default terminal editor|nano or vim by preference|profile|27.7
TMPDIR|Temporary-file root|unset (/tmp) or writable large disk|run/service|28b.5
XDG_CACHE_HOME|Desktop-style cache root|default ~/.cache; optional large disk|profile|28b.5'''
ROWS = [line.split('|') for line in SPEC.splitlines()]
SECRET = {'HF_TOKEN', 'WANDB_API_KEY'}

def current(name):
    value = os.environ.get(name)
    if value is None:
        return '<unset>'
    if name in SECRET:
        return '<set: redacted>'
    if name in {'DOCKER_HOST','UV_INDEX_URL','UV_EXTRA_INDEX_URL','PIP_INDEX_URL'}:
        try:
            u = urlsplit(value)
            if u.username or u.password or u.query or u.scheme == 'ssh':
                return '<set: endpoint redacted>'
        except ValueError:
            return '<set: invalid URL redacted>'
    return value.replace('\n', r'\n').replace('|', r'\|')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    rows = [dict(zip(('name','purpose','recommended','scope','chapter'), row), current=current(row[0])) for row in ROWS]
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print('| Variable | Current exported value | What it does | Recommended | Where | Teach |')
    print('|---|---|---|---|---|---|')
    for row in rows:
        print('| ' + ' | '.join(row[k] for k in ('name','current','purpose','recommended','scope','chapter')) + ' |')
    print('\nUnset is not zero: the consuming library applies its own default.')

if __name__ == '__main__':
    main()
