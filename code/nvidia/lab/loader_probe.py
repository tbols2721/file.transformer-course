# Provenance: from the author's Spark run directory,
# ~/file.transformer/runs/28b/loader_probe.py (2026-10-06 13:33 CDT,
# sha256 76dc5e4e...61dd60b8), for Chapter 28b §28b.6; unchanged below this header.
# Run from the repository root on the Spark: .venv/bin/python code/nvidia/lab/loader_probe.py
# Uses the GPU for a moment (CUDA init only); writes no files.
from pathlib import Path
import torch
torch.cuda.init()
print('torch', torch.__version__, 'runtime', torch.version.cuda)
libs = {line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
        if any(x in line for x in ('libcuda.so','libcudart.so','libcublas.so','libcublasLt.so'))}
print('\n'.join(sorted(libs)))
