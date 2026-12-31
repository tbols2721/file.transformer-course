"""Shared deterministic fixtures; no downloads, no CUDA auto-selection."""
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import torch

CODE = Path(__file__).resolve().parents[2]
for path in (CODE, CODE / 'lab_gpt'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
from lab_gpt.my_gpt import GPT, GPTConfig
from data.loader import ShardLoader

def tiny(seed=0):
    torch.manual_seed(seed)
    return GPT(GPTConfig(vocab_size=16, d_model=16, n_layers=1,
                         n_heads=2, n_kv_heads=1, d_ff=32, max_seq_len=32)).cpu()

def bpe():
    spec = importlib.util.spec_from_file_location('ch60_bpe', CODE / '08_bpe_from_scratch.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BPETokenizer().train('abc cab abc\n\t ', 24)

def shards(root, lengths=(9, 7), block=3, batch=8, seed=0):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    files = []
    for i, n in enumerate(lengths):
        data = np.arange(i * 100, i * 100 + n, dtype='<u2')  # (N,)
        p = root / f'{i}.bin'
        data.tofile(p)
        files.append({'name': p.name, 'bytes': p.stat().st_size})
    p = root / 'index.json'
    p.write_text(json.dumps({'dtype': '<u2', 'files': files}))
    return ShardLoader(p, block=block, batch=batch, seed=seed)
