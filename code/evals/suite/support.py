"""Small fixtures and explicit paths, shared by measurements and assertions."""
from pathlib import Path
import sys
import hashlib
import json
import torch

ROOT = Path(__file__).resolve().parents[3]
CODE = ROOT / 'code'
for p in (CODE, CODE/'lab_gpt', CODE/'wmt14', CODE/'evals'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from lab_gpt.my_gpt import GPT, GPTConfig
from transformer import Transformer, TransformerConfig


def gpt(seed=0, device='cpu'):
    torch.manual_seed(seed)
    return GPT(GPTConfig(vocab_size=16, d_model=32, n_layers=2, n_heads=4,
                         n_kv_heads=2, d_ff=64, max_seq_len=64)).to(device)


def translation(seed=0, device='cpu'):
    torch.manual_seed(seed)
    return Transformer(TransformerConfig(src_vocab=16, tgt_vocab=16, d_model=32,
        n_layers=1, n_heads=4, d_ff=64, dropout=0, max_len=32)).to(device)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
