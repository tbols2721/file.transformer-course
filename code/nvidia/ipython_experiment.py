# %% Run these cells in the Chapter 29 'tutorial' kernel, from the repo root.
import sys
from pathlib import Path
import json
import torch
import matplotlib.pyplot as plt

root = Path.cwd()
sys.path.insert(0, str(root / 'code'))
sys.path.insert(0, str(root / 'code/lab_gpt'))
from nvidia.experiment import ExperimentConfig
from nvidia.run_experiment import train
from lab_gpt.my_gpt import GPT, GPTConfig

ip = get_ipython()
ip.run_line_magic('load_ext', 'autoreload')
ip.run_line_magic('autoreload', '2')
# %% Exactly the same configuration as the script and shell demonstrations.
ip.run_line_magic('time', "run = train(ExperimentConfig(name=globals().get('run_name', 'ipython-300'), device='cuda', bf16=True))")
# %% Load numerical records, rather than scrape terminal formatting.
rows = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
plt.plot([r['step'] for r in rows], [r['val_loss'] for r in rows])
plt.xlabel('Optimizer step'); plt.ylabel('Validation cross-entropy')
figure = run.parent / 'ipython_loss.png'                        # beside the run folder, whatever root holds it
plt.savefig(figure)
print('saved', figure.relative_to(root).as_posix() if figure.is_relative_to(root) else figure)
# %% Inspect shapes without retaining a training computation graph.
small = GPT(GPTConfig(vocab_size=104, d_model=16, n_layers=1, n_heads=2,
                      n_kv_heads=1, d_ff=32, max_seq_len=8))
x = torch.zeros(2, 8, dtype=torch.long)                         # (B,T)
with torch.no_grad():
    logits = small(x)                                         # (B,T,V)
print('input', tuple(x.shape), 'logits', tuple(logits.shape), 'dtype', logits.dtype)
ip.run_line_magic('timeit', '-n 10 -r 3 small(x)')
# %% A referenced CUDA tensor survives empty_cache(). Delete it first.
print('allocated before', torch.cuda.memory_allocated())
probe = torch.empty(1024, device='cuda')                        # (1024,)
print('allocated live', torch.cuda.memory_allocated())
torch.cuda.empty_cache()
print('allocated after empty_cache with live reference', torch.cuda.memory_allocated())
del probe
import gc
gc.collect()
torch.cuda.empty_cache()
print('allocated after del', torch.cuda.memory_allocated())
