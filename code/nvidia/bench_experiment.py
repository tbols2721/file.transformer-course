"""Bounded memory probe and synchronized training-step timing on the lab GPT.

The script writes no files itself. torch.compile keeps its cache where
TORCHINDUCTOR_CACHE_DIR points; the last line prints that folder.
"""
import argparse
import contextlib
import gc
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code/lab_gpt'))
from my_gpt import GPT, GPTConfig
from train_gpt import make_optimizer


def measure(batch, bf16=False, compile_model=False, reps=20):
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=104, d_model=64, n_layers=2, n_heads=4,
                    n_kv_heads=2, d_ff=176, max_seq_len=64)
    raw = GPT(cfg).cuda()
    model = torch.compile(raw) if compile_model else raw
    opt = make_optimizer(raw, 0.001, 0.1)
    x = torch.randint(0, 104, (batch, 64), device='cuda')        # (B,T)
    y = torch.randint(0, 104, (batch, 64), device='cuda')        # (B,T)
    ctx = torch.autocast('cuda', dtype=torch.bfloat16) if bf16 else contextlib.nullcontext()
    def step():
        opt.zero_grad(set_to_none=True)
        with ctx:
            z = model(x)                                      # (B,T,V)
            loss = F.cross_entropy(z.float().flatten(0, 1), y.flatten())
        loss.backward(); opt.step()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    warmup = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(reps):
        step()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / reps
    tps = batch * 64 / dt
    fpt = 6 * raw.num_params() + 12 * 2 * 64 * 64
    peak = torch.cuda.max_memory_allocated() / 2**20
    print(f'B={batch} bf16={bf16} compile={compile_model} warmup_s={warmup:.3f} ms={dt*1000:.3f} '
          f'tok/s={tps:.0f} peak_MiB={peak:.2f} achieved_TFLOPS={tps*fpt/1e12:.4f} '
          f'MFU_vs_Ch28_98={100*tps*fpt/(98e12):.4f}%', flush=True)
    del model, raw, opt, x, y
    gc.collect(); torch.cuda.empty_cache()


def cache_note():
    """Say where the compile cache really is (the old line named runs/36 whatever the environment said)."""
    cache = os.environ.get('TORCHINDUCTOR_CACHE_DIR')
    if cache:
        return f'compile cache: {cache}'
    return 'compile cache: torch default folder (set TORCHINDUCTOR_CACHE_DIR to keep it in your lesson folder)'


def main():
    print('bounded batch search: upper bound 128; never search all unified RAM', flush=True)
    for batch in (8, 16, 32, 64, 128):
        free, total = torch.cuda.mem_get_info()
        if free < 4 * 2**30:
            print('stop: preserve 4 GiB free headroom'); break
        try:
            measure(batch, bf16=True, reps=3)
        except torch.cuda.OutOfMemoryError:
            gc.collect(); torch.cuda.empty_cache()
            print(f'OOM at B={batch}; reduce to last successful batch'); break
    print('fixed-shape timing B=32: eager fp32, eager bf16, inductor bf16', flush=True)
    measure(32)
    measure(32, bf16=True)
    measure(32, bf16=True, compile_model=True)
    print(cache_note(), flush=True)


if __name__ == '__main__':
    main()
