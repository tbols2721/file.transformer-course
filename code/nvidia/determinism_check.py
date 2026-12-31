"""
determinism_check.py -- are two identical GPU runs bit-identical? (Chapter 29.8)

    python code/nvidia/determinism_check.py                   # default CUDA kernels
    python code/nvidia/determinism_check.py --deterministic   # torch.use_deterministic_algorithms(True)
                                                              #   + CUBLAS_WORKSPACE_CONFIG=:4096:8

Two experiments, each run twice from the same seed, comparing the results bit for bit:
  A. scatter_add_: 2,000,000 random fp32 values summed into 64 bins. On the GPU the default
     kernel uses atomic adds, so the summation ORDER depends on thread timing, and fp32 addition
     is not associative (Chapter 18.9): the bins can differ in the last bits between runs.
  B. 30 training steps of the Chapter 19 lab GPT (fp32, batch 8, T=64): same seed, same data,
     final loss compared bit for bit.
The script prints 'identical' or 'DIFFER' for each, and the slowdown of the deterministic mode.
Runs on the CPU too (where both are identical), so it is testable without a GPU.
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Must happen before CUDA is initialized: cuBLAS reads this variable when it creates its handle.
ap = argparse.ArgumentParser()
ap.add_argument("--deterministic", action="store_true")
ap.add_argument("--device", default="auto")
ap.add_argument("--steps", type=int, default=30)
args = ap.parse_args()
if args.deterministic:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch                                            # noqa: E402
import torch.nn.functional as F                         # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lab_gpt"))
from my_gpt import GPT, GPTConfig                       # noqa: E402

if args.device == "auto":
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
if args.deterministic:
    torch.use_deterministic_algorithms(True)            # error (not silent) on ops with no deterministic kernel
    torch.backends.cudnn.benchmark = False              # cuDNN must not pick kernels by timing
print(f"device: {args.device}  deterministic: {args.deterministic}  "
      f"CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG', '(unset)')}")


def experiment_a(seed=0):
    """Sum 2M random values into 64 bins with scatter_add_ -> (64,) fp32."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    vals = torch.randn(2_000_000, generator=g).to(args.device)            # (N,)
    idx = torch.randint(0, 64, (2_000_000,), generator=g).to(args.device)  # (N,) bin of each value
    out = torch.zeros(64, device=args.device)                             # (64,)
    out.scatter_add_(0, idx, vals)
    return out.cpu()


def experiment_b(seed=0):
    """30 fp32 training steps of a tiny lab GPT on random tokens -> final loss (python float)."""
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=64, max_seq_len=64, d_model=128, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=352)
    model = GPT(cfg).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    g = torch.Generator(device="cpu").manual_seed(seed)
    loss = None
    for _ in range(args.steps):
        x = torch.randint(0, 64, (8, 65), generator=g).to(args.device)   # (B, T+1)
        logits = model(x[:, :-1])                                         # (B, T, V)
        loss = F.cross_entropy(logits.reshape(-1, 64), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return loss.item()


def timed(fn):
    if args.device == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    if args.device == "cuda":
        torch.cuda.synchronize()
    return out, time.perf_counter() - t


a1, _ = timed(experiment_a)
a2, ta = timed(experiment_a)
same_a = torch.equal(a1, a2)
print(f"A scatter_add_ (2M values -> 64 bins): run1 == run2 bitwise: {'identical' if same_a else 'DIFFER'}   "
      f"max |diff| = {(a1 - a2).abs().max().item():.3e}   ({ta * 1e3:.1f} ms)")

b1, _ = timed(experiment_b)
b2, tb = timed(experiment_b)
same_b = b1 == b2
print(f"B lab GPT, {args.steps} fp32 steps, same seed: final loss run1 {b1!r} run2 {b2!r}: "
      f"{'identical' if same_b else 'DIFFER'}   ({tb:.2f} s)")
