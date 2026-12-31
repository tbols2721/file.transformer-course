"""Chapter 36 adapter: preserve train_gpu.py, fix NCCL metrics and batch identity."""
import argparse
from pathlib import Path
import sys
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_gpu as trainer


def canonical_batch(data, block, batch, step, seed, rank, world, accum):
    update, micro = divmod(step, accum)
    g = torch.Generator().manual_seed(seed * 1_000_003 + update)
    starts = torch.randint(len(data) - block, (world * batch * accum,), generator=g) # (W*B*A,)
    offset = (micro * world + rank) * batch
    starts = starts[offset:offset + batch]                       # (B,)
    x = torch.stack([data[i:i + block] for i in starts])         # (B,T)
    y = torch.stack([data[i + 1:i + block + 1] for i in starts]) # (B,T)
    return x, y


def mean_loss(value, world):
    if world == 1:
        return value
    device = torch.device('cuda', torch.cuda.current_device()) if dist.get_backend() == 'nccl' else 'cpu'
    t = torch.tensor([value], dtype=torch.float64, device=device) # (1,)
    dist.all_reduce(t)
    return t.item() / world


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--accum', type=int, default=1)
    args, _ = ap.parse_known_args()
    trainer.all_reduce_mean = mean_loss
    trainer.get_sharded_batch = lambda data, block, batch, step, seed, rank, world: canonical_batch(
        data, block, batch, step, seed, rank, world, args.accum)
    trainer.main()


if __name__ == '__main__':
    main()
