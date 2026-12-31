"""
train_gpu.py -- device-agnostic, multi-process (DDP / FSDP) training of the Chapter 19 GPT.

One process (CPU or GPU):
    OMP_NUM_THREADS=4 python code/train_gpu.py --device cpu  --steps 50
    python code/train_gpu.py --device cuda --steps 2000 --d-model 384 --layers 6 --heads 6 --kv-heads 2 \\
        --d-ff 1024 --block 512 --batch 32            # bf16 autocast is on by default on cuda

Several processes (data parallel; one process per GPU on a GPU box, gloo on CPU):
    OMP_NUM_THREADS=4 torchrun --standalone --nproc_per_node=2 code/train_gpu.py --device cpu --steps 50
    torchrun --standalone --nproc_per_node=8 code/train_gpu.py --device cuda ...
    ... --fsdp                                        # shard parameters/grads/optimizer (ZeRO-3 style) instead of DDP

--device auto (the default) picks cuda when torch.cuda.is_available(), else cpu; on cuda it prints
torch.cuda.get_device_properties(0) and turns on bf16 autocast (--bf16 off to disable).

Utilities:
    python code/train_gpu.py --bench-matmul                   # achieved fp32 / bf16 matmul TFLOPS on the device
    torchrun --standalone --nproc_per_node=2 code/train_gpu.py --device cpu --steps 1 --dump-grad g2.pt
    python code/train_gpu.py --device cpu --steps 1 --batch 16 --dump-grad g1.pt   # same effective batch

Data sharding: for global step s every rank draws the SAME world*batch window starts from a generator seeded
with (seed, s) and keeps its own slice, so "2 ranks x batch B" sees exactly the windows that "1 rank x batch 2B"
sees, in the same order. The all-reduced DDP gradient therefore equals the single-process big-batch gradient.
"""

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lab_gpt"))
from my_gpt import GPT, GPTConfig  # noqa: E402
from train_gpt import CharTokenizer, DEFAULT_TXT, load_text, lr_at, make_optimizer, split_data  # noqa: E402


# ---- process group -----------------------------------------------------------
def setup_distributed(device):
    """Returns (rank, world, local_rank, is_distributed). torchrun sets RANK/WORLD_SIZE/LOCAL_RANK."""
    if "RANK" not in os.environ:
        return 0, 1, 0, False
    backend = "nccl" if device == "cuda" else "gloo"
    dist.init_process_group(backend=backend)
    rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ.get("LOCAL_RANK", 0))
    if device == "cuda":
        torch.cuda.set_device(local)                                  # one GPU per process
    return rank, world, local, True


def all_reduce_mean(x, world):
    if world > 1:
        device = torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl" else "cpu"
        t = torch.tensor([x], dtype=torch.float64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return t.item() / world
    return x


# ---- data sharding -----------------------------------------------------------
def get_sharded_batch(data, block, batch, step, seed, rank, world):
    """Rank r gets windows [r*batch, (r+1)*batch) of the world*batch windows drawn for this step."""
    g = torch.Generator().manual_seed(seed * 1_000_003 + step)
    ix = torch.randint(len(data) - block, (world * batch,), generator=g)   # (world*B,) the global batch
    ix = ix[rank * batch:(rank + 1) * batch]                                   # (B,) this rank's shard
    x = torch.stack([data[i:i + block] for i in ix])                           # (B, T)
    y = torch.stack([data[i + 1:i + block + 1] for i in ix])                   # (B, T)
    return x, y


# ---- matmul benchmark (run this first on a new machine) ----------------------
def bench_matmul(device, n=4096, reps=10):
    for dtype in (torch.float32, torch.bfloat16):
        a = torch.randn(n, n, device=device, dtype=dtype)
        b = torch.randn(n, n, device=device, dtype=dtype)
        for _ in range(3):
            a @ b
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            a @ b
        if device == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / reps
        print(f"{device} {str(dtype):15s} {n}^3 matmul: {dt * 1e3:8.2f} ms = {2 * n ** 3 / dt / 1e12:8.2f} TFLOPS")


# ---- training ----------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                    help="auto (default) = cuda if torch.cuda.is_available() else cpu")
    ap.add_argument("--data", default=str(DEFAULT_TXT))
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--batch", type=int, default=16, help="micro-batch PER PROCESS")
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--kv-heads", type=int, default=2)
    ap.add_argument("--d-ff", type=int, default=352)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bf16", default="auto", choices=["auto", "on", "off"], help="auto = on for cuda, off for cpu")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--fsdp", action="store_true", help="fully_shard (FSDP2) instead of DDP")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--log", default=None, help="write per-step losses (rank 0) to this JSON file")
    ap.add_argument("--out", default=None, help="checkpoint path (rank 0)")
    ap.add_argument("--dump-grad", default=None, help="run one step, save the (all-reduced) gradient, exit")
    ap.add_argument("--bench-matmul", action="store_true")
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.bench_matmul:
        bench_matmul(args.device, n=4096 if args.device == "cuda" else 2048)
        return

    rank, world, local_rank, distributed = setup_distributed(args.device)
    device = torch.device(args.device, local_rank) if args.device == "cuda" else torch.device("cpu")
    torch.manual_seed(args.seed)                                      # same init on every rank
    use_bf16 = args.bf16 == "on" or (args.bf16 == "auto" and args.device == "cuda")
    ctx = torch.autocast(args.device, dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    text = load_text(args.data)
    tok = CharTokenizer(sorted(set(text)))
    train, val = split_data(tok.encode(text))
    cfg = GPTConfig(vocab_size=tok.vocab_size, d_model=args.d_model, n_layers=args.layers, n_heads=args.heads,
                    n_kv_heads=args.kv_heads, d_ff=args.d_ff, max_seq_len=args.block)
    model = GPT(cfg).to(device)
    n_params = model.num_params()
    tokens_per_step = world * args.batch * args.block * args.accum
    if rank == 0:
        if args.device == "cuda":
            print(f"cuda: {torch.cuda.get_device_properties(device)}")        # name, total_memory, capability
        print(f"world {world}, device {device}, matmul dtype {'bfloat16 (autocast)' if use_bf16 else 'float32'}, "
              f"{'FSDP' if args.fsdp else 'DDP' if distributed else 'single process'}; "
              f"{n_params:,} params; {tokens_per_step:,} tokens/step "
              f"({world} ranks x {args.batch} x {args.block} x accum {args.accum})")

    if distributed and args.fsdp:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard
        # Name the mesh's device type. The default mesh picks cuda whenever a GPU is visible, even under
        # --device cpu, and then calls cuda.set_device(local_rank): rank 1 fails on a one-GPU machine.
        mesh = init_device_mesh(args.device, (world,))
        for block in model.blocks:
            fully_shard(block, mesh=mesh)                             # each block's params become sharded DTensors
        fully_shard(model, mesh=mesh)
        raw = model
    elif distributed:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(model, device_ids=[local_rank] if args.device == "cuda" else None)
        raw = model.module
    else:
        raw = model
    if args.compile:
        model = torch.compile(model)

    opt = make_optimizer(raw, args.lr, args.weight_decay)
    flops_per_token = 6 * n_params + 12 * cfg.n_layers * args.block * cfg.d_model
    log = []
    t0 = time.perf_counter()
    for step in range(args.steps):
        lr = lr_at(step, args.lr, args.min_lr, args.warmup, args.steps)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_sum = 0.0
        for micro in range(args.accum):
            x, y = get_sharded_batch(train, args.block, args.batch, step * args.accum + micro, args.seed, rank, world)
            x, y = x.to(device), y.to(device)
            with ctx:
                logits = model(x)                                     # (B, T, V)
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
            (loss / args.accum).backward()                            # DDP all-reduces grads inside backward
            loss_sum += loss.item() / args.accum
        if args.dump_grad:
            grads = {n: p.grad.detach().cpu().clone() for n, p in raw.named_parameters()}
            if args.fsdp:                                             # sharded DTensor -> full tensor
                grads = {n: g.full_tensor() if hasattr(g, "full_tensor") else g for n, g in grads.items()}
            if rank == 0:
                torch.save({"grads": grads, "loss": all_reduce_mean(loss_sum, world)}, args.dump_grad)
                print(f"saved all-reduced gradient of step 0 ({len(grads)} tensors) to {args.dump_grad}")
            else:
                all_reduce_mean(loss_sum, world)
            if distributed:
                dist.destroy_process_group()
            return
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)   # after accumulation + all-reduce
        opt.step()
        opt.zero_grad(set_to_none=True)
        mean_loss = all_reduce_mean(loss_sum, world)                  # for logging only
        if rank == 0:
            log.append({"step": step + 1, "loss": mean_loss, "lr": lr, "gnorm": float(gnorm)})
            if (step + 1) % args.log_every == 0 or step + 1 == args.steps:
                if args.device == "cuda":
                    torch.cuda.synchronize()
                el = time.perf_counter() - t0
                tps = tokens_per_step * (step + 1) / el
                print(f"step {step + 1:5d} loss {mean_loss:.4f} lr {lr:.2e} |g| {float(gnorm):6.3f} "
                      f"{el:6.1f}s {tps:9.0f} tok/s {tps * flops_per_token / 1e12:6.2f} TFLOPS achieved")
    if rank == 0:
        if args.log:
            Path(args.log).write_text(json.dumps(log))
        if args.out and not args.fsdp:
            torch.save({"config": vars(cfg), "model": raw.state_dict(), "chars": tok.chars}, args.out)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
