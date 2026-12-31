"""
bench_optimizations.py -- measure each standard training fix on the Chapter 19 GPT (Chapter 32.2, 32.8-32.11).

    python code/nvidia/bench_optimizations.py sweep  --config 1.1M --batches 8,16,32,64,128,256,512
    python code/nvidia/bench_optimizations.py sweep  --config 10M  --batches 8,16,32,64,128
    python code/nvidia/bench_optimizations.py fixes  --config 10M          # fp32 / bf16 / fused / foreach / sdpa / compile
    python code/nvidia/bench_optimizations.py data   --config 10M          # pageable / pinned+non_blocking / on-device
    python code/nvidia/bench_optimizations.py sync   --config 1.1M         # .item() every step / every 50 / never
    python code/nvidia/bench_optimizations.py graphs --config 1.1M         # eager / compile / reduce-overhead / CUDAGraph

Each variant times `--steps` steps after `--warmup` untimed ones (torch.cuda.synchronize before and after).
MFU = achieved TFLOPS / --peak (default 82.87, the bf16 4096^3 matmul measured by train_gpu.py --bench-matmul
on the Spark; fp32 rows use --peak-fp32 19.32). Works on CPU (--device cpu) with the GPU-only variants skipped.
"""

import argparse
import time

import torch

from ch32_common import (PRESETS, add_model_args, autocast_ctx, build, flops_per_token, get_batch_cpu,
                         get_batch_device, get_batch_pinned, make_opt, resolve_device, sync, time_steps,
                         train_step, use_sdpa)


def report(name, ms, tokens, fpt, peak):
    tps = tokens / ms * 1e3
    tf = tps * fpt / 1e12
    print(f"  {name:48s} {ms:9.2f} ms/step {tps:11,.0f} tok/s {tf:7.2f} TFLOPS  MFU {100 * tf / peak:5.1f}%")
    return ms


def make_runner(model, opt, ctx, train_dev, T, B, device, clip=1.0, loader="device"):
    """A zero-argument step function: draws a batch, runs train_step."""
    g = torch.Generator(device=device if loader == "device" else "cpu").manual_seed(0)

    def step():
        if loader == "device":
            x, y = get_batch_device(train_dev, T, B, generator=g)
        elif loader == "pinned":
            x, y = get_batch_pinned(train_dev, T, B, device, generator=g)
        else:
            x, y = get_batch_cpu(train_dev, T, B, generator=g)
            x, y = x.to(device), y.to(device)
        return train_step(model, opt, x, y, ctx, clip)
    return step


def cmd_sweep(args, device):
    print(f"config {args.config} on {device}: tok/s vs batch (T={PRESETS[args.config]['block']}, "
          f"{'fp32' if args.no_bf16 else 'bf16 autocast'}, eager, AdamW default)")
    for b in [int(s) for s in args.batches.split(",")]:
        args.batch = b
        model, train, cfg, preset = build(args, device)
        T = preset["block"]
        opt = make_opt(model)
        ctx = autocast_ctx(device, bf16=not args.no_bf16)
        step = make_runner(model, opt, ctx, train.to(device), T, b, device)
        fpt = flops_per_token(model, cfg, T)
        try:
            ms = time_steps(step, args.steps, args.warmup, device)
        except torch.OutOfMemoryError:
            print(f"  batch {b:4d}: OOM")
            break
        report(f"batch {b:4d} ({b * T:7,d} tokens)", ms, b * T, fpt, args.peak_fp32 if args.no_bf16 else args.peak)
        del model, opt, step
        if device == "cuda":
            torch.cuda.empty_cache()


def cmd_fixes(args, device):
    B = args.batch or PRESETS[args.config]["batch"]
    T = PRESETS[args.config]["block"]
    print(f"config {args.config} on {device}: B={B}, T={T}, {B * T:,} tokens/step; {args.steps} timed steps")
    variants = [
        ("fp32, AdamW default", dict(bf16=False)),
        ("bf16 autocast (baseline)", dict(bf16=True)),
        ("bf16 + AdamW(foreach=False)", dict(bf16=True, opt=dict(foreach=False))),
        ("bf16 + AdamW(fused=True)", dict(bf16=True, opt=dict(fused=True))),
        ("bf16 + fused + SDPA attention", dict(bf16=True, opt=dict(fused=True), sdpa=True)),
        ("bf16 + fused + SDPA + compile", dict(bf16=True, opt=dict(fused=True), sdpa=True, compile="default")),
    ]
    if args.max_autotune:
        variants.append(("... + compile(max-autotune)", dict(bf16=True, opt=dict(fused=True), sdpa=True,
                                                             compile="max-autotune")))
    base = None
    for name, v in variants:
        opt_kw = dict(v.get("opt", {}))
        if device != "cuda":
            opt_kw.pop("fused", None)                                   # fused AdamW is a CUDA kernel
        args.batch = B
        model, train, cfg, preset = build(args, device)
        if v.get("sdpa"):
            use_sdpa(model)
        opt = make_opt(model, **opt_kw)
        ctx = autocast_ctx(device, bf16=v["bf16"])
        fpt = flops_per_token(model, cfg, T)
        if v.get("compile"):
            model_c = torch.compile(model, mode=None if v["compile"] == "default" else v["compile"])
            step = make_runner(model_c, opt, ctx, train.to(device), T, B, device)
            t0 = time.perf_counter()
            step()
            sync(device)
            print(f"  [{name}] first step incl. compile: {time.perf_counter() - t0:.1f} s")
        else:
            step = make_runner(model, opt, ctx, train.to(device), T, B, device)
        ms = time_steps(step, args.steps, args.warmup, device)
        peak = args.peak_fp32 if not v["bf16"] else args.peak
        report(name, ms, B * T, fpt, peak)
        base = base or ms
        del model, opt, step
        if device == "cuda":
            torch.cuda.empty_cache()
            torch._dynamo.reset()


def cmd_data(args, device):
    B = args.batch or PRESETS[args.config]["batch"]
    T = PRESETS[args.config]["block"]
    args.batch = B
    model, train, cfg, preset = build(args, device)
    opt = make_opt(model, **({"fused": True} if device == "cuda" else {}))
    ctx = autocast_ctx(device, bf16=not args.no_bf16)
    fpt = flops_per_token(model, cfg, T)
    print(f"config {args.config} on {device}: B={B}, T={T}; data path for an in-memory token tensor "
          f"(train = {len(train):,} int64 tokens)")
    for loader, data in (("cpu stack + .to(device) (Chapter 19)", train),
                         ("pinned + non_blocking=True", train),
                         ("token tensor on device, one gather", train.to(device))):
        key = "cpu" if loader.startswith("cpu") else "pinned" if loader.startswith("pinned") else "device"
        if key == "pinned" and device != "cuda":
            continue
        step = make_runner(model, opt, ctx, data, T, B, device, loader=key)
        ms = time_steps(step, args.steps, args.warmup, device)
        report(loader, ms, B * T, fpt, args.peak)
    # the data step alone, for scale
    g = torch.Generator().manual_seed(0)
    t0 = time.perf_counter()
    for _ in range(args.steps):
        x, y = get_batch_cpu(train, T, B, generator=g)
        x, y = x.to(device), y.to(device)
    sync(device)
    print(f"  get_batch_cpu + .to({device}) alone: {(time.perf_counter() - t0) / args.steps * 1e3:.2f} ms")


def cmd_sync(args, device):
    B = args.batch or PRESETS[args.config]["batch"]
    T = PRESETS[args.config]["block"]
    args.batch = B
    model, train, cfg, preset = build(args, device)
    opt = make_opt(model, **({"fused": True} if device == "cuda" else {}))
    ctx = autocast_ctx(device, bf16=not args.no_bf16)
    fpt = flops_per_token(model, cfg, T)
    train_dev = train.to(device)
    print(f"config {args.config} on {device}: B={B}, T={T}; host syncs in the loop ({args.steps} steps)")
    for name, every in (("loss.item() every step (Chapter 19 loop)", 1), ("loss.item() every 50 steps", 50),
                        ("never (keep loss on device, log a running sum)", 0)):
        g = torch.Generator(device=device).manual_seed(0)
        running = torch.zeros((), device=device)
        counter = [0]

        def step():
            x, y = get_batch_device(train_dev, T, B, generator=g)
            loss = train_step(model, opt, x, y, ctx)
            counter[0] += 1
            if every and counter[0] % every == 0:
                _ = loss.item()                                             # host sync
            else:
                running.add_(loss)                                          # stays on device
        ms = time_steps(step, args.steps, args.warmup, device)
        report(name, ms, B * T, fpt, args.peak)


def cmd_optimizer(args, device):
    """opt.step() alone: the for-loop, foreach (default on CUDA) and fused AdamW implementations."""
    model, train, cfg, preset = build(args, device)
    n = model.num_params()
    for p in model.parameters():
        p.grad = torch.randn_like(p) * 1e-3
    print(f"config {args.config} on {device}: AdamW step alone over {n:,} parameters ({args.steps} timed steps)")
    for name, kw in (("AdamW(foreach=False): one kernel per tensor per op", dict(foreach=False)),
                     ("AdamW(foreach=True): default on CUDA", dict(foreach=True)),
                     ("AdamW(fused=True)", dict(fused=True))):
        if device != "cuda" and kw.get("fused"):
            continue
        opt = make_opt(model, **kw)
        ms = time_steps(opt.step, args.steps, args.warmup, device)
        print(f"  {name:52s} {ms:8.3f} ms/step  {16 * n / ms / 1e6:7.1f} GB/s of state traffic (16 B/param read+write)")


def cmd_graphs(args, device):
    if device != "cuda":
        print("graphs: needs CUDA (torch.cuda.CUDAGraph); skipping")
        return
    B = args.batch or PRESETS[args.config]["batch"]
    T = PRESETS[args.config]["block"]
    args.batch = B
    print(f"config {args.config}: B={B}, T={T}, {B * T:,} tokens/step; {args.steps} timed steps")
    results = {}

    def fresh(**opt_kw):
        model, train, cfg, preset = build(args, device)
        return model, train.to(device), cfg, make_opt(model, **opt_kw)

    # 1. eager
    model, train_dev, cfg, opt = fresh(fused=True)
    fpt = flops_per_token(model, cfg, T)
    ctx = autocast_ctx(device, bf16=not args.no_bf16)
    step = make_runner(model, opt, ctx, train_dev, T, B, device)
    results["eager (bf16, fused AdamW)"] = report("eager (bf16, fused AdamW)", time_steps(step, args.steps, args.warmup, device), B * T, fpt, args.peak)

    # 2./3. torch.compile of the model, default and reduce-overhead (CUDA graphs under the hood)
    for mode in ("default", "reduce-overhead"):
        model, train_dev, cfg, opt = fresh(fused=True)
        model_c = torch.compile(model, mode=None if mode == "default" else mode)
        step = make_runner(model_c, opt, ctx, train_dev, T, B, device)
        t0 = time.perf_counter(); step(); sync(device)
        print(f"  [compile mode={mode}] first step incl. compile: {time.perf_counter() - t0:.1f} s")
        name = f"torch.compile(model, mode={mode})"
        results[name] = report(name, time_steps(step, args.steps, args.warmup, device), B * T, fpt, args.peak)
        torch._dynamo.reset()

    # 4. the whole step captured by hand in a CUDA graph (PyTorch CUDA semantics notes, "whole-network capture")
    model, train_dev, cfg, opt = fresh(fused=True, capturable=True, lr=torch.tensor(1e-3, device=device))
    lr_t = opt.param_groups[0]["lr"]
    for gr in opt.param_groups:
        gr["lr"] = lr_t                                                      # one shared lr tensor
    g = torch.Generator(device=device).manual_seed(0)
    static_x, static_y = get_batch_device(train_dev, T, B, generator=g)      # fixed addresses
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):                                               # warm-up on a side stream
        for _ in range(3):
            train_step(model, opt, static_x, static_y, ctx)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=True)
    t0 = time.perf_counter()
    with torch.cuda.graph(graph):
        static_loss = train_step(model, opt, static_x, static_y, ctx)
    sync(device)
    print(f"  [CUDAGraph] capture of forward+loss+backward+clip+AdamW: {time.perf_counter() - t0:.2f} s")

    def step():
        x, y = get_batch_device(train_dev, T, B, generator=g)
        static_x.copy_(x); static_y.copy_(y)                                 # new data, same addresses
        graph.replay()
    name = "torch.cuda.CUDAGraph (whole step)"
    results[name] = report(name, time_steps(step, args.steps, args.warmup, device), B * T, fpt, args.peak)
    print(f"  (loss after replays: {static_loss.item():.3f}; lr tensor {lr_t.item():.1e} can be .fill_()'d between replays)")
    base = results["eager (bf16, fused AdamW)"]
    print("  speedups vs eager: " + ", ".join(f"{k.split('(')[0].strip()} {base / v:.2f}x" for k, v in results.items()))


def main():
    ap = add_model_args(argparse.ArgumentParser())
    ap.add_argument("what", choices=["sweep", "fixes", "data", "sync", "optimizer", "graphs"])
    ap.add_argument("--batches", default="8,16,32,64,128")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--peak", type=float, default=82.87, help="bf16 matmul TFLOPS (train_gpu.py --bench-matmul)")
    ap.add_argument("--peak-fp32", type=float, default=19.32)
    ap.add_argument("--max-autotune", action="store_true")
    args = ap.parse_args()
    device = resolve_device(args.device)
    if device == "cuda":
        print(f"cuda: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
    {"sweep": cmd_sweep, "fixes": cmd_fixes, "data": cmd_data, "sync": cmd_sync, "optimizer": cmd_optimizer,
     "graphs": cmd_graphs}[args.what](args, device)


if __name__ == "__main__":
    main()
