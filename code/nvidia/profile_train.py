"""
profile_train.py -- torch.profiler around the Chapter 19 training step (Chapter 32.3-32.4).

    python code/nvidia/profile_train.py --config 1.1M --out runs/ch32/prof_1.1M
    python code/nvidia/profile_train.py --config 10M  --out runs/ch32/prof_10M
    python code/nvidia/profile_train.py --config 10M  --with-stack --row-limit 10     # attribute to Python lines
    python code/nvidia/profile_train.py --config 1.1M --device cpu                     # CPU fallback

Schedule: wait 1 step, warm up 2, record 3 (one trace file, `*.pt.trace.json`, in --out; open it in Perfetto
(https://ui.perfetto.dev) or chrome://tracing). Prints key_averages().table(sort_by=cuda_time_total) on CUDA
and sort_by=cpu_time_total on CPU, plus the per-phase totals of the record_function labels in train_step.
"""

import argparse
import os
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler

from ch32_common import (add_model_args, autocast_ctx, build, get_batch_cpu, make_opt, resolve_device,
                         train_step)


def main():
    ap = add_model_args(argparse.ArgumentParser())
    ap.add_argument("--out", default="work/chapters/ch32/prof", help="directory for the trace (created)")
    ap.add_argument("--wait", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--active", type=int, default=3)
    ap.add_argument("--row-limit", type=int, default=15)
    ap.add_argument("--with-stack", action="store_true", help="record Python stacks (slower, bigger trace)")
    ap.add_argument("--profile-memory", action="store_true")
    ap.add_argument("--sort-by", default=None, help="default: cuda_time_total on CUDA, cpu_time_total on CPU")
    ap.add_argument("--fused", action="store_true", help="AdamW(fused=True)")
    ap.add_argument("--sdpa", action="store_true", help="F.scaled_dot_product_attention instead of Step 3")
    args = ap.parse_args()
    device = resolve_device(args.device)
    torch.set_num_threads(min(4, os.cpu_count() or 4)) if device == "cpu" else None

    model, train, cfg, preset = build(args, device)
    if args.sdpa:
        from ch32_common import use_sdpa
        use_sdpa(model)
    opt = make_opt(model, **({"fused": True} if args.fused else {}))
    ctx = autocast_ctx(device, bf16=not args.no_bf16)
    B, T = preset["batch"], preset["block"]
    n_steps = args.wait + args.warmup + args.active
    print(f"device {device}; config {args.config}: {model.num_params():,} params, B={B}, T={T}, "
          f"{B * T:,} tokens/step; profiling {n_steps} steps "
          f"(wait {args.wait}, warmup {args.warmup}, active {args.active}); with_stack={args.with_stack}")

    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device == "cuda" else [])
    sort_by = args.sort_by or ("cuda_time_total" if device == "cuda" else "cpu_time_total")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(args.seed)
    model.train()
    with profile(activities=activities,
                 schedule=schedule(wait=args.wait, warmup=args.warmup, active=args.active),
                 on_trace_ready=tensorboard_trace_handler(str(out)),
                 record_shapes=True, profile_memory=args.profile_memory, with_stack=args.with_stack) as prof:
        for step in range(n_steps):
            x, y = get_batch_cpu(train, T, B, generator=g)
            x, y = x.to(device), y.to(device)
            train_step(model, opt, x, y, ctx)
            prof.step()                                             # tells the schedule a step ended

    ka = prof.key_averages()
    print(f"\n--- key_averages().table(sort_by='{sort_by}', row_limit={args.row_limit}) "
          f"(totals over the {args.active} active steps) ---")
    print(ka.table(sort_by=sort_by, row_limit=args.row_limit, max_name_column_width=60))

    kernels = [e for e in ka if e.device_type == torch.autograd.DeviceType.CUDA
               and not e.key[0].isdigit() and not e.key.startswith(("Optimizer", "ProfilerStep"))]  # no annotations
    if kernels:                                                     # GPU kernels only (no aten:: wrappers, no labels)
        tot = sum(e.self_device_time_total for e in kernels)
        print(f"--- GPU kernels only, by self CUDA time (total {tot / args.active / 1e3:.1f} ms per step) ---")
        print(f"{'self CUDA ms/step':>18} {'%':>6} {'calls/step':>11}  kernel")
        for e in sorted(kernels, key=lambda e: -e.self_device_time_total)[:args.row_limit]:
            print(f"{e.self_device_time_total / args.active / 1e3:18.3f} {100 * e.self_device_time_total / tot:6.1f} "
                  f"{e.count / args.active:11.0f}  {e.key[:110]}")
    phases = [e for e in ka if e.key in ("1_forward", "2_loss", "3_backward", "4_clip", "5_optimizer")
              and e.device_type != torch.autograd.DeviceType.CUDA]
    if phases:
        print("--- per phase (record_function labels), per step ---")
        for e in sorted(phases, key=lambda e: e.key):
            dev = getattr(e, "device_time_total", getattr(e, "cuda_time_total", 0.0))
            print(f"  {e.key:12s} CPU total {e.cpu_time_total / args.active / 1e3:8.3f} ms   "
                  f"device total {dev / args.active / 1e3:8.3f} ms")
    if args.with_stack:
        print("\nPython stacks are in the trace: run  python code/nvidia/trace_stats.py <trace> --by-line  "
              "for GPU time per function of my_gpt.py (Chapter 32.6)")
    traces = sorted(out.glob("*.pt.trace.json"))
    if traces:
        print(f"\ntrace: {traces[-1]}  ({traces[-1].stat().st_size / 1e6:.1f} MB) "
              f"-> open at https://ui.perfetto.dev or chrome://tracing")


if __name__ == "__main__":
    main()
