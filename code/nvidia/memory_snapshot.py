"""
memory_snapshot.py -- where the GPU memory goes during a training step (Chapter 32.7).

    python code/nvidia/memory_snapshot.py --config 10M --out work/chapters/ch32/mem_10M.pickle
        records every allocation of 3 training steps with torch.cuda.memory._record_memory_history and
        dumps a snapshot; drag the .pickle onto https://pytorch.org/memory_viz to see the timeline.
    python code/nvidia/memory_snapshot.py --config 10M --sweep 16,32,64,128
        max_memory_allocated per step for several batch sizes, against Chapter 22.3's activation formula.
    python code/nvidia/memory_snapshot.py --config 100M --sweep 8,16,32,48 --limit-gb 60
        pushes the 100M model; stops at the first batch whose formula prediction exceeds --limit-gb.

On a machine without CUDA it prints "needs CUDA" and exits (the snapshot API is CUDA-only).
"""

import argparse
import sys
from pathlib import Path

import torch

from ch32_common import (HERE, add_model_args, autocast_ctx, build, gb, get_batch_cpu, make_opt,
                         resolve_device, train_step, use_no_store, use_sdpa)

sys.path.insert(0, str(HERE.parent))
from importlib import import_module  # noqa: E402

activation_bytes_formula = import_module("15_systems_memory_and_flops").activation_bytes_formula
BF16_FACTOR = 0.65          # Chapter 22.3: bf16 autocast saved 0.65x the fp32 bytes (measured on CPU)


def state_bytes(model):
    """Weights (fp32, 4 B) + grads (4 B) + Adam m, v (8 B) = 16 B per parameter (Chapter 22.2)."""
    return 16 * model.num_params()


def one_run(args, device, batch, steps, snapshot=None):
    args.batch = batch
    model, train, cfg, preset = build(args, device)
    batch = preset["batch"]
    if args.attn == "no-store":
        use_no_store(model)
    elif args.attn == "sdpa":
        use_sdpa(model)
    opt = make_opt(model, fused=args.fused)
    ctx = autocast_ctx(device, bf16=not args.no_bf16)
    T = preset["block"]
    g = torch.Generator().manual_seed(args.seed)
    batches = [get_batch_cpu(train, T, batch, generator=g) for _ in range(steps)]   # drawn before recording
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()                               # the fp32 weights
    if snapshot:
        torch.cuda.memory._record_memory_history(max_entries=200_000)
    peaks = []
    for step, (x, y) in enumerate(batches):
        x, y = x.to(device), y.to(device)
        torch.cuda.reset_peak_memory_stats()
        loss = train_step(model, opt, x, y, ctx)
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated())
        print(f"  step {step}: loss {loss.item():.3f}  allocated after step {gb(torch.cuda.memory_allocated()):6.3f} GB "
              f"(weights {gb(base):.3f} + Adam state)  peak during step {gb(peaks[-1]):6.3f} GB  "
              f"reserved {gb(torch.cuda.memory_reserved()):6.3f} GB")
    if snapshot:
        torch.cuda.memory._dump_snapshot(str(snapshot))
        torch.cuda.memory._record_memory_history(enabled=None)
        print(f"  snapshot: {snapshot} ({Path(snapshot).stat().st_size / 1e6:.1f} MB) "
              f"-> drag it onto https://pytorch.org/memory_viz")
    formula = activation_bytes_formula(cfg, batch, T) * (1.0 if args.no_bf16 else BF16_FACTOR)
    return model, cfg, peaks[-1], formula, torch.cuda.memory_allocated()


def main():
    ap = add_model_args(argparse.ArgumentParser())
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--out", default=None, help="snapshot .pickle path (default work/chapters/ch32/mem_<config>.pickle)")
    ap.add_argument("--sweep", default=None, help="comma-separated batch sizes: peak memory per batch")
    ap.add_argument("--limit-gb", type=float, default=60.0, help="skip batches whose predicted peak exceeds this")
    ap.add_argument("--fused", action="store_true")
    ap.add_argument("--attn", default="step3", choices=["step3", "no-store", "sdpa"],
                    help="step3 = Chapter 19's attention (keeps attn_weights); no-store = same without it; sdpa")
    args = ap.parse_args()
    device = resolve_device(args.device)
    if device != "cuda":
        print("needs CUDA: torch.cuda.memory._record_memory_history / max_memory_allocated are CUDA-only "
              f"(device resolved to {device})")
        return
    print(f"cuda: {torch.cuda.get_device_name(0)}, total {gb(torch.cuda.get_device_properties(0).total_memory):.1f} GB")

    if args.sweep:
        print(f"config {args.config}, attention={args.attn}: peak memory per training step vs batch "
              f"({'fp32' if args.no_bf16 else 'bf16 autocast'}; formula = Chapter 22.3 x {1 if args.no_bf16 else BF16_FACTOR})")
        print(f"{'batch':>6} {'tokens':>8} {'state GB':>9} {'act formula GB':>15} {'predicted GB':>13} "
              f"{'measured peak GB':>17} {'ratio':>6} {'KB/token meas':>14} {'KB/token formula':>17}")
        prev = None
        for b in [int(s) for s in args.sweep.split(",")]:
            try:
                model, cfg, peak, formula, state = one_run(args, device, b, steps=2)
            except torch.OutOfMemoryError as e:                       # noqa: F841
                print(f"{b:6d}  OOM: {str(e).splitlines()[0][:120]}")
                torch.cuda.empty_cache()
                break
            T = cfg.max_seq_len
            predicted = state + formula
            kb_meas = (peak - prev[1]) / ((b - prev[0]) * T) / 1e3 if prev else float("nan")
            print(f"{b:6d} {b * T:8,d} {gb(state):9.3f} {gb(formula):15.3f} {gb(predicted):13.3f} "
                  f"{gb(peak):17.3f} {peak / predicted:6.2f} {kb_meas:14.1f} {formula / (b * T) / 1e3:17.1f}")
            prev = (b, peak)
            del model
            torch.cuda.empty_cache()
        return

    out = Path(args.out or f"work/chapters/ch32/mem_{args.config}.pickle")
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"config {args.config}: recording {args.steps} steps")
    model, cfg, peak, formula, state = one_run(args, device, args.batch or None, args.steps, snapshot=out)
    print(f"  state (weights+grads+Adam, 16 B/param): {gb(state_bytes(model)):.3f} GB predicted, "
          f"{gb(state):.3f} GB allocated after the step; activations formula {gb(formula):.3f} GB; "
          f"peak {gb(peak):.3f} GB")


if __name__ == "__main__":
    main()
