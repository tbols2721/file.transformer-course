"""
bench_inference.py -- profiling generate() on the GPU (Chapter 32.12).

    python code/nvidia/bench_inference.py cache  --config 1.1M      # with vs without the KV cache (Chapter 19 Step 10 on GPU)
    python code/nvidia/bench_inference.py cache  --config 10M
    python code/nvidia/bench_inference.py batch  --config 10M  --batches 1,4,16,64,256,1024
    python code/nvidia/bench_inference.py batch  --config 7B-shape --batches 1,4,16 --new 32   # the bandwidth ceiling
    python code/nvidia/bench_inference.py compile --config 10M     # torch.compile(dynamic=True) for decode

Weights are random (timing does not depend on their values); the model is cast to bf16 so one decode step reads
2 bytes per parameter. Decoding is greedy. The bandwidth column divides the bytes a decode step must read
(bf16 weights + the KV cache so far, for every sequence of the batch) by the measured step time, and
compares with the Spark's 273 GB/s (Chapter 22.11, vendor figure).
"""

import argparse
import time

import torch

from ch32_common import PRESETS, add_model_args, build, resolve_device, sync, use_sdpa
from my_gpt import generate

SPARK_BW = 273e9


def prompt_for(train, B, n, device):
    return train[:n].unsqueeze(0).repeat(B, 1).to(device)                      # (B, n) the same prompt B times


def timed_generate(model, prompt, new, device, **kw):
    sync(device)
    t0 = time.perf_counter()
    out = generate(model, prompt, new, temperature=0, **kw)
    sync(device)
    return out, time.perf_counter() - t0


def cmd_cache(args, device):
    model, train, cfg, preset = build(args, device)
    model = model.to(torch.bfloat16)
    if args.sdpa:
        use_sdpa(model)
    prompt = prompt_for(train, 1, 16, device)
    print(f"config {args.config} on {device}: {model.num_params():,} params, bf16, batch 1, {args.new} new tokens, "
          f"max_seq_len {cfg.max_seq_len} (Chapter 19 Step 7 restarts the window at that length)")
    outs, times = {}, {}
    for use_cache in (False, True):
        timed_generate(model, prompt, 8, device, use_cache=use_cache)              # warm-up
        for _ in range(2):
            outs[use_cache], times[use_cache] = timed_generate(model, prompt, args.new, device, use_cache=use_cache)
        print(f"  cache={str(use_cache):5s} {args.new} tokens in {times[use_cache]:6.3f} s "
              f"({args.new / times[use_cache]:8.1f} tok/s, {times[use_cache] / args.new * 1e3:6.2f} ms/token)")
    print(f"  same tokens: {torch.equal(outs[False], outs[True])}; speedup {times[False] / times[True]:.2f}x "
          f"(Chapter 19 Step 10 measured 2.8x on the CPU)")


def cmd_batch(args, device):
    model, train, cfg, preset = build(args, device)
    model = model.to(torch.bfloat16)
    if args.sdpa:
        use_sdpa(model)
    weight_bytes = 2 * model.num_params()
    kv_per_token = 2 * cfg.n_layers * cfg.n_kv_heads * (cfg.d_model // cfg.n_heads) * 2       # bytes, bf16
    n0 = args.prompt_len
    print(f"config {args.config} on {device}: {model.num_params():,} params = {weight_bytes / 1e9:.3f} GB bf16; "
          f"KV cache {kv_per_token / 1e3:.1f} KB/token; prompt {n0} tokens, {args.new} new tokens; "
          f"bandwidth ceiling at batch 1 = {SPARK_BW / weight_bytes:,.0f} tok/s (273 GB/s / weights)")
    print(f"{'batch':>6} {'prefill ms':>11} {'ms/decode step':>15} {'tok/s (all seqs)':>17} {'bytes read/step':>16} "
          f"{'GB/s':>8} {'% of 273':>9}")
    for B in [int(s) for s in args.batches.split(",")]:
        prompt = prompt_for(train, B, n0, device)
        try:
            timed_generate(model, prompt, 4, device)                                      # warm-up
            _, t_pre = timed_generate(model, prompt, 1, device)                           # prefill + 1 token
            _, t_all = timed_generate(model, prompt, args.new, device)
        except torch.OutOfMemoryError:
            print(f"{B:6d}  OOM")
            break
        t_decode = (t_all - t_pre) / (args.new - 1)                                       # per decode step
        mid_ctx = n0 + args.new // 2
        bytes_step = weight_bytes + B * mid_ctx * kv_per_token                            # weights + cache (avg)
        bw = bytes_step / t_decode
        print(f"{B:6d} {t_pre * 1e3:11.2f} {t_decode * 1e3:15.3f} {B / t_decode:17,.0f} {bytes_step / 1e9:13.3f} GB "
              f"{bw / 1e9:8.1f} {100 * bw / SPARK_BW:8.1f}%")


def cmd_compile(args, device):
    model, train, cfg, preset = build(args, device)
    model = model.to(torch.bfloat16)
    if args.sdpa:
        use_sdpa(model)
    prompt = prompt_for(train, args.batch or 1, args.prompt_len, device)
    print(f"config {args.config} on {device}: batch {prompt.size(0)}, prompt {args.prompt_len}, {args.new} new tokens")
    _, t_eager = timed_generate(model, prompt, args.new, device)
    _, t_eager = timed_generate(model, prompt, args.new, device)
    print(f"  eager:                        {t_eager:6.3f} s  ({args.new * prompt.size(0) / t_eager:8.1f} tok/s)")
    for dynamic in (None, True):
        torch._dynamo.reset()
        model_c = torch.compile(model, dynamic=dynamic)
        t0 = time.perf_counter()
        try:
            out_c, t_first = timed_generate(model_c, prompt, args.new, device)
            t_first_total = time.perf_counter() - t0
            _, t_c = timed_generate(model_c, prompt, args.new, device)
            n_rc = torch._dynamo.utils.counters["stats"].get("unique_graphs", "?")
            print(f"  torch.compile(dynamic={dynamic!s:5s}): first call {t_first_total:6.1f} s, then {t_c:6.3f} s "
                  f"({args.new * prompt.size(0) / t_c:8.1f} tok/s), unique graphs {n_rc}")
        except Exception as e:                                                             # noqa: BLE001
            print(f"  torch.compile(dynamic={dynamic}): FAILED {type(e).__name__}: {str(e)[:160]}")


def main():
    ap = add_model_args(argparse.ArgumentParser())
    ap.add_argument("what", choices=["cache", "batch", "compile"])
    ap.add_argument("--new", type=int, default=256, help="new tokens to generate")
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--batches", default="1,4,16,64,256")
    ap.add_argument("--sdpa", action="store_true")
    args = ap.parse_args()
    device = resolve_device(args.device)
    if device == "cuda":
        print(f"cuda: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
    {"cache": cmd_cache, "batch": cmd_batch, "compile": cmd_compile}[args.what](args, device)


if __name__ == "__main__":
    main()
