"""
bench_matmul.py -- Chapter 28: measured matmul throughput per precision, and memory bandwidth.

    python code/nvidia/bench_matmul.py                       # cuda if available (2048/4096/8192), else a small CPU run
    python code/nvidia/bench_matmul.py --sizes 4096 --reps 20 --bandwidth-gb 8
    python code/nvidia/bench_matmul.py --device cpu --sizes 512 1024 --bandwidth-gb 0.5

For each size n it times n x n x n matmuls (warm-up first, then `reps` timed, synchronized) in
fp32 (TF32 off), TF32, bf16, fp16 and, when torch._scaled_mm works on the device, fp8 (E4M3), and prints
achieved TFLOPS = 2 n^3 / seconds.  Then it measures memory bandwidth with a device-to-device copy
(reads N bytes, writes N bytes) and a reduction (reads N bytes).  All timings are wall clock around a
synchronize, i.e. what a training loop would see.
"""

import argparse
import time

import torch

GIB = 1024 ** 3
SPARK_VENDOR_BANDWIDTH_GBS = 273.0        # docs.nvidia.com/dgx/dgx-spark/hardware.html (LPDDR5x, 256-bit)


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def time_fn(fn, device, reps, warmup=3):
    """Mean seconds per call of fn(), after `warmup` untimed calls; synchronized on cuda."""
    for _ in range(warmup):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    _sync(device)
    return (time.perf_counter() - t0) / reps


def fp8_available(device):
    """True if torch._scaled_mm runs an fp8 (E4M3) matmul on this device."""
    if not (hasattr(torch, "_scaled_mm") and hasattr(torch, "float8_e4m3fn")):
        return False
    try:
        a = torch.randn(64, 64, device=device).to(torch.float8_e4m3fn)
        b = torch.randn(64, 64, device=device).to(torch.float8_e4m3fn).t()
        one = torch.ones((), device=device, dtype=torch.float32)
        torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)
        _sync(device)
        return True
    except Exception:                                      # noqa: BLE001
        return False


def bench_one(n, dtype, device, reps, tf32=False):
    """Seconds per n^3 matmul in `dtype`.  tf32=True keeps fp32 tensors but lets cuBLAS use TF32 tensor cores."""
    a = torch.randn(n, n, device=device, dtype=dtype)      # (n, n)
    b = torch.randn(n, n, device=device, dtype=dtype)      # (n, n)
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    try:
        return time_fn(lambda: a @ b, device, reps)
    finally:
        torch.set_float32_matmul_precision(old)


def bench_fp8(n, device, reps):
    """Seconds per n^3 fp8 (E4M3) matmul through torch._scaled_mm with per-tensor scales, bf16 output."""
    a = torch.randn(n, n, device=device).to(torch.float8_e4m3fn)        # (n, n) row-major
    b = torch.randn(n, n, device=device).to(torch.float8_e4m3fn).t()    # (n, n) column-major view, as cuBLASLt wants
    one = torch.ones((), device=device, dtype=torch.float32)
    return time_fn(lambda: torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16),
                   device, reps)


def bench_matmuls(sizes, device, reps, want_fp8=True):
    """Returns {(name, n): tflops}; prints a table as it goes."""
    results = {}
    cases = [("fp32", torch.float32, False), ("tf32", torch.float32, True),
             ("bf16", torch.bfloat16, False), ("fp16", torch.float16, False)]
    has_fp8 = want_fp8 and fp8_available(device)
    print(f"device {device}; fp8 via torch._scaled_mm: {'yes' if has_fp8 else 'no'}")
    print(f"{'dtype':6s} {'n':>6s} {'ms/matmul':>10s} {'TFLOPS':>8s}")
    for n in sizes:
        for name, dtype, tf32 in cases:
            if device == "cpu" and name == "tf32":
                continue                                    # TF32 is a GPU tensor-core mode
            sec = bench_one(n, dtype, device, reps, tf32=tf32)
            results[(name, n)] = 2 * n ** 3 / sec / 1e12
            print(f"{name:6s} {n:6d} {sec * 1e3:10.3f} {results[(name, n)]:8.2f}")
        if has_fp8:
            sec = bench_fp8(n, device, reps)
            results[("fp8", n)] = 2 * n ** 3 / sec / 1e12
            print(f"{'fp8':6s} {n:6d} {sec * 1e3:10.3f} {results[('fp8', n)]:8.2f}")
    return results


def bench_bandwidth(gb, device, reps):
    """Device-to-device copy and a sum over a `gb`-GB fp32 tensor.  Returns (copy_GBs, sum_GBs)."""
    numel = int(gb * 1e9 / 4)
    x = torch.ones(numel, device=device, dtype=torch.float32)       # (numel,)  gb GB
    y = torch.empty_like(x)                                          # (numel,)
    nbytes = x.numel() * 4
    sec_copy = time_fn(lambda: y.copy_(x), device, reps)             # reads nbytes, writes nbytes
    sec_sum = time_fn(lambda: x.sum(), device, reps)                 # reads nbytes
    copy_gbs = 2 * nbytes / sec_copy / 1e9
    sum_gbs = nbytes / sec_sum / 1e9
    print(f"copy_  {nbytes / 1e9:6.2f} GB tensor: {sec_copy * 1e3:8.2f} ms -> {copy_gbs:7.1f} GB/s (read+write counted)")
    print(f"sum()  {nbytes / 1e9:6.2f} GB tensor: {sec_sum * 1e3:8.2f} ms -> {sum_gbs:7.1f} GB/s (read only)")
    if device == "cuda":
        print(f"vendor figure for the DGX Spark: {SPARK_VENDOR_BANDWIDTH_GBS:.0f} GB/s -> "
              f"copy {copy_gbs / SPARK_VENDOR_BANDWIDTH_GBS:.0%}, sum {sum_gbs / SPARK_VENDOR_BANDWIDTH_GBS:.0%} of it")
    del x, y
    return copy_gbs, sum_gbs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--sizes", type=int, nargs="+", default=None, help="default 2048 4096 8192 on cuda, 512 1024 on cpu")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--bandwidth-gb", type=float, default=None, help="tensor size for the bandwidth test (default 4 on cuda, 0.25 on cpu)")
    ap.add_argument("--no-fp8", action="store_true")
    args = ap.parse_args(argv)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    sizes = args.sizes or ([2048, 4096, 8192] if device == "cuda" else [512, 1024])
    gb = args.bandwidth_gb if args.bandwidth_gb is not None else (4.0 if device == "cuda" else 0.25)
    torch.manual_seed(0)
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_properties(0)}")
    results = bench_matmuls(sizes, device, args.reps, want_fp8=not args.no_fp8)
    best = max(results.items(), key=lambda kv: kv[1])
    print(f"best: {best[0][0]} at n={best[0][1]}: {best[1]:.2f} TFLOPS")
    print()
    bench_bandwidth(gb, device, args.reps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
