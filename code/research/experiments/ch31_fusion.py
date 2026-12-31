"""Equal-function fusion, using Chapter 31's CUDA-event timer."""
import statistics
import time
import torch
from rt5_common import parser, begin, finish


def main(argv=None):
    args = parser(31).parse_args(argv)
    begin(args)
    torch.manual_seed(0)
    n = 64 if args.smoke else 4096
    x = torch.randn(n, n, device=args.device, dtype=torch.bfloat16)  # (N,N)
    ones = torch.ones_like(x)  # (N,N), allocated outside timing
    fns = {"eager": lambda: x * 2 + 1, "fused": lambda: torch.add(ones, x, alpha=2)}
    error = (fns["eager"]().float() - fns["fused"]().float()).abs().max().item()
    assert error == 0, "Unequal outputs invalidate a speed comparison"
    samples = {k: [] for k in fns}
    reps, iters = (1, 2) if args.smoke else (5, 30)
    if args.device == "cuda":
        from nvidia.cuda_basics import cuda_time_ms
        timer = lambda f: cuda_time_ms(f, iters=iters, warmup=5)
    else:
        def timer(f):
            f()
            start = time.perf_counter()
            for _ in range(iters):
                f()
            return (time.perf_counter() - start) * 1000 / iters
    for r in range(reps):
        for name in (list(fns) if r % 2 == 0 else list(reversed(fns))):
            samples[name].append(timer(fns[name]))
    lines = [f"device={args.device} shape={n}x{n} dtype=bf16 seed=0 max_abs_diff={error:.1e}",
             "arm median_ms min_ms max_ms logical_bytes"]
    for name in fns:
        s = samples[name]
        lines.append(f"{name} {statistics.median(s):.4f} {min(s):.4f} {max(s):.4f} {x.numel()*2*(4 if name == 'eager' else 3)}")
    ratio = statistics.median(samples["eager"]) / statistics.median(samples["fused"])
    lines.append(f"median_speedup={ratio:.3f}x repeats={reps} iterations={iters}")
    return finish(args, dict(samples_ms=samples, error=error, speedup=ratio, n=n), "\n".join(lines),
                  ["code/nvidia/cuda_basics.py"])


if __name__ == "__main__":
    main()
