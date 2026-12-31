"""Small, bounded Day 0 probes. Importing this module never initializes CUDA."""
import argparse
import json
import statistics
import time


def gemm_flops(n):
    """Conventional dense square GEMM count: one multiply plus add per term."""
    if n < 1:
        raise ValueError('size must be positive')
    return 2 * n**3


def tflops(n, seconds):
    if seconds <= 0:
        raise ValueError('elapsed time must be positive')
    return gemm_flops(n) / seconds / 1e12


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['info', 'transfer', 'timing', 'memory', 'oom', 'bench', 'cpu'], default='bench')
    p.add_argument('--sizes', type=int, nargs='+', default=[4096])
    p.add_argument('--reps', type=int, default=100)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--json', action='store_true')
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if any(n not in [1024, 2048, 4096] for n in args.sizes):
        p.error('Day 0 sizes must be 1024, 2048 or 4096')
    if not 1 <= args.reps <= 200 or not 1 <= args.warmup <= 20:
        p.error('reps must be 1..200; warmup must be 1..20')
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(0)
    if args.mode == 'cpu':
        print(f'cuda_available={torch.cuda.is_available()}')
        x = torch.ones(2, device='cpu')  # (2,)
        print(f'device={x.device} sum={x.sum().item():.1f}')
        return
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable: use the shared venv on the Spark host; do not run the GPU benchmark on CPU.')
    if args.mode == 'info':
        print(f'torch={torch.__version__} runtime_cuda={torch.version.cuda}')
        print(f'available={torch.cuda.is_available()} count={torch.cuda.device_count()}')
        print(f'name={torch.cuda.get_device_name(0)}')
        prop = torch.cuda.get_device_properties(0)
        print(f'capability={prop.major}.{prop.minor} total_GiB={prop.total_memory / 2**30:.2f}')
    elif args.mode == 'transfer':
        x = torch.tensor([1., 2., 3.])  # (3,) CPU
        y = x.to('cuda')  # (3,) CUDA; x still exists
        print(f'x={x.device} y={y.device} result={(y * 2).cpu().tolist()}')  # (3,) CPU result
    elif args.mode == 'timing':
        a = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)  # (N,N)
        b = torch.randn_like(a)  # (N,N)
        c = torch.empty_like(a)  # (N,N)
        for _ in range(args.warmup):
            torch.mm(a, b, out=c)  # (N,N)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.reps):
            torch.mm(a, b, out=c)  # (N,N)
        queued = time.perf_counter() - start
        torch.cuda.synchronize()
        completed = time.perf_counter() - start
        print(f'queued_ms={queued * 1000:.3f} completed_ms={completed * 1000:.3f} reps={args.reps}')
    elif args.mode == 'memory':
        def show(label):
            print(f'{label}: allocated_MiB={torch.cuda.memory_allocated()/2**20:.1f} reserved_MiB={torch.cuda.memory_reserved()/2**20:.1f}')
        show('before')
        x = torch.ones(8 * 1024**2, device='cuda', dtype=torch.float32)  # (8*1024**2,) 32 MiB
        torch.cuda.synchronize()
        show('alive')
        del x
        show('deleted')
        torch.cuda.empty_cache()
        show('cache_released')
    elif args.mode == 'oom':
        # A process-local allocator limit, NOT an attempt to exhaust shared RAM.
        torch.cuda.empty_cache()
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(32 * 2**20 / total)
        try:
            x = torch.empty(64 * 2**20, device='cuda', dtype=torch.uint8)  # (64*2**20,) 64 MiB request
            del x
            raise SystemExit('Allocator limit did not produce OOM; no larger request attempted.')
        except torch.OutOfMemoryError as exc:
            print(type(exc).__name__ + ': ' + str(exc).splitlines()[0])
        finally:
            torch.cuda.set_per_process_memory_fraction(1.0)
            torch.cuda.empty_cache()
        print('process-local limit restored; allocated_MiB=%.1f' % (torch.cuda.memory_allocated()/2**20))
    else:
        results = []
        with torch.inference_mode():
            for n in args.sizes:
                a = torch.randn(n, n, device='cuda', dtype=torch.bfloat16)  # (N,N)
                b = torch.randn_like(a)  # (N,N)
                c = torch.empty_like(a)  # (N,N)
                for _ in range(args.warmup):
                    torch.mm(a, b, out=c)  # (N,N)
                timings = []
                for _ in range(5):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    for _ in range(args.reps):
                        torch.mm(a, b, out=c)  # (N,N)
                    torch.cuda.synchronize()
                    timings.append((time.perf_counter() - start) / args.reps)
                sec = statistics.median(timings)
                results.append(dict(n=n, dtype='bf16', reps=args.reps, trials=5, seconds=sec, tflops=tflops(n, sec)))
                if not args.json:
                    print(f'n={n} dtype=bf16 median_ms={sec*1000:.4f} TFLOPS={tflops(n, sec):.2f} reps={args.reps} trials=5')
                del a, b, c
                torch.cuda.empty_cache()
        if args.json:
            print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
