#!/usr/bin/env python
"""Chapter 31: PyTorch's CUDA facilities, each as a small measured demo.

Every section is a function that prints what it measures. Run all of them
(about 2 minutes on the DGX Spark) or pick some:

    python code/nvidia/cuda_basics.py                    # all sections
    python code/nvidia/cuda_basics.py --section sync streams
    python code/nvidia/cuda_basics.py --section figure   # roofline PNG from <out>/roofline.json (CPU is fine)

Sections: props peak sync streams pinned allocator tf32 cudnn determinism sdpa fp8 nvcc inline figure

Without a CUDA device every GPU section prints "needs CUDA" and returns.
Outputs (JSON with the measurements, the compiled CUDA sample, inductor dumps)
go under --out (default: work/chapters/ch31 under the repo root, the reader's
lesson folder; the author's evidence is runs/ch31). --section figure writes
<out>/ch31_roofline.png; --figure names another file (the author passes
--out runs/ch31 --figure tutorial/figures/ch31_roofline.png).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "work" / "chapters" / "ch31"
HAS_CUDA = torch.cuda.is_available()
RESULTS: dict = {}


# --------------------------------------------------------------------------- helpers
def needs_cuda(name: str) -> bool:
    if not HAS_CUDA:
        print(f"[{name}] needs CUDA: no GPU visible, skipping")
        return True
    return False


def cuda_time_ms(fn, iters: int = 10, warmup: int = 3) -> float:
    """Average wall time of fn() on the GPU, measured with CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def header(title: str) -> None:
    print(f"\n=== {title} ===")


# --------------------------------------------------------------------------- props
def section_props() -> None:
    header("props: what torch.cuda says about this GPU")
    print(f"torch {torch.__version__}  cuda runtime {torch.version.cuda}  cudnn {torch.backends.cudnn.version()}")
    if needs_cuda("props"):
        return
    p = torch.cuda.get_device_properties(0)
    fields = ["name", "major", "minor", "multi_processor_count", "warp_size",
              "max_threads_per_multi_processor", "max_threads_per_block",
              "regs_per_multiprocessor", "shared_memory_per_multiprocessor",
              "shared_memory_per_block", "shared_memory_per_block_optin",
              "L2_cache_size", "total_memory", "memory_bus_width", "memory_clock_rate",
              "clock_rate", "is_integrated"]
    for f in fields:
        v = getattr(p, f, None)
        if v is None:
            continue
        extra = ""
        if f in ("shared_memory_per_multiprocessor", "shared_memory_per_block",
                 "shared_memory_per_block_optin", "L2_cache_size"):
            extra = f"  = {v / 1024:.0f} KiB" if v < 1 << 24 else f"  = {v / 2**20:.0f} MiB"
        if f == "total_memory":
            extra = f"  = {v / 2**30:.1f} GiB"
        if f in ("memory_clock_rate", "clock_rate"):
            extra = f"  kHz = {v / 1e6:.3f} GHz"
        print(f"  {f:34s} {v}{extra}")
    # Derived: resident warps per SM, registers per thread at full occupancy
    warps = p.max_threads_per_multi_processor // p.warp_size
    print(f"  -> max resident warps per SM = {warps}; registers per thread at full occupancy = "
          f"{p.regs_per_multiprocessor // p.max_threads_per_multi_processor}")
    print(f"  -> whole GPU: {p.multi_processor_count * p.max_threads_per_multi_processor:,} resident threads max")
    bw = p.memory_bus_width / 8 * p.memory_clock_rate * 1e3 / 1e9  # bytes/s from bus width x clock (kHz)
    print(f"  -> memory bus {p.memory_bus_width} bit x {p.memory_clock_rate / 1e6:.3f} GHz = {bw:.0f} GB/s "
          f"(bus width/8 x clock; for LPDDR5x the reported clock is the transfer rate)")
    print(f"  allocator backend: {torch.cuda.get_allocator_backend()}")
    print(f"  fp32 matmul precision: {torch.get_float32_matmul_precision()}  "
          f"cudnn.benchmark={torch.backends.cudnn.benchmark}")
    RESULTS["props"] = {f: getattr(p, f) for f in fields if hasattr(p, f)}


# --------------------------------------------------------------------------- peak + roofline points
def section_peak() -> None:
    header("peak: matmul TFLOPS and memory bandwidth (the two roofline ceilings)")
    if needs_cuda("peak"):
        return
    dev = "cuda"
    out = {}
    torch.backends.cuda.matmul.allow_tf32 = False
    for dtype, n in [(torch.float32, 4096), (torch.bfloat16, 4096), (torch.bfloat16, 8192), (torch.float16, 8192)]:
        a = torch.randn(n, n, device=dev, dtype=dtype)
        b = torch.randn(n, n, device=dev, dtype=dtype)
        ms = cuda_time_ms(lambda: a @ b, iters=5)
        tflops = 2 * n**3 / (ms * 1e-3) / 1e12
        print(f"  matmul {n}^3 {str(dtype).replace('torch.', ''):8s}: {ms:8.2f} ms  = {tflops:6.1f} TFLOPS")
        out[f"matmul_{n}_{str(dtype).replace('torch.', '')}"] = tflops
        del a, b
    peak = max(out["matmul_8192_bfloat16"], out["matmul_8192_float16"])
    # Bandwidth: copy 1 GiB (read 1 GiB + write 1 GiB), and a read-only reduction.
    x = torch.empty(2**30 // 2, device=dev, dtype=torch.bfloat16)   # 1 GiB
    y = torch.empty_like(x)
    ms = cuda_time_ms(lambda: y.copy_(x), iters=5)
    bw_copy = 2 * x.numel() * 2 / (ms * 1e-3) / 1e9
    ms_sum = cuda_time_ms(lambda: x.sum(), iters=5)
    bw_read = x.numel() * 2 / (ms_sum * 1e-3) / 1e9
    print(f"  copy 1 GiB -> 1 GiB : {ms:7.2f} ms = {bw_copy:6.1f} GB/s moved (read+write)")
    print(f"  sum  1 GiB (read)   : {ms_sum:7.2f} ms = {bw_read:6.1f} GB/s")
    del x, y
    bw_peak = max(bw_copy, bw_read)
    ridge = peak * 1e12 / (bw_peak * 1e9)
    print(f"  -> peak used for the roofline: {peak:.1f} TFLOPS (bf16/fp16), {bw_peak:.0f} GB/s; "
          f"ridge point = {ridge:.0f} FLOP/byte")
    out.update(peak_tflops=peak, bw_gbps=bw_peak, ridge=ridge)

    # Points on the roofline: (arithmetic intensity, achieved TFLOPS) per op.
    print("  op                                   FLOP/byte   ms     TFLOPS   GB/s   bound")
    pts = {}

    def point(name, flops, nbytes, fn, iters=10):
        ms = cuda_time_ms(fn, iters=iters)
        ai = flops / nbytes
        tf = flops / (ms * 1e-3) / 1e12
        gb = nbytes / (ms * 1e-3) / 1e9
        bound = "compute" if ai > ridge else "memory"
        print(f"  {name:36s} {ai:8.1f} {ms:7.3f} {tf:8.2f} {gb:7.1f}  {bound}")
        pts[name] = dict(ai=ai, tflops=tf, gbps=gb, ms=ms)

    bf = torch.bfloat16
    n = 4096
    a = torch.randn(n, n, device=dev, dtype=bf); b = torch.randn(n, n, device=dev, dtype=bf)
    point("matmul 4096^3 bf16", 2 * n**3, 3 * n * n * 2, lambda: a @ b)
    m = 512; batch = 64
    a2 = torch.randn(batch, m, m, device=dev, dtype=bf); b2 = torch.randn(batch, m, m, device=dev, dtype=bf)
    point("bmm 64 x 512^3 bf16", 2 * batch * m**3, 3 * batch * m * m * 2, lambda: a2 @ b2)
    x = torch.randn(n, n, device=dev, dtype=bf)
    point("softmax rows (4096 x 4096) bf16", 5 * n * n, 2 * n * n * 2, lambda: torch.softmax(x, -1))
    ln = torch.nn.LayerNorm(n, device=dev, dtype=bf)
    point("layernorm (4096 x 4096) bf16", 8 * n * n, 2 * n * n * 2, lambda: ln(x))
    # eager x * 2 + 1 is two kernels (mul, then add): read+write twice = 4 passes over the tensor
    point("x * 2 + 1 eager, 2 kernels (4096^2) bf16", 2 * n * n, 4 * n * n * 2, lambda: x * 2 + 1)
    point("torch.add(x, 1, alpha=2) 1 kernel bf16", 2 * n * n, 2 * n * n * 2, lambda: torch.add(x, 1, alpha=2))
    B, H, T, D = 4, 8, 2048, 64
    q = torch.randn(B, H, T, D, device=dev, dtype=bf); k = torch.randn_like(q); v = torch.randn_like(q)
    flops_attn = 4 * B * H * T * T * D                       # QK^T and PV, full (non-causal) square
    bytes_qkvo = 4 * B * H * T * D * 2

    def naive():
        s = (q @ k.transpose(-2, -1)) / math.sqrt(D)          # (B, H, T, T)
        return torch.softmax(s, -1) @ v
    # naive traffic: S written, read by softmax, P written, P read by the PV matmul = 4 T^2 passes
    point("attention naive T=2048 (B4 H8 d64)", flops_attn, bytes_qkvo + 4 * B * H * T * T * 2, naive)
    point("attention SDPA T=2048 (B4 H8 d64)", flops_attn, bytes_qkvo,
          lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v))
    out["points"] = pts
    RESULTS["peak"] = out
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- sync
def section_sync() -> None:
    header("sync: why time.time() lies, and how to time GPU work")
    if needs_cuda("sync"):
        return
    n = 8192
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn_like(a)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()                                   # warm up (cuBLAS init, kernel load)
    t0 = time.perf_counter(); c = a @ b; t_nosync = (time.perf_counter() - t0) * 1e3
    torch.cuda.synchronize()
    t0 = time.perf_counter(); c = a @ b; torch.cuda.synchronize(); t_sync = (time.perf_counter() - t0) * 1e3
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record(); c = a @ b; e.record(); torch.cuda.synchronize(); t_event = s.elapsed_time(e)
    t0 = time.perf_counter(); c = a @ b; _ = c[0, 0].item(); t_item = (time.perf_counter() - t0) * 1e3
    print(f"  matmul {n}^3 bf16, time.perf_counter() WITHOUT synchronize : {t_nosync:8.3f} ms  <- launch cost only")
    print(f"  same, with torch.cuda.synchronize() before stopping        : {t_sync:8.3f} ms")
    print(f"  same, CUDA events (start.record / end.record / elapsed)     : {t_event:8.3f} ms")
    print(f"  same, followed by c[0,0].item() (an implicit sync)          : {t_item:8.3f} ms")
    # launch overhead: many tiny kernels
    x = torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    N = 2000
    t0 = time.perf_counter()
    for _ in range(N):
        x = x + 1
    t_launch_enqueue = (time.perf_counter() - t0) * 1e6 / N
    torch.cuda.synchronize()
    t_total = (time.perf_counter() - t0) * 1e6 / N
    t0 = time.perf_counter()
    for _ in range(N):
        x = x + 1
        x.item()                                               # sync after every op
    t_with_item = (time.perf_counter() - t0) * 1e6 / N
    print(f"  {N} tiny kernels (x = x + 1 on one float): {t_launch_enqueue:6.1f} us/op to enqueue, "
          f"{t_total:6.1f} us/op including the GPU; with .item() after each: {t_with_item:6.1f} us/op")
    RESULTS["sync"] = dict(nosync_ms=t_nosync, sync_ms=t_sync, event_ms=t_event, item_ms=t_item,
                           launch_us=t_launch_enqueue, launch_item_us=t_with_item)
    del a, b, c
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- streams
def section_streams() -> None:
    header("streams: two independent jobs on one stream vs two")
    if needs_cuda("streams"):
        return
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    res = {}
    print("  job                      one stream   two streams   ratio")
    for label, make in [
        ("matmul 512^3 bf16 x2", lambda: (torch.randn(512, 512, device="cuda", dtype=torch.bfloat16),) * 2),
        ("matmul 2048^3 bf16 x2", lambda: (torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16),) * 2),
        ("matmul 8192^3 bf16 x2", lambda: (torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16),) * 2),
        ("sum of 4 MiB vector x2", lambda: (torch.randn(2**20, device="cuda"),) * 2),
    ]:
        a, _ = make()
        b = a.clone()
        job = (lambda t: t @ t) if a.dim() == 2 else (lambda t: t.sum())

        def one_stream():
            job(a); job(b)

        def two_streams():
            with torch.cuda.stream(s1):
                job(a)
            with torch.cuda.stream(s2):
                job(b)
            torch.cuda.current_stream().wait_stream(s1)
            torch.cuda.current_stream().wait_stream(s2)

        t1 = cuda_time_ms(one_stream, iters=20)
        t2 = cuda_time_ms(two_streams, iters=20)
        print(f"  {label:24s} {t1:9.3f} ms {t2:9.3f} ms   {t1 / t2:5.2f}x")
        res[label] = dict(one=t1, two=t2)
        del a, b
    # overlap a copy with compute
    big = torch.randn(2**26, device="cuda")                   # 256 MiB
    host = torch.empty(2**26, pin_memory=True)
    w = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)

    def serial():
        host.copy_(big); w @ w

    def overlapped():
        with torch.cuda.stream(s1):
            host.copy_(big, non_blocking=True)
        w @ w
        torch.cuda.current_stream().wait_stream(s1)
    t1 = cuda_time_ms(serial); t2 = cuda_time_ms(overlapped)
    print(f"  D2H copy 256 MiB + matmul 4096^3: serial {t1:.3f} ms, copy on a side stream {t2:.3f} ms ({t1 / t2:.2f}x)")
    res["copy_overlap"] = dict(one=t1, two=t2)
    RESULTS["streams"] = res
    del big, host, w
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- pinned
def section_pinned() -> None:
    header("pinned: host<->device copies, pageable vs pinned, on unified memory")
    if needs_cuda("pinned"):
        return
    n = 2**26                                                   # 64M floats = 256 MiB
    nbytes = n * 4
    pageable = torch.randn(n)
    t0 = time.perf_counter(); pinned = pageable.pin_memory(); t_pin = (time.perf_counter() - t0) * 1e3
    dev = torch.empty(n, device="cuda")
    res = {}
    for label, src, kw in [("pageable -> cuda", pageable, {}),
                           ("pinned   -> cuda", pinned, {}),
                           ("pinned   -> cuda non_blocking", pinned, {"non_blocking": True})]:
        ms = cuda_time_ms(lambda: dev.copy_(src, **kw), iters=5)
        print(f"  H2D {label:30s}: {ms:7.2f} ms = {nbytes / (ms * 1e-3) / 1e9:6.1f} GB/s")
        res[label] = nbytes / (ms * 1e-3) / 1e9
    for label, dst in [("cuda -> pageable", torch.empty(n)), ("cuda -> pinned  ", torch.empty(n, pin_memory=True))]:
        ms = cuda_time_ms(lambda: dst.copy_(dev), iters=5)
        print(f"  D2H {label:30s}: {ms:7.2f} ms = {nbytes / (ms * 1e-3) / 1e9:6.1f} GB/s")
        res[label] = nbytes / (ms * 1e-3) / 1e9
    ms = cuda_time_ms(lambda: dev.clone(), iters=5)
    print(f"  D2D cuda -> cuda (clone)             : {ms:7.2f} ms = {2 * nbytes / (ms * 1e-3) / 1e9:6.1f} GB/s moved")
    print(f"  pin_memory() of 256 MiB itself cost {t_pin:.1f} ms (page-locking + copy)")
    # is non_blocking actually asynchronous? time the enqueue only
    torch.cuda.synchronize()
    t0 = time.perf_counter(); dev.copy_(pinned, non_blocking=True); t_enq = (time.perf_counter() - t0) * 1e3
    torch.cuda.synchronize()
    t0 = time.perf_counter(); dev.copy_(pageable, non_blocking=True); t_enq2 = (time.perf_counter() - t0) * 1e3
    torch.cuda.synchronize()
    print(f"  returned to Python after {t_enq:.3f} ms (pinned, non_blocking) vs {t_enq2:.3f} ms (pageable, non_blocking)")
    res.update(pin_ms=t_pin, enqueue_pinned_ms=t_enq, enqueue_pageable_ms=t_enq2)
    RESULTS["pinned"] = res
    del pageable, pinned, dev
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- allocator
def _alloc_pattern() -> None:
    """Growing allocations, each freed before the next: the pattern that fragments the cache."""
    MiB = 2**20
    for i in range(1, 33):
        x = torch.empty(i * 16 * MiB, dtype=torch.uint8, device="cuda")
        del x
    st = torch.cuda.memory_stats()
    print(f"    allocated now {torch.cuda.memory_allocated() / MiB:7.0f} MiB, reserved {torch.cuda.memory_reserved() / MiB:7.0f} MiB, "
          f"peak allocated {torch.cuda.max_memory_allocated() / MiB:6.0f} MiB, segments {st['segment.all.current']}, "
          f"cudaMalloc calls {st['num_device_alloc']}")


def section_allocator() -> None:
    header("allocator: memory_allocated vs memory_reserved, fragmentation, expandable segments")
    if needs_cuda("allocator"):
        return
    MiB = 2**20
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

    def show(tag):
        print(f"  {tag:40s} allocated {torch.cuda.memory_allocated() / MiB:7.0f} MiB  reserved {torch.cuda.memory_reserved() / MiB:7.0f} MiB")
    show("start")
    x = torch.empty(1024 * MiB, dtype=torch.uint8, device="cuda"); show("x = 1 GiB tensor")
    y = torch.empty(1 * MiB, dtype=torch.uint8, device="cuda"); show("y = 1 MiB tensor")
    del x; show("del x (cached, not returned)")
    z = torch.empty(512 * MiB, dtype=torch.uint8, device="cuda"); show("z = 512 MiB (reuses x's block)")
    del y, z; torch.cuda.empty_cache(); show("del all + empty_cache()")
    print(f"  {'small tensors (<1 MiB) come from 2 MiB segments:':40s}")
    small = [torch.empty(1000, device="cuda") for _ in range(10)]; show("10 x 4 KB tensors")
    del small; torch.cuda.empty_cache()
    print("  growing-size pattern (32 tensors of 16..512 MiB, each freed before the next), default allocator:")
    _alloc_pattern()
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    print("  same pattern in a subprocess with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True:")
    code = "import sys; sys.path.insert(0, %r); import cuda_basics as c; c._alloc_pattern()" % str(Path(__file__).parent)
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    print(r.stdout.rstrip() or r.stderr[-800:])
    RESULTS["allocator"] = dict(default=torch.cuda.memory_reserved() / MiB, expandable_out=r.stdout.strip())
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- tf32
def section_tf32() -> None:
    header("tf32: speed and error of fp32 matmul under highest / high (TF32) / bf16")
    if needs_cuda("tf32"):
        return
    n = 4096
    a = torch.randn(n, n, device="cuda"); b = torch.randn(n, n, device="cuda")
    ref = (a.double() @ b.double())
    res = {}
    for prec in ["highest", "high"]:
        torch.set_float32_matmul_precision(prec)
        ms = cuda_time_ms(lambda: a @ b, iters=5)
        err = ((a @ b) - ref).abs().max().item() / ref.abs().max().item()
        tf = 2 * n**3 / (ms * 1e-3) / 1e12
        print(f"  set_float32_matmul_precision({prec!r:9s}) allow_tf32={torch.backends.cuda.matmul.allow_tf32!s:5s}: "
              f"{ms:7.2f} ms = {tf:6.1f} TFLOPS, max rel err vs fp64 {err:.2e}")
        res[prec] = dict(ms=ms, tflops=tf, err=err)
    torch.set_float32_matmul_precision("highest")
    ms = cuda_time_ms(lambda: a.bfloat16() @ b.bfloat16(), iters=5)
    err = ((a.bfloat16() @ b.bfloat16()).double() - ref).abs().max().item() / ref.abs().max().item()
    print(f"  bf16 inputs (fp32 accumulate)                       : {ms:7.2f} ms, max rel err vs fp64 {err:.2e}")
    res["bf16"] = dict(ms=ms, err=err)
    # a value TF32 cannot represent: it keeps 10 significand bits, fp32 keeps 23. 1 + 2^-11 needs 11.
    # (256 x 256 so cuBLAS picks a tensor-core kernel; a 1 x 1 matmul runs on plain fp32 units)
    v = torch.full((256, 256), 1.0 + 2**-11, device="cuda")
    one = torch.ones(256, 256, device="cuda")
    torch.set_float32_matmul_precision("high"); tf32 = (v @ one)[0, 0].item()
    torch.set_float32_matmul_precision("highest"); full = (v @ one)[0, 0].item()
    print(f"  256 x (1 + 2^-11): fp32 = {full!r} (exact 256.125), TF32 = {tf32!r}  "
          f"(TF32 rounds 1 + 2^-11 to {tf32 / 256!r} before multiplying)")
    RESULTS["tf32"] = res
    del a, b, ref
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- cudnn
def section_cudnn() -> None:
    header("cudnn: benchmark mode for convolutions")
    if needs_cuda("cudnn"):
        return
    import torch.nn.functional as F
    x = torch.randn(32, 64, 128, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(128, 64, 3, 3, device="cuda", dtype=torch.bfloat16)
    res = {}
    for bench in [False, True]:
        torch.backends.cudnn.benchmark = bench
        torch.cuda.synchronize()
        t0 = time.perf_counter(); F.conv2d(x, w, padding=1); torch.cuda.synchronize()
        first = (time.perf_counter() - t0) * 1e3
        steady = cuda_time_ms(lambda: F.conv2d(x, w, padding=1), iters=20)
        print(f"  cudnn.benchmark={bench!s:5s}: first call {first:7.2f} ms (includes algorithm search), steady {steady:6.3f} ms")
        res[str(bench)] = dict(first=first, steady=steady)
    torch.backends.cudnn.benchmark = False
    RESULTS["cudnn"] = res


# --------------------------------------------------------------------------- determinism
def _determinism_demo() -> None:
    import torch.nn.functional as F
    MiB = 2**20
    torch.manual_seed(0)
    idx = torch.randint(0, 1024, (2**22,), device="cuda")      # 4M updates into 1024 rows: many collisions
    src = torch.randn(2**22, 256, device="cuda")
    emb = torch.nn.Embedding(1024, 256).cuda()
    q = torch.randn(4, 8, 2048, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn_like(q, requires_grad=True); v = torch.randn_like(q, requires_grad=True)

    def index_add():
        out = torch.zeros(1024, 256, device="cuda")
        out.index_add_(0, idx, src)
        return out

    def emb_backward():
        emb.weight.grad = None
        emb(idx).sum().backward()
        return emb.weight.grad

    def sdpa_backward():
        q.grad = None
        F.scaled_dot_product_attention(q, k, v, is_causal=True).sum().backward()
        return q.grad
    for mode in [False, True]:
        torch.use_deterministic_algorithms(mode)
        for name, fn in [("index_add_ (4M rows -> 1024)", index_add), ("embedding backward", emb_backward),
                         ("SDPA backward (B4 H8 T2048 d64 bf16)", sdpa_backward)]:
            try:
                ms = cuda_time_ms(fn, iters=5)
                r1, r2 = fn().clone(), fn().clone()
                same = torch.equal(r1, r2)
                print(f"    deterministic={mode!s:5s} {name:38s}: {ms:7.3f} ms, two runs bitwise equal: {same}")
            except RuntimeError as e:
                print(f"    deterministic={mode!s:5s} {name:38s}: ERROR {str(e).splitlines()[0][:90]}")


def section_determinism() -> None:
    header("determinism: cost of use_deterministic_algorithms(True)")
    if needs_cuda("determinism"):
        return
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8")  # required by cuBLAS in deterministic mode
    print("  (runs in a subprocess with CUBLAS_WORKSPACE_CONFIG=:4096:8, which must be set before cuBLAS starts)")
    code = "import sys; sys.path.insert(0, %r); import cuda_basics as c; c._determinism_demo()" % str(Path(__file__).parent)
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    print(r.stdout.rstrip() or r.stderr[-1500:])
    RESULTS["determinism"] = r.stdout


# --------------------------------------------------------------------------- sdpa
def section_sdpa() -> None:
    header("sdpa: the four scaled_dot_product_attention backends, bf16 causal, B=4 H=8 d=64")
    if needs_cuda("sdpa"):
        return
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    backends = [("math", SDPBackend.MATH), ("flash", SDPBackend.FLASH_ATTENTION),
                ("efficient", SDPBackend.EFFICIENT_ATTENTION), ("cudnn", SDPBackend.CUDNN_ATTENTION)]
    B, H, D = 4, 8, 64
    res = {}
    print("  forward ms (fwd+bwd ms)")
    print("  T      " + "".join(f"{n:>22s}" for n, _ in backends))
    for T in [512, 1024, 2048, 4096]:
        q = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn_like(q, requires_grad=True); v = torch.randn_like(q, requires_grad=True)
        row = f"  {T:<6d} "
        for name, be in backends:
            try:
                with sdpa_kernel(be):
                    fwd = cuda_time_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))

                    def fb():
                        F.scaled_dot_product_attention(q, k, v, is_causal=True).sum().backward()
                    both = cuda_time_ms(fb)
                row += f"{fwd:10.3f} ({both:8.3f})"
                res[f"{name}_{T}"] = dict(fwd=fwd, fwd_bwd=both)
            except RuntimeError as e:
                row += f"{'n/a':>22s}"
                res[f"{name}_{T}"] = str(e).splitlines()[0][:80]
        print(row)
    flops = 4 * B * H * 4096 * 4096 * D / 2                      # causal: half the square
    if isinstance(res.get("flash_4096"), dict):
        print(f"  causal T=4096 forward useful FLOPs {flops / 1e9:.1f} GFLOP -> flash {flops / (res['flash_4096']['fwd'] * 1e-3) / 1e12:.1f} TFLOPS")
    print(f"  default enabled: flash={torch.backends.cuda.flash_sdp_enabled()} mem_efficient={torch.backends.cuda.mem_efficient_sdp_enabled()} "
          f"math={torch.backends.cuda.math_sdp_enabled()} cudnn={torch.backends.cuda.cudnn_sdp_enabled()}")
    RESULTS["sdpa"] = res
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- fp8
def section_fp8() -> None:
    header("fp8: a cuBLAS fp8 GEMM through torch._scaled_mm, and Transformer Engine if installed")
    if needs_cuda("fp8"):
        return
    n = 8192
    a = torch.randn(n, n, device="cuda"); b = torch.randn(n, n, device="cuda")
    res = {}
    try:
        a8 = a.to(torch.float8_e4m3fn); b8 = b.t().contiguous().to(torch.float8_e4m3fn).t()   # column-major B
        sa = torch.tensor(1.0, device="cuda"); sb = torch.tensor(1.0, device="cuda")
        ms8 = cuda_time_ms(lambda: torch._scaled_mm(a8, b8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16), iters=5)
        ms16 = cuda_time_ms(lambda: a.bfloat16() @ b.bfloat16(), iters=5)
        ref = a.double() @ b.double()
        err8 = (torch._scaled_mm(a8, b8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16).double() - ref).abs().max().item() / ref.abs().max().item()
        err16 = ((a.bfloat16() @ b.bfloat16()).double() - ref).abs().max().item() / ref.abs().max().item()
        print(f"  {n}^3 bf16 GEMM  : {ms16:7.2f} ms = {2 * n**3 / (ms16 * 1e-3) / 1e12:6.1f} TFLOPS, max rel err {err16:.2e}")
        print(f"  {n}^3 fp8  GEMM  : {ms8:7.2f} ms = {2 * n**3 / (ms8 * 1e-3) / 1e12:6.1f} TFLOPS, max rel err {err8:.2e} (e4m3 inputs, per-tensor scale 1.0)")
        res.update(bf16_ms=ms16, fp8_ms=ms8, err8=err8, err16=err16)
    except Exception as e:  # noqa: BLE001
        print(f"  torch._scaled_mm failed: {str(e).splitlines()[0][:120]}")
    try:
        import transformer_engine.pytorch as te
        from transformer_engine.common.recipe import DelayedScaling, Format
        lin = te.Linear(4096, 4096, bias=False, params_dtype=torch.bfloat16).cuda()
        x = torch.randn(8192, 4096, device="cuda", dtype=torch.bfloat16)
        recipe = DelayedScaling(fp8_format=Format.HYBRID)       # e4m3 forward, e5m2 for gradients
        ref_lin = torch.nn.Linear(4096, 4096, bias=False, device="cuda", dtype=torch.bfloat16)
        ms_bf = cuda_time_ms(lambda: ref_lin(x), iters=10)
        autocast = getattr(te, "autocast", None)                 # TE >= 2.x; fp8_autocast is the older name

        def fp8_fwd():
            ctx = autocast(enabled=True, recipe=recipe) if autocast else te.fp8_autocast(enabled=True, fp8_recipe=recipe)
            with ctx:
                return lin(x)
        ms_fp8 = cuda_time_ms(fp8_fwd, iters=10)
        with torch.no_grad():
            y8 = fp8_fwd().float()
            y16 = (x @ lin.weight.t()).float()
        err = (y8 - y16).abs().max().item() / y16.abs().max().item()
        print(f"  transformer_engine {te.__version__ if hasattr(te, '__version__') else ''} te.Linear 4096x4096 on (8192, 4096): "
              f"bf16 nn.Linear {ms_bf:.3f} ms, te.Linear under fp8_autocast {ms_fp8:.3f} ms, max rel err {err:.2e}")
        res.update(te_bf16_ms=ms_bf, te_fp8_ms=ms_fp8, te_err=err)
    except Exception as e:  # noqa: BLE001
        print(f"  transformer_engine: not usable here ({type(e).__name__}: {str(e).splitlines()[0][:100]})")
    RESULTS["fp8"] = res
    torch.cuda.empty_cache()


# --------------------------------------------------------------------------- nvcc
VECTOR_ADD_CU = r"""
#include <cstdio>
#include <cuda_runtime.h>

// One thread per element. blockIdx/blockDim/threadIdx are built-in variables.
__global__ void vector_add(const float* x, const float* y, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // global index of this thread
    if (i < n) out[i] = x[i] + y[i];                 // the mask: the last block is partial
}

int run(int n) {
    size_t bytes = (size_t)n * sizeof(float);
    float *hx = (float*)malloc(bytes), *hy = (float*)malloc(bytes), *hout = (float*)malloc(bytes);
    for (int i = 0; i < n; i++) { hx[i] = i; hy[i] = 2.0f * i; }
    float *dx, *dy, *dout;
    cudaMalloc(&dx, bytes); cudaMalloc(&dy, bytes); cudaMalloc(&dout, bytes);
    cudaMemcpy(dx, hx, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dy, hy, bytes, cudaMemcpyHostToDevice);
    int threads = 256, blocks = (n + threads - 1) / threads;  // grid = ceil(n / 256) blocks of 256 threads
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    vector_add<<<blocks, threads>>>(dx, dy, dout, n);          // warm-up launch
    cudaEventRecord(t0);
    for (int r = 0; r < 100; r++) vector_add<<<blocks, threads>>>(dx, dy, dout, n);
    cudaEventRecord(t1); cudaEventSynchronize(t1);
    float ms; cudaEventElapsedTime(&ms, t0, t1); ms /= 100;
    cudaMemcpy(hout, dout, bytes, cudaMemcpyDeviceToHost);
    int bad = 0; for (int i = 0; i < n; i++) if (hout[i] != 3.0f * i) bad++;
    printf("vector_add: n=%d, grid=%d blocks x %d threads, %d wrong, %.4f ms per launch, %.1f GB/s\n",
           n, blocks, threads, bad, ms, 3.0 * bytes / (ms * 1e-3) / 1e9);
    cudaError_t err = cudaGetLastError();
    printf("last CUDA error: %s\n", cudaGetErrorString(err));
    cudaFree(dx); cudaFree(dy); cudaFree(dout); free(hx); free(hy); free(hout);
    return bad != 0;
}

int main() {
    int r1 = run(1 << 20);   // 1M floats: 12 MB for three arrays, fits in the 24 MB L2
    int r2 = run(1 << 26);   // 64M floats: 768 MB, streams from DRAM
    return r1 | r2;
}
"""


def find_nvcc() -> str | None:
    for cand in [shutil.which("nvcc"), os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "nvcc"),
                 "/usr/local/cuda/bin/nvcc", "/usr/local/cuda-13.0/bin/nvcc"]:
        if cand and os.path.isfile(cand):
            return cand
    return None


def section_nvcc(out_dir: Path) -> None:
    header("nvcc: compile and run a CUDA C++ vector add")
    if needs_cuda("nvcc"):
        return
    nvcc = find_nvcc()
    if nvcc is None:
        print("  nvcc not found (set CUDA_HOME); skipping")
        return
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    src = out_dir / "vector_add.cu"; exe = out_dir / "vector_add"
    src.write_text(VECTOR_ADD_CU)
    cmd = [nvcc, f"-arch={arch}", "-O2", "-o", str(exe), str(src)]
    print("  $ " + " ".join(cmd))
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(f"  compile: {time.perf_counter() - t0:.1f} s, returncode {r.returncode}")
    if r.returncode != 0:
        print(r.stderr[-1500:]); return
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    print("  $ " + str(exe)); print("  " + r.stdout.strip().replace("\n", "\n  "))
    RESULTS["nvcc"] = dict(arch=arch, output=r.stdout)


# --------------------------------------------------------------------------- load_inline
CUDA_SRC = r"""
__global__ void fma_kernel(const float* x, const float* y, float* out, float alpha, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = alpha * x[i] + y[i];
}
torch::Tensor fma_cuda(torch::Tensor x, torch::Tensor y, double alpha) {
    TORCH_CHECK(x.is_cuda() && y.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(x.dtype() == torch::kFloat32 && x.is_contiguous() && y.is_contiguous(), "float32 contiguous only");
    auto out = torch::empty_like(x);
    int n = x.numel();
    int threads = 256, blocks = (n + threads - 1) / threads;
    fma_kernel<<<blocks, threads>>>(x.data_ptr<float>(), y.data_ptr<float>(), out.data_ptr<float>(), (float)alpha, n);
    return out;
}
"""
CPP_SRC = "torch::Tensor fma_cuda(torch::Tensor x, torch::Tensor y, double alpha);"


def section_inline(out_dir: Path) -> None:
    header("inline: torch.utils.cpp_extension.load_inline with a CUDA kernel")
    if needs_cuda("inline"):
        return
    if find_nvcc() is None:
        print("  nvcc not found; skipping"); return
    if "CUDA_HOME" not in os.environ:
        os.environ["CUDA_HOME"] = str(Path(find_nvcc()).parents[1])
    from torch.utils.cpp_extension import load_inline
    build = out_dir / "inline_build"; build.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        ext = load_inline(name="ch31_fma", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["fma_cuda"],
                          build_directory=str(build), verbose=False)
    except Exception as e:  # noqa: BLE001
        print(f"  build failed: {type(e).__name__}: {str(e)[-600:]}"); return
    print(f"  built in {time.perf_counter() - t0:.1f} s (cached in {build})")
    x = torch.randn(1 << 24, device="cuda"); y = torch.randn_like(x)
    out = ext.fma_cuda(x, y, 2.0)
    print(f"  max |fma_cuda - (2x + y)| = {(out - (2 * x + y)).abs().max().item():.1e}")
    ms_mine = cuda_time_ms(lambda: ext.fma_cuda(x, y, 2.0))
    ms_torch = cuda_time_ms(lambda: torch.add(y, x, alpha=2.0))
    nbytes = 3 * x.numel() * 4
    print(f"  16M floats: custom kernel {ms_mine:.3f} ms ({nbytes / (ms_mine * 1e-3) / 1e9:.0f} GB/s), torch.add(alpha=) {ms_torch:.3f} ms "
          f"({nbytes / (ms_torch * 1e-3) / 1e9:.0f} GB/s)")
    RESULTS["inline"] = dict(mine_ms=ms_mine, torch_ms=ms_torch)


# --------------------------------------------------------------------------- figure
def section_figure(out_dir: Path, figure: Path | None = None) -> None:
    header(f"figure: roofline of the Spark from {out_dir / 'roofline.json'}")
    path = out_dir / "roofline.json"
    if not path.exists():
        print(f"  {path} not found: run --section peak on the GPU first"); return
    data = json.loads(path.read_text())["peak"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    peak, bw = data["peak_tflops"], data["bw_gbps"]
    ai = np.logspace(-1, 4, 200)
    roof = np.minimum(peak, ai * bw / 1e3)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(ai, roof, color="black", lw=2, label=f"roofline: min({peak:.0f} TFLOPS, {bw:.0f} GB/s x AI)")
    ax.axvline(data["ridge"], color="gray", ls=":", lw=1)
    ax.text(data["ridge"] * 1.1, 0.05, f"ridge {data['ridge']:.0f} FLOP/B", color="gray", fontsize=8)
    for i, (name, p) in enumerate(data["points"].items()):
        ax.plot(p["ai"], p["tflops"], "o", ms=7)
        label = name.split(" (")[0].replace(" eager, 2 kernels (4096^2) bf16", " (2 kernels)").replace(" 1 kernel bf16", " (1 kernel)")
        dy = -12 if i % 2 == 0 else 8                       # alternate above / below so neighbours do not overlap
        ax.annotate(label, (p["ai"], p["tflops"]), textcoords="offset points", xytext=(6, dy), fontsize=8)
    ax.set_xlabel("arithmetic intensity (FLOP per byte of DRAM traffic)")
    ax.set_ylabel("achieved TFLOPS")
    ax.set_title("DGX Spark (GB10) roofline, measured with torch (bf16)")
    ax.set_ylim(0.03, peak * 3); ax.grid(True, which="both", alpha=0.3); ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    dest = Path(figure) if figure else out_dir / "ch31_roofline.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=130)
    print(f"  wrote {dest}")


# --------------------------------------------------------------------------- main
SECTIONS = ["props", "peak", "sync", "streams", "pinned", "allocator", "tf32", "cudnn", "determinism",
            "sdpa", "fp8", "nvcc", "inline", "figure"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--section", nargs="+", default=["all"], choices=SECTIONS + ["all"])
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--figure", default=None,
                    help="PNG written by --section figure (default: <out>/ch31_roofline.png)")
    args = ap.parse_args(argv)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    chosen = SECTIONS[:-1] if args.section == ["all"] else args.section
    if HAS_CUDA:
        print(f"device: {torch.cuda.get_device_name(0)}")
    else:
        print("device: none (CPU only) -- every GPU section below prints 'needs CUDA'")
    for s in chosen:
        fn = globals()[f"section_{s}"]
        if s == "figure":
            fn(out_dir, args.figure)
        else:
            fn(out_dir) if s in ("nvcc", "inline") else fn()
    if "peak" in chosen and "peak" in RESULTS:
        (out_dir / "roofline.json").write_text(json.dumps({"peak": RESULTS["peak"]}, indent=1))
        print(f"\nwrote {out_dir / 'roofline.json'}")
    if HAS_CUDA and RESULTS:
        (out_dir / "cuda_basics_results.json").write_text(json.dumps(RESULTS, indent=1, default=str))


if __name__ == "__main__":
    main()
