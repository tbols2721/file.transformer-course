#!/usr/bin/env python
"""Chapter 31: three Triton kernels, each checked against PyTorch.

  1. vector add                       (the "hello world": program ids, arange, masks, load/store)
  2. fused row softmax                (one program per row; one read, one write)
  3. fused attention forward          (FlashAttention's online softmax over K/V tiles, Chapter 25.2)

Run on a GPU:
    python code/nvidia/triton_kernels.py                 # correctness checks + benchmarks vs torch / SDPA
    python code/nvidia/triton_kernels.py --sweep         # block-size / num_warps sweep + triton.autotune
    python code/nvidia/triton_kernels.py --dump-inductor # the Triton code torch.compile generates for RMSNorm / SwiGLU
On a CPU with Triton's interpreter (slow, correctness only, no bf16):
    TRITON_INTERPRET=1 python code/nvidia/triton_kernels.py
Without Triton, or on CPU without TRITON_INTERPRET=1, the script prints why and exits 0.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
HAS_CUDA = torch.cuda.is_available()
try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:  # pragma: no cover
    HAS_TRITON = False
CAN_RUN = HAS_TRITON and (HAS_CUDA or INTERPRET)
DEVICE = "cuda" if HAS_CUDA else "cpu"
REPO = Path(__file__).resolve().parents[2]

if HAS_TRITON:
    # ------------------------------------------------------------------ kernel 1: vector add
    @triton.jit
    def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(axis=0)                     # which block of the grid am I?
        offs = pid * BLOCK + tl.arange(0, BLOCK)        # the BLOCK element indices this program owns
        mask = offs < n                                 # the last block may run past the end
        x = tl.load(x_ptr + offs, mask=mask)            # (BLOCK,) gather from global memory
        y = tl.load(y_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, x + y, mask=mask)      # one fused read-read-add-write

    # ------------------------------------------------------------------ kernel 2: fused row softmax
    @triton.jit
    def softmax_kernel(x_ptr, out_ptr, n_cols, stride_row, BLOCK: tl.constexpr):
        row = tl.program_id(0)                          # one program per row
        cols = tl.arange(0, BLOCK)                      # BLOCK >= n_cols, power of two
        mask = cols < n_cols
        x = tl.load(x_ptr + row * stride_row + cols, mask=mask, other=-float("inf"))  # (BLOCK,)
        x = x.to(tl.float32)                            # do the math in fp32 whatever the storage dtype
        m = tl.max(x, axis=0)                           # row max (a reduction across the block)
        e = tl.exp(x - m)                               # masked lanes: exp(-inf) = 0
        s = tl.sum(e, axis=0)
        y = e / s
        tl.store(out_ptr + row * stride_row + cols, y.to(out_ptr.dtype.element_ty), mask=mask)

    # ------------------------------------------------------------------ kernel 3: fused attention forward
    @triton.jit
    def attn_fwd_kernel(q_ptr, k_ptr, v_ptr, o_ptr, lse_ptr, T, sm_scale,
                        CAUSAL: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr):
        """q, k, v, o: contiguous (B, H, T, D). Grid = (cdiv(T, BLOCK_M), B*H).
        Each program owns BLOCK_M query rows of one (batch, head) and loops over K/V tiles of BLOCK_N rows,
        keeping the running max m_i, running sum l_i and the unnormalised output acc (Chapter 25.2)."""
        start_m = tl.program_id(0)                      # which query tile
        bh = tl.program_id(1)                           # which (batch, head)
        base = bh.to(tl.int64) * T * D                  # offset of this head's (T, D) slab
        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)   # query rows
        offs_n = tl.arange(0, BLOCK_N)                  # key rows within a tile
        offs_d = tl.arange(0, D)
        q = tl.load(q_ptr + base + offs_m[:, None] * D + offs_d[None, :],
                    mask=offs_m[:, None] < T, other=0.0)          # (BLOCK_M, D), stays in registers
        m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)        # running max per query row
        l_i = tl.zeros([BLOCK_M], tl.float32)                      # running sum of exp(s - m)
        acc = tl.zeros([BLOCK_M, D], tl.float32)                   # running sum of p @ V
        if CAUSAL:
            hi = tl.minimum((start_m + 1) * BLOCK_M, T)            # keys after this tile's last query are masked anyway
        else:
            hi = T
        for start_n in range(0, hi, BLOCK_N):
            cols = start_n + offs_n
            k = tl.load(k_ptr + base + cols[:, None] * D + offs_d[None, :],
                        mask=cols[:, None] < T, other=0.0)        # (BLOCK_N, D)
            s = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale   # (BLOCK_M, BLOCK_N) scores, fp32
            valid = cols[None, :] < T
            if CAUSAL:
                valid = valid & (cols[None, :] <= offs_m[:, None])
            s = tl.where(valid, s, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))             # (BLOCK_M,)
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)  # fully-masked rows (beyond T): avoid inf - inf
            alpha = tl.exp(m_i - m_safe)                           # rescale factor for the old totals
            p = tl.exp(s - m_safe[:, None])                        # (BLOCK_M, BLOCK_N) unnormalised weights
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(v_ptr + base + cols[:, None] * D + offs_d[None, :],
                        mask=cols[:, None] < T, other=0.0)        # (BLOCK_N, D)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
            m_i = m_new
        o = acc / l_i[:, None]
        tl.store(o_ptr + base + offs_m[:, None] * D + offs_d[None, :], o.to(o_ptr.dtype.element_ty),
                 mask=offs_m[:, None] < T)
        tl.store(lse_ptr + bh * T + offs_m, m_i + tl.log(l_i), mask=offs_m < T)   # log-sum-exp per row, for backward

    SWEEP_CONFIGS = [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps=w, num_stages=s)
                     for bm in (64, 128) for bn in (32, 64, 128) for w in (4, 8) for s in (2, 3)]
    attn_fwd_kernel_autotuned = triton.autotune(configs=SWEEP_CONFIGS, key=["T", "D", "CAUSAL"])(attn_fwd_kernel)


# ---------------------------------------------------------------------- Python wrappers
def triton_add(x: torch.Tensor, y: torch.Tensor, BLOCK: int = 1024) -> torch.Tensor:
    assert x.shape == y.shape and x.is_contiguous() and y.is_contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    grid = (triton.cdiv(n, BLOCK),)                     # one program per BLOCK elements
    add_kernel[grid](x, y, out, n, BLOCK=BLOCK)
    return out


def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    """Row softmax of a 2-D tensor (any dtype; fp32 math inside)."""
    assert x.dim() == 2 and x.is_contiguous()
    rows, cols = x.shape
    BLOCK = triton.next_power_of_2(cols)
    num_warps = 4 if BLOCK <= 2048 else (8 if BLOCK <= 8192 else 16)
    out = torch.empty_like(x)
    softmax_kernel[(rows,)](x, out, cols, x.stride(0), BLOCK=BLOCK, num_warps=num_warps)
    return out


def triton_attention(q, k, v, causal=True, BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=2, autotune=False):
    """q, k, v: (B, H, T, D) contiguous, D a power of two in [16, 128]. Returns (o, lse)."""
    B, H, T, D = q.shape
    assert k.shape == q.shape == v.shape and q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    assert D in (16, 32, 64, 128), "head dim must be a power of two between 16 and 128"
    o = torch.empty_like(q)
    lse = torch.empty(B, H, T, device=q.device, dtype=torch.float32)
    sm_scale = 1.0 / math.sqrt(D)
    if autotune:
        grid = lambda meta: (triton.cdiv(T, meta["BLOCK_M"]), B * H)  # noqa: E731
        attn_fwd_kernel_autotuned[grid](q, k, v, o, lse, T, sm_scale, CAUSAL=causal, D=D)
    else:
        grid = (triton.cdiv(T, BLOCK_M), B * H)
        attn_fwd_kernel[grid](q, k, v, o, lse, T, sm_scale, CAUSAL=causal, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, D=D,
                              num_warps=num_warps, num_stages=num_stages)
    return o, lse


def naive_attention(q, k, v, causal=True):
    """Chapter 19 Step 3's scores -> mask -> softmax -> @ v, as a reference."""
    T = q.shape[-2]
    s = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])              # (B, H, T, T)
    if causal:
        mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
        s = s.masked_fill(~mask, float("-inf"))
    return torch.softmax(s.float(), dim=-1).to(q.dtype) @ v


# ---------------------------------------------------------------------- timing
def time_ms(fn, iters=20, warmup=3):
    for _ in range(warmup):
        fn()
    if HAS_CUDA:
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record(); torch.cuda.synchronize()
        return s.elapsed_time(e) / iters
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) * 1e3 / iters


# ---------------------------------------------------------------------- checks and benchmarks
def check_all() -> None:
    dt = torch.float32 if (INTERPRET and not HAS_CUDA) else torch.bfloat16
    torch.manual_seed(0)
    print(f"--- correctness (device={DEVICE}, interpreter={INTERPRET}, dtype={dt}) ---")
    n = 10_000 if INTERPRET else 1 << 24
    x = torch.randn(n, device=DEVICE, dtype=dt); y = torch.randn_like(x)
    print(f"  add     n={n:>9,}: max |triton - torch| = {(triton_add(x, y) - (x + y)).abs().max().item():.1e}")
    rows, cols = (64, 1000) if INTERPRET else (4096, 4096)
    x2 = torch.randn(rows, cols, device=DEVICE, dtype=dt)
    err = (triton_softmax(x2).float() - torch.softmax(x2.float(), -1)).abs().max().item()
    print(f"  softmax ({rows} x {cols}, non-power-of-2 cols={cols & (cols - 1) != 0}): max |triton - torch| = {err:.1e}")
    B, H, T, D = (1, 2, 100, 32) if INTERPRET else (2, 4, 1000, 64)
    bm = bn = 16 if INTERPRET else 64
    for causal in (True, False):
        q = torch.randn(B, H, T, D, device=DEVICE, dtype=dt); k = torch.randn_like(q); v = torch.randn_like(q)
        o, lse = triton_attention(q, k, v, causal=causal, BLOCK_M=bm, BLOCK_N=bn)
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=causal)
        naive = naive_attention(q, k, v, causal=causal)
        s = (q.float() @ k.float().transpose(-2, -1)) / math.sqrt(D)
        if causal:
            s = s.masked_fill(~torch.ones(T, T, dtype=torch.bool, device=q.device).tril(), float("-inf"))
        lse_ref = torch.logsumexp(s, -1)
        print(f"  attention B{B} H{H} T{T} D{D} causal={causal!s:5s} tiles {bm}x{bn}: "
              f"max |triton - sdpa(fp32)| = {(o.float() - ref).abs().max().item():.1e}, "
              f"max |naive - sdpa(fp32)| = {(naive.float() - ref).abs().max().item():.1e}, "
              f"max |lse - logsumexp| = {(lse - lse_ref).abs().max().item():.1e}")


def bench() -> None:
    if not HAS_CUDA:
        print("--- benchmarks need CUDA (the interpreter is for correctness only) ---"); return
    print("\n--- benchmarks (bf16) ---")
    n = 1 << 26
    x = torch.randn(n, device="cuda", dtype=torch.bfloat16); y = torch.randn_like(x)
    t_tr, t_pt = time_ms(lambda: triton_add(x, y)), time_ms(lambda: x + y)
    gb = 3 * n * 2 / 1e9
    print(f"  add 64M bf16     : triton {t_tr:.3f} ms ({gb / (t_tr * 1e-3):.0f} GB/s)   torch {t_pt:.3f} ms ({gb / (t_pt * 1e-3):.0f} GB/s)")
    for rows, cols in [(4096, 4096), (8192, 1024), (32768, 128)]:
        x2 = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
        t_tr, t_pt = time_ms(lambda: triton_softmax(x2)), time_ms(lambda: torch.softmax(x2, -1))
        gb = 2 * rows * cols * 2 / 1e9
        print(f"  softmax {rows:>5d}x{cols:<5d}: triton {t_tr:.3f} ms ({gb / (t_tr * 1e-3):.0f} GB/s)   torch {t_pt:.3f} ms ({gb / (t_pt * 1e-3):.0f} GB/s)")
    B, H, D = 4, 8, 64
    print(f"  attention forward, causal, B={B} H={H} D={D}, bf16; TFLOPS counts the causal half: 2*T^2*D per head")
    print("  T      naive torch      SDPA (flash)     triton 64x64 w4    triton autotuned")
    for T in (1024, 4096):
        q = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16); k = torch.randn_like(q); v = torch.randn_like(q)
        flops = 2 * 2 * B * H * T * T * D / 2
        t_naive = time_ms(lambda: naive_attention(q, k, v), iters=5)
        t_sdpa = time_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True))
        t_tr = time_ms(lambda: triton_attention(q, k, v))
        t_auto = time_ms(lambda: triton_attention(q, k, v, autotune=True))
        cfg = attn_fwd_kernel_autotuned.best_config
        tf = lambda ms: flops / (ms * 1e-3) / 1e12  # noqa: E731
        print(f"  {T:<5d} {t_naive:7.3f} ms {tf(t_naive):5.1f}T  {t_sdpa:7.3f} ms {tf(t_sdpa):5.1f}T  "
              f"{t_tr:7.3f} ms {tf(t_tr):5.1f}T   {t_auto:7.3f} ms {tf(t_auto):5.1f}T  "
              f"(best: BLOCK_M={cfg.kwargs['BLOCK_M']} BLOCK_N={cfg.kwargs['BLOCK_N']} warps={cfg.num_warps} stages={cfg.num_stages})")
        err = (triton_attention(q, k, v)[0].float() - F.scaled_dot_product_attention(q, k, v, is_causal=True).float()).abs().max().item()
        print(f"         max |triton - sdpa| (both bf16) = {err:.1e}")


def sweep() -> None:
    if not HAS_CUDA:
        print("--- sweep needs CUDA ---"); return
    B, H, T, D = 4, 8, 4096, 64
    q = torch.randn(B, H, T, D, device="cuda", dtype=torch.bfloat16); k = torch.randn_like(q); v = torch.randn_like(q)
    print(f"\n--- block-size sweep, causal attention forward B={B} H={H} T={T} D={D} bf16 (ms) ---")
    print("  BLOCK_M BLOCK_N warps stages      ms")
    for cfg in SWEEP_CONFIGS:
        bm, bn = cfg.kwargs["BLOCK_M"], cfg.kwargs["BLOCK_N"]
        try:
            ms = time_ms(lambda: triton_attention(q, k, v, BLOCK_M=bm, BLOCK_N=bn, num_warps=cfg.num_warps,
                                                  num_stages=cfg.num_stages), iters=10)
            print(f"  {bm:7d} {bn:7d} {cfg.num_warps:5d} {cfg.num_stages:6d} {ms:8.3f}")
        except Exception as e:  # noqa: BLE001
            print(f"  {bm:7d} {bn:7d} {cfg.num_warps:5d} {cfg.num_stages:6d}   failed: {type(e).__name__}")
    t = time_ms(lambda: triton_attention(q, k, v, autotune=True))
    c = attn_fwd_kernel_autotuned.best_config
    print(f"  triton.autotune picked BLOCK_M={c.kwargs['BLOCK_M']} BLOCK_N={c.kwargs['BLOCK_N']} warps={c.num_warps} "
          f"stages={c.num_stages}: {t:.3f} ms;  SDPA flash: {time_ms(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)):.3f} ms")


def dump_inductor(out_dir: Path) -> None:
    if not HAS_CUDA:
        print("--- --dump-inductor needs CUDA (inductor's GPU backend emits Triton) ---"); return
    from torch._inductor.utils import run_and_get_triton_code
    out_dir.mkdir(parents=True, exist_ok=True)

    def rmsnorm(x, w, eps=1e-6):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps).to(x.dtype) * w

    def swiglu(x, w1, w3):
        return F.silu(x @ w1.t()) * (x @ w3.t())
    x = torch.randn(8192, 4096, device="cuda", dtype=torch.bfloat16)
    w = torch.ones(4096, device="cuda", dtype=torch.bfloat16)
    w1 = torch.randn(11008, 4096, device="cuda", dtype=torch.bfloat16) * 0.01; w3 = torch.randn_like(w1) * 0.01
    print("\n--- what inductor generates ---")
    for name, fn, args in [("rmsnorm", rmsnorm, (x, w)), ("swiglu", swiglu, (x, w1, w3))]:
        compiled = torch.compile(fn)
        code = run_and_get_triton_code(compiled, *args)
        path = out_dir / f"inductor_{name}.py"
        path.write_text(code)
        kernels = [l for l in code.splitlines() if l.startswith("def triton_") or "@triton_heuristics" in l or "@triton.jit" in l]
        n_kernels = code.count("@triton.jit")
        t_eager = time_ms(lambda: fn(*args)); t_comp = time_ms(lambda: compiled(*args))
        print(f"  {name}: {n_kernels} Triton kernel(s) generated, {len(code.splitlines())} lines -> {path}")
        print(f"     eager {t_eager:.3f} ms, compiled {t_comp:.3f} ms ({t_eager / t_comp:.2f}x)")
        for l in kernels[:6]:
            print("     " + l.strip()[:110])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--dump-inductor", action="store_true")
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--out", default=str(REPO / "work" / "chapters" / "ch31"))
    args = ap.parse_args()
    if not HAS_TRITON:
        print("triton is not installed (uv pip install triton); nothing to run"); return
    if not CAN_RUN:
        print("no CUDA device and TRITON_INTERPRET is not set: run with TRITON_INTERPRET=1 for the CPU interpreter"); return
    print(f"triton {triton.__version__}, torch {torch.__version__}, device {DEVICE}, interpreter={INTERPRET}")
    check_all()
    if not args.no_bench:
        bench()
    if args.sweep:
        sweep()
    if args.dump_inductor:
        dump_inductor(Path(args.out))


if __name__ == "__main__":
    main()
