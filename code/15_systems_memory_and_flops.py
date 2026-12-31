"""
15_systems_memory_and_flops.py -- measurements for Chapter 22 (Scaling and systems).

Blocks (each prints a header; the chapter quotes the numbers by block letter):
    A  memory per parameter: weights, gradients, Adam moments, master weights; four model shapes
    B  activation memory: derived per token per layer, measured with saved_tensors_hooks
    C  the KV cache: formula vs the tensors in code/lab_gpt
    D  compute: FLOPs per token, Chapter 8.14's numbers, this CPU's matmul TFLOPS, MFU, run-time prediction
    E  activation checkpointing: saved bytes and time with/without
    F  gradient accumulation: k micro-batches with loss/k == one big batch (and the clipping caveat)
    G  torch.compile on CPU: compile time and measured speedup
    H  int8 per-channel weight quantization of the lab GPT: error bound, loss change, memory
    I  communication volume of ring all-reduce (the numbers used in the DDP section)

Run (about 2 minutes on 4 CPU threads, plus ~1 minute of torch.compile time):
    OMP_NUM_THREADS=4 python code/15_systems_memory_and_flops.py
    OMP_NUM_THREADS=4 python code/15_systems_memory_and_flops.py --skip-compile

Figures are written to tutorial/figures/sys_*.png.
"""

import argparse
import copy
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lab_gpt"))
from my_gpt import GPT, GPTConfig, generate  # noqa: E402
from train_gpt import (CharTokenizer, DEFAULT_TXT, autocast_context, get_batch,  # noqa: E402
                       load_text, lr_at, make_optimizer, split_data)

OUT = HERE.parent / "tutorial" / "figures"
GB = 1e9


# =============================================================================
# A. Memory per parameter, and the shapes we use throughout the chapter
# =============================================================================
@dataclass
class Shape:
    """Enough of an architecture to count parameters, FLOPs and cache bytes."""
    name: str
    d: int            # d_model
    L: int            # layers (decoder blocks)
    H: int            # query heads
    H_kv: int         # key/value heads
    d_ff: int         # FFN hidden width
    V: int            # vocabulary
    ffn_mats: int     # 2 (ReLU FFN) or 3 (SwiGLU)
    tied: bool        # one embedding matrix (tied head) or two
    n_params: int = 0 # filled in; the exact count if known, else the formula

    @property
    def D_k(self):
        return self.d // self.H

    def formula_params(self):
        """Decoder-only, no biases: Vd (x2 if untied) + L(2d^2 + 2 d d_kv + ffn_mats d d_ff + 2d) + d."""
        d_kv = self.H_kv * self.D_k
        per_layer = 2 * self.d ** 2 + 2 * self.d * d_kv + self.ffn_mats * self.d * self.d_ff + 2 * self.d
        emb = self.V * self.d * (1 if self.tied else 2)
        return emb + self.L * per_layer + self.d

    def kv_numbers_per_token(self):
        return 2 * self.L * self.H_kv * self.D_k                     # K and V, every layer, every KV head

    def flops_per_token_train(self, T, N=None):
        """6N for the matmuls that touch weights + 12 L T d for QK^T and AV (forward 4LTd, x3 for training)."""
        N = self.n_params if N is None else N
        return 6 * N + 12 * self.L * T * self.d


def model_shapes():
    lab = Shape("lab GPT (Ch. 19)", d=128, L=6, H=4, H_kv=2, d_ff=352, V=104, ffn_mats=3, tied=True)
    lab.n_params = GPT(GPTConfig(vocab_size=104, n_layers=6)).num_params()
    assert lab.n_params == lab.formula_params() == 1_120_896
    # The paper's base model is an encoder-decoder; the KV cache belongs to its 6 decoder layers
    # (self-attention only; cross-attention K, V are computed once per source sentence).
    paper = Shape("paper base (Ch. 7)", d=512, L=6, H=8, H_kv=8, d_ff=2048, V=37000, ffn_mats=2, tied=True)
    paper.n_params = 63_082_496                                       # Chapter 8.12 / test_transformer.py
    llama7 = Shape("7B (Llama-2-7B shape)", d=4096, L=32, H=32, H_kv=32, d_ff=11008, V=32000, ffn_mats=3, tied=False)
    llama7.n_params = llama7.formula_params()
    llama70 = Shape("70B (Llama-2-70B shape)", d=8192, L=80, H=64, H_kv=8, d_ff=28672, V=32000, ffn_mats=3, tied=False)
    llama70.n_params = llama70.formula_params()
    return [lab, paper, llama7, llama70]


# bytes per parameter for each training/inference regime
REGIMES = {
    # name: (weights, grads, Adam m, Adam v, fp32 master)
    "inference bf16": (2, 0, 0, 0, 0),
    "inference fp32": (4, 0, 0, 0, 0),
    "train fp32 + Adam": (4, 4, 4, 4, 0),
    "train bf16 mixed + Adam (fp32 master)": (2, 2, 4, 4, 4),
    "train bf16 mixed + 8-bit Adam": (2, 2, 1, 1, 4),
}


def block_A():
    print("=" * 78)
    print("A. memory per parameter (bytes) and the four shapes")
    print("=" * 78)
    shapes = model_shapes()
    for s in shapes:
        print(f"  {s.name:26s} d={s.d:5d} L={s.L:3d} H={s.H:3d} H_kv={s.H_kv:3d} D_k={s.D_k:4d} "
              f"d_ff={s.d_ff:6d} V={s.V:6d}  N={s.n_params:,}")
    print()
    print(f"  {'regime':40s} B/param " + " ".join(f"{s.name.split()[0]:>10s}" for s in shapes))
    for name, parts in REGIMES.items():
        bpp = sum(parts)
        row = " ".join(f"{s.n_params * bpp / GB:8.2f} GB" for s in shapes)
        print(f"  {name:40s} {bpp:4d}     {row}")
    return shapes


# =============================================================================
# B. Activation memory: count the bytes autograd keeps for backward
# =============================================================================
class SavedBytes:
    """Context manager: records every tensor autograd saves for backward, de-duplicated by storage."""

    def __init__(self, model):
        self.skip = {p.untyped_storage().data_ptr() for p in model.parameters()}
        self.skip |= {b.untyped_storage().data_ptr() for b in model.buffers()}
        self.storages = {}                                           # data_ptr -> nbytes
        self.n_packed = 0

    def _pack(self, x):
        self.n_packed += 1
        ptr = x.untyped_storage().data_ptr()
        if ptr not in self.skip:
            self.storages[ptr] = x.untyped_storage().nbytes()
        return x

    @staticmethod
    def _unpack(x):
        return x

    def __enter__(self):
        self.ctx = torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack)
        self.ctx.__enter__()
        return self

    def __exit__(self, *exc):
        self.ctx.__exit__(*exc)

    @property
    def bytes(self):
        return sum(self.storages.values())


def activation_bytes_formula(cfg, B, T, itemsize=4):
    """Bytes autograd keeps for backward of one training forward of the lab GPT (fp32, no dropout).

    Per token: L(10d + 4 d_ff + H T + 2) + (2d + 1) + d + V floats, plus 16 bytes of int64 ids/targets;
    per sequence: L T^2 bytes of boolean causal mask; plus one scalar. Derivation (Chapter 22.2):
      RMSNorm x2 : 2(2d + 1)      input x, normalised x, rms            (x * gain saves both: both need grads)
      attention  : 5d + H T       norm output (shared by wq, wk, wv); q and repeated k (saved by q @ k^T);
                                  softmax rows; repeated v (saved by A @ v); merged heads (saved by wo)
                                  -- RoPE saves nothing per token: x1 * cos saves cos only (cos needs no grad)
      SwiGLU     : d + 4 d_ff     norm output; w1 out (silu); silu out and w3 out (their product); product (w2)
      final norm + head + log-softmax: (2d + 1) + d + V
    """
    d, L, H, d_ff, V = cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.d_ff, cfg.vocab_size
    per_layer = 10 * d + 4 * d_ff + H * T + 2
    per_token = L * per_layer + (2 * d + 1) + d + V
    return B * T * (per_token * itemsize + 16) + L * T * T + 4


def fwd_loss(model, x, y, ctx=None):
    import contextlib
    with (ctx if ctx is not None else contextlib.nullcontext()):
        logits = model(x)                                            # (B, T, V)
    return F.cross_entropy(logits.float().flatten(0, 1), y.flatten())


def block_B(fig=True):
    print("=" * 78)
    print("B. activation memory: formula vs torch.autograd.graph.saved_tensors_hooks")
    print("=" * 78)
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=104, n_layers=6, max_seq_len=512)
    model = GPT(cfg)
    configs = [(4, 64), (8, 64), (16, 64), (4, 128), (8, 128), (16, 128), (32, 128), (4, 256), (8, 256), (4, 512)]
    rows = []
    print(f"  {'B':>3s} {'T':>4s} {'B*T':>6s} {'measured':>12s} {'formula':>12s} {'ratio':>6s} {'per token':>10s} {'attn share':>10s}")
    for B, T in configs:
        x = torch.randint(0, cfg.vocab_size, (B, T))
        y = torch.randint(0, cfg.vocab_size, (B, T))
        with SavedBytes(model) as sb:
            loss = fwd_loss(model, x, y)
        measured, predicted = sb.bytes, activation_bytes_formula(cfg, B, T)
        attn = B * T * cfg.n_layers * cfg.n_heads * T * 4            # the H*T^2 per layer term, in bytes
        rows.append((B, T, measured, predicted, attn))
        print(f"  {B:3d} {T:4d} {B * T:6d} {measured / 1e6:9.3f} MB {predicted / 1e6:9.3f} MB {measured / predicted:6.3f} "
              f"{measured / (B * T) / 1e3:7.2f} KB {attn / measured:9.1%}")
        del loss
    # the same under bf16 autocast (CPU): matmul inputs/outputs are saved in bf16
    B, T = 32, 128
    x = torch.randint(0, cfg.vocab_size, (B, T)); y = torch.randint(0, cfg.vocab_size, (B, T))
    with SavedBytes(model) as sb:
        loss = fwd_loss(model, x, y, torch.autocast("cpu", dtype=torch.bfloat16))
    print(f"  bf16 autocast, B=32 T=128: {sb.bytes / 1e6:.3f} MB saved "
          f"(fp32 was {rows[6][2] / 1e6:.3f} MB; {sb.n_packed} tensors packed)")
    if fig:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig_, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        ax = axes[0]
        for T in (64, 128, 256):
            pts = [(r[0] * r[1], r[2] / 1e6, r[3] / 1e6) for r in rows if r[1] == T]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=f"measured, T={T}")
            ax.plot([p[0] for p in pts], [p[2] for p in pts], "k--", lw=0.8)
        ax.set_xlabel("tokens per batch (B·T)"); ax.set_ylabel("bytes saved for backward (MB)")
        ax.set_title("activation memory ∝ B·T (dashed: formula)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        ax = axes[1]
        Ts = [64, 128, 256, 512]
        per_tok = [next(r[2] / (r[0] * r[1]) for r in rows if r[1] == T and r[0] == 4) / 1e3 for T in Ts]
        attn_tok = [4 * cfg.n_layers * cfg.n_heads * T / 1e3 for T in Ts]
        ax.plot(Ts, per_tok, "o-", label="measured per token")
        ax.plot(Ts, attn_tok, "s--", label="attention term 4·L·H·T bytes")
        ax.set_xlabel("T (sequence length)"); ax.set_ylabel("KB per token")
        ax.set_title("per-token memory grows with T (softmax rows)"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        fig_.tight_layout(); fig_.savefig(OUT / "sys_activation_memory.png", dpi=120); plt.close(fig_)
        print(f"  figure: {OUT / 'sys_activation_memory.png'}")
    return rows


# =============================================================================
# C. The KV cache, from the formula and from the tensors
# =============================================================================
def kv_cache_bytes(shape: Shape, T, itemsize=2):
    return shape.kv_numbers_per_token() * T * itemsize


def block_C(shapes):
    print("=" * 78)
    print("C. KV cache: 2 * L * H_kv * D_k numbers per token")
    print("=" * 78)
    print(f"  {'model':26s} {'numbers/token':>13s} {'bytes/token':>11s} {'8K ctx':>9s} {'128K ctx':>9s}  (bf16 for the big ones)")
    for s in shapes:
        item = 4 if s.n_params < 1e8 else 2
        n = s.kv_numbers_per_token()
        print(f"  {s.name:26s} {n:13,d} {n * item:9,d} B {kv_cache_bytes(s, 8192, item) / GB:7.3f} GB "
              f"{kv_cache_bytes(s, 131072, item) / GB:7.2f} GB")
    # measure on the lab model
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=104, n_layers=6, max_seq_len=512))
    prompt = torch.randint(0, 104, (1, 100))
    cache = model.new_cache()
    with torch.no_grad():
        model(prompt, cache)                                         # fills the cache with 100 positions
    nbytes = sum(c["k"].numel() * c["k"].element_size() + c["v"].numel() * c["v"].element_size() for c in cache)
    T_cached = cache[0]["k"].size(2)
    print(f"  lab GPT cache after a 100-token prompt: k shape {tuple(cache[0]['k'].shape)} per layer, "
          f"{nbytes:,} bytes = {nbytes / T_cached:.0f} B/token; formula {shapes[0].kv_numbers_per_token() * 4} B/token")
    assert nbytes == shapes[0].kv_numbers_per_token() * 4 * T_cached
    # weights vs cache crossover: at what context does the cache equal the weights (bf16 both)?
    for s in shapes[2:]:
        crossover = s.n_params * 2 / (s.kv_numbers_per_token() * 2)
        print(f"  {s.name}: cache == weights at {crossover:,.0f} tokens of context (one sequence)")


# =============================================================================
# D. Compute: FLOPs per token, MFU, run-time prediction
# =============================================================================
def paper_flops_estimate(hours, n_gpus=8, tflops=9.5e12):
    return hours * 3600 * n_gpus * tflops


def bench_matmul(n=2048, dtype=torch.float32, device="cpu", reps=5):
    a = torch.randn(n, n, dtype=dtype, device=device)
    b = torch.randn(n, n, dtype=dtype, device=device)
    for _ in range(2):
        (a @ b)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        (a @ b)
    if device == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / reps
    return 2 * n ** 3 / dt, dt


def time_train_steps(model, opt, B, T, V, n_steps, ctx=None, warm=2):
    """Average seconds per training step (forward + loss + backward + clip + AdamW step)."""
    xs = [(torch.randint(0, V, (B, T)), torch.randint(0, V, (B, T))) for _ in range(n_steps + warm)]
    times = []
    for i, (x, y) in enumerate(xs):
        t0 = time.perf_counter()
        loss = fwd_loss(model, x, y, ctx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if i >= warm:
            times.append(time.perf_counter() - t0)
    return sum(times) / len(times)


def block_D(shapes):
    print("=" * 78)
    print("D. compute: FLOPs per token, Chapter 8.14, this CPU's matmul rate, MFU")
    print("=" * 78)
    lab, paper = shapes[0], shapes[1]
    # Chapter 8.14's numbers
    base = paper_flops_estimate(12); big = paper_flops_estimate(3.5 * 24)
    six_nd = 6 * paper.n_params * (100_000 * 50_000)
    print(f"  paper's estimate: base 12 h x 8 GPUs x 9.5 TFLOPS = {base:.2e} FLOPs; big 3.5 d = {big:.2e}")
    print(f"  6ND for base: 6 x {paper.n_params:,} x 5e9 tokens = {six_nd:.2e} FLOPs")
    for T in (128, 1024, 8192, 131072):
        print(f"  7B shape, T={T:6d}: 6N = {6 * shapes[2].n_params / 1e9:7.2f} GFLOP/token, "
              f"attention 12LTd = {12 * shapes[2].L * T * shapes[2].d / 1e9:7.2f} GFLOP/token "
              f"({12 * shapes[2].L * T * shapes[2].d / (6 * shapes[2].n_params):5.1%} of 6N)")
    T = 128
    lab_fpt = lab.flops_per_token_train(T)
    print(f"  lab GPT, T=128: 6N = {6 * lab.n_params:,} + 12LTd = {12 * lab.L * T * lab.d:,} "
          f"= {lab_fpt:,} FLOPs/token; x 4096 tokens/step = {lab_fpt * 4096 / 1e9:.2f} GFLOP/step")
    # matmul rate of this CPU
    res = {}
    for dtype in (torch.float32, torch.bfloat16):
        flops, dt = bench_matmul(2048, dtype)
        res[dtype] = flops
        print(f"  2048^3 matmul {str(dtype):15s}: {dt * 1e3:7.1f} ms -> {flops / 1e12:.3f} TFLOPS "
              f"({torch.get_num_threads()} threads)")
    flops_small, _ = bench_matmul(128, torch.float32, reps=200)
    print(f"  128^3 matmul fp32: {flops_small / 1e12:.3f} TFLOPS (small matmuls cannot use the machine)")
    # training step of the lab GPT: achieved FLOPS and MFU
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=104, n_layers=6, max_seq_len=128)
    model = GPT(cfg)
    opt = make_optimizer(model, 1e-3, 0.1)
    out = {}
    for label, ctx, peak in (("fp32", None, res[torch.float32]),
                             ("bf16 autocast", torch.autocast("cpu", dtype=torch.bfloat16), res[torch.bfloat16])):
        sec = time_train_steps(model, opt, 32, T, cfg.vocab_size, n_steps=10, ctx=ctx)
        achieved = lab_fpt * 4096 / sec
        out[label] = (sec, achieved, achieved / peak)
        print(f"  lab GPT step (B=32, T=128, {label:13s}): {sec * 1e3:6.1f} ms/step, {4096 / sec:8.0f} tok/s, "
              f"{achieved / 1e9:6.1f} GFLOPS achieved = {achieved / peak:5.1%} of the {peak / 1e12:.2f} TFLOPS matmul rate")
    # the pencil-and-paper prediction, then the real run (immediately, so the machine load is the same)
    sec = out["bf16 autocast"][0]
    print(f"  prediction: 200 bf16 steps x {sec * 1e3:.1f} ms/step = {200 * sec:.1f} s; now running them ...")
    trained = train_lab_gpt(200)
    train_s = trained[-1]
    print(f"  measured: {train_s:.1f} s for 200 steps = {train_s / 200 * 1e3:.1f} ms/step "
          f"(ratio measured/predicted {train_s / (200 * sec):.2f}; the real loop also samples batches and logs)")
    return out, res, trained


# =============================================================================
# E. Activation checkpointing
# =============================================================================
class CheckpointedGPT(GPT):
    """Same model; each block is recomputed in backward instead of stored."""

    def forward(self, idx, cache=None):
        from torch.utils.checkpoint import checkpoint
        B, T = idx.shape
        cos, sin = self.cos[:T], self.sin[:T]
        x = self.embed(idx)
        for block in self.blocks:
            x = checkpoint(block, x, cos, sin, use_reentrant=False)  # stores x, recomputes the block in backward
        return self.head(self.norm(x))


def block_E():
    print("=" * 78)
    print("E. activation checkpointing: store the block input, recompute the rest in backward")
    print("=" * 78)
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=104, n_layers=6, max_seq_len=256)
    plain = GPT(cfg)
    ckpt = CheckpointedGPT(cfg)
    ckpt.load_state_dict(plain.state_dict())
    B, T = 16, 128
    x = torch.randint(0, 104, (B, T)); y = torch.randint(0, 104, (B, T))
    res = {}
    for name, m in (("plain", plain), ("checkpointed", ckpt)):
        with SavedBytes(m) as sb:
            loss = fwd_loss(m, x, y)
        saved = sb.bytes
        # time forward + backward (median of 10, after one warm-up)
        ts = []
        for _ in range(11):
            t0 = time.perf_counter()
            loss = fwd_loss(m, x, y); loss.backward()
            ts.append(time.perf_counter() - t0)
            m.zero_grad(set_to_none=True)
        res[name] = (saved, sorted(ts[1:])[5])
        print(f"  {name:13s}: {saved / 1e6:8.3f} MB saved in forward, fwd+bwd {res[name][1] * 1e3:6.1f} ms")
    # gradients must be identical
    fwd_loss(plain, x, y).backward(); fwd_loss(ckpt, x, y).backward()
    maxdiff = max((p.grad - q.grad).abs().max().item() for p, q in zip(plain.parameters(), ckpt.parameters()))
    per_block_input = B * T * cfg.d_model * 4 * cfg.n_layers
    print(f"  ratio saved: {res['plain'][0] / res['checkpointed'][0]:.2f}x less memory; time {res['checkpointed'][1] / res['plain'][1]:.2f}x; "
          f"max |grad diff| {maxdiff:.1e}")
    print(f"  checkpointed = block inputs {per_block_input / 1e6:.3f} MB + embedding ids + final norm/head/log-softmax")
    return res


# =============================================================================
# F. Gradient accumulation
# =============================================================================
def block_F():
    print("=" * 78)
    print("F. gradient accumulation: k micro-batches with loss/k == one batch of k*B (float64)")
    print("=" * 78)
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=104, n_layers=2, max_seq_len=64)
    model = GPT(cfg).double()
    B, T, k = 4, 32, 4
    x = torch.randint(0, 104, (k * B, T)); y = torch.randint(0, 104, (k * B, T))
    fwd_loss(model, x, y).backward()
    big = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    for i in range(k):
        (fwd_loss(model, x[i * B:(i + 1) * B], y[i * B:(i + 1) * B]) / k).backward()
    acc = [p.grad.clone() for p in model.parameters()]
    maxdiff = max((a - b).abs().max().item() for a, b in zip(big, acc))
    print(f"  max |grad(big batch) - sum_i grad(micro_i)/k| = {maxdiff:.2e}  (k={k}, B={B}, T={T}, float64)")
    # the caveat: clipping each micro-batch is NOT the same as clipping the accumulated gradient
    model.zero_grad(set_to_none=True)
    clip = 0.5
    for i in range(k):
        (fwd_loss(model, x[i * B:(i + 1) * B], y[i * B:(i + 1) * B]) / k).backward()
    norm_acc = torch.nn.utils.clip_grad_norm_(model.parameters(), clip).item()
    after_acc = torch.sqrt(sum(p.grad.pow(2).sum() for p in model.parameters())).item()
    model.zero_grad(set_to_none=True)
    per_micro = []
    g_sum = [torch.zeros_like(p) for p in model.parameters()]
    for i in range(k):
        (fwd_loss(model, x[i * B:(i + 1) * B], y[i * B:(i + 1) * B]) / k).backward()
        per_micro.append(torch.nn.utils.clip_grad_norm_(model.parameters(), clip / k).item())  # clip each piece
        for g, p in zip(g_sum, model.parameters()):
            g += p.grad
        model.zero_grad(set_to_none=True)
    wrong = torch.sqrt(sum(g.pow(2).sum() for g in g_sum)).item()
    print(f"  accumulated gradient norm {norm_acc:.4f} -> clipped to {after_acc:.4f}; "
          f"clipping each micro-batch instead gives norm {wrong:.4f} (a different direction, not just a different scale)")
    return maxdiff


# =============================================================================
# G. torch.compile on CPU
# =============================================================================
def try_compile_step(model, opt, B, T, V, ctx, backend):
    """Compile with the given backend; return (compile seconds, steady ms/step) or raise."""
    cmodel = torch.compile(model, backend=backend)
    x = torch.randint(0, V, (B, T)); y = torch.randint(0, V, (B, T))
    t0 = time.perf_counter()
    loss = fwd_loss(cmodel, x, y, ctx); loss.backward()                 # first call: graph capture (+ codegen)
    compile_s = time.perf_counter() - t0
    opt.zero_grad(set_to_none=True)
    return compile_s, time_train_steps(cmodel, opt, B, T, V, n_steps=10, ctx=ctx)


def block_G():
    print("=" * 78)
    print("G. torch.compile on CPU: graph capture, compile time, steady-state speed")
    print("=" * 78)
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=104, n_layers=6, max_seq_len=128)
    model = GPT(cfg)
    opt = make_optimizer(model, 1e-3, 0.1)
    B, T = 32, 128
    out = {}
    for label, ctx in (("fp32", None), ("bf16 autocast", torch.autocast("cpu", dtype=torch.bfloat16))):
        eager = time_train_steps(model, opt, B, T, 104, n_steps=10, ctx=ctx)
        print(f"  {label:13s}: eager {eager * 1e3:6.1f} ms/step")
        for backend in ("inductor", "aot_eager"):
            torch._dynamo.reset()
            try:
                compile_s, compiled = try_compile_step(model, opt, B, T, 104, ctx, backend)
                out[(label, backend)] = (eager, compiled, compile_s)
                print(f"      backend={backend:9s}: compiled {compiled * 1e3:6.1f} ms/step ({eager / compiled:.2f}x eager), "
                      f"first step (capture + compile) {compile_s:.1f} s")
            except Exception as e:                                  # inductor's CPU backend needs Python.h + g++
                first = str(e).strip().splitlines()[0][:60]
                why = "; Python.h (python3-dev headers) not found on this machine" if "Python.h" in str(e) else ""
                print(f"      backend={backend:9s}: FAILED ({first}{why})")
                out[(label, backend)] = None
        torch._dynamo.reset()
    # how many graphs does dynamo capture, and why does it break?
    try:
        explain = torch._dynamo.explain(model)(torch.randint(0, 104, (B, T)))
        print(f"  dynamo explain (forward): {explain.graph_count} graph(s), {explain.graph_break_count} graph break(s), "
              f"{sum(len(g.graph.nodes) for g in explain.graphs)} nodes")
        for r in explain.break_reasons[:3]:
            print(f"    break: {str(r.reason)[:100]}")
    except Exception as e:  # pragma: no cover
        print(f"  dynamo explain failed: {e}")
    torch._dynamo.reset()
    return out


# =============================================================================
# H. int8 weight quantization (symmetric, absmax, per output channel)
# =============================================================================
def quantize_absmax(w, bits=8):
    """Symmetric per-row (per output channel) quantization: q = round(w / s), s = absmax / qmax."""
    qmax = 2 ** (bits - 1) - 1                                     # 127 for int8, 7 for int4
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax   # (out, 1)
    q = torch.round(w / scale).clamp(-qmax, qmax)
    q = q.to(torch.int8)                                           # int4 values also fit in an int8 container
    return q, scale


def dequantize(q, scale):
    return q.float() * scale


@torch.no_grad()
def quantize_model_(model, bits=8):
    """Replace every 2-D weight by its dequantized int-b version in place; return (int bytes, fp32 bytes)."""
    int_bytes = fp32_bytes = 0
    max_err_over_bound = 0.0
    seen = set()
    for name, p in model.named_parameters():
        if p.dim() != 2 or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        q, s = quantize_absmax(p.data, bits)
        w_hat = dequantize(q, s)
        bound = s / 2                                              # |w - w_hat| <= scale / 2 (rounding)
        max_err_over_bound = max(max_err_over_bound, ((p.data - w_hat).abs() / bound).max().item())
        int_bytes += q.numel() * (bits / 8) + s.numel() * 4
        fp32_bytes += p.numel() * 4
        p.copy_(w_hat)
    return int_bytes, fp32_bytes, max_err_over_bound


def train_lab_gpt(steps=200, B=32, T=128, seed=0, log_every=50):
    torch.manual_seed(seed)
    text = load_text(DEFAULT_TXT)
    tok = CharTokenizer(sorted(set(text)))
    train, val = split_data(tok.encode(text))
    cfg = GPTConfig(vocab_size=tok.vocab_size, d_model=128, n_layers=6, n_heads=4, n_kv_heads=2, d_ff=352, max_seq_len=T)
    model = GPT(cfg)
    opt = make_optimizer(model, 1e-3, 0.1)
    ctx = autocast_context("cpu")
    t0 = time.perf_counter()
    for step in range(steps):
        lr = lr_at(step, 1e-3, 1e-4, 50, steps)
        for g in opt.param_groups:
            g["lr"] = lr
        x, y = get_batch(train, T, B)
        loss = fwd_loss(model, x, y, ctx)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        if (step + 1) % log_every == 0:
            print(f"      step {step + 1:4d} loss {loss.item():.3f} lr {lr:.2e} {time.perf_counter() - t0:5.1f}s")
    return model, tok, train, val, time.perf_counter() - t0


@torch.no_grad()
def val_loss(model, val, T=128, B=32, n=20):
    model.eval()
    g = torch.Generator().manual_seed(1234)
    losses = []
    for _ in range(n):
        x, y = get_batch(val, T, B, generator=g)
        losses.append(fwd_loss(model, x, y).item())
    model.train()
    return sum(losses) / n


def block_H(trained):
    print("=" * 78)
    print("H. int8 / int4 per-channel weight quantization of the lab GPT trained in block D")
    print("=" * 78)
    model, tok, train, val, train_s = trained
    base = val_loss(model, val)
    x, y = get_batch(val, 128, 8, generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        logits_fp32 = model(x).float()
    print(f"  fp32 val loss {base:.4f}")
    results = {}
    for bits in (8, 4):
        q = copy.deepcopy(model)
        int_bytes, fp32_bytes, err_ratio = quantize_model_(q, bits)
        vl = val_loss(q, val)
        with torch.no_grad():
            logits_q = q(x).float()
        dlog = (logits_q - logits_fp32).abs().mean().item()
        agree = (logits_q.argmax(-1) == logits_fp32.argmax(-1)).float().mean().item()
        results[bits] = (vl, int_bytes, fp32_bytes, err_ratio, dlog, agree)
        print(f"  int{bits}: val loss {vl:.4f} ({vl - base:+.4f}), weights {fp32_bytes / 1e6:.3f} MB -> {int_bytes / 1e6:.3f} MB "
              f"({fp32_bytes / int_bytes:.2f}x), max |w - w_hat| / (scale/2) = {err_ratio:.3f}, "
              f"mean |logit change| {dlog:.4f}, top-1 agreement {agree:.1%}")
    return base, results, train_s


# =============================================================================
# I. communication volume of data-parallel training
# =============================================================================
def ring_allreduce_bytes_per_rank(n_bytes, world):
    """Reduce-scatter + all-gather, each (world-1) steps of n/world bytes: 2 (n-1)/n * bytes sent per rank."""
    return 2 * (world - 1) / world * n_bytes


def block_I(shapes):
    print("=" * 78)
    print("I. ring all-reduce: bytes sent per rank per step = 2 (n-1)/n x gradient bytes")
    print("=" * 78)
    for s in shapes:
        for item, label in ((4, "fp32"), (2, "bf16")):
            g = s.n_params * item
            print(f"  {s.name:26s} grads {label}: {g / GB:7.3f} GB; per rank per step n=2: {ring_allreduce_bytes_per_rank(g, 2) / GB:7.3f} GB, "
                  f"n=8: {ring_allreduce_bytes_per_rank(g, 8) / GB:7.3f} GB, n=1024: {ring_allreduce_bytes_per_rank(g, 1024) / GB:7.3f} GB")
    # time at a given link bandwidth vs compute time at a given rate (7B, bf16 grads, 8 ranks)
    s = shapes[2]
    comm = ring_allreduce_bytes_per_rank(s.n_params * 2, 8)
    for bw in (25e9, 100e9, 900e9):
        print(f"  7B, 8 ranks, bf16 grads: {comm / GB:.1f} GB per rank at {bw / GB:.0f} GB/s = {comm / bw:.2f} s per step")
    tokens_per_rank = 2 ** 15                                      # 32K tokens per rank per step
    for rate in (100e12, 400e12):
        step_s = tokens_per_rank * s.flops_per_token_train(4096) / rate
        print(f"  compute for 32K tokens/rank at {rate / 1e12:.0f} TFLOPS achieved: {step_s:.2f} s per step")



# =============================================================================
# J. planning numbers for a 128 GB unified-memory machine (DGX Spark section)
# =============================================================================
def block_J():
    print("=" * 78)
    print("J. planning on a 128 GB unified-memory machine (DGX Spark): the three lab-GPT configs")
    print("=" * 78)
    configs = {"1.1M (lab default)": dict(d_model=128, n_layers=6, n_heads=4, n_kv_heads=2, d_ff=352, T=128),
               "10M": dict(d_model=384, n_layers=6, n_heads=6, n_kv_heads=2, d_ff=1024, T=512),
               "100M": dict(d_model=768, n_layers=12, n_heads=12, n_kv_heads=4, d_ff=2048, T=1024)}
    bf16_factor = 210.889 / 322.945                                  # measured in block B (autocast vs fp32)
    peak, mfu_lo, mfu_hi = 125e12, 0.05, 0.30                        # bf16 dense ESTIMATE for the Spark, and an MFU range
    for name, c in configs.items():
        T = c.pop("T")
        cfg = GPTConfig(vocab_size=104, max_seq_len=T, **c)
        N = GPT(cfg).num_params()
        act_tok = activation_bytes_formula(cfg, 1, T) / T             # fp32 bytes per token (formula)
        kv_tok = 2 * cfg.n_layers * cfg.n_kv_heads * (cfg.d_model // cfg.n_heads) * 2   # bf16 bytes per token
        fpt = 6 * N + 12 * cfg.n_layers * T * cfg.d_model
        print(f"  {name}: {N:,} params (char vocab), T={T}")
        print(f"      state (weights+grads+Adam, 16 B/param) {16 * N / GB:6.3f} GB; bf16 weights {2 * N / 1e6:7.1f} MB; "
              f"KV cache {kv_tok / 1e3:5.1f} KB/token bf16")
        print(f"      activations {act_tok / 1e3:5.0f} KB/token fp32, ~{act_tok * bf16_factor / 1e3:5.0f} KB bf16 autocast; "
              f"{fpt / 1e6:.0f} MFLOP/token")
        for B in (32, 64, 128, 256):
            tokens = B * T
            print(f"      batch {B:3d} x {T:4d} = {tokens:7,d} tok/step: activations {tokens * act_tok * bf16_factor / GB:6.2f} GB bf16 "
                  f"({tokens * act_tok / GB:6.2f} fp32); step = {tokens * fpt / 1e12:6.2f} TFLOP")
        lo, hi = mfu_lo * peak / fpt, mfu_hi * peak / fpt
        print(f"      ESTIMATE at {mfu_lo:.0%}-{mfu_hi:.0%} of {peak / 1e12:.0f} TFLOPS: {lo:,.0f}-{hi:,.0f} tok/s; "
              f"20 tokens/param ({20 * N / 1e6:,.0f}M tokens) takes {20 * N / hi / 60:.1f}-{20 * N / lo / 60:.1f} min")
    print("  what fits in 128 GB (weights + optimizer state only; activations come on top):")
    print(f"  {'params':>7s} {'full FT bf16+Adam (16 B)':>26s} {'LoRA (bf16 base, 2 B)':>24s} {'QLoRA (4-bit base, ~0.56 B)':>28s}")
    for n in (1e9, 7e9, 13e9, 70e9):
        full, lora, qlora = 16 * n, 2.02 * n, 0.56 * n
        fmt = lambda b: f"{b / GB:7.1f} GB {'ok' if b < 128 * GB else 'NO':3s}"
        print(f"  {n / 1e9:6.0f}B {fmt(full):>26s} {fmt(lora):>24s} {fmt(qlora):>28s}")
    for n, label in ((7e9, "7B"), (70e9, "70B")):
        print(f"  decode at batch 1 reads all weights per token: {label} bf16 = {2 * n / GB:.1f} GB -> "
              f"at 273 GB/s (vendor figure, unverified) at most {273e9 / (2 * n):.1f} tokens/s; "
              f"int4 ({0.5 * n / GB:.1f} GB): {273e9 / (0.5 * n):.1f} tokens/s")


# =============================================================================
def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-compile", action="store_true")
    ap.add_argument("--no-fig", action="store_true")
    ap.add_argument("--out", type=Path, help="write generated artifacts here instead of the author reference paths")
    args = ap.parse_args()
    if args.out is not None:
        OUT = args.out
        args.out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"torch {torch.__version__}, {torch.get_num_threads()} threads")
    shapes = block_A()
    block_B(fig=not args.no_fig)
    block_C(shapes)
    _, _, trained = block_D(shapes)
    block_E()
    block_F()
    if not args.skip_compile:
        block_G()
    block_H(trained)
    block_I(shapes)
    block_J()
    print(f"\ntotal {time.perf_counter() - t_all:.0f} s")


if __name__ == "__main__":
    main()
