"""
ch32_common.py -- shared pieces for Chapter 32 (profiling and optimizing on the GPU).

Builds the Chapter 19 lab GPT (code/lab_gpt/my_gpt.py) at the three sizes of Chapter 22.12, provides ONE
training-step function that every Chapter 32 script profiles or times, a timing helper that synchronizes
the GPU correctly, three ways of getting a batch onto the device (the data-loading experiment of 32.9),
and an attention module that calls F.scaled_dot_product_attention instead of the hand-written
scores/softmax of Chapter 19 Step 3 (same weights, same output).

Everything runs on CPU too (slowly); `resolve_device("auto")` picks cuda when it exists.
"""

import contextlib
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.profiler import record_function

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lab_gpt"))
from my_gpt import GPT, GPTConfig, CausalSelfAttention, apply_rope  # noqa: E402
from train_gpt import CharTokenizer, DEFAULT_TXT, load_text, make_optimizer, split_data  # noqa: E402

# The three sizes of Chapter 22.12 (parameter counts use the paper text's 104-character vocabulary).
PRESETS = {
    "1.1M": dict(d_model=128, n_layers=6, n_heads=4, n_kv_heads=2, d_ff=352, block=128, batch=32),
    "10M": dict(d_model=384, n_layers=6, n_heads=6, n_kv_heads=2, d_ff=1024, block=512, batch=64),
    "100M": dict(d_model=768, n_layers=12, n_heads=12, n_kv_heads=4, d_ff=2048, block=1024, batch=32),
    # inference only (32.12): a Llama-2-7B-shaped model with random weights, for the bandwidth ceiling
    "7B-shape": dict(d_model=4096, n_layers=32, n_heads=32, n_kv_heads=32, d_ff=11008, block=512, batch=1),
}


def add_model_args(ap):
    ap.add_argument("--config", default="1.1M", choices=list(PRESETS), help="model size preset (Chapter 22.12)")
    ap.add_argument("--batch", type=int, default=None, help="sequences per step (default: the preset's)")
    ap.add_argument("--block", type=int, default=None, help="context length T (default: the preset's)")
    ap.add_argument("--device", default="auto", help="cpu, cuda or auto")
    ap.add_argument("--no-bf16", action="store_true", help="fp32 instead of bf16 autocast")
    ap.add_argument("--data", default=str(DEFAULT_TXT))
    ap.add_argument("--seed", type=int, default=0)
    return ap


def resolve_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def build(args, device):
    """Returns (model, train_ids, cfg, preset). Same construction as code/lab_gpt/train_gpt.py."""
    preset = dict(PRESETS[args.config])
    if args.batch is not None:
        preset["batch"] = args.batch
    if args.block is not None:
        preset["block"] = args.block
    torch.manual_seed(args.seed)
    text = load_text(args.data)
    tok = CharTokenizer(sorted(set(text)))
    train, _val = split_data(tok.encode(text))
    cfg = GPTConfig(vocab_size=tok.vocab_size, d_model=preset["d_model"], n_layers=preset["n_layers"],
                    n_heads=preset["n_heads"], n_kv_heads=preset["n_kv_heads"], d_ff=preset["d_ff"],
                    max_seq_len=preset["block"])
    with torch.device(device):                          # build on the device: no 26 GB CPU detour for 7B-shape
        model = GPT(cfg)
    return model, train, cfg, preset


def autocast_ctx(device, bf16=True):
    return torch.autocast(device_type=device, dtype=torch.bfloat16) if bf16 else contextlib.nullcontext()


def flops_per_token(model, cfg, block):
    """Chapter 22.5: 6N + 12 L T d (training: forward 2N + 4LTd, backward twice that)."""
    return 6 * model.num_params() + 12 * cfg.n_layers * block * cfg.d_model


# ---- three ways to get a batch onto the device (32.9) --------------------------------------------
def get_batch_cpu(data, block, batch, generator=None):
    """Chapter 19 Step 8, unchanged: a Python loop of slices on the CPU, then one copy per tensor."""
    ix = torch.randint(len(data) - block, (batch,), generator=generator)       # (B,)
    x = torch.stack([data[i:i + block] for i in ix])                                # (B, T)
    y = torch.stack([data[i + 1:i + block + 1] for i in ix])                        # (B, T)
    return x, y


def get_batch_pinned(data, block, batch, device, generator=None):
    """Same, but the host tensors are pinned and the copies are asynchronous."""
    x, y = get_batch_cpu(data, block, batch, generator)
    x = x.pin_memory().to(device, non_blocking=True)
    y = y.pin_memory().to(device, non_blocking=True)
    return x, y


def get_batch_device(data_dev, block, batch, generator=None):
    """data_dev already lives on the device: one gather, no host round trip."""
    ix = torch.randint(len(data_dev) - block, (batch,), device=data_dev.device, generator=generator)
    offs = torch.arange(block + 1, device=data_dev.device)                          # (T+1,)
    win = data_dev[ix[:, None] + offs[None, :]]                                     # (B, T+1)
    return win[:, :-1], win[:, 1:]                                                  # (B, T), (B, T)


# ---- the training step every script measures ---------------------------------------------------
NVTX = os.environ.get("CH32_NVTX") == "1" and torch.cuda.is_available()     # 32.6: ranges for Nsight Systems


@contextlib.contextmanager
def phase(name):
    """record_function label for torch.profiler; with CH32_NVTX=1 also an NVTX range for nsys."""
    with record_function(name):
        if NVTX:
            torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            if NVTX:
                torch.cuda.nvtx.range_pop()


def train_step(model, opt, x, y, ctx, clip=1.0):
    """Chapter 19 Step 9d's five steps. Returns the loss as a device tensor (no .item(): no sync)."""
    with phase("1_forward"):
        with ctx:
            logits = model(x)                                                       # (B, T, V) bf16
    with phase("2_loss"):
        loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())           # fp32 scalar
    with phase("3_backward"):
        loss.backward()
    with phase("4_clip"):
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    with phase("5_optimizer"):
        opt.step()
        opt.zero_grad(set_to_none=True)
    return loss.detach()


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def time_steps(step_fn, steps, warmup, device):
    """Runs step_fn() warmup times untimed, then `steps` times timed. Returns ms per step."""
    for _ in range(warmup):
        step_fn()
    sync(device)
    t0 = time.perf_counter()
    for _ in range(steps):
        step_fn()
    sync(device)
    return (time.perf_counter() - t0) / steps * 1e3


# ---- attention via F.scaled_dot_product_attention (32.9) ---------------------------------------
class SDPAAttention(CausalSelfAttention):
    """Chapter 19 Step 3 with the scores / mask / softmax / A@v replaced by one fused call.

    Same parameters (wq, wk, wv, wo), same RoPE, same KV cache; `enable_gqa=True` lets the kernel read each
    KV head for its group of query heads without `repeat_interleave`. The only loss: `self.attn_weights`
    is no longer available (the fused kernel never materializes the (B, H, T, Tk) matrix).
    """

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)        # (B, H, T, Dk)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)     # (B, Hkv, T, Dk)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)     # (B, Hkv, T, Dk)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)                                # (B, Hkv, Tpast+T, Dk)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        Tk = k.size(2)
        if T == Tk:                                                                 # training / prefill
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        elif T == 1:                                                                # decode: attend to all
            out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        else:                                                                       # partial prefill
            causal = torch.ones(T, Tk, dtype=torch.bool, device=x.device).tril(Tk - T)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=causal, enable_gqa=True)
        out = out.transpose(1, 2).reshape(B, T, self.n_heads * self.d_head)        # (B, T, H*Dk)
        return self.wo(out)                                                         # (B, T, d_model)


class NoStoreAttention(CausalSelfAttention):
    """Chapter 19 Step 3 unchanged except that it does not keep `self.attn_weights` (32.7: that attribute holds
    the last (B, H, T, Tk) fp32 softmax output AND its autograd graph alive until the next forward)."""

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)        # (B, H, T, Dk)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)     # (B, Hkv, T, Dk)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)     # (B, Hkv, T, Dk)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        Tk = k.size(2)
        rep = self.n_heads // self.n_kv_heads
        k = k.repeat_interleave(rep, dim=1)                                         # (B, H, Tk, Dk)
        v = v.repeat_interleave(rep, dim=1)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)                   # (B, H, T, Tk)
        causal = torch.ones(T, Tk, dtype=torch.bool, device=x.device).tril(Tk - T)
        scores = scores.masked_fill(~causal, float("-inf"))
        out = scores.softmax(dim=-1) @ v                                            # not stored on self
        out = out.transpose(1, 2).reshape(B, T, self.n_heads * self.d_head)
        return self.wo(out)


def use_no_store(model):
    for block in model.blocks:
        block.attn.__class__ = NoStoreAttention
    return model


def use_sdpa(model):
    """Swap every block's attention class in place (weights untouched)."""
    for block in model.blocks:
        block.attn.__class__ = SDPAAttention
    return model


def make_opt(model, lr=1e-3, weight_decay=0.1, **kw):
    """Chapter 19's AdamW with parameter groups; kw forwards fused= / foreach= / capturable=."""
    opt = make_optimizer(model, lr, weight_decay)
    if kw:
        groups = [{k: v for k, v in g.items() if k in ("params", "weight_decay")} for g in opt.param_groups]
        opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), **kw)
    return opt


def gb(n_bytes):
    return n_bytes / 1e9
