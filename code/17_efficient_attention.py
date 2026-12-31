"""
17_efficient_attention.py -- Chapter 25: Efficient attention, long context, and
the alternatives (state-space models).

Everything the chapter measures, in one script (about 3 minutes on 4 CPU threads):

  1. the quadratic wall: time and saved-activation bytes of causal attention vs T
  2. FlashAttention: tiled forward (online softmax) + tiled backward with
     recomputation from the saved log-sum-exp, as a torch.autograd.Function
  3. sliding-window / dilated masks, receptive field, windowed lab GPTs
  4. linear attention (phi = elu + 1): parallel form == recurrent form, O(T) timing
  5. RoPE context extension: position interpolation, NTK-aware base, YaRN
  6. state-space models: ZOH discretisation, convolution == recurrence (S4 style),
     selective scan (Mamba) sequential == parallel, a Mamba-style block,
     attention vs SSM vs linear attention on the paper text and on exact copying
  7. speculative decoding on the lab GPT (draft/verify, exact acceptance rule)

Run:
    OMP_NUM_THREADS=4 python code/17_efficient_attention.py            # full run
    OMP_NUM_THREADS=4 python code/17_efficient_attention.py --quick    # half the training steps
Figures are written to tutorial/figures/eff_*.png.
"""

import argparse
import contextlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG = ROOT / "tutorial" / "figures"
PAPER_TXT = ROOT / "paper" / "attention_is_all_you_need.txt"
sys.path.insert(0, str(HERE / "lab_gpt"))
from my_gpt import GPT, GPTConfig, CausalSelfAttention, apply_rope, rope_cache  # noqa: E402
from train_gpt import (CharTokenizer, autocast_context, estimate_loss,  # noqa: E402
                       get_batch, load_text, lr_at, make_optimizer, split_data)

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False})
# Categorical palette, fixed order (blue, orange, aqua, yellow, magenta, indigo).
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7"]


# =============================================================================
# 1. Standard attention and the quadratic wall
# =============================================================================
def standard_attention(q, k, v, causal=True):
    """q, k, v: (..., T, d). Materialises the (T, T) score matrix: O(T^2) memory."""
    T, d = q.shape[-2], q.shape[-1]
    s = q @ k.transpose(-2, -1) / math.sqrt(d)                       # (..., T, T)
    if causal:
        mask = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()  # (T, T) True = allowed
        s = s.masked_fill(~mask, float("-inf"))
    a = s.softmax(dim=-1)                                            # (..., T, T) rows sum to 1
    return a @ v                                                     # (..., T, d)


def saved_bytes(fn, *args):
    """Bytes of tensors autograd keeps for backward while running fn(*args).
    Tensors sharing storage (e.g. A saved by softmax and by the matmul) are counted once."""
    seen = {}

    def pack(t):
        st = t.untyped_storage()
        seen[st.data_ptr()] = st.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn(*args)
    out.sum().backward()
    return sum(seen.values())


def time_fn(fn, reps=3):
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def fit_exponent(xs, ys):
    """Least-squares slope of log(y) on log(x): y ~ x^slope."""
    return float(np.polyfit(np.log(np.asarray(xs, float)), np.log(np.asarray(ys, float)), 1)[0])


def measure_wall(Ts=(128, 256, 512, 1024, 2048, 4096), d=64):
    rows = []
    for T in Ts:
        q, k, v = (torch.randn(T, d, requires_grad=True) for _ in range(3))

        def fwd_bwd():
            standard_attention(q, k, v).sum().backward()

        t_std = time_fn(fwd_bwd)
        b_std = saved_bytes(standard_attention, q, k, v)
        b_flash = saved_bytes(flash_attention, q, k, v)
        rows.append((T, t_std, b_std, b_flash))
    return rows


def measure_crossover(d=64, ns=(64, 128, 256, 384, 512, 768, 1024, 2048)):
    """Attention core (QK^T, softmax, AV: 2n^2 d MACs) vs projections + FFN (12 n d^2 MACs)."""
    proj = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(4)])
    ffn = nn.Sequential(nn.Linear(d, 4 * d, bias=False), nn.ReLU(), nn.Linear(4 * d, d, bias=False))
    rows = []
    with torch.no_grad():
        for n in ns:
            x = torch.randn(n, d)
            q, k, v = (torch.randn(n, d) for _ in range(3))
            t_core = time_fn(lambda: standard_attention(q, k, v), reps=5)
            t_rest = time_fn(lambda: ffn(proj[3](proj[0](x) + proj[1](x) + proj[2](x))), reps=5)
            rows.append((n, t_core, t_rest))
    return rows


# =============================================================================
# 2. FlashAttention: tiled forward with online softmax, tiled backward with
#    recomputation from the saved log-sum-exp
# =============================================================================
def flash_forward(q, k, v, block_q=64, block_k=64, causal=True):
    """q, k, v: (..., T, d). Returns O (..., T, d) and L (..., T) = m + log(l), the
    per-row log-sum-exp of the scores. Never forms the (T, T) matrix."""
    T, d = q.shape[-2], q.shape[-1]
    scale = 1.0 / math.sqrt(d)
    O = torch.empty_like(q)
    L = torch.empty(q.shape[:-1], dtype=q.dtype, device=q.device)
    for i in range(0, T, block_q):
        qi = q[..., i:i + block_q, :]                                 # (..., bq, d)
        bq = qi.shape[-2]
        m = torch.full(qi.shape[:-1], float("-inf"), dtype=q.dtype, device=q.device)  # (..., bq)
        l = torch.zeros_like(m)                                      # (..., bq)
        acc = torch.zeros_like(qi)                                   # (..., bq, d)
        k_end = min(T, i + bq) if causal else T                      # causal: no keys after the block
        for j in range(0, k_end, block_k):
            kj, vj = k[..., j:j + block_k, :], v[..., j:j + block_k, :]  # (..., bk, d)
            s = qi @ kj.transpose(-2, -1) * scale                    # (..., bq, bk) tile of scores
            if causal and j + kj.shape[-2] > i:                      # tile touches the diagonal
                rows = torch.arange(i, i + bq, device=q.device)[:, None]
                cols = torch.arange(j, j + kj.shape[-2], device=q.device)[None, :]
                s = s.masked_fill(cols > rows, float("-inf"))
            m_new = torch.maximum(m, s.amax(dim=-1))                 # (..., bq) new running max
            alpha = torch.exp(m - m_new)                             # rescale factor for old totals
            p = torch.exp(s - m_new[..., None])                      # (..., bq, bk) unnormalised weights
            l = l * alpha + p.sum(dim=-1)
            acc = acc * alpha[..., None] + p @ vj
            m = m_new
        O[..., i:i + block_q, :] = acc / l[..., None]
        L[..., i:i + block_q] = m + torch.log(l)
    return O, L


def flash_backward(q, k, v, O, L, dO, block_q=64, block_k=64, causal=True):
    """Recomputes P = exp(S - L) tile by tile. Returns dQ, dK, dV."""
    T, d = q.shape[-2], q.shape[-1]
    scale = 1.0 / math.sqrt(d)
    D = (dO * O).sum(dim=-1)                                         # (..., T)  = rowsum(dA * A)
    dq, dk, dv = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
    for j in range(0, T, block_k):                                   # outer loop: key/value tiles
        kj, vj = k[..., j:j + block_k, :], v[..., j:j + block_k, :]  # (..., bk, d)
        bk = kj.shape[-2]
        dkj, dvj = torch.zeros_like(kj), torch.zeros_like(vj)
        i_start = (j // block_q) * block_q if causal else 0          # first query tile that sees j
        for i in range(i_start, T, block_q):                         # inner loop: query tiles
            qi, dOi = q[..., i:i + block_q, :], dO[..., i:i + block_q, :]
            Li, Di = L[..., i:i + block_q], D[..., i:i + block_q]
            bq = qi.shape[-2]
            s = qi @ kj.transpose(-2, -1) * scale                    # (..., bq, bk) recomputed scores
            if causal and j + bk > i:
                rows = torch.arange(i, i + bq, device=q.device)[:, None]
                cols = torch.arange(j, j + bk, device=q.device)[None, :]
                s = s.masked_fill(cols > rows, float("-inf"))
            p = torch.exp(s - Li[..., None])                         # (..., bq, bk) exact softmax tile
            dvj = dvj + p.transpose(-2, -1) @ dOi                    # dV_j += P^T dO_i
            dp = dOi @ vj.transpose(-2, -1)                          # (..., bq, bk) dP = dO V^T
            ds = p * (dp - Di[..., None])                            # dS = P * (dP - D)
            dq[..., i:i + block_q, :] += ds @ kj * scale             # dQ_i += dS K_j / sqrt(d)
            dkj = dkj + ds.transpose(-2, -1) @ qi * scale            # dK_j += dS^T Q_i / sqrt(d)
        dk[..., j:j + block_k, :] = dkj
        dv[..., j:j + block_k, :] = dvj
    return dq, dk, dv


class FlashAttentionFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal, block):
        O, L = flash_forward(q, k, v, block, block, causal)
        ctx.save_for_backward(q, k, v, O, L)                         # O(T d) + O(T): no (T, T) matrix
        ctx.causal, ctx.block = causal, block
        return O

    @staticmethod
    def backward(ctx, dO):
        q, k, v, O, L = ctx.saved_tensors
        dq, dk, dv = flash_backward(q, k, v, O, L, dO, ctx.block, ctx.block, ctx.causal)
        return dq, dk, dv, None, None


def flash_attention(q, k, v, causal=True, block=64):
    return FlashAttentionFunction.apply(q, k, v, causal, block)


# =============================================================================
# 3. Sliding-window and dilated masks; a windowed attention module for the lab GPT
# =============================================================================
def sliding_window_mask(T, window, dilation=1):
    """(T, T) bool, True = query i may attend key j: 0 <= i - j < window and (i - j) % dilation == 0."""
    i = torch.arange(T)[:, None]
    j = torch.arange(T)[None, :]
    diff = i - j
    return (diff >= 0) & (diff < window) & (diff % dilation == 0)


def receptive_field(mask, n_layers):
    """Which inputs can influence each output after n_layers layers that all use `mask`."""
    reach = torch.eye(mask.shape[0], dtype=torch.bool)
    for _ in range(n_layers):
        reach = (reach.float() @ mask.float()) > 0                   # compose one more layer
    return reach


class WindowedAttention(CausalSelfAttention):
    """The lab GPT's attention with a sliding-window (optionally dilated) causal mask."""

    def __init__(self, d_model, n_heads, n_kv_heads, window, dilation=1):
        super().__init__(d_model, n_heads, n_kv_heads)
        self.window, self.dilation = window, dilation

    def forward(self, x, cos, sin, cache=None):
        assert cache is None, "windowed attention: no KV cache in this chapter"
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)     # (B, H, T, Dk)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)  # (B, Hkv, T, Dk)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2)  # (B, Hkv, T, Dk)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        rep = self.n_heads // self.n_kv_heads
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)  # (B, H, T, Dk)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)              # (B, H, T, T)
        mask = sliding_window_mask(T, self.window, self.dilation).to(x.device)   # (T, T)
        scores = scores.masked_fill(~mask, float("-inf"))
        self.attn_weights = scores.softmax(dim=-1)                              # (B, H, T, T)
        out = (self.attn_weights @ v).transpose(1, 2).reshape(B, T, self.n_heads * self.d_head)
        return self.wo(out)                                                     # (B, T, d_model)


# =============================================================================
# 4. Linear attention (Katharopoulos et al., 2020): phi(x) = elu(x) + 1
# =============================================================================
def elu1(x):
    return F.elu(x) + 1.0                                            # strictly positive features


def linear_attention_parallel(q, k, v, eps=1e-6):
    """Causal linear attention in one shot. q, k, v: (..., T, d) (already phi-mapped).
    Uses cumulative sums of the (d, d) state: O(T d^2) time, but stores T copies of the state."""
    kv = torch.cumsum(k.unsqueeze(-1) * v.unsqueeze(-2), dim=-3)    # (..., T, d, d)  S_t = sum_{j<=t} k_j v_j^T
    z = torch.cumsum(k, dim=-2)                                      # (..., T, d)     z_t = sum_{j<=t} k_j
    num = torch.einsum("...td,...tde->...te", q, kv)                 # (..., T, d)     q_t^T S_t
    den = (q * z).sum(dim=-1, keepdim=True) + eps                    # (..., T, 1)     q_t . z_t
    return num / den


def linear_attention_recurrent(q, k, v, eps=1e-6):
    """The same thing as an RNN with a (d, d) matrix state S and a (d,) vector state z."""
    T, d = q.shape[-2], q.shape[-1]
    S = torch.zeros(*q.shape[:-2], d, d, dtype=q.dtype, device=q.device)   # (..., d, d)
    z = torch.zeros(*q.shape[:-2], d, dtype=q.dtype, device=q.device)      # (..., d)
    out = torch.empty_like(q)
    for t in range(T):
        S = S + k[..., t, :, None] * v[..., t, None, :]             # S_t = S_{t-1} + k_t v_t^T
        z = z + k[..., t, :]                                         # z_t = z_{t-1} + k_t
        num = torch.einsum("...d,...de->...e", q[..., t, :], S)     # (..., d)
        out[..., t, :] = num / ((q[..., t, :] * z).sum(-1, keepdim=True) + eps)
    return out


def linear_attention_chunked(q, k, v, chunk=32, eps=1e-6):
    """The form used for training: chunks of `chunk` queries. Inside a chunk, a small masked
    (chunk x chunk) product; across chunks, the running state S (d, d) and z (d,) of the RNN form.
    Cost O(T chunk d + (T / chunk) d^2), memory O(T d + d^2): no T copies of the state."""
    T, d = q.shape[-2], q.shape[-1]
    S = torch.zeros(*q.shape[:-2], d, d, dtype=q.dtype, device=q.device)   # state carried across chunks
    z = torch.zeros(*q.shape[:-2], 1, d, dtype=q.dtype, device=q.device)
    outs = []
    for c0 in range(0, T, chunk):
        qc, kc, vc = q[..., c0:c0 + chunk, :], k[..., c0:c0 + chunk, :], v[..., c0:c0 + chunk, :]
        n = qc.shape[-2]
        mask = torch.ones(n, n, dtype=q.dtype, device=q.device).tril()     # causal inside the chunk
        qk = (qc @ kc.transpose(-2, -1)) * mask                             # (..., n, n)
        num = qk @ vc + qc @ S                                              # intra-chunk + from the past
        den = qk.sum(-1, keepdim=True) + (qc * z).sum(-1, keepdim=True) + eps
        outs.append(num / den)
        S = S + kc.transpose(-2, -1) @ vc                                   # update the state
        z = z + kc.sum(-2, keepdim=True)
    return torch.cat(outs, dim=-2)


def linear_attention_noncausal(q, k, v, eps=1e-6):
    """phi(Q) (phi(K)^T V): two matmuls of cost T d^2 each; no (T, T) matrix anywhere."""
    kv = k.transpose(-2, -1) @ v                                     # (..., d, d)
    z = k.sum(dim=-2, keepdim=True)                                  # (..., 1, d)
    return (q @ kv) / ((q * z).sum(-1, keepdim=True) + eps)


class LinearAttention(nn.Module):
    """Drop-in replacement for the lab GPT's attention: causal linear attention with RoPE on q, k
    applied before the feature map (so the model still has position information)."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)   # (B, H, T, Dk)
        k = self.wk(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        q, k = elu1(apply_rope(q, cos, sin)), elu1(apply_rope(k, cos, sin))  # phi(.) > 0
        out = linear_attention_chunked(q, k, v)                      # (B, H, T, Dk)
        return self.wo(out.transpose(1, 2).reshape(B, T, -1))        # (B, T, d_model)


# =============================================================================
# 5. RoPE context extension: position interpolation, NTK-aware base, YaRN
# =============================================================================
def rope_cache_extended(L_new, d_head, L_train, method="none", base=10000.0,
                        yarn_alpha=1.0, yarn_beta=32.0):
    """cos, sin tables of length L_new for a model trained at L_train.
    none : plain extrapolation (positions beyond L_train were never seen)
    pi   : position interpolation: pos -> pos * L_train / L_new (Chen et al., 2023)
    ntk  : NTK-aware: base -> base * s^(d/(d-2)), s = L_new / L_train
    yarn : per-frequency blend of 'none' (high freq) and 'pi' (low freq) + attention temperature"""
    s = L_new / L_train
    i2 = torch.arange(0, d_head, 2, dtype=torch.float32)            # (d_head/2,)
    pos = torch.arange(L_new, dtype=torch.float32)                   # (L_new,)
    if method == "none":
        theta = base ** (-i2 / d_head)
        scale = 1.0
    elif method == "pi":
        theta = base ** (-i2 / d_head) / s                           # every frequency divided by s
        scale = 1.0
    elif method == "ntk":
        theta = (base * s ** (d_head / (d_head - 2))) ** (-i2 / d_head)
        scale = 1.0
    elif method == "yarn":
        theta = base ** (-i2 / d_head)
        wavelength = 2 * math.pi / theta                             # tokens per full turn, per pair
        r = L_train / wavelength                                     # how many turns fit in the training window
        ramp = ((r - yarn_alpha) / (yarn_beta - yarn_alpha)).clamp(0, 1)   # 0: few turns -> interpolate; 1: keep
        theta = theta * (ramp + (1 - ramp) / s)                      # blend 'none' (ramp=1) and 'pi' (ramp=0)
        scale = 0.1 * math.log(s) + 1.0                              # sqrt(1/t): scales q and k, scores by scale^2
    else:
        raise ValueError(method)
    angle = pos[:, None] * theta[None, :]                            # (L_new, d_head/2)
    return angle.cos() * scale, angle.sin() * scale


def set_rope(model, L_train, L_new, method="none", **kw):
    d_head = model.cfg.d_model // model.cfg.n_heads
    cos, sin = rope_cache_extended(L_new, d_head, L_train, method, **kw)
    model.cos, model.sin = cos, sin                                  # overwrite the buffers
    model.cfg.max_seq_len = L_new


@torch.no_grad()
def loss_by_position(model, data, T_eval=256, stride=128, ctx=None):
    """Mean cross-entropy at every position 0..T_eval-1 over all windows of the data."""
    model.eval()
    ctx = ctx or contextlib.nullcontext()                            # fp32: no bf16 noise in the curves
    starts = range(0, len(data) - T_eval - 1, stride)
    x = torch.stack([data[s:s + T_eval] for s in starts])            # (W, T)
    y = torch.stack([data[s + 1:s + T_eval + 1] for s in starts])    # (W, T)
    with ctx:
        logits = model(x)                                            # (W, T, V)
    per_tok = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="none")
    model.train()
    return per_tok.view(x.shape).mean(0)                             # (T,)


def bucket_means(curve, buckets=((0, 64), (64, 128), (128, 256))):
    return [curve[a:b].mean().item() for a, b in buckets]


# =============================================================================
# 6. State-space models
# =============================================================================
def zoh_discretize(A, B, delta):
    """Zero-order hold for a diagonal A. A, B: (D, N); delta: (D,) or (D, 1).
    Abar = exp(delta A);  Bbar = (delta A)^-1 (exp(delta A) - 1) delta B."""
    dA = delta.reshape(-1, 1) * A                                    # (D, N)
    Abar = torch.exp(dA)
    Bbar = (Abar - 1.0) / A * B                                      # (dA)^-1 (e^dA - 1) delta B, simplified
    return Abar, Bbar


def euler_discretize(A, B, delta):
    """First-order approximation: Abar = 1 + delta A, Bbar = delta B."""
    dA = delta.reshape(-1, 1) * A
    return 1.0 + dA, delta.reshape(-1, 1) * B


def ssm_recurrent(u, Abar, Bbar, C):
    """Run x_t = Abar x_{t-1} + Bbar u_t, y_t = C . x_t for every channel.
    u: (T, D); Abar, Bbar, C: (D, N). Returns y: (T, D)."""
    T, D = u.shape
    x = torch.zeros_like(Abar)                                       # (D, N) state
    y = torch.empty_like(u)
    for t in range(T):
        x = Abar * x + Bbar * u[t][:, None]                          # (D, N)
        y[t] = (C * x).sum(-1)                                       # (D,)
    return y


def ssm_kernel(Abar, Bbar, C, T):
    """K[d, k] = C_d . (Abar_d^k * Bbar_d): the impulse response, length T."""
    k = torch.arange(T, dtype=Abar.dtype, device=Abar.device)       # (T,)
    powers = Abar[:, :, None] ** k                                   # (D, N, T)
    return torch.einsum("dn,dn,dnt->dt", C, Bbar, powers)            # (D, T)


def ssm_conv(u, K):
    """Causal convolution y = K * u via FFT. u: (T, D), K: (D, T). O(T log T)."""
    T = u.shape[0]
    Uf = torch.fft.rfft(u.T, n=2 * T)                                # (D, T+1) zero-padded
    Kf = torch.fft.rfft(K, n=2 * T)                                  # (D, T+1)
    return torch.fft.irfft(Uf * Kf, n=2 * T)[:, :T].T                # (T, D): first T outputs


def scan_sequential(a, b):
    """h_t = a_t * h_{t-1} + b_t with h_{-1} = 0, time on dim 1. a, b: (B, T, D, N) -> h: (B, T, D, N).
    T sequential steps, each a small elementwise op (unbind/stack keep autograd cheap)."""
    h = torch.zeros_like(b[:, 0])
    hs = []
    for a_t, b_t in zip(a.unbind(1), b.unbind(1)):
        h = a_t * h + b_t
        hs.append(h)
    return torch.stack(hs, dim=1)


def scan_parallel(a, b):
    """Same recurrence by an associative (Hillis-Steele) scan: log2(T) rounds of vectorised work.
    The composition rule for two steps is (a2, b2) o (a1, b1) = (a2 * a1, a2 * b1 + b2)."""
    a, b = a.clone(), b.clone()
    T = b.shape[1]
    offset = 1
    while offset < T:
        a_prev, b_prev = a[:, :-offset], b[:, :-offset]              # the element `offset` steps back
        b = torch.cat([b[:, :offset], a[:, offset:] * b_prev + b[:, offset:]], dim=1)
        a = torch.cat([a[:, :offset], a[:, offset:] * a_prev], dim=1)
        offset *= 2
    return b


def selective_scan(u, delta, A, B, C, D, parallel=True):
    """Mamba's selective SSM. u, delta: (B, T, Din); A: (Din, N); B, C: (B, T, N); D: (Din,).
    Abar = exp(delta A) and Bbar = delta B are different at every time step (they depend on the input),
    so there is no fixed convolution kernel; we scan instead."""
    dA = delta.unsqueeze(-1) * A                                     # (B, T, Din, N)
    Abar = torch.exp(dA)                                             # (B, T, Din, N)
    Bu = (delta * u).unsqueeze(-1) * B.unsqueeze(2)                  # (B, T, Din, N) = Bbar_t u_t
    h = scan_parallel(Abar, Bu) if parallel else scan_sequential(Abar, Bu)   # (B, T, Din, N)
    y = torch.einsum("btdn,btn->btd", h, C)                          # (B, T, Din)  y_t = C_t . h_t
    return y + u * D                                                 # skip connection


class MambaBlock(nn.Module):
    """A simplified Mamba block (Gu & Dao, 2023, Fig. 3): in_proj -> [conv1d -> SiLU -> selective SSM]
    gated by SiLU(z) -> out_proj. Drop-in for the lab GPT's attention (cos, sin are ignored)."""

    def __init__(self, d_model, d_state=8, expand=2, d_conv=4, parallel=False):
        # parallel=False: on CPU, in plain PyTorch, T small sequential steps are cheaper than the
        # log2(T) full-size rounds of the Hillis-Steele scan (both are tested to give the same output).
        super().__init__()
        self.d_inner, self.d_state, self.parallel = expand * d_model, d_state, parallel
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)  # -> (delta, B, C)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner)       # low-rank delta, then softplus
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)  # (Din, N) S4D-real init
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        with torch.no_grad():                                        # delta in roughly [0.001, 0.1] at init
            nn.init.uniform_(self.dt_proj.weight, -self.dt_rank ** -0.5, self.dt_rank ** -0.5)
            dt = torch.exp(torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))   # softplus^-1

    def forward(self, x, cos=None, sin=None, cache=None):
        B, T, _ = x.shape
        xz = self.in_proj(x)                                         # (B, T, 2 Din)
        u, z = xz.chunk(2, dim=-1)                                   # (B, T, Din) each
        u = self.conv(u.transpose(1, 2))[:, :, :T].transpose(1, 2)   # causal depthwise conv, (B, T, Din)
        u = F.silu(u)
        dbc = self.x_proj(u)                                         # (B, T, dt_rank + 2N)
        dt, Bm, Cm = torch.split(dbc, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt))                         # (B, T, Din) > 0, input-dependent step
        wd = torch.float64 if x.dtype == torch.float64 else torch.float32   # scan in full precision, not bf16
        A = -torch.exp(self.A_log.to(wd))                            # (Din, N) negative real: stable
        y = selective_scan(u.to(wd), delta.to(wd), A, Bm.to(wd), Cm.to(wd), self.D.to(wd),
                           parallel=self.parallel)                   # (B, T, Din)
        y = y.type_as(x) * F.silu(z)                                 # gate
        return self.out_proj(y)                                      # (B, T, d_model)


# =============================================================================
# Building and training small lab GPTs with swapped sequence mixers
# =============================================================================
def build_model(vocab, mixer="attn", d=128, n_layers=4, n_heads=4, n_kv_heads=2, d_ff=352,
                max_seq_len=128, window=None, dilation=1, d_state=8, seed=0):
    torch.manual_seed(seed)
    cfg = GPTConfig(vocab_size=vocab, d_model=d, n_layers=n_layers, n_heads=n_heads,
                    n_kv_heads=n_kv_heads, d_ff=d_ff, max_seq_len=max_seq_len)
    model = GPT(cfg)
    for block in model.blocks:
        if mixer == "window":
            block.attn = WindowedAttention(d, n_heads, n_kv_heads, window, dilation)
        elif mixer == "linear":
            block.attn = LinearAttention(d, n_heads)
        elif mixer == "ssm":
            block.attn = MambaBlock(d, d_state=d_state)
    for name, p in model.named_parameters():                         # the lab GPT's init, re-applied
        if mixer == "ssm" and ".attn." in name:
            continue                                                 # Mamba keeps its own (PyTorch default) init
        if p.dim() == 2:
            nn.init.normal_(p, mean=0.0, std=0.02)
        if name.endswith("wo.weight") or name.endswith("w2.weight"):
            nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))
    return model


def train_lm(model, train, val, block=128, batch=16, steps=500, lr=1e-3, warmup=50,
             eval_batches=10, seed=0, bf16=True):
    """A compact copy of Chapter 19's loop, with its best-checkpoint rule: the weights with the lowest
    validation loss are restored at the end. Returns (best val loss, last val loss, seconds)."""
    torch.manual_seed(seed)
    opt = make_optimizer(model, lr, 0.1)
    ctx = autocast_context("cpu", enabled=bf16)
    best, best_state = float("inf"), None
    eval_every = max(50, steps // 6)
    t0 = time.time()
    model.train()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, lr, lr / 10, warmup, steps)
        x, y = get_batch(train, block, batch)
        with ctx:
            logits = model(x)                                        # (B, T, V)
        loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            last = estimate_loss(model, val, block, batch, eval_batches, ctx)
            if last < best:
                best = last
                best_state = {k_: v_.detach().clone() for k_, v_ in model.state_dict().items()}
    model.load_state_dict(best_state)                                # keep the best weights (Chapter 19, Step 9c)
    return best, last, time.time() - t0


# ---- the exact-copying task (Chapter 20.8's repeated sequence, as a training task) ------------
COPY_V = 128                     # symbols 0..127 (a small vocabulary makes one-token matches ambiguous)
COPY_BOS, COPY_SEP = 128, 129    # special tokens; vocab = 130


def copy_batch(n, batch, generator=None):
    """[BOS] s_1..s_n [SEP] s_1..s_n. Returns x, y (B, 2n+1) and a mask of the targets in the second copy."""
    s = torch.randint(0, COPY_V, (batch, n), generator=generator)
    bos = torch.full((batch, 1), COPY_BOS)
    sep = torch.full((batch, 1), COPY_SEP)
    full = torch.cat([bos, s, sep, s], dim=1)                        # (B, 2n+2)
    x, y = full[:, :-1], full[:, 1:]                                 # (B, 2n+1)
    mask = torch.zeros_like(y, dtype=torch.bool)
    mask[:, n + 1:] = True                                           # predict s_1..s_n after SEP
    return x, y, mask


def train_copy(model, steps=400, batch=32, n_max=32, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    opt = make_optimizer(model, lr, 0.1)
    t0 = time.time()
    model.train()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, lr, lr / 10, 30, steps)
        n = int(torch.randint(1, n_max + 1, (1,)))
        x, y, mask = copy_batch(n, batch)
        logits = model(x)                                            # (B, 2n+1, 18)
        loss = F.cross_entropy(logits[mask], y[mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    return time.time() - t0


@torch.no_grad()
def eval_copy(model, n, batch=64, seed=1):
    """Token accuracy on the second copy (teacher-forced argmax)."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    x, y, mask = copy_batch(n, batch, g)
    pred = model(x).argmax(-1)
    model.train()
    return (pred[mask] == y[mask]).float().mean().item()


# =============================================================================
# 7. Speculative decoding (Leviathan et al., 2023; Chen et al., 2023)
# =============================================================================
def _probs(logits, temperature):
    if temperature <= 0:
        return F.one_hot(logits.argmax(-1), logits.shape[-1]).to(logits.dtype)   # greedy = point mass
    return (logits.float() / temperature).softmax(-1)


def speculative_step(p_draft, p_target, x, generator=None):
    """One verification: x was sampled from p_draft. Accept with prob min(1, p_t(x)/p_d(x));
    otherwise resample from the residual max(0, p_t - p_d) (normalised). Returns (token, accepted)."""
    r = torch.rand((), generator=generator)
    if p_draft[x] > 0 and r < torch.clamp(p_target[x] / p_draft[x], max=1.0):
        return int(x), True
    residual = torch.clamp(p_target - p_draft, min=0.0)
    if residual.sum() <= 0:                                          # only when p_t == p_d exactly
        residual = p_target
    return int(torch.multinomial(residual / residual.sum(), 1, generator=generator)), False


def speculative_output_distribution(p_draft, p_target):
    """The exact law of speculative_step's output, for the proof: it equals p_target."""
    accept = torch.minimum(p_draft, p_target)                        # q(x) * min(1, p(x)/q(x))
    alpha = accept.sum()                                             # acceptance probability
    residual = torch.clamp(p_target - p_draft, min=0.0)
    return accept + (1 - alpha) * residual / residual.sum()


@torch.no_grad()
def speculative_generate(target, draft, idx, max_new_tokens, k=4, temperature=1.0, seed=0):
    """Draft proposes k tokens one at a time; target verifies all k (+1 bonus) in ONE forward pass.
    No KV cache (we count target forward passes, not seconds). Keeps idx + max_new <= max_seq_len."""
    g = torch.Generator().manual_seed(seed)
    target.eval(), draft.eval()
    out = idx
    n_target_calls = n_proposed = n_accepted = 0
    while out.shape[1] - idx.shape[1] < max_new_tokens:
        drafted, q_probs = out, []
        for _ in range(k):                                           # 1. draft k tokens
            p = _probs(draft(drafted)[0, -1], temperature)           # (V,)
            x = p.argmax() if temperature <= 0 else torch.multinomial(p, 1, generator=g)[0]
            q_probs.append(p)
            drafted = torch.cat([drafted, x.view(1, 1)], dim=1)
        p_t = _probs(target(drafted)[0, -(k + 1):], temperature)     # 2. verify: (k+1, V) in one pass
        n_target_calls += 1
        accepted = []
        for i in range(k):                                           # 3. accept / reject left to right
            x = drafted[0, out.shape[1] + i]
            if temperature <= 0:
                tok, ok = (int(x), True) if p_t[i, x] > 0 else (int(p_t[i].argmax()), False)
            else:
                tok, ok = speculative_step(q_probs[i], p_t[i], x, g)
            n_proposed += 1
            accepted.append(tok)
            if not ok:
                break
        else:                                                        # all k accepted: a free (k+1)-th token
            bonus = p_t[k].argmax() if temperature <= 0 else torch.multinomial(p_t[k], 1, generator=g)[0]
            accepted.append(int(bonus))
        n_accepted += len(accepted) - 1 if len(accepted) <= k else k
        out = torch.cat([out, torch.tensor([accepted])], dim=1)
    out = out[:, :idx.shape[1] + max_new_tokens]
    return out, {"target_calls": n_target_calls, "proposed": n_proposed, "accepted": n_accepted}


@torch.no_grad()
def plain_generate(model, idx, max_new_tokens, temperature=0.0, seed=0):
    """Baseline: one target forward pass per token (no cache, same context rule as above)."""
    g = torch.Generator().manual_seed(seed)
    model.eval()
    out = idx
    for _ in range(max_new_tokens):
        p = _probs(model(out)[0, -1], temperature)
        x = p.argmax() if temperature <= 0 else torch.multinomial(p, 1, generator=g)[0]
        out = torch.cat([out, x.view(1, 1)], dim=1)
    return out


# =============================================================================
# main: run every experiment and make the figures
# =============================================================================
def banner(s):
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="half the training steps")
    args = ap.parse_args()
    torch.manual_seed(0)
    FIG.mkdir(parents=True, exist_ok=True)
    half = 0.5 if args.quick else 1.0
    t_all = time.time()

    # ---- 1. the wall ---------------------------------------------------------------------------
    banner("1. The quadratic wall: causal attention, one head, d = 64 (forward + backward timed)")
    wall = measure_wall()
    print(f"{'T':>5} {'fwd+bwd ms':>11} {'saved bytes (standard)':>23} {'saved bytes (flash)':>20} {'ratio':>6}")
    for T, t, bs, bf in wall:
        print(f"{T:5d} {t * 1e3:11.1f} {bs:23,d} {bf:20,d} {bs / bf:6.1f}")
    Ts = [r[0] for r in wall]
    e_time = fit_exponent(Ts[-3:], [r[1] for r in wall][-3:])
    e_mem = fit_exponent(Ts[-3:], [r[2] for r in wall][-3:])
    e_flash = fit_exponent(Ts[-3:], [r[3] for r in wall][-3:])
    print(f"fitted exponents over T >= 1024: time ~ T^{e_time:.2f}, standard memory ~ T^{e_mem:.2f}, "
          f"flash memory ~ T^{e_flash:.2f}")
    print(f"fitted exponents over all T:     time ~ T^{fit_exponent(Ts, [r[1] for r in wall]):.2f}, "
          f"standard memory ~ T^{fit_exponent(Ts, [r[2] for r in wall]):.2f}, "
          f"flash memory ~ T^{fit_exponent(Ts, [r[3] for r in wall]):.2f}")
    print(f"time ratio T=4096 / T=2048: {wall[-1][1] / wall[-2][1]:.1f}x (pure T^2 would be 4x)")
    cross = measure_crossover()
    print(f"\nattention core (2 n^2 d MACs) vs projections + FFN (12 n d^2 MACs), d = 64, forward, ms:")
    print(f"{'n':>5} {'core':>7} {'proj+FFN':>9} {'ratio':>6}")
    for n, tc, tr in cross:
        print(f"{n:5d} {tc * 1e3:7.2f} {tr * 1e3:9.2f} {tc / tr:6.2f}")
    print(f"FLOP crossover n = 6d = {6 * 64}")

    fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.6))
    ax[0].loglog(Ts, [r[1] * 1e3 for r in wall], "-o", color=C[0], lw=1.8, ms=4, label="measured")
    ref = [(r[1] * 1e3) for r in wall][-1] * (np.array(Ts) / Ts[-1]) ** 2
    ax[0].loglog(Ts, ref, "--", color="#777", lw=1, label="slope 2 reference")
    ax[0].set(xlabel="T (tokens)", ylabel="forward + backward (ms)",
              title=f"time ~ T^{e_time:.2f} at T >= 1024")
    ax[0].legend()
    ax[1].loglog(Ts, [r[2] / 1e6 for r in wall], "-o", color=C[0], lw=1.8, ms=4, label=f"standard ~ T^{e_mem:.2f}")
    ax[1].loglog(Ts, [r[3] / 1e6 for r in wall], "-o", color=C[1], lw=1.8, ms=4, label=f"flash ~ T^{e_flash:.2f}")
    ax[1].set(xlabel="T (tokens)", ylabel="saved for backward (MB)", title="activation memory")
    ax[1].legend()
    ns = [r[0] for r in cross]
    ax[2].loglog(ns, [r[1] * 1e3 for r in cross], "-o", color=C[0], lw=1.8, ms=4, label="attention core (2n²d)")
    ax[2].loglog(ns, [r[2] * 1e3 for r in cross], "-o", color=C[1], lw=1.8, ms=4, label="projections + FFN (12nd²)")
    ax[2].axvline(6 * 64, color="#777", ls="--", lw=1, label="n = 6d")
    ax[2].set(xlabel="n (tokens)", ylabel="forward (ms)", title="where attention takes over (d = 64)")
    ax[2].legend()
    for a, ticks in zip(ax, (Ts, Ts, [64, 128, 256, 512, 1024, 2048])):
        a.set_xticks(ticks)
        a.set_xticklabels([str(t) for t in ticks], fontsize=7)
        a.minorticks_off()
    fig.tight_layout()
    fig.savefig(FIG / "eff_attention_wall.png")
    plt.close(fig)

    # ---- 2. FlashAttention ---------------------------------------------------------------------
    banner("2. FlashAttention: tiled forward/backward vs standard attention")
    torch.manual_seed(0)
    B, H, T, d = 2, 3, 200, 64
    q, k, v = (torch.randn(B, H, T, d, dtype=torch.float64, requires_grad=True) for _ in range(3))
    o_std = standard_attention(q, k, v)
    o_fl = flash_attention(q, k, v, block=32)
    print(f"forward: max |flash - standard| = {(o_std - o_fl).abs().max().item():.2e}  "
          f"(B={B}, H={H}, T={T}, d={d}, tiles 32x32, float64)")
    dO = torch.randn_like(o_std)
    g_std = torch.autograd.grad(o_std, (q, k, v), dO)
    g_fl = torch.autograd.grad(o_fl, (q, k, v), dO)
    for name, a, b in zip("dQ dK dV".split(), g_std, g_fl):
        print(f"backward: max |{name} flash - {name} autograd| = {(a - b).abs().max().item():.2e}")
    # D = rowsum(dO * O) equals rowsum(dA * A)
    with torch.no_grad():
        s = q @ k.transpose(-2, -1) / math.sqrt(d)
        s = s.masked_fill(~torch.ones(T, T, dtype=torch.bool).tril(), float("-inf"))
        A = s.softmax(-1)
        dA = dO @ v.transpose(-2, -1)
        D1 = (dO * o_std).sum(-1)
        D2 = (dA * A).sum(-1)
    print(f"D = rowsum(dO*O) vs rowsum(dA*A): max diff {(D1 - D2).abs().max().item():.2e}")
    T1 = 1024
    q1, k1, v1 = (torch.randn(T1, 64, requires_grad=True) for _ in range(3))
    b_std, b_fl = saved_bytes(standard_attention, q1, k1, v1), saved_bytes(flash_attention, q1, k1, v1)
    print(f"saved bytes at T=1024, d=64, float32: standard {b_std:,} vs flash {b_fl:,} -> {b_std / b_fl:.1f}x less")
    t_std = time_fn(lambda: standard_attention(q1, k1, v1).sum().backward())
    t_fl = time_fn(lambda: flash_attention(q1, k1, v1).sum().backward())
    t_sdpa = time_fn(lambda: F.scaled_dot_product_attention(q1[None], k1[None], v1[None], is_causal=True).sum().backward())
    print(f"time fwd+bwd at T=1024: standard {t_std * 1e3:.1f} ms, our Python-loop flash {t_fl * 1e3:.1f} ms, "
          f"F.scaled_dot_product_attention {t_sdpa * 1e3:.1f} ms")
    n_tiles_causal = sum(1 for i in range(0, T1, 64) for j in range(0, i + 64, 64))
    print(f"tiles computed at T=1024, block 64: causal {n_tiles_causal} of {(T1 // 64) ** 2} "
          f"({100 * n_tiles_causal / (T1 // 64) ** 2:.0f}%)")

    # ---- data for the language-model experiments -----------------------------------------------
    text = load_text(PAPER_TXT)
    tok = CharTokenizer(sorted(set(text)))
    train, val = split_data(tok.encode(text))
    V = tok.vocab_size
    lm_steps = int(300 * half)

    # ---- 3. sliding window ---------------------------------------------------------------------
    banner("3. Sliding-window attention")
    m8 = sliding_window_mask(8, 3)
    print("window 3, T = 8 (rows = queries, 1 = may attend):")
    for row in m8.int().tolist():
        print("  " + " ".join(str(x) for x in row))
    print("dilated (window 3, dilation 2), row 7:", sliding_window_mask(8, 3, 2)[7].int().tolist())
    print("receptive field of the last token (T = 256, window 8):")
    for n_layers in (1, 2, 4, 8):
        rf = receptive_field(sliding_window_mask(256, 8), n_layers)[255].sum().item()
        print(f"  {n_layers} layers: {rf:3d} tokens  (formula 1 + L(w-1) = {1 + n_layers * 7})")
    win_steps = int(600 * half)
    print(f"\nlab GPT on the paper text (d=128, 4 layers, block 128, batch 16, {win_steps} steps):")
    print(f"{'model':>14} {'params':>9} {'best val':>9} {'last val':>9} {'best @ pos 96-128':>18} {'time':>6}")
    lm_models = {}
    for name, kw in [("full", dict(mixer="attn")), ("window 32", dict(mixer="window", window=32)),
                     ("window 8", dict(mixer="window", window=8))]:
        m = build_model(V, max_seq_len=128, **kw)
        best, final, secs = train_lm(m, train, val, steps=win_steps)
        lm_models[name] = m
        late = loss_by_position(m, val, T_eval=128, stride=64)[96:128].mean().item()
        print(f"{name:>14} {m.num_params():9,d} {best:9.3f} {final:9.3f} {late:18.3f} {secs:5.0f}s")
    win_buckets = ((0, 8), (8, 32), (32, 64), (64, 128))
    print("\nmean loss by position in a 128-token window (best weights):")
    print(f"{'model':>14} " + " ".join(f"{f'{a}-{b}':>8}" for a, b in win_buckets))
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for ci, name in enumerate(lm_models):
        curve = loss_by_position(lm_models[name], val, T_eval=128, stride=64)
        print(f"{name:>14} " + " ".join(f"{x:8.3f}" for x in bucket_means(curve, win_buckets)))
        ax.plot(np.arange(7, 128), np.convolve(curve.numpy(), np.ones(8) / 8, "valid"), color=C[ci], lw=1.6, label=name)
    ax.axvline(29, color="#777", ls="--", lw=1)
    ax.text(30, 3.4, "window 8 x 4 layers\n= 29 tokens", fontsize=8, color="#555")
    ax.set(xlabel="position in the window", ylabel="loss (nats, 8-position moving average)",
           title="does the model use context beyond its window?", ylim=(1.8, 3.8))
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "eff_window_position_loss.png")
    plt.close(fig)

    # ---- 4. linear attention -------------------------------------------------------------------
    banner("4. Linear attention")
    torch.manual_seed(0)
    q, k = (elu1(torch.randn(2, 2, 50, 16, dtype=torch.float64)) for _ in range(2))
    v = torch.randn(2, 2, 50, 16, dtype=torch.float64)
    print(f"parallel (cumsum) vs recurrent (RNN with matrix state): max diff "
          f"{(linear_attention_parallel(q, k, v) - linear_attention_recurrent(q, k, v)).abs().max().item():.2e}")
    print(f"chunked (chunk 16) vs recurrent form at T=50: max diff "
          f"{(linear_attention_chunked(q, k, v, chunk=16) - linear_attention_recurrent(q, k, v)).abs().max().item():.2e}")
    print("scaling, d = 64, one head, forward only, ms:")
    print(f"{'T':>6} {'softmax (T^2)':>14} {'linear non-causal':>18} {'causal cumsum':>14} {'causal chunked':>15}")
    lin_rows = []
    with torch.no_grad():
        for T in (512, 1024, 2048, 4096, 8192):
            q, k, v = (torch.randn(T, 64) for _ in range(3))
            qf, kf = elu1(q), elu1(k)
            t_soft = time_fn(lambda: standard_attention(q, k, v, causal=False))
            t_lin = time_fn(lambda: linear_attention_noncausal(qf, kf, v))
            t_linc = time_fn(lambda: linear_attention_parallel(qf, kf, v)) if T <= 4096 else float("nan")
            t_chunk = time_fn(lambda: linear_attention_chunked(qf, kf, v, chunk=64))
            lin_rows.append((T, t_soft, t_lin, t_linc, t_chunk))
            print(f"{T:6d} {t_soft * 1e3:14.2f} {t_lin * 1e3:18.3f} {t_linc * 1e3:14.2f} {t_chunk * 1e3:15.2f}")
    Tl = [r[0] for r in lin_rows]
    print(f"fitted exponents: softmax ~ T^{fit_exponent(Tl, [r[1] for r in lin_rows]):.2f}, "
          f"linear non-causal ~ T^{fit_exponent(Tl, [r[2] for r in lin_rows]):.2f}, "
          f"linear causal chunked ~ T^{fit_exponent(Tl, [r[4] for r in lin_rows]):.2f}")

    # ---- 5. RoPE context extension -------------------------------------------------------------
    banner("5. Long context with RoPE: train at 64, evaluate at 256")
    L_train, L_new = 64, 256
    base_model = build_model(V, max_seq_len=L_new)
    best, final, secs = train_lm(base_model, train, val, block=L_train, batch=32, steps=int(400 * half))
    print(f"trained at block {L_train}: best val {best:.3f} (at block {L_train}), {secs:.0f}s")
    state0 = {k_: v_.clone() for k_, v_ in base_model.state_dict().items()}
    buckets = ((0, 64), (64, 128), (128, 256))
    print(f"\nmean loss by position, no fine-tuning (windows of {L_new} from the validation text):")
    print(f"{'RoPE':>10} {'0-64':>7} {'64-128':>7} {'128-256':>8}")
    variants = [("none", "none", {}), ("pi", "pi", {}), ("ntk", "ntk", {}),
                ("yarn b=32", "yarn", {}), ("yarn b=8", "yarn", {"yarn_beta": 8.0})]
    curves = {}
    for label, method, kw in variants:
        set_rope(base_model, L_train, L_new, method, **kw)
        curve = loss_by_position(base_model, val, L_new)
        curves[label] = curve
        bm = bucket_means(curve, buckets)
        print(f"{label:>10} {bm[0]:7.3f} {bm[1]:7.3f} {bm[2]:8.3f}")
    ft_steps = int(80 * half)
    print(f"\nafter a short fine-tune at block {L_new} ({ft_steps} steps, batch 8):")
    print(f"{'RoPE':>10} {'0-64':>7} {'64-128':>7} {'128-256':>8} {'time':>6}")
    curves_ft = {}
    for label, method, kw in variants:
        base_model.load_state_dict(state0)
        set_rope(base_model, L_train, L_new, method, **kw)
        _, _, secs = train_lm(base_model, train, val, block=L_new, batch=8, steps=ft_steps, lr=3e-4, warmup=10)
        curve = loss_by_position(base_model, val, L_new)
        curves_ft[label] = curve
        bm = bucket_means(curve, buckets)
        print(f"{label:>10} {bm[0]:7.3f} {bm[1]:7.3f} {bm[2]:8.3f} {secs:5.0f}s")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    pos = np.arange(L_new)
    kern = np.ones(8) / 8
    for ci, (label, _, _) in enumerate(variants):
        ax[0].plot(pos[7:], np.convolve(curves[label].numpy(), kern, "valid"), color=C[ci], lw=1.6, label=label)
        ax[1].plot(pos[7:], np.convolve(curves_ft[label].numpy(), kern, "valid"), color=C[ci], lw=1.6, label=label)
    for a, title in zip(ax, ("no fine-tuning", f"after {ft_steps} fine-tuning steps at block 256")):
        a.axvline(L_train, color="#777", ls="--", lw=1)
        a.set(xlabel="position in the window", title=title)
        a.set_ylim(1.8, 4.2)
    ax[0].set_ylabel("loss (nats, 8-position moving average)")
    ax[1].legend(title="RoPE scaling", loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "eff_rope_extension.png")
    plt.close(fig)

    # ---- 6. state-space models -----------------------------------------------------------------
    banner("6. State-space models")
    torch.manual_seed(0)
    Dch, N, Tn = 4, 8, 64
    A = -torch.arange(1, N + 1, dtype=torch.float64).repeat(Dch, 1)            # (D, N) real negative
    Bm = torch.randn(Dch, N, dtype=torch.float64)
    Cm = torch.randn(Dch, N, dtype=torch.float64)
    delta = torch.full((Dch,), 0.05, dtype=torch.float64)
    Abar, Bbar = zoh_discretize(A, Bm, delta)
    Ae, Be = euler_discretize(A, Bm, delta)
    print(f"ZOH vs Euler at delta = 0.05, A = -1..-{N}: max |Abar diff| {(Abar - Ae).abs().max().item():.2e}, "
          f"max |Bbar diff| {(Bbar - Be).abs().max().item():.2e}")
    print(f"  worked example: A = -1, delta = 0.05: Abar = exp(-0.05) = {math.exp(-0.05):.6f} vs Euler 0.95; "
          f"Bbar/B = (1 - exp(-0.05))/1 = {1 - math.exp(-0.05):.6f} vs Euler 0.05")
    u = torch.randn(Tn, Dch, dtype=torch.float64)
    y_rec = ssm_recurrent(u, Abar, Bbar, Cm)
    y_conv = ssm_conv(u, ssm_kernel(Abar, Bbar, Cm, Tn))
    print(f"recurrence vs FFT convolution (T={Tn}, D={Dch}, N={N}): max diff {(y_rec - y_conv).abs().max().item():.2e}")
    a = torch.rand(2, 37, 3, 5, dtype=torch.float64)
    b = torch.randn(2, 37, 3, 5, dtype=torch.float64)
    print(f"parallel scan vs sequential scan (T=37): max diff {(scan_parallel(a, b) - scan_sequential(a, b)).abs().max().item():.2e}")
    mb = MambaBlock(16, d_state=4).double()
    x = torch.randn(2, 20, 16, dtype=torch.float64)
    mb.parallel = True
    y1 = mb(x)
    mb.parallel = False
    y2 = mb(x)
    print(f"Mamba block, parallel vs sequential scan: max diff {(y1 - y2).abs().max().item():.2e}")

    print(f"\n(a) paper-text LM, d=64, 2 layers, block 128, batch 16, {lm_steps} steps:")
    print(f"{'mixer':>10} {'params':>9} {'best val':>9} {'last val':>9} {'time':>6}")
    for mixer in ("attn", "linear", "ssm"):
        m = build_model(V, mixer=mixer, d=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=192, max_seq_len=128)
        best, final, secs = train_lm(m, train, val, steps=lm_steps)
        print(f"{mixer:>10} {m.num_params():9,d} {best:9.3f} {final:9.3f} {secs:5.0f}s")

    copy_steps = int(1200 * half)
    print(f"\n(b) exact copying, {COPY_V} symbols: train on lengths 1..32 ({copy_steps} steps, batch 32), d=64, 2 layers;"
          f" token accuracy on the second copy:")
    lens = (8, 16, 32, 48, 64, 128)
    print(f"{'mixer':>10} {'params':>8} {'lr':>6} " + " ".join(f"{f'n={n}':>7}" for n in lens) + f" {'time':>6}")
    copy_results = {}
    for mixer, lr in (("attn", 3e-3), ("linear", 3e-3), ("ssm", 1e-2)):   # each at its better lr of {3e-3, 1e-2}
        m = build_model(COPY_V + 2, mixer=mixer, d=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=192, max_seq_len=260)
        secs = train_copy(m, steps=copy_steps, lr=lr)
        accs = [eval_copy(m, n) for n in lens]
        copy_results[mixer] = accs
        print(f"{mixer:>10} {m.num_params():8,d} {lr:6.0e} " + " ".join(f"{a * 100:6.1f}%" for a in accs) + f" {secs:5.0f}s")
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for ci, mixer in enumerate(("attn", "linear", "ssm")):
        ax.plot(lens, [100 * a for a in copy_results[mixer]], "-o", color=C[ci], lw=1.8, ms=4,
                label={"attn": "softmax attention", "linear": "linear attention", "ssm": "selective SSM"}[mixer])
    ax.axvline(32, color="#777", ls="--", lw=1)
    ax.text(33.5, 70, "trained up to n = 32", fontsize=8, color="#555")
    ax.set(xlabel="copied length n", ylabel="accuracy on second copy (%)", title="exact copying vs length",
           ylim=(0, 105))
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "eff_copying.png")
    plt.close(fig)

    # ---- 7. speculative decoding ---------------------------------------------------------------
    banner("7. Speculative decoding on the lab GPT")
    torch.manual_seed(0)
    p_d, p_t = torch.rand(5, dtype=torch.float64), torch.rand(5, dtype=torch.float64)
    p_d, p_t = p_d / p_d.sum(), p_t / p_t.sum()
    law = speculative_output_distribution(p_d, p_t)
    print(f"tiny vocab (5): draft {p_d.numpy().round(3)}, target {p_t.numpy().round(3)}")
    print(f"  exact output law of accept/resample: {law.numpy().round(3)}; max |law - target| = {(law - p_t).abs().max().item():.1e}")
    g = torch.Generator().manual_seed(0)
    n_s = 20000
    counts = torch.zeros(5)
    n_acc = 0
    for _ in range(n_s):
        x = torch.multinomial(p_d, 1, generator=g)[0]
        tok_, ok = speculative_step(p_d, p_t, x, g)
        counts[tok_] += 1
        n_acc += ok
    print(f"  {n_s} samples: empirical {(counts / n_s).numpy().round(3)}, max |emp - target| = "
          f"{(counts / n_s - p_t).abs().max().item():.3f}; acceptance rate {n_acc / n_s:.3f} "
          f"(theory sum min(p,q) = {torch.minimum(p_d, p_t).sum().item():.3f})")

    target = lm_models["full"]
    draft = build_model(V, d=64, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=192, max_seq_len=128)
    best_d, _, secs = train_lm(draft, train, val, steps=int(400 * half), batch=32)
    print(f"\ndraft: {draft.num_params():,} params, 1 layer, val loss {best_d:.3f} ({secs:.0f}s); "
          f"target: {target.num_params():,} params, val loss "
          f"{estimate_loss(target, val, 128, 16, 10, autocast_context('cpu')):.3f}")
    prompt = torch.tensor([tok.encode("The Transformer ")])
    max_new = 100
    plain = plain_generate(target, prompt, max_new)
    spec, st = speculative_generate(target, draft, prompt, max_new, k=4, temperature=0.0)
    print(f"greedy: speculative output == target greedy output: {torch.equal(plain, spec)}")
    print(f"  '{tok.decode(spec[0].tolist())}'")
    print(f"  target forward passes: plain {max_new}, speculative {st['target_calls']} "
          f"-> {max_new / st['target_calls']:.2f}x fewer; draft acceptance {st['accepted']}/{st['proposed']} "
          f"= {st['accepted'] / st['proposed']:.2f}")
    for k_ in (2, 4, 8):
        _, st = speculative_generate(target, draft, prompt, max_new, k=k_, temperature=1.0)
        print(f"sampling, temperature 1.0, k={k_}: target passes {st['target_calls']} "
              f"({max_new / st['target_calls']:.2f}x fewer), acceptance {st['accepted'] / st['proposed']:.2f}")
    print(f"\ntotal wall time: {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
