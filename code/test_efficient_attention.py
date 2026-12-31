"""
test_efficient_attention.py -- Tests for Chapter 25 (efficient attention, long context, SSMs).

Run:
    OMP_NUM_THREADS=4 python -m pytest code/test_efficient_attention.py -q
"""

import importlib.util
import math
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("eff", HERE / "17_efficient_attention.py")
eff = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eff)

torch.manual_seed(0)


def _qkv(B=2, H=3, T=37, d=16, dtype=torch.float64, grad=True):
    return tuple(torch.randn(B, H, T, d, dtype=dtype, requires_grad=grad) for _ in range(3))


# ---- FlashAttention -------------------------------------------------------------------------
def test_tiled_forward_equals_standard():
    """Tiled forward == standard attention, causal and not, with tiles that do not divide T."""
    for causal in (True, False):
        for bq, bk in ((8, 16), (16, 8), (64, 64)):
            q, k, v = _qkv(grad=False)
            o_std = eff.standard_attention(q, k, v, causal)
            o_fl, L = eff.flash_forward(q, k, v, bq, bk, causal)
            assert torch.allclose(o_std, o_fl, atol=1e-12)
            # L is the per-row log-sum-exp of the (masked) scores
            s = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
            if causal:
                s = s.masked_fill(~torch.ones(37, 37, dtype=torch.bool).tril(), float("-inf"))
            assert torch.allclose(L, torch.logsumexp(s, -1), atol=1e-12)


def test_tiled_backward_equals_autograd_float64():
    """dQ, dK, dV from the tiled backward (recomputing P from L) == autograd of standard attention."""
    for causal in (True, False):
        q, k, v = _qkv()
        dO = torch.randn_like(q)
        g_std = torch.autograd.grad(eff.standard_attention(q, k, v, causal), (q, k, v), dO)
        g_fl = torch.autograd.grad(eff.flash_attention(q, k, v, causal, block=8), (q, k, v), dO)
        for a, b in zip(g_std, g_fl):
            assert torch.allclose(a, b, atol=1e-8)


def test_D_equals_rowsum_dA_A():
    """D = rowsum(dO * O) is the same number as Chapter 8.5's rowsum(dA * A)."""
    q, k, v = _qkv(grad=False)
    s = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    A = s.softmax(-1)
    O = A @ v
    dO = torch.randn_like(O)
    dA = dO @ v.transpose(-2, -1)
    assert torch.allclose((dO * O).sum(-1), (dA * A).sum(-1), atol=1e-12)


def test_flash_saves_at_least_4x_less_at_T_1024():
    q, k, v = (torch.randn(1024, 64, requires_grad=True) for _ in range(3))
    b_std = eff.saved_bytes(eff.standard_attention, q, k, v)
    b_fl = eff.saved_bytes(eff.flash_attention, q, k, v)
    assert b_std >= 4 * b_fl, (b_std, b_fl)
    assert b_fl < 2 * 1024 * (4 * 64 + 1) * 4           # O(T): q, k, v, O and L (plus slack)


# ---- sliding window -----------------------------------------------------------------------
def test_sliding_window_mask():
    T, w = 12, 4
    m = eff.sliding_window_mask(T, w)
    for i in range(T):
        allowed = m[i].nonzero().flatten().tolist()
        assert allowed == list(range(max(0, i - w + 1), i + 1))     # the w most recent, incl. self
        assert m[i].sum() == min(i + 1, w)
    assert torch.equal(eff.sliding_window_mask(T, T), torch.ones(T, T, dtype=torch.bool).tril())
    dil = eff.sliding_window_mask(T, 6, dilation=2)
    assert dil[11].nonzero().flatten().tolist() == [7, 9, 11]      # i - j in {0, 2, 4}
    assert not dil[11, 10]


def test_receptive_field_grows_linearly_with_depth():
    T, w = 64, 5
    m = eff.sliding_window_mask(T, w)
    for L in (1, 2, 3, 5):
        assert eff.receptive_field(m, L)[T - 1].sum().item() == 1 + L * (w - 1)


def test_windowed_attention_equals_full_when_window_covers_T():
    torch.manual_seed(0)
    full = eff.CausalSelfAttention(32, 4, 2).double()
    win = eff.WindowedAttention(32, 4, 2, window=16).double()
    win.load_state_dict(full.state_dict())
    cos, sin = eff.rope_cache(16, 8)
    x = torch.randn(2, 16, 32, dtype=torch.float64)
    assert torch.allclose(full(x, cos.double(), sin.double()), win(x, cos.double(), sin.double()), atol=1e-12)


# ---- linear attention ---------------------------------------------------------------------
def test_linear_attention_recurrence_equals_parallel():
    q, k = (eff.elu1(torch.randn(2, 2, 40, 8, dtype=torch.float64)) for _ in range(2))
    v = torch.randn(2, 2, 40, 8, dtype=torch.float64)
    assert torch.allclose(eff.linear_attention_parallel(q, k, v), eff.linear_attention_recurrent(q, k, v), atol=1e-10)
    # the last row of the causal version is the non-causal answer
    assert torch.allclose(eff.linear_attention_parallel(q, k, v)[..., -1, :],
                          eff.linear_attention_noncausal(q[..., -1:, :], k, v)[..., 0, :], atol=1e-10)


# ---- state-space models -------------------------------------------------------------------
def test_zoh_matches_matrix_exponential_and_euler_limit():
    A = -torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    B = torch.tensor([[0.5, -1.0, 2.0]], dtype=torch.float64)
    delta = torch.tensor([0.1], dtype=torch.float64)
    Abar, Bbar = eff.zoh_discretize(A, B, delta)
    assert torch.allclose(Abar, torch.linalg.matrix_exp(torch.diag(delta * A[0])).diag()[None], atol=1e-12)
    # Bbar = (dA)^-1 (exp(dA) - 1) dB, term by term
    dA = delta * A
    assert torch.allclose(Bbar, (torch.exp(dA) - 1) / dA * delta * B, atol=1e-12)
    # Euler is the small-delta limit
    Ae, Be = eff.euler_discretize(A, B, delta * 1e-3)
    Az, Bz = eff.zoh_discretize(A, B, delta * 1e-3)
    assert torch.allclose(Ae, Az, atol=1e-7) and torch.allclose(Be, Bz, atol=1e-7)


def test_ssm_convolution_equals_recurrence():
    D, N, T = 3, 6, 50
    A = -torch.arange(1, N + 1, dtype=torch.float64).repeat(D, 1)
    B, C = torch.randn(D, N, dtype=torch.float64), torch.randn(D, N, dtype=torch.float64)
    Abar, Bbar = eff.zoh_discretize(A, B, torch.full((D,), 0.05, dtype=torch.float64))
    u = torch.randn(T, D, dtype=torch.float64)
    y_rec = eff.ssm_recurrent(u, Abar, Bbar, C)
    y_conv = eff.ssm_conv(u, eff.ssm_kernel(Abar, Bbar, C, T))
    assert torch.allclose(y_rec, y_conv, atol=1e-10)


def test_parallel_scan_equals_sequential():
    for T in (1, 2, 7, 32, 33):
        a = torch.rand(2, T, 3, 4, dtype=torch.float64)
        b = torch.randn(2, T, 3, 4, dtype=torch.float64)
        assert torch.allclose(eff.scan_parallel(a, b), eff.scan_sequential(a, b), atol=1e-12)


def test_selective_scan_parallel_equals_sequential_and_mamba_block():
    B, T, Din, N = 2, 19, 6, 4
    u, delta = torch.randn(B, T, Din, dtype=torch.float64), torch.rand(B, T, Din, dtype=torch.float64)
    A = -torch.rand(Din, N, dtype=torch.float64)
    Bm, Cm = torch.randn(B, T, N, dtype=torch.float64), torch.randn(B, T, N, dtype=torch.float64)
    Dp = torch.randn(Din, dtype=torch.float64)
    y1 = eff.selective_scan(u, delta, A, Bm, Cm, Dp, parallel=True)
    y2 = eff.selective_scan(u, delta, A, Bm, Cm, Dp, parallel=False)
    assert torch.allclose(y1, y2, atol=1e-12)
    torch.manual_seed(0)
    mb = eff.MambaBlock(16, d_state=4).double()
    x = torch.randn(2, 20, 16, dtype=torch.float64)
    mb.parallel = True
    out_p = mb(x)
    mb.parallel = False
    assert out_p.shape == (2, 20, 16) and torch.allclose(out_p, mb(x), atol=1e-10)


def test_mamba_block_is_causal():
    torch.manual_seed(0)
    mb = eff.MambaBlock(8, d_state=4)
    x = torch.randn(1, 12, 8)
    y = mb(x)
    x2 = x.clone()
    x2[0, 9:] += 3.0                                      # change the future only
    assert torch.allclose(y[0, :9], mb(x2)[0, :9], atol=1e-6)


# ---- speculative decoding -----------------------------------------------------------------
def test_speculative_output_law_equals_target():
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        p_d, p_t = torch.rand(7, dtype=torch.float64, generator=g), torch.rand(7, dtype=torch.float64, generator=g)
        p_d, p_t = p_d / p_d.sum(), p_t / p_t.sum()
        assert torch.allclose(eff.speculative_output_distribution(p_d, p_t), p_t, atol=1e-12)


def test_speculative_step_matches_target_statistically():
    g = torch.Generator().manual_seed(0)
    p_d = torch.tensor([0.5, 0.3, 0.1, 0.1], dtype=torch.float64)
    p_t = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
    n = 40000
    counts = torch.zeros(4)
    for _ in range(n):
        x = torch.multinomial(p_d, 1, generator=g)[0]
        tok, _ = eff.speculative_step(p_d, p_t, x, g)
        counts[tok] += 1
    assert (counts / n - p_t).abs().max() < 0.01


def test_speculative_greedy_equals_target_greedy():
    torch.manual_seed(0)
    target = eff.build_model(18, d=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=96, max_seq_len=128, seed=1)
    draft = eff.build_model(18, d=16, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=48, max_seq_len=128, seed=2)
    prompt = torch.tensor([[16, 3, 5, 7]])
    plain = eff.plain_generate(target, prompt, 40)
    for k in (1, 3, 5):
        spec, stats = eff.speculative_generate(target, draft, prompt, 40, k=k, temperature=0.0)
        assert torch.equal(plain, spec)
        assert stats["target_calls"] <= 40 and spec.shape[1] == 44


def test_speculative_sampling_is_reproducible_and_counts_consistent():
    torch.manual_seed(0)
    target = eff.build_model(18, d=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=96, max_seq_len=128, seed=1)
    draft = eff.build_model(18, d=16, n_layers=1, n_heads=2, n_kv_heads=1, d_ff=48, max_seq_len=128, seed=2)
    prompt = torch.tensor([[16, 3, 5, 7]])
    out1, st1 = eff.speculative_generate(target, draft, prompt, 30, k=4, temperature=1.0, seed=3)
    out2, st2 = eff.speculative_generate(target, draft, prompt, 30, k=4, temperature=1.0, seed=3)
    assert torch.equal(out1, out2) and st1 == st2
    assert 0 <= st1["accepted"] <= st1["proposed"] and st1["target_calls"] <= 30


# ---- RoPE scaling -------------------------------------------------------------------------
def test_rope_scaling_variants():
    cos0, sin0 = eff.rope_cache(64, 16)
    cos1, sin1 = eff.rope_cache_extended(64, 16, 64, "none")
    assert torch.allclose(cos0, cos1) and torch.allclose(sin0, sin1)
    # position interpolation: position 4p with scale 4 == position p unscaled
    cos_pi, sin_pi = eff.rope_cache_extended(256, 16, 64, "pi")
    assert torch.allclose(cos_pi[::4], cos0, atol=1e-5) and torch.allclose(sin_pi[::4], sin0, atol=1e-5)
    # NTK keeps the highest frequency (pair 0) exactly and stretches the lowest by about s
    cos_ntk, _ = eff.rope_cache_extended(256, 16, 64, "ntk")
    assert torch.allclose(cos_ntk[:64, 0], cos0[:, 0], atol=1e-5)
    # YaRN scales the tables by 0.1 ln s + 1
    cos_y, sin_y = eff.rope_cache_extended(256, 16, 64, "yarn")
    scale = 0.1 * math.log(4) + 1
    assert torch.allclose(cos_y[0], torch.full((8,), scale))
    assert torch.allclose(cos_y ** 2 + sin_y ** 2, torch.full((256, 8), scale ** 2), atol=1e-5)
