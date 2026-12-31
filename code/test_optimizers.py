"""
test_optimizers.py -- Tests for Chapter 18 (Optimization deep dive).

Run:
    python -m pytest code/test_optimizers.py -q
"""

import importlib.util
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("optexp", HERE / "12_optimization_experiments.py")
optexp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(optexp)

torch.manual_seed(0)


def _quadratic(n=6, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    A = A @ A.T + n * np.eye(n)              # symmetric positive definite
    b = rng.standard_normal(n)
    w0 = rng.standard_normal(n)
    return A, b, w0


def test_numpy_adam_matches_torch_adam():
    """Our 10-line Adam reproduces torch.optim.Adam step for step (20 steps, atol 1e-6)."""
    A, b, w0 = _quadratic()
    w_np, state = w0.copy(), {}
    w_t = torch.tensor(w0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([w_t], lr=0.05, betas=(0.9, 0.98), eps=1e-9)
    A_t, b_t = torch.tensor(A), torch.tensor(b)
    for _ in range(20):
        w_np = optexp.adam_step(w_np, A @ w_np - b, state, lr=0.05, beta1=0.9, beta2=0.98, eps=1e-9)
        opt.zero_grad()
        (0.5 * w_t @ A_t @ w_t - b_t @ w_t).backward()
        opt.step()
        assert np.allclose(w_np, w_t.detach().numpy(), atol=1e-6)


def test_numpy_adamw_matches_torch_adamw():
    """Decoupled decay as in torch.optim.AdamW: w *= (1 - lr*lambda) before the Adam step."""
    A, b, w0 = _quadratic(seed=1)
    w_np, state = w0.copy(), {}
    w_t = torch.tensor(w0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.AdamW([w_t], lr=0.05, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.1)
    A_t, b_t = torch.tensor(A), torch.tensor(b)
    for _ in range(20):
        w_np = optexp.adam_step(w_np, A @ w_np - b, state, lr=0.05, beta1=0.9, beta2=0.98,
                                eps=1e-9, weight_decay=0.1, decoupled=True)
        opt.zero_grad()
        (0.5 * w_t @ A_t @ w_t - b_t @ w_t).backward()
        opt.step()
        assert np.allclose(w_np, w_t.detach().numpy(), atol=1e-6)


def test_decoupled_decay_differs_from_l2_under_adam():
    """Loshchilov & Hutter, Proposition 2: no L2 coefficient reproduces decoupled decay
    when the preconditioner is not a multiple of the identity. One Adam step on two
    coordinates with gradients of very different size: L2 shrinks the big-gradient
    coordinate by ~0, AdamW shrinks both by exactly lr*lambda*w."""
    w = np.array([1.0, 1.0])
    g = np.array([100.0, 0.01])
    w_none = optexp.adam_step(w.copy(), g, {}, lr=1e-3)
    w_l2 = optexp.adam_step(w.copy(), g, {}, lr=1e-3, weight_decay=0.1, decoupled=False)
    w_dw = optexp.adam_step(w.copy(), g, {}, lr=1e-3, weight_decay=0.1, decoupled=True)
    shrink_l2 = w_none - w_l2
    shrink_dw = w_none - w_dw
    assert np.allclose(shrink_dw, 1e-3 * 0.1 * w)          # exactly lr*lambda*w
    assert shrink_l2[0] < 1e-12                             # L2 shrink vanishes for big gradients
    assert not np.allclose(w_l2, w_dw, atol=1e-6)
    # And for plain SGD the two are the same step (Proposition 1).
    lr, lam = 0.1, 0.05
    sgd_l2 = w - lr * (g + lam * w)
    sgd_wd = (1 - lr * lam) * w - lr * g
    assert np.allclose(sgd_l2, sgd_wd)


def test_momentum_is_an_ema_of_gradients():
    """v_t = sum_k beta^(t-k) g_k  (heavy ball), and the steady-state gain is 1/(1-beta)."""
    rng = np.random.default_rng(0)
    gs = rng.standard_normal(40)
    w, state, beta = np.zeros(1), {}, 0.9
    for g in gs:
        w = optexp.momentum_step(w, np.array([g]), state, lr=0.1, beta=beta)
    closed_form = sum(beta ** (len(gs) - 1 - k) * gs[k] for k in range(len(gs)))
    assert np.isclose(state["v"][0], closed_form)
    # constant gradient: v -> g/(1-beta)
    w, state = np.zeros(1), {}
    for _ in range(300):
        w = optexp.momentum_step(w, np.array([1.0]), state, lr=0.1, beta=beta)
    assert np.isclose(state["v"][0], 1 / (1 - beta), atol=1e-6)


def test_bias_correction_recovers_constant_gradient():
    """With constant gradient g, v_t = (1-beta^t) g^2, so v_t/(1-beta^t) = g^2 at every t."""
    w, state = np.zeros(3), {}
    g = np.array([0.5, -2.0, 7.0])
    for t in range(1, 8):
        w = optexp.adam_step(w, g, state, lr=0.0, beta1=0.9, beta2=0.98)
        assert np.allclose(state["m"] / (1 - 0.9 ** t), g)
        assert np.allclose(state["v"] / (1 - 0.98 ** t), g ** 2)


def test_effective_window():
    """1/(1-beta): 10 for 0.9, 50 for 0.98, 1000 for 0.999; the last `window` gradients
    carry 1 - beta^window ~ 63% of the total weight."""
    for beta, win in [(0.9, 10), (0.98, 50), (0.999, 1000)]:
        assert math.isclose(1 / (1 - beta), win, rel_tol=1e-9)
        assert abs((1 - beta ** win) - (1 - math.e ** -1)) < 0.02


def test_xavier_preserves_variance_through_linear_layer():
    """Var(out) = fan_in * Var(w) * Var(x). Xavier-uniform with fan_in = fan_out gives
    Var(w) = 1/fan_in, so Var(out)/Var(x) ~ 1 (no non-linearity)."""
    torch.manual_seed(0)
    fan = 1024
    W = nn.init.xavier_uniform_(torch.empty(fan, fan))
    x = torch.randn(4096, fan)
    ratio = (x @ W.T).var().item() / x.var().item()
    assert abs(ratio - 1) < 0.05
    # and the general identity for an arbitrary std
    W2 = torch.randn(fan, fan) * 0.03
    pred = fan * 0.03 ** 2 * x.var().item()
    assert abs((x @ W2.T).var().item() / pred - 1) < 0.05


def test_kaiming_preserves_variance_through_relu():
    """ReLU halves the second moment, so gain sqrt(2) keeps E[out^2] ~ Var(x)."""
    torch.manual_seed(0)
    fan = 1024
    x = torch.randn(4096, fan)
    W = nn.init.kaiming_normal_(torch.empty(fan, fan), nonlinearity="relu")
    h = torch.relu(x @ W.T)
    assert abs(h.pow(2).mean().item() / x.var().item() - 1) < 0.05


def test_bf16_cannot_represent_1_plus_1e4():
    """bf16 keeps 8 significand bits (7 stored): spacing at 1.0 is 2^-7 = 0.0078."""
    assert torch.tensor(1 + 1e-4, dtype=torch.bfloat16).item() == 1.0
    assert torch.tensor(1 + 1e-4, dtype=torch.float32).item() != 1.0
    assert torch.finfo(torch.bfloat16).eps == 2 ** -7
    assert torch.finfo(torch.float16).eps == 2 ** -10
    assert torch.finfo(torch.float32).eps == 2 ** -23
    # range: fp16 overflows at 65504, bf16 has fp32's exponent range
    assert math.isinf(torch.tensor(70000.0, dtype=torch.float16).item())
    assert math.isfinite(torch.tensor(70000.0, dtype=torch.bfloat16).item())


def test_toy_gradient_and_contraction():
    """SGD on 0.5*(x^2 + kappa*y^2) contracts each coordinate by (1 - lr*lambda)."""
    p = np.array([2.0, -0.5])
    assert np.allclose(optexp.toy_grad(p), [2.0, -0.5 * optexp.KAPPA])
    lr = 0.019
    q = optexp.sgd_step(p, optexp.toy_grad(p), lr)
    assert np.allclose(q, [(1 - lr) * 2.0, (1 - lr * optexp.KAPPA) * -0.5])


def test_param_groups_exclude_biases_norms_embeddings():
    from transformer import Transformer, TransformerConfig
    cfg = TransformerConfig(src_vocab=20, tgt_vocab=20, d_model=16, n_layers=1, n_heads=2,
                            d_ff=32, dropout=0.0, max_len=10)
    model = Transformer(cfg)
    groups = optexp.build_param_groups(model, 0.1)
    decayed, not_decayed = groups[0]["params"], groups[1]["params"]
    all_params = {id(p) for p in model.parameters()}
    assert {id(p) for p in decayed} | {id(p) for p in not_decayed} == all_params
    assert not {id(p) for p in decayed} & {id(p) for p in not_decayed}   # exactly one group each
    assert len(decayed) + len(not_decayed) == len(all_params)
    assert all(p.dim() >= 2 for p in decayed)
    emb = model.src_embed.lut.weight
    assert any(p is emb for p in not_decayed) and not any(p is emb for p in decayed)
    ln = model.encoder.layers[0].sub1.norm.weight
    assert any(p is ln for p in not_decayed)
