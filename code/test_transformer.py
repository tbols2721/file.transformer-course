"""
test_transformer.py -- Tests that check the implementation against the
mathematical properties claimed in the paper and the tutorial.

Run:
    OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/test_transformer.py -q   # from the repository root
"""

import math

import pytest
import torch
import torch.nn.functional as F

from transformer import (MultiHeadAttention, PositionalEncoding, Transformer,
                         TransformerConfig, count_parameters,
                         label_smoothed_loss, make_causal_mask, make_pad_mask,
                         noam_lr, scaled_dot_product_attention)

torch.manual_seed(0)


def small_cfg(**kw):
    base = dict(src_vocab=50, tgt_vocab=50, d_model=32, n_layers=2, n_heads=4,
                d_ff=64, dropout=0.0, max_len=100)
    base.update(kw)
    return TransformerConfig(**base)


# --- Eq. (1) ---------------------------------------------------------------
def test_attention_weights_are_a_distribution():
    q, k, v = (torch.randn(2, 3, 5, 8) for _ in range(3))
    _, w = scaled_dot_product_attention(q, k, v)
    assert torch.all(w >= 0)
    assert torch.allclose(w.sum(-1), torch.ones(2, 3, 5))


def test_matches_pytorch_builtin():
    q, k, v = (torch.randn(2, 4, 6, 16) for _ in range(3))
    mask = make_causal_mask(6)
    ours, _ = scaled_dot_product_attention(q, k, v, mask)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert torch.allclose(ours, ref, atol=1e-5)


def test_scaling_keeps_unit_variance():
    # Footnote 4: q.k has variance d_k; dividing by sqrt(d_k) restores 1.
    d_k = 256
    q, k = torch.randn(20000, d_k), torch.randn(20000, d_k)
    dots = (q * k).sum(-1)
    assert abs(dots.var().item() / d_k - 1) < 0.05
    assert abs((dots / math.sqrt(d_k)).var().item() - 1) < 0.05


def test_attention_backward_formulas():
    """The hand-derived gradients of Chapter 8 match autograd:
    dV = A^T dO,  dA = dO V^T,  dS = A * (dA - rowsum(dA * A)),
    dQ = dS K / sqrt(d),  dK = dS^T Q / sqrt(d)."""
    n, d = 5, 8
    Q, K, V = (torch.randn(n, d, dtype=torch.float64, requires_grad=True) for _ in range(3))
    out, A = scaled_dot_product_attention(Q, K, V)
    dO = torch.randn(n, d, dtype=torch.float64)
    out.backward(dO)
    A = A.detach()
    dV = A.T @ dO
    dA = dO @ V.detach().T
    dS = A * (dA - (dA * A).sum(-1, keepdim=True))
    dQ = dS @ K.detach() / math.sqrt(d)
    dK = dS.T @ Q.detach() / math.sqrt(d)
    assert torch.allclose(V.grad, dV)
    assert torch.allclose(Q.grad, dQ)
    assert torch.allclose(K.grad, dK)


def test_softmax_jacobian():
    """d softmax_i / d s_j = p_i (delta_ij - p_j)  i.e.  J = diag(p) - p p^T."""
    s = torch.randn(6, dtype=torch.float64)
    J = torch.autograd.functional.jacobian(lambda z: z.softmax(-1), s)
    p = s.softmax(-1)
    assert torch.allclose(J, torch.diag(p) - torch.outer(p, p))


# --- Sec 3.2.2 -------------------------------------------------------------
def test_multihead_equals_separate_heads():
    """One D x D projection reshaped into H heads == H separate D x Dk heads."""
    D, H = 16, 4
    Dk = D // H
    mha = MultiHeadAttention(D, H, dropout=0.0).eval()
    x = torch.randn(1, 5, D)
    fast = mha(x, x, x)

    heads = []
    for i in range(H):
        sl = slice(i * Dk, (i + 1) * Dk)
        Wq, bq = mha.w_q.weight[sl], mha.w_q.bias[sl]   # W_i^Q as in the paper
        Wk, bk = mha.w_k.weight[sl], mha.w_k.bias[sl]
        Wv, bv = mha.w_v.weight[sl], mha.w_v.bias[sl]
        qi, ki, vi = x @ Wq.T + bq, x @ Wk.T + bk, x @ Wv.T + bv
        heads.append(torch.softmax(qi @ ki.transpose(-1, -2) / math.sqrt(Dk), -1) @ vi)
    slow = mha.w_o(torch.cat(heads, dim=-1))
    assert torch.allclose(fast, slow, atol=1e-5)


# --- Masks (Sec 3.1, 3.2.3) --------------------------------------------------
def test_decoder_is_causal():
    """Changing a *future* target token must not change earlier outputs."""
    model = Transformer(small_cfg()).eval()
    src = torch.randint(1, 50, (1, 7))
    tgt = torch.randint(1, 50, (1, 6))
    out1 = model(src, tgt)
    tgt2 = tgt.clone()
    tgt2[0, 4] = (tgt[0, 4] % 49) + 1   # change position 4
    out2 = model(src, tgt2)
    assert torch.allclose(out1[:, :4], out2[:, :4], atol=1e-5)  # positions 0..3 unaffected
    assert not torch.allclose(out1[:, 4:], out2[:, 4:])


def test_padding_is_ignored():
    """Extra PAD tokens on the source must not change the result."""
    model = Transformer(small_cfg()).eval()
    src = torch.randint(1, 50, (1, 5))
    src_padded = torch.cat([src, torch.zeros(1, 4, dtype=torch.long)], dim=1)
    tgt = torch.randint(1, 50, (1, 4))
    assert torch.allclose(model(src, tgt), model(src_padded, tgt), atol=1e-5)


def test_mask_shapes():
    assert make_causal_mask(4).shape == (1, 1, 4, 4)
    assert make_pad_mask(torch.ones(3, 7, dtype=torch.long)).shape == (3, 1, 1, 7)


def test_self_attention_without_positions_is_permutation_equivariant():
    """Why positional encodings are needed: shuffling the input just shuffles
    the output -- attention alone has no notion of order."""
    mha = MultiHeadAttention(16, 4, dropout=0.0).eval()
    x = torch.randn(1, 6, 16)
    perm = torch.randperm(6)
    assert torch.allclose(mha(x, x, x)[:, perm], mha(x[:, perm], x[:, perm], x[:, perm]),
                          atol=1e-5)


# --- Sec 3.5 -----------------------------------------------------------------
def test_positional_encoding_values_and_shift_property():
    D = 16
    pe = PositionalEncoding(D, dropout=0.0, max_len=60).pe[0]
    assert torch.allclose(pe[0, 0::2], torch.zeros(D // 2))      # sin(0)
    assert torch.allclose(pe[0, 1::2], torch.ones(D // 2))       # cos(0)
    assert abs(pe[7, 0].item() - math.sin(7)) < 1e-6              # i=0 -> sin(pos)
    # PE[pos+k] = M_k PE[pos] with M_k block-diagonal 2x2 rotations
    k = 5
    M = torch.zeros(D, D)
    for i in range(D // 2):
        w = 1 / 10000 ** (2 * i / D)
        c, s = math.cos(w * k), math.sin(w * k)
        M[2 * i:2 * i + 2, 2 * i:2 * i + 2] = torch.tensor([[c, s], [-s, c]])
    assert torch.allclose(pe[k:], pe[:-k] @ M.T, atol=1e-5)


# --- Sec 3.4 / Table 3 -------------------------------------------------------
def test_weight_tying():
    m = Transformer(small_cfg())
    assert m.src_embed.lut.weight is m.tgt_embed.lut.weight is m.generator.weight


@pytest.mark.parametrize("cfg, expected", [
    (TransformerConfig(), 63_082_496),        # paper: "65M" (its exact vocab differs)
    (TransformerConfig.big(), 214_245_376),   # paper: 213M
])
def test_parameter_counts(cfg, expected):
    """Matches the closed-form count derived in tutorial chapter 8."""
    assert count_parameters(Transformer(cfg)) == expected


def test_output_shape():
    m = Transformer(small_cfg())
    assert m(torch.randint(1, 50, (3, 9)), torch.randint(1, 50, (3, 4))).shape == (3, 4, 50)


# --- Sec 5.3 / 5.4 -----------------------------------------------------------
def test_noam_schedule_peaks_at_warmup():
    lrs = [noam_lr(s) for s in range(1, 20001)]
    assert max(range(len(lrs)), key=lrs.__getitem__) + 1 == 4000
    assert abs(max(lrs) - 512 ** -0.5 * 4000 ** -0.5) < 1e-12   # ~7.0e-4


def test_label_smoothing_optimum():
    """The loss is minimised exactly when the model predicts the smoothed
    distribution, not a one-hot -- the model 'learns to be more unsure'."""
    V, eps = 10, 0.1
    target = torch.tensor([3])
    smoothed = torch.full((1, 1, V), eps / (V - 1))
    smoothed[0, 0, 3] = 1 - eps
    best = label_smoothed_loss(smoothed.log(), target, eps, pad_idx=-1)
    onehot_ish = torch.full((1, 1, V), -20.0)
    onehot_ish[0, 0, 3] = 20.0
    assert best < label_smoothed_loss(onehot_ish, target, eps, pad_idx=-1)
    # at the optimum the loss equals the entropy of the smoothed distribution
    p = smoothed.flatten()
    assert abs(best.item() - (-(p * p.log()).sum()).item()) < 1e-5


def test_can_overfit_one_batch():
    """Sanity check every training loop should pass: loss goes to ~0 on a
    single repeated batch."""
    m = Transformer(small_cfg())
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    src, tgt = torch.randint(1, 50, (4, 6)), torch.randint(1, 50, (4, 6))
    for _ in range(150):
        loss = F.cross_entropy(m(src, tgt[:, :-1]).flatten(0, 1), tgt[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05
