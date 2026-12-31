"""Unit and metamorphic tests: an independent answer for each contract."""
import pytest
import torch
from .support import tiny
from transformer import (scaled_dot_product_attention as attention, make_causal_mask,
                         Transformer, TransformerConfig)
from lab_gpt.my_gpt import CausalSelfAttention, RMSNorm, rope_cache

@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_attention_shape_probability_causality(dtype):
    torch.manual_seed(0)
    x = torch.randn(2, 2, 5, 4, dtype=dtype)  # (B,H,T,D)
    out, weights = attention(x, x, x, make_causal_mask(5))  # (B,H,T,D), (B,H,T,T)
    assert out.shape == x.shape and out.dtype == dtype and out.device.type == 'cpu'
    torch.testing.assert_close(weights.sum(-1), torch.ones(2, 2, 5, dtype=dtype))
    assert torch.count_nonzero(weights.triu(1)) == 0
    changed = x.clone()  # (B,H,T,D)
    changed[:, :, 3:] += 10
    perturbed, _ = attention(changed, changed, changed, make_causal_mask(5))
    torch.testing.assert_close(out[:, :, :3], perturbed[:, :, :3], atol=0, rtol=0)

def test_unpositioned_unmasked_attention_permutation_equivariance():
    torch.manual_seed(0)
    x = torch.randn(1, 2, 5, 4, dtype=torch.float64)  # (B,H,T,D)
    p = torch.tensor([3, 0, 4, 1, 2])  # (T,)
    expected, _ = attention(x, x, x)
    actual, _ = attention(x[:, :, p], x[:, :, p], x[:, :, p])
    torch.testing.assert_close(actual, expected[:, :, p], atol=1e-12, rtol=1e-12)

def test_layernorm_exact_variance_formula():
    x = torch.tensor([[1., 2., 3., 4.]], dtype=torch.float64)  # (B,D)
    norm = torch.nn.LayerNorm(4, elementwise_affine=False, eps=1e-5)
    y = norm(x)  # (B,D)
    torch.testing.assert_close(y.mean(-1), torch.zeros(1, dtype=x.dtype), atol=1e-15, rtol=0)
    v = x.var(-1, unbiased=False)  # (B,)
    torch.testing.assert_close(y.var(-1, unbiased=False), v / (v + norm.eps))

def test_attention_gradcheck_and_finite_difference():
    torch.manual_seed(0)
    args = tuple(torch.randn(1, 1, 3, 2, dtype=torch.float64, requires_grad=True) for _ in range(3))
    f = lambda q, k, v: attention(q, k, v)[0]
    assert torch.autograd.gradcheck(f, args, eps=1e-6, atol=1e-5, rtol=1e-3)
    q, k, v = args  # each (B,H,T,D)
    analytic = torch.autograd.grad(f(q, k, v).sum(), q)[0].flatten()[0]
    plus, minus = q.detach().clone(), q.detach().clone()
    plus.flatten()[0] += 1e-6
    minus.flatten()[0] -= 1e-6
    numeric = (f(plus, k, v).sum() - f(minus, k, v).sum()) / 2e-6
    torch.testing.assert_close(analytic, numeric, atol=1e-8, rtol=1e-5)

def test_gpt_init_invariants():
    m = tiny().eval()
    ids = torch.tensor([[1, 2, 3, 4, 5]])  # (B,T)
    out = m(ids)  # (B,T,V)
    assert out.shape == (1, 5, 16) and out.dtype == torch.float32 and out.device.type == 'cpu'
    assert torch.isfinite(out).all()
    assert m.head.weight is m.embed.weight
    assert m.num_params() == 16*16 + (2*16*16 + 2*16*8 + 3*16*32 + 2*16) + 16
    changed = ids.clone()
    changed[:, 3:] = 7
    torch.testing.assert_close(m(changed)[:, :3], out[:, :3], atol=0, rtol=0)
    cache = m.new_cache()
    joined = torch.cat([m(ids[:, :2], cache), m(ids[:, 2:], cache)], dim=1)
    torch.testing.assert_close(joined, out, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(tiny().eval()(ids), out, atol=0, rtol=0)
    m(ids)  # Refresh full-sequence weights after the cached chunk.
    weights = m.blocks[0].attn.attn_weights  # (B,H,T,T)
    assert torch.count_nonzero(weights.triu(1)) == 0
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights.sum(-1)))

def test_rmsnorm_does_not_center():
    x = torch.ones(1, 4)  # (B,D)
    y = RMSNorm(4)(x)  # (B,D)
    assert y.mean() > .99
    torch.testing.assert_close(y.square().mean(-1), torch.tensor([1/(1+1e-6)]))

def test_encoder_decoder_contract():
    torch.manual_seed(0)
    cfg = TransformerConfig(src_vocab=16, tgt_vocab=16, d_model=16, n_layers=1,
                            n_heads=2, d_ff=32, dropout=0, max_len=16)
    model = Transformer(cfg).eval()
    src = torch.tensor([[1, 2, 3, 0]])  # (B,S)
    tgt = torch.tensor([[1, 4, 5]])  # (B,T)
    logits = model(src, tgt)  # (B,T,V)
    assert logits.shape == (1, 3, 16) and torch.isfinite(logits).all()
    changed = tgt.clone()
    changed[:, -1] = 6
    torch.testing.assert_close(model(src, changed)[:, :-1], logits[:, :-1], atol=0, rtol=0)
