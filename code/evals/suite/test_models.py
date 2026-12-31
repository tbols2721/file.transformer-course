"""Independent oracles for both implementations, not copied forward passes."""
import math
import pytest
import torch
from hypothesis import given, strategies as st
from .support import gpt, translation
from transformer import scaled_dot_product_attention as attention, make_causal_mask, make_tgt_mask
from lab_gpt.my_gpt import SwiGLU, apply_rope, rope_cache


@pytest.mark.unit
@pytest.mark.parametrize('factory', [gpt, translation])
def test_shape_causality_and_tying(factory):
    model = factory().eval()
    src = torch.tensor([[3, 4, 5, 0], [5, 3, 0, 0]])  # (B,S)
    ids = torch.tensor([[1, 6, 7], [1, 8, 9]])  # (B,T)
    call = (lambda t: model(t)) if factory is gpt else (lambda t: model(src, t))
    out = call(ids)  # (B,T,V)
    assert out.shape == (2, 3, 16) and out.dtype == torch.float32
    changed = ids.clone(); changed[:, -1] = 12
    torch.testing.assert_close(call(changed)[:, :-1], out[:, :-1], atol=0, rtol=0)
    assert torch.isfinite(out).all()
    if factory is gpt:
        assert model.head.weight is model.embed.weight
    else:
        assert model.generator.weight is model.src_embed.lut.weight
        assert model.generator.weight is model.tgt_embed.lut.weight
        padded = torch.cat([src, torch.zeros(2, 2, dtype=torch.long)], 1)  # (B,S+2)
        torch.testing.assert_close(model(padded, ids), out, atol=2e-6, rtol=1e-5)


@pytest.mark.unit
def test_combined_mask_independent_truth_table():
    tokens = torch.tensor([[1, 4, 0]])  # (B,T)
    assert make_tgt_mask(tokens).tolist() == [[[[True, False, False],
                                             [True, True, False], [True, True, False]]]]


@pytest.mark.property
@given(st.integers(1, 8), st.integers(1, 4))
def test_attention_probability_and_equivariance(t, d):
    torch.manual_seed(62)
    q, k, v = [torch.randn(1, 2, t, d, dtype=torch.float64) for _ in range(3)]  # (B,H,T,D)
    base, _ = attention(q, k, v)
    p = torch.arange(t-1, -1, -1)  # (T,)
    perm, _ = attention(q[:, :, p], k[:, :, p], v[:, :, p])
    torch.testing.assert_close(perm, base[:, :, p], atol=1e-12, rtol=1e-12)
    out, w = attention(q, k, v, make_causal_mask(t))
    assert out.shape == q.shape and torch.count_nonzero(w.triu(1)) == 0
    torch.testing.assert_close(w.sum(-1), torch.ones_like(w.sum(-1)))


@pytest.mark.unit
def test_attention_and_swiglu_gradcheck():
    torch.manual_seed(62)
    qkv = tuple(torch.randn(1, 1, 2, 2, dtype=torch.float64, requires_grad=True) for _ in range(3))
    assert torch.autograd.gradcheck(lambda q,k,v: attention(q,k,v)[0], qkv)
    layer = SwiGLU(2, 3).double()
    x = torch.randn(1, 2, 2, dtype=torch.float64, requires_grad=True)  # (B,T,D)
    assert torch.autograd.gradcheck(layer, (x,))


@pytest.mark.property
@given(st.integers(1, 5), st.integers(1, 5))
def test_gpt_cache_chunk_equivalence(a, b):
    model = gpt().eval()
    ids = (torch.arange(a+b) % 16).unsqueeze(0)  # (B=1,T)
    with torch.no_grad():
        full = model(ids)  # (B,T,V)
        cache = model.new_cache()
        chunked = torch.cat([model(ids[:, :a], cache), model(ids[:, a:], cache)], 1)
    torch.testing.assert_close(chunked, full, atol=2e-6, rtol=1e-5)
    assert all(c['k'].shape == (1, 2, a+b, 8) for c in cache)


@pytest.mark.property
@given(st.integers(1, 8))
def test_rope_preserves_pair_norm(t):
    torch.manual_seed(t)
    x = torch.randn(1, 2, t, 8)  # (B,H,T,D)
    y = apply_rope(x, *rope_cache(t, 8))
    torch.testing.assert_close(x.square().sum(-1), y.square().sum(-1), atol=3e-6, rtol=1e-6)


@pytest.mark.unit
@pytest.mark.parametrize('seed', [0, 1, 2])
def test_initialization_statistics(seed):
    model = gpt(seed)
    w = model.embed.weight.detach()  # (V,D)
    assert abs(w.mean().item()) < .004
    assert .016 < w.std().item() < .024
    residual = model.blocks[0].attn.wo.weight.detach()  # (D,D)
    target = .02 / math.sqrt(2*model.cfg.n_layers)
    assert .8*target < residual.std().item() < 1.2*target
    paper = translation(seed)
    embedding = paper.src_embed.lut.weight.detach()  # (V,D)
    target = paper.cfg.d_model ** -.5
    assert .8*target < embedding.std().item() < 1.2*target
