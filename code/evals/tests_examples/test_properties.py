import pytest
pytest.importorskip('hypothesis', reason='install once: uv pip install --python .venv/bin/python hypothesis pytest-cov')
import tempfile
import numpy as np
import torch
from hypothesis import given, strategies as st
from .support import bpe, shards
from transformer import scaled_dot_product_attention as attention, make_causal_mask
from eval.bootstrap_ci import bootstrap_ci, ece

@given(st.integers(1, 8), st.integers(1, 4))
def test_attention_properties_across_shapes(t, d):
    x = torch.arange(t*d, dtype=torch.float64).reshape(1,1,t,d) / (t*d)  # (B,H,T,D)
    out, w = attention(x,x,x,make_causal_mask(t))
    assert out.shape == x.shape and torch.isfinite(out).all()
    assert torch.count_nonzero(w.triu(1)) == 0
    torch.testing.assert_close(w.sum(-1), torch.ones_like(w.sum(-1)))

@given(st.lists(st.integers(-10,10), min_size=2, max_size=12), st.integers(-10,10))
def test_layernorm_shift_invariance(values, shift):
    x = torch.tensor(values, dtype=torch.float64)  # (D,)
    norm = torch.nn.LayerNorm(len(values), elementwise_affine=False)
    torch.testing.assert_close(norm(x), norm(x+shift), atol=1e-12, rtol=1e-12)

@given(st.text(alphabet='abc \n\t', max_size=40))
def test_bpe_roundtrip_known_alphabet(text):
    tok = bpe()
    assert tok.decode(tok.encode(text)) == text

@given(st.integers(1,8), st.integers(1,8))
def test_loader_all_legal_windows(block, extra):
    with tempfile.TemporaryDirectory() as root:
        loader = shards(root, (block+extra,), block=block)
        # Replace only random selection, enumerate its complete legal domain.
        class Starts:
            def integers(self, low, high, size):
                assert low == 0 and high == extra
                return np.arange(high)
        loader.rng = Starts()
        x,y = loader.batch_numpy()  # (extra,block)
        np.testing.assert_array_equal(x[:,0], np.arange(extra))
        np.testing.assert_array_equal(y, x+1)

@given(st.lists(st.integers(0,1), min_size=1, max_size=20))
def test_existing_eval_scorer_bounds(values):
    result = bootstrap_ci(values, resamples=64)
    assert 0 <= result['low'] <= result['high'] <= 1
    assert 0 <= result['mean'] <= 1
    assert ece(values, values)['ece'] == 0
