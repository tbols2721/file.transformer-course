"""
test_interpretability.py -- Tests for the interpretability tools of chapter 20.

Run:
    OMP_NUM_THREADS=4 python -m pytest code/test_interpretability.py -q

The GPT-2 tests need the cached "gpt2" weights (downloaded by chapter 11).
"""

import importlib
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
interp = importlib.import_module("13_interpretability")

torch.manual_seed(0)


# --- detectors on synthetic patterns ------------------------------------------
def test_induction_score_is_one_on_perfect_pattern_and_near_zero_on_uniform():
    period, T = 10, 20
    A = torch.zeros(T, T)
    for t in range(T):
        src = t - period + 1
        A[t, src if src >= 0 else 0] = 1.0           # second half: look at t-T+1
    assert interp.induction_score(A, period).item() == pytest.approx(1.0)
    # uniform over all T keys: each entry is 1/T
    U = torch.full((T, T), 1.0 / T)
    assert interp.induction_score(U, period).item() == pytest.approx(1.0 / T)
    # a large uniform pattern scores ~0
    U = torch.full((400, 400), 1.0 / 400)
    assert interp.induction_score(U, 200).item() == pytest.approx(0.0, abs=0.01)
    # batched: (L, H, T, T) -> (L, H)
    assert interp.induction_score(A.expand(2, 3, T, T), period).shape == (2, 3)


def test_prev_token_and_first_token_scores_on_synthetic_patterns():
    T = 12
    P = torch.zeros(T, T)
    P[0, 0] = 1.0
    for t in range(1, T):
        P[t, t - 1] = 1.0                            # always one token back
    assert interp.prev_token_score(P).item() == pytest.approx(1.0)
    assert interp.first_token_score(P).item() == pytest.approx(1.0 / (T - 1))
    S = torch.zeros(T, T)
    S[:, 0] = 1.0                                    # everything to position 0
    assert interp.first_token_score(S).item() == pytest.approx(1.0)
    assert interp.prev_token_score(S).item() == pytest.approx(1.0 / (T - 1))
    # causal-uniform baseline matches the formula
    C = torch.tril(torch.ones(T, T))
    C = C / C.sum(-1, keepdim=True)
    assert interp.prev_token_score(C).item() == pytest.approx(interp.uniform_prev_baseline(T))


# --- GPT-2 -------------------------------------------------------------------
@pytest.fixture(scope="module")
def gpt2():
    return interp.load_gpt2()


def test_repeated_random_tokens_second_copy_is_much_easier(gpt2):
    tok, model = gpt2
    period = 30
    seq = interp.repeated_random_tokens(model.config.vocab_size, period, seed=0,
                                        bos=tok.bos_token_id)
    nll = interp.sequence_loss(model, seq)
    first, second = nll[:period].mean().item(), nll[period:].mean().item()
    assert first > 5.0                               # random tokens: unpredictable
    assert second < 0.25 * first                     # the copy: predicted


def test_logit_lens_last_layer_equals_model_logits(gpt2):
    tok, model = gpt2
    ids = tok("Attention is all you need", return_tensors="pt").input_ids
    resid = interp.residual_stream(model, ids)
    assert len(resid) == model.config.n_layer + 1
    assert resid[0].shape == (ids.shape[1], model.config.n_embd)
    lens = interp.logit_lens(model, resid)           # (L+1, T, V)
    with torch.no_grad():
        logits = model(ids).logits[0]
    assert torch.allclose(lens[-1], logits, atol=1e-4)
    # earlier depths are NOT the final logits
    assert not torch.allclose(lens[0], logits, atol=1e-2)


def test_ablating_a_head_changes_outputs_and_restores_afterwards(gpt2):
    tok, model = gpt2
    ids = tok("The quick brown fox jumps over the lazy dog.", return_tensors="pt").input_ids
    with torch.no_grad():
        base = model(ids).logits
    for mode in ("zero", "mean"):
        with interp.ablate_heads(model, [(4, 11)], mode):
            with torch.no_grad():
                abl = model(ids).logits
        assert not torch.allclose(abl, base, atol=1e-3)
    with torch.no_grad():
        after = model(ids).logits                    # hooks removed
    assert torch.allclose(after, base)
    # ablating with an empty list is a no-op
    with interp.ablate_heads(model, [], "zero"):
        with torch.no_grad():
            same = model(ids).logits
    assert torch.allclose(same, base)


def test_gpt2_has_a_sharp_previous_token_head(gpt2):
    tok, model = gpt2
    ids = tok("Attention is all you need, and the Transformer uses it.",
              return_tensors="pt").input_ids
    A = interp.get_attentions(model, ids)
    assert A.shape[:2] == (12, 12)
    assert torch.allclose(A.sum(-1), torch.ones_like(A.sum(-1)), atol=1e-4)
    assert interp.prev_token_score(A).max() > 0.95   # L4H11 in practice


# --- probe ----------------------------------------------------------------
def test_linear_probe_learns_a_linearly_separable_feature():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(2000, 16, generator=g)
    y = (X[:, 3] > 0).long()
    acc, n = interp.linear_probe(X, y)
    assert n <= 2000 and acc > 0.9
    # unrelated labels: about chance
    y2 = torch.randint(0, 2, (2000,), generator=g)
    acc2, _ = interp.linear_probe(X, y2)
    assert acc2 < 0.7
