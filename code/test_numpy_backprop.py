"""
test_numpy_backprop.py -- Tests for the hand-written NumPy Transformer backprop
of Chapter 15 (code/09_transformer_numpy_backprop.py).

Three kinds of test:
  1. a float64 numerical gradient check per component (rel error < 1e-6),
  2. the full model's parameter gradients versus PyTorch autograd,
  3. a short training run with our own backprop + Adam must reduce the loss.

Run:
    OMP_NUM_THREADS=4 python -m pytest code/test_numpy_backprop.py -q
"""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "numpy_backprop", Path(__file__).resolve().parent / "09_transformer_numpy_backprop.py")
nb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nb)

TOL = 1e-6


@pytest.fixture(scope="module")
def errs():
    """Run every component gradient check once (float64, central differences)."""
    return nb.gradient_check_all(verbose=False, seed=0)


# --- 1. one numerical gradient check per component ----------------------------
@pytest.mark.parametrize("label", [
    "embedding dW",
    "learned PE dW", "learned PE dx", "sinusoidal PE dx",
    "linear dW", "linear db", "linear dx",
    "relu dx",
    "layernorm dgamma", "layernorm dbeta", "layernorm dx",
    "softmax ds",
    "attention dQ (causal)", "attention dK (causal)", "attention dV (causal)",
    "MHA dx", "MHA dWq", "MHA dWo",
    "FFN dx", "FFN dW1",
    "block dx", "block dgamma (ln1)",
    "cross-entropy dlogits",
    "whole model (untied), all params",
    "whole model (tied), all params",
])
def test_component_gradient(errs, label):
    assert label in errs
    assert errs[label] < TOL, f"{label}: max rel err {errs[label]:.2e}"


def test_causal_mask_blocks_gradient_flow():
    """With a causal mask, token j's key/value gets no gradient from queries i < j,
    and query 0 (which can only see itself) gets a zero gradient through the
    scores (its softmax row is the constant 1)."""
    rng = np.random.default_rng(0)
    T, Dk = 4, 3
    Q, K, V = (rng.normal(size=(1, 1, T, Dk)) for _ in range(3))
    att = nb.Attention()
    att.forward(Q, K, V, nb.causal_mask(T))
    dO = np.zeros((1, 1, T, Dk)); dO[0, 0, 1] = 1.0          # upstream grad only at query 1
    dQ, dK, dV = att.backward(dO)
    assert np.allclose(dV[0, 0, 2:], 0) and np.allclose(dK[0, 0, 2:], 0)   # keys 2,3 invisible to query 1
    assert np.allclose(dQ[0, 0, [0, 2, 3]], 0)
    dO = np.zeros((1, 1, T, Dk)); dO[0, 0, 0] = 1.0
    dQ, dK, dV = att.backward(dO)
    assert np.allclose(dQ[0, 0, 0], 0) and np.allclose(dK, 0)    # A[0] = [1,0,0,0] is constant
    assert np.allclose(dV[0, 0, 0], 1.0)


def test_attention_matches_chapter_8_formulas():
    """dV = A^T dO, dA = dO V^T, dS = A*(dA - rowsum(dA*A)), dQ = dS K/sqrt(dk), dK = dS^T Q/sqrt(dk)."""
    rng = np.random.default_rng(1)
    n, d = 5, 8
    Q, K, V, dO = (rng.normal(size=(1, 1, n, d)) for _ in range(4))
    att = nb.Attention()
    att.forward(Q, K, V)
    dQ, dK, dV = att.backward(dO)
    A = att.A
    dA = dO @ V.swapaxes(-1, -2)
    dS = A * (dA - (dA * A).sum(-1, keepdims=True))
    assert np.allclose(dV, A.swapaxes(-1, -2) @ dO)
    assert np.allclose(dQ, dS @ K / math.sqrt(d))
    assert np.allclose(dK, dS.swapaxes(-1, -2) @ Q / math.sqrt(d))


def test_worked_example_numbers():
    """The 3-token example printed in the chapter (Q, K, V from Chapter 6.3, dO = ones)."""
    out = nb.worked_example(causal=False, verbose=False)
    assert np.allclose(out["A"].round(3), [[0.045, 0.768, 0.187], [0.401, 0.198, 0.401], [0.198, 0.401, 0.401]])
    assert np.allclose(out["dA"], [[1, 2, 2]] * 3)                 # dO V^T = row sums of V
    assert np.allclose(out["dV"][:, 0], out["A"].sum(0))           # column sums of A
    assert np.allclose(out["dS"].sum(-1), 0)                       # softmax rows: gradient sums to zero
    assert np.allclose(out["dQ"].round(4), [[0.0553, -0.0246], [0.2260, -0.0561], [0.1683, -0.0561]])
    assert np.allclose(out["dK"].round(4), [[-0.1735, -0.2821], [0.1054, 0.1122], [0.0681, 0.1699]])


def test_cross_entropy_ignore_index():
    rng = np.random.default_rng(2)
    logits = rng.normal(size=(2, 3, 5))
    t = np.array([[1, 4, -1], [-1, -1, 2]])
    ce = nb.SoftmaxCrossEntropy(ignore_index=-1)
    loss = ce.forward(logits, t)
    p = nb.Softmax().forward(logits)
    expected = -(np.log(p[0, 0, 1]) + np.log(p[0, 1, 4]) + np.log(p[1, 2, 2])) / 3
    assert np.isclose(loss, expected)
    dl = ce.backward()
    assert np.allclose(dl[0, 2], 0) and np.allclose(dl[1, :2], 0)     # ignored rows get zero gradient
    assert np.allclose(dl[0, 0], (p[0, 0] - np.eye(5)[1]) / 3)        # (p - y) / n_counted


@pytest.mark.parametrize("row,target", [
    ([0.0, -1000.0], 1), ([1000.0, 0.0], 1),
    ([-1000.0, -2000.0], 1), ([1e6, 1e6 - 1000.0], 1),
    ([1e16, 1e16], 0),
])
def test_cross_entropy_extreme_finite_matches_torch(row, target):
    torch = pytest.importorskip("torch")
    logits = np.array([[row]], dtype=np.float64)
    original = logits.copy()
    targets = np.array([[target]])
    ce = nb.SoftmaxCrossEntropy()
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        loss = ce.forward(logits, targets)
        gradient = ce.backward()
    ref = torch.tensor(logits, requires_grad=True)
    ref_loss = torch.nn.functional.cross_entropy(ref.reshape(-1, 2), torch.tensor([target]))
    ref_loss.backward()
    assert np.isfinite(loss)
    assert abs(loss - ref_loss.item()) < 1e-12
    assert np.allclose(gradient, ref.grad.numpy(), rtol=0, atol=1e-12)
    assert np.array_equal(logits, original)


@pytest.mark.parametrize("ignore", [-100, 0, 11])
def test_cross_entropy_extreme_ignored_targets(ignore):
    torch = pytest.importorskip("torch")
    logits = np.array([[[0.0, -1000.0], [-1000.0, 0.0], [0.0, -1000.0]]])
    targets = np.array([[1, ignore, 1]])
    ce = nb.SoftmaxCrossEntropy(ignore_index=ignore)
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        loss = ce.forward(logits, targets)
        gradient = ce.backward()
    ref = torch.tensor(logits, requires_grad=True)
    ref_loss = torch.nn.functional.cross_entropy(
        ref.reshape(-1, 2), torch.tensor(targets).reshape(-1), ignore_index=ignore)
    ref_loss.backward()
    assert loss == ref_loss.item() == 1000.0
    assert ce.n_counted == 2
    assert np.array_equal(gradient[0, 1], np.zeros(2))
    assert np.allclose(gradient, ref.grad.numpy(), rtol=0, atol=1e-12)


@pytest.mark.parametrize("ignore", [-100, 0, 11])
def test_cross_entropy_all_ignored_keeps_zero_guard(ignore):
    logits = np.array([[[0.0, -1000.0], [-1000.0, 0.0]]])
    ce = nb.SoftmaxCrossEntropy(ignore_index=ignore)
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        loss = ce.forward(logits, np.full((1, 2), ignore))
        gradient = ce.backward()
    assert loss == 0.0 and ce.n_counted == 1
    assert np.array_equal(gradient, np.zeros_like(logits))


@pytest.mark.parametrize("ignore", [-100, 0, 11])
def test_cross_entropy_ordinary_matches_previous_formula(ignore):
    rng = np.random.default_rng(2)
    logits = rng.normal(size=(2, 3, 5))
    targets = np.array([[1, 4, ignore], [ignore, ignore, 2]])
    p = nb.Softmax().forward(logits.reshape(-1, 5))
    t = targets.reshape(-1)
    counted = t != ignore
    safe_t = np.where(counted, t, 0)
    previous_loss = -np.log(p[np.arange(len(t)), safe_t])[counted].mean()
    previous_grad = p.copy()
    previous_grad[np.arange(len(t)), safe_t] -= 1.0
    previous_grad *= counted[:, None] / counted.sum()
    ce = nb.SoftmaxCrossEntropy(ignore_index=ignore)
    assert abs(ce.forward(logits, targets) - previous_loss) < 1e-12
    assert np.array_equal(ce.p, p)
    assert np.allclose(ce.backward(), previous_grad.reshape(logits.shape), rtol=0, atol=1e-12)
    assert np.allclose(ce.backward(2.5), 2.5 * previous_grad.reshape(logits.shape), rtol=0, atol=1e-12)


def test_key_bias_gradient_is_zero():
    """A bias on the keys adds the same constant to every score in a row; softmax
    is shift-invariant (Chapter 2.9), so the loss never depends on it."""
    rng = np.random.default_rng(3)
    model = nb.DecoderOnlyTransformer(nb.VOCAB, 16, 2, 1, 32, nb.T_MAX, rng)
    x, y, _ = nb.make_dataset(rng, 4)
    ce = nb.SoftmaxCrossEntropy(nb.PAD)
    ce.forward(model.forward(x), y)
    model.zero_grad(); model.backward(ce.backward())
    assert np.abs(model.blocks[0].attn.wk.grads["b"]).max() < 1e-12
    assert np.abs(model.blocks[0].attn.wq.grads["b"]).max() > 1e-6     # the query bias does matter


# --- 2. the proof: every parameter gradient equals PyTorch autograd's --------
@pytest.mark.parametrize("tie,pe", [(False, "learned"), (True, "sinusoidal")])
def test_full_model_matches_pytorch_autograd(tie, pe):
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    model = nb.DecoderOnlyTransformer(nb.VOCAB, 32, 4, 2, 64, nb.T_MAX, rng, pe=pe, tie=tie)
    x, y, _ = nb.make_dataset(rng, 8)
    ce = nb.SoftmaxCrossEntropy(nb.PAD)
    ours_loss = ce.forward(model.forward(x), y)
    model.zero_grad(); model.backward(ce.backward())
    ref_loss, ref = nb.torch_reference(model, x, y, nb.PAD)
    assert abs(ours_loss - ref_loss) < 1e-12
    for name, p, g in model.named_parameters():
        assert g.shape == p.shape
        assert np.abs(g - ref[name]).max() < 1e-6, name
        assert np.abs(g - ref[name]).max() < 1e-12, name   # in float64 it is far better than 1e-6


# --- 3. training with our own backprop reduces the loss -------------------------
def test_training_reduces_loss():
    _, history, acc = nb.train_reversal(steps=150, verbose=False, n_test=50)
    assert history[0] > 2.0
    assert np.mean(history[-10:]) < 0.3 * history[0]
    assert acc > 0.2


def test_adam_matches_torch_adam_one_step():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    lin = nb.Linear(3, 2, rng)
    g = rng.normal(size=(3, 2))
    lin.grads["W"][...] = g
    w0 = lin.params["W"].copy()
    nb.Adam(lin, lr=1e-3, betas=(0.9, 0.98), eps=1e-9).step()
    w = torch.tensor(w0, requires_grad=True)
    w.grad = torch.tensor(g)
    torch.optim.Adam([w], lr=1e-3, betas=(0.9, 0.98), eps=1e-9).step()
    # rtol=0: the chapter claims agreement to 1e-12 absolute; np.allclose's default
    # rtol=1e-5 alone would accept differences of ~5e-6 on weights of size ~0.5.
    assert np.allclose(lin.params["W"], w.detach().numpy(), rtol=0, atol=1e-12)
    assert not np.allclose(lin.params["W"], w0, rtol=0, atol=1e-12)   # the step moved W
