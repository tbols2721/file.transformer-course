"""
test_00_foundations.py -- fast CPU checks for code/00_foundations.py (Chapter 0).
No downloads: the MNIST checks use the --smoke stand-in data.

Run:
    OMP_NUM_THREADS=4 python -m pytest code/test_00_foundations.py -q
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("foundations", HERE / "00_foundations.py")
f = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f)


def test_line_loss_goes_down_and_reaches_least_squares():
    x, y = f.make_line_data()
    w, b, hist = f.fit_line_by_wiggling(x, y, steps=300, verbose=False)
    assert all(b_ < a_ for a_, b_ in zip(hist[:31], hist[1:31]))        # falls every step early on
    A = np.stack([x, np.ones_like(x)], axis=1)
    w_best, b_best = np.linalg.lstsq(A, y, rcond=None)[0]
    assert abs(w - w_best) < 1e-3 and abs(b - b_best) < 1e-3


def test_wiggle_slopes_match_autograd():
    x, y = f.make_line_data()
    sw, sb = f.nudge_directions(0.3, -0.2, x, y, eps=1e-7)
    w = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(-0.2, dtype=torch.float64, requires_grad=True)
    ((w * torch.tensor(x) + b - torch.tensor(y)) ** 2).mean().backward()
    assert abs(sw - w.grad.item()) < 1e-5 and abs(sb - b.grad.item()) < 1e-5


def test_torch_and_numpy_line_fits_agree():
    x, y = f.make_line_data()
    w1, b1, _ = f.fit_line_by_wiggling(x, y, steps=30, verbose=False)
    w2, b2, _ = f.fit_line_torch(x, y, steps=30)
    assert abs(w1 - w2) < 1e-3 and abs(b1 - b2) < 1e-3


def test_bigram_rows_are_distributions_and_beat_uniform():
    text = f.load_corpus(5000)
    chars, idx, probs = f.train_bigram(text[:4000])
    assert np.allclose(probs.sum(axis=1), 1.0)
    held = "".join(c for c in text[4000:] if c in idx)
    assert f.bits_per_char(held, idx, probs) < np.log2(len(chars))
    s = f.sample_bigram(chars, idx, probs, start="t", n=20, seed=0)
    assert len(s) == 21 and set(s) <= set(chars)


def test_two_linear_layers_equal_one():
    rng = np.random.default_rng(0)
    A, B, x = rng.normal(size=(3, 4)), rng.normal(size=(2, 3)), rng.normal(size=4)
    assert np.allclose(B @ (A @ x), (B @ A) @ x)


def test_mlp_backward_matches_finite_differences():
    X, y = f.make_moons(n=40)
    worst = f.finite_difference_check(f.init_mlp(8, seed=1), X, y)
    assert worst < 1e-7


def test_mlp_beats_linear_on_moons():
    X, y = f.make_moons(n=300)
    Xte, yte = f.make_moons(n=300, seed=1)
    W, b = f.train_linear_numpy(X, y, steps=1000)
    p, _ = f.train_mlp_numpy(X, y, steps=1000)
    lin = float(((Xte @ W + b).argmax(1) == yte).mean())
    mlp = f.mlp_accuracy(p, Xte, yte)
    assert mlp > 0.95 and mlp > lin + 0.03


def test_polynomial_train_error_falls_with_degree_and_interpolates():
    x, y = f.make_curve_data(10, seed=0)
    errs = [f.poly_mse(f.poly_fit(x, y, d), x, y) for d in [1, 3, 5, 9]]
    assert errs == sorted(errs, reverse=True)
    assert errs[-1] < 1e-10                       # 10 knobs, 10 points: exact fit


def test_matmul_timer_returns_positive_numbers():
    secs, gflops = f.time_matmul(64, repeats=1)
    assert secs > 0 and gflops > 0
    _, _, C = f.python_loop_matmul(8)
    rng = np.random.default_rng(0)
    A = rng.standard_normal((8, 8)); B = rng.standard_normal((8, 8))
    assert np.allclose(np.array(C), A @ B)


def test_mnist_mlp_shapes_and_training_on_standin_data():
    Xtr, ytr, Xte, yte = f.load_mnist(smoke=True)
    torch.manual_seed(0)
    model = f.make_mnist_mlp()
    assert model(Xtr[:5]).shape == (5, 10)
    assert sum(p.numel() for p in model.parameters()) == 784 * 256 + 256 + 256 * 10 + 10
    losses = f.train_mnist(model, Xtr, ytr, steps=30)
    assert len(losses) == 30 and np.isfinite(losses).all()


def test_cli_smoke_runs_every_section():
    out = subprocess.run([sys.executable, str(HERE / "00_foundations.py"), "--section", "all", "--smoke"],
                         capture_output=True, text=True, timeout=120,
                         env={"OMP_NUM_THREADS": "2", "PATH": "/usr/bin:/bin"})
    assert out.returncode == 0, out.stderr[-2000:]
    for name in f.SECTIONS:
        assert f"[{name} took" in out.stdout
