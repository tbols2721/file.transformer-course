"""
test_lora.py -- Tests for the linear-algebra facts of Chapter 17 and for the
LoRALinear wrapper of code/11_linear_algebra_lora.py.

No model downloads: everything here runs on small random matrices.

Run:
    python -m pytest code/test_lora.py -q
"""

import ast
import importlib.util
import math
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
torch.manual_seed(0)


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rope = load_module("modern_blocks", "07_modern_blocks.py").rope


# --- the LoRALinear class of 11_linear_algebra_lora.py -------------------------
# Importing that file would run the whole demo (GPT-2, DistilBERT). Instead, compile
# only its `class LoRALinear` node from the AST, so these tests exercise the real
# class and fail if it changes, rather than a copy that could drift.
def load_class(filename, name, namespace):
    path = HERE / filename
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name]
    assert len(nodes) == 1, f"{name} not found in {filename}"
    ns = dict(namespace)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    return ns[name]


LoRALinear = load_class("11_linear_algebra_lora.py", "LoRALinear", dict(torch=torch, nn=nn, math=math))


def test_lora_class_is_loaded_from_the_chapter_script():
    assert LoRALinear.__init__.__code__.co_filename.endswith("11_linear_algebra_lora.py")


def numerical_rank(M, rel_tol=1e-6):
    """Singular values above rel_tol * sigma_1 (float32 round-off is ~1e-7)."""
    s = torch.linalg.svdvals(M.double())
    return int((s > rel_tol * s[0]).sum())


# --- 17.3  rank(W_Q W_K^T) <= d_k ------------------------------------------
def test_qk_product_rank_at_most_dk():
    d, dk = 512, 64
    WQ, WK = torch.randn(d, dk, dtype=torch.float64), torch.randn(d, dk, dtype=torch.float64)
    M = WQ @ WK.T                                       # (512, 512)
    s = torch.linalg.svdvals(M)
    assert M.shape == (d, d)
    assert numerical_rank(M) == dk                      # generic random matrices: exactly d_k
    assert torch.all(s[dk:] < 1e-8 * s[0])              # singular values 65..512 are zero
    # rank of a product <= min of the ranks, for a smaller rank too:
    WQ[:, :10] = 0                                      # W_Q now has rank 54
    assert numerical_rank(WQ @ WK.T) == dk - 10


# --- 17.4  RoPE: scores depend only on n - m --------------------------------
def test_rope_dot_product_depends_only_on_offset():
    T, d = 32, 16
    q, k = torch.randn(d), torch.randn(d)
    Qm = rope(q.expand(T, d).clone())                   # (T, d): the same q at every position m
    Kn = rope(k.expand(T, d).clone())                   # (T, d): the same k at every position n
    S = Qm @ Kn.T                                       # S[m, n] = (R_m q) . (R_n k)
    for off in (0, 1, 5, 13):
        diag = torch.tensor([S[m, m + off] for m in range(T - off)])
        assert torch.allclose(diag, diag[0].expand_as(diag), atol=1e-5)
    # lengths are preserved (rotations are orthogonal)
    assert torch.allclose(Qm.norm(dim=-1), q.norm().expand(T), atol=1e-5)
    # positions 0 are untouched: R_0 = I
    assert torch.allclose(Qm[0], q, atol=1e-6)


# --- 17.6  Eckart-Young: error decreases monotonically with rank -------------
def test_eckart_young_error_monotone_and_formula():
    W = torch.randn(40, 70, dtype=torch.float64)
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    fro = torch.linalg.norm(W)
    prev = float("inf")
    for r in range(1, 41):
        Wr = U[:, :r] @ torch.diag(S[:r]) @ Vh[:r]
        err = torch.linalg.norm(W - Wr)
        assert err <= prev + 1e-12                       # monotone non-increasing
        assert torch.allclose(err, S[r:].pow(2).sum().sqrt(), atol=1e-9)   # = sqrt(sum tail sigma^2)
        prev = err
    assert prev < 1e-10 * fro                           # full rank reconstructs exactly
    # the SVD truncation beats a random rank-r matrix of the same shape
    r = 5
    Wr = U[:, :r] @ torch.diag(S[:r]) @ Vh[:r]
    Wrand = torch.randn(40, r, dtype=torch.float64) @ torch.randn(r, 70, dtype=torch.float64)
    assert torch.linalg.norm(W - Wr) < torch.linalg.norm(W - Wrand)


# --- 17.10  LoRA ---------------------------------------------------------------
def test_lora_equals_base_at_init():
    base = nn.Linear(24, 16)
    lora = LoRALinear(base, r=4, alpha=8)
    x = torch.randn(3, 5, 24)
    assert torch.equal(lora(x), base(x))                # B = 0 -> exactly the base output
    assert not base.weight.requires_grad and not base.bias.requires_grad
    assert lora.A.requires_grad and lora.B.requires_grad


def test_merged_weights_equal_lora_forward():
    base = nn.Linear(24, 16)
    lora = LoRALinear(base, r=4, alpha=8)
    with torch.no_grad():
        lora.B.normal_()                                # pretend we trained: B is no longer 0
    x = torch.randn(7, 24)
    out_lora = lora(x)
    merged = lora.merged()
    assert isinstance(merged, nn.Linear)
    assert torch.allclose(merged(x), out_lora, atol=1e-6)
    assert torch.allclose(merged.weight, base.weight + (8 / 4) * lora.B @ lora.A, atol=1e-7)
    assert numerical_rank(lora.delta_w()) == 4          # the update has rank r


def test_lora_gradients_flow_only_to_adapters():
    base = nn.Linear(24, 16)
    lora = LoRALinear(base, r=4, alpha=8)
    lora(torch.randn(7, 24)).pow(2).sum().backward()
    assert base.weight.grad is None
    assert lora.B.grad is not None and lora.B.grad.abs().sum() > 0
    # with B = 0, dL/dA = B^T (...) = 0: A only starts moving once B is non-zero
    assert torch.all(lora.A.grad == 0)


def test_trainable_parameter_count_formula():
    for d_in, d_out, r in [(768, 768, 8), (768, 3072, 16), (12288, 12288, 4)]:
        lora = LoRALinear(nn.Linear(d_in, d_out), r=r, alpha=2 * r)
        n_trainable = sum(p.numel() for p in lora.parameters() if p.requires_grad)
        assert n_trainable == r * (d_in + d_out)
        assert n_trainable < d_in * d_out
    assert 8 * (768 + 768) == 12_288
    assert 12 * 8 * (768 + 768) == 147_456              # DistilBERT: 6 layers x (q_lin, v_lin), r = 8
