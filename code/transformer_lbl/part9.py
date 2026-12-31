"""part9.py -- companion to tutorial/00_transformer_line_by_line_9_backward_pass_part_2.md

Every transcript the lesson quotes is printed by one named item of this file:

    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py --list
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part9.py softmax3

The code under study is code/09_transformer_numpy_backprop.py. It is IMPORTED here (its
file name starts with a digit, so `importlib` loads it); nothing is copied from it. The
PyTorch mirror `torch_mirror()` is a separately written computation of the same tiny
model, used only as the autograd reference.

Importing this module writes nothing. Two commands write, and only where you tell them:
    part9.py figure --out tutorial/figures/tlbl9_eps_curve.png
    part9.py eps-sweep --seeds 5 6 7 --out work/day0/transformer_lbl/part9/eps_sweep.json
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common  # noqa: E402  (the section's shared fixture)

ROOT = common.ROOT
SOURCE = "code/09_transformer_numpy_backprop.py"
LESSON = ROOT / "tutorial" / "00_transformer_line_by_line_9_backward_pass_part_2.md"
OWNED = [(172, 301), (321, 346), (381, 428), (452, 614)]


def load_bp():
    """Import code/09_transformer_numpy_backprop.py as a module named `bp`."""
    if "tlbl_bp" in sys.modules:
        return sys.modules["tlbl_bp"]
    spec = importlib.util.spec_from_file_location("tlbl_bp", ROOT / SOURCE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["tlbl_bp"] = mod
    spec.loader.exec_module(mod)
    return mod


bp = load_bp()


# ----------------------------------------------------------------------------- helpers
def fmt(a, p=4):
    """An array as text with p decimals, no scientific notation."""
    return np.array2string(np.asarray(a, dtype=float), precision=p, suppress_small=True,
                           floatmode="fixed", max_line_width=120)


def show(name, a, p=4):
    a = np.asarray(a)
    text = fmt(a, p)
    if "\n" in text:
        pad = " " * (len(name) + 3)
        text = text.replace("\n", "\n" + pad)
    print(f"{name} = {text}")


def dot_str(a, b, p=4):
    """Show rounded factors and the rounded full-precision dot product."""
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    terms = " + ".join(f"({x:.{p}f})({y:.{p}f})" for x, y in zip(a, b))
    return f"{terms} ≈ {float(a @ b):.{p}f}"


def maxdiff(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max())


# ----------------------------------------------------------------------------- the tiny model
def tiny_dims():
    """Sizes taken from the section's shared configuration (common.tiny_config())."""
    c = common.tiny_config()
    return dict(vocab=c.tgt_vocab, d=c.d_model, H=c.n_heads, n_layers=c.n_layers,
                d_ff=c.d_ff, max_len=c.max_len)


def tiny(tie=False, seed=0, n_layers=None):
    """The NumPy decoder-only model at the shared tiny sizes, the shared batch and a loss.

    ids     = tgt_in  of common.tiny_batch() = [[1, 6, 7]]   (B = 1, T = 3)
    targets = tgt_out of common.tiny_batch() = [[6, 7, 2]]
    """
    dims = tiny_dims()
    if n_layers is not None:
        dims["n_layers"] = n_layers
    rng = np.random.default_rng(seed)
    model = bp.DecoderOnlyTransformer(dims["vocab"], dims["d"], dims["H"], dims["n_layers"],
                                      dims["d_ff"], dims["max_len"], rng, pe="learned", tie=tie)
    _, tgt_in, tgt_out = common.tiny_batch()
    ids, targets = tgt_in.numpy().copy(), tgt_out.numpy().copy()
    return model, ids, targets, bp.SoftmaxCrossEntropy(ignore_index=-1)


def loss_and_grads(model, ids, targets, ce):
    loss = ce.forward(model.forward(ids), targets)
    model.zero_grad()
    model.backward(ce.backward())
    return loss, {n: g.copy() for n, _, g in model.named_parameters()}


def softmax_vjp(p, dp):
    """The formula of Softmax.backward, as a pure function (used to expose dS)."""
    return p * (dp - (dp * p).sum(axis=-1, keepdims=True))


def trace(tie=False, seed=0):
    """Run the tiny model forward, then its backward ONE MODULE CALL AT A TIME.

    The calls are the calls DecoderOnlyTransformer.backward makes, in the same order, so the
    parameter gradients end up identical (test_part9 asserts it). Every intermediate array
    of both passes is returned in a dict.
    """
    model, ids, targets, ce = tiny(tie=tie, seed=seed)
    t = {"model": model, "ids": ids, "targets": targets, "ce": ce}
    blk = model.blocks[0]
    mha, att = blk.attn, blk.attn.attn
    H = mha.H
    # ---- forward (the model's own code; the arrays below are read from its caches)
    logits = model.forward(ids)
    t["loss"] = ce.forward(logits, targets)
    t["logits"] = logits
    t["emb"] = model.embed.params["W"][ids]
    t["x0"] = t["emb"] + model.pe.params["W"][: ids.shape[1]][None]
    t["ln1_out"] = mha.wq.x
    t["Q"], t["K"], t["V"], t["A"] = att.Q, att.K, att.V, att.A
    dk = att.Q.shape[-1]
    t["S_raw"] = att.Q @ att.K.swapaxes(-1, -2) / math.sqrt(dk)
    t["mask"] = bp.causal_mask(ids.shape[1])
    t["S"] = np.where(t["mask"], t["S_raw"], -np.inf)
    t["O"] = att.A @ att.V
    t["merged"] = mha.wo.x
    t["attn_out"] = mha.wo.x @ mha.wo.params["W"] + mha.wo.params["b"]
    t["h"] = t["x0"] + t["attn_out"]
    t["ln2_out"] = blk.ffn.w1.x
    t["ffn_out"] = blk.ffn.w2.x @ blk.ffn.w2.params["W"] + blk.ffn.w2.params["b"]
    t["y"] = t["h"] + t["ffn_out"]
    t["hf"] = model.ln_f.params["gamma"] * model.ln_f.xhat + model.ln_f.params["beta"]
    # ---- backward, step by step
    model.zero_grad()
    t["dlogits"] = ce.backward()
    if tie:
        E = model.embed.params["W"]
        t["dhf"] = t["dlogits"] @ E
        model.embed.grads["W"] += t["dlogits"].reshape(-1, model.vocab).T @ model.h.reshape(-1, model.d)
        t["dE_from_output"] = model.embed.grads["W"].copy()
    else:
        t["dhf"] = model.head.backward(t["dlogits"])
    t["dy"] = model.ln_f.backward(t["dhf"])
    # Block.backward, line 342
    t["d_ln2_out"] = blk.ffn.backward(t["dy"])
    t["branch2"] = blk.ln2.backward(t["d_ln2_out"])
    t["dh"] = t["dy"] + t["branch2"]
    # MultiHeadSelfAttention.backward, lines 293-299
    t["d_attn_out"] = t["dh"]
    t["d_merged"] = mha.wo.backward(t["dh"])
    t["dO"] = bp.split_heads(t["d_merged"], H)
    t["dQ"], t["dK"], t["dV"] = att.backward(t["dO"])
    t["dA"] = t["dO"] @ att.V.swapaxes(-1, -2)
    t["dS"] = softmax_vjp(att.A, t["dA"])
    t["dx_q"] = mha.wq.backward(bp.merge_heads(t["dQ"]))
    t["dx_k"] = mha.wk.backward(bp.merge_heads(t["dK"]))
    t["dx_v"] = mha.wv.backward(bp.merge_heads(t["dV"]))
    t["d_ln1_out"] = t["dx_q"] + t["dx_k"] + t["dx_v"]
    # Block.backward, line 344
    t["branch1"] = blk.ln1.backward(t["d_ln1_out"])
    t["dx0"] = t["dh"] + t["branch1"]
    model.pe.backward(t["dx0"])
    model.embed.backward(t["dx0"])
    t["grads"] = {n: g.copy() for n, _, g in model.named_parameters()}
    return t


def torch_mirror(model, ids, targets):
    """The same tiny computation in PyTorch (float64), written separately from the NumPy
    file. Returns (loss, {parameter name: grad}, {intermediate name: grad})."""
    import torch
    import torch.nn.functional as F

    P = {n: torch.tensor(p, dtype=torch.float64, requires_grad=True)
         for n, p, _ in model.named_parameters()}
    keep = {}

    def k(name, x):
        x.retain_grad()
        keep[name] = x
        return x

    B, T = ids.shape
    D, H = model.d, model.blocks[0].attn.H
    idt = torch.tensor(ids)
    x = k("x0", P["embed.W"][idt] + P["pe.W"][:T])
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for i, blk in enumerate(model.blocks):
        pre = f"blocks.{i}."
        sfx = "" if i == 0 else f"@{i}"
        a = k("ln1_out" + sfx, F.layer_norm(x, (D,), P[pre + "ln1.gamma"], P[pre + "ln1.beta"], blk.ln1.eps))
        q = k("Q" + sfx, (a @ P[pre + "attn.wq.W"] + P[pre + "attn.wq.b"]).view(B, T, H, D // H).transpose(1, 2))
        kk = k("K" + sfx, (a @ P[pre + "attn.wk.W"] + P[pre + "attn.wk.b"]).view(B, T, H, D // H).transpose(1, 2))
        v = k("V" + sfx, (a @ P[pre + "attn.wv.W"] + P[pre + "attn.wv.b"]).view(B, T, H, D // H).transpose(1, 2))
        s = k("S" + sfx, (q @ kk.transpose(-1, -2) / math.sqrt(D // H)).masked_fill(~causal, float("-inf")))
        A = k("A" + sfx, torch.softmax(s, dim=-1))
        o = k("O" + sfx, A @ v)
        merged = k("merged" + sfx, o.transpose(1, 2).reshape(B, T, D))
        h = k("h" + sfx, x + merged @ P[pre + "attn.wo.W"] + P[pre + "attn.wo.b"])
        b2 = k("ln2_out" + sfx, F.layer_norm(h, (D,), P[pre + "ln2.gamma"], P[pre + "ln2.beta"], blk.ln2.eps))
        f = torch.relu(b2 @ P[pre + "ffn.w1.W"] + P[pre + "ffn.w1.b"]) @ P[pre + "ffn.w2.W"] + P[pre + "ffn.w2.b"]
        x = k("y" + sfx, h + f)
    hf = k("hf", F.layer_norm(x, (D,), P["ln_f.gamma"], P["ln_f.beta"], model.ln_f.eps))
    logits = k("logits", hf @ (P["embed.W"].T if model.tie else P["head.W"]))
    loss = F.cross_entropy(logits.reshape(-1, model.vocab), torch.tensor(targets).reshape(-1), ignore_index=-1)
    loss.backward()
    return (loss.item(), {n: P[n].grad.numpy().copy() for n in P},
            {n: x.grad.numpy().copy() for n, x in keep.items()})


def numeric_param_grads(model, ids, targets, ce, eps=1e-5, one_sided=False):
    """Finite-difference gradient of the loss for every parameter of `model`."""
    f = lambda: ce.forward(model.forward(ids), targets)  # noqa: E731
    out = {}
    for n, p, _ in model.named_parameters():
        if not one_sided:
            out[n] = bp.numerical_gradient(f, p, eps)
        else:
            g = np.zeros_like(p)
            base = f()
            it = np.nditer(p, flags=["multi_index"])
            for _ in it:
                idx = it.multi_index
                old = p[idx]
                p[idx] = old + eps
                g[idx] = (f() - base) / eps
                p[idx] = old
            out[n] = g
    return out


# ----------------------------------------------------------------------------- items
ITEMS = {}


def item(name):
    def deco(fn):
        ITEMS[name] = fn
        return fn
    return deco


def run(name) -> str:
    """The exact text item `name` prints."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), np.printoptions(precision=4, suppress=True):
        ITEMS[name]()
    return buf.getvalue().rstrip("\n")


@item("setup")
def item_setup():
    model, ids, targets, ce = tiny()
    d = tiny_dims()
    print(f"vocab V={d['vocab']}  d_model D={d['d']}  heads H={d['H']}  Dk=D/H={d['d'] // d['H']}  "
          f"layers={d['n_layers']}  d_ff={d['d_ff']}  max_len={d['max_len']}")
    print(f"ids     = {ids.tolist()}   shape {ids.shape}  (B=1, T=3)")
    print(f"targets = {targets.tolist()}   shape {targets.shape}")
    loss, grads = loss_and_grads(model, ids, targets, ce)
    print(f"loss = {loss:.6f}   (ln V = ln 8 ≈ {math.log(8):.6f})")
    print(f"{'parameter':<22s} {'shape':<8s} {'entries':>7s}  max |gradient|")
    for n, p, g in model.named_parameters():
        print(f"{n:<22s} {str(p.shape):<8s} {p.size:>7d}  {np.abs(g).max():.4e}")
    print(f"total parameters: {model.n_params()}")


@item("contract")
def item_contract():
    rng = np.random.default_rng(0)
    lin = bp.Linear(2, 2, rng)
    x = np.array([[1.0, 2.0]])
    y = lin.forward(x)
    dy = np.array([[1.0, 0.0]])
    lin.zero_grad()
    dx = lin.backward(dy)
    show("W", lin.params["W"])
    show("x", x)
    show("y = x @ W + b", y)
    show("dy (given)", dy)
    show("dx = dy @ W.T", dx)
    show("grads['W'] = x.T @ dy", lin.grads["W"])
    lin.backward(dy)
    show("grads['W'] after a SECOND backward (it adds)", lin.grads["W"])


@item("sum_rule")
def item_sum_rule():
    f = lambda x: x * x  # noqa: E731
    x = 3.0
    y = x + f(x)
    print(f"x = {x}, f(x) = x^2 = {f(x)}, y = x + f(x) = {y}")
    print("path 1 (the copy):   dy/dx = 1")
    print(f"path 2 (through f):  dy/dx = f'(x) = 2x = {2 * x}")
    print(f"sum of the paths:    1 + {2 * x} = {1 + 2 * x}")
    e = 1e-5
    fd = ((x + e) + f(x + e) - ((x - e) + f(x - e))) / (2 * e)
    print(f"finite difference:   {fd:.9f}")
    import torch
    xt = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    (xt + xt * xt).backward()
    print(f"PyTorch autograd:    {xt.grad.item():.9f}")
    print("if the two paths were NOT added (path 2 only): 6.0, wrong by exactly the copy's 1")
    xt = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    (xt + (-xt)).backward()
    print(f"cancellation with f(x) = -x: copy + branch = {1 + (-1)}, autograd = {xt.grad.item():.1f}")


class NoResidualBlock(bp.Block):
    """The ablation of §9.3: the same four sub-modules with both `x +` / `dy +` removed."""

    def forward(self, x, mask):
        h = self.attn.forward(self.ln1.forward(x), mask)
        return self.ffn.forward(self.ln2.forward(h))

    def backward(self, dy):
        dh = self.ln2.backward(self.ffn.backward(dy))
        return self.ln1.backward(self.attn.backward(dh))


def depth_ratios(cls, depth, seeds=range(5), d=16, H=2, d_ff=32, B=2, T=6):
    """||dL/d(input)|| / ||dL/d(output)|| through `depth` stacked blocks, one value per seed."""
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        blocks = [cls(d, H, d_ff, rng) for _ in range(depth)]
        x = rng.normal(size=(B, T, d))
        mask = bp.causal_mask(T)
        h = x
        for b in blocks:
            h = b.forward(h, mask)
        R = rng.normal(size=h.shape)
        g = R
        for b in reversed(blocks):
            g = b.backward(g)
        out.append(float(np.linalg.norm(g) / np.linalg.norm(R)))
    return out


@item("depth")
def item_depth():
    print("ratio = ||gradient at the input of block 1|| / ||gradient at the output of the last block||")
    print("D=16, H=2, d_ff=32, B=2, T=6; five seeds per cell: smallest / median / largest")
    print(f"{'depth':>5s}  {'with residual (Block)':<34s} {'residual removed':<34s}")
    for depth in (1, 2, 4, 8, 16, 32):
        cells = []
        for cls in (bp.Block, NoResidualBlock):
            r = sorted(depth_ratios(cls, depth))
            cells.append(f"{r[0]:.2e} / {r[2]:.2e} / {r[4]:.2e}")
        print(f"{depth:>5d}  {cells[0]:<34s} {cells[1]:<34s}")


# ------------------------------------------------------------------ LayerNorm
LN_X = np.array([[1.0, 3.0, 3.0, 9.0]])
LN_GAMMA = np.array([2.0, 1.0, 1.0, 0.5])
LN_BETA = np.array([0.0, 0.0, 1.0, 0.0])
LN_DY = np.array([[3.0, 0.0, 0.0, 6.0]])


def ln_example(eps=0.0):
    ln = bp.LayerNorm(4, eps=eps)
    ln.params["gamma"][:] = LN_GAMMA
    ln.params["beta"][:] = LN_BETA
    return ln


def ln_backward_staged(x, gamma, dy, eps):
    """LayerNorm backward in four stages; returns every intermediate (one row or many)."""
    D = x.shape[-1]
    m = x.mean(axis=-1, keepdims=True)
    c = x - m
    v = (c * c).mean(axis=-1, keepdims=True)
    r = 1.0 / np.sqrt(v + eps)
    xhat = c * r
    s = {"m": m, "c": c, "v": v, "r": r, "xhat": xhat}
    s["g"] = dy * gamma                                   # stage 1: through gain and bias
    s["dc_direct"] = s["g"] * r                           # stage 2a: c -> xhat with r held fixed
    s["dr"] = (s["g"] * c).sum(axis=-1, keepdims=True)    # stage 2b: r collects from every output
    s["dv"] = -0.5 * r ** 3 * s["dr"]                     #           r = (v + eps)^(-1/2)
    s["dc_via_sigma"] = s["dv"] * 2.0 * c / D             #           v = mean(c^2)
    s["dc"] = s["dc_direct"] + s["dc_via_sigma"]
    s["dm"] = -s["dc"].sum(axis=-1, keepdims=True)        # stage 3: c_i = x_i - m, every c_i sees m
    s["dx_via_mean"] = s["dm"] / D * np.ones_like(x)      #          m = mean(x)
    s["dx"] = s["dc"] + s["dx_via_mean"]
    return s


def ln_jacobian(xhat, r):
    """d xhat_i / d x_j for one row: r * (delta_ij - 1/D - xhat_i xhat_j / D)."""
    D = xhat.size
    return r * (np.eye(D) - 1.0 / D - np.outer(xhat, xhat) / D)


@item("ln_forward")
def item_ln_forward():
    x = LN_X
    print("x     =", x[0].tolist(), "  (one row, D = 4)")
    mu = x.mean(axis=-1, keepdims=True)
    print(f"mu    = (1 + 3 + 3 + 9)/4 = {x.sum():.0f}/4 = {mu[0, 0]:.4f}        shape {mu.shape}")
    c = x - mu
    print("x - mu =", c[0].tolist())
    var = x.var(axis=-1, keepdims=True)
    print(f"var   = ((-3)^2 + (-1)^2 + (-1)^2 + 5^2)/4 = (9 + 1 + 1 + 25)/4 = {var[0, 0]:.4f}   shape {var.shape}")
    for eps in (0.0, 1e-5):
        ln = ln_example(eps)
        y = ln.forward(x)
        print(f"-- eps = {eps:g}")
        print(f"rstd  = 1/sqrt({var[0, 0]:.0f} + {eps:g}) ≈ {ln.rstd[0, 0]:.10f}")
        print(f"xhat  = {fmt(ln.xhat[0], 6)}")
        print(f"y     = gamma*xhat + beta = {fmt(y[0], 6)}   with gamma={LN_GAMMA.tolist()}, beta={LN_BETA.tolist()}")
    print(f"mean(xhat) = {ln.xhat.mean():.1e}   mean(xhat^2) = {np.mean(ln.xhat ** 2):.8f}")
    print(f"np.var default divides by N:  np.var(x) = {np.var(x):.4f};  ddof=1 divides by N-1: {np.var(x, ddof=1):.4f}")
    print(f"without keepdims the shape is {x.mean(axis=-1).shape}; with keepdims it is {mu.shape}")


@item("ln_stages")
def item_ln_stages():
    x, dy = LN_X, LN_DY
    s = ln_backward_staged(x, LN_GAMMA, dy, 0.0)
    print("x =", x[0].tolist(), " gamma =", LN_GAMMA.tolist(), " dy =", dy[0].tolist(), " eps = 0")
    print(f"forward: m = {s['m'][0, 0]:.0f}, c = x - m = {s['c'][0].tolist()}, v = {s['v'][0, 0]:.0f}, "
          f"r = 1/sigma = {s['r'][0, 0]:.6f}")
    show("         xhat = c*r", s["xhat"][0], 6)
    print("STAGE 1  through the gain and bias")
    print(f"  g = dy*gamma = [3*2, 0*1, 0*1, 6*0.5] = {s['g'][0].tolist()}")
    print(f"  dgamma = dy*xhat = {fmt(dy[0] * s['xhat'][0], 6)}     dbeta = dy = {dy[0].tolist()}")
    print("STAGE 2  through the division by the standard deviation")
    show("  direct: dc = g*r", s["dc_direct"][0], 6)
    print(f"  dr = sum(g*c) = {dot_str(s['g'][0], s['c'][0], 0)}")
    print(f"  dv = -(1/2) r^3 dr ≈ -0.5 * {s['r'][0, 0] ** 3:.6f} * {s['dr'][0, 0]:.0f} ≈ {s['dv'][0, 0]:.6f}")
    show("  via sigma: dc = dv * 2c/D", s["dc_via_sigma"][0], 6)
    show("  dc (sum of the two)", s["dc"][0], 6)
    print("STAGE 3  through the mean subtraction")
    print(f"  dm = -sum(dc) = {s['dm'][0, 0]:.6f}")
    show("  via mean: dx = dm/D for every j", s["dx_via_mean"][0], 6)
    show("  dx = dc + dm/D", s["dx"][0], 6)
    print("COMPACT FORM  dx = r * (g - mean(g) - xhat*mean(g*xhat))")
    g, xh, r = s["g"][0], s["xhat"][0], s["r"][0, 0]
    print(f"  mean(g) = {g.mean():.6f}   mean(g*xhat) = {np.mean(g * xh):.6f}")
    compact = r * (g - g.mean() - xh * np.mean(g * xh))
    show("  dx", compact, 6)
    print(f"  dx[0] ≈ {r:.6f} * ({g[0]:.0f} - {g.mean():.2f} - ({xh[0]:.6f})({np.mean(g * xh):.2f})) ≈ {compact[0]:.6f}")
    ln = ln_example(0.0)
    ln.forward(x)
    ln.zero_grad()
    dx_code = ln.backward(dy)
    show("LayerNorm.backward(dy)", dx_code[0], 6)
    show("its grads['gamma']", ln.grads["gamma"], 6)
    show("its grads['beta'] ", ln.grads["beta"], 6)
    print(f"sum(dx) = {dx_code.sum():.1e}   dx . xhat = {float(dx_code[0] @ xh):.1e}")
    print(f"staged vs code: {maxdiff(s['dx'], dx_code):.1e}   compact vs code: {maxdiff(compact, dx_code[0]):.1e}")


@item("ln_jacobian")
def item_ln_jacobian():
    x, dy = LN_X, LN_DY
    ln = ln_example(0.0)
    ln.forward(x)
    J = ln_jacobian(ln.xhat[0], ln.rstd[0, 0])
    print("J[i, j] = d xhat_i / d x_j = r*(delta_ij - 1/D - xhat_i*xhat_j/D)   (4 x 4)")
    print(fmt(J, 6))
    print("each column sums to", fmt(J.sum(axis=0), 6))
    g = dy[0] * LN_GAMMA
    show("J^T g (Jacobian formed, then multiplied)", J.T @ g, 6)
    ln.zero_grad()
    show("LayerNorm.backward(dy)  (no Jacobian) ", ln.backward(dy)[0], 6)
    h = 1e-6
    Jn = np.zeros((4, 4))
    for j in range(4):
        xp, xm = x.copy(), x.copy()
        xp[0, j] += h
        xm[0, j] -= h
        fp = (xp - xp.mean()) / np.sqrt(xp.var())
        fm = (xm - xm.mean()) / np.sqrt(xm.var())
        Jn[:, j] = (fp - fm)[0] / (2 * h)
    print(f"J versus a finite-difference Jacobian: max abs diff {maxdiff(J, Jn):.1e}")


@item("ln_checks")
def item_ln_checks():
    import torch
    import torch.nn.functional as F
    print("example row of 9.5 (eps = 1e-5, the file's default)")
    x, dy = LN_X.copy(), LN_DY
    ln = ln_example(1e-5)
    ln.forward(x)
    ln.zero_grad()
    dx = ln.backward(dy)
    f = lambda: bp._objective(ln.forward(x), dy)  # noqa: E731
    xt = torch.tensor(x, requires_grad=True)
    gt = torch.tensor(LN_GAMMA, requires_grad=True)
    bt = torch.tensor(LN_BETA, requires_grad=True)
    (F.layer_norm(xt, (4,), gt, bt, 1e-5) * torch.tensor(dy)).sum().backward()
    for name, ours, arr, ref in (("dx", dx, x, xt.grad.numpy()),
                                 ("dgamma", ln.grads["gamma"].copy(), ln.params["gamma"], gt.grad.numpy()),
                                 ("dbeta", ln.grads["beta"].copy(), ln.params["beta"], bt.grad.numpy())):
        num = bp.numerical_gradient(f, arr)
        print(f"  {name:<7s} ours {fmt(ours.ravel(), 6)}")
        print(f"  {'':<7s} vs finite differences: max abs diff {maxdiff(ours, num):.1e}   "
              f"vs autograd: max abs diff {maxdiff(ours, ref):.1e}")
    t = trace()
    blk = t["model"].blocks[0]
    print("the tiny model's first LayerNorm (blocks.0.ln1), all three rows")
    show("  x0 (its input)", t["x0"][0])
    show("  1/sigma per row", blk.ln1.rstd[0, :, 0])
    show("  upstream d_ln1_out", t["d_ln1_out"][0])
    show("  branch1 = ln1.backward(d_ln1_out)", t["branch1"][0])
    s = ln_backward_staged(t["x0"], blk.ln1.params["gamma"], t["d_ln1_out"], blk.ln1.eps)
    print(f"  staged derivation vs LayerNorm.backward: max abs diff {maxdiff(s['dx'], t['branch1']):.1e}")
    print(f"  row sums of branch1: {fmt(t['branch1'][0].sum(axis=-1), 12)}")


@item("ln_mistakes")
def item_ln_mistakes():
    x, dy = LN_X.copy(), LN_DY
    ln = ln_example(1e-5)
    ln.forward(x)
    f = lambda: bp._objective(ln.forward(x), dy)  # noqa: E731
    num = bp.numerical_gradient(f, x)
    g = dy * LN_GAMMA
    stale_xh, stale_r = ln.xhat, ln.rstd          # cache left by the LAST perturbed forward
    ln.forward(x)                                 # fresh forward: the cache matches x again
    xh, r = ln.xhat, ln.rstd
    variants = {
        "correct: r*(g - mean(g) - xhat*mean(g*xhat))": r * (g - g.mean(-1, keepdims=True) - xh * (g * xh).mean(-1, keepdims=True)),
        "direct path only: r*g": r * g,
        "mean path forgotten: r*(g - xhat*mean(g*xhat))": r * (g - xh * (g * xh).mean(-1, keepdims=True)),
        "sigma path forgotten: r*(g - mean(g))": r * (g - g.mean(-1, keepdims=True)),
        "gamma forgotten (g = dy)": r * (dy - dy.mean(-1, keepdims=True) - xh * (dy * xh).mean(-1, keepdims=True)),
        "correct formula, stale cache (no fresh forward)": stale_r * (g - g.mean(-1, keepdims=True) - stale_xh * (g * stale_xh).mean(-1, keepdims=True)),
    }
    print(f"{'backward formula':<50s} {'dx':<44s} rel err vs finite differences")
    for name, dx in variants.items():
        print(f"{name:<50s} {fmt(dx[0]):<44s} {bp.rel_error(dx, num):.2e}")


# ------------------------------------------------------------------ softmax
SM_Z = np.array([2.0, 1.0, 0.0])
SM_G = np.array([1.0, 0.0, -1.0])


@item("softmax_forward")
def item_softmax_forward():
    z = SM_Z
    print("z =", z.tolist())
    shifted = z - z.max(axis=-1, keepdims=True)
    print("line 209  z - max(z) =", shifted.tolist())
    e = np.exp(shifted)
    print("line 210  exp        =", fmt(e, 6))
    print(f"line 211  sum = {e.sum():.6f};  p = exp/sum = {fmt(e / e.sum(), 6)}")
    sm = bp.Softmax()
    print("Softmax().forward(z)  =", fmt(sm.forward(z), 6), " sum =", f"{sm.p.sum():.6f}")
    big = np.array([1000.0, 1001.0, 1002.0])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        naive = np.exp(big) / np.exp(big).sum()
    print("without line 209, z = [1000, 1001, 1002]:")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        print("  np.exp(z) =", np.exp(big), " -> p =", naive)
    for msg in sorted({str(x.message) for x in w}):
        print("  RuntimeWarning:", msg)
    print("  with line 209:", fmt(bp.Softmax().forward(big), 6))


@item("softmax3")
def item_softmax3():
    z, g = SM_Z, SM_G
    sm = bp.Softmax()
    p = sm.forward(z)
    show("z", z)
    show("p = softmax(z)", p, 6)
    J = np.diag(p) - np.outer(p, p)
    print("J = diag(p) - p p^T      J[i, j] = dp_i/dz_j = p_i*(delta_ij - p_j)")
    print(fmt(J, 6))
    print(f"  J[0,0] = p0*(1 - p0) ≈ {p[0]:.6f}*{1 - p[0]:.6f} ≈ {p[0] * (1 - p[0]):.6f}")
    print(f"  J[0,1] = -p0*p1      ≈ -{p[0]:.6f}*{p[1]:.6f} ≈ {-p[0] * p[1]:.6f}")
    print("  row sums:", fmt(J.sum(axis=1), 6), " column sums:", fmt(J.sum(axis=0), 6))
    show("g = dL/dp (given)", g)
    print("METHOD 1  form the Jacobian (9 numbers), then dz = J^T g")
    for j in range(3):
        print(f"  dz[{j}] = {dot_str(g, J[:, j], 6)}")
    m1 = J.T @ g
    print(f"METHOD 2  the code: dz = p*(g - sum(g*p))   ({2 * p.size} multiplies, {p.size} subtractions, 1 sum)")
    gp = float((g * p).sum())
    print(f"  sum(g*p) = {dot_str(g, p, 6)}")
    for j in range(3):
        print(f"  dz[{j}] ≈ {p[j]:.6f}*({g[j]:.0f} - ({gp:.6f})) ≈ {p[j] * (g[j] - gp):.6f}")
    m2 = sm.backward(g)
    show("Softmax().backward(g)", m2, 6)
    print(f"method 1 vs method 2: max abs diff {maxdiff(m1, m2):.1e}    sum(dz) = {m2.sum():.1e}")
    zz = z.copy()
    num = bp.numerical_gradient(lambda: bp._objective(sm.forward(zz), g), zz)
    import torch
    zt = torch.tensor(z, requires_grad=True)
    (torch.softmax(zt, -1) * torch.tensor(g)).sum().backward()
    print(f"vs finite differences: max abs diff {maxdiff(m2, num):.1e}   vs autograd: max abs diff {maxdiff(m2, zt.grad.numpy()):.1e}")
    h = 1e-6
    Jn = np.stack([(bp.Softmax().forward(z + h * np.eye(3)[j]) - bp.Softmax().forward(z - h * np.eye(3)[j])) / (2 * h)
                   for j in range(3)], axis=1)
    print(f"J vs finite-difference Jacobian: max abs diff {maxdiff(J, Jn):.1e}")
    n = 512
    print(f"cost for a row of n = {n} keys: Jacobian {n * n:,} numbers; the code's formula "
          f"{2 * n:,} multiplies, {n} subtractions and one sum ({n - 1} additions)")


@item("softmax_mistake")
def item_softmax_mistake():
    z, g = SM_Z.copy(), SM_G
    sm = bp.Softmax()
    p = sm.forward(z)
    num = bp.numerical_gradient(lambda: bp._objective(sm.forward(z), g), z)
    p = sm.forward(z)                             # fresh forward after the perturbations
    good = sm.backward(g)
    bad = p * g
    bad2 = p * (1 - p) * g
    print(f"{'formula':<38s} {'dz':<34s} rel err vs finite differences")
    print(f"{'p*(g - sum(g*p))   (the code)':<38s} {fmt(good, 6):<34s} {bp.rel_error(good, num):.2e}")
    print(f"{'p*g                (no sum term)':<38s} {fmt(bad, 6):<34s} {bp.rel_error(bad, num):.2e}")
    print(f"{'p*(1-p)*g          (diagonal only)':<38s} {fmt(bad2, 6):<34s} {bp.rel_error(bad2, num):.2e}")
    for label, scores in (("nearly saturated finite scores", [40.0, 0.0, 0.0]),
                          ("one allowed key", [40.0, -np.inf, -np.inf])):
        sm = bp.Softmax()
        ps = sm.forward(np.array(scores))
        scientific = lambda a: np.array2string(a, formatter={"float_kind": lambda x: f"{x:.10e}"})
        print(f"{label}: z = {scores}")
        print(f"  p = {scientific(ps)}, dz = {scientific(sm.backward(g))}")


# ------------------------------------------------------------------ causal mask + attention
@item("mask_build")
def item_mask_build():
    T = 3
    ones = np.ones((T, T), dtype=bool)
    print("np.ones((3, 3), dtype=bool):")
    print(ones)
    tri = np.tril(ones)
    print("np.tril(...):   row i = query, column j = key; True where j <= i")
    print(tri)
    m = bp.causal_mask(T)
    print("causal_mask(3).shape =", m.shape, "  (the two leading 1s broadcast over B and H)")
    print("tri[None, None].shape =", tri[None, None].shape, "  tri[None].shape =", tri[None].shape)
    S = np.arange(9, dtype=float).reshape(3, 3)
    print("np.where(mask, S, -np.inf) on S = [[0,1,2],[3,4,5],[6,7,8]]:")
    print(np.where(tri, S, -np.inf))
    print("np.exp(-np.inf) =", np.exp(-np.inf))


def head0(t):
    """Head 0 of the tiny model's attention: (Q, K, V, S, A, O, dO) each 2-D."""
    return {k: t[k][0, 0] for k in ("Q", "K", "V", "S_raw", "S", "A", "O", "dO", "dA", "dS", "dQ", "dK", "dV")}


@item("attn_forward")
def item_attn_forward():
    t = trace()
    h = head0(t)
    print("tiny model, block 0, head 0 (B index 0, H index 0).  T = 3 positions, Dk = 2")
    show("Q", h["Q"])
    show("K", h["K"])
    show("V", h["V"])
    dk = 2
    print(f"line 238  dk = Q.shape[-1] = {t['Q'].shape[-1]}     sqrt(dk) = {math.sqrt(dk):.6f}")
    print(f"line 239  S[2,1] = (Q[2] . K[1])/sqrt(2) ≈ ({dot_str(h['Q'][2], h['K'][1])})/{math.sqrt(dk):.4f} ≈ {h['S_raw'][2, 1]:.4f}")
    show("          S before the mask", h["S_raw"])
    show("line 241  S after the mask ", h["S"])
    e = np.exp(h["S"][2] - h["S"][2].max())
    print(f"line 242  A[2] = softmax(S[2]):  exp(S[2] - max) = {fmt(e)}, sum = {e.sum():.4f}")
    show("          A", h["A"])
    print(f"          row sums of A = {fmt(h['A'].sum(axis=-1))}")
    print(f"line 244  O[2,0] = A[2] . V[:,0] = {dot_str(h['A'][2], h['V'][:, 0])}")
    show("          O = A @ V", h["O"])
    print(f"shapes: Q {t['Q'].shape}  K.swapaxes(-1,-2) {t['K'].swapaxes(-1, -2).shape}  S {t['S'].shape}  "
          f"mask {t['mask'].shape}  A {t['A'].shape}  V {t['V'].shape}  O {t['O'].shape}")


@item("attn_backward")
def item_attn_backward():
    t = trace()
    h = head0(t)
    sq = math.sqrt(2)
    print("upstream gradient for head 0 (it arrives from the loss through wo; 9.11 shows how)")
    show("dO", h["dO"])
    print("STEP 1  dV = A^T dO          dV[j,c] = sum_i A[i,j]*dO[i,c]")
    print(f"  dV[0,0] = {dot_str(h['A'][:, 0], h['dO'][:, 0])}")
    print(f"  dV[2,0] = {dot_str(h['A'][:, 2], h['dO'][:, 0])}")
    show("  dV", h["dV"])
    print("STEP 2  dA = dO V^T          dA[i,j] = sum_c dO[i,c]*V[j,c]")
    print(f"  dA[2,1] = {dot_str(h['dO'][2], h['V'][1])}")
    print(f"  dA[0,2] = {dot_str(h['dO'][0], h['V'][2])}   <- a MASKED entry, and it is not zero")
    show("  dA", h["dA"])
    print("STEP 3  dS = A*(dA - rowsum(dA*A))      the softmax VJP, one row at a time")
    rs = (h["dA"] * h["A"]).sum(axis=-1)
    print(f"  row 2: sum(dA[2]*A[2]) = {dot_str(h['dA'][2], h['A'][2])}")
    for j in range(3):
        print(f"  dS[2,{j}] ≈ {h['A'][2, j]:.4f}*({h['dA'][2, j]:.4f} - ({rs[2]:.4f})) ≈ {h['dS'][2, j]:.4f}")
    show("  dS", h["dS"])
    print(f"  row sums of dS = {fmt(h['dS'].sum(axis=-1), 6)}")
    print("STEP 4  dQ = dS K / sqrt(dk)  dQ[i,c] = (1/sqrt(dk)) sum_j dS[i,j]*K[j,c]")
    print(f"  dQ[2,0] ≈ ({dot_str(h['dS'][2], h['K'][:, 0])})/{sq:.4f} ≈ {h['dQ'][2, 0]:.4f}")
    show("  dQ", h["dQ"])
    print("STEP 5  dK = dS^T Q / sqrt(dk)  dK[j,c] = (1/sqrt(dk)) sum_i dS[i,j]*Q[i,c]")
    print(f"  dK[0,0] ≈ ({dot_str(h['dS'][:, 0], h['Q'][:, 0])})/{sq:.4f} ≈ {h['dK'][0, 0]:.4f}")
    show("  dK", h["dK"])
    print("matrix forms against the entry-by-entry sums (max abs diff):")
    A, V, Q, K, dO, dS = h["A"], h["V"], h["Q"], h["K"], h["dO"], h["dS"]
    loops = {
        "dV": np.array([[sum(A[i, j] * dO[i, c] for i in range(3)) for c in range(2)] for j in range(3)]),
        "dA": np.array([[sum(dO[i, c] * V[j, c] for c in range(2)) for j in range(3)] for i in range(3)]),
        "dQ": np.array([[sum(dS[i, j] * K[j, c] for j in range(3)) / sq for c in range(2)] for i in range(3)]),
        "dK": np.array([[sum(dS[i, j] * Q[i, c] for i in range(3)) / sq for c in range(2)] for j in range(3)]),
    }
    print("  " + "   ".join(f"{k} {maxdiff(v, h[k]):.1e}" for k, v in loops.items()))


@item("attn_checks")
def item_attn_checks():
    t = trace()
    att = bp.Attention()
    Q, K, V, dO, mask = t["Q"].copy(), t["K"].copy(), t["V"].copy(), t["dO"], t["mask"]
    att.forward(Q, K, V, mask)
    dQ, dK, dV = att.backward(dO)
    f = lambda: bp._objective(att.forward(Q, K, V, mask), dO)  # noqa: E731
    _, _, inter = torch_mirror(t["model"], t["ids"], t["targets"])
    print("tiny model, both heads, causal mask; objective for finite differences: sum(O * dO)")
    print(f"{'gradient':<9s} {'shape':<13s} {'vs finite differences':<24s} {'vs autograd (inside the model)'}")
    for name, ours, arr in (("dQ", dQ, Q), ("dK", dK, K), ("dV", dV, V)):
        num = bp.numerical_gradient(f, arr)
        print(f"{name:<9s} {str(ours.shape):<13s} {maxdiff(ours, num):<24.1e} {maxdiff(ours, inter[name[1]]):.1e}")
    for name in ("dA", "dS", "dO"):
        print(f"{name:<9s} {str(t[name].shape):<13s} {'-':<24s} {maxdiff(t[name], inter[name[1]]):.1e}")


@item("mask_backward")
def item_mask_backward():
    t = trace()
    h = head0(t)
    print("head 0.  mask (True = allowed):")
    print(t["mask"][0, 0])
    show("A ", h["A"], 6)
    show("dA", h["dA"], 6)
    show("dS", h["dS"], 6)
    upper = ~t["mask"][0, 0]
    print(f"masked entries (i<j): dA = {fmt(h['dA'][upper], 6)}  ->  dS = {h['dS'][upper]}")
    print(f"all heads: largest |dS| at a masked entry = {np.abs(t['dS'][0][:, upper]).max():.1e}; "
          f"largest |dA| there = {np.abs(t['dA'][0][:, upper]).max():.4f}")
    print("which query rows send gradient to key j?  dK[j] = sum_i dS[i,j]*Q[i]/sqrt(dk)")
    for j in range(3):
        col = h["dS"][:, j]
        print(f"  key {j}: column dS[:,{j}] = {fmt(col, 6)}  (queries i < {j} contribute exactly 0)")
    # experiment: perturb the last key and value; earlier output rows cannot change
    att = bp.Attention()
    Q, K, V = t["Q"].copy(), t["K"].copy(), t["V"].copy()
    base = att.forward(Q, K, V, t["mask"]).copy()
    K2, V2 = K.copy(), V.copy()
    K2[0, 0, 2] += 1.0
    V2[0, 0, 2] += 1.0
    moved = att.forward(Q, K2, V2, t["mask"]) - base
    print("add 1.0 to K[2] and V[2] of head 0; change of O, row by row (max abs):",
          fmt(np.abs(moved[0, 0]).max(axis=-1), 6))
    # ablation: no mask
    att2 = bp.Attention()
    att2.forward(Q, K, V, None)
    att2.backward(t["dO"])
    dS_nomask = softmax_vjp(att2.A, t["dO"] @ V.swapaxes(-1, -2))
    print("ablation, mask removed in forward: dS of head 0 =")
    print(fmt(dS_nomask[0, 0], 6))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        bad = bp.Softmax().forward(np.array([-np.inf, -np.inf, -np.inf]))
    print("a row with EVERY entry masked:", bad, "| RuntimeWarning:", "; ".join(sorted({str(x.message) for x in w})))


# ------------------------------------------------------------------ split / merge
def labelled(B=1, T=3, D=4):
    """x[b, t, d] = 10*t + d : the tens digit names the position, the units digit the feature."""
    return (10 * np.arange(T)[None, :, None] + np.arange(D)[None, None, :]).astype(float) * np.ones((B, 1, 1))


@item("heads")
def item_heads():
    x = labelled()
    H = 2
    B, T, D = x.shape
    print("x[b, t, d] = 10*t + d   shape (B, T, D) =", x.shape)
    print(x[0].astype(int))
    r = x.reshape(B, T, H, D // H)
    print("line 266, first half:  x.reshape(B, T, H, D//H)   shape", r.shape, " r[0, t, h] =")
    for tt in range(T):
        print(f"  t={tt}: head 0 {r[0, tt, 0].astype(int)}  head 1 {r[0, tt, 1].astype(int)}")
    s = r.transpose(0, 2, 1, 3)
    print("line 266, second half: .transpose(0, 2, 1, 3)     shape", s.shape, " (B, H, T, Dk)")
    for hh in range(H):
        print(f"  head {hh}:")
        print("   " + str(s[0, hh].astype(int)).replace("\n", "\n   "))
    print("split_heads(x, 2) equals the two steps:", bool((bp.split_heads(x, H) == s).all()))
    m = bp.merge_heads(s)
    print("merge_heads(split_heads(x, 2)) == x:", bool((m == x).all()), "  shape", m.shape)
    print("where did entry x[0, 2, 3] = 23 go?  split[0, h=3//2=1, t=2, k=3%2=1] =", int(s[0, 1, 2, 1]))
    wrong = x.reshape(B, H, T, D // H)
    print("MISTAKE: x.reshape(B, H, T, D//H) with no transpose (same shape, wrong contents):")
    for hh in range(H):
        print(f"  'head' {hh}:")
        print("   " + str(wrong[0, hh].astype(int)).replace("\n", "\n   "))
    rng = np.random.default_rng(0)
    R = rng.normal(size=s.shape)
    xr = rng.normal(size=x.shape)
    lhs = float((bp.split_heads(xr, H) * R).sum())
    rhs = float((xr * bp.merge_heads(R)).sum())
    print(f"backward of split is merge:  sum(split(x)*R) = {lhs:.12f}   sum(x*merge(R)) = {rhs:.12f}")
    num = bp.numerical_gradient(lambda: bp._objective(bp.split_heads(xr, H), R), xr)
    import torch
    xt = torch.tensor(xr, requires_grad=True)
    (xt.view(B, T, H, D // H).transpose(1, 2) * torch.tensor(R)).sum().backward()
    print(f"merge_heads(R) vs finite differences: {maxdiff(bp.merge_heads(R), num):.1e}   vs autograd: {maxdiff(bp.merge_heads(R), xt.grad.numpy()):.1e}")
    Rm = rng.normal(size=x.shape)
    sr = rng.normal(size=s.shape)
    num2 = bp.numerical_gradient(lambda: bp._objective(bp.merge_heads(sr), Rm), sr)
    print(f"backward of merge is split:  split_heads(R) vs finite differences: {maxdiff(bp.split_heads(Rm, H), num2):.1e}")
    sp = bp.split_heads(x, H)
    print(f"split_heads returns a view of x: np.shares_memory(split, x) = {np.shares_memory(sp, x)}; "
          f"split.flags['C_CONTIGUOUS'] = {sp.flags['C_CONTIGUOUS']}")


# ------------------------------------------------------------------ multi-head self-attention
@item("mha_forward")
def item_mha_forward():
    t = trace()
    mha = t["model"].blocks[0].attn
    print(f"x = ln1 output               {t['ln1_out'].shape}  (B, T, D)")
    show("x[0]", t["ln1_out"][0])
    print(f"line 286  wq.forward(x)        {(t['ln1_out'] @ mha.wq.params['W']).shape} -> split_heads -> Q {t['Q'].shape}  (B, H, T, Dk)")
    print(f"line 287  K                    {t['K'].shape}")
    print(f"line 288  V                    {t['V'].shape}")
    print(f"line 289  O = attn.forward     {t['O'].shape}")
    print(f"line 290  merge_heads(O)       {t['merged'].shape} -> wo.forward -> {t['attn_out'].shape}")
    q_full = t["ln1_out"] @ mha.wq.params["W"] + mha.wq.params["b"]
    show("wq.forward(x)[0]   (columns 0-1 become head 0, columns 2-3 head 1)", q_full[0])
    show("Q[0, 0]  (head 0)", t["Q"][0, 0])
    show("Q[0, 1]  (head 1)", t["Q"][0, 1])
    show("output of the sub-layer [0]", t["attn_out"][0])
    print("parameters:", ", ".join(f"{n} {p.shape}" for n, p, _ in mha.named_parameters()))
    try:
        bp.MultiHeadSelfAttention(4, 3, np.random.default_rng(0))
    except AssertionError as e:
        print("MultiHeadSelfAttention(d=4, H=3, rng) ->", type(e).__name__, "(4 % 3 != 0)")


@item("mha_backward")
def item_mha_backward():
    t = trace()
    print(f"dy = d_attn_out              {t['d_attn_out'].shape}")
    show("dy[0]", t["d_attn_out"][0])
    print(f"line 293  wo.backward(dy)      {t['d_merged'].shape} -> split_heads -> dO {t['dO'].shape}")
    show("          wo.backward(dy)[0]", t["d_merged"][0])
    show("          dO[0, 0]", t["dO"][0, 0])
    print(f"line 294  dQ {t['dQ'].shape}  dK {t['dK'].shape}  dV {t['dV'].shape}")
    print("lines 296-298: three gradients arrive at the same x")
    for name, key in (("through wq (queries)", "dx_q"), ("through wk (keys)   ", "dx_k"), ("through wv (values) ", "dx_v")):
        show(f"  {name}", t[key][0])
    show("  dx = their sum      ", t["d_ln1_out"][0])
    n = {k: float(np.linalg.norm(t[k])) for k in ("dx_q", "dx_k", "dx_v", "d_ln1_out")}
    print(f"  norms: query path {n['dx_q']:.4f}   key path {n['dx_k']:.4f}   value path {n['dx_v']:.4f}   sum {n['d_ln1_out']:.4f}")
    # component-level checks with the tiny model's own weights and input
    mha = t["model"].blocks[0].attn
    x, R, mask = t["ln1_out"].copy(), t["d_attn_out"], t["mask"]
    f = lambda: bp._objective(mha.forward(x, mask), R)  # noqa: E731
    num = bp.numerical_gradient(f, x)
    _, pg, inter = torch_mirror(t["model"], t["ids"], t["targets"])
    print(f"dx vs finite differences: max abs diff {maxdiff(t['d_ln1_out'], num):.1e}   "
          f"vs autograd: max abs diff {maxdiff(t['d_ln1_out'], inter['ln1_out']):.1e}")
    print("what a forgotten path costs (rel err of dx vs finite differences):")
    for label, wrong in (("key path dropped", t["dx_q"] + t["dx_v"]),
                         ("query path dropped", t["dx_k"] + t["dx_v"]),
                         ("value path dropped", t["dx_q"] + t["dx_k"]),
                         ("'=' instead of '+=' (only the value path survives)", t["dx_v"])):
        print(f"  {label:<52s} {bp.rel_error(wrong, num):.2e}")
    g = t["grads"]
    print(f"key bias gradient  blocks.0.attn.wk.b = {g['blocks.0.attn.wk.b']}")
    print(f"query bias gradient blocks.0.attn.wq.b = {fmt(g['blocks.0.attn.wq.b'])}")
    print(f"row sums of dS, one per head and query (why the key bias gets nothing): {fmt(t['dS'][0].sum(axis=-1), 6).replace(chr(10), ' ')}")


# ------------------------------------------------------------------ block
@item("block")
def item_block():
    t = trace()
    nrm = lambda a: float(np.linalg.norm(a))  # noqa: E731
    print("FORWARD (lines 337-338)")
    show("  x  (= x0)", t["x0"][0])
    show("  Attn(LN1(x))", t["attn_out"][0])
    show("  h = x + Attn(LN1(x))", t["h"][0])
    print(f"    h[0,0,0] ≈ {t['x0'][0, 0, 0]:.4f} + ({t['attn_out'][0, 0, 0]:.4f}) ≈ {t['h'][0, 0, 0]:.4f}")
    show("  FFN(LN2(h))", t["ffn_out"][0])
    show("  y = h + FFN(LN2(h))", t["y"][0])
    print("BACKWARD (lines 342 and 344)")
    show("  dy", t["dy"][0])
    show("  branch2 = ln2.backward(ffn.backward(dy))", t["branch2"][0])
    show("  dh = dy + branch2", t["dh"][0])
    print(f"    dh[0,0,0] ≈ {t['dy'][0, 0, 0]:.4f} + ({t['branch2'][0, 0, 0]:.4f}) ≈ {t['dh'][0, 0, 0]:.4f}")
    show("  branch1 = ln1.backward(attn.backward(dh))", t["branch1"][0])
    show("  dx = dh + branch1", t["dx0"][0])
    print(f"  norms:  dy {nrm(t['dy']):.4f}   branch2 {nrm(t['branch2']):.4f}   dh {nrm(t['dh']):.4f}   "
          f"branch1 {nrm(t['branch1']):.4f}   dx {nrm(t['dx0']):.4f}")
    _, _, inter = torch_mirror(t["model"], t["ids"], t["targets"])
    print(f"  vs autograd: dy {maxdiff(t['dy'], inter['y']):.1e}   dh {maxdiff(t['dh'], inter['h']):.1e}   dx {maxdiff(t['dx0'], inter['x0']):.1e}")
    blk = t["model"].blocks[0]
    x, R, mask = t["x0"].copy(), t["dy"], t["mask"]
    f = lambda: bp._objective(blk.forward(x, mask), R)  # noqa: E731
    num = bp.numerical_gradient(f, x)
    print(f"  dx vs finite differences (objective sum(y*dy)): rel err {bp.rel_error(t['dx0'], num):.2e}")
    print("  what a forgotten highway costs (rel err of dx vs finite differences):")
    print(f"    line 342 without 'dy +'  (dh = branch2):      {bp.rel_error(t['branch2'] + blk_branch1_for(t, t['branch2']), num):.2e}")
    print(f"    line 344 without 'dh +'  (return branch1):    {bp.rel_error(t['branch1'], num):.2e}")


def blk_branch1_for(t, dh):
    """dh + ln1.backward(attn.backward(dh)) minus dh: the attention branch for a given dh,
    computed on a fresh copy of the tiny model so the trace's gradients are untouched."""
    model, ids, targets, ce = tiny()
    ce.forward(model.forward(ids), targets)
    blk = model.blocks[0]
    return blk.ln1.backward(blk.attn.backward(dh))


# ------------------------------------------------------------------ whole model
@item("model_forward")
def item_model_forward():
    t = trace()
    m = t["model"]
    print(f"line 402  T = ids.shape[1] = {t['ids'].shape[1]}")
    print(f"line 403  mask = causal_mask(T)                    {t['mask'].shape}")
    print(f"line 404  embed.forward(ids)                       {t['emb'].shape}   then pe.forward -> x {t['x0'].shape}")
    show("            embed.W[1] (row of id 1)", m.embed.params["W"][1])
    show("            pe.W[0]    (position 0) ", m.pe.params["W"][0])
    show("            x[0, 0] = their sum     ", t["x0"][0, 0])
    print(f"line 406  x = blk.forward(x, mask)  (1 block)      {t['y'].shape}")
    print(f"line 407  h = ln_f.forward(x)                      {t['hf'].shape}")
    show("            h[0]", t["hf"][0])
    print(f"line 411  logits = head.forward(h)                 {t['logits'].shape}   (B, T, V)")
    show("            logits[0]", t["logits"][0])
    print(f"loss = {t['loss']:.6f}")
    print(f"len(model.blocks) = {len(m.blocks)}; type(model.blocks) = {type(m.blocks).__name__}; "
          f"hasattr(model, 'head') = {hasattr(m, 'head')}")
    mt, ids, targets, ce = tiny(tie=True)
    lt = mt.forward(ids)
    print(f"tie=True: hasattr(model, 'head') = {hasattr(mt, 'head')}; parameters {mt.n_params()} (untied: {m.n_params()}); "
          f"logits {lt.shape} = h @ embed.W.T, embed.W.T shape {mt.embed.params['W'].T.shape}")
    ms = bp.DecoderOnlyTransformer(8, 4, 2, 1, 8, 16, np.random.default_rng(0), pe="sinusoidal")
    print(f"pe='sinusoidal': type(model.pe) = {type(ms.pe).__name__}; parameters {ms.n_params()}")


@item("model_backward")
def item_model_backward():
    t = trace()
    nrm = lambda a: float(np.linalg.norm(a))  # noqa: E731
    _, pg, inter = torch_mirror(t["model"], t["ids"], t["targets"])
    rows = [
        ("(loss)", "dlogits = ce.backward()", "dlogits", "logits"),
        ("420", "dh = head.backward(dlogits)", "dhf", "hf"),
        ("421", "dx = ln_f.backward(dh)", "dy", "y"),
        ("423", "dx = blk.backward(dx)", "dx0", "x0"),
        ("424", "dx = pe.backward(dx)", "dx0", "x0"),
    ]
    print(f"{'line':<7s} {'statement':<30s} {'shape':<10s} {'norm':>9s}   max abs diff vs autograd")
    for line, stmt, key, ikey in rows:
        print(f"{line:<7s} {stmt:<30s} {str(t[key].shape):<10s} {nrm(t[key]):>9.4f}   {maxdiff(t[key], inter[ikey]):.1e}")
    print(f"{'425':<7s} {'embed.backward(dx)':<30s} -> grads['embed.W'] {t['grads']['embed.W'].shape}; returns None")
    show("dlogits[0]", t["dlogits"][0])
    show("dx at the bottom [0]", t["dx0"][0])
    gE = t["grads"]["embed.W"]
    print("rows of embed.W that received gradient:", np.flatnonzero(np.abs(gE).sum(axis=1)).tolist(), " (the ids were", t["ids"].tolist(), ")")
    show("grads['embed.W'][1]  (= dx[0, 0], id 1 sat at position 0)", gE[1])
    print("grads['pe.W'] rows that received gradient:", np.flatnonzero(np.abs(t["grads"]["pe.W"]).sum(axis=1)).tolist())
    m2, ids, targets, ce = tiny()
    _, g2 = loss_and_grads(m2, ids, targets, ce)
    print(f"step-by-step trace vs model.backward(): max abs diff over all parameters "
          f"{max(maxdiff(t['grads'][n], g2[n]) for n in g2):.1e}")
    print(f"model.backward(...) returns {m2.backward(ce.backward())!r}")


@item("model_tied")
def item_model_tied():
    t = trace(tie=True)
    m = t["model"]
    E = m.embed.params["W"]
    print(f"line 415  E = embed.W                {E.shape}  (V, D)")
    print(f"line 416  dh = dlogits @ E           {t['dlogits'].shape} @ {E.shape} -> {t['dhf'].shape}")
    print(f"line 418  dlogits.reshape(-1, V).T   {t['dlogits'].reshape(-1, m.vocab).T.shape}  @  h.reshape(-1, D) {m.h.reshape(-1, m.d).shape} -> {t['dE_from_output'].shape}")
    total = t["grads"]["embed.W"]
    lookup = total - t["dE_from_output"]
    print("gradient of the tied matrix E = contribution of the output projection + contribution of the lookup")
    print(f"  rows touched by the output projection: {np.flatnonzero(np.abs(t['dE_from_output']).sum(axis=1)).tolist()}")
    print(f"  rows touched by the lookup:            {np.flatnonzero(np.abs(lookup).sum(axis=1)).tolist()}")
    show("  row 6: from the output", t["dE_from_output"][6])
    show("  row 6: from the lookup", lookup[6])
    show("  row 6: total          ", total[6])
    loss, pg, _ = torch_mirror(m, t["ids"], t["targets"])
    print(f"  total vs autograd: {maxdiff(total, pg['embed.W']):.1e}; output part alone vs autograd: {maxdiff(t['dE_from_output'], pg['embed.W']):.4f}")
    num = bp.numerical_gradient(lambda: t["ce"].forward(m.forward(t["ids"]), t["targets"]), E)
    print(f"  total vs finite differences: rel err {bp.rel_error(total, num):.2e}")


# ------------------------------------------------------------------ gradient checking
@item("taylor")
def item_taylor():
    f, x = math.exp, 1.0
    exact = math.exp(1.0)
    print("f(x) = exp(x) at x = 1: every derivative equals e = %.15f" % exact)
    print(f"{'eps':>7s}  {'one-sided error':>16s} {'predicted eps*e/2':>18s}   {'central error':>14s} {'predicted eps^2*e/6':>20s}")
    for eps in (1e-1, 1e-2, 1e-3, 1e-4):
        one = (f(x + eps) - f(x)) / eps
        cen = (f(x + eps) - f(x - eps)) / (2 * eps)
        print(f"{eps:>7.0e}  {abs(one - exact):>16.3e} {eps * exact / 2:>18.3e}   {abs(cen - exact):>14.3e} {eps * eps * exact / 6:>20.3e}")
    print("ten times smaller eps: the one-sided error falls 10x, the central error 100x")
    u = np.finfo(np.float64).eps
    print(f"machine epsilon of float64 = {u:.3e};  round-off in the central difference ~ u*|f|/eps")
    print(f"{'eps':>7s}  {'central error':>14s} {'u*|f|/eps':>11s}")
    for eps in (1e-6, 1e-8, 1e-10, 1e-12):
        cen = (f(x + eps) - f(x - eps)) / (2 * eps)
        print(f"{eps:>7.0e}  {abs(cen - exact):>14.3e} {u * exact / eps:>11.3e}")
    print(f"predicted best eps for this f = (3u)^(1/3) = {(3 * u) ** (1 / 3):.2e}")


EPS_GRID = [10.0 ** (-k) for k in range(1, 14)]


def eps_sweep(seed=0, grid=EPS_GRID):
    """Error of numerical gradients of the tiny model's loss, over ALL its parameters,
    as a function of eps. The reference is the analytic gradient (hand-written backward)."""
    model, ids, targets, ce = tiny(seed=seed)
    _, ana = loss_and_grads(model, ids, targets, ce)
    rows = []
    for eps in grid:
        cen = numeric_param_grads(model, ids, targets, ce, eps)
        one = numeric_param_grads(model, ids, targets, ce, eps, one_sided=True)
        rows.append({
            "eps": eps,
            "central_max_abs": max(maxdiff(ana[n], cen[n]) for n in ana),
            "one_sided_max_abs": max(maxdiff(ana[n], one[n]) for n in ana),
            "central_rel": max(bp.rel_error(ana[n], cen[n]) for n in ana),
        })
    return rows


@item("eps_curve")
def item_eps_curve():
    rows = eps_sweep(0)
    print("tiny model, seed 0, all 308 parameters; error = max |numeric - analytic| over every parameter")
    print(f"{'eps':>7s}  {'central':>10s}  {'one-sided':>10s}  {'central, rel_error()':>21s}")
    for r in rows:
        print(f"{r['eps']:>7.0e}  {r['central_max_abs']:>10.2e}  {r['one_sided_max_abs']:>10.2e}  {r['central_rel']:>21.2e}")
    best = min(rows, key=lambda r: r["central_max_abs"])
    best1 = min(rows, key=lambda r: r["one_sided_max_abs"])
    print(f"smallest central error {best['central_max_abs']:.2e} at eps = {best['eps']:.0e}; "
          f"smallest one-sided error {best1['one_sided_max_abs']:.2e} at eps = {best1['eps']:.0e}")


@item("numgrad")
def item_numgrad():
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    f = lambda: float((x ** 2).sum())  # noqa: E731
    print("x =", x.tolist(), "  loss_fn() = sum(x**2) =", f(), "  exact gradient 2x =", (2 * x).tolist())
    it = np.nditer(x, flags=["multi_index"])
    print("np.nditer(x, flags=['multi_index']) visits:", ", ".join(str(it.multi_index) for _ in it))
    idx, eps = (1, 0), 1e-5
    old = x[idx]
    x[idx] = old + eps
    fp = f()
    x[idx] = old - eps
    fm = f()
    x[idx] = old
    print(f"entry {idx}: old = {old}, f(old+eps) = {fp:.10f}, f(old-eps) = {fm:.10f}")
    print(f"  (fp - fm)/(2*eps) ≈ ({fp - fm:.12f})/{2 * eps:g} ≈ {(fp - fm) / (2 * eps):.10f}   exact: {2 * old}")
    g = bp.numerical_gradient(f, x)
    print("numerical_gradient(f, x) =", fmt(g, 8).replace("\n", ""))
    print("x after the call (restored):", x.tolist())
    xi = np.array([[1, 2], [3, 4]])
    gi = bp.numerical_gradient(lambda: float((xi ** 2).sum()), xi)
    print("MISTAKE 1, an integer array: numerical_gradient ->", gi.tolist(), f" dtype {gi.dtype}  (old + 1e-5 is stored as the same integer)")
    x32 = x.astype(np.float32)
    g32 = bp.numerical_gradient(lambda: float((x32 ** 2).sum()), x32)
    print("MISTAKE 2, a float32 array:  numerical_gradient ->", fmt(g32, 4).replace("\n", ""), f" max abs err {np.abs(g32 - 2 * x).max():.2e}")
    xc = x.copy()
    gc = bp.numerical_gradient(lambda: float((x ** 2).sum()), xc)
    print("MISTAKE 3, loss_fn reads a different array than the one perturbed ->", gc.tolist())
    n = sum(p.size for _, p, _ in tiny()[0].named_parameters())
    print(f"cost: two loss evaluations per entry; the tiny model has {n} parameters -> {2 * n} forward passes")


@item("relerr")
def item_relerr():
    cases = [
        ("agree to 7 digits", 1.0, 1.0000001),
        ("same, both 1000x smaller", 1.0e-3, 1.0000001e-3),
        ("analytic is doubled", 2.0, 1.0),
        ("analytic is sqrt(2) too large", math.sqrt(2), 1.0),
        ("sign flipped", -1.0, 1.0),
        ("true zero vs round-off", 0.0, 2e-11),
        ("true zero vs a real 1e-6", 0.0, 1e-6),
    ]
    print(f"{'case':<30s} {'analytic':>12s} {'numeric':>14s} {'|a-n|':>9s} {'rel_error':>10s} {'no noise floor':>15s}")
    for name, a, n in cases:
        a_, n_ = np.array([a]), np.array([n])
        raw = abs(a - n) / (abs(a) + abs(n))
        print(f"{name:<30s} {a:>12.7g} {n:>14.10g} {abs(a - n):>9.1e} {bp.rel_error(a_, n_):>10.2e} {raw:>15.2e}")
    print("the function returns the LARGEST entry-wise value:",
          f"{bp.rel_error(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.3])):.4f}",
          "for a = [1, 2, 3], n = [1, 2, 3.3]  (0.3/6.3)")
    print("range: 0 (identical) to 1 (opposite signs, or one of the two is zero)")


@item("check_fn")
def item_check_fn():
    rng = np.random.default_rng(0)
    lin = bp.Linear(3, 2, rng)
    x = rng.normal(size=(2, 3))
    R = rng.normal(size=(2, 2))
    print("_objective(y, R) = sum(y*R):  y = [[1, 2], [3, 4]], R = [[1, 0], [0, -1]] ->",
          bp._objective(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[1.0, 0.0], [0.0, -1.0]])))
    lin.forward(x)
    lin.zero_grad()
    dx = lin.backward(R)
    f = lambda: bp._objective(lin.forward(x), R)  # noqa: E731
    e = bp.check("linear dW (3x2)", f, lin.grads["W"], lin.params["W"])
    print("returned:", f"{e:.2e}")
    bp.check("linear dx", f, dx, x)
    bp.check("linear dx, DOUBLED on purpose", f, 2 * dx, x)
    quiet = bp.check("silent", f, dx, x, verbose=False)
    print("verbose=False prints nothing and returns", f"{quiet:.2e}")


@item("suite")
def item_suite():
    errs = bp.gradient_check_all(verbose=True, seed=0)
    print(f"{len(errs)} checks; largest max rel err {max(errs.values()):.2e} ({max(errs, key=errs.get)})")


@item("suite_setup")
def item_suite_setup():
    rng = np.random.default_rng(0)
    B, T, D, H, V, Dff = 2, 4, 8, 2, 7, 12
    emb = bp.Embedding(V, D, rng)
    ids = rng.integers(0, V, (B, T))
    print("ids drawn:           ", ids.tolist())
    ids[0, 1] = ids[0, 2]
    print("after ids[0,1]=ids[0,2]:", ids.tolist(), " (id", int(ids[0, 1]), "now appears", int((ids == ids[0, 1]).sum()), "times)")
    R = rng.normal(size=(B, T, D))
    emb.forward(ids); emb.zero_grad(); emb.backward(R)
    print("rows of emb.grads['W'] that are non-zero:", np.flatnonzero(np.abs(emb.grads["W"]).sum(axis=1)).tolist(),
          " ids present:", sorted(set(ids.ravel().tolist())))
    seen = bp.gradient_check_all(verbose=False, seed=0)
    print("gradient_check_all(verbose=False) returns a dict with", len(seen), "entries; first three:")
    for k in list(seen)[:3]:
        print(f"  {k!r}: {seen[k]:.2e}")
    for tie in (False, True):
        m = bp.DecoderOnlyTransformer(V, D, H, 2, Dff, 6, np.random.default_rng(0), pe="learned", tie=tie)
        print(f"whole model, tie={tie}: {m.n_params()} parameters -> {2 * m.n_params()} loss evaluations")
    fs = [lambda: i for i in range(3)]
    print("late binding: [f() for f in [lambda: i for i in range(3)]] =", [f() for f in fs])


@item("suite_bugs")
def item_suite_bugs():
    rng = np.random.default_rng(0)
    B, T, D = 2, 4, 8
    print("the same check, fed deliberately wrong backward results (each must FAIL):")
    ln = bp.LayerNorm(D)
    x = rng.normal(size=(B, T, D)) * 2 + 1
    R = rng.normal(size=(B, T, D))
    ln.forward(x)
    dx = ln.backward(R)
    f = lambda: bp._objective(ln.forward(x), R)  # noqa: E731
    g = R * ln.params["gamma"]
    bp.check("layernorm dx (correct)", f, dx, x)
    ln.forward(x)
    bp.check("layernorm dx, sigma path dropped", f, ln.rstd * (g - g.mean(-1, keepdims=True)), x)
    bp.check("layernorm dx, mean path dropped", f, ln.rstd * (g - ln.xhat * (g * ln.xhat).mean(-1, keepdims=True)), x)
    sm = bp.Softmax()
    s = rng.normal(size=(B, T, 5)) * 2
    R5 = rng.normal(size=(B, T, 5))
    sm.forward(s)
    f2 = lambda: bp._objective(sm.forward(s), R5)  # noqa: E731
    bp.check("softmax ds (correct)", f2, sm.backward(R5), s)
    sm.forward(s)
    bp.check("softmax ds = p*dp", f2, sm.p * R5, s)
    blk = bp.Block(D, 2, 12, rng)
    xb = rng.normal(size=(B, T, D))
    mask = bp.causal_mask(T)
    blk.forward(xb, mask)
    dxb = blk.backward(R)
    f3 = lambda: bp._objective(blk.forward(xb, mask), R)  # noqa: E731
    bp.check("block dx (correct)", f3, dxb, xb)
    bp.check("block dx, input highway dropped", f3, dxb - R, xb)


@item("final")
def item_final():
    model, ids, targets, ce = tiny()
    loss, ours = loss_and_grads(model, ids, targets, ce)
    tloss, ref, _ = torch_mirror(model, ids, targets)
    floss, fref = bp.torch_reference(model, ids, targets, -1)
    num = numeric_param_grads(model, ids, targets, ce, 1e-5)
    print(f"tiny model: loss ours {loss:.15f}   autograd {tloss:.15f}   |diff| {abs(loss - tloss):.1e}")
    print(f"{'parameter':<22s} {'max |grad|':>10s} {'|ours-autograd|':>16s} {'rel err vs autograd':>20s} {'rel err vs finite diff':>23s}")
    wa = wr = wf = wraw = 0.0
    for n in ours:
        a = maxdiff(ours[n], ref[n])
        r = bp.rel_error(ours[n], ref[n])
        den = np.abs(ours[n]) + np.abs(ref[n])
        raw = float(np.where(den > 0, np.abs(ours[n] - ref[n]) / np.where(den > 0, den, 1), 0).max())
        fd = bp.rel_error(ours[n], num[n])
        wa, wr, wf, wraw = max(wa, a), max(wr, r), max(wf, fd), max(wraw, raw)
        print(f"{n:<22s} {np.abs(ours[n]).max():>10.3e} {a:>16.1e} {r:>20.2e} {fd:>23.2e}")
    print(f"largest absolute difference versus autograd, all {model.n_params()} parameters: {wa:.1e}")
    print(f"largest relative error versus autograd (rel_error, noise floor 1e-10):   {wr:.2e}")
    big = max(float(np.where(np.abs(ref[n]) > 1e-6, np.abs(ours[n] - ref[n]) / (np.abs(ours[n]) + np.abs(ref[n]) + 1e-300), 0).max()) for n in ours)
    print(f"largest relative error versus autograd, entries with |gradient| > 1e-6:   {big:.2e}")
    print(f"largest relative error versus autograd with no floor at all:             {wraw:.2e}  (key-bias round-off residuals)")
    print(f"largest relative error versus finite differences (eps = 1e-5):           {wf:.2e}")
    print(f"this lesson's mirror vs the file's own torch_reference(): {max(maxdiff(ref[n], fref[n]) for n in ref):.1e}")
    for tie in (False, True):
        rng = np.random.default_rng(0)
        m = bp.DecoderOnlyTransformer(7, 8, 2, 2, 12, 6, rng, pe="learned", tie=tie)
        ids2 = rng.integers(0, 7, (2, 4))
        tg2 = rng.integers(0, 7, (2, 4))
        tg2[0, 0] = -1
        _, o2 = loss_and_grads(m, ids2, tg2, ce)
        _, r2 = bp.torch_reference(m, ids2, tg2, -1)
        wa2 = max(maxdiff(o2[n], r2[n]) for n in o2)
        wr2 = max(float(np.where(np.abs(r2[n]) > 1e-6, np.abs(o2[n] - r2[n]) / (np.abs(o2[n]) + np.abs(r2[n]) + 1e-300), 0).max()) for n in o2)
        print(f"separately initialised suite-sized model (2 layers, D=8, {'tied' if tie else 'untied'}, {m.n_params()} parameters): "
              f"largest |ours-autograd| {wa2:.1e}; largest relative error (|gradient| > 1e-6) {wr2:.2e}")


# ----------------------------------------------------------------------------- writers
@common.default_figure_style
def make_figure(out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = eps_sweep(0)
    eps = [r["eps"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=110)
    ax.loglog(eps, [r["central_max_abs"] for r in rows], "o-", label="central difference")
    ax.loglog(eps, [r["one_sided_max_abs"] for r in rows], "s--", label="one-sided difference")
    ax.set_xlabel("step size eps")
    ax.set_ylabel("max |numeric - analytic| over 308 parameters")
    ax.set_title("Gradient-check error against step size (tiny model, float64)")
    ax.grid(True, which="major", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, metadata={"Software": None})
    plt.close(fig)


def refuse_runs(out: Path):
    resolved = out.resolve()
    if (ROOT / "runs").resolve() in resolved.parents:
        raise SystemExit("refusing to write under runs/ (author evidence); use work/day0/transformer_lbl/part9/")


def write_sweep(out: Path, seeds, allow_runs=False):
    if not allow_runs:
        refuse_runs(out)
    result = {"seeds": list(seeds), "grid": EPS_GRID, "rows": {}}
    best = []
    for s in seeds:
        rows = eps_sweep(s)
        result["rows"][str(s)] = rows
        b = min(rows, key=lambda r: r["central_max_abs"])
        best.append(b["eps"])
        print(f"seed {s}: best eps {b['eps']:.0e}  central error there {b['central_max_abs']:.2e}  "
              f"error at 1e-1 {rows[0]['central_max_abs']:.2e}  error at 1e-13 {rows[-1]['central_max_abs']:.2e}")
    result["best_eps"] = best
    print(f"best eps over seeds: smallest {min(best):.0e}, largest {max(best):.0e}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print("wrote", out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("item", nargs="?", help="an item name, 'all', 'figure' or 'eps-sweep'")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--author-evidence", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.list or not a.item:
        print("\n".join(ITEMS))
        return 0
    if a.item == "figure":
        if not a.out:
            raise SystemExit("figure needs --out PATH")
        make_figure(Path(a.out))
        print("wrote", a.out)
        return 0
    if a.item == "eps-sweep":
        if not a.out:
            raise SystemExit("eps-sweep needs --out PATH")
        write_sweep(Path(a.out), a.seeds, allow_runs=a.author_evidence)
        return 0
    names = list(ITEMS) if a.item == "all" else [a.item]
    for n in names:
        if n not in ITEMS:
            raise SystemExit(f"unknown item {n!r}; try --list")
        if a.item == "all":
            print(f"##### {n}")
        print(run(n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
