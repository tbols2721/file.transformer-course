"""part8.py -- the transcripts of "The Transformer, line by line", part 8: the backward pass, part 1.

Lesson: tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md

Every named item prints exactly one transcript that the lesson quotes. The code under
study is `code/09_transformer_numpy_backprop.py` (imported by file name, nothing is
copied) and the numbers come from the section's shared tiny model (`common.tiny_model()`).

    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py --list
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py linear
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py all
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part8.py linear --exact   # raw error sizes

Each item function also RETURNS a dict of the quantities the tests assert on. Keys that
start with "fd_" are largest absolute differences from central finite differences; keys
that start with "torch_" are largest absolute differences from PyTorch autograd.

Importing this module writes nothing to disk.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402  (adds code/ to sys.path)

FD_TOL = 1e-7        # finite differences in float64 with h = 1e-5 are good to about 1e-9
TORCH_TOL = 1e-10    # two float64 implementations of the same formula agree to about 1e-16
EXACT = False        # set by --exact: also print the raw sizes of the differences


def load_backprop():
    """Import code/09_transformer_numpy_backprop.py (its name starts with a digit)."""
    name = "transformer_numpy_backprop"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, common.CODE / "09_transformer_numpy_backprop.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bp = load_backprop()


# --------------------------------------------------------------------------- helpers
def fmt(a, precision=4):
    return np.array2string(np.asarray(a) + 0.0, precision=precision, suppress_small=True,
                           floatmode="fixed", max_line_width=120)


def show(label, a, precision=4):
    a = np.asarray(a)
    print(f"{label}  shape {a.shape}")
    print(fmt(a, precision))


def nudge_grad(f, x, h=1e-5):
    """The referee. Central finite differences of the scalar f() with respect to every
    entry of the array x: nudge one entry up by h, then down by h, and divide the change
    in f by 2h. x is changed in place and restored. The result has the shape of x."""
    g = np.zeros_like(x, dtype=float)
    for idx in np.ndindex(x.shape):
        old = x[idx]
        x[idx] = old + h
        up = f()
        x[idx] = old - h
        down = f()
        x[idx] = old
        g[idx] = (up - down) / (2 * h)
    return g


def maxdiff(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max())


def verdict(label, diff, tol):
    extra = f"   (largest difference {diff:.1e})" if EXACT else ""
    print(f"{label:<46s} below {tol:g}: {diff < tol}{extra}")
    return diff


def upstream(shape):
    """A fixed, readable 'gradient arriving from above': entries cycle through
    -0.2, -0.1, 0.0, 0.1, 0.2. With L = sum(y * R), dL/dy is exactly R."""
    n = int(np.prod(shape))
    return ((np.arange(n) % 5) - 2).reshape(shape) / 10.0


def tiny():
    """The numbers this lesson differentiates, taken from the shared tiny model as float64."""
    import torch
    model = common.tiny_model()
    _, tgt_in, tgt_out = common.tiny_batch()
    ffn = model.encoder.layers[0].ffn
    E = model.tgt_embed.lut.weight.detach().double().numpy().copy()        # (V=8, D=4)
    W1 = ffn.w_1.weight.detach().double().numpy().T.copy()                 # (D=4, Dff=8)
    b1 = ffn.w_1.bias.detach().double().numpy().copy()                     # (Dff=8,)
    W2 = ffn.w_2.weight.detach().double().numpy().T.copy()                 # (Dff=8, D=4)
    b2 = ffn.w_2.bias.detach().double().numpy().copy()                     # (D=4,)
    ids = tgt_in.numpy().copy()                                            # (B=1, T=3)
    targets = tgt_out.numpy().copy()                                       # (B=1, T=3)
    pe = bp.sinusoidal_table(16, 4)                                        # (L=16, D=4)
    x = E[ids] + pe[:3][None]                                              # (B=1, T=3, D=4)
    assert torch.is_tensor(tgt_in)
    return dict(model=model, E=E, W1=W1, b1=b1, W2=W2, b2=b2, ids=ids, targets=targets, pe=pe, x=x)


def tiny_ffn(t):
    ff = bp.FeedForward(4, 8, np.random.default_rng(0))
    ff.w1.params["W"][...] = t["W1"]
    ff.w1.params["b"][...] = t["b1"]
    ff.w2.params["W"][...] = t["W2"]
    ff.w2.params["b"][...] = t["b2"]
    return ff


# --------------------------------------------------------------------------- items
def item_nudge():
    """A derivative is 'how much the output changes when one input is nudged'."""
    def f(x):
        return x ** 3
    x = 3.0
    print(f"f(x) = x**3 at x = {x}: f = {f(x)}")
    print("exact slope 3*x**2 = 27.0")
    print("    h      forward (f(x+h)-f(x))/h   error      central (f(x+h)-f(x-h))/(2h)   error")
    rows = []
    for h in (1.0, 0.1, 0.01, 0.001):
        fwd = (f(x + h) - f(x)) / h
        cen = (f(x + h) - f(x - h)) / (2 * h)
        rows.append((h, fwd, cen))
        print(f"{h:>7}   {fwd:>12.6f}              {fwd - 27:>9.6f}   {cen:>12.6f}                   {cen - 27:>9.6f}")
    return {"rows": rows}


def item_chain():
    """The chain rule on a three-node graph: u = w*x, v = u + 1, L = v*v."""
    w, x = 3.0, 2.0

    def L_of(w, x):
        return (w * x + 1.0) ** 2
    u = w * x
    v = u + 1.0
    L = v * v
    print(f"forward:  w = {w}, x = {x}")
    print(f"  node 1  u = w * x = {w} * {x} = {u}")
    print(f"  node 2  v = u + 1 = {u} + 1 = {v}")
    print(f"  node 3  L = v * v = {v} * {v} = {L}")
    dv = 2 * v
    du = dv * 1.0
    dw = du * x
    dx = du * w
    print("backward (each line: gradient arriving  *  local slope):")
    print(f"  dL/dv = 2 * v            = 2 * {v} = {dv}")
    print(f"  dL/du = dL/dv * dv/du    = {dv} * 1.0 = {du}")
    print(f"  dL/dw = dL/du * du/dw    = {du} * x = {du} * {x} = {dw}")
    print(f"  dL/dx = dL/du * du/dx    = {du} * w = {du} * {w} = {dx}")
    h = 1e-5
    nw = (L_of(w + h, x) - L_of(w - h, x)) / (2 * h)
    nx = (L_of(w, x + h) - L_of(w, x - h)) / (2 * h)
    print(f"referee (nudge by h = {h}):")
    print(f"  dL/dw by nudging = {nw:.6f}")
    print(f"  dL/dx by nudging = {nx:.6f}")
    print(f"  one concrete nudge: L(w = 3.01, x = 2) = {L_of(3.01, 2.0):.4f}; predicted {L} + 0.01 * {dw} = {L + 0.01 * dw:.4f}")
    return {"dw": dw, "dx": dx, "fd_dw": abs(nw - dw), "fd_dx": abs(nx - dx)}


def item_shapes():
    """The gradient of a scalar with respect to a tensor has the tensor's shape."""
    x = np.array([1.0, 2.0])
    W = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])

    def loss():
        y = x @ W
        return float((y * y).sum() / 2)
    show("W", W, 1)
    print(f"y = x @ W = {fmt(x @ W, 1)}    L = sum(y*y)/2 = {loss():.4f}")
    g = nudge_grad(loss, W)
    show("dL/dW by nudging each of the 6 entries once", g)
    analytic = np.outer(x, x @ W)
    show("dL/dW by the formula  outer(x, y)", analytic)
    print(f"shape of W {W.shape} == shape of dL/dW {g.shape}: {W.shape == g.shape}")
    return {"fd_shape": maxdiff(g, analytic), "same_shape": W.shape == g.shape}


def item_contract():
    """The Module contract: params, grads, named_parameters, zero_grad, n_params."""
    rng = np.random.default_rng(0)
    m = bp.Module()
    print("a bare Module:  params =", m.params, " grads =", m.grads)
    m.add_param("W", np.array([[1.0, 2.0], [3.0, 4.0]]))
    print("after add_param('W', 2x2):  params keys", list(m.params), " grads['W'] =", m.grads["W"].tolist())
    ff = bp.FeedForward(4, 8, rng)
    print("named_parameters() of FeedForward(d=4, d_ff=8):")
    for name, p, g in ff.named_parameters():
        print(f"  {name:<5s} param shape {str(p.shape):<7s} grad shape {str(g.shape):<7s} same object as ff.{name.split('.')[0]}.params: "
              f"{p is getattr(ff, name.split('.')[0]).params[name.split('.')[1]]}")
    print(f"n_params() = {ff.n_params()}   (4*8 + 8 + 8*4 + 4 = {4*8 + 8 + 8*4 + 4})")
    lin = bp.Linear(2, 2, rng)
    x = np.array([[1.0, 2.0]])
    dy = np.array([[1.0, 1.0]])
    lin.forward(x)
    lin.backward(dy)
    once = lin.grads["W"].copy()
    lin.backward(dy)
    twice = lin.grads["W"].copy()
    print("Linear: grads['W'] after one backward :", once.tolist())
    print("        grads['W'] after two backwards:", twice.tolist(), " (accumulated: backward ADDS)")
    lin.zero_grad()
    print("        grads['W'] after zero_grad()  :", lin.grads["W"].tolist())
    return {"names": [n for n, _, _ in ff.named_parameters()], "n_params": ff.n_params(),
            "accumulates": bool(np.allclose(twice, 2 * once)), "zeroed": bool((lin.grads["W"] == 0).all())}


def item_tiny():
    """The tiny model's numbers used in this lesson."""
    t = tiny()
    show("E   the tiny model's embedding table model.tgt_embed.lut.weight  (V=8 rows, D=4 columns)", t["E"])
    print("ids      =", t["ids"].tolist(), " (tgt_in: <bos>, 6, 7)   shape", t["ids"].shape, " (B=1, T=3)")
    print("targets  =", t["targets"].tolist(), " (tgt_out: 6, 7, <eos>) shape", t["targets"].shape)
    show("W1  encoder layer 0 FFN w_1.weight, transposed to (D=4, Dff=8)", t["W1"])
    show("b1  (Dff=8,)", t["b1"])
    show("W2  encoder layer 0 FFN w_2.weight, transposed to (Dff=8, D=4)", t["W2"])
    show("b2  (D=4,)", t["b2"])
    show("x = E[ids] + pe[:3]   the input this lesson feeds to Linear and FeedForward  (B=1, T=3, D=4)", t["x"])
    return t


def item_embedding():
    import torch
    t = tiny()
    E, ids = t["E"], t["ids"]
    emb = bp.Embedding(8, 4, np.random.default_rng(0))
    emb.params["W"][...] = E
    out = emb.forward(ids)
    print("forward: ids =", ids.tolist())
    show("out = W[ids]", out)
    print(f"out[0, 1] is row 6 of W: {np.array_equal(out[0, 1], E[6])}")
    ids_rep = np.array([[6, 7, 6]])
    dout = upstream((1, 3, 4)) + np.array([1.0, 2.0, 3.0])[None, :, None]
    print()
    print("backward with a repeated id: ids =", ids_rep.tolist())
    show("dout  (the gradient arriving from above)", dout, 1)
    emb.forward(ids_rep)
    emb.zero_grad()
    ret = emb.backward(dout)
    G = emb.grads["W"]
    show("grads['W'] after np.add.at(grads['W'], ids, dout)", G, 1)
    print(f"by hand, row 6 = dout[0,0] + dout[0,2] = {fmt(dout[0, 0], 1)} + {fmt(dout[0, 2], 1)} = {fmt(dout[0, 0] + dout[0, 2], 1)}")
    print(f"by hand, row 7 = dout[0,1]             = {fmt(dout[0, 1], 1)}")
    print("backward returned:", ret)
    wrong = np.zeros_like(E)
    wrong[ids_rep] += dout
    print()
    print("the wrong way:  wrong[ids] += dout")
    print(f"  row 6 = {fmt(wrong[6], 1)}   <- only dout[0,2]; dout[0,0] was lost")
    print(f"  row 7 = {fmt(wrong[7], 1)}")
    print(f"  largest error against np.add.at: {maxdiff(wrong, G):.1f}")
    R = dout

    def loss():
        return float((emb.forward(ids_rep) * R).sum())
    num = nudge_grad(loss, emb.params["W"])
    print()
    r = {}
    r["fd_embedding_dW"] = verdict("np.add.at  vs nudging every entry of W", maxdiff(G, num), FD_TOL)
    r["wrong_vs_fd"] = maxdiff(wrong, num)
    print(f"{'+=         vs nudging every entry of W':<46s} below {FD_TOL:g}: {r['wrong_vs_fd'] < FD_TOL}")
    Et = torch.tensor(E, requires_grad=True)
    (Et[torch.tensor(ids_rep)] * torch.tensor(R)).sum().backward()
    r["torch_embedding_dW"] = verdict("np.add.at  vs torch autograd", maxdiff(G, Et.grad.numpy()), TORCH_TOL)
    r.update(G=G, wrong=wrong, dout=dout, ret=ret)
    return r


def item_posenc():
    import torch
    t = tiny()
    table = bp.sinusoidal_table(16, 4)
    show("sinusoidal_table(16, 4)[:3]   (rows = positions 0, 1, 2; columns = sin, cos, sin, cos)", table[:3], 6)
    print("table entries and hand results rounded to 6 decimal places:")
    print(f"by hand: pe[1, 0] = sin(1 / 10000**(0/4)) = sin(1)    ≈ {np.sin(1.0):.6f}")
    print(f"         pe[1, 1] = cos(1 / 10000**(0/4)) = cos(1)    ≈ {np.cos(1.0):.6f}")
    print(f"         pe[1, 2] = sin(1 / 10000**(2/4)) = sin(0.01) ≈ {np.sin(0.01):.6f}")
    print(f"         pe[2, 3] = cos(2 / 10000**(2/4)) = cos(0.02) ≈ {np.cos(0.02):.6f}")
    tm = t["model"].pos_enc.pe[0, :16].double().numpy()
    print(f"largest difference from the tiny PyTorch model's buffer (float32): {maxdiff(table, tm):.1e}")
    spe = bp.SinusoidalPositionalEncoding(16, 4)
    emb_out = t["E"][t["ids"]]
    y = spe.forward(emb_out)
    print()
    print(f"forward: y = x + pe[:3][None]; x shape {emb_out.shape}, pe[:3][None] shape {spe.pe[:3][None].shape}, y shape {y.shape}")
    print(f"  y[0,1] = x[0,1] + pe[1] ≈ {fmt(emb_out[0, 1])} + {fmt(table[1])} ≈ {fmt(y[0, 1])}  (4 decimal places)")
    dout = upstream((1, 3, 4))
    back = spe.backward(dout)
    print(f"backward returns dout itself: {back is dout};  named_parameters() is empty: {list(spe.named_parameters()) == []}")
    r = {}
    xx = emb_out.copy()
    num = nudge_grad(lambda: float((spe.forward(xx) * dout).sum()), xx)
    r["fd_sinusoidal_dx"] = verdict("sinusoidal dx vs nudging x", maxdiff(back, num), FD_TOL)

    lpe = bp.LearnedPositionalEncoding(5, 4, np.random.default_rng(0))
    x2 = np.stack([emb_out[0], 2 * emb_out[0]])                    # (B=2, T=3, D=4)
    d2 = np.stack([upstream((3, 4)), np.ones((3, 4))])             # (B=2, T=3, D=4)
    lpe.forward(x2)
    lpe.zero_grad()
    dx = lpe.backward(d2)
    print()
    print(f"learned variant: table W shape {lpe.params['W'].shape}, batch of B=2 sequences, T=3")
    show("dout[0]", d2[0], 1)
    show("dout[1]", d2[1], 1)
    show("grads['W'] = dout summed over the batch axis, rows 0..2; rows 3, 4 were not used", lpe.grads["W"], 1)
    print(f"by hand, row 0 = dout[0,0] + dout[1,0] = {fmt(d2[0, 0], 1)} + {fmt(d2[1, 0], 1)} = {fmt(d2[0, 0] + d2[1, 0], 1)}")
    numW = nudge_grad(lambda: float((lpe.forward(x2) * d2).sum()), lpe.params["W"])
    numx = nudge_grad(lambda: float((lpe.forward(x2) * d2).sum()), x2)
    r["fd_learned_dW"] = verdict("learned dW vs nudging W", maxdiff(lpe.grads["W"], numW), FD_TOL)
    r["fd_learned_dx"] = verdict("learned dx vs nudging x", maxdiff(dx, numx), FD_TOL)
    Wt = torch.tensor(lpe.params["W"], requires_grad=True)
    xt = torch.tensor(x2, requires_grad=True)
    ((xt + Wt[:3][None]) * torch.tensor(d2)).sum().backward()
    r["torch_learned_dW"] = verdict("learned dW vs torch autograd", maxdiff(lpe.grads["W"], Wt.grad.numpy()), TORCH_TOL)
    r["torch_learned_dx"] = verdict("learned dx vs torch autograd", maxdiff(dx, xt.grad.numpy()), TORCH_TOL)
    r.update(table=table, passthrough=back is dout, gradW=lpe.grads["W"].copy(), d2=d2)
    return r


def item_linear_hand():
    """Chapter 15's 2x2 example, every entry written out."""
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    W = np.array([[1.0, 0.0], [2.0, 1.0]])
    b = np.array([0.0, 1.0])
    dY = np.array([[1.0, 0.0], [0.0, 1.0]])
    lin = bp.Linear(2, 2, np.random.default_rng(0))
    lin.params["W"][...] = W
    lin.params["b"][...] = b
    Y = lin.forward(X)
    print("X =", X.tolist(), "  W =", W.tolist(), "  b =", b.tolist())
    for n in range(2):
        for j in range(2):
            print(f"  y[{n},{j}] = x[{n},0]*W[0,{j}] + x[{n},1]*W[1,{j}] + b[{j}] = "
                  f"{X[n, 0]:g}*{W[0, j]:g} + {X[n, 1]:g}*{W[1, j]:g} + {b[j]:g} = {Y[n, j]:g}")
    print("Y =", Y.tolist())
    print("dY (given) =", dY.tolist())
    dX = lin.backward(dY)
    for i in range(2):
        for j in range(2):
            print(f"  dW[{i},{j}] = x[0,{i}]*dY[0,{j}] + x[1,{i}]*dY[1,{j}] = "
                  f"{X[0, i]:g}*{dY[0, j]:g} + {X[1, i]:g}*{dY[1, j]:g} = {lin.grads['W'][i, j]:g}")
    for j in range(2):
        print(f"  db[{j}]   = dY[0,{j}] + dY[1,{j}] = {dY[0, j]:g} + {dY[1, j]:g} = {lin.grads['b'][j]:g}")
    for n in range(2):
        for i in range(2):
            print(f"  dX[{n},{i}] = dY[{n},0]*W[{i},0] + dY[{n},1]*W[{i},1] = "
                  f"{dY[n, 0]:g}*{W[i, 0]:g} + {dY[n, 1]:g}*{W[i, 1]:g} = {dX[n, i]:g}")
    print("dW =", lin.grads["W"].tolist(), " db =", lin.grads["b"].tolist(), " dX =", dX.tolist())
    return {"dW": lin.grads["W"].copy(), "db": lin.grads["b"].copy(), "dX": dX, "Y": Y}


def _tiny_linear(t):
    lin = bp.Linear(4, 8, np.random.default_rng(0))
    lin.params["W"][...] = t["W1"]
    lin.params["b"][...] = t["b1"]
    return lin


def item_linear():
    import torch
    t = tiny()
    x, W, b = t["x"], t["W1"], t["b1"]
    lin = _tiny_linear(t)
    y = lin.forward(x)
    print("displayed tensor entries and hand sums rounded to 4 decimal places; code uses full precision")
    print(f"forward: x {x.shape} @ W {W.shape} + b {b.shape} -> y {y.shape}")
    show("y", y)
    terms = " + ".join(f"({x[0, 0, i]:.4f})({W[i, 0]:.4f})" for i in range(4))
    hand_y = sum(x[0, 0, i] * W[i, 0] for i in range(4)) + b[0]
    print(f"by hand, y[0,0,0] = sum_i x[0,0,i] W[i,0] + b[0]\n  ≈ {terms} + ({b[0]:.4f})\n  ≈ {hand_y:.4f}   (code: {y[0, 0, 0]:.4f})")
    R = upstream((1, 3, 8))
    show("dy  (the gradient arriving from above; we choose it)", R, 1)
    lin.zero_grad()
    dx = lin.backward(R)
    dW, db = lin.grads["W"], lin.grads["b"]
    show("grads['W'] = X.T @ dY", dW)
    terms = " + ".join(f"({x[0, n, 0]:.4f})({R[0, n, 0]:.1f})" for n in range(3))
    hand_dW = sum(x[0, n, 0] * R[0, n, 0] for n in range(3))
    print(f"by hand, dW[0,0] = sum_n x[n,0] dy[n,0] ≈ {terms} ≈ {hand_dW:.4f}   (code: {dW[0, 0]:.4f})")
    show("grads['b'] = dY.sum(axis=0)", db, 1)
    print(f"by hand, db[0] = dy[0,0] + dy[1,0] + dy[2,0] = {R[0, 0, 0]:.1f} + {R[0, 1, 0]:.1f} + {R[0, 2, 0]:.1f} = {R[0, :, 0].sum():.1f}")
    show("dx = dy @ W.T", dx)
    terms = " + ".join(f"({R[0, 0, j]:.1f})({W[0, j]:.4f})" for j in range(8))
    hand_dx = sum(R[0, 0, j] * W[0, j] for j in range(8))
    print(f"by hand, dx[0,0,0] = sum_j dy[0,0,j] W[0,j]\n  ≈ {terms}\n  ≈ {hand_dx:.4f}   (code: {dx[0, 0, 0]:.4f})")

    def loss():
        return float((lin.forward(x) * R).sum())
    r = {"hand_y": abs(hand_y - y[0, 0, 0]), "hand_dW": abs(hand_dW - dW[0, 0]), "hand_dx": abs(hand_dx - dx[0, 0, 0])}
    print()
    r["fd_linear_dW"] = verdict("dW vs nudging every entry of W", maxdiff(dW, nudge_grad(loss, lin.params["W"])), FD_TOL)
    r["fd_linear_db"] = verdict("db vs nudging every entry of b", maxdiff(db, nudge_grad(loss, lin.params["b"])), FD_TOL)
    r["fd_linear_dx"] = verdict("dx vs nudging every entry of x", maxdiff(dx, nudge_grad(loss, x)), FD_TOL)
    Wt = torch.tensor(W, requires_grad=True)
    bt = torch.tensor(b, requires_grad=True)
    xt = torch.tensor(x, requires_grad=True)
    ((xt @ Wt + bt) * torch.tensor(R)).sum().backward()
    r["torch_linear_dW"] = verdict("dW vs torch autograd", maxdiff(dW, Wt.grad.numpy()), TORCH_TOL)
    r["torch_linear_db"] = verdict("db vs torch autograd", maxdiff(db, bt.grad.numpy()), TORCH_TOL)
    r["torch_linear_dx"] = verdict("dx vs torch autograd", maxdiff(dx, xt.grad.numpy()), TORCH_TOL)
    return r


def item_linear_mistakes():
    """Two real mistakes on Linear.backward and what each produces."""
    t = tiny()
    x, W = t["x"], t["W1"]
    R = upstream((1, 3, 8))
    print("mistake 1: forget the transpose,  dy @ W  instead of  dy @ W.T")
    try:
        R @ W
    except ValueError as e:
        print("  ValueError:", e)
    print("mistake 2: forget that the bias was added to every row,  db = dY[0]  instead of  dY.sum(axis=0)")
    dY = R.reshape(-1, 8)
    print("  wrong db =", fmt(dY[0], 1))
    print("  right db =", fmt(dY.sum(axis=0), 1))
    lin = _tiny_linear(t)
    num = nudge_grad(lambda: float((lin.forward(x) * R).sum()), lin.params["b"])
    print(f"  wrong db vs nudging b: largest difference {maxdiff(dY[0], num):.1f}  (the referee catches it)")
    print("mistake 3: call backward twice without zero_grad() between")
    lin.zero_grad()
    lin.forward(x)
    lin.backward(R)
    once = lin.grads["b"].copy()
    lin.backward(R)
    print("  grads['b'] after one call :", fmt(once, 1))
    print("  grads['b'] after two calls:", fmt(lin.grads["b"], 1), " (twice as large: by design, so call zero_grad() each step)")
    return {"wrong_db": maxdiff(dY[0], num), "doubles": bool(np.allclose(lin.grads["b"], 2 * once))}


def item_relu():
    import torch
    t = tiny()
    lin = _tiny_linear(t)
    h = lin.forward(t["x"])                                         # (1, 3, 8)
    relu = bp.ReLU()
    out = relu.forward(h)
    show("x  (the output of the tiny Linear: 3 positions, 8 hidden units)", h)
    print("mask = x > 0")
    print(relu.mask.astype(int)[0])
    show("out = x * mask", out)
    R = upstream((1, 3, 8))
    back = relu.backward(R)
    show("dy", R, 1)
    show("dx = dy * mask", back, 1)
    print(f"entries let through: {int(relu.mask.sum())} of {relu.mask.size};  smallest |x| = {np.abs(h).min():.4f} (far from the kink at 0)")
    r = {}
    hh = h.copy()
    num = nudge_grad(lambda: float((relu.forward(hh) * R).sum()), hh)
    relu.forward(h)
    r["fd_relu_dx"] = verdict("dx vs nudging every entry of x", maxdiff(back, num), FD_TOL)
    ht = torch.tensor(h, requires_grad=True)
    (torch.relu(ht) * torch.tensor(R)).sum().backward()
    r["torch_relu_dx"] = verdict("dx vs torch autograd", maxdiff(back, ht.grad.numpy()), TORCH_TOL)
    z = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    torch.relu(z).sum().backward()
    r0 = bp.ReLU()
    r0.forward(np.zeros(1))
    print(f"at exactly x = 0: this file's slope = {float(r0.backward(np.ones(1))[0])}, torch.relu's slope = {float(z.grad[0])}")
    r.update(mask=relu.mask.copy(), n_on=int(relu.mask.sum()), at_zero=(float(r0.backward(np.ones(1))[0]), float(z.grad[0])))
    return r


def item_ffn():
    import torch
    t = tiny()
    ff = tiny_ffn(t)
    x = t["x"].copy()
    y = ff.forward(x)
    show("y = FeedForward.forward(x)", y)
    tmod = copy.deepcopy(t["model"].encoder.layers[0].ffn).double()
    xt = torch.tensor(x, requires_grad=True)
    yt = tmod(xt)
    print(f"largest difference from the tiny PyTorch model's own FFN module on the same x: below {TORCH_TOL:g}: "
          f"{maxdiff(y, yt.detach().numpy()) < TORCH_TOL}")
    R = upstream((1, 3, 4))
    show("dy", R, 1)
    print("backward, one piece at a time (the order is the reverse of forward):")
    ff.zero_grad()
    d3 = ff.w2.backward(R)
    print(f"  d_relu_out = w2.backward(dy)          shape {d3.shape}   also stored grads of w2.W {ff.w2.grads['W'].shape}, w2.b {ff.w2.grads['b'].shape}")
    d2 = ff.relu.backward(d3)
    print(f"  d_w1_out   = relu.backward(d_relu_out) shape {d2.shape}   zeroed {int((d2 == 0).sum() - (d3 == 0).sum())} more entries")
    d1 = ff.w1.backward(d2)
    print(f"  dx         = w1.backward(d_w1_out)     shape {d1.shape}   also stored grads of w1.W {ff.w1.grads['W'].shape}, w1.b {ff.w1.grads['b'].shape}")
    pieces = {n: g.copy() for n, _, g in ff.named_parameters()}
    ff.zero_grad()
    ff.forward(x)
    dx = ff.backward(R)
    print(f"the one-line backward gives the same dx: {np.array_equal(dx, d1)}; the same parameter gradients: "
          f"{all(np.array_equal(pieces[n], g) for n, _, g in ff.named_parameters())}")
    show("dx", dx)
    dead = ~ff.relu.mask.reshape(-1, 8).any(axis=0)
    print(f"hidden units that are off at all 3 positions: {np.flatnonzero(dead).tolist()};  "
          f"their columns of w1.W get gradient exactly 0: {bool((ff.w1.grads['W'][:, dead] == 0).all())}")

    def loss():
        return float((ff.forward(x) * R).sum())
    r = {"forward_vs_torch_module": maxdiff(y, yt.detach().numpy())}
    grads = {n: g.copy() for n, _, g in ff.named_parameters()}
    print()
    for n, p, _ in ff.named_parameters():
        r[f"fd_ffn_{n}"] = verdict(f"d {n} vs nudging", maxdiff(grads[n], nudge_grad(loss, p)), FD_TOL)
    r["fd_ffn_dx"] = verdict("dx vs nudging", maxdiff(dx, nudge_grad(loss, x)), FD_TOL)
    (yt * torch.tensor(R)).sum().backward()
    tg = {"w1.W": tmod.w_1.weight.grad.numpy().T, "w1.b": tmod.w_1.bias.grad.numpy(),
          "w2.W": tmod.w_2.weight.grad.numpy().T, "w2.b": tmod.w_2.bias.grad.numpy()}
    for n in grads:
        r[f"torch_ffn_{n}"] = verdict(f"d {n} vs torch autograd (the model's FFN)", maxdiff(grads[n], tg[n]), TORCH_TOL)
    r["torch_ffn_dx"] = verdict("dx vs torch autograd (the model's FFN)", maxdiff(dx, xt.grad.numpy()), TORCH_TOL)
    r["pieces_equal"] = bool(np.array_equal(dx, d1))
    r["dead_zero"] = bool((ff.w1.grads["W"][:, dead] == 0).all())
    return r


def item_logsoftmax():
    """-log softmax for one position: the correct class and a wrong class, separately."""
    z = np.array([2.0, 1.0, 0.0])
    c = 0
    e = np.exp(z)
    p = e / e.sum()
    print("probabilities, losses and slopes rounded to 4 decimal places; code uses full precision")
    print("logits z =", z.tolist(), "  correct class c =", c)
    print(f"exp(z) = {fmt(e)}   sum = {e.sum():.4f}")
    print(f"p = exp(z) / sum = {fmt(p)}")
    print(f"loss = -log p[c] ≈ -log({p[c]:.4f}) ≈ {-np.log(p[c]):.4f}")
    print(f"     = -z[c] + log(sum) ≈ -{z[c]} + {np.log(e.sum()):.4f} ≈ {-z[c] + np.log(e.sum()):.4f}")

    def loss(zz):
        return float(-zz[c] + np.log(np.exp(zz).sum()))
    h = 1e-5
    num = np.zeros(3)
    for k in range(3):
        up, dn = z.copy(), z.copy()
        up[k] += h
        dn[k] -= h
        num[k] = (loss(up) - loss(dn)) / (2 * h)
    print(f"correct class: d loss / d z[0] = p[0] - 1 ≈ {p[0]:.4f} - 1 ≈ {p[0] - 1:.4f}    by nudging: {num[0]:.4f}")
    print(f"wrong class:   d loss / d z[1] = p[1]     ≈ {p[1]:.4f}                  by nudging: {num[1]:.4f}")
    print(f"wrong class:   d loss / d z[2] = p[2]     ≈ {p[2]:.4f}                  by nudging: {num[2]:.4f}")
    y = np.eye(3)[c]
    print(f"combined:      d loss / d z = p - y ≈ {fmt(p)} - {fmt(y, 0)} ≈ {fmt(p - y)}")
    print(f"the three entries sum to {abs((p - y).sum()):.4f}")
    return {"fd_logsoftmax": maxdiff(num, p - y), "p": p}


def _tiny_logits(t):
    ff = tiny_ffn(t)
    return ff.forward(t["x"]) @ t["E"].T                               # (1, 3, 8)


def item_xent():
    import torch
    import torch.nn.functional as F
    r = {}
    ce = bp.SoftmaxCrossEntropy(ignore_index=-1)
    print("probabilities, losses and gradients rounded to 4 decimal places; code uses full precision")
    logits = np.array([[[2.0, 1.0, 0.0], [0.0, 0.0, 0.0]]])
    targets = np.array([[0, -1]])
    loss = ce.forward(logits, targets)
    print("Chapter 15's example: logits", logits.tolist(), " targets", targets.tolist(), " ignore_index = -1")
    print(f"  counted = {ce.counted.tolist()}  safe_t = {ce.safe_t.tolist()}  n_counted = {ce.n_counted}  loss = {loss:.4f}")
    show("  dlogits", ce.backward())
    r["ch15_loss"] = loss

    t = tiny()
    logits = _tiny_logits(t)
    targets = t["targets"]
    print()
    print("the tiny model's numbers: logits = FeedForward(x) @ E.T  (B=1, T=3, V=8), targets =", targets.tolist())
    show("logits", logits)
    loss = ce.forward(logits, targets)
    show("p = softmax(logits), one row per position; each row sums to 1", ce.p)
    picks = ce.p[np.arange(3), ce.safe_t]
    nll = -np.log(picks)
    print(f"p[n, target[n]] = {fmt(picks)}   -log of each = {fmt(nll)}")
    print(f"loss ≈ ({nll[0]:.4f} + {nll[1]:.4f} + {nll[2]:.4f}) / 3 ≈ {nll.sum() / 3:.4f}   (code: {loss:.4f})")
    d = ce.backward()
    show("dlogits = (p - onehot(target)) / 3", d)
    print(f"by hand, dlogits[0,0,6] = (p[0,6] - 1) / 3 ≈ ({ce.p[0, 6]:.4f} - 1) / 3 ≈ {(ce.p[0, 6] - 1) / 3:.4f}")
    print(f"by hand, dlogits[0,0,0] = p[0,0] / 3       ≈ {ce.p[0, 0]:.4f} / 3 ≈ {ce.p[0, 0] / 3:.4f}")
    print(f"each row of dlogits sums to 0: {bool(np.allclose(d.sum(axis=-1), 0))}")
    r["hand_loss"] = abs(nll.sum() / 3 - loss)
    r["hand_d"] = abs((ce.p[0, 6] - 1) / 3 - d[0, 0, 6])
    lg = logits.copy()
    num = nudge_grad(lambda: ce.forward(lg, targets), lg)
    ce.forward(logits, targets)
    print()
    r["fd_xent_all"] = verdict("dlogits vs nudging, all 3 counted", maxdiff(d, num), FD_TOL)
    lt = torch.tensor(logits, requires_grad=True)
    tl = F.cross_entropy(lt.reshape(-1, 8), torch.tensor(targets).reshape(-1), ignore_index=-1)
    tl.backward()
    r["torch_xent_loss"] = verdict("loss    vs torch F.cross_entropy", abs(tl.item() - loss), TORCH_TOL)
    r["torch_xent_all"] = verdict("dlogits vs torch autograd", maxdiff(d, lt.grad.numpy()), TORCH_TOL)

    targets2 = np.array([[6, -1, 2]])
    loss2 = ce.forward(logits, targets2)
    d2 = ce.backward()
    print()
    print("now ignore the middle position: targets =", targets2.tolist())
    print(f"  counted = {ce.counted.tolist()}  safe_t = {ce.safe_t.tolist()}  n_counted = {ce.n_counted}")
    print(f"  loss ≈ ({nll[0]:.4f} + {nll[2]:.4f}) / 2 ≈ {(nll[0] + nll[2]) / 2:.4f}   (code: {loss2:.4f})")
    show("  dlogits (middle row is all zeros; the other rows are divided by 2, not 3)", d2)
    num2 = nudge_grad(lambda: ce.forward(lg, targets2), lg)
    ce.forward(logits, targets2)
    r["fd_xent_ignore"] = verdict("dlogits vs nudging, one ignored", maxdiff(d2, num2), FD_TOL)
    lt = torch.tensor(logits, requires_grad=True)
    tl = F.cross_entropy(lt.reshape(-1, 8), torch.tensor(targets2).reshape(-1), ignore_index=-1)
    tl.backward()
    r["torch_xent_loss_ignore"] = verdict("loss    vs torch, one ignored", abs(tl.item() - loss2), TORCH_TOL)
    r["torch_xent_ignore"] = verdict("dlogits vs torch autograd, one ignored", maxdiff(d2, lt.grad.numpy()), TORCH_TOL)
    r["middle_zero"] = bool((d2[0, 1] == 0).all())
    r["loss2"] = loss2
    r["hand_loss2"] = abs((nll[0] + nll[2]) / 2 - loss2)
    return r


def item_xent_edges():
    """Why max(..., 1) and why safe_t: run the edge cases for real."""
    import torch
    import torch.nn.functional as F
    t = tiny()
    logits = _tiny_logits(t)
    ce = bp.SoftmaxCrossEntropy(ignore_index=-1)
    allig = np.array([[-1, -1, -1]])
    loss = ce.forward(logits, allig)
    print("every position ignored: targets =", allig.tolist())
    print(f"  this file : n_counted = max(0, 1) = {ce.n_counted}, loss = {loss}, largest |dlogits| = {np.abs(ce.backward()).max()}")
    tl = F.cross_entropy(torch.tensor(logits).reshape(-1, 8), torch.tensor(allig).reshape(-1), ignore_index=-1)
    print(f"  PyTorch   : loss = {tl.item()}   (0 / 0)")
    tz = torch.tensor(logits).reshape(-1, 8).requires_grad_(True)
    F.cross_entropy(tz, torch.tensor(allig).reshape(-1), ignore_index=-1).backward()
    t_grad_nan = bool(torch.isnan(tz.grad).any())
    print(f"  PyTorch   : gradient has nan: {t_grad_nan}, largest |gradient| = {tz.grad.abs().max().item()}")
    print("why safe_t exists: index p with the raw targets when ignore_index = 11 and V = 8")
    p = ce.p
    raw = np.array([6, 11, 2])
    try:
        p[np.arange(3), raw]
    except IndexError as e:
        print("  IndexError:", e)
    safe = np.where(raw != 11, raw, 0)
    print(f"  np.where(counted, t, 0) = {safe.tolist()} -> p[np.arange(3), safe_t] = {fmt(p[np.arange(3), safe])}  (no error; the 0 is a placeholder)")
    print("this file's own ignore values are legal columns: index p with the RAW targets, then compare with safe_t")
    raw_same = {}
    for ignore, lg in ((-1, logits), (11, np.random.default_rng(0).normal(size=(1, 3, 12)))):
        targets = np.array([[6, ignore, 2]])
        ce_i = bp.SoftmaxCrossEntropy(ignore_index=ignore)
        loss_safe, grad_safe = ce_i.forward(lg, targets), ce_i.backward()
        # the same two formulas (lines 368-377) with t in place of safe_t
        V = lg.shape[-1]
        t_raw, counted = targets.reshape(-1), targets.reshape(-1) != ignore
        p_raw = bp.Softmax().forward(lg.reshape(-1, V))
        n = max(int(counted.sum()), 1)
        shifted = lg.reshape(-1, V) - lg.reshape(-1, V).max(axis=-1, keepdims=True)
        nll_raw = -shifted[np.arange(3), t_raw] + np.log(np.exp(shifted).sum(-1))
        loss_raw = nll_raw[counted].sum() / n
        grad_raw = p_raw.copy()
        grad_raw[np.arange(3), t_raw] -= 1.0
        grad_raw = (grad_raw * counted[:, None] / n).reshape(lg.shape)
        same = bool(loss_raw == loss_safe and np.array_equal(grad_raw, grad_safe))
        raw_same[ignore] = same
        print(f"  ignore_index = {ignore:>2}, V = {V:>2}, targets = {targets.tolist()}: no error;"
              f" loss and gradient equal to the safe_t version: {same}")
    extreme = np.array([[[0.0, -1000.0]]])                       # (B=1, T=1, V=2)
    ce_extreme = bp.SoftmaxCrossEntropy()
    actual = ce_extreme.forward(extreme, np.array([[1]]))
    with np.errstate(divide="ignore"):
        unstable = -np.log(ce_extreme.p[0, 1])                 # deliberately unsafe route
    shifted = extreme - extreme.max(axis=-1, keepdims=True)       # (1, 1, 2)
    stable = -shifted[0, 0, 1] + np.log(np.exp(shifted).sum(axis=-1))[0, 0]
    torch_loss = F.cross_entropy(torch.tensor(extreme).reshape(-1, 2), torch.tensor([1])).item()
    print("underflow case: logits =", extreme.tolist(), "target = [[1]]")
    print(f"  explicit softmax target probability = {ce_extreme.p[0, 1]}; -log probability = {unstable}")
    print(f"  shifted log-sum-exp loss = {stable}; torch F.cross_entropy = {torch_loss}")
    print(f"  shared class loss = {actual}; dlogits = {ce_extreme.backward().tolist()}")
    return {"all_ignored_loss": float(loss), "torch_all_ignored_nan": bool(np.isnan(tl.item())),
            "torch_all_ignored_grad_nan": t_grad_nan, "torch_all_ignored_grad_max": float(tz.grad.abs().max()),
            "raw_targets_same": raw_same, "underflow_loss": float(unstable),
            "stable_extreme_loss": float(stable), "shared_extreme_loss": float(actual)}


def _adam_problem():
    lin = bp.Linear(2, 2, np.random.default_rng(0))
    lin.params["W"][...] = np.array([[0.5, -0.3], [0.2, 0.8]])
    lin.params["b"][...] = np.array([0.1, -0.1])
    x = np.array([[1.0, 2.0], [3.0, -1.0]])
    target = np.array([[1.0, 0.0], [0.0, 1.0]])
    return lin, x, target


def item_adam():
    import torch
    lin, x, target = _adam_problem()
    lr, betas, eps = 1e-3, (0.9, 0.98), 1e-9
    print("X =", x.tolist(), "  initial W =", lin.params["W"].tolist(), "  initial b =", lin.params["b"].tolist())
    print("target =", target.tolist(), "; loss = 0.5 * sum((Y - target)**2), not a mean")
    initial_y = lin.forward(x)
    initial_dy = initial_y - target
    print("initial Y (rounded to 1 decimal place) =", fmt(initial_y, 1))
    print("initial dy = Y - target (rounded to 1 decimal place) =", fmt(initial_dy, 1))
    squared_terms = " + ".join(f"({value:.1f})**2" for value in initial_dy.flat)
    gradient_terms = " + ".join(f"({x[n, 0]:.1f})*({initial_dy[n, 0]:.1f})" for n in range(len(x)))
    print(f"initial loss ≈ 0.5 * ({squared_terms}) ≈ {0.5 * (initial_dy**2).sum():.2f}")
    print(f"initial dW[0,0] = sum_n X[n,0] * dy[n,0] ≈ {gradient_terms} ≈ {(x.T @ initial_dy)[0, 0]:.1f}")
    opt = bp.Adam(lin, lr=lr, betas=betas, eps=eps)
    print(f"Adam(model, lr={lr}, betas={betas}, eps={eps});  state keys: m {list(opt.m)}, v {list(opt.v)}, t = {opt.t}")
    Wt = torch.tensor(lin.params["W"].copy(), requires_grad=True)
    bt = torch.tensor(lin.params["b"].copy(), requires_grad=True)
    topt = torch.optim.Adam([Wt, bt], lr=lr, betas=betas, eps=eps)
    xt, tt = torch.tensor(x), torch.tensor(target)
    worst = 0.0
    print("step  loss          W[0,0] NumPy Adam     W[0,0] torch.optim.Adam   all parameters agree")
    first = None
    for step in range(1, 6):
        y = lin.forward(x)
        loss = 0.5 * float(((y - target) ** 2).sum())
        lin.zero_grad()
        lin.backward(y - target)
        if step == 1:
            first = dict(g=float(lin.grads["W"][0, 0]), w=float(lin.params["W"][0, 0]))
        opt.step()
        topt.zero_grad()
        (0.5 * ((xt @ Wt + bt - tt) ** 2).sum()).backward()
        topt.step()
        d = max(maxdiff(lin.params["W"], Wt.detach().numpy()), maxdiff(lin.params["b"], bt.detach().numpy()))
        worst = max(worst, d)
        extra = f"  (largest difference {d:.1e})" if EXACT else ""
        print(f"{step:>4d}  {loss:.10f}  {lin.params['W'][0, 0]:.12f}        {Wt[0, 0].item():.12f}            below {TORCH_TOL:g}: {d < TORCH_TOL}{extra}")
    g, w = first["g"], first["w"]
    b1, b2 = betas
    m = (1 - b1) * g
    v = (1 - b2) * g * g
    m_hat = m / (1 - b1)
    v_hat = v / (1 - b2)
    new = w - lr * m_hat / (np.sqrt(v_hat) + eps)
    print("step 1 by hand for W[0,0]:")
    print(f"  g     = {g:.6f}")
    print(f"  m     = 0.9 * 0 + (1 - 0.9) * g          = {m:.6f}")
    print(f"  v     = 0.98 * 0 + (1 - 0.98) * g * g    = {v:.6f}")
    print(f"  m_hat = m / (1 - 0.9**1)                 = {m_hat:.6f}   (= g)")
    print(f"  v_hat = v / (1 - 0.98**1)                = {v_hat:.6f}   (= g*g)")
    print(f"  W[0,0] <- {w} - {lr} * {m_hat:.6f} / (sqrt({v_hat:.6f}) + 1e-9) ≈ {new:.12f}  (12 decimal places)")
    print(f"  first-step move: lr * |g| / (|g| + eps), approximately lr = {lr} when |g| is much larger than eps")
    lin2, _, _ = _adam_problem()
    y = lin2.forward(x)
    lin2.zero_grad()
    lin2.backward(y - target)
    bp.Adam(lin2, lr=lr, betas=betas, eps=eps).step()
    return {"torch_adam_5_steps": worst, "hand_step1": abs(new - float(lin2.params["W"][0, 0])), "t": opt.t}


def item_hsweep():
    """The Do block's experiment: how the size of the nudge h changes the referee's error."""
    t = tiny()
    lin = _tiny_linear(t)
    x = t["x"]
    print("Linear dW on the tiny numbers: largest |formula - nudge| for 5 random upstream gradients (seeds 0..4)")
    print("      h    smallest     largest")
    table = []
    for h in (1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 1e-11):
        errs = []
        for seed in range(5):
            R = np.random.default_rng(seed).normal(size=(1, 3, 8))
            # a curved loss, so that the nudge has a truncation error to show
            def loss():
                y = lin.forward(x)
                return float((np.tanh(y) * R).sum())
            y = lin.forward(x)
            lin.zero_grad()
            lin.backward((1 - np.tanh(y) ** 2) * R)
            analytic = lin.grads["W"].copy()
            errs.append(maxdiff(analytic, nudge_grad(loss, lin.params["W"], h=h)))
        table.append((h, min(errs), max(errs)))
        print(f"{h:>7.0e}   {min(errs):.1e}     {max(errs):.1e}")
    best = min(table, key=lambda r: r[2])[0]
    print(f"the h with the smallest worst-case error: {best:.0e}")
    return {"table": table, "best": best}


def item_float32():
    """Section 8.5: the referee run in 64-bit and in 32-bit arithmetic, h = 1e-5, on the Linear layer's dW."""
    t = tiny()
    x, W, b = t["x"].reshape(3, 4), t["W1"], t["b1"]
    R = upstream((1, 3, 8)).reshape(3, 8)
    formula = x.T @ R                                   # dW = X.T @ dY, computed in 64-bit
    h = 1e-5
    print(f"loss = sum((x @ W + b) * dy);  dW = x.T @ dy;  largest |dW| entry = {np.abs(formula).max():.2f};  h = {h:g}")
    r = {}
    for dt in (np.float64, np.float32):
        Wd, xd, bd, Rd = W.astype(dt), x.astype(dt), b.astype(dt), R.astype(dt)
        nudged = np.zeros(W.shape)
        for idx in np.ndindex(W.shape):
            old = Wd[idx]
            Wd[idx] = old + dt(h)
            up = ((xd @ Wd + bd) * Rd).sum(dtype=dt)
            Wd[idx] = old - dt(h)
            down = ((xd @ Wd + bd) * Rd).sum(dtype=dt)
            Wd[idx] = old
            nudged[idx] = (up - down) / dt(2 * h)
        r[dt.__name__] = maxdiff(nudged, formula)
        print(f"  referee in {dt.__name__}: largest |nudged - formula| = {r[dt.__name__]:.1e}")
    return r


ITEMS = {
    "nudge": item_nudge,
    "chain": item_chain,
    "shapes": item_shapes,
    "contract": item_contract,
    "tiny": item_tiny,
    "embedding": item_embedding,
    "posenc": item_posenc,
    "linear_hand": item_linear_hand,
    "linear": item_linear,
    "linear_mistakes": item_linear_mistakes,
    "relu": item_relu,
    "ffn": item_ffn,
    "logsoftmax": item_logsoftmax,
    "xent": item_xent,
    "xent_edges": item_xent_edges,
    "adam": item_adam,
    "hsweep": item_hsweep,
    "float32": item_float32,
}


def check_reader_file(path) -> list[str]:
    """The Build block's done-when: problems with the reader's own linear_backward (empty = pass)."""
    path = Path(path)
    if not path.is_file():
        return [f"{path} does not exist yet"]
    source = path.read_text(encoding="utf-8")
    for banned in ("09_transformer_numpy_backprop", "part8", "transformer_lbl", "torch"):
        if banned in source:
            return [f"{path.name} mentions {banned!r}: write the backward pass yourself, in plain NumPy"]
    spec = importlib.util.spec_from_file_location("reader_backward", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "linear_backward"):
        return ["no function named linear_backward(x, W, dy)"]
    problems = []
    rng = np.random.default_rng(0)
    for trial in range(3):
        x, W, b, R = rng.normal(size=(5, 4)), rng.normal(size=(4, 3)), rng.normal(size=3), rng.normal(size=(5, 3))

        def loss():
            return float(((x @ W + b) * R).sum())
        want = {"dW": nudge_grad(loss, W), "db": nudge_grad(loss, b), "dx": nudge_grad(loss, x)}
        got = mod.linear_backward(x.copy(), W.copy(), R.copy())
        if not isinstance(got, tuple) or len(got) != 3:
            return ["linear_backward must return the tuple (dW, db, dx)"]
        for name, g in zip(("dW", "db", "dx"), got):
            g = np.asarray(g, dtype=float)
            if g.shape != want[name].shape:
                problems.append(f"trial {trial}: {name} has shape {g.shape}, expected {want[name].shape}")
            elif not np.isfinite(g).all():
                problems.append(f"trial {trial}: {name} must contain only finite numbers")
            elif maxdiff(g, want[name]) > FD_TOL:
                problems.append(f"trial {trial}: {name} differs from nudging by {maxdiff(g, want[name]):.2e}")
    return problems


def run(name: str) -> str:
    """Run one item and return what it printed (used by the tests and the lesson build)."""
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ITEMS[name]()
    return buf.getvalue()


def main(argv=None) -> int:
    global EXACT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("item", nargs="?", default="all", help="one of: all, " + ", ".join(ITEMS))
    ap.add_argument("--list", action="store_true", help="list the item names and exit")
    ap.add_argument("--check", metavar="FILE", help="check your own linear_backward (the Build block's done-when)")
    ap.add_argument("--exact", action="store_true", help="also print the raw size of every difference")
    a = ap.parse_args(argv)
    if a.list:
        print("\n".join(ITEMS))
        return 0
    if a.check:
        problems = check_reader_file(a.check)
        for line in problems:
            print("FAIL:", line)
        if not problems:
            print("linear_backward agrees with nudging on 3 random problems")
        return 1 if problems else 0
    EXACT = a.exact
    names = list(ITEMS) if a.item == "all" else [a.item]
    for n in names:
        if n not in ITEMS:
            print(f"unknown item {n!r}; try --list", file=sys.stderr)
            return 2
        if len(names) > 1:
            print(f"===== {n} =====")
        ITEMS[n]()
        if len(names) > 1:
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
