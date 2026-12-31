#!/usr/bin/env python3
"""part3.py -- every transcript of "The Transformer, line by line 3: multi-head attention".

The lesson is tutorial/00_transformer_line_by_line_3_multi_head_attention.md. It teaches
lines 72-109 of code/transformer.py (the MultiHeadAttention class). This script imports
that class and the section's shared tiny model (common.py); it copies no model code.

Usage (from the repository root):

    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part3.py list
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part3.py fixture
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part3.py all
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part3.py heads --out work/day0/transformer_lbl/part3/heads.json
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part3.py check work/day0/transformer_lbl/part3/my_mha.py
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part3.py figure      # writes tutorial/figures/tlbl3_heads.png

Importing this module writes nothing. Only `heads --out`, and `figure`, write a file,
and `heads --out` refuses any path under runs/ (that tree holds author evidence).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402  (puts code/ on sys.path)
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from transformer import (MultiHeadAttention, make_pad_mask, make_tgt_mask,  # noqa: E402
                         scaled_dot_product_attention)

ROOT = common.ROOT
LESSON = ROOT / "tutorial" / "00_transformer_line_by_line_3_multi_head_attention.md"
SOURCE = "code/transformer.py"
OWNED = range(72, 110)                      # lines 72..109 inclusive
REFERENCE = ROOT / "runs" / "transformer_lbl_20261208" / "part3" / "reference_my_mha.py"
FIGURE = ROOT / "tutorial" / "figures" / "tlbl3_heads.png"


# --------------------------------------------------------------------------- the fixture
def fixture(seed: int = 0):
    """(mha, x, mask) for the encoder layer's self-attention in the shared tiny model.

    mha  : the MultiHeadAttention module at model.encoder.layers[0].self_attn
    x    : the tensor that reaches it, pos_enc(src_embed(src)), shape (B=1, S=4, D=4)
    mask : the source padding mask, shape (1, 1, 1, 4), True = real token
    """
    model = common.tiny_model(seed)
    src, _, _ = common.tiny_batch()
    with torch.no_grad():
        x = model.pos_enc(model.src_embed(src))
    return model.encoder.layers[0].self_attn, x, make_pad_mask(src, model.cfg.pad_idx)


def fmt(v) -> str:
    """One number with a sign and four decimals: +0.3810."""
    if torch.is_tensor(v):
        v = v.detach()
    return f"{float(v):+.4f}"


def row(vec) -> str:
    return "[" + ", ".join(fmt(v) for v in vec) + "]"


def show(name: str, t: torch.Tensor, indent: str = "  ") -> None:
    """Print a tensor of up to four axes in full, one innermost row per line."""
    print(f"{name}: shape {tuple(t.shape)}")
    t = t.detach()
    if t.dim() == 1:
        print(indent + row(t))
    elif t.dim() == 2:
        for r in t:
            print(indent + row(r))
    elif t.dim() == 3:
        for i, m in enumerate(t):
            print(f"{indent}[{i}]")
            for r in m:
                print(indent * 2 + row(r))
    else:
        for i, cube in enumerate(t):
            for j, m in enumerate(cube):
                print(f"{indent}[{i}][{j}]")
                for r in m:
                    print(indent * 2 + row(r))


# --------------------------------------------------------------------------- hand arithmetic
def dot_terms(weights, values, bias=None):
    """Spell out sum_i w_i * v_i (+ bias). Returns (text, value) using Python floats."""
    w = [float(a) for a in weights]
    v = [float(a) for a in values]
    products = [a * b for a, b in zip(w, v)]
    total = sum(products) + (float(bias) if bias is not None else 0.0)
    left = " + ".join(f"({fmt(a)})({fmt(b)})" for a, b in zip(w, v))
    mid = " ".join(f"{p:+.4f}" for p in products)
    if bias is not None:
        left += f" + ({fmt(bias)})"
        mid += f" {float(bias):+.4f}"
    return f"{left}\n        ≈ {mid}\n        ≈ {total:+.4f}", total


def hand_trace(head: int = 0, pos: int = 0, verbose: bool = True) -> dict:
    """One head, one query position, computed with Python floats only.

    Returns the hand values so that a test can compare them with the model's tensors.
    """
    mha, x, mask = fixture()
    H, Dk = mha.h, mha.d_k
    S = x.size(1)
    lo = head * Dk
    say = print if verbose else (lambda *a, **k: None)
    X = x[0].tolist()
    keep = mask[0, 0, 0].tolist()

    def project(layer, vec, label, j):
        out = []
        for c in range(lo, lo + Dk):
            text, val = dot_terms(layer.weight[c].tolist(), vec, layer.bias[c].item())
            say(f"  {label}[{j}][{c - lo}] = row {c} of the weight . x[{j}] + bias[{c}]")
            say(f"        ≈ {text}")
            out.append(val)
        return out

    say(f"head {head}, query position {pos}   (H = {H} heads, Dk = {Dk} numbers per head)")
    say(f"head {head} owns output columns {lo}..{lo + Dk - 1} of W_Q, W_K and W_V")
    say("")
    say(f"x[{pos}] = {row(X[pos])}")
    say("")
    say("STEP 1  the query vector of this head")
    q = project(mha.w_q, X[pos], "q", pos)
    say(f"  q = {row(q)}")
    say("")
    say("STEP 2  the key vector of this head at every source position")
    ks = []
    for j in range(S):
        ks.append(project(mha.w_k, X[j], "k", j))
    for j in range(S):
        say(f"  k[{j}] = {row(ks[j])}")
    say("")
    say(f"STEP 3  scores: (q . k[j]) / sqrt(Dk), with sqrt({Dk}) ≈ {math.sqrt(Dk):.4f}")
    scores = []
    for j in range(S):
        text, val = dot_terms(q, ks[j])
        s = val / math.sqrt(Dk)
        say(f"  q . k[{j}] ≈ {text}")
        say(f"  score[{j}] ≈ {val:+.4f} / {math.sqrt(Dk):.4f} ≈ {s:+.4f}")
        scores.append(s)
    say("")
    say("STEP 4  the mask: a False entry replaces the score with the most negative float32")
    big_negative = torch.finfo(torch.float32).min
    masked = []
    for j in range(S):
        if keep[j]:
            say(f"  position {j}: mask True  -> keep   {scores[j]:+.4f}")
            masked.append(scores[j])
        else:
            say(f"  position {j}: mask False -> replace {scores[j]:+.4f} with {big_negative:.4e}")
            masked.append(big_negative)
    say("")
    say("STEP 5  softmax over the four scores")
    exps = [math.exp(s) for s in masked]
    total = sum(exps)
    for j in range(S):
        say(f"  exp({masked[j]:+.4f}) ≈ {exps[j]:.4f}" if keep[j] else
            f"  exp({masked[j]:.4e}) ≈ {exps[j]:.4f}")
    say("  sum ≈ " + " + ".join(f"{e:.4f}" for e in exps) + f" ≈ {total:.4f}")
    weights = [e / total for e in exps]
    for j in range(S):
        say(f"  weight[{j}] ≈ {exps[j]:.4f} / {total:.4f} ≈ {weights[j]:.4f}")
    say("")
    say("STEP 6  the value vector of this head at every source position")
    vs = []
    for j in range(S):
        vs.append(project(mha.w_v, X[j], "v", j))
    for j in range(S):
        say(f"  v[{j}] = {row(vs[j])}")
    say("")
    say("STEP 7  the head's output: the weighted average of the value vectors")
    out = []
    for c in range(Dk):
        text, val = dot_terms(weights, [v[c] for v in vs])
        say(f"  out[{c}] ≈ {text}")
        out.append(val)
    say(f"  head {head} output at position {pos} = {row(out)}")
    say("")

    with torch.no_grad():
        full = mha(x, x, x, mask)
        qt = mha._split(mha.w_q(x))
        kt = mha._split(mha.w_k(x))
        vt = mha._split(mha.w_v(x))
        head_out, attn = scaled_dot_product_attention(qt, kt, vt, mask, mha.dropout)
    say("STEP 8  compare with the tensors the class computed")
    say(f"  hand weights   {row(weights)}")
    say(f"  mha.attn[0, {head}, {pos}] {row(attn[0, head, pos])}")
    say(f"  hand output    {row(out)}")
    say(f"  out[0, {head}, {pos}]      {row(head_out[0, head, pos])}")
    err_w = max(abs(a - b) for a, b in zip(weights, attn[0, head, pos].tolist()))
    err_o = max(abs(a - b) for a, b in zip(out, head_out[0, head, pos].tolist()))
    say(f"  largest difference: weights {err_w:.1e}, output {err_o:.1e}")
    say("")
    say("STEP 9  concatenate the heads at this position and apply W_O")
    concat = []
    for h in range(H):
        piece = out if h == head else head_out[0, h, pos].tolist()
        origin = "computed by hand above" if h == head else "taken from the tensor"
        say(f"  head {h}: {row(piece)}   ({origin})")
        concat.extend(piece)
    say(f"  concat = {row(concat)}")
    final = []
    for c in range(len(concat)):
        text, val = dot_terms(mha.w_o.weight[c].tolist(), concat, mha.w_o.bias[c].item())
        say(f"  y[{c}] = row {c} of W_O's weight . concat + bias[{c}]")
        say(f"        ≈ {text}")
        final.append(val)
    say(f"  hand y          = {row(final)}")
    say(f"  mha(x, x, x, mask)[0, {pos}] = {row(full[0, pos])}")
    err_y = max(abs(a - b) for a, b in zip(final, full[0, pos].tolist()))
    say(f"  largest difference: {err_y:.1e}")
    return {"q": q, "k": ks, "v": vs, "scores": scores, "weights": weights, "out": out,
            "y": final, "err_weights": err_w, "err_out": err_o, "err_y": err_y,
            "attn_row": attn[0, head, pos].tolist(), "model_y": full[0, pos].tolist()}


# --------------------------------------------------------------------------- one head at a time
def per_head_loop(mha: MultiHeadAttention, query, key, value, mask=None):
    """Multi-head attention exactly as the paper writes it: one head at a time.

    Head i uses rows i*Dk .. (i+1)*Dk - 1 of each stored weight (the paper's W_i^Q is
    the transpose of that slice). No view, no head/time-axis swap, no head axis:
    a Python loop. Weight and key matrices are still transposed for matrix products.
    Returns (output (B, Tq, D), list of H attention tensors (B, Tq, Tk)).
    """
    H, Dk = mha.h, mha.d_k
    heads, weights = [], []
    for i in range(H):
        rows = slice(i * Dk, (i + 1) * Dk)
        q = query @ mha.w_q.weight[rows].T + mha.w_q.bias[rows]        # (B, Tq, Dk)
        k = key @ mha.w_k.weight[rows].T + mha.w_k.bias[rows]          # (B, Tk, Dk)
        v = value @ mha.w_v.weight[rows].T + mha.w_v.bias[rows]        # (B, Tk, Dk)
        scores = q @ k.transpose(-2, -1) / math.sqrt(Dk)               # (B, Tq, Tk)
        if mask is not None:
            scores = scores.masked_fill(~mask[:, 0], torch.finfo(scores.dtype).min)
        a = scores.softmax(dim=-1)                                     # (B, Tq, Tk)
        weights.append(a)
        heads.append(a @ v)                                            # (B, Tq, Dk)
    concat = torch.cat(heads, dim=-1)                                  # (B, Tq, D)
    return concat @ mha.w_o.weight.T + mha.w_o.bias, weights


def head_distance(attn: torch.Tensor, a: int = 0, b: int = 1) -> float:
    """Mean over query rows of the total-variation distance between two heads' rows.

    attn: (B, H, Tq, Tk). For one row, TV = 0.5 * sum_j |p_j - r_j|: 0 = identical rows,
    1 = rows that put their weight on disjoint positions.
    """
    return float((0.5 * (attn[:, a] - attn[:, b]).abs().sum(-1)).mean())


def heads_experiment(seeds: int = 10) -> dict:
    """Head 0 versus head 1 of the encoder self-attention, one freshly seeded model per seed."""
    if seeds < 2:
        raise ValueError("at least 2 seeds are needed for the sample standard deviation")
    rows = []
    for seed in range(seeds):
        mha, x, mask = fixture(seed)
        with torch.no_grad():
            mha(x, x, x, mask)
            real = head_distance(mha.attn)
            twin = copy.deepcopy(mha)                # control: head 1 := head 0
            Dk = twin.d_k
            for layer in (twin.w_q, twin.w_k):
                layer.weight[Dk:2 * Dk] = layer.weight[0:Dk]
                layer.bias[Dk:2 * Dk] = layer.bias[0:Dk]
            twin(x, x, x, mask)
            control = head_distance(twin.attn)
        rows.append({"seed": seed, "tv_distance": real, "control_tv_distance": control})
    values = [r["tv_distance"] for r in rows]
    return {"metric": "mean total-variation distance between head 0 and head 1 attention rows",
            "rows": rows, "mean": statistics.mean(values), "sd": statistics.stdev(values),
            "min": min(values), "max": max(values),
            "control_max": max(r["control_tv_distance"] for r in rows)}


def mha_parameter_count(d_model: int) -> int:
    """Four nn.Linear(d_model, d_model): each has d_model*d_model weights + d_model biases."""
    return 4 * (d_model * d_model + d_model)


def multiply_counts(T: int, D: int, H: int) -> dict:
    """Scalar multiplications (and softmax entries) for self-attention over T positions."""
    Dk = D // H
    return {"project q, k, v (3 matrices)": 3 * T * D * D,
            "scores q @ k^T": H * T * T * Dk,
            "weights @ v": H * T * T * Dk,
            "output projection W_O": T * D * D,
            "softmax entries": H * T * T}


def call_sites() -> list[tuple[int, str, str]]:
    """(line number, class, attribute) of every call of a MultiHeadAttention in the file."""
    out, cls = [], ""
    for n, line in enumerate(common.read_lines(SOURCE), start=1):
        m = re.match(r"class (\w+)", line)
        if m:
            cls = m.group(1)
        m = re.search(r"self\.(self_attn|cross_attn)\(", line)
        if m:
            out.append((n, cls, m.group(1)))
    return out


# --------------------------------------------------------------------------- CLI items
def item_fixture():
    mha, x, mask = fixture()
    src, _, _ = common.tiny_batch()
    print("the shared tiny model: d_model D = 4, n_heads H = 2, so d_k Dk = 4 // 2 = 2")
    print(f"src token ids: {src.tolist()}   (B = 1 sentence, S = 4 positions, id 0 = <pad>)")
    print(f"module: model.encoder.layers[0].self_attn  ->  {type(mha).__name__}")
    print(f"mha.h = {mha.h}, mha.d_k = {mha.d_k}")
    print()
    show("x = pos_enc(src_embed(src))", x)
    print("  rows are positions 0..3, columns are the D = 4 features")
    print()
    print(f"mask = make_pad_mask(src): shape {tuple(mask.shape)}, dtype {mask.dtype}")
    print(f"  {mask.tolist()}")


def item_weights():
    mha, _, _ = fixture()
    for name in ("w_q", "w_k", "w_v", "w_o"):
        layer = getattr(mha, name)
        show(f"mha.{name}.weight", layer.weight)
        show(f"mha.{name}.bias", layer.bias)
        print()
    print("named parameters:")
    for name, p in mha.named_parameters():
        print(f"  {name:<11} shape {str(tuple(p.shape)):<7} {p.numel():>2} numbers")
    print(f"  total {sum(p.numel() for p in mha.parameters())}")


def item_linear():
    mha, x, _ = fixture()
    W, b = mha.w_q.weight, mha.w_q.bias
    with torch.no_grad():
        y = mha.w_q(x)
    print("mha.w_q(x) is  y = x A^T + b  with A = mha.w_q.weight (4, 4) and b = mha.w_q.bias (4,)")
    print(f"x[0, 0] = {row(x[0, 0])}")
    hand = []
    for c in range(4):
        text, val = dot_terms(W[c].tolist(), x[0, 0].tolist(), b[c].item())
        print(f"  y[0, 0, {c}] = A[{c}] . x[0, 0] + b[{c}]")
        print(f"        ≈ {text}")
        hand.append(val)
    print(f"by hand : {row(hand)}")
    print(f"mha.w_q : {row(y[0, 0])}")
    print(f"x @ A.T + b equals mha.w_q(x) everywhere: "
          f"{torch.allclose(x @ W.T + b, y, atol=1e-6)}")
    print()
    show("mha.w_q(x)", y)


def item_split():
    mha, x, _ = fixture()
    with torch.no_grad():
        t = mha.w_q(x)
    B, T, D = t.shape
    H, Dk = mha.h, mha.d_k
    print(f"t = mha.w_q(x): shape {tuple(t.shape)}  (B = {B}, T = {T}, D = {D})")
    print(f"the {t.numel()} numbers in memory order (t.flatten()):")
    flat = t.flatten().tolist()
    for i, v in enumerate(flat):
        p, c = divmod(i, D)
        print(f"  memory slot {i:>2}: {fmt(v)}   position {p}, feature {c}"
              f"   -> head {c // Dk}, slot {c % Dk} of that head")
    print()
    v4 = t.view(B, T, H, Dk)
    print(f"step 1  t.view(B, T, H, Dk) = t.view({B}, {T}, {H}, {Dk}): shape {tuple(v4.shape)}")
    print("        same 16 numbers, same order; only the grouping changes")
    for p in range(T):
        print(f"  position {p}: " + "   ".join(f"head {h} {row(v4[0, p, h])}" for h in range(H)))
    print()
    s = v4.transpose(1, 2)
    print(f"step 2  .transpose(1, 2): shape {tuple(s.shape)} = (B, H, T, Dk)")
    for h in range(H):
        print(f"  head {h}: a ({T}, {Dk}) matrix, one row per position")
        for p in range(T):
            print(f"    position {p}: {row(s[0, h, p])}")
    print()
    print("strides (how many memory slots to jump when an index grows by one):")
    print(f"  t                              shape {str(tuple(t.shape)):<13} stride {str(t.stride()):<14}"
          f" contiguous {t.is_contiguous()}")
    print(f"  t.view(B, T, H, Dk)            shape {str(tuple(v4.shape)):<13} stride {str(v4.stride()):<14}"
          f" contiguous {v4.is_contiguous()}")
    print(f"  t.view(B, T, H, Dk).transpose  shape {str(tuple(s.shape)):<13} stride {str(s.stride()):<14}"
          f" contiguous {s.is_contiguous()}")
    print(f"  same memory: {s.data_ptr() == t.data_ptr()}")
    print(f"mha._split(t) equals the two steps: {torch.equal(mha._split(t), s)}")


def item_wrongsplit():
    mha, x, _ = fixture()
    with torch.no_grad():
        t = mha.w_q(x)
    B, T, D = t.shape
    H, Dk = mha.h, mha.d_k
    right = t.view(B, T, H, Dk).transpose(1, 2)
    wrong = t.view(B, H, T, Dk)
    print(f"right: t.view(B, T, H, Dk).transpose(1, 2)   shape {tuple(right.shape)}")
    print(f"wrong: t.view(B, H, T, Dk)                   shape {tuple(wrong.shape)}   (no error)")
    print()
    for name, s in (("right", right), ("wrong", wrong)):
        print(f"{name}, head 0:")
        for p in range(T):
            print(f"    row {p}: {row(s[0, 0, p])}")
    print()
    print("in the wrong version head 0 holds all four features of positions 0 and 1,")
    print("and head 1 holds all four features of positions 2 and 3.")
    print(f"same shape: {right.shape == wrong.shape}; same numbers: {torch.equal(right, wrong)}")


def item_contiguous():
    mha, x, mask = fixture()
    with torch.no_grad():
        q = mha._split(mha.w_q(x))
        k = mha._split(mha.w_k(x))
        v = mha._split(mha.w_v(x))
        out, _ = scaled_dot_product_attention(q, k, v, mask, mha.dropout)
    B, _, T, _ = out.shape
    moved = out.transpose(1, 2)
    print(f"out:                 shape {tuple(out.shape)}, stride {out.stride()}, "
          f"contiguous {out.is_contiguous()}")
    print(f"out.transpose(1, 2): shape {tuple(moved.shape)}, stride {moved.stride()}, "
          f"contiguous {moved.is_contiguous()}")
    try:
        moved.view(B, T, mha.h * mha.d_k)
    except RuntimeError as err:
        print(f"without .contiguous(): RuntimeError: {err}")
    fixed = moved.contiguous()
    print(f"after .contiguous():  stride {fixed.stride()}, contiguous {fixed.is_contiguous()}, "
          f"same memory as before: {fixed.data_ptr() == moved.data_ptr()}")
    merged = fixed.view(B, T, mha.h * mha.d_k)
    print(f"then .view(B, T, D):  shape {tuple(merged.shape)}")
    print(f".reshape(B, T, D) gives the same numbers: "
          f"{torch.equal(moved.reshape(B, T, mha.h * mha.d_k), merged)}")


def item_mask():
    mha, x, mask = fixture()
    with torch.no_grad():
        q = mha._split(mha.w_q(x))
        k = mha._split(mha.w_k(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(mha.d_k)
    print("align the shapes from the right:")
    print(f"  scores  {tuple(scores.shape)}   (B, H, Tq, Tk)")
    print(f"  mask    {tuple(mask.shape)}   (B, 1,  1, Tk)")
    print("  axis 3: 4 and 4 are equal         -> one mask value per key position")
    print("  axis 2: 4 and 1                   -> the mask row is repeated for every query")
    print("  axis 1: 2 and 1                   -> the same mask is repeated for every head")
    print("  axis 0: 1 and 1 are equal         -> one mask per sentence")
    wide = mask.expand_as(scores)
    print(f"mask.expand_as(scores): shape {tuple(wide.shape)}")
    for h in range(mha.h):
        print(f"  head {h}: " + " ".join(str(r) for r in wide[0, h].int().tolist()))
    print()
    filled = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    for h in range(mha.h):
        print(f"head {h} scores, then after the mask (column 3 is the <pad> key):")
        for p in range(scores.size(2)):
            after = "[" + ", ".join(fmt(v) if v > -1e30 else "   MIN" for v in filled[0, h, p]) + "]"
            print(f"    query {p}: {row(scores[0, h, p])}  ->  {after}")
    print(f"MIN = torch.finfo(torch.float32).min ≈ {torch.finfo(torch.float32).min:.4e}")


def item_maskbug():
    torch.manual_seed(0)
    for B, H in ((2, 2), (3, 2)):
        mha = MultiHeadAttention(4, H, dropout=0.0).eval()
        x = torch.randn(B, 3, 4)
        tokens = torch.tensor([[5, 6, 7], [5, 6, 0], [5, 0, 0]])[:B]
        good = make_pad_mask(tokens)                         # (B, 1, 1, 3)
        bad = good.squeeze(1)                                # (B, 1, 3): the head axis is gone
        print(f"B = {B}, H = {H}: good mask {tuple(good.shape)}, bad mask {tuple(bad.shape)}")
        with torch.no_grad():
            mha(x, x, x, good)
            right = mha.attn.clone()
            try:
                mha(x, x, x, bad)
                wrong = mha.attn.clone()
                print("  bad mask: no error")
                print(f"  sentence 0 has no padding. good: head 1 weight on key 2 = "
                      f"{right[0, 1, 0, 2]:.4f}; bad: {wrong[0, 1, 0, 2]:.4f}")
                print(f"  sentence 1 pads key 2.     good: head 0 weight on key 2 = "
                      f"{right[1, 0, 0, 2]:.4f}; bad: {wrong[1, 0, 0, 2]:.4f}")
                print("  the bad mask was read as (1, H, 1, Tk): sentence b's padding was applied to head b")
            except RuntimeError as err:
                print(f"  bad mask: RuntimeError: {err}")


def item_ledger():
    mha, x, mask = fixture()
    with torch.no_grad():
        print("line 100  query, key, value = x, x, x (self-attention)   "
              f"each {tuple(x.shape)} = (B, S, D);  mask {tuple(mask.shape)}")
        pq, pk, pv = mha.w_q(x), mha.w_k(x), mha.w_v(x)
        q, k, v = mha._split(pq), mha._split(pk), mha._split(pv)
        print(f"line 101  self.w_q(query) {tuple(pq.shape)} -> q {tuple(q.shape)} = (B, H, Tq, Dk)")
        print(f"line 102  self.w_k(key)   {tuple(pk.shape)} -> k {tuple(k.shape)} = (B, H, Tk, Dk)")
        print(f"line 103  self.w_v(value) {tuple(pv.shape)} -> v {tuple(v.shape)} = (B, H, Tk, Dk)")
        out, attn = scaled_dot_product_attention(q, k, v, mask, mha.dropout)
        print(f"line 104  out {tuple(out.shape)} = (B, H, Tq, Dk);  "
              f"self.attn {tuple(attn.shape)} = (B, H, Tq, Tk)")
        B, _, T, _ = out.shape
        print(f"line 105  B = {B}, T = {T}")
        moved = out.transpose(1, 2)
        merged = moved.contiguous().view(B, T, mha.h * mha.d_k)
        print(f"line 106  transpose(1, 2) {tuple(moved.shape)} -> contiguous -> "
              f"view(B, T, H*Dk) {tuple(merged.shape)} = (B, T, D)")
        y = mha.w_o(merged)
        print(f"line 107  self.w_o(out) {tuple(y.shape)} = (B, T, D)")
        print()
        show("q (line 101)", q)
        show("k (line 102)", k)
        show("v (line 103)", v)
        show("self.attn (line 104)", attn)
        show("out (line 104)", out)
        show("out after line 106", merged)
        show("returned by line 107", y)
        print(f"equal to mha(x, x, x, mask): {torch.equal(y, mha(x, x, x, mask))}")
        print(f"every row of self.attn sums to 1: "
              f"{torch.allclose(attn.sum(-1), torch.ones(1, 2, 4), atol=1e-6)}")


def item_hand():
    hand_trace(0, 0)


def item_equiv():
    mha, x, mask = fixture()
    H, Dk = mha.h, mha.d_k
    with torch.no_grad():
        batched = mha(x, x, x, mask)
        attn = mha.attn
        looped, weights = per_head_loop(mha, x, x, x, mask)
    print(f"one D x D weight, cut into H = {H} blocks of Dk = {Dk} rows:")
    for i in range(H):
        print(f"  head {i}: rows {i * Dk}..{(i + 1) * Dk - 1} of mha.w_q.weight "
              f"(shape {tuple(mha.w_q.weight[i * Dk:(i + 1) * Dk].shape)}; "
              f"the paper's W_{i + 1}^Q is its transpose, {mha.w_q.weight.size(1)} x {Dk})")
        for r in mha.w_q.weight[i * Dk:(i + 1) * Dk]:
            print(f"      {row(r)}")
    print()
    for i in range(H):
        diff = (weights[i] - attn[:, i]).abs().max().item()
        print(f"head {i}: attention from the loop vs mha.attn[:, {i}]  largest difference {diff:.1e}")
    show("loop over heads, then concat, then W_O", looped)
    show("mha(x, x, x, mask)", batched)
    print(f"largest difference: {(looped - batched).abs().max().item():.1e}")
    print(f"torch.allclose(loop, batched, atol=1e-6): {torch.allclose(looped, batched, atol=1e-6)}")


def item_averaging():
    v1 = [1.0, 2.0, 3.0, 4.0]          # value vector at position 1
    v2 = [5.0, 6.0, 7.0, 8.0]          # value vector at position 2
    print(f"v1 = {v1}, v2 = {v2}")
    print("two heads: head 0 reads features 0-1 from position 1, head 1 reads features 2-3 from position 2")
    target = v1[:2] + v2[2:]
    print(f"  concat = {target}")
    print("one head: a single weight a on position 1 and (1 - a) on position 2, for all four features")
    best, best_err = None, None
    for step in range(101):
        a = step / 100
        got = [a * p + (1 - a) * r for p, r in zip(v1, v2)]
        err = max(abs(g - t) for g, t in zip(got, target))
        if best_err is None or err < best_err:
            best, best_err = a, err
    got = [best * p + (1 - best) * r for p, r in zip(v1, v2)]
    print(f"  best a on a grid of 101 values: a = {best:.2f} gives {got}")
    print(f"  largest miss: {best_err:.2f}   (features 0-1 need a = 1, features 2-3 need a = 0)")


def item_heads(seeds: int = 10):
    result = heads_experiment(seeds)
    mha, x, mask = fixture()
    with torch.no_grad():
        mha(x, x, x, mask)
    print("seed 0, encoder self-attention weights (rows = query position, columns = key position)")
    for h in range(mha.h):
        print(f"  head {h}")
        for p in range(4):
            print(f"    query {p}: {row(mha.attn[0, h, p])}")
    print("  |head 0 - head 1|")
    for p in range(4):
        print(f"    query {p}: {row((mha.attn[0, 0, p] - mha.attn[0, 1, p]).abs())}"
              f"   half the row sum ≈ {0.5 * (mha.attn[0, 0, p] - mha.attn[0, 1, p]).abs().sum():.4f}")
    print()
    print("metric: mean over the 4 query rows of the total-variation distance between the heads")
    print("seed   TV distance   control (head 1 given head 0's W_Q, W_K rows and biases)")
    for r in result["rows"]:
        print(f"{r['seed']:>4}   {r['tv_distance']:.4f}        {r['control_tv_distance']:.4f}")
    print(f"mean {result['mean']:.4f}, SD {result['sd']:.4f}, "
          f"range {result['min']:.4f} to {result['max']:.4f} over {seeds} seeds")
    print(f"largest control distance: {result['control_max']:.4f}")


def item_params():
    mha, _, _ = fixture()
    D = mha.w_q.in_features
    print(f"tiny model: D = {D}")
    print(f"  one nn.Linear(D, D): D*D + D = {D}*{D} + {D} = {D * D + D}")
    print(f"  four of them: 4 * (D*D + D) = 4 * {D * D + D} = {mha_parameter_count(D)}")
    print(f"  counted from the module: {sum(p.numel() for p in mha.parameters())}")
    print()
    print("the count does not depend on the number of heads:")
    for D, heads in ((4, (1, 2, 4)), (512, (1, 2, 4, 8, 16, 64))):
        for H in heads:
            m = MultiHeadAttention(D, H)
            n = sum(p.numel() for p in m.parameters())
            print(f"  D = {D:>3}, H = {H:>2}, Dk = {m.d_k:>3}: {n:>9,} parameters   "
                  f"formula {mha_parameter_count(D):>9,}")
    print()
    print("nn.Dropout holds no parameters: "
          f"{sum(p.numel() for p in nn.Dropout(0.1).parameters())}")


def item_cost():
    T, D = 50, 512
    print(f"scalar multiplications for self-attention over T = {T} positions, D = {D}")
    one, eight = multiply_counts(T, D, 1), multiply_counts(T, D, 8)
    print(f"{'step':<32}{'H = 1 (Dk = 512)':>18}{'H = 8 (Dk = 64)':>18}")
    for key in one:
        print(f"{key:<32}{one[key]:>18,}{eight[key]:>18,}")
    mults = [k for k in one if k != "softmax entries"]
    print(f"{'matrix-product multiplications':<32}{sum(one[k] for k in mults):>18,}"
          f"{sum(eight[k] for k in mults):>18,}")
    print()
    print("tiny model (T = 4, D = 4): H = 1 ->", multiply_counts(4, 4, 1))
    print("tiny model (T = 4, D = 4): H = 2 ->", multiply_counts(4, 4, 2))


def item_time():
    torch.manual_seed(0)
    x = torch.randn(8, 64, 512)
    print("median wall time of 15 forward calls, B = 8, T = 64, D = 512, CPU, no gradient")
    for H in (1, 8):
        m = MultiHeadAttention(512, H, dropout=0.0).eval()
        times = []
        with torch.no_grad():
            for _ in range(3):
                m(x, x, x)
            for _ in range(15):
                t0 = time.perf_counter()
                m(x, x, x)
                times.append(time.perf_counter() - t0)
        print(f"  H = {H}: median {1000 * statistics.median(times):.2f} ms, "
              f"range {1000 * min(times):.2f} to {1000 * max(times):.2f} ms")


def item_callsites():
    model = common.tiny_model()
    src, tgt_in, _ = common.tiny_batch()
    with torch.no_grad():
        model(src, tgt_in)
    enc, dec = model.encoder.layers[0], model.decoder.layers[0]
    notes = {
        ("EncoderLayer", "self_attn"): ("self-attention", "x, x, x", "source padding mask (B, 1, 1, S)",
                                        enc.self_attn),
        ("DecoderLayer", "self_attn"): ("masked self-attention", "y, y, y",
                                        "target mask (B, 1, T, T): padding AND causal", dec.self_attn),
        ("DecoderLayer", "cross_attn"): ("cross-attention", "y, memory, memory",
                                         "source padding mask (B, 1, 1, S)", dec.cross_attn),
    }
    print(f"src {tuple(src.shape)} = (B, S), tgt_in {tuple(tgt_in.shape)} = (B, T)")
    for n, cls, attr in call_sites():
        kind, args, mask, module = notes[(cls, attr)]
        print(f"line {n}  {cls}.{attr}: {kind}")
        print(f"    query, key, value = {args}")
        print(f"    mask = {mask}")
        print(f"    stored .attn shape {tuple(module.attn.shape)} = (B, H, Tq, Tk)")
    print()
    show("decoder masked self-attention, head 0 (.attn[0, 0])", dec.self_attn.attn[0, 0])
    show("decoder cross-attention, head 0 (.attn[0, 0])", dec.cross_attn.attn[0, 0])
    print(f"three separate modules: {len({id(enc.self_attn), id(dec.self_attn), id(dec.cross_attn)})}")
    print(f"tgt mask shape: {tuple(make_tgt_mask(tgt_in).shape)}")


def ablations() -> dict:
    """Numbers for the "what breaks if this line changes" experiments."""
    mha, x, mask = fixture()
    B, T, D = x.shape
    H, Dk = mha.h, mha.d_k
    out = {}
    with torch.no_grad():
        ref = mha(x, x, x, mask)
        q, k, v = (mha._split(layer(x)) for layer in (mha.w_q, mha.w_k, mha.w_v))
        heads, _ = scaled_dot_product_attention(q, k, v, mask, mha.dropout)
        # (a) split without the transpose
        qw, kw, vw = (layer(x).view(B, H, T, Dk) for layer in (mha.w_q, mha.w_k, mha.w_v))
        hw, _ = scaled_dot_product_attention(qw, kw, vw, mask, mha.dropout)
        yw = mha.w_o(hw.transpose(1, 2).contiguous().view(B, T, D))
        out["split_view_only_diff"] = (yw - ref).abs().max().item()
        # (b) merge without the transpose
        yb = mha.w_o(heads.reshape(B, T, D))
        out["merge_no_transpose_diff"] = (yb - ref).abs().max().item()
        # (c) no output projection
        concat = heads.transpose(1, 2).contiguous().view(B, T, D)
        out["no_w_o_diff"] = (concat - ref).abs().max().item()
        # (d) the same 80 numbers read as one head
        one = copy.deepcopy(mha)
        one.h, one.d_k = 1, D
        out["one_head_same_weights_diff"] = (one(x, x, x, mask) - ref).abs().max().item()
        out["one_head_attn_shape"] = tuple(one.attn.shape)
        # (e) the loop and the batched version
        looped, _ = per_head_loop(mha, x, x, x, mask)
        out["loop_vs_batched_diff"] = (looped - ref).abs().max().item()
    return out


def item_ablate():
    a = ablations()
    print("reference: mha(x, x, x, mask) on the tiny model")
    print("(a) _split as x.view(B, H, T, Dk), no transpose: no error, largest change in the output "
          f"{a['split_view_only_diff']:.4f}")
    print("(b) line 106 without transpose(1, 2), out.reshape(B, T, D): no error, largest change "
          f"{a['merge_no_transpose_diff']:.4f}")
    print(f"(c) no output projection (return the concatenation): largest change {a['no_w_o_diff']:.4f}")
    print("(d) the same 80 weights read as ONE head (h = 1, d_k = 4): largest change "
          f"{a['one_head_same_weights_diff']:.4f}, attention shape {a['one_head_attn_shape']}")
    print(f"(e) loop over heads vs the batched class: largest change {a['loop_vs_batched_diff']:.1e}")


ITEMS = {
    "fixture": item_fixture, "weights": item_weights, "linear": item_linear,
    "split": item_split, "wrongsplit": item_wrongsplit, "contiguous": item_contiguous,
    "mask": item_mask, "maskbug": item_maskbug, "ledger": item_ledger, "hand": item_hand,
    "equiv": item_equiv, "averaging": item_averaging, "heads": item_heads,
    "params": item_params, "cost": item_cost, "callsites": item_callsites,
    "ablate": item_ablate,
}
UNCHECKED_ITEMS = {"time": item_time}       # wall-clock numbers change from run to run


# --------------------------------------------------------------------------- reader checks
def _refuse_runs(path: Path) -> None:
    resolved = path.resolve()
    if (ROOT / "runs").resolve() in (resolved, *resolved.parents):
        raise SystemExit("refusing to write under runs/: that tree holds author evidence; "
                         "use work/day0/transformer_lbl/part3/")


def write_heads(out: Path, seeds: int) -> None:
    _refuse_runs(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(heads_experiment(seeds), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")


def check_reader_file(path: Path) -> list[str]:
    """Problems with the reader's own per-head implementation; an empty list means it passes.

    The file must define  multi_head(query, key, value, mask, weights, n_heads)  where
    `weights` is a dict with the eight tensors w_q.weight, w_q.bias, ..., w_o.bias, and
    return a tensor (B, Tq, D). It may not use the MultiHeadAttention class.
    """
    path = Path(path)
    if not path.is_file():
        return [f"{path}: no such file"]
    text = path.read_text(encoding="utf-8")
    if REFERENCE.is_file() and hashlib.sha256(text.encode()).hexdigest() == \
            hashlib.sha256(REFERENCE.read_bytes()).hexdigest():
        return [f"{path}: this is a copy of the author's reference file; write your own"]
    if "MultiHeadAttention" in text:
        return [f"{path}: the file mentions MultiHeadAttention; compute the heads yourself"]
    spec = importlib.util.spec_from_file_location("reader_my_mha", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as err:                                   # noqa: BLE001
        return [f"{path}: import failed: {type(err).__name__}: {err}"]
    fn = getattr(module, "multi_head", None)
    if fn is None:
        return [f"{path}: no function named multi_head"]
    problems = []
    torch.manual_seed(123)
    for D, H, B, Tq, Tk in ((4, 2, 1, 4, 4), (6, 3, 2, 3, 5), (8, 1, 2, 2, 2)):
        mha = MultiHeadAttention(D, H, dropout=0.0).eval()
        query, memory = torch.randn(B, Tq, D), torch.randn(B, Tk, D)
        tokens = torch.randint(1, 9, (B, Tk))
        tokens[:, -1] = 0
        mask = make_pad_mask(tokens)
        weights = {n: p.detach().clone() for n, p in mha.named_parameters()}
        with torch.no_grad():
            want = mha(query, memory, memory, mask)
        try:
            got = fn(query, memory, memory, mask, weights, H)
        except Exception as err:                               # noqa: BLE001
            problems.append(f"D={D}, H={H}: multi_head raised {type(err).__name__}: {err}")
            continue
        if not torch.is_tensor(got) or got.shape != want.shape:
            problems.append(f"D={D}, H={H}: expected a tensor of shape {tuple(want.shape)}")
        elif not torch.allclose(got, want, atol=1e-5):
            problems.append(f"D={D}, H={H}: largest difference "
                            f"{(got - want).abs().max().item():.3e} (limit 1e-5)")
    return problems


@common.default_figure_style
def make_figure(path: Path = FIGURE) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mha, x, mask = fixture()
    with torch.no_grad():
        mha(x, x, x, mask)
    attn = mha.attn[0].numpy()
    labels = ["3", "5", "4", "<pad>"]
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.2), dpi=100)
    for h, ax in enumerate(axes):
        ax.imshow(attn[h], cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(4), labels)
        ax.set_yticks(range(4), labels)
        ax.set_xlabel("key (looked at)")
        if h == 0:
            ax.set_ylabel("query (asking)")
        for i in range(4):
            for j in range(4):
                value = float(attn[h, i, j])
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if value > 0.5 else "black")
        ax.set_title(f"head {h}", fontsize=10)
    fig.suptitle("Tiny model, encoder self-attention, seed 0", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("item", help="list, all, check, figure, or one of: "
                    + ", ".join([*ITEMS, *UNCHECKED_ITEMS]))
    ap.add_argument("path", nargs="?", help="for `check`: your my_mha.py")
    ap.add_argument("--out", help="for `heads`: also write the result as JSON (under work/)")
    ap.add_argument("--seeds", type=int, default=10, help="for `heads`: number of seeds (at least 2)")
    a = ap.parse_args(argv)
    torch.set_printoptions(precision=4, sci_mode=False, linewidth=120)
    if a.item == "list":
        print("\n".join([*ITEMS, *UNCHECKED_ITEMS]))
    elif a.item == "all":
        for name, fn in ITEMS.items():
            print(f"=== {name} ===")
            fn()
            print()
    elif a.item == "check":
        if not a.path:
            ap.error("check needs the path of your my_mha.py")
        problems = check_reader_file(Path(a.path))
        for p in problems:
            print("FAIL", p)
        if problems:
            return 1
        print("ok")
    elif a.item == "figure":
        print(f"wrote {make_figure().relative_to(ROOT)}")
    elif a.item == "heads":
        if a.seeds < 2:
            ap.error("--seeds must be at least 2 for the sample standard deviation")
        item_heads(a.seeds)
        if a.out:
            write_heads(Path(a.out), a.seeds)
    elif a.item in ITEMS or a.item in UNCHECKED_ITEMS:
        {**ITEMS, **UNCHECKED_ITEMS}[a.item]()
    else:
        ap.error(f"unknown item {a.item!r}; try `list`")
    return 0


if __name__ == "__main__":
    sys.exit(main())
