#!/usr/bin/env python3
"""part2.py -- the runs behind "The Transformer, line by line 2: attention and masks".

The lesson tutorial/00_transformer_line_by_line_2_attention_and_masks.md explains
code/transformer.py lines 46-71 (scaled_dot_product_attention) and 246-264 (the three
mask builders). Every transcript the lesson quotes is printed by one named item here:

    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py list
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py scores
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part2.py all

Two more commands belong to the lesson's experiment and artefact:

    ... part2.py experiment --out work/day0/transformer_lbl/part2     # writes results.json, results.md
    ... part2.py check work/day0/transformer_lbl/part2                # the done-when test

Nothing is copied from code/transformer.py: the functions are imported and called.
Importing this module writes nothing to disk.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402  (puts code/ on sys.path)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import transformer  # noqa: E402
from transformer import (make_causal_mask, make_pad_mask, make_tgt_mask,  # noqa: E402
                         scaled_dot_product_attention)

ROOT = common.ROOT
LESSON = ROOT / "tutorial" / "00_transformer_line_by_line_2_attention_and_masks.md"
REFERENCE = ROOT / "runs" / "transformer_lbl_20261208" / "part2"
OWNED = set(range(46, 72)) | set(range(246, 265))     # lines of code/transformer.py


# --------------------------------------------------------------------------- formatting
def f4(x) -> str:
    """A number with a sign and four decimals: +0.1234."""
    return f"{float(x):+.4f}"


def row(xs) -> str:
    return "[" + ", ".join(f4(x) for x in xs) + "]"


def show(name: str, t: torch.Tensor) -> None:
    """Print a 2-D tensor as rows of signed four-decimal numbers (or T/F for booleans)."""
    print(f"{name}   shape {tuple(t.shape)}")
    for r in t.tolist():
        if t.dtype == torch.bool:
            print("    [" + ", ".join("T" if x else "F" for x in r) + "]")
        else:
            print("    " + row(r))


# --------------------------------------------------------------------------- the tiny model
def capture(seed: int = 0, src=None, tgt_in=None):
    """Run the shared tiny model once and record every call of scaled_dot_product_attention.

    Returns (calls, model). calls[0] is the encoder's self-attention, calls[1] the decoder's
    masked self-attention, calls[2] the decoder's attention over the encoder output. Each
    call is a dict with q, k, v, mask, out, attn exactly as the file's function saw them.
    """
    model = common.tiny_model(seed)
    s, t, _ = common.tiny_batch()
    src = s if src is None else src
    tgt_in = t if tgt_in is None else tgt_in
    calls = []
    real = transformer.scaled_dot_product_attention

    def recorder(q, k, v, mask=None, dropout=None):
        out, attn = real(q, k, v, mask, dropout)
        calls.append(dict(q=q.detach(), k=k.detach(), v=v.detach(), mask=mask,
                          out=out.detach(), attn=attn.detach()))
        return out, attn

    transformer.scaled_dot_product_attention = recorder
    try:
        with torch.no_grad():
            model(src, tgt_in)
    finally:
        transformer.scaled_dot_product_attention = real
    return calls, model


def enc_call():
    """The encoder self-attention call of the tiny model: q, k, v (1, 2, 4, 2), mask (1, 1, 1, 4)."""
    return capture()[0][0]


# --------------------------------------------------------------------------- pure Python
def attention_loops(q, k, v, mask=None, count=None):
    """Scaled dot-product attention for ONE head with nothing but loops and math.exp.

    q: list of Tq query vectors, k: list of Tk key vectors, v: list of Tk value vectors
    (each vector a list of floats). mask: Tq x Tk list of booleans, True = keep; None = keep all.
    count: optional one-element list; count[0] is increased by one for every multiplication
    made while computing the scores. Returns (output, weights) as nested lists.
    """
    d_k = len(q[0])
    scale = math.sqrt(d_k)
    weights, output = [], []
    for i in range(len(q)):                      # one query at a time
        scores = []
        for j in range(len(k)):                  # one key at a time
            total = 0.0
            for c in range(d_k):                 # one coordinate at a time
                total += q[i][c] * k[j][c]
                if count is not None:
                    count[0] += 1
            scores.append(total / scale)
        keep_row = [True] * len(scores) if mask is None else list(mask[i])
        if not any(keep_row):                    # every key blocked: the file's fill value makes
            scores = [0.0] * len(scores)         # all scores equal, so the row comes out uniform
            keep_row = [True] * len(scores)
        top = max(s for s, m in zip(scores, keep_row) if m)
        exps = [math.exp(s - top) if m else 0.0 for s, m in zip(scores, keep_row)]
        z = sum(exps)
        w = [e / z for e in exps]
        weights.append(w)
        output.append([sum(w[j] * v[j][c] for j in range(len(v))) for c in range(len(v[0]))])
    return output, weights


def softmax_naive(xs):
    """exp(x_i) / sum_j exp(x_j) exactly as the formula is written. Overflows for large x."""
    exps = [math.exp(x) for x in xs]
    z = sum(exps)
    return [e / z for e in exps]


def softmax_stable(xs):
    """The same value, computed after subtracting the largest entry."""
    top = max(xs)
    exps = [math.exp(x - top) for x in xs]
    z = sum(exps)
    return [e / z for e in exps]


# --------------------------------------------------------------------------- measurements
def variance_table(dks=(1, 4, 16, 64, 256, 1024), n=20000, seed=0):
    """Sample variance of q.k and of q.k/sqrt(d_k) for standard-normal q and k."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    for dk in dks:
        q = torch.randn(n, dk, generator=g, dtype=torch.float64)
        k = torch.randn(n, dk, generator=g, dtype=torch.float64)
        dot = (q * k).sum(-1)
        rows.append((dk, dot.mean().item(), dot.var().item(), (dot / math.sqrt(dk)).var().item()))
    return rows


def saturation_table(dks=(4, 16, 64, 256, 1024), n_keys=8, trials=2000, seed=0):
    """Mean largest softmax weight and mean size of the softmax Jacobian, unscaled and scaled."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    for dk in dks:
        q = torch.randn(trials, 1, dk, generator=g, dtype=torch.float64)
        k = torch.randn(trials, n_keys, dk, generator=g, dtype=torch.float64)
        raw = (q @ k.transpose(-2, -1)).squeeze(1)              # (trials, n_keys)
        out = [dk]
        for s in (raw, raw / math.sqrt(dk)):
            p = s.softmax(-1)
            jac = torch.diag_embed(p) - p.unsqueeze(-1) * p.unsqueeze(-2)
            out += [p.max(-1).values.mean().item(), jac.flatten(1).norm(dim=1).mean().item()]
        rows.append(tuple(out))
    return rows


def future_experiment(seed=0, position=2, new_token=5, masked=True):
    """Change one decoder input token; report the largest change at each output position.

    Returns a list with one float per target position: max |output difference| there.
    masked=True uses make_tgt_mask (the file's decoder mask); masked=False replaces it by
    the padding mask alone, so nothing hides the future.
    """
    model = common.tiny_model(seed)
    src, tgt, _ = common.tiny_batch()
    changed = tgt.clone()
    changed[0, position] = new_token
    outs = []
    with torch.no_grad():
        src_mask = make_pad_mask(src)
        memory = model.encode(src, src_mask)
        for t in (tgt, changed):
            tmask = make_tgt_mask(t) if masked else make_pad_mask(t)
            outs.append(model.decode(t, memory, src_mask, tmask))
    return (outs[0] - outs[1]).abs().amax(dim=-1)[0].tolist()


def experiment_rows(seeds=(0, 1, 2, 3, 4)):
    """Every (seed, position, replacement token) intervention, with and without the mask."""
    _, tgt, _ = common.tiny_batch()
    rows = []
    for seed in seeds:
        for position in range(tgt.size(1)):
            for new_token in range(1, 8):
                if new_token == int(tgt[0, position]):
                    continue
                for masked in (True, False):
                    d = future_experiment(seed, position, new_token, masked)
                    earlier = max(d[:position]) if position else 0.0
                    rows.append(dict(seed=seed, position=position, new_token=new_token,
                                     masked=masked, earlier_max=earlier,
                                     at_or_after_max=max(d[position:])))
    return rows


def experiment_summary(rows):
    out = {}
    for masked in (True, False):
        sel = [r for r in rows if r["masked"] == masked and r["position"] > 0]
        vals = [r["earlier_max"] for r in sel]
        out["masked" if masked else "unmasked"] = dict(
            interventions=len(sel), min=min(vals), max=max(vals),
            exactly_zero=sum(v == 0.0 for v in vals))
    return out


# --------------------------------------------------------------------------- CLI items
def item_inputs():
    c = enc_call()
    q, k, v, mask = c["q"], c["k"], c["v"], c["mask"]
    print("src tokens:", common.tiny_batch()[0].tolist(), " (0 is <pad>)")
    print("q shape", tuple(q.shape), " k shape", tuple(k.shape), " v shape", tuple(v.shape))
    print("mask shape", tuple(mask.shape), " mask dtype", mask.dtype)
    print("letters: B = 1 (batch), H = 2 (heads), Tq = 4 (queries), Tk = 4 (keys), Dk = 2")
    print()
    for h in (0, 1):
        show(f"q[0, {h}]  (head {h}: one query vector per row)", q[0, h])
        show(f"k[0, {h}]  (head {h}: one key vector per row)", k[0, h])
        show(f"v[0, {h}]  (head {h}: one value vector per row)", v[0, h])
        print()
    print("mask[0, 0] :", mask[0, 0].tolist())


def item_dot():
    c = enc_call()
    q, k = c["q"][0, 0], c["k"][0, 0]
    q0, k1 = q[0].tolist(), k[1].tolist()
    print("query 0 of head 0: q =", row(q0))
    print("key 1 of head 0:   k =", row(k1))
    p0, p1 = q0[0] * k1[0], q0[1] * k1[1]
    print("arithmetic below uses unrounded inputs; displayed operands and results use four decimals")
    print(f"coordinate 0: {f4(q0[0])} * {f4(k1[0])} ≈ {f4(p0)}")
    print(f"coordinate 1: {f4(q0[1])} * {f4(k1[1])} ≈ {f4(p1)}")
    print(f"dot product:  {f4(p0)} + {f4(p1)} ≈ {f4(p0 + p1)}")
    print(f"torch.dot(q, k)                    ≈ {f4(torch.dot(q[0], k[1]))}")
    print(f"scaled: {f4(p0 + p1)} / sqrt(2) ≈ {f4(p0 + p1)} / {math.sqrt(2):.4f} ≈ {f4((p0 + p1) / math.sqrt(2))}")


def item_transpose():
    x = torch.tensor([[1, 2], [3, 4], [5, 6]])
    print("x =", x.tolist(), " shape", tuple(x.shape))
    y = x.transpose(-2, -1)
    print("x.transpose(-2, -1) =", y.tolist(), " shape", tuple(y.shape))
    print("x.transpose(0, 1) is the same here:", torch.equal(y, x.transpose(0, 1)))
    y[0, 0] = 99
    print("after y[0, 0] = 99, x[0, 0] is", int(x[0, 0]), " (a view: same memory)")
    print()
    k = enc_call()["k"]
    print("k shape                  ", tuple(k.shape), "  (B, H, Tk, Dk)")
    print("k.transpose(-2, -1) shape", tuple(k.transpose(-2, -1).shape), "  (B, H, Dk, Tk)")
    print("k.transpose(0, 1) shape  ", tuple(k.transpose(0, 1).shape), "  (H, B, Tk, Dk): wrong pair of axes")
    show("k[0, 0]", k[0, 0])
    show("k.transpose(-2, -1)[0, 0]", k.transpose(-2, -1)[0, 0])


def item_scores():
    c = enc_call()
    q, k = c["q"][0, 0], c["k"][0, 0]
    print("head 0, every entry of Q K^T:  s[i][j] = q[i][0]*k[j][0] + q[i][1]*k[j][1]")
    hand = []
    for i in range(4):
        hand.append([])
        for j in range(4):
            a, b = float(q[i, 0]) * float(k[j, 0]), float(q[i, 1]) * float(k[j, 1])
            hand[-1].append(a + b)
            print(f"  s[{i}][{j}] ≈ {f4(q[i, 0])}*{f4(k[j, 0])} + {f4(q[i, 1])}*{f4(k[j, 1])}"
                  f" ≈ {f4(a)} + {f4(b)} ≈ {f4(a + b)}")
    raw = q @ k.transpose(-2, -1)
    print()
    show("q @ k.transpose(-2, -1), head 0 (raw scores)", raw)
    print("largest |hand - tensor| =", f"{(torch.tensor(hand) - raw).abs().max().item():.1e}")
    print()
    print(f"d_k = q.size(-1) = {c['q'].size(-1)};  math.sqrt(d_k) = {math.sqrt(c['q'].size(-1)):.6f}")
    show("scores = raw / math.sqrt(d_k), head 0", raw / math.sqrt(2))
    full = c["q"] @ c["k"].transpose(-2, -1) / math.sqrt(2)
    print("scores for both heads: shape", tuple(full.shape), " (B, H, Tq, Tk)")


def item_variance():
    print("20000 pairs of vectors per row; every coordinate drawn from N(0, 1); seed 0")
    print(f"{'d_k':>5} {'mean of q.k':>12} {'var of q.k':>11} {'var/d_k':>8} {'var of q.k/sqrt(d_k)':>21}")
    for dk, mean, var, svar in variance_table():
        print(f"{dk:>5} {mean:>+12.3f} {var:>11.2f} {var / dk:>8.3f} {svar:>21.3f}")


def item_saturation():
    print("one query against 8 keys, 2000 trials per row, coordinates from N(0, 1), seed 0")
    print("max w   = mean of the largest attention weight in the row (1/8 = 0.125 if uniform)")
    print("|J|     = mean Frobenius norm of the softmax Jacobian d(weights)/d(scores)")
    print(f"{'d_k':>5} | {'unscaled max w':>14} {'unscaled |J|':>13} | {'scaled max w':>12} {'scaled |J|':>11}")
    for dk, mw, j, smw, sj in saturation_table():
        print(f"{dk:>5} | {mw:>14.4f} {j:>13.6f} | {smw:>12.4f} {sj:>11.6f}")
    print()
    s = torch.tensor([30.0, 10.0, -5.0], dtype=torch.float64, requires_grad=True)
    p = s.softmax(-1)
    p[0].backward()
    print("scores [30, 10, -5]:  weights =", [f"{x:.3e}" for x in p.tolist()])
    print("  d(weight 0)/d(scores) from autograd =", [f"{x:.3e}" for x in s.grad.tolist()])
    pl = p.tolist()
    print("  p0*(1-p0), -p0*p1, -p0*p2 by formula =",
          [f"{x:.3e}" for x in (pl[0] * (1 - pl[0]), -pl[0] * pl[1], -pl[0] * pl[2])])
    s = torch.tensor([3.0, 1.0, -0.5], dtype=torch.float64, requires_grad=True)
    p = s.softmax(-1)
    p[0].backward()
    print("scores [3, 1, -0.5]:  weights =", [f"{x:.3e}" for x in p.tolist()])
    print("  d(weight 0)/d(scores) from autograd =", [f"{x:.3e}" for x in s.grad.tolist()])


def item_mask():
    c = enc_call()
    q, k, mask = c["q"], c["k"], c["mask"]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    print("mask            shape", tuple(mask.shape), mask.tolist())
    print("~mask           shape", tuple((~mask).shape), (~mask).tolist())
    print("torch.finfo(scores.dtype).min =", torch.finfo(scores.dtype).min, " dtype", scores.dtype)
    filled = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    print()
    show("scores before, head 0", scores[0, 0])
    print("scores after masked_fill, head 0   shape", tuple(filled[0, 0].shape))
    for r in filled[0, 0].tolist():
        print("    [" + ", ".join(f4(x) if x > -1e30 else f"{x:.4e}" for x in r) + "]")
    print("column 3 (the <pad> key) is replaced in every row of both heads:",
          bool((filled[..., 3] == torch.finfo(scores.dtype).min).all()))
    print("the original `scores` tensor is unchanged (masked_fill returns a new tensor):",
          bool(scores[0, 0, 0, 3] != torch.finfo(scores.dtype).min))
    print()
    t = torch.tensor([1.0, 2.0, 3.0])
    m = torch.tensor([True, False, True])
    print("three-element example: t =", t.tolist(), " m =", m.tolist())
    print("  t.masked_fill(m, -9.0)  =", t.masked_fill(m, -9.0).tolist(), "  (filled where m is True)")
    print("  t.masked_fill(~m, -9.0) =", t.masked_fill(~m, -9.0).tolist(), "  (filled where m is False)")
    print("  m == 0 gives", (m == 0).tolist(), " and ~m gives", (~m).tolist(), ": the same for a bool mask")


def item_fill_values():
    s = torch.tensor([[2.0, 1.0, 0.5], [2.0, 1.0, 0.5]])
    keep = torch.tensor([[True, True, False], [False, False, False]])
    print("scores =", s.tolist())
    print("keep   =", keep.tolist(), "  (row 1 blocks every key)")
    fills = [("0.0", 0.0), ("-1e9", -1e9), ("finfo.min (the file)", torch.finfo(s.dtype).min),
             ("-inf (the paper)", float("-inf"))]
    for name, val in fills:
        w = s.masked_fill(~keep, val).softmax(-1)
        print(f"fill = {name:<21} row 0 -> {[round(x, 4) for x in w[0].tolist()]}"
              f"   row 1 -> {[round(x, 4) for x in w[1].tolist()]}")
    print()
    print("plain Python, the fully blocked row with -inf:")
    ninf = float("-inf")
    print("  max of the row            =", ninf)
    print("  -inf - (-inf)             =", ninf - ninf)
    print("  math.exp(-inf)            =", math.exp(ninf), " for each entry, so the sum is 0.0")
    try:
        0.0 / 0.0
    except ZeroDivisionError as e:
        print("  0.0 / 0.0 in Python       -> ZeroDivisionError:", e)
    print("  torch.tensor(0.) / 0.     =", (torch.tensor(0.0) / 0.0).item())
    print()
    print("half precision (float16), where the largest number is", torch.finfo(torch.float16).max)
    h = torch.tensor([2.0, 1.0, 0.5], dtype=torch.float16)
    try:
        r = h.masked_fill(torch.tensor([False, False, True]), -1e9)
        print("  masked_fill(..., -1e9) on float16 ->", r.tolist())
    except RuntimeError as e:
        print("  masked_fill(..., -1e9) on float16 -> RuntimeError:", e)
    r = h.masked_fill(torch.tensor([False, False, True]), torch.finfo(h.dtype).min)
    print("  masked_fill(..., torch.finfo(float16).min) ->", r.tolist())
    print()
    c = enc_call()
    blocked = torch.zeros(1, 1, 1, 4, dtype=torch.bool)
    out, attn = scaled_dot_product_attention(c["q"], c["k"], c["v"], blocked)
    print("the file's function with every key blocked: weights of head 0, query 0 =",
          attn[0, 0, 0].tolist(), " any NaN:", bool(attn.isnan().any()))
    print()
    q = torch.full((1, 1, 1, 1), torch.finfo(torch.float16).min, dtype=torch.float16)  # (B,H,Tq,Dk)
    k = torch.ones(1, 1, 2, 1, dtype=torch.float16)  # (B,H,Tk,Dk)
    v = torch.tensor([[[[2.0], [8.0]]]], dtype=torch.float16)  # (B,H,Tk,Dk)
    keep = torch.tensor([[[[True, False]]]])  # (B,H,Tq,Tk)
    out, attn = scaled_dot_product_attention(q, k, v, keep)  # (B,H,Tq,Dk), (B,H,Tq,Tk)
    print("finite float16 counterexample: q =", q.flatten().tolist(), "keys =", k.flatten().tolist())
    print("  raw scores =", (q @ k.transpose(-2, -1)).flatten().tolist(), "keep =", keep.flatten().tolist())
    print("  values =", v.flatten().tolist(), "weights =", attn.flatten().tolist(), "output =", out.item())
    print()
    model = common.tiny_model(0)
    src = common.tiny_batch()[0]  # (B,S)
    a, b = torch.tensor([[0, 1, 6]]), torch.tensor([[0, 1, 5]])  # (B,T) each
    with torch.no_grad():
        src_mask = make_pad_mask(src)  # (B,1,1,S)
        memory = model.encode(src, src_mask)  # (B,S,D)
        out_a = model.decode(a, memory, src_mask, make_tgt_mask(a))  # (B,T,D)
        weights_a = model.decoder.layers[0].self_attn.attn.clone()  # (B,H,T,T)
        out_b = model.decode(b, memory, src_mask, make_tgt_mask(b))  # (B,T,D)
    target = torch.tensor([[1, 6, 2]])  # (B,T), shifted target for a
    print("left-padded decoder inputs:", a.tolist(), "and", b.tolist())
    print("  row 0 mask =", make_tgt_mask(a)[0, 0, 0].tolist())
    print("  row 0 weights =", [round(x, 4) for x in weights_a[0, 0, 0].tolist()])
    print("  largest decoder change at position 0:", f"{(out_a - out_b)[0, 0].abs().max().item():.6f}")
    print("  shifted targets =", target.tolist(), "; loss keeps target != 0:", (target != 0).tolist())


def item_softmax():
    c = enc_call()
    q, k = c["q"], c["k"]
    scores = (q @ k.transpose(-2, -1) / math.sqrt(2))[0, 0, 0]
    s = scores.tolist()
    print("head 0, query 0, scaled scores:", row(s), " key 3 is <pad> and is blocked")
    big = torch.finfo(torch.float32).min
    print(f"after the mask: [{f4(s[0])}, {f4(s[1])}, {f4(s[2])}, {big:.4e}]")
    exps = [math.exp(x) for x in s[:3]] + [0.0]
    for j in range(3):
        print(f"  exp({f4(s[j])}) ≈ {exps[j]:.4f}")
    print(f"  exp({big:.4e}) = {math.exp(big)}")
    z = sum(exps)
    print(f"  sum ≈ {exps[0]:.4f} + {exps[1]:.4f} + {exps[2]:.4f} + 0 ≈ {z:.4f}")
    for j in range(4):
        print(f"  weight[{j}] ≈ {exps[j]:.4f} / {z:.4f} ≈ {exps[j] / z:.4f}")
    print(f"  the four weights add to {sum(e / z for e in exps):.4f}")
    print("tensor row attn[0, 0, 0] =", [round(x, 4) for x in c["attn"][0, 0, 0].tolist()])
    print()
    show("attn[0, 0] (head 0: one row per query, one column per key)", c["attn"][0, 0])
    print("row sums   :", [round(x, 4) for x in c["attn"][0, 0].sum(-1).tolist()])
    print("column sums:", [round(x, 4) for x in c["attn"][0, 0].sum(-2).tolist()])
    wrong = (q @ k.transpose(-2, -1) / math.sqrt(2)).masked_fill(~c["mask"], big).softmax(dim=-2)
    print("with dim=-2 by mistake, row sums:", [round(x, 4) for x in wrong[0, 0].sum(-1).tolist()],
          " column sums:", [round(x, 4) for x in wrong[0, 0].sum(-2).tolist()])


def item_overflow():
    xs = [1000.0, 999.0, 998.0]
    print("scores:", xs)
    try:
        softmax_naive(xs)
    except OverflowError as e:
        print("softmax_naive  -> OverflowError:", e)
    print("softmax_stable ->", [round(x, 4) for x in softmax_stable(xs)])
    print("softmax_stable([2, 1, 0]) ->", [round(x, 4) for x in softmax_stable([2.0, 1.0, 0.0])],
          " (same weights: only differences between scores matter)")
    t = torch.tensor(xs)
    print("torch, formula as written: exp(t) =", t.exp().tolist(), "-> exp(t)/exp(t).sum() =",
          (t.exp() / t.exp().sum()).tolist())
    print("torch, t.softmax(-1)              =", [round(x, 4) for x in t.softmax(-1).tolist()])


def item_dropout():
    c = enc_call()
    attn = c["attn"]
    drop0 = torch.nn.Dropout(0.0)
    print("the tiny model uses nn.Dropout(0.0):  dropout(attn) equals attn exactly:",
          torch.equal(drop0(attn), attn))
    torch.manual_seed(0)
    drop = torch.nn.Dropout(0.5)
    drop.train()
    d = drop(attn)
    show("attn[0, 0] before dropout", attn[0, 0])
    show("after nn.Dropout(0.5) in training mode (seed 0)", d[0, 0])
    print("row sums after dropout:", [round(x, 4) for x in d[0, 0].sum(-1).tolist()])
    print("survivors are multiplied by 1/(1-p) =", 1 / (1 - 0.5))
    drop.eval()
    print("the same layer in eval mode returns its input unchanged:", torch.equal(drop(attn), attn))
    torch.manual_seed(1)
    q = torch.ones(1, 1, 1, 1)  # (B,H,Tq,Dk)
    k = torch.ones(1, 1, 2, 1)  # (B,H,Tk,Dk)
    v = torch.tensor([[[[2.0], [8.0]]]])  # (B,H,Tk,Dk)
    mask = torch.tensor([[[[True, False]]]])  # (B,H,Tq,Tk)
    out, weights = scaled_dot_product_attention(q, k, v, mask, drop.train())  # (B,H,Tq,Dk), (B,H,Tq,Tk)
    print("one allowed value 2.0; training dropout p=0.5, seed 1:")
    print("  weights after dropout:", weights.flatten().tolist(), "output:", out.item())


def item_mix():
    c = enc_call()
    w = c["attn"][0, 0, 0].tolist()
    v = c["v"][0, 0].tolist()
    print("head 0, query 0: weights =", [round(x, 4) for x in w])
    for j in range(4):
        print(f"  value {j}: v[{j}] = {row(v[j])}")
    out = []
    for cdim in range(2):
        terms = [w[j] * v[j][cdim] for j in range(4)]
        print(f"  output coordinate {cdim} ≈ " + " + ".join(f"{w[j]:.4f}*{f4(v[j][cdim])}" for j in range(4)))
        print("                      ≈ " + " + ".join(f4(t) for t in terms) + f" ≈ {f4(sum(terms))}")
        out.append(sum(terms))
    print("by hand:           ", row(out))
    print("tensor out[0, 0, 0]:", row(c["out"][0, 0, 0].tolist()))
    print()
    show("out[0, 0] = attn[0, 0] @ v[0, 0]", c["out"][0, 0])
    lo, hi = c["v"][0, 0, :3].min(0).values, c["v"][0, 0, :3].max(0).values
    print("each output coordinate lies between the smallest and largest unblocked value coordinate:",
          bool(((c["out"][0, 0] >= lo - 1e-6) & (c["out"][0, 0] <= hi + 1e-6)).all()))


def item_returns():
    c = enc_call()
    result = scaled_dot_product_attention(c["q"], c["k"], c["v"], c["mask"])
    print("type of the result:", type(result).__name__, " length:", len(result))
    out, attn = result
    print("out  shape", tuple(out.shape), " (B, H, Tq, Dk)")
    print("attn shape", tuple(attn.shape), " (B, H, Tq, Tk)")
    print("default arguments: mask=None, dropout=None ->")
    out2, attn2 = scaled_dot_product_attention(c["q"], c["k"], c["v"])
    show("  attn[0, 0] with no mask (the <pad> key now gets weight)", attn2[0, 0])
    m = capture()[1].encoder.layers[0].self_attn
    print("the caller keeps the weights: model.encoder.layers[0].self_attn.attn shape",
          tuple(m.attn.shape) if m.attn is not None else None)


def item_padmask():
    src = common.tiny_batch()[0]
    print("tokens              =", src.tolist(), " shape", tuple(src.shape), " (B, S)")
    a = src != 0
    print("tokens != 0         =", a.tolist(), " shape", tuple(a.shape), " dtype", a.dtype)
    b = a.unsqueeze(1)
    print(".unsqueeze(1)       =", b.tolist(), " shape", tuple(b.shape))
    cc = b.unsqueeze(2)
    print(".unsqueeze(2)       =", cc.tolist(), " shape", tuple(cc.shape), " (B, 1, 1, S)")
    print("make_pad_mask(src) equal to that:", torch.equal(make_pad_mask(src), cc))
    two = torch.tensor([[3, 5, 4, 0], [6, 0, 0, 0]])
    print("a batch of two sentences", two.tolist(), "->", make_pad_mask(two).tolist(),
          " shape", tuple(make_pad_mask(two).shape))
    print("pad_idx=7 instead:  ", make_pad_mask(torch.tensor([[3, 7, 7]]), pad_idx=7).tolist())


def item_broadcast():
    a = torch.tensor([[1], [2], [3]])
    b = torch.tensor([10, 20])
    print("a shape", tuple(a.shape), "+ b shape", tuple(b.shape), "->", tuple((a + b).shape))
    print("  line the shapes up from the right:   a: 3 1")
    print("                                       b:   2")
    print("  a + b =", (a + b).tolist())
    try:
        torch.zeros(3, 2) + torch.zeros(3)
    except RuntimeError as e:
        print("zeros(3, 2) + zeros(3) -> RuntimeError:", e)
    print()
    c = enc_call()
    scores = c["q"] @ c["k"].transpose(-2, -1)
    mask = c["mask"]
    print("scores shape:", tuple(scores.shape), "  (B, H, Tq, Tk)")
    print("mask shape:  ", tuple(mask.shape), "  (B, 1, 1, S)")
    print("broadcast shape:", tuple(torch.broadcast_shapes(scores.shape, mask.shape)))
    e = mask.expand(scores.shape)
    show("mask.expand(1, 2, 4, 4)[0, 0]: the one row is repeated for every query", e[0, 0])
    print("the same for head 1:", torch.equal(e[0, 0], e[0, 1]))
    print()
    two_d = torch.tensor([[True, True, True, False], [True, False, False, False], [True, True, False, False]])
    try:
        torch.zeros(3, 2, 4, 4).masked_fill(~two_d, -1.0)
    except RuntimeError as err:
        print("a (3, 4) mask against (3, 2, 4, 4) scores -> RuntimeError:", err)
    sq = torch.tensor([[True, True, True, False], [True, False, False, False],
                       [True, True, False, False], [True, True, True, True]])
    r = torch.zeros(4, 2, 4, 4).masked_fill(~sq, -1.0)
    print("a (4, 4) mask against (4, 2, 4, 4) scores -> no error, shape", tuple(r.shape))
    print("  sentence 0 has 3 real tokens, yet query row 1 of sentence 0 is", r[0, 0, 1].tolist())
    print("  (the batch axis was matched against the query axis: silently wrong)")


def item_causal():
    one = torch.ones(3, 3, dtype=torch.bool)
    show("torch.ones(3, 3, dtype=torch.bool)", one)
    low = torch.tril(one)
    show("torch.tril(...)", low)
    m = make_causal_mask(3)
    print("make_causal_mask(3) shape", tuple(m.shape), " dtype", m.dtype, " device", m.device)
    for i in range(3):
        allowed = [j for j in range(3) if low[i, j]]
        print(f"  row {i}: position {i} may look at positions {', '.join(map(str, allowed))}")
    print("entry [i][j] is True exactly when j <= i:",
          all(bool(low[i, j]) == (j <= i) for i in range(3) for j in range(3)))
    print("torch.tril on numbers:", torch.tril(torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])).tolist())
    print("make_causal_mask(1) =", make_causal_mask(1).tolist())


def item_tgtmask():
    tgt = common.tiny_batch()[1]
    print("tgt_in =", tgt.tolist(), " (no padding)")
    p, c = make_pad_mask(tgt), make_causal_mask(tgt.size(1), tgt.device)
    print("make_pad_mask(tgt)    shape", tuple(p.shape), p.tolist())
    print("make_causal_mask(3)   shape", tuple(c.shape))
    m = make_tgt_mask(tgt)
    print("make_tgt_mask(tgt)    shape", tuple(m.shape), " (B, 1, T, T)")
    show("make_tgt_mask(tgt)[0, 0]", m[0, 0])
    print()
    padded = torch.tensor([[1, 6, 7], [1, 6, 0]])
    print("a batch whose second sentence ends in <pad>:", padded.tolist())
    p = make_pad_mask(padded)
    m = make_tgt_mask(padded)
    print("pad mask shape", tuple(p.shape), "& causal mask shape", tuple(c.shape), "-> shape", tuple(m.shape))
    show("sentence 0", m[0, 0])
    show("sentence 1 (column 2 is <pad>: blocked in every row)", m[1, 0])
    print("three-element `&`:", (torch.tensor([True, True, False]) & torch.tensor([True, False, False])).tolist())
    dec = capture()[0][1]
    print("the decoder's self-attention received this mask: shape", tuple(dec["mask"].shape))
    show("decoder self-attention weights, head 0", dec["attn"][0, 0])


def item_future():
    print("tgt_in A = [1, 6, 7]; tgt_in B = [1, 6, 5]: only position 2 (the last one) differs")
    for masked in (True, False):
        d = future_experiment(masked=masked)
        label = "with make_tgt_mask   " if masked else "causal mask removed  "
        print(label, "largest |A - B| at positions 0, 1, 2:", [f"{x:.6f}" for x in d])
        print("                      positions 0 and 1 bit-identical:", d[0] == 0.0 and d[1] == 0.0)
    print()
    rows = experiment_rows()
    s = experiment_summary(rows)
    print("all interventions on positions 1 and 2, 6 replacement tokens each, model seeds 0-4:")
    for key in ("masked", "unmasked"):
        r = s[key]
        print(f"  {key:<9} {r['interventions']} interventions; change at earlier positions: "
              f"min {r['min']:.6f}, max {r['max']:.6f}; exactly zero in {r['exactly_zero']}")


def item_complexity():
    c = enc_call()
    count = [0]
    attention_loops(c["q"][0, 0].tolist(), c["k"][0, 0].tolist(), c["v"][0, 0].tolist(), count=count)
    print("tiny model, one head: counted multiplications in Q K^T =", count[0],
          " formula Tq*Tk*Dk = 4*4*2 =", 4 * 4 * 2)
    print("both heads: H*Tq*Tk*Dk = 2*4*4*2 =", 2 * 4 * 4 * 2)
    print()
    print("self-attention (Tq = Tk = n), paper base model: H = 8, Dk = 64, so H*Dk = 512 = d_model")
    print(f"{'n':>6} {'score entries n*n':>18} {'multiplications n*n*512':>24} {'ratio to previous':>18}")
    prev = None
    for n in (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048):
        mult = n * n * 512
        ratio = "" if prev is None else f"{mult / prev:.0f}x"
        print(f"{n:>6} {n * n:>18,} {mult:>24,} {ratio:>18}")
        prev = mult
    for n in (8, 16, 32):
        cnt = [0]
        g = torch.Generator().manual_seed(0)
        x = torch.randn(n, 2, generator=g).tolist()
        attention_loops(x, x, x, count=cnt)
        print(f"counted with the loop, n = {n}, Dk = 2: {cnt[0]}  (n*n*2 = {n * n * 2})")


def item_threeways():
    c = enc_call()
    q, k, v, mask = c["q"], c["k"], c["v"], c["mask"]
    out_file, attn_file = scaled_dot_product_attention(q, k, v, mask)
    out_f = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    keep = mask.expand(1, 2, 4, 4)
    worst_out = worst_w = 0.0
    for h in (0, 1):
        o, w = attention_loops(q[0, h].tolist(), k[0, h].tolist(), v[0, h].tolist(), keep[0, h].tolist())
        worst_out = max(worst_out, (torch.tensor(o) - out_file[0, h]).abs().max().item())
        worst_w = max(worst_w, (torch.tensor(w) - attn_file[0, h]).abs().max().item())
        if h == 0:
            print("head 0, query 0 output:")
            print("  the file's function        ", row(out_file[0, 0, 0].tolist()))
            print("  pure-Python loops          ", row(o[0]))
            print("  F.scaled_dot_product_attention", row(out_f[0, 0, 0].tolist()))
    print(f"largest |loops - file| over both heads: output {worst_out:.1e}, weights {worst_w:.1e}")
    print(f"largest |F.scaled_dot_product_attention - file|: output {(out_f - out_file).abs().max().item():.1e}")
    print("F.scaled_dot_product_attention returns", type(out_f).__name__, "(the output only, no weights)")
    print()
    blocked = torch.zeros(1, 1, 1, 4, dtype=torch.bool)
    a = scaled_dot_product_attention(q, k, v, blocked)[0]
    b = F.scaled_dot_product_attention(q, k, v, attn_mask=blocked)
    print("every key blocked:")
    print("  the file's function            ->", row(a[0, 0, 0].tolist()), " (the plain average of the values)")
    print("  F.scaled_dot_product_attention ->", b[0, 0, 0].tolist(), " (torch", torch.__version__.split("+")[0] + ")")
    ref = torch.zeros(1, 1, 1, 4).masked_fill(blocked.logical_not(), float("-inf"))
    ref = ((q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1)) + ref).softmax(-1) @ v
    print("  the reference code on its docs page ->", ref[0, 0, 0].tolist())
    fm = torch.zeros(1, 1, 1, 4).masked_fill(~mask, float("-inf"))
    c2 = F.scaled_dot_product_attention(q, k, v, attn_mask=fm)
    print("a float mask (0 = keep, -inf = block) is ADDED to the scores; same output as the bool mask:",
          torch.allclose(c2, out_f))


def item_mistakes():
    c = enc_call()
    q, k, v, mask = c["q"], c["k"], c["v"], c["mask"]
    print("1. forgetting the transpose:  q @ k")
    try:
        q @ k
    except RuntimeError as e:
        print("   RuntimeError:", e)
    print("2. a 0/1 integer mask instead of a boolean mask:")
    im = mask.long()
    print("   ~tensor([1, 1, 1, 0]) =", (~im)[0, 0, 0].tolist(), " (bitwise NOT of integers, not True/False)")
    try:
        scaled_dot_product_attention(q, k, v, im)
    except RuntimeError as e:
        print("   RuntimeError:", e)
    print("3. the mask convention inverted (True = block, as nn.MultiheadAttention uses):")
    _, w = scaled_dot_product_attention(q, k, v, ~mask)
    print("   weights of head 0, query 0:", [round(x, 4) for x in w[0, 0, 0].tolist()],
          " (all weight on the <pad> key, no error)")
    print("4. dividing by d_k instead of sqrt(d_k): score[0][0] becomes",
          f4((q @ k.transpose(-2, -1) / q.size(-1))[0, 0, 0, 0]), "instead of",
          f4((q @ k.transpose(-2, -1) / math.sqrt(q.size(-1)))[0, 0, 0, 0]))
    print("5. torch.triu instead of torch.tril for the causal mask:")
    up = torch.triu(torch.ones(3, 3, dtype=torch.bool))
    for i in range(3):
        print(f"   row {i}: position {i} may look at positions",
              ", ".join(str(j) for j in range(3) if up[i, j]))
    print("6. `and` instead of `&` between two mask tensors:")
    try:
        make_pad_mask(torch.tensor([[1, 6, 7]])) and make_causal_mask(3)
    except RuntimeError as e:
        print("   RuntimeError:", e)


ITEMS = {
    "inputs": item_inputs, "dot": item_dot, "transpose": item_transpose, "scores": item_scores,
    "variance": item_variance, "saturation": item_saturation, "mask": item_mask,
    "fill_values": item_fill_values, "softmax": item_softmax, "overflow": item_overflow,
    "dropout": item_dropout, "mix": item_mix, "returns": item_returns, "padmask": item_padmask,
    "broadcast": item_broadcast, "causal": item_causal, "tgtmask": item_tgtmask,
    "future": item_future, "complexity": item_complexity, "threeways": item_threeways,
    "mistakes": item_mistakes,
}


def run_item(name: str) -> str:
    """The exact text `part2.py <name>` prints."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ITEMS[name]()
    return buf.getvalue()


# --------------------------------------------------------------------------- experiment + check
def _refuse_runs(out: Path) -> None:
    resolved = out.resolve()
    if resolved.is_relative_to((ROOT / "runs").resolve()):
        raise SystemExit("refusing to write under runs/: that is author evidence. Use work/day0/transformer_lbl/part2")


def cmd_experiment(out: Path, seeds) -> int:
    _refuse_runs(out)
    rows = experiment_rows(tuple(seeds))
    summary = experiment_summary(rows)
    out.mkdir(parents=True, exist_ok=True)
    payload = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), seeds=list(seeds),
                   torch=torch.__version__, summary=summary, rows=rows)
    (out / "results.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    lines = ["| mask | interventions | min change earlier | max change earlier | exactly zero |",
             "|---|---:|---:|---:|---:|"]
    for key in ("masked", "unmasked"):
        r = summary[key]
        lines.append(f"| {key} | {r['interventions']} | {r['min']:.6f} | {r['max']:.6f} | {r['exactly_zero']} |")
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"wrote {out / 'results.json'} and {out / 'results.md'}")
    return 0


def check_dir(d: Path) -> list[str]:
    """Problems with a reader's artefact folder; an empty list means done."""
    problems = []
    res = d / "results.json"
    if not res.is_file():
        return [f"{res} is missing: run `part2.py experiment --out {d}`"]
    ref = REFERENCE / "results.json"
    if ref.is_file() and res.read_bytes() == ref.read_bytes():
        problems.append("results.json is a byte copy of the author's reference: run the experiment yourself")
    try:
        s = json.loads(res.read_text(encoding="utf-8"))["summary"]
        if not (s["masked"]["max"] == 0.0 and s["unmasked"]["min"] > 0.0):
            problems.append("results.json does not show: masked max == 0 and unmasked min > 0")
    except (ValueError, KeyError, TypeError) as e:
        problems.append(f"results.json unreadable: {e!r}")
    mine = d / "my_attention.py"
    if not mine.is_file():
        problems.append(f"{mine} is missing: your own loop version of attention")
    else:
        ns: dict = {}
        try:
            exec(compile(mine.read_text(encoding="utf-8"), str(mine), "exec", dont_inherit=True), ns)
            c = enc_call()
            keep = c["mask"].expand(1, 2, 4, 4)
            o, w = ns["my_attention"](c["q"][0, 1].tolist(), c["k"][0, 1].tolist(),
                                      c["v"][0, 1].tolist(), keep[0, 1].tolist())
            if (torch.tensor(o) - c["out"][0, 1]).abs().max().item() > 1e-5:
                problems.append("my_attention output differs from the file's function on head 1")
            if (torch.tensor(w) - c["attn"][0, 1]).abs().max().item() > 1e-5:
                problems.append("my_attention weights differ from the file's function on head 1")
        except Exception as e:  # the reader's file may fail in any way
            problems.append(f"my_attention.py failed: {e!r}")
    log = d / "log.md"
    text = log.read_text(encoding="utf-8") if log.is_file() else ""
    scored = [ln for ln in text.splitlines() if ln.startswith("Prediction score:")]
    if not scored or not any(w in scored[0] for w in ("hit", "near", "miss")) or "hit / near" in scored[0]:
        problems.append(f"{log} needs a line 'Prediction score: hit' (or near, or miss), not the blank template")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("item", help="an item name, `list`, `all`, `experiment` or `check`")
    ap.add_argument("path", nargs="?", help="folder for `check`")
    ap.add_argument("--out", help="folder for `experiment` (under work/)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    a = ap.parse_args(argv)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if a.item == "list":
        print("\n".join(ITEMS))
    elif a.item == "all":
        for name in ITEMS:
            print(f"===== {name} =====")
            ITEMS[name]()
            print()
    elif a.item == "experiment":
        if not a.out:
            ap.error("experiment needs --out work/day0/transformer_lbl/part2")
        return cmd_experiment(Path(a.out), a.seeds)
    elif a.item == "check":
        if not a.path:
            ap.error("check needs a folder")
        problems = check_dir(Path(a.path))
        for p in problems:
            print("not done:", p)
        if not problems:
            print("ok")
        return 1 if problems else 0
    elif a.item in ITEMS:
        ITEMS[a.item]()
    else:
        ap.error(f"unknown item {a.item!r}; try `list`")
    return 0


if __name__ == "__main__":
    sys.exit(main())
