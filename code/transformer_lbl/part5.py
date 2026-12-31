#!/usr/bin/env python3
"""part5.py -- transcripts for "The Transformer, line by line", part 5.

Lesson: tutorial/00_transformer_line_by_line_5_decoder_and_full_model.md
Source lines taught: code/transformer.py 176-210 (DecoderLayer, Decoder) and 265-314
(the Transformer class).

Every transcript the lesson quotes is printed by one named item of this file:

    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py --list
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py cross-attention
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py all

The model is the section's shared tiny Transformer (`common.tiny_model()`), the batch is
`common.tiny_batch()`. Nothing is copied from code/transformer.py: every function here
calls the model's own modules. Importing this file writes nothing and no named item writes
a file. Only `part5.py experiment --out DIR` writes (one results.json, never under runs/):

    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py experiment --src 3 5 0 0 --out work/day0/transformer_lbl/part5
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part5.py experiment --check work/day0/transformer_lbl/part5
"""
from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402  (also puts code/ on sys.path)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import transformer as tr  # noqa: E402

NAMES = {0: "<pad>", 1: "<bos>", 2: "<eos>"}


# ------------------------------------------------------------------ formatting helpers
def tok(i: int) -> str:
    """A token id with its name, for example '1 <bos>' or '6'."""
    i = int(i)
    return f"{i} {NAMES[i]}" if i in NAMES else str(i)


def vec(t, nd: int = 4) -> str:
    t = t.detach() if hasattr(t, "detach") else t
    return "[" + " ".join(f"{float(v):+.{nd}f}" for v in t.reshape(-1)) + "]"


def mat(t, nd: int = 4, indent: str = "  ") -> str:
    """A 2-D tensor, one row per line, fixed decimals."""
    return "\n".join(indent + vec(row, nd) for row in t)


def shape(t) -> str:
    return str(tuple(t.shape))


def exactly_equal(a, b) -> bool:
    """Same shape and exact numerical entries, as tested by torch.equal."""
    return bool(torch.equal(a, b))


# ------------------------------------------------------------------ the unfolded model
@torch.no_grad()
def unfolded(model, src, tgt, src_mask=None, tgt_mask=None, cross_mask=None,
             skip_cross: bool = False, memory_override=None):
    """`model(src, tgt)` taken apart into named steps (post-LN configuration only).

    Each step calls the model's own submodule, so no arithmetic is re-implemented here.
    Returns a dict in execution order. The optional arguments exist for the lesson's
    experiments: another decoder mask, another cross-attention mask, a decoder with
    sublayer 2 skipped, or a replaced encoder output.
    """
    assert not model.cfg.pre_norm, "the unfolded trace is written for the paper's post-LN order"
    pad = model.cfg.pad_idx
    s = {}
    s["src_mask"] = tr.make_pad_mask(src, pad) if src_mask is None else src_mask
    s["tgt_mask"] = tr.make_tgt_mask(tgt, pad) if tgt_mask is None else tgt_mask
    cross_mask = s["src_mask"] if cross_mask is None else cross_mask

    # ---- encode
    s["src_emb"] = model.src_embed(src)
    x = s["src_pos"] = model.pos_enc(s["src_emb"])
    for n, layer in enumerate(model.encoder.layers):
        a = s[f"enc{n}_self_attn"] = layer.self_attn(x, x, x, s["src_mask"])
        x = s[f"enc{n}_after_sub1"] = layer.sub1.norm(x + layer.sub1.dropout(a))
        f = s[f"enc{n}_ffn"] = layer.ffn(x)
        x = s[f"enc{n}_after_sub2"] = layer.sub2.norm(x + layer.sub2.dropout(f))
    memory = s["memory"] = model.encoder.norm(x)
    if memory_override is not None:
        memory = s["memory"] = memory_override

    # ---- decode
    s["tgt_emb"] = model.tgt_embed(tgt)
    y = s["tgt_pos"] = model.pos_enc(s["tgt_emb"])
    for n, layer in enumerate(model.decoder.layers):
        a = s[f"dec{n}_self_attn"] = layer.self_attn(y, y, y, s["tgt_mask"])
        s[f"dec{n}_self_weights"] = layer.self_attn.attn
        y = s[f"dec{n}_after_sub1"] = layer.sub1.norm(y + layer.sub1.dropout(a))
        if not skip_cross:
            c = s[f"dec{n}_cross_attn"] = layer.cross_attn(y, memory, memory, cross_mask)
            s[f"dec{n}_cross_weights"] = layer.cross_attn.attn
            y = s[f"dec{n}_after_sub2"] = layer.sub2.norm(y + layer.sub2.dropout(c))
        f = s[f"dec{n}_ffn"] = layer.ffn(y)
        y = s[f"dec{n}_after_sub3"] = layer.sub3.norm(y + layer.sub3.dropout(f))
    s["dec_out"] = model.decoder.norm(y)

    # ---- generate
    s["logits"] = model.generator(s["dec_out"])
    return s


def setup():
    model = common.tiny_model()
    src, tgt_in, tgt_out = common.tiny_batch()
    return model, src, tgt_in, tgt_out


def untied_twin():
    """The same seed and configuration with share_embeddings=False.

    Tying happens AFTER `_init_weights()`, and it draws no random numbers, so this model
    holds exactly the three matrices the tied model had one line before it tied them.
    """
    torch.manual_seed(0)
    cfg = dataclasses.replace(common.tiny_config(), share_embeddings=False)
    model = tr.Transformer(cfg)
    model.eval()
    return model


def numel(module) -> int:
    return sum(p.numel() for p in module.parameters())


# ====================================================================== the items
def item_batch():
    _, src, tgt_in, tgt_out = setup()
    full = torch.cat([tgt_in, tgt_out[:, -1:]], dim=1)
    out = []
    out.append(f"src     = {src.tolist()}   shape {shape(src)} = (B, S)")
    out.append(f"tgt_in  = {tgt_in.tolist()}      shape {shape(tgt_in)} = (B, T)")
    out.append(f"tgt_out = {tgt_out.tolist()}      shape {shape(tgt_out)} = (B, T)")
    out.append("")
    out.append(f"the whole target sentence   = {full[0].tolist()}   ({', '.join(tok(i) for i in full[0])})")
    out.append(f"tgt_in  = whole[:-1]        = {full[0, :-1].tolist()}      equals tgt_in:  {exactly_equal(full[:, :-1], tgt_in)}")
    out.append(f"tgt_out = whole[1:]         = {full[0, 1:].tolist()}      equals tgt_out: {exactly_equal(full[:, 1:], tgt_out)}")
    return "\n".join(out)


def item_teacher_forcing():
    _, src, tgt_in, tgt_out = setup()
    mask = tr.make_tgt_mask(tgt_in, 0)
    out = [f"tgt_mask shape {shape(mask)} = (B, 1, T, T); True = may look", ""]
    for row in mask[0, 0]:
        out.append("  [" + " ".join(f"{str(bool(v)):<5}" for v in row) + "]")
    out.append("")
    out.append("position t | decoder input tgt_in[t] | positions it may see | tokens it may see | label tgt_out[t]")
    for t in range(tgt_in.size(1)):
        seen = [j for j in range(tgt_in.size(1)) if mask[0, 0, t, j]]
        toks = [int(tgt_in[0, j]) for j in seen]
        out.append(f"    {t}      | {tok(tgt_in[0, t]):<23} | {str(seen):<20} | {str(toks):<17} | {tok(tgt_out[0, t])}")
    return "\n".join(out)


def item_layer_init():
    model, *_ = setup()
    layer = model.decoder.layers[0]
    out = [f"type(layer) = {type(layer).__name__}", ""]
    out.append("attribute    class                      parameters")
    total = 0
    for name, child in layer.named_children():
        n = numel(child)
        total += n
        out.append(f"{name:<12} {type(child).__name__:<26} {n:>4}")
    out.append(f"{'':<12} {'one DecoderLayer':<26} {total:>4}")
    out.append("")
    out.append("name inside the layer            shape     numel")
    for name, p in layer.named_parameters():
        out.append(f"{name:<32} {shape(p):<9} {p.numel():>4}")
    out.append(f"{'sum':<42} {numel(layer):>4}")
    return "\n".join(out)


def item_three_element_lambda():
    out = []
    double = lambda y: 2 * y                      # noqa: E731
    out.append("double = lambda y: 2 * y")
    out.append(f"double(3)            -> {double(3)}")
    out.append(f"type(double)         -> {type(double).__name__}")

    def apply(x, f):
        return x + f(x)
    out.append("")
    out.append("def apply(x, f): return x + f(x)")
    out.append(f"apply(3, double)     -> {apply(3, double)}      (3 + 2*3)")
    scale = 10
    out.append("")
    out.append("scale = 10")
    out.append(f"apply(3, lambda y: scale * y) -> {apply(3, lambda y: scale * y)}   (3 + 10*3; the lambda reads `scale` from outside)")
    v = torch.tensor([1.0, 2.0, 3.0])
    out.append("")
    out.append("v = torch.tensor([1., 2., 3.])")
    out.append(f"apply(v, lambda y: y * y)     -> {apply(v, lambda y: y * y).tolist()}")
    return "\n".join(out)


def item_sublayer1():
    model, src, tgt_in, _ = setup()
    s = unfolded(model, src, tgt_in)
    y0, w, a, y1 = s["tgt_pos"], s["dec0_self_weights"], s["dec0_self_attn"], s["dec0_after_sub1"]
    out = []
    out.append(f"x (decoder input: embeddings + positions)   shape {shape(y0)} = (B, T, D)")
    out.append(mat(y0[0]))
    out.append("")
    out.append(f"self-attention weights   shape {shape(w)} = (B, H, T, T)")
    for h in range(w.size(1)):
        out.append(f" head {h}  (row = target position asking, column = target position looked at)")
        out.append(mat(w[0, h]))
    upper = torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1)
    out.append("")
    out.append(f"largest weight above the diagonal (a look at the future): {float(w[0][:, upper].max()):.1f}")
    out.append(f"row sums, head 0: {vec(w[0, 0].sum(-1))}")
    out.append("")
    out.append(f"self_attn(y, y, y, tgt_mask)   shape {shape(a)} = (B, T, D)")
    out.append(mat(a[0]))
    out.append("")
    out.append(f"x after sub1 = LayerNorm(x + self_attn(...))   shape {shape(y1)} = (B, T, D)")
    out.append(mat(y1[0]))
    return "\n".join(out)


def _cross_parts(model, s):
    """Head-0 queries and keys of the decoder's cross-attention, from the model's own layers."""
    ca = model.decoder.layers[0].cross_attn
    y1, memory = s["dec0_after_sub1"], s["memory"]
    with torch.no_grad():
        q = ca._split(ca.w_q(y1))      # (B, H, T, Dk)
        k = ca._split(ca.w_k(memory))  # (B, H, S, Dk)
    return q, k


def item_cross_attention():
    model, src, tgt_in, _ = setup()
    s = unfolded(model, src, tgt_in)
    w, c, y2, memory = s["dec0_cross_weights"], s["dec0_cross_attn"], s["dec0_after_sub2"], s["memory"]
    out = []
    out.append(f"x (after sub1)   shape {shape(s['dec0_after_sub1'])} = (B, T, D)   -> the QUERY")
    out.append(f"memory           shape {shape(memory)} = (B, S, D)   -> the KEY and the VALUE")
    out.append(mat(memory[0]))
    out.append("")
    out.append(f"src      = {src.tolist()}")
    out.append(f"src_mask = {s['src_mask'].tolist()}   shape {shape(s['src_mask'])} = (B, 1, 1, S)")
    out.append("")
    out.append(f"cross-attention weights   shape {shape(w)} = (B, H, T, S)")
    cols = "          " + "".join(f"src {j}={tok(src[0, j]):<7}"[:9].ljust(9) for j in range(src.size(1)))
    for h in range(w.size(1)):
        out.append(f" head {h}  (row = target position asking, column = source position looked at)")
        out.append("             s=0     s=1     s=2     s=3")
        for t in range(w.size(2)):
            out.append(f"  t={t}  " + vec(w[0, h, t]))
    del cols
    out.append("")
    out.append(f"column s=3 (the padded source position), both heads: {w[0, :, :, 3].tolist()}")
    out.append(f"is every entry of that column exactly 0.0?  {bool((w[0, :, :, 3] == 0).all())}")
    out.append(f"row sums, head 0: {vec(w[0, 0].sum(-1))}")
    out.append("")
    out.append(f"cross_attn(y, memory, memory, src_mask)   shape {shape(c)} = (B, T, D)")
    out.append(mat(c[0]))
    out.append("")
    out.append(f"x after sub2 = LayerNorm(x + cross_attn(...))   shape {shape(y2)} = (B, T, D)")
    out.append(mat(y2[0]))
    return "\n".join(out)


def cross_row_by_hand(model, s, head: int = 0, t: int = 1):
    """One row of the cross-attention matrix, recomputed with Python floats.

    Inputs are the rounded-to-4-decimals query and keys (as a reader would copy them);
    returns (lines, weights_from_rounded_inputs, weights_from_the_model).
    """
    q, k = _cross_parts(model, s)
    qv = [round(float(v), 4) for v in q[0, head, t]]
    keys = [[round(float(v), 4) for v in k[0, head, j]] for j in range(k.size(2))]
    keep = [bool(v) for v in s["src_mask"][0, 0, 0]]
    root = math.sqrt(q.size(-1))
    lines = [f"query  q = (W_q x[{t}] + b_q), head {head} half: [{qv[0]:+.4f} {qv[1]:+.4f}]"]
    for j, kv in enumerate(keys):
        lines.append(f"key  k_{j} = (W_k memory[{j}] + b_k), head {head} half: [{kv[0]:+.4f} {kv[1]:+.4f}]")
    lines.append("")
    lines.append(f"score_j = (q . k_j) / sqrt(d_k), with d_k = {q.size(-1)} and sqrt({q.size(-1)}) = {root:.4f}")
    scores = []
    for j, kv in enumerate(keys):
        p0, p1 = qv[0] * kv[0], qv[1] * kv[1]
        sc = (p0 + p1) / root
        scores.append(sc)
        lines.append(f"  s={j}: ({qv[0]:+.4f})({kv[0]:+.4f}) + ({qv[1]:+.4f})({kv[1]:+.4f}) = {p0:+.4f} + {p1:+.4f} = {p0 + p1:+.4f};  / {root:.4f} = {sc:+.4f}")
    lines.append("")
    lines.append(f"mask row = {keep}: a False column is replaced by the most negative float32,")
    lines.append(f"  torch.finfo(torch.float32).min = {torch.finfo(torch.float32).min:.4e}")
    exps = []
    for j, sc in enumerate(scores):
        if keep[j]:
            e = math.exp(sc)
            lines.append(f"  s={j}: exp({sc:+.4f}) = {e:.4f}")
        else:
            e = 0.0
            lines.append(f"  s={j}: masked; exp(-3.4028e+38) = 0.0 exactly (it underflows)")
        exps.append(e)
    z = sum(exps)
    lines.append(f"sum of the exponentials = {' + '.join(f'{e:.4f}' for e in exps)} = {z:.4f}")
    hand = [e / z for e in exps]
    for j, e in enumerate(exps):
        lines.append(f"  weight s={j}: {e:.4f} / {z:.4f} = {hand[j]:.4f}")
    model_row = s["dec0_cross_weights"][0, head, t]
    lines.append("")
    lines.append(f"by hand : [{' '.join(f'{v:.4f}' for v in hand)}]")
    lines.append(f"model   : [{' '.join(f'{float(v):.4f}' for v in model_row)}]")
    diff = max(abs(h - float(m)) for h, m in zip(hand, model_row))
    lines.append(f"largest difference: {diff:.1e}  (the inputs were rounded to 4 decimals)")
    return lines, hand, model_row


def item_cross_row_by_hand():
    model, src, tgt_in, _ = setup()
    s = unfolded(model, src, tgt_in)
    lines, _, _ = cross_row_by_hand(model, s)
    return "\n".join(lines)


def item_sublayer3():
    model, src, tgt_in, _ = setup()
    s = unfolded(model, src, tgt_in)
    f, y3 = s["dec0_ffn"], s["dec0_after_sub3"]
    out = []
    out.append(f"ffn(x)   shape {shape(f)} = (B, T, D)")
    out.append(mat(f[0]))
    out.append("")
    out.append(f"x after sub3 = LayerNorm(x + ffn(x))   shape {shape(y3)} = (B, T, D)")
    out.append(mat(y3[0]))
    out.append("")
    out.append(f"mean of each row: {vec(y3[0].mean(-1))}")
    out.append(f"biased standard deviation of each row: {vec(y3[0].std(-1, unbiased=False))}")
    return "\n".join(out)


def item_layer_ledger():
    model, src, tgt_in, _ = setup()
    s = unfolded(model, src, tgt_in)
    layer = model.decoder.layers[0]
    with torch.no_grad():
        direct = layer(s["tgt_pos"], s["memory"], s["src_mask"], s["tgt_mask"])
    rows = [
        ("x on entry", "tgt_pos", "(B, T, D)"),
        ("memory", "memory", "(B, S, D)"),
        ("src_mask", "src_mask", "(B, 1, 1, S)"),
        ("tgt_mask", "tgt_mask", "(B, 1, T, T)"),
        ("self_attn(y, y, y, tgt_mask)", "dec0_self_attn", "(B, T, D)"),
        ("  its weights", "dec0_self_weights", "(B, H, T, T)"),
        ("x after sub1", "dec0_after_sub1", "(B, T, D)"),
        ("cross_attn(y, memory, memory, src_mask)", "dec0_cross_attn", "(B, T, D)"),
        ("  its weights", "dec0_cross_weights", "(B, H, T, S)"),
        ("x after sub2", "dec0_after_sub2", "(B, T, D)"),
        ("ffn(x)", "dec0_ffn", "(B, T, D)"),
        ("x after sub3 (returned)", "dec0_after_sub3", "(B, T, D)"),
    ]
    out = [f"{'step':<42} {'shape':<14} letters"]
    for label, key, letters in rows:
        out.append(f"{label:<42} {shape(s[key]):<14} {letters}")
    out.append("")
    out.append(f"layer(x, memory, src_mask, tgt_mask) equals the three unfolded steps exactly: {exactly_equal(direct, s['dec0_after_sub3'])}")
    return "\n".join(out)


def item_ablate_causal():
    """Sublayer 1 with and without the causal mask: does a later token reach an earlier position?"""
    model, src, tgt_in, _ = setup()
    changed = tgt_in.clone()
    changed[0, 2] = 5
    pad_only = tr.make_pad_mask(tgt_in, 0).expand(-1, -1, 3, -1)   # (B, 1, T, T), all True here
    out = [f"decoder input A = {tgt_in.tolist()}    decoder input B = {changed.tolist()}   (only position 2 differs)", ""]
    for label, mask in (("with the causal mask (the code as written)", None),
                        ("with the causal mask removed (every position sees all three)", pad_only)):
        a = unfolded(model, src, tgt_in, tgt_mask=mask)["logits"]
        b = unfolded(model, src, changed, tgt_mask=mask)["logits"]
        d = (a - b).abs().amax(dim=-1)[0]
        out.append(label)
        out.append(f"  largest |logit A - logit B| at position 0, 1, 2: [{float(d[0]):.4f} {float(d[1]):.4f} {float(d[2]):.4f}]")
    return "\n".join(out)


def item_ablate_src_mask():
    """Sublayer 2 with the source padding mask, and with an all-True mask."""
    model, src, tgt_in, _ = setup()
    base = unfolded(model, src, tgt_in)
    all_true = torch.ones_like(base["src_mask"])
    torch.manual_seed(1)
    poisoned = base["memory"].clone()
    poisoned[0, 3] = torch.randn(4) * 5          # overwrite the padded position's vector
    out = ["the padded position's memory vector is replaced by random numbers:"]
    out.append(f"  memory[3] before: {vec(base['memory'][0, 3])}")
    out.append(f"  memory[3] after : {vec(poisoned[0, 3])}")
    out.append("")
    for label, cm in (("cross-attention with src_mask (the code as written)", None),
                      ("cross-attention with an all-True mask", all_true)):
        a = unfolded(model, src, tgt_in, cross_mask=cm)
        b = unfolded(model, src, tgt_in, cross_mask=cm, memory_override=poisoned)
        d = float((a["logits"] - b["logits"]).abs().max())
        w = a["dec0_cross_weights"][0, :, :, 3]
        out.append(label)
        out.append(f"  weight on the padded column, head 0: {vec(w[0])}   head 1: {vec(w[1])}")
        out.append(f"  largest change in any logit when memory[3] is replaced: {d:.4f}   exactly equal: {exactly_equal(a['logits'], b['logits'])}")
    return "\n".join(out)


def item_ablate_no_cross():
    """Skip sublayer 2: the output no longer depends on the source sentence."""
    model, src, tgt_in, _ = setup()
    other = torch.tensor([[7, 6, 3, 4]])
    out = [f"source A = {src.tolist()}    source B = {other.tolist()}    decoder input = {tgt_in.tolist()}", ""]
    for label, skip in (("decoder layer as written (three sublayers)", False),
                        ("decoder layer with sublayer 2 skipped", True)):
        a = unfolded(model, src, tgt_in, skip_cross=skip)["logits"]
        b = unfolded(model, other, tgt_in, skip_cross=skip)["logits"]
        out.append(label)
        out.append(f"  largest |logit(source A) - logit(source B)| = {float((a - b).abs().max()):.4f}   exactly equal: {exactly_equal(a, b)}")
    return "\n".join(out)


def item_mistake_wrong_mask():
    model, src, tgt_in, _ = setup()
    s = unfolded(model, src, tgt_in)
    layer = model.decoder.layers[0]
    out = ["layer.cross_attn(x, memory, memory, tgt_mask)      # tgt_mask where src_mask belongs",
           f"  scores shape (B, H, T, S) = {shape(s['dec0_cross_weights'])}; tgt_mask shape = {shape(s['tgt_mask'])}"]
    try:
        with torch.no_grad():
            layer.cross_attn(s["dec0_after_sub1"], s["memory"], s["memory"], s["tgt_mask"])
        out.append("  no error")
    except RuntimeError as e:
        out.append(f"  RuntimeError: {e}")
    out.append("")
    out.append("layer(memory, x, src_mask, tgt_mask)               # x and memory swapped")
    try:
        with torch.no_grad():
            layer(s["memory"], s["tgt_pos"], s["src_mask"], s["tgt_mask"])
        out.append("  no error")
    except RuntimeError as e:
        out.append(f"  RuntimeError: {e}")
    return "\n".join(out)


def item_three_element_modulelist():
    out = []

    class WithList(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [nn.Linear(1, 1) for _ in range(3)]

    class WithModuleList(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(1, 1) for _ in range(3)])

    torch.manual_seed(0)
    a, b = WithList(), WithModuleList()
    out.append("three nn.Linear(1, 1) layers, 2 parameters each (one weight, one bias)")
    out.append(f"kept in a plain Python list : parameters the module can see = {numel(a)}")
    out.append(f"kept in an nn.ModuleList    : parameters the module can see = {numel(b)}")
    out.append(f"len(b.layers) = {len(b.layers)}; type(b.layers[0]) = {type(b.layers[0]).__name__}")
    out.append("names: " + ", ".join(n for n, _ in b.named_parameters()))
    try:
        torch.optim.Adam(a.parameters())
    except ValueError as e:
        out.append(f"Adam(a.parameters()): ValueError: {e}")
    return "\n".join(out)


def item_three_element_deepcopy():
    import copy
    out = []
    a = [1, [2, 3]]
    b = a
    c = copy.deepcopy(a)
    b[1][0] = 99
    out.append("a = [1, [2, 3]];  b = a;  c = copy.deepcopy(a);  b[1][0] = 99")
    out.append(f"a = {a}    (changed: b is the same object, `b is a` is {b is a})")
    out.append(f"c = {c}     (unchanged: a separate copy, `c is a` is {c is a}, `c[1] is a[1]` is {c[1] is a[1]})")
    torch.manual_seed(0)
    lin = nn.Linear(2, 1)
    twin = copy.deepcopy(lin)
    out.append("")
    out.append("lin = nn.Linear(2, 1);  twin = copy.deepcopy(lin)")
    out.append(f"twin.weight is lin.weight -> {twin.weight is lin.weight};  equal values -> {exactly_equal(twin.weight, lin.weight)}")
    with torch.no_grad():
        twin.weight += 1.0
    out.append(f"after twin.weight += 1:  lin.weight = {vec(lin.weight)}   twin.weight = {vec(twin.weight)}")
    return "\n".join(out)


def item_decoder_stack():
    model, src, tgt_in, _ = setup()
    dec = model.decoder
    out = [f"type(model.decoder.layers) = {type(dec.layers).__name__}; len = {len(dec.layers)}",
           f"type(model.decoder.norm)   = {type(dec.norm).__name__}   (cfg.pre_norm = {model.cfg.pre_norm})",
           f"parameters in model.decoder = {numel(dec)}", ""]
    s = unfolded(model, src, tgt_in)
    with torch.no_grad():
        direct = dec(s["tgt_pos"], s["memory"], s["src_mask"], s["tgt_mask"])
    out.append(f"decoder(x, memory, src_mask, tgt_mask) shape {shape(direct)} = (B, T, D)")
    out.append(f"equals layer 0's output, passed through nn.Identity: {exactly_equal(direct, s['dec0_after_sub3'])}")
    ident = nn.Identity()
    v = torch.tensor([1.0, 2.0, 3.0])
    out.append(f"nn.Identity()(tensor([1., 2., 3.])) -> {ident(v).tolist()}; same object: {ident(v) is v}")
    out.append("")
    torch.manual_seed(0)
    two = tr.Decoder(dataclasses.replace(common.tiny_config(), n_layers=2))
    w0, w1 = two.layers[0].self_attn.w_q.weight, two.layers[1].self_attn.w_q.weight
    out.append("a Decoder with n_layers = 2:")
    out.append(f"  len(layers) = {len(two.layers)}; parameters = {numel(two)} = 2 x {numel(two.layers[0])}")
    out.append(f"  layers[0] is layers[1] -> {two.layers[0] is two.layers[1]}")
    out.append(f"  layers[0].self_attn.w_q.weight is layers[1].self_attn.w_q.weight -> {w0 is w1}")
    out.append(f"  same numbers in the two w_q matrices -> {exactly_equal(w0, w1)}")
    out.append(f"  layers[0] w_q row 0: {vec(w0[0])}")
    out.append(f"  layers[1] w_q row 0: {vec(w1[0])}")
    out.append("")
    torch.manual_seed(0)
    pre = tr.Decoder(dataclasses.replace(common.tiny_config(), pre_norm=True))
    out.append("a Decoder with pre_norm = True:")
    out.append(f"  type(norm) = {type(pre.norm).__name__}; parameters = {numel(pre)} = {numel(pre.layers[0])} + {numel(pre.norm)}")
    return "\n".join(out)


def item_attributes():
    model, *_ = setup()
    out = ["attribute    class                 parameters reached through it"]
    for name, child in model.named_children():
        out.append(f"{name:<12} {type(child).__name__:<21} {numel(child):>4}")
    out.append("")
    out.append(f"model.cfg = {model.cfg}")
    out.append("")
    out.append(f"buffer pos_enc.pe: shape {shape(model.pos_enc.pe)} = (1, max_len, D); requires_grad = {model.pos_enc.pe.requires_grad}; counted as a parameter: {'pos_enc.pe' in dict(model.named_parameters())}")
    return "\n".join(out)


def item_generator():
    model, src, tgt_in, _ = setup()
    g = model.generator
    s = unfolded(model, src, tgt_in)
    manual = s["dec_out"] @ g.weight.T
    out = [f"model.generator = {g}",
           f"generator.weight shape {shape(g.weight)} = (V, D);  generator.bias = {g.bias}", ""]
    out.append(f"decoder output   shape {shape(s['dec_out'])} = (B, T, D)")
    out.append(f"logits = generator(decoder output)   shape {shape(s['logits'])} = (B, T, V)")
    out.append(f"dec_out @ generator.weight.T equals generator(dec_out) exactly: {exactly_equal(manual.detach(), s['logits'])}")
    return "\n".join(out)


def item_three_element_linear():
    lin = nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.tensor([[1.0, 0.0, 2.0], [0.0, -1.0, 1.0]]))
    x = torch.tensor([1.0, 2.0, 3.0])
    out = ["lin = nn.Linear(3, 2, bias=False)        # 3 numbers in, 2 numbers out",
           f"lin.weight (set by hand), shape {shape(lin.weight)} = (out_features, in_features):",
           mat(lin.weight, 1),
           f"lin.bias = {lin.bias}",
           "x = [1., 2., 3.]",
           f"lin(x) = {lin(x).tolist()}",
           "  output 0 = (1)(1) + (0)(2) + (2)(3) = 1 + 0 + 6 = 7",
           "  output 1 = (0)(1) + (-1)(2) + (1)(3) = 0 - 2 + 3 = 1",
           f"number of parameters = {numel(lin)}"]
    return "\n".join(out)


def item_tying_identity():
    model, *_ = setup()
    a, b, c = model.src_embed.lut.weight, model.tgt_embed.lut.weight, model.generator.weight
    out = ["TIED model (share_embeddings=True)"]
    out.append(f"  model.tgt_embed.lut.weight is model.src_embed.lut.weight -> {b is a}")
    out.append(f"  model.generator.weight     is model.src_embed.lut.weight -> {c is a}")
    out.append(f"  the three id() values are equal -> {id(a) == id(b) == id(c)}")
    out.append(f"  shape {shape(a)} = (V, D); type = {type(a).__name__}")
    names = [n for n, _ in model.named_parameters()]
    out.append(f"  'src_embed.lut.weight' in named_parameters() -> {'src_embed.lut.weight' in names}")
    out.append(f"  'tgt_embed.lut.weight' in named_parameters() -> {'tgt_embed.lut.weight' in names}")
    out.append(f"  'generator.weight'     in named_parameters() -> {'generator.weight' in names}")
    out.append(f"  count_parameters(model) = {tr.count_parameters(model)}")
    u = untied_twin()
    a, b, c = u.src_embed.lut.weight, u.tgt_embed.lut.weight, u.generator.weight
    out.append("")
    out.append("UNTIED twin (same seed, share_embeddings=False)")
    out.append(f"  tgt_embed.lut.weight is src_embed.lut.weight -> {b is a}")
    out.append(f"  generator.weight     is src_embed.lut.weight -> {c is a}")
    out.append(f"  three different id() values -> {len({id(a), id(b), id(c)}) == 3}")
    out.append(f"  count_parameters(twin) = {tr.count_parameters(u)}")
    out.append(f"  difference = {tr.count_parameters(u) - tr.count_parameters(model)} = 2 x V x D = 2 x 8 x 4")
    return "\n".join(out)


def item_three_element_identity():
    out = []
    a = [1, 2, 3]
    b = a
    c = [1, 2, 3]
    out.append("a = [1, 2, 3];  b = a;  c = [1, 2, 3]")
    out.append(f"b is a -> {b is a}      c is a -> {c is a}      c == a -> {c == a}")
    out.append(f"id(b) == id(a) -> {id(b) == id(a)}      id(c) == id(a) -> {id(c) == id(a)}")
    b[0] = 99
    out.append("b[0] = 99")
    out.append(f"a = {a}      c = {c}")
    return "\n".join(out)


def tied_gradients():
    """Gradient of one cross-entropy on the tiny batch: tied model, and the untied twin's three parts."""
    model, src, tgt_in, tgt_out = setup()
    loss = F.cross_entropy(model(src, tgt_in).view(-1, 8), tgt_out.view(-1))
    loss.backward()
    u = untied_twin()
    # give the twin the tied model's numbers in all three places, so only the wiring differs
    with torch.no_grad():
        u.tgt_embed.lut.weight.copy_(u.src_embed.lut.weight)
        u.generator.weight.copy_(u.src_embed.lut.weight)
    loss_u = F.cross_entropy(u(src, tgt_in).view(-1, 8), tgt_out.view(-1))
    loss_u.backward()
    return model, loss, u, loss_u


def item_tying_gradient():
    model, loss, u, loss_u = tied_gradients()
    w = model.src_embed.lut.weight
    g = w.grad
    gs, gt, gg = u.src_embed.lut.weight.grad, u.tgt_embed.lut.weight.grad, u.generator.weight.grad
    out = [f"loss on the tied model   = {float(loss.detach()):.6f}",
           f"loss on the untied twin  = {float(loss_u.detach()):.6f}   (same numbers in three separate matrices)", ""]
    out.append("TIED model: one tensor, so one gradient")
    out.append(f"  model.generator.weight.grad is model.src_embed.lut.weight.grad -> {model.generator.weight.grad is g}")
    out.append("  grad, shape (V, D) = (8, 4):")
    out.append(mat(g, 4, "    "))
    out.append("")
    out.append("UNTIED twin: three tensors, three gradients")
    out.append("  rows that are not all zero in each gradient:")
    for label, t in (("src_embed.lut.weight.grad", gs), ("tgt_embed.lut.weight.grad", gt), ("generator.weight.grad    ", gg)):
        rows = [i for i in range(8) if bool((t[i] != 0).any())]
        out.append(f"    {label}: rows {rows}")
    total = gs + gt + gg
    out.append(f"  largest |tied grad - (src grad + tgt grad + generator grad)| = {float((g - total).abs().max()):.1e}")
    out.append("")
    before = w.detach().clone()
    with torch.no_grad():
        model.generator.weight -= 0.1 * model.generator.weight.grad     # one step, written through the generator
    out.append("one gradient-descent step written through the generator:  model.generator.weight -= 0.1 * grad")
    out.append(f"  src_embed.lut.weight[6] before: {vec(before[6])}")
    out.append(f"  src_embed.lut.weight[6] after : {vec(model.src_embed.lut.weight[6])}")
    out.append(f"  tgt_embed.lut.weight[6] after : {vec(model.tgt_embed.lut.weight[6])}")
    out.append(f"  the embedding changed although the step named only the generator: {not exactly_equal(before, model.src_embed.lut.weight)}")
    return "\n".join(out)


def logit_by_hand(model, s, t: int = 0, v: int = 6):
    d = [round(float(x), 4) for x in s["dec_out"][0, t]]
    e = [round(float(x), 4) for x in model.src_embed.lut.weight.detach()[v]]
    prods = [a * b for a, b in zip(d, e)]
    hand = sum(prods)
    lines = [f"decoder output at position {t}:        d = [{' '.join(f'{x:+.4f}' for x in d)}]",
             f"embedding row of token {v}:           e = [{' '.join(f'{x:+.4f}' for x in e)}]",
             "",
             f"logit[{t}][{v}] = d . e",
             "  = " + " + ".join(f"({a:+.4f})({b:+.4f})" for a, b in zip(d, e)),
             "  = " + " + ".join(f"({p:+.4f})" for p in prods),
             f"  = {hand:+.4f}",
             "",
             f"model: logits[0, {t}, {v}] = {float(s['logits'][0, t, v]):+.4f}",
             f"difference: {abs(hand - float(s['logits'][0, t, v])):.1e}  (the inputs were rounded to 4 decimals)"]
    return lines, hand


def item_logit_by_hand():
    model, src, tgt_in, _ = setup()
    s = unfolded(model, src, tgt_in)
    lines, _ = logit_by_hand(model, s)
    head = [f"the shared matrix E = model.src_embed.lut.weight, shape {shape(model.src_embed.lut.weight)} = (V, D)",
            mat(model.src_embed.lut.weight), ""]
    return "\n".join(head + lines)


def item_mistake_tying():
    out = []
    cfg = dataclasses.replace(common.tiny_config(), tgt_vocab=10)
    out.append("Transformer(TransformerConfig(src_vocab=8, tgt_vocab=10, ..., share_embeddings=True))")
    try:
        tr.Transformer(cfg)
        out.append("  no error")
    except AssertionError as e:
        out.append(f"  AssertionError: {e}")
    model, *_ = setup()
    out.append("")
    out.append("model.generator.weight = torch.zeros(8, 4)        # a plain tensor, not an nn.Parameter")
    try:
        model.generator.weight = torch.zeros(8, 4)
        out.append("  no error")
    except TypeError as e:
        out.append(f"  TypeError: {e}")
    out.append("")
    out.append("model.generator.weight = nn.Parameter(model.src_embed.lut.weight.clone())   # a copy, not the same object")
    model.generator.weight = nn.Parameter(model.src_embed.lut.weight.clone())
    out.append(f"  equal numbers today -> {exactly_equal(model.generator.weight, model.src_embed.lut.weight)}")
    out.append(f"  same object         -> {model.generator.weight is model.src_embed.lut.weight}")
    out.append(f"  count_parameters    -> {tr.count_parameters(model)}   (32 more than the tied 464)")
    return "\n".join(out)


def item_named_parameters():
    u = untied_twin()
    out = ["what the loop in _init_weights sees (the model one line before tying)", "",
           f"{'name':<38} {'shape':<8} dim  p.dim() > 1   'lut' in name   initialiser"]
    for name, p in u.named_parameters():
        if p.dim() > 1:
            init = "normal_(std=D**-0.5)" if "lut" in name else "xavier_uniform_"
        else:
            init = "left alone"
        out.append(f"{name:<38} {shape(p):<8} {p.dim():>3}  {str(p.dim() > 1):<12}  {str('lut' in name):<14}  {init}")
    n2 = sum(1 for _, p in u.named_parameters() if p.dim() > 1)
    out.append("")
    out.append(f"{len(list(u.named_parameters()))} tensors: {n2} with dim 2 (re-initialised), {len(list(u.named_parameters())) - n2} with dim 1 (biases and LayerNorm vectors, left alone)")
    return "\n".join(out)


def xavier_rows(model):
    """(name, fan_out, fan_in, bound, largest |w|) for every Xavier-initialised matrix."""
    rows = []
    for name, p in model.named_parameters():
        if p.dim() > 1 and "lut" not in name:
            fan_out, fan_in = p.shape
            bound = math.sqrt(6.0 / (fan_in + fan_out))
            rows.append((name, fan_out, fan_in, bound, float(p.detach().abs().max())))
    return rows


def item_xavier_measure():
    u = untied_twin()
    out = ["measured on the untied twin (share_embeddings=False): there generator.weight keeps its own Xavier draw",
           f"{'matrix':<36} {'shape (out, in)':<16} bound = sqrt(6/(in+out))   largest |w|   inside"]
    ok = True
    for name, fo, fi, bound, mx in xavier_rows(u):
        ok &= mx <= bound
        out.append(f"{name:<36} ({fo}, {fi}){'':<10} sqrt(6/{fi + fo}) = {bound:.4f}       {mx:.4f}        {mx <= bound}")
    out.append("")
    out.append(f"every Xavier-initialised entry lies inside its bound: {ok}")
    out.append("")
    out.append("one matrix in full, decoder.layers.0.cross_attn.w_q.weight (bound 0.8660):")
    out.append(mat(u.decoder.layers[0].cross_attn.w_q.weight.detach()))
    out.append("")
    out.append("biases and LayerNorm vectors keep PyTorch's defaults:")
    ln = u.decoder.layers[0].sub1.norm
    b = u.decoder.layers[0].self_attn.w_q.bias
    out.append(f"  LayerNorm weight = {ln.weight.tolist()}   bias = {ln.bias.tolist()}")
    out.append(f"  a Linear(4, 4) bias = {vec(b.detach())}   (default U(-1/sqrt(4), 1/sqrt(4)) = U(-0.5, 0.5); largest |b| = {float(b.detach().abs().max()):.4f})")
    return "\n".join(out)


def xavier_statistics():
    """Numeric checks of the derivation, on matrices large enough for stable statistics."""
    torch.manual_seed(0)
    res = {}
    u = torch.empty(2_000_000).uniform_(-0.5, 0.5)
    res["uniform_var"] = float(u.var())
    w = torch.empty(512, 512)
    nn.init.xavier_uniform_(w)
    res["sq_bound"] = math.sqrt(6 / 1024)
    res["sq_max"] = float(w.abs().max())
    res["sq_var"] = float(w.var())
    res["sq_target"] = 2 / 1024
    x = torch.randn(4000, 512)
    res["sq_forward"] = float((x @ w.T).var() / x.var())
    g = torch.randn(4000, 512)
    res["sq_backward"] = float((g @ w).var() / g.var())
    w2 = torch.empty(1024, 256)          # 256 in, 1024 out
    nn.init.xavier_uniform_(w2)
    x2 = torch.randn(4000, 256)
    g2 = torch.randn(4000, 1024)
    res["rect_var"] = float(w2.var())
    res["rect_target"] = 2 / (256 + 1024)
    res["rect_forward"] = float((x2 @ w2.T).var() / x2.var())
    res["rect_backward"] = float((g2 @ w2).var() / g2.var())
    return res


def item_xavier_derivation_check():
    r = xavier_statistics()
    out = ["1. variance of U(-a, a) is a^2/3.  a = 0.5: a^2/3 = 0.25/3 = 0.083333",
           f"   2,000,000 samples of U(-0.5, 0.5): measured variance = {r['uniform_var']:.6f}", "",
           "2. a square matrix, 512 in and 512 out, xavier_uniform_:",
           f"   bound sqrt(6/1024) = {r['sq_bound']:.6f}; largest |w| = {r['sq_max']:.6f}",
           f"   target variance 2/1024 = {r['sq_target']:.6f}; measured = {r['sq_var']:.6f}",
           f"   forward:  Var(output) / Var(input)  = {r['sq_forward']:.4f}   (theory n_in  x Var(W) = 512 x 2/1024 = 1)",
           f"   backward: Var(grad in) / Var(grad out) = {r['sq_backward']:.4f}   (theory n_out x Var(W) = 512 x 2/1024 = 1)", "",
           "3. a rectangular matrix, 256 in and 1024 out, xavier_uniform_:",
           f"   target variance 2/1280 = {r['rect_target']:.6f}; measured = {r['rect_var']:.6f}",
           f"   forward:  Var(output) / Var(input)  = {r['rect_forward']:.4f}   (theory 256 x 2/1280 = 0.4)",
           f"   backward: Var(grad in) / Var(grad out) = {r['rect_backward']:.4f}   (theory 1024 x 2/1280 = 1.6)"]
    return "\n".join(out)


def item_embedding_init():
    u = untied_twin()
    e = u.src_embed.lut.weight.detach()
    out = [f"std asked for: D ** -0.5 = 4 ** -0.5 = {4 ** -0.5}", "",
           "src_embed.lut.weight after _init_weights, shape (8, 4) = (V, D):",
           mat(e), "",
           f"measured over these 32 numbers: mean = {float(e.mean()):+.4f}, standard deviation = {float(e.std()):.4f}",
           f"row 0 (the <pad> row): {vec(e[0])}   all zero: {bool((e[0] == 0).all())}", ""]
    torch.manual_seed(0)
    big = torch.empty(37000, 512)
    nn.init.normal_(big, mean=0.0, std=512 ** -0.5)
    out.append("the base model's size, V = 37000 and D = 512:")
    out.append(f"  std asked for 512 ** -0.5 = {512 ** -0.5:.6f}; measured = {float(big.std()):.6f}")
    out.append(f"  after the forward pass multiplies by sqrt(512) = {math.sqrt(512):.4f}: measured std = {float((big * math.sqrt(512)).std()):.4f}")
    return "\n".join(out)


def item_init_order():
    model, *_ = setup()
    u = untied_twin()
    out = ["STATE 1: after self._init_weights(), before the `if cfg.share_embeddings:` block",
           "(the untied twin holds exactly this state: same seed, same random draws)", ""]
    for name in ("src_embed.lut.weight", "tgt_embed.lut.weight", "generator.weight"):
        p = dict(u.named_parameters())[name].detach()
        kind = "N(0, 0.5)" if "lut" in name else "Xavier U(-0.7071, 0.7071)"
        out.append(f"  {name:<22} row 6 = {vec(p[6])}   drawn from {kind}")
    ids = {id(dict(u.named_parameters())[n]) for n in ("src_embed.lut.weight", "tgt_embed.lut.weight", "generator.weight")}
    out.append(f"  number of different objects among the three: {len(ids)}")
    out.append("")
    out.append("STATE 2: after the two tying assignments (the tied model)")
    for name, p in (("src_embed.lut.weight", model.src_embed.lut.weight),
                    ("tgt_embed.lut.weight", model.tgt_embed.lut.weight),
                    ("generator.weight", model.generator.weight)):
        out.append(f"  {name:<22} row 6 = {vec(p.detach()[6])}")
    ids = {id(model.src_embed.lut.weight), id(model.tgt_embed.lut.weight), id(model.generator.weight)}
    out.append(f"  number of different objects among the three: {len(ids)}")
    out.append("")
    same = exactly_equal(model.src_embed.lut.weight, u.src_embed.lut.weight)
    out.append(f"the survivor is the matrix drawn for src_embed: {same}")
    others = [n for n, _ in model.named_parameters() if n != "src_embed.lut.weight"]
    um = dict(u.named_parameters())
    mm = dict(model.named_parameters())
    out.append(f"every other parameter ({len(others)} tensors) is exactly equal in the tied model and the twin: {all(exactly_equal(mm[n], um[n]) for n in others)}")
    out.append(f"largest |generator.weight| in the tied model = {float(model.generator.weight.detach().abs().max()):.4f}; Xavier's bound for an (8, 4) matrix = {math.sqrt(6 / 12):.4f}")
    out.append("")
    out.append("the base model (V = 37000, D = 512): what the output layer's standard deviation is, and what Xavier would have given")
    out.append(f"  inherited from the embedding: 512 ** -0.5 = {512 ** -0.5:.5f}")
    a = math.sqrt(6 / (37000 + 512))
    out.append(f"  Xavier for a (37000, 512) matrix: bound sqrt(6/37512) = {a:.5f}, std = bound/sqrt(3) = {a / math.sqrt(3):.5f}")
    out.append(f"  ratio = {512 ** -0.5 / (a / math.sqrt(3)):.2f}")
    return "\n".join(out)


def item_mistake_dim():
    model, *_ = setup()
    out = ["nn.init.xavier_uniform_(bias)       # what `p.dim() > 1` protects against"]
    b = model.decoder.layers[0].ffn.w_1.bias
    out.append(f"  bias shape {shape(b)}, bias.dim() = {b.dim()}")
    try:
        nn.init.xavier_uniform_(b)
        out.append("  no error")
    except ValueError as e:
        out.append(f"  ValueError: {e}")
    return "\n".join(out)


LEDGER = [
    ("src", None, "(B, S)"), ("tgt", None, "(B, T)"),
    ("src_mask", "src_mask", "(B, 1, 1, S)"),
    ("tgt_mask", "tgt_mask", "(B, 1, T, T)"),
    ("src_embed(src)", "src_emb", "(B, S, D)"),
    ("pos_enc(...)", "src_pos", "(B, S, D)"),
    ("encoder layer 0, self_attn", "enc0_self_attn", "(B, S, D)"),
    ("encoder layer 0, after sub1", "enc0_after_sub1", "(B, S, D)"),
    ("encoder layer 0, ffn", "enc0_ffn", "(B, S, D)"),
    ("encoder layer 0, after sub2", "enc0_after_sub2", "(B, S, D)"),
    ("memory = encoder.norm(...)", "memory", "(B, S, D)"),
    ("tgt_embed(tgt)", "tgt_emb", "(B, T, D)"),
    ("pos_enc(...)", "tgt_pos", "(B, T, D)"),
    ("decoder layer 0, self_attn", "dec0_self_attn", "(B, T, D)"),
    ("decoder layer 0, after sub1", "dec0_after_sub1", "(B, T, D)"),
    ("decoder layer 0, cross_attn", "dec0_cross_attn", "(B, T, D)"),
    ("decoder layer 0, after sub2", "dec0_after_sub2", "(B, T, D)"),
    ("decoder layer 0, ffn", "dec0_ffn", "(B, T, D)"),
    ("decoder layer 0, after sub3", "dec0_after_sub3", "(B, T, D)"),
    ("decoder.norm(...)", "dec_out", "(B, T, D)"),
    ("logits = generator(...)", "logits", "(B, T, V)"),
]


def item_encode():
    model, src, tgt_in, _ = setup()
    s = unfolded(model, src, tgt_in)
    with torch.no_grad():
        memory = model.encode(src, s["src_mask"])
    out = [f"src = {src.tolist()}   shape {shape(src)} = (B, S)", ""]
    out.append(f"step 1  a = model.src_embed(src)          shape {shape(s['src_emb'])} = (B, S, D)")
    out.append(mat(s["src_emb"][0]))
    out.append(f"step 2  b = model.pos_enc(a)              shape {shape(s['src_pos'])} = (B, S, D)")
    out.append(mat(s["src_pos"][0]))
    out.append(f"step 3  memory = model.encoder(b, src_mask)   shape {shape(s['memory'])} = (B, S, D)")
    out.append(mat(s["memory"][0]))
    out.append("")
    out.append(f"model.encode(src, src_mask) equals step 3 exactly: {exactly_equal(memory, s['memory'])}")
    return "\n".join(out)


def item_decode():
    model, src, tgt_in, _ = setup()
    s = unfolded(model, src, tgt_in)
    with torch.no_grad():
        dec = model.decode(tgt_in, s["memory"], s["src_mask"], s["tgt_mask"])
    out = [f"tgt = {tgt_in.tolist()}   shape {shape(tgt_in)} = (B, T)", ""]
    out.append(f"step 1  a = model.tgt_embed(tgt)          shape {shape(s['tgt_emb'])} = (B, T, D)")
    out.append(mat(s["tgt_emb"][0]))
    out.append(f"step 2  b = model.pos_enc(a)              shape {shape(s['tgt_pos'])} = (B, T, D)")
    out.append(mat(s["tgt_pos"][0]))
    out.append(f"step 3  out = model.decoder(b, memory, src_mask, tgt_mask)   shape {shape(s['dec_out'])} = (B, T, D)")
    out.append(mat(s["dec_out"][0]))
    out.append("")
    out.append(f"model.decode(tgt, memory, src_mask, tgt_mask) equals step 3 exactly: {exactly_equal(dec, s['dec_out'])}")
    return "\n".join(out)


def item_forward_ledger():
    model, src, tgt_in, _ = setup()
    s = unfolded(model, src, tgt_in)
    out = [f"{'#':>2}  {'step':<30} {'shape':<14} letters"]
    for n, (label, key, letters) in enumerate(LEDGER, start=1):
        t = {"src": src, "tgt": tgt_in}[label] if key is None else s[key]
        out.append(f"{n:>2}  {label:<30} {shape(t):<14} {letters}")
    with torch.no_grad():
        direct = model(src, tgt_in)
    out.append("")
    out.append(f"model(src, tgt_in) equals the unfolded logits exactly (torch.equal): {exactly_equal(direct, s['logits'])}")
    out.append(f"largest absolute difference: {float((direct - s['logits']).abs().max())}")
    return "\n".join(out)


def item_logits():
    model, src, tgt_in, tgt_out = setup()
    with torch.no_grad():
        logits = model(src, tgt_in)
    out = [f"logits = model(src, tgt_in)   shape {shape(logits)} = (B, T, V)", "",
           "        token 0  token 1  token 2  token 3  token 4  token 5  token 6  token 7"]
    for t in range(logits.size(1)):
        out.append(f"  t={t}  " + " ".join(f"{float(v):+8.4f}" for v in logits[0, t]))
    out.append("")
    out.append(f"sum of each row: {vec(logits[0].sum(-1))}   (not 1: these are not probabilities)")
    out.append(f"argmax of each row: {logits[0].argmax(-1).tolist()}    labels tgt_out: {tgt_out[0].tolist()}")
    return "\n".join(out)


def softmax_by_hand(logits, t: int = 0):
    z = [round(float(v), 4) for v in logits[0, t]]
    exps = [math.exp(v) for v in z]
    total = sum(exps)
    probs = [e / total for e in exps]
    lines = [f"logits at position {t}: [{' '.join(f'{v:+.4f}' for v in z)}]", ""]
    for v, (zv, e) in enumerate(zip(z, exps)):
        lines.append(f"  token {v}: exp({zv:+.4f}) = {e:.4f}")
    lines.append(f"sum = {' + '.join(f'{e:.4f}' for e in exps)} = {total:.4f}")
    lines.append("")
    for v, (e, p) in enumerate(zip(exps, probs)):
        lines.append(f"  P(token {v}) = {e:.4f} / {total:.4f} = {p:.4f}")
    lines.append(f"sum of the probabilities = {sum(probs):.4f}")
    return lines, probs


def item_softmax_one_position():
    model, src, tgt_in, tgt_out = setup()
    with torch.no_grad():
        logits = model(src, tgt_in)
    lines, probs = softmax_by_hand(logits)
    model_p = logits[0, 0].softmax(-1)
    best = max(range(8), key=lambda v: probs[v])
    lines.append("")
    lines.append(f"model: logits[0, 0].softmax(-1) = [{' '.join(f'{float(p):.4f}' for p in model_p)}]")
    lines.append(f"largest difference from the hand column: {max(abs(a - float(b)) for a, b in zip(probs, model_p)):.1e}")
    lines.append("")
    lines.append(f"most probable token at position 0: {tok(best)} with probability {probs[best]:.4f}")
    lines.append(f"the label tgt_out[0] is {tok(tgt_out[0, 0])}; the model gives it probability {probs[int(tgt_out[0, 0])]:.4f}")
    lines.append(f"a uniform guess over V = 8 tokens would give 1/8 = {1 / 8:.4f}")
    return "\n".join(lines)


def item_not_in_forward():
    model, src, tgt_in, tgt_out = setup()
    whole = torch.cat([tgt_in, tgt_out[:, -1:]], dim=1)
    with torch.no_grad():
        logits = model(src, tgt_in)
        unshifted = model(src, whole)
    out = ["1. no softmax inside forward",
           f"   row sums of model(src, tgt_in): {vec(logits[0].sum(-1))}",
           f"   row sums after .softmax(-1)   : {vec(logits[0].softmax(-1).sum(-1))}", "",
           "2. no loss inside forward",
           f"   type of the return value: {type(logits).__name__}, shape {shape(logits)}; forward never receives tgt_out",
           f"   label_smoothed_loss(logits, tgt_out) = {float(tr.label_smoothed_loss(logits, tgt_out)):.4f}   (computed outside, sibling lesson 6)", "",
           "3. no shift inside forward",
           f"   model(src, {whole.tolist()}) (the whole target, unshifted) returns shape {shape(unshifted)}",
           f"   the labels have shape {shape(tgt_out)}: {unshifted.size(1)} predictions for {tgt_out.size(1)} labels",
           f"   its first three positions equal model(src, tgt_in): {exactly_equal(unshifted[:, :3], logits)}   (the causal mask at work)"]
    return "\n".join(out)


def parameter_table(model):
    """(component, how it is counted, number) rows that add up to count_parameters(model)."""
    enc, dec = model.encoder.layers[0], model.decoder.layers[0]
    mha = numel(enc.self_attn)
    ffn = numel(enc.ffn)
    ln = numel(enc.sub1.norm)
    emb = model.src_embed.lut.weight.numel()
    rows = [
        ("shared matrix (src_embed = tgt_embed = generator)", "V x D = 8 x 4", emb),
        ("pos_enc (a buffer, not a parameter)", "0", numel(model.pos_enc)),
        ("encoder layer: self_attn", "4 x (D x D + D) = 4 x (16 + 4)", mha),
        ("encoder layer: ffn", "(D x d_ff + d_ff) + (d_ff x D + D) = 40 + 36", ffn),
        ("encoder layer: 2 LayerNorms", "2 x (D + D) = 2 x 8", 2 * ln),
        ("encoder.norm (nn.Identity)", "0", numel(model.encoder.norm)),
        ("decoder layer: self_attn", "4 x (16 + 4)", numel(dec.self_attn)),
        ("decoder layer: cross_attn", "4 x (16 + 4)", numel(dec.cross_attn)),
        ("decoder layer: ffn", "40 + 36", numel(dec.ffn)),
        ("decoder layer: 3 LayerNorms", "3 x 8", 3 * ln),
        ("decoder.norm (nn.Identity)", "0", numel(model.decoder.norm)),
    ]
    return rows


def item_parameter_count():
    model, *_ = setup()
    rows = parameter_table(model)
    out = [f"{'component':<52} {'arithmetic':<46} count"]
    for label, how, n in rows:
        out.append(f"{label:<52} {how:<46} {n:>5}")
    total = sum(n for _, _, n in rows)
    out.append(f"{'sum of the rows':<99} {total:>5}")
    out.append(f"{'count_parameters(model)':<99} {tr.count_parameters(model):>5}")
    out.append("")
    out.append(f"encoder total = {numel(model.encoder)}; decoder total = {numel(model.decoder)}; shared matrix = {rows[0][2]}")
    out.append(f"{numel(model.encoder)} + {numel(model.decoder)} + {rows[0][2]} = {numel(model.encoder) + numel(model.decoder) + rows[0][2]}")
    out.append(f"sum over the three attributes separately (src_embed + tgt_embed + generator each count the shared matrix): "
               f"{numel(model.src_embed)} + {numel(model.tgt_embed)} + {numel(model.generator)} = {numel(model.src_embed) + numel(model.tgt_embed) + numel(model.generator)}, "
               f"which is {numel(model.src_embed) + numel(model.tgt_embed) + numel(model.generator) - rows[0][2]} too many")
    return "\n".join(out)


DEFAULT_SRC = (3, 5, 4, 0)


def do_experiment(seeds=(0, 1, 2), src_ids=DEFAULT_SRC):
    """The lesson's experiment: weight on the padded source columns, with and without src_mask.

    For each seed (a different set of random weights) and each arm, measure (a) the attention
    weight that lands on padded source columns and (b) how far any logit moves when the
    encoder output at the padded positions is replaced by random numbers.
    """
    src_ids = [int(i) for i in src_ids]
    if not all(0 <= i < 8 for i in src_ids):
        raise ValueError("source token ids must lie in 0..7 (the tiny vocabulary has 8 tokens)")
    if 0 not in src_ids or all(i == 0 for i in src_ids):
        raise ValueError("the source needs at least one pad (0) and at least one real token")
    if len(src_ids) > 16:
        raise ValueError("the tiny model has positions for at most 16 tokens")
    _, tgt_in, _ = common.tiny_batch()
    src = torch.tensor([src_ids])
    pad = src[0] == 0
    rows = []
    for seed in seeds:
        model = common.tiny_model(seed)
        base = unfolded(model, src, tgt_in)
        all_true = torch.ones_like(base["src_mask"])
        free = unfolded(model, src, tgt_in, cross_mask=all_true)
        torch.manual_seed(100 + seed)
        poisoned = base["memory"].clone()
        poisoned[0, pad] = torch.randn(int(pad.sum()), 4) * 5
        d_mask = float((unfolded(model, src, tgt_in, memory_override=poisoned)["logits"] - base["logits"]).abs().max())
        d_free = float((unfolded(model, src, tgt_in, memory_override=poisoned, cross_mask=all_true)["logits"]
                        - free["logits"]).abs().max())
        rows.append({"seed": int(seed),
                     "pad_weight_masked": float(base["dec0_cross_weights"][0][:, :, pad].max()),
                     "pad_weight_unmasked": float(free["dec0_cross_weights"][0][:, :, pad].sum(-1).mean()),
                     "logit_change_masked": d_mask, "logit_change_unmasked": d_free})
    return rows


def experiment_table(rows) -> str:
    out = ["seed | arm                   | weight on padded columns | largest logit change when padded memory is replaced"]
    for r in rows:
        out.append(f"{r['seed']:>4} | src_mask (as written) | max  {r['pad_weight_masked']:.4f}              | {r['logit_change_masked']:.4f}")
        out.append(f"{r['seed']:>4} | all-True mask         | mean {r['pad_weight_unmasked']:.4f}              | {r['logit_change_unmasked']:.4f}")
    return "\n".join(out)


def item_do_experiment():
    return experiment_table(do_experiment())


def check_experiment(result: dict) -> list[str]:
    """Problems with a reader's results.json; an empty list means the done-when passes."""
    problems = []
    rows = result.get("rows", [])
    if list(result.get("src", [])) == list(DEFAULT_SRC):
        problems.append("src is the lesson's own batch [3, 5, 4, 0]; run it on a source sentence of your own")
    if len({r.get("seed") for r in rows}) < 3:
        problems.append("fewer than three seeds")
    for r in rows:
        if r.get("pad_weight_masked") != 0.0 or r.get("logit_change_masked") != 0.0:
            problems.append(f"seed {r.get('seed')}: the masked arm is not exactly zero")
        if not (r.get("pad_weight_unmasked", 0) > 1e-3 and r.get("logit_change_unmasked", 0) > 1e-3):
            problems.append(f"seed {r.get('seed')}: the unmasked arm shows no effect above 1e-3")
    if not rows:
        problems.append("no rows")
    return problems


def _refuse_runs(path: Path) -> None:
    resolved = path.resolve()
    if (common.ROOT / "runs").resolve() in [resolved, *resolved.parents]:
        raise SystemExit("refusing to write under runs/ (author evidence); use work/day0/transformer_lbl/part5")


def experiment_cli(argv) -> int:
    import argparse
    import json
    ap = argparse.ArgumentParser(prog="part5.py experiment",
                                 description="padded-column experiment on a source sentence of your choice")
    ap.add_argument("--src", type=int, nargs="+", default=list(DEFAULT_SRC), help="source token ids 0..7; 0 is <pad>")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", help="directory for results.json (never under runs/)")
    ap.add_argument("--check", help="directory holding a results.json to check; prints ok or the problems")
    a = ap.parse_args(argv)
    if a.check:
        f = Path(a.check) / "results.json"
        if not f.is_file():
            print(f"missing {f}", file=sys.stderr)
            return 1
        problems = check_experiment(json.loads(f.read_text()))
        print("ok" if not problems else "\n".join(problems))
        return 1 if problems else 0
    torch.set_num_threads(1)
    rows = do_experiment(a.seeds, a.src)
    print(f"src = {a.src}; seeds = {a.seeds}")
    print(experiment_table(rows))
    if a.out:
        out = Path(a.out)
        _refuse_runs(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps({"src": a.src, "seeds": a.seeds, "rows": rows}, indent=1) + "\n")
        print(f"wrote {out / 'results.json'}")
    return 0


ITEMS = {
    "batch": item_batch,
    "teacher-forcing": item_teacher_forcing,
    "layer-init": item_layer_init,
    "three-element-lambda": item_three_element_lambda,
    "sublayer1": item_sublayer1,
    "cross-attention": item_cross_attention,
    "cross-row-by-hand": item_cross_row_by_hand,
    "sublayer3": item_sublayer3,
    "layer-ledger": item_layer_ledger,
    "ablate-causal": item_ablate_causal,
    "ablate-src-mask": item_ablate_src_mask,
    "ablate-no-cross": item_ablate_no_cross,
    "mistake-wrong-mask": item_mistake_wrong_mask,
    "three-element-modulelist": item_three_element_modulelist,
    "three-element-deepcopy": item_three_element_deepcopy,
    "decoder-stack": item_decoder_stack,
    "attributes": item_attributes,
    "three-element-linear": item_three_element_linear,
    "generator": item_generator,
    "three-element-identity": item_three_element_identity,
    "tying-identity": item_tying_identity,
    "tying-gradient": item_tying_gradient,
    "logit-by-hand": item_logit_by_hand,
    "mistake-tying": item_mistake_tying,
    "named-parameters": item_named_parameters,
    "xavier-derivation-check": item_xavier_derivation_check,
    "xavier-measure": item_xavier_measure,
    "embedding-init": item_embedding_init,
    "init-order": item_init_order,
    "mistake-dim": item_mistake_dim,
    "encode": item_encode,
    "decode": item_decode,
    "forward-ledger": item_forward_ledger,
    "logits": item_logits,
    "softmax-one-position": item_softmax_one_position,
    "not-in-forward": item_not_in_forward,
    "parameter-count": item_parameter_count,
    "do-experiment": item_do_experiment,
}


def run(name: str) -> str:
    """The transcript of one named item, exactly as the lesson quotes it."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)     # one thread: the same sums in the same order on every machine
    try:
        return ITEMS[name]()
    finally:
        torch.set_num_threads(before)   # do not leave the setting changed for whoever calls next


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "experiment":
        return experiment_cli(argv[1:])
    if argv[0] == "--list":
        print("\n".join(ITEMS))
        return 0
    names = list(ITEMS) if argv[0] == "all" else argv
    for name in names:
        if name not in ITEMS:
            print(f"unknown item {name!r}; try --list", file=sys.stderr)
            return 2
    for i, name in enumerate(names):
        if len(names) > 1:
            print(("" if i == 0 else "\n") + f"=== {name} ===")
        print(run(name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
