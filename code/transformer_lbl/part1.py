#!/usr/bin/env python3
"""part1.py -- every transcript quoted by "The Transformer, line by line, part 1".

Lesson: tutorial/00_transformer_line_by_line_1_config_embeddings_positions.md
Lines taught: code/transformer.py 23-45 (TransformerConfig), 211-245 (Embeddings,
PositionalEncoding) and 412-427 (count_parameters and the __main__ block).

Each function below is one named item. The lesson shows the body of the function as a
Python block (preceded by PREAMBLE, so the block runs as written from the repository
root) and, under it, exactly what the function prints. Nothing is copied from
code/transformer.py: the functions import it and measure it.

Usage (from the repository root):
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part1.py --list
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part1.py pe_table
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part1.py all
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part1.py experiment
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part1.py check-pe FILE
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part1.py --sync   # refresh the lesson's blocks

Importing this module writes nothing to disk. Only `--sync` writes (the lesson file).
"""
from __future__ import annotations

import contextlib
import inspect
import io
import math
import re
import subprocess
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
ROOT = CODE.parent
for _p in (str(CODE), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import common  # noqa: E402,F401
from common import tiny_batch, tiny_config, tiny_model  # noqa: E402
from transformer import (Embeddings, PositionalEncoding, Transformer,  # noqa: E402
                         TransformerConfig, count_parameters)

LESSON = ROOT / "tutorial" / "00_transformer_line_by_line_1_config_embeddings_positions.md"
OWNED = [(23, 45), (211, 245), (412, 427)]

# The lines every Python block in the lesson starts with, so that it runs as written.
PREAMBLE = '''\
import math, sys
sys.path.insert(0, "code")                      # run from the repository root
import torch
import torch.nn as nn
from transformer import (TransformerConfig, Transformer, Embeddings,
                         PositionalEncoding, count_parameters)
from transformer_lbl.common import tiny_config, tiny_model, tiny_batch
torch.set_printoptions(precision=4, sci_mode=False)
'''
torch.set_printoptions(precision=4, sci_mode=False)


# ============================================================================ configuration
def dataclass_demo():
    from dataclasses import dataclass

    class PlainPoint:                      # an ordinary class: we write __init__ ourselves
        def __init__(self, x=0, y=0):
            self.x = x
            self.y = y

    @dataclass
    class Point:                           # a dataclass: Python writes __init__ for us
        x: int = 0
        y: int = 0

    print("plain class    :", repr(PlainPoint(1, 2)).split(" at ")[0], "at 0x...>")
    print("dataclass      :", Point(1, 2))
    print("defaults       :", Point())
    print("by keyword     :", Point(y=5))
    print("equal by value :", Point(1, 2) == Point(1, 2), "| plain:", PlainPoint(1, 2) == PlainPoint(1, 2))
    import inspect
    print("generated __init__ signature:", inspect.signature(Point.__init__))


def config_fields():
    from dataclasses import fields
    base, big, tiny = TransformerConfig(), TransformerConfig.big(), tiny_config()
    print(f"{'field':<17}{'type':<7}{'base':>7}{'big':>7}{'tiny':>7}")
    for f in fields(TransformerConfig):
        print(f"{f.name:<17}{f.type.__name__:<7}{getattr(base, f.name)!s:>7}"
              f"{getattr(big, f.name)!s:>7}{getattr(tiny, f.name)!s:>7}")
    print("d_k = d_model / n_heads:", base.d_model // base.n_heads,
          big.d_model // big.n_heads, tiny.d_model // tiny.n_heads)


def config_big():
    big = TransformerConfig.big()
    print(big)
    print("type:", type(big).__name__)
    small_vocab_big = TransformerConfig.big(src_vocab=100, tgt_vocab=100)
    print("big with a keyword override:", small_vocab_big.src_vocab, small_vocab_big.d_model)

    def show(**kw):                        # **kw collects keyword arguments into a dict
        return kw
    print("show(a=1, b=2) ->", show(a=1, b=2))
    print("show() ->", show())


def config_mistakes():
    try:
        TransformerConfig.big(d_model=256)
    except TypeError as e:
        print("1. TypeError:", e)
    c = TransformerConfig(512)             # positional: 512 lands in the FIRST field
    print("2. TransformerConfig(512) ->", "src_vocab =", c.src_vocab, "| d_model =", c.d_model)
    c = TransformerConfig(d_model="512")   # the annotation is not enforced
    print("3. d_model stored as", type(c.d_model).__name__, repr(c.d_model))
    try:
        Transformer(TransformerConfig(src_vocab=8, tgt_vocab=8, d_model=6, n_heads=4))
    except AssertionError as e:
        print("4. AssertionError:", e)
    try:
        TransformerConfig(d_modle=512)     # a typing slip in the field name
    except TypeError as e:
        print("5. TypeError:", e)


# ============================================================================ embeddings
def module_init_demo():
    class Good(nn.Module):
        def __init__(self):
            super().__init__()             # nn.Module sets up its registries first
            self.table = nn.Embedding(3, 2)

    class Bad(nn.Module):
        def __init__(self):
            self.table = nn.Embedding(3, 2)   # no super().__init__() before this line

    g = Good()
    print("Good registers:", [name for name, _ in g.named_parameters()])
    try:
        Bad()
    except AttributeError as e:
        print("Bad -> AttributeError:", e)


def embedding_matrix():
    model = tiny_model()
    emb = model.src_embed                  # an Embeddings object (lines 214-222)
    W = emb.lut.weight                     # the V x D matrix
    print(type(emb).__name__, "holds", emb.lut)
    print("emb.d_model =", emb.d_model)
    print("W.shape =", tuple(W.shape), "| dtype", W.dtype, "| requires_grad", W.requires_grad)
    print(W.detach())


def lookup_rows():
    model = tiny_model()
    src, _, _ = tiny_batch()               # tensor([[3, 5, 4, 0]]), shape (B=1, S=4)
    W = model.src_embed.lut.weight.detach()
    out = model.src_embed.lut(src).detach()
    print("src =", src.tolist(), "shape", tuple(src.shape), "dtype", src.dtype)
    print("lut(src).shape =", tuple(out.shape))
    print(out)
    for s, token in enumerate(src[0].tolist()):
        print(f"position {s}: token id {token} -> row {token} of W:", W[token],
              "| same as lut output:", torch.equal(out[0, s], W[token]))


def onehot_equivalence():
    import torch.nn.functional as F
    model = tiny_model()
    src, _, _ = tiny_batch()
    W = model.src_embed.lut.weight.detach()
    onehot = F.one_hot(src, num_classes=8).float()      # (1, 4, 8)
    print("one-hot for token id 3:", onehot[0, 0].tolist())
    by_matmul = onehot @ W                              # (1, 4, 8) @ (8, 4) -> (1, 4, 4)
    by_lookup = model.src_embed.lut(src).detach()
    print("one-hot @ W:")
    print(by_matmul)
    print("identical to the lookup:", torch.equal(by_matmul, by_lookup))
    # entry (position 0, column 0) by hand: sum over the 8 vocabulary rows
    terms = [f"{int(onehot[0, 0, v])}*({W[v, 0]:.4f})" for v in range(8)]
    print("by hand:", " + ".join(terms))
    print("       =", f"{sum(float(onehot[0, 0, v]) * float(W[v, 0]) for v in range(8)):.4f}")


def sqrt_scale():
    model = tiny_model()
    src, _, _ = tiny_batch()
    emb = model.src_embed
    looked_up = emb.lut(src).detach()
    scaled = emb(src).detach()                          # runs forward(): line 222
    print("math.sqrt(emb.d_model) = math.sqrt(4) =", math.sqrt(emb.d_model))
    print("lut(src):")
    print(looked_up)
    print("Embeddings.forward(src) = lut(src) * 2.0:")
    print(scaled)
    a = float(looked_up[0, 0, 0])
    print(f"by hand, entry [0, 0, 0]: lookup ≈ {a:.4f}; doubled ≈ {a * 2.0:.4f}  | tensor: {float(scaled[0, 0, 0]):.4f}")
    print("every entry doubled:", torch.equal(scaled, looked_up * 2.0))


def variance_before_after():
    print(f"{'D':>5}{'V':>7}{'std=D^-0.5':>12}{'1/D':>10}{'var before':>12}{'var after':>11}")
    for V, D in ((8, 4), (37000, 512), (37000, 1024)):
        torch.manual_seed(0)
        W = torch.empty(V, D)
        nn.init.normal_(W, mean=0.0, std=D ** -0.5)     # what _init_weights does to "lut"
        before = W.var().item()
        after = (W * math.sqrt(D)).var().item()
        print(f"{D:>5}{V:>7}{D ** -0.5:>12.6f}{1 / D:>10.6f}{before:>12.6f}{after:>11.4f}")
    W = tiny_model().src_embed.lut.weight.detach()
    print("the tiny model's own matrix: var before", f"{W.var().item():.4f}",
          "| after x2:", f"{(W * 2).var().item():.4f}", "(only 32 numbers, so it is noisy)")
    torch.manual_seed(0)
    W = torch.empty(8, 4).normal_(std=0.5)           # (8, 4), the first draw above
    print(f"first draw, divide by n: {W.var(correction=0).item():.12f}; "
          f"divide by n-1: {W.var(correction=1).item():.12f}")


def unit_circle():
    for angle in (0.0, math.pi / 2, math.pi):
        c, s = math.cos(angle), math.sin(angle)
        print(f"angle {angle:.6f} rad: (cos, sin) ≈ ({c:.6f}, {s:.6f}); "
              f"sin² + cos² ≈ {s*s+c*c:.6f}")


def scale_vs_position():
    print(f"{'D':>5}{'|PE row|':>10}{'|emb row| unscaled':>20}{'scaled':>9}{'unscaled/PE':>13}{'scaled/PE':>11}")
    for D in (4, 512):
        torch.manual_seed(0)
        emb = Embeddings(1000, D)
        nn.init.normal_(emb.lut.weight, mean=0.0, std=D ** -0.5)
        pe = PositionalEncoding(D, 0.0, max_len=64).pe[0]          # (64, D)
        ids = torch.arange(1, 1000)
        unscaled = emb.lut(ids).norm(dim=-1).mean().item()
        scaled = emb(ids).norm(dim=-1).mean().item()
        pe_norm = pe.norm(dim=-1).mean().item()
        print(f"{D:>5}{pe_norm:>10.3f}{unscaled:>20.3f}{scaled:>9.3f}"
              f"{unscaled / pe_norm:>13.3f}{scaled / pe_norm:>11.3f}")
    print("sqrt(D/2) for D = 4, 512:", f"{math.sqrt(2):.3f}", f"{math.sqrt(256):.3f}")


def padding_grad():
    torch.manual_seed(0)
    fresh = nn.Embedding(8, 4, padding_idx=0)
    print("A. fresh nn.Embedding, row 0 (the pad row):", fresh.weight[0].tolist())
    ids = torch.tensor([[3, 5, 4, 0]])
    fresh(ids).sum().backward()
    print("   gradient, one row per token id (row sums):", fresh.weight.grad.sum(dim=1).tolist())

    torch.manual_seed(0)
    plain = nn.Embedding(8, 4)                          # no padding_idx
    plain(ids).sum().backward()
    print("B. without padding_idx, gradient row sums:   ", plain.weight.grad.sum(dim=1).tolist())

    model = tiny_model()
    W = model.src_embed.lut.weight
    print("C. the tiny model's pad row after _init_weights:", W[0].detach())
    model.src_embed(ids).sum().backward()
    print("   gradient through src_embed only, row sums:", W.grad.sum(dim=1).tolist())
    W.grad = None
    src, tgt_in, _ = tiny_batch()
    model(src, tgt_in).sum().backward()
    print("   gradient through the whole tied model, |row 0|:", f"{W.grad[0].norm().item():.4f}")
    print("   generator.weight is the same tensor:", model.generator.weight is W)


def embedding_mistakes():
    emb = tiny_model().src_embed
    try:
        emb(torch.tensor([[3.0, 5.0]]))                 # float ids
    except RuntimeError as e:
        print("1. RuntimeError:", str(e).split(";")[0])
    try:
        emb(torch.tensor([[3, 8]]))                     # id 8, but rows are 0..7
    except IndexError as e:
        print("2. IndexError:", e)
    unscaled = emb.lut(torch.tensor([[3]]))             # forgot the scaling: wrong numbers, no error
    print("3. lut only:", unscaled.detach()[0, 0], "| forward:", emb(torch.tensor([[3]])).detach()[0, 0])


# ============================================================================ positional encoding
def arange_unsqueeze():
    a = torch.arange(3)
    print("torch.arange(3)              ->", a, "| shape", tuple(a.shape), "| dtype", a.dtype)
    b = a.unsqueeze(1)
    print("torch.arange(3).unsqueeze(1) -> shape", tuple(b.shape))
    print(b)
    c = b.float()
    print(".float()                     -> dtype", c.dtype)
    print(c)
    print("unsqueeze(0) instead         -> shape", tuple(a.unsqueeze(0).shape), a.unsqueeze(0).tolist())
    pos = torch.arange(16).unsqueeze(1).float()         # line 232 with max_len = 16
    print("line 232 with max_len=16: pos.shape =", tuple(pos.shape), "| first 4 rows:", pos[:4].tolist())
    print("integer positions * float32 factors ->", (b * torch.tensor([1.0, 0.01])).dtype)
    print("torch.sin accepts integer input:", torch.sin(a))


def causal_order():
    from transformer import scaled_dot_product_attention, make_causal_mask
    q = torch.zeros(1, 1, 2, 1)                    # (B, H, positions, width), equal scores
    v = torch.tensor([1.0, 2.0]).reshape(1, 1, 2, 1)  # same shape
    mask = make_causal_mask(2)                    # (1, 1, 2, 2), only current/past positions
    out = scaled_dot_product_attention(q, q, v, mask)[0]  # (1, 1, 2, 1)
    swapped = scaled_dot_product_attention(q, q, v.flip(-2), mask)[0]  # (1, 1, 2, 1)
    print("causal output:", out.flatten().tolist())
    print("swap input, keep mask:", swapped.flatten().tolist())
    print("swap original output:", out.flip(-2).flatten().tolist())


def div_term():
    d_model = 4
    two_i = torch.arange(0, d_model, 2).float()
    print("torch.arange(0, 4, 2).float()   ->", two_i, " (the values 2i for i = 0, 1)")
    c = -math.log(10000.0) / d_model
    print(f"math.log(10000.0)               -> {math.log(10000.0):.6f}")
    print(f"-math.log(10000.0) / 4          -> {c:.6f}")
    print("two_i * that                    ->", two_i * c)
    div = torch.exp(two_i * c)
    print("torch.exp(...) = div            ->", div)
    direct = torch.tensor([1 / 10000 ** (2 * i / d_model) for i in range(d_model // 2)])
    print("1 / 10000 ** (2i/4), directly   ->", direct)
    print("max |difference|, D = 4         ->", f"{(div - direct).abs().max().item():.3e}")
    D = 512
    div512 = torch.exp(torch.arange(0, D, 2).float() * (-math.log(10000.0) / D))
    direct512 = torch.tensor([1 / 10000 ** (2 * i / D) for i in range(D // 2)], dtype=torch.float64)
    print("D = 512: shape", tuple(div512.shape), "| first", f"{div512[0].item():.6f}",
          "| last", f"{div512[-1].item():.6e}",
          "| max relative difference", f"{((div512.double() - direct512).abs() / direct512).max().item():.3e}")


def outer_broadcast():
    col = torch.tensor([[0.0], [1.0], [2.0]])           # shape (3, 1)
    row = torch.tensor([1.0, 0.01])                     # shape (2,)
    print("(3, 1) * (2,) -> shape", tuple((col * row).shape))
    print(col * row)
    pos = torch.arange(16).unsqueeze(1).float()         # (16, 1)
    div = torch.exp(torch.arange(0, 4, 2).float() * (-math.log(10000.0) / 4))   # (2,)
    angles = pos * div                                  # (16, 2)
    print("pos * div -> shape", tuple(angles.shape), "| rows 0 to 3:")
    print(angles[:4])
    print("sin of rows 0 to 3:")
    print(torch.sin(angles[:4]))
    print("cos of rows 0 to 3:")
    print(torch.cos(angles[:4]))


def slicing_demo():
    letters = ["a", "b", "c", "d", "e", "f"]
    print("letters[0::2] ->", letters[0::2], "| letters[1::2] ->", letters[1::2])
    pe = torch.zeros(3, 4)
    print("pe[:, 0::2].shape ->", tuple(pe[:, 0::2].shape), "(columns 0 and 2)")
    pe[:, 0::2] = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    pe[:, 1::2] = -torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    print(pe)
    try:
        pe[:, 0::2] = torch.zeros(3, 3)                 # three columns into two slots
    except RuntimeError as e:
        print("RuntimeError:", e)


def pe_table():
    model = tiny_model()
    pe = model.pos_enc.pe                               # the registered buffer
    print("pe.shape =", tuple(pe.shape), "= (1, L, D) with L = max_len = 16, D = 4")
    print("columns:        sin(pos)  cos(pos)  sin(pos/100)  cos(pos/100)")
    for pos in range(16):
        r = pe[0, pos]
        print(f"pos {pos:>2}:        {r[0]:>8.4f}  {r[1]:>8.4f}  {r[2]:>12.4f}  {r[3]:>12.4f}")


def pe_by_hand():
    pos, D = 3, 4
    pe = tiny_model().pos_enc.pe
    for col in range(D):
        i = col // 2                                    # the pair index
        denom = 10000 ** (2 * i / D)
        angle = pos / denom
        fn = math.sin if col % 2 == 0 else math.cos
        print(f"column {col}: i = {i}, 10000^(2*{i}/4) = {denom:g}, angle = 3/{denom:g} = {angle:g} rad, "
              f"{fn.__name__}({angle:g}) ≈ {fn(angle):.6f} | pe[0, 3, {col}] ≈ {pe[0, pos, col].item():.6f}")
    x = 0.03
    print(f"calculator check of sin(0.03): x - x^3/6 = {x} - {x ** 3 / 6:.7f} = {x - x ** 3 / 6:.7f}")
    print(f"calculator check of cos(0.03): 1 - x^2/2 = 1 - {x ** 2 / 2:.5f} = {1 - x ** 2 / 2:.5f}")
    print("3 rad in degrees:", f"{math.degrees(3):.2f}")
    angle32 = 3 * torch.exp(torch.tensor(2.0) * (-math.log(10000.0) / 4))  # scalar
    print(f"table angle in float32: {angle32.item():.12f}")
    print(f"math.sin(0.03): {math.sin(0.03):.12f}; stored in float32: "
          f"{torch.tensor(math.sin(0.03)).item():.12f}; table: {pe[0, 3, 2].item():.12f}")


def wavelengths():
    for D in (4, 512):
        lam = [2 * math.pi * 10000 ** (2 * i / D) for i in range(D // 2)]
        print(f"D = {D}: {D // 2} wavelengths; shortest {lam[0]:.4f}, longest {lam[-1]:.2f}, "
              f"ratio between neighbours {lam[1] / lam[0]:.6f}")
    print(f"2*pi = {2 * math.pi:.4f} | 10000 * 2*pi = {10000 * 2 * math.pi:.2f}")
    pe = PositionalEncoding(4, 0.0, max_len=700).pe[0]
    print("column 0 at pos 0, 1, ..., 7:", [f"{v:.3f}" for v in pe[:8, 0].tolist()])
    print("column 2 at pos 0, 157, 314, 471, 628:", [f"{pe[p, 2].item():.3f}" for p in (0, 157, 314, 471, 628)])


def rotation():
    pe = tiny_model().pos_enc.pe[0].double()            # (16, 4)
    D, k = 4, 3
    omega = [1 / 10000 ** (2 * i / D) for i in range(D // 2)]      # [1.0, 0.01]
    M = torch.zeros(D, D, dtype=torch.float64)
    for i, w in enumerate(omega):
        c, s = math.cos(k * w), math.sin(k * w)
        M[2 * i, 2 * i], M[2 * i, 2 * i + 1] = c, s
        M[2 * i + 1, 2 * i], M[2 * i + 1, 2 * i + 1] = -s, c
    print("M for offset k = 3:")
    print(M)
    for pos in (0, 2, 9):
        print(f"pos {pos}: M @ PE({pos}) =", (M @ pe[pos]).float(), "| PE(", pos + k, ") =", pe[pos + k].float())
    worst = max((M @ pe[p] - pe[p + k]).abs().max().item() for p in range(16 - k))
    print(f"largest error over pos = 0..12: {worst:.2e}")
    print("M^T M = identity:", torch.allclose(M.T @ M, torch.eye(D, dtype=torch.float64)),
          "| det M =", f"{torch.linalg.det(M).item():.6f}")
    c, s = math.cos(3.0), math.sin(3.0)
    a = 2.0                                             # the angle of PE(2) in columns 0, 1
    print(f"by hand, column 0 of PE(5): sin(2)cos(3) + cos(2)sin(3) ≈ "
          f"{math.sin(a):.4f}*{c:.4f} + {math.cos(a):.4f}*{s:.4f} ≈ {math.sin(a) * c + math.cos(a) * s:.4f}"
          f" | sin(5) ≈ {math.sin(5.0):.4f}")
    from decimal import Decimal
    rounded = Decimal("0.9093") * Decimal("-0.9900") + Decimal("-0.4161") * Decimal("0.1411")
    print("exact arithmetic on the displayed four-decimal terms:", rounded)
    quarter_turn = torch.tensor([[0, 1], [-1, 0]])  # (2, 2), exact matrix for b = pi/2
    print("b = pi/2: (1, 0) maps to", (quarter_turn @ torch.tensor([1, 0])).tolist())


def buffer_vs_parameter():
    pos_enc = tiny_model().pos_enc
    print("parameters:", [n for n, _ in pos_enc.named_parameters()])
    print("buffers   :", [(n, tuple(b.shape)) for n, b in pos_enc.named_buffers()])
    print("state_dict:", [(k, tuple(v.shape)) for k, v in pos_enc.state_dict().items()])
    print("pe.requires_grad:", pos_enc.pe.requires_grad, "| type:", type(pos_enc.pe).__name__)

    model = tiny_model()
    src, tgt_in, _ = tiny_batch()
    model(src, tgt_in).sum().backward()
    print("after backward: pe.grad is", model.pos_enc.pe.grad,
          "| embedding grad is None?", model.src_embed.lut.weight.grad is None)
    print("'pos_enc.pe' in the model's state_dict:", "pos_enc.pe" in model.state_dict())

    class PlainAttribute(nn.Module):                    # the mistake: no register_buffer
        def __init__(self):
            super().__init__()
            self.pe = torch.zeros(1, 16, 4)

    class Registered(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("pe", torch.zeros(1, 16, 4))

    for cls in (PlainAttribute, Registered):
        m = cls().double()                              # .double() converts what the module knows about
        print(f"{cls.__name__:<15} state_dict keys {list(m.state_dict())} | after .double(): {m.pe.dtype}")

    class AsParameter(nn.Module):                       # the other mistake: a trainable table
        def __init__(self):
            super().__init__()
            self.pe = nn.Parameter(torch.zeros(1, 16, 4))
    print("as nn.Parameter: counted as trainable numbers:", count_parameters(AsParameter()))


def pe_forward():
    model = tiny_model()
    src, _, _ = tiny_batch()
    x = model.src_embed(src).detach()                   # (B=1, S=4, D=4)
    pe = model.pos_enc.pe                               # (1, L=16, D=4)
    print("x.shape =", tuple(x.shape), "| x.size(1) =", x.size(1))
    piece = pe[:, : x.size(1)]
    print("pe[:, : x.size(1)].shape =", tuple(piece.shape))
    out = model.pos_enc(x)
    print("x:")
    print(x[0])
    print("pe[:, :4]:")
    print(piece[0])
    print("pos_enc(x):")
    print(out[0])
    w = model.src_embed.lut.weight.detach()[5, 0].item()
    print(f"token id 5, column 0: {w:.12f}; doubled: {2*w:.12f}; rounded: {2*w:.4f}")
    from decimal import Decimal
    print("double the rounded display -0.0167:", 2 * Decimal("-0.0167"))
    print(f"by hand, entry [0, 1, 0], rounded terms: {x[0, 1, 0]:.4f} + {piece[0, 1, 0]:.4f} ≈ "
          f"{float(x[0, 1, 0]) + float(piece[0, 1, 0]):.4f} | tensor: {out[0, 1, 0]:.4f}")
    two = torch.cat([x, x * 0.0])                       # a batch of 2 sentences: (2, 4, 4)
    out2 = model.pos_enc(two)
    print("batch of 2:", tuple(two.shape), "+", tuple(piece.shape), "->", tuple(out2.shape))
    print("second sentence is all zeros, so its output is the encoding itself:", torch.equal(out2[1], piece[0]))
    try:
        model.pos_enc(torch.zeros(1, 17, 4))            # 17 positions, table has 16
    except RuntimeError as e:
        print("RuntimeError:", e)
    try:
        model.pos_enc.pe[: x.size(1)] + x               # forgot the first colon and comma: slices axis 0
    except RuntimeError as e:
        print("pe[:4].shape =", tuple(model.pos_enc.pe[:4].shape), "-> RuntimeError:", e)


def dropout_demo():
    torch.manual_seed(0)
    drop = nn.Dropout(0.5)
    ones = torch.ones(8)
    drop.train()
    print("train, p = 0.5:", drop(ones).tolist())
    drop.eval()
    print("eval,  p = 0.5:", drop(ones).tolist())
    print("tiny model's dropout:", tiny_model().pos_enc.dropout)

    torch.manual_seed(0)
    pos_enc = PositionalEncoding(4, 0.5, max_len=16)    # same table, but P_drop = 0.5
    pos_enc.train()
    x = tiny_model().src_embed(tiny_batch()[0]).detach()
    full = (x + pos_enc.pe[:, :4])[0]
    out = pos_enc(x)[0]
    print("x + pe (no dropout):")
    print(full)
    print("PositionalEncoding(4, 0.5) in training mode:")
    print(out)
    print("each entry is 0 or 2 * (x + pe):", bool(((out == 0) | torch.isclose(out, 2 * full)).all()))
    print("entries set to zero:", int((out == 0).sum()), "of", out.numel())


def no_position_ablation():
    model = tiny_model()
    src = torch.tensor([[3, 5, 4, 6]])                  # no padding, so only order matters
    perm = [2, 0, 3, 1]
    mask = torch.ones(1, 1, 1, 4, dtype=torch.bool)
    with torch.no_grad():
        with_pe = model.encode(src, mask)
        with_pe_perm = model.encode(src[:, perm], mask)
        saved = model.pos_enc.pe.clone()
        model.pos_enc.pe.zero_()                        # ablation: every position vector is zero
        no_pe = model.encode(src, mask)
        no_pe_perm = model.encode(src[:, perm], mask)
        model.pos_enc.pe.copy_(saved)
    print("with positions:    max |encode(shuffled) - shuffled(encode)| =",
          f"{(with_pe_perm - with_pe[:, perm]).abs().max().item():.4f}")
    print("without positions: max |encode(shuffled) - shuffled(encode)| =",
          f"{(no_pe_perm - no_pe[:, perm]).abs().max().item():.2e}")


# ============================================================================ counting
def count_tiny():
    model = tiny_model()
    groups = {}
    for name, p in model.named_parameters():
        print(f"{name:<40}{str(tuple(p.shape)):<8}{p.numel():>4}")
        key = name.split(".")[0]
        groups[key] = groups.get(key, 0) + p.numel()
    print("per top-level module:", groups)
    print("sum of the groups:", sum(groups.values()), "| count_parameters(model):", count_parameters(model))
    V, D, F_ = 8, 4, 8
    emb = V * D
    mha = 4 * (D * D + D)
    ffn = (D * F_ + F_) + (F_ * D + D)
    ln = 2 * D
    enc = mha + ffn + 2 * ln
    dec = 2 * mha + ffn + 3 * ln
    print(f"by hand: embedding {V}*{D} = {emb}")
    print(f"         one attention block 4*({D}*{D} + {D}) = {mha}")
    print(f"         feed-forward ({D}*{F_} + {F_}) + ({F_}*{D} + {D}) = {ffn}")
    print(f"         one LayerNorm 2*{D} = {ln}")
    print(f"         encoder layer {mha} + {ffn} + 2*{ln} = {enc}")
    print(f"         decoder layer 2*{mha} + {ffn} + 3*{ln} = {dec}")
    print(f"         total {emb} + {enc} + {dec} = {emb + enc + dec}")


def tied_once():
    model = tiny_model()
    a, b, c = model.src_embed.lut.weight, model.tgt_embed.lut.weight, model.generator.weight
    print("tgt_embed weight is src_embed weight:", b is a, "| generator weight is src_embed weight:", c is a)
    naive = sum(p.numel() for m in (model.src_embed, model.tgt_embed, model.generator) for p in m.parameters())
    print("adding the three modules separately:", naive, "| each is", a.numel())
    print("times the matrix appears in model.parameters():", sum(p is a for p in model.parameters()))
    print("names seen by named_parameters():", [n for n, p in model.named_parameters() if p is a])
    print("tied  :", count_parameters(model))
    from dataclasses import replace
    torch.manual_seed(0)
    untied = Transformer(replace(tiny_config(), share_embeddings=False))
    print("untied:", count_parameters(untied), "= 464 + 2*32")
    print("buffer pe has", model.pos_enc.pe.numel(), "numbers; in parameters():",
          any(p is model.pos_enc.pe for p in model.parameters()))
    a.requires_grad_(False)                             # freeze the embedding matrix
    print("after freezing the embedding matrix:", count_parameters(model), "= 464 - 32")
    print("sum(n * n for n in [1, 2, 3] if n != 2) ->", sum(n * n for n in [1, 2, 3] if n != 2))
    print("the count is an", type(count_parameters(model)).__name__,
          "| a (2, 3) tensor has numel", torch.zeros(2, 3).numel())


def count_base_formula():
    for label, V, D, F_, N in (("base", 37000, 512, 2048, 6), ("big", 37000, 1024, 4096, 6)):
        emb = V * D
        mha = 4 * (D * D + D)
        ffn = (D * F_ + F_) + (F_ * D + D)
        ln = 2 * D
        enc = mha + ffn + 2 * ln
        dec = 2 * mha + ffn + 3 * ln
        total = emb + N * enc + N * dec
        print(f"{label}: V = {V:,}, D = {D:,}, d_ff = {F_:,}, N = {N}")
        print(f"  embedding (shared three ways)   {V:,} * {D:,} = {emb:,}")
        print(f"  one attention block             4 * ({D:,}*{D:,} + {D:,}) = {mha:,}")
        print(f"  one feed-forward block          ({D:,}*{F_:,} + {F_:,}) + ({F_:,}*{D:,} + {D:,}) = {ffn:,}")
        print(f"  one LayerNorm                   2 * {D:,} = {ln:,}")
        print(f"  one encoder layer               {mha:,} + {ffn:,} + 2*{ln:,} = {enc:,}")
        print(f"  one decoder layer               2*{mha:,} + {ffn:,} + 3*{ln:,} = {dec:,}")
        print(f"  total  {emb:,} + {N}*{enc:,} + {N}*{dec:,} = {total:,}")
    model = Transformer(TransformerConfig())
    n = count_parameters(model)
    print(f"count_parameters(Transformer(TransformerConfig())) = {n:,}")
    print(f"n / 1e6 = {n / 1e6} -> formatted with :.1f -> {n / 1e6:.1f}")
    print(f"paper's Table 3 says 65 (x10^6): difference 65,000,000 - {n:,} = {65_000_000 - n:,}")


# ============================================================================ the __main__ block
def main_block():
    import subprocess
    result = subprocess.run([sys.executable, "code/transformer.py"], capture_output=True, text=True)
    print(result.stdout, end="")
    print("exit status:", result.returncode)


def main_guard_demo():
    import transformer
    print("imported: transformer.__name__ =", repr(transformer.__name__), "(nothing was printed by the import)")
    import subprocess
    probe = "import transformer, __main__; print(__name__, transformer.__name__)"
    r = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd="code")
    print("in a script: __name__ and transformer.__name__ ->", r.stdout.strip())


def fstring_demo():
    n = 63082496
    print(n / 1e6)
    print(f"{n / 1e6:.1f}")
    print(f"{n / 1e6:.3f}", "|", f"{n:,}", "|", f"{0.05:.1f}")
    s = (f"Transformer (base): {n / 1e6:.1f}M parameters "
         "(paper, Table 3: 65M)")
    print(s)
    print("two adjacent string literals join:", "ab" "cd")
    shape = torch.zeros(2, 7, 5).shape
    print(shape, "->", tuple(shape))
    print("several arguments to print are separated by one space:", 1, "=", 1)


def randint_demo():
    torch.manual_seed(0)
    cfg = tiny_config()
    src = torch.randint(1, cfg.src_vocab, (2, 10))      # line 425 with the tiny vocabulary
    tgt = torch.randint(1, cfg.tgt_vocab, (2, 7))
    print("src:", tuple(src.shape), src.dtype)
    print(src)
    print("smallest id", int(src.min()), "| largest id", int(src.max()), "| any pad (0)?", bool((src == 0).any()))
    model = tiny_model()
    logits = model(src, tgt)
    print("logits shape:", tuple(logits.shape), "= (batch, tgt_len, vocab)")
    try:
        torch.randint(1, 8, 2, 10)
    except TypeError as e:
        print("TypeError:", str(e).splitlines()[0])


def variance_rules():
    print("D | variance with std=D^-1 and scaling | variance with no scaling | mean band half-width")
    for V, D in ((8, 4), (1000, 64), (37000, 512)):
        wrong_std = D * (D ** -1) ** 2
        no_scale = 1 / D
        sd_one = math.sqrt(2 / (V * D - 1))
        band = 3 * sd_one / math.sqrt(5)          # three SDs for the mean of five seeds
        print(f"{D} | {wrong_std:.9f} | {no_scale:.9f} | {band:.9f}")
    for factor in (1 / math.sqrt(2), math.sqrt(2)):
        print(f"multiply intended std by {factor:.6f}: output variance ≈ {factor**2:.6f}")


ITEMS = [
    dataclass_demo, config_fields, config_big, config_mistakes,
    module_init_demo, embedding_matrix, lookup_rows, onehot_equivalence, sqrt_scale,
    variance_before_after, unit_circle, scale_vs_position, padding_grad, embedding_mistakes,
    causal_order, arange_unsqueeze, div_term, outer_broadcast, slicing_demo, pe_table, pe_by_hand,
    wavelengths, rotation, buffer_vs_parameter, pe_forward, dropout_demo, no_position_ablation, variance_rules,
    count_tiny, tied_once, count_base_formula,
    main_block, main_guard_demo, fstring_demo, randint_demo,
]
BY_NAME = {f.__name__: f for f in ITEMS}


# ============================================================================ machinery
def transcript(name: str) -> str:
    """Exactly what the lesson's block for this item prints when run as written.

    The block (PREAMBLE plus the function body) is executed as a fresh top-level script
    with the repository root as the working directory, the way the reader runs it."""
    import os
    buf = io.StringIO()
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(block_source(name), f"<part1:{name}>", "exec", dont_inherit=True), {"__name__": "__main__"})
    finally:
        os.chdir(cwd)
        while "code" in sys.path:
            sys.path.remove("code")
    return buf.getvalue().rstrip("\n")


def block_source(name: str) -> str:
    """The Python block the lesson shows for an item: PREAMBLE plus the function body."""
    src = inspect.getsource(BY_NAME[name])
    body = textwrap.dedent(src.split("\n", 1)[1])
    return (PREAMBLE + "\n" + body).rstrip("\n")


ITEM_MARK = re.compile(r"<!--\s*part1:(?P<name>\w+)\s*-->")


def lesson_items(markdown: str):
    """(name, python block, output block) for every `<!-- part1:name -->` marker.

    The marker is followed by a ```python block and then a ```text block."""
    out = []
    lines = markdown.split("\n")
    i = 0
    while i < len(lines):
        m = ITEM_MARK.search(lines[i])
        if not m:
            i += 1
            continue
        blocks = []
        j = i + 1
        while len(blocks) < 2 and j < len(lines):
            if lines[j].startswith("```"):
                k = j + 1
                while k < len(lines) and not lines[k].startswith("```"):
                    k += 1
                blocks.append((lines[j][3:].strip(), "\n".join(lines[j + 1:k]), j, k))
                j = k + 1
            else:
                j += 1
        out.append((m["name"], blocks))
        i = j
    return out


def sync_lesson() -> int:
    """Rewrite the python and text blocks after each marker from this file. Writes the lesson."""
    lines = LESSON.read_text(encoding="utf-8").split("\n")
    n = 0
    for name, blocks in reversed(lesson_items("\n".join(lines))):
        (_, _, pj, pk), (_, _, tj, tk) = blocks
        lines[tj + 1:tk] = transcript(name).split("\n")
        lines[pj + 1:pk] = block_source(name).split("\n")
        n += 1
    LESSON.write_text("\n".join(lines), encoding="utf-8")
    return n


def experiment(seeds=(0, 1, 2, 3, 4)) -> str:
    """The Do block's measurement: variance of the scaled embedding, five seeds, three sizes."""
    rows = [f"{'V':>6} {'D':>5} {'seed':>4} {'var before':>11} {'var after':>10} {'theory SD sqrt(2/(n-1))':>24}"]
    for V, D in ((8, 4), (1000, 64), (37000, 512)):
        after_all = []
        for seed in seeds:
            torch.manual_seed(seed)
            cfg = TransformerConfig(src_vocab=V, tgt_vocab=V, d_model=D, n_layers=1, n_heads=2, d_ff=8)
            emb = Embeddings(V, D, cfg.pad_idx)
            nn.init.normal_(emb.lut.weight, mean=0.0, std=D ** -0.5)
            before = emb.lut.weight.var().item()
            after = emb(torch.arange(V)).var().item()
            after_all.append(after)
            rows.append(f"{V:>6} {D:>5} {seed:>4} {before:>11.6f} {after:>10.4f} {math.sqrt(2 / (V * D - 1)):>24.4f}")
        t = torch.tensor(after_all)
        rows.append(f"{V:>6} {D:>5} mean {t.mean().item():.4f}  range {t.min().item():.4f} to {t.max().item():.4f}"
                    f"  SD over seeds {t.std().item():.4f}")
    return "\n".join(rows)


def check_pe(path: str) -> int:
    """Done-when for the Build block: FILE holds the reader's own 10 x 6 positional table."""
    p = Path(path).resolve()
    if (ROOT / "runs") in p.parents:
        print("refused: reader work lives under work/, not runs/")
        return 2
    try:
        rows = [[float(v) for v in line.replace(",", " ").split()]
                for line in p.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]
    except (OSError, ValueError) as e:
        print("cannot read a table of numbers:", e)
        return 1
    want = PositionalEncoding(6, 0.0, max_len=10).pe[0]
    if len(rows) != 10 or any(len(r) != 6 for r in rows):
        print(f"expected 10 rows of 6 numbers (max_len = 10, d_model = 6); found {len(rows)} rows")
        return 1
    got = torch.tensor(rows)
    if not torch.isfinite(got).all():
        print("expected finite numbers; NaN and infinity are not valid table entries")
        return 1
    err = (got - want).abs().max().item()
    if err > 5e-4:
        print(f"largest difference from PositionalEncoding(6, 0.0, 10): {err:.4f} (must be at most 0.0005)")
        return 1
    print(f"ok: 10 x 6 table matches PositionalEncoding(6, 0.0, max_len=10); largest difference {err:.1e}")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "--list":
        print("\n".join(BY_NAME))
        return 0
    if argv[0] == "--sync":
        print("blocks refreshed:", sync_lesson())
        return 0
    if argv[0] == "experiment":
        print(experiment())
        return 0
    if argv[0] == "check-pe":
        if len(argv) != 2:
            print("usage: part1.py check-pe FILE")
            return 2
        return check_pe(argv[1])
    names = list(BY_NAME) if argv[0] == "all" else argv
    for name in names:
        if name not in BY_NAME:
            print(f"unknown item {name!r}; try --list")
            return 2
        if len(names) > 1:
            print(f"===== {name} =====")
        print(transcript(name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
