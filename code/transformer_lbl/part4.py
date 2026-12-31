"""part4.py -- transcripts for "The Transformer, line by line", Part 4.

Lesson: tutorial/00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md
Source lines taught: code/transformer.py 110-175 (PositionwiseFeedForward,
SublayerConnection, EncoderLayer, Encoder).

Every named item below prints exactly the transcript the lesson quotes:

    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py --list
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py ffn_hand
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part4.py all

The classes come from code/transformer.py and the tiny model from common.py;
nothing is copied. Importing this module writes nothing. The only command that
writes is `experiment --out DIR`, and it refuses any DIR under runs/.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402  (puts code/ on sys.path)
from transformer import (Encoder, EncoderLayer, PositionwiseFeedForward,  # noqa: E402
                         SublayerConnection, Transformer, TransformerConfig,
                         make_pad_mask)

LESSON = common.ROOT / "tutorial" / "00_transformer_line_by_line_4_feed_forward_residual_norm_encoder.md"
OWNED = range(110, 176)          # lines 110..175 of code/transformer.py
EPS = 1e-5                       # nn.LayerNorm's default eps


# --------------------------------------------------------------------------- formatting
def f4(x) -> str:
    """One number with four decimals; never prints '-0.0000'."""
    if isinstance(x, torch.Tensor):
        x = x.detach()
    s = f"{float(x):.4f}"
    return "0.0000" if s == "-0.0000" else s


def p4(x) -> str:
    """Like f4, but a negative number is wrapped in parentheses for written sums."""
    s = f4(x)
    return f"({s})" if s.startswith("-") else s


def row(v) -> str:
    return "[" + ", ".join(f"{f4(t):>7}" for t in v.tolist()) + "]"


def show(name: str, t: torch.Tensor) -> None:
    """Print a 1-D, 2-D or 3-D tensor in full, four decimals, with its shape."""
    print(f"{name}  shape {tuple(t.shape)}")
    if t.dim() == 1:
        print("  " + row(t))
    elif t.dim() == 2:
        for r in t:
            print("  " + row(r))
    else:
        for b, m in enumerate(t):
            for i, r in enumerate(m):
                print(f"  [{b}][{i}] " + row(r))


# --------------------------------------------------------------------------- the trace
def trace(model=None) -> dict:
    """Every intermediate tensor of the tiny encoder layer, computed step by step.

    The steps repeat what EncoderLayer.forward does, one call at a time, so that
    each value can be printed; `memory` is what the model itself returns and the
    tests assert that the two agree.
    """
    model = model or common.tiny_model()
    src, _, _ = common.tiny_batch()
    layer = model.encoder.layers[0]
    with torch.no_grad():
        mask = make_pad_mask(src, model.cfg.pad_idx)            # (B, 1, 1, S)
        x0 = model.pos_enc(model.src_embed(src))                # (B, S, D)
        a = layer.self_attn(x0, x0, x0, mask)                   # (B, S, D)
        s1 = x0 + a                                             # (B, S, D)
        x1 = layer.sub1.norm(s1)                                # (B, S, D)
        h_pre = layer.ffn.w_1(x1)                               # (B, S, d_ff)
        h = F.relu(h_pre)                                       # (B, S, d_ff)
        f = layer.ffn.w_2(h)                                    # (B, S, D)
        s2 = x1 + f                                             # (B, S, D)
        x2 = layer.sub2.norm(s2)                                # (B, S, D)
        memory = model.encode(src, mask)                        # (B, S, D)
    return dict(model=model, layer=layer, src=src, mask=mask, x0=x0, a=a, s1=s1, x1=x1,
                h_pre=h_pre, h=h, f=f, s2=s2, x2=x2, memory=memory)


def layer_norm_by_hand(v, gain=None, bias=None, eps: float = EPS):
    """LayerNorm of one vector with plain Python arithmetic. Returns every step."""
    def plain(seq):
        return [float(q.detach()) if isinstance(q, torch.Tensor) else float(q) for q in seq]

    v = plain(v)
    n = len(v)
    mean = sum(v) / n
    dev = [t - mean for t in v]
    sq = [d * d for d in dev]
    var = sum(sq) / n
    std = (var + eps) ** 0.5
    z = [d / std for d in dev]
    gain = [1.0] * n if gain is None else plain(gain)
    bias = [0.0] * n if bias is None else plain(bias)
    y = [g * t + b for g, t, b in zip(gain, z, bias)]
    return dict(mean=mean, dev=dev, sq=sq, var=var, std=std, z=z, y=y)


def ffn_by_hand(x, w1, b1, w2, b2):
    """FFN of one position with plain Python arithmetic. Returns pre, hidden, out."""
    x = [float(t) for t in x]
    pre = [sum(float(w1[j][i]) * x[i] for i in range(len(x))) + float(b1[j]) for j in range(len(b1))]
    hid = [max(0.0, p) for p in pre]
    out = [sum(float(w2[k][j]) * hid[j] for j in range(len(hid))) + float(b2[k]) for k in range(len(b2))]
    return pre, hid, out


# --------------------------------------------------------------------------- items
def item_input():
    t = trace()
    print("src token ids      ", t["src"].tolist(), " shape", tuple(t["src"].shape), "(B, S)")
    print("src_mask           ", t["mask"].tolist(), " shape", tuple(t["mask"].shape), "(B, 1, 1, S)")
    show("x0 = pos_enc(src_embed(src)), the encoder's input", t["x0"])


def item_ffn_params():
    ffn = trace()["layer"].ffn
    print(ffn)
    show("w_1.weight (d_ff rows, D columns)", ffn.w_1.weight.detach())
    show("w_1.bias", ffn.w_1.bias.detach())
    show("w_2.weight (D rows, d_ff columns)", ffn.w_2.weight.detach())
    show("w_2.bias", ffn.w_2.bias.detach())


def item_ffn_hand():
    t = trace()
    ffn = t["layer"].ffn
    x = t["x1"][0, 0]
    w1, b1 = ffn.w_1.weight.detach(), ffn.w_1.bias.detach()
    w2, b2 = ffn.w_2.weight.detach(), ffn.w_2.bias.detach()
    print("input: x1[0, 0] =", row(x), " (position 0, the token with id 3)")
    print()
    print("step 1  pre[j] = sum_i w_1.weight[j, i] * x[i] + w_1.bias[j]      (8 numbers)")
    pre, hid, out = ffn_by_hand(x, w1, b1, w2, b2)
    for j in range(8):
        terms = " + ".join(f"({f4(w1[j, i])})({f4(x[i])})" for i in range(4))
        print(f"  pre[{j}] ≈ {terms} + ({f4(b1[j])}) ≈ {f4(pre[j])}")
    print()
    print("step 2  hid[j] = max(0, pre[j])                                   (8 numbers)")
    for j in range(8):
        print(f"  hid[{j}] = max(0, {f4(pre[j])}) = {f4(hid[j])}")
    alive = [j for j in range(8) if hid[j] > 0]
    print(f"  units that stay on: {alive}   units set to zero: {[j for j in range(8) if j not in alive]}")
    print()
    print("step 3  out[k] = sum_j w_2.weight[k, j] * hid[j] + w_2.bias[k]    (4 numbers; zero terms left out)")
    for k in range(4):
        terms = " + ".join(f"({f4(w2[k, j])})({f4(hid[j])})" for j in alive)
        print(f"  out[{k}] ≈ {terms} + ({f4(b2[k])}) ≈ {f4(out[k])}")
    print()
    print("by hand :", "[" + ", ".join(f"{f4(o):>7}" for o in out) + "]")
    print("the code:", row(t["f"][0, 0]), " = ffn(x1)[0, 0]")
    print("largest |difference| below 1e-6:", max(abs(o - float(m)) for o, m in zip(out, t["f"][0, 0])) < 1e-6)


def item_positionwise():
    t = trace()
    ffn, x1 = t["layer"].ffn, t["x1"]
    with torch.no_grad():
        show("x1: the feed-forward network's input (the output of the first sublayer)", x1)
        whole = ffn(x1)                                   # (1, 4, 4): all four positions at once
        show("ffn(x1): the whole sequence at once", whole)
        print()
        for p in range(4):
            alone = ffn(x1[0, p])                         # (4,): one position, no sequence around it
            print(f"ffn(x1[0, {p}]) alone         " + row(alone),
                  " matches row", p, "to 1e-6:", torch.allclose(alone, whole[0, p], atol=1e-6))
        shuffled = ffn(x1[:, [2, 0, 3, 1]])               # reorder the positions first
        print()
        print("positions reordered to [2, 0, 3, 1], then ffn; row 1 of the result is old position 0:")
        print("                              " + row(shuffled[0, 1]),
              " matches row 0 to 1e-6:", torch.allclose(shuffled[0, 1], whole[0, 0], atol=1e-6))
        other = x1.clone()
        other[0, 1:] = 100.0                              # wreck every position except position 0
        print("positions 1, 2, 3 overwritten with 100.0, then ffn; row 0 of the result:")
        print("                              " + row(ffn(other)[0, 0]),
              " matches row 0 to 1e-6:", torch.allclose(ffn(other)[0, 0], whole[0, 0], atol=1e-6))


def ffn_count(d_model: int, d_ff: int) -> int:
    """2 * D * d_ff + d_ff + D, the formula derived in the lesson."""
    return 2 * d_model * d_ff + d_ff + d_model


def item_ffn_count():
    ffn = trace()["layer"].ffn
    for name, p in ffn.named_parameters():
        print(f"{name:<12} shape {str(tuple(p.shape)):<8} {p.numel():>3} numbers")
    counted = sum(p.numel() for p in ffn.parameters())
    print(f"counted by PyTorch: {counted}")
    print(f"formula 2*D*d_ff + d_ff + D with D=4, d_ff=8: 2*4*8 + 8 + 4 = {ffn_count(4, 8)}")
    base = PositionwiseFeedForward(512, 2048)
    counted_base = sum(p.numel() for p in base.parameters())
    print(f"base model, D=512, d_ff=2048: formula {ffn_count(512, 2048):,}   counted {counted_base:,}")
    print(f"dropout layer parameters: {sum(p.numel() for p in base.dropout.parameters())}")


def item_relu():
    v = torch.tensor([-2.0, 0.0, 3.0])
    print("F.relu(tensor([-2., 0., 3.])) =", F.relu(v).tolist())
    print("torch.clamp(v, min=0)         =", torch.clamp(v, min=0).tolist())
    print()
    t = trace()
    ffn, x1 = t["layer"].ffn, t["x1"][0]                 # (4, 4): the four positions
    W1, b1 = ffn.w_1.weight.detach(), ffn.w_1.bias.detach()
    W2, b2 = ffn.w_2.weight.detach(), ffn.w_2.bias.detach()
    with torch.no_grad():
        no_relu = ffn.w_2(ffn.w_1(x1))                   # two linear layers, nothing between
        M = W2 @ W1                                      # (4, 4): one matrix
        c = W2 @ b1 + b2                                 # (4,):   one bias
        one_layer = x1 @ M.T + c
        with_relu = ffn(x1)
    show("M = w_2.weight @ w_1.weight", M)
    show("c = w_2.weight @ w_1.bias + w_2.bias", c)
    print()
    print("without ReLU: max |w_2(w_1(x)) - (x M^T + c)| below 1e-6:", (no_relu - one_layer).abs().max().item() < 1e-6)
    print("with ReLU:    max |ffn(x)      - (x M^T + c)|            =", f4((with_relu - one_layer).abs().max()))
    print("rank of M:", torch.linalg.matrix_rank(M).item(), " (at most D = 4, whatever d_ff is)")


def item_dropout():
    torch.manual_seed(0)
    drop = nn.Dropout(0.5)
    ones = torch.ones(8)
    drop.train()
    print("train mode, p=0.5:", drop(ones).tolist())
    drop.eval()
    print("eval mode,  p=0.5:", drop(ones).tolist())
    zero = nn.Dropout(0.0)
    zero.train()
    print("train mode, p=0.0:", zero(ones).tolist(), " (the tiny model's setting)")
    t = trace()
    hidden = t["h"]                            # (1, 4, 8)
    print("tiny ffn.dropout(hidden) is hidden:", t["layer"].ffn.dropout(hidden) is hidden)
    print()
    torch.manual_seed(0)
    ffn = PositionwiseFeedForward(4, 8, dropout=0.5)
    x = torch.ones(1, 1, 4)
    ffn.train()
    with torch.no_grad():
        hidden = ffn.dropout(F.relu(ffn.w_1(x)))
    print("hidden vector after ReLU and dropout (train, p=0.5):")
    print("  " + row(hidden[0, 0]))
    print("  zeros in it:", int((hidden == 0).sum()), "of 8")


def item_layernorm_hand():
    t = trace()
    s = t["s1"][0, 0]
    print("input: s1[0, 0] = x0[0, 0] + a[0, 0] =", row(s))
    r = layer_norm_by_hand(s)
    v = [float(q) for q in s]
    print(f"1. mean      ≈ ({' + '.join(p4(q) for q in v)}) / 4 ≈ {f4(sum(v))} / 4 ≈ {f4(r['mean'])}")
    print("2. deviation = each entry minus the mean")
    for i in range(4):
        print(f"     {f4(v[i]):>7} - {p4(r['mean'])} ≈ {f4(r['dev'][i]):>7}    squared ≈ {f4(r['sq'][i])}")
    print(f"3. variance  ≈ ({' + '.join(f4(q) for q in r['sq'])}) / 4 ≈ {f4(sum(r['sq']))} / 4 ≈ {f4(r['var'])}")
    print(f"4. add eps and take the square root: sqrt({f4(r['var'])} + 0.00001) ≈ {f4(r['std'])}")
    print("5. divide each deviation by that number")
    for i in range(4):
        print(f"     {f4(r['dev'][i]):>7} / {f4(r['std'])} ≈ {f4(r['z'][i]):>7}")
    norm = t["layer"].sub1.norm
    print("6. multiply by the gain and add the bias:  gain =", norm.weight.tolist(), " bias =", norm.bias.tolist())
    print("   by hand :", "[" + ", ".join(f"{f4(q):>7}" for q in r["y"]) + "]")
    print("   the code:", row(t["x1"][0, 0]), " = sub1.norm(s1)[0, 0] = x1[0, 0]")
    print("   largest |difference| below 1e-6:",
          max(abs(q - float(m)) for q, m in zip(r["y"], t["x1"][0, 0])) < 1e-6)
    print(f"check: the result has mean {f4(sum(r['y']) / 4)} and variance {f4(sum(q * q for q in r['y']) / 4)}")


def item_layernorm_defaults():
    ln = nn.LayerNorm(4)
    print(ln)
    print("normalized_shape:", ln.normalized_shape)
    print("eps:", ln.eps)
    print("weight (the gain, gamma):", ln.weight.tolist(), " requires_grad:", ln.weight.requires_grad)
    print("bias   (beta):           ", ln.bias.tolist(), " requires_grad:", ln.bias.requires_grad)
    print("parameters:", sum(p.numel() for p in ln.parameters()), "= 2 * D")
    v = torch.tensor([[1.0, 2.0, 3.0, 6.0]])
    print()
    print("v =", v[0].tolist())
    print("biased variance   (divide by 4):", f4(v.var(unbiased=False)))
    print("unbiased variance (divide by 3):", f4(v.var(unbiased=True)))
    print("LayerNorm(v)                 :", row(ln(v)[0].detach()))
    print("(v - mean)/sqrt(biased + eps):", row(((v - v.mean()) / (v.var(unbiased=False) + ln.eps).sqrt())[0]))
    const = torch.full((1, 4), 5.0)
    print("LayerNorm([5, 5, 5, 5])      :", row(ln(const)[0].detach()), " (variance 0; eps keeps the division defined)")
    print("LayerNorm(10 * v) equals LayerNorm(v) to 1e-5:", torch.allclose(ln(10 * v), ln(v), atol=1e-5))


def item_batchnorm_vs():
    x = torch.tensor([[1.0, 2.0, 3.0, 6.0],
                      [0.0, 4.0, 4.0, 0.0],
                      [5.0, 0.0, -1.0, 2.0]])           # (3, 4): 3 examples, 4 features
    ln, bn = nn.LayerNorm(4), nn.BatchNorm1d(4)
    bn.train()
    with torch.no_grad():
        yl, yb = ln(x), bn(x)
        x2 = x.clone()
        x2[2] = torch.tensor([50.0, -20.0, 7.0, 9.0])   # change ONLY example 2
        yl2 = ln(x2)
        bn2 = nn.BatchNorm1d(4)
        bn2.train()
        yb2 = bn2(x2)
    show("x (3 examples, 4 features)", x)
    show("LayerNorm(x): statistics along each ROW", yl)
    print("  row means   :", row(yl.mean(dim=1)), " row variances   :", row(yl.var(dim=1, unbiased=False)))
    show("BatchNorm1d(x), train mode: statistics down each COLUMN", yb)
    print("  column means:", row(yb.mean(dim=0)), " column variances:", row(yb.var(dim=0, unbiased=False)))
    print()
    print("now change example 2 only and look at example 0:")
    print("  LayerNorm  row 0 before", row(yl[0]), " after", row(yl2[0]), " same:", torch.equal(yl[0], yl2[0]))
    print("  BatchNorm  row 0 before", row(yb[0]), " after", row(yb2[0]), " same:", torch.equal(yb[0], yb2[0]))
    print("BatchNorm1d parameters and buffers:", [k for k in bn.state_dict()])
    print("LayerNorm   parameters and buffers:", [k for k in ln.state_dict()])


def stack_config(n_layers: int, pre_norm: bool = False) -> TransformerConfig:
    """The wider, deeper configuration used for the measurements through a stack."""
    return TransformerConfig(src_vocab=16, tgt_vocab=16, d_model=16, n_layers=n_layers, n_heads=2,
                             d_ff=32, dropout=0.0, max_len=32, share_embeddings=True,
                             pre_norm=pre_norm, pad_idx=0)


def rms(t: torch.Tensor) -> float:
    """Root mean square: the square root of the mean of the squared entries."""
    return t.pow(2).mean().sqrt().item()


def scale_through_stack(seed: int, n_layers: int = 12, with_norm: bool = True) -> list[float]:
    """RMS of the activations after the input and after each of n_layers post-LN layers.

    with_norm=False swaps every SublayerConnection.norm for nn.Identity(), which
    leaves x + Sublayer(x): the residual connection with no normalisation.
    """
    torch.manual_seed(seed)
    model = Transformer(stack_config(n_layers)).eval()
    if not with_norm:
        for layer in model.encoder.layers:
            layer.sub1.norm = nn.Identity()
            layer.sub2.norm = nn.Identity()
    g = torch.Generator().manual_seed(1000 + seed)
    src = torch.randint(1, 16, (4, 10), generator=g)
    mask = make_pad_mask(src)
    out = []
    with torch.no_grad():
        x = model.pos_enc(model.src_embed(src))
        out.append(rms(x))
        for layer in model.encoder.layers:
            x = layer(x, mask)
            out.append(rms(x))
    return out


def item_scale():
    print("RMS of the activations entering layer 1 and leaving layers 1, 2, 4, 8, 12")
    print("(d_model 16, d_ff 32, 2 heads, 12 post-LN encoder layers, 4 sentences of 10 tokens)")
    print("seed  norm      input     L1      L2      L4      L8       L12")
    pick = [0, 1, 2, 4, 8, 12]
    for with_norm in (True, False):
        for seed in (0, 1, 2):
            r = scale_through_stack(seed, 12, with_norm)
            label = "LayerNorm" if with_norm else "none     "
            print(f"{seed}     {label} " + " ".join(f"{r[i]:7.3f}" for i in pick))


def grad_config(pre_norm: bool, n_layers: int = 6) -> TransformerConfig:
    """Configuration for the gradient measurement: 6 + 6 layers, d_model 64."""
    return TransformerConfig(src_vocab=16, tgt_vocab=16, d_model=64, n_layers=n_layers, n_heads=4,
                             d_ff=256, dropout=0.0, max_len=32, share_embeddings=True,
                             pre_norm=pre_norm, pad_idx=0)


def grad_norms(seed: int, pre_norm: bool, n_layers: int = 6) -> dict:
    """Norm of d(loss)/d(ffn.w_2.weight) for every encoder and decoder layer at initialisation.

    The loss is the plain cross-entropy of the full model on one random batch of
    64 source sentences (10 tokens) and targets (10 tokens); nothing is trained.
    """
    torch.manual_seed(seed)
    model = Transformer(grad_config(pre_norm, n_layers)).eval()
    g = torch.Generator().manual_seed(1000 + seed)
    src = torch.randint(3, 16, (64, 10), generator=g)
    tgt = torch.randint(3, 16, (64, 11), generator=g)
    logits = model(src, tgt[:, :-1])
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
    model.zero_grad()
    loss.backward()
    return {"encoder": [layer.ffn.w_2.weight.grad.norm().item() for layer in model.encoder.layers],
            "decoder": [layer.ffn.w_2.weight.grad.norm().item() for layer in model.decoder.layers]}


SEEDS = (0, 1, 2, 3, 4)


def item_gradnorm():
    print("norm of the gradient of the loss with respect to ffn.w_2.weight, layers 1..6, at initialisation")
    print("(6 encoder + 6 decoder layers, d_model 64, d_ff 256, 4 heads, batch 64, no training)")
    for stack in ("decoder", "encoder"):
        print(f"{stack} stack")
        print("seed  variant   L1      L2      L3      L4      L5      L6      L6/L1")
        for pre in (False, True):
            for seed in SEEDS:
                g = grad_norms(seed, pre)[stack]
                label = "pre-LN " if pre else "post-LN"
                print(f"{seed}     {label}  " + " ".join(f"{v:7.4f}" for v in g) + f" {g[-1] / g[0]:7.2f}")


def item_prenorm():
    torch.manual_seed(0)
    x = torch.tensor([[1.0, 2.0, 3.0, 6.0]])            # (1, 4): one position, D = 4

    def double(y):                                      # a stand-in sublayer: Sublayer(y) = 2y
        return 2 * y

    post = SublayerConnection(4, dropout=0.0, pre_norm=False)
    pre = SublayerConnection(4, dropout=0.0, pre_norm=True)
    with torch.no_grad():
        print("x                         =", row(x[0]))
        print("Sublayer(y) = 2 * y")
        print()
        print("post-LN branch (line 143): norm(x + dropout(sublayer(x)))")
        print("  sublayer(x)             =", row(double(x)[0]))
        print("  x + sublayer(x)         =", row((x + double(x))[0]))
        print("  norm(that)              =", row(post.norm(x + double(x))[0]))
        print("  SublayerConnection      =", row(post(x, double)[0]))
        print()
        print("pre-LN branch (line 142):  x + dropout(sublayer(norm(x)))")
        print("  norm(x)                 =", row(pre.norm(x)[0]))
        print("  sublayer(norm(x))       =", row(double(pre.norm(x))[0]))
        print("  x + that                =", row((x + double(pre.norm(x)))[0]))
        print("  SublayerConnection      =", row(pre(x, double)[0]))
        print()
        yp, yq = post(x, double), pre(x, double)
        print(f"post-LN output: mean {f4(yp.mean())}, variance {f4(yp.var(unbiased=False))}  (gain 1, bias 0; variance rounds to 1 for this input)")
        print(f"pre-LN output:  mean {f4(yq.mean())}, variance {f4(yq.var(unbiased=False))}  (x passes through untouched)")


def item_no_parent():
    """A feed-forward class written without nn.Module as its parent."""
    class Plain:                                    # no parent class
        def __init__(self, d_model, d_ff):
            self.w_1 = nn.Linear(d_model, d_ff)
            self.w_2 = nn.Linear(d_ff, d_model)

        def forward(self, x):
            return self.w_2(F.relu(self.w_1(x)))

    class Holder(nn.Module):                        # a surrounding module that holds one Plain
        def __init__(self):
            super().__init__()
            self.ffn = Plain(4, 8)                  # 4*8 + 8 + 8*4 + 4 = 76 numbers
            self.other = nn.Linear(4, 4)            # 4*4 + 4 = 20 numbers

    plain = Plain(4, 8)
    try:
        plain(torch.zeros(4))
        print("plain(x): no error")
    except TypeError as e:                          # the message is the point of this item
        print(f"plain(x):          TypeError: {e}")
    print("plain.forward(x):  works, output shape", tuple(plain.forward(torch.zeros(4)).shape))
    n = sum(p.numel() for p in Holder().parameters())
    print(f"parameters the surrounding module reports: {n} (the 20 of `other`; the 76 of `ffn` are missing)")


def item_position_derivative():
    """How much position 0's output moves when another position's input vector is nudged."""
    t = trace()
    layer, x0, mask = t["layer"], t["x0"], t["mask"]
    print("largest |entry| of d(sum of position 0's output) / d(input vector at position p)")
    for label, fn in (("feed-forward network", lambda z: layer.ffn(z)),
                      ("self-attention     ", lambda z: layer.self_attn(z, z, z, mask))):
        xin = x0.clone().requires_grad_(True)
        jac = torch.autograd.grad(fn(xin)[0, 0].sum(), xin)[0][0]          # (S, D)
        print(f"  {label}:", "  ".join(f"p={p} {f4(jac[p].abs().max())}" for p in range(jac.shape[0])))
    print("position 3 is padding: the mask hides it from attention")


def item_layernorm_limits():
    """Two ways LayerNorm's output differs from the clean picture: a tiny input, and the wrong variance."""
    ln = nn.LayerNorm(4)
    v = torch.tensor([1.0, 2.0, 3.0, 6.0])
    with torch.no_grad():
        print("LayerNorm(v)          :", row(ln(v)))
        print("LayerNorm(0.001 * v)  :", row(ln(0.001 * v)))
        print(f"  variance of 0.001 * v = {(0.001 * v).var(unbiased=False).item():.1e}, eps = {ln.eps:.0e}")
        unbiased = (v - v.mean()) / (v.var(unbiased=True) + ln.eps).sqrt()
        print("divide by D - 1 instead of D:", row(unbiased))
        print(f"  ratio to LayerNorm(v) = {(unbiased[0] / ln(v)[0]).item():.4f};"
              f" sqrt(3/4) = {(3 / 4) ** 0.5:.4f}")
        small = 0.001 * v                       # (4,)
        small_wrong = (small - small.mean()) / (small.var(correction=1) + ln.eps).sqrt()
        var = small.var(correction=0)            # scalar
        factor = ((var + ln.eps) / (4 * var / 3 + ln.eps)).sqrt()
        print(f"  for 0.001 * v: ratio = {(small_wrong[0] / ln(small)[0]).item():.4f};"
              f" epsilon-aware factor = {factor.item():.4f}")


def item_layernorm_gain():
    """The post-LN output after the gain and the bias have moved, and when the sum is a constant vector."""
    x = torch.tensor([[1.0, 2.0, 3.0, 6.0]])
    ln = nn.LayerNorm(4)
    with torch.no_grad():
        ln.weight.copy_(torch.tensor([2.0, 2.0, 0.5, 1.0]))
        ln.bias.copy_(torch.tensor([1.0, 0.0, 0.0, -1.0]))
        y = ln(x)
        print("gain =", row(ln.weight), " bias =", row(ln.bias))
        print("LayerNorm(x)          =", row(y[0]))
        print(f"  mean {f4(y.mean())}, variance {f4(y.var(unbiased=False))}")
        again = nn.LayerNorm(4)(y)               # (1, 4)
        print("a second default LayerNorm:", row(again[0]))
        print("  largest change:", f4((again - y).abs().max()))
        post = SublayerConnection(4, 0.0, pre_norm=False)
        z = post(x, lambda v: -v)                   # x + (-x) is all zeros
        print("post-LN with Sublayer(y) = -y (gain 1, bias 0):", row(z[0]))
        print(f"  mean {f4(z.mean())}, variance {f4(z.var(unbiased=False))}")


def item_function_arg():
    def apply_twice(v, fn):          # fn is a parameter that holds a function
        return fn(fn(v))

    def add_three(v):
        return v + 3

    print("apply_twice(10, add_three)        =", apply_twice(10, add_three))
    print("apply_twice(10, lambda v: v * 2)  =", apply_twice(10, lambda v: v * 2))
    print("type(add_three)                   =", type(add_three).__name__)
    print("type(lambda v: v * 2)             =", type(lambda v: v * 2).__name__)
    print("callable(add_three), callable(7)  =", callable(add_three), callable(7))
    lin = nn.Linear(2, 2)
    print("callable(nn.Linear(2, 2))         =", callable(lin), " (a module is called like a function)")


def item_lambda():
    mask = "MASK"

    def attend(q, k, v, m):          # four arguments, like self_attn
        return f"attend({q}, {k}, {v}, {m})"

    one_arg = lambda y: attend(y, y, y, mask)      # noqa: E731  (the lesson's subject)
    print("one_arg('x')            =", one_arg("x"))
    print("one_arg.__name__        =", one_arg.__name__)
    print("names it closes over    =", one_arg.__code__.co_freevars)
    mask = "NEW MASK"                # the closure looks the name up when it is CALLED
    print("after mask = 'NEW MASK' =", one_arg("x"))


def item_encoder_layer():
    t = trace()
    names = [("src", "token ids", "(B, S)"), ("mask", "src_mask", "(B, 1, 1, S)"),
             ("x0", "x on entry", "(B, S, D)"), ("a", "self_attn(x, x, x, src_mask)", "(B, S, D)"),
             ("s1", "x + a", "(B, S, D)"), ("x1", "sub1 output = norm(x + a)", "(B, S, D)"),
             ("h_pre", "ffn.w_1(x1)", "(B, S, d_ff)"), ("h", "relu(...)", "(B, S, d_ff)"),
             ("f", "ffn.w_2(...) = ffn(x1)", "(B, S, D)"), ("s2", "x1 + f", "(B, S, D)"),
             ("x2", "sub2 output = norm(x1 + f)", "(B, S, D)")]
    print(f"{'name':<6} {'what it is':<30} {'letters':<14} numbers")
    for key, what, letters in names:
        print(f"{key:<6} {what:<30} {letters:<14} {tuple(t[key].shape)}")
    print()
    print("attention weights kept in layer.self_attn.attn:", tuple(t["layer"].self_attn.attn.shape), "(B, H, S, S)")
    print("weight every position gives to the padded position 3, head 0:",
          [f4(w) for w in t["layer"].self_attn.attn[0, 0, :, 3]])


def item_sublayer_hand():
    t = trace()
    print("follow entry [0, 0, 0]: sentence 0, position 0 (token id 3), feature 0")
    show("x0[0, 0]  (the layer's input at position 0)", t["x0"][0, 0])
    show("a[0, 0]   (self-attention output at position 0; Parts 2 and 3 compute it)", t["a"][0, 0])
    print(f"residual 1: s1[0,0,0] = x0[0,0,0] + a[0,0,0] ≈ {f4(t['x0'][0, 0, 0])} + ({f4(t['a'][0, 0, 0])})"
          f" ≈ {f4(t['x0'][0, 0, 0] + t['a'][0, 0, 0])}")
    show("s1[0, 0]", t["s1"][0, 0])
    r1 = layer_norm_by_hand(t["s1"][0, 0])
    print(f"norm 1:     mean {f4(r1['mean'])}, variance {f4(r1['var'])}, sqrt(variance + eps) {f4(r1['std'])}")
    print(f"            x1[0,0,0] ≈ ({f4(t['s1'][0, 0, 0])} - {p4(r1['mean'])}) / {f4(r1['std'])} ≈ {f4(r1['y'][0])}")
    show("x1[0, 0]", t["x1"][0, 0])
    show("f[0, 0]   (feed-forward output at position 0; computed by hand in `ffn_hand`)", t["f"][0, 0])
    print(f"residual 2: s2[0,0,0] = x1[0,0,0] + f[0,0,0] ≈ {f4(t['x1'][0, 0, 0])} + ({f4(t['f'][0, 0, 0])})"
          f" ≈ {f4(t['x1'][0, 0, 0] + t['f'][0, 0, 0])}")
    show("s2[0, 0]", t["s2"][0, 0])
    r2 = layer_norm_by_hand(t["s2"][0, 0])
    print(f"norm 2:     mean {f4(r2['mean'])}, variance {f4(r2['var'])}, sqrt(variance + eps) {f4(r2['std'])}")
    print(f"            x2[0,0,0] ≈ ({f4(t['s2'][0, 0, 0])} - {p4(r2['mean'])}) / {f4(r2['std'])} ≈ {f4(r2['y'][0])}")
    print(f"the model:  model.encode(src, src_mask)[0, 0, 0] = {f4(t['memory'][0, 0, 0])}")
    print("by hand equals the model to 1e-5:", abs(r2["y"][0] - float(t["memory"][0, 0, 0])) < 1e-5)


def item_encoder_output():
    t = trace()
    enc = t["model"].encoder
    print("encoder.layers:", type(enc.layers).__name__, "of length", len(enc.layers))
    print("encoder.norm  :", enc.norm)
    show("memory = model.encode(src, src_mask)", t["memory"])
    print("step-by-step x2 equals memory:", torch.equal(t["x2"], t["memory"]))
    print("mean of each position's 4 numbers    :", row(t["memory"][0].mean(dim=-1)))
    print("variance of each position's 4 numbers:", row(t["memory"][0].var(dim=-1, unbiased=False)))


def item_modulelist():
    class WithList(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [nn.Linear(4, 4) for _ in range(2)]                  # plain Python list

    class WithModuleList(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(2)])   # registered

    for cls in (WithList, WithModuleList):
        m = cls()
        print(cls.__name__)
        print("  parameters found :", sum(p.numel() for p in m.parameters()))
        print("  state_dict keys  :", list(m.state_dict().keys()))
        m.double()                                       # ask the module to convert to float64
        print("  after m.double() :", m.layers[0].weight.dtype)
        try:
            torch.optim.SGD(m.parameters(), lr=0.1)
            print("  optimizer        : built")
        except ValueError as e:
            print("  optimizer        : ValueError:", e)


def item_deepcopy():
    cfg = common.tiny_config()
    torch.manual_seed(0)
    one = EncoderLayer(cfg)
    clones = [copy.deepcopy(one) for _ in range(2)]      # copy ONE layer twice
    w0, w1 = clones[0].ffn.w_1.weight, clones[1].ffn.w_1.weight
    print("A. copy.deepcopy of ONE layer, twice (the Annotated Transformer's `clones`)")
    print("   same numbers  :", torch.equal(w0, w1))
    print("   same object   :", w0 is w1)
    with torch.no_grad():
        w0[0, 0] += 1.0
    print("   after adding 1 to copy 0's first weight, still the same numbers:", torch.equal(w0, w1))
    print()
    cfg2 = common.tiny_config()
    cfg2.n_layers = 2
    torch.manual_seed(0)
    enc = Encoder(cfg2)                                  # lines 165-166, as written
    v0, v1 = enc.layers[0].ffn.w_1.weight, enc.layers[1].ffn.w_1.weight
    print("B. lines 165-166 as written: EncoderLayer(cfg) is called once per layer")
    print("   same numbers  :", torch.equal(v0, v1))
    print("   largest |difference| between layer 0 and layer 1 weights:", f4((v0 - v1).abs().max()))
    torch.manual_seed(0)
    plain = nn.ModuleList([EncoderLayer(cfg2) for _ in range(cfg2.n_layers)])   # no deepcopy
    same = all(torch.equal(p, q) for p, q in zip(enc.layers.parameters(), plain.parameters()))
    print("   same seed, built WITHOUT copy.deepcopy, every parameter equal:", same)
    print()
    a, b = [1, [2, 3]], None
    b = copy.copy(a)
    c = copy.deepcopy(a)
    a[1].append(4)
    print("C. on a nested list: a = [1, [2, 3]]; b = copy.copy(a); c = copy.deepcopy(a); a[1].append(4)")
    print("   a =", a, "  b =", b, "  c =", c)


def item_final_norm():
    for pre in (False, True):
        cfg = stack_config(6, pre)
        torch.manual_seed(0)
        model = Transformer(cfg).eval()
        g = torch.Generator().manual_seed(1000)
        src = torch.randint(1, 16, (4, 10), generator=g)
        mask = make_pad_mask(src)
        with torch.no_grad():
            x = model.pos_enc(model.src_embed(src))
            for layer in model.encoder.layers:
                x = layer(x, mask)
            y = model.encoder.norm(x)
        v_before = x.var(dim=-1, unbiased=False)
        v_after = y.var(dim=-1, unbiased=False)
        print(f"pre_norm={pre!s:<5}  encoder.norm = {model.encoder.norm}")
        print(f"   after the last layer: per-position variance from {f4(v_before.min())} to {f4(v_before.max())}")
        print(f"   after encoder.norm  : per-position variance from {f4(v_after.min())} to {f4(v_after.max())}")
    ident = nn.Identity()
    t = torch.tensor([1.0, 2.0, 3.0])
    print("nn.Identity()(t) is t:", ident(t) is t, "  parameters:", sum(p.numel() for p in ident.parameters()))


def equivariance_errors(seed: int = 0, perm=(2, 0, 3, 1)) -> dict:
    """Largest |encoder(permuted input) - permuted encoder(input)| with and without positions."""
    model = common.tiny_model(seed)
    src, _, _ = common.tiny_batch()
    perm = list(perm)
    src_p = src[:, perm]
    out = {}
    with torch.no_grad():
        for name, embed in (("no_positions", model.src_embed),
                            ("with_positions", lambda s: model.pos_enc(model.src_embed(s)))):
            y = model.encoder(embed(src), make_pad_mask(src))
            y_p = model.encoder(embed(src_p), make_pad_mask(src_p))
            out[name] = (y_p - y[:, perm]).abs().max().item()
            out[name + "_y"] = y
            out[name + "_yp"] = y_p
    return out


def item_equivariance():
    src, _, _ = common.tiny_batch()
    perm = [2, 0, 3, 1]
    r = equivariance_errors(0, perm)
    print("src           =", src.tolist(), "   permutation =", perm, "   src permuted =", src[:, perm].tolist())
    print()
    show("A. no positional encoding: encoder(embed(src))", r["no_positions_y"])
    show("   encoder(embed(src permuted))", r["no_positions_yp"])
    print(f"   largest |encoder(permuted) - permuted(encoder)| below 1e-5: {r['no_positions'] < 1e-5}")
    print()
    show("B. with positional encoding: encoder(pos_enc(embed(src)))", r["with_positions_y"])
    show("   encoder(pos_enc(embed(src permuted)))", r["with_positions_yp"])
    print(f"   largest |encoder(permuted) - permuted(encoder)| = {f4(r['with_positions'])}")
    print()
    print("seed  no_positions below 1e-5  with_positions")
    for seed in (0, 1, 2):
        e = equivariance_errors(seed, perm)
        print(f"{seed}     {str(e['no_positions'] < 1e-5):<24} {f4(e['with_positions'])}")


def item_mistakes():
    t = trace()
    layer, x0, mask = t["layer"], t["x0"], t["mask"]

    def attempt(label, fn):
        try:
            fn()
            print(f"{label}\n   no error")
        except Exception as e:                      # the message is the point of this item
            print(f"{label}\n   {type(e).__name__}: {str(e).splitlines()[0]}")

    class NoSuper(nn.Module):
        def __init__(self):
            self.w_1 = nn.Linear(4, 8)              # super().__init__() was forgotten

    attempt("1. forgetting super().__init__()", NoSuper)
    bad = PositionwiseFeedForward(4, 8)
    bad.w_2 = nn.Linear(4, 4)                       # should take d_ff = 8 numbers in
    attempt("2. w_2 built as nn.Linear(d_model, d_model) instead of nn.Linear(d_ff, d_model)",
            lambda: bad(x0))
    attempt("3. passing the RESULT of the attention call instead of a function",
            lambda: layer.sub1(x0, layer.self_attn(x0, x0, x0, mask)))
    attempt("4. passing self_attn itself: it needs query, key and value, the wrapper gives it one",
            lambda: layer.sub1(x0, layer.self_attn))
    attempt("5. nn.LayerNorm(8) applied to vectors of length 4",
            lambda: nn.LayerNorm(8)(x0))
    with torch.no_grad():
        relu_last = F.relu(layer.ffn.w_2(layer.ffn.w_1(x0)))
    print("6. ReLU moved to the end, relu(w_2(w_1(x))): no error, but")
    print(f"   smallest output entry = {f4(relu_last.min())}; the sublayer could then only ADD to x, never subtract")


def item_counts():
    layer = trace()["layer"]
    total = 0
    for name, child in layer.named_children():
        n = sum(p.numel() for p in child.parameters())
        total += n
        print(f"{name:<10} {type(child).__name__:<24} {n:>3} parameters")
    print(f"{'total':<35} {total:>3}   counted by PyTorch: {sum(p.numel() for p in layer.parameters())}")
    print("formula: attention 4*(D*D + D) = 80, feed-forward 2*D*d_ff + d_ff + D = 76, two norms 2*(2*D) = 16")
    enc = trace()["model"].encoder
    print("names in encoder.state_dict():")
    for k, v in enc.state_dict().items():
        print(f"  {k:<32} {tuple(v.shape)}")


def item_exercises():
    v = torch.tensor([[2.0, 4.0, 4.0, 6.0]])
    r = layer_norm_by_hand(v[0])
    print("1. LayerNorm([2, 4, 4, 6]): mean", f4(r["mean"]), " variance", f4(r["var"]),
          " sqrt(variance + eps)", f4(r["std"]))
    print("   result", "[" + ", ".join(f"{f4(q):>7}" for q in r["y"]) + "]",
          "  nn.LayerNorm:", row(nn.LayerNorm(4)(v)[0].detach()))
    print("2. feed-forward parameters, big model (D=1024, d_ff=4096):", f"{ffn_count(1024, 4096):,}")
    print("3. F.relu([-1, 2, -3]) =", F.relu(torch.tensor([-1.0, 2.0, -3.0])).tolist())

    def double(y):
        return 2 * y

    with torch.no_grad():
        print("4. x = [2, 4, 4, 6], Sublayer(y) = 2y")
        print("   post-LN:", row(SublayerConnection(4, 0.0, False)(v, double)[0]))
        print("   pre-LN :", row(SublayerConnection(4, 0.0, True)(v, double)[0]))
    t = trace()
    ffn = t["layer"].ffn
    pre, hid, out = ffn_by_hand(t["x1"][0, 1], ffn.w_1.weight.detach(), ffn.w_1.bias.detach(),
                                ffn.w_2.weight.detach(), ffn.w_2.bias.detach())
    print("5. position 1 through the feed-forward network")
    print("   input x1[0, 1]:", row(t["x1"][0, 1]))
    print("   pre   :", "[" + ", ".join(f"{f4(q):>7}" for q in pre) + "]")
    print("   hidden:", "[" + ", ".join(f"{f4(q):>7}" for q in hid) + "]")
    print("   out   :", "[" + ", ".join(f"{f4(q):>7}" for q in out) + "]", " the code:", row(t["f"][0, 1]))
    cfg = common.tiny_config()
    cfg.n_layers = 3
    print("6. tiny configuration with n_layers = 3: encoder parameters =",
          sum(p.numel() for p in Encoder(cfg).parameters()), "= 3 * 172")


def experiment_rows() -> list[dict]:
    """The lesson's Do block: gradient-norm ratio last/first layer, post-LN vs pre-LN, 5 seeds."""
    rows = []
    for pre in (False, True):
        for seed in SEEDS:
            g = grad_norms(seed, pre)
            rows.append({"variant": "pre-LN" if pre else "post-LN", "seed": seed,
                         "decoder_ratio_L6_over_L1": round(g["decoder"][-1] / g["decoder"][0], 4),
                         "encoder_ratio_L6_over_L1": round(g["encoder"][-1] / g["encoder"][0], 4)})
    return rows


def item_experiment(out: str | None = None):
    rows = experiment_rows()
    print("variant  seed  decoder L6/L1  encoder L6/L1")
    for r in rows:
        print(f"{r['variant']:<8} {r['seed']}     {r['decoder_ratio_L6_over_L1']:5.2f}          "
              f"{r['encoder_ratio_L6_over_L1']:5.2f}")
    for variant in ("post-LN", "pre-LN"):
        for stack in ("decoder", "encoder"):
            ratios = [r[f"{stack}_ratio_L6_over_L1"] for r in rows if r["variant"] == variant]
            print(f"{variant} {stack}: ratio from {min(ratios):.2f} to {max(ratios):.2f} over seeds 0-4,"
                  f" mean {sum(ratios) / len(ratios):.2f}")
    if out:
        dest = Path(out).resolve()
        if (common.ROOT / "runs") in [dest, *dest.parents]:
            raise SystemExit("refusing to write under runs/: use a directory under work/")
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "results.json").write_text(json.dumps({"rows": rows}, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {dest / 'results.json'}")


ITEMS = {
    "input": item_input,
    "ffn_params": item_ffn_params,
    "ffn_hand": item_ffn_hand,
    "positionwise": item_positionwise,
    "ffn_count": item_ffn_count,
    "relu": item_relu,
    "dropout": item_dropout,
    "layernorm_hand": item_layernorm_hand,
    "layernorm_defaults": item_layernorm_defaults,
    "batchnorm_vs": item_batchnorm_vs,
    "scale": item_scale,
    "prenorm": item_prenorm,
    "no_parent": item_no_parent,
    "position_derivative": item_position_derivative,
    "layernorm_limits": item_layernorm_limits,
    "layernorm_gain": item_layernorm_gain,
    "gradnorm": item_gradnorm,
    "function_arg": item_function_arg,
    "lambda": item_lambda,
    "encoder_layer": item_encoder_layer,
    "sublayer_hand": item_sublayer_hand,
    "modulelist": item_modulelist,
    "deepcopy": item_deepcopy,
    "final_norm": item_final_norm,
    "encoder_output": item_encoder_output,
    "equivariance": item_equivariance,
    "mistakes": item_mistakes,
    "counts": item_counts,
    "exercises": item_exercises,
    "experiment": item_experiment,
}


def transcript(name: str) -> str:
    """The exact text an item prints (used by the tests and to build the lesson)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ITEMS[name]()
    return buf.getvalue().rstrip("\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("item", nargs="?", default="all", help="an item name, or 'all'")
    ap.add_argument("--list", action="store_true", help="list the item names")
    ap.add_argument("--out", help="with 'experiment': directory for results.json (not under runs/)")
    a = ap.parse_args(argv)
    if a.list:
        print("\n".join(ITEMS))
        return 0
    if a.item == "all":
        for name in ITEMS:
            print(f"===== {name} =====")
            ITEMS[name]()
            print()
        return 0
    if a.item not in ITEMS:
        print(f"unknown item {a.item!r}; try --list", file=sys.stderr)
        return 2
    if a.item == "experiment":
        item_experiment(a.out)
    else:
        ITEMS[a.item]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
