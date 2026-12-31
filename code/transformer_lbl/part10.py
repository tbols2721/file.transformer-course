"""Part 10 of "The Transformer, line by line": the whole model by hand.

`by_hand_forward(model, src, tgt_in)` repeats the forward pass of `code/transformer.py`
with Python lists and the `math` module only. Every intermediate value goes into a
ledger: a name, the lines of code/transformer.py that produce it, its shape, its values.
`capture_real()` runs the real model and records the same values with forward hooks (and
a line tracer for the local variables that no module returns). `compare()` measures their
differences. torch is used only to read the weights out and to compare.

Command line (each item prints a transcript that the lesson quotes):

    python code/transformer_lbl/part10.py list
    python code/transformer_lbl/part10.py ledger
    python code/transformer_lbl/part10.py worked-embedding

Importing this module writes nothing to disk.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

ROOT = common.ROOT
LESSON = ROOT / "tutorial" / "00_transformer_line_by_line_10_whole_model_by_hand.md"
NUMPY_FILE = "code/09_transformer_numpy_backprop.py"

# torch.finfo(torch.float32).min, the value line 63 of code/transformer.py writes
F32_MIN = -3.4028234663852886e+38
DOT_MULS = 0          # multiplications done inside dot() since the last reset


# ============================================================================ the ledger
def shape_of(values):
    """Shape of a nested list, as a tuple; a bare number has shape ()."""
    shape = []
    while isinstance(values, list):
        shape.append(len(values))
        values = values[0]
    return tuple(shape)


class Ledger:
    """An ordered record of every intermediate value of one forward pass."""

    def __init__(self):
        self.entries = []
        self.index = {}

    def add(self, name, lines, values):
        entry = {"name": name, "lines": lines, "shape": shape_of(values), "values": values}
        self.entries.append(entry)
        self.index[name] = entry
        return values

    def __getitem__(self, name):
        return self.index[name]["values"]

    def names(self):
        return [e["name"] for e in self.entries]


# ============================================================================ building blocks
def dot(a, b):
    """a[0]*b[0] + a[1]*b[1] + ..., added from left to right."""
    global DOT_MULS
    DOT_MULS += len(a)
    total = 0.0
    for x, y in zip(a, b):
        total += x * y
    return total


def linear(rows, W, b=None):
    """nn.Linear on every row: out[t][j] = dot(W[j], rows[t]) + b[j]."""
    out = []
    for x in rows:
        out.append([dot(W[j], x) + (b[j] if b is not None else 0.0) for j in range(len(W))])
    return out


def add_rows(a, b):
    """Entry-by-entry sum of two tables of the same shape."""
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def softmax(row):
    """exp of each entry (after subtracting the largest), divided by their sum."""
    m = max(row)
    e = [math.exp(x - m) for x in row]
    s = sum(e)
    return [x / s for x in e]


def log_softmax(row):
    """Each entry minus log(sum of exp of all entries)."""
    m = max(row)
    lse = m + math.log(sum(math.exp(x - m) for x in row))
    return [x - lse for x in row]


def layer_norm(rows, gamma, beta, eps=1e-5):
    """Per row: subtract the mean, divide by sqrt(variance + eps), scale and shift."""
    out = []
    for x in rows:
        mean = sum(x) / len(x)
        var = sum((v - mean) ** 2 for v in x) / len(x)
        std = math.sqrt(var + eps)
        out.append([gamma[i] * (x[i] - mean) / std + beta[i] for i in range(len(x))])
    return out


def split_heads(rows, H):
    """(T, D) -> (H, T, Dk): head h takes columns h*Dk .. (h+1)*Dk - 1 of every row."""
    Dk = len(rows[0]) // H
    return [[row[h * Dk:(h + 1) * Dk] for row in rows] for h in range(H)]


def merge_heads(heads):
    """(H, T, Dk) -> (T, D): for each position, head 0's numbers then head 1's."""
    T = len(heads[0])
    return [[x for head in heads for x in head[t]] for t in range(T)]


def positional_encoding(n, D):
    """Rows 0..n-1 of the sinusoid table: sin in even columns, cos in odd columns."""
    pe = []
    for pos in range(n):
        row = [0.0] * D
        for i in range(0, D, 2):
            div = math.exp(i * (-math.log(10000.0) / D))
            row[i] = math.sin(pos * div)
            row[i + 1] = math.cos(pos * div)
        pe.append(row)
    return pe


# ============================================================================ the model, by hand
def embed_and_position(led, tag, W, tokens):
    """Lines 217-222 and 232-243: look up rows, multiply by sqrt(D), add positions."""
    E = W[tag + "_embed.lut.weight"]
    D = len(E[0])
    rows = led.add(f"{tag}.emb_rows", (222, 222), [list(E[t]) for t in tokens])
    scaled = led.add(f"{tag}.emb_scaled", (222, 222),
                     [[v * math.sqrt(D) for v in row] for row in rows])
    pe = led.add(f"{tag}.pe", (232, 240), positional_encoding(len(tokens), D))
    return led.add(f"{tag}.x0", (243, 243), add_rows(scaled, pe))


def multi_head_attention(led, tag, W, pre, query, key, value, mask, H):
    """Lines 100-107 (which call lines 95-98 and 56-69). mask[i][j] True = keep."""
    Dk = len(query[0]) // H
    q_proj = led.add(f"{tag}.q_proj", (101, 101), linear(query, W[pre + "w_q.weight"], W[pre + "w_q.bias"]))
    k_proj = led.add(f"{tag}.k_proj", (102, 102), linear(key, W[pre + "w_k.weight"], W[pre + "w_k.bias"]))
    v_proj = led.add(f"{tag}.v_proj", (103, 103), linear(value, W[pre + "w_v.weight"], W[pre + "w_v.bias"]))
    q = led.add(f"{tag}.q", (97, 98), split_heads(q_proj, H))               # (H, Tq, Dk)
    k = led.add(f"{tag}.k", (97, 98), split_heads(k_proj, H))               # (H, Tk, Dk)
    v = led.add(f"{tag}.v", (97, 98), split_heads(v_proj, H))               # (H, Tk, Dk)
    Tq, Tk = len(query), len(key)
    scores = led.add(f"{tag}.scores", (56, 57),
                     [[[dot(q[h][i], k[h][j]) / math.sqrt(Dk) for j in range(Tk)]
                       for i in range(Tq)] for h in range(H)])               # (H, Tq, Tk)
    masked = led.add(f"{tag}.scores_masked", (58, 63),
                     [[[scores[h][i][j] if mask[i][j] else F32_MIN for j in range(Tk)]
                       for i in range(Tq)] for h in range(H)])
    attn = led.add(f"{tag}.attn", (64, 64),
                   [[softmax(masked[h][i]) for i in range(Tq)] for h in range(H)])
    heads_out = led.add(f"{tag}.heads_out", (69, 69),
                        [[[dot(attn[h][i], [v[h][j][c] for j in range(Tk)]) for c in range(Dk)]
                          for i in range(Tq)] for h in range(H)])            # (H, Tq, Dk)
    merged = led.add(f"{tag}.merged", (105, 106), merge_heads(heads_out))    # (Tq, D)
    return led.add(f"{tag}.out", (107, 107), linear(merged, W[pre + "w_o.weight"], W[pre + "w_o.bias"]))


def residual_and_norm(led, tag, W, pre, x, sublayer_out):
    """Line 143 (post-norm branch): LayerNorm(x + sublayer(x)); dropout is 0 here."""
    res = led.add(f"{tag}.res", (143, 143), add_rows(x, sublayer_out))
    return led.add(f"{tag}.norm", (143, 143), layer_norm(res, W[pre + "norm.weight"], W[pre + "norm.bias"]))


def feed_forward(led, tag, W, pre, x):
    """Line 123: w_2(relu(w_1(x))); dropout is 0 here."""
    pre_act = led.add(f"{tag}.hidden_pre", (123, 123), linear(x, W[pre + "w_1.weight"], W[pre + "w_1.bias"]))
    hidden = led.add(f"{tag}.hidden", (123, 123), [[max(0.0, v) for v in row] for row in pre_act])
    return led.add(f"{tag}.out", (123, 123), linear(hidden, W[pre + "w_2.weight"], W[pre + "w_2.bias"]))


def encoder_layer(led, W, x, src_keep, H):
    """Lines 157-159: self-attention sub-layer, then feed-forward sub-layer."""
    pre = "encoder.layers.0."
    mask = [src_keep for _ in x]                    # every query row may see the same keys
    a = multi_head_attention(led, "enc.self", W, pre + "self_attn.", x, x, x, mask, H)
    x = residual_and_norm(led, "enc.sub1", W, pre + "sub1.", x, a)
    f = feed_forward(led, "enc.ffn", W, pre + "ffn.", x)
    return residual_and_norm(led, "enc.sub2", W, pre + "sub2.", x, f)


def decoder_layer(led, W, x, memory, src_keep, tgt_mask, H):
    """Lines 189-195: masked self-attention, cross-attention, feed-forward."""
    pre = "decoder.layers.0."
    a = multi_head_attention(led, "dec.self", W, pre + "self_attn.", x, x, x, tgt_mask, H)
    x = residual_and_norm(led, "dec.sub1", W, pre + "sub1.", x, a)
    cross_mask = [src_keep for _ in x]
    c = multi_head_attention(led, "dec.cross", W, pre + "cross_attn.", x, memory, memory, cross_mask, H)
    x = residual_and_norm(led, "dec.sub2", W, pre + "sub2.", x, c)
    f = feed_forward(led, "dec.ffn", W, pre + "ffn.", x)
    return residual_and_norm(led, "dec.sub3", W, pre + "sub3.", x, f)


def smoothed_loss(led, logits, target, eps=0.1, pad=0):
    """Lines 341-349: log-softmax, smoothed targets, per-position loss, mean over kept."""
    V = len(logits[0])
    logp = led.add("loss.logp", (342, 342), [log_softmax(row) for row in logits])
    true_dist = led.add("loss.true_dist", (345, 346),
                        [[1.0 - eps if j == t else eps / (V - 1) for j in range(V)] for t in target])
    per_pos = led.add("loss.per_position", (347, 347),
                      [-sum(p * lp for p, lp in zip(true_dist[i], logp[i])) for i in range(len(target))])
    kept = [per_pos[i] for i in range(len(target)) if target[i] != pad]
    return led.add("loss", (348, 349), sum(kept) / len(kept))


def read_weights(model):
    """Every parameter and buffer of the model as nested Python lists of floats."""
    return {name: t.detach().tolist() for name, t in model.state_dict().items()}


def by_hand_forward(model, src, tgt_in, tgt_out=None, weights=None):
    """The forward pass of code/transformer.py for ONE sentence, in pure Python.

    src, tgt_in, tgt_out: lists of token ids (or (1, n) tensors). Returns a Ledger.
    Only the configuration and the weights are read from `model`; `weights` replaces
    them (used to nudge one weight). The order of operations is the model's own.
    """
    cfg = model.cfg
    assert cfg.n_layers == 1 and not cfg.pre_norm, "written for the one-layer post-norm tiny model"
    src, tgt_in, tgt_out = validate_inputs(model, src, tgt_in, tgt_out)
    W = weights if weights is not None else read_weights(model)
    H, pad = cfg.n_heads, cfg.pad_idx
    led = Ledger()
    # lines 309-310: the two masks
    src_keep = led.add("src_mask", (309, 309), [tok != pad for tok in src])
    tgt_mask = led.add("tgt_mask", (310, 310),
                       [[tgt_in[j] != pad and j <= i for j in range(len(tgt_in))]
                        for i in range(len(tgt_in))])
    # line 311 -> 301: encode
    x = embed_and_position(led, "src", W, src)
    memory = encoder_layer(led, W, x, src_keep, H)
    # line 312 -> 304: decode
    y = embed_and_position(led, "tgt", W, tgt_in)
    y = decoder_layer(led, W, y, memory, src_keep, tgt_mask, H)
    # line 312: the generator (no bias)
    logits = led.add("logits", (312, 312), linear(y, W["generator.weight"]))
    if tgt_out is not None:
        smoothed_loss(led, logits, tgt_out, eps=0.1, pad=pad)
    return led


def _ids(x):
    """Extract one nonempty sentence; never silently discard another batch row."""
    if hasattr(x, "tolist"):
        x = x.tolist()
    if not isinstance(x, (list, tuple)) or not x:
        raise ValueError("token ids must be a nonempty list or a one-sentence batch")
    if isinstance(x[0], (list, tuple)):
        if len(x) != 1:
            raise ValueError("pass exactly one sentence, not a multi-sentence batch")
        x = x[0]
    if not x or any(type(t) is not int for t in x):
        raise ValueError("each sentence must contain integer token ids")
    return list(x)


def validate_inputs(model, src, tgt_in, tgt_out=None):
    """Check the one-sentence input contract before computing any ledger entries."""
    src, tgt_in = _ids(src), _ids(tgt_in)
    limit = model.pos_enc.pe.shape[1]
    for name, ids, vocab in (("source", src, model.cfg.src_vocab),
                             ("decoder input", tgt_in, model.cfg.tgt_vocab)):
        if len(ids) > limit:
            raise ValueError(f"{name} must fit the {limit}-position buffer")
        if any(t < 0 or t >= vocab for t in ids):
            raise ValueError(f"{name} ids must lie between 0 and {vocab - 1}")
    if tgt_out is not None:
        tgt_out = _ids(tgt_out)
        if len(tgt_out) != len(tgt_in):
            raise ValueError("target and decoder input lengths must match")
        if any(t < 0 or t >= model.cfg.tgt_vocab for t in tgt_out):
            raise ValueError(f"target ids must lie between 0 and {model.cfg.tgt_vocab - 1}")
        if all(t == model.cfg.pad_idx for t in tgt_out):
            raise ValueError("at least one target must be nonpadding")
    return src, tgt_in, tgt_out


# ============================================================================ the real model
def capture_real(model, src, tgt_in, tgt_out=None):
    """Run the real model once; return {ledger name: tensor} for one sentence.

    Module outputs (and the inputs of w_o, w_2 and the LayerNorms) come from forward
    hooks. Local variables that no module returns (scores before and after masking, the
    per-head outputs, the masks, the pieces of the loss) come from a line tracer that
    reads the locals of code/transformer.py's own functions while they run.
    """
    import torch
    import transformer as T

    got, handles, pos_calls = {}, [], []

    def out_hook(name):
        return lambda mod, args, out: got.__setitem__(name, out.detach().clone()[0])

    def in_out_hook(name_in, name_out):
        def hook(mod, args, out):
            got[name_in] = args[0].detach().clone()[0]
            got[name_out] = out.detach().clone()[0]
        return hook

    def reg(mod, hook):
        handles.append(mod.register_forward_hook(hook))

    for tag, emb in (("src", model.src_embed), ("tgt", model.tgt_embed)):
        reg(emb.lut, out_hook(f"{tag}.emb_rows"))
        reg(emb, out_hook(f"{tag}.emb_scaled"))
    reg(model.pos_enc, lambda mod, args, out: pos_calls.append(out.detach().clone()[0]))
    enc, dec = model.encoder.layers[0], model.decoder.layers[0]
    for tag, mha in (("enc.self", enc.self_attn), ("dec.self", dec.self_attn), ("dec.cross", dec.cross_attn)):
        reg(mha.w_q, out_hook(f"{tag}.q_proj"))
        reg(mha.w_k, out_hook(f"{tag}.k_proj"))
        reg(mha.w_v, out_hook(f"{tag}.v_proj"))
        reg(mha.w_o, in_out_hook(f"{tag}.merged", f"{tag}.out"))
    for tag, sub in (("enc.sub1", enc.sub1), ("enc.sub2", enc.sub2),
                     ("dec.sub1", dec.sub1), ("dec.sub2", dec.sub2), ("dec.sub3", dec.sub3)):
        reg(sub.norm, in_out_hook(f"{tag}.res", f"{tag}.norm"))
    for tag, ffn in (("enc.ffn", enc.ffn), ("dec.ffn", dec.ffn)):
        reg(ffn.w_1, out_hook(f"{tag}.hidden_pre"))
        reg(ffn.w_2, in_out_hook(f"{tag}.hidden", f"{tag}.out"))
    reg(model.generator, out_hook("logits"))

    # ---- the line tracer: snapshots of locals inside three functions of transformer.py
    wanted = {T.scaled_dot_product_attention.__code__: "attention",
              T.Transformer.forward.__code__: "forward",
              T.label_smoothed_loss.__code__: "loss"}
    calls = []                                  # one dict per traced call

    def snapshot(frame):
        return {k: v.detach().clone() for k, v in frame.f_locals.items() if torch.is_tensor(v)}

    def tracer(frame, event, arg):
        kind = wanted.get(frame.f_code)
        if kind is None:
            return None
        call = {"kind": kind, "before": {}}
        calls.append(call)

        def local(frame, event, arg):
            if event == "line":                 # locals as they are BEFORE this line runs
                call["before"][frame.f_lineno] = snapshot(frame)
            elif event == "return":
                call["return"] = arg
            return local
        return local

    old = sys.gettrace()
    sys.settrace(tracer)
    try:
        with torch.no_grad():
            logits = model(src, tgt_in)
            if tgt_out is not None:
                T.label_smoothed_loss(logits, tgt_out, eps=0.1, pad_idx=model.cfg.pad_idx)
    finally:
        sys.settrace(old)
        for h in handles:
            h.remove()

    S, Tn = src.size(1), tgt_in.size(1)
    got["src.x0"], got["tgt.x0"] = pos_calls
    got["src.pe"], got["tgt.pe"] = model.pos_enc.pe[0, :S], model.pos_enc.pe[0, :Tn]
    fwd = next(c for c in calls if c["kind"] == "forward")["before"][311]
    got["src_mask"], got["tgt_mask"] = fwd["src_mask"][0, 0, 0], fwd["tgt_mask"][0, 0]
    att = [c for c in calls if c["kind"] == "attention"]
    for tag, call in zip(("enc.self", "dec.self", "dec.cross"), att):
        b = call["before"]
        got[f"{tag}.q"], got[f"{tag}.k"], got[f"{tag}.v"] = b[57]["q"][0], b[57]["k"][0], b[57]["v"][0]
        got[f"{tag}.scores"] = b[58]["scores"][0]             # after line 57, before the mask
        got[f"{tag}.scores_masked"] = b[64]["scores"][0]      # after line 63
        got[f"{tag}.attn"] = b[65]["attn"][0]                 # after line 64
        got[f"{tag}.heads_out"] = call["return"][0].detach().clone()[0]
    if tgt_out is not None:
        call = next(c for c in calls if c["kind"] == "loss")
        b = call["before"]
        got["loss.logp"] = b[343]["logp"]
        got["loss.true_dist"] = b[347]["true_dist"]
        got["loss.per_position"] = b[348]["loss"]
        got["loss"] = call["return"].detach().clone()
    return got


def compare(led, real):
    """[(name, max |by hand - real|)] for every ledger entry; missing names raise."""
    import torch
    rows = []
    for e in led.entries:
        r = real[e["name"]]
        mine = torch.tensor(e["values"], dtype=torch.float64)
        assert tuple(mine.shape) == tuple(r.shape), (e["name"], mine.shape, r.shape)
        rows.append((e["name"], float((mine - r.to(torch.float64)).abs().max())))
    return rows


def default_case(seed=0):
    model = common.tiny_model(seed)
    src, tgt_in, tgt_out = common.tiny_batch()
    return model, src, tgt_in, tgt_out


def default_ledger():
    model, src, tgt_in, tgt_out = default_case()
    return by_hand_forward(model, src, tgt_in, tgt_out)


# ============================================================================ one weight, backwards
CHOSEN = ("decoder.layers.0.cross_attn.w_o.weight", 0, 1)     # W_o[0][1] of cross-attention


def nudged_weights(W, delta, chosen=CHOSEN):
    """A copy of the weights with `delta` added to the one chosen weight."""
    name, r, c = chosen
    W2 = dict(W)
    W2[name] = [list(row) for row in W[name]]
    W2[name][r][c] += delta
    return W2


def loss_with_nudge(model, delta, chosen=CHOSEN):
    _, src, tgt_in, tgt_out = default_case()
    W = nudged_weights(read_weights(model), delta, chosen)
    return by_hand_forward(model, src, tgt_in, tgt_out, weights=W)


def finite_difference(model, h=1e-5, chosen=CHOSEN):
    """Central difference (L(w+h) - L(w-h)) / (2h) through the pure-Python forward."""
    up = loss_with_nudge(model, +h, chosen)["loss"]
    down = loss_with_nudge(model, -h, chosen)["loss"]
    return up, down, (up - down) / (2 * h)


def autograd_gradient(model, chosen=CHOSEN, double=True):
    """dLoss/dw for the chosen weight from loss.backward() on a copy of the model."""
    import torch
    from transformer import label_smoothed_loss
    name, r, c = chosen
    m = copy.deepcopy(model)
    if double:
        m = m.double()
    _, src, tgt_in, tgt_out = default_case()
    m.zero_grad()
    loss = label_smoothed_loss(m(src, tgt_in), tgt_out, eps=0.1, pad_idx=m.cfg.pad_idx)
    loss.backward()
    return dict(m.named_parameters())[name].grad[r, c].item(), loss.item()


def adam_first_step(w, g, lr, beta1=0.9, beta2=0.98, eps=1e-9):
    """Adam's first update of one weight, every quantity returned for display."""
    m = (1 - beta1) * g                 # first moment, starting from 0
    v = (1 - beta2) * g * g             # second moment, starting from 0
    m_hat = m / (1 - beta1 ** 1)        # bias correction at step t = 1
    v_hat = v / (1 - beta2 ** 1)
    step = lr * m_hat / (math.sqrt(v_hat) + eps)
    return {"m": m, "v": v, "m_hat": m_hat, "v_hat": v_hat, "step": step, "w_new": w - step}


def torch_adam_step(model, chosen=CHOSEN):
    """One optimiser step with the model's own Adam and schedule, in float64."""
    from transformer import label_smoothed_loss, make_optimizer_and_scheduler
    name, r, c = chosen
    m = copy.deepcopy(model).double()
    opt, sched = make_optimizer_and_scheduler(m, d_model=m.cfg.d_model, warmup=4000)
    lr = opt.param_groups[0]["lr"]
    _, src, tgt_in, tgt_out = default_case()
    before = dict(m.named_parameters())[name][r, c].item()
    loss = label_smoothed_loss(m(src, tgt_in), tgt_out, eps=0.1, pad_idx=m.cfg.pad_idx)
    opt.zero_grad()
    loss.backward()
    opt.step()
    after = dict(m.named_parameters())[name][r, c].item()
    return {"lr": lr, "before": before, "after": after}


# ============================================================================ counting
def parameter_formula(V, D, Dff, N, tied=True):
    """Parameter count from the configuration alone; returns (total, parts)."""
    mha = 4 * (D * D + D)                       # four Linear(D, D) with bias
    ffn = (D * Dff + Dff) + (Dff * D + D)       # Linear(D, Dff) and Linear(Dff, D)
    ln = 2 * D                                  # gamma and beta
    enc = mha + ffn + 2 * ln
    dec = 2 * mha + ffn + 3 * ln
    emb = V * D if tied else 3 * V * D
    parts = {"embedding table (tied)": emb, "one attention block": mha, "one feed-forward block": ffn,
             "one LayerNorm": ln, "one encoder layer": enc, "one decoder layer": dec,
             f"encoder stack (N = {N})": N * enc, f"decoder stack (N = {N})": N * dec}
    return emb + N * enc + N * dec, parts


def multiply_formula(V, D, Dff, N, S, T):
    """Multiplications inside dot products for one sentence; returns (total, parts)."""
    enc = 4 * S * D * D + 2 * S * S * D + 2 * S * D * Dff
    dec_self = 4 * T * D * D + 2 * T * T * D
    dec_cross = 2 * T * D * D + 2 * S * D * D + 2 * T * S * D
    dec_ffn = 2 * T * D * Dff
    gen = T * D * V
    parts = {"one encoder layer": enc, "decoder self-attention": dec_self,
             "decoder cross-attention": dec_cross, "decoder feed-forward": dec_ffn,
             "generator": gen}
    return N * enc + N * (dec_self + dec_cross + dec_ffn) + gen, parts


def counted_multiplies():
    """Run the by-hand forward (no loss) and report how many multiplies dot() did."""
    global DOT_MULS
    model, src, tgt_in, _ = default_case()
    W = read_weights(model)
    DOT_MULS = 0
    by_hand_forward(model, src, tgt_in, weights=W)
    return DOT_MULS


# ============================================================================ printing
def f6(x):
    return f"{x:+.6f}"


def fmt_values(values, indent="  "):
    """A nested list as text: one row per line, 6 decimals; booleans as T/F."""
    def cell(v):
        if isinstance(v, bool):
            return "T" if v else "F"
        if v == F32_MIN:
            return "    -3.4e38"
        return f"{v:+.6f}"
    shape = shape_of(values)
    if len(shape) == 0:
        return indent + cell(values)
    if len(shape) == 1:
        return indent + "[" + " ".join(cell(v) for v in values) + "]"
    if len(shape) == 2:
        return "\n".join(fmt_values(row, indent) for row in values)
    return "\n".join(f"{indent}head {h}:\n" + fmt_values(block, indent + "  ")
                     for h, block in enumerate(values))


def lines_text(lines):
    return f"{lines[0]}" if lines[0] == lines[1] else f"{lines[0]}-{lines[1]}"


def show_entries(led, names):
    out = []
    for n in names:
        e = led.index[n]
        out.append(f"{n}   lines {lines_text(e['lines'])}   shape {e['shape']}")
        out.append(fmt_values(e["values"]))
    return "\n".join(out)


def dot_steps(a, b, name_a="a", name_b="b"):
    """The text of a dot product worked term by term, and its value."""
    prods = [x * y for x, y in zip(a, b)]
    total = 0.0
    for p in prods:
        total += p
    lines = [f"    {name_a}[{i}] x {name_b}[{i}] = {f6(x)} x {f6(y)} = {f6(p)}"
             for i, (x, y, p) in enumerate(zip(a, b, prods))]
    lines.append("    sum = " + " ".join(f6(p) for p in prods).replace(" +", " + ").replace(" -", " - ")
                 + f" = {f6(total)}")
    return lines, total


def _close(a, b, tol=1e-9):
    assert abs(a - b) <= tol, (a, b)


# ---- worked examples: one entry of each stage, every arithmetic step printed
def worked_embedding(led=None):
    led = led or default_ledger()
    model, src, *_ = default_case()
    E = read_weights(model)["src_embed.lut.weight"]
    tok = _ids(src)[1]
    out = [f"position 1 of the source holds token id {tok}; row {tok} of the embedding table is",
           fmt_values(E[tok]),
           f"line 222 multiplies by sqrt(d_model) = sqrt({len(E[0])}) = {math.sqrt(len(E[0])):.6f}:"]
    for i, v in enumerate(E[tok]):
        r = v * math.sqrt(len(E[0]))
        _close(r, led["src.emb_scaled"][1][i])
        out.append(f"    {f6(v)} x {math.sqrt(len(E[0])):.6f} = {f6(r)}")
    out.append("src.emb_scaled[1] in the ledger:")
    out.append(fmt_values(led["src.emb_scaled"][1]))
    return "\n".join(out)


def worked_position(led=None):
    led = led or default_ledger()
    D, pos = 4, 1
    out = [f"position pos = {pos}, d_model D = {D}"]
    for i in range(0, D, 2):
        expo = i * (-math.log(10000.0) / D)
        div = math.exp(expo)
        out.append(f"  columns {i} and {i + 1}: div = exp({i} x (-ln(10000)/{D})) = exp({i} x {-math.log(10000.0) / D:.6f})"
                   f" = exp({expo:.6f}) = {div:.6f}")
        out.append(f"    PE[{pos}][{i}] = sin({pos} x {div:.6f}) = sin({pos * div:.6f}) = {f6(math.sin(pos * div))}")
        out.append(f"    PE[{pos}][{i + 1}] = cos({pos} x {div:.6f}) = cos({pos * div:.6f}) = {f6(math.cos(pos * div))}")
        _close(math.sin(pos * div), led["src.pe"][pos][i])
        _close(math.cos(pos * div), led["src.pe"][pos][i + 1])
    out.append("line 243 adds the position row to the scaled embedding row:")
    for i in range(D):
        a, b = led["src.emb_scaled"][pos][i], led["src.pe"][pos][i]
        _close(a + b, led["src.x0"][pos][i])
        out.append(f"    x0[{pos}][{i}] = {f6(a)} + {f6(b)} = {f6(a + b)}")
    return "\n".join(out)


def worked_projection(led=None):
    led = led or default_ledger()
    model = default_case()[0]
    W = read_weights(model)
    Wq, bq = W["encoder.layers.0.self_attn.w_q.weight"], W["encoder.layers.0.self_attn.w_q.bias"]
    x = led["src.x0"][0]
    out = ["x = src.x0[0] (the vector at source position 0):", fmt_values(x),
           "W = row 0 of encoder.layers.0.self_attn.w_q.weight:", fmt_values(Wq[0]),
           f"b = entry 0 of its bias: {f6(bq[0])}", "enc.self.q_proj[0][0] = W . x + b:"]
    steps, total = dot_steps(Wq[0], x, "W", "x")
    out += steps
    out.append(f"    plus bias: {f6(total)} + {f6(bq[0])} = {f6(total + bq[0])}")
    _close(total + bq[0], led["enc.self.q_proj"][0][0])
    out.append(f"ledger enc.self.q_proj[0][0] = {f6(led['enc.self.q_proj'][0][0])}")
    out.append("split into heads (lines 97-98): head 0 takes columns 0-1, head 1 takes columns 2-3")
    out.append("  q_proj[0]     = " + fmt_values(led["enc.self.q_proj"][0], ""))
    out.append("  q[head 0][0]  = " + fmt_values(led["enc.self.q"][0][0], ""))
    out.append("  q[head 1][0]  = " + fmt_values(led["enc.self.q"][1][0], ""))
    return "\n".join(out)


def worked_scores(led=None, tag="enc.self", h=0, i=0):
    led = led or default_ledger()
    q, k = led[f"{tag}.q"][h][i], led[f"{tag}.k"][h]
    Dk = len(q)
    out = [f"{tag}: head {h}, query position {i}", "  q = " + fmt_values(q, "")]
    for j in range(len(k)):
        out.append(f"  key position {j}: k = " + fmt_values(k[j], ""))
        steps, total = dot_steps(q, k[j], "q", "k")
        out += steps
        s = total / math.sqrt(Dk)
        _close(s, led[f"{tag}.scores"][h][i][j])
        out.append(f"    divide by sqrt(d_k) = sqrt({Dk}) = {math.sqrt(Dk):.6f}: {f6(total)} / {math.sqrt(Dk):.6f} = {f6(s)}")
    out.append(f"{tag}.scores[head {h}][{i}]        = " + fmt_values(led[f"{tag}.scores"][h][i], ""))
    out.append(f"{tag}.scores_masked[head {h}][{i}] = " + fmt_values(led[f"{tag}.scores_masked"][h][i], ""))
    return "\n".join(out)


def worked_softmax(led=None, tag="enc.self", h=0, i=0):
    led = led or default_ledger()
    row = led[f"{tag}.scores_masked"][h][i]
    m = max(row)
    out = [f"{tag}: head {h}, query position {i}",
           "  masked scores = " + fmt_values(row, ""), f"  largest score m = {f6(m)}"]
    es = []
    for j, s in enumerate(row):
        e = math.exp(s - m)
        es.append(e)
        if s == F32_MIN:
            out.append(f"    key {j}: exp(-3.4e38 - ({f6(m)})) = exp(-3.4e38) = {e:.6f}")
        else:
            out.append(f"    key {j}: exp({f6(s)} - ({f6(m)})) = exp({f6(s - m)}) = {e:.6f}")
    total = sum(es)
    out.append("  sum of the exponentials = " + " + ".join(f"{e:.6f}" for e in es) + f" = {total:.6f}")
    for j, e in enumerate(es):
        _close(e / total, led[f"{tag}.attn"][h][i][j])
        out.append(f"    weight {j} = {e:.6f} / {total:.6f} = {e / total:.6f}")
    out.append(f"  the weights add to {sum(e / total for e in es):.6f}")
    return "\n".join(out)


def worked_weighted_sum(led=None, tag="enc.self", h=0, i=0):
    led = led or default_ledger()
    a, v = led[f"{tag}.attn"][h][i], led[f"{tag}.v"][h]
    out = [f"{tag}: head {h}, query position {i}", "  weights a = " + fmt_values(a, "")]
    for c in range(len(v[0])):
        col = [v[j][c] for j in range(len(v))]
        out.append(f"  column {c} of the head's values, v[:, {c}] = " + fmt_values(col, ""))
        steps, total = dot_steps(a, col, "a", "v")
        out += steps
        _close(total, led[f"{tag}.heads_out"][h][i][c])
    out.append(f"{tag}.heads_out[head {h}][{i}] = " + fmt_values(led[f"{tag}.heads_out"][h][i], ""))
    out.append(f"merge (lines 105-106): position {i} gets head 0's numbers, then head 1's")
    for hh in range(len(led[f"{tag}.heads_out"])):
        out.append(f"  heads_out[head {hh}][{i}] = " + fmt_values(led[f"{tag}.heads_out"][hh][i], ""))
    out.append(f"  {tag}.merged[{i}]        = " + fmt_values(led[f"{tag}.merged"][i], ""))
    return "\n".join(out)


def worked_output_projection(led=None):
    led = led or default_ledger()
    W = read_weights(default_case()[0])
    Wo, bo = W["encoder.layers.0.self_attn.w_o.weight"], W["encoder.layers.0.self_attn.w_o.bias"]
    x = led["enc.self.merged"][0]
    out = ["x = enc.self.merged[0]:", fmt_values(x), "W = row 0 of w_o.weight:", fmt_values(Wo[0]),
           "enc.self.out[0][0] = W . x + b:"]
    steps, total = dot_steps(Wo[0], x, "W", "x")
    out += steps
    out.append(f"    plus bias: {f6(total)} + {f6(bo[0])} = {f6(total + bo[0])}")
    _close(total + bo[0], led["enc.self.out"][0][0])
    out.append("enc.self.out[0] in the ledger:")
    out.append(fmt_values(led["enc.self.out"][0]))
    return "\n".join(out)


def worked_residual_norm(led=None, tag="enc.sub1", x_name="src.x0", sub_name="enc.self.out", t=0):
    led = led or default_ledger()
    W = read_weights(default_case()[0])
    pre = {"enc.sub1": "encoder.layers.0.sub1.", "enc.sub2": "encoder.layers.0.sub2.",
           "dec.sub1": "decoder.layers.0.sub1.", "dec.sub2": "decoder.layers.0.sub2.",
           "dec.sub3": "decoder.layers.0.sub3."}[tag]
    gamma, beta = W[pre + "norm.weight"], W[pre + "norm.bias"]
    x, s = led[x_name][t], led[sub_name][t]
    out = [f"residual (line 143): {tag}.res[{t}] = {x_name}[{t}] + {sub_name}[{t}]"]
    r = []
    for i in range(len(x)):
        r.append(x[i] + s[i])
        _close(r[i], led[f"{tag}.res"][t][i])
        out.append(f"    {f6(x[i])} + {f6(s[i])} = {f6(r[i])}")
    n = len(r)
    mean = sum(r) / n
    out.append("LayerNorm of that row (line 143, self.norm):")
    out.append("  mean = (" + " ".join(f6(v) for v in r) + f") / {n} = {f6(sum(r))} / {n} = {f6(mean)}")
    devs = [v - mean for v in r]
    out.append("  deviations (entry - mean)   = " + " ".join(f6(d) for d in devs))
    out.append("  squared deviations          = " + " ".join(f"{d * d:.6f}" for d in devs))
    var = sum(d * d for d in devs) / n
    out.append(f"  variance = {sum(d * d for d in devs):.6f} / {n} = {var:.6f}")
    std = math.sqrt(var + 1e-5)
    out.append(f"  sqrt(variance + eps) = sqrt({var:.6f} + 0.00001) = {std:.6f}")
    for i in range(n):
        y = gamma[i] * devs[i] / std + beta[i]
        _close(y, led[f"{tag}.norm"][t][i])
        out.append(f"    out[{i}] = gamma[{i}] x {f6(devs[i])} / {std:.6f} + beta[{i}]"
                   f" = {gamma[i]:.1f} x {f6(devs[i] / std)} + {beta[i]:.1f} = {f6(y)}")
    out.append(f"{tag}.norm[{t}] in the ledger:")
    out.append(fmt_values(led[f"{tag}.norm"][t]))
    return "\n".join(out)


def worked_ffn(led=None):
    led = led or default_ledger()
    W = read_weights(default_case()[0])
    pre = "encoder.layers.0.ffn."
    x = led["enc.sub1.norm"][0]
    out = ["x = enc.sub1.norm[0]:", fmt_values(x), "W1 row 0:", fmt_values(W[pre + "w_1.weight"][0]),
           "enc.ffn.hidden_pre[0][0] = W1[0] . x + b1[0]:"]
    steps, total = dot_steps(W[pre + "w_1.weight"][0], x, "W1", "x")
    out += steps
    b = W[pre + "w_1.bias"][0]
    out.append(f"    plus bias: {f6(total)} + {f6(b)} = {f6(total + b)}")
    _close(total + b, led["enc.ffn.hidden_pre"][0][0])
    out.append("all 8 hidden numbers before ReLU, enc.ffn.hidden_pre[0]:")
    out.append(fmt_values(led["enc.ffn.hidden_pre"][0]))
    out.append("ReLU: max(0, each number), enc.ffn.hidden[0]:")
    out.append(fmt_values(led["enc.ffn.hidden"][0]))
    hdn = led["enc.ffn.hidden"][0]
    out.append("W2 row 0:")
    out.append(fmt_values(W[pre + "w_2.weight"][0]))
    out.append("enc.ffn.out[0][0] = W2[0] . hidden + b2[0]:")
    steps, total = dot_steps(W[pre + "w_2.weight"][0], hdn, "W2", "h")
    out += steps
    b = W[pre + "w_2.bias"][0]
    out.append(f"    plus bias: {f6(total)} + {f6(b)} = {f6(total + b)}")
    _close(total + b, led["enc.ffn.out"][0][0])
    return "\n".join(out)


def worked_logit(led=None, t=0, tok=6):
    led = led or default_ledger()
    E = read_weights(default_case()[0])["generator.weight"]
    x = led["dec.sub3.norm"][t]
    out = [f"x = dec.sub3.norm[{t}] (the decoder's final vector at target position {t}):", fmt_values(x),
           f"E = row {tok} of the tied embedding table (generator.weight[{tok}]):", fmt_values(E[tok]),
           f"logits[{t}][{tok}] = E . x (no bias):"]
    steps, total = dot_steps(E[tok], x, "E", "x")
    out += steps
    _close(total, led["logits"][t][tok])
    out.append(f"logits[{t}] in the ledger (one number per vocabulary entry 0..7):")
    out.append(fmt_values(led["logits"][t]))
    return "\n".join(out)


def worked_loss(led=None, t=0):
    led = led or default_ledger()
    _, _, _, tgt_out = default_case()
    target = _ids(tgt_out)
    z = led["logits"][t]
    m = max(z)
    out = [f"target position {t}: the correct next token is id {target[t]}",
           "  logits z = " + fmt_values(z, ""), f"  largest logit m = {f6(m)}"]
    es = [math.exp(v - m) for v in z]
    for j, (v, e) in enumerate(zip(z, es)):
        out.append(f"    exp(z[{j}] - m) = exp({f6(v - m)}) = {e:.6f}")
    s = sum(es)
    lse = m + math.log(s)
    out.append(f"  sum = {s:.6f};  ln(sum) = {math.log(s):.6f};  m + ln(sum) = {f6(m)} + {math.log(s):.6f} = {f6(lse)}")
    logp = [v - lse for v in z]
    for j, v in enumerate(z):
        _close(logp[j], led["loss.logp"][t][j])
        out.append(f"    logp[{j}] = {f6(v)} - ({f6(lse)}) = {f6(logp[j])}")
    V = len(z)
    off = 0.1 / (V - 1)
    out.append(f"  smoothed target (lines 345-346): 0.9 at token {target[t]}, 0.1 / {V - 1} = {off:.6f} elsewhere")
    terms = []
    for j in range(V):
        p = 0.9 if j == target[t] else off
        terms.append(p * logp[j])
        out.append(f"    {p:.6f} x {f6(logp[j])} = {f6(terms[-1])}")
    loss_t = -sum(terms)
    _close(loss_t, led["loss.per_position"][t])
    out.append(f"  loss at position {t} = -(sum of those 8 products) = -({f6(sum(terms))}) = {loss_t:.6f}")
    pp = led["loss.per_position"]
    out.append("  all positions: " + " ".join(f"{v:.6f}" for v in pp))
    out.append(f"  no target is padding, so all {len(pp)} are kept (line 348)")
    out.append("  mean (line 349) = (" + " + ".join(f"{v:.6f}" for v in pp) + f") / {len(pp)} = {sum(pp) / len(pp):.6f}")
    _close(sum(pp) / len(pp), led["loss"])
    return "\n".join(out)


# ---- transcripts
def t_ledger():
    led = default_ledger()
    out = [f"{'#':>3}  {'name':<24} {'lines':<8} shape"]
    for n, e in enumerate(led.entries, 1):
        out.append(f"{n:>3}  {e['name']:<24} {lines_text(e['lines']):<8} {e['shape']}")
    out.append(f"{len(led.entries)} entries; loss = {led['loss']:.6f}")
    return "\n".join(out)


def t_check():
    model, src, tgt_in, tgt_out = default_case()
    led = by_hand_forward(model, src, tgt_in, tgt_out)
    rows = compare(led, capture_real(model, src, tgt_in, tgt_out))
    out = [f"{'name':<24} max |by hand - real model|"]
    out += [f"{n:<24} {d:.1e}" for n, d in rows]
    worst = max(rows, key=lambda r: r[1])
    out.append(f"{len(rows)} entries compared; worst {worst[1]:.1e} at {worst[0]}; tolerance 1e-6: "
               + ("PASS" if worst[1] < 1e-6 else "FAIL"))
    return "\n".join(out)


def t_check_summary():
    return "\n".join(t_check().split("\n")[-1:])


def t_seeds():
    out = [f"{'seed':>4}  {'worst difference':>16}  at entry                 loss by hand   loss real"]
    worsts = []
    for seed in range(5):
        model, src, tgt_in, tgt_out = default_case(seed)
        led = by_hand_forward(model, src, tgt_in, tgt_out)
        real = capture_real(model, src, tgt_in, tgt_out)
        name, d = max(compare(led, real), key=lambda r: r[1])
        worsts.append(d)
        out.append(f"{seed:>4}  {d:>16.1e}  {name:<24} {led['loss']:.6f}       {float(real['loss']):.6f}")
    out.append(f"range of the worst difference over 5 seeds: {min(worsts):.1e} to {max(worsts):.1e}")
    return "\n".join(out)


def t_nudge(h=1e-3):
    model = default_case()[0]
    base = default_ledger()
    up = loss_with_nudge(model, h)
    name, r, c = CHOSEN
    w = read_weights(model)[name][r][c]
    out = [f"chosen weight: {name}[{r}][{c}] = {f6(w)}; nudge h = {h}",
           f"{'#':>3}  {'name':<24} largest change of any number in the entry"]
    first = None
    for n, (e0, e1) in enumerate(zip(base.entries, up.entries), 1):
        import itertools

        def flat(v):
            return list(itertools.chain.from_iterable(flat(x) for x in v)) if isinstance(v, list) else [v]
        d = max(abs(float(a) - float(b)) for a, b in zip(flat(e0["values"]), flat(e1["values"])))
        if d > 0 and first is None:
            first = n
        if first is not None:
            out.append(f"{n:>3}  {e0['name']:<24} {d:.3e}")
    out.append(f"entries 1 to {first - 1} do not change at all: they are computed before the weight is used")
    out.append("first hop, by hand: dec.cross.out[t][0] changes by h x dec.cross.merged[t][1]")
    for t in range(len(base["dec.cross.merged"])):
        mrg = base["dec.cross.merged"][t][c]
        seen = up["dec.cross.out"][t][r] - base["dec.cross.out"][t][r]
        _close(seen, h * mrg, 1e-12)
        out.append(f"    t={t}: {h} x {f6(mrg)} = {h * mrg:+.9f}   measured change {seen:+.9f}")
    out.append(f"loss: {base['loss']:.9f} -> {up['loss']:.9f}; change {up['loss'] - base['loss']:+.3e};"
               f" change / h = {(up['loss'] - base['loss']) / h:+.6f}")
    return "\n".join(out)


def t_grad():
    model = default_case()[0]
    h = 1e-5
    up, down, fd = finite_difference(model, h)
    g64, loss64 = autograd_gradient(model, double=True)
    g32, _ = autograd_gradient(model, double=False)
    out = [f"h = {h}",
           f"loss(w + h) = {up:.12f}",
           f"loss(w - h) = {down:.12f}",
           f"central difference = ({up:.12f} - {down:.12f}) / (2 x {h}) = {fd:+.9f}",
           f"autograd, float64 copy of the model : {g64:+.9f}   |difference| {abs(fd - g64):.1e}",
           f"autograd, the float32 model         : {g32:+.9f}   |difference| {abs(fd - g32):.1e}"]
    return "\n".join(out)


def t_adam():
    from transformer import noam_lr
    model = default_case()[0]
    name, r, c = CHOSEN
    w = read_weights(model)[name][r][c]
    g, _ = autograd_gradient(model, double=True)
    lr = noam_lr(1, d_model=model.cfg.d_model, warmup=4000)
    a = adam_first_step(w, g, lr)
    ref = torch_adam_step(model)
    out = [f"w = {w:+.12f}   g = dLoss/dw = {g:+.12f}",
           f"learning rate at step 1 (line 321): d_model^-0.5 x min(1^-0.5, 1 x 4000^-1.5)",
           f"    = {model.cfg.d_model ** -0.5} x min(1, {4000 ** -1.5:.6e}) = {lr:.6e}",
           f"m = (1 - 0.9) x g = 0.1 x {g:+.9f} = {a['m']:+.9f}",
           f"v = (1 - 0.98) x g^2 = 0.02 x {g * g:.9f} = {a['v']:.9f}",
           f"m_hat = m / (1 - 0.9^1) = {a['m']:+.9f} / 0.1 = {a['m_hat']:+.9f}",
           f"v_hat = v / (1 - 0.98^1) = {a['v']:.9f} / 0.02 = {a['v_hat']:.9f}",
           f"step = lr x m_hat / (sqrt(v_hat) + 1e-9) = {lr:.6e} x {a['m_hat']:+.9f} / ({math.sqrt(a['v_hat']):.9f} + 1e-9) = {a['step']:+.6e}",
           f"w_new = w - step = {a['w_new']:+.12f}",
           f"torch.optim.Adam:  lr {ref['lr']:.6e}   w before {ref['before']:+.12f}   w after {ref['after']:+.12f}",
           f"|by hand - torch| = {abs(a['w_new'] - ref['after']):.1e}"]
    return "\n".join(out)


def t_adam_all():
    """Section 10.17: the real optimiser's first step on all weights, |move| / lr per parameter."""
    from transformer import label_smoothed_loss, make_optimizer_and_scheduler
    m = copy.deepcopy(default_case()[0]).double()
    opt, _ = make_optimizer_and_scheduler(m, d_model=m.cfg.d_model, warmup=4000)
    lr = opt.param_groups[0]["lr"]
    _, src, tgt_in, tgt_out = default_case()
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    loss = label_smoothed_loss(m(src, tgt_in), tgt_out, eps=0.1, pad_idx=m.cfg.pad_idx)
    opt.zero_grad()
    loss.backward()
    opt.step()
    out = [f"step 1, float64 copy of the model, lr = {lr:.6e}",
           f"{'parameter':42s} {'entries':>7s}  min |move|/lr  max |move|/lr"]
    ratios = []
    for n, p in m.named_parameters():
        r = (p.detach() - before[n]).abs() / lr
        ratios.append(r.flatten())
        out.append(f"{n:42s} {r.numel():7d}  {r.min().item():13.6f}  {r.max().item():13.6f}")
    import torch
    allr = torch.cat(ratios)
    zero = allr == 0
    tiny = (allr > 0) & (allr < 1e-6)
    rest = allr[~zero & ~tiny]
    out += [f"all {allr.numel()} weights: moved exactly 0: {int(zero.sum())};"
            f" moved more than 0 and less than 1e-6 x lr: {int(tiny.sum())};",
            f"    the other {rest.numel()}: between {rest.min().item():.4f} and {rest.max().item():.4f} x lr"]
    return "\n".join(out)


def t_builtin_smoothing():
    """Section 10.14: this file's smoothing convention against PyTorch's built-in label_smoothing."""
    import torch
    import torch.nn.functional as F
    from transformer import label_smoothed_loss
    model, src, tgt_in, tgt_out = default_case()
    m = copy.deepcopy(model).double()
    with torch.no_grad():
        logits = m(src, tgt_in)                                          # (1, T, V)
        ours = label_smoothed_loss(logits, tgt_out, eps=0.1, pad_idx=m.cfg.pad_idx).item()
        builtin = F.cross_entropy(logits[0], tgt_out[0], label_smoothing=0.1, ignore_index=m.cfg.pad_idx).item()
    V = logits.shape[-1]
    return "\n".join([f"targets {tgt_out[0].tolist()}, V = {V}, eps = 0.1, float64 copy of the model",
                      f"this file  (0.1/(V-1) = {0.1 / (V - 1):.6f} to each wrong token, 0.9 to the target): loss {ours:.6f}",
                      f"F.cross_entropy(label_smoothing=0.1) (0.1/V = {0.1 / V:.6f} to every token): loss {builtin:.6f}",
                      f"difference {abs(ours - builtin):.6f}"])


def t_fd_errors():
    """Section 10.16: one-sided and central differences against autograd, float64, h = 1e-5."""
    import torch
    from transformer import label_smoothed_loss
    name, r, c = CHOSEN
    model, src, tgt_in, tgt_out = default_case()
    m = copy.deepcopy(model).double()
    w = dict(m.named_parameters())[name]

    def L(delta):
        with torch.no_grad():
            w[r, c] += delta
            v = label_smoothed_loss(m(src, tgt_in), tgt_out, eps=0.1, pad_idx=m.cfg.pad_idx).item()
            w[r, c] -= delta
        return v

    m.zero_grad()
    label_smoothed_loss(m(src, tgt_in), tgt_out, eps=0.1, pad_idx=m.cfg.pad_idx).backward()
    g = w.grad[r, c].item()
    h = 1e-5
    one = (L(h) - L(0.0)) / h
    cen = (L(h) - L(-h)) / (2 * h)
    return "\n".join([f"{name}[{r}][{c}], float64 copy of the model, h = {h:g}",
                      f"autograd                             : {g:+.12f}",
                      f"one-sided (L(w+h) - L(w)) / h        : {one:+.12f}   error {abs(one - g):.1e}",
                      f"central   (L(w+h) - L(w-h)) / (2h)   : {cen:+.12f}   error {abs(cen - g):.1e}"])


def t_counts():
    from transformer import Transformer, TransformerConfig, count_parameters
    out = []
    tiny, base = common.tiny_config(), TransformerConfig()
    for label, cfg, S, T in (("tiny", tiny, 4, 3), ("base", base, 4, 3), ("base", base, 30, 30)):
        V, D, Dff, N = cfg.src_vocab, cfg.d_model, cfg.d_ff, cfg.n_layers
        if (S, T) == (4, 3):
            total, parts = parameter_formula(V, D, Dff, N)
            out.append(f"--- {label}: V={V} D={D} H={cfg.n_heads} Dk={D // cfg.n_heads} Dff={Dff} N={N}")
            out.append("parameters, from the formula:")
            for k, v in parts.items():
                out.append(f"    {k:<26} {v:>12,}")
            real = count_parameters(Transformer(cfg))
            out.append(f"    {'total':<26} {total:>12,}   count_parameters(model) = {real:,}"
                       f"   {'equal' if real == total else 'DIFFERENT'}")
        mt, mparts = multiply_formula(V, D, Dff, N, S, T)
        out.append(f"multiplications inside dot products, S={S} source tokens, T={T} target tokens:")
        for k, v in mparts.items():
            out.append(f"    {k:<26} {v:>14,}")
        out.append(f"    {'total (N layers)':<26} {mt:>14,}")
        if label == "tiny":
            c = counted_multiplies()
            out.append(f"    counted while the by-hand forward ran: {c:,}   {'equal' if c == mt else 'DIFFERENT'}")
    return "\n".join(out)


def t_weights():
    model = default_case()[0]
    W = read_weights(model)
    out = [f"{'name':<44} shape"]
    for k, v in W.items():
        out.append(f"{k:<44} {shape_of(v)}")
    return "\n".join(out)


def t_table():
    W = read_weights(default_case()[0])
    return "src_embed.lut.weight (8 rows, one per token id; 4 columns):\n" + fmt_values(W["src_embed.lut.weight"])


def t_mistake_order():
    """The common mistake: variance divided by n - 1 instead of n in LayerNorm."""
    led = default_ledger()
    r = led["enc.sub1.res"][0]
    n = len(r)
    mean = sum(r) / n
    ss = sum((v - mean) ** 2 for v in r)
    right = (r[0] - mean) / math.sqrt(ss / n + 1e-5)
    wrong = (r[0] - mean) / math.sqrt(ss / (n - 1) + 1e-5)
    return "\n".join([f"divide by n = {n}     : out[0] = {f6(right)}   (ledger {f6(led['enc.sub1.norm'][0][0])})",
                      f"divide by n - 1 = {n - 1} : out[0] = {f6(wrong)}   wrong by {abs(right - wrong):.6f}"])


def t_no_scale():
    """Ablation: skip the multiplication by sqrt(D) on line 222."""
    model, src, tgt_in, tgt_out = default_case()
    W = read_weights(model)
    base = by_hand_forward(model, src, tgt_in, tgt_out)["loss"]
    # dividing the table by sqrt(D) makes line 222's product equal the raw rows
    D = model.cfg.d_model
    W2 = dict(W)
    W2["src_embed.lut.weight"] = [[v / math.sqrt(D) for v in row] for row in W["src_embed.lut.weight"]]
    W2["tgt_embed.lut.weight"] = W2["src_embed.lut.weight"]
    led = by_hand_forward(model, src, tgt_in, tgt_out, weights=W2)
    return "\n".join([f"with the sqrt(D) scale   : loss {base:.6f}",
                      f"without it (inputs only) : loss {led['loss']:.6f}   src.x0[1] = "
                      + fmt_values(led["src.x0"][1], "")])


def t_pad_row():
    """Zero the padding row where it is used as an INPUT; the loss must not move."""
    model, src, tgt_in, tgt_out = default_case()
    W = read_weights(model)
    base = by_hand_forward(model, src, tgt_in, tgt_out)
    W2 = dict(W)
    zeroed = [list(row) for row in W["src_embed.lut.weight"]]
    zeroed[0] = [0.0] * len(zeroed[0])
    W2["src_embed.lut.weight"] = W2["tgt_embed.lut.weight"] = zeroed
    led = by_hand_forward(model, src, tgt_in, tgt_out, weights=W2)
    return "\n".join([
        "padding row as the model has it : src.x0[3] = " + fmt_values(base["src.x0"][3], "") + f"   loss {base['loss']:.12f}",
        "padding row zeroed on the input : src.x0[3] = " + fmt_values(led["src.x0"][3], "") + f"   loss {led['loss']:.12f}",
        f"loss changed by {abs(led['loss'] - base['loss']):.1e}"])


def numpy_module():
    spec = importlib.util.spec_from_file_location("numpy_backprop_09", ROOT / NUMPY_FILE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["numpy_backprop_09"] = mod
    spec.loader.exec_module(mod)
    return mod


def _captured(fn):
    import contextlib
    import io
    import re
    import numpy as np
    buf = io.StringIO()
    with np.printoptions(precision=4, suppress=True, linewidth=120), contextlib.redirect_stdout(buf):
        fn()
    text = re.sub(r"\(\d+s\)", "(Ns)", buf.getvalue())      # wall-clock seconds vary
    return "\n".join(line.rstrip() for line in text.rstrip("\n").split("\n"))


def t_np_worked():
    m = numpy_module()
    return _captured(lambda: (m.worked_example(causal=False), print("  --- same, with a causal mask ---"),
                              m.worked_example(causal=True)))


def t_np_bugs():
    m = numpy_module()
    return _captured(m.bug_gallery)


def t_np_example():
    m = numpy_module()

    def run():
        inp, tgt = m.make_example([3, 9, 4])
        print("digits  [3, 9, 4]")
        print("input  ", inp.tolist())
        print("target ", tgt.tolist())
        print("T_MAX =", m.T_MAX, " VOCAB =", m.VOCAB, " SEP =", m.SEP, " PAD =", m.PAD)
    return _captured(run)


def t_np_train():
    m = numpy_module()

    def run():
        model, history, acc = m.train_reversal()
        print(f"  final held-out exact match: {acc:.3f}")
        print("  loss every 50 steps:", " ".join(f"{history[i]:.3f}" for i in range(0, len(history), 50)))
    return _captured(run)


def t_np_torch():
    m = numpy_module()
    import numpy as np

    def run():
        fresh = m.DecoderOnlyTransformer(m.VOCAB, 64, 4, 2, 128, m.T_MAX, np.random.default_rng(0), pe="learned")
        m.compare_with_torch(fresh)
    return _captured(run)


def stage(names):
    return lambda: show_entries(default_ledger(), names)


ITEMS = {
    "ledger": t_ledger, "check": t_check, "check-summary": t_check_summary, "seeds": t_seeds,
    "weights": t_weights, "table": t_table,
    "stage-masks": stage(["src_mask", "tgt_mask"]),
    "stage-src-input": stage(["src.emb_rows", "src.emb_scaled", "src.pe", "src.x0"]),
    "stage-enc-qkv": stage(["enc.self.q_proj", "enc.self.q", "enc.self.k", "enc.self.v"]),
    "stage-enc-attn": stage(["enc.self.scores", "enc.self.scores_masked", "enc.self.attn",
                             "enc.self.heads_out", "enc.self.merged", "enc.self.out"]),
    "stage-enc-sub1": stage(["enc.sub1.res", "enc.sub1.norm"]),
    "stage-enc-ffn": stage(["enc.ffn.hidden_pre", "enc.ffn.hidden", "enc.ffn.out",
                            "enc.sub2.res", "enc.sub2.norm"]),
    "stage-tgt-input": stage(["tgt.emb_rows", "tgt.emb_scaled", "tgt.pe", "tgt.x0"]),
    "stage-dec-self": stage(["dec.self.scores", "dec.self.scores_masked", "dec.self.attn",
                             "dec.self.out", "dec.sub1.res", "dec.sub1.norm"]),
    "stage-dec-cross": stage(["dec.cross.q", "dec.cross.k", "dec.cross.scores", "dec.cross.scores_masked",
                              "dec.cross.attn", "dec.cross.heads_out", "dec.cross.merged",
                              "dec.cross.out", "dec.sub2.res", "dec.sub2.norm"]),
    "stage-dec-ffn": stage(["dec.ffn.hidden", "dec.ffn.out", "dec.sub3.res", "dec.sub3.norm"]),
    "stage-logits": stage(["logits"]),
    "stage-loss": stage(["loss.logp", "loss.true_dist", "loss.per_position", "loss"]),
    "worked-embedding": worked_embedding, "worked-position": worked_position,
    "worked-projection": worked_projection, "worked-scores": worked_scores,
    "worked-softmax": worked_softmax, "worked-weighted-sum": worked_weighted_sum,
    "worked-output-projection": worked_output_projection,
    "worked-residual-norm": worked_residual_norm, "worked-ffn": worked_ffn,
    "worked-dec-self-scores": lambda: worked_scores(tag="dec.self", h=0, i=1),
    "worked-dec-self-softmax": lambda: worked_softmax(tag="dec.self", h=0, i=1),
    "worked-cross-scores": lambda: worked_scores(tag="dec.cross", h=0, i=0),
    "worked-cross-softmax": lambda: worked_softmax(tag="dec.cross", h=0, i=0),
    "worked-cross-weighted-sum": lambda: worked_weighted_sum(tag="dec.cross", h=0, i=0),
    "worked-logit": worked_logit, "worked-loss": worked_loss,
    "nudge": t_nudge, "grad": t_grad, "adam": t_adam, "adam-all": t_adam_all,
    "builtin-smoothing": t_builtin_smoothing, "fd-errors": t_fd_errors, "counts": t_counts,
    "mistake-variance": t_mistake_order, "ablate-scale": t_no_scale, "pad-row": t_pad_row,
    "np-worked": t_np_worked, "np-bugs": t_np_bugs, "np-example": t_np_example,
    "np-train": t_np_train, "np-torch": t_np_torch,
}


# ============================================================================ the reader's own ledger
def parse_ids(text):
    return [int(v) for v in text.split(",")]


def save_ledger(path, seed, src, tgt_in, tgt_out):
    """Write the reader's own ledger as JSON. Refuses to write under runs/."""
    path = Path(path).resolve()
    if ROOT / "runs" in path.parents:
        raise SystemExit("refusing to write under runs/: that is author evidence; use work/")
    model = common.tiny_model(seed)
    src, tgt_in, tgt_out = validate_inputs(model, src, tgt_in, tgt_out)
    led = by_hand_forward(model, src, tgt_in, tgt_out)
    doc = {"seed": seed, "src": src, "tgt_in": tgt_in, "tgt_out": tgt_out,
           "entries": [{**e, "lines": list(e["lines"]), "shape": list(e["shape"])} for e in led.entries]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1))
    return f"wrote {len(led.entries)} entries, loss {led['loss']:.6f}, to {path}"


def matched_float64_real(model, src, tgt_in, tgt_out):
    """Trace a float64 copy with the by-hand position values and mask sentinel.

    The real attention uses its dtype's finite minimum. Map only those masked
    entries back to F32_MIN, the sentinel stored in the pure-Python ledger.
    """
    import torch
    reference = copy.deepcopy(model).double()
    n, D = reference.pos_enc.pe.shape[1:]
    reference.pos_enc.pe.copy_(torch.tensor([positional_encoding(n, D)], dtype=torch.float64))
    real = capture_real(reference, torch.tensor([src]), torch.tensor([tgt_in]), torch.tensor([tgt_out]))
    for name, value in real.items():
        if name.endswith(".scores_masked"):
            real[name] = value.masked_fill(value == torch.finfo(torch.float64).min, F32_MIN)
    return real


def check_ledger(path):
    """Check completeness, metadata and numbers against a matched float64 model.

    Numeric tolerance: abs(error) <= 1e-9 + 1e-9 * abs(reference).
    Boolean masks and masked-score sentinels must match exactly.
    """
    import torch
    try:
        doc = json.loads(Path(path).read_text())
        if not isinstance(doc, dict) or type(doc.get("seed")) is not int:
            return False, "the ledger needs an integer seed"
        model = common.tiny_model(doc["seed"])
        src, tgt_in, tgt_out = validate_inputs(model, doc["src"], doc["tgt_in"], doc["tgt_out"])
        if tgt_out is None:
            return False, "the ledger needs target ids"
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError) as error:
        return False, f"invalid ledger or inputs: {error}"
    src0, tgt0, out0 = (_ids(t) for t in common.tiny_batch())
    if doc["seed"] == 0 and src == src0 and tgt_in == tgt0 and tgt_out == out0:
        return False, "this is the lesson's own case (seed 0, the shared batch); choose your own seed or tokens"
    expected = by_hand_forward(model, src, tgt_in, tgt_out)
    entries = doc.get("entries")
    if not isinstance(entries, list) or any(not isinstance(e, dict) or not isinstance(e.get("name"), str)
                                            for e in entries):
        return False, "entries must be named records"
    names = [e["name"] for e in entries]
    if len(names) != len(set(names)) or set(names) != set(expected.names()):
        return False, "the ledger must contain every expected name exactly once"

    def valid_values(values, shape, boolean=False):
        if shape:
            return (isinstance(values, list) and len(values) == shape[0]
                    and all(valid_values(v, shape[1:], boolean) for v in values))
        if boolean:
            return type(values) is bool
        return type(values) in (int, float) and math.isfinite(values)

    real = matched_float64_real(model, src, tgt_in, tgt_out)
    worst = 0.0
    ok = True
    for e in entries:
        name = e["name"]
        wanted = expected.index[name]
        if e.get("shape") != list(wanted["shape"]) or e.get("lines") != list(wanted["lines"]):
            return False, f"{name}: shape or source-line metadata is wrong"
        try:
            valid = valid_values(e.get("values"), wanted["shape"], name in ("src_mask", "tgt_mask"))
        except OverflowError:
            valid = False
        if not valid:
            return False, f"{name}: values must have the exact shape and finite numeric entries (Boolean masks)"
        r = real[name].to(torch.float64)
        mine = torch.tensor(e["values"], dtype=torch.float64)
        worst = max(worst, float((mine - r).abs().max()))
        exact = (r == F32_MIN) if name.endswith(".scores_masked") else torch.zeros_like(r, dtype=torch.bool)
        if name in ("src_mask", "tgt_mask"):
            exact = torch.ones_like(r, dtype=torch.bool)
        close = torch.where(exact, mine == r, torch.isclose(mine, r, atol=1e-9, rtol=1e-9))
        ok = ok and bool(close.all())
    return ok, (f"{len(entries)} distinct entries; worst difference from the matched float64 model {worst:.1e}; "
                "atol=1e-9, rtol=1e-9; " + ("PASS" if ok else "FAIL"))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("list", "-h", "--help"):
        print(__doc__)
        print("items:", " ".join(ITEMS))
        print("also:  all | save-ledger SEED SRC TGT_IN TGT_OUT PATH | check-ledger PATH | verify")
        return 0
    cmd = argv[0]
    if cmd == "save-ledger":
        seed, src, tgt_in, tgt_out, path = argv[1:6]
        print(save_ledger(path, int(seed), parse_ids(src), parse_ids(tgt_in), parse_ids(tgt_out)))
        return 0
    if cmd == "check-ledger":
        ok, msg = check_ledger(argv[1])
        print(msg)
        return 0 if ok else 1
    if cmd == "verify":
        problems = common.verify_listings(LESSON)
        print("\n".join(problems) if problems else "all listings match their files")
        return 1 if problems else 0
    if cmd == "all":
        for name, fn in ITEMS.items():
            print(f"===== {name}")
            print(fn())
        return 0
    if cmd not in ITEMS:
        print(f"unknown item {cmd!r}; run `part10.py list`")
        return 2
    print(ITEMS[cmd]())
    return 0


if __name__ == "__main__":
    sys.exit(main())
