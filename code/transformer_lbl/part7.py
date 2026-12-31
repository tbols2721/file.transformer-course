#!/usr/bin/env python3
"""part7.py -- the runnable half of "The Transformer, line by line", part 7:
greedy decoding and beam search (code/transformer.py lines 352-411).

Every transcript the lesson quotes is printed by one named item of this file:

    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py list
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py greedy_trace
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py all
    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part7.py experiment --out work/day0/transformer_lbl/part7/mine

Nothing is copied from code/transformer.py. `greedy_decode` and `beam_search` are imported
and run unchanged; to show what happens inside them, `record()` watches the function while
it runs (Python's `sys.settrace`) and takes a snapshot of its local variables at every line.

Two models are used:
  * `common.tiny_model()`  -- the section's shared untrained model (V = 8, D = 4), small
    enough to print every number;
  * `toy()`                -- a small model trained here, in a few seconds on the CPU, on the
    digit-reversal task, by calling the pieces of code/02_train_reverse_task.py.

Importing this module writes nothing to disk. Only `experiment --out DIR` writes, and only
into DIR (never under runs/).
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import importlib.util
import inspect
import io
import itertools
import json
import math
import sys
from decimal import Decimal
from pathlib import Path

import torch

try:
    from . import common
except ImportError:  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common

import transformer as T
from transformer import beam_search, greedy_decode

ROOT = common.ROOT
PAD, BOS, EOS = 0, 1, 2
TOY_STEPS = 600
SOURCE = (T.__file__ and Path(T.__file__).read_text(encoding="utf-8").split("\n"))


# --------------------------------------------------------------------------- helpers
def line_of(fragment: str, first: int = 352, last: int = 411) -> int:
    """Line number (1-based) of the only owned source line that contains `fragment`."""
    hits = [n for n in range(first, last + 1) if fragment in SOURCE[n - 1]]
    assert len(hits) == 1, (fragment, hits)
    return hits[0]


def _snap(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, list):
        return list(value)
    return value


def record(func, *args, **kw):
    """Run `func(*args, **kw)` unchanged and watch it.

    Returns (result, events). `events` is a list of (line number, locals) pairs, one for
    every time Python was ABOUT to run a line of the function, plus one final pair with a
    negative line number taken when the function returned."""
    code = inspect.unwrap(func).__code__
    events = []

    def local(frame, event, arg):
        if event == "line":
            events.append((frame.f_lineno, {k: _snap(v) for k, v in frame.f_locals.items()}))
        elif event == "return":
            events.append((-frame.f_lineno, {k: _snap(v) for k, v in frame.f_locals.items()}))
        return local

    def watcher(frame, event, arg):
        return local if frame.f_code is code else None

    old = sys.gettrace()
    sys.settrace(watcher)
    try:
        result = func(*args, **kw)
    finally:
        sys.settrace(old)
    return result, events


def after(events, lineno, same_statement=()):
    """Snapshots of the locals taken just AFTER each execution of line `lineno`."""
    skip = {lineno, *same_statement}
    out = []
    for i, (ln, _) in enumerate(events):
        if ln == lineno and (i == 0 or events[i - 1][0] not in skip):
            j = i + 1
            while j < len(events) and events[j][0] in skip:
                j += 1
            if j < len(events):
                out.append(events[j][1])
    return out


def at(events, lineno):
    """Snapshots of the locals taken just BEFORE each execution of line `lineno`. (A line
    that holds a list comprehension reports itself once per element; only the first counts.)"""
    return [loc for i, (ln, loc) in enumerate(events) if ln == lineno and (i == 0 or events[i - 1][0] != lineno)]


def r4(x):
    """A tensor or list as nested lists of numbers rounded to 4 decimals (-0.0 shown as 0.0)."""
    if isinstance(x, torch.Tensor):
        x = x.tolist()
    if isinstance(x, list):
        return [r4(v) for v in x]
    if isinstance(x, bool) or isinstance(x, int):
        return x
    return round(x, 4) + 0.0


def name(tok: int) -> str:
    """Reverse-task token id -> readable name: ids 3..12 are the digits 0..9."""
    return {PAD: "<pad>", BOS: "<bos>", EOS: "<eos>"}.get(tok, str(tok - 3))


def names(toks) -> str:
    return " ".join(name(int(t)) for t in toks)


def capture(fn) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn()
    return buf.getvalue().rstrip("\n")


class Counter:
    """Forward hooks that count calls and the tensors' sizes, without changing anything."""

    def __init__(self, model):
        self.enc_calls = 0
        self.dec_shapes = []          # (rows, positions) of every decoder call
        self.gen_out = []             # generator output of every call
        self.dec_out = []
        self.handles = [
            model.encoder.register_forward_hook(self._enc),
            model.decoder.register_forward_hook(self._dec),
            model.generator.register_forward_hook(self._gen),
        ]

    def _enc(self, module, inputs, output):
        self.enc_calls += 1

    def _dec(self, module, inputs, output):
        self.dec_shapes.append((output.size(0), output.size(1)))
        self.dec_out.append(output.detach().clone())

    def _gen(self, module, inputs, output):
        self.gen_out.append(output.detach().clone())

    @property
    def dec_calls(self):
        return len(self.dec_shapes)

    @property
    def positions(self):
        return sum(r * t for r, t in self.dec_shapes)

    def close(self):
        for h in self.handles:
            h.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# --------------------------------------------------------------------------- the two models
@functools.lru_cache(maxsize=1)
def reverse_task():
    """code/02_train_reverse_task.py imported as a module (its file name starts with a digit,
    so `import` cannot name it; importlib loads it by path). Importing it trains nothing."""
    spec = importlib.util.spec_from_file_location("train_reverse_task", common.CODE / "02_train_reverse_task.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def toy_config():
    rev = reverse_task()
    return T.TransformerConfig(src_vocab=rev.VOCAB, tgt_vocab=rev.VOCAB, d_model=32, n_layers=2,
                               n_heads=2, d_ff=64, dropout=0.1, max_len=32)


@functools.lru_cache(maxsize=4)
def toy(seed: int = 0, steps: int = TOY_STEPS):
    """A small Transformer trained for `steps` updates on digit reversal. Returns
    (model in eval mode, final training loss). Deliberately under-trained: it gets most
    inputs right and some wrong, which is what makes decoding choices visible."""
    rev = reverse_task()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)          # tiny matrices: one thread is fastest and repeatable
    try:
        torch.manual_seed(seed)
        cfg = toy_config()
        model = T.Transformer(cfg)
        opt, sched = T.make_optimizer_and_scheduler(model, cfg.d_model, warmup=200, factor=1.0)
        loss = None
        for _ in range(steps):
            model.train()
            src, tgt_in, tgt_out = rev.make_batch(64)
            loss = T.label_smoothed_loss(model(src, tgt_in), tgt_out, eps=0.1, pad_idx=PAD)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    finally:
        torch.set_num_threads(threads)
    model.eval()
    return model, loss.item()


def digits_to_src(digits, width=None):
    """[3, 1, 4] -> tensor [[6, 4, 7]] (id = digit + 3), right-padded with 0 to `width`."""
    ids = [d + 3 for d in digits]
    if width:
        ids = ids + [PAD] * (width - len(ids))
    return torch.tensor([ids])


def eval_batch(n: int, seed: int):
    rev = reverse_task()
    torch.manual_seed(seed)
    src, _, tgt_out = rev.make_batch(n)
    return src, tgt_out


def strip(seq):
    """Token list after <bos>, cut after the first <eos> (kept) -- one decoded hypothesis."""
    seq = [int(t) for t in seq]
    if seq and seq[0] == BOS:
        seq = seq[1:]
    out = []
    for t in seq:
        if t == PAD:
            break
        out.append(t)
        if t == EOS:
            break
    return out


@torch.no_grad()
def step_logps(model, src, seq):
    """log P(token | earlier tokens, src) for every token of `seq` after its <bos>, from ONE
    teacher-forced call. `seq` is a list of ids starting with <bos>."""
    model.eval()
    seq = torch.tensor([list(seq)])
    logp = model(src, seq[:, :-1]).log_softmax(-1)[0]            # (T, V)
    return logp.gather(1, seq[0, 1:, None])[:, 0].tolist()


def seq_logp(model, src, seq) -> float:
    return sum(step_logps(model, src, seq))


def lp(n, alpha):
    """The length penalty exactly as line 388 of transformer.py writes it."""
    return ((5 + n) / 6) ** alpha


# --------------------------------------------------------------------------- items
def item_setup():
    rev = reverse_task()
    model, loss = toy()
    cfg = model.cfg
    print(f"task: reverse a string of {rev.MIN_LEN} to {rev.MAX_LEN} digits; "
          f"vocabulary V = {rev.VOCAB} (0 <pad>, 1 <bos>, 2 <eos>, id = digit + 3)")
    print(f"model: d_model={cfg.d_model} n_layers={cfg.n_layers} n_heads={cfg.n_heads} d_ff={cfg.d_ff} "
          f"dropout={cfg.dropout}; {T.count_parameters(model):,} parameters")
    print(f"training: seed 0, {TOY_STEPS} updates of batch 64, label smoothing 0.1; last training loss {loss:.3f}")
    src, tgt_out = eval_batch(256, 123)
    pred = greedy_decode(model, src, rev.MAX_LEN + 2, BOS, EOS)
    exact = sum(strip(p.tolist()) == strip(t.tolist()) for p, t in zip(pred, tgt_out))
    print(f"greedy exact match on 256 fresh inputs (seed 123): {exact}/256 = {exact / 256:.1%}")
    print("model.training after greedy_decode:", model.training)


def item_calls():
    model, _ = toy()
    src = digits_to_src([3, 1, 4])
    tgt_in = torch.tensor([[BOS, 7, 4, 6]])
    with Counter(model) as c, torch.no_grad():
        logits = model(src, tgt_in)
        print("TRAINING-STYLE CALL (teacher forcing): the whole target is given")
        print(f"  encoder calls {c.enc_calls}, decoder calls {c.dec_calls}, decoder input shapes {c.dec_shapes}")
        print(f"  logits shape {tuple(logits.shape)}: one row of {logits.size(-1)} scores for each of the {logits.size(1)} positions")
    with Counter(model) as c:
        ys = greedy_decode(model, src, 12, BOS, EOS)
        print("GREEDY DECODING: no target exists; the model writes it one token per call")
        print(f"  encoder calls {c.enc_calls}, decoder calls {c.dec_calls}, decoder input shapes {c.dec_shapes}")
        print(f"  output ids {ys[0].tolist()} = {names(ys[0])}")
        print(f"  tokens produced after <bos>: {ys.size(1) - 1}; decoder calls: {c.dec_calls}")


def item_nograd():
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = (x * 2).sum()
    print("outside no_grad:  y =", y.item(), " y.requires_grad =", y.requires_grad, " y.grad_fn is None:", y.grad_fn is None)
    with torch.no_grad():
        z = (x * 2).sum()
    print("inside no_grad:   z =", z.item(), " z.requires_grad =", z.requires_grad, " z.grad_fn is None:", z.grad_fn is None)

    @torch.no_grad()
    def doubled_sum(v):
        return (v * 2).sum()

    w = doubled_sum(x)
    print("decorated function: w =", w.item(), " w.requires_grad =", w.requires_grad)
    print("torch.is_grad_enabled() after the call:", torch.is_grad_enabled())
    model, src = _tiny_setup()
    for label, decode in (("decorated", greedy_decode), ("unwrapped", inspect.unwrap(greedy_decode))):
        flags = []
        hook = model.generator.register_forward_hook(
            lambda module, inputs, output: flags.append(output.requires_grad))
        try:
            with torch.enable_grad():
                ys = decode(model, src, 5, BOS, EOS)  # (B, T), integer ids
        finally:
            hook.remove()
        print(f"tiny greedy {label}: logits.requires_grad per call = {flags}")
        print(f"   ids.requires_grad = {ys.requires_grad}; ids.grad_fn = {ys.grad_fn}")
    try:
        z.backward()
    except RuntimeError as e:
        print("z.backward() ->", type(e).__name__ + ":", e)


def item_evalmode():
    torch.manual_seed(0)
    drop = torch.nn.Dropout(p=0.5)
    ones = torch.ones(6)
    drop.train()
    print("Dropout(p=0.5), train mode, call 1:", drop(ones).tolist())
    print("Dropout(p=0.5), train mode, call 2:", drop(ones).tolist())
    drop.eval()
    print("Dropout(p=0.5), eval mode,  call 1:", drop(ones).tolist())
    print("Dropout(p=0.5), eval mode,  call 2:", drop(ones).tolist())
    model, _ = toy()
    src = digits_to_src([3, 1, 4])
    tgt = torch.tensor([[BOS]])
    with torch.no_grad():
        model.train()
        torch.manual_seed(0)
        a, b = model(src, tgt)[0, 0], model(src, tgt)[0, 0]
        print(f"toy model, train mode + no_grad: model.training = {model.training}; two calls differ by at most "
              f"{(a - b).abs().max().item():.4f}")
        print(f"   argmax of call 1 = {name(int(a.argmax()))}, argmax of call 2 = {name(int(b.argmax()))}")
        model.eval()
        a, b = model(src, tgt)[0, 0], model(src, tgt)[0, 0]
        print(f"toy model, eval mode + no_grad:  model.training = {model.training}; two calls differ by at most "
              f"{(a - b).abs().max().item():.4f}")
    a = model(src, tgt)
    print("eval mode WITHOUT no_grad: logits.requires_grad =", a.requires_grad, "(eval() does not switch gradients off)")
    n_drop = sum(isinstance(m, torch.nn.Dropout) for m in model.modules())
    print(f"Dropout modules in the toy model: {n_drop}; all in eval mode: "
          f"{all(not m.training for m in model.modules())}")


def item_no_eval():
    """Ablation: what greedy_decode would return if line 359 (model.eval()) were missing."""
    rev = reverse_task()
    model, _ = toy()
    src, tgt_out = eval_batch(256, 123)
    good = greedy_decode(model, src, rev.MAX_LEN + 2, BOS, EOS)
    exact = sum(strip(p.tolist()) == strip(t.tolist()) for p, t in zip(good, tgt_out))
    original = model.eval
    model.eval = lambda: model            # make line 359 do nothing
    try:
        runs = []
        for seed in (0, 1, 2):
            model.train()
            torch.manual_seed(seed)
            bad = greedy_decode(model, src, rev.MAX_LEN + 2, BOS, EOS)
            runs.append(sum(strip(p.tolist()) == strip(t.tolist()) for p, t in zip(bad, tgt_out)))
    finally:
        model.eval = original
        model.eval()
    print(f"with model.eval()   : {exact}/256 exact, the same on every run")
    print(f"without model.eval(): {runs[0]}/256, {runs[1]}/256, {runs[2]}/256 exact on three runs (dropout seeds 0, 1, 2)")


def item_mechanics_greedy():
    print("torch.full((2, 1), 1, dtype=torch.long)      ->", torch.full((2, 1), 1, dtype=torch.long).tolist())
    print("torch.zeros(3, dtype=torch.bool)             ->", torch.zeros(3, dtype=torch.bool).tolist())
    scores = torch.tensor([[0.1, 2.0, -1.0], [3.0, 0.5, 0.2]])
    print("scores                                       ->", r4(scores), " shape", tuple(scores.shape))
    print("scores.argmax(-1)                            ->", scores.argmax(-1).tolist(), " (one column number per row)")
    print("scores.argmax()                              ->", scores.argmax().item(), " (no dim: position in the flattened tensor)")
    x = torch.arange(24).view(2, 3, 4)
    print("x = torch.arange(24).view(2, 3, 4); x[:, -1] ->", x[:, -1].tolist(), " shape", tuple(x[:, -1].shape))
    print("x[-1] (a different thing)                    -> shape", tuple(x[-1].shape))
    tok = torch.tensor([7, 2, 9])
    done = torch.tensor([False, True, False])
    print("tok.masked_fill(done, 0)                     ->", tok.masked_fill(done, 0).tolist(), " (tok itself is still", tok.tolist(), ")")
    print("tok.unsqueeze(1)                             ->", tok.unsqueeze(1).tolist(), " shape", tuple(tok.unsqueeze(1).shape))
    ys = torch.tensor([[1], [1], [1]])
    print("torch.cat([ys, tok.unsqueeze(1)], dim=1)     ->", torch.cat([ys, tok.unsqueeze(1)], dim=1).tolist())
    print("tok == 2                                     ->", (tok == 2).tolist())
    before = id(done)
    done |= tok == 9
    print("done |= tok == 9                             ->", done.tolist(), " same object as before:", id(done) == before)
    print("done.all()                                   ->", done.all().item(), "  bool(done.all()) ->", bool(done.all()))
    print("list(range(5 - 1))                           ->", list(range(5 - 1)))


def _tiny_setup():
    model = common.tiny_model()
    src, _, _ = common.tiny_batch()
    return model, src


@functools.lru_cache(maxsize=1)
def _tiny_greedy():
    model, src = _tiny_setup()
    with Counter(model) as c:
        ys, events = record(greedy_decode, model, src, 5, BOS, EOS)
    return model, src, ys, events, c


def item_g_setup():
    model, src, ys, events, _ = _tiny_greedy()
    print("call: greedy_decode(model, src, max_len=5, bos_idx=1, eos_idx=2)   on the shared tiny model")
    print("src =", src.tolist(), " shape", tuple(src.shape), " (B = 1 sentence, S = 4 source positions, id 0 is <pad>)")
    s = after(events, line_of("model.eval()", 356, 372))[0]
    print("after line 359: model.training =", model.training)
    s = after(events, line_of("pad = model.cfg.pad_idx", 356, 372))[0]
    print("after line 360: pad =", s["pad"])
    s = after(events, line_of("src_mask = make_pad_mask", 356, 372))[0]
    print("after line 361: src_mask =", s["src_mask"].tolist(), " shape", tuple(s["src_mask"].shape), " dtype", s["src_mask"].dtype)
    s = after(events, line_of("memory = model.encode", 356, 372))[0]
    print("after line 362: memory shape", tuple(s["memory"].shape), "= (B, S, D)")
    for row in r4(s["memory"][0]):
        print("    ", row)
    s = after(events, line_of("ys = torch.full", 356, 372))[0]
    print("after line 363: ys =", s["ys"].tolist(), " shape", tuple(s["ys"].shape), " dtype", s["ys"].dtype)
    s = after(events, line_of("done = torch.zeros", 356, 372))[0]
    print("after line 364: done =", s["done"].tolist(), " shape", tuple(s["done"].shape), " dtype", s["done"].dtype)


def item_g_step1():
    model, src, ys, events, c = _tiny_greedy()
    L = lambda frag: line_of(frag, 356, 372)
    s = after(events, L("out = model.decode"))[0]
    print("iteration 1 of the loop (the variable _ is 0)")
    print("line 366 inputs: ys =", s["ys"].tolist(), "-> make_tgt_mask(ys, pad) =", T.make_tgt_mask(s["ys"], 0).tolist())
    print("after line 366: out shape", tuple(s["out"].shape), "= (B, T, D);  out =", r4(s["out"]))
    last = s["out"][:, -1]
    print("line 367, piece by piece:")
    print("   out[:, -1]                  shape", tuple(last.shape), "= (B, D):", r4(last))
    logits = model.generator(last)
    print("   model.generator(out[:, -1]) shape", tuple(logits.shape), "= (B, V):", r4(logits))
    s = after(events, L("next_tok = model.generator"))[0]
    print("   .argmax(-1)                 shape", tuple(s["next_tok"].shape), "= (B,):", s["next_tok"].tolist())
    s = after(events, L("next_tok = next_tok.masked_fill"))[0]
    print("after line 368: next_tok =", s["next_tok"].tolist(), " (done was [False], so nothing was replaced)")
    s = after(events, L("ys = torch.cat"))[0]
    print("after line 369: ys =", s["ys"].tolist(), " shape", tuple(s["ys"].shape))
    s = after(events, L("done |= next_tok"))[0]
    print("after line 370: done =", s["done"].tolist())
    print("line 371: done.all() =", bool(s["done"].all()), "-> the loop", "stops" if bool(s["done"].all()) else "continues")


def item_g_hand():
    model, src, ys, events, c = _tiny_greedy()
    s = after(events, line_of("out = model.decode", 356, 372))[0]
    h = s["out"][0, -1]
    W = model.generator.weight
    logits = model.generator(s["out"][:, -1])[0]
    v = int(logits.argmax())
    print("h = out[0, -1] =", r4(h))
    print(f"row {v} of the generator weight W (shape {tuple(W.shape)} = (V, D)) =", r4(W[v]))
    terms = [f"({h[d].item():.4f})({W[v, d].item():.4f})" for d in range(4)]
    prods = [Decimal(f"{h[d].item():.4f}") * Decimal(f"{W[v, d].item():.4f}") for d in range(4)]
    print("using the displayed four-decimal operands:")
    print("   " + " + ".join(terms))
    print(" = " + " + ".join(f"({p})" for p in prods))
    print(f" = {sum(prods)}; rounded once to four decimals: {sum(prods):.4f}")
    print("rounding each product first:", " + ".join(f"{p:.4f}" for p in prods),
          "=", sum(p.quantize(Decimal("0.0001")) for p in prods))
    print(f"tensor entry model.generator(out[:, -1])[0, {v}] = {logits[v].item():.4f}")
    print("all 8 logits:", r4(logits))
    print(f"largest logit: {logits.max().item():.4f} at index {v} -> next_tok = [{v}]")
    p = logits.softmax(-1)
    print("softmax of the logits (not computed by greedy_decode; shown to prove the order is the same):")
    print("  ", r4(p), "-> argmax", int(p.argmax()))


def item_g_rest():
    model, src, ys, events, c = _tiny_greedy()
    L = lambda frag: line_of(frag, 356, 372)
    outs = after(events, L("out = model.decode"))
    raw = after(events, L("next_tok = model.generator"))
    cat = after(events, L("ys = torch.cat"))
    dn = after(events, L("done |= next_tok"))
    print("it  ys going in        tgt mask shape  out shape   logits of the last position                                        next_tok  ys coming out       done")
    for i in range(len(outs)):
        logits = c.gen_out[i][0]
        print(f"{i + 1:<3} {str(outs[i]['ys'].tolist()):<18} {str(tuple(T.make_tgt_mask(outs[i]['ys'], 0).shape)):<15} "
              f"{str(tuple(outs[i]['out'].shape)):<11} {str(r4(logits)):<66} {str(raw[i]['next_tok'].tolist()):<9} "
              f"{str(cat[i]['ys'].tolist()):<19} {dn[i]['done'].tolist()}")
    print("returned:", ys.tolist(), " shape", tuple(ys.shape))
    print(f"loop iterations: {len(outs)} = max_len - 1 = 5 - 1; encoder calls: {c.enc_calls}; decoder calls: {c.dec_calls}")
    print("the last causal mask, make_tgt_mask(ys going into iteration 4)[0, 0], as 0/1:")
    for row in T.make_tgt_mask(outs[-1]["ys"], 0)[0, 0].int().tolist():
        print("   ", row)


def item_greedy_trace():
    model, _ = toy()
    digits = [3, 1, 4, 1, 5]
    src = digits_to_src(digits, 10)
    with Counter(model) as c:
        ys = greedy_decode(model, src, 12, BOS, EOS)
    print("source digits:", " ".join(map(str, digits)), "  -> src ids", src[0].tolist())
    print("target (the reversal):", " ".join(map(str, digits[::-1])), "<eos>")
    print()
    print("step  decoder input (ys)        top-3 next tokens: token (probability)          chosen  log p     running sum")
    total = 0.0
    for i, logits in enumerate(c.gen_out):
        p = logits[0].softmax(-1)
        top_p, top_i = p.topk(3)
        chosen = int(ys[0, i + 1])
        total += math.log(p[chosen].item())
        tops = "  ".join(f"{name(int(t)):>5} ({q:.4f})" for q, t in zip(top_p.tolist(), top_i.tolist()))
        print(f"{i + 1:<5} {names(ys[0, :i + 1]):<25} {tops:<46}  {name(chosen):<6}  {math.log(p[chosen].item()):8.4f}  {total:8.4f}")
    print()
    print("returned ys:", ys[0].tolist(), "=", names(ys[0]))
    print(f"decoder calls: {c.dec_calls}; encoder calls: {c.enc_calls}")
    print(f"log P(sequence | source) ≈ {total:.4f};  P = exp(unrounded log P) ≈ {math.exp(total):.4f}")
    check = seq_logp(model, src, ys[0].tolist())
    print(f"the same number from ONE teacher-forced call on the finished sequence: {check:.4f}")


def item_batch():
    model, _ = toy()
    src = torch.cat([digits_to_src([7, 2], 5), digits_to_src([1, 2, 3, 4, 5], 5)])
    with Counter(model) as c:
        ys, events = record(greedy_decode, model, src, 12, BOS, EOS)
    L = lambda frag: line_of(frag, 356, 372)
    raw = after(events, L("next_tok = model.generator"))
    filled = after(events, L("next_tok = next_tok.masked_fill"))
    dn = after(events, L("done |= next_tok"))
    print("src =", src.tolist(), " (row 0: digits 7 2 then 3 pads; row 1: digits 1 2 3 4 5)")
    print("it  raw argmax (line 367)   after masked_fill (line 368)   done after line 370   done.all()")
    for i in range(len(raw)):
        a = [name(t) for t in raw[i]["next_tok"].tolist()]
        b = [name(t) for t in filled[i]["next_tok"].tolist()]
        print(f"{i + 1:<3} {str(a):<23} {str(b):<30} {str(dn[i]['done'].tolist()):<21} {bool(dn[i]['done'].all())}")
    print("returned ys (shape %s):" % (tuple(ys.shape),))
    for row in ys.tolist():
        print("   ", row, "=", names(row))
    print(f"decoder calls: {c.dec_calls} (both rows are decoded in every call until BOTH are done)")


def item_logsum():
    model, _ = toy()
    src = digits_to_src([3, 1, 4, 1, 5], 10)
    ys = greedy_decode(model, src, 12, BOS, EOS)[0].tolist()
    logps = step_logps(model, src, ys)
    probs = [math.exp(v) for v in logps]
    print("per-step probabilities:", [round(p, 4) for p in probs])
    prod = 1.0
    for p in probs:
        prod *= p
    print(f"product of the probabilities        = {prod:.6f}")
    print("per-step log-probabilities:", [round(v, 4) for v in logps])
    print(f"sum of the log-probabilities        = {sum(logps):.6f}")
    print(f"exp(sum)                            = {math.exp(sum(logps)):.6f}   (the product again)")
    print("why sums: multiply 400 probabilities of 0.1")
    prod = 1.0
    for _ in range(400):
        prod *= 0.1
    print("   product as a Python float          =", prod)
    print(f"   sum of 400 copies of log(0.1)      = {400 * math.log(0.1):.4f}")
    print("   0.9 ** 400 (the same length)        =", 0.9 ** 400)
    print("   smallest positive normal float     =", sys.float_info.min)
    print("   smallest positive subnormal float  =", math.ulp(0.0))


@functools.lru_cache(maxsize=1)
def _wrong_search(n=300, seed=7):
    """Search fresh inputs for one where greedy's sequence has LOWER total log-probability
    than another sequence of the same length that also ends in <eos>."""
    rev = reverse_task()
    model, _ = toy()
    src_all, tgt_all = eval_batch(n, seed)
    found, better = [], 0
    for i in range(n):
        src = src_all[i:i + 1]
        g = greedy_decode(model, src, rev.MAX_LEN + 2, BOS, EOS)[0].tolist()
        b = beam_search(model, src, rev.MAX_LEN + 2, BOS, EOS, beam_size=4, alpha=0.0).tolist()
        if b == g or g[-1] != EOS or b[-1] != EOS:
            continue
        lg, lb = seq_logp(model, src, g), seq_logp(model, src, b)
        if lb > lg + 1e-6:
            better += 1
            if len(b) == len(g):
                found.append((i, g, b, lg, lb))
    return n, better, found, src_all, tgt_all


def item_greedy_wrong():
    model, _ = toy()
    n, better, found, src_all, tgt_all = _wrong_search()
    print(f"searched {n} fresh inputs (seed 7) with beam_search(beam_size=4, alpha=0.0) as the challenger")
    print(f"inputs where the challenger's finished sequence has a HIGHER total log-probability than greedy's: {better}")
    print(f"of those, challenger and greedy have the same length: {len(found)}")
    i, g, b, lg, lb = found[0]
    src = src_all[i:i + 1]
    print()
    print("first such input: source digits", names(strip(src[0].tolist())), "  target", names(strip(tgt_all[i].tolist())))
    for label, seq in (("greedy", g), ("other ", b)):
        lps = step_logps(model, src, seq)
        print(f"{label}: {names(seq[1:])}")
        print("        per-step probability:", "  ".join(f"{math.exp(v):.4f}" for v in lps))
        print("        per-step log-prob   :", " ".join(f"{v:.4f}" for v in lps), f"  sum = {sum(lps):.4f}   P = {math.exp(sum(lps)):.4f}")
    k = next(j for j in range(1, len(g)) if g[j] != b[j])
    pg = math.exp(step_logps(model, src, g)[k - 1])
    pb = math.exp(step_logps(model, src, b)[k - 1])
    print(f"they first differ at step {k}: greedy took {name(g[k])} (p = {pg:.4f}) over {name(b[k])} (p = {pb:.4f}),")
    print(f"but the whole sequence that starts with the smaller step wins: {lb:.4f} > {lg:.4f}")
    target = [BOS] + strip(tgt_all[i].tolist())
    print("greedy is the correct reversal:", g == target, "; the other sequence is the correct reversal:", b == target)


@functools.lru_cache(maxsize=1)
def _exhaustive(max_new=4):
    """Every sequence the tiny model could emit with at most `max_new` tokens after <bos>,
    with its exact log-probability. Complete = ends in <eos>, or has max_new tokens."""
    model, src = _tiny_setup()
    V = model.cfg.tgt_vocab
    complete = []                                   # (tokens after bos, logp)
    frontier = [((), 0.0)]
    with torch.no_grad():
        mask = T.make_pad_mask(src, 0)
        memory = model.encode(src, mask)
        for t in range(max_new):
            seqs = torch.tensor([[BOS, *s] for s, _ in frontier])
            k = seqs.size(0)
            out = model.decode(seqs, memory.expand(k, -1, -1), mask.expand(k, -1, -1, -1), T.make_tgt_mask(seqs, 0))
            logp = model.generator(out[:, -1]).log_softmax(-1)
            nxt = []
            for (s, sc), row in zip(frontier, logp.tolist()):
                for v in range(V):
                    item = (s + (v,), sc + row[v])
                    if v == EOS or t == max_new - 1:
                        complete.append(item)
                    else:
                        nxt.append(item)
            frontier = nxt
    return model, src, complete


def item_exhaustive():
    model, src, complete = _exhaustive()
    print(f"tiny model, src = {src.tolist()}, max_len = 5: at most 4 tokens after <bos>")
    print(f"complete sequences (end in <eos>, or are 4 tokens long): {len(complete)}")
    print(f"their probabilities sum to {sum(math.exp(s) for _, s in complete):.6f}")
    g = greedy_decode(model, src, 5, BOS, EOS)[0].tolist()
    lg = seq_logp(model, src, g)
    best = max(complete, key=lambda x: x[1])
    print(f"greedy returns          {g[1:]}  log P = {lg:.4f}  P = {math.exp(lg):.4f}")
    print(f"most probable sequence  {list(best[0])}  log P = {best[1]:.4f}  P = {math.exp(best[1]):.4f}")
    best_same = max((c for c in complete if len(c[0]) == len(g) - 1), key=lambda x: x[1])
    print(f"most probable sequence of greedy's own length ({len(g) - 1} tokens): {list(best_same[0])}  log P = {best_same[1]:.4f}")
    rank = 1 + sum(1 for _, s in complete if s > lg + 1e-9)
    print(f"greedy's sequence ranks {rank} of {len(complete)} by probability")
    print()
    print("best complete sequence of each length (n = tokens after <bos>, <eos> counted):")
    print("n   best sequence      log P     lp(n) a=0.6  log P / lp   lp(n) a=1.0  log P / lp")
    for n in range(1, 5):
        cands = [c for c in complete if len(c[0]) == n]
        s, sc = max(cands, key=lambda x: x[1])
        print(f"{n:<3} {str(list(s)):<18} {sc:8.4f}  {lp(n, 0.6):<11.4f}  {sc / lp(n, 0.6):9.4f}    {lp(n, 1.0):<11.4f}  {sc / lp(n, 1.0):9.4f}")


def item_mechanics_beam():
    a, b = torch.tensor([1, 5]), torch.tensor([1, 7])
    seqs = torch.stack([a, b])
    print("torch.stack([tensor([1, 5]), tensor([1, 7])])   ->", seqs.tolist(), " shape", tuple(seqs.shape))
    m = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])
    e = m.expand(3, -1, -1)
    print("m =", m.tolist(), "; m.expand(3, -1, -1) =", e.tolist())
    print("m shape (1, 2, 2); m.expand(3, -1, -1) shape     ->", tuple(e.shape), "; shares memory with m:", e.data_ptr() == m.data_ptr())
    scores = torch.tensor([-1.0, -3.0])
    logp = torch.tensor([[-0.5, -2.0, -4.0], [-0.1, -3.0, -5.0]])
    print("scores =", r4(scores), "; logp =", r4(logp))
    print("scores[:, None] shape                             ->", tuple(scores[:, None].shape))
    total = scores[:, None] + logp
    print("scores[:, None] + logp  (broadcast (2,1)+(2,3))   ->", r4(total))
    flat = total.view(-1)
    print("total.view(-1)                                    ->", r4(flat))
    top_v, top_i = flat.topk(2)
    print("total.view(-1).topk(2)                            -> values", r4(top_v), " indices", top_i.tolist())
    V = 3
    for idx in top_i.tolist():
        print(f"   flat index {idx}: row = {idx} // {V} = {idx // V},  column = {idx} % {V} = {idx % V}")
    x = torch.tensor([2.0, 1.0, 0.0])
    ls = x.log_softmax(-1)
    print("tensor([2., 1., 0.]).log_softmax(-1)              ->", r4(ls), " exp of it sums to", round(ls.exp().sum().item(), 4))
    f = lambda n: ((5 + n) / 6) ** 0.6
    print("lp = lambda n: ((5 + n) / 6) ** 0.6; lp(1), lp(7)  ->", round(f(1), 4), round(f(7), 4))
    pairs = [("a", -2.0), ("b", -0.5), ("c", -1.0)]
    print("max(pairs, key=lambda x: x[1])[0]                 ->", max(pairs, key=lambda x: x[1])[0])
    print("list(zip([0.5, 0.25], [3, 4]))                    ->", list(zip([0.5, 0.25], [3, 4])))
    print("not [] ->", not [], "   not [1] ->", not [1])


@functools.lru_cache(maxsize=1)
def _tiny_beam():
    model, src = _tiny_setup()
    with Counter(model) as c:
        best, events = record(beam_search, model, src, 5, BOS, EOS, beam_size=2, alpha=0.6)
    return model, src, best, events, c


B_FIRST, B_LAST = 375, 411


def _bl(frag):
    return line_of(frag, B_FIRST, B_LAST)


def item_b_setup():
    model, src, best, events, c = _tiny_beam()
    print("call: beam_search(model, src, max_len=5, bos_idx=1, eos_idx=2, beam_size=2, alpha=0.6)   on the tiny model")
    s = after(events, _bl("beams = [(torch.tensor([bos_idx]"))[0]
    print("after line 386: beams =", [(b[0].tolist(), b[1]) for b in s["beams"]], " (a list holding one (tokens, logp) tuple)")
    s = after(events, _bl("finished = []"))[0]
    print("after line 387: finished =", s["finished"])
    s = after(events, _bl("lp = lambda n"))[0]
    print("after line 388: lp is a function; lp(1) =", round(s["lp"](1), 4), " lp(2) =", round(s["lp"](2), 4),
          " lp(4) =", round(s["lp"](4), 4))
    print("memory shape", tuple(s["memory"].shape), " src_mask shape", tuple(s["src_mask"].shape), " (lines 382-385 are lines 359-362 again)")


def _beam_iter(it):
    model, src, best, events, c = _tiny_beam()
    multi = (_bl("out = model.decode(seqs"), _bl("src_mask.expand(k"))
    snaps = {
        "seqs": after(events, _bl("seqs = torch.stack"))[it],
        "k": after(events, _bl("k = seqs.size(0)"))[it],
        "out": after(events, multi[0], same_statement=multi)[it],
        "logp": after(events, _bl("logp = model.generator"))[it],
        "total": after(events, _bl("total = torch.tensor"))[it],
        "top": after(events, _bl("top_v, top_i = total"))[it],
        "V": after(events, _bl("V = logp.size(-1)"))[it],
    }
    snaps["end"] = at(events, _bl("if not beams or len(finished)"))[it]
    snaps["start"] = at(events, _bl("seqs = torch.stack"))[it]
    return snaps


def _print_beam_iter(it):
    s = _beam_iter(it)
    print(f"iteration {it + 1}")
    print("beams going in:", [(b[0].tolist(), round(b[1], 4)) for b in s["start"]["beams"]])
    print("after line 390: seqs =", s["seqs"]["seqs"].tolist(), " shape", tuple(s["seqs"]["seqs"].shape), "= (k, t)")
    print("after line 391: k =", s["k"]["k"])
    print("after lines 392-393: out shape", tuple(s["out"]["out"].shape), "= (k, t, D)")
    logp = s["logp"]["logp"]
    print("after line 394: logp shape", tuple(logp.shape), "= (k, V)")
    for row in r4(logp):
        print("    ", row)
    total = s["total"]["total"]
    print("after line 395: total shape", tuple(total.shape))
    for row in r4(total):
        print("    ", row)
    print("after line 396: top_v =", r4(s["top"]["top_v"]), " top_i =", s["top"]["top_i"].tolist())
    V = s["V"]["V"]
    print("after line 397: V =", V)
    for score, idx in zip(s["top"]["top_v"].tolist(), s["top"]["top_i"].tolist()):
        row, col = idx // V, idx % V
        kind = "ends in <eos> -> finished" if col == EOS else "open -> beams"
        print(f"   idx {idx}: row {idx} // {V} = {row} (parent {s['seqs']['seqs'][row].tolist()}), token {idx} % {V} = {col}; "
              f"score {score:.4f}; {kind}")
    print("at line 405: beams =", [(b[0].tolist(), round(b[1], 4)) for b in s["end"]["beams"]])
    print("             finished =", [(f[0].tolist(), round(f[1], 4)) for f in s["end"]["finished"]])
    return s


def item_b_step1():
    _print_beam_iter(0)


def item_b_step2():
    _print_beam_iter(1)


def item_b_hand():
    s = _beam_iter(1)
    model, src, best, events, c = _tiny_beam()
    logits = c.gen_out[1]                                   # (k, V) logits of iteration 2
    row = 0
    x = logits[row]
    print("iteration 2, row 0. The 8 logits of the last position:")
    print("  ", r4(x))
    exps = [math.exp(v) for v in x.tolist()]
    print("exp of each logit:")
    print("  ", [round(e, 4) for e in exps])
    shown_exps = [math.exp(float(f"{v:.4f}")) for v in x.tolist()]
    print("exp of the displayed four-decimal logits instead:")
    print("  ", [round(e, 4) for e in shown_exps])
    print(f"sum of the exps = {sum(exps):.4f};  log of the sum = {math.log(sum(exps)):.4f}")
    v = int(s["logp"]["logp"][row].argmax())
    print(f"log_softmax entry [{row}, {v}] = logit - log(sum); using unrounded values ≈ "
          f"{x[v].item() - math.log(sum(exps)):.4f}")
    print(f"using displayed operands: {x[v].item():.4f} - {math.log(sum(exps)):.4f} = "
          f"{Decimal(f'{x[v].item():.4f}') - Decimal(f'{math.log(sum(exps)):.4f}')}")
    print(f"tensor entry logp[{row}, {v}]            = {s['logp']['logp'][row, v].item():.4f}")
    parent = s["start"]["beams"][row][1]
    print(f"total[{row}, {v}] by hand = parent score + logp = {parent:.4f} + ({s['logp']['logp'][row, v].item():.4f}) = "
          f"{parent + s['logp']['logp'][row, v].item():.4f}")
    print(f"tensor entry total[{row}, {v}]           = {s['total']['total'][row, v].item():.4f}")


def item_b_rest():
    model, src, best, events, c = _tiny_beam()
    ends = at(events, _bl("if not beams or len(finished)"))
    for i, e in enumerate(ends):
        stop = (not e["beams"]) or len(e["finished"]) >= 2
        print(f"end of iteration {i + 1}: beams = {[(b[0].tolist(), round(b[1], 4)) for b in e['beams']]}")
        print(f"                    finished = {[(f[0].tolist(), round(f[1], 4)) for f in e['finished']]}")
        print(f"                    not beams = {not e['beams']}, len(finished) >= beam_size = {len(e['finished']) >= 2} -> "
              f"{'break' if stop else 'continue'}")
    final = [loc for ln, loc in events if ln < 0][-1]
    print("at the return: finished =", [(f[0].tolist(), round(f[1], 4)) for f in final["finished"]])
    print("returned:", best.tolist(), " (a 1-D tensor, shape", tuple(best.shape), ")")
    print(f"decoder calls: {c.dec_calls}, with (rows, positions) = {c.dec_shapes}; encoder calls: {c.enc_calls}")
    g = greedy_decode(model, src, 5, BOS, EOS)[0].tolist()
    print(f"greedy on the same input: {g}  log P = {seq_logp(model, src, g):.4f}")
    print(f"beam-2 result:            {best.tolist()}  log P = {seq_logp(model, src, best.tolist()):.4f}")


def item_beam_trace():
    model, _ = toy()
    digits = [9, 0, 4]
    src = digits_to_src(digits, 10)
    with Counter(model) as c:
        best, events = record(beam_search, model, src, 12, BOS, EOS, beam_size=2, alpha=0.6)
    starts = at(events, _bl("seqs = torch.stack"))
    tots = after(events, _bl("total = torch.tensor"))
    ends = at(events, _bl("if not beams or len(finished)"))
    V = model.cfg.tgt_vocab
    print("source digits:", " ".join(map(str, digits)), "  target:", " ".join(map(str, digits[::-1])), "<eos>   beam_size = 2, alpha = 0.6")
    for i, (st, tt, en) in enumerate(zip(starts, tots, ends)):
        total = tt["total"]
        print(f"\nSTEP {i + 1}: {total.size(0)} open hypothes{'i' if total.size(0) == 1 else 'e'}s x {V} tokens = {total.numel()} candidates. The best four:")
        print("  rank  parent hypothesis      + token   parent score   log p(token)   total     kept?")
        top_v, top_i = total.view(-1).topk(min(4, total.numel()))
        for rank, (v, idx) in enumerate(zip(top_v.tolist(), top_i.tolist()), 1):
            row, col = idx // V, idx % V
            parent = st["beams"][row]
            print(f"  {rank:<5} {names(parent[0]):<22} {name(col):<7}   {parent[1]:9.4f}      {v - parent[1]:9.4f}     {v:8.4f}  "
                  f"{'yes' if rank <= 2 else 'no (pruned)'}")
        print("  beam after this step:")
        print("    status     hypothesis                     score (sum of log p)   length |Y|   score / lp(|Y|)")
        for seq, sc in en["beams"]:
            print(f"    open       {names(seq):<30} {sc:9.4f}")
        for seq, sc in en["finished"]:
            n = len(seq) - 1
            print(f"    finished   {names(seq):<30} {sc * lp(n, 0.6):9.4f}              {n:<10}   {sc:9.4f}")
    print("\nreturned:", names(best), "  (ids", best.tolist(), ")")
    print(f"decoder calls: {c.dec_calls}, with (rows, positions) = {c.dec_shapes}")


def item_length_penalty():
    print("lp(n) = ((5 + n) / 6) ** alpha")
    print("n     alpha=0.0   alpha=0.6   alpha=1.0")
    for n in (1, 2, 5, 10, 20, 50):
        print(f"{n:<5} {lp(n, 0.0):<11.4f} {lp(n, 0.6):<11.4f} {lp(n, 1.0):<11.4f}")
    print("by hand, n = 7, alpha = 0.6: (5 + 7) / 6 = 2.0;  2.0 ** 0.6 = exp(0.6 * ln 2) ≈ exp(0.6 * 0.693147) ≈",
          round(math.exp(0.6 * math.log(2.0)), 4))
    print("GNMT's form (5 + n)**alpha / (5 + 1)**alpha at n = 7, alpha = 0.6:",
          round((5 + 7) ** 0.6 / (5 + 1) ** 0.6, 4), "; the code's form:", round(lp(7, 0.6), 4))
    model, _ = toy()
    digits = [3, 1, 4, 1, 5]
    src = digits_to_src(digits, 10)
    full = [BOS] + [d + 3 for d in digits[::-1]] + [EOS]
    print("\ntoy model, source 3 1 4 1 5: running log-probability of the correct output, token by token")
    run = 0.0
    for j, v in enumerate(step_logps(model, src, full), 1):
        run += v
        print(f"   after {j} token(s) ({names(full[1:j + 1])}): {run:8.4f}")
    print("every step adds a number <= 0, so the running sum can only fall as the sequence grows")
    print("\nper-token probability 0.9, sequences of n tokens: raw score n*ln(0.9) and the score the code ranks by")
    print("n     raw score   / lp, alpha=0.6   / lp, alpha=1.0")
    for n in (1, 5, 10, 20):
        raw = n * math.log(0.9)
        print(f"{n:<5} {raw:9.4f}   {raw / lp(n, 0.6):9.4f}         {raw / lp(n, 1.0):9.4f}")


def item_alpha():
    """Search: inputs where alpha changes which finished hypothesis beam_search returns."""
    rev = reverse_task()
    model, _ = toy()
    src_all, tgt_all = eval_batch(300, 7)
    diff = []
    for i in range(300):
        src = src_all[i:i + 1]
        a0 = beam_search(model, src, rev.MAX_LEN + 2, BOS, EOS, beam_size=4, alpha=0.0).tolist()
        a6 = beam_search(model, src, rev.MAX_LEN + 2, BOS, EOS, beam_size=4, alpha=0.6).tolist()
        if a0 != a6:
            diff.append((i, a0, a6))
    shorter = sum(len(a0) < len(a6) for _, a0, a6 in diff)
    longer = sum(len(a0) > len(a6) for _, a0, a6 in diff)
    print(f"300 fresh inputs (seed 7), beam_size = 4: alpha = 0.0 and alpha = 0.6 return different sequences on {len(diff)}")
    print(f"   alpha = 0.0 returned the SHORTER sequence on {shorter} of them, the longer on {longer}")
    if diff:
        i, a0, a6 = diff[0]
        src = src_all[i:i + 1]
        target = [BOS] + strip(tgt_all[i].tolist())
        print("first such input: source digits", names(strip(src[0].tolist())))
        for label, seq in (("alpha = 0.0", a0), ("alpha = 0.6", a6)):
            raw = seq_logp(model, src, seq)
            n = len(seq) - 1
            print(f"   {label}: {names(seq[1:]):<28} |Y| = {n:<2} raw {raw:8.4f}   raw / lp(|Y|, 0.6) = {raw / lp(n, 0.6):8.4f}   correct: {seq == target}")
    # The same comparison on the inputs of the Do block's experiment (T7.19): 200 inputs per training seed.
    print("the experiment's inputs (T7.19): 200 per training seed, data seed 1000 + training seed")
    total = 0
    for seed in (0, 1, 2):
        model, _ = toy(seed)
        src_all, tgt_all = eval_batch(200, 1000 + seed)
        found = []
        for i in range(200):
            src = src_all[i:i + 1]
            target = [BOS] + strip(tgt_all[i].tolist())
            a0 = beam_search(model, src, rev.MAX_LEN + 2, BOS, EOS, beam_size=4, alpha=0.0).tolist()
            a6 = beam_search(model, src, rev.MAX_LEN + 2, BOS, EOS, beam_size=4, alpha=0.6).tolist()
            if a0 != a6:
                found.append(f"input {i}: |Y| {len(a0) - 1} -> {len(a6) - 1}, "
                             f"correct alpha 0.0 {a0 == target}, alpha 0.6 {a6 == target}")
        total += len(found)
        print(f"   training seed {seed}: different on {len(found)}" + "".join(f"\n      {f}" for f in found))
    print(f"   total: {total} of 600")


def item_beam1():
    rev = reverse_task()
    model, _ = toy()
    src_all, _ = eval_batch(200, 11)
    same = 0
    for i in range(200):
        src = src_all[i:i + 1]
        g = greedy_decode(model, src, rev.MAX_LEN + 2, BOS, EOS)[0].tolist()
        b = beam_search(model, src, rev.MAX_LEN + 2, BOS, EOS, beam_size=1).tolist()
        same += g == b
    print(f"toy model, 200 fresh inputs (seed 11): beam_search(beam_size=1) == greedy_decode on {same}/200")
    model, src = _tiny_setup()
    same = 0
    cases = list(itertools.product(range(3, 8), repeat=3))
    for case in cases:
        s = torch.tensor([list(case)])
        g = greedy_decode(model, s, 6, BOS, EOS)[0].tolist()
        b = beam_search(model, s, 6, BOS, EOS, beam_size=1).tolist()
        same += g == b
    print(f"tiny untrained model, all {len(cases)} sources of three tokens from 3..7: identical on {same}/{len(cases)}")


def item_cost():
    rev = reverse_task()
    model, _ = toy()
    src = digits_to_src([1, 2, 3, 4, 5, 6], 10)
    print("source digits 1 2 3 4 5 6 (the output has 7 tokens after <bos>: six digits and <eos>)")
    print("decoder            encoder calls  decoder calls  rows per call            (row, position) pairs computed")
    with Counter(model) as c:
        greedy_decode(model, src, rev.MAX_LEN + 2, BOS, EOS)
        print(f"greedy             {c.enc_calls:<14} {c.dec_calls:<14} {str([r for r, _ in c.dec_shapes]):<24} {c.positions}")
    for k in (1, 2, 4, 8):
        with Counter(model) as c:
            beam_search(model, src, rev.MAX_LEN + 2, BOS, EOS, beam_size=k)
            print(f"beam, beam_size={k:<2} {c.enc_calls:<14} {c.dec_calls:<14} {str([r for r, _ in c.dec_shapes]):<24} {c.positions}")
    with Counter(model) as c:
        beam_search(model, src, rev.MAX_LEN + 2, BOS, EOS, beam_size=4)
        print("beam_size=4, rows x positions per call:", " + ".join(f"{r}x{t}" for r, t in c.dec_shapes), "=", c.positions)
    print("greedy, rows x positions per call:     ", " + ".join(f"1x{t}" for t in range(1, 8)), "=", sum(range(1, 8)))


def item_kvcache():
    rev = reverse_task()
    model, _ = toy()
    src = digits_to_src([1, 2, 3, 4, 5, 6], 10)
    with Counter(model) as c:
        ys = greedy_decode(model, src, rev.MAX_LEN + 2, BOS, EOS)
    n = c.dec_calls
    print(f"greedy on source 1 2 3 4 5 6: {n} decoder calls, positions per call {[t for _, t in c.dec_shapes]}")
    print(f"positions computed: {c.positions};  positions that were new (one per call): {n};  recomputed: {c.positions - n} "
          f"({(c.positions - n) / c.positions:.0%} of the work)")
    worst = 0.0
    for a, b in zip(c.dec_out, c.dec_out[1:]):
        worst = max(worst, (a - b[:, :a.size(1)]).abs().max().item())
    print(f"largest change in any earlier position's decoder output from one call to the next: {worst:.2e}")
    print(f"encoder calls: {c.enc_calls} (the memory is already reused; the source is not re-encoded)")
    print("with a cache, a step costs 1 new position; without one, step t costs t positions:")
    print("output length n    positions without cache n(n+1)/2    with cache n    ratio")
    for m in (7, 50, 500):
        print(f"{m:<18} {m * (m + 1) // 2:<35} {m:<15} {(m + 1) / 2:.1f}x")


def item_sampling():
    model, _ = toy()
    src = digits_to_src([3, 1, 4, 1, 5], 10)
    with torch.no_grad():
        logits = model(src, torch.tensor([[BOS, 8, 4]]))[0, -1]       # after "5 1": the next digit
    print("toy model, source 3 1 4 1 5, prefix <bos> 5 1: the distribution over the third output token")

    def show(label, p):
        top_p, top_i = p.topk(4)
        print(f"   {label:<22}", "  ".join(f"{name(int(t))}: {q:.4f}" for q, t in zip(top_p.tolist(), top_i.tolist()) if q > 0))

    for temp in (0.5, 1.0, 2.0):
        show(f"temperature {temp}", (logits / temp).softmax(-1))
    p = logits.softmax(-1)
    top_p, top_i = p.topk(2)
    q = torch.zeros_like(p)
    q[top_i] = top_p / top_p.sum()
    show("top-k, k = 2", q)
    sorted_p, sorted_i = p.sort(descending=True)
    keep = int((sorted_p.cumsum(0) < 0.9).sum().item()) + 1
    q = torch.zeros_like(p)
    q[sorted_i[:keep]] = sorted_p[:keep] / sorted_p[:keep].sum()
    print(f"   top-p, p = 0.9 keeps the {keep} most likely token(s):", [name(int(t)) for t in sorted_i[:keep]])
    torch.manual_seed(0)
    draws = torch.multinomial((logits / 2.0).softmax(-1), 10, replacement=True)
    print("   10 draws at temperature 2.0 (seed 0):", names(draws))
    print("   greedy (argmax) picks:", name(int(logits.argmax())), "every time")


def item_mistakes():
    model, _ = toy()
    ys = torch.tensor([[BOS], [BOS]])
    next_tok = torch.tensor([7, 4])
    print("1. forgetting .unsqueeze(1) on line 369:")
    try:
        torch.cat([ys, next_tok], dim=1)
    except RuntimeError as e:
        print("   torch.cat([ys, next_tok], dim=1) ->", type(e).__name__ + ":", e)
    src = digits_to_src([3, 1, 4])
    with torch.no_grad():
        mask = T.make_pad_mask(src, 0)
        memory = model.encode(src, mask)
        tgt = torch.tensor([[BOS, 7, 4]])
        out = model.decode(tgt, memory, mask, T.make_tgt_mask(tgt, 0))
        print("2. writing out[-1] for out[:, -1] on line 367 (B = 1, T = 3):")
        print("   out[:, -1] shape", tuple(out[:, -1].shape), "-> argmax shape", tuple(model.generator(out[:, -1]).argmax(-1).shape),
              "=", model.generator(out[:, -1]).argmax(-1).tolist())
        print("   out[-1]    shape", tuple(out[-1].shape), "-> argmax shape", tuple(model.generator(out[-1]).argmax(-1).shape),
              "=", model.generator(out[-1]).argmax(-1).tolist(), " (three tokens: one per POSITION, not one per sentence)")
    print("3. max_len counts <bos>: greedy_decode(..., max_len=3) on source 3 1 4:")
    print("  ", names(greedy_decode(model, src, 3, BOS, EOS)[0]), " (cut after 2 tokens; no <eos>)")
    print("4. beam_search with two source sentences (it takes exactly one):")
    try:
        beam_search(model, torch.cat([src, src]), 12, BOS, EOS, beam_size=2)
    except RuntimeError as e:
        print("   " + type(e).__name__ + ":", str(e).split("\n")[0])
    print("5. beam_size larger than the vocabulary (V = 13):")
    try:
        beam_search(model, src, 12, BOS, EOS, beam_size=14)
    except RuntimeError as e:
        print("   beam_size=14 ->", type(e).__name__ + ":", str(e).split("\n")[0])
    print("   beam_size=13 ->", names(beam_search(model, src, 12, BOS, EOS, beam_size=13)))
    print("6. comparing a beam_search result (1-D) with a greedy result (2-D):")
    g = greedy_decode(model, src, 12, BOS, EOS)
    b = beam_search(model, src, 12, BOS, EOS)
    print("   greedy shape", tuple(g.shape), " beam shape", tuple(b.shape), " -> compare g[0] with b:", torch.equal(g[0], b))


def item_ablations():
    rev = reverse_task()
    model, _ = toy()
    src, tgt_out = eval_batch(256, 123)

    def exact(pred):
        return sum(strip(p.tolist()) == strip(t.tolist()) for p, t in zip(pred, tgt_out))

    base = greedy_decode(model, src, rev.MAX_LEN + 2, BOS, EOS)
    print(f"unchanged greedy_decode:                               {exact(base)}/256 exact")
    original = T.make_tgt_mask
    T.make_tgt_mask = lambda tgt, pad_idx=0: torch.ones(1, 1, tgt.size(1), tgt.size(1), dtype=torch.bool)
    try:
        nomask = greedy_decode(model, src, rev.MAX_LEN + 2, BOS, EOS)
    finally:
        T.make_tgt_mask = original
    print(f"line 366 with an all-True target mask (no causal mask):  {exact(nomask)}/256 exact")
    one = digits_to_src([1, 2, 3], 10)
    with Counter(model) as c:
        greedy_decode(model, one, rev.MAX_LEN + 2, BOS, EOS)
        with_break = c.dec_calls
    print(f"lines 371-372 (early stop): source 1 2 3 needs {with_break} decoder calls; without the break the loop would run "
          f"max_len - 1 = {rev.MAX_LEN + 2 - 1} times")
    with Counter(model) as c:
        mask = T.make_pad_mask(one, 0)
        with torch.no_grad():
            m1 = model.encode(one, mask)
            m2 = model.encode(one, mask)
    print(f"line 362 (encode once): encoding the same source again changes the memory by {(m1 - m2).abs().max().item():.1e}; "
          "re-encoding at every step would buy nothing")


def item_early_stop():
    """Why a beam result can have a LOWER model probability than greedy's: the stop rule."""
    rev = reverse_task()
    model, _ = toy(0)
    src_all, tgt_all = eval_batch(200, 1000)
    shorter = longer = same = 0
    first = None
    for i in range(200):
        src = src_all[i:i + 1]
        g = [BOS] + strip(greedy_decode(model, src, rev.MAX_LEN + 2, BOS, EOS)[0].tolist())
        b = beam_search(model, src, rev.MAX_LEN + 2, BOS, EOS, beam_size=4).tolist()
        if g != b and seq_logp(model, src, b) < seq_logp(model, src, g) - 1e-6:
            shorter += len(b) < len(g)
            longer += len(b) > len(g)
            same += len(b) == len(g)
            first = first or (i, g, b)
    print(f"seed-0 toy model, the experiment's 200 inputs: beam-4 returned a sequence with LOWER log P than greedy on {shorter + longer + same}")
    print(f"   the beam's sequence was shorter on {shorter}, longer on {longer}, the same length on {same}")
    i, g, b = first
    src = src_all[i:i + 1]
    target = [BOS] + strip(tgt_all[i].tolist())
    print("first such input: source digits", names(strip(src[0].tolist())))
    print(f"   greedy : {names(g[1:]):<22} log P = {seq_logp(model, src, g):.4f}   correct: {g == target}")
    print(f"   beam-4 : {names(b[1:]):<22} log P = {seq_logp(model, src, b):.4f}   correct: {b == target}")
    print("   actual objective log P / lp(|Y|), alpha = 0.6:",
          f"greedy {seq_logp(model, src, g) / lp(len(g) - 1, 0.6):.4f};",
          f"beam-4 {seq_logp(model, src, b) / lp(len(b) - 1, 0.6):.4f}")
    best, events = record(beam_search, model, src, rev.MAX_LEN + 2, BOS, EOS, beam_size=4)
    ends = at(events, _bl("if not beams or len(finished)"))
    print("the search, at line 405 of each step: open hypotheses (raw score) | finished (score / lp)")
    for n, e in enumerate(ends, 1):
        opened = "; ".join(f"{names(q[1:])} ({sc:.3f})" for q, sc in e["beams"])
        fin = "; ".join(f"{names(q[1:])} ({sc:.3f})" for q, sc in e["finished"])
        print(f"   step {n}: {opened}")
        print(f"           finished: {fin if fin else '-'}")
    last = ends[-1]
    print(f"stopped after step {len(ends)}: len(finished) = {len(last['finished'])} >= beam_size = 4, with "
          f"{len(last['beams'])} hypothesis still open: {names(last['beams'][0][0][1:])} ({last['beams'][0][1]:.3f})")


@functools.lru_cache(maxsize=2)
def run_experiment(seeds=(0, 1, 2), n=200):
    """Greedy versus beam search on an under-trained model, three training seeds."""
    rev = reverse_task()
    rows = []
    for seed in seeds:
        model, loss = toy(seed)
        src_all, tgt_all = eval_batch(n, 1000 + seed)
        targets = [[BOS] + strip(t.tolist()) for t in tgt_all]
        res = {"seed": seed, "train_loss": round(loss, 4), "n": n}
        g = [[BOS] + strip(row.tolist()) for row in greedy_decode(model, src_all, rev.MAX_LEN + 2, BOS, EOS)]
        res["greedy_exact"] = sum(a == b for a, b in zip(g, targets))
        g_lp = [seq_logp(model, src_all[i:i + 1], g[i]) for i in range(n)]
        for k in (1, 2, 4, 8):
            b = [beam_search(model, src_all[i:i + 1], rev.MAX_LEN + 2, BOS, EOS, beam_size=k).tolist() for i in range(n)]
            res[f"beam{k}_exact"] = sum(a == t for a, t in zip(b, targets))
            if k == 4:
                b_lp = [seq_logp(model, src_all[i:i + 1], b[i]) for i in range(n)]
                res["beam4_differs"] = sum(a != c for a, c in zip(b, g))
                res["beam4_higher_logp"] = sum(x > y + 1e-6 for x, y in zip(b_lp, g_lp))
                res["beam4_lower_logp"] = sum(x < y - 1e-6 for x, y in zip(b_lp, g_lp))
        rows.append(res)
    return rows


def format_experiment(rows):
    lines = ["seed  train_loss  greedy  beam1  beam2  beam4  beam8  beam4-greedy  beam4!=greedy  beam4 higher logP  beam4 lower logP"]
    for r in rows:
        lines.append(f"{r['seed']:<5} {r['train_loss']:<11} {r['greedy_exact']:<7} {r['beam1_exact']:<6} {r['beam2_exact']:<6} "
                     f"{r['beam4_exact']:<6} {r['beam8_exact']:<6} {r['beam4_exact'] - r['greedy_exact']:<+13d} {r['beam4_differs']:<14} "
                     f"{r['beam4_higher_logp']:<18} {r['beam4_lower_logp']}")
    d = [r["beam4_exact"] - r["greedy_exact"] for r in rows]
    lines.append(f"exact-match counts are out of {rows[0]['n']} inputs per seed; beam4 - greedy: "
                 f"min {min(d):+d}, max {max(d):+d}, mean {sum(d) / len(d):+.2f} (range over {len(rows)} training seeds)")
    return "\n".join(lines)


def item_experiment():
    print(format_experiment(run_experiment()))


ITEMS = {
    "setup": item_setup,
    "calls": item_calls,
    "nograd": item_nograd,
    "evalmode": item_evalmode,
    "no_eval": item_no_eval,
    "mechanics_greedy": item_mechanics_greedy,
    "g_setup": item_g_setup,
    "g_step1": item_g_step1,
    "g_hand": item_g_hand,
    "g_rest": item_g_rest,
    "greedy_trace": item_greedy_trace,
    "batch": item_batch,
    "logsum": item_logsum,
    "greedy_wrong": item_greedy_wrong,
    "exhaustive": item_exhaustive,
    "mechanics_beam": item_mechanics_beam,
    "b_setup": item_b_setup,
    "b_step1": item_b_step1,
    "b_step2": item_b_step2,
    "b_hand": item_b_hand,
    "b_rest": item_b_rest,
    "beam_trace": item_beam_trace,
    "length_penalty": item_length_penalty,
    "alpha": item_alpha,
    "beam1": item_beam1,
    "cost": item_cost,
    "kvcache": item_kvcache,
    "sampling": item_sampling,
    "mistakes": item_mistakes,
    "ablations": item_ablations,
    "early_stop": item_early_stop,
    "experiment": item_experiment,
}


def run_item(item: str) -> str:
    """The exact text the CLI prints for one item."""
    return capture(ITEMS[item])


def _refuse_runs(out: Path) -> None:
    resolved = out.resolve()
    if (ROOT / "runs").resolve() in [resolved, *resolved.parents]:
        raise SystemExit("refusing to write under runs/: that tree holds the author's evidence. "
                         "Use work/day0/transformer_lbl/part7/mine")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("item", help="one of: list, all, " + ", ".join(ITEMS))
    ap.add_argument("--out", help="experiment only: directory for results.json and raw.txt")
    a = ap.parse_args(argv)
    if a.item == "list":
        print("\n".join(ITEMS))
        return 0
    if a.item == "all":
        for key in ITEMS:
            print(f"===== {key} =====")
            print(run_item(key))
        return 0
    if a.item not in ITEMS:
        ap.error(f"unknown item {a.item!r}; try: list")
    if a.item == "experiment" and a.out:
        out = Path(a.out)
        _refuse_runs(out)
        rows = run_experiment()
        text = format_experiment(rows)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
        (out / "raw.txt").write_text(text + "\n", encoding="utf-8")
        print(text)
        print(f"wrote {out / 'results.json'} and {out / 'raw.txt'}")
        return 0
    print(run_item(a.item))
    return 0


if __name__ == "__main__":
    sys.exit(main())
