#!/usr/bin/env python3
"""part0.py -- Lesson 0 of "The Transformer, line by line": the map and how to read.

Every transcript that tutorial/00_transformer_line_by_line_0_map_and_how_to_read.md quotes
is printed by one named item of this script:

    OMP_NUM_THREADS=4 .venv/bin/python code/transformer_lbl/part0.py <item>

    docstring   lines 1-12 of code/transformer.py as Python sees them (`__doc__`)
    imports     a three-line example for each of the six import lines (14-20)
    mistakes    the wrong ways to write those lines, with the real error messages
    uses        every place code/transformer.py uses copy, math, dataclass, torch, nn, F
    removal     delete one import line at a time and see when the file breaks
    letters     the shape letters B, S, T, D, H, Dk, V on the shared tiny model
    aloud       tensor expressions on a 2 x 3 tensor, to read aloud
    follow      one number followed by hand through one line (embedding times sqrt(D))
    ownership   which lesson owns each line of the three files
    trace       every call of one forward pass, in order, with shapes and source lines
    flow        the data flow as a shape ledger (letters, numbers, source lines)
    diagram     the data flow as a text diagram with a shape on every arrow
    experiment  how the number of calls changes with n_layers and with the seed
    all         every item above, in that order

    figure --out tutorial/figures/tlbl0_dataflow.png     draw the data-flow figure
    experiment --out work/day0/transformer_lbl/part0/trace_counts.txt
    check-ledger work/day0/transformer_lbl/part0/ledger.txt   check YOUR shape ledger

The script imports the model from code/transformer.py and the shared tiny model from
common.py. It copies no model code. Importing it writes nothing; only `figure --out`,
`experiment --out` write a file, and both refuse a path under runs/.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import inspect
import io
import math
import re
import sys
import types
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (puts code/ on sys.path)

ROOT = common.ROOT
LESSON = ROOT / "tutorial" / "00_transformer_line_by_line_0_map_and_how_to_read.md"
SRC = "code/transformer.py"
TRAIN = "code/02_train_reverse_task.py"
NUMPY = "code/09_transformer_numpy_backprop.py"

# The ownership table of the section (the brief's table, encoded once).
# file -> list of (first line, last line, lesson number k)
OWNERSHIP = {
    SRC: [(1, 22, 0), (23, 45, 1), (46, 71, 2), (72, 109, 3), (110, 175, 4), (176, 210, 5),
          (211, 245, 1), (246, 264, 2), (265, 314, 5), (315, 351, 6), (352, 411, 7),
          (412, 427, 1)],
    TRAIN: [(1, 118, 6)],
    NUMPY: [(1, 171, 8), (172, 301, 9), (302, 320, 8), (321, 346, 9), (347, 380, 8),
            (381, 428, 9), (429, 451, 8), (452, 614, 9), (615, 883, 10)],
}
LESSON_SLUGS = {
    0: "0_map_and_how_to_read", 1: "1_config_embeddings_positions", 2: "2_attention_and_masks",
    3: "3_multi_head_attention", 4: "4_feed_forward_residual_norm_encoder",
    5: "5_decoder_and_full_model", 6: "6_loss_schedule_training_step",
    7: "7_greedy_and_beam_decoding", 8: "8_backward_pass_part_1", 9: "9_backward_pass_part_2",
    10: "10_whole_model_by_hand",
}
IMPORT_LINES = {14: "copy", 15: "math", 16: "dataclass", 18: "torch", 19: "nn", 20: "F"}


class PlainPoint:
    """A class with two annotated defaults and nothing else (compare with Point)."""
    x: int = 0
    y: int = 0


@dataclass
class Point:
    """The same two fields, with @dataclass on top."""
    x: int = 0
    y: int = 0


def owner_of(relpath: str, line: int) -> int:
    for a, b, k in OWNERSHIP[relpath]:
        if a <= line <= b:
            return k
    raise ValueError(f"{relpath}:{line} has no owner")


# --------------------------------------------------------------------------- formatting
def fmt(t, nd: int = 4) -> str:
    """A tensor as nested lists with fixed decimals (does not touch torch's print options)."""
    import torch
    if not isinstance(t, torch.Tensor):
        return repr(t)
    if t.dim() == 0:
        v = t.item()
        return str(v) if not isinstance(v, float) else f"{v:.{nd}f}"
    if t.dim() == 1:
        if t.dtype == torch.bool:
            return "[" + ", ".join("T" if v else "F" for v in t.tolist()) + "]"
        if t.is_floating_point():
            return "[" + ", ".join(f"{v:{nd + 4}.{nd}f}" for v in t.tolist()) + "]"
        return "[" + ", ".join(str(v) for v in t.tolist()) + "]"
    return "[" + ",\n ".join(fmt(row, nd).replace("\n", "\n ") for row in t) + "]"


def shp(t) -> str:
    return str(tuple(t.shape))


def _capture(fn) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn()
    return buf.getvalue().rstrip("\n")


def _error(code: str, namespace: dict | None = None) -> str:
    """Run `code`; return 'ExceptionName: message' or 'no error'."""
    try:
        exec(compile(code, "<string>", "exec", dont_inherit=True), {} if namespace is None else namespace)
    except Exception as exc:  # the point of the function is to show the message
        return f"{type(exc).__name__}: {exc}"
    return "no error"


# --------------------------------------------------------------------------- docstring
def item_docstring() -> str:
    import transformer
    out = []
    doc = transformer.__doc__
    out.append(f"type(transformer.__doc__) = {type(doc).__name__}")
    out.append(f"number of characters = {len(doc)}")
    out.append(f"number of lines in the string = {len(doc.split(chr(10)))}")
    out.append("first character is a newline: " + str(doc[0] == "\n"))
    out.append("--- transformer.__doc__ ---")
    out.append(doc.strip("\n"))
    out.append("--- facts the docstring states, checked ---")
    lines = common.read_lines(SRC)
    n_lines = len(lines) - (1 if lines[-1] == "" else 0)
    out.append(f"lines in {SRC}: {n_lines}")
    for rel in ("tutorial/07_transformer_architecture.md", "tutorial/09_build_it_yourself.md",
                "paper/attention_is_all_you_need.txt"):
        out.append(f"exists {rel}: {(ROOT / rel).exists()}")
    paper = (ROOT / "paper/attention_is_all_you_need.txt").read_text(encoding="utf-8")
    m = re.search(r"arXiv:1706\.03762v\d+", paper)
    out.append(f"version string in the paper text on disk: {m.group(0) if m else None}")
    cfg = common.tiny_config()
    out.append(f"tiny model: D = {cfg.d_model}, H = {cfg.n_heads}, "
               f"D / H = {cfg.d_model / cfg.n_heads}, D // H = {cfg.d_model // cfg.n_heads}")
    attn = common.tiny_model().encoder.layers[0].self_attn
    out.append(f"the model's own d_k = {attn.d_k}  (type {type(attn.d_k).__name__})")
    return "\n".join(out)


# --------------------------------------------------------------------------- imports
def item_imports() -> str:
    import copy
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    o = []
    o.append("== line 14: import copy ==")
    a = [[1, 2], [3, 4]]
    same = a
    shallow = copy.copy(a)
    deep = copy.deepcopy(a)
    a[0][0] = 99
    o.append(f"a       = {a}")
    o.append(f"same    = {same}    same is a: {same is a}")
    o.append(f"shallow = {shallow}    shallow is a: {shallow is a}    shallow[0] is a[0]: {shallow[0] is a[0]}")
    o.append(f"deep    = {deep}     deep is a: {deep is a}    deep[0] is a[0]: {deep[0] is a[0]}")
    o.append("")
    o.append("== line 15: import math ==")
    o.append(f"math.sqrt(4)       = {math.sqrt(4)}    type {type(math.sqrt(4)).__name__}")
    o.append(f"math.sqrt(2)       = {math.sqrt(2)}")
    o.append(f"math.log(10000.0)  = {math.log(10000.0)}")
    o.append(f"math.exp(math.log(10000.0)) = {math.exp(math.log(10000.0))}")
    o.append("math.sqrt(-1)      -> " + _error("import math; math.sqrt(-1)"))
    o.append("math.sqrt(torch.tensor([4.0, 9.0])) -> "
             + _error("import math, torch; math.sqrt(torch.tensor([4.0, 9.0]))"))
    o.append(f"torch.sqrt(torch.tensor([4.0, 9.0])) = {torch.sqrt(torch.tensor([4.0, 9.0])).tolist()}")
    o.append("")
    o.append("== line 16: from dataclasses import dataclass ==")

    o.append(f"Point()            = {Point()}")
    o.append(f"Point(y=3)         = {Point(y=3)}")
    o.append(f"Point(1, 2) == Point(1, 2): {Point(1, 2) == Point(1, 2)}")
    o.append("PlainPoint(y=3)    -> " + _error("PlainPoint(y=3)", {"PlainPoint": PlainPoint}))
    o.append(f"PlainPoint() == PlainPoint(): {PlainPoint() == PlainPoint()}")
    o.append("")
    o.append("== line 18: import torch ==")
    src = torch.tensor([[3, 5, 4, 0]])
    o.append(f"src = torch.tensor([[3, 5, 4, 0]])")
    o.append(f"type(src).__name__ = {type(src).__name__}   src.shape = {tuple(src.shape)}   src.dtype = {src.dtype}")
    o.append(f"torch.zeros(2, 3)  = {torch.zeros(2, 3).tolist()}")
    o.append(f"torch.arange(4)    = {torch.arange(4).tolist()}")
    o.append("")
    o.append("== line 19: import torch.nn as nn ==")
    o.append(f"nn is torch.nn: {nn is torch.nn}")
    torch.manual_seed(0)
    lin = nn.Linear(3, 2)
    o.append(f"lin = nn.Linear(3, 2)   isinstance(lin, nn.Module): {isinstance(lin, nn.Module)}")
    for name, p in lin.named_parameters():
        o.append(f"  parameter {name:<6} shape {tuple(p.shape)}")
    x = torch.tensor([1.0, 2.0, 3.0])
    y = lin(x)
    o.append(f"lin.weight = {fmt(lin.weight.detach()).replace(chr(10), '')}")
    o.append(f"lin.bias   = {fmt(lin.bias.detach())}")
    o.append(f"lin(torch.tensor([1.0, 2.0, 3.0])) = {fmt(y.detach())}")
    w, b = lin.weight.detach(), lin.bias.detach()
    hand0 = w[0, 0].item() * 1.0 + w[0, 1].item() * 2.0 + w[0, 2].item() * 3.0 + b[0].item()
    o.append(f"by hand, entry 0: ({w[0, 0]:.4f})(1) + ({w[0, 1]:.4f})(2) + ({w[0, 2]:.4f})(3) + ({b[0]:.4f}) = {hand0:.4f}")
    o.append("")
    o.append("== line 20: import torch.nn.functional as F ==")
    o.append(f"F is torch.nn.functional: {F is torch.nn.functional}")
    v = torch.tensor([-1.0, 0.0, 2.0])
    o.append(f"F.relu(torch.tensor([-1.0, 0.0, 2.0]))    = {F.relu(v).tolist()}")
    o.append(f"nn.ReLU()(torch.tensor([-1.0, 0.0, 2.0])) = {nn.ReLU()(v).tolist()}")
    o.append(f"F.relu is a {type(F.relu).__name__}; nn.ReLU() is a {type(nn.ReLU()).__name__} "
             f"with {len(list(nn.ReLU().parameters()))} parameters")
    o.append("")
    o.append("== the same module is loaded once ==")
    o.append(f"'torch.nn.functional' in sys.modules: {'torch.nn.functional' in sys.modules}")
    import torch as torch_again
    o.append(f"import torch a second time gives the same object: {torch_again is torch}")
    return "\n".join(o)


def item_mistakes() -> str:
    o = []
    cases = [
        ("from dataclass import dataclass", "from dataclass import dataclass"),
        ("import torch.nn as nn; torch.zeros(2)", "import torch.nn as nn\ntorch.zeros(2)"),
        ("import torch.nn; nn.Linear(3, 2)", "import torch.nn\nnn.Linear(3, 2)"),
        ("import torch.nn; torch.nn.Linear(3, 2)", "import torch.nn\ntorch.nn.Linear(3, 2)"),
        ("import math; sqrt(4)", "import math\nsqrt(4)"),
        ("from math import sqrt; math.sqrt(4)", "from math import sqrt\nmath.sqrt(4)"),
        ("import torch.nn.functional as F; F.Relu", "import torch.nn.functional as F\nF.Relu"),
        ("import copy; copy.deep_copy([1])", "import copy\ncopy.deep_copy([1])"),
    ]
    for label, code in cases:
        o.append(f"{label}\n    -> {_error(code)}")
    o.append("")
    o.append("the docstring writes Dk = D / H; in Python `/` gives a float:")
    o.append(f"4 / 2  = {4 / 2}    4 // 2 = {4 // 2}")
    o.append("torch.zeros(1, 4, 4).view(1, 4, 2, 4 / 2)\n    -> "
             + _error("import torch\ntorch.zeros(1, 4, 4).view(1, 4, 2, 4 / 2)"))
    import torch
    o.append(f"torch.zeros(1, 4, 4).view(1, 4, 2, 4 // 2).shape = "
             f"{tuple(torch.zeros(1, 4, 4).view(1, 4, 2, 4 // 2).shape)}")
    return "\n".join(o)


# --------------------------------------------------------------------------- use sites
def use_sites() -> dict[str, dict[str, list[int]]]:
    """{imported name: {dotted expression: [line numbers]}} found with the ast module."""
    source = (ROOT / SRC).read_text(encoding="utf-8")
    tree = ast.parse(source)
    parent = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node
    names = set(IMPORT_LINES.values())
    found: dict[str, dict[str, list[int]]] = {n: {} for n in IMPORT_LINES.values()}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in names and isinstance(node.ctx, ast.Load):
            top, dotted = node, node.id
            while isinstance(parent.get(top), ast.Attribute) and parent[top].value is top:
                top = parent[top]
                dotted += "." + top.attr
            found[node.id].setdefault(dotted, []).append(node.lineno)
    return found


def item_uses() -> str:
    found = use_sites()
    o = ["Uses of each imported name in code/transformer.py, found with ast (comments and",
         "docstrings are not code, so they are not counted). [k] = the lesson that owns the line.", ""]
    for line, name in IMPORT_LINES.items():
        total = sum(len(v) for v in found[name].values())
        o.append(f"{name}  (imported on line {line}; {total} uses)")
        for dotted in sorted(found[name], key=lambda d: (min(found[name][d]), d)):
            groups: dict[int, list[int]] = {}
            for ln in sorted(found[name][dotted]):
                groups.setdefault(owner_of(SRC, ln), []).append(ln)
            where = "; ".join(", ".join(map(str, lns)) + f" [{k}]"
                              for k, lns in sorted(groups.items(), key=lambda kv: kv[1][0]))
            o.append(f"  {dotted:<34} {where}")
        o.append("")
    return "\n".join(o).rstrip("\n")


# --------------------------------------------------------------------------- removal
def run_without(line_no: int | None):
    """Execute code/transformer.py with one line blanked. Returns (stage, error, line)."""
    import torch
    lines = common.read_lines(SRC)
    if line_no is not None:
        lines[line_no - 1] = ""
    fname = f"<transformer.py without line {line_no}>"
    module = types.ModuleType("transformer_variant")
    sys.modules["transformer_variant"] = module      # @dataclass looks its module up by name

    def failing_line(exc):
        tb, last = exc.__traceback__, None
        while tb is not None:
            if tb.tb_frame.f_code.co_filename == fname:
                last = tb.tb_lineno
            tb = tb.tb_next
        return last

    stage = "1 run the file"
    try:
        exec(compile("\n".join(lines), fname, "exec", dont_inherit=True), module.__dict__)
        stage = "2 build the model"
        cfg0 = common.tiny_config()
        torch.manual_seed(0)
        model = module.Transformer(module.TransformerConfig(**vars(cfg0)))
        model.eval()
        stage = "3 forward pass"
        src, tgt_in, _ = common.tiny_batch()
        with torch.no_grad():
            logits = model(src, tgt_in)
    except Exception as exc:
        return stage, f"{type(exc).__name__}: {exc}", failing_line(exc)
    finally:
        sys.modules.pop("transformer_variant", None)
    return "all three stages pass", f"logits shape {tuple(logits.shape)}", None


def item_removal() -> str:
    o = ["Blank one import line, then: (1) run the file, (2) build the tiny model, (3) one forward pass.", ""]
    src_lines = common.read_lines(SRC)
    stage, msg, _ = run_without(None)
    o.append(f"nothing removed                       -> {stage}; {msg}")
    for ln in IMPORT_LINES:
        stage, msg, where = run_without(ln)
        o.append(f"line {ln} removed: {src_lines[ln - 1]}")
        o.append(f"    fails at stage {stage}, on line {where}: {msg}")
        o.append(f"    line {where}: {src_lines[where - 1].strip()}")
    return "\n".join(o)


# --------------------------------------------------------------------------- letters
def letter_values(src, tgt_in, cfg) -> dict[str, int]:
    return {"B": src.size(0), "S": src.size(1), "T": tgt_in.size(1), "D": cfg.d_model,
            "H": cfg.n_heads, "Dk": cfg.d_model // cfg.n_heads, "V": cfg.tgt_vocab}


def item_letters() -> str:
    import torch
    model = common.tiny_model()
    cfg = model.cfg
    src, tgt_in, tgt_out = common.tiny_batch()
    L = letter_values(src, tgt_in, cfg)
    o = []
    o.append("tiny_config(): " + ", ".join(f"{k}={v}" for k, v in vars(cfg).items()))
    o.append("")
    o.append(f"src     = {src.tolist()}   shape {shp(src)}   dtype {src.dtype}")
    o.append(f"tgt_in  = {tgt_in.tolist()}      shape {shp(tgt_in)}   dtype {tgt_in.dtype}")
    o.append(f"tgt_out = {tgt_out.tolist()}      shape {shp(tgt_out)}   dtype {tgt_out.dtype}")
    o.append("")
    for k, why in [("B", "src.size(0): sentences in the batch"),
                   ("S", "src.size(1): source positions, padding included"),
                   ("T", "tgt_in.size(1): target positions"),
                   ("D", "cfg.d_model: numbers per position"),
                   ("H", "cfg.n_heads: attention heads"),
                   ("Dk", "D // H: numbers per position inside one head"),
                   ("V", "cfg.tgt_vocab: different token ids")]:
        o.append(f"{k:<2} = {L[k]:<2}  {why}")
    with torch.no_grad():
        emb = model.src_embed(src)
        attn = model.encoder.layers[0].self_attn
        x = model.pos_enc(emb)
        q = attn._split(attn.w_q(x))
        logits = model(src, tgt_in)
    o.append("")
    o.append(f"model.src_embed(src): shape {shp(emb)} = (B, S, D); {emb.numel()} numbers = "
             f"{L['B']} x {L['S']} x {L['D']}")
    o.append(fmt(emb))
    o.append("")
    o.append(f"queries split into heads: shape {shp(q)} = (B, H, S, Dk); {q.numel()} numbers = "
             f"{L['B']} x {L['H']} x {L['S']} x {L['Dk']}")
    o.append(fmt(q))
    o.append("")
    o.append(f"logits = model(src, tgt_in): shape {shp(logits)} = (B, T, V); {logits.numel()} numbers = "
             f"{L['B']} x {L['T']} x {L['V']}")
    o.append(fmt(logits))
    o.append("")
    o.append("indexing the logits, one axis at a time:")
    o.append(f"logits[0].shape       = {shp(logits[0])}     the first (only) sentence: T rows of V")
    o.append(f"logits[0, 2].shape    = {shp(logits[0, 2])}       target position 2: V scores")
    o.append(f"logits[0, 2, 5]       = {logits[0, 2, 5].item():.4f}     the score of token id 5 there")
    o.append(f"logits[0, 2].argmax() = {logits[0, 2].argmax().item()}          the highest-scoring token id "
             "(this model is untrained)")
    return "\n".join(o)


def item_aloud() -> str:
    import torch
    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    ns = {"x": x, "torch": torch}
    o = ["x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])", ""]
    for expr in ["x.shape", "x.size(-1)", "x.dim()", "x[0]", "x[0, 1]", "x[:, 1]", "x[:, :2]",
                 "x.transpose(0, 1)", "x.transpose(0, 1).shape", "x @ x.transpose(0, 1)",
                 "x.sum(dim=-1)", "x.unsqueeze(0).shape", "x.view(3, 2)", "x.view(-1)",
                 "x * 2", "x == 5.0"]:
        val = eval(expr, ns)
        if isinstance(val, torch.Tensor):
            text = str(val.tolist()) if val.dim() else str(val.item())
        elif isinstance(val, torch.Size):
            text = str(tuple(val))
        else:
            text = repr(val)
        o.append(f"{expr:<26} -> {text}")
    return "\n".join(o)


def item_follow() -> str:
    import torch
    model = common.tiny_model()
    src, _, _ = common.tiny_batch()
    D = model.cfg.d_model
    w = model.src_embed.lut.weight.detach()
    with torch.no_grad():
        emb = model.src_embed(src)
    tok = src[0, 0].item()
    o = [f"src[0, 0] = {tok}  (the token id at batch 0, source position 0)",
         f"row {tok} of the embedding table, model.src_embed.lut.weight[{tok}]:",
         "  " + fmt(w[tok]),
         f"math.sqrt(D) = math.sqrt({D}) = {math.sqrt(D)}",
         "by hand, each of the D = 4 numbers times 2.0:"]
    hand = []
    for j in range(D):
        prod = float(f"{w[tok, j].item():.4f}") * math.sqrt(D)
        hand.append(prod)
        o.append(f"  {w[tok, j].item():8.4f} x 2.0 = {prod:8.4f}")
    o.append("the model's tensor, model.src_embed(src)[0, 0]:")
    o.append("  " + fmt(emb[0, 0]))
    worst = max(abs(h - e) for h, e in zip(hand, emb[0, 0].tolist()))
    o.append(f"largest difference between hand and model: {worst:.6f}  "
             f"(below 0.0002, the rounding of four decimals times 2: {worst < 2e-4})")
    return "\n".join(o)


# --------------------------------------------------------------------------- ownership
def top_level_names(relpath: str) -> list[tuple[int, int, str]]:
    tree = ast.parse((ROOT / relpath).read_text(encoding="utf-8"))
    out = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            kind = "class" if isinstance(node, ast.ClassDef) else "def"
            out.append((first, node.end_lineno, f"{kind} {node.name}"))
    return out


def item_ownership() -> str:
    o = []
    tops = top_level_names(SRC)
    o.append(f"{SRC}: who owns which lines")
    o.append(f"{'lines':<9} {'count':>5}  lesson  what the range contains")
    for a, b, k in sorted(OWNERSHIP[SRC]):
        inside = [name for (fa, fb, name) in tops if a <= fa and fb <= b]
        if a == 1:
            inside = ["module docstring", "six import lines"]
        if b == 427:
            inside.append('the `if __name__ == "__main__":` demo')
        text = ", ".join(inside)
        first = True
        while text:
            cut = text if len(text) <= 62 else text[:text.rfind(", ", 0, 62) + 1]
            o.append(f"{f'{a}-{b}':<9} {b - a + 1:>5}  {k:^6}  {cut.strip()}" if first
                     else f"{'':<9} {'':>5}  {'':^6}  {cut.strip()}")
            text, first = text[len(cut):].strip(), False
    o.append("")
    for rel in (SRC, TRAIN, NUMPY):
        lines = common.read_lines(rel)
        n = len(lines) - (1 if lines[-1] == "" else 0)
        owned = sorted(ln for a, b, _ in OWNERSHIP[rel] for ln in range(a, b + 1))
        exact = owned == list(range(1, n + 1))
        per = {}
        for a, b, k in OWNERSHIP[rel]:
            per[k] = per.get(k, 0) + b - a + 1
        o.append(f"{rel}: {n} lines; every line owned exactly once: {exact}")
        o.append("    lines per lesson: " + ", ".join(f"lesson {k}: {v}" for k, v in sorted(per.items()))
                 + f"; sum {sum(per.values())}")
    return "\n".join(o)


# --------------------------------------------------------------------------- trace
def _describe(v) -> str:
    import torch
    if isinstance(v, torch.Tensor):
        return shp(v)
    if isinstance(v, (tuple, list)):
        return ", ".join(_describe(e) for e in v)
    if v is None:
        return "None"
    if isinstance(v, (int, float, bool, str)):
        return repr(v)
    if isinstance(v, torch.nn.Module):
        return type(v).__name__
    if isinstance(v, torch.device):
        return str(v)
    if callable(v):
        return "fn"
    return type(v).__name__


def _source_range(obj) -> tuple[int, int]:
    lines, first = inspect.getsourcelines(obj)
    return first, first + len(lines) - 1


def trace_forward(model, src, tgt_in) -> list[dict]:
    """Every module call and every plain-function call inside transformer.py during one
    forward pass, in the order the calls START. Each row: depth, kind, name, lines, in, out.

    Modules are seen by forward hooks (`register_forward_pre_hook`, `register_forward_hook`).
    Plain functions and methods (make_pad_mask, encode, _split, the lambdas, ...) are not
    modules, so no hook sees them; `sys.setprofile` reports their call and return.
    """
    import torch
    import transformer
    tfile = transformer.__file__
    rows: list[dict] = []
    stack: list[dict] = []
    names = {m: (n or "model") for n, m in model.named_modules()}

    def module_lines(m):
        if type(m).__module__ == "transformer":
            return _source_range(type(m).forward)
        name = names[m]
        parent = model.get_submodule(name.rpartition(".")[0]) if "." in name else model
        attr = name.rpartition(".")[2]
        lines, first = inspect.getsourcelines(type(parent).__init__)
        for i, text in enumerate(lines):
            if re.search(rf"self\.{attr}\s*=", text):
                return first + i, first + i
        raise LookupError(name)

    def pre_hook(m, args):
        a, b = module_lines(m)
        row = {"depth": len(stack), "kind": "module", "name": f"{names[m]} [{type(m).__name__}]",
               "lines": (a, b), "in": _describe(args), "out": "?"}
        rows.append(row)
        stack.append(row)

    def post_hook(m, args, output):
        stack.pop()["out"] = _describe(output)

    def profiler(frame, event, arg):
        code = frame.f_code
        if code.co_filename != tfile or code.co_name in ("forward", "__init__"):
            return
        if event == "call":
            argnames = code.co_varnames[:code.co_argcount]
            shown = [_describe(frame.f_locals[n]) for n in argnames if n != "self"]
            a, b = _source_range(code)
            label = code.co_name if code.co_name != "<lambda>" else "lambda"
            if code.co_name == "<lambda>":
                b = a
            row = {"depth": len(stack), "kind": "function", "name": label, "lines": (a, b),
                   "in": ", ".join(shown), "out": "?"}
            rows.append(row)
            stack.append(row)
        elif event == "return":
            stack.pop()["out"] = _describe(arg)

    handles = []
    for m in model.modules():
        handles.append(m.register_forward_pre_hook(pre_hook))
        handles.append(m.register_forward_hook(post_hook))
    old = sys.getprofile()
    try:
        with torch.no_grad():
            sys.setprofile(profiler)
            try:
                model(src, tgt_in)
            finally:
                sys.setprofile(old)
    finally:
        for h in handles:
            h.remove()
    assert not stack, "unbalanced trace"
    return rows


def format_trace(rows) -> str:
    o = [f"{'#':>2}  {'lines':<8} {'L':<2} call (indented by depth)  ::  input shapes -> output shapes"]
    for i, r in enumerate(rows, start=1):
        a, b = r["lines"]
        span = f"{a}" if a == b else f"{a}-{b}"
        mark = "" if r["kind"] == "module" else "()"
        o.append(f"{i:>2}  {span:<8} {owner_of(SRC, a):<2} {'  ' * r['depth']}{r['name']}{mark}"
                 f"  ::  {r['in']} -> {r['out']}")
    n_mod = sum(r["kind"] == "module" for r in rows)
    o.append(f"{len(rows)} calls: {n_mod} module calls (seen by hooks) + "
             f"{len(rows) - n_mod} plain function calls (seen by the profiler)")
    return "\n".join(o)


def item_trace() -> str:
    model = common.tiny_model()
    src, tgt_in, _ = common.tiny_batch()
    return format_trace(trace_forward(model, src, tgt_in))


# --------------------------------------------------------------------------- flow / ledger
LEDGER_NAMES = ["src_mask", "tgt_mask", "src_embedded", "memory", "q_split", "self_attn_weights",
                "cross_attn_weights", "decoder_out", "logits"]


def ledger(model, src, tgt_in):
    """The named tensors of one forward pass: list of (name, how, lines, letters, tensor)."""
    import torch
    import transformer as tr
    cfg = model.cfg
    with torch.no_grad():
        src_mask = tr.make_pad_mask(src, cfg.pad_idx)
        tgt_mask = tr.make_tgt_mask(tgt_in, cfg.pad_idx)
        src_emb = model.src_embed(src)
        src_x = model.pos_enc(src_emb)
        enc_attn = model.encoder.layers[0].self_attn
        q = enc_attn._split(enc_attn.w_q(src_x))
        memory = model.encode(src, src_mask)
        enc_w = enc_attn.attn
        tgt_emb = model.tgt_embed(tgt_in)
        tgt_x = model.pos_enc(tgt_emb)
        dec = model.decode(tgt_in, memory, src_mask, tgt_mask)
        self_w = model.decoder.layers[0].self_attn.attn
        cross_w = model.decoder.layers[0].cross_attn.attn
        logits = model.generator(dec)
        assert torch.equal(logits, model(src, tgt_in))
    return [
        ("src", "the batch of source token ids", None, "B, S", src),
        ("tgt_in", "the target ids, shifted right", None, "B, T", tgt_in),
        ("src_mask", "make_pad_mask(src)", (249, 251), "B, 1, 1, S", src_mask),
        ("tgt_mask", "make_tgt_mask(tgt_in)", (260, 262), "B, 1, T, T", tgt_mask),
        ("src_embedded", "src_embed(src): look up, times sqrt(D)", (220, 222), "B, S, D", src_emb),
        ("src_positioned", "pos_enc(...): add the position pattern", (242, 243), "B, S, D", src_x),
        ("q_split", "encoder self-attention: w_q, then _split", (95, 101), "B, H, S, Dk", q),
        ("enc_attn_weights", "encoder self-attention weights", (56, 69), "B, H, S, S", enc_w),
        ("memory", "encoder(...): the encoder's output", (300, 301), "B, S, D", memory),
        ("tgt_embedded", "tgt_embed(tgt_in)", (220, 222), "B, T, D", tgt_emb),
        ("tgt_positioned", "pos_enc(...)", (242, 243), "B, T, D", tgt_x),
        ("self_attn_weights", "decoder masked self-attention weights", (56, 69), "B, H, T, T", self_w),
        ("cross_attn_weights", "decoder cross-attention weights", (56, 69), "B, H, T, S", cross_w),
        ("decoder_out", "decoder(...): the decoder's output", (303, 304), "B, T, D", dec),
        ("logits", "generator(...): one score per token id", (312, 312), "B, T, V", logits),
    ]


def item_flow() -> str:
    model = common.tiny_model()
    src, tgt_in, _ = common.tiny_batch()
    L = letter_values(src, tgt_in, model.cfg)
    o = [f"{'name':<19} {'letters':<14} {'numbers':<13} {'lines':<8} how it is made"]
    for name, how, lines, letters, t in ledger(model, src, tgt_in):
        want = tuple(L[p] if p in L else int(p) for p in letters.split(", "))
        assert want == tuple(t.shape), (name, want, tuple(t.shape))
        span = "-" if lines is None else (f"{lines[0]}-{lines[1]}" if lines[0] != lines[1] else f"{lines[0]}")
        o.append(f"{name:<19} {'(' + letters + ')':<14} {shp(t):<13} {span:<8} {how}")
    o.append("every row: the letters, with " + ", ".join(f"{k}={v}" for k, v in L.items())
             + ", equal the tensor's real shape (asserted).")
    return "\n".join(o)


def item_diagram() -> str:
    model = common.tiny_model()
    src, tgt_in, _ = common.tiny_batch()
    sh = {name: f"({letters}) = {shp(t)}" for name, _, _, letters, t in ledger(model, src, tgt_in)}
    left = [
        f"src {sh['src']}",
        "  |  src_embed, lines 214-222",
        "  v",
        f"{sh['src_embedded']}",
        "  |  pos_enc, lines 225-243",
        "  v",
        f"{sh['src_positioned']}",
        "  |  encoder, lines 149-173",
        "  |    mask: src_mask " + sh["src_mask"],
        "  v",
        f"memory {sh['memory']}  ------>",
        "", "", "", "", "",
    ]
    right = [
        f"tgt_in {sh['tgt_in']}",
        "  |  tgt_embed, lines 214-222",
        "  v",
        f"{sh['tgt_embedded']}",
        "  |  pos_enc, lines 225-243",
        "  v",
        f"{sh['tgt_positioned']}",
        "  |  decoder, lines 179-208",
        "  |    mask: tgt_mask " + sh["tgt_mask"],
        "  |    mask: src_mask " + sh["src_mask"],
        "  |    reads memory " + sh["memory"],
        "  v",
        f"{sh['decoder_out']}",
        "  |  generator, line 279",
        "  v",
        f"logits {sh['logits']}",
    ]
    o = [f"{"ENCODER SIDE":<52}DECODER SIDE"]
    o += [f"{a:<52}{b}".rstrip() for a, b in zip(left, right)]
    return "\n".join(o)


# --------------------------------------------------------------------------- experiment
def count_calls(n_layers: int, seed: int) -> tuple[int, int]:
    import torch
    from transformer import Transformer
    cfg = common.tiny_config()
    cfg.n_layers = n_layers
    torch.manual_seed(seed)
    model = Transformer(cfg).eval()
    src, tgt_in, _ = common.tiny_batch()
    rows = trace_forward(model, src, tgt_in)
    n_mod = sum(r["kind"] == "module" for r in rows)
    return n_mod, len(rows) - n_mod


def item_experiment() -> str:
    o = [f"{'n_layers':>8} {'seed':>4} {'module calls':>12} {'function calls':>14} {'total':>6}"]
    totals = {}
    for n in (1, 2, 3):
        for seed in (0, 1, 2):
            m, f = count_calls(n, seed)
            totals.setdefault(n, set()).add((m, f))
            o.append(f"{n:>8} {seed:>4} {m:>12} {f:>14} {m + f:>6}")
    spread = max(len(v) for v in totals.values()) - 1
    one = {n: next(iter(v)) for n, v in totals.items()}
    o.append(f"range across seeds, at every n_layers: {spread} calls")
    o.append(f"one more layer adds {one[2][0] - one[1][0]} module calls and "
             f"{one[2][1] - one[1][1]} function calls (1 -> 2), "
             f"{one[3][0] - one[2][0]} and {one[3][1] - one[2][1]} (2 -> 3)")
    per = sum(one[2]) - sum(one[1])
    fixed = sum(one[1]) - per
    o.append(f"total = {fixed} + {per} x n_layers gives "
             + ", ".join(str(fixed + per * n) for n in (1, 2, 3))
             + f"; measured {', '.join(str(sum(one[n])) for n in (1, 2, 3))}")
    return "\n".join(o)


# --------------------------------------------------------------------------- figure
@common.default_figure_style
def draw_figure(out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    model = common.tiny_model()
    src, tgt_in, _ = common.tiny_batch()
    shapes = {name: (letters, shp(t)) for name, _, _, letters, t in ledger(model, src, tgt_in)}
    fig, ax = plt.subplots(figsize=(9.0, 6.4), dpi=110)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    def box(x, y, text, color):
        ax.add_patch(FancyBboxPatch((x - 1.55, y - 0.38), 3.1, 0.76, boxstyle="round,pad=0.05",
                                    fc=color, ec="black", lw=1.0))
        ax.text(x, y, text, ha="center", va="center", fontsize=8.5)

    def arrow(x0, y0, x1, y1, key, dx=0.12, ha="left"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.1))
        if key:
            letters, nums = shapes[key]
            ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2, f"({letters}) = {nums}", fontsize=7.5,
                    ha=ha, va="center", color="#333333")

    ex, dx_ = 2.6, 7.2
    box(ex, 0.6, "src token ids", "#f2f2f2")
    box(ex, 2.2, "src_embed  (lines 214-222)\nlook up, times sqrt(D)", "#dbe9f6")
    box(ex, 3.8, "pos_enc  (lines 225-243)\nadd the position pattern", "#dbe9f6")
    box(ex, 5.6, "encoder  (lines 149-173)\nself-attention + feed-forward", "#dbe9f6")
    arrow(ex, 0.98, ex, 1.82, "src")
    arrow(ex, 2.58, ex, 3.42, "src_embedded")
    arrow(ex, 4.18, ex, 5.22, "src_positioned")
    box(dx_, 0.6, "tgt_in token ids (shifted right)", "#f2f2f2")
    box(dx_, 2.2, "tgt_embed  (lines 214-222)", "#fde9d0")
    box(dx_, 3.8, "pos_enc  (lines 225-243)", "#fde9d0")
    box(dx_, 5.6, "decoder  (lines 179-208)\nmasked self-attn, cross-attn, FFN", "#fde9d0")
    box(dx_, 7.4, "generator  (line 279)\nLinear D -> V", "#fde9d0")
    box(dx_, 9.2, "logits", "#f2f2f2")
    arrow(dx_, 0.98, dx_, 1.82, "tgt_in")
    arrow(dx_, 2.58, dx_, 3.42, "tgt_embedded")
    arrow(dx_, 4.18, dx_, 5.22, "tgt_positioned")
    arrow(dx_, 5.98, dx_, 7.02, "decoder_out")
    arrow(dx_, 7.78, dx_, 8.82, "logits")
    ax.annotate("", xy=(dx_ - 1.6, 5.6), xytext=(ex + 1.6, 5.6), arrowprops=dict(arrowstyle="->", lw=1.1))
    letters, nums = shapes["memory"]
    ax.text((ex + dx_) / 2, 6.35, f"memory\n({letters}) = {nums}", fontsize=7.5, ha="center",
            va="center", color="#333333")
    ax.plot([(ex + dx_) / 2, (ex + dx_) / 2], [5.68, 6.05], color="gray", lw=0.6)
    ax.text(ex, 7.3, "masks (lines 249-262)\n"
            f"src_mask ({shapes['src_mask'][0]}) = {shapes['src_mask'][1]}\n"
            f"tgt_mask ({shapes['tgt_mask'][0]}) = {shapes['tgt_mask'][1]}",
            fontsize=8, ha="center", va="center",
            bbox=dict(boxstyle="round", fc="#eeeeee", ec="gray"))
    ax.set_title("One forward pass of the tiny model: every arrow carries a shape", fontsize=10)
    fig.savefig(out, bbox_inches="tight", metadata={"Software": None, "Creation Time": None})
    plt.close(fig)


# --------------------------------------------------------------------------- reader's ledger
def _refuse_runs(path: Path) -> None:
    resolved = path.resolve()
    if (ROOT / "runs").resolve() in resolved.parents or resolved == (ROOT / "runs").resolve():
        raise SystemExit(f"refusing to write under runs/ (author evidence): {path}")


def check_ledger(path: Path) -> tuple[bool, str]:
    """Check a reader's shape ledger for a batch of the reader's own.

    File format, one `name: numbers` per line (`#` starts a comment):
        src: 3 5 4 6 0            <- your source token ids (one sentence)
        tgt_in: 1 6               <- your decoder input, starting with 1 (<bos>)
        src_mask: 1 1 1 5         <- then the SHAPE you predict for each named tensor
        ...
    Use nonempty sequences of at most cfg.max_len tokens and bare integer shapes.
    Your S must not be 4, your T must not be 3 or 4, and S must differ from T.
    """
    import torch
    if not path.exists():
        return False, f"FAIL: {path} does not exist"
    entries: dict[str, list[int]] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        if ":" not in line:
            return False, f"FAIL: cannot read line {raw!r} (want `name: numbers`)"
        name, _, rest = line.partition(":")
        try:
            entries[name.strip()] = [int(tok) for tok in rest.replace(",", " ").split()]
        except ValueError:
            return False, f"FAIL: {name.strip()} must be whole numbers, got {rest.strip()!r}"
    out = []
    for need in ("src", "tgt_in"):
        if need not in entries or not entries[need]:
            return False, f"FAIL: the ledger needs a `{need}:` line with token ids"
    src_ids, tgt_ids = entries["src"], entries["tgt_in"]
    cfg = common.tiny_config()
    if any(not 0 <= t < cfg.src_vocab for t in src_ids + tgt_ids):
        return False, f"FAIL: token ids must be between 0 and {cfg.src_vocab - 1}"
    if tgt_ids[0] != 1:
        return False, "FAIL: tgt_in must start with 1, the <bos> token"
    S, T = len(src_ids), len(tgt_ids)
    if S == 4 or T == 3:
        return False, (f"FAIL: S = {S}, T = {T}. Use your own batch: S must not be 4 and T must not "
                       "be 3 (those are the lesson's numbers).")
    if S == T:
        return False, "FAIL: choose S different from T, so that (T, S) and (S, T) cannot be confused"
    if T == cfg.d_model:
        return False, f"FAIL: choose T different from D = {cfg.d_model}, so target and feature axes differ"
    if max(S, T) > cfg.max_len:
        return False, f"FAIL: at most {cfg.max_len} positions"
    model = common.tiny_model()
    src, tgt_in = torch.tensor([src_ids]), torch.tensor([tgt_ids])
    actual = {name: list(t.shape) for name, _, _, _, t in ledger(model, src, tgt_in)}
    ok = True
    for name in LEDGER_NAMES:
        if name not in entries:
            ok = False
            out.append(f"FAIL  {name}: missing")
        elif entries[name] != actual[name]:
            ok = False
            out.append(f"FAIL  {name}: you wrote {tuple(entries[name])}; "
                       f"it has {len(actual[name])} axes — trace it again")
        else:
            out.append(f"ok    {name}: {tuple(actual[name])}")
    out.append(("PASS" if ok else "FAIL") + f": shape ledger for S = {S}, T = {T}")
    return ok, "\n".join(out)


# --------------------------------------------------------------------------- CLI
ITEMS = {
    "docstring": item_docstring, "imports": item_imports, "mistakes": item_mistakes,
    "uses": item_uses, "removal": item_removal, "letters": item_letters, "aloud": item_aloud,
    "follow": item_follow, "ownership": item_ownership, "trace": item_trace, "flow": item_flow,
    "diagram": item_diagram,
    "experiment": item_experiment,
}


def render(item: str) -> str:
    return ITEMS[item]()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("item", choices=list(ITEMS) + ["all", "figure", "check-ledger"])
    ap.add_argument("path", nargs="?", help="for check-ledger: your ledger file")
    ap.add_argument("--out", help="for figure and experiment: where to write")
    a = ap.parse_args(argv)
    if a.item == "figure":
        if not a.out:
            ap.error("figure needs --out PATH.png")
        out = Path(a.out)
        _refuse_runs(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        draw_figure(out)
        print(f"wrote {a.out}")
        return 0
    if a.item == "check-ledger":
        if not a.path:
            ap.error("check-ledger needs the path of your ledger file")
        ok, text = check_ledger(Path(a.path))
        print(text)
        return 0 if ok else 1
    names = list(ITEMS) if a.item == "all" else [a.item]
    chunks = []
    for name in names:
        chunks.append((f"===== {name} =====\n" if a.item == "all" else "") + render(name))
    text = "\n\n".join(chunks)
    print(text)
    if a.out:
        if a.item != "experiment":
            ap.error("--out is for `figure` and `experiment`")
        out = Path(a.out)
        _refuse_runs(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
