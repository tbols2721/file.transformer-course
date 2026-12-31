"""Checker for the coding part of the entry diagnostic (tutorial/00b_diagnostic.md, part B).

You write ten small files from a blank terminal, one function (or two) each, in NumPy or
plain Python. This script imports each file in a fresh subprocess, runs the item's tests,
and prints one PASS/FAIL line per item plus a score out of 10.

    .venv/bin/python code/research/diagnostic_check.py --init work/diagnostic/2026-10-06
        # creates the ten stub files (never overwrites a file you already wrote)
    .venv/bin/python code/research/diagnostic_check.py work/diagnostic/2026-10-06
        # checks them, writes score.json next to them
    .venv/bin/python code/research/diagnostic_check.py --list
        # prints the ten contracts

What happens when you run the check, step by step:
1. For each item the parent process starts `python diagnostic_check.py --_one ITEM FILE`:
   a new interpreter, so a crash, an infinite loop (10 s timeout) or a stray global in one
   file cannot affect another item.
2. The child loads your file with importlib (it is executed once, top to bottom, like
   `import`), looks up the required function names, and runs the item's assertions.
3. The child prints a one-line JSON verdict; the parent collects the ten verdicts, prints the
   table, and saves `score.json` (date, per-item verdicts, total) for your log.

`--self-test` writes the hidden reference solutions to a temporary directory and checks them
(the test suite uses it to prove the checker accepts correct code and rejects wrong code).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import numpy as np

ITEMS: list[dict] = [
    {
        "id": "c01", "file": "c01_char_vocab.py", "chapter": "Ch 4 §4.3–4.4; Ch 19 (CharTokenizer)",
        "contract": "char_vocab(text) -> (stoi, itos): stoi maps each distinct character to an int "
        "0..V-1 in sorted character order; itos is the inverse list. encode(text, stoi) -> list[int]; "
        "decode(ids, itos) -> str.",
        "stub": "def char_vocab(text):\n    raise NotImplementedError\n\n\ndef encode(text, stoi):\n"
        "    raise NotImplementedError\n\n\ndef decode(ids, itos):\n    raise NotImplementedError\n",
    },
    {
        "id": "c02", "file": "c02_softmax.py", "chapter": "Ch 2 §2.9; Ch 8 §8.3",
        "contract": "softmax(x) over the LAST axis of a NumPy array of any shape; must not overflow "
        "for scores like 1000.",
        "stub": "import numpy as np\n\n\ndef softmax(x):\n    raise NotImplementedError\n",
    },
    {
        "id": "c03", "file": "c03_causal_mask.py", "chapter": "Ch 6 (masks); Ch 9 step 8",
        "contract": "causal_mask(T) -> boolean array (T, T); True where query i may attend to key j "
        "(j <= i).",
        "stub": "import numpy as np\n\n\ndef causal_mask(T):\n    raise NotImplementedError\n",
    },
    {
        "id": "c04", "file": "c04_attention.py", "chapter": "Ch 6; Ch 9 step 1; paper Eq. 1",
        "contract": "attention(Q, K, V, mask=None) -> (out, weights). Q (..., Tq, d_k), K (..., Tk, d_k), "
        "V (..., Tk, d_v); weights = softmax(Q K^T / sqrt(d_k)) with mask==False positions given "
        "weight exactly 0; out = weights @ V.",
        "stub": "import numpy as np\n\n\ndef attention(Q, K, V, mask=None):\n    raise NotImplementedError\n",
    },
    {
        "id": "c05", "file": "c05_heads.py", "chapter": "Ch 8 §8.8; Ch 9 step 2",
        "contract": "split_heads(x, h): (B, T, D) -> (B, h, T, D//h), head i holding features "
        "i*D//h ... (i+1)*D//h - 1; merge_heads(y): exact inverse.",
        "stub": "import numpy as np\n\n\ndef split_heads(x, h):\n    raise NotImplementedError\n\n\n"
        "def merge_heads(y):\n    raise NotImplementedError\n",
    },
    {
        "id": "c06", "file": "c06_layer_norm.py", "chapter": "Ch 3 (LayerNorm); Ch 15 §15.5",
        "contract": "layer_norm(x, gamma, beta, eps=1e-5): normalize over the last axis with the "
        "biased variance, then scale by gamma and shift by beta.",
        "stub": "import numpy as np\n\n\ndef layer_norm(x, gamma, beta, eps=1e-5):\n    raise NotImplementedError\n",
    },
    {
        "id": "c07", "file": "c07_positional_encoding.py", "chapter": "Ch 7; Ch 8 §8.7; paper §3.5",
        "contract": "positional_encoding(T, d) -> (T, d) array; PE[p, 2i] = sin(p / 10000**(2i/d)), "
        "PE[p, 2i+1] = cos(p / 10000**(2i/d)); d is even.",
        "stub": "import numpy as np\n\n\ndef positional_encoding(T, d):\n    raise NotImplementedError\n",
    },
    {
        "id": "c08", "file": "c08_cross_entropy.py", "chapter": "Ch 2 §2.12; Ch 8 §8.4",
        "contract": "cross_entropy(logits, targets) -> mean over the batch of -log softmax(logits)[target] "
        "(logits (B, V), targets int (B,)); cross_entropy_grad(logits, targets) -> d loss / d logits, (B, V).",
        "stub": "import numpy as np\n\n\ndef cross_entropy(logits, targets):\n    raise NotImplementedError\n\n\n"
        "def cross_entropy_grad(logits, targets):\n    raise NotImplementedError\n",
    },
    {
        "id": "c09", "file": "c09_numerical_grad.py", "chapter": "Ch 15 §15.10; Ch 3",
        "contract": "numerical_grad(f, x, eps=1e-6) -> array shaped like x; central differences of the "
        "scalar function f at x (x is a float64 array; do not leave x modified).",
        "stub": "import numpy as np\n\n\ndef numerical_grad(f, x, eps=1e-6):\n    raise NotImplementedError\n",
    },
    {
        "id": "c10", "file": "c10_adam.py", "chapter": "Ch 10 §10.4; Ch 18 §18.3",
        "contract": "adam_step(param, grad, m, v, t, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8) -> "
        "(param, m, v): one Adam update with bias correction; t counts updates starting at 1; "
        "return new arrays.",
        "stub": "import numpy as np\n\n\ndef adam_step(param, grad, m, v, t, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):\n"
        "    raise NotImplementedError\n",
    },
]

# Reference solutions: used only by --self-test (and the test suite). Try the items first.
_REFERENCE = {
    "c01": """
def char_vocab(text):
    itos = sorted(set(text))
    return {c: i for i, c in enumerate(itos)}, itos
def encode(text, stoi):
    return [stoi[c] for c in text]
def decode(ids, itos):
    return "".join(itos[i] for i in ids)
""",
    "c02": """
import numpy as np
def softmax(x):
    z = np.exp(x - x.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)
""",
    "c03": """
import numpy as np
def causal_mask(T):
    return np.tril(np.ones((T, T), dtype=bool))
""",
    "c04": """
import numpy as np
def attention(Q, K, V, mask=None):
    s = Q @ np.swapaxes(K, -1, -2) / np.sqrt(Q.shape[-1])
    if mask is not None:
        s = np.where(mask, s, -np.inf)
    s = s - s.max(axis=-1, keepdims=True)
    w = np.exp(s)
    w = w / w.sum(axis=-1, keepdims=True)
    return w @ V, w
""",
    "c05": """
import numpy as np
def split_heads(x, h):
    B, T, D = x.shape
    return x.reshape(B, T, h, D // h).transpose(0, 2, 1, 3)
def merge_heads(y):
    B, h, T, dk = y.shape
    return y.transpose(0, 2, 1, 3).reshape(B, T, h * dk)
""",
    "c06": """
import numpy as np
def layer_norm(x, gamma, beta, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta
""",
    "c07": """
import numpy as np
def positional_encoding(T, d):
    pos = np.arange(T)[:, None]
    i = np.arange(0, d, 2)[None, :]
    ang = pos / 10000 ** (i / d)
    pe = np.zeros((T, d))
    pe[:, 0::2] = np.sin(ang)
    pe[:, 1::2] = np.cos(ang)
    return pe
""",
    "c08": """
import numpy as np
def _logsoftmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))
def cross_entropy(logits, targets):
    lp = _logsoftmax(logits)
    return -lp[np.arange(len(targets)), targets].mean()
def cross_entropy_grad(logits, targets):
    p = np.exp(_logsoftmax(logits))
    p[np.arange(len(targets)), targets] -= 1
    return p / len(targets)
""",
    "c09": """
import numpy as np
def numerical_grad(f, x, eps=1e-6):
    g = np.zeros_like(x, dtype=float)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps; fp = f(x)
        x[i] = old - eps; fm = f(x)
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g
""",
    "c10": """
import numpy as np
def adam_step(param, grad, m, v, t, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
    m = beta1 * m + (1 - beta1) * grad
    v = beta2 * v + (1 - beta2) * grad * grad
    mh = m / (1 - beta1 ** t)
    vh = v / (1 - beta2 ** t)
    return param - lr * mh / (np.sqrt(vh) + eps), m, v
""",
}


# ----------------------------------------------------------------------------- tests
def _close(a, b, tol=1e-8):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape, f"shape {a.shape}, expected {b.shape}"
    err = float(np.max(np.abs(a - b))) if a.size else 0.0
    assert err <= tol, f"max abs error {err:.3g} > {tol:g}"


def _ref(item_id: str):
    ns: dict = {}
    exec(textwrap.dedent(_REFERENCE[item_id]), ns)
    return ns


def t_c01(m):
    stoi, itos = m.char_vocab("hello world")
    assert list(itos) == sorted(set("hello world")), "itos must list the distinct characters in sorted order"
    assert all(stoi[c] == i for i, c in enumerate(itos)), "stoi must invert itos"
    ids = m.encode("low", stoi)
    assert list(ids) == [stoi["l"], stoi["o"], stoi["w"]], "encode maps each character through stoi"
    assert m.decode(m.encode("hello world", stoi), itos) == "hello world", "decode(encode(s)) must return s"


def t_c02(m):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 4, 5))
    y = m.softmax(x)
    _close(y.sum(-1), np.ones((3, 4)), 1e-12)
    _close(y, _ref("c02")["softmax"](x), 1e-12)
    _close(m.softmax(x + 7.0), y, 1e-12)  # shift invariance
    big = m.softmax(np.array([1000.0, 1000.0 + math.log(3)]))
    assert np.all(np.isfinite(big)), "overflow: subtract the row maximum before exp"
    _close(big, [0.25, 0.75], 1e-12)


def t_c03(m):
    mk = np.asarray(m.causal_mask(4))
    assert mk.dtype == bool, f"dtype {mk.dtype}, expected bool"
    _close(mk.astype(int), np.tril(np.ones((4, 4))).astype(int), 0)


def t_c04(m):
    rng = np.random.default_rng(1)
    Q, K, V = rng.normal(size=(2, 3, 4)), rng.normal(size=(2, 5, 4)), rng.normal(size=(2, 5, 6))
    out, w = m.attention(Q, K, V)
    assert np.shape(out) == (2, 3, 6) and np.shape(w) == (2, 3, 5), f"shapes {np.shape(out)}, {np.shape(w)}"
    ro, rw = _ref("c04")["attention"](Q, K, V)
    _close(w, rw, 1e-12)
    _close(out, ro, 1e-12)
    T = 4
    Qs, Ks, Vs = rng.normal(size=(1, T, 4)), rng.normal(size=(1, T, 4)), rng.normal(size=(1, T, 4))
    mask = np.tril(np.ones((T, T), dtype=bool))
    out2, w2 = m.attention(Qs, Ks, Vs, mask)
    assert np.all(np.asarray(w2)[0][~mask] == 0.0), "masked weights must be exactly 0"
    _close(out2, _ref("c04")["attention"](Qs, Ks, Vs, mask)[0], 1e-12)


def t_c05(m):
    x = np.arange(2 * 3 * 8, dtype=float).reshape(2, 3, 8)
    y = m.split_heads(x, 4)
    assert np.shape(y) == (2, 4, 3, 2), f"shape {np.shape(y)}, expected (2, 4, 3, 2)"
    _close(y[:, 1], x[:, :, 2:4], 0)
    _close(m.merge_heads(y), x, 0)


def t_c06(m):
    rng = np.random.default_rng(2)
    x = rng.normal(3.0, 5.0, size=(4, 16))
    y = m.layer_norm(x, np.ones(16), np.zeros(16))
    _close(y.mean(-1), np.zeros(4), 1e-10)
    _close(y.var(-1), np.ones(4), 1e-3)
    g, b = rng.normal(size=16), rng.normal(size=16)
    _close(m.layer_norm(x, g, b), _ref("c06")["layer_norm"](x, g, b), 1e-10)


def t_c07(m):
    pe = np.asarray(m.positional_encoding(50, 16))
    assert pe.shape == (50, 16), f"shape {pe.shape}"
    _close(pe[0], np.tile([0.0, 1.0], 8), 1e-12)
    _close(pe, _ref("c07")["positional_encoding"](50, 16), 1e-12)


def t_c08(m):
    rng = np.random.default_rng(3)
    z, t = rng.normal(size=(5, 7)), np.array([0, 3, 6, 2, 2])
    _close(m.cross_entropy(z, t), _ref("c08")["cross_entropy"](z, t), 1e-12)
    _close(m.cross_entropy(np.log(np.array([[0.7, 0.2, 0.1]])), np.array([0])), -math.log(0.7), 1e-12)
    g = m.cross_entropy_grad(z, t)
    _close(g, _ref("c08")["cross_entropy_grad"](z, t.copy()), 1e-12)
    _close(np.asarray(g).sum(-1), np.zeros(5), 1e-12)


def t_c09(m):
    x = np.array([[1.0, -2.0], [0.5, 3.0]])
    keep = x.copy()
    g = m.numerical_grad(lambda a: float(np.sum(a ** 3)), x)
    _close(g, 3 * keep ** 2, 1e-5)
    _close(x, keep, 0)


def t_c10(m):
    p, mm, vv = m.adam_step(np.array([1.0]), np.array([2.0]), np.zeros(1), np.zeros(1), 1)
    _close(mm, [0.2], 1e-15)
    _close(vv, [0.004], 1e-15)
    _close(p, [1.0 - 0.001], 1e-9)  # first step moves by ~lr (bias correction)
    rng = np.random.default_rng(4)
    ref = _ref("c10")["adam_step"]
    a = b = rng.normal(size=6)
    ma = mb = va = vb = np.zeros(6)
    for t in range(1, 6):
        gr = rng.normal(size=6)
        a, ma, va = m.adam_step(a, gr, ma, va, t, lr=0.01)
        b, mb, vb = ref(b, gr, mb, vb, t, lr=0.01)
    _close(a, b, 1e-12)


TESTS = {f"c{i:02d}": globals()[f"t_c{i:02d}"] for i in range(1, 11)}


# ----------------------------------------------------------------------------- runner
def _run_one(item_id: str, path: Path) -> dict:
    try:
        spec = importlib.util.spec_from_file_location(f"diag_{item_id}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        TESTS[item_id](mod)
        return {"id": item_id, "status": "PASS", "detail": ""}
    except NotImplementedError:
        return {"id": item_id, "status": "TODO", "detail": "still the stub"}
    except AssertionError as e:
        return {"id": item_id, "status": "FAIL", "detail": str(e) or "assertion failed"}
    except Exception as e:  # noqa: BLE001 - report any error in the learner's file
        return {"id": item_id, "status": "ERROR", "detail": f"{type(e).__name__}: {e}"}


def check_dir(d: Path, timeout: float = 10.0) -> list[dict]:
    results = []
    for it in ITEMS:
        f = d / it["file"]
        if not f.exists():
            results.append({"id": it["id"], "status": "MISSING", "detail": f"no {it['file']}"})
            continue
        try:
            cp = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--_one", it["id"], str(f)],
                capture_output=True, text=True, timeout=timeout,
            )
            line = cp.stdout.strip().splitlines()[-1] if cp.stdout.strip() else ""
            results.append(json.loads(line) if line.startswith("{") else
                           {"id": it["id"], "status": "ERROR", "detail": cp.stderr.strip()[-200:]})
        except subprocess.TimeoutExpired:
            results.append({"id": it["id"], "status": "ERROR", "detail": f"timeout after {timeout:g} s"})
    return results


def report(results: list[dict], d: Path | None = None) -> int:
    score = sum(r["status"] == "PASS" for r in results)
    for r, it in zip(results, ITEMS):
        print(f"{r['status']:7s} {it['id']} {it['file']:28s} {r['detail'][:90]}")
    print(f"score {score}/10")
    if d is not None:
        (d / "score.json").write_text(json.dumps(
            {"date": _dt.date.today().isoformat(), "score": score, "items": results}, indent=1))
    return score


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check the 00b diagnostic coding items.")
    ap.add_argument("dir", nargs="?", type=Path, help="directory holding c01_*.py ... c10_*.py")
    ap.add_argument("--init", type=Path, help="create stub files in this directory (no overwrite)")
    ap.add_argument("--list", action="store_true", help="print the ten contracts")
    ap.add_argument("--self-test", action="store_true", help="check the reference solutions")
    ap.add_argument("--_one", nargs=2, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a._one:
        print(json.dumps(_run_one(a._one[0], Path(a._one[1]))))
        return 0
    if a.list:
        for it in ITEMS:
            print(f"{it['id']}  {it['file']}  [{it['chapter']}]\n     {it['contract']}")
        return 0
    if a.init:
        a.init.mkdir(parents=True, exist_ok=True)
        for it in ITEMS:
            f = a.init / it["file"]
            if f.exists():
                print(f"kept    {f}")
                continue
            doc = textwrap.fill(it["contract"], 88, initial_indent="# ", subsequent_indent="# ")
            f.write_text(f"# {it['id']}  ({it['chapter']})\n{doc}\n\n{it['stub']}")
            print(f"created {f}")
        return 0
    if a.self_test:
        with tempfile.TemporaryDirectory() as tmp:
            for it in ITEMS:
                (Path(tmp) / it["file"]).write_text(textwrap.dedent(_REFERENCE[it["id"]]))
            return 0 if report(check_dir(Path(tmp))) == 10 else 1
    if a.dir is None:
        ap.error("give the directory with your files, or --init DIR / --list / --self-test")
    report(check_dir(a.dir), a.dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
