#!/usr/bin/env python3
"""NN 4A: pre-training a language model, one idea at a time.

Companion script for tutorial/00_nn_foundations_4a_pretraining_one_idea_at_a_time.md.

EXAMPLES holds the exact Python snippets printed in the lesson, one per unit. The
CLI runs a snippet in a fresh namespace and prints exactly what the lesson pastes.
The typed functions below compute the same quantities a second way, so the tests
can cross-check every quoted number. The model, tokenizer, batch sampler and text
generator are Chapter 19's (code/lab_gpt/my_gpt.py and train_gpt.py); they are
imported, not copied. Importing this module writes nothing to disk and does not
import torch.

Usage (from the repository root):
    OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --unit pairs
    OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --unit all
    OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --experiment --seeds 0 1 2 3 4
    OMP_NUM_THREADS=4 .venv/bin/python -B code/nn/pretrain_steps.py --figures DIR   # author only
"""
from __future__ import annotations

import argparse
import contextlib
import io
import math
from pathlib import Path
import sys
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
LAB_GPT = ROOT / "code" / "lab_gpt"

#: The ten-character text of units 1 to 8.
TEXT = "hello hell"

#: The 987-character corpus of units 9, 11 and 13 and of the experiment.
CORPUS = (
    "a language model reads text one piece at a time. at each place it guesses the next piece. "
    "then it looks at the piece that really came next. if the guess gave that piece a low chance, "
    "the loss is high. if the guess gave it a high chance, the loss is low. training changes the "
    "weights a little so the loss goes down. this happens again and again on many windows of text. "
    "nobody tells the model the rules of spelling or grammar. the text is the only teacher. "
    "after many steps the model writes text that looks like the text it read. "
    "a small model on a small text learns letters, then short words, then common pairs of words. "
    "a large model on a very large text learns facts, styles and ways to reason, because those help "
    "it guess the next piece. the goal never changes. only the amount of text and the size of the "
    "model change. we hold some text back and never train on it. the loss on that held back text "
    "tells us if the model learned the language or only learned the training text by heart."
)

# Settings shared by units 9, 11, 13 and the experiment.
D_MODEL, N_LAYERS, N_HEADS, N_KV_HEADS, D_FF, MAX_SEQ_LEN = 64, 2, 4, 2, 128, 32
BLOCK, BATCH, STEPS, LEARNING_RATE, VAL_FRACTION = 16, 16, 400, 3e-3, 0.2
EVAL_STEPS = (0, 25, 50, 100, 200, 300, 400)
#: Rounding in the training runs depends on the thread count, so it is fixed.
THREADS = 4

# ---------------------------------------------------------------------------
# The lesson's snippets. Each string is printed verbatim in the lesson.
# ---------------------------------------------------------------------------

EXAMPLES: dict[str, str] = {
    "next-token": """text = "hello hell"
print("length:", len(text))
for i in range(len(text) - 1):
    print(i, repr(text[i]), "->", repr(text[i + 1]))
after_l = []
for i in range(len(text) - 1):
    if text[i] == "l":
        after_l.append(text[i + 1])
print("after 'l':", after_l)
print("'l' follows 'l':", after_l.count("l"), "times out of", len(after_l))
print("'o' follows 'l':", after_l.count("o"), "times out of", len(after_l))""",

    "vocabulary": """text = "hello hell"
chars = []
for ch in text:
    if ch not in chars:
        chars.append(ch)
print("first appearance:", chars)
chars = sorted(chars)
print("sorted:", chars)
print("same as sorted(set(text))?", chars == sorted(set(text)))
V = len(chars)
print("V =", V)
stoi = {}
for i, ch in enumerate(chars):
    stoi[ch] = i
print("stoi:", stoi)
ids = []
for ch in text:
    ids.append(stoi[ch])
print("ids:", ids)
back = "".join(chars[i] for i in ids)
print("decoded:", repr(back))
print("round trip ok?", back == text)
try:
    stoi["z"]
except KeyError as error:
    print("KeyError:", error)
import sys
sys.path.insert(0, "code/lab_gpt")
from train_gpt import CharTokenizer
tok = CharTokenizer(sorted(set(text)))
print("Chapter 19 tokenizer agrees?", tok.encode(text) == ids and tok.decode(ids) == text)""",

    "pairs": """text = "hello hell"
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
data = [stoi[ch] for ch in text]
print("data:", data)
T = 4
start = 0
x = data[start:start + T]
y = data[start + 1:start + T + 1]
print("x:", x, repr(text[start:start + T]))
print("y:", y, repr(text[start + 1:start + T + 1]))
for t in range(T):
    context = x[:t + 1]
    target = y[t]
    seen = text[start:start + t + 1]
    print(f"position {t}: context {context} {seen!r} -> target {target} {chars[target]!r}")
print("x[1:] == y[:-1]?", x[1:] == y[:-1])""",

    "batch": """import sys
sys.path.insert(0, "code/lab_gpt")
import torch
from train_gpt import get_batch
text = "hello hell"
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
data = [stoi[ch] for ch in text]
N = len(data)
T = 4
B = 2
for start in range(N):
    x = data[start:start + T]
    y = data[start + 1:start + T + 1]
    verdict = "legal" if len(x) == T and len(y) == T else "NOT legal"
    print(start, x, y, verdict)
print("legal starts: 0 to", N - T - 1, "  how many:", N - T)
tensor = torch.tensor(data)
try:
    torch.stack([tensor[6:10], tensor[7:11]])
except RuntimeError as error:
    print("RuntimeError:", error)
g = torch.Generator().manual_seed(0)
starts = torch.randint(N - T, (B,), generator=g)
print("starts:", starts.tolist())
g = torch.Generator().manual_seed(0)
xb, yb = get_batch(tensor, block_size=T, batch_size=B, generator=g)
print("xb shape:", tuple(xb.shape), " yb shape:", tuple(yb.shape))
for b in range(B):
    row_x = "".join(chars[i] for i in xb[b].tolist())
    row_y = "".join(chars[i] for i in yb[b].tolist())
    print(f"row {b}: x {xb[b].tolist()} {row_x!r}   y {yb[b].tolist()} {row_y!r}")
print("targets to predict in this batch:", B * T)""",

    "bigram": """import math
import random
text = "hello hell"
chars = sorted(set(text))
counts = {}
for a in chars:
    counts[a] = {}
    for b in chars:
        counts[a][b] = 0
for i in range(len(text) - 1):
    counts[text[i]][text[i + 1]] += 1
print("counts (row = current character, column = next character)")
print("     " + "  ".join(repr(b) for b in chars))
for a in chars:
    print(repr(a), "  " + "    ".join(str(counts[a][b]) for b in chars))
probs = {}
for a in chars:
    row_total = sum(counts[a].values())
    probs[a] = {}
    for b in chars:
        probs[a][b] = counts[a][b] / row_total
print("P(next | 'l'):", {b: round(p, 4) for b, p in probs["l"].items() if p > 0})
total = 0.0
for i in range(len(text) - 1):
    p = probs[text[i]][text[i + 1]]
    surprise = math.log(1 / p)
    total += surprise
    print(f"{text[i]!r} -> {text[i + 1]!r}  p = {p:.4f}  ln(1/p) = {surprise:.4f}")
loss = total / (len(text) - 1)
print("bigram loss:", round(loss, 4), "nats per character")
random.seed(0)
out = "h"
for _ in range(14):
    row = probs[out[-1]]
    out += random.choices(chars, weights=[row[b] for b in chars])[0]
print("sample:", repr(out))""",

    "step-zero": """import math
import sys
sys.path.insert(0, "code/lab_gpt")
import torch
import torch.nn.functional as F
from my_gpt import GPT, GPTConfig
V = 5
print("uniform probability of each token:", 1 / V)
print("loss of the uniform guess:", round(-math.log(1 / V), 4), "  ln V:", round(math.log(V), 4))
for size in [5, 27, 104, 50257]:
    print(f"V = {size:>5}   ln V = {math.log(size):.4f}")
x = torch.tensor([[2, 1, 3, 3]])
y = torch.tensor([[1, 3, 3, 4]])
zero_logits = torch.zeros(1, 4, V)
print("all-zero logits:", round(F.cross_entropy(zero_logits.view(-1, V), y.view(-1)).item(), 4))
for seed in [0, 1, 2]:
    torch.manual_seed(seed)
    model = GPT(GPTConfig(vocab_size=V, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=32))
    loss = F.cross_entropy(model(x).view(-1, V), y.view(-1)).item()
    print(f"untrained GPT, seed {seed}: loss {loss:.4f}   loss - ln V = {loss - math.log(V):+.4f}")""",

    "cross-entropy": """import math
import torch
import torch.nn.functional as F
text = "hello hell"
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
V = len(chars)
table = [[0.0] * V for _ in range(V)]
for i in range(len(text) - 1):
    table[stoi[text[i]]][stoi[text[i + 1]]] = 2.0
print("scores after 'l':", table[stoi["l"]])
xb = [[stoi[ch] for ch in "hell"], [stoi[ch] for ch in " hel"]]
yb = [[stoi[ch] for ch in "ello"], [stoi[ch] for ch in "hell"]]
B, T = 2, 4
total = 0.0
for b in range(B):
    for t in range(T):
        scores = table[xb[b][t]]
        exps = [math.exp(s) for s in scores]
        p = exps[yb[b][t]] / sum(exps)
        loss = -math.log(p)
        total += loss
        print(f"b={b} t={t}  input {chars[xb[b][t]]!r}  target {chars[yb[b][t]]!r}  p = {p:.4f}  loss = {loss:.4f}")
print("sum:", round(total, 4), "  positions:", B * T, "  mean:", round(total / (B * T), 4))
logits = torch.tensor(table)[torch.tensor(xb)]
targets = torch.tensor(yb)
print("logits shape:", tuple(logits.shape), "  targets shape:", tuple(targets.shape))
print("F.cross_entropy:", round(F.cross_entropy(logits.view(B * T, V), targets.view(B * T)).item(), 4))""",

    "training-loop": """import math
import torch
import torch.nn.functional as F
text = "hello hell"
chars = sorted(set(text))
stoi = {ch: i for i, ch in enumerate(chars)}
V = len(chars)
data = torch.tensor([stoi[ch] for ch in text])
x = data[:-1]
y = data[1:]
h, e = stoi["h"], stoi["e"]
W = torch.zeros(V, V, requires_grad=True)
optimizer = torch.optim.SGD([W], lr=1.0)
logits = W[x]
loss = F.cross_entropy(logits, y)
print("loss before:", round(loss.item(), 4))
print("W[h][e] before:", W[h, e].item())
optimizer.zero_grad()
loss.backward()
print("gradient of W[h][e]:", round(W.grad[h, e].item(), 4))
optimizer.step()
print("W[h][e] after:", round(W[h, e].item(), 4))
print("loss after 1 step:", round(F.cross_entropy(W[x], y).item(), 4))
for step in range(2, 2001):
    logits = W[x]
    loss = F.cross_entropy(logits, y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step in (10, 100, 2000):
        print(f"step {step:>4}: loss {loss.item():.4f}   W[h][e] {W[h, e].item():.4f}")
floor = (2 * math.log(3 / 2) + math.log(3)) / 9
print("count-table loss from unit 5:", round(floor, 4))
W2 = torch.zeros(V, V, requires_grad=True)
for _ in range(2):
    F.cross_entropy(W2[x], y).backward()
print("two backward calls, no zero_grad:", round(W2.grad[h, e].item(), 4))""",

    "splits": """import contextlib
import sys
sys.path.insert(0, "code/lab_gpt")
sys.path.insert(0, "code/nn")
import torch
import torch.nn.functional as F
from my_gpt import GPT, GPTConfig
from train_gpt import CharTokenizer, split_data, get_batch, estimate_loss
from pretrain_steps import CORPUS
print(len(CORPUS), "characters. The first 49:", repr(CORPUS[:49]))
tok = CharTokenizer(sorted(set(CORPUS)))
V = tok.vocab_size
train, val = split_data(tok.encode(CORPUS), val_fraction=0.2)
print("V =", V, "  train:", len(train), "  val:", len(val))
print("val text starts:", repr(tok.decode(val[:40].tolist())))
torch.set_num_threads(4)
torch.manual_seed(0)
model = GPT(GPTConfig(vocab_size=V, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=32))
print("parameters:", model.num_params())
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
no_change = contextlib.nullcontext()
print("step  train  val    val - train")
for step in range(401):
    if step in (0, 25, 50, 100, 200, 300, 400):
        train_loss = estimate_loss(model, train, 16, 32, 8, no_change)
        val_loss = estimate_loss(model, val, 16, 32, 8, no_change)
        print(f"{step:>4}  {train_loss:.3f}  {val_loss:.3f}  {val_loss - train_loss:+.3f}")
    if step == 400:
        break
    x, y = get_batch(train, 16, 16)
    loss = F.cross_entropy(model(x).view(-1, V), y.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()""",

    "perplexity": """import math
for loss in [0.0, 0.2122, 0.6931, 1.6094, 2.118, 3.2958]:
    print(f"loss {loss:.4f} nats  ->  perplexity {math.exp(loss):.3f}")
print("ln 5 =", round(math.log(5), 4), "  exp(ln 5) =", round(math.exp(math.log(5)), 4))
given = [0.5, 0.25, 0.125, 0.125]
losses = []
for p in given:
    losses.append(-math.log(p))
mean_loss = sum(losses) / len(losses)
print("mean loss:", round(mean_loss, 4), "  perplexity:", round(math.exp(mean_loss), 4))
product = 1.0
for p in given:
    product = product * p
geometric_mean = product ** (1 / len(given))
print("geometric mean of the probabilities:", round(geometric_mean, 4), "  one over it:", round(1 / geometric_mean, 4))
wrong = sum(math.exp(one) for one in losses) / len(losses)
print("mean of the four separate perplexities (wrong):", round(wrong, 4))""",

    "sampling": """import copy
import sys
sys.path.insert(0, "code/lab_gpt")
sys.path.insert(0, "code/nn")
import torch
import torch.nn.functional as F
from my_gpt import GPT, GPTConfig, generate
from train_gpt import CharTokenizer, split_data, get_batch
from pretrain_steps import CORPUS
tok = CharTokenizer(sorted(set(CORPUS)))
V = tok.vocab_size
train, val = split_data(tok.encode(CORPUS), val_fraction=0.2)
torch.set_num_threads(4)
torch.manual_seed(0)
model = GPT(GPTConfig(vocab_size=V, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=32))
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
checkpoints = {}
for step in range(401):
    if step in (0, 25, 100, 400):
        checkpoints[step] = copy.deepcopy(model.state_dict())
    if step == 400:
        break
    x, y = get_batch(train, 16, 16)
    loss = F.cross_entropy(model(x).view(-1, V), y.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
prompt = torch.tensor([tok.encode("the ")])
for step in checkpoints:
    model.load_state_dict(checkpoints[step])
    torch.manual_seed(7)
    out = generate(model, prompt, max_new_tokens=50, temperature=1.0)
    print(f"step {step:>3}:", repr(tok.decode(out[0].tolist())))
model.load_state_dict(checkpoints[100])
for temperature in [0.0, 0.5, 1.0, 2.0]:
    torch.manual_seed(7)
    out = generate(model, prompt, max_new_tokens=50, temperature=temperature)
    print(f"temperature {temperature}:", repr(tok.decode(out[0].tolist())))""",

    "scale": """rows = [
    ("this lesson", 75_776, 400 * 16 * 16),
    ("GPT-3", 175e9, 300e9),
    ("Chinchilla", 70e9, 1.4e12),
]
print("tokens seen here = steps x B x T =", 400, "x", 16, "x", 16, "=", 400 * 16 * 16)
print("equivalent passes over the 789 training characters:", round(400 * 16 * 16 / 789, 1))
print(f"{'model':<12} {'parameters':>11} {'tokens seen':>12} {'tokens/param':>13} {'6 x N x D':>10}")
for name, params, tokens in rows:
    print(f"{name:<12} {params:>11.3g} {tokens:>12.3g} {tokens / params:>13.2f} {6 * params * tokens:>10.3g}")
print("GPT-3 parameters / ours:", f"{175e9 / 75_776:.3g}")
print("GPT-3 tokens seen / ours:", f"{300e9 / (400 * 16 * 16):.3g}")
print("GPT-2 largest / ours:", f"{1_542e6 / 75_776:.3g}")
print("Chinchilla has", 175e9 / 70e9, "times fewer parameters than GPT-3 and saw", round(1.4e12 / 300e9, 2), "times more tokens")""",

    "limits": """import sys
sys.path.insert(0, "code/lab_gpt")
sys.path.insert(0, "code/nn")
import torch
from my_gpt import generate
from pretrain_steps import train_tiny_gpt
model, tok = train_tiny_gpt(seed=0, steps=100)
for prompt in ["tell me the rules of grammar. ", "what is the loss. ", "stop. "]:
    torch.manual_seed(7)
    ids = torch.tensor([tok.encode(prompt)])
    out = generate(model, ids, max_new_tokens=45, temperature=0.5)
    reply = tok.decode(out[0].tolist())[len(prompt):]
    print(repr(prompt), "->", repr(reply), " new characters:", len(reply))
print("is '?' in the vocabulary?", "?" in tok.stoi)
try:
    tok.encode("why?")
except KeyError as error:
    print("KeyError:", error)""",
}

UNITS: list[str] = list(EXAMPLES)


def run_unit(name: str) -> str:
    """Run one lesson snippet in a fresh namespace and return what it printed.

    The snippets insert the relative paths ``code/lab_gpt`` and ``code/nn`` into
    ``sys.path`` (the reader runs them from the repository root). The absolute
    forms are appended here so the CLI also works from another directory.
    """
    if name not in EXAMPLES:
        raise KeyError(f"unknown unit {name!r}; choose one of {', '.join(UNITS)}")
    saved_path = list(sys.path)
    sys.path.extend([str(LAB_GPT), str(Path(__file__).resolve().parent)])
    capture = io.StringIO()
    try:
        with contextlib.redirect_stdout(capture):
            exec(compile(EXAMPLES[name], f"pretrain:{name}", "exec"), {"__name__": f"pretrain_{name}"})
    finally:
        sys.path[:] = saved_path
    return capture.getvalue()


# ---------------------------------------------------------------------------
# Typed reference functions: a second route to every quoted number.
# ---------------------------------------------------------------------------

def char_vocab(text: str) -> list[str]:
    """Return the sorted list of distinct characters of ``text``."""
    if not text:
        raise ValueError("the text is empty: there is no vocabulary to build")
    return sorted(set(text))


def encode(text: str, chars: Sequence[str]) -> list[int]:
    """Turn each character into its position in ``chars``."""
    index = {ch: i for i, ch in enumerate(chars)}
    missing = sorted({ch for ch in text if ch not in index})
    if missing:
        raise KeyError(f"characters not in the vocabulary: {missing}")
    return [index[ch] for ch in text]


def decode(ids: Sequence[int], chars: Sequence[str]) -> str:
    """Turn each integer back into its character."""
    for i in ids:
        if not 0 <= i < len(chars):
            raise IndexError(f"id {i} is outside 0..{len(chars) - 1}")
    return "".join(chars[i] for i in ids)


def legal_starts(n_tokens: int, block: int) -> range:
    """Start positions whose input and shifted target both hold ``block`` tokens.

    A shifted window uses ``block + 1`` tokens, so the last legal start is
    ``n_tokens - block - 1`` and there are ``n_tokens - block`` of them.
    """
    if block < 1:
        raise ValueError("block must be at least 1")
    if n_tokens < block + 1:
        raise ValueError(f"{n_tokens} tokens cannot hold a window of {block} plus one target")
    return range(n_tokens - block)


def window(data: Sequence[int], start: int, block: int) -> tuple[list[int], list[int]]:
    """Return (x, y): ``block`` tokens from ``start`` and the same shifted by one."""
    if start not in legal_starts(len(data), block):
        raise IndexError(f"start {start} is not legal; legal starts are 0..{len(data) - block - 1}")
    return list(data[start:start + block]), list(data[start + 1:start + block + 1])


def context_target_pairs(x: Sequence[int], y: Sequence[int]) -> list[tuple[list[int], int]]:
    """The ``len(x)`` training examples hidden in one window."""
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    return [(list(x[:t + 1]), y[t]) for t in range(len(x))]


def bigram_counts(text: str) -> dict[str, dict[str, int]]:
    """Count how often each character is followed by each character."""
    chars = char_vocab(text)
    counts = {a: {b: 0 for b in chars} for a in chars}
    for a, b in zip(text, text[1:]):
        counts[a][b] += 1
    return counts


def bigram_probs(text: str) -> dict[str, dict[str, float]]:
    """Each row of the count table divided by its row total."""
    probs: dict[str, dict[str, float]] = {}
    for a, row in bigram_counts(text).items():
        total = sum(row.values())
        if total == 0:
            raise ValueError(f"character {a!r} is never followed by anything; its row has no counts")
        probs[a] = {b: c / total for b, c in row.items()}
    return probs


def bigram_loss(text: str) -> float:
    """Mean of ln(1 / P(next | current)) over the len(text) - 1 pairs, in nats."""
    if len(text) < 2:
        raise ValueError("need at least two characters to make one pair")
    probs = bigram_probs(text)
    return sum(-math.log(probs[a][b]) for a, b in zip(text, text[1:])) / (len(text) - 1)


def softmax(scores: Sequence[float]) -> list[float]:
    """exp(score) divided by the sum of all exp(score)."""
    if not scores:
        raise ValueError("softmax of an empty list")
    top = max(scores)
    exps = [math.exp(s - top) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def mean_cross_entropy(logit_rows: Sequence[Sequence[float]], targets: Sequence[int]) -> float:
    """Mean over positions of -ln softmax(row)[target], in nats."""
    if len(logit_rows) != len(targets) or not targets:
        raise ValueError("need one target per row of logits, and at least one row")
    return sum(-math.log(softmax(row)[t]) for row, t in zip(logit_rows, targets)) / len(targets)


def rule_table(text: str) -> list[list[float]]:
    """Unit 7's fixed scores: 2.0 where the pair occurs in ``text``, else 0.0."""
    chars = char_vocab(text)
    ids = encode(text, chars)
    table = [[0.0] * len(chars) for _ in chars]
    for a, b in zip(ids, ids[1:]):
        table[a][b] = 2.0
    return table


def perplexity(loss_nats: float) -> float:
    """exp(loss): the number of equally likely choices with the same loss."""
    if loss_nats < 0:
        raise ValueError("a cross-entropy loss cannot be negative")
    return math.exp(loss_nats)


def table_gradient(weights: Sequence[Sequence[float]], ids: Sequence[int]) -> list[list[float]]:
    """Gradient of the mean bigram cross-entropy with respect to a V x V logit table.

    For each pair (a, b) the row a receives softmax(row a) minus the one-hot
    vector of b, divided by the number of pairs. No autograd is used.
    """
    size = len(weights)
    pairs = list(zip(ids, ids[1:]))
    grad = [[0.0] * size for _ in range(size)]
    for a, b in pairs:
        p = softmax(weights[a])
        for j in range(size):
            grad[a][j] += (p[j] - (1.0 if j == b else 0.0)) / len(pairs)
    return grad


def table_training(text: str, steps: int, lr: float = 1.0) -> tuple[list[list[float]], list[float]]:
    """Plain-Python gradient descent on the logit table; returns (weights, loss before each step)."""
    chars = char_vocab(text)
    ids = encode(text, chars)
    weights = [[0.0] * len(chars) for _ in chars]
    losses = []
    for _ in range(steps):
        losses.append(mean_cross_entropy([weights[a] for a in ids[:-1]], ids[1:]))
        grad = table_gradient(weights, ids)
        weights = [[w - lr * g for w, g in zip(wr, gr)] for wr, gr in zip(weights, grad)]
    return weights, losses


def _lab() -> Any:
    """Import torch and Chapter 19's modules on first use."""
    if str(LAB_GPT) not in sys.path:
        sys.path.insert(0, str(LAB_GPT))
    import torch
    import torch.nn.functional as F
    import my_gpt
    import train_gpt

    class Lab:
        pass

    lab = Lab()
    lab.torch, lab.F, lab.my_gpt, lab.train_gpt = torch, F, my_gpt, train_gpt
    return lab


def corpus_data(val_fraction: float = VAL_FRACTION) -> tuple[Any, Any, Any]:
    """Return (tokenizer, train ids, val ids) for CORPUS, using Chapter 19's functions."""
    lab = _lab()
    tok = lab.train_gpt.CharTokenizer(char_vocab(CORPUS))
    train, val = lab.train_gpt.split_data(tok.encode(CORPUS), val_fraction=val_fraction)
    return tok, train, val


def new_tiny_gpt(vocab_size: int) -> Any:
    """Chapter 19's GPT at this lesson's size (75,776 parameters when V = 27)."""
    lab = _lab()
    return lab.my_gpt.GPT(lab.my_gpt.GPTConfig(
        vocab_size=vocab_size, d_model=D_MODEL, n_layers=N_LAYERS, n_heads=N_HEADS,
        n_kv_heads=N_KV_HEADS, d_ff=D_FF, max_seq_len=MAX_SEQ_LEN))


def loss_curves(seed: int, steps: int = STEPS,
                eval_steps: Sequence[int] = EVAL_STEPS) -> list[tuple[int, float, float]]:
    """Train the tiny GPT on CORPUS and return (step, train loss, val loss) rows.

    This is the loop of unit 9: same seed handling, same batches, same evaluation.
    """
    if steps < 0:
        raise ValueError("steps must be zero or more")
    lab = _lab()
    torch, F = lab.torch, lab.F
    tok, train, val = corpus_data()
    torch.set_num_threads(THREADS)
    torch.manual_seed(seed)
    model = new_tiny_gpt(tok.vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    ctx = contextlib.nullcontext()
    rows = []
    for step in range(steps + 1):
        if step in eval_steps:
            rows.append((step,
                         lab.train_gpt.estimate_loss(model, train, BLOCK, 32, 8, ctx),
                         lab.train_gpt.estimate_loss(model, val, BLOCK, 32, 8, ctx)))
        if step == steps:
            break
        x, y = lab.train_gpt.get_batch(train, BLOCK, BATCH)
        loss = F.cross_entropy(model(x).view(-1, tok.vocab_size), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return rows


def train_tiny_gpt(seed: int = 0, steps: int = STEPS) -> tuple[Any, Any]:
    """Run the loop of units 9 and 11 and return (model, tokenizer).

    ``steps`` updates are applied, so ``steps=100`` returns the weights that
    unit 11 stores as checkpoint 100.
    """
    if steps < 0:
        raise ValueError("steps must be zero or more")
    lab = _lab()
    torch, F = lab.torch, lab.F
    tok, train, _ = corpus_data()
    torch.set_num_threads(THREADS)
    torch.manual_seed(seed)
    model = new_tiny_gpt(tok.vocab_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    for _ in range(steps):
        x, y = lab.train_gpt.get_batch(train, BLOCK, BATCH)
        loss = F.cross_entropy(model(x).view(-1, tok.vocab_size), y.view(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model, tok


def experiment(seeds: Sequence[int]) -> str:
    """The Do block's table: train and validation loss per step, over several seeds."""
    if not seeds:
        raise ValueError("give at least one seed")
    runs = {seed: loss_curves(seed) for seed in seeds}
    lines = [f"tiny GPT on the {len(CORPUS)}-character corpus; seeds {' '.join(str(s) for s in seeds)}",
             "step  train_mean  val_mean  val_min  val_max  gap_mean"]
    for i, step in enumerate(EVAL_STEPS):
        train = [runs[s][i][1] for s in seeds]
        val = [runs[s][i][2] for s in seeds]
        train_mean, val_mean = sum(train) / len(train), sum(val) / len(val)
        lines.append(f"{step:>4}  {train_mean:>10.3f}  {val_mean:>8.3f}  {min(val):>7.3f}  "
                     f"{max(val):>7.3f}  {val_mean - train_mean:>+8.3f}")
    lines.append("seed  best_val  at_step  val_at_400  rise")
    for seed in seeds:
        best_step, _, best_val = min(runs[seed], key=lambda row: row[2])
        last = runs[seed][-1][2]
        lines.append(f"{seed:>4}  {best_val:>8.3f}  {best_step:>7}  {last:>10.3f}  {last - best_val:>+.3f}")
    lines.append("paired change: val(400) - val(100)")
    changes = []
    for seed in seeds:
        values = {step: val for step, _, val in runs[seed]}
        change = values[400] - values[100]
        changes.append(change)
        lines.append(f"seed {seed}: {change:+.3f}")
    lines.append(f"mean {sum(changes) / len(changes):+.3f}  "
                 f"min {min(changes):+.3f}  max {max(changes):+.3f}")
    return "\n".join(lines) + "\n"


def make_figures(directory: Path) -> list[Path]:
    """Author only: write the lesson's two figures. Refuses to write under work/."""
    directory = Path(directory).resolve()
    if (ROOT / "work").resolve() in [directory, *directory.parents]:
        raise ValueError("figures are author evidence; do not write them under work/")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    out = []

    chars = char_vocab(TEXT)
    probs = bigram_probs(TEXT)
    fig, ax = plt.subplots(figsize=(4.4, 3.8), dpi=110)
    grid = [[probs[a][b] for b in chars] for a in chars]
    image = ax.imshow(grid, cmap="Blues", vmin=0, vmax=1)
    labels = [repr(c) for c in chars]
    ax.set_xticks(range(len(chars)), labels)
    ax.set_yticks(range(len(chars)), labels)
    ax.set_xlabel("next character")
    ax.set_ylabel("current character")
    ax.set_title('Bigram probabilities from "hello hell"')
    for i, row in enumerate(grid):
        for j, p in enumerate(row):
            ax.text(j, i, f"{p:.2f}", ha="center", va="center", color="white" if p > 0.5 else "black")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    path = directory / "nn4a_bigram_table.png"
    fig.savefig(path)
    plt.close(fig)
    out.append(path)

    rows = loss_curves(0)
    steps = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=110)
    ax.plot(steps, [r[1] for r in rows], marker="o", label="train loss")
    ax.plot(steps, [r[2] for r in rows], marker="s", label="validation loss")
    ax.axhline(math.log(27), color="gray", linestyle=":", label="ln 27 (uniform guess)")
    best = min(rows, key=lambda r: r[2])
    ax.axvline(best[0], color="gray", linestyle="--", linewidth=0.8)
    ax.annotate("lowest validation loss", (best[0], best[2]), textcoords="offset points", xytext=(8, -16))
    ax.annotate("underfitting:\nboth high, close", (25, rows[1][2]), textcoords="offset points", xytext=(10, 12))
    ax.annotate("overfitting:\ntrain falls, validation rises", (300, rows[5][2]),
                textcoords="offset points", xytext=(-110, 14))
    ax.set_xlabel("training step")
    ax.set_ylabel("loss (nats per character)")
    ax.set_title("Tiny GPT on a 987-character corpus, seed 0")
    ax.set_ylim(0, 3.8)
    ax.legend(loc="lower left")
    fig.tight_layout()
    path = directory / "nn4a_curves.png"
    fig.savefig(path)
    plt.close(fig)
    out.append(path)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NN 4A lesson snippets and experiment.")
    parser.add_argument("--unit", choices=[*UNITS, "all"], help="run one lesson snippet, or all of them")
    parser.add_argument("--experiment", action="store_true", help="loss table over seeds for the Do block")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--figures", type=Path, help="author only: write the two PNG figures here")
    args = parser.parse_args(argv)
    if args.figures:
        for path in make_figures(args.figures):
            print(path)
        return 0
    if args.experiment:
        print(experiment(args.seeds), end="")
        return 0
    if args.unit is None:
        parser.error("choose --unit NAME, --unit all, or --experiment")
    names = UNITS if args.unit == "all" else [args.unit]
    for name in names:
        if args.unit == "all":
            print(f"[{name}]")
        print(run_unit(name), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
