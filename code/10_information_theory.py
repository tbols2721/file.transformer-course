"""
10_information_theory.py -- Every number and figure quoted in Chapter 16
(Probability and information theory for language models).

Run:
    OMP_NUM_THREADS=4 python code/10_information_theory.py     # ~1 minute on CPU

Sections print in the order of the chapter (16.1 ... 16.8). Figures are written to
tutorial/figures/:
    entropy_vs_temperature.png
    code_length_comparison.png
    reliability_diagram.png

Everything here is plain NumPy/PyTorch; the only model that is *trained* is a
2-layer, 64-dim character GPT (TinyGPT from 03_train_tiny_gpt.py) for 800 steps,
twice: once with plain cross-entropy and once with label smoothing 0.1.
"""

import importlib.util
import math
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PAPER_TXT = HERE.parent / "paper" / "attention_is_all_you_need.txt"
FIG = HERE.parent / "tutorial" / "figures"
LN2 = math.log(2)

# Figure palette (light surface).  One hue per series, assigned in fixed order.
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
MUTED, GRID = "#898781", "#e1e0d9"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": "#333", "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False})


# ---------------------------------------------------------------------------
# Information-theory primitives (the tests import these)
# ---------------------------------------------------------------------------
def nats_to_bits(x):
    """H in nats -> H in bits: divide by ln 2."""
    return x / LN2


def bits_to_nats(x):
    return x * LN2


def softmax(logits, temperature=1.0):
    z = np.asarray(logits, dtype=float) / temperature
    z = z - z.max()                          # shift invariance (Chapter 2.9)
    e = np.exp(z)
    return e / e.sum()


def log_softmax(logits):
    z = np.asarray(logits, dtype=float)
    s = z - z.max()                          # shift first: the largest entry becomes 0
    # z - logsumexp(z), kept in shifted coordinates. Adding log(sum) to a huge max first would lose it:
    # 1e17 + log(3) is 1e17 in a 64-bit float, and three equal logits of 1e17 would all come back as 0.
    return s - np.log(np.exp(s).sum())


def entropy(p, base=math.e):
    """H(p) = -sum p log p. Terms with p=0 contribute 0 (lim x log x = 0)."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / math.log(base))


def cross_entropy(p, q, base=math.e):
    """CE(p, q) = -sum p log q.  Needs q > 0 wherever p > 0."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    m = p > 0
    return float(-(p[m] * np.log(q[m])).sum() / math.log(base))


def kl_divergence(p, q, base=math.e):
    """KL(p || q) = sum p log(p/q) = CE(p, q) - H(p)."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    m = p > 0
    return float((p[m] * np.log(p[m] / q[m])).sum() / math.log(base))


def unigram_mle(tokens):
    """Maximum-likelihood unigram: P(w) = count(w) / N."""
    c = Counter(tokens)
    n = sum(c.values())
    return {w: k / n for w, k in c.items()}


def corpus_log_likelihood(tokens, probs):
    return sum(math.log(probs[t]) for t in tokens)


def expected_calibration_error(conf, correct, n_bins=10):
    """ECE = sum_b (n_b / N) * |acc_b - conf_b| over equal-width confidence bins."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            rows.append((lo, hi, 0, np.nan, np.nan))
            continue
        acc, avg_conf = correct[m].mean(), conf[m].mean()
        ece += m.sum() / len(conf) * abs(acc - avg_conf)
        rows.append((lo, hi, int(m.sum()), acc, avg_conf))
    return float(ece), rows


class CharNGram:
    """Add-alpha smoothed character n-gram model: P(c | previous n-1 chars)."""

    def __init__(self, n, vocab_size, alpha=0.01):
        self.n, self.V, self.alpha = n, vocab_size, alpha
        self.counts = defaultdict(Counter)

    def fit(self, ids):
        k = self.n - 1
        for i in range(k, len(ids)):
            self.counts[tuple(ids[i - k:i])][ids[i]] += 1
        return self

    def prob(self, ctx, c):
        row = self.counts.get(tuple(ctx), None)
        tot = sum(row.values()) if row else 0
        cnt = row[c] if row else 0
        return (cnt + self.alpha) / (tot + self.alpha * self.V)

    def log2_probs_on(self, ids, start):
        """-> array of log2 P(ids[t] | ids[t-n+1:t]) for t in [start, len)."""
        k = self.n - 1
        return np.array([math.log2(self.prob(ids[t - k:t], ids[t]))
                         for t in range(start, len(ids))])

    def max_prob_on(self, ids, start):
        """For calibration: (confidence, correct) per position."""
        k = self.n - 1
        conf, corr = [], []
        for t in range(start, len(ids)):
            ctx = tuple(ids[t - k:t])
            row = self.counts.get(ctx, None)
            tot = sum(row.values()) if row else 0
            best = row.most_common(1)[0][0] if row else 0
            p = ((row[best] if row else 0) + self.alpha) / (tot + self.alpha * self.V)
            conf.append(p)
            corr.append(best == ids[t])
        return np.array(conf), np.array(corr)


def arithmetic_code(symbols, probs, order):
    """Exact arithmetic coding of `symbols` under a fixed distribution `probs`
    (dict symbol -> prob, symbols laid out in `order`).  Returns the final
    interval [low, high) as Fractions.  Its width equals P(symbols)."""
    cum = {}
    acc = Fraction(0)
    for s in order:
        cum[s] = acc
        acc += Fraction(probs[s]).limit_denominator(10 ** 12)
    low, high = Fraction(0), Fraction(1)
    for s in symbols:
        width = high - low
        p = Fraction(probs[s]).limit_denominator(10 ** 12)
        high = low + width * (cum[s] + p)
        low = low + width * cum[s]
    return low, high


# ---------------------------------------------------------------------------
# Tiny character GPT (reused from 03_train_tiny_gpt.py)
# ---------------------------------------------------------------------------
def load_tiny_gpt_module():
    spec = importlib.util.spec_from_file_location("tiny_gpt", HERE / "03_train_tiny_gpt.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def train_char_gpt(mod, train, vocab, steps=800, block=64, batch=32,
                   label_smoothing=0.0, seed=0):
    torch.manual_seed(seed)
    model = mod.TinyGPT(vocab, d_model=64, n_layers=2, n_heads=4, d_ff=256,
                        dropout=0.1, block_size=block)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.98),
                            weight_decay=0.1)
    warm = 100
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    gen = torch.Generator().manual_seed(seed)
    for step in range(steps):
        model.train()
        ix = torch.randint(len(train) - block - 1, (batch,), generator=gen)
        x = torch.stack([train[i:i + block] for i in ix])            # (B, T)
        y = torch.stack([train[i + 1:i + block + 1] for i in ix])    # (B, T)
        logits = model(x)                                             # (B, T, V)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(),
                               label_smoothing=label_smoothing)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return model


@torch.no_grad()
def gpt_eval(model, val, block, start):
    """Per-position log2 P(target), max-prob confidence and correctness for
    positions start..len(val)-1, using non-overlapping blocks of length `block`."""
    model.eval()
    x, y = val[:-1], val[1:]                   # predict position t+1 from <=t
    n = len(x) - len(x) % block
    xb = x[:n].view(-1, block)                 # (N, T)
    yb = y[:n].view(-1, block)                 # (N, T)
    logits = model(xb)                         # (N, T, V)
    logp = logits.log_softmax(-1)              # (N, T, V)
    lp_target = logp.gather(-1, yb[..., None]).squeeze(-1).flatten()  # (N*T,)
    conf, pred = logp.exp().max(-1)
    conf, correct = conf.flatten(), (pred == yb).flatten()
    # position t of y corresponds to target index t+1 in val; keep t+1 >= start
    keep = slice(start - 1, None)
    return (lp_target[keep].numpy() / LN2, conf[keep].numpy(),
            correct[keep].numpy(), logits)


def main():
    t0 = time.time()
    np.set_printoptions(precision=4, suppress=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    # =======================================================================
    print("=" * 70)
    print("16.1  Softmax as a categorical distribution; logits = log-probs + const")
    print("=" * 70)
    logits = np.array([2.0, 1.0, 0.1])
    p = softmax(logits)
    lse = math.log(np.exp(logits).sum())
    print(f"logits          = {logits}")
    print(f"softmax(logits) = {p}   sum = {p.sum():.4f}")
    print(f"logsumexp       = ln(e^2 + e^1 + e^0.1) = {lse:.4f}")
    print(f"log p           = {np.log(p)}")
    print(f"logits - log p  = {logits - np.log(p)}   (the same constant for every i)")
    print(f"softmax(logits + 5) = {softmax(logits + 5)}   (shift invariance)")

    # =======================================================================
    print("\n" + "=" * 70)
    print("16.2  Maximum likelihood = minimum cross-entropy (tiny corpus, unigram)")
    print("=" * 70)
    corpus = "the cat sat on the mat the cat ate the rat".split()
    N = len(corpus)
    counts = Counter(corpus)
    mle = unigram_mle(corpus)
    print(f"corpus ({N} tokens): {' '.join(corpus)}")
    print("counts:", dict(counts))
    print("MLE probabilities P(w) = count/N:")
    for w, k in counts.most_common():
        print(f"   {w:4s}  {k}/{N} = {mle[w]:.4f}")
    ll = corpus_log_likelihood(corpus, mle)
    print(f"log-likelihood of corpus under MLE = sum_t ln P(w_t) = {ll:.4f} nats")
    print(f"likelihood = exp({ll:.4f}) = {math.exp(ll):.3e}")
    ce_mle = -ll / N
    emp = np.array([k / N for k in counts.values()])
    print(f"average cross-entropy = -LL/N = {ce_mle:.4f} nats/token "
          f"= {nats_to_bits(ce_mle):.4f} bits/token")
    print(f"entropy of the empirical distribution H = {entropy(emp):.4f} nats "
          f"(equal: at the MLE, CE = H(data))")
    types = len(counts)
    print(f"uniform over the {types} types: CE = ln {types} = {math.log(types):.4f} nats")
    # a non-MLE guess: move 1/11 of mass from 'the' to 'cat'
    q = dict(mle)
    q["the"] -= 1 / N
    q["cat"] += 1 / N
    ce_q = -corpus_log_likelihood(corpus, q) / N
    print(f"shift 1/{N} of mass from 'the' to 'cat': CE = {ce_q:.4f} nats "
          f"(> {ce_mle:.4f}: any move away from the counts raises CE)")
    print(f"   that is KL(data || q) = {ce_q - ce_mle:.4f} nats")

    # =======================================================================
    print("\n" + "=" * 70)
    print("16.3  Entropy: coins, uniform, and the paper's characters and words")
    print("=" * 70)
    print(f"fair coin:        H = {entropy([0.5, 0.5], 2):.4f} bits = {entropy([0.5, 0.5]):.4f} nats")
    print(f"biased coin 0.9:  H = {entropy([0.9, 0.1], 2):.4f} bits = {entropy([0.9, 0.1]):.4f} nats")
    print(f"biased coin 0.99: H = {entropy([0.99, 0.01], 2):.4f} bits")
    for V in (3, 37000):
        print(f"uniform over V={V}: H = ln V = {math.log(V):.4f} nats = log2 V = {math.log2(V):.4f} bits")
    print(f"1 nat = {nats_to_bits(1):.4f} bits;  1 bit = {bits_to_nats(1):.4f} nats")

    text = " ".join(PAPER_TXT.read_text(encoding="utf-8").split())   # as in 03_train_tiny_gpt.py
    chars = sorted(set(text))
    V = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    ids = [stoi[c] for c in text]
    char_p = np.array(list(unigram_mle(ids).values()))
    print(f"paper text: {len(text):,} characters, {V} distinct symbols")
    print(f"char unigram entropy: {entropy(char_p, 2):.4f} bits/char = {entropy(char_p):.4f} nats/char "
          f"(uniform would be log2 {V} = {math.log2(V):.4f} bits)")
    top = Counter(text).most_common(5)
    print("   five most common chars:", [(c, f"{k / len(text):.3f}") for c, k in top])
    words = text.lower().split()
    word_p = np.array(list(unigram_mle(words).values()))
    print(f"words (lowercased, split on whitespace): {len(words):,} tokens, {len(set(words)):,} types")
    print(f"word unigram entropy: {entropy(word_p, 2):.4f} bits/word = {entropy(word_p):.4f} nats/word "
          f"(uniform would be log2 {len(set(words))} = {math.log2(len(set(words))):.4f} bits)")
    chars_per_word = len(text) / len(words)
    print(f"chars per word (incl. the following space): {chars_per_word:.4f}  "
          f"-> word-unigram entropy per char = {entropy(word_p, 2) / chars_per_word:.4f} bits/char")

    # =======================================================================
    print("\n" + "=" * 70)
    print("16.4  Cross-entropy = entropy + KL;  KL >= 0 (Gibbs)")
    print("=" * 70)
    p = np.array([0.5, 0.3, 0.2])
    q = np.array([0.4, 0.4, 0.2])
    print(f"p = {p}   q = {q}")
    print(f"H(p)      = {entropy(p):.4f} nats")
    print(f"CE(p, q)  = {cross_entropy(p, q):.4f} nats")
    print(f"KL(p||q)  = {kl_divergence(p, q):.4f} nats")
    print(f"H + KL    = {entropy(p) + kl_divergence(p, q):.4f}  (== CE)")
    print(f"KL(q||p)  = {kl_divergence(q, p):.4f} nats  (not symmetric)")
    print(f"CE(p, p)  = {cross_entropy(p, p):.4f} = H(p)  (KL(p||p) = 0)")
    kls = []
    for _ in range(10000):
        a = rng.dirichlet(np.ones(5))
        b = rng.dirichlet(np.ones(5))
        kls.append(kl_divergence(a, b))
    print(f"10,000 random pairs of 5-way distributions: min KL = {min(kls):.6f}, "
          f"mean KL = {np.mean(kls):.4f}  (never negative)")
    # label smoothing minimum (Chapter 10.3)
    eps, Vls = 0.1, 4
    y_s = np.array([1 - eps] + [eps / (Vls - 1)] * (Vls - 1))
    print(f"label-smoothed target (V=4, eps=0.1): {y_s}   H = {entropy(y_s):.4f} nats")
    for pred in ([0.70, 0.10, 0.10, 0.10], [0.90, 1 / 30, 1 / 30, 1 / 30], [0.99, 0.01 / 3, 0.01 / 3, 0.01 / 3]):
        pred = np.array(pred)
        print(f"   p = {pred}  plain CE = {-math.log(pred[0]):.3f}  smoothed CE = "
              f"{cross_entropy(y_s, pred):.3f} = H {entropy(y_s):.3f} + KL {kl_divergence(y_s, pred):.3f}")

    # =======================================================================
    print("\n" + "=" * 70)
    print("16.5  Perplexity, bits per character, and unit conversion")
    print("=" * 70)
    for ce in (ce_mle, 1.59, math.log(37000)):
        print(f"CE = {ce:.4f} nats -> PPL = exp(CE) = {math.exp(ce):.3f}   "
              f"(= 2^{nats_to_bits(ce):.4f} bits)")
    print(f"paper Table 3 base model: PPL 4.92 per wordpiece -> CE = ln 4.92 = {math.log(4.92):.4f} nats "
          f"= {nats_to_bits(math.log(4.92)):.4f} bits/wordpiece")

    data = torch.tensor(ids)
    split = int(0.9 * len(data))
    train, val = data[:split], data[split:]
    train_ids, val_ids = train.tolist(), val.tolist()
    START = 2                     # evaluate positions 2.. so every model has context
    n_eval = len(val_ids) - START
    print(f"train = first 90% ({len(train_ids):,} chars), held-out = last 10% ({len(val_ids):,} chars); "
          f"{n_eval:,} evaluated positions")

    results = {}       # name -> (bits/char array)
    for n in (1, 2, 3):
        m = CharNGram(n, V, alpha=0.01).fit(train_ids)
        lp = m.log2_probs_on(val_ids, START)
        results[f"{['uni', 'bi', 'tri'][n - 1]}gram"] = lp
        if n == 2:
            bigram = m
    mod = load_tiny_gpt_module()
    t1 = time.time()
    gpt = train_char_gpt(mod, train, V, label_smoothing=0.0)
    print(f"trained TinyGPT (2 layers, d=64, {mod.count_parameters(gpt):,} params), 800 steps, "
          f"{time.time() - t1:.0f}s")
    lp_gpt, conf_gpt, corr_gpt, gpt_logits = gpt_eval(gpt, val, 64, START)
    n_gpt = len(lp_gpt)
    # the GPT sees whole 64-char blocks only; score every model on exactly those positions
    results = {k: v[:n_gpt] for k, v in results.items()}
    results["tiny GPT"] = lp_gpt
    print(f"   (all models scored on the same {n_gpt:,} positions = whole 64-char blocks of the held-out text)")
    print(f"{'model':10s} {'bits/char':>10s} {'nats/char':>10s} {'PPL/char':>9s}")
    for name, lp in results.items():
        bpc = -lp.mean()
        print(f"{name:10s} {bpc:10.4f} {bits_to_nats(bpc):10.4f} {2 ** bpc:9.3f}")
    bpc_gpt = -lp_gpt.mean()
    held = np.array(list(Counter(val_ids[START:START + n_gpt]).values())) / n_gpt
    print(f"   held-out text's own char unigram entropy (same positions): {entropy(held, 2):.4f} bits/char")

    # word-level unigram on the same held-out text, then convert to per-char
    tr_words = text[:split].lower().split()[:-1]      # drop the word cut by the split
    va_words = text[split:].lower().split()
    wvocab = sorted(set(tr_words) | set(va_words))
    wc = Counter(tr_words)
    alpha = 0.1
    tot = sum(wc.values())
    lp_w = np.array([math.log2((wc[w] + alpha) / (tot + alpha * len(wvocab))) for w in va_words])
    bpw = -lp_w.mean()
    cpw_val = len(text[split:]) / len(va_words)
    print(f"word unigram (add-{alpha}, closed vocab of {len(wvocab):,}): {bpw:.4f} bits/word, "
          f"PPL/word = {2 ** bpw:.1f}")
    print(f"   held-out chars per word = {cpw_val:.4f} -> {bpw / cpw_val:.4f} bits/char, "
          f"PPL/char = {2 ** (bpw / cpw_val):.3f}")
    print(f"   same text, same model quality units: PPL/word {2 ** bpw:.1f} vs PPL/char {2 ** (bpw / cpw_val):.3f}")
    # what the tiny GPT's number would look like at a BPE-like token rate
    for tpc in (0.25, 0.3):
        bpt = bpc_gpt / tpc
        print(f"tiny GPT {bpc_gpt:.3f} bits/char at {tpc} tokens/char -> {bpt:.3f} bits/token, "
              f"PPL/token = {2 ** bpt:.2f}")
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
        n_tok = len(tok(text, verbose=False)["input_ids"])
        print(f"GPT-2 BPE tokenizer on the paper text: {n_tok:,} tokens / {len(text):,} chars "
              f"= {n_tok / len(text):.4f} tokens/char ({len(text) / n_tok:.3f} chars/token)")
    except Exception as e:  # noqa: BLE001
        print(f"(GPT-2 tokenizer not available offline, skipped: {type(e).__name__})")

    # =======================================================================
    print("\n" + "=" * 70)
    print("16.6  Language modelling as compression: code length = -log2 p")
    print("=" * 70)
    n_common = n_gpt
    print(f"held-out positions coded: {n_common:,}")
    sizes = {"raw 8-bit ASCII": 8.0, f"fixed log2({V})": math.log2(V)}
    for name, lp in results.items():
        sizes[name] = -lp.mean()
    print(f"{'coder':18s} {'bits/char':>10s} {'total bits':>11s} {'bytes':>7s}")
    for name, bpc in sizes.items():
        print(f"{name:18s} {bpc:10.4f} {bpc * n_common:11.0f} {bpc * n_common / 8:7.0f}")
    # exact arithmetic coding of a short string under the char unigram
    uni = unigram_mle(text)
    s = "attention"
    low, high = arithmetic_code(s, uni, chars)
    width = high - low
    logp = sum(math.log2(uni[c]) for c in s)
    print(f"arithmetic coding of '{s}' under the char unigram:")
    print(f"   product of probabilities P(s) = 2^({logp:.4f}) = {2 ** logp:.3e}")
    print(f"   final interval width = {float(width):.3e}  (equals P(s))")
    print(f"   bits to name a point in it: ceil(-log2 width) + 1 = {math.ceil(-math.log2(width)) + 1}"
          f"  vs raw 8*{len(s)} = {8 * len(s)} bits")
    lp_bi = sum(math.log2(bigram.prob([stoi[a]], stoi[b])) for a, b in zip(s, s[1:]))
    lp_bi += math.log2(uni[s[0]])
    print(f"   under the bigram model: -log2 P(s) = {-lp_bi:.2f} bits (vs {-logp:.2f} unigram)")

    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    names = list(sizes)[::-1]
    vals = [sizes[n] for n in names]
    ax.barh(names, vals, color=BLUE, height=0.55)
    for i, v in enumerate(vals):
        ax.text(v + 0.08, i, f"{v:.2f}", va="center", fontsize=8, color="#333")
    ax.set_xlabel("bits per character on held-out text (lower = better compression)")
    ax.set_xlim(0, 9.2)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Code length = cross-entropy: better models compress better", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "code_length_comparison.png")
    plt.close(fig)

    # =======================================================================
    print("\n" + "=" * 70)
    print("16.7  Sampling: temperature, top-k / top-p, greedy vs most likely")
    print("=" * 70)
    toy = np.array([2.0, 1.0, 0.1])
    print("entropy of softmax(toy logits / T), toy = [2, 1, 0.1]:")
    for T in (0.1, 0.5, 1.0, 2.0, 10.0):
        pt = softmax(toy, T)
        print(f"   T = {T:5.1f}: p = {pt}  H = {entropy(pt, 2):.4f} bits")
    print(f"   limits: T->0 gives H = 0; T->inf gives log2 3 = {math.log2(3):.4f} bits")
    # one real logit vector from the tiny GPT: last position of the first block
    real = gpt_logits[0, -1].numpy()
    print(f"a real tiny-GPT logit vector (V={V}): H at T=0.5/1/2 = "
          f"{entropy(softmax(real, 0.5), 2):.3f} / {entropy(softmax(real, 1), 2):.3f} / "
          f"{entropy(softmax(real, 2), 2):.3f} bits (max log2 {V} = {math.log2(V):.3f})")

    Ts = np.logspace(-1, 1, 200)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    h_toy = [entropy(softmax(toy, T), 2) for T in Ts]
    h_real = [entropy(softmax(real, T), 2) for T in Ts]
    ax.plot(Ts, h_toy, color=BLUE, lw=2, label="toy logits [2, 1, 0.1]  (V = 3)")
    ax.plot(Ts, h_real, color=ORANGE, lw=2, label=f"one tiny-GPT logit vector  (V = {V})")
    ax.axhline(math.log2(3), color=BLUE, lw=0.8, ls=":")
    ax.axhline(math.log2(V), color=ORANGE, lw=0.8, ls=":")
    ax.text(0.105, math.log2(3) + 0.12, "log2 3", color=BLUE, fontsize=8)
    ax.text(0.105, math.log2(V) + 0.12, f"log2 {V}", color=ORANGE, fontsize=8)
    ax.axvline(1.0, color=MUTED, lw=0.8, ls="--")
    ax.text(1.03, 0.2, "T = 1 (model's own distribution)", color=MUTED, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("temperature T (log scale)")
    ax.set_ylabel("entropy of softmax(logits / T)  [bits]")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="center right", fontsize=8)
    ax.set_title("Temperature moves the entropy monotonically from 0 to log2 V", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "entropy_vs_temperature.png")
    plt.close(fig)

    # top-k and top-p on a 6-way example
    p6 = np.array([0.40, 0.25, 0.15, 0.10, 0.06, 0.04])
    order = np.argsort(-p6)
    k = 3
    topk = np.zeros_like(p6)
    topk[order[:k]] = p6[order[:k]]
    print(f"p = {p6}  (sum 1, H = {entropy(p6, 2):.3f} bits)")
    print(f"top-k (k=3): keep mass {topk.sum():.2f}, renormalize -> {topk / topk.sum()}  H = {entropy(topk / topk.sum(), 2):.3f} bits")
    cum = np.cumsum(p6[order])
    nkeep = int(np.searchsorted(cum, 0.75) + 1)
    topp = np.zeros_like(p6)
    topp[order[:nkeep]] = p6[order[:nkeep]]
    print(f"top-p (p=0.75): cumulative {cum} -> keep {nkeep} tokens (mass {topp.sum():.2f}), "
          f"renormalize -> {topp / topp.sum()}")

    # greedy != most likely sequence (2 steps)
    print("two-step example: P(A)=0.6, P(B)=0.4; after A: P(x|A)=P(y|A)=0.5; after B: P(x|B)=0.9, P(y|B)=0.1")
    seqs = {"A x": 0.6 * 0.5, "A y": 0.6 * 0.5, "B x": 0.4 * 0.9, "B y": 0.4 * 0.1}
    for s_, pr in seqs.items():
        print(f"   P({s_}) = {pr:.2f}")
    print(f"   greedy picks A (0.6 > 0.4) then x or y: P = {seqs['A x']:.2f}; the most likely sequence is "
          f"'B x' with P = {seqs['B x']:.2f}")

    # the likelihood trap: typical vs most likely, i.i.d. biased coin
    pH, T = 0.9, 100
    from math import comb
    p_mode = pH ** T
    p_typ = sum(comb(T, k_) * (1 - pH) ** k_ * pH ** (T - k_) for k_ in range(5, 16))
    print(f"biased coin p(H)={pH}, {T} flips: most likely sequence (all heads) has P = {p_mode:.3e} "
          f"= 2^({math.log2(p_mode):.1f}); entropy H = {entropy([pH, 1 - pH], 2):.3f} bits/flip -> a typical "
          f"sequence has P ~ 2^(-{T * entropy([pH, 1 - pH], 2):.1f})")
    print(f"   P(5 to 15 tails) = {p_typ:.3f}; P(0 tails) = {p_mode:.5f}: you will essentially never see the mode")

    # greedy vs sampled text from the tiny GPT
    prompt = torch.tensor([[stoi[c] for c in "The Transformer "]])

    @torch.no_grad()
    def greedy(model, idx, n_new):
        model.eval()
        for _ in range(n_new):
            nxt = model(idx[:, -64:])[:, -1].argmax(-1, keepdim=True)   # (1, 1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

    greedy_out = greedy(gpt, prompt.clone(), 200)
    torch.manual_seed(0)
    sample_out = gpt.generate(prompt.clone(), 200, temperature=1.0)
    dec = lambda t: "".join(chars[i] for i in t[0].tolist())  # noqa: E731

    def distinct_ngrams(s, n=4):
        grams = [s[i:i + n] for i in range(len(s) - n + 1)]
        return len(set(grams)) / len(grams)

    g_txt, s_txt = dec(greedy_out)[16:], dec(sample_out)[16:]
    print(f"greedy (T->0):  '{g_txt[:120]}...'")
    print(f"   distinct 4-gram fraction = {distinct_ngrams(g_txt):.3f}")
    print(f"sample (T=1):   '{s_txt[:120]}...'")
    print(f"   distinct 4-gram fraction = {distinct_ngrams(s_txt):.3f}")

    # =======================================================================
    print("\n" + "=" * 70)
    print("16.8  Calibration: reliability diagrams and ECE")
    print("=" * 70)
    conf_bi, corr_bi = (a[:n_gpt] for a in bigram.max_prob_on(val_ids, START))
    t1 = time.time()
    gpt_ls = train_char_gpt(mod, train, V, label_smoothing=0.1)
    print(f"trained a second TinyGPT with label smoothing 0.1, {time.time() - t1:.0f}s")
    lp_ls, conf_ls, corr_ls, _ = gpt_eval(gpt_ls, val, 64, START)
    panels = [("bigram (add-0.01)", conf_bi, corr_bi),
              ("tiny GPT, plain CE", conf_gpt, corr_gpt),
              ("tiny GPT, label smoothing 0.1", conf_ls, corr_ls)]
    print(f"{'model':32s} {'bits/char':>9s} {'accuracy':>9s} {'avg conf':>9s} {'ECE':>7s}")
    eces = {}
    for name, cf, cr in panels:
        e, rows = expected_calibration_error(cf, cr)
        eces[name] = (e, rows)
        bpc = {"bigram (add-0.01)": -results["bigram"].mean(),
               "tiny GPT, plain CE": -lp_gpt.mean(),
               "tiny GPT, label smoothing 0.1": -lp_ls.mean()}[name]
        print(f"{name:32s} {bpc:9.4f} {cr.mean():9.4f} {cf.mean():9.4f} {e:7.4f}")
    print("reliability table for 'bigram (add-0.01)' (bin, count, accuracy, avg confidence):")
    for lo, hi, n_, acc, cf in eces["bigram (add-0.01)"][1]:
        if n_:
            print(f"   ({lo:.1f}, {hi:.1f}]  n={n_:5d}  acc={acc:.3f}  conf={cf:.3f}")
    print("reliability table for 'tiny GPT, plain CE':")
    for lo, hi, n_, acc, cf in eces["tiny GPT, plain CE"][1]:
        if n_:
            print(f"   ({lo:.1f}, {hi:.1f}]  n={n_:5d}  acc={acc:.3f}  conf={cf:.3f}")
    print("reliability table for 'tiny GPT, label smoothing 0.1':")
    for lo, hi, n_, acc, cf in eces["tiny GPT, label smoothing 0.1"][1]:
        if n_:
            print(f"   ({lo:.1f}, {hi:.1f}]  n={n_:5d}  acc={acc:.3f}  conf={cf:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.0), sharey=True)
    for ax, (name, cf, cr) in zip(axes, panels):
        e, rows = eces[name]
        centers = [(lo + hi) / 2 for lo, hi, n_, a, c in rows]
        accs = [0 if n_ == 0 else a for lo, hi, n_, a, c in rows]
        ax.bar(centers, accs, width=0.08, color=BLUE)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("confidence (max probability)")
        ax.set_title(f"{name}\nECE = {e:.3f}", fontsize=8.5, loc="left")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("accuracy in bin")
    fig.suptitle("Reliability diagrams on held-out characters (dashed = perfectly calibrated)",
                 fontsize=9, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "reliability_diagram.png")
    plt.close(fig)

    print(f"\nfigures written to {FIG}; total time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
