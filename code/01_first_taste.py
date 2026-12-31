"""
01_first_taste.py -- Chapter 1's hands-on "first taste": three tiny real runs
and the chapter's research experiment. No math required to run any of it.

    python code/01_first_taste.py attention      # (a) attention on a 4-token toy, ~1 s
    python code/01_first_taste.py generate       # (b) GPT-2 writes text, greedy vs sampled, ~15 s wall (model load; ~3 s generating)
    python code/01_first_taste.py train          # (c) train the Chapter 19 lab GPT for ~60 s
    python code/01_first_taste.py repetition     # the 🔬 experiment: repeated 4-grams vs temperature, ~90 s
    python code/01_first_taste.py arithmetic     # the paper's training compute on a DGX Spark (§1.6)
    python code/01_first_taste.py all            # (a) + (b) + (c)
    python code/01_first_taste.py all --smoke    # seconds-long version of everything (used by the tests)

(b) and the experiment need GPT-2 small (124M parameters, ~550 MB). If it is
not in your Hugging Face cache yet, the first run downloads it once.

Everything is seeded, so on the same machine and library versions you get the
same numbers as the chapter. Prefix runs with OMP_NUM_THREADS=4 to match the
reference timings in tutorial/01_the_big_picture.md.
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def banner(title):
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def load_module(name, filename):
    """Import a file whose name starts with a digit (e.g. 01_attention_numpy.py)."""
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# (a) Attention on a 4-token toy, using the functions of code/01_attention_numpy.py
# ---------------------------------------------------------------------------
TOY_TOKENS = ["the", "cat", "sat", "down"]


def toy_qkv():
    """Hand-made queries, keys and values for 4 tokens (d_k = 2).

    Read a key as "what I am", a query as "what I am looking for".
    Key dimension 0 means "I am a thing (noun-ish)", dimension 1 means
    "I am an action (verb-ish)".
    """
    Q = np.array([[2.0, 0.0],    # "the"  looks for a thing
                  [0.0, 2.0],    # "cat"  looks for an action (what did the cat do?)
                  [2.0, 0.0],    # "sat"  looks for a thing (who sat?)
                  [0.0, 2.0]])   # "down" looks for an action (what went down?)
    K = np.array([[0.2, 0.0],    # "the"  is barely anything
                  [2.0, 0.0],    # "cat"  is a thing
                  [0.0, 2.0],    # "sat"  is an action
                  [0.0, 0.5]])   # "down" is a little bit action-like
    V = np.eye(4)                # one-hot values: the output row shows the mix directly
    return Q, K, V


def run_attention():
    banner("(a) Attention on 4 tokens: who looks at whom?")
    att = load_module("attention_numpy", "01_attention_numpy.py")
    Q, K, V = toy_qkv()
    out, weights = att.scaled_dot_product_attention(Q, K, V)          # weights: (4, 4)
    print("Each row is one token's 'attention budget' (it sums to 1) spread over the columns.\n")
    print("query \\ key " + "".join(f"{t:>8}" for t in TOY_TOKENS) + "   row sum")
    for i, t in enumerate(TOY_TOKENS):
        row = "".join(f"{w:8.2f}" for w in weights[i])
        print(f"{t:>11} {row}   {weights[i].sum():6.2f}")
    print("\nOutput for 'sat' = its weights times the one-hot values:", np.round(out[2], 2))
    best = [TOY_TOKENS[j] for j in weights.argmax(1)]
    print("Strongest link per token:", dict(zip(TOY_TOKENS, best)))
    return weights


# ---------------------------------------------------------------------------
# GPT-2 helpers, shared by (b) and the experiment
# ---------------------------------------------------------------------------
def load_gpt2():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.utils import logging as hf_logging
    hf_logging.disable_progress_bar()                                   # keep the output readable
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
    return tok, model


def gpt2_generate(model, ids, n_new, temperature, seed=0):
    """Our own generation loop (no hidden defaults such as top-k).

    temperature == 0 -> greedy: always take the most likely next token.
    temperature  > 0 -> sample from softmax(logits / temperature).
    Returns the list of new token ids.
    """
    import torch
    with torch.no_grad():                                               # inference only: no gradients
        return _gpt2_loop(model, ids, n_new, temperature, seed)


def _gpt2_loop(model, ids, n_new, temperature, seed):
    import torch
    g = torch.Generator().manual_seed(seed)
    x = torch.tensor([ids])                                             # (1, T) prompt
    past, new = None, []
    for _ in range(n_new):
        out = model(input_ids=x, past_key_values=past, use_cache=True)
        logits, past = out.logits[0, -1], out.past_key_values           # (V,) for the newest position
        if temperature == 0:
            nxt = int(logits.argmax())
        else:
            probs = torch.softmax(logits.double() / temperature, dim=-1)
            nxt = int(torch.multinomial(probs, 1, generator=g))
        new.append(nxt)
        x = torch.tensor([[nxt]])                                       # (1, 1): the cache holds the rest
    return new


def run_generate(smoke=False):
    banner("(b) A pretrained language model (GPT-2 small) continues a prompt")
    import torch
    tok, model = load_gpt2()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"GPT-2 small: {n_params:,} parameters, vocabulary {tok.vocab_size:,} tokens")
    prompt = "The meaning of life is"
    ids = tok.encode(prompt)
    print(f"prompt: {prompt!r} -> {len(ids)} tokens {ids}")
    print("as text pieces:", [tok.decode([i]) for i in ids])

    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]))
    probs = torch.softmax(out.logits[0, -1], dim=-1)                    # next-token distribution
    top = torch.topk(probs, 5)
    print("\nThe model's whole output is a probability for every possible next token.")
    print("Top 5 candidates for the token after the prompt:")
    for p, i in zip(top.values, top.indices):
        print(f"  {tok.decode([int(i)])!r:>12}  {float(p):.3f}")

    n_new = 8 if smoke else 40
    t0 = time.time()
    greedy = gpt2_generate(model, ids, n_new, temperature=0)
    print(f"\nGREEDY (always the top token), {n_new} new tokens:\n  " + prompt + tok.decode(greedy))
    for seed in (0, 1):
        s = gpt2_generate(model, ids, n_new, temperature=1.0, seed=seed)
        print(f"SAMPLED (temperature 1.0, seed {seed}):\n  " + prompt + tok.decode(s))
    print(f"[{time.time() - t0:.1f} s for 3 generations on CPU]")


# ---------------------------------------------------------------------------
# (c) Train the Chapter 19 lab GPT for about a minute
# ---------------------------------------------------------------------------
def get_batch(data, block_size, batch_size, generator=None):
    """Random (B, T) windows and their shifted targets, with the window range section 1.3(c)'s table
    and samples were recorded with: starts 0..N-T-2. Chapter 19's `train_gpt.get_batch` later widened
    the range by one (sampler v2, starts 0..N-T-1, adding the last legal window). One extra start
    changes every seeded draw, so this script keeps its own copy for the training batches and the
    validation windows (`estimate_loss` below). One window out of tens of thousands is irrelevant to
    what the model learns."""
    import torch
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)  # (B,)
    x = torch.stack([data[i:i + block_size] for i in ix])                               # (B, T)
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])                       # (B, T)
    return x, y


def estimate_loss(model, data, block_size, batch_size, n_batches):
    """Mean loss on `n_batches` fixed validation batches (generator seed 1234): Chapter 19's
    `train_gpt.estimate_loss` in plain fp32 on CPU, on this file's recorded-range `get_batch`."""
    import torch
    import torch.nn.functional as F
    model.eval()
    g = torch.Generator().manual_seed(1234)                             # same val windows every time
    losses = []
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = get_batch(data, block_size, batch_size, generator=g)  # (B, T), (B, T)
            losses.append(F.cross_entropy(model(x).float().flatten(0, 1), y.flatten()).item())
    model.train()
    return sum(losses) / len(losses)


def run_train(smoke=False, steps=None, sample_at=None):
    banner("(c) Train a small GPT from random weights on the paper's own text")
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(HERE / "lab_gpt"))
    from my_gpt import GPT, GPTConfig, generate
    from train_gpt import CharTokenizer, DEFAULT_TXT, load_text, lr_at, make_optimizer, split_data

    torch.manual_seed(0)
    steps = steps or (6 if smoke else 600)
    sample_at = sample_at or [0, steps // 4, steps]                   # three checkpoints
    text = load_text(DEFAULT_TXT)
    tok = CharTokenizer(sorted(set(text)))
    train, val = split_data(tok.encode(text))
    cfg = GPTConfig(vocab_size=tok.vocab_size, d_model=128, n_layers=4, n_heads=4,
                    n_kv_heads=2, d_ff=352, max_seq_len=128)
    model = GPT(cfg)
    opt = make_optimizer(model, lr=2e-3, weight_decay=0.1)
    print(f"data: {len(text):,} characters of 'Attention Is All You Need', vocabulary {tok.vocab_size} characters")
    print(f"model: {model.num_params():,} parameters, 4 layers; batch 32 x 128 characters")
    print(f"a model that knows nothing scores loss ln({tok.vocab_size}) = {np.log(tok.vocab_size):.2f}\n")

    def show_sample(step):
        torch.manual_seed(0)                                            # same sampling noise each time
        prompt = torch.tensor([tok.encode("The Transformer ")])
        s = generate(model, prompt, 0 if smoke else 120, temperature=0.8, top_k=10)
        model.train()
        print(f"--- sample at step {step} ---\n{tok.decode(s[0].tolist())}\n")

    print(f"{'step':>5} {'train loss':>10} {'val loss':>9} {'time':>6}")
    t0 = time.time()
    if 0 in sample_at:
        v = estimate_loss(model, val, 128, 32, 2 if smoke else 10)
        print(f"{0:5d} {'-':>10} {v:9.3f} {0:5.0f}s")
        show_sample(0)
    gen = torch.Generator().manual_seed(0)
    model.train()
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, 2e-3, 2e-4, 50, steps)
        x, y = get_batch(train, 128, 32, generator=gen)                 # (B, T), (B, T)
        logits = model(x)                                               # (B, T, V)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        done = step + 1
        if done % (3 if smoke else 50) == 0 or done in sample_at:
            v = estimate_loss(model, val, 128, 32, 2 if smoke else 10)
            print(f"{done:5d} {loss.item():10.3f} {v:9.3f} {time.time() - t0:5.0f}s")
        if done in sample_at:
            show_sample(done)
    print(f"trained {steps} steps in {time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------
# The 🔬 experiment: does greedy decoding repeat itself more than sampling?
# ---------------------------------------------------------------------------
PROMPTS = [
    "The history of artificial intelligence began",
    "My favourite recipe for a rainy day is",
    "The city council met on Tuesday to discuss",
    "In the year 2050, scientists discovered that",
    "Once upon a time, in a small village by the sea,",
]


def repeated_ngram_fraction(ids, n=4):
    """Fraction of the n-grams in `ids` that already appeared earlier in `ids`.

    0.0 = every 4-token window is new; 0.5 = half of them are repeats.
    """
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    if not grams:
        return 0.0
    seen, repeats = set(), 0
    for g in grams:
        repeats += g in seen
        seen.add(g)
    return repeats / len(grams)


def run_repetition(smoke=False, n_new=100, temps=(0.0, 0.7, 1.0), seeds=(0, 1, 2), out_dir=None):
    banner("🔬 Repeated 4-grams in GPT-2 output: greedy vs temperature sampling")
    tok, model = load_gpt2()
    prompts = PROMPTS[:2] if smoke else PROMPTS
    n_new = 12 if smoke else n_new
    seeds = seeds[:1] if smoke else seeds
    rows, examples = [], {}
    t0 = time.time()
    for temp in temps:
        for pi, prompt in enumerate(prompts):
            for seed in (seeds[:1] if temp == 0 else seeds):           # greedy is deterministic: one run
                new = gpt2_generate(model, tok.encode(prompt), n_new, temperature=temp, seed=seed)
                frac = repeated_ngram_fraction(new, 4)
                rows.append((temp, pi, seed, frac))
                if pi == 0 and seed == seeds[0]:
                    examples[temp] = prompt + tok.decode(new)
    print(f"{len(prompts)} prompts x {n_new} new tokens; sampled settings use seeds {list(seeds)}\n")
    header = "| prompt | " + " | ".join("greedy" if t == 0 else f"T={t}" for t in temps) + " |"
    lines = [header, "|---" * (len(temps) + 1) + "|"]
    for pi in range(len(prompts)):
        cells = []
        for t in temps:
            vals = [r[3] for r in rows if r[0] == t and r[1] == pi]
            cells.append(f"{np.mean(vals):.2f}")
        lines.append(f"| {pi + 1} | " + " | ".join(cells) + " |")
    means = []
    for t in temps:
        vals = [r[3] for r in rows if r[0] == t]
        means.append(np.mean(vals))
    lines.append("| **mean** | " + " | ".join(f"**{m:.2f}**" for m in means) + " |")
    table = "\n".join(lines)
    print("Fraction of 4-token windows that are repeats (0 = no repetition):\n")
    print(table)
    print("\nPer-run values (temperature, prompt, seed, fraction):")
    for t, pi, s, f in rows:
        print(f"  T={t:<4} prompt {pi + 1} seed {s}: {f:.3f}")
    print("\nExample continuations of prompt 1:")
    for t, text in examples.items():
        label = "greedy" if t == 0 else f"T={t}"
        print(f"--- {label} ---\n{text}\n")
    print(f"[{time.time() - t0:.0f} s on CPU]")
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "sampling_table.md").write_text(
            "# Chapter 1 experiment: repeated 4-grams in GPT-2 output\n\n"
            f"GPT-2 small, {len(prompts)} prompts, {n_new} new tokens, seeds {list(seeds)} for sampled rows.\n\n"
            + table + "\n")
        print(f"wrote {out / 'sampling_table.md'}")
    return rows


# ---------------------------------------------------------------------------
# Back-of-envelope: the paper's training compute on the reader's machine (§1.6)
# ---------------------------------------------------------------------------
def run_arithmetic():
    banner("The paper's base model, in FLOPs, on 8 P100s and on one DGX Spark")
    flops = 3.3e18                      # Table 2: training cost of the base model, in FLOPs
    p100 = 9.5e12                       # footnote of Table 2: P100 single-precision rate used by the paper
    spark_bf16 = 97.7e12                # Chapter 28.8: bf16 matmul throughput measured on the Spark
    hours = 12                          # §5.2: base model trained for 12 hours on 8 P100s
    print(f"8 x P100 at the paper's assumed rate: {8 * p100 / 1e12:.0f} TFLOP/s")
    print(f"8 x P100 for {hours} h at that rate : {8 * p100 * hours * 3600:.2e} FLOPs "
          f"(the paper's estimate: {flops:.1e})")
    t = flops / spark_bf16
    print(f"one DGX Spark at its measured bf16 matmul rate ({spark_bf16 / 1e12:.1f} TFLOP/s): "
          f"{t:,.0f} s = {t / 3600:.1f} h")
    for util in (0.5, 0.3):
        print(f"  ... at {util:.0%} of that rate (typical of real training): {t / util / 3600:.1f} h")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["attention", "generate", "train", "repetition", "arithmetic", "all"])
    ap.add_argument("--smoke", action="store_true", help="tiny, seconds-long version (for tests)")
    ap.add_argument("--steps", type=int, default=None, help="(train) number of training steps")
    ap.add_argument("--tokens", type=int, default=100, help="(repetition) new tokens per continuation")
    ap.add_argument("--temps", type=float, nargs="+", default=[0.0, 0.7, 1.0], help="(repetition) temperatures; 0 = greedy")
    ap.add_argument("--out", default=None, help="(repetition) folder to write sampling_table.md into")
    args = ap.parse_args()
    if args.what in ("attention", "all"):
        run_attention()
    if args.what in ("generate", "all"):
        run_generate(args.smoke)
    if args.what in ("train", "all"):
        run_train(args.smoke, args.steps)
    if args.what == "arithmetic":
        run_arithmetic()
    if args.what == "repetition":
        run_repetition(args.smoke, n_new=args.tokens, temps=tuple(args.temps), out_dir=args.out)


if __name__ == "__main__":
    main()
