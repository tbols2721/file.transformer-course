"""
13_interpretability.py -- Look inside trained Transformers and MEASURE what the
heads and layers compute (tutorial chapter 20).

Models examined:
  * GPT-2 small (124M, 12 layers x 12 heads) from Hugging Face, cached locally.
  * The tutorial's own reversal Transformer (retrained here, ~17 s).
  * The tutorial's tiny char-level GPT (retrained here, ~60 s).

Tools implemented (each is a small function you can import):
  attention patterns        get_attentions, plot_head
  head-type detectors       prev_token_score, first_token_score,
                            positional_score (shuffle test), induction_score
  logit lens                residual_stream, logit_lens
  ablation                  ablate_heads (zero or mean), sequence_loss
  probing                   linear_probe
  FFN neurons               mlp_activations, top_contexts

Run (about 2 minutes on 4 CPU threads; prints every number used in the chapter):
    OMP_NUM_THREADS=4 python code/13_interpretability.py
    python code/13_interpretability.py --skip-small     # GPT-2 part only (~15 s)
"""

import argparse
import contextlib
import importlib
import math
import sys
import time
from pathlib import Path

import matplotlib
import torch
import torch.nn as nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformer import (Transformer, TransformerConfig, greedy_decode,  # noqa: E402
                         label_smoothed_loss, make_optimizer_and_scheduler)

torch.manual_seed(0)
ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "tutorial" / "figures"
PAPER_TXT = ROOT / "paper" / "attention_is_all_you_need.txt"

# One blue, light -> dark, for every heatmap (magnitude = one hue).
BLUES = LinearSegmentedColormap.from_list(
    "tut_blues", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]          # categorical slots 1-3
plt.rcParams.update({"figure.dpi": 130, "font.size": 9,
                     "axes.edgecolor": "#c3c2b7", "axes.labelcolor": "#52514e",
                     "xtick.color": "#898781", "ytick.color": "#898781"})


def banner(title):
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


# ============================================================================
# 1. Loading GPT-2 and reading its attention patterns
# ============================================================================
def load_gpt2():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("gpt2")
    # "eager" = the plain PyTorch implementation that can return the weights;
    # fused kernels (sdpa/flash) never materialise the (T, T) matrix.
    model = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="eager").eval()
    return tok, model


@torch.no_grad()
def get_attentions(model, ids):
    """ids: (1, T) -> attention weights (L, H, T, T). Row i = query position,
    column j = key position; each row sums to 1 (Chapter 6.2)."""
    out = model(ids, output_attentions=True)
    return torch.stack([a[0] for a in out.attentions])          # (L, H, T, T)


# ---- head-type detectors ---------------------------------------------------
def prev_token_score(A):
    """Mean attention from position i to position i-1, per head.
    A: (..., T, T) -> (...). 1.0 = always looks exactly one token back."""
    sub = A[..., 1:, :-1]                                         # (..., T-1, T-1)
    return sub.diagonal(dim1=-2, dim2=-1).mean(-1)                # (...)


def first_token_score(A):
    """Mean attention from positions >= 1 to position 0 ("attention sink")."""
    return A[..., 1:, 0].mean(-1)                                 # (...)


def induction_score(A, period):
    """Mean attention from each position t in the second repeat to position
    t - period + 1: the token that FOLLOWED the earlier copy of the current
    token. A: (..., T, T) with T >= 2*period (+ optional prefix).
    1.0 = perfect induction head."""
    T = A.shape[-1]
    t = torch.arange(T - period, T)                               # second repeat
    src = t - period + 1                                          # where it looks
    return A[..., t, src].mean(-1)                                # (...)


@torch.no_grad()
def positional_score(model, ids, n_shuffles=3, seed=0):
    """Positional-vs-content test. Shuffle the tokens (keep length), recompute
    attention, and correlate each head's pattern with the original one over
    the causal (lower-triangular) entries. ~1 = the pattern depends on
    position only; ~0 = it depends on which tokens are present."""
    A0 = get_attentions(model, ids)                               # (L, H, T, T)
    T = ids.shape[1]
    tri = torch.tril(torch.ones(T, T, dtype=torch.bool))
    g = torch.Generator().manual_seed(seed)
    cors = []
    for _ in range(n_shuffles):
        perm = torch.randperm(T, generator=g)
        A1 = get_attentions(model, ids[:, perm])
        x, y = A0[..., tri], A1[..., tri]                         # (L, H, n)
        x = x - x.mean(-1, keepdim=True)
        y = y - y.mean(-1, keepdim=True)
        cors.append((x * y).sum(-1) / (x.norm(dim=-1) * y.norm(dim=-1) + 1e-9))
    return torch.stack(cors).mean(0)                              # (L, H)


# ============================================================================
# 2. The residual stream, the logit lens, ablation
# ============================================================================
@torch.no_grad()
def residual_stream(model, ids):
    """Returns a list of L+1 tensors (T, D): the residual stream entering
    block 0 (token + position embeddings) and after each of the L blocks.
    The last entry is BEFORE the final LayerNorm."""
    captured = []
    hooks = [blk.register_forward_hook(
        lambda m, i, o: captured.append((o[0] if isinstance(o, tuple) else o)[0].detach()))
        for blk in model.transformer.h]
    out = model(ids, output_hidden_states=True)
    for h in hooks:
        h.remove()
    resid = [out.hidden_states[0][0]] + captured
    # Sanity: HF's hidden_states[1..L-1] are the raw block outputs; its LAST
    # entry already has ln_f applied (transformers 5.x), ours does not.
    for l in range(1, len(resid) - 1):
        assert torch.allclose(resid[l], out.hidden_states[l][0], atol=1e-5)
    assert torch.allclose(model.transformer.ln_f(resid[-1]),
                          out.hidden_states[-1][0], atol=1e-5)
    return resid


@torch.no_grad()
def logit_lens(model, resid):
    """Apply the model's own final LayerNorm + unembedding to the residual
    stream at every depth. resid: list of (T, D) -> logits (L+1, T, V)."""
    X = torch.stack(resid)                                        # (L+1, T, D)
    return model.lm_head(model.transformer.ln_f(X))               # (L+1, T, V)


@contextlib.contextmanager
def ablate_heads(model, heads, mode="zero"):
    """Temporarily knock out attention heads. heads: list of (layer, head).
    mode="zero": the head writes nothing into the residual stream.
    mode="mean": the head writes its mean output (over positions) everywhere,
    which removes its position-specific information but keeps its average
    contribution.
    Implementation: a pre-hook on W^O (attn.c_proj) edits that head's slice of
    the concatenated head outputs (Chapter 8.8b: output = sum of per-head
    slices times W^O blocks)."""
    d_head = model.config.n_embd // model.config.n_head
    by_layer = {}
    for l, h in heads:
        by_layer.setdefault(l, []).append(h)
    hooks = []
    for l, hs in by_layer.items():
        def hook(mod, args, hs=hs):
            x = args[0].clone()                                   # (B, T, D)
            for h in hs:
                sl = slice(h * d_head, (h + 1) * d_head)
                if mode == "zero":
                    x[..., sl] = 0
                else:
                    x[..., sl] = x[..., sl].mean(dim=1, keepdim=True)
            return (x,)
        hooks.append(model.transformer.h[l].attn.c_proj.register_forward_pre_hook(hook))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def sequence_loss(model, ids):
    """Per-token cross-entropy of predicting ids[t+1] from ids[:t+1].
    ids: (1, T) -> (T-1,)"""
    logits = model(ids).logits[0, :-1]                            # (T-1, V)
    logp = logits.log_softmax(-1)
    return -logp.gather(1, ids[0, 1:, None])[:, 0]                # (T-1,)


def repeated_random_tokens(vocab, period, seed=0, bos=None):
    """[bos] + R + R where R is `period` random token ids. Returns (1, T)."""
    g = torch.Generator().manual_seed(seed)
    r = torch.randint(0, vocab, (period,), generator=g)
    seq = torch.cat([r, r])
    if bos is not None:
        seq = torch.cat([torch.tensor([bos]), seq])
    return seq[None]


# ============================================================================
# 3. Probing and MLP neurons
# ============================================================================
def linear_probe(X, y, seed=0, l2=1e-2):
    """Logistic-regression probe. X: (N, D) float, y: (N,) in {0,1}.
    Balances the classes (so chance = 50%), standardises features on the
    training split, fits with L-BFGS, returns held-out accuracy and N used."""
    g = torch.Generator().manual_seed(seed)
    pos, neg = (y == 1).nonzero()[:, 0], (y == 0).nonzero()[:, 0]
    n = min(len(pos), len(neg))
    pos = pos[torch.randperm(len(pos), generator=g)[:n]]
    neg = neg[torch.randperm(len(neg), generator=g)[:n]]
    idx = torch.cat([pos, neg])
    idx = idx[torch.randperm(len(idx), generator=g)]
    X, y = X[idx].float(), y[idx].float()
    ntr = int(0.7 * len(idx))
    mu, sd = X[:ntr].mean(0), X[:ntr].std(0) + 1e-6
    X = (X - mu) / sd
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(
            X[:ntr] @ w + b, y[:ntr]) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        acc = (((X[ntr:] @ w + b) > 0).float() == y[ntr:]).float().mean().item()
    return acc, 2 * n


@torch.no_grad()
def run_chunks(model, chunks, mlp_layers=()):
    """Run GPT-2 over a list of token-id lists. Returns
    resid: list over depth of (N, D) residual-stream vectors (N = all tokens),
    mlp:   {layer: (N, d_ff)} post-GELU MLP activations (the 'keys' of 8.11)."""
    mlp = {l: [] for l in mlp_layers}
    hooks = [model.transformer.h[l].mlp.c_proj.register_forward_pre_hook(
        lambda m, args, l=l: mlp[l].append(args[0][0].detach())) for l in mlp_layers]
    resid = None
    for c in chunks:
        r = residual_stream(model, torch.tensor([c]))
        resid = [[x] for x in r] if resid is None else [a + [x] for a, x in zip(resid, r)]
    for h in hooks:
        h.remove()
    return [torch.cat(r) for r in resid], {l: torch.cat(v) for l, v in mlp.items()}


def top_contexts(acts, strs, k=10, width=4):
    """The k tokens with the highest activation, each with a few tokens of
    left context; the firing token is in [brackets]."""
    out = []
    for i in acts.topk(k).indices.tolist():
        ctx = "".join(strs[max(0, i - width):i]) + "[" + strs[i] + "]"
        out.append((round(acts[i].item(), 2), ctx.replace("Ġ", " ")))
    return out


# ============================================================================
# 4. The tutorial's own models
# ============================================================================
def train_reverse(steps=1000, seed=0):
    """Retrain code/02_train_reverse_task.py's model for fewer steps."""
    rev = importlib.import_module("02_train_reverse_task")
    torch.manual_seed(seed)
    cfg = TransformerConfig(src_vocab=rev.VOCAB, tgt_vocab=rev.VOCAB, d_model=64,
                            n_layers=2, n_heads=4, d_ff=256, dropout=0.1, max_len=64)
    model = Transformer(cfg)
    opt, sched = make_optimizer_and_scheduler(model, cfg.d_model, warmup=400, factor=1.0)
    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        src, tgt_in, tgt_out = rev.make_batch(64)
        loss = label_smoothed_loss(model(src, tgt_in), tgt_out, eps=0.1, pad_idx=rev.PAD)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    src, _, tgt_out = rev.make_batch(256)
    pred = greedy_decode(model, src, rev.MAX_LEN + 2, rev.BOS, rev.EOS)[:, 1:]
    exact = sum(rev.show(p.tolist()) == rev.show(t.tolist())
                for p, t in zip(pred, tgt_out)) / len(src)
    print(f"reverse model: {steps} steps in {time.time() - t0:.0f}s, "
          f"exact-match on 256 fresh inputs {exact:.1%}")
    return rev, model


@torch.no_grad()
def reverse_head_stats(rev, model, n=256, seed=1):
    """Per-head statistics on a batch of random inputs (teacher forcing)."""
    torch.manual_seed(seed)
    src, tgt_in, _ = rev.make_batch(n)
    lens = (src != rev.PAD).sum(1)                                # (B,)
    model.eval()
    model(src, tgt_in)
    stats = {}
    B = src.shape[0]
    b = torch.arange(B)
    for l, layer in enumerate(model.encoder.layers):
        A = layer.self_attn.attn                                  # (B, H, S, S)
        last, self_, prev = [], [], []
        for h in range(A.shape[1]):
            # average only over real (non-pad) query positions
            tot_last = tot_self = tot_prev = cnt = cnt_prev = 0.0
            for i in range(B):
                nI = int(lens[i])
                a = A[i, h, :nI, :nI]
                tot_last += a[:, nI - 1].sum().item()
                tot_self += a.diagonal().sum().item()
                tot_prev += a[1:, :-1].diagonal().sum().item()
                cnt += nI
                cnt_prev += nI - 1
            last.append(tot_last / cnt)
            self_.append(tot_self / cnt)
            prev.append(tot_prev / cnt_prev)
        stats[f"enc{l}"] = dict(last=last, self=self_, prev=prev)
    for l, layer in enumerate(model.decoder.layers):
        C = layer.cross_attn.attn                                 # (B, H, T, S)
        anti = []
        for h in range(C.shape[1]):
            tot = cnt = 0.0
            for i in range(B):
                nI = int(lens[i])
                # output step k (0-based, predicting y_{k+1}) should look at
                # input position nI-1-k
                tot += C[i, h, torch.arange(nI), nI - 1 - torch.arange(nI)].sum().item()
                cnt += nI
            anti.append(tot / cnt)
        A = layer.self_attn.attn                                  # (B, H, T, T)
        self_, bos = [], []
        for h in range(A.shape[1]):
            tot_s = tot_b = cnt = 0.0
            for i in range(B):
                nI = int(lens[i]) + 1
                a = A[i, h, :nI, :nI]
                tot_s += a.diagonal().sum().item()
                tot_b += a[:, 0].sum().item()
                cnt += nI
            self_.append(tot_s / cnt)
            bos.append(tot_b / cnt)
        stats[f"dec{l}"] = dict(anti=anti, self=self_, bos=bos)
    return stats


def train_tiny_gpt(steps=500, block=64, batch_size=32, seed=0):
    """Retrain code/03_train_tiny_gpt.py's model (shorter context, fewer steps)."""
    tg = importlib.import_module("03_train_tiny_gpt")
    torch.manual_seed(seed)
    text = " ".join(PAPER_TXT.read_text(encoding="utf-8").split())
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text])
    split = int(0.9 * len(data))
    train, val = data[:split], data[split:]

    def batch(src):
        ix = torch.randint(len(src) - block - 1, (batch_size,))
        x = torch.stack([src[i:i + block] for i in ix])
        y = torch.stack([src[i + 1:i + block + 1] for i in ix])
        return x, y

    model = tg.TinyGPT(len(chars), block_size=block, dropout=0.2)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.98), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(
        (s + 1) / 100, 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))))
    loss_fn = nn.CrossEntropyLoss()
    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        x, y = batch(train)
        loss = loss_fn(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            print(f"  tiny GPT step {step:4d}  train loss {loss.item():.3f}  {time.time() - t0:.0f}s")
    model.eval()
    return model, chars, stoi, val, batch


@torch.no_grad()
def tiny_gpt_attentions(model, x):
    """x: (B, T) -> (L, H, T, T) attention averaged over the batch."""
    model.eval()
    model(x)
    return torch.stack([blk.attn.attn.mean(0) for blk in model.blocks])


def uniform_prev_baseline(T):
    """Previous-token score of a head that attends uniformly over the causal
    window: position t (0-based) spreads 1/(t+1) over t+1 keys."""
    return sum(1.0 / (t + 1) for t in range(1, T)) / (T - 1)


# ============================================================================
# 5. Figures
# ============================================================================
def heat(ax, M, title, xt=None, yt=None, vmax=1.0):
    ax.imshow(M, cmap=BLUES, vmin=0, vmax=vmax, aspect="auto")
    ax.set_title(title, fontsize=9)
    if xt is not None:
        ax.set_xticks(range(len(xt)))
        ax.set_xticklabels(xt, rotation=90, fontsize=6)
    if yt is not None:
        ax.set_yticks(range(len(yt)))
        ax.set_yticklabels(yt, fontsize=6)
    for s in ax.spines.values():
        s.set_visible(False)


def grid(ax, M, title, vmax=1.0, annotate=False):
    heat(ax, M, title, vmax=vmax)
    ax.set_xlabel("head")
    ax.set_ylabel("layer")
    ax.set_xticks(range(M.shape[1]))
    ax.set_yticks(range(M.shape[0]))
    if annotate:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j].item()
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5,
                        color="white" if v > 0.5 * vmax else "#0b0b0b")


# ============================================================================
# main
# ============================================================================
def gpt2_part():
    banner("GPT-2 small: attention patterns and head detectors")
    tok, model = load_gpt2()
    L, H = model.config.n_layer, model.config.n_head
    print(f"layers={L} heads={H} d_model={model.config.n_embd} vocab={model.config.vocab_size}")

    # --- (a) attention patterns on a sentence ------------------------------
    sent = ("Attention is all you need. The Transformer is a model that relies "
            "entirely on attention, and the Transformer trains faster.")
    ids = tok(sent, return_tensors="pt").input_ids                 # (1, T)
    strs = [s.replace("Ġ", " ") for s in tok.convert_ids_to_tokens(ids[0])]
    A = get_attentions(model, ids)                                # (L, H, T, T)
    T = ids.shape[1]
    print(f"sentence: {T} tokens; attention tensor {tuple(A.shape)} (L, H, T, T)")

    prev = prev_token_score(A)                                    # (L, H)
    first = first_token_score(A)                                  # (L, H)
    posc = positional_score(model, ids)                           # (L, H)
    print("\nprevious-token score, top 5 heads (layer, head, score):")
    for v, i in zip(*prev.flatten().topk(5)):
        print(f"  L{i // H}H{i % H}: {v:.3f}")
    print("uniform-causal baseline for this length:", round(uniform_prev_baseline(T), 3))
    print("\nfirst-token (sink) score: mean over all heads = "
          f"{first.mean():.3f}; heads with score > 0.5: {(first > 0.5).sum().item()} / {L * H}")
    print("  per-layer mean:", [round(x, 2) for x in first.mean(1).tolist()])
    print("  top 5 sink heads:")
    for v, i in zip(*first.flatten().topk(5)):
        print(f"  L{i // H}H{i % H}: {v:.3f}")
    print("\npositional score (corr. of pattern with token-shuffled input):")
    print("  top 5 (positional):")
    for v, i in zip(*posc.flatten().topk(5)):
        print(f"  L{i // H}H{i % H}: {v:.3f}")
    print("  bottom 5 (content-dependent):")
    for v, i in zip(*(-posc).flatten().topk(5)):
        print(f"  L{i // H}H{i % H}: {-v:.3f}")
    pl, ph = divmod(prev.flatten().argmax().item(), H)
    print(f"  positional score of the top previous-token head L{pl}H{ph}: {posc[pl, ph]:.3f}")
    sl, sh = divmod(first.flatten().argmax().item(), H)

    # --- (b) induction heads -----------------------------------------------
    banner("GPT-2 small: induction heads (repeated random tokens)")
    period = 50
    seq = repeated_random_tokens(model.config.vocab_size, period, seed=0,
                                 bos=tok.bos_token_id)            # (1, 101)
    nll = sequence_loss(model, seq)                               # (100,)
    first_half, second_half = nll[:period].mean().item(), nll[period:].mean().item()
    print(f"random sequence of {period} tokens, repeated once (prefix <|endoftext|>)")
    print(f"  mean loss, first copy : {first_half:.3f} nats "
          f"(uniform guess over 50257 tokens would be {math.log(50257):.3f})")
    print(f"  mean loss, second copy: {second_half:.3f} nats")
    nll_seeds = []
    for s in range(1, 4):
        n_ = sequence_loss(model, repeated_random_tokens(model.config.vocab_size, period, seed=s,
                                                         bos=tok.bos_token_id))
        nll_seeds.append((n_[:period].mean().item(), n_[period:].mean().item()))
    print("  three more seeds (first, second):", [(round(a, 2), round(b, 2)) for a, b in nll_seeds])

    Ar = get_attentions(model, seq)                               # (L, H, T, T)
    ind = induction_score(Ar, period)                             # (L, H)
    top = ind.flatten().topk(8)
    top_heads = [(int(i) // H, int(i) % H) for i in top.indices]
    print("induction score, top 8 heads:")
    for (l, h), v in zip(top_heads, top.values):
        print(f"  L{l}H{h}: {v:.3f}")
    print(f"  median over all {L * H} heads: {ind.median():.3f}")
    print(f"  previous-token score on the same input, L{pl}H{ph}: {prev_token_score(Ar)[pl, ph]:.3f}")

    # --- (c) ablation --------------------------------------------------------
    banner("GPT-2 small: ablating heads and measuring the repeated-copy loss")
    print(f"{'ablated':<44s} {'first copy':>10s} {'second copy':>11s}")
    print(f"{'nothing':<44s} {first_half:>10.3f} {second_half:>11.3f}")
    rows = {}
    for k in (1, 2, 3, 5):
        for mode in ("zero", "mean"):
            with ablate_heads(model, top_heads[:k], mode):
                n_ = sequence_loss(model, seq)
            name = f"top-{k} induction head{'s' if k > 1 else ''} ({mode})"
            rows[(k, mode)] = (n_[:period].mean().item(), n_[period:].mean().item())
            print(f"{name:<44s} {rows[(k, mode)][0]:>10.3f} {rows[(k, mode)][1]:>11.3f}")
    for mode in ("zero", "mean"):
        with ablate_heads(model, top_heads[:8], mode):
            n_ = sequence_loss(model, seq)
        print(f"{f'top-8 induction heads ({mode})':<44s} {n_[:period].mean():>10.3f} {n_[period:].mean():>11.3f}")
    print("-- one head at a time (mean ablation):")
    for l, h in top_heads[:5]:
        with ablate_heads(model, [(l, h)], "mean"):
            n_ = sequence_loss(model, seq)
        print(f"{f'   L{l}H{h} alone (mean)':<44s} {n_[:period].mean():>10.3f} {n_[period:].mean():>11.3f}")
    print("-- the previous-token half of the circuit:")
    for mode in ("zero", "mean"):
        with ablate_heads(model, [(pl, ph)], mode):
            n_ = sequence_loss(model, seq)
        print(f"{f'previous-token head L{pl}H{ph} ({mode})':<44s} {n_[:period].mean():>10.3f} {n_[period:].mean():>11.3f}")
    with ablate_heads(model, [(pl, ph)] + top_heads[:5], "mean"):
        n_ = sequence_loss(model, seq)
    print(f"{f'L{pl}H{ph} + top-5 induction heads (mean)':<44s} {n_[:period].mean():>10.3f} {n_[period:].mean():>11.3f}")
    # control: 5 random heads with near-zero induction score
    print("-- control: 5 random heads with induction score < 0.05:")
    g = torch.Generator().manual_seed(0)
    low = (ind < 0.05).nonzero()
    ctrl = [tuple(low[i].tolist()) for i in torch.randperm(len(low), generator=g)[:5]]
    print("   control heads:", [f"L{l}H{h}" for l, h in ctrl])
    for mode in ("zero", "mean"):
        with ablate_heads(model, ctrl, mode):
            n_ = sequence_loss(model, seq)
        print(f"{f'   5 control heads ({mode})':<44s} {n_[:period].mean():>10.3f} {n_[period:].mean():>11.3f}")

    # Does the circuit matter on ordinary English? Loss on 128 tokens of the paper.
    text128 = " ".join(PAPER_TXT.read_text(encoding="utf-8").split())
    nat = torch.tensor([tok(text128).input_ids[200:328]])
    base = nll_sentence(model, nat)
    with ablate_heads(model, top_heads[:5], "mean"):
        abl = nll_sentence(model, nat)
    with ablate_heads(model, ctrl, "mean"):
        ctl = nll_sentence(model, nat)
    print(f"\nloss on 128 tokens of the paper's text (mean ablation): intact {base:.3f}, "
          f"top-5 induction heads {abl:.3f}, 5 control heads {ctl:.3f}")

    # --- (d) logit lens ------------------------------------------------------
    banner("GPT-2 small: logit lens")
    prompt = "The Eiffel Tower is in the city of"
    pids = tok(prompt, return_tensors="pt").input_ids
    pstrs = [s.replace("Ġ", " ") for s in tok.convert_ids_to_tokens(pids[0])]
    resid = residual_stream(model, pids)                          # (L+1) x (T, D)
    ll = logit_lens(model, resid)                                 # (L+1, T, V)
    with torch.no_grad():
        true_logits = model(pids).logits[0]
    print("last-layer logit lens == model logits:", torch.allclose(ll[-1], true_logits, atol=1e-4))
    print(f"prompt: {prompt!r}")
    cols = list(range(len(pstrs)))
    print("depth  " + " ".join(f"{pstrs[c].strip()[:9]:>10s}" for c in cols))
    lens_rows = []
    for d in range(ll.shape[0]):
        toks_ = [tok.decode(ll[d, c].argmax()).replace("\n", "\\n") for c in cols]
        p_paris = ll[d, -1].softmax(-1)[tok(" Paris").input_ids[0]].item()
        lens_rows.append((d, toks_, p_paris))
        print(f"{d:>5d}  " + " ".join(f"{t.strip()[:9]:>10s}" for t in toks_) + f"   P(' Paris')={p_paris:.3f}")
    print("(row 0 = embeddings only; row d = after block d-1; row 12 = the model's output)")
    print("norm of the residual stream at the last position, by depth:",
          [round(r[-1].norm().item(), 1) for r in resid])

    # --- (e) probing + MLP neurons ------------------------------------------
    banner("GPT-2 small: linear probes on the residual stream")
    text = " ".join(PAPER_TXT.read_text(encoding="utf-8").split())
    extra = ("The temperature was 21.5 degrees at 9.30 in the morning. Version 2.0 shipped "
             "in 2017, and version 3.1 followed in 2019. The price rose from 4.99 to 5.49 "
             "dollars. Chapter 7 has 12 sections and 3 tables. Pi is about 3.14159. "
             "She paid 100 dollars for 2 tickets. The score was 3.5 out of 5.")
    all_ids = tok(text).input_ids[:128 * 24] + tok(" " + extra).input_ids
    chunks = [all_ids[i:i + 128] for i in range(0, len(all_ids), 128)]
    strs_all = sum((tok.convert_ids_to_tokens(c) for c in chunks), [])
    resid_all, mlp = run_chunks(model, chunks, mlp_layers=(3,))  # (L+1) x (N, D)
    N = len(strs_all)
    print(f"{N} tokens in {len(chunks)} chunks of <=128")
    is_digit = torch.tensor([s.lstrip("Ġ").isdigit() for s in strs_all])
    starts_space = torch.tensor([s.startswith("Ġ") for s in strs_all])
    not_first = torch.tensor([i % 128 != 0 for i in range(N)])   # has a previous token
    prev_digit = torch.cat([torch.tensor([False]), is_digit[:-1]])
    prev_space = torch.cat([torch.tensor([False]), starts_space[:-1]])
    targets = {"current token is a number": is_digit,
               "PREVIOUS token is a number": prev_digit,
               "PREVIOUS token starts a word": prev_space}
    probe_acc = {}
    for name, y in targets.items():
        accs, n_used = [], 0
        for d in range(len(resid_all)):
            a, n_used = linear_probe(resid_all[d][not_first], y[not_first].long())
            accs.append(a)
        probe_acc[name] = accs
        print(f"{name} ({n_used} balanced examples, 30% held out), accuracy by depth 0..12:")
        print("  " + " ".join(f"{a:.2f}" for a in accs))

    banner("GPT-2 small: one MLP neuron")
    layer = 3
    acts = mlp[layer]                                             # (N, 3072)
    freq = (acts > 1.0).float().mean(0)
    mx = acts.max(0).values
    cand = ((freq > 0.002) & (freq < 0.03)).nonzero()[:, 0]
    best = cand[mx[cand].topk(5).indices]
    print(f"layer {layer} MLP: {acts.shape[1]} neurons. Candidates that fire rarely "
          f"(0.2%-3% of tokens > 1.0) but strongly, by max activation:")
    for n_ in best.tolist():
        print(f"  neuron {n_}: max {mx[n_]:.2f}, fires on {freq[n_]:.1%} of tokens; top-4:",
              [c for _, c in top_contexts(acts[:, n_], strs_all, k=4)])
    neuron = 548
    print(f"\nchosen for the chapter: layer {layer} neuron {neuron} "
          f"(max {mx[neuron]:.2f}, fires on {freq[neuron]:.1%} of tokens)")
    for v, c in top_contexts(acts[:, neuron], strs_all, k=12):
        print(f"  {v:6.2f}  {c!r}")
    # digits after a '.' vs other digits vs non-digits
    prev_dot = torch.cat([torch.tensor([False]),
                          torch.tensor([s.endswith(".") for s in strs_all[:-1]])])
    a = acts[:, neuron]
    print(f"  mean activation: digit after '.': {a[is_digit & prev_dot].mean():.2f} "
          f"(n={int((is_digit & prev_dot).sum())}), other digits: {a[is_digit & ~prev_dot].mean():.2f} "
          f"(n={int((is_digit & ~prev_dot).sum())}), non-digits: {a[~is_digit].mean():.2f}")
    print("  activation on the extra English sentence's numbers:")
    off = N - len(tok(" " + extra).input_ids)
    print("   ", [(strs_all[i].replace("Ġ", " "), round(a[i].item(), 2))
                  for i in range(off, N) if is_digit[i]])

    # --- figures -------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
    heat(ax[0], A[pl, ph], f"L{pl}H{ph}: previous-token head", strs, strs)
    heat(ax[1], A[sl, sh], f"L{sl}H{sh}: attention sink (first token)", strs, strs)
    il, ih = top_heads[0]
    heat(ax[2], A[il, ih], f"L{il}H{ih}: induction head", strs, strs)
    fig.suptitle("GPT-2 small attention patterns (row = query token, column = key token)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "interp_gpt2_heads.png")

    fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.2))
    grid(ax[0], prev, "previous-token score", annotate=True)
    grid(ax[1], first, "first-token (sink) score", annotate=True)
    grid(ax[2], posc.clamp(min=0), "positional score (shuffle test)", annotate=True)
    fig.tight_layout()
    fig.savefig(FIG / "interp_head_scores.png")

    fig, ax = plt.subplots(1, 2, figsize=(9, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    grid(ax[0], ind, f"induction score (period {period})", annotate=True)
    ax[1].plot(range(1, 2 * period + 1), nll.tolist(), color=SERIES[0], lw=1.2)
    ax[1].axvline(period + 0.5, color="#898781", lw=0.8, ls="--")
    ax[1].set_xlabel("position in sequence")
    ax[1].set_ylabel("loss (nats)")
    ax[1].set_title("per-token loss: random tokens, then the same again", fontsize=9)
    ax[1].text(period * 0.5, nll.max().item() * 0.95, "first copy", ha="center", color="#52514e")
    ax[1].text(period * 1.5, nll.max().item() * 0.95, "second copy", ha="center", color="#52514e")
    ax[1].grid(color="#e1e0d9", lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "interp_induction.png")

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for (name, accs), c in zip(probe_acc.items(), SERIES):
        ax.plot(range(13), accs, marker="o", ms=4, lw=1.6, color=c, label=name)
    ax.axhline(0.5, color="#898781", lw=0.8, ls="--")
    ax.text(12.2, 0.505, "chance", fontsize=7, color="#898781", ha="right")
    ax.set_xlabel("depth (0 = embeddings, d = after block d-1)")
    ax.set_ylabel("held-out probe accuracy")
    ax.set_ylim(0.45, 1.02)
    ax.set_xticks(range(13))
    ax.grid(color="#e1e0d9", lw=0.5)
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("What a linear probe can read from GPT-2's residual stream", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "interp_probe.png")
    return dict(prev=prev, first=first, ind=ind, top_heads=top_heads, probe=probe_acc)


@torch.no_grad()
def nll_sentence(model, ids):
    return sequence_loss(model, ids).mean().item()


def small_models_part():
    banner("Reversal Transformer (chapter 9 / code 02): what the heads do")
    rev, model = train_reverse(steps=1000)
    stats = reverse_head_stats(rev, model)
    for name, s in stats.items():
        print(f"{name}:")
        for k, v in s.items():
            print(f"   {k:<5s} " + " ".join(f"h{h}={x:.2f}" for h, x in enumerate(v)))
    print("(enc: last = attention to the last input digit, self = to itself, prev = to i-1;"
          " dec: anti = cross-attention to the mirror position, self/bos = self-attention"
          " to itself / to <bos>)")
    # figure: example 1..6
    src = torch.tensor([[rev.OFFSET + d for d in [1, 2, 3, 4, 5, 6]]])
    ys = greedy_decode(model, src, rev.MAX_LEN + 2, rev.BOS, rev.EOS)
    model.eval()
    with torch.no_grad():
        model(src, ys)
    print("greedy output for 1 2 3 4 5 6:", rev.show(ys[0, 1:].tolist()))
    cross = model.decoder.layers[1].cross_attn.attn[0]            # (H, T, S)
    enc1 = model.encoder.layers[1].self_attn.attn[0]              # (H, S, S)
    in_lab = [str(d) for d in range(1, 7)]
    out_lab = [f"step{i + 1}" for i in range(cross.shape[1])]
    fig, ax = plt.subplots(2, 4, figsize=(11, 5.6))
    for h in range(4):
        heat(ax[0, h], cross[h], f"decoder L1 cross-attn head {h}", in_lab, out_lab)
        heat(ax[1, h], enc1[h], f"encoder L1 self-attn head {h}", in_lab, in_lab)
    print("encoder L1 attention to the last digit on this example, per head:",
          [round(enc1[h, :, -1].mean().item(), 2) for h in range(4)])
    fig.suptitle("Reversal Transformer on input 1 2 3 4 5 6 (rows = query, cols = key)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "interp_reverse_heads.png")

    banner("Tiny char GPT (code 03): do previous-token heads form in ~1 minute?")
    tiny, chars, stoi, val, batch = train_tiny_gpt(steps=500, block=64)
    torch.manual_seed(1)
    x, _ = batch(val)                                             # (32, 64)
    A = tiny_gpt_attentions(tiny, x)                              # (L, H, T, T)
    prev = prev_token_score(A)
    print("previous-token score (rows = layers 0-3, cols = heads 0-3), averaged over 32 val windows:")
    for l in range(prev.shape[0]):
        print(f"  layer {l}: " + " ".join(f"{v:.2f}" for v in prev[l].tolist()))
    print(f"  uniform-causal baseline for T=64: {uniform_prev_baseline(64):.3f}")
    print(f"  first-token score, per layer mean: {[round(v, 2) for v in first_token_score(A).mean(1).tolist()]}")
    # offset profile of the strongest head
    bl, bh = divmod(prev.flatten().argmax().item(), prev.shape[1])
    prof = [A[bl, bh].diagonal(-k)[8:].mean().item() for k in range(0, 8)]
    print(f"  L{bl}H{bh} mean attention at offset 0..7 (query positions >= 8): "
          + " ".join(f"{p:.2f}" for p in prof))
    # induction test on the tiny model
    period = 20
    seqc = repeated_random_tokens(len(chars), period, seed=0)      # (1, 40)
    with torch.no_grad():
        logits = tiny(seqc)[0, :-1]
        nllc = -logits.log_softmax(-1).gather(1, seqc[0, 1:, None])[:, 0]
    print(f"  repeated random characters (period {period}): loss first copy {nllc[:period].mean():.3f}, "
          f"second copy {nllc[period:].mean():.3f} (uniform = {math.log(len(chars)):.3f})")
    indc = induction_score(tiny_gpt_attentions(tiny, seqc), period)
    print(f"  max induction score over heads: {indc.max():.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    grid(ax[0], prev, "tiny GPT: previous-token score (500 steps)", vmax=0.5, annotate=True)
    ax[1].bar(range(8), prof, color=SERIES[0], width=0.7)
    ax[1].set_xlabel("offset k (attention from t to t-k)")
    ax[1].set_ylabel("mean attention")
    ax[1].set_title(f"L{bl}H{bh}: attention by relative offset", fontsize=9)
    ax[1].grid(axis="y", color="#e1e0d9", lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "interp_tinygpt.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-small", action="store_true", help="GPT-2 analyses only")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    gpt2_part()
    print(f"\n[GPT-2 part done in {time.time() - t0:.0f}s]")
    if not args.skip_small:
        small_models_part()
    print(f"\n[total {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
