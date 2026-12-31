"""
19_moe_rag_agents.py -- Chapter 35: After the paper II: reasoning, agents, retrieval
and mixture-of-experts. Every number and figure quoted in
tutorial/35_reasoning_agents_rag_moe.md comes from running this file.

Run:
    OMP_NUM_THREADS=4 python code/19_moe_rag_agents.py                  # all stages, ~8 min on 4 CPU threads (+~5 min to embed the index the first time)
    OMP_NUM_THREADS=4 python code/19_moe_rag_agents.py --quick          # shorter runs, figures get a _quick suffix
    OMP_NUM_THREADS=4 python code/19_moe_rag_agents.py --stage moe      # one stage only

Stages (--stage, default "all"):
    moe       : MoEFFN as a drop-in for the lab GPT's SwiGLU; dense vs MoE (E=4, top-1/top-2) at equal
                active and equal total parameters on the library's text; routing statistics with and without
                the Switch load-balancing loss; DeepSeek-V3's auxiliary-loss-free bias; FLOPs per token
    upcycle   : sparse upcycling: MoE initialised from the trained dense checkpoint vs MoE from scratch
    rag       : retrieval over the tutorial's own paper/ library (pdftotext -> chunks -> MiniLM embeddings
                + a tiny BM25), recall@1/5 on 20 hand-written questions, generation with Qwen3-0.6B
    react     : chain-of-thought vs direct answers on Qwen3-0.6B (tiny sample), and a minimal ReAct agent
                with a calculator and a lookup tool over the RAG index (Qwen3-0.6B, or a scripted stub)
    r1        : the Chapter 24 GRPO loop (imported from 16_post_training.py) on 2-digit addition with a
                verifiable reward; reward, accuracy and response length during RL; self-consistency;
                rejection-sampling distillation into a fresh copy
    platonic  : mutual k-NN alignment between the Chapter 26 ViT and CNN on MNIST as training proceeds
    timeline  : the 2017 -> 2025 timeline figure (no computation)

Data and caches live under $TUTORIAL_DATA (default ~/.cache/tutorial_data): rag_index/ (extracted
text, chunk table, MiniLM embeddings) and MNIST/. Nothing is written into the repository except the
figures in tutorial/figures/. Hugging Face models (sentence-transformers/all-MiniLM-L6-v2, ~90 MB, and
Qwen/Qwen3-0.6B, ~1.2 GB) are downloaded into ~/.cache/huggingface on first use; every stage that
needs them degrades gracefully (and says so) when they are unavailable.

Shape letters as in the rest of the tutorial: B batch, T tokens per sequence, N = B*T tokens in a
batch, D d_model, E number of experts, k experts per token, V vocabulary.
"""
import argparse
import ast
import importlib
import json
import math
import operator
import os
import re
import subprocess
import sys
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                  # code/16_post_training.py, code/18_vision_transformer.py
sys.path.insert(0, str(HERE / "lab_gpt"))      # code/lab_gpt/my_gpt.py
from my_gpt import GPT, GPTConfig, SwiGLU  # noqa: E402
from train_gpt import CharTokenizer, load_text, lr_at, make_optimizer, split_data  # noqa: E402


def get_batch(data, block_size, batch_size, generator=None):
    """Random (B, T) windows and their shifted targets, with the window range this chapter's numbers
    were recorded with: starts 0..N-T-2. Chapter 19's `train_gpt.get_batch` later widened the range
    by one (sampler v2, starts 0..N-T-1, adding the last legal window). One extra start changes every
    seeded draw, so Chapter 35 (and code/research/experiments/ch35_balance.py, which reuses
    train_lm) keeps its own copy. One window out of tens of thousands or more is irrelevant to what
    the model learns."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=generator)  # (B,)
    x = torch.stack([data[i:i + block_size] for i in ix])                               # (B, T)
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])                       # (B, T)
    return x, y


FIG_DIR = HERE.parent / "tutorial" / "figures"
FIG_SUFFIX = ""                                # "--quick" writes <name>_quick.png
PAPER_DIR = HERE.parent / "paper"
PAPER_TXT = PAPER_DIR / "attention_is_all_you_need.txt"
DATA_ROOT = Path(os.environ.get("TUTORIAL_DATA", "~/.cache/tutorial_data")).expanduser()
RAG_DIR = DATA_ROOT / "rag_index"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "Qwen/Qwen3-0.6B"

BLUE, ORANGE, AQUA, YELLOW, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8e5bd8"
MUTED, GRID, INK = "#898781", "#e1e0d9", "#333333"
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})


def fig_path(name):
    stem, ext = name.rsplit(".", 1)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    return FIG_DIR / f"{stem}{FIG_SUFFIX}.{ext}"


def banner(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# ===========================================================================
# 0. Worked examples (the by-hand numbers quoted in the chapter)
# ===========================================================================
def worked_examples():
    banner("35.2-35.4  Worked examples: routing one token, the balance loss, capacity")
    torch.set_printoptions(precision=4, sci_mode=False)
    logits = torch.tensor([1.0, 0.2, -0.5, 0.3])                      # x W_g for one token, E = 4
    p = logits.softmax(-1)
    print(f"router logits x W_g = {[round(v, 2) for v in logits.tolist()]}")
    print(f"p = softmax        = {[round(v, 4) for v in p.tolist()]}  (sum {p.sum():.4f})")
    print(f"top-1 (Switch): expert {int(p.argmax())}, gate = p_max = {p.max():.4f}; output = {p.max():.4f} * FFN_{int(p.argmax())}(x)")
    top2 = logits.topk(2)
    w = top2.values.softmax(-1)
    print(f"top-2 (Mixtral): experts {top2.indices.tolist()}, weights softmax({[round(v, 2) for v in top2.values.tolist()]}) = "
          f"{[round(v, 4) for v in w.tolist()]} (sum {w.sum():.4f}); the other two experts are not computed")
    # balance loss on a batch of 4 tokens
    for name, L in [("uniform first choices, uniform P", torch.tensor([[2., 0, 0, 0], [0, 2., 0, 0], [0, 0, 2., 0], [0, 0, 0, 2.]])),
                    ("all four tokens to expert 0", torch.tensor([[2., 0, 0, 0]] * 4)),
                    ("confident, 3 of 4 to expert 0", torch.tensor([[6., 0, 0, 0]] * 3 + [[0, 6., 0, 0]]))]:
        probs = L.softmax(-1)
        f = F.one_hot(probs.argmax(-1), 4).float().mean(0)
        P = probs.mean(0)
        print(f"   {name:34s} f = {[round(v, 3) for v in f.tolist()]}  P = {[round(v, 3) for v in P.tolist()]}  "
              f"E*sum f_i P_i = {M_balance(f, P):.4f}")
    print(f"   capacity (Switch eq. 3): 64 tokens, 4 experts, capacity factor 1.25 -> {math.ceil(64 / 4 * 1.25)} tokens per expert; "
          f"a batch sending 24 tokens to one expert drops {24 - math.ceil(64 / 4 * 1.25)} of them")


def M_balance(f, P):
    return float(len(f) * (f * P).sum())


# ===========================================================================
# 1. Mixture-of-experts: a drop-in for the lab GPT's SwiGLU
# ===========================================================================
class MoEFFN(nn.Module):
    """E expert SwiGLUs + a linear router. Replaces `Block.ffn` of code/lab_gpt/my_gpt.py.

    Routing (Shazeer 2017 eq. 2; Switch; Mixtral): logits = x W_g (N, E); p = softmax(logits).
      top-1 (Switch): the token goes to expert i* = argmax p and its output is scaled by p_{i*}.
      top-k, k >= 2 (Mixtral): softmax over the k selected logits gives k weights that sum to 1.
    Load balancing (Switch eq. 4-6): aux = alpha * E * sum_i f_i P_i, f_i = fraction of tokens whose
      first choice is i (not differentiable), P_i = mean router probability of i (differentiable).
    Router z-loss (ST-MoE): z_alpha * mean_x (logsumexp logits(x))^2, keeps the logits small.
    Capacity (GShard/Switch eq. 3): each expert takes at most capacity_factor * N*k/E tokens per batch;
      the rest are "dropped": their FFN output is zero and the residual stream carries them unchanged.
    Shared experts (DeepSeek-V3 eq. 12): n_shared SwiGLUs that every token always goes through.
    Auxiliary-loss-free balancing (DeepSeek-V3 eq. 16): a per-expert bias b_i added to the routing
      scores for the top-k choice only (never to the weights); update_bias() moves it after each step.
    """

    def __init__(self, d_model, d_ff, n_experts, top_k=1, n_shared=0, capacity_factor=None,
                 balance_alpha=0.01, z_alpha=0.0):
        super().__init__()
        assert 1 <= top_k <= n_experts
        self.E, self.k = n_experts, top_k
        self.capacity_factor, self.balance_alpha, self.z_alpha = capacity_factor, balance_alpha, z_alpha
        self.router = nn.Linear(d_model, n_experts, bias=False)        # W_g: (D, E)
        self.experts = nn.ModuleList([SwiGLU(d_model, d_ff) for _ in range(n_experts)])
        self.shared = nn.ModuleList([SwiGLU(d_model, d_ff) for _ in range(n_shared)])
        self.register_buffer("bias", torch.zeros(n_experts), persistent=False)   # b_i, routing only
        self.aux_loss = torch.zeros(())
        self.last_fraction = None                                     # (E,) fraction of routed slots
        self.last_dropped = 0.0

    def route(self, h):
        """h: (N, D) -> logits (N, E), probs (N, E), chosen experts (N, k), weights (N, k)."""
        logits = self.router(h)                                       # (N, E)
        probs = logits.softmax(-1)                                    # (N, E)
        _, idx = (logits + self.bias).topk(self.k, dim=-1)            # (N, k) routing may use the bias
        if self.k == 1:
            w = probs.gather(-1, idx)                                 # (N, 1) Switch: scale by p_i*
        else:
            w = logits.gather(-1, idx).softmax(-1)                    # (N, k) Mixtral: softmax(TopK)
        return logits, probs, idx, w

    def forward(self, x):
        B, T, D = x.shape
        h = x.reshape(-1, D)                                          # (N, D), N = B*T
        N = h.size(0)
        logits, probs, idx, w = self.route(h)
        out = torch.zeros_like(h)                                     # (N, D)
        counts = torch.zeros(self.E)
        dropped = 0
        cap = None if self.capacity_factor is None else int(math.ceil(self.capacity_factor * N * self.k / self.E))
        for e, expert in enumerate(self.experts):
            rows, slot = (idx == e).nonzero(as_tuple=True)            # tokens (and which choice) sent to e
            counts[e] = rows.numel()
            if rows.numel() == 0:
                continue
            if cap is not None and rows.numel() > cap:                # token dropping, in batch order
                dropped += rows.numel() - cap
                rows, slot = rows[:cap], slot[:cap]
            out.index_add_(0, rows, w[rows, slot][:, None] * expert(h[rows]))  # (n_e, D) scaled outputs
        for expert in self.shared:
            out = out + expert(h)                                     # shared experts: every token
        # --- statistics and auxiliary losses ---------------------------------------------------
        first = F.one_hot(idx[:, 0], self.E).float()                  # (N, E) first choice
        f = first.mean(0)                                             # (E,) fraction of tokens per expert
        P = probs.mean(0)                                             # (E,) mean router probability
        self.aux_loss = self.balance_alpha * self.E * (f * P).sum()
        if self.z_alpha > 0:
            self.aux_loss = self.aux_loss + self.z_alpha * logits.logsumexp(-1).pow(2).mean()
        self.last_fraction = (counts / (N * self.k)).detach()         # share of routed slots per expert
        self.last_dropped = dropped / (N * self.k)
        return out.view(B, T, D)

    @torch.no_grad()
    def update_bias(self, gamma):
        """DeepSeek-V3 (§2.1.2): after a step, b_i -= gamma if expert i was overloaded, += gamma if under."""
        target = 1.0 / self.E
        self.bias -= gamma * torch.sign(self.last_fraction - target)


def balance_loss(logits, alpha=1.0):
    """Switch Transformer eq. 4-6 on router logits (N, E): alpha * E * sum_i f_i P_i."""
    E = logits.size(-1)
    probs = logits.softmax(-1)
    f = F.one_hot(probs.argmax(-1), E).float().mean(0)
    P = probs.mean(0)
    return alpha * E * (f * P).sum()


def make_model(vocab_size, d_ff=352, moe=None, max_seq_len=128):
    """The Chapter 19 lab GPT (d=128, 4 layers, 4 heads, 2 KV heads); moe=dict(...) swaps every block's FFN."""
    cfg = GPTConfig(vocab_size=vocab_size, d_model=128, n_layers=4, n_heads=4, n_kv_heads=2,
                    d_ff=d_ff, max_seq_len=max_seq_len)
    model = GPT(cfg)
    if moe is not None:
        for block in model.blocks:
            block.ffn = MoEFFN(cfg.d_model, moe["d_ff"], moe["E"], top_k=moe["k"],
                               n_shared=moe.get("n_shared", 0), capacity_factor=moe.get("capacity"),
                               balance_alpha=moe.get("alpha", 0.01), z_alpha=moe.get("z_alpha", 0.0))
            for name, p in block.ffn.named_parameters():
                if p.dim() == 2:
                    nn.init.normal_(p, 0.0, 0.02)
                if name.endswith("w2.weight"):
                    nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg.n_layers))
    return model


def upcycle(dense, E, k, noise_std=0.0, alpha=0.01, seed=0):
    """Sparse upcycling (Komatsuzaki et al. 2022, Fig. 1): copy every weight of the dense model, replace each
    FFN by E identical copies of it (+ optional Gaussian noise) and a freshly initialised router."""
    g = torch.Generator().manual_seed(seed)
    moe = clone(dense)
    for block in moe.blocks:
        ffn = block.ffn
        new = MoEFFN(dense.cfg.d_model, ffn.w1.out_features, E, top_k=k, balance_alpha=alpha)
        for expert in new.experts:
            expert.load_state_dict(ffn.state_dict())
            if noise_std > 0:
                for p in expert.parameters():
                    p.data.add_(torch.randn(p.shape, generator=g) * noise_std)
        nn.init.normal_(new.router.weight, 0.0, 0.02)
        block.ffn = new
    return moe


def clone(model):
    """deepcopy of a lab GPT; drops the cached attention maps (non-leaf tensors) that block deepcopy."""
    for block in model.blocks:
        if hasattr(block.attn, "attn_weights"):
            block.attn.attn_weights = None
    return deepcopy(model)


def count_params(model, active=False):
    """Total parameters, or the parameters a single token actually uses (shared + k of E experts + router)."""
    total = sum(p.numel() for p in model.parameters())
    if not active:
        return total
    for block in model.blocks:
        ffn = block.ffn
        if isinstance(ffn, MoEFFN):
            per_expert = sum(p.numel() for p in ffn.experts[0].parameters())
            total -= (ffn.E - ffn.k) * per_expert
    return total


def ffn_flops_per_token(model):
    """Forward matmul FLOPs per token in the FFNs (2 per multiply-add), as a function of active experts."""
    flops = 0
    for block in model.blocks:
        ffn = block.ffn
        if isinstance(ffn, MoEFFN):
            per_expert = sum(p.numel() for p in ffn.experts[0].parameters())
            flops += 2 * (ffn.k * per_expert + len(ffn.shared) * per_expert + ffn.router.weight.numel())
        else:
            flops += 2 * sum(p.numel() for p in ffn.parameters())
    return flops


def moe_aux(model):
    return sum(b.ffn.aux_loss for b in model.blocks if isinstance(b.ffn, MoEFFN))


@torch.no_grad()
def estimate_loss(model, data, block, batch, n_batches=8, seed=123):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(data, block, batch, generator=g)
        losses.append(F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item())
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def routing_fractions(model, data, block, batch, n_batches=8, seed=123):
    """Per layer: fraction of routed slots per expert over n_batches validation batches."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    fr = [torch.zeros(b.ffn.E) for b in model.blocks if isinstance(b.ffn, MoEFFN)]
    for _ in range(n_batches):
        x, _ = get_batch(data, block, batch, generator=g)
        model(x)
        for i, b in enumerate([b for b in model.blocks if isinstance(b.ffn, MoEFFN)]):
            fr[i] += b.ffn.last_fraction
    model.train()
    return [(f / n_batches).tolist() for f in fr]


def train_lm(model, train, val, steps, block=64, batch=32, lr=2e-3, eval_every=50, label="", gamma=None,
             log=True):
    """Chapter 19's loop in miniature (AdamW groups, warmup+cosine, clipping) + the MoE auxiliary losses.
    gamma: bias update speed for auxiliary-loss-free balancing (None = off). Returns history and stats."""
    opt = make_optimizer(model, lr, weight_decay=0.1)
    g = torch.Generator().manual_seed(0)
    model.train()
    hist, t0 = [], time.time()
    for step in range(steps):
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, lr, lr / 10, warmup=min(50, steps // 5), total_steps=steps)
        x, y = get_batch(train, block, batch, generator=g)            # (B, T), (B, T)
        logits = model(x)                                             # (B, T, V)
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss = ce + moe_aux(model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if gamma is not None:
            for b in model.blocks:
                if isinstance(b.ffn, MoEFFN):
                    b.ffn.update_bias(gamma)
        if (step + 1) % eval_every == 0 or step == 0 or step == steps - 1:
            v = estimate_loss(model, val, block, batch)
            hist.append((step + 1, ce.item(), v))
            if log:
                print(f"   [{label}] step {step + 1:4d}  train {ce.item():.3f}  val {v:.3f}  ({time.time() - t0:.0f}s)")
    return dict(hist=hist, seconds=time.time() - t0, val=hist[-1][2])


_LM_CACHE = {}


LM_CHARS = 3_000_000     # characters of library text used for the language-model experiments


def load_paper_text():
    """Character-level training text: the pdftotext output of the paper/ library (ASCII only, whitespace
    collapsed), truncated to LM_CHARS characters. The single 2017 paper (39,652 characters) is too small:
    300 steps of 32 x 64 tokens is 17 epochs of it and every model overfits (a development run: the dense
    model's validation loss rose from 2.34 to 2.62 when training continued). 3M characters is < 1 epoch."""
    if "data" not in _LM_CACHE:
        docs, _, _, _ = extract_library()
        text = " ".join(docs[k] for k in sorted(docs))
        text = re.sub(r"[^\x20-\x7e]", " ", text)                     # printable ASCII only
        text = " ".join(text.split())[:LM_CHARS]
        tok = CharTokenizer(sorted(set(text)))
        train, val = split_data(tok.encode(text))
        _LM_CACHE["data"] = (tok, train, val, len(text))
    return _LM_CACHE["data"]


def stage_moe(quick):
    banner("35.2-35.5  Mixture-of-experts: dense vs MoE on the library text")
    tok, train, val, n_chars = load_paper_text()
    steps = 120 if quick else 300
    block, batch = 64, 32
    print(f"library text: {n_chars:,} characters, vocab {tok.vocab_size}; train {len(train):,} / val {len(val):,} tokens; "
          f"{steps} steps x {batch} x {block} = {steps * batch * block:,} tokens per run")
    # name -> (d_ff, moe-config, bias gamma)
    configs = {
        "dense (d_ff=352)": (352, None, None),
        "MoE E=4 top-1, d_ff=352  [= active]": (None, dict(E=4, k=1, d_ff=352, alpha=0.01), None),
        "MoE E=4 top-2, d_ff=176  [= active]": (None, dict(E=4, k=2, d_ff=176, alpha=0.01), None),
        "MoE E=4 top-1, d_ff=88   [= total]": (None, dict(E=4, k=1, d_ff=88, alpha=0.01), None),
        "MoE E=4 top-2, d_ff=88   [= total]": (None, dict(E=4, k=2, d_ff=88, alpha=0.01), None),
        "MoE E=4 top-1, d_ff=352, alpha=0 (no balance loss)": (None, dict(E=4, k=1, d_ff=352, alpha=0.0), None),
        "MoE E=4 top-1, d_ff=352, alpha=0 + bias (aux-loss-free)": (None, dict(E=4, k=1, d_ff=352, alpha=0.0), 0.01),
    }
    results = {}
    for name, (d_ff, moe, gamma) in configs.items():
        torch.manual_seed(0)
        model = make_model(tok.vocab_size, d_ff=d_ff or 352, moe=moe)
        total, active = count_params(model), count_params(model, active=True)
        r = train_lm(model, train, val, steps, block, batch, label=name.split("  [")[0], gamma=gamma,
                     log=False)
        r.update(total=total, active=active, ffn_flops=ffn_flops_per_token(model),
                 fractions=routing_fractions(model, val, block, batch) if moe else None)
        results[name] = r
        fr = ""
        if moe:
            fr = "  tokens/expert (layer 0..3): " + "; ".join(
                " ".join(f"{f:.2f}" for f in layer) for layer in r["fractions"])
        print(f"   {name:58s} total {total:9,d}  active {active:9,d}  FFN FLOPs/token {r['ffn_flops']:9,d}  "
              f"val {r['val']:.3f}  {r['seconds']:4.0f}s{fr}")
        if name.startswith("dense"):
            _LM_CACHE["dense"] = clone(model)
            _LM_CACHE["dense_hist"] = r["hist"]
    print("\n   --- summary (val loss in nats/char after the same number of steps) ---")
    print(f"   {'model':58s} {'total':>9s} {'active':>9s} {'FFN FLOPs/tok':>13s} {'val':>6s} {'max frac':>8s} {'wall':>5s}")
    for name, r in results.items():
        mx = max(max(l) for l in r["fractions"]) if r["fractions"] else float("nan")
        print(f"   {name:58s} {r['total']:9,d} {r['active']:9,d} {r['ffn_flops']:13,d} {r['val']:6.3f} {mx:8.2f} {r['seconds']:4.0f}s")
    fig_moe(results)
    _LM_CACHE["moe_results"] = results
    return results


def fig_moe(results):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    colors = [BLUE, ORANGE, AQUA, YELLOW, PURPLE, "#555555", "#b0a0c0"]
    ax = axes[0]
    for (name, r), c in zip(results.items(), colors):
        xs = [h[0] for h in r["hist"]]
        ys = [h[2] for h in r["hist"]]
        ax.plot(xs, ys, color=c, lw=1.6, label=name.split("  [")[0].replace(", alpha=0 + bias (aux-loss-free)", " + bias").replace(", alpha=0 (no balance loss)", ", alpha=0"))
    late = [h[2] for r in results.values() for h in r["hist"] if h[0] >= 50]
    ax.set_ylim(min(late) - 0.05, max(late) + 0.05)
    ax.set_xlim(left=40)
    ax.set_xlabel("training step")
    ax.set_ylabel("validation loss (nats/char)")
    ax.set_title("dense vs MoE on the library text")
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    for ax, key, title in [(axes[1], "MoE E=4 top-1, d_ff=352  [= active]", "with balance loss (alpha=0.01)"),
                           (axes[2], "MoE E=4 top-1, d_ff=352, alpha=0 (no balance loss)", "without balance loss (alpha=0)")]:
        fr = np.array(results[key]["fractions"])                      # (layers, E)
        L, E = fr.shape
        x = np.arange(L)
        bottom = np.zeros(L)
        for e in range(E):
            ax.bar(x, fr[:, e], bottom=bottom, color=colors[e], width=0.6, edgecolor="white", linewidth=1.5,
                   label=f"expert {e}")
            bottom += fr[:, e]
        ax.axhline(1 / E, color=INK, lw=0.8, ls="--")
        ax.set_xticks(x, [f"layer {i}" for i in x])
        ax.set_ylim(0, 1)
        ax.set_ylabel("fraction of tokens")
        ax.set_title(title)
        if ax is axes[1]:
            ax.legend(fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_path("moe_routing.png"))
    plt.close(fig)


def stage_upcycle(quick):
    banner("35.6  Sparse upcycling: MoE initialised from the dense checkpoint")
    tok, train, val, _ = load_paper_text()
    s1 = 120 if quick else 300
    s2 = 120 if quick else 300
    block, batch = 64, 32
    if "dense" not in _LM_CACHE:
        torch.manual_seed(0)
        dense = make_model(tok.vocab_size)
        r = train_lm(dense, train, val, s1, block, batch, label="dense", log=False)
        _LM_CACHE["dense"], _LM_CACHE["dense_hist"] = clone(dense), r["hist"]
    dense = _LM_CACHE["dense"]
    v0 = estimate_loss(dense, val, block, batch)
    print(f"dense checkpoint after {s1} steps: val {v0:.3f}")
    # exactness check: copies + fresh router, top-2 renormalised weights -> identical function
    up0 = upcycle(dense, E=4, k=2, noise_std=0.0)
    x, _ = get_batch(val, block, batch, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        diff = (up0(x) - dense(x)).abs().max().item()
    print(f"upcycled (no noise) vs dense logits, max |diff| = {diff:.2e}")
    runs = {}
    torch.manual_seed(0)
    cont = clone(dense)
    runs[f"dense, continued {s2} steps"] = train_lm(cont, train, val, s2, block, batch, label="dense cont.", log=False)
    torch.manual_seed(0)
    up = upcycle(dense, E=4, k=2, noise_std=1e-3)
    runs[f"upcycled MoE (E=4 top-2 d_ff=352), {s2} steps"] = train_lm(up, train, val, s2, block, batch, label="upcycled", log=False)
    torch.manual_seed(0)
    scratch = make_model(tok.vocab_size, moe=dict(E=4, k=2, d_ff=352, alpha=0.01))
    runs[f"MoE from scratch (same config), {s2} steps"] = train_lm(scratch, train, val, s2, block, batch, label="scratch", log=False)
    torch.manual_seed(0)
    scratch_long = make_model(tok.vocab_size, moe=dict(E=4, k=2, d_ff=352, alpha=0.01))
    runs[f"MoE from scratch, {s1 + s2} steps (= dense + upcycle budget)"] = train_lm(
        scratch_long, train, val, s1 + s2, block, batch, label="scratch long", log=False)
    print(f"   {'run':62s} {'val':>6s} {'wall':>5s}  routing (layer 0)")
    for name, r in runs.items():
        model = {0: cont, 1: up, 2: scratch, 3: scratch_long}[list(runs).index(name)]
        fr = routing_fractions(model, val, block, batch)
        fr_s = " ".join(f"{f:.2f}" for f in fr[0]) if fr else "-"
        print(f"   {name:62s} {r['val']:6.3f} {r['seconds']:4.0f}s  {fr_s}")
    _LM_CACHE["upcycle"] = (v0, runs)
    return runs


# ===========================================================================
# 2. Retrieval-augmented generation over the paper/ library
# ===========================================================================
def extract_library():
    """pdftotext every PDF under paper/ into $TUTORIAL_DATA/rag_index/text/<stem>.txt (cached)."""
    txt_dir = RAG_DIR / "text"
    txt_dir.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(PAPER_DIR.rglob("*.pdf"))
    docs, empty, n_new = {}, [], 0
    for pdf in pdfs:
        out = txt_dir / (pdf.stem + ".txt")
        if not out.exists():
            subprocess.run(["pdftotext", "-layout", str(pdf), str(out)], check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            n_new += 1
        text = out.read_text(encoding="utf-8", errors="replace") if out.exists() else ""
        text = re.sub(r"[ \t]+", " ", text)
        if len(text.split()) < 200:
            empty.append(pdf.stem)
            continue
        docs[pdf.stem] = text
    return docs, empty, n_new, len(pdfs)


def chunk_words(text, size=120, overlap=24):
    """Fixed-size word windows with overlap; a chunk is what gets embedded and retrieved."""
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i:i + size]))
        if i + size >= len(words):
            break
        i += size - overlap
    return chunks


def tokenize_bm25(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Okapi BM25 (Robertson & Zaragoza): score(q, d) = sum_t idf(t) * tf(t,d)(k1+1) / (tf(t,d) + k1(1-b+b|d|/avgdl))."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize_bm25(d)) for d in docs]
        self.len = np.array([sum(c.values()) for c in self.tf], dtype=np.float64)
        self.avgdl = self.len.mean()
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings = {}
        for i, c in enumerate(self.tf):
            for t, f in c.items():
                self.postings.setdefault(t, []).append((i, f))

    def scores(self, query):
        s = np.zeros(len(self.tf))
        for t in set(tokenize_bm25(query)):
            if t not in self.postings:
                continue
            idf = self.idf[t]
            for i, f in self.postings[t]:
                denom = f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl)
                s[i] += idf * f * (self.k1 + 1) / denom
        return s


class MiniLMEmbedder:
    """sentence-transformers/all-MiniLM-L6-v2 through plain transformers: mean-pool the last hidden
    states over non-pad tokens, then L2-normalise, so cosine similarity is a dot product."""

    def __init__(self, name=EMBED_MODEL, max_length=256):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval()
        self.max_length = max_length
        self.n_truncated = 0

    @torch.no_grad()
    def __call__(self, texts, batch=64):
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok(texts[i:i + batch], padding=True, truncation=True, max_length=self.max_length,
                           return_tensors="pt")
            lens = self.tok(texts[i:i + batch], truncation=False)["input_ids"]
            self.n_truncated += sum(len(l) > self.max_length for l in lens)
            h = self.model(**enc).last_hidden_state                   # (b, L, 384)
            m = enc["attention_mask"][..., None].float()              # (b, L, 1)
            e = (h * m).sum(1) / m.sum(1).clamp(min=1)                # (b, 384) mean over real tokens
            out.append(F.normalize(e, dim=-1))
        return torch.cat(out).numpy()


class Retriever:
    """A dense (cosine) index, a BM25 index and their reciprocal-rank-fusion hybrid over the same chunks."""

    def __init__(self, chunks, sources, embed_fn=None, embeddings=None):
        self.chunks, self.sources = chunks, sources
        self.bm25 = BM25(chunks)
        self.embed_fn = embed_fn
        self.emb = embeddings if embeddings is not None else (embed_fn(chunks) if embed_fn else None)

    def dense(self, query, k=5):
        q = self.embed_fn([query])[0]                                 # (384,)
        s = self.emb @ q                                              # (N,) cosine similarities
        top = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in top]

    def sparse(self, query, k=5):
        s = self.bm25.scores(query)
        top = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in top]

    def hybrid(self, query, k=5, depth=50, c=60):
        """Reciprocal rank fusion: score(d) = sum over lists of 1/(c + rank_d)."""
        fused = Counter()
        for ranked in (self.dense(query, depth), self.sparse(query, depth)):
            for r, (i, _) in enumerate(ranked):
                fused[i] += 1.0 / (c + r + 1)
        return fused.most_common(k)


# 20 questions about the library; the label is the paper file (stem) whose chunk should come first.
RAG_QUERIES = [
    ("Which paper introduced rotary position embeddings (RoPE)?", "su_roformer_rope_2104.09864"),
    ("Which paper proposed grouped-query attention, converting multi-head checkpoints to fewer KV heads?", "ainslie_gqa_2305.13245"),
    ("Which paper introduced the Switch Transformer with top-1 expert routing?", "fedus_switch_transformers_2101.03961"),
    ("Which paper describes Mixtral 8x7B, a sparse mixture of experts with two experts per token?", "jiang_mixtral_of_experts_2401.04088"),
    ("Which paper proposed sparse upcycling, initialising a mixture-of-experts from a dense checkpoint?", "komatsuzaki_sparse_upcycling_2212.05055"),
    ("Which paper introduced chain-of-thought prompting with intermediate reasoning steps?", "wei_chain_of_thought_2201.11903"),
    ("Which paper proposed ReAct, interleaving reasoning traces and actions with a Wikipedia API?", "yao_react_2210.03629"),
    ("Which paper trained a model to call tools such as a calculator in a self-supervised way (Toolformer)?", "schick_toolformer_2302.04761"),
    ("Which paper introduced retrieval-augmented generation with a dense passage retriever and BART?", "lewis_rag_2005.11401"),
    ("Which paper trained DeepSeek-R1 with reinforcement learning to incentivize reasoning?", "guo_deepseek_r1_2501.12948"),
    ("Which paper introduced Group Relative Policy Optimization (GRPO)?", "shao_deepseekmath_grpo_2402.03300"),
    ("Which paper trained a 540 billion parameter model on 6144 TPU v4 chips with Pathways?", "chowdhery_palm_2204.02311"),
    ("Which paper argues that textbook-quality data lets a 1.3B model phi-1 do well on HumanEval?", "gunasekar_textbooks_are_all_you_need_2306.11644"),
    ("Which paper proposes the Platonic Representation Hypothesis that representations converge across modalities?", "huh_platonic_representation_hypothesis_2405.07987"),
    ("Which paper introduced FlashAttention, an IO-aware exact attention algorithm using tiling?", "dao_flashattention_2205.14135"),
    ("Which paper introduced direct preference optimization (DPO) as an alternative to RLHF?", "rafailov_dpo_2305.18290"),
    ("Which paper introduced LoRA, low-rank adaptation of large language models?", "hu_lora_2106.09685"),
    ("Which paper proposed Chinchilla compute-optimal training with about 20 tokens per parameter?", "hoffmann_chinchilla_2203.15556"),
    ("Which paper introduced the Vision Transformer that splits an image into 16x16 patches?", "dosovitskiy_vit_2010.11929"),
    ("Which paper introduced the Transformer architecture based solely on attention mechanisms?", "attention_is_all_you_need_1706.03762"),
]


def recall_at(retriever, method, k):
    hits = 0
    for q, label in RAG_QUERIES:
        ranked = getattr(retriever, method)(q, k)
        if any(retriever.sources[i] == label for i, _ in ranked):
            hits += 1
    return hits / len(RAG_QUERIES)


_RAG_CACHE = {}


def build_rag_index(quick=False, log=True):
    """Extract + chunk + embed the library; everything cached under $TUTORIAL_DATA/rag_index."""
    if "retriever" in _RAG_CACHE:
        return _RAG_CACHE["retriever"]
    t0 = time.time()
    docs, empty, n_new, n_pdfs = extract_library()
    chunks, sources = [], []
    for name, text in docs.items():
        for c in chunk_words(text):
            chunks.append(c)
            sources.append(name)
    if log:
        words = sum(len(t.split()) for t in docs.values())
        print(f"library: {n_pdfs} PDFs, {len(docs)} with text ({words:,} words), {n_new} newly extracted, "
              f"{len(empty)} without extractable text: {empty}")
        print(f"chunks: {len(chunks):,} windows of 120 words (overlap 24); extraction+chunking {time.time() - t0:.0f}s")
    cache = RAG_DIR / "minilm_index.npz"
    meta = RAG_DIR / "chunks.json"
    embedder = None
    try:
        embedder = MiniLMEmbedder()
    except Exception as e:                                           # no network / no model
        print(f"   (MiniLM unavailable: {type(e).__name__}: {str(e)[:80]}; dense retrieval skipped)")
    emb = None
    if embedder is not None:
        if cache.exists() and meta.exists() and json.loads(meta.read_text())["n"] == len(chunks):
            emb = np.load(cache)["emb"]
            if log:
                print(f"embeddings: loaded {emb.shape} from {cache}")
        else:
            t1 = time.time()
            emb = embedder(chunks)
            np.savez_compressed(cache, emb=emb)
            meta.write_text(json.dumps({"n": len(chunks), "model": EMBED_MODEL}))
            if log:
                print(f"embeddings: {emb.shape} computed in {time.time() - t1:.0f}s "
                      f"({len(chunks) / (time.time() - t1):.0f} chunks/s); {embedder.n_truncated} chunks longer than "
                      f"256 word pieces were truncated; saved to {cache}")
    retriever = Retriever(chunks, sources, embed_fn=embedder, embeddings=emb)
    _RAG_CACHE["retriever"] = retriever
    return retriever


_LLM_CACHE = {}


def load_llm():
    """Qwen3-0.6B through transformers (CPU, fp32). Returns (tokenizer, model) or None."""
    if "llm" in _LLM_CACHE:
        return _LLM_CACHE["llm"]
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(LLM_MODEL)
        model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, dtype=torch.float32).eval()
        _LLM_CACHE["llm"] = (tok, model)
    except Exception as e:
        print(f"   ({LLM_MODEL} unavailable: {type(e).__name__}: {str(e)[:80]})")
        _LLM_CACHE["llm"] = None
    return _LLM_CACHE["llm"]


@torch.no_grad()
def llm_generate(llm, messages, max_new_tokens=128, thinking=False, stop=None, raw_prompt=None):
    """Greedy generation with the chat template; returns (text, n_new_tokens, seconds).
    stop: a list of strings; generation is cut at the first occurrence (checked every 8 tokens)."""
    tok, model = llm
    if raw_prompt is None:
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=thinking)
    else:
        prompt = raw_prompt
    ids = tok(prompt, return_tensors="pt").input_ids
    t0 = time.time()
    out = ids
    text = ""
    n_new = 0
    past = None
    while n_new < max_new_tokens:
        step = min(8, max_new_tokens - n_new)
        res = model.generate(out, max_new_tokens=step, do_sample=False, past_key_values=past,
                             return_dict_in_generate=True, pad_token_id=tok.eos_token_id)
        out, past = res.sequences, res.past_key_values
        n_new = out.size(1) - ids.size(1)
        text = tok.decode(out[0, ids.size(1):], skip_special_tokens=True)
        if out[0, -1].item() in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")):
            break
        if stop and any(s in text for s in stop):
            break
    if stop:
        cut = min([text.find(s) for s in stop if s in text] + [len(text)])
        text = text[:cut]
    return text, n_new, time.time() - t0


def stage_rag(quick):
    banner("35.7-35.8  Retrieval-augmented generation over paper/")
    retriever = build_rag_index(quick)
    methods = [("sparse", "BM25")] + ([("dense", "MiniLM cosine"), ("hybrid", "hybrid (RRF)")] if retriever.emb is not None else [])
    print(f"\n   retrieval on {len(RAG_QUERIES)} hand-written questions (label = the paper's file; a hit = any top-k chunk is from it)")
    print(f"   {'method':16s} {'recall@1':>9s} {'recall@5':>9s}")
    rec = {}
    for m, label in methods:
        rec[label] = (recall_at(retriever, m, 1), recall_at(retriever, m, 5))
        print(f"   {label:16s} {rec[label][0]:9.2f} {rec[label][1]:9.2f}")
    print("\n   misses at k=1 (method: question -> top-1 source):")
    for m, label in methods:
        for q, lab in RAG_QUERIES:
            top = getattr(retriever, m)(q, 1)[0][0]
            if retriever.sources[top] != lab:
                print(f"     {label:14s} {q[:70]:70s} -> {retriever.sources[top]}")
    q = "Which paper introduced rotary position embeddings (RoPE)?"
    print(f"\n   example query: {q!r}")
    for m, label in methods:
        for rank, (i, s) in enumerate(getattr(retriever, m)(q, 3)):
            print(f"     {label:14s} #{rank + 1} score {s:6.3f}  {retriever.sources[i]:45s} {retriever.chunks[i][:90]!r}")
    fig_rag(rec)
    # --- generation ------------------------------------------------------------------------
    llm = load_llm()
    questions = ["How many TPU v4 chips was PaLM trained on, and what model FLOPs utilization did it reach?",
                 "What is the capacity factor in a Switch Transformer?"]
    if quick:
        questions = questions[:1]
    if llm is None:
        print("\n   generation skipped (no LLM); the prompt that would be sent, for the first question:")
    for q in questions:
        method = "hybrid" if retriever.emb is not None else "sparse"
        top = getattr(retriever, method)(q, 3)
        context = "\n\n".join(f"[{r + 1}] ({retriever.sources[i]}) {retriever.chunks[i]}" for r, (i, _) in enumerate(top))
        user = (f"Answer the question using only the passages below. Cite the passage number.\n\n{context}\n\n"
                f"Question: {q}")
        print(f"\n   Q: {q}")
        print(f"   retrieved ({method}): " + ", ".join(retriever.sources[i] for i, _ in top))
        if llm is None:
            print("   prompt:\n" + "\n".join("      " + l for l in user[:1200].splitlines()))
            continue
        for with_ctx in (False, True):
            msgs = [{"role": "user", "content": user if with_ctx else q}]
            text, n, dt = llm_generate(llm, msgs, max_new_tokens=96 if with_ctx else 64)
            print(f"   {'with retrieval   ' if with_ctx else 'no retrieval     '} ({n} tokens, {dt:.0f}s): {text.strip()[:400]!r}")
    _RAG_CACHE["rec"] = rec
    return rec


def fig_rag(rec):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    labels = list(rec)
    colors = {"BM25": ORANGE, "MiniLM cosine": BLUE, "hybrid (RRF)": AQUA}
    x = np.arange(2)
    w = 0.8 / max(1, len(labels))
    for j, lab in enumerate(labels):
        vals = rec[lab]
        ax.bar(x + (j - (len(labels) - 1) / 2) * w, vals, width=w * 0.92, color=colors.get(lab, PURPLE), label=lab)
        for xi, v in zip(x + (j - (len(labels) - 1) / 2) * w, vals):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, ["recall@1", "recall@5"])
    ax.set_ylim(0, 1.12)
    ax.set_title("retrieval over the paper/ library (20 questions)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_path("rag_recall.png"))
    plt.close(fig)


# ===========================================================================
# 3. Chain of thought, self-consistency, ReAct
# ===========================================================================
COT_PROBLEMS = [
    ("A box holds 12 pencils. Maya has 7 boxes and gives away 23 pencils. How many pencils does she have left?", "61"),
    ("A train travels 48 km in 40 minutes. At the same speed, how many km does it travel in 2 hours?", "144"),
    ("Tom buys 3 notebooks at 4 dollars each and 2 pens at 1.5 dollars each. He pays with a 20 dollar bill. How many dollars does he get back?", "5"),
    ("There are 5 shelves with 9 books each. 14 books are borrowed and 6 are returned. How many books are on the shelves now?", "37"),
    ("A recipe needs 250 g of flour for 10 cookies. How many grams of flour are needed for 36 cookies?", "900"),
    ("Sara reads 15 pages a day for 6 days and then 20 pages a day for 3 days. How many pages did she read?", "150"),
]


def extract_number(text):
    """The last integer or decimal in a response, as the predicted answer (like a boxed answer)."""
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    if not nums:
        return None
    v = float(nums[-1])
    return str(int(v)) if v == int(v) else str(v)


def majority_vote(answers):
    """Self-consistency (Wang et al. 2022): sample N chains, keep the most common final answer."""
    answers = [a for a in answers if a is not None]
    if not answers:
        return None
    return Counter(answers).most_common(1)[0][0]


def stage_cot(quick, llm):
    print("\n--- 35.9 chain-of-thought on Qwen3-0.6B (a tiny sample; not a benchmark) ---")
    probs = COT_PROBLEMS[:2] if quick else COT_PROBLEMS[:3]
    modes = [("direct", dict(suffix=" Answer with only the number.", thinking=False, max_new=24)),
             ("zero-shot CoT", dict(suffix=" Let's think step by step, then give the final number.", thinking=False, max_new=160)),
             ("Qwen3 thinking", dict(suffix="", thinking=True, max_new=224))]
    results = {}
    for name, m in modes:
        correct, toks, secs = 0, 0, 0.0
        for q, ans in probs:
            text, n, dt = llm_generate(llm, [{"role": "user", "content": q + m["suffix"]}],
                                       max_new_tokens=m["max_new"], thinking=m["thinking"])
            pred = extract_number(text)
            ok = pred == ans
            correct += ok
            toks += n
            secs += dt
            if q is probs[0][0]:
                print(f"   [{name}] {q[:60]}...\n      -> {text.strip()[:300]!r}\n      predicted {pred} (true {ans}) {'OK' if ok else 'WRONG'}")
        results[name] = (correct, len(probs), toks / len(probs), secs)
        print(f"   {name:15s}: {correct}/{len(probs)} correct, {toks / len(probs):.0f} tokens per answer on average, {secs:.0f}s")
    return results


# ---- ReAct ---------------------------------------------------------------
_SAFE_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
             ast.Pow: operator.pow, ast.USub: operator.neg, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}


def calculator(expr):
    """Evaluate +, -, *, /, **, %, // on numbers only (an AST walk; no eval())."""
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
            return _SAFE_OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"unsupported expression: {ast.dump(node)}")
    try:
        v = ev(ast.parse(expr.strip(), mode="eval"))
        return str(int(v)) if isinstance(v, float) and v == int(v) else str(v)
    except Exception as e:
        return f"error: {e}"


def make_lookup(retriever, n_chars=350):
    def lookup(query):
        method = "hybrid" if retriever.emb is not None else "sparse"
        i, _ = getattr(retriever, method)(query, 1)[0]
        return f"({retriever.sources[i]}) {retriever.chunks[i][:n_chars]}"
    return lookup


REACT_SYSTEM = """You solve questions by interleaving Thought, Action and Observation steps (ReAct).
Tools:
  calculator[expression]  evaluates an arithmetic expression, e.g. calculator[6144 * 4]
  lookup[query]           returns the most relevant passage from a library of Transformer papers
  finish[answer]          ends the episode with the final answer
Rules: write exactly one Action per step, then stop and wait for the Observation. Never write an Observation yourself.

Example:
Question: How many layers does the base Transformer have, and what is that number times 3?
Thought: I need the number of layers; I will look it up.
Action: lookup[number of layers in the base Transformer encoder and decoder]
Observation: (attention_is_all_you_need_1706.03762) ... The encoder is composed of a stack of N = 6 identical layers ...
Thought: The base model has 6 layers. Now 6 times 3.
Action: calculator[6 * 3]
Observation: 18
Thought: I have both parts.
Action: finish[6 layers; 6 * 3 = 18]
"""

ACTION_RE = re.compile(r"Action:\s*(calculator|lookup|finish)\[(.*?)\]\s*$", re.S | re.M)


def react(question, step_fn, tools, max_steps=6, log=print):
    """The ReAct loop (Yao et al. 2022, §2). step_fn(transcript) -> model text up to the next Action.
    Returns (answer or None, number of steps, transcript)."""
    transcript = f"Question: {question}\n"
    for step in range(max_steps):
        text = step_fn(transcript)
        m = ACTION_RE.search(text)
        if m is None:
            log(f"   [step {step + 1}] no parsable Action in: {text.strip()[:160]!r}")
            transcript += text.rstrip() + "\nObservation: error: write 'Action: tool[argument]'.\n"
            continue
        head = text[:m.end()].strip()
        tool, arg = m.group(1), m.group(2).strip()
        log(f"   [step {step + 1}] " + head.replace("\n", "\n              "))
        if tool == "finish":
            return arg, step + 1, transcript + head + "\n"
        obs = tools[tool](arg)
        log(f"              Observation: {obs[:300]}")
        transcript += head + f"\nObservation: {obs}\n"
    return None, max_steps, transcript


class ScriptedLLM:
    """A stub 'model' that replays a fixed list of ReAct steps. Shows the control flow when no LLM is
    available and makes the loop testable. Clearly not a language model."""

    def __init__(self, steps):
        self.steps, self.i = list(steps), 0

    def __call__(self, transcript):
        s = self.steps[min(self.i, len(self.steps) - 1)]
        self.i += 1
        return s


def qwen_react_step(llm):
    tok, _ = llm

    def step_fn(transcript):
        msgs = [{"role": "system", "content": REACT_SYSTEM},
                {"role": "user", "content": transcript + "Thought:"}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        text, _, _ = llm_generate(llm, None, max_new_tokens=80, raw_prompt=prompt, stop=["Observation:"])
        return "Thought:" + text if not text.lstrip().startswith("Thought") else text
    return step_fn


def stage_react(quick):
    banner("35.9-35.10  Prompting for reasoning and a ReAct agent")
    llm = load_llm()
    retriever = build_rag_index(quick, log=False)
    tools = {"calculator": calculator, "lookup": make_lookup(retriever)}
    cot = stage_cot(quick, llm) if llm is not None else None
    question = "How many TPU v4 chips was PaLM trained on, and what is that number times 4?"
    scripted = ScriptedLLM([
        "Thought: I need the chip count from the PaLM paper.\nAction: lookup[how many TPU v4 chips was PaLM trained on]",
        "Thought: PaLM used 6144 TPU v4 chips. Multiply by 4.\nAction: calculator[6144 * 4]",
        "Thought: Done.\nAction: finish[6144 chips; 6144 * 4 = 24576]",
    ])
    print(f"\n--- 35.10 ReAct with a SCRIPTED stub model (shows the control flow; not a language model) ---\n   Question: {question}")
    ans, n, _ = react(question, scripted, tools)
    print(f"   -> answer after {n} steps: {ans}")
    out = {"scripted": (ans, n)}
    if llm is not None:
        print(f"\n--- 35.10 ReAct driven by {LLM_MODEL} (greedy, non-thinking) ---")
        qs = [question] + ([] if quick else ["Which paper introduced grouped-query attention, and how many KV heads does the Chapter-19 lab GPT use if 4 query heads share 2? Compute 4 / 2."])
        for q in qs:
            print(f"   Question: {q}")
            t0 = time.time()
            ans, n, _ = react(q, qwen_react_step(llm), tools)
            print(f"   -> answer after {n} steps ({time.time() - t0:.0f}s): {ans}")
            out[q] = (ans, n)
    return cot, out


# ===========================================================================
# 4. RL with verifiable rewards on 2-digit addition (the Chapter 24 GRPO loop, imported)
# ===========================================================================
PT = importlib.import_module("16_post_training")     # Chapter 24's functions: pretrain, sft, GRPO pieces


MAXV = 100          # the addition world: two numbers in 0..99 (carries make it harder than Chapter 24's sorting)


def add_sentence(rng):
    """One 'web sentence'. 45% are single-column digit facts in scratchpad notation ('8+3+1=12 .'), which
    is what makes the column-wise scratchpad learnable; the rest are whole-number sentences."""
    k = int(rng.choice(4, p=[0.45, 0.25, 0.15, 0.15]))
    if k == 0:
        a, b = int(rng.integers(0, 10)), int(rng.integers(0, 10))
        return f"{a}+{b}+1={a + b + 1} ." if rng.integers(0, 2) else f"{a}+{b}={a + b} ."
    a, b = int(rng.integers(0, MAXV)), int(rng.integers(0, MAXV))
    if k == 1:
        return f"{a} plus {b} is {a + b} ."
    if k == 2:
        return f"larger of {a} and {b} is {max(a, b)} ."
    return f"{max(a, b)} minus {min(a, b)} is {abs(a - b)} ."


def build_add_corpus(rng, n_chars):
    parts, total = [], 0
    while total < n_chars:
        s = add_sentence(rng)
        parts.append(s)
        total += len(s) + 1
    return " ".join(parts)


def random_pair(rng):
    return int(rng.integers(0, MAXV)), int(rng.integers(0, MAXV))


def add_prompt(a, b):
    return f"add {a} {b}"


def scratchpad(a, b):
    """Column-by-column with carries, least significant first: '7+5=12 2+5+1=8 = 82' for 27 + 55."""
    da, db = [int(c) for c in str(a)[::-1]], [int(c) for c in str(b)[::-1]]
    n = max(len(da), len(db))
    da += [0] * (n - len(da))
    db += [0] * (n - len(db))
    steps, carry = [], 0
    for i in range(n):
        s = da[i] + db[i] + carry
        steps.append(f"{da[i]}+{db[i]}" + (f"+{carry}" if carry else "") + f"={s}")
        carry = s // 10
    return " ".join(steps) + f" = {a + b}"


def final_answer(text):
    """What the checker reads: the digits after the last '=' (R1's 'boxed answer'), else the whole text."""
    tail = text.rsplit("=", 1)[-1].strip() if "=" in text else text.strip()
    return tail


def add_reward(a, b, text):
    """Rule-based reward, R1 style: accuracy (1/0) + a small format reward (parsable integer answer)."""
    ans = final_answer(text)
    fmt = 0.1 if re.fullmatch(r"\d+", ans) else 0.0
    return float(ans == str(a + b)) + fmt


@torch.no_grad()
def sample_add(model, tok, pairs, G=1, temperature=0.0, max_new=40):
    """G completions per (a, b); prompts of equal length are batched (as Chapter 24's sample_sorting)."""
    results = [None] * len(pairs)
    groups = {}
    for i, (a, b) in enumerate(pairs):
        groups.setdefault(len(add_prompt(a, b)), []).append(i)
    for idxs in groups.values():
        prompts = torch.tensor([tok.encode_chat(add_prompt(*pairs[i])) for i in idxs])      # (b, Tp)
        prompts = prompts.repeat_interleave(G, dim=0)                                        # (b*G, Tp)
        comps = PT.generate_batch(model, prompts, max_new, temperature, tok.E, tok.PAD)
        for j, i in enumerate(idxs):
            results[i] = [(prompts[j * G + g].tolist(), comps[j * G + g].tolist()) for g in range(G)]
    return results


@torch.no_grad()
def eval_add(model, tok, pairs, temperature=0.0, G=1):
    res = sample_add(model, tok, pairs, G=G, temperature=temperature)
    texts = [PT.completion_text(tok, c) for r in res for _, c in r]
    ok = []
    lens, pads = [], []
    for (a, b), r in zip(pairs, res):
        for _, c in r:
            t = PT.completion_text(tok, c)
            ok.append(final_answer(t) == str(a + b))
            lens.append(len(t))
            pads.append("=" in t)
    return dict(acc=float(np.mean(ok)), length=float(np.mean(lens)), scratch=float(np.mean(pads)), texts=texts)


@torch.no_grad()
def self_consistency_add(model, tok, pairs, N=8, temperature=1.0):
    res = sample_add(model, tok, pairs, G=N, temperature=temperature)
    single, voted = [], []
    for (a, b), r in zip(pairs, res):
        answers = [final_answer(PT.completion_text(tok, c)) for _, c in r]
        single.append(answers[0] == str(a + b))
        voted.append(majority_vote(answers) == str(a + b))
    return float(np.mean(single)), float(np.mean(voted))


def rl_train_add(policy, ref, tok, pairs_pool, steps, B, G, beta, lr, rng, log_every=25):
    """Chapter 24's rl_train (GRPO-style REINFORCE + exact KL) with the addition prompts and reward;
    group_normalize, completion_logprobs and batch_from_samples are imported unchanged."""
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)
    hist, t0 = [], time.time()
    for step in range(steps):
        batch = [pairs_pool[i] for i in rng.integers(0, len(pairs_pool), size=B)]
        samples = sample_add(policy, tok, batch, G=G, temperature=1.0)
        ids, mask, seqs, texts, xs_list = PT.batch_from_samples(tok, batch, samples)
        R = torch.tensor([add_reward(a, b, t) for (a, b), t in zip(xs_list, texts)]).view(B, G)   # (B, G)
        adv = PT.group_normalize(R).view(-1)                                                   # (B*G,)
        policy.train()
        seq_logp, _, kl = PT.completion_logprobs(policy, ids, mask, ref)
        loss = -(adv * seq_logp).mean() + beta * kl.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        rec = dict(step=step + 1, reward=R.mean().item(), kl=kl.mean().item(),
                   acc=float(np.mean([final_answer(t) == str(a + b) for (a, b), t in zip(xs_list, texts)])),
                   length=float(mask.sum(1).mean().item()),
                   scratch=float(np.mean(["=" in t for t in texts])))
        hist.append(rec)
        if (step + 1) % log_every == 0 or step == 0:
            print(f"   step {rec['step']:3d}  reward {rec['reward']:.3f}  acc {rec['acc']:.3f}  KL {rec['kl']:.2f}  "
                  f"len {rec['length']:.1f}  scratchpad {rec['scratch']:.2f}  ({time.time() - t0:.0f}s)")
    return hist


def stage_r1(quick):
    banner("35.11-35.12  RL with verifiable rewards on 2-digit addition (Chapter 24's GRPO loop)")
    torch.manual_seed(0)                                              # same numbers with --stage r1 and all
    rng = np.random.default_rng(0)
    corpus = build_add_corpus(rng, 150_000 if quick else 400_000)
    chars = sorted(set(corpus))
    tok = PT.ChatTokenizer(chars)
    data = torch.tensor(tok.encode(corpus), dtype=torch.long)
    print(f"corpus: {len(corpus):,} characters; first 120: {corpus[:120]!r}")
    cfg = GPTConfig(vocab_size=tok.vocab_size, d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, d_ff=352, max_seq_len=96)
    torch.manual_seed(0)
    base = GPT(cfg)
    t = time.time()
    PT.pretrain(base, data, steps=300 if quick else 500, block=48, batch=64, lr=2e-3, log_every=250)
    print(f"   base model: {base.num_params():,} params, pre-trained in {time.time() - t:.0f}s")
    rng_e = np.random.default_rng(1)
    eval_pairs = [random_pair(rng_e) for _ in range(200)]
    # --- SFT: half direct answers, half with a column-wise scratchpad --------------------------
    rng_s = np.random.default_rng(2)
    sft_pairs = [random_pair(rng_s) for _ in range(2048)]
    sft_examples = [(add_prompt(a, b), scratchpad(a, b) if i % 2 == 0 else str(a + b)) for i, (a, b) in enumerate(sft_pairs)]
    print(f"   SFT examples: {sft_examples[0]}  |  {sft_examples[1]}")
    sft_model = clone(base)
    t = time.time()
    PT.sft(sft_model, tok, sft_examples, steps=300 if quick else 600, batch=32, lr=5e-4, rng=np.random.default_rng(3))
    ev = eval_add(sft_model, tok, eval_pairs)
    ev_s = eval_add(sft_model, tok, eval_pairs, temperature=1.0)
    print(f"   SFT ({time.time() - t:.0f}s): greedy acc {ev['acc']:.3f}, scratchpad used {ev['scratch']:.2f}, "
          f"mean length {ev['length']:.1f} chars; T=1 samples acc {ev_s['acc']:.3f}, scratchpad {ev_s['scratch']:.2f}")
    # accuracy by style on the SFT model (samples)
    res = sample_add(sft_model, tok, eval_pairs, G=4, temperature=1.0)
    by = {True: [], False: []}
    for (a, b), r in zip(eval_pairs, res):
        for _, c in r:
            t_ = PT.completion_text(tok, c)
            by["=" in t_].append(final_answer(t_) == str(a + b))
    print(f"   SFT samples by style: scratchpad acc {np.mean(by[True]) if by[True] else float('nan'):.3f} (n={len(by[True])}), "
          f"direct acc {np.mean(by[False]) if by[False] else float('nan'):.3f} (n={len(by[False])})")
    # --- RLVR --------------------------------------------------------------------------------
    ref = clone(sft_model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    rng_p = np.random.default_rng(5)
    pool = [random_pair(rng_p) for _ in range(4096)]
    policy = clone(sft_model)
    torch.manual_seed(10)
    t = time.time()
    hist = rl_train_add(policy, ref, tok, pool, steps=100 if quick else 300, B=8, G=8, beta=0.05, lr=5e-5,
                        rng=np.random.default_rng(6), log_every=25 if not quick else 20)
    wall = time.time() - t
    ev_rl = eval_add(policy, tok, eval_pairs)
    ev_rl_s = eval_add(policy, tok, eval_pairs, temperature=1.0)
    print(f"   RLVR ({len(hist)} steps, {wall:.0f}s): greedy acc {ev_rl['acc']:.3f} (SFT {ev['acc']:.3f}), T=1 acc {ev_rl_s['acc']:.3f} "
          f"(SFT {ev_s['acc']:.3f}); scratchpad used {ev_rl['scratch']:.2f} (SFT {ev['scratch']:.2f}); "
          f"mean length {ev_rl['length']:.1f} chars (SFT {ev['length']:.1f}); final KL {hist[-1]['kl']:.2f} nats")
    for (a, b) in eval_pairs[:3]:
        s = eval_add(policy, tok, [(a, b)])["texts"][0]
        print(f"      {add_prompt(a, b):14s} -> {s!r}  (true {a + b})")
    # --- self-consistency ----------------------------------------------------------------------
    torch.manual_seed(11)
    single, voted = self_consistency_add(policy, tok, eval_pairs[:100] if quick else eval_pairs, N=8)
    print(f"   self-consistency on the RL policy (T=1): single sample acc {single:.3f} -> majority of 8 {voted:.3f}")
    # --- distillation by rejection sampling ---------------------------------------------------
    torch.manual_seed(12)
    rng_d = np.random.default_rng(7)
    d_pairs = [random_pair(rng_d) for _ in range(256 if quick else 512)]
    res = sample_add(policy, tok, d_pairs, G=4, temperature=1.0)
    distill = []
    for (a, b), r in zip(d_pairs, res):
        for _, c in r:
            t_ = PT.completion_text(tok, c)
            if final_answer(t_) == str(a + b):
                distill.append((add_prompt(a, b), t_))
                break
    student = clone(base)
    t = time.time()
    ev_st = dict(acc=float("nan"), scratch=float("nan"))
    if len(distill) >= 32:
        PT.sft(student, tok, distill, steps=300 if quick else 600, batch=32, lr=5e-4, rng=np.random.default_rng(8))
        ev_st = eval_add(student, tok, eval_pairs)
    print(f"   distillation: {len(distill)} correct teacher samples (of {len(d_pairs)} prompts) -> SFT of a fresh copy of the "
          f"base model ({time.time() - t:.0f}s): greedy acc {ev_st['acc']:.3f}, scratchpad used {ev_st['scratch']:.2f} "
          f"(the SFT model trained on {len(sft_examples)} human-written examples: {ev['acc']:.3f})")
    fig_r1(hist)
    return dict(sft=ev, rl=ev_rl, hist=hist, sc=(single, voted), distill=ev_st)


def fig_r1(hist):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    steps = [h["step"] for h in hist]
    for ax, key, color, title in [(axes[0], "acc", BLUE, "accuracy of the sampled answers"),
                                  (axes[1], "length", ORANGE, "mean response length (tokens)"),
                                  (axes[2], "scratch", AQUA, "fraction of responses with a scratchpad")]:
        ys = [h[key] for h in hist]
        ax.plot(steps, ys, color=color, lw=0.8, alpha=0.3)
        ax.plot(steps, PT.smooth(ys), color=color, lw=2)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("RL step")
    fig.suptitle("RL with a verifiable reward on 2-digit addition (B=8 prompts x G=8 samples per step; 10-step running mean)", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_path("r1_addition_rl.png"))
    plt.close(fig)


# ===========================================================================
# 5. The Platonic Representation Hypothesis in miniature: ViT vs CNN on MNIST
# ===========================================================================
def mutual_knn(phi, psi, k=10):
    """Huh et al. 2024, Appendix A eq. 9-11: for each i, the k nearest neighbours of phi_i among phi and of
    psi_i among psi; alignment = mean over i of |S(phi_i) ∩ S(psi_i)| / k. Features are L2-normalised."""
    phi = F.normalize(phi.float(), dim=-1)
    psi = F.normalize(psi.float(), dim=-1)
    n = phi.size(0)
    s1 = phi @ phi.T
    s2 = psi @ psi.T
    s1.fill_diagonal_(-2)
    s2.fill_diagonal_(-2)
    n1 = s1.topk(k, dim=-1).indices                                  # (n, k)
    n2 = s2.topk(k, dim=-1).indices                                  # (n, k)
    m1 = torch.zeros(n, n, dtype=torch.bool).scatter_(1, n1, True)
    m2 = torch.zeros(n, n, dtype=torch.bool).scatter_(1, n2, True)
    return (m1 & m2).sum(1).float().mean().item() / k


def stage_platonic(quick):
    banner("35.15  Platonic Representation Hypothesis in miniature: ViT vs CNN on MNIST")
    torch.manual_seed(0)                                              # same numbers with --stage platonic and all
    V = importlib.import_module("18_vision_transformer")              # Chapter 26's ViT, SmallCNN, MNIST loader
    (xtr, ytr), (xte, yte) = V.load_mnist()
    n_probe = 1024
    xp, yp = xte[:n_probe], yte[:n_probe]
    checkpoints = [0, 25, 50, 100, 200, 400, 800] if not quick else [0, 25, 50, 100, 200]
    total = checkpoints[-1]

    def feats(model, x):
        model.eval()
        with torch.no_grad():
            if isinstance(model, V.ViT):
                return model.pooled(V.normalize(x))                   # (n, 64) the [CLS] output
            h = V.normalize(x)
            h = F.max_pool2d(F.relu(model.conv1(h)), 2)
            h = F.max_pool2d(F.relu(model.conv2(h)), 2)
            h = F.max_pool2d(F.relu(model.conv3(h)), 2)
            return F.relu(model.fc1(h.flatten(1)))                    # (n, 128) the penultimate layer

    def train_with_snapshots(model, seed, label):
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.05, betas=(0.9, 0.98))
        snaps, accs = {}, {}
        perm, ptr = torch.randperm(len(xtr), generator=g), 0
        for step in range(total + 1):
            if step in checkpoints:
                snaps[step] = feats(model, xp)
                accs[step] = V.accuracy(model, xte[:2000], yte[:2000])
            if step == total:
                break
            if ptr + 128 > len(xtr):
                perm, ptr = torch.randperm(len(xtr), generator=g), 0
            idx = perm[ptr:ptr + 128]
            ptr += 128
            for grp in opt.param_groups:
                grp["lr"] = V.lr_at(step, total, 3e-3, max(1, total // 10))
            model.train()
            loss = F.cross_entropy(model(V.normalize(xtr[idx])), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        return snaps, accs

    t0 = time.time()
    torch.manual_seed(0)
    models = {"ViT seed 0": (V.ViT(pool="cls"), 0), "ViT seed 1": (V.ViT(pool="cls"), 1),
              "CNN seed 0": (V.SmallCNN(), 0), "CNN seed 1": (V.SmallCNN(), 1)}
    snaps, accs = {}, {}
    for name, (m, seed) in models.items():
        snaps[name], accs[name] = train_with_snapshots(m, seed, name)
    print(f"   trained 4 models for {total} steps each in {time.time() - t0:.0f}s")
    # raw-pixel reference: the kernel the inputs themselves induce (what an untrained model mostly copies)
    pixels = xp.flatten(1)                                           # (n, 784)
    pairs = [("ViT seed 0", "CNN seed 0"), ("ViT seed 0", "ViT seed 1"), ("CNN seed 0", "CNN seed 1")]
    table = {p: [] for p in pairs}
    table[("ViT seed 0", "pixels")] = []
    table[("CNN seed 0", "pixels")] = []
    print(f"   {'step':>5s} " + " ".join(f"{a[:3]}{a[-1]}-{b[:3] if b != 'pixels' else 'pix'}{b[-1] if b != 'pixels' else ''}".rjust(11) for a, b in table) + "   acc(ViT0) acc(CNN0)")
    for s in checkpoints:
        row = []
        for (a, b) in table:
            fb = pixels if b == "pixels" else snaps[b][s]
            v = mutual_knn(snaps[a][s], fb, k=10)
            table[(a, b)].append(v)
            row.append(v)
        print(f"   {s:5d} " + " ".join(f"{v:11.3f}" for v in row) + f"   {accs['ViT seed 0'][s]:9.3f} {accs['CNN seed 0'][s]:9.3f}")
    chance = 10 / (n_probe - 1)
    print(f"   chance level for k=10 of {n_probe} points: {chance:.3f}")
    fig_platonic(checkpoints, table)
    return table


def fig_platonic(checkpoints, table):
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    styles = {("ViT seed 0", "CNN seed 0"): (BLUE, "ViT vs CNN"),
              ("ViT seed 0", "ViT seed 1"): (ORANGE, "ViT vs ViT (other seed)"),
              ("CNN seed 0", "CNN seed 1"): (AQUA, "CNN vs CNN (other seed)"),
              ("ViT seed 0", "pixels"): (PURPLE, "ViT vs raw pixels"),
              ("CNN seed 0", "pixels"): (YELLOW, "CNN vs raw pixels")}
    for key, vals in table.items():
        c, lab = styles[key]
        ax.plot(checkpoints, vals, color=c, lw=2, marker="o", ms=4, label=lab)
    ax.set_xlabel("training step (both models)")
    ax.set_ylabel("mutual k-NN alignment (k=10)")
    ax.set_title("representations align as the models learn (MNIST, 1024 probes)")
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_path("platonic_alignment.png"))
    plt.close(fig)


# ===========================================================================
# 6. Timeline figure
# ===========================================================================
TIMELINE = {
    "mixture-of-experts": [(2017.1, "Sparsely-gated MoE"), (2020.5, "GShard"), (2021.0, "Switch"), (2021.9, "GLaM"),
                           (2022.9, "Sparse upcycling"), (2024.0, "Mixtral 8x7B"), (2024.95, "DeepSeek-V3")],
    "retrieval": [(2020.4, "RAG (DPR + BART)"), (2023.5, "RAG everywhere: hybrid, rerank, long context")],
    "prompting & agents": [(2022.1, "Chain-of-thought"), (2022.4, "Self-consistency"), (2022.8, "ReAct"), (2023.1, "Toolformer")],
    "RL for reasoning": [(2024.1, "GRPO (DeepSeekMath)"), (2025.05, "DeepSeek-R1"), (2025.4, "Qwen3 thinking modes")],
    "big picture": [(2022.3, "PaLM (540B, MFU 46%)"), (2023.45, "Textbooks Are All You Need"), (2024.4, "Platonic Representation")],
}


def fig_timeline():
    fig, ax = plt.subplots(figsize=(11, 4.2))
    lanes = list(TIMELINE)
    colors = [BLUE, ORANGE, AQUA, PURPLE, YELLOW]
    for y, (lane, c) in enumerate(zip(lanes, colors)):
        ax.axhline(y, color=GRID, lw=1, zorder=0)
        for j, (x, label) in enumerate(TIMELINE[lane]):
            ax.plot([x], [y], "o", color=c, ms=8, zorder=3)
            dy = [0.26, -0.34, 0.26, -0.55, 0.26, -0.34, 0.26][j]      # inverted axis: + is below
            ax.text(x, y + dy, label, ha="center", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(lanes)), lanes)
    ax.set_xlim(2016.6, 2026)
    ax.set_ylim(-0.7, len(lanes) - 0.3)
    ax.set_xticks(range(2017, 2026))
    ax.grid(False)
    ax.axvline(2017.45, color=MUTED, lw=1, ls=":")
    ax.text(2017.45, len(lanes) - 0.45, "Attention Is All You Need", fontsize=7.5, color=MUTED, ha="left")
    ax.invert_yaxis()
    ax.set_title("Chapter 35: four lines of work after the paper (2017 -> 2025)")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_path("after_paper_timeline.png"))
    plt.close(fig)


# ===========================================================================
def main():
    global FIG_SUFFIX
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["moe", "upcycle", "rag", "react", "r1", "platonic", "timeline", "all"])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        FIG_SUFFIX = "_quick"
    torch.manual_seed(0)
    T0 = time.time()
    print(f"torch {torch.__version__}, threads {torch.get_num_threads()}, quick={args.quick}")
    stages = ["timeline", "moe", "upcycle", "rag", "react", "r1", "platonic"] if args.stage == "all" else [args.stage]
    if args.stage in ("all", "moe"):
        worked_examples()
    for s in stages:
        t = time.time()
        {"moe": stage_moe, "upcycle": stage_upcycle, "rag": stage_rag, "react": stage_react, "r1": stage_r1,
         "platonic": stage_platonic, "timeline": lambda q: fig_timeline()}[s](args.quick)
        print(f"   [{s} done in {time.time() - t:.0f}s]")
    print(f"\ntotal wall time {time.time() - T0:.0f}s; figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
