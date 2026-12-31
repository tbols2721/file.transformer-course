# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook 19x: Experiments on the modern GPT you built in the Chapter 19 lab
#
# Companion to [Chapter 19: LAB, build a modern GPT from scratch](../tutorial/19_build_a_modern_gpt.md).
# This is **not** a notebook version of the lab: build `my_gpt.py` and `train_gpt.py` in files, as the chapter says, then come here to play with the result. The model and data pipeline are imported from the lab's reference solution in `code/lab_gpt/` (`GPT`, `GPTConfig`, `generate`, `CharTokenizer`, `get_batch`, `lr_at`, `make_optimizer`, `autocast_context`, `estimate_loss`). To experiment on **your own** files instead, change the first `sys.path.insert` to your lab folder.
#
# **What you can do here**
# - train a small GPT on the paper's text (a few hundred steps) and watch the validation loss
# - change hyperparameters (`d_model`, layers, heads, KV heads, `d_ff`, block size, learning rate) and compare runs
# - generate text with **temperature / top-k / top-p**
# - print the **attention patterns** of any layer and head on any string (self / previous / first-token summary)
# - inspect the **KV cache** growing token by token, check cached == uncached, and time the two
# - **remove the causal mask** and watch training "succeed" while generation fails
#
# On the DGX Spark (or any CUDA machine) the model moves to the GPU and the step counts scale up automatically; on CPU the default run takes about 15 s.

# %%
import sys
sys.path.insert(0, "../code/lab_gpt")              # <- point this at your own lab folder to test your code
sys.path.insert(0, ".")

import contextlib
import math
import time
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from nbhelpers import device, scaled, PAPER_TXT

from my_gpt import GPT, GPTConfig, generate
from train_gpt import (CharTokenizer, load_text, split_data, get_batch, lr_at, make_optimizer,
                       autocast_context, estimate_loss)

dev = device()
text = load_text(PAPER_TXT)
tok = CharTokenizer(sorted(set(text)))
train_data, val_data = split_data(tok.encode(text))
print(f"device {dev}; {len(text):,} characters, vocab {tok.vocab_size}; train {len(train_data):,} / val {len(val_data):,} tokens")
# %matplotlib inline


def train(model, steps, block=128, batch=32, lr=1e-3, min_lr=1e-4, warmup=None, weight_decay=0.1,
          clip=1.0, eval_every=100, eval_batches=10, seed=0, log=True):
    """The lab's Step 9 loop: AdamW groups, warmup + cosine, clipping, bf16 autocast, best-checkpoint rule."""
    torch.manual_seed(seed)
    warmup = warmup if warmup is not None else max(10, steps // 10)
    model.to(dev).train()
    opt = make_optimizer(model, lr, weight_decay)
    ctx = autocast_context(dev)
    hist, best, best_state, t0 = [], float("inf"), None, time.time()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, lr, min_lr, warmup, steps)
        x, y = get_batch(train_data, block, batch)
        x, y = x.to(dev), y.to(dev)
        with ctx:
            logits = model(x)
        loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step(); opt.zero_grad(set_to_none=True)
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            val = estimate_loss(model, val_data, block, batch, eval_batches, ctx, dev)
            hist.append((step + 1, loss.item(), val))
            if val < best:
                best, best_state = val, {k: v.detach().clone() for k, v in model.state_dict().items()}
            if log:
                print(f"  step {step + 1:5d}  train {loss.item():.3f}  val {val:.3f}  ({time.time() - t0:.0f}s)")
    model.load_state_dict(best_state)
    model.eval()
    return hist, best


# %% [markdown]
# ## Train a small GPT
#
# The lab's default is `d_model=128`, 6 layers, 4 heads, 2 KV heads, `d_ff=352`, block 128, 300 steps. Here: 4 layers and 400 steps on CPU (about 15 s), 2,000 steps on a GPU.

# %%
steps = scaled(400, 2000)                          # <- edit me

cfg = GPTConfig(vocab_size=tok.vocab_size, d_model=128, n_layers=4, n_heads=4, n_kv_heads=2, d_ff=352, max_seq_len=256)
torch.manual_seed(0)
model = GPT(cfg)
print(f"{model.num_params():,} parameters")
hist, best = train(model, steps)
print(f"best val loss {best:.3f} (perplexity {math.exp(best):.1f} per character; uniform would be {tok.vocab_size})")

# %% [markdown]
# ## Change the hyperparameters
#
# Each entry trains a fresh model for `run_steps` steps and reports the best validation loss. Try fewer/more layers, 1 vs 4 KV heads (GQA vs MHA), a bigger `d_ff`, a different learning rate.

# %%
experiments = {                                    # <- edit me
    "4 layers (above)":   dict(n_layers=4),
    "2 layers":           dict(n_layers=2),
    "4 layers, MHA (4 kv heads)": dict(n_layers=4, n_kv_heads=4),
    "4 layers, lr 3e-3":  dict(n_layers=4, lr=3e-3),
}
run_steps = scaled(300, 1500)

results = {}
for name, kw in experiments.items():
    kw = dict(kw)
    lr = kw.pop("lr", 1e-3)
    base = dict(vocab_size=tok.vocab_size, d_model=128, n_heads=4, n_kv_heads=2, d_ff=352, max_seq_len=256)
    m = GPT(GPTConfig(**{**base, **kw}))                           # the experiment's keys override the base
    t0 = time.time()
    h, b = train(m, run_steps, lr=lr, log=False)
    results[name] = h
    print(f"{name:30s} {m.num_params():8,d} params  best val {b:.3f}  ({time.time() - t0:.0f}s)")
fig, ax = plt.subplots(figsize=(6.5, 3.2))
for name, h in results.items():
    ax.plot([s for s, _, _ in h], [v for _, _, v in h], "-o", ms=3, lw=1.2, label=name)
ax.set(xlabel="step", ylabel="validation loss (nats/char)"); ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# ## Generate with temperature, top-k, top-p
#
# `generate` (the lab's Step 7) samples one character at a time with the KV cache. Temperature 0 is greedy and tends to loop; 1.0 is the model's own distribution; top-k / top-p cut off the unlikely tail.

# %%
prompt_text, n_new = "The Transformer ", 200       # <- edit me
settings = [dict(temperature=0.0), dict(temperature=0.5), dict(temperature=1.0),
            dict(temperature=1.0, top_k=5), dict(temperature=1.2, top_p=0.9)]   # <- edit me

prompt = torch.tensor([tok.encode(prompt_text)], device=dev)
for kw in settings:
    torch.manual_seed(0)
    out = generate(model, prompt, n_new, **kw)
    print(f"--- {kw}\n{tok.decode(out[0].tolist())}\n")

# %% [markdown]
# ## Attention patterns on a string
#
# After a forward pass each block's attention keeps its weights in `.attn_weights` (B, H, T, T). The summary (as in the lab's `look_inside.py`) reports where each head's weight goes on average: on the token itself, on the previous token, on the first token.

# %%
probe_text = "attention is all you need"           # <- edit me
show_layer, show_heads = 0, (0, 1)                 # <- edit me

idx = torch.tensor([tok.encode(probe_text)], device=dev)
model.eval()
with torch.no_grad():
    model(idx)
chars = list(probe_text)
print(f"{'layer':>5} {'head':>4} {'self':>6} {'prev':>6} {'first':>6}")
for L_, block in enumerate(model.blocks):
    w = block.attn.attn_weights[0]                                   # (H, T, T)
    for h in range(w.size(0)):
        print(f"{L_:5d} {h:4d} {w[h].diagonal().mean():6.2f} {w[h].diagonal(-1).mean():6.2f} {w[h, 1:, 0].mean():6.2f}")
fig, ax = plt.subplots(1, len(show_heads), figsize=(4.5 * len(show_heads), 4.2))
for a, h in zip(ax, show_heads):
    w = model.blocks[show_layer].attn.attn_weights[0, h].cpu()
    a.imshow(w, cmap="Blues", vmin=0, vmax=1)
    a.set(xticks=range(len(chars)), xticklabels=chars, yticks=range(len(chars)), yticklabels=chars,
          title=f"layer {show_layer} head {h} (rows = query, cols = key)")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## Inspect the KV cache
#
# `model.new_cache()` returns one dict per block. Feed the prompt, then one token at a time, and watch `cache[i]["k"]` grow along the sequence axis (shape `(B, n_kv_heads, T_so_far, d_head)`). The logits for the newest token must equal those of a full recompute. Then the benchmark from the lab's `generate.py --bench`.

# %%
cache = model.new_cache()
with torch.no_grad():
    logits = model(prompt, cache)[:, -1]
    print(f"after the prompt ({prompt.shape[1]} tokens): cache[0]['k'] shape {tuple(cache[0]['k'].shape)} "
          f"= (B, n_kv_heads, T, d_head); {len(cache)} blocks")
    seq = prompt
    for step in range(3):
        nxt = logits.argmax(-1, keepdim=True)
        seq = torch.cat([seq, nxt], dim=1)
        logits = model(nxt, cache)[:, -1]                            # feed ONE token; keys/values come from the cache
        full = model(seq)[:, -1]                                     # recompute everything, no cache
        print(f"step {step + 1}: fed 1 token, cache T = {cache[0]['k'].shape[2]}, "
              f"max |cached logits - full recompute| = {(logits - full).abs().max():.1e}")
    kv_bytes = sum(c["k"].numel() + c["v"].numel() for c in cache) * cache[0]["k"].element_size()
    print(f"cache size now: {kv_bytes:,} bytes for {cache[0]['k'].shape[2]} tokens "
          f"(2 * n_layers * n_kv_heads * d_head * 4 bytes = {2 * cfg.n_layers * cfg.n_kv_heads * (cfg.d_model // cfg.n_heads) * 4:,} per token)")

n_bench = scaled(150, 1000, what="tokens")
for use_cache in (False, True):
    t0 = time.time()
    out = generate(model, prompt, n_bench, temperature=0, use_cache=use_cache)
    dt = time.time() - t0
    print(f"cache={str(use_cache):5s} {n_bench} tokens in {dt:5.2f}s ({n_bench / dt:6.1f} tok/s)  ...{tok.decode(out[0, -30:].tolist())!r}")

# %% [markdown]
# ## Remove the causal mask
#
# The mask is built inside `CausalSelfAttention.forward` with `torch.ones(T, Tk).tril(...)`. The context manager below makes `tril` a no-op for the duration of one training run, so every position can see every other, including the next token it is supposed to predict. Training loss collapses to almost 0 (the model copies the answer from its input); then, with the mask back, the same weights are useless and generation is garbage.

# %%
@contextlib.contextmanager
def no_causal_mask():
    original = torch.Tensor.tril
    torch.Tensor.tril = lambda self, diagonal=0: torch.ones_like(self)   # a deliberate hack for this experiment only
    try:
        yield
    finally:
        torch.Tensor.tril = original


cheat = GPT(GPTConfig(vocab_size=tok.vocab_size, d_model=128, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=352, max_seq_len=256))
with no_causal_mask():
    print("training WITHOUT the causal mask:")
    _, best_cheat = train(cheat, scaled(200, 600), eval_every=50)
    print(f"  best 'validation' loss without the mask: {best_cheat:.3f}  (it reads the answer from the future)")
ctx = autocast_context(dev)
print(f"the same weights, mask restored: val loss {estimate_loss(cheat, val_data, 128, 32, 10, ctx, dev):.3f} "
      f"(uniform guessing would be ln {tok.vocab_size} = {math.log(tok.vocab_size):.3f}); honest model above: {best:.3f}")
torch.manual_seed(0)
print("generation from the cheating model:", repr(tok.decode(generate(cheat, prompt, 80, temperature=0.5)[0].tolist())))
