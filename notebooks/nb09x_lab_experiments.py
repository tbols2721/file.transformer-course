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
# # Notebook 9x: Experiments on the Transformer you built in the Chapter 9 lab
#
# Companion to [Chapter 9: LAB, build it yourself from a blank terminal](../tutorial/09_build_it_yourself.md).
# This is **not** a notebook version of the lab: do the lab in files, as the chapter says. Come here afterwards to poke at the result. The model is the lab's reference solution `code/lab_solution/my_transformer.py`; the data, greedy decoder and text helpers are loaded from `code/lab_solution/train_reverse.py` (that script trains at import time, so `nbhelpers.load_defs` pulls out only the definitions). If you want to experiment on **your own** `my_transformer.py`, change the first `sys.path.insert` to its folder.
#
# **What you can do here**
# - train the lab Transformer on digit reversal in ~10 s and watch accuracy climb
# - change hyperparameters (`d_model`, heads, layers, `d_ff`, dropout, warmup, steps) and compare
# - decode with **temperature / top-k / top-p** instead of greedy and see when sampling starts to make mistakes
# - print and plot the **attention patterns** (encoder self-attention and decoder cross-attention)
# - inspect what a **KV cache** would store: the decoder's keys/values for earlier positions do not change between steps
# - **remove the causal mask** and watch training "succeed" while decoding fails
#
# The lab's own scripts are CPU-only (they build their tensors on the CPU), and this model is tiny, so the notebook stays on the CPU on purpose; 1,000 training steps take about 15 s.

# %%
import sys
sys.path.insert(0, "../code/lab_solution")         # <- point this at your own lab folder to test your code
sys.path.insert(0, "../code/lab_gpt")              # for sample_next (temperature / top-k / top-p)
sys.path.insert(0, ".")

import math
import time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from nbhelpers import load_defs

import my_transformer as mt
from my_transformer import Transformer
from my_gpt import sample_next

ns = dict(torch=torch, nn=nn, Transformer=Transformer)
load_defs("lab_solution/train_reverse.py",
          ["PAD", "BOS", "EOS", "VOCAB", "MAX_LEN", "make_batch", "greedy_decode", "to_text"], ns)
PAD, BOS, EOS, VOCAB, MAX_LEN = ns["PAD"], ns["BOS"], ns["EOS"], ns["VOCAB"], ns["MAX_LEN"]
make_batch, greedy_decode, to_text = ns["make_batch"], ns["greedy_decode"], ns["to_text"]
torch.manual_seed(0)
# %matplotlib inline


def accuracy(model, n=200):
    src, _, tgt_out = make_batch(n)
    pred = greedy_decode(model, src)
    return sum(to_text(p) == to_text(t) for p, t in zip(pred, tgt_out)) / n


def train(model, steps=1000, warmup=400, batch=64, log_every=200, seed=0):
    """The lab's Step 10 loop: label-smoothed CE, Adam(0.9, 0.98, 1e-9), the paper's LR schedule (Eq. 3)."""
    torch.manual_seed(seed)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    lr_at = lambda s: model.d_model ** -0.5 * min(s ** -0.5, s * warmup ** -1.5)  # noqa: E731
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_at(s + 1))
    losses, t0 = [], time.time()
    for step in range(1, steps + 1):
        model.train()
        src, tgt_in, tgt_out = make_batch(batch)
        logits = model(src, tgt_in)
        loss = loss_fn(logits.reshape(-1, VOCAB), tgt_out.reshape(-1))
        optimizer.zero_grad(); loss.backward(); optimizer.step(); scheduler.step()
        losses.append(loss.item())
        if log_every and step % log_every == 0:
            print(f"  step {step:4d}  loss {loss.item():.3f}  accuracy {accuracy(model):.0%}  ({time.time() - t0:.0f}s)")
    return losses


# %% [markdown]
# ## Train the lab model
#
# The lab's configuration: `d_model=64`, 4 heads, 2 layers, `d_ff=256`, dropout 0.1, 2,000 steps. 1,000 steps already reach 100% here.

# %%
steps = 1000                                       # <- edit me (the lab uses 2000)

model = Transformer(vocab_size=VOCAB, d_model=64, n_heads=4, n_layers=2, d_ff=256, dropout=0.1, pad_idx=PAD)
print(f"{sum(p.numel() for p in model.parameters()):,} parameters")
losses = train(model, steps=steps)
for _ in range(3):
    src, _, _ = make_batch(1)
    print(f"input: {to_text(src[0]):20s} -> output: {to_text(greedy_decode(model, src)[0])}")

# %% [markdown]
# ## Change the hyperparameters
#
# Each entry is one run; accuracy is on 200 fresh inputs. Try one layer, one head, a narrow `d_model`, no dropout, or a short warmup (the paper's schedule peaks at step `warmup`; with `warmup=50` the peak LR is much larger).

# %%
experiments = {                                    # <- edit me
    "lab default":          dict(d_model=64, n_heads=4, n_layers=2, d_ff=256, dropout=0.1),
    "1 layer":              dict(d_model=64, n_heads=4, n_layers=1, d_ff=256, dropout=0.1),
    "d_model 16, 1 head":   dict(d_model=16, n_heads=1, n_layers=2, d_ff=64, dropout=0.1),
}
run_steps, run_warmup = 600, 400                   # <- edit me

curves = {}
for name, kw in experiments.items():
    torch.manual_seed(0)
    m = Transformer(vocab_size=VOCAB, pad_idx=PAD, **kw)
    t0 = time.time()
    curves[name] = train(m, steps=run_steps, warmup=run_warmup, log_every=0)
    print(f"{name:22s} {sum(p.numel() for p in m.parameters()):8,d} params  final loss {curves[name][-1]:.3f}  "
          f"accuracy {accuracy(m):4.0%}  ({time.time() - t0:.0f}s)")
fig, ax = plt.subplots(figsize=(6.5, 3.2))
for name, c in curves.items():
    ax.plot(c, lw=1.2, label=name)
ax.set(xlabel="step", ylabel="label-smoothed cross-entropy", ylim=(0, 3)); ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# ## Decode with temperature, top-k, top-p
#
# The lab decodes greedily (argmax). `sample_next` from the Chapter 19 lab applies temperature, top-k and top-p to the same logits. On a task with one right answer, sampling at high temperature introduces mistakes: count them. Edit the settings and the seed.
#
# Three terms that Chapter 10.8 defines properly (read this cell now, the chapter later): *sampling* draws the next token at random from the softmax probabilities instead of taking the argmax; *temperature* divides the logits before the softmax (below 1 sharpens the distribution, above 1 flattens it, 0 here means greedy); *top-k* samples only among the k most likely tokens; *top-p* samples only among the smallest set of most likely tokens whose probabilities add up to at least p.

# %%
settings = [dict(temperature=0.0), dict(temperature=0.7), dict(temperature=1.0), dict(temperature=1.5),
            dict(temperature=1.5, top_k=2), dict(temperature=1.5, top_p=0.5)]   # <- edit me
n_eval, seed = 200, 0                              # <- edit me


@torch.no_grad()
def sample_decode(model, src, max_len=MAX_LEN + 1, **kw):
    model.eval()
    memory, src_mask = model.encode(src)
    ys = torch.full((src.size(0), 1), BOS)
    for _ in range(max_len):
        logits = model.decode(ys, memory, src_mask)[:, -1]           # (B, vocab) for the newest position
        ys = torch.cat([ys, sample_next(logits, **kw)], dim=1)
    return ys[:, 1:]


torch.manual_seed(seed)
src, _, tgt_out = make_batch(n_eval)
for kw in settings:
    torch.manual_seed(seed)
    pred = sample_decode(model, src, **kw)
    acc = sum(to_text(p) == to_text(t) for p, t in zip(pred, tgt_out)) / n_eval
    print(f"{str(kw):45s} exact match {acc:5.1%}   e.g. {to_text(src[0])} -> {to_text(pred[0])}")

# %% [markdown]
# ## Look at the attention patterns
#
# After a forward pass each `MultiHeadAttention` keeps its last weights in `.attn_weights` (B, H, Tq, Tk). The recorded chapter run shows an **anti-diagonal**, with output step `k` attending to input position `n-1-k`. Correct reversal does not require that map: encoder states can mix positions. Edit the digits and the layer.

# %%
digits = [1, 2, 3, 4, 5, 6]                        # <- edit me
layer = 1                                          # <- which decoder / encoder layer to show

src = torch.tensor([[d + 3 for d in digits]])      # digit d is token id d + 3
out = greedy_decode(model, src)
model.eval()
with torch.no_grad():
    model(src, torch.cat([torch.tensor([[BOS]]), out[:, :len(digits)]], dim=1))
print("input", digits, "-> output", to_text(out[0]))
cross = model.decoder.layers[layer].cross_attn.attn_weights[0]   # (H, T, S)
enc = model.encoder.layers[layer].self_attn.attn_weights[0]      # (H, S, S)
H = cross.shape[0]
fig, ax = plt.subplots(2, H, figsize=(2.6 * H, 5.2))
for h in range(H):
    ax[0, h].imshow(cross[h], cmap="Blues", vmin=0, vmax=1)
    ax[0, h].set(title=f"dec L{layer} cross-attn head {h}", xticks=range(len(digits)), xticklabels=digits,
                 yticks=range(cross.shape[1]), yticklabels=[f"out{i + 1}" for i in range(cross.shape[1])])
    ax[1, h].imshow(enc[h], cmap="Blues", vmin=0, vmax=1)
    ax[1, h].set(title=f"enc L{layer} self-attn head {h}", xticks=range(len(digits)), xticklabels=digits,
                 yticks=range(len(digits)), yticklabels=digits)
for a in ax.flat:
    a.tick_params(labelsize=7)
plt.tight_layout(); plt.show()
print("cross-attention averaged over heads (rows = output step, cols = input digit):")
print(cross.mean(0).round(decimals=2))

# %% [markdown]
# ## What a KV cache would store
#
# The lab's decoder recomputes everything at every generation step. A *KV cache* ("key–value cache", defined in Chapter 10.8 and built in Chapter 19) stores each layer's keys and values for the positions already produced. Here is the evidence that caching is legal: the keys/values the decoder computes for the first `t` positions are **identical** whether the decoder input has `t` or `t+1` tokens (causal masking makes earlier positions blind to later ones). The second part counts what the uncached decoder re-does: to produce `n` tokens it runs the decoder over `1 + 2 + ... + n` positions instead of `n`.

# %%
layer0 = model.decoder.layers[0].self_attn
captured = {}
hook = layer0.w_k.register_forward_hook(lambda m, i, o: captured.setdefault("k", []).append(o.detach()))
model.eval()
with torch.no_grad():
    memory, src_mask = model.encode(src)
    ys3 = torch.cat([torch.tensor([[BOS]]), out[:, :2]], dim=1)      # 3 decoder tokens
    ys4 = torch.cat([torch.tensor([[BOS]]), out[:, :3]], dim=1)      # 4 decoder tokens
    model.decode(ys3, memory, src_mask)
    model.decode(ys4, memory, src_mask)
hook.remove()
k3, k4 = captured["k"]
print(f"keys of decoder layer 0 with 3 tokens: {tuple(k3.shape)}; with 4 tokens: {tuple(k4.shape)}")
print(f"max |K[:3] (3-token run) - K[:3] (4-token run)| = {(k3[:, :3] - k4[:, :3]).abs().max():.1e}  "
      "-> the first 3 rows could have been cached")
print(f"a cache for this model would hold, per layer: K and V of shape (B, {k4.shape[1]}, d_model={k4.shape[2]}) for self-attention, "
      f"plus the encoder memory's K and V ({tuple(memory.shape)}) for cross-attention")

seen = []
hook = layer0.w_k.register_forward_hook(lambda m, i, o: seen.append(o.shape[1]))   # positions processed per call
with torch.no_grad():
    for n in (5, 10, 50):
        seen.clear()
        s_, _, _ = make_batch(4)
        sample_decode(model, s_, max_len=n, temperature=0.0)
        print(f"generate {n:2d} tokens without a cache: the decoder processed {sum(seen):4d} positions "
              f"(= n(n+1)/2 = {n * (n + 1) // 2}); with a cache it would process {n}")
hook.remove()

# %% [markdown]
# ## Remove the causal mask
#
# `make_tgt_mask` combines the padding mask with the "no looking ahead" triangle. The cell replaces it with the padding mask only and trains a fresh model. Training loss drops to the label-smoothing floor almost immediately (position `t` can simply *read* token `t+1` from its input), but greedy decoding, which never has the future, fails completely. The original mask is restored afterwards.

# %%
original_make_tgt_mask = mt.make_tgt_mask
mt.make_tgt_mask = lambda tgt, pad_idx: (tgt != pad_idx).unsqueeze(1).unsqueeze(2)   # padding only: the future is visible
try:
    cheat = Transformer(vocab_size=VOCAB, d_model=64, n_heads=4, n_layers=2, d_ff=256, dropout=0.1, pad_idx=PAD)
    print("training WITHOUT the causal mask:")
    cheat_losses = train(cheat, steps=400, log_every=100)
    src, _, tgt_out = make_batch(5)
    for s_, t_ in zip(src, tgt_out):
        print(f"  input {to_text(s_):20s} -> greedy output {to_text(greedy_decode(cheat, s_[None])[0]):20s} (expected {to_text(t_)})")
finally:
    mt.make_tgt_mask = original_make_tgt_mask
print("\nmask restored; the properly trained model still works:", accuracy(model))
