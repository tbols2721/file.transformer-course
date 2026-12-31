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
# # Notebook 16: Probability and information theory, measured
#
# Companion to [Chapter 16: Probability & information theory for language models](../tutorial/16_probability_and_information_theory.md).
# All functions come from `code/10_information_theory.py`; this notebook feeds them your own distributions and re-runs the chapter's measurements on the paper's text.
#
# **What you can tinker with**
# - entropy, cross-entropy and KL on editable distributions `p` and `q` (§16.3–16.4)
# - temperature vs entropy for any logit vector (§16.7)
# - the code-length comparison on the paper text (§16.5–16.6): n-gram order, smoothing, and a tiny GPT you train here
# - arithmetic coding of any string; top-k / top-p on any distribution
# - calibration: reliability diagrams and ECE for the bigram model and the GPT, with an editable number of bins (§16.8)
#
# The one slow cell trains a 2-layer character GPT for 800 steps (about 20 s on CPU; the training loop in `code/10_information_theory.py` runs on the CPU even on a GPU machine).

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")

import math
import numpy as np
import torch
import matplotlib.pyplot as plt
from collections import Counter
from nbhelpers import load_module, PAPER_TXT

it = load_module("10_information_theory.py")
np.set_printoptions(precision=4, suppress=True)
# %matplotlib inline

# %% [markdown]
# ## 16.3–16.4 Entropy, cross-entropy, KL
#
# `CE(p, q) = H(p) + KL(p || q)` and `KL >= 0` (Gibbs). Edit `p` and `q` (they are normalised for you). Notice that KL is not symmetric.

# %%
p = np.array([0.5, 0.3, 0.2])            # <- the "true" distribution
q = np.array([0.4, 0.4, 0.2])            # <- the model's distribution
p, q = p / p.sum(), q / q.sum()

print(f"H(p)      = {it.entropy(p):.4f} nats = {it.entropy(p, 2):.4f} bits")
print(f"CE(p, q)  = {it.cross_entropy(p, q):.4f} nats")
print(f"KL(p||q)  = {it.kl_divergence(p, q):.4f} nats")
print(f"H + KL    = {it.entropy(p) + it.kl_divergence(p, q):.4f}  (== CE)")
print(f"KL(q||p)  = {it.kl_divergence(q, p):.4f} nats  (not symmetric)")
print(f"uniform over {len(p)}: H = ln {len(p)} = {math.log(len(p)):.4f} nats (the maximum)")

# %% [markdown]
# ## 16.7 Temperature vs entropy
#
# `softmax(logits / T)`: as `T` goes from 0 to infinity the entropy rises monotonically from 0 to `log2 V`. Edit the logits (any length).

# %%
logits = np.array([2.0, 1.0, 0.1])       # <- edit me

Ts = np.logspace(-1, 1, 200)
H = [it.entropy(it.softmax(logits, T), 2) for T in Ts]
for T in (0.1, 0.5, 1.0, 2.0, 10.0):
    print(f"T = {T:5.1f}: p = {it.softmax(logits, T)}  H = {it.entropy(it.softmax(logits, T), 2):.4f} bits")
fig, ax = plt.subplots(figsize=(6.5, 3))
ax.plot(Ts, H, color="#2a78d6", lw=2)
ax.axhline(math.log2(len(logits)), color="#898781", ls=":", lw=1)
ax.text(0.11, math.log2(len(logits)) + 0.05, f"log2 {len(logits)} = {math.log2(len(logits)):.3f}", fontsize=8)
ax.set(xscale="log", xlabel="temperature T", ylabel="entropy (bits)", title="entropy of softmax(logits / T)")
plt.show()

# %% [markdown]
# ## 16.5–16.6 Code length on the paper's text: unigram, bigram, trigram, tiny GPT
#
# A model that assigns probability `P` to the held-out text can compress it to `-log2 P` bits. Lower bits/char = better model = better compressor. The first 90% of the paper is the training text, the last 10% is held out. Edit the n-gram orders and the smoothing `alpha`.

# %%
text = " ".join(PAPER_TXT.read_text(encoding="utf-8").split())
chars = sorted(set(text)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
ids = [stoi[c] for c in text]
split = int(0.9 * len(ids))
train_ids, val_ids = ids[:split], ids[split:]
START = 2                                              # score positions 2.. so every model has context
print(f"{len(text):,} characters, {V} symbols; train {len(train_ids):,} / held-out {len(val_ids):,}")

orders = (1, 2, 3, 4)                                   # <- edit me
alpha = 0.01                                            # <- add-alpha smoothing, edit me
models, results = {}, {}
for n in orders:
    models[n] = it.CharNGram(n, V, alpha=alpha).fit(train_ids)
    results[f"{n}-gram"] = models[n].log2_probs_on(val_ids, START)
print(f"{'model':10s} {'bits/char':>10s} {'PPL/char':>9s}")
print(f"{'raw 8-bit':10s} {8.0:10.4f}")
print(f"{'fixed-code':10s} {math.log2(V):10.4f} {V:9d}")
for name, lp in results.items():
    print(f"{name:10s} {-lp.mean():10.4f} {2 ** -lp.mean():9.3f}")

# %% [markdown]
# Now the tiny GPT (2 layers, d = 64) from Chapter 3's script, trained with the chapter's recipe. Compare its bits/char with the n-grams: it is scored on exactly the same positions (whole 64-character blocks of the held-out text).

# %%
gpt_steps = 800                                         # <- the chapter uses 800 (about 20 s); try 200 or 2000

train_t, val_t = torch.tensor(train_ids), torch.tensor(val_ids)
mod = it.load_tiny_gpt_module()
gpt = it.train_char_gpt(mod, train_t, V, steps=gpt_steps, label_smoothing=0.0)
lp_gpt, conf_gpt, corr_gpt, gpt_logits = it.gpt_eval(gpt, val_t, 64, START)
n_gpt = len(lp_gpt)
sizes = {"raw 8-bit": 8.0, f"fixed log2({V})": math.log2(V)}
for name, lp in results.items():
    sizes[name] = -lp[:n_gpt].mean()
sizes[f"tiny GPT ({gpt_steps} steps)"] = -lp_gpt.mean()
print(f"all models scored on the same {n_gpt:,} positions")
for name, bpc in sizes.items():
    print(f"{name:22s} {bpc:8.4f} bits/char  -> {bpc * n_gpt / 8:7.0f} bytes for the held-out text")

fig, ax = plt.subplots(figsize=(6.5, 3))
names = list(sizes)[::-1]
ax.barh(names, [sizes[n] for n in names], color="#2a78d6", height=0.55)
for i, n in enumerate(names):
    ax.text(sizes[n] + 0.08, i, f"{sizes[n]:.2f}", va="center", fontsize=8)
ax.set(xlabel="bits per character on held-out text (lower = better)", xlim=(0, 9.2))
ax.set_title("code length = cross-entropy", fontsize=10, loc="left")
plt.show()

# %% [markdown]
# **Real logits, real entropy.** One logit vector from the GPT you just trained, at several temperatures (compare with the toy vector above).

# %%
real = gpt_logits[0, -1].numpy()
for T in (0.5, 1.0, 2.0):
    print(f"T = {T}: H = {it.entropy(it.softmax(real, T), 2):.3f} bits   (max log2 {V} = {math.log2(V):.3f})")
print("top-5 next characters at T = 1:", [(chars[i], round(float(it.softmax(real)[i]), 3)) for i in np.argsort(-real)[:5]])

# %% [markdown]
# ## 16.6 Arithmetic coding of a string
#
# Under the character unigram, the final interval's width equals `P(string)`, and naming a point inside it costs about `-log2 P` bits. Edit `s`.

# %%
s = "attention"                                         # <- edit me (characters that occur in the paper)

uni = it.unigram_mle(text)
low, high = it.arithmetic_code(s, uni, chars)
width = high - low
logp = sum(math.log2(uni[c]) for c in s)
print(f"P('{s}') under the unigram = 2^({logp:.3f}) = {2 ** logp:.3e}")
print(f"final interval width      = {float(width):.3e}  (equals P)")
print(f"bits needed: ceil(-log2 width) + 1 = {math.ceil(-math.log2(width)) + 1}   vs raw 8 * {len(s)} = {8 * len(s)}")
lp_bi = math.log2(uni[s[0]]) + sum(math.log2(models[2].prob([stoi[a]], stoi[b])) for a, b in zip(s, s[1:]))
print(f"under the bigram model: {-lp_bi:.2f} bits")

# %% [markdown]
# ## 16.7 Top-k and top-p on a distribution you choose

# %%
p6 = np.array([0.40, 0.25, 0.15, 0.10, 0.06, 0.04])     # <- edit me
k, top_p = 3, 0.75                                      # <- edit me

p6 = p6 / p6.sum()
order = np.argsort(-p6)
topk = np.zeros_like(p6); topk[order[:k]] = p6[order[:k]]
cum = np.cumsum(p6[order]); nkeep = int(np.searchsorted(cum, top_p) + 1)
topp = np.zeros_like(p6); topp[order[:nkeep]] = p6[order[:nkeep]]
print(f"p = {p6}   H = {it.entropy(p6, 2):.3f} bits")
print(f"top-k (k={k}): keep mass {topk.sum():.2f} -> {topk / topk.sum()}   H = {it.entropy(topk / topk.sum(), 2):.3f} bits")
print(f"top-p (p={top_p}): cumulative {cum.round(2)} -> keep {nkeep} tokens -> {topp / topp.sum()}")

# %% [markdown]
# Greedy vs sampled text from the tiny GPT: greedy repeats itself (low distinct-4-gram fraction), sampling at T = 1 does not.

# %%
prompt = "The Transformer "                             # <- edit me
n_new, temperature, top_k = 200, 1.0, None              # <- edit me

idx = torch.tensor([[stoi[c] for c in prompt]])
torch.manual_seed(0)
sampled = gpt.generate(idx.clone(), n_new, temperature=temperature, top_k=top_k)
greedy = gpt.generate(idx.clone(), n_new, temperature=1e-3)   # near-zero temperature = greedy
dec = lambda t: "".join(chars[i] for i in t[0].tolist())
def distinct4(s_):
    grams = [s_[i:i + 4] for i in range(len(s_) - 3)]
    return len(set(grams)) / len(grams)
print(f"greedy:  {dec(greedy)[len(prompt):][:160]!r}\n   distinct 4-grams {distinct4(dec(greedy)):.3f}")
print(f"sampled: {dec(sampled)[len(prompt):][:160]!r}\n   distinct 4-grams {distinct4(dec(sampled)):.3f}")

# %% [markdown]
# ## 16.8 Calibration: reliability diagrams and ECE
#
# For every held-out character, the model's confidence (its max probability) is binned; a calibrated model is right 70% of the time when it says 70%. ECE is the bin-weighted gap. Edit `n_bins`.

# %%
n_bins = 10                                             # <- edit me

conf_bi, corr_bi = (a[:n_gpt] for a in models[2].max_prob_on(val_ids, START))
panels = [("bigram", conf_bi, corr_bi), (f"tiny GPT ({gpt_steps} steps)", conf_gpt, corr_gpt)]
fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 3.2), sharey=True)
for ax, (name, cf, cr) in zip(np.atleast_1d(axes), panels):
    e, rows = it.expected_calibration_error(cf, cr, n_bins=n_bins)
    print(f"{name:24s} accuracy {cr.mean():.3f}  mean confidence {cf.mean():.3f}  ECE {e:.4f}")
    centers = [(lo + hi) / 2 for lo, hi, n_, a, c in rows]
    accs = [0 if n_ == 0 else a for lo, hi, n_, a, c in rows]
    ax.bar(centers, accs, width=0.8 / n_bins, color="#2a78d6")
    ax.plot([0, 1], [0, 1], color="#898781", ls="--", lw=1)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="confidence", title=f"{name}\nECE = {e:.3f}")
np.atleast_1d(axes)[0].set_ylabel("accuracy in bin")
plt.tight_layout(); plt.show()
