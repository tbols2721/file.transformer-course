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
# # Notebook 25: Efficient attention, SSMs and speculative decoding, hands on
#
# Companion to [Chapter 25: Efficient attention, long context, SSMs](../tutorial/25_efficient_attention_and_ssms.md).
# Everything is imported from `code/17_efficient_attention.py` (which itself builds on the Chapter 19 lab GPT in `code/lab_gpt/`).
#
# **What you can tinker with**
# - §25.3 the tiled FlashAttention forward/backward vs standard attention: sizes, tile size, causal or not; the activation memory saved
# - §25.4 sliding-window and dilated masks, and the receptive field after `n` layers
# - §25.5 linear attention: parallel = recurrent = chunked, and a timing plot of `T^2` vs `T` scaling
# - §25.6 a tiny SSM: ZOH vs Euler discretisation, recurrence vs FFT convolution, sequential vs parallel scan, a Mamba block
# - §25.7 speculative decoding on the lab GPT: draft length `k`, temperature, and the exactness check
#
# The two short trainings (target and draft GPT for speculative decoding) use the chapter's CPU training loop and take about 20 s together; the attention checks run on the GPU when there is one.

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, "../code/lab_gpt")
sys.path.insert(0, ".")

import math
import time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from nbhelpers import load_module, device, scaled

eff = load_module("17_efficient_attention.py")
dev = device()
print("device:", dev)
# %matplotlib inline

# %% [markdown]
# ## 25.3 FlashAttention: tiles + online softmax, never the (T, T) matrix
#
# `flash_attention` computes the forward in tiles of `block x block` (rescaling the running softmax as new tiles arrive) and recomputes the probabilities tile by tile in the backward from the saved log-sum-exp. It must agree with the standard implementation to float64 precision. Edit the sizes.

# %%
B, Hh, T, d, block = 2, 3, 200, 64, 32   # <- edit me (T need not be a multiple of block)
causal = True                            # <- edit me

torch.manual_seed(0)
q, k, v = (torch.randn(B, Hh, T, d, dtype=torch.float64, device=dev, requires_grad=True) for _ in range(3))
o_std = eff.standard_attention(q, k, v, causal=causal)
o_fl = eff.flash_attention(q, k, v, causal=causal, block=block)
print(f"forward:  max |flash - standard| = {(o_std - o_fl).abs().max().item():.2e}")
dO = torch.randn_like(o_std)
g_std = torch.autograd.grad(o_std, (q, k, v), dO)
g_fl = torch.autograd.grad(o_fl, (q, k, v), dO)
for name, a, b in zip("dQ dK dV".split(), g_std, g_fl):
    print(f"backward: max |{name} flash - {name} autograd| = {(a - b).abs().max().item():.2e}")

T1 = 1024                                # <- edit me
q1, k1, v1 = (torch.randn(T1, 64, requires_grad=True) for _ in range(3))
b_std, b_fl = eff.saved_bytes(eff.standard_attention, q1, k1, v1), eff.saved_bytes(eff.flash_attention, q1, k1, v1)
print(f"\nbytes saved for backward at T={T1}, d=64, float32: standard {b_std:,} vs flash {b_fl:,} -> {b_std / b_fl:.1f}x less "
      f"(standard keeps the {T1}x{T1} matrix; flash keeps O(T d) plus one number per row)")

# %% [markdown]
# ## 25.4 Sliding-window and dilated masks; receptive field
#
# Query `i` may attend key `j` if `0 <= i - j < window` and `(i - j) % dilation == 0`. Stacking `n` layers lets information travel `n (window - 1)` positions back. Edit `window`, `dilation` and the depth.

# %%
T_mask, window, dilation = 16, 4, 1      # <- edit me
depths = (1, 2, 4, 8)                    # <- edit me

m = eff.sliding_window_mask(T_mask, window, dilation)
fig, ax = plt.subplots(1, 1 + len(depths), figsize=(2.6 * (1 + len(depths)), 2.8))
ax[0].imshow(m, cmap="Blues", vmin=0, vmax=1); ax[0].set_title(f"mask (w={window}, dil={dilation})", fontsize=9)
for a, n_layers in zip(ax[1:], depths):
    rf = eff.receptive_field(m, n_layers)
    a.imshow(rf, cmap="Blues", vmin=0, vmax=1); a.set_title(f"reach after {n_layers} layers", fontsize=9)
    print(f"{n_layers} layers: the last token can see {rf[-1].sum().item():2d} tokens  (1 + L(w-1) = {1 + n_layers * (window - 1)}, capped at T)")
for a in ax:
    a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 25.5 Linear attention: three equal forms, and `T` instead of `T^2`
#
# With `phi(x) = elu(x) + 1`, `softmax(QK^T)V` is replaced by `phi(Q) (phi(K)^T V)`: a `(d, d)` state that can be accumulated (RNN form), cumsum-ed (parallel form) or processed in chunks (the training form). Then a timing sweep: softmax attention grows like `T^2`, linear attention like `T`.

# %%
torch.manual_seed(0)
qf, kf = (eff.elu1(torch.randn(2, 2, 50, 16, dtype=torch.float64)) for _ in range(2))
vf = torch.randn(2, 2, 50, 16, dtype=torch.float64)
print(f"parallel vs recurrent: max diff {(eff.linear_attention_parallel(qf, kf, vf) - eff.linear_attention_recurrent(qf, kf, vf)).abs().max():.2e}")
print(f"chunked  vs recurrent: max diff {(eff.linear_attention_chunked(qf, kf, vf, chunk=16) - eff.linear_attention_recurrent(qf, kf, vf)).abs().max():.2e}")

Ts = scaled([256, 512, 1024, 2048, 4096], [512, 1024, 2048, 4096, 8192, 16384], what="sequence lengths")
sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
rows = []
with torch.no_grad():
    for T_ in Ts:
        q_, k_, v_ = (torch.randn(T_, 64, device=dev) for _ in range(3))
        qe, ke = eff.elu1(q_), eff.elu1(k_)
        t_soft = eff.time_fn(lambda: (eff.standard_attention(q_, k_, v_, causal=False), sync()))
        t_lin = eff.time_fn(lambda: (eff.linear_attention_noncausal(qe, ke, v_), sync()))
        t_chunk = eff.time_fn(lambda: (eff.linear_attention_chunked(qe, ke, v_, chunk=64), sync()))
        rows.append((T_, t_soft, t_lin, t_chunk))
        print(f"T={T_:6d}: softmax {t_soft * 1e3:8.2f} ms   linear non-causal {t_lin * 1e3:7.3f} ms   linear causal chunked {t_chunk * 1e3:7.2f} ms")
print(f"fitted exponents: softmax ~ T^{eff.fit_exponent(Ts, [r[1] for r in rows]):.2f}, linear ~ T^{eff.fit_exponent(Ts, [r[2] for r in rows]):.2f}, "
      f"chunked causal ~ T^{eff.fit_exponent(Ts, [r[3] for r in rows]):.2f}")
fig, ax = plt.subplots(figsize=(5.5, 3.4))
for i, (name, c) in enumerate([("softmax (T^2)", "#2a78d6"), ("linear, non-causal", "#eb6834"), ("linear, causal chunked", "#1baf7a")]):
    ax.loglog(Ts, [r[i + 1] * 1e3 for r in rows], "-o", color=c, ms=4, label=name)
ax.set(xlabel="T", ylabel="forward time (ms)", title=f"one head, d=64, on {dev}"); ax.legend(fontsize=8)
plt.show()

# %% [markdown]
# ## 25.6 State-space models in miniature
#
# A diagonal SSM `x_t = A_bar x_{t-1} + B_bar u_t`, `y_t = C . x_t` can be run as a recurrence **or** as one long convolution with kernel `K[k] = C A_bar^k B_bar` (S4). Mamba makes `A_bar, B_bar` depend on the input, so there is no fixed kernel and a scan is used instead; the parallel (Hillis–Steele) scan equals the sequential one. Edit the step size `delta`, the state size `N` or the length.

# %%
Dch, N, Tn, delta_val = 4, 8, 64, 0.05  # <- edit me

torch.manual_seed(0)
A = -torch.arange(1, N + 1, dtype=torch.float64).repeat(Dch, 1)         # (D, N): real negative = stable
Bm, Cm = torch.randn(Dch, N, dtype=torch.float64), torch.randn(Dch, N, dtype=torch.float64)
delta = torch.full((Dch,), delta_val, dtype=torch.float64)
Abar, Bbar = eff.zoh_discretize(A, Bm, delta)
Ae, Be = eff.euler_discretize(A, Bm, delta)
print(f"ZOH vs Euler at delta={delta_val}: max |A_bar diff| {(Abar - Ae).abs().max():.2e}, max |B_bar diff| {(Bbar - Be).abs().max():.2e}")
print(f"  e.g. A=-1: A_bar = exp(-{delta_val}) = {math.exp(-delta_val):.6f} vs Euler {1 - delta_val}")
u = torch.randn(Tn, Dch, dtype=torch.float64)
y_rec = eff.ssm_recurrent(u, Abar, Bbar, Cm)
y_conv = eff.ssm_conv(u, eff.ssm_kernel(Abar, Bbar, Cm, Tn))
print(f"recurrence vs FFT convolution (T={Tn}): max diff {(y_rec - y_conv).abs().max():.2e}")
a_, b_ = torch.rand(2, 37, 3, 5, dtype=torch.float64), torch.randn(2, 37, 3, 5, dtype=torch.float64)
print(f"parallel scan vs sequential scan: max diff {(eff.scan_parallel(a_, b_) - eff.scan_sequential(a_, b_)).abs().max():.2e}")
mb = eff.MambaBlock(16, d_state=4).double()
xm = torch.randn(2, 20, 16, dtype=torch.float64)
mb.parallel = True; y1 = mb(xm)
mb.parallel = False; y2 = mb(xm)
print(f"Mamba block, parallel vs sequential scan: max diff {(y1 - y2).abs().max():.2e}")
fig, ax = plt.subplots(figsize=(6, 2.6))
Kk = eff.ssm_kernel(Abar, Bbar, Cm, Tn)
for ch in range(Dch):
    ax.plot(Kk[ch].numpy(), lw=1.4, label=f"channel {ch}")
ax.set(xlabel="lag k", ylabel="K[k]", title="the SSM's convolution kernel (impulse response)"); ax.legend(fontsize=7)
plt.show()

# %% [markdown]
# ## 25.7 Speculative decoding on the lab GPT
#
# First the exact-acceptance rule on a 5-token toy: the output law of "accept with probability `min(1, p_t/p_d)`, else resample from `max(0, p_t - p_d)`" **is** the target distribution.
# Then two character GPTs on the paper text: a 4-layer target and a 1-layer draft. With greedy decoding the speculative output is identical to the target's, in far fewer target forward passes. Edit the step counts, `k` and the temperature.

# %%
torch.manual_seed(0)
p_d, p_t = torch.rand(5, dtype=torch.float64), torch.rand(5, dtype=torch.float64)
p_d, p_t = p_d / p_d.sum(), p_t / p_t.sum()
law = eff.speculative_output_distribution(p_d, p_t)
print(f"draft {p_d.numpy().round(3)}  target {p_t.numpy().round(3)}")
print(f"exact output law {law.numpy().round(3)}  max |law - target| = {(law - p_t).abs().max():.1e};  "
      f"acceptance probability sum min(p,q) = {torch.minimum(p_d, p_t).sum():.3f}")

# %%
target_steps, draft_steps = 600, 400     # <- edit me (the chapter's values; about 15 s + 3 s on CPU)

text = eff.load_text(eff.PAPER_TXT)
tok = eff.CharTokenizer(sorted(set(text)))
train, val = eff.split_data(tok.encode(text))
target = eff.build_model(tok.vocab_size, max_seq_len=128)                         # d=128, 4 layers
best_t, _, secs_t = eff.train_lm(target, train, val, steps=target_steps)
draft = eff.build_model(tok.vocab_size, d=64, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=192, max_seq_len=128)
best_d, _, secs_d = eff.train_lm(draft, train, val, steps=draft_steps, batch=32)
print(f"target: {target.num_params():,} params, val loss {best_t:.3f} ({secs_t:.0f}s);  "
      f"draft: {draft.num_params():,} params, val loss {best_d:.3f} ({secs_d:.0f}s)")

# %%
prompt_text, max_new = "The Transformer ", 100                             # <- edit me
k_draft, temperature = 4, 0.0                                             # <- edit me (temperature 0 = greedy)

prompt = torch.tensor([tok.encode(prompt_text)])
plain = eff.plain_generate(target, prompt, max_new, temperature=temperature)
spec, st = eff.speculative_generate(target, draft, prompt, max_new, k=k_draft, temperature=temperature)
print("speculative output == plain target output:", torch.equal(plain, spec),
      "(always true for greedy; for sampling the two are different draws from the same distribution)")
print(f"  {tok.decode(spec[0].tolist())!r}")
print(f"target forward passes: plain {max_new}, speculative {st['target_calls']} -> {max_new / st['target_calls']:.2f}x fewer; "
      f"acceptance {st['accepted']}/{st['proposed']} = {st['accepted'] / st['proposed']:.2f}")
print("\nsweep over k (temperature 1.0):")
for k_ in (2, 4, 8):
    _, st_ = eff.speculative_generate(target, draft, prompt, max_new, k=k_, temperature=1.0)
    print(f"  k={k_}: target passes {st_['target_calls']} ({max_new / st_['target_calls']:.2f}x fewer), acceptance {st_['accepted'] / st_['proposed']:.2f}")
