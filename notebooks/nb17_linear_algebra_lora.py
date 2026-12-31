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
# # Notebook 17: Linear algebra on real weights, and LoRA with an editable rank
#
# Companion to [Chapter 17: Linear algebra, deeper + LoRA](../tutorial/17_linear_algebra_deeper.md).
# The definitions (`numerical_rank`, `rot_matrix`, `LoRALinear`, `add_lora`, the fine-tuning loop and its 24-sentence dataset) are loaded from `code/11_linear_algebra_lora.py`. That script runs all of its experiments at import time, so `nbhelpers.load_defs` executes only the named definitions from the file; nothing is copied into the notebook.
#
# **What you can tinker with**
# - §17.3 the rank of `W_Q W_K^T` for one head, on the random-init `code/transformer.py` model and on GPT-2
# - §17.6 the singular-value spectrum and Eckart–Young error curve of a GPT-2 matrix of your choice (layer, `c_fc` / `c_proj` / `c_attn`)
# - §17.4 RoPE: rotations compose, dot products depend only on the offset
# - §17.10 **LoRA** on the DistilBERT classifier: the rank `r`, `alpha`, which layers, epochs, learning rate
#
# GPT-2 and DistilBERT are loaded from the local Hugging Face cache (`~/.cache/huggingface`); if a model is not cached and there is no network, the notebook says so and falls back (SVD on the random-init Transformer; LoRA cells are skipped). The LoRA fine-tune takes about 30 s on CPU.

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")

import math
import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"     # no download/loading bars in the outputs
import warnings
warnings.filterwarnings("ignore", message="IProgress not found")   # tqdm's notebook-widget warning
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from nbhelpers import load_defs, load_module, hf_local_first
from transformer import Transformer, TransformerConfig
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error(); hf_logging.disable_progress_bar()

ns = dict(torch=torch, nn=nn, math=math, np=np)       # globals the loaded definitions rely on
load_defs("11_linear_algebra_lora.py",
          ["numerical_rank", "rot_matrix", "lora_params", "LoRALinear", "add_lora", "count",
           "predict", "fit", "train", "test", "texts", "labels", "NAME"], ns)
numerical_rank, rot_matrix, lora_params = ns["numerical_rank"], ns["rot_matrix"], ns["lora_params"]
LoRALinear, add_lora, count, predict, fit = ns["LoRALinear"], ns["add_lora"], ns["count"], ns["predict"], ns["fit"]
torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False)
# %matplotlib inline

# %% [markdown]
# ## 17.3 `rank(AB) <= min(rank A, rank B)`: one attention head is low-rank
#
# Head `h` uses `W_Q^(h)` and `W_K^(h)` of shape `(d_model, d_k)`, so the `(d_model, d_model)` matrix `W_Q^(h) W_K^(h)T` that scores every pair of residual-stream vectors has rank at most `d_k`. First on the random-init paper model (`d_model = 512`, `d_k = 64`); edit `head`.

# %%
head = 0                                               # <- edit me (0..7)

cfg = TransformerConfig(src_vocab=50, tgt_vocab=50)
model = Transformer(cfg)
attn = model.encoder.layers[0].self_attn
WQ, WK = attn.w_q.weight.detach().T, attn.w_k.weight.detach().T       # (512, 512): paper layout (in x out)
dk = attn.d_k
sl = slice(head * dk, (head + 1) * dk)
r, s = numerical_rank(WQ[:, sl] @ WK[:, sl].T)
print(f"head {head}: W_Q^(h) {tuple(WQ[:, sl].shape)} @ W_K^(h)T -> ({WQ.shape[0]}, {WQ.shape[0]}) matrix of rank {r}  (d_k = {dk})")
print(f"singular values 62..66: {[f'{x:.2e}' for x in s[62:67].tolist()]}  (a cliff after sigma_{dk})")
print(f"all heads together, W_Q W_K^T: rank {numerical_rank(WQ @ WK.T)[0]}")

# %% [markdown]
# ## 17.6 SVD and Eckart–Young on a GPT-2 matrix
#
# Pick a layer and a matrix. The singular values of a trained matrix fall off much faster than those of a random matrix with the same Frobenius norm: the trained weights are "closer to low-rank", which is the observation behind LoRA.

# %%
layer, which = 0, "mlp.c_fc"                           # <- edit me: layer 0..11; "mlp.c_fc", "mlp.c_proj", "attn.c_attn", "attn.c_proj"

try:
    from transformers import AutoModelForCausalLM
    gpt2 = hf_local_first(AutoModelForCausalLM, "gpt2").eval()
    blk = gpt2.transformer.h[layer]
    W = dict(blk.named_modules())[which].weight.detach().double()   # HF Conv1D: y = x @ W + b, W is (in, out)
    source = f"GPT-2 layer {layer} {which}"
except Exception as e:  # noqa: BLE001
    gpt2 = None
    W = model.encoder.layers[0].ffn.w_1.weight.detach().double().T   # fallback: random-init (512, 2048)
    source = "random-init transformer.py encoder-0 FFN W1 (GPT-2 not available: " + type(e).__name__ + ")"
print("matrix:", source, tuple(W.shape))

U, Sv, Vh = torch.linalg.svd(W, full_matrices=False)
fro = torch.linalg.norm(W)
print(f"reconstruction ||U S V^T - W||_max = {(U @ torch.diag(Sv) @ Vh - W).abs().max():.1e};  "
      f"||W||_F = {fro:.3f} = sqrt(sum sigma^2) = {Sv.pow(2).sum().sqrt():.3f}")
print(f"sigma_1 = {Sv[0]:.3f}, sigma_8 = {Sv[7]:.3f}, sigma_32 = {Sv[31]:.3f}, sigma_last = {Sv[-1]:.4f}; "
      f"condition number {Sv[0] / Sv[-1]:.1f}")
G = torch.randn(*W.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
Sg = torch.linalg.svdvals(G * (fro / torch.linalg.norm(G)))
ranks = [r for r in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768, 1024) if r <= min(W.shape)]
err = {r: (Sv[r:].pow(2).sum().sqrt() / fro).item() for r in ranks}      # Eckart-Young: best rank-r error
err_g = {r: (Sg[r:].pow(2).sum().sqrt() / fro).item() for r in ranks}
for r in (8, 32, 128):
    print(f"rank {r:>3}: relative error {err[r]:.3f} (random matrix: {err_g[r]:.3f});  "
          f"params {r * sum(W.shape):>9,} vs {W.numel():,}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].semilogy(Sv.numpy(), color="#2a78d6", lw=2, label=source[:28])
ax[0].semilogy(Sg.numpy(), color="#eb6834", lw=2, label="random, same ||.||_F")
ax[0].set(xlabel="index i", ylabel="singular value", title="spectrum"); ax[0].legend(fontsize=8)
ax[1].plot(ranks, [err[r] for r in ranks], "-o", ms=4, color="#2a78d6", label="trained")
ax[1].plot(ranks, [err_g[r] for r in ranks], "-o", ms=4, color="#eb6834", label="random")
ax[1].set(xscale="log", xlabel="rank r kept", ylabel="||W - W_r||_F / ||W||_F", title="Eckart-Young: best rank-r error")
ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# The same rank check on GPT-2's real heads (12 heads of width 64 in a 768-wide model): `rank(W_Q W_K^T) = 64` and `rank(W_V W_O) = 64` for a single head; all heads together reach 768.

# %%
if gpt2 is not None:
    h2 = 0                                             # <- edit me (0..11)
    Wqkv = gpt2.transformer.h[layer].attn.c_attn.weight.detach()          # (768, 2304)
    d_model, n_heads = Wqkv.shape[0], gpt2.config.n_head
    dk2 = d_model // n_heads
    WQa, WKa, WVa = Wqkv[:, :d_model], Wqkv[:, d_model:2 * d_model], Wqkv[:, 2 * d_model:]
    WOa = gpt2.transformer.h[layer].attn.c_proj.weight.detach()           # (768, 768)
    s2 = slice(h2 * dk2, (h2 + 1) * dk2)
    rqk, sqk = numerical_rank(WQa[:, s2] @ WKa[:, s2].T)
    rov, _ = numerical_rank(WVa[:, s2] @ WOa[s2, :])
    print(f"GPT-2 layer {layer} head {h2}: rank(W_Q W_K^T) = {rqk}, rank(W_V W_O) = {rov}  (d_k = {dk2})")
    print(f"  sigma_64 = {sqk[63]:.3f}, sigma_65 = {sqk[64]:.1e}")
    print(f"  all {n_heads} heads: rank(W_Q W_K^T) = {numerical_rank(WQa @ WKa.T)[0]}")
else:
    print("GPT-2 not available; skipped.")

# %% [markdown]
# ## 17.4 Rotations and RoPE
#
# `R_m^T R_n = R_{n-m}`, so `(R_m q) . (R_n k) = q . (R_{n-m} k)`: a score that depends only on the offset `n - m`. Edit the positions and the dimension.

# %%
d, m, n_ = 8, 3, 7                                     # <- edit me (d even)
rng = np.random.default_rng(0)
q, k = rng.standard_normal(d), rng.standard_normal(d)
Rm, Rn, Rdiff = rot_matrix(m, d), rot_matrix(n_, d), rot_matrix(n_ - m, d)
print(f"||R_m^T R_m - I|| = {np.abs(Rm.T @ Rm - np.eye(d)).max():.1e}   (orthogonal)")
print(f"||R_m^T R_n - R_(n-m)|| = {np.abs(Rm.T @ Rn - Rdiff).max():.1e}")
print(f"(R_m q).(R_n k) = {(Rm @ q) @ (Rn @ k):.5f}   q.(R_(n-m) k) = {q @ (Rdiff @ k):.5f}")
print(f"||q|| = {np.linalg.norm(q):.4f}, ||R_m q|| = {np.linalg.norm(Rm @ q):.4f}  (length preserved)")

# %% [markdown]
# ## 17.10 LoRA on the DistilBERT sentiment classifier
#
# `y = x W^T + b + (alpha / r) x A^T B^T` with `A (r, d_in)` random and `B (d_out, r)` zero, so the model starts exactly as the pretrained one. Only `A`, `B` and the new classifier head train. Edit the **rank**, `alpha`, the target layers (`q_lin`, `k_lin`, `v_lin`, `out_lin`), epochs and learning rate; the test sentences are unseen.

# %%
r_lora, alpha = 8, 16                                  # <- edit me (the chapter uses r=8, alpha=16; try r=1 or r=32)
targets = ("q_lin", "v_lin")                           # <- edit me
epochs, lr = 6, 1e-3                                   # <- edit me

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    ns["tok"] = hf_local_first(AutoTokenizer, ns["NAME"])          # predict()/fit() read `tok` from their globals
    torch.manual_seed(0)                                            # same random classifier head as the chapter
    bert = hf_local_first(AutoModelForSequenceClassification, ns["NAME"], num_labels=2)
except Exception as e:  # noqa: BLE001
    bert = None
    print("DistilBERT not available (", type(e).__name__, "); the LoRA cells are skipped.")

if bert is not None:
    n_full = count(bert)
    p_before = predict(bert, ns["test"])
    n_wrapped = add_lora(bert, r=r_lora, alpha=alpha, targets=targets)
    n_adapt = sum(m.A.numel() + m.B.numel() for m in bert.modules() if isinstance(m, LoRALinear))
    print(f"wrapped {n_wrapped} Linear layers; adapter params {n_adapt:,} = {n_wrapped} * {r_lora} * (768 + 768); "
          f"trainable {count(bert):,} of {n_full:,} ({100 * count(bert) / n_full:.2f}%)")
    print(f"with B = 0 the outputs are unchanged: max |dP| = {(predict(bert, ns['test']) - p_before).abs().max():.1e}")
    hist = fit(bert, lr=lr, epochs=epochs)
    p_after = predict(bert, ns["test"])
    print("\nP(positive) before -> after LoRA fine-tuning:")
    for s_, a, b in zip(ns["test"], p_before.tolist(), p_after.tolist()):
        print(f"  {a:.2f} -> {b:.2f}  {s_}")

# %% [markdown]
# **Merge and verify.** `W' = W + (alpha / r) B A` is a plain `nn.Linear` with the same outputs and zero extra inference cost; the update has rank `r`.

# %%
if bert is not None:
    lora0 = bert.distilbert.transformer.layer[0].attention.q_lin
    dW = lora0.delta_w()
    print(f"layer-0 q_lin update: rank(dW) = {numerical_rank(dW)[0]} (= r), ||dW||_F = {dW.norm():.3f} vs ||W||_F = {lora0.base.weight.norm():.3f}")
    for layer_ in bert.distilbert.transformer.layer:
        for name in targets:
            setattr(layer_.attention, name, getattr(layer_.attention, name).merged())
    print(f"after merging: max |P_merged - P_lora| = {(predict(bert, ns['test']) - p_after).abs().max():.1e}; "
          f"LoRALinear modules left: {sum(isinstance(m, LoRALinear) for m in bert.modules())}")
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(hist, "-o", ms=4, color="#2a78d6")
    ax.set(xlabel="epoch", ylabel="mean training loss", title=f"LoRA r={r_lora}, alpha={alpha}, targets={targets}")
    plt.show()

# %% [markdown]
# ## 17.9 Parameter counts: how much LoRA saves
#
# `r (d_in + d_out)` parameters per adapted matrix instead of `d_in d_out`. The break-even rank is `d_in d_out / (d_in + d_out)`.

# %%
for name, d_, L in [("GPT-2 small", 768, 12), ("GPT-3 175B", 12288, 96)]:
    full = 2 * d_ * d_ * L
    for r in (1, 4, 8):
        lo = 2 * lora_params(d_, d_, r) * L
        print(f"{name}: q,v in {L} layers: full {full:>14,}  LoRA r={r:<2} {lo:>11,}  ratio {full / lo:,.0f}x")
print("break-even rank for a 768x768 matrix:", 768 * 768 // (768 + 768))
