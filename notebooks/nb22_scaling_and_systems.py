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
# # Notebook 22: Parameters, memory and FLOPs, with model sizes you choose
#
# Companion to [Chapter 22: Scaling and systems](../tutorial/22_scaling_and_systems.md).
# The formulas and helpers come from `code/15_systems_memory_and_flops.py` (`Shape`, `model_shapes`, `REGIMES`,
# `activation_bytes_formula`, `SavedBytes`, `kv_cache_bytes`, `fwd_loss`) and the model from `code/lab_gpt/`.
# The notebook imports them; it copies none and writes no files (it never calls the script's figure code).
#
# **What you can tinker with** (look for `# <- edit me`)
# - a model shape (`d`, `L`, heads, KV heads, `d_ff`, vocabulary): parameters by formula, checked against PyTorch
# - bytes per parameter for each training or inference regime, for any parameter count
# - batch and context length: activation memory by formula, checked against the bytes autograd really saves
# - context length: the KV cache, and where it outgrows the weights
# - tokens, MFU and peak FLOPS: how long a run takes
# - `k` and `B`: gradient accumulation against one big batch, gradient by gradient and over several optimizer steps
#
# **Run time:** a few seconds on a laptop CPU. The arithmetic needs no GPU; the few measurements run on
# small CPU models.
#
# **How to read this notebook.** Each code cell has a text cell before it that says what the cell does, a
# *Say it aloud* line, and a *Predict first* prompt. Write your prediction down, run the cell, then read
# *What to notice*.

# %% [markdown]
# ## 0. Set up
#
# `load_module` imports the chapter's script by its path. Importing it only defines functions; the measurements run
# when we call them.
#
# *Say it aloud:* "`sysm` is the systems script; `GPT` is the Chapter 19 lab model."

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")
import time

import matplotlib.pyplot as plt
import torch
from nbhelpers import load_module

sysm = load_module("15_systems_memory_and_flops.py")
from my_gpt import GPT, GPTConfig                      # the script put code/lab_gpt on the path

torch.set_num_threads(4)
GB = 1e9
T_START = time.time()
# %matplotlib inline
print("loaded:", [n for n in ("Shape", "model_shapes", "REGIMES", "activation_bytes_formula", "SavedBytes",
                               "kv_cache_bytes", "fwd_loss") if hasattr(sysm, n)])

# %% [markdown]
# ## 1. Counting parameters with a formula
#
# A decoder-only Transformer without biases has:
#
# - an embedding table, `V * d` numbers (twice if the output layer is not tied to it);
# - per layer: `W_Q` and `W_O` (`d * d` each), `W_K` and `W_V` (`d * d_kv` each, with `d_kv = H_kv * D_k`),
#   the feed-forward matrices (`3 * d * d_ff` for SwiGLU, `2 * d * d_ff` for ReLU), and two norm gains (`2d`);
# - one final norm gain, `d`.
#
# `Shape.formula_params()` adds these up. We check it against PyTorch's own count for the same lab-GPT shape.
#
# *Say it aloud:* "Per layer: 2 d squared for Q and O, 2 d d_kv for K and V, 3 d d_ff for SwiGLU, 2 d for norms."
#
# *Predict first:* in the lab GPT (d = 128, L = 6, d_ff = 352), which part is bigger: attention or feed-forward?

# %%
d, L, H, H_kv, d_ff, V = 128, 6, 4, 2, 352, 104          # <- edit me (d divisible by H, H divisible by H_kv)
s = sysm.Shape("my shape", d=d, L=L, H=H, H_kv=H_kv, d_ff=d_ff, V=V, ffn_mats=3, tied=True)
D_k, d_kv = s.D_k, s.H_kv * s.D_k
parts = {"embedding V*d (tied)": V * d,
         "attention per layer 2d^2 + 2 d d_kv": 2 * d * d + 2 * d * d_kv,
         "SwiGLU per layer 3 d d_ff": 3 * d * d_ff,
         "norms per layer 2d": 2 * d,
         "final norm d": d}
for k_, v_ in parts.items():
    print(f"  {k_:38s} {v_:>12,}")
print(f"formula total: {s.formula_params():,}")
torch_count = GPT(GPTConfig(vocab_size=V, d_model=d, n_layers=L, n_heads=H, n_kv_heads=H_kv, d_ff=d_ff)).num_params()
print(f"PyTorch count of GPT(...): {torch_count:,}   equal -> {torch_count == s.formula_params()}")

# %% [markdown]
# **What to notice.** The formula and PyTorch agree exactly: 1,120,896 for the default lab shape, the number in
# Chapter 22.2. With SwiGLU at `d_ff` about 2.75 `d`, each layer's feed-forward block is larger than its
# attention block. Change any number and the two counts still agree; that is the test that the formula is right.

# %% [markdown]
# ## 2. The four shapes the chapter uses
#
# `model_shapes()` returns the lab GPT, the paper's base model, and the shapes of Llama-2-7B and Llama-2-70B.
#
# *Predict first:* the 7B shape has `d = 4096`, `L = 32`. Roughly how many of its 6.7 billion parameters sit in the
# 32 layers, and how many in the two embedding tables?

# %%
shapes = sysm.model_shapes()
for sh in shapes:
    emb = sh.V * sh.d * (1 if sh.tied else 2)
    print(f"  {sh.name:26s} N = {sh.n_params:>15,}   embeddings {emb / sh.n_params:6.1%}")

# %% [markdown]
# **What to notice.** 6,738,415,616 and 68,976,648,192 are the published sizes of those two models, computed here
# from their shapes alone. In the 7B and 70B shapes the embeddings are under 4 % of the total; in the tiny lab model
# with its 104-character vocabulary they are about 1 %. (In the paper's base model, with V = 37,000, they are 30 %.)

# %% [markdown]
# ## 3. Bytes per parameter: why training needs 16 bytes per weight
#
# Training with Adam keeps four numbers per parameter: the weight, its gradient, and Adam's two running averages
# `m` and `v`. In fp32 each is 4 bytes, so 16 bytes per parameter. Inference keeps only the weights.
# `REGIMES` lists the bytes for each case as (weights, grads, m, v, fp32 master copy).
#
# *Say it aloud:* "Training memory for the state alone = 16 bytes times the parameter count."
#
# *Predict first:* a 7B model trained with fp32 Adam: does its state fit in a 128 GB machine?

# %%
N_PARAMS = [sh.n_params for sh in shapes]            # <- edit me: any list of parameter counts
print(f"  {'regime':40s} {'B/param':>7s} " + " ".join(f"{n / 1e9:>10.3g}B" for n in N_PARAMS))
for name, parts_ in sysm.REGIMES.items():
    bpp = sum(parts_)
    print(f"  {name:40s} {bpp:7d} " + " ".join(f"{n * bpp / GB:9.2f}GB" for n in N_PARAMS))

# %% [markdown]
# **What to notice.** The 7B state is 107.81 GB: below 128 GB on paper, but with no room for activations, the
# CUDA context or the operating system. Activations (next section) come on top of all of these numbers.

# %% [markdown]
# ## 4. Activation memory: the bytes autograd keeps for backward
#
# Backward needs the inputs of every operation, so autograd keeps them alive from the forward pass. Their size
# grows with the number of tokens in the batch, `B * T`, plus one term that grows with `T` *per token*: every
# token keeps a softmax row of length `T` in every head and layer.
#
# `activation_bytes_formula(cfg, B, T)` is the chapter's derived formula. `SavedBytes(model)` records every tensor
# autograd actually saves during one forward pass. We compare them.
#
# *Say it aloud:* "Activation bytes are about B times T times (a per-token cost that itself grows with T)."
#
# *Predict first:* keep `B * T` fixed at 1,024 tokens and grow `T`. Does the saved memory stay the same, grow, or
# shrink?

# %%
act_cfg = GPTConfig(vocab_size=104, d_model=128, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=352, max_seq_len=512)  # <- edit me
torch.manual_seed(0)
act_model = GPT(act_cfg)
rows = []
for B, T in [(16, 64), (8, 128), (4, 256), (2, 512)]:          # <- edit me: B * T fixed at 1,024
    x = torch.randint(0, 104, (B, T)); y = torch.randint(0, 104, (B, T))
    with sysm.SavedBytes(act_model) as sb:
        loss = sysm.fwd_loss(act_model, x, y)
    pred = sysm.activation_bytes_formula(act_cfg, B, T)
    rows.append((T, sb.bytes))
    print(f"  B={B:3d} T={T:4d}  B*T={B * T:5d}  measured {sb.bytes / 1e6:7.3f} MB  formula {pred / 1e6:7.3f} MB  ratio {sb.bytes / pred:.3f}")
    del loss
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot([r[0] for r in rows], [r[1] / 1e6 for r in rows], "o-")
ax.set(xlabel="T (with B*T = 1,024 fixed)", ylabel="saved for backward (MB)"); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The formula matches the measurement (ratio 1.000). With the token count fixed, memory still
# grows with `T`, because each token's softmax row has `T` entries. That `H * T` per-token term is why long contexts
# need activation checkpointing or memory-efficient attention (Chapter 22.6, Chapter 25).

# %% [markdown]
# ## 5. The KV cache at inference
#
# When a model generates text, every layer keeps the keys and values of every earlier token. Per token that is
# `2 * L * H_kv * D_k` numbers (K and V, every layer, every KV head). It grows with the context and with the number
# of conversations served at once.
#
# *Say it aloud:* "KV cache bytes = 2 times layers times KV heads times head width times tokens times bytes per number."
#
# *Predict first:* which has the smaller cache per token, the 7B shape (`H_kv = 32`) or the 70B shape (`H_kv = 8`)?

# %%
CONTEXT = 8192                           # <- edit me: tokens of context, one sequence
for sh in shapes:
    item = 4 if sh.n_params < 1e8 else 2                     # the chapter: fp32 for small models, bf16 for big
    per_tok = sh.kv_numbers_per_token()
    cache = sysm.kv_cache_bytes(sh, CONTEXT, item)
    print(f"  {sh.name:26s} {per_tok:8,} numbers/token  cache at {CONTEXT:,} tokens: {cache / GB:7.3f} GB"
          f"   weights in the same precision: {sh.n_params * item / GB:8.3f} GB")
for sh in shapes[2:]:
    print(f"  {sh.name}: cache equals the bf16 weights at {sh.n_params / sh.kv_numbers_per_token():,.0f} tokens")

# %% [markdown]
# **What to notice.** The 70B shape stores *less* per token than the 7B shape: grouped-query attention with 8 KV
# heads instead of 32. At 8,192 tokens the 7B cache is 4.295 GB per conversation; at about 25,700 tokens one
# sequence's cache weighs as much as the whole model.

# %% [markdown]
# ## 6. FLOPs per token, and how long a run takes
#
# Each weight is used in one multiply and one add per token going forward (2 FLOPs), and twice as much going
# backward, so training costs `6N` FLOPs per token for the weights. Attention scores and the weighted sum touch no
# weights and add `12 L T d`. Run time = tokens x FLOPs per token / (MFU x peak FLOPS), where MFU (model FLOPs
# utilisation) is the share of the hardware's peak the run really achieves.
#
# *Say it aloud:* "Training FLOPs per token = 6N + 12 L T d; time = tokens times that, divided by achieved FLOPS."
#
# *Predict first:* for the 7B shape, at what context length does the attention term catch up with `6N`?

# %%
sh7 = shapes[2]
for T in [128, 1024, 8192, 131072]:
    attn = 12 * sh7.L * T * sh7.d
    print(f"  7B, T={T:7,}: 6N = {6 * sh7.n_params:.3e}, 12LTd = {attn:.3e}, attention / 6N = {attn / (6 * sh7.n_params):.3f}")
print(f"  attention term equals 6N at T = N / (2 L d) = {sh7.n_params / (2 * sh7.L * sh7.d):,.0f} tokens")

TOKENS = 20 * 1_120_896                  # <- edit me (20 tokens per parameter for the lab GPT)
N_RUN, L_RUN, T_RUN, D_RUN = 1_120_896, 6, 128, 128   # <- edit me
PEAK, MFU = 98e12, 0.05                  # <- edit me: peak FLOPS and the share you expect to reach
fpt = 6 * N_RUN + 12 * L_RUN * T_RUN * D_RUN
print(f"\nFLOPs per token: {fpt:,}")
print(f"run of {TOKENS:,} tokens: {TOKENS * fpt:.3e} FLOPs -> {TOKENS * fpt / (MFU * PEAK):.1f} s at {MFU:.0%} of {PEAK / 1e12:.0f} TFLOPS")

# %% [markdown]
# **What to notice.** The attention term is 0.5 % of `6N` at T = 128 and passes it above about 25,000 tokens.
# For the lab GPT at T = 128 the formula gives 7,905,024 FLOPs per token, the chapter's number. The run-time
# line is an estimate: the MFU you choose decides it, and tiny models reach a small MFU (Chapter 22.5).
#
# What does this machine actually achieve? The next cell times one matrix multiplication with the script's
# `bench_matmul`. The number depends on your CPU and its load, so the prose quotes none.

# %%
flops, dt = sysm.bench_matmul(n=1024, reps=3)            # <- edit me: matrix size
print(f"1024^3 fp32 matmul: {dt * 1e3:.1f} ms -> {flops / 1e12:.3f} TFLOPS on this machine")

# %% [markdown]
# ## 7. Gradient accumulation equals a larger batch
#
# A batch of `k * B` sequences may not fit in memory. Split it into `k` micro-batches of `B`, call
# `(loss_i / k).backward()` on each (PyTorch *adds* gradients into `.grad`), then take one optimizer step.
# Because the loss is a mean over sequences and gradients are linear, the summed gradient equals the big batch's.
#
# We check it in float64 (so rounding cannot hide a difference), first gradient by gradient.
#
# *Say it aloud:* "The mean over k B sequences equals the mean of k micro-batch means, so the gradients match."
#
# *Predict first:* how large will the biggest difference between the two gradients be?

# %%
K, B_MICRO, T_ACC = 4, 4, 32             # <- edit me
torch.manual_seed(0)
acc_model = GPT(GPTConfig(vocab_size=104, n_layers=2, max_seq_len=64)).double()
xb = torch.randint(0, 104, (K * B_MICRO, T_ACC)); yb = torch.randint(0, 104, (K * B_MICRO, T_ACC))

sysm.fwd_loss(acc_model, xb, yb).backward()                 # one big batch
big = [p.grad.clone() for p in acc_model.parameters()]
acc_model.zero_grad(set_to_none=True)
for i in range(K):                                          # k micro-batches, loss / k each
    sl = slice(i * B_MICRO, (i + 1) * B_MICRO)
    (sysm.fwd_loss(acc_model, xb[sl], yb[sl]) / K).backward()
acc = [p.grad.clone() for p in acc_model.parameters()]
print(f"max |grad(big) - grad(accumulated)| = {max((a - b).abs().max().item() for a, b in zip(big, acc)):.2e}")

acc_model.zero_grad(set_to_none=True)
for i in range(K):                                          # the classic bug: forget the / k
    sl = slice(i * B_MICRO, (i + 1) * B_MICRO)
    sysm.fwd_loss(acc_model, xb[sl], yb[sl]).backward()
no_div = [p.grad.clone() for p in acc_model.parameters()]
ratio = (sum(g.pow(2).sum() for g in no_div) / sum(g.pow(2).sum() for g in big)).sqrt().item()
print(f"without the / k: gradient norm is {ratio:.3f} x the big batch's (k = {K})")
acc_model.zero_grad(set_to_none=True)

# %% [markdown]
# **What to notice.** The difference is at the level of float64 rounding (around 1e-17): the same gradient.
# Forgetting to divide by `k` gives a gradient exactly `k` times too large, which acts like a `k` times larger
# learning rate.
#
# Equal gradients mean equal training. The next cell trains two identical copies for a few AdamW steps, one with
# big batches and one with accumulated micro-batches, and compares their weights at the end.
#
# *Predict first:* after 5 steps, how far apart are the two copies' weights?

# %%
STEPS_ACC = 5                            # <- edit me
torch.manual_seed(0)
m_big = GPT(GPTConfig(vocab_size=104, n_layers=2, max_seq_len=64)).double()
m_acc = GPT(GPTConfig(vocab_size=104, n_layers=2, max_seq_len=64)).double()
m_acc.load_state_dict(m_big.state_dict())
o_big = torch.optim.AdamW(m_big.parameters(), lr=1e-3)
o_acc = torch.optim.AdamW(m_acc.parameters(), lr=1e-3)
g = torch.Generator().manual_seed(1)
for step in range(STEPS_ACC):
    xs = torch.randint(0, 104, (K * B_MICRO, T_ACC), generator=g)
    ys = torch.randint(0, 104, (K * B_MICRO, T_ACC), generator=g)
    lb = sysm.fwd_loss(m_big, xs, ys); lb.backward()
    torch.nn.utils.clip_grad_norm_(m_big.parameters(), 1.0); o_big.step(); o_big.zero_grad()
    for i in range(K):
        sl = slice(i * B_MICRO, (i + 1) * B_MICRO)
        (sysm.fwd_loss(m_acc, xs[sl], ys[sl]) / K).backward()
    torch.nn.utils.clip_grad_norm_(m_acc.parameters(), 1.0); o_acc.step(); o_acc.zero_grad()   # clip AFTER accumulating
    diff = max((a - b).abs().max().item() for a, b in zip(m_big.parameters(), m_acc.parameters()))
    print(f"step {step + 1}: big-batch loss {lb.item():.6f}   max |weight difference| {diff:.2e}")

# %% [markdown]
# **What to notice.** The two copies stay identical up to rounding, step after step. The one trap is clipping:
# clip once, after all micro-batches, because clipping is not linear. Chapter 22.7's second line shows that
# clipping each micro-batch gives a different direction.

# %% [markdown]
# ## Try it
#
# **Try it 1.** Give the 7B shape grouped-query attention with `H_kv = 8` (as the 70B has). Predict: how much
# smaller is its KV cache, and how many parameters does it lose?

# %%
gqa = sysm.Shape("7B with H_kv=8", d=4096, L=32, H=32, H_kv=8, d_ff=11008, V=32000, ffn_mats=3, tied=False)
print(f"KV numbers/token: {sh7.kv_numbers_per_token():,} -> {gqa.kv_numbers_per_token():,} "
      f"({sh7.kv_numbers_per_token() / gqa.kv_numbers_per_token():.0f}x smaller)")
print(f"parameters: {sh7.n_params:,} -> {gqa.formula_params():,} ({(sh7.n_params - gqa.formula_params()) / 1e6:,.0f}M fewer)")

# %% [markdown]
# *Answer.* Four times smaller cache (32 / 8 KV heads), and about 0.8 billion fewer parameters, because `W_K` and
# `W_V` shrink from `d x d` to `d x d/4` in every layer.
#
# **Try it 2.** With 8-bit Adam (1 byte each for `m` and `v`) and bf16 weights and gradients plus an fp32 master
# copy, how many GB does the 7B state need? Does it fit in 128 GB?

# %%
bpp = sum(sysm.REGIMES["train bf16 mixed + 8-bit Adam"])
print(f"{bpp} B/param x {sh7.n_params:,} = {bpp * sh7.n_params / GB:.2f} GB")

# %% [markdown]
# *Answer.* 10 bytes per parameter, 67.38 GB: it leaves room for activations on a 128 GB machine, which 16 bytes
# per parameter did not.
#
# **Try it 3.** Double `T` and halve `B` once more (B = 1, T = 1,024) in section 4. Predict the measured bytes
# relative to T = 512, using the formula only.

# %%
cfg_long = GPTConfig(vocab_size=104, d_model=128, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=352, max_seq_len=1024)
print(f"formula, B=2 T=512 : {sysm.activation_bytes_formula(cfg_long, 2, 512) / 1e6:.3f} MB")
print(f"formula, B=1 T=1024: {sysm.activation_bytes_formula(cfg_long, 1, 1024) / 1e6:.3f} MB")

# %% [markdown]
# *Answer.* It grows again, for the same reason: the token count is fixed, but each token's softmax rows double
# in length. At long contexts this term dominates everything else.
#
# **Try it 4.** Accumulate with `k = 8` micro-batches of 2 instead of 4 of 4 (the same 16 sequences). Predict: does
# the gradient still match the big batch?

# %%
k8, b8 = 8, 2
acc_model.zero_grad(set_to_none=True)
for i in range(k8):
    sl = slice(i * b8, (i + 1) * b8)
    (sysm.fwd_loss(acc_model, xb[sl], yb[sl]) / k8).backward()
print(f"k = 8, B = 2: max |difference| from the big batch = "
      f"{max((p.grad - b).abs().max().item() for p, b in zip(acc_model.parameters(), big)):.2e}")

# %% [markdown]
# *Answer.* Yes: any split into equal micro-batches gives the same mean, so the same gradient. (With unequal
# micro-batches you would weight each by its size instead of dividing by `k`.)

# %%
print(f"total notebook run time: {time.time() - T_START:.1f} s")
