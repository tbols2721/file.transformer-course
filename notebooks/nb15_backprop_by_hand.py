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
# # Notebook 15: Backprop by hand, with the gradient checker in your hands
#
# Companion to [Chapter 15: Backprop through a whole Transformer, by hand](../tutorial/15_backprop_by_hand.md).
# Everything is imported from `code/09_transformer_numpy_backprop.py`: a decoder-only Transformer whose forward **and** backward passes are written in NumPy, with no autograd anywhere.
# The loss uses shifted logits to avoid taking the log of a probability that has rounded to zero; backward uses cached probabilities.
#
# **What you can tinker with**
# - run the gradient checks of every component (§15.4) and read the error table
# - the 3-token worked backward example (§15.3g): edit `Q`, `K`, `V`, the upstream gradient `dO`, and the causal toggle
# - **break a backward on purpose** and watch exactly which checks fail
# - train the NumPy model on digit reversal (§15.5) with your own hyperparameters, and plot the loss
# - cross-check the hand-written gradients against PyTorch autograd (§15.6)
#
# All of this is NumPy on the CPU (a GPU does not help here); the longest cell, training, takes a few seconds.

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")

import numpy as np
import matplotlib.pyplot as plt
from nbhelpers import load_module

bp = load_module("09_transformer_numpy_backprop.py")
np.set_printoptions(precision=4, suppress=True, linewidth=120)
# %matplotlib inline

# %% [markdown]
# ## 15.4 Gradient checks for every component
#
# Each line compares the hand-written backward with central differences (float64, `eps = 1e-5`). Errors around `1e-8` or smaller mean "correct"; a wrong backward shows up as `1e-1` or worse (next section).

# %%
errs_ok = bp.gradient_check_all(verbose=True)
print(f"\nworst relative error over all checks: {max(errs_ok.values()):.1e}")

# %% [markdown]
# ## 15.3g The worked backward example, with editable numbers
#
# These are Chapter 6.3's `Q, K, V` (the chapter's upstream gradient is all ones). Change anything and re-run: `A`, `O`, `dV`, `dA`, `dS`, `dQ`, `dK` are recomputed by the module's `Attention` class, and `dQ` is also checked numerically.

# %%
Q = np.array([[2, 0], [0, 1], [1, 1]], float)     # <- edit me
K = np.array([[0, 1], [2, 0], [1, 1]], float)     # <- edit me
V = np.array([[1, 0], [0, 2], [1, 1]], float)     # <- edit me
dO = np.ones((3, 2))                              # <- the upstream gradient dL/dO
causal = False                                    # <- toggle me

Q4, K4, V4, dO4 = (a[None, None] for a in (Q, K, V, dO))   # the class works on (B, H, T, D)
mask = bp.causal_mask(3) if causal else None
att = bp.Attention()
O = att.forward(Q4, K4, V4, mask)[0, 0]
dQ, dK, dV = (g[0, 0] for g in att.backward(dO4))
A = att.A[0, 0]
dA = dO @ V.T
dS = A * (dA - (dA * A).sum(axis=-1, keepdims=True))
for name, val in dict(A=A, O=O, dV=dV, dA=dA, dS=dS, dQ=dQ, dK=dK).items():
    print(f"{name} =\n{val}")

print("\nnumerical check of dQ and dK against central differences:")
bp.check("dQ", lambda: bp._objective(att.forward(Q4, K4, V4, mask), dO4), dQ[None, None], Q4)
bp.check("dK", lambda: bp._objective(att.forward(Q4, K4, V4, mask), dO4), dK[None, None], K4)

# %% [markdown]
# ## 15.4 What bugs look like
#
# First the module's own gallery: four classic mistakes in `dK`, each checked numerically.

# %%
_ = bp.bug_gallery()

# %% [markdown]
# Now break something yourself. The cell below replaces `Softmax.backward` with the common mistake `ds = p * dp` (forgetting the `- p * sum(dp * p)` term), re-runs **all** the checks, and restores the original afterwards.
# Every component that contains a softmax (attention, multi-head attention, the block, the loss, the whole model) fails; the ones that do not (embedding, linear, ReLU, LayerNorm, FFN) still pass. That is how a gradient check localises a bug.
#
# Try other breakages: `lambda self, dp: 2 * original_backward(self, dp)` (a factor of 2), or patch `bp.ReLU.backward = lambda self, dy: dy` (forgetting the mask) and see which checks fail then.

# %%
original_backward = bp.Softmax.backward
bp.Softmax.backward = lambda self, dp: self.p * dp        # <- the bug (edit me)
try:
    errs_bug = bp.gradient_check_all(verbose=False)
finally:
    bp.Softmax.backward = original_backward               # always restore

print(f"{'check':36s} {'correct':>10s} {'with bug':>10s}")
for name in errs_ok:
    flag = "  <-- FAILS" if errs_bug[name] > 1e-6 else ""
    print(f"{name:36s} {errs_ok[name]:10.1e} {errs_bug[name]:10.1e}{flag}")
assert max(bp.gradient_check_all(verbose=False).values()) < 1e-6, "restore failed"

# %% [markdown]
# ## 15.5 Train the NumPy Transformer on digit reversal
#
# Hand-written backward + NumPy Adam + linear warmup. The chapter's run is 600 steps (about 4 s here); the data is `3 9 4 | 4 9 3`-style sequences with 3–5 digits. Change the model size, learning rate or step count and watch the held-out exact-match accuracy. (NumPy does not use the GPU, so the step count is the same on the DGX Spark.)

# %%
steps, lr, warmup = 600, 2e-3, 100       # <- edit me
d, H, n_layers, d_ff = 64, 4, 2, 128     # <- edit me

model, history, acc = bp.train_reversal(steps=steps, lr=lr, warmup=warmup, d=d, H=H,
                                        n_layers=n_layers, d_ff=d_ff, verbose=True)
print(f"final held-out exact match: {acc:.3f}")

fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.semilogy(np.arange(1, len(history) + 1), history, color="#2a78d6", lw=1.3)
ax.set(xlabel="step", ylabel="cross-entropy (log scale)", title="training loss, hand-written NumPy backprop")
ax.grid(alpha=0.3); plt.show()

# %% [markdown]
# Use the trained model: give it a few digits and let it reverse them (greedy, one token at a time).

# %%
digits = [3, 1, 4, 1, 5]                 # <- edit me (3 to 5 digits, each 0-9)

prefix = np.array([digits + [bp.SEP]])                      # "d1 .. dn |"
for _ in range(len(digits)):
    nxt = model.forward(prefix)[:, -1].argmax(-1)           # most likely next token
    prefix = np.concatenate([prefix, nxt[:, None]], axis=1)
print("input :", digits)
print("output:", prefix[0, len(digits) + 1:].tolist(), " (expected", list(reversed(digits)), ")")

# %% [markdown]
# ## 15.6 Cross-check against PyTorch autograd
#
# The same weights, re-run in PyTorch; the per-parameter gradients agree to about `1e-16`, which is floating-point roundoff.

# %%
_ = bp.compare_with_torch(model=None, verbose=True)
