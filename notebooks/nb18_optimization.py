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
# # Notebook 18: Optimization experiments you can re-run with your own settings
#
# Companion to [Chapter 18: Optimization deep dive](../tutorial/18_optimization_deep_dive.md).
# The optimizer steps (`sgd_step`, `momentum_step`, `adam_step`, ...), the toy loss surface, the training-run helper and the per-layer gradient-norm experiment are imported from `code/12_optimization_experiments.py`.
#
# **What you can tinker with**
# - §18.2 the toy ill-conditioned surface: the condition number `kappa`, learning rates, momentum `beta`, number of steps; trajectories are plotted
# - §18.3–18.4 Adam's pieces: bias correction, L2 vs decoupled weight decay on gradients of your choice
# - §18.6 **warmup vs no warmup** on the post-LN reversal Transformer (and pre-LN without warmup): peak LR, warmup length, steps
# - §18.7 per-layer gradient norms at initialization, post-LN vs pre-LN, for any depth
# - §18.1 gradient noise vs batch size
#
# The training runs in `code/12` are CPU-only by construction (small models, no device argument), so they take the same time on the DGX Spark; the longest cell (three 600-step runs) takes about 40 s.

# %%
import sys
sys.path.insert(0, "../code")
sys.path.insert(0, ".")

import math
import tempfile
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from nbhelpers import load_module

opt = load_module("12_optimization_experiments.py")
opt.OUT = Path(tempfile.mkdtemp())        # figures the module saves go to a scratch folder, not tutorial/figures
rev = opt.load_reverse_task()             # the digit-reversal data of code/02_train_reverse_task.py
# %matplotlib inline

# %% [markdown]
# ## 18.2 SGD vs momentum vs Adam on `0.5 (x^2 + kappa y^2)`
#
# The `y` direction is `kappa` times steeper than `x`. Plain SGD is stable only if `lr * kappa < 2`, so it crawls along `x`; momentum (heavy ball) is stable up to `lr * kappa < 2 (1 + beta)`; Adam rescales each coordinate by its own gradient size. Edit the knobs and watch the trajectories. (The module's `toy_grad` reads `opt.KAPPA`, so changing `kappa` here changes the surface.)

# %%
kappa = 100.0                            # <- condition number
lr, beta = 0.019, 0.9                    # <- SGD / momentum learning rate and momentum
lr_adam = 0.3                            # <- Adam learning rate
steps = 100                              # <- edit me
start = np.array([-9.0, 1.0])

opt.KAPPA = kappa
paths = {}
p, path = start.copy(), [start.copy()]
for _ in range(steps):
    p = opt.sgd_step(p, opt.toy_grad(p), lr); path.append(p.copy())
paths[f"SGD (lr={lr})"] = np.array(path)
p, state, path = start.copy(), {}, [start.copy()]
for _ in range(steps):
    p = opt.momentum_step(p, opt.toy_grad(p), state, lr, beta); path.append(p.copy())
paths[f"momentum (lr={lr}, beta={beta})"] = np.array(path)
p, state, path = start.copy(), {}, [start.copy()]
for _ in range(steps):
    p = opt.adam_step(p, opt.toy_grad(p), state, lr_adam); path.append(p.copy())
paths[f"Adam (lr={lr_adam})"] = np.array(path)

print(f"stability: SGD needs lr*kappa < 2 (here {lr * kappa:.2f}); heavy ball needs lr*kappa < 2(1+beta) = {2 * (1 + beta):.2f}")
for name, pth in paths.items():
    losses = [opt.toy_loss(q) for q in pth]
    print(f"  {name:32s} loss at step 10 = {losses[10]:.4f}, step {steps} = {losses[-1]:.2e}")

fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
xs, ys = np.linspace(-10, 3, 200), np.linspace(-1.6, 1.6, 200)
X, Y = np.meshgrid(xs, ys)
ax[0].contour(X, Y, 0.5 * (X ** 2 + kappa * Y ** 2), levels=np.logspace(-1, 2.2, 12), colors="#b8b8b8", linewidths=0.7)
for (name, pth), c in zip(paths.items(), opt.C):
    ax[0].plot(pth[:, 0], pth[:, 1], "-o", color=c, lw=1.3, ms=2.5, label=name)
    ax[1].semilogy([opt.toy_loss(q) for q in pth], color=c, lw=1.8, label=name)
ax[0].plot(0, 0, "k*", ms=9)
ax[0].set(xlabel="x (shallow)", ylabel="y (steep)", title=f"trajectories on 0.5(x² + {kappa:g}y²)", ylim=(-1.6, 1.6))
ax[0].legend(fontsize=7, loc="lower right")
ax[1].set(xlabel="step", ylabel="loss (log)", title="loss per step"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 18.3–18.4 Adam's parts, numerically
#
# The module checks its NumPy Adam against `torch.optim.Adam`, shows momentum as an exponential moving average, the bias correction, and L2 vs decoupled weight decay.

# %%
_ = opt.optimizers_numpy()

# %% [markdown]
# **L2 vs AdamW on your own gradients.** With L2 inside Adam, the shrink is divided by `sqrt(v)`, so a coordinate with a large gradient is barely regularised; AdamW shrinks every weight by exactly `lr * lambda * w`.

# %%
w = np.array([1.0, 1.0])
g = np.array([100.0, 0.01])              # <- edit me: gradient sizes of the two coordinates
lr_, lam = 1e-3, 0.1                     # <- edit me

w_none = opt.adam_step(w.copy(), g, {}, lr=lr_)
w_l2 = opt.adam_step(w.copy(), g, {}, lr=lr_, weight_decay=lam, decoupled=False)
w_adamw = opt.adam_step(w.copy(), g, {}, lr=lr_, weight_decay=lam, decoupled=True)
print(f"no decay        : {w_none}")
print(f"L2 inside Adam  : {w_l2}   extra shrink {w_none - w_l2}")
print(f"AdamW decoupled : {w_adamw}   extra shrink {w_none - w_adamw}  (= lr*lambda*w = {lr_ * lam:.1e} each)")

# %% [markdown]
# ## 18.6 Warmup vs no warmup on the post-LN Transformer
#
# Same model (d_model 64, 3 layers, post-LN as in the paper), same peak learning rate, same seed. Without warmup the post-LN model collapses to the "digit-blind" floor (it predicts token frequencies and never reads the source); with warmup it learns. The third run shows pre-LN surviving the same aggressive schedule without warmup. Edit `peak`, `warmup`, `steps`, or add `clip=1.0`.

# %%
peak, warmup, steps = 1e-2, 200, 600     # <- edit me (the chapter's settings)
include_pre_ln = True                    # <- a third run, about 14 s more

unigram_floor, floor = opt.loss_floors(rev)
print(f"digit-blind floor (label-smoothed) = {floor:.3f}; a model at or above it has not read the source digits\n")
runs = [opt.train_run(rev, "post-LN, no warmup", False, peak, 0, False, steps=steps),
        opt.train_run(rev, "post-LN, warmup", False, peak, warmup, False, steps=steps)]
if include_pre_ln:
    runs.append(opt.train_run(rev, "pre-LN, no warmup", True, peak, 0, False, steps=steps))

smooth = lambda x, k=10: np.convolve(x, np.ones(k) / k, mode="valid")  # noqa: E731
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.5))
for r, c in zip(runs, opt.C):
    ax[0].plot(r["lrs"], color=c, lw=1.6, label=r["name"])
    ax[1].plot(smooth(r["losses"]), color=c, lw=1.6, label=r["name"])
    ax[2].plot(r["gnorms"], color=c, lw=0.9, label=r["name"])
ax[1].axhline(floor, color="#777", ls="--", lw=1, label="digit-blind floor")
ax[0].set(xlabel="step", ylabel="learning rate", title="schedule")
ax[1].set(xlabel="step", ylabel="loss (10-step mean)", title="training loss")
ax[2].set(xlabel="step", ylabel="gradient norm", yscale="log", title="global gradient norm")
for a in ax:
    a.legend(fontsize=7)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 18.7 Per-layer gradient norm at initialization: post-LN vs pre-LN
#
# Xiong et al. (2020): in a post-LN stack the gradient norm **grows** towards the output layers at initialization (so the last layers get big updates, which is why warmup is needed), while a pre-LN stack keeps it roughly flat. Edit the depth.

# %%
n_layers = 6                             # <- edit me (try 12)

out = opt.layer_grad_norms(rev, n_layers=n_layers)
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.3))
layers = np.arange(1, n_layers + 1)
for (tag, d), c in zip(out.items(), [opt.C[1], opt.C[0]]):
    ax[0].plot(layers, d["enc"], "-o", color=c, lw=1.8, ms=4, label=tag)
    ax[1].plot(layers, d["dec"], "-o", color=c, lw=1.8, ms=4, label=tag)
ax[0].set(xlabel="encoder layer", ylabel="||E[grad]|| of FFN W2", title="encoder, at init", ylim=(0, None))
ax[1].set(xlabel="decoder layer", ylabel="||E[grad]|| of FFN W2", title="decoder, at init", ylim=(0, None))
for a in ax:
    a.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 18.1 Gradient noise vs batch size
#
# The variance of the minibatch gradient falls like `1/B`: the column `variance * B` should be roughly constant. Edit `repeats` for a smoother estimate.

# %%
_ = opt.gradient_noise(rev, repeats=16)  # <- edit me
