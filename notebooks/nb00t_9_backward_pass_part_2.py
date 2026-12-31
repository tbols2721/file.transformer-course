# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook 00t-9: The backward pass, part 2, one formula at a time
#
# Companion to [The Transformer, line by line 9: the backward pass, part 2](../tutorial/00_transformer_line_by_line_9_backward_pass_part_2.md).
# The code under study is `code/09_transformer_numpy_backprop.py` (the hand-written backward pass in NumPy). The helpers
# come from `code/transformer_lbl/part9.py`, and the model is the tiny model of the lesson (the sizes of
# `code/transformer_lbl/common.py`). Nothing is copied.
#
# **What you can tinker with**
# - the row `x`, the gain `gamma` and the upstream gradient `dy` of the LayerNorm example
# - the scores `z` and the upstream gradient `g` of the softmax example
# - the causal-mask toggle of attention, and which head you look at
# - the labelled tensor that shows where `split_heads` puts every entry
# - which of the three gradient paths of self-attention you drop
# - the depth of a stack of blocks, with and without residual connections
# - the step size `eps` of the gradient check, and the seed of the model
#
# **Run time:** about ten seconds on a laptop CPU. No file is written.

# %%
import sys
sys.path.insert(0, "../code/transformer_lbl")
sys.path.insert(0, "../code")

import math
import numpy as np
import matplotlib.pyplot as plt
import torch

import part9
bp = part9.bp                      # code/09_transformer_numpy_backprop.py, imported by file name

np.set_printoptions(precision=4, suppress=True, linewidth=120)
# %matplotlib inline
print("numpy", np.__version__, "| torch", torch.__version__)

# %% [markdown]
# ## 1. The gradient through a sum
#
# The cell computes `y = x + f(x)` for one number and the two paths of its derivative.
#
# **Say it aloud:** "d y d x equals one, from the copy, plus f prime of x, from the branch."
#
# **Predict first:** for `f(x) = x**2` at `x = 3`, what is the derivative of `x + f(x)`?

# %%
x = 3.0                            # <- edit me
f = lambda v: v ** 2               # <- edit me (then edit f_prime to match)
f_prime = lambda v: 2 * v

path_copy, path_branch = 1.0, f_prime(x)
eps = 1e-5
numeric = ((x + eps) + f(x + eps) - ((x - eps) + f(x - eps))) / (2 * eps)
print("copy path      :", path_copy)
print("branch path    :", path_branch)
print("sum of paths   :", path_copy + path_branch)
print("central difference:", round(numeric, 8))

# %% [markdown]
# **What to notice.** The two paths add. The copy path contributes exactly 1 whatever `f` is: that 1 is the gradient
# highway of a residual connection. The branch can cancel it: try `f = lambda v: -v` and
# `f_prime = lambda v: -1`. The two slopes then add to zero.

# %% [markdown]
# ## 2. Residual connections through depth
#
# The cell stacks the file's `Block` class `depth` times, sends a random gradient into the top and measures how large it is
# at the bottom. It repeats this with the residual connections removed (`part9.NoResidualBlock`).
#
# **Say it aloud:** "the ratio of the norm of the gradient at the bottom to the norm of the gradient at the top."
#
# **Predict first:** without residual connections, does the ratio grow, shrink or stay near 1 as the stack gets deeper?

# %%
depths = [1, 2, 4, 8, 16, 32]      # <- edit me
seeds = range(5)                   # <- edit me

with_res = np.array([part9.depth_ratios(bp.Block, d, seeds) for d in depths])
without = np.array([part9.depth_ratios(part9.NoResidualBlock, d, seeds) for d in depths])
for d, a, b in zip(depths, with_res, without):
    print(f"depth {d:>2}: with residual median {np.median(a):8.3f}   removed median {np.median(b):10.2e}   removed min {b.min():9.2e}")

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.loglog(depths, np.median(with_res, axis=1), "o-", label="with residual")
ax.loglog(depths, np.median(without, axis=1), "s--", label="residual removed")
ax.fill_between(depths, with_res.min(axis=1), with_res.max(axis=1), alpha=0.2)
ax.fill_between(depths, without.min(axis=1), without.max(axis=1), alpha=0.2)
ax.set_xlabel("number of blocks"); ax.set_ylabel("gradient norm ratio (bottom / top)")
ax.set_title("Median and range over seeds"); ax.legend(); ax.grid(alpha=0.3)
plt.show()

# %% [markdown]
# **What to notice.** With the connection the ratio stays within about one order of magnitude of 1 at every depth. Without
# it the median falls and the band over seeds becomes wide: the gradient is small and unpredictable.

# %% [markdown]
# ## 3. LayerNorm forward on one row
#
# The cell normalises one row step by step and compares with the file's `LayerNorm.forward`.
#
# **Say it aloud:** "x hat equals x minus mu, times one over sigma; y equals gamma times x hat plus beta."
#
# **Predict first:** what are the mean and the variance of `[1, 3, 3, 9]`?

# %%
x = np.array([[1.0, 3.0, 3.0, 9.0]])       # <- edit me (one row, D entries)
gamma = np.array([2.0, 1.0, 1.0, 0.5])     # <- edit me
beta = np.array([0.0, 0.0, 1.0, 0.0])      # <- edit me
ln_eps = 0.0                               # <- edit me (the file's default is 1e-5)

mu = x.mean(axis=-1, keepdims=True)
var = x.var(axis=-1, keepdims=True)
rstd = 1.0 / np.sqrt(var + ln_eps)
xhat = (x - mu) * rstd
y = gamma * xhat + beta
print("mu =", mu.ravel(), " var =", var.ravel(), " 1/sigma =", rstd.ravel())
print("xhat =", xhat.ravel())
print("y    =", y.ravel())

ln = bp.LayerNorm(x.shape[-1], eps=ln_eps)
ln.params["gamma"][:] = gamma
ln.params["beta"][:] = beta
print("LayerNorm.forward agrees:", np.allclose(ln.forward(x), y))

# %% [markdown]
# **What to notice.** `keepdims=True` keeps `mu` and `var` at shape `(1, 1)` so they broadcast against the row. The module
# caches only `xhat` and `rstd`; the next cell shows that backward needs nothing else.

# %% [markdown]
# ## 4. LayerNorm backward in four stages
#
# The cell goes back through the gain, the division by sigma and the mean subtraction, then compares with the compact
# formula and with the file's `LayerNorm.backward`.
#
# **Say it aloud:** "d x equals one over sigma times: g, minus the mean of g, minus x hat times the mean of g times x hat."
#
# **Predict first:** the entries of `dx` add up to which number?

# %%
dy = np.array([[3.0, 0.0, 0.0, 6.0]])      # <- edit me (upstream gradient, shape of x)

s = part9.ln_backward_staged(x, gamma, dy, ln_eps)
print("stage 1  g = dy*gamma             :", s["g"].ravel())
print("stage 2  direct      dc = g/sigma :", s["dc_direct"].ravel())
print("         via sigma   dc           :", s["dc_via_sigma"].ravel())
print("stage 3  via mean    dx           :", s["dx_via_mean"].ravel())
print("result   dx                       :", s["dx"].ravel())

g = dy * gamma
compact = rstd * (g - g.mean(-1, keepdims=True) - xhat * (g * xhat).mean(-1, keepdims=True))
ln.forward(x); ln.zero_grad()
dx_code = ln.backward(dy)
print("compact formula                   :", compact.ravel())
print("LayerNorm.backward                :", dx_code.ravel())
print("sum of dx =", f"{dx_code.sum():.1e}", "| staged vs code:", f"{np.abs(s['dx'] - dx_code).max():.1e}")

# %% [markdown]
# **What to notice.** The three terms of the compact formula are the three paths: direct, through the mean, through the
# standard deviation. The entries of `dx` sum to zero, because shifting the whole row does not change the output.

# %% [markdown]
# ## 5. The LayerNorm Jacobian, and the two references
#
# The cell forms the full `D x D` Jacobian (the code never does), multiplies it by `g`, and then checks `dx` against a
# central finite difference and against PyTorch autograd.
#
# **Say it aloud:** "J i j equals one over sigma times: delta i j, minus one over D, minus x hat i times x hat j over D."
#
# **Predict first:** how many entries of the Jacobian are zero?

# %%
J = part9.ln_jacobian(xhat[0], rstd[0, 0])
print(J.round(4))
print("zero entries:", int((np.abs(J) < 1e-12).sum()))
print("J^T g =", (J.T @ g[0]).round(6))

xc = x.copy()
numeric = bp.numerical_gradient(lambda: bp._objective(ln.forward(xc), dy), xc)
xt = torch.tensor(x, requires_grad=True)
out = torch.nn.functional.layer_norm(xt, (x.shape[-1],), torch.tensor(gamma), torch.tensor(beta), ln_eps)
(out * torch.tensor(dy)).sum().backward()
print("vs finite differences:", f"{np.abs(dx_code - numeric).max():.1e}", "| vs autograd:", f"{np.abs(dx_code - xt.grad.numpy()).max():.1e}")

# %% [markdown]
# **What to notice.** Usually no entry is zero: every input moves every output. The finite difference agrees to about
# `1e-10` and autograd to about `1e-16`.

# %% [markdown]
# ## 6. Softmax: the Jacobian and the product the code computes
#
# The cell builds `J = diag(p) - p p^T`, multiplies it by `g`, and compares with the one-line formula of
# `Softmax.backward`.
#
# **Say it aloud:** "d p i d z j equals p i times, delta i j minus p j."
#
# **Predict first:** the entries of `dz` add up to which number?

# %%
z = np.array([2.0, 1.0, 0.0])              # <- edit me
g_sm = np.array([1.0, 0.0, -1.0])          # <- edit me (upstream gradient dL/dp)

sm = bp.Softmax()
p = sm.forward(z)
J_sm = np.diag(p) - np.outer(p, p)
print("p =", p.round(6))
print("J =\n", J_sm.round(6))
print("method 1, J^T g          :", (J_sm.T @ g_sm).round(6))
print("method 2, p*(g - sum(g*p)):", (p * (g_sm - (g_sm * p).sum())).round(6))
print("Softmax.backward          :", sm.backward(g_sm).round(6))
print("sum of dz =", f"{sm.backward(g_sm).sum():.1e}")
print("p in scientific notation:", [f"{v:.10e}" for v in p])
print("dz in scientific notation:", [f"{v:.10e}" for v in sm.backward(g_sm)])

# %% [markdown]
# **What to notice.** Both methods give the same three numbers. Method 2 never stores the nine numbers of `J`. Try
# `z = [40, 0, 0]`: the row nearly saturates. Scientific notation reveals tiny nonzero probabilities
# and gradients hidden by the rounded displays. A masked row with just one allowed key, such as
# `z = [40, -np.inf, -np.inf]`, has exactly one-hot probabilities and an exactly zero Jacobian.
# Method 2 uses two multiplications per entry: one in `g_sm*p`, one in the outer product with `p`.
# With column vectors the result is `J.T @ g_sm`; transposing gives the row-vector convention `g.T @ J`.

# %% [markdown]
# ## 7. Attention backward on the tiny model, with the mask toggle
#
# The cell takes `Q`, `K`, `V` and the upstream gradient `dO` of one head of the tiny model and computes the five backward
# formulas, with or without the causal mask.
#
# **Say it aloud:** "d V is A transpose d O; d A is d O V transpose; d S is the softmax backward of d A; d Q is d S K over
# root d k; d K is d S transpose Q over root d k."
#
# **Predict first:** with the mask on, which entries of `dS` are exactly zero?

# %%
use_mask = True                            # <- edit me
head = 0                                   # <- edit me (0 or 1)
seed = 0                                   # <- edit me (weights of the tiny model)

t = part9.trace(seed=seed)
Q, K, V, dO = (t[k][0, head] for k in ("Q", "K", "V", "dO"))
T, dk = Q.shape
S = Q @ K.T / math.sqrt(dk)
if use_mask:
    S = np.where(np.tril(np.ones((T, T), dtype=bool)), S, -np.inf)
A = np.exp(S - S.max(axis=-1, keepdims=True)); A = A / A.sum(axis=-1, keepdims=True)

dV = A.T @ dO
dA = dO @ V.T
dS = A * (dA - (dA * A).sum(axis=-1, keepdims=True))
dQ = dS @ K / math.sqrt(dk)
dK = dS.T @ Q / math.sqrt(dk)
print("A =\n", A.round(4)); print("dA =\n", dA.round(4)); print("dS =\n", dS.round(4))
print("dQ =\n", dQ.round(4)); print("dK =\n", dK.round(4)); print("dV =\n", dV.round(4))
if use_mask:
    print("same as the file's Attention.backward:",
          all(np.allclose(a, t[k][0, head]) for a, k in ((dQ, "dQ"), (dK, "dK"), (dV, "dV"))))

fig, axes = plt.subplots(1, 3, figsize=(9, 2.8))
for ax, M, name in zip(axes, (A, dA, dS), ("A (weights)", "dA", "dS")):
    lim = np.abs(M).max()
    im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_title(name); ax.set_xlabel("key j"); ax.set_ylabel("query i")
    fig.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** With the mask, the upper triangle of `dA` is not zero but the upper triangle of `dS` is exactly
# zero: `dS = A * (...)` and `A` is zero there. Row 0 of `dS` is zero too, because query 0 can see only key 0 and its
# softmax row is `[1, 0, 0]`. Set `use_mask = False` and both effects disappear.

# %% [markdown]
# ## 8. Split and merge heads on a labelled tensor
#
# The cell fills a tensor so that each entry names its own position (`10*t + d`), splits it into heads and merges it back.
#
# **Say it aloud:** "x reshaped to B, T, H, D k, then transposed with axis order zero, two, one, three."
#
# **Predict first:** which entries does head 1 hold?

# %%
T_lab, D_lab, H_lab = 3, 4, 2              # <- edit me (D_lab must be divisible by H_lab)

xl = part9.labelled(1, T_lab, D_lab)
sp = bp.split_heads(xl, H_lab)
print("x[0] =\n", xl[0].astype(int))
for h in range(H_lab):
    print(f"head {h} =\n", sp[0, h].astype(int))
print("merge(split(x)) == x:", bool((bp.merge_heads(sp) == xl).all()))
print("reshape WITHOUT transpose, 'head' 0 =\n", xl.reshape(1, H_lab, T_lab, D_lab // H_lab)[0, 0].astype(int))

rng = np.random.default_rng(0)
xr, R = rng.normal(size=xl.shape), rng.normal(size=sp.shape)
print("sum(split(x)*R) =", round(float((bp.split_heads(xr, H_lab) * R).sum()), 10),
      "| sum(x*merge(R)) =", round(float((xr * bp.merge_heads(R)).sum()), 10))

# %% [markdown]
# **What to notice.** No number changes; every number moves. The reshape without the transpose has the right shape and the
# wrong contents: it mixes positions. The two equal sums say that `merge_heads` is the backward of `split_heads`.

# %% [markdown]
# ## 9. Three gradient paths into the input of self-attention
#
# The cell prints the three gradients that arrive at `x` (through the query, key and value projections), their sum, and
# the gradient-check error when you drop paths.
#
# **Say it aloud:** "d x equals the query path plus the key path plus the value path."
#
# **Predict first:** which of the three paths carries the largest gradient in this model?

# %%
keep = {"query": True, "key": True, "value": True}     # <- edit me (set one to False)

paths = {"query": t["dx_q"], "key": t["dx_k"], "value": t["dx_v"]}
for name, arr in paths.items():
    print(f"{name:>5} path norm {np.linalg.norm(arr):.4f}")
dx_mine = sum(arr for name, arr in paths.items() if keep[name])

mha = t["model"].blocks[0].attn
x_in = t["ln1_out"].copy()
numeric = bp.numerical_gradient(lambda: bp._objective(mha.forward(x_in, t["mask"]), t["d_attn_out"]), x_in)
print("relative error of your dx against finite differences:", f"{bp.rel_error(dx_mine, numeric):.2e}")
print("key-bias gradient:", t["grads"]["blocks.0.attn.wk.b"])

# %% [markdown]
# **What to notice.** With all three paths the error is at round-off level. Drop any one and the printed error jumps by
# many orders of magnitude, although every shape still matches. This is a worst-entry check, not a measure of the
# whole vector's angle. The exact key-bias derivative is zero: a bias on every key shifts a whole row of scores,
# and softmax ignores a common shift. The computed gradient can contain tiny floating-point residuals.

# %% [markdown]
# ## 10. The whole model: backward is forward in reverse
#
# The cell prints the size of the gradient at each stage of the backward pass and compares every stage with PyTorch
# autograd.
#
# **Say it aloud:** "head backward, then l-n-f backward, then the blocks in reverse order, then the positional encoding,
# then the embedding."
#
# **Predict first:** at which stage does the gradient norm grow the most, and why?

# %%
_, pgrads, inter = part9.torch_mirror(t["model"], t["ids"], t["targets"])
stages = [("dlogits", "logits"), ("dhf", "hf"), ("dy", "y"), ("dh", "h"), ("dx0", "x0")]
for ours, theirs in stages:
    print(f"{ours:<8} norm {np.linalg.norm(t[ours]):8.4f}   max abs diff vs autograd {np.abs(t[ours] - inter[theirs]).max():.1e}")
print("1/sigma of the three input rows of the first LayerNorm:", t["model"].blocks[0].ln1.rstd[0, :, 0].round(3))
worst = max(np.abs(t["grads"][n] - pgrads[n]).max() for n in pgrads)
print("largest |ours - autograd| over all", t["model"].n_params(), "parameters:", f"{worst:.1e}")

# %% [markdown]
# **What to notice.** The norm jumps between `dh` and `dx0`: the first LayerNorm multiplies each row's gradient by its
# `1/sigma`, and one row has a small spread. Every stage agrees with autograd to round-off.

# %% [markdown]
# ## 11. The step size of a gradient check
#
# This sweep uses the shared shifted-logit cross-entropy. Its loss rounds differently from taking the log of a stored
# probability, so finite-difference errors can change even though the analytic gradients stay the same.

#
# The cell measures the error of the central and the one-sided difference against the hand-written gradient, over all
# parameters of the tiny model, for many step sizes.
#
# **Say it aloud:** "f of theta plus epsilon, minus f of theta minus epsilon, all over two epsilon."
#
# **Predict first:** which power of ten gives the smallest error?
#
# The Taylor estimate assumes a smooth perturbation interval. A ReLU input can cross zero even when its
# centre is nonzero: at `x = eps/2`, its central slope is `3/4` although its local derivative is 1.
# Compare ReLU input signs at the centre and both endpoints, and reduce the step if any change.
# Matching signs are a diagnostic, not proof that no crossing occurs inside a nonlinear path.

# %%
sweep_seed = 0                             # <- edit me
grid = [10.0 ** (-k) for k in range(1, 14)]   # <- edit me

rows = part9.eps_sweep(sweep_seed, grid)
for r in rows:
    print(f"eps {r['eps']:.0e}   central {r['central_max_abs']:.2e}   one-sided {r['one_sided_max_abs']:.2e}")
best = min(rows, key=lambda r: r["central_max_abs"])
print("best step:", f"{best['eps']:.0e}", " error there:", f"{best['central_max_abs']:.2e}",
      " | u^(1/3) =", f"{np.finfo(np.float64).eps ** (1 / 3):.1e}")

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.loglog([r["eps"] for r in rows], [r["central_max_abs"] for r in rows], "o-", label="central")
ax.loglog([r["eps"] for r in rows], [r["one_sided_max_abs"] for r in rows], "s--", label="one-sided")
ax.set_xlabel("step size eps"); ax.set_ylabel("max |numeric - analytic|"); ax.legend(); ax.grid(alpha=0.3)
plt.show()

# %% [markdown]
# **What to notice.** The curve is U-shaped. To the right of the minimum the error falls 100 times per decade
# (truncation, `eps**2`). To the left it rises 10 times per decade (round-off, `1/eps`). The one-sided curve lies above
# the central one.

# %% [markdown]
# ## 12. The file's check suite
#
# The cell runs `gradient_check_all` and prints the largest relative error, then feeds the checker a doubled gradient.
#
# **Say it aloud:** "the absolute value of a minus n, over the absolute value of a plus the absolute value of n."
#
# **Predict first:** what relative error does a gradient that is exactly twice too large produce?

# %%
errs = bp.gradient_check_all(verbose=False, seed=0)     # <- edit me (the seed)
print(len(errs), "checks; largest relative error:", f"{max(errs.values()):.2e}", "in", max(errs, key=errs.get))
factor = 2.0                                            # <- edit me
a, n = np.array([factor * 1.0]), np.array([1.0])
print(f"a gradient {factor} times too large -> rel_error {bp.rel_error(a, n):.4f}")

# %% [markdown]
# **What to notice.** Every check is below `1e-6`. The doubled gradient gives one third: `|2 - 1| / (2 + 1)`. A check that
# cannot fail proves nothing; this one fails when it should.

# %% [markdown]
# ## Try it
#
# 1. **A two-element row.** Use `eps=0` here, rather than the class default. Predict the LayerNorm gradient `dx`
# for `x = [2, 4]`, `gamma = [1, 1]`, `dy = [1, 0]`, then run. Try a positive `eps` afterward.

# %%
ln2 = bp.LayerNorm(2, eps=0.0)
ln2.forward(np.array([[2.0, 4.0]]))
print("dx =", ln2.backward(np.array([[1.0, 0.0]])).ravel())
print("With eps=0, unequal entries normalise to (-1, 1) or (1, -1). Small changes that keep their order give dx=0.")

# %% [markdown]
# 2. **Uniform probabilities.** Predict `dz` for `p = [0.5, 0.5]` and `g = [1, 0]`, then run.

# %%
sm2 = bp.Softmax()
sm2.forward(np.array([0.0, 0.0]))
print("p =", sm2.p, " dz =", sm2.backward(np.array([1.0, 0.0])))
print("g.p = 0.5, so dz = 0.5*(1 - 0.5), 0.5*(0 - 0.5): equal size, opposite sign, sum zero.")

# %% [markdown]
# 3. **A longer mask.** For `T = 4`, predict how many entries of `dS` are certain to be zero, then count them.

# %%
rng = np.random.default_rng(1)
att = bp.Attention()
Q4, K4, V4, dO4 = (rng.normal(size=(1, 1, 4, 2)) for _ in range(4))
att.forward(Q4, K4, V4, bp.causal_mask(4))
dS4 = part9.softmax_vjp(att.A, dO4 @ V4.swapaxes(-1, -2))[0, 0]
print((dS4 == 0).astype(int))
print("exact zeros:", int((dS4 == 0).sum()), "= 6 masked entries + entry (0, 0) of the saturated first row")

# %% [markdown]
# 4. **A missing factor.** Predict the relative error of a `dK` that forgot the division by `sqrt(dk)` with `dk = 2`.

# %%
Qc, Kc, Vc, dOc = (t[k].copy() for k in ("Q", "K", "V", "dO"))
att = bp.Attention()
att.forward(Qc, Kc, Vc, t["mask"])
_, dK_good, _ = att.backward(dOc)
numeric = bp.numerical_gradient(lambda: bp._objective(att.forward(Qc, Kc, Vc, t["mask"]), dOc), Kc)
print("correct dK       :", f"{bp.rel_error(dK_good, numeric):.2e}")
print("without 1/sqrt(2):", f"{bp.rel_error(dK_good * math.sqrt(2), numeric):.4f}",
      "| (sqrt(2) - 1)/(sqrt(2) + 1) =", f"{(math.sqrt(2) - 1) / (math.sqrt(2) + 1):.4f}")

# %% [markdown]
# 5. **Another seed.** Predict whether the best step size changes for a model with different weights, then run.

# %%
for s_ in (1, 2):
    rows_ = part9.eps_sweep(s_)
    b_ = min(rows_, key=lambda r: r["central_max_abs"])
    print(f"seed {s_}: best step {b_['eps']:.0e}, error there {b_['central_max_abs']:.2e}")
print("The best step moves by at most one decade: it depends on the size of the third derivatives, which depend on the weights.")
