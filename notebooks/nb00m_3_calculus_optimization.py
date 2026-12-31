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
# # Notebook 0m-3: Calculus and optimisation, checked numerically
#
# Companion to [Math Foundations 3: Calculus and optimization](../tutorial/00_math_foundations_3_calculus_optimization.md).
# The lesson's code lives in `code/math/math3.py`: the textbook snippets (`SNIPPETS`, run by `capture_item(name)`), plus reusable functions this notebook calls directly: `softmax`, `central_jacobian` (a finite-difference derivative checker), `network` (the hand-worked two-layer network with its gradients), `Tape` (a tiny reverse-mode automatic differentiator), `schedule` (warmup, cosine and inverse-square-root learning-rate schedules) and `experiment` (gradient descent on a stretched bowl at four learning rates). Nothing is copied; the notebook imports the file.
#
# **What you can tinker with**
# - the function and point of a finite-difference check, and the step size `h` (error plotted on log axes)
# - the input of a sigmoid: where its slope vanishes (saturation)
# - a gradient: the direction of steepest ascent, checked against every other direction
# - the logits of a softmax: its Jacobian and the cross-entropy gradient `p - onehot`
# - a Taylor expansion point: first- and second-order models plotted
# - the learning rate of gradient descent on a quadratic, and the exact divergence threshold
# - the inputs, weights and target of the two-layer network, with every gradient checked numerically
# - a small expression on the autodiff tape
# - momentum's `beta` on a stretched bowl, and the warmup and length of a learning-rate schedule
#
# Every value you can change is marked `# <- edit me`.
#
# **Run time:** about three seconds on a laptop CPU. Nothing is written to disk (the lesson's `--figures`, `--experiment` and `--record` modes write files, so this notebook calls the underlying functions instead).
#
# **How to use each step.** Each code cell is preceded by what it does, a **Say it aloud** line, and a **Predict first** prompt: write the prediction on paper before running. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code
#
# `math3.py` defines functions and snippets at import time and writes nothing; files are only written by its command-line modes.
#
# **Say it aloud:** `m3.central_jacobian(f, x)` is "the finite-difference Jacobian of f at x".

# %%
import sys
sys.path.insert(0, "../code/math")
sys.path.insert(0, ".")

import numpy as np
import matplotlib.pyplot as plt
import math3 as m3
# %matplotlib inline

np.set_printoptions(precision=6, suppress=True)
print("snippets in the lesson:", len(m3.SNIPPETS))


def show_item(name):
    print(f"--- item '{name}': the program ---")
    print(m3.SNIPPETS[name])
    print("--- what it prints ---")
    print(m3.capture_item(name), end="")


# %% [markdown]
# ## Step 1 (items 2 and 3): a derivative, and the instrument that checks it
#
# The derivative `f'(x0)` is the slope of the best straight-line fit to `f` near `x0`. A **finite difference** estimates it from two nearby values. The **forward** difference `(f(x0+h) - f(x0)) / h` has error roughly proportional to `h`; the **central** difference `(f(x0+h) - f(x0-h)) / (2h)` has error roughly proportional to `h**2`, so it is far more accurate for the same `h`.
#
# **Say it aloud:** `(f(x0 + h) - f(x0 - h)) / (2 * h)` is "f at x0 plus h minus f at x0 minus h, over two h".
#
# **Predict first:** halve `h`. By what factor does each error shrink?

# %%
f = lambda x: x ** 3                    # <- edit me (a smooth function)
fprime = lambda x: 3 * x ** 2           # <- edit me (its exact derivative, for comparison)
x0 = 2.0                                # <- edit me

print(f"exact f'({x0}) = {fprime(x0)}")
for h in [0.5, 0.25, 0.125]:
    fwd = (f(x0 + h) - f(x0)) / h
    cen = (f(x0 + h) - f(x0 - h)) / (2 * h)
    print(f"h = {h:<6}: forward {fwd:.6f} (error {fwd - fprime(x0):+.6f})   central {cen:.6f} (error {cen - fprime(x0):+.6f})")
print()
show_item("finite_difference")

# %% [markdown]
# **What to notice.** Halving `h` roughly halves the forward error and quarters the central error. That is the "order" of an approximation. Now push `h` much smaller and plot: eventually floating-point rounding takes over (the lesson's item 28).

# %%
hs = np.logspace(-1, -15, 57)
fwd_err = [abs((f(x0 + h) - f(x0)) / h - fprime(x0)) + 1e-18 for h in hs]
cen_err = [abs((f(x0 + h) - f(x0 - h)) / (2 * h) - fprime(x0)) + 1e-18 for h in hs]
best = hs[int(np.argmin(cen_err))]
print(f"smallest central error {min(cen_err):.2e} at h = {best:.1e}")
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.loglog(hs, fwd_err, ".-", label="forward difference")
ax.loglog(hs, cen_err, ".-", label="central difference")
ax.set_xlabel("step h"); ax.set_ylabel("|estimate - exact|"); ax.invert_xaxis(); ax.legend(); ax.grid(alpha=.3)
ax.set_title("smaller h helps until rounding error wins", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Reading left to right (shrinking `h`), both errors fall along straight lines (slopes one and two on log axes), reach a bottom, then rise again as rounding dominates. A gradient check needs a moderate `h`, not the smallest possible one.

# %% [markdown]
# ## Step 2 (items 7 and 13): the chain rule, and sigmoid saturation
#
# The **chain rule**: the derivative of `outer(inner(x))` is `outer'(inner(x)) * inner'(x)`, the rates multiply. The sigmoid `s(z) = 1 / (1 + exp(-z))` has derivative `s(z) * (1 - s(z))`. For `s(w*x + b)` the chain rule gives `s(z)(1 - s(z)) * w`.
#
# **Say it aloud:** `p * (1 - p)` is "p times one minus p", the sigmoid's slope written using its own output.
#
# **Predict first:** where is the sigmoid steepest, and what happens to its slope at `z = 10`?

# %%
sig = lambda z: 1 / (1 + np.exp(-z))
w, b = 3.0, 1.0                         # <- edit me (the inner function z = w*x + b)
x_pt = 0.2                              # <- edit me

z = w * x_pt + b
chain = sig(z) * (1 - sig(z)) * w
numeric = m3.central_jacobian(lambda x: sig(w * x + b), np.array([x_pt]))[0, 0]
print(f"z = {w}*{x_pt} + {b} = {z:.4f};  s(z) = {sig(z):.6f}")
print(f"chain rule: s(z)(1-s(z)) * w = {sig(z) * (1 - sig(z)):.6f} * {w} = {chain:.6f};  finite difference {numeric:.6f}")
for zz in [0.0, 2.0, 5.0, 10.0]:        # <- edit me
    print(f"  slope of the sigmoid at z = {zz:>4}: {sig(zz) * (1 - sig(zz)):.6f}")
zs = np.linspace(-8, 8, 200)
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(zs, sig(zs), label="s(z)"); ax.plot(zs, sig(zs) * (1 - sig(zs)), label="s'(z) = s(1-s)")
ax.legend(); ax.grid(alpha=.3); ax.set_xlabel("z"); plt.tight_layout(); plt.show()
print()
show_item("sigmoid")

# %% [markdown]
# **What to notice.** The slope peaks at `z = 0` and is nearly zero for large `|z|`: a saturated sigmoid passes almost no gradient back, which is one reason ReLU-family activations replaced it in deep networks.

# %% [markdown]
# ## Step 3 (items 16 and 17): the gradient is the steepest uphill direction
#
# For `f(x, y)`, the gradient `g = (∂f/∂x, ∂f/∂y)` predicts the rate of change in any unit direction `u` as `g @ u`. That is largest when `u` points along `g`, where it equals the length of `g`, and most negative pointing the opposite way. Gradient descent therefore steps along `-g`.
#
# **Say it aloud:** `g @ u` is "the directional derivative: g dot u".
#
# **Predict first:** for `f(x, y) = x**2 * y + 3*y` at `(2, 1)`, in which direction does `f` rise fastest?

# %%
F2 = lambda p: np.array([p[0] ** 2 * p[1] + 3 * p[1]])
pt = np.array([2.0, 1.0])               # <- edit me

g = m3.central_jacobian(F2, pt)[0]
print(f"numeric gradient at {pt}: {g}   (exact: (2xy, x**2 + 3) = {np.array([2 * pt[0] * pt[1], pt[0] ** 2 + 3])})")
angles = np.linspace(0, 2 * np.pi, 361)
rates = [g @ np.array([np.cos(t), np.sin(t)]) for t in angles]
k = int(np.argmax(rates))
print(f"best direction found by trying 360 angles: {np.degrees(angles[k]):.0f} degrees, rate {rates[k]:.4f}")
print(f"direction of g: {np.degrees(np.arctan2(g[1], g[0])):.1f} degrees;  |g| = {np.linalg.norm(g):.4f}")
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(np.degrees(angles), rates); ax.axvline(np.degrees(np.arctan2(g[1], g[0])), color="r", ls="--", label="direction of g")
ax.set_xlabel("direction (degrees)"); ax.set_ylabel("rate g @ u"); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()
print()
show_item("gradient")

# %% [markdown]
# **What to notice.** The best angle found by brute force matches the gradient's own direction (to the one-degree grid), and the best rate matches `|g|`. The curve is a cosine: rate `|g| cos(angle between u and g)`.

# %% [markdown]
# ## Step 4 (item 20): the softmax Jacobian and the cross-entropy gradient
#
# Softmax turns logits `z` into probabilities `p`. Its Jacobian (how each `p_i` responds to each `z_j`) is `diag(p) - outer(p, p)`. Combined with cross-entropy loss `-log p[target]`, the gradient with respect to the logits collapses to `p - onehot(target)`: push the target's logit up and every other logit down, in proportion to its probability.
#
# **Say it aloud:** `np.diag(p) - np.outer(p, p)` is "diag p minus p outer p".
#
# **Predict first:** what is the sum of each row of the Jacobian? (Hint: the probabilities always sum to one.)

# %%
z = np.array([1.0, 2.0, 0.5])           # <- edit me (logits)
target = 0                              # <- edit me (index of the correct class)

p = m3.softmax(z)
J = np.diag(p) - np.outer(p, p)
J_num = m3.central_jacobian(m3.softmax, z)
print("p =", p, " sum", p.sum())
print("analytic Jacobian diag(p) - p p^T:\n", J)
print("max |analytic - finite difference| =", np.abs(J - J_num).max())
print("row sums:", J.sum(axis=1))
ce = lambda zz: np.array([-np.log(m3.softmax(zz)[target])])
onehot = np.eye(len(z))[target]
print("cross-entropy gradient p - onehot =", p - onehot, "| finite difference", m3.central_jacobian(ce, z)[0])
print()
show_item("softmax")

# %% [markdown]
# **What to notice.** Rows sum to zero: raising one logit cannot change the total probability. The cross-entropy gradient is negative only at the target, and its entries also sum to zero.

# %% [markdown]
# ## Step 5 (item 22): Taylor models, first and second order
#
# Near `a`, `f(a + h) ≈ f(a) + f'(a) h` (first order, a tangent line) and `≈ f(a) + f'(a) h + f''(a) h**2 / 2` (second order, a parabola). The second-order model also knows about curvature, so it stays accurate over a wider range.
#
# **Say it aloud:** `f(a) + f'(a)*h + f''(a)*h**2/2` is "f of a plus f-prime of a times h plus half f-double-prime of a times h squared".
#
# **Predict first:** for `exp` at `a = 0`, roughly how far from `a` does the tangent line stay within 0.1 of the curve?

# %%
a_ = 0.0                                # <- edit me
fx, d1, d2 = np.exp, np.exp, np.exp     # exp is its own first and second derivative
hh = np.linspace(-2, 2, 200)
lin = fx(a_) + d1(a_) * hh
quad = lin + d2(a_) * hh ** 2 / 2
true = fx(a_ + hh)
for name, model in [("first order", lin), ("second order", quad)]:
    ok = hh[np.abs(model - true) < 0.1]
    print(f"{name}: within 0.1 of exp for h in [{ok.min():.2f}, {ok.max():.2f}]")
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(a_ + hh, true, "k", lw=2, label="exp")
ax.plot(a_ + hh, lin, "--", label="first order"); ax.plot(a_ + hh, quad, "--", label="second order")
ax.set_ylim(true.min() - 1, true.max()); ax.legend(); ax.grid(alpha=.3); plt.tight_layout(); plt.show()
print()
show_item("taylor")

# %% [markdown]
# **What to notice.** The second-order model hugs the curve over a wider interval. The lesson's snippet shows the same for `x**2` at 3, where the second-order model is exact because a square has no third-order part.

# %% [markdown]
# ## Step 6 (item 23): gradient descent on a quadratic, and the exact threshold
#
# For `f(x) = x**2` the gradient is `2x`, and a step `x <- x - lr * 2x` multiplies `x` by `(1 - 2*lr)`. It shrinks exactly when `|1 - 2*lr| < 1`, i.e. `0 < lr < 1`. More generally, for curvature `lam` (here `lam = 2`), the threshold is `2 / lam`.
#
# **Say it aloud:** `x -= lr * 2 * x` is "x minus learning rate times the gradient two x".
#
# **Predict first:** with `lr = 0.75`, does `x` approach zero smoothly, zig-zag, or blow up? And with `lr = 1.25`?

# %%
show_item("descent")
lrs = [0.25, 0.75, 1.0, 1.25]           # <- edit me
steps = 10                              # <- edit me
fig, ax = plt.subplots(figsize=(6, 3.2))
for lr in lrs:
    xs = [1.0]
    for _ in range(steps):
        xs.append(xs[-1] - lr * 2 * xs[-1])
    print(f"lr = {lr}: multiplier 1 - 2*lr = {1 - 2 * lr:+.2f}; after {steps} steps x = {xs[-1]:.4g}")
    ax.plot(xs, "o-", ms=3, label=f"lr={lr}")
ax.axhline(0, color="gray"); ax.set_ylim(-3, 3); ax.set_xlabel("step"); ax.set_ylabel("x"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Multiplier between 0 and 1: smooth approach. Between -1 and 0: zig-zag but shrinking. Exactly -1 (`lr = 1`): bounces forever. Below -1: grows.
#
# On a **stretched bowl** `f = (x**2 + 10*y**2) / 2` the two directions have curvatures 1 and 10, so the threshold is set by the steeper one: `2/10`. The lesson's `m3.experiment()` runs four rates near that; we call it and plot the losses.

# %%
records = m3.experiment()
fig, ax = plt.subplots(figsize=(6, 3.2))
for r in records:
    print(f"lr = {r['lr']}: y multiplier 1 - 10*lr = {r['factor_y']:+.2f}; final loss {r['final_loss']:.4g}")
    ax.semilogy(r["loss"], "o-", ms=3, label=f"lr={r['lr']}")
ax.set_xlabel("step"); ax.set_ylabel("loss (log)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** At the threshold rate the steep direction stops shrinking; above it the loss grows, even though the shallow direction would happily take a bigger step. Ill-conditioning (very different curvatures) forces a small rate and slow progress in the shallow direction. That is what momentum and Adam (Step 9) try to fix.

# %% [markdown]
# ## Step 7 (item 26): a two-layer network by hand, checked numerically
#
# `m3.network` runs 2 inputs -> 2 ReLU units -> 2 outputs with squared-error loss and returns the forward values and the hand-derived gradients for every weight. We check one of them, `dw`, against a finite difference of the loss.
#
# **Say it aloud:** `da = (v.T @ error) * (a > 0)` is "send the error back through v, then keep it only where the ReLU was active".
#
# **Predict first:** if a hidden unit's pre-activation `a` is negative, what are the gradients of its incoming weights?

# %%
x_in = np.array([1., 2.])               # <- edit me
target_ = np.array([1., 1.])            # <- edit me
w0 = np.array([[1., 1.], [-1., 1.]])    # <- edit me (first-layer weights)

values, grads = m3.network(x=x_in, w=w0, target=target_)
for k_, v_ in values.items():
    print(f"{k_:>7} = {v_}")
for k_, v_ in grads.items():
    print(f"d{k_:>6} = {v_.tolist()}")
loss_of_w = lambda wflat: np.array([m3.network(x=x_in, w=wflat.reshape(2, 2), target=target_)[0]["loss"]])
dw_num = m3.central_jacobian(loss_of_w, w0.ravel())[0].reshape(2, 2)
print("dw by finite difference:", dw_num.tolist(), "| max difference", np.abs(dw_num - grads["w"]).max())

# %% [markdown]
# **What to notice.** The hand-derived `dw` matches the numerical check. Set `w0` so that the second hidden unit's `a` is negative (for example second row `[-3, 1]`): its row of `dw` becomes exactly zero, because a ReLU that is off passes no gradient.

# %% [markdown]
# ## Step 8 (item 27): reverse-mode automatic differentiation on a tape
#
# `m3.Tape` records every operation with its local partial derivatives. `backward(out)` walks the tape from the output to the inputs, multiplying and adding those local partials (the chain rule, organised). This is what PyTorch's `loss.backward()` does at scale.
#
# **Say it aloud:** `tape.mul(tape.add(x, y), x)` is "record (x plus y) times x".
#
# **Predict first:** for `out = (x + y) * x` at `x = 2, y = 3`, what are `∂out/∂x` and `∂out/∂y`?

# %%
xv, yv = 2.0, 3.0                       # <- edit me
tape = m3.Tape()
x_, y_ = tape.node(xv), tape.node(yv)
s_ = tape.add(x_, y_)
out = tape.mul(s_, x_)
t_ = tape.tanh(out)                     # one more node to show a non-polynomial step
adj = tape.backward(out)
adj_t = tape.backward(t_)
print(f"out = (x+y)*x = {tape.nodes[out][0]}; d out/dx = {adj[x_]} (exact 2x+y = {2 * xv + yv}), d out/dy = {adj[y_]} (exact x = {xv})")
print(f"tanh(out) = {tape.nodes[t_][0]:.6f}; d tanh(out)/dx = {adj_t[x_]:.3e}  (= (1 - tanh²) * {adj[x_]})")
print("each tape entry is (value, ((parent, local partial), ...)):")
for i, nd in enumerate(tape.nodes):
    print(f"  node {i}: {nd}")
print()
show_item("autodiff")

# %% [markdown]
# **What to notice.** `x` is used twice, so its adjoint collects two contributions (one through the sum, one directly through the product). With these inputs `tanh` is deeply saturated, so the gradient through it is tiny: Step 2's lesson again.

# %% [markdown]
# ## Step 9 (items 31 and 32): momentum on the stretched bowl
#
# **Momentum** keeps a running velocity: `v <- beta * v + gradient`, then `x <- x - lr * v`. Consistent gradients add up (faster progress in the shallow direction); alternating ones cancel (less zig-zag in the steep direction).
#
# **Say it aloud:** `velocity = beta * velocity + gradient` is "velocity becomes beta times the old velocity plus the new gradient".
#
# **Predict first:** with the same `lr`, will `beta = 0.5` reach a lower loss than plain descent after 30 steps?

# %%
lr, n = 0.15, 30                        # <- edit me
betas = [0.0, 0.5, 0.8]                 # <- edit me (0.0 is plain gradient descent)
curv = np.array([1., 10.])              # the stretched bowl's two curvatures
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for beta in betas:
    x = np.array([1., 1.]); vel = np.zeros(2); path = [x.copy()]
    for _ in range(n):
        vel = beta * vel + curv * x
        x = x - lr * vel
        path.append(x.copy())
    path = np.array(path); loss = 0.5 * (curv * path ** 2).sum(axis=1)
    print(f"beta = {beta}: loss after {n} steps = {loss[-1]:.3e}")
    ax[0].plot(path[:, 0], path[:, 1], "o-", ms=2, label=f"beta={beta}")
    ax[1].semilogy(loss, label=f"beta={beta}")
ax[0].set_xlabel("x (shallow)"); ax[0].set_ylabel("y (steep)"); ax[0].legend(fontsize=8); ax[0].set_title("paths", fontsize=10)
ax[1].set_xlabel("step"); ax[1].set_ylabel("loss (log)"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.show()
print()
show_item("momentum")

# %% [markdown]
# **What to notice.** Compare the printed losses. Too much momentum overshoots and spirals; a moderate amount speeds up the shallow direction. Momentum also changes the divergence threshold, which is what the lesson's 🔬 Do experiment measures.

# %% [markdown]
# ## Step 10 (item 33): warmup and decay schedules
#
# `m3.schedule(t, warmup, total, peak)` returns three learning-rate curves: a linear **ramp** up to the peak, **cosine** decay after warmup, and **inverse-square-root** decay after warmup.
#
# **Say it aloud:** `peak * (1 + cos(pi * progress)) / 2` is "half of one plus cosine of pi times progress, times the peak".
#
# **Predict first:** at the end (`t = total`), what is the cosine schedule's value?

# %%
warmup, total, peak = 4.0, 12.0, 1.0    # <- edit me (0 < warmup < total)
t = np.linspace(0, total, 200)
ramp, cosine, inverse = m3.schedule(t, warmup, total, peak)
print(f"at t = total: cosine {cosine[-1]:.6f}, inverse-sqrt {inverse[-1]:.6f}")
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(t, cosine, label="warmup + cosine"); ax.plot(t, inverse, label="warmup + 1/sqrt(t)")
ax.axvline(warmup, color="gray", ls=":"); ax.set_xlabel("step t"); ax.set_ylabel("learning rate"); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()
print()
show_item("schedules")

# %% [markdown]
# **What to notice.** Both share the warmup ramp. Cosine reaches zero exactly at `total`; inverse-square-root decays slowly and never reaches zero.

# %% [markdown]
# ## Try it
#
# Predict first, then run the worked answer.
#
# **Try it 1 (Step 1).** Use `f = sin`, `fprime = cos`, `x0 = 1`. Predict the central-difference error at `h = 0.1`, given that it scales like `h**2`.

# %%
h = 0.1
cen = (np.sin(1 + h) - np.sin(1 - h)) / (2 * h)
print(f"central estimate {cen:.8f}, exact cos(1) = {np.cos(1):.8f}, error {cen - np.cos(1):.2e}; h**2 = {h * h}")

# %% [markdown]
# **Try it 2 (Step 4).** With logits `z = [0, 0, 0]` and target 0, predict `p` and the cross-entropy gradient.

# %%
p = m3.softmax(np.zeros(3))
print("p =", p, "| gradient p - onehot =", p - np.eye(3)[0])

# %% [markdown]
# **Try it 3 (Step 6).** For `f(x) = 5 * x**2` (curvature 10), predict the largest learning rate that does not diverge. Check `lr` just below and just above it.

# %%
for lr in [0.19, 0.21]:
    x = 1.0
    for _ in range(50):
        x -= lr * 10 * x
    print(f"lr = {lr}: multiplier {1 - 10 * lr:+.2f}, |x| after 50 steps = {abs(x):.3e}")
print("threshold 2 / curvature =", 2 / 10)

# %% [markdown]
# **Try it 4 (Step 7).** Predict which gradients become zero if the target equals the network's output. Check.

# %%
vals, _ = m3.network()
_, grads0 = m3.network(target=vals["output"])
print({k_: float(np.abs(v_).max()) for k_, v_ in grads0.items()}, "-> all zero: no error, nothing to change")
