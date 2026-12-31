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
# # Notebook 00t-8: The backward pass, part 1, with the referee in your hands
#
# Companion to [The Transformer, line by line 8: the backward pass, part 1](../tutorial/00_transformer_line_by_line_8_backward_pass_part_1.md).
# The code under study is `code/09_transformer_numpy_backprop.py` (the hand-written backward pass in NumPy). The helpers
# come from `code/transformer_lbl/part8.py` and the numbers from the shared tiny model in `code/transformer_lbl/common.py`.
# Nothing is copied.
#
# **What you can tinker with**
# - the function, the point and the nudge size `h` of a finite difference
# - `w` and `x` of the three-node graph
# - the token ids fed to the embedding (put a repeated id in, take it out)
# - the gradient arriving from above, `dy`, for the linear layer, and the entry you check by hand
# - the targets and the ignore index of the cross-entropy
# - Adam's learning rate, betas and number of steps
#
# **Run time:** a few seconds on a laptop CPU. No file is written.

# %%
import sys
sys.path.insert(0, "../code/transformer_lbl")
sys.path.insert(0, "../code")

import numpy as np
import matplotlib.pyplot as plt
import torch

import part8
bp = part8.bp                      # code/09_transformer_numpy_backprop.py, imported by file name

np.set_printoptions(precision=4, suppress=True, linewidth=120)
# %matplotlib inline
print("numpy", np.__version__, "| torch", torch.__version__)

# %% [markdown]
# ## 1. A derivative by nudging
#
# The cell computes the forward and the central finite difference of a function at one point, for several nudge sizes.
#
# **Say it aloud:** "f of x plus h, minus f of x minus h, all over two h."
#
# **Predict first:** when `h` gets 10 times smaller, by what factor does each error shrink?

# %%
def f(x):
    return x ** 3                  # <- edit me

X0 = 3.0                           # <- edit me
SLOPE = 3 * X0 ** 2                # the exact slope of x**3; change it if you change f

for h in (1.0, 0.1, 0.01, 0.001):  # <- edit me
    forward = (f(X0 + h) - f(X0)) / h
    central = (f(X0 + h) - f(X0 - h)) / (2 * h)
    print(f"h = {h:<6}  forward {forward:10.6f} (error {forward - SLOPE:9.6f})   central {central:10.6f} (error {central - SLOPE:9.6f})")

# %% [markdown]
# **What to notice.** The forward error shrinks by 10 per step and the central error by 100. The central difference is the
# referee for the rest of the notebook.
# Agreement within a suitable tolerance supports the tested derivative values; it is not a proof. A disagreement
# requires checking the formula, step size, rounding and differentiability.

# %% [markdown]
# ## 2. The chain rule on three nodes
#
# `u = w * x`, `v = u + 1`, `L = v * v`. The cell walks forward, then backward, then asks the referee and PyTorch.
#
# **Say it aloud:** "dee L by dee w equals dee L by dee u times dee u by dee w."
#
# **Predict first:** with `w = 3`, `x = 2`: what are `dL/dw` and `dL/dx`?

# %%
w, x = 3.0, 2.0                    # <- edit me

u = w * x
v = u + 1.0
L = v * v
dv = 2 * v                         # local slope of v*v
du = dv * 1.0                      # local slope of u + 1
dw = du * x                        # local slope of w*x with respect to w
dx = du * w                        # ... and with respect to x
print(f"forward : u = {u}, v = {v}, L = {L}")
print(f"backward: dL/dv = {dv}, dL/du = {du}, dL/dw = {dw}, dL/dx = {dx}")

h = 1e-5
loss = lambda w, x: (w * x + 1.0) ** 2
print(f"referee : dL/dw = {(loss(w + h, x) - loss(w - h, x)) / (2 * h):.6f}, dL/dx = {(loss(w, x + h) - loss(w, x - h)) / (2 * h):.6f}")

wt = torch.tensor(w, requires_grad=True)
xt = torch.tensor(x, requires_grad=True)
((wt * xt + 1) ** 2).backward()
print(f"autograd: dL/dw = {wt.grad.item()}, dL/dx = {xt.grad.item()}")

# %% [markdown]
# **What to notice.** Three methods, one answer. `dL/du` was computed once and used twice: that sharing is what makes a
# backward pass cheap.

# %% [markdown]
# ## 3. The Module contract
#
# Every component keeps `params` and `grads` (same shapes), caches in `forward`, and adds into `grads` in `backward`.
# Each backward call needs its own forward cache. These modules retain only the latest cache; a second forward on the
# same instance can overwrite it. Sharing parameters still requires separate caches per use and accumulated gradients.
#
# **Say it aloud:** "for name, param, grad in f-f dot named-parameters."
#
# **Predict first:** how many parameters does `FeedForward(4, 8)` have?

# %%
D, DFF = 4, 8                      # <- edit me
ff = bp.FeedForward(D, DFF, np.random.default_rng(0))
for name, p, g in ff.named_parameters():
    print(f"{name:<5s} param {str(p.shape):<7s} grad {g.shape}")
print("n_params:", ff.n_params(), "=", D * DFF + DFF + DFF * D + D)

# %% [markdown]
# **What to notice.** `FeedForward` owns no parameter itself; the names come from walking into `w1` and `w2`.

# %% [markdown]
# ## 4. The tiny model's numbers
#
# `part8.tiny()` copies the shared tiny model's embedding table and feed-forward weights into NumPy as 64-bit floats.
#
# **Predict first:** the table has V = 8 rows and D = 4 columns. What is the shape of `E[ids]` for `ids` of shape (1, 3)?

# %%
t = part8.tiny()
E, ids = t["E"], t["ids"]
print("E shape", E.shape, "| ids", ids.tolist(), "| E[ids] shape", E[ids].shape)
print(E)

# %% [markdown]
# ## 5. Embedding: scatter, and why `+=` is wrong
#
# The gradient of row `v` of the table is the sum of the arriving rows over every position whose id is `v`.
#
# **Say it aloud:** "n-p dot add dot at: grads W, ids, dee-out."
#
# **Predict first:** with ids `[6, 7, 6]`, which rows of the gradient are non-zero, and which one is a sum of two rows?

# %%
IDS = np.array([[6, 7, 6]])        # <- edit me (try [[1, 6, 7]]: no repeat, and += becomes right)
dout = part8.upstream((1, 3, 4)) + np.array([1.0, 2.0, 3.0])[None, :, None]

emb = bp.Embedding(8, 4, np.random.default_rng(0))
emb.params["W"][...] = E
emb.forward(IDS)
emb.zero_grad()
emb.backward(dout)
right = emb.grads["W"].copy()

wrong = np.zeros_like(E)
wrong[IDS] += dout                 # the tempting line

referee = part8.nudge_grad(lambda: float((emb.forward(IDS) * dout).sum()), emb.params["W"])
print("dout:\n", dout[0])
print("np.add.at, non-zero rows:\n", right[np.unique(IDS)])
print("+=       , non-zero rows:\n", wrong[np.unique(IDS)])
print(f"np.add.at vs referee: {np.abs(right - referee).max():.1e}   += vs referee: {np.abs(wrong - referee).max():.1e}")

# %% [markdown]
# **What to notice.** With a repeated id, `+=` keeps one occurrence and loses the other, without any error. The referee
# sees it.

# %% [markdown]
# ## 6. Linear: three sums, three lines
#
# `dW = X.T @ dY`, `db = dY.sum(axis=0)`, `dx = dy @ W.T`. The cell runs the tiny linear layer, then computes one entry of
# each gradient with an explicit loop, as in the lesson's derivation.
#
# **Say it aloud:** "dee W a b equals the sum over n of x n a times dee Y n b."
#
# **Predict first:** which index does each of the three sums run over?

# %%
A, B_ = 0, 0                       # <- edit me: the entry dW[A, B_] to compute by hand (A < 4, B_ < 8)
xin = t["x"]                       # (1, 3, 4)
dy = part8.upstream((1, 3, 8))     # <- edit me: any array of this shape

lin = bp.Linear(4, 8, np.random.default_rng(0))
lin.params["W"][...] = t["W1"]
lin.params["b"][...] = t["b1"]
y = lin.forward(xin)
lin.zero_grad()
dxin = lin.backward(dy)

hand_dW = sum(xin[0, n, A] * dy[0, n, B_] for n in range(3))            # sum over tokens
hand_db = sum(dy[0, n, B_] for n in range(3))                           # sum over tokens
hand_dx = sum(dy[0, 0, j] * t["W1"][A, j] for j in range(8))            # sum over output features
print(f"dW[{A},{B_}]  by hand {hand_dW:.6f}   code {lin.grads['W'][A, B_]:.6f}")
print(f"db[{B_}]     by hand {hand_db:.6f}   code {lin.grads['b'][B_]:.6f}")
print(f"dx[0,0,{A}] by hand {hand_dx:.6f}   code {dxin[0, 0, A]:.6f}")

# %% [markdown]
# Now both referees for all three gradients at once.

# %%
loss = lambda: float((lin.forward(xin) * dy).sum())
Wt = torch.tensor(t["W1"], requires_grad=True)
bt = torch.tensor(t["b1"], requires_grad=True)
xt = torch.tensor(xin, requires_grad=True)
((xt @ Wt + bt) * torch.tensor(dy)).sum().backward()
for name, mine, arr, auto in (("dW", lin.grads["W"], lin.params["W"], Wt.grad), ("db", lin.grads["b"], lin.params["b"], bt.grad),
                              ("dx", dxin, xin, xt.grad)):
    print(f"{name}: vs nudging {np.abs(mine - part8.nudge_grad(loss, arr)).max():.1e}   vs autograd {np.abs(mine - auto.numpy()).max():.1e}")

# %% [markdown]
# **What to notice.** The loops are the derivation; the matrix products are the same sums. Agreement with nudging is near
# 1e-12 (the referee's own limit); agreement with autograd is near 1e-17 (the same formula in the same arithmetic).

# %% [markdown]
# ## 7. ReLU and the feed-forward network
#
# ReLU's backward multiplies by the mask. `FeedForward.backward` calls its three parts in reverse order.
# These are distinct instances whose forward caches remain intact until backward finishes.
#
# **Say it aloud:** "w-one dot backward of relu dot backward of w-two dot backward of dee-y."
#
# **Predict first:** a hidden unit is off at every position. What gradient do the weights that feed it receive?

# %%
ff = part8.tiny_ffn(t)
yff = ff.forward(xin)
dyff = part8.upstream((1, 3, 4))   # <- edit me
ff.zero_grad()
dxff = ff.backward(dyff)

mask = ff.relu.mask[0].astype(int)
dead = np.flatnonzero(~ff.relu.mask.reshape(-1, 8).any(axis=0))
print("mask (rows = positions, columns = hidden units):\n", mask)
print("units off everywhere:", dead.tolist())
print("gradient of w1.W, those columns:\n", ff.w1.grads["W"][:, dead])

fig, ax = plt.subplots(1, 2, figsize=(8, 2.2))
ax[0].imshow(mask, cmap="Greys", vmin=0, vmax=1); ax[0].set_title("ReLU mask"); ax[0].set_xlabel("hidden unit"); ax[0].set_ylabel("position")
ax[1].imshow(np.abs(ff.w1.grads["W"]), cmap="Blues"); ax[1].set_title("|d w1.W|"); ax[1].set_xlabel("hidden unit"); ax[1].set_ylabel("input feature")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The white columns of the mask are the zero columns of the gradient: where ReLU is off, nothing flows
# back.

# %% [markdown]
# ## 8. Softmax + cross-entropy: `p - y`, the mean, the ignore index
#
# `ignore_index` excludes positions with that target value. It may be a padding id inside the vocabulary or a sentinel
# outside it. This class computes loss from shifted logits: `s = logits - logits.max(axis=-1, keepdims=True)`,
# then `-s[target] + log(sum(exp(s)))` per row. It keeps softmax probabilities for backward. Taking `-log` of a stored
# probability could give infinity after that probability rounds to zero; the shifted form avoids that failure.
# The finite differences below use moderate logits; the following boundary example compares both loss routes.
#
# **Say it aloud:** "the gradient is p minus one-hot of the target, zero for ignored rows, divided by the number counted."
#
# **Predict first:** if you ignore one of three positions, by what factor do the other two rows of the gradient grow?

# %%
TARGETS = np.array([[6, 7, 2]])    # <- edit me (try [[6, -1, 2]])
IGNORE = -1                        # <- edit me

logits = ff.forward(xin) @ E.T     # (1, 3, 8)
ce = bp.SoftmaxCrossEntropy(ignore_index=IGNORE)
loss_value = ce.forward(logits, TARGETS)
dlogits = ce.backward()
print("p:\n", ce.p)
print("counted:", ce.counted.tolist(), "| n_counted:", ce.n_counted, "| loss:", round(float(loss_value), 4))
print("dlogits:\n", dlogits[0])
print("row sums of dlogits:", dlogits[0].sum(axis=1).round(12))

lt = torch.tensor(logits, requires_grad=True)
tl = torch.nn.functional.cross_entropy(lt.reshape(-1, 8), torch.tensor(TARGETS).reshape(-1), ignore_index=IGNORE)
tl.backward()
print(f"loss vs torch {abs(tl.item() - loss_value):.1e}   dlogits vs autograd {np.abs(dlogits - lt.grad.numpy()).max():.1e}")

# %% [markdown]
# **What to notice.** Each counted row has one negative entry, at its target, and sums to zero. An ignored row is all zeros.

# %%
extreme = np.array([[[0.0, -1000.0]]])
ce_extreme = bp.SoftmaxCrossEntropy()
stable_loss = ce_extreme.forward(extreme, np.array([[1]]))
with np.errstate(divide="ignore"):
    probability_then_log = -np.log(ce_extreme.p[0, 1])
print("probability then log:", probability_then_log)
print("shifted shared loss:", stable_loss)
print("PyTorch loss:", torch.nn.functional.cross_entropy(torch.tensor(extreme).reshape(-1, 2), torch.tensor([1])).item())
print("shared gradient:", ce_extreme.backward().tolist())

# %% [markdown]
# ## 9. Adam, step by step, against `torch.optim.Adam`
#
# The loss is half the **sum** of squared errors, so the arriving gradient is `Y - target`. The next cell prints the
# input, initial weights and bias, and target matrix before updating them.
#
# **Say it aloud:** "m equals beta-one times m, plus one minus beta-one, times g."
#
# **Predict first:** how far does every parameter move on the first step?

# %%
LR, BETAS, EPS, STEPS = 1e-3, (0.9, 0.98), 1e-9, 5       # <- edit me

lin2, xa, target = part8._adam_problem()
print("X:\n", xa, "\ninitial W:\n", lin2.params["W"], "\ninitial b:", lin2.params["b"], "\ntarget:\n", target)
initial_y = lin2.forward(xa)
initial_dy = initial_y - target
print("initial Y:\n", initial_y, "\ninitial dy:\n", initial_dy)
print("initial half sum squared error:", 0.5 * (initial_dy**2).sum(), "| initial dW[0,0]:", (xa.T @ initial_dy)[0, 0])
opt = bp.Adam(lin2, lr=LR, betas=BETAS, eps=EPS)
Wt = torch.tensor(lin2.params["W"].copy(), requires_grad=True)
bt = torch.tensor(lin2.params["b"].copy(), requires_grad=True)
topt = torch.optim.Adam([Wt, bt], lr=LR, betas=BETAS, eps=EPS)
start = lin2.params["W"].copy()
for step in range(1, STEPS + 1):
    ya = lin2.forward(xa)
    lin2.zero_grad()
    lin2.backward(ya - target)
    opt.step()
    topt.zero_grad()
    (0.5 * ((torch.tensor(xa) @ Wt + bt - torch.tensor(target)) ** 2).sum()).backward()
    topt.step()
    gap = np.abs(lin2.params["W"] - Wt.detach().numpy()).max()
    if step == 1:
        print("first step moved W by:\n", start - lin2.params["W"])
    print(f"step {step}: W[0,0] = {lin2.params['W'][0, 0]:.12f}   largest gap to torch {gap:.1e}")

# %% [markdown]
# **What to notice.** On step 1 an entry moves against its gradient by `LR * abs(g) / (abs(g) + EPS)`. This is
# approximately the learning rate when `abs(g)` is much larger than `EPS`; a zero gradient gives no move. The printed
# difference `start - W` has the gradient's sign; the parameter's actual change `W - start` has the opposite sign.
# The NumPy optimizer and PyTorch's agree within rounding at every tested step.

# %% [markdown]
# ## Try it
#
# 1. **A quadratic is easy for the referee.** In section 1 set `f` to `x ** 2` and `SLOPE` to `2 * X0`. Predict the
#    central error, then rerun. The answer cell below runs it.

# %%
g2 = lambda x: x ** 2
for h in (1.0, 0.1):
    print(f"h = {h}: central error {(g2(3.0 + h) - g2(3.0 - h)) / (2 * h) - 6.0:.2e}")
print("zero up to rounding: the central error term needs a third derivative, and x**2 has none")

# %% [markdown]
# 2. **Three occurrences.** Predict row 5 of the embedding gradient for ids `[5, 5, 5]` with arriving rows of ones, for
#    `np.add.at` and for `+=`.

# %%
ids3 = np.array([[5, 5, 5]])
ones = np.ones((1, 3, 4))
good = np.zeros((8, 4)); np.add.at(good, ids3, ones)
bad = np.zeros((8, 4)); bad[ids3] += ones
print("np.add.at row 5:", good[5], "   += row 5:", bad[5])

# %% [markdown]
# 3. **Forget the batch sum.** Replace `db = dY.sum(axis=0)` by `db = dY[0]` and ask the referee.

# %%
dY = dy.reshape(-1, 8)
ref_b = part8.nudge_grad(lambda: float((lin.forward(xin) * dy).sum()), lin.params["b"])
print("right db vs referee:", f"{np.abs(dY.sum(axis=0) - ref_b).max():.1e}", "  wrong db vs referee:", f"{np.abs(dY[0] - ref_b).max():.1e}")

# %% [markdown]
# 4. **Everything ignored.** Predict the loss of this file and of PyTorch when every target is the ignore index.

# %%
allig = np.array([[-1, -1, -1]])
ce2 = bp.SoftmaxCrossEntropy(ignore_index=-1)
print("this file:", ce2.forward(logits, allig), "(n_counted =", ce2.n_counted, ")")
print("PyTorch  :", torch.nn.functional.cross_entropy(torch.tensor(logits).reshape(-1, 8), torch.tensor(allig).reshape(-1), ignore_index=-1).item())

# %% [markdown]
# 5. **The best nudge size.** Predict which `h` gives the referee its smallest error, then run the lesson's experiment.
# The changed loss is `sum(tanh(y) * R)`. Hyperbolic tangent is
# $u=\tanh(y)=(e^y-e^{-y})/(e^y+e^{-y})$, entry by entry. With numerator $a$ and denominator $b$,
# $a'=b$ and $b'=a$, so the ratio rule gives $(a/b)'=(b^2-a^2)/b^2=1-u^2$.
# Thus the arriving gradient at the linear output is `dy = (1 - np.tanh(y)**2) * R`.
# Flatten into token rows, then use `dW = X.T @ dY` as the control. Lesson §8.15 explains the ratio rule.

# %%
sweep = part8.item_hsweep()
hs = [r[0] for r in sweep["table"]]
plt.figure(figsize=(5, 3))
plt.loglog(hs, [r[2] for r in sweep["table"]], "o-", label="largest over 5 seeds")
plt.loglog(hs, [r[1] for r in sweep["table"]], "o--", label="smallest over 5 seeds")
plt.xlabel("nudge size h"); plt.ylabel("|formula - nudge|"); plt.legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Too large an `h` and the `h**2` truncation error shows; too small and rounding takes over. The
# minimum among these tested settings sits at `h = 1e-5`, which is why the lesson's referee uses it. A different
# minimum or overlapping seed ranges would challenge this setup's prediction, not by itself the two-source account.
