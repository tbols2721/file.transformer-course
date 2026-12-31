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
# # Notebook 0: Foundations — data, model, loss, optimizer, with every knob editable
#
# Companion to [Chapter 0: Foundations: what AI, machine learning and deep learning actually are](../tutorial/00_foundations_ai_ml_deep_learning.md).
# The functions come from the chapter's script `code/00_foundations.py` (imported here as `f`). Nothing is copied:
# this notebook feeds those functions numbers you can change, and repeats the first step of each calculation by
# hand so that you can see what the function does.
#
# Every learning system has four parts: **data**, a **model** (a formula with adjustable numbers, the "knobs"), a
# **loss** (one number that says how wrong the model is), and an **optimizer** (a rule that changes the knobs to
# make the loss smaller). The chapter builds them five times. So does this notebook.
#
# **What you can tinker with** (look for `# <- edit me`)
# - one guess `(w, b)` for the line, and its loss added up point by point (§0.2)
# - the learning rate and the number of steps of "fit a line by wiggling the knobs" (§0.2)
# - a tiny text whose next-character counts you can check by eye, and the start character and seed of samples
#   drawn from the chapter's bigram model (§0.3)
# - one neuron's weights, bias and input; two stacked matrices with and without ReLU between them (§0.4)
# - the hidden width, steps, learning rate and noise of the two-moons network (§0.4)
# - the hidden width and steps of a digit reader, and how far the test digits are shifted (§0.5)
# - the polynomial degrees of the overfitting sweep (§0.6)
# - the matrix size of the timing experiment (§0.8)
#
# **Run time:** about 20 seconds on a laptop CPU with 4 threads. No network, no GPU, nothing written to disk.
#
# **Which path runs here.** Sections 0.2, 0.3, 0.4, 0.6 and 0.8 call the chapter's own functions with the chapter's
# own settings, so their numbers are the chapter's numbers. Section 0.5 is different: the chapter trains on MNIST,
# which must be downloaded. This notebook never downloads. It uses the **8 × 8 digit images that ship with
# scikit-learn** as a small stand-in, trained with the chapter's `f.train_mnist` loop, and prints the chapter's
# **recorded MNIST transcript** beside it. The cell says which is which.
#
# **How to read this notebook.** Before each code cell a text cell says what the cell does, gives a *Say it aloud*
# line (the key expression in words you could speak) and a *Predict first* prompt. Write your prediction down, then
# run the cell. After it, *What to notice* points at the result. The statements in *What to notice* describe the
# default values; when you edit a value, the printed numbers are the truth.

# %% [markdown]
# ## 0. Setup: import the chapter's script
#
# The script's file name starts with a digit, so `import 00_foundations` is not legal Python. `load_module` (from
# `nbhelpers.py`, next to this notebook) imports it by file name and hands back the module object.
#
# **Say it aloud:** "`f = load_module('00_foundations.py')` binds `f` to the chapter's module; `f.line_loss` is the
# chapter's loss function."
#
# **Predict first:** the script has one section function per experiment, named `section_...`. The chapter's header
# lists eight `--section` names. How many `section_` functions do you expect?

# %%
import math
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, ".")
from nbhelpers import CODE, load_module

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap

# %matplotlib inline
torch.set_num_threads(4)
np.set_printoptions(precision=3, suppress=True)
T_START = time.perf_counter()
ROOT = CODE.parent

f = load_module("00_foundations.py", "foundations")
sections = [name for name in vars(f) if name.startswith("section_")]
print("chapter script:", os.path.relpath(f.__file__, ROOT))
print(len(sections), "section functions:", sections)

# %% [markdown]
# **What to notice.** Importing ran no experiment: the script only *defines* functions and calls `main()` when it
# is run as a program. We will call the small building-block functions ourselves, one at a time.

# %% [markdown]
# ## 0.2 Learning from data: fit a line
#
# ### Step 1: the data
#
# `f.make_line_data()` returns ten `x` values evenly spaced from 0 to 1 and ten `y` values made by the rule
# `y = 2x + 1` plus a little random noise. We pretend not to know the rule. The **model** is `guess = w * x + b`
# with two knobs: the slope `w` and the offset `b`.
#
# **Say it aloud:** "y is two x plus one, plus noise with standard deviation zero point one."
#
# **Predict first:** at `x = 0` the rule gives 1 and at `x = 1` it gives 3. Will the first and last `y` be exactly
# 1 and 3?

# %%
x, y = f.make_line_data()
print("data x:", np.round(x, 3))
print("data y:", np.round(y, 3))
print("rule without noise:", np.round(2 * x + 1, 3))
print("noise that was added:", np.round(y - (2 * x + 1), 3))

# %% [markdown]
# **What to notice.** The points are near the rule, not on it. Real data always carries noise, and no line can pass
# through all ten points.

# %% [markdown]
# ### Step 2: the loss, added up by hand
#
# The **loss** here is the **mean squared error**: for each point take `guess - truth`, square it, and average the
# squares. Squaring makes every error positive and punishes big errors more.
#
# **Say it aloud:** "the loss is the mean of, guess minus truth, squared."
#
# **Predict first:** with `w = 0` and `b = 0` every guess is 0. The `y` values are between about 1 and 3. Will the
# loss be nearer 0.4, 4 or 40?

# %%
w_try, b_try = 0.0, 0.0                          # <- edit me: one guess for the two knobs

squares = []
for xi, yi in zip(x, y):
    guess = w_try * xi + b_try
    error = guess - yi
    squares.append(error ** 2)
    print(f"x = {xi:.3f}  guess = {guess:6.3f}  truth = {yi:.3f}  error = {error:7.3f}  squared = {error ** 2:.4f}")
by_hand = sum(squares) / len(squares)
print(f"\nmean of the squares: {by_hand:.4f}")
print(f"f.line_loss        : {f.line_loss(w_try, b_try, x, y):.4f}")

# %% [markdown]
# **What to notice.** One number now says how wrong the pair `(w, b)` is. Learning means: change `w` and `b` so
# that this number gets smaller.

# %% [markdown]
# ### Step 3: which way should each knob move? Wiggle it and watch
#
# Add a tiny amount `eps` to one knob and see how much the loss changes. The change divided by `eps` is the
# **slope** of the loss for that knob. A negative slope means: increasing the knob lowers the loss.
#
# **Say it aloud:** "slope equals, loss at w plus epsilon, minus loss at w, all over epsilon."
#
# **Predict first:** at `w = 0, b = 0` the guesses are far too low. Should `w` go up or down? What sign will its
# slope have?

# %%
EPS = 1e-4                                       # <- edit me: the size of the wiggle

base = f.line_loss(w_try, b_try, x, y)
slope_w = (f.line_loss(w_try + EPS, b_try, x, y) - base) / EPS
slope_b = (f.line_loss(w_try, b_try + EPS, x, y) - base) / EPS
print(f"loss here: {base:.6f}")
print(f"loss with w + eps: {f.line_loss(w_try + EPS, b_try, x, y):.6f}  -> slope_w = {slope_w:.3f}")
print(f"loss with b + eps: {f.line_loss(w_try, b_try + EPS, x, y):.6f}  -> slope_b = {slope_b:.3f}")
print("f.nudge_directions :", tuple(round(v, 3) for v in f.nudge_directions(w_try, b_try, x, y, eps=EPS)))

wt = torch.tensor(w_try, dtype=torch.float64, requires_grad=True)
bt = torch.tensor(b_try, dtype=torch.float64, requires_grad=True)
((wt * torch.tensor(x) + bt - torch.tensor(y)) ** 2).mean().backward()
print(f"PyTorch autograd   : ({wt.grad.item():.3f}, {bt.grad.item():.3f})   (exact slopes, no wiggling)")

# %% [markdown]
# **What to notice.** Both slopes are negative, so both knobs should increase. PyTorch's `backward()` gives the
# same two numbers without trying any wiggle: that is all "autograd" automates. The tiny difference in the last
# digit comes from `eps` not being infinitely small.

# %% [markdown]
# ### Step 4: one update by hand, then the whole loop
#
# The **optimizer** rule is `knob = knob - lr * slope`: move each knob against its slope, by a step whose size is
# set by the **learning rate** `lr`. The cell does one update by hand, then lets `f.fit_line_by_wiggling` repeat it.
#
# **Say it aloud:** "w becomes w minus learning rate times slope."
#
# **Predict first:** with `lr = 0.5` and the slopes above, what are `w` and `b` after one step (starting from 0, 0)?
# Does the loss fall on every step?

# %%
LR = 0.5                                         # <- edit me: try 0.1 (slow) and 0.9 (unstable)
STEPS = 30                                       # <- edit me

sw0, sb0 = f.nudge_directions(0.0, 0.0, x, y)
print(f"one step by hand from (0, 0): w = 0 - {LR} * {sw0:.3f} = {-LR * sw0:.3f}   b = 0 - {LR} * {sb0:.3f} = {-LR * sb0:.3f}\n")

w_fit, b_fit, history = f.fit_line_by_wiggling(x, y, steps=STEPS, lr=LR, verbose=False)
trace = []                                       # repeat the loop here so that we can keep every (w, b)
w_now, b_now = 0.0, 0.0
for step in range(STEPS + 1):
    trace.append((w_now, b_now, f.line_loss(w_now, b_now, x, y)))
    sw, sb = f.nudge_directions(w_now, b_now, x, y)
    w_now, b_now = w_now - LR * sw, b_now - LR * sb
for step in [0, 1, 2, 3, 10, STEPS]:
    if step < len(trace):
        print(f"step {step:2d}  w={trace[step][0]:6.3f}  b={trace[step][1]:6.3f}  loss={trace[step][2]:.4f}")
print("the chapter's function gives the same losses:", np.allclose(history, [t[2] for t in trace]))

A = np.stack([x, np.ones_like(x)], axis=1)       # the exact best line, possible only because the model is linear
w_best, b_best = np.linalg.lstsq(A, y, rcond=None)[0]
print(f"exact least-squares answer: w={w_best:.3f}  b={b_best:.3f}  loss={f.line_loss(w_best, b_best, x, y):.4f}")
w300, b300, h300 = f.fit_line_by_wiggling(x, y, steps=300, lr=LR, verbose=False)
print(f"keep going to step 300    : w={w300:.3f}  b={b300:.3f}  loss={h300[-1]:.4f}")
w_t, b_t, loss_t = f.fit_line_torch(x, y, steps=STEPS, lr=LR)
print(f"PyTorch autograd, {STEPS} steps: w={w_t:.3f}  b={b_t:.3f}  loss={loss_t:.4f}")

fig, axs = plt.subplots(1, 3, figsize=(13, 3.5))
axs[0].semilogy(history, "o-", ms=3); axs[0].axhline(f.line_loss(w_best, b_best, x, y), color="gray", ls="--", label="best possible line")
axs[0].set_xlabel("step"); axs[0].set_ylabel("loss (log scale)"); axs[0].set_title("the loss falls", fontsize=9); axs[0].legend(fontsize=8)
axs[1].scatter(x, y, color="k", zorder=3, label="data")
for step, color in [(0, "tab:gray"), (1, "tab:orange"), (3, "tab:green"), (STEPS, "tab:red")]:
    axs[1].plot(x, trace[step][0] * x + trace[step][1], color=color, label=f"step {step}")
axs[1].set_xlabel("x"); axs[1].set_ylabel("y"); axs[1].set_title("the line at four moments", fontsize=9); axs[1].legend(fontsize=8)
ws, bs = np.linspace(-0.5, 3.5, 80), np.linspace(-0.5, 3.0, 80)
surface = np.array([[f.line_loss(wv, bv, x, y) for wv in ws] for bv in bs])
axs[2].contour(ws, bs, np.log10(surface), levels=12, cmap="viridis")
axs[2].plot([t[0] for t in trace], [t[1] for t in trace], "o-", color="tab:red", ms=3, label="path of (w, b)")
axs[2].scatter([w_best], [b_best], marker="*", s=150, color="k", zorder=3, label="best line")
axs[2].set_xlabel("w"); axs[2].set_ylabel("b"); axs[2].set_title("the loss as a landscape; the path goes downhill", fontsize=9); axs[2].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** With the default `lr = 0.5` the first step is large and `b` overshoots (it jumps past its
# final value and comes back): you can see the zig-zag at the start of the red path. After that the loss falls more
# and more slowly, because near the bottom the ground is flat and the slopes are small. After 300 steps the loop
# reaches the exact least-squares answer. It is not `w = 2, b = 1`: the noise moved the points, and the best line
# for *these* ten points is slightly different. These printed lines are the ones in the chapter's §0.2 log.

# %% [markdown]
# ## 0.3 Self-supervision: a language model made of counts
#
# ### Step 1: a text small enough to count by eye
#
# A **bigram model** predicts the next character from the current one. Training it means counting: for every pair
# of neighbouring characters, add one to the cell (current, next). Nobody labels anything; the text supplies both
# the question and the answer. That is **self-supervision**.
#
# **Say it aloud:** "`zip(text, text[1:])` pairs every character with the one after it."
#
# **Predict first:** in `"banana band"`, what follows `a`, and how often? What follows `b`?

# %%
TINY = "banana band"                             # <- edit me
LOOK = "a"                                       # <- edit me: a character of TINY

pairs = list(zip(TINY, TINY[1:]))
print("pairs:", " ".join(f"{a}{b}" for a, b in pairs), f"  ({len(pairs)} pairs from {len(TINY)} characters)")
followers = [b for a, b in pairs if a == LOOK]
for ch in sorted(set(followers)):
    print(f"after {LOOK!r}: {ch!r} {followers.count(ch)} of {len(followers)} times")

chars_t, idx_t, probs_t = f.train_bigram(TINY)
V = len(chars_t)
print("\nvocabulary:", chars_t, " V =", V)
print(f"f.train_bigram adds 1 to every cell before dividing, so nothing is impossible:")
for ch in chars_t:
    count = followers.count(ch)
    print(f"  P({ch!r} after {LOOK!r}) = ({count} + 1) / ({len(followers)} + {V}) = {(count + 1) / (len(followers) + V):.3f}"
          f"   function: {probs_t[idx_t[LOOK], idx_t[ch]]:.3f}")

# %% [markdown]
# **What to notice.** The whole "model" is a table of counts turned into probabilities, one row per current
# character. Each row sums to 1. The `+ 1` gives a small probability to pairs that never occurred.

# %% [markdown]
# ### Step 2: the chapter's corpus
#
# Now the same function on the chapter's text: the paper *Attention Is All You Need*, lower-cased, keeping letters,
# space, full stop and comma. The first 90 % is for counting; the last 10 % is **held out** to test on.
#
# **Say it aloud:** "bits per character is the average of minus log base two of the probability the model gave to
# the character that actually came next."
#
# **Predict first:** after `q`, which character is most likely? A model that knows nothing gives each of the 29
# symbols the same chance; how many bits per character is that (`log2(29)`)? Will the bigram model need more or
# fewer?

# %%
START_CHAR = "t"                                 # <- edit me: the character samples start from
SAMPLE_SEED = 0                                  # <- edit me

text = f.load_corpus()
split = int(0.9 * len(text))
train_text, held_text = text[:split], text[split:]
chars, idx, probs = f.train_bigram(train_text)
print(f"corpus: {len(text):,} characters, vocabulary of {len(chars)} symbols: {''.join(chars)!r}")
print(f"training pairs: {len(train_text) - 1:,}; e.g. " + ", ".join(f"{a!r}->{b!r}" for a, b in zip(train_text[:6], train_text[1:7])))
for c in ["t", "q", " "]:
    top = np.argsort(-probs[idx[c]])[:5]
    print(f"after {c!r}: " + "  ".join(f"{chars[j]!r} {probs[idx[c], j]:.2f}" for j in top))
print("sample from the bigram model:", f.sample_bigram(chars, idx, probs, start=START_CHAR, n=70, seed=SAMPLE_SEED))
uniform = np.full_like(probs, 1.0 / len(chars))
print("sample from a uniform model:", f.sample_bigram(chars, idx, uniform, start=START_CHAR, n=70, seed=SAMPLE_SEED))
print(f"held-out bits/char: uniform {math.log2(len(chars)):.2f}   bigram {f.bits_per_char(held_text, idx, probs):.2f}")

fig, ax = plt.subplots(figsize=(7, 6))
image = ax.imshow(probs, cmap="Blues")
tick_names = ["sp" if ch == " " else ch for ch in chars]      # "sp" stands for the space character
ax.set_xticks(range(len(chars))); ax.set_xticklabels(tick_names, fontsize=8)
ax.set_yticks(range(len(chars))); ax.set_yticklabels(tick_names, fontsize=8)
ax.set_xlabel("next character"); ax.set_ylabel("current character")
ax.set_title("the whole bigram model: P(next | current), one row per current character", fontsize=9)
fig.colorbar(image, ax=ax, shrink=0.8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The table learned regularities of English spelling from one document: find the dark cell in
# row `q`. The samples have plausible pairs and no meaning, because one character of context cannot make words. On
# text the counts never saw, the bigram model is less surprised than the uniform model (fewer bits per character).
# These lines are the chapter's §0.3 output. From this table to GPT: replace the table by a neural network, give it
# more context, train on more text. The task stays the same.

# %% [markdown]
# ## 0.4 What a neural network is
#
# ### One neuron
#
# A **neuron** multiplies each input by a weight, adds the products and a bias (the **weighted sum** `z`), then
# applies a **nonlinearity**. **ReLU** is the simplest: negative numbers become 0, others stay.
#
# **Say it aloud:** "z equals w one x one plus w two x two plus b; the output is the larger of z and zero."
#
# **Predict first:** weights `(0.5, 1.5)`, bias `0.25`. For the input `(2, 1)`: `z`? For `(2, -1)`: `z`, and the
# output?

# %%
weights = [0.5, 1.5]                             # <- edit me
bias = 0.25                                      # <- edit me
inputs = [[2.0, 1.0], [2.0, -1.0]]               # <- edit me

for xin in inputs:
    z = weights[0] * xin[0] + weights[1] * xin[1] + bias
    print(f"x={xin}  z = {weights[0]:g}*{xin[0]:g} + {weights[1]:g}*{xin[1]:g} + {bias:g} = {z:g}   ReLU(z) = {max(z, 0.0):g}")
print("\nthe chapter's script prints:")
f.section_stack()

# %% [markdown]
# **What to notice.** The neuron "fires" for the first input and is silent for the second. Its weights decide which
# side of a line counts as "on". The script's second block is the next step.

# %% [markdown]
# ### Why the nonlinearity matters: two linear layers are one linear layer
#
# A layer without a nonlinearity is a matrix multiplication. Doing `A` and then `B` is the same as doing the single
# matrix `C = B @ A`. So stacking linear layers gains nothing. With ReLU between them, no single matrix can do the
# same job. A quick test: every linear map `g` satisfies `g(-x) = -g(x)`.
#
# **Say it aloud:** "B at A at x equals C at x, where C is B at A."
#
# **Predict first:** with ReLU between the layers, will `f(-x)` equal `-f(x)`?

# %%
A_mat = np.array([[1.0, 2.0], [0.0, 1.0]])       # <- edit me: layer 1
B_mat = np.array([[2.0, 0.0], [1.0, -1.0]])      # <- edit me: layer 2
x_vec = np.array([1.0, 1.0])                     # <- edit me

C_mat = B_mat @ A_mat
print("A @ x       =", (A_mat @ x_vec).tolist())
print("B @ (A @ x) =", (B_mat @ (A_mat @ x_vec)).tolist())
print("C = B @ A   =", C_mat.tolist(), "  C @ x =", (C_mat @ x_vec).tolist())


def two_layers_with_relu(v):
    return B_mat @ np.maximum(A_mat @ v, 0.0)


print("with ReLU between: f(x) =", two_layers_with_relu(x_vec).tolist(), "  f(-x) =", two_layers_with_relu(-x_vec).tolist(),
      "  -f(x) =", (0.0 - two_layers_with_relu(x_vec)).tolist())
print("f(-x) equals -f(x)?", np.allclose(two_layers_with_relu(-x_vec), -two_layers_with_relu(x_vec)))

# %% [markdown]
# **What to notice.** Without ReLU the two layers collapse into `C`. With ReLU, `f(-x)` is not `-f(x)`, so `f` is
# not any single matrix. The nonlinearity is what lets depth add something.

# %% [markdown]
# ### Build it: a two-layer network on two moons
#
# The data: two interleaved half-circles, class 0 and class 1. A straight line cannot separate them. The network is
# `2 → hidden → 2` with ReLU, written in NumPy with a hand-written backward pass (`f.mlp_forward`,
# `f.mlp_backward`). The cell trains a linear model and the network, and draws what each predicts over the plane.
#
# **Say it aloud:** "forward pass: inputs to probabilities. Backward pass: the slope of the loss for every knob.
# Update: every knob minus learning rate times its slope."
#
# **Predict first:** the linear model's test accuracy: nearer 0.5, 0.87 or 0.99? And the network's after 2,000
# steps? How many knobs does a `2 → 16 → 2` network have?

# %%
HIDDEN = 16                                      # <- edit me: try 2 and 64
MOON_STEPS = 2000                                # <- edit me
MOON_LR = 0.5                                    # <- edit me
NOISE = 0.15                                     # <- edit me: how blurred the moons are

X, labels = f.make_moons(n=400, noise=NOISE)
X_test, labels_test = f.make_moons(n=400, noise=NOISE, seed=1)

W_lin, b_lin = f.train_linear_numpy(X, labels, steps=MOON_STEPS, lr=MOON_LR)
lin_train = float(((X @ W_lin + b_lin).argmax(1) == labels).mean())
lin_test = float(((X_test @ W_lin + b_lin).argmax(1) == labels_test).mean())
print(f"linear model (no hidden layer): train acc {lin_train:.3f}  test acc {lin_test:.3f}")

snap_steps = (0, 20, 200, MOON_STEPS)
params, snaps = f.train_mlp_numpy(X, labels, hidden=HIDDEN, steps=MOON_STEPS, lr=MOON_LR, snapshots=snap_steps)
for s in snap_steps:
    q = snaps[s]
    print(f"MLP 2->{HIDDEN}->2 step {s:4d}: loss {f.mlp_loss(q, X, labels):.4f}  train acc {f.mlp_accuracy(q, X, labels):.3f}"
          f"  test acc {f.mlp_accuracy(q, X_test, labels_test):.3f}")
n_params = sum(v.size for v in params.values())
print(f"MLP parameters: {n_params} = W1 (2*{HIDDEN}) + b1 ({HIDDEN}) + W2 ({HIDDEN}*2) + b2 (2) = {2 * HIDDEN + HIDDEN + HIDDEN * 2 + 2}")
worst = f.finite_difference_check(f.init_mlp(16, seed=3), X[:50], labels[:50])
print(f"backward pass vs wiggle-each-knob slopes, max difference: {worst:.2e}")

gx, gy = np.meshgrid(np.linspace(-1.6, 2.6, 200), np.linspace(-1.3, 1.8, 200))
grid_points = np.stack([gx.ravel(), gy.ravel()], axis=1)
panels = [(f"linear model (test acc {lin_test:.2f})", (grid_points @ W_lin + b_lin).argmax(1))]
for s in (0, 20, MOON_STEPS):
    panels.append((f"MLP, step {s} (test acc {f.mlp_accuracy(snaps[s], X_test, labels_test):.2f})",
                   f.mlp_forward(snaps[s], grid_points)[0].argmax(1)))
fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
for ax, (title, prediction) in zip(axs, panels):
    ax.contourf(gx, gy, prediction.reshape(gx.shape), levels=[-0.5, 0.5, 1.5], cmap=ListedColormap(["#cfe0f3", "#f7d9c9"]))
    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap=ListedColormap(["#1f5fa8", "#c4501b"]), s=8)
    ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Where the two background colours meet is the **decision boundary**. The linear model can only
# draw a straight one. The network starts with a random boundary, is nearly straight after 20 steps, and wraps
# around the moons by the end. The hand-written backward pass agrees with "wiggle each knob" to about ten decimal
# places, which is how you check a backward pass. With the default settings these are the chapter's §0.4 numbers.

# %% [markdown]
# ### The same network in PyTorch
#
# `nn.Sequential(...)` builds the model, `cross_entropy` is the loss, `loss.backward()` computes every slope, and
# `opt.step()` nudges every knob. These four lines are the skeleton of every training script in the book.
#
# **Say it aloud:** "forward and loss; zero the old slopes; backward; step."
#
# **Predict first:** will the PyTorch network reach exactly the same accuracy as the NumPy one?

# %%
torch.manual_seed(0)
Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(labels)
model = torch.nn.Sequential(torch.nn.Linear(2, 16), torch.nn.ReLU(), torch.nn.Linear(16, 2))   # 2 -> 16 -> 2
opt = torch.optim.SGD(model.parameters(), lr=0.5)
torch_losses = []
for step in range(MOON_STEPS):
    loss = torch.nn.functional.cross_entropy(model(Xt), yt)      # forward pass + loss
    opt.zero_grad()                                              # clear old slopes
    loss.backward()                                              # backward pass (autograd)
    opt.step()                                                   # nudge every knob
    torch_losses.append(loss.item())
with torch.no_grad():
    acc = (model(torch.tensor(X_test, dtype=torch.float32)).argmax(1) == torch.tensor(labels_test)).float().mean()
print(f"PyTorch MLP after {MOON_STEPS} steps: loss {torch_losses[-1]:.4f}  test acc {acc.item():.3f}")
print("knobs:", sum(p.numel() for p in model.parameters()))

# %% [markdown]
# **What to notice.** Close to the NumPy result, not identical: the two start from different random weights. The
# same number of knobs, the same loop, far fewer lines.

# %% [markdown]
# ## 0.5 A digit reader on your CPU
#
# The chapter trains a `784 → 256 → 10` network on MNIST (70,000 images of 28 × 28 pixels). That dataset must be
# downloaded, and a notebook must run offline. So this cell uses the **1,797 images of 8 × 8 pixels that ship with
# scikit-learn** and the chapter's own training loop `f.train_mnist` and scorer `f.evaluate`. A `64 → hidden → 10`
# network replaces the chapter's `784 → 256 → 10`. The mechanism is the same; the numbers are not MNIST numbers.
#
# **Say it aloud:** "each image is flattened to a row of 64 numbers between 0 and 1; the network outputs ten
# scores, one per digit."
#
# **Predict first:** ten digits, about equally common. What accuracy does "always guess one digit" get? Guess the
# test accuracy of the network after a few hundred steps of 64 images.

# %%
DIGIT_HIDDEN = 64                                # <- edit me
DIGIT_STEPS = 600                                # <- edit me: SGD steps of 64 images
DIGIT_SEED = 0                                   # <- edit me

from sklearn.datasets import load_digits

digits = load_digits()
images = torch.tensor(digits.data, dtype=torch.float32) / 16.0        # (1797, 64), values 0..1
targets = torch.tensor(digits.target)
order = torch.randperm(len(images), generator=torch.Generator().manual_seed(123))
train_ids, test_ids = order[:1300], order[1300:]
Xtr, ytr, Xte, yte = images[train_ids], targets[train_ids], images[test_ids], targets[test_ids]
print("path: scikit-learn's bundled 8x8 digits (offline stand-in for MNIST)")
print(f"train {tuple(Xtr.shape)}  test {tuple(Xte.shape)}")
counts = torch.bincount(ytr, minlength=10)
print("training images per digit:", counts.tolist())
majority = int(counts.argmax())
print(f"baseline 'always guess {majority}': test acc {float((yte == majority).float().mean()):.4f}")

torch.manual_seed(DIGIT_SEED)
linear = torch.nn.Linear(64, 10)
f.train_mnist(linear, Xtr, ytr, steps=DIGIT_STEPS, seed=DIGIT_SEED)
print(f"linear model (64 -> 10, {sum(p.numel() for p in linear.parameters()):,} params): test acc {f.evaluate(linear, Xte, yte)[0]:.4f}")

torch.manual_seed(DIGIT_SEED)
reader = torch.nn.Sequential(torch.nn.Linear(64, DIGIT_HIDDEN), torch.nn.ReLU(), torch.nn.Linear(DIGIT_HIDDEN, 10))
losses = f.train_mnist(reader, Xtr, ytr, steps=DIGIT_STEPS, seed=DIGIT_SEED)
for step in [0, 100, 300, DIGIT_STEPS - 1]:
    if step < len(losses):
        print(f"  step {step:4d}  batch loss {losses[step]:.3f}")
train_acc, _ = f.evaluate(reader, Xtr, ytr)
test_acc, predictions = f.evaluate(reader, Xte, yte)
wrong = (predictions != yte).nonzero().flatten()
print(f"MLP ({sum(p.numel() for p in reader.parameters()):,} params), {DIGIT_STEPS} steps of 64 images:"
      f" train acc {train_acc:.4f}  test acc {test_acc:.4f}  -> {len(wrong)} of {len(yte)} test images wrong")

fig, axs = plt.subplots(2, 8, figsize=(12, 4.2))
for ax, i in zip(axs[0], range(8)):
    ax.imshow(Xte[i].reshape(8, 8), cmap="gray_r"); ax.set_title(f"true {int(yte[i])}, guess {int(predictions[i])}", fontsize=8); ax.axis("off")
for ax in axs[1]:
    ax.axis("off")
for ax, i in zip(axs[1], wrong[:8].tolist()):
    ax.imshow(Xte[i].reshape(8, 8), cmap="gray_r"); ax.set_title(f"true {int(yte[i])}, guess {int(predictions[i])}", fontsize=8, color="tab:red")
fig.suptitle("top: the first eight test digits; bottom: test digits the network got wrong", fontsize=9)
plt.tight_layout(h_pad=2.0); plt.show()

# %% [markdown]
# **What to notice.** The baseline is about one in ten. A linear model already does far better, and the network a
# little better still, on images it never saw during training. Nobody told it what a "7" looks like; it was given
# examples and a loss. Look at the bottom row: are those mistakes ones a person might make?
#
# ### What the accuracy number does not mean: shift the test digits
#
# The network was trained on centred digits. The cell moves every test image to the right by a few pixels (filling
# with blank pixels) and scores again. Then it prints the chapter's recorded MNIST run, which contains the same
# test at MNIST's scale.
#
# **Predict first:** a person reads a digit just as well when it is moved one pixel to the right. Will the network?

# %%
SHIFTS = [0, 1, 2]                               # <- edit me: pixels to the right (the images are 8 wide)

shift_accuracy = []
for shift in SHIFTS:
    pictures = Xte.reshape(-1, 8, 8)
    moved = torch.zeros_like(pictures)
    moved[:, :, shift:] = pictures[:, :, :8 - shift]
    accuracy, _ = f.evaluate(reader, moved.reshape(-1, 64), yte)
    shift_accuracy.append(accuracy)
    print(f"test digits shifted right {shift} px: test acc {accuracy:.4f}")
inverted_accuracy, _ = f.evaluate(reader, 1.0 - Xte, yte)
print(f"test digits with dark and light swapped: test acc {inverted_accuracy:.4f}")

recorded = ROOT / "runs" / "00" / "mnist.txt"
if recorded.exists():
    print("\nrecorded transcript of the chapter's MNIST run (read from runs/00/mnist.txt, not rerun):")
    print(recorded.read_text().rstrip())
else:
    print("\n(the recorded MNIST transcript runs/00/mnist.txt is not on this machine; see the chapter's section 0.5)")

# %% [markdown]
# **What to notice.** A shift that a person would not notice costs the network much of its accuracy, and swapping
# dark and light destroys it. The test accuracy measured one thing: performance on images *like the training
# images*. The recorded MNIST transcript shows the same pattern at full scale. A fully connected network has no
# built-in idea that a shifted digit is the same digit; convolutional networks (Chapter 5) add that idea.

# %% [markdown]
# ## 0.6 Generalization: knowing versus memorizing
#
# Ten noisy points from the rule `y = sin(pi x)`. We fit polynomials of growing **degree**: a degree-`d` polynomial
# has `d + 1` knobs. The **training error** is measured on the ten points; the **test error** on 1,000 fresh points
# from the same rule.
#
# **Say it aloud:** "more knobs always lower the training error; they lower the test error only up to a point."
#
# **Predict first:** a degree-9 polynomial has ten knobs and there are ten points. What is its training error? Is
# its test error small?

# %%
DEGREES = [0, 1, 2, 3, 5, 7, 9, 15]              # <- edit me
SHOW = [1, 3, 9]                                 # <- edit me: three degrees to draw

x_train, y_train = f.make_curve_data(10, seed=0)
x_fresh, y_fresh = f.make_curve_data(1000, seed=1)
print("degree  knobs  train MSE   test MSE")
rows = []
for d in DEGREES:
    coef = f.poly_fit(x_train, y_train, d)
    rows.append((d, f.poly_mse(coef, x_train, y_train), f.poly_mse(coef, x_fresh, y_fresh)))
    print(f"{d:6d}  {d + 1:5d}  {rows[-1][1]:9.4f}  {rows[-1][2]:9.4f}")
print(f"noise floor (variance of the noise that was added): {0.2 ** 2:.4f}")
best_row = min(rows, key=lambda r: r[2])
print(f"lowest test error: degree {best_row[0]} ({best_row[2]:.4f})")

grid = np.linspace(-1, 1, 400)
fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
for ax, d in zip(axs[:3], SHOW):
    coef = f.poly_fit(x_train, y_train, d)
    ax.plot(grid, np.sin(math.pi * grid), color="#999999", ls="--", label="true rule")
    ax.plot(grid, np.vander(grid, d + 1) @ coef, color="#c4501b", lw=2, label=f"degree {d} fit")
    ax.scatter(x_train, y_train, color="#1f5fa8", zorder=3, label="10 training points")
    ax.set_ylim(-2, 2); ax.legend(fontsize=7, loc="lower right")
    ax.set_title(f"degree {d}: train {f.poly_mse(coef, x_train, y_train):.3f}, test {f.poly_mse(coef, x_fresh, y_fresh):.3f}", fontsize=9)
floor = 1e-4
axs[3].plot([r[0] for r in rows], [max(r[1], floor) for r in rows], "o-", color="#1f5fa8", label="train MSE (bottom edge = 0)")
axs[3].plot([r[0] for r in rows], [r[2] for r in rows], "s-", color="#c4501b", label="test MSE")
axs[3].axhline(0.04, color="#999999", ls=":", label="noise floor")
axs[3].set_yscale("log"); axs[3].set_ylim(floor * 0.8, 200); axs[3].set_xlabel("polynomial degree (knobs - 1)")
axs[3].set_title("error versus capacity", fontsize=9); axs[3].legend(fontsize=7)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Training error only ever falls as knobs are added, and reaches zero when there are as many
# knobs as points. Test error falls, then explodes: the high-degree curve passes through every training point and
# swings wildly between them. It has **memorized** the ten points and learned nothing about the rule. That is
# **overfitting**, and it is why every number in the book is reported on held-out data. These are the chapter's
# §0.6 numbers.

# %% [markdown]
# ## 0.8 Compute: the matrix multiply is the atom
#
# Multiplying two `n × n` matrices takes `n³` multiplications and about as many additions: `2 n³` floating-point
# operations (**FLOPs**). The cell times it twice: with three nested Python loops, and with NumPy's `@`, which calls
# an optimized library. **Timings change from run to run and from machine to machine**; the sizes of the numbers
# are what matter.
#
# **Say it aloud:** "two n cubed FLOPs, divided by the seconds it took, gives FLOPs per second."
#
# **Predict first:** how many times faster will NumPy be than the Python loops: 10, 100, or more than 1,000?

# %%
N_PYTHON = 64                                    # <- edit me: size for the slow Python loops (keep it small)
N_NUMPY = [256, 512, 1024]                       # <- edit me: sizes for NumPy

seconds_py, gflops_py, _ = f.python_loop_matmul(N_PYTHON)
print(f"pure-Python triple loop  n={N_PYTHON:4d}: FLOPs {2 * N_PYTHON ** 3:.3e}  {seconds_py * 1e3:8.1f} ms  {gflops_py:8.3f} GFLOP/s")
numpy_rates = []
for n in N_NUMPY:
    seconds_np, gflops_np = f.time_matmul(n)
    numpy_rates.append(gflops_np)
    print(f"NumPy float32            n={n:4d}: FLOPs {2 * n ** 3:.3e}  {seconds_np * 1e3:8.1f} ms  {gflops_np:8.1f} GFLOP/s")
print(f"speed ratio, best NumPy rate / Python rate: about {max(numpy_rates) / gflops_py:,.0f} times")

forward_flops = 2 * (784 * 256 + 256 * 10)       # one multiply and one add per weight, per image
mnist_params = 784 * 256 + 256 + 256 * 10 + 10
per_epoch = 3 * forward_flops * 60000            # backward costs about twice the forward pass
print(f"\nthe chapter's MNIST MLP: {mnist_params:,} parameters, forward pass {forward_flops:,} FLOPs per image")
print(f"one training epoch ~ 3 x forward x 60,000 images = {per_epoch:.2e} FLOPs")
print(f"GPT-3's training compute (3.14e23 FLOPs, from its paper) / one MNIST epoch = {3.14e23 / per_epoch:.1e}")

# %% [markdown]
# **What to notice.** The same processor, the same arithmetic, and a speed difference of thousands of times: the
# optimized library uses vector instructions and several threads. Never write numerical inner loops in plain
# Python. The last three lines are exact arithmetic (they do not depend on timing) and match the chapter's §0.8.

# %% [markdown]
# ## Try it
#
# Four exercises. For each: predict, then run the answer cell (and then change it).
#
# 1. **Learning rate.** Fit the line for 30 steps with learning rates 0.05, 0.5, 0.8 and 0.9. Predict which is
#    slowest and whether any of them makes the loss *grow*.
# 2. **Width.** Train the two-moons network with hidden widths 1, 2, 4 and 16. Predict the smallest width that
#    beats the linear model clearly.
# 3. **More data.** Train the digit reader on 50, 200 and 1,300 images, the same number of steps each. Predict how
#    the test accuracy and the train accuracy move.
# 4. **More points against overfitting.** Fit the degree-9 polynomial to 10, 30 and 100 training points. Predict
#    what happens to its test error.

# %% [markdown]
# **Answer 1.** A small rate crawls. A large rate overshoots on every step; past a threshold each overshoot is
# bigger than the last and the loss grows without limit.

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.2))
for lr in [0.05, 0.5, 0.8, 0.9]:
    _, _, run = f.fit_line_by_wiggling(x, y, steps=30, lr=lr, verbose=False)
    rises = sum(later > earlier for earlier, later in zip(run, run[1:]))
    print(f"lr {lr:<4}: loss after 30 steps {run[-1]:.4g}   steps on which the loss rose: {rises}")
    ax.semilogy(run, label=f"lr = {lr}")
ax.set_xlabel("step"); ax.set_ylabel("loss (log scale)"); ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **Answer 2.** Each hidden neuron contributes one "fold" to the boundary, so a few are enough to bend around the
# moons. Very narrow networks are fragile as well as weak: the cell prints, for each width, how many hidden
# neurons are **active** (output above 0) on at least one training point. A neuron that is never active passes no
# signal and receives no slope, so it can never recover; if that happens to the only neuron, the network can do no
# better than always guessing one class.

# %%
print(f"linear model: test acc {lin_test:.3f}")
for width in [1, 2, 4, 16]:
    p_w, _ = f.train_mlp_numpy(X, labels, hidden=width, steps=2000, lr=0.5)
    _, (_, z1, _) = f.mlp_forward(p_w, X)                         # z1: the hidden weighted sums, shape (400, width)
    alive = int((z1 > 0).any(axis=0).sum())
    print(f"hidden width {width:>2}: {sum(v.size for v in p_w.values()):>3} knobs  train acc {f.mlp_accuracy(p_w, X, labels):.3f}"
          f"  test acc {f.mlp_accuracy(p_w, X_test, labels_test):.3f}  hidden neurons ever active: {alive} of {width}")

# %% [markdown]
# **Answer 3.** With few images the network fits them perfectly (train accuracy 1) and does worse on unseen ones:
# it memorizes. More images close the gap. This is the chapter's 🔬 experiment in miniature, on the stand-in
# digits; the chapter's MNIST version is in its `datasize` section.

# %%
for size in [50, 200, 1300]:
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 10))
    f.train_mnist(net, Xtr[:size], ytr[:size], steps=600, seed=0)
    print(f"{size:>5} training images: train acc {f.evaluate(net, Xtr[:size], ytr[:size])[0]:.4f}"
          f"  test acc {f.evaluate(net, Xte, yte)[0]:.4f}")

# %% [markdown]
# **Answer 4.** The same ten knobs, more points to pin them down: the wild swings between points disappear.
# Overfitting is about the *ratio* of knobs to data, not about the number of knobs alone.

# %%
for count in [10, 30, 100]:
    xs, ys = f.make_curve_data(count, seed=0)
    coef = f.poly_fit(xs, ys, 9)
    print(f"{count:>4} training points, degree 9: train MSE {f.poly_mse(coef, xs, ys):.4f}   test MSE {f.poly_mse(coef, x_fresh, y_fresh):.4f}")
print(f"\ntotal run time: {time.perf_counter() - T_START:.1f} s")
