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
# # Prereq NN09 workbench: trainable deep dense networks
#
# Companion to [chapter NN09](../../prereq/research/neural_networks/09_trainable_deep_dense_networks.md). It follows the chapter's order: shapes and the forward pass, the loss and `dO`, the reverse pass with an audit, the signal and the gradient at every bank, slopes and saturation, three optimizers by hand, the curvature limit, a learning-rate sweep, Adam's bias correction, continuation, batch bookkeeping, selection, and the repair ladder.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the weight scale, the activation, the step size, the optimizer, the seed.
#
# **Run time:** well under a minute on a CPU. The notebook uses the standard library, NumPy and Matplotlib. It writes only into a temporary folder. The training runs here are practice runs; they are separate from the chapter's recorded 25-run study.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries and loads the chapter's figure script by its file path. That script also holds the small network used everywhere below: `grid_task` (the 625 points and their three classes), `start_vector` (flat starting parameters), `run_network` (loss, flat gradient, accuracy and per-bank diagnostics) and `train_curve`.
#
# **Say it aloud:** "The network has widths two, then ten times sixteen, then three."
#
# **Predict first:** how many parameters does that network have? Use `(n_in + 1) * n_out` for each bank.

# %%
import importlib.util
import math
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fNN09.py"
spec = importlib.util.spec_from_file_location("fNN09", script)
net = importlib.util.module_from_spec(spec)
spec.loader.exec_module(net)

figure_folder = Path(tempfile.mkdtemp(prefix="pqNN09_"))
figure_paths = {p.name: p for p in net.make(figure_folder)}
# %matplotlib inline


def show(name):
    """Display one of the chapter's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


X, y = net.grid_task()
print(len(figure_paths), "figures drawn")
print("rows:", X.shape[0], " class counts:", np.bincount(y).tolist())
print("parameters:", net.start_vector("xavier", 0).size)

# %% [markdown]
# **What to notice.** 2547 parameters: `3*16 = 48` for bank 1, nine banks of `17*16 = 272`, and `17*3 = 51` for the output bank. The class counts 49, 148, 428 are the chapter's. `%matplotlib inline` comes after `make` because `make` switches Matplotlib to a file-only mode.

# %% [markdown]
# ## Step 1: shapes and the parameter count
#
# The cell counts the parameters of any list of widths and runs one forward pass, printing every shape.
#
# **Say it aloud:** "Z sub l equals H sub l minus one times W sub l plus b sub l; the output bank is linear."
#
# **Predict first:** for widths 3, 4, 2, 3 and five rows, what are the shapes of `Z1`, `Z2` and `O`, and what is the parameter count?

# %%
widths = [3, 4, 2, 3]            # <- edit me
B = 5                            # <- edit me

total = sum((n_in + 1) * n_out for n_in, n_out in zip(widths[:-1], widths[1:]))
print("parameters:", total)

rng = np.random.default_rng(0)
H = rng.standard_normal((B, widths[0]))
print("H0:", H.shape)
for layer, (n_in, n_out) in enumerate(zip(widths[:-1], widths[1:]), start=1):
    W, b = rng.standard_normal((n_in, n_out)), np.zeros(n_out)
    Z = H @ W + b
    last = layer == len(widths) - 1
    H = Z if last else np.maximum(Z, 0.0)
    print(("O " if last else f"Z{layer}") + ":", Z.shape)

# %% [markdown]
# **What to notice.** 35 parameters, and `B` appears only in the first number of each shape. Change `B` and the count stays the same.

# %% [markdown]
# ## Step 2: the loss and `dO` for the chapter's two-row example
#
# The cell computes the stable mean loss and `dO = (P - Y) / B` for logit rows `(log 2, 0, 0)` and `(0, log 2, 0)` with target classes 0 and 2.
#
# **Say it aloud:** "d O equals P minus Y, all over B: predicted probability minus target, shared out over the rows."
#
# **Predict first:** the two rows of `P`, the mean loss as a multiple of `log 2`, and the sum of each row of `dO`.

# %%
def stable_loss_and_dO(O, targets):
    c = O - O.max(axis=1, keepdims=True)
    logP = c - np.log(np.exp(c).sum(axis=1, keepdims=True))
    rows = np.arange(len(targets))
    dO = np.exp(logP)
    dO[rows, targets] -= 1.0
    return -logP[rows, targets].mean(), np.exp(logP), dO / len(targets)


O = np.array([[math.log(2), 0.0, 0.0], [0.0, math.log(2), 0.0]])   # <- edit me
targets = np.array([0, 2])                                          # <- edit me
L, P, dO = stable_loss_and_dO(O, targets)
print("P =", P.round(6).tolist())
print("mean loss =", round(float(L), 6), "  3 log 2 / 2 =", round(1.5 * math.log(2), 6))
print("dO =", dO.round(6).tolist(), "  row sums:", dO.sum(axis=1).round(12).tolist())
print("extreme row:", stable_loss_and_dO(np.array([[0.0, -1000.0]]), np.array([1]))[0])

# %% [markdown]
# **What to notice.** `P` is `(1/2, 1/4, 1/4)` and `(1/4, 1/2, 1/4)`; the mean loss is `3 log 2 / 2`; each row of `dO` sums to zero. The extreme row gives the finite loss 1000, where `-log` of the stored probability would give infinity.

# %% [markdown]
# ## Step 3: the reverse pass, and an audit
#
# The cell runs the chapter's hand example (one input, two ReLU banks of one unit, two classes) through a forward and a reverse pass, then audits a random tanh network by centred differences.
#
# **Say it aloud:** "d W sub l equals H sub l minus one transpose times d Z sub l; d H sub l minus one equals d Z sub l times W sub l transpose."
#
# **Predict first:** the eight numbers of the flat gradient for the hand example, in the order `w1, b1, w2, b2, w_out0, w_out1, b_out0, b_out1`.

# %%
def forward(Ws, bs, X_, kind):
    H_, Z_ = [X_.copy()], []
    for W, b in zip(Ws[:-1], bs[:-1]):
        Z_.append(H_[-1] @ W + b)
        H_.append(np.tanh(Z_[-1]) if kind == "tanh" else np.maximum(Z_[-1], 0.0))
    return H_, Z_, H_[-1] @ Ws[-1] + bs[-1]


def reverse(Ws, H_, Z_, O_, targets_, kind):
    L_, _, dO_ = stable_loss_and_dO(O_, targets_)
    gW, gb = [None] * len(Ws), [None] * len(Ws)
    gW[-1], gb[-1], dH = H_[-1].T @ dO_, dO_.sum(axis=0), dO_ @ Ws[-1].T
    for l in range(len(Ws) - 2, -1, -1):
        slope = 1.0 - H_[l + 1] ** 2 if kind == "tanh" else (Z_[l] > 0).astype(float)
        dZ = dH * slope
        gW[l], gb[l], dH = H_[l].T @ dZ, dZ.sum(axis=0), dZ @ Ws[l].T
    return L_, gW, gb


Ws = [np.array([[0.5]]), np.array([[2.0]]), np.array([[1.0, -1.0]])]
bs = [np.array([0.0]), np.array([0.0]), np.array([-2.0, 2.0])]
H_, Z_, O_ = forward(Ws, bs, np.array([[2.0]]), "relu")
L_, gW, gb = reverse(Ws, H_, Z_, O_, np.array([0]), "relu")
print("flat gradient:", np.concatenate([np.concatenate([gW[l].ravel(), gb[l]]) for l in range(3)]).tolist())

rng = np.random.default_rng(1)
w = [3, 4, 2, 3]
Ws = [rng.standard_normal((w[i], w[i + 1])) for i in range(3)]
bs = [rng.standard_normal(w[i + 1]) for i in range(3)]
Xa, ya = rng.standard_normal((5, 3)), np.array([0, 2, 1, 1, 0])
H_, Z_, O_ = forward(Ws, bs, Xa, "tanh")
_, gW, gb = reverse(Ws, H_, Z_, O_, ya, "tanh")
h, worst = 1e-6, 0.0
for l in range(3):
    for arrays, grads in ((Ws, gW), (bs, gb)):
        for index in np.ndindex(arrays[l].shape):
            old = arrays[l][index]
            arrays[l][index] = old + h
            up = stable_loss_and_dO(forward(Ws, bs, Xa, "tanh")[2], ya)[0]
            arrays[l][index] = old - h
            down = stable_loss_and_dO(forward(Ws, bs, Xa, "tanh")[2], ya)[0]
            arrays[l][index] = old
            worst = max(worst, abs((up - down) / (2 * h) - grads[l][index]))
print("largest audit error below 1e-8:", worst < 1e-8)
show("NN09_forward_reverse_chain.png")

# %% [markdown]
# **What to notice.** The flat gradient is `(-4, -2, -1, -1, -1, 1, -0.5, 0.5)`, the chapter's vector. The audit compares all 35 coordinates of a smooth (tanh) network and passes. In the picture, each parameter's derivative is the forward value entering it times the reverse value at its exit.

# %% [markdown]
# ## Step 4: does a signal reach bank 10, and does a gradient reach bank 1?
#
# The cell prints, for one starting scale, the rms of every hidden bank's activations and the norm of every bank's weight gradient, before any training. Then it shows the chapter's figure for three scales.
#
# **Say it aloud:** "Each bank multiplies the typical size by the weight scale times the square root of its width."
#
# **Predict first:** with standard deviation 0.01 and width 16 the factor is 0.04. What is the rms at bank 10, roughly, if the input rms is 0.6 and the first bank has 2 inputs?

# %%
std = 0.01            # <- edit me: 0.01, 3.0, "xavier", "he"
kind = "tanh"         # <- edit me: "tanh" or "relu"

L0, g0, acc0, info = net.run_network(net.start_vector(std, 0), X, y, kind)
print("starting loss:", round(L0, 4))
for bank in range(10):
    print(f"bank {bank + 1:2d}: rms(H) = {info['rms'][bank]:.3e}   |dW| = {info['dW'][bank]:.3e}")
print(f"output : |dW| = {info['dW'][10]:.3e}")
print("prediction for rms(H10) at std 0.01:", f"{0.6009 * 0.01 * math.sqrt(2) * 0.04 ** 9:.3e}")
show("NN09_signal_by_layer.png")

# %% [markdown]
# **What to notice.** At 0.01 the rms falls by about 0.04 per bank to `2e-15`, and every weight gradient is near `1e-31`. Set `std = "xavier"` and both columns become level. Set `std = 3.0`: activation rms is about 0.78 at bank 1 and 0.95–0.97 later, while the gradient grows toward the input. The rms does not locate every activation; Step 5 counts small slopes.

# %% [markdown]
# ## Step 5: slopes and saturation
#
# The cell prints the tanh slope at a few inputs and then, for the network of Step 4, the share of slopes below 0.01 at every bank.
#
# **Say it aloud:** "The slope of tanh at z is one minus tanh of z, squared; a saturated unit has a slope near zero."
#
# **Predict first:** the slope of tanh at `z = 3`, to two significant digits. And for tanh with standard deviation 3.0: is the share of saturated slopes at bank 10 nearer 10%, 50% or 80%?

# %%
for z in (0.0, 1.0, 3.0):
    print(f"z = {z}: slope of tanh = {1 - math.tanh(z) ** 2:.6f}")

std, kind = 3.0, "tanh"      # <- edit me
_, _, _, info = net.run_network(net.start_vector(std, 0), X, y, kind)
for bank in (1, 5, 10):
    s = info["slopes"][bank - 1]
    print(f"bank {bank:2d}: mean slope = {s.mean():.4f}   share below 0.01 = {(s < 0.01).mean():.4f}")
show("NN09_activation_slopes.png")

# %% [markdown]
# **What to notice.** The slope at 3 is 0.0099. With standard deviation 3.0, about 14% of the slopes at bank 1 and 81% at bank 10 are below 0.01. Yet Step 4 gives a first-bank gradient norm near 191. With standard deviation 0.01, no slope is below 0.01, yet that gradient norm is near `6.28e-31`. Interpret slopes together with weights, adjoints and update norms. Change to `"xavier"`: the share is 0. Change to `kind = "relu"` with `"he"` and then with `0.01`: the shares are identical, because a positive rescaling of the weights changes no sign.

# %% [markdown]
# ## Step 6: three optimizers, two steps by hand, then a path you can change
#
# The cell takes two steps of gradient descent, momentum and Adam on `L = (x^2 + 10 y^2) / 2` from `(10, 1)`, then plots a path for the settings you choose.
#
# **Say it aloud:** "Gradient descent: theta minus eta times g. Momentum: v equals beta v plus g, then theta minus eta v. Adam: m hat over root v hat plus epsilon, times alpha."
#
# **Predict first:** after one step of gradient descent with `eta = 0.15`, where is the point? After one step of Adam with `alpha = 0.1`?

# %%
lam = np.array([1.0, 10.0])            # <- edit me: the two curvatures
eta_gd = 0.15                          # <- edit me: try 0.19, 0.21
eta_mom, beta = 0.05, 0.9              # <- edit me
alpha = 0.1                            # <- edit me


def path(rule, steps):
    theta, m, v = np.array([10.0, 1.0]), np.zeros(2), np.zeros(2)
    points = [theta.copy()]
    for t in range(1, steps + 1):
        g = lam * theta
        if rule == "gd":
            theta = theta - eta_gd * g
        elif rule == "momentum":
            m = beta * m + g
            theta = theta - eta_mom * m
        else:
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            theta = theta - alpha * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        points.append(theta.copy())
    return np.array(points)


for rule in ("gd", "momentum", "adam"):
    p = path(rule, 2)
    print(f"{rule:9s} step 1: {p[1].round(6).tolist()}   step 2: {p[2].round(6).tolist()}")

fig, ax = plt.subplots(figsize=(8, 4))
xs, ys = np.meshgrid(np.linspace(-3, 11, 200), np.linspace(-2.2, 2.2, 200))
ax.contour(xs, ys, (lam[0] * xs ** 2 + lam[1] * ys ** 2) / 2, levels=8, colors="#777777", linewidths=0.7)
for rule, colour, marker, line in (("gd", "#0072B2", "o", "-"), ("momentum", "#E69F00", "s", "--"), ("adam", "#009E73", "^", "-.")):
    p = np.clip(path(rule, 30), -50, 50)
    ax.plot(p[:, 0], p[:, 1], color=colour, marker=marker, linestyle=line, ms=3, label=rule)
ax.set_xlim(-3, 11)
ax.set_ylim(-2.2, 2.2)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("First 30 steps with your settings")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** Gradient descent goes to `(8.5, -0.5)` then `(7.225, 0.25)`; momentum to `(9.5, 0.5)` then `(8.575, -0.2)`; Adam to `(9.9, 0.9)` then `(9.800027, 0.800412)`. Set `eta_gd = 0.21`: the `y` coordinate now grows at every step, because `0.21 > 2/10`.

# %% [markdown]
# ## Step 6b: project a Hessian, solve, and map back
#
# Here `H` is a Hessian, not a hidden activation array. With columns `q1=(0,1,0)` and `q2=(0,0,1)`, `Q` keeps the last two coordinates. Multiplying gives `Q.T @ H @ Q = [[2,1],[1,2]]`. Its characteristic equation is `(2-lambda)**2-1=0`, with roots 1 and 3. The eigenvector for 3 is `(1,1)/sqrt(2)`; multiplying by `Q` gives `(0,1,1)/sqrt(2)`.
#
# **Say it aloud:** "Solve in the saved directions, then use Q to return to the full space."
#
# **Predict first:** will the residual reveal a larger eigenvalue in the omitted direction?

# %%
import numpy as np

H = np.array([[-10., 0., 0.], [0., 2., 1.], [0., 1., 2.]])
Q = np.array([[0., 0.], [1., 0.], [0., 1.]])
small = Q.T @ H @ Q
values, vectors = np.linalg.eigh(small)
v = Q @ vectors[:, -1]
if v[1] < 0:
    v = -v
print("Q.T @ Q:", (Q.T @ Q).tolist())
print("H @ Q:", (H @ Q).tolist())
print("Q.T @ H @ Q:", small.tolist())
print("projected eigenvalues:", values.tolist())
print("mapped vector:", np.round(v, 6).tolist())
print("residual below 1e-12:", np.linalg.norm(H @ v - values[-1] * v) < 1e-12)
H[0, 0] = 10.0
print("change omitted curvature to 10: projected largest", values[-1], "full largest", np.linalg.eigvalsh(H)[-1])
print("residual still below 1e-12:", np.linalg.norm(H @ v - values[-1] * v) < 1e-12)

# %% [markdown]
# **What to notice.** The mapped vector has residual zero up to rounding. Changing the omitted diagonal entry to 10 leaves this eigenpair intact, but the projected largest eigenvalue is still 3. A small residual does not certify the largest eigenvalue of the full matrix.

# %% [markdown]
# ## Step 7: the step size against the largest curvature
#
# The cell applies the step factor `1 - eta * lam` on one parameter, then measures the largest curvature of the ten-bank tanh network at its start by an orthogonal Krylov projection with a residual check, using only gradients. It selects the largest algebraic eigenvalue; ordinary power iteration can select a negative eigenvalue of larger magnitude.
#
# **Say it aloud:** "Gradient descent on lambda theta squared over two multiplies theta by one minus eta lambda; it shrinks when eta is below two over lambda."
#
# **Predict first:** for `lam = 10`, what are the factors at `eta = 0.05`, `0.19` and `0.21`, and which of them grows?

# %%
for eta in (Fraction(1, 20), Fraction(19, 100), Fraction(21, 100)):
    factor = 1 - eta * 10
    print(f"eta = {eta}: factor = {factor}, after 4 steps theta = {factor ** 4}")

theta0 = net.start_vector("xavier", 0)
curvature = net.largest_curvature(theta0, X, y)
print("largest curvature at the start:", round(curvature, 3), "  2 / curvature =", round(2 / curvature, 4))
show("NN09_step_size_and_curvature.png")

# %% [markdown]
# **What to notice.** Factors `1/2`, `-9/10`, `-11/10`; only the last grows. The network's largest curvature at the start is 8.10, so the quadratic rule gives 0.247. The right panel of the figure shows why that number is only the start of the story: during training the curvature rises and the loss can jump. This line is a local diagnostic, not a necessary or sufficient stability rule for a network.

# %% [markdown]
# ## Step 8: a learning-rate sweep you can change
#
# The cell trains the repaired network (ReLU, He scale) by gradient descent at each step size in a list and plots every loss curve.
#
# **Say it aloud:** "Too small is slow and smooth; good is fast; too large is jagged or flat; diverging leaves the plot."
#
# **Predict first:** which of 0.001, 0.01, 0.1, 1 and 10 gives the lowest loss after 300 steps? Which ones end above 0.75?

# %%
etas = (0.001, 0.01, 0.1, 1.0, 10.0)       # <- edit me
optimizer = "gd"                           # <- edit me: "gd", "momentum" or "adam" (use smaller rates for adam)
seed = 0                                   # <- edit me

fig, ax = plt.subplots(figsize=(8, 4.2))
lines = ("-", "--", "-.", ":", "-")
for eta, line in zip(etas, lines * 3):
    losses = net.train_curve("he", "relu", optimizer, eta, seed, 300, X, y)
    ended = f"{losses[-1]:.4f}" if len(losses) == 301 else f"passed 50 at step {len(losses) - 1}"
    print(f"eta = {eta:<6g} loss after 300 steps: {ended}")
    ax.semilogy(losses, linestyle=line, label=f"eta = {eta:g}")
ax.axhline(0.8, color="black", linewidth=0.8, linestyle=":")
ax.set_ylim(0.03, 60)
ax.set_xlabel("full-batch step")
ax.set_ylabel("training loss (log scale)")
ax.set_title("Your sweep (dotted line: best constant prediction, 0.80)")
ax.legend()
plt.show()
show("NN09_learning_rate_sweep.png")

# %% [markdown]
# **What to notice.** 0.1 is best (0.0856). 0.001 ends at 0.78 (too small) and 1 ends at 0.80, the constant prediction (too large); 10 diverges at once. Set `optimizer = "adam"` and `etas = (0.0001, 0.001, 0.01, 0.1, 1.0)`: the good region is wider and sits at smaller numbers, and inspect the resulting curves. Adam's first-step magnitude is near the rate only when the absolute gradient is large relative to epsilon; later steps depend on the gradient history.

# %% [markdown]
# ## Step 9: Adam's bias correction at step 1
#
# The cell computes the first step with and without the correction, including positive epsilon, for a gradient of your choice. Its last table and the figure deliberately use epsilon zero with a nonzero constant gradient to isolate the bias-correction ratio.
#
# **Say it aloud:** "m hat equals m over one minus beta one to the power t."
#
# **Predict first:** without the correction, how many times `alpha` is the first step for `beta1 = 0.9`, `beta2 = 0.999`? Does the answer depend on the size of the gradient?

# %%
b1, b2 = 0.9, 0.999        # <- edit me: try b2 = 0.98
g = 0.01                   # <- edit me: also try 0, 1e-8, 1e-31
eps = 1e-8                 # <- edit me: keep positive

m1, v1 = (1 - b1) * g, (1 - b2) * g * g
print("corrected first step / alpha:  ", round((m1 / (1 - b1)) / (math.sqrt(v1 / (1 - b2)) + eps), 4))
print("uncorrected first step / alpha:", round(m1 / (math.sqrt(v1) + eps), 4))
for t in (1, 10, 100, 1000):
    print(f"t = {t:<5d} uncorrected / corrected (constant nonzero gradient, eps=0) = {(1 - b1 ** t) / math.sqrt(1 - b2 ** t):.4f}")
show("NN09_bias_correction.png")

# %% [markdown]
# **What to notice.** For positive `g` much larger than epsilon, the uncorrected step is about 3.1623 times `alpha` (`b2=0.999`) or 0.7071 times `alpha` (`b2=0.98`). At `g=0` both steps are zero. At `g=eps` the corrected step is `alpha/2`. The separate ratio table assumes epsilon zero; its transient lasts for thousands of steps with `b2=0.999`.

# %% [markdown]
# ## Step 10: continuation needs the whole state
#
# The cell takes one Adam step with gradient `+1`, then a second step with gradient `-1` in two ways: with the saved moments and step count, and with them reset.
#
# **Say it aloud:** "Same parameter, same gradient, different state, different next parameter."
#
# **Predict first:** the restarted second step lands exactly where?

# %%
alpha_, b1_, b2_, eps_ = Fraction(1, 10), Fraction(9, 10), Fraction(999, 1000), Fraction(1, 10 ** 8)


def adam_step(theta, m, v, t, g):
    t += 1
    m = b1_ * m + (1 - b1_) * g
    v = b2_ * v + (1 - b2_) * g * g
    m_hat, v_hat = m / (1 - b1_ ** t), v / (1 - b2_ ** t)
    assert v_hat == 1                      # true for g = +1 or -1, so the square root is exactly 1
    return theta - alpha_ * m_hat / (1 + eps_), m, v, t


state = adam_step(Fraction(0), Fraction(0), Fraction(0), 0, Fraction(1))
continued = adam_step(*state, Fraction(-1))
restarted = adam_step(state[0], Fraction(0), Fraction(0), 0, Fraction(-1))
print("after step 1:", float(state[0]))
print("continued:   ", float(continued[0]))
print("restarted:   ", float(restarted[0]))

# %% [markdown]
# **What to notice.** Continued: `-0.0947`. Restarted: exactly `0`. A checkpoint that holds only the parameters restarts the optimizer.

# %% [markdown]
# ## Step 11: batches, weighted means, and locating an update
#
# The cell splits rows into batches, compares the two averages of batch means, and locates one update inside its epoch.
#
# **Say it aloud:** "Multiply each batch mean by its number of rows, add, and divide by the total number of rows."
#
# **Predict first:** for 257 rows and batch size 32, where is update 137 and how many updates remain to 450?

# %%
rows, batch, epochs, done = 257, 32, 50, 137        # <- edit me

full, last = divmod(rows, batch)
per_epoch = full + (1 if last else 0)
complete, inside = divmod(done, per_epoch)
print(f"{full} full batches and a last batch of {last}: {per_epoch} updates per epoch, {per_epoch * epochs} in total")
print(f"update {done}: {complete} complete epochs, {inside} batches into epoch {complete + 1}, cursor at row {inside * batch}")
print("remaining:", per_epoch * epochs - done)
sizes, means = [2, 1], [Fraction(3, 2), Fraction(9)]
print("size-weighted:", sum(s * m for s, m in zip(sizes, means)) / sum(sizes), "  unweighted:", sum(means) / 2)

# %% [markdown]
# **What to notice.** Update 137 is two batches into epoch 16 with the cursor at row 64, and 313 updates remain. The weighted mean is 4; the unweighted one is `21/4`. (The cursor formula assumes the batches already used in the epoch were full ones.)

# %% [markdown]
# ## Step 12: selection with a failed candidate and a tie
#
# The cell selects the first eligible candidate with the smallest validation loss, and then shows what happens when a failure is stored as `0.0`.
#
# **Say it aloud:** "A failed run stays in the table and is not eligible; a missing value is missing, not zero."
#
# **Predict first:** who is selected from `0.7, failed, 0.7, 0.9`?

# %%
table = [("tanh_1", 0.7), ("tanh_3", None), ("relu_1", 0.7), ("relu_3", 0.9)]      # <- edit me


def select(candidates):
    best = (None, None)
    for name, value in candidates:
        if value is None or not math.isfinite(value):
            continue
        if best[1] is None or value < best[1]:
            best = (name, value)
    return best


print("selected:", select(table))
print("failure stored as 0.0:", select([(n, 0.0 if v is None else v) for n, v in table]))

# %% [markdown]
# **What to notice.** `tanh_1` wins the exact tie because it comes first in the declared order. With the failure stored as `0.0`, the run that produced no model wins.

# %% [markdown]
# ## Step 13: the repair ladder
#
# The cell trains the six stages of the repair for one seed and prints the loss after 400 steps; then it shows the chapter's figure.
#
# **Say it aloud:** "Every row is kept and the order is stated. Stage 2 changes activation and scale; stages 4 and 5 change optimizer and rate."
#
# **Predict first:** at which stage does the loss first fall below 0.4?

# %%
seed = 0          # <- edit me

stages = (("0 broken: tanh, std 0.01, GD 0.001", 0.01, "tanh", "gd", 0.001),
          ("1 scale: Xavier", "xavier", "tanh", "gd", 0.001),
          ("2 activation: ReLU, He scale", "he", "relu", "gd", 0.001),
          ("3 learning rate: GD 0.1", "he", "relu", "gd", 0.1),
          ("4 momentum 0.9, rate 0.01", "he", "relu", "momentum", 0.01),
          ("5 Adam 0.003", "he", "relu", "adam", 0.003))
for label, std, kind, optimizer, rate in stages:
    losses = net.train_curve(std, kind, optimizer, rate, seed, 400, X, y)
    print(f"{label:<38s} loss after 400 steps: {losses[-1]:.4f}")
show("NN09_repair_ladder.png")

# %% [markdown]
# **What to notice.** Stage 3 is the first below 0.4 (0.0609 for seed 0), in this ordered comparison. Stage 2 is already below the constant loss, although its accuracy remains at the majority baseline. The table does not prove that ReLU, momentum or Adam is necessary. Change `seed` to 1 or 2 and compare the losses.

# %% [markdown]
# ## Try it 1
#
# A network has widths `4, 8, 8, 3`. Count its parameters by hand, then check.

# %%
widths = [4, 8, 8, 3]
per_bank = [(n_in + 1) * n_out for n_in, n_out in zip(widths[:-1], widths[1:])]
print(per_bank, sum(per_bank))

# %% [markdown]
# **Worked answer.** `5*8 = 40`, `9*8 = 72`, `9*3 = 27`, total 139.

# %% [markdown]
# ## Try it 2
#
# For `L = (4 x^2 + 25 y^2) / 2`, find the largest stable step size, and take three steps from `(1, 1)` with `eta = 0.05`.

# %%
eta = Fraction(1, 20)
x, y_ = Fraction(1), Fraction(1)
print("limit:", Fraction(2, 25), "  factors:", 1 - 4 * eta, 1 - 25 * eta)
for step in range(1, 4):
    x, y_ = (1 - 4 * eta) * x, (1 - 25 * eta) * y_
    print(f"step {step}: x = {x} = {float(x)}, y = {y_} = {float(y_)}")

# %% [markdown]
# **Worked answer.** The limit is `2/25 = 0.08`. The factors are `4/5` and `-1/4`: `x` goes 0.8, 0.64, 0.512 and `y` goes -0.25, 0.0625, -0.015625.

# %% [markdown]
# ## Try it 3
#
# The He scale for a ReLU bank is `sqrt(2 / n_in)`. Check by simulation that it keeps the mean square of the activations level through ten banks of width 256, and that the Xavier scale `sqrt(2 / (n_in + n_out))` halves it at every bank.

# %%
rng = np.random.default_rng(0)
n = 256
for name, s in (("He", math.sqrt(2 / n)), ("Xavier", math.sqrt(2 / (2 * n)))):
    H = rng.standard_normal((500, n))
    squares = [float((H ** 2).mean())]
    for _ in range(10):
        H = np.maximum(H @ (rng.standard_normal((n, n)) * s), 0.0)
        squares.append(float((H ** 2).mean()))
    print(f"{name:6s} mean square at banks 0, 1, 5, 10: {squares[0]:.3f}, {squares[1]:.3f}, {squares[5]:.4f}, {squares[10]:.5f}")

# %% [markdown]
# **Worked answer.** With the He scale the mean square stays of order 1 (between 1.0 and 1.5 in this draw; it drifts because one draw is not the average). With the Xavier scale each ReLU bank multiplies it by about `n * s^2 / 2 = 1/2`, so after ten banks it is near `2^-10 = 0.001`. Wide banks are used here so that one random draw is close to the average.

# %% [markdown]
# ## Try it 4
#
# A colleague computes the bias correction as `1 - b1 * t`. Show at which step it first differs from `1 - b1 ** t`, and what it does to a constant gradient 1.

# %%
m = 0.0
for t in range(1, 5):
    m = 0.9 * m + 0.1 * 1.0
    print(f"t = {t}: wrong correction {1 - 0.9 * t:+.2f} -> m_hat {m / (1 - 0.9 * t):+.4f}    right correction {1 - 0.9 ** t:.3f} -> m_hat {m / (1 - 0.9 ** t):.4f}")

# %% [markdown]
# **Worked answer.** The two agree at `t = 1` (both 0.1), so a one-step test passes. From `t = 2` the wrong correction is negative (`-0.8`) and `m_hat` changes sign: the update moves up the gradient. Test at least two steps.

# %% [markdown]
# ## Try it 5
#
# Does Adam rescue the broken start (tanh, standard deviation 0.01)? Predict, then run 400 steps and compare with the constant-prediction loss 0.80.

# %%
for std in (0.01, "xavier"):
    losses = net.train_curve(std, "tanh", "adam", 0.003, 0, 400, X, y)
    print(f"std = {std}: loss after 400 Adam steps = {losses[-1]:.4f}")

# %% [markdown]
# **Worked answer.** No: the broken start ends at 0.8000, the constant prediction, while the Xavier start reaches about 0.02. The weight gradients of the broken start are far below Adam's epsilon, so its rescaling does not apply; the chapter's investigation follows the weights and finds them shrinking.
