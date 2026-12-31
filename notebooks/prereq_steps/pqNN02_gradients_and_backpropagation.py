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
# # Prereq NN02 workbench: gradients and backpropagation by hand
#
# Companion to [chapter 02 of the neural-network part](../../prereq/research/neural_networks/02_gradients_and_backpropagation.md). The notebook follows the chapter's order. Read the chapter's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the point and steps of the difference quotient, the learning rate, the nine parameters of the network, its input and target, and the step size of the gradient check.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end. The notebook uses the standard library, NumPy, Matplotlib and SymPy. The comparison with `torch` autograd is in the chapter (snippet NN02-13).

# %% [markdown]
# ## Step 0: imports, the figure script and the chapter's network
#
# This cell loads the tools, loads the chapter's figure script `code/prereq_steps/figures/fNN02.py` by its path, and defines the 2-2-1 network: a forward pass that returns every value, and the loss as a function of the flat parameter list.
#
# **Say it aloud:** "the parameters in the laboratory's order: four input weights, two hidden biases, two output weights, one output bias."
#
# **Predict first:** how many parameters, and what loss does the chapter's example have?

# %%
import importlib.util
import math
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fNN02.py"
spec = importlib.util.spec_from_file_location("fNN02", script)
fNN02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fNN02)

TMP = Path(tempfile.mkdtemp(prefix="pqNN02_"))
FIGS = dict(fNN02.FIGURES)
NAMES = ["W11", "W12", "W21", "W22", "b1", "b2", "v1", "v2", "c"]


def show(name):
    """Draw one of the chapter's figures again and display it."""
    target = TMP / name
    FIGS[name](plt, target)
    display(Image(filename=str(target)))


def forward(params, x, y):
    """Every forward value of the 2-2-1 tanh network, with the stable loss."""
    w11, w12, w21, w22, b1, b2, v1, v2, c = params
    a1 = b1 + w11 * x[0] + w12 * x[1]
    a2 = b2 + w21 * x[0] + w22 * x[1]
    h1, h2 = math.tanh(a1), math.tanh(a2)
    z = c + v1 * h1 + v2 * h2
    p = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
    loss = max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))
    return {"a1": a1, "a2": a2, "h1": h1, "h2": h2, "z": z, "p": p, "loss": loss}


def backprop(params, x, y):
    """The nine derivatives, by the chapter's hand formulas."""
    f = forward(params, x, y)
    delta = f["p"] - y
    d1 = delta * params[6] * (1 - f["h1"] ** 2)
    d2 = delta * params[7] * (1 - f["h2"] ** 2)
    return [d1 * x[0], d1 * x[1], d2 * x[0], d2 * x[1], d1, d2, delta * f["h1"], delta * f["h2"], delta]


THETA = [0.5, 0.2, -0.3, 0.4, 0.1, -0.2, 0.6, -0.5, 0.3]
X, Y = (2.0, -1.0), 0.0
print("figures:", sorted(FIGS))
print("parameters:", len(THETA), "  loss of the chapter's example:", round(forward(THETA, X, Y)["loss"], 6))

# %% [markdown]
# **What to notice.** Six figures, nine parameters, loss 1.422504. `forward` returns a dictionary of every intermediate value, and `backprop` returns the gradient in the same order as the parameter list.

# %% [markdown]
# ## Step 1: the difference quotient
#
# The cell computes `[f(x+ε) − f(x)]/ε` for `f(x) = x²` exactly, for several steps, and compares the true change with the prediction "derivative times step".
#
# **Say it aloud:** "f of x plus epsilon, minus f of x, all over epsilon."
#
# **Predict first:** at `x = 3` the quotient for `ε = 0.01` and the error of the prediction `6ε`.

# %%
x0 = Fraction(3)                                                               # <- edit me
steps = (Fraction(1), Fraction(1, 10), Fraction(1, 100), Fraction(-1, 100))    # <- edit me

slope = 2 * x0
for eps in steps:
    change = (x0 + eps) ** 2 - x0 ** 2
    print(f"eps = {float(eps):6.3f}  change = {float(change):9.6f}  quotient = {float(change / eps):6.3f}  "
          f"prediction = {float(slope * eps):9.6f}  error = {float(change - slope * eps):.6f}")
show("NN02_secant_tangent.png")

# %% [markdown]
# **What to notice.** The quotient is `2x + ε`: 7, 6.1, 6.01, 5.99 at `x = 3`. The error of the prediction is `ε²` in every row, so a step ten times smaller has an error a hundred times smaller. Change `x0` and the quotients move to `2·x0 + ε`.

# %% [markdown]
# ## Step 2: the chain rule and the step size on the one-weight model
#
# The cell computes the two derivatives of `L = (wx + b − y)²` by the chain rule, applies one update for a learning rate you choose, and plots the loss after one step against the learning rate.
#
# **Say it aloud:** "partial L partial w equals partial L partial a times partial a partial w."
#
# **Predict first:** the two derivatives at `x = 2, y = 5, w = 1, b = 0`, and the loss after a step with `η = 0.05`. For which η does the loss come back to 9?

# %%
eta = 0.05                      # <- edit me: try 0.1, 0.2, 0.5

x, y, w, b = 2.0, 5.0, 1.0, 0.0
a = w * x + b
dL_da = 2 * (a - y)
grad_w, grad_b = dL_da * x, dL_da * 1.0
w_new, b_new = w - eta * grad_w, b - eta * grad_b
print("loss:", (a - y) ** 2, " dL/da:", dL_da, " dL/dw:", grad_w, " dL/db:", grad_b)
print(f"eta = {eta}: w = {w_new:.4f}, b = {b_new:.4f}, new loss = {(w_new * x + b_new - y) ** 2:.4f}")

etas = np.linspace(0, 0.25, 101)
after = ((w - etas * grad_w) * x + (b - etas * grad_b) - y) ** 2
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(etas, after, color=fNN02.BLUE, linewidth=2)
ax.axhline((a - y) ** 2, color="black", linestyle=":", linewidth=0.9)
if eta <= 0.25:
    ax.scatter([eta], [(w_new * x + b_new - y) ** 2], color=fNN02.ORANGE, edgecolor="black", s=70, zorder=5)
ax.set_xlabel("learning rate η")
ax.set_ylabel("loss after one step")
ax.set_title("dotted: the starting loss; dot: your η")
ax.grid(True, color="#dddddd")
plt.show()

# %% [markdown]
# **What to notice.** Derivatives −12 and −6; with `η = 0.05` the loss falls from 9 to 2.25. The curve is `(30η − 3)²`: lowest at `η = 0.1`, back at 9 for `η = 0.2`, above 9 beyond. With `η = 0.5` the loss is 144 (the dot is then outside the plot). The derivative is the same in every case.

# %% [markdown]
# ## Step 3: binary cross-entropy
#
# The cell evaluates the loss `−y ln p − (1−y) ln(1−p)` for a few predictions and targets.
#
# **Say it aloud:** "minus the log of the probability assigned to the observed target."
#
# **Predict first:** which is larger, the loss for `p = 0.9, y = 1` or for `p = 0.9, y = 0`? What is the loss at `p = 0.5`?

# %%
cases = ((0.5, 1), (0.9, 1), (0.9, 0), (0.75889, 0))     # <- edit me: (p, y) pairs

for p, y in cases:
    assigned = p if y == 1 else 1 - p
    print(f"p = {p}, y = {y}: assigned probability {assigned:.5f}, loss {-math.log(assigned):.6f}")
show("NN02_bce_curves.png")

# %% [markdown]
# **What to notice.** 0.693147 at `p = 0.5`; 0.105361 for a confident right answer; 2.302585 for a confident wrong one. The last case is the chapter's example, loss 1.4225.

# %% [markdown]
# ## Step 4: the forward table of the network
#
# The cell runs the forward pass of the 2-2-1 network on one example and prints every value.
#
# **Say it aloud:** "a j equals b j plus the weighted inputs; h j equals tanch of a j; z equals c plus the weighted hidden values; p equals sigma of z."
#
# **Predict first:** `a₁` and `a₂` for the chapter's parameters and `x = (2, −1)` (they can be done in the head). Is the prediction on the right side of 1/2 for target 0?

# %%
theta = [0.5, 0.2, -0.3, 0.4, 0.1, -0.2, 0.6, -0.5, 0.3]     # <- edit me: W11 W12 W21 W22 b1 b2 v1 v2 c
x_in, y_in = (2.0, -1.0), 0.0                                 # <- edit me

values = forward(theta, x_in, y_in)
for name, value in values.items():
    print(f"{name:5s} {value: .6f}")

# %% [markdown]
# **What to notice.** `a₁ = 0.9`, `a₂ = −1.2`, `p = 0.758890`, loss 1.422504. The probability of class one is 0.76 and the target is 0: the wrong side. These values are the forward cache that the backward pass reads.

# %% [markdown]
# ## Step 5: the output signal, checked symbolically
#
# The cell multiplies the two local derivatives `∂ℓ/∂p` and `dp/dz`, compares the product with `p − y`, and lets SymPy confirm the identity for all z and y.
#
# **Say it aloud:** "partial ell partial z equals p minus y."
#
# **Predict first:** the value of δ for the example. Its sign: should z rise or fall?

# %%
p_val = values["p"]
dl_dp = -y_in / p_val + (1 - y_in) / (1 - p_val)
dp_dz = p_val * (1 - p_val)
print(f"dl/dp = {dl_dp:.6f}   dp/dz = {dp_dz:.6f}   product = {dl_dp * dp_dz:.6f}   p - y = {p_val - y_in:.6f}")

zs, ys = sp.symbols("z y", real=True)
ps = 1 / (1 + sp.exp(-zs))
loss_s = -ys * sp.log(ps) - (1 - ys) * sp.log(1 - ps)
print("d loss/dz − (p − y) simplifies to:", sp.simplify(sp.diff(loss_s, zs) - (ps - ys)))
show("NN02_slopes.png")

# %% [markdown]
# **What to notice.** The product of the unrounded local derivatives equals `p − y ≈ 0.758890`. The displayed factors instead give exactly `4.147492 × 0.182976 = 0.758891496192 ≈ 0.758891`; keep full precision until the final display rounding. δ is positive, so lowering z lowers the loss. SymPy prints 0: the identity holds for every z and y. In the picture the sigmoid's slope is at most 1/4 and the slope of tanh is at most 1.

# %% [markdown]
# ## Step 6: backpropagation, one adjoint per line
#
# The cell fills the table of adjoints from the loss backward and prints each one with the multiplication that produced it. Then it adds the two path contributions to the adjoint of `x₁`.
#
# **Say it aloud:** "the adjoint of a node is the adjoint of the node it feeds, times the local derivative on the arrow; where two arrows leave, add."
#
# **Predict first:** the sign of each of the nine derivatives. The prediction is too high, so z must fall: which way should `c`, `v₁`, `v₂` move?

# %%
f = values
w11, w12, w21, w22, b1, b2, v1, v2, c = theta

bar_z = f["p"] - y_in
print(f"bar_z  = p - y                 = {bar_z: .6f}")
bar_c = bar_z
bar_v1, bar_v2 = bar_z * f["h1"], bar_z * f["h2"]
print(f"bar_c  = bar_z * 1             = {bar_c: .6f}")
print(f"bar_v1 = bar_z * h1            = {bar_v1: .6f}")
print(f"bar_v2 = bar_z * h2            = {bar_v2: .6f}")
bar_h1, bar_h2 = bar_z * v1, bar_z * v2
print(f"bar_h1 = bar_z * v1            = {bar_h1: .6f}")
print(f"bar_h2 = bar_z * v2            = {bar_h2: .6f}")
bar_a1, bar_a2 = bar_h1 * (1 - f["h1"] ** 2), bar_h2 * (1 - f["h2"] ** 2)
print(f"bar_a1 = bar_h1 * (1 - h1^2)   = {bar_a1: .6f}")
print(f"bar_a2 = bar_h2 * (1 - h2^2)   = {bar_a2: .6f}")
grad = [bar_a1 * x_in[0], bar_a1 * x_in[1], bar_a2 * x_in[0], bar_a2 * x_in[1], bar_a1, bar_a2, bar_v1, bar_v2, bar_c]
for name, g in zip(NAMES, grad):
    print(f"d loss / d {name:3s} = {g: .6f}")
through_a1, through_a2 = bar_a1 * w11, bar_a2 * w21
print(f"bar_x1 = {through_a1:.6f} (through a1) + {through_a2:.6f} (through a2) = {through_a1 + through_a2:.6f}")
print("same as the function backprop:", all(abs(g - h) < 1e-15 for g, h in zip(grad, backprop(theta, x_in, y_in))))
show("NN02_graph.png")

# %% [markdown]
# **What to notice.** The nine derivatives are the chapter's hand table: 0.443420, −0.221710, −0.231477, 0.115738, 0.221710, −0.115738, 0.543592, −0.632653, 0.758890. `bar_z` is used five times and `bar_a1` three times: each is computed once. The adjoint of `x₁` is a sum of two path products, 0.110855 + 0.034722. In the picture every orange number is one multiplication away from its neighbour on the right.

# %% [markdown]
# ## Step 7: one gradient-descent step and the loss against the learning rate
#
# The cell applies one simultaneous update with your learning rate, recomputes the loss, compares with the first-order prediction, and plots the loss after one step against η.
#
# **Say it aloud:** "theta new equals theta minus eta times the gradient at theta."
#
# **Predict first:** does the loss fall for `η = 0.5`? By more or by less than the first-order prediction? What do you expect for `η = 20`?

# %%
eta = 0.5                       # <- edit me: try 0.1, 2, 5, 20

old_loss = forward(theta, x_in, y_in)["loss"]
gradient_now = backprop(theta, x_in, y_in)
new_theta = [param - eta * g for param, g in zip(theta, gradient_now)]
new_loss = forward(new_theta, x_in, y_in)["loss"]
squared = sum(g * g for g in gradient_now)
print("new parameters:", [round(v_, 6) for v_ in new_theta])
print(f"old loss {old_loss:.6f}   new loss {new_loss:.6f}   first-order prediction {old_loss - eta * squared:.6f}")

etas = np.linspace(0, 12, 241)
curve = [forward([param - e * g for param, g in zip(theta, gradient_now)], x_in, y_in)["loss"] for e in etas]
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(etas, curve, color=fNN02.BLUE, linewidth=2)
ax.axhline(old_loss, color="black", linestyle=":", linewidth=0.9)
if eta <= 12:
    ax.scatter([eta], [new_loss], color=fNN02.ORANGE, edgecolor="black", s=70, zorder=5)
ax.set_xlabel("learning rate η")
ax.set_ylabel("loss after one step")
ax.set_title("dotted: the starting loss; dot: your η")
ax.grid(True, color="#dddddd")
plt.show()

# %% [markdown]
# **What to notice.** With `η = 0.5` the loss falls from 1.422504 to 0.756777; the first-order prediction 0.599024 is too optimistic. The curve keeps falling until about `η = 1.5` and is above the starting loss beyond about `η = 5`. With `η = 20` the new loss is about 7.5. The gradient was the same correct list each time.

# %% [markdown]
# ## Step 8: the stable loss
#
# The cell evaluates the loss from the logit by the direct route (sigmoid, then logarithm) and by the stable formula `max(z,0) − yz + ln(1 + e^(−|z|))`.
#
# **Say it aloud:** "equal as mathematics, different as computations."
#
# **Predict first:** for `z = 30, y = 0` the true loss is 30 plus about `10⁻¹³`. Will the direct route print 30?

# %%
logits = ((1.1466060256254924, 0), (30.0, 0), (40.0, 0), (-800.0, 1))     # <- edit me: (z, y) pairs

for z, y in logits:
    try:
        p = 1.0 / (1.0 + math.exp(-z))
        direct = f"{-y * math.log(p) - (1 - y) * math.log(1 - p):.10f}"
    except (ValueError, OverflowError) as e:
        direct = f"{type(e).__name__}: {e}"
    stable = max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))
    print(f"z = {z:10.4f}, y = {y}:  direct {direct:32s} stable {stable:.10f}")

# %% [markdown]
# **What to notice.** The first row agrees. At `z = 30` the direct route prints 30.0010205554 with no error message: first wrong in the third decimal place. At `z = 40` it fails with `math domain error` (logarithm of zero) and at `z = −800` with `math range error` (overflow). The stable formula is right in every row.

# %% [markdown]
# ## Step 9: the central-difference check and the error against the step size
#
# The cell compares the backpropagated gradient with central differences at your step size, entry by entry, and then plots the largest error against the step size for the central and the forward formula.
#
# **Say it aloud:** "nudge one parameter up, nudge it down, divide the loss difference by two epsilon."
#
# **Predict first:** to how many decimals will the two columns agree at `ε = 10⁻⁶`? What happens at `ε = 10⁻¹²`?

# %%
eps = 1e-6                      # <- edit me: try 1e-2, 1e-9, 1e-12

claimed = backprop(theta, x_in, y_in)
worst = 0.0
for r, name in enumerate(NAMES):
    up, down = list(theta), list(theta)
    up[r] += eps
    down[r] -= eps
    numeric = (forward(up, x_in, y_in)["loss"] - forward(down, x_in, y_in)["loss"]) / (2 * eps)
    worst = max(worst, abs(numeric - claimed[r]))
    print(f"{name:3s}  backprop {claimed[r]: .8f}   central difference {numeric: .8f}")
print("largest difference below 1e-8:", worst < 1e-8)

rows = []
for k in range(1, 14):
    e = 10.0 ** (-k)
    wc = wf = 0.0
    base = forward(theta, x_in, y_in)["loss"]
    for r in range(9):
        up, down = list(theta), list(theta)
        up[r] += e
        down[r] -= e
        lu, ld = forward(up, x_in, y_in)["loss"], forward(down, x_in, y_in)["loss"]
        wc = max(wc, abs((lu - ld) / (2 * e) - claimed[r]))
        wf = max(wf, abs((lu - base) / e - claimed[r]))
    rows.append((e, wc, wf))
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.loglog([r[0] for r in rows], [r[1] for r in rows], marker="o", color=fNN02.BLUE, label="central")
ax.loglog([r[0] for r in rows], [r[2] for r in rows], marker="s", linestyle="--", color=fNN02.ORANGE, label="forward")
ax.axvline(eps, color="black", linestyle=":", linewidth=0.9)
ax.set_xlabel("step size ε")
ax.set_ylabel("largest error over the 9 parameters")
ax.set_title("dotted line: your ε")
ax.grid(True, color="#dddddd")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** At `ε = 10⁻⁶` the two columns agree in all eight printed decimals. The plot is lowest for the central formula near `10⁻⁵` and worse at both ends: truncation error on the right, rounding error on the left. At `ε = 10⁻¹²` the check itself is accurate to about four decimals only, and the last line prints `False` although the gradient is right. The forward formula's best error is about a thousand times larger.

# %% [markdown]
# ## Try it 1
#
# Derive the derivative of `(t − 4)²` from the difference quotient (the chapter's exercise 1) and check the quotients at `t = 6`.

# %%
t0 = Fraction(6)
for eps_try in (Fraction(1, 10), Fraction(1, 1000), Fraction(-1, 1000)):
    q = ((t0 + eps_try - 4) ** 2 - (t0 - 4) ** 2) / eps_try
    print("eps =", eps_try, " quotient =", q, " 2(t-4) + eps =", 2 * (t0 - 4) + eps_try)
assert ((t0 + Fraction(1, 10) - 4) ** 2 - (t0 - 4) ** 2) / Fraction(1, 10) == 2 * (t0 - 4) + Fraction(1, 10)

# %% [markdown]
# **Worked answer.** `(t+ε−4)² − (t−4)² = 2(t−4)ε + ε²`. Dividing by the nonzero ε gives `2(t−4) + ε`, which approaches `2(t−4)`. At `t = 6` the quotients are `4 + ε` and the derivative is 4.

# %% [markdown]
# ## Try it 2
#
# For `x = 3, y = 1, w = 0, b = 0` compute the squared loss and both derivatives, and apply the rate 0.01 (the chapter's exercise 2).

# %%
x_t, y_t, w_t, b_t = 3.0, 1.0, 0.0, 0.0
err = w_t * x_t + b_t - y_t
gw, gb = 2 * err * x_t, 2 * err
w_n, b_n = w_t - 0.01 * gw, b_t - 0.01 * gb
print("loss:", err ** 2, " gradients:", gw, gb, " new w, b:", round(w_n, 6), round(b_n, 6),
      " new loss:", round((w_n * x_t + b_n - y_t) ** 2, 6))
assert (gw, gb) == (-6.0, -2.0)

# %% [markdown]
# **Worked answer.** Prediction 0, error −1, loss 1. Derivatives `2·(−1)·3 = −6` and `2·(−1) = −2`. New `w = 0.06`, `b = 0.02`, new prediction 0.2, new loss `0.8² = 0.64`.

# %% [markdown]
# ## Try it 3
#
# With `h_j = 0.6`, `v_j = 2`, `δ = −0.1` and `x_k = 3`, find the derivatives for `v_j`, `b_j`, `W_(j,k)` and `c` (the chapter's exercise 4).

# %%
h_j, v_j, delta_t, x_k = 0.6, 2.0, -0.1, 3.0
hidden_signal = delta_t * v_j * (1 - h_j ** 2)
answers = {"v_j": delta_t * h_j, "b_j": hidden_signal, "W_jk": hidden_signal * x_k, "c": delta_t}
print({k: round(val, 6) for k, val in answers.items()})
assert round(hidden_signal, 6) == -0.128

# %% [markdown]
# **Worked answer.** `∂/∂v_j = δh_j = −0.06`. Hidden signal `δ_j = δ·v_j·(1−h_j²) = −0.1·2·0.64 = −0.128`, which is `∂/∂b_j`. `∂/∂W_(j,k) = δ_j·x_k = −0.384`. `∂/∂c = δ = −0.1`.

# %% [markdown]
# ## Try it 4
#
# Backpropagate through chapter 01's hand-chosen XOR network on the example `x = (1, 1)`, `y = 0`, and check the result with central differences.

# %%
xor_theta = [1.0, 1.0, 1.0, 1.0, -0.5, -1.5, 4.0, -4.0, -2.7]
g_xor = backprop(xor_theta, (1.0, 1.0), 0.0)
print("loss:", round(forward(xor_theta, (1.0, 1.0), 0.0)["loss"], 6))
print("gradient:", [round(g, 6) for g in g_xor])
worst_xor = 0.0
for r in range(9):
    up, down = list(xor_theta), list(xor_theta)
    up[r] += 1e-6
    down[r] -= 1e-6
    numeric = (forward(up, (1.0, 1.0), 0.0)["loss"] - forward(down, (1.0, 1.0), 0.0)["loss"]) / 2e-6
    worst_xor = max(worst_xor, abs(numeric - g_xor[r]))
print("agrees with central differences to 1e-8:", worst_xor < 1e-8)
assert worst_xor < 1e-8

# %% [markdown]
# **Worked answer.** `δ = p − y = 0.283356`. `bar_h = (1.133424, −1.133424)`, slopes `1 − h² = (0.180707, 0.786448)`, so `bar_a = (0.204817, −0.891378)`. The gradient is `(0.204817, 0.204817, −0.891378, −0.891378, 0.204817, −0.891378, 0.256479, 0.130944, 0.283356)`. The two weights of each hidden unit get equal derivatives because the two inputs are equal: this example would not reveal an exchanged input index.

# %% [markdown]
# ## Try it 5
#
# Two examples give a parameter the gradients 2 and 6. What is the gradient of their mean loss, and what results from dividing by two twice (the chapter's exercise 5)? Then show that with all nine parameters zero, the mean gradient over the four XOR rows is zero.

# %%
per_example = [2.0, 6.0]
print("mean:", sum(per_example) / len(per_example), "  divided twice:", sum(g / 2 for g in per_example) / 2)
xor_rows = (((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0), ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0))
total = [0.0] * 9
for x_row, y_row in xor_rows:
    for r, g in enumerate(backprop([0.0] * 9, x_row, y_row)):
        total[r] += g
mean_grad = [abs(g) / len(xor_rows) for g in total]
print("mean gradient at all-zero parameters:", mean_grad)
assert max(mean_grad) == 0.0

# %% [markdown]
# **Worked answer.** The mean is `(2+6)/2 = 4`; dividing twice gives 2, half the right scale. At all-zero parameters every hidden value is 0 and every probability is 1/2, so `δ = ±1/2`: the output-bias derivatives cancel over the balanced targets, the output-weight derivatives are `δ·0`, and the hidden signals are `δ·0·1`. Every mean derivative is zero and full-batch gradient descent cannot move.

# %% [markdown]
# ## Clean up
#
# The cell removes the temporary folder that held the pictures.
#
# **Say it aloud:** "remove the tree at TMP."
#
# **Predict first:** after this cell, does the folder still exist?

# %%
shutil.rmtree(TMP)
print("temporary folder removed:", not TMP.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [chapter](../../prereq/research/neural_networks/02_gradients_and_backpropagation.md) and work its "More practice, fully worked" section on paper.
