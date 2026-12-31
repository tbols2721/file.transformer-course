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
# # Prereq document 04 workbench: Learning representations by back-propagating errors
#
# Companion to the [document 04 tutorial](../../prereq/documents/04_backpropagation/TUTORIAL.md) and its step-by-step layer. It follows the letter's equations in order on the small 2-2-1 sigmoid network of the layer: the forward pass (equations (1) and (2)), the sigmoid slope, the error and its seed (equations (3) to (5)), the backward pass (equations (6) and (7)) with a finite-difference check of every weight, the sweep and equation (8), momentum (equation (9)), XOR training and the learned hidden representation, and the rounded Figure 1 network on all 64 six-bit inputs.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **Rounding.** Decimal results are displays, usually to six places. Keep full computed values between steps; `≈` marks a rounded substitution or result.
#
# **What you can change.** Every value marked `# <- edit me`: the weights, the training case, the learning rate `ε`, the momentum `α` and the number of sweeps.
#
# **Run time:** a few seconds. The notebook uses the standard library, NumPy, Matplotlib and SymPy (no PyTorch: the tutorial's snippet DOC04-15 does the autograd comparison). It writes only into a temporary folder.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries, loads the tutorial's figure script by its file path, draws its six figures into a temporary folder, and defines `show(name)` to display one of them.
#
# **Say it aloud:** "figure paths is a dictionary from file name to path, filled by make of the temporary folder."
#
# **Predict first:** how many figures does the tutorial show?

# %%
import importlib.util
import math
import tempfile
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fDOC04.py"
spec = importlib.util.spec_from_file_location("fDOC04", script)
fDOC04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fDOC04)

figure_folder = Path(tempfile.mkdtemp(prefix="pqDOC04_"))
figure_paths = {p.name: p for p in fDOC04.make(figure_folder)}
# %matplotlib inline


def show(name):
    display(Image(filename=str(figure_paths[name])))


print(len(figure_paths), "figures:", sorted(figure_paths))

# %% [markdown]
# **What to notice.** Six figures, all redrawn now from the script, not loaded from the repository.

# %% [markdown]
# ## Step 1: the forward pass, equations (1) and (2)
#
# This cell computes every unit's total input `x` and output `y` for one training case, in the letter's notation. `w_ji` is the weight **to** unit j **from** unit i.
#
# **Say it aloud:** "x sub j equals the sum over i of y sub i times w j i; y sub j equals one over one plus e to the minus x sub j."
#
# **Predict first:** for the case `(1, 0)`, unit 3's total input is `0.5 + 0.1`. Is its output above or below 0.5?

# %%
w = dict(w31=0.5, w32=-0.4, b3=0.1,     # <- edit me
         w41=-0.3, w42=0.8, b4=0.2,     # <- edit me
         w53=0.7, w54=-0.6, b5=0.05)    # <- edit me
case, target = (1.0, 0.0), 1.0          # <- edit me


def sig(t):
    return 1.0 / (1.0 + math.exp(-t))


def forward(w, case):
    y1, y2 = case
    x3 = y1 * w["w31"] + y2 * w["w32"] + w["b3"]
    x4 = y1 * w["w41"] + y2 * w["w42"] + w["b4"]
    y3, y4 = sig(x3), sig(x4)
    x5 = y3 * w["w53"] + y4 * w["w54"] + w["b5"]
    return dict(y1=y1, y2=y2, x3=x3, x4=x4, y3=y3, y4=y4, x5=x5, y5=sig(x5))


f = forward(w, case)
for u in (3, 4, 5):
    print(f"unit {u}: total input {f[f'x{u}']:+.6f}   output {f[f'y{u}']:.6f}")

# %% [markdown]
# **What to notice.** With the starting weights: `x3 = 0.6`, `y3 ≈ 0.645656`; `x4 = −0.1`, `y4 ≈ 0.475021`; `x5 ≈ 0.216947`, `y5 ≈ 0.554025`. Positive total input gives output above 0.5, negative below. The output is just above 0.5: correct by a hair, before any learning.

# %% [markdown]
# ## Step 2: the sigmoid's slope, y(1 − y)
#
# This cell derives the slope with SymPy, then compares `y(1 − y)` with a centred finite difference at each unit's total input, and shows the curve.
#
# **Say it aloud:** "d y by d x equals y times one minus y."
#
# **Predict first:** which of the three units has the largest slope? (Hint: whose output is closest to 0.5?)

# %%
t = sp.symbols("t", real=True)
sigma = 1 / (1 + sp.exp(-t))
print("SymPy: d sigma/dt - sigma(1 - sigma) simplifies to", sp.simplify(sp.diff(sigma, t) - sigma * (1 - sigma)))
h = 1e-5
for u in (3, 4, 5):
    x, y = f[f"x{u}"], f[f"y{u}"]
    print(f"unit {u}: y(1-y) = {y * (1 - y):.6f}   centred difference = {(sig(x + h) - sig(x - h)) / (2 * h):.6f}")
show("DOC04_sigmoid.png")

# %% [markdown]
# **What to notice.** Unit 4 (output 0.475) has the largest slope, 0.249376, close to the maximum 0.25. The finite differences agree with `y(1 − y)` to all printed digits. In the grey zones, beyond about ±5, the slope is below 0.007: a saturated unit passes back almost nothing.

# %% [markdown]
# ## Step 3: the error and the seed, equations (3) to (5)
#
# This cell computes the case's half squared error, its derivative with respect to the output (equation (4)), and with respect to the output's total input (equation (5)): the seed of the backward pass (a starting derivative, distinct from a random-number seed). It compares the seed with the cross-entropy seed.
#
# The binary cross-entropy (BCE) loss is `L = −d ln(p) − (1 − d) ln(1 − p)`. For `0 < p < 1`, `dL/dp = −d/p + (1 − d)/(1 − p) = (p − d)/(p(1 − p))`. Multiplying by `dp/dz = p(1 − p)` gives the seed `p − d`. The minus sign from differentiating `ln(1 − p)` makes its derivative contribution positive.
#
# **Say it aloud:** "partial E by partial x five equals the quantity y five minus d, times y five, times the quantity one minus y five."
#
# **Predict first:** is the seed positive or negative when the output is below its target?

# %%
E = 0.5 * (f["y5"] - target) ** 2
dy5 = f["y5"] - target
dx5 = dy5 * f["y5"] * (1 - f["y5"])
print(f"E = {E:.6f}   dE/dy5 = {dy5:+.6f}   dE/dx5 = {dx5:+.6f}   cross-entropy seed = {dy5:+.6f}")
show("DOC04_seeds.png")

# %% [markdown]
# **What to notice.** `E ≈ 0.099447`, `∂E/∂y5 ≈ −0.445975`, seed `∂E/∂x5 ≈ −0.110192`. Negative: raising the output lowers the error. The cross-entropy seed `y − d` is about four times larger here; for a confidently wrong output (left end of the plot) squared error passes back almost nothing.

# %% [markdown]
# ## Step 4: the backward pass, equations (6) and (7), and the table
#
# This cell computes every unit's `∂E/∂y` and `∂E/∂x` and every weight's `∂E/∂w`, then prints the table of the tutorial.
#
# **Say it aloud:** "a weight's derivative is the derivative at the unit it feeds, times the output of the unit it comes from; a lower unit's output derivative is the sum over the units it feeds of their total-input derivative times the weight."
#
# **Predict first:** which two weight derivatives are exactly zero for the case `(1, 0)`, and why?

# %%
def backward(w, f, target):
    b = {}
    b["dy5"] = f["y5"] - target
    b["dx5"] = b["dy5"] * f["y5"] * (1 - f["y5"])
    b["dy3"], b["dy4"] = b["dx5"] * w["w53"], b["dx5"] * w["w54"]
    b["dx3"], b["dx4"] = b["dy3"] * f["y3"] * (1 - f["y3"]), b["dy4"] * f["y4"] * (1 - f["y4"])
    b["dy1"] = b["dx3"] * w["w31"] + b["dx4"] * w["w41"]
    b["dy2"] = b["dx3"] * w["w32"] + b["dx4"] * w["w42"]
    g = dict(w31=b["dx3"] * f["y1"], w32=b["dx3"] * f["y2"], b3=b["dx3"],
             w41=b["dx4"] * f["y1"], w42=b["dx4"] * f["y2"], b4=b["dx4"],
             w53=b["dx5"] * f["y3"], w54=b["dx5"] * f["y4"], b5=b["dx5"])
    return b, g


b, g = backward(w, f, target)
print("unit  total input   output     dE/dy      dE/dx")
print(f"1     {'-':>10}   {f['y1']:.6f}  {b['dy1']:+.6f}")
print(f"2     {'-':>10}   {f['y2']:.6f}  {b['dy2']:+.6f}")
for u in (3, 4, 5):
    print(f"{u}     {f[f'x{u}']:+.6f}   {f[f'y{u}']:.6f}  {b[f'dy{u}']:+.6f}  {b[f'dx{u}']:+.6f}")
print({k: round(v + 0.0, 6) for k, v in g.items()})
show("DOC04_network_221.png")

# %% [markdown]
# **What to notice.** `∂E/∂w32 = ∂E/∂w42 = 0`, because equation (6) multiplies by the sending unit's output `y2 = 0`. The sign of `∂E/∂y4` is positive because `w54` is negative. Follow one path in the picture: `−0.110192 × 0.7 ≈ −0.077134`, times `0.228784` gives `−0.017647`.

# %% [markdown]
# ## Step 5: a finite-difference check of every weight
#
# This cell nudges each of the nine parameters by `±h`, recomputes the error with the forward pass only, and compares `(E(+h) − E(−h))/(2h)` with the backward pass.
#
# **Say it aloud:** "the centred difference is the change in error over two h."
#
# **Predict first:** how many digits should agree for `h = 1e-6`?

# %%
h = 1e-6  # <- edit me (try 1e-2 and 1e-10)


def case_error(w):
    return 0.5 * (forward(w, case)["y5"] - target) ** 2


worst = 0.0
for k in w:
    up, down = dict(w), dict(w)
    up[k] += h
    down[k] -= h
    centred = (case_error(up) - case_error(down)) / (2 * h)
    worst = max(worst, abs(centred - g[k]))
print(f"largest gap over 9 parameters at h = {h:g}: {worst:.2e}")

# %% [markdown]
# **What to notice.** About 1e-11 at `h = 1e-6`. With `h = 1e-2` the gap grows (truncation error, about `h²`); with `h = 1e-10` it grows too (rounding error, about `1e-16/h`). A middle `h` gives the best agreement.

# %% [markdown]
# ## Step 6: one sweep and equation (8)
#
# This cell adds the derivatives of all four XOR cases at the same weights, then changes every weight once by `Δw = −ε ∂E/∂w`.
#
# **Say it aloud:** "delta w equals minus epsilon times the accumulated derivative."
#
# **Predict first:** the four per-case derivatives of `w53` are each about 0.06 to 0.07 in size. Is their sum about 0.25, or much smaller?

# %%
xor_cases = [((0.0, 0.0), 0.0), ((0.0, 1.0), 1.0), ((1.0, 0.0), 1.0), ((1.0, 1.0), 0.0)]
eps = 0.1  # <- edit me


def sweep_gradient(w):
    total = {k: 0.0 for k in w}
    E_total = 0.0
    per_case = []
    for c, d in xor_cases:
        fc = forward(w, c)
        _, gc = backward(w, fc, d)
        per_case.append(gc["w53"])
        E_total += 0.5 * (fc["y5"] - d) ** 2
        for k in w:
            total[k] += gc[k]
    return E_total, total, per_case


E_before, G, per_case = sweep_gradient(w)
w_new = {k: w[k] - eps * G[k] for k in w}
print("per-case dE/dw53:", [round(v, 6) for v in per_case], " sum:", round(G["w53"], 6))
print(f"E before = {E_before:.6f}   E after one sweep = {sweep_gradient(w_new)[0]:.6f}   w53: {w['w53']} -> {w_new['w53']:.6f}")

# %% [markdown]
# **What to notice.** The four pulls nearly cancel: their sum is 0.011601. The step is `−0.1 × 0.011601 ≈ −0.001160`, and the error falls only from 0.501502 to 0.501447. At the start of XOR the cases pull each weight both ways.

# %% [markdown]
# ## Step 7: momentum, equation (9), for three sweeps
#
# This cell repeats the sweep three times with and without the momentum term, printing `w53`.
#
# **Say it aloud:** "delta w of t equals minus epsilon times the gradient plus alpha times delta w of t minus one."
#
# **Predict first:** at which sweep do the two methods first differ?

# %%
alpha = 0.9  # <- edit me
for a in (0.0, alpha):
    wt, change = dict(w), {k: 0.0 for k in w}
    for sweep in (1, 2, 3):
        _, G, _ = sweep_gradient(wt)
        change = {k: -eps * G[k] + a * change[k] for k in w}
        wt = {k: wt[k] + change[k] for k in w}
        print(f"alpha {a}: sweep {sweep}  dw53 = {change['w53']:+.7f}  w53 = {wt['w53']:.6f}")

# %% [markdown]
# **What to notice.** Sweep 1 is the same for both (the stored change starts at 0). At sweep 2, momentum adds `0.9 × (−0.0011601)`, giving `−0.0021630` against `−0.0011189`.

# %% [markdown]
# ## Step 8: training XOR, with a plot you can change
#
# This cell trains the network on XOR with NumPy (the same arithmetic, vectorised over the four cases) and draws the error curve for your `ε` and `α` next to the plain run.
#
# **Say it aloud:** "each sweep is one accumulated gradient and one update."
#
# **Predict first:** with `α = 0.9`, roughly how many sweeps until the error drops below 0.05? And with `α = 0`?

# %%
sweeps = 6000  # <- edit me
eps_plot, alpha_plot = 0.1, 0.9  # <- edit me
errors_mine, theta_mine = fDOC04.train_xor(np, sweeps, eps_plot, alpha_plot)
errors_plain, _ = fDOC04.train_xor(np, sweeps, eps_plot, 0.0)
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(errors_mine, color=fDOC04.BLUE, lw=2, label=f"epsilon {eps_plot}, alpha {alpha_plot}")
ax.plot(errors_plain, color=fDOC04.ORANGE, lw=2, ls="--", label=f"epsilon {eps_plot}, alpha 0")
ax.axhline(0.05, color="black", ls=":", lw=1)
ax.set_xlabel("completed updates k")
ax.set_ylabel("error E(theta_k)")
ax.legend()
ax.grid(alpha=0.3)
plt.show()
for name, e in (("yours", errors_mine), ("plain", errors_plain)):
    hit = int(np.argmax(e < 0.05)) if (e < 0.05).any() else None
    print(f"{name}: first completed-update count with E < 0.05: {hit}")

# %% [markdown]
# **What to notice.** With the letter's constants, momentum reaches `E < 0.05` after 565 completed updates and the plain rule after 5248. Index k stores E(theta_k), also called loss_before(k + 1) in the one-based trace. Both spend a long time on a plateau near 0.5. Try `ε = 0.5` or `α = 0.99` and watch the plateau shrink, or the curve start to oscillate.

# %% [markdown]
# ## Step 9: the learned representation
#
# This cell shows the four XOR cases in the plane of the two hidden outputs, before and after 2,000 sweeps.
#
# **Say it aloud:** "after training, the hidden layer moves the two target-zero cases together, so that one line separates the classes."
#
# **Predict first:** which two cases will end up on top of each other?

# %%
show("DOC04_xor_hidden.png")
_, trained = fDOC04.train_xor(np, 2000, 0.1, 0.9)
X4, d4, H4, y4 = fDOC04.xor_forward(np, trained)
for c, hh, out in zip(X4.astype(int).tolist(), H4, y4):
    print(f"input {tuple(c)}: hidden {np.round(hh, 3)}   output {out:.3f}")

# %% [markdown]
# **What to notice.** `(0,0)` and `(1,1)` both map to about `(0.05, 0.96)`. Unit 3 fires only for `(0,1)`; unit 4 is off only for `(1,0)`. In the input plane no line separates XOR's classes; in the hidden plane one does. This run starts from fixed, unequal parameters, with no random draw. Random initialization is one way to break identical-unit symmetry; it is not necessary.

# %% [markdown]
# ## Step 10: the rounded Figure 1 network on all 64 inputs
#
# This cell replays the letter's Figure 1 weights (rounded, as printed) on the six-bit symmetry task, without training, and counts the confusion table.
#
# **Say it aloud:** "for a symmetric input every mirrored difference is zero, so both hidden units see only their bias minus one point one."
#
# **Predict first:** how many of the 64 inputs does the rounded network classify correctly?

# %%
X64, Y64, H64, P64 = fDOC04.figure1_hidden(np)
pred = P64 >= 0.5
print("correct:", int((pred == Y64).sum()), "of 64   half SSE:", round(float(0.5 * ((P64 - Y64) ** 2).sum()), 9))
print("symmetric outputs:", sorted(set(np.round(P64[Y64], 6).tolist())))
show("DOC04_figure1_hidden.png")

# %% [markdown]
# **What to notice.** All 64 are correct, with the tutorial's half SSE 0.346404868. The 8 symmetric inputs sit at one point; every nonsymmetric input turns one hidden unit on.
#
# The dashed boundary comes from `p = 0.5 ⇔ z = 0`, since sigmoid is increasing and `σ(0) = 0.5`. Substituting `z = 6.4 − 8.8(h₁ + h₂)` gives `h₁ + h₂ = 6.4/8.8 = 8/11`, or `h₂ = 8/11 − h₁`. The predicted symmetric side has `z ≥ 0`, hence `h₁ + h₂ ≤ 8/11`: toward the origin, including the line. This figure keeps the right hidden unit's `−7.1,+7.1` weights; it is the rounded replay, not the exactly antisymmetric comparison variant in DOC04-25.

# %% [markdown]
# ## Step 11: the investigation, momentum against 1/(1 − α)
#
# This cell counts completed updates to `E < 0.05` for several `α` and compares the speed-up with `1/(1 − α)`.
#
# For constant gradient `g` and `v_0 = 0`, expansion gives `v_s = −εg(1 + α + ... + α^(s−1)) = −εg(1 − α^s)/(1 − α)`. If `|α| < 1`, then `α^s` tends to zero, giving the limiting step `−εg/(1 − α)`. Training changes the gradient, so this predicts a tendency, not an exact convergence time.
#
# **Say it aloud:** "with a steady gradient, momentum multiplies the step by one over one minus alpha."
#
# **Predict first:** at `α = 0.95`, is the measured speed-up above or below 20?

# %%
def sweeps_to(alpha, eps=0.1, threshold=0.05, cap=20000):
    e, _ = fDOC04.train_xor(np, cap, eps, alpha)
    return int(np.argmax(e < threshold)) if (e < threshold).any() else None


plain = sweeps_to(0.0)
for a in (0.5, 0.75, 0.9, 0.95):  # <- edit me
    n = sweeps_to(a)
    print(f"alpha {a}: {n} sweeps   speed-up {plain / n:.2f}   1/(1-alpha) {1 / (1 - a):.2f}")

# %% [markdown]
# **What to notice.** 2.00, 3.95 and 9.29 against 2, 4 and 10; at 0.95 only 15.5 against 20. The constant-gradient argument holds well up to `α = 0.9` on this start.

# %% [markdown]
# ## Try it 1
#
# By hand, then check: the forward and backward pass for the XOR case `(0, 1)` with target 1. Compute `∂E/∂x5` and `∂E/∂w53`.
#
# **Predict first:** is `∂E/∂w31` zero for this case?

# %%
f01 = forward(w, (0.0, 1.0))
b01, g01 = backward(w, f01, 1.0)
print(f"y5 = {f01['y5']:.6f}  dE/dx5 = {b01['dx5']:+.6f}  dE/dw53 = {g01['w53']:+.6f}  dE/dw31 = {g01['w31'] + 0.0:+.6f}")

# %% [markdown]
# **Worked answer.** `x3 = −0.4 + 0.1 = −0.3`, `y3 ≈ 0.425557`; `x4 = 0.8 + 0.2 = 1.0`, `y4 ≈ 0.731059`; `x5 ≈ 0.297890 − 0.438635 + 0.05 ≈ −0.090745`, `y5 ≈ 0.477329`. Seed `(0.477329 − 1) × 0.477329 × 0.522671 ≈ −0.130399`; `∂E/∂w53 ≈ −0.130399 × 0.425557 ≈ −0.055492`. `∂E/∂w31 = ∂E/∂x3 × y1 = 0` because `y1 = 0`.

# %% [markdown]
# ## Try it 2
#
# Find the error: this backward step uses the cross-entropy seed in a squared-error network. Compare it with a finite difference of `E` in `w53`.
#
# **Predict first:** by what factor is the wrong derivative too large?

# %%
wrong_g53 = (f["y5"] - target) * f["y3"]
right_g53 = g["w53"]
up, down = dict(w), dict(w)
up["w53"] += 1e-6
down["w53"] -= 1e-6
numeric = (case_error(up) - case_error(down)) / 2e-6
print(f"wrong {wrong_g53:+.6f}   right {right_g53:+.6f}   finite difference {numeric:+.6f}   ratio {wrong_g53 / right_g53:.4f}")

# %% [markdown]
# **Worked answer.** The wrong value drops the factor `y5(1 − y5) ≈ 0.247081`, so it is `1/0.247081 ≈ 4.047` times too large. The finite difference agrees with the right value: the seed must come from the declared loss.

# %% [markdown]
# ## Try it 3
#
# Show that swapping the two hidden units (with their incoming weights, biases and outgoing weights) leaves every XOR output unchanged.
#
# **Predict first:** will the outputs agree exactly or only approximately?

# %%
swapped = dict(w31=w["w41"], w32=w["w42"], b3=w["b4"], w41=w["w31"], w42=w["w32"], b4=w["b3"],
               w53=w["w54"], w54=w["w53"], b5=w["b5"])
for c, _ in xor_cases:
    print(c, f"{forward(w, c)['y5']:.15f}", f"{forward(swapped, c)['y5']:.15f}")

# %% [markdown]
# **Worked answer.** The output's total input is `y3·w53 + y4·w54 + b5`; swapping the units swaps the two products, and addition of two terms is exact in either order, so the outputs agree in every digit. A weight-by-weight comparison would call these two networks different.

# %% [markdown]
# ## Try it 4
#
# A two-step momentum fixture: start at `θ = 1`, `v = 0`, gradients 2 then −1, `ε = 0.1`, `α = 0.9`. Compute both steps by hand, then check.
#
# **Predict first:** is the second step positive or negative?

# %%
theta_s, v_s = 1.0, 0.0
for grad in (2.0, -1.0):  # <- edit me
    v_s = 0.9 * v_s - 0.1 * grad
    theta_s += v_s
    print(f"gradient {grad:+.1f}: velocity {v_s:+.6f}  theta {theta_s:.6f}")

# %% [markdown]
# **Worked answer.** Step 1: `v = −0.2`, `θ = 0.8`. Step 2: `v = 0.9 × (−0.2) − 0.1 × (−1) = −0.18 + 0.1 = −0.08`, `θ = 0.72`. Negative: the stored velocity outweighs the reversed gradient, so the parameter keeps moving down.

# %% [markdown]
# ## Try it 5
#
# Verify the tutorial's stationary constant predictor on the six-bit task: all weights 0 and `b₂ = ln(1/7)`. Compute the summed output-bias derivative and the half SSE.
#
# **Predict first:** what are `p`, the derivative and the error?

# %%
X6 = np.array(list(product((0.0, 1.0), repeat=6)))
Y6 = np.all(X6 == X6[:, ::-1], axis=1).astype(float)
b2 = math.log(1 / 7)  # <- edit me (try math.log(1 / 3))
p6 = np.full(64, 1 / (1 + math.exp(-b2)))
delta6 = (p6 - Y6) * p6 * (1 - p6)
print(f"p = {p6[0]:.6f}   summed output-bias derivative = {delta6.sum():.2e}   half SSE = {0.5 * ((p6 - Y6) ** 2).sum():.6f}")

# %% [markdown]
# **Worked answer.** `p = 1/(1 + 7) = 0.125`. The derivative is `8 × (−49/512) + 56 × (7/512) = 0`, and `E = ½ (8 × 49/64 + 56/64) = 3.5`. Every derivative is zero (output weights see hidden outputs 0.5 times this sum; hidden weights see `W₂ = 0`), yet every symmetric input is misclassified. With `b₂ = ln(1/3)` the derivative is not zero, so that point is not stationary.
