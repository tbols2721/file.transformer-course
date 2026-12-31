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
# # Document 02 workbench: Adam
#
# Companion to the [Adam walkthrough](../../prereq/documents/02_adam/TUTORIAL.md). It follows the walkthrough's order: one exponential moving average, the bias correction, raw moment against variance, Kingma and Ba's Algorithm 1 on a one-parameter and a two-parameter problem, the step-size bound and ε, the hand fixture, a training loop with an exact resume, Adam with L2 against AdamW, the badly scaled bowl, and Reddi, Kale and Kumar's counterexample.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`.
#
# **Run time:** a few seconds. Standard library, NumPy, Matplotlib and SymPy only (no PyTorch). It writes only into a temporary folder that it deletes at the end.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries, loads the walkthrough's figure script by its file path, draws every figure into a temporary folder, and defines one Adam step that the later cells reuse.
#
# **Say it aloud:** "theta becomes theta minus alpha times m hat divided by the sum of the square root of v hat and epsilon."
#
# **Predict first:** how many figures does the walkthrough show?

# %%
import importlib.util
import json
import math
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fDOC02.py"
spec = importlib.util.spec_from_file_location("fDOC02", script)
fDOC02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fDOC02)

figure_folder = Path(tempfile.mkdtemp(prefix="pqDOC02_"))
figure_paths = {p.name: p for p in fDOC02.make(figure_folder)}
# %matplotlib inline


def adam_step(theta, g, state, alpha, beta1=0.9, beta2=0.999, eps=1e-8):
    """One step of Algorithm 1 on NumPy arrays; state holds m, v and t."""
    state["t"] = state.get("t", 0) + 1
    t = state["t"]
    state["m"] = beta1 * state.get("m", 0.0) + (1 - beta1) * g
    state["v"] = beta2 * state.get("v", 0.0) + (1 - beta2) * g * g
    mhat = state["m"] / (1 - beta1 ** t)
    vhat = state["v"] / (1 - beta2 ** t)
    return theta - alpha * mhat / (np.sqrt(vhat) + eps)


print(len(figure_paths), "figures:", sorted(figure_paths))

# %% [markdown]
# **What to notice:** eight figures, drawn fresh from the script. `adam_step` is Algorithm 1's loop body: t first, then m and v, then the two corrections, then the update.

# %% [markdown]
# ## Step 1: one exponential moving average
#
# The recursion and the sum form on four values, with exact fractions, then the weights by age.
#
# **Say it aloud:** "r t equals beta times the old r, plus one minus beta times the new value."
#
# **Predict first:** with β = 1/2 and values 4, 2, 6, 8, what is r₄, and what is the total weight on the four values?

# %%
beta = Fraction(1, 2)                         # <- edit me (keep 0 <= beta < 1)
values = [4, 2, 6, 8]                         # <- edit me
r = Fraction(0)
for a in values:
    r = beta * r + (1 - beta) * a
t = len(values)
weights = [(1 - beta) * beta ** (t - i) for i in range(1, t + 1)]
print("r_t =", r, "  sum form =", sum(w * a for w, a in zip(weights, values)))
print("total observed weight =", sum(weights), " = 1 - beta^t =", 1 - beta ** t)
print("normalized average =", r / (1 - beta ** t))
display(Image(filename=str(figure_paths["DOC02_ema_weights.png"])))

# %% [markdown]
# **What to notice:** r₄ = 6 both ways; the weights add up to 15/16, and the missing 1/16 sits on the starting zero. Dividing by 15/16 gives 32/5, a proper weighted average.

# %% [markdown]
# ## Step 2: the bias correction, with and without
#
# A constant gradient for many steps. The plot shows the step size divided by α, uncorrected and corrected. Change β₁, β₂ or the gradient and the plot redraws.
#
# **Say it aloud:** "m hat is m over one minus beta one to the t."
#
# **Predict first:** with the defaults, how large is the uncorrected first step, in units of α?

# %%
beta1, beta2, eps = 0.9, 0.999, 1e-8          # <- edit me
g_const = 0.4                                 # <- edit me
steps = 300                                   # <- edit me
m = v = 0.0
raw, corrected = [], []
for t in range(1, steps + 1):
    m = beta1 * m + (1 - beta1) * g_const
    v = beta2 * v + (1 - beta2) * g_const ** 2
    raw.append(m / (math.sqrt(v) + eps))
    corrected.append((m / (1 - beta1 ** t)) / (math.sqrt(v / (1 - beta2 ** t)) + eps))
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(range(1, steps + 1), raw, color="#CC79A7", label="uncorrected")
ax.plot(range(1, steps + 1), corrected, "--", color="#009E73", label="corrected")
ax.set_xlabel("step t")
ax.set_ylabel("step / alpha")
ax.grid(True, color="#dddddd")
ax.legend()
plt.show()
print(f"uncorrected first step: {raw[0]:.4f} alpha; peak {max(raw):.3f} alpha at t = {raw.index(max(raw)) + 1}")

# %% [markdown]
# **What to notice:** 3.1623α at t = 1, `(1 − β₁)/√(1 − β₂) = 0.1/√0.001 ≈ 3.1623` (four decimal places, with ε omitted), rising to about 6.6α at t = 12 before slowly falling. The corrected step is α (minus a trace of ε) at every step. Try β₂ = 0.98, the Transformer paper's value: the first uncorrected step becomes 0.707α.

# %% [markdown]
# ## Step 3: the expectation, by simulation
#
# A standard deviation is σ = √Var(G), so Var(G) = σ². A normal (Gaussian) distribution is bell-shaped, with mean μ and standard deviation σ. Here `rng.normal` draws many independent runs from it. The cell compares the average of m_t over runs with `μ(1 − β₁^t)`.
#
# **Say it aloud:** "the expected value of v t is the second raw moment times one minus beta two to the t."
#
# **Predict first:** with μ = 1 and σ = 2, what is `E[g²]`, and what should the average of v̂ be?

# %%
rng = np.random.default_rng(0)
mu, sigma = 1.0, 2.0                          # <- edit me
runs, T = 100_000, 10
gs = rng.normal(mu, sigma, size=(runs, T))
m = np.zeros(runs)
v = np.zeros(runs)
for t in range(1, T + 1):
    m = 0.9 * m + 0.1 * gs[:, t - 1]
    v = 0.99 * v + 0.01 * gs[:, t - 1] ** 2
print(f"t = {T}: mean m = {m.mean():.4f} vs {mu * (1 - 0.9 ** T):.4f};  mean v = {v.mean():.4f} vs {(mu**2 + sigma**2) * (1 - 0.99 ** T):.4f}")
print(f"mean m-hat = {(m / (1 - 0.9 ** T)).mean():.4f}, mean v-hat = {(v / (1 - 0.99 ** T)).mean():.4f}")
display(Image(filename=str(figure_paths["DOC02_bias_correction.png"])))

# %% [markdown]
# **What to notice:** `E[g²] = μ² + σ² = 5`. The averages of m and v match the shrunk targets, and after division m̂ averages about 1 and v̂ about 5; the small differences are simulation noise.

# %% [markdown]
# ## Step 4: raw moment against variance
#
# SymPy checks `E[(G − μ)²] = E[G²] − μ²` for a two-point variable, then the population ratio `E[G]/√E[G²]` for three distributions. This approximates Adam's normalized update when its moment estimates approximate these population moments and ε is negligible.
#
# **Say it aloud:** "the variance is the second raw moment minus the mean squared."
#
# **Predict first:** for G always 2, what are the raw moment and the variance?

# %%
a, b = sp.symbols("a b", real=True)
mean = (a + b) / 2
raw2 = (a**2 + b**2) / 2
var = ((a - mean) ** 2 + (b - mean) ** 2) / 2
print("identity holds:", sp.simplify(var - (raw2 - mean**2)) == 0)
for pair in [(2, 2), (1, 3), (-1, 5)]:        # <- edit me
    sub = {a: pair[0], b: pair[1]}
    print(f"G in {pair}: E[G] = {mean.subs(sub)}, E[G^2] = {raw2.subs(sub)}, Var = {var.subs(sub)}, "
          f"ratio = {float(mean.subs(sub) / sp.sqrt(raw2.subs(sub))):.3f}")
display(Image(filename=str(figure_paths["DOC02_moment_vs_variance.png"])))

# %% [markdown]
# **What to notice:** for G always 2: raw moment 4, variance 0. With the same mean 2, the population ratio falls as the spread grows (1, 0.894, 0.555). Individual Adam steps need not follow this order: at step 1 with ε = 0, either G always 2 or G equally likely 1 or 3 gives `g/|g| = 1` for every draw. A variance in the denominator would be zero for the steady gradient.

# %% [markdown]
# ## Step 5: Algorithm 1 on two parameters with gradients 1000 times apart
#
# The cell takes three Adam steps on `f(a, b) = ½(a² + 1000b²)` from (1, 1), then runs gradient descent with the same α. Write the parameter vector after t steps as θ_t = (a_t, b_t): t counts steps; a and b name coordinates.
#
# **Say it aloud:** "every operation is element-wise: each coordinate has its own m and v."
#
# **Predict first:** after three Adam steps, how far apart are the two coordinates?

# %%
c = np.array([1.0, 1000.0])                   # <- edit me
theta = np.array([1.0, 1.0])
state = {}
for t in range(3):
    theta = adam_step(theta, c * theta, state, alpha=0.1)
    print(f"Adam t={t + 1}: theta = {theta}")
theta_gd = np.array([1.0, 1.0])
for t in range(3):
    theta_gd = theta_gd - 0.1 * c * theta_gd
print("gradient descent after 3 steps:", theta_gd)

# %% [markdown]
# **What to notice:** both Adam coordinates go 0.9, 0.800412, 0.701586, the numbers of the one-parameter problem: rescaling a coordinate's gradients by 1000 cancels between m̂ and √v̂ when ε = 0. With this cell's positive ε the agreement is approximate. Gradient descent multiplies coordinate 2 by −99 per step.

# %% [markdown]
# ## Step 6: the step-size bound, and where ε matters
#
# The exact worst case `√(Σ w_k²/u_k)` of `|m̂|/√v̂` over nonzero gradient histories with 0 ≤ β₁ < 1, 0 < β₂ < 1 and t ≥ 1, against the paper's bound; then the step for a steady gradient of size s.
#
# **Say it aloud:** "in this domain, the step is at most alpha for every nonzero history at every step only when beta one equals beta two."
#
# **Predict first:** with the defaults, is the worst case at t = 1000 below the paper's 3.16?

# %%
for b1, b2 in [(0.9, 0.999), (0.9, 0.99), (0.9, 0.9)]:     # <- edit me
    print(f"beta1={b1}, beta2={b2}: worst case at t=1 {fDOC02.worst_case_ratio(b1, b2, 1):.3f}, "
          f"t=1000 {fDOC02.worst_case_ratio(b1, b2, 1000):.3f}")
for s in [1.0, 1e-6, 1e-8, 1e-9]:             # <- edit me
    print(f"steady gradient {s:.0e}: step/alpha = {s / (s + 1e-8):.6f} (eps outside), "
          f"{s / math.sqrt(s * s + 1e-8):.6f} (eps inside)")
display(Image(filename=str(figure_paths["DOC02_step_size.png"])))

# %% [markdown]
# **What to notice:** the worst case is 1 at t = 1 for all; at t = 1000 it is 5.78 for the defaults (above the paper's 3.16), 2.35 for (0.9, 0.99) and exactly 1 for β₁ = β₂. A steady gradient equal to ε gets half a step; ε inside the root acts like a gradient scale of 10⁻⁴.

# %% [markdown]
# ## Step 7: the hand fixture, exactly
#
# `θ₀ = [1, −2, 3]`, β₁ = β₂ = 1/2, α = 1/10, ε = 1/2, three gradients, computed with SymPy's exact roots.
#
# **Say it aloud:** "half the old moment plus half the new gradient."
#
# **Predict first:** after step 2, how far has coordinate 1 moved, and why?

# %%
R = sp.Rational
th, m, v = [R(1), R(-2), R(3)], [R(0)] * 3, [R(0)] * 3
for t, g in enumerate([[2, -1, 0], [-1, 2, 0], [R(1, 2), R(-1, 2), 0]], start=1):
    m = [R(1, 2) * mi + R(1, 2) * gi for mi, gi in zip(m, g)]
    v = [R(1, 2) * vi + R(1, 2) * gi**2 for vi, gi in zip(v, g)]
    cfac = 1 - R(1, 2) ** t
    th = [ti - R(1, 10) * (mi / cfac) / (sp.sqrt(vi / cfac) + R(1, 2)) for ti, mi, vi in zip(th, m, v)]
    print(f"step {t}: theta = {[sp.nsimplify(x) if x.is_rational else sp.N(x, 10) for x in th]}")
display(Image(filename=str(figure_paths["DOC02_fixture_grid.png"])))

# %% [markdown]
# **What to notice:** step 1 gives 23/25 and −29/15; at step 2 coordinate 1 stays at 23/25 because its m cancels to 0; step 3 gives 473/525 for coordinate 1. Coordinate 3 never moves in these three steps. The figure's lower panel plots change from the initial value, `θ_t,j − θ_0,j`: coordinate 1 is plotted at −2/25 = −0.08 at step 1 although its parameter value is 23/25 = 0.92.

# %% [markdown]
# ## Step 8: a training loop and an exact resume
#
# Logistic regression uses p = σ(z) = 1/(1 + exp(−z)), with z = w₁x₁ + w₂x₂ + b. Here σ is a function, not the standard deviation. The per-example loss is ℓ = −y ln p − (1−y) ln(1−p). Since dp/dz = p(1−p), the chain rule gives dℓ/dz = (−y/p + (1−y)/(1−p))p(1−p) = p−y. Multiply by x₁, x₂ and 1, then average over the four points for the gradient below. The cell saves Adam's whole state to JSON after five steps, restores it, and continues. It compares this with a restart from θ alone.
#
# **Say it aloud:** "the state is theta, m, v, t and the settings."
#
# **Predict first:** does the θ-only restart end at the same θ as the straight run?

# %%
X = np.array([[0.0, 1.0], [1.0, 0.5], [2.0, -0.5], [3.0, -1.0]])
Y = np.array([0.0, 0.0, 1.0, 1.0])


def grad_logistic(w):
    Z = X @ w[:2] + w[2]
    P = 1 / (1 + np.exp(-Z))
    return np.append(X.T @ (P - Y), np.sum(P - Y)) / len(Y)


def train(theta, state, steps):
    for _ in range(steps):
        theta = adam_step(theta, grad_logistic(theta), state, alpha=0.1)
    return theta


straight = train(np.zeros(3), {}, 10)
st = {}
half = train(np.zeros(3), st, 5)
saved = json.dumps({"theta": half.tolist(), "m": st["m"].tolist(), "v": st["v"].tolist(), "t": st["t"]})
back = json.loads(saved)
resumed = train(np.array(back["theta"]), {"m": np.array(back["m"]), "v": np.array(back["v"]), "t": back["t"]}, 5)
restart = train(np.array(back["theta"]), {}, 5)
print("straight:", straight)
print("resumed: ", resumed, " identical:", np.array_equal(straight, resumed))
print("theta only:", restart)

# %% [markdown]
# **What to notice:** the resumed run equals the straight run bit for bit; the θ-only restart ends elsewhere, because its next step is treated as a first step with magnitude α|g|/(|g| + ε) per coordinate. That restart is reproducible with the same reset rule, data and settings. It does not resume the uninterrupted trajectory exactly.

# %% [markdown]
# ## Step 9: Adam with L2 against AdamW
#
# Two weights with random loss gradients of scale 10 and 0.01. An L2 penalty adds `(λ/2)‖θ‖₂² = (λ/2)Σ_j θ_j²` to the loss, with λ ≥ 0; the L2 norm is Euclidean length, so its square is the sum of squared coordinates. Differentiating coordinate j gives `(λ/2)·2θ_j = λθ_j`, hence the penalized gradient `g_j + λθ_j`. AdamW instead applies decay directly to θ (PyTorch's form `θ ← θ − αλθ`).
#
# **Say it aloud:** "The L2 penalty's derivative adds lambda theta to the loss gradient; AdamW's direct decay removes the fraction alpha lambda from each selected weight."
#
# **Predict first:** under L2, which weight does the decay shrink more?

# %%
runs = fDOC02.adamw_runs(steps=500)           # the same experiment as the walkthrough's figure
for kind in ("none", "Adam+L2", "AdamW"):
    print(f"{kind:8s}: final theta = {np.round(runs[kind][-1], 4)}")
display(Image(filename=str(figure_paths["DOC02_adamw.png"])))

# %% [markdown]
# **What to notice:** under L2 the small-gradient weight B is driven to about 0 while A stays near its no-decay value; under AdamW both end near 0.69. Both start at 1, while the no-decay run ends near 1.1098. A shrink caused by decay means the difference from that no-decay endpoint, not the difference from the start. AdamW's direct fraction αλ is independent of the moments; this final difference can still depend on the gradient sequence. Here the weights share a sign pattern and have nearly identical normalized updates, which explains their nearly equal endpoints.

# %% [markdown]
# ## Step 10: the badly scaled bowl
#
# Gradient descent, momentum and Adam on `f = ½·scale·(x² + k·y²)` from (−4, 1.5). Change the curvature ratio k, the scale or the rates, and the paths redraw.
#
# **Say it aloud:** "gradient descent multiplies each coordinate's distance by one minus eta c." Here η (eta) is the GD or momentum learning rate, not the AdamW paper's schedule multiplier η_t. Momentum starts with velocity vel₀ = (0, 0).
#
# **Predict first:** with scale = 100, which methods still reach the bottom?

# %%
k = 25.0                                      # <- edit me (curvature ratio)
scale = 1.0                                   # <- edit me (try 100.0)
eta_gd, eta_mom, alpha_adam = 0.075, 0.02, 0.2   # <- edit me
steps = 40
cvec = scale * np.array([1.0, k])
paths = {"GD": [np.array([-4.0, 1.5])], "momentum": [np.array([-4.0, 1.5])], "Adam": [np.array([-4.0, 1.5])]}
vel, st = np.zeros(2), {}
with np.errstate(over="ignore", invalid="ignore"):
    for _ in range(steps):
        p = paths["GD"][-1]
        paths["GD"].append(p - eta_gd * cvec * p)
        p = paths["momentum"][-1]
        vel = 0.9 * vel + cvec * p
        paths["momentum"].append(p - eta_mom * vel)
        p = paths["Adam"][-1]
        paths["Adam"].append(adam_step(p, cvec * p, st, alpha=alpha_adam))
fig, ax = plt.subplots(figsize=(8, 4.5))
xs, ys = np.meshgrid(np.linspace(-4.5, 1.0, 200), np.linspace(-2, 2, 200))
ax.contour(xs, ys, xs**2 + k * ys**2, levels=12, colors="#bbbbbb", linewidths=0.8)
for (name, pts), style in zip(paths.items(), ["o-", "s-", "^-"]):
    pts = np.array([q for q in pts if np.all(np.abs(q) < 10)])
    ax.plot(pts[:, 0], pts[:, 1], style, ms=3, label=name)
ax.set_xlim(-4.5, 1.0)
ax.set_ylim(-2, 2)
ax.legend()
plt.show()
for name, pts in paths.items():
    end = pts[-1]
    print(f"{name:9s} after {steps} steps: {end}")
display(Image(filename=str(figure_paths["DOC02_bowl_paths.png"])))

# %% [markdown]
# **What to notice:** with scale 1 all three head for (0, 0) by different routes (Adam overshoots to x ≈ 0.47 at step 40 and comes back); with scale 100 gradient descent and momentum leave the plot (their paths are cut where they pass |coordinate| = 10) while Adam's path changes only slightly: ε prevents exact scale cancellation, but is small relative to these gradients.

# %% [markdown]
# ## Step 11: Reddi, Kale and Kumar's counterexample
#
# Projected Adam with β₁ = 0 and β₂ = 1/(1 + C²) on `f_t(x) = Cx` every third step and `−x` otherwise, on [−1, 1]. Projection Π(x), read "Pi of x", clips x to that interval. AMSGrad here uses the running maximum of raw v, called `vmax` in the code; Reddi et al. write v̂ for that maximum, which is not the bias-corrected v̂ used in Algorithm 1.
#
# **Say it aloud:** "the large gradient C is divided by almost C, the small ones hardly at all."
#
# **Predict first:** where does Adam end, +1 or −1? And AMSGrad?

# %%
C = 3.0                                       # <- edit me (C > 2)
res = fDOC02.reddi_runs(T=3000, C=C)
for name, (xs, avg) in res.items():
    print(f"{name:27s}: x after 3000 steps = {xs[-1]:+.4f}, average regret = {avg[-1]:.4f}")
display(Image(filename=str(figure_paths["DOC02_reddi.png"])))

# %% [markdown]
# **What to notice:** the two Adam variants return to +1 at cycle ends, with dips below it on the C steps. At step 3000 their average regrets are about 0.6723 and 0.6725, close to but not equal to 2/3; AMSGrad and projected gradient descent head for −1 and their regret falls toward 0.

# %% [markdown]
# ## Try it
#
# Five exercises. Write your answer first, then run the answer cell below each one.
#
# **Try it 1.** One parameter, θ₀ = 0, β₁ = 0.8, β₂ = 0.9, α = 0.1, ε = 0.1, gradients 4 then −2.
#
# **Say it aloud:** "the old gradient still dominates m at step 2."
#
# **Predict first:** θ₂, to four decimals, and its sign.

# %%
st = {}
th = np.array([0.0])
for g in (4.0, -2.0):
    th = adam_step(th, np.array([g]), st, alpha=0.1, beta1=0.8, beta2=0.9, eps=0.1)
print("answer: theta_2 =", th[0])

# %% [markdown]
# **What to notice:** −0.1183: θ kept decreasing at step 2 although the gradient turned negative, because m̂₂ = 2/3 is still positive.
#
# **Try it 2.** What is `E[m̂₂]` if `E[g₁] = 0` and `E[g₂] = 1`, with β₁ = 0.9? Use the weighted-average formula `(β₁μ₁ + μ₂)/(1 + β₁)`, then check by simulation.
#
# **Say it aloud:** "the corrected average still remembers the old mean."
#
# **Predict first:** a number between 0 and 1.

# %%
rng = np.random.default_rng(1)
g1 = rng.normal(0.0, 1.0, 200_000)
g2 = rng.normal(1.0, 1.0, 200_000)
m2 = 0.9 * (0.1 * g1) + 0.1 * g2
print("answer: formula", 1 / 1.9, " simulation", (m2 / (1 - 0.9 ** 2)).mean())

# %% [markdown]
# **What to notice:** 0.526: the correction makes the weights add up to 1 but does not make m̂ track today's mean 1.
#
# **Try it 3.** Put ε inside the square root in Step 5's two-parameter problem with ε = 1. Which coordinate is affected?
#
# **Say it aloud:** "inside the root, epsilon competes with g squared."
#
# **Predict first:** does coordinate 1 or coordinate 2 move less than before?

# %%
theta = np.array([1.0, 1.0])
m = np.zeros(2)
v = np.zeros(2)
for t in range(1, 4):
    g = c * theta
    m = 0.9 * m + 0.1 * g
    v = 0.999 * v + 0.001 * g * g
    theta = theta - 0.1 * (m / (1 - 0.9**t)) / np.sqrt(v / (1 - 0.999**t) + 1.0)
print("answer: theta after 3 steps with eps inside the root:", theta)

# %% [markdown]
# **What to notice:** coordinate 1 (gradients near 1, the same size as √ε = 1) moves noticeably less: it ends at 0.792, against 0.70159 in Step 5; coordinate 2 (gradients near 1000) changes much less at the displayed precision. With ε inside the root, the two coordinates no longer move together: the scale invariance is gone.
#
# **Try it 4.** In Step 10, find the largest gradient-descent rate that still converges for k = 25 and scale = 1.
#
# **Say it aloud:** "eta times the largest curvature must stay below two."
#
# **Predict first:** the limit, as a fraction.

# %%
limit = 2 / (1.0 * 25.0)
print("answer: eta must be below", limit)
for eta in (0.079, 0.081):
    y = 1.5
    for _ in range(200):
        y -= eta * 25.0 * y
    print(f"  eta = {eta}: |y| after 200 steps = {abs(y):.3g}")

# %% [markdown]
# **What to notice:** 2/25 = 0.08. Slightly below it, y shrinks (slowly, because the factor is close to −1); slightly above, it grows.
#
# **Try it 5.** For the counterexample, find the drift per cycle at β₂ = 0.1 and β₂ = 0.9 with C = 3, using the steady-cycle formula.
#
# **Say it aloud:** "minus C over root v C, plus one over root v a, plus one over root v b."
#
# **Predict first:** the sign of each.

# %%
def drift(b, C=3.0):
    v_c = (1 - b) * (b * b + b + C * C) / (1 - b**3)
    v_a = b * v_c + (1 - b)
    v_b = b * v_a + (1 - b)
    return -C / math.sqrt(v_c) + 1 / math.sqrt(v_a) + 1 / math.sqrt(v_b)


print("answer: drift at 0.1 =", round(drift(0.1), 4), "  at 0.9 =", round(drift(0.9), 4))
shutil.rmtree(figure_folder)
print("temporary figure folder removed")

# %% [markdown]
# **What to notice:** +0.681 at β₂ = 0.1 (Adam drifts to +1) and −0.443 at β₂ = 0.9 (it drifts to the correct end). The last line deletes the temporary folder, so the notebook leaves nothing behind.
