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
# # Prereq NN10 workbench: regularization, dropout and stopping decisions
#
# Companion to [chapter NN10](../../prereq/research/neural_networks/10_regularization_dropout_and_stopping.md). It follows the chapter's order: the penalty and its gradient, the plain-SGD equivalence and the order that breaks it, the first Adam step with a coupled penalty and with decoupled decay, a weight with no data gradient under both, the dropout law by enumeration and by sampling, joint masks and a nonlinear counterexample, a gradient check with a stored mask, the patience rule, and the overfitting experiment with each remedy switched on alone.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. The cell after it, **What to notice**, says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the penalty strength `lam`, the decay `lam_d`, the retention `r`, the patience, the number of training rows and the noise.
#
# **Run time:** well under a minute on a CPU. The notebook uses the standard library, NumPy and Matplotlib. It writes only into a temporary folder. The training runs here are practice runs; they are not course evidence.

# %% [markdown]
# ## Step 0: set up
#
# This cell imports the libraries and loads the chapter's figure script by its file path. That script also holds the small experiment used below: `make_task` (12 training rows, 200 validation rows, 1000 test rows of `y = sin(3x) + noise`), `start` (starting weights), `loss_and_grads` (forward and reverse pass with an optional dropout mask), `train` (full-batch Adam with one remedy) and `train_with_stopping`.
#
# **Say it aloud:** "The network has widths one, sixty-four, sixty-four, one."
#
# **Predict first:** how many parameters does it have? Use `(n_in + 1) * n_out` for each bank.

# %%
import importlib.util
import math
import tempfile
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fNN10.py"
spec = importlib.util.spec_from_file_location("fNN10", script)
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)

figure_folder = Path(tempfile.mkdtemp(prefix="pqNN10_"))
figure_paths = {p.name: p for p in lab.make(figure_folder)}
# %matplotlib inline


def show(name):
    """Display one of the chapter's figures, freshly drawn."""
    display(Image(filename=str(figure_paths[name])))


(Xt, yt), (Xv, yv), (Xs, ys) = lab.make_task()
print(len(figure_paths), "figures drawn")
print("rows: train", len(yt), " validation", len(yv), " test", len(ys))
print("parameters:", sum(p.size for p in lab.start()))

# %% [markdown]
# **What to notice.** 4353 parameters: `2*64 = 128` for bank 1, `65*64 = 4160` for bank 2 and `65*1 = 65` for the output bank, for 12 training rows. `%matplotlib inline` comes after `make` because `make` switches Matplotlib to a file-only mode.

# %% [markdown]
# ## Step 1: the penalty and its gradient
#
# The cell computes worked example 1 exactly: the penalty `R`, its gradient `lam * a * theta`, and the total gradient.
#
# **Say it aloud:** "R equals lambda over two times the sum of a j theta j squared; its gradient is lambda a entrywise theta."
#
# **Predict first:** with `lam = 1/2`, what are `R` and the total gradient? Then change `lam` to 1: which entries change?

# %%
theta = [F(2), F(-1), F(3)]
a = [1, 1, 0]                   # <- edit me (the mask: 1 = penalized)
lam = F(1, 2)                   # <- edit me
g = [F(0), F(2), F(4)]

R = lam / 2 * sum(aj * t ** 2 for aj, t in zip(a, theta))
dR = [lam * aj * t for aj, t in zip(a, theta)]
print("R =", R)
print("penalty gradient:", [str(x) for x in dR])
print("total gradient:  ", [str(gj + d) for gj, d in zip(g, dR)])
show("NN10_penalty_objective.png")

# %% [markdown]
# **What to notice.** `R = 5/4` and the total gradient is `(1, 3/2, 4)`. The third coordinate, the excluded bias, keeps its data gradient 4 whatever `lam` is. In the figure, the minimizer `3/(1+lam)` moves toward 0 as `lam` grows.

# %% [markdown]
# ## Step 2: plain SGD, coupled against decoupled, and the wrong order
#
# The cell applies one SGD step three ways: coupled penalty, decay of the old parameters, and "data step, then shrink".
#
# **Say it aloud:** "Theta new equals one minus alpha lambda a, entrywise theta, minus alpha g."
#
# **Predict first:** which two results are equal, and by how much does the third differ in coordinate 2?

# %%
alpha = F(1, 10)                # <- edit me
kappa = alpha * lam
coupled = [t - alpha * (gj + lam * aj * t) for t, gj, aj in zip(theta, g, a)]
decoupled = [(1 - kappa * aj) * t - alpha * gj for t, gj, aj in zip(theta, g, a)]
wrong = [(1 - kappa * aj) * (t - alpha * gj) for t, gj, aj in zip(theta, g, a)]
for name, vec in (("coupled", coupled), ("decoupled", decoupled), ("wrong order", wrong)):
    print(f"{name:12s}", [str(x) for x in vec])
print("difference = alpha^2 lambda a g:", [str(w - c) for w, c in zip(wrong, coupled)])

# %% [markdown]
# **What to notice.** Coupled and decoupled agree exactly: `(19/10, -23/20, 13/5)`. The wrong order differs by `alpha^2 * lam * a * g = (0, 1/100, 0)`. Change `alpha` and watch the difference scale with its square.

# %% [markdown]
# ## Step 3: the first Adam step, coupled and decoupled
#
# The cell computes worked example 4 in exact fractions for both routes.
#
# **Say it aloud:** "Coupled: the penalty enters g, so the moments see it. Decoupled: the moments see only the data gradient, and the decay is a separate subtraction."
#
# **Predict first:** on the first step from zero moments, what are `m_hat` and `v_hat` in terms of `g`?

# %%
b1, b2, eps = F(1, 2), F(3, 4), F(1, 100)


def exact_sqrt(q):
    n, d = math.isqrt(q.numerator), math.isqrt(q.denominator)
    assert F(n, d) ** 2 == q
    return F(n, d)


def first_step(grad):
    m_hat = [(1 - b1) * x / (1 - b1) for x in grad]
    v_hat = [(1 - b2) * x * x / (1 - b2) for x in grad]
    return [alpha * mh / (exact_sqrt(vh) + eps) for mh, vh in zip(m_hat, v_hat)]


lam = F(1, 2)
u_c = first_step([gj + lam * aj * t for gj, aj, t in zip(g, a, theta)])
u_d = first_step(g)
print("coupled theta:  ", [str(t - u) for t, u in zip(theta, u_c)])
print("decoupled theta:", [str(t - u - alpha * lam * aj * t) for t, u, aj in zip(theta, u_d, a)])

# %% [markdown]
# **What to notice.** On the first step `m_hat = g` and `v_hat = g^2`, so the update is `alpha*g/(abs(g)+eps)`, approximately `alpha` times the sign only when `abs(g)` is much larger than `eps`. Coupled: `(192/101, -166/151, 1163/401)`. Decoupled: `(19/10, -4219/4020, 1163/401)`. Only the excluded bias agrees.

# %% [markdown]
# ## Step 4: a weight with no data gradient, a plot you can change
#
# The cell runs 300 Adam steps for one weight that receives no data gradient, under L2 inside Adam and under AdamW, for the values of `lam` you list, and plots the paths.
#
# **Say it aloud:** "Inside Adam the penalty gradient lambda theta is divided by its own running scale, about lambda times the absolute value of theta."
#
# **Predict first:** does the coupled path depend on `lam`? Does the decoupled path?

# %%
lams = [1e-4, 1e-2, 1.0]        # <- edit me
fig, ax = plt.subplots(figsize=(8, 4))
for lam_value, ls in zip(lams, ["-", "--", ":", "-."]):
    ax.plot(lab.zero_gradient_path(lam_value, "coupled"), color="#D55E00", ls=ls, lw=2, label=f"L2 in Adam, λ={lam_value:g}")
    ax.plot(lab.zero_gradient_path(lam_value, "decoupled"), color="#0072B2", ls=ls, lw=2, label=f"AdamW, λ_d={lam_value:g}")
ax.set_xlabel("step")
ax.set_ylabel("weight θ")
ax.set_title("A weight with no data gradient")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
plt.show()
for lam_value in lams:
    print(f"lam = {lam_value:g}: coupled after 300 steps {lab.zero_gradient_path(lam_value, 'coupled')[-1]:.6f}, "
          f"decoupled {lab.zero_gradient_path(lam_value, 'decoupled')[-1]:.6f}")

# %% [markdown]
# **What to notice.** The coupled paths lie on top of each other: about `0.000183` after 300 steps for every `lam` from `1e-4` to 1. The decoupled path is `(1 - 0.01 * lam)^300`. Try `lams = [1e-9, 1e-8, 1e-7]`: once `lam * theta` is near `eps = 1e-8`, the coupled path slows down, because `eps` is no longer negligible.

# %% [markdown]
# ## Step 5: the dropout law, exactly and by sampling
#
# The cell lists the law of `S = M / r`, computes its moments exactly, and checks the mean by drawing many masks.
#
# **Say it aloud:** "The expected value of S is r times one over r plus one minus r times zero, which is one."
#
# **Predict first:** for `r = 0.8`, what are `E[S^2]` and `Var(S)`? About what share of 10 units will be kept in one row?

# %%
r = F(4, 5)                     # <- edit me
law = {1 / r: r, F(0): 1 - r}
ES = sum(p * s for s, p in law.items())
ES2 = sum(p * s * s for s, p in law.items())
print("E[S] =", ES, " E[S^2] =", ES2, " Var(S) =", ES2 - ES ** 2)
rng = np.random.default_rng(0)
draws = (rng.random(100_000) < float(r)) / float(r)
print("sampled mean of S:", round(float(draws.mean()), 4))
print("units kept in five rows of 10:", (rng.random((5, 10)) < float(r)).sum(axis=1).tolist())
show("NN10_dropout_masks.png")

# %% [markdown]
# **What to notice.** For `r = 4/5`: `E[S] = 1`, `E[S^2] = 5/4`, `Var(S) = 1/4`. The sampled mean is close to 1 but not equal. The rows keep different numbers of units; "keep 80 percent" is a probability, not a count.

# %% [markdown]
# ## Step 6: joint masks, the expected loss of a linear score, and a nonlinear output
#
# The cell enumerates the four independent masks of worked example 6, computes the expected loss and gradient, and repeats worked example 7.
#
# **Say it aloud:** "The expected loss is an average of losses, not the loss of the average score."
#
# **Predict first:** the expected loss with `y = 1`, and `E[f(H~)]` against `f(E[H~])` for `f(u) = ReLU(u - 1/2)`.

# %%
h, w, y, r = (F(2), F(-1)), (F(1), F(2)), F(1), F(1, 2)
losses, grads = [], []
for bits in product((0, 1), repeat=2):
    Ht = [m * hj / r for m, hj in zip(bits, h)]
    T = w[0] * Ht[0] + w[1] * Ht[1]
    losses.append((T - y) ** 2 / 2)
    grads.append([(T - y) * x for x in Ht])
print("losses:", [str(x) for x in losses], " mean:", sum(losses) / 4)
print("mean gradient:", [str(sum(gr[j] for gr in grads) / 4) for j in range(2)])
f = lambda u: max(u - F(1, 2), F(0))
print("E[f(H~)] =", (f(F(0)) + f(F(2))) / 2, "  f(E[H~]) =", f(F(1)))
show("NN10_masks_and_nonlinearity.png")

# %% [markdown]
# **What to notice.** The four losses `1/2, 25/2, 9/2, 1/2` average to `9/2`, nine times the unmasked loss `1/2`; the mean gradient is `(2, 3)`. Through the ReLU, `3/4` against `1/2`.

# %% [markdown]
# ## Step 7: a gradient check that holds the mask fixed
#
# The cell builds one tanh bank with dropout, computes `dW1[0, 0]` by the reverse pass with the stored mask, and compares centred differences with the same mask and with fresh masks.
#
# **Say it aloud:** "d H equals d H tilde entrywise times the same stored S."
#
# **Predict first:** which of the two centred differences agrees with the reverse pass?

# %%
rng = np.random.default_rng(0)
X, y_small = rng.standard_normal((4, 3)), rng.standard_normal((4, 1))
W1, W2 = rng.standard_normal((3, 5)), rng.standard_normal((5, 1))
r_float = 0.5                   # <- edit me


def small_loss(W1, S):
    return float((((np.tanh(X @ W1) * S) @ W2 - y_small) ** 2).mean() / 2)


S_stored = (rng.random((4, 5)) < r_float) / r_float
A = np.tanh(X @ W1)
dO = ((A * S_stored) @ W2 - y_small) / len(y_small)
dW1 = X.T @ ((dO @ W2.T) * S_stored * (1 - A ** 2))
E = np.zeros_like(W1)
E[0, 0] = 1.0
step = 1e-6
same = (small_loss(W1 + step * E, S_stored) - small_loss(W1 - step * E, S_stored)) / (2 * step)
fresh = (small_loss(W1 + step * E, (rng.random((4, 5)) < r_float) / r_float)
         - small_loss(W1 - step * E, (rng.random((4, 5)) < r_float) / r_float)) / (2 * step)
print(f"reverse {dW1[0, 0]:+.8f}   same mask {same:+.8f}   fresh masks {fresh:+.2f}")

# %% [markdown]
# **What to notice.** The same-mask difference agrees with the reverse pass to eight decimals; the fresh-mask difference is a huge number that measures the difference between two masks, divided by `2e-6`.

# %% [markdown]
# ## Step 7b: a derivative with respect to retention
#
# The cell checks the lesson’s scalar loss while varying retention. Holding the bit fixed and differentiating the expected loss answer different questions.
#
# **Say it aloud:** "Differentiate the loss and the probabilities when differentiating their weighted sum."
#
# **Predict first:** at theta = 1 and r = 1/2, does the mean fixed-bit derivative equal the derivative of the expected loss?

# %%
from fractions import Fraction as F

r, theta = F(1, 2), F(1)
fixed_derivatives = [-F(M) ** 2 * theta ** 2 / r ** 3 for M in (0, 1)]
mean_fixed = (1 - r) * fixed_derivatives[0] + r * fixed_derivatives[1]
losses = [(F(M) * theta / r) ** 2 / 2 for M in (0, 1)]
probability_term = losses[1] - losses[0]  # d(r)/dr = 1; d(1-r)/dr = -1
expected_derivative = -theta ** 2 / (2 * r ** 2)
print("fixed-bit derivatives M=0, M=1:", [str(d) for d in fixed_derivatives])
print("mean fixed-bit derivative:", mean_fixed)
print("term from changing mask probabilities:", probability_term)
print("derivative of expected loss:", expected_derivative)
print("two terms agree with direct derivative:", mean_fixed + probability_term == expected_derivative)

# %% [markdown]
# **What to notice.** The fixed-bit derivatives are 0 and -8, with mean -4. The changing probabilities contribute +2, so the derivative of expected loss is -2. The parameter reverse pass above treats retention as fixed.

# %% [markdown]
# ## Step 8: the patience rule, step by step
#
# The cell runs the chapter's stopping policy on any list of validation values.
#
# **Say it aloud:** "Strict decrease improves; a tie or a rise adds one bad check; stop after patience bad checks in a row and return the best epoch."
#
# **Predict first:** with the chapter's values and patience 2, at which epoch does it stop, and which epoch does it select?

# %%
values = [F(1, 2), F(2, 5), F(2, 5), F(9, 20), F(7, 20)]   # <- edit me
patience = 2                                               # <- edit me

best_value, best_epoch, bad = None, None, 0
for epoch, value in enumerate(values, start=1):
    if not math.isfinite(value):
        print(f"failed_policy: epoch {epoch}, retained value {value}, best {best_epoch}, bad {bad}")
        break
    if best_value is None or value < best_value:
        best_value, best_epoch, bad = value, epoch, 0
    else:
        bad += 1
    print(f"epoch {epoch}: value {value}, best epoch {best_epoch}, bad checks {bad}")
    if bad >= patience:
        print("stop; select epoch", best_epoch)
        break
else:
    print("budget reached; select epoch", best_epoch)

# %% [markdown]
# **What to notice.** Nonfinite checks print the failed observation and prior best/bad state, then stop without updating either. Patience 2 stops after epoch 4 and selects epoch 2; epoch 5 is never read. Patience 3 reads epoch 5 and selects it. Neither is "right": they are two policies, and the choice must be made before the run.

# %% [markdown]
# ## Step 8b: online selection can bias validation in either direction
#
# The cell enumerates two equally likely validation rows using the same early_stopping function as lesson NN10-21. The five predictors are fixed before validation, but the observed prefix depends on validation.
#
# **Say it aloud:** "The selected validation value is a selection measurement; its bias need not be optimistic."
#
# **Predict first:** which epoch does patience 2 select on A and on B? Is the mean selected validation loss below or above the mean population risk?

# %%
from fractions import Fraction as F
import math


def early_stopping(values, patience, max_epochs):
    """values[e - 1] is the validation loss after epoch e. Strict decrease; a tie counts as bad.
    Returns (stop epoch, best epoch, trace, status); reads no value after stopping or failure."""
    best_value, best_epoch, bad, trace = None, None, 0, []
    for epoch in range(1, max_epochs + 1):
        value = values[epoch - 1]                       # the check after this epoch
        if not math.isfinite(value):
            trace.append((epoch, value, best_epoch, bad, "nonfinite; policy failed"))
            return epoch, best_epoch, trace, "failed_policy"
        if best_value is None or value < best_value:
            best_value, best_epoch, bad = value, epoch, 0
            action = "new best"
        else:
            bad += 1
            action = "tie, keep earlier" if value == best_value else "worse"
        trace.append((epoch, value, best_epoch, bad, action))
        if bad >= patience:
            return epoch, best_epoch, trace, "patience"
    return max_epochs, best_epoch, trace, "budget"


# One independent validation row: A or B with probability one half each.
loss_A = [49, 50, 50, 0, 5]
loss_B = [51, 50, 49, 4, 5]
risks = [F(a + b, 2) for a, b in zip(loss_A, loss_B)]
print("population risks:", [str(value) for value in risks])
selected_values, selected_risks = [], []
for label, values in (("A", loss_A), ("B", loss_B)):
    stop, best, trace, status = early_stopping(values, patience=2, max_epochs=5)
    value, risk = F(values[best - 1]), risks[best - 1]
    selected_values.append(value)
    selected_risks.append(risk)
    print(f"{label}: stop {stop}, select {best}, validation {value}, population risk {risk}")
mean_value = sum(selected_values) / 2
mean_risk = sum(selected_risks) / 2
print("mean selected validation:", mean_value)
print("mean selected population risk:", mean_risk)
print("bias (validation minus risk):", mean_value - mean_risk)

# %% [markdown]
# **What to notice.** A stops at epoch 3 and selects epoch 1; B reaches epoch 5 and selects epoch 4. Mean selected validation is 53/2, while mean population risk is 26: bias +1/2. This counterexample does not negate the measured optimism on the lesson’s noisy regression task.

# %% [markdown]
# ## Step 9: the overfitting experiment, every check
#
# The cell trains the network with no remedy and prints every validation check of the early-stopping run with patience 10, including the first plateau.
#
# **Say it aloud:** "Training loss trends down with temporary increases; validation loss falls, reaches its lowest value, and rises."
#
# **Predict first:** at which step is the validation loss lowest, and how high does the bad-check count climb on the early plateau?

# %%
run = lab.train_with_stopping(patience=10)                 # <- edit me (patience)
if run["status"] == "failed_policy":
    raise RuntimeError("nonfinite validation; inspect the retained run dictionary")
for t, tr, va, best_step, bad in run["checks"]:
    print(f"step {t:4d}  train {tr:.4f}  validation {va:.4f}  best step {best_step:4d}  bad checks {bad}")
print("stopped after step", run["terminal_step"], "; selected step", run["best_step"])
show("NN10_overfitting_baseline.png")
show("NN10_early_stopping.png")

# %% [markdown]
# **What to notice.** The returned selected and terminal arrays are parameter snapshots. They omit Adam's moments and cannot resume training exactly. Steps 40 to 100 do not improve on step 20, so the bad count reaches 4 before the curve starts to fall at step 120. The lowest value, 0.0593, is at step 240; ten bad checks later, after step 440, the run stops. Set `patience=3` and the run stops after step 80, selecting step 20.

# %% [markdown]
# ## Step 10: each remedy alone, a plot you can change
#
# The cell trains the network with each remedy at a strength you choose and plots the validation curves on one axis.
#
# **Say it aloud:** "The penalty changes the objective, the decay changes the update, dropout changes the forward function, early stopping changes when we stop."
#
# **Predict first:** which remedy keeps the validation curve lowest at step 3000, and which has the smallest gap?

# %%
settings = [("none", 0.0), ("l2", 0.001), ("adamw", 1.0), ("dropout", 0.8)]   # <- edit me (strengths)
fig, ax = plt.subplots(figsize=(8, 4))
for remedy, strength in settings:
    params, history = lab.train(remedy, strength)
    ax.semilogy([row[0] for row in history], [row[2] for row in history], lw=2, label=f"{remedy} {strength:g}")
    print(f"{remedy:8s} {strength:<6g} train {history[-1][1]:.4f}  validation {history[-1][2]:.4f}  gap {history[-1][2] - history[-1][1]:.4f}")
ax.set_xlabel("Adam step")
ax.set_ylabel("validation loss (log scale)")
ax.set_title("Validation loss with each remedy alone")
ax.legend()
ax.grid(alpha=0.3, which="both")
plt.show()
show("NN10_coupled_vs_decoupled.png")
show("NN10_remedies.png")

# %% [markdown]
# **What to notice.** With no remedy the validation loss climbs to about 0.20; each remedy at these strengths keeps it below 0.09. Try a strength ten times larger for each remedy: the training loss rises and the validation loss rises with it. A small gap with high losses alone does not distinguish underfitting, noise or optimization failure.
#
# The third and fourth decimals of the `none`, `l2` and `adamw` lines depend on the machine. The stored output comes from an x86_64 processor (2026-12-08); an aarch64 machine printed, for the same three runs in the lesson, validation 0.2032, 0.0774 and 0.0846 instead of 0.2016, 0.0773 and 0.0834. The same sums are added in another order, each result is rounded, and 3000 steps of training feed each difference into the next step (the lesson's note after NN10-03 explains it). The statements above hold on both machines; the digits do not.

# %% [markdown]
# ## Try it 1
#
# By hand: `theta = (1, -2, 1/2, 4)`, mask `(1, 1, 1, 0)`, `lam = 1/5`, `g = (3, 0, -1, 2)`. Compute `R` and the total gradient, then check here.

# %%
theta1, a1, lam1, g1 = [F(1), F(-2), F(1, 2), F(4)], [1, 1, 1, 0], F(1, 5), [F(3), F(0), F(-1), F(2)]
print("R =", lam1 / 2 * sum(aj * t ** 2 for aj, t in zip(a1, theta1)))
print("total gradient:", [str(gj + lam1 * aj * t) for gj, aj, t in zip(g1, a1, theta1)])

# %% [markdown]
# **Worked answer.** Selected squares `1 + 4 + 1/4 = 21/4`; `R = (1/10)(21/4) = 21/40`. Penalty gradient `(1/5, -2/5, 1/10, 0)`; total `(16/5, -2/5, -9/10, 2)`.

# %% [markdown]
# ## Try it 2
#
# How small must `lam` be before L2 inside Adam stops moving a weight with no data gradient by about `alpha` on its first step from zero moments? Predict from `u = alpha * g / (|g| + eps)` with `g = lam * theta`, then measure the first step.

# %%
for lam_value in (1e-4, 1e-7, 1e-8, 1e-9, 1e-10):
    first = 1.0 - lab.zero_gradient_path(lam_value, "coupled", steps=1)[-1]
    print(f"lam = {lam_value:g}: first step {first:.3e}   alpha * lam / (lam + eps) = {0.01 * lam_value / (lam_value + 1e-8):.3e}")

# %% [markdown]
# **Worked answer.** The first step is `alpha * lam / (lam + eps)`: approximately `0.01` while `lam` is much larger than `1e-8`, half of that at `lam = 1e-8`, and about `0.01 * lam / 1e-8` below it. Only near `eps` does the coupled penalty's strength begin to matter.

# %% [markdown]
# ## Try it 3
#
# The Transformer uses drop probability 0.1. Give `r`, the values of `S`, and `Var(S)`. Then enumerate the effective masks for `x=(0,0)`, `F(x)=(1,0)` to compare the mean normalized row with the normalization of its mean. Use unit gains, zero shifts and `eps=1/4` for readable arithmetic; this epsilon is not PyTorch's default.
#
# **Say it aloud:** "Normalize each possible row, then average; compare that with normalizing the mean row."
#
# **Predict first:** will the residual input mean agree exactly, and will the normalized output means agree?

# %%
from fractions import Fraction as F
import math

r, eps = F(9, 10), F(1, 4)  # <- edit me (0 < r <= 1, eps > 0)
x, branch = (F(0), F(0)), (F(1), F(0))


def norm(row):
    mean = sum(row) / len(row)
    centered = [z - mean for z in row]
    variance = sum(z * z for z in centered) / len(row)
    return [float(z) / math.sqrt(float(variance + eps)) for z in centered]


mean_input, mean_output = [F(0), F(0)], [0.0, 0.0]
for bit, probability in ((0, 1 - r), (1, r)):
    # The second branch entry is zero; its independent mask has no effect.
    row = [x[j] + bit * branch[j] / r for j in range(2)]
    normalized = norm(row)
    mean_input = [old + probability * z for old, z in zip(mean_input, row)]
    mean_output = [old + float(probability) * z for old, z in zip(mean_output, normalized)]
    print(f"M1={bit}: probability {probability}, row {[str(z) for z in row]}, "
          f"LayerNorm {[round(z, 6) for z in normalized]}")
evaluation = [a + b for a, b in zip(x, branch)]
print("mean input equals evaluation input:", mean_input == evaluation)
print("mean LayerNorm:", [round(z, 6) for z in mean_output])
print("LayerNorm of mean:", [round(z, 6) for z in norm(mean_input)])
print("first coordinate from hand formulas:", round(9 / math.sqrt(181), 6), round(1 / math.sqrt(2), 6))

# %% [markdown]
# **Worked answer / What to notice.** `r=9/10`, `S` is 0 or `10/9`, and `Var(S)=1/9`. The second branch entry is zero, so only the first bit matters. A kept row `(10/9,0)` has mean `5/9`, variance `25/81`, and denominator `sqrt(181)/18`; its normalized first coordinate is `10/sqrt(181)`. Averaging gives `9/sqrt(181) ≈ 0.668965`. The mean input `(1,0)` has mean `1/2` and variance `1/4`; normalizing it gives first coordinate `1/sqrt(2) ≈ 0.707107`. The input means agree exactly, but the output means differ without sampling error. Lesson Problem 7 gives every hand step. This example supplies no bound on a full Transformer's approximation error.

# %% [markdown]
# ## Try it 4
#
# Add a minimum improvement `delta` to the patience rule: a check improves only if `value < best - delta`. Run it on the chapter's values with `delta = 1/20` and patience 2.

# %%
delta = F(1, 20)                # <- edit me
best_value, best_epoch, bad = None, None, 0
for epoch, value in enumerate([F(1, 2), F(2, 5), F(2, 5), F(9, 20), F(7, 20)], start=1):
    if not math.isfinite(value):
        print(f"failed_policy: epoch {epoch}, retained value {value}, best {best_epoch}, bad {bad}")
        break
    if best_value is None or value < best_value - delta:
        best_value, best_epoch, bad = value, epoch, 0
    else:
        bad += 1
    print(f"epoch {epoch}: value {value}, best epoch {best_epoch}, bad checks {bad}")
    if bad >= 2:
        print("stop; select epoch", best_epoch)
        break

# %% [markdown]
# **Worked answer.** `2/5 < 1/2 - 1/20 = 9/20` holds, so epoch 2 still improves. Epochs 3 and 4 do not improve on `2/5 - 1/20 = 7/20`, so the run stops after epoch 4 and selects epoch 2, as before. A larger `delta`, such as `1/5`, would make epoch 2 a bad check too and stop after epoch 3 with epoch 1 selected. The chapter's note applies: with `delta > 0` you must also define whether the checkpoint is replaced by a smaller value that does not pass the threshold.

# %% [markdown]
# ## Try it 5
#
# Does more data shrink the gap with no remedy? Predict, then train on 48 rows instead of 12 (validation and test stay the same size).

# %%
n_train = 48                    # <- edit me
noise = 0.3                     # <- edit me
original_make_task = lab.make_task
lab.make_task = lambda seed=0, n_val=200: original_make_task(seed, n_train=n_train, n_val=n_val, noise=noise)
params, history = lab.train("none")
lab.make_task = original_make_task
print(f"{n_train} training rows: train {history[-1][1]:.4f}  validation {history[-1][2]:.4f}  gap {history[-1][2] - history[-1][1]:.4f}")

# %% [markdown]
# **Worked answer.** With 48 rows the validation loss at step 3000 is 0.1082 against 0.2016 with 12 rows, and the gap 0.0974 against 0.2015: about half. (These are the digits of the machine that stored this output, an x86_64 processor; the 12-row run printed 0.2032 on an aarch64 machine, and the 48-row run may differ in its later digits there too. "About half" is the result.) It is still far above the 0.0496 of the true curve, so 48 rows still overfit this network without a remedy. More data is the remedy every other remedy imitates, but four times more data did not remove the problem here. Change `noise` to see how the gap depends on it.
