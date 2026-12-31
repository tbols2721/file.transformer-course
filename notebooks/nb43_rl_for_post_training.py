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
# # Notebook 43: The mathematics of RL for post-training, by hand and by autograd
#
# Companion to [Chapter 43: Reinforcement learning for post-training](../tutorial/43_rl_for_post_training.md).
# The functions come from `code/rl/`: `reinforce_loss`, `distribution_stats` and `leave_one_out` (`policy_gradient.py`), `gae` and `clipped_surrogate` (`ppo_min.py`), `group_normalize` and `grpo_loss` (`grpo_min.py`), and the six-token `TinyPolicy` with its `probe` printouts and `train_reinforce` loop (`toy_env.py`). The notebook imports them (nothing is copied) and rebuilds each formula by hand next to them.
#
# **What you can tinker with**
# - a three-armed bandit: its logits and the reward of each arm
# - the expected reward `J` and the REINFORCE gradient `p_j (R_j - J)`, checked against autograd and against a Monte Carlo average of `reinforce_loss`
# - the baseline: the variance of the gradient estimate with no baseline, with `b = J`, and with the variance-optimal `b*`
# - GAE on a five-step trajectory: the rewards, the critic's values, `gamma` and `lambda`
# - the PPO clipped objective: the advantage, the clip width `epsilon` and the range of probability ratios
# - one GRPO group: its rewards, normalised by hand and by `group_normalize`, and the leave-one-out alternative
# - a short REINFORCE run on the six-token toy with your choice of KL coefficient `beta`
#
# Every value you can change is marked `# <- edit me`. Change it and re-run from that cell down.
#
# **Run time:** a few seconds on a laptop CPU; the last cell prints the measured time. Nothing is written to disk. The chapter's outputs were recorded on the DGX Spark; the arithmetic probes are deterministic and print the same here, while the short training run draws different random numbers on a CPU than on the GPU, so its last digits differ from the chapter's GPU table.
#
# **How to use each step.** Each code cell is preceded by a plain-words description, a **Say it aloud** line and a **Predict first** prompt. Write your prediction down before running. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the chapter's code
#
# The files in `code/rl/` import each other by plain name (`from policy_gradient import ...`), so we put that folder on Python's search path and import them as modules.
#
# **Say it aloud:** `sys.path.insert(0, "../code/rl")` is "look in the chapter's RL folder first when importing".
#
# **Predict first:** does importing `toy_env` train anything or write a file? (Its training and file writing live behind `if __name__ == "__main__":`.)

# %%
import sys
sys.path.insert(0, "../code/rl")
sys.path.insert(0, ".")

import math
import time
from copy import deepcopy

import numpy as np
import torch
import matplotlib.pyplot as plt

import policy_gradient as pg
import ppo_min
import grpo_min
import toy_env

torch.set_num_threads(4)
T_START = time.time()
np.set_printoptions(precision=4, suppress=True)
# %matplotlib inline
print("imported:", pg.reinforce_loss.__name__, ppo_min.gae.__name__, ppo_min.clipped_surrogate.__name__,
      grpo_min.group_normalize.__name__, toy_env.TinyPolicy.__name__)

# %% [markdown]
# **What to notice:** only definitions were loaded. Every number below is computed in this notebook.

# %% [markdown]
# ## Step 1: a three-armed bandit policy as a softmax over logits (§43.1)
#
# A **bandit** is the smallest RL problem: one decision, no state. The policy picks arm `a`, `b` or `c` with probabilities `p = softmax(z)`, where `z` are three logits. Each arm has a fixed reward `R`. The **expected reward** is `J = sum_j p_j R_j`. In a language model the arms are vocabulary tokens and the logits come from the network.
#
# We start from the chapter's numbers: logits chosen so that `p = [0.5, 0.3, 0.2]`, rewards `R = [2, 0, -1]`.
#
# **Say it aloud:** `p = exp(z) / sum(exp(z))` is "each probability is e to its logit, divided by the sum of e to every logit". `J = p @ R` is "J is the probability-weighted average reward".
#
# **Predict first:** compute `J = 0.5*2 + 0.3*0 + 0.2*(-1)` on paper.

# %%
z_values = [math.log(0.5), math.log(0.3), math.log(0.2)]    # <- edit me: the three logits
R_values = [2.0, 0.0, -1.0]                                  # <- edit me: the reward of each arm
arms = ["a", "b", "c"]

exps = [math.exp(v) for v in z_values]
total = sum(exps)
p_hand = [e / total for e in exps]
J_hand = sum(pj * Rj for pj, Rj in zip(p_hand, R_values))
for name, v, e, pj, Rj in zip(arms, z_values, exps, p_hand, R_values):
    print(f"arm {name}: z = {v:+.4f}  e^z = {e:.4f}  p = e^z / {total:.4f} = {pj:.4f}  R = {Rj:+.1f}  p*R = {pj * Rj:+.4f}")
print(f"J = sum of p*R = {J_hand:.4f}")

z = torch.tensor(z_values, dtype=torch.float64, requires_grad=True)
R = torch.tensor(R_values, dtype=torch.float64)
p = z.softmax(-1)
J = p @ R
print(f"\ntorch: p = {p.detach().numpy()}, J = {J.item():.4f}")
print("\nthe chapter's probe 1, for comparison:")
toy_env.probe(1)

# %% [markdown]
# **What to notice:** `J` is an *expectation* over the policy's own samples, not the reward of any one sample (no arm pays 0.8). The probe also shows that a trajectory's probability is a product of per-step probabilities, and its log-probability a sum.

# %% [markdown]
# ## Step 2: the REINFORCE gradient `p_j (R_j - J)` by hand, checked against autograd (§43.2)
#
# To raise `J` we need `dJ/dz_j`. The softmax derivative gives `d log p_i / d z_j = 1[i = j] - p_j`, and combining it with `J = sum_i p_i R_i` gives the clean result `dJ/dz_j = p_j (R_j - J)`: an arm's logit should rise if its reward beats the average, in proportion to how often it is picked.
#
# **Say it aloud:** "the gradient for logit j is p j times R j minus J".
#
# **Predict first:** which logit gets a positive gradient? Which gets the most negative one?

# %%
grad_hand = [pj * (Rj - J_hand) for pj, Rj in zip(p_hand, R_values)]
grad_auto = torch.autograd.grad(J, z, retain_graph=True)[0]
for name, pj, Rj, g in zip(arms, p_hand, R_values, grad_hand):
    print(f"dJ/dz_{name} = {pj:.4f} x ({Rj:+.1f} - {J_hand:.4f}) = {g:+.4f}")
print("by hand :", np.round(grad_hand, 6))
print("autograd:", np.round(grad_auto.numpy(), 6))
print(f"sum of the gradient = {sum(grad_hand):+.2e} (adding the same number to every logit changes nothing)")

# %% [markdown]
# **What to notice:** the hand formula and autograd agree to rounding. The gradient sums to zero because softmax ignores a common shift of all logits.
#
# ### 2b. The score-function estimator: we never differentiate the sample
#
# In practice we cannot enumerate every response. REINFORCE samples an arm `i`, keeps it fixed, and uses `R_i * grad log p_i` as the gradient. For one sampled arm, `grad log p_i` with respect to the logits is `onehot(i) - p`. Averaging over arms with weights `p_i` recovers the exact gradient. Then `pg.reinforce_loss` does the same with real samples: its gradient is a Monte Carlo estimate.
#
# **Say it aloud:** "one sample's gradient is its reward times one-hot of the sample minus p".
#
# **Predict first:** the single-sample gradient for arm `a` is `2 * ([1,0,0] - p)`. Is it equal to the exact gradient? Is its average over arms?

# %%
P = p.detach()
scores = torch.eye(3, dtype=torch.float64) - P                    # row i = grad log p_i = onehot(i) - p
per_arm = R[:, None] * scores                                     # row i = R_i (onehot(i) - p)
print("per-arm sample gradients R_i (onehot(i) - p):")
for name, row in zip(arms, per_arm):
    print(f"   sampled {name}: {row.numpy()}")
print("weighted average sum_i p_i R_i (onehot(i) - p):", (P[:, None] * per_arm).sum(0).numpy())

n_samples = 4000                                                  # <- edit me: Monte Carlo sample size
torch.manual_seed(0)
actions = torch.multinomial(P, n_samples, replacement=True)       # (N,) sampled arms, no graph
z_mc = z.detach().clone().requires_grad_(True)
logp = z_mc.log_softmax(-1)[actions][:, None]                     # (N, 1): selected log-probability, T = 1
loss = pg.reinforce_loss(logp, R[actions])                        # -(logp * R).mean()
loss.backward()
print(f"\nreinforce_loss on {n_samples} samples: estimated dJ/dz = {(-z_mc.grad).numpy()} (exact {grad_auto.numpy()})")

# %% [markdown]
# **What to notice:** a single sample's gradient is far from the exact one (sampled `a` pushes `a` up by much more than 0.6), but the probability-weighted average is exact, and the Monte Carlo estimate from `reinforce_loss` lands close to it. The loss has a minus sign because optimizers minimise, and `reinforce_loss` detaches the reward so no gradient flows into the checker.

# %% [markdown]
# ## Step 3: variance with and without a baseline (§43.2)
#
# Subtracting a baseline `b` from the reward leaves the expected gradient unchanged, because `sum_i p_i (onehot(i) - p) = 0`. It changes the **variance**: how far single-sample gradients scatter around the mean. We enumerate the three arms exactly and compute the variance trace (the sum of the three coordinate variances) for `b = 0`, `b = J`, and the variance-optimal constant `b* = E[R ||g||^2] / E[||g||^2]`.
#
# **Say it aloud:** "the advantage is reward minus baseline; the baseline shifts every sample's push by the same amount in the direction of its score".
#
# **Predict first:** the usual advice is "subtract the mean reward". Will `b = J` give the smallest variance here?

# %%
sq = scores.square().sum(-1)                                       # ||g_i||^2 for each arm
b_star = float((P * R * sq).sum() / (P * sq).sum())
extra_b = 1.5                                                      # <- edit me: try any other baseline
rows = []
for label, b in [("b = 0", 0.0), ("b = J", J_hand), ("b = b*", b_star), (f"b = {extra_b}", extra_b)]:
    samples = (R - b)[:, None] * scores                            # (3 arms, 3 logits)
    mean = (P[:, None] * samples).sum(0)
    var_trace = float((P[:, None] * (samples - mean).square()).sum())
    rows.append((label, b, var_trace))
    print(f"{label:9s} (b = {b:.4f}): mean gradient {mean.numpy()}  variance trace {var_trace:.6f}")
print("\nthe chapter's probe 2 (b = 0, 0.8 and b*):")
toy_env.probe(2)

bs = np.linspace(-1, 2.5, 141)
vt = [float((P[:, None] * (((R - b)[:, None] * scores) - (P[:, None] * ((R - b)[:, None] * scores)).sum(0)).square()).sum()) for b in bs]
fig, ax = plt.subplots(figsize=(5, 2.8))
ax.plot(bs, vt); ax.axvline(J_hand, ls="--", color="gray", label="b = J"); ax.axvline(b_star, ls=":", color="k", label="b*")
ax.set_xlabel("baseline b"); ax.set_ylabel("variance trace"); ax.legend(frameon=False)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice:** every row has the same mean gradient (the baseline is unbiased), but the variance differs. Here `b = J` is *worse* than no baseline, and `b*` is the minimum of the parabola. "Subtract the mean reward" is a good practical habit, not a theorem.
#
# ### 3b. A self-including group mean shrinks the gradient
#
# GRPO-style baselines use the mean of the *same* group, which includes the sample itself. The chapter's test enumerates a two-armed policy with `G = 2` and finds the expected gradient multiplied by `(G-1)/G`. The leave-one-out baseline (`pg.leave_one_out`, the mean of the *other* samples) removes that shrinkage. Here we enumerate all `3 x 3` ordered pairs of our bandit.
#
# **Say it aloud:** "leave-one-out: each sample is compared with the average of the others".
#
# **Predict first:** with `G = 2`, what fraction of the exact gradient does the self-including mean recover?

# %%
exact = P * (R - P @ R)
tot_self = torch.zeros(3, dtype=torch.float64)
tot_loo = torch.zeros(3, dtype=torch.float64)
for i in range(3):
    for j in range(3):
        w = P[i] * P[j]
        pair = torch.stack([R[i], R[j]])
        self_adv = pair - pair.mean()
        loo_adv = pg.leave_one_out(pair[None])[0]
        tot_self += w * (self_adv[0] * scores[i] + self_adv[1] * scores[j]) / 2
        tot_loo += w * (loo_adv[0] * scores[i] + loo_adv[1] * scores[j]) / 2
print("exact gradient            :", exact.numpy())
print("self-including mean, G = 2:", tot_self.numpy(), " ratio", (tot_self / exact).numpy())
print("leave-one-out,       G = 2:", tot_loo.numpy(), " ratio", (tot_loo / exact).numpy())

# %% [markdown]
# **What to notice:** the self-including baseline recovers exactly `(G-1)/G` of the gradient; leave-one-out recovers all of it. Both point the same way, so this is a scale effect, but it is why the chapter calls GRPO "a practical relative surrogate", not the unbiased-baseline theorem.

# %% [markdown]
# ## Step 4: GAE on a five-step trajectory (§43.4)
#
# A **critic** `V(s_t)` predicts the return from each state. The **TD residual** `delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)` is "what arrived now plus what I now expect, minus what I expected before". **GAE** mixes these residuals: `A_t = delta_t + gamma * lambda * A_{t+1}`, computed backwards from the last step. `lambda = 0` trusts the critic (one residual); `lambda = 1` uses the full observed return minus the value.
#
# **Say it aloud:** "the advantage at t is this step's surprise plus gamma lambda times the next step's advantage".
#
# **Predict first:** with the terminal reward 1 and the values below, is `A_0` bigger at `lambda = 0` or at `lambda = 1`?

# %%
rewards5 = [0.0, 0.0, 0.0, 0.0, 1.0]            # <- edit me: r_0 .. r_4 (reward only at the end, as for a checked answer)
values6 = [0.3, 0.4, 0.5, 0.6, 0.7, 0.0]        # <- edit me: V(s_0) .. V(s_4), then V(terminal) = 0
gamma, lam = 1.0, 0.95                           # <- edit me

T5 = len(rewards5)
deltas = [rewards5[t] + gamma * values6[t + 1] - values6[t] for t in range(T5)]
adv_hand = [0.0] * T5
tail = 0.0
for t in reversed(range(T5)):
    tail = deltas[t] + gamma * lam * tail
    adv_hand[t] = tail
print(f"{'t':>2} {'r_t':>5} {'V(s_t)':>7} {'V(s_t+1)':>9} {'delta_t':>8} {'A_t (GAE)':>10} {'target A+V':>11}")
for t in range(T5):
    print(f"{t:2d} {rewards5[t]:5.2f} {values6[t]:7.2f} {values6[t + 1]:9.2f} {deltas[t]:+8.4f} {adv_hand[t]:+10.4f} {adv_hand[t] + values6[t]:11.4f}")

adv_fn, target_fn = ppo_min.gae(torch.tensor([rewards5]), torch.tensor([values6]), gamma=gamma, lam=lam)
print("\nppo_min.gae advantages:", np.round(adv_fn[0].numpy(), 4))
print("ppo_min.gae targets   :", np.round(target_fn[0].numpy(), 4))

G_t = [sum(gamma ** (k - t) * rewards5[k] for k in range(t, T5)) for t in range(T5)]
a1, _ = ppo_min.gae(torch.tensor([rewards5]), torch.tensor([values6]), gamma=gamma, lam=1.0)
a0, _ = ppo_min.gae(torch.tensor([rewards5]), torch.tensor([values6]), gamma=gamma, lam=0.0)
print("\nlambda = 1: A_t =", np.round(a1[0].numpy(), 4), " vs G_t - V(s_t) =", np.round([G_t[t] - values6[t] for t in range(T5)], 4))
print("lambda = 0: A_t =", np.round(a0[0].numpy(), 4), " vs delta_t     =", np.round(deltas, 4))

lams = np.linspace(0, 1, 51)
a0s = [float(ppo_min.gae(torch.tensor([rewards5]), torch.tensor([values6]), gamma=gamma, lam=float(l))[0][0, 0]) for l in lams]
fig, ax = plt.subplots(figsize=(5, 2.8))
ax.plot(lams, a0s); ax.axvline(lam, ls="--", color="gray")
ax.set_xlabel("lambda"); ax.set_ylabel("A_0 (GAE)"); ax.set_title(f"advantage of the first step, gamma = {gamma}")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice:** the hand recursion equals `ppo_min.gae`. At `lambda = 1` the advantage is the observed return minus the value; at `lambda = 0` it is the one-step residual. In between it slides smoothly. The chapter's probe 4 measures the other side of this choice: larger `lambda` depends less on a wrong critic but carries more reward noise.

# %% [markdown]
# ## Step 5: the PPO clipped objective, tabulated (§43.5)
#
# PPO reuses a batch for several updates. Each sampled token's term is reweighted by the ratio `rho = pi_new / pi_old`, and the objective is `min(rho * A, clip(rho, 1 - eps, 1 + eps) * A)`. The `min` picks the pessimistic value.
#
# **Say it aloud:** "take the smaller of the ratio times the advantage and the clipped ratio times the advantage".
#
# **Predict first:** for `A = +2` and `rho = 1.5`, which term wins the `min`? For `A = -2` and `rho = 1.5`?

# %%
eps = 0.2                                        # <- edit me: clip width
advs = [2.0, -2.0]                               # <- edit me: advantages to tabulate
ratios = [0.5, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0]   # <- edit me
print(f"{'ratio':>6} | " + " | ".join(f"A={a:+.0f}: raw   clipped  by hand  fn     grad" for a in advs))
for rho in ratios:
    cells = []
    for a in advs:
        raw = rho * a
        hand = min(rho * a, min(max(rho, 1 - eps), 1 + eps) * a)
        new_logp = torch.tensor(math.log(rho), requires_grad=True)
        out = ppo_min.clipped_surrogate(new_logp, torch.tensor(0.0), torch.tensor(a), epsilon=eps)
        out.backward()
        cells.append(f"{raw:+6.2f} {min(max(rho, 1 - eps), 1 + eps) * a:+7.2f} {hand:+8.2f} {out.item():+6.2f} {new_logp.grad.item():+6.2f}")
    print(f"{rho:6.2f} | " + " | ".join(cells))

rr = torch.linspace(0.01, 2, 200)
fig, axes = plt.subplots(1, len(advs), figsize=(4.2 * len(advs), 2.8))
for ax, a in zip(np.atleast_1d(axes), advs):
    ax.plot(rr, rr * a, "--", label="unclipped rho*A")
    ax.plot(rr, ppo_min.clipped_surrogate(rr.log(), torch.zeros_like(rr), torch.full_like(rr, a), epsilon=eps), label="PPO")
    ax.axvline(1 - eps, color="gray", alpha=.4); ax.axvline(1 + eps, color="gray", alpha=.4)
    ax.set_xlabel("probability ratio rho"); ax.set_title(f"advantage {a:+g}"); ax.legend(frameon=False, fontsize=7)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice:** the "grad" column is the derivative of the objective with respect to the new log-probability. With positive advantage it becomes zero above `1 + eps`: once the token is already 20% more likely, there is no further incentive. With negative advantage it becomes zero below `1 - eps`. But a harmful move (negative advantage, ratio above 1) is never clipped: the objective keeps falling. Exactly at a boundary (ratio 0.8 or 1.2 with `eps = 0.2`) the two branches of the `min` are equal and torch splits the gradient between them, which is why those rows show half the slope. Compare with the chapter's probe 5 rows for ratios 0.6, 0.8, 1.0, 1.2, 1.5.

# %% [markdown]
# ## Step 6: one GRPO group-normalised advantage (§43.6)
#
# GRPO samples `G` responses to one prompt and uses `A_i = (R_i - mean) / (s_R + eps)`, with the sample standard deviation `s_R` (divide by `G - 1`). We compute it by hand and with `grpo_min.group_normalize`, and put the leave-one-out advantage next to it.
#
# **Say it aloud:** "the advantage is the reward's distance from the group mean, in units of the group's sample standard deviation".
#
# **Predict first:** for the chapter's group `[1, 1, 0, 0]`, what is the sample standard deviation? What are the advantages?

# %%
group = [1.0, 1.0, 0.0, 0.0]                    # <- edit me: rewards of one group (G >= 2)
G = len(group)
mean = sum(group) / G
s_R = math.sqrt(sum((r - mean) ** 2 for r in group) / (G - 1))
adv_g_hand = [(r - mean) / (s_R + 1e-6) for r in group]
print(f"mean = {mean:.4f}; sample std s_R = sqrt(sum (R - mean)^2 / (G - 1)) = {s_R:.4f}")
print("by hand             :", np.round(adv_g_hand, 4))
print("group_normalize     :", np.round(grpo_min.group_normalize(torch.tensor([group]))[0].numpy(), 4))
print("leave_one_out (raw) :", np.round(pg.leave_one_out(torch.tensor([group]))[0].numpy(), 4))
print("\nthe chapter's probe 6:")
toy_env.probe(6)

# %% [markdown]
# **What to notice:** the hand numbers match the probe's first group. The advantages are symmetric because half the group succeeded. The leave-one-out version is not divided by a standard deviation, so its scale differs. The probe's second (tied) group gives all zeros: no contrast, no signal. The probe's last line is about KL estimators, which the chapter explains in the same section.
#
# ### 6b. The masked GRPO loss gives padding zero gradient
#
# `grpo_loss` averages each response's token terms over its real length `L_i`, using a mask. The chapter's probe 9 checks the gradient on two responses of lengths 2 and 3.
#
# **Say it aloud:** "each response's tokens share its advantage, divided by its own length".
#
# **Predict first:** what gradient does each real token of response 1 (length 2, advantage +1) get? (Two responses: the outer mean divides by 2, the inner mean by 2.)

# %%
new = torch.zeros(2, 4, requires_grad=True)                     # log-ratio 0 -> ratio 1 at every token
mask = torch.tensor([[1., 1., 0., 0.], [1., 1., 1., 0.]])       # <- edit me: which tokens are real
adv2 = torch.tensor([1., -1.])                                  # <- edit me: one advantage per response
loss2 = grpo_min.grpo_loss(new, new.detach(), adv2, mask, torch.zeros_like(new), beta=0.0)
loss2.backward()
print("mask    :", mask.tolist())
print("gradient:", [[round(float(g), 4) for g in row] for row in new.grad])
print("by hand : real token of response i gets -A_i / (N * L_i):",
      [round(float(-adv2[i] / (2 * mask[i].sum())), 4) for i in range(2)])

# %% [markdown]
# **What to notice:** padding positions get exactly zero; the shorter response's tokens get a larger per-token weight, so each *response* counts equally.

# %% [markdown]
# ## Step 7: a short REINFORCE run on the six-token toy, with a KL leash (§43.3)
#
# `toy_env.TinyPolicy` has a separate three-way softmax at each of 6 positions; the reward is the number of `a` tokens (maximum 6). `train_reinforce` samples 128 responses per step, applies `reinforce_loss` with a running-mean baseline plus `beta` times the exact KL to the frozen starting policy, for 120 steps. `metrics` reports the *exact* expected reward, per-token entropy and sequence KL.
#
# **Say it aloud:** "maximise reward minus beta times KL from the reference".
#
# **Predict first:** write the final expected reward you expect at `beta = 0` and at `beta = 2`.

# %%
betas = [0.0, 0.5, 2.0]                         # <- edit me: KL coefficients
seed = 0                                        # <- edit me
hists = {}
for beta in betas:
    torch.manual_seed(seed)
    pol = toy_env.TinyPolicy()
    hists[beta] = [pol.metrics(deepcopy(pol))] + toy_env.train_reinforce(pol, beta=beta)
    h = hists[beta][-1]
    print(f"beta = {beta}: reward {h['reward']:.3f} / 6, entropy {h['entropy']:.3f} nats per token, KL {h['kl']:.3f} nats per response")

fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
for beta, h in hists.items():
    for ax, key in zip(axes, ("reward", "entropy", "kl")):
        ax.plot([r[key] for r in h], label=f"beta = {beta}")
for ax, key in zip(axes, ("expected reward", "entropy per token", "KL per response")):
    ax.set_title(key); ax.set_xlabel("update")
axes[0].legend(frameon=False, fontsize=7); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice:** without KL the policy collapses onto `a` (reward near 6, entropy near 0); larger `beta` keeps more entropy and less reward. This is the chapter's dose-response picture on the 🧠 question. The chapter's table came from the GPU, whose random numbers differ, so compare the trend, not the last digits.

# %% [markdown]
# ## Try it
#
# Predict on paper first, then run the worked answer.
#
# **Try it 1.** Make all three rewards equal (`R = [1, 1, 1]`) in Step 1. Predict `J` and the gradient.

# %%
# Worked answer 1
z1 = torch.tensor(z_values, dtype=torch.float64, requires_grad=True)
J1 = z1.softmax(-1) @ torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)
print(f"J = {J1.item():.4f}; gradient = {torch.autograd.grad(J1, z1)[0].numpy()}  (R_j - J = 0 for every arm)")

# %% [markdown]
# **Try it 2.** In Step 3, add 10 to every reward (`R = [12, 10, 9]`). Predict what happens to the mean gradient and to the variance with `b = 0`. Then with `b = b*`.

# %%
# Worked answer 2
R2 = R + 10
sq2 = scores.square().sum(-1)
for label, b in [("b = 0", 0.0), ("b = b*", float((P * R2 * sq2).sum() / (P * sq2).sum()))]:
    s2 = (R2 - b)[:, None] * scores
    m2 = (P[:, None] * s2).sum(0)
    print(f"{label}: mean {m2.numpy()}  variance trace {float((P[:, None] * (s2 - m2).square()).sum()):.4f}")
print("the mean is unchanged; without a baseline the variance explodes; b* shifts by 10 and removes the offset")

# %% [markdown]
# **Try it 3.** In Step 4 set `gamma = 0.9` with `lam = 1`. Predict `A_0`: the discounted return `0.9^4 * 1` minus `V(s_0)`.

# %%
# Worked answer 3
a3, _ = ppo_min.gae(torch.tensor([rewards5]), torch.tensor([values6]), gamma=0.9, lam=1.0)
print(f"A_0 = {a3[0, 0].item():.4f}; 0.9^4 * {rewards5[-1]} - {values6[0]} = {0.9 ** 4 * rewards5[-1] - values6[0]:.4f} (with the default trajectory)")

# %% [markdown]
# **Try it 4.** In Step 5 widen the clip to `eps = 0.5`. Predict the objective at `rho = 1.5`, `A = +2`.

# %%
# Worked answer 4
o4 = ppo_min.clipped_surrogate(torch.tensor(math.log(1.5)), torch.tensor(0.0), torch.tensor(2.0), epsilon=0.5)
print(f"objective = {o4.item():.3f}: rho = 1.5 is now inside [0.5, 1.5], so nothing is clipped (2 x 1.5 = 3)")

# %% [markdown]
# **Try it 5.** In Step 6 use a sparse-success group `[1, 0, 0, 0, 0, 0, 0, 0]`. Predict whether the single success gets an advantage larger or smaller than in `[1, 1, 0, 0]`.

# %%
# Worked answer 5
for g in ([1.0, 1, 0, 0], [1.0, 0, 0, 0, 0, 0, 0, 0]):
    print(g, "->", np.round(grpo_min.group_normalize(torch.tensor([g]))[0].numpy(), 3))
print("a rare success gets a large normalised advantage: the chapter's 'sparse-success groups can produce large contrasts'")

# %%
print(f"notebook run time: {time.time() - T_START:.1f} s")
