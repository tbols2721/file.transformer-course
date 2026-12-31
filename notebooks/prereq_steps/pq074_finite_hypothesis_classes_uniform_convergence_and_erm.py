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
# # Prereq 074 workbench: finite hypothesis classes, uniform convergence and ERM
#
# Companion to [lesson 074](../../prereq/lessons/09_information_and_learning/074_finite_hypothesis_classes_uniform_convergence_and_erm.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the label-noise probability of the threshold world, the seed and size of the sample, the tolerance, the class size and failure budget in the sample-size formula, the number of candidates scored on one holdout. Change one value, predict the new output, run again. The "What to notice" cells describe the output for the values as first given.
#
# **Run time:** well under a minute. Only the standard library, NumPy and Matplotlib are used. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools and the file that draws the lesson's figures, `code/prereq_steps/figures/f074.py`, by its path.
#
# **Say it aloud:** "from fractions import Fraction" makes exact fractions available; "import numpy as np" makes the array library available under the short name `np`.
#
# **Predict first:** the lesson shows nine figures. How many figure functions will the cell list?

# %%
import importlib.util
import math
import random
import shutil
import tempfile
from fractions import Fraction
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f074.py"
spec = importlib.util.spec_from_file_location("f074", script)
f074 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f074)

TMP = Path(tempfile.mkdtemp(prefix="pq074_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


figure_functions = sorted(name.strip("_") for name in dir(f074)
                          if name.startswith("_") and not name.startswith("__") and name != "_count_tables")
print(len(figure_functions), "figure functions:", figure_functions)

# %% [markdown]
# **What to notice.** Nine figure functions. `show(f074._hoeffding_tail, eps=0.1)` draws one of them with the setting you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: the threshold world and the class, listed in full
#
# The cell builds the law `P` on the 8 possible observations `(x, y)`, lists the five threshold rules, and computes each rule's true risk as a probability-weighted sum.
#
# **Say it aloud:** "R of h equals the sum over all observations z of P of z times the loss of h on z": the probability that the rule is wrong on a fresh observation.
#
# **Predict first:** `h_3` predicts 1 when `x ≥ 3`, which is the clean label. Labels are flipped with probability 1/4. What is the true risk of `h_3`? Which two rules have the largest true risk?

# %%
flip = Fraction(1, 4)   # <- edit me: probability that a label is flipped, between 0 and 1/2

law = {}
for x in (1, 2, 3, 4):
    clean = 1 if x >= 3 else 0
    law[(x, clean)] = Fraction(1, 4) * (1 - flip)
    law[(x, 1 - clean)] = Fraction(1, 4) * flip
outcomes = sorted(law)
thresholds = (1, 2, 3, 4, 5)


def predict(theta, x):
    return 1 if x >= theta else 0


def loss(theta, z):
    x, y = z
    return 0 if predict(theta, x) == y else 1


true_risk = {theta: sum(law[z] * loss(theta, z) for z in outcomes) for theta in thresholds}
print("the law:", {z: str(p) for z, p in law.items()}, " total:", sum(law.values()))
for theta in thresholds:
    row = [predict(theta, x) for x in (1, 2, 3, 4)]
    print(f"h_{theta}: predictions for x = 1, 2, 3, 4: {row}   true risk {true_risk[theta]}")
show(f074._hypothesis_class)

# %% [markdown]
# **What to notice.** The true risks are `1/2, 3/8, 1/4, 3/8, 1/2`. The best rule in the class, `h_3`, still has risk `1/4`: the flip probability. Other rules can be right on individual flipped labels: `h_1` is right at `(1,1)`. But for each `x`, predicting the clean label gives error probability `flip`, while predicting its opposite gives `1 - flip`. For the allowed `flip ≤ 1/2`, no rule using `x` alone has lower overall risk than `h_3`. The picture shows the lesson's world (flip probability 1/4) whatever value you set; the printed numbers follow your value. Try `flip = Fraction(0)`: the best risk becomes 0.

# %% [markdown]
# ## Step 2: one sample, five empirical risks, and the ERM winner
#
# The cell draws `n` observations from the law with a fixed seed, computes every rule's empirical risk (its fraction of errors on the sample), and selects the rule with the smallest one, the first in a tie.
#
# **Say it aloud:** "R hat sub S of h equals one over n times the sum of the losses of h on the sample": the training error. "h hat is a rule with the smallest training error."
#
# **Predict first:** with only 8 observations, will the rule with the smallest empirical risk be the rule with the smallest true risk? What is the largest and the smallest value an empirical risk can take when `n = 8`, and in what steps?

# %%
seed = 7   # <- edit me: any whole number gives another sample
n = 8      # <- edit me: sample size

rng = random.Random(seed)
sample = rng.choices(outcomes, weights=[float(law[z]) for z in outcomes], k=n)
print("sample:", sample)
empirical = {theta: Fraction(sum(loss(theta, z) for z in sample), n) for theta in thresholds}
for theta in thresholds:
    print(f"h_{theta}   empirical {str(empirical[theta]):<5}  true {str(true_risk[theta]):<5}  |difference| {abs(empirical[theta] - true_risk[theta])}")
winner = min(thresholds, key=lambda theta: (empirical[theta], theta))
best = min(thresholds, key=lambda theta: (true_risk[theta], theta))
print(f"ERM winner h_{winner} (true risk {true_risk[winner]});  best rule h_{best} (true risk {true_risk[best]});  excess {true_risk[winner] - true_risk[best]}")
print("largest |difference| over the class:", max(abs(empirical[t] - true_risk[t]) for t in thresholds))
show(f074._empirical_vs_true, seed=seed, n=n)

# %% [markdown]
# **What to notice.** On this sample the winner is `h_4` with empirical risk `1/8`, and its true risk is `3/8`; the best rule is `h_3` with true risk `1/4`. The excess risk is `1/8`. The largest gap between an empirical and a true risk is `3/8`. Empirical risks move in steps of `1/n`. Change the seed a few times: the winner changes from sample to sample, which is what "the selected rule is random" means.

# %% [markdown]
# ## Step 3: Hoeffding's inequality for one fixed rule, against the exact probability
#
# For one rule fixed in advance, the number of errors in the sample is binomial. The cell computes the exact probability that the empirical risk is off by at least `eps`, and the Hoeffding bound `2 exp(−2 n eps²)`.
#
# **Say it aloud:** "the probability that the empirical risk differs from the true risk by at least epsilon is at most two e to the minus two n epsilon squared."
#
# **Predict first:** at `n = 100` and `eps = 0.1` the bound is `2 exp(−2) ≈ 0.27`. Will the exact probability for a rule with true risk 1/4 be close to that, about half of it, or about a tenth of it?

# %%
eps = 0.1   # <- edit me: tolerance, between 0 and 1


def exact_two_sided_tail(n, risk, eps):
    return sum(math.comb(n, k) * risk ** k * (1 - risk) ** (n - k)
               for k in range(n + 1) if abs(k / n - risk) >= eps - 1e-12)


print("    n   Hoeffding bound   exact, risk 1/4   exact, risk 1/2")
for n_rule in (50, 100, 200, 500):
    bound = min(1.0, 2 * math.exp(-2 * n_rule * eps ** 2))
    print(f"{n_rule:5d}   {bound:.6f}          {exact_two_sided_tail(n_rule, 0.25, eps):.2e}          {exact_two_sided_tail(n_rule, 0.5, eps):.2e}")
show(f074._hoeffding_tail, eps=eps)

# %% [markdown]
# **What to notice.** The bound is above the exact probability in every row, for both rules: it is valid. It is also loose: at `n = 100` the bound is `0.2707` and the exact value for risk 1/4 is `2.75e-02`, about a tenth. In the picture all three lines fall at a similar rate on the logarithmic axis; the bound has the right shape and a pessimistic constant.

# %% [markdown]
# ## Step 4: the union bound, with every probability exact
#
# For `n = 8` every possible sample can be listed as a table of counts. The cell computes the exact probability of each rule's bad event `B_h` (its empirical risk misses by more than `eps`), the exact probability that at least one rule is bad, and the two upper bounds of the proof.
#
# **Say it aloud:** "the probability that some rule is bad is at most the sum of the probabilities that each rule is bad."
#
# **Predict first:** each rule is bad with probability about 0.03 to 0.07. Will the probability that *some* rule is bad be about 0.07, about 0.17, or about 0.29 (the sum)?

# %%
eps_union = Fraction(1, 4)   # <- edit me: an exact fraction
n_union = 8                  # <- edit me: keep it at 10 or below so the enumeration stays fast

sixteenths = [3 if y == (1 if x >= 3 else 0) else 1 for x, y in outcomes]
loss_row = {t: [loss(t, z) for z in outcomes] for t in thresholds}
lesson_risk = {t: Fraction(sum(s for s, l in zip(sixteenths, loss_row[t]) if l), 16) for t in thresholds}

bad = {t: Fraction(0) for t in thresholds}
any_bad = Fraction(0)
tables = 0
for counts in f074._count_tables(n_union, 8):
    tables += 1
    ways = math.factorial(n_union)
    numerator = 1
    for c, s in zip(counts, sixteenths):
        ways //= math.factorial(c)
        numerator *= s ** c
    weight = Fraction(ways * numerator, 16 ** n_union)
    some = False
    for t in thresholds:
        emp = Fraction(sum(c for c, l in zip(counts, loss_row[t]) if l), n_union)
        if abs(emp - lesson_risk[t]) > eps_union:
            bad[t] += weight
            some = True
    if some:
        any_bad += weight
hoeffding = 2 * math.exp(-2 * n_union * float(eps_union) ** 2)
print("count tables:", tables)
print("P(B_h):", [f"{float(bad[t]):.6f}" for t in thresholds])
print(f"exact P(some rule is bad) {float(any_bad):.6f}  <=  sum {float(sum(bad.values())):.6f}  <=  5 x Hoeffding {5 * hoeffding:.6f}")
show(f074._union_bound, n=n_union, eps=eps_union)

# %% [markdown]
# **What to notice.** `0.173155 ≤ 0.286532 ≤ 3.678794`. The exact probability that some rule is bad is larger than any single `P(B_h)` (the largest is `0.070312`) and smaller than their sum: the sum counts samples that are bad for two rules twice. The last number is above 1, so at `n = 8` the final bound says nothing, although every step is true. This cell uses the lesson's world with flip probability 1/4 whatever you set in Step 1.

# %% [markdown]
# ## Step 5: the three-step chain on one good sample
#
# The cell draws a sample of 40, checks that it is in the good event `G_eps` (every rule within `eps`), and then prints the three inequalities that lead from the winner's true risk to the best rule's true risk plus `2 eps`.
#
# **Say it aloud:** "the true risk of the winner is at most its empirical risk plus epsilon, which is at most the empirical risk of h star plus epsilon, which is at most the true risk of h star plus two epsilon."
#
# **Predict first:** which of the three steps uses the fact that the winner minimizes the empirical risk? Which steps use the good event?

# %%
seed_chain = 150           # <- edit me
n_chain = 40               # <- edit me
eps_chain = Fraction(1, 10)

rng = random.Random(seed_chain)
weights16 = [float(Fraction(s, 16)) for s in sixteenths]
sample = rng.choices(outcomes, weights=weights16, k=n_chain)
emp = {t: Fraction(sum(loss(t, z) for z in sample), n_chain) for t in thresholds}
in_G = all(abs(emp[t] - lesson_risk[t]) <= eps_chain for t in thresholds)
w = min(thresholds, key=lambda t: (emp[t], t))
s = min(thresholds, key=lambda t: (lesson_risk[t], t))
print("empirical risks:", {f"h_{t}": str(emp[t]) for t in thresholds})
print("sample is in G_eps:", in_G, f"  winner h_{w}, best h_{s}")
a, b, c, d = lesson_risk[w], emp[w] + eps_chain, emp[s] + eps_chain, lesson_risk[s] + 2 * eps_chain
print(f"R(winner) = {float(a):.4f}  <=  {float(b):.4f}: {a <= b}   <=  {float(c):.4f}: {b <= c}   <=  {float(d):.4f}: {c <= d}")
print("excess risk", lesson_risk[w] - lesson_risk[s], " at most 2 eps:", lesson_risk[w] - lesson_risk[s] <= 2 * eps_chain)
show(f074._erm_chain, r_hat_w=float(emp[w]), r_w=float(lesson_risk[w]), r_hat_s=float(emp[s]),
     r_s=float(lesson_risk[s]), eps=float(eps_chain))

# %% [markdown]
# **What to notice.** The sample is in the good event; the winner is `h_2`, not the best rule `h_3`; and `0.3750 ≤ 0.3750 ≤ 0.4000 ≤ 0.4500`, every step true. The middle step is the only one that uses minimization; the outer two use the good event, once for the winner and once for `h*`. That is why the guarantee has `2 eps`. Try other seeds. When the first line says the sample is not in `G_eps`, the first or the third inequality may print `False`; the second one never does.

# %% [markdown]
# ## Step 6: confidence radius and sufficient sample size
#
# The cell evaluates `eps_n = sqrt(ln(2M/δ)/(2n))` and `n = ceil((2/α²) ln(2M/δ))`, and substitutes the result back into the bound.
#
# **Say it aloud:** "n at least two over alpha squared times the natural log of two M over delta."
#
# **Predict first:** if the class grows from 5 rules to 5 million rules, does the sufficient `n` for `α = 0.2`, `δ = 0.05` grow by a factor of a million, a thousand, or less than ten?

# %%
M = 5          # <- edit me: number of rules in the class
delta = 0.05   # <- edit me: failure budget, strictly between 0 and 1
alpha = 0.2    # <- edit me: wanted bound on the excess risk


def radius(n, M, delta):
    return math.sqrt(math.log(2 * M / delta) / (2 * n))


def sufficient_n(alpha, M, delta):
    return math.ceil(2 / alpha ** 2 * math.log(2 * M / delta))


n_needed = sufficient_n(alpha, M, delta)
print(f"M = {M}, delta = {delta}, alpha = {alpha}: sufficient n = {n_needed}")
print(f"substitute back: 2 M exp(-n alpha^2 / 2) = {2 * M * math.exp(-n_needed * alpha ** 2 / 2):.6f}  (at most delta: {2 * M * math.exp(-n_needed * alpha ** 2 / 2) <= delta})")
for n_r in (50, 200, 800, 3200):
    print(f"  n = {n_r:5d}   radius eps_n = {radius(n_r, M, delta):.6f}")
print("M = 5,000,000:", sufficient_n(alpha, 5_000_000, delta), "  ratio to M = 5:", f"{sufficient_n(alpha, 5_000_000, delta) / sufficient_n(alpha, 5, delta):.2f}")
show(f074._sample_size, delta=delta)

# %% [markdown]
# **What to notice.** For 5 rules the bound asks for `n = 265`, and the substitution gives `0.049916`, within the budget. Each four-fold increase of `n` halves the radius. A class a million times larger needs `956` observations, `3.61` times as many: the class size enters through its logarithm. In the picture the lines are straight against the power of ten of `M`.

# %% [markdown]
# ## Step 7: the lesson's three-outcome law, every sample of four
#
# The cell lists all 81 ordered samples of four draws from `P = (1/2, 1/3, 1/6)`, groups them by counts, and adds up the probability that each rule wins and that the sample is not good.
#
# **Say it aloud:** "the empirical risk of h i is one minus c i over n; ERM picks the rule of the most frequent outcome."
#
# **Predict first:** `z₁` has probability 1/2. Will `h_1` win with probability about 1/2, or more?

# %%
n_three = 4                  # <- edit me: 1 to 8
eps_three = Fraction(1, 4)   # <- edit me

p3 = (Fraction(1, 2), Fraction(1, 3), Fraction(1, 6))
risk3 = tuple(1 - q for q in p3)
wins = [Fraction(0)] * 3
not_good = Fraction(0)
mean_risk = Fraction(0)
for record in product(range(3), repeat=n_three):
    weight = Fraction(1)
    for outcome in record:
        weight *= p3[outcome]
    emp3 = tuple(1 - Fraction(record.count(i), n_three) for i in range(3))
    w3 = min(range(3), key=lambda i: (emp3[i], i))
    wins[w3] += weight
    mean_risk += weight * risk3[w3]
    if max(abs(e - r) for e, r in zip(emp3, risk3)) > eps_three:
        not_good += weight
print("ordered samples:", 3 ** n_three)
print("P(ERM picks h_1, h_2, h_3):", ", ".join(str(x) for x in wins), "  total", sum(wins))
print("expected true risk of the winner:", mean_risk, " best risk:", min(risk3))
print("P(sample not in G):", not_good)
show(f074._counts_triangle, n=n_three, eps=eps_three)

# %% [markdown]
# **What to notice.** `h_1` wins with probability `11/16`, more than `P(z₁) = 1/2`, because ties go to the first rule and because `z₁` is the most frequent outcome in most samples. The expected true risk of the winner is `731/1296 ≈ 0.564` against a best risk of `1/2`. The sample fails to be good with probability `7/18`, and the lesson's bound for these values is 1: the bound is true and far from the exact value. In the picture, filled markers are the good samples.

# %% [markdown]
# ## Step 8: a rule built from the sample breaks the one-rule bound
#
# The memorizer predicts 0 on feature values it saw and 1 on values it did not see; every true label is 0. Its training risk is always 0, and its true risk is the fraction of values it has not seen. The cell enumerates every training sample.
#
# **Say it aloud:** "the class was chosen after seeing the sample, so the prerequisite of the theorem failed, not Hoeffding."
#
# **Predict first:** with 8 feature values and 4 training observations, the one-rule formula gives `2 exp(−2) ≈ 0.27` for the probability of a gap larger than 1/2. Will the actual probability be below 0.27 or above it?

# %%
values = 8     # <- edit me: number of feature values (keep values ** n_mem below a few million)
n_mem = 4      # <- edit me: training sample size

bad_mem = 0
for sample_mem in product(range(values), repeat=n_mem):
    risk_mem = Fraction(values - len(set(sample_mem)), values)
    bad_mem += risk_mem > Fraction(1, 2)
actual = Fraction(bad_mem, values ** n_mem)
wrong = min(1.0, 2 * math.exp(-2 * n_mem * 0.25))
valid = min(1.0, 2 * 2 ** values * math.exp(-2 * n_mem * 0.25))
print(f"actual P(true risk - training risk > 1/2) = {actual} = {float(actual):.6f}")
print(f"one-rule formula (M = 1), misapplied      = {wrong:.6f}")
print(f"whole-class bound (M = 2^{values})            = {valid:.6f}")
show(f074._memorizer, values=values)

# %% [markdown]
# **What to notice.** The actual probability is `151/256 ≈ 0.589844`, above the `M = 1` formula's `0.270671`. An upper bound cannot be exceeded, so the formula was not applicable: the rule was not fixed before the sample. The bound for the whole class of 256 rules is `1.000000`: true, and uninformative. In the picture the actual line lies above the misapplied one for `n = 2` to `6`.

# %% [markdown]
# ## Step 9: an independent holdout, and what selecting on it does
#
# The cell simulates two things. First: select the ERM winner on 12 training observations and score it on 50 fresh ones. Second: score `K` fixed candidate rules of true risk 1/2 on one holdout of 50, and report the best score. An observation contains `K` independent fair bits and label 0; rule `i` predicts bit `i`. Every rule sees the same holdout rows, but different loss columns use independent bits. Their column totals are independent binomial counts, which the code draws directly.
#
# **Say it aloud:** "given the training data, the selected rule is fixed, and the holdout is a fresh sample for it."
#
# **Predict first:** the selected rule's training risk averages about 0.22 and its true risk about 0.32. Will its holdout risk average near 0.22 or near 0.32? And the best of 200 coin-flip rules on 50 observations: near 0.5, or well below?

# %%
K = 200          # <- edit me: number of candidates compared on one holdout
m_hold = 50      # <- edit me: holdout size
trials = 20000

rng = np.random.default_rng(0)
p8 = np.array(sixteenths) / 16.0
loss_table = np.array([loss_row[t] for t in thresholds], dtype=float)
risks = loss_table @ p8
train_counts = rng.multinomial(12, p8, size=trials)
hold_counts = rng.multinomial(m_hold, p8, size=trials)
train_risk = train_counts @ loss_table.T / 12
picked = train_risk.argmin(axis=1)
rows = np.arange(trials)
print("selected by ERM on 12 training observations:")
print(f"  mean training risk {train_risk[rows, picked].mean():.4f}   mean true risk {risks[picked].mean():.4f}   mean holdout risk {(hold_counts @ loss_table.T / m_hold)[rows, picked].mean():.4f}")

scores = rng.binomial(m_hold, 0.5, size=(5000, K)) / m_hold
print(f"best of {K} coin-flip rules on one holdout of {m_hold}:")
print(f"  mean score of one fixed rule {scores[:, 0].mean():.4f}   mean reported best {scores.min(axis=1).mean():.4f}   true risk of every rule 0.5000")
print(f"  radius covering all {K} at delta = 0.05: {math.sqrt(math.log(2 * K / 0.05) / (2 * m_hold)):.4f}")

# %% [markdown]
# **What to notice.** The holdout risk of the ERM winner averages about `0.32`, the same as its true risk; its training risk averages about `0.22`. Fresh data give an unbiased estimate of the rule that was selected. In the second experiment one fixed rule scores about `0.50`, and the reported best of 200 scores about `0.31`, although every rule's true risk is `0.5`: the holdout was used to choose, so it is no longer fresh for the chosen rule. The radius that covers 200 candidates with 50 observations is `0.2998`. Set `K = 1`: the reported best is then one fixed rule, and its mean returns to about `0.50`.

# %% [markdown]
# ## Step 10: a plot you can change: how loose is the uniform bound?
#
# The cell simulates the threshold world for nine sample sizes and plots the simulated probability that some rule is off by more than `eps_plot`, beside the bound `10 exp(−2 n eps²)`. It uses the lesson's simulation function, so with `eps_plot = 0.1` the numbers are those of the lesson's investigation.
#
# **Say it aloud:** "the bound is sufficient, not necessary."
#
# **Predict first:** the bound first drops to 0.05 at `n = 265`. At about what `n` will the simulated probability drop to 0.05: near 265, near 130, or near 30?

# %%
eps_plot = 0.1   # <- edit me: try 0.05 and 0.15

rows_sim = f074.simulate_uniform(eps=eps_plot, trials=40000, seed=0)
print("    n   bound      simulated P(not G)   simulated P(excess > 2 eps)")
for n_s, not_g, big in rows_sim:
    print(f"{n_s:5d}   {min(1.0, 10 * math.exp(-2 * n_s * eps_plot ** 2)):.6f}   {not_g:.6f}             {big:.6f}")
fig, ax = plt.subplots(figsize=(9, 4.5))
grid = list(range(20, 421, 5))
ax.semilogy(grid, [min(1.0, 10 * math.exp(-2 * g * eps_plot ** 2)) for g in grid], color="#D55E00", linewidth=2, label="bound")
shown = [(n_s, not_g) for n_s, not_g, _ in rows_sim if not_g > 0]
ax.semilogy([r[0] for r in shown], [r[1] for r in shown], "o--", color="#0072B2", label="simulated P(some rule is off by more than eps)")
ax.axhline(0.05, color="black", linestyle=":")
ax.set_xlabel("sample size n")
ax.set_ylabel("probability (log scale)")
ax.set_title(f"Uniform bound against simulation, eps = {eps_plot}")
ax.legend()
ax.grid(alpha=0.3, which="both")
plt.show()

# %% [markdown]
# **What to notice.** With `eps_plot = 0.1`: the simulated probability is below the bound in every row; it is `0.062250` at `n = 125` and `0.035100` at `n = 150`, so 150 is the first tested size with estimated uniform-failure probability at most 0.05, roughly half of the bound's sufficient 265. These simulated frequencies at nine selected sizes do not locate the exact minimum or prove a single crossing. The excess-risk event is separate; its simulated frequency is already below 0.05 at 25. At `n = 200` the bound is `0.183156` and the simulation gives `0.009150`, a factor of 20. With `eps_plot = 0.05` the bound stays at 1 across most of the plot: a smaller tolerance needs four times the data.

# %% [markdown]
# ## Step 11: the same formula for a network-sized class
#
# The cell applies `n ≥ ln(2C/δ)/(2 eps²)` using the encoding count `C = 2^(32d)` for `d` parameters of 32 bits each. The number `M` of distinct prediction functions satisfies `M ≤ C`: invalid encodings can be excluded and different parameters can implement the same function. Thus `ln M ≤ ln C = 32 d ln 2`; using `C` gives a sufficient size that can be looser than using the true function count.
#
# **Say it aloud:** "the class size enters through its logarithm, and the logarithm of two to the 32 d is proportional to d."
#
# **Predict first:** for a million parameters and `eps = 0.1`, will the bound ask for thousands, millions or billions of examples?

# %%
bits = 32        # <- edit me: bits per parameter
eps_net = 0.1    # <- edit me

for d in (1, 1_000, 1_000_000, 100_000_000):
    log_count = bits * d * math.log(2)
    n_net = math.ceil((math.log(2 / 0.05) + log_count) / (2 * eps_net ** 2))
    print(f"d = {d:>11,d} parameters   ln C = {log_count:.4e}   sufficient n = {n_net:>15,d}   n / d = {n_net / d:,.1f}")

# %% [markdown]
# **What to notice.** About `1.1` billion examples for a million parameters, and about `111` billion for a hundred million; for large `d` this encoding-count bound gives a sufficient size of about `1109` examples per parameter at this tolerance. For a network with more parameters than training examples this bound is above 1. That is a limit of the count used in this calculation; it does not prove that a bound using the actual number of distinct functions must be vacuous. This is the arithmetic behind the lesson's statement that a counting bound of this kind does not explain why large networks generalize.

# %% [markdown]
# ## Try it 1
#
# In the threshold world, replace the class by two rules only: `h_1` (always predict 1) and `h_5` (always predict 0). Compute their true risks, the uniform bound for `n = 100`, `eps = 0.1`, and say what ERM's guarantee is worth here.

# %%
two = (1, 5)
risks_two = {t: lesson_risk[t] for t in two}
bound_two = min(1.0, 2 * len(two) * math.exp(-2 * 100 * 0.1 ** 2))
print("true risks:", {f"h_{t}": str(r) for t, r in risks_two.items()})
print(f"uniform bound for M = 2, n = 100, eps = 0.1: {bound_two:.6f}")
print("best risk in this class:", min(risks_two.values()), "  best risk in the five-rule class:", min(lesson_risk.values()))

# %% [markdown]
# **Worked answer.** Both rules have true risk `1/2`. The bound is `4 exp(−2) ≈ 0.541341`: with probability at least `1 − 0.541342 = 0.458658` (the bound rounded up, so the lower bound stays true), about 0.46, both training errors are within 0.1 of 1/2, and the winner is within 0.2 of the best rule in the class. The guarantee holds and is worth little: the best rule in this class has risk `1/2`, no better than a coin, while the five-rule class contains a rule with risk `1/4`. A small class gives a tight bound around a possibly poor comparator.

# %% [markdown]
# ## Try it 2
#
# Using the exact enumeration of Step 4, find the probability that the sample is not good for `n = 10`, `eps = 1/5`, and compare it with the bound.

# %%
def exact_not_good(n_e, eps_e):
    total = Fraction(0)
    for counts in f074._count_tables(n_e, 8):
        ways = math.factorial(n_e)
        numerator = 1
        for c, s in zip(counts, sixteenths):
            ways //= math.factorial(c)
            numerator *= s ** c
        if any(abs(Fraction(sum(c for c, l in zip(counts, loss_row[t]) if l), n_e) - lesson_risk[t]) > eps_e for t in thresholds):
            total += Fraction(ways * numerator, 16 ** n_e)
    return total


exact_10 = exact_not_good(10, Fraction(1, 5))
bound_10 = 10 * math.exp(-2 * 10 * 0.2 ** 2)
print(f"exact P(not G) = {float(exact_10):.6f}   bound 10 exp(-0.8) = {bound_10:.6f}   capped: {min(1.0, bound_10):.6f}")

# %% [markdown]
# **Worked answer.** The exact probability is `0.435334`; the bound is `10 exp(−0.8) ≈ 4.493290`, capped to 1. The bound is valid and vacuous at this size, as it was for `n = 8`: with ten observations the formula cannot promise anything for five rules, while the exact value shows that the probability, under the sampling law, that the sample is good is in fact `1 − 0.435334 = 0.564666`, about 0.56 (in the long run, about 56 percent of samples drawn from the law; not 56 percent of all possible samples counted equally, since they are not equally probable).

# %% [markdown]
# ## Try it 3
#
# A colleague compares 30 models on a test set of 2000 examples and reports the best error rate with the one-model radius. Compute the one-model radius and the radius that covers all 30, both at `δ = 0.05`.

# %%
m_test, K_models = 2000, 30
one = math.sqrt(math.log(2 / 0.05) / (2 * m_test))
many = math.sqrt(math.log(2 * K_models / 0.05) / (2 * m_test))
print(f"one model: {one:.6f}   best of {K_models}: {many:.6f}   ratio {many / one:.3f}")

# %% [markdown]
# **Worked answer.** One model: `√(ln 40/4000) ≈ 0.030368`. Best of 30: `√(ln 1200/4000) ≈ 0.042101`. The honest radius is `1.386` times the one-model radius: 4.2 percentage points in place of 3.0. Thirty times as many comparisons cost 39 percent more width, because the count enters through a logarithm under a square root.

# %% [markdown]
# ## Try it 4
#
# For the memorizer with 8 feature values, find the smallest training size `n` at which the probability of a gap larger than 1/2 is at most 0.05. (Enumerate; `n` up to 7 is fast.)

# %%
for n_try in range(1, 8):
    count_bad = sum(Fraction(8 - len(set(sm)), 8) > Fraction(1, 2) for sm in product(range(8), repeat=n_try))
    prob = count_bad / 8 ** n_try
    print(f"n = {n_try}   P(gap > 1/2) = {prob:.6f}   at most 0.05: {prob <= 0.05}")

# %% [markdown]
# **Worked answer.** `n = 7`, where the probability is `0.049911`; at `n = 6` it is `0.122009`. For a gap of at most 1/2 the memorizer must have seen at least 4 of the 8 values, and seven draws do that with probability about 0.95. The valid bound for the class of 256 rules is still 1 at `n = 7`: the learner does better than the bound can show, and worse than the misapplied `M = 1` formula claimed for `n = 2` to `6`.

# %% [markdown]
# ## Try it 5
#
# By simulation in the threshold world with `n = 150`: how often does ERM return the best rule `h_3`, and what is the average excess risk of the rule it returns? Compare the average excess with the guarantee `2 eps_n` at `δ = 0.05`.

# %%
rng = np.random.default_rng(3)
counts_150 = rng.multinomial(150, p8, size=40000)
picked_150 = (counts_150 @ loss_table.T / 150).argmin(axis=1)
excess_150 = risks[picked_150] - risks.min()
guarantee = 2 * math.sqrt(math.log(2 * 5 / 0.05) / (2 * 150))
print(f"P(ERM returns h_3) = {(picked_150 == 2).mean():.4f}   mean excess risk = {excess_150.mean():.4f}   largest excess seen = {excess_150.max():.4f}")
print(f"guarantee: excess at most 2 eps_n = {guarantee:.4f} with probability at least 0.95")

# %% [markdown]
# **Worked answer.** ERM returns `h_3` in about 99.9 percent of the samples (`0.9988`), and the average excess risk is `0.0002`; the largest excess seen in 40000 samples is `0.125` (the winner was `h_2` or `h_4`). The guarantee at this `n` is an excess of at most `0.2658` with probability at least 0.95. The guarantee is true, and the learner is far better than it says: in this world, at this size, every sample gave an excess below the guaranteed level.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/09_information_and_learning/074_finite_hypothesis_classes_uniform_convergence_and_erm.md) and work its "More practice, fully worked" section on paper.
