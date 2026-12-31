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
# # Notebook 0m-4: Probability, statistics and information, by counting and simulating
#
# Companion to [Math Foundations 4: Probability, statistics and information](../tutorial/00_math_foundations_4_probability_statistics_information.md).
# The lesson's code lives in `code/math/math4.py`: the textbook snippets (`SNIPPETS`), `run_item(name)` which runs one and returns its printout and variables, and `clt_experiment(seed, repetitions)`, the central-limit experiment of the lesson's 🔬 Do section. This notebook imports that file (nothing is copied), runs the snippets, and rebuilds each idea with numbers you can change, simulations with fixed seeds, and plots.
#
# **What you can tinker with**
# - two events on a die, and their conditional probabilities
# - the prevalence, sensitivity and false-positive rate of a test (Bayes' rule as a table of counts, posterior plotted)
# - the values and probabilities of a random variable: exact mean and variance versus a simulation
# - the width `d` of attention vectors: why scores are divided by `sqrt(d)`
# - the seed and length of a coin-flip run (law of large numbers, plotted)
# - the seed and repetitions of the central-limit experiment (histogram and the square-root law)
# - next-token probabilities, the sampling temperature, top-k and top-p
# - coin-flip data for maximum likelihood (log-likelihood curve plotted)
# - two distributions `p` and `q`: entropy, cross-entropy, KL divergence
# - a two-state Markov chain, and a set of confidences for calibration
#
# Every value you can change is marked `# <- edit me`. Simulations use `np.random.default_rng(seed)`, so every run prints the same numbers until you change the seed.
#
# **Run time:** about three seconds on a laptop CPU. Nothing is written to disk (the lesson's `--figures` and `--save` modes write files; this notebook calls the functions directly).
#
# **How to use each step.** Each code cell is preceded by what it does, a **Say it aloud** line, and a **Predict first** prompt: write the prediction on paper before running. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code
#
# **Say it aloud:** `text, ns = m4.run_item("bayes")` is "run the lesson's Bayes snippet; give me its printout and its variables".

# %%
import sys
sys.path.insert(0, "../code/math")
sys.path.insert(0, ".")

import numpy as np
import matplotlib.pyplot as plt
import math4 as m4
# %matplotlib inline

np.set_printoptions(precision=4, suppress=True)
print("snippets in the lesson:", len(m4.SNIPPETS))


def show_item(name):
    text, ns = m4.run_item(name)
    print(f"--- item '{name}': the program ---")
    print(m4.SNIPPETS[name])
    print("--- what it prints ---")
    print(text, end="")
    return ns


# %% [markdown]
# ## Step 1 (items 1 to 3): events and conditional probability on a die
#
# With equally likely outcomes, a probability is a count divided by a count. An **event** is a set of outcomes; in NumPy, a True/False mask over the outcomes. The **conditional probability** `P(A | B)` restricts attention to the outcomes where `B` happened and asks what fraction of those also have `A`.
#
# **Say it aloud:** `P(A | B)` is "the probability of A given B": count(A and B) over count(B).
#
# **Predict first:** with `A` = "even" and `B` = "greater than 3", is `P(A | B)` the same as `P(B | A)`?

# %%
faces = np.arange(1, 7)
A = faces % 2 == 0                      # <- edit me (an event: a condition on faces)
B = faces > 3                           # <- edit me

print("faces:   ", faces)
print("A mask:  ", A.astype(int), " P(A) =", A.mean())
print("B mask:  ", B.astype(int), " P(B) =", B.mean())
print("A and B: ", (A & B).astype(int), " P(A and B) =", (A & B).mean())
print(f"P(A|B) = count(A&B)/count(B) = {np.count_nonzero(A & B)}/{np.count_nonzero(B)} = {np.count_nonzero(A & B) / np.count_nonzero(B):.4f}")
print(f"P(B|A) = count(A&B)/count(A) = {np.count_nonzero(A & B)}/{np.count_nonzero(A)} = {np.count_nonzero(A & B) / np.count_nonzero(A):.4f}")
print("independent? P(A and B) == P(A) P(B):", np.isclose((A & B).mean(), A.mean() * B.mean()))
print()
_ = show_item("conditional")

# %% [markdown]
# **What to notice.** The two conditionals have the same numerator but different denominators, so they agree only when `A` and `B` have the same size. Try `B = faces <= 2`: then `A` and `B` are independent (knowing one tells you nothing about the other).

# %% [markdown]
# ## Step 2 (item 4): Bayes' rule as a table of counts
#
# Imagine `population` people. A fraction `prevalence` have the condition. The test catches a fraction `sensitivity` of those (true positives) and wrongly flags a fraction `false_pos_rate` of the healthy (false positives). Among everyone who tests positive, what fraction actually has the condition? That is the **posterior** `P(condition | positive)`.
#
# **Say it aloud:** `true_pos / (true_pos + false_pos)` is "true positives over all positives".
#
# **Predict first:** with 1% prevalence, 90% sensitivity and a 5% false-positive rate, is a positive test more likely right or wrong?

# %%
population = 2000                       # <- edit me
prevalence = 0.01                       # <- edit me
sensitivity = 0.90                      # <- edit me
false_pos_rate = 0.05                   # <- edit me

sick = population * prevalence
healthy = population - sick
tp, fn = sick * sensitivity, sick * (1 - sensitivity)
fp, tn = healthy * false_pos_rate, healthy * (1 - false_pos_rate)
print(f"{'':>10} {'test +':>9} {'test -':>9}")
print(f"{'sick':>10} {tp:>9.1f} {fn:>9.1f}   (total {sick:.1f})")
print(f"{'healthy':>10} {fp:>9.1f} {tn:>9.1f}   (total {healthy:.1f})")
posterior = tp / (tp + fp)
print(f"P(sick | positive) = {tp:.1f} / ({tp:.1f} + {fp:.1f}) = {posterior:.4f}")

prev = np.linspace(0.001, 0.5, 300)
post = prev * sensitivity / (prev * sensitivity + (1 - prev) * false_pos_rate)
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(prev, post); ax.plot([prevalence], [posterior], "ro")
ax.set_xscale("log"); ax.set_xlabel("prevalence (log scale)"); ax.set_ylabel("P(sick | positive)"); ax.grid(alpha=.3)
ax.set_title("the same test means different things at different base rates", fontsize=10)
plt.tight_layout(); plt.show()
print()
_ = show_item("bayes")

# %% [markdown]
# **What to notice.** When the condition is rare, false positives from the large healthy group outnumber the true positives from the small sick group. The base rate matters as much as the test's accuracy. (The lesson's snippet uses its own count table; same rule.)

# %% [markdown]
# ## Step 3 (items 9 and 11): expectation and variance, exact and simulated
#
# For a random variable with `values` and `probs`, the **expectation** is `E[X] = sum(values * probs)` (a probability-weighted average), and the **variance** is `E[(X - E[X])**2]`, the average squared distance from the mean. A simulation draws many samples and averages them; it should land close to the exact numbers.
#
# **Say it aloud:** `probs @ values` is "the sum of each value times its probability".
#
# **Predict first:** for a fair die, what is `E[X]`? Is 3.5 a value the die can show?

# %%
values = np.array([1, 2, 3, 4, 5, 6], float)   # <- edit me
probs = np.ones(6) / 6                         # <- edit me (non-negative, sums to 1)
n_samples, seed = 10000, 0                     # <- edit me

mean = probs @ values
var = probs @ (values - mean) ** 2
print(f"exact: E[X] = {mean:.4f}, Var[X] = {var:.4f}, SD = {np.sqrt(var):.4f}")
x = np.random.default_rng(seed).choice(values, size=n_samples, p=probs)
print(f"simulated with {n_samples} samples: mean {x.mean():.4f}, variance {x.var():.4f}")

# %% [markdown]
# **What to notice.** The expectation need not be a possible outcome; it is a balance point. The simulated numbers are close but not equal, and they change with the seed: a simulation estimates, it does not prove.

# %% [markdown]
# ## Step 4 (item 13): why attention divides by `sqrt(d_k)`
#
# If query and key entries are independent with mean 0 and variance 1, their dot product (a sum of `d` such products) has variance `d`. Large-variance scores push softmax into near one-hot outputs with tiny gradients. Dividing by `sqrt(d)` brings the variance back to one.
#
# **Say it aloud:** `(q * k).sum(axis=1) / np.sqrt(d)` is "the dot product, scaled by one over root d".
#
# **Predict first:** with `d = 64`, roughly what is the variance of the raw scores?

# %%
seed = 0                                # <- edit me
widths = [4, 16, 64, 256]               # <- edit me
rng = np.random.default_rng(seed)
for d in widths:
    q = rng.normal(size=(5000, d)); k = rng.normal(size=(5000, d))
    raw = (q * k).sum(axis=1)
    print(f"d = {d:>4}: variance of raw scores {raw.var():8.2f}   of scaled scores {(raw / np.sqrt(d)).var():.3f}")

d = widths[-1]
s = rng.normal(size=8) * np.sqrt(d)     # 8 raw scores with variance d
soft = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
print(f"\nsoftmax of 8 raw scores (d = {d}):   ", soft(s))
print(f"softmax of the same scores / sqrt(d):", soft(s / np.sqrt(d)))
print()
_ = show_item("attention")

# %% [markdown]
# **What to notice.** Raw variance grows in proportion to `d`; scaled variance stays near one. Unscaled, the softmax puts nearly all its weight on one key; scaled, it spreads.

# %% [markdown]
# ## Step 5 (item 19): the law of large numbers
#
# Flip a fair coin many times and track the running fraction of heads. The **law of large numbers** says it settles towards 0.5; how close it gets shrinks roughly like `1 / sqrt(n)`.
#
# **Say it aloud:** `np.cumsum(x) / np.arange(1, n + 1)` is "the running mean: the cumulative sum divided by the count so far".
#
# **Predict first:** after 10 flips, could the fraction be 0.8? After 10,000?

# %%
seed, n, p_heads = 0, 10000, 0.5        # <- edit me
flips = np.random.default_rng(seed).binomial(1, p_heads, size=n)
running = np.cumsum(flips) / np.arange(1, n + 1)
for k_ in (10, 100, 1000, 10000):
    if k_ <= n:
        print(f"after {k_:>5} flips: fraction of heads {running[k_ - 1]:.4f}")
fig, ax = plt.subplots(figsize=(6, 3))
ax.semilogx(np.arange(1, n + 1), running); ax.axhline(p_heads, color="r", ls="--")
nn_ = np.arange(1, n + 1); band = np.sqrt(p_heads * (1 - p_heads) / nn_)
ax.fill_between(nn_, p_heads - 2 * band, p_heads + 2 * band, color="r", alpha=.1, label="±2 SD of the mean")
ax.set_ylim(0, 1); ax.set_xlabel("number of flips (log)"); ax.set_ylabel("running fraction"); ax.legend(); plt.tight_layout(); plt.show()
print()
_ = show_item("lln")

# %% [markdown]
# **What to notice.** Early on, the running mean swings widely; later it stays inside a band that narrows like `1/sqrt(n)`. The lesson's snippet uses the same seed-0 generator idea and also prints Chebyshev's guaranteed bound.

# %% [markdown]
# ## Step 6 (item 20 and the 🔬 Do section): the central limit theorem and the square-root law
#
# `m4.clt_experiment(seed, repetitions)` averages `n` Bernoulli(0.2) variables, many times, for `n` = 1, 4, 16, ... 1024. It returns the measured standard deviation of those means next to the theory `0.4 / sqrt(n)`, the fitted log-log slope (theory: -1/2), and a deliberately dependent control in which all observations share one coin, so averaging cannot help.
#
# **Say it aloud:** "the standard error of a mean of `n` independent observations is the SD of one observation over root n".
#
# **Predict first:** each time `n` quadruples, by what factor does the SD of the mean shrink?

# %%
seed, repetitions = 0, 20000            # <- edit me
result, samples = m4.clt_experiment(seed, repetitions)
print(f"{'n':>5} {'measured SD':>12} {'0.4/sqrt(n)':>12} {'SD*sqrt(n)':>11} {'coverage of ±1.96 SE':>21}")
for r in result["rows"]:
    print(f"{r['n']:>5} {r['sd']:>12.5f} {r['theory']:>12.5f} {r['scaled_sd']:>11.4f} {r['coverage']:>21.4f}")
print(f"log-log slope of SD against n: {result['slope']:.4f} (theory -0.5)")
print(f"shared-coin control SD: {result['shared_control_sd']:.4f} (does not shrink with n)")

ns_ = np.array([r["n"] for r in result["rows"]])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
z = np.linspace(-4, 4, 200)
# n * mean is a whole-number count, so bin edges sit halfway between counts (as the lesson's figure does);
# equal-width bins that ignore this produce a jagged, misleading histogram.
count_edges = np.arange(np.floor(256 * .2 - 4 * 6.4) + .5, np.ceil(256 * .2 + 4 * 6.4) + .5)
ax[0].hist(samples[256], bins=(count_edges - 256 * .2) / np.sqrt(256 * .2 * .8), density=True, alpha=.6, label="standardised means, n=256")
ax[0].plot(z, np.exp(-z * z / 2) / np.sqrt(2 * np.pi), label="N(0,1)"); ax[0].legend(fontsize=8)
ax[1].loglog(ns_, [r["sd"] for r in result["rows"]], "o-", label="measured SD")
ax[1].loglog(ns_, 0.4 / np.sqrt(ns_), "--", label="0.4/sqrt(n)")
ax[1].axhline(result["shared_control_sd"], color="gray", label="shared-coin control")
ax[1].set_xlabel("n"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Quadrupling `n` halves the SD (a square-root law), and the slope is close to -1/2. The histogram of standardised means looks like a bell curve even though each observation is just 0 or 1. The control breaks the independence assumption and the law with it: averaging copies of the same coin gives no new information.

# %% [markdown]
# ## Step 7 (item 21): sampling the next token: temperature, top-k, top-p
#
# A language model outputs a probability for every next token. **Temperature** `T` reshapes it: `p**(1/T)`, renormalised (`T < 1` sharpens, `T > 1` flattens). **Top-k** keeps only the `k` most likely tokens; **top-p** keeps the smallest set whose probabilities add up to at least `p`. Then we sample.
#
# **Say it aloud:** `q = p ** (1 / T); q /= q.sum()` is "raise to one over T, then divide by the total so it sums to one".
#
# **Predict first:** as `T` grows very large, what does the distribution approach?

# %%
tokens = ["the", "a", "cat", "dog", "pizza"]   # <- edit me
p = np.array([0.4, 0.3, 0.15, 0.1, 0.05])      # <- edit me (sums to 1)
temps = [0.5, 1.0, 2.0]                        # <- edit me
top_k, top_p = 2, 0.75                         # <- edit me
seed, n_draws = 0, 1000                        # <- edit me

fig, ax = plt.subplots(figsize=(7, 3))
width = 0.8 / len(temps)
for i, T in enumerate(temps):
    q = p ** (1 / T); q /= q.sum()
    print(f"T = {T}: {np.round(q, 4)}")
    ax.bar(np.arange(len(p)) + i * width, q, width, label=f"T={T}")
ax.set_xticks(np.arange(len(p)) + width * (len(temps) - 1) / 2); ax.set_xticklabels(tokens); ax.legend(); ax.set_ylabel("probability")
plt.tight_layout(); plt.show()

order = np.argsort(-p)
k_mask = np.zeros_like(p); k_mask[order[:top_k]] = 1
keep_p = order[: int(np.searchsorted(np.cumsum(p[order]), top_p) + 1)]
p_mask = np.zeros_like(p); p_mask[keep_p] = 1
for name, m in [(f"top-{top_k}", k_mask), (f"top-p={top_p}", p_mask)]:
    q = p * m / (p * m).sum()
    draws = np.random.default_rng(seed).choice(len(p), size=n_draws, p=q)
    print(f"{name}: kept {[tokens[i] for i in np.flatnonzero(m)]}, renormalised {np.round(q, 4)}, "
          f"counts in {n_draws} draws {np.bincount(draws, minlength=len(p)).tolist()}")
print()
_ = show_item("sampling")

# %% [markdown]
# **What to notice.** Large `T` flattens towards uniform; small `T` concentrates on the most likely token. Top-k and top-p cut off the tail before sampling, so unlikely tokens are never drawn. The sample counts follow the renormalised probabilities.

# %% [markdown]
# ## Step 8 (item 23): maximum likelihood is "pick the parameter that makes the data least surprising"
#
# Observe `heads` heads in `flips` coin flips. For each candidate heads-probability `theta`, the **log-likelihood** is `heads * log(theta) + (flips - heads) * log(1 - theta)`. The **maximum-likelihood estimate** is the `theta` that maximises it; for a coin it is simply `heads / flips`. Training a language model by minimising cross-entropy is the same thing.
#
# **Say it aloud:** `heads * np.log(theta) + tails * np.log(1 - theta)` is "heads times log theta plus tails times log one minus theta".
#
# **Predict first:** with 7 heads in 10 flips, where is the peak?

# %%
heads, flips = 7, 10                    # <- edit me
tails = flips - heads
theta = np.linspace(0.001, 0.999, 999)
ll = heads * np.log(theta) + tails * np.log(1 - theta)
best = theta[np.argmax(ll)]
print(f"grid maximum at theta = {best:.3f};  heads/flips = {heads / flips:.3f}")
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(theta, ll); ax.axvline(heads / flips, color="r", ls="--", label="heads / flips")
ax.set_ylim(ll.max() - 10, ll.max() + 1); ax.set_xlabel("theta"); ax.set_ylabel("log-likelihood"); ax.legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The grid's best value equals the fraction of heads. Multiply both counts by ten (`70, 100`): same peak, but the curve becomes much narrower, because more data pins the parameter down more tightly.

# %% [markdown]
# ## Step 9 (items 26 to 28): entropy, cross-entropy and KL divergence
#
# **Entropy** `H(p) = -sum p log2 p` is the average surprise, in bits, of outcomes drawn from `p`. **Cross-entropy** `H(p, q) = -sum p log2 q` is the average surprise when outcomes come from `p` but you predicted `q`. Their gap is the **KL divergence** `KL(p || q) = sum p log2(p / q)`, which is never negative and is zero only when `q = p`. **Perplexity** `2**H` is "the effective number of equally likely choices".
#
# **Say it aloud:** `-p @ np.log2(q)` is "minus the sum of p times log base two of q".
#
# **Predict first:** is `KL(p || q)` equal to `KL(q || p)`?

# %%
p = np.array([0.75, 0.25])              # <- edit me (the true distribution)
q = np.array([0.5, 0.5])                # <- edit me (the model's prediction; no zeros where p > 0)

H = -p @ np.log2(p)
CE = -p @ np.log2(q)
KL_pq = p @ np.log2(p / q)
KL_qp = q @ np.log2(q / p)
print(f"H(p) = {H:.6f} bits   perplexity 2**H = {2 ** H:.4f}")
print(f"H(p, q) = {CE:.6f} bits")
print(f"KL(p||q) = {KL_pq:.6f} bits;  H(p, q) - H(p) = {CE - H:.6f}")
print(f"KL(q||p) = {KL_qp:.6f} bits")
print()
_ = show_item("cross_entropy")
print()
_ = show_item("kl")

# %% [markdown]
# **What to notice.** Cross-entropy equals entropy plus KL, so minimising cross-entropy over `q` (what training does) is minimising KL to the data distribution. KL is not symmetric: the two directions give different numbers. The cell below shows how cross-entropy changes as `q` moves, for this `p`.

# %%
qs = np.linspace(0.01, 0.99, 197)
ce_curve = [-(p[0] * np.log2(a) + p[1] * np.log2(1 - a)) for a in qs]
print(f"lowest cross-entropy at q[0] = {qs[int(np.argmin(ce_curve))]:.2f}  (p[0] = {p[0]}), value {min(ce_curve):.4f} = H(p)")
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(qs, ce_curve, label="H(p, q)"); ax.axhline(H, color="r", ls="--", label="H(p)")
ax.set_xlabel("q[0] (the model's probability of outcome 0)"); ax.set_ylabel("bits"); ax.legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# ## Step 10 (item 31): a Markov chain, the idea behind a bigram model
#
# A two-state chain moves with transition matrix `P`: row `i` gives the probabilities of the next state given the current state `i`. Starting from a distribution `d`, the next distribution is `d @ P`. Repeating converges to the **stationary** distribution `pi`, which satisfies `pi @ P = pi`.
#
# **Say it aloud:** `d @ P` is "the current distribution times the transition matrix".
#
# **Predict first:** starting surely in state A, after many steps, is A or B more likely?

# %%
P = np.array([[0.75, 0.25],
              [0.50, 0.50]])            # <- edit me (rows sum to 1)
d = np.array([1.0, 0.0])                # <- edit me (start distribution)
for step in range(1, 7):
    d = d @ P
    print(f"step {step}: P(A) = {d[0]:.6f}, P(B) = {d[1]:.6f}")
vals, vecs = np.linalg.eig(P.T)
pi = np.real(vecs[:, np.argmin(np.abs(vals - 1))]); pi /= pi.sum()
print("stationary pi (eigenvector of P^T for eigenvalue 1):", pi, " check pi @ P - pi =", pi @ P - pi)
print()
_ = show_item("markov")

# %% [markdown]
# **What to notice.** The distribution converges to `pi` regardless of the start (try `d = [0, 1]`). A bigram language model is a Markov chain whose states are tokens.

# %% [markdown]
# ## Step 11 (item 32): calibration
#
# A model is **calibrated** if, among predictions made with confidence 0.9, about 90% are correct. Group predictions by confidence, compare each group's accuracy with its confidence, and average the gaps: the expected calibration error (ECE, here with equal-weight bins as in the lesson's snippet). The **Brier score** is the mean squared difference between confidence and outcome.
#
# **Say it aloud:** `abs(accuracy_in_bin - confidence_of_bin)` is "the calibration gap of that bin".
#
# **Predict first:** with the lesson's eight predictions, is the model over- or under-confident?

# %%
confidence = np.array([.6, .6, .6, .6, .9, .9, .9, .9])   # <- edit me
correct = np.array([1, 1, 0, 0, 1, 1, 1, 0])              # <- edit me (1 = prediction was right)

levels = np.unique(confidence)
acc = np.array([correct[confidence == c].mean() for c in levels])
for c, a_ in zip(levels, acc):
    print(f"confidence {c}: accuracy {a_:.3f}, gap {a_ - c:+.3f}")
print(f"ECE (equal-weight bins) = {np.mean(np.abs(acc - levels)):.4f};  Brier = {np.mean((confidence - correct) ** 2):.4f}")
fig, ax = plt.subplots(figsize=(3.6, 3.6))
ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
ax.plot(levels, acc, "o-", label="this model")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
print()
_ = show_item("calibration")

# %% [markdown]
# **What to notice.** Points below the diagonal are over-confident (accuracy lower than claimed). Change `correct` so that three of the four 0.6 predictions are right (for example `[1, 1, 1, 0, 1, 1, 1, 0]`) and watch that bin's gap change sign: the model becomes under-confident there.

# %% [markdown]
# ## Try it
#
# Predict first, then run the worked answer.
#
# **Try it 1 (Step 2).** Raise the prevalence to 20% with the same test. Predict whether the posterior is now above or below one half.

# %%
prev_, sens_, fpr_ = 0.20, 0.90, 0.05
post_ = prev_ * sens_ / (prev_ * sens_ + (1 - prev_) * fpr_)
print(f"P(sick | positive) at prevalence {prev_}: {post_:.4f}")

# %% [markdown]
# **Try it 2 (Step 9).** Predict the entropy and perplexity of a uniform distribution over 8 outcomes.

# %%
u8 = np.ones(8) / 8
H8 = -u8 @ np.log2(u8)
print(f"H = {H8} bits, perplexity = {2 ** H8}: eight equally likely choices")

# %% [markdown]
# **Try it 3 (Step 7).** For `p = [0.4, 0.3, 0.15, 0.1, 0.05]`, which tokens does top-p with `top_p = 0.9` keep?

# %%
p_ = np.array([0.4, 0.3, 0.15, 0.1, 0.05])
cum = np.cumsum(p_)
print("cumulative:", cum, "-> keep the first", int(np.searchsorted(cum, 0.9) + 1), "tokens (the first cumulative value >= 0.9)")

# %% [markdown]
# **Try it 4 (Step 6).** If the SD of a mean is 0.04 at `n = 100`, predict it at `n = 400` and `n = 1600`; check with the experiment's theory column formula.

# %%
for n_ in (100, 400, 1600):
    print(f"n = {n_}: 0.4/sqrt(n) = {0.4 / np.sqrt(n_):.4f}")
