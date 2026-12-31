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
# # Prereq 072 workbench: entropy, cross-entropy and KL divergence
#
# Companion to [lesson 072](../../prereq/lessons/09_information_and_learning/072_finite_entropy_cross_entropy_and_kl_divergence.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: a probability, the world `p` and the belief `q`, the number of random pairs, the mixing weight, the smoothing amount, the logits and targets of a batch. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end. The notebook uses the standard library, NumPy, Matplotlib and SymPy. The lesson's one PyTorch check is not repeated here.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f072.py`; the cell loads that file by its path so the notebook can draw the same pictures from your numbers.
#
# **Say it aloud:** "import math" makes `math.log` (natural logarithm) and `math.log2` (base-2 logarithm) available.
#
# **Predict first:** the cell prints the names of the figure functions it found. How many figures does the lesson show?

# %%
import importlib.util
import math
import shutil
import tempfile
from fractions import Fraction as F
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f072.py"
spec = importlib.util.spec_from_file_location("f072", script)
f072 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f072)

TMP = Path(tempfile.mkdtemp(prefix="pq072_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print(sorted(name.strip("_") for name in dir(f072) if name.startswith("_") and not name.startswith("__")))

# %% [markdown]
# **What to notice.** Seven figure functions and one helper (`entropy_bits`). `show(f072._surprise, marks=(0.5, 0.25))` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: surprise is a number of yes/no questions
#
# The counter requires `n = 2**k` for an integer `k >= 0`; it does not solve the guessing game for other counts. The cell counts how many halvings single out one of `n` equally likely outcomes, and compares the count with `log2(1/p)`. Then it prints the surprise of one probability of your choice in bits and in nats.
#
# **Say it aloud:** "the surprise of an outcome with probability p is log base two of one over p, in bits."
#
# In the printout, `f"..."` evaluates expressions inside braces. `:3d` prints an integer in a field at least three characters wide; `.1f` keeps one decimal place, and `.6f` keeps six. These formats change the display, not the stored value.
#
# **Predict first:** how many questions for 32 equally likely outcomes? What is the surprise of `p = 0.2`: between which two whole numbers of bits?

# %%
def questions_needed(n_equal_outcomes):
    """Count exact halvings; require 2**k outcomes for an integer k >= 0."""
    candidates, count = n_equal_outcomes, 0
    while candidates > 1:
        candidates = candidates // 2
        count = count + 1
    return count


for n in (2, 4, 8, 32):   # <- edit me: powers of two
    print(f"{n:3d} equally likely outcomes: questions = {questions_needed(n)}, log2(1/p) = {math.log2(n):.1f}")

p_one = 0.2   # <- edit me: any probability with 0 < p <= 1
print(f"p = {p_one}: surprise = {math.log2(1 / p_one):.6f} bits = {math.log(1 / p_one):.6f} nats")

# %% [markdown]
# **What to notice.** The count of questions equals `log2(1/p)` when `n` is a power of two. For `p = 0.2` the surprise is 2.32 bits: between 2 (for `p = 1/4`) and 3 (for `p = 1/8`), because 0.2 lies between those probabilities. A surprise need not be a whole number.

# %% [markdown]
# ## Step 2: the surprise curve
#
# The cell draws surprise against probability with the lesson's figure function and marks the probabilities you list.
#
# **Say it aloud:** "halve the probability, add one bit."
#
# **Predict first:** if you mark `p = 0.0625`, at what height will the marker sit?

# %%
marks = (0.5, 0.25, 0.0625)   # <- edit me: probabilities to mark
show(f072._surprise, marks=marks)

# %% [markdown]
# **What to notice.** `0.0625 = 1/16`, so its marker is at 4 bits. The right-hand axis shows the same heights in nats. The curve rises without limit as `p` falls to 0 and reaches 0 at `p = 1`.

# %% [markdown]
# ## Step 3: bits and nats
#
# The cell converts an amount in bits to nats and back, and checks the ratio on several probabilities.
#
# **Say it aloud:** "one bit is the natural log of two nats, about zero point six nine three."
#
# **Predict first:** is 2 bits more or less than 1.5 nats?

# %%
bits = 2.0   # <- edit me
nats = bits * math.log(2)
print(f"{bits} bits = {nats:.6f} nats; back to bits: {nats / math.log(2):.6f}")
for p_k in (0.9, 0.5, 0.2, 0.01):
    print(f"p = {p_k}: nats / bits = {math.log(1 / p_k) / math.log2(1 / p_k):.6f}")

# %% [markdown]
# **What to notice.** 2 bits is 1.386 nats, so it is less than 1.5 nats. The ratio nats/bits is `ln 2 ≈ 0.693147` for every probability: the two units differ by one fixed factor.

# %% [markdown]
# ## Step 4: the log inequality `ln x <= x - 1`
#
# The cell prints `ln x`, `x - 1` and their gap for values of `x` you choose, then draws the curve and the line.
#
# **Say it aloud:** "the natural log of x is at most x minus one, with equality only at x equals one."
#
# **Predict first:** for which `x` in the list is the gap smallest? Can any gap be negative?

# %%
xs = (0.1, 0.5, 0.9, 1.0, 1.1, 2.0, 5.0)   # <- edit me: positive numbers
for x in xs:
    print(f"x = {x:4.1f}   ln x = {math.log(x):9.6f}   x - 1 = {x - 1:9.6f}   gap = {(x - 1) - math.log(x):.6f}")
show(f072._log_tangent, x_mark=0.5)   # <- edit me: x_mark between 0.1 and 2.9

# %% [markdown]
# **What to notice.** The gap is 0 at `x = 1` and positive everywhere else; it is small near 1 and grows on both sides. In Gibbs' proof, `x` is the ratio `q_i / p_i` for one outcome.

# %% [markdown]
# ## Step 5: `x ln x` near zero
#
# The cell prints `-x ln x` and the bound `2 sqrt(x)` for shrinking `x`.
#
# **Say it aloud:** "the limit of x log x, as x goes to zero from above, is zero."
#
# **Predict first:** `-ln x` grows as `x` shrinks. Does `-x ln x` grow or shrink?

# %%
for k in range(1, 9):   # <- edit me: try range(1, 13)
    x = 10.0 ** (-k)
    print(f"x = {x:7.0e}   -x ln x = {-x * math.log(x):.9f}   2 sqrt(x) = {2 * math.sqrt(x):.9f}")

# %% [markdown]
# **What to notice.** `-x ln x` shrinks toward 0 and stays below the bound. That is why an outcome with probability 0 is given the entropy term 0. No logarithm of 0 is ever taken.

# %% [markdown]
# ## Step 6: entropy term by term
#
# The cell prints each outcome's surprise and its contribution `p * surprise`, in bits, and the total in bits and nats.
#
# **Say it aloud:** "entropy is probability times surprise, summed over the outcomes that can happen."
#
# **Predict first:** for `p = (1/2, 1/4, 1/8, 1/8)` write the four contributions and the total before running.

# %%
def entropy_table(p):
    assert sum(p) == 1 and min(p) >= 0, "p must be a probability vector"
    total = 0.0
    for i, x in enumerate(p, start=1):
        if x == 0:
            print(f"  outcome {i}: p = 0, skipped")
            continue
        surprise = math.log2(1 / x)
        total += float(x) * surprise
        print(f"  outcome {i}: p = {str(x):>5}  surprise = {surprise:.6f} bits  contribution = {float(x) * surprise:.6f}")
    print(f"  entropy = {total:.6f} bits = {total * math.log(2):.6f} nats")
    return total


p_world = [F(1, 2), F(1, 4), F(1, 8), F(1, 8)]   # <- edit me: exact fractions that sum to 1
h_world = entropy_table(p_world)

# %% [markdown]
# **What to notice.** Contributions `0.5, 0.5, 0.375, 0.375`; total 1.75 bits. The two rare outcomes have the largest surprise (3 bits) and the smallest contributions, because they happen least often.

# %% [markdown]
# ## Step 7: cross-entropy and KL divergence, term by term
#
# The cell takes a world `p` and a belief `q` and prints, for each outcome, the surprise under each and the extra surprise weighted by `p`.
#
# **Say it aloud:** "cross-entropy: weights from p, logarithm of q. KL divergence: cross-entropy minus entropy."
#
# **Predict first:** for the weather example below, which outcome has a negative contribution to the KL divergence, and why?

# %%
names = ["sun", "cloud", "rain"]
p = [F(1, 2), F(1, 4), F(1, 4)]   # <- edit me: the world
q = [F(1, 4), F(1, 4), F(1, 2)]   # <- edit me: the belief (keep every entry positive in this cell)

h = ce = kl = 0.0
for name, p_i, q_i in zip(names, p, q):
    s_p, s_q = math.log2(1 / p_i), math.log2(1 / q_i)
    h += float(p_i) * s_p
    ce += float(p_i) * s_q
    kl += float(p_i) * (s_q - s_p)
    print(f"{name:6s} p = {str(p_i):>4}  q = {str(q_i):>4}  surprise under p = {s_p:.3f}  under q = {s_q:.3f}  p * extra = {float(p_i) * (s_q - s_p):+.3f}")
print(f"H(p) = {h:.4f} bits   H(p, q) = {ce:.4f} bits   D(p || q) = {kl:.4f} bits   H(p, q) - H(p) = {ce - h:.4f} bits")

# %% [markdown]
# **What to notice.** Rain has the negative contribution (`-0.250`): the belief gives rain more probability (1/2) than the world does (1/4), so the believer is less surprised by rain than the truth warrants. The total is still positive, 0.25 bits, and it equals cross-entropy minus entropy.

# %% [markdown]
# ## Step 8: the loss as a function of the belief (a plot you can change)
#
# A coin shows heads with probability `a` (the world). You predict heads with probability `b` (the belief). The cell plots the cross-entropy `H(p, q)` in bits against `b`, and marks its lowest point.
#
# **Say it aloud:** "the cross-entropy is smallest when the belief equals the world, and its smallest value is the entropy."
#
# **Predict first:** for `a = 0.8`, at which `b` is the curve lowest, and how high is it there?

# %%
a = 0.8   # <- edit me: the world's probability of heads, strictly between 0 and 1

bs = np.linspace(0.01, 0.99, 197)
cross = -(a * np.log2(bs) + (1 - a) * np.log2(1 - bs))
entropy_a = -(a * math.log2(a) + (1 - a) * math.log2(1 - a))

fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(bs, cross, color="#0072B2", linewidth=2.5, label="cross-entropy H(p, q) for belief b")
ax.axhline(entropy_a, color="#777777", linestyle=":", linewidth=2, label=f"entropy H(p) = {entropy_a:.3f} bits (the floor)")
ax.plot([a], [entropy_a], marker="o", markersize=10, color="#D55E00", label=f"lowest point: b = a = {a}")
ax.set_xlabel("b = believed probability of heads")
ax.set_ylabel("average surprise in bits")
ax.set_ylim(0, 4)
ax.set_title("The gap between the curve and the dotted line is the KL divergence")
ax.grid(alpha=0.3)
ax.legend()
plt.show()
print(f"lowest value on the grid: {cross.min():.4f} bits at b = {bs[cross.argmin()]:.3f}; entropy = {entropy_a:.4f} bits")

# %% [markdown]
# **What to notice.** The curve touches the dotted floor only at `b = a`. Everywhere else it is above the floor, and the height above it is `D(p || q)`: Gibbs' inequality as a picture. The curve shoots up at both ends, where the belief gives almost no probability to an outcome that does occur.

# %% [markdown]
# ## Step 9: the rules for zeros
#
# The cell defines one function that returns entropy, cross-entropy and KL divergence in nats and handles every zero case before taking a logarithm. It then runs four pairs.
#
# **Say it aloud:** "if p is zero, skip the label. If p is positive and q is zero, the answer is infinity."
#
# **Predict first:** for each pair, say "finite" or "infinite" before running.

# %%
def info(p, q):
    """(H(p), H(p, q), D(p || q)) in nats for exact probability vectors on the same labels."""
    assert len(p) == len(q) and sum(p) == 1 and sum(q) == 1
    h = sum(float(x) * math.log(1 / x) for x in p if x > 0)
    if any(x > 0 and y == 0 for x, y in zip(p, q)):
        return h, math.inf, math.inf
    ce = sum(float(x) * math.log(1 / y) for x, y in zip(p, q) if x > 0)
    return h, ce, ce - h


pairs = {   # <- edit me: add your own pair
    "wasted support": ([F(1, 2), F(1, 2), F(0)], [F(1, 4), F(1, 4), F(1, 2)]),
    "missing support": ([F(1, 2), F(1, 2), F(0)], [F(1), F(0), F(0)]),
    "reverse direction": ([F(1), F(0), F(0)], [F(1, 2), F(1, 2), F(0)]),
    "zero in both": ([F(1), F(0)], [F(1), F(0)]),
}
for label, (p_k, q_k) in pairs.items():
    print(f"{label:18s}", "  ".join(f"{value:.6f}" for value in info(p_k, q_k)))

# %% [markdown]
# **What to notice.** Only "missing support" is infinite: an outcome with `p = 1/2` is given `q = 0`. Reversing that pair is finite (`ln 2`). "Wasted support" is finite and positive although `q` has the right proportions on the outcomes that occur: half of `q`'s mass is spent on an outcome that never happens, and that costs `-ln(1/2) = ln 2`.

# %% [markdown]
# ## Step 10: Gibbs' inequality on random pairs
#
# The cell draws many random pairs of distributions, computes `D(p || q)` for each, and counts negative totals and negative terms.
#
# **Say it aloud:** "the K L divergence is never negative, although single terms can be."
#
# **Predict first:** how many of the pairs will have a negative total? How many will have at least one negative term?

# %%
n_pairs = 5000   # <- edit me
k_outcomes = 4   # <- edit me
gen = np.random.default_rng(72)
P = gen.dirichlet(np.ones(k_outcomes), size=n_pairs)
Q = gen.dirichlet(np.ones(k_outcomes), size=n_pairs)
terms = P * (np.log(P) - np.log(Q))
D = terms.sum(axis=1)
print("shape of the array of terms:", terms.shape)
print("smallest total:", f"{D.min():.6f}", "  mean total:", f"{D.mean():.4f}")
print("pairs with a negative total:", int((D < 0).sum()))
print("pairs with at least one negative term:", int((terms.min(axis=1) < 0).sum()), "of", n_pairs)
show(f072._kl_scatter, n=2000, k=k_outcomes, seed=72)

# %% [markdown]
# **What to notice.** No total is negative. Every pair has a negative term: two different distributions that both sum to 1 must have some outcome where `q` is larger than `p`, and that term is negative. In the scatter plot no dot is left of or below zero, and few dots are on the dashed diagonal: the two directions of KL rarely agree.

# %% [markdown]
# ## Step 11: KL has a direction
#
# The cell computes both directions for one pair, exactly, and draws the per-outcome contributions.
#
# **Say it aloud:** "K L of p from q takes its weights from p. K L of q from p takes its weights from q."
#
# **Predict first:** for the pair below, which direction is larger? Trace outcome 1 in both directions.

# %%
p_dir = [F(1, 2), F(1, 4), F(1, 8), F(1, 8)]   # <- edit me: keep entries positive
q_dir = [F(1, 8), F(1, 2), F(1, 8), F(1, 4)]   # <- edit me


def kl_bits(first, second):
    return sum(float(x) * math.log2(x / y) for x, y in zip(first, second) if x > 0)


print("D(p || q) =", kl_bits(p_dir, q_dir), "bits")
print("D(q || p) =", kl_bits(q_dir, p_dir), "bits")
show(f072._kl_bars, p=tuple(float(x) for x in p_dir), q=tuple(float(x) for x in q_dir))

# %% [markdown]
# **What to notice.** 0.625 bits one way, 0.5 bits the other. Outcome 1 contributes `+1` when `p` supplies the weight (1/2) and `-0.25` when `q` does (1/8). Always say which direction you computed.

# %% [markdown]
# ## Step 12: the entropy of a coin, and mixing
#
# The cell mixes two coins with weight `lam` and compares the entropy of the mixture with the average of the two entropies. Then it draws the coin's entropy curve with the chord between the two coins.
#
# **Say it aloud:** "the entropy of the mixture is at least the weighted average of the entropies."
#
# **Predict first:** mixing a fair coin (`b = 0.5`) and a certain coin (`b = 1`) half and half gives which coin? Is its entropy above the fair coin's?

# %%
b1, b2, lam = 0.5, 1.0, 0.5   # <- edit me: two coins and a mixing weight between 0 and 1


def coin_entropy(b):
    return sum(x * math.log2(1 / x) for x in (b, 1 - b) if x > 0)


bm = lam * b1 + (1 - lam) * b2
print(f"mixture coin: b = {bm}")
print(f"H(b1) = {coin_entropy(b1):.6f}, H(b2) = {coin_entropy(b2):.6f}, average = {lam * coin_entropy(b1) + (1 - lam) * coin_entropy(b2):.6f} bits")
print(f"H(mixture) = {coin_entropy(bm):.6f} bits")
show(f072._coin_entropy, b1=b1, b2=b2, lam=lam, mark=0.9)

# %% [markdown]
# **What to notice.** The mixture is the coin with `b = 0.75`; its entropy 0.811 bits is above the average 0.5 and below the fair coin's 1 bit. Concavity promises "above the average", never "above both". On the figure, the round marker (the mixture) is above the cross on the chord (the average).

# %% [markdown]
# ## Step 13: logits and softmax
#
# The cell turns a list of scores (logits) into probabilities, shows that adding a constant to every logit changes nothing, and shows the loss of a two-label model approaching 0 without reaching it.
#
# **Say it aloud:** "softmax: exponentiate each logit, then divide by the total."
#
# **Predict first:** softmax of `(0, ln 2, ln 4, 0)` by hand. For logits `(g, 0)` and target label 1, is the loss ever exactly zero?

# %%
def softmax(z):
    weights = [math.exp(value) for value in z]
    total = sum(weights)
    return [w / total for w in weights]


z = [0.0, math.log(2), math.log(4), 0.0]   # <- edit me
print("softmax(z)     :", [round(value, 6) for value in softmax(z)])
print("softmax(z + 5) :", [round(value, 6) for value in softmax([value + 5 for value in z])])
for g in (0, 2, 5, 10, 20, 40):   # <- edit me
    print(f"g = {g:2d}   exact loss ln(1 + e^-g) = {math.log1p(math.exp(-g)):.3e}")

# %% [markdown]
# **What to notice.** The probabilities are `1/8, 1/4, 1/2, 1/8`, and the shift by 5 leaves them unchanged. The loss shrinks toward 0 and is positive for every finite `g`: with a one-hot target, 0 is an infimum that finite logits never reach. This cell chooses gaps directly; it does not run a training algorithm. The derivative `L'(g) = -1/(1 + exp(g))` is negative, but that fact alone does not prove that training makes the gap diverge. For example, gradient descent from `g = 0` with step sizes `2**(-t-1)` has positive increments smaller than those step sizes. After `T` steps its gap is less than their sum, `1 - 2**(-T) < 1`, so it cannot diverge. The lesson's `072-25` runs this counterexample.

# %% [markdown]
# ## Step 14: label smoothing moves the floor
#
# This experiment requires `K >= 2` and `0 < eps < 1`. For `K = 1`, one-hot and uniform both equal `(1)`, so smoothing leaves entropy 0 and finite-logit softmax already attains it.
#
# The cell builds one smoothed target, computes its entropy (the floor for a freely chosen prediction), and evaluates the plain and smoothed losses for a model that gives `p_correct` to the correct class. Then it draws both losses. For a batch, a shared model attains the mean target entropy only if it can match all targets simultaneously.
#
# **Say it aloud:** "the smoothed target is one minus epsilon times one-hot plus epsilon times uniform; the lowest possible loss is its entropy."
#
# **Predict first:** for `K = 4` and `eps = 0.1`, what is the target's largest entry? At which `p_correct` is the smoothed loss smallest?

# %%
K, eps = 4, 0.1   # <- edit me: K >= 2 classes, 0 < eps < 1
assert K >= 2 and 0 < eps < 1

target = [(1 - eps) * (1.0 if k == 0 else 0.0) + eps / K for k in range(K)]
floor = sum(t * math.log(1 / t) for t in target)
print("smoothed target:", [round(t, 6) for t in target])
print(f"floor = entropy of the target = {floor:.6f} nats")
for p_correct in (0.5, 0.9, target[0], 0.99, 0.999999):
    q_model = [p_correct if k == 0 else (1 - p_correct) / (K - 1) for k in range(K)]
    plain = math.log(1 / q_model[0])
    smoothed = sum(t * math.log(1 / q_k) for t, q_k in zip(target, q_model))
    print(f"p(correct) = {p_correct:.6f}   plain = {plain:.6f}   smoothed = {smoothed:.6f}")
show(f072._smoothing_floor, K=K, eps=eps)

# %% [markdown]
# **What to notice.** The target is `(0.925, 0.025, 0.025, 0.025)`. The smoothed loss is smallest, 0.348780 nats, when the model's probabilities equal the target; the plain loss keeps falling as the model grows more confident, and the smoothed loss rises again. For this freely chosen prediction, smoothing replaces an unattained infimum by a minimum at finite logits. This statement about the objective does not prove that a training algorithm reaches its optimum.

# %% [markdown]
# ## Step 15: the loss of a model on a batch of tokens, three ways
#
# For successive positions in one sequence, the probability chain rule gives `Q(y1,y2,y3) = Q(y1) Q(y2|y1) Q(y3|y1,y2)`. The factors condition on earlier observed tokens; independence is not needed. Minus the log turns the product into the sum of losses. An arbitrary batch can also contain positions from different sequences; its average per-position loss is still defined.
#
# Three positions, four tokens. The cell computes the mean negative log-probability of the correct token by the hand formula, with plain Python loops, and with NumPy arrays.
#
# **Say it aloud:** "the loss is the mean, over positions, of minus the log of the probability given to the correct token."
#
# **Predict first:** work out the three probabilities of the correct tokens by hand (exponentiate, add, divide). What is the mean loss in bits?

# %%
weights = [[1, 2, 4, 1], [4, 8, 2, 2], [1, 10, 4, 1]]   # <- edit me: positive whole numbers; logits are their logs
targets = [2, 0, 0]                                      # <- edit me: index of the correct token per position
logits = [[math.log(w) for w in row] for row in weights]

hand = sum(math.log(sum(row) / row[t]) for row, t in zip(weights, targets)) / len(targets)

losses = []
for row, t in zip(logits, targets):
    exps = [math.exp(value) for value in row]
    losses.append(-math.log(exps[t] / sum(exps)))
plain = sum(losses) / len(losses)

Z, T = np.array(logits), np.array(targets)
log_q = Z - np.log(np.exp(Z).sum(axis=1, keepdims=True))
with_numpy = float(-log_q[np.arange(len(T)), T].mean())

print("per-position losses:", [round(value, 6) for value in losses])
print(f"hand formula : {hand:.12f}")
print(f"plain Python : {plain:.12f}")
print(f"NumPy        : {with_numpy:.12f}")
print(f"in bits: {hand / math.log(2):.6f}   perplexity: {math.exp(hand):.6f}")
show(f072._loss_vs_prob, token_probs=tuple(math.exp(-value) for value in losses), ppl=20.0)

# %% [markdown]
# **What to notice.** The correct tokens received `1/2`, `1/4` and `1/16`; their losses are `ln 2`, `2 ln 2` and `4 ln 2`; the mean is `7/3` bits, 1.617343 nats, by all three routes. On the figure the three tokens sit on the curve `-ln p`; the worst-predicted token is highest, and it pulls the mean up the most.

# %% [markdown]
# ## Step 15b: repeated context, conflicting next tokens
#
# Each one-hot target has entropy 0. That bounds every position's loss below by 0, but does not make 0 the infimum of a shared model's batch loss. With identical model inputs and deterministic prediction, the two positions below must use the same `q = (a, 1-a)`, although their labels differ.
#
# **Say it aloud:** "a per-position lower bound need not be jointly approachable by one model."
#
# **Predict first:** can either `a` close to 0 or `a` close to 1 make both losses small? Does smoothing remove the conflicting targets?

# %%
import math

hard_targets = [[1.0, 0.0], [0.0, 1.0]]
eps = 0.1  # <- edit me: 0 < eps < 1
smooth_targets = [[(1 - eps) * x + eps / 2 for x in t] for t in hard_targets]


def cross_entropy(target, prediction):
    return sum(-x * math.log(y) for x, y in zip(target, prediction) if x > 0)


print("same context twice; labels 0 and 1")
print("  a     mean hard loss   mean smoothed loss")
for a in (0.25, 0.5, 0.75):
    q = [a, 1 - a]  # the same prediction must serve both positions
    hard = sum(cross_entropy(t, q) for t in hard_targets) / 2
    smooth = sum(cross_entropy(t, q) for t in smooth_targets) / 2
    print(f"{a:.2f}    {hard:.6f}         {smooth:.6f}")
print(f"each hard target's entropy = {cross_entropy(hard_targets[0], hard_targets[0]):.6f}")
print(f"each smoothed target's entropy = {cross_entropy(smooth_targets[0], smooth_targets[0]):.6f}")
print(f"best shared prediction (1/2, 1/2): mean loss = {math.log(2):.6f}")

# %% [markdown]
# **What to notice.** The mean is `-ln(a*(1-a))/2`. Since `a*(1-a) = 1/4 - (a-1/2)**2 <= 1/4`, its minimum is `ln 2`, attained at `a = 1/2` by logits `(0, 0)`. For the default smoothing amount, both targets have entropy about 0.198515 nats, yet their best shared prediction still costs about 0.693147 nats. The mean target entropy is a lower bound; attaining it needs one model to match every target at once.

# %% [markdown]
# ## Step 16: perplexity
#
# The cell turns losses into perplexities and compares two recipes for a batch.
#
# **Say it aloud:** "perplexity is e to the mean loss: the number of equally likely choices with the same loss."
#
# **Predict first:** what loss, in nats, is perplexity 20? What is the perplexity of a model that gives every correct token probability 1/20?

# %%
ppl = 20.0   # <- edit me
print(f"perplexity {ppl:g}: loss = {math.log(ppl):.6f} nats = {math.log2(ppl):.6f} bits per token; "
      f"geometric mean of p(correct) = {1 / ppl:.4f}")
steady = [1 / 20] * 100
mixed = [1.0] * 50 + [1 / 400] * 50
for label, probs in (("always 1/20", steady), ("half certain, half 1/400", mixed)):
    mean_loss = sum(math.log(1 / x) for x in probs) / len(probs)
    print(f"{label:25s}: perplexity = {math.exp(mean_loss):.4f}, arithmetic mean of p(correct) = {sum(probs) / len(probs):.5f}")
per_token = [math.exp(value) for value in losses]
print("mean of per-token perplexities (wrong):", round(sum(per_token) / len(per_token), 6))
print("exp of the mean loss (right)          :", round(math.exp(sum(losses) / len(losses)), 6))

# %% [markdown]
# **What to notice.** Perplexity 20 corresponds to loss `ln 20 ≈ 2.9957` nats per token. It measures observed-token log loss, not the entropy of the model's own prediction. For `q = (0.05, 0.95)` and observed first label, perplexity is 20 while `H(q) ≈ 0.198515` nats. A population entropy bounds expected fresh-data loss; a finite held-out mean can fall below that bound through sampling variation. Two very different models have the same perplexity 20. Averaging per-token perplexities gives 7.33 for the batch; the correct value, the exponential of the mean loss, is 5.04. Exponentiate once, at the end.

# %% [markdown]
# ## Step 17: the identity `H(p, q) = H(p) + D(p || q)`, exactly
#
# The cell uses SymPy to keep logarithms as symbols and checks the identity with no rounding.
#
# **Say it aloud:** "cross-entropy equals entropy plus K L divergence."
#
# **Predict first:** for `p = (1/2, 1/4, 1/4)` and uniform `q`, what is `H(p, q)` in bits, exactly?

# %%
p_sym = [sp.Rational(1, 2), sp.Rational(1, 4), sp.Rational(1, 4)]   # <- edit me
q_sym = [sp.Rational(1, 3)] * 3                                      # <- edit me
H_sym = sum(-x * sp.log(x, 2) for x in p_sym)
CE_sym = sum(-x * sp.log(y, 2) for x, y in zip(p_sym, q_sym))
KL_sym = sum(x * sp.log(x / y, 2) for x, y in zip(p_sym, q_sym))
print("H(p)      =", sp.nsimplify(sp.simplify(H_sym)), "bits")
print("H(p, q)   =", sp.simplify(CE_sym), "bits")
print("D(p || q) =", sp.simplify(KL_sym), "=", sp.N(KL_sym, 6), "bits")
print("H(p, q) - H(p) - D(p || q) =", sp.simplify(CE_sym - H_sym - KL_sym))

# %% [markdown]
# **What to notice.** `H(p, q) = log(3)/log(2)`, which is `log2(3)`; the divergence is `log2(3) - 3/2 ≈ 0.0849625` bits; and the identity's two sides differ by exactly `0`, as a symbolic fact.

# %% [markdown]
# ## Try it 1
#
# Compute by hand, then check: `H(p)`, `H(p, q)` and `D(p || q)` in bits for `p = (3/4, 1/4)` and `q = (1/2, 1/2)`.

# %%
p1, q1 = [F(3, 4), F(1, 4)], [F(1, 2), F(1, 2)]
h1 = sum(float(x) * math.log2(1 / x) for x in p1)
ce1 = sum(float(x) * math.log2(1 / y) for x, y in zip(p1, q1))
print(f"H = {h1:.6f} bits, CE = {ce1:.6f} bits, KL = {ce1 - h1:.6f} bits")
assert abs((ce1 - h1) - 0.188722) < 1e-6

# %% [markdown]
# **Worked answer.** Surprises under `p`: `log2(4/3) ≈ 0.415037` and `2` bits; entropy `3/4 × 0.415037 + 1/4 × 2 ≈ 0.811278` bits. Under `q` both surprises are 1 bit, so the cross-entropy is 1 bit. Divergence `1 − 0.811278 = 0.188722` bits.

# %% [markdown]
# ## Try it 2
#
# For `p = (1/2, 1/2, 0)` and `q = (1/4, 1/4, 1/2)`: find `q(S)`, the rescaled `r`, and check `D(p || q) = D(p || r) − ln q(S)`. Then compute both directions for `p` against `q' = (1, 0, 0)`.

# %%
p2 = [F(1, 2), F(1, 2), F(0)]
q2 = [F(1, 4), F(1, 4), F(1, 2)]
support = [i for i, x in enumerate(p2) if x > 0]
s = sum(q2[i] for i in support)
r = [q2[i] / s if i in support else F(0) for i in range(len(q2))]
print("q(S) =", s, "  r =", [str(x) for x in r])
print(f"D(p || q) = {info(p2, q2)[2]:.6f}   D(p || r) - ln q(S) = {info(p2, r)[2] - math.log(s):.6f}")
q2b = [F(1), F(0), F(0)]
print("D(p || q') =", info(p2, q2b)[2], "  D(q' || p) =", round(info(q2b, p2)[2], 6))
assert info(p2, q2b)[2] == math.inf

# %% [markdown]
# **Worked answer.** `q(S) = 1/2`, `r = (1/2, 1/2, 0) = p`, so `D(p || r) = 0` and `D(p || q) = −ln(1/2) = ln 2 ≈ 0.693147`. Against `q' = (1, 0, 0)`: `D(p || q')` is infinite, because label 2 has `p = 1/2` and `q' = 0`; `D(q' || p) = ln 2`, finite, because `q'` puts weight only on label 1, where `p` is positive.

# %% [markdown]
# ## Try it 3
#
# A model's logits at one position are `(ln 3, ln 1, ln 1, ln 3)` and the correct token is token 0. Find the loss in nats and in bits. Then: what would the loss be if all four logits were equal?

# %%
row3 = [math.log(3), math.log(1), math.log(1), math.log(3)]
q3 = softmax(row3)
loss3 = math.log(1 / q3[0])
print("probabilities:", [round(value, 6) for value in q3])
print(f"loss = {loss3:.6f} nats = {loss3 / math.log(2):.6f} bits;  uniform loss = ln 4 = {math.log(4):.6f} nats")
assert abs(q3[0] - 3 / 8) < 1e-12

# %% [markdown]
# **Worked answer.** Exponentials `3, 1, 1, 3`, total 8, so the correct token has probability `3/8`. Loss `ln(8/3) ≈ 0.980829` nats `≈ 1.415037` bits. With equal logits every token has probability `1/4` and the loss is `ln 4 ≈ 1.386294` nats, 2 bits. The model beats uniform at this position by about 0.41 nats.

# %% [markdown]
# ## Try it 4
#
# A model's mean loss is 2.5 nats per token. Find its perplexity and its loss in bits. A second model has perplexity 10. Which is better, and by how many bits per token?

# %%
loss_a = 2.5
ppl_a = math.exp(loss_a)
loss_b = math.log(10.0)
print(f"model A: perplexity {ppl_a:.4f}, {loss_a / math.log(2):.4f} bits per token")
print(f"model B: perplexity 10, loss {loss_b:.4f} nats = {loss_b / math.log(2):.4f} bits per token")
print(f"B is better by {(loss_a - loss_b) / math.log(2):.4f} bits per token")
assert ppl_a > 10

# %% [markdown]
# **Worked answer.** `exp(2.5) ≈ 12.1825`, and `2.5 / ln 2 ≈ 3.6067` bits. Perplexity 10 is `ln 10 ≈ 2.3026` nats `≈ 3.3219` bits. The second model is better by `3.6067 − 3.3219 = 0.2848` bits per token. Compare losses (or logs of perplexities), in one unit, on the same text.

# %% [markdown]
# ## Try it 5
#
# With `K = 10` classes and `eps = 0.2` (PyTorch's convention), find the smoothed target, the floor of the smoothed loss, and the plain loss and perplexity of a model that sits exactly at that floor.

# %%
K5, eps5 = 10, 0.2
target5 = [(1 - eps5) * (1.0 if k == 0 else 0.0) + eps5 / K5 for k in range(K5)]
floor5 = sum(t * math.log(1 / t) for t in target5)
plain5 = math.log(1 / target5[0])
print("target: correct class", round(target5[0], 6), " each other class", round(target5[1], 6))
print(f"floor = {floor5:.6f} nats; plain loss at the floor = {plain5:.6f} nats; perplexity = {math.exp(plain5):.6f}")
assert abs(sum(target5) - 1) < 1e-12

# %% [markdown]
# **Worked answer.** Correct class `0.8 + 0.2/10 = 0.82`; each other class `0.02`; sum `0.82 + 9 × 0.02 = 1`. Floor: `0.82 × ln(1/0.82) + 9 × 0.02 × ln(1/0.02) ≈ 0.162730 + 0.704164 = 0.866894` nats. At the floor the model's probabilities equal the target, so its plain loss is `ln(1/0.82) ≈ 0.198451` nats and its perplexity is `1/0.82 ≈ 1.219512`, although it predicts the correct class every time.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/09_information_and_learning/072_finite_entropy_cross_entropy_and_kl_divergence.md) and work its "More practice, fully worked" section on paper.
