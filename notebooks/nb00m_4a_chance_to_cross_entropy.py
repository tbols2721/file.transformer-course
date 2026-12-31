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
# # Notebook 0m-4A: From a chance to cross-entropy, one idea at a time
#
# Companion to [Math Foundations 4A: From a chance to cross-entropy](../tutorial/00_math_foundations_4a_chance_to_cross_entropy.md).
# The lesson's code is `code/math/chance_steps.py`. It holds a dictionary `EXAMPLES` with the exact snippets printed in the lesson (run one with `run_unit(name)`) and typed functions that compute the same quantities a second way: `two_dice_outcomes`, `event`, `probability`, `sum_distribution`, `frequency_table`, `bayes_by_counting`, `check_distribution`, `expected_value`, `variance`, `softmax`, `surprise_bits`, `entropy_bits`, `cross_entropy_bits`, `nats_to_bits`, `perplexity` and `experiment`. This notebook imports that file (nothing is copied) and feeds those functions numbers you can change.
#
# **What you can tinker with**
# - the event on two dice whose probability is counted (any condition you can write in Python)
# - the seed and the number of simulated rolls, with the running frequency plotted
# - the four cells of a count table for conditional probability, and the three rates of a medical test for Bayes' rule
# - the faces and probabilities of a die for expected value and standard deviation
# - the scores and the temperature of a softmax (plotted)
# - a five-word vocabulary with its probabilities, sampled with a seed
# - the "world" distribution `p` and the "belief" distribution `q` for entropy and cross-entropy (plotted)
# - the probability a model gave the correct answer, turned into loss in nats, loss in bits and perplexity
#
# Every value you can change is marked `# <- edit me`. Change it and re-run that cell (`Shift+Enter`).
#
# **Run time:** about ten seconds on a laptop CPU (most of it is one PyTorch import for a single check). Every random draw is seeded. Nothing is written to disk.
#
# **How to use each step.** Before each code cell there is a plain-words description, a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper *before* you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code
#
# **Say it aloud:** "import chance-steps as `ch`": "load the file; I will call its functions as `ch.something`."

# %%
import sys
sys.path.insert(0, "../code/math")     # the lesson's script lives here

import math
import random
from fractions import Fraction

import numpy as np
import matplotlib.pyplot as plt
import chance_steps as ch
# %matplotlib inline

print(len(ch.UNITS), "units in the lesson:", ", ".join(ch.UNITS))


def show_unit(name):
    """Print one of the lesson's snippets and, under it, exactly what it prints when run."""
    print("--- the lesson's snippet", repr(name))
    print(ch.EXAMPLES[name])
    print("--- what it prints")
    print(ch.run_unit(name), end="")


# %% [markdown]
# **What to notice.** Each name is one small program from the lesson. `show_unit("two-dice")` shows the program and its output; the cells below rebuild each idea with values you can change.

# %% [markdown]
# ## 4A.1 and 4A.2 An experiment, its outcomes, and counting two dice
#
# An **experiment** is something you do whose result you cannot know beforehand (toss a coin, roll a die). An **outcome** is one possible result. The first job is always to **list every outcome**. For two dice, an outcome is an ordered pair `(first, second)`; two nested loops list them all. Throughout these dice examples, assume fair, independent results: each face has equal probability, and knowing one result does not change the chances for the other. Fairness alone does not imply independence.
#
# **Say it aloud:** `(3, 5)` is "first die three, second die five". It is a different outcome from `(5, 3)`.
#
# **Predict first:** how many outcomes do two six-sided dice have? Two `faces`-sided dice in general?

# %%
faces = 6                              # <- edit me: sides per die

outcomes = []
for first in range(1, faces + 1):
    for second in range(1, faces + 1):
        outcomes.append((first, second))
print("first six:", outcomes[:6])
print("last one:", outcomes[-1])
print(f"number of outcomes: {len(outcomes)} = {faces} * {faces}")
if faces == 6:
    print("same list as the lesson's two_dice_outcomes():", outcomes == ch.two_dice_outcomes())

# %% [markdown]
# **What to notice.** The inner loop runs completely for each value of the outer loop, so the count is the product of the two loop lengths. Order matters: `(1, 2)` and `(2, 1)` are both on the list.

# %% [markdown]
# ## 4A.3 and 4A.4 An event is a collection of outcomes; probability is favourable over total
#
# An **event** is any set of outcomes you care about, such as "the sum is 7". When all outcomes are **equally likely**, the probability of the event is the number of outcomes in it divided by the number of all outcomes.
#
# **Say it aloud:** `P(sum is 7)` is "the probability that the sum is seven".
#
# **Predict first:** list by hand the outcomes whose sum is 7. What is the probability?

# %%
keep = lambda o: o[0] + o[1] == 7      # <- edit me: o is (first, second). Try o[0] == o[1], or max(o) <= 2, or o[0] * o[1] > 20
description = "sum is 7"               # <- edit me: words for the title

outcomes = ch.two_dice_outcomes()
favourable = ch.event(outcomes, keep)
p = ch.probability(favourable, outcomes)
print(f"event '{description}': {favourable}")
print(f"favourable: {len(favourable)}   total: {len(outcomes)}   P = {p} ≈ {float(p):.4f}")

grid = np.zeros((6, 6))
for first, second in favourable:
    grid[first - 1, second - 1] = 1
fig, ax = plt.subplots(figsize=(3.8, 3.8))
ax.imshow(grid, cmap="Oranges", vmin=0, vmax=1.6)
for first, second in outcomes:
    ax.text(second - 1, first - 1, f"{first},{second}", ha="center", va="center", fontsize=8)
ax.set(xticks=range(6), xticklabels=range(1, 7), yticks=range(6), yticklabels=range(1, 7),
       xlabel="second die", ylabel="first die", title=f"'{description}': {len(favourable)} of {len(outcomes)} cells")
plt.show()

# %% [markdown]
# **What to notice.** The probability is the shaded share of the grid. "Sum is 7" is a diagonal stripe; try the other suggested events and predict the shape of the shaded region before you run.

# %% [markdown]
# ## 4A.5 and 4A.6 Two rules; "not", "and", "or"; the double-counting mistake
#
# Every probability lies between 0 and 1, and the probabilities of all outcomes add to exactly 1. From counting:
# - `P(not A) = 1 - P(A)`;
# - `P(A or B) = P(A) + P(B) - P(A and B)`. The subtraction removes the outcomes counted twice.
#
# **Say it aloud:** "P of A or B equals P of A plus P of B minus P of A and B."
#
# **Predict first:** A = "first die is 6", B = "second die is 6". Is `P(A or B)` equal to `P(A) + P(B)`?

# %%
in_a = lambda o: o[0] == 6             # <- edit me: event A
in_b = lambda o: o[1] == 6             # <- edit me: event B (try o[0] == 1: then A and B cannot both happen)

outcomes = ch.two_dice_outcomes()
A, B = ch.event(outcomes, in_a), ch.event(outcomes, in_b)
both = ch.event(outcomes, lambda o: in_a(o) and in_b(o))
either = ch.event(outcomes, lambda o: in_a(o) or in_b(o))
pa, pb, pboth, peither = (ch.probability(e, outcomes) for e in (A, B, both, either))
print(f"P(A) = {pa}   P(B) = {pb}   P(not A) = 1 - P(A) = {1 - pa}")
print(f"P(A and B) = {pboth}   outcomes in both: {both}")
print(f"P(A or B), counted directly: {peither}")
print(f"wrong: P(A) + P(B) = {pa + pb}")
print(f"right: P(A) + P(B) - P(A and B) = {pa + pb - pboth}")

# %% [markdown]
# **What to notice.** Adding the two probabilities counts the outcomes in both events twice. When the events cannot happen together, `P(A and B)` is 0 and plain addition is correct.

# %% [markdown]
# ## 4A.7, 4A.8 and the Do block: simulation, seeds, and how fast frequency approaches probability
#
# Instead of counting, **simulate**: let the computer roll the dice many times and count how often the event happens. The **relative frequency** (hits divided by trials) wanders toward the probability as the number of trials grows. A **seed** fixes the stream of "random" numbers, so the same seed gives exactly the same rolls and the experiment can be repeated.
#
# **Say it aloud:** "relative frequency equals hits over trials."
#
# **Predict first:** with 100 times as many rolls, by what factor does the typical error shrink: 100, 10, or not at all?

# %%
seeds = [0, 1, 2]                      # <- edit me: one curve per seed
max_rolls = 20000                      # <- edit me
target = 7                             # <- edit me: the sum that counts as a hit

exact = float(ch.sum_distribution()[target])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
checkpoints = np.arange(1, max_rolls + 1)
for seed in seeds:
    rng = random.Random(seed)
    hits = np.cumsum([rng.randint(1, 6) + rng.randint(1, 6) == target for _ in range(max_rolls)])
    freq = hits / checkpoints
    ax[0].plot(checkpoints[9:], freq[9:], lw=1, label=f"seed {seed}")
    ax[1].loglog(checkpoints[9:], np.abs(freq[9:] - exact) + 1e-6, lw=0.8)
    peek = random.Random(seed)             # a second generator with the same seed replays the same stream
    print(f"seed {seed}: first eight single rolls {[peek.randint(1, 6) for _ in range(8)]} | "
          f"frequency after {max_rolls} rolls = {freq[-1]:.4f}, error = {abs(freq[-1] - exact):.4f}")
ax[0].axhline(exact, color="black", ls="--", lw=1, label=f"exact {exact:.4f}")
ax[0].set(xscale="log", xlabel="rolls (log axis)", ylabel="running frequency", title="frequency settles near the probability")
ax[0].legend(fontsize=8)
ax[1].loglog(checkpoints[9:], 0.37 / np.sqrt(checkpoints[9:]), "k--", label="a constant / sqrt(rolls)")
ax[1].set(xlabel="rolls (log axis)", ylabel="|frequency - exact|", title="the error shrinks like 1 / sqrt(rolls)")
ax[1].legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Each seed draws its own wandering path, and re-running the cell redraws exactly the same paths. On each logarithmic axis, equal distances mean equal multiplication factors: 10 to 100 is the same distance as 100 to 1 000. A finite frequency can equal the exact probability. The error does not fall steadily; it jitters, and its general size follows the dashed square-root line: 100 times the rolls buys about 10 times less error. The lesson's experiment measures this with five seeds.

# %%
experiment_seeds = [0, 1, 2, 3, 4]     # <- edit me (try [5, 6, 7, 8, 9])

table = ch.experiment(experiment_seeds)
print(table[table.index("trials  mean_abs_error"):])
summary = [line.split() for line in table.split("\n\n")[1].strip().splitlines()[1:]]
mean_error = {int(row[0]): float(row[1]) for row in summary}
print(f"shrink factor from 1000 to 100000 rolls: {mean_error[1000]:.5f} / {mean_error[100000]:.5f} ≈ {mean_error[1000] / mean_error[100000]:.1f}"
      f"   (H1 predicts 100, H2 predicts 10)")

# %% [markdown]
# **What to notice.** The measured factor is nowhere near 100. With only five seeds it is a rough estimate of "about ten", and a single unlucky seed can pull it around; change the seeds and watch it move. That spread is itself the lesson: report it, do not hide it.

# %% [markdown]
# ## 4A.9 and 4A.10 Conditional probability from a count table; independence
#
# `P(A | B)`, the probability of A **given** B, means: look only at the cases where B happened, and ask what share of *those* also have A. For equally likely elementary outcomes, it is the count in both A and B divided by the positive count in B. Here choose a student uniformly from the table. In general, use `P(A and B) / P(B)`, provided `P(B) > 0`; a zero denominator is undefined. A and B are **independent** when knowing B does not change the probability of A: `P(A | B) = P(A)` for `P(B) > 0`. The equivalent rule `P(A and B) = P(A) * P(B)` also applies to zero-probability events.
#
# **Say it aloud:** `P(passed | studied)` is "the probability of passed, given studied".
#
# **Predict first:** from the four counts below, compute `P(passed | studied)` and `P(studied | passed)`. Are they equal?

# %%
studied_passed, studied_failed = 40, 10      # <- edit me
skipped_passed, skipped_failed = 20, 30      # <- edit me

studied = studied_passed + studied_failed
skipped = skipped_passed + skipped_failed
passed = studied_passed + skipped_passed
everyone = studied + skipped
print(f"{'':>10}{'passed':>8}{'failed':>8}{'total':>8}")
print(f"{'studied':>10}{studied_passed:>8}{studied_failed:>8}{studied:>8}")
print(f"{'skipped':>10}{skipped_passed:>8}{skipped_failed:>8}{skipped:>8}")
print(f"{'total':>10}{passed:>8}{everyone - passed:>8}{everyone:>8}")
print(f"P(passed)           = {passed}/{everyone} = {Fraction(passed, everyone)}")
print(f"P(passed | studied) = {studied_passed}/{studied} = {Fraction(studied_passed, studied)}   <- divide by the 'studied' row total")
print(f"P(passed | skipped) = {skipped_passed}/{skipped} = {Fraction(skipped_passed, skipped)}")
print(f"P(studied | passed) = {studied_passed}/{passed} = {Fraction(studied_passed, passed)}   <- divide by the 'passed' column total")
print("independent (P(passed | studied) == P(passed))?", Fraction(studied_passed, studied) == Fraction(passed, everyone))

# %% [markdown]
# **What to notice.** `P(A | B)` and `P(B | A)` divide the same cell by *different* totals, so they are different numbers. Make the two rows proportional (for example 40, 10 and 20, 5) and the table becomes independent: studying then tells you nothing about passing.

# %% [markdown]
# ## 4A.11 Bayes' rule by counting 10 000 people
#
# A test for a rare condition is positive for most people who have it, and also (wrongly) for a few healthy people. Among those who test positive, what share really has the condition? Do not use a formula: **count people**.
#
# **Say it aloud:** "the probability of the condition given a positive test" is not "the probability of a positive test given the condition".
#
# **Predict first:** 1% have the condition; the test catches 90% of them; 5% of healthy people test positive. If your test is positive, how likely is it that you have the condition: about 90%, about 50%, or about 15%?

# %%
people = 10000                               # <- edit me: keep every count whole
prevalence = Fraction(1, 100)                # <- edit me: share who have the condition
sensitivity = Fraction(90, 100)              # <- edit me: share of those who test positive
false_positive_rate = Fraction(5, 100)       # <- edit me: share of healthy people who test positive

cells = ch.bayes_by_counting(people, prevalence, sensitivity, false_positive_rate)
print(f"have the condition: {cells['have']}   healthy: {cells['healthy']}")
print(f"positive tests: {cells['true_positive']} (true) + {cells['false_positive']} (false) = {cells['positive']}")
answer = cells["p_condition_given_positive"]
print(f"P(condition | positive) = {cells['true_positive']}/{cells['positive']} = {answer} ≈ {float(answer):.4f}")
print(f"P(positive | condition) = {cells['p_positive_given_condition']} = {float(cells['p_positive_given_condition']):.4f}")
formula = sensitivity * prevalence / (sensitivity * prevalence + false_positive_rate * (1 - prevalence))
print("Bayes' formula gives the same:", formula)

fig, ax = plt.subplots(figsize=(7, 1.6))
ax.barh([0], [cells["true_positive"]], color="#c2541b", label="positive and have it")
ax.barh([0], [cells["false_positive"]], left=[cells["true_positive"]], color="#f0b98a", label="positive but healthy")
ax.set(yticks=[], xlabel="people with a positive test"); ax.legend(fontsize=8, ncol=2, loc="upper right"); plt.show()

# %% [markdown]
# **What to notice.** Healthy people are so numerous that even a small share of them outnumbers the true positives. The bar shows it at once. Raise `prevalence` to 30/100 and the answer changes completely: the same test means something different in a different population.

# %% [markdown]
# ## 4A.12 and 4A.13 A probability distribution is a table that sums to 1; unequal probabilities
#
# A **distribution** lists every outcome with its probability, and the probabilities add to 1. The sum of two dice is the first example with **unequal** probabilities. `random.choices(items, weights=..., k=...)` draws from any such table.
#
# **Say it aloud:** "the distribution of the sum of two dice."
#
# **Predict first:** which sum is the most likely? How likely is a sum of 2?

# %%
seed, draws = 0, 20000                 # <- edit me: a simulation to lay over the exact table

dist = ch.sum_distribution()
for s, p in dist.items():
    print(f"sum {s:>2}: P = {str(p):>5} ≈ {float(p):.4f}  {'#' * int(p * 36)}")
print("table total:", sum(dist.values()))
rng = random.Random(seed)
sample = rng.choices(list(dist), weights=[float(p) for p in dist.values()], k=draws)
fig, ax = plt.subplots(figsize=(6.4, 3))
ax.bar(list(dist), [float(p) for p in dist.values()], color="#bbbbbb", label="exact probability")
ax.plot(list(dist), [sample.count(s) / draws for s in dist], "o", color="#c2541b", label=f"frequency in {draws} draws")
ax.set(xlabel="sum of two dice", xticks=list(dist)); ax.legend(fontsize=8); plt.show()

# %% [markdown]
# **What to notice.** The table rises to a peak in the middle and falls again, because there are more ways to make a middle sum. The simulated dots sit close to the bars without matching them exactly.

# %% [markdown]
# ## 4A.14 and 4A.15 Expected value, variance and standard deviation
#
# The **expected value** is the long-run average: each value times its probability, added up. The **variance** is the average *squared* distance from the expected value; its square root, the **standard deviation**, is a typical distance in the original units.
#
# **Say it aloud:** `E[X]` is "the expected value of X". "Sigma" is the standard deviation; "sigma squared" is the variance.
#
# **Predict first:** what is the expected value of one roll of a fair die? Can you ever roll that value?

# %%
values = [1, 2, 3, 4, 5, 6]                    # <- edit me
probs = [Fraction(1, 6)] * 6                   # <- edit me: must sum to 1 (try a loaded die: 1/10 five times, then 1/2)
seed = 0                                       # <- edit me

mean = ch.expected_value(values, probs)
for v, p in zip(values, probs):
    print(f"value {v}: probability {p}, value * probability = {v * p}, distance from mean {v - mean}, squared {(v - mean) ** 2}")
var = ch.variance(values, probs)
print(f"expected value = {mean} ≈ {float(mean):.4f}")
print(f"variance = {var} ≈ {float(var):.4f}   standard deviation ≈ {math.sqrt(var):.4f}")
rng = random.Random(seed)
for n in (10, 1000, 100000):
    rolls = rng.choices(values, weights=[float(p) for p in probs], k=n)
    print(f"average of {n:>6} simulated rolls: {sum(rolls) / n:.4f}")

# %% [markdown]
# **What to notice.** The expected value need not be a value you can actually get; it is where the long-run average settles. The standard deviation says how far a single roll typically lands from it.

# %% [markdown]
# ## 4A.16, 4A.17 and 4A.18 exp, softmax and temperature
#
# A model produces one **score** per option; scores can be any numbers, negative included. **Softmax** turns them into probabilities in three steps: (1) apply `exp` to each score, which makes it positive; (2) add them up; (3) divide each by the total, which makes them sum to 1. Dividing the scores by a **temperature** `T` first changes how peaked the result is.
#
# **Say it aloud:** "softmax of the scores"; `exp(s)` is "e to the s"; "scores over T".
#
# **Predict first:** for scores 2.0, 1.0 and 0.1, which option gets the highest probability, and is it more or less than one half? What happens to the three probabilities as `T` becomes very large?

# %%
scores = [2.0, 1.0, 0.1]               # <- edit me
T = 1.0                                # <- edit me: temperature for the step-by-step print

exps = [math.exp(s / T) for s in scores]
for s, e in zip(scores, exps):
    print(f"step 1: exp({s} / {T}) ≈ {e:.4f}")
print(f"step 2: sum ≈ {sum(exps):.4f}")
for e in exps:
    print(f"step 3: {e:.4f} / {sum(exps):.4f} ≈ {e / sum(exps):.4f}")
print("lesson's softmax():", [round(p, 4) for p in ch.softmax(scores, T)], "  adds to", round(sum(ch.softmax(scores, T)), 12))

temperatures = [0.25, 0.5, 1.0, 2.0, 10.0]     # <- edit me
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.3))
width = 0.8 / len(scores)
for k, s in enumerate(scores):
    ax[0].bar([i + k * width for i in range(len(temperatures))], [ch.softmax(scores, t)[k] for t in temperatures], width, label=f"score {s}")
ax[0].set_xticks([i + width * (len(scores) - 1) / 2 for i in range(len(temperatures))], [f"T = {t}" for t in temperatures])
ax[0].set(ylim=(0, 1), ylabel="probability", title="low T sharpens, high T flattens"); ax[0].legend(fontsize=8)
ts = np.logspace(-1, 2, 100)
for k, s in enumerate(scores):
    ax[1].semilogx(ts, [ch.softmax(scores, t)[k] for t in ts], label=f"score {s}")
ax[1].axhline(1 / len(scores), color="black", ls=":", lw=0.8)
ax[1].set(xlabel="temperature T (log axis)", title="every probability tends to 1 / (number of options)")
plt.tight_layout(); plt.show()
for t in temperatures:
    print(f"T = {t:>5}: " + "".join(f"{p:8.4f}" for p in ch.softmax(scores, t)))

# %% [markdown]
# **What to notice.** Softmax keeps the order of the scores and exaggerates or flattens the gaps. The score gaps relative to positive `T` matter. As `T` approaches zero, a unique highest score approaches probability 1; tied highest scores share the limiting probability equally. Equal scores stay equally probable for every positive `T`. Probabilities approach uniform as `T` grows without limit; a finite `T` must be large relative to the gaps. Positive temperature keeps the score order. These statements describe exact mathematics; stored probabilities can round to zero.

# %% [markdown]
# ## 4A.19 Sampling the next word
#
# A language model's output for the next word is a distribution over its vocabulary. To generate text you either take the most likely word (**greedy**) or **sample** one according to the probabilities.
#
# **Say it aloud:** "sample a word from the distribution."
#
# **Predict first:** in 10 000 samples, about how many times will a word with probability 0.25 appear? Will greedy choice ever produce it?

# %%
vocab = ["the", "cat", "sat", "on", "mat"]     # <- edit me
probs = [0.40, 0.25, 0.15, 0.12, 0.08]         # <- edit me: must sum to 1
seed, n_draws = 0, 10000                       # <- edit me

ch.check_distribution(probs)
rng = random.Random(seed)
print("five samples:", rng.choices(vocab, weights=probs, k=5))
samples = rng.choices(vocab, weights=probs, k=n_draws)
for word, p in zip(vocab, probs):
    print(f"{word:>5}: p = {p:.2f}   count {samples.count(word):>5}   frequency {samples.count(word) / n_draws:.4f}")
print("greedy choice (always the same):", vocab[probs.index(max(probs))])

# %% [markdown]
# **What to notice.** Sampling uses the whole distribution, so less likely words appear in proportion to their probability. Greedy choice ignores everything except the top entry and gives the same word every time.

# %% [markdown]
# ## 4A.20, 4A.21 and 4A.22 Logarithms, bits and nats, and surprise
#
# `log2(x)` counts **doublings**: how many times you double 1 to reach `x`. The **surprise** of an outcome with probability `p` is `log2(1/p)` bits: an outcome with probability one half carries 1 bit, one quarter carries 2 bits, and a certain outcome carries 0. With the natural logarithm the unit is the **nat**; `bits = nats / ln 2`.
#
# **Say it aloud:** "log base two of one over p"; "the surprise is three bits".
#
# **Predict first:** how many bits of surprise for `p = 1/8`? For two fair coins both landing heads?

# %%
ps = [1, 0.5, 0.25, 0.125, 0.01]       # <- edit me

for p in ps:
    bits = ch.surprise_bits(p)
    nats = math.log(1 / p)
    print(f"p = {p:<6} surprise = log2(1/p) ≈ {bits:.4f} bits ≈ {nats:.4f} nats   (nats / ln 2 = {ch.nats_to_bits(nats):.4f})")
print(f"independent outcomes: surprises add. Two fair coins both heads: p = {0.5 * 0.5}, "
      f"{ch.surprise_bits(0.5 * 0.5)} bits = {ch.surprise_bits(0.5)} + {ch.surprise_bits(0.5)}")
grid = np.linspace(0.005, 1, 300)
fig, ax = plt.subplots(figsize=(5.6, 3.2))
ax.plot(grid, np.log2(1 / grid))
ax.plot([p for p in ps], [ch.surprise_bits(p) for p in ps], "o", color="#c2541b")
ax.set(xlabel="probability p", ylabel="surprise (bits)", title="rare outcomes are surprising"); ax.grid(True, lw=0.3); plt.show()

# %% [markdown]
# **What to notice.** Halving the probability adds exactly one bit. Multiplying probabilities (independent events) *adds* surprises: that is the logarithm turning products into sums.

# %% [markdown]
# ## 4A.23 and 4A.24 Entropy and cross-entropy
#
# **Entropy** `H(p)` is the *average* surprise when outcomes really follow the distribution `p`: each outcome's surprise, weighted by how often it happens. **Cross-entropy** `H(p, q)` is the average surprise when outcomes follow `p` but you **believe** `q`: the surprise is computed from `q`, the weighting from `p`. It is never smaller than the entropy; the extra is the price of a wrong belief.
#
# **Say it aloud:** "H of p" is the entropy of p. "H of p comma q" is the cross-entropy of p and q.
#
# **Predict first:** for the `p` below, compute the entropy by hand. Then predict: is the cross-entropy with `q` larger, smaller or the same?

# %%
p = [0.5, 0.25, 0.25]                  # <- edit me: how the world really behaves (sums to 1)
q = [0.25, 0.25, 0.5]                  # <- edit me: what you believe (sums to 1; set q = p to see the extra vanish)

for pi, qi in zip(p, q):
    print(f"world {pi}, belief {qi}: own surprise {ch.surprise_bits(pi):.4f} bits (weighted {pi * ch.surprise_bits(pi):.4f}); "
          f"surprise under the belief {ch.surprise_bits(qi):.4f} bits (weighted {pi * ch.surprise_bits(qi):.4f})")
H, CE = ch.entropy_bits(p), ch.cross_entropy_bits(p, q)
uniform = [1 / len(p)] * len(p)
print(f"entropy H(p) = {H:.4f} bits   cross-entropy H(p, q) = {CE:.4f} bits   extra cost of the wrong belief = {CE - H:.4f} bits")
print(f"entropy of the uniform distribution over {len(p)} outcomes: log2({len(p)}) ≈ {ch.entropy_bits(uniform):.4f} bits")

# %% [markdown]
# **What to notice.** Entropy is largest for the uniform distribution, where nothing is predictable. The extra cost is zero only when the belief equals the world. The picture below makes that visible for a two-outcome world.

# %%
p_true = 0.7                           # <- edit me: the true probability of outcome 1 (the other outcome gets 1 - p_true)

beliefs = np.linspace(0.01, 0.99, 197)
ce_curve = [ch.cross_entropy_bits([p_true, 1 - p_true], [b, 1 - b]) for b in beliefs]
h_true = ch.entropy_bits([p_true, 1 - p_true])
best = beliefs[int(np.argmin(ce_curve))]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.3))
ax[0].plot(beliefs, ce_curve, label="cross-entropy H(p, q)")
ax[0].axhline(h_true, color="#c2541b", ls="--", label=f"entropy H(p) = {h_true:.4f}")
ax[0].axvline(p_true, color="#999999", ls=":")
ax[0].set(xlabel="belief q for outcome 1", ylabel="bits", title="lowest exactly where the belief equals the truth"); ax[0].legend(fontsize=8)
coins = np.linspace(0.001, 0.999, 300)
ax[1].plot(coins, [ch.entropy_bits([c, 1 - c]) for c in coins])
ax[1].set(xlabel="probability of heads", ylabel="entropy (bits)", title="entropy of a coin: most uncertain when fair")
plt.tight_layout(); plt.show()
print(f"the cross-entropy curve is lowest at belief {best:.2f} (true value {p_true}); there it equals {min(ce_curve):.4f} bits")

# %% [markdown]
# **What to notice.** The curve touches the dashed entropy line at one point only: the truth. Anywhere else you pay extra, and the price climbs steeply as the belief approaches 0 or 1 on the wrong side. Training a model is sliding down this curve.

# %% [markdown]
# ## 4A.25, 4A.26 and 4A.27 One example checked against PyTorch; the training loss; perplexity
#
# A **one-hot target** records one observation: it puts 1 on the observed answer and 0 elsewhere. It does not say other continuations of that context are impossible. The loss collapses to a single term, `-ln(probability the model gave the observed answer)`, in nats. **Perplexity** is `exp(average loss)`: it compares this loss with uniform guesses containing each correct answer. It does not measure the uncertainty in the model's own distribution; a confident wrong model can have perplexity above its vocabulary size.
#
# **Say it aloud:** "the loss is minus log of the probability of the correct answer." "Perplexity is e to the loss."
#
# **Predict first:** if the model gives the correct answer probability 0.5, what is the perplexity? What loss does a model have that spreads its belief evenly over 5 options?

# %%
scores = [2.0, 1.0, 0.1]               # <- edit me: the model's scores (logits)
target = 0                             # <- edit me: the index of the correct answer

probs = ch.softmax(scores)
loss = -math.log(probs[target])
print(f"softmax: {[round(p, 6) for p in probs]}")
print(f"by hand: p(correct) = {probs[target]:.6f}   loss = -ln(p) ≈ {loss:.6f} nats ≈ {ch.nats_to_bits(loss):.6f} bits   perplexity = {ch.perplexity(loss):.4f}")
one_hot = [1.0 if i == target else 0.0 for i in range(len(scores))]
print(f"same thing as cross-entropy with a one-hot target {one_hot}: {ch.cross_entropy_bits(one_hot, probs):.6f} bits")
try:
    import torch
    import torch.nn.functional as F
    torch_loss = F.cross_entropy(torch.tensor([scores]), torch.tensor([target])).item()
    print(f"torch.nn.functional.cross_entropy: {torch_loss:.6f} nats   agrees with the hand value: {math.isclose(torch_loss, loss, rel_tol=1e-5)}")
except ImportError:
    print("PyTorch is not installed here, so the cross-check was skipped; the hand calculation above stands on its own")

# %%
p_correct_values = [0.9, 0.5, 0.1, 0.01]       # <- edit me
vocabulary_size = 5                            # <- edit me

for pc in p_correct_values:
    loss = -math.log(pc)
    print(f"p(correct) = {pc:<5} loss = {loss:.4f} nats ≈ {ch.nats_to_bits(loss):.4f} bits   perplexity = {ch.perplexity(loss):.4f}")
uniform_loss = -math.log(1 / vocabulary_size)
print(f"uniform over {vocabulary_size}: loss = ln({vocabulary_size}) ≈ {uniform_loss:.4f}   perplexity = {ch.perplexity(uniform_loss):.4f}")
token_probs = [0.5, 0.25, 0.125]               # <- edit me: p(correct) from a separate distribution at each text position; these entries need not sum to 1
average = sum(-math.log(pt) for pt in token_probs) / len(token_probs)
print(f"{len(token_probs)} tokens with p(correct) {token_probs}: average loss {average:.4f}, perplexity {ch.perplexity(average):.4f}")

# %% [markdown]
# **What to notice.** Perplexity undoes the logarithm: a model that always gives the right answer probability `1/k` has perplexity `k`. A uniform model over `V` words has loss `ln V`; use it as a baseline. An untrained model need not be uniform. The three `token_probs` belong to three prediction positions, not one distribution over three words.

# %% [markdown]
# ## 4A.28, 4A.29 and 4A.30 Three pitfalls: tables that do not sum to 1, the log of zero, float sums
#
# - A table whose entries do not add to 1 is not a distribution; check before using it.
# - `log(0)` does not exist. A belief of exactly 0 for something that happens gives an **infinite** loss.
# - Float sums such as `0.1 + 0.2` are not exactly what you expect; compare with `math.isclose`, never with `==`.
#
# **Predict first:** which of the three tables below is accepted? What is the cross-entropy when the belief gives probability 0 to an outcome that occurs?

# %%
tables = {"good": [0.6, 0.3, 0.1], "sums to 1.1": [0.5, 0.3, 0.3], "negative entry": [1.2, -0.2]}   # <- edit me
for name, table in tables.items():
    try:
        ch.check_distribution(table)
        print(f"{name:<15} {table}: accepted, total {sum(table)!r}")
    except ValueError as err:
        print(f"{name:<15} {table}: ValueError: {err}")
print("belief of 0 for an outcome that happens:", ch.cross_entropy_bits([0.5, 0.5], [1.0, 0.0]), "bits")
eps = 1e-12                            # <- edit me: the floor used to keep the log finite
print(f"clamped loss -ln(max(0, {eps})) ≈ {-math.log(max(0.0, eps)):.4f} nats: large but finite")
print(f"0.1 + 0.2 = {0.1 + 0.2!r}   == 0.3? {0.1 + 0.2 == 0.3}   math.isclose? {math.isclose(0.1 + 0.2, 0.3)}   "
      f"exact fractions: {Fraction(1, 10) + Fraction(2, 10) == Fraction(3, 10)}")

# %% [markdown]
# **What to notice.** The lesson's `check_distribution` uses `math.isclose` for floats, so the good table passes even though its float total may not be exactly 1. An infinite loss is a real answer when the model assigns zero to an observed outcome. Clamping makes a modified loss: below epsilon it is constant, so it gives no gradient to raise the probability, and independently clamped entries need not sum to 1. For training use cross-entropy from finite logits. Its stable log-softmax computes log-probabilities directly, without first storing tiny probabilities that can round to zero.

# %% [markdown]
# ## Try it
#
# For each exercise, **write your prediction first**, then run the answer cell.
#
# ### Try 1: at least one six
# What is the probability that at least one of two dice shows a 6? Find it two ways: by counting, and by "one minus the probability of no six".

# %%
face = 6                               # <- edit me
outcomes = ch.two_dice_outcomes()
at_least_one = ch.event(outcomes, lambda o: face in o)
none = ch.event(outcomes, lambda o: face not in o)
print(f"counted: {ch.probability(at_least_one, outcomes)}   1 - P(none) = 1 - {ch.probability(none, outcomes)} = {1 - ch.probability(none, outcomes)}")

# %% [markdown]
# ### Try 2: a better test, or a commoner condition?
# Starting from the lesson's test, which raises `P(condition | positive)` more: halving the false-positive rate, or doubling the prevalence?

# %%
base = dict(people=100000, prevalence=Fraction(1, 100), sensitivity=Fraction(90, 100), false_positive_rate=Fraction(5, 100))   # <- edit me
variants = {"the lesson's test": base,
            "false-positive rate halved": {**base, "false_positive_rate": base["false_positive_rate"] / 2},
            "prevalence doubled": {**base, "prevalence": base["prevalence"] * 2}}
for name, kwargs in variants.items():
    r = ch.bayes_by_counting(**kwargs)
    print(f"{name:<28} true positives {r['true_positive']:>5}, false positives {r['false_positive']:>5}  ->  P(condition | positive) = {float(r['p_condition_given_positive']):.4f}")

# %% [markdown]
# ### Try 3: which temperature makes the top word a coin flip?
# For scores 2.0, 1.0, 0.1, find the temperature at which the top option has probability one half.

# %%
scores, wanted = [2.0, 1.0, 0.1], 0.5  # <- edit me
low, high = 0.01, 100.0                # the top probability falls as T rises, so bisect on T
for _ in range(60):
    mid = (low + high) / 2
    if ch.softmax(scores, mid)[0] > wanted:
        low = mid
    else:
        high = mid
print(f"T = {mid:.4f} gives {[round(p, 4) for p in ch.softmax(scores, mid)]}")

# %% [markdown]
# ### Try 4: the entropy of a loaded die
# A die shows 6 half the time and the other faces equally often. Is its entropy above or below a fair die's? What does a believer in fairness pay?

# %%
loaded = [0.1, 0.1, 0.1, 0.1, 0.1, 0.5]        # <- edit me
fair = [1 / 6] * 6
print(f"fair die: {ch.entropy_bits(fair):.4f} bits   loaded die: {ch.entropy_bits(loaded):.4f} bits")
print(f"world = loaded, belief = fair: {ch.cross_entropy_bits(loaded, fair):.4f} bits  (extra {ch.cross_entropy_bits(loaded, fair) - ch.entropy_bits(loaded):.4f})")
print(f"world = fair, belief = loaded: {ch.cross_entropy_bits(fair, loaded):.4f} bits  (extra {ch.cross_entropy_bits(fair, loaded) - ch.entropy_bits(fair):.4f})")

# %% [markdown]
# ### Try 5: from a loss to "one in how many"
# A training log shows a loss of 3.2 nats. How many equally likely choices is that? How many bits per token? Is it better than guessing uniformly over 50 000 tokens?

# %%
loss_nats, vocab_size = 3.2, 50000     # <- edit me
print(f"perplexity = exp({loss_nats}) ≈ {ch.perplexity(loss_nats):.2f} effective choices at the same loss;   {ch.nats_to_bits(loss_nats):.4f} bits per token")
print(f"uniform guessing over {vocab_size}: loss ln({vocab_size}) ≈ {math.log(vocab_size):.4f} nats, perplexity {vocab_size}")
print(f"probability given to the correct token, on (geometric) average: {math.exp(-loss_nats):.4f}")

# %% [markdown]
# **Where next.** Return to the lesson's "Act" and "Check yourself" blocks. Then continue with [Math Foundations 4: probability, statistics and information](../tutorial/00_math_foundations_4_probability_statistics_information.md).
