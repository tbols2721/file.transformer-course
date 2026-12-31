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
# # Prereq 051 workbench: sample spaces, events and probability
#
# Companion to [lesson 051](../../prereq/lessons/06_probability/051_sample_spaces_events_and_probability.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the number of coin observations, the weights of a model, the two dice events, the recording rule, the seed and number of trials of each simulation, the stopping probability of the infinite model. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `product` and `combinations` list ordered tuples and subsets. `random` is Python's pseudo-random generator; `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f051.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "from itertools import product" makes the name `product` available.
#
# **Predict first:** the cell prints the names of the figure functions it found. How many figures does the lesson show?

# %%
import importlib.util
import math
import random
import shutil
import tempfile
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f051.py"
spec = importlib.util.spec_from_file_location("f051", script)
f051 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f051)

TMP = Path(tempfile.mkdtemp(prefix="pq051_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print(sorted(name.strip("_") for name in dir(f051) if name.startswith("_") and not name.startswith("__") and name != "_cell" and name != "_dice_axes"))

# %% [markdown]
# **What to notice.** Seven figure functions. `show(f051._dice_events, threshold=10)` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: list a sample space and an event
#
# The cell lists every ordered record of `n` coin observations and keeps the records that contain exactly `k` heads.
#
# **Say it aloud:** "omega is the set of all ordered records; the event is the set of records with exactly k heads; the event occurs when the realized record is a member."
#
# **Predict first:** with `n = 2` and `k = 1`, how many outcomes are there, and which are in the event? Then predict the counts for `n = 3`, `k = 2`.

# %%
n = 2   # <- edit me: number of observations (1 to 10)
k = 1   # <- edit me: number of heads wanted

omega = ["".join(letters) for letters in product("HT", repeat=n)]
event = [outcome for outcome in omega if outcome.count("H") == k]
print("number of outcomes:", len(omega), "= 2 **", n)
print("first outcomes:", omega[:8])
print(f"event 'exactly {k} heads':", event[:8], "size", len(event))
print("P(event) under equal weights on the records:", Fraction(len(event), len(omega)))
show(f051._two_coin_grid)

# %% [markdown]
# **What to notice.** For two observations there are 4 records and the event `{HT, TH}` has probability `1/2`, not `1/3`: the three head counts group 1, 2 and 1 records. The picture is drawn for two observations whatever `n` is. With `n = 3`, `k = 2` you get 8 records and 3 in the event.

# %% [markdown]
# ## Step 2: events are sets, so set operations apply
#
# The cell builds two events on the two-coin space and prints their intersection, union and complement. Then it groups the outcomes by head count and checks that the groups form a partition.
#
# **Say it aloud:** "A and B is the intersection; A or B is the union and includes both; not A is omega without A."
#
# **Predict first:** are "first is heads" and "second is heads" disjoint? Write the three sets before you run.

# %%
space = {a + b for a, b in product("HT", repeat=2)}
first_heads = {w for w in space if w[0] == "H"}
second_heads = {w for w in space if w[1] == "H"}
print("A and B:", sorted(first_heads & second_heads))
print("A or B :", sorted(first_heads | second_heads))
print("not A  :", sorted(space - first_heads))
print("disjoint:", first_heads.isdisjoint(second_heads))

cells = {}
for w in sorted(space):
    cells.setdefault(w.count("H"), set()).add(w)
print("cells by head count:", {heads: sorted(cell) for heads, cell in cells.items()})
print("cover omega:", set().union(*cells.values()) == space, " no outcome twice:", sum(len(c) for c in cells.values()) == len(space))

# %% [markdown]
# **What to notice.** The two events share `HH`, so they are not disjoint. The three cells cover the space and their sizes add to 4, so no outcome is in two cells: a partition. `sorted(...)` is used before every print because a set has no order of its own. Two pieces of Python that the lesson's snippet avoids: `cells.setdefault(key, set())` returns the set stored under `key`, first storing an empty one if the key is new; `set().union(*cells.values())` is the union of all the cells at once.

# %% [markdown]
# ## Step 3: a finite probability model and the probability of an event
#
# The cell checks the two conditions on the weights (none negative, total one) and adds the weights of an event's members. It then draws the unit bar.
#
# **Say it aloud:** "capital P of A is the sum of little p of omega over the outcomes omega in A."
#
# **Predict first:** with weights 1/2, 1/3, 1/6, what is P(red or blue)? If you change blue to 1/4, what will the check say?

# %%
weights = {"red": Fraction(1, 2), "green": Fraction(1, 3), "blue": Fraction(1, 6)}   # <- edit me
chosen = ["red", "blue"]                                                              # <- edit me: the event

total = sum(weights.values())
valid = all(w >= 0 for w in weights.values()) and total == 1
print("total weight:", total, " valid model:", valid)
if valid:
    print("P(" + " or ".join(chosen) + ") =", sum(weights[name] for name in chosen))
    print("by the complement:", 1 - sum(w for name, w in weights.items() if name not in chosen))
    show(f051._weight_bar, weights=tuple((name, w.numerator, w.denominator) for name, w in weights.items()),
         event=tuple(chosen))
else:
    print("not a probability model: no event probability is reported")

# %% [markdown]
# **What to notice.** The event's probability is the hatched length of the bar, `1/2 + 1/6 = 2/3`, and the complement route gives the same value. If the weights do not add to one, the cell refuses to report a probability.

# %% [markdown]
# ## Step 4: exact fractions against floats
#
# The cell adds ten weights of one tenth two ways: as floats, one at a time, and as exact fractions.
#
# **Say it aloud:** "a float stores the nearest binary fraction, so ten floats of 0.1 need not add to exactly one."
#
# **Predict first:** will `running == 1` be `True` or `False`?

# %%
parts = 10   # <- edit me: try 3, 6, 10
running = 0.0
exact = Fraction(0)
for step in range(parts):
    running = running + 1 / parts
    exact = exact + Fraction(1, parts)
print("float total:", running, " equals 1:", running == 1, " isclose:", math.isclose(running, 1.0))
print("exact total:", exact, " equals 1:", exact == 1)

# %% [markdown]
# **What to notice.** With 10 parts the float total is `0.9999999999999999` and the `==` test fails, although the model is valid. `math.isclose` passes. The exact total is `1`. Test floats with a tolerance; use `Fraction` when the weights are exact ratios.

# %% [markdown]
# ## Step 5: the axioms, checked on every event
#
# The cell lists all subsets of the outcomes and tests nonnegativity, total one, and additivity on every disjoint pair.
#
# **Say it aloud:** "for disjoint events, the probability of the union is the sum of the probabilities."
#
# **Predict first:** three outcomes give how many events? How many ordered pairs of disjoint events?

# %%
names = sorted(weights)
events = [frozenset(c) for size in range(len(names) + 1) for c in combinations(names, size)]


def P(event):
    return sum((weights[name] for name in event), Fraction(0))


disjoint_pairs = [(a, b) for a in events for b in events if not (a & b)]
print("events:", len(events), " disjoint ordered pairs:", len(disjoint_pairs))
print("axiom 1:", all(P(a) >= 0 for a in events))
print("axiom 2:", P(frozenset(names)) == 1)
print("additivity on disjoint pairs:", all(P(a | b) == P(a) + P(b) for a, b in disjoint_pairs))
print("P(empty) =", P(frozenset()))

# %% [markdown]
# **What to notice.** 8 events and 27 disjoint pairs for three outcomes (each outcome is in the first event, the second, or neither: `3 × 3 × 3`). Every check is `True`. Go back to Step 3, change the weights to another valid model, and run this again: the axioms still hold. They do not choose the weights.

# %% [markdown]
# ## Step 6: complement, monotonicity and difference on the dice grid
#
# The cell builds the 36 ordered pairs and three events, then tests the complement rule, the subset relation and the two difference rules.
#
# **Say it aloud:** "If A is a subset of B, P of B without A equals P of B minus P of A. More generally, that subtraction works exactly when the part of A outside B has zero weight; subtracting the intersection always works."
#
# **Predict first:** is "at least one six" a subset of "sum at least 10"? Which event must be contained in which for the shortcut `P(B) - P(C)`?

# %%
dice = {(i, j) for i in range(1, 7) for j in range(1, 7)}


def Pd(event):
    return Fraction(len(event), len(dice))


A = {w for w in dice if sum(w) >= 11}
B = {w for w in dice if sum(w) >= 10}
C = {w for w in dice if 6 in w}
print("P(not B) =", Pd(dice - B), " 1 - P(B) =", 1 - Pd(B))
print("A subset of B:", A <= B, " P(B - A) =", Pd(B - A), " P(B) - P(A) =", Pd(B) - Pd(A))
print("C subset of B:", C <= B, " P(B - C) =", Pd(B - C), " P(B) - P(C) =", Pd(B) - Pd(C), " P(B) - P(B & C) =", Pd(B) - Pd(B & C))
show(f051._set_rules)

# %% [markdown]
# **What to notice.** With a subset, plain subtraction works (`1/12` both ways). Here C has positive weight outside B: `(1,6)` is in C but not in B. Thus `P(B) - P(C)` is `-5/36`, which is not a probability; subtracting the intersection gives the true `1/36`. The right panel shows the single cell `(5,5)` left in B without C. For a model with zero weights, a subset is sufficient but not necessary: with red weight `1/5`, green weight 0, and blue weight `4/5`, subtracting `P({red, green})` from `P({red})` still gives the correct difference probability 0.

# %% [markdown]
# ## Step 7: the overlap correction
#
# The cell counts the three disjoint pieces of a union and compares the direct count with the formula. You can move the threshold of the second event.
#
# **Say it aloud:** "P of A or B equals P of A plus P of B minus P of A and B; the sum counts the overlap twice."
#
# **Predict first:** with a threshold of 10, how many pairs are in both events? In the union?

# %%
threshold = 10   # <- edit me: 2 to 12

A = {w for w in dice if 6 in w}
B = {w for w in dice if sum(w) >= threshold}
print("A only", len(A - B), " both", len(A & B), " B only", len(B - A))
print("union counted directly:", len(A | B), " by the formula:", len(A) + len(B) - len(A & B))
print("P(A or B) =", Pd(A | B), " union bound:", Pd(A) + Pd(B))
low = max(Fraction(0), Pd(A) + Pd(B) - 1)
high = min(Pd(A), Pd(B))
print("overlap bounds:", low, "<=", Pd(A & B), "<=", high, " holds:", low <= Pd(A & B) <= high)
show(f051._dice_events, threshold=threshold)

# %% [markdown]
# **What to notice.** For the threshold 10: pieces 6, 5 and 1, union 12 both ways, probability `1/3`, union bound `17/36`. The overlap `5/36` lies inside its bounds. Try threshold 12 (B is the single pair `(6,6)`, inside A) and threshold 2 (B is everything).

# %% [markdown]
# ## Step 8: grouping outcomes by a recording rule
#
# The cell sends each ordered pair to a recorded value and adds the weights of each group. You choose the rule.
#
# **Say it aloud:** "the probability of a recorded value z is the total weight of the outcomes that are recorded as z."
#
# **Predict first:** for the sum, which value has the largest group and how large is it? For the maximum of the two faces, how many pairs have maximum 4?

# %%
def record(pair):
    return pair[0] + pair[1]   # <- edit me: try max(pair), abs(pair[0] - pair[1]), pair[0] * pair[1]


groups = {}
for pair in sorted(dice):
    groups[record(pair)] = groups.get(record(pair), Fraction(0)) + Fraction(1, 36)
for value in sorted(groups):
    print(f"value {value:>2}: probability {str(groups[value]):>5}  {'#' * int(groups[value] * 36)}")
print("total:", sum(groups.values()), " values:", len(groups), " equal weights would be:", Fraction(1, len(groups)))
show(f051._dice_sums, highlight=7)

# %% [markdown]
# **What to notice.** Equal weights on 36 pairs become unequal weights on 11 sums: `1/36` up to `1/6` and down again. No sum has the weight `1/11`. With `max(pair)` the groups have 1, 3, 5, 7, 9 and 11 pairs. The picture is drawn for the sum.

# %% [markdown]
# ## Step 9: check an exact answer by simulation (plain Python)
#
# The cell rolls two dice many times with a fixed seed, counts how often the sum equals a target, and compares the frequency with the exact probability, using the yardstick `sqrt(p(1-p)/N)`.
#
# **Say it aloud:** "the frequency is the count of hits over the number of trials; its typical distance from p is the square root of the whole fraction: p times one minus p, all divided by N."
#
# **Predict first:** with 36000 trials and a target of 7, about how many hits do you expect, and how large is one yardstick in hits?

# %%
seed = 20261208   # <- edit me
trials = 36000    # <- edit me
target = 7        # <- edit me: 2 to 12

rng = random.Random(seed)
hits = sum(1 for trial in range(trials) if rng.randint(1, 6) + rng.randint(1, 6) == target)
exact = Fraction(sum(1 for w in dice if sum(w) == target), 36)
p = float(exact)
yardstick = math.sqrt(p * (1 - p) / trials)
print("hits:", hits, "of", trials, " frequency:", round(hits / trials, 5), " exact:", exact, "=", round(p, 5))
scaled_error = round((hits / trials - p) / yardstick, 2) if yardstick else "undefined (zero yardstick)"
print("error:", round(hits / trials - p, 5), " yardstick:", round(yardstick, 5), " error in yardsticks:", scaled_error)

# %% [markdown]
# **What to notice.** 5948 hits where exactly one sixth would be 6000; the error is `-0.74` yardsticks, an ordinary miss. Change the seed: the frequency changes, and the error in yardsticks stays mostly between -2 and 2. Change `trials` to 360: the yardstick becomes ten times larger. Use a positive number of trials. Set `target = 1` to test an impossible sum: p and the yardstick are 0. The cell reports the error directly and leaves the ratio undefined. At `p = 1` the yardstick is also 0; under either boundary model the frequency equals p with probability one.

# %% [markdown]
# ## Step 10: the same simulation in NumPy
#
# The cell draws all the rolls in one array and counts with array operations.
#
# **Say it aloud:** "rolls has shape trials by two; summing along axis one gives one total per row; the mean of a true-false array is the frequency of true."
#
# **Predict first:** `rng.integers(1, 7, ...)`: is 7 a possible face?

# %%
np_rng = np.random.default_rng(seed)
rolls = np_rng.integers(1, 7, size=(trials, 2))
totals = rolls.sum(axis=1)
frequency = float((totals == target).mean())
print("shape:", rolls.shape, " smallest face:", int(rolls.min()), " largest face:", int(rolls.max()))
scaled_error = round((frequency - p) / yardstick, 2) if yardstick else "undefined (zero yardstick)"
print("frequency:", round(frequency, 5), " error in yardsticks:", scaled_error)

# %% [markdown]
# **What to notice.** The largest face is 6: NumPy's upper end is excluded, while `random.randint(1, 6)` includes its upper end. The frequency differs from Step 9 because NumPy's generator is a different algorithm; it is a different record, and it is also within two yardsticks.

# %% [markdown]
# ## Step 11: an infinite sample space with unequal weights
#
# A generator stops at each step with a fixed probability `q` with `0 < q < 1`, whatever came before. Length `n` counts the stopping draw (EOS), so `n >= 1`. It needs `n - 1` continuations and one stop, giving weight `q * (1 - q) ** (n - 1)`. If length counts only tokens before EOS, use `m = n - 1` with `m >= 0` and weight `q * (1 - q) ** m`. The chance of continuing past N draws is `(1 - q) ** N`, which tends to zero, so the finite completed sequences have total weight one. An EOS token alone would not guarantee this; the lesson shows a generator that continues forever with probability `1/2`. With `q = 1/2` these are the lesson's weights `1/2, 1/4, 1/8, ...`. The cell prints partial sums and the probability of an even length.
#
# **Say it aloud:** "an infinite sum is the limit of its partial sums."
#
# **Predict first:** with `q = 1/2`, what is missing from 1 after 5 terms? What do the even-length partial sums approach?

# %%
q = Fraction(1, 2)   # <- edit me: a fraction strictly between 0 and 1

total = Fraction(0)
even_total = Fraction(0)
for length in range(1, 13):
    weight = q * (1 - q) ** (length - 1)
    total = total + weight
    if length % 2 == 0:
        even_total = even_total + weight
    if length <= 5 or length == 12:
        print(f"n={length:>2}  weight {str(weight):>7}  partial sum {str(total):>10}  missing {1 - total}")
print("even lengths up to 12:", even_total, "=", round(float(even_total), 6))
print("limit of the even-length sums, (1 - q) / (2 - q):", (1 - q) / (2 - q))
show(f051._geometric_bar, terms=7)

# %% [markdown]
# **What to notice.** With `q = 1/2` the missing part halves each time (`1/32` after 5 terms) and the even lengths approach `1/3`, not `1/2`. The formula `(1 - q)/(2 - q)` is the geometric series with first term `q(1 - q)` and ratio `(1 - q)^2`. The picture is drawn for `q = 1/2`.

# %% [markdown]
# ## Step 12: a frequency belongs to a record
#
# The cell draws the running frequency of an event of probability `p_event` in several simulated records, with the band of two yardsticks.
#
# **Say it aloud:** "each curve is one record; the band is the model probability plus and minus two yardsticks."
#
# **Predict first:** at N = 100, how wide is the band for p = 0.5? At N = 10000?

# %%
p_event = 0.5      # <- edit me: between 0 and 1
seeds = (1, 2, 3)  # <- edit me
flips = 10000      # <- edit me

show(f051._frequency_paths, p=p_event, seeds=seeds, flips=flips)
for size in (100, 10000):
    print("N =", size, " two yardsticks =", round(2 * math.sqrt(p_event * (1 - p_event) / size), 4))

# %% [markdown]
# **What to notice.** Two yardsticks are `0.1` at N = 100 and `0.01` at N = 10000: one hundred times the data, one tenth of the band. The curves differ from one another at every N; none of them is "the" probability.

# %% [markdown]
# ## Step 13: a plot you can change — sampling error against the number of trials
#
# The cell repeats a simulation many times at several values of N, measures the root-mean-square error of the frequency, and plots it beside the yardstick on logarithmic axes.
#
# **Say it aloud:** "on log-log axes, an error that falls like one over the square root of N is a straight line with slope minus one half."
#
# **Predict first:** when N goes from 100 to 400, by what factor does the error change?

# %%
p_true = 1 / 6                  # <- edit me: the probability of the simulated event
sizes = [100, 400, 1600, 6400]  # <- edit me
repeats = 200                   # <- edit me
plot_rng = np.random.default_rng(2026)

measured = []
for size in sizes:
    frequencies = plot_rng.binomial(size, p_true, size=repeats) / size
    measured.append(float(np.sqrt(np.mean((frequencies - p_true) ** 2))))
predicted = [math.sqrt(p_true * (1 - p_true) / size) for size in sizes]
for size, m, y in zip(sizes, measured, predicted):
    ratio = f"{m / y:.3f}" if y else "undefined (zero yardstick)"
    print(f"N={size:>5}  measured {m:.5f}  yardstick {y:.5f}  ratio {ratio}")

fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.plot(sizes, measured, marker="o", color="#0072B2", label="measured rms error (circles)")
ax.plot(sizes, predicted, marker="s", linestyle="--", color="#D55E00", label="sqrt(p(1-p)/N) (squares)")
if 0 < p_true < 1:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("N = trials in one simulation (log scale)")
    ax.set_ylabel("typical error of the frequency (log scale)")
else:
    ax.set_xlabel("N = trials in one simulation")
    ax.set_ylabel("error (zero under this boundary model)")
ax.set_title("Four times the trials, half the error")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** With the default `p_true = 1/6`, the two lines lie close together and fall with slope about -1/2: each fourfold step in N roughly halves the error. The measured values come from only 200 repeats, so they carry their own sampling error of several percent (the ratios here run from 0.905 to 1.084); raise `repeats` to tighten them. `plot_rng.binomial(size, p, size=repeats)` returns, for each repeat, the number of hits in `size` trials; it is a faster way to get the same counts as a loop of trials (lesson 056 studies this count). At `p_true = 0` or `1` the errors and yardsticks are zero, the ratio is undefined, and the plot uses ordinary axes because a logarithmic axis cannot show zero.

# %% [markdown]
# ## Try it 1
#
# A coin is observed three times. Under equal weights on the ordered records, find the probability of at least two heads. Work it on paper, then run.

# %%
records = ["".join(letters) for letters in product("HT", repeat=3)]
at_least_two = [r for r in records if r.count("H") >= 2]
print(at_least_two, Fraction(len(at_least_two), len(records)))
assert Fraction(len(at_least_two), len(records)) == Fraction(1, 2)

# %% [markdown]
# **Worked answer.** Eight records. Those with two or three heads are `HHH, HHT, HTH, THH`: four of eight, so `1/2`. The complement "at most one head" has the other four.

# %% [markdown]
# ## Try it 2
#
# A model has outcomes a, b, c, d with `p(a) = 1/4`, `p(b) = 1/3`, `p(c) = 1/6`. Find `p(d)`, `P({a, c})` and `P(not b)`.

# %%
given = {"a": Fraction(1, 4), "b": Fraction(1, 3), "c": Fraction(1, 6)}
given["d"] = 1 - sum(given.values())
print("p(d) =", given["d"], " P({a, c}) =", given["a"] + given["c"], " P(not b) =", 1 - given["b"])
assert given["d"] == Fraction(1, 4) and sum(given.values()) == 1

# %% [markdown]
# **Worked answer.** In twelfths the given weights are 3, 4 and 2, total 9, so `p(d) = 3/12 = 1/4`. `P({a, c}) = 5/12`. `P(not b) = 1 - 1/3 = 2/3`.

# %% [markdown]
# ## Try it 3
#
# In the uniform ordered-dice model, find the probability that the larger face is exactly 4, using the difference rule with the events "both faces at most 4" and "both faces at most 3".

# %%
at_most_4 = {w for w in dice if max(w) <= 4}
at_most_3 = {w for w in dice if max(w) <= 3}
print("subset:", at_most_3 <= at_most_4, " sizes:", len(at_most_4), len(at_most_3))
print("P(max is 4) =", Pd(at_most_4) - Pd(at_most_3), " direct:", Pd({w for w in dice if max(w) == 4}))
assert Pd(at_most_4) - Pd(at_most_3) == Fraction(7, 36)

# %% [markdown]
# **Worked answer.** "Both at most 3" (9 pairs) is a subset of "both at most 4" (16 pairs), so plain subtraction is allowed: `16/36 - 9/36 = 7/36`. The direct count agrees.

# %% [markdown]
# ## Try it 4
#
# Find the exact probability of at least one six in four rolls, then check it by simulation and state the error in yardsticks.

# %%
four = list(product(range(1, 7), repeat=4))
exact4 = Fraction(sum(1 for r in four if 6 in r), len(four))
sim = random.Random(7)
n4 = 20000
hits4 = sum(1 for t in range(n4) if 6 in [sim.randint(1, 6) for roll in range(4)])
p4 = float(exact4)
y4 = math.sqrt(p4 * (1 - p4) / n4)
print("exact:", exact4, "=", round(p4, 5), " simulated:", hits4 / n4, " error in yardsticks:", round((hits4 / n4 - p4) / y4, 2))
assert exact4 == 1 - Fraction(5, 6) ** 4

# %% [markdown]
# **Worked answer.** `1 - (5/6)^4 = 1 - 625/1296 = 671/1296`, about 0.5177. The simulation gives 0.5143, a miss of about one yardstick. Adding `1/6` four times gives `2/3`, which is the union bound, not the answer.

# %% [markdown]
# ## Try it 5
#
# For a text and a character, build the empirical distribution of the next character. Which outcomes of the vocabulary get weight zero, and what does that mean?

# %%
text = "hello hell"   # <- edit me
current = "l"         # <- edit me

followers = [text[i + 1] for i in range(len(text) - 1) if text[i] == current]
if followers:
    empirical = {token: Fraction(followers.count(token), len(followers)) for token in sorted(set(text))}
    print("followers:", followers)
    print({token: str(weight) for token, weight in empirical.items()}, " total:", sum(empirical.values()))
else:
    print("no observations: the frequency is undefined, not zero")

# %% [markdown]
# **Worked answer.** After `l` come `l, o, l`: weights `2/3` for `l`, `1/3` for `o`, and 0 for the space, `e` and `h`. The zeros summarize three observations; they do not show that those characters can never follow `l`. Set `current = "z"` to see the empty record.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/06_probability/051_sample_spaces_events_and_probability.md) and work its "More practice, fully worked" section on paper.
