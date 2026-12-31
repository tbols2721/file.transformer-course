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
# # Prereq 053 workbench: random variables, joint and marginal laws
#
# Companion to [lesson 053](../../prereq/lessons/06_probability/053_random_variables_joint_and_marginal_laws.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the outcome weights, the six cells of the joint table, the value to condition on, the function to push forward, the corpus for the pair counts, and the amount of mass moved in the last plot. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f053.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "from fractions import Fraction as F" makes the short name `F` stand for `Fraction`.
#
# **Predict first:** the cell prints the names of the figure functions it found. How many figures does the lesson show?

# %%
import importlib.util
import random
import shutil
import tempfile
from fractions import Fraction as F
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f053.py"
spec = importlib.util.spec_from_file_location("f053", script)
f053 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f053)

TMP = Path(tempfile.mkdtemp(prefix="pq053_"))
FIGURES = ["_outcome_map", "_pmf_cdf", "_joint_heatmap", "_conditional_slices", "_independence_compare",
           "_sum_diagonals", "_bigram_table"]


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print([name.strip("_") for name in FIGURES if hasattr(f053, name)])

# %% [markdown]
# **What to notice.** Seven figure functions. `show(f053._joint_heatmap, joint=...)` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: a random variable is a table from outcomes to numbers
#
# The cell stores the probability model (`weight`) and the head-count variable (`X`) as two separate dictionaries, builds the event `{X=1}` as a set, and adds its probability. Then it draws the outcome map.
#
# **Say it aloud:** "X of H T equals one." "The event that X equals one is the set of outcomes that X sends to one."
#
# **Predict first:** with the weights below, what are `{X=1}` and `P(X=1)`? Which of `weight` and `X` would change if the coin were bent?

# %%
weight = {"HH": F(1, 4), "HT": F(1, 4), "TH": F(1, 4), "TT": F(1, 4)}   # <- edit me: four fractions that total 1
X = {"HH": 2, "HT": 1, "TH": 1, "TT": 0}
assert sum(weight.values()) == 1, "the weights must total one"

event = {w for w in X if X[w] == 1}
print("{X=1} =", sorted(event))
print("P(X=1) =", sum(weight[w] for w in event))
show(f053._outcome_map, weights=[weight[w] for w in ("HH", "HT", "TH", "TT")])

# %% [markdown]
# **What to notice.** The arrows (the variable `X`) do not depend on the weights. The numbers on the right (the law) do. Try the bent coin of the lesson: `F(1, 9), F(2, 9), F(2, 9), F(4, 9)`.

# %% [markdown]
# ## Step 2: the PMF, by collecting outcome weights
#
# The cell groups the outcome weights by the value `X` gives, one outcome at a time, and prints the running masses.
#
# **Say it aloud:** "p sub X of x is the total weight of the outcomes that X sends to x."
#
# **Predict first:** how many keys will the PMF have? What must its masses total?

# %%
def pmf_of(variable, weight, trace=True):
    pmf = {}
    for w in weight:
        value = variable[w]
        pmf[value] = pmf.get(value, F(0)) + weight[w]
        if trace:
            print(f"   outcome {w}: weight {weight[w]}, value {value}, mass at {value} is now {pmf[value]}")
    return dict(sorted(pmf.items()))


p_X = pmf_of(X, weight)
print("p_X =", {v: str(m) for v, m in p_X.items()}, " total", sum(p_X.values()))

# %% [markdown]
# **What to notice.** Two outcomes feed the value 1, so its mass is a sum of two weights. The outcome names are gone from `p_X`: the law does not remember them.

# %% [markdown]
# ## Step 3: same law, different variables
#
# The cell builds a fair bit `B` and its flip `1 - B`, compares their laws, and compares the variables outcome by outcome.
#
# **Say it aloud:** "identically distributed" for equal laws; "equal" only when the two functions agree on every outcome.
#
# **Predict first:** `P(B = flipped)` is which number? `P(B = 1 and flipped = 1)`?

# %%
bit_weight = {0: F(1, 2), 1: F(1, 2)}
B = {0: 0, 1: 1}
flipped = {0: 1, 1: 0}
print("law of B      :", {v: str(m) for v, m in pmf_of(B, bit_weight, trace=False).items()})
print("law of flipped:", {v: str(m) for v, m in pmf_of(flipped, bit_weight, trace=False).items()})
print("P(B = flipped) =", sum((bit_weight[w] for w in bit_weight if B[w] == flipped[w]), F(0)))
print("P(B = 1, flipped = 1) =", sum((bit_weight[w] for w in bit_weight if B[w] == 1 and flipped[w] == 1), F(0)))
print("P(B = 1, B = 1)       =", sum((bit_weight[w] for w in bit_weight if B[w] == 1), F(0)))

# %% [markdown]
# **What to notice.** The two laws are the same and the variables never agree. Replacing `flipped` by `B` changes a joint probability from 0 to 1/2 while leaving both laws alone.

# %% [markdown]
# ## Step 4: the CDF and its endpoints
#
# The cell writes `F_X(t)` as a function with `<=`, evaluates it at several thresholds, and computes four interval probabilities by formula and by direct sum. Then it draws the PMF beside the CDF.
#
# **Say it aloud:** "F of t is the probability that X is at most t." "Open at a, closed at b."
#
# **Predict first:** for the masses below and `a = 1`, `b = 2`: `P(a < X <= b)` and `P(a <= X <= b)`. Which one needs `+ p(a)`?

# %%
pmf = {0: F(1, 4), 1: F(1, 2), 2: F(1, 4)}   # <- edit me: integer values, masses that total 1
a, b = 1, 2                                   # <- edit me: a <= b
assert sum(pmf.values()) == 1


def cdf(t):
    return sum((m for x, m in pmf.items() if x <= t), F(0))


def direct(test):
    return sum((m for x, m in pmf.items() if test(x)), F(0))


for t in [-1, 0, F(1, 2), 1, F(3, 2), 2, 3]:
    print(f"F({str(t):>3}) = {cdf(t)}")
print("P(a < X <= b) :", cdf(b) - cdf(a), " direct", direct(lambda x: a < x <= b))
print("P(a <= X <= b):", cdf(b) - cdf(a) + pmf.get(a, F(0)), " direct", direct(lambda x: a <= x <= b))
print("P(X > a)      :", 1 - cdf(a), " direct", direct(lambda x: x > a))
print("P(X >= a)     :", 1 - cdf(a) + pmf.get(a, F(0)), " direct", direct(lambda x: x >= a))
show(f053._pmf_cdf, pmf=pmf)

# %% [markdown]
# **What to notice.** Each formula agrees with its direct sum. In the picture, the filled dot is the value the CDF takes at a jump, and each jump is as tall as the stem at the same place on the left.

# %% [markdown]
# ## Step 5: regrouping is safe for nonnegative terms, not for signed terms
#
# The cell adds the masses `2^-n` in natural order and grouped by odd and even `n` (exact fractions), then adds the alternating harmonic series in two orders (floats).
#
# **Say it aloud:** "nonnegative terms: any order, any grouping, same total."
#
# **Predict first:** odd group plus even group equals what? Will the two orders of the signed series agree?

# %%
n_terms = 30   # <- edit me
masses = {n: F(1, 2**n) for n in range(1, n_terms + 1)}
odd = sum(m for n, m in masses.items() if n % 2 == 1)
even = sum(m for n, m in masses.items() if n % 2 == 0)
print("natural:", float(sum(masses.values())), " odd:", float(odd), " even:", float(even), " odd + even == natural:",
      odd + even == sum(masses.values()))

import math

k_terms = 30000
natural_order = [(-1) ** (k + 1) / k for k in range(1, k_terms + 1)]
rearranged = []
next_odd, next_even = 1, 2
while len(rearranged) < k_terms:
    rearranged += [1 / next_odd, -1 / next_even, -1 / (next_even + 2)]
    next_odd, next_even = next_odd + 2, next_even + 4
print(f"signed series, natural order: {math.fsum(natural_order):.4f}   rearranged: {math.fsum(rearranged):.4f}")

# %% [markdown]
# **What to notice.** The grouped masses total exactly what the natural order totals. The signed series gives about 0.6931 in one order and about 0.3466 in the other. The two infinite listings contain the same terms, but these finite lists do not: the natural list has 15,000 positive and 15,000 negative terms; the rearranged list has 10,000 positive and 20,000 negative terms.
#
# To connect the finite sums to their limits, call the natural partial sum `H_N` and the rearranged partial sum `R_N`. Block `k` of the rearrangement is `1/(2k−1)−1/(4k−2)−1/(4k) = (1/2)[1/(2k−1)−1/(2k)]`, since `4k−2=2(2k−1)` and `4k=2(2k)`. Adding `m` such finite blocks gives `R_{3m}=(1/2)H_{2m}`. The lesson proves `H_N→ln 2` with a remainder bounded by `1/(N+1)`, so `R_{3m}→(1/2)ln 2`. The one or two extra terms of an incomplete block tend to zero too, so every rearranged partial sum has that limit. The displayed finite totals illustrate this proof.

# %% [markdown]
# ## Step 6: the joint table and its margins
#
# The cell stores the six-cell table, adds each cell into its row total and its column total, and draws the heatmap with the margins.
#
# **Say it aloud:** "sum out y, keep x" for a row sum; "sum out x, keep y" for a column sum.
#
# **Predict first:** the two row sums and the three column sums, as fractions.

# %%
joint = {(0, 0): F(2, 12), (0, 1): F(1, 12), (0, 2): F(3, 12),   # <- edit me: six fractions that total 1
         (1, 0): F(1, 12), (1, 1): F(3, 12), (1, 2): F(2, 12)}
assert sum(joint.values()) == 1 and min(joint.values()) >= 0


def margins(joint):
    p_x, p_y = {}, {}
    for (x, y), mass in joint.items():
        p_x[x] = p_x.get(x, F(0)) + mass
        p_y[y] = p_y.get(y, F(0)) + mass
    return dict(sorted(p_x.items())), dict(sorted(p_y.items()))


p_x, p_y = margins(joint)
print("p_X:", {x: str(m) for x, m in p_x.items()})
print("p_Y:", {y: str(m) for y, m in p_y.items()})
array = np.array([[float(joint[(x, y)]) for y in p_y] for x in p_x])
print("NumPy shape", array.shape, " sum(axis=1):", array.sum(axis=1).round(4), " sum(axis=0):", array.sum(axis=0).round(4))
show(f053._joint_heatmap, joint=joint)

# %% [markdown]
# **What to notice.** The hatched column is the law of `X` and the dotted row is the law of `Y`. `sum(axis=1)` has two numbers (the variable with two values is left); `sum(axis=0)` has three.

# %% [markdown]
# ## Step 7: conditional laws: pick, then renormalise
#
# The cell picks one column of the joint table and divides it by its total, then does the same for one row, and draws both.
#
# **Say it aloud:** "the probability that X equals one given that Y equals one" is the cell divided by the column total.
#
# **Predict first:** the law of `X` given `Y = 1`, and the law of `Y` given `X = 1`. What must each total?

# %%
given_y = 1   # <- edit me: 0, 1 or 2
given_x = 1   # <- edit me: 0 or 1

column = {x: m for (x, y), m in joint.items() if y == given_y}
row = {y: m for (x, y), m in joint.items() if x == given_x}
print(f"picked column Y={given_y}:", [str(m) for m in column.values()], " total", sum(column.values()))
print(f"   law of X given Y={given_y}:", {x: str(m / sum(column.values())) for x, m in column.items()})
print(f"picked row X={given_x}:", [str(m) for m in row.values()], " total", sum(row.values()))
print(f"   law of Y given X={given_x}:", {y: str(m / sum(row.values())) for y, m in row.items()})
show(f053._conditional_slices, joint=joint, given_y=given_y, given_x=given_x)

# %% [markdown]
# **What to notice.** The bars keep their shape and change their scale. The divisor is always the total of what was picked.

# %% [markdown]
# ## Step 8: independence: every cell against the product of its margins
#
# The cell tests all six cells and draws the joint table, the product table and their difference.
#
# **Say it aloud:** "independent means each cell equals its row total times its column total, for every cell."
#
# **Predict first:** how many of the six cells of the lesson's table pass?

# %%
passed = 0
for (x, y), mass in sorted(joint.items()):
    product = p_x[x] * p_y[y]
    passed += mass == product
    print(f"({x},{y}): joint {str(mass):>4}  product {str(product):>4}  equal {mass == product}")
print("cells that pass:", passed, "of", len(joint), "-> independent:", passed == len(joint))
show(f053._independence_compare, joint=joint)

# %% [markdown]
# **What to notice.** None pass. To see an independent table, put the products into `joint` in Step 6 (`F(3, 24), F(4, 24), F(5, 24)` in both rows) and run Steps 6 to 8 again: the right panel becomes all zeros.

# %% [markdown]
# ## Step 9: the law of a function: relabel, carry, merge
#
# The cell pushes the joint masses forward along a function of the pair `(x, y)` and draws the diagonals for the sum.
#
# **Say it aloud:** "the mass of X plus Y at s is the sum of the cells with x plus y equal to s."
#
# **Predict first:** the law of `X + Y` for the lesson's table. Then change `g` to the maximum or the product and predict again.

# %%
def g(x, y):
    return x + y   # <- edit me: try max(x, y), x * y, or x (which gives the marginal of X)


law = {}
for (x, y), mass in joint.items():
    label = g(x, y)
    law[label] = law.get(label, F(0)) + mass
    print(f"cell ({x},{y}) mass {str(mass):>4} -> label {label}; mass there is now {law[label]}")
print("law:", {k: str(v) for k, v in sorted(law.items())}, " total", sum(law.values()))
show(f053._sum_diagonals, joint=joint)

# %% [markdown]
# **What to notice.** Every cell is used once and the total stays 1. In the right panel the patterned bars are the true law of the sum; the white bars are the convolution of the margins, which gives the law of the sum under independence.

# %% [markdown]
# ## Step 10: convolution, with and without independence
#
# The cell convolves the two margins with `numpy.convolve` and compares with the true law of the sum from the joint table.
#
# **Say it aloud:** "the PMF of the sum is the convolution of the two PMFs, when the variables are independent."
#
# **Predict first:** for the lesson's table, is the convolution's value at `s = 0` above or below the true `1/6`?

# %%
conv = np.convolve([float(m) for m in p_x.values()], [float(m) for m in p_y.values()])
true_sum = {}
for (x, y), mass in joint.items():
    true_sum[x + y] = true_sum.get(x + y, F(0)) + mass
for s in sorted(true_sum):
    print(f"s={s}: true {float(true_sum[s]):.4f}   convolution of margins {conv[s]:.4f}")

# %% [markdown]
# **What to notice.** Both columns total one, and they differ: the convolution answers the question for the product table.

# %% [markdown]
# ## Step 11: a pair-count table from text
#
# The cell counts adjacent word pairs in a small text, prints the next-word law given one word, and draws the table with its margins.
#
# **Say it aloud:** "the next-word law given 'the' is the row for 'the' divided by its total."
#
# **Predict first:** how many pairs does an 11-word text have? What is `P(cat | the)`?

# %%
text = "the cat sat on the mat the cat ate the rat"   # <- edit me
given_word = "the"                                     # <- edit me
words = text.split()
pairs = list(zip(words[:-1], words[1:]))
row_counts = {}
for previous, following in pairs:
    if previous == given_word:
        row_counts[following] = row_counts.get(following, 0) + 1
total = sum(row_counts.values())
print(len(words), "words,", len(pairs), "pairs")
print(f"row for '{given_word}':", row_counts, " total", total)
print("next-word law:", {w: str(F(c, total)) for w, c in row_counts.items()} if total else "undefined (row total 0)")
show(f053._bigram_table, text=text)

# %% [markdown]
# **What to notice.** The row sums (previous word) and the column sums (next word) are two different margins of one table. A word that is never a previous word has row total 0 and no next-word law.

# %% [markdown]
# ## Step 12: a plot to change: same margins, different law of the sum
#
# The cell starts from the product-of-margins table and moves a mass `t` around the square of cells `(0,0)`, `(0,1)`, `(1,0)`, `(1,1)`. The margins stay fixed. It plots the law of `X + Y` for your `t` beside the law at `t = 0`.
#
# **Say it aloud:** "the margins do not determine how the variables move together in general."
#
# **Predict first:** which bars move when `t` grows, and by how much? Allowed range: `-3/24 <= t <= 3/24`.

# %%
t = F(3, 24)   # <- edit me: between F(-3, 24) and F(3, 24)

base = {(x, y): p * q for x, p in {0: F(1, 2), 1: F(1, 2)}.items() for y, q in {0: F(1, 4), 1: F(1, 3), 2: F(5, 12)}.items()}
moved = dict(base)
moved[(0, 0)] += t
moved[(1, 1)] += t
moved[(0, 1)] -= t
moved[(1, 0)] -= t
assert min(moved.values()) >= 0, "t is outside the allowed range"
print("margins unchanged:", margins(moved) == margins(base))


def sum_law(table):
    out = {}
    for (x, y), mass in table.items():
        out[x + y] = out.get(x + y, F(0)) + mass
    return [float(out[s]) for s in sorted(out)]


fig, ax = plt.subplots(figsize=(7.5, 4))
positions = np.arange(4)
ax.bar(positions - 0.2, sum_law(base), 0.4, color="white", edgecolor="black", label="t = 0 (independent)")
ax.bar(positions + 0.2, sum_law(moved), 0.4, color="#0072B2", hatch="//", edgecolor="black", alpha=0.75,
       label=f"t = {t} (same margins)")
ax.set_xticks(positions)
ax.set_xticklabels([f"s = {s}" for s in range(4)])
ax.set_xlabel("value s of X + Y")
ax.set_ylabel("P(X + Y = s)")
ax.set_ylim(0, 0.6)
ax.set_title("One pair of margins, two laws of the sum")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.show()
print("P(X+Y=2): base", F(9, 24), " moved", F(9, 24) + t)

# %% [markdown]
# **What to notice.** The bars at `s = 0` and `s = 2` rise by `t` and the bar at `s = 1` falls by `2t`; the bar at `s = 3` does not move. The margins printed `True` for unchanged.

# %% [markdown]
# ## Try it 1
#
# A joint table has `P(X=0,Y=0)=1/10`, `P(X=0,Y=1)=3/10`, `P(X=1,Y=0)=2/10`, `P(X=1,Y=1)=4/10`. Find both marginals and the law of `Y` given `X=0`.

# %%
t1 = {(0, 0): F(1, 10), (0, 1): F(3, 10), (1, 0): F(2, 10), (1, 1): F(4, 10)}
m_x, m_y = margins(t1)
row0 = {y: m / m_x[0] for (x, y), m in t1.items() if x == 0}
print("p_X:", {k: str(v) for k, v in m_x.items()}, " p_Y:", {k: str(v) for k, v in m_y.items()})
print("law of Y given X=0:", {k: str(v) for k, v in row0.items()})
assert m_x == {0: F(2, 5), 1: F(3, 5)} and row0 == {0: F(1, 4), 1: F(3, 4)}

# %% [markdown]
# **Worked answer.** Rows: `1/10+3/10=2/5` and `2/10+4/10=3/5`. Columns: `3/10` and `7/10`. Given `X=0`: pick `1/10, 3/10`, total `4/10`, divide: `1/4` and `3/4`.

# %% [markdown]
# ## Try it 2
#
# `X` takes 1, 2, 3, 4 with masses `1/10, 2/10, 3/10, 4/10`. Find `P(2 <= X <= 3)` and `P(2 < X < 4)` from CDF values.

# %%
p2 = {1: F(1, 10), 2: F(2, 10), 3: F(3, 10), 4: F(4, 10)}
F2 = lambda t: sum((m for x, m in p2.items() if x <= t), F(0))
closed = F2(3) - F2(2) + p2[2]
open_both = F2(4) - F2(2) - p2[4]
print("P(2 <= X <= 3) =", closed, "  P(2 < X < 4) =", open_both)
assert closed == F(1, 2) and open_both == F(3, 10)

# %% [markdown]
# **Worked answer.** `F(3)-F(2)+p(2) = 6/10-3/10+2/10 = 1/2`. For the open interval: `F(4)-F(2)-p(4) = 1-3/10-4/10 = 3/10`, the mass at 3.

# %% [markdown]
# ## Try it 3
#
# Is this table independent? `P(0,0)=1/4`, `P(0,1)=1/4`, `P(0,2)=0`, `P(1,0)=0`, `P(1,1)=1/4`, `P(1,2)=1/4`. Find one cell that settles it.

# %%
t3 = {(0, 0): F(1, 4), (0, 1): F(1, 4), (0, 2): F(0), (1, 0): F(0), (1, 1): F(1, 4), (1, 2): F(1, 4)}
m_x, m_y = margins(t3)
failing = [(k, str(v), str(m_x[k[0]] * m_y[k[1]])) for k, v in t3.items() if v != m_x[k[0]] * m_y[k[1]]]
print("cells that fail (cell, joint, product):", failing)
assert len(failing) == 4

# %% [markdown]
# **Worked answer.** Not independent. The cell `(0,2)` has mass 0 while `p_X(0) p_Y(2) = (1/2)(1/4) = 1/8`. The two cells in the column `Y=1` do match their products; checking only those would mislead.

# %% [markdown]
# ## Try it 4
#
# Two fair dice. `H` is the larger number. Find the law of `H` by pushing the 36 outcome weights forward.

# %%
law_h = {}
for first in range(1, 7):
    for second in range(1, 7):
        law_h[max(first, second)] = law_h.get(max(first, second), F(0)) + F(1, 36)
print("law of H in 36ths:", {h: int(m * 36) for h, m in sorted(law_h.items())})
assert [int(law_h[h] * 36) for h in range(1, 7)] == [1, 3, 5, 7, 9, 11]

# %% [markdown]
# **Worked answer.** `H=h` happens on the rolls where both numbers are at most `h` and not both at most `h-1`: `h*h - (h-1)*(h-1) = 2h-1` rolls. So the masses are `1, 3, 5, 7, 9, 11` thirty-sixths.

# %% [markdown]
# ## Try it 5
#
# Independent zero/one variables have `P(X=1)=1/3` and `P(Y=1)=1/2`. Find the law of `X+Y` by convolution, exactly.

# %%
px5 = {0: F(2, 3), 1: F(1, 3)}
py5 = {0: F(1, 2), 1: F(1, 2)}
s5 = {}
for x, p in px5.items():
    for y, q in py5.items():
        s5[x + y] = s5.get(x + y, F(0)) + p * q
print("law of X+Y:", {s: str(m) for s, m in sorted(s5.items())})
assert s5 == {0: F(1, 3), 1: F(1, 2), 2: F(1, 6)}

# %% [markdown]
# **Worked answer.** `s=0`: `(2/3)(1/2)=1/3`. `s=1`: `(2/3)(1/2)+(1/3)(1/2)=1/2`. `s=2`: `(1/3)(1/2)=1/6`. Total 1.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/06_probability/053_random_variables_joint_and_marginal_laws.md) and work its "More practice, fully worked" section on paper.
