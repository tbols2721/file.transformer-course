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
# # Prereq 054 workbench: expectation and conditional expectation
#
# Companion to [lesson 054](../../prereq/lessons/06_probability/054_expectation_and_conditional_expectation.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the four weights and values, the function `g`, the cells of the joint table, the partition, the model's next-token table, the batch sizes and the number of draws. Change one value, predict the new output, run again.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f054.py`; the cell loads that file by its path so the notebook draws the same pictures from your numbers.
#
# **Say it aloud:** "from fractions import Fraction as F" makes the short name `F` stand for `Fraction`.
#
# **Predict first:** the cell prints the names of the figure functions it found. How many figures does the lesson show?

# %%
import importlib.util
import math
import random
import shutil
import tempfile
from fractions import Fraction as F
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f054.py"
spec = importlib.util.spec_from_file_location("f054", script)
f054 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f054)

TMP = Path(tempfile.mkdtemp(prefix="pq054_"))
FIGURES = ["_balance_point", "_square_then_average", "_linearity_vs_product", "_conditional_mean_function",
           "_tower_cells", "_minibatch_spread", "_next_token_loss", "_running_means"]


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print([name.strip("_") for name in FIGURES if hasattr(f054, name)])

# %% [markdown]
# **What to notice.** Eight figure functions. `show(f054._balance_point, weights=..., values=...)` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: expectation as a weighted sum, term by term
#
# The cell stores the weights and the values of `X` in outcome order, multiplies each value by its weight, adds the products one at a time, and then draws the balance-point picture.
#
# **Say it aloud:** "E of X equals the sum over outcomes of X of omega times p of omega": value times weight, added up.
#
# **Predict first:** with weights `1/8, 3/8, 1/4, 1/4` and values `0, 2, 4, 8`, what are the four products and their total? Is the total one of the values?

# %%
weights = (F(1, 8), F(3, 8), F(1, 4), F(1, 4))   # <- edit me: four fractions that total 1
values = (F(0), F(2), F(4), F(8))                # <- edit me: four values
assert sum(weights) == 1, "the weights must total one"

mean = F(0)
for k, (p, x) in enumerate(zip(weights, values), start=1):
    mean += p * x
    print(f"outcome {k}: value {x} times weight {p} = {p * x}   running total {mean}")
print("E[X] =", mean, "=", float(mean))
print("plain average of the values (equal weights):", sum(values) / len(values))
show(f054._balance_point, weights=weights, values=values)

# %% [markdown]
# **What to notice.** The total `15/4` is not one of the values, and it differs from the plain average `7/2`, which uses the weight `1/4` for every outcome. The triangle in the picture sits at the total. Move weight toward the value 8 (for example `1/8, 1/8, 1/4, 1/2`) and watch the triangle move right.

# %% [markdown]
# ## Step 2: apply a function, then average; square-then-average against average-then-square
#
# The cell computes `E[g(X)]` by weighting `g(x)` with the mass of `x`, then again from the law of `g(X)`. It then compares `E[X^2]` with `(E[X])^2` and draws the picture.
#
# **Say it aloud:** "E of g of X equals the sum over x of g of x times the mass at x." "The mean of the squares is not the square of the mean."
#
# **Predict first:** for `g(x) = (x-4)^2`, which two values of `X` land on the same value of `g`? Which is larger, `E[X^2]` or `(E[X])^2`?

# %%
def g(x):
    return (x - 4) ** 2   # <- edit me: any function of x


p_X = {}
for p, x in zip(weights, values):
    p_X[x] = p_X.get(x, F(0)) + p
route_a = sum(g(x) * m for x, m in p_X.items())
p_W = {}
for x, m in p_X.items():
    p_W[g(x)] = p_W.get(g(x), F(0)) + m
route_b = sum(w * m for w, m in p_W.items())
print("law of g(X):", {str(w): str(m) for w, m in sorted(p_W.items())})
print("E[g(X)] with the masses of X:", route_a, "  from the law of g(X):", route_b)
assert route_a == route_b

second = sum(x * x * m for x, m in p_X.items())
print("E[X^2] =", second, "  (E[X])^2 =", mean ** 2, "  gap =", second - mean ** 2)
show(f054._square_then_average, weights=weights, values=values)

# %% [markdown]
# **What to notice.** With the starting numbers both routes give `15/2`; the values 0 and 8 both land on 16. `E[X^2] = 43/2` is above `(E[X])^2 = 225/16`; the gap `119/16` is the average squared distance from the mean. The gap is zero only when all the weight is on one value: try weights `0, 1, 0, 0`.

# %% [markdown]
# ## Step 3: linearity on a dependent joint table, against the product rule
#
# The cell holds a joint table of two dependent variables. It computes `E[X+Y]` from the cells and from the margins, then `E[XY]` from the cells and `E[X]E[Y]` from the margins, and draws both comparisons.
#
# **Say it aloud:** "For finite-valued variables on the same space, the mean of a sum is the sum of the means; independence is not required." "The mean of a product needs the joint table."
#
# **Predict first:** the margins give `E[X] = E[Y] = 1`. What is `E[X+Y]`? Will `E[XY]` equal 1?

# %%
joint = {(0, 0): F(2, 10), (0, 1): F(1, 10), (0, 2): F(0),      # <- edit me: nine cells that total 1
         (1, 0): F(1, 10), (1, 1): F(2, 10), (1, 2): F(1, 10),
         (2, 0): F(0),     (2, 1): F(1, 10), (2, 2): F(2, 10)}
assert sum(joint.values()) == 1, "the cells must total one"


def E(h):
    return sum(h(x, y) * m for (x, y), m in joint.items())


EX, EY = E(lambda x, y: x), E(lambda x, y: y)
print("E[X] =", EX, "  E[Y] =", EY)
print("E[X+Y] from the cells:", E(lambda x, y: x + y), "   E[X] + E[Y]:", EX + EY)
print("E[XY]  from the cells:", E(lambda x, y: x * y), "   E[X] E[Y]:", EX * EY)
assert E(lambda x, y: x + y) == EX + EY
show(f054._linearity_vs_product, joint=joint)

# %% [markdown]
# **What to notice.** The sum agrees (`2` and `2`) and always will: the `assert` cannot fail for any table you type. The product does not (`7/5` against `1`). Replace the table by a product of margins (every cell `p_X(x) * p_Y(y)`) and the two orange bars become equal.

# %% [markdown]
# ## Step 4: a count is a sum of indicators
#
# The cell builds the law of the number of successes in ten independent trials by repeated convolution, and the law for ten copies of one trial, and compares their means.
#
# **Say it aloud:** "The expected count is the sum of the probabilities, with or without independence."
#
# **Predict first:** each trial succeeds with probability `1/5`. What is the expected count in each case? In which case can the count be exactly 2?

# %%
p_success = F(1, 5)   # <- edit me
trials = 10           # <- edit me

law = {0: F(1)}
for _ in range(trials):
    new = {}
    for c, m in law.items():
        new[c] = new.get(c, F(0)) + m * (1 - p_success)
        new[c + 1] = new.get(c + 1, F(0)) + m * p_success
    law = new
copies = {0: 1 - p_success, trials: p_success}
for name, pmf in (("independent trials", law), ("copies of one trial", copies)):
    print(f"{name}: mean {sum(c * m for c, m in pmf.items())}, P(count = 2) = {float(pmf.get(2, F(0))):.4f}")

# %% [markdown]
# **What to notice.** Both means are `10 * 1/5 = 2`. With copies the count is 0 or 10 and never 2. The mean is the same; the law is not.

# %% [markdown]
# ## Step 5: a minibatch mean estimates the full mean
#
# The cell builds 1,200 example losses from the lesson's two-context next-token world, then draws many random batches of each size and records the mean and the spread (standard deviation) of the batch means. It then draws the lesson's histograms.
#
# **Say it aloud:** "For a batch drawn uniformly at random, the expectation of the batch mean equals the full mean; the batch size changes the spread, not the centre."
#
# **Predict first:** will the centre move when the batch size changes? When the batch is four times larger, by about what factor does the spread change?

# %%
sizes = (4, 16, 64)   # <- edit me: batch sizes
n_batches = 2000      # <- edit me

losses = f054.token_world_losses(n=1200, seed=0)
full_mean = sum(losses) / len(losses)
print(f"full mean of {len(losses)} losses: {full_mean:.4f}")
rng = random.Random(0)
for size in sizes:
    means = np.array([sum(rng.sample(losses, size)) / size for _ in range(n_batches)])
    print(f"batch size {size:>3}: centre {means.mean():.4f}   spread (np.std) {means.std():.4f}")
show(f054._minibatch_spread, sizes=sizes, n_batches=n_batches)

# %% [markdown]
# **What to notice.** The centres stay near the full mean `1.0521`. The spread is about halved each time the batch is four times larger (`0.367`, `0.186`, `0.088` with the starting settings). `means.std()` is NumPy's standard deviation with divisor `N`, the same formula the lesson writes out by hand.

# %% [markdown]
# ## Step 6: a conditional mean given an event, and given a partition
#
# The cell takes a partition of the four outcomes, computes each cell's probability and conditional mean (pick the outcomes, divide by the cell's probability), writes the cell mean into every outcome of the cell to form `Z`, checks the tower identity, and draws the picture.
#
# **Say it aloud:** "The expectation of X given A is the sum over A of X times p, divided by the probability of A." "Z is constant on each cell."
#
# **Predict first:** for the cells `{w1, w2}` and `{w3, w4}`, what are the two conditional means? What is `E[Z]`?

# %%
partition = ((0, 1), (2, 3))   # <- edit me: positions of the outcomes in each cell, e.g. ((0,), (1, 2, 3))

Z = [None] * len(values)
for members in partition:
    mass = sum(weights[i] for i in members)
    partial = sum(weights[i] * values[i] for i in members)
    print(f"cell {members}: P = {mass}, sum of X*p = {partial}, conditional mean = {partial / mass}")
    for i in members:
        Z[i] = partial / mass
EZ = sum(p * z for p, z in zip(weights, Z))
print("Z =", [str(z) for z in Z], "  E[Z] =", EZ, "  E[X] =", mean)
assert EZ == mean
show(f054._tower_cells, weights=weights, values=values, groups=partition)

# %% [markdown]
# **What to notice.** Cell means `3/2` and `6`; `E[Z] = 15/4 = E[X]`. In the picture the thick lines level the bars inside each cell without changing the total area. Try `((0,), (1, 2, 3))`: the cell means become `0` and `30/7`, and `E[Z]` is still `15/4`.

# %% [markdown]
# ## Step 7: E[Y | X = x] as a function of x
#
# The cell goes through the rows of the joint table. For each `x` it picks the row, renormalises it, and takes the row's mean. It stores the results as a dictionary `m`, checks the tower rule with the weights `p_X`, and draws the function.
#
# **Say it aloud:** "The expectation of Y given that X equals x" is one number for each x. "The conditional expectation of Y given X" is the function m applied to X.
#
# **Predict first:** which row has the largest conditional mean? What do the three conditional means average to, with the weights `p_X`?

# %%
m, p_x = {}, {}
for x in sorted({x for x, _ in joint}):
    row = {y: mass for (xx, y), mass in joint.items() if xx == x}
    p_x[x] = sum(row.values())
    m[x] = sum(y * mass for y, mass in row.items()) / p_x[x]
    print(f"x = {x}: p_X = {p_x[x]}, conditional law {[str(mass / p_x[x]) for mass in row.values()]}, m(x) = {m[x]}")
tower = sum(m[x] * p_x[x] for x in m)
print("sum of m(x) p_X(x) =", tower, "   E[Y] =", EY)
assert tower == EY
show(f054._conditional_mean_function, joint=joint)

# %% [markdown]
# **What to notice.** `m` is `1/3, 1, 5/3`: it rises with `x`, which is the dependence seen in step 3. Weighted by `p_X` it gives `E[Y] = 1`. For an independent table every row has the same conditional law, so `m` is flat.

# %% [markdown]
# ## Step 8: the expected next-token loss of a small conditional table
#
# The cell holds the true next-token law for two contexts and a model's law. It computes the expected loss given each context, combines them with the context probabilities (the tower rule), and draws the lesson's table and bars.
#
# **Say it aloud:** "The expected loss is the sum over contexts of the probability of the context times the expected loss given that context."
#
# **Predict first:** which context has the larger expected loss? Which has the larger excess above its own minimum? Can those answers differ? Is the overall loss closer to the loss given `the` or given `cat`?

# %%
context_prob = {"the": 2 / 3, "cat": 1 / 3}
true_next = {"the": {"cat": 0.5, "mat": 0.25, "rat": 0.25}, "cat": {"sat": 0.5, "ate": 0.5}}
model_next = {"the": {"cat": 0.6, "mat": 0.3, "rat": 0.1},      # <- edit me: each row must total 1
              "cat": {"sat": 0.8, "ate": 0.2}}

per_context = {c: sum(p * -math.log(model_next[c][t]) for t, p in law.items()) for c, law in true_next.items()}
overall = sum(context_prob[c] * per_context[c] for c in per_context)
per_floor = {c: sum(p * -math.log(p) for p in law.values()) for c, law in true_next.items()}
floor = sum(context_prob[c] * per_floor[c] for c in per_floor)
print("E[loss | context]:", {c: round(v, 4) for c, v in per_context.items()})
print("minimum by context:", {c: round(v, 4) for c, v in per_floor.items()})
print("excess above each minimum:", {c: round(per_context[c] - per_floor[c], 4) for c in per_context})
print(f"overall, weighted by P(context): {overall:.4f}   unweighted (wrong): {sum(per_context.values()) / 2:.4f}")
print(f"best possible overall (model equal to the true table): {floor:.4f}")
show(f054._next_token_loss, model=model_next)

# %% [markdown]
# **What to notice.** Given `the`: `1.1321`; given `cat`: `0.9163`; overall `1.0601`, closer to the `the` value because that context has weight `2/3`. The minima differ: `1.0397` after `the` and `0.6931` after `cat`. Subtracting before rounding gives excesses `0.0923` and `0.2231`, so the model fits `cat` worse by this measure despite its lower raw loss there. The overall floor is `0.9242`. Set the model's rows equal to the true rows and the hatched bars drop onto the white ones.

# %% [markdown]
# ## Step 9: a mean that is infinite
#
# The cell draws values of `N` (tosses of a fair coin up to and including the first tail) and tracks the running average of `N` and of `2^N`. Then it draws both running averages.
#
# **Say it aloud:** "The expectation of N is two. The expectation of two to the N is plus infinity."
#
# **Predict first:** what happens to either running average when a new largest `N` appears? Can a finite record establish whether an infinite-sequence limit exists?

# %%
n_draws = 20000   # <- edit me
seed = 0          # <- edit me

rng = random.Random(seed)
total_n = total_x = 0
largest = 0
for i in range(1, n_draws + 1):
    n = 1
    while rng.random() < 0.5:
        n += 1
    total_n += n
    total_x += 2 ** n
    largest = max(largest, n)
    if i in (10, 100, 1000, 10000, n_draws):
        print(f"after {i:>6} draws: average of N {total_n / i:.4f}   average of 2^N {total_x / i:9.3f}   largest N {largest}")
show(f054._running_means, n=n_draws, seed=seed)

# %% [markdown]
# **What to notice.** In this record the later averages of `N` stay near 2, while `2^N` has large jumps. Change `seed` or `n_draws` to inspect other finite records. None of these plots proves convergence or divergence. Even a record from the infinite-mean model can look stable: all `M` independent draws can have `N=1`, with probability `(1/2)^M>0`, making every displayed average of `2^N` equal to 2. The series calculations in the lesson establish the model means.

# %% [markdown]
# ## Step 10: a plot you can change: spread of a batch mean against batch size
#
# The cell measures the spread of the batch mean for a list of batch sizes and plots it on logarithmic axes, beside a reference line that halves each time the batch size is multiplied by four.
#
# **Say it aloud:** "Spread against batch size, on log axes."
#
# **Predict first:** if the spread is halved for every fourfold batch, the points lie on a straight line on log axes. Will they?

# %%
batch_sizes = [2, 4, 8, 16, 32, 64, 128]   # <- edit me
repeats = 1000                             # <- edit me

rng = random.Random(1)
spreads = []
for size in batch_sizes:
    means = np.array([sum(rng.sample(losses, size)) / size for _ in range(repeats)])
    spreads.append(means.std())
reference = [spreads[0] * math.sqrt(batch_sizes[0] / b) for b in batch_sizes]

fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(batch_sizes, spreads, "o-", label="measured spread of the batch mean")
ax.loglog(batch_sizes, reference, "--", color="gray", label="halves for every fourfold batch")
ax.set_xlabel("batch size")
ax.set_ylabel("spread of the batch mean (nats)")
ax.set_title("A larger batch narrows the spread; it does not move the centre")
ax.legend()
plt.show()
print([round(float(s), 4) for s in spreads])

# %% [markdown]
# **What to notice.** The points follow the dashed line closely; with the starting settings each differs from it by a few percent, in both directions, which is the size of the chance variation from 1,000 repeats. For batches that use a large share of the 1,200 examples the spread must fall below the line: a batch of all 1,200 drawn without replacement has spread zero. Add `600` and `1100` to `batch_sizes` to see it.

# %% [markdown]
# ## Try it 1
#
# `X` takes the values 1, 2, 6 with probabilities `1/2, 1/3, 1/6`. Find `E[X]`, `E[X^2]` and `E[2X+1]` on paper, then run the cell.

# %%
law1 = {1: F(1, 2), 2: F(1, 3), 6: F(1, 6)}
e1 = sum(x * m for x, m in law1.items())
e1sq = sum(x * x * m for x, m in law1.items())
e1lin = sum((2 * x + 1) * m for x, m in law1.items())
print("E[X] =", e1, "  E[X^2] =", e1sq, "  E[2X+1] =", e1lin)
assert (e1, e1sq, e1lin) == (F(13, 6), F(47, 6), F(16, 3))

# %% [markdown]
# **Worked answer.** `E[X] = 1/2 + 2/3 + 1 = 13/6`. `E[X^2] = 1/2 + 4/3 + 6 = 47/6`. `E[2X+1] = 2(13/6) + 1 = 16/3` by linearity.

# %% [markdown]
# ## Try it 2
#
# A joint table has `P(X=0,Y=1)=1/8`, `P(X=0,Y=3)=3/8`, `P(X=1,Y=1)=2/8`, `P(X=1,Y=3)=2/8`. Find `E[Y|X=0]`, `E[Y|X=1]` and check the tower rule.

# %%
j2 = {(0, 1): F(1, 8), (0, 3): F(3, 8), (1, 1): F(2, 8), (1, 3): F(2, 8)}
m2, p2 = {}, {}
for x in (0, 1):
    p2[x] = sum(m for (xx, y), m in j2.items() if xx == x)
    m2[x] = sum(y * m for (xx, y), m in j2.items() if xx == x) / p2[x]
ey2 = sum(y * m for (x, y), m in j2.items())
print("m =", {x: str(v) for x, v in m2.items()}, "  tower:", sum(m2[x] * p2[x] for x in m2), "  E[Y] =", ey2)
assert m2 == {0: F(5, 2), 1: F(2)} and sum(m2[x] * p2[x] for x in m2) == ey2 == F(9, 4)

# %% [markdown]
# **Worked answer.** Row `X=0` renormalised is `1/4, 3/4`: mean `1/4 + 9/4 = 5/2`. Row `X=1` is `1/2, 1/2`: mean `2`. Tower: `(5/2)(1/2) + 2(1/2) = 9/4 = E[Y]`.

# %% [markdown]
# ## Try it 3
#
# Class A has 30 students with mean score 70; class B has 10 students with mean score 90. Find the mean score of all 40 students, and the (wrong) plain mean of the two class means.

# %%
sizes3 = {"A": 30, "B": 10}
means3 = {"A": F(70), "B": F(90)}
total3 = sum(sizes3.values())
weighted3 = sum(F(sizes3[c], total3) * means3[c] for c in sizes3)
plain3 = sum(means3.values()) / len(means3)
print("weighted by class share:", weighted3, "  plain mean of class means:", plain3)
assert weighted3 == 75 and plain3 == 80

# %% [markdown]
# **Worked answer.** Tower rule with weights `30/40` and `10/40`: `70(3/4) + 90(1/4) = 75`. The plain mean `80` uses weights `1/2, 1/2`. It is the expected score when you choose a class with equal chances, then choose a student uniformly within that class. Each student in A has probability `(1/2)(1/30)=1/60`; each in B has probability `(1/2)(1/10)=1/20`. Check by totals: `2100 + 900 = 3000` points over 40 students is 75.

# %% [markdown]
# ## Try it 4
#
# `Y = X`, and `X` is `-1` or `1` with probability `1/2` each. Find `E[X]E[Y]` and `E[XY]`. Then find `E[X+Y]` and `E[X]+E[Y]`.

# %%
law4 = {-1: F(1, 2), 1: F(1, 2)}
ex4 = sum(x * m for x, m in law4.items())
exy4 = sum(x * x * m for x, m in law4.items())
esum4 = sum((x + x) * m for x, m in law4.items())
print("E[X]E[Y] =", ex4 * ex4, "  E[XY] =", exy4, "  E[X+Y] =", esum4, "  E[X]+E[Y] =", ex4 + ex4)
assert ex4 * ex4 == 0 and exy4 == 1 and esum4 == ex4 + ex4

# %% [markdown]
# **Worked answer.** `E[X] = 0`, so `E[X]E[Y] = 0`. `XY = X^2 = 1` always, so `E[XY] = 1`. The product rule fails for this dependent pair; linearity holds: `E[X+Y] = E[2X] = 0 = 0 + 0`.

# %% [markdown]
# ## Try it 5
#
# With `P(N=n) = 2^(-n)`, the capped variable is `min(2^N, 2^k)`. Predict its mean for `k = 1, 2, 5, 10`, then run the cell.

# %%
for k in (1, 2, 5, 10):
    capped = sum(F(2 ** n, 2 ** n) for n in range(1, k + 1)) + 2 ** k * F(1, 2 ** k)
    print(f"k = {k:>2}: E[min(2^N, 2^k)] = {capped}")
    assert capped == k + 1

# %% [markdown]
# **Worked answer.** For `n <= k` each term is `2^n * 2^(-n) = 1`: total `k`. The outcomes with `n > k` have total probability `2^(-k)` and value `2^k`: they add 1. So the mean is `k + 1`: finite for every cap, and growing without bound as the cap is raised.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/06_probability/054_expectation_and_conditional_expectation.md) and work its "More practice, fully worked" section on paper.
