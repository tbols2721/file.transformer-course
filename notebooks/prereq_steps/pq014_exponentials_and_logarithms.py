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
# # Notebook pq014: Exponentials and logarithms, step by step
#
# Companion to [lesson 014, Exponentials and logarithms](../../prereq/lessons/02_algebra/014_exponentials_and_logarithms.md).
# This notebook is the lesson's workbench. It follows the lesson's order and lets you change the numbers.
#
# **What you can change**
# - the base of the exponential and the power that are compared in a table
# - the amount added and the factor multiplied in the two rules, and whether the vertical axis is ordinary or logarithmic
# - the base and the target of the "which exponent?" search by bisection
# - the two numbers used to test the logarithm laws
# - the start, factor and target of a threshold problem
# - the per-token probability and the length of a sequence, to move the point at which a float product becomes zero
# - the logits of a softmax and the position of the correct class
# - the probabilities in a perplexity calculation
# - the warm-up length of the Transformer learning-rate schedule
#
# Every value meant to be changed is marked `# <- edit me`.
#
# **Run time:** a few seconds. Nothing is written outside a temporary folder that is deleted at the end.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: set-up
#
# This cell imports the tools, finds the lesson's figure script `code/prereq_steps/figures/f014.py`, and draws the lesson's eight figures into a temporary folder so later cells can show them.
#
# **Say it aloud:** "import math" means "load Python's library of mathematical functions"; "math dot log" is then the natural logarithm.
#
# **Predict first:** the last line prints the names of the figures. How many are there?

# %%
import importlib.util
import math
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy
from IPython.display import Image, display


def find_figure_script(name):
    """Look for code/prereq_steps/figures/<name> in this folder's parents."""
    for folder in [Path.cwd(), *Path.cwd().parents]:
        candidate = folder / "code" / "prereq_steps" / "figures" / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(name)


spec = importlib.util.spec_from_file_location("f014", find_figure_script("f014.py"))
f014 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f014)

TMP = tempfile.TemporaryDirectory(prefix="pq014_")
FIGURES = {p.name: p for p in f014.make(Path(TMP.name))}

import matplotlib.pyplot as plt
# %matplotlib inline

print(len(FIGURES), "figures:")
for name in sorted(FIGURES):
    print("  ", name)
BLUE, ORANGE, GREEN, RED, GREY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#555555"

# %% [markdown]
# **What to notice.** Eight file names, each starting with the lesson number. The line `%matplotlib inline` switches Matplotlib to drawing inside the notebook, for the plots you will change yourself.

# %% [markdown]
# ## Step 1: variable in the base, or variable in the exponent
#
# The cell prints a power function `x**power` beside an exponential function `base**x` for whole inputs, and the ratio of each exponential output to the one before.
#
# **Say it aloud:** "x squared" has the variable in the base. "Two to the x" has the variable in the exponent.
#
# **Predict first:** at which x does `2**x` pass `x**2` for good? What is the ratio column for the exponential?

# %%
power = 2          # <- edit me: the fixed exponent of the power function
base = 2           # <- edit me: the fixed base of the exponential function

print(f"  x   x**{power}      {base}**x   ratio to the row above")
previous = None
for x in range(0, 13):
    value = base**x
    ratio = "" if previous is None else value / previous
    print(f"{x:3d} {x**power:6d} {value:10d}   {ratio}")
    previous = value

# %% [markdown]
# **What to notice.** The two columns are equal at x = 2 and x = 4; from x = 5 on the exponential is larger and the gap grows without limit. The ratio column is constant and equal to the base: an exponential multiplies by a fixed factor at each unit step. Change `power` to 10 and extend the range in the `for` line: the exponential still wins, later.

# %%
display(Image(filename=str(FIGURES["014_power_vs_exponential.png"])))

# %% [markdown]
# ## Step 2: exponents that are zero, negative or fractions
#
# The cell evaluates one base with seven exponents, and checks the two readings of a rational exponent.
#
# **Say it aloud:** "b to the minus n is one over b to the n." "b to the one over n is the n-th root of b."
#
# **Predict first:** with base 16, what are `16**0`, `16**-1`, `16**0.5`, `16**0.25`, `16**0.75` and `16**-0.5`?

# %%
b = 16.0           # <- edit me: a positive base

for exponent in (2, 1, 0, -1, 0.5, 0.25, 0.75, -0.5):
    print(f"{b}**{exponent:<5} = {b**exponent}")
print("root then power:", (b**0.25)**3, "  power then root:", (b**3)**0.25)

# %% [markdown]
# **What to notice.** Exponent 0 gives 1, a negative exponent gives a reciprocal, and a fractional exponent gives a root. `16**0.75` is 8 by either route: the fourth root is 2 and its cube is 8; the cube is 4096 and its fourth root is 8. Try `b = 2.0`: the outputs stop being whole numbers and become rounded floats.

# %% [markdown]
# ## Step 3: add a fixed amount, or multiply by a fixed factor
#
# The cell builds two sequences from the same start: one adds `amount` at each step, the other multiplies by `factor`. It then draws both. You choose whether the vertical axis is ordinary or logarithmic.
#
# **Say it aloud:** "constant difference" for the additive rule; "constant ratio" for the multiplicative rule.
#
# **Predict first:** on an ordinary axis, which sequence is a straight line? On a logarithmic vertical axis, which one?

# %%
start = 100.0
amount = 20.0          # <- edit me: added at each step
factor = 1.2           # <- edit me: multiplied at each step (try 0.8 for decay)
steps = 25             # <- edit me
log_axis = True        # <- edit me: False for an ordinary vertical axis

ks = np.arange(steps + 1)
additive = start + amount * ks
multiplicative = start * factor**ks
for k in (0, 1, 2, 3, steps):
    print(f"k={k:2d}  additive {additive[k]:10.2f}   multiplicative {multiplicative[k]:12.2f}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(ks, additive, color=BLUE, marker="o", markersize=3, label=f"add {amount} per step")
ax.plot(ks, multiplicative, color=RED, linestyle="--", marker="s", markersize=3, label=f"multiply by {factor} per step")
if log_axis:
    ax.set_yscale("log")
ax.set_xlabel("step k")
ax.set_ylabel("value" + (" (logarithmic axis)" if log_axis else ""))
ax.set_title("Two rules of change from the same start")
ax.legend()
ax.grid(True, which="both", alpha=0.3)
plt.show()

# %% [markdown]
# **What to notice.** With `log_axis = True` the multiplicative sequence is the straight line and the additive one bends. Set `log_axis = False` and the roles exchange. A straight line means "constant amount" or "constant factor" depending on the axis, so read the axis first. With `factor = 0.8` the multiplicative line slopes downward on the logarithmic axis and never reaches zero.

# %%
display(Image(filename=str(FIGURES["014_add_vs_multiply.png"])))

# %% [markdown]
# ## Step 4: a logarithm is the answer to "which exponent?"
#
# The cell finds `log_base(target)` without any logarithm function. It keeps a low and a high guess for the exponent, tries the middle, and keeps the half that still contains the answer. This method is called bisection. Then it compares with `math.log`.
#
# **Say it aloud:** "log base two of ten is the exponent that two needs to become ten."
#
# **Predict first:** between which two whole numbers does `log_2(10)` lie? Which is it nearer to?

# %%
base = 2.0             # <- edit me: a base greater than 1
target = 10.0          # <- edit me: a positive number

low, high = -60.0, 60.0
for step in range(1, 61):
    middle = (low + high) / 2
    if base**middle < target:
        low = middle
    else:
        high = middle
    if step in (1, 2, 5, 6, 7, 10, 20, 60):
        print(f"step {step:2d}: the exponent is between {low:.10f} and {high:.10f}")
print("bisection answer :", high)
print("math.log quotient:", math.log(target) / math.log(base))
print("check, base**answer:", base**high)

# %% [markdown]
# **What to notice.** Each step halves the interval, so 60 steps reduce an interval of length 120 to far below float precision. The answer, about 3.3219, is between 3 and 4 because `2**3 = 8` and `2**4 = 16`, and nearer to 3 because 10 is nearer to 8 in the multiplicative sense. Try `target = 0.5`: the answer is -1. Try `target = -1.0`: the search runs to its lower limit, -60, because no exponent gives a negative output. The logarithm does not exist there.

# %%
display(Image(filename=str(FIGURES["014_exp_log_mirror.png"])))

# %% [markdown]
# ## Step 5: the three laws, and the law that does not exist
#
# The cell tests the product, quotient and power laws on two numbers, then tests the false "sum law".
#
# **Say it aloud:** "the log of a product is the sum of the logs; the log of a quotient is the difference; the log of a power brings the exponent down in front."
#
# **Predict first:** with u = 8 and v = 4 in base 2, what are the six numbers in the first three lines? Will the last line show two equal numbers?

# %%
u, v = 8.0, 4.0        # <- edit me: two positive numbers
t = 3.0                # <- edit me: any exponent

print("product :", math.log2(u * v), " against ", math.log2(u) + math.log2(v))
print("quotient:", math.log2(u / v), " against ", math.log2(u) - math.log2(v))
print("power   :", math.log2(u**t), " against ", t * math.log2(u))
print("FALSE sum law:", math.log2(u + v), " against ", math.log2(u) + math.log2(v))

# %% [markdown]
# **What to notice.** The first three lines show equal pairs: 5, 1 and 9. The last shows `log2(12)`, about 3.585, against 5. There is no general rule that turns the logarithm of a sum into the sum of the logarithms. Set `u, v = 2.0, 2.0`: the false law appears to hold, because 2 + 2 equals 2 times 2. One passing test does not confirm a rule.

# %%
display(Image(filename=str(FIGURES["014_log_ruler.png"])))

# %% [markdown]
# ## Step 6: change of base
#
# The cell computes one logarithm three ways: with the quotient of natural logs, with the quotient of base-10 logs, and with the two-argument form of `math.log`.
#
# **Say it aloud:** "log base b of y equals natural log of y over natural log of b."
#
# **Predict first:** `5**3 = 125`, so `log_5(125)` is exactly 3. Will all three lines print `3.0`?

# %%
y, b = 125.0, 5.0      # <- edit me

print("ln(y) / ln(b)       =", repr(math.log(y) / math.log(b)))
print("log10(y) / log10(b) =", repr(math.log10(y) / math.log10(b)))
print("math.log(y, b)      =", repr(math.log(y, b)))
print("ceiling of the first:", math.ceil(math.log(y) / math.log(b)))

# %% [markdown]
# **What to notice.** Two of the routes print `3.0000000000000004`. The error is in the 16th digit after the point (the 17th significant digit), and it is enough to make the ceiling 4 where the true answer is 3. This is why a threshold answer found with a float logarithm must be checked by direct evaluation, as in Step 8.

# %% [markdown]
# ## Step 7: an equation whose algebra creates a false candidate
#
# The cell asks SymPy, a library for exact symbolic algebra, to solve the merged equation `x*(x - 1) = 6`, and then tests each candidate in the original equation `ln(x) + ln(x - 1) = ln(6)`.
#
# **Say it aloud:** "natural log of x, plus natural log of the quantity x minus one, equals natural log of six. Domain: x greater than one."
#
# **Predict first:** the merged equation is a quadratic with two roots. Which root is outside the domain?

# %%
x = sympy.symbols("x")
candidates = sympy.solve(sympy.Eq(x * (x - 1), 6), x)
print("candidates from the merged equation:", candidates)
for candidate in candidates:
    value = int(candidate)
    if value > 1:
        left = math.log(value) + math.log(value - 1)
        print(f"x = {value}: inside the domain; left side {left:.6f}, ln(6) = {math.log(6):.6f}")
    else:
        print(f"x = {value}: outside the domain x > 1; ln({value}) does not exist. Rejected.")

# %% [markdown]
# **What to notice.** The merged equation has the candidates -2 and 3. Only 3 satisfies the original equation. The candidate -2 was created when two logarithms were merged into one: `(-2)*(-3)` is positive although neither factor is.

# %% [markdown]
# ## Step 8: the first whole step that reaches a threshold
#
# For positive `start` and `target` and `factor>1`, with the ratio and checked powers in numeric range, the cell solves `start * factor**k >= target` for the first whole k: a logarithm gives an estimate, the ceiling gives a candidate, and two loops repair the candidate by direct evaluation.
#
# **Say it aloud:** "k is at least log base two of ten; take the ceiling; check that step and the one before."
#
# **Predict first:** for start 100, factor 2, target 1000, what are the values at the answer and one step before it?

# %%
start, factor, target = 100, 2, 1000       # <- edit me: positive start/target, factor > 1; try 1, 5, 125

estimate = math.log(target / start) / math.log(factor)
k = max(0, math.ceil(estimate))
while k > 0 and start * factor**(k - 1) >= target:
    k = k - 1
while start * factor**k < target:
    k = k + 1
print("logarithm estimate:", repr(estimate), "  ceiling:", math.ceil(estimate))
print("answer k =", k)
print("value one step before:", start * factor**(k - 1) if k > 0 else "none", "  value at k:", start * factor**k)

# %% [markdown]
# **What to notice.** For the lesson's example the estimate is 3.32, the answer is 4, and the neighbouring values are 800 and 1600. With `start, factor, target = 1, 5, 125` the ceiling of the estimate is 4 but the answer is 3: the first repair loop corrects the float error seen in Step 6.

# %%
display(Image(filename=str(FIGURES["014_threshold.png"])))

# %% [markdown]
# ## Step 9: compare a product of probabilities with a sum of logs
#
# The cell multiplies `n_tokens` copies of a probability `p`, and separately adds `n_tokens` copies of `ln(p)`. It reports where the float product first becomes exactly zero and draws the sum of logs.
#
# **Say it aloud:** "the log-probability of a sequence is the sum of the log-probabilities of its tokens."
#
# **Predict first:** with p = 0.1, at which length does the product become `0.0`? What is the sum of logs at length 400?

# %%
p = 0.1                # <- edit me: probability given to each token, between 0 and 1
n_tokens = 400         # <- edit me: length of the sequence

product, log_sum, first_zero = 1.0, 0.0, None
sums = []
for n in range(1, n_tokens + 1):
    product = product * p
    log_sum = log_sum + math.log(p)
    sums.append(log_sum)
    if product == 0.0 and first_zero is None:
        first_zero = n
print("float product after", n_tokens, "tokens:", product)
print("first length with product exactly 0.0:", first_zero)
print("sum of logs after", n_tokens, "tokens:", round(log_sum, 4))

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(range(1, n_tokens + 1), sums, color=BLUE, label="sum of log-probabilities")
if first_zero is not None:
    ax.axvline(first_zero, color=RED, linestyle="--", label=f"float product is 0.0 from n = {first_zero}")
ax.set_xlabel("number of tokens n")
ax.set_ylabel("sum of ln(p)")
ax.set_title("The sum of logs stays an ordinary number")
ax.legend()
ax.grid(True, alpha=0.3)
plt.show()

# %% [markdown]
# **What to notice.** With p = 0.1 the product is exactly zero from 324 tokens on, while the sum of logs reaches -921.034 with no difficulty. Set `p = 0.5` and `n_tokens = 1200`: the zero arrives at 1075. Set `p = 0.9` and `n_tokens = 20000`: `first_zero` stays `None` and the product is stuck at `2.5e-323`, a value that is wrong by hundreds of orders of magnitude. The lesson's small investigation explains both.

# %%
display(Image(filename=str(FIGURES["014_underflow.png"])))

# %% [markdown]
# ## Step 10: softmax and cross-entropy from logits
#
# The cell turns a list of logits (scores) into probabilities with the softmax and computes the cross-entropy loss two ways: from the probability, and as log-sum-exp minus the correct logit.
#
# **Say it aloud:** "p one equals e to the z one, over the sum of e to the z's. The loss is minus the natural log of the probability of the correct class."
#
# **Predict first:** for logits 2, 1, 0 with the first class correct, estimate the three probabilities and the loss. Then predict the loss if the third class were the correct one.

# %%
logits = [2.0, 1.0, 0.0]      # <- edit me: one score per class
correct = 0                    # <- edit me: position of the correct class, counted from 0

exps = [math.exp(z) for z in logits]
total = sum(exps)
probs = [value / total for value in exps]
print("e**z   :", [round(value, 4) for value in exps])
print("softmax:", [round(q, 4) for q in probs], " sum:", round(sum(probs), 12))
print("loss = -ln(p_correct)              :", round(-math.log(probs[correct]), 6))
print("loss = ln(sum e**z) - z_correct    :", round(math.log(total) - logits[correct], 6))
print("uniform-guess loss ln(n)           :", round(math.log(len(logits)), 6))

# %% [markdown]
# **What to notice.** The probabilities are about 0.665, 0.245 and 0.090 and the loss is 0.4076 by both routes. With `correct = 2` the loss is 2.4076, above the uniform-guess loss 1.0986: a confident wrong model does worse than guessing. Add 100 to every logit: nothing changes, because only differences between logits matter.

# %%
display(Image(filename=str(FIGURES["014_neg_log.png"])))

# %% [markdown]
# ## Step 11: the same calculation when the logits are large
#
# The cell tries the direct formula on large logits, catches the error, and then uses the stable route: subtract the largest logit before any exponential.
#
# **Say it aloud:** "subtract the maximum, exponentiate, sum, take the log; subtract that log from each shifted score."
#
# **Predict first:** the logits 1000, 999, 998 differ from 2, 1, 0 by a constant. What should the three log-probabilities be?

# %%
logits = [1000.0, 999.0, 998.0]     # <- edit me

try:
    print([math.exp(z) for z in logits])
except OverflowError as error:
    print("direct formula:", type(error).__name__, error)

biggest = max(logits)
shifted = [z - biggest for z in logits]
log_total = math.log(sum(math.exp(z) for z in shifted))
log_sum_exp = biggest + log_total
log_probs = [z - log_total for z in shifted]
print("log-sum-exp      :", log_sum_exp)
print("log-probabilities:", [round(value, 4) for value in log_probs])
print("NumPy, same route:", np.round(np.array(logits) - biggest - np.log(np.sum(np.exp(np.array(logits) - biggest))), 4))

# %% [markdown]
# **What to notice.** `math.exp(1000.0)` raises `OverflowError`. The stable route gives -0.4076, -1.4076 and -2.4076, the same log-probabilities as for the logits 2, 1, 0. No probability was formed and nothing overflowed. Try `[1e17, 1e17, 1e17]`: each log-probability is `-ln(3)`, about -1.0986. Adding the maximum back before the final subtraction would lose that term and give three zeros. The displayed log-sum-exp can lose the small correction; the log-probabilities retain it.

# %% [markdown]
# ## Step 12: perplexity
#
# The cell computes the mean loss per token in bits and in nats, and the perplexity from each.
#
# **Say it aloud:** "perplexity is e to the mean negative log-probability per token."
#
# **Predict first:** for the probabilities 1/2, 1/4, 1/8, 1/2, what is the mean loss in bits? Will the two perplexities differ?

# %%
probs = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 8), Fraction(1, 2)]    # <- edit me

mean_bits = sum(-math.log2(q) for q in probs) / len(probs)
mean_nats = sum(-math.log(q) for q in probs) / len(probs)
print("mean loss:", mean_bits, "bits  =", round(mean_nats, 6), "nats")
print("perplexity from bits, 2**mean  :", 2**mean_bits)
print("perplexity from nats, exp(mean):", math.exp(mean_nats))
print("nats / bits =", mean_nats / mean_bits, "  ln 2 =", math.log(2))

# %% [markdown]
# **What to notice.** The mean loss is 1.75 bits or 1.2130 nats: two numbers for the same thing, related by the factor `ln 2`. The perplexity, 3.3636, is the same either way, as long as the power uses the same base as the logarithm. Replace every probability by `Fraction(1, 10)`: the perplexity is 10, the number of equally likely choices.

# %% [markdown]
# ## Step 13: a learning-rate schedule on logarithmic axes
#
# The cell evaluates the Transformer schedule and draws it with both axes logarithmic. The learning rate scales a training update. `step` counts updates, `warmup` is the number of updates during the rising phase, and `d_model` is the number of coordinates representing each token.
#
# **Say it aloud:** "the rate rises in proportion to the step during warm-up, then falls in proportion to one over the square root of the step."
#
# **Predict first:** if the step is multiplied by 4 after warm-up, by what factor does the rate change? What will the curve look like on doubly logarithmic axes?

# %%
warmup = 4000          # <- edit me: number of warm-up steps
d_model = 512          # <- edit me


def noam_lr(step):
    return d_model**-0.5 * min(step**-0.5, step * warmup**-1.5)


for step in (1, warmup // 4, warmup, 4 * warmup, 16 * warmup):
    print(f"step {step:6d}: lr = {noam_lr(step):.3e}")
print("lr(4*warmup) / lr(warmup) =", noam_lr(4 * warmup) / noam_lr(warmup))

steps = np.unique(np.round(np.logspace(0, 5, 300)).astype(int))
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.loglog(steps, [noam_lr(int(s)) for s in steps], color=BLUE)
ax.plot([warmup], [noam_lr(warmup)], marker="s", color=RED, label=f"peak at step {warmup}")
ax.set_xlabel("step (logarithmic axis)")
ax.set_ylabel("learning rate (logarithmic axis)")
ax.set_title("Two power laws are two straight lines")
ax.legend()
ax.grid(True, which="both", alpha=0.3)
plt.show()

# %% [markdown]
# **What to notice.** Four times the step gives half the rate: `4**-0.5 = 1/2`. On doubly logarithmic axes the schedule is two straight lines, with slope 1 and then slope -1/2. The slopes are the exponents. Change `warmup` to 1000: the corner moves left and the peak is higher, because a shorter warm-up reaches `step**-0.5` at a smaller step.

# %%
display(Image(filename=str(FIGURES["014_schedule.png"])))

# %% [markdown]
# ## Step 14: closeness, and logarithms near 1
#
# The cell undoes a logarithm with an exponential and compares the result with the original, then shows `math.log1p`.
#
# **Say it aloud:** "math dot is-close: true when the difference is at most the relative tolerance times the larger size."
#
# **Predict first:** is `math.exp(math.log(5))` equal to `5.0` with `==`? Is `1 - 1e-17` equal to `1.0`?

# %%
y = 5.0                # <- edit me: a positive number
back = math.exp(math.log(y))
print("exp(log(y)) =", repr(back), "  == y:", back == y, "  isclose:", math.isclose(back, y, rel_tol=1e-12, abs_tol=0.0))

tiny = 1e-17           # <- edit me: a tiny probability
print("1 - tiny == 1.0 :", 1 - tiny == 1.0)
print("math.log(1 - tiny) =", math.log(1 - tiny))
print("math.log1p(-tiny)  =", math.log1p(-tiny))

# %% [markdown]
# **What to notice.** The round trip gives `4.999999999999999`, which fails `==` and passes `isclose`. And `1 - 1e-17` is exactly `1.0` as a float, so its logarithm is `0.0`; `math.log1p(-tiny)` keeps the answer, `-1e-17`.

# %% [markdown]
# ## Try it
#
# Five exercises. Work each on paper first, then run the answer cell.

# %% [markdown]
# ### Try it 1
# Using only the four-decimal approximations `log10(2) ≈ 0.3010` and `log10(3) ≈ 0.4771`, estimate `log10(12)`, `log10(0.75)` and `log10(5000)`.

# %%
# Worked answer 1: 12 = 2*2*3, 0.75 = 3/(2*2), 5000 = 10000/2.
l2, l3 = 0.3010, 0.4771
print("log10(12)   by hand", round(2 * l2 + l3, 4), "  library", round(math.log10(12), 4))
print("log10(0.75) by hand", round(l3 - 2 * l2, 4), " library", round(math.log10(0.75), 4))
print("log10(5000) by hand", round(4 - l2, 4), "  library", round(math.log10(5000), 4))

# %% [markdown]
# ### Try it 2
# Solve `log_3(x + 1) + log_3(x - 1) = 1` over the real numbers. State the domain first.

# %%
# Worked answer 2: domain x > 1. Merge: log_3((x+1)(x-1)) = 1, so x**2 - 1 = 3, so x = 2 or x = -2.
# Only x = 2 is in the domain.
for candidate in (2, -2):
    if candidate > 1:
        print(candidate, "in the domain; left side =", math.log(candidate + 1, 3) + math.log(candidate - 1, 3))
    else:
        print(candidate, "outside the domain x > 1: rejected")

# %% [markdown]
# ### Try it 3
# A quantity starts at 5 and triples at each step. Find the first whole step at which it is at least 1000. Then: a quantity starts at 1000 and loses 10% at each step. Find the first whole step at which it is at most 100.

# %%
# Worked answer 3: 3**k >= 200 gives k >= ln(200)/ln(3) = 4.82..., so k = 5 (405 then 1215).
# 0.9**k <= 0.1 gives k >= ln(0.1)/ln(0.9) = 21.85... (direction reversed: ln(0.9) is negative), so k = 22.
print("growth estimate:", math.log(200) / math.log(3), " values at 4 and 5:", 5 * 3**4, 5 * 3**5)
print("decay estimate :", math.log(0.1) / math.log(0.9), " values at 21 and 22:", round(1000 * 0.9**21, 3), round(1000 * 0.9**22, 3))

# %% [markdown]
# ### Try it 4
# A model gives the four tokens of a sentence the probabilities 0.25, 0.5, 0.1 and 0.2. Compute the log-probability of the sentence (natural log), the mean loss per token, and the perplexity.

# %%
# Worked answer 4: the product is 0.25*0.5*0.1*0.2 = 0.0025, so the log-probability is ln(0.0025).
# Mean loss = -ln(0.0025)/4, and the perplexity is (1/0.0025)**(1/4) = 400**0.25 = sqrt(20).
probs = [0.25, 0.5, 0.1, 0.2]
log_prob = sum(math.log(q) for q in probs)
print("log-probability:", round(log_prob, 4), "  ln(0.0025) =", round(math.log(0.0025), 4))
print("mean loss:", round(-log_prob / 4, 4), "nats")
print("perplexity:", round(math.exp(-log_prob / 4), 4), "  sqrt(20) =", round(math.sqrt(20), 4))

# %% [markdown]
# ### Try it 5
# The logits are `[0.0, 0.0, 800.0]`. Compute the log-probability of each class without overflow. Which bound of `max <= log-sum-exp <= max + ln(n)` is nearly reached?

# %%
# Worked answer 5: subtract the maximum, 800. The shifted logits are -800, -800, 0.
# exp(-800) is 0.0 as a float, so the sum is 1.0, the log-sum-exp is 800.0, and the log-probabilities are -800, -800, 0.
logits = [0.0, 0.0, 800.0]
biggest = max(logits)
shifted = [z - biggest for z in logits]
total = sum(math.exp(z) for z in shifted)
log_total = math.log(total)
log_sum_exp = biggest + log_total
print("sum of shifted exponentials:", total)
print("log-sum-exp:", log_sum_exp, "  bounds:", biggest, "and", round(biggest + math.log(3), 4))
print("log-probabilities:", [z - log_total for z in shifted])

# %% [markdown]
# **What to notice in the answers.** In answer 3 the decay inequality reverses when it is divided by the negative number `ln(0.9)`. In answer 5 the lower bound is reached to float precision: one logit is so far above the others that the log-sum-exp equals the maximum, and the loss for that class is zero. The log-probabilities -800 are ordinary floats, although the probabilities they stand for, `e**-800`, are too small for any float. The last cell removes the temporary folder.

# %%
TMP.cleanup()
print("temporary folder removed")
