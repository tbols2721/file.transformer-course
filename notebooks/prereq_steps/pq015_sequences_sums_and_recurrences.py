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
# # Notebook pq015: Sequences, sums and recurrences, step by step
#
# Companion to [lesson 015](../../prereq/lessons/02_algebra/015_sequences_sums_and_recurrences.md). It follows the lesson in the same order. Use it as a workbench: change a number, predict, run, compare.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper before you run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value you can change is marked `# <- edit me`.
#
# **Run time:** a few seconds on a laptop CPU. The notebook uses the standard library, NumPy and Matplotlib. Figures are drawn into a temporary folder that is deleted at the end; nothing else is written to disk.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the libraries and finds the lesson's figure script `code/prereq_steps/figures/f015.py` by walking up from the current folder. The helper `show(name)` draws the lesson's figures into a temporary folder and displays one of them.
#
# **Say it aloud:** "from fractions import Fraction" makes exact fractions available; "import numpy as np" loads the array library under the short name np.
#
# **Predict first:** this cell prints one line. Which five figure names do you expect, given the lesson's five pictures?

# %%
import importlib.util
import io
import math
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display

here = Path.cwd()
script = None
for folder in [here, *here.parents]:
    candidate = folder / "code" / "prereq_steps" / "figures" / "f015.py"
    if candidate.exists():
        script = candidate
        break
spec = importlib.util.spec_from_file_location("f015", script)
f015 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f015)

tmp = tempfile.TemporaryDirectory(prefix="pq015_")
figure_paths = {p.name: p for p in f015.make(Path(tmp.name))}


# The figure script selects a drawing backend that does not open windows, so this
# notebook shows each of its own plots with show_figure(fig): it renders the figure
# to PNG bytes in memory and displays them.


def show_figure(fig):
    """Display a Matplotlib figure made in this notebook, then close it."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    display(Image(data=buffer.getvalue()))


def show(name):
    """Display one of the lesson's figures, drawn a moment ago by the figure script."""
    display(Image(filename=str(figure_paths[name])))


print(sorted(figure_paths))

# %% [markdown]
# **What to notice.** The five names are the five pictures of the lesson. They were drawn now, by the same script that made the lesson's files, so the notebook and the lesson cannot drift apart.

# %% [markdown]
# ## Step 1: an index selects a term
#
# The cell computes the first terms of an arithmetic sequence twice: with the explicit rule `a_n = a_0 + n*d` and with the recurrence `a_(n+1) = a_n + d`.
#
# **Say it aloud:** "a sub n equals a sub zero plus n times d" (explicit rule). "The next term equals the current term plus d" (recurrence).
#
# **Predict first:** with `a_0 = 3`, `d = 2`, `count = 4`, write the two lists. Then predict what the name `a` holds after the loop.

# %%
a_0 = 3      # <- edit me: the first term
d = 2        # <- edit me: the common difference
count = 4    # <- edit me: how many terms to list

explicit = []
for n in range(count):
    explicit.append(a_0 + n * d)

recurrence = []
a = a_0
for n in range(count):
    recurrence.append(a)
    a = a + d

print("explicit rule:", explicit)
print("recurrence   :", recurrence)
print("after the loop a holds", a, "= the term at index", count)

# %% [markdown]
# **What to notice.** The two lists are equal. The loop appended before it updated, so after `count` passes the name `a` holds the term at index `count`, which was never appended. Change `d` to a negative number and to 0 and predict again.

# %% [markdown]
# ### The lesson's picture of an index and its terms
#
# **Say it aloud:** "the horizontal axis is the index, the vertical axis is the term".
#
# **Predict first:** in the right panel the terms are 80, 40, 20, 10. Are the vertical drops between neighbours equal?

# %%
show("015_index_and_terms.png")

# %% [markdown]
# **What to notice.** The arithmetic panel climbs by equal steps. The geometric panel drops by 40, then 20, then 10: equal factors, not equal steps.

# %% [markdown]
# ## Step 2: a geometric sequence with exact fractions
#
# The cell lists the terms `a_0 * r**n` and tests the list for a constant difference and a constant ratio.
# `[a_0 * r**n for n in range(count)]` is a list comprehension: evaluate
# `a_0 * r**n` for each index n and collect the results in a new list.
# Python uses `0**0 == 1`, so even at r = 0 the first entry is `a_0`.
#
# **Say it aloud:** "a sub n equals a sub zero times r to the n".
#
# **Predict first:** for `a_0 = 80`, `r = 1/2`, write five terms, their differences and their ratios. Then predict the signs of the terms for `r = -1/2`.

# %%
a_0 = Fraction(80)     # <- edit me
r = Fraction(1, 2)     # <- edit me: try Fraction(-1, 2), Fraction(3), Fraction(1)
count = 5              # <- edit me

terms = [a_0 * r**n for n in range(count)]
differences = [terms[n + 1] - terms[n] for n in range(count - 1)]
print("terms      :", [str(t) for t in terms])
print("differences:", [str(x) for x in differences])
if all(t != 0 for t in terms):
    ratios = [terms[n + 1] / terms[n] for n in range(count - 1)]
    print("ratios     :", [str(x) for x in ratios])
else:
    print("ratios     : not computed, because a term is zero")

# %% [markdown]
# **What to notice.** When no term is zero, the ratios are all equal to `r`. For a nonzero start and at least three terms, the differences are constant only when `r = 1`; a zero start also gives constant differences. A negative ratio alternates the signs of nonzero terms. The cell refuses to divide when a term is zero.

# %% [markdown]
# ## Step 3: sigma notation is a loop
#
# The cell evaluates `Σ_{k=lower}^{upper} (3 + 2k)` with a loop and counts the terms.
#
# **Say it aloud:** "the sum of three plus two k as k runs from lower through upper". The upper bound is included, so the Python stopping point is `upper + 1`.
#
# **Predict first:** for `lower = 0`, `upper = 3`: how many terms, and what total? Then for `lower = 2`, `upper = 5`.

# %%
lower = 0    # <- edit me
upper = 3    # <- edit me

total = 0
for k in range(lower, upper + 1):
    term = 3 + 2 * k
    total = total + term
    print("k =", k, " term =", term, " total so far =", total)
print("number of terms:", max(0, upper - lower + 1), " check with len:", len(range(lower, upper + 1)))
print("sum:", total)

# %% [markdown]
# **What to notice.** For `lower <= upper`, the number of terms is `upper - lower + 1`. Otherwise it is zero: no index can be at least lower and at most upper. `max(0, upper - lower + 1)` covers both cases. With `lower = 0`, `upper = 3` the total is 24. Set `upper` below `lower` (for example `lower = 5`, `upper = 2`): the loop body never runs and the total is 0, the empty sum.

# %% [markdown]
# ## Step 4: the arithmetic sum, forward and backward
#
# The cell writes the terms forward and backward, adds them position by position, and compares the loop total with the formula `n*(first + last)/2`.
#
# **Say it aloud:** "the number of terms times the quantity first plus last, all divided by two".
#
# **Predict first:** for `a_0 = 3`, `d = 2`, `n = 4`: what is every pair total? What is the sum?

# %%
a_0 = 3    # <- edit me
d = 2      # <- edit me
n = 4      # <- edit me: at least 1

forward = [a_0 + k * d for k in range(n)]
backward = list(reversed(forward))
pairs = [forward[k] + backward[k] for k in range(n)]
print("forward :", forward)
print("backward:", backward)
print("pairs   :", pairs)
print("loop sum:", sum(forward), "  formula:", Fraction(n * (forward[0] + forward[-1]), 2))

# %% [markdown]
# **What to notice.** Every pair total is the same number, first plus last. Two copies of the sum make `n` equal pairs, so the sum is half of `n` times that number. Try `n = 100`, `a_0 = 1`, `d = 1` and predict the famous answer first.

# %%
show("015_arithmetic_pairing.png")

# %% [markdown]
# **What to notice.** Blue bars are the sum forward and hatched orange bars are the sum backward. Every row has length 12, so the rectangle has area 4 × 12 = 48 and one copy of the sum is 24.

# %% [markdown]
# ## Step 5: the geometric sum, multiply and subtract
#
# The cell builds the terms of `G_n = 1 + r + ... + r**(n-1)`, the terms of `r*G_n`, and shows that their difference is `1 - r**n`. Then it uses the quotient formula, with the case `r = 1` handled separately.
#
# **Say it aloud:** "G sub n equals the quantity one minus r to the n, divided by the quantity one minus r, for r not equal to one".
#
# **Predict first:** for `r = 1/2`, `n = 4`: write both rows of terms, the difference, and `G_n`. Then predict what happens for `r = 1`.

# %%
r = Fraction(1, 2)    # <- edit me: try Fraction(1), Fraction(-3), Fraction(2)
n = 4                 # <- edit me: at least 1

G_terms = [r**k for k in range(n)]
rG_terms = [r * t for t in G_terms]
G = sum(G_terms)
print("terms of G_n  :", [str(t) for t in G_terms])
print("terms of r*G_n:", [str(t) for t in rG_terms])
print("G_n - r*G_n =", G - r * G, "   1 - r^n =", 1 - r**n)
if r == 1:
    print("r = 1: the quotient formula would divide by zero; the direct sum is n =", n)
else:
    print("formula:", (1 - r**n) / (1 - r), "  direct sum:", G)

# %% [markdown]
# **What to notice.** The second row is the first row shifted one place. All shared terms cancel in the subtraction; only `1` and `r**n` remain. With `r = 1` the cell takes the direct sum, because `1 - r` is zero.

# %%
show("015_geometric_bar.png")

# %% [markdown]
# **What to notice.** Each piece is half of the gap that was left. After four pieces the gap to 160 is 10.

# %% [markdown]
# ## Step 6: partial sums, the limit and the tail (a plot you can change)
#
# The cell computes the partial sums of `a + a*r + a*r**2 + ...` exactly, prints the gap to the limit when `|r| < 1`, and plots the partial sums.
#
# **Say it aloud:** "the sum from k equals zero to infinity of a r to the k equals a divided by the quantity one minus r, when the absolute value of r is less than one". The infinite sum is the limit of the partial sums.
#
# **Predict first:** for `a = 80`, `r = 1/2`: what is the limit, and what is the gap after 4 terms? Then sketch what the plot looks like for `r = -1/2` and for `r = -1`.

# %%
a = Fraction(80)      # <- edit me
r = Fraction(1, 2)    # <- edit me: try Fraction(-1, 2), Fraction(-1), Fraction(9, 10), Fraction(11, 10)
count = 12            # <- edit me: how many partial sums

sums = []
total = Fraction(0)
term = a
for n in range(count):
    total = total + term
    term = r * term
    sums.append(total)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(range(1, count + 1), [float(s) for s in sums], "o:", color="#0072B2", label="partial sum $S_n$")
if abs(r) < 1:
    limit = a / (1 - r)
    ax.axhline(float(limit), color="black", linestyle="--", label=f"limit = {float(limit):.4g}")
    print("limit a/(1-r) =", limit)
    for n in [1, 2, 4, 8]:
        if n <= count:
            print("n =", n, " S_n =", sums[n - 1], " gap =", limit - sums[n - 1], " tail formula =", a * r**n / (1 - r))
else:
    print("|r| >= 1: the partial sums have no limit (unless a = 0)")
ax.set_xlabel("n = number of terms added")
ax.set_ylabel("partial sum $S_n$")
ax.set_title(f"Partial sums for a = {a}, r = {r}")
ax.legend()
show_figure(fig)

# %% [markdown]
# **What to notice.** For `|r| < 1` the markers close in on the dashed line and the printed gap equals the tail formula `a*r**n/(1-r)` exactly. For `r = -1` the markers alternate and no line is drawn. For `r = 11/10` they grow without bound.

# %%
show("015_partial_sums.png")

# %% [markdown]
# **What to notice.** These are the lesson's three cases side by side: a limit approached from below, a limit approached from both sides, and no limit.

# %% [markdown]
# ## Step 7: the recurrence `x_(n+1) = r*x_n + b`, its fixed point and its deviation
#
# The cell iterates the rule, computes the fixed point `b/(1-r)` when `r != 1`, and prints the deviation `x_n - x*` next to the prediction `r**n * (x_0 - x*)`.
#
# **Say it aloud:** "the next value equals r times the current value plus b". "for r not equal to one, x star equals b divided by the quantity one minus r".
#
# **Predict first:** for `r = 1/2`, `b = 2`, `x_0 = 0`: write `x_1`, `x_2`, `x_3`, the fixed point, and the three deviations. Then predict what changes for `r = 2`, `b = 1`, `x_0 = 1`.

# %%
r = Fraction(1, 2)    # <- edit me: try Fraction(2) with b = Fraction(1), x_0 = Fraction(1)
b = Fraction(2)       # <- edit me
x_0 = Fraction(0)     # <- edit me
steps = 6             # <- edit me

if r == 1:
    print("r = 1: every value is fixed" if b == 0 else "r = 1, b != 0: no fixed point; x_n = x_0 + n*b")
    fixed = None
else:
    fixed = b / (1 - r)
    print("fixed point:", fixed, "  check r*fixed + b =", r * fixed + b)

x = x_0
for n in range(steps):
    if fixed is None:
        print("n =", n, " x_n =", x)
    else:
        print("n =", n, " x_n =", x, " deviation =", x - fixed, " predicted =", r**n * (x_0 - fixed))
    x = r * x + b

# %% [markdown]
# **What to notice.** The deviation column and the predicted column agree. The signed deviation is multiplied by `r`, while its absolute value, the distance, is multiplied by `|r|`. For a nonzero initial deviation and `0 < |r| < 1`, the distance tends to zero but never reaches it in exact arithmetic. At r = 0 it reaches zero after one update. A start at a fixed point stays there for any r. With `r = 2`, `b = 1`, the fixed point is −1 and each nonzero distance doubles. For r = 1 and b = 0 every start stays fixed.

# %%
show("015_fixed_point.png")

# %% [markdown]
# **What to notice.** Left: two different starts close in on the fixed point 4. Right: two starts 0.01 away from the fixed point −1 move away from it.

# %% [markdown]
# ## Step 8: trace the loop, and see what the order of assignments does
#
# The cell runs the lesson's accumulation loop and prints the state after each pass. A switch reverses the two assignments.
#
# **Say it aloud:** "total becomes total plus term; term becomes term divided by two".
#
# **Predict first:** write the four `(total, term)` pairs for the correct order. Then write them for the reversed order.

# %%
add_first = True    # <- edit me: False runs the two assignments in the wrong order
passes = 4          # <- edit me

term = Fraction(80)
total = Fraction(0)
for step in range(passes):
    if add_first:
        total = total + term
        term = term / 2
    else:
        term = term / 2
        total = total + term
    print("after pass", step + 1, ": total =", total, " term =", term)
print("final total:", total, "  final term:", term)

# %% [markdown]
# **What to notice.** Correct order: (80, 40), (120, 20), (140, 10), (150, 5). Reversed order: (40, 40), (60, 20), (70, 10), (75, 5): the term 80 is never added and the term 5 is. After the first pass the total must equal the first term; that one check finds the mistake.

# %% [markdown]
# ## Step 9: the same sum in NumPy, and a moving average you can change
#
# NumPy integer sums are exact within the integer type's range but can overflow; floats can round.
# The cell computes the terms and running totals with NumPy arrays, then runs the moving average `m <- beta*m + (1-beta)*g` with constant input `g` and plots it against the prediction `g*(1 - beta**t)`.
# `<-` means “becomes”: read the old value on the right, then assign the new value on the left.
# The Greek letter β is read “beta”.
#
# **Say it aloud:** "np dot cumsum of terms" gives the running totals. "m becomes beta times m plus the quantity one minus beta, times g".
#
# **Predict first:** for `beta = 0.9` and `g = 1`: what is `m` after 1 step? After how many steps is `m` within 1% of `g`: about 10, or about 44?

# %%
beta = 0.9     # <- edit me: try 0.5, 0.99
g = 1.0        # <- edit me
steps = 60     # <- edit me

k = np.arange(4)
terms = 80 * 0.5**k
print("terms:", terms, " np.sum:", np.sum(terms), " np.cumsum:", np.cumsum(terms))

m = 0.0
history = []
for t in range(1, steps + 1):
    m = beta * m + (1 - beta) * g
    history.append(m)
history = np.array(history)
t = np.arange(1, steps + 1)
predicted = g * (1 - beta**t)
print("the loop and g*(1 - beta**t) agree to 1e-12:", float(np.max(np.abs(history - predicted))) < 1e-12)
within = np.nonzero(np.abs(g - history) <= 0.01 * abs(g))[0]
print("m after 1 step:", round(float(history[0]), 6))
print("first step within 1% of g:", int(t[within[0]]) if len(within) else "not within the steps shown")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(t, history, "o", markersize=4, color="#0072B2", label="moving average m (loop)")
ax.plot(t, predicted, "-", color="#D55E00", linewidth=1, label="g(1 − beta^t) (formula)")
ax.axhline(g, color="black", linestyle="--", label="fixed point g")
ax.axvline(1 / (1 - beta), color="#555555", linestyle=":", label="window 1/(1 − beta)")
ax.set_xlabel("step t")
ax.set_ylabel("moving average m")
ax.set_title(f"A moving average approaches its fixed point (beta = {beta})")
ax.legend()
show_figure(fig)

# %% [markdown]
# **What to notice.** The loop and the formula agree. After one step `m` is only `(1 - beta)*g`. At the dotted "window" line the average has covered only about 65% of the distance; it needs about 44 steps to be within 1% when `beta = 0.9`. This is the bias that Adam's correction `m/(1 - beta**t)` removes.

# %% [markdown]
# ## Try it 1
#
# Find `5 + 9 + 13 + ... + 41` by hand: count the terms first, then use the pairing formula. Then run the answer cell.

# %%
first, last, d = 5, 41, 4
n = (last - first) // d + 1
print("number of terms:", n)
print("formula n*(first+last)/2:", n * (first + last) // 2)
print("loop:", sum(range(first, last + 1, d)))

# %% [markdown]
# **Worked answer.** The difference is 4. Increments: (41 − 5)/4 = 9, so there are 10 terms. First plus last is 46. The sum is 10 × 46 / 2 = 230, and the loop agrees.

# %% [markdown]
# ## Try it 2
#
# Find `2 + 6 + 18 + 54 + 162 + 486` with the geometric formula. State a, r and n first.

# %%
a, r, n = Fraction(2), Fraction(3), 6
print("formula a*(1 - r^n)/(1 - r):", a * (1 - r**n) / (1 - r))
print("loop:", sum(a * r**k for k in range(n)))

# %% [markdown]
# **Worked answer.** a = 2, r = 3, n = 6. `3**6 = 729`. The sum is 2 × (1 − 729)/(1 − 3) = 2 × (−728)/(−2) = 728.

# %% [markdown]
# ## Try it 3
#
# For a = 5 and r = 1/5, find the infinite sum and the smallest n for which the tail is below 1/1000.

# %%
a, r = Fraction(5), Fraction(1, 5)
limit = a / (1 - r)
print("limit:", limit)
n = 0
while a * r**n / (1 - r) >= Fraction(1, 1000):
    n = n + 1
print("smallest n with tail below 1/1000:", n)
print("tail there:", a * r**n / (1 - r), "  tail one step earlier:", a * r**(n - 1) / (1 - r))
print("log check, log(6250)/log(5):", round(math.log(6250) / math.log(5), 3))

# %% [markdown]
# **Worked answer.** The limit is 5/(4/5) = 25/4. The tail after n terms is (25/4)(1/5)^n. It is below 1/1000 when 5^n > 6250, which is n > log(6250)/log(5) ≈ 5.43, so n = 6. At n = 6 the tail is 1/2500; at n = 5 it is 1/500, which is not below 1/1000.

# %% [markdown]
# ## Try it 4
#
# For `x_0 = 10`, `x_(n+1) = -x_n/2 + 3`: find the fixed point, the first four terms, and decide whether the sequence converges to the fixed point.

# %%
r, b, x = Fraction(-1, 2), Fraction(3), Fraction(10)
fixed = b / (1 - r)
print("fixed point:", fixed)
for n in range(5):
    print("n =", n, " x_n =", x, " deviation =", x - fixed)
    x = r * x + b

# %% [markdown]
# **Worked answer.** The fixed point is 3/(3/2) = 2. The terms are 10, −2, 4, 1, 5/2. The deviations are 8, −4, 2, −1, 1/2: each is −1/2 times the one before. Since |r| = 1/2 < 1, the sequence converges to 2, alternating sides.

# %% [markdown]
# ## Try it 5
#
# Translate `Σ_{k=1}^{5} k**2` into a loop with an accumulator. Predict the total, and predict what `range(1, 5)` would give instead.

# %%
total = 0
for k in range(1, 6):
    total = total + k**2
print("range(1, 6):", total)

wrong = 0
for k in range(1, 5):
    wrong = wrong + k**2
print("range(1, 5):", wrong, " (the term 25 is missing)")

tmp.cleanup()

# %% [markdown]
# **Worked answer.** 1 + 4 + 9 + 16 + 25 = 55. The upper bound 5 is included in the sigma, so the stopping point of `range` is 6. `range(1, 5)` stops before 5 and gives 30. The last line of the cell deletes the temporary folder that held the figures.
