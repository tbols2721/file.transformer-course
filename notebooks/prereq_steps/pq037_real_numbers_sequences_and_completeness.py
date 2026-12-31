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
# # Prereq 037 workbench: real numbers, sequences and completeness
#
# Companion to [lesson 037](../../prereq/lessons/05_calculus/037_real_numbers_sequences_and_completeness.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: a claimed upper bound, the tolerance ε in the convergence game, the sequence and its claimed limit, a claimed limit and threshold for `(-1)^n`, the window of the halving search, the number of harmonic terms. Change one value, predict the new output, run again.
#
# **Scope.** A cell can test finitely many indices. The lesson's proofs cover all of them. Each "What to notice" says which of the two a result is.
#
# **Run time:** a few seconds. The only files written are pictures inside a temporary folder that is removed at the end.

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the tools. `Fraction` is exact arithmetic. `numpy` is the array library. The lesson's figures are drawn by `code/prereq_steps/figures/f037.py`; the cell loads that file by its path so that the notebook can redraw the pictures from your numbers.
#
# **Say it aloud:** "from fractions import Fraction" makes the name `Fraction` available.
#
# **Predict first:** the cell prints the names of the figure functions it found. How many figures does the lesson show?

# %%
import importlib.util
import math
import shutil
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f037.py"
spec = importlib.util.spec_from_file_location("f037", script)
f037 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f037)

TMP = Path(tempfile.mkdtemp(prefix="pq037_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__.strip("_") + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


print(sorted(name.strip("_") for name in dir(f037) if name.startswith("_") and not name.startswith("__")))

# %% [markdown]
# **What to notice.** Seven figure functions. `show(f037._epsilon_band, eps_list=(0.5, 0.05))` draws one of them with the numbers you give. Nothing was drawn yet.

# %% [markdown]
# ## Step 1: a supremum that is not a maximum
#
# The set is `S = (0, 1)`. The cell takes a claimed upper bound `U` stored as a `Fraction` below 1 and produces an exact member of `S` that is greater than `U`, then draws the number line. Keep the input as a `Fraction`: a float midpoint can round to the excluded endpoint 1.
#
# **Say it aloud:** "the supremum of S is the least upper bound of S: an upper bound, and nothing smaller is one."
#
# **Predict first:** for `U = Fraction(9, 10)`, which member does the midpoint rule return? Is there any `Fraction` input `U < 1` for which the rule fails?

# %%
U = Fraction(9, 10)   # <- edit me: any Fraction below 1, for example Fraction(-3) or Fraction(999, 1000)


def member_above(U):
    """For a Fraction input U < 1, return an exact Fraction s with 0 < s < 1 and s > U."""
    start = max(U, Fraction(1, 2))
    return (start + 1) / 2


s = member_above(U)
print("claimed bound U =", U)
print("member s =", s, "  s > U:", s > U, "  0 < s < 1:", 0 < s < 1)
show(f037._supremum, claimed=float(U) if U > Fraction(-3, 10) else -0.3)

# %% [markdown]
# **What to notice.** The exact member exceeds the claimed bound for every `Fraction` input `U < 1`. For the displayed input, the square is to the right of the triangle. The picture uses float coordinates; very close points can overlap, so use the printed exact fractions and comparisons to check membership. That is "Job 2" of the lesson: no number below 1 is an upper bound. One run tests one `U`; the lesson's steps 9 to 14 cover every real `U < 1`. (For a `U` far to the left the picture pins the triangle at −0.3 so that it stays on the page; the printed numbers are exact.)

# %% [markdown]
# ## Step 2: the threshold N, and where floats stop behaving like real numbers
#
# The Archimedean property says: for every ε > 0 some positive integer `N` has `1/N < ε`. The cell computes one such `N` exactly. Then it adds 1.0 to a large float.
#
# **Before running.** A normal finite float has an implicit leading 1 in its binary significand (the significant part). Binary64 stores 52 fraction bits, giving 53 significant bits for normal values. Positive subnormal values lie between zero and the smallest positive normal value. They have leading bit 0 and a fixed scale `2^(−1022)`, so their leading zeros reduce their precision. Zero is separate. See the lesson's NumPy `finfo` source.
#
# **Say it aloud:** "N is floor of one over epsilon, plus one."
#
# **Predict first:** `N` for ε = 3/1000? And is `float(2**53) + 1.0` larger than `float(2**53)`?

# %%
eps = Fraction(3, 1000)   # <- edit me: any positive Fraction

N = math.floor(1 / eps) + 1
print("eps =", eps, "  1/eps =", 1 / eps, "  N =", N, "  1/N < eps:", Fraction(1, N) < eps)
print("N - 1 also works:", Fraction(1, N - 1) < eps if N > 1 else "there is no index 0")

big = float(2**53)
print("float(2**53) + 1.0 > float(2**53):", big + 1.0 > big)
print("largest finite float:", sys.float_info.max, "  doubled:", sys.float_info.max * 2)

# %% [markdown]
# **What to notice.** `N = 334`, and 333 does not work. In ℝ no number is an upper bound of the integers. In floats, adding 1.0 stops changing the value at `2**53`, and there is a largest finite value. Statements proved for real numbers do not transfer to floats automatically.

# %% [markdown]
# ## Step 3: the triangle inequality on a grid
#
# The cell tests `|u + v| ≤ |u| + |v|` on every pair from a grid of exact fractions, and counts the equality cases.
#
# **Say it aloud:** "the size of a sum is at most the sum of the sizes."
#
# **Predict first:** when is it an equality? How many of the 169 pairs have opposite signs?

# %%
half_steps = 6   # <- edit me: the grid runs from -half_steps/2 to half_steps/2 in steps of 1/2

values = [Fraction(k, 2) for k in range(-half_steps, half_steps + 1)]
violations = sum(1 for u in values for v in values if abs(u + v) > abs(u) + abs(v))
equal = sum(1 for u in values for v in values if abs(u + v) == abs(u) + abs(v))
opposite = sum(1 for u in values for v in values if u * v < 0)
equal_and_opposite = sum(1 for u in values for v in values if u * v < 0 and abs(u + v) == abs(u) + abs(v))
print("pairs:", len(values) ** 2, " violations:", violations, " equalities:", equal)
print("pairs with opposite signs:", opposite, " of those, equalities:", equal_and_opposite)

# %% [markdown]
# **What to notice.** No violations. Equality never happens when the two numbers have opposite signs: cancellation makes the sum strictly smaller. This is a finite check; the lesson's seven-step proof covers all real numbers.

# %% [markdown]
# ## Step 4: the ε–N game for `a_n = 1/n`
#
# The challenger names ε. `N_for` is the reply. `check_tail` tests the reply on many later indices. The picture shows the band and the threshold.
#
# **Say it aloud:** "for every epsilon greater than zero there exists N such that for every n at or after N, the distance from a sub n to L is less than epsilon."
#
# **Predict first:** the reply for ε = 0.2 and for ε = 0.04. Will index `N - 1` pass the test?

# %%
challenges = [Fraction(1, 5), Fraction(1, 25)]   # <- edit me: two positive tolerances


def a(n):
    return Fraction(1, n)


def N_for(eps):
    """Return the exact threshold for a positive Fraction eps."""
    return math.floor(1 / eps) + 1


def check_tail(term, L, eps, N, how_many):
    """First index n in N..N+how_many-1 with |term(n) - L| >= eps, or None."""
    for n in range(N, N + how_many):
        if not abs(term(n) - L) < eps:
            return n
    return None


for eps in challenges:
    N = N_for(eps)
    print(f"eps = {eps}: reply N = {N}; first failure among 5000 later terms: {check_tail(a, 0, eps, N, 5000)};"
          f" index N-1 passes: {abs(a(N - 1)) < eps}")
show(f037._epsilon_band, eps_list=tuple(float(e) for e in challenges), n_max=40)

# %% [markdown]
# **What to notice.** Each reply survives 5 000 later indices, and the index before it fails, so the formula gives the smallest reply. In the picture every marker to the right of the dotted line is a dot inside the band. The run tests 5 000 indices per challenge; the proof (`1/n ≤ 1/N < ε` for every `n ≥ N`) covers all of them.

# %% [markdown]
# ## Step 5: a band plot for a sequence of your own
#
# The cell plots any sequence you define, a claimed limit `L`, a tolerance, and marks which of the plotted terms are inside the band. It reports the last plotted index that is outside the band.
#
# **Say it aloud:** "after which index do the plotted terms stay inside the band?"
#
# **Predict first:** for `(2n + 1)/(n + 3)` with `L = 2` and ε = 0.25, the lesson's Problem 1 gives `n > 5/ε − 3`. Which index is the last one outside?

# %%
def my_sequence(n):                  # <- edit me: any rule, for example (-1) ** n / n or 1 + (-1) ** n / n
    return (2 * n + 1) / (n + 3)


L = 2.0        # <- edit me: the claimed limit
eps = 0.25     # <- edit me: the tolerance
n_max = 60     # <- edit me: how many terms to plot

ns = np.arange(1, n_max + 1)
terms = np.array([my_sequence(int(n)) for n in ns], dtype=float)
inside = np.abs(terms - L) < eps
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.axhspan(L - eps, L + eps, facecolor="#E69F00", alpha=0.3, hatch="..", edgecolor="#E69F00")
ax.axhline(L, color="black", linewidth=1)
ax.plot(ns[~inside], terms[~inside], linestyle="none", marker="x", color="#D55E00", markersize=8,
        markeredgewidth=2, label="outside the band")
ax.plot(ns[inside], terms[inside], linestyle="none", marker="o", color="#0072B2", markersize=5,
        label="inside the band")
ax.set_xlabel("index n")
ax.set_ylabel("term a_n")
ax.set_title(f"Claimed limit L = {L:g}, tolerance ε = {eps:g}")
ax.legend()
plt.show()
outside = ns[~inside]
print("last plotted index outside the band:", int(outside[-1]) if len(outside) else "none")
print("so, among the plotted terms, every index from", (int(outside[-1]) + 1) if len(outside) else 1, "on is inside")

# %% [markdown]
# **What to notice.** For the lesson's sequence the last index outside is 17, and `5/0.25 − 3 = 17`: the plot agrees with the algebra. Now change `L` to 2.5 and run again: every plotted term is a cross, because the terms stay below 2, outside the band (2.25, 2.75). A plot of 60 terms can refute a claimed limit. It cannot prove one.

# %% [markdown]
# ## Step 6: a sequence that does not converge, and the quantifier that fails
#
# For `b_n = (-1)^n` you are the challenger. You say ε = 1. Whatever limit `L` and threshold `N` the other side claims, the cell finds an index `n ≥ N` with `|b_n − L| ≥ 1`.
#
# **Say it aloud:** "there exists an epsilon such that for every N there exists an n at or after N with the distance at least epsilon."
#
# **Predict first:** for the claim `L = 1`, `N = 1000`, which index escapes, and by how much?

# %%
claimed_L = Fraction(1)   # <- edit me: any number
claimed_N = 1000          # <- edit me: any positive integer


def b(n):
    return (-1) ** n


for n in (claimed_N, claimed_N + 1):
    print(f"n = {n}: b_n = {b(n):2}, |b_n - L| = {abs(b(n) - claimed_L)}, at least 1: {abs(b(n) - claimed_L) >= 1}")
show(f037._not_convergent, candidates=(float(claimed_L), 0.0), eps=1.0)

# %% [markdown]
# **What to notice.** One of the two consecutive indices always escapes: the two terms are 1 and −1, at distance 2 from each other, and both cannot be within distance 1 of the same number. The quantifier that fails is "there exists N", for the tolerance ε = 1. Change `claimed_L` to any value you like; the lesson's ten-step proof says you will never find one that works.

# %% [markdown]
# ## Step 7: float sequences reach their limits
#
# In ℝ, `1 − 2^(−n)` never equals 1 and `2^(−n)` never equals 0. The cell finds the first index at which the float versions do.
#
# **Say it aloud:** "approaches but never reaches" is a statement about real numbers.
#
# **Predict first:** normal binary64 floats carry 53 significant binary digits. At which `n` does `1.0 - 2.0**-n` become exactly `1.0`?

# %%
n = 1
while 1.0 - 2.0 ** -n != 1.0:
    n += 1
print("first n with 1.0 - 2.0**-n == 1.0:", n)
n = 1
while 2.0 ** -n != 0.0:
    n += 1
print("first n with 2.0**-n == 0.0:", n)
print("exactly, 1 - 2**-60 != 1:", Fraction(1) - Fraction(1, 2**60) != 1)

# %% [markdown]
# **Why 1075?** The smallest positive subnormal has only its last fraction bit set: `q = 2^(−1022) × 2^(−52) = 2^(−1074)`. The next term, `2^(−1075)`, is `q/2`, halfway between 0 and `q`. Round-to-nearest, ties-to-even chooses 0, whose last significand bit is 0; `q` ends in 1. A value below `q` need not round to zero: `3q/4` is nearer `q`. The lesson's IEEE arithmetic source gives the format and rounding rule.
#
# **What to notice.** 54 and 1075. A float sequence takes values in a finite set, so it can satisfy the definition of convergence only by becoming constant. "It stopped changing" is the float event; whether the real sequence has a limit is a separate question, and Step 10 shows a case where it does not.

# %% [markdown]
# ## Step 8: monotone and bounded, with a limit nobody named
#
# The sums `s_n = 1 + 1/4 + … + 1/n²` increase and stay below `2 − 1/n`. The monotone convergence theorem says they converge. The cell computes exact sums and the proved interval that contains the limit.
#
# **Say it aloud:** "nondecreasing and bounded above, so it converges to the supremum of its terms."
#
# **Predict first:** is the limit 2? Give a reason before running.

# %%
n_terms = 500   # <- edit me

s = Fraction(0)
always_below = True
for n in range(1, n_terms + 1):
    s += Fraction(1, n * n)
    always_below = always_below and s <= 2 - Fraction(1, n)
print("s_n as a decimal:", f"{float(s):.6f}", "  every s_k <= 2 - 1/k:", always_below)
print("proved interval for the limit: from", f"{float(s):.6f}", "to", f"{float(s + Fraction(1, n_terms)):.6f}")
show(f037._monotone, eps=0.1, n_max=30)

# %% [markdown]
# **What to notice.** The sums are near 1.64, far below the ceiling 2: an upper bound is not the limit unless it is the least one. For `m > n`, sum `1/k² ≤ 1/(k−1) − 1/k` from `k = n+1` through `m`: the middle fractions cancel, leaving `s_m − s_n ≤ 1/n − 1/m < 1/n`. For `m ≤ n`, monotonicity gives `s_m ≤ s_n`. Thus `s_n + 1/n` bounds every sum and therefore bounds their supremum, the limit. The interval is proved; the printed endpoints are rounded to six decimal places, so use the exact fractions to test interval membership. The picture is the lesson's other monotone example, `1 − 1/n`, trapped between `a_N` and its supremum.

# %% [markdown]
# ## Step 9: the halving search of Bolzano–Weierstrass
#
# The sequence `(-1)^n (1 + 1/n)` is bounded and does not converge. The cell repeats the proof's step: halve the interval, keep a closed half that holds terms at "infinitely many" indices (here: at more of the first `WINDOW` indices), select a term in it at a later position than before.
#
# **Say it aloud:** "every bounded sequence has a convergent subsequence", not "every bounded sequence converges".
#
# **Predict first:** to which number will the selected terms move? Which positions are selected in the first four steps?

# %%
WINDOW = 10000   # <- edit me: how many indices the search looks at
steps = 8        # <- edit me


def a2(n):
    return (-1) ** n * (1 + Fraction(1, n))


terms2 = {n: a2(n) for n in range(1, WINDOW + 1)}
left, right = Fraction(-2), Fraction(2)
chosen = 0
for k in range(1, steps + 1):
    middle = (left + right) / 2
    in_left = sum(1 for t in terms2.values() if left <= t <= middle)
    in_right = sum(1 for t in terms2.values() if middle <= t <= right)
    if in_left >= in_right:
        right = middle
    else:
        left = middle
    chosen = min(n for n, t in terms2.items() if n > chosen and left <= t <= right)
    print(f"k = {k}: I_k = [{left}, {right}]  left/right counts {in_left}/{in_right}  n_k = {chosen}  a = {a2(chosen)}")
show(f037._bisection, steps=6, window=WINDOW)

# %% [markdown]
# **What to notice.** The kept intervals shrink onto −1 and the selected positions 1, 3, 5, 7, 9, 17, … strictly increase. The count in a window stands in for "infinitely many indices": that is evidence. For `k ≥ 3`, the exact interval is `[−1 − 2^(2−k), −1]`. An odd-index term `−1 − 1/n` is in it exactly when `1/n ≤ 2^(2−k)`, or `n ≥ 2^(k−2)`. Infinitely many odd indices exceed that fixed bound. This is why the exact construction can continue; the lesson shows each inequality step. Try `WINDOW = 50`: with too small a window the count can choose a half that the proof would not.

# %% [markdown]
# ## Step 10: small steps are not the Cauchy property, and a float sum that stalls
#
# The harmonic sums `H_n = 1 + 1/2 + … + 1/n` have steps `1/(n+1)` that go to 0, but `H_(2n) − H_n ≥ 1/2` always. The cell shows the blocks exactly, then accumulates the sum in 32-bit floats.
#
# **Say it aloud:** "all late terms close to each other", not "consecutive terms close".
#
# **Before running.** A normal positive `float32` has a binary significand `1.b₁…b₂₃` times a power of two. The 23 fraction bits are stored and the leading 1 is implicit. Near 15, in `[8, 16)`, the scale is `2³`, so changing the last bit changes the value by `2³ × 2⁻²³ = 2⁻²⁰`.
#
# **Predict first:** 32-bit floats near 15 are spaced `2^(−20)` apart. Near which `n` will adding `1/n` stop changing the 32-bit sum?

# %%
n_terms = 3_000_000   # <- edit me: try 1_000_000 (no stall yet) and 5_000_000

H = [Fraction(0)]
for k in range(1, 1025):
    H.append(H[-1] + Fraction(1, k))
for n in [1, 4, 64, 512]:
    print(f"n = {n:3}: one step {float(Fraction(1, n + 1)):.6f}   block H_2n - H_n = {float(H[2 * n] - H[n]):.6f}")

k = np.arange(1, n_terms + 1, dtype=np.float64)
partial32 = np.cumsum((1.0 / k).astype(np.float32), dtype=np.float32)
partial64 = np.cumsum(1.0 / k)
moved = np.nonzero(partial32[1:] != partial32[:-1])[0]
print("last index at which the float32 sum moved:", int(moved[-1]) + 2, " of", n_terms)
print("float32 sum:", float(partial32[-1]), "  float64 sum:", float(partial64[-1]))
show(f037._harmonic, n_terms=n_terms)

# %% [markdown]
# **Reading the array operations.** `partial32[1:]` leaves out the first sum and `partial32[:-1]` leaves out the last. Pair `j` compares `H_(j+2)` with `H_(j+1)`. `np.nonzero(...)` returns a tuple containing one array of true positions per dimension; `[0]` selects the only array here. `moved[-1]` is the last such position, so `+ 2` converts it to the index of the later sum. For `[1, 1.5, 1.5, 1.75]`, the true positions are 0 and 2: the last move produces sum number 4.
#
# **Reading the picture.** On a logarithmic index axis, equal distances mean equal factors: 10 to 100 takes the same space as 100 to 1000. See lesson 014 for logarithms.
#
# **What to notice.** Blocks stay at or above 0.5 while single steps shrink: the sequence is not Cauchy and has no limit. The 32-bit sum last moves just before `n = 2^21 = 2097152` and then sits at 15.4036827… forever. A rule "stop when the value no longer changes" would report that number as a limit. It is a property of 32-bit rounding.

# %% [markdown]
# ## Step 11: what one more digit costs
#
# Four sequences converge to 0. The cell finds, by exact search, the smallest threshold for each tolerance. Convergence to zero ensures that doubling reaches a passing index. Their positive decreasing terms ensure that the test then stays true, so halving finds the first passing index. Decrease alone would not guarantee termination: `1 + 1/n` decreases but never enters the band of half-width `1/2` around zero.
#
# **Say it aloud:** "N as a function of epsilon is the rate."
#
# **Predict first:** when ε shrinks tenfold, by what factor does `N` grow for `1/n`, `1/n²`, `1/√n`? What happens for `2^(−n)`?

# %%
powers = [1, 2, 3]   # <- edit me: tolerances 10^-p; p = 5 already needs N = 10^10 for 1/sqrt(n), found in about 70 tests


def smallest_N(inside):
    hi = 1
    while not inside(hi):
        hi *= 2
    lo = max(1, hi // 2)
    while lo < hi:
        mid = (lo + hi) // 2
        if inside(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


for p in powers:
    e = Fraction(1, 10**p)
    row = [smallest_N(lambda n: Fraction(1, n) < e), smallest_N(lambda n: Fraction(1, n * n) < e),
           smallest_N(lambda n: 1 < e * e * n), smallest_N(lambda n: Fraction(1, 2**n) < e)]
    print(f"eps = 10^-{p}:  1/n -> {row[0]:,}   1/n^2 -> {row[1]:,}   1/sqrt(n) -> {row[2]:,}   2^-n -> {row[3]}")
show(f037._rates, powers=tuple(range(1, 7)))

# %% [markdown]
# **Reading the picture.** The axes use logarithms, with smaller ε to the right. For `N ≈ ε^(−p)`, taking base-ten logs gives `log₁₀(N) ≈ p · (−log₁₀(ε))`. The coordinate `−log₁₀(ε)` increases to the right, so the ideal power law has slope `+p`; integer thresholds lie near it.
#
# **What to notice.** Factors of 10, about 3.16, and 100 per tenfold tightening; `2^(−n)` only adds 3 or 4 steps. These are the rates `C/K`, `C/K²`, `C/√K` and `C·r^K` that optimisation results quote. "Converges" alone says none of this.

# %% [markdown]
# ## Try it 1
#
# Prove on paper that `(3n − 1)/(n + 2) → 3` and give a formula for `N(ε)`. Then check your formula for ε = 1/10 and ε = 1/1000.

# %%
def t1(n):
    return Fraction(3 * n - 1, n + 2)


def t1_N(eps):
    """Return a threshold for a positive Fraction eps."""
    return max(1, math.floor(7 / eps - 2) + 1)


for e in [Fraction(1, 10), Fraction(1, 1000)]:
    N = t1_N(e)
    print(f"eps = {e}: N = {N}, |a_N - 3| = {abs(t1(N) - 3)}, passes: {abs(t1(N) - 3) < e},"
          f" 3000 later terms pass: {check_tail(t1, 3, e, N, 3000) is None}, N-1 passes: {abs(t1(N - 1) - 3) < e}")
assert t1_N(Fraction(1, 10)) == 69

# %% [markdown]
# **Worked answer.** `a_n − 3 = (3n − 1 − 3n − 6)/(n + 2) = −7/(n + 2)`, so `|a_n − 3| = 7/(n + 2)`. This is below ε exactly when `n > 7/ε − 2`. For ε = 1/10: `n > 68`, so `N = 69`. For ε = 1/1000: `N = 6999`. In both cases index `N − 1` fails, so the formula is the smallest reply.

# %% [markdown]
# ## Try it 2
#
# A minimum is a member of the set that is no larger than any member. It equals the infimum when the infimum belongs to the set; an infimum need not belong.
#
# Find the supremum, maximum, infimum and minimum of `{(-1)^n + 1/n : n ≥ 1}`, where they exist. Use the cell for evidence, then argue on paper.

# %%
members = [(-1) ** n + Fraction(1, n) for n in range(1, 2001)]
print("first six members:", [str(m) for m in members[:6]])
print("largest of 2000:", max(members), " smallest of 2000:", min(members), "=", float(min(members)))
assert max(members) == Fraction(3, 2)

# %% [markdown]
# **Worked answer.** Even `n` give `1 + 1/n`: 3/2, 5/4, 7/6, …, decreasing, largest 3/2. Odd `n` give `−1 + 1/n`: 0, −2/3, −4/5, …, decreasing toward −1 and always above −1. So the maximum is 3/2 (a member and an upper bound), and the supremum is 3/2. The infimum is −1: it is a lower bound, and for any `U > −1` an odd `n > 1/(U + 1)` gives a member below `U`. There is no minimum, because −1 is not a member. The sample's smallest value, −0.9995, changes with the sample size: the sign that it is not the infimum.

# %% [markdown]
# ## Try it 3
#
# Show that `c_n = n/(n + 1)` if `n` is even and `c_n = 1/n` if `n` is odd does not converge. Name the ε you use and, for a claimed limit and threshold, an escaping index.

# %%
def t3(n):
    return Fraction(n, n + 1) if n % 2 == 0 else Fraction(1, n)


def t3_escape(L, N):
    """An index n >= max(N, 4) with |c_n - L| >= 1/4."""
    start = max(N, 4)
    for n in (start, start + 1):
        if abs(t3(n) - L) >= Fraction(1, 4):
            return n
    return None


for L in [Fraction(0), Fraction(1), Fraction(1, 2)]:
    for N in [1, 500]:
        n = t3_escape(L, N)
        print(f"claimed L = {L}, N = {N}: index {n}, c_n = {t3(n)}, distance {abs(t3(n) - L)}")
assert all(t3_escape(Fraction(q, 10), N) is not None for q in range(-10, 21) for N in [1, 7, 500])

# %% [markdown]
# **Worked answer.** For `n ≥ 4`, even terms are at least 4/5 and odd terms are at most 1/5, so two consecutive terms differ by at least 3/5. Take ε = 1/4. If both `c_n` and `c_(n+1)` were within 1/4 of `L`, the triangle inequality would give `3/5 ≤ |c_n − c_(n+1)| < 1/4 + 1/4 = 1/2`, false. So for every `L` and every `N`, one of the indices `max(N, 4)` and `max(N, 4) + 1` escapes. Second proof: the even-position subsequence tends to 1 and the odd-position subsequence to 0; a convergent sequence cannot have subsequences with different limits.

# %% [markdown]
# ## Try it 4
#
# The sequence `x_1 = 1`, `x_(n+1) = (x_n + 6)/3`. Show it is increasing and bounded above by 3, so it converges; then find the limit `L` from `L = (L + 6)/3`. Passing to that equation previews lesson 038's limit laws: a shifted sequence has the same limit, and sums and division by the nonzero constant 3 preserve limits. The worked answer below also gives a direct error bound that does not need those laws. Check with exact terms.

# %%
x = Fraction(1)
rows = []
for n in range(1, 9):
    rows.append((n, x, 3 - x))
    x = (x + 6) / 3
for n, value, gap in rows:
    print(f"x_{n} = {str(value):>10}   3 - x_{n} = {gap}")
assert all(later[1] > earlier[1] for earlier, later in zip(rows, rows[1:])) and all(v < 3 for _, v, _ in rows)

# %% [markdown]
# **Worked answer.** `3 − x_(n+1) = 3 − (x_n + 6)/3 = (3 − x_n)/3`. So the gap to 3 is divided by 3 at each step: it starts at 2 and is `2/3^(n−1)`, always positive (so `x_n < 3`) and shrinking (so `x_n` increases). Monotone and bounded: the sequence converges. Here the gap formula even gives the limit directly: `|x_n − 3| = 2/3^(n−1) → 0`, so `L = 3`, which agrees with solving `L = (L + 6)/3`: `3L = L + 6`, `L = 3`. Solving the fixed-point equation alone would not have been a proof: it finds what the limit must be if a limit exists.

# %% [markdown]
# ## Try it 5
#
# A training log reports a loss every 100 steps. Write a stopping test that is harder to fool than "the last change is below `tol`": compare the mean of the last `w` reports with the mean of the `w` reports before them. Apply both tests to the harmonic sums `H_n` (which never converge) and to `1 − 1/n` (which does), with `tol = 0.01`.

# %%
def one_step_stop(values, tol):
    """First position where the change from the previous value is below tol."""
    for i in range(1, len(values)):
        if abs(values[i] - values[i - 1]) < tol:
            return i
    return None


def window_stop(values, tol, w):
    """First position where the means of two consecutive windows of w values differ by less than tol."""
    for i in range(2 * w, len(values) + 1):
        recent = sum(values[i - w:i]) / w
        before = sum(values[i - 2 * w:i - w]) / w
        if abs(recent - before) < tol:
            return i - 1
    return None


harmonic = np.cumsum(1.0 / np.arange(1, 20001)).tolist()
settling = [1 - 1 / n for n in range(1, 20001)]
for name, values in [("harmonic sums", harmonic), ("1 - 1/n", settling)]:
    i = one_step_stop(values, 0.01)
    j = window_stop(values, 0.01, 200)
    print(f"{name:14} one-step rule stops at n = {i + 1} (value {values[i]:.4f});"
          f" window rule: {'no stop in 20000' if j is None else f'stops at n = {j + 1} (value {values[j]:.4f})'}")

# %% [markdown]
# **Worked answer.** On the harmonic sums the one-step rule stops at `n = 100` with the value 5.1874, although the sums pass every number. The window rule with `w = 200` does not stop within 20 000 terms: two consecutive windows of 200 terms still differ by more than 0.01 there, because the block `H_(n+200) − H_n` shrinks only like `200/n`. On `1 − 1/n` both rules stop: the one-step rule at `n = 11` (value 0.9091), the window rule later, at `n = 415` (value 0.9976), much nearer the limit 1. Neither rule is a proof: the window rule would also stop on the harmonic sums once `200/n` falls below 0.01, a little after `n = 20 000`. A longer window delays the false stop; only a bound on the whole tail removes it.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/lessons/05_calculus/037_real_numbers_sequences_and_completeness.md) and work its "More practice, fully worked" section on paper.
