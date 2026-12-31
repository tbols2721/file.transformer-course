# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Prereq 010 workbench: proofs, counterexamples and induction
#
# Companion to [lesson 010](../../prereq/lessons/02_algebra/010_proofs_and_counterexamples.md). The notebook follows the lesson's order. It uses the standard library, NumPy, Matplotlib and SymPy only, runs in a few seconds, and writes nothing outside a temporary folder.
#
# A notebook cannot write a proof for you. What it can do is the other half of the work: search for counterexamples, test a statement on many cases, and check single algebra steps with symbols. After each cell, **What to notice** says what the run does and does not establish.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. Every value that you can change is marked `# <- edit me`.
#
# **What you can change**
# - the range of integers classified as even or odd
# - the pair of even numbers whose witnesses are computed
# - the grid on which `x**2 >= x` is searched for counterexamples (plotted)
# - the largest denominator in the search for a fraction whose square is 2
# - the list of constants c in "n² + n + c is prime" (plotted: tests passed before the first failure)
# - the modulus in the finite check of last digits of squares
# - the two sides of the growth comparison in the investigation

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads the libraries, then loads the lesson's figure script `code/prereq_steps/figures/f010.py` by its path and asks it to draw the six figures into a temporary folder. `show(name)` displays one of them.
#
# **Say it aloud:** "from fractions import Fraction" is "from the fractions module, make the name Fraction available".
#
# **Predict first:** how many figure files will the script report?

# %%
import importlib.util
import tempfile
from fractions import Fraction
from math import gcd, isqrt
from pathlib import Path

import numpy as np
import sympy
import matplotlib.pyplot as plt

spec = importlib.util.spec_from_file_location("f010", Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f010.py")
f010 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f010)
tmp = tempfile.TemporaryDirectory()
figure_files = {p.name: p for p in f010.make(Path(tmp.name))}
# %matplotlib inline


def show(name):
    """Display one of the lesson's figures."""
    image = plt.imread(figure_files[name])
    fig, ax = plt.subplots(figsize=(image.shape[1] / 110, image.shape[0] / 110))
    ax.imshow(image)
    ax.axis("off")
    plt.show()


def is_prime(m):
    """True when m is a prime number (trial division)."""
    if m < 2:
        return False
    d = 2
    while d * d <= m:
        if m % d == 0:
            return False
        d += 1
    return True


print(sorted(figure_files))

# %% [markdown]
# **What to notice.** Six file names, one per figure of the lesson. `is_prime` is defined here because several later cells use it. Its input is an integer. It rejects m < 2 first. If m ≥ 2 is not prime, write m = ab with integers 2 ≤ a ≤ b. Multiplying a ≤ b by positive a gives a² ≤ ab = m. Thus a divisor that disproves primality must occur among the candidates with d² ≤ m. The loop tries every integer from 2 through that bound, so finding none justifies `return True`. Equality matters: 49 = 7 × 7, and the loop tests 7 because 7² = 49.

# %% [markdown]
# ## Step 1: even and odd, with the witness
#
# For each integer n the cell computes `q = n // 2` and `r = n % 2`, so that `n = 2q + r` with r equal to 0 or 1. When r is 0, q is the witness for "n is even". When r is 1, q is the witness for "n is odd".
#
# **Say it aloud:** "n is even if n equals two k for some integer k."
#
# **Predict first:** what are q and r for n = -5? Is -5 = 2q + r?

# %%
low, high = -5, 5          # <- edit me
for n in range(low, high + 1):
    q, r = n // 2, n % 2
    print(f"n = {n:3}   n = 2*({q}) + {r}   check: {2 * q + r == n}   {'even' if r == 0 else 'odd'}, witness {q}")

# %% [markdown]
# **What to notice.** Negative integers work the same way: `-5 = 2*(-3) + 1`, odd. The run covers the integers in the chosen range and no others. That every integer is exactly one of even or odd is the fact that the remainder on division by two is 0 or 1.

# %% [markdown]
# ## Step 2: the direct proof "even plus even is even", run on numbers and on symbols
#
# The cell follows the proof for one pair, tests every pair in a range, and checks the algebra step `2r + 2s = 2(r + s)` with SymPy.
#
# **Say it aloud:** "a equals two r, b equals two s, so a plus b equals two times the quantity r plus s."
#
# **Predict first:** for a = 6 and b = 4, what are r, s and the witness of a + b?

# %%
a, b = 6, 4                # <- edit me (two even integers)
assert a % 2 == 0 and b % 2 == 0, "the hypothesis says both are even"
r, s = a // 2, b // 2
print("a = 2 *", r, "  b = 2 *", s, "  a + b =", a + b, "= 2 *", r + s)

evens = [n for n in range(-20, 21) if n % 2 == 0]
failures = [(x, y) for x in evens for y in evens if x + y != 2 * (x // 2 + y // 2)]
print("pairs tested:", len(evens) ** 2, "  failures:", failures)

rs, ss = sympy.symbols("r s", integer=True)
print("expand(2r + 2s - 2(r + s)) =", sympy.expand(2 * rs + 2 * ss - 2 * (rs + ss)))
print("(r + s) is an integer according to SymPy:", (rs + ss).is_integer)

# %% [markdown]
# **What to notice.** The loop covers 441 pairs. The SymPy line covers the algebra step for all r and s. The last line is the "type" step of the proof: the witness r + s is an integer. None of these is the proof; the proof is the chain that connects them. Change `b` to an odd number: the `assert` stops the cell, because the hypothesis is no longer true.

# %%
show("010_even_plus_even_tiles.png")

# %% [markdown]
# ## Step 3: a flawed proof and the false claim that it also "proves"
#
# The flawed proof writes `a = 2k` and `b = 2k` with the same letter and concludes `a + b = 4k`. If that were a proof, every sum of two even integers would be divisible by 4.
#
# **Say it aloud:** "each use of 'for some integer' gets its own letter."
#
# **Predict first:** name two even integers whose sum is not divisible by 4.

# %%
evens = [n for n in range(-10, 11) if n % 2 == 0]
bad = [(x, y) for x in evens for y in evens if (x + y) % 4 != 0]
print("pairs tested:", len(evens) ** 2, "  sum not divisible by 4:", len(bad), "  examples:", bad[:4])
print("pairs with x == y whose sum is not divisible by 4:", [(x, y) for x, y in bad if x == y])

# %% [markdown]
# **What to notice.** Many counterexamples, and none with x equal to y. The flawed argument is a correct proof of a smaller claim: "a + a is divisible by 4 when a is even". Using one letter twice added the hypothesis a = b without saying so.

# %% [markdown]
# ## Step 4: searching for counterexamples to "x² ≥ x", with a plot
#
# The cell tests the claim on a grid of exact fractions with a chosen denominator, lists the counterexamples and marks them on a graph.
#
# **Say it aloud:** "a counterexample satisfies the hypothesis and violates the conclusion."
#
# **Predict first:** with denominator 1 (integers only), how many counterexamples will the search find? With denominator 4?

# %%
denominator = 4            # <- edit me: 1 gives integers only; try 2, 4, 10
grid = [Fraction(k, denominator) for k in range(-2 * denominator, 2 * denominator + 1)]
bad = [x for x in grid if not x**2 >= x]
print("points tested:", len(grid), "  counterexamples:", [str(x) for x in bad])

xs = np.linspace(-2, 2, 300)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(xs, xs**2, color="#0072B2", linewidth=2, label="y = x² (solid)")
ax.plot(xs, xs, color="#D55E00", linewidth=2, linestyle="--", label="y = x (dashed)")
good = [x for x in grid if x**2 >= x]
ax.plot([float(x) for x in good], [float(x**2) for x in good], "o", color="#0072B2", markersize=5, label="tested: claim holds")
if bad:
    ax.plot([float(x) for x in bad], [float(x**2) for x in bad], "X", color="black", markersize=11, label="tested: counterexample")
ax.set_xlabel("x")
ax.set_ylabel("value of x² or of x")
ax.set_ylim(-2.2, 4.2)
ax.grid(True, color="#DDDDDD")
ax.legend()
ax.set_title(f"grid step 1/{denominator}: {len(bad)} counterexample(s) found")
plt.show()

# %% [markdown]
# **What to notice.** With `denominator = 1` the search finds nothing, although the claim over the real numbers is false. A search finds counterexamples only where it looks. With any larger denominator the crosses appear strictly between 0 and 1, where the curve is below the line.

# %%
show("010_square_versus_x.png")

# %% [markdown]
# ## Step 5: the contrapositive "if n is odd then n² is odd"
#
# The cell prints the parity (even-or-odd classification) of n and of n², tests both forms of the claim on a range, and expands `(2k + 1)²` with SymPy.
#
# **Say it aloud:** "if n squared is even then n is even; contrapositive: if n is odd then n squared is odd."
#
# **Predict first:** what is `(2k + 1)²` multiplied out? Which integer is the witness that shows it is odd?

# %%
for n in range(-3, 4):
    print(f"n = {n:2}   n*n = {n * n}   n even: {n % 2 == 0}   n*n even: {n * n % 2 == 0}")
k = sympy.symbols("k", integer=True)
print("expand((2k + 1)^2) =", sympy.expand((2 * k + 1) ** 2))
print("expand(2(2k^2 + 2k) + 1) =", sympy.expand(2 * (2 * k**2 + 2 * k) + 1))
domain = range(-500, 501)
print("n*n even => n even on", len(domain), "integers:", all((n * n % 2 != 0) or (n % 2 == 0) for n in domain))
print("n odd => n*n odd on", len(domain), "integers:", all((n % 2 != 1) or (n * n % 2 == 1) for n in domain))

# %% [markdown]
# **What to notice.** The two final lines check the original implication and its contrapositive on the same 1,001 integers. Each uses `(not P) or Q`, here written with `!=` to negate the hypothesis. These are finite checks, not proofs for all integers. The two truth-value columns agree in every row: "n² is even if and only if n is even". The two expansions are the same formula, so the algebra of the proof is right for every k. That proving the contrapositive proves the claim is logic from lesson 009, not something this cell tests.

# %%
show("010_three_proof_methods.png")

# %% [markdown]
# ## Step 6: is any fraction's square exactly 2?
#
# For each denominator b only one numerator could work: the integer square root of `2b²`. The cell tries every denominator up to a limit and lists the near misses.
#
# **Say it aloud:** "a squared equals two b squared."
#
# **Predict first:** will the search find an exact fraction? How close can `a² - 2b²` get to 0?

# %%
limit = 2000               # <- edit me
exact, near = [], []
for b in range(1, limit + 1):
    a = isqrt(2 * b * b)
    for candidate in (a, a + 1):
        gap = candidate * candidate - 2 * b * b
        if gap == 0:
            exact.append((candidate, b))
        elif abs(gap) == 1:
            near.append((candidate, b))
print("exact:", exact)
print("near misses (gap of 1 or -1):", [f"{a}/{b}" for a, b in near])
print("both parts even in a reduced fraction, a, b <= 60:",
      sum(1 for a in range(1, 61) for b in range(1, 61) if gcd(a, b) == 1 and a % 2 == 0 and b % 2 == 0))

# %% [markdown]
# **What to notice.** No exact fraction, and the gap is never smaller than 1 in size. The search settles the question for denominators up to the limit and for no others. The proof by contradiction in the lesson covers every denominator in 17 steps. The last line is the heart of that proof, tested: a reduced fraction never has two even parts.

# %% [markdown]
# ## Step 7: a float cannot show irrationality
#
# The cell converts the float `2 ** 0.5` to the exact fraction that it stores.
#
# **Say it aloud:** "every finite float is a fraction."
#
# **Predict first:** is `(2 ** 0.5) ** 2 == 2` true in Python?

# %%
root = 2 ** 0.5
print(root, " squared:", root * root, " equal to 2:", root * root == 2)
print("stored exactly as:", Fraction(root))
print("that fraction squared equals 2:", Fraction(root) ** 2 == 2)

# %% [markdown]
# **What to notice.** The machine's value is a fraction near √2, and its square is not 2. A printed decimal cannot separate a rational number from an irrational one.

# %% [markdown]
# ## Step 8: induction for 1 + 2 + … + n
#
# The cell builds the sum with the rule "next sum = previous sum + next number", compares with the formula, and checks the algebra of the inductive step with SymPy.
#
# **Say it aloud:** "S sub the quantity k plus one equals S sub k, plus the quantity k plus one." The whole k + 1 is the subscript on the left. At k = 3, S_(k+1) is S_4 = 10, while S_k + 1 is S_3 + 1 = 7.
#
# **Predict first:** what does `factor(k(k+1)/2 + (k+1))` return?

# %%
n_max = 8                  # <- edit me
total = 0
for n in range(1, n_max + 1):
    total = total + n
    print(f"n = {n:2}   S_n = {total:3}   n(n+1)/2 = {n * (n + 1) // 2:3}   equal: {total == n * (n + 1) // 2}")
k = sympy.symbols("k", positive=True, integer=True)
print("step: S_k + (k+1) factors as", sympy.factor(k * (k + 1) / 2 + (k + 1)))
print("difference from the target:", sympy.simplify(k * (k + 1) / 2 + (k + 1) - (k + 1) * (k + 2) / 2))

# %% [markdown]
# **What to notice.** The first table row is the base case. The SymPy lines are the algebra of the inductive step, used here for every integer k ≥ 1. The table alone, however long, is a list of cases.

# %%
show("010_induction_chain.png")

# %%
show("010_sum_pairing_rectangle.png")

# %% [markdown]
# ## Step 9: many passing tests, then a failure (with a plot that you can change)
#
# For each constant c the cell counts how many values n = 0, 1, 2, … make `n² + n + c` prime before the first failure. For this small experiment, choose a list of one to ten distinct integers c from -100 to 100, inclusive. A non-prime c is allowed: it fails at n = 0. These bounds keep the search short and the plot readable.
#
# **Say it aloud:** "forty tests passed; the forty-first failed."
#
# **Predict first:** for c = 41, at which n does the first failure come? What is the value there?

# %%
constants = [3, 5, 11, 17, 41]     # <- edit me: 1..10 distinct integers, each -100..100
runs = []
for c in constants:
    n = 0
    while is_prime(n * n + n + c):
        n += 1
    runs.append(n)
    if n == 0:
        print(f"c = {c:2}: fails immediately at n = 0 (0 tests pass): value {c}")
    else:
        print(f"c = {c:2}: prime for n = 0..{n - 1} ({n} tests pass), fails at n = {n}: value {n * n + n + c}")

fig, ax = plt.subplots(figsize=(7, 3.8))
bars = ax.bar([str(c) for c in constants], runs, color="#0072B2", edgecolor="black", hatch="//")
for bar, run in zip(bars, runs):
    ax.text(bar.get_x() + bar.get_width() / 2, run + 0.5, str(run), ha="center")
ax.set_xlabel("constant c in n² + n + c")
ax.set_ylabel("tests passed before the first failure")
ax.set_ylim(0, max(runs) + 3)
ax.set_title("A long run of passing tests is not a proof")
fig.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** For c = 41 the first failure is at n = 40, where the value is 1681 = 41 × 41. The `n == 0` branch reports an immediate failure without naming a passing range. The vertical axis starts at zero and extends above the tallest bar, so even a zero-height bar has a visible count. Every search ends: a non-prime c fails at n = 0; a prime c fails no later than n = c - 1, where `(c - 1)² + (c - 1) + c = c²` is not prime. Thus for each allowed c the claim "prime for every n" is false, however many tests pass first.

# %%
show("010_forty_tests_then_failure.png")

# %% [markdown]
# ## Step 10: a finite check that is a proof
#
# The last digit of n² is the last digit of the square of n's remainder on division by 10, because `(10q + d)² = 10(10q² + 2qd) + d²`. Here d is that remainder, even for negative n. Both n² and d² are nonnegative, so their remainders are their last digits. Thus ten cases cover every integer. The cell checks the ten cases, and the same idea for another modulus.
#
# **Say it aloud:** "the argument makes the domain finite, and the machine checks the finite domain completely."
#
# **Predict first:** which last digits can a square have?

# %%
modulus = 10               # <- edit me: try 4 or 8
possible = sorted({(d * d) % modulus for d in range(modulus)})
print("remainders of squares on division by", modulus, ":", possible)
print("remainders that never occur:", [r for r in range(modulus) if r not in possible])
tested = range(-3000, 3001)
print("reduction holds on", len(tested), "integers:", all((n * n) % modulus == ((n % modulus) ** 2) % modulus for n in tested))

# %% [markdown]
# **What to notice.** The first line is a complete check of all the cases that the reducing argument left. With `modulus = 4` it shows that a square leaves remainder 0 or 1 on division by 4, never 2 or 3.

# %% [markdown]
# ## Step 11: finding the gap in a claimed proof
#
# The claimed proof of 2 = 1 is a list of equations. The cell evaluates each line with a = b = 1 and reports the first line that is false.
#
# **Say it aloud:** "a first false line can expose a bad step; true equations still need valid justifications."
#
# **Predict first:** which line is the first false one, and which operation produced it?

# %%
a, b = 1, 1
lines = [
    ("a = b", a == b),
    ("a*a = a*b", a * a == a * b),
    ("a*a - b*b = a*b - b*b", a * a - b * b == a * b - b * b),
    ("(a - b)(a + b) = b(a - b)", (a - b) * (a + b) == b * (a - b)),
    ("a + b = b   (after dividing by a - b)", a + b == b),
    ("2b = b", 2 * b == b),
]
for number, (text, value) in enumerate(lines, start=1):
    print(f"line {number}: {text:40} {value}")
first_false = next(number for number, (text, value) in enumerate(lines, start=1) if not value)
print("first false line:", first_false, "  the divisor a - b is", a - b)

# %% [markdown]
# **What to notice.** `next` takes the first number whose line has a false truth value; this list contains one. Lines 1 to 4 are true and line 5 is false, so the step from line 4 to line 5 is the faulty one. It divides by a - b, which is 0. Numerical substitution cannot expose every proof gap. Both 0(x + 1) = 0(x + 1) and x + 1 = x + 1 hold for every real x, but "divide the first equation by zero" is not a valid justification for the second.

# %% [markdown]
# ## Step 12: the investigation, 2ⁿ against n²
#
# The cell lists where `base**n > n**power` fails in the tested range. A final stretch of passes may suggest a starting point to try in an induction proof. It does not establish any untested case. For this small experiment, use integer `base` and `power` from 1 to 10 and integer `limit` from 0 to 1000, inclusive. With limit 0, only n = 0 is tested. These bounds keep the arithmetic exact and the search short.
#
# **Say it aloud:** "two to the n is greater than n squared."
#
# **Predict first:** for which n does 2ⁿ > n² fail?

# %%
base, power = 2, 2         # <- edit me: integers 1..10; try base 2, power 3
limit = 300                # <- edit me: integer 0..1000
failures = [n for n in range(0, limit + 1) if not base**n > n**power]
print("failures of", f"{base}**n > n**{power}", "for n = 0 ..", limit, ":", failures)
if failures and failures[-1] == limit:
    print("still failing at n =", limit, "(no passing final stretch found)")
else:
    start = failures[-1] + 1 if failures else 0
    print("passing final stretch in the tested range: n =", start, "..", limit)
print("Beyond", limit, "is untested; a claim about all later n needs a proof.")

# %% [markdown]
# **What to notice.** With the default inputs, the failures are 2, 3 and 4 and the observed final stretch runs from 5 through 300. This suggests the conjecture "for every n ≥ 5"; the induction proof in the lesson establishes it. The `if` branch catches a failure at the last tested input. Otherwise `start` is one more than the last failure, or zero if there were no failures. With base 2, power 3 and limit 300, the failures run from 2 to 9 and the passing stretch starts at 10. With limit 8, the search is still failing at its endpoint. With base 1 and power 2, every tested positive n fails. Always separate the tested range from a conjecture about what happens beyond it.

# %% [markdown]
# ## Try it 1
#
# Prove on paper that the sum of two odd integers is even. Then check your witness on numbers and your algebra with SymPy.

# %%
r, s = sympy.symbols("r s", integer=True)
total = (2 * r + 1) + (2 * s + 1)
print("expand:", sympy.expand(total), "  factor:", sympy.factor(total))
odds = [n for n in range(-15, 16) if n % 2 == 1]
print("pairs tested:", len(odds) ** 2, "  failures:",
      [(x, y) for x in odds for y in odds if x + y != 2 * ((x - 1) // 2 + (y - 1) // 2 + 1)])

# %% [markdown]
# **Worked answer.** Let a = 2r + 1 and b = 2s + 1 with integers r and s. Then a + b = 2r + 2s + 2 = 2(r + s + 1), and r + s + 1 is an integer, so a + b is even with witness r + s + 1. The cell checks the witness on 256 pairs and the algebra for all r and s.

# %% [markdown]
# ## Try it 2
#
# Conjecture: "for every integer n, n² − n + 11 is prime." Find the smallest nonnegative counterexample and report it properly.

# %%
values = [(n, n * n - n + 11) for n in range(0, 15)]
print(values)
first = next(n for n, v in values if not is_prime(v))
print("first counterexample: n =", first, "  value:", first * first - first + 11, "= 11 *", (first * first - first + 11) // 11)

# %% [markdown]
# **Worked answer.** `next` takes the first failing candidate produced by the expression inside it. If none existed, this call without a default would raise `StopIteration`. Here n = 11 is an integer, so it is an allowed input, and 11² − 11 + 11 = 121 = 11 × 11, which is not prime. The conjecture is false. The values for n = 0 to 10 are all prime: eleven passing tests and then a failure.

# %% [markdown]
# ## Try it 3
#
# Claim: 1 + 3 + 5 + … + (2n − 1) = n² for every positive integer n. Check the base case, then check the algebra of the inductive step: k² + (2k + 1) must equal (k + 1)².

# %%
total = 0
for n in range(1, 7):
    total += 2 * n - 1
    print(f"n = {n}   sum of the first {n} odd numbers = {total:2}   n*n = {n * n:2}   equal: {total == n * n}")
k = sympy.symbols("k", positive=True, integer=True)
print("k^2 + (2k + 1) factors as", sympy.factor(k**2 + (2 * k + 1)))

# %% [markdown]
# **Worked answer.** Base case: 1 = 1². Step: for an arbitrary integer k ≥ 1, assume the first k odd numbers sum to k². The next term is at position k + 1: 2(k + 1) − 1 = 2k + 2 − 1 = 2k + 1, so the next sum is k² + 2k + 1 = (k + 1)², which is the claim for k + 1. The induction hypothesis is used when the first k terms are replaced by k².

# %% [markdown]
# ## Try it 4
#
# A claimed proof: "Let x be a real number with x² = x. Divide both sides by x. Then x = 1." Find the input for which the argument fails, and state the correct conclusion.

# %%
candidates = [Fraction(k, 2) for k in range(-6, 7)]
solutions = [x for x in candidates if x**2 == x]
print("solutions of x*x == x among the candidates:", [str(x) for x in solutions])
for x in solutions:
    print("x =", x, "  dividing by x is allowed:", x != 0)

# %% [markdown]
# **Worked answer.** x = 0 satisfies x² = x, and the step "divide by x" is not allowed there. The correct argument: x² − x = 0, so x(x − 1) = 0, so x = 0 or x = 1 by the zero-product property. The claimed proof lost the solution 0 by dividing by a quantity that can be zero.

# %% [markdown]
# ## Try it 5
#
# For `relu(x) = max(0, x)`: find a counterexample to `relu(a + b) = relu(a) + relu(b)`, and test `relu(a + b) <= relu(a) + relu(b)` on many pairs.

# %%
def relu(x):
    return max(0, x)


values = range(-6, 7)
unequal = [(x, y) for x in values for y in values if relu(x + y) != relu(x) + relu(y)]
too_big = [(x, y) for x in values for y in values if relu(x + y) > relu(x) + relu(y)]
x, y = unequal[0]
print("first counterexample to equality:", (x, y), "  left:", relu(x + y), "  right:", relu(x) + relu(y))
print("pairs tested:", len(values) ** 2, "  equality fails on:", len(unequal), "  inequality fails on:", len(too_big))

# %% [markdown]
# **Worked answer.** a = −6, b = 1: the left side is relu(−5) = 0 and the right side is 0 + 1 = 1. One counterexample settles that the equality is false. The inequality has no failure among 169 pairs, which supports it; the proof by cases in the lesson's Practice 6 covers all real numbers.

# %% [markdown]
# The temporary figures remain available for reruns while this kernel is running. Keep the setup cell's `tmp` object alive: do not assign another value to `tmp`, run `del tmp`, or call `tmp.cleanup()` while you still need the figures. Removing the last reference to that object can delete its folder; `tmp.cleanup()` deletes it explicitly. Normal kernel shutdown also cleans up. If the files have been removed, or after restarting the kernel, run Step 0 again before a figure cell to recreate the files and `show`. See [Python 3.13 TemporaryDirectory](https://docs.python.org/3.13/library/tempfile.html#tempfile.TemporaryDirectory) (opened 2026-12-09): implicit cleanup occurs "during interpreter shutdown".
