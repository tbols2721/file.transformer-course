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
# # Notebook 0m-1B: Prime numbers, step by step, in Python
#
# Companion to [Math Foundations 1B: Prime numbers](../tutorial/00_math_foundations_1b_prime_numbers.md).
# The lesson's code is `code/math/primes.py`. It defines small, plain functions (`divides`, `divisors`, `trial_division`, `sieve`, `prime_factors`, `gcd_steps`, `mod_table` and others) and "transcript" functions whose names start with `show_` (`show_trace`, `show_factor`, `show_gcd` ...) that print the step-by-step tables the lesson quotes. This notebook imports that file (nothing is copied) and calls those functions with numbers you can change.
#
# **What you can tinker with**
# - the number whose divisors are listed, and the number whose primality test is traced one division at a time
# - the three stopping rules (`naive`, `sqrt`, `odd`) and the range over which their work is counted and plotted
# - the limit of the Sieve of Eratosthenes, drawn as a coloured grid
# - the number that is factored by repeated division, and the pair whose gcd and lcm are computed two ways
# - how far the prime-counting function is plotted against `x / ln x`
# - the modulus of a multiplication table (prime or composite), drawn as a heatmap
# - the keys and the bucket count of a toy hash table; the constants of a toy random-number generator; the two primes of a toy RSA key
#
# Every value you can change is marked `# <- edit me`. Change it and re-run that cell (`Shift+Enter`).
#
# **Run time:** a few seconds on a laptop CPU. Nothing is written to disk and no randomness is used except one seeded NumPy generator.
#
# **How to use each step.** Before each code cell there is a plain-words description, a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper *before* you run the cell. After the cell, **What to notice** says what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code
#
# **Say it aloud:** "import primes as `pr`": "load the file `primes.py`; I will call its functions as `pr.something`."

# %%
import sys
sys.path.insert(0, "../code/math")     # the lesson's script lives here

import math

import numpy as np
import matplotlib.pyplot as plt
import primes as pr
# %matplotlib inline

print("functions the lesson exports:", ", ".join(pr.__all__))

# %% [markdown]
# **What to notice.** Importing printed nothing by itself: the file only defines functions. Everything below is a call to one of the names on that list.

# %% [markdown]
# ## P.1 and P.2 The Python you need: names, comparisons, `range`, `for`, `if`, `while`
#
# Four tools carry the whole lesson:
# - `range(a, b)` produces the integers from `a` up to **but not including** `b`, in steps of 1; it is empty if `b <= a`;
# - `for d in range(a, b):` runs the indented lines once for each of those numbers, with `d` bound to each in turn;
# - `if condition:` runs the indented lines only when the condition is `True`;
# - `while condition:` repeats the indented lines for as long as the condition stays `True`.
#
# **Say it aloud:** `for d in range(2, 6):` is "for d in range two to six", meaning d takes the values two, three, four, five. `d * d <= n` is "d times d is less than or equal to n".
#
# **Predict first:** which values does `range(start, stop)` list below? How many times does the `while` loop run?

# %%
start, stop = 2, 6                     # <- edit me
n = 30                                 # <- edit me

print(f"list(range({start}, {stop})) =", list(range(start, stop)), " <- the stop value itself is left out")
for d in range(start, stop):
    if n % d == 0:
        print(f"  d = {d}: {n} % {d} == 0 is True, so the if-block runs")
    else:
        print(f"  d = {d}: {n} % {d} = {n % d}, not 0, so the else-block runs")
d, rounds = 2, 0
while d * d <= n:
    rounds = rounds + 1
    d = d + 1
print(f"the while loop ran {rounds} times and stopped when d = {d}, because {d}*{d} = {d * d} > {n}")

# %% [markdown]
# **What to notice.** With step 1 and the stop above the start, `range` stops one short of its second argument; that is why loops that must *include* a bound write `bound + 1`. Otherwise it is empty. A `while` loop checks its condition before every round, so `d` ends at the first value that fails the condition.

# %% [markdown]
# ## P.3, P.4 and P.5 Divisibility, factors, and remainders
#
# "`a` **divides** `b`", written `a | b`, means `b = a * k` for some whole number `k`: the division leaves remainder zero. Python computes the remainder with `%` and the whole-number quotient with `//`; `divmod(b, a)` gives both. They always satisfy `b == a * q + r`.
#
# **Say it aloud:** `a | b` is "a divides b". `b % a` is "b mod a": the remainder when b is divided by a. `b // a` is "b floor-divided by a".
#
# **Predict first:** list every divisor of `n` by hand. What are the quotient and remainder of `b` divided by `a`, and of `-b` divided by `a`?

# %%
n = 12                                 # <- edit me: the number whose divisors are listed
b, a = 17, 5                           # <- edit me: a division with a remainder

pr.show_divisors(n)
print()
for dividend in (b, -b):
    q, r = divmod(dividend, a)
    print(f"divmod({dividend}, {a}) = ({q}, {r})   check: {a} * {q} + {r} = {a * q + r}")
print(f"pr.divides({a}, {b}) = {pr.divides(a, b)}    pr.divides({a}, {a * 3}) = {pr.divides(a, a * 3)}")
print(f"zero: pr.divides(0, 0) = {pr.divides(0, 0)}, pr.divides(0, {b}) = {pr.divides(0, b)}, pr.divides({a}, 0) = {pr.divides(a, 0)}")

# %% [markdown]
# **What to notice.** Divisors come in pairs whose product is `n`; the smaller member of each pair is never larger than the square root of `n`. That fact returns in P.8. For a negative dividend Python's remainder is still between `0` and `a - 1` (for a positive `a`), so the quotient is rounded *down*, not toward zero.

# %% [markdown]
# ### Picture: how many divisors does each number have?
#
# **Predict first:** which heights will the bars of the prime numbers have?

# %%
upto = 60                              # <- edit me

counts = [len(pr.divisors(k)) for k in range(1, upto + 1)]
colours = ["#c2541b" if c == 2 else "#1f5fa8" for c in counts]
fig, ax = plt.subplots(figsize=(10, 2.8))
ax.bar(range(1, upto + 1), counts, color=colours)
ax.set(xlabel="n", ylabel="number of divisors", title="orange = exactly two divisors = prime")
plt.show()
print("numbers with exactly two divisors:", [k for k, c in zip(range(1, upto + 1), counts) if c == 2])
most = max(counts)
print("most divisors:", most, "for n =", [k for k, c in zip(range(1, upto + 1), counts) if c == most])

# %% [markdown]
# **What to notice.** This is the definition of P.6 as a picture: a **prime** is a whole number greater than 1 with exactly two divisors, 1 and itself. The number 1 has only one divisor, so it is not prime. Every other number above 1 is **composite**.

# %% [markdown]
# ## P.6 and P.7 Testing primality by trial division
#
# To test a nonnegative integer `n`, first reject `n < 2`. For `n > 1`, try divisors from 2 to `n - 1`, or use the shorter candidate ranges explained below. If any division leaves remainder 0, `n` is composite and that divisor is a witness. If none does, `n` is prime. `pr.show_trace` prints every division; `pr.trial_division` returns the verdict, the number of divisions used and the witness.
#
# **Say it aloud:** "ninety-seven mod two is one, so two does not divide ninety-seven."
#
# **Predict first:** is `n` prime? How many divisions does the traced method need? How many would the `naive` method (try every `d` from 2 to `n - 1`) need?

# %%
n = 97                                 # <- edit me (try 91, 1, 2, 221)
method = "sqrt"                        # <- edit me: "naive", "sqrt" or "odd" ("naive" prints one line per candidate: long for a big prime)

pr.show_trace(n, method)
print()
for each in pr.METHODS:
    print(f"pr.trial_division({n}, {each!r}) returns {pr.trial_division(n, each)}")

# %% [markdown]
# **What to notice.** For a composite number the test stops at the first divisor found, so it is usually short. For a prime every candidate must be tried, so primes are the expensive case; compare the `divisions` field of the three methods. The next three sections explain why the two shorter methods are still correct.

# %% [markdown]
# ## P.8 Why stopping at the square root is enough
#
# For positive factors, if `n = d * e` with `d <= e`, then `d * d <= d * e = n`. So a composite `n` always has a divisor `d` with `2 <= d <= math.isqrt(n)`. For an integer `n > 1`, if no divisor in that range divides `n`, no larger divisor below `n` can exist either. The number itself still divides `n`.
#
# **Say it aloud:** "if n has a factor pair, the smaller factor is at most the square root of n."
#
# **Predict first:** write every factor pair of `n`. What is the largest "smaller factor"? Compare it with the integer square root.

# %%
n = 36                                 # <- edit me (try 97, 100, 221)

root = math.isqrt(n)
print(f"math.isqrt({n}) = {root}   because {root}*{root} = {root * root} <= {n} < {(root + 1) ** 2} = {root + 1}*{root + 1}")
for d in pr.divisors(n):
    if d * d <= n:
        print(f"  {n} = {d} * {n // d}    smaller factor {d} <= {root}")
print()
pr.show_trace(n, "sqrt")

# %% [markdown]
# **What to notice.** Every pair has one member at or below the integer square root. So the `sqrt` method tries far fewer candidates than the naive one and still cannot miss a divisor.

# %% [markdown]
# ## P.9 Integer square roots and the float trap
#
# `n ** 0.5` computes the square root as a floating-point number, which holds only about 16 significant digits. For large `n` it can be slightly wrong, and `int(n ** 0.5)` can then be off by one in either direction. `math.isqrt(n)` works with whole numbers only and is always exact.
#
# **Say it aloud:** `math.isqrt(n)` is "the integer square root of n": the largest whole number whose square is at most n.
#
# **Predict first:** for which sizes of `n` do you expect `int(n ** 0.5)` and `math.isqrt(n)` to disagree?

# %%
pr.show_float_sqrt()

print()
tests = [10 ** 6, (10 ** 8 + 7) ** 2, (10 ** 9 + 7) ** 2 - 1, (2 ** 53 + 5) ** 2]   # <- edit me
for n in tests:
    exact, tempting = math.isqrt(n), pr.float_root_bound(n)
    print(f"n = {n}: isqrt = {exact}, int(n**0.5) = {tempting}, difference = {exact - tempting}")

# %% [markdown]
# **What to notice.** A positive difference means the float bound is too small. When that happens, a loop that stops there never tries the one divisor that matters, and reports a composite number as prime. Use `math.isqrt`, or write the loop condition as `d * d <= n`, which needs no square root at all.

# %% [markdown]
# ## P.10 and the Do block: skipping even divisors, and measuring the saving
#
# After trying 2, no other even number can be the *smallest* divisor, so the `odd` method tries 2 once and then only 3, 5, 7, ... up to the square root. The lesson's experiment counts the divisions each method uses.
#
# **Say it aloud:** "naive is about n divisions for a prime; sqrt is about root n; odd is about half of root n."
#
# **Predict first:** for the prime 7919, estimate the three counts before you run the cell.

# %%
numbers = [97, 91, 7919, 1000001, 1000003]   # <- edit me: single numbers to test
limits = [100, 1000, 10000]                  # <- edit me: totals for every n from 2 to N (naive gets slow above 20000)

pr.show_experiment(limits, numbers)

# %% [markdown]
# **What to notice.** Read the row for a large prime: the naive count is close to `n`, the `sqrt` count close to its square root. Composite numbers with a small factor cost almost nothing by any method. The last two columns show the saving as a ratio.

# %% [markdown]
# ### Picture: divisions needed for each `n`, by method
#
# The table above gives totals. The plot shows every single `n`, which the lesson can only describe: primes trace out the upper curve, composites stay near the bottom.

# %%
plot_upto = 400                        # <- edit me

ns = list(range(2, plot_upto + 1))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
for method, colour in zip(pr.METHODS, ("#999999", "#1f5fa8", "#c2541b")):
    work = [pr.trial_division(n, method).divisions for n in ns]
    ax[0].plot(ns, work, ".", ms=3, color=colour, label=method)
    ax[1].plot(ns, work, ".", ms=3, color=colour, label=method)
    print(f"{method:<6} total divisions for n = 2..{plot_upto}: {sum(work):>7}   worst single n: {max(work)}")
ax[0].set(xlabel="n", ylabel="divisions", title="linear axis: naive hides the others")
ax[1].set(xlabel="n", yscale="log", title="log axis: all three visible")
ax[1].plot(ns, [math.sqrt(n) for n in ns], "-", lw=0.8, color="black", label="sqrt(n)")
ax[0].legend(); ax[1].legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** On the linear axis the naive points for primes lie on the diagonal line "divisions = n - 2". On the log axis you can see the `sqrt` points for primes hugging the black square-root curve and the `odd` points at about half that height.

# %% [markdown]
# ## P.11 The Sieve of Eratosthenes
#
# To find *all* primes up to a nonnegative integer limit, write down the integers from 2 through that limit. Limits 0 and 1 give an empty list. For each number `p` still standing, cross out its multiples starting at `p * p`. Stop when `p * p` exceeds the limit. What is left is prime.
#
# Why does the square-root bound apply to a *prime* divisor? Choose the smallest divisor `d > 1` of a composite `n`. P.8 puts it at most at the square root. If `d` were composite, a smaller divisor of `d` would also divide `n`, contradicting minimality. Thus `d` is prime. This connects the factor-pair argument to the sieve.
#
# **Say it aloud:** "for each surviving p, cross out p squared, p squared plus p, p squared plus two p, and so on."
#
# **Predict first:** for the limit below, which values of `p` do any crossing out? Why can the crossing start at `p * p` instead of `2 * p`?

# %%
limit = 30                             # <- edit me

pr.show_sieve_trace(limit)

# %% [markdown]
# **What to notice.** Each multiple `k * p` with `2 <= k < p` has a smaller prime factor, so an earlier round already crossed it out. The prime-divisor argument above decides when the sieve can stop. The loop checks `p * p <= limit` before inspecting the board; it stops at the first integer that fails this condition.

# %% [markdown]
# ### Picture: the sieve as a coloured grid
#
# Each cell is one number. Its colour says **which prime crossed it out first**; white cells survived and are the primes.

# %%
limit = 120                            # <- edit me
width = 12                             # <- edit me: numbers per row (try 6, 10, 30 and look at the columns)

first_crosser = {}
for p in pr.sieve(math.isqrt(limit)):
    for multiple in range(p * p, limit + 1, p):
        first_crosser.setdefault(multiple, p)
rows = math.ceil(limit / width)
grid = np.full((rows, width), np.nan)
small = sorted(set(first_crosser.values()))
fig, ax = plt.subplots(figsize=(0.55 * width + 1, 0.42 * rows + 1))
for k in range(1, limit + 1):
    r, c = divmod(k - 1, width)
    if k in first_crosser:
        grid[r, c] = small.index(first_crosser[k])
    ax.text(c, r, str(k), ha="center", va="center", fontsize=8,
            fontweight="bold" if k in pr.sieve(limit) else "normal")
im = ax.imshow(grid, cmap=plt.get_cmap("Set2", max(len(small), 1)), vmin=-0.5, vmax=max(len(small), 1) - 0.5)
ax.set_xticks([]); ax.set_yticks([])
cbar = plt.colorbar(im, ax=ax, ticks=range(len(small)), fraction=0.03)
cbar.ax.set_yticklabels([f"crossed out by {p}" for p in small])
ax.set_title(f"sieve up to {limit}: white cells are prime (1 is neither)")
plt.show()
found, crossings = pr.sieve_counted(limit)
print(f"primes up to {limit}: {len(found)} of them; crossing-off steps: {crossings}; primes that did the crossing: {small}")

# %% [markdown]
# **What to notice.** With `width = 6` every prime above 3 sits in one of two columns, because every other column holds multiples of 2 or 3. Change `width` and look for the stripes each prime makes.

# %%
pr.show_sieve_cost([30, 100, 1000, 10000, 100000])     # <- edit me: limits for the cost table

# %% [markdown]
# **What to notice.** The last column (crossing-off steps per number) grows very slowly as the limit grows a thousandfold. The sieve does only a little more than a constant amount of work per number; testing each number separately by trial division does much more.

# %% [markdown]
# ## P.12 and P.13 Prime factorization, and why it is unique
#
# To factor `n`: try `d = 2`. While `d` divides `n`, record `d` and replace `n` by `n // d`. Otherwise move to the next `d`. Stop when `d * d > n`; whatever is left above 1 is itself prime. The **Fundamental Theorem of Arithmetic** says every whole number above 1 has exactly one such list of primes, apart from their order.
#
# **Say it aloud:** "three hundred sixty equals two cubed times three squared times five." `n //= d` is "n becomes n floor-divided by d".
#
# **Predict first:** factor `n` by hand before you run the trace.

# %%
n = 360                                # <- edit me (try 97, 1001, 1024, 2 * 3 * 5 * 7 * 11)

pr.show_factor(n)
print()
exponents = pr.factorization(n)
print("as a dictionary prime -> exponent:", exponents)
print("multiplied back together:", pr.from_factorization(exponents), "  equals n:", pr.from_factorization(exponents) == n)

# %% [markdown]
# **What to notice.** The loop never records a composite `d`: by the time `d` reaches, say, 4, every factor of 2 has already been divided out, so 4 cannot divide what is left. The leftover above 1 is prime by P.11's prime-divisor argument. The dictionary form (prime to exponent) is the number's "fingerprint"; the next section uses it.

# %% [markdown]
# ## P.14 and P.15 gcd and lcm: from factorizations, and by Euclid's algorithm
#
# The **greatest common divisor** takes each shared prime to the *smaller* of its two exponents. The **least common multiple** takes every prime to the *larger* exponent. Euclid's algorithm finds the gcd with no factoring at all: replace `(a, b)` by `(b, a % b)` until `b` is 0.
#
# **Say it aloud:** "gcd of a and b"; "a equals b times q plus r".
#
# **Predict first:** factor both numbers, then build the gcd and the lcm from the exponents. How many division steps will Euclid need?

# %%
a, b = 1071, 462                       # <- edit me (try two neighbouring Fibonacci numbers such as 987, 610)

fa, fb = pr.factorization(a), pr.factorization(b)
print(f"{a} = {pr.format_factorization(a)}")
print(f"{b} = {pr.format_factorization(b)}")
for p in sorted(set(fa) | set(fb)):
    ea, eb = fa.get(p, 0), fb.get(p, 0)
    print(f"  prime {p}: exponents {ea} and {eb} -> gcd uses min = {min(ea, eb)}, lcm uses max = {max(ea, eb)}")
g, l = pr.gcd_from_factorizations(a, b), pr.lcm_from_factorizations(a, b)
print(f"gcd = {g}, lcm = {l};  check gcd * lcm = {g * l} and a * b = {a * b}")
print()
pr.show_gcd(a, b)

# %% [markdown]
# **What to notice.** Both routes give the same gcd, and `gcd * lcm == a * b`. Euclid's route needs only a handful of divisions even when the numbers are far too large to factor.

# %% [markdown]
# ### Picture: how many steps does Euclid's algorithm take?
#
# Each cell is a pair `(a, b)`; the colour is the number of division steps.

# %%
size = 60                              # <- edit me

steps = np.array([[len(pr.gcd_steps(x, y)) for x in range(1, size + 1)] for y in range(1, size + 1)])
fig, ax = plt.subplots(figsize=(5, 4.2))
im = ax.imshow(steps, origin="lower", extent=(0.5, size + 0.5, 0.5, size + 0.5), cmap="viridis")
ax.set(xlabel="a", ylabel="b", title="division steps of Euclid's algorithm")
plt.colorbar(im, ax=ax); plt.show()
worst = int(steps.max())
ys, xs = np.where(steps == worst)
print(f"most steps for 1 <= a, b <= {size}: {worst}, reached by (a, b) =", [(int(x) + 1, int(y) + 1) for x, y in zip(xs, ys)])

# %% [markdown]
# **What to notice.** The step count stays tiny everywhere. The worst pairs are neighbouring Fibonacci numbers, where every quotient is 1 and the numbers shrink as slowly as possible.

# %% [markdown]
# ## P.16 There are infinitely many primes
#
# Euclid's argument: take any finite list of primes, multiply them, add 1. The result leaves remainder 1 when divided by each prime on the list, so its prime factors are all *missing* from the list. Hence no finite list is complete.
#
# **Say it aloud:** "the product of the first k primes, plus one."
#
# **Predict first:** is "product plus one" always prime itself?

# %%
k = 7                                  # <- edit me

pr.show_euclid_numbers(k)
primes, number, factors = pr.euclid_numbers(k)[-1]
print("\nremainders of", number, "by each listed prime:", [number % p for p in primes])

# %% [markdown]
# **What to notice.** The number is not always prime. The argument only needs its prime factors to be new, and the factorization column shows they are.

# %% [markdown]
# ## P.17 How primes thin out
#
# Write `pi(x)` for the number of primes up to `x`. The Prime Number Theorem says `pi(x)` is close to `x / ln(x)` in the sense that their ratio tends to 1.
#
# **Say it aloud:** `pi(x)` is "pi of x", the prime-counting function (nothing to do with circles). `ln(x)` is "the natural log of x".
#
# **Predict first:** roughly what share of the numbers below one million is prime: a half, a tenth, a hundredth?

# %%
top_power = 6                          # <- edit me (7 takes about a second longer)

pr.show_density(top_power)

xs = np.unique(np.logspace(1, top_power, 60).astype(int))
all_primes = np.array(pr.sieve(10 ** top_power))
pi = np.searchsorted(all_primes, xs, side="right")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
ax[0].loglog(xs, pi, label="pi(x)")
ax[0].loglog(xs, xs / np.log(xs), "--", label="x / ln x")
ax[0].set(xlabel="x", title="count of primes up to x"); ax[0].legend()
ax[1].semilogx(xs, pi / xs, label="share pi(x) / x")
ax[1].semilogx(xs, 1 / np.log(xs), "--", label="1 / ln x")
ax[1].set(xlabel="x", title="share of numbers up to x that are prime"); ax[1].legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Primes never stop, but they become rarer: near `x`, about one number in `ln(x)` is prime. The ratio column moves toward 1 slowly.

# %% [markdown]
# ## P.18 Modular arithmetic
#
# Working "modulo `n`" means keeping only remainders after division by `n`. Two numbers are **congruent** modulo `n` when they leave the same remainder, equivalently when `n` divides their difference.
#
# **Say it aloud:** `a ≡ b (mod n)` is "a is congruent to b, mod n".
#
# **Predict first:** in the multiplication table modulo a *prime*, can a row (other than row 0) contain 0? What about modulo a composite number?

# %%
moduli = [7, 12]                       # <- edit me: compare a prime with a composite modulus
a, b = 38, 17                          # <- edit me

for n in moduli:
    print(f"{a} % {n} = {a % n}, {b} % {n} = {b % n}  ->  congruent mod {n}: {pr.congruent(a, b, n)}")
print()
pr.show_mod_table(moduli[0], "mul")

fig, axes = plt.subplots(1, len(moduli), figsize=(4.4 * len(moduli), 3.8))
for ax, n in zip(np.atleast_1d(axes), moduli):
    table = np.array(pr.mod_table(n, "mul"))
    ax.imshow(table, cmap="viridis")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, table[i, j], ha="center", va="center", fontsize=7,
                    color="red" if table[i, j] == 0 and i and j else "white")
    zero_rows = [i for i in range(1, n) if 0 in table[i, 1:]]
    ax.set(title=f"(a * b) % {n}", xlabel="b", ylabel="a", xticks=range(n), yticks=range(n))
    print(f"mod {n}: nonzero rows that contain a 0: {zero_rows}")
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Modulo a prime, every nonzero row is a rearrangement of all the remainders, so every nonzero number can be "divided by". Modulo a composite, the rows of numbers sharing a factor with the modulus hit 0 (the red entries) and repeat values. This is why primes appear in hashing and cryptography.

# %% [markdown]
# ## P.19 Hash tables and bucket counts
#
# A hash table puts a key into bucket `key % m`. If the keys share a factor with `m`, they pile into a few buckets. A prime `m` shares a factor only with keys that are multiples of `m` itself.
#
# **Say it aloud:** "key mod m is the bucket number."
#
# **Predict first:** the keys below are all multiples of 4. With 8 buckets, how many buckets get used? With 7?

# %%
step, how_many = 4, 100                # <- edit me: keys are step*0, step*1, ..., step*(how_many - 1)
bucket_counts = [8, 7]                 # <- edit me

keys = [step * j for j in range(how_many)]
fig, axes = plt.subplots(1, len(bucket_counts), figsize=(4.5 * len(bucket_counts), 2.8))
for ax, m in zip(np.atleast_1d(axes), bucket_counts):
    loads = [0] * m
    for key in keys:
        loads[key % m] = loads[key % m] + 1
    used = sum(1 for load in loads if load > 0)
    print(f"m = {m}: loads {loads}  buckets used: {used}  largest load: {max(loads)}  gcd(step, m) = {pr.gcd(step, m)}")
    ax.bar(range(m), loads)
    ax.set(title=f"m = {m} buckets", xlabel="bucket", ylabel="keys", xticks=range(m))
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The number of buckets used is `m / gcd(step, m)`. A prime bucket count is a cheap defence against patterned keys, though it fails if the keys are multiples of that prime: set `step` equal to the prime to see it.

# %% [markdown]
# ## P.20 Seeds and congruential generators
#
# A "random" number generator is a fixed rule applied again and again. The simplest is the linear congruential generator: `x = (a * x + c) % m`. The starting `x` is the **seed**. The same seed always gives the same sequence, which is what makes experiments repeatable.
#
# **Say it aloud:** "x becomes a times x plus c, mod m."
#
# **Predict first:** the values lie between 0 and `m - 1`, so the sequence must repeat. After at most how many steps?

# %%
seed, a, c, m = 7, 5, 3, 16            # <- edit me (try a = 4, or c = 2)
count = 20                             # <- edit me


def lcg(seed, a, c, m, count):
    """The lesson's generator: apply x = (a*x + c) % m `count` times and collect the values."""
    values, x = [], seed
    for _ in range(count):
        x = (a * x + c) % m
        values.append(x)
    return values


values = lcg(seed, a, c, m, count)
first_repeat = next((i for i, x in enumerate(values) if x in values[:i]), None)
print("values:", values)
print("same seed, same values:", lcg(seed, a, c, m, 5) == lcg(seed, a, c, m, 5), "   seed + 1 gives:", lcg(seed + 1, a, c, m, 5))
print("distinct values seen:", len(set(values)), "of a possible", m,
      "| first repeated value at position:", first_repeat)
print("NumPy, seed 0 twice, then seed 1:", np.random.default_rng(0).integers(0, 100, 5),
      np.random.default_rng(0).integers(0, 100, 5), np.random.default_rng(1).integers(0, 100, 5))
fig, ax = plt.subplots(figsize=(8, 2.6))
ax.plot(range(1, count + 1), values, "o-")
ax.set(xlabel="step", ylabel="x", title=f"x = ({a}*x + {c}) % {m}, seed {seed}")
plt.show()

# %% [markdown]
# **What to notice.** With the lesson's constants the generator visits every value once before repeating; with a badly chosen `a` or `c` it gets stuck or cycles early. Whether the full period is reached depends on what `a`, `c` and `m` have in common, which is a divisibility question.

# %% [markdown]
# ## P.21 Integer overflow is arithmetic modulo a power of two
#
# A Python `int` grows as large as needed. A NumPy `int64` has exactly 64 bits, so its arithmetic is done modulo `2 ** 64` and results that do not fit "wrap around" silently.
#
# **Say it aloud:** "int sixty-four holds values from minus two to the sixty-three up to two to the sixty-three minus one."
#
# **Predict first:** what does NumPy give for the largest `int64` plus 1?

# %%
big = 2 ** 63 - 1                      # the largest int64
x, y = 3_000_000_000, 4_000_000_000    # <- edit me: two factors whose product does not fit in 64 bits

print("Python int :", big, "+ 1 =", big + 1)
wrapped = np.array([big], dtype=np.int64) + 1
print("NumPy int64:", big, "+ 1 =", int(wrapped[0]))
print("difference is a multiple of 2**64:", (big + 1 - int(wrapped[0])) % 2 ** 64 == 0)
product = np.array([x], dtype=np.int64) * np.array([y], dtype=np.int64)
print(f"{x} * {y}: Python {x * y}, NumPy int64 {int(product[0])}, congruent mod 2**64: {pr.congruent(x * y, int(product[0]), 2 ** 64)}")

# %% [markdown]
# **What to notice.** NumPy's answer is wrong as a whole number but right modulo `2 ** 64`, and NumPy did not raise an error for it. When counts or token ids may be large, check the dtype.

# %% [markdown]
# ## P.22 Why factoring large numbers is hard: a toy RSA
#
# RSA publishes `n = p * q` (two secret primes multiplied) and an exponent `e`. Encrypting is `message ** e % n`. Decrypting needs a number `d` that can be computed easily only by someone who knows `p` and `q`. With small primes, trial division recovers them at once; with primes hundreds of digits long it would take about `sqrt(n)` divisions, which is out of reach.
#
# **Say it aloud:** `pow(m, e, n)` is "m to the e, mod n".
#
# **Predict first:** how many trial divisions does it take to factor the public `n` below?

# %%
p, q = 61, 53                          # <- edit me: two different primes
e = 17                                 # <- edit me: must share no factor with (p - 1) * (q - 1)
message = 65                           # <- edit me: any whole number from 0 to p*q - 1

assert pr.is_prime(p) and pr.is_prime(q) and p != q, "p and q must be two different primes"
n, phi = p * q, (p - 1) * (q - 1)
assert pr.gcd(e, phi) == 1, f"e = {e} shares a factor with phi = {phi}; choose another e"
d = pow(e, -1, phi)
cipher = pow(message, e, n)
print(f"public: n = {n}, e = {e}     secret: d = {d}  (check e * d % phi = {e * d % phi})")
print(f"encrypt {message} -> {cipher};  decrypt {cipher} -> {pow(cipher, d, n)}")
print("messages that fail to round-trip:", sum(pow(pow(mm, e, n), d, n) != mm for mm in range(n)))
attack = pr.trial_division(n, "odd")
print(f"attack by trial division: found {attack.divisor} * {n // attack.divisor} after {attack.divisions} divisions")
digits = len(str(2 ** 2048))
print(f"a real 2048-bit n has {digits} digits; its square root has about {len(str(2 ** 1023))} digits, "
      f"so trial division would need a number of steps with that many digits")

# %% [markdown]
# **What to notice.** Multiplying two primes is one step; undoing it by trial division costs about the square root of `n` steps. That gap between an easy direction and a hard one is what the security of RSA rests on. (Real attacks use better methods than trial division, and real RSA adds padding; this is only the arithmetic core.)

# %% [markdown]
# ## P.23 Python pitfalls in one place
#
# The lesson's functions refuse inputs that would give a silently wrong answer. Each line below is one pitfall and the message you get.
#
# **Predict first:** which of these calls raise an error, and of which kind (`TypeError` or `ValueError`)?

# %%
attempts = [("is_prime(7.0)   float, not int", lambda: pr.is_prime(7.0)),
            ("is_prime(True)  bool is not a number here", lambda: pr.is_prime(True)),
            ("is_prime(-7)    negative", lambda: pr.is_prime(-7)),
            ("prime_factors(0)", lambda: pr.prime_factors(0)),
            ("is_prime(1)", lambda: pr.is_prime(1)),
            ("is_prime(2)", lambda: pr.is_prime(2))]
for label, call in attempts:
    try:
        print(f"{label:<45} -> {call()}")
    except (TypeError, ValueError) as err:
        print(f"{label:<45} -> {type(err).__name__}: {err}")
print("range(2, 2) is empty:", list(range(2, 2)), "| 7 / 2 =", 7 / 2, "(a float) | 7 // 2 =", 7 // 2, "| 2 ** 0.5 ** 2 =", 2 ** 0.5 ** 2)

# %% [markdown]
# **What to notice.** 1 is not prime and 2 is; both are edge cases a hand-written loop often gets wrong. `/` always returns a float, even when the division is exact; use `//` and `%` for whole-number work. `**` groups from the right, so `2 ** 0.5 ** 2` is `2 ** (0.5 ** 2)`.

# %% [markdown]
# ## Try it
#
# For each exercise, **write your prediction first**, then run the answer cell.
#
# ### Try 1: the largest gap between neighbouring primes
# Below `limit`, which two neighbouring primes are furthest apart?

# %%
limit = 1000                           # <- edit me
ps = pr.sieve(limit)
gaps = [(q - p, p, q) for p, q in zip(ps, ps[1:])]
gap, lo, hi = max(gaps)
print(f"largest gap below {limit}: {gap}, between {lo} and {hi}; every number between them is composite:")
print("  ", {k: pr.format_factorization(k) for k in range(lo + 1, min(hi, lo + 7))}, "...")
print("twin primes (gap 2) below", limit, ":", sum(1 for g, _, _ in gaps if g == 2), "pairs")

# %% [markdown]
# ### Try 2: a number that fools a careless test
# Find a composite number that survives division by 2, 3, 5 and 7. What is the smallest one, and why?
# In the loop condition, `or` is true if either condition is true. It tests the second condition only if the first is false. `any(...)` is true if at least one tested remainder is zero.

# %%
small_primes = [2, 3, 5, 7]            # <- edit me
n = 2
while pr.is_prime(n) or any(n % p == 0 for p in small_primes):
    n += 1
print(f"smallest composite with no factor in {small_primes}: {n} = {pr.format_factorization(n)}")
print("next prime after the list:", pr.first_primes(len(small_primes) + 1)[-1], "and its square:", pr.first_primes(len(small_primes) + 1)[-1] ** 2)

# %% [markdown]
# ### Try 3: predict the factorization of a product
# Without multiplying, write the factorization of `a * b` from those of `a` and `b`.

# %%
a, b = 84, 90                          # <- edit me
fa, fb = pr.factorization(a), pr.factorization(b)
summed = {p: fa.get(p, 0) + fb.get(p, 0) for p in sorted(set(fa) | set(fb))}
print(f"{a} -> {fa};  {b} -> {fb}")
print("add the exponents:", summed, "->", pr.from_factorization(summed), "  a * b =", a * b, "  factorization(a*b) =", pr.factorization(a * b))

# %% [markdown]
# ### Try 4: which multipliers give a full-period generator?
# For `m = 16` and `c = 3`, which values of `a` make `x = (a*x + c) % m` visit all 16 values?

# %%
m, c, seed = 16, 3, 7                  # <- edit me
full = [a for a in range(1, m) if len(set(lcg(seed, a, c, m, m))) == m]
print(f"multipliers a with full period {m}: {full}")
print("a - 1 for each of them:", [a - 1 for a in full], " <- what do these have in common with m?")

# %% [markdown]
# ### Try 5: break the toy RSA key and read the message
# You see only `n`, `e` and a ciphertext. Recover the message.

# %%
n_public, e_public, ciphertext = 3233, 17, 2790      # <- edit me
found = pr.trial_division(n_public, "odd")
p_found, q_found = found.divisor, n_public // found.divisor
d_found = pow(e_public, -1, (p_found - 1) * (q_found - 1))
print(f"n = {p_found} * {q_found} (found in {found.divisions} divisions); private exponent d = {d_found}")
print("recovered message:", pow(ciphertext, d_found, n_public))

# %% [markdown]
# **Where next.** Return to the lesson's "Check yourself" block and answer it without the notebook. The square-root idea, the `%` operator and seeds all return in later chapters.
