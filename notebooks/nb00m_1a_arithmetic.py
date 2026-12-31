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
# # Notebook 0m-1A: Arithmetic one idea at a time, in Python
#
# Companion to [Math Foundations 1A: Arithmetic one idea at a time](../tutorial/00_math_foundations_1a_arithmetic.md).
# The lesson's checks live in `code/math/arithmetic_steps.py`: a dictionary `EXAMPLES` of small Python programs (one per unit), a function `run_unit(name)` that runs one of them and returns what it printed, and `repeated_addition(terms)` for the lesson's float experiment. This notebook imports that file (nothing is copied), runs its units, and then rebuilds each idea step by step with numbers you can change.
#
# **What you can tinker with**
# - the digits of a numeral and the place-value sum that rebuilds it
# - two numbers to add column by column, with every carry printed
# - a dividend and a divisor: quotient, remainder, the reconstruction check, and how many bags you really need
# - signed moves on a number line (plotted)
# - two fractions to add, with the common part size shown
# - an old and a new value for percentage change versus percentage points
# - group sizes and rates for a weighted average
# - the repetition count of the float experiment `0.1 + 0.1 + ...`, with the error plotted
#
# Every value you can change is marked `# <- edit me`. Change it and re-run that cell (`Shift+Enter`).
#
# **Run time:** about two seconds on a laptop CPU. Nothing is written to disk.
#
# **How to use each step.** Each code cell is preceded by a plain-words description, a **Say it aloud** line (how to read the key expression out loud) and a **Predict first** prompt. Write your prediction on paper *before* running the cell. After the cell, **What to notice** tells you what the output means.

# %% [markdown]
# ## Step 0: import the lesson's code
#
# The notebook folder is `notebooks/`; the lesson code is in `code/math/`. We add that folder to Python's search path (`sys.path`) so that `import arithmetic_steps` finds the file. Importing it only defines things: it prints nothing and writes nothing.
#
# **Say it aloud:** "import arithmetic-steps as `ar`" means "load the file `arithmetic_steps.py` and let me call its contents through the short name `ar`".

# %%
import sys
sys.path.insert(0, "../code/math")     # the lesson's script lives here
sys.path.insert(0, ".")                # nbhelpers.py sits next to this notebook

import math
from fractions import Fraction

import matplotlib.pyplot as plt
import arithmetic_steps as ar
# %matplotlib inline

print("units in the lesson:", len(ar.EXAMPLES))
print("first five unit names:", list(ar.EXAMPLES)[:5])


def show_unit(name):
    """Print a unit's Python program, then what it prints when run."""
    print(f"--- unit '{name}': the program ---")
    print(ar.EXAMPLES[name])
    print(f"--- what it prints (ar.run_unit('{name}')) ---")
    print(ar.run_unit(name), end="")


# %% [markdown]
# **What to notice.** `ar.EXAMPLES` is a dictionary: unit name to program text. The count printed is the number of units in the lesson's reading route. `show_unit` is a two-line helper defined here: it prints the program, then calls the lesson's own `ar.run_unit` to run it.

# %% [markdown]
# ## Step 1 (unit A.1): a count and its name
#
# A list holds one entry per counter. `len(...)` counts the entries; it does not care what they say. Text in quotes (`"05"`) is a name, not an amount.
#
# **Say it aloud:** `len(counters)` is "the length of counters", meaning "how many entries the list has".
#
# **Predict first:** what does `len([])` (an empty list) print?

# %%
show_unit("quantity")

# %% [markdown]
# **What to notice.** The empty list has count zero: zero is a number that records "no items". `"05"` prints with its leading zero because it is text; `5` is the number.

# %% [markdown]
# ## Step 2 (unit A.2): place value, rebuilt from digits
#
# A numeral's digits each count a power of ten: the rightmost digit counts ones, the next tens, then hundreds. Below you type the digits of a numeral as a string; the cell walks from right to left, multiplies each digit by its place value, and adds.
#
# **Say it aloud:** `3 * 100 + 4 * 10 + 7 * 1` is "three hundreds plus four tens plus seven ones".
#
# **Predict first:** for the digits `"0307"`, what does the leading `0` contribute?

# %%
digits = "0307"                         # <- edit me (any string of digits 0-9)

total = 0
for position, ch in enumerate(reversed(digits)):
    place = 10 ** position              # 1, 10, 100, 1000, ...
    contribution = int(ch) * place
    total += contribution
    print(f"digit {ch} in the {place:>5}s place contributes {int(ch)} * {place} = {contribution}")
print("sum of contributions:", total)
print("Python's own int(digits):", int(digits), "-> agree:", total == int(digits))

# %% [markdown]
# **What to notice.** A zero digit contributes nothing but still holds its place: remove the zero between `3` and `7` and the `3` drops from hundreds to tens. The lesson's unit shows the same reconstruction:

# %%
show_unit("whole-place")

# %% [markdown]
# ## Step 3 (unit A.4): addition with carrying, column by column
#
# Adding on paper works column by column from the right. If a column's sum is ten or more, you keep the ones digit and **carry** one ten to the next column. `divmod(s, 10)` gives both at once: `(s // 10, s % 10)`, the carry and the digit to write.
#
# **Say it aloud:** `divmod(15, 10)` is "fifteen divided by ten: one ten, five left over".
#
# **Predict first:** for `68 + 57`, which columns produce a carry?

# %%
a, b = 68, 57                           # <- edit me (two non-negative whole numbers)

da, db = str(a)[::-1], str(b)[::-1]     # digits, rightmost first
carry, written = 0, []
for i in range(max(len(da), len(db))):
    x = int(da[i]) if i < len(da) else 0
    y = int(db[i]) if i < len(db) else 0
    s = x + y + carry
    new_carry, digit = divmod(s, 10)
    print(f"column {i} (the {10**i}s): {x} + {y} + carry {carry} = {s} -> write {digit}, carry {new_carry}")
    written.append(str(digit))
    carry = new_carry
if carry:
    written.append(str(carry))
    print(f"final carry {carry} becomes a new leftmost digit")
column_answer = int("".join(reversed(written)))
print("column method:", column_answer, "| Python a + b:", a + b, "| agree:", column_answer == a + b)

# %% [markdown]
# **What to notice.** A carry is not a trick: ten ones *are* one ten, so moving them to the next column keeps the value the same. Try `99 + 1` to watch a carry ripple through every column.

# %% [markdown]
# ## Step 4 (unit A.7): division, quotient and remainder
#
# Packing `dividend` counters into bags of `divisor`: `dividend // divisor` counts complete bags (the **quotient**), `dividend % divisor` counts what is left (the **remainder**). The reconstruction `divisor * quotient + remainder` must give the dividend back, and the remainder must be at least zero and smaller than the divisor.
#
# **Say it aloud:** `17 // 5` is "seventeen floor-divided by five"; `17 % 5` is "seventeen mod five", the remainder.
#
# **Predict first:** to hold *all* the counters, do you need `quotient` bags or one more?

# %%
dividend, divisor = 17, 5               # <- edit me (dividend >= 0, divisor > 0)

q, r = dividend // divisor, dividend % divisor
print(f"complete bags  q = {dividend} // {divisor} = {q}")
print(f"left over      r = {dividend} % {divisor} = {r}")
print(f"reconstruction: {divisor} * {q} + {r} = {divisor * q + r}  (should be {dividend})")
print("remainder is in range 0 <= r < divisor:", 0 <= r < divisor)
bags_needed = q + (1 if r > 0 else 0)
print("bags needed to hold everything:", bags_needed, "| math.ceil check:", math.ceil(dividend / divisor))

# %% [markdown]
# **What to notice.** "Complete bags" and "bags needed" answer two different questions; they differ exactly when the remainder is not zero. Set `divisor = 0` and you get `ZeroDivisionError` (try it, then set it back): division by zero is undefined because no quotient can reconstruct the dividend.

# %% [markdown]
# ## Step 5 (units A.8 and A.9): signed numbers as moves on a number line
#
# A negative number is a position left of zero, or a change that moves left. Adding a negative moves left; subtracting a negative moves right. The plot draws each move as an arrow starting where the previous one ended.
#
# **Say it aloud:** `5 - (-4)` is "five minus negative four", which equals "five plus four".
#
# **Predict first:** start at `0`, move `-4`, then `-3`, then subtract `-9`. Where do you end?

# %%
start = 0                               # <- edit me
moves = [-4, -3, +9]                    # <- edit me (each move is added; -(-9) is written as +9)

pos, path = start, [start]
for m in moves:
    print(f"{pos:>3} + ({m}) = {pos + m}")
    pos += m
    path.append(pos)
print("final position:", pos)

fig, ax = plt.subplots(figsize=(7, 1.8))
lo, hi = min(path) - 1, max(path) + 1
ax.axhline(0, color="gray", lw=1)
ax.set_xticks(range(lo, hi + 1))
for k, (p0, p1) in enumerate(zip(path, path[1:])):
    ax.annotate("", xy=(p1, 0.15 * (k + 1)), xytext=(p0, 0.15 * (k + 1)),
                arrowprops=dict(arrowstyle="->", color="C%d" % k, lw=2))
    ax.text((p0 + p1) / 2, 0.15 * (k + 1) + 0.04, f"{moves[k]:+d}", ha="center", fontsize=9)
ax.plot([start], [0], "ko"); ax.plot([pos], [0], "rs")
ax.set_xlim(lo, hi); ax.set_ylim(-0.1, 0.15 * (len(moves) + 1)); ax.set_yticks([])
ax.set_title("each arrow is one signed move (black dot = start, red square = end)", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** Negative moves point left, positive moves right; the end point is the sum of the start and every move. The lesson's units confirm the rules:

# %%
show_unit("signed-add")

# %% [markdown]
# ## Step 6 (unit A.10): why negative times negative is positive
#
# Distribution says `(-3) * 4 + (-3) * (-4) = (-3) * (4 + (-4)) = (-3) * 0 = 0`. The first product is negative twelve, so the second product must be the number that cancels it: positive twelve. The cell checks this pattern for any `n` and `m` you choose.
#
# **Say it aloud:** `(-n) * (-m)` is "negative n times negative m".
#
# **Predict first:** what must `(-n) * (-m)` equal so that the sum with `(-n) * m` is zero?

# %%
n, m = 3, 4                             # <- edit me (positive whole numbers)

first = (-n) * m
second = (-n) * (-m)
print(f"(-{n}) * {m}    = {first}")
print(f"(-{n}) * (-{m}) = {second}")
print(f"their sum = {first + second}; distribution says it equals (-{n}) * ({m} + (-{m})) = {(-n) * (m + (-m))}")

# %% [markdown]
# **What to notice.** The sign rule is forced by distribution: if `(-n) * (-m)` were negative, the sum could not be zero.

# %% [markdown]
# ## Step 7 (unit A.11): parentheses decide what happens first
#
# Without parentheses Python (like ordinary maths) multiplies and divides before it adds, and among `*` and `/` it goes left to right. Parentheses override that.
#
# **Say it aloud:** `3 * (4 + 2)` is "three times the quantity four plus two".
#
# **Predict first:** is `18 / 3 * 2` the same as `18 / (3 * 2)`?

# %%
show_unit("order")

# %% [markdown]
# **What to notice.** `/` always gives a float in Python (the `.0`), even when the answer is whole. Left-to-right means `18 / 3 * 2` is `(18 / 3) * 2`.

# %% [markdown]
# ## Step 8 (units A.12 to A.15): adding fractions by making the parts the same size
#
# You can only add counts of the **same** part size. To add `p1/q1 + p2/q2`, choose a common denominator (the least common multiple `lcm(q1, q2)` is the smallest), rescale each fraction to it, add the numerators, then simplify by the greatest common divisor `gcd`. Python's `Fraction` does the same thing exactly, so we check against it.
#
# **Say it aloud:** `Fraction(1, 2)` is "one half": one part out of two equal parts.
#
# **Predict first:** what part size lets you add halves and thirds?

# %%
p1, q1 = 1, 2                           # <- edit me (first fraction p1/q1)
p2, q2 = 1, 3                           # <- edit me (second fraction p2/q2)

common = math.lcm(q1, q2)
s1, s2 = common // q1, common // q2
print(f"common part size: 1/{common}  (lcm of {q1} and {q2})")
print(f"{p1}/{q1} = {p1 * s1}/{common}   (top and bottom times {s1})")
print(f"{p2}/{q2} = {p2 * s2}/{common}   (top and bottom times {s2})")
top = p1 * s1 + p2 * s2
g = math.gcd(top, common)
print(f"sum = {top}/{common}; divide top and bottom by gcd {g} -> {top // g}/{common // g}")
print("Fraction check:", Fraction(p1, q1) + Fraction(p2, q2))

# %% [markdown]
# **What to notice.** Rescaling multiplies top and bottom by the same number, which is multiplying by one, so the value never changes; only the part size does. A common wrong answer adds tops and bottoms separately; compare it here:

# %%
wrong = Fraction(p1 + p2, q1 + q2)
print(f"(p1+p2)/(q1+q2) = {wrong}   versus the true sum {Fraction(p1, q1) + Fraction(p2, q2)}")

# %% [markdown]
# ## Step 9 (units A.16 and A.17): multiplying is "part of a part", dividing is "how many fit"
#
# `a * b` for fractions means "take the fraction `b` of `a`" (multiply tops, multiply bottoms). `a / b` asks "how many `b`s fit into `a`?", which equals `a` times the reciprocal of `b` (flip `b` upside down).
#
# **Say it aloud:** `Fraction(3, 4) / Fraction(1, 2)` is "three quarters divided by one half".
#
# **Predict first:** how many halves fit into three quarters: less than one, exactly one, or more than one?

# %%
a = Fraction(3, 4)                      # <- edit me
b = Fraction(1, 2)                      # <- edit me (not zero)

print(f"{a} * {b} = {a * b}   (part of a part: tops {a.numerator}*{b.numerator}, bottoms {a.denominator}*{b.denominator})")
recip = 1 / b
print(f"reciprocal of {b} is {recip};  {a} * {recip} = {a * recip}")
print(f"{a} / {b} = {a / b}   (same as times the reciprocal: {a / b == a * recip})")

# %% [markdown]
# **What to notice.** Dividing by a fraction smaller than one gives a bigger result, because many small pieces fit.

# %% [markdown]
# ## Step 10 (units A.20 and A.21): percent, percentage change and percentage points
#
# Percent means "per hundred": `x %` is `x / 100`. A **percentage change** compares a change with the *old* value: `(new - old) / old * 100`. A **percentage-point** difference just subtracts two percentages. They are different questions.
#
# **Say it aloud:** `Fraction(new - old, old) * 100` is "the change divided by the old value, times one hundred".
#
# **Predict first:** a rate rising from 40% to 50% — is that "10 percent" higher, or something else?

# %%
old, new = 40, 50                       # <- edit me (old must not be 0)

change = new - old
pct_change = Fraction(change, old) * 100
print(f"change = {new} - {old} = {change}")
print(f"percentage change = {change}/{old} * 100 = {pct_change} %  (= {float(pct_change):.2f} %)")
print(f"if these are percentages, the difference is {change} percentage points")

up, down = Fraction(6, 5), Fraction(4, 5)       # +20 % then -20 %
print(f"100 up 20% then down 20%: 100 * {up} * {down} = {100 * up * down}")

# %% [markdown]
# **What to notice.** The percentage change and the percentage-point difference are different numbers for the same pair. And a rise followed by an equal-percentage fall does not return to the start, because the second percentage is taken of a different base.

# %% [markdown]
# ## Step 11 (units A.22 and A.23): an average must keep its weights
#
# Two groups have success rates `small_ok/small_n` and `large_ok/large_n`. The overall rate is total successes over total trials. Averaging the two rates instead gives each *group* equal weight, which is only right if the groups are the same size.
#
# **Say it aloud:** `(small_ok + large_ok) / (small_n + large_n)` is "total successes over total trials".
#
# **Predict first:** with a small group at 70% and a large group at 50%, is the overall rate closer to 70% or to 50%?

# %%
small_ok, small_n = 7, 10               # <- edit me
large_ok, large_n = 45, 90              # <- edit me

r_small, r_large = Fraction(small_ok, small_n), Fraction(large_ok, large_n)
mean_of_rates = (r_small + r_large) / 2
overall = Fraction(small_ok + large_ok, small_n + large_n)
print(f"rates: small {r_small} = {float(r_small):.0%}, large {r_large} = {float(r_large):.0%}")
print(f"mean of the two rates (each group weight 1/2): {mean_of_rates} = {float(mean_of_rates):.0%}")
print(f"overall rate (each trial weight 1/{small_n + large_n}): {overall} = {float(overall):.0%}")

# %% [markdown]
# **What to notice.** The overall rate sits near the large group's rate, because that group contributes most of the trials. Make `small_n == large_n` and the two averages agree.

# %% [markdown]
# ## Step 12 (units A.25 and A.26): powers, zero and negative exponents
#
# `2 ** k` multiplies `k` copies of 2. Each step down in `k` divides by 2, which is what makes `2 ** 0 == 1` and `2 ** -1 == 1/2`: the pattern continues.
#
# **Say it aloud:** `2 ** -3` is "two to the power negative three", which is "one over two cubed".
#
# **Predict first:** what is `base ** 0` for a nonzero base?

# %%
base = 2                                # <- edit me (nonzero whole number)

for k in range(3, -4, -1):
    value = Fraction(base) ** k
    print(f"{base} ** {k:>2} = {str(value):>6}")

# %% [markdown]
# **What to notice.** Reading down the column, each value is the one above divided by the base. That is the reason, not a rule to memorise. `Fraction` keeps the negative powers exact; Python's plain `2 ** -3` gives the float `0.125`.

# %% [markdown]
# ## Step 13 (unit A.31): stored floats are not exact fractions
#
# A computer stores a float in binary with finitely many digits. One half fits exactly; one tenth does not (it repeats in binary, as one third repeats in decimal). `Fraction(0.1)` reveals the exact value the float actually stores.
#
# **Say it aloud:** `Fraction(0.1)` is "the exact fraction equal to the stored float 0.1", while `Fraction("0.1")` is "the exact fraction one tenth".
#
# **Predict first:** does `0.1 + 0.2 == 0.3` print `True`?

# %%
show_unit("represented")
print()
print("the float 0.1 actually stores exactly:", Fraction(0.1))
print("one tenth is exactly:               ", Fraction("0.1"))
print("difference (stored - intended):     ", Fraction(0.1) - Fraction(1, 10))

# %% [markdown]
# **What to notice.** The stored value is extremely close to one tenth but not equal. The grouping example `(a + b) + c` versus `a + (b + c)` shows that float addition is not always associative: the small `1.0` gets lost when it is added to a huge number first.

# %% [markdown]
# ## Step 14 (the lesson's 🔬 Do experiment): add 0.1 again and again
#
# `ar.repeated_addition(terms)` adds the float `0.1` to a running total `terms` times and returns three things: the stored total, the exact intended value `terms/10`, and the exact error (stored minus intended). This is the same function `arithmetic_steps.py --experiment --terms N` runs.
#
# **Say it aloud:** `total, target, error = ar.repeated_addition(10)` is "add one tenth ten times; give me the total, the target and the error".
#
# **Predict first:** with `terms = 10`, is the error zero, positive or negative? (Write it in your lesson log before running.)

# %%
terms = 10                              # <- edit me (a positive whole number)

total, target, error = ar.repeated_addition(terms)
print("stored sum:      ", repr(total))
print("exact target:    ", target)
print("stored - target: ", error, f"(about {float(error):.3e})")
print("exact agreement: ", error == 0)

# %% [markdown]
# **What to notice.** Compare with the lesson's `--terms 3` and `--terms 20` runs by changing `terms`. Now look at many counts at once: the plot shows the error for every repetition count from 1 to `max_terms`.

# %%
max_terms = 100                         # <- edit me

ns = list(range(1, max_terms + 1))
errs = [float(ar.repeated_addition(k)[2]) for k in ns]
exact = [k for k, e in zip(ns, errs) if e == 0]
print(f"counts with exact agreement among 1..{max_terms}: {len(exact)}; the first few: {exact[:10]}")
print(f"largest |error| seen: {max(abs(e) for e in errs):.3e} at terms = {ns[max(range(len(errs)), key=lambda i: abs(errs[i]))]}")

fig, ax = plt.subplots(figsize=(7, 3))
ax.axhline(0, color="gray", lw=1)
ax.plot(ns, errs, ".-", ms=4)
ax.set_xlabel("terms (how many times 0.1 was added)")
ax.set_ylabel("stored sum - exact terms/10")
ax.set_title("repeated float addition drifts away from the exact sum", fontsize=10)
plt.tight_layout(); plt.show()

# %% [markdown]
# **What to notice.** The error is tiny but not zero for most counts, it can have either sign, and it tends to grow as rounding errors accumulate. One count that happens to agree exactly does not prove a general law, which is the lesson's point about stating which arithmetic a claim concerns.

# %% [markdown]
# ## Step 15: the lesson's own exercise check
#
# `ar.check_exercises()` runs `assert` statements for the answers to every unit's practice exercises. It prints nothing when they all hold, and raises `AssertionError` if any is false.

# %%
ar.check_exercises()
print(f"all exercise answers hold for {len(ar.EXERCISE_CHECKS)} units")

# %% [markdown]
# ## Try it
#
# Do each one on paper first: write the prediction, then change the number, re-run, and compare. Each exercise is followed by a worked answer cell that runs.
#
# **Try it 1.** In Step 4, pack 95 records into batches of 16. Predict the quotient, the remainder, and how many batches process everything.

# %%
# Worked answer 1: the same steps as Step 4 with dividend 95 and divisor 16.
q1_, r1_ = divmod(95, 16)
print("quotient", q1_, "remainder", r1_, "| check 16 *", q1_, "+", r1_, "=", 16 * q1_ + r1_)
print("batches to process everything:", q1_ + (r1_ > 0))

# %% [markdown]
# **Try it 2.** In Step 8, add `2/5 + 1/6`. Predict the common part size before running.

# %%
# Worked answer 2
c = math.lcm(5, 6)
print("common part size 1 /", c, "->", 2 * (c // 5), "/", c, "+", 1 * (c // 6), "/", c, "=", Fraction(2, 5) + Fraction(1, 6))

# %% [markdown]
# **Try it 3.** In Step 10, a price goes from 80 to 100. Then from 60 down to 45. Predict both percentage changes. Are they equal? Why, when the changes (20 and 15) are different?

# %%
# Worked answer 3
for o, nw in [(80, 100), (60, 45)]:
    print(f"{o} -> {nw}: change {nw - o}, percentage change {Fraction(nw - o, o) * 100} %")
print("each change is a quarter of its own old value, so the percentages have the same size (opposite signs)")

# %% [markdown]
# **Try it 4.** In Step 11, make the two groups the same size: `small_ok, small_n = 7, 10` and `large_ok, large_n = 5, 10`. Predict whether the mean of the rates now equals the overall rate.

# %%
# Worked answer 4
rs, rl = Fraction(7, 10), Fraction(5, 10)
print("mean of rates:", (rs + rl) / 2, "| overall:", Fraction(7 + 5, 10 + 10), "| equal:", (rs + rl) / 2 == Fraction(12, 20))

# %% [markdown]
# **Try it 5.** In Step 13, predict whether `Fraction(0.25) == Fraction(1, 4)` and whether `Fraction(0.2) == Fraction(1, 5)`. Which denominators can a binary float store exactly?

# %%
# Worked answer 5
for x, frac in [(0.25, Fraction(1, 4)), (0.2, Fraction(1, 5)), (0.375, Fraction(3, 8))]:
    print(f"Fraction({x}) == {frac}: {Fraction(x) == frac}")
print("a finite binary float stores exactly only fractions whose (reduced) denominator is a power of two")
