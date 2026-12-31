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
# # Prereq 019 workbench: counting and combinatorics
#
# Companion to [lesson 019](../../prereq/lessons/02_algebra/019_counting_and_combinatorics.md) and its step-by-step layer. The notebook follows the lesson's order: name one outcome, multiply or add, strings and ordered selections, subsets, repeated letters, Pascal's recurrence, the binomial theorem, complements, splits, and the lesson's own program.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell (Shift+Enter). After the cell, **What to notice** says what the output shows. If your prediction was wrong, find the step where your reasoning and the output part ways before you move on.
#
# **What you can change.** Every value you can change is marked `# <- edit me`. Change it, predict again, rerun the cell.
#
# **Run time:** a few seconds. Standard library, Matplotlib and SymPy only. Nothing is written to disk.

# %% [markdown]
# ## Step 0: load the tools
#
# This cell imports the counting functions of the standard library and loads the lesson's figure script, `code/prereq_steps/figures/f019.py`, so that the notebook can redraw the lesson's pictures with your numbers.
#
# **Say it aloud:** "from itertools import product" is "fetch the function product from the module itertools".
#
# **Predict first:** the cell only loads tools and prints one line itself. How many drawing functions does the lesson's figure script define, if the lesson shows six pictures?

# %%
import importlib.util
import math
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, permutations, product
from pathlib import Path

import matplotlib.pyplot as plt
# %matplotlib inline

script = Path("../../code/prereq_steps/figures/f019.py")
spec = importlib.util.spec_from_file_location("f019", script)
f019 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f019)
print("figure functions:", [name for name in dir(f019) if name.startswith("fig_")])

# %% [markdown]
# **What to notice.** Six names, one per picture. Loading the script drew nothing: it only defined functions. Each takes the plotting module and the numbers of its picture.

# %% [markdown]
# ## Step 1: one question, four problems
#
# The cell lists every outcome of "pick `k` items from `pool`" under the four combinations of "does order matter?" and "may an item be reused?".
#
# **Say it aloud:** "What is one outcome? Does order matter? May an item be used twice?"
#
# **Predict first:** for `pool = "ABC"` and `k = 2`, write the four counts. Then change the pool to `"ABCD"` and predict again before running.

# %%
pool = "ABC"   # <- edit me
k = 2          # <- edit me

cases = [
    ("order yes, reuse yes", product(pool, repeat=k)),
    ("order yes, reuse no ", permutations(pool, k)),
    ("order no,  reuse yes", combinations_with_replacement(pool, k)),
    ("order no,  reuse no ", combinations(pool, k)),
]
for label, selections in cases:
    shown = ["".join(t) for t in selections]
    print(label, "| count", len(shown), "|", shown)

# %% [markdown]
# **What to notice.** The four rules for "pick two of three" give counts 9, 6, 6, 3. Different collections of outcomes can have the same size. In the two "order no" rows Python shows one representative order for each outcome and never shows `BA` next to `AB`. A counting problem is not stated until the two questions are answered. Try `k = 1`: all four rules give the same count.

# %% [markdown]
# ## Step 2: the multiplication rule and its limit
#
# The cell stores, for each first choice, the list of second choices allowed after it. It adds the branch counts and compares the sum with the product "number of first choices times number of second choices".
#
# **Say it aloud:** "m ways for the first choice, and for each of them n ways for the second, give m times n."
#
# **Predict first:** with the dictionary as written (blue has one hat), what is the sum of branch counts, and what does the product `3 * 2` claim? Then give blue both hats and predict again.

# %%
hats_for = {
    "red": ["cap", "beanie"],
    "blue": ["cap"],                  # <- edit me: try ["cap", "beanie"]
    "green": ["cap", "beanie"],
}

branch_counts = [len(hats_for[shirt]) for shirt in hats_for]
print("branch counts:", branch_counts)
print("sum of branch counts:", sum(branch_counts))
print("product, first choices x largest branch:", len(hats_for) * max(branch_counts))
print("all branches equal?", len(set(branch_counts)) == 1)

fig = f019.fig_decision_tree(plt)
plt.show()

# %% [markdown]
# **What to notice.** The sum is always the number of leaves. The product equals it only when "all branches equal?" prints `True`. The picture is the lesson's: the left tree has equal branches (6 leaves), the right tree does not (5 leaves).

# %% [markdown]
# ## Step 3: the addition rule with overlap
#
# The cell builds two sets of integers, the multiples of `p` and the multiples of `q` from 1 to `top`, and counts their union two ways.
#
# **Say it aloud:** "the size of A union B equals the size of A plus the size of B minus the size of A intersect B."
#
# **Predict first:** for `p = 2`, `q = 3`, `top = 10`: the four numbers |A|, |B|, |A∩B|, |A∪B|. Then predict for `top = 100`.

# %%
p = 2      # <- edit me
q = 3      # <- edit me
top = 10   # <- edit me

A = {x for x in range(1, top + 1) if x % p == 0}
B = {x for x in range(1, top + 1) if x % q == 0}
print("|A| =", len(A), " |B| =", len(B), " |A and B| =", len(A & B))
print("wrong, plain sum:        ", len(A) + len(B))
print("right, overlap removed:  ", len(A) + len(B) - len(A & B))
print("counted from the union:  ", len(A | B))

# %% [markdown]
# **What to notice.** The plain sum is too large by exactly the size of the overlap. Set `q = 4`, `p = 2`: every multiple of 4 is a multiple of 2, the overlap is all of B, and the union is A.

# %% [markdown]
# ## Step 4: strings with reuse, n to the power k
#
# The cell lists all strings of each length from 0 to `longest` over `alphabet` and compares the count with `n ** k`.
#
# **Say it aloud:** "n to the power k: n choices at each of k positions."
#
# **Predict first:** for the alphabet `"01"`, the counts for lengths 0, 1, 2, 3. What does the row for length 0 contain?

# %%
alphabet = "01"   # <- edit me
longest = 3       # <- edit me (keep it small: the lists grow fast)

for length in range(longest + 1):
    strings = ["".join(t) for t in product(alphabet, repeat=length)]
    print("length", length, "| count", len(strings), "| formula", len(alphabet) ** length, "|", strings)

# %% [markdown]
# **What to notice.** Length 0 has one string, the empty string `''`: the count is 1, not 0. Each extra position multiplies the count by the size of the alphabet.

# %% [markdown]
# ## Step 5: factorial and the falling product
#
# The cell computes `n!` with a loop that prints every partial product, then `P(n, k)` as a product of exactly `k` factors, and checks both against the library. It then redraws the lesson's two trees for your letters.
#
# **Say it aloud:** "For one through n picks, P of n and k is the product of k factors: n, n minus one, down to n minus k plus one. For zero picks the product has no factors and equals one."
#
# **Predict first:** for `n = 5`, `k = 2`: the five partial products of 5!, the two factors of P(5,2), and the value. What will `P(n, k)` be if you set `k = 6`?

# %%
n = 5   # <- edit me
k = 2   # <- edit me

running = 1
for factor in range(1, n + 1):
    running = running * factor
    print(factor, "factorial =", running)

falling = 1
for i in range(k):
    falling = falling * (n - i)
    print("factor", n - i, "-> product", falling)

print("falling product:", falling, "| math.perm:", math.perm(n, k))
if 0 <= k <= n:
    print("factorial quotient n!/(n-k)!:", math.factorial(n) // math.factorial(n - k))
else:
    print("factorial quotient: not defined here, because n - k =", n - k, "is negative")

fig = f019.fig_replacement(plt, letters="ABC")   # <- edit me: try "ABCD"
plt.show()

# %% [markdown]
# **What to notice.** The falling product has exactly `k` factors. At k = 0 the loop never runs: the empty product stays 1 and has no last factor. With `k > n` one factor is 0 and the count is 0, while the factorial quotient is not defined. In the picture, forbidding reuse removes one leaf under every branch, so a product still works and the second factor is one smaller.

# %% [markdown]
# ## Step 6: from ordered selections to subsets
#
# The cell lists the ordered selections of `k` people, groups those that contain the same people, and checks that every group has the same size `k!`. It then redraws the lesson's grid.
#
# **Say it aloud:** "n choose k equals P of n and k, divided by k factorial." The count C(n,k) is also called a **binomial coefficient**; Step 9 explains that name.
#
# **Predict first:** for five people and `k = 2`: how many ordered selections, how many groups, and what is the size of each group? Then predict all three for `k = 3`.

# %%
people = "ABCDE"   # <- edit me
k = 2              # <- edit me

groups = {}
for selection in permutations(people, k):
    key = "".join(sorted(selection))
    groups.setdefault(key, []).append("".join(selection))

ordered_count = sum(len(g) for g in groups.values())
print("ordered selections:", ordered_count, "= P(n,k) =", math.perm(len(people), k))
print("group sizes that occur:", sorted({len(g) for g in groups.values()}), "and k! =", math.factorial(k))
print("number of groups:", len(groups), "= C(n,k) =", math.comb(len(people), k))
for key in list(groups)[:3]:
    print(key, "<-", groups[key])

fig = f019.fig_ordered_unordered(plt, people=people)
plt.show()

# %% [markdown]
# **What to notice.** One group size occurs, and it is `k!`. That is the hypothesis that makes the division legal. In the grid every striped cell names the same subset as its mirror image across the diagonal.

# %% [markdown]
# ## Step 7: arrangements when letters repeat
#
# The cell counts the distinct arrangements of a word two ways: by the formula n!/(n₁! n₂! ...) and by listing all labelled arrangements and keeping the distinct ones.
#
# **Say it aloud:** "n factorial divided by the product of the factorials of the letter counts."
#
# **Predict first:** for `"AAB"`: the labelled count, the letter counts, the denominator and the answer. Then predict for `"AABB"`.

# %%
word = "AAB"   # <- edit me (up to about 9 letters; the enumeration builds n! tuples)

letter_counts = {letter: word.count(letter) for letter in sorted(set(word))}
denominator = 1
for letter in letter_counts:
    denominator = denominator * math.factorial(letter_counts[letter])

print("letter counts:", letter_counts)
print("labelled arrangements n!:", math.factorial(len(word)))
print("denominator:", denominator)
print("formula:", math.factorial(len(word)) // denominator)
distinct = sorted(set("".join(t) for t in permutations(word)))
print("enumerated:", len(distinct), "| first few:", distinct[:6])

# %% [markdown]
# **What to notice.** The formula and the enumeration agree. For AABB, each of the 2 orders of the A labels allows both orders of the B labels. The multiplication rule gives `2! × 2! = 4` representatives of each displayed string, so `24/4 = 6`. The general factorial quotient is called a **multinomial coefficient** when the letter counts sum to n. With all letters different the denominator is 1 and the answer is n!. With two kinds of letter, k of one and n − k of the other, the formula is C(n, k).

# %% [markdown]
# ## Step 8: Pascal's recurrence
#
# The cell builds the triangle with the recurrence only (no factorials), compares it with `math.comb`, and marks one entry and its two parents in the lesson's picture.
#
# **Say it aloud:** "n choose k equals n minus one choose k, plus n minus one choose k minus one."
#
# **Predict first:** write rows 0 to 6 by hand. Which two entries add up to the entry in row 6, position 3?

# %%
last_row = 6   # <- edit me (the picture accepts up to 9)
n_mark = 6     # <- edit me (row of the marked entry)
k_mark = 3     # <- edit me (position of the marked entry; 1 <= k_mark <= n_mark - 1)

rows = [[1]]
for n in range(1, last_row + 1):
    previous = rows[n - 1]
    row = [1]
    for k in range(1, n):
        row.append(previous[k] + previous[k - 1])
    row.append(1)
    rows.append(row)

for n, row in enumerate(rows):
    print(n, row, "sum", sum(row))
print("agrees with math.comb:", all(rows[n][k] == math.comb(n, k) for n in range(last_row + 1) for k in range(n + 1)))

fig = f019.fig_pascal(plt, rows=last_row + 1, n_mark=n_mark, k_mark=k_mark)
plt.show()

# %% [markdown]
# **What to notice.** The inner loop runs over `1 <= k <= n - 1`, the range of the theorem; the two edge ones are set directly. Every row sum is a power of two, which Step 9 explains.

# %% [markdown]
# ## Step 9: the binomial theorem
#
# The cell expands (a + b)^n by listing every way to take `a` or `b` from each of the n factors, tallies the choices by their number of b's, and checks the formula with numbers. It then draws (a + b)² as an area.
#
# **Say it aloud:** "a plus b, all to the n, equals the sum for k from zero to n of n choose k, times a to the n minus k, times b to the k."
#
# **Predict first:** for `n = 3`: how many choices in total, and the tally by number of b's. For `a = 3`, `b = 2`: the four terms and their sum.

# %%
n = 3   # <- edit me
a = 3   # <- edit me
b = 2   # <- edit me

tally = [0] * (n + 1)
for choice in product("ab", repeat=n):
    tally[choice.count("b")] += 1
print("choices in total:", sum(tally), "= 2**n =", 2**n)
print("tally by number of b's:", tally)
print("binomial coefficients: ", [math.comb(n, k) for k in range(n + 1)])

terms = [math.comb(n, k) * a ** (n - k) * b**k for k in range(n + 1)]
print("terms:", terms, "| sum:", sum(terms), "| (a + b)**n:", (a + b) ** n)
print("the tempting wrong formula a**n + b**n:", a**n + b**n)

fig = f019.fig_binomial_square(plt, a=a, b=b)
plt.show()

# %% [markdown]
# **What to notice.** The tally and the binomial coefficients are the same list: a coefficient is a count of choices. The wrong formula keeps only the first and last terms. In the picture the two striped rectangles are the middle term 2ab. Set `b = 0` and the wrong formula becomes right, which is why a test with 0 tests little.

# %% [markdown]
# ## Step 10: complements, "exactly", "at most"
#
# The cell lists all bit strings of length `n`, tallies them by number of ones, and answers three questions by listing and by formula. The bar chart is the lesson's, with your numbers.
#
# **Say it aloud:** "at least one equals all minus none."
#
# **Predict first:** for `n = 5`: the six tallies; the number of strings with at least one 1; with at most two ones.

# %%
n = 5         # <- edit me (up to about 12)
at_most = 2   # <- edit me

strings = ["".join(bits) for bits in product("01", repeat=n)]
by_ones = [0] * (n + 1)
for s in strings:
    by_ones[s.count("1")] += 1

print("strings:", len(strings))
print("tally by number of ones:", by_ones)
print("at least one 1: listed", sum(1 for s in strings if "1" in s), "| formula 2**n - 1 =", 2**n - 1)
print("at most", at_most, "ones: listed", sum(1 for s in strings if s.count("1") <= at_most),
      "| formula", sum(math.comb(n, k) for k in range(at_most + 1)))

fig = f019.fig_bits(plt, n=n, at_most=at_most)
plt.show()

# %% [markdown]
# **What to notice.** "At least one" is every bar except the first. "At most two" is the first three bars, and it includes the bar at k = 0. The chart is symmetric because swapping every 0 and 1 matches strings with k ones to strings with n − k ones.

# %% [markdown]
# ## Step 11: a split into labelled groups
#
# The cell lists every way to split `total` samples into a training group of `train_size` and a validation group of the rest.
#
# **Say it aloud:** "six choose four: once the training group is chosen, the validation group is determined."
#
# **Predict first:** for 6 samples and a training group of 4: how many splits? How many "splits" would the wrong product C(6,4) × C(6,2) claim?

# %%
total = 6        # <- edit me
train_size = 4   # <- edit me

samples = list(range(total))
splits = []
for train in combinations(samples, train_size):
    validation = tuple(s for s in samples if s not in train)
    splits.append((train, validation))

print("splits:", len(splits), "= C(total, train_size) =", math.comb(total, train_size))
for train, validation in splits[:3]:
    print("train", train, "| validation", validation)
print("wrong product:", math.comb(total, train_size) * math.comb(total, total - train_size))

# %% [markdown]
# **What to notice.** The validation group is computed, not chosen, so it adds a factor of 1. The wrong product counts pairs of groups that share samples.

# %% [markdown]
# ## Step 12: the lesson's program
#
# The cell is the program of the lesson's "Python calculation" section with `n` and `k` as names you can change.
#
# **Say it aloud:** "math dot comb of n and k: n choose k."
#
# **Predict first:** the six printed lines for `n = 5`, `k = 2`. Then set `n = 0`, `k = 0` and predict again: which lines are 1 and which are 0?

# %%
n = 5   # <- edit me
k = 2   # <- edit me

print(math.factorial(n))
print(math.perm(n, k))
print(math.comb(n, k))
print(len(list(combinations(range(n), k))))
print(sum(math.comb(n, j) for j in range(n + 1)))
print(math.comb(n, 0), math.comb(n, n + 1))

# %% [markdown]
# **What to notice.** For n = 5, k = 2: 120, 20, 10, 10, 32, and `1 0`. For n = 0, k = 0 every line that counts "choose nothing" is 1, and the last value, choosing one item from none, is 0.

# %% [markdown]
# ## Step 13: a plot you can change, how fast the three counts grow
#
# The cell plots, for a fixed pool size `n`, the three counts for k picks: strings with reuse (n^k), ordered selections without reuse (P(n,k)) and subsets (C(n,k)). The vertical axis is logarithmic: each gridline is ten times the one below.
#
# **Say it aloud:** "n to the k is at least P of n and k, which is at least n choose k."
#
# **Predict first:** for `n = 10`: which curve keeps rising to the right edge, which one rises and then falls back to 1, and at which k is the subset count largest?

# %%
n = 10   # <- edit me

ks = list(range(n + 1))
powers = [n**k for k in ks]
ordered = [math.perm(n, k) for k in ks]
subsets = [math.comb(n, k) for k in ks]
print("k:      ", ks)
print("n**k:   ", powers)
print("P(n,k): ", ordered)
print("C(n,k): ", subsets)
print("largest C(n,k) at k =", max(ks, key=lambda k: subsets[k]), "| sum of C(n,k) =", sum(subsets), "= 2**n =", 2**n)

fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(ks, powers, "o-", color="#0072B2", label="n^k: ordered, reuse allowed")
ax.plot(ks, ordered, "s--", color="#D55E00", label="P(n,k): ordered, no reuse")
ax.plot(ks, subsets, "^:", color="#009E73", label="C(n,k): unordered, no reuse")
ax.set_yscale("log")
ax.set_xlabel("k = number of picks")
ax.set_ylabel("number of outcomes (logarithmic scale)")
ax.set_title(f"Three ways to pick k items from n = {n}: the counts separate quickly")
ax.set_xticks(ks)
ax.grid(True, which="major", alpha=0.3)
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** All three start at 1 for k = 0 and agree at k = 1. After that they separate: P(n,k) is n^k with the repeats removed, and C(n,k) is P(n,k) divided by k!. The subset count is symmetric, largest at the middle and back to 1 at k = n. P(n,n) equals P(n,n−1): the last item is forced.

# %% [markdown]
# ## Step 14: the investigation, where the subsets are
#
# The cell computes the fraction of all subsets of an n-element set whose size lies within `half_width` of n/2, with exact integers, and plots the fraction of subsets at each size.
#
# **Say it aloud:** "the sum of n choose k over the window, divided by two to the n."
#
# **Predict first:** for `n = 100`, `half_width = 5` (sizes 45 to 55, eleven of the 101 possible sizes): is the fraction above or below one half?

# %%
n = 100          # <- edit me (even numbers keep the window centred)
half_width = 5   # <- edit me

low, high = n // 2 - half_width, n // 2 + half_width
inside = sum(math.comb(n, k) for k in range(low, high + 1))
fraction = Fraction(inside, 2**n)
print("sizes", low, "to", high, ":", high - low + 1, "of", n + 1, "possible sizes")
print("fraction of all subsets:", round(float(fraction), 6))

ks = list(range(n + 1))
shares = [float(Fraction(math.comb(n, k), 2**n)) for k in ks]
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.bar(ks, shares, color=["#E69F00" if low <= k <= high else "#56B4E9" for k in ks],
       edgecolor=["black" if low <= k <= high else "none" for k in ks], linewidth=0.5)
ax.axvline(low - 0.5, color="black", linestyle="--")
ax.axvline(high + 0.5, color="black", linestyle="--")
ax.set_xlabel("k = size of the subset")
ax.set_ylabel("fraction of all subsets with size k")
ax.set_title(f"Subsets of a {n}-element set: sizes between the dashed lines hold {float(fraction):.1%}")
plt.show()

# %% [markdown]
# **What to notice.** About 73 % of the subsets have one of eleven sizes near the middle. The bars far from the middle are too small to see. Try `n = 1000` with `half_width = 50`: the same relative width holds almost everything. The window is marked by the dashed lines and by outlined bars, not only by colour.

# %% [markdown]
# ## Try it 1
#
# Count the strings of length four over the letters A, B, C: first with reuse allowed, then with no letter used twice. Predict both numbers, and explain the second in one sentence, before you run the answer.

# %%
# Worked answer 1
letters = "ABC"
with_reuse = list(product(letters, repeat=4))
without_reuse = list(permutations(letters, 4))
print("with reuse:", len(with_reuse), "= 3**4 =", 3**4)
print("without reuse:", len(without_reuse), "= P(3,4) =", math.perm(3, 4))
print("falling product 3 * 2 * 1 * 0 =", 3 * 2 * 1 * 0)

# %% [markdown]
# **Answer 1.** 81 and 0. Four positions cannot be filled from three letters without using one twice: the fourth factor of the falling product is 3 − 3 = 0.

# %% [markdown]
# ## Try it 2
#
# From six people, count (a) the ways to give three different roles to three different people and (b) the three-person committees. Say how the two numbers are related before you run the answer.

# %%
# Worked answer 2
six = "ABCDEF"
roles = list(permutations(six, 3))
committees = list(combinations(six, 3))
print("role assignments:", len(roles), "= 6 * 5 * 4 =", 6 * 5 * 4)
print("committees:", len(committees), "= 120 / 3! =", 120 // math.factorial(3))
print("ratio:", len(roles) // len(committees), "= 3! =", math.factorial(3))

# %% [markdown]
# **Answer 2.** 120 and 20. Each committee of three can receive the three roles in 3! = 6 ways, so the ordered count is six times the unordered count.

# %% [markdown]
# ## Try it 3
#
# Count the distinct arrangements of the letters AABB. List them by hand first; there are few enough.

# %%
# Worked answer 3
word = "AABB"
distinct = sorted(set("".join(t) for t in permutations(word)))
print(distinct)
print("count:", len(distinct), "| formula 4!/(2! 2!) =", math.factorial(4) // (math.factorial(2) * math.factorial(2)))
print("also C(4,2) =", math.comb(4, 2), ": choose the two positions of the A's")

# %% [markdown]
# **Answer 3.** Six: AABB, ABAB, ABBA, BAAB, BABA, BBAA. Labelling the letters gives 4! = 24 arrangements. For each of 2 orders of the A labels, there are 2 orders of the B labels. The multiplication rule gives 2! × 2! = 4 representatives per displayed string; dividing 24 by 4 gives 6.

# %% [markdown]
# ## Try it 4
#
# For bit strings of length six, count those with (a) exactly two ones, (b) at least one 1, (c) at most one 1. For each, write the list of values of k before any arithmetic.

# %%
# Worked answer 4
six_bits = ["".join(bits) for bits in product("01", repeat=6)]
exactly_two = [s for s in six_bits if s.count("1") == 2]
at_least_one = [s for s in six_bits if s.count("1") >= 1]
at_most_one = [s for s in six_bits if s.count("1") <= 1]
print("exactly two: ", len(exactly_two), "= C(6,2) =", math.comb(6, 2))
print("at least one:", len(at_least_one), "= 2**6 - 1 =", 2**6 - 1)
print("at most one: ", len(at_most_one), "= C(6,0) + C(6,1) =", math.comb(6, 0) + math.comb(6, 1))
print("the at-most-one strings:", at_most_one)

# %% [markdown]
# **Answer 4.** (a) k = 2: C(6,2) = 15. (b) k = 1, ..., 6, easier as all minus none: 64 − 1 = 63. (c) k = 0 or 1: 1 + 6 = 7; the list shows the all-zero string, the case that is easy to forget.

# %% [markdown]
# ## Try it 5
#
# Expand (x + 2)^4 with binomial coefficients: write the five terms C(4,k) · x^(4−k) · 2^k by hand. Then check with SymPy, and check the number 3^4 by setting x = 1.

# %%
# Worked answer 5
import sympy

coefficients = [math.comb(4, k) * 2**k for k in range(5)]
print("coefficients of x**4, x**3, x**2, x, 1:", coefficients)
x = sympy.symbols("x")
print("sympy:", sympy.expand((x + 2) ** 4))
print("at x = 1 the coefficients add to", sum(coefficients), "= 3**4 =", 3**4)

# %% [markdown]
# **Answer 5.** x⁴ + 8x³ + 24x² + 32x + 16. Each coefficient is a binomial count times a power of two: 1·1, 4·2, 6·4, 4·8, 1·16. Setting x = 1 turns the identity into 1 + 8 + 24 + 32 + 16 = 81 = 3⁴, an independent check of the arithmetic.
