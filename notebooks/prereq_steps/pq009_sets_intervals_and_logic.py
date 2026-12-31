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
# # Prereq 009 workbench: sets, intervals and logical claims
#
# Companion to [lesson 009](../../prereq/lessons/02_algebra/009_sets_intervals_and_logic.md). The notebook follows the lesson's order. It uses the standard library, NumPy and Matplotlib only, runs in a few seconds, and writes nothing outside a temporary folder.
#
# **How to use each step.** Before each code cell a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means. Every value that you can change is marked `# <- edit me`. Change it, predict again, and run again.
#
# **What you can change**
# - the two sets `A` and `B` and the universe `U`
# - the ends and bracket shapes of an interval, drawn on a number line
# - the two predicates of an implication, tested over a range of integers
# - the finite domain of a quantified claim
# - the seed of the three-set experiment
# - the token list behind an attention mask, drawn as a grid

# %% [markdown]
# ## Step 0: imports and the lesson's figure script
#
# This cell loads NumPy and Matplotlib, then loads the lesson's figure script `code/prereq_steps/figures/f009.py` by its path and asks it to draw the five figures into a temporary folder. It reads the images into memory so that `show(name)` can display them again after the last cell removes that folder.
#
# **Say it aloud:** "import numpy as np" is "load the NumPy library and call it np".
#
# **Predict first:** how many figure files will the script report?

# %%
import importlib.util
import random
import tempfile
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

spec = importlib.util.spec_from_file_location("f009", Path("..") / ".." / "code" / "prereq_steps" / "figures" / "f009.py")
f009 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f009)
tmp = tempfile.TemporaryDirectory()
figure_files = {p.name: p for p in f009.make(Path(tmp.name))}
figure_images = {name: plt.imread(path) for name, path in figure_files.items()}
# %matplotlib inline


def show(name):
    """Display one of the lesson's figures."""
    image = figure_images[name]
    fig, ax = plt.subplots(figsize=(image.shape[1] / 110, image.shape[0] / 110))
    ax.imshow(image)
    ax.axis("off")
    plt.show()


print(sorted(figure_files))

# %% [markdown]
# **What to notice.** Five file names, one per figure of the lesson. They were drawn again a moment ago. The last cell removes their temporary folder, while the image copies remain in memory for this Python session. These five figures show the lesson's fixed examples; the editable plots in Steps 6 and 11 follow your inputs.

# %% [markdown]
# ## Step 1: a set is decided by its members
#
# The cell builds a set twice, with a different order and a repeated entry, and compares. It also compares the same entries as lists.
#
# **Say it aloud:** `2 in A` is "two is in A", the mathematics `2 ∈ A`. `len(A)` is "the cardinality of A".
#
# **Predict first:** is `A == C`? How many members has `C`? Are the two lists equal?

# %%
A = {1, 2, 4}        # <- edit me
C = {4, 1, 2, 2}     # <- edit me
print("A == C:", A == C, "  len(C):", len(C))
print("2 in A:", 2 in A, "  3 in A:", 3 in A)
print("as lists:", [1, 2, 4] == [4, 1, 2])
print("empty set has", len(set()), "members; {0} has", len({0}), "member")

# %% [markdown]
# **What to notice.** The sets are equal: order and repetition do not exist in a set. The lists are not equal: a list is a sequence. The empty set and `{0}` are different sets.

# %% [markdown]
# ## Step 2: set-builder notation as a comprehension
#
# `{x ∈ D : condition}` becomes `{x for x in D if condition}` when D is finite.
#
# **Say it aloud:** "the set of x, for x in the universe, if x is at least zero."
#
# **Predict first:** which integers from -3 to 3 pass the test `x >= 0`? Is 0 one of them?

# %%
universe = range(-3, 4)                          # <- edit me
nonnegative = {x for x in universe if x >= 0}    # <- edit me: try x > 0, or x % 2 == 0
for x in universe:
    print("x =", x, "  passes:", x in nonnegative)
print(sorted(nonnegative), "cardinality", len(nonnegative))

# %% [markdown]
# **What to notice.** 0 passes because `>=` allows equality. Change the condition to `x > 0` and the boundary member leaves the set.

# %% [markdown]
# ## Step 3: membership against containment
#
# `x in A` asks about one object. `S <= A` asks about every member of the set S.
# `S - A` is the set difference: keep the members of S that are not in A. The minus sign acts on sets here, not on numbers.
#
# **Say it aloud:** `{2} <= A` is "the set containing two is a subset of A".
#
# **Predict first:** what are `2 in A`, `{2} <= A` and `{2} in A`?

# %%
A = {1, 2, 4}
S = {1, 2}           # <- edit me: try {1, 3}, then set()
print("2 in A:", 2 in A)
print("{2} <= A:", {2} <= A)
print("{2} in A:", {2} in A)
print("S <= A:", S <= A, "  members of S that are not in A:", sorted(S - A))
print("S < A (proper subset):", S < A, "  A < A:", A < A)

# %% [markdown]
# **What to notice.** `{2} in A` is `False`: the members of A are numbers, and `{2}` is a set. With `S = set()` the subset test is `True` and the list of failing members is empty: no member exists that could fail.

# %% [markdown]
# ## Step 4: union, intersection, difference, complement and the count
#
# The cell prints the membership table of the lesson and then the four results.
#
# **Say it aloud:** `A | B` is "A union B"; `A & B` is "A intersect B"; `A - B` is "A minus B".
#
# **Predict first:** fill in the table on paper for U = {1, 2, 3, 4, 5} before running. What is `len(A) + len(B) - len(A & B)`?

# %%
A = {1, 2, 4}            # <- edit me
B = {2, 3, 4}            # <- edit me
U = {1, 2, 3, 4, 5}      # <- edit me (keep A and B inside U)
assert A <= U and B <= U, "A and B must be subsets of U"
print("x   in A   in B   union  inter  A-B    B-A    not A")
for x in sorted(U):
    a, b = x in A, x in B
    row = [a, b, a or b, a and b, a and not b, b and not a, not a]
    print(x, "  " + "  ".join(("yes" if v else "no ").ljust(5) for v in row))
print("A | B =", sorted(A | B), "  A & B =", sorted(A & B), "  A - B =", sorted(A - B), "  B - A =", sorted(B - A))
print("U - A =", sorted(U - A))
print("count:", len(A), "+", len(B), "-", len(A & B), "=", len(A) + len(B) - len(A & B), "  direct:", len(A | B))

# %% [markdown]
# **What to notice.** Every operation is a rule on the two yes-or-no answers of a row. The two counts agree. Make A and B disjoint and the subtracted term becomes 0.

# %%
show("009_venn_two_sets.png")

# %% [markdown]
# **What to notice in the picture.** Each number sits in exactly one of four regions, and its row of the table says which one.

# %% [markdown]
# ## Step 5: the same sets as NumPy masks
#
# Here we represent a set of positions as a NumPy array of `True` and `False` values, a mask. `&`, `|` and `~` are "and", "or" and "not", entry by entry. A Python set of positions is another possible representation.
#
# **Say it aloud:** `in_a & in_b` is "in A and in B, entry by entry".
#
# **Predict first:** write the five entries of `in_a`, `in_b` and `in_a & in_b` for u = [1, 2, 3, 4, 5].

# %%
u = np.array(sorted(U))
in_a = np.isin(u, sorted(A))
in_b = np.isin(u, sorted(B))
print("u:        ", u)
print("in A:     ", in_a)
print("in B:     ", in_b)
print("and:      ", in_a & in_b, "->", u[in_a & in_b])
print("or:       ", in_a | in_b, "->", u[in_a | in_b])
print("not in A: ", ~in_a, "->", u[~in_a])

# %% [markdown]
# **What to notice.** The three mask lines are the intersection, the union and the complement. This repository's Transformer uses Boolean mask tensors for "which positions are allowed".

# %% [markdown]
# ## Step 6: intervals, and a number line that you can change
#
# `in_interval` is the membership test of an interval. The cell tests the endpoints and their midpoint, then draws the interval. Use finite bounds: integers, decimals such as `2.5`, or exact fractions such as `Fraction(5, 2)`. This editable plot does not cover infinite bounds; the lesson's fixed figure below shows those.
#
# `Fraction(str(left))` reads the displayed bound as an exact rational number. Convert both bounds before adding or comparing them, so decimal inputs follow the same rule as integers. The midpoint is their sum divided by two. It lies strictly inside only when the left bound is smaller than the right bound.
#
# **Say it aloud:** `[2, 5)` is "the interval from two inclusive to five exclusive".
#
# **Predict first:** for `[2, 5)`, which of 2, the midpoint `(2 + 5)/2`, and 5 are members? Then predict what happens with equal bounds and with the bounds reversed.

# %%
left, right = 2, 5          # <- edit me
left_closed = True          # <- edit me: True is "[", False is "("
right_closed = False        # <- edit me: True is "]", False is ")"


def in_interval(x, left, right, left_closed, right_closed):
    left_ok = (left <= x) if left_closed else (left < x)
    right_ok = (x <= right) if right_closed else (x < right)
    return left_ok and right_ok


name = ("[" if left_closed else "(") + f"{left}, {right}" + ("]" if right_closed else ")")
a, b = Fraction(str(left)), Fraction(str(right))
midpoint = (a + b) / 2
for x in [a, midpoint, b]:
    print("x =", x, " in", name, ":", in_interval(x, a, b, left_closed, right_closed))

empty = a > b or (a == b and not (left_closed and right_closed))
print("empty:", empty)
plot_left, plot_right = float(a), float(b)

fig, ax = plt.subplots(figsize=(8, 1.8))
if empty:
    ax.text(0.5, 0.5, "∅ (empty set)", transform=ax.transAxes, ha="center", va="center", fontsize=16)
elif a == b:
    ax.plot(plot_left, 0, "o", markersize=14, markeredgewidth=2.5,
            markeredgecolor="#0072B2", markerfacecolor="#0072B2")
else:
    ax.plot([plot_left, plot_right], [0, 0], color="#0072B2", linewidth=6, solid_capstyle="butt")
    ax.plot(plot_left, 0, "o", markersize=14, markeredgewidth=2.5, markeredgecolor="#0072B2",
            markerfacecolor="#0072B2" if left_closed else "white")
    ax.plot(plot_right, 0, "o", markersize=14, markeredgewidth=2.5, markeredgecolor="#0072B2",
            markerfacecolor="#0072B2" if right_closed else "white")
ax.set_xlim(min(plot_left, plot_right) - 2, max(plot_left, plot_right) + 2)
ax.set_yticks([])
ax.set_xlabel("x")
ax.set_title(name + "\nfilled dot: endpoint included; hollow dot: endpoint excluded")
fig.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** When `left < right`, only endpoint membership changes with the brackets; the midpoint belongs in all four versions. With equal bounds, both ends must be closed to keep the one possible member: `[2, 2]` gets one filled dot. `(2, 2]`, `[2, 2)` and `(2, 2)` are empty. Reversed bounds are empty too. The empty branch draws `∅` with no bar or endpoint dots. `float` is used only to position the drawing; membership and the midpoint use the exact fractions.

# %%
show("009_intervals_number_line.png")

# %% [markdown]
# **What to notice in the picture.** The first three rows have the same bar and different dots. The last row is a union with a gap.

# %% [markdown]
# ## Step 7: the connectives and De Morgan's laws
#
# The cell prints the four-row truth table and checks both De Morgan laws in every row.
#
# **Say it aloud:** "not (P and Q) is the same as (not P) or (not Q)".
#
# **Predict first:** in which rows is `not (P and Q)` true?

# %%
print("P      Q      P and Q  P or Q  not P  not(P and Q)  (not P) or (not Q)")
for P, Q in product([True, False], repeat=2):
    print(f"{str(P):6} {str(Q):6} {str(P and Q):8} {str(P or Q):7} {str(not P):6} {str(not (P and Q)):13} {(not P) or (not Q)}")
print("second law in all rows:", all((not (P or Q)) == ((not P) and (not Q)) for P, Q in product([True, False], repeat=2)))

# %% [markdown]
# **What to notice.** The last two columns are equal in all four rows. Four rows are all the cases, so this check is a proof.

# %%
show("009_truth_table.png")

# %% [markdown]
# ## Step 8: an implication, its converse, contrapositive and inverse
#
# The cell tests "if n is divisible by `big`, then n is divisible by `small`" over a range of integers, with the three related claims. For this workbench, choose each divisor as a Python integer from -12 through 12, excluding 0. Negative divisors are allowed. These bounds limit this exercise, not mathematical divisibility. The remainder test `n % divisor` requires a nonzero divisor.
#
# The two `assert` lines check the input contract before the remainder tests. `type(big) is int` checks that `big` has Python's integer type; the comparisons check its range and exclude zero. A failed check stops the cell with the displayed message. Use an integer `range` for `domain`; an empty range is allowed.
#
# **Say it aloud:** `implies(p, q)` is "if p then q": false only when p is true and q is false.
#
# **Predict first:** with `big = 4` and `small = 2`, which of the four claims hold for every n? Name one counterexample to the converse.

# %%
big, small = 4, 2            # <- edit me: integers -12 through 12, excluding 0; try 6 and 3, then 2 and 4
domain = range(-12, 13)      # <- edit me: an integer range, possibly empty
assert type(big) is int and -12 <= big <= 12 and big != 0, "big: use a nonzero integer from -12 to 12"
assert type(small) is int and -12 <= small <= 12 and small != 0, "small: use a nonzero integer from -12 to 12"


def implies(p, q):
    return (not p) or q


def P(n):
    return n % big == 0


def Q(n):
    return n % small == 0


print("original       P => Q:        ", all(implies(P(n), Q(n)) for n in domain))
print("contrapositive not Q => not P:", all(implies(not Q(n), not P(n)) for n in domain))
print("converse       Q => P:        ", all(implies(Q(n), P(n)) for n in domain))
print("inverse        not P => not Q:", all(implies(not P(n), not Q(n)) for n in domain))
print("counterexamples to the converse:", [n for n in domain if Q(n) and not P(n)])

# %% [markdown]
# **What to notice.** The original and the contrapositive always agree. The converse and the inverse always agree with each other. With the default inputs, the two `True` lines cover 25 integers and prove nothing beyond them; the two `False` lines are settled by counterexamples. With `big = 2` and `small = 4` on the default domain, the roles exchange. After edits, read the actual truth values: with equal divisors all four claims are true, and with an empty domain all four are true because no integer was tested.

# %%
show("009_implication_divisible_by_four.png")

# %% [markdown]
# ## Step 9: quantifiers, their negations and their order
#
# `all` is "for every", `any` is "there exists", over a finite domain.
#
# **Say it aloud:** `all(any(x + y == 4 for y in D) for x in D)` is "for every x in D there exists y in D with x plus y equal to four".
#
# **Predict first:** on D = [0, 1, 2, 3, 4], is `∀x ∃y, x + y = 4` true? Is `∃y ∀x, x + y = 4` true? What is `all([])`?

# %%
D = [0, 1, 2, 3, 4]      # <- edit me: try [0, 1, 2], then []
target = 4               # <- edit me
print("for every x there exists y:", all(any(x + y == target for y in D) for x in D))
print("there exists y for every x:", any(all(x + y == target for x in D) for y in D))
print("x with no partner:", [x for x in D if not any(x + y == target for y in D)])
claim = all(x**2 > 0 for x in D)
negation = any(not x**2 > 0 for x in D)
print("every x has x**2 > 0:", claim, "  some x has not (x**2 > 0):", negation, "  counterexamples:", [x for x in D if not x**2 > 0])
print("all([]):", all([]), "  any([]):", any([]))

# %% [markdown]
# **What to notice.** Exchanging `all` and `any` can change the answer. With `target = 4` and the default `D = [0, 1, 2, 3, 4]`, the first claim is `True` and the second is `False`. With `D = [0, 1, 2]`, both are `False`; with `D = [2]`, both are `True`. These two orders are different claims, not negations of each other. The square claim and its negation always print opposite values. With `D = []` every "for every" line is `True` and every "there exists" line is `False`.

# %%
show("009_quantifier_order.png")

# %% [markdown]
# ## Step 10: the three-set investigation
#
# Guess 1 subtracts the three pairwise overlaps. Guess 2 then adds the triple overlap back. The cell counts how often each guess is wrong on random triples of sets. For each candidate, `random.random() < 0.5` gives inclusion and exclusion equal chances, like a separate fair coin toss. It does not require a set to contain exactly half the candidates.
#
# **Say it aloud:** "the size of the union of three sets".
#
# **Predict first:** which guess fails, and on which triples?

# %%
seed = 0          # <- edit me
trials = 1000     # <- edit me
random.seed(seed)
wrong_one = wrong_two = empty_triple = 0
for _ in range(trials):
    X, Y, Z = ({x for x in range(12) if random.random() < 0.5} for _ in range(3))
    guess_one = len(X) + len(Y) + len(Z) - len(X & Y) - len(X & Z) - len(Y & Z)
    guess_two = guess_one + len(X & Y & Z)
    wrong_one += guess_one != len(X | Y | Z)
    wrong_two += guess_two != len(X | Y | Z)
    empty_triple += not (X & Y & Z)
print("guess 1 wrong:", wrong_one, "  guess 2 wrong:", wrong_two, "  triples with empty triple overlap:", empty_triple)

# %% [markdown]
# **What to notice.** Guess 1 is wrong exactly when the triple overlap is not empty: the two counts add up to the number of trials. Guess 2 is never wrong here, which supports it; the counting argument in the lesson proves it.

# %% [markdown]
# ## Step 11: an attention mask as a picture that you can change
#
# Position i may look at position j when j is not in the future (`j <= i`) **and** position j holds a real token. The cell builds the two masks, combines them with `&` and draws the result. The keyword argument `dtype` means data type: `dtype=bool` requests Boolean entries (`True` or `False`). It keeps the real-token mask Boolean even when the token list is empty. With no positions, there is no grid to draw.
#
# `allowed.astype(int)` calls the array's `astype` method to make an integer copy: `True` becomes 1 and `False` becomes 0. The original `allowed` array stays Boolean. The surrounding `print(...)` displays the copy; `astype` itself does not print.
#
# **Say it aloud:** "allowed equals causal and real".
#
# **Predict first:** for tokens [5, 7, 9, 0] with padding id 0, how many of the 16 pairs are allowed?

# %%
tokens = [5, 7, 9, 0]     # <- edit me: move the 0, add tokens, then try []
pad_id = 0
T = len(tokens)
causal = np.tril(np.ones((T, T), dtype=bool))
real = np.array([t != pad_id for t in tokens], dtype=bool)
allowed = causal & real
print(allowed.astype(int))
print("allowed pairs:", int(allowed.sum()), "of", T * T)
print("De Morgan on every entry:", bool(np.array_equal(~allowed, (~causal) | (~real))))

fig, ax = plt.subplots(figsize=(4.2, 4.2))
if T == 0:
    ax.text(0.5, 0.5, "No token positions\n0 allowed pairs", transform=ax.transAxes,
            ha="center", va="center", fontsize=14)
    ax.axis("off")
else:
    ax.imshow(allowed, cmap="Blues", vmin=0, vmax=1.6)
    for i in range(T):
        for j in range(T):
            ax.text(j, i, "yes" if allowed[i, j] else "no", ha="center", va="center", fontsize=11)
    ax.set_xticks(range(T))
    ax.set_xticklabels([f"{j}\n(id {tokens[j]})" for j in range(T)])
    ax.set_yticks(range(T))
    ax.set_xlabel("key position j (looked at)")
    ax.set_ylabel("query position i (looking)")
ax.set_title("allowed = not in the future AND a real token")
plt.show()

# %% [markdown]
# **What to notice.** Everything above the diagonal is "no" (the future). The column of the padding token is "no" in every row. The word in each cell repeats the shading. For `tokens = []`, there are zero positions and zero allowed pairs. The empty Boolean arrays still agree in the De Morgan check; the plot reports that there is no grid.

# %% [markdown]
# ## Try it 1
#
# Let `U = {0, …, 6}`, `A = {0, 1, 3, 5}`, `B = {1, 2, 3}`. Predict `A | B`, `A & B`, `A - B`, `B - A`, `U - A`, and both sides of the counting formula. Then run the worked answer.

# %%
U1, A1, B1 = set(range(7)), {0, 1, 3, 5}, {1, 2, 3}
print(sorted(A1 | B1), sorted(A1 & B1), sorted(A1 - B1), sorted(B1 - A1), sorted(U1 - A1))
print(len(A1), "+", len(B1), "-", len(A1 & B1), "=", len(A1) + len(B1) - len(A1 & B1), "  direct:", len(A1 | B1))

# %% [markdown]
# **Worked answer.** Union `{0, 1, 2, 3, 5}`, intersection `{1, 3}`, `A - B = {0, 5}`, `B - A = {2}`, complement of A `{2, 4, 6}`. Count: `4 + 3 - 2 = 5`, and the union has 5 members.

# %% [markdown]
# ## Try it 2
#
# Solve `|x - 1| <= 2` by hand and write the interval. Then test your interval against the condition on a grid of exact fractions.

# %%
grid = [Fraction(k, 4) for k in range(-16, 25)]
mine = [x for x in grid if -1 <= x <= 3]
theirs = [x for x in grid if abs(x - 1) <= 2]
print("grid points:", len(grid), "  agree:", mine == theirs, "  smallest and largest member:", mine[0], mine[-1])

# %% [markdown]
# **Worked answer.** The solution set is `[-1, 3]`: the numbers at most 2 away from 1. The grid check agrees at all 41 points, endpoints included. A grid supports the answer; the two-case argument in the lesson's Practice 2 proves it.

# %% [markdown]
# ## Try it 3
#
# Negate `0 <= x < 1` by hand. Then check, at the boundary values and beside them, that your negation always has the opposite truth value.

# %%
for x in [Fraction(-1, 10), 0, Fraction(1, 2), 1, Fraction(11, 10)]:
    statement = 0 <= x < 1
    my_negation = x < 0 or x >= 1
    print("x =", str(x).rjust(5), "  statement:", str(statement).ljust(5), "  negation:", str(my_negation).ljust(5), "  opposite:", statement != my_negation)

# %% [markdown]
# **Worked answer.** `0 <= x < 1` is `(0 <= x) and (x < 1)`. De Morgan gives `x < 0 or x >= 1`. At x = 0 the statement is true and the negation false; at x = 1 the statement is false and the negation true.

# %% [markdown]
# ## Try it 4
#
# Claim: "for every integer n, if n is divisible by 6, then n is divisible by 3". State the converse and the contrapositive. Find the counterexamples to the converse between -12 and 12.

# %%
ns = range(-12, 13)
print("original:      ", all((not n % 6 == 0) or n % 3 == 0 for n in ns))
print("contrapositive:", all((not n % 3 != 0) or n % 6 != 0 for n in ns))
print("counterexamples to the converse:", [n for n in ns if n % 3 == 0 and n % 6 != 0])

# %% [markdown]
# **Worked answer.** Converse: "if n is divisible by 3, then n is divisible by 6"; false, for example at n = 3. Contrapositive: "if n is not divisible by 3, then n is not divisible by 6"; true. Proof of the original: `n = 6k = 3(2k)` and `2k` is an integer.

# %% [markdown]
# ## Try it 5
#
# Write the check "every token id is in `[0, V)`" and its negation "some token id is outside `[0, V)`". Test both on four lists, one of them empty.

# %%
V = 8
for ids in [[1, 5, 7, 2], [1, 8, 2], [3, -1], []]:
    every_ok = all(0 <= t < V for t in ids)
    some_bad = any(not 0 <= t < V for t in ids)
    print(ids, "  every id valid:", every_ok, "  some id invalid:", some_bad, "  offenders:", [t for t in ids if not 0 <= t < V])

# %% [markdown]
# **Worked answer.** The two values are opposite on every list. The id 8 is invalid because the right end of `[0, 8)` is excluded. On the empty list "every id valid" is `True`: a check written with `all` passes on an empty input, so test for an empty input separately when that matters.

# %%
tmp.cleanup()
print("temporary folder removed")
