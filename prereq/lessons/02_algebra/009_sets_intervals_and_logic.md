# 009 Sets, intervals, and logical claims

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is now followed by a "Step by step" part that slows the section down: how to say each symbol aloud, the questions to ask about it, the work by hand with one move per step, the same work in Python with every line explained, a picture, a common mistake with its real output, and the place where the idea appears in machine-learning code. Run every snippet yourself and predict its output first. Each snippet is a complete program: paste it into a new file and it runs.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

The [companion notebook](../../../notebooks/prereq_steps/pq009_sets_intervals_and_logic.ipynb) is a workbench for changing the examples. The [notebook instructions](../../../notebooks/README.md#running-them-locally) explain how to open and run it. Run its Step 0 before any later step; the lesson will point you to cells to try as you read.

## Prerequisites

Complete lessons 001–008. You need signed numbers, inequalities, the domain of a function, and the distinction between mathematical equality and Python assignment. A domain is the set of allowed inputs. This lesson gives you a language for describing such sets precisely.

## Learning goals

Describe membership, subsets, unions, intersections, and complements. Translate inequalities into intervals. Read statements containing “and,” “or,” “if,” “for every,” and “there exists.” Negate a claim correctly and distinguish a mathematical set from a Python container.

## Sets describe which objects belong

A **set** is a collection whose membership matters, without order or repeated members. A member is also called an **element**. For example, `A = {1, 2, 4}` and `{4, 1, 2, 2}` denote the same mathematical set. The number two belongs to A; three does not. Write `2 ∈ A` and `3 ∉ A`.

The **empty set**, written `∅` or `{}`, has no elements. The set `{0}` has one element: zero. They are different. The **cardinality** of a finite set is its number of elements. Write `|A| = 3`. Those bars mean cardinality here, rather than the absolute value of a number; the kind of object inside supplies the context.

Use these number-set conventions throughout the course:

| Set | Name | Members or description |
| --- | --- | --- |
| `ℕ` | Natural numbers | `0, 1, 2, ...` in this course |
| `ℤ` | Integers | `..., -2, -1, 0, 1, 2, ...` |
| `ℚ` | Rational numbers | Ratios `a/b` of integers with `b ≠ 0` |
| `ℝ` | Real numbers | The continuous number line, including rationals and irrationals |

An **irrational** real number cannot be written as a ratio of integers. The number `√2` is an example; the next lesson proves that claim. The symbol `...` means the pattern continues, but an ambiguous pattern is not a rigorous definition. Positive integers means `1, 2, 3, ...`, with zero excluded.

**Set-builder notation** defines membership by a condition. Read `{x ∈ ℝ : x ≥ 0}` as “the set of real x such that x is greater than or equal to zero.” The colon means “such that.” Some authors use a vertical bar instead. This describes all nonnegative real numbers; it does not instruct you to enumerate them.

### Step by step: what a set is, how to write one, and how to say it

This part takes the section above one idea at a time: the set, membership, the empty set, cardinality, the four number sets, and set-builder notation.

#### Idea 1: a set is decided by its members and by nothing else

**Say it aloud.**

- `A = {1, 2, 4}`. Symbol by symbol: "A equals the set containing one, two and four." By meaning: "A is the name of a collection. The numbers one, two and four belong to it. Nothing else belongs to it." The curly braces `{` and `}` are read "the set containing" or "the set of".
- `2 ∈ A`. Symbol by symbol: "two is in A" or "two is an element of A". By meaning: "the membership question 'does two belong to A?' has the answer yes."
- `3 ∉ A`. Symbol by symbol: "three is not in A". By meaning: "the membership question for three has the answer no."
- How NOT to say it: do not read `2 ∈ A` as "two equals A" or "two is A". The number two is one object. The set A is another object. The symbol `∈` relates a member to a collection. Also do not say "A contains two twice" for `{4, 1, 2, 2}`: a set has no "twice".

**How to think about it.** Ask these questions in this order.

1. *What kind of object is this?* `A` is a set. `2` is a number. `2 ∈ A` is a statement: it is true or false.
2. *What decides a set?* Only the answer to the question "does x belong?" for each possible x. Two sets are equal exactly when every member of the first belongs to the second and every member of the second belongs to the first.
3. *What is fixed and what varies?* The set is fixed. The object x that you ask about varies.
4. *What would break it?* A description that does not give a yes-or-no answer for some object. "The set of large numbers" is not a set until "large" has a rule.
5. *What is the smallest example?* The empty set (no members), then a set with one member such as `{0}`.
6. *What is it NOT saying?* It says nothing about order (there is no "first member") and nothing about how many times a member was written.

**By hand, every step.** Task: decide whether `{4, 1, 2, 2}` and `{1, 2, 4}` are the same set.

1. Name the sets. Let `C = {4, 1, 2, 2}` and `A = {1, 2, 4}`. (Naming: we give each object a name so that we can refer to it.)
2. List the different objects written inside the braces of C: 4, 1, 2. The second written `2` is the same object as the first written `2`. (Definition of a set: a repeated member does not count again.)
3. Check that every member of C belongs to A. Is 4 written in A? Yes. Is 1 written in A? Yes. Is 2 written in A? Yes. (Definition of membership, used three times.)
4. Check that every member of A belongs to C. Is 1 written in C? Yes. Is 2 written in C? Yes. Is 4 written in C? Yes. (Definition of membership, used three times.)
5. Conclude `C = A`. (Definition of set equality: each set's members belong to the other.)
6. Check by a different route: count the different members of each set. C has the different members 1, 2, 4, which is three members. A has three members. Equal sets must have equal counts, and they do. (Equal counts alone would not prove equality: `{1, 2, 4}` and `{1, 2, 5}` both have three members. The count is a check that can catch a mistake. Steps 3 and 4 are the proof.)

**In Python, line by line.** This snippet uses plain Python only. Nothing is imported.

<!-- run:009-01 -->
```python
A = {1, 2, 4}
C = {4, 1, 2, 2}
print("A == C:", A == C)
print("number of members of C:", len(C))
print("2 in A:", 2 in A)
print("3 in A:", 3 in A)
print("3 not in A:", 3 not in A)

as_list = [4, 1, 2, 2]
print("the list has", len(as_list), "entries; the set built from it has", len(set(as_list)))
print("[1, 2, 4] == [4, 1, 2]:", [1, 2, 4] == [4, 1, 2])

empty = set()
only_zero = {0}
print("len(empty):", len(empty), "  len(only_zero):", len(only_zero))
print("empty == only_zero:", empty == only_zero)
print("0 in empty:", 0 in empty, "  0 in only_zero:", 0 in only_zero)
```
<!-- out:009-01 -->
```text
A == C: True
number of members of C: 3
2 in A: True
3 in A: False
3 not in A: True
the list has 4 entries; the set built from it has 3
[1, 2, 4] == [4, 1, 2]: False
len(empty): 0   len(only_zero): 1
empty == only_zero: False
0 in empty: False   0 in only_zero: True
```

- `A = {1, 2, 4}` creates a Python set with three members and binds the name `A` to it. Say: "A is assigned the set containing one, two, four." After this line `A` holds a set.
- `C = {4, 1, 2, 2}` creates a set from four written entries. Python keeps one copy of the repeated `2`. After this line `C` holds a set with three members.
- `print("A == C:", A == C)` first evaluates `A == C`. The operator `==` asks "are these two values equal?" and produces `True` or `False`. For two sets Python answers `True` exactly when each set's members are all in the other. `print` then shows the text in quotation marks, a space, and the answer. Say: "print whether A equals C."
- `len(C)` is the number of members of the set. Say: "the length of C". The output `3` shows that the repeated `2` was not kept.
- `2 in A` asks the membership question. The word `in` is Python's spelling of `∈`. `3 not in A` is Python's spelling of `3 ∉ A`. Each produces `True` or `False`.
- `as_list = [4, 1, 2, 2]` uses square brackets. Square brackets make a **list**: a sequence of entries in which order and repetition both matter. The list has 4 entries. `set(as_list)` builds a set from the entries of the list, and that set has 3 members.
- `[1, 2, 4] == [4, 1, 2]` compares two lists. The answer is `False`, because lists compare position by position and the first positions hold 1 and 4. The same three numbers written as sets were equal. This one line is the difference between a list and a set.
- `empty = set()` creates the empty set. `only_zero = {0}` creates a set whose single member is the number zero.
- The last three `print` lines show that the two are different objects: their lengths are 0 and 1, they are not equal, and zero belongs to the second but not to the first.

**Common mistake.** Treating the empty set and the set containing zero as the same thing, because "zero means nothing". The run above shows the three ways to notice the mistake: `len(empty)` is `0` but `len(only_zero)` is `1`; `empty == only_zero` is `False`; `0 in empty` is `False` but `0 in only_zero` is `True`. The repair is to ask the membership question. Zero is a number, so it can be a member. A box that holds a card with "0" written on it is not an empty box.

#### Idea 2: cardinality

**Say it aloud.** `|A| = 3`. Symbol by symbol: "the cardinality of A equals three." By meaning: "A has three members." How NOT to say it: do not say "the absolute value of A". Absolute value takes a number. Here the object between the bars is a set, so the bars mean "how many members".

**How to think about it.** *What kind of object is `|A|`?* A natural number (0, 1, 2, …) when the set is finite. *What goes in?* A finite set. *What comes out?* A count, with the unit "members". *What is the smallest example?* `|∅| = 0`. *What is it not saying?* It does not say which members; `|{1, 2, 4}| = |{7, 8, 9}| = 3` although the sets are different.

#### Idea 3: the four number sets

**Say it aloud.** `ℕ` is "the natural numbers", `ℤ` is "the integers", `ℚ` is "the rational numbers" or "the rationals", `ℝ` is "the real numbers" or "the reals". `7 ∈ ℕ` is "seven is a natural number". `-3 ∉ ℕ` is "negative three is not a natural number". `1/2 ∈ ℚ` is "one half is rational".

**How to think about it.** Each of these is a set with infinitely many members, so nobody can list it. Membership is decided by a rule. To place a number, ask four questions in order: Is it one of 0, 1, 2, …? Is it a whole number, possibly negative? Can it be written as an integer divided by a nonzero integer? Is it a point on the number line?

**By hand, every step.** Classify the numbers 7, -3, 1/2 and √2.

1. 7 is one of 0, 1, 2, …, so `7 ∈ ℕ`. (Definition of ℕ in this course.)
2. 7 is a whole number, so `7 ∈ ℤ`. 7 equals `7/1`, a ratio of integers with denominator 1, so `7 ∈ ℚ`. 7 is a point on the number line, so `7 ∈ ℝ`.
3. -3 is negative, so `-3 ∉ ℕ`. It is a whole number, so `-3 ∈ ℤ`. It equals `-3/1`, so `-3 ∈ ℚ`. It is on the number line, so `-3 ∈ ℝ`.
4. 1/2 is not a whole number, so `1/2 ∉ ℕ` and `1/2 ∉ ℤ`. It is the ratio of the integers 1 and 2, and 2 is not zero, so `1/2 ∈ ℚ`. It is on the number line, so `1/2 ∈ ℝ`.
5. √2 is a point on the number line (the side of a square whose area is 2), so `√2 ∈ ℝ`. The next lesson proves that no ratio of integers equals √2, so `√2 ∉ ℚ`. Until you have read that proof, treat this line as a claim that you have been told, not one that you have checked.
6. Check by a different route: the answers must fit the pattern "every natural number is an integer, every integer is rational, every rational is real". In each row above, once the answer is "yes" for one set it stays "yes" for every later set. That pattern holds in steps 1 to 5.

#### Idea 4: set-builder notation

**Say it aloud.** `{x ∈ ℝ : x ≥ 0}`. Symbol by symbol: "the set of x in the reals such that x is greater than or equal to zero." By meaning: "all real numbers that are not negative." The part before the colon says where the candidates come from. The part after the colon is the test each candidate must pass. How NOT to say it: do not read the colon as "divided by" or as a ratio. Do not say "x equals the set"; x is a placeholder for one candidate at a time.

**How to think about it.** *What kind of object is it?* A set. *What is x?* A placeholder name. It has no value outside the braces; `{t ∈ ℝ : t ≥ 0}` is the same set. *What are the two parts?* A source set (here ℝ) and a condition (here `x ≥ 0`). *What would break it?* Leaving out the source. `{x : x ≥ 0}` does not say whether x ranges over integers or reals, and those give different sets. *What is the smallest example?* Use a small source so that you can test every candidate, as in the next block.

**By hand, every step.** Find the members of `{x ∈ ℤ : -3 ≤ x ≤ 3 and x ≥ 0}`. The source set, before the colon, is `ℤ`, all the integers. The condition, after the colon, has two parts joined by "and": `-3 ≤ x ≤ 3` and `x ≥ 0`. An integer that fails the first part cannot pass the whole condition, so only the integers from -3 to 3 need to be tested against the second part.

1. Write the candidates: -3, -2, -1, 0, 1, 2, 3. (These are the integers that pass `-3 ≤ x ≤ 3`.)
2. Test -3: is `-3 ≥ 0`? No. Reject.
3. Test -2: is `-2 ≥ 0`? No. Reject.
4. Test -1: is `-1 ≥ 0`? No. Reject.
5. Test 0: is `0 ≥ 0`? Yes, because `≥` allows equality. Keep.
6. Test 1, 2 and 3: each is greater than 0. Keep all three.
7. The set is `{0, 1, 2, 3}` and its cardinality is 4.
8. Check by a different route: there are 7 candidates and 3 of them are negative, so `7 - 3 = 4` remain. The count agrees.

**In Python, line by line.** Plain Python, plus `fractions.Fraction` from the standard library for one line about ℚ.

<!-- run:009-02 -->
```python
from fractions import Fraction

universe = range(-3, 4)
print("the finite universe:", list(universe))

nonnegative = set()
for x in universe:
    keep = x >= 0
    print("x =", x, "  x >= 0 is", keep)
    if keep:
        nonnegative.add(x)
print("built with a loop:         ", sorted(nonnegative))

same = {x for x in universe if x >= 0}
print("built with a comprehension:", sorted(same))
print("equal sets:", nonnegative == same)
print("cardinality:", len(same))

half = Fraction(3, 6)
print("Fraction(3, 6) is stored as", half, "-> numerator", half.numerator, "denominator", half.denominator)
```
<!-- out:009-02 -->
```text
the finite universe: [-3, -2, -1, 0, 1, 2, 3]
x = -3   x >= 0 is False
x = -2   x >= 0 is False
x = -1   x >= 0 is False
x = 0   x >= 0 is True
x = 1   x >= 0 is True
x = 2   x >= 0 is True
x = 3   x >= 0 is True
built with a loop:          [0, 1, 2, 3]
built with a comprehension: [0, 1, 2, 3]
equal sets: True
cardinality: 4
Fraction(3, 6) is stored as 1/2 -> numerator 1 denominator 2
```

- `from fractions import Fraction` makes the name `Fraction` available. A `Fraction` stores an exact ratio of two integers (lesson 004 used it).
- `universe = range(-3, 4)` creates the integers that start at -3 and stop before 4. `range(a, b)` includes `a` and excludes `b`. Say: "universe is the range from negative three up to but not including four."
- `list(universe)` writes those integers out as a list so that `print` can show them.
- `nonnegative = set()` starts with the empty set. The loop will add members to it.
- `for x in universe:` is a **loop**. It runs the indented lines below it once for each member of `universe`, with the name `x` bound to that member. Say: "for each x in universe, do the following."
- `keep = x >= 0` evaluates the test for the current x and binds the answer (`True` or `False`) to the name `keep`. Note the two different symbols: `=` binds a name, `>=` compares.
- `print("x =", x, "  x >= 0 is", keep)` shows the candidate and the result of its test. This is the by-hand table above, produced by the machine.
- `if keep:` runs the indented line below it only when `keep` is `True`. `nonnegative.add(x)` puts x into the set.
- `sorted(nonnegative)` returns the members as a list in increasing order. A set has no order of its own, so we sort before printing.
- `same = {x for x in universe if x >= 0}` is a **set comprehension**. Read it almost exactly as the mathematics: "the set of x, for x in universe, if x is at least zero." It does in one line what the loop did in five. Compare the shapes: `{x ∈ D : condition}` in mathematics and `{x for x in D if condition}` in Python.
- `nonnegative == same` confirms that the loop and the comprehension built the same set. `len(same)` is the cardinality, 4.
- `half = Fraction(3, 6)` builds the ratio three sixths. Python stores it in lowest terms as `1/2`. This shows that a rational number has many written forms (`3/6`, `1/2`, `2/4`) and is still one member of ℚ.

What Python cannot do here: it cannot build `{x ∈ ℝ : x ≥ 0}`. That set has infinitely many members, and between any two of them there are more. The comprehension works because the source `range(-3, 4)` is finite.

**Why a researcher cares.** A vocabulary is a set. The tiny GPT training script builds its character vocabulary with `chars = sorted(set(text))` at [code/03_train_tiny_gpt.py line 99](../../../code/03_train_tiny_gpt.py): `set(text)` throws away order and repetition and keeps each distinct character once, and `sorted` then fixes an order so that every character gets a stable number. [Chapter 19, Step 8](../../../tutorial/19_build_a_modern_gpt.md) uses the same data and reports 39,652 characters but 104 distinct symbols. The first number is the length of a sequence. The second is the cardinality of a set. If you confuse them you report the wrong vocabulary size, and the model's output layer gets the wrong width.

## Membership and containment are different relations

`A ⊆ B` means A is a **subset** of B: every member of A belongs to B. Thus `{1, 2} ⊆ {1, 2, 4}`. Every set is a subset of itself. The empty set is a subset of every set because it has no member that could violate the condition.

`A ⊊ B` means A is a **proper subset**: A is a subset and A is not equal to B. We use this explicit symbol because authors differ on whether `⊂` allows equality.

The relations answer different questions. `2 ∈ A` asks whether two is a member. `{2} ⊆ A` asks whether every member of a one-element set belongs. A set can itself be a member of another mathematical set, but that is a separate statement: `2` and `{2}` are different objects.

### Step by step: "is a member of" against "is a subset of"

**Say it aloud.**

- `A ⊆ B`. Symbol by symbol: "A is a subset of B." By meaning: "every member of A is also a member of B." A third reading: "A is contained in B."
- `A ⊊ B`. Symbol by symbol: "A is a proper subset of B." By meaning: "every member of A is in B, and B has at least one member that A does not have."
- `{2} ⊆ A`. "The set containing two is a subset of A."
- How NOT to say it: do not read `A ⊆ B` as "A is in B" or "A belongs to B". Those words mean `A ∈ B`, a different statement. Do not read `⊆` as "less than or equal to", although the symbol looks like `≤`; sets are not being compared by size. `{1, 2}` and `{3}` are not subsets of each other in either direction, yet one of two numbers is always less than or equal to the other.

**How to think about it.**

1. *What kind of object is on each side?* For `x ∈ A`: on the left one object, on the right a set. For `A ⊆ B`: a set on both sides. Check this first. Most mistakes with these two symbols are a wrong kind of object on the left.
2. *What must I do to check it?* For `x ∈ A`: ask one membership question. For `A ⊆ B`: ask one membership question for every member of A. The subset statement is a "for every" statement.
3. *What would make it false?* For `A ⊆ B`: one member of A that is not in B. One such member is enough.
4. *What is the smallest example?* The empty set on the left: `∅ ⊆ B`. There is no member to ask about, so no member can fail, so the statement is true.
5. *What is it NOT saying?* `A ⊆ B` does not say the sets are different (every set is a subset of itself). It does not say that B is a subset of A.

**By hand, every step.** Four checks with `A = {1, 2, 4}`.

Check 1: is `{1, 2} ⊆ A`?

1. List the members of the left set: 1 and 2.
2. Is `1 ∈ A`? The members of A are 1, 2, 4. Yes.
3. Is `2 ∈ A`? Yes.
4. Every member of the left set passed. So `{1, 2} ⊆ A` is true. (Definition of subset.)

Check 2: is `{1, 3} ⊆ A`?

1. List the members of the left set: 1 and 3.
2. Is `1 ∈ A`? Yes.
3. Is `3 ∈ A`? No.
4. One member failed. So `{1, 3} ⊆ A` is false, and 3 is the member that shows it. (Definition of subset: one failure is enough.)

Check 3: is `∅ ⊆ A`?

1. List the members of the left set: there are none.
2. There is no membership question to ask, so there is no failure.
3. So `∅ ⊆ A` is true. (Definition of subset: it is false only when some member fails.)

Check 4: is `{1, 2} ⊊ A`, and is `A ⊊ A`?

1. `{1, 2} ⊆ A` is true (Check 1).
2. Is `{1, 2} = A`? No: `4 ∈ A` but `4 ∉ {1, 2}`.
3. Both parts of the definition of proper subset hold, so `{1, 2} ⊊ A` is true.
4. For `A ⊊ A`: `A ⊆ A` is true, but `A = A`, so the second part fails. `A ⊊ A` is false.

Check by a different route: a subset of a finite set cannot have more members than the set. `|{1, 2}| = 2 ≤ 3 = |A|`, which is consistent with Check 1. For Check 2 the counts (2 and 3) would also be consistent, which shows again that a count can catch an error but cannot prove containment.

**In Python, line by line.** Plain Python only. The last line uses **set difference**: `S - A` keeps the members of S that are not in A. Here `-` acts on two sets; it is not numerical subtraction. Say "S without A". The next section develops this operation.

<!-- run:009-03 -->
```python
A = {1, 2, 4}
small = {1, 2}

print("2 in A:", 2 in A)
print("{2} <= A:", {2} <= A)

for x in sorted(small):
    print("  is", x, "in A?", x in A)
print("all(x in A for x in small):", all(x in A for x in small))
print("small <= A:", small <= A)
print("A <= A:", A <= A)
print("A < A:", A < A)
print("small < A:", small < A)
print("set() <= A:", set() <= A)
print("{1, 3} <= A:", {1, 3} <= A, " because", sorted({1, 3} - A), "is not in A")
```
<!-- out:009-03 -->
```text
2 in A: True
{2} <= A: True
  is 1 in A? True
  is 2 in A? True
all(x in A for x in small): True
small <= A: True
A <= A: True
A < A: False
small < A: True
set() <= A: True
{1, 3} <= A: False  because [3] is not in A
```

- `A = {1, 2, 4}` and `small = {1, 2}` bind two sets.
- `2 in A` is the membership question for one object. `{2} <= A` is the subset question: on sets, `<=` means `⊆`. Both print `True`, but they are different questions with different kinds of object on the left.
- `for x in sorted(small):` loops over the members of `small` in increasing order. The indented `print` asks the membership question for each one. This is Check 1 above.
- `all(x in A for x in small)` does the whole check in one expression. Read it as: "all of: x in A, for x in small." The function `all` returns `True` when every one of the answers is `True`. This is the definition of `⊆` written in Python.
- `small <= A` gives the same answer with the built-in operator.
- `A <= A` is `True` (every set is a subset of itself). `A < A` is `False` and `small < A` is `True`: on sets, `<` means proper subset `⊊`.
- `set() <= A` is `True`: the empty set is a subset of every set.
- The last line computes `{1, 3} <= A`, which is `False`, and shows why: `{1, 3} - A` is the set of members of `{1, 3}` that are not in A, which is `{3}`.

**Common mistake.** Writing the membership symbol when the claim is containment, or wrapping a member in braces when the claim is membership. The two can give different answers, and Python gives no error for the wrong one:

<!-- run:009-04 -->
```python
A = {1, 2, 4}
print("{2} in A:", {2} in A)
print("{2} <= A:", {2} <= A)

try:
    nested = {{2}, 1}
except TypeError as e:
    print(type(e).__name__ + ":", e)

nested = {frozenset({2}), 1}
print("frozenset({2}) in nested:", frozenset({2}) in nested)
print("2 in nested:", 2 in nested)
print("len(nested):", len(nested))
try:
    sorted(nested)
except TypeError as e:
    print("sorting nested:", type(e).__name__)
```
<!-- out:009-04 -->
```text
{2} in A: False
{2} <= A: True
TypeError: unhashable type: 'set'
frozenset({2}) in nested: True
2 in nested: False
len(nested): 2
sorting nested: TypeError
```

- `{2} in A` asks "is the set containing two one of the members of A?" The members of A are the numbers 1, 2 and 4. None of them is a set. The answer is `False`. The intended question was probably `2 in A` (`True`) or `{2} <= A` (`True`).
- The `try:` and `except TypeError as e:` lines run a statement that fails and catch the failure so that the program continues. `try` says "attempt the indented lines". `except TypeError as e` says "if they fail with a TypeError, bind the error to the name e and run my indented lines instead". The attempted line builds a set that has a set as a member, and Python refuses: `unhashable type: 'set'`. Python's ordinary sets cannot be members of sets. This is a restriction of Python, not of mathematics.
- `frozenset({2})` builds an unchangeable set, which Python does allow as a member. `nested = {frozenset({2}), 1}` is the mathematical set `{{2}, 1}`. It has two members: the set `{2}` and the number 1.
- `frozenset({2}) in nested` is `True`, and `2 in nested` is `False`. The number 2 is not a member of `{{2}, 1}`; the set `{2}` is. This is the sentence "2 and {2} are different objects" from the section above, run on a machine.
- The final `try` attempts `sorted(nested)`. It raises `TypeError`: Python has no ordering comparison between this integer and this frozenset. The `except` prints the error's type. Membership and cardinality still work. Sorting the integer sets in this lesson is useful for display, but not every valid set can be sorted.

How to notice the mistake on paper: look at the kind of object on the left of the symbol. Left of `∈` goes a candidate member. Left of `⊆` goes a set.

**Why a researcher cares.** "Every token id in this batch is a valid id" is a subset statement: the set of ids in the batch must be a subset of the set of ids that the embedding table has rows for. The line-by-line Transformer section checks exactly this before running a hand calculation, at [code/transformer_lbl/part0.py line 854](../../../code/transformer_lbl/part0.py): `if any(not 0 <= t < cfg.src_vocab for t in src_ids + tgt_ids):`. Read the line as "if at least one id t, among the source ids followed by the target ids, fails the test zero at most t, t less than the vocabulary size". Its pieces are taught later in this lesson: `0 <= t < n` is a chained comparison, two inequalities joined by "and" (section "Intervals describe continuous ranges"); `any(...)` is true when at least one of the values is true, the program form of "there exists" (section "Quantifiers give a claim its scope"); `src_ids + tgt_ids` joins two lists into one; and `… for t in …` inside the parentheses produces one test result per id. If the subset statement is false, an embedding lookup reads a row that does not exist, and the run stops with an index error. Checking containment first gives a message that names the rule that was broken.

## Combining membership conditions

Take `A = {1, 2, 4}` and `B = {2, 3, 4}`.

| Operation | Definition | Result |
| --- | --- | --- |
| Union `A ∪ B` | Members in A or B or both | `{1, 2, 3, 4}` |
| Intersection `A ∩ B` | Members in both A and B | `{2, 4}` |
| Difference `A \ B` | Members in A that are not in B | `{1}` |

Set difference is generally directional: `B \ A = {3}`. The sets are **disjoint** if their intersection is empty. Disjoint sets can be nonempty individually.

A **universe** U is the set of objects currently under discussion. The **complement** of A relative to U is `U \ A`, assuming `A ⊆ U`. For `U = {1, 2, 3, 4, 5}`, the complement of A is `{3, 5}`. A complement needs a universe; “everything else” does not identify one.

Counting a union requires correcting overlap:

```text
|A ∪ B| = |A| + |B| - |A ∩ B|
        = 3 + 3 - 2 = 4.
```

Members of the intersection were counted twice in the sum, so subtract one copy. In dataset work, this helps count distinct record IDs. Equal IDs are not automatically equal contents; a deduplication rule must say what equality means.

### Step by step: union, intersection, difference, complement and the count of a union

**Say it aloud.**

- `A ∪ B`. Symbol by symbol: "A union B." By meaning: "the set of objects that are in A, or in B, or in both."
- `A ∩ B`. Symbol by symbol: "A intersect B" or "A intersection B". By meaning: "the set of objects that are in A and also in B."
- `A \ B`. Symbol by symbol: "A minus B" or "A without B". By meaning: "the members of A that are not members of B."
- `U \ A` when U is the universe: "the complement of A in U", "everything under discussion that is not in A".
- `|A ∪ B| = |A| + |B| - |A ∩ B|`. Symbol by symbol: "the cardinality of A union B equals the cardinality of A plus the cardinality of B minus the cardinality of A intersect B." By meaning: "to count the members of either set, add the two counts, then take away the number of members that were counted twice."
- How NOT to say it: do not read `∪` as "plus" or "and". "Plus" suggests that the counts add, and they add only when nothing is shared. "And" is the word for intersection: an object is in `A ∩ B` when it is in A *and* in B. An object is in `A ∪ B` when it is in A *or* in B. Do not read `A \ B` as "A divided by B"; the backslash is not the division slash.

**How to think about it.**

1. *What kind of object is the result?* `A ∪ B`, `A ∩ B` and `A \ B` are sets. `|A ∪ B|` is a number. "A and B are disjoint" is a statement.
2. *How do I decide membership in the result?* Ask two questions about each candidate x: "is x in A?" and "is x in B?" Each operation is a rule that turns the two answers into one answer. Union: yes if at least one answer is yes. Intersection: yes only if both are yes. Difference `A \ B`: yes only if the first is yes and the second is no.
3. *Does the order of the two sets matter?* For union and intersection, no: `A ∪ B = B ∪ A`. For difference, yes: `A \ B` and `B \ A` are usually different sets.
4. *What would break it?* Forming a complement without specifying its universe. For a specified object x and set A, `x ∉ A` already means that x is not a member of A. For example, `3 ∉ {1, 2, 4}` is true without choosing a universe. To collect the objects outside A into a complement, specify U and keep its members that are not in A. With `A = {1, 2, 4}`, universe `{1, 2, 3, 4}` gives complement `{3}`, while universe `{1, 2, 3, 4, 5}` gives `{3, 5}`.
5. *What is the smallest example?* Two sets with no shared member, such as `{1}` and `{3}`: the intersection is empty and the counts add with nothing to subtract.
6. *What is it NOT saying?* "Disjoint" does not say that either set is empty. `{1}` and `{3}` are disjoint and both have a member.

**By hand, every step.** Use `A = {1, 2, 4}`, `B = {2, 3, 4}` and the universe `U = {1, 2, 3, 4, 5}`. Make a membership table: one row for each object in U, and two questions per row.

| x | in A? | in B? | in A ∪ B? (at least one yes) | in A ∩ B? (both yes) | in A \ B? (yes, then no) | in B \ A? (no, then yes) | in U \ A? (first answer is no) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | yes | no | yes | no | yes | no | no |
| 2 | yes | yes | yes | yes | no | no | no |
| 3 | no | yes | yes | no | no | yes | yes |
| 4 | yes | yes | yes | yes | no | no | no |
| 5 | no | no | no | no | no | no | yes |

Now read each column from top to bottom and collect the rows marked "yes".

1. Union column: yes for 1, 2, 3, 4. So `A ∪ B = {1, 2, 3, 4}`. (Definition of union.)
2. Intersection column: yes for 2 and 4. So `A ∩ B = {2, 4}`. (Definition of intersection.)
3. `A \ B` column: yes for 1 only. So `A \ B = {1}`. (Definition of difference.)
4. `B \ A` column: yes for 3 only. So `B \ A = {3}`. The two differences are not equal, which shows that the order matters.
5. `U \ A` column: yes for 3 and 5. So the complement of A in U is `{3, 5}`. (Definition of complement, with the universe U.)
6. Are A and B disjoint? Their intersection `{2, 4}` is not empty. So they are not disjoint. (Definition of disjoint.)

Now the count of the union, one operation per step.

7. `|A| = 3`. (Count the members 1, 2, 4.)
8. `|B| = 3`. (Count the members 2, 3, 4.)
9. `|A| + |B| = 3 + 3 = 6`. (Addition.) This is too large: the list "1, 2, 4, 2, 3, 4" has six entries, but 2 and 4 each appear twice.
10. `|A ∩ B| = 2`. (Count the members 2, 4. These are exactly the objects counted twice.)
11. `6 - 2 = 4`. (Subtract one copy of each object that was counted twice.)
12. Check by a different route: count the union directly from step 1. `{1, 2, 3, 4}` has 4 members. The two routes agree.

Why the formula is true for any two finite sets, not only for this pair: take any object x in `A ∪ B` and ask how many times the right-hand side counts it. If x is in A only, `|A|` counts it once, `|B|` counts it zero times, `|A ∩ B|` counts it zero times: total `1 + 0 - 0 = 1`. If x is in B only: `0 + 1 - 0 = 1`. If x is in both: `1 + 1 - 1 = 1`. There are no other cases, because x is in `A ∪ B`. So every member of the union is counted exactly once, which is what `|A ∪ B|` means. This short argument is a proof by cases; lesson 010 names the method.

**Picture.**

![Two overlapping circles inside a rectangle. The left circle is A and holds 1, 2, 4; the right circle is B and holds 2, 3, 4; the numbers 2 and 4 sit in the overlap; 5 sits outside both circles inside the rectangle.](../../figures/009_venn_two_sets.png)

Look first at the rectangle: it is the universe U, and every object under discussion is somewhere inside it. The left circle (blue, hatched with lines rising to the right) is A. The right circle (orange, hatched with lines falling to the right) is B. The two circles cut the rectangle into four regions, and each of the five numbers sits in exactly one region. The region where both hatchings cross is the intersection: it holds 2 and 4. The region of A outside B holds 1: that is `A \ B`. The region of B outside A holds 3: that is `B \ A`. The number 5 is inside the rectangle but outside both circles. The union is everything inside at least one circle: 1, 2, 3, 4. The complement of A is everything in the rectangle outside the left circle: 3 and 5. Conclude: each row of the membership table above is one number in this picture, and the two yes-or-no answers of that row say which region the number is in.

**In Python, line by line.** First plain Python: each operation is written as a loop so that the rule is visible, then with Python's set operators.

<!-- run:009-05 -->
```python
A = {1, 2, 4}
B = {2, 3, 4}

union = set()
for x in A:
    union.add(x)
for x in B:
    union.add(x)

intersection = set()
for x in A:
    if x in B:
        intersection.add(x)

a_minus_b = set()
for x in A:
    if x not in B:
        a_minus_b.add(x)

print("by loops:     union", sorted(union), " intersection", sorted(intersection), " A minus B", sorted(a_minus_b))
print("by operators: union", sorted(A | B), " intersection", sorted(A & B), " A minus B", sorted(A - B))
print("B minus A:", sorted(B - A))
print("disjoint?", A.isdisjoint(B), "  {1} and {3} disjoint?", {1}.isdisjoint({3}))

U = {1, 2, 3, 4, 5}
print("A <= U:", A <= U, "  complement of A in U:", sorted(U - A))

print("|A| + |B| - |A & B| =", len(A), "+", len(B), "-", len(A & B), "=", len(A) + len(B) - len(A & B))
print("|A | B| =", len(A | B))
```
<!-- out:009-05 -->
```text
by loops:     union [1, 2, 3, 4]  intersection [2, 4]  A minus B [1]
by operators: union [1, 2, 3, 4]  intersection [2, 4]  A minus B [1]
B minus A: [3]
disjoint? False   {1} and {3} disjoint? True
A <= U: True   complement of A in U: [3, 5]
|A| + |B| - |A & B| = 3 + 3 - 2 = 4
|A | B| = 4
```

- `union = set()` starts with the empty set. The first loop adds every member of A. The second loop adds every member of B. Adding a member that is already present changes nothing, so 2 and 4 are kept once. After both loops `union` holds `{1, 2, 3, 4}`.
- `intersection = set()` starts empty. The loop visits each x in A, and `if x in B:` lets through only the x that are also in B. This is "in A and in B", written as a loop over A with a test for B.
- `a_minus_b = set()` starts empty. The loop visits each x in A, and `if x not in B:` lets through only the x that are not in B.
- The first `print` shows the three results built by loops. The second `print` shows the same three results from the operators: `A | B` is union (say "A union B"), `A & B` is intersection (say "A intersect B"), `A - B` is difference (say "A minus B"). Do not say "A or B" and "A and B" for these: the results are sets, not truth values (the step-by-step part of the Python section repeats this). The two printed lines agree.
- `sorted(B - A)` shows that the difference in the other direction is the set `B - A = {3}`, printed as the sorted list `[3]`, not `{1}`.
- `A.isdisjoint(B)` is `False`, because 2 and 4 are shared. `{1}.isdisjoint({3})` is `True`: two nonempty sets with nothing in common.
- `U = {1, 2, 3, 4, 5}` names the universe. `A <= U` confirms that A is a subset of U, which the complement needs. `U - A` is the complement.
- The last two `print` lines compute both sides of the counting formula separately: `3 + 3 - 2 = 4` and `len(A | B)`, which is `4`.

The same work in NumPy. NumPy is a library for arrays: sequences of numbers stored together so that one operation can act on every entry at once. NumPy has no set type. It works with sorted arrays that have no repeated entry, and with arrays of `True` and `False` values called **masks**.

<!-- run:009-06 -->
```python
import numpy as np

a = np.array([1, 2, 4])
b = np.array([2, 3, 4])
u = np.array([1, 2, 3, 4, 5])

print("union1d:    ", np.union1d(a, b))
print("intersect1d:", np.intersect1d(a, b))
print("setdiff1d(a, b):", np.setdiff1d(a, b), "  setdiff1d(b, a):", np.setdiff1d(b, a))

in_a = np.isin(u, a)
in_b = np.isin(u, b)
print("u:          ", u)
print("in A:       ", in_a)
print("in B:       ", in_b)
print("in A and B: ", in_a & in_b, "->", u[in_a & in_b])
print("in A or B:  ", in_a | in_b, "->", u[in_a | in_b])
print("not in A:   ", ~in_a, "->", u[~in_a])
print("np.unique([4, 1, 2, 2]):", np.unique(np.array([4, 1, 2, 2])))
```
<!-- out:009-06 -->
```text
union1d:     [1 2 3 4]
intersect1d: [2 4]
setdiff1d(a, b): [1]   setdiff1d(b, a): [3]
u:           [1 2 3 4 5]
in A:        [ True  True False  True False]
in B:        [False  True  True  True False]
in A and B:  [False  True False  True False] -> [2 4]
in A or B:   [ True  True  True  True False] -> [1 2 3 4]
not in A:    [False False  True False  True] -> [3 5]
np.unique([4, 1, 2, 2]): [1 2 4]
```

- `import numpy as np` loads NumPy and gives it the short name `np`.
- `a`, `b` and `u` are arrays holding the members of A, B and U.
- `np.union1d(a, b)`, `np.intersect1d(a, b)` and `np.setdiff1d(a, b)` return sorted arrays with no repeats: the union, the intersection and the difference. The `1d` in the names says that they work on one-dimensional arrays. NumPy prints an array with spaces between the entries and no commas.
- `in_a = np.isin(u, a)` asks the membership question "is this entry of u in a?" for every entry of u at once. The result is a mask: one `True` or `False` per member of the universe. This is the "in A?" column of the by-hand table, as one array. `in_b` is the "in B?" column.
- `in_a & in_b` combines the two masks entry by entry with "and". `in_a | in_b` combines them with "or". `~in_a` flips every entry: "not". These three lines, in the order printed, are the intersection ("and"), union ("or") and complement ("not") columns of the table.
- `u[in_a & in_b]` selects the entries of `u` at the positions where the mask is `True`. That turns a mask back into the list of members: `[2 4]`.
- `np.unique` removes repeats and sorts: it turns the entries `4, 1, 2, 2` into `[1 2 4]`, which is what `set` did in plain Python.

The mask form is the one to remember for [this repository's Transformer](../../../code/transformer.py), which uses arrays of `True` and `False` values, called Boolean masks, for allowed positions. On these masks, `&`, `|` and `~` represent intersection, union and complement. This is an implementation choice. The Python set `allowed = {0, 1, 2}` and the mask `[j in allowed for j in range(4)]` describe the same allowed positions in the universe `{0, 1, 2, 3}`; the mask is `[True, True, True, False]`.

**Common mistake.** Adding two counts to get the number of distinct items, without subtracting the overlap.

<!-- run:009-07 -->
```python
train_ids = {101, 102, 103, 104, 105, 106}
test_ids = {105, 106, 107, 108}

wrong_total = len(train_ids) + len(test_ids)
right_total = len(train_ids | test_ids)
print("adding the two counts:", wrong_total)
print("distinct ids:         ", right_total)
print("counted twice:        ", sorted(train_ids & test_ids))
print("repair: ", len(train_ids), "+", len(test_ids), "-", len(train_ids & test_ids), "=",
      len(train_ids) + len(test_ids) - len(train_ids & test_ids))
print("train minus test:", sorted(train_ids - test_ids))
print("test minus train:", sorted(test_ids - train_ids))
```
<!-- out:009-07 -->
```text
adding the two counts: 10
distinct ids:          8
counted twice:         [105, 106]
repair:  6 + 4 - 2 = 8
train minus test: [101, 102, 103, 104]
test minus train: [107, 108]
```

The two sets of record ids have 6 and 4 members. Adding gives 10, but only 8 different ids exist, because 105 and 106 are in both sets. How to notice the mistake: compute the intersection and look at whether it is empty. The repair is the counting formula: `6 + 4 - 2 = 8`. The last two lines show the second mistake of this section, a difference taken in the wrong direction: "train minus test" and "test minus train" are different sets with different sizes (4 members and 2 members). When you write a difference, say aloud which set you start from and which set you remove.

**Why a researcher cares.** A nonempty intersection between training data and test data is called contamination or leakage: the model is tested on material that it has already seen, and its score no longer measures what you want. [Chapter 42, section 42.4](../../../tutorial/42_evaluation.md) builds a detector from set intersection, and the code does it with the operator from this lesson: [code/eval/contamination.py line 24](../../../code/eval/contamination.py) computes `hits=sorted(g & index)`, where `g` is the set of word groups in one test item and `index` is the set of word groups in the training corpus (line 21 builds it as a union of sets). A researcher who reports "10 examples" when the two splits share 2 of them, or who measures `test - train` when the question was `train & test`, publishes a number that others cannot reproduce.

## Intervals describe continuous ranges

An **interval** contains every real number between its bounds, with endpoints included or excluded as stated. Square brackets include a finite endpoint; parentheses exclude it.

| Interval | Inequality | Endpoint meaning |
| --- | --- | --- |
| `[2, 5]` | `2 ≤ x ≤ 5` | Both included |
| `(2, 5)` | `2 < x < 5` | Both excluded |
| `[2, 5)` | `2 ≤ x < 5` | Two included, five excluded |
| `(-∞, 5]` | `x ≤ 5` | All real numbers at most five |

Infinity `∞` describes unboundedness here; it is not a real endpoint you can include. Always use a parenthesis on an infinite side. The interval `[2, 5]` is not the finite set `{2, 3, 4, 5}`: it also contains 2.1, 3.7, and infinitely many others. Restricting the domain to integers changes membership.

For example, real solutions of `|x| < 3` form `(-3, 3)`, because their distance from zero is less than three. Real solutions of `x ≤ -1 or x > 2` form `(-∞, -1] ∪ (2, ∞)`. A union can have a gap and therefore need not be a single interval.

### Step by step: reading, testing and building intervals

**Say it aloud.**

- `[2, 5]`. Symbol by symbol: "the closed interval from two to five." By meaning: "every real number that is at least two and at most five, with both two and five included."
- `(2, 5)`. Symbol by symbol: "the open interval from two to five." By meaning: "every real number strictly between two and five; two and five themselves are left out."
- `[2, 5)`. "The interval from two inclusive to five exclusive." It is also called half-open.
- `(-∞, 5]`. Symbol by symbol: "the interval from negative infinity to five, five included." By meaning: "every real number that is at most five."
- `x ∈ [2, 5)`. "x is in the interval from two inclusive to five exclusive", which means the same as "two is less than or equal to x, and x is less than five".
- `(-∞, -1] ∪ (2, ∞)`. "The union of the interval up to negative one inclusive and the interval above two."
- How NOT to say it: do not read `(2, 5)` as "the point two five" without looking at the context. The same written form also names an ordered pair of coordinates (lesson 008). The sentence around it tells you which: "x ∈ (2, 5)" is an interval, "the point (2, 5)" is a pair. Do not say "from two to five" without saying whether the ends are included. Do not say "infinity is included"; infinity is not a real number, so it is never a member.

**How to think about it.**

1. *What kind of object is it?* A set of real numbers. All of lesson 009 so far applies: membership, subset, union, intersection.
2. *How is membership decided?* By one or two inequalities. A bracket `[` or `]` means the inequality allows equality (`≤`). A parenthesis `(` or `)` means it does not (`<`).
3. *What is fixed and what varies?* The two endpoints and the two bracket shapes are fixed. The candidate x varies.
4. *Where can a mistake hide?* At the endpoints. Away from the endpoints all four bracket choices agree. So test the endpoints first.
5. *What is the smallest example?* Compare `[2, 2]`, which is the one-member set `{2}`, with `(2, 2)`, which is empty: no x satisfies `2 < x < 2`.
6. *What is it NOT saying?* `[2, 5]` is not the set `{2, 3, 4, 5}`. It has infinitely many members, and no list of them exists.

**By hand, every step.** Three tasks.

Task 1: for each of the numbers 1.9, 2, 3.7, 5 and 5.1, decide membership in `[2, 5]`, `(2, 5)` and `[2, 5)`.

1. Write the two tests for each interval. `[2, 5]`: `2 ≤ x` and `x ≤ 5`. `(2, 5)`: `2 < x` and `x < 5`. `[2, 5)`: `2 ≤ x` and `x < 5`. (Bracket means `≤`, parenthesis means `<`.)
2. x = 1.9. The left test fails in all three, because 1.9 is less than 2. Not a member of any.
3. x = 2. `2 ≤ 2` is true and `2 < 2` is false. So 2 passes the left test of `[2, 5]` and `[2, 5)` and fails the left test of `(2, 5)`. The right tests `2 ≤ 5` and `2 < 5` are true. Result: in `[2, 5]`, not in `(2, 5)`, in `[2, 5)`.
4. x = 3.7. `2 < 3.7` and `3.7 < 5` are both true, and a strict inequality that is true makes the non-strict one true as well. Result: in all three.
5. x = 5. `5 ≤ 5` is true and `5 < 5` is false. Result: in `[2, 5]`, not in `(2, 5)`, not in `[2, 5)`.
6. x = 5.1. The right test fails in all three. Not a member of any.
7. Check by a different route: only the endpoints 2 and 5 received different answers from different intervals. That is what "the brackets only matter at the endpoints" predicts.

Task 2: find the real solutions of `|x| < 3` and write them as an interval. Lesson 003 defined the absolute value `|x|` as the distance of x from zero. As a formula, that distance is `x` when `x ≥ 0` and `-x` when `x < 0`; for example `|-5| = -(-5) = 5`.

1. Split into two cases that together cover every real x: `x ≥ 0` or `x < 0`. (Every real number is one or the other.)
2. Case `x ≥ 0`. Replace `|x|` by `x`. (Definition of absolute value in this case.) The condition becomes `x < 3`.
3. Combine with the case condition: `0 ≤ x` and `x < 3`. As an interval: `[0, 3)`.
4. Case `x < 0`. Replace `|x|` by `-x`. (Definition of absolute value in this case.) The condition becomes `-x < 3`.
5. Multiply both sides by -1 and reverse the inequality sign: `x > -3`. (Lesson 007: multiplying an inequality by a negative number reverses its direction.)
6. Combine with the case condition: `-3 < x` and `x < 0`. As an interval: `(-3, 0)`.
7. The solution set is the union of the two cases: `(-3, 0) ∪ [0, 3)`. The first piece holds every number between -3 and 0 except 0 itself, and the second piece starts with 0 itself. Together they leave no gap: the union is `(-3, 3)`.
8. Check by a different route, the distance meaning: `|x| < 3` says "x is less than three units from zero". The points less than three units from zero lie strictly between -3 and 3. Check the endpoints: `|3| = 3`, and `3 < 3` is false, so 3 is excluded; `|-3| = 3`, so -3 is excluded. Check one inside point: `|-2.9| = 2.9 < 3`, true. The interval `(-3, 3)` agrees on all three.

Task 3: write the real solutions of `x ≤ -1 or x > 2` in interval notation.

1. `x ≤ -1` has no lower bound and includes -1. As an interval: `(-∞, -1]`. (Parenthesis on the infinite side, bracket at the included endpoint.)
2. `x > 2` excludes 2 and has no upper bound. As an interval: `(2, ∞)`.
3. The word "or" between two conditions means the union of their solution sets: `(-∞, -1] ∪ (2, ∞)`.
4. Check with three test points. x = -1: `-1 ≤ -1` is true, so it is in. x = 0: `0 ≤ -1` is false and `0 > 2` is false, so it is out; 0 is in the gap. x = 2: `2 ≤ -1` is false and `2 > 2` is false, so it is out.

**Picture.**

![Six horizontal number lines from negative four to seven. Each shows one interval as a thick bar. Included endpoints are filled dots, excluded endpoints are hollow dots, and arrowheads mark sides that continue without end. The last line has two separate bars with a gap from negative one to two.](../../figures/009_intervals_number_line.png)

**Moving picture.** [Intervals test membership and sets count overlap](../../viz/pages/009_intervals_and_set_operations.html) It tests [2, 5] against (2, 5) at their endpoints, then combines [2, 5] with (−3, 3) by union, intersection, difference and complement in the real numbers. It also counts the finite union of A = {1, 2, 4} and B = {2, 3, 4} as 3 + 3 − 2 = 4. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, draggable interval ends, endpoint switches, sliders for the ends and test point, a button to show all four operations, 2 questions to answer before you look, and a Python program that prints the same numbers. First decide by hand whether 2 and 3 belong to [2, 5] ∩ (−3, 3).

Look first at the dots, not at the bars. A filled dot means the endpoint is a member (a square bracket). A hollow dot means it is not (a parenthesis). An arrowhead means the bar continues for ever on that side and has no endpoint. The horizontal axis is the real number x. The thick bar marks the members. Compare the first three rows: the bars are identical, and only the dots differ. The fifth row is the solution of `|x| < 3` from Task 2: both dots are hollow. The last row is Task 3: two bars with a gap between -1 and 2, where the left bar ends in a filled dot and the right bar starts with a hollow dot. Conclude: an interval is a bar plus a decision at each end, and a union of intervals can have a gap.

**In Python, line by line.** Plain Python with exact fractions. A Python `Fraction` keeps the test points exact, so that a point such as 2.1 is exactly twenty-one tenths.

<!-- run:009-08 -->
```python
from fractions import Fraction

def in_interval(x, left, right, left_closed, right_closed):
    left_ok = (left <= x) if left_closed else (left < x)
    right_ok = (x <= right) if right_closed else (x < right)
    return left_ok and right_ok

points = [Fraction(19, 10), 2, Fraction(21, 10), Fraction(37, 10), 5, Fraction(51, 10)]
print("x      [2, 5]  (2, 5)  [2, 5)")
for x in points:
    row = [in_interval(x, 2, 5, True, True),
           in_interval(x, 2, 5, False, False),
           in_interval(x, 2, 5, True, False)]
    print(f"{str(x):6} {str(row[0]):7} {str(row[1]):7} {str(row[2])}")

print("x <= 5 for the same points:", [x <= 5 for x in points])
print("chained comparison 2 <= 3.7 < 5:", 2 <= 3.7 < 5)
```
<!-- out:009-08 -->
```text
x      [2, 5]  (2, 5)  [2, 5)
19/10  False   False   False
2      True    False   True
21/10  True    True    True
37/10  True    True    True
5      True    False   False
51/10  False   False   False
x <= 5 for the same points: [True, True, True, True, True, False]
chained comparison 2 <= 3.7 < 5: True
```

- `def in_interval(x, left, right, left_closed, right_closed):` defines a **function**: a named piece of code with inputs. Say: "define in-interval, taking x, left, right, left-closed and right-closed." The indented lines are the body. They run each time the function is called.
- `left_ok = (left <= x) if left_closed else (left < x)` chooses between two tests. Read it as: "left-ok is `left <= x` if the left end is closed, otherwise `left < x`." This is the bracket rule: closed means `≤`, open means `<`.
- `right_ok = ...` does the same for the right end.
- `return left_ok and right_ok` hands back `True` only when both tests passed. `and` is the word from the definition of an interval: "at least the left end *and* at most the right end".
- `points = [...]` is a list of six test points: 19/10, 2, 21/10, 37/10, 5 and 51/10. They are the by-hand points of Task 1 plus 2.1.
- The first `print` writes the header of a table.
- `for x in points:` runs once per test point. `row` holds three answers: membership in `[2, 5]` (both ends closed: `True, True`), in `(2, 5)` (`False, False`) and in `[2, 5)` (`True, False`).
- `print(f"{str(x):6} {str(row[0]):7} ...")` uses an **f-string**: a text in quotation marks with the letter `f` in front. Inside it, a part in curly braces is replaced by a value. `str(x)` turns the value into text, and `:6` pads the text to 6 characters so that the columns line up. These braces are formatting marks. They are not sets.
- `[x <= 5 for x in points]` is a **list comprehension**: "the list of `x <= 5`, for x in points." It tests membership in `(-∞, 5]` for all six points. Only the last point, 51/10, fails.
- `2 <= 3.7 < 5` is a **chained comparison**. Python reads it as `2 <= 3.7 and 3.7 < 5`. It is the direct translation of `3.7 ∈ [2, 5)`.

Read the table: the rows for `2` and `5` are the only rows where the three columns differ, as in Task 1.

**Boundary cases in the notebook.** Before drawing an interval, ask whether any number can pass both tests. For `(2, 2]`, the tests are `2 < x` and `x ≤ 2`. They cannot both hold, so the set is empty. `[2, 2)` and `(2, 2)` are empty for the same reason. For `[2, 2]`, the tests are `2 ≤ x ≤ 2`, so the only member is 2. If the left bound exceeds the right bound, no x can pass both tests either. In the notebook's Step 6, try each case: an empty set must show `∅` with no bar or endpoint dots; the one-member set must show one filled dot. The claim that the midpoint is an interior member needs the condition `left < right`.

**Decimal bounds in the notebook.** Step 6 accepts finite integers, decimals and `Fraction` values. It converts both bounds with `Fraction(str(...))` before doing arithmetic or testing membership: this treats their displayed text as exact rational numbers. With bounds 2.5 and 5, the fractions are `5/2` and `5`, their sum is `15/2`, and their midpoint is `(15/2)/2 = 15/4`. In `[2.5, 5)`, the left bound and midpoint belong; the right bound does not. Without converting the bounds first, `left + right` would compute `2.5 + 5 = 7.5`, a float. Passing that sum to `Fraction(left + right, 2)` means calling `Fraction(7.5, 2)`, which fails because its numerator is a float; adding the converted bounds and then dividing by 2 avoids that failure. The drawing uses floating-point positions, but the membership tests use the exact fractions (Sources, item 5).

The second snippet checks Task 2 and Task 3 on a grid of exact test points.

<!-- run:009-09 -->
```python
from fractions import Fraction

grid = [Fraction(k, 2) for k in range(-8, 9)]
print("grid from", grid[0], "to", grid[-1], "in steps of 1/2:", len(grid), "points")

disagree = [x for x in grid if (abs(x) < 3) != (-3 < x < 3)]
print("points where |x| < 3 and -3 < x < 3 disagree:", disagree)
print("grid points with |x| < 3:", [str(x) for x in grid if abs(x) < 3])

def in_union(x):
    return x <= -1 or x > 2

for x in [-2, -1, Fraction(-1, 2), 0, 2, Fraction(5, 2)]:
    print("x =", str(x).rjust(4), "  x <= -1:", str(x <= -1).ljust(5), "  x > 2:", str(x > 2).ljust(5),
          "  in the union:", in_union(x))
```
<!-- out:009-09 -->
```text
grid from -4 to 4 in steps of 1/2: 17 points
points where |x| < 3 and -3 < x < 3 disagree: []
grid points with |x| < 3: ['-5/2', '-2', '-3/2', '-1', '-1/2', '0', '1/2', '1', '3/2', '2', '5/2']
x =   -2   x <= -1: True    x > 2: False   in the union: True
x =   -1   x <= -1: True    x > 2: False   in the union: True
x = -1/2   x <= -1: False   x > 2: False   in the union: False
x =    0   x <= -1: False   x > 2: False   in the union: False
x =    2   x <= -1: False   x > 2: False   in the union: False
x =  5/2   x <= -1: False   x > 2: True    in the union: True
```

- `grid = [Fraction(k, 2) for k in range(-8, 9)]` builds the fractions -8/2, -7/2, …, 8/2, which are the numbers from -4 to 4 in steps of one half. There are 17 of them.
- `disagree = [x for x in grid if (abs(x) < 3) != (-3 < x < 3)]` keeps each grid point where the two conditions give different answers. `abs(x)` is Python's absolute value. `!=` means "is not equal to". The list is empty: on all 17 points, `|x| < 3` and `-3 < x < 3` agree.
- The next line lists the grid points that satisfy `|x| < 3`. The list starts at -5/2 and ends at 5/2. The points -3 and 3 are on the grid and are not in the list: the endpoints are excluded.
- `def in_union(x): return x <= -1 or x > 2` is the membership test of Task 3. `or` is the union.
- The last loop prints, for six test points, each part of the condition and the result. `str(x).rjust(4)` and `.ljust(5)` pad the text on the left or on the right so that the columns line up. The points -1/2, 0 and 2 are in the gap.

What this run does and does not establish. It establishes that the two conditions agree at 17 points. It does not prove that they agree at every real number: the grid has no point such as 2.99 or 3.01. The by-hand argument in Task 2 covers every real x, because its two cases cover every real x. The run is a check on the argument. A disagreement at one grid point would have refuted the claim; agreement at all 17 supports it and no more.

**Common mistake.** Using a list of integers where an interval of real numbers was meant. Python's `range` looks like an interval and is not one.

<!-- run:009-10 -->
```python
print("list(range(2, 5)):", list(range(2, 5)))
print("5 in range(2, 5):", 5 in range(2, 5))
print("3.7 in range(2, 6):", 3.7 in range(2, 6))
print("2 <= 3.7 <= 5:", 2 <= 3.7 <= 5)
print("len({2, 3, 4, 5}):", len({2, 3, 4, 5}))
inside = [2, 2.1, 3.7, 4.999, 5]
print("all of", inside, "satisfy 2 <= x <= 5:", all(2 <= x <= 5 for x in inside))
```
<!-- out:009-10 -->
```text
list(range(2, 5)): [2, 3, 4]
5 in range(2, 5): False
3.7 in range(2, 6): False
2 <= 3.7 <= 5: True
len({2, 3, 4, 5}): 4
all of [2, 2.1, 3.7, 4.999, 5] satisfy 2 <= x <= 5: True
```

- `list(range(2, 5))` is `[2, 3, 4]`: three integers. `range(2, 5)` includes 2 and excludes 5, like the half-open interval `[2, 5)`, but it contains only integers.
- `5 in range(2, 5)` is `False`: the right end of a `range` is always excluded. A learner who wants `[2, 5]` and writes `range(2, 5)` loses the endpoint 5.
- `3.7 in range(2, 6)` is `False`. The real number 3.7 lies between 2 and 6, but a `range` has no non-integer members.
- `2 <= 3.7 <= 5` is `True`. This is how to test membership in `[2, 5]`: with the inequalities, not with a list.
- `len({2, 3, 4, 5})` is 4. The interval `[2, 5]` has no finite length in this sense; it has infinitely many members.
- The last line confirms that 2, 2.1, 3.7, 4.999 and 5 all satisfy `2 <= x <= 5`. Three of these five are not integers.

How to notice the mistake: ask "what is the domain, integers or reals?" before writing any code. The repair: for real numbers use a comparison such as `2 <= x <= 5`; for integers say so and use `range(2, 6)`, whose second argument is one more than the last integer wanted.

**Why a researcher cares.** Valid token ids form a half-open range of integers: with a vocabulary of V tokens the ids are 0, 1, …, V-1, which is `{t ∈ ℤ : 0 ≤ t < V}`. The check at [code/transformer_lbl/part0.py line 854](../../../code/transformer_lbl/part0.py) is written as the chained comparison `0 <= t < cfg.src_vocab`, with `<=` on the left and `<` on the right. Writing `<=` on the right would accept the id V, which has no row in the embedding table.

The same half-open convention appears in the next-token training windows of [Chapter 19, Step 8](../../../tutorial/19_build_a_modern_gpt.md). Each example needs T input tokens and their T next-token targets. The targets are shifted one position forward, so together they need T+1 tokens. Here N and T are integers, with T positive.

1. Number the N token positions from 0 through N-1.
2. At start s, the input positions run from s through s+T-1. The target positions run from s+1 through s+T. The last target needs one position beyond the last input.
3. The last target must be inside the data: `s+T ≤ N-1`.
4. Subtract T from both sides: `s ≤ N-T-1`. A start must also satisfy `s ≥ 0`.
5. If `N ≥ T+1`, the legal starts are 0 through N-T-1, so "the exclusive random upper bound is N-T". If `N = T+1`, only start 0 is legal. If `N < T+1`, there is no full shifted window.

Check a small case: with `N = 5` and `T = 2`, ordinary two-token windows can start at 0, 1, 2 or 3. Shifted input/target windows can start only at 0, 1 or 2. Start 3 would need target position `3+2 = 5`, beyond the last position 4. The input and target slices in [code/lab_gpt/train_gpt.py, `get_batch`](../../../code/lab_gpt/train_gpt.py) use exactly this shift. An included endpoint that should be excluded reads one position past the end of the data. An error of this kind is called an off-by-one error. The habit from this section finds it: test the endpoints first.

## Statements, predicates, and connectives

**Before the examples below.** An integer n is **even** if `n = 2m` for some integer m: it is twice an integer. For example, `4 = 2 × 2` is even. For 7, solving `7 = 2m` gives `m = 7/2`, which is not an integer, so 7 is not even.

A **mathematical statement** is an assertion with a truth value: true or false in the stated context. “Seven is even” is a false statement. A Python **statement** is a separate programming term: an instruction such as assignment need not assert something true or false. A **predicate** is a condition with an input, such as `P(x): x > 2`. Specify x or quantify over a domain before assigning a truth value to the full claim.

Let P and Q be statements. Logical **and**, written `P ∧ Q`, requires both. Logical **or**, written `P ∨ Q`, is inclusive: at least one, possibly both. **Not**, written `¬P`, negates P.

| P | Q | P and Q | P or Q | not P |
| --- | --- | --- | --- | --- |
| True | True | True | True | False |
| True | False | False | True | False |
| False | True | False | True | True |
| False | False | False | False | True |

For real x, negating `x < 2` gives `x ≥ 2`; the equality case matters. Negating “P and Q” gives “not P or not Q.” Negating “P or Q” gives “not P and not Q.” These are **De Morgan's laws**. Check each against the four rows above.

### Step by step: statements, predicates, and the words "and", "or", "not"

**Say it aloud.**

- `P(x): x > 2`. Symbol by symbol: "P of x is the condition x greater than two." By meaning: "P is a test. Give it a number and it becomes a statement that is true or false."
- `P ∧ Q`. Symbol by symbol: "P and Q." By meaning: "both P and Q are true."
- `P ∨ Q`. Symbol by symbol: "P or Q." By meaning: "at least one of P and Q is true; both may be."
- `¬P`. Symbol by symbol: "not P." By meaning: "P is false." The truth value of `¬P` is the opposite of the truth value of P.
- `¬(P ∧ Q) = (¬P) ∨ (¬Q)`. "Not the statement P-and-Q is the same as not-P or not-Q." By meaning: "to say that they are not both true is to say that at least one is false."
- `¬(P ∨ Q) = (¬P) ∧ (¬Q)`. "Not the statement P-or-Q is the same as not-P and not-Q." By meaning: "to say that neither is true is to say that both are false."
- How NOT to say it: in everyday speech "or" often means "one or the other, not both" ("tea or coffee?"). In mathematics "or" always allows both. When you mean "exactly one", say "exactly one of P and Q". Do not read `¬(x < 2)` as "x is greater than two"; the correct reading is "x is not less than two", which is "x is at least two".

**How to think about it.**

1. *What kind of object is this?* "Seven is even" is a statement: it has a truth value (false). `x > 2` alone is a predicate: it has no truth value until x is given. `x + 2` is an expression: it has a number as its value, not a truth value. Sort every line you read into one of these three kinds.
2. *What are the inputs?* A connective takes one or two truth values and returns one truth value. It never looks at what the statements are about. That is why a table with four rows describes "and" and "or" completely: two inputs with two possible values each give `2 × 2 = 4` cases.
3. *What is fixed and what varies?* The table of a connective is fixed for ever. The statements P and Q vary.
4. *What would break it?* A sentence with no truth value: a question, a command, or a predicate whose variable has not been given.
5. *What is the smallest example?* `¬P`, with one input and two rows.
6. *What is it NOT saying?* "P or Q" does not say which one is true. "P and Q" does not say that P causes Q or that they are related in any way.

**By hand, every step.** Three tasks.

Task 1: let `P(x): x > 2` and `Q(x): x is even`. Find the truth value of `P(x) ∧ Q(x)`, `P(x) ∨ Q(x)` and `¬P(x)` at x = 4, x = 3 and x = 2.

1. x = 4. `4 > 2` is true, so P(4) is true. `4 = 2 × 2`, so Q(4) is true.
2. Look up the row (True, True) in the table of the section above: "and" gives True, "or" gives True, "not P" gives False.
3. x = 3. `3 > 2` is true, so P(3) is true. 3 is not even, so Q(3) is false.
4. Row (True, False): "and" gives False, "or" gives True, "not P" gives False.
5. x = 2. `2 > 2` is false, so P(2) is false. `2 = 2 × 1`, so Q(2) is true.
6. Row (False, True): "and" gives False, "or" gives True, "not P" gives True.
7. Check by a different route: `¬P(x)` should be the statement `x ≤ 2`. At x = 4: `4 ≤ 2` false. At x = 3: false. At x = 2: `2 ≤ 2` true. These match steps 2, 4 and 6.

Task 2: verify the first De Morgan law, `¬(P ∧ Q)` equals `(¬P) ∨ (¬Q)`, in all four rows. Fill one new column per step.

| Row | P | Q | P ∧ Q | ¬(P ∧ Q) | ¬P | ¬Q | (¬P) ∨ (¬Q) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | True | True | True | False | False | False | False |
| 2 | True | False | False | True | False | True | True |
| 3 | False | True | False | True | True | False | True |
| 4 | False | False | False | True | True | True | True |

1. Column `P ∧ Q`: True only in row 1, where both are True. (Definition of "and".)
2. Column `¬(P ∧ Q)`: flip the previous column. False, True, True, True. (Definition of "not".)
3. Columns `¬P` and `¬Q`: flip the P column and the Q column. (Definition of "not".)
4. Column `(¬P) ∨ (¬Q)`: True when at least one of the two previous columns is True. False, True, True, True. (Definition of "or".)
5. Compare the column of step 2 with the column of step 4, row by row: False and False, True and True, True and True, True and True. They agree in every row.
6. The four rows are all the cases there are. So the two statements have the same truth value whatever P and Q are. This check is a complete proof, because the domain (four rows) is finite and every member of it was checked.

Task 3: negate the statement `0 ≤ x < 1` for a real number x.

1. Write the hidden "and": `0 ≤ x < 1` means `(0 ≤ x) ∧ (x < 1)`. (A chained inequality is two inequalities joined by "and".)
2. Apply the first De Morgan law: `¬((0 ≤ x) ∧ (x < 1))` is `¬(0 ≤ x) ∨ ¬(x < 1)`.
3. Negate the first inequality: "not (0 is at most x)" is "0 is greater than x", which is `x < 0`. (For two real numbers exactly one of `a ≤ b` and `a > b` holds.)
4. Negate the second inequality: "not (x is less than 1)" is `x ≥ 1`. The equality case moves to the negation.
5. The negation is `x < 0 or x ≥ 1`. As a set: `(-∞, 0) ∪ [1, ∞)`.
6. Check by a different route, with sets: the statement says `x ∈ [0, 1)`. Its negation should be the complement of `[0, 1)` in ℝ: everything left of 0 with 0 excluded, and everything from 1 on with 1 included. That is `(-∞, 0) ∪ [1, ∞)`. Check the endpoints: x = 0 satisfies the statement, so it must fail the negation: `0 < 0` false, `0 ≥ 1` false. Correct. x = 1 fails the statement (`1 < 1` is false), so it must satisfy the negation: `1 ≥ 1` true. Correct.

Notice the connection between the two halves of this lesson. "And" between conditions is intersection of their solution sets. "Or" is union. "Not" is complement. De Morgan's laws for statements are also laws for sets: the complement of an intersection is the union of the complements.

**Picture.**

![A grid with six columns headed P, Q, P and Q, P or Q, not P, if P then Q, and four rows for the four combinations of True and False. Cells that hold True are shaded and bold; cells that hold False are dotted.](../../figures/009_truth_table.png)

Look first at the two columns left of the thick vertical line. They list the four possible inputs: (True, True), (True, False), (False, True), (False, False). Every column to the right is the output of one connective for the inputs of that row. Shaded cells with bold text hold True; dotted cells hold False; the word in each cell says the same thing as the shading. Read the "P and Q" column: one True, at the top. Read the "P or Q" column: one False, at the bottom. The last column, "if P then Q", belongs to the next section; for now notice only that it has exactly one False, in the second row. Conclude: a connective is a small function from truth values to a truth value, and a table with four rows is its complete definition.

**In Python, line by line.** Plain Python. Python's words `and`, `or` and `not` are the three connectives. `True` and `False` are Python's two truth values; a value of this kind is called a Boolean.

<!-- run:009-11 -->
```python
from itertools import product

print("P      Q      P and Q  P or Q  not P")
for P, Q in product([True, False], repeat=2):
    print(f"{str(P):6} {str(Q):6} {str(P and Q):8} {str(P or Q):7} {str(not P)}")

print()
print("P      Q      not (P and Q)  (not P) or (not Q)  same?")
for P, Q in product([True, False], repeat=2):
    left = not (P and Q)
    right = (not P) or (not Q)
    print(f"{str(P):6} {str(Q):6} {str(left):14} {str(right):19} {left == right}")

second_law = all((not (P or Q)) == ((not P) and (not Q)) for P, Q in product([True, False], repeat=2))
print("second law holds in all four rows:", second_law)
```
<!-- out:009-11 -->
```text
P      Q      P and Q  P or Q  not P
True   True   True     True    False
True   False  False    True    False
False  True   False    True    True
False  False  False    False   True

P      Q      not (P and Q)  (not P) or (not Q)  same?
True   True   False          False               True
True   False  True           True                True
False  True   True           True                True
False  False  True           True                True
second law holds in all four rows: True
```

- `from itertools import product` loads a standard-library function. `product([True, False], repeat=2)` produces every pair that can be formed from the two values: `(True, True)`, `(True, False)`, `(False, True)`, `(False, False)`. These are the four rows of a truth table, in the same order as the table of the section above.
- `for P, Q in product([True, False], repeat=2):` runs the indented line once per pair, binding the first value of the pair to `P` and the second to `Q`.
- The `print` with the f-string writes one table row: `P`, `Q`, `P and Q`, `P or Q` and `not P`. The numbers after the colons pad each entry so that the columns line up.
- `print()` with nothing inside prints an empty line.
- In the second loop, `left = not (P and Q)` computes the left side of the first De Morgan law for this row. `right = (not P) or (not Q)` computes the right side. The parentheses are written out so that the grouping is visible.
- `left == right` compares the two sides. The last column prints `True` in all four rows.
- `second_law = all(... for P, Q in product(...))` checks the second law in all four rows in one expression: `all` returns `True` only if the comparison is `True` for every pair.

Compare the first printed table with the table of the section above, and the second with the by-hand table of Task 2. They agree row for row.

**Common mistake.** Negating a strict inequality with the opposite strict inequality, and negating "and" with "and".

<!-- run:009-12 -->
```python
for x in [1, 2, 3]:
    claim = x < 2
    wrong_negation = x > 2
    right_negation = x >= 2
    print("x =", x, "  x < 2:", str(claim).ljust(5), "  x > 2:", str(wrong_negation).ljust(5),
          "  x >= 2:", str(right_negation).ljust(5), "  not (x < 2):", not claim)

P, Q = True, False
print("not (P and Q):", not (P and Q))
print("wrong: (not P) and (not Q):", (not P) and (not Q))
print("right: (not P) or (not Q): ", (not P) or (not Q))
```
<!-- out:009-12 -->
```text
x = 1   x < 2: True    x > 2: False   x >= 2: False   not (x < 2): False
x = 2   x < 2: False   x > 2: False   x >= 2: True    not (x < 2): True
x = 3   x < 2: False   x > 2: True    x >= 2: True    not (x < 2): True
not (P and Q): True
wrong: (not P) and (not Q): False
right: (not P) or (not Q):  True
```

- The loop tries x = 1, 2, 3. The column `x > 2` is the wrong negation of `x < 2`; the column `x >= 2` is the right one; the last column is Python's own `not (x < 2)`.
- At x = 2 the row reads: `x < 2` is `False`, so its negation must be `True`. The wrong negation `x > 2` gives `False`. The right negation `x >= 2` gives `True`, which agrees with `not (x < 2)`. The boundary value is where the wrong negation fails. At x = 1 and x = 3 the wrong and right negations agree, so tests away from the boundary do not find the mistake.
- The last three lines use P true and Q false. `not (P and Q)` is `True`. The wrong negation `(not P) and (not Q)` is `False`. The right one, `(not P) or (not Q)`, is `True`.

How to notice the mistake: test the boundary value, and test a row where exactly one of P and Q is true. The repair: the negation of `<` is `≥`, the negation of `≤` is `>`, and negation turns "and" into "or" and "or" into "and".

**Why a researcher cares.** A Transformer decides which positions may attend to which with Boolean logic on masks. The decoder's mask is the "and" of two conditions, written at [code/transformer.py line 262](../../../code/transformer.py): `return make_pad_mask(tgt, pad_idx) & make_causal_mask(tgt.size(1), tgt.device)`. A position is allowed when it is a real token *and* it is not in the future. Line 63 of the same file uses "not": `scores.masked_fill(~mask, ...)` fills the positions where the mask is *not* true. [Line-by-line lesson 2, sections L2.5 and L2.13](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md) walks through both lines. If a researcher writes `|` where `&` belongs, a position is allowed when it is real *or* not in the future, so padding and future tokens leak into the model's input. A model trained to predict the next token can then read that token from its own input. Its training loss can fall for that wrong reason, and the model fails when it generates text, because at generation time the future tokens do not exist yet. The wrong negation is equally costly: a mask that says "keep" passed to code that expects "block" inverts every decision.

## Implications are conditional claims

`P ⇒ Q` means “if P, then Q.” P is the **hypothesis** or antecedent; Q is the **conclusion** or consequent. It is false precisely when P is true and Q is false. When P is false, the implication is true under ordinary mathematical logic. This is sometimes called **vacuous truth**. It says the stated conditional has no counterexample in that case; it does not establish Q by itself.

“If an integer is divisible by four, then it is even” is true. “Divisible by four” means it equals `4k` for some integer k; “even” means it equals `2m` for some integer m. Taking `m = 2k` proves the implication.

The **converse**, “if it is even, then it is divisible by four,” is false: six is even but not divisible by four. The **contrapositive**, “if it is not even, then it is not divisible by four,” is equivalent to the original implication. The **inverse**, “if it is not divisible by four, then it is not even,” is not equivalent; six also refutes it.

`P ⇔ Q` means “P if and only if Q”: both implications hold. Say “Q is necessary for P” when `P ⇒ Q`; say “P is sufficient for Q” for the same implication. An even integer satisfies a necessary condition for divisibility by four, but evenness is not sufficient.

### Step by step: "if P then Q", its converse, its contrapositive and its inverse

**Say it aloud.**

- `P ⇒ Q`. Symbol by symbol: "P implies Q" or "if P, then Q". By meaning: "whenever P is true, Q is true as well; the case 'P true and Q false' does not occur."
- `Q ⇒ P` is the converse: "if Q, then P". `¬Q ⇒ ¬P` is the contrapositive: "if not Q, then not P". `¬P ⇒ ¬Q` is the inverse: "if not P, then not Q".
- `P ⇔ Q`. Symbol by symbol: "P if and only if Q." By meaning: "P and Q are true together or false together."
- "Q is necessary for P": P cannot be true without Q. "P is sufficient for Q": P being true is enough to make Q true. Both sentences say `P ⇒ Q`.
- How NOT to say it: do not read `P ⇒ Q` as "P causes Q", "P, therefore Q" or "P and then Q". The implication does not say that P is true. It does not say that anything happens in time. Do not read `⇒` as "equals"; an implication goes in one direction.

**How to think about it.**

1. *What kind of object is this?* `P ⇒ Q` is one statement built from two statements. It has its own truth value.
2. *What is it a promise about?* Think of it as a promise: "if you give me a case where P holds, Q will hold in that case." The promise is broken in one situation only: P holds and Q fails. If P does not hold, the promise was not tested, so it was not broken. A promise that is not broken counts as kept. That is why the two rows with P false are True. This is the meaning of "vacuous truth".
3. *What is fixed and what varies?* For a claim such as "if n is divisible by four, then n is even", the two predicates are fixed and n varies over the integers. The claim is true when the promise is kept for every n.
4. *What would break it?* One n with the hypothesis true and the conclusion false. Such an n is called a counterexample.
5. *What is the smallest example?* The four-row table. Only the row (True, False) gives False.
6. *What is it NOT saying?* It does not say that Q implies P. It does not say that P is true. It does not say that Q is false when P is false.

**By hand, every step.** Four tasks.

Task 1: prove "for every integer n, if n is divisible by four, then n is even". This is the first proof of the course written out in full, so every part is labelled.

*What is to be shown:* n is even. By the definition in the section above, that means: there is an integer m with `n = 2m`. To show it we must produce such an m.

*What may be assumed:* n is an integer and n is divisible by four. By the definition, that means: there is an integer k with `n = 4k`. We do not know which integer n is. We may use only what the hypothesis gives us.

1. Let n be an integer that is divisible by four. (We take an arbitrary n that satisfies the hypothesis. If the hypothesis is false for some n, the implication holds for that n with nothing to do.)
2. There is an integer k with `n = 4k`. (Definition of "divisible by four". This is where the hypothesis is used.)
3. `4 = 2 × 2`. (Arithmetic fact.)
4. `n = (2 × 2) × k`. (Substitute step 3 into step 2.)
5. `n = 2 × (2 × k)`. (Associative law of multiplication: the grouping of a product can be changed.)
6. Let `m = 2k`. The number m is an integer. (The product of two integers is an integer. This step is needed: the definition of "even" asks for an *integer* m.)
7. `n = 2m`. (Substitute step 6 into step 5.)
8. So n is even. (Definition of "even", with the integer m from step 6.)

Check with numbers, a different route: n = 12 gives `k = 3`, `m = 6`, and `2 × 6 = 12`. n = -8 gives `k = -2`, `m = -4`, and `2 × (-4) = -8`. n = 0 gives `k = 0`, `m = 0`. The three checks agree with the proof. They do not replace it: the proof covers every integer of the form 4k, and three numbers cover three.

Task 2: refute the converse, "if n is even, then n is divisible by four".

1. To refute a claim "for every n, if P(n) then Q(n)", find one n with P(n) true and Q(n) false. (Row (True, False) of the table.)
2. Try n = 6. Is the hypothesis true? `6 = 2 × 3`, and 3 is an integer, so 6 is even. Yes.
3. Is the conclusion false? If `6 = 4k`, then `k = 6/4 = 3/2`, which is not an integer. So 6 is not divisible by four. Yes, the conclusion is false.
4. So n = 6 is a counterexample, and the converse is false.
5. Check that the choice of counterexample obeys the rule: n = 4 would not work (hypothesis true, conclusion true). n = 3 would not work (hypothesis false, so nothing is tested). A counterexample must make the hypothesis true.

Task 3: show that an implication and its contrapositive always have the same truth value, and that an implication and its converse do not.

| Row | P | Q | P ⇒ Q | ¬Q | ¬P | ¬Q ⇒ ¬P | Q ⇒ P |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | True | True | True | False | False | True | True |
| 2 | True | False | False | True | False | False | True |
| 3 | False | True | True | False | True | True | False |
| 4 | False | False | True | True | True | True | True |

1. Column `P ⇒ Q`: False only where P is True and Q is False, which is row 2. (Definition of implication.)
2. Columns `¬Q` and `¬P`: flip the Q column and the P column.
3. Column `¬Q ⇒ ¬P`: False only where `¬Q` is True and `¬P` is False. Look for that pair in the two previous columns: it occurs in row 2 only. (Definition of implication, applied to the statements `¬Q` and `¬P`.)
4. Compare the columns of steps 1 and 3: True, False, True, True in both. They agree in every row, so an implication and its contrapositive are equivalent.
5. Column `Q ⇒ P`: False only where Q is True and P is False, which is row 3.
6. Compare the columns of steps 1 and 5: they differ in rows 2 and 3. So an implication and its converse are not equivalent.

Task 4: decide what "necessary" and "sufficient" say for P: "n is divisible by four" and Q: "n is even".

1. `P ⇒ Q` is true (Task 1). So P is sufficient for Q: knowing that n is divisible by four is enough to conclude that n is even.
2. The same implication says that Q is necessary for P: n cannot be divisible by four without being even.
3. `Q ⇒ P` is false (Task 2). So Q is not sufficient for P: knowing that n is even is not enough.
4. Check with n = 6: it has the necessary property (even) and still fails to be divisible by four.

**Picture.**

![Thirteen integers from zero to twelve on a horizontal axis. A top row of squares is filled at 0, 4, 8, 12, the multiples of four. A bottom row of circles is filled at every even number. Arrows point down from each filled square to the filled circle below it. A label marks 6, where the circle is filled and the square is hollow.](../../figures/009_implication_divisible_by_four.png)

Look first at the top row. The horizontal axis is the integer n from 0 to 12. A filled square means "n is divisible by four" is true for that n. A filled circle in the bottom row means "n is even" is true. Follow each black arrow down from a filled square: it always ends on a filled circle. That is the implication `P ⇒ Q`: no column has a filled square above a hollow circle. Now read upward from the filled circles: at 2, 6 and 10 the circle is filled and the square above is hollow. Those columns are counterexamples to the converse, and 6 is labelled. Columns with a hollow square (such as 1, 2 and 3) have no arrow: the hypothesis is false there, and the implication makes no demand. Conclude: `P ⇒ Q` says that the set of n where P holds is a subset of the set of n where Q holds: `{0, 4, 8, 12} ⊆ {0, 2, 4, 6, 8, 10, 12}`. The converse would need the subset relation in the other direction.

**In Python, line by line.** Plain Python. Python has no operator for `⇒`, so we define a function for it.

<!-- run:009-13 -->
```python
from itertools import product

def implies(p, q):
    return (not p) or q

print("P      Q      P => Q")
for P, Q in product([True, False], repeat=2):
    print(f"{str(P):6} {str(Q):6} {implies(P, Q)}")

domain = range(-12, 13)

def div4(n):
    return n % 4 == 0

def even(n):
    return n % 2 == 0

print("original       (div4 => even):        ", all(implies(div4(n), even(n)) for n in domain))
print("contrapositive (not even => not div4):", all(implies(not even(n), not div4(n)) for n in domain))
print("converse       (even => div4):        ", all(implies(even(n), div4(n)) for n in domain))
print("inverse        (not div4 => not even):", all(implies(not div4(n), not even(n)) for n in domain))
print("counterexamples to the converse:", [n for n in domain if even(n) and not div4(n)])
print("counterexamples to the inverse: ", [n for n in domain if (not div4(n)) and even(n)])
print("witness m = 2k for n = 4k:", [(n, n // 4, 2 * (n // 4), 2 * (2 * (n // 4)) == n) for n in [-8, 0, 12]])
```
<!-- out:009-13 -->
```text
P      Q      P => Q
True   True   True
True   False  False
False  True   True
False  False  True
original       (div4 => even):         True
contrapositive (not even => not div4): True
converse       (even => div4):         False
inverse        (not div4 => not even): False
counterexamples to the converse: [-10, -6, -2, 2, 6, 10]
counterexamples to the inverse:  [-10, -6, -2, 2, 6, 10]
witness m = 2k for n = 4k: [(-8, -2, -4, True), (0, 0, 0, True), (12, 3, 6, True)]
```

- `def implies(p, q): return (not p) or q` defines the implication. Check it against the definition: `(not p) or q` is `False` only when `not p` is `False` and `q` is `False`, which is when `p` is `True` and `q` is `False`. That is the single False row.
- The first loop prints the four-row table of `implies`. It matches the table of Task 3.
- `domain = range(-12, 13)` is the integers from -12 to 12. Negative integers are included on purpose: the claim is about every integer.
- `def div4(n): return n % 4 == 0` defines the predicate "n is divisible by four". The operator `%` gives the remainder of a division: `12 % 4` is 0 and `6 % 4` is 2. `n % 4 == 0` asks whether the remainder is zero. `def even(n)` does the same with 2.
- `all(implies(div4(n), even(n)) for n in domain)` evaluates the implication for each of the 25 integers and reports whether it held every time. It prints `True`.
- The next three lines do the same for the contrapositive (`True`), the converse (`False`) and the inverse (`False`).
- `[n for n in domain if even(n) and not div4(n)]` lists the counterexamples to the converse: the n where the hypothesis "even" holds and the conclusion "divisible by four" fails. They are -10, -6, -2, 2, 6 and 10.
- The next line lists the counterexamples to the inverse: the n where "not divisible by four" holds and "not even" fails. It is the same list. This is not an accident: the inverse is the contrapositive of the converse, so the two are equivalent and fail at the same places.
- The last line shows the witness from the proof for three values of n. Each entry is `(n, k, m, check)` with `k = n // 4` and `m = 2 * k`. `//` is **floor division**: it divides and rounds down to the nearest whole number at or below the quotient, and with two integer inputs it returns an integer (the language reference: "floor division of integers results in an integer; the result is that of mathematical division with the 'floor' function applied to the result"; Sources, item 3). Here every `n` is a multiple of 4, so nothing is rounded: `-8 // 4`, `0 // 4` and `12 // 4` are exactly `-2`, `0` and `3`. (Rounding down matters for other inputs: `-5 // 4` is `-2`, not `-1`, and `12.0 // 4` is the float `3.0`.) The check `2 * m == n` is `True` each time.

What this run does and does not establish. The two `True` lines say that the original claim and its contrapositive hold for the 25 integers from -12 to 12. They do not prove the claim for every integer; Task 1 does that. The two `False` lines do settle their questions completely: a single counterexample is enough to refute a "for every" claim, and the run found six.

**Common mistake.** Using an implication backwards: from "P implies Q" and "Q is true", concluding "P is true". This is the converse error.

<!-- run:009-14 -->
```python
from itertools import product

def implies(p, q):
    return (not p) or q

print("P      Q      P=>Q   Q=>P   notQ=>notP  notP=>notQ")
for P, Q in product([True, False], repeat=2):
    print(f"{str(P):6} {str(Q):6} {str(implies(P, Q)):6} {str(implies(Q, P)):6} "
          f"{str(implies(not Q, not P)):11} {implies(not P, not Q)}")

n = 6
print("n = 6: even:", n % 2 == 0, "  divisible by 4:", n % 4 == 0)
print("'even => divisible by 4' at n = 6:", implies(n % 2 == 0, n % 4 == 0))
print("'divisible by 4 => even' at n = 6:", implies(n % 4 == 0, n % 2 == 0), "(hypothesis false, so nothing to violate)")
```
<!-- out:009-14 -->
```text
P      Q      P=>Q   Q=>P   notQ=>notP  notP=>notQ
True   True   True   True   True        True
True   False  False  True   False       True
False  True   True   False  True        False
False  False  True   True   True        True
n = 6: even: True   divisible by 4: False
'even => divisible by 4' at n = 6: False
'divisible by 4 => even' at n = 6: True (hypothesis false, so nothing to violate)
```

- The table has one row per pair of truth values and one column for each of the four related implications. Compare column `P=>Q` with column `notQ=>notP`: identical in all four rows (True, False, True, True). Compare column `P=>Q` with column `Q=>P`: different in rows 2 and 3. Compare `Q=>P` with `notP=>notQ`: identical. So the converse and the inverse are equivalent to each other, and neither is equivalent to the original.
- The lines for n = 6 show the error on a number. 6 is even. The true implication "divisible by four implies even" gives no permission to conclude that 6 is divisible by four, and the converse evaluated at 6 is `False`.
- The last line shows vacuous truth: at n = 6 the hypothesis "divisible by four" is false, so the original implication is `True` there. It was not tested, so it was not broken.

How to notice the mistake: before you use an implication, say aloud which statement is the hypothesis and which is the conclusion, and check that what you know is the hypothesis. The repair: if you need the other direction, state the converse as a separate claim and prove it or find a counterexample.

**Why a researcher cares.** Reversing or negating an implication can mislead an experiment's reader. [Chapter 42, section 42.4](../../../tutorial/42_evaluation.md) names one case as the misconception that the section replaces: "No exact overlap means clean training data." The chapter's detector supports a claim of the form "if a test item's word groups appear in the training corpus, the item may have been seen in training". Let P mean "an exact word group matches" and Q mean "the item may have been seen in training". The inverse `¬P ⇒ ¬Q` would say "if no word group matches, the item could not have been seen in training". That does not follow from `P ⇒ Q`. Keep Q fixed when negating it: "not possible that it was seen" differs from "it was not seen". The separate claim "no match means the item was not seen" is also unsupported: a paraphrased or translated copy can evade exact matching. The converse error appears when a check passes: "if the code is correct, the test passes" does not give "the test passes, so the code is correct". A researcher who mixes up a necessary condition with a sufficient one can report a clean benchmark that is not clean.

## Quantifiers give a claim its scope

`∀x ∈ D, P(x)` means “for every x in D, P of x holds.” `∃x ∈ D, P(x)` means “there exists an x in D for which P of x holds.” The existential claim needs at least one **witness**, a particular satisfying input. The universal claim must cover all allowed inputs.

Over the real numbers, `∀x, x² ≥ 0` is true. The claim `∀x, x² > 0` is false at x equal to zero. The claim `∃x, x² = 4` is true, witnessed by two or negative two. It does not say the witness is unique.

Negations switch quantifiers and negate the condition:

```text
not (for every x in D, P(x))  means  there exists x in D with not P(x).
not (there exists x in D, P(x))  means  for every x in D, not P(x).
```

Order matters. “For every real x there exists real y with y > x” is true: choose `y = x + 1` after seeing x. “There exists real y such that for every real x, y > x” is false: choosing `x = y + 1` defeats any fixed y. Track which choices may depend on earlier choices.

Over an empty domain, a universal claim has no counterexample and is true; an existential claim has no witness and is false. That convention will also explain `all([])` and `any([])` in Python.

### Step by step: "for every", "there exists", their negations and their order

**Say it aloud.**

- `∀x ∈ D, P(x)`. Symbol by symbol: "for all x in D, P of x." By meaning: "every member of D passes the test P; there is no exception."
- `∃x ∈ D, P(x)`. Symbol by symbol: "there exists x in D such that P of x." By meaning: "at least one member of D passes the test P."
- `∀x ∈ ℝ, x² ≥ 0`. "For every real x, x squared is greater than or equal to zero." By meaning: "no real number has a negative square."
- `¬(∀x ∈ D, P(x))` is `∃x ∈ D, ¬P(x)`. "Not every x passes" is the same as "some x fails."
- `¬(∃x ∈ D, P(x))` is `∀x ∈ D, ¬P(x)`. "No x passes" is the same as "every x fails."
- `∀x ∈ ℝ, ∃y ∈ ℝ, y > x`. "For every real x there exists a real y such that y is greater than x." By meaning: "whatever number you name, a larger one exists."
- How NOT to say it: do not read `∃x` as "there is exactly one x". It says "at least one". Do not read `∀` as "for most" or "typically". Do not say "for any x" when the sentence is negated or is a question: "is it true for any x?" can mean "for some x" or "for every x". Say "for every" or "for some" and the meaning is fixed.

**How to think about it.**

1. *What kind of object is this?* A quantified claim is a statement: it is true or false. The predicate `P(x)` inside it is not a statement until the quantifier says which x are meant.
2. *What are the three parts?* The quantifier (`∀` or `∃`), the domain D, and the predicate P. Change any one and you have a different claim. Always find the domain first.
3. *What do I have to do to settle it?* The table below gives the four jobs.

   | Claim | To show it is true | To show it is false |
   | --- | --- | --- |
   | `∀x ∈ D, P(x)` | an argument that covers every x in D | one x in D where P fails (a counterexample) |
   | `∃x ∈ D, P(x)` | one x in D where P holds (a witness) | an argument that P fails for every x in D |

   One example settles two of the four jobs. The other two need an argument about the whole domain.
4. *What is fixed and what varies?* The variable x under a quantifier is a placeholder. `∀x ∈ D, P(x)` and `∀t ∈ D, P(t)` are the same claim.
5. *What is the smallest example?* The empty domain: `∀` is true (there is no counterexample) and `∃` is false (there is no witness).
6. *What is it NOT saying?* `∃x, x² = 4` does not say which x, and does not say that there is only one. `∀x ∈ ℝ, x² ≥ 0` says nothing about any object outside ℝ.

**By hand, every step.** Five tasks. Tasks 1 to 3 use the small domain `D = {-2, -1, 0, 1, 2}` so that every member can be checked. Tasks 4 and 5 are about all real numbers, where checking every member is impossible and an argument is needed.

Task 1: decide `∀x ∈ D, x² ≥ 0` and `∀x ∈ D, x² > 0`.

1. Square each member of D: `(-2)² = 4`, `(-1)² = 1`, `0² = 0`, `1² = 1`, `2² = 4`. (Definition of a square; a negative number times a negative number is positive.)
2. Test `≥ 0` on each square: `4 ≥ 0` true, `1 ≥ 0` true, `0 ≥ 0` true, `1 ≥ 0` true, `4 ≥ 0` true.
3. All five are true, and D has no other member. So `∀x ∈ D, x² ≥ 0` is true.
4. Test `> 0` on each square: `4 > 0` true, `1 > 0` true, `0 > 0` false.
5. Stop: one failure is enough. `∀x ∈ D, x² > 0` is false, and x = 0 is the counterexample.

Task 2: decide `∃x ∈ D, x² = 4`.

1. Use the squares from Task 1: 4, 1, 0, 1, 4.
2. The first one equals 4. So x = -2 is a witness, and the claim is true. One witness is enough.
3. For information: x = 2 is a second witness. The claim did not ask for all witnesses and did not say that there is one only.

Task 3: negate "for every x in D, x² > 0", and check that the negation has the opposite truth value.

1. The claim has the form `∀x ∈ D, P(x)` with `P(x): x² > 0`.
2. Its negation is `∃x ∈ D, ¬P(x)`. (Rule: negation turns "for every" into "there exists" and negates the predicate.)
3. `¬(x² > 0)` is `x² ≤ 0`. (The negation of `>` is `≤`.)
4. The negation is "there exists x in D with x² ≤ 0".
5. Truth value of the negation: x = 0 gives `0² = 0 ≤ 0`, true. So x = 0 is a witness and the negation is true.
6. Check: the original claim was false (Task 1, step 5), and its negation is true. A statement and its negation must have opposite truth values, and they do. The counterexample to the "for every" claim and the witness of the "there exists" claim are the same number, 0.

Task 4: prove `∀x ∈ ℝ, ∃y ∈ ℝ, y > x`.

*What is to be shown:* for each real x, some real y is greater than x. *What may be assumed:* x is a real number, and nothing else about it. *Who chooses what:* x is given to us first. Then we choose y, and our choice may use x.

1. Let x be an arbitrary real number. (We must handle every x, so we assume nothing about x beyond "real".)
2. Choose `y = x + 1`. (Our choice of witness. It depends on x, which is allowed, because the `∃y` comes after the `∀x`.)
3. y is a real number. (The sum of two real numbers is real. The claim asks for y in ℝ, so this must be said.)
4. `1 > 0`. (Known fact about numbers.)
5. `x + 1 > x + 0`. (Add x to both sides of step 4; adding the same number to both sides keeps the direction of an inequality, lesson 007.)
6. `x + 1 > x`. (`x + 0 = x`.)
7. `y > x`. (Substitute `y = x + 1` from step 2.)
8. x was arbitrary, so the claim holds for every real x.

Task 5: prove that `∃y ∈ ℝ, ∀x ∈ ℝ, y > x` is false. We prove its negation.

1. Write the negation. `¬(∃y, ∀x, y > x)` is `∀y, ¬(∀x, y > x)`. (Negation turns `∃` into `∀`.)
2. `¬(∀x, y > x)` is `∃x, ¬(y > x)`. (Negation turns `∀` into `∃`.)
3. `¬(y > x)` is `y ≤ x`. (The negation of `>` is `≤`.)
4. So the negation is `∀y ∈ ℝ, ∃x ∈ ℝ, y ≤ x`: "for every real y there is a real x that is at least y". We prove this.
5. Let y be an arbitrary real number.
6. Choose `x = y + 1`. (Allowed: x is chosen after y.) x is real.
7. `y ≤ y + 1`, because `0 ≤ 1` and adding y to both sides keeps the direction. So `y ≤ x`.
8. y was arbitrary, so the negation is true, and the original claim is false.

Compare Tasks 4 and 5. The predicate `y > x` and the domain ℝ are the same. Only the order of the two quantifiers differs, and the truth value changes. In `∀x ∃y`, the y may be different for each x. In `∃y ∀x`, one single y must work for all x at once.

**Picture.**

![Two panels with x on the horizontal axis and y on the vertical axis. A dashed diagonal line y equals x has the region above it hatched. In the left panel a solid line y equals x plus one lies entirely inside the hatched region. In the right panel a horizontal line at y equals two leaves the hatched region at x equals two, and a cross marks the point where x equals three.](../../figures/009_quantifier_order.png)

Look first at the dashed diagonal: it is the line `y = x`. The horizontal axis is x and the vertical axis is y. The hatched region above the diagonal is where the predicate `y > x` is true. In the left panel the green line is the reply `y = x + 1`: for each x, the point `(x, x + 1)` is inside the hatched region. Four such points are marked. The reply was allowed to move with x, so it stays above the diagonal for ever. In the right panel the orange horizontal line is one fixed choice, `y = 2`, made before x is known. Follow it to the right: it crosses the diagonal at x = 2, and at x = 3 (the cross) it is below the diagonal, where `2 > 3` is false. Any other horizontal line fails in the same way further right or further left. Conclude: `∀x ∃y` lets the answer depend on the question; `∃y ∀x` demands one answer for every question.

**In Python, line by line.** Plain Python. `all` is "for every" and `any` is "there exists", over a finite domain.

<!-- run:009-15 -->
```python
D = [-2, -1, 0, 1, 2]

truth_values = [x**2 >= 0 for x in D]
print("x**2 >= 0 for each x:", truth_values)
print("for every x in D, x**2 >= 0:", all(truth_values))

strict = [x**2 > 0 for x in D]
print("x**2 > 0 for each x: ", strict)
print("for every x in D, x**2 > 0:", all(strict))
print("counterexamples:", [x for x in D if not x**2 > 0])

print("there exists x in D with x**2 == 4:", any(x**2 == 4 for x in D))
print("witnesses:", [x for x in D if x**2 == 4])

lhs = not all(x**2 > 0 for x in D)
rhs = any(not x**2 > 0 for x in D)
print("not (for every x, P(x)):", lhs, "  there exists x with not P(x):", rhs)
lhs = not any(x**2 == 5 for x in D)
rhs = all(not x**2 == 5 for x in D)
print("not (there exists x, x**2 == 5):", lhs, "  for every x, x**2 != 5:", rhs)
```
<!-- out:009-15 -->
```text
x**2 >= 0 for each x: [True, True, True, True, True]
for every x in D, x**2 >= 0: True
x**2 > 0 for each x:  [True, True, False, True, True]
for every x in D, x**2 > 0: False
counterexamples: [0]
there exists x in D with x**2 == 4: True
witnesses: [-2, 2]
not (for every x, P(x)): True   there exists x with not P(x): True
not (there exists x, x**2 == 5): True   for every x, x**2 != 5: True
```

- `D = [-2, -1, 0, 1, 2]` is the finite domain, written as a list.
- `truth_values = [x**2 >= 0 for x in D]` evaluates the predicate for each member and keeps the five answers in a list. `x**2` is x squared. Printing the list shows the by-hand work of Task 1, step 2.
- `all(truth_values)` is `True` because every entry is `True`. Say: "all of the truth values."
- `strict` holds the answers for `x**2 > 0`. Its third entry is `False`, so `all(strict)` is `False`.
- `[x for x in D if not x**2 > 0]` lists the counterexamples: the members where the predicate fails. The list is `[0]`. In Python `not x**2 > 0` means `not (x**2 > 0)`, because `not` applies after the comparison.
- `any(x**2 == 4 for x in D)` asks whether at least one member passes. It is `True`. The next line lists the witnesses, -2 and 2.
- `lhs = not all(x**2 > 0 for x in D)` is the negation of the "for every" claim. `rhs = any(not x**2 > 0 for x in D)` is "there exists x with not P(x)". Both are `True`: the negation rule, checked on this domain.
- The last three lines do the same for an existential claim: "there exists x in D with x² = 5" is false, so its negation is true, and "for every x in D, x² ≠ 5" is true as well.

The second snippet is about the order of quantifiers and about the empty domain.

<!-- run:009-16 -->
```python
D = [0, 1, 2, 3, 4]

for x in D:
    partners = [y for y in D if x + y == 4]
    print("x =", x, "  y values in D with x + y == 4:", partners)
print("for every x there exists y, x + y == 4:", all(any(x + y == 4 for y in D) for x in D))

for y in D:
    print("y =", y, "  works for every x?", all(x + y == 4 for x in D))
print("there exists y, for every x, x + y == 4:", any(all(x + y == 4 for x in D) for y in D))

print("on this finite D, for every x there exists y > x:", all(any(y > x for y in D) for x in D))
print("the x with no larger y in D:", [x for x in D if not any(y > x for y in D)])

print("all([]):", all([]), "  any([]):", any([]))
empty = []
print("every x in the empty list is negative:", all(x < 0 for x in empty))
print("every x in the empty list is positive:", all(x > 0 for x in empty))
print("some x in the empty list is positive: ", any(x > 0 for x in empty))
```
<!-- out:009-16 -->
```text
x = 0   y values in D with x + y == 4: [4]
x = 1   y values in D with x + y == 4: [3]
x = 2   y values in D with x + y == 4: [2]
x = 3   y values in D with x + y == 4: [1]
x = 4   y values in D with x + y == 4: [0]
for every x there exists y, x + y == 4: True
y = 0   works for every x? False
y = 1   works for every x? False
y = 2   works for every x? False
y = 3   works for every x? False
y = 4   works for every x? False
there exists y, for every x, x + y == 4: False
on this finite D, for every x there exists y > x: False
the x with no larger y in D: [4]
all([]): True   any([]): False
every x in the empty list is negative: True
every x in the empty list is positive: True
some x in the empty list is positive:  False
```

- `D = [0, 1, 2, 3, 4]` is a new finite domain. The predicate is `x + y == 4`.
- The first loop takes each x and lists the partners y in D with `x + y == 4`. Each x has exactly one partner, and the partner changes with x: 4, 3, 2, 1, 0.
- `all(any(x + y == 4 for y in D) for x in D)` is the nested claim `∀x ∃y`. Read it from the outside in: "for every x in D, there is some y in D with x plus y equal to four." (The word `any` in the code is Python's name for "there exists"; in the spoken sentence say "some", because "any" is the ambiguous word warned against above.) The inner `any` runs once for each x. It prints `True`.
- The second loop takes each y and asks whether that one y works for every x. None does.
- `any(all(x + y == 4 for x in D) for y in D)` is `∃y ∀x`. The words `any` and `all` have changed places, and the answer is `False`.
- The next two lines apply the predicate `y > x` on this finite D. Here `∀x ∃y, y > x` is `False`, and the x with no larger y is 4, the largest member of D.
- `all([])` is `True` and `any([])` is `False`: the empty domain.
- The last three lines show what that means. Over an empty list, "every x is negative" and "every x is positive" are both `True`, and "some x is positive" is `False`. No member exists to break a "for every" claim, and no member exists to witness a "there exists" claim.

**Common mistake.** Testing a claim about all real numbers on a finite list, and reading the result as a result about the real numbers. The run above shows that the finite list can change the answer: over ℝ, "for every x there exists y greater than x" is true (Task 4), but over the list `[0, 1, 2, 3, 4]` the same sentence is `False`, because the list has a largest member. The domain is part of the claim. A finite test answers the question for the finite domain, which may be a different question. How to notice: write the domain in every quantified sentence, and compare the domain of the claim with the domain of the test. The repair: say what the test covers ("for the integers 0 to 4…"), and give an argument for the real domain.

A second mistake belongs here: swapping the order of quantifiers when translating a sentence. "Every example has a label" is `∀ example ∃ label`. "There is a label that every example has" is `∃ label ∀ example`. The first is a normal dataset. The second is a dataset in which every example has the same label.

**Why a researcher cares.** Input validation in a training pipeline is a quantified claim, and the code is its negation. The claim "every token id is in the valid range" is `∀t, 0 ≤ t < V`. Its negation is `∃t, ¬(0 ≤ t < V)`: "some token id is outside the range". [code/transformer_lbl/part0.py line 854](../../../code/transformer_lbl/part0.py) writes that negation directly: `if any(not 0 <= t < cfg.src_vocab for t in src_ids + tgt_ids):` and then reports a failure. The programmer used the rule of this section: to detect that a "for every" claim is false, search for one counterexample with `any`. The empty-domain convention matters in the same code: `all` over an empty batch is `True`, so a pipeline that produced zero examples passes every "all examples are valid" check. A researcher who does not also check that the batch is nonempty can report that a validation step passed when it examined nothing. Quantifier order matters in the statement of results: "for every task there is a setting of the learning rate that works" is a much weaker result than "there is one setting of the learning rate that works for every task", and papers are misread when the two are confused.

## Python experiment

Python supports finite sets of suitable values, including the integers used here. Curly braces with elements create a set; the empty set is `set()`, because `{}` creates a dictionary. `in` tests membership. On sets, `<=` tests subset containment, `|` union, `&` intersection, and `-` difference. `sorted` returns a list in increasing order so the displayed result does not depend on set order.

Predict each output before running. Explain one result aloud afterward, then change an input to a boundary case and predict again.

```python
A = {1, 2, 4}
B = {2, 3, 4}
print(2 in A)
print({1, 2} <= A)
print(sorted(A | B))
print(sorted(A & B))
print(sorted(A - B))
print(len(A | B))
```

Expect `True`, `True`, `[1, 2, 3, 4]`, `[2, 4]`, `[1]`, and `4`, each on its own line. `len` counts members. Brackets in this output denote Python lists, not mathematical intervals. Python cannot enumerate the entire real line in a finite set. It also has restrictions on set elements that abstract mathematics does not impose; the Python sequence will teach those restrictions. See the [official set documentation](https://docs.python.org/3.14/library/stdtypes.html#set-types-set-frozenset).

This second block checks a finite domain. `all` requires every supplied truth value to be true; `any` requires at least one. A list here is simply a written sequence of Boolean values.

Predict each output before running. Explain one result aloud afterward, then change an input to a boundary case and predict again.

```python
print(all([0**2 >= 0, 1**2 >= 0, (-1)**2 >= 0]))
print(all([0**2 > 0, 1**2 > 0, (-1)**2 > 0]))
print(any([0**2 == 4, 2**2 == 4, (-2)**2 == 4]))
print(all([]))
print(any([]))
```

Expect `True`, `False`, `True`, `True`, `False`. Testing three numbers does not prove a claim about all real numbers. It can refute a universal claim if one tested input is a valid counterexample.

### Step by step: the two programs of this section, one line at a time

The section above has two programs. Here each is run again in the checked format, with a few lines added that print what kind of value each expression produces.

**Say it aloud.** How to read each Python form in these programs:

- `2 in A`: "two in A". Mathematics: `2 ∈ A`.
- `{1, 2} <= A`: "the set one, two is a subset of A". Mathematics: `{1, 2} ⊆ A`. On numbers the same symbol reads "less than or equal to"; on sets it reads "is a subset of". The kind of value on each side decides.
- `A | B`: "A union B". `A & B`: "A intersect B". `A - B`: "A minus B".
- `sorted(A | B)`: "the sorted list of A union B".
- `len(A | B)`: "the length of A union B", which is the cardinality `|A ∪ B|`.
- `all([...])`: "all of these are true". `any([...])`: "at least one of these is true".
- How NOT to say it: do not read the printed `[1, 2, 3, 4]` as "the interval from one to four". Square brackets in Python output are a list. Do not read `A | B` as "A or B" when you explain the result to someone; say "union", so that the listener knows the result is a set and not a truth value.

**How to think about it.** For each line ask: *What kind of value does this expression produce?* There are four kinds in the first program: a Boolean (`2 in A`, `{1, 2} <= A`), a set (`A | B`), a list (`sorted(...)`), and an integer (`len(...)`). Predicting the kind before predicting the value catches most wrong predictions. Then ask: *Which mathematical sentence is this line?* and say that sentence.

**In Python, line by line.** The first program, with three extra lines after the marker line.

<!-- run:009-17 -->
```python
A = {1, 2, 4}
B = {2, 3, 4}
print(2 in A)
print({1, 2} <= A)
print(sorted(A | B))
print(sorted(A & B))
print(sorted(A - B))
print(len(A | B))
print("--- extra lines, added by the step-by-step layer ---")
print(type(A | B).__name__, type(sorted(A | B)).__name__)
print(type({}).__name__, type(set()).__name__, type({0}).__name__)
print(3 in A, {1, 3} <= A, sorted(B - A), len(A & B))
```
<!-- out:009-17 -->
```text
True
True
[1, 2, 3, 4]
[2, 4]
[1]
4
--- extra lines, added by the step-by-step layer ---
set list
dict set set
False False [3] 2
```

- `A = {1, 2, 4}` and `B = {2, 3, 4}` bind the two sets of the lesson.
- `print(2 in A)` prints `True`: `2 ∈ A`. A Boolean.
- `print({1, 2} <= A)` prints `True`: `{1, 2} ⊆ A`. A Boolean.
- `print(sorted(A | B))` prints `[1, 2, 3, 4]`. `A | B` is a set; `sorted` turns it into a list in increasing order. The members are those of `A ∪ B`.
- `print(sorted(A & B))` prints `[2, 4]`: the members of `A ∩ B`.
- `print(sorted(A - B))` prints `[1]`: the members of `A \ B`. A list with one entry.
- `print(len(A | B))` prints `4`: `|A ∪ B|`. An integer.
- The line with dashes prints a marker so that you can see where the original program ends.
- `type(A | B).__name__` is the name of the kind of value: `set`. `type(sorted(A | B)).__name__` is `list`. `type(x)` gives the type of a value, and `.__name__` gives the type's name as text. This line confirms the claim "the operator returns a set and `sorted` returns a list".
- `type({}).__name__` is `dict`. Empty braces do not make an empty set in Python; they make an empty dictionary, a different container that a later lesson teaches. `type(set()).__name__` is `set`, and `type({0}).__name__` is `set`. Braces with at least one member make a set. Empty braces do not.
- The last line is the boundary practice that the section asks for: `3 in A` is `False`, `{1, 3} <= A` is `False`, `sorted(B - A)` is `[3]` (the sorted list of the set `B - A = {3}`, the other direction of the difference), and `len(A & B)` is `2`.

The second program, with its intermediate values printed.

<!-- run:009-18 -->
```python
values = [0, 1, -1]
squares = [x**2 for x in values]
print("squares:", squares)
print("each square >= 0:", [s >= 0 for s in squares], "-> all:", all([s >= 0 for s in squares]))
print("each square > 0: ", [s > 0 for s in squares], "-> all:", all([s > 0 for s in squares]))
tests = [0**2 == 4, 2**2 == 4, (-2)**2 == 4]
print("tests for == 4:  ", tests, "-> any:", any(tests))
print("all([]):", all([]), "  any([]):", any([]))
print("-2**2 =", -2**2, "  (-2)**2 =", (-2)**2)
```
<!-- out:009-18 -->
```text
squares: [0, 1, 1]
each square >= 0: [True, True, True] -> all: True
each square > 0:  [False, True, True] -> all: False
tests for == 4:   [False, True, True] -> any: True
all([]): True   any([]): False
-2**2 = -4   (-2)**2 = 4
```

- `values = [0, 1, -1]` is the list of the three test inputs of the original program.
- `squares = [x**2 for x in values]` is the list of their squares: `[0, 1, 1]`.
- `[s >= 0 for s in squares]` is the list of three answers to "is this square at least zero?". All three are `True`, so `all` of them is `True`. This is the first line of the original program with the inner list made visible.
- `[s > 0 for s in squares]` has `False` in its first position, because `0 > 0` is false. So `all` is `False`. The input 0 is the counterexample to "every square is positive".
- `tests = [0**2 == 4, 2**2 == 4, (-2)**2 == 4]` is the list `[False, True, True]`. `any(tests)` is `True`, because at least one entry is `True`. Two witnesses are present, 2 and -2.
- `all([])` is `True` and `any([])` is `False`: the empty-domain convention.
- The last line explains why the original program writes `(-2)**2` with parentheses. In Python, as in written mathematics, the power is applied before the minus sign: `-2**2` is `-(2**2)`, which is `-4`. With parentheses, `(-2)**2` is `4`. Lesson 003 taught this order of operations.

**Common mistake.** Three mistakes are specific to this section, and the two runs above show each one.

1. Writing `{}` for the empty set. The run shows `type({}).__name__` is `dict`. Code that then calls a set method on that value fails, and code that only tests membership works by accident. The repair: write `set()`.
2. Relying on the order in which Python prints a set. A set has no order. For the integer sets here, `sorted(...)` displays the members in increasing order on every run. Other kinds of members need a common ordering, or a display rule you define for them. The earlier `nested = {frozenset({2}), 1}` example is a valid set, but sorting it raises `TypeError`, as snippet `009-04` shows.
3. Writing `-2**2` for "negative two, squared". The run shows `-4`. The repair: `(-2)**2`.

**Why a researcher cares.** The sentence at the end of the section above is a rule of research method: "Testing three numbers does not prove a claim about all real numbers. It can refute a universal claim if one tested input is a valid counterexample." A passing test suite and a benchmark score are both finite tests. They can refute the claim "this code is correct on every input" or "this model answers every question of this kind". They cannot prove it. [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md) starts from that difference: the evaluation items are a finite sample, and the question is about a larger population of future requests. A score describes the sample. Anything said beyond the sample needs a separate argument.

## Mental model

Think of a set as a membership rule and logic as the rules for combining and scoping those membership decisions. An interval is a compact rule over the real line. A quantifier tells you whether to find a witness or cover the whole domain. The “bag of objects” picture fails when it suggests order, multiplicity, or an ability to list infinitely many real inputs.

## Speaking the language

Read `x ∈ A` as “x is an element of A”; `A ⊆ B` as “A is a subset of B”; `A ∩ B` as “A intersect B.” Read `[0, 1)` as “the interval from zero inclusive to one exclusive.” Read `∀x ∈ ℝ, x² ≥ 0` as “for every real x, x squared is nonnegative.” An implication is a conditional assertion, not a claim of causation. “If and only if” requires both directions.

## Translation practice

“An integer x belongs to both A and B” becomes `x ∈ A ∩ B`, and Python `(x in A) and (x in B)` for these finite sets. “A real score is at least zero and less than one” becomes `x ∈ [0, 1)` and Python `0 <= x < 1`. Repair “we tested some inputs, so every input works”: a finite test supports the tested cases; a universal theorem needs reasoning covering its entire domain.

## Exercises

1. Let `A = {0, 2, 3}` and `B = {2, 4}`. Find their union, intersection, and both directed differences. Check the union-count identity.
2. With universe `U = {0, 1, 2, 3, 4}`, find the complement of A from question 1.
3. Translate `-2 < x ≤ 4` into interval notation. Does it include 3.5? Does the same inequality over integers include 3.5?
4. Give real interval notation for `x < 0 or x ≥ 3`.
5. Negate “every record has a nonempty ID.” Negate “there exists a record with a negative time.”
6. For integers, refute the converse of “if n is divisible by six, then n is divisible by three.” State its contrapositive.
7. Decide whether `{}` and `{0}` are equal mathematical sets. How do you create an empty set in Python?
8. Over real x, classify `∀x, x² = 1` and `∃x, x² = 1`, giving a counterexample or witness as appropriate.
9. Read `A ⊆ B` aloud and give its quantified meaning. For `A = {1}` and `B = {1, 2}`, translate it into Python. Repair “A is an element of B” if the intended claim is containment.

## Worked solutions

1. Union `{0, 2, 3, 4}`; intersection `{2}`; `A \ B = {0, 3}`; `B \ A = {4}`. Cardinalities give `3 + 2 - 1 = 4`.
2. `U \ A = {1, 4}`. The answer uses the specified universe.
3. `(-2, 4]` includes 3.5 over the reals. An integer domain excludes 3.5 because it is not an integer, independently of the inequality.
4. `(-∞, 0) ∪ [3, ∞)`. Zero is excluded and three included.
5. “There exists a record without a nonempty ID,” for example a missing or empty ID. “Every record has a nonnegative time.” The second answer assumes the time field is a real number; a missing or nonnumeric field needs its own validation rule.
6. Three is divisible by three but not six. Contrapositive: if n is not divisible by three, then n is not divisible by six.
7. No: the first has zero members, the second has one. Python empty set is `set()`; Python `{}` is a dictionary.
8. Universal claim false at zero. Existential claim true with witness one, also negative one.
9. “A is a subset of B”: for every x in A, x belongs to B. Python `A <= B` is `True` for the given sets. Containment is `A ⊆ B`, not membership `A ∈ B`.

## Checkpoint

Describe the real domain of `1/(x - 2)` as both an exclusion and a union of intervals. Negate the claim “for every allowed input, the output is positive.” The domain is `ℝ \ {2} = (-∞, 2) ∪ (2, ∞)`. Its negation is “there exists an allowed input whose output is not positive.” Zero is allowed and produces `-1/2`, witnessing that negation. Explain why excluding two matters before speaking about any output.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a sentence contains a set, an interval or a logical claim.

1. **What kind of object is each symbol?** A member, a set, a number (such as a cardinality), a predicate (needs an input), or a statement (true or false).
2. **What is the domain or universe?** Integers or reals? Which records? "Complement" and "for every" have no meaning until this is answered.
3. **Is it membership or containment?** One object on the left (`∈`) or a set on the left (`⊆`)?
4. **Where are the boundaries, and are they included?** Test each endpoint before any interior point.
5. **Which connective is hidden in the words?** "Both" and "but" are "and". "Either" and "at least one" are "or". "Neither" is "not … and not …". "Unless" and "only if" hide an implication: write it as "if P then Q" and name P and Q. "P only if Q" is `P ⇒ Q`: P cannot hold without Q, so the clause after "only if" is the conclusion. For an integer n, "n is divisible by four only if n is even" means divisible by four ⇒ even, proved earlier by `n = 4k = 2(2k)`. "P unless Q" is `¬Q ⇒ P`: if Q is false, P is true. "n is not divisible by four unless n is even" means not even ⇒ not divisible by four, the contrapositive of that proof. Do not turn "P only if Q" into "if Q then P"; that is the converse.
6. **Which direction does the implication go?** Name the hypothesis and the conclusion. Do you know the hypothesis, or only the conclusion?
7. **Which quantifier, and in which order?** "For every" needs an argument or a full check of a finite domain. "There exists" needs one witness. With two quantifiers, ask who chooses first.
8. **What is the negation?** Write it. A claim that you cannot negate is a claim that you do not yet understand. Then ask what one observation would make the claim false.
9. **Is the domain empty?** If it is empty, "for every" is true because there is no counterexample, and the check examines no members. If it is nonempty, the claim is true only when every member satisfies the predicate. Possible emptiness does not decide which case you have: `all(x > 0 for x in [])` is `True`, while `all(x > 0 for x in [-1])` is `False`. Check the actual domain.
10. **What did my test cover?** A finite list of cases. State it as a list of cases, and say what argument, if any, covers the rest.

### Where this lives in real systems

These pointers record checks made on 2026-12-08. The token-id validation pointer was rechecked on 2026-12-09.

- **A vocabulary is a set with a fixed order added.** [code/03_train_tiny_gpt.py line 99](../../../code/03_train_tiny_gpt.py): `chars = sorted(set(text))`. [Chapter 19, Step 8](../../../tutorial/19_build_a_modern_gpt.md) gives the two counts for the same text: 39,652 characters and 104 distinct symbols.
- **Valid token ids are a half-open range, and validation is a quantified claim.** [code/transformer_lbl/part0.py line 854](../../../code/transformer_lbl/part0.py): `if any(not 0 <= t < cfg.src_vocab for t in src_ids + tgt_ids):`.
- **An attention mask is a set of allowed positions, combined with "and" and "not".** [code/transformer.py line 262](../../../code/transformer.py): `make_pad_mask(tgt, pad_idx) & make_causal_mask(...)`; line 63: `scores.masked_fill(~mask, ...)`. Explained in [line-by-line lesson 2](../../../tutorial/00_transformer_line_by_line_2_attention_and_masks.md), sections L2.5, L2.10, L2.12 and L2.13.
- **Train and test contamination is a nonempty intersection.** [code/eval/contamination.py lines 21 and 24](../../../code/eval/contamination.py): a union builds the index, and `g & index` finds the shared word groups. Explained in [Chapter 42, section 42.4](../../../tutorial/42_evaluation.md).
- **A score on a finite test set is a statement about that set.** [Chapter 42, section 42.1](../../../tutorial/42_evaluation.md) separates the sampled evaluation items from the population of future requests that the question is about.

### A small investigation

**Question.** The lesson proved `|A ∪ B| = |A| + |B| - |A ∩ B|` for two sets. What is the right formula for three sets?

**Prediction (write yours before reading on).** A natural guess copies the two-set pattern: add the three sizes and subtract the three pairwise overlaps.

```text
guess 1:  |A ∪ B ∪ C| = |A| + |B| + |C| - |A ∩ B| - |A ∩ C| - |B ∩ C|
guess 2:  guess 1, plus |A ∩ B ∩ C|
```

My prediction before running: guess 1 is wrong whenever some object is in all three sets, and guess 2 is right. Reason: an object in all three sets is counted `1 + 1 + 1 = 3` times by the sizes and removed `1 + 1 + 1 = 3` times by the pairwise overlaps, which leaves it counted 0 times.

**Method.** Draw 1,000 random triples of subsets of `{0, 1, …, 11}` with a fixed seed. Each number enters each set with probability one half: inclusion and exclusion have equal chances, like a separate fair coin toss for each candidate. This does not require each set to contain exactly half the universe. For each triple compare both guesses with the true size of the union, computed directly with `len(A | B | C)`.

**Criterion, decided before running.** A guess is refuted if it is wrong on at least one triple. A guess that is right on all 1,000 triples is supported and not yet proved. If guess 1 is wrong, it must be wrong exactly on the triples with a nonempty triple overlap, or my explanation is wrong.

<!-- run:009-19 -->
```python
import random

random.seed(0)
universe = list(range(12))

def random_subset():
    return {x for x in universe if random.random() < 0.5}

def two_term(A, B, C):
    return len(A) + len(B) + len(C) - len(A & B) - len(A & C) - len(B & C)

def three_term(A, B, C):
    return two_term(A, B, C) + len(A & B & C)

trials = 1000
wrong_two = 0
wrong_three = 0
first_failure = None
for _ in range(trials):
    A, B, C = random_subset(), random_subset(), random_subset()
    truth = len(A | B | C)
    if two_term(A, B, C) != truth:
        wrong_two += 1
        if first_failure is None:
            first_failure = (sorted(A), sorted(B), sorted(C))
    if three_term(A, B, C) != truth:
        wrong_three += 1

print("trials:", trials)
print("guess 1 (subtract the three pairwise overlaps) wrong in", wrong_two, "trials")
print("guess 2 (then add back the triple overlap) wrong in", wrong_three, "trials")
A, B, C = (set(s) for s in first_failure)
print("first failure of guess 1: A =", sorted(A), " B =", sorted(B), " C =", sorted(C))
print("  true size of the union:", len(A | B | C), "  guess 1 gives:", two_term(A, B, C),
      "  triple overlap:", sorted(A & B & C))
disjoint_triples = 0
random.seed(0)
for _ in range(trials):
    A, B, C = random_subset(), random_subset(), random_subset()
    if not (A & B & C):
        disjoint_triples += 1
print("trials with an empty triple overlap (where guess 1 is right):", disjoint_triples)
```
<!-- out:009-19 -->
```text
trials: 1000
guess 1 (subtract the three pairwise overlaps) wrong in 792 trials
guess 2 (then add back the triple overlap) wrong in 0 trials
first failure of guess 1: A = [2, 3, 5, 7, 8]  B = [0, 3, 8]  C = [0, 1, 2, 6, 8, 11]
  true size of the union: 9   guess 1 gives: 8   triple overlap: [8]
trials with an empty triple overlap (where guess 1 is right): 208
```

How the program works, in order: `random.seed(0)` fixes the random numbers so that every run gives the same triples. `random_subset()` builds one random subset with a set comprehension. `random.random()` returns a float drawn uniformly from the interval `[0, 1)` (the `random` module's documentation: it "generates a random float uniformly in the half-open range `0.0 <= X < 1.0`"; Sources, item 8). The part `[0, 0.5)` is half of that interval, so `random.random() < 0.5` is true with probability one half: each of the 12 numbers is put into the subset with probability 1/2, independently of the others. In `for _ in range(trials):` the loop variable is named `_`, an ordinary name that by custom marks a value the loop body does not use; the loop simply repeats its body `trials` times. `two_term` and `three_term` are the two guesses. The loop draws 1,000 triples, computes the true size, and counts the triples on which each guess is wrong; it keeps the first triple on which guess 1 fails. After the loop the program draws the same 1,000 triples again (the seed is reset) and counts the triples whose triple overlap is empty.

**Result.** Guess 1 is wrong on 792 of the 1,000 triples. Guess 2 is wrong on none. The first failure is `A = {2, 3, 5, 7, 8}`, `B = {0, 3, 8}`, `C = {0, 1, 2, 6, 8, 11}`: the true union has 9 members, guess 1 gives 8, and the triple overlap is `{8}`, one member, which is the size of the error. The triple overlap is empty in 208 triples, and `792 + 208 = 1000`: guess 1 failed on exactly the triples with a nonempty triple overlap, as the explanation predicted.

**What this does and does not show.** Guess 1 is refuted: one failing triple was enough, and there are 792. Guess 2 is supported by 1,000 cases and is not proved by them. The proof is the counting argument of the section on combining conditions, extended by one case. Take any object x in the union and count how often guess 2 counts it. In exactly one set: `1 - 0 + 0 = 1`. In exactly two sets: `2 - 1 + 0 = 1`. In all three sets: `3 - 3 + 1 = 1`. There are no other cases. So every member of the union is counted once, for any three finite sets. The experiment found the formula and found the error in guess 1. The three-line argument is what makes guess 2 a theorem.

**What would have changed my mind.** A single triple on which guess 2 was wrong would have refuted it. A triple with an empty triple overlap on which guess 1 was wrong would have refuted my explanation of why guess 1 fails.

### Say it in one minute

Speak this from memory, to a colleague or to a recording. Then say it again with your own examples.

"A set is a collection decided by one thing: which objects belong. It has no order and no repeats. 'x in A' is about one object; 'A is a subset of B' is about every member of A. Union is 'in at least one', intersection is 'in both', difference is 'in the first and not in the second', and a complement needs a universe. To count a union, add the sizes and subtract the overlap, because the overlap was counted twice. An interval is a set of real numbers given by its two ends, and the only decision is whether each end is included: a square bracket includes it, a parenthesis does not. A statement is true or false. 'And' needs both, 'or' needs at least one, 'not' flips. Negating 'and' gives 'or', and negating 'less than' gives 'greater than or equal'. 'If P then Q' is false in one case only: P true and Q false. It is equivalent to its contrapositive, 'if not Q then not P', and not to its converse. 'For every' is refuted by one counterexample; 'there exists' is proved by one witness; negation swaps the two. The order of two quantifiers says who chooses first. A finite test can refute a claim about an infinite domain. It cannot prove one."

## More practice, fully worked

Work each problem on paper before reading its solution. The problems go from routine to hard.

### Practice 1 (by-hand calculation)

Let `U = {0, 1, 2, 3, 4, 5, 6}`, `A = {0, 1, 3, 5}` and `B = {1, 2, 3}`. Find `A ∪ B`, `A ∩ B`, `A \ B`, `B \ A`, the complement of A in U, and the complement of `A ∪ B` in U. Check the counting formula.

**Worked solution.**

1. Membership table. For each x in U answer "in A?" and "in B?": 0 (yes, no); 1 (yes, yes); 2 (no, yes); 3 (yes, yes); 4 (no, no); 5 (yes, no); 6 (no, no).
2. Union: at least one yes. Rows 0, 1, 2, 3, 5. `A ∪ B = {0, 1, 2, 3, 5}`.
3. Intersection: both yes. Rows 1 and 3. `A ∩ B = {1, 3}`.
4. `A \ B`: yes then no. Rows 0 and 5. `A \ B = {0, 5}`.
5. `B \ A`: no then yes. Row 2. `B \ A = {2}`.
6. Complement of A: first answer no. Rows 2, 4, 6. `U \ A = {2, 4, 6}`.
7. Complement of the union: both answers no. Rows 4 and 6. `U \ (A ∪ B) = {4, 6}`.
8. Counting formula: `|A| = 4`, `|B| = 3`, `|A ∩ B| = 2`. `4 + 3 = 7`. `7 - 2 = 5`.
9. Check by a different route: count the union of step 2 directly: 0, 1, 2, 3, 5 is five members. The routes agree. A second check: the union (5 members) and its complement (2 members) together must give all of U: `5 + 2 = 7 = |U|`.

### Practice 2 (by-hand calculation with an interval)

Solve `|x - 1| ≤ 2` over the real numbers. Write the solution set as an interval, write its complement in ℝ as a union of intervals, and test both endpoints.

**Worked solution.**

1. `|x - 1|` is the distance of `x - 1` from zero. Split into two cases: `x - 1 ≥ 0` or `x - 1 < 0`.
2. Case `x - 1 ≥ 0`, which is `x ≥ 1` (add 1 to both sides). Here `|x - 1| = x - 1`. The condition is `x - 1 ≤ 2`.
3. Add 1 to both sides: `x ≤ 3`. Combined with the case condition: `1 ≤ x ≤ 3`, the interval `[1, 3]`.
4. Case `x - 1 < 0`, which is `x < 1`. Here `|x - 1| = -(x - 1)`. The condition is `-(x - 1) ≤ 2`.
5. Multiply both sides by -1 and reverse the sign: `x - 1 ≥ -2`.
6. Add 1 to both sides: `x ≥ -1`. Combined with the case condition: `-1 ≤ x < 1`, the interval `[-1, 1)`.
7. Union of the cases: `[-1, 1) ∪ [1, 3] = [-1, 3]`. The first piece holds every number from -1 up to 1 except 1 itself, and the second piece starts with 1 itself, so there is no gap.
8. Complement in ℝ: negate `-1 ≤ x ≤ 3`, which is `(-1 ≤ x) ∧ (x ≤ 3)`. By De Morgan: `x < -1 or x > 3`. As a set: `(-∞, -1) ∪ (3, ∞)`.
9. Endpoint tests. x = -1: `|-1 - 1| = |-2| = 2`, and `2 ≤ 2` is true: included. x = 3: `|3 - 1| = 2`, and `2 ≤ 2` is true: included. Both brackets are square, which agrees.
10. Check by a different route, the distance meaning: `|x - 1|` is the distance between x and 1. "At most 2 from 1" is from `1 - 2 = -1` to `1 + 2 = 3`, ends included.

### Practice 3 (find and repair the error)

A student negates the claim "every batch contains at least one labelled example" and writes: "every batch contains no labelled example." Find the error and give the correct negation.

**Worked solution.**

1. Write the claim with quantifiers. Let the domain of b be the batches and the domain of e be the examples in b. Claim: `∀b, ∃e in b, e is labelled`.
2. Negate from the outside in. `¬(∀b, …)` is `∃b, ¬(…)`. (Negation turns `∀` into `∃`.)
3. Inside: `¬(∃e in b, e is labelled)` is `∀e in b, e is not labelled`. (Negation turns `∃` into `∀` and negates the predicate.)
4. Correct negation: `∃b, ∀e in b, e is not labelled`. In words: "there is a batch in which no example is labelled."
5. The error: the student negated the inner part and left the outer quantifier unchanged. "Every batch contains no labelled example" is `∀b, ∀e in b, e is not labelled`. If at least one batch exists, this implies the correct negation: choose any one batch as the witness. If no batches exist, the student's universal statement is true, but the correct existential negation is false because there is no batch to choose. So the implication needs a nonempty collection of batches.
6. Check with a small case. Three batches: the first two each have a labelled example, the third has none. The claim is false (the third batch fails). So its negation must be true. The correct negation is true: the third batch is the witness. The student's sentence is false: the first batch has a labelled example. A negation must have the opposite truth value to the claim in every situation, and the student's sentence does not.

### Practice 4 (explain aloud)

Explain aloud, to a colleague who doubts it, why the empty set is a subset of every set and why Python's `all([])` is `True`.

**Model answer.** "'A is a subset of B' means: every member of A is in B. The only way for that to be false is to show me a member of A that is not in B. If A is empty, there is no member of A to show me. So the statement cannot be false, and a statement is either true or false, so it is true. Nothing has been claimed about any object; the promise 'every member of A is in B' has no case in which it could be broken. Python's `all` is the same rule: it returns False only if it finds an entry that is false. With an empty list it finds no such entry, so it returns True. This is not a trick. It is what keeps the negation rule working: 'not every member passes' must mean 'some member fails', and the empty set has no member that fails. The practical warning is that a check written with `all` passes when its input is empty. If an empty input is a problem, test for it separately."

A good spoken answer has these parts: the definition, what would make it false, why that cannot happen, and one practical consequence.

### Practice 5 (coding)

Use finite sets of integers in this exercise, so `sorted` can display their members in increasing order.

Write a function `complement(A, U)` that returns the complement of A in the universe U and refuses to answer when A is not a subset of U. Then use it to check the set form of De Morgan's second law (the law `¬(P ∨ Q) = (¬P) ∧ (¬Q)` of the part on connectives, with "or" as union and "and" as intersection), `U \ (A ∪ B) = (U \ A) ∩ (U \ B)`, for every pair of subsets of `U = {1, 2, 3, 4}`.

**Worked solution.**

<!-- run:009-20 -->
```python
from itertools import combinations

def complement(A, U):
    if not A <= U:
        raise ValueError("A is not a subset of U: extra members " + str(sorted(A - U)))
    return U - A

U = {1, 2, 3, 4}
print("complement({1, 2}, U):", sorted(complement({1, 2}, U)))
print("complement(U, U):", sorted(complement(U, U)))
print("complement(set(), U):", sorted(complement(set(), U)))
try:
    complement({2, 9}, U)
except ValueError as e:
    print(type(e).__name__ + ":", e)

subsets = [set(c) for r in range(len(U) + 1) for c in combinations(sorted(U), r)]
print("number of subsets of U:", len(subsets))
pairs = 0
failures = 0
for A in subsets:
    for B in subsets:
        pairs += 1
        if complement(A | B, U) != complement(A, U) & complement(B, U):
            failures += 1
print("pairs checked:", pairs, "  failures of the set form of De Morgan's law:", failures)
```
<!-- out:009-20 -->
```text
complement({1, 2}, U): [3, 4]
complement(U, U): []
complement(set(), U): [1, 2, 3, 4]
ValueError: A is not a subset of U: extra members [9]
number of subsets of U: 16
pairs checked: 256   failures of the set form of De Morgan's law: 0
```

1. `def complement(A, U):` starts the function. `if not A <= U:` tests the condition that the definition of a complement needs. If A is not a subset of U, `raise ValueError(...)` stops the function with an error whose message lists the members of A that are outside U, computed as `A - U`.
2. `return U - A` is the complement: the members of U that are not in A.
3. The first three calls show ordinary cases and the two boundary cases: the complement of U in U is empty, and the complement of the empty set is all of U.
4. The `try` block calls the function with `{2, 9}`. 9 is not in U, so the function raises the error, and the `except` line prints its type and message.
5. `subsets = [set(c) for r in range(len(U) + 1) for c in combinations(sorted(U), r)]` builds every subset of U. `combinations(items, r)` from the standard library gives every way to choose r of the items. The comprehension runs r over 0, 1, 2, 3, 4 and collects every choice as a set. A comprehension with two `for` parts reads like two nested loops written in the same order: the first `for` (over `r`) is the outer loop, and the second (over `c`) is the inner loop, run in full for each `r`. So the list holds the subsets of size 0, then those of size 1, and so on. A set with 4 members has `2 × 2 × 2 × 2 = 16` subsets, because each member is either in or out, and the program prints 16.
6. The two nested loops visit every pair (A, B) of subsets: `16 × 16 = 256` pairs. For each pair the program compares the two sides of the law and counts the failures. It prints 0 failures.
7. What the run establishes: the law holds for every pair of subsets of this one universe. That is a complete proof for `U = {1, 2, 3, 4}`, because every case was checked. It is not a proof for every universe.
8. The general proof, by membership. Take any x in U. x is in `U \ (A ∪ B)` exactly when "x is in A or x is in B" is false. By De Morgan's law for statements, that is exactly when "x is not in A" and "x is not in B" are both true. That is exactly when x is in `(U \ A) ∩ (U \ B)`. The two sets have the same members, so they are equal.

### Practice 6 (machine learning)

A decoder receives the four token ids `[5, 7, 9, 0]`, where the id 0 means padding (a filler that is not a real token). Position i may look at position j only when j is not in the future of i (`j ≤ i`) and position j holds a real token. Build the table of allowed (i, j) pairs, count the allowed pairs, and confirm De Morgan's law on the masks.

**Worked solution.**

In the NumPy part, `dtype` means **data type**. The keyword argument `dtype=bool` requests Boolean entries (`True` or `False`). Thus `np.ones((T, T), dtype=bool)` makes a table of `True` values. The method call `combined.astype(int)` makes an integer copy, with 1 for `True` and 0 for `False`; it leaves `combined` Boolean. The surrounding `print(...)` displays the copy. Sources 10 and 11 document these operations.

<!-- run:009-21 -->
```python
import numpy as np

tokens = [5, 7, 9, 0]
pad_id = 0
T = len(tokens)

is_real = [t != pad_id for t in tokens]
print("is_real:", is_real)

allowed = []
for i in range(T):
    row = []
    for j in range(T):
        not_future = j <= i
        row.append(not_future and is_real[j])
    allowed.append(row)

for i in range(T):
    print("query position", i, "may look at key positions", [j for j in range(T) if allowed[i][j]])
print("allowed pairs:", sum(sum(row) for row in allowed), "out of", T * T)

causal = np.tril(np.ones((T, T), dtype=bool))
pad = np.array(is_real)
combined = causal & pad
print(combined.astype(int))
print("same as the loops:", bool(np.array_equal(combined, np.array(allowed))))
print("De Morgan on every entry:", bool(np.array_equal(~(causal & pad), (~causal) | (~pad))))
```
<!-- out:009-21 -->
```text
is_real: [True, True, True, False]
query position 0 may look at key positions [0]
query position 1 may look at key positions [0, 1]
query position 2 may look at key positions [0, 1, 2]
query position 3 may look at key positions [0, 1, 2]
allowed pairs: 9 out of 16
[[1 0 0 0]
 [1 1 0 0]
 [1 1 1 0]
 [1 1 1 0]]
same as the loops: True
De Morgan on every entry: True
```

1. `is_real = [t != pad_id for t in tokens]` is the predicate "position j holds a real token" for each j: `[True, True, True, False]`. As a set of positions it is `{0, 1, 2}`.
2. The nested loops build the table. For each query position i and each key position j, `not_future = j <= i` is the first condition, and `not_future and is_real[j]` is the "and" of the two conditions. `row.append(...)` adds the answer to the current row, and `allowed.append(row)` adds the finished row to the table.
3. The printed lines list, for each i, the set of positions j that are allowed. Position 0 may look at `{0}`. Position 1 at `{0, 1}`. Position 2 at `{0, 1, 2}`. Position 3 at `{0, 1, 2}`: position 3 is not in its own future, but it holds padding, so the second condition removes it.
4. Count by hand: `1 + 2 + 3 + 3 = 9`. The program prints 9 out of `4 × 4 = 16`. In Python `True` counts as 1 in a sum, so `sum(row)` is the number of `True` entries in a row.
5. The NumPy part builds the same table from two masks. `np.tril(np.ones((T, T), dtype=bool))` is a 4-by-4 table of `True` values with everything above the diagonal set to `False`: the entries with `j <= i`. `pad = np.array(is_real)` is the row of four truth values. `causal & pad` combines them entry by entry; NumPy applies the row `pad` to every row of `causal`. Why along the rows and not down the columns: NumPy lines up the two shapes from the right. `causal` has shape `(4, 4)` and `pad` has shape `(4,)`, so the four entries of `pad` are matched with the last axis of `causal`, the column index `j`, and the same four entries are reused for every row `i`. Entry `(i, j)` of the result is therefore `causal[i, j] and pad[j]`, which is the rule wanted: whether key position `j` holds padding does not depend on the query position `i`. (This rule is called **broadcasting**; lesson 030 treats it in full. To apply a mask down the rows instead, it would have to have shape `(4, 1)`.)
6. `combined.astype(int)` converts the Boolean table to an integer copy, with 1 for `True` and 0 for `False`. The surrounding `print(...)` displays that copy. Read it: the last column is all zeros (padding is never looked at), and everything above the diagonal is zero (the future is never looked at).
7. `np.array_equal` confirms that the loop version and the NumPy version are the same table, and that `~(causal & pad)` equals `(~causal) | (~pad)` at all 16 entries: "not allowed" is "in the future or padding".
8. Connection: this is what [code/transformer.py line 262](../../../code/transformer.py) computes with PyTorch, for a whole batch at once.

**The empty case in the notebook.** In Step 11, try `tokens = []`. With no token positions there are no query–key pairs, so the number of allowed pairs is zero. The cell creates its real-token mask with `dtype=bool`, which keeps the mask Boolean even for an empty list (Sources, item 9). It then reports an empty grid instead of trying to draw pixels for nonexistent positions. This differs from a nonempty list made entirely of padding: that list has positions, but every pair is forbidden.

### Practice 7 (harder: nested quantifiers and a validation rule)

(a) For a finite list D of integers, let the claim be `∀x ∈ D, ∃y ∈ D, x + y = 0`. Write its negation. Decide the claim for `D = [-1, 0, 1, 2]`, `D = [-2, -1, 0, 1, 2]`, `D = [0]` and the empty list. (b) Prove the claim when D is replaced by the set ℤ of all integers. (c) For token ids, show that "every id is in `[0, 8)`" and "some id is outside `[0, 8)`" always have opposite truth values, including on an empty list of ids.

**Worked solution.**

(a) by hand:

1. Negation, from the outside in: `∃x ∈ D, ∀y ∈ D, x + y ≠ 0`. In words: "some x in D has no partner in D that sums with it to zero."
2. `D = [-1, 0, 1, 2]`. x = -1 has partner 1. x = 0 has partner 0. x = 1 has partner -1. x = 2 would need -2, which is not in D. So x = 2 is a counterexample: the claim is false and the negation is true.
3. `D = [-2, -1, 0, 1, 2]`. Partners: -2 with 2, -1 with 1, 0 with 0, 1 with -1, 2 with -2. Every x has a partner. The claim is true.
4. `D = [0]`. x = 0 has partner y = 0, because `0 + 0 = 0`. The claim is true. The same member may serve as x and as y; nothing in the claim says they are different.
5. Empty D. There is no x to test. A "for every" claim over an empty domain is true.

(b) proof for ℤ. *To show:* for each integer x there is an integer y with `x + y = 0`. *May assume:* x is an integer.

1. Let x be an arbitrary integer.
2. Choose `y = -x`. (The witness depends on x, which is allowed.)
3. y is an integer. (The negative of an integer is an integer. This is the step that failed for the finite list in step 2 of part (a): the negative of 2 was not in D.)
4. `x + y = x + (-x) = 0`. (A number plus its negative is zero.)
5. x was arbitrary, so the claim holds for every integer.

(c) and a check of (a) in Python:

<!-- run:009-22 -->
```python
def claim(D):
    return all(any(x + y == 0 for y in D) for x in D)

def negation(D):
    return any(all(x + y != 0 for y in D) for x in D)

for D in [[-1, 0, 1, 2], [-2, -1, 0, 1, 2], [0], []]:
    stuck = [x for x in D if all(x + y != 0 for y in D)]
    print("D =", D, "  claim:", claim(D), "  negation:", negation(D), "  x with no partner:", stuck)

vocab_size = 8
for ids in [[1, 5, 7, 2], [1, 8, 2], [3, -1], []]:
    every_ok = all(0 <= t < vocab_size for t in ids)
    some_bad = any(not 0 <= t < vocab_size for t in ids)
    print("ids =", ids, "  every id in [0, 8):", every_ok, "  some id outside:", some_bad,
          "  offenders:", [t for t in ids if not 0 <= t < vocab_size])
```
<!-- out:009-22 -->
```text
D = [-1, 0, 1, 2]   claim: False   negation: True   x with no partner: [2]
D = [-2, -1, 0, 1, 2]   claim: True   negation: False   x with no partner: []
D = [0]   claim: True   negation: False   x with no partner: []
D = []   claim: True   negation: False   x with no partner: []
ids = [1, 5, 7, 2]   every id in [0, 8): True   some id outside: False   offenders: []
ids = [1, 8, 2]   every id in [0, 8): False   some id outside: True   offenders: [8]
ids = [3, -1]   every id in [0, 8): False   some id outside: True   offenders: [-1]
ids = []   every id in [0, 8): True   some id outside: False   offenders: []
```

1. `claim(D)` is the nested expression `all(any(...) for x in D)`: for every x, some y. `negation(D)` is `any(all(...) for x in D)`: some x for which every y fails. The words `all` and `any` are exchanged and `==` became `!=`, as the negation rule says.
2. The first four printed lines agree with the by-hand answers of part (a), and in every line `claim` and `negation` have opposite values.
3. `every_ok = all(0 <= t < vocab_size for t in ids)` is "every id is in `[0, 8)`". `some_bad = any(not 0 <= t < vocab_size for t in ids)` is its negation.
4. In the four printed lines the two values are opposite each time. The id 8 is an offender: the right end of `[0, 8)` is excluded. The id -1 is an offender: it is below the left end.
5. For the empty list, `every_ok` is `True` and `some_bad` is `False`. The rule "opposite truth values" holds there too. It also shows the warning of Practice 4: an empty batch passes the check.

## Notebook

The companion notebook follows this lesson in order and lets you change every input: [notebooks/prereq_steps/pq009_sets_intervals_and_logic.ipynb](../../../notebooks/prereq_steps/pq009_sets_intervals_and_logic.ipynb). Each code cell is preceded by what it does, a line to say aloud and a prediction prompt, and is followed by what to notice. Values that you can change are marked `# <- edit me`; follow the input limits stated beside each cell. The notebook draws the five figures of this lesson, adds an interval plot and a mask plot that you can change, and ends with five exercises with worked answers that run. The paired file `pq009_sets_intervals_and_logic.py` beside it holds the same cells as plain Python text.

Run Step 0 first to load the imports and figures. After changing an input, rerun its cell and any later cells that use its values. The five lesson figures show the fixed examples; the extra interval and mask plots follow your edits. Step 0 keeps image copies in memory, so you can display the lesson figures again after the final cleanup cell. Restarting the Python session clears those copies; run Step 0 again after a restart.

## Sources

Items 1–8 record pages checked on 2026-12-08. Item 5 was reopened, and item 9 was opened, on 2026-12-09. The final check on 2026-12-09 reopened items 3, 5 and 9 and added items 10 and 11. Each entry gives the words that support its use.

**Primary sources**

1. Python Software Foundation, *The Python Standard Library*, version 3.13, "Built-in Types", sections "Set Types — set, frozenset", "Boolean Operations — and, or, not", "Comparisons" and "Ranges". https://docs.python.org/3.13/library/stdtypes.html (accessed 2026-12-08). States that a set is "an unordered collection of distinct hashable objects"; defines `x in s`, `len(s)`, `set <= other`, `set < other`, `|`, `&`, `-` and `isdisjoint`; says that to represent sets of sets the inner sets must be `frozenset` objects; says that `x < y <= z` is equivalent to `x < y and y <= z`; gives the rule for the contents of a `range`. Used in the step-by-step parts on sets, on membership and containment, on combining conditions, on intervals and on the Python experiment.
2. Python Software Foundation, *The Python Standard Library*, version 3.13, "Built-in Functions": `all`, `any`, `sorted`, `len`. https://docs.python.org/3.13/library/functions.html (accessed 2026-12-08). States that `all` returns `True` "if all elements of the iterable are true (or if the iterable is empty)" and that `any` returns `False` for an empty iterable. Used in the parts on quantifiers and on the Python experiment.
3. Python Software Foundation, *The Python Language Reference*, version 3.13, "Expressions", sections "Set displays", "The power operator", "Binary arithmetic operations" and "Comparisons". https://docs.python.org/3.13/reference/expressions.html (accessed 2026-12-08). States that "An empty set cannot be constructed with {}; this literal constructs an empty dictionary" and that "The power operator binds more tightly than unary operators on its left", and that "floor division of integers results in an integer; the result is that of mathematical division with the 'floor' function applied to the result" (used for `//` in the part on implications). Used in the part on the Python experiment.
4. Python Software Foundation, *The Python Standard Library*, version 3.13, "itertools — Functions creating iterators for efficient looping": `product` and `combinations`. https://docs.python.org/3.13/library/itertools.html (accessed 2026-12-08). Describes `product` as the "Cartesian product of the input iterables" and the `repeat` argument. Used for the truth tables and in Practice 5.
5. Python Software Foundation, *The Python Standard Library*, version 3.13, "fractions — Rational numbers". https://docs.python.org/3.13/library/fractions.html (accessed 2026-12-08; reopened 2026-12-09 for the interval notebook repair). States that the numerator and denominator of a `Fraction` are kept in lowest terms. The two-argument form requires "numerator and denominator are instances of" `numbers.Rational`; a fraction can also be constructed "from a string". Used in the part on sets and for the exact conversion of decimal interval bounds.
6. NumPy Developers, *NumPy v2.5 Manual*, "Set routines" and the pages for `numpy.isin`, `numpy.logical_and` and `numpy.tril`. https://numpy.org/doc/2.5/reference/routines.set.html , https://numpy.org/doc/2.5/reference/generated/numpy.isin.html , https://numpy.org/doc/2.5/reference/generated/numpy.logical_and.html , https://numpy.org/doc/2.5/reference/generated/numpy.tril.html (accessed 2026-12-08). Give the one-line descriptions of `union1d`, `intersect1d`, `setdiff1d`, `unique` and `isin`; state that "The & operator can be used as a shorthand for np.logical_and on boolean ndarrays"; describe `tril` as the "Lower triangle of an array". Used in the part on combining conditions and in Practice 6.
7. Richard Hammack, *Book of Proof*, third edition (2018; edition 3.4 issued 2025), Chapters 1 "Sets", 2 "Logic" and section 3.7 "The Inclusion-Exclusion Principle". https://richardhammack.github.io/BookOfProof/ (accessed 2026-12-08; the full text is the file `Main.pdf` linked from that page). The standard text for the mathematics of this lesson: set-builder notation and intervals (section 1.1), subsets and "the empty set is a subset of all sets" (Definition 1.3 and Fact 1.2), union, intersection and difference (Definition 1.5), complement relative to a universal set (Definition 1.6), truth tables and the conditional statement (sections 2.1 to 2.4), logical equivalence of an implication and its contrapositive and De Morgan's laws (section 2.6, Fact 2.1), quantifiers and the negation of quantified statements (sections 2.7 and 2.10), and the formula `|A ∪ B| = |A| + |B| − |A ∩ B|` (Fact 3.6). Hammack writes `∼P` for "not P" and `A − B` for the difference; this lesson writes `¬P` and `A \ B`.
8. Python Software Foundation, *The Python Standard Library*, version 3.13, "random — Generate pseudo-random numbers". https://docs.python.org/3.13/library/random.html (accessed 2026-12-08). States that `random()` returns "the next random floating-point number in the range `0.0 <= X < 1.0`" and that it "generates a random float uniformly in the half-open range `0.0 <= X < 1.0`". Used in "A small investigation".
9. NumPy Developers, *NumPy v2.5 Manual*, `numpy.array`. https://numpy.org/doc/2.5/reference/generated/numpy.array.html (accessed 2026-12-09). Defines `dtype` as "The desired data-type for the array." Used for the empty Boolean mask in notebook Step 11.

10. NumPy Developers, *NumPy v2.5 Manual*, `numpy.ones`. https://numpy.org/doc/2.5/reference/generated/numpy.ones.html (accessed 2026-12-09). Defines `dtype` as "The desired data-type for the array". Used for the Boolean table in Practice 6 and notebook Step 11.
11. NumPy Developers, *NumPy v2.5 Manual*, `numpy.ndarray.astype`. https://numpy.org/doc/2.5/reference/generated/numpy.ndarray.astype.html (accessed 2026-12-09). Describes the result as "Copy of the array, cast to a specified type." Used for the Boolean-to-integer display copy in Practice 6 and notebook Step 11.

**Secondary sources to expand with**

- Richard Hammack, *Book of Proof*, the exercises at the end of each section of Chapters 1 and 2, with a Solutions section at the back of the book: graded practice items of the kind in this lesson. https://richardhammack.github.io/BookOfProof/
- Albert R. Meyer and Adam Chlipala, *Mathematics for Computer Science* (MIT OpenCourseWare 6.042J, Spring 2015): a full course with an open textbook; by its own description the first third covers "definitions, proofs, sets, functions, relations", with a computer-science emphasis. https://ocw.mit.edu/courses/6-042j-mathematics-for-computer-science-spring-2015/
- Python Software Foundation, *The Python Tutorial*, version 3.13, "Data Structures", section "Sets": a short worked introduction to Python sets and set comprehensions, including the note that an empty set must be written `set()`. https://docs.python.org/3.13/tutorial/datastructures.html

**Unverified**

- Nothing in the added text rests on a source that was not opened. Two statements are consequences reasoned in the text and were not measured by an experiment in this lesson: that an "or" in place of the "and" at `code/transformer.py` line 262 lets a model read future tokens, and that the difference between the two orders of quantifiers changes the strength of a reported result. Treat them as arguments to check, not as measurements.

[Previous lesson](../01_foundations/008_functions_coordinates_and_lines.md) · [Next lesson](010_proofs_and_counterexamples.md) · [Course map](../../COURSE_MAP.md)
