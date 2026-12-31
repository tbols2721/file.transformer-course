# 019 Counting and combinatorics

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula aloud, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself and compare your output with the output shown. The end of the lesson has a researcher's checklist, seven more problems with full solutions, a companion notebook and the sources.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

## Prerequisites

Complete lessons 009–018, particularly finite sets, products, sums, and induction. This lesson counts possibilities without listing them all. Probability will later use these counts only when its sampling assumptions justify them.

## Learning goals

Apply addition and multiplication rules. Distinguish ordered selections from unordered subsets and replacement from no replacement. Derive factorial, permutation, combination, and binomial formulas. Count by complements and identify double counting.

## Define the objects before counting

**Combinatorics** studies discrete arrangements and selections. A counting problem must say what counts as one distinct outcome. Is AB different from BA? Can A be chosen twice? Are empty selections allowed? Changing any answer changes the count.

If one choice has m possibilities and a second has n possibilities for each first choice, there are mn ordered pairs. This is the **multiplication rule**. Three shirts and two hats yield six outfits. Draw one branch for each shirt and two subbranches for each shirt to verify the count. If the second choice depends on the first with different counts, add those branch counts instead: `n₁+...+n_m`. Multiplying m by a single n is then unjustified unless all branch counts equal n.

If disjoint categories contain m and n outcomes, their union has m+n. This is the **addition rule**. When categories overlap, remove the double count: `|A∪B|=|A|+|B|−|A∩B|`, as in lesson 009. “Choose a shirt and a hat” uses multiplication; “choose one item from shirts or hats” uses addition if no item belongs to both categories.

### Step by step: say what one outcome is, then multiply or add

**A correction to the text above.** “Changing any answer changes the count” is too strong. The answers determine which outcomes are allowed and which count as the same; changing an answer can change the count. For one pick from A, B, C, all four order/reuse rules give the same three outcomes: A, B, C. For two picks, the table below also has two different collections with the same count, 6.

This part slows down four ideas from the section above: (1) naming one outcome before counting, (2) the multiplication rule, (3) what to do when the branches are unequal, (4) the addition rule and its repair for overlap.

#### Idea 1: one outcome must be named before anything is counted

**Say it aloud.** There is no formula yet, only three questions. Say them in this order every time: "What is one outcome? Does order matter? May an item be used twice?" For the pair of letters A and B, say "A then B" when order matters and "the set containing A and B" when it does not. Do not say "AB" for both, because the listener cannot tell which one is meant.

**How to think about it.** Ask these questions and answer them for a small case, two picks from the three letters A, B, C.

1. *What kind of object is one outcome?* It is either a **sequence** (a list where position matters, written `(A, B)`) or a **set** (a collection where position does not matter and nothing repeats, written `{A, B}`; lesson 009).
2. *What is fixed and what varies?* The pool of letters and the number of picks are fixed. The answers to "order?" and "reuse?" vary, and each choice of answers is a different problem.
3. *What is the smallest example?* The four problems for two picks from A, B, C give counts 9, 6, 6 and 3. Different collections of outcomes can have the same size. The table lists every outcome so that nothing is hidden.

| Order matters? | Reuse allowed? | Every outcome | Count |
| --- | --- | --- | --- |
| yes | yes | AA AB AC BA BB BC CA CB CC | 9 |
| yes | no | AB AC BA BC CA CB | 6 |
| no | yes | {A,A} {A,B} {A,C} {B,B} {B,C} {C,C} | 6 |
| no | no | {A,B} {A,C} {B,C} | 3 |

4. *What is it NOT saying?* A count is not a probability. "There are 6 outcomes" does not say that each happens one time in six. That needs an assumption about how the picks are made, and lesson 051 supplies it.

The third row needs one remark. `{A,A}` is not a set in the sense of lesson 009, because a set has no duplicates. A collection where order does not matter but repeats are allowed is called a **multiset**. This lesson meets it only here and in one mistake below; the name is given so that the row has a word.

<!-- run:019-01 -->
```python
from itertools import product, permutations, combinations_with_replacement, combinations

letters = "ABC"
ordered_reuse = ["".join(t) for t in product(letters, repeat=2)]
ordered_no_reuse = ["".join(t) for t in permutations(letters, 2)]
unordered_reuse = ["".join(t) for t in combinations_with_replacement(letters, 2)]
unordered_no_reuse = ["".join(t) for t in combinations(letters, 2)]

print("order yes, reuse yes:", ordered_reuse, len(ordered_reuse))
print("order yes, reuse no: ", ordered_no_reuse, len(ordered_no_reuse))
print("order no,  reuse yes:", unordered_reuse, len(unordered_reuse))
print("order no,  reuse no: ", unordered_no_reuse, len(unordered_no_reuse))
```
<!-- out:019-01 -->
```text
order yes, reuse yes: ['AA', 'AB', 'AC', 'BA', 'BB', 'BC', 'CA', 'CB', 'CC'] 9
order yes, reuse no:  ['AB', 'AC', 'BA', 'BC', 'CA', 'CB'] 6
order no,  reuse yes: ['AA', 'AB', 'AC', 'BB', 'BC', 'CC'] 6
order no,  reuse no:  ['AB', 'AC', 'BC'] 3
```

**In Python, line by line.** This snippet is plain Python: it uses only the standard library module `itertools`, whose functions produce selections one at a time.

- `from itertools import product, ...` makes four functions available by name. Say: "from itertools import product, permutations, combinations with replacement, and combinations."
- `letters = "ABC"` binds the name `letters` to a text of three characters. A text can be walked through character by character, so it serves as the pool of items.
- `product(letters, repeat=2)` produces every ordered pair with reuse allowed. Each pair is a **tuple**, a fixed-length sequence written with round brackets, such as `('A', 'B')`.
- `"".join(t)` glues the characters of the tuple `t` into one text with nothing between them, so `('A', 'B')` becomes `"AB"`. This only makes the printout shorter.
- `[... for t in ...]` is a **list comprehension**: it builds a list by computing the expression on the left once for every `t` that the right-hand side produces. Say: "the list of joined t, for each t in the product."
- `permutations(letters, 2)` produces ordered pairs with no reuse. `combinations(letters, 2)` produces unordered pairs with no reuse. `combinations_with_replacement(letters, 2)` produces unordered pairs with reuse.
- `len(...)` counts the entries of a list. After the four assignments the four lists hold 9, 6, 6 and 3 texts.
- In the last two lines the printout `AB` stands for the unordered pair: Python shows one representative order and never shows `BA` as a separate entry.

**Common mistake.** Starting to calculate before the two questions are answered. The same words "choose two of three letters" then get the answer 9 from one person and 3 from another, and both think the other made an arithmetic slip. Notice it by asking each person to list three of their outcomes: one list contains `BA` and `AA`, the other does not. The repair is to write the two answers ("order: no; reuse: no") as the first line of the solution.

#### Idea 2: the multiplication rule

**Say it aloud.** `m × n`: "m times n". By meaning: "m ways to make the first choice, and for each of them n ways to make the second, give m times n ordered pairs of choices." The words "for each of them" carry the hypothesis; do not leave them out.

**How to think about it.**

1. *What kind of object?* The inputs m and n are natural numbers (counts). The output mn is a count of **ordered pairs** `(first choice, second choice)`.
2. *What must be true?* The second count must be the same number n after every first choice. The options themselves may differ from branch to branch; only their number must agree.
3. *What would break it?* A second choice whose number of options depends on the first choice (Idea 3). Or two different pairs of choices that produce the same final outcome, which is the subject of the section on unordered choices.
4. *Smallest example?* m = 1: one first choice, n second choices, 1 × n = n outcomes. And m = 0: no way to make the first choice, so no outcome at all, 0 × n = 0.

**By hand, every step.** Three shirts (red, blue, green) and two hats (cap, beanie).

1. Name one outcome: an outfit is an ordered pair (shirt, hat). (Definition of the thing counted.)
2. Fix the shirt to red. The possible hats are cap and beanie: 2 outfits. (Listing.)
3. Fix the shirt to blue: again cap and beanie, 2 outfits. (Listing.)
4. Fix the shirt to green: again 2 outfits. (Listing.)
5. The three groups share no outfit, because their shirts differ. So the total is the sum `2 + 2 + 2`. (Addition rule for disjoint groups, Idea 4.)
6. A sum of three equal terms is a product: `2 + 2 + 2 = 3 × 2`. (Meaning of multiplication as equal groups, lesson 002.)
7. `3 × 2 = 6`. (Multiplication fact.)
8. Check by a different route: fix the hat first. Cap goes with 3 shirts, beanie goes with 3 shirts, `3 + 3 = 2 × 3 = 6`. The same count, as the commutative law `3 × 2 = 2 × 3` requires.

In general symbols: m first choices, each followed by n second choices, give `n + n + ... + n` with m terms, which is `m × n`. The multiplication rule is the addition rule applied to m equal groups.

**Picture.**

![Two decision trees side by side. Left: three shirts each split into two hats, six numbered leaves. Right: the blue shirt has only one hat, five numbered leaves.](../../figures/019_decision_tree.png)

**Moving picture.** [Choices become paths](../../viz/pages/019_choices_as_paths.html) The shirt and hat tree has 3 × 2 = 6 complete paths; restricting the blue shirt leaves 5. Watch 20 ordered pairs form 10 committees, then follow the paths that give the coefficients 1, 3, 3, 1 of (a + b)³. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for selection size, subset stack, number of factors and upward steps, 2 questions to answer before you look, and a Python program that prints the same numbers. List the two orders of a committee and expand (a + b)² by hand first.

Look first at the left tree and count the numbered dots on its right edge: six. Each dot is a **leaf**, the end of one route from "start", and one leaf is one outfit. The horizontal axis is the stage of the decision, read from left to right. Blue solid lines are the first choice (the shirt, marked with squares) and orange lines are the second choice (the hat, marked with circles); the labels say the same thing as the colours. Conclude from the left tree that 3 branches that each split in 2 give `3 × 2` leaves. Then look at the right tree, where the blue shirt has only one hat: the leaves number five, not six. That tree is Idea 3.

#### Idea 3: unequal branches are added, not multiplied

**Say it aloud.** `n₁ + n₂ + ... + n_m`: "n sub one plus n sub two, and so on, up to n sub m". By meaning: "add the number of second choices under each first choice." Each `n_i` is the count under branch number i.

**How to think about it.** Ask "is the number of second choices the same after every first choice?" If yes, multiply. If no, add the branch counts. The sum is always correct; the product is the special case where all the terms are equal.

**By hand, every step.** The blue shirt may only be worn with the cap. The red and green shirts go with both hats.

1. Red shirt: 2 hats. Blue shirt: 1 hat. Green shirt: 2 hats. (Read from the problem.)
2. The groups are disjoint because the shirts differ. (Same reason as before.)
3. Total `= 2 + 1 + 2`. (Addition rule.)
4. `2 + 1 = 3`. (Addition fact.)
5. `3 + 2 = 5`. (Addition fact.)
6. Check by a different route: start from the 6 outfits of the unrestricted problem and remove the one forbidden outfit (blue shirt, beanie): `6 − 1 = 5`.

**In Python, line by line.**

<!-- run:019-02 -->
```python
hats_for = {
    "red": ["cap", "beanie"],
    "blue": ["cap"],
    "green": ["cap", "beanie"],
}

total = 0
for shirt in hats_for:
    branch = len(hats_for[shirt])
    total = total + branch
    print(shirt, "has", branch, "hats; running total", total)

print("sum of branch counts:", total)
print("wrong product 3 x 2: ", len(hats_for) * 2)
outfits = [(shirt, hat) for shirt in hats_for for hat in hats_for[shirt]]
print("listed outfits:", len(outfits))
```
<!-- out:019-02 -->
```text
red has 2 hats; running total 2
blue has 1 hats; running total 3
green has 2 hats; running total 5
sum of branch counts: 5
wrong product 3 x 2:  6
listed outfits: 5
```

- `hats_for = {...}` builds a **dictionary**: a table that maps each key (a shirt colour) to a value (the list of hats allowed with it). Say: "hats for is a dictionary from shirt to list of hats."
- `total = 0` starts a running total at zero: nothing has been added yet.
- `for shirt in hats_for:` runs the indented lines once per key, in the order the keys were written: red, blue, green.
- `branch = len(hats_for[shirt])` looks up the list for the current shirt and counts it. `branch` holds 2, then 1, then 2.
- `total = total + branch` computes the right side first and then rebinds `total`. It holds 2, then 3, then 5. Say: "total becomes total plus branch."
- `len(hats_for) * 2` is the wrong move written out: `len` of a dictionary is its number of keys, 3, and `3 * 2` is 6.
- The last comprehension has two `for` parts. Read it left to right as nested loops: for each shirt, for each hat allowed with that shirt, build the pair. Its length, 5, agrees with the sum and not with the product.

**Common mistake.** Multiplying 3 shirts by "2 hats" when one branch has fewer. The snippet prints the wrong value 6 next to the right value 5. Notice it by asking, for each first choice in turn, "how many second choices here?" and writing the numbers down. If the list is not constant, the product is not justified.

#### Idea 4: the addition rule, and the repair when categories overlap

**Say it aloud.** `|A∪B| = |A| + |B| − |A∩B|`: "the size of A union B equals the size of A plus the size of B minus the size of A intersect B." By meaning: "to count the things that are in A or in B, add the two counts, then take away once the things counted twice." The bars `| |` around a set mean "the number of elements of"; here they do not mean absolute value.

**How to think about it.**

1. *What kind of objects?* A and B are finite sets. `|A|` is a natural number.
2. *When does the short form `m + n` hold?* When the sets are **disjoint**: no element is in both, so `|A∩B| = 0`.
3. *What is the word to listen for?* "And" between two stages of one outcome signals multiplication ("a shirt and a hat"). "Or" between two categories of single items signals addition ("a shirt or a hat"). The words are a hint, not a rule; the test is always what one outcome is.
4. *What would break it?* Adding without checking for overlap.

**By hand, every step.** Among the integers 1 to 10, how many are divisible by 2 or by 3?

1. `A` = multiples of 2 in the range = {2, 4, 6, 8, 10}. So `|A| = 5`. (Listing.)
2. `B` = multiples of 3 in the range = {3, 6, 9}. So `|B| = 3`. (Listing.)
3. `A∩B` = numbers in both lists = {6}. So `|A∩B| = 1`. (Definition of intersection.)
4. `|A| + |B| = 5 + 3 = 8`. This counts 6 twice. (Addition fact.)
5. `8 − |A∩B| = 8 − 1 = 7`. (Remove the double count.)
6. Check by a different route: list the union directly, {2, 3, 4, 6, 8, 9, 10}, and count: 7 elements.

**In Python, line by line.**

<!-- run:019-03 -->
```python
A = {x for x in range(1, 11) if x % 2 == 0}
B = {x for x in range(1, 11) if x % 3 == 0}

print("A        =", sorted(A), "size", len(A))
print("B        =", sorted(B), "size", len(B))
print("A and B  =", sorted(A & B), "size", len(A & B))
print("A or B   =", sorted(A | B), "size", len(A | B))
print("wrong:  |A| + |B|          =", len(A) + len(B))
print("right:  |A| + |B| - |A&B|  =", len(A) + len(B) - len(A & B))
```
<!-- out:019-03 -->
```text
A        = [2, 4, 6, 8, 10] size 5
B        = [3, 6, 9] size 3
A and B  = [6] size 1
A or B   = [2, 3, 4, 6, 8, 9, 10] size 7
wrong:  |A| + |B|          = 8
right:  |A| + |B| - |A&B|  = 7
```

- `range(1, 11)` produces the integers 1, 2, ..., 10. The stop value 11 is not included.
- `x % 2 == 0` asks whether the remainder of x divided by 2 equals zero, that is, whether x is even. `%` is the remainder operator of lesson 002.
- `{x for x in ... if ...}` is a **set comprehension**: curly brackets build a Python `set`, which stores each value once and has no order. Say: "the set of x, for x from one through ten, if x is divisible by two."
- `A & B` is the intersection and `A | B` is the union (lesson 009). `sorted(...)` returns a list in increasing order, used here only so that the printout is the same on every run.
- The last two lines print the wrong sum 8 and the repaired count 7.

**Common mistake.** Adding overlapping categories. The wrong line prints 8; the union has 7 elements. Notice it by asking "can one item belong to both categories?" If yes, subtract the size of the intersection.

## Ordered choices with and without replacement

Suppose there are n distinct symbols and a string has k positions. If each position can use any symbol again, there are `n^k` strings. This is selection **with replacement**, where reusing an item is allowed. A three-bit string has `2³=8` possibilities. The empty string, with k=0, is one outcome: there is exactly one way to choose nothing. If the alphabet is empty, there are no nonempty strings, while the empty string still exists; state these cases directly rather than relying on an unstated `0^0` convention.

Without replacement, chosen symbols cannot recur. With n distinct items and integer `0≤k≤n`, the choices per position are n, n−1, ..., n−k+1. The count of **ordered selections**, or k-permutations, is:

```text
P(n,k)=n(n−1)...(n−k+1)=n!/(n−k)!.
```

For positive integer n, **factorial** is `n!=1×2×...×n`. Define `0!=1`, consistent with the empty product. Arranging all n distinct items has n! outcomes. Choosing a chair and then a secretary from five people gives `5×4=20`, because the roles make order matter. For k>n, no such no-replacement selection exists, so its count is zero; the displayed factorial quotient should not be used with negative factorial arguments.

### Step by step: strings, factorials and ordered selections

This part slows down five ideas: (1) `n^k` strings when reuse is allowed, (2) the empty string, (3) the falling product when reuse is forbidden, (4) the factorial and why `0! = 1`, (5) the quotient `n!/(n−k)!` and where it stops being valid.

#### Idea 1: with replacement, the count is n to the power k

**Say it aloud.** `n^k`: "n to the power k" or "n to the k". By meaning: "n choices at each of k positions, the choices at different positions not restricting each other." Do NOT read `2³` as "two times three"; it is "two times two times two". The base is the size of the alphabet and the exponent is the length of the string. In this example, swapping them changes the answer: `2³ = 8` and `3² = 9`.

**How to think about it.**

1. *What kind of object is one outcome?* A **string**: a sequence of k symbols, where position matters and a symbol may repeat. An **alphabet** is the set of allowed symbols; its size is n.
2. *What is fixed and what varies?* The alphabet and the length are fixed. The symbol in each position varies.
3. *Why a power?* For k ≥ 1, the multiplication rule applied k − 1 times: n choices for position 1, and for each of them n choices for position 2, and so on. A product of k equal factors n is `n^k` by the definition of a power (lesson 006).
4. *What would break it?* A rule that links positions, such as "no symbol twice" (Idea 3) or "no two equal neighbours".

**By hand, every step.** Three-bit strings. A **bit** is a symbol that is 0 or 1, so n = 2 and k = 3.

1. Position 1 has 2 choices: 0 or 1. (Size of the alphabet.)
2. For each choice at position 1, position 2 has 2 choices. Strings of length two: `2 × 2 = 4`. They are 00, 01, 10, 11. (Multiplication rule.)
3. For each of those 4, position 3 has 2 choices: `4 × 2 = 8`. (Multiplication rule again.)
4. `2 × 2 × 2 = 2³`. (Definition of a power.)
5. Check by a different route, a full list in counting order: 000, 001, 010, 011, 100, 101, 110, 111. Count them: 8.

In general symbols, for k ≥ 1 the count for length k is n times the count for length k − 1. The count for length 0 is 1 (Idea 2). For n ≥ 1 the counts are 1, n, n², n³, ..., `n^k`. For n = 0 they are 1, 0, 0, ...: one empty string and no nonempty strings.

#### Idea 2: the empty string is one outcome

**Say it aloud.** For n ≥ 1, `n^0 = 1`: "n to the power zero equals one". By meaning: "there is exactly one string of length zero: the string with no symbols."

**How to think about it.** Zero is a count of ways only when no way exists. One way exists to write nothing: write nothing. So the count is 1, not 0. For n ≥ 1, this agrees with the pattern of Idea 1 read backwards: each step to a shorter length divides the count by nonzero n, and `n¹ / n = 1`. At n = 0 that division is not allowed. The original text adds a careful point: if the alphabet is empty (n = 0), there are no strings of length 1 or more, and there is still one empty string. So the count of length-zero strings over an empty alphabet is 1. The lesson states that directly instead of leaning on a convention for `0^0`.

**In Python, line by line.**

<!-- run:019-04 -->
```python
from itertools import product

alphabet = "01"
for k in range(4):
    strings = ["".join(t) for t in product(alphabet, repeat=k)]
    print("k =", k, "| count", len(strings), "| formula", len(alphabet) ** k, "|", strings)

print("empty alphabet, k = 0:", list(product("", repeat=0)))
print("empty alphabet, k = 2:", list(product("", repeat=2)))
print("2**3 =", 2**3, "but 3**2 =", 3**2)
```
<!-- out:019-04 -->
```text
k = 0 | count 1 | formula 1 | ['']
k = 1 | count 2 | formula 2 | ['0', '1']
k = 2 | count 4 | formula 4 | ['00', '01', '10', '11']
k = 3 | count 8 | formula 8 | ['000', '001', '010', '011', '100', '101', '110', '111']
empty alphabet, k = 0: [()]
empty alphabet, k = 2: []
2**3 = 8 but 3**2 = 9
```

- `for k in range(4):` runs the indented lines with k equal to 0, 1, 2, 3.
- `product(alphabet, repeat=k)` produces every tuple of length k whose entries come from `alphabet`, reuse allowed. `"".join(t)` turns each tuple into a text.
- `len(alphabet) ** k` is the formula `n^k`. In Python `**` is the power operator; `^` is a different operator and must not be used for powers.
- Row `k = 0` shows a list holding one item, the empty text `''`. One item, so the count is 1.
- `list(product("", repeat=0))` prints `[()]`: a list with one entry, the empty tuple `()`. The list is not empty. `list(product("", repeat=2))` prints `[]`: no strings of length two exist over an empty alphabet.
- The last line prints 8 and 9 to keep the base and the exponent apart.

#### Idea 3: without replacement, each position has one choice fewer

**Say it aloud.** For 1 ≤ k ≤ n, `P(n,k) = n(n−1)...(n−k+1)`: "P of n and k equals the product of k factors: n, n minus one, and so on, down to n minus k plus one." By meaning: "the number of ways to fill k ordered positions from n distinct items, using no item twice." Also say "the number of k-permutations of n items". A **permutation** of a set is an arrangement of all its items in an order; a k-permutation arranges only k of them.

**How to think about it.**

1. *What kind of object is one outcome?* A sequence of k different items. Order matters.
2. *How many factors are there?* Exactly k. For 1 ≤ k ≤ n they are `n − 0, n − 1, ..., n − (k−1)`. For k = 0 there are no factors: the empty product is 1, so `P(n,0) = 1`.
3. *What is the last factor?* For 1 ≤ k ≤ n it is `n − (k−1) = n − k + 1`. For n = 5 and k = 2 it is `5 − 2 + 1 = 4`, so the product is `5 × 4`. For k = 0 there is no last factor; substituting 0 into the last-factor expression does not describe an empty product.
4. *Why may the multiplication rule be used although the available items change?* The rule needs the *number* of second choices to be the same after every first choice. Whoever is chosen first, n − 1 items remain. Which items remain differs; how many does not.
5. *What would break it?* k > n: at some position no item remains, a factor is zero, and the count is zero.

**By hand, every step.** A chair and then a secretary from five people A, B, C, D, E.

1. One outcome is an ordered pair (chair, secretary) of two different people. (Definition.)
2. The chair can be any of 5 people. (n = 5.)
3. Whoever is chair, 4 people remain for secretary. (`5 − 1 = 4`.)
4. Count `= 5 × 4`. (Multiplication rule; the number 4 is the same in every branch.)
5. `5 × 4 = 20`. (Multiplication fact.)
6. Check the number of factors: k = 2 factors, the last is `n − k + 1 = 4`. Correct.
7. Check by a different route: all ordered pairs with reuse allowed number `5² = 25`. Exactly 5 of them use the same person twice (AA, BB, CC, DD, EE). `25 − 5 = 20`.

**Picture.**

![Two trees for strings of length two over A, B, C. Left: nine leaves with reuse allowed. Right: the three leaves AA, BB, CC are crossed out and six remain.](../../figures/019_replacement_trees.png)

Look first at the right tree and find the three dashed grey lines that end in a cross: AA, BB and CC. Those are the strings that reuse a symbol. The left tree keeps them and has `3 × 3 = 9` leaves. The right tree drops one leaf under every branch and has `3 × 2 = 6`. The horizontal axis is the position being filled. Conclude two things: forbidding reuse removes the same number of leaves under every first choice, which is why a product still works; and the second factor is one smaller, which is where `n − 1` comes from.

#### Idea 4: the factorial, and why zero factorial is one

**Say it aloud.** `n!`: "n factorial". By meaning: "the number of ways to arrange n distinct items in a row." `5! = 120`: "five factorial equals one hundred twenty." Do not read the mark as excitement and do not say "five exclamation".

**How to think about it.**

1. *What kind of object?* The input is a natural number. The output is a natural number. Factorial is a function from counts to counts. In this course it is not defined for negative numbers or fractions.
2. *How is it connected to Idea 3?* For n ≥ 1, arranging all n items is the case k = n: `P(n,n) = n(n−1)...(1) = n!`. For n = 0 the product is empty and `P(0,0) = 0! = 1`.
3. *How fast does it grow?* Each step multiplies by a larger number: 1, 1, 2, 6, 24, 120, 720, 5040. It passes any fixed power quickly.
4. *Why is `0! = 1`?* Three reasons agree. (a) Counting: zero items can be arranged in one way, the empty arrangement. (b) Pattern: for n ≥ 1, `n! = n × (n−1)!`, so `(n−1)! = n!/n`; with n = 1 this gives `0! = 1!/1 = 1`. (c) An **empty product**, a product with no factors, is 1, because multiplying by it must change nothing, in the same way that a sum with no terms is 0.

**By hand, every step.** Compute `5!` and keep every partial product.

1. `1` (start: the empty product).
2. `1 × 1 = 1`. This is `1!`.
3. `1 × 2 = 2`. This is `2!`.
4. `2 × 3 = 6`. This is `3!`.
5. `6 × 4 = 24`. This is `4!`.
6. `24 × 5 = 120`. This is `5!`.
7. Check by a different route, multiplying downward in pairs: `5 × 4 = 20`, `3 × 2 = 6`, `20 × 6 = 120`, and the final factor 1 changes nothing.

#### Idea 5: the quotient form n!/(n−k)!

**Say it aloud.** `P(n,k) = n!/(n−k)!`: "P of n and k equals n factorial divided by the factorial of n minus k." By meaning: "arrange all n items, then stop caring about the order of the last n − k." Read the brackets: it is "the factorial of the quantity n minus k", not "n minus k factorial" said so that it could mean `n − (k!)`.

**How to think about it.** The quotient is a compact way to write the falling product: for k < n, the tail `(n−k)(n−k−1)...1` of `n!` is cancelled by the denominator. For k = n the tail is empty, so the denominator is `0! = 1`. It is valid for `0 ≤ k ≤ n`. For k > n the denominator would be the factorial of a negative number, which is not defined; the count itself is zero by Idea 3.

**By hand, every step.** `P(5,2)` by the quotient.

1. `P(5,2) = 5!/(5−2)!`. (Formula with n = 5, k = 2.)
2. `5 − 2 = 3`, so the denominator is `3!`. (Subtraction.)
3. Write both as products: `5!/3! = (5 × 4 × 3 × 2 × 1)/(3 × 2 × 1)`. (Definition of factorial.)
4. Group the numerator: `(5 × 4) × (3 × 2 × 1)`. (Associative law of multiplication.)
5. Cancel the common factor `3 × 2 × 1 = 6`, which is not zero: the quotient is `5 × 4`. (Divide numerator and denominator by the same nonzero number.)
6. `5 × 4 = 20`. (Multiplication fact.)
7. Check with the full numbers: `120/6 = 20`. The same value as in Idea 3.

**In Python, line by line.** First plain loops that do what the hand calculation does, then the library functions.

<!-- run:019-05 -->
```python
import math
from itertools import permutations

product_so_far = 1
for factor in range(1, 6):
    product_so_far = product_so_far * factor
    print(factor, "factorial =", product_so_far)

n, k = 5, 2
falling = 1
for i in range(k):
    falling = falling * (n - i)
    print("factor", n - i, "-> product", falling)

print("falling product:   ", falling)
print("factorial quotient:", math.factorial(n) // math.factorial(n - k))
print("math.perm(5, 2):   ", math.perm(n, k))
print("listed and counted:", len(list(permutations("ABCDE", 2))))
print("first five listed: ", list(permutations("ABCDE", 2))[:5])
print("math.factorial(0): ", math.factorial(0))
print("math.perm(3, 4):   ", math.perm(3, 4))
```
<!-- out:019-05 -->
```text
1 factorial = 1
2 factorial = 2
3 factorial = 6
4 factorial = 24
5 factorial = 120
factor 5 -> product 5
factor 4 -> product 20
falling product:    20
factorial quotient: 20
math.perm(5, 2):    20
listed and counted: 20
first five listed:  [('A', 'B'), ('A', 'C'), ('A', 'D'), ('A', 'E'), ('B', 'A')]
math.factorial(0):  1
math.perm(3, 4):    0
```

- `product_so_far = 1` starts with the empty product. Starting at 0 would make every later product 0.
- `for factor in range(1, 6):` gives `factor` the values 1, 2, 3, 4, 5. The stop value 6 is excluded.
- `product_so_far = product_so_far * factor` multiplies the running product by the next factor. The printout shows 1, 2, 6, 24, 120: the same partial products as the hand calculation.
- `n, k = 5, 2` binds two names in one statement: n to 5 and k to 2.
- `for i in range(k):` gives i the values 0 and 1, so `n - i` is 5 and then 4. There are k passes, one per factor. This is the "exactly k factors" check in code.
- `math.factorial(n) // math.factorial(n - k)` is the quotient form. `//` is integer division; it is used because the result is known to be a whole number and `/` would produce the float `20.0`.
- `math.perm(n, k)` is the library function for `P(n,k)`.
- `permutations("ABCDE", 2)` produces the actual ordered pairs; `list` collects them and `len` counts them. `[:5]` takes the first five entries of the list so that the printout stays short.
- `math.factorial(0)` returns 1 and `math.perm(3, 4)` returns 0: the two boundary cases of the text.

**Common mistake.** Using the factorial quotient when k > n. The formula then asks for the factorial of a negative number. Python refuses, and the message says why:

<!-- run:019-06 -->
```python
import math

n, k = 3, 4
try:
    print(math.factorial(n) // math.factorial(n - k))
except ValueError as e:
    print(type(e).__name__, "-", e)

print("the count is", math.perm(n, k))
print("falling product:", 3 * 2 * 1 * 0)
```
<!-- out:019-06 -->
```text
ValueError - factorial() not defined for negative values
the count is 0
falling product: 0
```

`try:` runs the indented line and, if it raises a `ValueError`, jumps to the `except` part, which prints the name of the error type and its message. Notice the mistake before running anything by checking the domain `0 ≤ k ≤ n` of the quotient. The repair is to use the falling product, which contains the factor `n − n = 0` when k > n, or `math.perm`, which returns 0.

**Why a researcher cares.** A **token** is one symbol a language model reads or emits; it may represent a character, a word part or a whole word. Its **vocabulary** is the set of available tokens. If that set has V tokens and every token is allowed at every position, there are `V^T` candidate sequences of fixed length T: exactly the string count in Idea 1. For V = 2 and T = 2, the four candidates AA, AB, BA and BB can all be scored and compared. Exhaustive search means doing that for every candidate. It becomes impractical for large V and T: with V = 50 and T = 10 the count is `50^10 = 97,656,250,000,000,000`. The count alone does not prove that finding the best sequence is impossible; some models permit exact shortcuts.

**Greedy decoding** chooses the most likely next token after each prefix already chosen. **Beam search** keeps a limited number of promising partial sequences, extends them, and discards the rest. These methods reduce the search, but neither greedy decoding nor a fixed beam width generally guarantees the most probable whole sequence. [Chapter 10 of the main tutorial](../../../tutorial/10_training_and_inference.md), section 10.8, introduces both; `beam_search` in [code/transformer.py](../../../code/transformer.py) (line 377) limits the retained candidates. Use the count to assess the cost of enumerating outputs, then ask whether the model has structure that allows a cheaper exact method.

## Unordered choices divide out equivalent orders

A **combination** is an unordered k-element subset of n distinct items. Every such subset can be placed in k! orders. The ordered count has therefore counted each desired subset exactly k! times:

```text
C(n,k) = P(n,k)/k! = n!/[k!(n−k)!], 0≤k≤n.
```

Write C(n,k) also as a stacked “n choose k” symbol. Choosing a two-person committee from five people gives `5×4/2=10`. Each pair appears twice in the ordered count: Alice then Bob, and Bob then Alice. Dividing by k! works because every subset has the same number of representations and all chosen items are distinct.

The boundary cases `C(n,0)=C(n,n)=1` each count one subset. Complementing a subset proves `C(n,k)=C(n,n−k)`: choosing members determines the excluded members. For k>n set the count to zero. The factorial formula's domain still matters.

If objects repeat, arranging them has a different denominator. The letters AAB have three distinct strings, not six: the two A positions can be exchanged without changing a string. More generally, n positions with indistinguishable groups of sizes n₁,...,n_m summing to n give `n!/(n₁!...n_m!)`. Start by temporarily labeling identical items and then count how many label permutations describe each same final arrangement.

### Step by step: divide out the orders that describe the same subset

This part slows down five ideas: (1) a subset is counted several times by an ordered count, (2) why dividing by `k!` is allowed, (3) the factorial form of `C(n,k)`, (4) the boundary and symmetry facts, (5) arrangements of repeated letters. A **singleton** is a set with exactly one element, such as {A}; this is the word used in original worked solution 8.

#### Idea 1: one subset, k! orders

**Say it aloud.** `C(n,k)`: "n choose k". By meaning: "the number of k-element subsets of a set of n distinct items." The stacked symbol, n written above k inside tall round brackets, is read the same way: "n choose k". Do NOT read the stacked symbol as "n over k" or "n divided by k": there is no fraction bar and no division of n by k. `C(5,2) = 10`: "five choose two equals ten." The numbers `C(n,k)` are also called **binomial coefficients**: they are the coefficients (the numerical multipliers of terms) in the expansion of `(a+b)^n`, as the binomial-theorem section below will show.

**How to think about it.**

1. *What kind of object is one outcome?* A **subset**: a set of k of the n items. `{Alice, Bob}` and `{Bob, Alice}` are the same subset.
2. *What do we already know how to count?* Ordered selections: `P(n,k)`.
3. *How are the two linked?* Every subset of size k can be written down in `k!` orders (Idea 4 of the previous part: k distinct items have `k!` arrangements). So the list of ordered selections contains every subset exactly `k!` times.
4. *What is the plan?* Count the ordered list, then divide by the number of times each subset appears.

**By hand, every step.** Two-person committees from five people A, B, C, D, E.

1. One outcome is a set of two different people. (Definition.)
2. Ordered pairs of two different people: `P(5,2) = 5 × 4 = 20`. (Previous part.)
3. List the 20 in rows, one row per first person: AB AC AD AE / BA BC BD BE / CA CB CD CE / DA DB DC DE / EA EB EC ED. (Listing.)
4. Group the entries that name the same two people: {AB, BA}, {AC, CA}, {AD, DA}, {AE, EA}, {BC, CB}, {BD, DB}, {BE, EB}, {CD, DC}, {CE, EC}, {DE, ED}. (Grouping.)
5. Every group has exactly `2! = 2` entries. (Two people can be ordered in 2 ways.)
6. Number of groups `= 20 / 2`. (Equal groups: total divided by group size, lesson 002.)
7. `20 / 2 = 10`. (Division fact.)
8. Check by a different route: count the groups listed in step 4 directly. There are 10.

**Picture.**

![A five by five grid of ordered pairs of the people A to E. Cells above the diagonal are plain, cells below are striped, diagonal cells are crossed out. Each cell shows the ordered pair and the set it describes.](../../figures/019_ordered_vs_unordered.png)

Look first at the cell in row A, column B (it shows `AB`) and then at its mirror image across the diagonal, row B, column A (it shows `BA`). Both cells carry the same small label `{A,B}`: two ordered pairs, one subset. The vertical axis is the first person chosen and the horizontal axis is the second. Plain blue cells lie above the diagonal, striped yellow cells below it, and crossed grey cells on the diagonal are the forbidden "same person twice". There are `25 − 5 = 20` allowed cells, and they fall into 10 mirror pairs. Conclude that the unordered count is the number of plain cells, half of the allowed cells.

#### Idea 2: why the division is allowed

**Say it aloud.** `C(n,k) = P(n,k)/k!`: "n choose k equals P of n and k, divided by k factorial." By meaning: "the ordered count divided by the number of orders of each subset."

**How to think about it.** Division turns a total into a number of groups only when *every group has the same size*. That is the hypothesis, and it is used exactly once, in step 6 above. Two conditions make it true here.

1. The chosen items are distinct, so each subset of size k really has `k!` different orders, none coinciding.
2. Every subset has the same size k, so every group has the same number `k!` of entries.

If either fails, the division gives a wrong number, and it may give a number that is not even whole. The mistake below shows that happening.

**Common mistake.** Dividing by `k!` when the groups are not all the same size. Take unordered pairs from five items *with reuse allowed* (a pair such as {A, A} is permitted). A tempting argument: "there are `5² = 25` ordered pairs, each unordered pair is counted `2! = 2` times, so the answer is `25/2`."

<!-- run:019-07 -->
```python
from itertools import product, combinations_with_replacement

items = "ABCDE"
ordered = list(product(items, repeat=2))
print("ordered pairs, reuse allowed:", len(ordered))
print("wrong: 25 / 2 =", len(ordered) / 2)

groups = {}
for first, second in ordered:
    key = "".join(sorted(first + second))
    groups[key] = groups.get(key, 0) + 1

sizes = sorted(set(groups.values()))
print("number of groups:", len(groups))
print("group sizes that occur:", sizes)
print("groups of size 1:", [key for key in groups if groups[key] == 1])
print("right: 10 groups of size 2 + 5 groups of size 1 =", len(list(combinations_with_replacement(items, 2))))
```
<!-- out:019-07 -->
```text
ordered pairs, reuse allowed: 25
wrong: 25 / 2 = 12.5
number of groups: 15
group sizes that occur: [1, 2]
groups of size 1: ['AA', 'BB', 'CC', 'DD', 'EE']
right: 10 groups of size 2 + 5 groups of size 1 = 15
```

The wrong answer, 12.5, is not a whole number, so it cannot be a count. That is how to notice the mistake. The snippet groups the 25 ordered pairs by the two letters they contain: `sorted(first + second)` puts the two letters in alphabetical order, so `BA` and `AB` get the same key `AB`. `groups.get(key, 0) + 1` reads the current tally for that key (0 if the key is new) and adds one. The groups have two different sizes: the pair AA has only one order. The repair is to split into cases with uniform group size: 20 ordered pairs of two different letters give `20/2 = 10` groups, the 5 doubles give 5 groups, and `10 + 5 = 15`.

#### Idea 3: the factorial form

**Say it aloud.** `C(n,k) = n!/[k!(n−k)!]`: "n choose k equals n factorial, divided by the product of k factorial and the factorial of n minus k." By meaning: "arrange all n items in a row, call the first k 'chosen'; then forget the order inside the chosen k and the order inside the other n − k."

**How to think about it.** The formula follows from two earlier ones by substitution: `C(n,k) = P(n,k)/k!` and `P(n,k) = n!/(n−k)!`. Its domain is integers `0 ≤ k ≤ n`. The substitution and division are separate steps:

1. `C(n,k) = [n!/(n−k)!]/k!`. (Substitute the ordered-count formula.)
2. `= [n!/(n−k)!] × (1/k!)`. (Dividing by nonzero k! means multiplying by its reciprocal.)
3. `= n!/[(n−k)! × k!]`. (Multiply the numerators and the denominators.)
4. `= n!/[k!(n−k)!]`. (Reorder the denominator factors.)

For calculation by hand the falling product over `k!` is shorter and has smaller numbers: `C(5,2) = (5 × 4)/(2 × 1)`.

**By hand, every step.** `C(5,3)`, two ways.

Falling product:

1. `C(5,3) = P(5,3)/3!`. (Idea 2 with n = 5, k = 3.)
2. `P(5,3) = 5 × 4 × 3`. Three factors, the last is `5 − 3 + 1 = 3`. (Falling product.)
3. `5 × 4 = 20`. (Multiplication fact.)
4. `20 × 3 = 60`. (Multiplication fact.)
5. `3! = 3 × 2 × 1 = 6`. (Definition of factorial.)
6. `60 / 6 = 10`. (Division fact.)

Factorial form:

1. `C(5,3) = 5!/(3! × (5−3)!)`. (Formula.)
2. `5 − 3 = 2`. (Subtraction.)
3. `5! = 120`, `3! = 6`, `2! = 2`. (Computed in the previous part.)
4. Denominator: `6 × 2 = 12`. (Multiplication fact.)
5. `120 / 12 = 10`. (Division fact.)

Check by a different route: choosing which 3 of 5 people are in is the same as choosing which 2 are out, so `C(5,3)` must equal `C(5,2) = 10` (Idea 4). It does.

#### Idea 4: boundary cases and symmetry

**Say it aloud.** `C(n,0) = C(n,n) = 1`: "n choose zero equals n choose n equals one." By meaning: "there is one way to choose nothing and one way to choose everything." For integers `0 ≤ k ≤ n`, `C(n,k) = C(n,n−k)`: "n choose k equals n choose the quantity n minus k." By meaning: "choosing the k items to take is the same decision as choosing the n − k items to leave."

**How to think about it.**

1. *`C(n,0) = 1`, not 0.* The empty subset is a subset. One subset has size zero.
2. *Symmetry as a pairing.* Assume `0 ≤ k ≤ n`, as in the original factorial formula. Match each k-element subset S with its **complement**, the set of items not in S, which has n − k elements. Different subsets have different complements, and every (n − k)-element subset is the complement of exactly one k-element subset. A matching like this, one to one with nothing left over on either side, shows that the two collections have the same size without counting either.
3. *k > n.* No subset of size k exists, so the count is 0. Neither the factorial form nor the symmetry rule above applies there: `n − k` is negative. For example, `C(5,6) = 0`, but `C(5,−1)` is outside this lesson's domain; `math.comb(5,-1)` raises `ValueError`.
4. *A use of symmetry.* `C(100, 98)` looks hard. It equals `C(100, 2) = (100 × 99)/2 = 4950`.

**In Python, line by line.**

<!-- run:019-08 -->
```python
import math
from itertools import permutations, combinations

people = "ABCDE"
ordered = ["".join(p) for p in permutations(people, 2)]
print("ordered:", len(ordered))

groups = {}
for pair in ordered:
    key = "".join(sorted(pair))
    groups.setdefault(key, []).append(pair)

for key in groups:
    print(key, "<-", groups[key])
print("groups:", len(groups), "| every group has size", {len(g) for g in groups.values()})

print("P(5,2) / 2!      =", math.perm(5, 2) // math.factorial(2))
print("5! / (2! 3!)     =", math.factorial(5) // (math.factorial(2) * math.factorial(3)))
print("math.comb(5, 2)  =", math.comb(5, 2))
print("combinations     =", len(list(combinations(people, 2))))
print("symmetry: C(5,3) =", math.comb(5, 3), "and C(100,98) =", math.comb(100, 98), "= C(100,2) =", math.comb(100, 2))
print("boundary: C(5,0), C(5,5), C(5,6) =", math.comb(5, 0), math.comb(5, 5), math.comb(5, 6))
```
<!-- out:019-08 -->
```text
ordered: 20
AB <- ['AB', 'BA']
AC <- ['AC', 'CA']
AD <- ['AD', 'DA']
AE <- ['AE', 'EA']
BC <- ['BC', 'CB']
BD <- ['BD', 'DB']
BE <- ['BE', 'EB']
CD <- ['CD', 'DC']
CE <- ['CE', 'EC']
DE <- ['DE', 'ED']
groups: 10 | every group has size {2}
P(5,2) / 2!      = 10
5! / (2! 3!)     = 10
math.comb(5, 2)  = 10
combinations     = 10
symmetry: C(5,3) = 10 and C(100,98) = 4950 = C(100,2) = 4950
boundary: C(5,0), C(5,5), C(5,6) = 1 1 0
```

- `ordered` holds the 20 ordered pairs as two-letter texts.
- `groups = {}` starts an empty dictionary. It will map each subset (written as its two letters in alphabetical order) to the list of ordered pairs that describe it.
- `key = "".join(sorted(pair))`: `sorted("BA")` returns the list `['A', 'B']`, and `join` glues it back into `"AB"`. So `"AB"` and `"BA"` receive the same key.
- `groups.setdefault(key, [])` returns the list stored under `key`, first storing an empty list if the key is new. `.append(pair)` then adds the current pair to that list. Say: "get the group for this key, creating it if needed, and append the pair."
- The loop over `groups` prints 10 lines, each with exactly two ordered pairs.
- `{len(g) for g in groups.values()}` is the set of group sizes. It prints `{2}`: one size only. That is the hypothesis of the division, checked.
- The next four lines compute the same number four ways: ordered count over `2!`, the factorial form, the library function `math.comb`, and a count of the subsets that `combinations` produces.
- The last two lines check the symmetry and the three boundary cases.

#### Idea 5: arrangements when letters repeat

**Say it aloud.** `n!/(n₁! n₂! ... n_m!)`: "n factorial divided by the product of n sub one factorial, n sub two factorial, and so on up to n sub m factorial." By meaning: "arrange n labelled items, then divide by the number of ways to shuffle each group of identical items among its own positions." For AAB: "three factorial divided by the product of two factorial and one factorial, which is three." This count is a **multinomial coefficient** when the nonnegative integer group sizes sum to n. It also counts assignments of n distinct items to named groups with those sizes: each item position receives its group's letter.

**How to think about it.**

1. *What kind of object is one outcome?* A string as it is displayed. Two strings are the same outcome when they look the same.
2. *What is the trick?* Make the identical letters temporarily different with labels (A₁, A₂), count arrangements of the labelled letters with a factorial, then ask how many labelled arrangements show the same string once the labels are erased.
3. *Is the group size uniform?* Yes: every displayed string comes from `n₁! × n₂! × ... × n_m!` labelled arrangements, because each group of identical letters can be shuffled among its own positions independently. For every order of the first group, every order of the next group is available: the multiplication rule gives the product of factorials. So the division is allowed.
4. *What does it reduce to?* With two groups of sizes k and n − k the formula is `n!/(k!(n−k)!) = C(n,k)`. Choosing a subset is the same as arranging k letters "in" and n − k letters "out".

**By hand, every step.** Arrangements of AAB.

1. Label the letters: A₁, A₂, B. They are now three distinct items. (Temporary labels.)
2. Arrangements of three distinct items: `3! = 6`. They are A₁A₂B, A₂A₁B, A₁BA₂, A₂BA₁, BA₁A₂, BA₂A₁. (Factorial; listing.)
3. Erase the labels: AAB, AAB, ABA, ABA, BAA, BAA. (Erasing.)
4. Each displayed string appears `2! = 2` times, once per order of the two A labels. The single B contributes `1! = 1`. (Uniform group size 2 × 1 = 2.)
5. Count `= 6/(2 × 1)`. (Equal groups.)
6. `6/2 = 3`. (Division fact.)
7. Check by a different route: a string of two A's and one B is fixed by the position of B. B can be first, second or third: 3 strings.

Now work original exercise 4, AABB, where both letter types repeat.

1. Label all four letters: A₁, A₂, B₁, B₂. There are `4! = 24` orders.
2. Fix the displayed string AABB. Its two A positions admit A₁A₂ or A₂A₁: 2 orders.
3. For each A order, the B positions admit B₁B₂ or B₂B₁: another 2 choices.
4. List the four representatives: A₁A₂B₁B₂, A₁A₂B₂B₁, A₂A₁B₁B₂, A₂A₁B₂B₁. By the multiplication rule the count is `2! × 2! = 4`.
5. Every displayed string has the same four representatives, even when A's and B's interleave. Divide: `24/4 = 6` distinct strings.
6. Check independently by choosing the A positions: `C(4,2) = 6`. The B positions are then fixed.

**In Python, line by line.**

<!-- run:019-09 -->
```python
import math
from itertools import permutations

word = "AAB"
labelled = list(permutations(word))
print("labelled arrangements:", len(labelled))
print(["".join(t) for t in labelled])
distinct = sorted(set("".join(t) for t in labelled))
print("distinct strings:", distinct, len(distinct))
print("formula 3!/(2! 1!) =", math.factorial(3) // (math.factorial(2) * math.factorial(1)))

labelled_four = list(permutations(["A1", "A2", "B1", "B2"]))
representatives = [t for t in labelled_four if "".join(letter[0] for letter in t) == "AABB"]
print("AABB representatives:", representatives)
print("AABB labelled:", len(labelled_four), "per displayed string:", len(representatives))
print("AABB distinct:", sorted(set("".join(t) for t in permutations("AABB"))))

word = "BANANA"
counts = {letter: word.count(letter) for letter in sorted(set(word))}
print(counts)
denominator = 1
for letter in counts:
    denominator = denominator * math.factorial(counts[letter])
print("formula 6!/(3! 1! 2!) =", math.factorial(len(word)), "/", denominator, "=", math.factorial(len(word)) // denominator)
print("enumerated:", len(set(permutations(word))))
```
<!-- out:019-09 -->
```text
labelled arrangements: 6
['AAB', 'ABA', 'AAB', 'ABA', 'BAA', 'BAA']
distinct strings: ['AAB', 'ABA', 'BAA'] 3
formula 3!/(2! 1!) = 3
AABB representatives: [('A1', 'A2', 'B1', 'B2'), ('A1', 'A2', 'B2', 'B1'), ('A2', 'A1', 'B1', 'B2'), ('A2', 'A1', 'B2', 'B1')]
AABB labelled: 24 per displayed string: 4
AABB distinct: ['AABB', 'ABAB', 'ABBA', 'BAAB', 'BABA', 'BBAA']
{'A': 3, 'B': 1, 'N': 2}
formula 6!/(3! 1! 2!) = 720 / 12 = 60
enumerated: 60
```

- `permutations(word)` with no second argument arranges all the characters. It treats characters as different when they sit at different positions of `word`, even if they are equal. So it behaves like the labelled letters: it produces 6 tuples for `"AAB"`, and the printout shows each string twice.
- `set(...)` keeps one copy of each distinct text; `sorted` puts them in alphabetical order. Three remain.
- `labelled_four` lists all 24 orders of four distinct labels. The comprehension for `representatives` erases each label's digit with `letter[0]` and keeps the four orders displaying AABB. The next lines print the group size and all six distinct strings.
- `{letter: word.count(letter) for letter in sorted(set(word))}` is a **dictionary comprehension**. For each distinct letter it stores how many times the letter occurs in the word. For BANANA it holds A: 3, B: 1, N: 2.
- The loop multiplies the factorials of those counts: `3! × 1! × 2! = 6 × 1 × 2 = 12`.
- `math.factorial(len(word)) // denominator` is `720 // 12 = 60`.
- `len(set(permutations(word)))` builds all 720 labelled arrangements and keeps the distinct ones. It also prints 60. The formula and the enumeration agree.

**Why a researcher cares.** Binomial coefficients supply counts for statistical methods such as the **sign test**, which compares two methods on paired cases by counting how often their score difference is positive or negative. [Math 4B of the main tutorial](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md) explains that test and uses `math.comb(20, k)` to count patterns with k correct answers among 20 questions in a separate accuracy calculation. Mixing up ordered selections and subsets overcounts those patterns by a factor of `k!` and can distort the probabilities built from them.

Two terms preview the statistical use. A **p-value** is the probability, under a stated baseline claim and sampling assumptions, of a test statistic at least as extreme as the one observed. The baseline claim is called the **null hypothesis**; a **test statistic** is a number calculated from the data, such as the number of positive differences. A p-value is not the probability that the baseline claim is true. A **confidence interval** is a range calculated from sample data by a procedure designed to contain the fixed unknown quantity, such as true accuracy, in a stated fraction of repeated samples under its assumptions. That repeated-sample fraction is its **coverage**. Incorrect pattern counts can corrupt a p-value or a calculation of interval coverage. Math 4B develops these ideas; here the task is to count the patterns correctly.

The same count sizes experiments: a model with 144 attention heads has `C(144,2) = 10,296` pairs of heads, so an **ablation study** of all pairs needs that many runs: switch off each pair of heads in turn and measure how the model's score changes.

## Splitting by a distinguished item gives Pascal recurrence

Choose a k-element subset from n items, distinguishing the last item. A subset either excludes it, choosing k of the other n−1, or includes it, choosing k−1 of the others. These cases are disjoint and exhaustive:

```text
C(n,k)=C(n−1,k)+C(n−1,k−1), 1≤k≤n−1.
```

For C(5,2), this gives `C(4,2)+C(4,1)=6+4=10`. Along with the boundary ones, the recurrence constructs Pascal's triangle. The recurrence is a proof by cases, not merely a numerical pattern inferred from a table.

### Step by step: a proof by cases, slowed down

This part slows down three things: (1) the proof of the recurrence, with every hypothesis marked where it is used, (2) the same identity by algebra, as an independent route, (3) building Pascal's triangle from it.

A **recurrence** (lesson 015) is a rule that computes a term from earlier terms. Here the "terms" are the numbers `C(n,k)`, and the rule computes row n from row n − 1.

#### Idea 1: the proof

**Say it aloud.** `C(n,k) = C(n−1,k) + C(n−1,k−1)`: "n choose k equals n minus one choose k, plus n minus one choose k minus one." By meaning: "the k-element subsets of n items are of two kinds: those that leave out the last item and those that contain it." Say which kind each term counts: the first term counts the subsets *without* the distinguished item, the second those *with* it.

**How to think about it.**

1. *What kind of statement is this?* An identity between counts, claimed for all integers n and k with `1 ≤ k ≤ n − 1`. It is a theorem, not an observation from a table.
2. *What proof method?* A **proof by cases** (an argument that splits all possibilities into cases and handles each case separately) combined with the addition rule: split one collection into disjoint parts that together cover it, count each part, add.
3. *What must be checked for a split?* Two things. The cases are **disjoint**: no subset is in both. The cases are **exhaustive**: every subset is in one of them. Without the first the sum is too large; without the second it is too small.
4. *What is the smallest example?* n = 2, k = 1: `C(2,1) = C(1,1) + C(1,0) = 1 + 1 = 2`. The two one-element subsets of {x, y} are {x}, which leaves out y, and {y}, which contains y.

The proof, restated slowly.

- **To show.** For integers n and k with `1 ≤ k ≤ n − 1`: `C(n,k) = C(n−1,k) + C(n−1,k−1)`.
- **May be assumed.** The definition of `C(m,j)` as the number of j-element subsets of an m-element set, for `0 ≤ j ≤ m`. The addition rule for disjoint sets.
- **Step 1.** Take a set of n distinct items and name one of them, say the last, x. This is possible because `n ≥ 2`, which follows from `1 ≤ k ≤ n − 1`. Let 𝒮 be the collection of all k-element subsets. By definition `|𝒮| = C(n,k)`.
- **Step 2.** Every subset S in 𝒮 either does not contain x or contains x. A statement and its negation cannot both hold, so the two cases are disjoint. One of them always holds, so they are exhaustive. (Logic of "x ∈ S" and "x ∉ S", lesson 009.)
- **Step 3, case "x ∉ S".** Such an S is a k-element subset of the other n − 1 items, and every k-element subset of those n − 1 items is such an S. So this case contains `C(n−1,k)` subsets. *Hypothesis used:* `k ≤ n − 1`, so that a k-element subset of n − 1 items is within the domain `0 ≤ k ≤ n − 1` of the definition.
- **Step 4, case "x ∈ S".** Remove x from S. What remains is a (k − 1)-element subset of the other n − 1 items. Conversely, adding x to any (k − 1)-element subset of the other items gives a k-element subset that contains x. Removing and adding x undo each other, so the two collections are matched one to one, and this case contains `C(n−1,k−1)` subsets. *Hypothesis used:* `k ≥ 1`, so that `k − 1 ≥ 0` is a legal subset size.
- **Step 5.** By the addition rule for disjoint, exhaustive cases, `|𝒮| = C(n−1,k) + C(n−1,k−1)`. With step 1 this is the claim.

*What happens outside `1 ≤ k ≤ n − 1`?* For k = 0 the term `C(n−1,−1)` has no meaning as a count of subsets, so the recurrence is not used; `C(n,0) = 1` is known directly. For k = n ≥ 1 the argument still works if `C(n−1,n)` is read as 0 (no n-element subset of n − 1 items exists): `C(n,n) = 0 + C(n−1,n−1) = 1`. The original text states the range where both terms are ordinary binomial coefficients.

**By hand, every step.** `C(5,2)` with the five items A, B, C, D, E and the distinguished item E.

1. List all 2-element subsets: AB, AC, AD, AE, BC, BD, BE, CD, CE, DE. (Each written once, letters in alphabetical order.) There are 10.
2. Case "E not in the subset": AB, AC, AD, BC, BD, CD. Count: 6. (Sorting the list.)
3. These are exactly the 2-element subsets of {A, B, C, D}, and `C(4,2) = (4 × 3)/2 = 6`. (Previous part.)
4. Case "E in the subset": AE, BE, CE, DE. Count: 4. (Sorting the list.)
5. Remove E from each: A, B, C, D. These are exactly the 1-element subsets of {A, B, C, D}, and `C(4,1) = 4`. (Matching.)
6. `6 + 4 = 10`. (Addition rule; the cases are disjoint and exhaustive.)
7. Check by a different route: `C(5,2) = (5 × 4)/2 = 10` from the product formula.

#### Idea 2: the same identity by algebra

**How to think about it.** A counting proof and an algebraic proof are independent routes to one statement. If both succeed, a slip in either is unlikely. The algebra uses only the factorial form and the fact `m! = m × (m−1)!`.

**By hand, every step.** Start from the right-hand side and reach the left. Assume `1 ≤ k ≤ n − 1`, so that every factorial below has a nonnegative argument.

1. `C(n−1,k) = (n−1)!/[k!(n−1−k)!]`. (Factorial form with n − 1 in place of n.)
2. `C(n−1,k−1) = (n−1)!/[(k−1)!(n−k)!]`. (Factorial form with n − 1 and k − 1; note `(n−1) − (k−1) = n − k`.)
3. The common denominator will be `k!(n−k)!`. For the first fraction, multiply numerator and denominator by `(n−k)`, which is nonzero because `k ≤ n − 1`: the denominator becomes `k!(n−k)(n−1−k)! = k!(n−k)!`. (Using `m! = m(m−1)!` with m = n − k.)
4. So `C(n−1,k) = (n−1)!(n−k)/[k!(n−k)!]`. (Result of step 3.)
5. For the second fraction, multiply numerator and denominator by k, which is nonzero because `k ≥ 1`: the denominator becomes `k(k−1)!(n−k)! = k!(n−k)!`. (Using `m! = m(m−1)!` with m = k.)
6. So `C(n−1,k−1) = (n−1)! k/[k!(n−k)!]`. (Result of step 5.)
7. Add the two fractions, which now have the same denominator: `[(n−1)!(n−k) + (n−1)! k]/[k!(n−k)!]`. (Adding fractions, lesson 004.)
8. Factor `(n−1)!` out of the numerator: `(n−1)! [(n−k) + k]`. (Distributive law.)
9. `(n−k) + k = n`. (Cancelling −k and +k.)
10. `(n−1)! × n = n!`. (Using `m! = m(m−1)!` with m = n.)
11. The sum is `n!/[k!(n−k)!] = C(n,k)`. (Factorial form.)

Check with numbers, n = 5 and k = 2: step 4 gives `4! × 3/(2! × 3!) = 72/12 = 6`, step 6 gives `4! × 2/(2! × 3!) = 48/12 = 4`, and `6 + 4 = 10 = 5!/(2! × 3!) = 120/12`.

#### Idea 3: Pascal's triangle

**Say it aloud.** "Row n, position k of Pascal's triangle is n choose k. Rows and positions both start at zero." By meaning: "each entry counts subsets, and each inner entry is the sum of the two entries above it."

**How to think about it.** The triangle is the recurrence drawn as a table. The ones on both edges are the boundary cases `C(n,0) = C(n,n) = 1`. An inner entry in row n, position k has the entries of row n − 1 at positions k − 1 and k above it. Count rows and positions from 0: the row that reads 1, 5, 10, 10, 5, 1 is row 5, and its entry 10 at position 2 is `C(5,2)`.

**Picture.**

![Pascal's triangle for rows zero to six. The entries 4 and 6 of row four are highlighted with arrows pointing down to the entry 10 of row five.](../../figures/019_pascal_triangle.png)

Look first at the orange 10 in row n = 5 and follow the two arrows backwards to the blue 4 and the blue 6 in row n = 4. The labels say what each one counts: 4 subsets that include the last item, 6 that exclude it. The row labels on the left give n; the position k counts from 0 at the left end of each row. The highlighted entries have a thick outline as well as a colour. Conclude that the picture is the proof by cases for one entry, and then test another entry yourself: 20 in row 6 is `10 + 10`.

**In Python, line by line.**

<!-- run:019-10 -->
```python
import math
from itertools import combinations

rows = [[1]]
for n in range(1, 7):
    previous = rows[n - 1]
    row = [1]
    for k in range(1, n):
        row.append(previous[k] + previous[k - 1])
    row.append(1)
    rows.append(row)

for n, row in enumerate(rows):
    print(n, row)

print("same as math.comb:", all(rows[n][k] == math.comb(n, k) for n in range(7) for k in range(n + 1)))

subsets = ["".join(s) for s in combinations("ABCDE", 2)]
without_E = [s for s in subsets if "E" not in s]
with_E = [s for s in subsets if "E" in s]
print("without E:", without_E, len(without_E), "= C(4,2) =", math.comb(4, 2))
print("with E:   ", with_E, len(with_E), "= C(4,1) =", math.comb(4, 1))
print("total:", len(without_E) + len(with_E), "= C(5,2) =", math.comb(5, 2))
```
<!-- out:019-10 -->
```text
0 [1]
1 [1, 1]
2 [1, 2, 1]
3 [1, 3, 3, 1]
4 [1, 4, 6, 4, 1]
5 [1, 5, 10, 10, 5, 1]
6 [1, 6, 15, 20, 15, 6, 1]
same as math.comb: True
without E: ['AB', 'AC', 'AD', 'BC', 'BD', 'CD'] 6 = C(4,2) = 6
with E:    ['AE', 'BE', 'CE', 'DE'] 4 = C(4,1) = 4
total: 10 = C(5,2) = 10
```

- `rows = [[1]]` is a list that holds one list, row 0 of the triangle, which is `[1]`.
- `for n in range(1, 7):` builds rows 1 to 6 in turn.
- `previous = rows[n - 1]` names the row above. Square brackets with a number select an entry of a list by position, counting from 0.
- `row = [1]` starts the new row with the left boundary `C(n,0) = 1`.
- `for k in range(1, n):` visits the inner positions 1, ..., n − 1. That is the range `1 ≤ k ≤ n − 1` of the theorem. For n = 1 the range is empty and the loop body does not run.
- `row.append(previous[k] + previous[k - 1])` is the recurrence: `C(n−1,k) + C(n−1,k−1)`. `append` adds one entry at the end of the list.
- `row.append(1)` adds the right boundary `C(n,n) = 1`, and `rows.append(row)` stores the finished row.
- `enumerate(rows)` produces pairs (position, entry), so the print shows each row with its number.
- `all(...)` returns `True` only if every comparison inside is true. It compares all 28 entries with `math.comb`.
- The last lines split the ten 2-element subsets by whether they contain E, the split of the proof.

**Common mistake.** Applying the recurrence at the edge k = 0. The formula then asks for position k − 1 = −1 of the row above. In mathematics that is outside the domain. In Python it is worse: a negative position does not fail, it counts from the *end* of the list, so `previous[-1]` is the last entry. The program runs and prints wrong numbers.

<!-- run:019-11 -->
```python
previous = [1, 3, 3, 1]

wrong = []
for k in range(0, 4):
    wrong.append(previous[k] + previous[k - 1])
    print("k =", k, "reads positions", k, "and", k - 1, "->", previous[k], "+", previous[k - 1])
print("wrong row 4:", wrong)
print("previous[-1] is", previous[-1])

right = [1]
for k in range(1, 4):
    right.append(previous[k] + previous[k - 1])
right.append(1)
print("right row 4:", right)
```
<!-- out:019-11 -->
```text
k = 0 reads positions 0 and -1 -> 1 + 1
k = 1 reads positions 1 and 0 -> 3 + 1
k = 2 reads positions 2 and 1 -> 3 + 3
k = 3 reads positions 3 and 2 -> 1 + 3
wrong row 4: [2, 4, 6, 4]
previous[-1] is 1
right row 4: [1, 4, 6, 4, 1]
```

`previous` is row 3. The first loop starts at k = 0, outside the range of the theorem. Its first pass reads positions 0 and −1, and position −1 is the *last* entry, 1, so the left edge becomes `1 + 1 = 2` instead of 1. No error message appears. Notice the mistake by asking, for the first and the last value of every loop index, "which positions do the subscripts read?" and by comparing one row with a known one: row 4 must have five entries and must begin and end with 1; the wrong row has four entries and begins with 2. The repair is the second loop: set the two boundary ones directly and use the recurrence only for `1 ≤ k ≤ n − 1`.

## The binomial theorem counts choices inside a product

Expand `(a+b)^n` for a nonnegative integer n. For n≥1, the expression is a product of n copies of a+b. To produce a term containing k copies of b, select which k of the n factors contribute b; all other factors contribute a. There are C(n,k) such selections:

```text
(a+b)^n = Σ_{k=0}^{n} C(n,k) a^(n−k) b^k.
```

At n=3 the coefficients are 1, 3, 3, 1, yielding `a³+3a²b+3ab²+b³`. A zero exponent contributes the constant polynomial factor one, including when its base is zero. At n=0 both sides denote the constant polynomial one. This is an explicitly stated polynomial convention, rather than a limit involving two changing quantities.

Taking a=b=1 gives `Σ C(n,k)=2^n`, counting all subsets. Independently, each item is either included or excluded, giving two choices at each of n positions. Two arguments leading to the same result often reveal useful structure.

### Step by step: choose a or b from every factor

This part slows down four ideas: (1) what expanding a product means, (2) why the coefficient is a count of selections, (3) the formula with its sum sign, including n = 0, (4) the special case a = b = 1.

#### Idea 1: expanding a product means choosing one term from each factor

**Say it aloud.** `(a+b)^n`: "a plus b, all to the power n" or "the quantity a plus b, to the n". By meaning: "the product of n copies of the sum a plus b." Do NOT say "a plus b to the n" without a pause or the word "quantity", because that is heard as `a + b^n`.

**How to think about it.**

1. *What kind of object?* A **polynomial** in the two letters a and b (lesson 011): a sum of terms, each a number times powers of a and b. **Expanding** means rewriting the product as that sum. A **coefficient** is the number in front of a term, such as the 3 in `3a²b`.
2. *What is the tool?* The distributive law, `x(y+z) = xy + xz` (lesson 007). Applied until no brackets remain, it produces every way of taking one term from each factor.
3. *What is fixed and what varies?* n is a fixed natural number. a and b are any numbers; the identity holds for all of them.
4. *Smallest example?* n = 1: `(a+b)¹ = a + b`, coefficients 1 and 1.

**By hand, every step.** Expand `(a+b)²`.

1. `(a+b)² = (a+b)(a+b)`. (Definition of a square.)
2. `= (a+b)a + (a+b)b`. (Distributive law: the first bracket multiplies each term of the second.)
3. `= aa + ba + ab + bb`. (Distributive law again, in each product.)
4. There are `2 × 2 = 4` terms: one for each way to choose a or b from the first factor and a or b from the second. (Multiplication rule.)
5. `ba = ab`. (Commutative law of multiplication.)
6. `= aa + ab + ab + bb = a² + 2ab + b²`. (Collect the two equal terms; write `aa` as `a²`.)
7. Check with numbers, a = 3 and b = 2: the left side is `(3+2)² = 5² = 25`. The right side is `9 + 2 × 6 + 4 = 9 + 12 + 4 = 25`.

**Picture.**

![A square of side five split into a three by three square, two three by two rectangles and a two by two square, with their areas 9, 6, 6 and 4.](../../figures/019_binomial_square.png)

Look first at the whole square: its side is `a + b = 3 + 2 = 5` units, so its area is `(a+b)² = 25` square units. Then look at the four parts. The horizontal axis is width and the vertical axis is height, both in the same unit. The plain blue square is `a × a = 9`, the dotted orange square is `b × b = 4`, and the two striped yellow rectangles are `a × b = 6` and `b × a = 6`. The four parts correspond to the four terms `aa`, `ab`, `ba`, `bb` of step 3. Conclude that the coefficient 2 in `2ab` is a count: two of the four parts have one side a and one side b.

**Common mistake.** Writing `(a+b)² = a² + b²`. It drops the two striped rectangles.

<!-- run:019-12 -->
```python
a, b = 3, 2
print("(a + b)**2       =", (a + b) ** 2)
print("a**2 + b**2      =", a**2 + b**2)
print("missing 2*a*b    =", 2 * a * b)
print("a**2 + 2ab + b**2 =", a**2 + 2 * a * b + b**2)
print("equal when b = 0:", (5 + 0) ** 2 == 5**2 + 0**2)
```
<!-- out:019-12 -->
```text
(a + b)**2       = 25
a**2 + b**2      = 13
missing 2*a*b    = 12
a**2 + 2ab + b**2 = 25
equal when b = 0: True
```

With a = 3 and b = 2 the wrong formula gives 13 and the true value is 25; the difference is the middle term 12. Notice the mistake by testing any formula with two nonzero numbers before trusting it. The last line shows why the mistake survives casual testing: when one of the numbers is zero, the middle term vanishes and the wrong formula gives the right value. A test that uses 0 or 1 tests very little.

#### Idea 2: the coefficient is the number of ways to pick which factors give b

**Say it aloud.** "The coefficient of a to the n minus k times b to the k is n choose k." By meaning: "of the n factors, choose the k that contribute b; the other n − k contribute a."

**How to think about it.**

1. *What is one outcome?* One term of the fully expanded product before collecting: a string of n letters, each a or b, the i-th letter being the choice from the i-th factor. There are `2^n` such strings (previous section).
2. *Which strings collect into the same term?* Those with the same number k of b's, because multiplication is commutative: `aab = aba = baa = a²b`.
3. *How many strings have exactly k b's?* Choose which k of the n positions hold b: `C(n,k)`. The positions are distinct and their order does not matter, so this is a subset count.
4. *What is it NOT saying?* It does not say that a and b must be positive or whole. They may be any numbers, negative or fractional. It does require that the exponent n is a natural number, and that `ab = ba`.

**By hand, every step.** Expand `(a+b)³` by listing choices.

1. The product is `(a+b)(a+b)(a+b)`: three factors. (Definition of a cube.)
2. Choosing a or b from each factor gives `2³ = 8` strings: aaa, aab, aba, abb, baa, bab, bba, bbb. (Multiplication rule; the list is in the order of three-bit strings with a for 0 and b for 1.)
3. Zero b's: aaa. One string. `C(3,0) = 1`. Term: `a³`.
4. One b: aab, aba, baa. Three strings. `C(3,1) = 3`. Term: `3a²b`.
5. Two b's: abb, bab, bba. Three strings. `C(3,2) = 3`. Term: `3ab²`.
6. Three b's: bbb. One string. `C(3,3) = 1`. Term: `b³`.
7. Sum: `(a+b)³ = a³ + 3a²b + 3ab² + b³`. (Addition of the collected terms.)
8. Check the count of strings: `1 + 3 + 3 + 1 = 8`. All 8 are used.
9. Check with numbers, a = 2 and b = 3: the left side is `5³ = 125`. The right side is `8 + 3 × 4 × 3 + 3 × 2 × 9 + 27 = 8 + 36 + 54 + 27 = 125`.

#### Idea 3: the formula with the sum sign

**Say it aloud.** `(a+b)^n = Σ_{k=0}^{n} C(n,k) a^(n−k) b^k`: "a plus b, all to the n, equals the sum, for k from zero to n, of n choose k, times a to the n minus k, times b to the k." By meaning: "add up, over every possible number k of b's, the number of ways to place them times the term they produce."

**How to think about it.**

1. *What is k?* The **index of summation** (lesson 015): a counter that takes the values 0, 1, ..., n. It has no value outside the sum.
2. *How many terms?* n + 1, because k runs from 0 to n inclusive. For n = 3 there are 4 terms.
3. *What stays constant in every term?* The exponents add up to n: `(n−k) + k = n`. Every term has n letters, one from each factor. A term whose exponents do not add to n is a sign of a slip.
4. *What about n = 0?* The left side is a product of zero factors, an empty product, which is 1. The right side has one term, k = 0: `C(0,0) a⁰ b⁰ = 1`. Both sides are the constant 1. The text says this is a stated convention for polynomials: `x⁰` means the constant 1, also at x = 0.

**In Python, line by line.**

<!-- run:019-13 -->
```python
import math
from itertools import product

n = 3
tally = {}
for choice in product("ab", repeat=n):
    k = choice.count("b")
    tally[k] = tally.get(k, 0) + 1
    print("".join(choice), "has", k, "b")
print("strings with k b's:", tally)
print("binomial coefficients:", [math.comb(n, k) for k in range(n + 1)])

a, b = 2, 3
for n in range(6):
    terms = [math.comb(n, k) * a ** (n - k) * b**k for k in range(n + 1)]
    print("n =", n, "| terms", terms, "| sum", sum(terms), "| (a+b)**n =", (a + b) ** n)
```
<!-- out:019-13 -->
```text
aaa has 0 b
aab has 1 b
aba has 1 b
abb has 2 b
baa has 1 b
bab has 2 b
bba has 2 b
bbb has 3 b
strings with k b's: {0: 1, 1: 3, 2: 3, 3: 1}
binomial coefficients: [1, 3, 3, 1]
n = 0 | terms [1] | sum 1 | (a+b)**n = 1
n = 1 | terms [2, 3] | sum 5 | (a+b)**n = 5
n = 2 | terms [4, 12, 9] | sum 25 | (a+b)**n = 25
n = 3 | terms [8, 36, 54, 27] | sum 125 | (a+b)**n = 125
n = 4 | terms [16, 96, 216, 216, 81] | sum 625 | (a+b)**n = 625
n = 5 | terms [32, 240, 720, 1080, 810, 243] | sum 3125 | (a+b)**n = 3125
```

- `product("ab", repeat=n)` produces the 8 tuples of choices, one letter per factor.
- `choice.count("b")` counts how many entries of the tuple equal `"b"`. That number is k.
- `tally[k] = tally.get(k, 0) + 1` adds one to the tally for that k. `get(k, 0)` returns the stored tally, or 0 if k has not been seen.
- After the loop `tally` holds 1, 3, 3, 1 under the keys 0, 1, 2, 3. The next line prints the binomial coefficients from `math.comb`: the same four numbers.
- In the second loop, `a ** (n - k)` needs its brackets: without them `a ** n - k` would mean "a to the n, minus k".
- `terms` is the list of the n + 1 terms of the formula for the numbers a = 2, b = 3. `sum(terms)` adds them. The row for n = 3 shows the terms 8, 36, 54, 27 of the hand check.
- The row for n = 0 shows one term, 1, and `(a+b)**0 = 1`.

The same identity can be checked with symbols instead of numbers. SymPy is a Python library for symbolic algebra: it manipulates letters as letters.

<!-- run:019-14 -->
```python
import sympy

a, b, x = sympy.symbols("a b x")
print(sympy.expand((a + b) ** 3))
print(sympy.expand((x + 2) ** 4))
print(sympy.expand((a + b) ** 0))
print("Python integers: 0**0 =", 0**0)
```
<!-- out:019-14 -->
```text
a**3 + 3*a**2*b + 3*a*b**2 + b**3
x**4 + 8*x**3 + 24*x**2 + 32*x + 16
1
Python integers: 0**0 = 1
```

- `sympy.symbols("a b x")` creates three symbols and binds them to the names a, b, x. They are not numbers.
- `sympy.expand(...)` applies the distributive law until no brackets remain and collects equal terms. The first line of output is the cube from the hand calculation, printed in SymPy's own ordering of terms. The second is exercise 6 of this lesson.
- `(a + b) ** 0` is the constant 1.
- The last line records a fact about Python: for integers, `0**0` evaluates to 1. That matches the polynomial convention. It is a convention of the language, documented in the Python standard types reference, not a theorem about limits.

#### Idea 4: setting a = b = 1 counts all subsets

**Say it aloud.** `Σ_{k=0}^{n} C(n,k) = 2^n`: "the sum of n choose k, for k from zero to n, equals two to the n." By meaning: "subsets of every size, added together, are all the subsets."

**How to think about it.** This is a **double-counting proof**: count one collection in two valid ways, then equate the results. Each way counts every outcome once. This differs from the earlier double-counting error, where adding overlapping categories counts some outcomes twice within one total. The collection is all subsets of an n-element set. Way 1: sort the subsets by size k and add the counts, `C(n,0) + C(n,1) + ... + C(n,n)`. Way 2: build a subset by deciding for each item "in" or "out", 2 choices at each of n items, `2^n`. The binomial theorem with a = b = 1 gives the same equation by algebra, because `(1+1)^n = 2^n` and every power of 1 is 1.

**By hand, every step.** n = 4.

1. `C(4,0) = 1`. (Boundary case.)
2. `C(4,1) = 4`. (One item chosen: 4 ways.)
3. `C(4,2) = (4 × 3)/2 = 6`. (Product formula.)
4. `C(4,3) = C(4,1) = 4`. (Symmetry.)
5. `C(4,4) = 1`. (Boundary case.)
6. `1 + 4 = 5`, `5 + 6 = 11`, `11 + 4 = 15`, `15 + 1 = 16`. (Addition, one term at a time.)
7. Check by a different route: `2⁴ = 2 × 2 × 2 × 2 = 16`.

**Why a researcher cares.** When each of n independent trials succeeds or fails, the number of outcome patterns with exactly k successes is `C(n,k)`, the coefficient above; with success chance p each such pattern has probability `p^k (1−p)^(n−k)`, and the binomial theorem with a = 1 − p and b = p is the statement that these probabilities add to `(1−p+p)^n = 1`. Lesson 051 onward builds this properly. [Math 4B of the main tutorial](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md) uses exactly this to compute, with no simulation, how often a confidence interval covers the true accuracy of a model scored on 20 questions. A researcher who cannot produce these terms has to trust a library's interval blindly.

## Complements and constraints

There are `2^5=32` bit strings of length five. Exactly one has no ones, so 31 have at least one one. “At least one” is often easier to count by subtracting “none.” Exactly two ones has C(5,2)=10 strings because choosing their positions determines the entire string. At most two ones has `C(5,0)+C(5,1)+C(5,2)=1+5+10=16`, adding disjoint counts.

If six samples must be split into a labeled training group of four and validation group of two, choose four of six: C(6,4)=15. Choosing the validation group afterward does not add another factor: it is already determined. This count says how many splits exist; it does not imply that all are statistically appropriate. Related records might need to stay together to avoid leakage.

### Step by step: count what is easier, then subtract

This part slows down three ideas: (1) the complement rule for "at least one", (2) "exactly" and "at most" as sums of disjoint cases, (3) a split into groups, where a choice that is already determined adds no factor.

#### Idea 1: the complement rule

**Say it aloud.** `|A| = |U| − |U∖A|`: "the size of A equals the size of U minus the size of U without A." By meaning: "to count the outcomes that have a property, count all outcomes and take away those that lack it." `2⁵ − 1 = 31`: "two to the fifth minus one equals thirty-one."

**How to think about it.**

1. *What kind of objects?* U is the finite set of all outcomes (the "universe" of the problem). A is the subset with the property. `U∖A` is the **complement**: the outcomes in U that are not in A.
2. *Why is it true?* A and its complement are disjoint and together make U. The addition rule gives `|A| + |U∖A| = |U|`. Subtract `|U∖A|` from both sides.
3. *When is it useful?* When the property has many cases and its negation has few. "At least one 1" means one, two, three, four or five ones: five cases. Its negation, "no 1 at all", is one case.
4. *How is "at least one" negated?* As "none". Not as "at most one" and not as "exactly one". Say the negation as a sentence before counting it.

**By hand, every step.** Five-bit strings with at least one 1.

1. All five-bit strings: `2⁵`. (n = 2 symbols, k = 5 positions, reuse allowed.)
2. `2⁵ = 2 × 2 × 2 × 2 × 2 = 32`. (`2, 4, 8, 16, 32`.)
3. Negation of "at least one 1": "no 1". (Logic.)
4. Strings with no 1: every position is 0. That is the single string 00000. Count: 1. (Listing.)
5. `32 − 1 = 31`. (Complement rule.)
6. Check by a different route, adding the five cases: `C(5,1) + C(5,2) + C(5,3) + C(5,4) + C(5,5) = 5 + 10 + 10 + 5 + 1 = 31`.

#### Idea 2: "exactly k", "at most k", "at least k"

**Say it aloud.** "Exactly two ones: five choose two. At most two ones: five choose zero plus five choose one plus five choose two." By meaning: "at most two" is "zero or one or two", three disjoint cases added.

**How to think about it.**

1. *Why is "exactly two ones" a subset count?* A bit string is fixed by the set of positions that hold a 1. Positions are distinct, their order does not matter, and no position is used twice. So the strings with exactly two ones match the 2-element subsets of the 5 positions one to one.
2. *Translate the words into ranges of k.* "At most two": k ≤ 2, so k is 0, 1 or 2. "At least three": k ≥ 3, so k is 3, 4 or 5. "Fewer than two": k < 2, so k is 0 or 1. "More than two": k > 2. Write the list of k values before adding.
3. *Are the cases disjoint?* Yes: a string has one definite number of ones.
4. *What is it NOT saying?* "At most two" includes zero. Forgetting the case k = 0 is the usual slip.

**By hand, every step.** Five-bit strings with at most two ones.

1. Values of k: 0, 1, 2. (Translation of "at most two".)
2. `C(5,0) = 1`. (The string 00000.)
3. `C(5,1) = 5`. (The single 1 can be in any of 5 positions.)
4. `C(5,2) = (5 × 4)/2 = 10`. (Product formula.)
5. `1 + 5 = 6`. (Addition fact.)
6. `6 + 10 = 16`. (Addition fact.)
7. Check by a different route, the complement: "at least three ones" has `C(5,3) + C(5,4) + C(5,5) = 10 + 5 + 1 = 16` strings, and `16 + 16 = 32`, the total. Here the two halves are equal because of the symmetry `C(5,k) = C(5,5−k)`: swapping every 0 and 1 matches strings with k ones to strings with 5 − k ones.

**Picture.**

![A bar chart of the number of five-bit strings with exactly k ones, for k from zero to five: 1, 5, 10, 10, 5, 1. The first three bars are striped.](../../figures/019_bit_strings_by_ones.png)

Look first at the heights printed above the bars: 1, 5, 10, 10, 5, 1. They are row 5 of Pascal's triangle and they add to 32. The horizontal axis is k, the number of ones; the vertical axis is the number of strings with exactly that many. The striped blue bars (k = 0, 1, 2) are "at most two ones" and the plain orange bars (k = 3, 4, 5) are "at least three ones"; the legend states both sums. Conclude that "at least one 1" is every bar except the first, `32 − 1`, and that the chart is symmetric about its middle.

**In Python, line by line.**

<!-- run:019-15 -->
```python
import math
from itertools import product

strings = ["".join(bits) for bits in product("01", repeat=5)]
print("all strings:", len(strings), "first three:", strings[:3], "last:", strings[-1])

by_ones = [0, 0, 0, 0, 0, 0]
for s in strings:
    k = s.count("1")
    by_ones[k] = by_ones[k] + 1
print("strings with k ones, k = 0..5:", by_ones)
print("math.comb(5, k):              ", [math.comb(5, k) for k in range(6)])

at_least_one = [s for s in strings if "1" in s]
at_most_two = [s for s in strings if s.count("1") <= 2]
print("at least one 1:", len(at_least_one), "= 2**5 - 1 =", 2**5 - 1)
print("exactly two 1s:", by_ones[2])
print("at most two 1s:", len(at_most_two), "=", by_ones[0], "+", by_ones[1], "+", by_ones[2])
```
<!-- out:019-15 -->
```text
all strings: 32 first three: ['00000', '00001', '00010'] last: 11111
strings with k ones, k = 0..5: [1, 5, 10, 10, 5, 1]
math.comb(5, k):               [1, 5, 10, 10, 5, 1]
at least one 1: 31 = 2**5 - 1 = 31
exactly two 1s: 10
at most two 1s: 16 = 1 + 5 + 10
```

- `strings` holds all 32 texts from `"00000"` to `"11111"`. `strings[:3]` is the first three and `strings[-1]` is the last; here the negative position is used on purpose.
- `by_ones = [0, 0, 0, 0, 0, 0]` is a list of six tallies, one for each possible number of ones, 0 to 5.
- `k = s.count("1")` counts the characters `"1"` in the text s.
- `by_ones[k] = by_ones[k] + 1` adds one to tally number k. After the loop the list is `[1, 5, 10, 10, 5, 1]`.
- `[s for s in strings if "1" in s]` keeps the strings that contain the character `"1"` somewhere. `"1" in s` is a membership test on text.
- `s.count("1") <= 2` is the translation of "at most two ones".
- Every count is produced by listing, and next to it stands the formula's value. They agree.

**Common mistake.** Negating "at least one" wrongly, or dropping k = 0 from "at most".

<!-- run:019-16 -->
```python
import math

total = 2**5
print("right: at least one 1 = total - none            =", total - math.comb(5, 0))
print("wrong: total - 'exactly one'                    =", total - math.comb(5, 1))
print("right: at most two   = C(5,0) + C(5,1) + C(5,2) =", math.comb(5, 0) + math.comb(5, 1) + math.comb(5, 2))
print("wrong: forgot k = 0  =          C(5,1) + C(5,2) =", math.comb(5, 1) + math.comb(5, 2))
```
<!-- out:019-16 -->
```text
right: at least one 1 = total - none            = 31
wrong: total - 'exactly one'                    = 27
right: at most two   = C(5,0) + C(5,1) + C(5,2) = 16
wrong: forgot k = 0  =          C(5,1) + C(5,2) = 15
```

The wrong values are 27 and 15; the right ones are 31 and 16. Notice the mistake by testing the smallest case in your head: for strings of length 1, "at least one 1" is the single string `1`, and `2¹ − 1 = 1` agrees while `2¹ − C(1,1) = 1` also agrees, so go to length 2: the strings 01, 10, 11 are three, `2² − 1 = 3` is right and `2² − C(2,1) = 2` is wrong. The repair is to write the negation as a sentence ("no 1 at all") and the list of k values ("0, 1, 2") before any arithmetic.

#### Idea 3: a determined choice adds no factor

**Say it aloud.** `C(6,4) = 15`: "six choose four equals fifteen." By meaning: "there are fifteen ways to split six distinct samples into a training group of four and a validation group of two."

**How to think about it.**

1. *What is one outcome?* A **split**: an assignment of each of the 6 samples to one of two *labelled* groups, with 4 in "training" and 2 in "validation". Labelled means the groups have names. Here swapping their contents gives 2 training samples and 4 validation samples, which violates the required sizes. The unequal sizes already distinguish the groups. If both sizes were 3, swapping contents would give another valid labelled split; forgetting the names would identify those two splits. Exercise 7 uses two named groups of the same size, where this distinction matters.
2. *How many free choices are there?* One. Once the training group is chosen, the validation group is whatever remains. A choice with exactly one option contributes a factor of 1.
3. *Check by the other order.* Choose the validation group first: `C(6,2) = 15`, then training is determined. Symmetry `C(6,4) = C(6,2)` says both orders give the same count.
4. *What is it NOT saying?* That all 15 splits are equally good for an experiment. The text warns that related records may need to stay in the same group. A **leak** is information about the validation data reaching training; two near-duplicate records placed on opposite sides of a split are a leak. Counting says how many splits exist. It does not say which are valid.

**By hand, every step.**

1. Choose the training group: 4 of 6 distinct samples, order irrelevant, no reuse. `C(6,4)`. (Subset count.)
2. `C(6,4) = C(6,2)`. (Symmetry; the smaller k is less work.)
3. `C(6,2) = (6 × 5)/(2 × 1)`. (Product formula.)
4. `6 × 5 = 30`. (Multiplication fact.)
5. `30/2 = 15`. (Division fact.)
6. The validation group is the remaining 2 samples: `C(2,2) = 1` way. (Boundary case.)
7. Total `= 15 × 1 = 15`. (Multiplication rule; the second count is 1 in every branch.)
8. Check by a different route, the formula for repeated letters: a split is a string of four T's and two V's, one letter per sample. `6!/(4! × 2!) = 720/(24 × 2) = 720/48 = 15`.

**In Python, line by line.**

<!-- run:019-17 -->
```python
import math
from itertools import combinations

samples = [0, 1, 2, 3, 4, 5]
splits = []
for train in combinations(samples, 4):
    validation = tuple(s for s in samples if s not in train)
    splits.append((train, validation))

print("number of splits:", len(splits), "= C(6,4) =", math.comb(6, 4))
for train, validation in splits[:4]:
    print("train", train, "| validation", validation)

wrong = [(t, v) for t in combinations(samples, 4) for v in combinations(samples, 2)]
disjoint = [(t, v) for t, v in wrong if not set(t) & set(v)]
print("wrong C(6,4) * C(6,2) =", len(wrong))
print("of those, pairs with no shared sample:", len(disjoint))
```
<!-- out:019-17 -->
```text
number of splits: 15 = C(6,4) = 15
train (0, 1, 2, 3) | validation (4, 5)
train (0, 1, 2, 4) | validation (3, 5)
train (0, 1, 2, 5) | validation (3, 4)
train (0, 1, 3, 4) | validation (2, 5)
wrong C(6,4) * C(6,2) = 225
of those, pairs with no shared sample: 15
```

- `samples` is a list of six sample numbers. The numbers are labels, not measurements.
- `for train in combinations(samples, 4):` visits each 4-element subset as a tuple, 15 in all.
- `tuple(s for s in samples if s not in train)` collects the samples that are not in the training tuple. There is no second choice here: the line computes the validation group, it does not choose it.
- `splits.append((train, validation))` stores the pair. The first four printed rows show that the two groups never share a sample and together contain all six.
- `wrong` is the mistake written out: choose the training group and, independently, any 2 samples for validation. That gives `15 × 15 = 225` pairs.
- `set(t) & set(v)` is the set of samples in both groups. An empty set counts as false in a condition, so `not set(t) & set(v)` is true exactly when the groups are disjoint. Only 15 of the 225 pairs pass.

**Common mistake.** Multiplying `C(6,4)` by `C(6,2)`, as if the validation group were chosen from all six samples. The snippet prints 225 for this, of which only 15 are real splits; in the other 210 some sample would be in both groups, which is a leak written into the count itself. Notice it by asking of each factor "from which items is this chosen *after* the earlier choices?" The second group is chosen from the `6 − 4 = 2` remaining samples: `C(2,2) = 1`.

**Why a researcher cares.** Every experiment in machine learning rests on a split of the data, and K-fold cross-validation uses several splits ([Classical ML foundations](../../../tutorial/00_classical_ml_foundations.md) defines it: it "fits a complete candidate on each complementary training subset and averages its held-out fold losses"). The number of possible splits is astronomically larger than the number anyone tries: for 100 examples and 20 held out it is `C(100,20) = 535,983,370,403,809,682,970`. So a reported score is one draw from a very large set of possible splits, and the variation between splits is part of the uncertainty of the result. Treating one split as "the" result, or picking the best of several splits after seeing the scores, are both common ways to report a number that does not hold up.

## Python calculation

Predict the counts before running. `math.factorial`, `math.perm`, and `math.comb` calculate exact integer counts. `itertools.combinations` generates the actual selections without reusing positions; `list` collects them and `len` counts the collection. Enumeration is useful for checking small examples but becomes expensive when the answer is huge. See [Python counting functions](https://docs.python.org/3.14/library/math.html#math.comb) and [itertools combinations](https://docs.python.org/3.14/library/itertools.html#itertools.combinations).

```python
import math
from itertools import combinations

print(math.factorial(5))
print(math.perm(5, 2))
print(math.comb(5, 2))
print(len(list(combinations("ABCDE", 2))))
print(sum(math.comb(5, k) for k in range(6)))
print(math.comb(5, 0), math.comb(5, 6))
```

Expect `120`, `20`, `10`, `10`, `32`, `1 0`. The expression `math.comb(5,k) for k in range(6)` supplies one count per k to `sum`; it is a generator expression, an on-demand sequence of computed values. Repeat the counts with n=0 and explain the single empty selection. Actual values passed to `combinations` are distinguished by position; repeated equal labels can produce equal-looking outputs, so its count is not automatically a count of distinct displayed strings.

### Step by step: the lesson's program, one line at a time

The program of this section is repeated here in the checked format, with its real output, and then walked through. After it come the two experiments the text asks for (n = 0 and repeated labels) and one about cost.

**Say it aloud.** `math.factorial(5)`: "math dot factorial of five", meaning "five factorial". `math.perm(5, 2)`: "math dot perm of five and two", meaning "the number of ordered selections of two from five". `math.comb(5, 2)`: "math dot comb of five and two", meaning "five choose two". `len(list(combinations("ABCDE", 2)))`: read it from the inside out: "the combinations of two characters from the text A B C D E, collected into a list, and the length of that list."

**How to think about it.**

1. *What kind of object does each call return?* `math.factorial`, `math.perm` and `math.comb` return a Python `int`, an exact integer of unlimited size. No rounding takes place, however large the answer.
2. *What does `combinations` return?* Not a list and not a number. It returns an **iterator**: an object that hands out the selections one at a time when asked and then is used up. `list(...)` asks for all of them and stores them.
3. *Formula or enumeration?* The `math` functions compute the count without building any selection, though computing and storing a large integer still costs resources. `combinations` produces selections on demand and retains its input pool and iteration state. Consuming every selection takes time. Collecting them all with `list` also stores every resulting tuple; a loop that only updates a running count does not retain that collection. Distinguish the work of visiting each selection from the memory used to keep them all.
4. *What should be predicted before running?* Six lines: `5!`, `P(5,2)`, `C(5,2)`, the number of listed pairs, `Σ C(5,k)`, and the two boundary values `C(5,0)` and `C(5,6)`.

**By hand, every step.** The prediction, line by line.

1. `5! = 120`. (Computed above: 1, 2, 6, 24, 120.)
2. `P(5,2) = 5 × 4 = 20`. (Two factors.)
3. `C(5,2) = 20/2! = 20/2 = 10`. (Divide out the 2 orders.)
4. The listed pairs number `C(5,2) = 10`. (The enumeration must agree with the formula.)
5. `C(5,0) + C(5,1) + C(5,2) + C(5,3) + C(5,4) + C(5,5) = 1 + 5 + 10 + 10 + 5 + 1`. Partial sums: 1, 6, 16, 26, 31, 32. The total is `32 = 2⁵`. (All subsets of five items.)
6. `C(5,0) = 1` and `C(5,6) = 0`. (One empty subset; no 6-element subset of 5 items.)

**In Python, line by line.**

<!-- run:019-18 -->
```python
import math
from itertools import combinations

print(math.factorial(5))
print(math.perm(5, 2))
print(math.comb(5, 2))
print(len(list(combinations("ABCDE", 2))))
print(sum(math.comb(5, k) for k in range(6)))
print(math.comb(5, 0), math.comb(5, 6))
```
<!-- out:019-18 -->
```text
120
20
10
10
32
1 0
```

- `import math` loads the standard module `math` and binds the name `math` to it. Its functions are then reached with a dot, as in `math.comb`.
- `from itertools import combinations` loads the module `itertools` and binds only the name `combinations`.
- `print(math.factorial(5))` evaluates the call first, giving the integer 120, and then displays it.
- `print(math.perm(5, 2))` displays 20. The first argument is n, the second is k. Swapping them, `math.perm(2, 5)`, gives 0.
- `print(math.comb(5, 2))` displays 10.
- `print(len(list(combinations("ABCDE", 2))))` has three nested calls. `combinations("ABCDE", 2)` creates the iterator; `list` draws its 10 tuples into a list; `len` returns 10.
- `sum(math.comb(5, k) for k in range(6))`: `range(6)` gives k the values 0 to 5. The part inside `sum(...)` is a **generator expression**: it computes `math.comb(5, k)` for one k at a time and hands each value to `sum`, which adds them. Say: "the sum of five choose k, for k in range six."
- `print(math.comb(5, 0), math.comb(5, 6))` displays two values separated by a space: `1 0`.

Now the experiment the text asks for, n = 0, and the warning about repeated labels.

<!-- run:019-19 -->
```python
import math
from itertools import combinations

print("0! =", math.factorial(0))
print("P(0,0) =", math.perm(0, 0), "| C(0,0) =", math.comb(0, 0), "| C(0,1) =", math.comb(0, 1))
print("selections of 0 items from nothing:", list(combinations("", 0)))
print("sum over k of C(0,k):", sum(math.comb(0, k) for k in range(1)))

pairs = list(combinations("AAB", 2))
print("combinations of 'AAB', 2:", pairs, "count", len(pairs))
print("distinct as displayed:   ", sorted(set(pairs)), "count", len(set(pairs)))

it = combinations("ABC", 2)
print("first pass: ", list(it))
print("second pass:", list(it))
```
<!-- out:019-19 -->
```text
0! = 1
P(0,0) = 1 | C(0,0) = 1 | C(0,1) = 0
selections of 0 items from nothing: [()]
sum over k of C(0,k): 1
combinations of 'AAB', 2: [('A', 'A'), ('A', 'B'), ('A', 'B')] count 3
distinct as displayed:    [('A', 'A'), ('A', 'B')] count 2
first pass:  [('A', 'B'), ('A', 'C'), ('B', 'C')]
second pass: []
```

- With n = 0 every count that allows "choose nothing" is 1: `0!`, `P(0,0)`, `C(0,0)`. `C(0,1)` is 0, because no item exists to choose.
- `list(combinations("", 0))` is `[()]`: a list containing one empty tuple. The single empty selection is an actual object that can be printed.
- `range(1)` gives only k = 0, so the sum has one term and equals `1 = 2⁰`: the empty set has one subset, itself.
- `combinations("AAB", 2)` returns three pairs, because it selects *positions* 0-1, 0-2 and 1-2 of the text. Two of the pairs look the same, `('A', 'B')`. The count of distinct displayed pairs is 2. This is the text's warning: the function counts selections of positions, not of distinct labels.
- The last three lines show that an iterator is used up. The first `list(it)` draws all three pairs. The second finds nothing left and prints `[]`. To go through the selections twice, store the list in a name or call `combinations` again.

**Common mistake.** Enumerating to count when the answer is huge, and passing a float where an integer is required.

<!-- run:019-20 -->
```python
import math

n, k = 60, 30
count = math.comb(n, k)
print("C(60,30) =", count)
print("digits:", len(str(count)))
seconds = count / 10**9
years = seconds / (60 * 60 * 24 * 365)
print("years to list them at one billion per second:", round(years, 2))

try:
    math.comb(5, 2.0)
except TypeError as e:
    print(type(e).__name__, "-", e)
print("5 / 1 is the float", 5 / 1, "but 5 // 1 is the int", 5 // 1)
```
<!-- out:019-20 -->
```text
C(60,30) = 118264581564861424
digits: 18
years to list them at one billion per second: 3.75
TypeError - 'float' object cannot be interpreted as an integer
5 / 1 is the float 5.0 but 5 // 1 is the int 5
```

`math.comb(60, 30)` returns its 18-digit answer at once. `len(list(combinations(range(60), 30)))` would have to build that many tuples; even at a billion per second it would take the number of years printed, and no computer has the memory to hold the list. Notice the danger by computing the count with the formula *before* writing any loop over selections. The second half shows a different error: `math.comb` accepts only integers, and `2.0` is a float even though its value is whole. This happens in practice when k was produced by `/`, which always returns a float. The message names the problem; the repair is to compute k with integer division `//` or convert with `int(...)` after checking that the value is whole.

## Mental model

First decide which representations describe the same outcome. Then build outcomes through choices, partition them into disjoint cases, or remove a uniform number of duplicate representations. A decision tree helps explain products; grouping equivalent paths helps explain division. Counting paths blindly fails if different paths describe the same desired object.

## Speaking the language

Say “five factorial,” “five choose two,” “ordered pair,” “unordered subset,” “without replacement,” and “disjoint cases.” Explain whether a number counts sequences, subsets, or assignments to named roles. “Combination” in ordinary speech is broader than its precise mathematical meaning here.

## Translation practice

“Select three distinct records from eight without regard to order” becomes C(8,3), or Python `math.comb(8, 3)`. “Select first, second, and third place” becomes P(8,3). Repair “choose two means n²”: n² permits repetition and distinguishes order, both contrary to a two-element subset.

## Exercises

1. Four shirts and three hats are available. Count outfits, then count ways to choose exactly one item.
2. Count length-four strings over A, B, C with replacement. Count such strings without replacement.
3. Count ways to assign three distinct roles to three different people chosen from six, and ways to choose a three-person committee.
4. Count distinct arrangements of AABB.
5. Count six-bit strings with exactly two ones, at least one one, and at most one one.
6. Expand `(x+2)^4` using binomial coefficients.
7. Count splits of eight distinct records into labeled groups of sizes four, two, and two. Explain why the last group is not chosen independently.
8. Give a counting argument for C(n,1)=n and C(n,n−1)=n for n≥1. Translate the first into Python and identify the empty-set boundary n=0.

## Worked solutions

1. Twelve outfits; seven single-item choices. The first combines independent choices, while the second chooses from disjoint categories.
2. `3⁴=81` with replacement. Zero without replacement because four distinct positions cannot be filled from only three items without reuse.
3. `6×5×4=120` role assignments; `120/3!=20` committees.
4. `4!/(2!2!)=6`. Labeling each A and B temporarily creates four representations per displayed arrangement.
5. C(6,2)=15; `2⁶−1=63`; `C(6,0)+C(6,1)=7`.
6. `x⁴+8x³+24x²+32x+16`. The coefficients multiply powers of two as well as binomial counts.
7. `C(8,4)C(4,2)C(2,2)=70×6×1=420`, also `8!/(4!2!2!)`. Remaining membership determines the last group; the labels distinguish the two groups of size two.
8. There are n singleton choices. A subset missing one item is determined by which of n items is missing. Python `math.comb(n, 1)` counts singleton subsets; when n=0 this is zero, while C(0,0)=1 counts the empty subset.

## Checkpoint

Explain why an n-element set has 2^n subsets, including the empty subset. Then count the nonempty proper subsets: for n≥1 there are `2^n−2`, excluding the empty and full sets. For n=0 those excluded sets coincide, so applying that subtraction blindly gives −1; the actual count is zero. A boundary check must test the reasoning as well as the formula.

[Previous lesson](018_complex_numbers_and_rotations.md) · [Next lesson](020_graphs_and_growth_of_algorithms.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Ask these in order for every counting problem. Write the answers down before any arithmetic.

1. **What is one outcome?** Name its type: a sequence, a set, a string, an assignment of items to labelled groups.
2. **Does order matter?** Would swapping two picks give a different outcome?
3. **May an item be used more than once?**
4. **Are the items distinct?** If some are identical, which arrangements look the same?
5. **How do I build one outcome?** By a fixed number of choices in sequence (then: is the number of options the same after every earlier choice?), or by sorting the outcomes into disjoint cases that cover everything?
6. **Is every outcome produced exactly once?** If every outcome is produced the same number r of times, divide by r. If the numbers differ, split into cases first.
7. **Is the negation easier to count?** Then count everything and subtract.
8. **Do the boundary cases agree with the reasoning?** Try n = 0, k = 0, k = n and k > n. Check the reasoning, not only the formula.
9. **Does a small case agree with a full list?** List every outcome for a case small enough to write out, by hand or with `itertools`, and compare with the formula.
10. **How large is the answer?** Compute it with the formula before writing any loop over outcomes.

### Where this lives in real systems

Each pointer was opened and checked on 2026-12-08.

- **The number of possible outputs of a language model.** [Chapter 10 of the main tutorial](../../../tutorial/10_training_and_inference.md), section 10.8, discusses decoding. There are `V^T` candidate strings of fixed length T when every position allows all V tokens. Exhaustive search becomes impractical for large V and T, but the count alone does not rule out exact search or a shortcut for a model with suitable structure. `greedy_decode` (line 356) and `beam_search` (line 377) in [code/transformer.py](../../../code/transformer.py) reduce the candidates retained; neither generally guarantees the most probable whole sequence.
- **Which positions may attend to which.** `make_causal_mask` in [code/transformer.py](../../../code/transformer.py) (line 254) builds a T by T table that is true where "position i may attend to j <= i". The number of true entries counts ordered pairs (i, j) with j ≤ i. Each unordered pair {a,b} of distinct positions gives exactly one ordered pair with j < i: put the larger index first and the smaller second. Erasing that order recovers the unordered pair, so the match works both ways. There are therefore `C(T,2)` entries strictly below the diagonal, plus T diagonal entries. For T = 5 that is `10 + 5 = 15`. In the grid picture, keep only the striped lower triangle and the diagonal, not both off-diagonal triangles.
- **Exact statistics for experiments.** [Math 4B](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md) uses `math.comb(20, k)` to compute the exact coverage of a confidence interval, and introduces the binomial coefficient for the sign test.
- **Splits of data.** [Classical ML foundations](../../../tutorial/00_classical_ml_foundations.md) defines K-fold cross-validation over complementary training subsets. The number of possible splits is a binomial or multinomial coefficient.
- **Sizing an ablation study.** [Chapter 25](../../../tutorial/25_efficient_attention_and_ssms.md) records that GPT-2 small has 12 heads in each of 12 layers. That is `12 × 12 = 144` heads by the multiplication rule, and problem 6 below counts the pairs and triples.

### A small investigation

**Question.** Of all the subsets of a 100-element set, what fraction have a size close to half, between 45 and 55 elements?

**Prediction (written before running).** There are 101 possible sizes, 0 to 100, and the window 45 to 55 holds 11 of them, about 11 % of the sizes. But the sizes are not equally common: row 5 of Pascal's triangle, 1, 5, 10, 10, 5, 1, is already much larger in the middle. Prediction: more than half of all subsets fall inside the window.

**Method.** The number of subsets of size k is `C(100,k)` and the total is `2^100`. Add `C(100,k)` for k from 45 to 55 and divide by `2^100`, with exact integers and an exact fraction, and convert to a decimal only for display. Repeat for the wider window 40 to 60, and for a set of 10,000 elements with the window of the same relative width, 4,500 to 5,500, to see how the fraction changes with n.

**Criterion (decided before running).** The prediction is confirmed if the first fraction is above 0.5 and refuted otherwise.

<!-- run:019-21 -->
```python
import math
from fractions import Fraction

def fraction_in_window(n, low, high):
    inside = sum(math.comb(n, k) for k in range(low, high + 1))
    return Fraction(inside, 2**n)

for n, low, high in [(100, 45, 55), (100, 40, 60), (10000, 4500, 5500), (10000, 4950, 5050)]:
    f = fraction_in_window(n, low, high)
    sizes = high - low + 1
    print("n =", n, "| sizes", low, "to", high, "(", sizes, "of", n + 1, ")", "| fraction of subsets", round(float(f), 6))

largest = max(range(101), key=lambda k: math.comb(100, k))
print("most common size for n = 100:", largest)
print("C(100,50) / 2**100 =", round(float(Fraction(math.comb(100, 50), 2**100)), 6))
```
<!-- out:019-21 -->
```text
n = 100 | sizes 45 to 55 ( 11 of 101 ) | fraction of subsets 0.728747
n = 100 | sizes 40 to 60 ( 21 of 101 ) | fraction of subsets 0.9648
n = 10000 | sizes 4500 to 5500 ( 1001 of 10001 ) | fraction of subsets 1.0
n = 10000 | sizes 4950 to 5050 ( 101 of 10001 ) | fraction of subsets 0.687505
most common size for n = 100: 50
C(100,50) / 2**100 = 0.079589
```

**Result.** The first fraction is 0.728747, above 0.5, so the prediction is confirmed. Eleven of the 101 possible sizes hold about 73 % of all subsets, and the 21 sizes from 40 to 60 hold about 96 %. For n = 10,000 the window of the same relative width, 45 % to 55 % of n, holds a fraction that prints as 1.0. It is not exactly 1, because subsets of other sizes exist (the empty set is one of them); the remainder is too small to show in six decimals. The last row uses a much narrower window, 50 sizes either side of the middle, which is about 1 % of the possible sizes and still holds about 69 % of the subsets. The most common single size for n = 100 is 50, and it alone accounts for about 8 % of all subsets.

**What would have changed my mind.** A first fraction below 0.5 would have refuted the prediction, and it would have meant that the intuition from row 5 does not carry to row 100. A fraction that *fell* when n grew with the same relative window would have contradicted the idea that subsets concentrate near half size. Neither happened. What this does not show: it is a computation for two values of n, not a proof for all n, and it says nothing about *why* the middle dominates. Lesson 051 onward and the law of large numbers supply the reason.

In the snippet, `def fraction_in_window(n, low, high):` defines a function with three parameters. `range(low, high + 1)` includes `high`, because a range stops before its stop value. `Fraction(inside, 2**n)` is an exact ratio of two integers. `max(range(101), key=lambda k: math.comb(100, k))` returns the k in 0..100 for which `math.comb(100, k)` is largest; `lambda k: ...` is a small unnamed function of k.

### Say it in one minute

"Counting starts with a definition, not a formula: I say what one outcome is, whether order matters, and whether an item can be reused. Then there are two tools. If I build an outcome by a sequence of choices and the number of options at each step does not depend on the earlier choices, I multiply. If I sort the outcomes into cases that do not overlap and cover everything, I add. For at least one symbol, strings of length k over n symbols: n to the k. An empty alphabet has one empty string and no nonempty strings. Ordered selections without reuse, for zero through n picks: multiply k successive descending factors, with an empty product of one for zero picks. This is n factorial divided by the factorial of the quantity n minus k. Unordered subsets: every subset of size k appears k factorial times in the ordered list, so I divide, and get n choose k. Division is only legal because every subset is counted the same number of times. n choose k also satisfies Pascal's rule, by splitting on whether one marked item is in the subset, and it is the coefficient in the expansion of a plus b, all to the n, because a term with k b's comes from choosing which k factors supply the b. Summing n choose k over all k gives two to the n, all subsets. For 'at least one' I count everything and subtract 'none'. And I always test the boundary cases and one small case against a full list, because a formula used outside its domain gives a confident wrong number."

## More practice, fully worked

Try each problem on paper before reading its solution.

### Problem 1 (routine, by hand): or, with overlap

How many integers from 1 to 100 are divisible by 2 or by 5?

**Solution.**

1. One outcome is an integer in the range. Let A be the multiples of 2 and B the multiples of 5. The question asks for `|A∪B|`.
2. `|A|`: the multiples of 2 are 2 × 1, 2 × 2, ..., 2 × 50. So `|A| = 100/2 = 50`.
3. `|B|`: the multiples of 5 are 5 × 1, ..., 5 × 20. So `|B| = 100/5 = 20`.
4. `A∩B`: a number divisible by both 2 and 5 is divisible by 10 (2 and 5 share no factor greater than 1). The multiples of 10 are 10 × 1, ..., 10 × 10. So `|A∩B| = 100/10 = 10`.
5. `|A∪B| = |A| + |B| − |A∩B| = 50 + 20 − 10`.
6. `50 + 20 = 70`, then `70 − 10 = 60`.
7. Check by the complement: the integers divisible by neither 2 nor 5 end in the digit 1, 3, 7 or 9. That is 4 of every 10 consecutive integers, so `4 × 10 = 40` of the 100, and `100 − 40 = 60`.

Answer: 60.

### Problem 2 (routine, by hand): ordered and unordered from the same pool

Seven runners enter a race. (a) In how many ways can gold, silver and bronze be awarded? (b) In how many ways can three runners be picked for a relay team with no roles?

**Solution.**

(a) One outcome is an ordered triple of different runners: order matters (gold is not silver), no reuse.

1. `P(7,3)` has 3 factors, starting at 7; the last is `7 − 3 + 1 = 5`.
2. `P(7,3) = 7 × 6 × 5`.
3. `7 × 6 = 42`.
4. `42 × 5 = 210`.

(b) One outcome is a set of three runners: order does not matter, no reuse.

5. Every set of 3 runners appears `3! = 3 × 2 × 1 = 6` times among the ordered triples, once per way of handing out the three medals among them.
6. `C(7,3) = P(7,3)/3! = 210/6`.
7. `210/6 = 35`.
8. Check with the factorial form: `7!/(3! × 4!) = 5040/(6 × 24) = 5040/144 = 35`.
9. Check with symmetry: `C(7,3) = C(7,4)`, and `C(7,4) = (7 × 6 × 5 × 4)/(4 × 3 × 2 × 1) = 840/24 = 35`.

Answers: (a) 210, (b) 35.

### Problem 3 (find and repair the error)

A student writes: "A door code has four different digits from 0 to 9. The number of codes is `C(10,4) = 210`." Find the error and repair it.

**Solution.**

1. Ask the questions. One outcome is a code, a sequence of four digits that is typed in order. Order matters: 1-2-3-4 opens the door and 4-3-2-1 does not. Reuse is not allowed ("different digits").
2. The student used `C(10,4)`, which counts *sets* of four digits. That treats 1234 and 4321 as one code. This is the error: an unordered count for an ordered object.
3. Each set of four different digits can be typed in `4! = 24` orders, and each order is a different code. So the student's count is too small by the factor 24.
4. Repair: `P(10,4) = 10 × 9 × 8 × 7`. Four factors, the last is `10 − 4 + 1 = 7`.
5. `10 × 9 = 90`, `90 × 8 = 720`, `720 × 7 = 5040`.
6. Check: `210 × 24 = 5040`. The repaired count equals the student's count times the number of orders, as step 3 predicted.

Answer: 5,040 codes. How to notice such an error in general: list two outcomes that differ only in order and ask whether the problem treats them as different.

### Problem 4 (explain aloud)

Explain to a colleague, in under a minute and without writing, why `0! = 1` and `C(n,0) = 1`, and why neither should be 0.

**Model answer.** "Both are counts of ways to do nothing, and there is exactly one way to do nothing. Zero factorial counts the arrangements of zero items: the empty arrangement is one arrangement. n choose zero counts the subsets with no elements: the empty set is one subset. A count of zero would mean the task is impossible, like choosing six people from five. Doing nothing is not impossible. There is a second reason from the formulas: for n at least one, factorial obeys n factorial equals n times the factorial of the quantity n minus one, and putting n equal to one forces zero factorial to be one. And the factorial form of n choose n is n factorial divided by the product of n factorial and zero factorial; it gives the right value, one, only if zero factorial is one. If zero factorial were zero, that formula would divide by zero."

What makes this a good answer: it gives the meaning first (a count of ways), separates "one way to do nothing" from "no way to do something", and then adds the algebraic consistency check as a second, independent reason.

### Problem 5 (coding)

Write a function `arrangements(word)` that returns the number of distinct strings that can be made by rearranging the letters of `word`. Check it against a full enumeration for `"LEVEL"`, and use it for `"MISSISSIPPI"`, which is too long to enumerate comfortably.

**Solution.** The formula is `n!/(n₁! n₂! ... n_m!)`, where n is the length and the `n_i` are the numbers of times each distinct letter occurs. For LEVEL: n = 5; L occurs 2 times, E 2 times, V once. By hand: `5!/(2! × 2! × 1!) = 120/(2 × 2 × 1) = 120/4 = 30`.

<!-- run:019-22 -->
```python
import math
from itertools import permutations

def arrangements(word):
    result = math.factorial(len(word))
    for letter in sorted(set(word)):
        times = word.count(letter)
        result = result // math.factorial(times)
    return result

for word in ["AAB", "LEVEL", "ABCDE", "AAAA", ""]:
    listed = len(set(permutations(word)))
    print(repr(word), "| formula", arrangements(word), "| enumerated", listed)

print("MISSISSIPPI:", arrangements("MISSISSIPPI"), "of", math.factorial(11), "labelled arrangements")
```
<!-- out:019-22 -->
```text
'AAB' | formula 3 | enumerated 3
'LEVEL' | formula 30 | enumerated 30
'ABCDE' | formula 120 | enumerated 120
'AAAA' | formula 1 | enumerated 1
'' | formula 1 | enumerated 1
MISSISSIPPI: 34650 of 39916800 labelled arrangements
```

Line by line: `result = math.factorial(len(word))` starts with `n!`, the count for labelled letters. `sorted(set(word))` is the list of distinct letters in alphabetical order. `word.count(letter)` is how often the letter occurs. `result = result // math.factorial(times)` divides out the orders of that letter's copies; each division is exact because the result so far is always a whole multiple (it counts arrangements in which the remaining letters are still labelled). `repr(word)` shows the text with its quotation marks, so that the empty text is visible. The test words cover the boundary cases: all letters different (`ABCDE`, formula equals `5!`), all letters equal (`AAAA`, one arrangement) and the empty word (one arrangement, the empty one). The enumeration agrees in every row. For MISSISSIPPI the letters are M: 1, I: 4, S: 4, P: 2, and `11!/(1! × 4! × 4! × 2!) = 39,916,800/1,152 = 34,650`.

### Problem 6 (connects to machine learning): how many ablation runs?

A model has 12 layers with 12 attention heads in each layer. To **ablate** a head means to switch it off and measure how much the model's score changes. (a) How many heads are there? (b) How many runs does it take to ablate every single head, every pair of heads, and every set of three heads? (c) If one run takes 30 seconds, how long does each study take?

**Solution.**

(a) A head is identified by an ordered pair (layer, head within the layer). 12 choices, and for each 12 choices: `12 × 12 = 144` heads. (Multiplication rule.)

(b) A set of heads to switch off together is a subset: order does not matter, no head is switched off twice.

1. Singles: `C(144,1) = 144`.
2. Pairs: `C(144,2) = (144 × 143)/2`. `144 × 143 = 20,592`. `20,592/2 = 10,296`.
3. Triples: `C(144,3) = (144 × 143 × 142)/(3 × 2 × 1)`. `20,592 × 142 = 2,924,064`. `2,924,064/6 = 487,344`.

(c) Multiply by 30 seconds and convert units.

4. Singles: `144 × 30 = 4,320` seconds `= 72` minutes.
5. Pairs: `10,296 × 30 = 308,880` seconds. Divide by 3,600 seconds per hour: `85.8` hours, about three and a half days.
6. Triples: `487,344 × 30 = 14,620,320` seconds. Divide by 86,400 seconds per day: about `169.2` days.

<!-- run:019-23 -->
```python
import math

heads = 12 * 12
seconds_per_run = 30
for size in [1, 2, 3, 4]:
    runs = math.comb(heads, size)
    seconds = runs * seconds_per_run
    print("sets of", size, "| runs", runs, "| hours", round(seconds / 3600, 1), "| days", round(seconds / 86400, 1))
```
<!-- out:019-23 -->
```text
sets of 1 | runs 144 | hours 1.2 | days 0.1
sets of 2 | runs 10296 | hours 85.8 | days 3.6
sets of 3 | runs 487344 | hours 4061.2 | days 169.2
sets of 4 | runs 17178876 | hours 143157.3 | days 5964.9
```

For 1 ≤ k ≤ 144, the ratio of consecutive counts is
`C(144,k)/C(144,k−1) = [144!/(k!(144−k)!)] × [(k−1)!(145−k)!/144!]`.
Cancel 144!, use `k! = k(k−1)!`, and use `(145−k)! = (145−k)(144−k)!`.
The ratio is `(145−k)/k`. It is approximately `144/k` only when k is small compared with 144.
For k = 2, 3, 4 the exact ratios are `143/2`, `142/3`, `141/4`.
The count peaks at k = 72; from k = 73 onward it shrinks. For example, at k = 100 the ratio is `45/100 = 0.45`.

What a researcher takes from this: near the small set sizes examined here, adding one head multiplies the number of runs sharply. Singles are an afternoon, pairs are days, triples are months, sets of four are out of reach. This is why papers that study interactions between components sample subsets, or use a cheaper approximation, instead of trying all of them, and why a claim such as "we tested all combinations" should make a reader ask "of what size?"

### Problem 7 (hard): a double-counting proof that the next lesson uses

Show that for every integer n ≥ 1, `Σ_{k=0}^{n} k·C(n,k) = n·2^(n−1)`. In words: if every subset of an n-element set is written out with all its members, the total number of members written is `n·2^(n−1)`.

**Solution.** Count one collection in two ways. The collection is all pairs (S, x) where S is a subset of the n items and x is a member of S. Think of a table with one row per subset and one column per item, with a mark where the item belongs to the subset; the collection is the set of marks.

*Way 1, by rows (subset first).*

1. A subset S with k elements contributes k marks, one per member.
2. There are `C(n,k)` subsets with k elements, so together they contribute `k·C(n,k)` marks.
3. Sizes are disjoint cases, so the total is `Σ_{k=0}^{n} k·C(n,k)`. (Addition rule.)

*Way 2, by columns (item first).*

4. Fix one item x. A subset that contains x is fixed by deciding, for each of the other n − 1 items, "in" or "out".
5. That is 2 choices at each of n − 1 items: `2^(n−1)` subsets contain x. (Multiplication rule. This step uses n ≥ 1, so that n − 1 ≥ 0.)
6. The same holds for each of the n items, so the total is `n·2^(n−1)`.

*Conclusion.*

7. Both ways count the same marks, so `Σ k·C(n,k) = n·2^(n−1)`.

*Check with n = 4.*

8. Left: `0×1 + 1×4 + 2×6 + 3×4 + 4×1 = 0 + 4 + 12 + 12 + 4 = 32`.
9. Right: `4 × 2³ = 4 × 8 = 32`. Equal.

<!-- run:019-24 -->
```python
import math
from itertools import combinations

for n in range(1, 7):
    left = sum(k * math.comb(n, k) for k in range(n + 1))
    right = n * 2 ** (n - 1)
    written = sum(len(s) for k in range(n + 1) for s in combinations(range(n), k))
    print("n =", n, "| sum of k*C(n,k) =", left, "| n*2**(n-1) =", right, "| members written out =", written)
```
<!-- out:019-24 -->
```text
n = 1 | sum of k*C(n,k) = 1 | n*2**(n-1) = 1 | members written out = 1
n = 2 | sum of k*C(n,k) = 4 | n*2**(n-1) = 4 | members written out = 4
n = 3 | sum of k*C(n,k) = 12 | n*2**(n-1) = 12 | members written out = 12
n = 4 | sum of k*C(n,k) = 32 | n*2**(n-1) = 32 | members written out = 32
n = 5 | sum of k*C(n,k) = 80 | n*2**(n-1) = 80 | members written out = 80
n = 6 | sum of k*C(n,k) = 192 | n*2**(n-1) = 192 | members written out = 192
```

The third column does the task literally: it produces every subset and adds up their sizes. All three columns agree for n = 1 to 6. Where each hypothesis was used: "n ≥ 1" in step 5; "subsets of different sizes are different" in step 3; "every item is in the same number of subsets" in step 6. Lesson 020 uses this result when it counts the work of printing every member of every subset.

## Notebook

The companion notebook is [pq019_counting_and_combinatorics.ipynb](../../../notebooks/prereq_steps/pq019_counting_and_combinatorics.ipynb) (source: `notebooks/prereq_steps/pq019_counting_and_combinatorics.py`). It follows this lesson in order. Before each code cell it says what the cell does, gives a line to say aloud and asks for a prediction; after the cell it says what to notice. It draws the six figures of this lesson live, lets you change the pool, the number of picks and the row of Pascal's triangle (every changeable value is marked `# <- edit me`), and ends with five "Try it" exercises whose worked answers run. Open it with `OMP_NUM_THREADS=4 .venv/bin/jupyter lab notebooks/prereq_steps/` from the repository root.

## Sources

Every URL below was opened on 2026-12-08, and the statement it is cited for was read on the page.

**Primary sources**

1. *math — Mathematical functions*, Python 3.13 documentation, Python Software Foundation. <https://docs.python.org/3.13/library/math.html> (accessed 2026-12-08). States that `math.comb(n, k)` returns "the number of ways to choose k items from n items without repetition and without order", evaluates to zero when `k > n`, and raises `TypeError` for non-integer arguments; the same for `math.perm` "with order"; and that `math.factorial` takes a nonnegative integer and no longer accepts floats with integral values. Used in: every Python part of this lesson, and the mistakes with `k > n` and with `2.0`.
2. *itertools — Functions creating iterators for efficient looping*, Python 3.13 documentation. <https://docs.python.org/3.13/library/itertools.html> (accessed 2026-12-08). States that `product` is the Cartesian product with a `repeat` argument, and that in `permutations`, `combinations` and `combinations_with_replacement` "Elements are treated as unique based on their position, not on their value". Used in: all enumerations, and the warning about `"AAB"`. The documented iterator construction retains an input pool and indices and yields tuples on demand; this also supports the enumeration-cost explanation.
3. *Built-in Types*, Python 3.13 documentation. <https://docs.python.org/3.13/library/stdtypes.html> (accessed 2026-12-08). States "Python defines `pow(0, 0)` and `0 ** 0` to be `1`", "Integers have unlimited precision", that a negative index "is relative to the end of sequence", that `//` is the floored quotient, and the behaviour of `dict.get`, `dict.setdefault`, `str.count` and the set operators `&` and `|`. Used in: the binomial part (n = 0), the Pascal mistake with position −1, and the line-by-line notes.
4. *NIST Digital Library of Mathematical Functions*, §26.3 "Lattice Paths: Binomial Coefficients", version 1.2.8, release date 2026-09-15. <https://dlmf.nist.gov/26.3> (accessed 2026-12-08). Gives the definition (the number of ways of choosing n objects from m distinct objects without regard to order), the factorial formula (26.3.1), the binomial expansion (26.3.3) and Pascal's rule (26.3.5). Used in: the parts on unordered choices, Pascal's recurrence and the binomial theorem.
5. *NIST Digital Library of Mathematical Functions*, §26.4 "Lattice Paths: Multinomial Coefficients and Set Partitions". <https://dlmf.nist.gov/26.4> (accessed 2026-12-08). Gives the formula `(n₁+...+n_k)!/(n₁!...n_k!)` (26.4.2) as the number of ways to place distinct objects into labelled boxes of given sizes. Used in: arrangements of repeated letters, the split into labelled groups, problem 5.
6. Oscar Levin, *Discrete Mathematics: An Open Introduction*, 3rd edition, sections 1.1 "Additive and Multiplicative Principles", 1.2 "Binomial Coefficients" and 1.3 "Combinations and Permutations". <https://discrete.openmathbooks.org/dmoi3/sec_counting-addmult.html>, <https://discrete.openmathbooks.org/dmoi3/sec_counting-binom.html>, <https://discrete.openmathbooks.org/dmoi3/sec_counting-combperm.html> (accessed 2026-12-08). State the additive principle (disjoint ways), the multiplicative principle ("each possibility for A allows for exactly n ways for event B"), `|A∪B| = |A| + |B| − |A∩B|`, the formulas for `n!`, `P(n,k)` and `C(n,k)`, bit strings as codes for subsets, and the recurrence proved by cases. Used in: the first four parts.

7. *Generation strategies* and *Tokenization algorithms*, Hugging Face Transformers documentation. <https://huggingface.co/docs/transformers/en/generation_strategies>, <https://huggingface.co/docs/transformers/en/tokenizer_summary> (accessed 2026-12-08). Define greedy selection of the next token, beam search over retained partial sequences, and tokens made from words, word parts or characters. Used in: the language-model counting preview and the real-systems pointer.
8. *NIST/SEMATECH e-Handbook of Statistical Methods*, §7.1.3.1 “Critical values and p values” and §7.1.4 “What are confidence intervals?”. <https://www.itl.nist.gov/div898/handbook/prc/section1/prc131.htm>, <https://www.itl.nist.gov/div898/handbook/prc/section1/prc14.htm> (accessed 2026-12-08). Define the p-value under the null hypothesis and explain confidence levels through repeated sampling. Used in: the statistical vocabulary preview after unordered choices.

**Secondary sources to expand with**

- Oscar Levin, *Discrete Mathematics: An Open Introduction* (the same free book as primary source 6): read all of chapter 1 for many more worked counting problems with solutions, including "stars and bars", which this lesson does not cover.
- The main tutorial's [Math 4B: statistics for experiments](../../../tutorial/00_math_foundations_4b_statistics_for_experiments.md): shows binomial coefficients doing real work in exact tests and confidence intervals.
- The main tutorial's [Chapter 10: training and inference](../../../tutorial/10_training_and_inference.md), section 10.8: the `V^T` count and what decoding algorithms do about it.

**Unverified**

- Nothing in the added text rests on an unopened source. Two well-known print textbooks would add depth (Graham, Knuth and Patashnik, *Concrete Mathematics*, on binomial coefficients; Lehman, Leighton and Meyer, *Mathematics for Computer Science*, on counting), but they were not opened today, so they are named here and not cited for any statement.
