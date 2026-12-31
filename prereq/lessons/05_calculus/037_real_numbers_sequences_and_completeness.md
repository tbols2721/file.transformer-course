# 037 Real numbers sequences and completeness

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula aloud, which questions to ask about it, the arithmetic and each proof by hand with one move per step, the same thing in Python explained line by line, and a picture. The definition of convergence is played as a game on concrete numbers before it is proved in general. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

## Prerequisites

Use arithmetic and inequalities from lessons 001–008, functions and quantifiers from 009–014, and sequences and induction from 015. A sequence assigns a number to each positive integer index. Python lessons 031–036 support the small calculation. We now explain which properties of real numbers justify limiting arguments; a decimal display is not their definition.

## Learning goals

Distinguish an axiom from a consequence. Use absolute values to control distance, unpack the quantifiers in convergence, and prove uniqueness and boundedness of limits. Derive monotone convergence, the bounded-subsequence theorem, and convergence of Cauchy sequences from the real-number completeness axiom.

## The real numbers come with arithmetic order and completeness

An **ordered field** has addition and multiplication with the familiar rules: associativity and commutativity, identities zero and one with 0≠1, additive inverses, multiplicative inverses for nonzero elements, and distributivity. Its order compares any two elements consistently. Adding the same number preserves an inequality; multiplying by a positive number preserves it. These assumptions justify rearrangement, including the restriction against division by zero. The rational numbers satisfy these rules too.

The real numbers ℝ satisfy one further axiom. A number U is an **upper bound** of a set S when every s∈S satisfies s≤U. A **least upper bound**, or **supremum**, is an upper bound L no larger than any other upper bound. The **completeness axiom** says every nonempty set of real numbers that is bounded above has a real supremum. This course accepts that axiom; we are not proving it or constructing ℝ from simpler objects.

For S=(0,1), meaning 0<x<1, the supremum is one although one is not in S. A **maximum** must belong to its set, so S has no maximum. The set [0,1], which includes both endpoints, has the same supremum and also a maximum. A **lower bound** is below every member; the greatest lower bound is the **infimum**. It follows from completeness by taking `inf S=−sup{−s:s∈S}` when S is nonempty and bounded below.

One useful form of the supremum property is this: if L=sup S and ε>0, some s∈S satisfies `L−ε<s≤L`. Otherwise L−ε would be a smaller upper bound. A supremum supplies arbitrarily close members below it, not necessarily a member equal to it.

Completeness also implies the **Archimedean property**: positive integers are not bounded above in ℝ. If they had supremum L, an integer n>L−1 would exist by the preceding property. Then the integer n+1>L contradicts the upper bound. Consequently, given ε>0, an integer N>1/ε exists. We will use this to make 1/N small; it is a mathematical existence statement, independent of a computer's available storage.

### Step by step: the real numbers, order and completeness

This part slows down five ideas: what an axiom is, how the order rules justify each move on an inequality, what an upper bound, a supremum and a maximum are, why the supremum has members of the set as close below it as you ask, and why the positive integers have no ceiling. It ends with what changes when the numbers are stored in a computer.

#### Idea 1: an axiom is a starting rule; a consequence is proved from the rules

**Say it aloud.** Read "ℝ" as "the real numbers" or "R". Read "ℚ" as "the rational numbers" or "Q". Read `a < b ⇒ a + c < b + c` symbol by symbol as "a less than b implies a plus c less than b plus c". Read it by meaning as "adding the same number to both sides keeps the order". Read `a < b and c > 0 ⇒ ac < bc` as "if a is less than b and c is positive, then a times c is less than b times c". By meaning: "multiplying both sides by a positive number keeps the order". Do not shorten the second rule to "multiplying keeps the order": the word "positive" is part of the rule.

**How to think about it.** Ask these questions in order.

1. *What kind of statement is this?* An **axiom** is a statement accepted as a starting rule. It is not proved. A **consequence** (also called a theorem) is a statement proved from the axioms, one allowed move at a time. The lesson lists the ordered-field rules and the completeness axiom as starting rules. Every other statement in this lesson is a consequence.
2. *Why separate the two?* Because a proof may use only axioms, definitions and consequences already proved. When you read a proof, you should be able to point at each step and name the rule that allows it. If you cannot, the step is a gap.
3. *What is fixed and what varies?* The rules are fixed. The numbers `a`, `b`, `c` vary: each rule holds for every choice that satisfies its conditions.
4. *What would break it?* Using a rule outside its condition. Multiplying an inequality by a negative number reverses the order: `2 < 3`, but `2 × (−1) = −2` and `3 × (−1) = −3`, and `−2 > −3`. Dividing by zero is not allowed at all, because zero has no multiplicative inverse.
5. *What is it not saying?* The ordered-field rules do not separate the real numbers from the rational numbers. The rational numbers satisfy every one of them. Only completeness (Idea 2) separates the two.

**By hand, every step.** Solve `1/n < 1/10` for a positive integer `n`. This small inequality is the engine of every convergence proof in this lesson, so each move is written out.

```text
1. 1/n < 1/10                      the inequality to solve; n is a positive integer
2. n × (1/n) < n × (1/10)          multiply both sides by n; allowed because n > 0 keeps the order
3. 1 < n/10                        n × (1/n) = 1 (multiplicative inverse); n × (1/10) = n/10
4. 10 × 1 < 10 × (n/10)            multiply both sides by 10; allowed because 10 > 0
5. 10 < n                          10 × 1 = 10 (identity); 10 × (n/10) = n
```

Every step can be reversed (divide by the same positive numbers), so `1/n < 1/10` is true exactly when `n > 10`. Check by a different route, with numbers: `n = 10` gives `1/10 < 1/10`, false. `n = 11` gives `1/11 < 1/10`; cross-multiplying the positive denominators gives `10 < 11`, true. The general form, with a positive number ε in place of `1/10`, is: `1/n < ε` exactly when `n > 1/ε`. The same two multiplications prove it, by `n` and by `1/ε`, both positive.

A second fact is used again and again: for positive integers, a larger index gives a smaller reciprocal. If `n ≥ N > 0`, then `1/n ≤ 1/N`. Proof: start from `N ≤ n`; multiply both sides by the positive number `1/(nN)`; the left side becomes `1/n` and the right side becomes `1/N`.

#### Idea 2: upper bound, supremum, maximum

**A correction to the text above.** "A lower bound is below every member" must allow equality: `B` is a lower bound when `B ≤ s` for every `s ∈ S`. For `S = [0, 1]`, zero is both a lower bound and a member: `0 ≤ 0` is true, while `0 < 0` is false.

A **minimum** of `S` is a member `m ∈ S` with `m ≤ s` for every `s ∈ S`. Say "m is the minimum of S": "m belongs to S and is no larger than any member". A minimum is therefore a lower bound that belongs to the set, and equals its infimum. An infimum need not belong to the set. For `[0,1]`, zero is both; for `(0,1)`, zero is the infimum but there is no minimum: each member `s` has a smaller member `s/2`.

**Say it aloud.** Read `s ≤ U for every s ∈ S` as "s is less than or equal to U for every s in S". By meaning: "U is at least as large as every member of S", or "U is an upper bound of S". Read `L = sup S` as "L equals the supremum of S" ("soo-PREE-mum"), or "L equals soup S". By meaning: "L is the least upper bound of S: it is an upper bound, and no smaller number is an upper bound". Read `inf S` as "the infimum of S" ("IN-fih-mum"), meaning "the greatest lower bound of S". Read `(0,1)` as "the open interval from zero to one", meaning all `x` with `0 < x < 1`. Do not read `sup S` as "the largest element of S": that is the maximum, and a set can have a supremum without having a largest element.

**How to think about it.**

1. *What kind of object is each word?* `S` is a set of real numbers. An upper bound `U` is one real number. There can be many upper bounds: if `U` is one, then `U + 1` is another. The supremum is one specific number: the smallest of all the upper bounds. A maximum is a member of `S` that is an upper bound of `S`.
2. *What are the two jobs of a supremum?* To claim `L = sup S` you must show two things. Job 1: `L` is an upper bound (every member is at most `L`). Job 2: nothing smaller is an upper bound (for every `U < L`, some member of `S` is greater than `U`). Job 2 is where the work is.
3. *What is the difference between supremum and maximum?* Membership. The maximum must belong to `S`. The supremum need not. If a maximum exists, it equals the supremum. If the supremum is not in `S`, there is no maximum.
4. *What would break it?* An empty set, or a set with no upper bound. Every number is an upper bound of the empty set, so there is no least one. The set of all positive integers has no upper bound (Idea 5). The completeness axiom therefore says "nonempty" and "bounded above". Both conditions are needed.
5. *What is the smallest example?* `S = {3}`. Upper bounds: every number at least 3. Supremum: 3. Maximum: 3.
6. *What is it not saying?* The completeness axiom says the supremum exists as a real number. It does not give a formula for it, and it does not say the supremum is in the set.

**By hand, every step.** Show that `sup (0,1) = 1` and that `(0,1)` has no maximum.

```text
Job 1: 1 is an upper bound of S = (0,1).
  1. Take any s in S.                         s is arbitrary; whatever we prove holds for every member
  2. Then 0 < s < 1.                          definition of the open interval (0,1)
  3. So s ≤ 1.                                s < 1 is a stronger statement than s ≤ 1
  4. Therefore 1 is an upper bound.           definition of upper bound

Job 2: no number U < 1 is an upper bound. Concrete case first: U = 9/10.
  5. Take s = (9/10 + 1)/2 = 19/20.           the midpoint between U and 1
  6. 19/20 > 18/20 = 9/10, so s > U.          compare numerators over the same denominator
  7. 0 < 19/20 < 20/20 = 1, so s is in S.     definition of (0,1)
  8. A member of S exceeds U, so U = 9/10 is not an upper bound.

Job 2 in general: let U be any number with U < 1.
  9. Let t = the larger of U and 1/2.         then t ≥ U, t ≥ 1/2, and t < 1 (both U and 1/2 are below 1)
 10. Let s = (t + 1)/2.                       the midpoint between t and 1
 11. t < s < 1.                               a midpoint of two different numbers lies strictly between them
 12. s > t ≥ 1/2 > 0, so 0 < s < 1: s is in S.
 13. s > t ≥ U, so s > U.                     U is beaten by a member of S
 14. Therefore U is not an upper bound.

Conclusion: 1 is an upper bound and nothing smaller is, so sup S = 1.
No maximum: a maximum would be a member m of S that is an upper bound. Then m < 1, and steps 9–14
with U = m give a member larger than m. So no member is an upper bound.
```

Step 9 uses "the larger of U and 1/2" because `U` could be negative, for example `U = −3`. The midpoint of `−3` and `1` is `−1`, which is not in `S`. Taking at least `1/2` first keeps the member inside the set. This is a typical small repair that a careful proof needs and a quick sketch misses.

Check by a different route: the set `[0,1]` contains 1, and 1 is an upper bound of it, so 1 is its maximum and therefore its supremum. Removing the endpoint 1 removes the maximum but leaves the same upper bounds, so the supremum stays 1.

**By hand, every step.** Why does completeness also give an infimum? Negating every member reverses the order. For a concrete check, take `S = {−2, 1/3, 4}`. Its negated set is `T = {2, −1/3, −4}`. The supremum of `T` is 2; negating it gives −2, the infimum of `S`. Now prove the rule for any nonempty set `S` bounded below.

```text
1. Put T = {−s : s ∈ S}.                  Say: "T contains the negatives of the members of S."
2. T is nonempty because S is nonempty.   A member s of S supplies a member −s of T.
3. Take a lower bound B of S.             One exists by the hypothesis "bounded below".
4. B ≤ s for every s ∈ S.                 Definition of lower bound.
5. −s ≤ −B for every s ∈ S.               Multiply by −1 and reverse the inequality.
6. Thus −B is an upper bound of T.
7. C = sup T exists.                     Completeness applies: T is nonempty and bounded above.
8. −s ≤ C for every s ∈ S.                C is an upper bound of T.
9. −C ≤ s for every s ∈ S.                Negate and reverse; −C is a lower bound of S.
10. Let D be any lower bound of S.        We must show D ≤ −C to prove greatestness.
11. −D is an upper bound of T.            Repeat steps 4–6 with D in place of B.
12. C ≤ −D.                              C is the least upper bound of T.
13. D ≤ −C.                              Negate and reverse step 12.
14. Therefore inf S = −C = −sup T.        −C is a lower bound and is at least every lower bound.
```

**Say it aloud.** Read `inf S = −sup{−s : s ∈ S}` as "the infimum of S equals the negative of the supremum of the negatives of its members". By meaning: "reflect the set across zero, find its least upper bound, then reflect that bound back". Neither bound needs to be a member of its set.

**Picture.** Look first at the thick bar: it is the set `S = (0,1)`. The hollow circles at 0 and 1 say that the endpoints are not members. The hatched region to the right of 1 is the set of all upper bounds. Its left end, 1, is the least upper bound. The triangle marks a claimed smaller bound `U = 0.9`. The square marks the member `0.95` from step 5, which lies to the right of the triangle, so the claim fails. Conclude: the supremum is the smallest upper bound. It always belongs to the set of upper bounds, and may or may not belong to `S`. Here 1 is an upper bound and is not in `S = (0, 1)`; for `S = [0, 1]` it belongs to both sets.

![A number line with the open interval from 0 to 1 drawn as a bar with hollow endpoints, the upper bounds hatched from 1 to the right, a claimed bound 0.9 and the member 0.95 that exceeds it](../../figures/037_supremum.png)

**In Python, line by line.** The function below does Job 2 for `S = (0,1)`: given a `Fraction` input `U < 1`, it returns an exact fraction `s` with `0 < s < 1` and `s > U`. It is plain Python with `fractions.Fraction`, which stores a numerator and a denominator and computes exactly (lesson 004). Keep the input as a `Fraction`; a float midpoint can round to the excluded endpoint 1.

<!-- run:037-01 -->
```python
from fractions import Fraction


def member_above(U):
    """For a Fraction input U < 1, return an exact Fraction s with 0 < s < 1 and s > U."""
    start = max(U, Fraction(1, 2))      # a number that is at least 1/2 and at least U
    return (start + 1) / 2              # the midpoint between that number and 1


print("claimed bound U | member s of (0,1) | s > U | 0 < s < 1")
for U in [Fraction(-3), Fraction(1, 2), Fraction(9, 10), Fraction(999, 1000), Fraction(999999, 1000000)]:
    s = member_above(U)
    print(f"{str(U):>15} | {str(s):>17} | {s > U!s:>5} | {0 < s < 1}")

sample = [Fraction(k, 1000) for k in range(1, 1000)]
print("largest of 999 sample points:", max(sample))
sample = sample + [Fraction(999999, 1000000)]
print("largest after adding a closer point:", max(sample))

near_one = 0.9999999999999999
print("float input (outside the contract):", member_above(near_one))
print("same input stored as a Fraction:", member_above(Fraction(near_one)))
```
<!-- out:037-01 -->
```text
claimed bound U | member s of (0,1) | s > U | 0 < s < 1
             -3 |               3/4 |  True | True
            1/2 |               3/4 |  True | True
           9/10 |             19/20 |  True | True
       999/1000 |         1999/2000 |  True | True
 999999/1000000 |   1999999/2000000 |  True | True
largest of 999 sample points: 999/1000
largest after adding a closer point: 999999/1000000
float input (outside the contract): 1.0
same input stored as a Fraction: 18014398509481983/18014398509481984
```

- `def member_above(U):` defines a function. Say: "define member above of U". Its input `U` is the claimed bound, stored as a `Fraction` below 1.
- `start = max(U, Fraction(1, 2))` is step 9 of the hand proof. After it, `start` holds the larger of `U` and one half. Say: "start is the maximum of U and one half". Here `max` compares two numbers, which is always possible; it is not the maximum of the infinite set `S`.
- `return (start + 1) / 2` is step 10: the midpoint. The function's value is that midpoint.
- The `for` loop tries five claimed bounds. `s > U!s:>5` inside the f-string computes the comparison, turns the result into text (`!s`), and right-aligns it in five characters.
- The first three output columns show, for each `U`, a member that beats it. The last column confirms that the returned number is in `S`.
- `sample = [Fraction(k, 1000) for k in range(1, 1000)]` builds a list of 999 members of `S`. `max(sample)` is `999/1000`. After one closer point is appended, `max` is `999999/1000000`.
- The last two lines compare an input outside the function's contract with its exact representation. The float `near_one` equals `1 − 2^(−53)`, but `near_one + 1` rounds to `2.0`, so the float calculation returns `1.0`, outside `S`. `Fraction(near_one)` preserves the stored input exactly ([Python documentation](https://docs.python.org/3.13/library/fractions.html)); its midpoint is `18014398509481983/18014398509481984 = 1 − 2^(−54)`, strictly between the input and 1.

What the run shows and does not show: it shows five claimed bounds that fail, and it shows that the largest element of a finite sample depends on the sample. It does not prove that every `U < 1` fails; steps 9–14 prove that. A program can hold only finitely many members, and every finite nonempty set has a maximum. The statement "`(0,1)` has no maximum" is about the infinite set, and no finite sample can display it.

**Common mistake.** Reporting the largest sampled value as "the supremum". In the run above, the largest of 999 sample points is `999/1000`, and after one more point it is `999999/1000000`. Neither is the supremum, which is 1. How to notice: the answer changes when the sample is refined. The repair: use the sample to guess the supremum, then do Job 1 and Job 2 by proof.

#### Idea 3: the supremum has members as close below it as you ask

**Say it aloud.** Read `L − ε < s ≤ L` as "L minus epsilon is less than s, and s is less than or equal to L". By meaning: "the member s lies within epsilon below L". The Greek letter ε is read "epsilon" ("EP-sih-lon"). In this subject it always stands for a positive number that someone is free to choose as small as they like. Read `ε > 0` as "epsilon is greater than zero", meaning "epsilon is a positive tolerance".

**How to think about it.** This is Job 2 written with ε. "Nothing smaller than `L` is an upper bound" means: for every ε > 0, the number `L − ε` is not an upper bound, so some member `s` is greater than `L − ε`. Since `L` is an upper bound, also `s ≤ L`. The order of the words matters: ε is given first, and the member `s` is found afterwards and may depend on ε. A different ε may need a different `s`. The statement does not say one member is close for every ε; that would force `s = L`.

**By hand, every step.** Take `S = {1 − 1/n : n ≥ 1}`, whose supremum is `L = 1`. For ε = 1/10, find a member within ε below 1.

```text
1. Need: 1 − 1/10 < 1 − 1/n.               the member 1 − 1/n must exceed L − ε
2. −1/10 < −1/n                            subtract 1 from both sides (adding −1 keeps the order)
3. 1/10 > 1/n                              multiply both sides by −1; a negative multiplier reverses the order
4. n > 10                                  Idea 1: 1/n < 1/10 exactly when n > 10
5. Take n = 11: the member is 1 − 1/11 = 10/11.
6. Check: 9/10 = 99/110 and 10/11 = 100/110, so 9/10 < 10/11 ≤ 1.
```

For a general ε > 0 the same steps give `n > 1/ε`. Idea 5 shows that such an integer always exists.

#### Idea 4: the rational numbers are not complete

**Say it aloud.** Read `T = {q ∈ ℚ : q > 0 and q² < 2}` as "T is the set of all q in the rationals such that q is positive and q squared is less than two". The colon inside the braces is read "such that".

**How to think about it.** Completeness is the one rule that ℝ has and ℚ lacks. To see what "lacks" means, look for a least upper bound of `T` among the rational numbers only. A rational upper bound of `T` exists (2 is one). The question is whether there is a least rational one. The answer is no: every rational upper bound can be replaced by a smaller rational upper bound. In ℝ the axiom supplies the least upper bound. Lesson 038 proves that its square is exactly 2; this lesson does not use that fact.

**By hand, every step.** Let `U` be a positive rational number with `U² > 2`. Define `V = (U + 2/U)/2`. Show that `V` is rational, `V < U` and `V² > 2`.

```text
1. V is rational.                          sums, quotients (by nonzero numbers) and halves of rationals are rational
2. V − U = (U + 2/U)/2 − U                 definition of V
3.       = (U + 2/U − 2U)/2                write U as 2U/2 and combine over the denominator 2
4.       = (2/U − U)/2                     U − 2U = −U
5.       = (2 − U²)/(2U)                   write 2/U − U as (2 − U²)/U
6. 2 − U² < 0 and 2U > 0, so V − U < 0.    U² > 2 was assumed; a negative over a positive is negative
7. Therefore V < U.
8. V² − 2 = (U + 2/U)²/4 − 2               definition of V, squared
9.        = (U² + 4 + 4/U²)/4 − 2          expand: (U + 2/U)² = U² + 2·U·(2/U) + 4/U², and 2·U·(2/U) = 4
10.       = (U² − 4 + 4/U²)/4              write 2 as 8/4 and combine: 4 − 8 = −4
11.       = (U − 2/U)²/4                   the numerator is the square of U − 2/U
12. U − 2/U ≠ 0 because U² ≠ 2.            so the square is positive
13. Therefore V² > 2.
```

Concrete check with `U = 2`: `V = (2 + 1)/2 = 3/2`, and `3/2 < 2`, and `(3/2)² = 9/4 > 2`. A number whose square exceeds 2 is an upper bound of `T`: if `q > 0`, `q² < 2 < V²` and `V > 0`, then `q < V` (if `q ≥ V > 0` held, multiplying would give `q² ≥ V²`). So every rational upper bound `U` with `U² > 2` has a smaller rational upper bound `V`. A rational upper bound cannot have `U² = 2`, because no rational number has square 2 (lesson 010). And a positive rational with `U² < 2` is not an upper bound at all: the snippet's second function produces a larger member of `T`. So among the rationals `T` has upper bounds but no least one.

**In Python, line by line.**

<!-- run:037-02 -->
```python
from fractions import Fraction


def smaller_upper_bound(U):
    """U is a positive Fraction with U*U > 2. Return a smaller Fraction that still has square > 2."""
    return (U + 2 / U) / 2


def larger_member(q):
    """q is a positive Fraction with q*q < 2. Return a larger Fraction that still has square < 2."""
    return (2 * q + 2) / (q + 2)


print("upper bounds of T = {positive rationals q with q*q < 2}, each smaller than the last")
U = Fraction(2)
for step in range(5):
    print(f"U = {str(U):>16}   U*U - 2 = {str(U * U - 2):>24}   U*U > 2: {U * U > 2}")
    U = smaller_upper_bound(U)

print("members of T, each larger than the last")
q = Fraction(1)
for step in range(5):
    print(f"q = {str(q):>16}   2 - q*q = {str(2 - q * q):>24}   q*q < 2: {q * q < 2}")
    q = larger_member(q)
```
<!-- out:037-02 -->
```text
upper bounds of T = {positive rationals q with q*q < 2}, each smaller than the last
U =                2   U*U - 2 =                        2   U*U > 2: True
U =              3/2   U*U - 2 =                      1/4   U*U > 2: True
U =            17/12   U*U - 2 =                    1/144   U*U > 2: True
U =          577/408   U*U - 2 =                 1/166464   U*U > 2: True
U =    665857/470832   U*U - 2 =           1/221682772224   U*U > 2: True
members of T, each larger than the last
q =                1   2 - q*q =                        1   q*q < 2: True
q =              4/3   2 - q*q =                      2/9   q*q < 2: True
q =              7/5   2 - q*q =                     1/25   q*q < 2: True
q =            24/17   2 - q*q =                    2/289   q*q < 2: True
q =            41/29   2 - q*q =                    1/841   q*q < 2: True
```

- `smaller_upper_bound` is the formula `V = (U + 2/U)/2` from the hand proof. With a `Fraction` input, `2 / U` is an exact `Fraction`, so no rounding happens.
- Both functions require `Fraction` inputs for that exact-arithmetic promise. Plain integer inputs would make `/` produce floats here, so write `Fraction(2)` and `Fraction(1)` as in the snippet's loops.
- `larger_member` uses `(2q + 2)/(q + 2)`. By hand: `(2q + 2)/(q + 2) − q = (2 − q²)/(q + 2)`, which is positive when `q² < 2`; and `2 − ((2q + 2)/(q + 2))² = 2(2 − q²)/(q + 2)²`, which is also positive. So the result is larger than `q` and still in `T`.
- `U = Fraction(2)` starts at the upper bound 2. The loop prints `U`, prints the exact excess `U*U - 2`, then rebinds `U` to the smaller bound. Say the rebinding line as "U becomes smaller upper bound of U".
- The first block shows the upper bounds `2, 3/2, 17/12, 577/408, 665857/470832`. Each square exceeds 2, by `2, 1/4, 1/144, 1/166464, …`. The second block shows members `1, 4/3, 7/5, 24/17, 41/29` with squares below 2.

The two lists close in on each other from both sides, and no rational number sits between all of them with square exactly 2. The run shows five steps of each list. The algebra above proves that both lists can be continued forever.

#### Idea 5: the Archimedean property, and the threshold N

**Say it aloud.** Read "the positive integers are not bounded above in ℝ" as it is written. By meaning: "whatever real number you name, some positive integer is larger". Read `N > 1/ε` as "N is greater than one over epsilon". By meaning: "N is an integer large enough that its reciprocal is below the tolerance".

**How to think about it.** This looks too plain to need a proof. It needs one because the ordered-field rules alone do not force it; the proof uses completeness. It is a proof by contradiction (lesson 010): assume the opposite, derive something impossible, conclude that the assumption was false.

**By hand, every step.** Claim: no real number is an upper bound of the set `P` of positive integers.

```text
1. Suppose, for contradiction, that P is bounded above.
2. P is nonempty (1 is in P) and bounded above,        the two conditions of the completeness axiom
   so L = sup P exists.                                 completeness is used here, and only here
3. L − 1 < L, so L − 1 is not an upper bound of P.      L is the LEAST upper bound (Job 2 with ε = 1)
4. So some integer n in P satisfies n > L − 1.          meaning of "not an upper bound"
5. Then n + 1 > L.                                      add 1 to both sides
6. n + 1 is a positive integer, so n + 1 is in P.       the next integer after a positive integer
7. L is an upper bound of P, so n + 1 ≤ L.              Job 1
8. Steps 5 and 7 contradict each other.
9. Therefore P is not bounded above.                    the assumption in step 1 was false
```

Consequence, used in every proof below: let ε > 0. The number `1/ε` is a real number, so by the claim it is not an upper bound of `P`. Some positive integer `N` satisfies `N > 1/ε`. Multiply both sides by the positive number `ε/N`: the left side becomes ε and the right side becomes `1/N`. So `1/N < ε`. One concrete choice is `N = floor(1/ε) + 1`, where `floor(x)` is the greatest integer that is at most `x`. Concrete numbers: for ε = 3/1000, `1/ε = 1000/3 = 333.33…`, `floor` gives 333, so `N = 334` and `1/334 < 3/1000` (cross-multiply: `1000 < 1002`).

**In Python, line by line.** The first part computes that threshold exactly. The second part shows that Python's floats do not have the Archimedean property. A **float** is Python's built-in number with a decimal point (lesson 031). On this machine it uses the 64-bit binary64 format: 1 sign bit, 11 exponent bits and 52 stored fraction bits. A **normal** value is a finite nonzero float with an implicit leading 1 in its binary significand (the significant part): `1.b₁b₂…b₅₂` times a power of two, with the sign applied separately. The leading 1 is implicit, so those 52 stored bits give 53 bits of precision. The smallest positive normal binary64 value is `1.000… × 2^(−1022)`. Positive **subnormal** values fill the gap between zero and that value. Their magnitudes use `0.b₁…b₅₂ × 2^(−1022)`, with an implicit leading 0 and the same fixed scale. Leading zeros reduce their significant digits, so the 53-bit precision statement applies to normal values. Zero is a separate case. The [NumPy `finfo` documentation](https://numpy.org/doc/2.5/reference/generated/numpy.finfo.html) distinguishes these categories; the derivation after snippet 037-08 explains the smallest subnormal. Only finitely many bit patterns exist. The [NumPy scalar documentation](https://numpy.org/doc/stable/reference/arrays.scalars.html) lists these fields for `float64`, compatible with Python `float`.

<!-- run:037-03 -->
```python
from fractions import Fraction
import math
import sys


def threshold(eps):
    """Return a positive integer N with 1/N < eps. eps is an exact positive Fraction."""
    if eps <= 0:
        raise ValueError("eps must be positive")
    return math.floor(1 / eps) + 1


print("eps        | 1/eps    | N = floor(1/eps) + 1 | 1/N        | 1/N < eps")
for eps in [Fraction(1, 2), Fraction(1, 10), Fraction(3, 1000), Fraction(1, 10**6), Fraction(7, 3)]:
    N = threshold(eps)
    print(f"{str(eps):10} | {str(1 / eps):8} | {N:20} | {str(Fraction(1, N)):10} | {Fraction(1, N) < eps}")

try:
    threshold(Fraction(0))
except ValueError as e:
    print(type(e).__name__, e)

big = float(2**53)
print("2**53 as a float:", big)
print("add 1.0 to it   :", big + 1.0)
print("did it change?  :", big + 1.0 != big)
print("largest finite float:", sys.float_info.max)
print("twice that          :", sys.float_info.max * 2)
```
<!-- out:037-03 -->
```text
eps        | 1/eps    | N = floor(1/eps) + 1 | 1/N        | 1/N < eps
1/2        | 2        |                    3 | 1/3        | True
1/10       | 10       |                   11 | 1/11       | True
3/1000     | 1000/3   |                  334 | 1/334      | True
1/1000000  | 1000000  |              1000001 | 1/1000001  | True
7/3        | 3/7      |                    1 | 1          | True
ValueError eps must be positive
2**53 as a float: 9007199254740992.0
add 1.0 to it   : 9007199254740992.0
did it change?  : False
largest finite float: 1.7976931348623157e+308
twice that          : inf
```

- `def threshold(eps):` takes the tolerance. The `if` line refuses a tolerance that is not positive: the definition never allows ε = 0, and `1 / eps` would fail.
- `math.floor(1 / eps) + 1` is the hand formula. `1 / eps` is an exact `Fraction`; `math.floor` returns the greatest integer at most that value; adding 1 gives an integer strictly greater than `1/ε`. Say: "N is floor of one over epsilon, plus one".
- The table rows are the hand cases. For ε = 3/1000 the row shows `1000/3`, then 334. For ε = 7/3, which is larger than 1, the threshold is 1: a generous tolerance is met from the first index.
- The `try` block calls the function with ε = 0 and prints the error's type and message instead of stopping the program.
- `big = float(2**53)` is the float 9007199254740992.0. `big + 1.0` prints the same number: the exact sum `2**53 + 1` is not a float, and the result is rounded back to `2**53`. So `big + 1.0 != big` is `False`.
- `sys.float_info.max` is the largest finite float. Doubling it gives `inf`, a special float value that stands for "too large to store". It is not a real number.

What this shows: in ℝ, adding 1 always gives a larger number, and the integers have no ceiling. In floats, counting upward by 1.0 stops moving at `2**53`, and there is a largest finite value. A proof about real numbers is therefore not automatically a statement about a float computation. The check `1/N < eps` in the table is exact because it uses `Fraction`, and it covers five values of ε; the proof above covers every ε > 0.

**Common mistake.** Believing that a loop such as "keep adding 1.0 until the value exceeds some target" must end, because "integers are unbounded". With floats the value stops changing at `2**53`, as the run shows, so a target above that is never passed and the loop never ends. How to notice: print the value before and after an update and compare them with `!=`. The repair: count with Python `int`, which is exact at any size, and keep floats for measured quantities.

**Why a researcher cares.** Three places. First, a statement such as "the loss is bounded below by 0 and its infimum is not attained" uses exactly the supremum and infimum vocabulary. The main tutorial's [Chapter 18, section 18.10](../../../tutorial/18_optimization_deep_dive.md) says that label smoothing "puts a floor under the loss (0.574 here)": a floor is a lower bound, and comparing a run's loss with 0 instead of with that floor misreads how far the run is from the best possible value. Second, the model code depends on floats having a largest and smallest finite value, which real numbers do not: [`code/transformer.py`, line 63](../../../code/transformer.py) fills masked attention scores with `torch.finfo(scores.dtype).min`, the most negative finite float of the tensor's type, as the stand-in for "minus infinity". Third, [Chapter 40, section 40.1](../../../tutorial/40_numerics_and_mixed_precision.md) describes a float as "a signed measuring ruler whose spacing grows with magnitude"; the `2**53` experiment above is that spacing reaching 2. A researcher who treats floats as real numbers will trust a counter, a running sum or a convergence test past the point where it has stopped meaning anything.

## Absolute value turns algebra into distance estimates

Define |x|=x for x≥0 and |x|=−x for x<0. The distance between x and y is |x−y|. For ε>0, `|x−y|<ε` means `y−ε<x<y+ε`: x lies inside an open interval around y. The **triangle inequality** is `|u+v|≤|u|+|v|`. To prove it, add the bounds `−|u|≤u≤|u|` and `−|v|≤v≤|v|`; the resulting two-sided bound gives the assertion.

The **reverse triangle inequality** is `||u|−|v||≤|u−v|`. Indeed, writing u=(u−v)+v gives |u|−|v|≤|u−v|; exchanging u and v gives the opposite bound. Thus moving a number by at most ε changes its magnitude by at most ε. These estimates let us divide an error budget into pieces without knowing their signs.

### Step by step: absolute value as distance

This part slows down four ideas: the definition of `|x|` by cases, the translation between `|x − y| < ε` and a two-sided inequality, the triangle inequality with its proof, and the reverse triangle inequality. These four are the only tools that the convergence proofs use.

#### Idea 1: absolute value by cases, and distance

**Say it aloud.** Read `|x|` as "the absolute value of x". By meaning: "the distance from x to zero on the number line". Read `|x − y|` as "the absolute value of x minus y". By meaning: "the distance between x and y". Do not read `|x|` as "x without its sign" when `x` is a letter: for a negative `x` the definition gives `|x| = −x`, and `−x` is then a positive number. The minus sign in `−x` does not mean "negative"; it means "the opposite of x".

**How to think about it.**

1. *What kind of object is `|x|`?* A number that is never negative. `|x| = 0` exactly when `x = 0`.
2. *What is the input and output?* Input: one real number. Output: its distance from 0. For two inputs, `|x − y|` is the distance between them, and `|x − y| = |y − x|`: distance does not depend on direction.
3. *How is it computed?* By a case split: ask whether the number inside the bars is at least 0 or below 0. Any proof about `|x|` can be done by treating the two cases separately.
4. *What two facts follow at once?* `−|x| ≤ x ≤ |x|` for every `x`. In the case `x ≥ 0`: `x = |x|`, and `−|x| ≤ 0 ≤ x`. In the case `x < 0`: `x = −|x|`, and `x < 0 < |x|`.
5. *What is it not saying?* `|x − y| < ε` does not say which of `x` and `y` is larger. It bounds the distance on both sides.

**By hand, every step.** Translate `|x − 3| < 0.2` into inequalities without bars.

```text
Case A: x − 3 ≥ 0.
  1. |x − 3| = x − 3.                        definition, first case
  2. The condition becomes x − 3 < 0.2.
  3. x < 3.2                                 add 3 to both sides
  4. With the case condition x ≥ 3: 3 ≤ x < 3.2.

Case B: x − 3 < 0.
  5. |x − 3| = −(x − 3) = 3 − x.             definition, second case
  6. The condition becomes 3 − x < 0.2.
  7. 3 − 0.2 < x, that is, 2.8 < x           add x to both sides, then subtract 0.2 from both sides
  8. With the case condition x < 3: 2.8 < x < 3.

Together: 2.8 < x < 3.2.                     the two cases cover every x
```

In general, for ε > 0: `|x − y| < ε` is the same statement as `y − ε < x < y + ε`. Read the second form as "x lies in the open interval of radius epsilon centred at y". Check with numbers: `x = 3.1` gives `|3.1 − 3| = 0.1 < 0.2`, and `2.8 < 3.1 < 3.2`; both true. `x = 2.8` gives `|2.8 − 3| = 0.2`, which is not less than 0.2, and `2.8 < 2.8` is false; both false. The endpoints are excluded in both forms.

#### Idea 2: the triangle inequality

**Say it aloud.** Read `|u + v| ≤ |u| + |v|` as "the absolute value of u plus v is less than or equal to the absolute value of u plus the absolute value of v". By meaning: "the size of a sum is at most the sum of the sizes". The distance form is `|a − c| ≤ |a − b| + |b − c|`, read by meaning as "going from a to c directly is no longer than going through b".

**How to think about it.** Ask when the two sides are equal and when they differ. If `u` and `v` have the same sign, they push the same way and the sizes add: `|2 + 3| = 5 = 2 + 3`. If they have opposite signs, part of one cancels the other: `|5 + (−3)| = 2`, while `|5| + |−3| = 8`. The inequality is the statement that cancellation can only make a sum smaller in size, never larger. In this subject it is used in one fixed pattern: an error is split into two pieces, each piece is made small, and the inequality says the whole is small without any knowledge of the signs of the pieces.

**By hand, every step.** Prove `|u + v| ≤ |u| + |v|` for all real `u`, `v`.

```text
1. −|u| ≤ u ≤ |u|                          Idea 1, fact 4, for u
2. −|v| ≤ v ≤ |v|                          the same fact for v
3. −|u| − |v| ≤ u + v ≤ |u| + |v|          add the left sides, the middles and the right sides
                                           (adding inequalities that point the same way is allowed:
                                            a ≤ b and c ≤ d give a + c ≤ b + c ≤ b + d)
4. Write B = |u| + |v|. Step 3 says −B ≤ u + v ≤ B.
5. If u + v ≥ 0, then |u + v| = u + v ≤ B.               definition, first case; right half of step 4
6. If u + v < 0, then |u + v| = −(u + v) ≤ B.            definition, second case; multiply the left
                                                          half of step 4 by −1, which reverses it
7. In both cases |u + v| ≤ B = |u| + |v|.
```

Concrete check: `u = 5`, `v = −3`. Left: `|5 − 3| = 2`. Right: `5 + 3 = 8`. And `2 ≤ 8`. The distance form follows by taking `u = a − b` and `v = b − c`, because then `u + v = a − c`.

#### Idea 3: the reverse triangle inequality

**Say it aloud.** Read `||u| − |v|| ≤ |u − v|` as "the absolute value of the difference of the absolute values is at most the absolute value of the difference". By meaning: "two numbers that are close have sizes that are close".

**By hand, every step.**

```text
1. u = (u − v) + v                          add and subtract v
2. |u| ≤ |u − v| + |v|                      triangle inequality applied to the sum in step 1
3. |u| − |v| ≤ |u − v|                      subtract |v| from both sides
4. |v| − |u| ≤ |v − u| = |u − v|            the same three steps with u and v exchanged; |v − u| = |u − v|
5. The number d = |u| − |v| satisfies d ≤ |u − v| (step 3) and −d ≤ |u − v| (step 4).
6. |d| is either d or −d, so |d| ≤ |u − v|.
```

Concrete check: `u = 5`, `v = −3`: left `|5 − 3| = 2`, right `|5 − (−3)| = 8`, and `2 ≤ 8`. A second check where it is tight: `u = 5`, `v = 3`: left `|5 − 3| = 2`, right `|5 − 3| = 2`.

**In Python, line by line.** The snippet tests the triangle inequality on a grid of exact fractions and counts when equality holds. Then it shows the most common error with distances: leaving out the absolute value.

<!-- run:037-04 -->
```python
from fractions import Fraction

values = [Fraction(k, 2) for k in range(-6, 7)]      # -3, -5/2, ..., 5/2, 3
pairs = 0
equal = 0
strict = 0
violations = 0
equal_but_opposite_signs = 0
for u in values:
    for v in values:
        pairs += 1
        left = abs(u + v)
        right = abs(u) + abs(v)
        if left > right:
            violations += 1
        elif left == right:
            equal += 1
            if u * v < 0:
                equal_but_opposite_signs += 1
        else:
            strict += 1
print("pairs checked:", pairs)
print("violations of |u+v| <= |u|+|v|:", violations)
print("equality cases:", equal, " strict cases:", strict)
print("equality cases where u and v have opposite signs:", equal_but_opposite_signs)

u, v = Fraction(5), Fraction(-3)
print("u = 5, v = -3:", abs(u + v), "<=", abs(u) + abs(v))
print("reverse form :", abs(abs(u) - abs(v)), "<=", abs(u - v))

x, y, eps = 1, 5, Fraction(1, 2)
print("wrong test  x - y < eps      :", x - y < eps)
print("right test  abs(x - y) < eps :", abs(x - y) < eps)
print("the distance is", abs(x - y))
```
<!-- out:037-04 -->
```text
pairs checked: 169
violations of |u+v| <= |u|+|v|: 0
equality cases: 97  strict cases: 72
equality cases where u and v have opposite signs: 0
u = 5, v = -3: 2 <= 8
reverse form : 2 <= 8
wrong test  x - y < eps      : True
right test  abs(x - y) < eps : False
the distance is 4
```

- `values` holds the 13 fractions from −3 to 3 in steps of one half. The two nested `for` loops visit every ordered pair `(u, v)`: 13 × 13 = 169 pairs.
- `left = abs(u + v)` and `right = abs(u) + abs(v)` are the two sides. `abs` is Python's absolute value. Say: "left is abs of u plus v".
- The `if` chain sorts each pair into one of three bins: a violation (`left > right`), an equality, or a strict inequality. `u * v < 0` is true exactly when `u` and `v` have opposite signs.
- Output: 169 pairs, 0 violations, 97 equalities, 72 strict cases, and no equality with opposite signs. So on this grid, equality happened only when the two numbers did not have opposite signs, and every opposite-sign pair was a strict case. (Count check: opposite-sign pairs are 6 × 6 × 2 = 72.)
- The last three prints are the wrong and the right distance test for `x = 1`, `y = 5`, ε = 1/2.

What the check proves: the inequality holds for these 169 pairs. It does not prove it for all real numbers; the seven-step proof does. The check is still worth running, because a single violation would have shown an error in the proof or in the code.

**Common mistake.** Writing "x is within ε of y" as `x - y < eps`. In the run, `x = 1` and `y = 5` are at distance 4, and ε is 1/2, yet `x - y < eps` prints `True`, because `x − y = −4` is a negative number and every negative number is below 1/2. The test without `abs` checks only one side of the interval. How to notice: try a pair where `x` is far below `y`. The repair: `abs(x - y) < eps`, which prints `False` here.

**Why a researcher cares.** Every tolerance test in numerical code is the statement `|x − y| < ε` or a variant of it. This repository's tests compare tensors with `torch.allclose`, for example `assert torch.allclose(ours, ref, atol=1e-5)` in [`code/test_transformer.py`, line 43](../../../code/test_transformer.py): "every entry of `ours` is within a tolerance of the matching entry of `ref`". The triangle inequality is how an error analysis is organised: total error ≤ (error from one cause) + (error from another cause), with no assumption about signs. When a paper bounds the distance between the trained model and the best possible model, it splits that distance through an intermediate object in exactly this way. Leaving out the absolute value, or assuming that two errors cancel, gives a bound that a single unlucky sign breaks.

## Convergence controls every sufficiently late term

Write `a_n→L` when, for every ε>0, there exists a positive integer N such that every n≥N satisfies `|a_n−L|<ε`. Read ε as “epsilon,” a requested positive tolerance. N is a threshold index that may depend on ε. After it is chosen, the statement must hold for all later indices. Early terms may behave differently.

For a_n=1/n, choose N>1/ε. Then n≥N gives `|a_n−0|=1/n≤1/N<ε`. This proves convergence to zero. Choosing a different N for each later n would not express the definition. Neither would checking only a finite collection of tolerances or indices.

A limit is unique. If L≠M were both limits, set ε=|L−M|/3. Past both thresholds, the triangle inequality would give `|L−M|≤|L−a_n|+|a_n−M|<2|L−M|/3`, a contradiction. Uniqueness is a theorem derived from the definition, not an extra convention.

Every convergent real sequence is **bounded**: some finite K satisfies |a_n|≤K for all n. With ε=1, all sufficiently late terms have |a_n|<|L|+1. The earlier terms form a finite list; take K to be the maximum of |L|+1 and their magnitudes. The empty early list causes no difficulty. Boundedness does not imply convergence: a_n=(−1)^n alternates between −1 and one indefinitely.

### Step by step: the definition of convergence

This is the central part of the lesson. It takes the definition one word at a time, plays it as a game on concrete numbers, proves one limit in general with every inequality justified, writes the proof's reply as a Python function, draws the band, and then shows a sequence that fails and names the exact word of the definition that fails. After that it slows down the two proofs in the section: uniqueness of the limit and boundedness.

#### Idea 1: read the definition one quantifier at a time

The definition, with its quantifiers written as symbols (lesson 009: ∀ is "for every", ∃ is "there exists"):

```text
a_n → L   means   ∀ε > 0   ∃N   ∀n ≥ N   |a_n − L| < ε
```

**Say it aloud.** Symbol by symbol: "a sub n tends to L means: for every epsilon greater than zero, there exists a positive integer N, such that for every n greater than or equal to N, the absolute value of a sub n minus L is less than epsilon". By meaning: "however small a positive tolerance you ask for, there is an index after which every term is within that tolerance of L". Other correct spoken forms of `a_n → L`: "a sub n converges to L", "the limit of a sub n as n goes to infinity is L" (written `lim_{n→∞} a_n = L`). How not to say it: do not say "a sub n gets closer and closer to L". That sentence is true of `a_n = 1 + 1/n` and the number 0 (the terms 2, 1.5, 1.33… do get closer to 0 at every step), yet the limit is 1, not 0. Do not say "a sub n reaches L": the terms `1/n` never equal 0. Do not say "n equals infinity": infinity is not an index, and every statement in the definition is about ordinary positive integers.

**How to think about it.** Take the four pieces in order and ask of each: who chooses it, when, and what may it depend on?

1. `∀ε > 0`: "for every positive tolerance". Think of a **challenger** who picks ε. The challenger may pick any positive number, as small as they like. You do not choose ε and you may not restrict it. ε is a real number with the same units as the terms.
2. `∃N`: "there exists a threshold index". This is **your reply**. You choose `N` after you have seen ε, so `N` may depend on ε. It is written `N(ε)` when that dependence should be visible. `N` is a positive integer, an index, not a term.
3. `∀n ≥ N`: "for every index from N onward". The challenger picks again: any index at or after your threshold. So your `N` must be chosen before `n` is known, and it must work for all later indices at once: infinitely many of them.
4. `|a_n − L| < ε`: the test. The term at index `n` must lie in the open interval `(L − ε, L + ε)`. This interval is called the **ε band** around `L`.

*What is fixed and what varies?* The sequence `a` and the number `L` are fixed before the game starts. ε varies over all positive numbers, `N` is your answer to each ε, and `n` varies over all indices at or after `N`.

*What does winning mean?* The sequence converges to `L` when you have a **strategy**: a rule that produces a valid `N` for every possible ε. Winning one round, or a thousand rounds, is not the definition. A proof of convergence is a description of the strategy together with the reason it always works.

*What is it not saying?* It says nothing about the terms before `N`: they may be anywhere. It does not say that the terms move toward `L` monotonically. It does not say that any term equals `L`. It does not say how large `N` is: a sequence that needs `N` = one million for ε = 0.1 still converges.

*What is the smallest example?* The constant sequence `a_n = 5` converges to 5: for every ε the reply `N = 1` works, because `|5 − 5| = 0 < ε` for every `n`.

**By hand, every step.** Play the game for `a_n = 1/n` and `L = 0`.

Round 1. The challenger says ε = 1/10.

```text
1. I need |1/n − 0| < 1/10 for every n at or after my N.
2. |1/n − 0| = |1/n| = 1/n                 subtracting 0 changes nothing; 1/n is positive
3. 1/n < 1/10 exactly when n > 10          the lesson's first worked inequality (multiply by n, then by 10)
4. Reply: N = 11.
5. Check the threshold term: 1/11 < 1/10 because 10 < 11.
6. Check every later term: if n ≥ 11 then 1/n ≤ 1/11 < 1/10.     a larger index gives a smaller reciprocal
```

Round 2. The challenger says ε = 3/1000. Then `1/ε = 1000/3 = 333.33…`. Reply: `N = 334`. Check: `1/334 < 3/1000` because `1000 < 1002`.

More rounds, as a table. Fill in the `N` column yourself before reading it.

| Challenger: ε | 1/ε | Reply: N = floor(1/ε) + 1 | Term at N | Is N − 1 also a valid reply? |
|---|---|---|---|---|
| 1/2 | 2 | 3 | 1/3 | No: `1/2 < 1/2` is false |
| 1/10 | 10 | 11 | 1/11 | No: `1/10 < 1/10` is false |
| 1/100 | 100 | 101 | 1/101 | No |
| 3/1000 | 333.33… | 334 | 1/334 | No: `1/333 = 0.003003…` is not below 0.003 |
| 1/12345 | 12345 | 12346 | 1/12346 | No |

A larger reply is always valid too: if `N` works, so does `N + 1`, `2N`, or any later index, because "every `n ≥ 2N`" is a smaller set of indices than "every `n ≥ N`". The definition asks for some valid `N`, not the smallest. In proofs, a convenient `N` is better than an optimal one.

Now the general proof. To show: for every ε > 0 there exists `N` such that every `n ≥ N` satisfies `|1/n − 0| < ε`. May be assumed: the order rules and the Archimedean property.

```text
1. Let ε > 0 be given.                      "for every ε": the proof must work with an arbitrary positive ε,
                                            so it may use nothing about ε except that it is positive
2. Choose a positive integer N > 1/ε.       "there exists N": the Archimedean property guarantees such an N.
                                            N depends on ε and on nothing else
3. Let n be any integer with n ≥ N.         "for every n ≥ N": n is arbitrary from here on
4. |1/n − 0| = 1/n                          1/n is positive
5. 1/n ≤ 1/N                                n ≥ N > 0, and a larger positive index gives a smaller reciprocal
6. 1/N < ε                                  N > 1/ε; multiply both sides by the positive number ε/N
7. |1/n − 0| = 1/n ≤ 1/N < ε                chain steps 4, 5 and 6
8. Since n was arbitrary, step 7 holds for every n ≥ N. Since ε was arbitrary, an N exists for every ε.
   Therefore 1/n → 0.
```

Notice the shape: the three opening sentences (steps 1, 2, 3) follow the three quantifiers in order, and the rest is a chain of inequalities ending in "< ε". Every ε–N proof has this shape. The only creative step is step 2, and it is found by working backwards from the goal, as in Round 1.

**In Python, line by line.** The function `N_for` is the strategy: given ε it returns the reply. The function `check_tail` then tests the reply on many later indices.

<!-- run:037-05 -->
```python
from fractions import Fraction
import math


def a(n):
    """The term at index n of the sequence a_n = 1/n."""
    return Fraction(1, n)


def N_for(eps):
    """For a positive Fraction eps, return N with |a_n - 0| < eps for every n >= N."""
    return math.floor(1 / eps) + 1


def check_tail(eps, N, how_many):
    """Test |a_n - 0| < eps for n = N, N+1, ..., N+how_many-1. Return the first failing n, or None."""
    for n in range(N, N + how_many):
        if not abs(a(n) - 0) < eps:
            return n
    return None


print("eps     | N     | a_N      | first failure in 10000 later terms | does N - 1 also work?")
for eps in [Fraction(1, 2), Fraction(1, 10), Fraction(1, 100), Fraction(3, 1000), Fraction(1, 12345)]:
    N = N_for(eps)
    failure = check_tail(eps, N, 10000)
    earlier = abs(a(N - 1) - 0) < eps
    print(f"{str(eps):7} | {N:5} | {str(a(N)):8} | {str(failure):34} | {earlier}")
```
<!-- out:037-05 -->
```text
eps     | N     | a_N      | first failure in 10000 later terms | does N - 1 also work?
1/2     |     3 | 1/3      | None                               | False
1/10    |    11 | 1/11     | None                               | False
1/100   |   101 | 1/101    | None                               | False
3/1000  |   334 | 1/334    | None                               | False
1/12345 | 12346 | 1/12346  | None                               | False
```

- `def a(n): return Fraction(1, n)` is the sequence as a function from an index to a term (lesson 015). `a(4)` is the exact fraction `1/4`.
- `def N_for(eps): return math.floor(1 / eps) + 1` implements step 2 for a positive `Fraction` input `eps`. Say: "N for epsilon is floor of one over epsilon, plus one". The mathematical rule answers every positive real challenge; this exact-arithmetic implementation takes rational challenges stored as `Fraction` objects.
- `check_tail` loops over the `how_many` indices starting at `N`. The condition `not abs(a(n) - 0) < eps` is true when a term is outside the band. The function returns the first such index, or the special value `None` if there is none.
- In the main loop, `N` holds the reply, `failure` holds the result of testing 10 000 indices from `N` onward, and `earlier` tests the index just before `N`.
- Output: for all five challenges, no failure among 10 000 later terms (`None`), and the index before `N` fails (`False`). So for this sequence the formula returns the smallest valid reply.

What this check does and does not prove. It tests five values of ε, and for each one 10 000 indices. The definition speaks of every positive ε and every index from `N` onward. No program can test infinitely many indices, so the run cannot prove convergence. The eight-step proof does: steps 5 and 6 hold for every `n ≥ N`, including indices far beyond any that a computer can reach. What the run is good for: it would have exposed a wrong formula for `N` at once (try replacing `+ 1` by `- 1` and run it again), and it lets you see the numbers that the proof talks about.

**Picture.** Look first at the shaded band in the left panel. It is the set of heights within ε = 0.25 of the limit 0; its dashed edges are at `L + ε` and `L − ε` and do not belong to the band. The horizontal axis is the index `n`. The vertical axis is the term `a_n`. Crosses are terms outside the band, round dots are terms inside. The dotted vertical line is the threshold `N = 5`: every marker to its right is a dot. The term at `n = 4` is exactly 0.25, on the edge, so it is a cross. The right panel is a new round with ε = 0.1. The band is narrower, and the threshold moves right to `N = 11`. Conclude: convergence means that for every band, however narrow, such a vertical line can be drawn.

![Two plots of the terms 1/n against n, each with a shaded horizontal band around zero and a vertical dotted threshold line after which every term lies inside the band; the band is narrower and the threshold later in the second plot](../../figures/037_epsilon_band.png)

**Moving picture.** [A band catches every late term](../../viz/pages/037_sequence_epsilon_band.html) Shrink the band around 0 for aₙ = 1/n: ε = 0.25 gives N = 5, and ε = 0.1 gives N = 11. Switch to (−1)ⁿ and see why no threshold works for ε = 1 around 0. Open the file in a browser (double-click it; it needs no server and no internet). It has 6 steps with a line to say aloud at each, a tolerance slider and a sequence choice, 2 questions to answer before you look, and a Python program that prints the same numbers. First solve 1/n < ε by hand and check why a term on the edge fails.

#### Idea 2: a sequence that fails, and which quantifier fails

**Say it aloud.** The negation of the definition is `∃ε > 0   ∀N   ∃n ≥ N   |a_n − L| ≥ ε`. Symbol by symbol: "there exists an epsilon greater than zero such that for every N there exists an n greater than or equal to N with the absolute value of a sub n minus L greater than or equal to epsilon". By meaning: "there is one tolerance that no threshold can satisfy: after every index, some later term is still at least that far from L".

**How to think about it.** Lesson 009 gave the rule for negating quantifiers: each ∀ becomes ∃, each ∃ becomes ∀, and the final condition is negated. Apply it from left to right: `∀ε` becomes `∃ε`; `∃N` becomes `∀N`; `∀n ≥ N` becomes `∃n ≥ N`; `< ε` becomes `≥ ε`. The roles in the game swap. To show that a sequence does **not** converge to `L`, you are now the challenger: you name one bad ε, and you must defeat every reply `N` by pointing at an index `n ≥ N` whose term is outside the band. "Does not converge" (to any limit at all) means this holds for every candidate `L`.

**By hand, every step.** Show that `b_n = (−1)^n` does not converge. The terms are −1, 1, −1, 1, …: −1 at odd indices and 1 at even indices.

```text
To show: for every real L, there is ε > 0 such that for every N some n ≥ N has |b_n − L| ≥ ε.
1. Let L be any real number.                the candidate limit is arbitrary
2. Choose ε = 1.                            our challenge; one fixed tolerance for every L
3. Let N be any positive integer.           the opponent's reply is arbitrary
4. The indices N and N + 1 are consecutive, so one is even and one is odd.
   The terms b_N and b_(N+1) are therefore 1 and −1 in some order.
5. Suppose both were inside the band: |1 − L| < 1 and |−1 − L| < 1.
6. 2 = |1 − (−1)|                           the distance between the two values
7.   ≤ |1 − L| + |L − (−1)|                 triangle inequality, going through L
8.   < 1 + 1 = 2                            step 5, and |L − (−1)| = |−1 − L|
9. So 2 < 2, which is false.                steps 6 to 8 chained
10. Therefore at least one of the indices n = N, n = N + 1 has |b_n − L| ≥ 1, and that n is ≥ N.
```

The quantifier that fails is `∃N`. For the tolerance ε = 1, no threshold exists: whatever `N` is proposed, one of the next two terms is outside the band. For large tolerances the game is still winnable: with `L = 0` and ε = 2, every term satisfies `|b_n − 0| = 1 < 2`, so `N = 1` works. Convergence fails because one tolerance cannot be met, and one is enough.

**In Python, line by line.** The function below is the challenger's strategy from the proof: given a claimed limit and a claimed threshold, it returns an index at or after the threshold whose term is at least 1 away from the claimed limit.

<!-- run:037-06 -->
```python
from fractions import Fraction


def b(n):
    """The term at index n of the sequence b_n = (-1)**n."""
    return (-1) ** n


def escaping_index(L, N):
    """For a claimed limit L and a claimed threshold N, return an index n >= N with |b_n - L| >= 1."""
    for n in (N, N + 1):
        if abs(b(n) - L) >= 1:
            return n
    return None


print("claimed L | claimed N  | index n >= N | b_n | |b_n - L| | at least 1?")
for L in [Fraction(0), Fraction(1), Fraction(-1), Fraction(1, 2), Fraction(-9, 10)]:
    for N in [1, 1000, 10**9]:
        n = escaping_index(L, N)
        print(f"{str(L):>9} | {N:>10} | {n:>12} | {b(n):>3} | {str(abs(b(n) - L)):>9} | {abs(b(n) - L) >= 1}")
```
<!-- out:037-06 -->
```text
claimed L | claimed N  | index n >= N | b_n | |b_n - L| | at least 1?
        0 |          1 |            1 |  -1 |         1 | True
        0 |       1000 |         1000 |   1 |         1 | True
        0 | 1000000000 |   1000000000 |   1 |         1 | True
        1 |          1 |            1 |  -1 |         2 | True
        1 |       1000 |         1001 |  -1 |         2 | True
        1 | 1000000000 |   1000000001 |  -1 |         2 | True
       -1 |          1 |            2 |   1 |         2 | True
       -1 |       1000 |         1000 |   1 |         2 | True
       -1 | 1000000000 |   1000000000 |   1 |         2 | True
      1/2 |          1 |            1 |  -1 |       3/2 | True
      1/2 |       1000 |         1001 |  -1 |       3/2 | True
      1/2 | 1000000000 |   1000000001 |  -1 |       3/2 | True
    -9/10 |          1 |            2 |   1 |     19/10 | True
    -9/10 |       1000 |         1000 |   1 |     19/10 | True
    -9/10 | 1000000000 |   1000000000 |   1 |     19/10 | True
```

- `b(n)` returns `(-1) ** n`: 1 for even `n`, −1 for odd `n`. Python integers are exact at any size, so `b(10**9)` is computed without error.
- `escaping_index(L, N)` tries the two indices `N` and `N + 1` (step 4 of the proof) and returns the first whose term is at distance at least 1 from `L`. The proof says one of the two always qualifies, so the final `return None` is never reached.
- The two nested loops try five claimed limits and three claimed thresholds: 15 rows. In every row the last column is `True`.
- Read one row aloud: "claimed limit one half, claimed threshold one thousand: index one thousand and one has term minus one, at distance three halves from the claimed limit".

What this shows: 15 defeated replies. What proves non-convergence: the ten-step argument, which defeats every `L` and every `N`.

**Picture.** Left panel: the candidate limit is `L = 0` with ε = 1. The open band is `(−1, 1)`, and its dashed edges are not part of it. Every term sits exactly on an edge, at distance 1, so every term is a cross: outside. Right panel: the candidate is `L = 1`. Now the even-index terms are dots, inside the band `(0, 2)`, but every odd-index term is a cross below it. Look along either panel to the right: the crosses never stop. Conclude: no vertical threshold line can be drawn with only dots to its right, for either candidate.

![Two plots of the terms of (−1)^n against n, each with a shaded band of half-width 1 around a candidate limit, 0 on the left and 1 on the right; in both, terms outside the band keep appearing at every later index](../../figures/037_not_convergent.png)

#### Idea 3: two wrong readings of the definition

**How to think about it.** Two errors are so common that they deserve their own experiment. The first swaps the first two quantifiers. The second treats a finite check as a proof.

Swapped order: `∃N ∀ε > 0 ∀n ≥ N |a_n − L| < ε` says "there is one threshold that serves every tolerance". If `|a_n − L|` is smaller than every positive number, it is 0. So this statement says that the terms are equal to `L` from index `N` onward. That is a much stronger property, called "eventually constant", and `1/n` does not have it.

Choosing `N` after `n`: first write the condition on late indices as an implication. The correct definition is `∀ε > 0 ∃N ∀n (n ≥ N ⇒ |a_n − L| < ε)`, where `N` and `n` are positive integers. Say: "if n is at least N, then the distance is less than epsilon". Move `∃N` after `∀n` and it becomes `∀ε > 0 ∀n ∃N (n ≥ N ⇒ |a_n − L| < ε)`. Now `N` can depend on `n`. Pick `N = n + 1`: the condition `n ≥ N` is false, so the implication is true regardless of the distance. This is the false-premise case from [lesson 009](../02_algebra/009_sets_intervals_and_logic.md). Every sequence passes that empty test. The correct order chooses one `N` first and then checks every `n ≥ N`.

**Common mistake.** Treating "I checked many terms and all were inside the band" as a proof of convergence. The run below builds a sequence `c` that equals `1/n` for the first million indices and equals 1 from then on. It does not converge to 0. Yet a check of 10 000 terms from `N = 101` with ε = 1/100 finds no failure.

<!-- run:037-07 -->
```python
from fractions import Fraction

# The wrong order: one N chosen first, to serve every eps.
N = 1000
for eps in [Fraction(1, 10), Fraction(1, 100), Fraction(1, 2 * N)]:
    term = Fraction(1, N)
    print(f"N = {N}, eps = {str(eps):6}: |a_N - 0| = {term} < eps is {term < eps}")


# A finite check that passes for a sequence that does not converge to 0.
def c(n):
    return Fraction(1, n) if n <= 10**6 else Fraction(1)


eps = Fraction(1, 100)
N = 101
failures = [n for n in range(N, N + 10000) if not abs(c(n)) < eps]
print("failures among 10000 checked terms:", len(failures))
print("term at index 2000000:", c(2 * 10**6), " inside the band?", abs(c(2 * 10**6)) < eps)
```
<!-- out:037-07 -->
```text
N = 1000, eps = 1/10  : |a_N - 0| = 1/1000 < eps is True
N = 1000, eps = 1/100 : |a_N - 0| = 1/1000 < eps is True
N = 1000, eps = 1/2000: |a_N - 0| = 1/1000 < eps is False
failures among 10000 checked terms: 0
term at index 2000000: 1  inside the band? False
```

- The first loop fixes `N = 1000` before ε is known. It passes for ε = 1/10 and ε = 1/100, and fails for ε = `1/(2N)` = 1/2000: the term `1/1000` is not below `1/2000`. Whatever fixed `N` is chosen, the challenger answers with ε = `1/(2N)`. So for `1/n` no single `N` serves every ε.
- `def c(n)` uses a conditional expression: `Fraction(1, n)` when `n` is at most one million, otherwise `Fraction(1)`.
- `failures` is a list of the indices among the 10 000 checked whose terms are outside the band. Its length prints as 0.
- The last line evaluates the sequence at index two million: the term is 1, far outside the band.

How to notice the error: ask "which indices did the check never visit?" The answer is always "all but finitely many". The repair: use the check to look for a counterexample, and use a proof, which reasons from the formula for `a_n` and holds for every index, to establish the claim. In experimental work, where no formula exists, the repair is to state the claim honestly: "the loss stayed within 0.01 of 2.31 from step 5 000 to step 20 000", not "the loss converged to 2.31".

#### Idea 4: a limit is unique

**Say it aloud.** "If a sub n tends to L and a sub n tends to M, then L equals M." By meaning: "a sequence cannot settle at two different places".

**How to think about it.** This is a proof by contradiction. Suppose two different limits. Their distance `|L − M|` is a positive number. Use a tolerance that is a fraction of that distance, small enough that the two bands around `L` and `M` do not overlap. A late term would have to be in both bands. The triangle inequality turns "in both bands" into an impossible inequality. The lesson uses one third of the distance; one half also works, and the reason is shown below.

**By hand, every step.** Concrete numbers first: suppose a sequence had the limits `L = 2` and `M = 5`. The distance is 3. Take ε = 3/3 = 1. The band around 2 is `(1, 3)`. The band around 5 is `(4, 6)`. They do not overlap. A term past both thresholds would be in both, which is impossible. Now in general.

```text
To show: if a_n → L and a_n → M then L = M.
1. Suppose L ≠ M.                           assumption for contradiction
2. Then d = |L − M| > 0. Put ε = d/3.       ε is positive, so it is a legal tolerance
3. a_n → L gives N1 with |a_n − L| < ε for every n ≥ N1.      definition, applied to this ε (hypothesis 1 used)
4. a_n → M gives N2 with |a_n − M| < ε for every n ≥ N2.      definition, applied to this ε (hypothesis 2 used)
5. Let n = max(N1, N2).                     one index that is past both thresholds
6. d = |L − M|
7.   = |(L − a_n) + (a_n − M)|              add and subtract a_n
8.   ≤ |L − a_n| + |a_n − M|                triangle inequality
9.   < ε + ε = 2d/3                         steps 3 and 4 at this n; |L − a_n| = |a_n − L|
10. So d < 2d/3. Divide by the positive number d: 1 < 2/3. False.
11. Therefore L = M.
```

With ε = `d/2`, step 9 gives `d < d`, also false, so one half works. With ε = `d` it gives `d < 2d`, which is true and no contradiction: the tolerance must be at most half the distance. The thresholds `N1` and `N2` are usually different, and step 5 is the standard way to satisfy two "from some index on" statements at once: take the larger threshold.

#### Idea 5: a convergent sequence is bounded, and floats change the story

**Say it aloud.** Read `|a_n| ≤ K for all n` as "the absolute value of a sub n is at most K for all n". By meaning: "every term lies between minus K and K: the whole sequence fits in one finite interval".

**How to think about it.** The definition controls only the late terms. The early terms are finitely many, and a finite list of numbers has a largest magnitude. So the proof has two parts: bound the infinite tail with the definition (using one convenient tolerance, ε = 1), then bound the finite head by taking a maximum. The converse is false: bounded does not give convergent, and `(−1)^n` is the example.

**By hand, every step.** Concrete case: `a_n = (−1)^n · 10/n`, which converges to 0 because `|a_n − 0| = 10/n < ε` once `n > 10/ε`.

```text
1. Take ε = 1. For n ≥ 11: |a_n − 0| = 10/n ≤ 10/11 < 1.       the threshold for ε = 1 is N = 11
2. So for n ≥ 11: |a_n| < |L| + 1 = 0 + 1 = 1.                  the tail bound
3. The early terms are a_1, …, a_10 with magnitudes 10, 5, 10/3, 5/2, 2, 5/3, 10/7, 5/4, 10/9, 1.
4. K = max(1, 10, 5, 10/3, …, 1) = 10.                         the maximum of a finite list exists
5. Every term satisfies |a_n| ≤ 10.
```

General proof. To show: if `a_n → L` then some `K` has `|a_n| ≤ K` for all `n`.

```text
1. Apply the definition with ε = 1: there is N with |a_n − L| < 1 for every n ≥ N.    convergence used here
2. For n ≥ N: |a_n| = |(a_n − L) + L| ≤ |a_n − L| + |L| < 1 + |L|.                   triangle inequality
3. The indices 1, …, N − 1 are finitely many (none at all if N = 1).
4. Let K = max(|L| + 1, |a_1|, …, |a_(N−1)|).                 a maximum of finitely many numbers
5. For n ≥ N, |a_n| < |L| + 1 ≤ K. For n < N, |a_n| is one of the listed numbers, so |a_n| ≤ K.
```

**In Python, line by line.** The first half computes `K` for the concrete case. The second half asks what happens to two sequences when their terms are floats.

<!-- run:037-08 -->
```python
from fractions import Fraction


def a(n):
    return Fraction((-1) ** n * 10, n)


eps = 1
N = 11                                   # for n >= 11, |a_n| = 10/n <= 10/11 < 1
late_bound = abs(Fraction(0)) + eps      # |L| + 1 with L = 0
early = [abs(a(n)) for n in range(1, N)]
K = max([late_bound] + early)
print("early magnitudes:", [str(x) for x in early])
print("bound for late terms:", late_bound)
print("K =", K)
print("all of the first 5000 terms within K:", all(abs(a(n)) <= K for n in range(1, 5001)))

print("floats:")
n = 1
while 1.0 - 2.0 ** -n != 1.0:
    n += 1
print("first n with 1.0 - 2.0**-n == 1.0:", n)
n = 1
while 2.0 ** -n != 0.0:
    n += 1
print("first n with 2.0**-n == 0.0:", n)
print("exact value of 1 - 2**-60 differs from 1:", Fraction(1) - Fraction(1, 2**60) != 1)
```
<!-- out:037-08 -->
```text
early magnitudes: ['10', '5', '10/3', '5/2', '2', '5/3', '10/7', '5/4', '10/9', '1']
bound for late terms: 1
K = 10
all of the first 5000 terms within K: True
floats:
first n with 1.0 - 2.0**-n == 1.0: 54
first n with 2.0**-n == 0.0: 1075
exact value of 1 - 2**-60 differs from 1: True
```

- `early` is a list comprehension: the magnitudes of the terms at indices 1 to 10. `range(1, N)` stops before `N`.
- `K = max([late_bound] + early)` joins the tail bound and the early magnitudes into one list and takes its maximum: step 4.
- `all(...)` is `True` when every one of the first 5 000 terms is within `K`. It is a spot check of step 5.
- The first `while` loop increases `n` until the float `1.0 - 2.0 ** -n` is exactly equal to the float `1.0`. It stops at `n = 54`. The exact number `1 − 2^(−54)` is not a float, and the subtraction's result is rounded to the float 1.0.
- The second `while` loop increases `n` until the float `2.0 ** -n` is exactly `0.0`. It stops at `n = 1075`: the exact value `2^(−1075)` is positive, but it is smaller than every positive float, and the result is rounded to zero.
- The last line confirms with exact fractions that the real number `1 − 2^(−60)` is not 1.

**By hand, every step.** Why does the second loop stop at 1075?

1. Binary64's smallest normal scale is `2^(−1022)`; its fraction has 52 stored bits (source 10).
2. In the subnormal form `0.b₁…b₅₂ × 2^(−1022)`, the smallest nonzero fraction sets only the last bit: `0.00…01 = 2^(−52)`.
3. The smallest positive stored value is therefore `q = 2^(−1022) × 2^(−52) = 2^(−1074)`, by adding exponents.
4. The next term is `2^(−1075) = q/2`. Its distances to 0 and to `q` are both `q/2`.
5. In round-to-nearest, ties-to-even rounding, a halfway result goes to the candidate whose last significand bit is 0. Here 0 has that even bit; `q` has last bit 1. The tie therefore rounds to zero.

Say: "two to minus 1075 is halfway between zero and the smallest positive float". Being smaller than every positive float alone does not force rounding to zero: `3q/4` is also smaller than `q`, but is nearer `q`. The loop's observed index agrees with the halfway calculation. Source 10 states the rounding rule; source 3 distinguishes the smallest normal value from the smallest subnormal.

This is where limit language and float behaviour part. In ℝ, the sequence `1 − 2^(−n)` converges to 1 and never equals 1, and `2^(−n)` converges to 0 and never equals 0. As float sequences, both become exactly equal to their limits at a finite index and stay there. "Approaches but never reaches" is a statement about real numbers. For a float sequence, the honest statements are "it is within one rounding step of the limit" or "it has stopped changing". Neither tells you, by itself, that the underlying real sequence has a limit: the section on Cauchy sequences shows a float sequence that stops changing while the real sequence it imitates has no limit at all.

**Why a researcher cares.** "Converges" is the most used and least checked word in optimisation writing. A statement such as "the learning rate decays to zero" is an ε–N statement about a sequence indexed by the training step. The Transformer's schedule is in [`code/transformer.py`, lines 318–321](../../../code/transformer.py): `noam_lr(step)` returns `factor * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)`, and after the warmup the rate is `factor/√(d_model · step)`, which tends to 0 for fixed `factor` and positive fixed `d_model`. The numerator is 1 only when `factor = 1`, as in Problem 6. Problem 6 at the end of this lesson computes the `N` for a given ε for this schedule. A guarantee such as "the error after K updates is at most C/K" (lesson [048](048_convexity_smoothness_and_gradient_descent.md) proves one) is a convergence statement that comes with its `N(ε)` attached: to reach error ε, take `K > C/ε`. A loss curve, by contrast, is a finite list of numbers. The main tutorial's [Chapter 18, section 18.10](../../../tutorial/18_optimization_deep_dive.md) warns that "a flat stretch followed by a drop is common": a curve that looked settled over the indices that were checked. Mistaking a finite check for a limit is how a run gets stopped early, or how a paper claims convergence that a longer run would contradict.

## Monotone bounded sequences converge

A sequence is **nondecreasing** when a_{n+1}≥a_n; **nonincreasing** reverses that inequality. “Monotone” allows either direction, including equal neighboring terms. A nondecreasing sequence bounded above converges to the supremum L of its terms.

Here is the proof. For any ε>0, L−ε is not an upper bound, so some term a_N exceeds it. For n≥N, monotonicity gives `L−ε<a_N≤a_n≤L`. Therefore |a_n−L|<ε. A nonincreasing sequence bounded below converges by applying this argument to −a_n. Both a bound and a consistent direction matter.

For a_n=1−1/n, the terms increase and are below one. The supremum is one: if U<1, choose n>1/(1−U), making a_n>U. Thus the sequence converges to one without ever reaching it. “Approaches” does not mean “eventually equals.” A sequence can also equal its limit infinitely often, or be constant at its limit.

### Step by step: monotone bounded sequences

This part slows down the monotone convergence theorem: the two words in its hypothesis, the proof with the place where each hypothesis is used, the lesson's example by hand and in Python, a second example whose limit is not known in advance, and the counterexamples that appear when a hypothesis is dropped.

#### Idea 1: the words nondecreasing, nonincreasing, monotone

**Say it aloud.** Read `a_(n+1) ≥ a_n` as "a sub n plus one is greater than or equal to a sub n". By meaning: "each term is at least the term before it". "Nondecreasing" means "never goes down"; equal neighbours are allowed. "Increasing" or "strictly increasing" means `a_(n+1) > a_n`: every step goes up. Do not say "increasing" when you mean "nondecreasing": the constant sequence 5, 5, 5, … is nondecreasing and is not increasing.

**How to think about it.**

1. *What kind of statement is "nondecreasing"?* A statement about every neighbouring pair: `∀n, a_(n+1) ≥ a_n`. It is a property of the whole sequence, not of one term.
2. *What follows from it?* A comparison between any two indices, not only neighbours: if `m ≤ n` then `a_m ≤ a_n`. Proof: `a_m ≤ a_(m+1) ≤ a_(m+2) ≤ … ≤ a_n`, a chain of `n − m` neighbouring steps (formally, induction on `n − m`, lesson 015).
3. *What would break the theorem?* Dropping the bound: `a_n = n` never goes down and has no limit. Dropping the direction: `(−1)^n` is bounded and has no limit.
4. *What is it not saying?* For the nondecreasing case, the theorem says a limit exists and equals the supremum of the terms; the nonincreasing case uses the infimum. It does not say the limit equals a bound that you happen to know. A sequence bounded above by 100 may converge to 3.

#### Idea 2: the proof, with each hypothesis marked

**By hand, every step.** To show: if `a` is nondecreasing and bounded above, then `a_n → L`, where `L` is the supremum of the set of terms.

```text
1. Let S = {a_n : n ≥ 1}, the set of terms.     S is nonempty: it contains a_1
2. S is bounded above.                          hypothesis "bounded above" used here
3. L = sup S exists.                            completeness axiom, applied to S (steps 1 and 2 are its conditions)
4. Let ε > 0 be given.                          "for every ε"
5. L − ε is not an upper bound of S.            L is the least upper bound, and L − ε < L
6. So some term exceeds it: there is N with a_N > L − ε.     meaning of "not an upper bound". This N is our reply
7. Let n ≥ N.                                   "for every n ≥ N"
8. a_n ≥ a_N.                                   hypothesis "nondecreasing" used here (Idea 1, item 2)
9. a_n ≤ L.                                     L is an upper bound of S
10. L − ε < a_N ≤ a_n ≤ L < L + ε.              chain steps 6, 8, 9; and L < L + ε because ε > 0
11. So L − ε < a_n < L + ε, that is, |a_n − L| < ε.          the two-sided form of the distance inequality
```

Where each hypothesis was used: boundedness in step 2 (without it, no supremum); the direction in step 8 (without it, a later term could fall back below `L − ε`). Completeness in step 3 is what produces the number `L`. In the rational numbers the theorem is false: the rational sequence 1, 4/3, 7/5, 24/17, … from snippet 037-02 is increasing and bounded above by 2, and it has no rational limit.

**By hand, every step.** The last claim previews the sum and product limit laws in [lesson 038](038_limits_and_continuity.md). Those laws let us take the limit of each sum and product. Their proofs use the same error estimates for sequences. No proof later in this lesson depends on this preview.

```text
1. Name the recurrence: q_1 = 1, q_(k+1) = (2q_k + 2)/(q_k + 2).    snippet 037-02
2. Suppose q_k converges to a rational number L.                   assumption for contradiction
3. Then q_(k+1) also tends to L.                                   omitting the first term leaves the same tail
4. q_(k+1)(q_k + 2) = 2q_k + 2.                                  multiply by q_k + 2, which is positive
5. L(L + 2) = 2L + 2.                                             sum and product limit laws from lesson 038
6. L² + 2L = 2L + 2.                                              distribute L
7. L² = 2.                                                        subtract 2L from both sides
```

[Lesson 010](../02_algebra/010_proofs_and_counterexamples.md) proves that no rational number has square 2, contradicting step 2. Say: "the recurrence forces any limit to have square two; such a limit cannot be rational". This identifies the obstacle in ℚ without assuming a rational limit exists.

The monotone convergence proof is different in kind from the proof for `1/n`. There the reply `N` was a formula. Step 6 of the monotone convergence proof says only that an `N` exists. The theorem guarantees a limit without telling you how fast the sequence gets there.

**Picture.** Look first at the horizontal black line at height 1: it is the supremum `L`, a ceiling that no term passes. The shaded band below it is `(L − ε, L]` for ε = 0.1. Crosses are terms below the band. The arrow points at `a_N`, the first term inside the band, at `N = 11`. Every later term is a dot between `a_N` and the ceiling: it cannot be lower than `a_N` because the sequence never goes down, and it cannot be above the ceiling. Conclude: the two hypotheses act as a floor that rises and a ceiling that stays, and the terms are trapped between them.

![Terms of 1 − 1/n plotted against n, rising toward a horizontal ceiling at height 1, with a shaded band of width 0.1 under the ceiling and the first term inside the band marked at index 11](../../figures/037_monotone.png)

#### Idea 3: the lesson's example, `a_n = 1 − 1/n`

**Say it aloud.** "a sub n equals one minus one over n." The terms are 0, 1/2, 2/3, 3/4, …

**By hand, every step.**

```text
Nondecreasing:
1. a_(n+1) − a_n = (1 − 1/(n+1)) − (1 − 1/n)        definition of the two terms
2.               = 1/n − 1/(n+1)                     the ones cancel; subtracting −1/n adds 1/n
3.               = (n + 1 − n)/(n(n+1))              common denominator n(n+1)
4.               = 1/(n(n+1)) > 0                    a positive number over a positive number
So every step goes up.

Bounded above by 1:
5. 1/n > 0, so 1 − 1/n < 1.                          subtracting a positive number makes a number smaller

The supremum is 1 (Job 2): let U < 1.
6. 1 − U > 0, so 1/(1 − U) is a positive real number.
7. Choose an integer n > 1/(1 − U).                  Archimedean property
8. Then 1/n < 1 − U.                                 multiply both sides by the positive number (1 − U)/n
9. So U < 1 − 1/n = a_n.                             add U and subtract 1/n on both sides
10. U is exceeded by a term, so U is not an upper bound.
```

The game for this sequence: `|a_n − 1| = 1/n`, so the reply to ε is again `N = floor(1/ε) + 1`. For ε = 1/10: `N = 11`, `a_11 = 10/11`, and `|10/11 − 1| = 1/11 < 1/10`.

**In Python, line by line.** The proof's step 6 says "some term exceeds `L − ε`". The function below finds the first such term by search, which is what "there exists" allows when no formula is at hand.

<!-- run:037-09 -->
```python
from fractions import Fraction


def a(n):
    """a_n = 1 - 1/n, nondecreasing with supremum 1."""
    return 1 - Fraction(1, n)


def first_index_above(level):
    """Search for the first index whose term exceeds level. Only stops when level < 1."""
    n = 1
    while not a(n) > level:
        n += 1
    return n


L = Fraction(1)
print("eps    | L - eps  | first N with a_N > L - eps | a_N     | next 1000 terms inside (L - eps, L]")
for eps in [Fraction(1, 2), Fraction(1, 10), Fraction(1, 100), Fraction(3, 1000)]:
    N = first_index_above(L - eps)
    tail_ok = all(L - eps < a(n) <= L for n in range(N, N + 1000))
    print(f"{str(eps):6} | {str(L - eps):8} | {N:26} | {str(a(N)):7} | {tail_ok}")
```
<!-- out:037-09 -->
```text
eps    | L - eps  | first N with a_N > L - eps | a_N     | next 1000 terms inside (L - eps, L]
1/2    | 1/2      |                          3 | 2/3     | True
1/10   | 9/10     |                         11 | 10/11   | True
1/100  | 99/100   |                        101 | 100/101 | True
3/1000 | 997/1000 |                        334 | 333/334 | True
```

- `first_index_above(level)` starts at `n = 1` and moves up while the term is not above `level`. Say the loop as "while a of n is not greater than level, add one to n".
- The docstring states a precondition: the search stops only when `level < 1`. For `level = 1` no term ever exceeds it and the loop would run forever. This is the supremum property seen from a program: every level below the supremum is passed; the supremum itself is not.
- `L - eps < a(n) <= L` is a chained comparison: both parts must hold. `all(...)` checks it for 1 000 indices from `N`.
- Output: the thresholds 3, 11, 101, 334 are the same as for `1/n`, as the formula `|a_n − 1| = 1/n` predicts.

The search finds `N` for four tolerances and the tail check covers 1 000 terms each. The proof covers every tolerance and the whole tail.

#### Idea 4: a limit that exists before anyone can name it

**How to think about it.** The strength of the theorem is that it proves a limit exists without a formula for the limit. Take the sums `s_n = 1 + 1/4 + 1/9 + … + 1/n²`. Each `s_n` adds a positive term to the one before, so the sequence increases. If it is also bounded above, the theorem says it converges, and nothing else about the limit is needed.

**By hand, every step.** Show `s_n ≤ 2 − 1/n` for every `n ≥ 1`, by induction (lesson 015).

```text
Base case n = 1: s_1 = 1 and 2 − 1/1 = 1. So s_1 ≤ 2 − 1/1.
Inductive step: assume s_n ≤ 2 − 1/n for one n ≥ 1. To show: s_(n+1) ≤ 2 − 1/(n+1).
1. s_(n+1) = s_n + 1/(n+1)²                      definition of the sum
2.         ≤ 2 − 1/n + 1/(n+1)²                  the assumption
3. 1/(n+1)² ≤ 1/(n(n+1))                         (n+1)² ≥ n(n+1) > 0, and a larger denominator gives a smaller fraction
4. 1/(n(n+1)) = 1/n − 1/(n+1)                    the computation in Idea 3, steps 2 to 4, read backwards
5. s_(n+1) ≤ 2 − 1/n + 1/n − 1/(n+1)             steps 2, 3 and 4
6.         = 2 − 1/(n+1)                         −1/n + 1/n = 0
```

So every `s_n` is below 2, the sequence is increasing, and the theorem gives a limit `L = sup{s_n}` with `L ≤ 2`. Concrete check of the first terms: `s_2 = 5/4 ≤ 3/2`, `s_3 = 49/36 ≈ 1.361 ≤ 5/3 ≈ 1.667`.

<!-- run:037-10 -->
```python
from fractions import Fraction

print("  n | s_n = 1 + 1/4 + ... + 1/n^2 | as a decimal | ceiling 2 - 1/n | s_n > s_(n-1) | s_n <= ceiling")
s = Fraction(0)
previous = None
for n in range(1, 9):
    s = s + Fraction(1, n * n)
    ceiling = 2 - Fraction(1, n)
    grew = "first term" if previous is None else str(s > previous)
    print(f"{n:3} | {str(s):>28} | {float(s):12.6f} | {str(ceiling):>15} | {grew:>13} | {s <= ceiling}")
    previous = s

s = Fraction(0)
ok_increasing = True
ok_bounded = True
for n in range(1, 2001):
    new = s + Fraction(1, n * n)
    ok_increasing = ok_increasing and new > s
    ok_bounded = ok_bounded and new <= 2 - Fraction(1, n)
    s = new
print("first 2000 terms increasing:", ok_increasing, " all at most 2 - 1/n:", ok_bounded)
print("s_2000 as a decimal:", f"{float(s):.6f}")
```
<!-- out:037-10 -->
```text
  n | s_n = 1 + 1/4 + ... + 1/n^2 | as a decimal | ceiling 2 - 1/n | s_n > s_(n-1) | s_n <= ceiling
  1 |                            1 |     1.000000 |               1 |    first term | True
  2 |                          5/4 |     1.250000 |             3/2 |          True | True
  3 |                        49/36 |     1.361111 |             5/3 |          True | True
  4 |                      205/144 |     1.423611 |             7/4 |          True | True
  5 |                    5269/3600 |     1.463611 |             9/5 |          True | True
  6 |                    5369/3600 |     1.491389 |            11/6 |          True | True
  7 |                266681/176400 |     1.511797 |            13/7 |          True | True
  8 |               1077749/705600 |     1.527422 |            15/8 |          True | True
first 2000 terms increasing: True  all at most 2 - 1/n: True
s_2000 as a decimal: 1.644434
```

- `s = s + Fraction(1, n * n)` adds the next term exactly. After the line, `s` holds `s_n`. Say: "s becomes s plus one over n squared".
- `previous` remembers the sum from the round before, so the loop can test that the sum grew. `None` marks "no earlier sum yet".
- `float(s)` converts the exact fraction to a float only for display.
- The second loop repeats the two tests for 2 000 terms and keeps two flags. `ok_increasing and new > s` stays `True` only if every test so far has passed.
- Output: the sums 1, 5/4, 49/36, 205/144, … rise; each is under its ceiling; at `n = 2000` the sum is about 1.644434.

**Common mistake.** Reading the known bound as the limit: "the sums are increasing and bounded by 2, so they converge to 2". The run shows the sum near 1.6444 after 2 000 terms, and the ceiling `2 − 1/n` is not approached. The theorem gives the limit as the least upper bound, and 2 is an upper bound that is not the least. How to notice: compute some terms and compare them with the claimed limit. The repair: say "converges to a limit that is at most 2". The run cannot tell you the limit either: it shows 2 000 terms, and the later terms add more. Here is the missing tail estimate. For `m > n`, apply the bound `1/k² ≤ 1/(k−1) − 1/k` at each `k = n+1, …, m`:

```text
s_m − s_n ≤ (1/n − 1/(n+1)) + (1/(n+1) − 1/(n+2)) + … + (1/(m−1) − 1/m)
          = 1/n − 1/m     each middle fraction occurs once with each sign and cancels
          < 1/n          because 1/m > 0
```

For `m ≤ n`, monotonicity gives `s_m ≤ s_n` as well. Thus `s_n + 1/n` is an upper bound for **every** partial sum. The least upper bound `L` cannot exceed it. Also `L ≥ s_(n+1) > s_n`, since the next term added is positive. At `n = 2000`, exact rational comparisons give `1.6444 < s_2000 < L ≤ s_2000 + 1/2000 < 1.6450`. The two inner endpoints are approximately 1.644434191827 and 1.644934191827 (rounded to twelve decimal places); the outer decimal bounds are exact. That interval is a proved statement; "the limit is 1.644434" is not.

**Why a researcher cares.** "The training loss decreases and is bounded below by zero, so training converges" is this theorem, and each word needs checking. First, the theorem needs the loss to be nonincreasing at every step; with gradient steps computed from random batches, the loss goes up on many steps, so the hypothesis fails for the raw sequence. Second, the conclusion is only that the loss values have a limit. It does not say the limit is 0, and it does not say the parameters converge. Lesson [048](048_convexity_smoothness_and_gradient_descent.md) proves a descent inequality for gradient descent with a suitable step size on a suitable function; that inequality is what makes the loss sequence nonincreasing there, and this theorem is then what gives the limit. Third, the theorem gives no rate: a guarantee of existence does not tell you whether a million steps are enough.

## Bounded sequences contain convergent subsequences

A **subsequence** selects terms a_{n_1},a_{n_2},… at strictly increasing integer indices. It retains order while allowing omissions. Since n_k≥k, every subsequence of a convergent sequence has the same limit: sufficiently late subsequence indices exceed the original threshold.

The **Bolzano–Weierstrass theorem** for real sequences says every bounded sequence has a convergent subsequence. We prove it by repeatedly halving an interval. Put all terms in a closed interval I_0=[l_0,r_0]. If its length is zero, the sequence is constant. Otherwise at least one of its two closed halves contains terms at infinitely many indices; if both contained only finitely many indices, their union would too. Keep such a half, and repeat. This produces nested closed intervals I_k=[l_k,r_k] of length `(r_0−l_0)/2^k`, each containing infinitely many indexed terms.

Let c=sup{l_k}. This exists because the left endpoints are bounded above. Every l_k≤c. Every r_k is an upper bound for all left endpoints: later intervals lie inside I_k, and earlier left endpoints are no larger than l_k. Hence c≤r_k. Thus c belongs to every I_k.

Select n_k>n_{k−1} with a_{n_k}∈I_k. Infinitely many eligible indices ensure this is possible. Then `|a_{n_k}−c|≤(r_0−l_0)/2^k→0`. To justify the last limit, induction gives 2^k≥k+1, so the upper bound is at most `(r_0−l_0)/(k+1)`, which becomes arbitrarily small by the Archimedean property. This proves the theorem, including the existence of its limit. No claim is made that the original sequence converges.

We also need that limits preserve closed bounds. If a_n≥a and a_n→c, then c<a would contradict convergence with ε=(a−c)/2. Similarly, a_n≤b implies c≤b. Therefore a convergent subsequence of points in [a,b] has its limit in [a,b]. Omitting an endpoint can destroy that property.

### Step by step: subsequences and the Bolzano–Weierstrass theorem

This part slows down four things: what a subsequence is and how its indices are written, why `n_k ≥ k`, the halving proof of the Bolzano–Weierstrass theorem ("BOLT-sah-no VY-er-shtrass") run on a concrete sequence, and why limits keep closed bounds but not strict ones.

#### Idea 1: a subsequence and its two levels of index

**Say it aloud.** Read `a_{n_k}` as "a sub n sub k". By meaning: "the k-th selected term: the term of the original sequence at the index n sub k". Read `n_1 < n_2 < n_3 < …` as "n sub one is less than n sub two, and so on": the selected indices strictly increase. Do not read `a_{n_k}` as "a sub n times k"; the small `k` is a label on the index `n`, one level down.

**How to think about it.**

1. *What kind of object is a subsequence?* A new sequence. Its own index is `k = 1, 2, 3, …`. Its k-th term is found in two steps: first look up the position `n_k`, then look up the original term at that position.
2. *What is the rule for the positions?* They are positive integers and strictly increasing. So no term is used twice, the original order is kept, and infinitely many terms are selected.
3. *What is the smallest example?* From `a_n = (−1)^n`, select the even positions: `n_k = 2k`. The subsequence is `a_2, a_4, a_6, … = 1, 1, 1, …`. Select the odd positions, `n_k = 2k − 1`: the subsequence is `−1, −1, −1, …`.
4. *What is it not?* A rearrangement is not a subsequence (order must be kept). A finite selection is not a subsequence. A list with a repeated position is not a subsequence.

**By hand, every step.** Show `n_k ≥ k` for every `k`, by induction.

```text
Base case k = 1: n_1 is a positive integer, so n_1 ≥ 1.
Inductive step: assume n_k ≥ k. To show: n_(k+1) ≥ k + 1.
1. n_(k+1) > n_k                            the positions strictly increase
2. n_(k+1) ≥ n_k + 1                        both are integers, and an integer greater than n_k is at least n_k + 1
3. n_(k+1) ≥ k + 1                          the assumption n_k ≥ k, plus 1 on both sides
```

Use of this fact: if `a_n → L`, every subsequence also converges to `L`. Given ε, take the `N` that works for the original sequence. For `k ≥ N`, the position `n_k ≥ k ≥ N`, so `|a_{n_k} − L| < ε`. The same `N` is a valid reply for the subsequence. Read in the other direction this is a test for non-convergence: if two subsequences have different limits, the sequence does not converge. `(−1)^n` has subsequences with limits 1 and −1, which is a second proof that it does not converge.

#### Idea 2: the halving proof, run on a concrete sequence

**Say it aloud.** "Every bounded sequence of real numbers has a convergent subsequence." By meaning: "if all the terms fit in one finite interval, then some infinite selection of them, taken in order, settles at a real number". Do not say "every bounded sequence converges"; the theorem is about some subsequence.

**How to think about it.** The proof is a search that never looks at individual terms. It repeats one question: "which half of the current interval holds terms at infinitely many indices?" At least one half must, because if each half held terms at only finitely many indices, the two halves together would hold only finitely many, and the interval holds infinitely many. The intervals shrink to a single point `c`, and picking one term from each interval, at increasing positions, gives a subsequence that is squeezed toward `c`. Three things need care: counting indices, not values (the sequence `(−1)^n` has only two values but infinitely many indices); using closed halves, so the shared midpoint is not lost; and picking each new position larger than the last.

**By hand, every step.** Run the proof on `a_n = (−1)^n (1 + 1/n)`. The terms are −2, 3/2, −4/3, 5/4, −6/5, …: odd positions give `−(1 + 1/n)`, which is below −1, and even positions give `1 + 1/n`, which is above 1. All terms lie in `I_0 = [−2, 2]`.

```text
Step 1. Halves of [−2, 2]: [−2, 0] and [0, 2].
        [−2, 0] holds every odd-position term: infinitely many indices. Keep I_1 = [−2, 0], length 2.
        (The right half also holds infinitely many. The proof needs one such half; we take the left.)
Step 2. Halves of [−2, 0]: [−2, −1] and [−1, 0].
        Every odd-position term is −(1 + 1/n) ≤ −1, so all are in [−2, −1]. Keep I_2 = [−2, −1], length 1.
Step 3. Halves of [−2, −1]: [−2, −3/2] and [−3/2, −1].
        −(1 + 1/n) ≤ −3/2 exactly when 1/n ≥ 1/2, that is, n ≤ 2. Only n = 1 among odd positions: finitely many.
        So the right half holds infinitely many. Keep I_3 = [−3/2, −1], length 1/2.
Step 4. Halves: [−3/2, −5/4] and [−5/4, −1].
        −3/2 ≤ −(1 + 1/n) ≤ −5/4: both endpoints must be checked.
        Negate and reverse the inequalities: 5/4 ≤ 1 + 1/n ≤ 3/2.
        Subtract 1: 1/4 ≤ 1/n ≤ 1/2. Take reciprocals: 2 ≤ n ≤ 4.
        Only the odd position 3 qualifies; a_1 = −2 lies outside this half.
        Keep I_4 = [−5/4, −1], length 1/4.
Pattern: from step 3 on, the kept interval is [−1 − 2^(2−k), −1], of length 4/2^k = 2^(2−k).

Why the pattern continues, for any fixed k ≥ 3 and odd positive n:
  1. a_n = −1 − 1/n < −1.                                    the right endpoint condition always holds
  2. −1 − 2^(2−k) ≤ −1 − 1/n                                the left endpoint condition
  3. −2^(2−k) ≤ −1/n                                         add 1 to both sides
  4. 2^(2−k) ≥ 1/n                                           multiply by −1 and reverse the inequality
  5. n ≥ 2^(k−2)                                             take reciprocals of positive numbers
Thus I_k contains exactly the odd-index terms with n ≥ 2^(k−2). Infinitely many odd integers
exceed this fixed bound. Halving I_k again gives right half I_(k+1), with the bound n ≥ 2^(k−1).
The left half can contain only indices n ≤ 2^(k−1), finitely many. So the right half is retained
at every later step, and an eligible odd index larger than the previous selection always exists.

The common point: the left endpoints are −2, −2, −2, −3/2, −5/4, −9/8, …, and their supremum is c = −1.
−1 lies in every I_k.

Selecting positions, each larger than the last, with the term in I_k:
  k = 1: n_1 = 1, a_1 = −2, in [−2, 0].
  k = 2: n_2 = 3, a_3 = −4/3, in [−2, −1].
  k = 3: n_3 = 5, a_5 = −6/5, in [−3/2, −1].
  k = 4: n_4 = 7, a_7 = −8/7, in [−5/4, −1].
Distance to c: |a_{n_k} − (−1)| ≤ length of I_k = 4/2^k, because both a_{n_k} and c are in I_k.
  k = 4: |−8/7 + 1| = 1/7, and 4/2^4 = 1/4. Indeed 1/7 ≤ 1/4.
```

The last line is the fact that drives the proof: two points of the same interval are no further apart than the interval's length. The length `4/2^k` tends to 0. The lesson proves that by `2^k ≥ k + 1` (induction: `2^(k+1) = 2 · 2^k ≥ 2(k + 1) = 2k + 2 ≥ k + 2`), so `4/2^k ≤ 4/(k + 1)`, which is below ε once `k + 1 > 4/ε`.

Where each ingredient is used in the general proof: boundedness gives the first interval `I_0`. The count "infinitely many indices" survives each halving, and it is what allows a position larger than all earlier ones to be found at every step. Completeness produces the point `c = sup{l_k}`: the left endpoints form a nonempty set bounded above by `r_0`. The inequality `l_k ≤ c ≤ r_k` puts `c` in every interval: `c ≥ l_k` because `c` is an upper bound of the left endpoints, and `c ≤ r_k` because every `r_k` is an upper bound of all the left endpoints and `c` is the least upper bound. To check "all", fix `k` and consider any `j`:

- If `j ≥ k`, nesting gives `I_j ⊆ I_k`, hence `l_j ≤ r_k`.
- If `j < k`, left endpoints never move left, so `l_j ≤ l_k ≤ r_k`.

Both cases give `l_j ≤ r_k`. Therefore `r_k` bounds the entire set `{l_j}`, and its least upper bound `c` satisfies `c ≤ r_k`.

**In Python, line by line.** A program cannot decide "infinitely many indices". The snippet replaces that test with "which closed half holds terms at more of the first 10 000 indices", which is evidence and not proof. With that stand-in it reproduces the hand steps and continues to step 10.

<!-- run:037-11 -->
```python
from fractions import Fraction

WINDOW = 10000        # how many indices the program looks at; a stand-in for "infinitely many"


def a(n):
    """a_n = (-1)**n * (1 + 1/n): bounded, and it does not converge."""
    return (-1) ** n * (1 + Fraction(1, n))


terms = {n: a(n) for n in range(1, WINDOW + 1)}
left, right = Fraction(-2), Fraction(2)
chosen = 0                                      # the last selected index; none selected yet
print(" k | kept interval I_k   | indices in left half | in right half | keep  | n_k | a_(n_k)   | distance to -1 | bound 4/2^k")
for k in range(1, 11):
    middle = (left + right) / 2
    in_left = sum(1 for n, t in terms.items() if left <= t <= middle)
    in_right = sum(1 for n, t in terms.items() if middle <= t <= right)
    if in_left >= in_right:
        right, kept = middle, "left"
    else:
        left, kept = middle, "right"
    chosen = min(n for n, t in terms.items() if n > chosen and left <= t <= right)
    interval = f"[{left}, {right}]"
    print(f"{k:2} | {interval:19} | {in_left:20} | {in_right:13} | {kept:5} | {chosen:3} | {str(a(chosen)):9} | "
          f"{str(abs(a(chosen) + 1)):14} | {Fraction(4, 2**k)}")
```
<!-- out:037-11 -->
```text
 k | kept interval I_k   | indices in left half | in right half | keep  | n_k | a_(n_k)   | distance to -1 | bound 4/2^k
 1 | [-2, 0]             |                 5000 |          5000 | left  |   1 | -2        | 1              | 2
 2 | [-2, -1]            |                 5000 |             0 | left  |   3 | -4/3      | 1/3            | 1
 3 | [-3/2, -1]          |                    1 |          4999 | right |   5 | -6/5      | 1/5            | 1/2
 4 | [-5/4, -1]          |                    1 |          4998 | right |   7 | -8/7      | 1/7            | 1/4
 5 | [-9/8, -1]          |                    2 |          4996 | right |   9 | -10/9     | 1/9            | 1/8
 6 | [-17/16, -1]        |                    4 |          4992 | right |  17 | -18/17    | 1/17           | 1/16
 7 | [-33/32, -1]        |                    8 |          4984 | right |  33 | -34/33    | 1/33           | 1/32
 8 | [-65/64, -1]        |                   16 |          4968 | right |  65 | -66/65    | 1/65           | 1/64
 9 | [-129/128, -1]      |                   32 |          4936 | right | 129 | -130/129  | 1/129          | 1/128
10 | [-257/256, -1]      |                   64 |          4872 | right | 257 | -258/257  | 1/257          | 1/256
```

- `terms` is a dictionary from each index 1 to 10 000 to its exact term.
- `left, right` hold the endpoints of the current interval. `chosen` holds the last selected position; it starts at 0 so that the first selection can be any index.
- `in_left` counts the indices in the window whose terms lie in the closed left half; `in_right` does the same for the closed right half. `sum(1 for … if …)` adds a 1 for each index that passes the test.
- The `if` keeps the half with at least as many indices, by moving one endpoint to the middle. `right, kept = middle, "left"` assigns two names at once.
- `chosen = min(n for … if n > chosen and left <= t <= right)` picks the smallest position that is larger than the last one and whose term is in the kept interval. The condition `n > chosen` is what makes the positions strictly increase.
- Output, row 3: the left half `[−2, −3/2]` holds 1 index and the right half holds 4 999, so the right half is kept, as in the hand step. Rows 1 to 5 select consecutive odd positions 1, 3, 5, 7, 9 (the first four as by hand). From row 6 the positions skip odd indices (17, 33, 65, 129, 257), because the intervals shrink faster than `1/n` does.
- The last two columns show the selected term's distance to −1 and the bound `4/2^k`: in every row the distance is at most the bound.

What the run does not establish: that the kept half holds infinitely many indices (it counted to 10 000), and that the process can continue forever. The hand argument establishes both for this sequence, and the general proof for every bounded sequence.

**Picture.** Look at the bottom panel first. Each bar is the closed interval kept at one halving step, from `I_0 = [−2, 2]` at the top to `I_6` at the bottom; the tick marks at the ends of a bar are its endpoints, which belong to it. The bars are nested, each inside the one above, and each is half as long. The dashed vertical line at −1 passes through every bar: that is the common point `c`. Now the top panel: grey dots are all terms; they split into a branch above 1 and a branch below −1, so the sequence has no limit. The squares are the selected terms, and they move toward the dashed line at −1. Conclude: the theorem does not say the sequence settles; it finds an infinite selection that does.

![Top: terms of the sequence against the index, in two branches near 1 and −1, with selected terms on the lower branch boxed. Bottom: seven nested horizontal bars, each half the length of the one above, all containing the point −1](../../figures/037_bisection.png)

#### Idea 3: limits keep closed bounds, not strict ones

**Say it aloud.** "If every a sub n is at least a, and a sub n tends to c, then c is at least a." By meaning: "a weak inequality (≥ or ≤) passes to the limit".

**By hand, every step.** To show: if `a_n ≥ a` for all `n` and `a_n → c`, then `c ≥ a`.

```text
1. Suppose c < a.                           assumption for contradiction
2. Put ε = (a − c)/2 > 0.                   half the gap between c and a
3. There is N with |a_n − c| < ε for n ≥ N. convergence, used with this ε
4. For such n: a_n < c + ε                  the upper half of the two-sided form
5. c + ε = c + (a − c)/2 = (a + c)/2        arithmetic
6. (a + c)/2 < (a + a)/2 = a                c < a
7. So a_n < a, which contradicts a_n ≥ a.   the hypothesis used here
8. Therefore c ≥ a.
```

The strict version is false. `a_n = 1/(n + 1)` satisfies `a_n > 0` for every `n` and converges to 0, and `0 > 0` is false. Concrete terms: 1/2, 1/3, 1/4, …, all inside the open interval `(0, 1)`, with the limit 0 outside it. So a convergent sequence of points of `[a, b]` has its limit in `[a, b]`, while a convergent sequence of points of `(a, b)` may have its limit at an endpoint, outside `(a, b)`. Lesson 038 uses this three times, and each time the closed interval is what makes the proof work.

**Common mistake.** Offering a list of positions that is not strictly increasing as a "subsequence". The check below validates finite lists of built-in Python `int` positions for `a_n = (−1)^n`. It tests three position lists, then checks fractional and Boolean entries too.

<!-- run:037-12 -->
```python
def is_valid_selection(positions):
    """Validate a finite list of positive built-in int positions in strictly increasing order."""
    return all(type(p) is int and p >= 1 for p in positions) and all(
        x < y for x, y in zip(positions, positions[1:])
    )


candidates = {
    "even positions 2, 4, 6, 8, 10": [2, 4, 6, 8, 10],
    "a repeated position 2, 2, 4, 4, 6": [2, 2, 4, 4, 6],
    "out of order 4, 2, 8, 6, 10": [4, 2, 8, 6, 10],
}
for name, positions in candidates.items():
    values = [(-1) ** p for p in positions]
    print(f"{name:34} valid: {is_valid_selection(positions)!s:5} terms: {values}")

for positions in [[1.5, 2.5], [True, 2], [0, 2], []]:
    print(f"positions {positions!r}: valid finite selection: {is_valid_selection(positions)}")
```
<!-- out:037-12 -->
```text
even positions 2, 4, 6, 8, 10      valid: True  terms: [1, 1, 1, 1, 1]
a repeated position 2, 2, 4, 4, 6  valid: False terms: [1, 1, 1, 1, 1]
out of order 4, 2, 8, 6, 10        valid: False terms: [1, 1, 1, 1, 1]
positions [1.5, 2.5]: valid finite selection: False
positions [True, 2]: valid finite selection: False
positions [0, 2]: valid finite selection: False
positions []: valid finite selection: True
```

- `type(p) is int` checks for the built-in integer type, excluding floats and Booleans; `p >= 1` then checks positivity. Say: "p has exact type int and is at least one". Without the type check, `[1.5, 2.5]` and `[True, 2]` both pass the old comparisons. The [Python `type` documentation](https://docs.python.org/3.13/library/functions.html#type) describes the type object it returns.
- `zip(positions, positions[1:])` pairs each position with the next one; `all(x < y …)` requires every pair to increase strictly.
- All three lists give the terms 1, 1, 1, 1, 1, but only the first is a valid start of a subsequence. The other two print `False`.
- The added cases reject fractional positions, Boolean entries and zero. The empty list passes: it contains no invalid position or out-of-order pair. This checks a finite selection, possibly empty; it does not establish that infinitely many positions have been selected.

Why it matters: the proof that a subsequence of a convergent sequence has the same limit used `n_k ≥ k`, which needs strict increase. With repeats allowed, "select position 1 forever" would be a "subsequence", and every sequence would have a convergent one for a trivial reason. How to notice: check `positions[k] < positions[k + 1]` in code, or write the rule `n_k` explicitly and confirm `n_(k+1) > n_k`.

**Why a researcher cares.** Many convergence results in optimisation concern a subsequence or the best iterate, not the last one. A **parameter vector** is the ordered list of parameter values. An **iterate** is that vector after one update. Here is the notation needed to read one such result; the linked later lessons develop it.

- `w_k` is the parameter vector at update `k`; `F` is the loss as a function of those parameters. The **gradient**, `∇F(w_k)`, is the vector of local rates of change of `F`, one per parameter ([lesson 045](045_multivariable_derivatives_and_jacobians.md)).
- `‖g‖` is the Euclidean length of a vector: `‖g‖²` is the sum of the squares of its entries. `E[·]` means the probability-weighted mean over the random choices made by training ([lesson 054](../06_probability/054_expectation_and_conditional_expectation.md)). Thus `E[‖∇F(w_k)‖²]` is the average squared length of the gradient at update `k`.
- A **Lipschitz gradient** changes by at most one fixed multiple of the distance moved in parameter space. A **convex** function lies at or below the straight segment joining any two points on its graph; a **non-convex** function need not. These conditions are defined and used in [lesson 048](048_convexity_smoothness_and_gradient_descent.md).

Lesson 048 proves, for a loss bounded below with a Lipschitz gradient and a suitable fixed step size, that the smallest squared gradient among the first `K` iterates is at most a constant divided by `K`. Bottou, Curtis and Nocedal's survey (source 4) gives a different result under its stated smoothness, noise and diminishing-step-size assumptions: Theorem 4.9 says `lim inf E[‖∇F(w_k)‖²] = 0`, without requiring convexity.

For this nonnegative sequence, **lim inf** (say "limit inferior") is the limit of the infimum of each tail as the tail starts later. A value of zero means that some subsequence of these averages tends to zero. It does not give a small gradient at the last iterate of a finite run, nor does it replace `lim inf` by `lim`. The distinction is the point to take from this preview. Bolzano–Weierstrass also underlies the extreme value theorem in lesson 038: a continuous function on a closed bounded real interval attains its minimum. Later multivariable versions extend that statement to suitable sets of parameter vectors.

## Cauchy sequences describe convergence without naming a limit

A sequence is **Cauchy**, pronounced “KOH-shee,” if for every ε>0 there is N such that `|a_m−a_n|<ε` whenever m,n≥N. All sufficiently late terms must be mutually close. Merely requiring neighboring differences to become small is weaker.

Convergence implies the Cauchy property: place both terms within ε/2 of the limit and use the triangle inequality. Conversely, a real Cauchy sequence is bounded. Use its definition with tolerance one and compare every late term to one fixed a_N, then include the finite prefix in a larger bound. Bolzano–Weierstrass supplies a subsequence converging to some L. Given ε>0, choose the Cauchy threshold for ε/2, then a subsequence term beyond that threshold within ε/2 of L. Every original term past the threshold is within ε of L by the triangle inequality. Thus the whole sequence converges.

This derives Cauchy convergence from the supremum axiom. Rational sequences may be Cauchy without a rational limit: rational approximations to √2 illustrate the missing number. Establishing an irrational square root's existence will follow from the next lesson's intermediate value theorem. We have not used that example as a premise of the proofs above.

### Step by step: Cauchy sequences

This part slows down the Cauchy definition and its game, the difference between "all late terms are close to each other" and "neighbouring terms are close", both directions of the theorem with each hypothesis marked, a rational Cauchy sequence with no rational limit, and what a float sequence does to all of this.

#### Idea 1: the definition, read one quantifier at a time

```text
a is Cauchy   means   ∀ε > 0   ∃N   ∀m ≥ N   ∀n ≥ N   |a_m − a_n| < ε
```

**Say it aloud.** Symbol by symbol: "for every epsilon greater than zero there exists N such that for every m and every n, both greater than or equal to N, the absolute value of a sub m minus a sub n is less than epsilon". By meaning: "for every tolerance there is an index after which any two terms, however far apart their indices, are within that tolerance of each other". The name is said "KOH-shee". Do not say "consecutive terms get close": the definition compares every pair of late terms, not only neighbours.

**How to think about it.**

1. *What changed from the definition of convergence?* The limit `L` is gone. The test compares terms with each other. That is the point: you can check the Cauchy property without knowing, or even having a name for, the limit.
2. *Who chooses what?* The challenger picks ε. You reply with `N`. The challenger then picks two indices `m` and `n`, both at or after `N`, and may put them as far apart as they like: `m = N` and `n = N + 10^9` is a legal choice.
3. *What would break it?* Any way for late terms to stay apart: oscillation, as in `(−1)^n`, where `|a_N − a_(N+1)| = 2`; or slow unbounded drift, as in the sums `1 + 1/2 + … + 1/n` below.
4. *What is it not saying?* It does not name a limit. The theorem of this section says that in ℝ a limit exists; in ℚ it may not.

**By hand, every step.** Play the Cauchy game for `a_n = 1/n`.

```text
1. Let ε > 0. Choose an integer N > 1/ε, so 1/N < ε.         the same reply as in the convergence game
2. Let m ≥ N and n ≥ N.
3. 0 < 1/m ≤ 1/N and 0 < 1/n ≤ 1/N.                          larger index, smaller reciprocal
4. 1/m − 1/n < 1/m ≤ 1/N.                                    subtracting the positive number 1/n makes 1/m smaller
5. 1/n − 1/m < 1/n ≤ 1/N.                                    the same with the roles exchanged
6. |1/m − 1/n| is one of the two differences in steps 4 and 5, so |1/m − 1/n| < 1/N < ε.
```

Concrete round: ε = 1/10 gives `N = 11`. The pair `m = 11`, `n = 300` has `|1/11 − 1/300| = 289/3300 ≈ 0.0876 < 0.1`. With the too-early reply `N = 5`, the challenger picks `m = 5`, `n = 10`: `|1/5 − 1/10| = 1/10`, which is not less than 1/10.

**In Python, line by line.** The function tests every pair of indices in a finite range and returns the first pair that fails.

<!-- run:037-13 -->
```python
from fractions import Fraction


def cauchy_check(term, N, eps, last):
    """Test |a_m - a_n| < eps for every pair N <= m < n <= last. Return the first failing pair, or None."""
    values = [term(n) for n in range(N, last + 1)]
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            if not abs(values[i] - values[j]) < eps:
                return (N + i, N + j)
    return None


def recip(n):
    return Fraction(1, n)


harmonic_cache = {0: Fraction(0)}


def harmonic(n):
    """H_n = 1 + 1/2 + ... + 1/n, exactly; earlier sums are remembered in harmonic_cache."""
    for k in range(max(harmonic_cache) + 1, n + 1):
        harmonic_cache[k] = harmonic_cache[k - 1] + Fraction(1, k)
    return harmonic_cache[n]


eps = Fraction(1, 10)
print("a_n = 1/n, eps = 1/10, N = 11, pairs up to 300:", cauchy_check(recip, 11, eps, 300))
print("a_n = 1/n, eps = 1/10, N = 5,  pairs up to 300:", cauchy_check(recip, 5, eps, 300))
for N in [11, 50, 100]:
    print(f"H_n, eps = 1/10, N = {N:3}, pairs up to 300:", cauchy_check(harmonic, N, eps, 300))

# The stopping rule "stop when one step is smaller than tol" applied to H_n.
tol = Fraction(1, 1000)
n = 1
while harmonic(n + 1) - harmonic(n) >= tol:
    n += 1
print("step first below 1/1000 at n =", n, " H_n there =", f"{float(harmonic(n)):.4f}")
print("H_n 2000 terms later       =", f"{float(harmonic(n + 2000)):.4f}")
```
<!-- out:037-13 -->
```text
a_n = 1/n, eps = 1/10, N = 11, pairs up to 300: None
a_n = 1/n, eps = 1/10, N = 5,  pairs up to 300: (5, 10)
H_n, eps = 1/10, N =  11, pairs up to 300: (11, 13)
H_n, eps = 1/10, N =  50, pairs up to 300: (50, 56)
H_n, eps = 1/10, N = 100, pairs up to 300: (100, 111)
step first below 1/1000 at n = 1000  H_n there = 7.4855
H_n 2000 terms later       = 8.5837
```

- `cauchy_check(term, N, eps, last)` receives a function `term` as its first argument. Passing a function as a value was covered in lesson 034. `values` holds the terms at indices `N` to `last`.
- The two nested loops visit every pair `i < j` of positions in `values`. `N + i` and `N + j` turn positions in the list back into indices of the sequence. The first pair at distance at least ε is returned.
- `harmonic(n)` computes the sums `H_n = 1 + 1/2 + … + 1/n` exactly and stores each one in a dictionary, so that each sum is computed once.
- Output line 1: for `1/n` with the proof's reply `N = 11`, no failing pair up to index 300 (`None`). Line 2: with `N = 5` the pair (5, 10) fails, as by hand.
- Lines 3 to 5: for the harmonic sums `H_n`, a failing pair is found for each of the three thresholds tried: (11, 13), (50, 56), (100, 111).
- The last two lines apply a stopping rule to `H_n`: stop at the first `n` where one more term changes the sum by less than 1/1000. It stops at `n = 1000` with `H_n ≈ 7.4855`. Two thousand terms later the sum is 8.5837.

What this proves: nothing universal in the first line (it checked pairs up to 300); the six-step argument proves the Cauchy property of `1/n`. The failing pairs for `H_n` are genuine counterexamples to those three replies, and the next idea turns them into a proof that no reply works.

#### Idea 2: small steps are not enough

**Say it aloud.** Read `H_n` as "H sub n", the n-th **harmonic sum**: `H_n = 1 + 1/2 + 1/3 + … + 1/n`. Read `H_(2n) − H_n ≥ 1/2` as "H sub two n minus H sub n is at least one half". By meaning: "the terms from position n plus one to position two n add up to at least one half, wherever n is".

**How to think about it.** The step from `H_n` to `H_(n+1)` is `1/(n+1)`, which tends to 0. It is tempting to conclude that the sums settle. They do not: many small steps add up. The Cauchy definition guards against this because the challenger may pick `m` and `n` far apart. The right question is "how much can the sequence still move in total after index N", not "how big is the next step".

**By hand, every step.**

```text
To show: H_(2n) − H_n ≥ 1/2 for every n ≥ 1.
1. H_(2n) − H_n = 1/(n+1) + 1/(n+2) + … + 1/(2n)          the terms of H_(2n) that are not in H_n
2. There are n terms in this sum.                          positions n+1, n+2, …, 2n
3. Each term is at least 1/(2n).                           every denominator is at most 2n
4. So the sum is at least n × 1/(2n) = 1/2.

Concrete case n = 2: H_4 − H_2 = 1/3 + 1/4 = 7/12, and 7/12 ≥ 6/12 = 1/2.

Consequence 1: (H_n) is not Cauchy.
5. Take ε = 1/2. Let N be any proposed threshold.
6. Choose m = 2N and n = N. Both are ≥ N.
7. |H_(2N) − H_N| ≥ 1/2 = ε. The reply N fails. Every reply fails, so the quantifier ∃N fails for ε = 1/2.

Consequence 2: (H_n) is not bounded.
8. H_1 = 1; H_2 ≥ 1 + 1/2; H_4 ≥ 1 + 2/2; H_8 ≥ 1 + 3/2; in general H_(2^j) ≥ 1 + j/2.   add step 4 j times
9. 1 + j/2 exceeds any given number once j is large enough.                              Archimedean property
```

The snippet above shows the same thing with numbers: from `n = 1000` onward, each next increment `H_(n+1) − H_n` is below 1/1000, and the sum still rose from 7.4855 to 8.5837 over the next 2 000 terms.

**Picture.** Recall [lesson 014](../02_algebra/014_exponentials_and_logarithms.md): `log_b(x)` is the exponent to which base `b` must be raised to obtain `x`. On a logarithmic axis, equal distances represent equal factors; the gaps from 10 to 100 and from 100 to 1000 are equal. Start with the right panel. The horizontal axis is the index `n` on a logarithmic scale; the vertical axis is a difference of two sums. The round markers are single steps `H_(n+1) − H_n`: they fall toward 0. The square markers are blocks `H_(2n) − H_n`: they stay at or above the dotted line at 1/2 (the first block equals 1/2). Now the left panel: the solid line is `H_n` computed with 64-bit floats, and on the logarithmic index axis it keeps climbing in a nearly straight line. The dashed line is the same sum computed with 32-bit floats: near `n = 2^21` (the dotted vertical line) it goes flat. Conclude from the right panel that shrinking steps do not give the Cauchy property, and from the left panel that a computed sequence can go flat for a reason that has nothing to do with convergence.

![Left: harmonic partial sums against the index on a logarithmic axis, one curve still rising and a 32-bit curve that becomes flat near n equal to two to the power 21. Right: single steps falling to zero while block differences stay at or above one half](../../figures/037_harmonic.png)

**Common mistake.** Using "the next update changes the value by less than `tol`" as the test for convergence. That is the rule in snippet 037-13: it tests `H_(n+1) − H_n = 1/(n+1)`. With `tol = 1/1000`, it stops at `n = 1000` and reports `H_1000 ≈ 7.4855`. A rule testing the last update would instead test `H_n − H_(n−1) = 1/n`: equality at `n = 1000` fails the strict test, so it first stops at `n = 1001`, with `H_1001 ≈ 7.4865`. Both values are rounded to four decimal places. The sequence has no limit; at `n = 3000` the sum is approximately 8.5837, and by consequence 2 it passes every number. How to notice: look at the change over a long block of indices, such as from `n` to `2n`, and not only over one step. The repair: where a formula is available, bound the whole tail (a proved statement of the form `|a_m − a_n| ≤ g(N)` for all `m, n ≥ N`, with `g(N) → 0`); where no formula is available, report the rule you used and what it does not show.

#### Idea 3: both directions of the theorem

**By hand, every step.** Direction 1. To show: if `a_n → L`, then `a` is Cauchy.

```text
1. Let ε > 0. Then ε/2 > 0 is also a legal tolerance.
2. Convergence, used with ε/2: there is N with |a_n − L| < ε/2 for every n ≥ N.
3. Let m ≥ N and n ≥ N.
4. |a_m − a_n| = |(a_m − L) + (L − a_n)|          add and subtract L
5.             ≤ |a_m − L| + |L − a_n|            triangle inequality
6.             < ε/2 + ε/2 = ε                    step 2 for the index m and for the index n
```

The tolerance was split into two halves because two error terms were going to be added. This "ε over two" move is the most common move in the subject: decide how many pieces the triangle inequality will produce, and give each piece that fraction of ε.

Direction 2. To show: if `a` is Cauchy (a sequence of real numbers), then `a` converges.

```text
Part A: a is bounded.
1. Cauchy with ε = 1: there is N with |a_m − a_n| < 1 for all m, n ≥ N.
2. Fix m = N. For n ≥ N: |a_n| = |(a_n − a_N) + a_N| ≤ |a_n − a_N| + |a_N| < 1 + |a_N|.     triangle inequality
3. K = max(1 + |a_N|, |a_1|, …, |a_(N−1)|) bounds every term.          the same finite-head argument as before

Part B: a subsequence converges.
4. a is bounded, so by Bolzano–Weierstrass some subsequence a_{n_k} converges to a real number L.
   Completeness enters here, inside Bolzano–Weierstrass.

Part C: the whole sequence converges to L.
5. Let ε > 0.
6. Cauchy with ε/2: there is N with |a_m − a_n| < ε/2 for all m, n ≥ N.
7. Subsequence convergence with ε/2: there is K0 with |a_{n_k} − L| < ε/2 for all k ≥ K0.
8. Choose one k with k ≥ K0 and k ≥ N. Then n_k ≥ k ≥ N.           n_k ≥ k from the previous section
9. Let n ≥ N. Then
   |a_n − L| ≤ |a_n − a_{n_k}| + |a_{n_k} − L|                       triangle inequality through a_{n_k}
             < ε/2 + ε/2 = ε.                                        step 6 (both n and n_k are ≥ N) and step 7
```

Why the subsequence is needed: the Cauchy property says the late terms are close to each other, but gives no number for them to be close to. Bolzano–Weierstrass supplies the candidate `L`. Then the Cauchy property transfers "close to L" from the selected terms to every late term (step 9). Without Part B there is no `L` to put in the definition of convergence.

#### Idea 4: a rational Cauchy sequence with no rational limit

**How to think about it.** Direction 2 used completeness. In ℚ it fails, and the standard example is a sequence of rational numbers whose squares approach 2. The sequence below is the list of upper bounds from snippet 037-02: `x_0 = 2`, `x_(k+1) = (x_k + 2/x_k)/2`. Every term is rational. Its terms get close to each other very quickly. If it had a rational limit `x`, lesson 038's limit laws would give `x = (x + 2/x)/2`, which rearranges to `x² = 2`, and no rational number satisfies that (lesson 010). This paragraph is a preview: it uses a limit law from the next lesson, and nothing later in this lesson depends on it.

<!-- run:037-14 -->
```python
from fractions import Fraction

x = Fraction(2)
previous = None
squares = []
print(" k | x_k (exact)               | x_k squared minus 2 | |x_k - x_(k-1)|")
for k in range(6):
    gap = "" if previous is None else f"{float(abs(x - previous)):.3e}"
    print(f"{k:2} | {str(x):25} | {float(x * x - 2):19.3e} | {gap}")
    squares.append(x * x)
    previous = x
    x = (x + 2 / x) / 2
print("is any of these squares exactly 2?", any(s == 2 for s in squares))
```
<!-- out:037-14 -->
```text
 k | x_k (exact)               | x_k squared minus 2 | |x_k - x_(k-1)|
 0 | 2                         |           2.000e+00 | 
 1 | 3/2                       |           2.500e-01 | 5.000e-01
 2 | 17/12                     |           6.944e-03 | 8.333e-02
 3 | 577/408                   |           6.007e-06 | 2.451e-03
 4 | 665857/470832             |           4.511e-12 | 2.124e-06
 5 | 886731088897/627013566048 |           2.544e-24 | 1.595e-12
is any of these squares exactly 2? False
```

- `x` is an exact `Fraction` throughout; `float(...)` is used only to print small numbers in scientific notation. `2.451e-03` means 2.451 × 10⁻³.
- `squares.append(x * x)` stores each exact square. `any(s == 2 for s in squares)` asks whether one of them equals 2 exactly.
- Output: the terms 2, 3/2, 17/12, 577/408, …; the excess of the square over 2 falls from 2 to about 2.5 × 10⁻²⁴ in five steps; the gap between consecutive terms falls to about 1.6 × 10⁻¹². No square equals 2.

The gaps shown are between consecutive terms, and Idea 2 said that small consecutive gaps are not enough. Here they are enough for a different reason: the sequence is decreasing and bounded below (every term is a positive upper bound of the set `T`), so by the monotone convergence theorem it converges in ℝ, and a convergent sequence is Cauchy by Direction 1.

#### Idea 5: float sequences

**How to think about it.** A float sequence takes values in a finite set. That changes what "Cauchy" and "convergent" can mean for it. If a float sequence is Cauchy in the literal sense, take ε smaller than the smallest gap between two different values that the sequence takes after some index; then the late terms must be equal. So a float sequence satisfies the definition only by becoming constant. The useful question about a computed sequence is therefore different: "is the constant value it reached close to the limit of the real sequence it was meant to compute, and did that real sequence have a limit at all?"

**In Python, line by line.** The snippet computes the harmonic sums twice with NumPy, the array library: once with 32-bit floats (`np.float32`: 1 sign bit, 8 exponent bits and 23 stored fraction bits) and once with 64-bit floats. `np.cumsum` returns the running sums of an array: its entry at position `i` is the sum of the entries up to position `i`.

The **significand** is the significant part of a floating-point number. For a normal positive `float32` it has the binary form `1.b₁…b₂₃`, multiplied by a power of two. The leading 1 is implicit; the 23 stored fraction bits are called "mantissa" bits in NumPy's documentation. Near 15.4, the scale is `2³`, because `2³ = 8 ≤ 15.4 < 16 = 2⁴`. Changing the last stored bit changes the value by `2³ × 2⁻²³ = 2⁻²⁰`. This derives the spacing that the snippet measures; half of it is `2⁻²¹`.

<!-- run:037-15 -->
```python
import numpy as np

n_terms = 3_000_000
k = np.arange(1, n_terms + 1, dtype=np.float64)
terms32 = (1.0 / k).astype(np.float32)            # each 1/k stored as a 32-bit float
partial32 = np.cumsum(terms32, dtype=np.float32)  # running sums, each addition rounded to 32 bits
partial64 = np.cumsum(1.0 / k)                    # the same running sums in 64-bit floats

changed = partial32[1:] != partial32[:-1]         # True where adding a term moved the sum
last_change = int(np.nonzero(changed)[0][-1]) + 2
print("last index n at which the float32 sum moved:", last_change)
print("2**21 =", 2**21)
print("stalled float32 value:", float(partial32[-1]))
for n in [1000, 100_000, 2_097_152, 3_000_000]:
    print(f"n = {n:9,}: float32 sum {float(partial32[n - 1]):.6f}   float64 sum {partial64[n - 1]:.6f}")
print("spacing of float32 numbers near 15.4:", float(np.spacing(np.float32(15.4))))
print("the term 1/2097152 as float32      :", float(terms32[2_097_151]))
```
<!-- out:037-15 -->
```text
last index n at which the float32 sum moved: 2097151
2**21 = 2097152
stalled float32 value: 15.403682708740234
n =     1,000: float32 sum 7.485478   float64 sum 7.485471
n =   100,000: float32 sum 12.090851   float64 sum 12.090146
n = 2,097,152: float32 sum 15.403683   float64 sum 15.133307
n = 3,000,000: float32 sum 15.403683   float64 sum 15.491339
spacing of float32 numbers near 15.4: 9.5367431640625e-07
the term 1/2097152 as float32      : 4.76837158203125e-07
```

- `k = np.arange(1, n_terms + 1, dtype=np.float64)` is the array 1.0, 2.0, …, 3000000.0. `1.0 / k` divides elementwise: the array of terms `1/k`.
- `.astype(np.float32)` converts each term to a 32-bit float. `np.cumsum(terms32, dtype=np.float32)` adds them from left to right, rounding each partial sum to 32 bits. `partial32[n - 1]` is the computed `H_n` (array positions start at 0).
- `partial32[1:]` omits the first sum; `partial32[:-1]` omits the last. Their paired entries at position `j` are `partial32[j+1]` and `partial32[j]`, the computed sums `H_(j+2)` and `H_(j+1)`. `!=` compares each pair, giving the Boolean array `changed`.
- `np.nonzero(changed)` returns a tuple with one index array per dimension ([documentation](https://numpy.org/doc/2.5/reference/generated/numpy.nonzero.html)). This array has one dimension, so `[0]` selects its sole index array; `[-1]` takes the last index `j` in it. The later sum of that pair is `H_(j+2)`, which explains `+ 2`. For the small array `[1, 1.5, 1.5, 1.75]`, the comparisons are `[True, False, True]`: the true positions are 0 and 2, so the last move produces sum number `2 + 2 = 4`. The code assumes at least one comparison is true, as it is in this run.
- Output: the 32-bit sum last moved at `n = 2097151`, one index before `2^21 = 2097152`, and stays at 15.403682708740234 from there on. The 64-bit sum keeps growing: 15.133307 at `n = 2^21` and 15.491339 at three million.
- `np.spacing(np.float32(15.4))` is the gap between neighbouring 32-bit floats near 15.4: about 9.54 × 10⁻⁷, which is `2^(−20)`. The term `1/2097152` is about 4.77 × 10⁻⁷, exactly half of that gap. A term of at most half the gap can be rounded away entirely, and in this run every term from that index on was.
- The 32-bit and 64-bit columns also differ before the stall (12.090851 against 12.090146 at `n = 100000`): rounding error accumulated over the earlier additions.

Read the result in the lesson's vocabulary. The real sequence `H_n` is unbounded and not Cauchy (Idea 2). The 32-bit computed sequence is eventually constant, so as a sequence of numbers it converges, to 15.403682708740234. The computed limit is a fact about 32-bit rounding, not about the harmonic sums. A stopping rule of the form "stop when the value no longer changes" would have reported it as the answer.

**Why a researcher cares.** When the limiting loss is unknown, one practical stopping test compares late loss values with each other, resembling a finite check of the Cauchy condition. Other tests compare the loss with a known target or the gradient norm with a tolerance. For example, if `F(w) = w²` and `w_n = 2^(−n)`, the loss is `F(w_n) = 2^(−2n)`, with known limit zero. The test `F(w_n) < ε` compares one loss with that target. This section shows two ways that comparisons between late values can mislead. First, a one-step test passes for sequences that are still drifting; the main tutorial's [Chapter 18, section 18.10](../../../tutorial/18_optimization_deep_dive.md) describes the training version, a plateau "followed by a drop" when the model finds a mechanism. A sound report compares windows that are far apart and says how long the run was. Second, a quantity accumulated in low precision can stop changing because the increments fell below half the float spacing; [Chapter 40](../../../tutorial/40_numerics_and_mixed_precision.md) treats this for 16-bit training, where it happens after far fewer steps. When a paper says "we trained to convergence", the questions to ask are: which sequence, compared over which window, with which tolerance, in which precision?

## Mental model

Think of convergence as answering any requested error tolerance with a permanent threshold. Think of completeness as ensuring that certain indefinitely refined bounds identify a real number. A finite animation can illustrate refinement but cannot show every future term or manufacture a proof of the completeness axiom.

## Speaking the language

Read `∀ε>0 ∃N ∀n≥N` as “for every positive tolerance there exists a threshold after which every index qualifies.” Semantically, ε is supplied first; N must then control an entire tail. Read `L=sup S` as “L is the least upper bound of S,” requiring both an upper bound and leastness. “Some subsequence converges” is an existence claim about selected increasing indices, not a claim about all subsequences.

## Translation practice

“The error of a_n=1−2^(−n) is below one tenth” translates to `|a_n−1|=2^(−n)<1/10`. In Python, `abs(term - 1) < tolerance` compares the exact rational values below; it does not establish the condition for infinitely many n. Predict each row before running.

```python
from fractions import Fraction

tolerance = Fraction(1, 10)
for n in range(1, 5):
    term = 1 - Fraction(1, 2**n)
    error = abs(term - 1)
    print(n, term, error, error < tolerance)
```

Expected output:

```text
1 1/2 1/2 False
2 3/4 1/4 False
3 7/8 1/8 False
4 15/16 1/16 True
```

`Fraction` stores exact numerator/denominator arithmetic. `range(1,5)` visits four indices; assignment rebinds names on each iteration. Explain aloud why monotonicity of 2^(−n), together with the fourth row, proves the bound for every n≥4. Repair “four successful calculations prove convergence”: these rows are evidence about four terms; the general inequality and quantifiers provide the proof.

## Exercises

1. Give the supremum and maximum, if any, of S={1−1/n:n≥1}.
2. Translate |x−3|<0.2 into two inequalities.
3. Choose a valid threshold proving 3/n→0 for a general ε>0.
4. Explain why two claimed limits two and five contradict the definition.
5. Does boundedness alone imply convergence? Give a counterexample and two convergent subsequences.
6. A nonincreasing sequence is bounded below by −4. Must its limit equal −4?
7. Starting with an interval of length eight, bound the distance from a selected term to the common point after ten halvings.
8. Give the Cauchy definition and explain why convergence implies it.
9. If a_n lies in (0,1), must a subsequential limit lie in (0,1)?
10. Repair “a monotone sequence converges” by stating the missing boundedness condition for each direction.

## Worked solutions

1. The supremum is one. Every term is below one, and the Archimedean argument above excludes every smaller upper bound. There is no maximum: a_{n+1}>a_n.
2. The statement means −0.2<x−3<0.2, equivalently 2.8<x<3.2. Both endpoints are excluded.
3. Choose any integer N>3/ε. For every n≥N, |3/n|≤3/N<ε. The choice depends on ε, not on a later n.
4. Use ε=1. Past both thresholds, their distance three would be at most the sum of two distances each below one, hence below two. This is impossible.
5. No. (−1)^n is bounded but has the even-index subsequence constantly one and odd-index subsequence constantly −1. A convergent original sequence would force both limits to agree.
6. No. The constant sequence zero is nonincreasing and bounded below by −4, but converges to zero. Its limit is the infimum of its terms, not an arbitrary lower bound.
7. The interval length is 8/2^10=1/128, so the distance is at most 1/128. Membership in the same interval supplies this bound; it need not be attained.
8. For every ε>0, some N makes |a_m−a_n|<ε for all m,n≥N. For a convergent sequence, put both terms within ε/2 of its limit, then add their distances.
9. No. The sequence 1/(n+1) lies in (0,1) and converges to zero. Closed bounds survive limits; strict bounds need not.
10. A nondecreasing sequence converges if bounded above; a nonincreasing sequence converges if bounded below. The sequence a_n=n shows why a direction without a bound is insufficient.

## Checkpoint

Explain which single additional real-number axiom powered the proofs. Prove a simple sequence limit with its quantifiers, distinguish a supremum from a maximum, and reconstruct the interval-bisection subsequence argument. Identify exactly why the Cauchy argument needs a convergent subsequence. The construction of the real-number system itself remains outside this lesson; completeness was an explicit starting axiom.

[Previous lesson](../04_python/036_files_and_data_validation.md) · [Next lesson](038_limits_and_continuity.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

When a text, a talk or your own notes say "converges", "bounded", "supremum" or "limit", ask these in order.

1. **Which sequence?** Name the object that is indexed and the index: loss per step, parameter vector per step, learning rate per step, error per number of samples. A claim about the loss values is not a claim about the parameters.
2. **Converges to what?** Is a limit named, or only its existence claimed (monotone convergence, Cauchy)? Is the claimed limit the least bound or merely some bound?
3. **Which quantifier order?** Is it "for every ε there is N" (convergence), or "there is N for every ε" (eventually constant)? Does `N` depend on anything other than ε?
4. **Is there an `N(ε)`?** A proof that gives `N` as a formula gives a rate: how much more work one more digit costs. A proof that only shows `N` exists gives no rate.
5. **Whole sequence, some subsequence, or best iterate?** "lim", "lim inf", "min over the first K iterates" and "some subsequence" are four different claims.
6. **Which hypotheses, and where is each used?** Bounded and monotone? Bounded only? Drop each hypothesis in turn and look for the counterexample: `n`, `(−1)^n`, the harmonic sums.
7. **Proof or finite check?** A proof covers every index. A run covers the indices it visited. Which of the two supports the sentence being written?
8. **Real numbers or floats?** Has the computed sequence stopped changing because of rounding? Would the conclusion survive a change of precision?

### Where this lives in real systems

Each pointer below was opened and read on 2026-12-08.

- **The learning-rate schedule is a sequence with a limit.** [`code/transformer.py`, lines 318–321](../../../code/transformer.py): `noam_lr(step, d_model=512, warmup=4000, factor=1.0)` returns `factor * d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)`. With those default arguments, from step 4000 onward the rate is `1/√(512 · step)`, which converges to 0. Problem 6 below finds the `N` for a given ε. The paper states the formula in its section 5.3 (source 9).
- **Warmup and decay, measured.** [Chapter 18, section 18.4](../../../tutorial/18_optimization_deep_dive.md) trains the same model with three schedules and reports final losses 2.440, 0.923 and 0.686. Its own caution, "each row is one run (seed 0)", is this lesson's distinction between a finite check and a general claim.
- **Reading a loss curve.** [Chapter 18, section 18.10](../../../tutorial/18_optimization_deep_dive.md): plateaus followed by drops, and a loss floor that is not zero. These are the "small steps are not Cauchy" and "a bound is not the limit" points of this lesson, in training terms.
- **Floats have a largest and a smallest finite value.** [`code/transformer.py`, line 63](../../../code/transformer.py) uses `torch.finfo(scores.dtype).min` as the fill value for masked attention scores. [Chapter 40, section 40.1](../../../tutorial/40_numerics_and_mixed_precision.md) explains how a float is stored and why its spacing grows with its size.
- **Tolerance tests.** [`code/test_transformer.py`, line 43](../../../code/test_transformer.py): `assert torch.allclose(ours, ref, atol=1e-5)` checks, for finite entries, `|ours_i − ref_i| ≤ atol + rtol · |ref_i|`, with default `rtol = 1e-5` ([PyTorch documentation](https://docs.pytorch.org/docs/2.15/generated/torch.allclose.html)). This uses a non-strict inequality and a relative term. For `ref = 1000` and `ours = 1000.005`, the difference is approximately 0.005: larger than `atol`, yet below the allowed `0.00001 + 0.00001 × 1000 = 0.01001`. The call passes; a strict absolute test with ε = 10⁻⁵ fails. Setting `rtol=0` removes the relative term, but still tests `≤`.
- **The first meeting with limits in the main tutorial.** [Math foundations 3A, section B.6](../../../tutorial/00_math_foundations_3a_change_to_gradient.md), "What approaching a value means", gives the informal version: "a limit is a promise about every sufficiently near permitted input. Samples are spot checks of that promise". This lesson is the precise form of that promise for sequences.
- **Convergence guarantees with a rate.** Lesson [048](048_convexity_smoothness_and_gradient_descent.md) proves an `O(1/K)` bound on the objective error of gradient descent for convex functions with Lipschitz gradients. Here `O(1/K)` (say "big O of one over K") means the nonnegative error is at most `C/K` for a fixed constant `C` and all sufficiently large `K`. The objective error is the loss minus its minimum value. The same lesson bounds "the smallest squared gradient among those K states" without convexity. The subsequence section above glosses gradient, convexity and the Lipschitz condition; lesson 048 supplies the full assumptions and proofs.

### A small investigation

**Question.** Four sequences all converge to 0: `1/√n`, `1/n`, `1/n²` and `2^(−n)`. When the tolerance ε is made ten times smaller, how much later does the threshold `N` become for each?

**Prediction, written before running.** Recall that `log₂(x)` is the exponent `q` with `2^q = x`; for example, `log₂(8) = 3`. Solve `|a_n| < ε` for `n` in each case. `1/n < ε` needs `n > 1/ε`: ten times smaller ε, ten times larger `N`. `1/n² < ε` needs `n > 1/√ε`: `N` grows by the factor `√10 ≈ 3.16`. `1/√n < ε` needs `n > 1/ε²`: `N` grows by the factor 100. `2^(−n) < ε` needs `n > log₂(1/ε)`: `N` grows by adding about `log₂ 10 ≈ 3.32` each time, so the ratio of consecutive thresholds goes toward 1.

**Method.** For ε = 10⁻¹, 10⁻², 10⁻³, 10⁻⁴, find the smallest valid `N` for each sequence by an exact search, with no formula for `N` built in. Each test `|a_n| < ε` is written with integers and `Fraction` only. Each sequence is positive and decreases to zero. Convergence to zero guarantees that some sufficiently large index passes the test, so doubling eventually stops. Decrease ensures that every later index also passes, which makes the halving search valid. Together these properties let the search find the first passing index.

**Criterion, decided before running.** The prediction is confirmed if, going from ε = 10⁻³ to 10⁻⁴, the ratio of thresholds is within 1 percent of 10 for `1/n`, within 1 percent of 3.16 for `1/n²`, within 1 percent of 100 for `1/√n`, and if the threshold for `2^(−n)` grows by 3 or 4.

<!-- run:037-16 -->
```python
from fractions import Fraction
import math


def smallest_N(inside, start=1):
    """Smallest N >= start such that inside(N) is True, for a test that is False and then True forever."""
    hi = start
    while not inside(hi):
        hi *= 2
    lo = max(start, hi // 2)
    while lo < hi:
        mid = (lo + hi) // 2
        if inside(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def tests(eps):
    """For each sequence, an exact test of |a_n - 0| < eps, written with integers and Fractions only."""
    return {
        "1/n":       lambda n: Fraction(1, n) < eps,
        "1/n^2":     lambda n: Fraction(1, n * n) < eps,
        "1/sqrt(n)": lambda n: 1 < eps * eps * n,            # 1/sqrt(n) < eps  is the same as  1 < eps^2 * n
        "2^(-n)":    lambda n: Fraction(1, 2**n) < eps,
    }


print("eps      |       1/n |   1/n^2 |   1/sqrt(n) | 2^(-n)")
rows = {}
for power in range(1, 5):
    eps = Fraction(1, 10**power)
    row = {name: smallest_N(test) for name, test in tests(eps).items()}
    rows[power] = row
    print(f"10^-{power}    | {row['1/n']:9,} | {row['1/n^2']:7,} | {row['1/sqrt(n)']:11,} | {row['2^(-n)']:6}")

print("growth of N when eps shrinks from 10^-3 to 10^-4:")
for name in ["1/n", "1/n^2", "1/sqrt(n)", "2^(-n)"]:
    print(f"  {name:10} N goes {rows[3][name]:>9,} -> {rows[4][name]:>11,}   ratio {rows[4][name] / rows[3][name]:.2f}")
print("log2(10) =", f"{math.log2(10):.2f}", "(the number of extra halvings needed per factor of ten)")
```
<!-- out:037-16 -->
```text
eps      |       1/n |   1/n^2 |   1/sqrt(n) | 2^(-n)
10^-1    |        11 |       4 |         101 |      4
10^-2    |       101 |      11 |      10,001 |      7
10^-3    |     1,001 |      32 |   1,000,001 |     10
10^-4    |    10,001 |     101 | 100,000,001 |     14
growth of N when eps shrinks from 10^-3 to 10^-4:
  1/n        N goes     1,001 ->      10,001   ratio 9.99
  1/n^2      N goes        32 ->         101   ratio 3.16
  1/sqrt(n)  N goes 1,000,001 -> 100,000,001   ratio 100.00
  2^(-n)     N goes        10 ->          14   ratio 1.40
log2(10) = 3.32 (the number of extra halvings needed per factor of ten)
```

Reading the code: `smallest_N(inside)` receives a test function. The first `while` doubles `hi` until the test passes, so the first passing index is between `hi // 2` and `hi`. The second `while` halves that range: `mid` is the middle index; if the test passes there, the answer is at or below `mid`; otherwise it is above. `tests(eps)` returns a dictionary of four small unnamed functions (`lambda n: …`), one per sequence. The test for `1/√n` avoids square roots: for positive numbers, `1/√n < ε` holds exactly when `1 < ε² n` (square both sides, then multiply by `n`).

**Result.** All four parts of the criterion hold. From ε = 10⁻³ to 10⁻⁴ the threshold for `1/n` goes from 1 001 to 10 001 (ratio 9.99), for `1/n²` from 32 to 101 (ratio 3.16), for `1/√n` from 1 000 001 to 100 000 001 (ratio 100.00), and for `2^(−n)` from 10 to 14 (an increase of 4). The picture shows the same thresholds on logarithmic axes, extended to ε = 10⁻⁶ with the formulas: three straight lines of different slopes, and a nearly flat curve for `2^(−n)`.

![Smallest threshold N against the tolerance on logarithmic axes for four sequences; the line for one over root n is steepest, then one over n, then one over n squared, and the curve for two to the minus n is almost flat](../../figures/037_rates.png)

**Picture.** Look first at the right edge, ε = 10⁻⁶. The four markers there are 1 000 000 000 001, 1 000 001, 1 001 and 20: about a trillion, a million, a thousand and twenty. All four sequences "converge to 0"; the word hides a factor of about fifty billion in cost. The axes: tolerance on the horizontal axis, smaller to the right; smallest valid threshold on the vertical axis; both logarithmic. To read the slope, take base-ten logarithms: `log₁₀(N) ≈ −p · log₁₀(ε) = p · (−log₁₀(ε))`. The coordinate `−log₁₀(ε)` increases from 1 to 6 as ε decreases to the right. Thus the ideal power law `N = ε^(−p)` gives a straight line with slope `+p` in these coordinates. Integer thresholds lie near that line; the small deviations at loose tolerances come from rounding up to the first passing integer.

**What it means.** These are the four rates that optimisation papers quote. An error bound of the form `C/√K` after `K` steps is the `1/√n` line: a hundred times more steps for one more decimal digit. `C/K` is the `1/n` line. A bound `C · r^K` with `0 < r < 1`, called linear or geometric convergence, is the `2^(−n)` curve: a fixed number of extra steps per digit. Knowing that a method converges says very little; knowing its `N(ε)` says what an experiment will cost.

**What would have changed my mind.** A ratio far from the predicted one would have meant an error in the algebra saying that `|a_n| < ε` holds exactly when `n > …` or in the exact test. If the doubling search never ended, it would never reach an index that passes; decrease alone does not rule that out. For example, `a_n = 1 + 1/n` decreases because `a_(n+1) − a_n = −1/(n(n+1)) < 0`, but every term exceeds 1, so no index passes for a band of half-width `1/2` around zero. Conversely, terms may fluctuate within the band while the tolerance test stays true. What the halving search needs is that a passing test never becomes false at a later index. The run covers four tolerances; the formulas for `N` are proved by the algebra in the prediction, not by the run.

### Say it in one minute

"The real numbers are the rationals' arithmetic and order plus one more rule, completeness: every nonempty set that is bounded above has a least upper bound, which need not be in the set. A sequence converges to L when, for every positive tolerance epsilon, there is an index N after which every term is within epsilon of L. The order matters: epsilon is given first, N answers it, and N must work for all later indices. To prove convergence I give a rule that turns any epsilon into an N; for one over n the rule is any integer above one over epsilon. To disprove it I name one epsilon that no N can meet; for minus one to the n, epsilon equals one works. Limits are unique and convergent sequences are bounded, both by the triangle inequality. Completeness gives three existence theorems: a nondecreasing sequence bounded above converges to its supremum, and a nonincreasing sequence bounded below converges to its infimum; a bounded sequence has a convergent subsequence; and a Cauchy sequence, one whose late terms are all close to each other, converges. Small consecutive steps are not the Cauchy property: the harmonic sums have steps that go to zero and no limit. A computer check covers finitely many indices, and floats are a finite set, so a computed sequence that stops changing is evidence to examine and not a proof of convergence."

## More practice, fully worked

Try each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

Prove that `a_n = (2n + 1)/(n + 3)` converges to 2. Give the threshold for ε = 1/10 and for ε = 1/100.

**Worked solution.**

```text
1. a_n − 2 = (2n + 1)/(n + 3) − 2(n + 3)/(n + 3)       write 2 over the common denominator
2.         = (2n + 1 − 2n − 6)/(n + 3)                  subtract the numerators; 2(n + 3) = 2n + 6
3.         = −5/(n + 3)
4. |a_n − 2| = 5/(n + 3)                                n + 3 is positive
5. 5/(n + 3) < ε  exactly when  n + 3 > 5/ε             multiply by the positive (n + 3)/ε
6.                exactly when  n > 5/ε − 3
7. Let ε > 0. Choose an integer N ≥ 1 with N > 5/ε − 3.          Archimedean property
8. For n ≥ N: n + 3 ≥ N + 3 > 5/ε, so |a_n − 2| = 5/(n + 3) < ε.  a larger denominator gives a smaller fraction
```

For ε = 1/10: `5/ε − 3 = 47`, so `N = 48`. Check: `|a_48 − 2| = 5/51 < 5/50 = 1/10`. And `N = 47` fails: `5/50 = 1/10` is not below 1/10. For ε = 1/100: `5/ε − 3 = 497`, so `N = 498`, and `5/501 < 1/100`. Check of step 3 with a number: `a_7 = 15/10 = 3/2`, and `−5/(7 + 3) = −1/2 = 3/2 − 2`.

### Problem 2 (supremum, maximum, infimum, minimum)

For each set give the supremum, the maximum, the infimum and the minimum, or say that one does not exist. (a) `A = {(−1)^n / n : n ≥ 1}`. (b) `B = {n/(n + 1) : n ≥ 1}`.

**Worked solution.** (a) The members are −1, 1/2, −1/3, 1/4, −1/5, … The positive members are `1/n` for even `n`: 1/2, 1/4, 1/6, …, and the largest is 1/2. Every negative member is below every positive one. So 1/2 is a member and an upper bound: maximum 1/2, and therefore supremum 1/2. The negative members are `−1/n` for odd `n`: −1, −1/3, −1/5, …, and the smallest is −1 (the others have smaller magnitude). So −1 is a member and a lower bound: minimum −1, infimum −1. (b) The members are 1/2, 2/3, 3/4, …; `n/(n + 1) = 1 − 1/(n + 1)`, which increases with `n` and is always below 1. Minimum: 1/2 (the first and smallest member), so infimum 1/2. Supremum: 1, by the same argument as for `1 − 1/n`: for `U < 1` choose `n + 1 > 1/(1 − U)`. Maximum: none, because every member is below 1 and is exceeded by the next member.

### Problem 3 (find and repair the error)

A student writes: "Uniqueness of limits. Suppose `a_n → L` and `a_n → M` with `L ≠ M`. Let ε = |L − M|. Past both thresholds, `|L − M| ≤ |L − a_n| + |a_n − M| < ε + ε = 2|L − M|`. This is a contradiction, so `L = M`." Find the error and repair the proof.

**Worked solution.** Every line up to the last inequality is correct. The error is the word "contradiction". The derived statement is `|L − M| < 2|L − M|`. Write `d = |L − M| > 0`: the statement is `d < 2d`, and dividing by the positive `d` gives `1 < 2`, which is true. A true statement contradicts nothing. The tolerance was too generous: bands of half-width `d` around `L` and `M` overlap (each contains the midpoint, and more), so a term can be in both. Repair: choose ε so that `2ε ≤ d`. With ε = `d/2` the chain gives `d < d`, false. With ε = `d/3`, as in the lesson, it gives `d < 2d/3`, false. Concrete check of the overlap: `L = 2`, `M = 5`, `d = 3`. Bands of half-width 3 are `(−1, 5)` and `(2, 8)`; the term 3.5 lies in both. Bands of half-width 3/2 are `(1/2, 7/2)` and `(7/2, 13/2)`; no number is in both. The habit to take from this: after "contradiction", say which two statements contradict each other.

### Problem 4 (explain aloud)

A colleague plots the first million terms of a sequence, sees them inside a band of half-width 0.001 around 3 from index 5 000 on, and says "so it converges to 3". Explain aloud, in under a minute, what the plot does and does not establish and what would establish the claim.

**Model answer.** "The plot shows that for one tolerance, 0.001, the terms from index five thousand to one million are within tolerance of 3. Convergence asks for more in two directions. It asks about every tolerance, including ones far smaller than 0.001. And for each tolerance it asks about every index past the threshold, and there are infinitely many beyond a million. A sequence can agree with yours for a million terms and then leave the band; nothing in a finite list rules that out. So the plot is evidence, and it is useful evidence: it suggests the limit 3 and it would have caught a wrong guess. To establish convergence I need the rule that generates the terms. From the rule I would bound the distance from a sub n to 3 by an expression in n that I can make smaller than any epsilon by taking n large, and that argument would cover all indices at once. If there is no rule, because the terms come from an experiment, then the honest statement is the one the plot supports: within 0.001 of 3 from index five thousand to one million."

### Problem 5 (coding)

For `a_n = (3n + 2)/(n² + 1)`, prove `a_n → 0` with an explicit threshold, then write `N_for(eps)` and test it. Compare the proof's threshold with the smallest threshold that the test finds.

**Worked solution.** The exact inequality `(3n + 2)/(n² + 1) < ε` is a quadratic inequality in `n`. A proof does not need the exact answer. Replace the expression by a larger and simpler one.

```text
1. 3n + 2 ≤ 3n + 2n = 5n                    2 ≤ 2n because n ≥ 1
2. n² + 1 > n²                              a larger denominator gives a smaller fraction
3. |a_n| = (3n + 2)/(n² + 1) < 5n/n² = 5/n  steps 1 and 2: numerator made larger, denominator made smaller
4. Let ε > 0. Choose N > 5/ε. For n ≥ N: |a_n| < 5/n ≤ 5/N < ε.
```

<!-- run:037-17 -->
```python
from fractions import Fraction
import math


def a(n):
    return Fraction(3 * n + 2, n * n + 1)


def N_for(eps):
    """For a positive Fraction eps, return an integer N > 5/eps, using |a_n| < 5/n."""
    return math.floor(5 / eps) + 1


print("eps    | N from the proof | a_N as a decimal | 5000 later terms below eps | smallest N that passes up to there")
for eps in [Fraction(1, 2), Fraction(1, 10), Fraction(1, 100)]:
    N = N_for(eps)
    ok = all(abs(a(n)) < eps for n in range(N, N + 5000))
    n = N
    while n > 1 and abs(a(n - 1)) < eps:
        n -= 1
    print(f"{str(eps):6} | {N:16} | {float(a(N)):16.6f} | {str(ok):26} | {n}")
```
<!-- out:037-17 -->
```text
eps    | N from the proof | a_N as a decimal | 5000 later terms below eps | smallest N that passes up to there
1/2    |               11 |         0.286885 | True                       | 7
1/10   |               51 |         0.059570 | True                       | 31
1/100  |              501 |         0.005996 | True                       | 301
```

The proof's thresholds are 11, 51 and 501. Walking backwards from each while the earlier term is still inside the band reaches 7, 31 and 301. So the proof's `N` is valid and is not the smallest. That is acceptable: the definition asks for some `N`. The bound `5/n` threw away a little (it replaced 2 by `2n` and dropped the `+ 1`), and the price is a threshold about 5/3 times larger than necessary. The backward walk is exact because the proof establishes the whole tail from the initial `N`, and each decrement checks the newly included term. At each stage every term from the current `n` onward is inside the band. If `a_(n−1)` also passes, this remains true after replacing `n` by `n−1`. If the walk stops with `n > 1`, index `n−1` fails; every earlier proposed threshold includes that failing index and therefore fails too. If the walk reaches 1, there is no earlier positive index. This argument does not require decreasing terms. The finite check of 5 000 later terms alone would not supply the initial guarantee; the proof does.

### Problem 6 (connects to machine learning)

The Transformer's learning rate at step `s` is `η(s) = d^(−0.5) · min(s^(−0.5), s · w^(−1.5))` with `d = 512` and warmup `w = 4000` ([`code/transformer.py`, lines 318–321](../../../code/transformer.py)). (a) Show that for `s ≥ w` the rate is `1/√(d s)`. (b) Prove `η(s) → 0` by giving `N(ε)`. (c) From which step on is the rate below 10⁻⁴?

**Worked solution.** (a) Compare the two arguments of `min`. `s^(−0.5) ≤ s · w^(−1.5)` exactly when `w^(1.5) ≤ s^(1.5)` (multiply both sides by the positive number `s^(0.5) w^(1.5)`), that is, when `s ≥ w`. So for `s ≥ w` the minimum is `s^(−0.5)`, and `η(s) = d^(−0.5) s^(−0.5) = 1/√(d s)`. (b) For `s ≥ w`:

```text
1. 1/√(d s) < ε  exactly when  √(d s) > 1/ε        both sides positive; take reciprocals, which reverses the order
2.               exactly when  d s > 1/ε²          square both sides; squaring keeps the order of positive numbers
3.               exactly when  s > 1/(d ε²)        divide by the positive d
4. Let ε > 0. Choose N = max(w, floor(1/(d ε²)) + 1). For s ≥ N: s ≥ w, so η(s) = 1/√(d s), and
   s > 1/(d ε²), so η(s) < ε.
```

The `max` with `w` is needed because the formula in (a) holds only after the warmup. (c) With ε = 10⁻⁴: `1/(d ε²) = 1/(512 × 10⁻⁸) = 10⁸/512 = 195312.5`, so `N = 195313`.

**In Python, line by line.** Here `eps` is a positive finite float, and `d_model` and `warmup` are positive integers. The rate and reciprocal-bound calculations must stay within the finite float range. The formula supplies a candidate `N`. Rounding can place that candidate on the tolerance boundary, so the helper checks the computed rate and advances until the strict comparison passes. The exact proof above concerns real arithmetic; the loop checks the floating-point boundary used by the program.

<!-- run:037-18 -->
```python
import math


def noam_lr(step, d_model=512, warmup=4000):
    """The learning rate of the Transformer paper at a training step (step counts from 1)."""
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


def N_for(eps, d_model=512, warmup=4000):
    """Return N >= warmup with computed noam_lr(N) < eps.

    eps is a positive finite float; d_model and warmup are positive ints.
    The rate and reciprocal-bound calculations must stay finite.
    """
    N = max(warmup, math.floor(1 / (d_model * eps * eps)) + 1)
    while noam_lr(N, d_model, warmup) >= eps:
        N += 1
    return N


peak = noam_lr(4000)
print(f"peak rate at step 4000: {peak:.6e}")
print("eps      | N          | rate at N    | rate at N - 1 | 200000 later steps below eps")
for eps in [5e-4, 2e-4, 1e-4]:
    N = N_for(eps)
    later_ok = all(noam_lr(s) < eps for s in range(N, N + 200000))
    print(f"{eps:8.0e} | {N:10,} | {noam_lr(N):.6e} | {noam_lr(N - 1):.6e}  | {later_ok}")

eps = noam_lr(7813)
candidate = max(4000, math.floor(1 / (512 * eps * eps)) + 1)
N = N_for(eps)
print("boundary tolerance:", eps)
print("formula candidate:", candidate, "strict test:", noam_lr(candidate) < eps)
print("checked threshold:", N, "rate:", noam_lr(N), "strict test:", noam_lr(N) < eps)
```
<!-- out:037-18 -->
```text
peak rate at step 4000: 6.987712e-04
eps      | N          | rate at N    | rate at N - 1 | 200000 later steps below eps
   5e-04 |      7,813 | 4.999840e-04 | 5.000160e-04  | True
   2e-04 |     48,829 | 1.999982e-04 | 2.000003e-04  | True
   1e-04 |    195,313 | 9.999987e-05 | 1.000001e-04  | True
boundary tolerance: 0.0004999840007679591
formula candidate: 7813 strict test: False
checked threshold: 7814 rate: 0.0004999520069108943 strict test: True
```

- `N = max(...)` computes the candidate from the hand formula, on or after warmup. `while noam_lr(N, d_model, warmup) >= eps` asks whether the computed rate is still on or above the boundary. `N += 1` moves one step later. `return N` runs only after the rate is strictly below `eps`.
- The final example chooses a tolerance equal to the computed rate at step 7813. The reciprocal bound rounds to `7812.999999999998`, so the formula proposes 7813. Equality fails the strict test. The loop returns 7814, whose computed rate is strictly smaller. The three earlier table thresholds are unchanged.

The run agrees with the hand value: for ε = 10⁻⁴ the threshold is step 195 313, where the rate is approximately 9.999987 × 10⁻⁵, and one step earlier it is approximately 1.000001 × 10⁻⁴, above the tolerance (both displayed to seven significant digits). This snippet uses floats, so its comparisons are subject to rounding; the hand computation `10⁸/512 = 195312.5` is exact and is the proof for that real tolerance. What the result means for an experiment: the rate falls like `1/√s`, the slowest of the four curves in the investigation. Halving the rate takes four times as many steps. At step 195 313 the rate is approximately one seventh of its peak value, approximately 6.99 × 10⁻⁴. "The learning rate decays to zero" is true as a limit and is a poor description of any run of realistic length.

### Problem 7 (harder: a limit law)

Prove: if `a_n → L` and `b_n → M`, then `a_n + b_n → L + M`.

**Worked solution.** Plan: the error of the sum is the sum of the errors, the triangle inequality bounds it by two pieces, so give each piece half of ε.

```text
1. Let ε > 0. Then ε/2 > 0.
2. a_n → L, used with ε/2: there is N1 with |a_n − L| < ε/2 for every n ≥ N1.
3. b_n → M, used with ε/2: there is N2 with |b_n − M| < ε/2 for every n ≥ N2.
4. Let N = max(N1, N2). Let n ≥ N. Then n ≥ N1 and n ≥ N2.
5. |(a_n + b_n) − (L + M)| = |(a_n − L) + (b_n − M)|        regroup the four terms
6.                          ≤ |a_n − L| + |b_n − M|          triangle inequality
7.                          < ε/2 + ε/2 = ε                  steps 2 and 3
```

Concrete check: `a_n = 1/n → 0` and `b_n = 1 − 1/n → 1`. The sum is the constant sequence 1, which converges to `0 + 1 = 1`. For ε = 1/10 the proof takes ε/2 = 1/20, so `N1 = N2 = 21` and `N = 21`; the actual sum is within any tolerance from `n = 1`. The proof's `N` is valid and far from the smallest, which is again acceptable.

### Problem 8 (harder: Cauchy without the limit)

Let `s_n = 1 + 1/4 + … + 1/n²`. Prove directly from the definition that `(s_n)` is Cauchy, with an explicit `N(ε)`. What does the theorem of the last section then tell you, and what does it not tell you?

**Worked solution.**

```text
1. Let m > n ≥ 1. s_m − s_n = 1/(n+1)² + 1/(n+2)² + … + 1/m².       the terms of s_m not in s_n
2. For k ≥ 2: 1/k² ≤ 1/((k−1)k) = 1/(k−1) − 1/k.                    k² ≥ (k−1)k; then split the fraction
3. s_m − s_n ≤ (1/n − 1/(n+1)) + (1/(n+1) − 1/(n+2)) + … + (1/(m−1) − 1/m).      step 2 for k = n+1, …, m
4.           = 1/n − 1/m.                               each −1/k cancels the next +1/k: only the ends remain
5.           < 1/n.                                     subtracting the positive 1/m
6. Let ε > 0. Choose N > 1/ε. For m, n ≥ N with m > n: 0 < s_m − s_n < 1/n ≤ 1/N < ε.
   For m = n the difference is 0. For m < n exchange the names. So |s_m − s_n| < ε for all m, n ≥ N.
```

Check of step 4 with numbers: `n = 2`, `m = 4`: `(1/2 − 1/3) + (1/3 − 1/4) = 1/2 − 1/4 = 1/4`, and the actual difference is `1/9 + 1/16 = 25/144 ≈ 0.174 ≤ 0.25`. What the theorem tells you: `(s_n)` is a Cauchy sequence of real numbers, so it converges to a real number. What it does not tell you: the value of the limit, or whether the limit is rational. Step 5, with `m` going to infinity and the closed-bound rule, gives the error estimate `0 ≤ limit − s_n ≤ 1/n`: the unknown limit is trapped in an interval of known width around a computable number. That is the practical form of the Cauchy idea: an error bound without the answer.

## Notebook

The companion notebook is [pq037_real_numbers_sequences_and_completeness.ipynb](../../../notebooks/prereq_steps/pq037_real_numbers_sequences_and_completeness.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the claimed upper bound, the tolerance ε in the convergence game, the sequence itself, the claimed limit and threshold for `(−1)^n`, the window of the halving search, and the precision of the harmonic sum. It redraws the lesson's figures from your numbers, adds an ε-band plot for a sequence of your own, and ends with five "Try it" exercises with worked answer cells.

## Sources

The original layer recorded the source checks below on 2026-12-08. The first repair reopened the Python floating-point tutorial, NumPy scalar documentation and Bottou survey, and checked the PyTorch and NumPy pages linked in its repaired explanations. The first repair record (local/historical artifact omitted) quotes the passages used and gives the checks for each finding; it distinguishes those checks from the earlier source list.

The second review disposition (local/historical artifact omitted) records the checks for this pass, dated 2026-12-08: the Python `type` and `sys.float_info` pages, NumPy `finfo`, and the IEEE arithmetic reference below. It quotes the supporting passages and preserves the distinction from the earlier checks.

The third review disposition (local/historical artifact omitted) records checks dated 2026-12-09. This pass reopened Python 3.13's `fractions`, `math.floor` and floating-point documentation for the input contracts and strict threshold check. The record quotes the passages used; earlier access dates below remain historical.

**Primary sources**

1. Jiří Lebl, *Basic Analysis I: Introduction to Real Analysis, Volume I*, version 6.3 (May 15, 2026), <https://www.jirka.org/ra/realanal.pdf>, accessed 2026-12-08. Definition 1.1.3 (the least-upper-bound property: "every nonempty subset E ⊂ S that is bounded above has a least upper bound"), Theorem 1.2.4 (i) (Archimedean property), Definition 2.1.2 (convergence: "for every ε > 0, there exists an M ∈ ℕ such that |x_n − x| < ε for all n ≥ M"), Proposition 2.1.6 (a convergent sequence has a unique limit), Proposition 2.1.7 (a convergent sequence is bounded), Theorem 2.1.10 (monotone convergence theorem), Example 2.1.12 (the harmonic sums have no upper bound), Theorem 2.3.8 (Bolzano–Weierstrass), Definition 2.4.1 (Cauchy sequence) and Theorem 2.4.5 ("A sequence of real numbers is Cauchy if and only if it converges"). Used as the reference statement for every definition and theorem that the step-by-step parts slow down.
2. Python Software Foundation, "Floating-Point Arithmetic: Issues and Limitations", Python 3.13 tutorial, <https://docs.python.org/3.13/tutorial/floatingpoint.html>, accessed 2026-12-08. States that "almost all platforms map Python floats to IEEE 754 binary64 'double precision' values" and that these "contain 53 bits of precision". Used for the `2**53` experiment in snippet 037-03 and the float experiments in snippet 037-08.
3. Python Software Foundation, "`sys.float_info`", Python 3.13 documentation, <https://docs.python.org/3.13/library/sys.html#sys.float_info>, accessed 2026-12-08. Describes `max` as "the maximum representable positive finite float". Used in snippet 037-03.
4. Léon Bottou, Frank E. Curtis and Jorge Nocedal, "Optimization Methods for Large-Scale Machine Learning", arXiv:1606.04838v3, <https://arxiv.org/html/1606.04838v3>, accessed 2026-12-08. "Theorem 4.9 (Nonconvex Objective, Diminishing Stepsizes)" has the conclusion `lim inf E[‖∇F(w_k)‖²] = 0`. Used in "Why a researcher cares" of the subsequence section.
5. Python Software Foundation, "`math` — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. `math.floor(x)`: "Return the floor of x, the largest integer less than or equal to x." Used in every `N_for` function.
6. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. "A Fraction instance can be constructed from a pair of rational numbers, from a single number, or from a string"; the module "provides support for rational number arithmetic". Used in every snippet that computes exactly.
7. NumPy Developers, "`numpy.cumsum`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.cumsum.html>, accessed 2026-12-08. Notes that "cumsum(a)[-1] may not be equal to sum(a) for floating-point values since sum may use a pairwise summation routine". Used in snippet 037-15, which needs the left-to-right running sum.
8. NumPy Developers, "Scalars", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/arrays.scalars.html>, and "`numpy.spacing`", <https://numpy.org/doc/stable/reference/generated/numpy.spacing.html>, accessed 2026-12-08. `float32`: "sign bit, 8 bits exponent, 23 bits mantissa"; `spacing`: "Return the distance between x and the nearest adjacent number." Used in snippet 037-15.
9. Ashish Vaswani and others, "Attention Is All You Need", arXiv:1706.03762, section 5.3, read at <https://ar5iv.labs.arxiv.org/html/1706.03762>, accessed 2026-12-08. Gives the learning-rate formula and the sentence "increasing the learning rate linearly for the first warmup_steps training steps, and decreasing it thereafter proportionally to the inverse square root of the step number", with "warmup_steps=4000". Used in Problem 6.

10. Oracle, *Numerical Computation Guide*, chapter 2, [IEEE Arithmetic](https://docs.oracle.com/cd/E19059-01/stud.10/819-0499/ncg_math.html), accessed 2026-12-08. Table 2-4 gives the normal and subnormal binary64 forms; section 2.1.1 specifies "even" values for ties between nearest values. Used for the derivation following snippet 037-08.
11. NumPy Developers, [`numpy.finfo`](https://numpy.org/doc/2.5/reference/generated/numpy.finfo.html), NumPy v2.5, accessed 2026-12-08. Defines the normal/subnormal distinction and reduced subnormal precision. Used before snippet 037-03.
12. Python Software Foundation, [`type`](https://docs.python.org/3.13/library/functions.html#type), Python 3.13, accessed 2026-12-08. Defines the one-argument type query used in snippet 037-12.

**Secondary sources to expand with**

- MIT OpenCourseWare, 18.100A *Real Analysis*, Fall 2020, Dr. Casey Rodriguez, <https://ocw.mit.edu/courses/18-100a-real-analysis-fall-2020/>: a full lecture course with lecture notes and lecture videos; watch the lectures on sequences to hear proofs of this kind spoken at a board.
- Wikipedia, "Limit of a sequence", <https://en.wikipedia.org/wiki/Limit_of_a_sequence>: the ε–N definition in one line, with illustrations of the band, and the statement that "when it exists, the limit of a sequence is unique".
- Wikipedia, "Harmonic series (mathematics)", <https://en.wikipedia.org/wiki/Harmonic_series_(mathematics)>: the grouping proof of divergence, described there as "the original proof given by Nicole Oresme in around 1350", and how slowly the sums grow.
- Lebl's book (primary source 1), sections 2.2 and 2.5: limit laws for sequences and the first results on series, which continue Problems 7 and 8.

**Unverified**

- The original layer reported that nothing in its added text rested on an unopened source; that is the earlier source-check record, not a claim that every page was reopened during this repair. The value of the limit of `1 + 1/4 + 1/9 + …` is deliberately not stated in this lesson, because no source for it was opened and the lesson does not need it.

[Previous lesson](../04_python/036_files_and_data_validation.md) · [Next lesson](038_limits_and_continuity.md) · [Course map](../../COURSE_MAP.md)
