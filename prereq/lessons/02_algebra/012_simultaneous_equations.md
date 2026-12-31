# 012 Simultaneous equations and identifiability

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows the section down: how to say each formula aloud, how to think about it, the arithmetic by hand with one operation per step, the same thing in Python line by line, and a picture. Run every snippet yourself and compare your output with the output printed here. The Python in this layer uses the pieces taught in the step-by-step layer of lesson 011 (`for` loops, `if`, `try` and `except`, f-strings, `Fraction`) and repeats a short reminder at each first use.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

## Prerequisites

Complete lesson 011. You need linear equations, coordinates and lines, substitution, and real solution sets. Fractions should be comfortable. This lesson uses two unknowns; matrices will come later.

## Learning goals

Find pairs satisfying multiple equations at once. Solve by substitution and elimination. Classify unique, nonexistent, and infinitely many solutions. Explain the determinant test for two linear equations and distinguish an algebraically determined model from a model validated by data.

## One pair must satisfy every equation

A **system of equations** is a collection of equations imposed simultaneously. Its **solution** is an assignment to all unknowns that satisfies every equation. For two unknowns x and y, represent the assignment by an ordered pair `(x, y)`.

Consider:

```text
x + y = 7
2x + y = 11.
```

The pair `(4, 3)` satisfies both: `4+3=7` and `8+3=11`. The pair `(2, 5)` satisfies only the first, so it is not a solution of the system. “And” combines the requirements; the system's solution set is the intersection of the two individual solution sets.

Each equation above represents a line in the coordinate plane. A shared point lies on both. The lines may intersect at one point, be distinct parallel lines with no intersection, or coincide and share infinitely many points. This geometric picture matches the algebra for two nondegenerate line equations.

### Step by step: what "a solution of a system" means

Here **nondegenerate** means that the two coefficients in one equation are not both zero. Thus `ax + by = r` describes a line when `a ≠ 0` or `b ≠ 0`. If both are zero, the equation describes every pair when `r = 0`, and no pair when `r ≠ 0`.

**Say it aloud.** Read the system `x + y = 7`, `2x + y = 11` as "x plus y equals seven, and two x plus y equals eleven." The word "and" is part of the reading: both equations are required together. Read `(4, 3)` as "the ordered pair four, three," and by meaning as "x is four and y is three." Say "the pair four, three satisfies both equations" or "is a solution of the system". Do not say "the solutions are four and three": the system has one solution, and that solution is one pair. Do not say "x equals four solves it" either; a value for x alone is half an assignment.

**How to think about it.** Ask in this order.

1. *What kind of object is a system?* A list of statements about the same unknowns, joined by "and" (lesson 009).
2. *What kind of object is a solution?* An assignment of one number to every unknown. With unknowns x and y it is an ordered pair `(x, y)`; the order is fixed, x first (lesson 008's coordinates).
3. *What is the test?* Substitute the pair into every equation. Each equation becomes a statement about numbers that is true or false. The pair is a solution when all are true.
4. *What is the solution set?* Each equation alone has its own solution set. The system's solution set is the intersection of those sets (lesson 009): the pairs that are in every one of them.
5. *What is the picture?* An equation `ax + by = r` in which a and b are not both zero has a straight line as its graph: the set of all points `(x, y)` that satisfy it. A solution of the system is a point on both lines.
6. *What could happen?* Two lines can cross at one point, never meet, or be the same line. So a system can have exactly one solution, none, or infinitely many. A later section shows there are no other cases.
7. *What is it not saying?* That the unknowns must be whole numbers, or that a solution must exist.

**By hand, every step.** Test the pair `(4, 3)`.

1. The pair `(4, 3)` means `x = 4` and `y = 3`. (Order: x first.)
2. First equation, left side: `x + y = 4 + 3 = 7`. (Substitution, then addition.)
3. Compare with the right side: `7 = 7`. True.
4. Second equation, left side, first the product: `2x = 2·4 = 8`.
5. Then the sum: `8 + y = 8 + 3 = 11`.
6. Compare with the right side: `11 = 11`. True.
7. Both statements are true, so `(4, 3)` is a solution of the system.

Test the pair `(2, 5)`.

1. First equation: `2 + 5 = 7`, and `7 = 7`. True.
2. Second equation: `2·2 = 4`, then `4 + 5 = 9`.
3. Compare: `9 = 11`. False.
4. One statement is false, so `(2, 5)` is not a solution of the system. It is a solution of the first equation alone.

Check by a different route: list the whole-number points of each line and intersect. With x and y from 0 to 7, the first equation holds for `(0, 7)`, `(1, 6)`, `(2, 5)`, `(3, 4)`, `(4, 3)`, `(5, 2)`, `(6, 1)`, `(7, 0)`. The second holds for `(2, 7)`, `(3, 5)`, `(4, 3)`, `(5, 1)`. The only pair in both lists is `(4, 3)`.

**In Python, line by line.** The program builds the two lists described above as sets and intersects them. This is plain Python.

<!-- run:012-01 -->
```python
first = set()
second = set()
for x in range(0, 8):
    for y in range(0, 8):
        if x + y == 7:
            first.add((x, y))
        if 2 * x + y == 11:
            second.add((x, y))
print("satisfy x + y = 7:  ", sorted(first))
print("satisfy 2x + y = 11:", sorted(second))
print("satisfy both:       ", sorted(first & second))

x, y = 4, 3
print("(4, 3):", x + y == 7, 2 * x + y == 11, (x + y == 7) and (2 * x + y == 11))
x, y = 2, 5
print("(2, 5):", x + y == 7, 2 * x + y == 11, (x + y == 7) and (2 * x + y == 11))
```
<!-- out:012-01 -->
```text
satisfy x + y = 7:   [(0, 7), (1, 6), (2, 5), (3, 4), (4, 3), (5, 2), (6, 1), (7, 0)]
satisfy 2x + y = 11: [(2, 7), (3, 5), (4, 3), (5, 1)]
satisfy both:        [(4, 3)]
(4, 3): True True True
(2, 5): True False False
```

- `first = set()` makes an empty set (lesson 009 wrote sets with curly braces; `set()` is the way to write an empty one). `second` is another.
- `for x in range(0, 8):` runs with x equal to 0, 1, …, 7; the inner loop does the same for y. Together they visit all `8 × 8 = 64` pairs.
- `if x + y == 7:` tests the first equation for the current pair. `==` compares. `first.add((x, y))` puts the pair into the set; `(x, y)` in round brackets is one object, a **tuple**, Python's ordered pair.
- The second `if` does the same for the second equation. The two tests are independent: a pair can pass one, both or neither.
- `sorted(first)` returns the members as a list in increasing order, so the print is the same on every run.
- `first & second` is the intersection: the set of pairs that are in both sets. Say: "first and second" or "first intersect second." It contains one pair, `(4, 3)`.
- `x, y = 4, 3` assigns both names at once. The print shows three truth values: first equation, second equation, and both joined by `and`. For `(4, 3)` they are `True True True`. For `(2, 5)` they are `True False False`.
- The scope of this check is 64 whole-number pairs. It cannot see a solution with fractions and does not prove that `(4, 3)` is the only real solution. The algebra of the next sections does.

**Picture.**

![Two straight lines in the plane, x plus y equals 7 drawn solid and 2x plus y equals 11 drawn dashed, crossing at the marked point 4, 3; the point 2, 5 is marked on the solid line only](../../figures/012_two_lines.png)

**Moving picture.** [Two lines, three outcomes](../../viz/pages/012_two_lines_three_outcomes.html) The lines x + y = 7 and 2x + y = 11 cross at (4, 3), and elimination turns one line without moving that crossing. Compare the two outcomes with D = 0, then change 2.001 to 2.002 in the sensitive system and watch (1, 1) move to (0, 2). Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, sliders for the elimination multiplier, direction gap and right-side change, a switch to rescale both equations, 2 questions to answer before you look, and a Python program that prints the same numbers. Subtract the first equation from the second by hand before opening the page.

Look first at the red circle at `(4, 3)`. The horizontal axis is x and the vertical axis is y. The solid blue line is every point that satisfies `x + y = 7`; the dashed orange line is every point that satisfies `2x + y = 11`. The red circle is on both lines, so the pair satisfies both equations. The green square at `(2, 5)` is on the solid line and off the dashed line: it satisfies one equation only. Conclude: "solution of the system" means "point on every line", and for these two lines there is exactly one such point.

**Common mistake.** Writing the pair in the wrong order, or stopping after one equation checks.

<!-- run:012-02 -->
```python
x, y = 3, 4
print("the pair written as (3, 4):")
print("  x + y == 7 is", x + y == 7)
print("  2x + y == 11 is", 2 * x + y == 11, "because 2x + y =", 2 * x + y)
x, y = 4, 3
print("the pair written as (4, 3):")
print("  x + y == 7 is", x + y == 7)
print("  2x + y == 11 is", 2 * x + y == 11, "because 2x + y =", 2 * x + y)
```
<!-- out:012-02 -->
```text
the pair written as (3, 4):
  x + y == 7 is True
  2x + y == 11 is False because 2x + y = 10
the pair written as (4, 3):
  x + y == 7 is True
  2x + y == 11 is True because 2x + y = 11
```

The first equation is true for `(3, 4)` and for `(4, 3)`, because addition does not care about order. The second equation tells them apart: with x = 3 and y = 4 the left side is 10, not 11. A person who checks only `x + y = 7` accepts the swapped pair. How to notice: check every equation, each time. The repair: write "x = …, y = …" beside the pair before substituting.

**Why a researcher cares.** A model's parameters are unknowns, and every training example states a requirement on them. The first question about such requirements is this section's question: is there an assignment that satisfies all of them, and is there only one? The main tutorial sets up the general version, a system `Ax = b` with many unknowns, in [Math foundations 2, unit 14, "Elimination and systems"](../../../tutorial/00_math_foundations_2_linear_algebra.md#elimination). Checking a claimed solution against every original equation, and not only the one you derived it from, is the habit that unit lists under its common mistakes ("checking the reduced equations but forgetting the originals").

## Substitution replaces an unknown with an equal expression

From the first equation, `y=7-x`. Substitute that expression wherever y occurs in the second:

```text
2x + (7-x) = 11
x + 7 = 11
x = 4.
```

Now recover `y=7-4=3`. Verify in both original equations. Substitution is justified because any solution of the first equation must have y equal to that expression. Conversely, a solution of the substituted equation paired with `y=7-x` satisfies both originals. This establishes equivalence, rather than only generating a possible candidate.

To solve `3x-2y=8`, `x+y=1`, use `y=1-x`:

```text
3x - 2(1-x) = 8
5x - 2 = 8
x = 2, y = -1.
```

The negative sign multiplies both terms in the parentheses. Original checks are `6+2=8` and `2-1=1`.

### Step by step: substitution, with the reason each step is allowed

**Say it aloud.** Read `y = 7 - x` as "y equals seven minus x": for any solution, the number y is the number seven minus x. Read `2x + (7 - x) = 11` as "two x, plus the quantity seven minus x, equals eleven." By meaning: "wherever the second equation says y, write the expression that the first equation says y is equal to." Say "substitute seven minus x for y." Do not say "plug the first equation into the second"; what is substituted is an expression, and an equation is not an expression.

**How to think about it.** What is the goal? An equation with one unknown, because lesson 007 solves those. What is the tool? If two expressions are equal, one may replace the other anywhere. Which variable should be isolated? One with coefficient 1 or −1, so that isolating it introduces no new fractions. Fractions already in the equation remain, and later steps can introduce them: `x + y = 7`, `3x + y = 10` gives `y = 7 - x`, then `2x = 3`, so `x = 3/2` and `y = 11/2`. What must be kept? The isolating equation `y = 7 - x`. It is needed at the end to recover y, and it is what makes the method reversible. Why is no solution lost or added? Two directions, as in every "if and only if" (lesson 009). Forward: a solution of the original system satisfies the first equation, so its y equals `7 - x`, so it satisfies the substituted equation. Backward: if x satisfies the substituted equation and y is defined as `7 - x`, then the first equation holds by the definition of y, and the second holds because the substituted equation is the second equation with that y written out. What is the method not saying? It does not say a solution exists; the one-unknown equation may turn out to be impossible or always true (see the section on dependent and inconsistent requirements).

**By hand, every step.** Solve `x + y = 7`, `2x + y = 11`.

1. Isolate y in the first equation: subtract x from both sides. `y = 7 - x`. (Subtracting the same number from both sides is reversible, lesson 007.)
2. In the second equation, replace y by `(7 - x)`, with brackets: `2x + (7 - x) = 11`. (Substitution of an equal expression.)
3. Remove the brackets. They follow a plus sign, so the signs inside stay: `2x + 7 - x = 11`.
4. Combine the like terms `2x - x = x`: `x + 7 = 11`. (Lesson 011.)
5. Subtract 7 from both sides: `x = 4`.
6. Recover y from the kept equation: `y = 7 - 4 = 3`.
7. Check in both original equations: `4 + 3 = 7` and `2·4 + 3 = 11`. Both true.

Solve `3x - 2y = 8`, `x + y = 1`.

1. Isolate y in the second equation: `y = 1 - x`.
2. Substitute in the first, with brackets: `3x - 2(1 - x) = 8`.
3. Distribute the −2 over both terms in the brackets: `-2·1 = -2` and `-2·(-x) = +2x`. The equation is `3x - 2 + 2x = 8`. (Distributive law; negative times negative is positive.)
4. Combine like terms: `3x + 2x = 5x`. The equation is `5x - 2 = 8`.
5. Add 2 to both sides: `5x = 10`.
6. Divide both sides by 5: `x = 2`.
7. Recover y: `y = 1 - 2 = -1`.
8. Check in both originals: `3·2 - 2·(-1) = 6 + 2 = 8` and `2 + (-1) = 1`. Both true.

Check by a different route: isolate x in place of y. From the second equation `x = 1 - y`. Substitute: `3(1 - y) - 2y = 8`, so `3 - 3y - 2y = 8`, so `3 - 5y = 8`, so `-5y = 5`, so `y = -1`. Then `x = 1 - (-1) = 2`. The same pair `(2, -1)`.

**In Python, line by line.** The program follows the by-hand steps of the second example with exact fractions, then asks SymPy (the symbolic algebra library from lesson 011's layer) to solve the system as a whole.

<!-- run:012-03 -->
```python
from fractions import Fraction

print("x | 3x - 2(1 - x) | 5x - 2")
for x in [-1, 0, 1, 2, 3]:
    print(x, "|", 3 * x - 2 * (1 - x), "|", 5 * x - 2)

x = Fraction(8 + 2, 5)
y = 1 - x
print("x =", x, " y =", y)
print("first original, 3x - 2y:", 3 * x - 2 * y)
print("second original, x + y: ", x + y)

import sympy
xs, ys = sympy.symbols("x y")
print(sympy.solve([sympy.Eq(3 * xs - 2 * ys, 8), sympy.Eq(xs + ys, 1)], [xs, ys]))
```
<!-- out:012-03 -->
```text
x | 3x - 2(1 - x) | 5x - 2
-1 | -7 | -7
0 | -2 | -2
1 | 3 | 3
2 | 8 | 8
3 | 13 | 13
x = 2  y = -1
first original, 3x - 2y: 8
second original, x + y:  1
{x: 2, y: -1}
```

- The first loop tests step 3 and step 4 of the hand work. For each x it prints the substituted left side `3x - 2(1 - x)` and the simplified left side `5x - 2`. The two columns are equal in every row, as an identity must be. In the row x = 2 both are 8: that is the solution.
- `x = Fraction(8 + 2, 5)` is steps 5 and 6: add 2 to 8, divide by 5. It holds the exact value 2.
- `y = 1 - x` is the kept equation. It holds −1.
- The two check lines print 8 and 1, the right sides of the original equations.
- `xs, ys = sympy.symbols("x y")` makes two symbols. `sympy.Eq(left, right)` builds an equation object, because `=` and `==` already have other meanings in Python. `sympy.solve([equations], [unknowns])` returns the solution as a dictionary, printed as `{x: 2, y: -1}`: "x is 2, y is −1".

**Common mistake.** Distributing the minus sign over the first term in the brackets only: writing `3x - 2(1 - x)` as `3x - 2 - 2x`.

<!-- run:012-04 -->
```python
from fractions import Fraction

x = Fraction(8 + 2, 3 - 2)
y = 1 - x
print("with the sign error: x =", x, " y =", y)
print("first original, 3x - 2y should be 8, is:", 3 * x - 2 * y)
print("second original, x + y should be 1, is: ", x + y)
```
<!-- out:012-04 -->
```text
with the sign error: x = 10  y = -9
first original, 3x - 2y should be 8, is: 48
second original, x + y should be 1, is:  1
```

With the error the equation reads `3x - 2 - 2x = 8`, so `x - 2 = 8` and `x = 10`, then `y = 1 - 10 = -9`. The check of the first original equation gives 48, not 8. The second original gives 1, because y was computed from it. That is why a check in only the equation used for the substitution proves nothing: it is true by construction. How to notice: substitute into the other equation. The repair: write the product `-2·(1 - x)` as two separate products, `-2·1` and `-2·(-x)`, before combining.

**Why a researcher cares.** Substitution is how one constraint is used to remove one unknown. The same move appears whenever a derivation says "using this relation, eliminate this variable". The backward direction of the argument above is the part that matters in research writing: an equation derived by substitution is equivalent to the original system only together with the relation that was substituted. Quoting the reduced equation alone states a weaker claim.

## Elimination replaces an equation reversibly

Subtract the first equation of the original system from the second. The y terms cancel:

```text
(2x+y) - (x+y) = 11 - 7
x = 4.
```

Keep the first equation `x+y=7` alongside the new equation `x=4`. These two equations are equivalent to the original system: adding the kept first equation back to the new second reconstructs the old second.

This explains the valid **elimination operations**: swap equations; multiply an equation by a nonzero constant; or replace one equation by itself plus a multiple of another equation that remains available. Each operation has an inverse. Adding two equations and discarding both originals is generally not reversible and may introduce extra solutions.

For example, `x=1`, `y=2` imply `x+y=3`, but the latter alone also accepts `(0,3)`. A derived equation supplies a necessary condition; keeping enough information is what preserves the full solution set.

Solve a less immediate example:

```text
2x + 3y = 13       (first equation)
3x - 2y = 0        (second equation).
```

Multiply the first by two and the second by three:

```text
4x + 6y = 26
9x - 6y = 0.
```

Replace the second scaled equation by their sum, retaining the first: `13x=26`, so x=2. Then `4+3y=13` gives y=3. Check `6-6=0`. This is elimination by choosing multipliers to make one pair of coefficients cancel.

### Step by step: elimination as a reversible replacement

**Say it aloud.** Read `(2x + y) - (x + y) = 11 - 7` as "the quantity two x plus y, minus the quantity x plus y, equals eleven minus seven." By meaning: "subtract the first equation from the second: left side minus left side, right side minus right side." Then say what happens to the system: "replace the second equation by the second minus the first, and keep the first." Do not say "subtract the equations" and stop there; a listener cannot tell which equation was replaced and which was kept.

**How to think about it.** What kind of step is this? An operation on the system, turning a list of equations into a new list. What must it preserve? The solution set: the new list must have exactly the same solutions as the old list. How do you know it does? Each allowed operation can be undone by another allowed operation, so nothing is lost and nothing is added. The three allowed operations and their undo steps:

| Operation | Undo |
| --- | --- |
| swap two equations | swap them again |
| multiply an equation by a nonzero number k | multiply it by `1/k` |
| replace equation B by `B′ = B + m·A`, keeping A | replace B′ by `B′ - m·A = (B + m·A) - m·A = B` |

Why may equations be added at all? If `P = Q` and `R = S` are true statements about numbers, then `P + R = Q + S` is true: equal numbers were added to equal numbers. What would break reversibility? Multiplying by zero (the equation becomes `0 = 0` and its information is gone), or throwing away an equation that the undo step needs. What is the goal of the operations? A new equation in which one unknown has coefficient zero.

**By hand, every step.** Solve `x + y = 7` (call it A) and `2x + y = 11` (call it B).

1. Compute B − A, left sides: `(2x + y) - (x + y)`.
2. Remove the second bracket; the minus sign changes both signs: `2x + y - x - y`.
3. Combine x terms: `2x - x = x`.
4. Combine y terms: `y - y = 0`. The left side is `x`.
5. Compute B − A, right sides: `11 - 7 = 4`.
6. The new equation is `x = 4`. Replace B by it. The system is now: A: `x + y = 7`; new B: `x = 4`.
7. Substitute `x = 4` into A: `4 + y = 7`.
8. Subtract 4 from both sides: `y = 3`.
9. Check in the original B: `2·4 + 3 = 11`. True. And in A: `4 + 3 = 7`. True.

The undo step: new B plus A is `x + (x + y) = 4 + 7`, that is `2x + y = 11`, the old B. So the old system can be rebuilt from the new one, and the two systems have the same solutions.

Solve `2x + 3y = 13` (A) and `3x - 2y = 0` (B).

1. Choose which unknown to eliminate: y. Its coefficients are 3 and −2. A common multiple of 3 and 2 is 6, so aim for `+6y` and `-6y`.
2. Multiply A by 2, every term on both sides: `4x + 6y = 26`. (Nonzero multiplier; undo by multiplying by 1/2.)
3. Multiply B by 3, every term on both sides: `9x - 6y = 0`. (`3·0 = 0`.)
4. Add the two scaled equations, left sides: `4x + 6y + 9x - 6y = 13x`.
5. Right sides: `26 + 0 = 26`.
6. New equation: `13x = 26`. It replaces the scaled B; the scaled A is kept.
7. Divide both sides by 13: `x = 2`.
8. Substitute into the kept scaled A: `4·2 + 6y = 26`, so `8 + 6y = 26`.
9. Subtract 8: `6y = 18`.
10. Divide by 6: `y = 3`.
11. Check in the original A: `2·2 + 3·3 = 4 + 9 = 13`. True. In the original B: `3·2 - 2·3 = 6 - 6 = 0`. True.

The original text's shorter route uses the original, unscaled A after finding `x = 2`: `2·2 + 3y = 13`, then `4 + 3y = 13`. Subtract 4 from both sides: `3y = 9`. Divide by 3: `y = 3`. The check `6 - 6 = 0` comes from the original B: `3·2 - 2·3 = 6 - 6 = 0`. Using A or its nonzero multiple gives the same requirement.

Check by a different route: eliminate x. Multiply A by 3: `6x + 9y = 39`. Multiply B by 2: `6x - 4y = 0`. Subtract the second from the first. On the left, `(6x + 9y) - (6x - 4y) = 6x + 9y - 6x + 4y = 9y - (-4y) = 9y + 4y = 13y`. Subtracting a negative adds its opposite. On the right, `39 - 0 = 39`. Thus `13y = 39`, so `y = 3`. Then B gives `3x = 2·3 = 6`, so `x = 2`. The same pair.

The lesson's warning example, slowly. The system `x = 1`, `y = 2` has one solution, `(1, 2)`. Adding the two equations gives `x + y = 3`. If both originals are thrown away, what remains is one equation, and `(0, 3)` satisfies it: `0 + 3 = 3`. So does `(3, 0)`. The single derived equation is a consequence of the system (necessary) and does not imply the system (not sufficient). Keeping `x = 1` beside `x + y = 3` repairs it: subtracting gives `y = 2` back.

**In Python, line by line.** An equation `ax + by = r` is stored as the list `[a, b, r]`. An operation on equations is then arithmetic on lists, position by position. The program does the lesson's two eliminations and counts solutions on a grid before and after.

<!-- run:012-05 -->
```python
A = [1, 1, 7]
B = [2, 1, 11]
new_B = []
for k in [0, 1, 2]:
    new_B.append(B[k] - A[k])
print("A:", A, " B:", B, " B - A:", new_B)

rebuilt = []
for k in [0, 1, 2]:
    rebuilt.append(new_B[k] + A[k])
print("undo, (B - A) + A:", rebuilt)

before = []
after = []
for x in range(-5, 11):
    for y in range(-5, 11):
        if A[0] * x + A[1] * y == A[2] and B[0] * x + B[1] * y == B[2]:
            before.append((x, y))
        if A[0] * x + A[1] * y == A[2] and new_B[0] * x + new_B[1] * y == new_B[2]:
            after.append((x, y))
print("grid solutions of {A, B}:    ", before)
print("grid solutions of {A, B - A}:", after)

A = [2, 3, 13]
B = [3, -2, 0]
A2 = [2 * A[0], 2 * A[1], 2 * A[2]]
B3 = [3 * B[0], 3 * B[1], 3 * B[2]]
total = [A2[0] + B3[0], A2[1] + B3[1], A2[2] + B3[2]]
print("2A:", A2, " 3B:", B3, " 2A + 3B:", total)

only_sum = []
for x in range(0, 4):
    for y in range(0, 4):
        if x + y == 3:
            only_sum.append((x, y))
print("grid solutions of x + y = 3 alone:", only_sum)
```
<!-- out:012-05 -->
```text
A: [1, 1, 7]  B: [2, 1, 11]  B - A: [1, 0, 4]
undo, (B - A) + A: [2, 1, 11]
grid solutions of {A, B}:     [(4, 3)]
grid solutions of {A, B - A}: [(4, 3)]
2A: [4, 6, 26]  3B: [9, -6, 0]  2A + 3B: [13, 0, 26]
grid solutions of x + y = 3 alone: [(0, 3), (1, 2), (2, 1), (3, 0)]
```

- `A = [1, 1, 7]` stores `1x + 1y = 7`; `B = [2, 1, 11]` stores `2x + 1y = 11`. Position 0 is the x coefficient, position 1 the y coefficient, position 2 the right side.
- The first loop subtracts position by position. `new_B` is `[1, 0, 4]`, which reads `1x + 0y = 4`, that is `x = 4`. The 0 in the middle is the eliminated unknown.
- The second loop is the undo step. It prints `[2, 1, 11]`, the old B.
- The double loop visits every integer pair with x and y from −5 to 10. `A[0] * x + A[1] * y == A[2]` is "the pair satisfies equation A". The first `if` collects the solutions of the old system; the second collects the solutions of the new system. Both lists are `[(4, 3)]`.
- The next block scales and adds. `A2` is `[4, 6, 26]`, `B3` is `[9, -6, 0]`, and `total` is `[13, 0, 26]`: `13x = 26`.
- The last loop shows the warning example: on the grid from 0 to 3, the single equation `x + y = 3` has four solutions, and only one of them, `(1, 2)`, solves the original system `x = 1`, `y = 2`.

**Picture.**

![Two panels. Left: the lines x plus y equals 7 and 2x plus y equals 11 crossing at 4, 3. Right: the line x plus y equals 7 and the vertical line x equals 4 crossing at the same point, with the replaced line drawn faintly](../../figures/012_elimination.png)

Look first at the red circle; it is at `(4, 3)` in both panels. Both panels have x on the horizontal axis and y on the vertical axis. The left panel shows the original system: the solid blue line A and the dashed orange line B. In the right panel the dashed line has been replaced by the dotted green vertical line `x = 4`, the equation B − A; the old line is drawn faintly for comparison. The solid blue line is the same in both. Conclude: an elimination step swings one line around the shared point into a new position. The lines change and the intersection does not. A vertical line makes the x coordinate readable at a glance, which is the purpose of the step.

**Common mistake.** Multiplying the left side of an equation and forgetting the right side.

In the next snippet, `x` is a `Fraction`. Subtracting `2 * x` from the integer 13 leaves a `Fraction`, and dividing that by the integer 3 keeps an exact `Fraction`. With integers and fractions, `/` performs exact rational division when either operand is a `Fraction` and the divisor is nonzero. With two integers, `/` returns a float; mixing in a float also produces a float here. So `Fraction(11) / 3` gives the fraction `11/3`, whereas `11 / 3` gives a float approximation. The operand types decide the arithmetic (Python sources 3 and 10 below).

<!-- run:012-06 -->
```python
from fractions import Fraction

wrong_2A = [4, 6, 13]
B3 = [9, -6, 0]
total = [wrong_2A[0] + B3[0], wrong_2A[1] + B3[1], wrong_2A[2] + B3[2]]
x = Fraction(total[2], total[0])
y = (13 - 2 * x) / 3
print("sum of the scaled equations:", total)
print("x =", x, " y =", y)
print("original second equation, 3x - 2y should be 0, is:", 3 * x - 2 * y)
```
<!-- out:012-06 -->
```text
sum of the scaled equations: [13, 0, 13]
x = 1  y = 11/3
original second equation, 3x - 2y should be 0, is: -13/3
```

Here A was "doubled" as `4x + 6y = 13`: the right side was left at 13. The sum gives `13x = 13`, so `x = 1`, and then A gives `y = 11/3`. The check in the original second equation gives `-13/3`, not 0. How to notice: check in an original equation that was not used to recover the last unknown. The repair: say the operation as "multiply both sides by 2" and write the right side first.

**Why a researcher cares.** Elimination is the algorithm behind solving linear systems in every numerical library; the main tutorial states it for any number of unknowns, with the same three reversible operations, in [Math foundations 2, unit 14](../../../tutorial/00_math_foundations_2_linear_algebra.md#elimination). A direct use in machine learning: fitting a straight line to data by least squares leads to two equations in the two unknowns intercept and slope, and [Classical ML foundations, unit 3](../../../tutorial/00_classical_ml_foundations.md#least_squares) solves its hand example by exactly this step ("Subtract 3a+3b=5 from 3a+5b=6 to obtain 2b=1"). The code for that unit calls `np.linalg.solve` at [`code/ml/ml1.py`, line 28](../../../code/ml/ml1.py). The reversibility argument is what tells you the library's answer solves your original equations and not a weaker set.

## Dependent and inconsistent requirements

Consider `x+y=3` and `2x+2y=6`. Subtract twice the first from the second to get `0=0`. The second equation adds no constraint; the first remains. Every real t gives solution `(t, 3-t)`. The symbol t is a **parameter**, a free choice used to describe the family. There are infinitely many solutions, not “no answer.”

Now replace the second equation by `2x+2y=7`. Elimination gives `0=1`, impossible. There are no solutions. The system is **inconsistent**. A system with at least one solution is **consistent**.

The equations in the first example are **dependent** in the sense that one repeats a scalar multiple of the other. For two genuine line equations, different coefficient directions give a unique intersection. Count equations and unknowns cautiously: two equations for two unknowns do not guarantee independence or consistency.

An equation such as `0x+0y=0` places no restriction, while `0x+0y=1` is impossible. Neither describes a genuine line. These cases explain why a geometric rule for two lines needs a nonzero coefficient pair in each equation.

### Step by step: when elimination ends in 0 = 0 or 0 = 1

The word **scalar** in the text above means a single number. A scalar multiple of an equation multiplies both sides by that number; for example, multiplying `x + y = 3` by 2 gives `2x + 2y = 6`.

**Say it aloud.** Read `(t, 3 - t)` as "the pair t, three minus t," and by meaning: "choose any real number t for x; then y is three minus that number." Say "the system is dependent; it has infinitely many solutions, one for each real t." Read `0 = 1` as "zero equals one", and say "the system is inconsistent; it has no solution." Do not say "the answer is zero equals zero" or "no answer" for the dependent case: `0 = 0` is a true statement that restricts nothing, and the system has many solutions.

**How to think about it.** Write the equations as `ax + by = r` and `cx + dy = s`. The numbers a, b, c and d are fixed coefficients; r and s are fixed right sides. In particular, c is the second equation's x coefficient. Assume `a ≠ 0`. Eliminate x from the second equation by subtracting `c/a` times the first, and keep the first. The second equation's new x coefficient is `c - (c/a)a = c - c = 0`. Then look at what is left of the second. Three outcomes are possible.

1. The y coefficient is not zero, for example `3y = 6`. Then y is determined, the first equation determines x, and the solution is unique.
2. Both coefficients are zero and the right side is zero: `0 = 0`. This is true for every pair, so the second equation added no requirement. The solution set is the solution set of the first equation alone.
3. Both coefficients are zero and the right side is not zero, for example `0 = 1`. This is false for every pair, so no pair satisfies the system.

The assumption `a ≠ 0` lets the first equation recover x from y. Without it, `y = 2` and `3y = 6` leave x free: every `(t, 2)` is a solution. If `a = 0` but `c ≠ 0`, swap the equations first. If both x coefficients are zero, solve the remaining requirements on y; x is free if those requirements agree.

What kind of object is t? A **parameter**: a letter that stands for a free choice. It is not an unknown to be solved for. Each value of t gives one solution. What is fixed and what varies? The equations are fixed; t ranges over all real numbers. What is the smallest check? Put in two values of t and test both equations. What is this not saying? "Two equations, two unknowns" does not guarantee outcome 1. Counting equations is not enough; they must be independent and compatible.

**By hand, every step.** The system `x + y = 3` (A), `2x + 2y = 6` (B).

1. Eliminate x from B: replace B by `B - 2·A`. (Allowed operation; undo with `B + 2·A`.)
2. Compute `2·A`: `2x + 2y = 6`.
3. Left sides: `(2x + 2y) - (2x + 2y) = 0x + 0y = 0`.
4. Right sides: `6 - 6 = 0`.
5. New B: `0 = 0`. True for every pair. Only A remains as a requirement.
6. Describe the solutions of A: choose `x = t` for any real t. Then `t + y = 3`, so `y = 3 - t`.
7. The solutions are the pairs `(t, 3 - t)`, one for every real t.
8. Check with `t = 0`: the pair `(0, 3)`. A: `0 + 3 = 3`. B: `0 + 6 = 6`. Both true.
9. Check with `t = 5`: the pair `(5, -2)`. A: `5 - 2 = 3`. B: `10 - 4 = 6`. Both true.
10. Check with the letter itself: A: `t + (3 - t) = 3`. B: `2t + 2(3 - t) = 2t + 6 - 2t = 6`. True for every t.

The system `x + y = 3` (A), `2x + 2y = 7` (B).

1. Replace B by `B - 2·A`.
2. Left sides: `(2x + 2y) - (2x + 2y) = 0`.
3. Right sides: `7 - 6 = 1`.
4. New B: `0 = 1`. False for every pair.
5. A solution would have to make a false statement true. There is none. The system is inconsistent.

Check by a different route: divide B by 2. It says `x + y = 7/2`. A says `x + y = 3`. The same quantity `x + y` cannot be both 3 and 7/2.

The degenerate equations. `0x + 0y = 0` is true for every pair, so its graph is the whole plane, not a line. `0x + 0y = 1` is false for every pair, so its graph is empty. An equation `ax + by = r` has a line as its graph only when a and b are not both zero. The statement "two lines cross once, are parallel, or coincide" is a statement about such equations.

**In Python, line by line.** The program performs the same elimination on three systems with exact fractions and reports which outcome occurs. Each system is a list of six numbers `a, b, r, c, d, s` for `ax + by = r`, `cx + dy = s`. It requires `a ≠ 0`; its dependent branch also requires `b ≠ 0` because it chooses x freely and divides by b to recover y. All three inputs meet these requirements. For `x = 3`, `2x = 6`, that branch would divide by zero; instead choose y freely and keep `x = 3`. Practice problem 5 classifies systems without these restrictions.

<!-- run:012-07 -->
```python
from fractions import Fraction

systems = [[1, 1, 7, 2, 1, 11], [1, 1, 3, 2, 2, 6], [1, 1, 3, 2, 2, 7]]
for a, b, r, c, d, s in systems:
    m = Fraction(c, a)
    new_c = c - m * a
    new_d = d - m * b
    new_s = s - m * r
    print(f"{a}x + {b}y = {r}, {c}x + {d}y = {s}: second minus {m} times first is {new_c}x + {new_d}y = {new_s}")
    if new_d != 0:
        y = new_s / new_d
        x = (r - b * y) / a
        print("   one solution:", (str(x), str(y)))
    elif new_s == 0:
        print("   0 = 0: dependent, infinitely many solutions; three of them:")
        for t in [0, 1, 5]:
            x, y = t, (r - a * t) / Fraction(b)
            print("     t =", t, "pair", (str(x), str(y)), "| checks:", a * x + b * y == r, c * x + d * y == s)
    else:
        print("   0 =", new_s, ": inconsistent, no solution")
```
<!-- out:012-07 -->
```text
1x + 1y = 7, 2x + 1y = 11: second minus 2 times first is 0x + -1y = -3
   one solution: ('4', '3')
1x + 1y = 3, 2x + 2y = 6: second minus 2 times first is 0x + 0y = 0
   0 = 0: dependent, infinitely many solutions; three of them:
     t = 0 pair ('0', '3') | checks: True True
     t = 1 pair ('1', '2') | checks: True True
     t = 5 pair ('5', '-2') | checks: True True
1x + 1y = 3, 2x + 2y = 7: second minus 2 times first is 0x + 0y = 1
   0 = 1 : inconsistent, no solution
```

- `systems` is a list of three lists. `for a, b, r, c, d, s in systems:` unpacks each inner list into six names.
- `m = Fraction(c, a)` is the multiplier: the number of times the first equation must be subtracted so that the x coefficient of the second becomes zero. For all three systems it is 2.
- `new_c`, `new_d`, `new_s` are the coefficients and right side of "second minus m times first". `new_c` is always 0; that is the elimination.
- The f-string prints the system and the new second equation.
- `if new_d != 0:` is outcome 1. The program divides to get y and substitutes into the first equation to get x. For the first system it prints the pair `('4', '3')`; `str` turns each fraction into text so that the pair prints without the word `Fraction`.
- `elif new_s == 0:` is tried only when the `if` test failed; `elif` is short for "else if". Here the new equation is `0 = 0`, outcome 2. The inner loop prints three members of the family `(t, 3 - t)` and checks both original equations for each.
- `else:` runs when neither test passed: outcome 3, `0 = 1`.

**Picture.**

![Three panels of two lines each: crossing lines with one shared point, two equations drawing the same line with three shared points marked, and two parallel lines with no shared point](../../figures/012_three_cases.png)

Read the three panels from left to right. In each, x is horizontal, y is vertical, the thick blue line is `x + y = 3`, and the dashed orange line is the second equation. Left: the second equation is `x - y = 1`; the lines cross once, at the red circle `(2, 1)`. Middle: the second equation is `2x + 2y = 6`; the dashed line lies exactly on the thick line, and the three red circles are three of the infinitely many shared points `(t, 3 - t)`. Right: the second equation is `2x + 2y = 7`; the lines have the same direction and a constant gap, so they share no point. The titles give the determinant D of the next section: it is zero in the middle and right panels and cannot tell them apart.

**Common mistake.** Reading `0 = 0` as "x = 0 and y = 0", or as "no solution".

<!-- run:012-08 -->
```python
x, y = 0, 0
print("(0, 0) in x + y = 3:", x + y == 3, "| in 2x + 2y = 6:", 2 * x + 2 * y == 6)
count = 0
for x in range(-10, 11):
    for y in range(-10, 11):
        if x + y == 3 and 2 * x + 2 * y == 6:
            count = count + 1
print("integer solutions with x and y from -10 to 10:", count)
```
<!-- out:012-08 -->
```text
(0, 0) in x + y = 3: False | in 2x + 2y = 6: False
integer solutions with x and y from -10 to 10: 18
```

The pair `(0, 0)` satisfies neither equation, so "x = 0, y = 0" is wrong. The count shows that there are many solutions even among integer pairs in a small square. `0 = 0` is a statement about the equations (one of them is redundant), not a value of the unknowns. How to notice: substitute your claimed answer. The repair: when an equation disappears, go back to the equation that remains and describe all of its solutions with a parameter.

**Why a researcher cares.** A dependent system is the smallest example of parameters that the data cannot pin down: a whole family `(t, 3 - t)` fits the requirements equally. In a model this is called non-identifiability, and the main tutorial treats its general form (free variables and the nullspace) in [Math foundations 2, unit 14](../../../tutorial/00_math_foundations_2_linear_algebra.md#elimination), where "a free variable matters only after consistency is established". A researcher who reports "the fitted value of the parameter is 2" for a parameter that lies on such a family is reporting an accident of the solver, not a property of the data.

## Derive the two-variable determinant test

Write a general system with fixed real coefficients:

```text
ax + by = r
cx + dy = s.
```

Multiply the first by d and the second by b, then subtract:

```text
(ad-bc)x = rd-bs.
```

Similarly multiply the second by a and the first by c, then subtract to obtain:

```text
(ad-bc)y = as-cr.
```

The quantity `D=ad-bc` is the **determinant** of this two-by-two coefficient arrangement. If `D≠0`, division is valid:

```text
x = (rd-bs)/D
y = (as-cr)/D.
```

Substitution verifies these values satisfy both equations, so there is exactly one solution. For `2x+3y=13`, `3x-2y=0`, D is `2(-2)-3(3)=-13`; the formulas give x=2, y=3.

The multiplications used to derive these formulas produce necessary consequences even when b or d is zero. They are not all necessarily reversible equation replacements. Existence is supplied separately by substitution: the first left side becomes `[a(rd−bs)+b(as−cr)]/D = r(ad−bc)/D = r`; the second similarly becomes s. Nonzero D makes every solution equal to this pair and makes the verified pair well defined.

If `D=0`, these formulas cannot be used. The system may have no solutions or infinitely many; elimination decides which. In either case it cannot have exactly one real solution. This statement includes equations with all-zero coefficient pairs, but the parallel/coincident-line picture does not cover those degenerate equations.

### Step by step: the determinant test, derived with every step shown

**Say it aloud.** Read `D = ad - bc` as "D equals a times d, minus b times c." By meaning: "the product of the coefficients on one diagonal of the coefficient table, minus the product on the other diagonal." Read `x = (rd - bs)/D` as "x equals r d minus b s, all over D." Say "the determinant of the coefficients" or "the determinant of the system". Read the test as "if D is not zero, the system has exactly one solution; if D is zero, it has none or infinitely many." Do not say "if D is zero there is no solution": half of that sentence is missing. The formulas for x and y have a standard name, **Cramer's rule**.

**How to think about it.** Ask in this order.

1. *What kind of object is D?* One number computed from the four coefficients a, b, c, d. The right sides r and s do not enter.
2. *What is fixed and what varies?* The six numbers a, b, c, d, r, s are fixed (they are given). The unknowns are x and y.
3. *Where does D come from?* From doing elimination once with letters in place of numbers. The derivation below is the second worked example of the previous sections, with a, b, c, d, r, s in place of 2, 3, 3, −2, 13, 0.
4. *What does D ≠ 0 buy?* The right to divide by D. Everything before the division is true for every solution, whatever D is.
5. *What has to be proved?* Two things. Uniqueness: every solution must equal the pair given by the formulas. Existence: that pair is a solution. They are separate, and the lesson's text proves the second by substitution.
6. *What does D = 0 leave open?* Whether the system has no solution or infinitely many. D alone cannot say, because D ignores r and s.
7. *What is the picture?* Arrange the coefficients in a table with rows `a b` and `c d`. D is "down-right diagonal product minus down-left diagonal product".

**By hand, every step.** First with numbers, then with letters. For `2x + 3y = 13`, `3x - 2y = 0`: `a = 2`, `b = 3`, `r = 13`, `c = 3`, `d = -2`, `s = 0`.

1. `a·d = 2·(-2) = -4`.
2. `b·c = 3·3 = 9`.
3. `D = ad - bc = -4 - 9 = -13`.
4. `r·d = 13·(-2) = -26`.
5. `b·s = 3·0 = 0`.
6. `rd - bs = -26 - 0 = -26`.
7. `x = (rd - bs)/D = (-26)/(-13) = 2`.
8. `a·s = 2·0 = 0`.
9. `c·r = 3·13 = 39`.
10. `as - cr = 0 - 39 = -39`.
11. `y = (as - cr)/D = (-39)/(-13) = 3`.
12. Check: `2·2 + 3·3 = 13` and `3·2 - 2·3 = 0`. Both true, and the pair `(2, 3)` is the one found by elimination.

Now the derivation with letters. To show: if `(x, y)` satisfies `ax + by = r` (A) and `cx + dy = s` (B), then `(ad - bc)x = rd - bs` and `(ad - bc)y = as - cr`. Assumed: only that x and y satisfy A and B. Nothing is assumed about a, b, c, d being nonzero.

1. Multiply both sides of A by d: `adx + bdy = rd`. (If two numbers are equal, their products with d are equal. This holds even when d = 0.)
2. Multiply both sides of B by b: `bcx + bdy = bs`. (Same reason, with b.)
3. Subtract the equation of step 2 from the equation of step 1, left sides: `adx + bdy - bcx - bdy`.
4. The two `bdy` terms cancel: `adx - bcx`. (A number minus itself is zero.)
5. Take out the common factor x: `(ad - bc)x`. (Distributive law.)
6. Right sides: `rd - bs`.
7. Result: `(ad - bc)x = rd - bs`.
8. Multiply both sides of B by a: `acx + ady = as`.
9. Multiply both sides of A by c: `acx + bcy = cr`.
10. Subtract step 9 from step 8, left sides: `acx + ady - acx - bcy = ady - bcy = (ad - bc)y`.
11. Right sides: `as - cr`.
12. Result: `(ad - bc)y = as - cr`.

These two results hold for every solution, for every value of D. Now use the hypothesis `D ≠ 0`.

13. Divide step 7 by D: `x = (rd - bs)/D`. (Division by a nonzero number.)
14. Divide step 12 by D: `y = (as - cr)/D`.
15. So any solution must be this one pair. There is at most one solution. (Uniqueness.)

Existence: substitute the pair into A.

16. `ax + by = a(rd - bs)/D + b(as - cr)/D`.
17. One fraction: `[a(rd - bs) + b(as - cr)]/D`.
18. Expand the numerator: `ard - abs + abs - bcr`. (Distributive law, twice.)
19. `-abs + abs = 0`, leaving `ard - bcr`.
20. Take out r: `r(ad - bc) = rD`.
21. So `ax + by = rD/D = r`. Equation A holds. (This division needs D ≠ 0 again.)
22. The same four steps with B: numerator `c(rd - bs) + d(as - cr) = crd - bcs + ads - cdr = s(ad - bc) = sD`, so `cx + dy = s`.

Where each hypothesis was used: "x and y satisfy A and B" in steps 1 to 12; "D ≠ 0" in steps 13 and 14 to divide, and in steps 16 to 22 to form fractions over D and cancel `D/D` in both final checks. If D = 0, steps 7 and 12 read `0 = rd - bs` and `0 = as - cr`. If either right side is not zero, that is a false statement, so no solution exists. If both are zero, steps 7 and 12 say `0 = 0` and give no information; the system may then have infinitely many solutions, or (for degenerate equations such as `0x + 0y = 1`) none. In no case with D = 0 is there exactly one solution. The lesson states this last fact without a proof; problem 7 of the practice section proves it, degenerate equations included.

**In Python, line by line.** First plain Python with exact fractions, then NumPy. In NumPy the coefficient table is a **2-dimensional array**, with rows and columns. Here `np.array` creates it from a Python list of rows, each input row a list. The result is a NumPy `ndarray`, a different type from a Python list (source 11). `np.linalg` is NumPy's linear-algebra module.

<!-- run:012-09 -->
```python
from fractions import Fraction

systems = [[2, 3, 13, 3, -2, 0], [1, 1, 3, 2, 2, 6], [1, 1, 3, 2, 2, 7]]
for a, b, r, c, d, s in systems:
    D = a * d - b * c
    print(f"{a}x + {b}y = {r}, {c}x + {d}y = {s}: D = {a}*{d} - {b}*{c} = {D};  rd - bs = {r * d - b * s};  as - cr = {a * s - c * r}")
    try:
        x = Fraction(r * d - b * s, D)
        y = Fraction(a * s - c * r, D)
        print("   x =", x, " y =", y, "| checks:", a * x + b * y == r, c * x + d * y == s)
    except ZeroDivisionError as error:
        print("   the formulas cannot be used:", type(error).__name__)

import numpy as np
table = np.array([[2.0, 3.0], [3.0, -2.0]])
right = np.array([13.0, 0.0])
print("NumPy determinant:", np.linalg.det(table))
print("NumPy solution:   ", np.linalg.solve(table, right))
for name, second_right in [("dependent", 6.0), ("inconsistent", 7.0)]:
    try:
        np.linalg.solve(np.array([[1.0, 1.0], [2.0, 2.0]]), np.array([3.0, second_right]))
    except np.linalg.LinAlgError as error:
        print("NumPy on the " + name + " system:", type(error).__name__ + ":", error)
```
<!-- out:012-09 -->
```text
2x + 3y = 13, 3x + -2y = 0: D = 2*-2 - 3*3 = -13;  rd - bs = -26;  as - cr = -39
   x = 2  y = 3 | checks: True True
1x + 1y = 3, 2x + 2y = 6: D = 1*2 - 1*2 = 0;  rd - bs = 0;  as - cr = 0
   the formulas cannot be used: ZeroDivisionError
1x + 1y = 3, 2x + 2y = 7: D = 1*2 - 1*2 = 0;  rd - bs = -1;  as - cr = 1
   the formulas cannot be used: ZeroDivisionError
NumPy determinant: -13.0
NumPy solution:    [2. 3.]
NumPy on the dependent system: LinAlgError: Singular matrix
NumPy on the inconsistent system: LinAlgError: Singular matrix

```

- The loop takes three systems: the lesson's example, the dependent system and the inconsistent system of the previous section.
- `D = a * d - b * c` is the determinant. Say: "D is a times d minus b times c." The print shows the arithmetic with the numbers put in, and the two numerators.
- `Fraction(r * d - b * s, D)` builds the exact fraction "numerator over D". When D is 0 it raises `ZeroDivisionError`; the `except` block catches it and prints the name. For the first system the formulas give `x = 2`, `y = 3` and both checks print `True`.
- For the dependent system the print shows `D = 0` and both numerators 0. For the inconsistent system it shows `D = 0` and numerators that are not 0. The error is the same in both cases: the formulas cannot tell the two apart, and elimination (previous section) can.
- `table = np.array([[2.0, 3.0], [3.0, -2.0]])` makes a table with two rows and two columns: first row `2 3`, second row `3 -2`. `right = np.array([13.0, 0.0])` holds the two right sides.
- `np.linalg.det(table)` computes the determinant in float arithmetic and prints `-13.0`. The result is a float, so for other tables it can differ from the exact determinant in the last digits.
- `np.linalg.solve(table, right)` returns the solution `[2. 3.]` as floats.
- For the dependent system NumPy raises `LinAlgError` with the message `Singular matrix`. **Singular** is the standard word for a square coefficient table with determinant zero. NumPy gives the same error for the inconsistent system; it does not classify.

**Common mistake.** Getting a sign wrong in D, for example computing `ad + bc`.

<!-- run:012-10 -->
```python
from fractions import Fraction

a, b, r = 2, 3, 13
c, d, s = 3, -2, 0
wrong_D = a * d + b * c
x = Fraction(r * d - b * s, wrong_D)
y = Fraction(a * s - c * r, wrong_D)
print("wrong D = ad + bc =", wrong_D)
print("x =", x, " y =", y)
print("first equation, 2x + 3y should be 13, is:", a * x + b * y)
print("second equation, 3x - 2y should be 0, is:", c * x + d * y)
```
<!-- out:012-10 -->
```text
wrong D = ad + bc = 5
x = -26/5  y = -39/5
first equation, 2x + 3y should be 13, is: -169/5
second equation, 3x - 2y should be 0, is: 0
```

With the plus sign, D comes out as 5 and the "solution" is `(-26/5, -39/5)`. Substituting gives −169/5 in the first equation, where 13 is required. The second equation happens to give 0, because its right side is 0 and both unknowns were scaled by the same wrong factor; a check in one equation would have missed the error. How to notice: substitute into both original equations. The repair: write the coefficient table, draw the two diagonals, and write "down-right minus down-left" before putting in numbers.

**Why a researcher cares.** The determinant of a 2-by-2 table generalises to square tables of any size, and "determinant not zero" is the exact condition for a linear system to have one solution: [Math foundations 2, unit 19, "Determinants and volume"](../../../tutorial/00_math_foundations_2_linear_algebra.md#determinant) ("For [[a,b],[c,d]], it is ad − bc"). In practice nobody solves large systems by these formulas; libraries use elimination. What a researcher keeps from this section is the structure of the argument: a formula derived by multiplying equations is a necessary condition, and it needs a separate check that the result satisfies the originals. The `LinAlgError: Singular matrix` message is what a dependent or inconsistent set of constraints looks like when it reaches a solver.

## Determination is different from measurement accuracy

Suppose a hypothetical process obeys the affine model `t(n)=a+bn`, measured in seconds for a record count n. Observations `t(2)=7` and `t(5)=13` yield:

```text
a + 2b = 7
a + 5b = 13
3b = 6, so b = 2 and a = 3.
```

b has units seconds per record; a has units seconds. Within this exact model, two distinct input counts determine the parameters. This is an example of **identifiability**: different parameter choices cannot produce the same specified outputs at those inputs. Measuring only n=2 twice cannot separate a from b; every pair with `a+2b=7` fits identical exact observations.

Measurements need not be exact or follow the chosen model. If `t(4)=12`, the fitted line predicts eleven instead. Then no single line satisfies all three equations exactly. Later least squares will teach how to fit conflicting observations by minimizing a stated error criterion. Fitting two observations does not prove that a process follows a line.

Even unique solutions can be highly sensitive to small changes in inputs. Compare:

```text
x+y = 2
x+1.001y = 2.001.
```

Subtract to get `0.001y=0.001`, so `(x,y)=(1,1)`. Change only the second right side to 2.002. Now y=2 and x=0. A 0.001 change in one measurement changed each unknown by one. The coefficient directions are nearly the same, so subtraction leaves a small coefficient that amplifies discrepancies. This introduces **sensitivity**; later conditioning and numerical linear algebra will quantify it. A small determinant alone is not a scale-independent measure of sensitivity, since rescaling equations changes it.

### Step by step: identifiable, exact, and sensitive are three different things

#### Two observations determine two parameters

**Say it aloud.** Read `t(n) = a + bn` as "t of n equals a plus b times n": the time for n records is a fixed part a plus b for each record. Read `t(2) = 7` as "t of two equals seven": with two records the measured time is seven seconds. Say "a and b are identifiable from observations at two different record counts, under the affine model." The last four words are part of the claim. Do not say "the data prove the time is three plus two n": two points fit a line whatever the true process is.

**How to think about it.** What is known and what is unknown has switched. In lesson 008 the line was given and you computed outputs. Here outputs are given and the unknowns are the parameters a and b of the line. Each observation is one linear equation in a and b: the observation `t(2) = 7` says `a + 2b = 7`. What are the units? t in seconds, n in records, so a is in seconds and b is in seconds per record; every term of `a + bn` is then in seconds. An **affine** function is a constant plus a multiple of the input, the kind of function whose graph is a straight line (lesson 008). When do two observations determine a and b? Write the system `a + n₁b = t₁`, `a + n₂b = t₂` with unknowns a and b. Its determinant is `1·n₂ - n₁·1 = n₂ - n₁`. It is nonzero exactly when the two record counts differ. What do the two observations not tell you? Whether the model is right. That needs a third observation, or more.

**By hand, every step.** Observations `t(2) = 7` and `t(5) = 13`.

1. First observation: `a + b·2 = 7`, written `a + 2b = 7` (A).
2. Second observation: `a + 5b = 13` (B).
3. Eliminate a: replace B by B − A. Left sides: `(a + 5b) - (a + 2b) = 3b`.
4. Right sides: `13 - 7 = 6`.
5. `3b = 6`.
6. Divide by 3: `b = 2`. Units: `6 seconds / 3 records = 2 seconds per record`.
7. Substitute into A: `a + 2·2 = 7`, so `a + 4 = 7`.
8. Subtract 4: `a = 3` seconds.
9. Check A: `3 + 2·2 = 7`. Check B: `3 + 5·2 = 13`. Both true.
10. The determinant check: `D = 1·5 - 2·1 = 3`, not zero, so the solution is unique.

The same input twice. Observations `t(2) = 7` and again `t(2) = 7`.

1. Both observations give the same equation `a + 2b = 7`.
2. Determinant: `D = 1·2 - 2·1 = 0`.
3. Elimination: B − A is `0 = 0`. The system is dependent.
4. Solutions: choose any b; then `a = 7 - 2b`. For b = 0, 1, 2, 3 the pairs `(a, b)` are `(7, 0)`, `(5, 1)`, `(3, 2)`, `(1, 3)`. Each fits the data exactly.
5. So a and b are not identifiable from these observations: different parameter pairs produce the same outputs at the observed input.

At the boundary input n = 0, repeated observations `t(0) = 7` give `a + 0b = 7`, so a is fixed at 7 and b is free. For example, `(a, b) = (7, 0)` and `(7, 1)` both fit. The pair is still not uniquely identified, although its first component is.

A third observation that disagrees. Add `t(4) = 12`.

1. The fitted line predicts `t(4) = 3 + 2·4 = 11`.
2. The observation is 12. The difference `12 - 11 = 1` second is called the **residual**: observed value minus predicted value.
3. As a system: `a + 2b = 7`, `a + 5b = 13`, `a + 4b = 12`. The first two force `(a, b) = (3, 2)`, and then the third reads `11 = 12`, false. Three equations, two unknowns, no solution.

**In Python, line by line.** Plain Python with exact fractions.

<!-- run:012-11 -->
```python
from fractions import Fraction

n1, t1 = 2, 7
n2, t2 = 5, 13
D = 1 * n2 - n1 * 1
b = Fraction(t2 - t1, n2 - n1)
a = t1 - b * n1
print("D =", D, "| b =", b, "seconds per record | a =", a, "seconds")
print("t(2) =", a + b * 2, " t(5) =", a + b * 5)

n3, t3 = 4, 12
predicted = a + b * n3
print("t(4) predicted:", predicted, "| observed:", t3, "| residual:", t3 - predicted)

print("same input twice: D =", 1 * 2 - 2 * 1)
for b_try in [0, 1, 2, 3]:
    a_try = 7 - 2 * b_try
    print("  a =", a_try, "b =", b_try, "gives t(2) =", a_try + b_try * 2, "and would give t(5) =", a_try + b_try * 5)
```
<!-- out:012-11 -->
```text
D = 3 | b = 2 seconds per record | a = 3 seconds
t(2) = 7  t(5) = 13
t(4) predicted: 11 | observed: 12 | residual: 1
same input twice: D = 0
  a = 7 b = 0 gives t(2) = 7 and would give t(5) = 7
  a = 5 b = 1 gives t(2) = 7 and would give t(5) = 10
  a = 3 b = 2 gives t(2) = 7 and would give t(5) = 13
  a = 1 b = 3 gives t(2) = 7 and would give t(5) = 16
```

- `n1, t1 = 2, 7` and `n2, t2 = 5, 13` store the two observations: record count and seconds.
- `D = 1 * n2 - n1 * 1` is the determinant of the system in the unknowns a and b: the coefficient table has rows `1 n1` and `1 n2`. It prints 3.
- `b = Fraction(t2 - t1, n2 - n1)` is steps 3 to 6: change in time over change in record count, the slope formula of lesson 008. `a = t1 - b * n1` is steps 7 and 8.
- The second print confirms that the fitted line reproduces both observations.
- `predicted = a + b * n3` evaluates the line at 4 records: 11. The residual printed is 1.
- The last loop is the non-identifiable case. Four different pairs all give `t(2) = 7`. The final column shows what each pair would predict for 5 records: 7, 10, 13, 16. The pairs agree at the observed input and disagree everywhere else, which is why a second, different input is needed.

#### A unique solution can still be fragile

**Say it aloud.** "A change of one thousandth in one right side changed each unknown by one." Say "the system is sensitive to its right side" or "ill-conditioned" (the term the later lessons define). Do not say "the determinant is small, so the system is sensitive": the determinant changes when an equation is multiplied by a constant, and the response to the same change in the original measurement does not. Sensitivity expressed per unit of the rescaled right side has different units and a different numerical value.

**How to think about it.** What is being compared? Two systems that differ in one number, and their two solutions. What is the question? How large is the change of the solution compared with the change of the data. Where does the amplification come from? From dividing by a small number: subtracting the equations leaves `0.001y = …`, so any change on the right is multiplied by `1/0.001 = 1000`. Why is the coefficient small? The two equations are almost the same: the lines have almost the same direction, and a small shift of one moves the crossing point a long way along the other. What is it not about? Rounding in the computer. The effect is present in exact arithmetic.

**By hand, every step.** The system `x + y = 2` (A), `x + 1.001y = 2.001` (B).

1. B − A, left sides: `(x + 1.001y) - (x + y) = 0.001y`.
2. Right sides: `2.001 - 2 = 0.001`.
3. `0.001y = 0.001`.
4. Divide by 0.001: `y = 1`.
5. From A: `x = 2 - 1 = 1`. Solution `(1, 1)`.

Change the right side of B to 2.002.

1. B − A, left sides: `0.001y`, as before.
2. Right sides: `2.002 - 2 = 0.002`.
3. `0.001y = 0.002`.
4. Divide by 0.001: `y = 2`.
5. From A: `x = 2 - 2 = 0`. Solution `(0, 2)`.

The data changed by `2.002 - 2.001 = 0.001`. The unknown y changed by `2 - 1 = 1`, and x by `0 - 1 = -1`. The amplification is `1/0.001 = 1000`.

The determinant under rescaling. For the system as written, `D = 1·1.001 - 1·1 = 0.001`. Multiply both equations by 1000: `1000x + 1000y = 2000`, `1000x + 1001y = 2001`. Now `D = 1000·1001 - 1000·1000 = 1001000 - 1000000 = 1000`. The solution set is the same (multiplying by a nonzero number is a reversible operation), the change in the solution for the same original measurement change is the same, and D is a million times larger. The original change of 0.001 becomes 1 in the rescaled second right side. Thus the change in y per original unit is still 1000, while its change per rescaled unit is 1.

**In Python, line by line.** Exact fractions first, then floats. `Fraction(1001, 1000)` is the exact number 1.001.

<!-- run:012-12 -->
```python
from fractions import Fraction

a, b, r = Fraction(1), Fraction(1), Fraction(2)
c, d = Fraction(1), Fraction(1001, 1000)
for s in [Fraction(2001, 1000), Fraction(2002, 1000)]:
    D = a * d - b * c
    x = (r * d - b * s) / D
    y = (a * s - c * r) / D
    print("right side", float(s), "| D =", D, "| x =", x, "| y =", y)

k = 1000
D_scaled = (k * a) * (k * d) - (k * b) * (k * c)
x = ((k * r) * (k * d) - (k * b) * (k * Fraction(2001, 1000))) / D_scaled
print("both equations times 1000: D =", D_scaled, "| x =", x)

for s in [2.001, 2.002, 2.0005]:
    D = 1.0 * 1.001 - 1.0 * 1.0
    x = (2.0 * 1.001 - 1.0 * s) / D
    y = (1.0 * s - 1.0 * 2.0) / D
    print("floats, right side", s, "| D =", D, "| x =", x, "| y =", y)
```
<!-- out:012-12 -->
```text
right side 2.001 | D = 1/1000 | x = 1 | y = 1
right side 2.002 | D = 1/1000 | x = 0 | y = 2
both equations times 1000: D = 1000 | x = 1
floats, right side 2.001 | D = 0.0009999999999998899 | x = 1.0 | y = 1.0
floats, right side 2.002 | D = 0.0009999999999998899 | x = 0.0 | y = 2.0
floats, right side 2.0005 | D = 0.0009999999999998899 | x = 1.499999999999778 | y = 0.500000000000222
```

- The first loop solves the system twice with exact fractions, once for each right side. `float(s)` only makes the print readable. The solutions are exactly `(1, 1)` and `(0, 2)`, and D is exactly 1/1000 both times.
- `D_scaled` is the determinant after multiplying both equations by 1000. It prints 1000, and the solution x is still 1.
- The last loop repeats the calculation with floats, for the two right sides of the lesson and for a third one, 2.0005, whose exact solution is `(3/2, 1/2)`. The float D is not exactly 0.001: 1.001 cannot be stored exactly in binary, and the subtraction `1.001 - 1.0` exposes the stored error. For the first two right sides the numerators carry a matching error and the quotients print as exactly `1.0`, `0.0` and `2.0`; that is a property of these particular numbers. For the third the results are `1.499999999999778` and `0.500000000000222`: wrong from the thirteenth decimal place, an error about a thousand times the usual float rounding of about `2e-16`. The small divisor amplifies rounding by the same factor of 1000 by which it amplifies a change in the data.

**Picture.**

![Two panels. Left: two lines that cross at a wide angle; shifting one right side by 0.2 moves the crossing point slightly. Right: lines with nearly the same direction; the same shift moves the crossing point from 1, 1 to 0, 2](../../figures/012_sensitivity.png)

Look first at the solution before the change (orange-red circle) and after it (white square). The two markers are close together in the left panel; in the right panel an orange-red segment connects them. Both panels keep the solid blue line `x + y = 2` fixed and raise the right side of the second equation by 0.2, which moves the dashed orange line to the dotted green line. In the left panel the second equation is `x - y = 0`; the lines cross at a wide angle and the solution moves from `(1, 1)` to `(1.1, 0.9)`. In the right panel the second equation is `x + 1.2y = 2.2`; the lines are close to parallel and the same change moves the solution from `(1, 1)` to `(0, 2)`. The picture uses 1.2 where the lesson uses 1.001, because lines for 1.001 could not be told apart by eye; the lesson's system is the same picture with an even narrower angle. Conclude: the nearer two lines are to parallel, the further their crossing point travels when one of them is shifted.

**Common mistake.** Passing floats to `Fraction(numerator, denominator)`, as happens when the lesson's exact code is reused with decimal coefficients.

<!-- run:012-13 -->
```python
from fractions import Fraction

a, b, r = 1, 1, 2
c, d, s = 1, 1.001, 2.001
D = a * d - b * c
print("D =", D)
try:
    x = Fraction(r * d - b * s, D)
except TypeError as error:
    print(type(error).__name__ + ":", error)

d, s = Fraction(1001, 1000), Fraction(2001, 1000)
D = a * d - b * c
print("with exact inputs: D =", D, "| x =", (r * d - b * s) / D, "| y =", (a * s - c * r) / D)
```
<!-- out:012-13 -->
```text
D = 0.0009999999999998899
TypeError: both arguments should be Rational instances
with exact inputs: D = 1/1000 | x = 1 | y = 1
```

With `d = 1.001` the determinant is a float, and the two-argument form `Fraction(numerator, denominator)` refuses floats: it raises `TypeError`. The printed D also shows the stored error of 1.001. How to notice: the error message names the cause. The repair: enter each decimal as an exact fraction (`Fraction(1001, 1000)`), and divide fractions with `/`, as the last line does.

**Why a researcher cares.** Three separate questions hide in "we estimated the parameters". Are they identifiable (is the solution unique under the model)? Does the model fit (do further observations agree)? Is the estimate stable (does a small change in the data move it a little or a lot)? The main tutorial quantifies the third with the condition number in [Math foundations 2, unit 29, "Conditioning and numerical rank"](../../../tutorial/00_math_foundations_2_linear_algebra.md#conditioning), whose worked example is this section's effect in another system: adding `10⁻⁵` to a right side changes the solution by 1. The second question leads to least squares, [Classical ML foundations, unit 3](../../../tutorial/00_classical_ml_foundations.md#least_squares). In a regression the same thing happens when two input features are almost copies of each other: the equations for their two weights are nearly parallel lines, and the fitted weights travel a long way when one data value changes slightly, as `(1, 1)` travelled to `(0, 2)` here.

## Exact Python calculation

This block names the six coefficients and uses exact fractions. It is for the nonsingular example with nonzero D; it is not a general solver for singular systems.

Predict each output before running. Explain one result aloud afterward, then change an input to a boundary case and predict again.

```python
from fractions import Fraction

a, b, r = 2, 3, 13
c, d, s = 3, -2, 0
D = a * d - b * c
x = Fraction(r * d - b * s, D)
y = Fraction(a * s - c * r, D)
print(D)
print(x)
print(y)
print(a * x + b * y == r)
print(c * x + d * y == s)
```

Expect `-13`, `2`, `3`, `True`, `True`. Tuple assignment puts corresponding values into the three names. `Fraction(numerator, denominator)` requires a nonzero denominator; the mathematical condition D≠0 is also a computational precondition.

### Step by step: the code block, one line at a time, and its boundary cases

**Say it aloud.** `D = a * d - b * c`: "D is assigned a times d minus b times c." `x = Fraction(r * d - b * s, D)`: "x is assigned the exact fraction r d minus b s, over D." `print(a * x + b * y == r)`: "print whether a x plus b y equals r." The first two lines assign; the last one compares and prints `True` or `False`.

**How to think about it.** What does the block take as given? Six integers, and the unstated condition `D ≠ 0`. What does it produce? The one solution as two exact fractions, and two truth values that verify it. What is the **precondition**, the condition that must hold before the code may be used? `D ≠ 0`. What happens when it fails? Python raises `ZeroDivisionError` at the first `Fraction(..., D)`. The error is the program's way of saying that the mathematical formula does not apply. What is the block not? A solver for every system: for D = 0 it stops, and it does not say whether there are no solutions or infinitely many.

**By hand, every step.** Trace the names through the lesson's block.

1. `from fractions import Fraction` makes the name `Fraction` available.
2. `a, b, r = 2, 3, 13`: three assignments at once, by position. After it, `a` is 2, `b` is 3, `r` is 13. This is the equation `2x + 3y = 13`.
3. `c, d, s = 3, -2, 0`: `c` is 3, `d` is −2, `s` is 0. This is `3x - 2y = 0`.
4. `D = a * d - b * c`: products first, `2·(-2) = -4` and `3·3 = 9`; then `-4 - 9 = -13`. `D` is −13.
5. `x = Fraction(r * d - b * s, D)`: numerator `13·(-2) - 3·0 = -26`; `Fraction(-26, -13)` reduces to 2. `x` is the fraction 2.
6. `y = Fraction(a * s - c * r, D)`: numerator `2·0 - 3·13 = -39`; `Fraction(-39, -13)` reduces to 3. `y` is the fraction 3.
7. `print(D)` shows `-13`.
8. `print(x)` shows `2`.
9. `print(y)` shows `3`.
10. `print(a * x + b * y == r)`: `2·2 + 3·3 = 13`, and `13 == 13` is `True`.
11. `print(c * x + d * y == s)`: `3·2 + (-2)·3 = 0`, and `0 == 0` is `True`.

The five printed lines are `-13`, `2`, `3`, `True`, `True`, as the lesson says.

**In Python, line by line.** The program runs the same block on four inputs, including the boundary cases the lesson asks you to try: a dependent system, an inconsistent system, and a system with a zero coefficient where the formulas still work.

<!-- run:012-14 -->
```python
from fractions import Fraction

cases = [
    ("the lesson's example", [2, 3, 13, 3, -2, 0]),
    ("a zero coefficient, b = 0", [2, 0, 6, 1, 1, 5]),
    ("dependent", [2, 1, 5, 4, 2, 10]),
    ("inconsistent", [2, 1, 5, 4, 2, 11]),
]
for name, numbers in cases:
    a, b, r, c, d, s = numbers
    D = a * d - b * c
    print(name + ": D =", D)
    try:
        x = Fraction(r * d - b * s, D)
        y = Fraction(a * s - c * r, D)
        print("   x =", x, "| y =", y, "|", a * x + b * y == r, c * x + d * y == s)
    except ZeroDivisionError as error:
        print("   " + type(error).__name__ + ":", error)
```
<!-- out:012-14 -->
```text
the lesson's example: D = -13
   x = 2 | y = 3 | True True
a zero coefficient, b = 0: D = 2
   x = 3 | y = 2 | True True
dependent: D = 0
   ZeroDivisionError: Fraction(0, 0)
inconsistent: D = 0
   ZeroDivisionError: Fraction(-1, 0)
```

- `cases` is a list of pairs: a name as text and a list of six numbers. `for name, numbers in cases:` unpacks each pair; `a, b, r, c, d, s = numbers` unpacks the six numbers.
- For the lesson's example the output repeats `D = -13`, `x = 2`, `y = 3`, `True True`.
- The second case is `2x = 6`, `x + y = 5`. Here b is 0, so the step "multiply the second equation by b" in the derivation is a multiplication by zero. The formulas still give the correct pair `(3, 2)`, because D is `2·1 - 0·1 = 2`, not zero, and the existence check by substitution does not depend on how the formulas were found. This is the point of the lesson's paragraph about "necessary consequences even when b or d is zero".
- The third and fourth cases are the Checkpoint's systems. Both have `D = 0` and both stop with `ZeroDivisionError`; the message after the colon is Python's text for a `Fraction` with denominator zero. The program gives the same response to a system with infinitely many solutions and to a system with none.

**Common mistake.** Reading the `ZeroDivisionError` as "this system has no solution". The third case has infinitely many solutions, `(t, 5 - 2t)` for every real t, and raises the same error. The error says "the formula does not apply". How to notice: run elimination and see whether it ends in `0 = 0` or `0 = nonzero`. Snippet 012-07 does this when `a ≠ 0` and, in its dependent branch, `b ≠ 0`; problem 5's classifier also covers the other cases. The nonzero right side need not be 1: `2x + y = 5`, `4x + 2y = 12` gives `0 = 12 - 10 = 2`. The repair: test `D == 0` before dividing, and branch to elimination when it is true.

**Why a researcher cares.** Stating a precondition and checking it in code is the difference between a function that fails loudly at the cause and one that returns nonsense later. `Fraction` fails loudly. Float arithmetic often does not: dividing by a float D that is tiny but not zero returns a result without any error message, and the result carries amplified rounding, as snippet 012-12 showed in mild form. The main tutorial's unit on elimination lists "dividing by a zero pivot instead of searching another row" as its first common mistake: [Math foundations 2, unit 14](../../../tutorial/00_math_foundations_2_linear_algebra.md#elimination).

## Mental model

Think of simultaneous equations as overlapping constraints and elimination as reversible replacement of those constraints. A unique intersection determines an assignment within the model. This picture does not make the observations exact, guarantee the model's appropriateness, or ensure the solution is insensitive to noise. Preserve constraints until you have established equivalence.

## Speaking the language

Say “a pair satisfying both equations,” “consistent,” “inconsistent,” “dependent,” and “unique solution.” Say “replace the second equation by the second minus the first,” specifying which equation remains. Read `ad-bc` as “a times d minus b times c”; call it a determinant, not a denominator that is automatically safe. “Identifiable from these observations under this model” states the scope of a parameter claim.

## Translation practice

“The pair satisfies both constraints” becomes `(ax+by=r) ∧ (cx+dy=s)`. Python uses `(a*x + b*y == r) and (c*x + d*y == s)`. Repair “two equations always solve two unknowns”: unique determination needs compatible independent constraints, while repeated or contradictory equations do not supply a unique answer.

## Exercises

1. Solve `x+y=9`, `x-y=3` by elimination and check both equations.
2. Solve `2x-y=1`, `x+2y=8` by substitution.
3. Classify `x-2y=4`, `3x-6y=12` and describe all solutions using a real parameter t.
4. Classify `x-2y=4`, `3x-6y=13`, giving the contradictory eliminated equation.
5. Compute D and solve `4x+y=9`, `2x-y=3`.
6. Given only `a+3b=10`, can you identify both real parameters a and b? Give two different fitting pairs. What if you additionally know `a+b=6`?
7. Explain why replacing `x=1`, `y=2` by only `x+y=3` is invalid as an equivalent system.
8. Solve `x+y=2`, `x+1.01y=2.02` exactly, treating decimals as exact values. Explain the sensitivity illustrated.
9. State `D≠0` aloud as a mathematical and a programming precondition for the displayed formulas. Translate checking `(x,y)=(2,3)` against `2x+3y=13`, `3x-2y=0` into a Python Boolean expression. Repair “True on one equation means the system is solved.”

## Worked solutions

1. Adding yields `2x=12`, so x=6; the first then gives y=3. Checks: 6+3=9 and 6-3=3.
2. From the first, `y=2x-1`. Substitute: `x+2(2x-1)=8`, so `5x=10`, x=2 and y=3. Checks: 4-3=1 and 2+6=8.
3. Subtract three times the first from the second to get `0=0`; the first remains. With y=t, x=4+2t. All `(4+2t,t)` for real t satisfy both.
4. Elimination yields `0=1`, so no solution.
5. `D=4(-1)-1(2)=-6`. Adding the original equations gives `6x=12`, x=2; then y=1. Both originals check.
6. Not from one equation: `(a,b)=(10,0)` and `(7,1)` both fit. With the second equation, subtract it from the first to get `2b=4`, so b=2 and a=4. The additional independent input separates the parameters.
7. The new equation admits extra pairs such as `(0,3)`. It is necessary for the original pair but not sufficient for both original constraints. Keep one original equation alongside a reversible replacement of the other.
8. Subtraction gives `0.01y=0.02`, so y=2 and x=0. A small difference between the equation coefficients divides the small right-side difference; changes of that size can produce order-one changes in the unknowns. Exact decimal arithmetic isolates the mathematical effect from float rounding.
9. “D is nonzero”: mathematically division is defined and the system has a unique solution; computationally the Fraction denominators must be nonzero. With `x=2`, `y=3`, use `(2*x + 3*y == 13) and (3*x - 2*y == 0)`. Both constraints must evaluate true for this supplied pair to solve the system.

## Checkpoint

Solve `2x+y=5`, `4x+2y=10` and then the system with the second right side changed to eleven. D is zero in both. The first system has solutions `(t,5-2t)` for every real t; the second yields `0=1` and has none. Explain why D=0 alone does not distinguish those outcomes, and why two observations at the same input do not identify both coefficients of an affine model.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever several equations must hold together.

1. **What are the unknowns, and what is given?** Write the unknowns in a fixed order. In a model-fitting problem the unknowns are the parameters, and the data are the given numbers.
2. **What is a solution?** One assignment to all unknowns that makes every equation true. Test a candidate in every original equation.
3. **Is each step reversible?** Swap; multiply by a nonzero number; add a multiple of a kept equation. Say which equation is replaced and which is kept.
4. **What did elimination leave?** With a nonzero x coefficient in the kept first equation, a nonzero y coefficient in the reduced second gives one solution; `0 = 0` leaves a family; `0 = nonzero` gives none. If the first equation has no x coefficient, swap equations or solve the remaining requirements directly.
5. **Is D zero?** `D = ad - bc ≠ 0` means exactly one solution. `D = 0` means "not exactly one", and elimination decides which.
6. **Is the claim about the model or about the world?** A unique solution says the parameters are determined under the assumed model by these observations. It does not say the model is right.
7. **How far does the solution move when the data move a little?** Change one right side slightly and solve again. If the solution jumps, report that with the solution.
8. **Exact or float?** Do the check in exact fractions when the inputs are exact; a float answer to a sensitive system carries amplified rounding.

### Where this lives in real systems

- **Elimination for any number of unknowns:** [Math foundations 2, unit 14](../../../tutorial/00_math_foundations_2_linear_algebra.md#elimination). The same three reversible operations, and the same outcomes (pivot, redundant row, contradiction).
- **The determinant in general:** [Math foundations 2, unit 19](../../../tutorial/00_math_foundations_2_linear_algebra.md#determinant). For a 2-by-2 table it is `ad - bc`; it is nonzero exactly when the system has one solution.
- **Sensitivity, measured:** [Math foundations 2, unit 29, "Conditioning and numerical rank"](../../../tutorial/00_math_foundations_2_linear_algebra.md#conditioning).
- **A two-unknown system inside machine learning:** the least-squares line has two normal equations in intercept and slope; [Classical ML foundations, unit 3](../../../tutorial/00_classical_ml_foundations.md#least_squares) solves them by elimination by hand and with `np.linalg.solve` at [`code/ml/ml1.py`, line 28](../../../code/ml/ml1.py).
- **What the Transformer does not do:** its forward pass multiplies by matrices and solves no linear system; unit 14 of Math foundations 2 says so in its "Where you will use this" paragraph ("Paper Eq. 1 itself requires multiplication, not solving a linear system"). Systems of equations enter around the model: in least-squares probes and in analysis of what the weights can and cannot be determined from.

### A small investigation

**Question.** The lesson says: "A small determinant alone is not a scale-independent measure of sensitivity, since rescaling equations changes it." Test this. What does predict how much the solution moves: the determinant, or how close the two equations are to each other?

**Setup.** For a gap e > 0 take the system `x + y = 2`, `x + (1 + e)y = 2 + e`. Its solution is `(1, 1)` for every e, and the two lines get closer to parallel as e shrinks. Raise the second right side by `δ = 1/1000` (say “delta equals one thousandth”) and solve again. Define the amplification as (change in y) divided by the original, unscaled change δ. Keep this denominator for both versions of the equations. Then write the same two equations in other units: multiply both by 1000 (the measurement and its change are multiplied too) and repeat. At scale 1000 the written right side changes by `1000δ = 1`; dividing by that change would instead give amplification `1/(1000e)`. We divide by δ to compare the same physical measurement change in its original units.

**Prediction, written before running.** (a) The amplification is `1/e`: ten times closer lines, ten times the movement. (b) Multiplying both equations by 1000 leaves the amplification unchanged and multiplies the determinant by `1000 × 1000 = 1,000,000`. So two systems with the same determinant can have different sensitivity, and two systems with different determinants can have the same.

**Criterion, decided before running.** Exact arithmetic is used, so the test is equality. (a) is confirmed if the amplification column equals `1/e` in every row. (b) is confirmed if the two amplification columns are equal in every row while the two determinant columns differ by the factor 1,000,000 in every row.

<!-- run:012-15 -->
```python
from fractions import Fraction

delta = Fraction(1, 1000)
print("        e | amplification | D as written | amplification, scaled | D, scaled")
for k in range(0, 7):
    e = Fraction(1, 10**k)
    results = []
    for scale in [1, 1000]:
        a, b, r = scale * 1, scale * 1, scale * 2
        c, d = scale * 1, scale * (1 + e)
        s_before = scale * (2 + e)
        s_after = scale * (2 + e + delta)
        D = a * d - b * c
        y_before = (a * s_before - c * r) / D
        y_after = (a * s_after - c * r) / D
        results.append((y_after - y_before) / delta)
        results.append(D)
    print(f"{str(e):>9} | {str(results[0]):>13} | {str(results[1]):>12} | {str(results[2]):>21} | {results[3]}")
```
<!-- out:012-15 -->
```text
        e | amplification | D as written | amplification, scaled | D, scaled
        1 |             1 |            1 |                     1 | 1000000
     1/10 |            10 |         1/10 |                    10 | 100000
    1/100 |           100 |        1/100 |                   100 | 10000
   1/1000 |          1000 |       1/1000 |                  1000 | 1000
  1/10000 |         10000 |      1/10000 |                 10000 | 100
 1/100000 |        100000 |     1/100000 |                100000 | 10
1/1000000 |       1000000 |    1/1000000 |               1000000 | 1
```

Reading the program: `delta` is the change of the measurement in the original units; `s_after - s_before` is `scale * delta`. The outer loop takes `e = 1, 1/10, …, 1/1000000`. The inner loop runs twice, with `scale = 1` (equations as written) and `scale = 1000` (both equations multiplied by 1000). Inside, the six coefficients are built, the determinant is computed, and y is computed from the formula `y = (as - cr)/D` before and after the change. `results` collects, for each scale, the amplification and the determinant. The print writes five columns: e and the four entries of `results`. The formats `:>9`, `:>13`, `:>12`, and `:>21` right-align e and the first three entries within those widths; the last entry has no width specified.

**Result.** Prediction (a) is confirmed: the amplification column reads 1, 10, 100, …, 1000000, which is `1/e` in every row. Prediction (b) is confirmed: the scaled amplification column is identical to the unscaled one, and the scaled determinant is 1,000,000 times the unscaled one in every row. Compare two rows: the system with `e = 1/1000` as written has `D = 1/1000` and amplification 1000. The system with `e = 1` written in the scaled units has `D = 1000000` and amplification 1; the system with `e = 1/1000000` in scaled units has `D = 1` and amplification 1000000. The size of D by itself orders these systems wrongly.

**What would have changed my mind.** If scaling the equations had changed the amplification, the determinant would carry information about sensitivity that the gap e does not, and the lesson's sentence would be wrong. It did not. A limit of this experiment: it changes only one right side and looks only at one family of systems. The general tool, the condition number, is in lesson 029.

**Picture.**

![Two panels with multiplicative axis scales against the gap e. Left: the amplification for the equations as written and for the rescaled equations, both on the line 1 over e. Right: the determinants of the two versions, a factor of one million apart](../../figures/012_amplification.png)

Look at the left panel first. Both axes use a **logarithmic scale**: equal distances represent equal multiplicative factors, rather than equal added amounts. A plot with this scale on both axes is called **log-log**; lesson 014 develops logarithms. The labelled ticks divide e by 10 at each step to the right. Upward, labelled ticks multiply by 10 in the left panel and by 100 in the right panel. In the left panel the vertical axis is the change in y divided by the original, unscaled change δ. The hollow blue circles (equations as written) and the red crosses (both equations multiplied by 1000) sit on top of each other, on the dotted line `1/e`. In the right panel the vertical axis is the determinant: at each e the cross is three major grid intervals above the circle. Each interval multiplies by 100, so the factor is `100³ = 1,000,000`. Conclude: rescaling changes the determinant and leaves the response per original measurement unit unchanged, so the determinant's size alone does not measure this sensitivity.

### Say it in one minute

"A system of equations asks for one assignment of the unknowns that makes every equation true. For two unknowns the assignment is an ordered pair, and each equation with a nonzero coefficient pair is a line, so a solution of two such equations is a point on both lines. An equation with both coefficients zero instead describes the whole plane or no points. I solve by substitution, replacing an unknown by an expression equal to it, or by elimination, replacing one equation by itself plus a multiple of another that I keep. Both are reversible, so the solution set does not change. With a nonzero x coefficient in the kept equation, eliminating x from the second ends in one of three ways: a determined y and one solution; zero equals zero, which means one equation was redundant and there is a whole family of solutions that I describe with a parameter; or zero equals a nonzero number, which means no solution. The determinant a d minus b c tells me whether I am in the first case: nonzero means exactly one solution, given by Cramer's formulas, and zero means not exactly one. For fitting a model, a unique solution means the parameters are identifiable from these observations under the model. It does not mean the model is true, and it does not mean the estimate is stable: when the two lines are nearly parallel, a tiny change in the data moves the solution a long way, and the determinant's size is not a reliable measure of that."

## More practice, fully worked

**Problem 1 (by hand, routine).** Solve `3x + 2y = 7`, `5x - 3y = 4` by elimination. Confirm with the determinant formulas.

*Solution.*

1. Eliminate y. Its coefficients are 2 and −3; a common multiple is 6.
2. Multiply the first equation by 3: `9x + 6y = 21`.
3. Multiply the second equation by 2: `10x - 6y = 8`.
4. Add: left `9x + 10x + 6y - 6y = 19x`; right `21 + 8 = 29`.
5. `19x = 29`, so `x = 29/19`.
6. Substitute into the first original: `3·(29/19) + 2y = 7`, so `87/19 + 2y = 133/19`. (`7 = 133/19`.)
7. Subtract `87/19`: `2y = 46/19`.
8. Divide by 2: `y = 23/19`.
9. Check in the second original: `5·(29/19) - 3·(23/19) = 145/19 - 69/19 = 76/19 = 4`. True.

Determinant route: `D = 3·(-3) - 2·5 = -9 - 10 = -19`. `x = (rd - bs)/D = (7·(-3) - 2·4)/(-19) = (-21 - 8)/(-19) = 29/19`. `y = (as - cr)/D = (3·4 - 5·7)/(-19) = (12 - 35)/(-19) = 23/19`. The same pair.

**Problem 2 (by hand).** Classify and solve: (a) `2x - 4y = 6`, `-3x + 6y = -9`; (b) `2x - 4y = 6`, `-3x + 6y = 5`.

*Solution.* (a)

1. `D = 2·6 - (-4)·(-3) = 12 - 12 = 0`. Not exactly one solution. Use elimination to decide.
2. Multiplier for the second equation: `-3/2`. Replace the second by second − (−3/2)·first, which is second + (3/2)·first.
3. `(3/2)·first`: `3x - 6y = 9`.
4. Left sides: `(-3x + 6y) + (3x - 6y) = 0`. Right sides: `-9 + 9 = 0`.
5. `0 = 0`: dependent. The first equation remains: `2x - 4y = 6`, or after dividing by 2, `x - 2y = 3`.
6. Parameter: let `y = t`. Then `x = 3 + 2t`. Solutions: `(3 + 2t, t)` for every real t.
7. Check with the letter: first: `2(3 + 2t) - 4t = 6 + 4t - 4t = 6`. Second: `-3(3 + 2t) + 6t = -9 - 6t + 6t = -9`. True for every t.

(b)

1. D is the same, 0.
2. The same elimination, left sides: 0. Right sides: `5 + 9 = 14`.
3. `0 = 14`: inconsistent. No solution.

**Problem 3 (find and repair the error).** A solution reads: "Solve `x + 2y = 5`, `3x - y = 1`. Add the equations: `4x + y = 6`. Take `x = 0`; then `y = 6`. Answer: `(0, 6)`." Find the error, show the answer is wrong, and repair.

*Solution.* The error: both original equations were replaced by their sum. The sum is a consequence of the system, and one equation in two unknowns has infinitely many solutions; choosing `x = 0` picks one of them at random. Test `(0, 6)` in the originals: first, `0 + 2·6 = 12`, not 5. It is not a solution.

Repair, keeping an original equation:

1. From the second equation isolate y: `y = 3x - 1`. (Add y to both sides, subtract 1.)
2. Substitute into the first: `x + 2(3x - 1) = 5`.
3. Distribute: `x + 6x - 2 = 5`.
4. Combine: `7x - 2 = 5`.
5. Add 2: `7x = 7`.
6. Divide by 7: `x = 1`.
7. Recover y: `y = 3·1 - 1 = 2`.
8. Check: `1 + 2·2 = 5` and `3·1 - 2 = 1`. Both true.

The correct solution `(1, 2)` also satisfies the sum, `4 + 2 = 6`, as every solution must. The sum was a correct statement and an insufficient one.

**Problem 4 (explain aloud).** A report says: "From runs with 2 and 5 records we identified a = 3 s and b = 2 s per record." Explain to a colleague what this sentence claims and what it does not.

*Model answer.* "The claim has a scope. It assumes the time is an affine function of the record count, a plus b n. Under that assumption, each run gives one linear equation in a and b, and two runs at different record counts give a system whose determinant is five minus two, three, which is not zero. So exactly one pair of parameters reproduces both measurements, and that pair is three and two. That is what 'identified' means: no other pair fits these two numbers under this model. It does not claim the process is affine; any two points lie on a line, so two runs cannot test the model at all. A third run at a different count could: if it gave twelve seconds at four records where the line predicts eleven, the model would not fit exactly. It also does not claim the values are accurate; if the measurements have error, the parameters inherit it, and a small difference between input counts can make the slope more sensitive: its error is the difference of the timing errors divided by the difference of the counts. At counts 1000 and 1001, that denominator is 1, so it does not amplify the slope error numerically. But if only the second timing increases by 0.001 seconds, the slope increases by 0.001 seconds per record and the intercept changes by `-1000·0.001 = -1` second. The intercept extrapolates back to zero records, far from those observations. If both runs use the same count n₀ and give the same exact time t₀, they impose only `a + n₀b = t₀`. The pair `(a, b)` is not uniquely identified. At n₀ = 0 this equation fixes a = t₀ and leaves b free. At n₀ ≠ 0, choosing any b gives `a = t₀ - n₀b`, so neither parameter is individually fixed. If the two times disagree at that same input, no pair fits both."

**Problem 5 (coding).** Write a program that classifies any system `ax + by = r`, `cx + dy = s` with integer coefficients as having one solution, infinitely many, or none, including degenerate equations such as `0x + 0y = 1`. Cross-check it by counting solutions on a grid of integers.

*Solution.* The plan, with reasons. If `D ≠ 0` there is one solution (the determinant test). If `D = 0`: when all four coefficients are zero, the equations read `0 = r` and `0 = s`, so every pair is a solution if `r = s = 0` and no pair is otherwise. When some coefficient is not zero, reorder so that the first equation has one; then the system has solutions exactly when both numerators `rd - bs` and `as - cr` are zero (problem 7 shows why), and then it has infinitely many.

<!-- run:012-16 -->
```python
systems = [
    [2, 3, 13, 3, -2, 0],
    [1, 1, 3, 2, 2, 6],
    [1, 1, 3, 2, 2, 7],
    [0, 0, 1, 0, 0, 1],
    [0, 0, 0, 1, 1, 1],
    [0, 0, 0, 0, 0, 0],
    [0, 2, 4, 0, 3, 6],
]
for a, b, r, c, d, s in systems:
    D = a * d - b * c
    if D != 0:
        verdict = "one solution"
    else:
        if a == 0 and b == 0:
            a, b, r, c, d, s = c, d, s, a, b, r
        if a == 0 and b == 0:
            verdict = "infinitely many" if (r == 0 and s == 0) else "none"
        elif r * d - b * s == 0 and a * s - c * r == 0:
            verdict = "infinitely many"
        else:
            verdict = "none"
    count = 0
    for x in range(-6, 7):
        for y in range(-6, 7):
            if a * x + b * y == r and c * x + d * y == s:
                count = count + 1
    print(f"{a}x + {b}y = {r}, {c}x + {d}y = {s} | D = {D} | {verdict} | grid solutions: {count}")
```
<!-- out:012-16 -->
```text
2x + 3y = 13, 3x + -2y = 0 | D = -13 | one solution | grid solutions: 1
1x + 1y = 3, 2x + 2y = 6 | D = 0 | infinitely many | grid solutions: 10
1x + 1y = 3, 2x + 2y = 7 | D = 0 | none | grid solutions: 0
0x + 0y = 1, 0x + 0y = 1 | D = 0 | none | grid solutions: 0
1x + 1y = 1, 0x + 0y = 0 | D = 0 | infinitely many | grid solutions: 12
0x + 0y = 0, 0x + 0y = 0 | D = 0 | infinitely many | grid solutions: 169
0x + 2y = 4, 0x + 3y = 6 | D = 0 | infinitely many | grid solutions: 13
```

Line by line: each system is unpacked into six names. `D != 0` settles the first case. Otherwise, `a, b, r, c, d, s = c, d, s, a, b, r` swaps the two equations when the first one has both coefficients zero (the right side is computed first, then assigned, so the swap needs no helper name). If the first equation still has both coefficients zero, all four are zero and the verdict depends on the right sides; `X if condition else Y` chooses between two values. Otherwise the two numerators decide. For these seven systems, the grid count supplies a limited cross-check: 1 for "one solution", more than 1 for "infinitely many", and 0 for "none". A finite integer grid cannot classify arbitrary real solution sets. Problem 1 has the unique non-integer solution `(29/19, 23/19)` and grid count 0. The dependent system `2x + 2y = 1`, `4x + 4y = 2` also has grid count 0, because an even integer cannot equal 1. A unique solution outside the square is missed too. In the output, the fourth system `0x + 0y = 1` twice has D = 0 and is classified "none"; the last, `2y = 4`, `3y = 6`, has D = 0 and infinitely many solutions `(t, 2)`. The printed equations of the fifth system appear swapped, because the program reordered them.

**Problem 6 (connects to machine learning).** The lesson's three observations `t(2) = 7`, `t(5) = 13`, `t(4) = 12` fit no single line exactly. The least-squares line (lesson 027) is the line `a + bn` that makes the sum of squared residuals as small as possible, and its a and b satisfy two equations called the normal equations: `(number of points)·a + (sum of n)·b = (sum of t)` and `(sum of n)·a + (sum of n²)·b = (sum of n·t)`. Take these two equations as given here. Solve them, and compare the result with the line through the first two points.

*Solution.*

1. Number of points: 3.
2. Sum of n: `2 + 5 + 4 = 11`.
3. Sum of t: `7 + 13 + 12 = 32`.
4. Sum of n²: `4 + 25 + 16 = 45`.
5. Sum of n·t: `2·7 + 5·13 + 4·12 = 14 + 65 + 48 = 127`.
6. The system: `3a + 11b = 32`, `11a + 45b = 127`.
7. To avoid confusing coefficient labels with the unknowns a and b, use `A = 3`, `B = 11`, `R = 32`, `C = 11`, `E = 45`, `S = 127`. The system is `Aa + Bb = R`, `Ca + Eb = S`. Its determinant is `D = AE - BC = 3·45 - 11·11 = 135 - 121 = 14`. Not zero: one solution.
8. `a = (RE - BS)/D = (32·45 - 11·127)/14 = (1440 - 1397)/14 = 43/14`.
9. `b = (AS - CR)/D = (3·127 - 11·32)/14 = (381 - 352)/14 = 29/14`.
10. Check the first equation: `3·43/14 + 11·29/14 = (129 + 319)/14 = 448/14 = 32`. True.
11. Check the second: `11·43/14 + 45·29/14 = (473 + 1305)/14 = 1778/14 = 127`. True.

<!-- run:012-17 -->
```python
from fractions import Fraction

ns = [2, 5, 4]
ts = [7, 13, 12]
count = len(ns)
sum_n = sum(ns)
sum_t = sum(ts)
sum_nn = sum([n * n for n in ns])
sum_nt = sum([n * t for n, t in zip(ns, ts)])
print("normal equations:", count, "a +", sum_n, "b =", sum_t, " and ", sum_n, "a +", sum_nn, "b =", sum_nt)

D = count * sum_nn - sum_n * sum_n
a = Fraction(sum_t * sum_nn - sum_n * sum_nt, D)
b = Fraction(count * sum_nt - sum_n * sum_t, D)
print("D =", D, "| a =", a, "| b =", b)
pair_squares = []
for i in range(count):
    for j in range(i + 1, count):
        pair_squares.append((ns[i] - ns[j]) ** 2)
print("pairwise squared differences:", pair_squares, "| sum:", sum(pair_squares))

for name, a_line, b_line in [("least squares", a, b), ("through the first two points", Fraction(3), Fraction(2))]:
    residuals = [t - (a_line + b_line * n) for n, t in zip(ns, ts)]
    squares = sum([res * res for res in residuals])
    print(name + ": residuals", [str(res) for res in residuals], "| sum of squares", squares)

import numpy as np
print("NumPy:", np.linalg.solve(np.array([[3.0, 11.0], [11.0, 45.0]]), np.array([32.0, 127.0])))
```
<!-- out:012-17 -->
```text
normal equations: 3 a + 11 b = 32  and  11 a + 45 b = 127
D = 14 | a = 43/14 | b = 29/14
pairwise squared differences: [9, 4, 1] | sum: 14
least squares: residuals ['-3/14', '-3/7', '9/14'] | sum of squares 9/14
through the first two points: residuals ['0', '0', '1'] | sum of squares 1
NumPy: [3.07142857 2.07142857]
```

New pieces of Python: `sum(list)` adds the entries of a list (lesson 010). `[n * n for n in ns]` is a **list comprehension**: it builds a new list by evaluating `n * n` for each `n` in `ns`. `zip(ns, ts)` pairs the entries of two lists position by position, so `for n, t in zip(ns, ts)` walks through `(2, 7)`, `(5, 13)`, `(4, 12)`. The nested loops take positions i and j with `i < j`, so each pair of distinct positions is visited once. `pair_squares` holds their squared input differences; the printed sum supplies a second way to check D, proved below.

The program prints the normal equations of step 6, then `D = 14`, `a = 43/14`, `b = 29/14`. The line through the first two points has residuals 0, 0 and 1, with sum of squares 1. The least-squares line has residuals −3/14, −3/7 and 9/14, with sum of squares 9/14, which is smaller than 1. It passes through none of the three points and is closer to all of them together, by this criterion. NumPy's `np.linalg.solve` returns the same a and b as floats (about 3.0714 and 2.0714). The connection to this lesson: fitting a line to one or more points by least squares gives two normal equations in a and b. Their determinant is zero exactly when all the n values are the same. Then the fitted parameter pair is not unique, as in the repeated-input example. (For three equal values n = 2: `D = 3·12 - 6·6 = 0`.)

**By hand, every step.** Why does the determinant detect equal inputs? First check the three counts above by a different route: `(2 - 5)² + (2 - 4)² + (5 - 4)² = 9 + 4 + 1 = 14`, the printed D. Each distinct pair of positions contributes once.

For the general argument, let m ≥ 1 be the number of observations. Write their real input counts as n₁, …, nₘ. Let S be their sum, Q the sum of their squares, and P the sum of `nᵢnⱼ` over all pairs with `i < j`. The subscripts label positions; `i < j` counts each pair once.

1. The normal-equation coefficient rows are `m, S` and `S, Q`, so `D = mQ - S²`. (The determinant rule.)
2. Expand S² by multiplying the sum by itself. Each square appears once and each product from distinct positions appears twice: `S² = Q + 2P`. (Distributivity.)
3. Substitute this into D: `D = mQ - (Q + 2P) = (m - 1)Q - 2P`. (Remove brackets and collect terms.)
4. Expand each squared difference: `(nᵢ - nⱼ)² = nᵢ² + nⱼ² - 2nᵢnⱼ`. (Lesson 011's square identity.)
5. Add over all pairs with `i < j`. Each input pairs with the other m − 1 inputs, so each square appears m − 1 times. The product terms add to −2P. Thus `Σ_{i<j}(nᵢ - nⱼ)² = (m - 1)Q - 2P = D`.
6. Each squared difference is nonnegative. Their sum is zero if and only if every difference is zero, which means every input count agrees. If at least two counts differ, their positive square makes D positive. With m = 1 there are no pairs, the empty sum is zero, and the single observation cannot determine a unique parameter pair.

**Say it aloud.** Read `D = Σ_{i<j}(nᵢ - nⱼ)²` as “D equals the sum, over i less than j, of n sub i minus n sub j, squared.” By meaning: “The determinant adds the squared gap between every pair of input counts.” The displayed run checks this identity for three inputs; the expansion proves it for every finite list with m ≥ 1.

**Problem 7 (hard, a proof).** (a) Prove: if `D = ad - bc = 0`, the system `ax + by = r`, `cx + dy = s` does not have exactly one solution. (b) A colleague proposes the rule "if D = 0 and both numerators `rd - bs` and `as - cr` are 0, there are infinitely many solutions." Give a counterexample, and say for which systems the rule is true. (c) For which real k does `kx + 2y = 4`, `2x + ky = k + 2` have one solution, none, infinitely many?

*Solution.* (a) To show: under `D = 0`, if there is a solution, there is a second one. Assume `(x₀, y₀)` is a solution, so `ax₀ + by₀ = r` and `cx₀ + dy₀ = s`.

1. Case 1: a and b are not both zero. Consider the pair `(x₀ + b, y₀ - a)`. It differs from `(x₀, y₀)` because b and a are not both zero.
2. First equation at the new pair: `a(x₀ + b) + b(y₀ - a) = ax₀ + ab + by₀ - ab`. (Distributive law.)
3. `ab - ab = 0`, leaving `ax₀ + by₀ = r`. The first equation holds.
4. Second equation at the new pair: `c(x₀ + b) + d(y₀ - a) = cx₀ + dy₀ + bc - ad`.
5. `cx₀ + dy₀ = s`, and `bc - ad = -D = 0`. (This is where `D = 0` is used.) So the value is s. The second equation holds.
6. So in case 1 there are at least two solutions.
7. Case 2: `a = b = 0`, and c and d are not both zero. Consider `(x₀ + d, y₀ - c)`, a different pair. The first equation reads `0 = r` at every pair, and it is true because `(x₀, y₀)` satisfies it. The second: `c(x₀ + d) + d(y₀ - c) = cx₀ + dy₀ + cd - dc = s`. Both hold.
8. Case 3: `a = b = c = d = 0`. Both equations read `0 = r` and `0 = s` at every pair; they hold at `(x₀, y₀)`, so they hold at every pair.
9. In every case a second solution exists. So the number of solutions is never exactly one: it is zero, or more than one.

In Case 1, the same calculation with `tb` and `ta` proves that `(x₀ + tb, y₀ - ta)` is a solution for every real t. Different t values give different pairs because `(b, -a) ≠ (0, 0)`. In Case 2, use `(x₀ + td, y₀ - tc)` instead: the second left side is `cx₀ + dy₀ + t(cd - dc) = s`, and `(d, -c) ≠ (0, 0)` gives distinct pairs. In Case 3, every pair is a solution. Thus each consistent case has infinitely many solutions.

(b) Counterexample: `0x + 0y = 1`, `0x + 0y = 1`. Here `D = 0`, `rd - bs = 1·0 - 0·1 = 0` and `as - cr = 0·1 - 0·1 = 0`, and no pair satisfies `0 = 1`. Under the rule's premise, it is true whenever at least one equation is a genuine line, and also when all six numbers are zero. It fails only when `a = b = c = d = 0` and at least one right side is nonzero. Swapping the equations only changes the signs of D and the two numerators, so their being zero is unchanged. If there is a genuine line, put it first. Proof for `a ≠ 0`: `D = 0` gives `d = bc/a`; `as - cr = 0` gives `s = cr/a`. So the second equation is `cx + (bc/a)y = cr/a`, which is `(c/a)` times the first equation. Every solution of the first equation therefore solves the second, and a genuine line has infinitely many points. For `a = 0` and `b ≠ 0`: `D = 0` gives `bc = 0`, so `c = 0`; `rd - bs = 0` gives `s = rd/b`; the second equation is `dy = rd/b`, which is `(d/b)` times the first equation `by = r`. Snippet 012-16 uses this rule after making sure the first equation is genuine.

(c)

1. `D = k·k - 2·2 = k² - 4 = (k - 2)(k + 2)`. (Difference of squares, lesson 011.)
2. `D = 0` exactly when `k = 2` or `k = -2`. (Zero-product property.)
3. For every other k there is one solution. `x = (rd - bs)/D = (4k - 2(k + 2))/(k² - 4) = (2k - 4)/(k² - 4) = 2(k - 2)/[(k - 2)(k + 2)] = 2/(k + 2)`. The cancellation is valid because `k ≠ 2` in this case.
4. `y = (as - cr)/D = (k(k + 2) - 2·4)/(k² - 4) = (k² + 2k - 8)/(k² - 4) = (k + 4)(k - 2)/[(k - 2)(k + 2)] = (k + 4)/(k + 2)`.
5. Check with `k = 0`: the system is `2y = 4`, `2x = 2`, so `(1, 2)`; the formulas give `2/2 = 1` and `4/2 = 2`. Agreed.
6. `k = 2`: the system is `2x + 2y = 4`, `2x + 2y = 4`. The same equation twice: infinitely many solutions, `(t, 2 - t)`.
7. `k = -2`: the system is `-2x + 2y = 4`, `2x - 2y = 0`. Adding the equations gives `0 = 4`: no solution.

The formulas of steps 3 and 4 have a value at `k = 2` (namely 1/2 and 3/2) although the derivation excluded it. That pair is one of the infinitely many solutions for `k = 2`, not "the" solution. This is lesson 011's warning about cancelled factors in a new setting.

## Notebook

The companion notebook is [pq012_simultaneous_equations.ipynb](../../../notebooks/prereq_steps/pq012_simultaneous_equations.ipynb) (source: `notebooks/prereq_steps/pq012_simultaneous_equations.py`). It follows this lesson in order: testing pairs, substitution, elimination on coefficient lists, the three outcomes, the determinant formulas, fitting `a + bn` to two observations, and the sensitivity experiment. Before each code cell it gives a "Say it aloud" line and a "Predict first" prompt; values marked `# <- edit me` are meant to be changed. It draws this lesson's five figures and adds a plot of any two lines you choose with their intersection, and a plot of how far the solution moves when one right side changes. It ends with five "Try it" exercises with worked answers.

## Sources

**Primary sources**

1. *College Algebra 2e*, Jay Abramson and contributing authors, OpenStax (Rice University). Section 7.1 "Systems of Linear Equations: Two Variables": <https://openstax.org/books/college-algebra-2e/pages/7-1-systems-of-linear-equations-two-variables>. Accessed 2026-12-08. Definition of a system and of its solution as an ordered pair satisfying each equation; consistent, inconsistent, independent and dependent systems; the substitution method and the addition (elimination) method. Used by the first four content sections. (That book calls a consistent system with one solution "independent"; this lesson, like its original text, uses "dependent" for the redundant case and "unique solution" for the other.)
2. The same book, section 7.8 "Solving Systems with Cramer's Rule": <https://openstax.org/books/college-algebra-2e/pages/7-8-solving-systems-with-cramers-rule>. Accessed 2026-12-08. The 2-by-2 determinant `ad - bc`; Cramer's Rule for two equations with the condition `D ≠ 0`; the statement that a zero determinant gives "no indication as to whether the system has no solution or an infinite number of solutions". Used by "Derive the two-variable determinant test" and for the name "Cramer's rule". The derivation and both proofs in this lesson (existence by substitution; "not exactly one solution" in practice problem 7) are written out here step by step and do not rely on the book.
3. Python 3.13 documentation, `fractions`: <https://docs.python.org/3.13/library/fractions.html>. Accessed 2026-12-08. `Fraction(numerator, denominator)` and the `ZeroDivisionError` for a zero denominator. Used by every snippet with `Fraction`. The `TypeError` message for float arguments in snippet 012-13 is the real output of Python 3.13 here.
4. Python 3.13 tutorial, "Data Structures": <https://docs.python.org/3.13/tutorial/datastructures.html>. Accessed 2026-12-08. Sets, `set()` for the empty set, `a & b`, list comprehensions, `zip`. Used by snippets 012-01 and 012-17.
5. Python 3.13 tutorial, "Errors and Exceptions": <https://docs.python.org/3.13/tutorial/errors.html>. Accessed 2026-12-08. `try` and `except`. Used by snippets 012-09, 012-13 and 012-14.
6. Python 3.13 tutorial, "Floating-Point Arithmetic: Issues and Limitations": <https://docs.python.org/3.13/tutorial/floatingpoint.html>. Accessed 2026-12-08. Decimal numbers such as 1.001 are stored as binary fractions. Used by snippet 012-12.
7. NumPy v2.5 manual, `numpy.linalg.solve`: <https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html>, and `numpy.linalg.det`: <https://numpy.org/doc/stable/reference/generated/numpy.linalg.det.html>. Accessed 2026-12-08. `solve` raises `LinAlgError` "If a is singular or not square"; `det` is "computed via LU factorization". Used by snippets 012-09 and 012-17.
8. SymPy, `sympy.solve` and `sympy.Eq`, as used in snippet 012-03; behaviour taken from the run with the installed SymPy 1.14.0 (the introductory tutorial page on solvers was not opened today; see Unverified).
9. This repository, opened and checked on 2026-12-08: `tutorial/00_math_foundations_2_linear_algebra.md` units 14 (anchor `elimination`), 19 (`determinant`) and 29 (`conditioning`); `tutorial/00_classical_ml_foundations.md` unit 3 (`least_squares`); `code/ml/ml1.py` line 28. Used by every "Why a researcher cares" block, by "Where this lives in real systems" and by practice problem 6.
10. Python 3.13 language reference, “Binary arithmetic operations”: <https://docs.python.org/3.13/reference/expressions.html#binary-arithmetic-operations>. Accessed 2026-12-08. “Division of integers yields a float”; custom numeric types can define division. Used with source 3 and the executed `Fraction` examples to explain exact division in snippet 012-06.
11. NumPy v2.5 manual, `numpy.array`: <https://numpy.org/doc/stable/reference/generated/numpy.array.html>. Accessed 2026-12-08. “Create an array”; the return type is `ndarray`. Used to distinguish the nested Python list passed to `np.array` from the array it creates in snippet 012-09.

Every number and every output in the step-by-step layer comes from the snippets in this file or the exact checks recorded with its reviews, run on 2026-12-08 with Python 3.13, NumPy 2.5.4 and SymPy 1.14.0.

**Secondary sources to expand with**

- Gilbert Strang, MIT OpenCourseWare 18.06 *Linear Algebra* (Spring 2010), "Lecture 2: Elimination with matrices": <https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-2-elimination-with-matrices/> (opened 2026-12-08). The same elimination for three unknowns, written with matrices; watch it after lesson 024.
- *College Algebra 2e* (source 1 above), chapter 7 in full: systems in three variables, and many exercises with answers.
- This course, later: lesson 024 (elimination for any size), lesson 026 (determinants), lesson 027 (least squares, where the normal equations of practice problem 6 are derived) and lesson 029 (conditioning, the measure of sensitivity that this lesson only illustrates).

**Unverified**

- The online SymPy documentation for `solve` and `Eq` was not opened today. The lesson states only what the run shows: `sympy.solve` returned `{x: 2, y: -1}`.
- The `set.add` method is described from its behaviour in snippet 012-01; the reference page that documents it (Python "Built-in Types") was too long to read to that entry.
- The normal equations in practice problem 6 are quoted as given. They agree with the form `XᵀXw = Xᵀy` in the main tutorial's Classical ML unit 3 (checked: for its data the table is `[[3, 3], [3, 5]]`, which is "number of points, sum of x; sum of x, sum of x squared"), and the practice problem checks numerically that the resulting line has a smaller sum of squares than one other line. The derivation is not given in this lesson.

[Previous lesson](011_polynomials_factoring_and_domains.md) · [Next lesson](013_quadratics_and_completing_the_square.md) · [Course map](../../COURSE_MAP.md)
