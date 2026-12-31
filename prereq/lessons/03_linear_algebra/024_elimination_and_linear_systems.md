# 024 Elimination linear systems and inverses

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows the section down: how to say each formula aloud, how to think about it, the arithmetic by hand with no step skipped, the same calculation in Python line by line, and a picture. Every row operation of every elimination is written out, one operation per step, with the whole matrix after it. Run every snippet yourself; each one is a complete program that prints the output shown under it.

The Python here uses `fractions.Fraction` for exact arithmetic (lesson 004 introduced it), plain lists of rows, and `for` loops, so that every operation is visible. NumPy, the array library introduced in the step-by-step layer of lesson 023, appears only where the lesson talks about floating-point numbers and library solvers.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means (comprehensions, `try`/`except`, `lambda`, `Fraction`).

## Prerequisites

Complete lesson 023 and revisit lesson 012. You need matrix-vector multiplication, identity matrices, exact fractions, and equivalent systems. This lesson extends reversible elimination to several unknowns. Lesson 025 develops spaces of solutions and dependencies.

## Learning goals

Translate equations into Ax=b and an augmented matrix. Use row operations that preserve every solution. Recognize pivots, free variables, contradictions, and unique solutions. Derive a small inverse by elimination, explain singularity, and check a candidate in the original equations. Separate exact solvability from floating-point sensitivity.

## A system is one vector equation

With m equations and n unknowns, collect coefficients into an m-by-n matrix A, unknowns into x∈ℝ^n, and right-hand sides into b∈ℝ^m. Then Ax=b says that every output component equals the corresponding requirement. For example:

```text
x+y+z = 6
2x+3y+z = 11
x−y+2z = 5.
```

The coefficient rows are `(1,1,1)`, `(2,3,1)`, and `(1,−1,2)`; the unknown vector is `(x,y,z)` and b=(6,11,5). Preserve these orders. A solution must satisfy every equation.

An **augmented matrix** places the right-hand side beside the coefficient matrix:

```text
[A | b] = [1  1  1 |  6]
          [2  3  1 | 11]
          [1 −1  2 |  5].
```

The separator marks the right-hand side, not another unknown's coefficients. Augmented notation removes variable symbols while preserving their coefficients. Read each row as an equation when needed.

### Step by step: from equations to Ax = b and the augmented matrix

This section changes notation three times without changing the problem: a list of equations, then one matrix equation Ax = b, then an augmented matrix. We make each change slowly and check that nothing was lost.

**Say it aloud.** `Ax=b` has two readings.

- Symbol by symbol: "A x equals b."
- By meaning: "the matrix A sends the unknown vector x to the required vector b", or as a question, "which input x does A send to b?"

Say what is known and what is unknown every time: A and b are given; x is to be found. `[A | b]` is read "the augmented matrix A bar b", or "A augmented with b". Do not read the bar as division, and do not read the last column as one more unknown.

**How to think about it.**

1. *What kind of object is each thing?* A is an m-by-n matrix of known coefficients: m equations, n unknowns. x is a vector of n unknown numbers. b is a vector of m known numbers. Ax = b is a statement that may be true for some x and false for others.
2. *What is a solution?* A particular vector x that makes **every** row true at once. Satisfying two equations out of three does not count.
3. *What is the solution set?* The collection of all solutions. It can have one member, none, or infinitely many. The whole lesson is about finding this set.
4. *What must I keep fixed while rewriting?* The order of the unknowns (the columns) and the pairing of each equation with its right-hand side (the rows).
5. *What is the smallest example?* One equation, one unknown: `2x = 6`. Here A is the 1-by-1 matrix [2], b is (6), and the solution is x = 3.
6. *What is it not saying?* Ax = b does not say a solution exists. Writing a system in matrix form is bookkeeping; it solves nothing yet.

**By hand, every step.** Turn the lesson's system into A, x, b and the augmented matrix.

```text
x + y + z = 6
2x + 3y + z = 11
x − y + 2z = 5
```

1. Fix the order of the unknowns: x first, y second, z third. This order names the columns.
2. Write every coefficient, including the hidden ones. "x" means 1x. "−y" means (−1)y. A missing unknown would have coefficient 0. Equation 1: 1x + 1y + 1z. Equation 2: 2x + 3y + 1z. Equation 3: 1x + (−1)y + 2z.
3. Row i of A holds the coefficients of equation i, in the fixed order: row 1 is (1, 1, 1), row 2 is (2, 3, 1), row 3 is (1, −1, 2).
4. b holds the right-hand sides in the same order of equations: b = (6, 11, 5).
5. Check that Ax reproduces the left-hand sides (lesson 023, matrix times vector by rows): row 1 dotted with (x, y, z) is 1x + 1y + 1z; row 2 gives 2x + 3y + 1z; row 3 gives 1x − 1y + 2z. These are the three left-hand sides, so Ax = b is the same three equations.
6. The augmented matrix puts b as one extra column, after a bar:

```text
[1  1  1 |  6]
[2  3  1 | 11]
[1 −1  2 |  5]
```

7. Read a row back as an equation to confirm nothing changed: row 3 is `[1 −1 2 | 5]`, which says 1x + (−1)y + 2z = 5.

Now test two candidates in the original equations.

8. Candidate (1, 2, 3). Equation 1: 1 + 2 + 3 = 6. True. Equation 2: 2·1 + 3·2 + 3 = 2 + 6 + 3 = 11. True. Equation 3: 1 − 2 + 2·3 = 1 − 2 + 6 = 5. True. All three hold: (1, 2, 3) is a solution.
9. Candidate (3, 1, 2). Equation 1: 3 + 1 + 2 = 6. True. Equation 2: 2·3 + 3·1 + 2 = 6 + 3 + 2 = 11. True. Equation 3: 3 − 1 + 2·2 = 3 − 1 + 4 = 6, and 6 ≠ 5. False. Two equations hold and one fails: (3, 1, 2) is not a solution.
10. Check candidate (1, 2, 3) by a different route, the column view of lesson 023: 1·(1, 2, 1) + 2·(1, 3, −1) + 3·(1, 1, 2) = (1, 2, 1) + (2, 6, −2) + (3, 3, 6) = (6, 11, 5) = b. The column view asks a second question about the same system: "which amounts of the three columns add up to b?"

**In Python, line by line.**

<!-- run:024-01 -->
```python
A = [[1, 1, 1],
     [2, 3, 1],
     [1, -1, 2]]
b = [6, 11, 5]


def apply(A, x):
    """Matrix times vector, by rows."""
    return [sum(A[i][j] * x[j] for j in range(len(x))) for i in range(len(A))]


for candidate in ([1, 2, 3], [3, 1, 2]):
    out = apply(A, candidate)
    checks = [out[i] == b[i] for i in range(len(b))]
    print("candidate", candidate, " A x =", out, " equation by equation:", checks, " solution?", all(checks))

augmented = [A[i] + [b[i]] for i in range(len(A))]
print("augmented matrix:")
for row in augmented:
    print("  ", row[:-1], "|", row[-1])
print("row 3 read as an equation:", f"{augmented[2][0]}x + ({augmented[2][1]})y + {augmented[2][2]}z = {augmented[2][3]}")

columns = [[A[i][j] for i in range(3)] for j in range(3)]
x = [1, 2, 3]
combination = [sum(x[j] * columns[j][i] for j in range(3)) for i in range(3)]
print("column view: 1*", columns[0], "+ 2*", columns[1], "+ 3*", columns[2], "=", combination)
```

<!-- out:024-01 -->
```text
candidate [1, 2, 3]  A x = [6, 11, 5]  equation by equation: [True, True, True]  solution? True
candidate [3, 1, 2]  A x = [6, 11, 6]  equation by equation: [True, True, False]  solution? False
augmented matrix:
   [1, 1, 1] | 6
   [2, 3, 1] | 11
   [1, -1, 2] | 5
row 3 read as an equation: 1x + (-1)y + 2z = 5
column view: 1* [1, 2, 1] + 2* [1, 3, -1] + 3* [1, 1, 2] = [6, 11, 5]
```

- `A` is a list of three rows; `b` is a list of three numbers. The position of a row in `A` and the position of its right-hand side in `b` are the same; that pairing is the system.
- `apply(A, x)` returns the list of dot products of each row with `x`. It is the function `T` of lesson 023's layer under a new name.
- `for candidate in ([1, 2, 3], [3, 1, 2]):` runs the block twice, once for each candidate.
- `checks = [out[i] == b[i] for i in range(len(b))]` compares each output with its required value. `==` asks "are these equal?" and gives `True` or `False`. `checks` is a list of three truth values.
- `all(checks)` is `True` only when every item is `True`. For `[3, 1, 2]` the list is `[True, True, False]`, so `all` gives `False`: two equations out of three is not a solution.
- `augmented = [A[i] + [b[i]] for i in range(len(A))]` builds each augmented row by joining the coefficient row and a one-item list holding its right-hand side. For lists, `+` joins end to end; here that is what we want.
- `row[:-1]` is the row without its last item (the coefficients); `row[-1]` is the last item (the right-hand side). A negative index counts from the end.
- The last four lines compute the column view. `columns = [[A[i][j] for i in range(3)] for j in range(3)]` collects the columns of A: the outer comprehension runs over the column index `j`, and for each `j` the inner one takes entry `j` of every row, so `columns[0]` is `[1, 2, 1]` (lesson 023 built the transpose the same way). `x = [1, 2, 3]` holds the weights. `combination` adds, position by position, `x[j]` times column `j`. The `print` line shows `[6, 11, 5]`, which is `b`.

**Common mistake.** Dropping a zero coefficient or changing the order of the unknowns between equations. Take the system `x + z = 4`, `y − z = 1`, `x + y = 5`. The first equation has no y, the second no x, the third no z.

<!-- run:024-02 -->
```python
def apply(A, x):
    return [sum(A[i][j] * x[j] for j in range(len(x))) for i in range(len(A))]


b = [4, 1, 5]
x = [3, 2, 1]            # x = 3, y = 2, z = 1 solves all three equations

squeezed = [[1, 1],      # the gaps closed up: wrong, the columns no longer mean x, y, z
            [1, -1],
            [1, 1]]
print("rows have", [len(row) for row in squeezed], "entries; there are 3 unknowns")

correct = [[1, 0, 1],    # x + 0y + z
           [0, 1, -1],   # 0x + y - z
           [1, 1, 0]]    # x + y + 0z
print("with the zeros written in:  A x =", apply(correct, x), " equals b?", apply(correct, x) == b)

shuffled = [[1, 0, 1],
            [1, 0, -1],  # second row typed in the order y, x, z
            [1, 1, 0]]
print("one row in another order:   A x =", apply(shuffled, x), " equals b?", apply(shuffled, x) == b)
```

<!-- out:024-02 -->
```text
rows have [2, 2, 2] entries; there are 3 unknowns
with the zeros written in:  A x = [4, 1, 5]  equals b? True
one row in another order:   A x = [4, 2, 5]  equals b? False
```

Closing up the gaps gives rows with two entries for three unknowns: the table is no longer the right shape, and its columns no longer have a meaning. Writing the zeros in gives a 3-by-3 matrix, and the known solution (3, 2, 1) reproduces b. Typing one row with its unknowns in another order produces no error at all: the matrix has the right shape, and the true solution now fails the check (the output is `[4, 2, 5]`, not `[4, 1, 5]`). Notice the mistake by reading each row of the matrix back as an equation, as in step 7. The repair is the habit of step 2: fix the order of the unknowns once, and write a coefficient for every unknown in every equation, 0 included.

**Why a researcher cares.** "Find the input that produces this output" is the general shape of fitting a model, and when the model is a matrix map the problem is Ax = b. One example is **least squares**: choose weights to minimize the sum of squared prediction errors. For each example, subtract the predicted output from the observed output, square that difference, then add the squares. "Best weights" means weights that make this sum as small as possible. For a linear model those weights w satisfy `XᵀXw = Xᵀy`. Here X is the **design matrix**: one row for each data example and one column for each input feature; y holds the observed outputs; and `Xᵀ`, read "X transpose", is X with its rows and columns exchanged (lesson 023, section "Transpose exchanges input and output addresses"). [Classical machine learning foundations](../../../tutorial/00_classical_ml_foundations.md), section 3, states it, and Problem 6 at the end of this lesson solves one by elimination. [Math 2, linear algebra](../../../tutorial/00_math_foundations_2_linear_algebra.md), unit 14 "Elimination and systems", treats the same notation. The bookkeeping in this section (which column is which unknown, which row is which equation) is the part that goes wrong in real code: a design matrix whose columns were reordered after the weights were fitted gives confident, wrong predictions and no error message.

## Three row operations preserve the solution set

The permitted **elementary row operations** are:

1. Swap two rows.
2. Multiply one entire row by a nonzero scalar.
3. Replace one row by itself plus a scalar multiple of another row that remains available.

“Entire row” includes the right-hand side. Each operation has an inverse: swap back, multiply by the reciprocal, or subtract the same multiple. Reversibility proves that the old and new solution sets coincide.

Multiplying a row by zero erases its equation. Replacing two rows by their sum while discarding both also loses information. Column operations change the coefficients attached to variables and require explicitly tracking a change of variables.

Read `R₂←R₂−2R₁` as “replace row two by row two minus twice row one.” The arrow changes the representation; it does not assert equality of the old and new rows.

### Step by step: the three row operations and why each one is safe

The section names three operations and claims that none of them changes the solution set. The claim is the foundation of everything after it, so we prove it for each operation, and we show what goes wrong for an operation that is not on the list.

**Say it aloud.**

- `R₁↔R₂` reads "swap row one and row two."
- `R₂←3R₂` reads "replace row two by three times row two."
- `R₂←R₂−2R₁` reads "replace row two by row two minus two times row one."

The arrow `←` is read "is replaced by" or "becomes". It is an instruction, like the `=` of a Python assignment. Do not read it as "equals": after `R₂←R₂−2R₁` the new row two is not equal to the old row two.

Two systems are **equivalent** when they have the same solution set. So the claim of this section, said aloud, is: "each elementary row operation turns a system into an equivalent system."

**How to think about it.**

1. *What kind of object is a row operation?* A rule that turns one augmented matrix into another. It acts on whole rows, the right-hand side included, because a row is an equation and both sides of an equation must be treated alike.
2. *What must it preserve?* The solution set: every solution of the old system must solve the new one, and every solution of the new system must solve the old one. Both directions are needed.
3. *What is the test for safety?* Reversibility. If the operation can be undone by another allowed operation, then no information was lost in either direction.
4. *What would break it?* Multiplying a row by zero has no inverse row operation, so it cannot guarantee equivalence. The other equations might already imply the erased equation; otherwise its constraint is lost. Using a row that is no longer there also breaks the argument.
5. *What is the smallest example?* One equation, `2x = 6`. Multiply by 1/2: `x = 3`. Same solution. Multiply by 0: `0 = 0`, which every x satisfies. The solution set grew from one number to all numbers.
6. *What is it not saying?* It does not say the rows stay the same, or that the matrix A stays the same. Everything about the system's appearance may change. Only its solution set is fixed.

**By hand, every step.** Use a small system so that each operation fits on one line:

```text
x + 2y = 4          [1  2 | 4]     (R₁)
3x + y = 7          [3  1 | 7]     (R₂)
```

Its solution is (2, 1): 2 + 2·1 = 4 and 3·2 + 1 = 7.

*Operation 1, the swap* `R₁↔R₂`.

1. Exchange the two rows: `[3 1 | 7]` on top, `[1 2 | 4]` below.
2. The system is the same two equations written in the other order. A vector satisfies "equation one and equation two" exactly when it satisfies "equation two and equation one".
3. Inverse: swap again. The original matrix returns.

*Operation 2, scaling* `R₁←2R₁`.

4. Multiply every entry of row 1 by 2, the right-hand side included: 2·1 = 2, 2·2 = 4, 2·4 = 8. New row 1: `[2 4 | 8]`, the equation 2x + 4y = 8.
5. Old solutions solve the new equation: if x + 2y = 4, multiply both sides by 2 to get 2x + 4y = 8.
6. New solutions solve the old equation: if 2x + 4y = 8, multiply both sides by 1/2 to get x + 2y = 4. This step needs the scale factor to have a reciprocal, which is why zero is forbidden.
7. Inverse: `R₁←(1/2)R₁`. Check: (1/2)·2 = 1, (1/2)·4 = 2, (1/2)·8 = 4. The original row returns.

*Operation 3, replacement* `R₂←R₂−3R₁`.

8. Compute 3R₁ entry by entry: 3·1 = 3, 3·2 = 6, 3·4 = 12. So 3R₁ = `[3 6 | 12]`.
9. Subtract from R₂ entry by entry: 3 − 3 = 0, 1 − 6 = −5, 7 − 12 = −5. New row 2: `[0 −5 | −5]`, the equation −5y = −5.
10. Row 1 is unchanged. The new system is `x + 2y = 4`, `−5y = −5`.
11. Check that (2, 1) still solves it: 2 + 2 = 4 and −5·1 = −5.
12. Inverse: `R₂←R₂+3R₁`. Check: 0 + 3 = 3, −5 + 6 = 1, −5 + 12 = 7. The original row 2, `[3 1 | 7]`, returns. The inverse works because R₁ is still there, unchanged. That is the meaning of the lesson's phrase "another row that remains available".

Now the proof that replacement preserves the solution set, with general symbols. Write equation 1 as `a·x = p` and equation 2 as `c·x = q`, where a and c are the coefficient rows, `a·x` is a dot product, and p, q are the right-hand sides. The operation `R₂←R₂+kR₁` replaces equation 2 by `(c + ka)·x = q + kp`. *Assumed:* k is any real number. *To show:* the old pair and the new pair have the same solutions.

1. Suppose x solves the old pair: `a·x = p` and `c·x = q`.
2. Then `(c + ka)·x = c·x + k(a·x)` — the dot product distributes over addition and scalar multiples (lesson 022).
3. `= q + kp` — substitute the two old equations. So x solves the new second equation. It also solves the first, which did not change.
4. Conversely, suppose x solves the new pair: `a·x = p` and `(c + ka)·x = q + kp`.
5. Then `c·x = (c + ka)·x − k(a·x)` — the same distributive rule, rearranged.
6. `= (q + kp) − kp = q` — substitute the two new equations. So x solves the old second equation, and the first is unchanged.
7. Each solution of one pair is a solution of the other: the two solution sets are equal.

Where was "the other row remains available" used? In steps 3 and 6, each of which needs the equation `a·x = p`. If row 1 had been discarded, step 6 could not recover `c·x = q`.

**Picture.**

![Four panels, each with two lines in the x–y plane and a black star at (2, 1). Panel 1: the lines x + 2y = 4 and 3x + y = 7. Panel 2: x + 2y = 4 and the horizontal line −5y = −5. Panel 3: the same picture with the second line written y = 1. Panel 4: the vertical line x = 2 and the horizontal line y = 1.](../../figures/024_row_picture.png)

**Moving picture.** [Row operations keep the solution](../../viz/pages/024_row_operations_keep_the_solution.html) Watch the lines x + 2y = 4 and 3x + y = 7 change while their common point (2, 1) stays fixed. Then compare the singular matrix with rows (1, 2) and (2, 4), using right hand sides (3, 7) and (3, 6). Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, an operation selector, an operation-progress slider, a choice of singular right hand side, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute R₂ − 3R₁ for the two-equation example by hand, including the entry after the bar.

A linear equation `ax + by = c` describes a line when at least one of a and b is nonzero, as in every panel here. If both coefficients are zero, it says `0 = c`: every point in the plane satisfies it when c = 0, and no point does when c ≠ 0. Look first at the black star, the point (2, 1), in the first panel: it is where the solid line (row 1) and the dashed line (row 2) cross, so it satisfies both equations. Now go panel by panel. After `R₂←R₂−3R₁` the dashed line has turned to become horizontal, and it still passes through the star. After `R₂←(−1/5)R₂` nothing moves: scaling an equation gives the same line with a new label. After `R₁←R₁−2R₂` the solid line has turned to become vertical. Conclude: these row operations preserve the crossing point; at the end the lines are `x = 2` and `y = 1`, which state the solution.

**In Python, line by line.** The three operations as functions that build a new matrix and leave the old one alone.

<!-- run:024-03 -->
```python
from fractions import Fraction


def show(label, M):
    print(label)
    for row in M:
        print("   [" + " ".join(f"{str(v):>4}" for v in row[:-1]) + " |" + f"{str(row[-1]):>4} ]")


def swap(M, i, j):
    """R_i <-> R_j (rows counted from zero)."""
    new = [row[:] for row in M]
    new[i], new[j] = new[j], new[i]
    return new


def scale(M, i, c):
    """R_i <- c R_i, with c not zero."""
    if c == 0:
        raise ValueError("a row may not be multiplied by zero")
    new = [row[:] for row in M]
    new[i] = [c * v for v in M[i]]
    return new


def replace(M, i, c, j):
    """R_i <- R_i + c R_j, with j different from i."""
    new = [row[:] for row in M]
    new[i] = [M[i][k] + c * M[j][k] for k in range(len(M[i]))]
    return new


def solves(M, x):
    return all(sum(row[k] * x[k] for k in range(len(x))) == row[-1] for row in M)


M = [[Fraction(v) for v in row] for row in ((1, 2, 4), (3, 1, 7))]
x = [2, 1]
show("start", M)

S = swap(M, 0, 1)
show("after R1 <-> R2", S)
print("   (2, 1) still a solution:", solves(S, x), "  undone by swapping again:", swap(S, 0, 1) == M)

C = scale(M, 0, 2)
show("after R1 <- 2 R1", C)
print("   (2, 1) still a solution:", solves(C, x), "  undone by R1 <- (1/2) R1:", scale(C, 0, Fraction(1, 2)) == M)

P = replace(M, 1, -3, 0)
show("after R2 <- R2 - 3 R1", P)
print("   (2, 1) still a solution:", solves(P, x), "  undone by R2 <- R2 + 3 R1:", replace(P, 1, 3, 0) == M)

try:
    scale(M, 1, 0)
except ValueError as e:
    print("scale by zero ->", type(e).__name__ + ":", e)
```

<!-- out:024-03 -->
```text
start
   [   1    2 |   4 ]
   [   3    1 |   7 ]
after R1 <-> R2
   [   3    1 |   7 ]
   [   1    2 |   4 ]
   (2, 1) still a solution: True   undone by swapping again: True
after R1 <- 2 R1
   [   2    4 |   8 ]
   [   3    1 |   7 ]
   (2, 1) still a solution: True   undone by R1 <- (1/2) R1: True
after R2 <- R2 - 3 R1
   [   1    2 |   4 ]
   [   0   -5 |  -5 ]
   (2, 1) still a solution: True   undone by R2 <- R2 + 3 R1: True
scale by zero -> ValueError: a row may not be multiplied by zero
```

- `from fractions import Fraction` loads Python's exact fractions. `Fraction(1, 2)` is one half, stored exactly; arithmetic with `Fraction` values never rounds.
- `show(label, M)` prints a matrix with a bar before the last column. `f"{str(v):>4}"` turns a value into text and pads it on the left to four characters, so the columns line up.
- In each operation, `new = [row[:] for row in M]` makes a copy of the matrix: `row[:]` is a copy of one row. The function changes the copy and returns it. `M` itself is never changed, which lets us compare "before" and "after".
- `new[i], new[j] = new[j], new[i]` exchanges two rows in one statement. Python evaluates the right side first, then assigns both.
- `scale` refuses zero: `raise ValueError(...)` stops the function and reports the reason. The rule of the mathematics is written into the code.
- `replace(M, i, c, j)` computes, for each position `k` along the row, `M[i][k] + c * M[j][k]`. Subtracting 3 times row 1 is `c = -3`.
- `solves(M, x)` checks every row: the dot product of the coefficients with `x` must equal the last entry.
- `M = [[Fraction(v) for v in row] for row in (...)]` converts each whole number to a `Fraction`.
- After each operation the snippet prints two facts: (2, 1) is still a solution, and the stated inverse operation returns the starting matrix exactly. `True` six times.
- The last block calls `scale(M, 1, 0)` and prints the refusal. `try:` runs the indented line under it; if that line raises a `ValueError`, Python does not stop the program but jumps to `except ValueError as e:`, and `e` holds the error. `type(e).__name__` is the error's name, `ValueError`, and printing `e` gives its message. Say: "try this; if a value error happens, call it e and print its name and message." Every later snippet that shows an error uses this pattern; page 000, section "Errors: tracebacks, `try`, and `assert`", explains it in full.

**Common mistake.** Three moves that look like permitted row operations but are not. Each changes the solution set in this example. The snippet counts, on a grid of whole-number points, how many points satisfy the system before and after each move.

<!-- run:024-04 -->
```python
def solutions_on_grid(M):
    """All (x, y) with whole-number coordinates from -5 to 5 that satisfy every row a x + b y = c."""
    return [(x, y) for x in range(-5, 6) for y in range(-5, 6)
            if all(a * x + b * y == c for a, b, c in M)]


start = [(1, 2, 4), (3, 1, 7)]
print("start:", solutions_on_grid(start))

times_zero = [(1, 2, 4), (0, 0, 0)]              # R2 <- 0 R2
print("row 2 multiplied by zero:", len(solutions_on_grid(times_zero)), "grid points, among them",
      solutions_on_grid(times_zero)[:3])

left_only = [(1, 2, 4), (3 - 3 * 1, 1 - 3 * 2, 7)]   # R2 <- R2 - 3 R1 on the coefficients, right side forgotten
print("right-hand side forgotten:", solutions_on_grid(left_only), " row 2 is now", left_only[1])

both_replaced = [(1 + 3, 2 + 1, 4 + 7), (1 + 3, 2 + 1, 4 + 7)]   # both rows replaced by their sum
print("both rows replaced by R1 + R2:", len(solutions_on_grid(both_replaced)), "grid points, among them",
      solutions_on_grid(both_replaced)[:3])
```

<!-- out:024-04 -->
```text
start: [(2, 1)]
row 2 multiplied by zero: 5 grid points, among them [(-4, 4), (-2, 3), (0, 2)]
right-hand side forgotten: []  row 2 is now (0, -5, 7)
both rows replaced by R1 + R2: 3 grid points, among them [(-1, 5), (2, 1), (5, -3)]
```

The starting system has one solution on the grid, (2, 1). After multiplying row 2 by zero, the second equation is 0 = 0 and only the first equation constrains anything: five grid points now qualify. After a replacement applied to the coefficients only, the second row reads −5y = 7, which no whole-number point satisfies; the true solution has been lost. (The correct right-hand side is 7 − 12 = −5.) After replacing both rows by their sum, the system has one equation written twice, 4x + 3y = 11, and three grid points satisfy it. Substituting a candidate into every **original** equation checks that candidate, not equality of the old and new solution sets. The known solution (2, 1) still passes after row 2 is erased, so checking it alone misses the error. The new candidate (−4, 4) exposes it: −4 + 2·4 = 4, but 3·(−4) + 4 = −8 ≠ 7. To prove equivalence, justify reversible row operations or prove both implications for every vector. The repair for each: never scale by zero; apply every operation to the entire row, the entry after the bar included; change one row at a time and keep the row you used.

**Why a researcher cares.** "Transform the problem into an equivalent, easier one" is the method of this lesson and of most of numerical computing, and the discipline is always the same: every transformation must be reversible, or you must know exactly what it loses. The library routine behind `numpy.linalg.solve` performs these row operations in floating point: it calls LAPACK's `gesv` (source 2), whose documentation says it uses "LU decomposition with partial pivoting and row interchanges" (source 3), that is, replacements and swaps, recorded for reuse. The repository's own unit on the topic is the `elimination` program in [`code/math/math2.py`](../../../code/math/math2.py) (line 83 onward), which performs this lesson's three replacements with NumPy rows. A preprocessing step that drops information can erase a needed constraint, as zeroing row 2 did here. That can leave more solutions than the original data allowed. Check what the remaining constraints still determine.

## Eliminate one column at a time

Apply `R₂←R₂−2R₁` and `R₃←R₃−R₁` to the example:

```text
[1  1  1 |  6]
[0  1 −1 | −1]
[0 −2  1 | −1].
```

Now `R₃←R₃+2R₂` gives:

```text
[1 1  1 |  6]
[0 1 −1 | −1]
[0 0 −1 | −3].
```

The last equation is −z=−3, so z=3. The second gives y−3=−1, hence y=2. The first gives x+2+3=6, hence x=1. This is **back substitution**: solve the last remaining unknown first, then substitute upward. Original checks give six, eleven, and five as required.

This process is **Gaussian elimination**. At each stage choose a nonzero entry in the next available coefficient column, swapping rows if necessary, and use its row to eliminate entries below it. If the column has no available nonzero entry, move to the next column. Never divide by an entry before checking that it is nonzero.

For `0x+y=2`, `x+y=3`, swapping rows reveals a leading coefficient for x. The initial zero does not imply that the system is unsolvable. A zero encountered at a particular position is an instruction to inspect the remaining rows, not a conclusion about the whole matrix.

### Step by step: Gaussian elimination and back substitution, one operation at a time

The section solves the 3-by-3 system in three row operations and three substitutions, then states the general procedure and the role of a row swap. We write every entry of every operation.

**Say it aloud.** "Gaussian elimination" means: "use row replacements, and swaps when needed, to produce zeros below a chosen nonzero entry in each column, working from the left column to the right." "Back substitution" means: "solve the last equation for its one unknown, then move up, putting known values into each earlier equation." The entry chosen in each column is called the **pivot**, and the number by which the pivot row is multiplied before subtracting is called the **multiplier**.

**How to think about it.** At each stage ask these questions, in this order.

1. *Which column am I working on?* The leftmost column that still needs zeros below a pivot.
2. *Which entry is the pivot?* The entry of that column in the first row not yet used as a pivot row. It must be nonzero.
3. *If that entry is zero, what then?* Look below it in the same column for a nonzero entry and swap that row up. If the column has no nonzero entry there, move one column to the right.
4. *What is the multiplier for each row below?* multiplier = (entry to remove) ÷ (pivot). Then the operation is: row ← row − multiplier × pivot row.
5. *Did I apply the operation to the whole row?* All coefficients and the right-hand side.
6. *What should I see afterwards?* A zero where the entry was, and the earlier zeros still in place.

Why earlier zeros stay in place: when the pivot is in column 2, the pivot row already has a zero in column 1. Subtracting a multiple of it from a row below changes that row's column 1 by a multiple of zero, which is no change.

**By hand, every step.** Start:

```text
[1  1  1 |  6]   R₁
[2  3  1 | 11]   R₂
[1 −1  2 |  5]   R₃
```

*Column 1.* The pivot is the 1 in row 1, column 1. It is nonzero, so no swap.

1. Row 2 has a 2 under the pivot. Multiplier: 2 ÷ 1 = 2. Operation: `R₂←R₂−2R₁`.
2. Compute 2R₁: 2·1 = 2, 2·1 = 2, 2·1 = 2, 2·6 = 12. So 2R₁ = `[2 2 2 | 12]`.
3. Subtract from R₂, entry by entry: 2 − 2 = 0; 3 − 2 = 1; 1 − 2 = −1; 11 − 12 = −1. New R₂ = `[0 1 −1 | −1]`.

```text
[1  1  1 |  6]
[0  1 −1 | −1]
[1 −1  2 |  5]
```

4. Row 3 has a 1 under the pivot. Multiplier: 1 ÷ 1 = 1. Operation: `R₃←R₃−R₁`.
5. Subtract R₁ from R₃, entry by entry: 1 − 1 = 0; −1 − 1 = −2; 2 − 1 = 1; 5 − 6 = −1. New R₃ = `[0 −2 1 | −1]`.

```text
[1  1  1 |  6]
[0  1 −1 | −1]
[0 −2  1 | −1]
```

*Column 2.* Row 1 has been used. The pivot is the 1 in row 2, column 2. It is nonzero.

6. Row 3 has −2 under the pivot. Multiplier: (−2) ÷ 1 = −2. Operation: `R₃←R₃−(−2)R₂`, which is `R₃←R₃+2R₂`. Subtracting a negative multiple is adding; this sign is the most common slip in elimination.
7. Compute 2R₂: 2·0 = 0, 2·1 = 2, 2·(−1) = −2, 2·(−1) = −2. So 2R₂ = `[0 2 −2 | −2]`.
8. Add to R₃, entry by entry: 0 + 0 = 0; −2 + 2 = 0; 1 + (−2) = −1; −1 + (−2) = −3. New R₃ = `[0 0 −1 | −3]`.

```text
[1  1  1 |  6]
[0  1 −1 | −1]
[0  0 −1 | −3]
```

*Column 3.* The pivot is the −1 in row 3. There is no row below it, so elimination is finished. The system now reads:

```text
x + y + z = 6
    y − z = −1
       −z = −3
```

*Back substitution*, from the last equation upward.

9. Equation 3: −z = −3. Divide both sides by −1 (a nonzero number): z = 3.
10. Equation 2: y − z = −1. Substitute z = 3: y − 3 = −1. Add 3 to both sides: y = 2.
11. Equation 1: x + y + z = 6. Substitute y = 2 and z = 3: x + 2 + 3 = 6, so x + 5 = 6. Subtract 5 from both sides: x = 1.
12. The solution is (x, y, z) = (1, 2, 3).
13. Check in the **original** equations, not the reduced ones: 1 + 2 + 3 = 6; 2·1 + 3·2 + 3 = 11; 1 − 2 + 2·3 = 5. All three hold.

Why check in the original? An arithmetic slip during elimination can produce a wrong reduced system, and back substitution may then solve that wrong system correctly. Testing the candidate in the original equations can expose this. Passing confirms the candidate; it does not prove that every elimination step was valid or that no other solutions were lost or gained.

*The case of a zero in the pivot position.* The lesson's system `0x + y = 2`, `x + y = 3`:

```text
[0  1 | 2]
[1  1 | 3]
```

14. Column 1: the entry in row 1 is 0. It cannot be a pivot: the multiplier for row 2 would be 1 ÷ 0, which is undefined.
15. Look below: row 2 has a 1 in column 1. Swap: `R₁↔R₂`.

```text
[1  1 | 3]
[0  1 | 2]
```

16. The entry under the pivot is already 0. The matrix is in triangular form (more exactly, **upper triangular** form: every entry below the main diagonal, the diagonal that runs from the top-left entry to the bottom-right one, is zero). Back substitution: y = 2; then x + 2 = 3, so x = 1.
17. Check in the original equations: 0·1 + 2 = 2 and 1 + 2 = 3.

**Picture.**

![Four augmented matrices in a row joined by arrows, each labelled with the operation that produced it. In the second, the first entry of row 2 is striped and holds 0. In the third, the first entry of row 3 is striped. In the fourth, the second entry of row 3 is striped. Pivots are outlined: 1 in row 1; then 1 in row 2; then −1 in row 3. The right-hand-side column is grey, after a heavy bar.](../../figures/024_elimination_steps.png)

Read the grids from left to right; the label above each grid is the operation that produced it from the grid before. Look first at the striped cell in each grid: it is the entry that the operation turned into 0. The stripes move down column 1 and then into column 2: one column at a time, top to bottom. The heavy outlines mark the pivots; in the last grid they run down the diagonal, with only zeros below them. The grey column after the bar is the right-hand side, changed by every operation along with its row. Conclude: after three replacements the last row has one unknown, the row above it has two, and the rows can be solved from the bottom upward, as the line under the grids does.

**In Python, line by line.** The program performs the same three operations, prints the matrix after each, and prints each step of back substitution.

<!-- run:024-05 -->
```python
from fractions import Fraction


def show(label, M):
    print(label)
    for row in M:
        print("   [" + " ".join(f"{str(v):>3}" for v in row[:-1]) + " |" + f"{str(row[-1]):>3} ]")


M = [[Fraction(v) for v in row] for row in ((1, 1, 1, 6), (2, 3, 1, 11), (1, -1, 2, 5))]
original = [row[:] for row in M]
n = 3
show("start", M)

for col in range(n):                      # the column being cleared
    pivot = M[col][col]
    for r in range(col + 1, n):           # each row below the pivot row
        multiplier = M[r][col] / pivot
        M[r] = [M[r][k] - multiplier * M[col][k] for k in range(n + 1)]
        show(f"R{r + 1} <- R{r + 1} - ({multiplier}) R{col + 1}     pivot {pivot} in row {col + 1}", M)

x = [Fraction(0)] * n
for i in range(n - 1, -1, -1):            # last row first
    known = sum(M[i][k] * x[k] for k in range(i + 1, n))
    x[i] = (M[i][n] - known) / M[i][i]
    print(f"row {i + 1}: ({M[i][n]} - {known}) / {M[i][i]} = {x[i]}")
print("solution (x, y, z) =", tuple(str(v) for v in x))

for row in original:
    left = sum(row[k] * x[k] for k in range(n))
    print("check in the original:", left, "==", row[n], left == row[n])
```

<!-- out:024-05 -->
```text
start
   [  1   1   1 |  6 ]
   [  2   3   1 | 11 ]
   [  1  -1   2 |  5 ]
R2 <- R2 - (2) R1     pivot 1 in row 1
   [  1   1   1 |  6 ]
   [  0   1  -1 | -1 ]
   [  1  -1   2 |  5 ]
R3 <- R3 - (1) R1     pivot 1 in row 1
   [  1   1   1 |  6 ]
   [  0   1  -1 | -1 ]
   [  0  -2   1 | -1 ]
R3 <- R3 - (-2) R2     pivot 1 in row 2
   [  1   1   1 |  6 ]
   [  0   1  -1 | -1 ]
   [  0   0  -1 | -3 ]
row 3: (-3 - 0) / -1 = 3
row 2: (-1 - -3) / 1 = 2
row 1: (6 - 5) / 1 = 1
solution (x, y, z) = ('1', '2', '3')
check in the original: 6 == 6 True
check in the original: 11 == 11 True
check in the original: 5 == 5 True
```

- `M` holds the augmented matrix as `Fraction` values; `original` is a copy kept for the final check. `n = 3` is the number of unknowns; each row has `n + 1` entries.
- `for col in range(n):` chooses the column to clear: 0, 1, 2 (columns 1, 2, 3 in the mathematical count).
- `pivot = M[col][col]` reads the pivot from the diagonal: row `col`, column `col`. This program assumes the pivot is not zero; the next snippet shows what happens when it is.
- `for r in range(col + 1, n):` walks the rows below the pivot row. For `col = 2` the range is empty, so nothing happens in the last column.
- `multiplier = M[r][col] / pivot` is "entry to remove ÷ pivot". With `Fraction` values `/` is exact division.
- `M[r] = [M[r][k] - multiplier * M[col][k] for k in range(n + 1)]` builds the new row from the old row and the pivot row, across all `n + 1` positions, so the right-hand side is included. The whole new row is computed before it is assigned.
- The three printed operations are `R2 <- R2 - (2) R1`, `R3 <- R3 - (1) R1` and `R3 <- R3 - (-2) R2`; the last is the lesson's `R₃←R₃+2R₂`, written with its multiplier −2.
- `x = [Fraction(0)] * n` makes a list of three zeros to be filled in.
- `for i in range(n - 1, -1, -1):` counts down: 2, 1, 0. `range(start, stop, step)` with step −1 runs backwards and stops before −1.
- `known = sum(M[i][k] * x[k] for k in range(i + 1, n))` adds up the terms of row `i` whose unknowns have been found already (those to the right of the pivot). For the last row there are none and the sum is 0.
- `x[i] = (M[i][n] - known) / M[i][i]` moves the known terms to the right-hand side and divides by the pivot. The three printed lines are the three back-substitution steps: z = 3, y = 2, x = 1.
- The final loop substitutes into the original rows and prints `True` three times.

**Common mistake.** Meeting a zero in the pivot position and either dividing by it or declaring "no solution".

<!-- run:024-06 -->
```python
from fractions import Fraction

M = [[Fraction(v) for v in row] for row in ((0, 1, 2), (1, 1, 3))]   # 0x + y = 2,  x + y = 3

try:
    multiplier = M[1][0] / M[0][0]
except ZeroDivisionError as e:
    print("without a swap:", type(e).__name__ + ":", e)

if M[0][0] == 0:
    below = [r for r in range(1, len(M)) if M[r][0] != 0]
    print("rows below with a nonzero entry in column 1:", [r + 1 for r in below])
    M[0], M[below[0]] = M[below[0]], M[0]
print("after the swap:", [[str(v) for v in row] for row in M])

y = M[1][2] / M[1][1]
x = (M[0][2] - M[0][1] * y) / M[0][0]
print("x =", x, " y =", y, "  check:", 0 * x + y == 2, x + y == 3)
```

<!-- out:024-06 -->
```text
without a swap: ZeroDivisionError: Fraction(1, 0)
rows below with a nonzero entry in column 1: [2]
after the swap: [['1', '1', '3'], ['0', '1', '2']]
x = 1  y = 2   check: True True
```

Dividing by the zero raises `ZeroDivisionError`. The repair is in the next lines: test the candidate pivot; if it is zero, list the rows below that have a nonzero entry in that column; swap the first of them up. After the swap the system solves at once: x = 1, y = 2. A zero in one position says something about the order of the equations and nothing about whether a solution exists. Notice the situation before it becomes an error by looking at the pivot position before computing any multiplier, as question 2 of "How to think about it" demands.

**Why a researcher cares.** Elimination is the first complete algorithm of linear algebra, and its cost sets the scale of what can be solved: for n equations in n unknowns it does on the order of n³ multiplications (the three nested loops in the snippet: columns, rows below, entries along the row). Doubling n multiplies that work by about eight. On the scale of this course, the row-by-row trace above is the pattern for debugging any numerical routine: print the state after every operation on a case small enough to do by hand. [Math 2, linear algebra](../../../tutorial/00_math_foundations_2_linear_algebra.md), unit 14, has the same system, and the `elimination` program in [`code/math/math2.py`](../../../code/math/math2.py) is its NumPy form.

## Pivots describe the reduced constraints

A matrix is in **row echelon form** when zero rows are below nonzero rows, each nonzero row's first nonzero entry is to the right of the one above, and entries below each such leading entry are zero. A leading nonzero entry is a **pivot**. Its column is a pivot column. Pivots need not equal one in ordinary echelon form.

For a system, distinguish pivots in coefficient columns from a leading entry in the augmented column. A row `[0 ... 0 | 1]` says 0=1 and proves inconsistency. Scaling that row or retaining other equations cannot remove the contradiction. A row `[0 ... 0 | 0]` instead contributes no additional constraint.

In **reduced row echelon form**, every pivot is one and is the only nonzero entry in its column. Starting from echelon form, scale each pivot row and eliminate above its pivot too. This extended process is often called Gauss–Jordan elimination. For the worked example it yields `[I₃ | (1,2,3)]`, exposing the solution directly.

Full reduction is optional: back substitution already solved the example. Other representations can support more efficient computation.

### Step by step: echelon form, pivots, and full reduction

The section gives names to the shapes that elimination produces: row echelon form, pivot, pivot column, reduced row echelon form. It says how to read a contradiction or a redundant row from them. Then it carries the worked example on to the fully reduced form.

**Say it aloud.**

- "Row echelon form" (say ESH-uh-lon): "a staircase of leading entries, each further right than the one above, with zeros below the staircase and any all-zero rows at the bottom."
- "Pivot": "the first nonzero entry of a nonzero row in echelon form."
- "Reduced row echelon form": "echelon form in which each pivot is 1 and is the only nonzero entry in its column."
- The row `[0 0 0 | 1]` reads as an equation: "zero x plus zero y plus zero z equals one", that is, "zero equals one". The row `[0 0 0 | 0]` reads "zero equals zero".

**How to think about it.** To decide whether a matrix is in echelon form, check three things in order.

1. Are all rows that consist only of zeros at the bottom?
2. In each nonzero row, find the first nonzero entry (the **leading entry**). Is each leading entry strictly to the right of the leading entry in the row above?
3. Is every entry below a leading entry zero? (This follows from 1 and 2, and checking it catches mistakes.)

For reduced echelon form add two checks: every pivot equals 1; every other entry in a pivot's column, above as well as below, is 0.

Then, for an augmented matrix, ask what each row says:

- A row with a pivot among the coefficients constrains its pivot variable.
- A row `[0 ... 0 | c]` with c ≠ 0 says 0 = c. No x can satisfy it. The system is **inconsistent**: it has no solution. A system with at least one solution is called **consistent**.
- A row `[0 ... 0 | 0]` says 0 = 0. It is true for every x and constrains nothing.

What is echelon form not? It is not unique: scaling a row of an echelon matrix gives another echelon matrix of the same system. The reduced form is the one fixed endpoint.

**By hand, every step.** First, classify three matrices (coefficients only).

```text
P = [2 1 0 3]      Q = [1 3 0 0]      N = [1 2 0 1]
    [0 0 5 1]          [0 0 1 0]          [0 0 0 0]
    [0 0 0 4]          [0 0 0 1]          [0 3 1 2]
    [0 0 0 0]          [0 0 0 0]          [0 0 4 1]
```

1. P: the zero row is last. Leading entries: 2 in column 1, 5 in column 3, 4 in column 4. The columns 1, 3, 4 increase. P is in echelon form. Pivot columns: 1, 3, 4. Column 2 has no pivot.
2. P is not reduced: the pivots 2, 5, 4 are not 1, and column 3 has a 0 above its pivot but column 4 has 3 and 1 above its pivot.
3. Q: the zero row is last. Leading entries: 1 in column 1, 1 in column 3, 1 in column 4. Increasing. Every pivot is 1. Column 1: other entries 0, 0, 0. Column 3: other entries 0, 0, 0. Column 4: other entries 0, 0, 0. Q is in reduced echelon form. The 3 in row 1, column 2 is allowed: column 2 is not a pivot column.
4. N: row 2 is a zero row and it is above nonzero rows. Check 1 fails. N is not in echelon form. Swapping rows 2 and 4, and then rows 2 and 3, would repair the order.

Next, continue the worked example from echelon form to reduced echelon form (the Gauss–Jordan steps), one operation at a time. Start from the end of elimination:

```text
[1  1  1 |  6]
[0  1 −1 | −1]
[0  0 −1 | −3]
```

5. Make the last pivot equal to 1: `R₃←(−1)R₃`. Entries: (−1)·0 = 0, (−1)·0 = 0, (−1)·(−1) = 1, (−1)·(−3) = 3. New R₃ = `[0 0 1 | 3]`.

```text
[1  1  1 |  6]
[0  1 −1 | −1]
[0  0  1 |  3]
```

6. Clear column 3 above the pivot. Row 2 has −1 there. Multiplier: (−1) ÷ 1 = −1. Operation: `R₂←R₂−(−1)R₃`, which is `R₂←R₂+R₃`. Entries: 0 + 0 = 0, 1 + 0 = 1, −1 + 1 = 0, −1 + 3 = 2. New R₂ = `[0 1 0 | 2]`.

```text
[1  1  1 |  6]
[0  1  0 |  2]
[0  0  1 |  3]
```

7. Row 1 has 1 in column 3. Multiplier: 1 ÷ 1 = 1. Operation: `R₁←R₁−R₃`. Entries: 1 − 0 = 1, 1 − 0 = 1, 1 − 1 = 0, 6 − 3 = 3. New R₁ = `[1 1 0 | 3]`.

```text
[1  1  0 |  3]
[0  1  0 |  2]
[0  0  1 |  3]
```

8. The pivot of row 2 is already 1. Clear column 2 above it. Row 1 has 1 there. Multiplier 1. Operation: `R₁←R₁−R₂`. Entries: 1 − 0 = 1, 1 − 1 = 0, 0 − 0 = 0, 3 − 2 = 1. New R₁ = `[1 0 0 | 1]`.

```text
[1  0  0 |  1]
[0  1  0 |  2]
[0  0  1 |  3]
```

9. The left block is I₃. The rows read x = 1, y = 2, z = 3. This is the lesson's `[I₃ | (1,2,3)]`.
10. Check by a different route: the same values came from back substitution in the previous section. Back substitution and "eliminate upward" are the same arithmetic in a different order: step 6 here is the substitution of z = 3 into equation 2.

The work was done from the last column to the first (steps 6 and 7 before step 8) so that each operation subtracts a row that has a single nonzero coefficient and disturbs no column that is already clean.

**Picture.**

![Three 4-by-4 grids. Left, labelled row echelon form: pivots 2, 5 and 4 outlined, a dashed staircase line passing under them, zeros below, a zero row last. Middle, labelled reduced row echelon form: pivots 1, 1, 1 with zeros above and below each. Right, labelled not in echelon form: a row of zeros in second place above two nonzero rows.](../../figures/024_echelon_staircase.png)

Look first at the dashed line in the left grid. It steps down one row at a time and moves right by at least one column each time; everything under it is zero, and each outlined pivot sits in the corner of a step. A step can be wider than one column: the line passes under two columns in row 1, because column 2 has no pivot. The middle grid has the same staircase with every pivot equal to 1 and nothing else in the pivot columns. The right grid has no staircase: a zero row is in the way. Conclude: echelon form is recognised by its outline, and the columns under the wide steps (here column 2) are the columns without pivots, which the next section calls free.

**In Python, line by line.** The program continues the worked example to reduced echelon form and prints each operation. Then a short function finds the pivots of a matrix in echelon form and reports a contradictory row.

<!-- run:024-07 -->
```python
from fractions import Fraction


def show(label, M):
    print(label)
    for row in M:
        print("   [" + " ".join(f"{str(v):>3}" for v in row[:-1]) + " |" + f"{str(row[-1]):>3} ]")


M = [[Fraction(v) for v in row] for row in ((1, 1, 1, 6), (0, 1, -1, -1), (0, 0, -1, -3))]
n = 3
show("echelon form (end of elimination)", M)

for col in range(n - 1, -1, -1):                 # last pivot first
    pivot = M[col][col]
    if pivot != 1:
        M[col] = [v / pivot for v in M[col]]
        show(f"R{col + 1} <- (1/({pivot})) R{col + 1}", M)
    for r in range(col):                         # each row above the pivot row
        multiplier = M[r][col]
        if multiplier != 0:
            M[r] = [M[r][k] - multiplier * M[col][k] for k in range(n + 1)]
            show(f"R{r + 1} <- R{r + 1} - ({multiplier}) R{col + 1}", M)


def pivots(M):
    """For a matrix in echelon form: the (row, column) of each leading entry, counted from one."""
    found = []
    for i, row in enumerate(M):
        for j, value in enumerate(row):
            if value != 0:
                found.append((i + 1, j + 1))
                break
    return found


n_unknowns = 3
for name, E in (("consistent", [[1, 2, -1, 3], [0, 0, 0, 0]]), ("inconsistent", [[1, 2, -1, 3], [0, 0, 0, 1]])):
    leading = pivots(E)
    contradiction = any(column == n_unknowns + 1 for _, column in leading)
    print(name, "example: leading entries at", leading, " a leading entry after the bar (0 = nonzero)?", contradiction)
```

<!-- out:024-07 -->
```text
echelon form (end of elimination)
   [  1   1   1 |  6 ]
   [  0   1  -1 | -1 ]
   [  0   0  -1 | -3 ]
R3 <- (1/(-1)) R3
   [  1   1   1 |  6 ]
   [  0   1  -1 | -1 ]
   [  0   0   1 |  3 ]
R1 <- R1 - (1) R3
   [  1   1   0 |  3 ]
   [  0   1  -1 | -1 ]
   [  0   0   1 |  3 ]
R2 <- R2 - (-1) R3
   [  1   1   0 |  3 ]
   [  0   1   0 |  2 ]
   [  0   0   1 |  3 ]
R1 <- R1 - (1) R2
   [  1   0   0 |  1 ]
   [  0   1   0 |  2 ]
   [  0   0   1 |  3 ]
consistent example: leading entries at [(1, 1)]  a leading entry after the bar (0 = nonzero)? False
inconsistent example: leading entries at [(1, 1), (2, 4)]  a leading entry after the bar (0 = nonzero)? True
```

- The first loop runs over the pivot columns from last to first: `range(n - 1, -1, -1)` gives 2, 1, 0.
- `if pivot != 1:` scales the pivot row only when needed. `M[col] = [v / pivot for v in M[col]]` divides every entry of the row by the pivot, which is multiplication of the row by the nonzero number 1/pivot. Only row 3 needs it (its pivot is −1), and the label prints as `R3 <- (1/(-1)) R3`.
- `for r in range(col):` walks the rows above the pivot row. `multiplier = M[r][col]` is the entry to remove (the pivot is now 1, so entry ÷ pivot is the entry itself).
- The printed operations are, in order: scale row 3; `R1 <- R1 - (1) R3`; `R2 <- R2 - (-1) R3`; `R1 <- R1 - (1) R2`. They are steps 5 to 8 of the hand calculation, with steps 6 and 7 in the opposite order (the loop visits row 1 before row 2). Either order is correct: the two operations change different rows and both use row 3.
- `pivots(M)` scans each row from the left. `enumerate(row)` yields each entry with its position. At the first nonzero entry it records the position (plus one, for the mathematical count) and `break` leaves the inner loop, so only the leading entry of each row is recorded. A zero row records nothing.
- For the two small examples, a leading entry in column 4 (the column after the bar, since there are 3 unknowns) means a row of the form `[0 0 0 | nonzero]`. The first example has none; the second has one at (2, 4).

**Common mistake.** Reading any row of zeros as "no solution", or stopping to celebrate a row of zeros as "infinitely many solutions" before reading its right-hand side.

<!-- run:024-08 -->
```python
def verdict(row):
    """What one fully reduced augmented row says."""
    *coefficients, right = row
    if any(c != 0 for c in coefficients):
        return "an ordinary equation"
    return "0 = 0: no constraint" if right == 0 else f"0 = {right}: contradiction, no solution"


for row in ([0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, -5], [0, 0, 2, 0]):
    print(row[:-1], "|", row[-1], " ->", verdict(row))
```

<!-- out:024-08 -->
```text
[0, 0, 0] | 0  -> 0 = 0: no constraint
[0, 0, 0] | 1  -> 0 = 1: contradiction, no solution
[0, 0, 0] | -5  -> 0 = -5: contradiction, no solution
[0, 0, 2] | 0  -> an ordinary equation
```

Four rows, three different meanings. `[0 0 0 | 0]` is no constraint. `[0 0 0 | 1]` and `[0 0 0 | −5]` are contradictions: the size and sign of the nonzero right-hand side do not matter. `[0 0 2 | 0]` is not a zero row at all: it is the equation 2z = 0, which says z = 0. Notice the difference by reading the row aloud as an equation before judging it. `*coefficients, right = row` splits a list into "everything but the last item" and "the last item"; the star collects the leading items into a list.

**Why a researcher cares.** Count the pivots in the **coefficient matrix A** to count independent coefficient constraints; this is rank(A), developed in lesson 025. The augmented matrix `[A | b]` has its own rank. In the inconsistent example of snippet 024-07, A has one pivot, while `[A | b]` has two: the extra pivot after the bar records a contradiction, not another variable determined. [Chapter 17](../../../tutorial/17_linear_algebra_deeper.md), section 17.2 "A matrix is a map: column space, rank, null space", builds on rank to explain, in section 17.3, why the matrices inside attention have low rank. The three readings of a reduced row are also the three things an experiment's data can tell you about a model's parameters: this measurement pins something down, this measurement repeats what you already knew (0 = 0), or these measurements cannot all be right (0 = 1). Mistaking a redundant measurement for new evidence is a statistical error with exactly this algebraic shape.

## Free variables describe infinitely many solutions

Consider:

```text
x+2y−z = 3
2x+4y−2z = 6.
```

Subtracting twice the first row from the second leaves a zero row. The first equation remains. Choose arbitrary real values y=s and z=t; then x=3−2s+t. All solutions are:

```text
(x,y,z)=(3−2s+t,s,t), with s,t∈ℝ.
```

y and z are **free variables**: their columns have no pivot. Choosing them determines the pivot variable x. Substitution verifies every displayed triple. Conversely, every solution has y=s,z=t for some real s,t and must obey that formula for x, proving completeness.

If the second right-hand side were seven, elimination would give `[0 0 0 | 1]`, so there would be no solutions. Free coefficient columns do not rescue an inconsistent system. Check consistency before announcing a family of solutions.

In a consistent echelon system, one pivot for each unknown gives a unique solution. At least one free variable gives infinitely many real solutions, because it can take every real value and the pivot equations determine the remaining coordinates. The count of equations alone does not decide which outcome occurs: repeated equations can add no constraint.

A rectangular system can have a unique solution too. The three equations `x+y=3`, `2x−y=0`, and `3x=3` have the unique solution x=1,y=2; the third is implied by the first two. Extra equations can be redundant or contradictory. Elimination identifies which situation actually occurs.

### Step by step: free variables, parameters, and the three possible outcomes

The section shows a system with infinitely many solutions and writes all of them with two parameters. It shows that one changed number makes the system have no solution. Then it states which of the three outcomes occurs, and warns that counting equations does not decide it.

**Say it aloud.** `(x,y,z)=(3−2s+t, s, t), with s,t∈ℝ` reads: "x, y, z equals three minus two s plus t, s, t, where s and t are any real numbers." By meaning: "pick any two numbers s and t; put y equal to s and z equal to t; then x is forced to be three minus two s plus t; every solution arises this way and each choice gives a solution." A variable whose column has a pivot is a **pivot variable**; a variable whose column has no pivot is a **free variable**; a letter such as s or t that stands for the freely chosen value is a **parameter**.

Do not say "the system has two solutions" because two parameters appear. Each parameter ranges over all real numbers; the solutions form an infinite family.

**How to think about it.** After elimination, ask in this order.

1. *Is there a row `[0 ... 0 | nonzero]`?* If yes: no solution. Stop. Nothing else matters.
2. *Which columns have pivots?* Those unknowns are the pivot variables.
3. *Which columns have no pivot?* Those unknowns are free. If there are none: exactly one solution. If there is at least one: infinitely many solutions.
4. *How do I write the family?* Give each free variable a parameter name. Solve each pivot row for its pivot variable in terms of the parameters.
5. *Is the description complete?* Two things must be checked: every member of the family is a solution (substitute), and every solution is a member of the family (argue from the equations).
6. *What is it not saying?* "Free" does not mean the variable is unimportant or zero. It means the equations do not determine it.

**By hand, every step.** The lesson's system:

```text
x + 2y − z = 3          [1  2  −1 | 3]
2x + 4y − 2z = 6        [2  4  −2 | 6]
```

1. Column 1: the pivot is the 1 in row 1. Row 2 has 2 under it. Multiplier: 2 ÷ 1 = 2. Operation: `R₂←R₂−2R₁`.
2. 2R₁ = `[2 4 −2 | 6]`. Subtract from R₂: 2 − 2 = 0; 4 − 4 = 0; −2 − (−2) = 0; 6 − 6 = 0. New R₂ = `[0 0 0 | 0]`.

```text
[1  2  −1 | 3]
[0  0   0 | 0]
```

3. Question 1: is there a row `[0 0 0 | nonzero]`? No. The system is consistent.
4. Question 2: pivots. Row 1 has its leading entry in column 1. Row 2 is a zero row. One pivot, in column 1. The pivot variable is x.
5. Question 3: columns 2 and 3 have no pivot. The free variables are y and z. There are infinitely many solutions.
6. Question 4: name the parameters, y = s and z = t. Row 1 says x + 2y − z = 3. Substitute: x + 2s − t = 3. Subtract 2s from both sides and add t to both sides: x = 3 − 2s + t.
7. The family: (x, y, z) = (3 − 2s + t, s, t).
8. Check that every member is a solution, with general s and t. Equation 1: (3 − 2s + t) + 2s − t = 3 + (−2s + 2s) + (t − t) = 3. True. Equation 2: 2(3 − 2s + t) + 4s − 2t = 6 − 4s + 2t + 4s − 2t = 6. True.
9. Check that every solution is a member. Let (x, y, z) be any solution. Define s = y and t = z; these are real numbers. Equation 1 gives x = 3 − 2y + z = 3 − 2s + t. So the solution has the stated form.
10. Check two concrete members by a different route (plain substitution). s = 0, t = 0 gives (3, 0, 0): 3 + 0 − 0 = 3 and 6 + 0 − 0 = 6. s = 1, t = 1 gives (2, 1, 1): 2 + 2 − 1 = 3 and 4 + 4 − 2 = 6.

The same family can be written as one fixed vector plus multiples of two direction vectors. Split each coordinate into its constant part, its s part and its t part:

```text
(3 − 2s + t, s, t) = (3, 0, 0) + s·(−2, 1, 0) + t·(1, 0, 1).
```

11. Check the split, coordinate by coordinate: first, 3 + s·(−2) + t·1 = 3 − 2s + t; second, 0 + s·1 + t·0 = s; third, 0 + s·0 + t·1 = t.
12. The fixed vector (3, 0, 0) is one particular solution (s = t = 0). Each direction vector solves the system with right-hand side zero: for (−2, 1, 0), −2 + 2 − 0 = 0; for (1, 0, 1), 1 + 0 − 1 = 0. Moving along such a direction does not change Ax, so it stays inside the solution set. Lesson 025 gives these directions a name (the nullspace).

*The inconsistent variant.* Change the second right-hand side to 7:

13. Start from `[1 2 −1 | 3]`, `[2 4 −2 | 7]`. The same operation `R₂←R₂−2R₁` gives 0, 0, 0 for the coefficients as before, and 7 − 6 = 1 after the bar. New R₂ = `[0 0 0 | 1]`.
14. That row says 0 = 1. No solution. The two free columns do not help: question 1 comes before question 3.

*A rectangular system with exactly one solution.* The lesson's `x + y = 3`, `2x − y = 0`, `3x = 3`:

```text
[1   1 | 3]
[2  −1 | 0]
[3   0 | 3]
```

15. `R₂←R₂−2R₁`: 2 − 2 = 0; −1 − 2 = −3; 0 − 6 = −6. New R₂ = `[0 −3 | −6]`.
16. `R₃←R₃−3R₁`: 3 − 3 = 0; 0 − 3 = −3; 3 − 9 = −6. New R₃ = `[0 −3 | −6]`.
17. Column 2: the pivot is the −3 in row 2. Row 3 has −3 under it. Multiplier: (−3) ÷ (−3) = 1. `R₃←R₃−R₂`: 0 − 0 = 0; −3 − (−3) = 0; −6 − (−6) = 0. New R₃ = `[0 0 | 0]`.

```text
[1   1 |  3]
[0  −3 | −6]
[0   0 |  0]
```

18. No contradictory row. Pivots in columns 1 and 2: both unknowns are pivot variables, no free variable. Exactly one solution. Back substitution: −3y = −6, so y = 2; x + 2 = 3, so x = 1.
19. Check in all three original equations: 1 + 2 = 3; 2·1 − 2 = 0; 3·1 = 3.
20. Three equations, two unknowns, one solution: the third equation was redundant. The count of equations (three, more than the two unknowns) did not predict the outcome. The pivots did.

**Picture.**

![Three panels, each with two lines. Left, exactly one solution: x + y = 2 and x − y = 0 cross at a star at (1, 1). Middle, no solution: x + y = 2 and 2x + 2y = 5 are parallel. Right, infinitely many solutions: x + y = 2 and 2x + 2y = 4 lie on top of each other.](../../figures/024_three_outcomes.png)

Each panel is a system of two equations in two unknowns; row 1 is the thick solid line and row 2 the thin dashed line. Look at where the two lines meet. Left: once, at the star; the solution set is one point. Middle: never; the lines are parallel, and elimination on this system produces the row `[0 0 | 1]`. Right: everywhere; the dashed line lies on the solid one, the second equation is twice the first, elimination produces `[0 0 | 0]`, and every point (t, 2 − t) of the line is a solution. The middle and right panels have the same coefficient matrix; only the right-hand side differs. Conclude: there are three outcomes and no others (two different lines cannot meet in exactly two points), and the right-hand side decides between "none" and "infinitely many" when the coefficients alone leave both open. These are the two systems of the lesson's Checkpoint.

**In Python, line by line.** This routine reduces the coefficient columns with exact fractions, reports their pivot columns, and detects inconsistency. For a consistent system its result is reduced row echelon form. For an inconsistent system the augmented column may still need reduction. It handles swaps and columns without pivots, which the earlier snippets did not.

<!-- run:024-09 -->
```python
from fractions import Fraction


def reduce_coefficients(rows):
    """Reduce coefficient columns; return (matrix, coefficient pivot columns counted from zero)."""
    M = [[Fraction(v) for v in row] for row in rows]
    n_rows, n_cols = len(M), len(M[0])
    pivot_columns = []
    r = 0                                           # the row where the next pivot will go
    for c in range(n_cols - 1):                     # coefficient columns only
        candidates = [i for i in range(r, n_rows) if M[i][c] != 0]
        if not candidates:
            continue                                # no pivot in this column: a free variable
        M[r], M[candidates[0]] = M[candidates[0]], M[r]
        M[r] = [v / M[r][c] for v in M[r]]          # make the pivot 1
        for i in range(n_rows):
            if i != r and M[i][c] != 0:
                factor = M[i][c]
                M[i] = [M[i][k] - factor * M[r][k] for k in range(n_cols)]
        pivot_columns.append(c)
        r += 1
        if r == n_rows:
            break
    return M, pivot_columns


def classify(rows, names):
    M, pivot_columns = reduce_coefficients(rows)
    n = len(names)
    reduced = "  ".join("[" + " ".join(str(v) for v in row[:-1]) + " | " + str(row[-1]) + "]" for row in M)
    if any(all(v == 0 for v in row[:-1]) and row[-1] != 0 for row in M):
        return reduced + "  ->  no solution"
    free = [names[c] for c in range(n) if c not in pivot_columns]
    if not free:
        return reduced + "  ->  one solution: " + ", ".join(f"{names[c]} = {M[i][-1]}" for i, c in enumerate(pivot_columns))
    return reduced + "  ->  infinitely many; pivot variables " + str([names[c] for c in pivot_columns]) + ", free " + str(free)


print(classify([(1, 2, -1, 3), (2, 4, -2, 6)], "xyz"))
print(classify([(1, 2, -1, 3), (2, 4, -2, 7)], "xyz"))
print(classify([(1, 1, 3), (2, -1, 0), (3, 0, 3)], "xy"))
print(classify([(1, 1, 1, 6), (2, 3, 1, 11), (1, -1, 2, 5)], "xyz"))
print(classify([(0, 1, 2), (1, 1, 3)], "xy"))

family_ok = all((3 - 2 * s + t) + 2 * s - t == 3 and 2 * (3 - 2 * s + t) + 4 * s - 2 * t == 6
                for s in range(-5, 6) for t in range(-5, 6))
print("every (3 - 2s + t, s, t) with whole s, t from -5 to 5 solves both equations:", family_ok)
```

<!-- out:024-09 -->
```text
[1 2 -1 | 3]  [0 0 0 | 0]  ->  infinitely many; pivot variables ['x'], free ['y', 'z']
[1 2 -1 | 3]  [0 0 0 | 1]  ->  no solution
[1 0 | 1]  [0 1 | 2]  [0 0 | 0]  ->  one solution: x = 1, y = 2
[1 0 0 | 1]  [0 1 0 | 2]  [0 0 1 | 3]  ->  one solution: x = 1, y = 2, z = 3
[1 0 | 1]  [0 1 | 2]  ->  one solution: x = 1, y = 2
every (3 - 2s + t, s, t) with whole s, t from -5 to 5 solves both equations: True
```

- `reduce_coefficients(rows)` copies the input into `Fraction` values. `n_cols - 1` is the number of unknowns, because the last column is the right-hand side.
- `r` is the row where the next pivot will be placed. It starts at 0 and increases by one each time a pivot is found. It is not the same as the column number `c`: when a column has no pivot, `c` moves on and `r` stays.
- `candidates = [i for i in range(r, n_rows) if M[i][c] != 0]` lists the rows at or below row `r` with a nonzero entry in column `c`. This is question 3 of the elimination section, as code.
- `if not candidates: continue` handles a column with no available nonzero entry: `continue` skips to the next column. That column's variable is free.
- `M[r], M[candidates[0]] = M[candidates[0]], M[r]` swaps the first candidate row into position `r`. When the candidate is row `r` itself, the swap changes nothing.
- `M[r] = [v / M[r][c] for v in M[r]]` scales the pivot row so that the pivot is 1.
- The inner `for i in range(n_rows):` clears column `c` in every other row, above and below, by a replacement. `factor` is read before the row is rebuilt.
- `pivot_columns.append(c)` records the pivot column; `r += 1` moves to the next row; `break` stops when the rows are used up.
- `classify` applies the questions in order. `any(all(v == 0 for v in row[:-1]) and row[-1] != 0 for row in M)` asks: is there a row whose coefficients are all zero and whose right-hand side is not? If yes, "no solution" is returned before anything else is examined.
- `free` lists the names of the columns without a pivot. If it is empty there is one solution, and in reduced form the value of each pivot variable is the right-hand side of its row.
- The five printed lines are: the lesson's two-parameter system (pivot variable x, free y and z); its inconsistent variant (rows `[1 2 -1 | 3]` and `[0 0 0 | 1]`); the rectangular system (x = 1, y = 2, with a zero row); the 3-by-3 example (x = 1, y = 2, z = 3); and the system that needs a swap (x = 1, y = 2).
- In the inconsistent case the verdict comes from the row `[0 0 0 | 1]`. The routine clears coefficient columns only, so the 3 after the bar in the first row remains. This is not reduced row echelon form: the pivot after the bar has a nonzero entry above it. To finish full reduction, use `R₁←R₁−3R₂`, giving `[1 2 −1 | 0]` above `[0 0 0 | 1]`. The contradiction, and therefore the verdict, stays.
- The last lines test the family on 121 pairs (s, t). `True` is evidence; steps 8 and 9 of the hand calculation are the proof.

**Common mistake.** Deciding the outcome by counting equations and unknowns: "two equations, three unknowns, so infinitely many", or "as many equations as unknowns, so exactly one".

<!-- run:024-10 -->
```python
from fractions import Fraction


def outcome(rows):
    """Eliminate with exact fractions; return 'none', 'one' or 'infinitely many'."""
    M = [[Fraction(v) for v in row] for row in rows]
    n_rows, n_unknowns = len(M), len(M[0]) - 1
    r = 0
    for c in range(n_unknowns):
        candidates = [i for i in range(r, n_rows) if M[i][c] != 0]
        if not candidates:
            continue
        M[r], M[candidates[0]] = M[candidates[0]], M[r]
        for i in range(r + 1, n_rows):
            factor = M[i][c] / M[r][c]
            M[i] = [M[i][k] - factor * M[r][k] for k in range(n_unknowns + 1)]
        r += 1
        if r == n_rows:
            break
    if any(all(v == 0 for v in row[:-1]) and row[-1] != 0 for row in M):
        return "none"
    return "one" if r == n_unknowns else "infinitely many"


systems = {
    "2 equations, 3 unknowns:  x+2y-z=3, 2x+4y-2z=6": [(1, 2, -1, 3), (2, 4, -2, 6)],
    "2 equations, 3 unknowns:  x+2y-z=3, 2x+4y-2z=7": [(1, 2, -1, 3), (2, 4, -2, 7)],
    "2 equations, 2 unknowns:  x+y=2, x-y=0": [(1, 1, 2), (1, -1, 0)],
    "2 equations, 2 unknowns:  x+y=2, 2x+2y=4": [(1, 1, 2), (2, 2, 4)],
    "2 equations, 2 unknowns:  x+y=2, 2x+2y=5": [(1, 1, 2), (2, 2, 5)],
    "3 equations, 2 unknowns:  x+y=3, 2x-y=0, 3x=3": [(1, 1, 3), (2, -1, 0), (3, 0, 3)],
    "3 equations, 2 unknowns:  x+y=3, 2x-y=0, 3x=4": [(1, 1, 3), (2, -1, 0), (3, 0, 4)],
    "3 equations, 2 unknowns:  x+y=2, 2x+2y=4, 3x+3y=6": [(1, 1, 2), (2, 2, 4), (3, 3, 6)],
}
for description, rows in systems.items():
    print(f"{description:50s} -> {outcome(rows)}")
```

<!-- out:024-10 -->
```text
2 equations, 3 unknowns:  x+2y-z=3, 2x+4y-2z=6     -> infinitely many
2 equations, 3 unknowns:  x+2y-z=3, 2x+4y-2z=7     -> none
2 equations, 2 unknowns:  x+y=2, x-y=0             -> one
2 equations, 2 unknowns:  x+y=2, 2x+2y=4           -> infinitely many
2 equations, 2 unknowns:  x+y=2, 2x+2y=5           -> none
3 equations, 2 unknowns:  x+y=3, 2x-y=0, 3x=3      -> one
3 equations, 2 unknowns:  x+y=3, 2x-y=0, 3x=4      -> none
3 equations, 2 unknowns:  x+y=2, 2x+2y=4, 3x+3y=6  -> infinitely many
```

The same counts give different outcomes. Two equations in three unknowns: infinitely many, or none (exactly one is impossible, as the next sentence explains). Two equations in two unknowns: one, infinitely many, or none. Three equations in two unknowns: one, infinitely many, or none; the last system is the equation x + y = 2 written three times, so elimination leaves `[1 1 | 2]` and two zero rows, one pivot and y free. The only thing the count settles is this: with fewer pivots than unknowns there cannot be exactly one solution, and there can be at most as many pivots as equations, so a consistent system with fewer equations than unknowns has infinitely many solutions. Everything else needs elimination. Notice the mistake whenever you hear a count used as a reason; ask for the pivots and for the contradictory-row check. `outcome` is the forward half of `reduce_coefficients` (zeros below the pivots only), which is enough to count pivots; `r` ends as the number of pivots.

**Why a researcher cares.** For a consistent linear system, more parameters than independent linear constraints leave free variables. Infinitely many parameter vectors then give the same required outputs, and the data alone cannot choose between them. This counting argument does not apply to arbitrary nonlinear models. For real parameters, the single equation `w₁² + w₂² = 0` forces both parameters to zero: each square is nonnegative, so their sum can be zero only if each is zero. Two parameters and one nonlinear equation can therefore have a unique solution. Linear regression with more features than examples does have free parameter directions; [Classical machine learning foundations](../../../tutorial/00_classical_ml_foundations.md), section 3, gives the least-squares setting, and lesson 025 develops the language (rank, nullspace) for counting those directions. Before reporting "the" fitted parameters, ask whether the data determine them.

## An inverse reverses a square matrix map

For square n-by-n A, its **inverse** satisfies both `A⁻¹A=I_n` and `AA⁻¹=I_n`. A matrix with this two-sided inverse is **invertible** or **nonsingular**; a square matrix without one is **singular**.

Multiplying Ax=b by A⁻¹ gives the unique solution x=A⁻¹b for every b. Inversion reverses a map; it is not entrywise division. A matrix can contain zeros and still be invertible, as I_n demonstrates.

To calculate an inverse, row-reduce `[A | I_n]`, applying each row operation to both blocks. For:

```text
A = [1 2],       [A | I₂] = [1 2 | 1 0]
    [3 7]                  [3 7 | 0 1],
```

first use `R₂←R₂−3R₁`, then `R₁←R₁−2R₂`:

```text
[1 2 |  1 0]       [1 0 |  7 −2]
[0 1 | −3 1]  →    [0 1 | −3  1].
```

Thus the candidate inverse is `B=[[7,−2],[−3,1]]`. Verify both products: `AB=[[7−6,−2+2],[21−21,−6+7]]=I₂`, and `BA=[[7−6,14−14],[−3+3,−6+7]]=I₂`.

Why does this work? Each row operation equals left multiplication by the identity matrix with that same row operation applied. Composing these reversible operations gives E with EA=I; the right block becomes EI=E. Since E is reversible, A=E⁻¹ and AE=I too. This establishes reversal for every right-hand side.

### Step by step: the inverse of a square matrix, found by elimination

The section defines the inverse, shows how to compute it by reducing `[A | I]`, verifies the result, and explains why the method works. We go through the same four things, and add a second explanation of the method that needs nothing beyond solving systems.

**Say it aloud.** `A⁻¹` is read "A inverse". `A⁻¹A=I` reads "A inverse times A equals the identity" and means "doing A and then A inverse returns every vector to where it started." `x=A⁻¹b` reads "x equals A inverse b" and means "the one input that A sends to b is found by applying A inverse to b."

Do not read `A⁻¹` as "one over A" or "A to the minus one". For numbers, a⁻¹ = 1/a. For matrices there is no division, and the inverse is not found by taking the reciprocal of each entry.

**How to think about it.**

1. *What kind of object is A⁻¹?* A matrix of the same square shape as A. As a map it is the reverse of A: if A sends x to b, then A⁻¹ sends b to x.
2. *When can a map be reversed?* When each output comes from exactly one input. If two different inputs had the same output, the reverse map would not know which one to return. If some output were never produced, the reverse map would have nothing to return for it.
3. *Why must both `A⁻¹A = I` and `AA⁻¹ = I` hold?* The first says: A, then A⁻¹, returns the input. The second says: A⁻¹, then A, returns the output. A true reversal does both.
4. *How is it computed?* Solve Ax = e₁, Ax = e₂, …, Ax = e_n, where e_j is the **standard basis vector** with a 1 in position j and 0 in every other position (lesson 023; in two dimensions e₁ = (1, 0) and e₂ = (0, 1)), so that e₁, …, e_n are the columns of I_n. The solutions are the columns of A⁻¹. Reducing `[A | I]` does all n of these solves at the same time, because they share the same coefficient matrix and therefore the same row operations.
5. *What is the smallest example?* The 1-by-1 matrix [a] with a ≠ 0 has inverse [1/a]. The matrix [0] has none: it sends every number to 0.
6. *What is it not?* It is not the transpose. It is not the entrywise reciprocal. It does not exist for every square matrix, and it is not defined for a matrix that is not square.

Why the columns of the inverse are those solutions: column j of any matrix B is Be_j (lesson 023). If AB = I, then A(Be_j) = (AB)e_j = Ie_j = e_j. So column j of B is a vector that A sends to e_j: a solution of Ax = e_j.

**By hand, every step.** The lesson's matrix:

```text
A = [1  2]        [A | I₂] = [1  2 | 1  0]   R₁
    [3  7]                   [3  7 | 0  1]   R₂
```

Every row now has four entries: two coefficients, then two right-hand sides (one for the system Ax = e₁, one for Ax = e₂).

1. Column 1: the pivot is the 1 in row 1. Row 2 has 3 under it. Multiplier: 3 ÷ 1 = 3. Operation: `R₂←R₂−3R₁`.
2. 3R₁ = `[3 6 | 3 0]`. Subtract from R₂, entry by entry: 3 − 3 = 0; 7 − 6 = 1; 0 − 3 = −3; 1 − 0 = 1. New R₂ = `[0 1 | −3 1]`.

```text
[1  2 |  1  0]
[0  1 | −3  1]
```

3. Column 2: the pivot is the 1 in row 2. It is already 1. Row 1 has 2 above it. Multiplier: 2 ÷ 1 = 2. Operation: `R₁←R₁−2R₂`.
4. 2R₂ = `[0 2 | −6 2]`. Subtract from R₁: 1 − 0 = 1; 2 − 2 = 0; 1 − (−6) = 7; 0 − 2 = −2. New R₁ = `[1 0 | 7 −2]`.

```text
[1  0 |  7  −2]
[0  1 | −3   1]
```

5. The left block is I₂. The right block is the candidate inverse: `B = [[7, −2], [−3, 1]]`.
6. Verify AB = I₂, entry by entry. Rows of A: (1, 2), (3, 7). Columns of B: (7, −3), (−2, 1). (1,1): 1·7 + 2·(−3) = 7 − 6 = 1. (1,2): 1·(−2) + 2·1 = −2 + 2 = 0. (2,1): 3·7 + 7·(−3) = 21 − 21 = 0. (2,2): 3·(−2) + 7·1 = −6 + 7 = 1.
7. Verify BA = I₂. Rows of B: (7, −2), (−3, 1). Columns of A: (1, 3), (2, 7). (1,1): 7·1 + (−2)·3 = 7 − 6 = 1. (1,2): 7·2 + (−2)·7 = 14 − 14 = 0. (2,1): (−3)·1 + 1·3 = 0. (2,2): (−3)·2 + 1·7 = −6 + 7 = 1.
8. Both products are the identity, so B = A⁻¹.
9. Read the columns as solutions. Column 1 of B is (7, −3): A(7, −3) = (1·7 + 2·(−3), 3·7 + 7·(−3)) = (1, 0) = e₁. Column 2 is (−2, 1): A(−2, 1) = (−2 + 2, −6 + 7) = (0, 1) = e₂.
10. Use the inverse to solve Ax = b for b = (5, 17): x = Bb = (7·5 + (−2)·17, (−3)·5 + 1·17) = (35 − 34, −15 + 17) = (1, 2).
11. Check in the original system: A(1, 2) = (1·1 + 2·2, 3·1 + 7·2) = (5, 17) = b.
12. Check by a different route, elimination on `[A | b]`: `[1 2 | 5]`, `[3 7 | 17]`. `R₂←R₂−3R₁`: 3 − 3 = 0; 7 − 6 = 1; 17 − 15 = 2, giving `[0 1 | 2]`, so y = 2; then x + 2·2 = 5, so x = 1. The same answer without ever forming the inverse.

Now the lesson's explanation of why the method works, slowed down. *Claim:* a row operation on a matrix M gives the same result as multiplying M on the left by the matrix E obtained by applying that row operation to the identity.

13. For `R₂←R₂−3R₁`: apply it to I₂. Row 1 stays (1, 0). Row 2 becomes (0, 1) − 3·(1, 0) = (−3, 1). So `E₁ = [[1, 0], [−3, 1]]`.
14. Check the claim on A: E₁A has row 1 = 1·(row 1 of A) + 0·(row 2 of A) = (1, 2), and row 2 = (−3)·(row 1 of A) + 1·(row 2 of A) = (−3, −6) + (3, 7) = (0, 1). That is the matrix after step 2. (This uses the row view of a product from lesson 023: each row of E₁A is a combination of the rows of A with weights from the row of E₁.)
15. For `R₁←R₁−2R₂`: apply it to I₂. Row 1 becomes (1, 0) − 2·(0, 1) = (1, −2). Row 2 stays (0, 1). So `E₂ = [[1, −2], [0, 1]]`.
16. Doing the first operation and then the second is the product E₂E₁ (the first operation is next to the matrix it acts on). Compute it: (1,1): 1·1 + (−2)·(−3) = 1 + 6 = 7. (1,2): 1·0 + (−2)·1 = −2. (2,1): 0·1 + 1·(−3) = −3. (2,2): 0·0 + 1·1 = 1. So `E₂E₁ = [[7, −2], [−3, 1]] = B`.
17. Put E = E₂E₁. The reduction turned the left block A into I, so EA = I. The same operations turned the right block I into EI = E. So the right block is E, and EA = I says E is a left inverse of A. Because each row operation is reversible, E has an inverse of its own (undo the operations in reverse order), and multiplying EA = I on the left by that inverse gives A = E⁻¹. Then AE = E⁻¹E = I as well. Both products are the identity, which is steps 6 and 7.

Step 17 compresses three moves. Here they are one at a time, with the matrix F that undoes E written out.

18. Each operation has an undo operation, and the undo operation has a matrix too, made by the claim of step 13. `R₂←R₂−3R₁` is undone by `R₂←R₂+3R₁`, whose matrix is `[[1, 0], [3, 1]]`; call it E₁⁻¹. `R₁←R₁−2R₂` is undone by `R₁←R₁+2R₂`, whose matrix is `[[1, 2], [0, 1]]`; call it E₂⁻¹. By the claim, E₁⁻¹E₁ is the undo operation applied to E₁, which is the operation and then its undo applied to I, which gives I back: E₁⁻¹E₁ = I. In the same way E₂⁻¹E₂ = I.
19. Put F = E₁⁻¹E₂⁻¹: undo the last operation first, then the first one (the factor next to the matrix acts first).
20. `FE = E₁⁻¹E₂⁻¹E₂E₁` — substitute F and E = E₂E₁.
21. `= E₁⁻¹(E₂⁻¹E₂)E₁` — associativity: the grouping of a product may be chosen freely (lesson 023).
22. `= E₁⁻¹ I E₁ = E₁⁻¹E₁` — step 18, then the identity changes nothing.
23. `= I` — step 18 again. So FE = I.
24. Now start from EA = I and multiply both sides on the left by F: `F(EA) = FI`.
25. `(FE)A = F` — associativity on the left; FI = F on the right.
26. `IA = F`, so `A = F` — step 23, then IA = A. This is the meaning of "A = E⁻¹".
27. `AE = FE = I` — substitute A = F, then use step 23. So the right block E satisfies both EA = I and AE = I: it is the inverse.
28. Check with numbers: F = E₁⁻¹E₂⁻¹ = `[[1, 0], [3, 1]]·[[1, 2], [0, 1]]`. (1,1): 1·1 + 0·0 = 1. (1,2): 1·2 + 0·1 = 2. (2,1): 3·1 + 1·0 = 3. (2,2): 3·2 + 1·1 = 7. So F = `[[1, 2], [3, 7]]`, which is A, as step 26 says.

With k operations the same argument works with E = E_k⋯E₂E₁ and F = E₁⁻¹E₂⁻¹⋯E_k⁻¹: in FE the innermost pair E_k⁻¹E_k is I, then the next pair, and so on until FE = I.

**In Python, line by line.** The reduction of `[A | I]` with every operation printed, the two verifications, and the two explanations checked.

<!-- run:024-11 -->
```python
from fractions import Fraction


def show(label, M, split):
    print(label)
    for row in M:
        print("   [" + " ".join(f"{str(v):>3}" for v in row[:split]) + " |" + " ".join(f"{str(v):>3}" for v in row[split:]) + " ]")


def matmul(P, Q):
    return [[sum(P[i][j] * Q[j][k] for j in range(len(Q))) for k in range(len(Q[0]))] for i in range(len(P))]


A = [[Fraction(1), Fraction(2)], [Fraction(3), Fraction(7)]]
n = 2
identity = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
M = [A[i] + identity[i] for i in range(n)]
show("[A | I]", M, n)

for col in range(n):
    pivot = M[col][col]
    if pivot != 1:
        M[col] = [v / pivot for v in M[col]]
        show(f"R{col + 1} <- (1/({pivot})) R{col + 1}", M, n)
    for r in range(n):
        if r != col and M[r][col] != 0:
            multiplier = M[r][col]
            M[r] = [M[r][k] - multiplier * M[col][k] for k in range(2 * n)]
            show(f"R{r + 1} <- R{r + 1} - ({multiplier}) R{col + 1}", M, n)

B = [row[n:] for row in M]
as_text = lambda P: [[str(v) for v in row] for row in P]
print("B  =", as_text(B))
print("AB =", as_text(matmul(A, B)), "  BA =", as_text(matmul(B, A)))

for j in range(n):
    column = [[B[i][j]] for i in range(n)]
    print(f"A times column {j + 1} of B =", [str(row[0]) for row in matmul(A, column)])

E1 = [[Fraction(1), Fraction(0)], [Fraction(-3), Fraction(1)]]
E2 = [[Fraction(1), Fraction(-2)], [Fraction(0), Fraction(1)]]
print("E1 A  =", as_text(matmul(E1, A)), "  E2 E1 =", as_text(matmul(E2, E1)))

b = [[Fraction(5)], [Fraction(17)]]
print("x = B b =", [str(row[0]) for row in matmul(B, b)])
```

<!-- out:024-11 -->
```text
[A | I]
   [  1   2 |  1   0 ]
   [  3   7 |  0   1 ]
R2 <- R2 - (3) R1
   [  1   2 |  1   0 ]
   [  0   1 | -3   1 ]
R1 <- R1 - (2) R2
   [  1   0 |  7  -2 ]
   [  0   1 | -3   1 ]
B  = [['7', '-2'], ['-3', '1']]
AB = [['1', '0'], ['0', '1']]   BA = [['1', '0'], ['0', '1']]
A times column 1 of B = ['1', '0']
A times column 2 of B = ['0', '1']
E1 A  = [['1', '2'], ['0', '1']]   E2 E1 = [['7', '-2'], ['-3', '1']]
x = B b = ['1', '2']
```

- `identity = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]` builds I₂: `i == j` is `True` on the diagonal, `int(True)` is 1 and `int(False)` is 0.
- `M = [A[i] + identity[i] for i in range(n)]` joins each row of A with the matching row of the identity: rows of four entries.
- The loop is a Gauss–Jordan loop like `reduce_coefficients` in snippet 024-09, with two differences. First, `range(2 * n)` makes each operation run across all four entries, so both right-hand-side columns are transformed with the coefficients. Second, it reads the pivot straight from the diagonal, `pivot = M[col][col]`, with no search for a nonzero entry and no swap. That is safe for this A, whose pivots are 1 and 1, but not in general: on the invertible matrix `[[0, 1], [1, 0]]` the first pivot is 0 and `v / pivot` raises `ZeroDivisionError`. Problem 5 at the end of the lesson writes the version with the swap.
- `for r in range(n): if r != col and M[r][col] != 0:` clears the pivot's column in every other row, below and above.
- The printed operations are `R2 <- R2 - (3) R1` and `R1 <- R1 - (2) R2`, steps 1 and 3 of the hand calculation. No scaling is printed because both pivots are already 1.
- `B = [row[n:] for row in M]` takes the right block: `row[n:]` is the row from position `n` to the end.
- `as_text = lambda P: ...` defines a small one-line function that turns each `Fraction` into text for printing. `lambda` is a way to write a function without `def`.
- `AB` and `BA` both print as `[['1', '0'], ['0', '1']]`.
- The loop over `j` multiplies A by each column of B and prints `['1', '0']` and `['0', '1']`: e₁ and e₂.
- `E1 A` prints the matrix after the first operation, `[['1', '2'], ['0', '1']]`, and `E2 E1` prints B.
- The last line prints the solution of Ax = (5, 17): `['1', '2']`.

**Common mistake.** Treating the inverse as "one over each entry".

<!-- run:024-12 -->
```python
from fractions import Fraction


def matmul(P, Q):
    return [[sum(P[i][j] * Q[j][k] for j in range(len(Q))) for k in range(len(Q[0]))] for i in range(len(P))]


A = [[Fraction(1), Fraction(2)], [Fraction(3), Fraction(7)]]
reciprocals = [[1 / v for v in row] for row in A]
print("entrywise reciprocals:", [[str(v) for v in row] for row in reciprocals])
print("A times that         :", [[str(v) for v in row] for row in matmul(A, reciprocals)])
print("that times A         :", [[str(v) for v in row] for row in matmul(reciprocals, A)])

true_inverse = [[Fraction(7), Fraction(-2)], [Fraction(-3), Fraction(1)]]
print("A times the inverse  :", [[str(v) for v in row] for row in matmul(A, true_inverse)])

Z = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]]
try:
    [[1 / v for v in row] for row in Z]
except ZeroDivisionError as e:
    print("reciprocals of the identity ->", type(e).__name__)
```

<!-- out:024-12 -->
```text
entrywise reciprocals: [['1', '1/2'], ['1/3', '1/7']]
A times that         : [['5/3', '11/14'], ['16/3', '5/2']]
that times A         : [['5/2', '11/2'], ['16/21', '5/3']]
A times the inverse  : [['1', '0'], ['0', '1']]
reciprocals of the identity -> ZeroDivisionError
```

A multiplied by the table of reciprocals, `[[1, 1/2], [1/3, 1/7]]`, with A on the left as the code computes it (`matmul(A, reciprocals)`), gives `[[5/3, 11/14], [16/3, 5/2]]`, which is not the identity. The other order, printed on the next line, is not the identity either: `[[5/2, 11/2], [16/21, 5/3]]`. The true inverse, with its negative entries, does give the identity. The identity matrix itself shows the idea cannot be right: it is its own inverse and it contains zeros, whose reciprocals do not exist. Notice the mistake with the one test that defines an inverse: multiply and compare with I. The repair is elimination on `[A | I]`. In NumPy the same trap is `1 / A` (entrywise) against `np.linalg.inv(A)`.

**Why a researcher cares.** In numerical work the inverse is used as a concept much more than as a computed object. To solve one system, elimination on `[A | b]` (step 12) does less arithmetic than computing A⁻¹ and then multiplying, and it loses less accuracy in floating point; NumPy's own documentation of `inv` warns that for an ill-conditioned matrix the "results may be inaccurate due to floating-point errors" (source 4). The repository's `inverse` program in [`code/math/math2.py`](../../../code/math/math2.py) (line 78 onward) makes the same point with this lesson's matrix: it verifies `A@B` and `B@A` and then calls `np.linalg.solve(A, b)` to solve. [Math 2, linear algebra](../../../tutorial/00_math_foundations_2_linear_algebra.md), unit 13 "Inverses and their limits", is the matching text. When a paper writes `A⁻¹b`, read it as "the solution of Ax = b", and expect the code to call a solver.

## Singularity is a failure of unique reversal

For `A=[[1,2],[2,4]]`, the nonzero vector v=(−2,1) satisfies Av=0. If A had an inverse B, then `v=(BA)v=B(Av)=B0=0`, a contradiction. Therefore A is singular. The inputs x and x+v always produce the same output because A(x+v)=Ax+Av=Ax.

Elimination of a square coefficient matrix either finds a pivot in every column and reaches I, or leaves a free variable in the homogeneous system Ax=0. **Homogeneous** means the right-hand side is zero. This system is always consistent because x=0 solves it. A free variable lets us construct a nonzero solution, which prevents an inverse by the argument above. This explains the equivalence between full pivot availability and invertibility without assuming the later vocabulary of rank and nullspace.

For b=(5,17), multiplying by B gives `(35−34,−15+17)=(1,2)`; substitution verifies A(1,2)=(5,17). An inverse is not required for solving: elimination computes a solution directly. Later numerical methods will compare practical solution algorithms.

### Step by step: what a singular matrix does, and how elimination detects it

The section proves that one particular matrix has no inverse, explains what its failure looks like (different inputs, same output), and connects invertibility to "a pivot in every column". We slow down the proof by contradiction and each calculation.

**Say it aloud.** "A is singular" means "A is square and has no inverse." `Av=0` with v ≠ 0 reads "A v equals the zero vector, for a vector v that is not zero" and means "A sends a nonzero input to zero, the same output it gives for the zero input." "Homogeneous system" means "a system whose right-hand side is the zero vector, Ax = 0."

Do not say "singular means all zeros" or "singular means the system has no solution". A singular matrix can have every entry nonzero, and a system with a singular coefficient matrix can have infinitely many solutions.

**How to think about it.**

1. *What is the test?* Find a nonzero v with Av = 0. If one exists, A is singular. If elimination finds a pivot in every column, no such v exists and A is invertible.
2. *Why does one such v destroy reversal?* Because then x and x + v are different inputs with the same output: A(x + v) = Ax + Av = Ax + 0 = Ax. A reverse map would have to return both x and x + v for that single output, which no function can do.
3. *How do I find v?* Eliminate on Ax = 0. Choose one free variable and set it to 1. Set every other free variable to 0, then solve for the pivot variables. The resulting vector is nonzero because its chosen free coordinate is 1. For example, `x + 2y − z = 0` has free variables y and z; choosing y = 1 and z = 0 gives x = −2 and v = (−2, 1, 0), with −2 + 2·1 − 0 = 0.
4. *What happens to Ax = b for a singular A?* It depends on b: either no solution, or infinitely many. Never exactly one.
5. *What is the smallest example?* The 1-by-1 matrix [0]: it sends every number to 0.
6. *What is it not saying?* Singular does not mean useless. It means the map loses information: at least one direction of the input is invisible in the output.

**By hand, every step.** The lesson's matrix `A = [[1, 2], [2, 4]]`.

*Find v by elimination on the homogeneous system.*

1. Augmented matrix of Ax = 0: `[1 2 | 0]`, `[2 4 | 0]`.
2. `R₂←R₂−2R₁`: 2 − 2 = 0; 4 − 4 = 0; 0 − 0 = 0. New R₂ = `[0 0 | 0]`.
3. One pivot, in column 1. Column 2 has no pivot: y is free.
4. Set y = t. Row 1 says x + 2y = 0, so x = −2t. The solutions are (−2t, t) for every real t.
5. Take t = 1: v = (−2, 1). It is not the zero vector.
6. Check: Av = (1·(−2) + 2·1, 2·(−2) + 4·1) = (−2 + 2, −4 + 4) = (0, 0).

*Two inputs with one output.*

7. Take x = (1, 1). Ax = (1 + 2, 2 + 4) = (3, 6).
8. x + v = (1 − 2, 1 + 1) = (−1, 2). A(x + v) = (−1 + 4, −2 + 8) = (3, 6). The same output from a different input.

*The proof that no inverse exists* (a proof by contradiction, lesson 010): assume the thing you want to rule out, and derive something false.

9. Suppose A had an inverse B, so that BA = I.
10. `v = Iv` — the identity leaves v unchanged.
11. `= (BA)v` — substitute I = BA, from the supposition.
12. `= B(Av)` — associativity of matrix products (lesson 023).
13. `= B0` — step 6: Av = 0.
14. `= 0` — a matrix times the zero vector is the zero vector (every linear map sends zero to zero).
15. So v = 0. But v = (−2, 1) is not zero. This is a contradiction, so the supposition in step 9 is false: A has no inverse.

The argument used only two facts about A: it is a matrix, and some nonzero v has Av = 0. So it proves the general statement: any square matrix that sends a nonzero vector to zero is singular.

*What happens to Ax = b.*

16. b = (3, 6): `[1 2 | 3]`, `[2 4 | 6]`. `R₂←R₂−2R₁` gives 6 − 6 = 0 after the bar: `[0 0 | 0]`. Consistent, y free: solutions (3 − 2t, t). Infinitely many. (t = 1 gives (1, 1) and t = 2 gives (−1, 2), the two inputs of steps 7 and 8.)
17. b = (3, 7): the same operation gives 7 − 6 = 1 after the bar: `[0 0 | 1]`. No solution.
18. Neither right-hand side gives exactly one solution, as question 4 predicted.

*The other direction: a pivot in every column gives an inverse.* For the invertible `[[1, 2], [3, 7]]` of the previous section, elimination on Ax = 0 gives `[1 2 | 0]`, `[0 1 | 0]`: pivots in both columns, no free variable, so y = 0 and then x = 0. The only vector sent to zero is zero. And the reduction of `[A | I]` reached I on the left, which produced the inverse.

That was one example. The general argument: *Assumed:* A is n-by-n, and elimination finds a pivot in every one of its n columns. *To show:* reducing `[A | I_n]` turns the left block into I_n, so A has an inverse.

19. A row has at most one leading entry, so the n pivots sit in n different rows. A has only n rows, so every row has a pivot and no row of the left block is zero.
20. In echelon form each pivot is strictly to the right of the pivot in the row above. Pivots in rows 1, 2, …, n, in n columns, each further right than the last, can only be in columns 1, 2, …, n in that order: the pivot of row i is in column i, on the main diagonal, with zeros below it.
21. Each pivot is nonzero, so `Rᵢ←(1/pivot)Rᵢ` is an allowed row operation (scaling by a nonzero number). After it every diagonal entry is 1.
22. Clear the columns above the diagonal from column n back to column 1, as in the Gauss–Jordan steps of the echelon section: for column i, subtract the right multiple of row i from each row above it. When row i is used, its left block is already 0 everywhere except the 1 in column i (zeros to the left from step 20, and the columns to the right were cleared earlier), so each subtraction changes only column i of the left block, and no cleared entry is disturbed.
23. The left block is now I_n. Every operation acted on the whole row, so the right block is E, the product of the operation matrices, and EA = I_n. Steps 18 to 27 of the previous section's step-by-step part then give AE = I_n as well: E is the inverse of A.

**A correction to the text above.** The section's last paragraph says "For b=(5,17), multiplying by B gives `(35−34,−15+17)=(1,2)`; substitution verifies A(1,2)=(5,17)." In this section A is the singular `[[1, 2], [2, 4]]`, and B is the name of an inverse that was just shown not to exist, so read in place the sentence is false. It belongs to the previous section, where A = `[[1, 2], [3, 7]]` and B = `[[7, −2], [−3, 1]]`; there it is true: Bb = (7·5 + (−2)·17, (−3)·5 + 1·17) = (35 − 34, −15 + 17) = (1, 2), and A(1, 2) = (1·1 + 2·2, 3·1 + 7·2) = (5, 17) (steps 10 and 11 of that section's step-by-step part). For this section's singular matrix, A(1, 2) = (1·1 + 2·2, 2·1 + 4·2) = (5, 10), not (5, 17), and the system with b = (5, 17) has no solution: `R₂←R₂−2R₁` on `[1 2 | 5]`, `[2 4 | 17]` gives 2 − 2 = 0, 4 − 4 = 0, 17 − 10 = 7, the row `[0 0 | 7]`.

**Picture.**

![Three panels. Left: a 5-by-5 grid of input points, the unit square with a dotted fill, and an arrow from the origin to v = (−2, 1). Middle: after an invertible matrix the points form a slanted lattice of 25 separate points and the square is a four-sided slanted shape; the arrow is still an arrow. Right: after the singular matrix all points lie on one straight line, the square is squashed onto that line, and a large X at the origin marks where v went.](../../figures/024_invertible_vs_singular.png)

Look first at the left panel: 25 input points, the unit square, and the arrow v = (−2, 1). The middle panel shows what an invertible matrix does to them. (It uses `[[2, 1], [−1, 1]]`, chosen because its picture is easy to read; the lesson's `[[1, 2], [3, 7]]` is invertible too, but its image of the square is a very thin sliver.) The 25 points are still 25 separate points and the square still has area: each output can be traced back to exactly one input. The right panel shows the singular `[[1, 2], [2, 4]]`: every point has landed on one line through the origin, several inputs share each output, the square has no area left, and v has gone to the origin, marked X. Conclude: a singular matrix flattens the plane onto a lower-dimensional set, and a flattening cannot be reversed.

**In Python, line by line.**

<!-- run:024-13 -->
```python
from fractions import Fraction

A = [[1, 2], [2, 4]]


def apply(M, x):
    return [sum(M[i][j] * x[j] for j in range(len(x))) for i in range(len(M))]


v = [-2, 1]
x = [1, 1]
x_plus_v = [x[0] + v[0], x[1] + v[1]]
print("A v =", apply(A, v))
print("A x =", apply(A, x), "  A (x + v) =", apply(A, x_plus_v), "  with x + v =", x_plus_v)

for b in ([3, 6], [3, 7]):
    rows = [[Fraction(A[i][0]), Fraction(A[i][1]), Fraction(b[i])] for i in range(2)]
    multiplier = rows[1][0] / rows[0][0]
    rows[1] = [rows[1][k] - multiplier * rows[0][k] for k in range(3)]
    last = [str(value) for value in rows[1]]
    verdict = "no solution" if rows[1][2] != 0 else "infinitely many: (x, y) = (" + str(b[0]) + " - 2t, t)"
    print(f"b = {b}: after R2 <- R2 - ({multiplier}) R1 the last row is {last} -> {verdict}")

import numpy as np

try:
    np.linalg.inv(np.array(A, dtype=float))
except np.linalg.LinAlgError as e:
    print("np.linalg.inv ->", type(e).__name__ + ":", e)

good = np.array([[1.0, 2.0], [3.0, 7.0]])
print("np.linalg.solve on the invertible matrix:", np.linalg.solve(good, np.array([5.0, 17.0])))
print("np.linalg.inv  on the invertible matrix:", np.round(np.linalg.inv(good), 6).tolist())
```

<!-- out:024-13 -->
```text
A v = [0, 0]
A x = [3, 6]   A (x + v) = [3, 6]   with x + v = [-1, 2]
b = [3, 6]: after R2 <- R2 - (2) R1 the last row is ['0', '0', '0'] -> infinitely many: (x, y) = (3 - 2t, t)
b = [3, 7]: after R2 <- R2 - (2) R1 the last row is ['0', '0', '1'] -> no solution
np.linalg.inv -> LinAlgError: Singular matrix
np.linalg.solve on the invertible matrix: [1. 2.]
np.linalg.inv  on the invertible matrix: [[7.0, -2.0], [-3.0, 1.0]]
```

- `apply(A, v)` prints `[0, 0]`: v is sent to zero. The next line prints `[3, 6]` twice: x and x + v have the same output.
- The loop over `b` does one elimination step for each right-hand side, with exact fractions, and reads the last row. For `[3, 6]` it is `['0', '0', '0']` and for `[3, 7]` it is `['0', '0', '1']`.
- `verdict = ... if ... else ...` is a conditional expression: it gives the first text when the condition holds and the second otherwise.
- `np.linalg.inv` is NumPy's inverse. `np.array(A, dtype=float)` makes an array of floating-point numbers. For this singular matrix NumPy raises `LinAlgError` with the message `Singular matrix`. The documentation states that the error is raised when the matrix "is detected to be singular" (source 4); for matrices that are singular only up to rounding it may not be detected, which is the subject of the next section.
- `np.linalg.solve(good, b)` solves Ax = b for the invertible matrix and prints `[1. 2.]`. `np.linalg.inv(good)` prints the inverse found by hand; `np.round(..., 6)` rounds away the last-digit rounding of floating point.

**Common mistake.** "The matrix is singular, so the system has no solution." Whether a solution exists depends on b. The opposite slip is as common: "elimination gave a zero row, so there are infinitely many solutions", said without reading the entry after the bar.

<!-- run:024-14 -->
```python
A = [[1, 2], [2, 4]]


def grid_solutions(b):
    return [(x, y) for x in range(-4, 5) for y in range(-4, 5)
            if A[0][0] * x + A[0][1] * y == b[0] and A[1][0] * x + A[1][1] * y == b[1]]


for b in ([3, 6], [3, 7], [0, 0]):
    found = grid_solutions(b)
    print(f"b = {b}: {len(found)} solutions with whole coordinates from -4 to 4: {found}")
```

<!-- out:024-14 -->
```text
b = [3, 6]: 4 solutions with whole coordinates from -4 to 4: [(-3, 3), (-1, 2), (1, 1), (3, 0)]
b = [3, 7]: 0 solutions with whole coordinates from -4 to 4: []
b = [0, 0]: 5 solutions with whole coordinates from -4 to 4: [(-4, 2), (-2, 1), (0, 0), (2, -1), (4, -2)]
```

For b = (3, 6) the grid holds four solutions, all on the line x + 2y = 3. For b = (3, 7) it holds none. For b = (0, 0), the homogeneous system, it holds five, including (0, 0) and v = (−2, 1) and its multiples. One singular matrix, three right-hand sides, two different outcomes; none of them is "exactly one". Notice the mistake by separating two questions that the lesson's Checkpoint separates: the matrix decides whether unique reversal is possible for every right-hand side; the right-hand side decides whether this particular system is consistent.

**Why a researcher cares.** A singular square weight matrix sends some nonzero input directions exactly to zero. Processing that receives only its output cannot recover changes along those directions. An invertible matrix can strongly shrink a direction without erasing it: its inverse recovers the input in exact arithmetic but can amplify errors. For example, `diag(1, 0.001)` means `[[1, 0], [0, 0.001]]`; it sends (0, 1) to (0, 0.001), and `diag(1, 1000)` sends that back to (0, 1). Low-rank updates and attention products can deliberately restrict which directions a branch transmits; [Chapter 17](../../../tutorial/17_linear_algebra_deeper.md), section 17.3, shows that "a product through a narrow middle is low-rank", and section 17.9 derives LoRA from that fact. The vector v of this section is the simplest example of the "invisible input changes" that lesson 025 collects into the nullspace. Keep exact loss of a direction separate from strong shrinking of it.

## Exact elimination and numerical decisions differ

Exact arithmetic permits division by any nonzero pivot. Floating-point rounding can be amplified by small pivots and cancellation. **Partial pivoting** chooses a largest-magnitude available pivot in the current column. Numerical decisions also require attention to scale; treating every small number as zero can change the problem.

For example, the diagonal matrix with diagonal entries 1 and 0.001 is invertible. Its second equation divides a right-hand-side change by 0.001, amplifying that change by a factor of one thousand. Invertibility guarantees an exact unique answer; it does not guarantee low sensitivity. A residual Ax−b checks how well a candidate satisfies the equations, but a small residual alone need not imply a small solution error in a sensitive system.

### Step by step: what changes when the numbers are floating point

Until now every number was exact. This short section gives three warnings about elimination with floating-point numbers: small pivots can ruin the answer, an invertible matrix can still be very sensitive, and a small residual does not prove a small error. We make each warning concrete with a calculation.

A **floating-point number** (a Python `float`) stores about 16 significant decimal digits. Results of arithmetic are rounded to fit. Lesson 063 studies this in detail; here two facts are enough: `1e20` means 10²⁰, and in floats `1 - 1e20` is rounded to `-1e20`, because the 1 is far beyond the sixteenth digit.

The lesson names two ways that rounding can be amplified: small pivots, which Warning 1 below works through, and cancellation. **Cancellation** occurs when two nearly equal numbers are subtracted: their leading digits agree and cancel. Errors already present in the inputs can then be large relative to the small difference. Cancellation does not always cause an inaccurate answer; the difference can be exact. Snippet 024-17 shows the first case: a pivot that is 0 for the intended exact decimal inputs is computed in floats as 1 − 0.9999999999999998 ≈ 2.2 × 10⁻¹⁶ (two significant digits). Snippet 024-23 below checks a tiny pivot that is exact and nonzero.

**Say it aloud.** "Partial pivoting" means "in each column, look only at the rows at or below the pivot position (rows already used as pivot rows are not candidates), and swap the one whose entry in that column is largest in absolute value into the pivot position before eliminating." Both qualifications matter. Bringing a used row back down would destroy zeros made earlier: in `[1 100 | 101]`, `[0 1 | 1]`, at column 2 the entry 100 sits in the used row 1, and swapping it down would put a nonzero 1 back below the first pivot. And "largest" means largest size, not largest signed value: of 10⁻²⁰ and −100 the pivot is −100, which gives the multiplier 10⁻²⁰ ÷ (−100) = −10⁻²²; choosing 10⁻²⁰ because 10⁻²⁰ > −100 would give the multiplier −100 ÷ 10⁻²⁰ = −10²². The "residual" of a candidate solution x̂ ("x hat") is the vector `Ax̂ − b`, read "A x hat minus b": how far the candidate is from satisfying the equations. The "error" is `x̂ − x`, how far the candidate is from the true solution. These are different vectors, in different spaces: the residual lives with b, the error lives with x.

**How to think about it.**

1. *Is the arithmetic exact or rounded?* With `Fraction` it is exact and any nonzero pivot is safe. With floats every operation rounds, and the question becomes how much the rounding is amplified.
2. *How large is the multiplier?* multiplier = entry ÷ pivot. A pivot tiny compared with the entry to remove gives a huge multiplier. A huge multiple of one row can swamp the other row, rounding away its digits. The ratio matters; a tiny pivot alone need not give a huge multiplier.
3. *What does partial pivoting do about it?* Choosing the available pivot that is largest in absolute value keeps every multiplier at most 1 in absolute value.
4. *Is the problem itself sensitive?* Separate from the method: if a small change in b changes the true solution greatly, no method can give an accurate answer from inaccurate data.
5. *What does my check measure?* Substituting x̂ into the equations measures the residual. It does not measure the error.
6. *What is it not saying?* A small number is not a zero. The lesson's diagonal matrix with entries 1 and 0.001 is invertible; treating 0.001 as zero would change the problem.

**By hand, every step.** *Warning 1: a small pivot.* The system, with ε = 10⁻²⁰ (ε is the Greek letter epsilon, a usual name for a small positive number):

```text
εx + y = 1
 x + y = 2
```

Its exact solution is very close to x = 1, y = 1. (Subtract the first equation from the second: (1 − ε)x = 1, so x = 1/(1 − ε), which differs from 1 by about 10⁻²⁰; then y = 1 − εx.)

1. Without a swap, the pivot is ε. Multiplier for row 2: 1 ÷ ε = 10²⁰.
2. `R₂←R₂−10²⁰R₁`. Coefficient of x: 1 − 10²⁰·ε = 0. Coefficient of y: 1 − 10²⁰. Right-hand side: 2 − 10²⁰.
3. In floats, 1 − 10²⁰ is rounded to −10²⁰, and 2 − 10²⁰ is rounded to −10²⁰. The numbers 1 and 2, which are all that row 2 knew, have been rounded away.
4. Row 2 now reads −10²⁰y = −10²⁰, so y = 1.
5. Back substitution in row 1: εx + 1 = 1, so εx = 0, so x = 0.
6. The computed answer is (0, 1). The true answer is close to (1, 1). The value of x is completely wrong.
7. With a swap first (partial pivoting: of the entries ε and 1 in column 1, the larger is 1): rows `x + y = 2`, `εx + y = 1`. Multiplier: ε ÷ 1 = 10⁻²⁰. `R₂←R₂−εR₁`: coefficient of y is 1 − ε, rounded to 1; right-hand side is 1 − 2ε, rounded to 1. So y = 1. Then x + 1 = 2, so x = 1. The computed answer (1, 1) is correct to all 16 digits.
8. The system was the same in both orders. Only the order of the rows, and therefore the size of the multiplier, changed.

*Warning 2: sensitivity.* The lesson's diagonal matrix, written `diag(1, 0.001)`: this shorthand means the matrix with the listed numbers on the main diagonal and zeros everywhere else, here `[[1, 0], [0, 0.001]]`. Its equations are `1·x₁ = b₁` and `0.001·x₂ = b₂`.

9. For b = (1, 1): x₁ = 1, x₂ = 1 ÷ 0.001 = 1000.
10. Change b₂ by 0.001, to 1.001: x₂ = 1.001 ÷ 0.001 = 1001. The solution's second component changed by 1.
11. Ratio: change in solution ÷ change in data = 1 ÷ 0.001 = 1000. This is the factor of one thousand in the lesson. Nothing was rounded; the amplification belongs to the problem.

*Warning 3: residual against error.* Same matrix, b = (1, 1), true solution x = (1, 1000).

12. Take the candidate x̂ = (1, 1001). Its error is x̂ − x = (0, 1): off by a whole unit.
13. Its residual is Ax̂ − b = (1·1 − 1, 0.001·1001 − 1) = (0, 1.001 − 1) = (0, 0.001): a thousand times smaller than the error.
14. Someone who checks only the residual sees 0.001 and may accept a candidate that is wrong by 1.

**Picture.**

![Two panels with the same axis range, from −1.25 to 1.25. Left: changes made to the right-hand side b, a circle of radius 0.001, which at this scale is a single dot at the centre. Right: the resulting changes in the solution, a thin vertical curve reaching from −1 to 1.](../../figures/024_sensitivity.png)

Both panels have the same scale; that is the point of the picture. Left: forty right-hand sides were made by moving b = (1, 1) around a circle of radius 0.001. At this scale the whole circle is the dot at the centre, under the +. Right: the solutions of `diag(1, 0.001)x = b` for those forty right-hand sides, shown as changes from the original solution. The horizontal change is the same as on the left, too small to see; the vertical change is divided by 0.001, so it reaches from −1 to 1. Conclude: this matrix turns an invisible change in the data into a visible change in the answer, in one direction only. The direction that A shrinks most is the direction that solving stretches most.

**In Python, line by line.** Floats now, in plain Python, so that each rounded operation is visible; then the library solver.

<!-- run:024-15 -->
```python
def solve_2x2(rows):
    """Elimination on a 2-by-2 system in floating point, using the rows in the order given (no swap)."""
    (a, b, p), (c, d, q) = rows
    multiplier = c / a
    d2 = d - multiplier * b
    q2 = q - multiplier * p
    y = q2 / d2
    x = (p - b * y) / a
    return multiplier, d2, q2, x, y


eps = 1e-20
print("1 - 1e20 == -1e20 in floats:", 1 - 1e20 == -1e20)

m, d2, q2, x, y = solve_2x2([(eps, 1.0, 1.0), (1.0, 1.0, 2.0)])
print(f"small pivot first : multiplier {m:g}, new row 2: {d2:g} y = {q2:g}  ->  x = {x}, y = {y}")

m, d2, q2, x, y = solve_2x2([(1.0, 1.0, 2.0), (eps, 1.0, 1.0)])
print(f"rows swapped first: multiplier {m:g}, new row 2: {d2:g} y = {q2:g}  ->  x = {x}, y = {y}")

import numpy as np

A = np.array([[eps, 1.0], [1.0, 1.0]])
print("np.linalg.solve (the rows in the bad order):", np.linalg.solve(A, np.array([1.0, 2.0])).tolist())
```

<!-- out:024-15 -->
```text
1 - 1e20 == -1e20 in floats: True
small pivot first : multiplier 1e+20, new row 2: -1e+20 y = -1e+20  ->  x = 0.0, y = 1.0
rows swapped first: multiplier 1e-20, new row 2: 1 y = 1  ->  x = 1.0, y = 1.0
np.linalg.solve (the rows in the bad order): [1.0, 1.0]
```

- `solve_2x2(rows)` takes two rows `(a, b, p)` and `(c, d, q)`, meaning ax + by = p and cx + dy = q. `(a, b, p), (c, d, q) = rows` unpacks all six numbers in one statement.
- `multiplier = c / a` is "entry ÷ pivot". `d2` and `q2` are the new second row after the replacement. `y = q2 / d2`, then `x = (p - b * y) / a` is back substitution.
- The first `print` confirms the rounding fact used in the hand calculation: it prints `True`.
- With the small pivot first the multiplier is `1e+20`, the new row is `-1e+20 y = -1e+20`, and the result is `x = 0.0, y = 1.0`: step 6.
- With the rows swapped the multiplier is `1e-20`, the new row is `1 y = 1`, and the result is `x = 1.0, y = 1.0`: step 7.
- `np.linalg.solve` is given the rows in the bad order and returns `[1.0, 1.0]`. It calls LAPACK's `gesv` (source 2), which uses partial pivoting (source 3): it does the swap itself.

The second snippet covers sensitivity and the residual.

<!-- run:024-16 -->
```python
from fractions import Fraction

d = Fraction(1, 1000)                      # the second diagonal entry, exactly 0.001


def solve_diagonal(b):
    return [b[0] / 1, b[1] / d]


b = [Fraction(1), Fraction(1)]
b_changed = [Fraction(1), Fraction(1001, 1000)]
x = solve_diagonal(b)
x_changed = solve_diagonal(b_changed)
print("solution for b:", [str(v) for v in x], "  for the changed b:", [str(v) for v in x_changed])
change_in_b = b_changed[1] - b[1]
change_in_x = x_changed[1] - x[1]
print("change in b:", change_in_b, "  change in x:", change_in_x, "  amplification:", change_in_x / change_in_b)

candidate = [Fraction(1), Fraction(1001)]
residual = [1 * candidate[0] - b[0], d * candidate[1] - b[1]]
error = [candidate[0] - x[0], candidate[1] - x[1]]
print("candidate:", [str(v) for v in candidate])
print("residual A x - b:", [str(v) for v in residual], "  error:", [str(v) for v in error])

import numpy as np

A = np.diag([1.0, 0.001])
print("np.linalg.cond(A):", round(float(np.linalg.cond(A)), 6))


def length(v):
    return float(sum(c * c for c in v)) ** 0.5


change = [Fraction(0), Fraction(1, 1000)]
for start in ([Fraction(1), Fraction(1)], [Fraction(1), Fraction(0)]):
    relative_b = length(change) / length(start)
    relative_x = length(solve_diagonal(change)) / length(solve_diagonal(start))
    print("b =", [str(v) for v in start], "  relative change in x / relative change in b:", round(relative_x / relative_b, 6))
```

<!-- out:024-16 -->
```text
solution for b: ['1', '1000']   for the changed b: ['1', '1001']
change in b: 1/1000   change in x: 1   amplification: 1000
candidate: ['1', '1001']
residual A x - b: ['0', '1/1000']   error: ['0', '1']
np.linalg.cond(A): 1000.0
b = ['1', '1']   relative change in x / relative change in b: 1.414213
b = ['1', '0']   relative change in x / relative change in b: 1000.0
```

- `d = Fraction(1, 1000)` keeps 0.001 exact, so that this snippet shows sensitivity alone, with no rounding mixed in.
- `solve_diagonal(b)` divides each right-hand side by its diagonal entry. A diagonal system needs no elimination: each equation has one unknown.
- The solutions print as `['1', '1000']` and `['1', '1001']`. The change in b is `1/1000`, the change in x is `1`, and their ratio is `1000`.
- `residual` substitutes the candidate into the equations and subtracts b: `['0', '1/1000']`. `error` subtracts the true solution: `['0', '1']`.
- `np.diag([1.0, 0.001])` builds the diagonal matrix as floats. `np.linalg.cond(A)` computes its **condition number**, a single number that bounds how much a relative change in b can be amplified in x; lesson 029 defines it. For this matrix it is 1000. `round(float(...), 6)` removes rounding noise in the last digits.
- The 1000 of the hand calculation and this 1000 measure different things. The hand calculation divided the change in x by the change in b: an absolute amplification. The condition number is about **relative** changes: the length of the change divided by the length of the vector it changes, for x and for b, and then the first ratio divided by the second. (The length of a vector is the square root of the sum of its squared components, lesson 022; `length` computes it.) The last loop measures that ratio for the same change (0, 1/1000) of two right-hand sides. Because solving is linear, the change in x is `solve_diagonal(change)`, which is (0, 1). For b = (1, 1) the relative change in b is (1/1000)/√2 ≈ 7.07 × 10⁻⁴ and the relative change in x is 1/√1000001 ≈ 1.00 × 10⁻³ (three significant digits kept), a ratio of only about 1.414. For b = (1, 0) the solution is (1, 0), and the ratio is (1/1)/((1/1000)/1) = 1000 exactly: the bound is reached. For this diagonal matrix the two 1000s agree because A stretches no vector by more than 1 (its larger diagonal entry), so the absolute amplification of solving, 1/0.001 = 1000, is also the largest relative one.

**Common mistake.** Treating `pivot != 0` as proof that a floating-point pivot is reliable. The two rows below have the same left-hand side for exact decimal inputs, because 0.1 + 0.2 = 0.3, but their right-hand sides are 1 and 2. Subtracting the first equation from the second gives `0 = 1`. The exact coefficient matrix is singular and the exact system is inconsistent. In floats `0.1 + 0.2` is not equal to `0.3`.

<!-- run:024-17 -->
```python
from fractions import Fraction

a = 0.1 + 0.2
print("0.1 + 0.2 == 0.3:", a == 0.3, "   0.1 + 0.2 =", repr(a))

rows = [(a, 1.0, 1.0), (0.3, 1.0, 2.0)]        # exactly: 0.3x + y = 1 and 0.3x + y = 2
(p, q, r), (s, t, u) = rows
multiplier = s / p
new_pivot = t - multiplier * q
new_right = u - multiplier * r
print("multiplier:", multiplier, "  new pivot:", new_pivot, "  == 0?", new_pivot == 0)
y = new_right / new_pivot
x = (r - q * y) / p
print("the 'solution' in floats: x =", x, " y =", y)

exact_pivot = Fraction(1) - (Fraction(3, 10) / (Fraction(1, 10) + Fraction(2, 10))) * Fraction(1)
exact_right = Fraction(2) - (Fraction(3, 10) / (Fraction(1, 10) + Fraction(2, 10))) * Fraction(1)
print("with exact fractions: new pivot =", exact_pivot, "  new right-hand side =", exact_right, " -> row [0 0 | 1]")
```

<!-- out:024-17 -->
```text
0.1 + 0.2 == 0.3: False    0.1 + 0.2 = 0.30000000000000004
multiplier: 0.9999999999999998   new pivot: 2.220446049250313e-16   == 0? False
the 'solution' in floats: x = -1.5011998757901652e+16  y = 4503599627370497.0
with exact fractions: new pivot = 0   new right-hand side = 1  -> row [0 0 | 1]
```

In floats the new pivot is about 2.2 × 10⁻¹⁶, not zero, and the program divides by it. The printed "solution" has entries of size 10¹⁵ and 10¹⁶: enormous numbers produced by rounding the inputs of an exact decimal system with no solution (the exact computation gives `[0 0 | 1]`). Here the exact calculation establishes that rounding created the pivot. Its size alone would not establish that: a pivot fifteen or sixteen orders of magnitude smaller than the original entries can be nonzero in exact arithmetic. Compare its size with the input scale and uncertainty; a tiny pivot is a reason to investigate sensitivity, not proof that it should be zero. A fixed cutoff such as "below 10⁻¹² means zero" can change the problem. Lesson 029 develops condition numbers and numerical-rank thresholds; lesson 068 studies pivoting.

For an exact counterexample to "tiny means rounding noise", set ε = 2⁻⁵⁰ and take `A = [[1, 1], [1, 1 + ε]]`. Subtract row 1 from row 2: 1 − 1 = 0 and (1 + ε) − 1 = ε. Both pivots, 1 and ε, are nonzero, so A is invertible. This subtraction is exact even in Python floats, as the next snippet checks against fractions.

**In Python, line by line.** Check the stored inputs as well as their difference; a small printed decimal alone cannot tell us whether rounding occurred.

<!-- run:024-23 -->
```python
from fractions import Fraction

epsilon = Fraction(1, 2**50)
lower_right = 1.0 + float(epsilon)
pivot = lower_right - 1.0
print("epsilon:", epsilon)
print("stored inputs exact:", Fraction(1.0) == 1, Fraction(lower_right) == 1 + epsilon)
print("float pivot:", repr(pivot))
print("subtraction exact:", Fraction(pivot) == epsilon, "  nonzero:", pivot != 0)
```

<!-- out:024-23 -->
```text
epsilon: 1/1125899906842624
stored inputs exact: True True
float pivot: 8.881784197001252e-16
subtraction exact: True   nonzero: True
```

- `epsilon` holds the exact rational number 2⁻⁵⁰. Say "one divided by two to the fiftieth power".
- `lower_right` forms the matrix's lower-right entry in floating point; `pivot` subtracts 1 from it, as the row operation does.
- `Fraction` of a float preserves that float's exact stored value (source 1), so the equality checks test exact representation, not agreement of rounded displays.
- The last two lines print the pivot and check that it is exactly ε and is nonzero. Cancellation occurred without an error in this subtraction.

**Why a researcher cares.** Every number in a training run is a float, so all three warnings apply daily. The sensitivity of a matrix is measured by its condition number; [Chapter 17](../../../tutorial/17_linear_algebra_deeper.md), section 17.8 "Norms and conditioning", measures it for a real GPT-2 weight matrix and explains what a large value does to gradient descent, and the `conditioning` program in [`code/math/math2.py`](../../../code/math/math2.py) (line 174 onward) is this section's diagonal example with 10⁻⁵ in place of 0.001. [Math 2, linear algebra](../../../tutorial/00_math_foundations_2_linear_algebra.md), unit 29, states the residual warning in one line: "A small residual can hide large input error." The research version of that warning: a loss that is close to zero says the equations are nearly satisfied; it does not say the parameters are close to the right ones.

## Python calculator experiment

Predict each row state. `Fraction` performs exact arithmetic. Each list contains coefficients and its right-hand side. Comprehensions construct new rows from old entries; assignments execute in sequence. The code demonstrates this system with chosen pivots, rather than providing a general solver.

```python
from fractions import Fraction

r1 = [Fraction(value) for value in (1, 1, 1, 6)]
r2 = [Fraction(value) for value in (2, 3, 1, 11)]
r3 = [Fraction(value) for value in (1, -1, 2, 5)]
r2 = [r2[j] - 2 * r1[j] for j in range(4)]
r3 = [r3[j] - r1[j] for j in range(4)]
r3 = [r3[j] + 2 * r2[j] for j in range(4)]
z = r3[3] / r3[2]
y = (r2[3] - r2[2] * z) / r2[1]
x = (r1[3] - r1[1] * y - r1[2] * z) / r1[0]
print(" ".join(str(value) for value in r3))
print(x, y, z)
print(x + y + z == 6)
print(2 * x + 3 * y + z == 11)
print(x - y + 2 * z == 5)
```

Expect `0 0 -1 -3`, `1 2 3`, and three lines containing `True`. Explain aloud why all three original checks matter. As a boundary check, replace the whole second equation by twice the first: its eliminated row becomes zero, so the displayed division by its pivot is no longer valid. A general solver must branch on such cases.

### Step by step: the lesson's own program, one line at a time

The program above solves the 3-by-3 example with three row replacements and three back-substitution formulas, all written out by hand for this one system. We read it line by line, print the state the lesson asks you to predict, and run the boundary check from the lesson's last paragraph.

**Say it aloud.** Read `r2 = [r2[j] - 2 * r1[j] for j in range(4)]` as "r two becomes the list, for j from zero to three, of r two at j minus two times r one at j": the operation `R₂←R₂−2R₁`, applied to all four entries. Read `z = r3[3] / r3[2]` as "z is the right-hand side of row three divided by its pivot."

**How to think about it.**

1. *What does each name hold, and when?* `r1`, `r2`, `r3` hold the current rows. Each assignment replaces a row by a new list; the name then refers to the new row. The order of the statements matters: the third replacement uses the `r2` produced by the first.
2. *Which positions are coefficients and which is the right-hand side?* Positions 0, 1, 2 are the coefficients of x, y, z. Position 3 is the right-hand side. `range(4)` covers all four, so every operation acts on the whole row.
3. *Where could it fail?* At each division: by `r3[2]`, by `r2[1]`, by `r1[0]`. These are the three pivots. The program assumes they are nonzero.
4. *What is it not?* It is not a solver. It has no swap, no test for a zero pivot, and its multipliers 2, 1 and −2 are typed in for this one system.

**In Python, line by line.** The lesson's program with the row states printed after each operation and each back-substitution step printed separately.

<!-- run:024-18 -->
```python
from fractions import Fraction


def text(row):
    return "[" + " ".join(f"{str(v):>3}" for v in row[:3]) + " |" + f"{str(row[3]):>3} ]"


r1 = [Fraction(value) for value in (1, 1, 1, 6)]
r2 = [Fraction(value) for value in (2, 3, 1, 11)]
r3 = [Fraction(value) for value in (1, -1, 2, 5)]
print("start:              ", text(r1), text(r2), text(r3))

r2 = [r2[j] - 2 * r1[j] for j in range(4)]
print("after R2 <- R2 - 2R1:", text(r1), text(r2), text(r3))
r3 = [r3[j] - r1[j] for j in range(4)]
print("after R3 <- R3 - R1: ", text(r1), text(r2), text(r3))
r3 = [r3[j] + 2 * r2[j] for j in range(4)]
print("after R3 <- R3 + 2R2:", text(r1), text(r2), text(r3))

z = r3[3] / r3[2]
print(f"z = {r3[3]} / {r3[2]} = {z}")
y = (r2[3] - r2[2] * z) / r2[1]
print(f"y = ({r2[3]} - ({r2[2]})({z})) / {r2[1]} = {y}")
x = (r1[3] - r1[1] * y - r1[2] * z) / r1[0]
print(f"x = ({r1[3]} - ({r1[1]})({y}) - ({r1[2]})({z})) / {r1[0]} = {x}")

print(" ".join(str(value) for value in r3))
print(x, y, z)
print(x + y + z == 6)
print(2 * x + 3 * y + z == 11)
print(x - y + 2 * z == 5)
```

<!-- out:024-18 -->
```text
start:               [  1   1   1 |  6 ] [  2   3   1 | 11 ] [  1  -1   2 |  5 ]
after R2 <- R2 - 2R1: [  1   1   1 |  6 ] [  0   1  -1 | -1 ] [  1  -1   2 |  5 ]
after R3 <- R3 - R1:  [  1   1   1 |  6 ] [  0   1  -1 | -1 ] [  0  -2   1 | -1 ]
after R3 <- R3 + 2R2: [  1   1   1 |  6 ] [  0   1  -1 | -1 ] [  0   0  -1 | -3 ]
z = -3 / -1 = 3
y = (-1 - (-1)(3)) / 1 = 2
x = (6 - (1)(2) - (1)(3)) / 1 = 1
0 0 -1 -3
1 2 3
True
True
True
```

- `[Fraction(value) for value in (1, 1, 1, 6)]` converts each whole number of the tuple to an exact fraction and collects them in a list: one augmented row.
- `text(row)` formats a row with a bar before its last entry; it is only for printing.
- `r2 = [r2[j] - 2 * r1[j] for j in range(4)]`: the right side is computed completely, using the old `r2`, and only then is the name `r2` attached to the new list. The printed state shows row 2 as `[0 1 -1 | -1]`.
- `r3 = [r3[j] - r1[j] for j in range(4)]` gives `[0 -2 1 | -1]`.
- `r3 = [r3[j] + 2 * r2[j] for j in range(4)]` uses the **new** `r2` and gives `[0 0 -1 | -3]`. If this line were moved above the first replacement, it would add twice the original row 2 and the zero in column 1 would be lost.
- `z = r3[3] / r3[2]` is −3 ÷ −1 = 3. `y = (r2[3] - r2[2] * z) / r2[1]` is (−1 − (−1)(3)) ÷ 1 = 2. `x = (r1[3] - r1[1] * y - r1[2] * z) / r1[0]` is (6 − 2 − 3) ÷ 1 = 1.
- The last five `print` lines are the lesson's own, unchanged: they print `0 0 -1 -3`, `1 2 3` and `True` three times, as the lesson says to expect.

Why all three original checks matter: each row operation was typed by hand. A wrong multiplier in the first operation can spoil row 2 and, through it, row 3, while the first equation still holds. Checking every original equation tests the whole candidate. It does not certify every operation: a mistaken transformation can leave this candidate valid while losing or gaining other solutions.

**Common mistake.** Running a hand-coded elimination on a system it was not written for. The lesson's boundary check: replace the second equation by twice the first.

<!-- run:024-19 -->
```python
from fractions import Fraction

r1 = [Fraction(value) for value in (1, 1, 1, 6)]
r2 = [Fraction(value) for value in (2, 2, 2, 12)]      # twice the first equation
r3 = [Fraction(value) for value in (1, -1, 2, 5)]
r2 = [r2[j] - 2 * r1[j] for j in range(4)]
r3 = [r3[j] - r1[j] for j in range(4)]
print("row 2 after R2 <- R2 - 2R1:", [str(v) for v in r2])
print("row 3 after R3 <- R3 - R1: ", [str(v) for v in r3])
r3 = [r3[j] + 2 * r2[j] for j in range(4)]
try:
    z = r3[3] / r3[2]
    y = (r2[3] - r2[2] * z) / r2[1]
    print("y =", y)
except ZeroDivisionError as e:
    print("back substitution ->", type(e).__name__ + ":", e)

print("what a solver must do instead: row 2 is all zeros, so swap it below row 3;")
print("row 3 says -2y + z = -1; z has no pivot and is free; x and y are pivot variables.")
t = Fraction(3)
y = (-1 - t) / -2
x = 6 - y - t
print("one member of the family, with z = 3: (x, y, z) =", (str(x), str(y), str(t)),
      " checks:", x + y + t == 6, 2 * x + 2 * y + 2 * t == 12, x - y + 2 * t == 5)
```

<!-- out:024-19 -->
```text
row 2 after R2 <- R2 - 2R1: ['0', '0', '0', '0']
row 3 after R3 <- R3 - R1:  ['0', '-2', '1', '-1']
back substitution -> ZeroDivisionError: Fraction(1, 0)
what a solver must do instead: row 2 is all zeros, so swap it below row 3;
row 3 says -2y + z = -1; z has no pivot and is free; x and y are pivot variables.
one member of the family, with z = 3: (x, y, z) = ('1', '2', '3')  checks: True True True
```

Row 2 becomes `[0, 0, 0, 0]`. The program does not notice. The third replacement adds twice a zero row, which changes nothing; `z` is then computed from row 3 as (−1) ÷ 1 = −1, and the next line divides by `r2[1]`, which is zero: `ZeroDivisionError`. And even the `z` it computed was not justified: with only two real equations for three unknowns, z is not determined. The correct reading is in the last lines: the zero row is no constraint; the remaining rows `x + y + z = 6` and `−2y + z = −1` have pivots for x and y; z is free. With z = 3 that gives y = 2 and x = 1, and other values of z give other solutions. Notice the failure before it happens by testing each pivot before dividing. The repair is the general routine of the section on free variables, which branches on exactly these cases.

**Why a researcher cares.** The difference between this program and a solver is the difference between a script that reproduces one result and a tool that can be trusted on new inputs: the script encodes assumptions (nonzero pivots, a fixed size, fixed multipliers) that held for the case it was written for and are checked nowhere. Much research code starts as the first kind. The habit this section trains is to ask of any numerical code, "which divisions does it perform, and what guarantees each divisor is nonzero and not tiny?" The repository's `elimination` program in [`code/math/math2.py`](../../../code/math/math2.py) (line 83 onward) has the same hand-coded form, on purpose, for the same teaching reason; `numpy.linalg.solve` is the tool.

## Mental model

Elimination rewrites constraints reversibly until their consequences can be read. Pivots determine some variables, free variables expose remaining choices, and contradictions rule out every choice. An inverse reverses a square map for all outputs. The balance picture works only when the operation preserves information; erasing an equation or dividing by zero breaks that requirement.

## Speaking the language

Read Ax=b as “the matrix A maps the unknown vector x to the specified vector b.” Say “augmented row,” “nonzero pivot,” “free variable,” “consistent,” and “singular.” Read `R₃←R₃+2R₂` as a row replacement instruction. Distinguish a zero row, a zero pivot candidate, and a nonzero right-hand side attached to zero coefficients.

## Translation practice

“Replace row two by row two minus three times row one” becomes `R₂←R₂−3R₁`, or Python `[r2[j] - 3*r1[j] for j in range(len(r1))]` assigned back to r2. Repair “a zero row means no solution”: `[0...0|0]` imposes no constraint, whereas `[0...0|1]` proves inconsistency.

## Exercises

1. Solve `x+2y=7`, `3x+5y=18` by elimination and check the original equations.
2. Solve `y=2`, `x+y=5`, explaining why a row swap is useful.
3. Describe all solutions of `x−y+2z=4`, `2x−2y+4z=8` with two real parameters.
4. Change the last right-hand side in question 3 to nine. Give the contradictory eliminated row.
5. Is `[[0,1],[1,0]]` invertible? Find its inverse and describe its action.
6. Verify that `[[2,1],[1,1]]` has inverse `[[1,−1],[−1,2]]`. Use it to solve Ax=(5,3).
7. Give a nonzero vector proving `[[2,−1],[4,−2]]` is singular. Explain why this does not mean every associated right-hand side has no solution.
8. Why does multiplying an equation by zero fail as an equivalence operation? Give a one-equation counterexample.

## Worked solutions

1. Subtract three times the first equation from the second: −y=−3, so y=3 and x=1. Checks: 1+6=7 and 3+15=18.
2. Put x+y=5 first to obtain a pivot in the x column, followed by y=2. Back substitution gives x=3. The initially absent x coefficient was not evidence of inconsistency.
3. Let y=s,z=t. Then x=4+s−2t, so all solutions are `(4+s−2t,s,t)` for s,t∈ℝ. The second equation adds no restriction.
4. Subtract twice the first row from the second to obtain `[0 0 0 | 1]`, or 0=1. There is no solution.
5. It swaps coordinates. Applying it twice returns every vector, so its inverse is itself; the product is I₂.
6. Both matrix products equal I₂: their diagonal entries are one and off-diagonal entries zero. Multiplying the inverse by (5,3) gives `(5−3,−5+6)=(2,1)`. Original outputs are five and three.
7. v=(1,2) gives zero in both rows. The system with right-hand side zero has at least the solutions 0 and v, while a right-hand side such as (0,1) is inconsistent. Singularity prevents unique reversal for all outputs.
8. The equation x=1 restricts x to one. Multiplying by zero gives 0=0, which allows every real x. The original implies the new equation, but the new equation does not imply the original.

## Checkpoint

Explain why a square system can have an inverse only when every unknown has a pivot after elimination. Then compare `x+y=2`, `2x+2y=4` with `x+y=2`, `2x+2y=5`: the first has `(t,2−t)` for all real t, while the second is inconsistent. Both use the same singular coefficient matrix. The right-hand side determines consistency; the matrix determines whether unique reversal is possible for every right-hand side.

[Previous lesson](023_matrices_and_linear_maps.md) · [Next lesson](025_spaces_bases_rank_and_nullspace.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

When a linear system, an inverse, or a "solve" appears in a paper or in code, ask these in order.

1. **What are A, x and b, and which is unknown?** State the shape of A: how many equations, how many unknowns.
2. **Is every operation I apply reversible, and applied to the whole row?** If not, what did it lose?
3. **Before dividing: is the pivot nonzero?** In floats: is it small compared with the numbers it came from?
4. **After elimination: is there a row `[0 ... 0 | nonzero]`?** If yes, there is no solution, and nothing else matters.
5. **Which coefficient columns have pivots and which are free?** After consistency is checked, no free coefficient column means one solution; a free coefficient column means infinitely many.
6. **Did I check the candidate in the original equations, all of them?**
7. **Is the matrix square, and does it have a pivot in every column?** Only then does an inverse exist.
8. **Do I need the inverse, or only the solution of one system?** Usually the solution: call a solver.
9. **Is the arithmetic exact or floating point?** If floating point: how sensitive is the problem, and does my check measure the residual or the error?

### Where this lives in real systems

Each pointer below was opened and checked on 2026-12-08.

- The same 3-by-3 elimination with NumPy rows: the `elimination` program in [`code/math/math2.py`](../../../code/math/math2.py) (line 83 onward), explained in [Math 2, linear algebra](../../../tutorial/00_math_foundations_2_linear_algebra.md), unit 14 "Elimination and systems".
- This lesson's 2-by-2 inverse, verified from both sides and then replaced by a call to `np.linalg.solve`: the `inverse` program in the same file (line 78 onward) and unit 13 "Inverses and their limits".
- Sensitivity of a diagonal system, with the condition number: the `conditioning` program in the same file (line 174 onward) and unit 29 "Conditioning and numerical rank".
- The linear system behind least squares, `XᵀXw = Xᵀy`: [Classical machine learning foundations](../../../tutorial/00_classical_ml_foundations.md), section 3.
- Rank, the nullspace, deliberately singular (low-rank) weight matrices and the condition number of a real GPT-2 weight matrix: [Chapter 17](../../../tutorial/17_linear_algebra_deeper.md), sections 17.2, 17.3, 17.8 and 17.9.
- What `numpy.linalg.solve` does: it calls LAPACK's `gesv` (source 2), which factors the matrix by "LU decomposition with partial pivoting and row interchanges" (source 3): the row replacements and swaps of this lesson, in floating point.

### A small investigation

**Question.** The lesson says "a small residual alone need not imply a small solution error in a sensitive system". How badly can a residual mislead?

**Prediction, written before running.** A plausible working rule: "if every component of the residual Ax̂ − b is below 10⁻⁶ in absolute value, then every component of the candidate x̂ is within 10⁻³ of the true solution." I predict the rule holds for the family of systems below.

**Method.** Take `A = [[1, 1], [1, 1 + ε]]` and `b = (2, 2 + ε)` for ε = 10⁻¹, 10⁻², …, 10⁻⁸. For every ε > 0 the true solution is x = (1, 1): the first equation gives 1 + 1 = 2, the second 1 + (1 + ε) = 2 + ε. Use one fixed wrong candidate, x̂ = (2, 0). Compute its residual and its error with exact fractions, so that no rounding is involved. As a control, do the same for the identity matrix with b = (1, 1).

**Criterion, decided before running.** One value of ε with residual below 10⁻⁶ in every component and an error of 10⁻³ or more in some component refutes the rule.

<!-- run:024-20 -->
```python
from fractions import Fraction


def apply(A, x):
    return [sum(A[i][j] * x[j] for j in range(2)) for i in range(2)]


true_x = [Fraction(1), Fraction(1)]
candidate = [Fraction(2), Fraction(0)]
error = max(abs(candidate[i] - true_x[i]) for i in range(2))
print("candidate (2, 0); true solution (1, 1); largest error component:", error)

refuted_at = []
for k in range(1, 9):
    eps = Fraction(1, 10 ** k)
    A = [[Fraction(1), Fraction(1)], [Fraction(1), 1 + eps]]
    b = [Fraction(2), 2 + eps]
    assert apply(A, true_x) == b
    residual = max(abs(value - b[i]) for i, value in enumerate(apply(A, candidate)))
    rule_applies = residual < Fraction(1, 10 ** 6)
    if rule_applies and error >= Fraction(1, 1000):
        refuted_at.append(k)
    print(f"eps = 1e-{k}:  largest residual component = {float(residual):.0e}   below 1e-6: {rule_applies}")
print("the rule is refuted for eps = 1e-k with k in", refuted_at)

identity = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]]
residual_identity = max(abs(value - 1) for value in apply(identity, candidate))
print("control, A = I and b = (1, 1): largest residual component =", residual_identity, "  largest error component =", error)
```

<!-- out:024-20 -->
```text
candidate (2, 0); true solution (1, 1); largest error component: 1
eps = 1e-1:  largest residual component = 1e-01   below 1e-6: False
eps = 1e-2:  largest residual component = 1e-02   below 1e-6: False
eps = 1e-3:  largest residual component = 1e-03   below 1e-6: False
eps = 1e-4:  largest residual component = 1e-04   below 1e-6: False
eps = 1e-5:  largest residual component = 1e-05   below 1e-6: False
eps = 1e-6:  largest residual component = 1e-06   below 1e-6: False
eps = 1e-7:  largest residual component = 1e-07   below 1e-6: True
eps = 1e-8:  largest residual component = 1e-08   below 1e-6: True
the rule is refuted for eps = 1e-k with k in [7, 8]
control, A = I and b = (1, 1): largest residual component = 1   largest error component = 1
```

**Result.** The prediction is wrong. The candidate (2, 0) is off by 1 in each component for every ε, while its largest residual component equals ε. For ε = 10⁻⁷ and ε = 10⁻⁸ the residual is below 10⁻⁶ and the error is 1, a thousand times the 10⁻³ the rule promised. For the identity matrix the residual and the error are the same size (both 1), so there the rule would have been safe. The reason is visible in the numbers: the error of this candidate, (1, −1), points along a direction that A almost sends to zero, since A(1, −1) = (0, −ε). The residual can be small despite a large error along a direction the matrix strongly shrinks. As ε goes to 0 the matrix approaches the singular `[[1, 1], [1, 1]]`, for which (1, −1) is sent exactly to zero and the candidate would be a second true solution.

**What would have changed my mind.** If the residual of the wrong candidate had stayed at or above 10⁻⁶ for every ε, the rule would have survived this test (and would still be unproved). What the experiment does not show: it uses one family of matrices and one candidate whose error is strongly shrunk by the matrix. It does not identify the worst direction or say how large errors typically are. At ε = 1/10, error (1, −1) has largest component 1 and gives residual (0, −1/10). Error (1, −20/21) has the same largest component 1, but its residual is (1/21, −1/21): 1 − 20/21 = 1/21 and 1 − (11/10)(20/21) = −1/21. Its largest residual component is 1/21 < 1/10. Thus the tested direction is not the worst even for the experiment's chosen measurement.

**Repairing the rule, every step.** The rule compares absolute components, so it needs an absolute amplification factor. Assume A is invertible, x is the true solution, e = x̂ − x is the error, and r = Ax̂ − b is the residual.

1. Since b = Ax, subtract to get r = Ax̂ − Ax = A(x̂ − x) = Ae, using linearity.
2. Multiply by A⁻¹: e = A⁻¹r. Write B = A⁻¹. Component i is `e_i = Σ_j B_ij r_j`.
3. Let R be the largest absolute component of r. The triangle inequality gives `|e_i| ≤ Σ_j |B_ij| |r_j| ≤ (Σ_j |B_ij|) R`.
4. Let K be the largest absolute row sum of B: add the absolute entries in each row, then take the largest sum. Every component error is at most KR. Say: "largest absolute error is at most inverse amplification times largest absolute residual."
5. To guarantee every component error is below 10⁻³, require KR < 10⁻³. A residual cutoff alone does not give that guarantee without a bound on K.

The **condition number** compares relative quantities. For the same largest-component measure, put H equal to the largest absolute row sum of A. Its matching condition number is κ∞ = HK, read "kappa infinity equals H times K"; the subscript ∞ names this choice of measure. For nonzero b and x, the conversion has two steps. First divide the absolute error bound by the largest absolute component of x. Next use `largest |b| ≤ H × largest |x|`, which follows from b = Ax by the same row-sum bound. Dividing this inequality by the positive product `largest |b| × largest |x|` gives `1 / largest |x| ≤ H / largest |b|`. Substitute that upper bound to obtain:

```text
largest |error component| / largest |true solution component|
    ≤ κ∞ × largest |residual component| / largest |right-hand-side component|.
```

Say "relative error is at most condition number times relative residual." NumPy's default condition number uses Euclidean lengths instead; `p=np.inf` selects the row-sum version (source 5). Keep the same measure throughout a bound.

**In Python, line by line.** A scaled identity shows why the conversion to relative quantities matters.

<!-- run:024-24 -->
```python
from fractions import Fraction

scale = Fraction(1, 10**8)
true_x = [Fraction(1), Fraction(1)]
candidate = [Fraction(2), Fraction(1)]
b = [scale * value for value in true_x]
residual = [scale * candidate[i] - b[i] for i in range(2)]
error = [candidate[i] - true_x[i] for i in range(2)]
K = 1 / scale                 # each inverse row has one nonzero entry
H = scale                     # each original row has one nonzero entry
R = max(abs(value) for value in residual)
print("residual:", [str(value) for value in residual])
print("error:", [str(value) for value in error])
print("inverse amplification K:", K, "  condition number H*K:", H * K)
print("absolute error bound K*R:", K * R)
print("relative residual:", R / max(abs(value) for value in b))
```

<!-- out:024-24 -->
```text
residual: ['1/100000000', '0']
error: ['1', '0']
inverse amplification K: 100000000   condition number H*K: 1
absolute error bound K*R: 1
relative residual: 1
```

- `scale` defines A = 10⁻⁸I₂. `b` is A applied to the true solution (1, 1).
- `residual` compares the candidate's output with b; `error` compares the candidate with the true input.
- `K` is 10⁸, H is 10⁻⁸, and their product is 1. The absolute residual is tiny, but multiplying it by K gives the correct absolute error bound, 1.
- Dividing the residual size by the size of b gives a relative residual of 1. A condition number of 1 is consistent with an error of this relative size; it does not make a tiny absolute residual sufficient.

### Say it in one minute

Speak this from memory, then in your own words.

"A linear system is one equation Ax equals b: A holds the coefficients, x the unknowns, b the required outputs, and a solution has to satisfy every row. I write the augmented matrix and apply three row operations: swap two rows, multiply a row by a nonzero number, or add a multiple of one row to another. Each can be undone, so the solution set never changes. Elimination uses them to create zeros below a pivot in each column, swapping when the pivot position holds a zero, and then back substitution solves from the last row upward. The reduced matrix tells me the outcome: a row of zeros with a nonzero right-hand side means no solution; otherwise a pivot in every coefficient column means exactly one solution, and a coefficient column without a pivot is a free variable and means infinitely many. (The column after the bar is never a pivot column in a consistent system and is never a free variable.) A square matrix has an inverse exactly when elimination finds a pivot in every column; I get the inverse by reducing A next to the identity. If a nonzero vector is sent to zero, the matrix is singular: two inputs share an output and reversal is impossible. In floating point I pivot on the available entry of the column, at or below the pivot position, with the largest absolute value; I do not trust a tiny pivot, and I remember that a small residual does not prove a small error."

## More practice, fully worked

The problems go from routine to hard. Try each on paper before reading its solution. The last snippet of this section checks every numerical answer with exact fractions.

**Problem 1 (by hand, routine).** Solve `2x + y = 5`, `x − y = 1` by elimination. Write the augmented matrix after each operation and check the answer.

*Solution.*

1. Augmented matrix: `[2 1 | 5]`, `[1 −1 | 1]`.
2. Column 1: pivot 2 in row 1. Row 2 has 1 under it. Multiplier: 1 ÷ 2 = 1/2. Operation: `R₂←R₂−(1/2)R₁`.
3. (1/2)R₁ = `[1 1/2 | 5/2]`. Subtract from R₂: 1 − 1 = 0; −1 − 1/2 = −3/2; 1 − 5/2 = −3/2. New R₂ = `[0 −3/2 | −3/2]`.
4. Matrix: `[2 1 | 5]`, `[0 −3/2 | −3/2]`.
5. Back substitution. Row 2: (−3/2)y = −3/2. Divide both sides by −3/2: y = 1.
6. Row 1: 2x + y = 5. Substitute y = 1: 2x + 1 = 5, so 2x = 4, so x = 2.
7. Check in the original equations: 2·2 + 1 = 5 and 2 − 1 = 1.

**Problem 2 (by hand, needs a swap).** Solve

```text
     2y + z = 7
x +  y + z = 6
2x + y − z = 1.
```

*Solution.*

1. Fix the order x, y, z and write the zero coefficient: `[0 2 1 | 7]`, `[1 1 1 | 6]`, `[2 1 −1 | 1]`.
2. Column 1: the entry in row 1 is 0. It cannot be a pivot. Row 2 has a 1 in column 1. Swap: `R₁↔R₂`.

```text
[1  1   1 | 6]
[0  2   1 | 7]
[2  1  −1 | 1]
```

3. Pivot 1 in row 1. Row 2 already has 0 under it: nothing to do. Row 3 has 2. Multiplier: 2 ÷ 1 = 2. `R₃←R₃−2R₁`: 2 − 2 = 0; 1 − 2 = −1; −1 − 2 = −3; 1 − 12 = −11. New R₃ = `[0 −1 −3 | −11]`.

```text
[1   1   1 |   6]
[0   2   1 |   7]
[0  −1  −3 | −11]
```

4. Column 2: pivot 2 in row 2. Row 3 has −1 under it. Multiplier: (−1) ÷ 2 = −1/2. Operation: `R₃←R₃−(−1/2)R₂`, which is `R₃←R₃+(1/2)R₂`.
5. (1/2)R₂ = `[0 1 1/2 | 7/2]`. Add to R₃: 0 + 0 = 0; −1 + 1 = 0; −3 + 1/2 = −5/2; −11 + 7/2 = −15/2. New R₃ = `[0 0 −5/2 | −15/2]`.

```text
[1  1    1  |    6 ]
[0  2    1  |    7 ]
[0  0  −5/2 | −15/2]
```

6. Back substitution. Row 3: (−5/2)z = −15/2. Divide by −5/2: z = (−15/2) ÷ (−5/2) = 3.
7. Row 2: 2y + z = 7. Substitute z = 3: 2y = 4, so y = 2.
8. Row 1: x + y + z = 6. Substitute: x + 2 + 3 = 6, so x = 1.
9. Check in the original equations: 2·2 + 3 = 7; 1 + 2 + 3 = 6; 2·1 + 2 − 3 = 1.

**Problem 3 (find and repair the error).** A solution sheet solves `x + 2y = 5`, `3x + 4y = 6` like this: "`R₂←R₂−3R₁` gives `[0 −2 | 6]`, so y = −3 and x = 5 − 2(−3) = 11." Find the error, show how a check would have caught it, and give the correct solution.

*Solution.*

1. Recompute the operation on the whole row. 3R₁ = `[3 6 | 15]`. R₂ − 3R₁: 3 − 3 = 0; 4 − 6 = −2; 6 − 15 = −9. The correct new row is `[0 −2 | −9]`.
2. The sheet has 6 after the bar: the right-hand side was not changed. The operation was applied to the coefficients and not to the entire row.
3. How a check catches it: substitute the sheet's answer (11, −3) into the original equations. Equation 1: 11 + 2·(−3) = 5. True. Equation 2: 3·11 + 4·(−3) = 33 − 12 = 21, and 21 ≠ 6. False. The first equation alone would not have exposed the error, because row 1 was never touched; this is why every original equation is checked.
4. Correct solution: −2y = −9, so y = 9/2. Then x + 2·(9/2) = 5, so x + 9 = 5, so x = −4.
5. Check: −4 + 2·(9/2) = −4 + 9 = 5 and 3·(−4) + 4·(9/2) = −12 + 18 = 6.

**Problem 4 (explain aloud).** Explain to a colleague, without writing anything, why adding a multiple of one row to another preserves the solution set, and why multiplying a row by zero cannot guarantee this.

*Model answer.* "Each row is an equation. Suppose a vector satisfies all the equations. If I add three times equation one to equation two, both sides of equation two change by the same amount, because the two sides of equation one are equal for that vector. So the vector satisfies the new equation two as well. That shows no solution is lost. Now the other direction: I can undo the operation by subtracting three times equation one from the new equation two, and equation one is still there to subtract. So any vector that satisfies the new system also satisfies the old one, and no solution was gained. The two systems have exactly the same solutions. Multiplying a row by zero has no inverse row operation. The row becomes zero equals zero, so its constraint is erased. The original system implies the new one, but the reverse implication can fail: extra vectors may now qualify. If the remaining equations already imply the erased one, the solution set stays the same. That special case does not make zero-scaling a valid general equivalence operation."

For the special case, take `x + y = 2` and `2x + 2y = 4`. Zeroing row 2 leaves `x + y = 2` and `0 = 0`. Both systems have exactly (t, 2 − t) for real t: the erased equation follows because 2t + 2(2 − t) = 4. Compare the earlier nonredundant example, where zeroing row 2 admitted (−4, 4).

Things a good spoken answer contains: "each row is an equation"; both directions (no solution lost, none gained); the role of the unchanged row in undoing; the word "reversible" or "undo"; a concrete statement of what the zero-multiplied row says.

**Problem 5 (coding).** Write a function `inverse(A)` that returns the exact inverse of a square matrix given as a list of rows, by Gauss–Jordan elimination on `[A | I]` with `Fraction`, swapping rows when a pivot position holds zero, and raising `ValueError` when the matrix is singular. Test it on `[[1, 2], [3, 7]]`, on `[[0, 1], [1, 0]]` (which needs a swap), on the lesson's 3-by-3 coefficient matrix (then use the inverse to solve the system), and on the singular `[[1, 2], [2, 4]]`.

*Solution.*

<!-- run:024-21 -->
```python
from fractions import Fraction


def inverse(A):
    """Exact inverse of a square matrix by Gauss-Jordan elimination on [A | I]."""
    n = len(A)
    if any(len(row) != n for row in A):
        raise ValueError("the matrix is not square")
    M = [[Fraction(v) for v in A[i]] + [Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    for col in range(n):
        candidates = [r for r in range(col, n) if M[r][col] != 0]
        if not candidates:
            raise ValueError(f"no pivot in column {col + 1}: the matrix is singular")
        M[col], M[candidates[0]] = M[candidates[0]], M[col]
        pivot = M[col][col]
        M[col] = [v / pivot for v in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                factor = M[r][col]
                M[r] = [M[r][k] - factor * M[col][k] for k in range(2 * n)]
    return [row[n:] for row in M]


def matmul(P, Q):
    return [[sum(P[i][j] * Q[j][k] for j in range(len(Q))) for k in range(len(Q[0]))] for i in range(len(P))]


def text(P):
    return [[str(v) for v in row] for row in P]


for A in ([[1, 2], [3, 7]], [[0, 1], [1, 0]], [[1, 1, 1], [2, 3, 1], [1, -1, 2]]):
    B = inverse(A)
    n = len(A)
    is_identity = lambda P: all(P[i][j] == int(i == j) for i in range(n) for j in range(n))
    print("A =", A)
    print("   inverse =", text(B), "  AB = I:", is_identity(matmul(A, B)), "  BA = I:", is_identity(matmul(B, A)))

B = inverse([[1, 1, 1], [2, 3, 1], [1, -1, 2]])
print("solution of the lesson's system, B b =", [str(row[0]) for row in matmul(B, [[6], [11], [5]])])

for bad in ([[1, 2], [2, 4]], [[1, 2, 3], [4, 5, 6]]):
    try:
        inverse(bad)
    except ValueError as e:
        print(bad, "-> ValueError:", e)
```

<!-- out:024-21 -->
```text
A = [[1, 2], [3, 7]]
   inverse = [['7', '-2'], ['-3', '1']]   AB = I: True   BA = I: True
A = [[0, 1], [1, 0]]
   inverse = [['0', '1'], ['1', '0']]   AB = I: True   BA = I: True
A = [[1, 1, 1], [2, 3, 1], [1, -1, 2]]
   inverse = [['-7', '3', '2'], ['3', '-1', '-1'], ['5', '-2', '-1']]   AB = I: True   BA = I: True
solution of the lesson's system, B b = ['1', '2', '3']
[[1, 2], [2, 4]] -> ValueError: no pivot in column 2: the matrix is singular
[[1, 2, 3], [4, 5, 6]] -> ValueError: the matrix is not square
```

Line by line. The first check refuses a matrix that is not square. `M` is built as `[A | I]`: each row is the row of A followed by the matching row of the identity. For each column, `candidates` lists the rows at or below the diagonal with a nonzero entry there; an empty list means the column has no pivot, and the function raises `ValueError` and says which column. Otherwise the first candidate is swapped into the pivot position, the pivot row is divided by the pivot, and the column is cleared in every other row; all operations run across `2 * n` entries, so the right block is transformed too. The right block is returned. The tests print the three inverses and confirm both products with the identity. For `[[0, 1], [1, 0]]` the inverse is the matrix itself, as exercise 5 of the lesson states. For the 3-by-3 matrix the inverse happens to have whole-number entries, `[[-7, 3, 2], [3, -1, -1], [5, -2, -1]]`, and applying it to b = (6, 11, 5) gives (1, 2, 3). The singular matrix is refused with "no pivot in column 2", and the 2-by-3 matrix with "not square". Design choices to notice: exact arithmetic, so that "is the pivot zero?" is a meaningful test; errors that name the mathematical reason; and a test that checks the defining property (both products) and not the function's own output format.

**Problem 6 (connects to machine learning).** Fit a straight line `ŷ = w₀ + w₁t` to the three data points (t, y) = (0, 1), (1, 3), (2, 4). Least squares minimizes the sum of the squared prediction errors. Take as given that its weights satisfy the system `XᵀXw = Xᵀy`, where X has one row (1, t) for each data point; lesson 027 of this course derives it. (a) Build X, `XᵀX` and `Xᵀy`. (b) Solve for w by elimination. (c) Compute the three prediction errors `y − ŷ` and their sum.

*Solution.*

1. (a) X has rows (1, 0), (1, 1), (1, 2): a column of ones for w₀ and a column of the t values for w₁. y = (1, 3, 4).
2. `XᵀX` is 2-by-2; its entries are dot products of the columns of X (lesson 023: entry (i, k) of a product is row i of the left factor, here column i of X, dotted with column k of the right factor). Column 1 is (1, 1, 1) and column 2 is (0, 1, 2). (1,1): 1 + 1 + 1 = 3. (1,2): 0 + 1 + 2 = 3. (2,1): 3. (2,2): 0 + 1 + 4 = 5. So `XᵀX = [[3, 3], [3, 5]]`.
3. `Xᵀy` has entries: column 1 dotted with y: 1 + 3 + 4 = 8; column 2 dotted with y: 0·1 + 1·3 + 2·4 = 11. So `Xᵀy = (8, 11)`.
4. (b) Augmented matrix: `[3 3 | 8]`, `[3 5 | 11]`. Pivot 3. Multiplier: 3 ÷ 3 = 1. `R₂←R₂−R₁`: 3 − 3 = 0; 5 − 3 = 2; 11 − 8 = 3. New R₂ = `[0 2 | 3]`.
5. Back substitution: 2w₁ = 3, so w₁ = 3/2. Then 3w₀ + 3·(3/2) = 8, so 3w₀ = 8 − 9/2 = 7/2, so w₀ = 7/6.
6. Check in the original system: 3·(7/6) + 3·(3/2) = 7/2 + 9/2 = 8 and 3·(7/6) + 5·(3/2) = 7/2 + 15/2 = 11.
7. (c) Predictions: at t = 0, 7/6; at t = 1, 7/6 + 3/2 = 8/3; at t = 2, 7/6 + 3 = 25/6. Errors y − ŷ: 1 − 7/6 = −1/6; 3 − 8/3 = 1/3; 4 − 25/6 = −1/6. Their sum: −1/6 + 1/3 − 1/6 = 0.
8. The line does not pass through any of the three points: the system `Xw = y` itself (three equations, two unknowns) is inconsistent, which you can confirm by elimination. Least squares replaces it by a 2-by-2 system that always has a solution. The first equation of that system is the statement that the errors sum to zero, which is why step 7 gave 0. To see it, write the sum of the errors for any weights: (1 − w₀ − w₁·0) + (3 − w₀ − w₁·1) + (4 − w₀ − w₁·2) = (1 + 3 + 4) − 3w₀ − (0 + 1 + 2)w₁ = 8 − 3w₀ − 3w₁. This is zero exactly when 3w₀ + 3w₁ = 8, which is row 1 of `[3 3 | 8]`.
9. What this connects to: fitting a linear model is solving a linear system. [Classical machine learning foundations](../../../tutorial/00_classical_ml_foundations.md), section 3, states the same equations for any number of features.

**Problem 7 (by hand, harder).** Find the inverse of `A = [[2, 1], [5, 3]]` by reducing `[A | I]`. Verify both products. Use the inverse to solve Ax = (1, 4).

*Solution.*

1. `[A | I]`: `[2 1 | 1 0]`, `[5 3 | 0 1]`.
2. Make the first pivot 1: `R₁←(1/2)R₁`. Entries: 1, 1/2, 1/2, 0. New R₁ = `[1 1/2 | 1/2 0]`.
3. Clear below: row 2 has 5. `R₂←R₂−5R₁`. 5R₁ = `[5 5/2 | 5/2 0]`. Subtract: 5 − 5 = 0; 3 − 5/2 = 1/2; 0 − 5/2 = −5/2; 1 − 0 = 1. New R₂ = `[0 1/2 | −5/2 1]`.
4. Make the second pivot 1: `R₂←2R₂`. Entries: 0, 1, −5, 2. New R₂ = `[0 1 | −5 2]`.
5. Clear above: row 1 has 1/2. `R₁←R₁−(1/2)R₂`. (1/2)R₂ = `[0 1/2 | −5/2 1]`. Subtract: 1 − 0 = 1; 1/2 − 1/2 = 0; 1/2 − (−5/2) = 3; 0 − 1 = −1. New R₁ = `[1 0 | 3 −1]`.
6. Result: `[1 0 | 3 −1]`, `[0 1 | −5 2]`. So `A⁻¹ = [[3, −1], [−5, 2]]`.
7. Verify AA⁻¹: (1,1): 2·3 + 1·(−5) = 1. (1,2): 2·(−1) + 1·2 = 0. (2,1): 5·3 + 3·(−5) = 0. (2,2): 5·(−1) + 3·2 = 1.
8. Verify A⁻¹A: (1,1): 3·2 + (−1)·5 = 1. (1,2): 3·1 + (−1)·3 = 0. (2,1): (−5)·2 + 2·5 = 0. (2,2): (−5)·1 + 2·3 = 1.
9. Solve Ax = (1, 4): x = A⁻¹(1, 4) = (3·1 + (−1)·4, (−5)·1 + 2·4) = (−1, 3).
10. Check: A(−1, 3) = (2·(−1) + 1·3, 5·(−1) + 3·3) = (1, 4).

**Problem 8 (proof, hard).** Let `A = [[a, b], [c, d]]` be any real 2-by-2 matrix. Prove, using elimination, that A is invertible exactly when `ad − bc ≠ 0`. Then check that when `ad − bc ≠ 0` the matrix `(1/(ad − bc))·[[d, −b], [−c, a]]` is the inverse.

*Solution.* Use the fact from the lesson: a square matrix is invertible exactly when elimination finds a pivot in every column. There are two cases, because the first pivot position holds a, which may be zero.

*Case 1: a ≠ 0.*

1. a is the first pivot. Multiplier for row 2: c ÷ a. Operation: `R₂←R₂−(c/a)R₁`.
2. New row 2, coefficients: c − (c/a)·a = 0, and d − (c/a)·b = (ad − bc)/a (put d over the common denominator a).
3. The second pivot position holds (ad − bc)/a. Since a ≠ 0, this is nonzero exactly when ad − bc ≠ 0.
4. So in this case: a pivot in both columns exactly when ad − bc ≠ 0.

*Case 2: a = 0.* Then ad − bc = 0·d − bc = −bc.

5. If c = 0 as well, column 1 is all zeros: no pivot in column 1, so A is singular. And −bc = 0. Consistent with the claim.
6. If c ≠ 0, swap the rows: `[c d]`, `[0 b]`. The first pivot is c. The entry under it is already 0. The second pivot position holds b. So there is a pivot in both columns exactly when b ≠ 0, which (since c ≠ 0) is exactly when −bc ≠ 0. Consistent with the claim.

7. Every matrix falls into one of the cases, and in each the conclusion is the same: A is invertible exactly when ad − bc ≠ 0.

*The formula.* Assume ad − bc ≠ 0 and let `C = [[d, −b], [−c, a]]`.

8. AC: (1,1): a·d + b·(−c) = ad − bc. (1,2): a·(−b) + b·a = 0. (2,1): c·d + d·(−c) = 0. (2,2): c·(−b) + d·a = ad − bc. So AC = (ad − bc)·I.
9. CA: (1,1): d·a + (−b)·c = ad − bc. (1,2): d·b + (−b)·d = 0. (2,1): (−c)·a + a·c = 0. (2,2): (−c)·b + a·d = ad − bc. So CA = (ad − bc)·I.
10. Divide both by the nonzero number ad − bc: A·(C/(ad − bc)) = I and (C/(ad − bc))·A = I. So C/(ad − bc) is the inverse.
11. Check against this lesson's matrices. `[[1, 2], [3, 7]]`: ad − bc = 7 − 6 = 1; formula gives `[[7, −2], [−3, 1]]`. `[[2, 1], [5, 3]]`: 6 − 5 = 1; formula gives `[[3, −1], [−5, 2]]`. `[[1, 2], [2, 4]]`: 4 − 4 = 0; singular. All three agree with the eliminations above.

The number ad − bc is called the determinant of the 2-by-2 matrix; lesson 026 studies it. Where each hypothesis was used: a ≠ 0 allowed the division in step 1; the swap in step 6 handled the case in which that division is impossible.

**Checking every numerical answer above.**

<!-- run:024-22 -->
```python
from fractions import Fraction as F


def solve(rows):
    """Unique solution of a square system by elimination with swaps, exact fractions."""
    M = [[F(v) for v in row] for row in rows]
    n = len(M)
    for col in range(n):
        pivot_row = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[pivot_row] = M[pivot_row], M[col]
        for r in range(col + 1, n):
            factor = M[r][col] / M[col][col]
            M[r] = [M[r][k] - factor * M[col][k] for k in range(n + 1)]
    x = [F(0)] * n
    for i in range(n - 1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][k] * x[k] for k in range(i + 1, n))) / M[i][i]
    return [str(v) for v in x]


print("P1:", solve([(2, 1, 5), (1, -1, 1)]))
print("P2:", solve([(0, 2, 1, 7), (1, 1, 1, 6), (2, 1, -1, 1)]))
print("P3:", solve([(1, 2, 5), (3, 4, 6)]), "  the sheet's answer in equation 2:", 3 * 11 + 4 * (-3))

X = [(1, 0), (1, 1), (1, 2)]
y = (1, 3, 4)
XtX = [[sum(X[k][i] * X[k][j] for k in range(3)) for j in range(2)] for i in range(2)]
Xty = [sum(X[k][i] * y[k] for k in range(3)) for i in range(2)]
w = solve([XtX[0] + [Xty[0]], XtX[1] + [Xty[1]]])
errors = [y[k] - (F(w[0]) + F(w[1]) * X[k][1]) for k in range(3)]
print("P6: XtX =", XtX, " Xty =", Xty, " w =", w, " errors =", [str(e) for e in errors], " sum =", sum(errors))

print("P7: columns of the inverse:", solve([(2, 1, 1), (5, 3, 0)]), solve([(2, 1, 0), (5, 3, 1)]),
      "  solution of A x = (1, 4):", solve([(2, 1, 1), (5, 3, 4)]))

for a, b, c, d in ((1, 2, 3, 7), (2, 1, 5, 3), (1, 2, 2, 4)):
    det = a * d - b * c
    formula = [[str(F(d, det)), str(F(-b, det))], [str(F(-c, det)), str(F(a, det))]] if det != 0 else "singular"
    print(f"P8: [[{a}, {b}], [{c}, {d}]]  ad - bc = {det}  ->  {formula}")
```

<!-- out:024-22 -->
```text
P1: ['2', '1']
P2: ['1', '2', '3']
P3: ['-4', '9/2']   the sheet's answer in equation 2: 21
P6: XtX = [[3, 3], [3, 5]]  Xty = [8, 11]  w = ['7/6', '3/2']  errors = ['-1/6', '1/3', '-1/6']  sum = 0
P7: columns of the inverse: ['3', '-5'] ['-1', '2']   solution of A x = (1, 4): ['-1', '3']
P8: [[1, 2], [3, 7]]  ad - bc = 1  ->  [['7', '-2'], ['-3', '1']]
P8: [[2, 1], [5, 3]]  ad - bc = 1  ->  [['3', '-1'], ['-5', '2']]
P8: [[1, 2], [2, 4]]  ad - bc = 0  ->  singular
```

## Notebook

The companion notebook is the workbench for this lesson: [pq024_elimination_and_linear_systems.ipynb](../../../notebooks/prereq_steps/pq024_elimination_and_linear_systems.ipynb) (its source, in Jupytext percent format, is `pq024_elimination_and_linear_systems.py` beside it). It follows the lesson's order. Before each code cell it says what the cell does, gives a line to say aloud and asks for a prediction; after the cell it says what to notice. Every number you can change is marked `# <- edit me`: the system that is eliminated one printed operation at a time, the matrix that is inverted, the right-hand side of the singular system, the small pivot ε, and the diagonal entry of the sensitive system. It redraws this lesson's figures, includes a plot of two lines whose coefficients you can change, and ends with five "Try it" exercises, each with a worked answer cell that runs.

## Sources

**Primary sources**

All were opened on 2026-12-08. The mathematical statements of this lesson (row operations preserve the solution set, the reading of pivots and free variables, the inverse by reducing `[A | I]`, singularity) are proved in the lesson itself; the sources below support the facts about software.

1. Python Software Foundation, *The Python Standard Library*, `fractions` — "Rational numbers" (Python 3.13): the module "provides support for rational number arithmetic"; a `Fraction` built from a float carries that float's exact binary value. <https://docs.python.org/3.13/library/fractions.html>. Used in: every exact-arithmetic snippet.
2. NumPy Developers, *NumPy v2.5 Manual*, `numpy.linalg.solve`: "Solve a linear matrix equation, or system of linear scalar equations"; raises `LinAlgError` "If a is singular or not square"; "The solutions are computed using LAPACK routine _gesv". <https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html>. Used in: the sections on row operations, singularity and floating point.
3. LAPACK, source file `dgesv.f`, Purpose comment: "The LU decomposition with partial pivoting and row interchanges is used to factor A as A = P * L * U". <https://www.netlib.org/lapack/double/dgesv.f>. Used in: the sections on row operations and floating point.
4. NumPy Developers, *NumPy v2.5 Manual*, `numpy.linalg.inv`: "Compute the inverse of a matrix"; "If a is detected to be singular, a LinAlgError is raised. If a is ill-conditioned, a LinAlgError may or may not be raised, and results may be inaccurate due to floating-point errors." <https://numpy.org/doc/stable/reference/generated/numpy.linalg.inv.html>. Used in: the sections on the inverse and on singularity.
5. NumPy Developers, *NumPy v2.5 Manual*, `numpy.linalg.cond`: "Compute the condition number of a matrix"; defined as "the norm of x times the norm of the inverse of x"; the default is the 2-norm, while `p=np.inf` uses the largest absolute row sum. <https://numpy.org/doc/stable/reference/generated/numpy.linalg.cond.html>. Used in: the section on floating point and the residual investigation.

**Secondary sources to expand with**

Each was opened on 2026-12-08 to confirm that it exists and covers what is said here.

- G. Strang, MIT OpenCourseWare 18.06 *Linear Algebra* (Spring 2010), video lectures. Lecture 2, "Elimination with matrices", and lecture 3, "Multiplication and inverse matrices", cover this lesson's elimination and the reduction of `[A | I]` at the blackboard; lecture 4 continues to the factorization A = LU that library solvers store. <https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/>
- J. Hefferon, *Linear Algebra* (free textbook): begins with linear systems and Gauss's method, proves every result, and has a worked answer to every exercise. <https://hefferon.net/linearalgebra/>
- G. Sanderson (3Blue1Brown), "Inverse matrices, column space, and null space" (chapter 7 of the *Linear Algebra* series): the geometric picture of solving Ax = v, of an inverse as playing a transformation in reverse, and of why a matrix that squishes space onto a line has no inverse. <https://www.3blue1brown.com/lessons/inverse-matrices>
- M. P. Deisenroth, A. A. Faisal, C. S. Ong, *Mathematics for Machine Learning*, Cambridge University Press, 2020, chapter 2 "Linear Algebra": the same material in the notation of machine-learning papers; free PDF from the authors. <https://mml-book.github.io/>

**Unverified**

Nothing. Every external statement in the added text is covered by a source above or by a run shown in the lesson.

[Previous lesson](023_matrices_and_linear_maps.md) · [Next lesson](025_spaces_bases_rank_and_nullspace.md) · [Course map](../../COURSE_MAP.md)
