# 026 Determinants eigenvalues and changes of basis

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer, added on 2026-12-08. The original text is unchanged. After each section there is a part named "Step by step". That part slows the section down: how to say each formula aloud, how to think about it, the arithmetic by hand with no step left out, the same thing in Python line by line, and a picture. Run every snippet yourself and compare your output with the output shown. Each snippet is a complete program: paste it into a new file, or into a Python prompt, and it runs.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

One note about tools. Some snippets use **NumPy** (a Python library for arrays of numbers) and **SymPy** (a Python library for exact symbolic mathematics). Each NumPy or SymPy line is explained where it first appears. The step-by-step layer of lesson 025 introduced `np.array`, the `@` operator for matrix products and `sp.Matrix`; lessons 061 to 064 teach NumPy in full.

## Prerequisites

Complete lesson 025. You need square matrices, inverses, basis coordinates, linear independence, polynomial roots, and complex numbers. Determinants apply to square matrices; most rectangular maps require rank and singular values instead.

## Learning goals

Calculate small determinants and interpret singularity. Derive an eigenvalue equation, find eigenspaces, and recognize when eigenvectors form a basis. Distinguish diagonalization, invertibility, and numerical sensitivity. Relate powers of a matrix to repeated updates without assuming every matrix diagonalizes.

## A determinant measures oriented volume scaling

For a 2-by-2 real matrix with columns (a,c) and (b,d), define `det(A)=ad−bc`. The absolute value is the area of the parallelogram spanned by its columns. Its sign distinguishes the two orientations of an ordered basis. Collinear columns collapse area to zero, exactly the singular case in two dimensions.

For example, A=[[2,1],[0,3]] sends the unit-square directions to (2,0) and (1,3). The resulting parallelogram has base two and perpendicular height three, area six; det(A)=6. Reflection [[−1,0],[0,1]] has determinant −1: area is preserved but orientation reversed. Area itself is nonnegative; the sign belongs to the oriented measurement.

In n dimensions the determinant is the unique scalar-valued function of the n columns that is linear in each column separately, changes sign when two columns swap, and equals one on the identity matrix. These properties extend the oriented-volume behavior. “Linear separately” means the other columns are held fixed; the determinant is not a linear function of all matrix entries changed at once.

The properties imply practical rules. Swapping two rows changes sign. Multiplying a row by c multiplies the determinant by c. Adding a multiple of one row to another leaves it unchanged. Equal rows or a zero row force determinant zero. An upper triangular matrix has determinant equal to the product of its diagonal entries. Row and column formulations agree.

Thus elimination computes a determinant by tracking swaps and any row scaling. For a 3-by-3 example:

```text
A = [1 2 0]       subtract twice row one from row two
    [2 5 1]  ->   [1 2 0]
    [0 1 3]       [0 1 1]
                  [0 1 3]
```

Subtract row two from row three to leave final diagonal 1,1,2. No determinant-changing swaps or scalings occurred, so det(A)=2. Expansion along the first row also gives `1(15−1)−2(6−0)+0(2−0)=2`. In this expansion, delete the first row and the selected entry's column to obtain a 2-by-2 matrix; its determinant is that entry's **minor**. Multiply by alternating signs +,−,+ to obtain its **cofactor**, then multiply by the selected entry and sum. With one-based indices the general cofactor sign is `(−1)^(i+j)`. This defines the terminology used by the small calculation; the proof of the general expansion rule and the determinant's existence and uniqueness are supplied later in [lesson 065](../08_deeper_linear_algebra/065_determinants_from_multilinearity.md).

### Step by step: the determinant as signed area, and how to compute it

#### The 2-by-2 formula

**Say it aloud.** `det(A)=ad−bc` is read symbol by symbol as "the determinant of A equals a d minus b c". By meaning: "the signed area of the parallelogram whose two edges are the columns of A". The word "det" is said "det" or "determinant".

Name the entries by position before using the formula:

```text
A = [a b]      first column (a, c)      second column (b, d)
    [c d]
```

So a·d multiplies the two entries on the main diagonal (top-left times bottom-right), and b·c multiplies the two entries on the other diagonal (top-right times bottom-left). Say the recipe as "main diagonal product minus other diagonal product".

How not to say it: "the determinant of the vector" or "the determinant of a 2-by-3 matrix". Only square matrices have determinants. And do not say "the determinant is the area": the area is the absolute value of the determinant, and the determinant itself can be negative.

**How to think about it.**

1. *What kind of object?* One number, computed from a square matrix. Input: an n-by-n matrix. Output: a real number (for real matrices).
2. *What does the number mean?* Lesson 023 showed that the columns of A are the images of the standard basis vectors: column one is A·e₁ and column two is A·e₂. The unit square has edges e₁ and e₂ and area 1. Its image under A is the parallelogram with edges column one and column two. The absolute value of det(A) is the area of that parallelogram. So |det(A)| answers: "by what factor does A multiply areas?"
3. *What does the sign mean?* **Orientation.** Turn from e₁ to e₂ by the shorter way: the turn is counterclockwise. If the turn from column one to column two (by the shorter way) is also counterclockwise, the determinant is positive. If it is clockwise, the map has flipped the plane over like a mirror, and the determinant is negative.
4. *What would make it zero?* Columns that lie on one line through the origin. Then the parallelogram is flat and has no area. By lesson 025 this is the case where the columns are dependent.
5. *Smallest example.* The identity matrix: a = 1, b = 0, c = 0, d = 1, so det = 1×1 − 0×0 = 1. Areas are unchanged.
6. *What is it NOT saying?* It does not say how much any single direction is stretched. It is one number for the whole map.

**By hand, every step.** *Example 1: A = [[2, 1], [0, 3]].* (Rows are written inside the outer brackets: first row (2, 1), second row (0, 3).)

1. Name the entries: a = 2, b = 1, c = 0, d = 3.
2. Main diagonal product: a×d = 2×3 = 6.
3. Other diagonal product: b×c = 1×0 = 0.
4. Subtract: 6 − 0 = 6. So det(A) = 6.
5. Check by geometry. The columns are (2, 0) and (1, 3). The edge (2, 0) lies along the x-axis, so the base has length 2. The other edge ends at height y = 3 above the x-axis, so the perpendicular height is 3. Area of a parallelogram = base × height = 2 × 3 = 6.
6. Check by a third route, cutting from a rectangle. The corners of the parallelogram are (0, 0), (2, 0), (3, 3), (1, 3). It fits in the rectangle from x = 0 to 3 and y = 0 to 3, of area 9. The rectangle minus the parallelogram is two right triangles, each with legs 1 and 3, each of area ½×1×3 = 3/2. So the area is 9 − 3/2 − 3/2 = 6.

*Example 2: the reflection [[−1, 0], [0, 1]].*

1. a = −1, b = 0, c = 0, d = 1.
2. a×d = −1×1 = −1.
3. b×c = 0×0 = 0.
4. det = −1 − 0 = −1.
5. Meaning: |−1| = 1, so areas are unchanged. The sign is negative: the columns are (−1, 0) and (0, 1), and the short turn from (−1, 0) to (0, 1) is clockwise. The plane has been mirrored.

*Example 3: collinear columns, [[1, 2], [2, 4]].*

1. a = 1, b = 2, c = 2, d = 4.
2. a×d = 1×4 = 4. b×c = 2×2 = 4.
3. det = 4 − 4 = 0.
4. Meaning: the columns (1, 2) and (2, 4) = 2(1, 2) lie on one line. The parallelogram is flat.

*The three row rules, checked with letters on the 2-by-2 formula.* Start from A = [[a, b], [c, d]] with det(A) = ad − bc.

Swap the two rows: the matrix becomes [[c, d], [a, b]].

1. Apply the formula to the new matrix: (top-left)(bottom-right) − (top-right)(bottom-left) = c·b − d·a.
2. Reorder each product: bc − ad. (commutative law of multiplication)
3. Factor out −1: −(ad − bc) = −det(A). A swap changes the sign.

Multiply row one by a number k: the matrix becomes [[ka, kb], [c, d]].

1. Formula: (ka)·d − (kb)·c.
2. Factor out k: k(ad − bc) = k·det(A). (distributive law) Scaling one row scales the determinant by the same number.

Add k times row one to row two: the matrix becomes [[a, b], [c + ka, d + kb]].

1. Formula: a(d + kb) − b(c + ka).
2. Expand: ad + kab − bc − kab. (distributive law, twice)
3. Cancel kab − kab = 0: ad − bc = det(A). Adding a multiple of one row to another changes nothing.

These three checks are for 2-by-2 matrices. The original text states the same rules for every size; the proof for every size is in lesson 065.

*"Linear in each column separately" is not "linear in the whole matrix".* Double every entry of A = [[2, 1], [0, 3]] to get 2A = [[4, 2], [0, 6]].

1. det(2A) = 4×6 − 2×0 = 24.
2. 2×det(A) = 2×6 = 12. These differ.
3. Reason: doubling the matrix doubles column one (factor 2) and also doubles column two (another factor 2). Each column contributes its own factor: 2×2×6 = 24.
4. General rule for an n-by-n matrix: det(kA) = kⁿ·det(A), one factor of k per column.

**In Python, line by line.** Plain Python. A matrix is a list of two rows.

<!-- run:026-01 -->
```python
def det2(m):
    """Determinant of a 2-by-2 matrix given as [[a, b], [c, d]]."""
    (a, b), (c, d) = m
    return a * d - b * c

def shoelace_area(corners):
    """Area of a polygon from its corners in order (a different route from the determinant)."""
    total = 0
    for i in range(len(corners)):
        x1, y1 = corners[i]
        x2, y2 = corners[(i + 1) % len(corners)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2

examples = {
    "identity": [[1, 0], [0, 1]],
    "A": [[2, 1], [0, 3]],
    "reflection": [[-1, 0], [0, 1]],
    "collinear columns": [[1, 2], [2, 4]],
    "A with rows swapped": [[0, 3], [2, 1]],
}
for name, m in examples.items():
    col1 = (m[0][0], m[1][0])
    col2 = (m[0][1], m[1][1])
    corners = [(0, 0), col1, (col1[0] + col2[0], col1[1] + col2[1]), col2]
    print(f"{name:<20} det = {det2(m):>2}   area of the parallelogram = {shoelace_area(corners)}")
```
<!-- out:026-01 -->
```text
identity             det =  1   area of the parallelogram = 1.0
A                    det =  6   area of the parallelogram = 6.0
reflection           det = -1   area of the parallelogram = 1.0
collinear columns    det =  0   area of the parallelogram = 0.0
A with rows swapped  det = -6   area of the parallelogram = 6.0
```

- `(a, b), (c, d) = m` unpacks the two rows and, inside each row, the two entries. After it, `a` is the top-left entry, `b` the top-right, `c` the bottom-left, `d` the bottom-right. Say: "a, b is the first row; c, d is the second row".
- `return a * d - b * c` is the formula. Say: "return a d minus b c".
- `shoelace_area` computes the area of a polygon from the coordinates of its corners. It is a standard formula of coordinate geometry; here it is used only as an independent check, so you do not need to know why it works. `(i + 1) % len(corners)` is the index of the next corner, wrapping from the last corner back to the first (`%` is the remainder after division).
- `col1 = (m[0][0], m[1][0])` reads the first column: the first entry of row 0 and the first entry of row 1. `m[1][0]` is "row one, column zero" counting from zero: the bottom-left entry.
- `corners` lists the parallelogram's corners in order: the origin, the tip of column one, the tip of column one plus column two, the tip of column two.
- Read the output. In every row the area equals the absolute value of the determinant. The reflection has det −1 and area 1.0. The row-swapped matrix has det −6 and area 6.0: a swap changes the sign and keeps the area.

#### Three-by-three: elimination and cofactor expansion

**Say it aloud.** "The **minor** of the entry in row i, column j" is "the determinant of the smaller matrix left after deleting row i and column j". The smaller matrix itself is called a **submatrix**; the minor is its determinant, a single number. Keep the two words apart: "the submatrix [[5, 1], [1, 3]] has determinant 14, so the minor is 14". "The **cofactor**" is "the minor times plus one or minus one". `(−1)^(i+j)` is read "minus one to the power i plus j". By meaning: "plus when the row number plus the column number is even, minus when it is odd". The signs make a checkerboard:

```text
+ − +
− + −
+ − +
```

"Expansion along the first row" means: for each entry of row one, multiply the entry by its cofactor, then add the three results.

**How to think about it.** There are two methods and they do different jobs.

- *Elimination* is the working method. Reduce to an upper triangular matrix (all entries below the main diagonal are zero). Keep a record: each row swap multiplies the determinant by −1; each row scaling by k multiplies it by k; adding a multiple of one row to another changes nothing. For a triangular matrix the determinant is the product of the diagonal entries. The record describes how det changed on the way from A to the triangular matrix U: det(U) = (−1)^(number of swaps) × (product of the scaling factors) × det(A). So to get det(A) back, **divide** the diagonal product of U by (−1)^(number of swaps) × (product of the scaling factors). A worked example with one swap and one scaling follows the cofactor expansion below.
- *Cofactor expansion* is a formula. It is convenient for 3-by-3 matrices and for matrices with many zeros. Its cost grows very fast with the size, so it is not used for large matrices.

Ask before starting: are there zeros I can use? Did I record every swap and scaling?

**By hand, every step.** The matrix of the original text:

```text
A = [1 2 0]
    [2 5 1]
    [0 1 3]
```

*By elimination.*

1. Column one: pivot 1 in row one. Row three already has 0 below it. Clear row two with `R₂←R₂−2R₁`: (2 − 2×1, 5 − 2×2, 1 − 2×0) = (0, 1, 1). This operation does not change the determinant.

```text
    [1 2 0]
    [0 1 1]
    [0 1 3]
```

2. Column two: pivot 1 in row two. Clear row three with `R₃←R₃−R₂`: (0 − 0, 1 − 1, 3 − 1) = (0, 0, 2). No change to the determinant.

```text
    [1 2 0]
    [0 1 1]
    [0 0 2]
```

3. The matrix is upper triangular. Multiply the diagonal entries: 1 × 1 × 2 = 2.
4. Record of changes: no swaps, no scalings. So det(A) = 2.

*By cofactor expansion along the first row.* The entries of row one are 1, 2, 0, with signs +, −, +.

5. Entry 1 (row 1, column 1): delete row one and column one. What is left is [[5, 1], [1, 3]]. Its determinant is 5×3 − 1×1 = 15 − 1 = 14. Sign +. Contribution: +1 × 14 = 14.
6. Entry 2 (row 1, column 2): delete row one and column two. What is left is [[2, 1], [0, 3]]. Its determinant is 2×3 − 1×0 = 6. Sign −. Contribution: −2 × 6 = −12.
7. Entry 0 (row 1, column 3): delete row one and column three. What is left is [[2, 5], [0, 1]]. Its determinant is 2×1 − 5×0 = 2. Sign +. Contribution: +0 × 2 = 0.
8. Add: 14 − 12 + 0 = 2.
9. The two routes agree: det(A) = 2.

*Elimination with a swap and a scaling, and how to undo them.* Take

```text
C = [0 2 4]
    [1 1 1]
    [0 1 3]
```

1. Column one: the entry in row one is 0, so it cannot be a pivot. Swap rows one and two (`R₁↔R₂`). Record: one swap, the determinant is multiplied by −1.

```text
    [1 1 1]
    [0 2 4]
    [0 1 3]
```

2. Column two: the pivot is 2. Scale row two by ½ (`R₂←½R₂`) so that the pivot becomes 1. Record: one scaling by ½, the determinant is multiplied by ½.

```text
    [1 1 1]
    [0 1 2]
    [0 1 3]
```

3. Clear below the pivot with `R₃←R₃−R₂`: (0, 1 − 1, 3 − 2) = (0, 0, 1). No change to the determinant.

```text
U = [1 1 1]
    [0 1 2]
    [0 0 1]
```

4. Diagonal product of U: 1 × 1 × 1 = 1. So det(U) = 1.
5. The record says det(U) = (−1) × ½ × det(C). (one swap, one scaling by ½)
6. Divide both sides by (−1) × ½ = −½: det(C) = 1 ÷ (−½) = −2. (Multiplying by the record instead would give 1 × (−½) = −½, which is wrong.)
7. Check by cofactor expansion along the first row: 0 × (1×3 − 1×1) − 2 × (1×3 − 1×0) + 4 × (1×1 − 1×0) = 0 − 6 + 4 = −2. The routes agree.

Why is the determinant of a triangular matrix the product of its diagonal? For the 2-by-2 case [[a, b], [0, d]] the formula gives a·d − b·0 = a·d. For a 3-by-3 upper triangular matrix [[a, b, c], [0, d, e], [0, 0, f]], expand along the first row, the only expansion this lesson has defined:

1. Entry a: delete row one and column one, leaving [[d, e], [0, f]], determinant d·f − e·0 = d·f. Contribution +a·d·f.
2. Entry b: delete row one and column two, leaving [[0, e], [0, f]], determinant 0·f − e·0 = 0. Contribution −b·0 = 0.
3. Entry c: delete row one and column three, leaving [[0, d], [0, 0]], determinant 0·0 − d·0 = 0. Contribution +c·0 = 0.
4. Sum: a·d·f, the product of the diagonal. This holds whether or not a is zero.

The proof for every size is in lesson 065.

**In Python, line by line.** Both methods in plain Python with exact fractions, then NumPy.

<!-- run:026-02 -->
```python
from fractions import Fraction
import numpy as np

def det2(m):
    (a, b), (c, d) = m
    return a * d - b * c

def det3_cofactor(m):
    """Expansion along the first row: entry times sign times minor, summed."""
    total = 0
    for j in range(3):
        submatrix = [[m[i][k] for k in range(3) if k != j] for i in (1, 2)]
        sign = (-1) ** j                     # +, -, + for columns 0, 1, 2 of the first row
        print(f"  entry {m[0][j]}, sign {sign:+d}, submatrix {submatrix}, minor {det2(submatrix)}")
        total += sign * m[0][j] * det2(submatrix)
    return total

def det_by_elimination(rows):
    """Reduce to upper triangular form; track swaps; multiply the diagonal."""
    m = [[Fraction(value) for value in row] for row in rows]
    n = len(m)
    sign = 1
    for c in range(n):
        candidates = [i for i in range(c, n) if m[i][c] != 0]
        if not candidates:
            return Fraction(0)               # no pivot in this column: determinant zero
        if candidates[0] != c:
            m[c], m[candidates[0]] = m[candidates[0]], m[c]
            sign = -sign                     # one swap: one sign change
        for i in range(c + 1, n):
            factor = m[i][c] / m[c][c]
            m[i] = [a - factor * b for a, b in zip(m[i], m[c])]
    product = Fraction(1)
    for i in range(n):
        product *= m[i][i]
    return sign * product

A = [[1, 2, 0],
     [2, 5, 1],
     [0, 1, 3]]
print("cofactor expansion:")
print("  total:", det3_cofactor(A))
print("elimination:", det_by_elimination(A))
print("NumPy, rounded to 10 places:", round(float(np.linalg.det(np.array(A))), 10))
```
<!-- out:026-02 -->
```text
cofactor expansion:
  entry 1, sign +1, submatrix [[5, 1], [1, 3]], minor 14
  entry 2, sign -1, submatrix [[2, 1], [0, 3]], minor 6
  entry 0, sign +1, submatrix [[2, 5], [0, 1]], minor 2
  total: 2
elimination: 2
NumPy, rounded to 10 places: 2.0
```

- `submatrix = [[m[i][k] for k in range(3) if k != j] for i in (1, 2)]` builds the 2-by-2 submatrix left after deleting row 0 and column `j`: for rows 1 and 2, keep every entry whose column number is not `j`. Its determinant, `det2(submatrix)`, is the minor: the minor is a number, the submatrix is a matrix.
- `sign = (-1) ** j` is the cofactor sign for row 0: `**` is "to the power". With counting from zero, row 0 and column j give (−1)^(0+j). (The mathematical formula counts from one: (−1)^(1+(j+1)) is the same sign.)
- `{sign:+d}` prints an integer with its sign shown, `+1` or `-1`.
- In `det_by_elimination`, `sign` starts at 1 and flips at each swap. The line `m[i] = [a - factor * b ...]` is the row operation "row i minus factor times the pivot row", which leaves the determinant alone, so nothing is recorded for it.
- `product *= m[i][i]` multiplies the diagonal entries one at a time. `m[i][i]` is the entry in row i and column i.
- `np.linalg.det(np.array(A))` is NumPy's determinant. Its documentation says that it is computed through an LU factorization, which is elimination done in floating-point arithmetic. The result is a float and can differ from the exact answer in its last digits, so the snippet rounds it to 10 decimal places before printing.
- Read the output: the three minors are 14, 6 and 2, as by hand. All three methods give 2.

**Picture.**

![Four panels. First: the unit square with edges (1, 0) and (0, 1), determinant 1. Second: the parallelogram with edges (2, 0) and (1, 3), determinant 6, base 2 and height 3 marked. Third: the square with edges (minus 1, 0) and (0, 1), determinant minus 1, hatched in the opposite direction. Fourth: edges (1, 2) and (2, 4) on one line, determinant 0.](../../figures/026_area_and_orientation.png)

Look first at the two arrows in each panel: the solid green arrow is the first column of the matrix (where e₁ goes) and the dashed orange arrow is the second column (where e₂ goes). The axes are the two components of a vector. The hatched region is the image of the unit square, and the box in each panel gives its determinant. In panel two, the dotted vertical line is the height 3 over the base 2. In panel three the green arrow points left: turning from solid to dashed is now clockwise, which is what a negative determinant records (the hatching leans the other way as a second cue). In panel four the two arrows lie on one dotted line and no region is visible. Conclude: the size of the determinant is the area factor, its sign is the orientation, and zero means collapse.

**Common mistake.** The wrong move is to treat the determinant as linear: to write det(2A) = 2·det(A), or det(A + B) = det(A) + det(B).

<!-- run:026-03 -->
```python
def det2(m):
    (a, b), (c, d) = m
    return a * d - b * c

A = [[2, 1], [0, 3]]
B = [[1, 0], [0, 1]]
twice_A = [[2 * x for x in row] for row in A]
A_plus_B = [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(A, B)]

print("det(A) =", det2(A), "  det(B) =", det2(B))
print("det(2A) =", det2(twice_A), "  but 2*det(A) =", 2 * det2(A), "  and 2*2*det(A) =", 2 * 2 * det2(A))
print("det(A + B) =", det2(A_plus_B), "  but det(A) + det(B) =", det2(A) + det2(B))
```
<!-- out:026-03 -->
```text
det(A) = 6   det(B) = 1
det(2A) = 24   but 2*det(A) = 12   and 2*2*det(A) = 24
det(A + B) = 12   but det(A) + det(B) = 7
```

The run shows det(2A) = 24, not 12, and det(A + B) = 12, not 7. How to notice: test the claimed rule on the identity matrix. det(I) = 1 and det(2I) = 4 for a 2-by-2 identity, so "det(2A) = 2·det(A)" already fails there. The repair: the determinant is linear in one column (or one row) at a time, with the others held fixed. Scaling the whole n-by-n matrix by k multiplies the determinant by kⁿ. There is no general formula for det(A + B) in terms of det(A) and det(B).

**Why a researcher cares.** The absolute value of a determinant is the factor by which a map multiplies volume. Probability models that transform one distribution into another through an invertible map (normalizing flows) need that factor, because probability mass must be conserved when space is stretched: section 16 of [NN foundations 3](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md) writes the density of a flow with |det J|, where J is the matrix of derivatives of the map, and notes that determinants of composed maps multiply. The main tutorial's own determinant section is section 19 of [Math foundations 2](../../../tutorial/00_math_foundations_2_linear_algebra.md); its code is the item `determinant` in [code/math/math2.py](../../../code/math/math2.py) (line 112), which uses the same matrix [[2, 1], [0, 3]] and one row swap. What goes wrong when the idea is misunderstood: forgetting the absolute value (a negative "volume factor"), or assuming the factor is linear in the matrix, gives densities that do not integrate to one.

## Determinants and invertibility

A square matrix is invertible exactly when its determinant is nonzero. Elimination explains the equivalence: full pivots give a triangular form with all diagonal entries nonzero, while a missing pivot yields a zero diagonal product. The elementary reversible operations preserve whether the determinant vanishes. This matches full rank, independent columns, and a trivial nullspace.

For square matrices A,B of the same size, `det(AB)=det(A)det(B)`: composition multiplies volume scales and orientations. It can also be derived from the defining multilinearity and alternating properties. Therefore an invertible A has `det(A⁻¹)=1/det(A)`. Also `det(Aᵀ)=det(A)`.

Do not use determinant magnitude alone as a condition measure. The matrix εI in two dimensions has determinant ε², arbitrarily small for nonzero small ε, yet scales every direction equally. A later lesson defines sensitivity using the ratio between the largest and smallest directional scales. A determinant combines all directions into one product and can conceal that ratio.

### Step by step: what a nonzero determinant tells you, and what its size does not

#### Nonzero determinant exactly when invertible

**Say it aloud.** "A is invertible exactly when det of A is not zero." "Exactly when" means two statements at once: if det(A) ≠ 0 then A is invertible, and if A is invertible then det(A) ≠ 0. `det(AB)=det(A)det(B)` is read "the determinant of A B equals the determinant of A times the determinant of B"; by meaning, "area factors multiply when maps are composed". `det(A⁻¹)=1/det(A)` is read "the determinant of A inverse equals one over the determinant of A". `det(Aᵀ)=det(A)` is read "the determinant of A transpose equals the determinant of A".

Two words in the original paragraph name properties from the first section. **Multilinear** ("multilinearity" is the noun) means "linear in each column separately, with the other columns held fixed". **Alternating** means "the sign changes when two columns are swapped". So "the defining multilinearity and alternating properties" are the first two of the three defining properties stated in the first section; the third is det(I) = 1.

**How to think about it.**

1. *What kind of statement?* A yes-or-no test. The only question the test asks of the determinant is "zero or not zero?".
2. *How does it connect to lessons 024 and 025?* For a square n-by-n matrix these statements are all true together or all false together: det(A) ≠ 0; A is invertible; elimination finds n pivots; rank(A) = n; the columns are independent; the nullspace is `{0}`; Ax = b has exactly one solution for every b.
3. *Why would composition multiply determinants?* B multiplies every area by |det B|, then A multiplies every area by |det A|. Doing B and then A multiplies areas by the product. The signs multiply too: two flips restore the orientation.
4. *What is it NOT saying?* A small determinant alone does not establish poor *relative* conditioning, and a large determinant does not establish good conditioning. Absolute distance and relative distance to a singular matrix differ. For A = εI with ε > 0, set its bottom-right entry to zero to get the singular matrix S = [[ε, 0], [0, 0]]. The largest directional scale of A − S is ε, which can be arbitrarily small. Dividing by the largest scale of A gives ε/ε = 1: that change is large relative to A. The condition number of A, the ratio of its largest to smallest stretch factor, is also ε/ε = 1. The second half of this part explains this relative measure.

**By hand, every step.** *Why elimination gives the equivalence (2-by-2 and larger, the same reasoning).*

1. Reduce A to upper triangular form U with row swaps and row replacements. Each swap multiplies the determinant by −1; each replacement leaves it alone. So det(A) = ±det(U). (the row rules)
2. det(U) is the product of the diagonal entries of U. (triangular rule)
3. If elimination found a pivot in every column, every diagonal entry of U is a nonzero pivot. A product of nonzero numbers is nonzero. So det(A) ≠ 0, and by lesson 024 full pivots mean A is invertible.
4. If some column had no pivot, then U has a zero on its diagonal. (with fewer than n pivots, some diagonal position holds no pivot, and in echelon form that entry is zero) A product with a zero factor is zero. So det(A) = 0, and by lesson 024 a missing pivot means A is singular.

*The product rule on numbers.* Take A = [[2, 1], [0, 3]] and B = [[1, 2], [3, 4]].

1. det(A) = 2×3 − 1×0 = 6.
2. det(B) = 1×4 − 2×3 = 4 − 6 = −2.
3. Compute AB entry by entry (row of A times column of B, lesson 023). Top-left: 2×1 + 1×3 = 5. Top-right: 2×2 + 1×4 = 8. Bottom-left: 0×1 + 3×3 = 9. Bottom-right: 0×2 + 3×4 = 12. So AB = [[5, 8], [9, 12]].
4. det(AB) = 5×12 − 8×9 = 60 − 72 = −12.
5. det(A)×det(B) = 6×(−2) = −12. They agree.

*The inverse rule, derived.* What may be assumed: A is invertible, and the product rule.

1. A·A⁻¹ = I. (definition of the inverse, lesson 024)
2. Take determinants of both sides: det(A·A⁻¹) = det(I).
3. Left side by the product rule: det(A)·det(A⁻¹). Right side: det(I) = 1.
4. So det(A)·det(A⁻¹) = 1.
5. Divide both sides by det(A), which is nonzero because A is invertible: det(A⁻¹) = 1/det(A).

Check with numbers. For A = [[2, 1], [0, 3]] the inverse is B = [[1/2, −1/6], [0, 1/3]]. Verify that claim first: AB has top-left 2×½ + 1×0 = 1, top-right 2×(−1/6) + 1×(1/3) = −1/3 + 1/3 = 0, bottom-left 0×½ + 3×0 = 0, bottom-right 0×(−1/6) + 3×(1/3) = 1. So AB = I. Then det(B) = ½×⅓ − (−1/6)×0 = 1/6, and 1/det(A) = 1/6.

*The transpose rule for 2-by-2.* The transpose of [[a, b], [c, d]] is [[a, c], [b, d]] (rows become columns, lesson 023). Its determinant is a·d − c·b = ad − bc. The same number.

**In Python, line by line.** Plain Python with exact fractions.

<!-- run:026-04 -->
```python
from fractions import Fraction as F

def det2(m):
    (a, b), (c, d) = m
    return a * d - b * c

def matmul(X, Y):
    """Product of two 2-by-2 matrices: entry (i, j) is row i of X times column j of Y."""
    return [[sum(X[i][k] * Y[k][j] for k in range(2)) for j in range(2)] for i in range(2)]

A = [[F(2), F(1)], [F(0), F(3)]]
B = [[F(1), F(2)], [F(3), F(4)]]
AB = matmul(A, B)
print("AB =", [[str(x) for x in row] for row in AB])
print("det(A) =", det2(A), " det(B) =", det2(B), " det(AB) =", det2(AB), " det(A)*det(B) =", det2(A) * det2(B))

A_inv = [[F(1, 2), F(-1, 6)], [F(0), F(1, 3)]]
print("A times A_inv =", [[str(x) for x in row] for row in matmul(A, A_inv)])
print("det(A_inv) =", det2(A_inv), " 1/det(A) =", 1 / det2(A))

A_T = [[A[0][0], A[1][0]], [A[0][1], A[1][1]]]
print("det(A transpose) =", det2(A_T))
```
<!-- out:026-04 -->
```text
AB = [['5', '8'], ['9', '12']]
det(A) = 6  det(B) = -2  det(AB) = -12  det(A)*det(B) = -12
A times A_inv = [['1', '0'], ['0', '1']]
det(A_inv) = 1/6  1/det(A) = 1/6
det(A transpose) = 6
```

- `from fractions import Fraction as F` gives the exact fraction type the short name `F`. `F(1, 2)` is one half; `F(-1, 6)` is minus one sixth.
- `matmul(X, Y)` builds the product. The inner `sum(X[i][k] * Y[k][j] for k in range(2))` is row i of X times column j of Y: it adds X[i][0]·Y[0][j] and X[i][1]·Y[1][j].
- `det2(A) * det2(B)` and `det2(AB)` print the same number, −12.
- `matmul(A, A_inv)` prints the identity, which confirms that `A_inv` is the inverse before its determinant is used.
- `A_T` swaps the two off-diagonal entries: the entry in row 0, column 1 of the transpose is `A[1][0]`.
- The last line prints 6, equal to det(A).

#### The size of a determinant is not a measure of sensitivity

**Say it aloud.** `εI` is read "epsilon times the identity matrix"; ε is the Greek letter epsilon, used for a small positive number. `det(εI)=ε²` in two dimensions: "the determinant of epsilon I equals epsilon squared".

**How to think about it.** A **diagonal** matrix has zero entries off its main diagonal. `diag(a, b)` means [[a, 0], [0, b]]: put the listed entries on the main diagonal and zeros elsewhere. Say "diagonal matrix with entries a and b". Thus diag(−2, 3) is [[−2, 0], [0, 3]].

Two different questions are often mixed up.

- "Is A invertible?" Answer from the determinant: nonzero or zero.
- "If the data b changes a little, how much does the solution of Ax = b change, relative to its size?" That is **sensitivity** (also called conditioning). The original text says it is governed by the *ratio* between the largest and the smallest factor by which A stretches a direction. The absolute value of a determinant is the *product* of the stretch factors, and a product does not reveal a ratio. Stretch factors are lengths, so they are never negative; the determinant itself also carries a sign. For a diagonal matrix the stretch factors are the sizes of the diagonal entries: diag(−2, 3) stretches e₁ by 2 and e₂ by 3, the product of the stretch factors is 6, and det = (−2)×3 = −6. (For a matrix that is not diagonal the stretch factors are its singular values, lesson 028.)

For a diagonal matrix with positive diagonal entries, the stretch factors are the diagonal entries themselves: the vector e₁ is scaled by the first entry and e₂ by the second.

**By hand, every step.** Compare three matrices.

1. M₁ = 0.001·I = [[0.001, 0], [0, 0.001]]. det = 0.001×0.001 = 0.000001. Stretch factors 0.001 and 0.001; ratio 0.001/0.001 = 1. Inverse: 1000·I. Solving M₁x = b gives x = 1000·b: every b is multiplied by the same 1000, so a 1% change in b gives a 1% change in x.
2. M₂ = [[1, 0], [0, 0.000001]]. det = 1×0.000001 = 0.000001, the same determinant as M₁. Stretch factors 1 and 0.000001; ratio 1,000,000. Solving M₂x = b gives x = (b₁, 1000000·b₂): errors in b₂ are amplified a million times more than errors in b₁.
3. M₃ = [[1, 1], [1, 1.0001]]. det = 1×1.0001 − 1×1 = 0.0001. This determinant is 100 times *larger* than the other two. Solve M₃x = (2, 2.0001): subtract row one from row two to get 0.0001·x₂ = 0.0001, so x₂ = 1 and x₁ = 2 − 1 = 1. Now change the last number of b by 0.0001, to (2, 2.0002): 0.0001·x₂ = 0.0002, so x₂ = 2 and x₁ = 2 − 2 = 0. A change of 0.0001 in b moved the solution from (1, 1) to (0, 2).

4. Now give all three the same change in b, (0, 0.0001). M₁: x = 1000·b, so x changes by 1000 × (0, 0.0001) = (0, 0.1). M₂: x₂ = 1000000·b₂, so x changes by (0, 1000000 × 0.0001) = (0, 100). M₃: x changes from (1, 1) to (0, 2), by (−1, 1), whose length is √2 ≈ 1.414 (three decimals kept).
5. The ratio of largest to smallest stretch factor: 1 for M₁, 1,000,000 for M₂. M₃ is not diagonal, so its stretch factors are not its entries; snippet 026-05 below computes its ratio with NumPy as about 40,002.

6. Separate an *absolute change* from a *relative change*. Write Δb for the change in b and Δx for the change in x. The symbol ‖·‖ means Euclidean length. Relative input change is ‖Δb‖/‖b‖; relative solution change is ‖Δx‖/‖x‖. Divide the second by the first to measure this perturbation's relative amplification. These ratios need b and x nonzero and Δb nonzero.
7. For M₂, use the snippet's b = (1, 1), x = (1, 1000000). The input change has length 0.0001, so its relative size is 0.0001/√2. The solution change has length 100, so its relative size is 100/√(1 + 10¹²). Divide: [100/√(1 + 10¹²)] / [0.0001/√2] ≈ 1.4142 (four decimals).
8. For M₃, b = (2, 2.0001), x = (1, 1). Relative input change is 0.0001/√(2² + 2.0001²). Relative solution change is √2/√2 = 1. Divide: 1 / [0.0001/√(2² + 2.0001²)] ≈ 28284.9784 (four decimals). For M₁, take b = (1, 1), x = (1000, 1000); both relative changes are 0.0001/√2, so their ratio is 1.

Conclusion: the condition numbers rank *worst-case relative sensitivity* as M₂, then M₃, then M₁. They bound relative amplification over all nonzero right-hand sides and perturbations (lesson 029 derives the bound). The absolute movements 100, √2 and 0.1 do not establish that relative ordering. For the particular right-hand sides used here, M₃ has the greatest relative amplification, and all three amplifications remain below or equal to their condition-number bounds. The determinants alone establish neither comparison: M₁ and M₂ have equal determinants but different condition numbers; M₃ has a larger determinant than M₁ but worse relative conditioning.

**Picture.**

![Two panels, each showing the dashed unit circle and the hatched image of the unit disc under a matrix with determinant 0.25. Left: 0.5 times the identity gives a smaller circle. Right: the diagonal matrix with entries 2.5 and 0.1 gives a long thin ellipse.](../../figures/026_same_det_different_shape.png)

Look first at the two hatched shapes: both have the same area, 0.25·π, because both matrices have determinant 0.25. The dashed circle is the set of inputs of length one; the hatched region is where the map sends the disc inside it. The axes are the two components. On the left every direction is scaled by 0.5, so the image is a circle. On the right one direction is stretched by 2.5 and the other squeezed by 0.1, so the image is a thin ellipse. Conclude: the determinant sees the area only; the shape, which decides sensitivity, is invisible to it.

**Common mistake.** The wrong move is to use `abs(det(A)) < some small number` as a test for "A is singular or badly behaved".

<!-- run:026-05 -->
```python
from fractions import Fraction as F
import math
import numpy as np

small = 0.1 * np.eye(20)                      # 20-by-20, every direction scaled by 0.1
print(f"det(0.1 * I_20) = {np.linalg.det(small):.3e}")
x = np.linalg.solve(small, np.ones(20))
print("solve (0.1 I) x = ones: every entry of x is", x[0], " largest error:", float(np.abs(x - 10).max()))

big = 0.1 * np.eye(400)                       # 400-by-400
print("det(0.1 * I_400) =", np.linalg.det(big), " but (0.1 I) is invertible: its inverse is 10 I")

# M3 = [[1, 1], [1, 1.0001]] in exact arithmetic
a, b, c, d = F(1), F(1), F(1), F(10001, 10000)
print("det(M3) =", a * d - b * c)
for rhs2 in (F(20001, 10000), F(20002, 10000)):
    x2 = (rhs2 - 2) / (d - 1)                 # row two minus row one: (d - 1) x2 = rhs2 - 2
    x1 = 2 - x2
    print(f"M3, right-hand side (2, {float(rhs2)})  solution: ({x1}, {x2})")

# M2 = [[1, 0], [0, 0.000001]] in exact arithmetic: x = (b1, 1000000 * b2)
for rhs2 in (F(1), F(10001, 10000)):
    print(f"M2, right-hand side (1, {float(rhs2)})  solution: (1, {rhs2 * 1000000})")

for name, M in [("M1", [[0.001, 0], [0, 0.001]]), ("M2", [[1, 0], [0, 0.000001]]),
                ("M3", [[1, 1], [1, 1.0001]])]:
    M = np.array(M)
    print(f"{name}: det = {np.linalg.det(M):.6g}   largest stretch / smallest stretch = {np.linalg.cond(M):.6g}")

db = (F(0), F(1, 10000))
for name, b, x, dx in [
    ("M1", (F(1), F(1)), (F(1000), F(1000)), (F(0), F(1, 10))),
    ("M2", (F(1), F(1)), (F(1), F(1000000)), (F(0), F(100))),
    ("M3", (F(2), F(20001, 10000)), (F(1), F(1)), (F(-1), F(1))),
]:
    rel_b = math.hypot(*db) / math.hypot(*b)
    rel_x = math.hypot(*dx) / math.hypot(*x)
    print(f"{name}: relative input change = {rel_b:.8g}   relative solution change = {rel_x:.8g}"
          f"   relative amplification = {rel_x / rel_b:.4f}")
```
<!-- out:026-05 -->
```text
det(0.1 * I_20) = 1.000e-20
solve (0.1 I) x = ones: every entry of x is 10.0  largest error: 0.0
det(0.1 * I_400) = 0.0  but (0.1 I) is invertible: its inverse is 10 I
det(M3) = 1/10000
M3, right-hand side (2, 2.0001)  solution: (1, 1)
M3, right-hand side (2, 2.0002)  solution: (0, 2)
M2, right-hand side (1, 1.0)  solution: (1, 1000000)
M2, right-hand side (1, 1.0001)  solution: (1, 1000100)
M1: det = 1e-06   largest stretch / smallest stretch = 1
M2: det = 1e-06   largest stretch / smallest stretch = 1e+06
M3: det = 0.0001   largest stretch / smallest stretch = 40002
M1: relative input change = 7.0710678e-05   relative solution change = 7.0710678e-05   relative amplification = 1.0000
M2: relative input change = 7.0710678e-05   relative solution change = 0.0001   relative amplification = 1.4142
M3: relative input change = 3.5354455e-05   relative solution change = 1   relative amplification = 28284.9784
```

Line by line: `np.eye(20)` is the 20-by-20 identity matrix as an array, and `0.1 * np.eye(20)` scales every entry. `{...:.3e}` prints a float in scientific notation with three decimals; the determinant is 0.1 multiplied by itself 20 times, about 10⁻²⁰. `np.ones(20)` is a vector of twenty ones, and `np.linalg.solve` finds x with (0.1·I)x = ones; every entry is 10 and the error is zero or of the size of float rounding. For the 400-by-400 matrix the true determinant is 10⁻⁴⁰⁰, which is smaller than the smallest positive float, so the computed determinant is exactly `0.0`: the float **underflowed**. A test "determinant equals zero, so singular" would reject a matrix whose inverse is 10·I. The next lines solve the M₃ system exactly and show the jump from (1, 1) to (0, 2). The M₂ lines change b₂ by the same 0.0001 and the solution moves by 100, from (1, 1000000) to (1, 1000100). The loop over the three matrices uses `np.linalg.cond(M)`, which NumPy's documentation calls the condition number of a matrix: with its default setting it is the 2-norm of M times the 2-norm of M⁻¹, computed with the singular value decomposition. For an invertible square matrix that number is the largest stretch factor divided by the smallest (lesson 029 explains why). It prints 1 for M₁, 1e+06 for M₂ and 40002 (to six significant digits) for M₃, while the determinants put M₃ first and tie M₁ with M₂. The final loop starts with exact fraction inputs, computes approximate lengths and ratios in floating point, and rounds their display. `math.hypot(*b)` takes the Euclidean length of the two entries of b; `rel_x / rel_b` is the relative amplification derived above.

How to notice the mistake: the determinant changes by a factor kⁿ when the matrix is multiplied by k, so its size depends on the units of the data and on the dimension n. The repair: to test invertibility of exact small matrices, use exact arithmetic or rank; to judge sensitivity, use the ratio of largest to smallest stretch (the condition number, taught in lesson 029).

## An eigenvector keeps its direction under a map

A nonzero vector v is an **eigenvector** of a square matrix A with **eigenvalue** λ if `Av=λv`. The map may stretch, shrink, reverse, or annihilate that direction. λ=0 is allowed, but v=0 is excluded because it satisfies Av=λv for every λ and would identify no direction.

Rearrange to `(A−λI)v=0`. A nonzero solution exists exactly when A−λI is singular, hence:

```text
det(A−λI)=0.
```

This is the **characteristic equation**. Its left side is a polynomial in λ. After finding a root, solve its homogeneous system to find the **eigenspace**, `null(A−λI)`, including zero. The nonzero members are the eigenvectors for that λ.

For A=[[2,1],[1,2]], the characteristic polynomial is `(2−λ)²−1=(λ−3)(λ−1)`. For λ=3, the equations require v₂=v₁, so eigenvectors are nonzero multiples of (1,1). For λ=1, they require v₂=−v₁, so use (1,−1). Direct checks give A(1,1)=(3,3) and A(1,−1)=(1,−1).

The **trace** is the sum of diagonal entries. In this 2-by-2 case, the eigenvalue sum is the trace four and the product the determinant three. More generally these identities count eigenvalues with their multiplicities over the complex numbers; the characteristic polynomial's coefficients explain them. That general statement uses polynomial factorization over the complex numbers, including the fundamental theorem of algebra that a nonconstant complex polynomial has a complex root. The general root-existence and factorization proofs are supplied in [lesson 066](../08_deeper_linear_algebra/066_complex_roots_factorization_and_eigenvalues.md). Our concrete examples factor explicitly and do not require an unproved root-finding procedure.

### Step by step: eigenvectors, the characteristic equation, and eigenspaces

#### The definition

**Say it aloud.** `Av=λv` is read symbol by symbol as "A v equals lambda v". λ is the Greek letter lambda. By meaning: "applying the matrix A to the vector v gives the same result as multiplying v by the single number lambda". "Eigen" is said "EYE-gen"; it is a German word for "own": an eigenvector is one of the matrix's own directions.

How not to say it: "A equals lambda". The equation does not say the matrix is a number. It says that *on this one vector* the matrix acts like a number.

**How to think about it.**

1. *What kinds of objects?* A is a square matrix (given). v is a vector that is **not zero** (to be found). λ is a number (to be found). The two sides of Av = λv are both vectors with n entries.
2. *What is fixed and what varies?* A is fixed. The unknowns are the pair (λ, v). There are two unknowns in one equation, which is why finding them takes two stages: first the possible λ, then the v for each λ.
3. *What does it mean geometrically?* Most vectors change direction when A is applied. An eigenvector's image Av lies on the same line through the origin as v. The eigenvalue says what happens along that line: λ > 1 stretches, 0 < λ < 1 shrinks, λ < 0 reverses, λ = 0 sends v to zero, λ = 1 leaves v alone.
4. *Why is v = 0 excluded?* A0 = 0 and λ0 = 0 for every number λ. So v = 0 would "work" with every λ and would single out no direction and no eigenvalue.
5. *Why is λ = 0 allowed?* Av = 0·v = 0 with v ≠ 0 says that v is a nonzero null vector of A. That is meaningful: it happens exactly when A is singular.
6. *Is an eigenvector unique?* No. If Av = λv then A(cv) = cAv = cλv = λ(cv), so every nonzero multiple cv is an eigenvector with the same eigenvalue. Eigenvectors come as whole lines (or larger subspaces) with the origin removed.

**By hand, every step.** *Test two vectors against A = [[2, 1], [1, 2]].*

1. v = (1, 1): Av = (2×1 + 1×1, 1×1 + 2×1) = (3, 3). Is (3, 3) a multiple of (1, 1)? Yes: 3×(1, 1). So v is an eigenvector with λ = 3.
2. v = (1, 0): Av = (2×1 + 1×0, 1×1 + 2×0) = (2, 1). Is (2, 1) a multiple of (1, 0)? A multiple of (1, 0) has second component 0, and 1 ≠ 0. So (1, 0) is not an eigenvector.

#### From Av = λv to det(A − λI) = 0

**Say it aloud.** `(A−λI)v=0` is read "A minus lambda I, times v, equals the zero vector". `det(A−λI)=0` is read "the determinant of A minus lambda I equals zero". By meaning: "lambda is an eigenvalue exactly when subtracting lambda from every diagonal entry of A makes the matrix singular". This equation is the **characteristic equation**, and its left side, as a function of λ, is the **characteristic polynomial**.

**How to think about it.** The derivation turns "find a special vector" into "find when a matrix is singular", because lessons 024 and 025 and the previous section already give tests for "singular". The key move is to gather everything on one side so that the question becomes "does this homogeneous system have a nonzero solution?"

**By hand, every step.** *The derivation, one move at a time.*

1. Start: Av = λv, with v ≠ 0.
2. Subtract λv from both sides: Av − λv = 0. (the right side is now the zero vector)
3. Write λv as λIv: Av − λIv = 0. (Iv = v, lesson 023. This step is needed because "A − λ" would subtract a number from a matrix, which is not defined; A − λI subtracts a matrix from a matrix.)
4. Factor v out on the right: (A − λI)v = 0. (matrix multiplication distributes over matrix addition)
5. Read this as a homogeneous system with coefficient matrix A − λI and unknown v. It has a nonzero solution exactly when its nullspace is not `{0}`. (definition of nullspace, lesson 025)
6. A square matrix has a nonzero null vector exactly when it is singular. (lesson 024)
7. A square matrix is singular exactly when its determinant is zero. (previous section)
8. So: λ is an eigenvalue of A exactly when det(A − λI) = 0.

*What A − λI looks like.* λI has λ on the diagonal and 0 elsewhere. So A − λI is A with λ subtracted from each diagonal entry and the other entries unchanged. For A = [[2, 1], [1, 2]]:

```text
A − λI = [2−λ   1 ]
         [ 1   2−λ]
```

*Stage one: find the eigenvalues.*

1. Apply the 2-by-2 formula: det(A − λI) = (2−λ)(2−λ) − 1×1.
2. Expand the first product: (2−λ)(2−λ) = 4 − 2λ − 2λ + λ² = λ² − 4λ + 4. (distributive law, lesson 011)
3. Subtract 1: λ² − 4λ + 3.
4. Factor: find two numbers with product 3 and sum −4. They are −1 and −3. So λ² − 4λ + 3 = (λ − 1)(λ − 3). (lesson 011)
5. Set equal to zero: (λ − 1)(λ − 3) = 0. A product is zero exactly when a factor is zero. So λ = 1 or λ = 3.
6. Check by substituting: λ = 3 gives (2−3)(2−3) − 1 = (−1)(−1) − 1 = 0. λ = 1 gives (2−1)(2−1) − 1 = 1 − 1 = 0.

*Stage two: for each eigenvalue, find its eigenvectors by solving (A − λI)v = 0.*

For λ = 3:

1. A − 3I = [[2−3, 1], [1, 2−3]] = [[−1, 1], [1, −1]].
2. Row one as an equation: −v₁ + v₂ = 0, so v₂ = v₁.
3. Row two: v₁ − v₂ = 0, the same condition. (`R₂←R₂+R₁` turns row two into a zero row. This must happen: the matrix was made singular on purpose.)
4. v₁ is free. Set v₁ = t: v = (t, t) = t(1, 1).
5. The **eigenspace** for λ = 3 is the set of all t(1, 1), a line through the origin, including the zero vector. The eigenvectors are its nonzero members.
6. Check with the original A: A(1, 1) = (3, 3) = 3(1, 1).

For λ = 1:

1. A − 1I = [[1, 1], [1, 1]].
2. Row one: v₁ + v₂ = 0, so v₂ = −v₁. Row two is the same.
3. Set v₁ = t: v = (t, −t) = t(1, −1).
4. Check: A(1, −1) = (2×1 + 1×(−1), 1×1 + 2×(−1)) = (1, −1) = 1×(1, −1).

*Trace and determinant as checks.*

1. The **trace** is the sum of the diagonal entries: tr(A) = 2 + 2 = 4. The sum of the eigenvalues: 3 + 1 = 4.
2. det(A) = 2×2 − 1×1 = 3. The product of the eigenvalues: 3 × 1 = 3.
3. Why this holds for every 2-by-2 matrix [[a, b], [c, d]]: det(A − λI) = (a−λ)(d−λ) − bc = λ² − (a + d)λ + (ad − bc). So the characteristic polynomial is λ² − (trace)λ + (determinant). If it factors as (λ − λ₁)(λ − λ₂) = λ² − (λ₁ + λ₂)λ + λ₁λ₂, then matching coefficients gives λ₁ + λ₂ = trace and λ₁λ₂ = determinant.

Use these as a fast check on every 2-by-2 eigenvalue calculation.

*An eigenvalue zero.* For the singular matrix S = [[1, 2], [2, 4]]: trace 5, determinant 0, so the characteristic polynomial is λ² − 5λ = λ(λ − 5), with roots 0 and 5. For λ = 0 solve Sv = 0: v₁ + 2v₂ = 0, so v = t(−2, 1), the null vector found in lesson 024. For λ = 5: S − 5I = [[−4, 2], [2, −1]], so −4v₁ + 2v₂ = 0 and v = t(1, 2). Check: S(1, 2) = (1 + 4, 2 + 8) = (5, 10) = 5(1, 2).

**In Python, line by line.** Plain Python: the characteristic polynomial from trace and determinant, its roots from the quadratic formula (lesson 013), and a check of Av = λv.

<!-- run:026-06 -->
```python
import math

def eigenvalues_2x2(m):
    """Real eigenvalues of [[a, b], [c, d]] from lambda^2 - trace*lambda + det = 0."""
    (a, b), (c, d) = m
    trace = a + d
    det = a * d - b * c
    disc = trace * trace - 4 * det           # the discriminant of the quadratic
    print(f"  trace = {trace}, det = {det}, polynomial: lambda^2 - ({trace})*lambda + ({det}), discriminant = {disc}")
    if disc < 0:
        return []                            # no real root
    root = math.sqrt(disc)
    return [(trace + root) / 2, (trace - root) / 2]

def apply(m, v):
    return (m[0][0] * v[0] + m[0][1] * v[1], m[1][0] * v[0] + m[1][1] * v[1])

A = [[2, 1], [1, 2]]
print("A = [[2, 1], [1, 2]]")
print("  eigenvalues:", eigenvalues_2x2(A))
for lam, v in [(3, (1, 1)), (1, (1, -1))]:
    print(f"  v = {v}: A v = {apply(A, v)}, lambda*v = {(lam * v[0], lam * v[1])}")
print("  not an eigenvector: A (1, 0) =", apply(A, (1, 0)))

S = [[1, 2], [2, 4]]
print("S = [[1, 2], [2, 4]]")
print("  eigenvalues:", eigenvalues_2x2(S))
print("  S (-2, 1) =", apply(S, (-2, 1)), "  S (1, 2) =", apply(S, (1, 2)))
```
<!-- out:026-06 -->
```text
A = [[2, 1], [1, 2]]
  trace = 4, det = 3, polynomial: lambda^2 - (4)*lambda + (3), discriminant = 4
  eigenvalues: [3.0, 1.0]
  v = (1, 1): A v = (3, 3), lambda*v = (3, 3)
  v = (1, -1): A v = (1, -1), lambda*v = (1, -1)
  not an eigenvector: A (1, 0) = (2, 1)
S = [[1, 2], [2, 4]]
  trace = 5, det = 0, polynomial: lambda^2 - (5)*lambda + (0), discriminant = 25
  eigenvalues: [5.0, 0.0]
  S (-2, 1) = (0, 0)   S (1, 2) = (5, 10)
```

- `trace = a + d` and `det = a * d - b * c` are the two coefficients of the characteristic polynomial λ² − (trace)λ + (det).
- `disc = trace * trace - 4 * det` is the discriminant b² − 4ac of the quadratic formula, with a = 1, b = −trace, c = det. For A it is 16 − 12 = 4.
- `if disc < 0: return []` returns an empty list when the quadratic has no real root.
- `math.sqrt(disc)` is the square root, a float. The two roots are (trace ± root)/2. For A: (4 + 2)/2 = 3.0 and (4 − 2)/2 = 1.0.
- `apply(m, v)` is the 2-by-2 matrix times a vector, row by row.
- The loop checks each eigenpair: the printed `A v` and `lambda*v` are equal.
- `A (1, 0)` prints (2, 1), which is not a multiple of (1, 0).
- For S the eigenvalues are 5.0 and 0.0; S sends (−2, 1) to (0, 0), which is 0 times (−2, 1), and (1, 2) to (5, 10).

Now the libraries. NumPy has two functions: `np.linalg.eig` for any square matrix and `np.linalg.eigh` for symmetric matrices (a matrix equal to its transpose, like A). SymPy's `eigenvects` works exactly.

<!-- run:026-07 -->
```python
import numpy as np
import sympy as sp

A = np.array([[2.0, 1.0],
              [1.0, 2.0]])

values, vectors = np.linalg.eig(A)
print("eig: dtype of the eigenvalues:", values.dtype)
print("eig: largest imaginary part:", float(np.abs(values.imag).max()))
order = np.argsort(values.real)                       # positions that sort the eigenvalues upward
for i in order:
    lam = float(values[i].real)
    v = vectors[:, i].real
    v = v if v[np.argmax(np.abs(v))] > 0 else -v      # fix the sign: entry of largest size positive
    print(f"eig: lambda = {lam:.6f}  unit eigenvector = {np.round(v, 6)}  length = {np.linalg.norm(v):.6f}"
          f"  A v - lambda v = {np.round(A @ v - lam * v, 12)}")

values_h, vectors_h = np.linalg.eigh(A)
print("eigh: eigenvalues (ascending):", np.round(values_h, 6), " dtype:", values_h.dtype)

for lam, multiplicity, basis in sp.Matrix([[2, 1], [1, 2]]).eigenvects():
    print("SymPy: lambda =", lam, " algebraic multiplicity =", multiplicity,
          " eigenvector =", list(basis[0]))
```
<!-- out:026-07 -->
```text
eig: dtype of the eigenvalues: complex128
eig: largest imaginary part: 0.0
eig: lambda = 1.000000  unit eigenvector = [ 0.707107 -0.707107]  length = 1.000000  A v - lambda v = [0. 0.]
eig: lambda = 3.000000  unit eigenvector = [0.707107 0.707107]  length = 1.000000  A v - lambda v = [0. 0.]
eigh: eigenvalues (ascending): [1. 3.]  dtype: float64
SymPy: lambda = 1  algebraic multiplicity = 1  eigenvector = [-1, 1]
SymPy: lambda = 3  algebraic multiplicity = 1  eigenvector = [1, 1]
```

- `values, vectors = np.linalg.eig(A)` returns two arrays. `values` holds the eigenvalues. `vectors` is a matrix whose **columns** are eigenvectors: column `i` belongs to `values[i]`.
- `values.dtype` is the type of number in the array. On the NumPy installed here (2.5.4) the run prints `complex128`: `eig` returned complex numbers although every imaginary part is zero, as the second line confirms. The NumPy documentation says that a result with zero imaginary part is cast to a real type; the run on this machine does not show that. Trust the run: check `.dtype`, confirm that the imaginary parts are zero, then take `.real`.
- `np.argsort(values.real)` gives the positions that would sort the eigenvalues from small to large. The documentation says the eigenvalues "are not necessarily ordered", so the snippet sorts them itself.
- `vectors[:, i]` is column i. NumPy returns eigenvectors of length one, so (1, 1)/√2 appears as (0.707107, 0.707107) after rounding to six decimals. The sign is arbitrary (−v is an eigenvector too), so the snippet flips each vector to make its entry of largest size (largest absolute value) positive. `np.abs(v)` takes the size of each entry, `np.argmax` gives the position of the largest one (the first such position if two are equal in size, as in (0.707107, 0.707107)), and `v[...] > 0` asks whether the entry at that position is positive. This is not the same as the largest entry: for v = (−0.8, 0.6) the largest entry is 0.6, but the entry of largest size is −0.8, so the line flips v to (0.8, −0.6).
- `np.linalg.norm(v)` is the Euclidean length (lesson 022). `A @ v - lam * v` is the **residual** of the eigen-equation; it prints as zeros.
- `np.linalg.eigh(A)` is for symmetric matrices: it returns real numbers (`float64`) in ascending order.
- `sp.Matrix(...).eigenvects()` returns, for each eigenvalue, a triple: the eigenvalue, its **algebraic multiplicity** (how many times it occurs as a root of the characteristic polynomial; both roots here occur once, so it prints 1), and a list of basis vectors of its eigenspace. The section on repeated roots compares this count with a second one, the geometric multiplicity. SymPy prints (−1, 1) for λ = 1, which is −1 times the hand answer (1, −1): the same line.

**Picture.**

![The plane with two lines through the origin, one along (1, 1) and one along (1, minus 1). Six dotted unit input arrows; for each, a solid arrow shows A v. The two outputs for inputs on the lines stay on those lines; the other four outputs point in a different direction from their inputs.](../../figures/026_eigen_directions.png)

**Moving picture.** [Signed area and eigen-directions](../../viz/pages/026_determinant_and_eigenvectors.html) It first moves the unit square through the determinant examples, with signed areas 6 and −1. It then uses A = [[2, 1], [1, 2]]: the area factor is 3, and the eigen-directions have eigenvalues 3 and 1. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, square-motion and vector-angle sliders, matrix and picture choices, and an eigen-direction switch, 2 questions to answer before you look, and a Python program that prints the same numbers. First compute det A, A(1, 1) and A(1, −1) by hand.

Look first at the two thin lines through the origin: solid green along (1, 1) and dash-dotted pink along (1, −1). These are the two eigenspaces. Every arrow starts at the origin. Each dotted black arrow is an input v of length one (the two unlabelled ones to three decimal places), and each solid arrow is an output Av. The labels pair four inputs with their outputs: (1, 1)/√2, (1, −1)/√2, (1, 0) and (0, 1). The two unlabelled inputs point up-left and down-left: the up-left input (−0.5, 0.866) goes to the short, nearly vertical orange output (−0.134, 1.232), and the down-left input (−0.966, −0.259) goes to the long orange output (−2.191, −1.484). The axes are the two components. Blue outputs lie on the same line as their inputs: on the green line the output is three times as long as the input, and on the pink line the output equals the input (it covers the dotted arrow). Red outputs point in a different direction from their inputs: those inputs are not eigenvectors. Conclude: a matrix turns most vectors, and its eigenvectors are the exceptions that are only scaled.

![A graph of three curves against lambda. A solid blue parabola crosses zero at lambda equals 1 and 3. A dashed orange parabola touches zero at lambda equals 1 without crossing. A dotted red parabola stays above zero, with lowest value 1.](../../figures/026_characteristic_polynomials.png)

This second picture shows eigenvalues as roots. The horizontal axis is the candidate eigenvalue λ; the vertical axis is the value of det(A − λI). The solid blue curve is the characteristic polynomial of A = [[2, 1], [1, 2]]: it equals zero at λ = 1 and λ = 3, the two marked points. The dashed orange and dotted red curves belong to two matrices of the later section on repeated roots; return to this picture there.

**Common mistake.** The wrong move is to compare a computed eigenvector with a hand-computed one using equality.

<!-- run:026-08 -->
```python
import numpy as np

A = np.array([[2.0, 1.0],
              [1.0, 2.0]])
values, vectors = np.linalg.eig(A)
i = int(np.argmax(values.real))                 # position of the largest eigenvalue, 3
v = vectors[:, i].real
hand = np.array([1.0, 1.0])

print("entrywise equal to (1, 1):", bool(np.all(v == hand)))
cross = v[0] * hand[1] - v[1] * hand[0]         # zero exactly when v and hand are on one line
print("on the same line as (1, 1):", bool(abs(cross) < 1e-12))
print("satisfies A v = 3 v:", bool(np.allclose(A @ v, 3 * v)))
```
<!-- out:026-08 -->
```text
entrywise equal to (1, 1): False
on the same line as (1, 1): True
satisfies A v = 3 v: True
```

The first test prints `False` and would lead you to think that NumPy or your hand work is wrong. Neither is: NumPy's vector has length one, and may have the opposite sign. How to notice: a nonzero multiple of an eigenvector is still an eigenvector. Here the eigenspace for λ = 3 is one-dimensional, so comparing lines is enough. For an eigenspace of higher dimension, two valid eigenvectors can lie on different lines: for A = I, (1, 0) and (0, 1) both have eigenvalue 1, but their cross-multiplication is 1×1 − 0×0 = 1. The repair: check the equation Av = λv with `np.allclose`, which compares arrays up to a small tolerance. Compare lines only when the eigenspace is one-dimensional. To compare complete bases of a larger eigenspace, compare their spans (lesson 025). With two components there is only one pair of positions, so the test is the single number `v[0] * hand[1] - v[1] * hand[0]`; for longer vectors, test every pair of positions as lesson 025 does. Both tests also pass for the zero vector: for v = (0, 0), the cross-multiplication is 0×1 − 0×1 = 0 and A(0, 0) = (0, 0) = 3·(0, 0). The zero vector lies on every line through the origin, and it is not an eigenvector. So also check that v is not zero, for example `np.linalg.norm(v) > 0`; NumPy's eigenvectors have length one, so they pass.

**Why a researcher cares.** Eigenvalues describe repeated matrix updates. For gradient descent on a fixed quadratic loss, the Hessian H is the symmetric matrix of second derivatives that describes curvature. Assume every eigenvalue of H is positive; this is the **positive-definite** case, a bowl with upward curvature in every direction (lesson 028). In coordinates measured from its minimum, one step is w ← (I − ηH)w. Each eigen-coordinate is multiplied by 1 − ηλ. Convergence from every starting point requires |1 − ηλ| < 1, or 0 < ηλ < 2, for every eigenvalue. Under these assumptions this becomes 0 < η < 2/λ_max, where λ_max is the largest eigenvalue. Problem 6 derives it for [[2, 1], [1, 2]]. Without positive curvature, the upper bound alone fails: H = diag(3, −1) and η = 0.1 give factors 0.7 and 1.1, so a nonzero second coordinate grows.

Section 18.2 of [Chapter 18: optimization](../../../tutorial/18_optimization_deep_dive.md) gives the coordinate factor 1 − ηλ for its quadratic example. Section 17.5 of [Chapter 17](../../../tutorial/17_linear_algebra_deeper.md) introduces Hessian eigenvalues, and [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py) (line 204) computes the eigenvalues of [[2, 1], [1, 2]] with `np.linalg.eigh`. In the positive-definite quadratic setting, choosing the learning rate from average curvature can miss the stricter limit imposed by the largest curvature. A general loss need not have a fixed positive-definite Hessian.

## A change of basis can reveal independent updates

Let P contain a basis of eigenvectors as its columns and let D be diagonal with their eigenvalues in the corresponding order. Columnwise, `AP=PD`, so:

```text
A=PDP⁻¹.
```

This is **diagonalization**. The operation P⁻¹ converts input coordinates into eigenvector-basis coordinates, D scales those independently, and P converts back. Multiplication cancels intermediate P⁻¹P factors, giving `A^k=PD^kP⁻¹` for nonnegative integers k.

For the symmetric example, use P=[[1,1],[1,−1]] and `P⁻¹=(1/2)P`. The vector x=(4,2) has eigenbasis coordinates (3,1). After two applications of A, those coordinates become `(3²×3,1²×1)=(27,1)`, so the output is `(28,26)`. Direct multiplication first gives (10,8), then (28,26).

Eigenvectors belonging to distinct eigenvalues are independent. For two, if av₁+bv₂=0, apply A and subtract λ₂ times the original equality to get `a(λ₁−λ₂)v₁=0`; distinct eigenvalues and nonzero v₁ imply a=0, then b=0. The general statement follows by repeating this elimination argument. Thus n distinct eigenvalues provide a basis in n dimensions, but repeated eigenvalues require checking eigenspace dimensions.

### Step by step: diagonalization as three coordinate operations

#### AP = PD and A = PDP⁻¹

**Say it aloud.** `AP=PD` is read "A P equals P D". By meaning: "A applied to each eigenvector column of P gives that column times its eigenvalue". `A=PDP⁻¹` is read "A equals P D P inverse". By meaning, read from right to left, because the factor nearest the vector acts first: "change to eigenvector coordinates (P inverse), scale each coordinate by its eigenvalue (D), change back to ordinary coordinates (P)". `A^k=PD^kP⁻¹` is read "A to the power k equals P, D to the power k, P inverse".

A **diagonal** matrix has zeros everywhere off its main diagonal. `diag(3, 1)` means the diagonal matrix with diagonal entries 3 and 1.

How not to say it: "A equals D". A and D are different matrices. They describe the same map in two different bases.

**How to think about it.**

1. *What kinds of objects?* P is a square matrix whose columns are eigenvectors of A. D is a diagonal matrix of eigenvalues. P⁻¹ exists only if the columns of P are independent, which means the eigenvectors form a basis.
2. *What must match?* Column i of P must be an eigenvector for the i-th diagonal entry of D. Same order in both.
3. *What does each factor do?* Lesson 025 showed that the coordinates c of x relative to a basis solve Pc = x, so c = P⁻¹x. So P⁻¹ turns a vector into its coordinate list relative to the eigenvector basis. D multiplies coordinate i by eigenvalue i. P turns a coordinate list back into the vector.
4. *Why is this useful?* In eigenvector coordinates the map does not mix the coordinates: each one is multiplied by its own number. Applying the map k times multiplies coordinate i by λᵢ, k times: by λᵢᵏ.
5. *What would break it?* Too few independent eigenvectors: then no invertible P exists. The next section gives examples.
6. *What is it NOT saying?* It does not say every matrix can be diagonalized, and it does not say P is unique: any nonzero multiples of the eigenvectors, in any order (with D reordered to match), also work.

**By hand, every step.** A = [[2, 1], [1, 2]], eigenvectors p₁ = (1, 1) with λ = 3 and p₂ = (1, −1) with λ = 1.

```text
P = [1  1]      D = [3 0]
    [1 −1]          [0 1]
```

*Check AP = PD, entry by entry.*

1. AP, top-left: (row one of A)·(column one of P) = 2×1 + 1×1 = 3. Top-right: 2×1 + 1×(−1) = 1. Bottom-left: 1×1 + 2×1 = 3. Bottom-right: 1×1 + 2×(−1) = −1. So AP = [[3, 1], [3, −1]].
2. Read AP by columns: column one is (3, 3) = 3p₁ = Ap₁, and column two is (1, −1) = 1p₂ = Ap₂. The columns of AP are A applied to the columns of P.
3. PD, top-left: 1×3 + 1×0 = 3. Top-right: 1×0 + 1×1 = 1. Bottom-left: 1×3 + (−1)×0 = 3. Bottom-right: 1×0 + (−1)×1 = −1. So PD = [[3, 1], [3, −1]].
4. Read PD by columns: multiplying by a diagonal matrix on the right scales column one of P by 3 and column two by 1.
5. AP = PD.

*Find P⁻¹.*

6. Compute P·P: top-left 1×1 + 1×1 = 2; top-right 1×1 + 1×(−1) = 0; bottom-left 1×1 + (−1)×1 = 0; bottom-right 1×1 + (−1)×(−1) = 2. So P·P = 2I.
7. Divide by 2: P·(½P) = I. So P⁻¹ = ½P = [[1/2, 1/2], [1/2, −1/2]]. (For this P only. In general find P⁻¹ by elimination, lesson 024.)

*From AP = PD to A = PDP⁻¹.*

8. Multiply both sides of AP = PD on the right by P⁻¹: APP⁻¹ = PDP⁻¹. (the same operation on both sides; the side matters because matrix multiplication does not commute)
9. PP⁻¹ = I and AI = A: A = PDP⁻¹.

*Follow one vector, x = (4, 2), through two applications of A.*

10. Change to eigenvector coordinates: P⁻¹x = (½×4 + ½×2, ½×4 − ½×2) = (3, 1). Meaning: x = 3p₁ + 1p₂. Check: 3(1, 1) + (1, −1) = (4, 2).
11. Apply D twice: the first coordinate is multiplied by 3 twice, 3 × 3² = 27. The second is multiplied by 1 twice, 1 × 1² = 1. Coordinates after two steps: (27, 1).
12. Change back: P(27, 1) = (1×27 + 1×1, 1×27 + (−1)×1) = (28, 26).
13. Check by the direct route. Ax = (2×4 + 1×2, 1×4 + 2×2) = (10, 8). A(10, 8) = (2×10 + 1×8, 1×10 + 2×8) = (28, 26). The same.

*Why A^k = PD^kP⁻¹.*

14. A² = (PDP⁻¹)(PDP⁻¹). (substitute A = PDP⁻¹ twice)
15. Regroup: PD(P⁻¹P)DP⁻¹. (associative law of matrix multiplication)
16. P⁻¹P = I: PD·I·DP⁻¹ = PD²P⁻¹.
17. Each further factor of A adds one more D in the middle by the same cancellation. So A^k = PD^kP⁻¹.
18. D^k is found entry by entry: diag(3, 1)^k = diag(3^k, 1^k) = diag(3^k, 1).
19. Multiply out for this A: PD^k = [[3^k, 1], [3^k, −1]]; then times P⁻¹ = ½P: A^k = ½[[3^k + 1, 3^k − 1], [3^k − 1, 3^k + 1]].
20. Check k = 1: ½[[4, 2], [2, 4]] = [[2, 1], [1, 2]] = A. Check k = 2: ½[[10, 8], [8, 10]] = [[5, 4], [4, 5]], and directly A² has top-left 2×2 + 1×1 = 5 and top-right 2×1 + 1×2 = 4.

**In Python, line by line.** Plain Python with exact fractions: build P, D and P⁻¹, check the factorization, and follow x.

<!-- run:026-09 -->
```python
from fractions import Fraction as F

def matmul(X, Y):
    return [[sum(X[i][k] * Y[k][j] for k in range(2)) for j in range(2)] for i in range(2)]

def apply(M, v):
    return [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]]

def show(M):
    return [[str(x) for x in row] for row in M]

A = [[F(2), F(1)], [F(1), F(2)]]
P = [[F(1), F(1)], [F(1), F(-1)]]            # columns: (1, 1) and (1, -1)
D = [[F(3), F(0)], [F(0), F(1)]]             # eigenvalues in the same order
P_inv = [[F(1, 2), F(1, 2)], [F(1, 2), F(-1, 2)]]

print("P P_inv   =", show(matmul(P, P_inv)))
print("A P       =", show(matmul(A, P)))
print("P D       =", show(matmul(P, D)))
print("P D P_inv =", show(matmul(matmul(P, D), P_inv)))

x = [F(4), F(2)]
coords = apply(P_inv, x)
print("eigenvector coordinates of x:", [str(c) for c in coords])
scaled = [3**2 * coords[0], 1**2 * coords[1]]
print("after two applications:      ", [str(c) for c in scaled])
print("back in ordinary coordinates:", [str(c) for c in apply(P, scaled)])
print("direct: A x =", [str(c) for c in apply(A, x)], "  A A x =", [str(c) for c in apply(A, apply(A, x))])
```
<!-- out:026-09 -->
```text
P P_inv   = [['1', '0'], ['0', '1']]
A P       = [['3', '1'], ['3', '-1']]
P D       = [['3', '1'], ['3', '-1']]
P D P_inv = [['2', '1'], ['1', '2']]
eigenvector coordinates of x: ['3', '1']
after two applications:       ['27', '1']
back in ordinary coordinates: ['28', '26']
direct: A x = ['10', '8']   A A x = ['28', '26']
```

- `matmul` is the 2-by-2 matrix product, as in snippet 026-04. `apply` is the matrix-vector product, as in snippet 026-06, except that here it returns a list instead of a tuple. `show` turns fractions into short strings for printing.
- `P` is written by rows, so its columns are read downward: the first column is (1, 1), the second is (1, −1).
- `matmul(P, P_inv)` prints the identity: this confirms P⁻¹.
- `matmul(A, P)` and `matmul(P, D)` print the same matrix, [[3, 1], [3, −1]].
- `matmul(matmul(P, D), P_inv)` multiplies three matrices, left pair first, and prints A.
- `coords = apply(P_inv, x)` is step 10: the coordinate list (3, 1).
- `scaled = [3**2 * coords[0], 1**2 * coords[1]]` is step 11. `**` is "to the power": `3**2` is 9.
- `apply(P, scaled)` is step 12 and prints (28, 26). The last line is the direct route.

Now NumPy for a larger power, k = 10, by three routes.

<!-- run:026-10 -->
```python
import numpy as np

A = np.array([[2, 1],
              [1, 2]])
k = 10

by_power = np.linalg.matrix_power(A, k)
print("matrix_power(A, 10):")
print(by_power)

closed_form = [[(3**k + 1) // 2, (3**k - 1) // 2],
               [(3**k - 1) // 2, (3**k + 1) // 2]]
print("closed form (1/2)[[3^k + 1, 3^k - 1], [3^k - 1, 3^k + 1]]:", closed_form)

P = np.array([[1.0, 1.0], [1.0, -1.0]])
D_k = np.diag([3.0**k, 1.0**k])
via_eigen = P @ D_k @ np.linalg.inv(P)
print("P D^k P^-1 (floats):")
print(via_eigen)
print("all three agree:", bool(np.array_equal(by_power, np.array(closed_form))) and bool(np.allclose(via_eigen, by_power)))
```
<!-- out:026-10 -->
```text
matrix_power(A, 10):
[[29525 29524]
 [29524 29525]]
closed form (1/2)[[3^k + 1, 3^k - 1], [3^k - 1, 3^k + 1]]: [[29525, 29524], [29524, 29525]]
P D^k P^-1 (floats):
[[29525. 29524.]
 [29524. 29525.]]
all three agree: True
```

- `np.linalg.matrix_power(A, k)` computes the product of k copies of A. For positive k it uses repeated squaring (source 10), rather than k passes through a multiplication loop. The array uses fixed-width integers (`int64` here). For k = 10, all entries and intermediate products fit, so the result is exact. Larger powers can overflow: at k = 41 the exact top-left entry is (3⁴¹ + 1)/2 = 18236498188585393202, beyond the `int64` maximum 9223372036854775807; the local NumPy run returns −210245885124158414 there. The closed form below uses Python integers, which expand to hold larger values (source 16).
- `closed_form` is the formula from step 19. `//` is integer division; 3^k ± 1 is even, so nothing is lost.
- `np.diag([3.0**k, 1.0**k])` builds a diagonal matrix from a list of diagonal entries: this is D^k.
- `np.linalg.inv(P)` is the inverse of P. `P @ D_k @ np.linalg.inv(P)` multiplies left to right.
- `np.array_equal` tests exact equality of two arrays; `np.allclose` tests equality up to a small tolerance, which is the right test once floats are involved.
- Read the output: the three routes agree. For k = 10, the installed `matrix_power` uses four matrix products: A² = A·A, A⁴ = A²·A², A⁸ = A⁴·A⁴, A¹⁰ = A²·A⁸. Given P and P⁻¹, the diagonalization route raises two scalar eigenvalues to the tenth power and uses two matrix products to reconstruct A¹⁰. Finding the eigenbasis and computing its inverse are additional work; this snippet is not a timing comparison.

#### Eigenvectors for distinct eigenvalues are independent

**Say it aloud.** "Eigenvectors that belong to different eigenvalues are linearly independent." "Distinct" means "different from each other".

**How to think about it.** Diagonalization needs n independent eigenvectors. This fact supplies them for free when the n eigenvalues are all different. It does not say anything when eigenvalues repeat: then you must count the eigenvectors you can find.

**By hand, every step.** *The proof for two eigenvectors, slowed down.*

To show: if Av₁ = λ₁v₁ and Av₂ = λ₂v₂ with v₁ ≠ 0, v₂ ≠ 0 and λ₁ ≠ λ₂, then av₁ + bv₂ = 0 forces a = 0 and b = 0.

1. Suppose av₁ + bv₂ = 0. Call this equation (1).
2. Apply A to both sides of (1): A(av₁ + bv₂) = A0 = 0.
3. Use linearity on the left: aAv₁ + bAv₂ = 0.
4. Use the eigenvector equations: aλ₁v₁ + bλ₂v₂ = 0. Call this equation (2). **This uses that v₁ and v₂ are eigenvectors.**
5. Multiply equation (1) by the number λ₂: aλ₂v₁ + bλ₂v₂ = 0. Call this equation (3).
6. Subtract (3) from (2): the v₂ terms are bλ₂v₂ − bλ₂v₂ = 0, and the v₁ terms are aλ₁v₁ − aλ₂v₁. So a(λ₁ − λ₂)v₁ = 0.
7. v₁ ≠ 0, so the number a(λ₁ − λ₂) must be zero. **This uses v₁ ≠ 0.** (a nonzero number times a nonzero vector is not the zero vector)
8. λ₁ − λ₂ ≠ 0. **This uses that the eigenvalues are distinct.** So a = 0.
9. Put a = 0 into (1): bv₂ = 0. v₂ ≠ 0, so b = 0.

With numbers: for p₁ = (1, 1) and p₂ = (1, −1), a(1, 1) + b(1, −1) = (a + b, a − b) = (0, 0) gives a + b = 0 and a − b = 0; adding gives 2a = 0, so a = 0, then b = 0.

Drop the hypothesis "distinct" and the conclusion can fail: for the identity matrix, (1, 0) and (2, 0) are both eigenvectors with eigenvalue 1, and they are dependent.

*Any number of eigenvectors, by induction (lesson 010).* The original text says the general statement "follows by repeating this elimination argument". Here is the repetition written out.

To show: if v₁, ..., v_k are eigenvectors of A with eigenvalues λ₁, ..., λ_k, all different from each other, then v₁, ..., v_k are independent.

1. Base case k = 1: a list of one vector is independent exactly when the vector is not zero (lesson 025), and an eigenvector is not zero.
2. Induction step. Assume the statement for k − 1 eigenvectors. Suppose c₁v₁ + ... + c_kv_k = 0. Call this (1).
3. Apply A and use Av_i = λ_iv_i: c₁λ₁v₁ + ... + c_kλ_kv_k = 0. Call this (2).
4. Multiply (1) by λ_k and subtract it from (2). The v_k terms cancel: c₁(λ₁ − λ_k)v₁ + ... + c_{k−1}(λ_{k−1} − λ_k)v_{k−1} = 0.
5. This is a combination of k − 1 eigenvectors with different eigenvalues, so by the assumption every coefficient c_i(λ_i − λ_k) is zero.
6. Each λ_i − λ_k with i < k is nonzero (the eigenvalues are all different), so c₁ = ... = c_{k−1} = 0.
7. Then (1) says c_kv_k = 0 with v_k ≠ 0, so c_k = 0. All coefficients are zero: the list is independent.

With k = 2 this is the proof above.

*Bases of different eigenspaces put together stay independent.* This is what a diagonalization needs when some eigenspace has dimension 2 or more. Let λ₁, ..., λ_m be different eigenvalues, and for each one take a basis of its eigenspace. Put all these basis vectors into one list.

1. Suppose a combination of the whole list equals 0. Group its terms by eigenspace: u₁ + ... + u_m = 0, where u_j is the part of the combination that uses the basis of eigenspace j. Each u_j lies in eigenspace j, because an eigenspace is a subspace.
2. If some of the u_j were nonzero, those u_j would be eigenvectors with different eigenvalues whose sum (all coefficients 1) is zero: a dependence, which the induction above rules out. So every u_j = 0.
3. Each u_j = 0 is a combination of one basis of one eigenspace that equals zero, so all its coefficients are zero (independence of that basis).
4. So every coefficient in the whole list is zero: the combined list is independent.

**Picture.**

![The plane with the line along (1, 1) and three marked points: x equals (4, 2), A x equals (10, 8) and A squared x equals (28, 26). Each point is reached by a dashed arrow along (1, 1), equal to 3, 9 and 27 times (1, 1), followed by the same short arrow (1, minus 1).](../../figures/026_eigenbasis_route.png)

Look first at the three black markers: the circle is x = (4, 2), the square is Ax = (10, 8), the diamond is A²x = (28, 26). The axes are the ordinary first and second components. Each marker is reached in two moves: a dashed green arrow from the origin along the direction (1, 1), then a short solid pink arrow in the direction (1, −1). The green move has coordinate 3, then 9, then 27: it triples at every step. The pink move is the same arrow 1·(1, −1) every time. Conclude: in the eigenvector basis, applying A is two separate multiplications, by 3 and by 1, and nothing else.

**Common mistake.** The wrong move is to list the eigenvalues in D in a different order from the eigenvector columns of P. (The original text asks you to explain why the orders must match.)

<!-- run:026-11 -->
```python
from fractions import Fraction as F

def matmul(X, Y):
    return [[sum(X[i][k] * Y[k][j] for k in range(2)) for j in range(2)] for i in range(2)]

def show(M):
    return [[str(x) for x in row] for row in M]

P = [[F(1), F(1)], [F(1), F(-1)]]              # columns (1, 1) then (1, -1)
P_inv = [[F(1, 2), F(1, 2)], [F(1, 2), F(-1, 2)]]
D_right = [[F(3), F(0)], [F(0), F(1)]]         # 3 belongs to (1, 1); 1 belongs to (1, -1)
D_wrong = [[F(1), F(0)], [F(0), F(3)]]         # same eigenvalues, wrong order

print("matching order:", show(matmul(matmul(P, D_right), P_inv)))
print("wrong order:   ", show(matmul(matmul(P, D_wrong), P_inv)))

P_swapped = [[F(1), F(1)], [F(-1), F(1)]]      # columns (1, -1) then (1, 1)
P_swapped_inv = [[F(1, 2), F(-1, 2)], [F(1, 2), F(1, 2)]]
print("columns swapped AND D swapped:", show(matmul(matmul(P_swapped, D_wrong), P_swapped_inv)))
```
<!-- out:026-11 -->
```text
matching order: [['2', '1'], ['1', '2']]
wrong order:    [['2', '-1'], ['-1', '2']]
columns swapped AND D swapped: [['2', '1'], ['1', '2']]
```

The wrong order produces [[2, −1], [−1, 2]], a different matrix from A: it stretches (1, −1) by 3 and leaves (1, 1) alone. No error message appears; the product is a valid matrix, only not the one intended. How to notice: multiply PDP⁻¹ out and compare it with A, or check one column: A times column i of P must equal D's i-th diagonal entry times that column. The repair: keep eigenvalue i with eigenvector column i. Any order is fine as long as it is the same order in P and D, as the last line shows.

**Why a researcher cares.** "Relate powers of a matrix to repeated updates" is one of this lesson's goals, and it is how optimization and iteration are analysed. If an update rule is w ← Mw, then after k steps w = M^k w₀. When M has an eigenvector basis, each eigen-coordinate of w is multiplied by λᵢᵏ: a coordinate with |λᵢ| < 1 dies out, and a nonzero coordinate with |λᵢ| > 1 explodes. If, in addition, one eigenvalue has strictly the largest |λᵢ| and w₀ has a nonzero coordinate along its eigenvector, that direction dominates. Each condition matters: Part 2 of the investigation below starts with coordinate zero along the eigenvalue 3 and never moves; diag(2, −2) has two eigenvalues of the same size 2 and neither direction wins; and the shear J of the next section has no eigenvector basis. Problem 6 at the end applies this to the update w ← (I − ηA)w, the linear model of gradient descent, and recovers the stability limit quoted from section 18.2 of [Chapter 18](../../../tutorial/18_optimization_deep_dive.md). Section 20 of [Math foundations 2](../../../tutorial/00_math_foundations_2_linear_algebra.md) uses the same expansion to explain power iteration; its code is the item `eigen` in [code/math/math2.py](../../../code/math/math2.py) (line 116). What goes wrong when this is misunderstood: treating the entries of a matrix as if they acted independently, when only the eigen-coordinates do.

## Repeated roots do not guarantee enough eigenvectors

Consider J=[[1,1],[0,1]]. Its characteristic polynomial is `(1−λ)²`, so the eigenvalue one occurs twice as a polynomial root. Yet `(J−I)v=0` forces v₂=0: its eigenspace has dimension one. There cannot be a two-vector eigenbasis, so J is not diagonalizable.

The repeated polynomial-root count is **algebraic multiplicity**; eigenspace dimension is **geometric multiplicity**. They differ here. In contrast, I has eigenvalue one twice and every vector is an eigenvector when nonzero, giving eigenspace dimension two. The list of eigenvalues alone does not determine diagonalizability.

Indeed `J^k=[[1,k],[0,1]]`, verified by induction. Repeated application can grow a component linearly even though both eigenvalues equal one. Claims about powers must account for eigenvectors and possible non-diagonal structure.

Real matrices can also have no real eigenvectors. The quarter-turn R=[[0,−1],[1,0]] has characteristic equation λ²+1=0. Its eigenvalues are ±i over ℂ. Over real coordinates, a nonzero vector rotates to a perpendicular direction instead of staying on its own line. The field in which you seek eigenvalues matters.

### Step by step: counting eigenvectors, and matrices with no real ones

#### Algebraic and geometric multiplicity

**Say it aloud.** "The **algebraic multiplicity** of λ" is "how many times λ occurs as a root of the characteristic polynomial". "The **geometric multiplicity** of λ" is "the dimension of the eigenspace of λ", which is "how many independent eigenvectors λ has". "**Diagonalizable**" is said "die-AG-on-al-ize-able": "has a basis of eigenvectors".

How not to say it: "the matrix has eigenvalue 1 twice, so it has two eigenvectors". The count of roots and the count of independent eigenvectors are two different counts.

**How to think about it.**

1. *What kinds of objects?* Both multiplicities are whole numbers attached to one eigenvalue of one matrix.
2. *How is each computed?* Algebraic: factor the characteristic polynomial and count the factor (λ − λ₀). Geometric: solve (A − λ₀I)v = 0 and count the free variables; by rank-nullity (lesson 025) that is n − rank(A − λ₀I).
3. *How do they compare?* The geometric multiplicity is at least 1 and at most the algebraic multiplicity. (The lower bound: λ₀ is an eigenvalue, so there is at least one eigenvector. The upper bound is a theorem; this lesson does not prove it.)
4. *When is a matrix diagonalizable?* First fix the number system: real eigenvalues and real eigenvectors only (over ℝ), or complex ones allowed (over ℂ). In that number system, add up the geometric multiplicities of all the eigenvalues. If the total is n, put together a basis of each eigenspace: the combined list has n vectors, it is independent (proved in the section on diagonalization, "Bases of different eigenspaces put together stay independent"), and n independent vectors in an n-dimensional space are a basis (lesson 025). That basis is the P of a diagonalization. If the total is less than n, there is no eigenvector basis in that number system. The answer can depend on the number system: the quarter turn R below has total 0 over ℝ and total 1 + 1 = 2 over ℂ.
5. *Smallest examples.* The identity I and the shear J = [[1, 1], [0, 1]] have the same characteristic polynomial, (1 − λ)². I has two independent eigenvectors; J has one.

**By hand, every step.** *The shear J = [[1, 1], [0, 1]].*

1. J − λI = [[1−λ, 1], [0, 1−λ]].
2. det(J − λI) = (1−λ)(1−λ) − 1×0 = (1−λ)².
3. (1−λ)² = 0 exactly when λ = 1. The factor (1 − λ) appears twice: algebraic multiplicity 2.
4. Eigenspace: solve (J − 1·I)v = 0. J − I = [[0, 1], [0, 0]].
5. Row one as an equation: 0·v₁ + 1·v₂ = 0, so v₂ = 0. Row two: 0 = 0, no condition.
6. v₁ is free. v = (t, 0) = t(1, 0). The eigenspace is the line spanned by (1, 0): dimension 1. Geometric multiplicity 1.
7. Rank-nullity check: J − I has one pivot (in column two), rank 1, so nullity = 2 − 1 = 1.
8. A basis of ℝ² needs two independent vectors. J has only one independent eigenvector. So no eigenvector basis exists and J is not diagonalizable.
9. Check the eigenvector: J(1, 0) = (1×1 + 1×0, 0×1 + 1×0) = (1, 0).
10. Check a non-eigenvector: J(0, 1) = (1×0 + 1×1, 0×0 + 1×1) = (1, 1), which is not a multiple of (0, 1).

*The identity I, for contrast.*

1. det(I − λI) = (1−λ)², the same polynomial. Algebraic multiplicity 2.
2. I − 1·I is the zero matrix. The system 0v = 0 puts no condition on v: both variables are free.
3. The eigenspace is all of ℝ²: dimension 2. Geometric multiplicity 2. I is diagonalizable (it is already diagonal).

*The formula J^k = [[1, k], [0, 1]], proved by induction (lesson 010).*

To show: the formula holds for every whole number k ≥ 0.

1. Base case k = 0: J⁰ is the identity [[1, 0], [0, 1]] by the convention for a zeroth power. The formula with k = 0 gives [[1, 0], [0, 1]]. They agree.
2. Induction step. Assume J^k = [[1, k], [0, 1]] for one particular k. Then J^(k+1) = J^k·J = [[1, k], [0, 1]]·[[1, 1], [0, 1]].
3. Top-left: 1×1 + k×0 = 1. Top-right: 1×1 + k×1 = k + 1. Bottom-left: 0×1 + 1×0 = 0. Bottom-right: 0×1 + 1×1 = 1.
4. So J^(k+1) = [[1, k+1], [0, 1]], which is the formula with k + 1 in place of k.
5. By induction the formula holds for every k ≥ 0.

Meaning: J^k(0, 1) = (k, 1). The first component grows without bound, by one each step, although the only eigenvalue is 1. For the identity, I^k = I and nothing grows. So "all eigenvalues equal 1" does not by itself tell you that powers stay bounded.

#### No real eigenvalues: the quarter turn

**Say it aloud.** `λ²+1=0` is read "lambda squared plus one equals zero". "The eigenvalues are plus and minus i", where i is the imaginary unit with i² = −1 (lesson 018). "Over the real numbers" means "allowing only real numbers as eigenvalues and as vector entries"; "over ℂ" means "allowing complex numbers".

**How to think about it.** An eigenvector is a nonzero vector that stays on its own line. A rotation by a quarter turn moves every nonzero vector to a perpendicular line, so no real vector can be an eigenvector. The algebra must agree, and it does: the characteristic polynomial has no real root. Always say in which number system you are looking for eigenvalues.

**By hand, every step.** R = [[0, −1], [1, 0]].

1. What R does: R(x, y) = (0×x + (−1)×y, 1×x + 0×y) = (−y, x). So (1, 0) goes to (0, 1) and (0, 1) goes to (−1, 0): a counterclockwise quarter turn.
2. R − λI = [[−λ, −1], [1, −λ]].
3. det(R − λI) = (−λ)(−λ) − (−1)(1) = λ² + 1.
4. For a real λ, λ² ≥ 0, so λ² + 1 ≥ 1 > 0. The polynomial is never zero: no real eigenvalue.
5. Check with trace and determinant: trace 0, determinant 0×0 − (−1)×1 = 1, polynomial λ² − 0λ + 1. Discriminant 0² − 4×1 = −4 < 0: no real root (lesson 013).
6. Over the complex numbers: λ² = −1 gives λ = i or λ = −i.
7. An eigenvector for λ = i: solve (R − iI)v = 0. Row one: −i·v₁ − v₂ = 0, so v₂ = −i·v₁. Row two: 1·v₁ − i·v₂ = 0. Check that row two adds no new condition: put v₂ = −i·v₁ into it, v₁ − i(−i·v₁) = v₁ + i²·v₁ = v₁ − v₁ = 0, because i² = −1. (The rows must agree: λ = i made R − iI singular on purpose.) Take v₁ = 1: v = (1, −i).
8. Check: R(1, −i) = (−(−i), 1) = (i, 1). And i·(1, −i) = (i, −i²) = (i, 1), because i² = −1. They agree.

**In Python, line by line.** Plain Python for the powers of J, then SymPy for the multiplicities.

<!-- run:026-12 -->
```python
import sympy as sp

def matmul(X, Y):
    return [[sum(X[i][k] * Y[k][j] for k in range(2)) for j in range(2)] for i in range(2)]

J = [[1, 1], [0, 1]]
power = [[1, 0], [0, 1]]                       # J^0 is the identity
for k in range(6):
    image = (power[0][0] * 0 + power[0][1] * 1, power[1][0] * 0 + power[1][1] * 1)
    print(f"k = {k}: J^k = {power}   J^k (0, 1) = {image}")
    power = matmul(power, J)

for name, M in [("J", sp.Matrix([[1, 1], [0, 1]])), ("I", sp.eye(2))]:
    for lam, algebraic, basis in M.eigenvects():
        print(f"{name}: eigenvalue {lam}, algebraic multiplicity {algebraic}, "
              f"geometric multiplicity {len(basis)}, eigenspace basis {[list(v) for v in basis]}")
```
<!-- out:026-12 -->
```text
k = 0: J^k = [[1, 0], [0, 1]]   J^k (0, 1) = (0, 1)
k = 1: J^k = [[1, 1], [0, 1]]   J^k (0, 1) = (1, 1)
k = 2: J^k = [[1, 2], [0, 1]]   J^k (0, 1) = (2, 1)
k = 3: J^k = [[1, 3], [0, 1]]   J^k (0, 1) = (3, 1)
k = 4: J^k = [[1, 4], [0, 1]]   J^k (0, 1) = (4, 1)
k = 5: J^k = [[1, 5], [0, 1]]   J^k (0, 1) = (5, 1)
J: eigenvalue 1, algebraic multiplicity 2, geometric multiplicity 1, eigenspace basis [[1, 0]]
I: eigenvalue 1, algebraic multiplicity 2, geometric multiplicity 2, eigenspace basis [[1, 0], [0, 1]]
```

- `power` starts as the identity, J⁰. Each pass of the loop prints J^k and then replaces `power` by `power` times J, which is J^(k+1).
- `image` is J^k applied to (0, 1): the second column of J^k.
- The printed matrices match the formula [[1, k], [0, 1]] for k = 0 to 5, and the images are (k, 1).
- `sp.eye(2)` is SymPy's 2-by-2 identity. `M.eigenvects()` returns triples (eigenvalue, algebraic multiplicity, list of eigenspace basis vectors); `len(basis)` is the geometric multiplicity.
- Read the last two lines: J and I both have eigenvalue 1 with algebraic multiplicity 2. J has geometric multiplicity 1, with basis (1, 0). I has geometric multiplicity 2.

The quarter turn, with Python's complex numbers. Python writes the imaginary unit as `1j`.

<!-- run:026-13 -->
```python
import cmath
import numpy as np

trace, det = 0, 1                               # R = [[0, -1], [1, 0]]
disc = trace * trace - 4 * det
print("discriminant:", disc)
root = cmath.sqrt(disc)
lam1, lam2 = (trace + root) / 2, (trace - root) / 2
print("complex roots:", lam1, lam2)

v = (1, -1j)                                    # candidate eigenvector for lambda = i
Rv = (0 * v[0] + (-1) * v[1], 1 * v[0] + 0 * v[1])
print("R v =", Rv, "   i * v =", (1j * v[0], 1j * v[1]))

values = np.linalg.eig(np.array([[0.0, -1.0], [1.0, 0.0]]))[0]
values = sorted(values, key=lambda z: z.imag)
print("NumPy eigenvalues, sorted by imaginary part:", [complex(round(z.real, 12), round(z.imag, 12)) for z in values])
```
<!-- out:026-13 -->
```text
discriminant: -4
complex roots: 1j -1j
R v = (1j, (1+0j))    i * v = (1j, (1-0j))
NumPy eigenvalues, sorted by imaginary part: [-1j, 1j]
```

- `cmath` is Python's module of mathematical functions for complex numbers. `cmath.sqrt(-4)` returns `2j`, where `math.sqrt(-4)` would raise an error.
- `(trace + root) / 2` and `(trace - root) / 2` are the quadratic formula. They print `1j` and `-1j`: Python writes the imaginary unit i as `1j`.
- `v = (1, -1j)` is the vector (1, −i). `Rv` writes out the two rows of R. Both printed pairs are (i, 1): Python writes the complex number 1 as `(1+0j)` or `(1-0j)`, and a zero imaginary part with a minus sign is still zero. The eigen-equation holds over the complex numbers.
- `np.linalg.eig(...)[0]` takes the first of the two returned arrays, the eigenvalues. NumPy returns the complex pair ±i. The snippet sorts and rounds them so that the printed line is the same on every machine.

**Picture.**

![Two panels. Left: arrows from the origin to (0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1), labelled k equals 0 to 5, and a thick arrow along (1, 0) labelled the only eigen-direction. Right: four arrows at right angles, v, R v, R squared v and R cubed v, each a quarter turn from the last.](../../figures/026_shear_and_rotation.png)

Look first at the left panel. The dotted black arrow is (0, 1), labelled k = 0. Each blue arrow is J applied one more time: (1, 1), (2, 1), up to (5, 1). The tips move right by one unit per step while the height stays 1. The thick green arrow along the x-axis is the single eigen-direction, which J leaves fixed. In the right panel the four arrows are v = (1, 0) and its images under R, R² and R³; each has its own line style and label, and each is perpendicular to the one before. The axes in both panels are the two components. Conclude: J has too few eigen-directions for a basis, and R has no real eigen-direction at all. Now look again at the earlier graph of characteristic polynomials: J's dashed curve touches zero once at λ = 1 (a double root), and R's dotted curve never reaches zero.

**Common mistake.** The wrong move is to call `np.linalg.eig`, receive a square matrix of "eigenvectors", and use it as P without checking that it is invertible. For the shear, NumPy returns two columns that point nearly along the same line; rounding can make the stored columns independent even though no exact eigenvector basis exists.

<!-- run:026-14 -->
```python
from fractions import Fraction
import numpy as np

J = np.array([[1.0, 1.0],
              [0.0, 1.0]])
values, vectors = np.linalg.eig(J)
print("eigenvalues:", np.round(values.real, 12))
print("absolute values of the eigenvector columns, rounded:")
print(np.round(np.abs(vectors), 8))
print("rank of the eigenvector matrix at tolerance 1e-8:", int(np.linalg.matrix_rank(vectors, tol=1e-8)))

stored = [[Fraction(float(x)) for x in row] for row in vectors.real]
exact_det = stored[0][0] * stored[1][1] - stored[0][1] * stored[1][0]
print("exact determinant of the stored real matrix:", exact_det)
print("inverse succeeds:", np.linalg.inv(vectors).shape == (2, 2))

A = np.array([[2.0, 1.0],
              [1.0, 2.0]])
print("for comparison, A = [[2, 1], [1, 2]]: rank",
      int(np.linalg.matrix_rank(np.linalg.eig(A)[1], tol=1e-8)))
```
<!-- out:026-14 -->
```text
eigenvalues: [1. 1.]
absolute values of the eigenvector columns, rounded:
[[1. 1.]
 [0. 0.]]
rank of the eigenvector matrix at tolerance 1e-8: 1
exact determinant of the stored real matrix: 1/4503599627370496
inverse succeeds: True
for comparison, A = [[2, 1], [1, 2]]: rank 2
```

What `tol=1e-8` means: `np.linalg.matrix_rank` counts singular values larger than `tol` (source 11). This is **numerical rank at a tolerance**, not an exact-dependence test. Singular values are the stretch factors introduced above and developed in lesson 028. Here J's returned eigenvector matrix has stretch factors about 1.414 and 1.57 × 10⁻¹⁶; A's has 1 and 1. The threshold 10⁻⁸ separates those scales in these two examples. It is not a universal test for whether a direction is real: genuinely independent columns can also be nearly parallel and have a small stretch factor.

Both returned columns round to (1, 0) up to sign, and the numerical rank is 1 at this tolerance. The stored matrix on this machine is [[1, −1], [0, 2⁻⁵²]], with zero imaginary parts. Its exact determinant is 2⁻⁵² = 1/4503599627370496, which is nonzero, and `np.linalg.inv` succeeds. That does not give J an exact eigenbasis: the second column has a small nonzero second entry, while the exact equation (J − I)v = 0 requires v₂ = 0. The exact eigenspace calculation in snippet 026-12 proves that J has no eigenvector basis. Numerical rank diagnoses near dependence; exact eigenspaces decide exact diagonalizability. Before writing A = PDP⁻¹, establish both the eigenvector equations and independence.

**Why a researcher cares.** A matrix applied many times appears whenever a system feeds its output back in: the steps of an optimizer, the layers of a deep network at initialization, a recurrent model. The eigenvalues are the first thing to look at, and this section shows two ways they can mislead. First, a matrix like J has eigenvalues equal to 1 and still grows under repetition, so "all eigenvalues have size at most one" does not by itself guarantee bounded behaviour; an eigenvector basis would be sufficient, but is not necessary, as the next example shows. Second, a real matrix can have complex eigenvalues, which show up as rotation or oscillation, not as growth along a fixed direction; the heavy-ball analysis in section 18.2 of [Chapter 18](../../../tutorial/18_optimization_deep_dive.md) and that chapter's verification note (the update matrix has two eigenvalues of modulus 0.9487 in its oscillating regime) are an example. Section 20 of [Math foundations 2](../../../tutorial/00_math_foundations_2_linear_algebra.md) lists both failures with the same two matrices, [[1, 1], [0, 1]] and the quarter turn.

**By hand, every step.** *A matrix without an eigenvector basis whose powers still decay.* Take C = [[1/2, 1], [0, 1/2]].

1. Its characteristic polynomial is (1/2 − λ)². For λ = 1/2, (C − (1/2)I)v = (v₂, 0), so v₂ = 0. Its eigenspace is the line of (1, 0); it has no eigenvector basis.
2. For k ≥ 1, claim C^k = [[2⁻ᵏ, k/2^(k−1)], [0, 2⁻ᵏ]]. At k = 1 the formula gives C.
3. Multiply the claimed C^k by C. Each diagonal entry becomes 2⁻ᵏ/2 = 2⁻⁽ᵏ⁺¹⁾. The top-right entry becomes 2⁻ᵏ + (k/2^(k−1))/2 = (k + 1)/2ᵏ. The bottom-left entry stays zero. This is the formula for k + 1, so induction proves it.
4. Both entries tend to zero. The diagonal halves at each step. For the top-right entry q_k = k/2^(k−1), the ratio q_(k+1)/q_k = (k + 1)/(2k) is at most 3/4 when k ≥ 2. Thus 0 ≤ q_k ≤ q₂(3/4)^(k−2), which tends to zero. C^k therefore tends to the zero matrix despite the missing eigenvector basis. J's growth at eigenvalue 1 does not justify a necessary-basis rule for all eigenvalues of size at most 1.

**In Python, line by line.** The exact powers check the formula at several k; the induction and bound above establish the conclusion for every k.

<!-- run:026-20 -->
```python
from fractions import Fraction as F

def matmul(X, Y):
    return [[sum(X[i][j] * Y[j][k] for j in range(2)) for k in range(2)] for i in range(2)]

C = [[F(1, 2), F(1)], [F(0), F(1, 2)]]
power = [[F(1), F(0)], [F(0), F(1)]]
for k in range(1, 21):
    power = matmul(power, C)
    formula = [[F(1, 2**k), F(k, 2**(k - 1))], [F(0), F(1, 2**k)]]
    assert power == formula
    if k in (1, 10, 20):
        print(f"k = {k}: C^k =", [[str(x) for x in row] for row in power])
```
<!-- out:026-20 -->
```text
k = 1: C^k = [['1/2', '1'], ['0', '1/2']]
k = 10: C^k = [['1/1024', '5/256'], ['0', '1/1024']]
k = 20: C^k = [['1/1048576', '5/131072'], ['0', '1/1048576']]
```

`power` starts at the identity and is multiplied by C once per loop. `F` keeps each entry exact. `formula` builds the claimed power independently; `assert` would stop if the matrices differed. The printed powers show both nonzero entries shrinking between steps 1, 10 and 20.

## Python calculation

Predict both routes through two applications. This example uses explicit formulas to keep the change of basis visible; a general implementation should check dimensions as well.

```python
x, y = 4, 2
u, v = (x + y) / 2, (x - y) / 2
u2, v2 = 3**2 * u, v
print(u, v)
print(u2 + v2, u2 - v2)
first = (2*x + y, x + 2*y)
second = (2*first[0] + first[1], first[0] + 2*first[1])
print(first)
print(second)
```

Expect `3.0 1.0`, `28.0 26.0`, `(10, 8)`, `(28, 26)`. The float outputs arise from `/`; these particular integers and halves are exactly representable. Explain why changing eigenvector order requires changing D's order too.

### Step by step: the calculation above, one line at a time

**Say it aloud.** `u, v = (x + y) / 2, (x - y) / 2` is read "u and v are x plus y over two, and x minus y over two". By meaning: "u and v are the coordinates of the vector (x, y) relative to the eigenvector basis (1, 1), (1, −1)": this line is multiplication by P⁻¹ = ½[[1, 1], [1, −1]].

`u2, v2 = 3**2 * u, v` is read "u two and v two are three squared times u, and v". By meaning: "apply D twice: multiply the first coordinate by 3², and the second by 1² = 1".

`print(u2 + v2, u2 - v2)` by meaning: "change back to ordinary coordinates": multiplication by P = [[1, 1], [1, −1]] gives (u2 + v2, u2 − v2).

**How to think about it.**

1. *Which mathematical object does each name hold?* `x, y`: the vector (4, 2). `u, v`: its eigenvector coordinates. `u2, v2`: the coordinates after two applications of A. `first`: Ax by the direct route. `second`: A(Ax).
2. *Where are the matrices?* Not stored. P⁻¹, D² and P are written out as formulas, and A appears as the expressions `2*x + y` and `x + 2*y`, which are its two rows (2, 1) and (1, 2).
3. *What should the output be?* From the by-hand work: 3.0 1.0; 28.0 26.0; (10, 8); (28, 26).
4. *Why floats in the first two lines and integers in the last two?* Here the operands of `/` are built-in integers: (x + y), (x − y) and 2. Integer division with `/` produces a float (source 17), so `u` and `v`, and the displayed results computed from them, are floats. Division of other types can return other types: `Fraction(1, 2) / Fraction(1, 4)` is the exact Fraction 2, and `1j / 2` is the complex number 0.5j. The direct route uses only `*` and `+` on integers.

**By hand, every step.**

1. `x, y = 4, 2`: x is 4, y is 2.
2. `u = (x + y) / 2` = (4 + 2)/2 = 6/2 = 3.0. `v = (x - y) / 2` = (4 − 2)/2 = 2/2 = 1.0.
3. `u2 = 3**2 * u`: the power is computed first, 3² = 9, then 9 × 3.0 = 27.0. `v2 = v` = 1.0.
4. `u2 + v2` = 27.0 + 1.0 = 28.0. `u2 - v2` = 27.0 − 1.0 = 26.0.
5. `first = (2*x + y, x + 2*y)` = (2×4 + 2, 4 + 2×2) = (10, 8).
6. `second = (2*first[0] + first[1], first[0] + 2*first[1])` = (2×10 + 8, 10 + 2×8) = (28, 26).
7. The two routes agree: (28.0, 26.0) and (28, 26) are the same vector.

**In Python, line by line.** The original program with each stage labelled, and the number of applications as a name `k` that you can change.

<!-- run:026-15 -->
```python
x, y = 4, 2
k = 2                                           # how many times A is applied

u, v = (x + y) / 2, (x - y) / 2                 # P_inv: eigenvector coordinates
print("eigenvector coordinates:", u, v)
uk, vk = 3**k * u, 1**k * v                     # D^k: scale each coordinate
print("after", k, "applications:", uk, vk)
print("back to ordinary coordinates:", uk + vk, uk - vk)    # P

current = (x, y)
for step in range(1, k + 1):
    current = (2 * current[0] + current[1], current[0] + 2 * current[1])    # one application of A
    print("direct route, step", step, ":", current)
```
<!-- out:026-15 -->
```text
eigenvector coordinates: 3.0 1.0
after 2 applications: 27.0 1.0
back to ordinary coordinates: 28.0 26.0
direct route, step 1 : (10, 8)
direct route, step 2 : (28, 26)
```

- `x, y = 4, 2` assigns two names at once.
- `u, v = (x + y) / 2, (x - y) / 2` computes both right-hand expressions, then assigns them. After it `u` is `3.0` and `v` is `1.0`.
- `uk, vk = 3**k * u, 1**k * v` raises each eigenvalue to the power k. `1**k` is 1 for every k; it is written out so that both coordinates follow the same pattern.
- `uk + vk, uk - vk` is the product of P with the coordinate list.
- The `for` loop applies A directly: each pass replaces `current` by A times `current`. `range(1, k + 1)` yields 1, 2, ..., k.
- Change `k` to 5 and run again: the eigen route still needs one power of 3, and the direct route needs five passes of the loop.

**Common mistake.** The wrong move is to write a power with `^`, as in mathematics. In Python `^` is a different operator (bitwise exclusive-or on integers), and `3^2` is 1, not 9.

<!-- run:026-16 -->
```python
print("3**2 =", 3**2)
print("3^2  =", 3^2)
u = 3.0
print("3**2 * u =", 3**2 * u)
try:
    print(3^2 * u)
except TypeError as e:
    print(type(e).__name__, "-", e)
```
<!-- out:026-16 -->
```text
3**2 = 9
3^2  = 1
3**2 * u = 27.0
TypeError - unsupported operand type(s) for ^: 'int' and 'float'
```

With integers, `3^2` runs without any message and gives 1, so a formula written with `^` silently computes the wrong number. With a float on one side Python raises a `TypeError`, because `*` is done before `^` and exclusive-or is not defined for a float. How to notice: test the power on a case you know, 3 squared is 9. The repair: always write `**` for a power.

## Mental model

A determinant summarizes oriented volume scaling. Eigenvectors find directions a square map preserves. Diagonalization expresses a map in coordinates where those directions update independently, when enough such directions exist. Neither the determinant nor eigenvalues alone describe all numerical behavior or every map's geometry.

## Speaking the language

Say “eigenvalue lambda,” “nonzero eigenvector,” “eigenspace,” “characteristic polynomial,” “algebraic multiplicity,” and “change of basis.” Read `A=PDP⁻¹` as three successive coordinate operations, beginning with the rightmost factor when applied to a vector.

## Translation practice

“This direction triples” becomes Av=3v. In Python compare each component of the two computed vectors, using tolerances for approximate data. Repair “zero is always an eigenvector”: zero belongs to each eigenspace but is excluded from the eigenvector definition. Repair “repeated eigenvalues prevent diagonalization”: I supplies a counterexample; insufficient independent eigenvectors are the issue.

## Exercises

1. Find determinants of [[3,2],[1,4]] and [[1,2],[2,4]]. Interpret their ranks.
2. A 3-by-3 triangular matrix has diagonal 2,−1,5. What happens to its determinant after one row swap?
3. Find eigenvalues and eigenspaces of diag(2,−3).
4. Find eigenvalues and two independent eigenvectors of [[3,1],[1,3]].
5. Is [[2,1],[0,2]] diagonalizable? Compare algebraic and geometric multiplicities.
6. For A=[[2,1],[1,2]], compute A³(1,1) using the eigenvector relation.
7. Does a determinant near zero prove poor relative conditioning? Give an explicit family showing why not.
8. Prove the displayed formula for J^k by induction and explain how it differs from I^k.

## Worked solutions

1. Ten and zero. The first is full rank two; the second has one independent nonzero column, rank one.
2. Initially −10; one swap reverses sign to ten.
3. Eigenvalues two and −3; eigenspaces span(1,0) and span(0,1), respectively.
4. Characteristic polynomial `(3−λ)²−1`, roots four and two. Vectors (1,1) and (1,−1) respectively; their determinant is −2, so independent.
5. Only eigenvalue two with algebraic multiplicity two; the eigenspace requires v₂=0 and has dimension one. It is not diagonalizable.
6. A(1,1)=3(1,1), so the result is 27(1,1)=(27,27).
7. εI with ε>0 has determinant ε² in two dimensions and scales every direction by the same factor. The ratio of directional scales is one regardless of ε. Absolute scaling and relative directional sensitivity differ.
8. Base k=0 gives I. Multiplying [[1,k],[0,1]] by J gives [[1,k+1],[0,1]], the next case. Its off-diagonal grows with k, whereas I^k=I throughout.

## Checkpoint

Given a square matrix, distinguish these tasks: testing invertibility, finding invariant directions, choosing a basis, and measuring numerical sensitivity. Derive the characteristic equation from a nonzero homogeneous solution rather than memorizing it. A square matrix with repeated eigenvalues needs an eigenspace check before you claim diagonalization.

[Previous lesson](025_spaces_bases_rank_and_nullspace.md) · [Next lesson](027_orthogonality_least_squares_and_qr.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a square matrix appears and you are asked about its determinant, eigenvalues or powers.

1. **Is the matrix square?** Determinants and eigenvalues exist only for square matrices. For a rectangular matrix use rank (lesson 025) and singular values (lesson 028).
2. **What is the question: invertible or not, or how sensitive?** A determinant answers the first (zero or nonzero). It does not answer the second.
3. **Did I track every swap and scaling?** When computing a determinant by elimination, each swap multiplies the determinant by −1 and each scaling of a row by k multiplies it by k. So at the end, det(A) = (diagonal product of the triangular matrix) ÷ ((−1)^(number of swaps) × (product of the scaling factors)): divide, do not multiply.
4. **Which number system?** Real eigenvalues only, or complex ones too? A real matrix can have no real eigenvalue.
5. **Do the checks hold?** Counting complex eigenvalues too, and each eigenvalue as many times as its algebraic multiplicity: sum of eigenvalues = trace, product of eigenvalues = determinant. (The shear J has the single eigenvalue 1, counted twice: 1 + 1 = 2 = trace and 1 × 1 = 1 = det. The quarter turn R has no real eigenvalue; over ℂ, i + (−i) = 0 = trace and i·(−i) = 1 = det.) For each eigenpair, Av = λv in the original matrix.
6. **Is the eigenvector nonzero, and does Av = λv hold?** For a one-dimensional eigenspace, compare lines rather than entries. For a larger eigenspace, different lines can contain eigenvectors with the same eigenvalue; compare the spans of complete bases. For I, both (1, 0) and (0, 1) are eigenvectors for 1, yet they lie on different lines.
7. **Are there enough independent eigenvectors?** Distinct eigenvalues: yes. Repeated eigenvalues: count the dimension of each eigenspace before claiming a diagonalization.
8. **Do P and D use the same order?** Column i of P belongs to diagonal entry i of D.
9. **For powers and repeated updates: which eigenvalue is largest in absolute value, and is the matrix diagonalizable?** The first decides growth or decay when an eigenvector basis exists; without one, extra growth can appear.
10. **Exact or floating point?** For floats, use a tolerance, check `.dtype`, and never test a determinant against zero.

### Where this lives in real systems

Each pointer below was opened and checked on 2026-12-08.

- [Math foundations 2, sections 19 and 20](../../../tutorial/00_math_foundations_2_linear_algebra.md): determinants and volume; eigenvalues and power iteration, with the same matrices as this lesson.
- [code/math/math2.py](../../../code/math/math2.py): item `determinant` at line 112 (the matrix [[2, 1], [0, 3]], a row swap, det(2A) and the trace); item `eigen` at line 116 (four steps of power iteration on [[2, 1], [1, 2]]).
- [Chapter 17, section 17.5](../../../tutorial/17_linear_algebra_deeper.md): eigenvalues and eigenvectors of [[2, 1], [1, 2]], and why the eigenvalues of the loss's Hessian limit the learning rate.
- [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py), line 204: `np.linalg.eigh` on that matrix.
- [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md): for gradient descent on its positive-definite quadratic, each eigen-coordinate is multiplied by (1 − ηλ); convergence requires 0 < ηλ < 2 in every direction.
- [NN foundations 3, section 16](../../../tutorial/00_nn_foundations_3_generalization_and_generative_models.md): normalizing flows and the factor |det J| in the change of variables.

### A small investigation

**Question.** Apply A = [[2, 1], [1, 2]] again and again to a starting vector. Where does the vector point after many steps, and how fast does it get there?

**Prediction, written before running.** Write the start as x = c₁(1, 1) + c₂(1, −1). Then A^k x = 3^k·c₁(1, 1) + 1^k·c₂(1, −1). So (a) the direction approaches the line of (1, 1); (b) the part along (1, −1), measured relative to the part along (1, 1), shrinks by the factor 1/3 at every step: the "off-ratio" c₂/(3^k c₁) is exactly 1/3^k when c₁ = c₂; (c) the length grows by a factor that approaches 3. And (d): if the start has c₁ = 0 exactly, the vector never turns toward (1, 1) in exact arithmetic; with floating-point numbers and a start that is off the line by 10⁻¹², it will turn after roughly 25 steps. The working for (d): the start (1 + 10⁻¹², −1) has coordinates c₁ = (first + second)/2 = 10⁻¹²/2 = 0.5 × 10⁻¹² and c₂ = (first − second)/2 = (2 + 10⁻¹²)/2 ≈ 1 (the same formulas as P⁻¹ in the diagonalization section). After k steps the two parts are 3^k × 0.5 × 10⁻¹² along (1, 1) and about 1 along (1, −1). They are equal when 3^k ≈ 2 × 10¹². Since 3^25 = 847,288,609,443 ≈ 8.5 × 10¹¹ and 3^26 ≈ 2.5 × 10¹², the crossover falls between step 25 and step 26; after it the (1, 1) part is the larger one and keeps tripling.

**Method.** Part 1: start at (1, 0) = ½(1, 1) + ½(1, −1), use exact integers, and print the vector, the growth of its length, and the off-ratio. To see what the off-ratio is, call the two components of A^k x by new names, y₁ and y₂ (x is already the starting vector). From the prediction, (y₁, y₂) = 3^k c₁(1, 1) + c₂(1, −1) = (3^k c₁ + c₂, 3^k c₁ − c₂). Then y₁ + y₂ = 2·3^k c₁ and y₁ − y₂ = 2c₂, so the off-ratio (y₁ − y₂)/(y₁ + y₂) = 2c₂/(2·3^k c₁) = c₂/(3^k c₁). In the snippet it is `Fraction(v[0] - v[1], v[0] + v[1])`. Part 2: start at (1, −1) with exact integers, then with the exactly representable floats (1.0, −1.0), 40 steps each. Part 3: start at (1 + 10⁻¹², −1) with floats, and print the direction every 10 steps.

**Criterion, decided before running.** Part 1: the off-ratio at step k equals 1/3^k exactly, and the growth factor at step 10 equals 3 to six decimals. Part 2: the vector after 40 steps is exactly (1, −1) for integers and (1.0, −1.0) for floats. Part 3: the direction is close to (0.7071, −0.7071) at step 10 and close to (0.7071, 0.7071) at step 40.

<!-- run:026-17 -->
```python
import math
from fractions import Fraction

def step(v):
    """One application of A = [[2, 1], [1, 2]]."""
    return (2 * v[0] + v[1], v[0] + 2 * v[1])

print("Part 1: exact integers, start (1, 0)")
v = (1, 0)
previous_length = 1.0
for k in range(1, 11):
    v = step(v)
    length = math.hypot(v[0], v[1])
    off = Fraction(v[0] - v[1], v[0] + v[1])       # (part along (1,-1)) / (part along (1,1))
    if k <= 4 or k == 10:
        print(f"  k={k:>2}  A^k x = {v}  growth of length = {length / previous_length:.6f}  off-ratio = {off}")
    previous_length = length

print("Part 2: start exactly on the other eigen-line, (1, -1)")
v = (1, -1)
for k in range(40):
    v = step(v)
print("  after 40 steps, exact integers:", v)
w = (1.0, -1.0)
for k in range(40):
    w = step(w)
print("  after 40 steps, exact float start:", w)

print("Part 3: floats, start (1 + 1e-12, -1)")
w = (1.0 + 1e-12, -1.0)
for k in range(1, 41):
    w = step(w)
    if k % 10 == 0:
        size = math.hypot(w[0], w[1])
        print(f"  k={k}  direction = ({w[0] / size:+.4f}, {w[1] / size:+.4f})")
```
<!-- out:026-17 -->
```text
Part 1: exact integers, start (1, 0)
  k= 1  A^k x = (2, 1)  growth of length = 2.236068  off-ratio = 1/3
  k= 2  A^k x = (5, 4)  growth of length = 2.863564  off-ratio = 1/9
  k= 3  A^k x = (14, 13)  growth of length = 2.983696  off-ratio = 1/27
  k= 4  A^k x = (41, 40)  growth of length = 2.998173  off-ratio = 1/81
  k=10  A^k x = (29525, 29524)  growth of length = 3.000000  off-ratio = 1/59049
Part 2: start exactly on the other eigen-line, (1, -1)
  after 40 steps, exact integers: (1, -1)
  after 40 steps, exact float start: (1.0, -1.0)
Part 3: floats, start (1 + 1e-12, -1)
  k=10  direction = (+0.7071, -0.7071)
  k=20  direction = (+0.7083, -0.7059)
  k=30  direction = (+0.7139, +0.7002)
  k=40  direction = (+0.7071, +0.7071)
```

`math.hypot(a, b)` is the length √(a² + b²) of the vector (a, b).

**Result.** Part 1: the off-ratios are 1/3, 1/9, 1/27, 1/81 and, at step 10, 1/59049 = 1/3¹⁰; the growth factor rises 2.236068, 2.863564, 2.983696, 2.998173 and prints as 3.000000 at step 10. The vectors (2, 1), (5, 4), (14, 13), (41, 40) are the ones listed in section 20 of Math foundations 2. Part 2: exactly (1, −1) for integers and (1.0, −1.0) for floats after 40 steps. Part 3: the direction is (+0.7071, −0.7071) at step 10, has begun to turn at step 20, and is (+0.7071, +0.7071) at step 40. All three criteria are met.

**What would have changed my mind.** An off-ratio that did not shrink by exactly 1/3 per step would mean the eigenvalues or the decomposition of the start were wrong. A turn in Part 2 would mean the arithmetic was not exact. Part 3 shows the effect of a deliberately perturbed start with a nonzero coordinate along the dominant eigenvector. That coordinate is multiplied by 3 per step. Rounding can introduce such a coordinate, but need not: Part 2 stays at (1.0, −1.0) even with floats, since (2.0 − 1.0, 1.0 − 2.0) = (1.0, −1.0) exactly at each step. An error (δ, −δ) also has dominant coordinate (δ − δ)/2 = 0 and stays on the smaller eigen-line. What the experiment does not show: convergence for matrices without an eigenvector basis, or with two eigenvalues of equal largest size; the theorem in Math foundations 2 excludes those cases.

### Say it in one minute

"The determinant of a square matrix is the signed factor by which the map scales area or volume: its absolute value is the scale factor, its sign records orientation, and it is zero exactly when the matrix is singular. I compute it by elimination, tracking swaps, or for two by two as a d minus b c. Its size is not a measure of numerical sensitivity. An eigenvector is a nonzero vector that the matrix only scales, A v equals lambda v, and the scale factor lambda is the eigenvalue. Moving everything to one side gives A minus lambda I times v equals zero, which has a nonzero solution exactly when the determinant of A minus lambda I is zero: that is the characteristic equation. I solve it for lambda, then solve the homogeneous system for each lambda to get the eigenspace. If the eigenvectors form a basis, I put them in the columns of P and the eigenvalues, in the same order, on the diagonal of D, and then A equals P D P inverse: change to eigen-coordinates, scale each one, change back. Powers become cheap, because A to the k is P times D to the k times P inverse. A repeated eigenvalue needs a check that its eigenspace is big enough; the shear matrix has eigenvalue one twice and only one eigen-direction, so it is not diagonalizable, and the quarter-turn matrix R has no real eigenvectors. A half-turn is different: its matrix is −I, so every nonzero real vector is an eigenvector with eigenvalue −1."

## More practice, fully worked

### Problem 1 (routine, by hand)

Compute the determinant of the matrix below by elimination and by cofactor expansion along the first row.

```text
M = [2 0 1]
    [1 3 2]
    [1 1 2]
```

**Solution.** *Elimination.*

1. Pivot 2 in row one. `R₂←R₂−½R₁`: (1 − 1, 3 − 0, 2 − ½) = (0, 3, 3/2). `R₃←R₃−½R₁`: (1 − 1, 1 − 0, 2 − ½) = (0, 1, 3/2). No change to the determinant.
2. Pivot 3 in row two. `R₃←R₃−⅓R₂`: (0, 1 − 1, 3/2 − ⅓×3/2) = (0, 0, 3/2 − 1/2) = (0, 0, 1). No change.
3. The triangular matrix has diagonal 2, 3, 1. Product: 2 × 3 × 1 = 6. No swaps, no scalings: det(M) = 6.

*Cofactor expansion along row one* (signs +, −, +).

4. Entry 2: delete row one and column one, leaving [[3, 2], [1, 2]], determinant 3×2 − 2×1 = 4. Contribution +2 × 4 = 8.
5. Entry 0: contribution −0 × (anything) = 0. (The submatrix is [[1, 2], [1, 2]], so the minor is 1×2 − 2×1 = 0, but the entry is zero, so it does not matter.)
6. Entry 1: delete row one and column three, leaving [[1, 3], [1, 1]], determinant 1×1 − 3×1 = −2. Contribution +1 × (−2) = −2.
7. Sum: 8 + 0 − 2 = 6. The two routes agree. Since 6 ≠ 0, M is invertible.

### Problem 2 (by hand)

Find the eigenvalues and eigenvectors of B = [[4, 1], [2, 3]], diagonalize it, and use the result to compute B³(1, 0).

**Solution.**

1. Trace: 4 + 3 = 7. Determinant: 4×3 − 1×2 = 10. Characteristic polynomial: λ² − 7λ + 10.
2. Factor: two numbers with product 10 and sum −7 are −2 and −5. So (λ − 2)(λ − 5) = 0, and λ = 2 or λ = 5.
3. λ = 5: B − 5I = [[−1, 1], [2, −2]]. Row one: −v₁ + v₂ = 0, so v₂ = v₁. Eigenvector (1, 1). Check: B(1, 1) = (4 + 1, 2 + 3) = (5, 5) = 5(1, 1).
4. λ = 2: B − 2I = [[2, 1], [2, 1]]. Row one: 2v₁ + v₂ = 0, so v₂ = −2v₁. Eigenvector (1, −2). Check: B(1, −2) = (4 − 2, 2 − 6) = (2, −4) = 2(1, −2).
5. P = [[1, 1], [1, −2]] (columns (1, 1) and (1, −2)), D = diag(5, 2). The eigenvalues are distinct, so the columns are independent and P is invertible.
6. Coordinates of x = (1, 0) relative to the eigenvectors: solve c₁(1, 1) + c₂(1, −2) = (1, 0). First components: c₁ + c₂ = 1. Second components: c₁ − 2c₂ = 0, so c₁ = 2c₂. Substitute: 3c₂ = 1, so c₂ = 1/3 and c₁ = 2/3.
7. Apply B three times in these coordinates: c₁ becomes 5³ × 2/3 = 125 × 2/3 = 250/3; c₂ becomes 2³ × 1/3 = 8/3.
8. Change back: (250/3)(1, 1) + (8/3)(1, −2) = (258/3, (250 − 16)/3) = (86, 78).
9. Check by the direct route: B(1, 0) = (4, 2). B(4, 2) = (16 + 2, 8 + 6) = (18, 14). B(18, 14) = (72 + 14, 36 + 42) = (86, 78). The same.

Note: B is not symmetric, and its eigenvectors (1, 1) and (1, −2) are not perpendicular (their dot product is 1 − 2 = −1). For a real symmetric matrix, eigenvectors belonging to distinct eigenvalues are perpendicular (lesson 028). Within an eigenspace for a repeated eigenvalue, a perpendicular basis can be chosen, but arbitrary eigenvectors need not be perpendicular. For I, the independent eigenvectors (1, 0) and (1, 1) both have eigenvalue 1, and their dot product is 1.

### Problem 3 (find and repair the error)

A student writes: "A = [[2, 1], [0, 3]] has determinant 6. The matrix 3A has every entry three times as large, so det(3A) = 3 × 6 = 18."

**Solution.** The error is treating the determinant as linear in the whole matrix.

1. 3A = [[6, 3], [0, 9]].
2. det(3A) = 6×9 − 3×0 = 54.
3. The claimed value 18 is wrong. Reason: 3A has both columns tripled, and the determinant is linear in each column separately. Tripling column one multiplies the determinant by 3; tripling column two multiplies it by 3 again. 3 × 3 × 6 = 54.
4. Repaired statement: "For an n-by-n matrix, det(kA) = kⁿ det(A). Here n = 2, so det(3A) = 3² × 6 = 54."
5. Geometric check: tripling both edges of a parallelogram multiplies its area by 9.

### Problem 4 (explain aloud)

Explain to a colleague why the zero vector is not allowed as an eigenvector, while zero is allowed as an eigenvalue.

**Model answer.** "An eigenvector is meant to pick out a direction that the matrix only scales, together with the scale factor. The zero vector satisfies A v equals lambda v for every lambda at once, because both sides are zero whatever lambda is. So it would pick out no direction and no particular eigenvalue; if we allowed it, every number would be an eigenvalue of every matrix and the idea would be empty. An eigenvalue of zero is different. It says there is a nonzero vector v with A v equals zero: a real direction that the matrix flattens. That happens exactly when the matrix is singular. So 'zero eigenvalue' is a meaningful statement about the matrix, and 'zero eigenvector' is not. The zero vector does belong to every eigenspace, because an eigenspace is a nullspace and has to be a subspace; we do not call it an eigenvector."

### Problem 5 (coding)

Write a function `eig2x2(a, b, c, d)` in plain Python that returns both eigenvalues of [[a, b], [c, d]], real or complex, and reports which case occurred. Test it on A = [[2, 1], [1, 2]], the shear J, the quarter turn R and B from problem 2, and check the trace and determinant identities for each.

**Solution.**

<!-- run:026-18 -->
```python
import cmath

def eig2x2(a, b, c, d):
    """Both roots of lambda^2 - (a + d) lambda + (ad - bc) = 0, and the kind of roots."""
    trace = a + d
    det = a * d - b * c
    disc = trace * trace - 4 * det
    root = cmath.sqrt(disc)
    lam1, lam2 = (trace + root) / 2, (trace - root) / 2
    if disc > 0:
        kind = "two different real eigenvalues"
    elif disc == 0:
        kind = "one repeated real eigenvalue (check the eigenspace before diagonalizing)"
    else:
        kind = "a complex pair, no real eigenvalue"
    return lam1, lam2, kind

tests = {"A": (2, 1, 1, 2), "J": (1, 1, 0, 1), "R": (0, -1, 1, 0), "B": (4, 1, 2, 3)}
for name, (a, b, c, d) in tests.items():
    lam1, lam2, kind = eig2x2(a, b, c, d)
    print(f"{name}: {lam1} and {lam2}: {kind}")
    print(f"   sum = {lam1 + lam2}, trace = {a + d};  product = {lam1 * lam2}, det = {a * d - b * c}")
```
<!-- out:026-18 -->
```text
A: (3+0j) and (1+0j): two different real eigenvalues
   sum = (4+0j), trace = 4;  product = (3+0j), det = 3
J: (1+0j) and (1+0j): one repeated real eigenvalue (check the eigenspace before diagonalizing)
   sum = (2+0j), trace = 2;  product = (1+0j), det = 1
R: 1j and -1j: a complex pair, no real eigenvalue
   sum = 0j, trace = 0;  product = (1+0j), det = 1
B: (5+0j) and (2+0j): two different real eigenvalues
   sum = (7+0j), trace = 7;  product = (10+0j), det = 10
```

Line by line: `trace` and `det` are the coefficients of the characteristic polynomial. `disc` is the discriminant. `cmath.sqrt` returns a complex number for every input, so the same two lines produce real roots (printed with a zero imaginary part, such as `(3+0j)`) and complex roots. The `if` chain names the case from the sign of the discriminant. The checks print sum against trace and product against determinant; they agree in all four cases. The function cannot tell whether a repeated eigenvalue has one or two independent eigenvectors: J and the identity both give discriminant zero. That needs the eigenspace, as in the section on repeated roots.

### Problem 6 (machine learning)

A parameter vector is updated by the rule w ← w − ηAw with A = [[2, 1], [1, 2]] and a positive number η, the learning rate. (The calculus lessons will show that this is gradient descent on a bowl-shaped loss whose curvature is described by A. Here it is only a repeated matrix update.) For which η does w shrink toward zero from every starting point? Check with η = 0.1, 0.5, 0.6 and 0.7, starting from w = (4, 2).

**Solution.**

1. Write the rule as one matrix: w − ηAw = (I − ηA)w. Call M = I − ηA. After k steps, w = M^k w₀.
2. Eigenvectors of M: if Av = λv then Mv = v − ηAv = v − ηλv = (1 − ηλ)v. So M has the same eigenvectors as A, with eigenvalues 1 − ηλ.
3. For this A, λ = 3 and λ = 1. So M has eigenvalues 1 − 3η (for the direction (1, 1)) and 1 − η (for the direction (1, −1)).
4. In eigenvector coordinates, each step multiplies the first coordinate by 1 − 3η and the second by 1 − η. After k steps the factors are (1 − 3η)^k and (1 − η)^k.
5. A power r^k goes to zero exactly when |r| < 1. So we need |1 − 3η| < 1 and |1 − η| < 1.
6. |1 − 3η| < 1 means −1 < 1 − 3η < 1. The right inequality gives η > 0. The left gives 3η < 2, so η < 2/3.
7. |1 − η| < 1 means 0 < η < 2.
8. Both must hold: 0 < η < 2/3. The largest eigenvalue of A, 3, sets the limit: η × 3 < 2. This is the condition ηλ < 2 from section 18.2 of Chapter 18, for the steepest direction.
9. Predictions. The start (4, 2) has eigenvector coordinates (3, 1). η = 0.1: factors 0.7 and 0.9, slow decay. η = 0.5: factors −0.5 and 0.5, fast decay with a sign flip in the first coordinate. η = 0.6: factors −0.8 and 0.4, decay. η = 0.7: factors −1.1 and 0.3; the first coordinate grows by 10% per step with alternating sign: divergence. After one step with η = 0.5 the coordinates are (−1.5, 0.5), which is the vector −1.5(1, 1) + 0.5(1, −1) = (−1, −2), of length √5 ≈ 2.236.

<!-- run:026-19 -->
```python
import math

def update(w, eta):
    """w <- w - eta * A w  with A = [[2, 1], [1, 2]]."""
    Aw = (2 * w[0] + w[1], w[0] + 2 * w[1])
    return (w[0] - eta * Aw[0], w[1] - eta * Aw[1])

for eta in [0.1, 0.5, 0.6, 0.7]:
    w = (4.0, 2.0)
    sizes = []
    for k in range(1, 31):
        w = update(w, eta)
        if k in (1, 10, 30):
            sizes.append(f"{math.hypot(w[0], w[1]):.3e}")
    print(f"eta = {eta}: factors (1 - 3 eta, 1 - eta) = ({1 - 3 * eta:+.2f}, {1 - eta:+.2f})"
          f"  |w| after 1, 10, 30 steps: {sizes}")
```
<!-- out:026-19 -->
```text
eta = 0.1: factors (1 - 3 eta, 1 - eta) = (+0.70, +0.90)  |w| after 1, 10, 30 steps: ['3.231e+00', '5.075e-01', '5.995e-02']
eta = 0.5: factors (1 - 3 eta, 1 - eta) = (-0.50, +0.50)  |w| after 1, 10, 30 steps: ['2.236e+00', '4.367e-03', '4.165e-09']
eta = 0.6: factors (1 - 3 eta, 1 - eta) = (-0.80, +0.40)  |w| after 1, 10, 30 steps: ['3.441e+00', '4.556e-01', '5.252e-03']
eta = 0.7: factors (1 - 3 eta, 1 - eta) = (-1.10, +0.30)  |w| after 1, 10, 30 steps: ['4.686e+00', '1.100e+01', '7.403e+01']
```

The run agrees with the predictions: for η = 0.1, 0.5 and 0.6 the length of w falls; for η = 0.7 it rises from about 4.7 after one step to about 74 after thirty. The length after one step with η = 0.5 is 2.236, as computed by hand. The smaller eigenvalue's factor, 0.3, is small and harmless at η = 0.7; the run diverges because of the larger eigenvalue alone. For this positive-definite quadratic, that is why the largest curvature sets the upper limit on a positive learning rate.

### Problem 7 (hard: two proofs)

(a) Let A = PDP⁻¹ with D diagonal. Prove that det(A) is the product of the diagonal entries of D. (b) Let A be invertible with Av = λv, v ≠ 0. Prove that λ ≠ 0 and that v is an eigenvector of A⁻¹ with eigenvalue 1/λ.

**Solution.** (a)

1. det(A) = det(PDP⁻¹). (substitute)
2. = det(P)·det(D)·det(P⁻¹). (product rule, used twice)
3. det(P⁻¹) = 1/det(P). (inverse rule; P is invertible, so det(P) ≠ 0)
4. So det(A) = det(P)·det(D)/det(P) = det(D). (numbers commute, and det(P)/det(P) = 1)
5. D is diagonal, so it is triangular, and its determinant is the product of its diagonal entries, which are the eigenvalues.
6. Check with A = [[2, 1], [1, 2]]: det(A) = 3 and the eigenvalues multiply to 3 × 1 = 3.

Where the hypothesis was used: the factorization A = PDP⁻¹ exists only for a diagonalizable matrix. (The identity "determinant = product of eigenvalues" is true for every square matrix when eigenvalues are counted over the complex numbers with multiplicity, but that needs the factorization of the characteristic polynomial from lesson 066, not this argument.)

(b)

1. Suppose λ = 0. Then Av = 0·v = 0 with v ≠ 0. So A has a nonzero null vector, and A is singular (lesson 024). That contradicts "A is invertible". So λ ≠ 0.
2. Start from Av = λv and multiply both sides on the left by A⁻¹: A⁻¹Av = A⁻¹(λv).
3. Left side: A⁻¹A = I, so it is v. Right side: λA⁻¹v. (a number can be moved in front of a matrix product)
4. So v = λA⁻¹v.
5. Divide both sides by the nonzero number λ: (1/λ)v = A⁻¹v.
6. That is the statement A⁻¹v = (1/λ)v with v ≠ 0: v is an eigenvector of A⁻¹ with eigenvalue 1/λ.
7. Check with A = [[2, 1], [0, 3]], whose inverse is [[1/2, −1/6], [0, 1/3]]: A(1, 0) = (2, 0), so (1, 0) has eigenvalue 2; and A⁻¹(1, 0) = (1/2, 0) = ½(1, 0).

## Notebook

The companion notebook is the workbench for this lesson: [pq026_determinants_and_eigenvalues.ipynb](../../../notebooks/prereq_steps/pq026_determinants_and_eigenvalues.ipynb). It follows the order of the lesson. Before each code cell it says what the cell does, gives a line to say aloud and asks for a prediction; after the cell it says what to notice. The numbers you can change are marked `# <- edit me`. It draws the six figures of this lesson, adds plots that respond to your own matrix (the image of the unit square, the outputs of a ring of input vectors, the characteristic polynomial, the path of repeated updates), and ends with five "Try it" exercises, each with a worked answer cell that runs. The editable source is the paired file `pq026_determinants_and_eigenvalues.py` in the same folder.

## Sources

Every URL below was opened on 2026-12-08, and the stated fact was confirmed on the page.

**Primary sources**

1. Dan Margalit and Learner Rabinoff, *Interactive Linear Algebra*, section "Determinants: Definition", https://textbooks.math.gatech.edu/ila/determinants-definitions-properties.html (accessed 2026-12-08). States the four defining row-operation properties, the triangular rule, that a square matrix is invertible if and only if its determinant is nonzero, det(AB) = det(A)det(B), det(Aᵀ) = det(A) and the rule for the inverse. Used in the first two sections.
2. The same book, section "Cofactor Expansions", https://textbooks.math.gatech.edu/ila/determinants-cofactors.html (accessed 2026-12-08). States the minor, the cofactor with sign (−1)^(i+j), expansion along a row, and ad − bc for 2-by-2. Used in the first section.
3. The same book, section "Determinants and Volumes", https://textbooks.math.gatech.edu/ila/determinants-volumes.html (accessed 2026-12-08). States that the absolute value of the determinant is the volume of the parallelepiped determined by the rows or columns, that the sign records orientation in the plane, and that a linear map scales volumes by |det(A)|. Used in the first section.
4. The same book, section "Eigenvalues and Eigenvectors", https://textbooks.math.gatech.edu/ila/eigenvectors.html (accessed 2026-12-08). States the definition with a nonzero vector, the eigenspace as Nul(A − λI), that eigenvectors with distinct eigenvalues are linearly independent, and that 0 is an eigenvalue if and only if A is not invertible. Used in the sections on eigenvectors and diagonalization.
5. The same book, section "The Characteristic Polynomial", https://textbooks.math.gatech.edu/ila/characteristic-polynomial.html (accessed 2026-12-08). States f(λ) = det(A − λI), that the eigenvalues are its roots, the trace, and the 2-by-2 form λ² − Tr(A)λ + det(A). Used in the section on eigenvectors.
6. The same book, section "Diagonalization", https://textbooks.math.gatech.edu/ila/diagonalization.html (accessed 2026-12-08). States the diagonalization theorem (n linearly independent eigenvectors), that n distinct eigenvalues suffice, the formula for powers, the definitions of algebraic and geometric multiplicity with the inequality between them, and the shear [[1, 1], [0, 1]] as a non-diagonalizable example. Used in the last two content sections.
7. NumPy v2.5 Manual, `numpy.linalg.det`, https://numpy.org/doc/stable/reference/generated/numpy.linalg.det.html (accessed 2026-12-08). States that the determinant is computed via LU factorization. Used for snippets 026-02 and 026-05.
8. NumPy v2.5 Manual, `numpy.linalg.eig`, https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html (accessed 2026-12-08). States that the eigenvalues are not necessarily ordered, that eigenvectors are normalized columns, and that the eigenvector array "may not be of maximum rank". It also states that a result with zero imaginary part "will be cast to a real type"; the run of snippet 026-07 on the installed NumPy 2.5.4 returned `complex128`, so the lesson reports the run and tells the reader to check `.dtype`. Used for snippets 026-07, 026-08, 026-13 and 026-14.
9. NumPy v2.5 Manual, `numpy.linalg.eigh`, https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html (accessed 2026-12-08). States that it is for Hermitian or real symmetric matrices and returns eigenvalues in ascending order. Used for snippet 026-07.
10. NumPy v2.5 Manual, `numpy.linalg.matrix_power`, https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_power.html (accessed 2026-12-08). States that it raises a square matrix to an integer power using "repeated matrix squarings and matrix multiplications" for positive powers. Used for snippet 026-10.
11. NumPy v2.5 Manual, `numpy.linalg.matrix_rank`, https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html (accessed 2026-12-08). States that the rank is the number of singular values greater than the tolerance. Used for snippet 026-14.
12. Python 3.13 documentation, `cmath`, https://docs.python.org/3.13/library/cmath.html (accessed 2026-12-08). States that the module provides mathematical functions for complex numbers, including `sqrt`. Used for snippets 026-13 and 026-18.
13. Python 3.13 documentation, `fractions`, https://docs.python.org/3.13/library/fractions.html (accessed 2026-12-08). States that the module supports rational number arithmetic. Used for the exact snippets.
14. SymPy 1.14.0 documentation, tutorial "Matrices", https://docs.sympy.org/latest/tutorials/intro-tutorial/matrices.html (accessed 2026-12-08). States that `eigenvects` returns tuples (eigenvalue, algebraic multiplicity, eigenvectors), that `eigenvals` returns a dictionary of eigenvalue and algebraic multiplicity, and that `charpoly` gives the characteristic polynomial. Used for snippets 026-07 and 026-12 and in the notebook.
15. NumPy v2.5 Manual, `numpy.linalg.cond`, https://numpy.org/doc/stable/reference/generated/numpy.linalg.cond.html (accessed 2026-12-08). States "Compute the condition number of a matrix", that the default `p=None` is the "2-norm, computed directly using the `SVD`", and that the condition number "is defined as the norm of x times the norm of the inverse of x". Used for snippet 026-05.

16. NumPy v2.5 Manual, "Data types", https://numpy.org/doc/stable/user/basics.types.html#overflow-errors (accessed 2026-12-08). Explains that "The fixed size of NumPy numeric types may cause overflow errors"; Python integers can expand. Used for the explanation of snippet 026-10 and the notebook's editable integer arrays.
17. Python 3.13 language reference, "Binary arithmetic operations", https://docs.python.org/3.13/reference/expressions.html#binary-arithmetic-operations (accessed 2026-12-08). States "Division of integers yields a float". Used for the line-by-line explanation of the Python calculation; this statement does not cover every operand type.

**Secondary sources to expand with**

- Sheldon Axler, *Linear Algebra Done Right*, fourth edition, https://linear.axler.net/ (accessed 2026-12-08; the page states that the edition is Open Access). A proof-first treatment that develops eigenvalues before determinants; a useful second view.
- Gilbert Strang, MIT OpenCourseWare 18.06 *Linear Algebra* (Spring 2010), https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/ (accessed 2026-12-08). The course page lists determinants and eigenvalues among its subjects. Adds many worked examples in lecture form.
- Lessons [065](../08_deeper_linear_algebra/065_determinants_from_multilinearity.md) and [066](../08_deeper_linear_algebra/066_complex_roots_factorization_and_eigenvalues.md) of this course: the proofs this lesson postpones (existence and uniqueness of the determinant, the general cofactor expansion, complex roots and the trace and determinant identities for every size).
- The main tutorial of this repository: [Math foundations 2](../../../tutorial/00_math_foundations_2_linear_algebra.md), sections 19 to 21, and [Chapter 18](../../../tutorial/18_optimization_deep_dive.md), section 18.2. They add the optimization uses.

**Unverified**

- The inequality "geometric multiplicity ≤ algebraic multiplicity" is quoted from source 6 and is not proved in this lesson.
- The "shoelace" formula for the area of a polygon, used only as an independent check in snippet 026-01, is standard coordinate geometry; no page was opened for it. Its results agree with the base-times-height and rectangle-minus-triangles calculations in the text.
- Why the installed NumPy returns a complex array from `eig` for a matrix with real eigenvalues, contrary to the sentence in its documentation, was not investigated. The lesson reports only what the run shows.
- The contents of individual chapters of Axler's book were not opened (only the book's home page was).

[Previous lesson](025_spaces_bases_rank_and_nullspace.md) · [Next lesson](027_orthogonality_least_squares_and_qr.md) · [Course map](../../COURSE_MAP.md)
