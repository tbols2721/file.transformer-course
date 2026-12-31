# 027 Orthogonality least squares and QR

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it.

New to the Python in these snippets? Read [Python for the step-by-step layer](../../references/000_python_for_the_step_by_step_layer.md) first; its lookup table says what every construct used here means.

## Prerequisites

Complete lessons 021–026. You need real dot products, norms, projection onto one direction, independent columns, transpose, elimination, and nullspace. This lesson generalizes projection from a line to a subspace and derives regression without requiring calculus.

## Learning goals

Use an orthonormal basis to calculate projections. Derive the least-squares normal equations from orthogonality. Explain the conditions for a unique parameter solution and why fitted outputs can be unique even when parameters are not. Construct a small QR factorization and state its numerical limitations.

## Orthogonal directions separate squared lengths

Two vectors are **orthogonal** when their dot product is zero. A set is **orthonormal** when its vectors are mutually orthogonal and each has norm one. Nonzero mutually orthogonal vectors are independent: dotting a zero linear combination with one vector isolates its coefficient times that vector's positive squared norm.

If u·v=0, expansion gives `‖u+v‖²=‖u‖²+‖v‖²`. This is the Pythagorean identity for orthogonal vectors in any finite real dimension. Its algebra comes from the dot product; no physical right-triangle drawing is required.

Suppose q₁,...,q_r is an orthonormal basis for a subspace S. The projection of y onto S is:

```text
p = Σ_{j=1}^r (q_jᵀy)q_j.
```

The residual e=y−p is orthogonal to each q_j, since `q_jᵀp=q_jᵀy`. It is therefore orthogonal to every linear combination in S. For any candidate z in S, write `y−z=e+(p−z)`. The two terms are orthogonal, so `‖y−z‖²=‖e‖²+‖p−z‖²`. The second term is nonnegative and vanishes only at z=p. Thus p is the unique closest point in S under this norm.

This argument proves both the minimizing property and uniqueness of the projected vector. It applies to a finite-dimensional subspace, for which a basis exists. It does not claim every arbitrary subset has a unique closest point.

### Step by step: orthogonal directions, Pythagoras, and the closest point of a subspace

This part takes the section above one idea at a time. There are seven ideas: the two words *orthogonal* and *orthonormal*; why orthogonal vectors are independent; the Pythagorean identity; the projection formula; why the residual is orthogonal to the whole subspace; why the projection is the closest point and the only closest point; and what the argument does not cover.

Two examples are used all through this lesson, so meet them now.

- **The line example.** The vector `y = (3, 1)` in the plane, and the subspace `S = span{(1, 1)}`: every multiple of `(1, 1)`, a line through the origin.
- **The plane example.** The vector `y = (1, 2, 2)` in three dimensions, and the subspace `S = span{(1, 1, 1), (−1, 0, 1)}`: a plane through the origin. This plane will turn out to be the column space of the design matrix in "Fit a line from three observations", so every number you compute here comes back later.

#### Idea 1: orthogonal and orthonormal

**Say it aloud.** Read `u·v = 0` symbol by symbol as "u dot v equals zero". Read it by meaning as "u and v are orthogonal: the sum of the products of their matching components is zero". Read `‖q‖ = 1` as "the norm of q equals one", and by meaning as "q is a unit vector: it has length one". "Orthonormal" joins the two words: *ortho*gonal to each other, and each *normal*ized to length one. Do not say "orthogonal" when you mean "orthonormal": `(1, 1)` and `(1, −1)` are orthogonal, and they are not orthonormal, because each has norm `√2`.

**How to think about it.** Ask these questions in order.

1. *What kind of object is each thing?* `u` and `v` are vectors with the same number of components. `u·v` is one real number. "Orthogonal" is a true-or-false statement about a pair of vectors. "Orthonormal" is a true-or-false statement about a whole list of vectors.
2. *What must I check for a list of r vectors to be orthonormal?* Two kinds of check. Every vector dotted with itself gives 1 (that is r checks). Every pair of different vectors gives 0 (that is one check per pair). Both kinds fit in one sentence: `q_i·q_j` equals 1 when `i = j` and 0 when `i ≠ j`.
3. *What is the smallest example?* `(1, 0)` and `(0, 1)`. A second one: `(1, 1)/√2` and `(1, −1)/√2`.
4. *What would break it?* A vector of the wrong length (fails the first check), or two vectors that lean toward each other (fails the second).
5. *What is it not saying?* Orthogonal does not mean "unrelated data" or "statistically independent"; [lesson 022](022_dot_products_norms_and_projections.md) made that point. The zero vector is orthogonal to every vector, and it is never part of an orthonormal list, because its norm is 0 and not 1.

**By hand, every step.** Check that `q₁ = (1, 1)/√2` and `q₂ = (1, −1)/√2` are orthonormal.

1. Write the components. `q₁ = (1/√2, 1/√2)` and `q₂ = (1/√2, −1/√2)`. (Scalar multiplication: divide each component by `√2`.)
2. `q₁·q₁ = (1/√2)(1/√2) + (1/√2)(1/√2)`. (Definition of the dot product.)
3. `(1/√2)(1/√2) = 1/(√2·√2) = 1/2`. (Multiply fractions; `√2·√2 = 2` by the definition of the square root.)
4. `q₁·q₁ = 1/2 + 1/2 = 1`. So `‖q₁‖ = √1 = 1`. (Add; definition of the norm.)
5. `q₂·q₂ = (1/√2)(1/√2) + (−1/√2)(−1/√2) = 1/2 + 1/2 = 1`. (A negative times a negative is positive.)
6. `q₁·q₂ = (1/√2)(1/√2) + (1/√2)(−1/√2) = 1/2 − 1/2 = 0`. (Definition of the dot product.)
7. All three checks pass: two norms equal to one, one pair with dot product zero. The list is orthonormal.

Check by a different route. Work with the vectors before dividing: `(1, 1)·(1, 1) = 2`, `(1, −1)·(1, −1) = 2`, `(1, 1)·(1, −1) = 0`. Dividing a vector by `√2` divides each dot product that it enters by `√2`. So the three numbers become `2/(√2·√2) = 1`, `1`, and `0/2 = 0`. The same result.

#### Idea 2: nonzero orthogonal vectors are independent

The original text says this in one sentence. Here is that sentence as a proof with every step.

**Say it aloud.** "If nonzero vectors are mutually orthogonal, then the only linear combination of them that equals the zero vector is the one with every coefficient zero."

**How to think about it.** Recall the definition from [lesson 025](025_spaces_bases_rank_and_nullspace.md): a list `v₁, ..., v_r` is **independent** when `c₁v₁ + ... + c_rv_r = 0` forces `c₁ = ... = c_r = 0`. So the proof must start from "some combination equals zero" and must end at "each coefficient is zero". The tool is the dot product: dotting with one of the vectors makes every other term disappear, because of orthogonality.

**By hand, every step.** What is to be shown: each `c_i = 0`. What may be assumed: each `v_i ≠ 0`; `v_i·v_j = 0` when `i ≠ j`; and `c₁v₁ + ... + c_rv_r = 0`.

1. Take the dot product of both sides with `v₁`: `v₁·(c₁v₁ + c₂v₂ + ... + c_rv_r) = v₁·0`. (The same operation applied to equal vectors gives equal numbers.)
2. The right side is `0`. (The dot product with the zero vector is a sum of zeros.)
3. The left side is `c₁(v₁·v₁) + c₂(v₁·v₂) + ... + c_r(v₁·v_r)`. (The dot product distributes over sums and lets scalars out, lesson 022.)
4. `v₁·v₂ = 0`, ..., `v₁·v_r = 0`. (Hypothesis: mutually orthogonal. This is where orthogonality is used.)
5. So the equation is `c₁(v₁·v₁) = 0`. (Steps 2, 3, 4.)
6. `v₁·v₁ = ‖v₁‖² > 0`. (Hypothesis: `v₁` is nonzero, and the norm is zero only for the zero vector. This is where "nonzero" is used.)
7. Divide both sides by the positive number `v₁·v₁`: `c₁ = 0`.
8. The same seven steps with `v₂` in place of `v₁` give `c₂ = 0`, and so on for each index.

Concrete check with numbers. Take `v₁ = (1, 1)`, `v₂ = (1, −1)` and suppose `c₁(1, 1) + c₂(1, −1) = (0, 0)`. Dot with `(1, 1)`: `c₁·2 + c₂·0 = 0`, so `c₁ = 0`. Dot with `(1, −1)`: `c₁·0 + c₂·2 = 0`, so `c₂ = 0`.

Where each hypothesis matters. Drop "nonzero": the list `(1, 0), (0, 0)` is mutually orthogonal, and `0·(1, 0) + 5·(0, 0) = 0` with a nonzero coefficient, so the list is dependent. Drop "orthogonal": the proof's step 4 fails, and for example `(1, 0), (2, 0)` is dependent.

#### Idea 3: the Pythagorean identity

**Say it aloud.** Read `‖u+v‖² = ‖u‖² + ‖v‖²` as "the squared norm of u plus v equals the squared norm of u plus the squared norm of v". By meaning: "when two vectors are orthogonal, the squared length of their sum is the sum of their squared lengths". Always say the condition. Without "when u and v are orthogonal" the sentence is false.

**How to think about it.** Each side is one nonnegative number. The identity is not a definition; it is a consequence of one expansion. The expansion always produces three terms, and orthogonality removes the middle one. So the question to ask every time is: "where did the cross term `2u·v` go, and what made it zero?"

**By hand, every step.** General symbols first, because the derivation is short.

1. `‖u+v‖² = (u+v)·(u+v)`. (Definition of the squared norm, lesson 022.)
2. `= u·(u+v) + v·(u+v)`. (Distribute the left factor.)
3. `= u·u + u·v + v·u + v·v`. (Distribute each of the two terms.)
4. `= u·u + 2(u·v) + v·v`. (The dot product is symmetric: `v·u = u·v`.)
5. `= ‖u‖² + 2(u·v) + ‖v‖²`. (Definition of the squared norm, twice.)
6. If `u·v = 0`, then `‖u+v‖² = ‖u‖² + ‖v‖²`. (Substitute zero for the cross term.)

Now numbers. Take `u = (1, 2)` and `v = (2, −1)`.

1. `u·v = 1·2 + 2·(−1) = 2 − 2 = 0`. The vectors are orthogonal.
2. `u + v = (1+2, 2+(−1)) = (3, 1)`.
3. `‖u+v‖² = 3² + 1² = 9 + 1 = 10`.
4. `‖u‖² = 1² + 2² = 5` and `‖v‖² = 2² + (−1)² = 5`.
5. `5 + 5 = 10`. The two sides agree.

Now a pair that is not orthogonal: `u = (1, 2)`, `v = (1, 1)`.

1. `u·v = 1·1 + 2·1 = 3`. Not zero.
2. `u + v = (2, 3)` and `‖u+v‖² = 4 + 9 = 13`.
3. `‖u‖² + ‖v‖² = 5 + 2 = 7`.
4. The sides differ by `13 − 7 = 6`, which is exactly `2(u·v) = 2·3`. Step 5 of the general derivation predicted this.

**In Python, line by line.** Plain Python only: lists and loops. The function `dot` prints each product so that you can match it to the hand steps.

<!-- run:027-01 -->
```python
def dot(u, v):
    total = 0
    for k in range(len(u)):
        product = u[k] * v[k]
        print(f"    component {k + 1}: {u[k]} * {v[k]} = {product}")
        total = total + product
    return total

def add(u, v):
    return [u[k] + v[k] for k in range(len(u))]

def squared_norm(v):
    return sum(component * component for component in v)

for u, v in [([1, 2], [2, -1]), ([1, 2], [1, 1])]:
    print(f"u = {u}, v = {v}")
    d = dot(u, v)
    print(f"  u . v = {d}  ->  orthogonal: {d == 0}")
    s = add(u, v)
    left = squared_norm(s)
    right = squared_norm(u) + squared_norm(v)
    print(f"  u + v = {s}")
    print(f"  ||u+v||^2 = {left}")
    print(f"  ||u||^2 + ||v||^2 = {squared_norm(u)} + {squared_norm(v)} = {right}")
    print(f"  difference = {left - right} = 2 (u . v) = {2 * d}")
```
<!-- out:027-01 -->
```text
u = [1, 2], v = [2, -1]
    component 1: 1 * 2 = 2
    component 2: 2 * -1 = -2
  u . v = 0  ->  orthogonal: True
  u + v = [3, 1]
  ||u+v||^2 = 10
  ||u||^2 + ||v||^2 = 5 + 5 = 10
  difference = 0 = 2 (u . v) = 0
u = [1, 2], v = [1, 1]
    component 1: 1 * 1 = 1
    component 2: 2 * 1 = 2
  u . v = 3  ->  orthogonal: False
  u + v = [2, 3]
  ||u+v||^2 = 13
  ||u||^2 + ||v||^2 = 5 + 2 = 7
  difference = 6 = 2 (u . v) = 6
```

- `def dot(u, v):` defines the dot product as a loop. `total` starts at 0. For each position `k`, `product = u[k] * v[k]` multiplies the matching components, the `print` shows it, and `total = total + product` adds it in. Say it: "for k in the range of the length of u, multiply u at k by v at k and add it to the total." Python counts positions from 0, so the print shows `k + 1` to match the mathematical numbering.
- `def add(u, v):` returns a new list. The expression `[u[k] + v[k] for k in range(len(u))]` is a list comprehension: "the list of u at k plus v at k, for each k".
- `def squared_norm(v):` returns `sum(component * component for component in v)`: "the sum of each component times itself". No square root is taken, so integers stay integers.
- `for u, v in [([1, 2], [2, -1]), ([1, 2], [1, 1])]:` runs the body twice, first with the orthogonal pair and then with the pair that is not orthogonal.
- `d = dot(u, v)` holds 0 the first time and 3 the second time. `d == 0` is a comparison; it produces `True` or `False`.
- `left` holds `‖u+v‖²` (10, then 13). `right` holds `‖u‖² + ‖v‖²` (10, then 7). The last print shows `left - right` beside `2 * d`: 0 and 0, then 6 and 6. The identity with the cross term kept holds both times; the identity without it holds only when `d` is 0.

**Common mistake.** Writing `‖u+v‖² = ‖u‖² + ‖v‖²` for vectors that have not been checked for orthogonality. The second half of the output above is this mistake with numbers: the true value is 13, and the formula without the cross term gives 7. How to notice it: compute `u·v` first; if it is not zero, the cross term `2(u·v)` must stay. The repair is the three-term expansion of step 5.

#### Idea 4: the projection formula

**Say it aloud.** Read `p = Σ_{j=1}^r (q_jᵀy)q_j` symbol by symbol as "p equals the sum, for j from one to r, of q-sub-j transpose y, times q-sub-j". By meaning: "for each basis direction, measure how much of y lies along it, make that multiple of the direction, and add the pieces". The symbol `q_jᵀy` is the dot product `q_j·y` written as a matrix product: the row `q_jᵀ` times the column `y` is a 1-by-1 result, one number. Both notations mean the same number. Do not read `(q_jᵀy)q_j` as a dot product of three things; it is a *number* times a *vector*.

**How to think about it.**

1. *What kind of object is each thing?* `y` is a vector in `ℝᵐ`. Each `q_j` is a vector in `ℝᵐ`. Each `q_jᵀy` is a number, called a **coefficient**. The projection `p` is a vector in `ℝᵐ` that lies in `S`. The residual `e = y − p` is a vector in `ℝᵐ`.
2. *What is fixed and what varies?* The subspace `S` and its orthonormal basis are fixed. `y` is the input. `p` and `e` are outputs.
3. *What is the smallest example?* One direction (`r = 1`). Then `p = (q₁·y)q₁`, which is the projection onto a line from lesson 022 with a unit vector. Lesson 022 wrote the coefficient as `(u·v)/(v·v)`; with `v = q₁` the denominator `q₁·q₁` is 1 and disappears.
4. *What would break it?* A basis that is not orthonormal. The formula adds one-direction projections, and that is only correct when the directions do not overlap. See the common mistake below.
5. *How do I avoid square roots by hand?* If `a` is any nonzero vector and `q = a/‖a‖`, then `(q·y)q = ((a·y)/‖a‖)(a/‖a‖) = ((a·y)/(a·a))a`. So with an *orthogonal* basis `a₁, ..., a_r` that has not been normalized, `p = Σ_j ((a_j·y)/(a_j·a_j)) a_j`. The division by `a_j·a_j` does the normalizing. This form uses only fractions.

**By hand, every step.** The line example: project `y = (3, 1)` onto `S = span{(1, 1)}`.

1. The direction is `a = (1, 1)`. `a·a = 1·1 + 1·1 = 2`. (Dot product.)
2. `a·y = 1·3 + 1·1 = 4`. (Dot product.)
3. Coefficient: `(a·y)/(a·a) = 4/2 = 2`. (Divide by the nonzero number 2.)
4. `p = 2·(1, 1) = (2, 2)`. (Scalar multiplication.)
5. `e = y − p = (3−2, 1−2) = (1, −1)`. (Subtract componentwise.)
6. Check orthogonality: `e·a = 1·1 + (−1)·1 = 0`.

The same with the unit vector, to see the formula exactly as the lesson writes it. `q = (1, 1)/√2`. `qᵀy = (3 + 1)/√2 = 4/√2`. `p = (4/√2)·(1, 1)/√2 = (4/2)(1, 1) = (2, 2)`. The two `√2` factors multiply to 2, as point 5 above said they would.

The plane example: project `y = (1, 2, 2)` onto `S = span{a₁, a₂}` with `a₁ = (1, 1, 1)` and `a₂ = (−1, 0, 1)`.

1. Check that the basis is orthogonal: `a₁·a₂ = 1·(−1) + 1·0 + 1·1 = −1 + 0 + 1 = 0`. (Without this check the formula may not be used.)
2. `a₁·a₁ = 1 + 1 + 1 = 3`.
3. `a₁·y = 1·1 + 1·2 + 1·2 = 5`.
4. First coefficient: `5/3`. First piece: `(5/3)(1, 1, 1) = (5/3, 5/3, 5/3)`.
5. `a₂·a₂ = (−1)² + 0² + 1² = 2`.
6. `a₂·y = (−1)·1 + 0·2 + 1·2 = −1 + 0 + 2 = 1`.
7. Second coefficient: `1/2`. Second piece: `(1/2)(−1, 0, 1) = (−1/2, 0, 1/2)`.
8. Add the pieces, one component at a time, with the common denominator 6. First: `5/3 − 1/2 = 10/6 − 3/6 = 7/6`. Second: `5/3 + 0 = 5/3`. Third: `5/3 + 1/2 = 10/6 + 3/6 = 13/6`.
9. `p = (7/6, 5/3, 13/6)`.
10. `e = y − p`. First: `1 − 7/6 = −1/6`. Second: `2 − 5/3 = 6/3 − 5/3 = 1/3`. Third: `2 − 13/6 = 12/6 − 13/6 = −1/6`. So `e = (−1/6, 1/3, −1/6)`.
11. Check: `e·a₁ = −1/6 + 1/3 − 1/6 = −1/6 + 2/6 − 1/6 = 0`. `e·a₂ = (−1)(−1/6) + 0 + 1·(−1/6) = 1/6 − 1/6 = 0`.

Check by a different route: Pythagoras. `y = p + e` with `p·e = 0`, so `‖y‖²` must equal `‖p‖² + ‖e‖²`. `‖y‖² = 1 + 4 + 4 = 9`. `‖p‖² = 49/36 + 25/9 + 169/36 = 49/36 + 100/36 + 169/36 = 318/36 = 53/6`. `‖e‖² = 1/36 + 1/9 + 1/36 = 1/36 + 4/36 + 1/36 = 6/36 = 1/6`. Sum: `53/6 + 1/6 = 54/6 = 9`. The check agrees.

In orthonormal form the same numbers read: `q₁ = (1, 1, 1)/√3`, `q₂ = (−1, 0, 1)/√2`, `q₁ᵀy = 5/√3`, `q₂ᵀy = 1/√2`, and `p = (5/√3)q₁ + (1/√2)q₂`.

**In Python, line by line.** First exact arithmetic with `fractions.Fraction` (plain Python), using the square-root-free form.

<!-- run:027-02 -->
```python
from fractions import Fraction as F

def dot(u, v):
    return sum(a * b for a, b in zip(u, v))

def project_onto_orthogonal(y, basis):
    """Project y onto the span of mutually orthogonal nonzero vectors (not necessarily unit length)."""
    p = [F(0)] * len(y)
    for a in basis:
        coefficient = F(dot(a, y), dot(a, a))
        piece = [coefficient * component for component in a]
        print(f"  direction {a}: (a.y)/(a.a) = {dot(a, y)}/{dot(a, a)} = {coefficient}, piece = {[str(c) for c in piece]}")
        p = [pi + ci for pi, ci in zip(p, piece)]
    return p

print("Line: y = (3, 1) onto span{(1, 1)}")
y = [3, 1]
p = project_onto_orthogonal(y, [[1, 1]])
e = [yi - pi for yi, pi in zip(y, p)]
print("  p =", [str(c) for c in p], " e = y - p =", [str(c) for c in e])
print("  e . (1,1) =", dot(e, [1, 1]))

print("Plane: y = (1, 2, 2) onto span{(1, 1, 1), (-1, 0, 1)}")
y = [1, 2, 2]
basis = [[1, 1, 1], [-1, 0, 1]]
print("  the two directions are orthogonal:", dot(basis[0], basis[1]) == 0)
p = project_onto_orthogonal(y, basis)
e = [yi - pi for yi, pi in zip(y, p)]
print("  p =", [str(c) for c in p])
print("  e =", [str(c) for c in e])
for a in basis:
    print(f"  e . {a} = {dot(e, a)}")
print("  ||y||^2 =", dot(y, y), " ||p||^2 =", dot(p, p), " ||e||^2 =", dot(e, e),
      " sum =", dot(p, p) + dot(e, e))
```
<!-- out:027-02 -->
```text
Line: y = (3, 1) onto span{(1, 1)}
  direction [1, 1]: (a.y)/(a.a) = 4/2 = 2, piece = ['2', '2']
  p = ['2', '2']  e = y - p = ['1', '-1']
  e . (1,1) = 0
Plane: y = (1, 2, 2) onto span{(1, 1, 1), (-1, 0, 1)}
  the two directions are orthogonal: True
  direction [1, 1, 1]: (a.y)/(a.a) = 5/3 = 5/3, piece = ['5/3', '5/3', '5/3']
  direction [-1, 0, 1]: (a.y)/(a.a) = 1/2 = 1/2, piece = ['-1/2', '0', '1/2']
  p = ['7/6', '5/3', '13/6']
  e = ['-1/6', '1/3', '-1/6']
  e . [1, 1, 1] = 0
  e . [-1, 0, 1] = 0
  ||y||^2 = 9  ||p||^2 = 53/6  ||e||^2 = 1/6  sum = 9
```

- `from fractions import Fraction as F` imports the exact rational type under the short name `F`. `F(5, 3)` is the number five thirds, stored as two integers.
- `def dot(u, v):` uses `zip(u, v)`, which pairs the matching components: "the sum of a times b for each pair a, b".
- `def project_onto_orthogonal(y, basis):` starts `p` as a list of exact zeros, `[F(0)] * len(y)`. For each direction `a` it computes `coefficient = F(dot(a, y), dot(a, a))`: "the fraction a dot y over a dot a". Then `piece` is that coefficient times each component of `a`. The line `p = [pi + ci for pi, ci in zip(p, piece)]` adds the piece to the running total. After the loop `p` holds the projection.
- `e = [yi - pi for yi, pi in zip(y, p)]` is the residual, component by component.
- The first block prints the line example: coefficient 2, `p = (2, 2)`, `e = (1, −1)`, and `e·(1,1) = 0`.
- The second block first prints that the two directions are orthogonal. Then the function prints the two coefficients `5/3` and `1/2` and the two pieces, the same as hand steps 4 and 7. The last line prints `‖y‖² = 9`, `‖p‖² = 53/6`, `‖e‖² = 1/6` and their sum 9: the Pythagoras check.

Now the same projection with unit vectors, first in plain Python with `math.sqrt` and then with NumPy. The answers are floats, so they are rounded for printing.

<!-- run:027-03 -->
```python
import math
import numpy as np

# Part 1: plain Python with unit vectors (floats, because of the square roots).
q1 = [1 / math.sqrt(3), 1 / math.sqrt(3), 1 / math.sqrt(3)]
q2 = [-1 / math.sqrt(2), 0.0, 1 / math.sqrt(2)]
y = [1.0, 2.0, 2.0]

def dot(u, v):
    return sum(a * b for a, b in zip(u, v))

c1 = dot(q1, y)
c2 = dot(q2, y)
p = [c1 * a + c2 * b for a, b in zip(q1, q2)]
print("plain Python")
print("  q1.q1, q2.q2, q1.q2 =", round(dot(q1, q1), 12), round(dot(q2, q2), 12), round(dot(q1, q2), 12))
print("  coefficients q1.y, q2.y =", round(c1, 6), round(c2, 6))
print("  p =", [round(value, 6) for value in p])

# Part 2: NumPy. The columns of Q are q1 and q2.
Q = np.array([q1, q2]).T
y = np.array(y)
coefficients = Q.T @ y
p = Q @ coefficients
e = y - p
print("NumPy")
print("  Q.shape =", Q.shape)
print("  Q.T @ y =", np.round(coefficients, 6))
print("  p = Q @ (Q.T @ y) =", np.round(p, 6))
print("  e = y - p =", np.round(e, 6))
print("  Q.T @ e is zero to rounding:", np.allclose(Q.T @ e, 0))
print("  exact answer for comparison: 7/6, 5/3, 13/6 =", round(7 / 6, 6), round(5 / 3, 6), round(13 / 6, 6))
```
<!-- out:027-03 -->
```text
plain Python
  q1.q1, q2.q2, q1.q2 = 1.0 1.0 0.0
  coefficients q1.y, q2.y = 2.886751 0.707107
  p = [1.166667, 1.666667, 2.166667]
NumPy
  Q.shape = (3, 2)
  Q.T @ y = [2.886751 0.707107]
  p = Q @ (Q.T @ y) = [1.166667 1.666667 2.166667]
  e = y - p = [-0.166667  0.333333 -0.166667]
  Q.T @ e is zero to rounding: True
  exact answer for comparison: 7/6, 5/3, 13/6 = 1.166667 1.666667 2.166667
```

- `q1` and `q2` are Python lists of floats: the unit vectors `(1, 1, 1)/√3` and `(−1, 0, 1)/√2`.
- `c1 = dot(q1, y)` holds `5/√3 ≈ 2.886751`. `c2 = dot(q2, y)` holds `1/√2 ≈ 0.707107`. These are the coefficients `q_jᵀy`.
- `p = [c1 * a + c2 * b for a, b in zip(q1, q2)]` builds `c1·q1 + c2·q2` one component at a time. It prints `1.166667, 1.666667, 2.166667`, the decimals of `7/6, 5/3, 13/6`.
- From here on the code is NumPy. `np.array([q1, q2])` makes a 2-by-3 array whose *rows* are `q1` and `q2`. `.T` is the transpose, so `Q` is 3-by-2 with `q1` and `q2` as *columns*. `Q.shape` prints `(3, 2)`.
- `coefficients = Q.T @ y`. The operator `@` is matrix multiplication. `Q.T` is 2-by-3 and `y` has 3 components, so the result has 2 components: the two dot products `q1·y` and `q2·y` at once. Say it: "Q transpose times y".
- `p = Q @ coefficients` multiplies each column of `Q` by its coefficient and adds: `c1·q1 + c2·q2`. Say it: "Q times the coefficients".
- `np.allclose(Q.T @ e, 0)` asks whether both dot products of the residual with the basis are zero up to rounding. It prints `True`. With floats, test "close to zero", not "equal to zero".

**Picture.** Look first at the left panel. The grey line is the subspace `S`. The solid blue arrow is `y = (3, 1)`. The solid green arrow along the line is the projection `p = (2, 2)`. The dashed red arrow from the tip of `p` to the tip of `y` is the residual `e = (1, −1)`. The small square at `p` marks the right angle between `e` and the line. The two orange squares are two other candidates on the line, `z = (1, 1)` and `z = (3, 3)`; the dotted orange segments join them to `y`, and each has length 2, which is longer than the residual's length `√2 ≈ 1.41`. The right panel plots the squared distance from `y` to `z = t·(1, 1)` against `t`. The dashed red horizontal line is at height 2, the squared length of `e`. The shaded band above it is the extra amount `‖p − z‖²`. Conclude: the squared distance is never below 2, and it equals 2 only at `t = 2`, where `z = p`.

![Left: the vector y = (3, 1), its projection p = (2, 2) on the line spanned by (1, 1), and the perpendicular residual. Right: the squared distance from y to each point of the line, a parabola with minimum 2 at t = 2](../../figures/027_projection_line.png)

**Common mistake.** Using the sum-of-projections formula with a basis that is not orthogonal. The plane above is also spanned by `(1, 1, 1)` and `(0, 1, 2)`. Those two vectors are a basis of the same plane, and they are not orthogonal. Project onto each separately and add:

<!-- run:027-04 -->
```python
from fractions import Fraction as F

def dot(u, v):
    return sum(a * b for a, b in zip(u, v))

y = [1, 2, 2]
columns = [[1, 1, 1], [0, 1, 2]]          # a basis of the same plane, but NOT orthogonal
print("the two columns are orthogonal:", dot(columns[0], columns[1]) == 0, " (their dot product is", dot(columns[0], columns[1]), ")")

wrong = [F(0)] * 3
for a in columns:
    coefficient = F(dot(a, y), dot(a, a))
    wrong = [w + coefficient * component for w, component in zip(wrong, a)]
residual = [yi - wi for yi, wi in zip(y, wrong)]
print("sum of the two separate projections:", [str(value) for value in wrong])
print("its residual:", [str(value) for value in residual])
for a in columns:
    print(f"  residual . {a} = {dot(residual, a)}  (should be 0)")
print("correct projection: ['7/6', '5/3', '13/6'], squared error 1/6; squared error of the wrong vector:",
      dot(residual, residual))
```
<!-- out:027-04 -->
```text
the two columns are orthogonal: False  (their dot product is 3 )
sum of the two separate projections: ['5/3', '43/15', '61/15']
its residual: ['-2/3', '-13/15', '-31/15']
  residual . [1, 1, 1] = -18/5  (should be 0)
  residual . [0, 1, 2] = -5  (should be 0)
correct projection: ['7/6', '5/3', '13/6'], squared error 1/6; squared error of the wrong vector: 82/15
```

The result `(5/3, 43/15, 61/15)` is not the projection. Its residual has dot products `−18/5` and `−5` with the two columns, not zero, and its squared error is `82/15 ≈ 5.47` against the correct `1/6 ≈ 0.17`. The reason: the part of `y` along `(1, 1, 1)` and the part along `(0, 1, 2)` overlap, so adding them counts the shared part twice. How to notice it: always compute the dot products among the basis vectors before using the formula. The repair is either to make the basis orthogonal first (the Gram–Schmidt section of this lesson) or to solve the normal equations (the least-squares section).

#### Idea 5: the residual is orthogonal to all of S

**Say it aloud.** "e equals y minus p, and q-j transpose e equals zero for every j. So e is orthogonal to every vector of S, not only to the basis vectors."

**By hand, every step.** What is to be shown: `q_kᵀe = 0` for each `k`, and then `zᵀe = 0` for every `z` in `S`. What may be assumed: the `q_j` are orthonormal, and `p = Σ_j (q_jᵀy)q_j`.

1. Fix one index `k`. `q_kᵀp = q_kᵀ(Σ_j (q_jᵀy)q_j)`. (Substitute the definition of `p`.)
2. `= Σ_j (q_jᵀy)(q_kᵀq_j)`. (The dot product distributes over the sum; each number `q_jᵀy` comes out.)
3. `q_kᵀq_j` is 1 when `j = k` and 0 otherwise. (Orthonormal. This is where the hypothesis is used.)
4. So only the term `j = k` survives: `q_kᵀp = q_kᵀy`. (Every other term is a number times 0.)
5. `q_kᵀe = q_kᵀ(y − p) = q_kᵀy − q_kᵀp = q_kᵀy − q_kᵀy = 0`. (Definition of `e`; distribute; step 4.)
6. Now take any `z` in `S`. Because the `q_j` are a basis of `S`, `z = c₁q₁ + ... + c_rq_r` for some numbers `c_j`. (Definition of a basis, lesson 025.)
7. `zᵀe = c₁(q₁ᵀe) + ... + c_r(q_rᵀe) = c₁·0 + ... + c_r·0 = 0`. (Distribute; step 5 for each index.)

In the plane example: step 4 says `q₁ᵀp = q₁ᵀy`. Check: `a₁·p = 7/6 + 5/3 + 13/6 = 7/6 + 10/6 + 13/6 = 30/6 = 5 = a₁·y`. The projection has the same coefficient along each basis direction as `y` has. That is the meaning of step 4: `p` keeps everything of `y` that the subspace can see.

#### Idea 6: the projection is the closest point, and the only one

**Say it aloud.** Read `‖y−z‖² = ‖e‖² + ‖p−z‖²` as "the squared distance from y to z equals the squared norm of e plus the squared distance from p to z". By meaning: "the squared distance from y to any candidate z in the subspace splits into a part that no candidate can remove, and a part that is zero only when the candidate is p".

**How to think about it.** This is a proof that something is a minimum without calculus. The pattern is worth learning, because it returns in the least-squares section and again in lesson 028. (1) Write the thing to be minimized as a fixed part plus a part that cannot be negative. (2) Find when the second part is zero. The questions: Which vector is in `S` and which is orthogonal to `S`? Then Pythagoras applies to that pair.

**By hand, every step.** What is to be shown: for every `z` in `S`, `‖y−z‖² ≥ ‖e‖²`, with equality only when `z = p`.

1. `y − z = (y − p) + (p − z)`. (Subtract and add `p`; nothing has changed.)
2. `y − p = e`. (Definition of the residual.)
3. `p − z` is in `S`. (`p` is in `S`, `z` is in `S`, and a subspace is closed under linear combinations, lesson 025. This is where "S is a subspace" is used.)
4. `e·(p − z) = 0`. (Idea 5: `e` is orthogonal to every vector of `S`.)
5. `‖y−z‖² = ‖e + (p−z)‖² = ‖e‖² + ‖p−z‖²`. (The Pythagorean identity of Idea 3, allowed by step 4.)
6. `‖p−z‖² ≥ 0`. (A squared norm is a sum of squares.)
7. So `‖y−z‖² ≥ ‖e‖²`. (Steps 5 and 6.)
8. Equality holds exactly when `‖p−z‖² = 0`, that is when `p − z` is the zero vector, that is when `z = p`. (The norm is zero only for the zero vector.)
9. Taking nonnegative square roots keeps the order, so `‖y−z‖ ≥ ‖e‖` too, with the same case of equality.

Numbers for the line example. A candidate is `z = t(1, 1) = (t, t)`. Directly: `‖y−z‖² = (3−t)² + (1−t)² = (9 − 6t + t²) + (1 − 2t + t²) = 2t² − 8t + 10`. By the split: `‖e‖² = 1² + (−1)² = 2` and `‖p−z‖² = (2−t)² + (2−t)² = 2(t−2)² = 2t² − 8t + 8`, total `2t² − 8t + 10`. The two expressions are the same polynomial. Completing the square (lesson 013) on the direct form gives `2(t−2)² + 2`, which shows the minimum value 2 at `t = 2` a third way.

**In Python, line by line.** Plain Python with exact fractions. The table compares the direct squared distance with the split for seven values of `t`.

<!-- run:027-05 -->
```python
from fractions import Fraction as F

y = [3, 1]
p = [2, 2]
e = [y[0] - p[0], y[1] - p[1]]
e_sq = e[0] ** 2 + e[1] ** 2
print("e =", e, " ||e||^2 =", e_sq)
print(" t   z = t(1,1)    ||y - z||^2   ||e||^2 + ||p - z||^2")
for t in [F(0), F(1), F(3, 2), F(2), F(5, 2), F(3), F(4)]:
    z = [t, t]
    direct = (y[0] - z[0]) ** 2 + (y[1] - z[1]) ** 2
    split = e_sq + (p[0] - z[0]) ** 2 + (p[1] - z[1]) ** 2
    print(f"{str(t):>4}  ({str(z[0]):>3}, {str(z[1]):>3})   {str(direct):>8}      {str(split):>8}")
```
<!-- out:027-05 -->
```text
e = [1, -1]  ||e||^2 = 2
 t   z = t(1,1)    ||y - z||^2   ||e||^2 + ||p - z||^2
   0  (  0,   0)         10            10
   1  (  1,   1)          4             4
 3/2  (3/2, 3/2)        5/2           5/2
   2  (  2,   2)          2             2
 5/2  (5/2, 5/2)        5/2           5/2
   3  (  3,   3)          4             4
   4  (  4,   4)         10            10
```

- `e = [y[0] - p[0], y[1] - p[1]]` holds `[1, -1]`, and `e_sq` holds its squared norm 2.
- The loop variable `t` takes exact values, some of them halves, so that the table has non-integer rows too.
- `direct` is `(3−t)² + (1−t)²`. `split` is `2 + (2−t)² + (2−t)²`. The format code `:>8` pads the text to eight characters, aligned right, so that the columns line up.
- Read the two right-hand columns: they are equal in every row. Read down either column: 10, 4, 5/2, 2, 5/2, 4, 10. The smallest value is 2 at `t = 2`, and the values are equal in pairs on either side of it.

#### Idea 7: what the argument does not cover

**How to think about it.** The original text ends with a limit: the result is for a finite-dimensional *subspace*, not for an arbitrary subset. The proof used the subspace property in step 3 of Idea 6. A set that is not a subspace can fail in two ways.

- *More than one closest point.* Let the set be the two points `(1, 0)` and `(−1, 0)`, and `y = (0, 0)`. Both points are at distance 1. No single closest point exists. The set is not a subspace: it does not contain `0`.
- *No closest point.* Let the set be all `(t, 0)` with `t > 0` (the open half-line), and `y = (−1, 0)`. The distance to `(t, 0)` is `t + 1`, which can be made as near to 1 as you like and never equals 1, because `t = 0` is not allowed.

So when you read "project onto", ask what is being projected onto. For a subspace the answer is one well-defined vector. For other sets the statement needs its own argument.

**Why a researcher cares.** A Transformer attention head reads from the residual stream through a matrix whose column space is a low-dimensional subspace. Chapter 17 of the main tutorial measures this in GPT-2: [17.7 Projections and subspaces](../../../tutorial/17_linear_algebra_deeper.md#177-projections-and-subspaces-what-a-head-reads-and-writes) builds an orthonormal basis of a head's 64-dimensional read subspace with a QR factorization, forms the projection, and reports `‖x‖ = 28.490`, `‖Px‖ = 7.804` and `‖x − Px‖ = 27.401` for a random 768-dimensional `x`. Those three numbers obey the identity of Idea 3 as far as their printed digits allow: `7.804² + 27.401² = 60.902416 + 750.814801 = 811.717217 ≈ 811.72` and `28.490² = 811.6801 ≈ 811.68` (both rounded to two decimals). The two sides differ by about `0.037` (exactly `0.037117`), and that gap comes from the printed lengths, not from the identity. Each length is rounded to three decimals, so it can be off by up to `0.0005`. Squaring a length `x` that is off by `h` changes the square by about `2xh`: up to `2·28.490·0.0005 ≈ 0.028` on the right side, and up to `2·7.804·0.0005 + 2·27.401·0.0005 ≈ 0.035` on the left side. A gap of up to about `0.064` is therefore possible from rounding alone, and `0.037` is inside it. The code is `code/11_linear_algebra_lora.py`, lines 264 and 265 (`torch.linalg.qr`, then `P = Ur @ Ur.T`). The tutorial uses row vectors (`xW`), where this course uses column vectors (`Ax`); the mathematics is the same with every matrix transposed. If you misunderstand the split, you misread such a measurement: "the head sees 7.8 of 28.5" is a statement about lengths, and lengths do not add (`7.8 + 27.4 ≠ 28.5`); squared lengths do.

## Projection matrices encode the same operation

Put the orthonormal basis vectors in the columns of Q. Then `QᵀQ=I_r` and `p=QQᵀy`. The m-by-m matrix P=QQᵀ satisfies `Pᵀ=P` and `P²=P`. The second property is **idempotence**: projecting an already projected vector changes nothing.

If Q is m-by-r with r<m, QᵀQ is the r-by-r identity but QQᵀ is not the m-by-m identity. It preserves directions in S and removes directions orthogonal to S. Shape and subspace meaning prevent a common mistaken cancellation.

For S=span(1,1) in ℝ², q=(1,1)/√2, so `P=(1/2)[[1,1],[1,1]]`. Projecting y=(3,1) gives p=(2,2) and residual (1,−1). The residual's dot product with q is zero; squared error is two. A different spanning vector such as (2,2) yields the same geometric projection after normalization.

### Step by step: the projection as one matrix

This part turns the sum of Idea 4 into a single matrix `P = QQᵀ`, computes that matrix entry by entry for the line and for the plane, proves its two properties, and separates the two products `QᵀQ` and `QQᵀ`, which look alike and are different objects.

#### Idea 1: from a sum to the matrix QQᵀ

**Say it aloud.** Read `QᵀQ = I_r` as "Q transpose Q equals the r-by-r identity". By meaning: "the columns of Q are orthonormal". Read `p = QQᵀy` as "p equals Q, times Q transpose, times y". By meaning, from right to left, because the rightmost factor acts first: "take the dot product of y with each basis vector, then use those numbers as the weights of the basis vectors". Read `P = QQᵀ` as "P equals Q Q transpose: the projection matrix onto the column space of Q".

**How to think about it.**

1. *What are the shapes?* `Q` has `m` rows and `r` columns: one column per basis vector, each with `m` components. `Qᵀ` is `r`-by-`m`. So `QᵀQ` is `r`-by-`r` and `QQᵀ` is `m`-by-`m`. Write the shapes before anything else. Two products of the same two letters in opposite order have different sizes.
2. *What does each product compute?* The entry in row `i`, column `j` of `QᵀQ` is (row `i` of `Qᵀ`) times (column `j` of `Q`), which is `q_i·q_j`. So `QᵀQ` is the table of all dot products among the basis vectors, and "orthonormal" says that table is the identity.
3. *Why is `QQᵀy` the projection?* `Qᵀy` is the column of coefficients `(q₁ᵀy, ..., q_rᵀy)`. A matrix times a column is the combination of the matrix's columns with those weights (lesson 023). So `Q(Qᵀy) = (q₁ᵀy)q₁ + ... + (q_rᵀy)q_r`, which is the sum of Idea 4. Matrix multiplication is associative, so `Q(Qᵀy) = (QQᵀ)y`.
4. *What is `QQᵀ` as a sum?* `QQᵀ = q₁q₁ᵀ + ... + q_rq_rᵀ`. Each term `q qᵀ` is a column times a row: an `m`-by-`m` matrix whose entry in row `i`, column `j` is (component `i` of `q`) times (component `j` of `q`). Here the subscripts `i` and `j` count components of one vector `q`, not different basis vectors; to keep the two apart, write component `i` of the basis vector `q_k` as `(q_k)_i`. Such a product of a column and a row is called an **outer product**. Why the sum is right, one entry at a time: entry `(i, j)` of `QQᵀ` is (row `i` of `Q`) times (column `j` of `Qᵀ`), which is `Q_i1 Q_j1 + ... + Q_ir Q_jr`, where `Q_ik` is the entry of `Q` in row `i`, column `k` (column `j` of `Qᵀ` is row `j` of `Q`). Column `k` of `Q` is `q_k`, so `Q_ik = (q_k)_i` and the entry is `(q₁)_i(q₁)_j + ... + (q_r)_i(q_r)_j`. Term `k` of that sum is entry `(i, j)` of `q_k q_kᵀ`. Every entry of `QQᵀ` equals the same entry of `q₁q₁ᵀ + ... + q_rq_rᵀ`, so the two matrices are equal. Compare: `qᵀq` (row times column) is one number; `qqᵀ` (column times row) is a full matrix.

**By hand, every step.** The line example, `q = (1, 1)/√2`.

1. `Q` is the 2-by-1 matrix with the single column `q`. `Qᵀ` is the 1-by-2 row `(1/√2, 1/√2)`.
2. `QᵀQ = (1/√2)(1/√2) + (1/√2)(1/√2) = 1/2 + 1/2 = 1`. A 1-by-1 matrix, the identity `I₁`. (Row times column.)
3. `QQᵀ` is 2-by-2. Entry (1,1): `(1/√2)(1/√2) = 1/2`. Entry (1,2): `(1/√2)(1/√2) = 1/2`. Entry (2,1): `1/2`. Entry (2,2): `1/2`. (Column times row: entry `(i, j)` is component `i` times component `j`.)
4. So `P = (1/2)[[1, 1], [1, 1]]`, as the lesson states.
5. `Py` for `y = (3, 1)`. First component: `(1/2)(1·3 + 1·1) = (1/2)(4) = 2`. Second component: `(1/2)(1·3 + 1·1) = 2`. So `Py = (2, 2)`, the projection found earlier.
6. `P²`. Entry (1,1) of `P·P`: `(1/2)(1/2) + (1/2)(1/2) = 1/4 + 1/4 = 1/2`. Every entry is the same calculation, so `P² = (1/2)[[1, 1], [1, 1]] = P`.

The plane example, `q₁ = (1, 1, 1)/√3` and `q₂ = (−1, 0, 1)/√2`.

1. `q₁q₁ᵀ`: every entry is `(1/√3)(1/√3) = 1/3`. So `q₁q₁ᵀ = (1/3)[[1,1,1],[1,1,1],[1,1,1]]`.
2. `q₂q₂ᵀ`: entry `(i, j)` is component `i` times component `j` of `(−1, 0, 1)`, divided by 2. Row 1: `(−1)(−1), (−1)(0), (−1)(1)` gives `1, 0, −1`. Row 2: all zeros, because the second component is 0. Row 3: `(1)(−1), (1)(0), (1)(1)` gives `−1, 0, 1`. So `q₂q₂ᵀ = (1/2)[[1,0,−1],[0,0,0],[−1,0,1]]`.
3. Add entry by entry. (1,1): `1/3 + 1/2 = 2/6 + 3/6 = 5/6`. (1,2): `1/3 + 0 = 1/3`. (1,3): `1/3 − 1/2 = −1/6`. (2,1): `1/3`. (2,2): `1/3`. (2,3): `1/3`. (3,1): `−1/6`. (3,2): `1/3`. (3,3): `5/6`.
4. `P = [[5/6, 1/3, −1/6], [1/3, 1/3, 1/3], [−1/6, 1/3, 5/6]]`.
5. `Py` for `y = (1, 2, 2)`. Row 1: `5/6·1 + 1/3·2 − 1/6·2 = 5/6 + 4/6 − 2/6 = 7/6`. Row 2: `1/3 + 2/3 + 2/3 = 5/3`. Row 3: `−1/6 + 4/6 + 10/6 = 13/6`. So `Py = (7/6, 5/3, 13/6)`, the same `p` as before.

Check by a different route: the **trace** (the sum of the diagonal entries, lesson 026) of `P` is `5/6 + 1/3 + 5/6 = 5/6 + 2/6 + 5/6 = 12/6 = 2`, which is the dimension of the plane. The reason: the diagonal entry `(i, i)` of `q qᵀ` is (component `i` of `q`)², so the trace of each `q qᵀ` is the sum of the squares of the three components of `q`, which is `‖q‖² = 1`, and there are two such terms (`q = q₁` and `q = q₂`; the subscripts 1 and 2 here name the two basis vectors, not components).

**In Python, line by line.** Plain Python with exact fractions. The trick of Idea 4 avoids square roots: for a unit vector `q = a/‖a‖`, `qqᵀ = aaᵀ/(a·a)`.

<!-- run:027-06 -->
```python
from fractions import Fraction as F

def outer(u, v):
    return [[ui * vj for vj in v] for ui in u]

def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]

def matvec(A, x):
    return [sum(A[i][j] * x[j] for j in range(len(x))) for i in range(len(A))]

def transpose(A):
    return [list(row) for row in zip(*A)]

def scale(c, A):
    return [[c * entry for entry in row] for row in A]

def add(A, B):
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]

def show(name, A):
    print(name)
    for row in A:
        print("   ", "  ".join(f"{str(entry):>5}" for entry in row))

# q q^T for a unit vector q = a/||a|| equals a a^T / (a.a): no square root is needed.
a1 = [1, 1, 1]
a2 = [-1, 0, 1]
P1 = scale(F(1, 3), outer(a1, a1))     # q1 q1^T, because a1.a1 = 3
P2 = scale(F(1, 2), outer(a2, a2))     # q2 q2^T, because a2.a2 = 2
P = add(P1, P2)
show("q1 q1^T =", P1)
show("q2 q2^T =", P2)
show("P = q1 q1^T + q2 q2^T =", P)
print("P equals its transpose:", P == transpose(P))
print("P times P equals P:", matmul(P, P) == P)
print("trace of P:", P[0][0] + P[1][1] + P[2][2])
print("P y for y = (1, 2, 2):", [str(value) for value in matvec(P, [1, 2, 2])])
print("P p for p = (7/6, 5/3, 13/6):", [str(value) for value in matvec(P, [F(7, 6), F(5, 3), F(13, 6)])])
print("P e for e = (-1/6, 1/3, -1/6):", [str(value) for value in matvec(P, [F(-1, 6), F(1, 3), F(-1, 6)])])
```
<!-- out:027-06 -->
```text
q1 q1^T =
      1/3    1/3    1/3
      1/3    1/3    1/3
      1/3    1/3    1/3
q2 q2^T =
      1/2      0   -1/2
        0      0      0
     -1/2      0    1/2
P = q1 q1^T + q2 q2^T =
      5/6    1/3   -1/6
      1/3    1/3    1/3
     -1/6    1/3    5/6
P equals its transpose: True
P times P equals P: True
trace of P: 2
P y for y = (1, 2, 2): ['7/6', '5/3', '13/6']
P p for p = (7/6, 5/3, 13/6): ['7/6', '5/3', '13/6']
P e for e = (-1/6, 1/3, -1/6): ['0', '0', '0']
```

- `outer(u, v)` returns a list of rows. Row `i` is `[u[i] * v[0], u[i] * v[1], ...]`. Say it: "the matrix whose i-j entry is u at i times v at j".
- `matmul(A, B)` is the matrix product of lesson 023 written as a triple loop: entry `(i, j)` is the sum over `k` of `A[i][k] * B[k][j]`.
- `matvec(A, x)` is a matrix times a vector. `transpose(A)` uses `zip(*A)`, which regroups the rows of `A` into its columns.
- `P1 = scale(F(1, 3), outer(a1, a1))` holds `q₁q₁ᵀ` exactly; the division by `a₁·a₁ = 3` is the `F(1, 3)`. `P2` holds `q₂q₂ᵀ` with the division by 2.
- `P = add(P1, P2)` holds the projection matrix. The three printed tables match hand steps 1 to 4.
- `P == transpose(P)` compares two lists of lists entry by entry; it prints `True` (symmetric). `matmul(P, P) == P` prints `True` (idempotent). These comparisons are exact because the entries are `Fraction` values.
- The last three lines apply `P` to three vectors. `P y` is the projection. `P p` is `p` again: a vector already in the plane is not moved. `P e` is the zero vector: the residual is removed entirely.

#### Idea 2: P is symmetric and idempotent

**Say it aloud.** Read `Pᵀ = P` as "P transpose equals P: P is symmetric". Read `P² = P` as "P squared equals P". The word for the second property is **idempotent**, said "eye-dem-POH-tent" (some speakers say "eye-DEM-puh-tent"); it means "applying it twice is the same as applying it once". By meaning: "a vector that has been projected is already in the subspace, so projecting it again does nothing".

**By hand, every step.** What is to be shown: `Pᵀ = P` and `P² = P`. What may be assumed: `P = QQᵀ` and `QᵀQ = I_r`.

1. `Pᵀ = (QQᵀ)ᵀ`. (Definition of `P`.)
2. `= (Qᵀ)ᵀQᵀ`. (The transpose of a product is the product of the transposes in the opposite order, lesson 023.)
3. `= QQᵀ = P`. (Transposing twice returns the matrix.) No hypothesis about orthonormality was needed for symmetry.
4. `P² = (QQᵀ)(QQᵀ)`. (Definition.)
5. `= Q(QᵀQ)Qᵀ`. (Matrix multiplication is associative: regroup the middle two factors.)
6. `= Q I_r Qᵀ`. (Hypothesis `QᵀQ = I_r`. This is where orthonormal columns are used.)
7. `= QQᵀ = P`. (Multiplying by the identity changes nothing.)

Notice which product appeared in the middle at step 5: it was `QᵀQ`, the small one, and it is the identity. The big one, `QQᵀ`, never needed to be the identity.

#### Idea 3: QᵀQ is the identity; QQᵀ usually is not

**Say it aloud.** "Q transpose Q is the r-by-r identity. Q Q transpose is an m-by-m projection. When r is less than m they are different matrices of different sizes." Do not say "Q is orthogonal, so Q transpose is its inverse" for a tall `Q`. `Qᵀ` undoes `Q` on one side only: `QᵀQ = I`. It is a **left inverse**.

**How to think about it.** Ask what each product does to a vector.

1. `QᵀQ` acts on coefficient vectors in `ℝʳ`. `Q` turns `r` coefficients into a vector of the subspace; `Qᵀ` reads the coefficients back. Nothing is lost on the way, so the round trip is the identity.
2. `QQᵀ` acts on vectors in `ℝᵐ`. `Qᵀ` keeps only the `r` coefficients along the basis and forgets the rest; `Q` rebuilds a vector from them. What was forgotten (the residual) cannot come back. The round trip is the identity only on the subspace.
3. *Could `QQᵀ` ever be the identity?* Yes, exactly when `r = m`: then the subspace is all of `ℝᵐ`, nothing is forgotten, and `Q` is a square matrix with `QᵀQ = QQᵀ = I`. Lesson 028 calls such a square matrix **orthogonal**.
4. *A rank argument.* `QQᵀ` has rank at most `r` (every output is a combination of the `r` columns of `Q`). The identity `I_m` has rank `m`. If `r < m` they cannot be equal.

**Picture.** Look at the three grids from left to right. The left grid is `Q` for the plane example: 3 rows, 2 columns. The middle grid is `QᵀQ`: 2-by-2, with ones on the diagonal and zeros elsewhere. The right grid is `QQᵀ`: 3-by-3, with the entries `5/6, 1/3, −1/6` computed above. Every cell shows its number as text; the colour repeats the number (purple for positive, orange for negative, white near zero) and carries no extra information. Conclude: the same `Q` gives two different products, and only the small one is the identity.

![Three grids: the 3-by-2 matrix Q, the 2-by-2 identity Q transpose Q, and the 3-by-3 projection matrix Q Q transpose with entries 5/6, 1/3 and −1/6](../../figures/027_projection_matrix_shapes.png)

**In Python, line by line.** NumPy this time, with the line example, and two mistakes run on purpose.

<!-- run:027-07 -->
```python
import numpy as np

q = np.array([[1.0], [1.0]]) / np.sqrt(2.0)     # one column: shape (2, 1)
print("Q.shape =", q.shape)
print("Q.T @ Q =", q.T @ q, " shape", (q.T @ q).shape)
print("Q @ Q.T =")
print(q @ q.T)
print("shape", (q @ q.T).shape)

y = np.array([3.0, 1.0])
print("correct:   Q @ Q.T @ y =", q @ q.T @ y)

a = np.array([[1.0], [1.0]])                    # the same direction, NOT normalized
wrong = a @ a.T
print("mistake:   a @ a.T @ y =", wrong @ y)
print("mistake:   (a a^T)(a a^T) == a a^T ?", np.allclose(wrong @ wrong, wrong))
print("repair:    a a^T / (a.a) @ y =", wrong / (a.T @ a) @ y)
```
<!-- out:027-07 -->
```text
Q.shape = (2, 1)
Q.T @ Q = [[1.]]  shape (1, 1)
Q @ Q.T =
[[0.5 0.5]
 [0.5 0.5]]
shape (2, 2)
correct:   Q @ Q.T @ y = [2. 2.]
mistake:   a @ a.T @ y = [4. 4.]
mistake:   (a a^T)(a a^T) == a a^T ? False
repair:    a a^T / (a.a) @ y = [2. 2.]
```

- `q = np.array([[1.0], [1.0]]) / np.sqrt(2.0)` makes a 2-by-1 array: two rows, one column. The inner brackets matter. `np.array([1.0, 1.0])` would have shape `(2,)`, a plain vector with no row or column orientation, and then `q.T` would do nothing.
- `q.T @ q` is 1-by-2 times 2-by-1: a 1-by-1 array holding 1. `q @ q.T` is 2-by-1 times 1-by-2: a 2-by-2 array with every entry 0.5.
- `q @ q.T @ y` gives `[2. 2.]`, the projection of `(3, 1)`.
- `a` is the same direction without the division by `√2`. `wrong = a @ a.T` is the matrix of all ones. `wrong @ y` gives `[4. 4.]`, twice the correct answer, and `wrong @ wrong` is not `wrong`.
- The repair divides by `a.T @ a`, the 1-by-1 array holding `a·a = 2`. NumPy stretches that single number over all four entries (broadcasting, met in lesson 021's layer). The result is `[2. 2.]` again.

**Common mistake.** Two mistakes, both shown in the output above.

1. *Building `P` from a vector that is not unit length.* `a aᵀ` with `a = (1, 1)` sends `(3, 1)` to `(4, 4)`. The symptom: `P @ P` differs from `P`, because `(aaᵀ)(aaᵀ) = a(aᵀa)aᵀ = 2aaᵀ`. The test `np.allclose(P @ P, P)` catches it. The repair: divide by `a·a`, or normalize `a` first.
2. *Cancelling `QQᵀ` as if it were `QᵀQ`.* Someone simplifies `QQᵀy` to `y` "because Q is orthonormal". For the line example that claims the projection of `(3, 1)` is `(3, 1)`, when it is `(2, 2)`. The symptom is in the shapes: `QᵀQ` is 1-by-1 and `QQᵀ` is 2-by-2. The repair: write the shape of every product, and cancel only `QᵀQ`.

**Why a researcher cares.** The matrix `P = QQᵀ` is the standard tool for removing or isolating a direction in a model's activations: `Px` keeps the part of `x` inside a subspace, and `(I − P)x` deletes it. Chapter 17 checks the three properties of this section on GPT-2 weights and prints `P^2 = P: 2.2e-16;  P symmetric: 0.0e+00;  trace(P) = 64.0 = dimension of the subspace` ([17.7](../../../tutorial/17_linear_algebra_deeper.md#177-projections-and-subspaces-what-a-head-reads-and-writes); `code/11_linear_algebra_lora.py`, lines 265 to 267). The trace check there is the same as the trace check you did by hand: 64 unit vectors, each contributing 1. A matrix `AAᵀ` built from a basis that is not orthonormal does not fail all three checks. It is always symmetric (Idea 2 proved symmetry without using orthonormality), and its trace is `‖a₁‖² + ... + ‖a_r‖²`, which equals `r` whenever the columns have unit length. Example: the unit columns `(1, 0)` and `(1, 1)/√2` are not orthogonal; `AAᵀ = [[3/2, 1/2], [1/2, 1/2]]` is symmetric with trace `2 = r`, and `(AAᵀ)² = [[5/2, 1], [1, 1/2]]`, which is not `AAᵀ`. The check that catches a basis that is not orthonormal is idempotence, `P² = P`. (For independent columns, `AAᵀ` is idempotent only when `AᵀA = I`: multiply `AAᵀAAᵀ = AAᵀ` by `Aᵀ` on the left and by `A` on the right to get `(AᵀA)³ = (AᵀA)²`, then multiply both sides by the inverse of `(AᵀA)²`, which exists because `AᵀA` is invertible for independent columns, as Idea 4 of the least-squares part below proves.) No error is raised either way, and every conclusion drawn from "the component of the activation in this subspace" is then wrong. Run all three checks whenever you build a projection, and do not accept the trace check alone.

## Least squares asks for the closest reachable output

Given an m-by-n design matrix A and observed vector y∈ℝᵐ, **least squares** minimizes `L(θ)=‖Aθ−y‖²` over θ∈ℝⁿ. The outputs Aθ lie in col(A), so the best fitted output is precisely the projection of y onto that column space.

Let residual r=y−Aθ. Projection requires r orthogonal to every column of A, equivalently `Aᵀr=0`. Rearranging gives the **normal equations**:

```text
AᵀA θ = Aᵀy.
```

They are necessary and sufficient for a least-squares minimizer, since the orthogonality argument compares it with every reachable output. “Normal” here refers to perpendicularity, not a normal probability distribution.

If A has independent columns, AᵀA is invertible. For nonzero v, `vᵀAᵀAv=‖Av‖²>0`; if AᵀA had a nonzero null vector this value would be zero, a contradiction. The unique minimizer is then formally `(AᵀA)⁻¹Aᵀy`. To compute it, solve a system rather than explicitly constructing an inverse. With dependent columns, parameter minimizers can differ by nullspace vectors, but their projected output Aθ remains unique.

### Step by step: least squares and the normal equations

This part moves from "project a vector onto a subspace" to "choose parameters". The geometry is the same. What is new is a matrix `A` between the parameters and the outputs, and a second question: is the parameter vector unique?

#### Idea 1: the objective, the objects and their shapes

**Say it aloud.** Read `L(θ) = ‖Aθ − y‖²` as "L of theta equals the squared norm of A theta minus y". By meaning: "the loss for a parameter vector theta is the sum of the squared differences between what the model outputs and what was observed". Read "minimize over `θ ∈ ℝⁿ`" as "search all parameter vectors with n components". The Greek letter `θ` is said "THAY-ta" (or "THEE-ta").

**How to think about it.**

1. *What kind of object is each symbol?* `A` is a matrix with `m` rows and `n` columns, called the **design matrix**: one row per observation, one column per parameter. `θ` is a vector with `n` components, the **parameters**. `Aθ` is a vector with `m` components, the **fitted output** (also called the fitted values, the predictions). `y` is a vector with `m` components, the **observed targets**. `Aθ − y` is a vector with `m` components. `L(θ)` is one nonnegative number.
2. *What is fixed and what varies?* `A` and `y` are data: fixed. `θ` varies. `L` is a function of `θ` only.
3. *Where can `Aθ` be?* `Aθ` is the combination of the columns of `A` with weights `θ₁, ..., θ_n` (lesson 023). As `θ` runs over all of `ℝⁿ`, `Aθ` runs over exactly the column space `col(A)` (lesson 025). So "minimize `‖Aθ − y‖²` over `θ`" is "find the point of `col(A)` closest to `y`", followed by "find a `θ` that produces that point".
4. *Two spaces.* Keep them apart. Parameter space `ℝⁿ` holds `θ`. Output space `ℝᵐ` holds `y`, `Aθ` and the residual. The column space is a subspace of output space.
5. *What does the previous section give for free?* `col(A)` is a subspace of `ℝᵐ`, so by Idea 6 of the first step-by-step part there is exactly one closest point `p` in it. The best *fitted output* is always unique. Whether the *parameters* are unique is a separate question (Idea 5 below).
6. *What is it not saying?* Least squares does not say the model is right, or that the residual is small. It says: among the outputs this model can produce, this one is nearest to `y` in Euclidean distance.

A note on signs. The lesson writes the loss with `Aθ − y` and the residual as `r = y − Aθ`. They are negatives of each other, and `‖−v‖ = ‖v‖`, so the loss is `‖r‖²` either way. Fix one convention for the residual and keep it: in this lesson `r = y − Aθ`, "observed minus fitted".

#### Idea 2: deriving the normal equations

**Say it aloud.** Read `Aᵀr = 0` as "A transpose r equals the zero vector". By meaning: "the residual is orthogonal to every column of A". Read `AᵀAθ = Aᵀy` as "A transpose A theta equals A transpose y". By meaning: "theta is chosen so that the leftover has zero dot product with each column of the design matrix". These are the **normal equations**. "Normal" is an old word for "perpendicular". It has nothing to do with the normal (bell-shaped) probability distribution.

**How to think about it.** Why does `Aᵀr = 0` say "orthogonal to every column"? Row `j` of `Aᵀ` is column `j` of `A` (definition of the transpose). A matrix times a vector takes the dot product of each row with the vector. So component `j` of `Aᵀr` is `a_j·r`, where `a_j` is column `j` of `A`. The vector equation `Aᵀr = 0` is `n` scalar equations, one per column: `a₁·r = 0, ..., a_n·r = 0`.

**By hand, every step.** What is to be shown: if `Aθ` is the projection of `y` onto `col(A)`, then `AᵀAθ = Aᵀy`.

1. The projection `p = Aθ` has residual `r = y − Aθ` orthogonal to every vector of `col(A)`. (Idea 5 of the first part.)
2. Each column `a_j` of `A` is in `col(A)`. (A column is the combination with weight 1 on itself and 0 on the others.)
3. So `a_j·r = 0` for `j = 1, ..., n`. (Steps 1 and 2.)
4. Stack the `n` equations: `Aᵀr = 0`. (Component `j` of `Aᵀr` is `a_j·r`.)
5. Substitute `r = y − Aθ`: `Aᵀ(y − Aθ) = 0`. (Definition of `r`.)
6. Distribute: `Aᵀy − AᵀAθ = 0`. (Matrix multiplication distributes over subtraction.)
7. Add `AᵀAθ` to both sides: `AᵀAθ = Aᵀy`.

Shapes: `AᵀA` is `n`-by-`n` (`n`-by-`m` times `m`-by-`n`). `Aᵀy` has `n` components. So the normal equations are `n` equations in `n` unknowns, however many observations `m` there are. Entry `(i, j)` of `AᵀA` is `a_i·a_j`: the table of dot products among the columns, called the **Gram matrix** of the columns. Component `i` of `Aᵀy` is `a_i·y`.

The smallest example: one column. Take `A` with the single column `a = (1, 1)` and `y = (3, 1)`. There is one parameter `θ`.

1. `AᵀA = a·a = 1·1 + 1·1 = 2`. (A 1-by-1 matrix.)
2. `Aᵀy = a·y = 1·3 + 1·1 = 4`.
3. Normal equation: `2θ = 4`.
4. Divide both sides by the nonzero number 2: `θ = 2`.
5. Fitted output: `Aθ = 2·(1, 1) = (2, 2)`. Residual: `r = (3, 1) − (2, 2) = (1, −1)`. Check: `a·r = 1 − 1 = 0`.

This is the line example again. With one column the normal equation is `(a·a)θ = a·y`, so `θ = (a·y)/(a·a)`: the projection coefficient of lesson 022. Least squares with one column *is* projection onto a line.

#### Idea 3: the normal equations are necessary and sufficient

**Say it aloud.** "Theta minimizes the loss if and only if theta satisfies the normal equations." "Necessary" means: every minimizer satisfies them. "Sufficient" means: everything that satisfies them is a minimizer.

**By hand, every step.** Sufficient. Assume `θ` satisfies `Aᵀr = 0` with `r = y − Aθ`. Let `θ'` be any other parameter vector. To be shown: `L(θ') ≥ L(θ)`.

1. `y − Aθ' = (y − Aθ) + (Aθ − Aθ')`. (Subtract and add `Aθ`.)
2. `= r + A(θ − θ')`. (Definition of `r`; factor `A` out.)
3. `A(θ − θ')` is in `col(A)`. (It is `A` times a vector.)
4. `r·(A(θ − θ')) = (Aᵀr)·(θ − θ') = 0·(θ − θ') = 0`. (For any vectors, `r·(Av) = (Aᵀr)·v`. Left side: a dot product is a row times a column, so `r·(Av) = rᵀ(Av) = rᵀAv`. Right side: `(Aᵀr)·v = (Aᵀr)ᵀv`; the transpose of a product is the product of the transposes in the opposite order, so `(Aᵀr)ᵀ = rᵀ(Aᵀ)ᵀ`; transposing twice returns the matrix, so `(Aᵀ)ᵀ = A`, and the right side is `rᵀAv` too. Then the assumption `Aᵀr = 0`.)
5. `L(θ') = ‖r + A(θ − θ')‖² = ‖r‖² + ‖A(θ − θ')‖²`. (Pythagorean identity, allowed by step 4.)
6. `‖A(θ − θ')‖² ≥ 0`, so `L(θ') ≥ ‖r‖² = L(θ)`.

Necessary. Assume `θ` is a minimizer. To be shown: `Aᵀr = 0`.

1. The closest point of `col(A)` to `y` exists and is unique; call it `p`. (First part, Idea 6.)
2. A minimizer makes `‖Aθ − y‖` as small as it can be among points of `col(A)`, so `Aθ = p`. (Uniqueness of the closest point.)
3. The residual of the projection is orthogonal to `col(A)`, so `Aᵀ(y − p) = 0`, that is `Aᵀr = 0`. (First part, Idea 5.)

Step 5 of the sufficient direction is a formula worth keeping: `L(θ') = L(θ) + ‖A(θ' − θ)‖²`. The extra loss of any candidate is the squared length of the change it makes to the fitted output.

**In Python, line by line.** Plain Python, exact fractions. The matrix is the 3-by-2 design matrix of the next section and `θ = (7/6, 1/2)` is its solution; here it is used only to test the formula of step 5 on five candidates.

<!-- run:027-08 -->
```python
from fractions import Fraction as F

A = [[1, 0], [1, 1], [1, 2]]
y = [1, 2, 2]
theta = [F(7, 6), F(1, 2)]          # satisfies the normal equations (checked in the next section)

def matvec(A, x):
    return [sum(A[i][j] * x[j] for j in range(len(x))) for i in range(len(A))]

def squared_norm(v):
    return sum(value * value for value in v)

r = [yi - fi for yi, fi in zip(y, matvec(A, theta))]
print("residual at theta:", [str(value) for value in r], " squared norm:", squared_norm(r))
print("candidate          L(candidate)   ||r||^2 + ||A(candidate - theta)||^2")
for candidate in [[F(7, 6), F(1, 2)], [F(1), F(1, 2)], [F(1), F(1)], [F(0), F(1)], [F(2), F(0)]]:
    loss = squared_norm([fi - yi for fi, yi in zip(matvec(A, candidate), y)])
    step = [c - t for c, t in zip(candidate, theta)]
    split = squared_norm(r) + squared_norm(matvec(A, step))
    name = "(" + ", ".join(str(value) for value in candidate) + ")"
    print(f"{name:<18} {str(loss):<14} {split}")
```
<!-- out:027-08 -->
```text
residual at theta: ['-1/6', '1/3', '-1/6']  squared norm: 1/6
candidate          L(candidate)   ||r||^2 + ||A(candidate - theta)||^2
(7/6, 1/2)         1/6            1/6
(1, 1/2)           1/4            1/4
(1, 1)             1              1
(0, 1)             2              2
(2, 0)             1              1
```

- `matvec(A, x)` is a matrix times a vector, written as a double loop. `squared_norm(v)` is the sum of squares.
- `r` is the residual at `θ`. Its squared norm prints as `1/6`.
- In the loop, `loss` is `L(candidate)` computed directly from the definition: the squared norm of `A·candidate − y`.
- `step` is `candidate − θ`. `split` is `‖r‖² + ‖A·step‖²`, the right side of step 5.
- The format code `:<18` pads to 18 characters, aligned left.
- Read the two right-hand columns: equal in every row. The first row is `θ` itself, with the smallest value `1/6`. Every other candidate is larger, by exactly the squared length of the change in fitted output.

#### Idea 4: independent columns give one solution

**Say it aloud.** Read `vᵀAᵀAv = ‖Av‖²` as "v transpose, A transpose, A, v equals the squared norm of A v". By meaning: "the Gram matrix measures the squared length of the output that v produces". Read `θ = (AᵀA)⁻¹Aᵀy` as "theta equals the inverse of A transpose A, times A transpose y". Say "formally" with it: the formula names the answer; it is not the recommended way to compute it.

**By hand, every step.** What is to be shown: if the columns of `A` are independent, then `AᵀA` is invertible. What may be assumed: `Av = 0` only for `v = 0` (that is the definition of independent columns, lesson 025).

1. For any vector `v` in `ℝⁿ`: `vᵀ(AᵀA)v = (vᵀAᵀ)(Av)`. (Associativity: regroup.)
2. `vᵀAᵀ = (Av)ᵀ`. (Transpose of a product, in reverse order.)
3. So `vᵀAᵀAv = (Av)ᵀ(Av) = (Av)·(Av) = ‖Av‖²`. (A row times a column is a dot product; definition of the squared norm.)
4. Suppose `AᵀAv = 0` for some `v`. Multiply on the left by `vᵀ`: `vᵀAᵀAv = vᵀ0 = 0`.
5. By step 3, `‖Av‖² = 0`, so `Av = 0`. (The norm is zero only for the zero vector.)
6. By the assumption of independent columns, `v = 0`. (This is where independence is used.)
7. So the only solution of `AᵀAv = 0` is `v = 0`: the square matrix `AᵀA` has a trivial nullspace, and a square matrix with a trivial nullspace is invertible (lessons 024 and 025).
8. Then `AᵀAθ = Aᵀy` has exactly one solution, and it can be written `θ = (AᵀA)⁻¹Aᵀy`.

Smallest check: the one-column example. `AᵀA = 2`, a nonzero 1-by-1 matrix, invertible, `θ = (1/2)·4 = 2`.

**How to think about it.** Why "solve a system rather than construct an inverse"? Solving `Gθ = b` by elimination (lesson 024) is one pass. Computing `G⁻¹` first amounts to solving `n` systems, one for each column of the identity, and then one more multiplication. The inverse costs more arithmetic and adds more rounding error, and its entries are not needed. In NumPy the difference is `np.linalg.solve(G, b)` against `np.linalg.inv(G) @ b`. Use the first.

#### Idea 5: dependent columns give many parameter vectors and one fitted output

**Say it aloud.** "With dependent columns the minimizer is not unique. Two minimizers differ by a vector in the nullspace of A. Their fitted outputs are equal."

**How to think about it.** Recall the nullspace from lesson 025: all `v` with `Av = 0`. If `θ` is a minimizer and `v` is in the nullspace, then `A(θ + v) = Aθ + Av = Aθ`. The fitted output is unchanged, so the loss is unchanged, so `θ + v` is a minimizer too. In the other direction, two minimizers `θ` and `θ'` both produce the unique projection `p`, so `A(θ − θ') = p − p = 0`: their difference is in the nullspace. Dependent columns mean the nullspace contains nonzero vectors, so there are infinitely many minimizers.

**By hand, every step.** Take `A = [[1, 1], [1, 1]]` (two equal columns) and `y = (3, 1)`.

1. `AᵀA`: every entry is `(1, 1)·(1, 1) = 2`. So `AᵀA = [[2, 2], [2, 2]]`.
2. `Aᵀy`: each component is `(1, 1)·(3, 1) = 4`. So `Aᵀy = (4, 4)`.
3. The normal equations are `2θ₁ + 2θ₂ = 4` and `2θ₁ + 2θ₂ = 4`: the same equation twice.
4. Divide by 2: `θ₁ + θ₂ = 2`. One equation, two unknowns. `θ₂` is a free variable (lesson 024): `θ = (2 − t, t)` for any real `t`.
5. Fitted output for any such `θ`: `Aθ = (θ₁ + θ₂, θ₁ + θ₂) = (2, 2)`. It does not depend on `t`.
6. Residual: `(3, 1) − (2, 2) = (1, −1)`, squared error 2, for every minimizer.
7. The nullspace of `A` is all multiples of `(1, −1)`; indeed `(2 − t, t) = (2, 0) + t(−1, 1)`.
8. Which minimizer is shortest? `‖θ‖² = (2 − t)² + t² = 2t² − 4t + 4 = 2(t − 1)² + 2`, smallest at `t = 1`: `θ = (1, 1)` with squared norm 2. Lesson 028 names the rule that picks this one (the pseudoinverse).

**In Python, line by line.** NumPy. The snippet first runs the mistake of inverting a singular Gram matrix, catching the error so that the program still exits normally.

<!-- run:027-09 -->
```python
import numpy as np

A = np.array([[1.0, 1.0], [1.0, 1.0]])     # two equal columns: dependent
y = np.array([3.0, 1.0])
G = A.T @ A
b = A.T @ y
print("A^T A =", G.tolist(), " A^T y =", b.tolist())

for name, action in [("np.linalg.inv(A^T A)", lambda: np.linalg.inv(G)),
                     ("np.linalg.solve(A^T A, A^T y)", lambda: np.linalg.solve(G, b))]:
    try:
        action()
        print(name, "-> no error")
    except np.linalg.LinAlgError as e:
        print(name, "->", type(e).__name__ + ":", e)

for theta in [np.array([2.0, 0.0]), np.array([0.0, 2.0]), np.array([1.0, 1.0]), np.array([5.0, -3.0])]:
    fitted = A @ theta
    r = y - fitted
    print(f"theta = {theta.tolist()}: fitted = {fitted.tolist()}, residual = {r.tolist()}, "
          f"SSE = {float(r @ r)}, A^T r = {(A.T @ r).tolist()}, theta.theta = {float(theta @ theta)}")

theta, residual_sums, rank, singular_values = np.linalg.lstsq(A, y)
print("np.linalg.lstsq picks theta =", np.round(theta, 12).tolist(), " and reports rank", int(rank))
print("returned residual_sums =", residual_sums.tolist())
r = y - A @ theta
print("SSE computed from the residual =", round(float(r @ r), 12))
```
<!-- out:027-09 -->
```text
A^T A = [[2.0, 2.0], [2.0, 2.0]]  A^T y = [4.0, 4.0]
np.linalg.inv(A^T A) -> LinAlgError: Singular matrix
np.linalg.solve(A^T A, A^T y) -> LinAlgError: Singular matrix
theta = [2.0, 0.0]: fitted = [2.0, 2.0], residual = [1.0, -1.0], SSE = 2.0, A^T r = [0.0, 0.0], theta.theta = 4.0
theta = [0.0, 2.0]: fitted = [2.0, 2.0], residual = [1.0, -1.0], SSE = 2.0, A^T r = [0.0, 0.0], theta.theta = 4.0
theta = [1.0, 1.0]: fitted = [2.0, 2.0], residual = [1.0, -1.0], SSE = 2.0, A^T r = [0.0, 0.0], theta.theta = 2.0
theta = [5.0, -3.0]: fitted = [2.0, 2.0], residual = [1.0, -1.0], SSE = 2.0, A^T r = [0.0, 0.0], theta.theta = 34.0
np.linalg.lstsq picks theta = [1.0, 1.0]  and reports rank 1
returned residual_sums = []
SSE computed from the residual = 2.0
```

- `G = A.T @ A` and `b = A.T @ y` hold the Gram matrix `[[2, 2], [2, 2]]` and the right side `[4, 4]`.
- The printed label `SSE` stands for **sum of squared errors**: the sum of the squared components of the residual, `r·r = ‖r‖²`, which is the loss `L(θ)`. The code computes it as `float(r @ r)`. The next section uses the same abbreviation.
- The `for name, action in [...]` loop holds two small functions written with `lambda`. A `lambda: expression` is a function with no name that returns the expression when called. `action()` calls it inside `try`.
- Both `np.linalg.inv(G)` and `np.linalg.solve(G, b)` raise `LinAlgError` with the message `Singular matrix`. `type(e).__name__` is the name of the error's type.
- The second loop tries four parameter vectors with `θ₁ + θ₂ = 2`. Each line shows the same fitted output `[2.0, 2.0]`, the same residual `[1.0, -1.0]`, the same `SSE = 2.0`, and `A^T r = [0.0, 0.0]`: all four satisfy the normal equations. Only the last number differs: the squared length of `θ` is 4, 4, 2 and 34.
- `np.linalg.lstsq(A, y)` returns four things: the solution, an array for sums of squared residuals, the numerical rank of `A`, and the singular values of `A` (lesson 028). The residual-sums array contains the SSE only when the reported rank equals the number of columns and there are more rows than columns. Otherwise it is empty. Here `A` is 2-by-2 with rank 1, so `residual_sums` prints `[]`. That means the array supplies no SSE; it does not mean the SSE is zero. Compute `r = y - A @ theta` and `r @ r` directly: the SSE prints as `2.0`. The returned `theta`, rounded to twelve decimals, is `[1.0, 1.0]`, the shortest minimizer to rounding. See NumPy's [`lstsq` return conditions](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html).

**Common mistake.** Three related ones.

1. *Inverting `AᵀA` without asking whether the columns are independent.* The output above shows the result: `LinAlgError: Singular matrix`. That error is the good case. With floats, columns that are *nearly* dependent often give no error and a huge, meaningless `θ`; the QR section returns to this. How to notice: compute the rank (`np.linalg.matrix_rank(A)`) and compare it with the number of columns. The repair: remove redundant columns, or use `np.linalg.lstsq`, and say which minimizer was chosen.
2. *"The residual must be zero at the optimum."* It is zero only when `y` is in `col(A)`. In the example the best residual is `(1, −1)`, not zero. What is zero at the optimum is `Aᵀr`.
3. *Reading meaning into non-unique parameters.* Above, `(2, 0)`, `(0, 2)` and `(5, −3)` fit equally well. A claim such as "the first feature matters and the second does not" (from `(2, 0)`) is not supported by the data; the data determine only `θ₁ + θ₂`.

**Why a researcher cares.** A **linear probe** asks whether a property of the input can be read from a model's internal activations by a linear map. Put one activation vector per row of `A`, the property per row in `y`, and fit `θ`. With a squared-error objective this is exactly least squares. Chapter 20 of the main tutorial uses the classification version: [20.7 Tool 5: probing](../../../tutorial/20_inside_a_trained_transformer.md#207-tool-5-probing) fits a logistic-regression probe (`linear_probe` in `code/13_interpretability.py`, line 215), which keeps the linear map and changes the loss. The geometry of this section carries over in two ways. First, a fit can only use what is in the column space of the activations: a probe reports what is linearly present, and chapter 20 warns that "a strong probe can find structure the model never uses". Second, for an **unregularized least-squares** probe, exactly dependent columns give non-unique weights (Idea 5). Nearly dependent but independent columns give unique weights that can be sensitive to changes in the data. For example, `A = [[1, 1], [0, ε]]` has determinant `ε`; its columns are independent for every nonzero `ε`, however small. The cited logistic probe has a different objective: its `closure` adds the penalty `λ‖w‖²`, with `λ = l2 = 0.01` by default. A penalty is an extra loss term that discourages large weights. If `Av = 0`, replacing `w` by `w + tv` leaves the linear outputs unchanged, but changes this penalty by `λ(2t w·v + t²‖v‖²)` (expand the square). For nonzero `v` and positive `λ`, the coefficient of `t²` is positive, so the objective is not constant along that direction. Check the data's rank, sensitivity and the actual fitting objective before interpreting a probe's weights.

## Fit a line from three observations

For inputs x=0,1,2 and targets y=1,2,2, fit `ŷ=α+βx`. The design matrix includes a column of ones for the intercept:

```text
A = [1 0]     AᵀA = [3 3]     Aᵀy = [5]
    [1 1]           [3 5]            [6]
    [1 2].
```

The normal equations are `3α+3β=5`, `3α+5β=6`. Subtract to get β=1/2, then α=7/6. Fitted values are 7/6,5/3,13/6, and residuals y−ŷ are −1/6,1/3,−1/6. Their sum is zero, and their weighted sum with inputs 0,1,2 is zero. These are exactly the two column-orthogonality equations.

The squared residual sum is `1/36+1/9+1/36=1/6`; mean squared error is 1/18. Opposite signed residuals cancel in their sum, but not in the sum of their squares. The finite three-row fit describes these observations and the chosen objective, not a population relationship or a causal law.

If the intercept column is absent, residuals need not sum to zero. The condition is always orthogonality to the columns actually present, not an unconditional rule about residuals.

### Step by step: the three-observation line fit, every number

This part computes the worked example with no step skipped: how the design matrix is built, each entry of `AᵀA` and `Aᵀy`, the elimination, the fitted values, the residuals, the two orthogonality checks, and the two error summaries. Then it shows the same fit as a picture in two different spaces.

#### Idea 1: from "fit a line" to a design matrix

**Say it aloud.** Read `ŷ = α + βx` as "y-hat equals alpha plus beta x". The hat marks a fitted (predicted) value, to keep it apart from the observed `y`. By meaning: "the predicted target is an intercept alpha plus a slope beta times the input". `α` is "AL-fa" and `β` is "BAY-ta" (or "BEE-ta").

**How to think about it.**

1. *What are the unknowns?* `α` and `β`. Not `x`. The inputs `x = 0, 1, 2` are known numbers. This is the step that most often confuses a first reading: in "fit a line", the line's two coefficients are the variables, and the data are the constants.
2. *Why is this a linear problem when a line with an intercept is "affine" in x?* The prediction is linear *in the parameters*: `ŷ = α·1 + β·x`. Each observation gives one such expression with its own known `x`.
3. *Write one equation per observation.* Row 1 (`x = 0`): `ŷ₁ = α·1 + β·0`. Row 2 (`x = 1`): `ŷ₂ = α·1 + β·1`. Row 3 (`x = 2`): `ŷ₃ = α·1 + β·2`.
4. *Collect the coefficients of `α` in one column and of `β` in another.* The `α` column is `(1, 1, 1)`: the **column of ones**, also called the intercept column. The `β` column is `(0, 1, 2)`: the inputs. So `ŷ = Aθ` with `A = [[1, 0], [1, 1], [1, 2]]` and `θ = (α, β)`.
5. *Shapes.* `A` is 3-by-2: three observations, two parameters. `y = (1, 2, 2)` has 3 components. Three equations and two unknowns: in general no exact solution exists. Check here: an exact fit would need `α = 1` (row 1), then `β = 1` (row 2), then `1 + 2·1 = 3 ≠ 2` (row 3). So `y` is not in `col(A)`, and the best that can be done is the projection.

**By hand, every step.** Build the normal equations `AᵀAθ = Aᵀy`.

1. Name the columns: `a₁ = (1, 1, 1)` and `a₂ = (0, 1, 2)`.
2. Entry (1,1) of `AᵀA`: `a₁·a₁ = 1·1 + 1·1 + 1·1 = 3`. (This is the number of observations.)
3. Entry (1,2): `a₁·a₂ = 1·0 + 1·1 + 1·2 = 3`. (This is the sum of the inputs.)
4. Entry (2,1): `a₂·a₁ = 3`. (The dot product is symmetric, so `AᵀA` is a symmetric matrix.)
5. Entry (2,2): `a₂·a₂ = 0·0 + 1·1 + 2·2 = 5`. (The sum of the squared inputs.)
6. `AᵀA = [[3, 3], [3, 5]]`.
7. Component 1 of `Aᵀy`: `a₁·y = 1·1 + 1·2 + 1·2 = 5`. (The sum of the targets.)
8. Component 2: `a₂·y = 0·1 + 1·2 + 2·2 = 6`. (The sum of input times target.)
9. `Aᵀy = (5, 6)`.
10. The normal equations: `3α + 3β = 5` and `3α + 5β = 6`.

Solve them by elimination (lesson 024).

11. Subtract the first equation from the second: `(3α − 3α) + (5β − 3β) = 6 − 5`, that is `2β = 1`. (Row operation: replace row 2 by row 2 minus row 1.)
12. Divide by 2: `β = 1/2`.
13. Substitute into the first equation: `3α + 3·(1/2) = 5`, so `3α = 5 − 3/2 = 10/2 − 3/2 = 7/2`. (Back substitution.)
14. Divide by 3: `α = 7/6`.

Fitted values `ŷ = α + βx`, one row at a time.

15. `x = 0`: `7/6 + (1/2)·0 = 7/6`.
16. `x = 1`: `7/6 + 1/2 = 7/6 + 3/6 = 10/6 = 5/3`.
17. `x = 2`: `7/6 + 1 = 7/6 + 6/6 = 13/6`.

Residuals `r = y − ŷ`.

18. Row 1: `1 − 7/6 = 6/6 − 7/6 = −1/6`.
19. Row 2: `2 − 5/3 = 6/3 − 5/3 = 1/3`.
20. Row 3: `2 − 13/6 = 12/6 − 13/6 = −1/6`.

The two orthogonality checks, one per column of `A`.

21. `a₁·r = −1/6 + 1/3 − 1/6 = −1/6 + 2/6 − 1/6 = 0`. In words: the residuals sum to zero.
22. `a₂·r = 0·(−1/6) + 1·(1/3) + 2·(−1/6) = 0 + 1/3 − 1/3 = 0`. In words: the residuals weighted by the inputs sum to zero.

The error summaries.

23. Squares: `(−1/6)² = 1/36`, `(1/3)² = 1/9 = 4/36`, `(−1/6)² = 1/36`.
24. Sum of squared errors: `SSE = 1/36 + 4/36 + 1/36 = 6/36 = 1/6`.
25. Mean squared error: `MSE = SSE/3 = (1/6)/3 = 1/18`. (Divide by the number of observations.)

Check by a different route. The fitted vector `(7/6, 5/3, 13/6)` and the residual `(−1/6, 1/3, −1/6)` are exactly the `p` and `e` of the plane example in the first step-by-step part. That is not a coincidence: the plane there, `span{(1, 1, 1), (−1, 0, 1)}`, is `col(A)`. To see it, `(−1, 0, 1) = (0, 1, 2) − (1, 1, 1) = a₂ − a₁`, a combination of the columns, and `a₂ = (1, 1, 1) + (−1, 0, 1)`. Two routes (orthogonal basis; normal equations) reached the same projection.

**Say it aloud.** Read `SSE = Σ_i r_i²` as "the sum of squared errors is the sum over observations of the squared residual". Read `MSE = SSE/m` as "the mean squared error is the sum of squared errors divided by the number of observations". Say which one you report. `1/6` and `1/18` describe the same fit.

**In Python, line by line.** Plain Python with exact fractions. The function `solve_2_by_2` does elimination steps 11 to 14 and prints them.

<!-- run:027-10 -->
```python
from fractions import Fraction as F

def transpose(A):
    return [list(row) for row in zip(*A)]

def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]

def matvec(A, x):
    return [sum(A[i][j] * x[j] for j in range(len(x))) for i in range(len(A))]

def solve_2_by_2(G, b):
    """Solve G theta = b by elimination for a 2-by-2 G with a nonzero first pivot and a nonzero second pivot."""
    multiplier = F(G[1][0], G[0][0])
    second_pivot = G[1][1] - multiplier * G[0][1]
    second_rhs = b[1] - multiplier * b[0]
    print(f"  multiplier = {G[1][0]}/{G[0][0]} = {multiplier}")
    print(f"  row 2 minus {multiplier} times row 1:  {second_pivot} * theta_2 = {second_rhs}")
    theta_2 = F(second_rhs) / second_pivot
    theta_1 = (b[0] - G[0][1] * theta_2) / G[0][0]
    return [theta_1, theta_2]

A = [[1, 0], [1, 1], [1, 2]]
y = [1, 2, 2]
At = transpose(A)
G = matmul(At, A)
b = matvec(At, y)
print("A^T   =", At)
print("A^T A =", G)
print("A^T y =", b)
theta = solve_2_by_2(G, b)
print("theta =", [str(value) for value in theta])
fitted = matvec(A, theta)
r = [yi - fi for yi, fi in zip(y, fitted)]
print("fitted A theta =", [str(value) for value in fitted])
print("residual r     =", [str(value) for value in r])
print("A^T r          =", [str(value) for value in matvec(At, r)])
print("SSE = r . r    =", sum(value * value for value in r))
print("MSE = SSE / 3  =", sum(value * value for value in r) / 3)
```
<!-- out:027-10 -->
```text
A^T   = [[1, 1, 1], [0, 1, 2]]
A^T A = [[3, 3], [3, 5]]
A^T y = [5, 6]
  multiplier = 3/3 = 1
  row 2 minus 1 times row 1:  2 * theta_2 = 1
theta = ['7/6', '1/2']
fitted A theta = ['7/6', '5/3', '13/6']
residual r     = ['-1/6', '1/3', '-1/6']
A^T r          = ['0', '0']
SSE = r . r    = 1/6
MSE = SSE / 3  = 1/18
```

- `transpose`, `matmul` and `matvec` are the list-of-rows helpers from before.
- `solve_2_by_2(G, b)`: `multiplier = F(G[1][0], G[0][0])` is the number of times row 1 must be subtracted from row 2 to clear the entry below the first pivot; here `3/3 = 1`. `second_pivot` is the new (2,2) entry, `5 − 1·3 = 2`. `second_rhs` is the new right side, `6 − 1·5 = 1`. The printed line `2 * theta_2 = 1` is hand step 11. Then `theta_2 = 1/2`, and `theta_1` comes from the first equation by back substitution. The docstring states what the function assumes: both pivots nonzero. It is not a general solver.
- `At = transpose(A)` prints as `[[1, 1, 1], [0, 1, 2]]`: its rows are the columns of `A`.
- `G = matmul(At, A)` prints `[[3, 3], [3, 5]]` and `b = matvec(At, y)` prints `[5, 6]`: hand steps 6 and 9.
- `theta` prints `['7/6', '1/2']`. `fitted` and `r` match steps 15 to 20.
- `matvec(At, r)` prints `['0', '0']`: both orthogonality checks at once.
- The last two lines print `SSE = 1/6` and `MSE = 1/18`.

The same fit with NumPy. Floats replace fractions, so compare with tolerances.

<!-- run:027-11 -->
```python
import numpy as np

x = np.array([0.0, 1.0, 2.0])
y = np.array([1.0, 2.0, 2.0])
A = np.column_stack([np.ones(3), x])
print("A =")
print(A)
print("A.shape =", A.shape)

theta, residual_sums, rank, singular_values = np.linalg.lstsq(A, y)
print("theta          =", theta, "  (exact: 7/6 and 1/2)")
print("sum of squares =", residual_sums, "  (exact: 1/6)")
print("rank           =", rank)

fitted = A @ theta
r = y - fitted
print("fitted         =", np.round(fitted, 6))
print("residual       =", np.round(r, 6))
print("largest |A.T @ r| below 1e-12:", bool(np.max(np.abs(A.T @ r)) < 1e-12))

theta_solve = np.linalg.solve(A.T @ A, A.T @ y)
print("normal equations with np.linalg.solve:", theta_solve)
print("same answer to rounding:", np.allclose(theta, theta_solve))
```
<!-- out:027-11 -->
```text
A =
[[1. 0.]
 [1. 1.]
 [1. 2.]]
A.shape = (3, 2)
theta          = [1.16666667 0.5       ]   (exact: 7/6 and 1/2)
sum of squares = [0.16666667]   (exact: 1/6)
rank           = 2
fitted         = [1.166667 1.666667 2.166667]
residual       = [-0.166667  0.333333 -0.166667]
largest |A.T @ r| below 1e-12: True
normal equations with np.linalg.solve: [1.16666667 0.5       ]
same answer to rounding: True
```

- `np.column_stack([np.ones(3), x])` builds the design matrix by placing the two 1-D arrays side by side as columns. `np.ones(3)` is the column of ones. `A.shape` prints `(3, 2)`.
- `np.linalg.lstsq(A, y)` returns four values, unpacked into four names. `theta` prints `[1.16666667 0.5]`: floating-point approximations to `7/6` and `1/2`, with small solver errors hidden by the displayed precision. `residual_sums` prints `[0.16666667]`: the SSE, in a one-element array. `rank` prints 2: the columns are independent.
- `fitted = A @ theta` and `r = y - fitted` are the fitted values and residuals as floats.
- `np.max(np.abs(A.T @ r)) < 1e-12` is an absolute-tolerance diagnostic for `Aᵀr`, not an exact equality test. For this well-scaled example the exact answer is 0; the computed entries are rounding error, which need not be exactly 0 and whose last digits differ between machines, so the script prints only the comparison with `1e-12`, which is the same everywhere. The comparison gives NumPy's own true/false scalar (type `np.bool`). `print` shows that scalar as `True` with or without conversion; `bool(...)` turns it into Python's `bool`, which matters where the scalar is shown through its `repr`, for example inside a list: `[np.max(np.abs(A.T @ r)) < 1e-12]` prints as `[np.True_]`, and `[bool(...)]` as `[True]`.
- `np.linalg.solve(A.T @ A, A.T @ y)` solves the normal equations directly and gives the same `theta` up to rounding. For this small, well-behaved matrix both routes agree. The QR section shows a matrix for which they do not.

**Picture.** Two views of the same six numbers. Look first at the left panel, the *data view*. The horizontal axis is the input `x`, the vertical axis is the target. The three blue circles are the observations `(0, 1), (1, 2), (2, 2)`. The green line is `ŷ = 7/6 + x/2` and the green diamonds are the fitted values on it. Each dashed red segment is a residual: the vertical gap from the diamond to the circle, labelled `−1/6, +1/3, −1/6`. One residual is above the line and two are below, and they cancel in the sum. Now the right panel, the *column view*. Its three axes are the three observations: component 1 is the value at `x = 0`, component 2 at `x = 1`, component 3 at `x = 2`. In this space the whole target list is *one point*, `y = (1, 2, 2)` (blue circle). The two grey lines from the origin are the columns of `A`. The orange grid is the plane they span, `col(A)`. The green diamond `p` is the fitted vector, in the plane. The dotted red segment from `p` to `y` is the residual vector; it is short (length `√(1/6) ≈ 0.41`) and it meets the plane at a right angle. Conclude: "the best line through three points" and "the nearest point of a plane to one point" are the same computation seen in two spaces. The left picture has one point per observation; the right picture has one axis per observation.

![Left: three data points, the fitted line and the three vertical residuals. Right: the same targets as a single vector y in three dimensions, the plane spanned by the two columns of the design matrix, the projection p and the perpendicular residual](../../figures/027_line_fit_two_views.png)

**Moving picture.** [Least squares finds the perpendicular foot](../../viz/pages/027_least_squares_projection.html) The columns (1, 1, 1) and (0, 1, 2) span the plane of fitted outputs for y = (1, 2, 2). Move α and β to see the residual meet the plane at a right angle at α = 7/6, β = 1/2, with SSE = 1/6. Open the file in a browser (double-click it). The picture is drawn with the three.js library, which the page loads from the internet the first time unless `prereq/viz/vendor/three.min.js` exists; see [the README of the moving pictures](../../viz/README.md). It has 6 steps with a line to say aloud at each, sliders for α and β, 2 questions to answer before you look, and a Python program that prints the same numbers. First form AᵀA and Aᵀy by hand, then solve for α and β.

#### Idea 2: what the two zero sums mean, and what removing the intercept changes

**How to think about it.** Each column of `A` produces one orthogonality equation. The column of ones produces "the residuals sum to zero". The column of inputs produces "the residuals weighted by `x` sum to zero". A different design matrix has different columns and so different guarantees. The lesson's last paragraph says this; here it is computed.

**By hand, every step.** Fit the same data with the model `ŷ = βx`: no intercept, so the design matrix has the single column `a = (0, 1, 2)`.

1. `a·a = 0 + 1 + 4 = 5`.
2. `a·y = 0·1 + 1·2 + 2·2 = 6`.
3. Normal equation: `5β = 6`, so `β = 6/5`.
4. Fitted values: `0`, `6/5`, `12/5`.
5. Residuals: `1 − 0 = 1`; `2 − 6/5 = 4/5`; `2 − 12/5 = −2/5`.
6. Orthogonal to the column present: `a·r = 0·1 + 1·(4/5) + 2·(−2/5) = 4/5 − 4/5 = 0`.
7. Sum of residuals: `1 + 4/5 − 2/5 = 7/5`. Not zero. Nothing required it to be zero, because `(1, 1, 1)` is not a column of this design matrix.
8. `SSE = 1 + 16/25 + 4/25 = 45/25 = 9/5`, against `1/6` with the intercept. The smaller model cannot do better: its column space is contained in the larger model's column space.

**In Python, line by line.**

<!-- run:027-12 -->
```python
from fractions import Fraction as F

x = [0, 1, 2]
y = [1, 2, 2]

# Model without an intercept: y_hat = beta * x. One column, so one normal equation: (x.x) beta = x.y
xx = sum(value * value for value in x)
xy = sum(value * target for value, target in zip(x, y))
beta = F(xy, xx)
residual = [target - beta * value for value, target in zip(x, y)]
print("x.x =", xx, " x.y =", xy, " beta =", beta)
print("residuals      :", [str(r) for r in residual])
print("sum of residuals      :", sum(residual), " (not zero: there is no column of ones)")
print("x . residual          :", sum(value * r for value, r in zip(x, residual)), " (zero: x is the column present)")
print("SSE without intercept :", sum(r * r for r in residual), " SSE with intercept: 1/6")
```
<!-- out:027-12 -->
```text
x.x = 5  x.y = 6  beta = 6/5
residuals      : ['1', '4/5', '-2/5']
sum of residuals      : 7/5  (not zero: there is no column of ones)
x . residual          : 0  (zero: x is the column present)
SSE without intercept : 9/5  SSE with intercept: 1/6
```

- `xx` holds `x·x = 5` and `xy` holds `x·y = 6`, each computed with a generator expression inside `sum`.
- `beta = F(xy, xx)` is the exact fraction `6/5`.
- `residual` holds `[1, 4/5, −2/5]`.
- The next two prints show the sum of the residuals, `7/5`, and the dot product with `x`, `0`.
- The last print gives the SSE, `9/5`.

**Common mistake.** Forgetting the column of ones and then using a fact that depends on it. Typical symptoms: the fitted line is forced through the origin (here it predicts 0 at `x = 0` where the target is 1); the residuals have a nonzero mean (`7/15` here); a statistic that assumes the residuals have mean zero gives a wrong value. How to notice: print `A[:3]` and look for the ones; print `sum(r)`. The repair: add the column, `np.column_stack([np.ones(m), x])`.

A second reading mistake is about scope. The lesson's sentence "the finite three-row fit describes these observations and the chosen objective, not a population relationship or a causal law" applies to every fit in this section: `β = 1/2` says how these three targets vary with these three inputs under squared error. It does not say that changing `x` by 1 *causes* a change of `1/2`, and it does not say what a fourth observation would be.

**Why a researcher cares.** For an unweighted, unregularized least-squares line with an intercept, this computation produces the fit and guarantees the two unweighted zero sums in exact arithmetic. A regression line in a paper can use another objective. Check that objective and the design matrix before applying these identities. For example, give the three observations here weights `(1, 2, 1)`, so the loss is `r₁² + 2r₂² + r₃²`. The normal equations become `4α + 4β = 7` and `4α + 6β = 8`. Subtract them to get `2β = 1`, then `β = 1/2` and `α = 5/4`. The residual is `(−1/4, 1/4, −1/4)`. Its sum and its dot product with `(0, 1, 2)` are both `−1/4`, not zero. Instead, the weighted sums vanish: `−1/4 + 2(1/4) − 1/4 = 0` and `0 + 2(1/4) + 2(−1/4) = 0`. The same normal equations appear inside larger methods: the exact-arithmetic solver in this course's [linear algebra project](../../projects/03_linear_algebra/README.md) (`least_squares` in `prereq/projects/03_linear_algebra/linear.py`, line 124) forms `AᵀA` and `Aᵀy` exactly as steps 1 to 10 do, and its docstring warns that this is "not a recommendation to use normal equations numerically". The reason for that warning is the subject of the QR section.

## Gram Schmidt turns an independent list into orthonormal directions

Given independent columns a₁,...,a_n, start with `q₁=a₁/‖a₁‖`. For each new column, subtract its projections onto the previously found directions:

```text
u_j = a_j − Σ_{i=1}^{j−1} (q_iᵀa_j)q_i
q_j = u_j/‖u_j‖.
```

The subtraction leaves a vector orthogonal to the previous q_i. Independence ensures u_j is nonzero; otherwise a_j would already lie in the span of its predecessors. This is **Gram–Schmidt orthogonalization** in exact arithmetic.

For a₁=(1,1,0), a₂=(1,0,1), q₁=(1,1,0)/√2. The coefficient q₁ᵀa₂ is 1/√2, giving `u₂=(1/2,−1/2,1)` with norm √(3/2). Hence `q₂=(1,−1,2)/√6`. Their norms are one and their dot product is zero.

Collecting the projection coefficients into an upper triangular matrix R gives **QR factorization**, `A=QR`, with Q's columns orthonormal. For this example:

```text
R = [√2  1/√2]
    [0   √(3/2)].
```

Each column equation reconstructs the original a_j. R's diagonal values are the nonzero norms of the successive residual directions.

### Step by step: Gram–Schmidt and the QR factorization

The first three sections assumed that an orthonormal basis was handed to you. This part shows how to make one from any independent list, one column at a time, and how the numbers produced along the way form the triangular matrix `R`. It works a two-dimensional warm-up with a picture, then the lesson's three-dimensional example with every surd, then runs both in plain Python, in exact symbolic arithmetic and in NumPy.

A **surd** is a root left in exact form, such as `√2` or `√(3/2)`, instead of a rounded decimal.

#### Idea 1: the recipe and why each step works

**Say it aloud.** Read `u_j = a_j − Σ_{i=1}^{j−1} (q_iᵀa_j)q_i` as "u-j equals a-j minus the sum, for i from one to j minus one, of q-i transpose a-j, times q-i". By meaning: "from the new column, subtract its projection onto every direction already found; u-j is what is left". Read `q_j = u_j/‖u_j‖` as "q-j equals u-j divided by its norm". By meaning: "rescale what is left to length one". The name is two people's names joined: "Gram–Schmidt", said "gram shmit".

**How to think about it.**

1. *What goes in and what comes out?* In: a list of independent vectors `a₁, ..., a_n`, each with `m` components. Out: a list of orthonormal vectors `q₁, ..., q_n` with the property that, for every `j`, the first `j` of the `q`'s span the same subspace as the first `j` of the `a`'s.
2. *What does one step do?* It is the split `y = p + e` of the first section with `y = a_j` and `S = span{q₁, ..., q_{j−1}}`. The sum is the projection `p` of `a_j` onto the subspace found so far. `u_j` is the residual `e`. The residual is orthogonal to the subspace (Idea 5 of the first part), so `u_j` is orthogonal to every earlier `q_i`.
3. *Why is `u_j` not zero?* If `u_j = 0` then `a_j = p`, so `a_j` lies in the span of the earlier `q`'s, which is the span of the earlier `a`'s. That says `a_j` is a combination of `a₁, ..., a_{j−1}`, which contradicts independence. So independence is exactly what makes the division by `‖u_j‖` legal.
4. *Why is the span preserved?* `q_j` is a combination of `a_j` and earlier `q`'s; and `a_j = u_j + (earlier terms) = ‖u_j‖q_j + Σ_i (q_iᵀa_j)q_i` is a combination of `q₁, ..., q_j`. Each list can build the other.
5. *What is it not?* It is not a change of the subspace. It changes the *description* of the subspace from an arbitrary basis to an orthonormal one. And "in exact arithmetic" is part of the statement: with floats the computed `q`'s are only approximately orthogonal (next section).

**By hand, every step.** The proof that `u_j` is orthogonal to an earlier `q_k`, written out. Assumed: `q₁, ..., q_{j−1}` are orthonormal.

1. `q_kᵀu_j = q_kᵀa_j − Σ_i (q_iᵀa_j)(q_kᵀq_i)`. (Substitute the definition of `u_j`; distribute.)
2. `q_kᵀq_i` is 1 for `i = k` and 0 otherwise. (The earlier `q`'s are orthonormal.)
3. So the sum is the single term `q_kᵀa_j`. (All other terms are zero.)
4. `q_kᵀu_j = q_kᵀa_j − q_kᵀa_j = 0`.

Warm-up in the plane: `a₁ = (3, 1)`, `a₂ = (1, 2)`.

1. `‖a₁‖² = 3² + 1² = 10`, so `‖a₁‖ = √10`. (Norm.)
2. `q₁ = a₁/‖a₁‖ = (3, 1)/√10`. (Normalize.)
3. `q₁ᵀa₂ = (3·1 + 1·2)/√10 = 5/√10`. (Dot product; the factor `1/√10` comes out.)
4. Projection of `a₂` on `q₁`: `(5/√10)·(3, 1)/√10 = (5/10)(3, 1) = (3/2, 1/2)`. (`√10·√10 = 10`.)
5. `u₂ = a₂ − (3/2, 1/2) = (1 − 3/2, 2 − 1/2) = (−1/2, 3/2)`. (Subtract.)
6. Check before going on: `u₂·a₁ = (−1/2)·3 + (3/2)·1 = −3/2 + 3/2 = 0`.
7. `‖u₂‖² = 1/4 + 9/4 = 10/4 = 5/2`, so `‖u₂‖ = √(5/2) = √10/2`. (`√(5/2) = √(10/4) = √10/2`.)
8. `q₂ = u₂/‖u₂‖ = (−1/2, 3/2)·(2/√10) = (−1, 3)/√10`. (Dividing by `√10/2` is multiplying by `2/√10`.)
9. Checks: `q₂·q₂ = (1 + 9)/10 = 1`. `q₁·q₂ = (3·(−1) + 1·3)/10 = 0`.

**Picture.** Three panels, read left to right. Left: the two given columns, `a₁` (solid blue) and `a₂` (solid orange). They are not perpendicular; their dot product is 5. Middle: the dashed green arrow along `a₁` is the projection `(3/2, 1/2)` of `a₂` onto the direction of `a₁`. The dash-dot red arrow from its tip to the tip of `a₂` is what remains, and the solid red arrow is that same remainder moved to start at the origin: `u₂ = (−1/2, 3/2)`. It is perpendicular to `a₁`. Right: both vectors divided by their lengths, so that both tips lie on the dotted unit circle; the small square marks the right angle. Conclude: Gram–Schmidt keeps the first direction, removes from the second everything that points along the first, and rescales.

![Three panels: the vectors a1 = (3, 1) and a2 = (1, 2); the projection of a2 on a1 subtracted to leave u2 = (−1/2, 3/2); the unit vectors q1 and q2 at a right angle on the unit circle](../../figures/027_gram_schmidt_steps.png)

Now the lesson's example: `a₁ = (1, 1, 0)`, `a₂ = (1, 0, 1)`.

1. `‖a₁‖² = 1 + 1 + 0 = 2`, so `‖a₁‖ = √2`.
2. `q₁ = (1, 1, 0)/√2 = (1/√2, 1/√2, 0)`.
3. `q₁ᵀa₂ = (1/√2)·1 + (1/√2)·0 + 0·1 = 1/√2`.
4. Projection: `(1/√2)·q₁ = (1/√2)(1/√2, 1/√2, 0) = (1/2, 1/2, 0)`.
5. `u₂ = (1, 0, 1) − (1/2, 1/2, 0) = (1/2, −1/2, 1)`.
6. Check: `u₂·a₁ = 1/2 − 1/2 + 0 = 0`.
7. `‖u₂‖² = 1/4 + 1/4 + 1 = 6/4 = 3/2`, so `‖u₂‖ = √(3/2)`. Another form of the same number: `√(3/2) = √(6/4) = √6/2`.
8. `q₂ = u₂/‖u₂‖ = (1/2, −1/2, 1)·(2/√6) = (1, −1, 2)/√6`.
9. Checks: `q₂·q₂ = (1 + 1 + 4)/6 = 1`. `q₁·q₂ = (1·1 + 1·(−1) + 0·2)/(√2·√6) = 0`.

These are the values the lesson states.

#### Idea 2: the numbers along the way form R, and A = QR

**Say it aloud.** Read `A = QR` as "A equals Q R". By meaning: "each column of A is a combination of the orthonormal columns of Q, and column j of R holds the weights for column j of A". `R` is **upper triangular**: every entry below the diagonal is zero. The phrase "thin QR" (also "reduced QR") means `Q` is `m`-by-`n` with orthonormal columns and `R` is `n`-by-`n`. A "full QR" extends `Q` to a square `m`-by-`m` matrix; this lesson uses the thin form.

**How to think about it.** Rearrange the recipe to express the old column through the new ones: `a_j = (q₁ᵀa_j)q₁ + ... + (q_{j−1}ᵀa_j)q_{j−1} + ‖u_j‖q_j`. Name the weights: `r_ij = q_iᵀa_j` for `i < j`, and `r_jj = ‖u_j‖`. Column `j` of `A` uses only `q₁, ..., q_j`, never a later `q`. So in the table of weights, column `j` has zeros below row `j`. That is why `R` is upper triangular: it records that the columns were processed in order. The diagonal entries are norms of nonzero vectors, so they are positive.

Reading `A = QR` column by column (a matrix times a column is a combination of the matrix's columns): column `j` of `QR` is `Q` times column `j` of `R`, which is `r_1j q₁ + ... + r_jj q_j = a_j`.

**By hand, every step.** `R` for the lesson's example.

1. `r₁₁ = ‖a₁‖ = √2`. (From step 1 above; `u₁ = a₁` because nothing comes before it.)
2. `r₁₂ = q₁ᵀa₂ = 1/√2`. (From step 3.)
3. `r₂₂ = ‖u₂‖ = √(3/2)`. (From step 7.)
4. `r₂₁ = 0`. (Column 1 of `A` does not use `q₂`.)
5. `R = [[√2, 1/√2], [0, √(3/2)]]`.

Check the factorization column by column.

6. Column 1 of `QR`: `r₁₁q₁ = √2·(1, 1, 0)/√2 = (1, 1, 0) = a₁`.
7. Column 2 of `QR`: `r₁₂q₁ + r₂₂q₂ = (1/√2)(1, 1, 0)/√2 + √(3/2)·(1, −1, 2)/√6`.
8. First term: `(1/2)(1, 1, 0) = (1/2, 1/2, 0)`.
9. Second term: `√(3/2)/√6 = √(3/(2·6)) = √(1/4) = 1/2`, so it is `(1/2)(1, −1, 2) = (1/2, −1/2, 1)`.
10. Sum: `(1/2 + 1/2, 1/2 − 1/2, 0 + 1) = (1, 0, 1) = a₂`.

For the warm-up: `r₁₁ = √10`, `r₁₂ = 5/√10 = √10/2`, `r₂₂ = √10/2`. Check by a different route, possible because that `A` is square: `|det A| = |3·2 − 1·1| = 5`, and `r₁₁·r₂₂ = √10·√10/2 = 10/2 = 5`. They agree, as they must: `det(A) = det(Q)det(R)` (lesson 026), `det(R)` is the product of its diagonal, and a square `Q` with `QᵀQ = I` has `det(Q)² = det(QᵀQ) = 1`, so `det(Q) = ±1`.

**In Python, line by line.** First plain Python with floats. The function prints each coefficient as it is computed.

<!-- run:027-13 -->
```python
import math

def dot(u, v):
    return sum(a * b for a, b in zip(u, v))

def gram_schmidt(columns):
    """Classical Gram-Schmidt on a list of independent columns. Returns the list of q vectors and R."""
    n = len(columns)
    qs = []
    R = [[0.0] * n for _ in range(n)]
    for j, a in enumerate(columns):
        u = list(a)
        print(f"column {j + 1}: a = {a}")
        for i, q in enumerate(qs):
            R[i][j] = dot(q, a)
            u = [uk - R[i][j] * qk for uk, qk in zip(u, q)]
            print(f"  r[{i + 1}][{j + 1}] = q{i + 1} . a{j + 1} = {R[i][j]:.6f};  after subtracting: u = {[round(v, 6) for v in u]}")
        R[j][j] = math.sqrt(dot(u, u))
        q = [uk / R[j][j] for uk in u]
        print(f"  r[{j + 1}][{j + 1}] = ||u|| = {R[j][j]:.6f};  q{j + 1} = {[round(v, 6) for v in q]}")
        qs.append(q)
    return qs, R

a1 = [1.0, 1.0, 0.0]
a2 = [1.0, 0.0, 1.0]
qs, R = gram_schmidt([a1, a2])
print("checks")
print("  q1.q1 =", round(dot(qs[0], qs[0]), 12), " q2.q2 =", round(dot(qs[1], qs[1]), 12),
      " q1.q2 =", round(dot(qs[0], qs[1]), 12))
print("  hand values: 1/sqrt(2) =", round(1 / math.sqrt(2), 6), " sqrt(3/2) =", round(math.sqrt(1.5), 6),
      " 1/sqrt(6) =", round(1 / math.sqrt(6), 6), " 2/sqrt(6) =", round(2 / math.sqrt(6), 6))
rebuilt_a2 = [R[0][1] * q1k + R[1][1] * q2k for q1k, q2k in zip(qs[0], qs[1])]
print("  r12 q1 + r22 q2 =", [round(v, 12) for v in rebuilt_a2], "(should be a2)")
```
<!-- out:027-13 -->
```text
column 1: a = [1.0, 1.0, 0.0]
  r[1][1] = ||u|| = 1.414214;  q1 = [0.707107, 0.707107, 0.0]
column 2: a = [1.0, 0.0, 1.0]
  r[1][2] = q1 . a2 = 0.707107;  after subtracting: u = [0.5, -0.5, 1.0]
  r[2][2] = ||u|| = 1.224745;  q2 = [0.408248, -0.408248, 0.816497]
checks
  q1.q1 = 1.0  q2.q2 = 1.0  q1.q2 = 0.0
  hand values: 1/sqrt(2) = 0.707107  sqrt(3/2) = 1.224745  1/sqrt(6) = 0.408248  2/sqrt(6) = 0.816497
  r12 q1 + r22 q2 = [1.0, 0.0, 1.0] (should be a2)
```

- `gram_schmidt(columns)` takes a list of columns. `qs` collects the orthonormal vectors. `R` starts as an `n`-by-`n` table of `0.0`. The expression `[[0.0] * n for _ in range(n)]` builds `n` separate rows; the name `_` is a convention for a loop variable that is not used.
- `for j, a in enumerate(columns):` gives the position `j` (from 0) and the column `a` together.
- `u = list(a)` copies the column, so that the subtraction below does not change the input.
- The inner loop runs over the `q`'s found so far. `R[i][j] = dot(q, a)` is `r_ij = q_iᵀa_j`. The next line subtracts `r_ij q_i` from `u`, component by component.
- After the inner loop, `R[j][j] = math.sqrt(dot(u, u))` is `‖u_j‖`, and `q = [uk / R[j][j] for uk in u]` normalizes.
- Read the output against the hand steps (each printed decimal is the exact value rounded to six decimals): `r[1][1] = 1.414214` is `√2`; `r[1][2] = 0.707107` is `1/√2`; `u = [0.5, -0.5, 1.0]`; `r[2][2] = 1.224745` is `√(3/2)`; `q2 = [0.408248, -0.408248, 0.816497]` is `(1, −1, 2)/√6`. The line "hand values" prints the decimals of the surds for comparison.
- The last line rebuilds `a₂` from `r₁₂q₁ + r₂₂q₂` and prints `[1.0, 0.0, 1.0]`.

The same steps in SymPy, a library for exact symbolic mathematics. It keeps `√2` as a symbol instead of rounding it.

<!-- run:027-14 -->
```python
import sympy as sp

a1 = sp.Matrix([1, 1, 0])
a2 = sp.Matrix([1, 0, 1])

r11 = sp.sqrt(a1.dot(a1))
q1 = a1 / r11
r12 = q1.dot(a2)
u2 = a2 - r12 * q1
r22 = sp.sqrt(u2.dot(u2))
q2 = u2 / r22

print("r11 =", r11)
print("q1  =", list(q1))
print("r12 =", r12)
print("u2  =", list(u2))
print("r22 =", r22, "  r22 squared =", r22 ** 2)
print("q2  =", list(q2))
print("q1.q2 =", sp.simplify(q1.dot(q2)), "  q2.q2 =", sp.simplify(q2.dot(q2)))

Q = sp.Matrix.hstack(q1, q2)
R = sp.Matrix([[r11, r12], [0, r22]])
print("Q R =", (Q * R).applyfunc(sp.simplify).tolist())
print("Q^T Q =", (Q.T * Q).applyfunc(sp.simplify).tolist())
print("Q Q^T =", (Q * Q.T).applyfunc(sp.simplify).tolist())
```
<!-- out:027-14 -->
```text
r11 = sqrt(2)
q1  = [sqrt(2)/2, sqrt(2)/2, 0]
r12 = sqrt(2)/2
u2  = [1/2, -1/2, 1]
r22 = sqrt(6)/2   r22 squared = 3/2
q2  = [sqrt(6)/6, -sqrt(6)/6, sqrt(6)/3]
q1.q2 = 0   q2.q2 = 1
Q R = [[1, 1], [1, 0], [0, 1]]
Q^T Q = [[1, 0], [0, 1]]
Q Q^T = [[2/3, 1/3, 1/3], [1/3, 2/3, -1/3], [1/3, -1/3, 2/3]]
```

- `sp.Matrix([1, 1, 0])` is an exact column vector. `a1.dot(a1)` is the exact integer 2, and `sp.sqrt(2)` stays as `sqrt(2)`.
- `q1` prints as `[sqrt(2)/2, sqrt(2)/2, 0]`. SymPy writes `1/√2` as `√2/2`: the same number with the root moved to the numerator (multiply top and bottom by `√2`).
- `r12` prints `sqrt(2)/2`, which is `1/√2`. `u2` prints `[1/2, -1/2, 1]`. `r22` prints `sqrt(6)/2`, and its square prints `3/2`, confirming `r₂₂ = √(3/2)`.
- `q2` prints `[sqrt(6)/6, -sqrt(6)/6, sqrt(6)/3]`, which is `(1, −1, 2)/√6` with the root moved up.
- `sp.Matrix.hstack(q1, q2)` places the two columns side by side to form `Q`. `(Q * R).applyfunc(sp.simplify)` multiplies and simplifies each entry: it prints `[[1, 1], [1, 0], [0, 1]]`, which is `A` exactly.
- `Q.T * Q` prints the 2-by-2 identity. `Q * Q.T` prints `[[2/3, 1/3, 1/3], [1/3, 2/3, −1/3], [1/3, −1/3, 2/3]]`: a 3-by-3 projection matrix, not the identity. This is the point of the previous section seen once more, on a new example.

Now NumPy's own routine.

<!-- run:027-15 -->
```python
import numpy as np

np.set_printoptions(precision=6, suppress=True)
A = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])    # columns a1 = (1,1,0), a2 = (1,0,1)
Q, R = np.linalg.qr(A)
print("Q.shape =", Q.shape, " R.shape =", R.shape)
print("Q =")
print(Q)
print("R =")
print(R)
print("Q @ R equals A:", np.allclose(Q @ R, A))
print("Q.T @ Q equals I:", np.allclose(Q.T @ Q, np.eye(2)))

# Make the diagonal of R positive, as the hand calculation has it.
signs = np.sign(np.diag(R))
Q_hand = Q * signs              # multiplies column j of Q by signs[j]
R_hand = signs[:, None] * R     # multiplies row i of R by signs[i]
print("signs of the diagonal of R:", signs)
print("after the sign change, Q =")
print(Q_hand)
print("after the sign change, R =")
print(R_hand)
print("still Q @ R equals A:", np.allclose(Q_hand @ R_hand, A))
```
<!-- out:027-15 -->
```text
Q.shape = (3, 2)  R.shape = (2, 2)
Q =
[[-0.707107  0.408248]
 [-0.707107 -0.408248]
 [-0.        0.816497]]
R =
[[-1.414214 -0.707107]
 [ 0.        1.224745]]
Q @ R equals A: True
Q.T @ Q equals I: True
signs of the diagonal of R: [-1.  1.]
after the sign change, Q =
[[ 0.707107  0.408248]
 [ 0.707107 -0.408248]
 [ 0.        0.816497]]
after the sign change, R =
[[1.414214 0.707107]
 [0.       1.224745]]
still Q @ R equals A: True
```

- `np.set_printoptions(precision=6, suppress=True)` asks NumPy to print six decimals and no scientific notation.
- `Q, R = np.linalg.qr(A)` returns the thin factorization by default: `Q.shape` is `(3, 2)` and `R.shape` is `(2, 2)`.
- Look at the printed `Q` and `R`: the first column of `Q` and the first row of `R` have the *opposite sign* to the hand calculation (`−0.707107` where the hand result has `+0.707107`; `−1.414214` where it has `+√2`). The entry printed as `-0.` is a zero carrying a minus sign, which floats allow.
- Both products still check: `Q @ R` equals `A` and `Q.T @ Q` equals the identity.
- `signs = np.sign(np.diag(R))` holds `[-1.  1.]`: the signs of the diagonal of `R`. `Q * signs` multiplies column `j` of `Q` by `signs[j]` (broadcasting along the last axis). `signs[:, None] * R` multiplies row `i` of `R` by `signs[i]`; the `[:, None]` turns the 1-D array into a column so that it lines up with rows.
- After the change the factors are the hand values, and the product is still `A`.

**How to think about it.** Why are two different answers both right? If `D` is a diagonal matrix of `+1` and `−1` entries, then `DD = I`, so `QR = (QD)(DR)`. `QD` still has orthonormal columns (a sign change keeps length and orthogonality), and `DR` is still upper triangular. So a QR factorization is unique only after a convention is fixed. Gram–Schmidt produces positive diagonal entries in `R`, because each is a norm. NumPy's routine uses a different algorithm and makes no promise about the signs. When you compare your `Q` with a library's `Q`, compare `QR` with `A`, and `QQᵀ` with `QQᵀ` (the projection does not depend on the signs), not the factors entry by entry.

**Common mistake.** Running Gram–Schmidt on dependent columns. Exercise 7 of this lesson asks why it fails; here it is run.

<!-- run:027-16 -->
```python
import math

def dot(u, v):
    return sum(a * b for a, b in zip(u, v))

a1 = [1.0, 2.0, 3.0]
a2 = [2.0, 4.0, 6.0]      # a2 = 2 * a1: the columns are dependent

q1 = [value / math.sqrt(dot(a1, a1)) for value in a1]
r12 = dot(q1, a2)
u2 = [a - r12 * q for a, q in zip(a2, q1)]
norm_u2 = math.sqrt(dot(u2, u2))
print("u2 =", u2)
print("||u2|| =", norm_u2)
try:
    q2 = [value / norm_u2 for value in u2]
    print("q2 =", q2)
except ZeroDivisionError as e:
    print(type(e).__name__ + ":", e)

# The repair: test the size of u2 against the size of a2 before dividing.
tolerance = 1e-12
if norm_u2 <= tolerance * math.sqrt(dot(a2, a2)):
    print("repair: column 2 is (numerically) in the span of the earlier columns; no new direction is added")
```
<!-- out:027-16 -->
```text
u2 = [0.0, 0.0, 0.0]
||u2|| = 0.0
ZeroDivisionError: float division by zero
repair: column 2 is (numerically) in the span of the earlier columns; no new direction is added
```

- `a2 = 2 * a1`, so `a2` lies in the span of `a1`. After the projection is subtracted, `u2` prints `[0.0, 0.0, 0.0]` and its norm is `0.0`.
- The division `value / norm_u2` raises `ZeroDivisionError: float division by zero`, caught and printed.
- The repair compares `‖u₂‖` with a small multiple of `‖a₂‖` before dividing. An exactly dependent input can leave a small nonzero remainder because of rounding; dividing by it can produce a direction made of rounding noise. The threshold catches a zero or sufficiently small remainder. This is **numerical dependence at the chosen tolerance**, not a proof of exact dependence. For `(1, 0)` and `(1, 10⁻¹⁴)`, the remainder is `(0, 10⁻¹⁴)`: nonzero, so the columns are independent, but below the threshold `10⁻¹²‖a₂‖`, so this test rejects them. Conversely, classical Gram–Schmidt can lose enough orthogonality to leave a large remainder even on dependent input. Problem 5 demonstrates that failure and uses a second projection pass to reduce it. If the test rejects a column, either skip it to build an approximate basis at that tolerance, or stop and report numerical dependence.

**Why a researcher cares.** Orthonormal bases of weight subspaces are built with QR in practice. Chapter 17 does it three times in one experiment: `torch.linalg.qr` on a head's query matrix to get a basis of the subspace it reads from, on the transposed output matrix for the subspace it writes to, and on a second head for comparison (`code/11_linear_algebra_lora.py`, lines 264, 278 and 284; text in [17.7](../../../tutorial/17_linear_algebra_deeper.md#177-projections-and-subspaces-what-a-head-reads-and-writes)). Two things from this section matter there. The signs and even the individual columns of `Q` are a convention of the routine, so a claim such as "basis vector 3 of the read subspace means X" is not a claim about the model; only the subspace (equivalently the projection `QQᵀ`) is. And the columns of a weight matrix can be nearly dependent, which is the case where the method used to compute `Q` matters; the next section measures that.

## QR solves least squares without forming a Gram matrix

For a full-column-rank A=QR, the nearest output is QQᵀy, and solving `Rθ=Qᵀy` gives parameters producing it. This triangular system can be solved by back substitution. The **Gram matrix** AᵀA contains pairwise column dot products; QR avoids explicitly forming it.

Exact identities do not determine a floating-point algorithm's accuracy. Classical Gram–Schmidt can lose orthogonality when subtracting nearly parallel components. Modified Gram–Schmidt, reorthogonalization, and Householder transformations address this in different ways; their numerical algorithms need their own derivations and tests. Forming AᵀA can amplify conditioning difficulties, quantified in lesson 029. The project's exact rational normal-equation solver is for small mathematical demonstrations, not a claim of a robust floating-point solver for arbitrary data.

### Step by step: least squares through QR, and why the algorithm matters

This part does three things. It derives `Rθ = Qᵀy` from the normal equations. It solves the three-observation fit a second time by that route, by hand, with back substitution. Then it runs an experiment in which three methods that are identical in exact arithmetic give three different accuracies in floating point.

#### Idea 1: from the normal equations to Rθ = Qᵀy

**Say it aloud.** Read `Rθ = Qᵀy` as "R theta equals Q transpose y". By meaning: "express y in the orthonormal basis, then solve a triangular system for the parameters". Read "full column rank" as "the rank equals the number of columns", which is the same as "the columns are independent".

**How to think about it.** `A = QR` says the columns of `A` and the columns of `Q` span the same subspace, `col(A) = col(Q)`. The nearest point of that subspace to `y` is `QQᵀy` (projection section). What remains is to find the `θ` with `Aθ = QQᵀy`. Since `Aθ = QRθ`, it is enough that `Rθ = Qᵀy`; then `QRθ = QQᵀy`. And `R` is square and upper triangular with a positive diagonal, so that system has exactly one solution, found from the bottom row upward.

**By hand, every step.** The same result by algebra from the normal equations. Assumed: `A = QR`, `QᵀQ = I`, `R` upper triangular with nonzero diagonal.

1. `AᵀAθ = Aᵀy`. (Normal equations.)
2. `(QR)ᵀ(QR)θ = (QR)ᵀy`. (Substitute `A = QR`.)
3. `RᵀQᵀQRθ = RᵀQᵀy`. (Transpose of a product, in reverse order.)
4. `RᵀRθ = RᵀQᵀy`. (`QᵀQ = I`.)
5. `Rᵀ` is invertible. (`R` is triangular with nonzero diagonal entries, so `det(R)`, the product of the diagonal, is nonzero (lesson 026); `det(Rᵀ) = det(R)`.)
6. Multiply both sides on the left by `(Rᵀ)⁻¹`: `Rθ = Qᵀy`.

Step 4 also shows what the Gram matrix is in terms of the factors: `AᵀA = RᵀR`. For the line fit, check it: `R = [[√3, √3], [0, √2]]` (computed directly below), so `RᵀR = [[√3·√3, √3·√3], [√3·√3, √3·√3 + √2·√2]] = [[3, 3], [3, 5]]`, the Gram matrix of the worked example.

Now the three-observation fit by QR. `A = [[1, 0], [1, 1], [1, 2]]`, `y = (1, 2, 2)`.

1. `a₁ = (1, 1, 1)`. `‖a₁‖² = 3`, so `r₁₁ = √3` and `q₁ = (1, 1, 1)/√3`.
2. `a₂ = (0, 1, 2)`. `r₁₂ = q₁ᵀa₂ = (0 + 1 + 2)/√3 = 3/√3 = √3`. (`3/√3 = √3·√3/√3 = √3`.)
3. Projection of `a₂` on `q₁`: `√3·(1, 1, 1)/√3 = (1, 1, 1)`.
4. `u₂ = (0, 1, 2) − (1, 1, 1) = (−1, 0, 1)`.
5. `‖u₂‖² = 1 + 0 + 1 = 2`, so `r₂₂ = √2` and `q₂ = (−1, 0, 1)/√2`.
6. So `Q` has columns `(1, 1, 1)/√3` and `(−1, 0, 1)/√2`, and `R = [[√3, √3], [0, √2]]`. (These `q`'s are the orthonormal basis that the first section used for the plane example.)
7. `c = Qᵀy`. First component: `q₁ᵀy = (1 + 2 + 2)/√3 = 5/√3`. Second: `q₂ᵀy = (−1 + 0 + 2)/√2 = 1/√2`.
8. The system `Rθ = c` is: `√3·α + √3·β = 5/√3` and `√2·β = 1/√2`.
9. Bottom row first: `β = (1/√2)/√2 = 1/2`. (Divide by `√2`; `√2·√2 = 2`.)
10. Top row: divide both sides by `√3`: `α + β = 5/(√3·√3) = 5/3`.
11. `α = 5/3 − 1/2 = 10/6 − 3/6 = 7/6`.

The same `θ = (7/6, 1/2)` as the normal equations gave, with no Gram matrix formed and no elimination: a triangular system needs only back substitution.

**In Python, line by line.** Plain Python first (the hand factors typed in), then NumPy's QR.

<!-- run:027-17 -->
```python
import math
import numpy as np

s2, s3 = math.sqrt(2.0), math.sqrt(3.0)
# Thin QR of A = [[1,0],[1,1],[1,2]] from the hand calculation.
Q = [[1 / s3, -1 / s2], [1 / s3, 0.0], [1 / s3, 1 / s2]]
R = [[s3, s3], [0.0, s2]]
y = [1.0, 2.0, 2.0]

# Step 1: c = Q^T y (two dot products).
c = [sum(Q[i][j] * y[i] for i in range(3)) for j in range(2)]
print("c = Q^T y =", [round(value, 6) for value in c], " (hand: 5/sqrt(3), 1/sqrt(2) =",
      round(5 / s3, 6), round(1 / s2, 6), ")")

# Step 2: back substitution on R theta = c, last equation first.
beta = c[1] / R[1][1]
alpha = (c[0] - R[0][1] * beta) / R[0][0]
print("beta  = c2 / r22 =", round(beta, 12))
print("alpha = (c1 - r12 * beta) / r11 =", round(alpha, 12), " (7/6 =", round(7 / 6, 12), ")")

# The same with NumPy's QR. The signs inside Q and R may differ; theta does not.
A = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
Qn, Rn = np.linalg.qr(A)
theta = np.linalg.solve(Rn, Qn.T @ np.array(y))
print("NumPy: theta from R theta = Q^T y:", np.round(theta, 12))
print("NumPy: Q Q^T y =", np.round(Qn @ (Qn.T @ np.array(y)), 6))
```
<!-- out:027-17 -->
```text
c = Q^T y = [2.886751, 0.707107]  (hand: 5/sqrt(3), 1/sqrt(2) = 2.886751 0.707107 )
beta  = c2 / r22 = 0.5
alpha = (c1 - r12 * beta) / r11 = 1.166666666667  (7/6 = 1.166666666667 )
NumPy: theta from R theta = Q^T y: [1.16666667 0.5       ]
NumPy: Q Q^T y = [1.166667 1.666667 2.166667]
```

- `Q` is typed as a list of three rows, each with two entries, using `s2 = √2` and `s3 = √3`. `R` is the 2-by-2 triangle.
- `c = [sum(Q[i][j] * y[i] for i in range(3)) for j in range(2)]` computes `Qᵀy`: for each column `j` of `Q`, the dot product of that column with `y`. Compare `matvec(A, x)` earlier in the lesson, `[sum(A[i][j] * x[j] for j ...) for i ...]`: there the outer loop runs over the rows `i` of `A` and the inner sum runs along row `i`. Here the matrix being applied is `Qᵀ`, whose row `j` is column `j` of `Q`, so the outer loop runs over `j` and the inner sum runs down column `j` of `Q` (over `i`). The roles of `i` and `j` swap because `Q` is used transposed, without building `Qᵀ`. It prints `[2.886751, 0.707107]`, the decimals of `5/√3` and `1/√2`.
- `beta = c[1] / R[1][1]` is the bottom row of the triangular system. `alpha = (c[0] - R[0][1] * beta) / R[0][0]` is the top row with the known `beta` moved to the right side. This is back substitution, the last unknown first.
- `Qn, Rn = np.linalg.qr(A)` computes the factors with NumPy. Their signs may differ from the hand factors.
- `np.linalg.solve(Rn, Qn.T @ np.array(y))` solves `Rθ = Qᵀy`. It prints `[1.16666667 0.5]`. A sign flip in a column of `Q` flips the matching entry of `Qᵀy` and the matching row of `R`, and the two flips cancel in the solution.
- The last line prints `Q Qᵀ y`, the fitted output `(7/6, 5/3, 13/6)` in decimals.

#### Idea 2: exact identities do not decide floating-point accuracy

**Say it aloud.** "In exact arithmetic the normal equations, classical Gram–Schmidt, modified Gram–Schmidt and Householder QR all give the same answer. In floating point they do not." Say "floating point" for arithmetic with Python `float` values, which keep about 16 significant decimal digits and round every result to the nearest value they can store.

**How to think about it.**

1. *Why can subtracting nearly equal inputs be sensitive?* Errors already present in the inputs can be large relative to their small difference. If each input has an error about `10⁻¹⁶` of its size, while the difference is about `10⁻¹⁰` of that size, the difference may have relative error about `10⁻¹⁶/10⁻¹⁰ = 10⁻⁶`: roughly six accurate digits. These are assumptions about input errors, not a rule that subtraction itself discards ten digits. For a counterexample, Python floats `x = 1 + 2**-40` and `y = 1.0` are both exact, and their difference is exactly `2**-40`; `Fraction(x) - Fraction(y) == Fraction(x - y)` is `True`. Gram–Schmidt subtracts a computed projection from a column. If the small remainder is comparable to the errors already present, those errors can dominate its direction. Dividing by its small norm then magnifies their absolute size.
2. *Why is forming `AᵀA` risky?* Each entry of `AᵀA` is a sum of products, rounded to 16 digits. Information that sits in the 17th digit or beyond is discarded at that moment and cannot be recovered by any later step. If the columns of `A` differ from each other only by a small amount `ε`, the part of `AᵀA` that tells the columns apart (the last pivot of elimination) is only about `ε²` times the size of the entries. The entries themselves usually differ by order `ε`: for the columns `(1, 0)` and `(1 + ε, ε)`, `AᵀA = [[1, 1 + ε], [1 + ε, 1 + 2ε + 2ε²]]`, and subtracting `(1 + ε)` times row 1 from row 2 leaves the second pivot `(1 + 2ε + 2ε²) − (1 + ε)² = ε²`. In the test matrix below the small entries are placed so that the entries of `AᵀA` themselves differ by exactly `ε²`: the diagonal entries are `1 + ε²` and the others are `1`. For `ε = 10⁻⁸`, `ε² = 10⁻¹⁶` is below what a float near 1 can resolve.
3. *What are the named alternatives?* **Classical Gram–Schmidt** computes every coefficient from the original column: `r_ij = q_iᵀa_j`. **Modified Gram–Schmidt** computes each coefficient from the current remainder: `r_ij = q_iᵀu`, after the earlier projections have already been subtracted from `u`. In exact arithmetic the two coefficients are equal, because the parts already subtracted are orthogonal to `q_i`. In floats the modified form corrects part of the error made by earlier subtractions. **Householder** methods build `Q` from reflections instead of subtractions; the lesson names them and leaves their derivation for later, and so does this layer ([lesson 067](../08_deeper_linear_algebra/067_numerical_orthogonality_householder_qr_and_least_squares.md) of this course derives them). NumPy's `np.linalg.qr` is documented as using LAPACK routines of that family.
4. *What is the measurement?* For a computed `Q`, the largest `|q_i·q_j|` over pairs `i ≠ j`. It is 0 for exactly orthogonal columns. Call it the **loss of orthogonality**.

**In Python, line by line.** NumPy. The test matrix has three columns that are equal in their first component and differ only in one small entry `eps` each.

<!-- run:027-18 -->
```python
import numpy as np

def classical_gs(A):
    m, n = A.shape
    Q = np.zeros((m, n))
    for j in range(n):
        u = A[:, j].copy()
        for i in range(j):
            u = u - (Q[:, i] @ A[:, j]) * Q[:, i]     # coefficient from the ORIGINAL column
        Q[:, j] = u / np.linalg.norm(u)
    return Q

def modified_gs(A):
    m, n = A.shape
    Q = np.zeros((m, n))
    for j in range(n):
        u = A[:, j].copy()
        for i in range(j):
            u = u - (Q[:, i] @ u) * Q[:, i]           # coefficient from the CURRENT remainder
        Q[:, j] = u / np.linalg.norm(u)
    return Q

def worst_dot(Q):
    """Largest |q_i . q_j| over pairs of different columns. Zero for exactly orthogonal columns."""
    G = Q.T @ Q
    off_diagonal = G - np.diag(np.diag(G))
    return float(np.max(np.abs(off_diagonal)))

eps = 1e-8
A = np.array([[1.0, 1.0, 1.0], [eps, 0.0, 0.0], [0.0, eps, 0.0], [0.0, 0.0, eps]])
print("the three columns are independent, and nearly parallel")
print(f"classical Gram-Schmidt : worst |q_i . q_j| = {worst_dot(classical_gs(A)):.0e}")
print(f"modified Gram-Schmidt  : worst |q_i . q_j| = {worst_dot(modified_gs(A)):.0e}")
print(f"np.linalg.qr           : worst |q_i . q_j| below 1e-12: {worst_dot(np.linalg.qr(A)[0]) < 1e-12}")

G = A.T @ A
print("A^T A as stored in floats:")
print(G)
print("1 + eps**2 == 1 in floats:", 1.0 + eps ** 2 == 1.0)
print("rank of A:", int(np.linalg.matrix_rank(A)), "  rank of the stored A^T A:", int(np.linalg.matrix_rank(G)))
```
<!-- out:027-18 -->
```text
the three columns are independent, and nearly parallel
classical Gram-Schmidt : worst |q_i . q_j| = 5e-01
modified Gram-Schmidt  : worst |q_i . q_j| = 7e-09
np.linalg.qr           : worst |q_i . q_j| below 1e-12: True
A^T A as stored in floats:
[[1. 1. 1.]
 [1. 1. 1.]
 [1. 1. 1.]]
1 + eps**2 == 1 in floats: True
rank of A: 3   rank of the stored A^T A: 1
```

- `classical_gs(A)` and `modified_gs(A)` differ in one expression. Classical: `(Q[:, i] @ A[:, j])`, the dot product with the *original* column. Modified: `(Q[:, i] @ u)`, the dot product with the *current remainder*. `A[:, j]` is NumPy's notation for column `j`: "all rows, column j". `.copy()` makes a separate array so that changing `u` does not change `A`.
- `worst_dot(Q)` forms `G = Q.T @ Q`, the table of dot products among the columns of `Q`. `np.diag(np.diag(G))` is the diagonal part of `G` as a matrix (the inner `np.diag` extracts the diagonal as a vector; the outer one builds a diagonal matrix from it). Subtracting it leaves the off-diagonal entries, and the function returns the largest absolute value.
- `eps = 1e-8`. The matrix `A` is 4-by-3. Its columns are independent (each has its own nonzero entry) and nearly parallel (each is close to `(1, 0, 0, 0)`).
- Classical Gram–Schmidt prints `5e-01`: two of its "orthonormal" columns have dot product one half. They are 60 degrees apart, not 90. No error or warning was raised.
- Modified Gram–Schmidt prints `7e-09`: much better, and still about eight orders of magnitude above rounding level.
- `np.linalg.qr` passes the test "below `1e-12`".
- The stored `AᵀA` prints as all ones. For the intended real value `ε = 10⁻⁸`, the exact diagonal entries are `1 + ε² = 1.0000000000000001`; this increment is smaller than the gap between floats near 1. The line `1.0 + eps ** 2 == 1.0` prints `True`: the float sum is exactly 1.
- The last line: `A` has rank 3, and the stored `AᵀA` has rank 1. The normal equations for this `A` are singular in floats, although in exact arithmetic `AᵀA` is invertible. The information needed to solve the problem was destroyed when the product was formed.

**Picture.** The horizontal axis is `ε`, on a logarithmic scale, with *smaller values to the right*: moving right, the three columns become closer to parallel. The vertical axis, also logarithmic, is the loss of orthogonality of the computed `Q`. Three curves: classical Gram–Schmidt (red circles, solid line), modified Gram–Schmidt (blue squares, dashed line), Householder through `np.linalg.qr` (green triangles, dotted line). The horizontal grey line is the rounding unit of a float, about `1.1e−16`. Look first at the right edge, `ε = 10⁻⁸`: the red curve reaches `0.5`, the blue curve is near `10⁻⁸`, and the green curve stays at the grey line. Then compare the two ends of each curve. On a logarithmic axis a **decade** is a factor of 10: from `10⁻¹` to `10⁻⁸` is seven decades of `ε`. Over those seven decades the red curve rises about fourteen decades (from about `10⁻¹⁴` to `0.5`; two per decade on average) and the blue curve about seven (from about `10⁻¹⁵` to `10⁻⁸`; one per decade on average). Rising two decades for each decade by which `ε` shrinks means: divide `ε` by 10, and the loss is multiplied by `10² = 100`. That is the behaviour of `c/ε²` for a constant `c`, since `c/(ε/10)² = 100·c/ε²`; one decade per decade is the behaviour of `c/ε`. Conclude: the error of classical Gram–Schmidt grows roughly like `1/ε²`, that of modified Gram–Schmidt roughly like `1/ε`, and the Householder method does not degrade on this family. (These slopes are read from this one experiment, not proved here.)

![Log-log plot of the largest dot product between different computed q vectors against epsilon for classical Gram–Schmidt, modified Gram–Schmidt and Householder QR; classical rises to 0.5 at epsilon 1e-8, modified to about 1e-8, Householder stays near 1e-16](../../figures/027_orthogonality_loss.png)

**Common mistake.** Solving a least-squares problem with `np.linalg.inv(A.T @ A) @ A.T @ y` because the formula `(AᵀA)⁻¹Aᵀy` is how the answer is written. For the matrix above that line raises `LinAlgError: Singular matrix`; for slightly larger `eps` it returns numbers with few or no correct digits and raises nothing (the investigation in "Thinking like a researcher" below measures this). How to notice: compare the answer with `np.linalg.lstsq(A, y)`; inspect `A.T @ r` with a tolerance appropriate to the data scales and sensitivity (see the diagnostic below). The repair: call `np.linalg.lstsq`, or factor with `np.linalg.qr` and solve the triangular system. Keep the normal equations for derivations and for exact arithmetic.

**Why a researcher cares.** Three places. (1) Any time you fit a probe, a regression on features, or a low-rank factor to activations, the features are often strongly correlated: nearly parallel columns. Which solver you call then changes the digits of the answer; [lesson 029](029_pca_conditioning_and_numerical_rank.md) quantifies how much with the condition number, and chapter 17 computes that number for a GPT-2 weight matrix ([17.8 Norms and conditioning](../../../tutorial/17_linear_algebra_deeper.md#178-norms-and-conditioning-practical-notes)). (2) When a result changes between `float32` and `float64`, or between two libraries, loss of orthogonality or a squared-up Gram matrix is a common cause; the test `Q.T @ Q ≈ I` takes one line and should be in your scripts. Chapter 17 prints exactly that test for its SVD factors (SVD: the singular value decomposition, [lesson 028](028_symmetric_matrices_and_svd.md)) (`||U^T U - I||_max = 6.9e-15`, in [17.6](../../../tutorial/17_linear_algebra_deeper.md#176-the-svd-and-the-eckartyoung-theorem)). (3) The lesson's own last sentence: this course's exact-fraction solver is a teaching device. Do not copy its method into floating-point code.

## Python exact residual check

Predict the residuals and dot products. `Fraction` retains the exact rational solution, isolating the mathematics from rounding.

```python
from fractions import Fraction as F

x = [0, 1, 2]
y = [1, 2, 2]
alpha, beta = F(7, 6), F(1, 2)
residual = [target - (alpha + beta * value) for value, target in zip(x, y)]
print([str(r) for r in residual])
print(sum(residual))
print(sum(value * r for value, r in zip(x, residual)))
print(sum(r*r for r in residual))
```

Expect `['-1/6', '1/3', '-1/6']`, `0`, `0`, `1/6`. The string conversion makes fractions easy to read. Change one target and re-solve before checking: the old parameters will generally no longer make the new residual orthogonal.

### Step by step: reading the exact residual check, and breaking it on purpose

This part reads the lesson's program one line at a time, then carries out the experiment its last sentence asks for: change one target, keep the old parameters, watch the orthogonality fail, re-solve, and watch it return.

**Say it aloud.** Read `residual = [target - (alpha + beta * value) for value, target in zip(x, y)]` as "residual is the list of target minus the quantity alpha plus beta times value, for each pair value, target taken from x and y together". By meaning: "observed minus fitted, one observation at a time".

**How to think about it.** Before running a check, ask what it can and cannot tell you.

1. *What is being checked?* That the given `alpha` and `beta` satisfy the two normal equations for the given data. The two sums printed are `a₁·r` and `a₂·r`.
2. *What would a failure look like?* A nonzero sum. Because the arithmetic is exact, any nonzero value, however small, is a real failure and not rounding.
3. *What does a pass prove?* That these parameters minimize the squared error for these data (the normal equations are sufficient, shown in the least-squares part). It does not prove the data are right or the model is suitable.
4. *Why exact fractions?* With floats the two sums would print as numbers like `2e-16`, and you would have to decide whether that is "zero". With `Fraction` the answer is `0` or it is not. The lesson's phrase "isolating the mathematics from rounding" means this.

**In Python, line by line.** The lesson's block, walked through. (It is in the lesson text above, unmarked; the output it describes is `['-1/6', '1/3', '-1/6']`, `0`, `0`, `1/6`.)

- `from fractions import Fraction as F` imports the exact rational type as `F`.
- `x = [0, 1, 2]` and `y = [1, 2, 2]` are lists of integers: the inputs and the targets.
- `alpha, beta = F(7, 6), F(1, 2)` assigns two names at once. `alpha` holds `7/6` and `beta` holds `1/2`.
- `residual = [...]`: `zip(x, y)` produces the pairs `(0, 1), (1, 2), (2, 2)`. For each pair, `alpha + beta * value` is the fitted value (an integer times a `Fraction` is a `Fraction`), and `target - (...)` is the residual. The list holds `[−1/6, 1/3, −1/6]`.
- `print([str(r) for r in residual])` converts each fraction to text so that the list prints as `['-1/6', '1/3', '-1/6']` and not as `[Fraction(-1, 6), ...]`.
- `print(sum(residual))` prints `0`: the dot product of the residual with the column of ones.
- `print(sum(value * r for value, r in zip(x, residual)))` prints `0`: the dot product with the column of inputs.
- `print(sum(r*r for r in residual))` prints `1/6`: the sum of squared errors.

Now the experiment. The snippet below wraps the check in a function and runs it three times: the original data; the third target changed from 2 to 4 with the *old* parameters; the changed data with *re-solved* parameters.

<!-- run:027-19 -->
```python
from fractions import Fraction as F

def report(x, y, alpha, beta, label):
    residual = [target - (alpha + beta * value) for value, target in zip(x, y)]
    print(label)
    print("  residuals        :", [str(r) for r in residual])
    print("  sum of residuals :", sum(residual))
    print("  x . residuals    :", sum(value * r for value, r in zip(x, residual)))
    print("  sum of squares   :", sum(r * r for r in residual))

x = [0, 1, 2]
report(x, [1, 2, 2], F(7, 6), F(1, 2), "original targets, original parameters")
report(x, [1, 2, 4], F(7, 6), F(1, 2), "third target changed to 4, OLD parameters")

# Re-solve for the new targets with the normal equations 3a + 3b = sum(y), 3a + 5b = x.y
y = [1, 2, 4]
sum_y = sum(y)
x_dot_y = sum(value * target for value, target in zip(x, y))
beta = F(x_dot_y - sum_y, 2)          # subtract the first equation from the second: 2b = x.y - sum(y)
alpha = (F(sum_y) - 3 * beta) / 3     # first equation: 3a = sum(y) - 3b
print("new normal equations: 3a + 3b =", sum_y, ", 3a + 5b =", x_dot_y, "-> alpha =", alpha, ", beta =", beta)
report(x, y, alpha, beta, "third target changed to 4, NEW parameters")
```
<!-- out:027-19 -->
```text
original targets, original parameters
  residuals        : ['-1/6', '1/3', '-1/6']
  sum of residuals : 0
  x . residuals    : 0
  sum of squares   : 1/6
third target changed to 4, OLD parameters
  residuals        : ['-1/6', '1/3', '11/6']
  sum of residuals : 2
  x . residuals    : 4
  sum of squares   : 7/2
new normal equations: 3a + 3b = 7 , 3a + 5b = 10 -> alpha = 5/6 , beta = 3/2
third target changed to 4, NEW parameters
  residuals        : ['1/6', '-1/3', '1/6']
  sum of residuals : 0
  x . residuals    : 0
  sum of squares   : 1/6
```

- `report(x, y, alpha, beta, label)` recomputes the residuals and prints the four quantities of the lesson's block under a label.
- First call: the lesson's output, `0`, `0`, `1/6`.
- Second call: the targets are `[1, 2, 4]` and the parameters are still `7/6` and `1/2`. The residuals are `−1/6, 1/3, 11/6`. Their sum is `2` and their dot product with `x` is `4`. Neither is zero. The old parameters are not the least-squares solution for the new data.
- The next three lines re-solve. The Gram matrix `[[3, 3], [3, 5]]` depends only on `x`, which did not change, so only the right side changes: `sum_y = 7` and `x_dot_y = 0·1 + 1·2 + 2·4 = 10`. Subtracting the equations gives `2β = 10 − 7 = 3`, so `beta = 3/2`; then `3α = 7 − 3·(3/2) = 5/2`, so `alpha = 5/6`.
- Third call: with the new parameters both sums are `0` again, and the sum of squares is `1/6`.

**By hand, every step.** Check the second call's two sums without the computer.

1. Fitted values with the old parameters: `7/6`, `5/3`, `13/6`. (Unchanged: they depend on `x`, `α`, `β` only.)
2. New residuals: `1 − 7/6 = −1/6`; `2 − 5/3 = 1/3`; `4 − 13/6 = 24/6 − 13/6 = 11/6`.
3. Sum: `−1/6 + 2/6 + 11/6 = 12/6 = 2`.
4. Weighted by `x`: `0·(−1/6) + 1·(1/3) + 2·(11/6) = 1/3 + 11/3 = 12/3 = 4`.
5. Another route to the same two numbers. The target vector changed by `Δy = (0, 0, 2)`, and the fitted values did not change, so the residual changed by `Δy`. The two sums were 0 before, so now they are `a₁·Δy = 2` and `a₂·Δy = 2·2 = 4`. The check agrees.

**Common mistake.** Checking a fit with parameters copied from an earlier run after the data changed. Nothing crashes: the residuals and an error figure are printed as usual. The output above shows how to notice: the two orthogonality sums are `2` and `4` where a least-squares solution gives `0` and `0`. An error figure by itself would not have warned you; `7/2` is only seen to be too large once it is compared with the re-solved `1/6`. The repair: re-solve whenever `A` or `y` changes, and keep the `Aᵀr = 0` check in the script as an assertion.

**Why a researcher cares.** In exact arithmetic, `Aᵀr = 0` is an *optimality certificate*: it is necessary and sufficient for least-squares optimality, as the earlier proof showed. In floating point, a small `Aᵀr` is a diagnostic. Its interpretation requires the scales of the data and the problem's sensitivity (conditioning, lesson 029). An absolute tolerance alone cannot certify an accurate fit. For a one-entry example in exact arithmetic, let `A = [10⁻¹⁴]`, `y = [1]` and `θ = [0]`. Then `r = [1]` and `Aᵀr = [10⁻¹⁴]` passes a test below `10⁻¹²`, but the loss is 1. Taking `θ = [10¹⁴]` instead makes `Aθ = [1]` and the loss 0.

Later calculus defines the **gradient**: the vector of rates of change of the loss as each parameter varies separately. For least squares it is `−2Aᵀr`. At an unconstrained local minimum of a differentiable loss the gradient is zero, but the converse does not hold for every smooth loss. A zero gradient marks a **stationary point**, which can also be a maximum or a saddle (a point with both uphill and downhill directions). For example, `L(t) = (t² − 1)²` has slope `L'(t) = 4t(t² − 1)`. At `t = 0` the slope is 0 and the loss is 1; at `t = ±1` the loss is 0. Least squares has the stronger sufficiency proof given above. See [lesson 039](../05_calculus/039_derivatives_as_local_linear_maps.md) for derivatives and [lesson 047](../05_calculus/047_hessians_extrema_and_the_spectral_theorem.md) for stationary points.

## Mental model

Least squares finds the closest output the model can express. Orthogonality identifies the remaining component the model cannot remove by moving inside its column space. Parameter uniqueness is a separate question about whether different inputs to the map can produce the same fitted output.

## Speaking the language

Say “orthonormal columns,” “project onto the column space,” “residual orthogonal to every design column,” “normal equations,” and “thin QR factorization.” State the shapes of Q and R before claiming Q is invertible; a rectangular Q with orthonormal columns has a left inverse Qᵀ, not an ordinary two-sided inverse.

## Translation practice

“No model direction explains the remaining residual” becomes Aᵀr=0. “Minimize squared error” identifies an objective and a domain, not just a formula to call. Repair “the residual must be zero at the optimum”: it is zero only if y lies in col(A); otherwise the best residual is nonzero but perpendicular to that space.

## Exercises

1. Project (4,0) onto span(1,1). Give the residual and squared error.
2. Show QᵀQ=1 but QQᵀ≠I₂ for q=(1,1)/√2.
3. Fit a constant θ to targets 1,4,7 using normal equations. Compute SSE.
4. Fit a line through (0,2),(1,5),(2,8). Give parameters and residuals.
5. For A=[[1,1],[1,1]] and y=(2,4), give the fitted output and all parameter minimizers.
6. Apply Gram–Schmidt to (1,0) and (1,2). Give Q and R.
7. Why does subtracting all previous projections fail if the supplied columns are dependent?
8. Explain why residuals sum to zero in the three-observation example, and which modeling change removes that guarantee.

## Worked solutions

1. Projection (2,2), residual (2,−2), squared norm eight.
2. qᵀq=1/2+1/2=1, while qqᵀ has all entries 1/2 and projects onto one direction rather than preserving both coordinates.
3. A is a column of three ones; `3θ=12`, so θ=4. Residuals −3,0,3 give SSE eighteen.
4. Intercept two and slope three yield exact fit, residual zero at all rows.
5. Column space is span(1,1), so fitted output (3,3). Every pair with θ₁+θ₂=3 minimizes, with residual (−1,1) and SSE two.
6. q₁=(1,0). Remove its projection (1,0) from (1,2), leaving (0,2), then q₂=(0,1). Q=I₂ and R=[[1,1],[0,2]].
7. A dependent column can leave the zero vector, whose normalization divides by zero. One must detect dependence and retain a basis, rather than pretend an additional orthonormal direction exists.
8. The design contains the all-ones column, so orthogonality to it means zero sum. Omitting the intercept column removes that particular constraint.

## Checkpoint

Derive AᵀAθ=Aᵀy from a closest-point argument and explain when its parameter solution is unique. Then use the [linear algebra project](../../projects/03_linear_algebra/README.md) to verify residual orthogonality with exact rational arithmetic.

[Previous lesson](026_determinants_and_eigenvalues.md) · [Next lesson](028_symmetric_matrices_and_svd.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever a fit, a projection, a "component along a direction" or a QR factorization appears in a paper, a log or your own code.

1. **What are the two spaces?** Name the parameter space (`θ`, size `n`) and the output space (`y`, `Aθ`, residual, size `m`). State the shape of `A`.
2. **What subspace is being projected onto, and what describes it?** A list of columns? Are they orthonormal, orthogonal, or neither? The formula you may use depends on the answer.
3. **What is minimized, over what?** Squared Euclidean distance, over all `θ` in `ℝⁿ`. A different norm or a restricted set of `θ` is a different problem.
4. **Is the fitted output unique? Are the parameters unique?** The first: always, for a subspace. The second: only when the columns are independent. Check the rank.
5. **What does the residual satisfy?** `Aᵀr = 0`, one equation per column actually present. Which columns are present? Is there a column of ones?
6. **How was it computed?** Normal equations, Gram–Schmidt, a library QR, `lstsq`? In exact arithmetic or floats? Are the columns nearly parallel?
7. **What numerical diagnostics were checked?** `QᵀQ ≈ I`, `P² ≈ P`, `Aᵀr ≈ 0`, `QR ≈ A`. State the tolerances, scales and sensitivity. Approximate agreement alone is not an exact optimality certificate.
8. **What is the claim about?** These observations and this objective. Not a population, not a cause, not "the" direction when the parameters are not unique.

### Where this lives in real systems

- **Subspaces that attention heads read from and write to.** [Tutorial 17.7](../../../tutorial/17_linear_algebra_deeper.md#177-projections-and-subspaces-what-a-head-reads-and-writes) builds `P = UUᵀ` from a QR factorization of GPT-2's query weights and checks `P² = P`, `Pᵀ = P`, `trace(P) = 64`. Code: `code/11_linear_algebra_lora.py`, lines 264 to 267.
- **Linear probes.** [Tutorial 20.7](../../../tutorial/20_inside_a_trained_transformer.md#207-tool-5-probing) fits a linear map from residual-stream vectors to a property, with a logistic loss and an L2 weight penalty (`linear_probe`, `code/13_interpretability.py`, line 215). The least-squares probe of this lesson is the squared-error version of the same idea. The warning in that chapter, that a probe shows a property is readable and not that the model uses it, applies to both.
- **Low-rank adaptation (LoRA).** [Tutorial 17.9](../../../tutorial/17_linear_algebra_deeper.md#179-lora-derived) writes a weight update as a product `BA` through an `r`-wide middle. The update can only add vectors from the column space of `B`: the column-space reasoning of the least-squares section, applied to a weight change. [Lesson 028](028_symmetric_matrices_and_svd.md) supplies the tool that says how well a rank-`r` matrix can approximate a given one.
- **Conditioning.** [Tutorial 17.8](../../../tutorial/17_linear_algebra_deeper.md#178-norms-and-conditioning-practical-notes) defines the condition number that explains the last experiment of the QR section; [lesson 029](029_pca_conditioning_and_numerical_rank.md) derives it.
- **This course's exact solver.** `least_squares` in `prereq/projects/03_linear_algebra/linear.py` (line 124) is the normal-equation method in exact fractions, with a docstring that says not to use the method in floating point.

### A small investigation

**Question.** How fast does the normal-equation route lose accuracy, compared with QR, as two columns of `A` become parallel?

**Prediction, written before running.** The design matrix is `A = [[1, 1], [1, 1+δ], [1, 1+2δ]]`. Its second column differs from its first by a vector of size about `δ`. Entry by entry, `AᵀA = [[3, 3 + 3δ], [3 + 3δ, 3 + 6δ + 5δ²]]`, so the entries differ from each other by amounts of order `δ`. What tells the two columns apart is smaller: subtracting `(1 + δ)` times row 1 from row 2 leaves the second pivot `(3 + 6δ + 5δ²) − (1 + δ)(3 + 3δ) = 2δ²` (and `det(AᵀA) = 3·2δ² = 6δ²`). That pivot is about `δ²` times the size of the entries, and a float resolves about `10⁻¹⁶` of the size of the entries. So I predict: the error of the normal-equation solution grows roughly like `10⁻¹⁶/δ²`, and that of the QR solution roughly like `10⁻¹⁶/δ`. That puts the normal-equation error near `10⁻⁶` at `δ = 10⁻⁵` and near 1 (no correct digits) at `δ = 10⁻⁸`, while QR should still have about 8 correct digits there.

**Method.** Choose reference parameters `θ_ref = (1, 1)` and compute `y = A @ θ_ref` in floating point. For `δ = 10⁻¹, ..., 10⁻⁸` solve by `np.linalg.solve(AᵀA, Aᵀy)` and by `np.linalg.qr` followed by a triangular solve. Record the largest absolute deviation from `θ_ref`. This includes rounding while generating the data as well as error from solving. The stored data need not be exactly consistent: at `δ = 10⁻⁸`, converting each stored entry to an exact fraction gives `y₃ − A₃₁ − A₃₂ = −1/4503599627370496 = −2⁻⁵²`. Solving for the stored data in exact fractions gives parameter deviations of approximately `(1.1102230269 × 10⁻⁸, −1.1102230232 × 10⁻⁸)` from `θ_ref` (rounded to eleven significant digits). Thus deviation from `θ_ref` is not solver error alone.

**Criterion, decided before running.** A method "fails" this reference-recovery test at a given `δ` when its deviation from `θ_ref` exceeds `10⁻⁶`. The prediction is supported if the normal equations fail at some `δ ≥ 10⁻⁶` and QR does not fail anywhere in the range.

**Result.**

<!-- run:027-20 -->
```python
import numpy as np

theta_ref = np.array([1.0, 1.0])
print("  delta    deviation, normal equations    deviation, QR")
for delta in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]:
    A = np.array([[1.0, 1.0], [1.0, 1.0 + delta], [1.0, 1.0 + 2 * delta]])
    y = A @ theta_ref                       # reference-generated data, rounded in floating point
    try:
        theta_normal = np.linalg.solve(A.T @ A, A.T @ y)
        deviation_normal = f"{np.max(np.abs(theta_normal - theta_ref)):.0e}"
    except np.linalg.LinAlgError as e:
        deviation_normal = "LinAlgError: " + str(e)
    Q, R = np.linalg.qr(A)
    theta_qr = np.linalg.solve(R, Q.T @ y)
    deviation_qr = f"{np.max(np.abs(theta_qr - theta_ref)):.0e}"
    print(f"  {delta:.0e}    {deviation_normal:<24}   {deviation_qr}")
```
<!-- out:027-20 -->
```text
  delta    deviation, normal equations    deviation, QR
  1e-01    7e-15                      2e-16
  1e-02    3e-12                      2e-14
  1e-03    3e-11                      2e-13
  1e-04    7e-08                      1e-12
  1e-05    2e-06                      3e-11
  1e-06    2e-04                      2e-10
  1e-07    8e-03                      8e-10
  1e-08    1e+00                      3e-08
```

The normal-equation deviation from `θ_ref` passes `10⁻⁶` between `δ = 10⁻⁴` (deviation `7e-08` in this table) and `δ = 10⁻⁵` (deviation `2e-06` in this table), and at `δ = 10⁻⁸` the deviation is `1e+00`: the returned parameters differ from the reference by as much as its own size. No exception was raised in any row. The QR deviation stays below `10⁻⁶` throughout and is `3e-08` at the last row. From the first row to the last, the normal-equation deviation grows by about 14 powers of ten over 7 decades of `δ` (two per decade), and the QR deviation by about 8 (a little more than one per decade). The prediction is supported by the criterion.

**On another machine.** The recorded numbers below come from the program as it stood before the second review repair. That repair changed the labels to deviations from `θ_ref` and corrected the data-generation comment; it did not change the numerical operations. The table above was printed on an x86_64 processor (the 64-bit Intel and AMD family) on 2026-12-08. Its middle rows, `δ = 10⁻³` to `10⁻⁷`, belong to that machine. Here is why another processor prints other digits there, step by step. (1) `A.T @ A`, `A.T @ y`, `np.linalg.solve` and `np.linalg.qr` are sums of products. NumPy hands them to a compiled linear-algebra library whose inner loops are written separately for each processor family, so on another processor the same terms can be added in another order, or a product and a sum can be done as one fused multiply-add (`a·b + c` computed with one rounding at the end instead of one rounding after the product and another after the sum). (2) Every float operation rounds its result, and the rounded result depends on the order: in Python `(0.1 + 0.2) + 0.3` prints `0.6000000000000001` and `0.1 + (0.2 + 0.3)` prints `0.6`. So the two machines' intermediate results (the Gram matrix, the factors inside the solve) can differ in their last bit, about `10⁻¹⁶` of their size. (3) This problem then multiplies that difference by a large factor. The prediction above put it at about `1/δ²` for the normal equations and `1/δ` for QR; lesson 029 names this factor the condition number. Measured with `np.linalg.cond`, it is about `6 × 10¹⁰` for `AᵀA` at `δ = 10⁻⁵` and about `2.4 × 10⁵` for `A`. A difference of `10⁻¹⁶` times `6 × 10¹⁰` is about `10⁻⁵`, the size of the error itself, so the two machines' errors agree in size and not in their first digit. On 2026-12-08 an aarch64 processor (the 64-bit ARM family), with the same NumPy version, printed these rows differently:

| `δ` | normal equations, x86_64 | normal equations, aarch64 | QR, x86_64 | QR, aarch64 |
|---|---|---|---|---|
| `1e-03` | `3e-11` | `6e-11` | `2e-13` | `2e-13` |
| `1e-04` | `7e-08` | `6e-08` | `1e-12` | `4e-12` |
| `1e-05` | `2e-06` | `3e-06` | `3e-11` | `3e-11` |
| `1e-07` | `8e-03` | `1e-02` | `8e-10` | `8e-10` |

(and `3e-04` instead of `2e-04` at `δ = 10⁻⁶`); the rows `δ = 10⁻¹`, `10⁻²` and `10⁻⁸` were identical. What is the same on both machines is every conclusion of the paragraph above: the normal-equation error first exceeds `10⁻⁶` at `δ = 10⁻⁵` (`2e-06` on one, `3e-06` on the other) and is `1e+00` at `δ = 10⁻⁸`; the QR error stays below `10⁻⁶` and ends at `3e-08`; the growth is about 14 powers of ten against about 8. The criterion is met on both. What does not carry over is any single digit of the middle rows, which is why the sentence above now says "in this table".

**What would have changed my mind.** If both columns of the table had grown at the same rate, the "squaring" explanation would be wrong for this problem. If QR had also failed, the difficulty would lie in the problem itself and not in the method. One limit of this experiment: it is one family of 3-by-2 matrices with reference-generated, rounded `y`. It shows two observed growth rates for deviation from `θ_ref` on this family; it does not isolate solver error or prove the rates in general. Lesson 029 gives the general statement.

### Say it in one minute

"Least squares picks the parameters whose output is closest to the data. The outputs a linear model can produce form a subspace, the column space of the design matrix, so the closest output is the orthogonal projection of the data onto that subspace. Orthogonal projection means the leftover, the residual, has zero dot product with every column, and writing that down gives the normal equations, A-transpose-A theta equals A-transpose y. I can prove it is the minimum without calculus: any other candidate's squared error splits, by Pythagoras, into the squared length of the residual plus a nonnegative extra. The fitted output is always unique. The parameters are unique only when the columns are independent; otherwise they can move along the nullspace without changing the fit. To compute it I do not form A-transpose-A in floating point, because that squares the sensitivity. I factor A as Q times R, with orthonormal columns in Q and a triangular R, and solve R theta equals Q-transpose y by back substitution. Q-transpose-Q is the identity; Q-Q-transpose is the projection matrix, which is symmetric and equal to its own square. And I inspect A-transpose times the residual with tolerances suited to the data scales and sensitivity; a small absolute value alone does not certify the fit."

## More practice, fully worked

### Problem 1 (routine, by hand)

Project `y = (2, 1, 3)` onto `S = span{(1, 1, 0), (1, −1, 1)}`. Give the projection, the residual, and verify with Pythagoras.

**Solution.**

1. Check the basis is orthogonal: `(1, 1, 0)·(1, −1, 1) = 1 − 1 + 0 = 0`. The sum-of-projections formula may be used.
2. `a₁ = (1, 1, 0)`: `a₁·a₁ = 2`, `a₁·y = 2 + 1 + 0 = 3`, coefficient `3/2`, piece `(3/2, 3/2, 0)`.
3. `a₂ = (1, −1, 1)`: `a₂·a₂ = 3`, `a₂·y = 2 − 1 + 3 = 4`, coefficient `4/3`, piece `(4/3, −4/3, 4/3)`.
4. Add: first component `3/2 + 4/3 = 9/6 + 8/6 = 17/6`; second `3/2 − 4/3 = 9/6 − 8/6 = 1/6`; third `0 + 4/3 = 4/3`. So `p = (17/6, 1/6, 4/3)`.
5. Residual: `2 − 17/6 = −5/6`; `1 − 1/6 = 5/6`; `3 − 4/3 = 5/3`. So `e = (−5/6, 5/6, 5/3)`.
6. Orthogonality: `e·a₁ = −5/6 + 5/6 + 0 = 0`. `e·a₂ = −5/6 − 5/6 + 5/3 = −10/6 + 10/6 = 0`.
7. Pythagoras: `‖y‖² = 4 + 1 + 9 = 14`. `‖p‖² = 289/36 + 1/36 + 64/36 = 354/36 = 59/6`. `‖e‖² = 25/36 + 25/36 + 100/36 = 150/36 = 25/6`. Sum: `59/6 + 25/6 = 84/6 = 14`. Agreed.

### Problem 2 (by hand, normal equations)

Fit `ŷ = α + βx` to the points `(−1, 0), (0, 1), (1, 4)`. Give the parameters, the residuals and the SSE.

**Solution.**

1. Columns: `a₁ = (1, 1, 1)`, `a₂ = (−1, 0, 1)`. Targets `y = (0, 1, 4)`.
2. `a₁·a₁ = 3`. `a₁·a₂ = −1 + 0 + 1 = 0`. `a₂·a₂ = 1 + 0 + 1 = 2`. So `AᵀA = [[3, 0], [0, 2]]`.
3. `a₁·y = 0 + 1 + 4 = 5`. `a₂·y = 0 + 0 + 4 = 4`. So `Aᵀy = (5, 4)`.
4. The normal equations are `3α = 5` and `2β = 4`. They are already separate, because the inputs sum to zero and that makes the two columns orthogonal.
5. `α = 5/3`, `β = 2`.
6. Fitted values: `5/3 − 2 = −1/3`; `5/3`; `5/3 + 2 = 11/3`.
7. Residuals: `0 − (−1/3) = 1/3`; `1 − 5/3 = −2/3`; `4 − 11/3 = 1/3`.
8. Checks: sum `1/3 − 2/3 + 1/3 = 0`; weighted by `x`: `(−1)(1/3) + 0 + (1)(1/3) = 0`.
9. `SSE = 1/9 + 4/9 + 1/9 = 6/9 = 2/3`.

What to take from step 4: centring the inputs (subtracting their mean so that they sum to zero) makes the intercept column and the input column orthogonal, and then each parameter is its own one-direction projection: `α` is the mean of the targets and `β = (x·y)/(x·x)`, with `x` now denoting the centred inputs. To return to the original inputs, name them `x_original` and set `z = x_original − mean(x_original)`. Expand `α_centred + βz = α_centred + β(x_original − mean(x_original)) = (α_centred − β mean(x_original)) + βx_original`. Thus `α_original = α_centred − β mean(x_original)`; the slope stays `β`. In Problem 2 the inputs already have mean zero. For the earlier inputs `(0, 1, 2)`, the mean is 1, the centred intercept is `5/3`, and `α_original = 5/3 − (1/2)·1 = 7/6`, recovering the earlier line.

### Problem 3 (find and repair the error)

A student wants the projection of `y = (3, 4)` onto the line spanned by `a = (1, 2)` and writes: "`P = aaᵀ = [[1, 2], [2, 4]]`, so `Py = (1·3 + 2·4, 2·3 + 4·4) = (11, 22)`." Find the error, show a test that exposes it, and repair it.

**Solution.**

1. The formula `P = qqᵀ` needs a unit vector `q`. Here `‖a‖² = 1 + 4 = 5`, so `a` is not a unit vector. That is the error.
2. A test that exposes it without knowing the answer: a projection matrix satisfies `P² = P`. Entry (1,1) of `P²` is `1·1 + 2·2 = 5`, and entry (1,1) of `P` is 1. They differ, so this `P` is not a projection. (In fact `P² = 5P`, because `(aaᵀ)(aaᵀ) = a(aᵀa)aᵀ`.) A second test: the "projection" `(11, 22)` has norm `√605 ≈ 24.6`, longer than `y` itself (`‖y‖ = 5`). A projection is never longer than the original, since `‖y‖² = ‖p‖² + ‖e‖²`.
3. Repair: `P = aaᵀ/(a·a) = (1/5)[[1, 2], [2, 4]]`. Then `Py = (11/5, 22/5)`.
4. Check: `e = (3 − 11/5, 4 − 22/5) = (4/5, −2/5)`, and `e·a = 4/5 − 4/5 = 0`. Also `‖p‖² + ‖e‖² = (121 + 484)/25 + (16 + 4)/25 = 625/25 = 25 = ‖y‖²`.

### Problem 4 (explain aloud)

A colleague says: "Q has orthonormal columns, so Q Qᵀ is the identity, so projecting y gives y back." `Q` is 768-by-64. Explain aloud, in under a minute, what is wrong and what is true.

**Model answer.** "Start with the shapes. Q is seven-sixty-eight by sixty-four, so Q-transpose-Q is sixty-four by sixty-four and Q-Q-transpose is seven-sixty-eight by seven-sixty-eight. Orthonormal columns means the small one, Q-transpose-Q, is the identity: it is the table of dot products among the sixty-four columns. The big one cannot be the identity, because every output of Q-Q-transpose is a combination of only sixty-four columns, so its rank is at most sixty-four, and the identity of size seven-sixty-eight has rank seven-sixty-eight. What Q-Q-transpose does is project: it keeps the part of y inside the sixty-four-dimensional subspace and removes the rest. It returns y unchanged only for vectors y already in that subspace. So Q-transpose is a left inverse of Q, not a two-sided inverse. The two-sided statement is true only for a square Q."

### Problem 5 (coding)

Write a plain-Python function `least_squares_qr(columns, y)` that factors by Gram–Schmidt with reorthogonalization, raises `ValueError` when a residual norm is at most `tolerance` times its original column norm, and solves `Rθ = Qᵀy` by back substitution for any number of columns. This is a numerical dependence test, not an exact rank oracle. Test it on Problem 2, on dependent inputs, and on independent columns that fall below the threshold.

**Solution.**

<!-- run:027-21 -->
```python
import math
from fractions import Fraction as F

def dot(u, v):
    return sum(a * b for a, b in zip(u, v))

def thin_qr(columns, tolerance=1e-12):
    """Gram-Schmidt with reorthogonalization on a list of column vectors.

    Raises ValueError when a residual norm is at most tolerance times the
    original column norm. This is a numerical dependence test.
    """
    n = len(columns)
    qs, R = [], [[0.0] * n for _ in range(n)]
    for j, a in enumerate(columns):
        u = [float(value) for value in a]
        for _ in range(2):
            for i, q in enumerate(qs):
                correction = dot(q, u)
                R[i][j] += correction
                u = [uk - correction * qk for uk, qk in zip(u, q)]
        R[j][j] = math.sqrt(dot(u, u))
        if R[j][j] <= tolerance * math.sqrt(dot(a, a)):
            raise ValueError(f"column {j + 1} is numerically dependent at the chosen tolerance")
        qs.append([uk / R[j][j] for uk in u])
    return qs, R

def back_substitute(R, c):
    n = len(c)
    theta = [0.0] * n
    for i in range(n - 1, -1, -1):
        known = sum(R[i][j] * theta[j] for j in range(i + 1, n))
        theta[i] = (c[i] - known) / R[i][i]
    return theta

def least_squares_qr(columns, y):
    qs, R = thin_qr(columns)
    c = [dot(q, y) for q in qs]
    return back_substitute(R, c)

x = [-1, 0, 1]
y = [0, 1, 4]
theta = least_squares_qr([[1, 1, 1], x], y)
print("theta from QR      :", [round(value, 12) for value in theta])
print("exact by hand      :", [str(F(5, 3)), "2"], "=", [round(5 / 3, 12), 2.0])
residual = [target - (theta[0] + theta[1] * value) for value, target in zip(x, y)]
print("residuals          :", [round(r, 12) for r in residual])
print("sum, x . residuals :", round(sum(residual), 12) + 0.0, round(dot(x, residual), 12) + 0.0)
eps = 1e-8
for label, columns in [
    ("equal directions", [[1, 1, 1], [2, 2, 2]]),
    ("third is the sum", [[1, eps, 0], [1, 0, eps], [2, eps, eps]]),
    ("independent but below tolerance", [[1, 0], [1, 1e-14]]),
]:
    try:
        thin_qr(columns)
        print(label, "-> accepted")
    except ValueError as e:
        print(label, "-> ValueError:", e)
```
<!-- out:027-21 -->
```text
theta from QR      : [1.666666666667, 2.0]
exact by hand      : ['5/3', '2'] = [1.666666666667, 2.0]
residuals          : [0.123456789005, -0.666666666667, 0.123456789005]
sum, x . residuals : 0.0 0.0
equal directions -> ValueError: column 2 is numerically dependent at the chosen tolerance
third is the sum -> ValueError: column 3 is numerically dependent at the chosen tolerance
independent but below tolerance -> ValueError: column 2 is numerically dependent at the chosen tolerance
```

- `thin_qr` uses two passes of modified Gram–Schmidt. Each `correction = dot(q, u)` uses the current remainder. The first pass removes the earlier directions; the second removes components left by rounding. This second pass is **reorthogonalization**. `R[i][j] += correction` adds each removed coefficient to the same entry of `R`, preserving the reconstruction of the original column to rounding. After both passes the code computes `R[j][j] = ‖u_j‖` and compares it with `tolerance` times `‖a_j‖`. The relative test measures the remainder against its column's size. It is a numerical decision and can still be affected by rounding or extreme scaling.
- `back_substitute(R, c)` runs `i` from the last row to the first: `range(n - 1, -1, -1)` counts `n−1, n−2, ..., 0`. `known` is the part of row `i` that uses already-solved unknowns; it is moved to the right side, and the result is divided by the diagonal entry.
- `least_squares_qr` joins them: factor, form `c = Qᵀy` as a list of dot products, back-substitute.
- The output rounds `θ` to `(1.666666666667, 2.0)` and rounds the residuals to the displayed decimals. These agree with `(5/3, 2)` and `(1/3, −2/3, 1/3)` from Problem 2 at that precision. Both orthogonality sums round to zero at 12 places (the `+ 0.0` in the code turns a float "negative zero" into `0.0` for printing).
- The first two test inputs are exactly dependent and are rejected. The third is independent but has a remainder below the threshold, so it is rejected too. This demonstrates the difference between exact and numerical dependence.
- Why the second pass matters: with `eps = 1e-8`, the third column `(2, eps, eps)` is exactly the sum of `(1, eps, 0)` and `(1, 0, eps)`. The old classical loop computed identical second and third unit vectors, yet its third diagonal entry was about `1.4142 × 10⁻⁸`, above the threshold of about `2 × 10⁻¹²`. It accepted that column. With target `(0, 0, 1)` it returned SSE 1. The true minimum is `1/(2 + eps²) ≈ 1/2`: `(eps, −1, −1)` is perpendicular to the two independent columns, so projection onto that residual direction has squared length `((eps, −1, −1)·(0, 0, 1))²/(eps² + 1 + 1)`. The two-pass loop rejects column 3 on this input. This is a checked repair of that failure, not a guarantee for arbitrary floating-point inputs; use the library solver for research fits.

### Problem 6 (connects to machine learning)

A least-squares probe. You have 200 activation vectors of width 8 and a scalar property per vector. (a) Fit a probe with an intercept and report how much of the property's variation it removes. (b) Fit the same probe to random labels. (c) Fit a probe with 31 columns to 20 rows of random labels. What does each result say about reading probe scores?

**Solution.** For nonconstant targets, the "share of variation removed" is `1 − SSE/‖y − mean(y)‖²`: 0 means the probe does no better than predicting the mean, 1 means a perfect fit on the rows used for fitting. For constant targets the denominator is zero, so the ratio is undefined even for a perfect fit (`1 − 0/0`). Report the SSE and mark the share as undefined. The code uses `nan` ("not a number") for this undefined ratio.

<!-- run:027-22 -->
```python
import numpy as np

rng = np.random.default_rng(0)

def fit_and_score(X, y):
    """Least-squares weights and share removed; share is nan if total variation is zero."""
    weights, _, rank, _ = np.linalg.lstsq(X, y)
    residual = y - X @ weights
    total = float(np.sum((y - y.mean()) ** 2))
    share = float("nan") if total == 0.0 else 1.0 - float(residual @ residual) / total
    return weights, residual, share, int(rank)

n, d = 200, 8
activations = rng.normal(size=(n, d))                 # stand-in for n residual-stream vectors of width d
planted = np.array([0.0, 2.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0])
feature = activations @ planted + 0.5 * rng.normal(size=n)      # a property that IS linearly present
X = np.column_stack([np.ones(n), activations])        # a column of ones for the intercept

weights, residual, share, rank = fit_and_score(X, feature)
print("probe weights:", np.round(weights, 2))
print("share of variation removed on the fitting rows:", round(share, 3))
print("largest |X^T residual|, below 1e-9:", bool(np.max(np.abs(X.T @ residual)) < 1e-9))

random_labels = rng.normal(size=n)                    # a property that is NOT present at all
_, _, share_random, _ = fit_and_score(X, random_labels)
print("same probe, random labels, share removed:", round(share_random, 3))

wide = np.column_stack([np.ones(20), rng.normal(size=(20, 30))])     # 20 rows, 31 columns
labels_wide = rng.normal(size=20)
_, residual_wide, share_wide, rank_wide = fit_and_score(wide, labels_wide)
print("20 rows, 31 columns, random labels: rank", rank_wide, " share removed:", round(share_wide, 3))

_, residual_constant, share_constant, _ = fit_and_score(np.ones((3, 1)), np.zeros(3))
print("constant targets: SSE", float(residual_constant @ residual_constant), " share removed:", share_constant)
```
<!-- out:027-22 -->
```text
probe weights: [-0.06  0.02  2.04 -0.04 -0.05 -0.97 -0.02  0.02 -0.01]
share of variation removed on the fitting rows: 0.944
largest |X^T residual|, below 1e-9: True
same probe, random labels, share removed: 0.026
20 rows, 31 columns, random labels: rank 20  share removed: 1.0
constant targets: SSE 0.0  share removed: nan
```

- `rng = np.random.default_rng(0)` creates a random-number generator with the fixed seed 0, so the run is repeatable.
- `fit_and_score(X, y)` calls `np.linalg.lstsq`, computes the residual, and returns the weights, the residual, the share removed and the rank. It checks `total == 0.0` before dividing; the constant-target check prints SSE `0.0` and share `nan`.
- `activations` is a 200-by-8 array of random numbers that stands in for residual-stream vectors. `planted` is a direction with weight 2 on coordinate 2 and −1 on coordinate 5 (counting from 1). `feature` is the property: the planted combination plus noise of size 0.5. `X` adds the column of ones.
- (a) The probe weights print as `-0.06, 0.02, 2.04, -0.04, -0.05, -0.97, ...`: the intercept is near 0, and the weights near `2` and `−1` sit where they were planted. The share removed is `0.944`. The line after it reports the diagnostic `Xᵀr ≈ 0` at the stated absolute tolerance; the earlier scale counterexample explains its limits.
- (b) With random labels the same probe removes `0.026`: close to nothing, as it should be. It is not exactly zero: with 9 columns, least squares always finds a little chance alignment.
- (c) With 20 rows and 31 columns the rank is 20, equal to the number of rows, so the column space is all of `ℝ²⁰`: *every* label vector is reachable. The share removed is `1.0` for pure noise labels.

What each result says. (a) A high score with recovered weights is what a real, linearly present property looks like. (b) A baseline on random labels is needed to know what "nothing" scores. (c) When the probe has as many free directions as there are examples, a perfect score is guaranteed by counting dimensions and carries no information about the model. This is the column-space fact of the least-squares section: if `col(A)` is the whole output space, the residual is zero for any `y`. Control tasks (Hewitt and Liang, in Sources) and held-out data are the standard protections; chapter 20 of the main tutorial holds out 30 % of its examples for that reason.

### Problem 7 (hard: the projection matrix without an orthonormal basis)

For a matrix `A` with independent columns, show that `H = A(AᵀA)⁻¹Aᵀ` is the projection matrix onto `col(A)`, that is, `H = QQᵀ` for the `Q` of a QR factorization of `A`. Then compute `H` for the three-observation design matrix by hand and compare it with the `P` of the projection section.

**Solution.** The proof.

1. `A = QR` with `QᵀQ = I` and `R` square, upper triangular, invertible. (QR section; independent columns.)
2. `AᵀA = RᵀQᵀQR = RᵀR`. (Substitute; `QᵀQ = I`.)
3. `(AᵀA)⁻¹ = (RᵀR)⁻¹ = R⁻¹(Rᵀ)⁻¹`. (The inverse of a product is the product of the inverses in the opposite order.)
4. `H = (QR)·R⁻¹(Rᵀ)⁻¹·(QR)ᵀ = Q(RR⁻¹)((Rᵀ)⁻¹Rᵀ)Qᵀ`. (Substitute; transpose of a product; regroup.)
5. `RR⁻¹ = I` and `(Rᵀ)⁻¹Rᵀ = I`, so `H = QQᵀ`.

Another way to see it: for any `y`, `Hy = A[(AᵀA)⁻¹Aᵀy] = Aθ` with `θ` the least-squares solution, so `Hy` is the fitted output, which is the projection. `H` is often called the **hat matrix**, because it turns `y` into `ŷ`.

The computation, for `A = [[1, 0], [1, 1], [1, 2]]`.

1. `AᵀA = [[3, 3], [3, 5]]`. Its determinant is `3·5 − 3·3 = 6`.
2. The inverse of a 2-by-2 matrix `[[a, b], [c, d]]` with nonzero determinant is `(1/(ad − bc))·[[d, −b], [−c, a]]`. So `(AᵀA)⁻¹ = (1/6)[[5, −3], [−3, 3]] = [[5/6, −1/2], [−1/2, 1/2]]`. Check one entry of the product: `3·(5/6) + 3·(−1/2) = 5/2 − 3/2 = 1`.
3. `A(AᵀA)⁻¹`, row by row. Row `(1, 0)`: `(5/6, −1/2)`. Row `(1, 1)`: `(5/6 − 1/2, −1/2 + 1/2) = (1/3, 0)`. Row `(1, 2)`: `(5/6 − 1, −1/2 + 1) = (−1/6, 1/2)`.
4. Multiply by `Aᵀ = [[1, 1, 1], [0, 1, 2]]`. A row `(u, v)` times `Aᵀ` is `(u, u + v, u + 2v)`. Row 1: `(5/6, 5/6 − 1/2, 5/6 − 1) = (5/6, 1/3, −1/6)`. Row 2: `(1/3, 1/3, 1/3)`. Row 3: `(−1/6, −1/6 + 1/2, −1/6 + 1) = (−1/6, 1/3, 5/6)`.
5. `H = [[5/6, 1/3, −1/6], [1/3, 1/3, 1/3], [−1/6, 1/3, 5/6]]`, entry for entry the matrix `P = q₁q₁ᵀ + q₂q₂ᵀ` computed in the projection section.

<!-- run:027-23 -->
```python
from fractions import Fraction as F

def transpose(A):
    return [list(row) for row in zip(*A)]

def matmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]

A = [[1, 0], [1, 1], [1, 2]]
At = transpose(A)
G = matmul(At, A)                                    # [[3, 3], [3, 5]]
det = G[0][0] * G[1][1] - G[0][1] * G[1][0]
G_inverse = [[F(G[1][1], det), F(-G[0][1], det)], [F(-G[1][0], det), F(G[0][0], det)]]
print("det(A^T A) =", det)
print("(A^T A)^-1 =", [[str(entry) for entry in row] for row in G_inverse])
H = matmul(matmul(A, G_inverse), At)
print("H = A (A^T A)^-1 A^T =")
for row in H:
    print("   ", "  ".join(f"{str(entry):>5}" for entry in row))
P = [[F(5, 6), F(1, 3), F(-1, 6)], [F(1, 3), F(1, 3), F(1, 3)], [F(-1, 6), F(1, 3), F(5, 6)]]
print("H equals Q Q^T from the orthonormal basis:", H == P)
print("H y =", [str(sum(H[i][j] * [1, 2, 2][j] for j in range(3))) for i in range(3)])
```
<!-- out:027-23 -->
```text
det(A^T A) = 6
(A^T A)^-1 = [['5/6', '-1/2'], ['-1/2', '1/2']]
H = A (A^T A)^-1 A^T =
      5/6    1/3   -1/6
      1/3    1/3    1/3
     -1/6    1/3    5/6
H equals Q Q^T from the orthonormal basis: True
H y = ['7/6', '5/3', '13/6']
```

The program repeats steps 1 to 5 in exact fractions and prints `True` for the comparison with `P`, and `H y = (7/6, 5/3, 13/6)`. The diagonal entries `5/6, 1/3, 5/6` have a use of their own: entry `H_ii` says how strongly observation `i`'s own target pulls its own fitted value. The two end points (`x = 0` and `x = 2`) have the larger value `5/6`; the middle point has `1/3`. Points at the ends of the input range control a fitted line more than points in the middle.

## Notebook

The companion notebook is [pq027_orthogonality_least_squares_and_qr.ipynb](../../../notebooks/prereq_steps/pq027_orthogonality_least_squares_and_qr.ipynb). It follows this lesson in order: orthogonality and Pythagoras, projection onto a line and a plane, the projection matrix, the normal equations, the three-observation fit, Gram–Schmidt and QR, and the floating-point experiment. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the vector to project, the direction, the data points of the line fit, the columns given to Gram–Schmidt, and `eps` in the stability experiment. It redraws the lesson's five figures with the same code, adds a projection plot and a line-fit plot that redraw themselves from your numbers, and ends with five "Try it" exercises, each with a worked answer cell that runs. Its source of truth is the paired file `pq027_orthogonality_least_squares_and_qr.py` beside it.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page.

**Primary sources**

1. NumPy Developers, "`numpy.linalg.lstsq`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html>, accessed 2026-12-08. States "Return the least-squares solution to a linear matrix equation", that "If there are multiple minimizing solutions, the one with the smallest 2-norm ‖x‖ is returned", and the four return values (solution, "Sums of squared residuals", "Rank of matrix a", "Singular values of a"). Used in the step-by-step parts on the normal equations (dependent columns) and on the line fit, and in Problem 6.
2. NumPy Developers, "`numpy.linalg.qr`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.qr.html>, accessed 2026-12-08. States that it factors "the matrix a as qr, where q is orthonormal and r is upper-triangular", that the default mode is `'reduced'` with shapes `(…, M, K)` and `(…, K, N)`, and that "This is an interface to the LAPACK routines dgeqrf, zgeqrf, dorgqr, and zungqr", with Householder reflectors named in the description of the raw mode. The page makes no statement about the signs of the factors. Used in the Gram–Schmidt and QR parts.
3. NumPy Developers, "`numpy.linalg.solve`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html>, accessed 2026-12-08. States that `LinAlgError` is raised "If a is singular or not square". Used for the singular Gram matrix.
4. NumPy Developers, "`numpy.linalg.inv`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.inv.html>, accessed 2026-12-08. States "If a is detected to be singular, a LinAlgError is raised. If a is ill-conditioned, a LinAlgError may or may not be raised, and results may be inaccurate due to floating-point errors." Used for the common mistakes about inverting `AᵀA`.
5. NumPy Developers, "`numpy.linalg.matrix_rank`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html>, accessed 2026-12-08. States "Rank of the array is the number of singular values of the array that are greater than tol." Used where the rank of `A` and of the stored `AᵀA` are compared.
6. Python Software Foundation, "`fractions` — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. States that the module "provides support for rational number arithmetic" and that `Fraction(numerator, denominator)` "returns a new Fraction instance with a value equal to numerator/denominator". Used in every exact snippet.
7. Python Software Foundation, "`sys` — System-specific parameters and functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/sys.html>, accessed 2026-12-08. Defines `sys.float_info.epsilon` as the "difference between 1.0 and the least value greater than 1.0 that is representable as a float". Used for the statement that `1 + 10⁻¹⁶` rounds to 1 (also confirmed by the run in the QR part). The value `1.1e−16` drawn in the figure is half of that epsilon.
8. SymPy Development Team, "Matrices", SymPy 1.14.0 documentation, <https://docs.sympy.org/latest/tutorials/intro-tutorial/matrices.html>, accessed 2026-12-08. States "To make a matrix in SymPy, use the Matrix object." Used in the exact Gram–Schmidt snippet.
9. G. Strang, *18.06SC Linear Algebra*, MIT OpenCourseWare, Fall 2011, Unit II "Least Squares, Determinants and Eigenvalues", <https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/least-squares-determinants-and-eigenvalues/>, accessed 2026-12-08. The unit lists the sessions "Orthogonal Vectors and Subspaces", "Projections onto Subspaces", "Projection Matrices and Least Squares" and "Orthogonal Matrices and Gram-Schmidt". The standard course treatment of the mathematics of this lesson (projection, normal equations, `A = QR`).
10. J. Hewitt and P. Liang, "Designing and Interpreting Probes with Control Tasks", arXiv:1909.03368 (EMNLP 2019), <https://arxiv.org/abs/1909.03368>, accessed 2026-12-08. The abstract proposes "control tasks, which associate word types with random outputs". Used in Problem 6.
11. G. Alain and Y. Bengio, "Understanding intermediate layers using linear classifier probes", arXiv:1610.01644 (submitted 5 October 2016), <https://arxiv.org/abs/1610.01644>, accessed 2026-12-08. The abstract says "We use linear classifiers, which we refer to as 'probes', trained entirely independently of the model itself." Used for the term "linear probe".

**Secondary sources to expand with**

- Wikipedia, "Gram–Schmidt process", <https://en.wikipedia.org/wiki/Gram%E2%80%93Schmidt_process>: the names behind the method (Jørgen Pedersen Gram and Erhard Schmidt), and a section on numerical stability that says the computed vectors are "often not quite orthogonal, due to rounding errors", that the modified version "introduces smaller errors in finite-precision arithmetic", and that "algorithms using Householder transformations are more stable".
- M. P. Deisenroth, A. A. Faisal and C. S. Ong, *Mathematics for Machine Learning*, Cambridge University Press, 2020, <https://mml-book.github.io/>: chapter 3 "Analytic Geometry" and chapter 9 "Linear Regression" give the same material with a machine-learning reader in mind. (The book's page and its chapter list were opened; the PDF was too large for the tool used to read it, so no section number is cited.)
- The main tutorial of this repository, [chapter 17](../../../tutorial/17_linear_algebra_deeper.md) and [chapter 20](../../../tutorial/20_inside_a_trained_transformer.md): the same ideas measured on GPT-2.

**Unverified**

- L. N. Trefethen and D. Bau, *Numerical Linear Algebra* (SIAM, 1997) is the textbook usually recommended for classical against modified Gram–Schmidt, Householder QR and the stability of least-squares methods. Its publisher page refused the request, so nothing in this lesson is cited from it.
- The growth rates read from the stability figure and from the investigation (about `1/ε²` for classical Gram–Schmidt and for the normal equations, about `1/ε` for modified Gram–Schmidt and QR) are observations from the runs in this lesson. They are not proved here and are not quoted from a source.
