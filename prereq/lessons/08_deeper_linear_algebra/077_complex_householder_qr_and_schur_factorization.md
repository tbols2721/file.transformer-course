# 077 Complex Householder QR and Schur factorization

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. The added parts use their own small examples, the vector `(4i, 3)` and the matrices `[[4i, 1], [3, i]]` and `[[4, −1], [2, 1]]`, so that you work each idea twice: once in the original text's numbers and once in new ones.

## Prerequisites

[075 complex inner products and normal spectra](075_complex_inner_products_normal_spectra_and_eigenpair_residuals.md) supplies the conjugated inner product, adjoints, unitary completion and matrix norms. [067 real Householder QR](067_numerical_orthogonality_householder_qr_and_least_squares.md) supplies the elimination idea and the separation between exact and computed reflectors. [065 determinants](065_determinants_from_multilinearity.md) already works over both R and C. [066 complex roots and eigenvalue existence](066_complex_roots_factorization_and_eigenvalues.md) supplies a complex eigenvector for a nonempty square matrix; we reuse its existence theorem rather than prove the fundamental theorem of algebra again. [063 rounding](../07_scientific_python/063_floating_point_rounding_and_error.md) and [064 numerical contracts](../07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md) supply the arithmetic and ownership distinctions needed at the end.

This chapter constructs exact complex QR and proves exact Schur existence. A QR factorization changes the coordinates of the output of a rectangular matrix. A Schur factorization changes the same square basis on both sides. Neither construction below is a released numerical eigensolver. Computed QR iteration, convergence, deflation and a numerical Schur project are separate work.

## Learning goals

Build a complex Householder reflector from its algebra, including a zero vector and a zero leading coordinate. Accumulate exact full and thin QR with the correct product order. Separate the reflector's complex diagonal target from a later unitary phase adjustment. Explain what dimensions and rank deficiency do to thin factors.

Then triangularize any complex square matrix using an eigenvector and induction. Explain why upper triangular entries encode eigenvalues but individual Schur vectors need not be eigenvectors. Prove that normal or Hermitian matrices lose the upper triangular coupling. Finally, understand why a real Schur form may need 2-by-2 diagonal blocks.

## Mental model

A unitary transformation preserves complex lengths. A Householder transformation reverses one **complex** line and fixes its complex orthogonal complement. It is an algebraic reflector; when viewed as a real transformation it reverses two real directions, so the ordinary picture of one real mirror is incomplete. Schur coordinates organize a nested list of invariant subspaces. Off-diagonal coupling records how a later coordinate can feed an earlier one.

## Speaking the language

| Notation | Spoken reading | Meaning and shape |
| --- | --- | --- |
| z̄, \|z\| | “z bar”, “modulus of z” | Conjugate and nonnegative modulus of a complex scalar |
| x*, A* | “x star”, “A adjoint” | Conjugate transpose; x* is a row for a column x |
| x*y | “x star y” | Σ conjugate(x_j)y_j; the first slot is conjugated |
| \|\|x\|\|₂ | “two norm of x” | sqrt(x*x), a nonnegative real length |
| e_j | “e sub j” | Coordinate column with a one in position j |
| p=phase(z) | “p equals phase of z” | z/\|z\| for z≠0; our declared zero choice is 1 |
| rho, alpha, v | “rho”, “alpha”, “v” | Length, target scalar, reflector-defining column |
| H=I−2vv*/(v*v) | “H equals identity minus twice v v star over v star v” | Square reflector, defined only when v≠0 |
| Ĥ_j | “H hat sub j” | Reflector embedded in the trailing coordinates of an m-by-m matrix |
| k=min(m,n) | “k equals the minimum of m and n” | Number of QR elimination stages and thin columns |
| Q_f, R_f | “Q full”, “R full” | Shapes m-by-m and m-by-n in full QR |
| Q_t, R_t | “Q thin”, “R thin” | Shapes m-by-k and k-by-n in thin QR |
| D* | “D star” | Adjoint of a unitary diagonal phase matrix |
| A=QTQ* | “A equals Q T Q star” | Unitary similarity, with square Q and upper triangular T |
| lambda_j | “lambda sub j” | jth diagonal entry of a Schur form, an eigenvalue with multiplicity |
| F_j=span(q_1,...,q_j) | “F sub j is the span of the first j q columns” | Leading subspace of a Schur basis |
| χ_A(t)=det(tI−A) | “chi sub A of t” | Characteristic polynomial; t is a scalar variable |
| trace(A) | “trace of A” | Sum of square A's diagonal entries |
| \|\|M\|\|F | “Frobenius norm of M” | sqrt of the sum of all squared entry moduli |
| diag(B,C) | “block diagonal B and C” | B and C on the diagonal and zero off-diagonal blocks |

The letter rho here denotes a vector length in the reflector construction, not a Rayleigh quotient. Alpha is the reflector's **target**, while p is its unit-modulus phase. Scalar complex numbers have no ordering that makes “positive complex alpha” meaningful. The optional positive QR diagonal will be real and nonnegative.

## Translation practice

An m-by-n matrix R is **upper trapezoidal** when r_ij=0 for i>j. This condition makes sense for tall and wide matrices. A square upper trapezoidal matrix is **upper triangular**. Indices in this lesson start at 1. Products act on a column from right to left.

## Construct the complex reflector

Let x∈C^s, where s≥1. If x=0, choose H=I_s and alpha=0. No normalization or division occurs. The identity maps x to alpha e_1, preserves length and is Hermitian and unitary. A nonzero auxiliary direction is unnecessary in this branch.

Now assume x≠0. Define

`rho=||x||₂>0`,

`p=x_1/|x_1|` if x_1≠0, and `p=1` if x_1=0,

`alpha=−p rho`, and `v=x−alpha e_1=x+p rho e_1`.

Then |p|=1, |alpha|=rho and x_1=p|x_1|, including the zero case. The leading entry is

`v_1=p(|x_1|+rho)`.

It is nonzero, so v is nonzero. Its modulus is |x_1|+rho. The leading summands have the same phase; they do not subtract nearly equal magnitudes. This is the complex version of the cancellation-avoiding real sign choice.

Conjugation is essential in the next calculation:

`v*x=x*x−conjugate(alpha)x_1`

`=rho²+conjugate(p)rho p|x_1|=rho(rho+|x_1|)`.

Similarly,

`v*v=x*x+|alpha|²−conjugate(alpha)x_1−alpha conjugate(x_1)`

`=2rho(rho+|x_1|)>0`.

Consequently `2(v*x)/(v*v)=1`. Define

`P=vv*/(v*v)` and `H=I_s−2P`.

Because v*v is a positive real scalar, P*=P. Associativity and the scalar inner product give

`P²=v(v*v)v*/(v*v)²=P`.

Thus H*=H and

`H*H=H²=I−4P+4P²=I`.

So H is both Hermitian and unitary. Applying it to x yields

`Hx=x−v[2(v*x)/(v*v)]=x−v=alpha e_1`.

This proves annihilation and length preservation without assuming a real leading entry. If w=v/||v||, then P=ww*, H=I−2ww*. The normalization is exact in this alternative formula. It is not permission to treat a rounded normalized vector as exactly unit length.

For any y with v*y=0, Hy=y. For y=v, Hv=−v. Complete v/||v|| to a unitary basis using 075; H in that basis is diag(−1,1,...,1). Its determinant is −1, including s=1. This geometric description refers to a complex line and its complex orthogonal complement.

### Zero leading entry, one dimension and a wrong real target

When x_1=0 but x≠0, our choice p=1 gives alpha=−rho and v_1=rho. Any unit-modulus choice for p would still satisfy the displayed identities; declaring one choice makes the construction unambiguous.

When s=1 and x≠0, v spans the whole scalar space, P=1 and H=−1. Hence Hx=−x=−p|x|=alpha. For scalar x=i, a Hermitian unitary scalar is only 1 or −1. Neither maps i to the real target −1. The real sign rule cannot simply be reused with a complex x.

If one nevertheless chooses alpha=−1 for x=i, then v=1+i and H=1−2|v|²/|v|²=−1. It sends x to −i, not to the proposed −1. The reflector algebra remains unitary; the target and annihilation reasoning are wrong. A unitary **phase** transformation can turn a complex diagonal into a positive real one, but that is a separate operation.

### Worked reflector: x=(3i,4)

Here rho=5, p=i, alpha=−5i and v=(8i,4). Direct multiplication gives

`v*v=80`, and `vv*=[[64,32i],[-32i,16]]`.

Therefore

`H=[[-3/5,−4i/5],[4i/5,3/5]]`.

Its adjoint equals itself. Its ordinary transpose does not. Multiplication gives

`Hx=((−3/5)(3i)+(−4i/5)4, (4i/5)(3i)+(3/5)4)=(−5i,0)`.

Also H²=I: each diagonal entry is 9/25+16/25=1, and each off-diagonal entry cancels. The squared length of both x and Hx is 25. Ordinary transposes would replace squared moduli by expressions involving i² and would destroy these length calculations.

### Step by step: building the complex reflector on a vector with two entries

The original section builds the reflector in general and proves its properties. This part does four things in order: it recalls the complex-number arithmetic that every later line uses, it builds a reflector for a real vector where a picture is possible, it builds one for a complex vector by hand, and it runs the same construction in Python three ways.

#### The four operations on complex numbers that this lesson uses

[Lesson 018](../02_algebra/018_complex_numbers_and_rotations.md) teaches complex numbers, and [lesson 075](075_complex_inner_products_normal_spectra_and_eigenpair_residuals.md) teaches the complex inner product. Here is what you need from them, on one number, `z = 3 + 4i`.

**Say it aloud.**

- `i` is "i", the number whose square is minus one. Python writes it `1j`, and writes `4i` as `4j`.
- `z̄` is "z bar" or "the conjugate of z". By meaning: "the same number with the sign of its imaginary part changed". The conjugate of `3 + 4i` is `3 − 4i`.
- `|z|` is "the modulus of z". By meaning: "the distance of z from zero in the complex plane". It is a real number and never negative.
- `z/|z|` is "the phase of z". By meaning: "the number of modulus one that points the same way as z". The original text names it `p`. Other books call it the sign of `z`, or write it `e^{iθ}`.
- `x*` is "x star" or "x adjoint". By meaning: "turn the column x into a row and conjugate every entry".
- `x*y` is "x star y". By meaning: "conjugate each entry of x, multiply by the matching entry of y, add". The result is one complex number.

**How to think about it.**

1. *What kind of object is each one?* `z̄` is a complex number. `|z|` is a real number, zero or positive. `z/|z|` is a complex number of modulus exactly one, and it exists only when `z` is not zero. `x*y` is a complex number. `x*x` is a real number, zero or positive.
2. *Why is the conjugate there at all?* Because squaring a complex number does not give its size. `i·i = −1`, and a length cannot have a negative square. The product `z̄·z` does give the size squared: for `z = a + bi` it is `a² + b²`.
3. *What would break it?* Forgetting the conjugate. Every formula in this lesson that contains a star turns wrong, and often meaningless, if the star is read as "transpose" only. The common-mistake block below shows a nonzero vector whose "length squared" comes out as zero.
4. *What is it not saying?* A complex number has no sign. "Positive" and "negative" are words for real numbers. That is why the reflector's target cannot be chosen by a sign rule and needs the phase.

**By hand, every step.** For `z = 3 + 4i`:

1. Conjugate: change the sign of the imaginary part. `z̄ = 3 − 4i`.
2. `z̄·z = (3 − 4i)(3 + 4i)`. Multiply out four products: `3·3 = 9`; `3·4i = 12i`; `(−4i)·3 = −12i`; `(−4i)(4i) = −16i²`.
3. Use `i² = −1`: `−16i² = +16`.
4. Add: `9 + 12i − 12i + 16 = 25`. The imaginary parts cancel. (This is why `z̄z` is real.)
5. Modulus: `|z| = sqrt(25) = 5`.
6. Phase: `z/|z| = (3 + 4i)/5 = 3/5 + (4/5)i`. Check that its modulus is one: `(3/5)² + (4/5)² = 9/25 + 16/25 = 1`.

For the pure imaginary number `4i`: its conjugate is `−4i`; its modulus is `sqrt(0² + 4²) = 4`; its phase is `4i/4 = i`.

For a vector, `x = (4i, 3)`:

1. `x*x` conjugates the first copy: `conj(4i)·4i + conj(3)·3`.
2. `conj(4i)·4i = (−4i)(4i) = −16i² = 16`.
3. `conj(3)·3 = 3·3 = 9`. (A real number is its own conjugate.)
4. `x*x = 16 + 9 = 25`, so the length is `||x||₂ = 5`.

Without the conjugate the first product would be `(4i)(4i) = 16i² = −16`, and the "length squared" would be `−16 + 9 = −7`. That number is not a length of anything.

#### First a real vector, where the reflector is a mirror you can draw

Before the complex case, do the same construction on the real vector `x = (3, 4)`. Every formula is the same, the conjugates do nothing to real numbers, and the phase of a real number is `+1` or `−1`. [Lesson 067](067_numerical_orthogonality_householder_qr_and_least_squares.md) does this case; it is repeated here so that nothing is assumed.

**Say it aloud.** Read `H x = alpha e_1` as "H times x equals alpha times e one". By meaning: "the matrix H sends the vector x to a vector that has one nonzero entry, the first, and that entry is alpha." Read `H = I − 2vv*/(v*v)` as "H equals the identity minus two v v star over v star v". By meaning: "to apply H to a vector, find how much of the vector lies along v, and subtract that part twice." Subtracting it once would remove it; subtracting it twice reverses it.

**How to think about it.**

1. *What is the goal?* To turn a column with several nonzero entries into a column with one nonzero entry, without changing its length. QR needs this once per column.
2. *What must alpha be?* The length cannot change, so `|alpha|` must equal the length of `x`. Only the direction of `alpha` is free.
3. *Why is v equal to x minus the target?* A mirror that swaps two points of equal length is perpendicular to the segment that joins them. The segment from the target `alpha e_1` to `x` is `x − alpha e_1`. That is `v`.
4. *Which of the two possible targets?* For a real `x`, both `+5` and `−5` have the right length. The construction takes the one on the opposite side from `x_1`, so that `v_1 = x_1 − alpha` adds two numbers of the same sign. Subtracting two nearly equal numbers loses digits on a computer; adding two numbers of the same sign does not.

**By hand, every step.** `x = (3, 4)`.

1. Length: `rho = sqrt(3² + 4²) = sqrt(25) = 5`.
2. Phase of the leading entry: `x_1 = 3` is positive, so `p = 3/|3| = 1`.
3. Target: `alpha = −p·rho = −5`. The target vector is `alpha e_1 = (−5, 0)`.
4. Reflector vector: `v = x − alpha e_1 = (3 − (−5), 4 − 0) = (8, 4)`.
5. `v*v = 8·8 + 4·4 = 64 + 16 = 80`.
6. `v*x = 8·3 + 4·4 = 24 + 16 = 40`.
7. The scalar in the formula: `2(v*x)/(v*v) = 2·40/80 = 1`.
8. Apply: `H x = x − v·1 = (3 − 8, 4 − 4) = (−5, 0)`. This is the target.
9. The matrix itself. `vv*` is the column `v` times the row `v*`, a 2 by 2 table whose entry in row i, column j is `v_i·conj(v_j)`: `[[8·8, 8·4], [4·8, 4·4]] = [[64, 32], [32, 16]]`.
10. `2vv*/(v*v) = [[64, 32], [32, 16]]·(2/80) = [[64, 32], [32, 16]]/40 = [[8/5, 4/5], [4/5, 2/5]]`.
11. `H = I − that = [[1 − 8/5, −4/5], [−4/5, 1 − 2/5]] = [[−3/5, −4/5], [−4/5, 3/5]]`.
12. Check with the matrix: first entry of `Hx` is `(−3/5)·3 + (−4/5)·4 = −9/5 − 16/5 = −25/5 = −5`; second is `(−4/5)·3 + (3/5)·4 = −12/5 + 12/5 = 0`.

Two more facts to see with numbers. The vector `y = (−1, 2)` is perpendicular to `v`: `8·(−1) + 4·2 = 0`. So `H y = y − v·0 = y`: the mirror leaves it where it is. And `H v = v − v·2(v*v)/(v*v) = v − 2v = −v`: the direction of `v` is reversed.

**In Python, line by line.** Exact fractions, standard library only.

<!-- run:077-01 -->
```python
from fractions import Fraction

x = [Fraction(3), Fraction(4)]                 # a real vector first: no conjugates needed yet

rho = Fraction(5)                              # length: sqrt(3*3 + 4*4) = sqrt(25) = 5
alpha = -rho                                   # target: opposite in sign to x[0], same length as x
v = [x[0] - alpha, x[1]]                       # v = x - alpha * e1
vv = v[0] * v[0] + v[1] * v[1]                 # v.v
vx = v[0] * x[0] + v[1] * x[1]                 # v.x
print("v =", [str(e) for e in v], "  v.v =", vv, "  v.x =", vx, "  2 (v.x)/(v.v) =", 2 * vx / vv)

H = [[(1 if i == j else 0) - 2 * v[i] * v[j] / vv for j in range(2)] for i in range(2)]
print("H =", [[str(e) for e in row] for row in H])

Hx = [H[0][0] * x[0] + H[0][1] * x[1], H[1][0] * x[0] + H[1][1] * x[1]]
print("H x =", [str(e) for e in Hx])

HH = [[H[i][0] * H[0][j] + H[i][1] * H[1][j] for j in range(2)] for i in range(2)]
print("H H =", [[str(e) for e in row] for row in HH])

y = [Fraction(-1), Fraction(2)]                # a vector perpendicular to v: v.y = -8 + 8 = 0
Hy = [H[0][0] * y[0] + H[0][1] * y[1], H[1][0] * y[0] + H[1][1] * y[1]]
print("v.y =", v[0] * y[0] + v[1] * y[1], "  H y =", [str(e) for e in Hy], " (unchanged)")
Hv = [H[0][0] * v[0] + H[0][1] * v[1], H[1][0] * v[0] + H[1][1] * v[1]]
print("H v =", [str(e) for e in Hv], " (reversed)")
```
<!-- out:077-01 -->
```text
v = ['8', '4']   v.v = 80   v.x = 40   2 (v.x)/(v.v) = 1
H = [['-3/5', '-4/5'], ['-4/5', '3/5']]
H x = ['-5', '0']
H H = [['1', '0'], ['0', '1']]
v.y = 0   H y = ['-1', '2']  (unchanged)
H v = ['-8', '-4']  (reversed)
```

Line by line. `Fraction(3)` is the exact number 3; arithmetic on fractions never rounds. `rho` is typed in, because the square root of 25 is 5 and `Fraction` has no square root. `alpha = -rho` is the real sign rule for a positive leading entry. The line that builds `H` reads: entry (i, j) is 1 on the diagonal and 0 off it, minus `2 v_i v_j / (v·v)`. The next line multiplies `H` by `x`, row by row. `HH` is the product of `H` with itself, and it prints the identity: applying a mirror twice puts everything back. The last four lines apply `H` to a vector perpendicular to `v`, which does not move, and to `v` itself, which changes sign.

**Picture.**

![A real Householder reflection in the plane: the vector x equals (3, 4), a dashed mirror line through the origin, the image H x equals (−5, 0) on the horizontal axis, and the dotted vector v from H x to x, which crosses the mirror at a right angle.](../../figures/077_real_reflector.png)

Look first at the solid blue arrow: it is `x = (3, 4)`. The grey circle holds every vector of length 5; `H` can only move `x` to another point of this circle, because it keeps lengths. The dashed red arrow is `H x = (−5, 0)`: on the circle and on the horizontal axis, so its second entry is zero. The dotted green arrow from `H x` to `x` is `v = (8, 4)`. The dashed grey line is the mirror: it passes through the origin and meets `v` at a right angle, halfway along it. Conclude: `v` is the direction that the reflector reverses, and everything perpendicular to `v` stays fixed.

#### Now a complex vector: x = (4i, 3)

The original text works `x = (3i, 4)`. Here is a different vector, done slowly, so that you have two.

**Say it aloud.** Read `rho = ||x||₂` as "rho equals the two-norm of x": the length. Read `p = x_1/|x_1|` as "p equals x one over the modulus of x one": the phase of the leading entry. Read `alpha = −p rho` as "alpha equals minus p times rho". By meaning: "the target has the length of the whole vector and points exactly opposite to the leading entry." Read `v = x − alpha e_1` as "v equals x minus alpha e one". By meaning: "copy x, and change only its first entry, by subtracting alpha."

**How to think about it.**

1. *What kind of object is each symbol?* `rho` is a positive real number. `p` is a complex number of modulus one. `alpha` is a complex number of modulus `rho`. `v` is a complex column of the same size as `x`. `H` is a square complex matrix.
2. *What changes compared with the real case?* Two things. Every inner product conjugates its first vector. And "opposite sign to `x_1`" becomes "opposite phase to `x_1`": multiply the phase by `−1`.
3. *Why not aim at a real target?* This Hermitian reflector cannot reach a real target for every complex input. The calculation below makes `v*x` real by choosing the target's phase. The original text shows the obstruction for `x = i`; the Python part below runs it. A unitary transformation that is not Hermitian can reach a real target. LAPACK uses that different convention, explained below.
4. *What is the smallest case?* A vector with one entry. Then `v` is the whole space, and the reflector is the number `−1`.

**By hand, every step.** `x = (4i, 3)`.

1. Length: `x*x = 16 + 9 = 25` (computed above), so `rho = 5`.
2. Phase of the leading entry `x_1 = 4i`: `|x_1| = 4`, so `p = 4i/4 = i`.
3. Target: `alpha = −p·rho = −i·5 = −5i`. Its modulus is 5, the same as `rho`.
4. Reflector vector: `v = x − alpha e_1 = (4i − (−5i), 3) = (9i, 3)`. The leading entry is `9i = i·(4 + 5) = p(|x_1| + rho)`: the two moduli added, as the original text says.
5. `v*v = conj(9i)·9i + conj(3)·3 = (−9i)(9i) + 9 = −81i² + 9 = 81 + 9 = 90`. Compare with the original text's formula `2 rho(rho + |x_1|) = 2·5·(5 + 4) = 90`.
6. `v*x = conj(9i)·4i + conj(3)·3 = (−9i)(4i) + 9 = −36i² + 9 = 36 + 9 = 45`. Compare with `rho(rho + |x_1|) = 5·9 = 45`. It is real.
7. The scalar: `2(v*x)/(v*v) = 2·45/90 = 1`.
8. Apply: `H x = x − v·1 = (4i − 9i, 3 − 3) = (−5i, 0)`. This is `alpha e_1`.
9. The outer product `vv*` has entry (i, j) equal to `v_i·conj(v_j)`:
   - (1,1): `9i·conj(9i) = 9i·(−9i) = −81i² = 81`.
   - (1,2): `9i·conj(3) = 27i`.
   - (2,1): `3·conj(9i) = 3·(−9i) = −27i`.
   - (2,2): `3·3 = 9`.
10. `2vv*/(v*v) = [[81, 27i], [−27i, 9]]·(2/90) = [[81, 27i], [−27i, 9]]/45 = [[9/5, 3i/5], [−3i/5, 1/5]]`.
11. `H = I − that = [[1 − 9/5, −3i/5], [3i/5, 1 − 1/5]] = [[−4/5, −3i/5], [3i/5, 4/5]]`.
12. Check `Hx` with the matrix. First entry: `(−4/5)(4i) + (−3i/5)(3) = −16i/5 − 9i/5 = −25i/5 = −5i`. Second entry: `(3i/5)(4i) + (4/5)(3) = 12i²/5 + 12/5 = −12/5 + 12/5 = 0`.
13. Check that `H` is Hermitian: the adjoint swaps the two off-diagonal entries and conjugates them. `conj(3i/5) = −3i/5` goes to position (1,2), where `−3i/5` already is. The diagonal entries are real. So `H* = H`.
14. Check that `H` is not symmetric: the plain transpose would put `3i/5` in position (1,2), and the entry there is `−3i/5`.
15. Check `H² = I`. Entry (1,1): `(−4/5)(−4/5) + (−3i/5)(3i/5) = 16/25 − 9i²/25 = 16/25 + 9/25 = 1`. Entry (1,2): `(−4/5)(−3i/5) + (−3i/5)(4/5) = 12i/25 − 12i/25 = 0`. Entry (2,1): `(3i/5)(−4/5) + (4/5)(3i/5) = 0`. Entry (2,2): `(3i/5)(−3i/5) + (4/5)(4/5) = 9/25 + 16/25 = 1`.

**In Python, line by line.** First with Python's built-in complex numbers and nothing else, so that each conjugate is visible.

<!-- run:077-02 -->
```python
import math

x = [4j, 3 + 0j]                               # the complex vector (4i, 3); 4j is Python's spelling of 4i

# Step 1: the length. Each entry contributes its squared modulus.
squares = [abs(entry) ** 2 for entry in x]
rho = math.sqrt(sum(squares))
print("squared moduli:", squares, " rho =", rho)

# Step 2: the phase of the leading entry.
p = x[0] / abs(x[0]) if x[0] != 0 else 1.0
print("p =", p, " |p| =", abs(p))

# Step 3: the target and the reflector vector.
alpha = -p * rho
v = [x[0] - alpha, x[1]]
print("alpha =", alpha, " v =", v)

# Step 4: the two inner products. The FIRST factor is conjugated.
v_star_v = sum(entry.conjugate() * entry for entry in v)
v_star_x = sum(a.conjugate() * b for a, b in zip(v, x))
print("v*v =", v_star_v, " v*x =", v_star_x, " 2 (v*x)/(v*v) =", 2 * v_star_x / v_star_v)

# Step 5: apply H without building it: H x = x - v * [2 (v*x)/(v*v)].
factor = 2 * v_star_x / v_star_v
Hx = [a - b * factor for a, b in zip(x, v)]
print("H x =", Hx)

# The transpose mistake: no conjugate.
v_T_v = sum(entry * entry for entry in v)
x_T_x = sum(entry * entry for entry in x)
print("without the conjugate: 'v.v' =", v_T_v, " 'x.x' =", x_T_x, " (a squared length cannot be negative)")
```
<!-- out:077-02 -->
```text
squared moduli: [16.0, 9.0]  rho = 5.0
p = 1j  |p| = 1.0
alpha = -5j  v = [9j, (3+0j)]
v*v = (90+0j)  v*x = (45+0j)  2 (v*x)/(v*v) = (1+0j)
H x = [-5j, 0j]
without the conjugate: 'v.v' = (-72+0j)  'x.x' = (-7+0j)  (a squared length cannot be negative)
```

Line by line. `4j` is Python's way to write `4i`; `3 + 0j` makes the second entry a complex number too, which keeps the entry types consistent. Real integers and floats also have `.conjugate()`: `(3).conjugate()` is `3` and `(3.0).conjugate()` is `3.0`. `abs(entry)` is the modulus. `x[0] / abs(x[0])` is the phase; the `if` guards the division, and gives the declared value 1 when the leading entry is zero. `entry.conjugate() * entry` is `conj(v_j) v_j`; the sum of these is `v*v`. Python prints the real number 90 as `(90+0j)` because it was computed with complex numbers. The line `Hx = [a - b * factor ...]` applies the reflector without ever forming the matrix: `Hx = x − v·[2(v*x)/(v*v)]`. Libraries also apply such transformations from stored vectors and scalar coefficients, rather than storing a full matrix for each step. LAPACK's complex coefficient differs from this lesson's real `2/(v*v)` (source 17). The last two lines leave the conjugate out on purpose, and print `−72` and `−7`: negative "squared lengths".

Second, with SymPy, which keeps `i` and fractions exact and can build the matrix.

<!-- run:077-03 -->
```python
import sympy as sp

I = sp.I                                        # SymPy's exact imaginary unit
x = sp.Matrix([4 * I, 3])                       # a column
rho = sp.sqrt((x.H * x)[0])                     # x.H is the conjugate transpose (the adjoint) of x
p = x[0] / sp.Abs(x[0])
alpha = -p * rho
v = x - alpha * sp.Matrix([1, 0])
vv = (v.H * v)[0]
print("rho =", rho, "  p =", p, "  alpha =", alpha)
print("v =", list(v), "  v*v =", vv)

outer = v * v.H                                 # a 2 by 2 matrix: column times row
print("v v* =", outer.tolist())
H = sp.eye(2) - 2 * outer / vv
print("H =", H.tolist())
print("H equals its adjoint:  ", H.H == H)
print("H equals its transpose:", H.T == H)
print("H H =", (H * H).tolist())
print("H x =", list(H * x))

lesson_x = sp.Matrix([3 * I, 4])                # the original text's example
lesson_v = lesson_x - (-I * 5) * sp.Matrix([1, 0])
lesson_H = sp.eye(2) - 2 * lesson_v * lesson_v.H / (lesson_v.H * lesson_v)[0]
print("lesson's H =", lesson_H.tolist(), "  H x =", list(lesson_H * lesson_x))
```
<!-- out:077-03 -->
```text
rho = 5   p = I   alpha = -5*I
v = [9*I, 3]   v*v = 90
v v* = [[81, 27*I], [-27*I, 9]]
H = [[-4/5, -3*I/5], [3*I/5, 4/5]]
H equals its adjoint:   True
H equals its transpose: False
H H = [[1, 0], [0, 1]]
H x = [-5*I, 0]
lesson's H = [[-3/5, -4*I/5], [4*I/5, 3/5]]   H x = [-5*I, 0]
```

Line by line. `sp.I` is the exact imaginary unit. `x.H` is SymPy's name for the adjoint `x*` (H for "Hermitian conjugate"); `x.T` is the plain transpose. `x.H * x` is a 1 by 1 matrix, and `[0]` takes its one entry. `v * v.H` is a column times a row: the 2 by 2 outer product. `H.H == H` prints `True` and `H.T == H` prints `False`: Hermitian, not symmetric. The last three lines repeat the construction for the original text's vector `(3i, 4)` and print the matrix that the original text states.

Third, as a NumPy function that handles every case the original section lists.

<!-- run:077-04 -->
```python
import numpy as np


def reflector(x):
    """The lesson's reflector for a complex column x. Returns (H, alpha) with H x = alpha e1."""
    x = np.asarray(x, dtype=complex)
    s = x.shape[0]
    rho = np.linalg.norm(x)
    if rho == 0.0:                               # zero vector: declared branch, no division
        return np.eye(s, dtype=complex), 0.0 + 0.0j
    p = x[0] / abs(x[0]) if x[0] != 0 else 1.0   # phase of the leading entry; declared 1 when it is zero
    alpha = -p * rho
    v = x.copy()
    v[0] = v[0] - alpha                          # v = x - alpha e1
    H = np.eye(s, dtype=complex) - 2.0 * np.outer(v, v.conj()) / np.vdot(v, v)
    return H, alpha


cases = [("(4i, 3)", [4j, 3]),
         ("(0, 3i, 4): zero leading entry", [0, 3j, 4]),
         ("(0, 0): zero vector", [0, 0]),
         ("(i): one dimension", [1j]),
         ("(3+4i, 12)", [3 + 4j, 12])]
for name, x in cases:
    H, alpha = reflector(x)
    Hx = H @ np.asarray(x, dtype=complex)
    unitary_defect = np.linalg.norm(H.conj().T @ H - np.eye(len(x)))
    print(f"{name:32s} alpha = {complex(alpha):.4f}   H x = {np.round(Hx, 12) + 0.0}   H*H = I to 1e-12: {unitary_defect < 1e-12}")

print("wrong real target for x = (i):")
x = np.array([1j])
v = x - (-1.0)                                   # alpha = -1 chosen by the real sign rule
H = 1 - 2 * np.outer(v, v.conj()) / np.vdot(v, v)
print("  H =", H, "  H x =", H @ x, "  (the proposed target was -1)")
```
<!-- out:077-04 -->
```text
(4i, 3)                          alpha = 0.0000-5.0000j   H x = [0.-5.j 0.+0.j]   H*H = I to 1e-12: True
(0, 3i, 4): zero leading entry   alpha = -5.0000+0.0000j   H x = [-5.+0.j  0.+0.j  0.+0.j]   H*H = I to 1e-12: True
(0, 0): zero vector              alpha = 0.0000+0.0000j   H x = [0.+0.j 0.+0.j]   H*H = I to 1e-12: True
(i): one dimension               alpha = 0.0000-1.0000j   H x = [0.-1.j]   H*H = I to 1e-12: True
(3+4i, 12)                       alpha = -7.8000-10.4000j   H x = [-7.8-10.4j  0.  +0.j ]   H*H = I to 1e-12: True
wrong real target for x = (i):
  H = [[-1.+0.j]]   H x = [0.-1.j]   (the proposed target was -1)
```

Line by line. `np.linalg.norm(x)` is the two-norm of a complex vector; it uses moduli, so no conjugate has to be written. The `if rho == 0.0` branch returns the identity and the target 0, with no division: this is the original text's zero branch. `np.vdot(v, v)` is `v*v`: `vdot` conjugates its first argument. `np.outer(v, v.conj())` is `vv*`. In the loop, `H.conj().T` is the adjoint `H*`. The first five output lines are: the hand example; a vector whose leading entry is zero, where `p = 1` is declared and the target is the real number `−5`; the zero vector, where `H` is the identity; a vector with one entry, where `H = −1` and `i` goes to `−i`; and a vector whose leading entry `3 + 4i` has phase `0.6 + 0.8i`, so the target is `−13·(0.6 + 0.8i) = −7.8 − 10.4i`. The last two lines are the original text's wrong real target for `x = (i)`: the formula still gives a unitary `H = −1`, and it sends `i` to `−i`, not to the proposed `−1`.

**Picture.**

![Two panels in the complex plane, one for each example vector. Each shows the leading entry as a round marker, its phase as a diamond on the unit circle, the target alpha as a square on the opposite side of zero at distance rho, and v one as a triangle further out on the side of the leading entry.](../../figures/077_complex_phase.png)

Each panel is the complex plane for the *leading entry only*: real part across, imaginary part up. Look first at the round blue marker: it is `x_1`. The pink diamond on the small dotted unit circle is the phase `p`: same direction, modulus one. The large grey circle has radius `rho`, the length of the whole vector. The red square is the target `alpha`: on that circle, on the straight line through zero and `x_1`, on the opposite side. The green triangle is `v_1 = x_1 − alpha`: further out on the same side as `x_1`, at distance `|x_1| + rho`. In the left panel all four lie on the imaginary axis (`4i`, `i`, `−5i`, `9i`). In the right panel they lie on the line through `3 + 4i`. Conclude: the complex rule "opposite phase" is the real rule "opposite sign", turned to whatever direction `x_1` points in.

**Common mistake.** Writing `v.T` where `v*` is meant. Take `v = (1, i)`. With the conjugate, `v*v = conj(1)·1 + conj(i)·i = 1 + (−i)(i) = 1 + 1 = 2`. Without it, `vᵀv = 1·1 + i·i = 1 − 1 = 0`: a nonzero vector with "length" zero, and the formula `I − 2vvᵀ/(vᵀv)` divides by zero. In NumPy the mistake is to write `v @ v` or `np.dot(v, v)` for a complex `v`; neither conjugates. Write `np.vdot(v, v)`, or `v.conj() @ v`. Exercise 5 of the original text is this example.

**Common mistake.** Forcing a real target with `alpha = −sign(real(x_1))·rho`. The complex construction needs a phase. NumPy 2.5's `np.sign(x_1)` already returns that phase for nonzero complex `x_1` (source 15); taking the real part first loses it. At `x_1 = 0`, explicitly use `p = 1`, because `np.sign(0)` returns 0. The wrong-target output above shows that unitarity alone does not prove the chosen target was reached.

**Why a researcher cares.** Householder transformations build orthonormal directions in QR routines. Their complex conventions can differ from this lesson's Hermitian reflector. For example, the repository's analysis script `code/11_linear_algebra_lora.py` calls `torch.linalg.qr` on real matrices to get an orthonormal basis of the column space of an attention weight matrix, and [Linear algebra, deeper](../../../tutorial/17_linear_algebra_deeper.md) explains that measurement. PyTorch's `torch.nn.utils.parametrizations.orthogonal` can maintain real orthogonal weights during training with its `"householder"` map; that map is the default for real nonsquare matrices. In PyTorch 2.15, complex unitary weights use `"matrix_exp"` by default, and `"cayley"` also supports them. The `"householder"` map rejects complex tensors (sources 5 and 18).

**A library convention to distinguish.** NumPy's QR calls LAPACK (source 2). LAPACK represents a complex Householder transformation as `U = I − tau ww*`, where the first entry of `w` is 1 and `tau` can be complex. It chooses `U* x = beta e_1` with real `beta`; `U` is unitary but need not be Hermitian or its own inverse (source 17). Read this as "U adjoint sends x to a real multiple of e one". Our construction instead applies `H = H*` and reaches the target `alpha = −p rho`. Both give valid QR factorizations. Their different targets explain why the raw diagonals can differ before rephasing.

**In Python, line by line.** One complex scalar is enough to distinguish the conventions.

<!-- run:077-25 -->
```python
import numpy as np

x = np.array([[1j]])
_, tau = np.linalg.qr(x, mode="raw")
w = np.ones((1, 1), dtype=complex)
U = np.eye(1) - tau[0] * (w @ w.conj().T)
H = -np.eye(1, dtype=complex)                   # the lesson's nonzero scalar reflector
print("LAPACK tau:", complex(tau[0]))
print("U:", complex(U[0, 0]), " U* x:", complex((U.conj().T @ x)[0, 0]))
print("U squared:", complex((U @ U)[0, 0]), " Hermitian:", bool(np.array_equal(U, U.conj().T)))
print("H x:", complex((H @ x)[0, 0]), " H squared:", complex((H @ H)[0, 0]))
```
<!-- out:077-25 -->
```text
LAPACK tau: (1+1j)
U: -1j  U* x: (-1+0j)
U squared: (-1+0j)  Hermitian: False
H x: -1j  H squared: (1+0j)
```

`mode="raw"` returns the stored transformation data and the coefficient `tau`. Here `w = 1`, so `U = 1 − (1 + i) = −i`. Applying its adjoint gives `U* i = i·i = −1`, a real target. Our scalar reflector gives `H i = −i`. Also `U² = −1`, while `H² = 1`: the accumulator proof using `H² = I` belongs to our convention. With LAPACK's convention, elimination applies `U*` on the left and the basis accumulator takes `U` on the right, using `UU* = I`.

#### The subsections of the original text, tied to what you ran

The subsection "Zero leading entry, one dimension and a wrong real target" is rows 2 to 4 of the NumPy output and its last two lines. The subsection "Worked reflector: x=(3i,4)" is the last line of the SymPy output. When you read those subsections again, have the outputs next to them.

## Exact rectangular QR and accumulator order

Let A∈C^(m×n), initially with m,n≥1, and let k=min(m,n). Set A^(0)=A and Q^(0)=I_m. At stage j=1,...,k, extract the active column

`x=A^(j−1)_(j:m,j)∈C^(m−j+1)`.

Construct its reflector H_j by the preceding rules, including H_j=I when x=0. Embed it as

`Ĥ_j=diag(I_(j−1),H_j)`.

Update the transformed matrix and basis accumulator:

`A^(j)=Ĥ_j A^(j−1)`, and `Q^(j)=Q^(j−1) Ĥ_j`.

The transformations of A accumulate on the **left**, and the transformations of Q accumulate on the **right**. Their product orders are

`A^(j)=Ĥ_j Ĥ_(j−1)...Ĥ_1 A`,

`Q^(j)=Ĥ_1 Ĥ_2...Ĥ_j`.

Each embedded reflector is Hermitian and unitary. Reversing order under the adjoint gives

`Q^(j)*=Ĥ_j...Ĥ_1`, so `A^(j)=Q^(j)* A` and `A=Q^(j) A^(j)`.

This is the factorization invariant. It follows equivalently by induction: `Q^(j)A^(j)=Q^(j−1)Ĥ_j²A^(j−1)=A`. Unitary products make Q^(j) unitary.

At stage j, the active part of column j becomes alpha_j e_1, so entries below row j in that column vanish. Previously processed columns have zeros in every row j,...,m. The trailing transformation only mixes those zero entries, leaving them zero. Therefore, after all k stages, R_f=A^(k) is upper trapezoidal. With Q_f=Q^(k),

`A=Q_f R_f`, `Q_f*Q_f=Q_f Q_f*=I_m`.

This is **full QR**. We never divided by a diagonal entry or assumed that A had independent columns. The construction is rank-agnostic in exact arithmetic.

### Full and thin dimensions

| Input | k | Full factors | Thin factors |
| --- | --- | --- | --- |
| Tall, m>n>0 | n | Q_f: m×m; R_f: m×n | Q_t: m×n; R_t: n×n |
| Square, m=n>0 | n | Q_f: n×n; R_f: n×n | Same dimensions as full |
| Wide, 0<m<n | m | Q_f: m×m; R_f: m×n | Same dimensions as full |
| No columns, n=0 | 0 | Q_f=I_m; R_f: m×0 | Q_t: m×0; R_t: 0×0 |
| No rows, m=0 | 0 | Q_f: 0×0; R_f: 0×n | Q_t: 0×0; R_t: 0×n |

For thin QR, take Q_t to be the first k columns of Q_f and R_t to be the first k rows of R_f. If m>n, upper trapezoidal R_f has all rows below n zero, so deleting their contribution preserves A=Q_t R_t. If m≤n, k=m and there are no extra rows or columns to remove. In all cases

`Q_t*Q_t=I_k`, and `A=Q_t R_t`.

The empty identity I_0 has shape 0×0. These exact empty-shape conventions have valid matrix products; they do not produce a unit vector or an eigenpair in a zero-dimensional space. A future numerical API must separately declare whether it supports or rejects empty arrays.

The word “thin” counts min(m,n) columns, not rank(A) columns. For a zero m-by-n matrix, the zero branch gives Q_f=I_m and R_f=0. If k>0, Q_t still has k orthonormal columns even though A has rank zero. These columns provide coordinate directions, not a basis of the zero column space.

For a tall matrix with full column rank n, R_t is square and invertible: R_t z=0 implies Az=Q_t R_t z=0, hence z=0. Then every Q_t z equals A(R_t^−1 z), so the column spaces of A and Q_t coincide. For deficient rank, only the inclusion col(A)⊆col(Q_t) is guaranteed. Wide R_t is not square; no inverse claim applies.

A zero diagonal entry is not an exact universal rank count. For

`A=[[0,1],[0,0]]`,

the first active vector is zero and the second active scalar is zero. Our construction gives Q=I, R=A. Both diagonal entries vanish, while rank(A)=1. Unpivoted QR is a factorization, not a diagonal rank oracle. A threshold applied to rounded diagonal entries is an additional policy with additional limitations.

### Rephase a complex diagonal separately

Let d_j=r_jj/|r_jj| when r_jj≠0, and d_j=1 when r_jj=0, for j≤k. These are unit-modulus scalars. Put D_t=diag(d_1,...,d_k). For full factors, extend D_t to D_f=diag(D_t,I_(m−k)). Then

`Q_f'=Q_f D_f`, `R_f'=D_f* R_f`,

and `Q_t'=Q_t D_t`, `R_t'=D_t* R_t`.

The product remains A because DD*=I. The basis remains unitary or column-orthonormal. Diagonal multiplication does not change the zero pattern. Each leading diagonal becomes

`r_jj'=conjugate(d_j)r_jj=|r_jj|≥0`.

Zero diagonals stay zero. This convention does not make them nonzero, prove full rank or make rank-deficient factors unique. It multiplies each column of Q and the matching row of R by compensating phases. Changing only R would change the represented matrix.

### Worked two-stage QR and positive diagonal

Take

`A=[[3i,4i],[4,−3]]`.

Its columns are orthogonal and have length 5. The first reflector is the H from the worked example. Acting on both columns gives

`H_1 A=[[-5i,0],[0,−5]]`.

The second active scalar is −5, so its scalar reflector is −1. Thus Ĥ_2=diag(1,−1), and

`R_f=Ĥ_2 H_1 A=diag(−5i,5)`.

The accumulator is Q_f=H_1 Ĥ_2, not Ĥ_2 H_1:

`Q_f=[[-3/5,4i/5],[4i/5,−3/5]]`.

Multiplying Q_f R_f returns A. In particular its first column is `(3i,4)` and its second is `(4i,−3)`. The reversed accumulator changes the signs of the imaginary off-diagonal entries and fails reconstruction.

Choose D=diag(−i,1). Then R'=D*R_f=5I and

`Q'=Q_f D=[[3i/5,4i/5],[4/5,−3/5]]=A/5`.

These columns are still orthonormal. The raw complex target −5i and the final real target 5 belong to different operations; replacing the initial target with a real sign would not derive this QR.

### Step by step: a complex QR factorization of a small matrix, one reflector at a time

**Say it aloud.**

- `A = QR` is "A equals Q R". By meaning: "A is a matrix Q with orthonormal columns times a matrix R that is zero below its diagonal."
- `Ĥ_j = diag(I_(j−1), H_j)` is "H hat sub j is block diagonal: an identity of size j minus one, then H sub j". By meaning: "a big matrix that leaves the first j minus one coordinates alone and applies the small reflector to the rest."
- `A^(j) = Ĥ_j A^(j−1)` is "A at stage j equals H hat j times A at stage j minus one". The raised number in brackets is a stage label, not a power.
- `Q^(j) = Q^(j−1) Ĥ_j` is "Q at stage j equals Q at stage j minus one, times H hat j". Say "times H hat j *on the right*".
- "Upper trapezoidal" by meaning: "every entry below the diagonal is zero", for a matrix of any shape.
- "Full QR" by meaning: "Q is square, m by m". "Thin QR" by meaning: "Q keeps only its first k columns, where k is the smaller of m and n".

**How to think about it.**

1. *What is the goal?* Zeros below the diagonal, obtained only by multiplying with unitary matrices, so that no length is changed in exact arithmetic. The construction does not divide by an entry of the QR diagonal. It does divide by `v*v`, which is positive for nonzero `x` but can be tiny: for `x = (epsilon, 0)` with real `epsilon > 0`, `v = (2 epsilon, 0)` and `v*v = 4 epsilon²`. A floating-point implementation still needs scaling safeguards.
2. *What is one stage?* Look at one column, from the diagonal entry down. Call that piece the active column. Build its reflector. Apply it to those rows of the whole matrix.
3. *What is fixed and what varies?* Rows above the active part are never touched again. Columns to the left of the active column already hold zeros in the active rows, and a matrix times zeros gives zeros, so they stay zero.
4. *Why two different orders?* Each stage multiplies `A` on the left by a new factor, so the newest factor is leftmost: `Ĥ_2 Ĥ_1 A = R`. To get `A` back, undo the newest first: `A = Ĥ_1 Ĥ_2 R` (each `Ĥ` is its own inverse). So `Q = Ĥ_1 Ĥ_2`: oldest factor leftmost. Think of putting on socks then shoes; to undo, shoes come off first.
5. *What is it not saying?* It does not say the diagonal of `R` is real or positive. With complex reflectors the diagonal entries are the targets `alpha_j`, which are complex. Making them real is a second, separate step.

**A word on block matrices.** The original text writes `diag(I_(j−1), H_j)` and later `[[lambda, h], [0, B]]`. These are **block matrices**: a matrix drawn as a small table whose cells are themselves matrices. `diag(1, H)` with a 1 by 1 block `1` and a 2 by 2 block `H` is the 3 by 3 matrix with `1` in the top-left corner, `H` in the bottom-right 2 by 2 corner, and zeros elsewhere. Blocks multiply by the same row-times-column rule as numbers, provided the sizes fit and the order of every product is kept: `diag(1, H)·diag(1, G) = diag(1, HG)`.

**By hand, every step.** Take

`A = [[4i, 1], [3, i]]`.

Here `m = 2`, `n = 2`, so `k = 2` stages.

Stage 1. The active column is the whole first column, `x = (4i, 3)`. Its reflector was built in the last part:

`H_1 = [[−4/5, −3i/5], [3i/5, 4/5]]`, with `H_1 x = (−5i, 0)`.

Apply `H_1` to the second column `(1, i)` as well:

1. First entry: `(−4/5)·1 + (−3i/5)·i = −4/5 − 3i²/5 = −4/5 + 3/5 = −1/5`.
2. Second entry: `(3i/5)·1 + (4/5)·i = 3i/5 + 4i/5 = 7i/5`.
3. So `A^(1) = H_1 A = [[−5i, −1/5], [0, 7i/5]]`.
4. Length check on column 2: before, `|1|² + |i|² = 2`; after, `(1/5)² + (7/5)² = 1/25 + 49/25 = 50/25 = 2`. Unchanged, as it must be.

Stage 2. The active column is the part of column 2 from row 2 down: the single number `x = (7i/5)`.

1. It is a nonzero vector with one entry, so its reflector is the number `−1` (original text, "one dimension").
2. Embed it: `Ĥ_2 = diag(1, −1) = [[1, 0], [0, −1]]`.
3. `R = Ĥ_2 A^(1)`: row 1 unchanged, row 2 multiplied by `−1`: `R = [[−5i, −1/5], [0, −7i/5]]`.

The accumulator.

1. `Q = H_1 Ĥ_2`. Multiplying on the right by `diag(1, −1)` leaves column 1 alone and changes the sign of column 2: `Q = [[−4/5, 3i/5], [3i/5, −4/5]]`.
2. Check `QR = A`, entry by entry.
   - (1,1): `(−4/5)(−5i) + (3i/5)(0) = 4i`.
   - (2,1): `(3i/5)(−5i) + (−4/5)(0) = −15i²/5 = 3`.
   - (1,2): `(−4/5)(−1/5) + (3i/5)(−7i/5) = 4/25 − 21i²/25 = 4/25 + 21/25 = 1`.
   - (2,2): `(3i/5)(−1/5) + (−4/5)(−7i/5) = −3i/25 + 28i/25 = 25i/25 = i`.
3. All four agree with `A`.

The wrong order. `Ĥ_2 H_1` changes the sign of *row* 2 of `H_1`: `[[−4/5, −3i/5], [−3i/5, −4/5]]`. Its product with `R` has (2,1) entry `(−3i/5)(−5i) = 15i²/5 = −3`. But `A_21 = 3`. One entry is enough to show the reversed accumulator is wrong.

Rephasing, as a separate step.

1. The diagonal of `R` is `(−5i, −7i/5)`. Phases: `d_1 = −5i/5 = −i`; `d_2 = (−7i/5)/(7/5) = −i`. So `D = diag(−i, −i)`.
2. `D* = diag(i, i)`, because `conj(−i) = i`.
3. `R' = D*R` multiplies each *row* of `R` by `i`: row 1 becomes `(i·(−5i), i·(−1/5)) = (5, −i/5)`; row 2 becomes `(0, i·(−7i/5)) = (0, 7/5)`.
4. `Q' = QD` multiplies each *column* of `Q` by `−i`: `[[(−4/5)(−i), (3i/5)(−i)], [(3i/5)(−i), (−4/5)(−i)]] = [[4i/5, 3/5], [3/5, 4i/5]]`.
5. Check one entry of `Q'R'`: (1,1) is `(4i/5)·5 = 4i`. Correct.
6. The diagonal of `R'` is `(5, 7/5)`: real and positive. The first is the length of column 1 of `A`.

**In Python, line by line.** The hand calculation, exactly, with SymPy.

<!-- run:077-05 -->
```python
import sympy as sp

I = sp.I
A = sp.Matrix([[4 * I, 1],
               [3, I]])

# Stage 1: the reflector for the first column (4i, 3), built in the last section.
H1 = sp.Matrix([[sp.Rational(-4, 5), -3 * I / 5],
                [3 * I / 5, sp.Rational(4, 5)]])
A1 = H1 * A
print("H1 A =", A1.tolist())

# Stage 2: the active part is the single entry in row 2, column 2. A nonzero scalar's reflector is -1.
H2 = sp.diag(1, -1)
R = H2 * A1
Q = H1 * H2                                     # Q accumulates on the right
print("R =", R.tolist())
print("Q =", Q.tolist())
print("Q R == A:", Q * R == A, "   Q* Q == I:", Q.H * Q == sp.eye(2))

Q_wrong = H2 * H1                               # the reversed order
print("reversed accumulator: (H2 H1) R == A:", Q_wrong * R == A, "   its (2,1) entry of the product:", (Q_wrong * R)[1, 0])

# Rephase: make the diagonal of R real and nonnegative, and compensate in Q.
D = sp.diag(R[0, 0] / sp.Abs(R[0, 0]), R[1, 1] / sp.Abs(R[1, 1]))
R_pos = D.H * R
Q_pos = Q * D
print("D =", D.tolist())
print("R' = D* R =", R_pos.tolist())
print("Q' = Q D  =", Q_pos.tolist())
print("Q' R' == A:", Q_pos * R_pos == A, "   changing only R: Q R' == A:", Q * R_pos == A)
```
<!-- out:077-05 -->
```text
H1 A = [[-5*I, -1/5], [0, 7*I/5]]
R = [[-5*I, -1/5], [0, -7*I/5]]
Q = [[-4/5, 3*I/5], [3*I/5, -4/5]]
Q R == A: True    Q* Q == I: True
reversed accumulator: (H2 H1) R == A: False    its (2,1) entry of the product: -3
D = [[-I, 0], [0, -I]]
R' = D* R = [[5, -I/5], [0, 7/5]]
Q' = Q D  = [[4*I/5, 3/5], [3/5, 4*I/5]]
Q' R' == A: True    changing only R: Q R' == A: False
```

Line by line. `H1` is typed in from the hand work, with `sp.Rational(-4, 5)` for the exact fraction. `H1 * A` is the matrix product. `sp.diag(1, -1)` builds the block-diagonal `Ĥ_2`. `Q = H1 * H2` is the accumulator in the right order, and `Q_wrong = H2 * H1` the reversed one; the output shows the reversed one fails and prints the entry `−3` found by hand. `D` is built from the diagonal of `R` by dividing each entry by its modulus. `D.H * R` and `Q * D` are the matched pair. The last line prints `True` for the pair and `False` when only `R` is changed: a one-sided phase change gives a different matrix.

Now a general routine in NumPy, on a matrix with three rows and two columns, compared with NumPy's own QR.

<!-- run:077-06 -->
```python
import numpy as np


def reflector(x):
    x = np.asarray(x, dtype=complex)
    rho = np.linalg.norm(x)
    if rho == 0.0:
        return np.eye(x.shape[0], dtype=complex)
    p = x[0] / abs(x[0]) if x[0] != 0 else 1.0
    v = x.copy()
    v[0] = v[0] + p * rho
    return np.eye(x.shape[0], dtype=complex) - 2.0 * np.outer(v, v.conj()) / np.vdot(v, v)


def householder_qr(A):
    """Full QR by the lesson's construction: A = Q R, Q is m by m unitary, R is m by n upper trapezoidal."""
    R = np.array(A, dtype=complex)                    # a copy: this becomes A^(j)
    m, n = R.shape
    Q = np.eye(m, dtype=complex)                      # the accumulator Q^(j)
    for j in range(min(m, n)):
        H_hat = np.eye(m, dtype=complex)
        H_hat[j:, j:] = reflector(R[j:, j])           # embed the small reflector in the trailing block
        R = H_hat @ R                                 # A accumulates on the LEFT
        Q = Q @ H_hat                                 # Q accumulates on the RIGHT
    return Q, R


def rephase(Q, R):
    """Make the leading diagonal of R real and nonnegative; compensate in Q."""
    k = min(R.shape)
    d = np.ones(Q.shape[1], dtype=complex)
    for j in range(k):
        if R[j, j] != 0:
            d[j] = R[j, j] / abs(R[j, j])
    return Q * d, d.conj()[:R.shape[0], None] * R     # Q D and D* R


A = np.array([[4j, 1],
              [3, 1j],
              [0, 2]])                                # a 3 by 2 complex matrix
Q, R = householder_qr(A)
print("shapes: A", A.shape, " full Q", Q.shape, " full R", R.shape)
print("R (rounded):")
print(np.round(R, 6) + 0.0)
print("A = Q R to 1e-12:", np.allclose(Q @ R, A, rtol=0.0, atol=1e-12), "   Q* Q = I:", np.allclose(Q.conj().T @ Q, np.eye(3), rtol=0.0, atol=1e-12))

Qt, Rt = Q[:, :2], R[:2, :]                           # thin factors: first k columns, first k rows
print("thin shapes:", Qt.shape, Rt.shape, "  A = Qt Rt:", np.allclose(Qt @ Rt, A, rtol=0.0, atol=1e-12))
print("Qt* Qt = I_2:", np.allclose(Qt.conj().T @ Qt, np.eye(2), rtol=0.0, atol=1e-12),
      "   Qt Qt* = I_3:", np.allclose(Qt @ Qt.conj().T, np.eye(3), rtol=0.0, atol=1e-12))

Qp, Rp = rephase(Qt, Rt)
Qn, Rn = np.linalg.qr(A, mode="reduced")              # NumPy's own QR (LAPACK)
Qnp, Rnp = rephase(Qn, Rn)
print("diagonal of our R:      ", np.round(np.diag(Rt), 6))
print("diagonal of NumPy's R:  ", np.round(np.diag(Rn), 6))
print("after rephasing both, the R factors agree:", np.allclose(Rp, Rnp, rtol=0.0, atol=1e-12),
      "  the Q factors agree:", np.allclose(Qp, Qnp, rtol=0.0, atol=1e-12))
print("rephased R:")
print(np.round(Rp, 6) + 0.0)
```
<!-- out:077-06 -->
```text
shapes: A (3, 2)  full Q (3, 3)  full R (3, 2)
R (rounded):
[[ 0. -5.j       -0.2+0.j      ]
 [ 0. +0.j        0. -2.441311j]
 [ 0. +0.j        0. +0.j      ]]
A = Q R to 1e-12: True    Q* Q = I: True
thin shapes: (3, 2) (2, 2)   A = Qt Rt: True
Qt* Qt = I_2: True    Qt Qt* = I_3: False
diagonal of our R:       [0.-5.j       0.-2.441311j]
diagonal of NumPy's R:   [-5.      +0.j  2.441311+0.j]
after rephasing both, the R factors agree: True   the Q factors agree: True
rephased R:
[[5.      +0.j  0.      -0.2j]
 [0.      +0.j  2.441311+0.j ]]

```

Line by line.

- `reflector` is the function from the last part, shortened to return only `H`.
- In `householder_qr`, `R` starts as a copy of `A` and `Q` as the identity. `R[j:, j]` is the active column: column `j`, from row `j` down. (Python counts from 0, so the code's `j = 0` is the lesson's stage 1.)
- `H_hat[j:, j:] = reflector(...)` writes the small reflector into the bottom-right corner of an identity: this is `diag(I, H_j)`.
- `R = H_hat @ R` multiplies on the left. `Q = Q @ H_hat` multiplies on the right. These two lines are the whole of the original section's "accumulator order".
- `rephase` builds the phases `d_j`, then returns `Q D` and `D* R`. If `Q` has shape `(m, ell)` and `R` has shape `(ell, n)`, `d` has shape `(ell,)`. NumPy aligns dimensions from the right, so `Q * d` multiplies column `j` by `d[j]`. The slice `d.conj()[:R.shape[0], None]` has shape `(ell, 1)`: `None` adds a column axis. Its product with `R` multiplies row `i` by `conj(d[i])`. For full QR here `ell = 3`; for thin QR `ell = 2` (source 16).
- `np.linalg.qr(A, mode="reduced")` is NumPy's thin QR.

What the output shows. The full `Q` is 3 by 3 and the full `R` is 3 by 2 with a zero last row. The thin factors drop the last column of `Q` and the last row of `R`, and still multiply to `A`. `Qt* Qt` is the 2 by 2 identity; `Qt Qt*` is not the 3 by 3 identity, because two columns cannot span three dimensions. The diagonal of our `R` is `(−5i, −2.441311i)`; NumPy's is `(−5, 2.441311)`. Both are valid: NumPy's documentation of `qr` makes no statement about the phases on the diagonal. After the same rephasing step is applied to both, the two factorizations agree. The second diagonal modulus is `2.441311`, and you can check it by hand: column 2 of `A` has squared length `1 + 1 + 4 = 6`, its component along the first `Q` column has squared modulus `(1/5)² = 0.04`, and `sqrt(6 − 0.04) = sqrt(5.96) ≈ 2.441311`.

**Picture.**

![Three grids of the moduli of the entries of a 3 by 2 matrix: the matrix A, the matrix after the first reflector with zeros in column 1 below the diagonal, and after the second reflector with zeros below the diagonal in both columns. Zero cells are hatched.](../../figures/077_qr_staircase.png)

Each grid is the matrix as a table; a cell shows the modulus of that entry, and a hatched cell is zero. Read left to right. In `A`, column 1 has moduli 4 and 3. After stage 1 it has 5 and then zeros: the whole length of the column, `sqrt(16 + 9) = 5`, has moved into the diagonal cell. Column 2 changed from (1, 1, 2) to (0.2, 1.4, 2), and its length is still `sqrt(6) ≈ 2.449`. After stage 2 the cells of column 2 below the diagonal are zero and the diagonal cell is 2.44. Row 1 did not change in stage 2. Conclude: each stage clears one column below the diagonal and never changes a column's length.

**Common mistake.** Accumulating `Q` in the same order as `A`: writing `Q = H_hat @ Q`. The check `Q @ R == A` then fails, as the hand calculation and the SymPy output show. The check to run every time is the reconstruction; orthogonality alone does not catch this error, because `Ĥ_2 Ĥ_1` is also unitary.

**Common mistake.** Reading the rank from the diagonal of `R`. The original text's matrix `[[0, 1], [0, 0]]` has rank 1 and an all-zero QR diagonal.

<!-- run:077-07 -->
```python
import numpy as np

A = np.array([[0.0, 1.0],
              [0.0, 0.0]])
# The lesson's construction: both active vectors are zero, so both reflectors are the identity.
Q, R = np.eye(2), A.copy()
print("R = A, diagonal of R:", np.diag(R), " nonzero diagonal entries:", int(np.count_nonzero(np.diag(R))))
print("rank of A from np.linalg.matrix_rank:", int(np.linalg.matrix_rank(A)))

Z = np.zeros((3, 2))
Qt = np.eye(3)[:, :2]                       # thin Q for the zero matrix: the first two coordinate columns
print("zero 3 by 2 matrix: rank", int(np.linalg.matrix_rank(Z)), " thin Q has", Qt.shape[1], "orthonormal columns")

Qn, Rn = np.linalg.qr(A)                    # NumPy's QR of the same rank-one matrix
print("NumPy's R for A:")
print(Rn + 0.0)
print("nonzero diagonal entries of NumPy's R:", int(np.count_nonzero(np.abs(np.diag(Rn)) > 1e-12)))
```
<!-- out:077-07 -->
```text
R = A, diagonal of R: [0. 0.]  nonzero diagonal entries: 0
rank of A from np.linalg.matrix_rank: 1
zero 3 by 2 matrix: rank 0  thin Q has 2 orthonormal columns
NumPy's R for A:
[[0. 1.]
 [0. 0.]]
nonzero diagonal entries of NumPy's R: 0
```

The first two lines are the original text's example: zero nonzero diagonal entries, rank one. The third is exercise 10: the zero 3 by 2 matrix has rank 0, and its thin `Q` still has 2 columns, because "thin" counts `min(m, n)`, not the rank. The last lines show that NumPy's own QR of the same matrix also has an all-zero diagonal. `np.linalg.matrix_rank` does not look at a QR diagonal at all; it counts singular values above a tolerance (source 4).

**Why a researcher cares.** When a paper or a library says "we orthonormalise the columns", a QR factorization is usually what runs, and the phases or signs on the diagonal of `R` are a free choice that different libraries make differently. Two runs on two machines can return `Q` matrices whose columns differ by a sign or a phase and are both correct. If your result depends on which one you got, the result is about the library, not about the data. PyTorch's orthogonal initialiser fixes the choice on purpose: it multiplies each column of `Q` by the sign of the matching diagonal entry of `R`, which is this section's rephasing step. "More practice" problem 6 runs it.

## General complex Schur: an eigenvector line is enough

Let A∈C^(n×n), n≥1. We will prove that there is a unitary Q and upper triangular T with

`Q* A Q=T`, equivalently `A=Q T Q*`.

For n=1, take Q=[1] and T=A. Suppose the assertion has been proved for size n−1. By 066 and the complex determinant/nullspace criterion of 065, A has an eigenvalue lambda and a nonzero eigenvector. Normalize it to q with q*q=1 and Aq=lambda q. By 075 complete q to Q_1=[q,W] unitary. The four blocks are

`Q_1* A Q_1=[[lambda,h],[0,B]]`,

where `h=q* A W` is a 1-by-(n−1) row and `B=W* A W` is (n−1)-by-(n−1). The lower-left block is zero because

`W* A q=lambda W* q=0`.

The upper-left entry is q*Aq=lambda. The upper-right row need not vanish. We did **not** claim that q's orthogonal complement is invariant. For a general A, A(Wz)=q(hz)+W(Bz), so it may have a component along q. The matrix B records its coordinates after orthogonal compression; it need not be a restriction of A to an invariant complement.

Apply the induction hypothesis to B: choose unitary V and upper triangular S with V*BV=S. Set

`Q=Q_1 diag(1,V)`.

Then Q is unitary, and block multiplication yields

`Q* A Q=[[lambda,hV],[0,S]]`.

This is upper triangular. It proves existence for n. At n=0 one may set Q=I_0 and T empty as a separate empty identity; no eigenvalue is selected. The induction on nonempty matrices uses an existence theorem, not a numerical root search.

### Which numbers are the eigenvalues?

Unitary similarity gives

`tI−T=Q*(tI−A)Q`.

By determinant multiplication from 065,

`det(tI−T)=det(Q*)det(tI−A)det(Q)=det(tI−A)`,

because det(Q*)det(Q)=det(Q*Q)=1. For upper triangular T, 065's triangular determinant identity gives

`χ_A(t)=Π_(j=1)^n (t−t_jj)`.

Thus the diagonal entries are precisely the eigenvalues counted with their **algebraic multiplicities**, meaning their repeated occurrences as polynomial roots. Off-diagonal entries do not enter this determinant, but they can profoundly change eigenvectors, normality and sensitivity. Repeated diagonal values do not imply enough independent eigenvectors.

The order can be changed by a fresh Schur construction choosing an eigenvector of a desired eigenvalue first and recursing. Arbitrarily permuting the rows and columns of an already triangular T can destroy upper triangularity; it is not a general reordering algorithm.

### Step by step: "unitarily similar to upper triangular", read one word at a time, then done by hand

The theorem of this section is often said in one line: *every square complex matrix is unitarily similar to an upper triangular matrix.* Read it one word at a time.

- **"every square complex matrix"**: any `n` by `n` table of complex numbers, `n ≥ 1`. No condition at all: not symmetric, not invertible, not diagonalisable. Real matrices are included, because a real number is a complex number.
- **"similar"**: two square matrices `A` and `T` are similar when `T = S⁻¹ A S` for some invertible `S`. By meaning: `T` is the same linear map as `A`, written in different coordinates. The columns of `S` are the new coordinate directions. Similar matrices have the same eigenvalues, trace and determinant.
- **"unitarily"**: the change of coordinates `S` is a unitary matrix `Q`. Its columns are perpendicular to each other and have length one, so the new coordinate system is as good as the old one: lengths and angles are the same in both. For a unitary matrix the inverse is the adjoint, `Q⁻¹ = Q*`, so `T = Q* A Q`.
- **"upper triangular"**: every entry of `T` below the diagonal is zero.
- **"is"**: such a `Q` and `T` exist. The theorem does not say they are unique, and it does not say how to compute them.

Put together: *for any square matrix there is a perpendicular, unit-length coordinate system in which the matrix has only zeros below its diagonal.*

**Say it aloud.** Read `Q* A Q = T` as "Q star A Q equals T". By meaning: "A, written in the coordinates given by the columns of Q, is T." Read `A = Q T Q*` as "A equals Q T Q star". By meaning: "to apply A: change to the Q coordinates, apply the triangular T, change back." Read `χ_A(t) = Π (t − t_jj)` as "chi sub A of t equals the product over j of t minus t j j". By meaning: "the characteristic polynomial of A has the diagonal entries of T as its roots."

**How to think about it.**

1. *What kind of object is each symbol?* `A`, `Q`, `T` are all `n` by `n`. `Q` is unitary. `T` is upper triangular. The columns of `Q` are called **Schur vectors**.
2. *Why is this weaker than diagonalising, and why is that good?* A diagonal form needs `n` independent eigenvectors, and some matrices do not have them. A triangular form needs only *one* eigenvector at each stage of the proof, and every complex square matrix has at least one. So the Schur form always exists.
3. *What is the price?* The entries above the diagonal. They are not zero in general, and they carry information that eigenvalues do not.
4. *How does the proof go, in one breath?* Find one unit eigenvector. Make it the first column of a unitary matrix. In those coordinates, the first column of the matrix is `(lambda, 0, …, 0)`. The rest is a smaller square matrix. Repeat on the smaller matrix.
5. *What would break it?* Real arithmetic only. A real matrix may have no real eigenvector (a rotation by a quarter turn has none), and then step one fails. That is why the theorem is stated over the complex numbers; the real version, with 2 by 2 blocks, is a later section.
6. *What is it not saying?* It does not say that the columns of `Q` are eigenvectors. The first one is guaranteed to be an eigenvector; a later column is one exactly when all entries above its diagonal entry in `T` vanish.

**By hand, every step.** A real matrix with real eigenvalues first, so that no conjugates are needed:

`A = [[4, −1], [2, 1]]`.

Step 1: find an eigenvalue.

1. The characteristic polynomial of a 2 by 2 matrix is `t² − (trace)t + (determinant)`. ([Lesson 026](../03_linear_algebra/026_determinants_and_eigenvalues.md).)
2. Trace: `4 + 1 = 5`. Determinant: `4·1 − (−1)·2 = 4 + 2 = 6`.
3. `t² − 5t + 6 = (t − 2)(t − 3)`. Check by expanding: `t² − 3t − 2t + 6`. The eigenvalues are 2 and 3.

Step 2: find an eigenvector for one of them. Choose 3.

1. `A − 3I = [[4 − 3, −1], [2, 1 − 3]] = [[1, −1], [2, −2]]`.
2. Solve `(A − 3I)x = 0`: the first row says `x_1 − x_2 = 0`, so `x_1 = x_2`. The second row says `2x_1 − 2x_2 = 0`, the same condition.
3. Take `x = (1, 1)`. Check: `A(1, 1) = (4 − 1, 2 + 1) = (3, 3) = 3·(1, 1)`.

Step 3: normalise it.

1. Length of `(1, 1)`: `sqrt(1 + 1) = sqrt(2)`.
2. `q_1 = (1, 1)/sqrt(2)`.

Step 4: complete to a unitary matrix. In two dimensions, the vector perpendicular to `(a, b)` is `(−b, a)`.

1. `q_2 = (−1, 1)/sqrt(2)`.
2. Check perpendicular: `(1)(−1) + (1)(1) = 0`. Check unit length: `(1 + 1)/2 = 1`.
3. `Q = [q_1, q_2] = (1/sqrt(2))·[[1, −1], [1, 1]]`.

Step 5: compute `T = Q* A Q`, one entry at a time. The entry in row i, column j is `q_i* (A q_j)`.

1. `A q_1 = 3 q_1` (it is an eigenvector).
2. `A q_2 = A(−1, 1)/sqrt(2) = (4·(−1) + (−1)·1, 2·(−1) + 1·1)/sqrt(2) = (−5, −1)/sqrt(2)`.
3. `t_11 = q_1*(A q_1) = 3·(q_1*q_1) = 3`.
4. `t_21 = q_2*(A q_1) = 3·(q_2*q_1) = 3·0 = 0`. **This is the zero below the diagonal.** It is zero because `q_1` is an eigenvector and `q_2` is perpendicular to it. No other reason.
5. `t_12 = q_1*(A q_2) = [(1)(−5) + (1)(−1)]/(sqrt(2)·sqrt(2)) = −6/2 = −3`.
6. `t_22 = q_2*(A q_2) = [(−1)(−5) + (1)(−1)]/2 = (5 − 1)/2 = 2`.
7. `T = [[3, −3], [0, 2]]`.

Step 6: check.

1. The diagonal of `T` is `(3, 2)`: the two eigenvalues, with the one chosen first in the first position.
2. Trace: `3 + 2 = 5`, the trace of `A`. Determinant: `3·2 − (−3)·0 = 6`, the determinant of `A`.
3. Sum of squared entries: for `A`, `16 + 1 + 4 + 1 = 22`; for `T`, `9 + 9 + 0 + 4 = 22`. A unitary change of coordinates keeps this sum. (Reason: multiplying by a unitary matrix keeps the length of every column, and the sum of the squared column lengths is the sum of all squared entries; the same holds for rows when multiplying on the other side.)
4. `t_12 = −3` is not zero. So `q_2` is not an eigenvector: `A q_2 = −3 q_1 + 2 q_2`.

Choosing the other eigenvalue first gives a different, equally valid answer. For the eigenvalue 2: `A − 2I = [[2, −1], [2, −1]]`, so `2x_1 = x_2`, eigenvector `(1, 2)`, `q_1 = (1, 2)/sqrt(5)`, `q_2 = (−2, 1)/sqrt(5)`. Then `A q_2 = (−8 − 1, −4 + 1)/sqrt(5) = (−9, −3)/sqrt(5)`; `t_12 = [(1)(−9) + (2)(−3)]/5 = −15/5 = −3`; `t_22 = [(−2)(−9) + (1)(−3)]/5 = 15/5 = 3`. So `T = [[2, −3], [0, 3]]`. The Schur form is not unique: the order of the diagonal is a choice.

A second example where the Schur form must be complex. Take the real matrix `B = [[0, −2], [1/2, 0]]` from the original text.

1. Trace 0, determinant `0 − (−2)(1/2) = 1`. Characteristic polynomial `t² + 1`. Roots `i` and `−i`: no real eigenvalue.
2. Eigenvector for `i`: try `w = (2, −i)`. `Bw = (0·2 + (−2)(−i), (1/2)·2 + 0) = (2i, 1)`. And `i·w = (2i, −i²) = (2i, 1)`. Equal, so `w` is an eigenvector.
3. Normalise: `w*w = conj(2)·2 + conj(−i)·(−i) = 4 + (i)(−i) = 4 + 1 = 5`. `q_1 = (2, −i)/sqrt(5)`.
4. To construct a perpendicular vector `(a, b)`, solve `q_1*(a, b) = 0`: `2a + ib = 0`. Thus `ib = −2a`, and division by `i` gives `b = 2ia`. Choose `a = 1`, then divide `(1, 2i)` by its length `sqrt(1 + 4) = sqrt(5)`. This gives `q_2 = (1, 2i)/sqrt(5)`. Check: `q_1*q_2 = [conj(2)·1 + conj(−i)·2i]/5 = [2 + (i)(2i)]/5 = (2 − 2)/5 = 0`.
5. `B q_2 = ((−2)(2i), (1/2)·1)/sqrt(5) = (−4i, 1/2)/sqrt(5)`.
6. `t_12 = q_1*(B q_2) = [conj(2)(−4i) + conj(−i)(1/2)]/5 = [−8i + i/2]/5 = (−15i/2)/5 = −3i/2`.
7. `t_22 = q_2*(B q_2) = [conj(1)(−4i) + conj(2i)(1/2)]/5 = [−4i − i]/5 = −i`.
8. `T = [[i, −3i/2], [0, −i]]`. Diagonal: `i` and `−i`, the eigenvalues. Check the sum of squared moduli: `B` gives `4 + 1/4 = 17/4`; `T` gives `1 + 9/4 + 1 = 17/4`.

**In Python, line by line.** The first hand example, both orders, with SymPy.

<!-- run:077-08 -->
```python
import sympy as sp

A = sp.Matrix([[4, -1],
               [2, 1]])
t = sp.symbols("t")
print("characteristic polynomial:", sp.factor((t * sp.eye(2) - A).det()))


def schur_2x2(A, eigenvector):
    """Schur factors of a real 2 by 2 matrix from one real eigenvector: Q = [q1, q2], T = Q^T A Q."""
    q1 = eigenvector / eigenvector.norm()
    q2 = sp.Matrix([-q1[1], q1[0]])              # q1 turned by a quarter turn: perpendicular, unit length
    Q = q1.row_join(q2)
    T = sp.simplify(Q.T * A * Q)
    return Q, T


for value, vector in ((3, sp.Matrix([1, 1])), (2, sp.Matrix([1, 2]))):
    print(f"eigenvalue {value} first: A x - {value} x =", list(A * vector - value * vector))
    Q, T = schur_2x2(A, vector)
    print("  Q =", Q.tolist())
    print("  T = Q^T A Q =", T.tolist())
    print("  Q^T Q == I:", sp.simplify(Q.T * Q) == sp.eye(2), "   Q T Q^T == A:", sp.simplify(Q * T * Q.T) == A)

print("sum of squared entries of A:", sum(e ** 2 for e in A), "  of T: 9 + 9 + 4 =", 9 + 9 + 4)
```
<!-- out:077-08 -->
```text
characteristic polynomial: (t - 3)*(t - 2)
eigenvalue 3 first: A x - 3 x = [0, 0]
  Q = [[sqrt(2)/2, -sqrt(2)/2], [sqrt(2)/2, sqrt(2)/2]]
  T = Q^T A Q = [[3, -3], [0, 2]]
  Q^T Q == I: True    Q T Q^T == A: True
eigenvalue 2 first: A x - 2 x = [0, 0]
  Q = [[sqrt(5)/5, -2*sqrt(5)/5], [2*sqrt(5)/5, sqrt(5)/5]]
  T = Q^T A Q = [[2, -3], [0, 3]]
  Q^T Q == I: True    Q T Q^T == A: True
sum of squared entries of A: 22   of T: 9 + 9 + 4 = 22
```

Line by line. `(t * sp.eye(2) - A).det()` is the characteristic polynomial `det(tI − A)`, and `sp.factor` writes it as a product. The function `schur_2x2` does steps 3 to 5: normalise, turn by a quarter turn to get the perpendicular unit vector, join the two columns, and compute `Qᵀ A Q` (for a real `Q`, the adjoint is the transpose). The loop runs it for both eigenvalues and checks `QᵀQ = I` and `Q T Qᵀ = A`. The output is the two triangular matrices found by hand.

The complex example.

<!-- run:077-09 -->
```python
import sympy as sp

I = sp.I
B = sp.Matrix([[0, -2],
               [sp.Rational(1, 2), 0]])          # real, eigenvalues i and -i, not normal
w = sp.Matrix([2, -I])                           # an eigenvector for the eigenvalue i
print("B w - i w =", list(B * w - I * w))

q1 = w / sp.sqrt((w.H * w)[0])
q2 = sp.Matrix([1, 2 * I]) / sp.sqrt(5)
print("q1* q2 =", sp.simplify((q1.H * q2)[0]), "   q2* q2 =", sp.simplify((q2.H * q2)[0]))

Q = q1.row_join(q2)
T = sp.simplify(Q.H * B * Q)                     # the ADJOINT of Q on the left
print("T = Q* B Q =", T.tolist())
print("Q T Q* == B:", sp.simplify(Q * T * Q.H) == B)

wrong = sp.simplify(Q.T * B * Q)                 # the transpose mistake
print("with Q^T in place of Q*:", wrong.tolist(), "  (not upper triangular)")
print("B^T B =", (B.T * B).tolist(), "  B B^T =", (B * B.T).tolist(), "  normal:", B.T * B == B * B.T)
```
<!-- out:077-09 -->
```text
B w - i w = [0, 0]
q1* q2 = 0    q2* q2 = 1
T = Q* B Q = [[I, -3*I/2], [0, -I]]
Q T Q* == B: True
with Q^T in place of Q*: [[3*I/5, -17*I/10], [4*I/5, -3*I/5]]   (not upper triangular)
B^T B = [[1/4, 0], [0, 4]]   B B^T = [[4, 0], [0, 1/4]]   normal: False
```

Line by line. `Q.H` is the adjoint. The line `wrong = Q.T * B * Q` uses the plain transpose in place of the adjoint, on purpose: the result has a nonzero entry `4i/5` below the diagonal. With a complex `Q`, `Qᵀ` is not the inverse of `Q`, so `Qᵀ B Q` is not even similar to `B`. The last line shows `B` is not normal, which the section on normal matrices uses.

Now the library routine. `scipy.linalg.schur` returns `T` and `Z` with `A = Z T Z^H` (SciPy writes `Z` for the unitary factor and `Z^H` for its adjoint). Never trust a factorization you have not multiplied back.

<!-- run:077-10 -->
```python
import numpy as np
from scipy.linalg import schur

np.set_printoptions(precision=6, suppress=True)

A = np.array([[4.0, -1.0],
              [2.0, 1.0]])
T, Z = schur(A)                                   # real input: real Schur form by default
print("T =")
print(T)
print("Z =")
print(Z)
print("Z T Z^T = A:", np.allclose(Z @ T @ Z.T, A), "   Z^T Z = I:", np.allclose(Z.T @ Z, np.eye(2)))
print("diagonal of T:", np.diag(T), "   np.linalg.eigvals(A), real parts sorted:", np.sort(np.linalg.eigvals(A).real))
print("entry below the diagonal:", T[1, 0])

B = np.array([[0.0, -2.0],
              [0.5, 0.0]])                        # eigenvalues i and -i
T_real, Z_real = schur(B)                         # output='real' is the default for a real matrix
T_complex, Z_complex = schur(B, output="complex")
print("real Schur form of B (one 2 by 2 block):")
print(T_real)
print("complex Schur form of B: diagonal", np.round(np.diag(T_complex), 6) + 0.0)
print("moduli of its entries:")
print(np.abs(T_complex))
print("back to B from the complex form:",
      np.allclose(Z_complex @ T_complex @ Z_complex.conj().T, B))
print("|coupling entry| =", round(abs(T_complex[0, 1]), 6), "  (by hand: 3/2)")
```
<!-- out:077-10 -->
```text
T =
[[ 3. -3.]
 [ 0.  2.]]
Z =
[[ 0.707107 -0.707107]
 [ 0.707107  0.707107]]
Z T Z^T = A: True    Z^T Z = I: True
diagonal of T: [3. 2.]    np.linalg.eigvals(A), real parts sorted: [2. 3.]
entry below the diagonal: 0.0
real Schur form of B (one 2 by 2 block):
[[ 0.  -2. ]
 [ 0.5  0. ]]
complex Schur form of B: diagonal [0.+1.j 0.-1.j]
moduli of its entries:
[[1.  1.5]
 [0.  1. ]]
back to B from the complex form: True
|coupling entry| = 1.5   (by hand: 3/2)
```

Line by line.

- `T, Z = schur(A)`: note the order of the two results, `T` first.
- `Z @ T @ Z.T` multiplies back; `np.allclose` compares with `A` up to rounding. `Z.T @ Z` checks the columns of `Z` are orthonormal.
- For this matrix SciPy's `T` and `Z` equal the ones found by hand with the eigenvalue 3 first. That is not promised: the SciPy documentation shows example values with the remark that they may vary, and another version could return `[[2, −3], [0, 3]]` or flip the sign of a column. What is promised is `A = Z T Z^H`, `Z` unitary, `T` triangular; those are what the code checks.
- The entry below the diagonal is exactly `0.0`: the routine sets it.
- For the real matrix `B`, the default is the **real** Schur form, and the output is a full 2 by 2 block: nothing was made triangular, because no real triangular form exists for eigenvalues `±i`. Asking for `output="complex"` gives a triangular `T` with `i` and `−i` on the diagonal.
- The entries of SciPy's complex `T` are not the same complex numbers as the hand answer; their *moduli* are. The coupling entry has modulus 1.5, the hand value `|−3i/2| = 3/2`. The next section explains why only the modulus is determined.

The existence proof is itself a program. Here it is, for a 3 by 3 matrix, compared with SciPy.

<!-- run:077-11 -->
```python
import numpy as np
from scipy.linalg import schur


def reflector(x):
    x = np.asarray(x, dtype=complex)
    rho = np.linalg.norm(x)
    p = x[0] / abs(x[0]) if x[0] != 0 else 1.0
    v = x.copy()
    v[0] = v[0] + p * rho
    return np.eye(x.shape[0], dtype=complex) - 2.0 * np.outer(v, v.conj()) / np.vdot(v, v)


def schur_by_induction(A):
    """The existence proof as a program: one eigenvector, a unitary completion, then the smaller block."""
    A = np.asarray(A, dtype=complex)
    n = A.shape[0]
    if n == 1:
        return np.eye(1, dtype=complex), A.copy()
    values, vectors = np.linalg.eig(A)            # used only to obtain ONE eigenvector
    q = vectors[:, 0]                             # unit length
    Q1 = reflector(q)                             # Hermitian unitary; its first column is a unit multiple of q
    block = Q1.conj().T @ A @ Q1                  # [[lambda, h], [0, B]]
    V, S = schur_by_induction(block[1:, 1:])      # triangularise B
    embed = np.eye(n, dtype=complex)
    embed[1:, 1:] = V                             # diag(1, V)
    Q = Q1 @ embed
    return Q, Q.conj().T @ A @ Q


A = np.array([[0.0, 2.0, 2.0],
              [0.0, 1.0, 2.0],
              [1.0, 0.0, 1.0]])                   # the example matrix of the SciPy documentation
Q, T = schur_by_induction(A)
below = np.abs(np.tril(T, -1)).max()
print("every entry below the diagonal of our T is below 1e-12 in size:", bool(below < 1e-12))
print("Q* Q = I:", np.allclose(Q.conj().T @ Q, np.eye(3)), "   Q T Q* = A:", np.allclose(Q @ T @ Q.conj().T, A))

T_scipy, Z_scipy = schur(A, output="complex")
print("Z T Z* = A for SciPy's factors:", np.allclose(Z_scipy @ T_scipy @ Z_scipy.conj().T, A))
ours = np.sort_complex(np.round(np.diag(T), 6)) + 0.0          # + 0.0 turns any -0.0 into 0.0
theirs = np.sort_complex(np.round(np.diag(T_scipy), 6)) + 0.0
print("our diagonal, sorted:    ", ours)
print("SciPy's diagonal, sorted:", theirs)
print("np.linalg.eigvals, sorted:", np.sort_complex(np.round(np.linalg.eigvals(A), 6)) + 0.0)
print("trace of A:", np.trace(A), "  sum of the diagonal of T:", np.round(np.trace(T), 6) + 0.0)

T_real, Z_real = schur(A)                          # real Schur form
print("real Schur form (SciPy), rounded:")
print(np.round(T_real, 6) + 0.0)
block = T_real[1:, 1:]
print("its 2 by 2 block has trace", round(float(np.trace(block)), 6), "and determinant", round(float(np.linalg.det(block)), 6))
a, b2 = np.trace(block) / 2, np.linalg.det(block) - (np.trace(block) / 2) ** 2
print(f"so its eigenvalues are {a:.6f} +- {np.sqrt(b2):.6f} i")
```
<!-- out:077-11 -->
```text
every entry below the diagonal of our T is below 1e-12 in size: True
Q* Q = I: True    Q T Q* = A: True
Z T Z* = A for SciPy's factors: True
our diagonal, sorted:     [-0.329484-0.802255j -0.329484+0.802255j  2.658967+0.j      ]
SciPy's diagonal, sorted: [-0.329484-0.802255j -0.329484+0.802255j  2.658967+0.j      ]
np.linalg.eigvals, sorted: [-0.329484-0.802255j -0.329484+0.802255j  2.658967+0.j      ]
trace of A: 2.0   sum of the diagonal of T: (2+0j)
real Schur form (SciPy), rounded:
[[ 2.658967  1.424405 -1.929334]
 [ 0.       -0.329484 -0.490637]
 [ 0.        1.311789 -0.329484]]
its 2 by 2 block has trace -0.658967 and determinant 0.752172
so its eigenvalues are -0.329484 +- 0.802255 i
```

Line by line.

- `np.linalg.eig(A)` is used for one purpose: to supply one eigenvector, `vectors[:, 0]`, of unit length. The proof says "an eigenvector exists"; a program has to get it from somewhere. This is why the original text calls its proof an existence proof and not an algorithm: finding the eigenvector is the hard part, and it is the subject of lessons 076 and 078.
- `Q1 = reflector(q)` is the unitary completion, done with this lesson's reflector. `H q = alpha e_1` and `H² = I` give `H e_1 = q/alpha`: the first column of `H` is `q` times a number of modulus one. The other columns complete it to a unitary matrix.
- `block = Q1.conj().T @ A @ Q1` is the original text's `[[lambda, h], [0, B]]`.
- `block[1:, 1:]` is `B`, and the function calls itself on it: that is the induction step.
- `embed` is `diag(1, V)`, and `Q = Q1 @ embed` is the second accumulator, again on the right.
- `+ 0.0` after each rounded array turns a negative zero into a positive one (in round-to-nearest, `-0.0 + 0.0` is `+0.0`; lesson 063 shows the float `-0.0`). The real eigenvalue `2.658967` is computed as a complex number whose imaginary part is zero up to rounding, and rounding to 6 decimals leaves a zero whose sign depends on the last operations. The compiled library behind SciPy and NumPy orders those operations separately for each processor family. Without the `+ 0.0`, on 2026-12-08, SciPy's diagonal ended in `2.658967+0.j` on an x86_64 processor (the 64-bit Intel and AMD family) and in `2.658967-0.j` on an aarch64 processor (the 64-bit ARM family), with the same NumPy version. The value is the same; with `+ 0.0` the line reads `+0.j` on both. The other rounded prints get the same `+ 0.0` so that none of them can show a `-0.`; on the x86_64 machine their text did not change.

What the output shows. Every entry below the diagonal of our `T` is zero to rounding, `Q` is unitary, and `Q T Q*` gives `A` back. The diagonal agrees with SciPy's and with `np.linalg.eigvals`. The trace of `A` is 2 and the diagonal of `T` adds to 2. The last lines show the real Schur form of the same matrix: one real eigenvalue `2.658967` in a 1 by 1 block, and a 2 by 2 block whose trace and determinant give the conjugate pair `−0.329484 ± 0.802255i`.

**Picture.**

![Four panels. Three grids show the moduli of the entries of a real 4 by 4 matrix with every entry nonzero, of a real Schur form with zeros below a 2 by 2 diagonal block, and of a complex Schur form with zeros everywhere below the diagonal. The fourth panel plots the diagonal of the complex Schur form in the complex plane: 3, 1 plus 2i, 1 minus 2i and minus 1.](../../figures/077_schur_patterns.png)

Look first at the leftmost grid: a real 4 by 4 matrix with no zero entry; nothing about its eigenvalues can be read off. The third grid is the same linear map in Schur coordinates: every cell below the diagonal is hatched (zero), and the diagonal cells have moduli 3, 2.24, 2.24 and 1. The rightmost panel plots those four diagonal entries as complex numbers: `3`, `1 + 2i`, `1 − 2i`, `−1`; `sqrt(1² + 2²) ≈ 2.24` is the modulus of the pair. The second grid is a real Schur form of the same map: zeros below the diagonal except for one cell, in rows 2 to 3, where a 2 by 2 block holds the conjugate pair. Conclude: the Schur form puts the eigenvalues where you can read them, and keeps what is left above the diagonal.

**Common mistake.** Saying "the columns of Q are the eigenvectors". Only the first column is guaranteed to be one. For `A = T = diag(1, 2)` and `Q = I`, both columns are eigenvectors. In the hand example `A q_2 = −3 q_1 + 2 q_2`, which is not a multiple of `q_2`. The diagonal entry `t_22 = 2` is an eigenvalue; the column `q_2` is not its eigenvector. The next section measures how far off it is.

**Common mistake.** Using `Z.T` to multiply back a complex Schur form. For a complex `Z`, the inverse is `Z.conj().T`. The SymPy output above shows what the plain transpose gives: a matrix that is not triangular.

**Why a researcher cares.** The diagonal of the Schur form is how numerical libraries obtain the eigenvalues of a general matrix: the usual dense eigenvalue routines work toward a Schur form and read the eigenvalues from it (lesson 078 builds such an iteration; the statement about library internals is listed under Unverified in the sources). When you call an eigenvalue routine on a weight matrix or a Jacobian, a Schur form was computed on the way. Knowing this tells you what the routine can promise: a unitary `Z` and a triangular `T` with small reconstruction error. It cannot promise well-separated eigenvectors, because for some matrices they do not exist.

#### What the diagonal tells you, and what it does not

For `T = [[3, −3], [0, 2]]`, read off:

- the eigenvalues: 3 and 2, each as many times as it appears (its algebraic multiplicity);
- the trace of `A`: their sum, 5;
- the determinant of `A`: their product, 6;
- whether `A` is invertible: yes, because no diagonal entry is zero;
- the largest modulus of an eigenvalue, 3. If this largest modulus is below 1, `A^k` tends to zero. If it is above 1, the norm of `A^k` grows without bound. At exactly 1, the diagonal alone does not decide whether the powers stay bounded.

The boundary case needs the coupling. For `A = I_2`, every power is `I_2`. For `J = [[1, 1], [0, 1]]`, write `J = I_2 + N` with `N = [[0, 1], [0, 0]]`. Multiplication gives `N² = 0`, so the binomial expansion gives `J^k = I_2 + kN = [[1, k], [0, 1]]` for integer `k ≥ 0`. Applying it to the unit vector `e_2` gives length `sqrt(k² + 1)`, which grows without bound. Both matrices have eigenvalues 1 and 1. Eigenvalues on the unit circle therefore require a separate coupling check.

The diagonal does not tell you: the eigenvectors; whether there are enough eigenvectors to diagonalise; how large `A^k` can become before the long run starts; or how sensitive the eigenvalues are to small changes in `A`. Those depend on the entries above the diagonal. The next two sections are about them.

## Schur vectors, invariant flags and coupling

Write Q=[q_1,...,q_n]. From AQ=QT,

`Aq_j=Σ_(i=1)^j q_i t_ij`.

Therefore each leading subspace F_j=span(q_1,...,q_j) is invariant: any combination of its columns maps into the same subspace. The sequence

`{0}⊆F_1⊆F_2⊆...⊆F_n=C^n`

is a **complete invariant flag**, a nested list increasing one dimension at a time. The first column is an eigenvector. Column j is an eigenvector for t_jj exactly when all entries t_ij with i<j vanish, because the q_i are independent. A Schur column always is a unit vector; it is not automatically an eigenvector.

For T=[[1,K],[0,2]], q_1=e_1 is an eigenvector and q_2=e_2 satisfies Aq_2=Kq_1+2q_2. If K≠0, it is not an eigenvector. The second eigenvalue's eigenline is span((K,1)), which generally is not orthogonal to e_1. The invariant leading line F_1 is enough for Schur triangularization.

For the nonnormal nilpotent matrix N=[[0,K],[0,0]] with K≠0, N²=0, both eigenvalues are zero, and the eigenvectors form only span(e_1), since Nx=(Kx_2,0) vanishes only if x_2=0. Its Schur form can be N itself with Q=I. A full orthonormal Schur basis therefore exists even when no eigenbasis exists. Here NN*=diag(|K|²,0) while N*N=diag(0,|K|²), so N is not normal. This is a geometric coupling example, not a counterexample to Schur existence.

### Worked known Schur coordinates with complex entries

Take the explicitly known unitary matrix

`Q=[[3/5,4i/5],[4i/5,3/5]]`, and `T=[[1,2],[0,3]]`.

Column inner products give Q*Q=I. Multiplying A=QTQ* gives

`A=(1/25)[[57−24i,18+24i],[32−24i,43+24i]]`.

We are verifying a given exact factorization, not discovering one numerically. Its trace is 4 and determinant is 3, agreeing with eigenvalues 1 and 3. For q_1=(3,4i)/5 and q_2=(4i,3)/5,

`Aq_1=q_1`, and `Aq_2=2q_1+3q_2`.

So q_1's line is invariant but its perpendicular line is not. The eigenvector for 3 is 2q_1+2q_2, or equivalently q_1+q_2: T(1,1)=(3,3). Both Schur columns are orthonormal, while these two eigenlines are not orthogonal. The length of the proposed residual Aq_2−3q_2 is exactly 2.

### Phase and repeated-value freedoms

For any unitary diagonal D=diag(d_1,...,d_n), set Q'=QD and T'=D*T D. Then Q'T'Q'* =QTQ*, T' stays upper triangular and its diagonal is unchanged. Its coupling entries become `t_ij'=conjugate(d_i)t_ij d_j`. Leading subspaces and the magnitudes |t_ij| are unchanged, though displayed phases can change.

Schur coordinates are not unique. Even distinct eigenvalues permit column phases. Repeated eigenvalues can permit more freedom; for scalar A=lambda I, any unitary Q gives T=lambda I. For a repeated defective eigenvalue such as N, arbitrary changes of basis are not automatically triangular: coupling and the invariant flag still matter. Nonuniqueness is not a license to scramble columns without compensating the factorization.

### Step by step: what the columns of Q are, if they are not eigenvectors

**Two terms from the text above.** A matrix is **nilpotent** if some positive integer power is the zero matrix. Here `N ≠ 0` but `N² = 0`: after two applications, every vector reaches zero. An eigenvalue is **defective** if the dimension of its eigenspace (the number of independent eigenvectors, called its geometric multiplicity) is smaller than its algebraic multiplicity. The earlier Schur section defined algebraic multiplicity as repeated occurrences as a root of the characteristic polynomial. For this `N` with `K ≠ 0`, `det(tI − N) = t²`, so zero has algebraic multiplicity 2. Solving `Nx = 0` gives `Kx_2 = 0`, hence `x_2 = 0`: the eigenspace is the one-dimensional `span(e_1)`. Thus zero is defective. Say "two occurrences of the eigenvalue, but only one independent eigenvector".

**Say it aloud.**

- `A q_j = Σ_(i=1)^j q_i t_ij` is "A times q j equals the sum, for i from one to j, of q i times t i j". By meaning: "A sends the j-th Schur vector to a combination of the first j Schur vectors only; later ones never appear."
- `F_j = span(q_1, …, q_j)` is "F sub j is the span of the first j Schur vectors". By meaning: "all combinations of the first j columns of Q": a line for `j = 1`, a plane for `j = 2`.
- "`F_j` is invariant" by meaning: "A maps every vector of F j to a vector of F j". A vector that starts in the subspace stays in it.
- "Flag" by meaning: "a line inside a plane inside a three-dimensional space, and so on, each one inside the next".
- "Coupling" by meaning: "an entry of T above the diagonal". `t_12` says how much of `q_1` appears when `A` is applied to `q_2`.

**How to think about it.**

1. *What kind of object is `F_j`?* A subspace: a set of vectors, not a single vector. `F_1` is the eigenline of `q_1`.
2. *Where does the first formula come from?* From `AQ = QT`, read one column at a time. Column `j` of `AQ` is `A q_j`. Column `j` of `QT` is `Q` times column `j` of `T`, a combination of the columns of `Q` with the entries `t_1j, t_2j, …` as weights. Because `T` is upper triangular, the weights after position `j` are zero.
3. *When is `q_j` an eigenvector?* When that combination has only one term, `t_jj q_j`. That needs every entry above the diagonal in column `j` of `T` to be zero.
4. *How do I find an eigenvector for `t_jj`?* One can be chosen in `F_j` by solving the leading triangular system. For two columns, write `x = c_1 q_1 + c_2 q_2`. The equation for eigenvalue `t_22` is `(t_11 − t_22)c_1 + t_12 c_2 = 0`. If `t_11 ≠ t_22`, set `c_2 = 1` and obtain `c_1 = t_12/(t_22 − t_11)`. The coupling divided by the eigenvalue gap controls the tilt. If `t_11 = t_22` and `t_12 ≠ 0`, the equation forces `c_2 = 0`: only the first eigenline remains. If both the gap and coupling are zero, every nonzero combination is an eigenvector. Never divide by a zero gap.
5. *What is it not saying?* It does not say the trailing subspaces, such as the line of `q_2` alone, are invariant. In general they are not.

**By hand, every step.** The original text's family `T = [[1, K], [0, 2]]`, with `Q = I`, so that `q_1 = e_1 = (1, 0)` and `q_2 = e_2 = (0, 1)`.

1. `T e_1 = (1·1 + K·0, 0·1 + 2·0) = (1, 0) = 1·e_1`. So `e_1` is an eigenvector with eigenvalue 1, for every `K`.
2. `T e_2 = (1·0 + K·1, 0·0 + 2·1) = (K, 2) = K e_1 + 2 e_2`.
3. Is `e_2` an eigenvector for 2? Its residual is `T e_2 − 2e_2 = (K, 2) − (0, 2) = (K, 0)`, of length `|K|`. Zero only when `K = 0`.
4. The true eigenvector for 2: try `(K, 1)`. `T(K, 1) = (1·K + K·1, 2·1) = (2K, 2) = 2·(K, 1)`. Yes.
5. Angle between the two eigenvectors `(1, 0)` and `(K, 1)`, for real `K ≥ 0`: the cosine is `K/sqrt(K² + 1)`. For `K = 0`: cosine 0, angle 90°. For `K = 1`: cosine `1/sqrt(2)`, angle 45°. For `K = 3`: cosine `3/sqrt(10) ≈ 0.9487`, angle 18.43°.
6. So: the Schur vectors `e_1, e_2` are perpendicular for every `K`. The eigenvectors close up as `K` grows.

Phase freedom, with the original text's exercise 22: `D = diag(i, −1)`, `T = [[1, 2], [0, 3]]`.

1. `D*` conjugates the diagonal: `D* = diag(−i, −1)`.
2. `D*TD` has entry (i, j) equal to `conj(d_i)·t_ij·d_j`.
3. (1,1): `(−i)(1)(i) = −i² = 1`. (2,2): `(−1)(3)(−1) = 3`. The diagonal is unchanged.
4. (1,2): `conj(d_1)·2·d_2 = (−i)(2)(−1) = 2i`. The coupling changed from `2` to `2i`: same modulus, different phase.
5. (2,1): `conj(d_2)·0·d_1 = 0`. Still triangular.

This is why SciPy's coupling entry for `B` had the modulus of the hand answer and not its value: the two answers differ by column phases.

**In Python, line by line.** The original text's worked example, exactly, and the angle table.

<!-- run:077-12 -->
```python
import sympy as sp

I = sp.I
Q = sp.Matrix([[sp.Rational(3, 5), 4 * I / 5],
               [4 * I / 5, sp.Rational(3, 5)]])
T = sp.Matrix([[1, 2],
               [0, 3]])
A = (Q * T * Q.H).applyfunc(sp.expand)
print("A = Q T Q* =", (25 * A).tolist(), "/ 25")
q1, q2 = Q[:, 0], Q[:, 1]
print("A q1 - 1 q1 =", list(sp.simplify(A * q1 - q1)), "  -> q1 is an eigenvector")
r2 = sp.simplify(A * q2 - 3 * q2)
print("A q2 - 3 q2 =", list(r2), "  = 2 q1:", r2 == 2 * q1, "  length:", sp.sqrt((r2.H * r2)[0]))
e = q1 + q2
print("A (q1 + q2) - 3 (q1 + q2) =", list(sp.simplify(A * e - 3 * e)), "  -> the eigenvector for 3")
print("q1* q2 =", (q1.H * q2)[0], "   q1* (q1 + q2) =", sp.expand((q1.H * e)[0]), "  (Schur columns perpendicular; eigenvectors not)")

print()
print("T = [[1, K], [0, 2]]: angle between the two eigenlines, span(e1) and span((K, 1))")
for K in (0, 1, 3, 10, 100):
    cosine = sp.Abs(K) / sp.sqrt(K * K + 1)
    angle = sp.N(sp.acos(cosine) * 180 / sp.pi, 6)
    print(f"  K = {K:3d}: residual |T e2 - 2 e2| = {K}   angle between eigenlines = {angle} degrees")
```
<!-- out:077-12 -->
```text
A = Q T Q* = [[57 - 24*I, 18 + 24*I], [32 - 24*I, 43 + 24*I]] / 25
A q1 - 1 q1 = [0, 0]   -> q1 is an eigenvector
A q2 - 3 q2 = [6/5, 8*I/5]   = 2 q1: True   length: 2
A (q1 + q2) - 3 (q1 + q2) = [0, 0]   -> the eigenvector for 3
q1* q2 = 0    q1* (q1 + q2) = 1   (Schur columns perpendicular; eigenvectors not)

T = [[1, K], [0, 2]]: angle between the two eigenlines, span(e1) and span((K, 1))
  K =   0: residual |T e2 - 2 e2| = 0   angle between eigenlines = 90.0000 degrees
  K =   1: residual |T e2 - 2 e2| = 1   angle between eigenlines = 45.0000 degrees
  K =   3: residual |T e2 - 2 e2| = 3   angle between eigenlines = 18.4349 degrees
  K =  10: residual |T e2 - 2 e2| = 10   angle between eigenlines = 5.71059 degrees
  K = 100: residual |T e2 - 2 e2| = 100   angle between eigenlines = 0.572939 degrees
```

Line by line. `(Q * T * Q.H).applyfunc(sp.expand)` multiplies out and tidies each entry; the printed matrix is the original text's `A`, with the factor `1/25` taken out. `A * q1 - q1` is the eigenpair residual of the first Schur vector: zero. `A * q2 - 3 * q2` is the residual of the second with its diagonal entry 3: it equals `2 q_1` and has length 2, the coupling. `q1 + q2` has residual zero: it is the eigenvector for 3. The inner product `q1* (q1 + q2) = 1` is not zero: the two eigenvectors are not perpendicular, while the two Schur vectors are. The table at the end is the hand calculation for five values of `K`: at `K = 100` the two eigenlines are about half a degree apart.

The phase freedom and the symbolic residual.

<!-- run:077-13 -->
```python
import sympy as sp

I = sp.I
T = sp.Matrix([[1, 2],
               [0, 3]])
D = sp.diag(I, -1)                                # a unitary diagonal matrix: each entry has modulus 1
T_new = D.H * T * D
print("D* D =", (D.H * D).tolist())
print("D* T D =", T_new.tolist())
print("diagonal unchanged:", [T_new[0, 0], T_new[1, 1]], "   coupling entry:", T_new[0, 1], "   its modulus:", sp.Abs(T_new[0, 1]))

K = sp.symbols("K")
T_K = sp.Matrix([[1, K],
                 [0, 2]])
e1, e2 = sp.Matrix([1, 0]), sp.Matrix([0, 1])
print("T e1 - 1 e1 =", list(T_K * e1 - e1), "   T e2 - 2 e2 =", list(T_K * e2 - 2 * e2))
eigenvector = sp.Matrix([K, 1])
print("T (K, 1) - 2 (K, 1) =", list(sp.expand(T_K * eigenvector - 2 * eigenvector)))
```
<!-- out:077-13 -->
```text
D* D = [[1, 0], [0, 1]]
D* T D = [[1, 2*I], [0, 3]]
diagonal unchanged: [1, 3]    coupling entry: 2*I    its modulus: 2
T e1 - 1 e1 = [0, 0]    T e2 - 2 e2 = [K, 0]
T (K, 1) - 2 (K, 1) = [0, 0]
```

Line by line. `sp.diag(I, -1)` is the unitary diagonal `D`. `D.H * T * D` is the new triangular factor; the output is the hand result, coupling `2i` of modulus 2. The second half keeps `K` as a symbol: `T e_2 − 2e_2 = (K, 0)` and `T(K, 1) − 2(K, 1) = (0, 0)` hold for every `K`, not only the ones tried.

**Picture.**

![Three panels for T equals [[1, K], [0, 2]] with K equal to 0, 1 and 3. Each shows the two perpendicular Schur vectors as solid and dashed blue arrows along the axes and the eigenvector for the eigenvalue 2 as a dotted red arrow, which leans toward the horizontal axis as K grows.](../../figures/077_schur_vs_eigen.png)

In each panel the solid blue arrow along the horizontal axis is `q_1 = e_1` and the dashed blue arrow up the vertical axis is `q_2 = e_2`. They are at a right angle in all three panels. The thick dotted red arrow is the eigenvector for the eigenvalue 2. At `K = 0` it lies on `q_2`: Schur vector and eigenvector are the same. At `K = 1` it is at 45°. At `K = 3` it is at 18.4° from the horizontal, close to the other eigenvector (a thin dotted red line on the horizontal axis). The text in each panel gives the residual of `q_2`, equal to `K`. Conclude: the coupling measures how far the eigenvectors are from perpendicular, and the Schur vectors stay perpendicular regardless.

**Common mistake.** Reordering a Schur form by swapping columns. Swap the two columns of `Q = I` for `T = [[1, K], [0, 2]]`: the new "T" is `[[2, 0], [K, 1]]`, which has a nonzero entry below the diagonal when `K ≠ 0` and is then not upper triangular. For `K = 0` it is `diag(2, 1)`, still a valid Schur form. The original text says this: permuting rows and columns "can destroy upper triangularity". To get the eigenvalues in another order, a new Schur form must be built (the hand example did this by starting from the other eigenvector). SciPy's `schur` has a `sort` argument for this purpose.

**Why a researcher cares.** A recurrent network, or any linear map applied again and again, behaves in the short run according to the coupling, not only the eigenvalues. Take `W = [[0.9, K], [0, 0.9]]`. It is already in Schur form, and both eigenvalues are 0.9, so `W^k` shrinks to zero in the long run for every `K`. Before that, it can grow:

<!-- run:077-14 -->
```python
import numpy as np

print("W = [[0.9, K], [0, 0.9]]: both eigenvalues are 0.9 for every K")
print("   K    |W^1|     |W^5|     |W^10|    |W^50|    |W^200|    largest |W^k|   at k")
for K in (0.0, 1.0, 5.0):
    W = np.array([[0.9, K],
                  [0.0, 0.9]])
    power = np.eye(2)
    norms = []
    for k in range(1, 201):
        power = power @ W
        norms.append(np.linalg.norm(power, 2))        # the 2-norm: the largest stretch of any vector
    peak = int(np.argmax(norms))
    print(f"{K:5.1f}  {norms[0]:8.4f}  {norms[4]:8.4f}  {norms[9]:8.4f}  {norms[49]:8.4f}  {norms[199]:.2e}   "
          f"{norms[peak]:10.4f}   {peak + 1:4d}")
```
<!-- out:077-14 -->
```text
W = [[0.9, K], [0, 0.9]]: both eigenvalues are 0.9 for every K
   K    |W^1|     |W^5|     |W^10|    |W^50|    |W^200|    largest |W^k|   at k
  0.0    0.9000    0.5905    0.3487    0.0052  7.06e-10       0.9000      1
  1.0    1.5296    3.3836    3.9053    0.2864  1.57e-07       3.9126      9
  5.0    5.1571   16.4237   19.3773    1.4316  7.84e-07      19.3788      9
```

Line by line. The loop multiplies by `W` again and again and records the 2-norm of `W^k`: the largest factor by which `W^k` stretches any vector. With `K = 0` the norm is `0.9^k`, falling from the first step. With `K = 5` the norm rises to 19.38 at `k = 9` before it falls; at `k = 50` it is still 1.43, above 1. The eigenvalues are the same in all three rows. [Neural network foundations, part 2](../../../tutorial/00_nn_foundations_2_architectures.md) states the same point about backpropagation through time in section 9: "even fixed nonnormal matrices can transiently amplify directions". A gradient passed back through `k` time steps of a linear recurrence is multiplied by the transpose of `W^k`, which has the same 2-norm. So a recurrent weight matrix with every eigenvalue inside the unit circle can still multiply a gradient by 19 over nine steps. The eigenvalues alone would have predicted `0.9^9 ≈ 0.39`.

![The 2-norm of the k-th power of W against k on a logarithmic vertical axis, for coupling K equal to 0, 1 and 5. The K equals 0 curve falls in a straight line from the start. The other two rise above 1, peak at k equals 9, and then fall along curved tails whose slopes approach the slope of the K equals 0 line.](../../figures/077_transient_growth.png)

Look first at the horizontal black line at height 1. The blue curve (circles, `K = 0`) is below it from the first step and lies on the thin grey line `0.9^k`. The orange curve (squares, `K = 1`) and the red curve (triangles, `K = 5`) start above 1, rise to a peak at `k = 9`, and only later fall. Their tails remain curved on this logarithmic plot. For fixed `K > 0` and large `k`, their norms approach `Kk·0.9^(k−1)` in ratio; the investigation below derives the exact norm. Taking logarithms gives `log(||W^k||₂) ≈ k log(0.9) + log(k) + log(K/0.9)`. The slopes approach the slope of the `K = 0` line, but the extra `log(k)` keeps increasing their vertical separation from it. Conclude: the eigenvalue sets the limiting exponential rate; coupling also leaves a growing factor proportional to `k` relative to `0.9^k`.

## Why normal and Hermitian triangular forms are diagonal

Unitary similarity preserves normality: for T=Q*AQ,

`T*T=Q*A*A Q`, and `TT*=Q*AA*Q`.

Thus A normal implies T normal. Now let T be upper triangular and normal. The (1,1) entries of its normality identity are

`(T*T)_11=|t_11|²`,

`(TT*)_11=|t_11|²+Σ_(j=2)^n|t_1j|²`.

Their equality forces every t_1j for j>1 to vanish. The first column already has zeros below its diagonal, so T=diag(t_11,T_2). The lower-right block T_2 is upper triangular and normal, because the full normality identity restricts to T_2*T_2=T_2T_2*. Induction, with scalar base case, makes T diagonal. Empty sums for n=1 are zero.

Consequently a normal complex matrix has a unitary diagonal Schur form, which is an orthonormal eigenbasis. A normal matrix need not have real eigenvalues: diag(i,2) is normal. This supplies another spectral-theorem route after 075's direct invariant-complement proof, with no circular appeal to a later numerical algorithm.

For Hermitian A, T*=T under unitary similarity. A matrix that is both upper triangular and Hermitian has all off-diagonal entries zero: its entries below the diagonal are zero, and entries above are their conjugates. Each diagonal equals its own conjugate and is real. Thus its Schur form is a real diagonal, recovering the Hermitian spectral theorem.

Normality is a hypothesis. Unitarity of Q alone does not remove triangular coupling: Q=I and the nilpotent N already refute that inference. In exact arithmetic a nonzero upper triangular off-diagonal entry makes a triangular matrix nonnormal by the proved theorem. A rounded small coupling or small normality defect needs a separately justified tolerance or perturbation claim.

### Step by step: when the coupling must vanish

**Say it aloud.** Read `T*T = TT*` as "T star T equals T T star". By meaning: "T is normal: multiplying by its adjoint gives the same matrix in either order." Read `(T*T)_11 = |t_11|²` as "the one-one entry of T star T equals the squared modulus of t one one". By meaning: "the squared length of the first *column* of T." Read `(TT*)_11 = |t_11|² + Σ |t_1j|²` as "the one-one entry of T T star equals the squared modulus of t one one plus the sum of the squared moduli of the rest of row one". By meaning: "the squared length of the first *row* of T."

**How to think about it.**

1. *What do the two diagonal entries measure?* For any matrix `M`, the (j, j) entry of `M*M` is the squared length of column `j`, and the (j, j) entry of `MM*` is the squared length of row `j`. So a normal matrix has, for each `j`, a `j`-th row and a `j`-th column of equal length.
2. *Why does that force zeros in a triangular matrix?* The first column of an upper triangular `T` has one nonzero entry, `t_11`. The first row has `t_11` and the couplings `t_12, t_13, …`. Equal lengths leave no room for the couplings.
3. *Then what?* The first row and column are now clean. Remove them. The remaining block is again triangular and normal. Repeat.
4. *What is the conclusion in words?* For a normal matrix, the Schur vectors are eigenvectors: all of them. This is the orthonormal eigenbasis that lesson 075 proved by another route.
5. *What is it not saying?* It does not say every matrix with perpendicular Schur vectors is normal. Every matrix has perpendicular Schur vectors. Normality is the extra hypothesis that removes the coupling.

**By hand, every step.** `T = [[1, 2], [0, 3]]`.

1. `T* = [[1, 0], [2, 3]]` (transpose; the entries are real).
2. `T*T`: (1,1) is `1·1 + 0·0 = 1`; (1,2) is `1·2 + 0·3 = 2`; (2,1) is `2·1 + 3·0 = 2`; (2,2) is `2·2 + 3·3 = 13`. So `T*T = [[1, 2], [2, 13]]`.
3. `TT*`: (1,1) is `1·1 + 2·2 = 5`; (1,2) is `1·0 + 2·3 = 6`; (2,1) is `0·1 + 3·2 = 6`; (2,2) is `0·0 + 3·3 = 9`. So `TT* = [[5, 6], [6, 9]]`.
4. Compare the (1,1) entries: `1` and `5`. They differ by `4 = |t_12|²`. Not normal.
5. Column 1 has squared length `1² + 0² = 1`; row 1 has squared length `1² + 2² = 5`. These are the same two numbers.

Now a diagonal matrix with a nonreal entry, `T = diag(i, 2)`.

1. `T* = diag(−i, 2)`.
2. `T*T = diag((−i)(i), 2·2) = diag(1, 4)`.
3. `TT* = diag((i)(−i), 4) = diag(1, 4)`. Equal: normal.
4. `T* ≠ T`, because `−i ≠ i`: not Hermitian. Normal matrices can have nonreal eigenvalues; Hermitian ones cannot.

**In Python, line by line.**

<!-- run:077-15 -->
```python
import numpy as np

T_coupled = np.array([[1.0, 2.0],
                      [0.0, 3.0]])
T_diagonal = np.array([[1j, 0.0],
                       [0.0, 2.0]])
for name, T in (("upper triangular with coupling 2", T_coupled), ("diagonal diag(i, 2)", T_diagonal)):
    left = T.conj().T @ T                    # T* T
    right = T @ T.conj().T                   # T T*
    print(name)
    print("   (T* T)_11 =", left[0, 0].real, "   (T T*)_11 =", right[0, 0].real,
          "   difference = |t_12|^2 =", (right[0, 0] - left[0, 0]).real)
    print("   normal:", np.allclose(left, right))
```
<!-- out:077-15 -->
```text
upper triangular with coupling 2
   (T* T)_11 = 1.0    (T T*)_11 = 5.0    difference = |t_12|^2 = 4.0
   normal: False
diagonal diag(i, 2)
   (T* T)_11 = 1.0    (T T*)_11 = 1.0    difference = |t_12|^2 = 0.0
   normal: True
```

Line by line. `T.conj().T` is `T*`. `left[0, 0]` is the (1,1) entry of `T*T` and `right[0, 0]` of `TT*`. The output repeats the hand numbers: 1 and 5, difference 4, for the coupled matrix; 1 and 1 for the diagonal one.

The same idea gives one number that measures how far a matrix is from normal. The sum of all squared moduli of the entries (the squared Frobenius norm) is the same for `A` and for `T`. Split the sum for `T` into the diagonal part and the part above the diagonal:

`||A||F² = Σ |lambda_j|² + (sum of squared moduli of the entries of T above the diagonal)`.

The first part depends only on the eigenvalues. So the second part is the same for every Schur form of `A`, whatever order or phases were chosen. It is zero exactly when `A` is normal. Its square root is sometimes called the **departure from normality**.

<!-- run:077-16 -->
```python
import numpy as np
from scipy.linalg import schur

np.set_printoptions(precision=4, suppress=True)


def report(name, A):
    T, Z = schur(np.asarray(A, dtype=complex), output="complex")
    lam = np.diag(T)
    strictly_upper = np.triu(T, 1)
    total = np.linalg.norm(A) ** 2                      # squared Frobenius norm of A
    diagonal_part = np.sum(np.abs(lam) ** 2)
    coupling_part = np.linalg.norm(strictly_upper) ** 2
    print(name)
    print("   eigenvalues (the diagonal of T):", np.round(lam, 4) + 0.0)
    print(f"   trace {np.trace(A):.4f} = sum of diagonal {np.sum(lam).real:.4f};   "
          f"det {np.linalg.det(A):.4f} = product of diagonal {np.prod(lam).real:.4f}")
    print(f"   largest |eigenvalue| = {np.max(np.abs(lam)):.4f}")
    print(f"   |A|_F^2 = {total:.4f} = {diagonal_part:.4f} (diagonal) + {coupling_part:.4f} (coupling above the diagonal)")


report("symmetric [[2, 1], [1, 2]]", [[2.0, 1.0], [1.0, 2.0]])
report("rotation by a quarter turn [[0, -1], [1, 0]]", [[0.0, -1.0], [1.0, 0.0]])
report("the hand example [[4, -1], [2, 1]]", [[4.0, -1.0], [2.0, 1.0]])
report("nilpotent [[0, 5], [0, 0]]", [[0.0, 5.0], [0.0, 0.0]])
```
<!-- out:077-16 -->
```text
symmetric [[2, 1], [1, 2]]
   eigenvalues (the diagonal of T): [3.+0.j 1.+0.j]
   trace 4.0000 = sum of diagonal 4.0000;   det 3.0000 = product of diagonal 3.0000
   largest |eigenvalue| = 3.0000
   |A|_F^2 = 10.0000 = 10.0000 (diagonal) + 0.0000 (coupling above the diagonal)
rotation by a quarter turn [[0, -1], [1, 0]]
   eigenvalues (the diagonal of T): [0.+1.j 0.-1.j]
   trace 0.0000 = sum of diagonal 0.0000;   det 1.0000 = product of diagonal 1.0000
   largest |eigenvalue| = 1.0000
   |A|_F^2 = 2.0000 = 2.0000 (diagonal) + 0.0000 (coupling above the diagonal)
the hand example [[4, -1], [2, 1]]
   eigenvalues (the diagonal of T): [3.+0.j 2.+0.j]
   trace 5.0000 = sum of diagonal 5.0000;   det 6.0000 = product of diagonal 6.0000
   largest |eigenvalue| = 3.0000
   |A|_F^2 = 22.0000 = 13.0000 (diagonal) + 9.0000 (coupling above the diagonal)
nilpotent [[0, 5], [0, 0]]
   eigenvalues (the diagonal of T): [0.+0.j 0.+0.j]
   trace 0.0000 = sum of diagonal 0.0000;   det 0.0000 = product of diagonal 0.0000
   largest |eigenvalue| = 0.0000
   |A|_F^2 = 25.0000 = 0.0000 (diagonal) + 25.0000 (coupling above the diagonal)
```

Line by line. `schur(..., output="complex")` gives a triangular `T` for every input. `np.diag(T)` is the diagonal: the eigenvalues. `np.triu(T, 1)` keeps the entries strictly above the diagonal and zeroes the rest. `np.linalg.norm(A) ** 2` is the squared Frobenius norm. The four matrices: a symmetric one (normal: coupling part 0); a rotation (normal, with nonreal eigenvalues: coupling part 0); the hand example (22 = 13 + 9, the 9 being `(−3)²`); and the nilpotent matrix, where the eigenvalues say "zero matrix" (all 0) and the whole of the matrix, 25, is in the coupling.

**Picture.** No new figure here; look again at the three-panel figure of Schur vectors and eigenvectors in the last part. Its left panel, `K = 0`, is the normal case: coupling zero, eigenvectors on the Schur vectors, at a right angle. The other two panels are what "not normal" looks like.

**Common mistake.** Concluding that a matrix is normal, or "nearly diagonal", because its computed Schur form has a small coupling. The original text is exact on this: with exact numbers, any nonzero coupling means not normal. With rounded numbers, "small" needs a stated tolerance and a reason for it. Small coupling does give a small normwise distance to a normal matrix: put `D = diag(t_11, …, t_nn)`, the square `n` by `n` matrix with those diagonal entries and zeros elsewhere. In NumPy, build it with `np.diag(np.diag(T))`: the inner call extracts a vector; the outer call builds the diagonal matrix. Then `Q D Q*` is normal and `||A − Q D Q*||F = ||T − D||F`. For `T = [[0.5, 0.001], [0, 0.500001]]`, the distance to `D` is exactly `0.001` in both the two-norm and Frobenius norm. But the eigenvalue gap is only `0.000001`, so the triangular eigenvector equation gives a coordinate ratio `0.001/0.000001 = 1000`. Closeness to a normal matrix does not imply well-separated eigenvector directions or exact normality.

**Why a researcher cares.** Symmetric matrices (Hessians, covariance matrices, Gram matrices) are normal, and for them eigenvalues tell the whole story: that is why lesson 076 could analyse power iteration by eigenvalues alone. Weight matrices of networks are not symmetric and usually not normal. For them the eigenvalues are only the diagonal of the Schur form, and statements such as "the spectral radius is below one, so the dynamics are stable" leave out the coupling. The paper by Kerg and co-authors (source 7) builds a recurrent network directly on this split: its abstract proposes a connectivity structure "based on the Schur decomposition and a splitting of the Schur form into normal and non-normal parts".

## Real Schur form: invariant planes instead of individual complex lines

A real matrix can have no real eigenvector: J=[[0,−1],[1,0]] has characteristic polynomial t²+1. Its eigenvalues i and −i exist over C, but not over R. Complex Schur permits a diagonal form; a real orthogonal diagonalization with real diagonal would falsely create real eigenvalues.

Here is a real block construction. A real characteristic polynomial has conjugate roots, since substituting conjugate(z) conjugates its value. For a real eigenvalue lambda, a complex eigenvector w=u+iv satisfies Au=lambda u and Av=lambda v. At least one of the real vectors u,v is nonzero, so there is a real eigenvector. Normalize it in R^n, complete an orthogonal basis, and obtain the same block upper triangular form with a 1-by-1 real leading block.

For a nonreal eigenvalue lambda=a+ib with real b≠0, write a nonzero eigenvector w=u+iv. Expanding Aw=lambda w yields

`Au=a u−b v`, and `Av=b u+a v`.

The real vectors u,v are independent. If u=0, the first equation forces v=0 because b≠0, a contradiction. If v=c u for real c, the equations give `c(a−bc)=b+ac`, hence `−bc²=b`, impossible over R for b≠0. Thus S=span_R(u,v) is a two-dimensional real invariant plane.

In the possibly nonorthogonal ordered basis [u,v], the restricted map has matrix

`C=[[a,b],[-b,a]]`,

because its first column contains the coefficients of Au. Apply real Gram–Schmidt inside S to obtain orthonormal O_2, and complete to a real orthogonal O=[O_2,W]. Invariance of S makes the lower-left block zero:

`Oᵀ A O=[[B_2,G],[0,C_rest]]`.

B_2 is similar to C, since it describes the same restricted map in another basis. Therefore its trace is 2a, determinant a²+b², and eigenvalues are a±ib. Its displayed entries need not equal those of C; the original eigenvector components were not necessarily an orthonormal basis. Recursively apply the real construction to the real matrix C_rest, decreasing dimension by one or two. This proves a real orthogonal Schur form that is **block upper triangular** with real 1-by-1 blocks or real 2-by-2 blocks having nonreal conjugate eigenvalues. Later blocks may feed earlier blocks, just as in complex Schur.

For J, the whole space is its invariant plane. Its real Schur form may be J itself. For a complex diagonal form, use columns q_+=(1,−i)/sqrt(2) and q_-=(1,i)/sqrt(2). They are orthonormal; Jq_+=i q_+ and Jq_-=−i q_-. So Q*JQ=diag(i,−i).

Do not call every real 2-by-2 Schur block a rotation. For B=[[0,−2],[1/2,0]], trace(B)=0, det(B)=1 and the eigenvalues are ±i. But BᵀB=diag(1/4,4), whereas BBᵀ=diag(4,1/4). It is nonnormal. Any real orthogonal similarity preserves normality, so it cannot turn B into the normal rotation J. The conjugate-pair spectral data specify its eigenvalues, not all its geometry.

### Step by step: a real matrix, real arithmetic, and the 2 by 2 block

**Say it aloud.** Read `w = u + iv` as "w equals u plus i v", where `u` and `v` are real vectors: the real part and the imaginary part of a complex vector. (In this section `v` is that imaginary part, not a reflector vector.) Read `Au = a u − b v` and `Av = b u + a v` as written. By meaning: "A sends u and v to combinations of u and v, so the plane they span is mapped into itself." Read "block upper triangular" by meaning: "zeros below the diagonal, except inside 2 by 2 squares that sit on the diagonal."

**How to think about it.**

1. *What is the problem?* A real matrix can have nonreal eigenvalues. A triangular `T` has the eigenvalues on its diagonal. So a real `T` is impossible for such a matrix.
2. *What is the way out?* Stay real, and accept a 2 by 2 block on the diagonal for each conjugate pair `a ± ib`. The block is a real 2 by 2 matrix whose own eigenvalues are that pair.
3. *What takes the place of the eigenvector line?* A real plane. A complex eigenvector `w = u + iv` gives two real vectors, and `A` maps their plane into itself.
4. *How do you read the eigenvalues of a block?* From its trace and determinant: trace `= 2a`, determinant `= a² + b²`. So `a = trace/2` and `b = sqrt(determinant − a²)`.
5. *Why would anyone prefer the real form?* Real arithmetic costs half the memory and avoids complex numbers in later steps. It is what `scipy.linalg.schur` returns by default for a real input.

**By hand, every step.** `B = [[0, −2], [1/2, 0]]`, eigenvalue `i`, so `a = 0`, `b = 1`, eigenvector `w = (2, −i)` (checked in the section on the general Schur form).

1. Split `w` into real and imaginary parts: `(2, −i) = (2, 0) + i·(0, −1)`. So `u = (2, 0)` and `v = (0, −1)`.
2. `Bu = (0·2 + (−2)·0, (1/2)·2 + 0·0) = (0, 1)`.
3. The formula says `Bu = a u − b v = 0·u − 1·v = −v = (0, 1)`. Agrees.
4. `Bv = (0·0 + (−2)(−1), (1/2)·0 + 0) = (2, 0)`.
5. The formula says `Bv = b u + a v = u = (2, 0)`. Agrees.
6. Orthonormal basis of the plane: here `u` and `v` are already perpendicular (`2·0 + 0·(−1) = 0`), so divide each by its length: `o_1 = (1, 0)`, `o_2 = (0, −1)`. `O = [[1, 0], [0, −1]]`.
7. `OᵀBO`: `BO` multiplies column 2 of `B` by `−1`: `[[0, 2], [1/2, 0]]`. Then `Oᵀ` on the left multiplies row 2 by `−1`: `[[0, 2], [−1/2, 0]]`.
8. This block has trace `0 = 2a` and determinant `0·0 − 2·(−1/2) = 1 = a² + b²`. Its eigenvalues are `±i`.
9. It is not the matrix `C = [[a, b], [−b, a]] = [[0, 1], [−1, 0]]` of the original text. `C` is the matrix in the basis `[u, v]`, whose vectors have lengths 2 and 1; the block is the matrix in the orthonormal basis. Same map, same trace and determinant, different entries. The original text says "its displayed entries need not equal those of C".

Reading a block from library output. The 3 by 3 example in the general Schur section printed the block `[[−0.329484, −0.490637], [1.311789, −0.329484]]`.

1. Trace: `−0.329484 + (−0.329484) = −0.658968` from the rounded entries (SciPy's unrounded entries give the printed `−0.658967`), so `a = −0.329484`.
2. Treating the displayed entries as exact decimals gives `(−0.329484)² = 0.108559706256` and `0.490637·1.311789 = 0.643612219593`. Their sum is the determinant `0.752171925849 ≈ 0.752172` (six decimal places).
3. Subtract `a²`: `b² = 0.752171925849 − 0.108559706256 = 0.643612219593`. Therefore `b ≈ 0.802254460625`, or `0.802254` to six decimal places. Starting from the shorter rounded `b² = 0.643612` gives `b ≈ 0.802254323765`, also `0.802254` to six places.
4. The displayed block therefore estimates the eigenvalues as `−0.329484 ± 0.802254i` to six decimal places. SciPy computes from its unrounded block and prints `−0.329484 ± 0.802255i`. Rounded inputs cannot recover that last digit.

**In Python, line by line.**

<!-- run:077-17 -->
```python
import numpy as np
from scipy.linalg import schur

np.set_printoptions(precision=4, suppress=True)

# Part 1: the invariant real plane of B = [[0, -2], [1/2, 0]], by the lesson's construction.
B = np.array([[0.0, -2.0],
              [0.5, 0.0]])
u = np.array([2.0, 0.0])                    # real part of the eigenvector w = (2, -i) for the eigenvalue i
v = np.array([0.0, -1.0])                   # imaginary part of w
a, b = 0.0, 1.0                             # the eigenvalue is a + i b = i
print("B u =", B @ u, "  a u - b v =", a * u - b * v)
print("B v =", B @ v, "  b u + a v =", b * u + a * v)
O = np.column_stack([u / np.linalg.norm(u), v / np.linalg.norm(v)])   # u and v happen to be perpendicular here
block = O.T @ B @ O
print("orthonormal basis of the plane, as columns:")
print(O)
print("block O^T B O =")
print(block)
print("trace:", np.trace(block), "= 2a;  determinant:", round(float(np.linalg.det(block)), 6), "= a^2 + b^2")

# Part 2: a real 4 by 4 matrix with eigenvalues 3, 1 + 2i, 1 - 2i and -1, hidden by an orthogonal change of basis.
rng = np.random.default_rng(3)
hidden = np.array([[3.0, 1.0, 0.0, 2.0],
                   [0.0, 1.0, 4.0, 1.0],
                   [0.0, -1.0, 1.0, 0.5],
                   [0.0, 0.0, 0.0, -1.0]])
basis, _ = np.linalg.qr(rng.standard_normal((4, 4)))
A = basis @ hidden @ basis.T
T_real, Z_real = schur(A, output="real")
T_complex, Z_complex = schur(A, output="complex")
print("real Schur form, zero pattern (1 = entry larger than 1e-10 in size):")
print((np.abs(T_real) > 1e-10).astype(int))
print("complex Schur form, zero pattern:")
print((np.abs(T_complex) > 1e-10).astype(int))
print("diagonal of the complex form, sorted:", np.sort_complex(np.round(np.diag(T_complex), 6) + 0.0))
print("both forms give A back:", np.allclose(Z_real @ T_real @ Z_real.T, A),
      np.allclose(Z_complex @ T_complex @ Z_complex.conj().T, A))
```
<!-- out:077-17 -->
```text
B u = [0. 1.]   a u - b v = [0. 1.]
B v = [2. 0.]   b u + a v = [2. 0.]
orthonormal basis of the plane, as columns:
[[ 1.  0.]
 [ 0. -1.]]
block O^T B O =
[[ 0.   2. ]
 [-0.5  0. ]]
trace: 0.0 = 2a;  determinant: 1.0 = a^2 + b^2
real Schur form, zero pattern (1 = entry larger than 1e-10 in size):
[[1 1 0 1]
 [0 1 1 1]
 [0 1 1 1]
 [0 0 0 1]]
complex Schur form, zero pattern:
[[1 1 1 1]
 [0 1 1 1]
 [0 0 1 1]
 [0 0 0 1]]
diagonal of the complex form, sorted: [-1.+0.j  1.-2.j  1.+2.j  3.+0.j]
both forms give A back: True True
```

Line by line. Part 1 repeats the hand calculation: `B @ u` next to `a*u − b*v`, `B @ v` next to `b*u + a*v`, then the block in the orthonormal basis and its trace and determinant. Part 2 builds a real 4 by 4 matrix whose eigenvalues are known: `hidden` is block upper triangular with diagonal blocks `3`, `[[1, 4], [−1, 1]]` and `−1`. The middle block has trace 2 and determinant `1 + 4 = 5`, so `a = 1`, `b = sqrt(5 − 1) = 2`: eigenvalues `1 ± 2i`. `basis` is an orthogonal matrix from a QR factorization of random numbers, and `A = basis @ hidden @ basis.T` hides the structure: every entry of `A` is nonzero. `schur(A, output="real")` recovers a block triangular form: the printed pattern has one nonzero cell below the diagonal, in row 3, column 2, which is the lower-left corner of the 2 by 2 block. `output="complex"` gives a fully triangular pattern, with `1 − 2i` and `1 + 2i` on the diagonal. Both multiply back to `A`.

**Picture.** The middle grid of the four-panel figure in the general Schur section is a real Schur form of this same 4 by 4 matrix: look at rows 2 and 3, columns 2 and 3. The one cell below the diagonal that is not hatched, with modulus 1.00, belongs to the 2 by 2 block. The grid to its right is the complex form, where that cell is zero and the diagonal cells hold the moduli `sqrt(5) ≈ 2.24` of `1 ± 2i`.

**Common mistake.** Reading the diagonal of a *real* Schur form as the eigenvalues. For `B`, SciPy's default output is `[[0, −2], [0.5, 0]]`, with diagonal `(0, 0)`; the eigenvalues are `±i`. Before reading a diagonal, check the entries directly below it. If one is nonzero, a 2 by 2 block is there, and its eigenvalues come from its trace and determinant, or ask for `output="complex"`.

**Why a researcher cares.** Weight matrices and Jacobians in machine learning are real, and their nonreal eigenvalues come in conjugate pairs. A nonreal eigenvector gives an invariant real plane through its real and imaginary parts: this explains oscillation in a linear recurrence. In real Schur coordinates, leading collections of complete diagonal blocks span invariant subspaces. An individual later block's coordinate plane need not be invariant, because it can feed earlier blocks. For `T = [[3, 1, 0], [0, 0, −1], [0, 1, 0]]`, the trailing block has eigenvalues `±i`, but `T e_2 = e_1 + e_3` leaves `span(e_2, e_3)`. The original text's warning matters here: a block with eigenvalues `±i` need not be a rotation. `B` has them, and stretches some vectors by 2 and shrinks others by `1/2` on each application.

## Exact identities, stored numbers and diagnostics

All factorization theorems above use exact complex arithmetic. A finite implementation would have to declare input types, dimensions, represented zeros, norm and phase evaluation, active extraction, accumulation order, storage ownership and failure policy. The desktop explorations evaluate fixed exact fixtures; no numerical QR or Schur engine is supplied by this chapter.

Some distinctions already follow from the mathematics:

- Exact x=0 permits the identity branch. A small stored vector is a different condition. Underflow in a norm or modulus can create an observed zero without proving the original mathematical vector zero.
- The cancellation-avoiding phase choice controls one subtraction. It does not by itself prove a uniform floating-point stability theorem across every scale, dimension or datatype.
- If a represented vector w_hat is used in the **exact** formula H_tilde=I−2w_hat w_hat*, let eta=w_hat*w_hat−1. Then H_tilde*H_tilde−I=4eta w_hat w_hat*. Its induced-norm defect is 4|eta|(1+eta) when w_hat≠0. Forming the outer product and matrix in floating point adds other errors; this identity does not certify a rounded H_hat. The zero represented w_hat gives H_tilde=I separately.
- Exact full QR satisfies Q*Q=I and A=QR. Exact Schur satisfies Q*Q=I, A=QTQ* and zero entries below T's diagonal. Observed normwise defects test these relationships for stored data; they are not proofs of exact rank, exact eigenpairs or convergence.
- A given exact Schur decomposition is easy to verify by multiplication. Existence proved with eigenvectors and induction does not promise that a finite numerical iteration finds it. A cap, unresolved convergence, singular shift, arithmetic range loss or failed diagnostic must remain an honest failure or unresolved result in any later implementation.

For a future diagnostic with nonzero A one may report `||A−QR||F/||A||F` or `||A−QTQ*||F/||A||F`, and `||Q*Q−I||F`. When A=0, a relative denominator is zero; report an absolute defect or an explicitly declared zero convention. For rectangular thin Q, compare Q*Q with I_k; QQ* need not be the ambient identity. For Schur, also measure the strictly lower triangular part. Tiny reconstruction does not make every Schur column an eigenvector: the exact worked example reconstructs perfectly and still has second-column eigenpair residual 2.

### Step by step: three checks to run on any factorization a computer hands you

The original section separates what is proved for exact numbers from what can be observed for stored, rounded numbers. This part turns it into a routine.

**Say it aloud.**

- `||A − QR||F / ||A||F` is "the Frobenius norm of A minus Q R, over the Frobenius norm of A". By meaning: "the size of the reconstruction error, as a fraction of the size of A." Call it the **relative reconstruction defect**.
- `||Q*Q − I||F` is "the Frobenius norm of Q star Q minus the identity". By meaning: "how far the columns of Q are from perpendicular and unit length." Call it the **orthogonality defect**.
- "The strictly lower triangular part of T" by meaning: "the entries of T below the diagonal, which should be zero."
- `eta = ŵ*ŵ − 1` is "eta equals w hat star w hat, minus one". By meaning: "how far the squared length of the stored vector is from one."

**How to think about it.**

1. *What does each check test?* Reconstruction: do the factors multiply back to the input? Orthogonality: is `Q` what it claims to be? Shape: is `R` or `T` zero where it should be? A factorization must pass all three; each can fail alone.
2. *What would a pass prove?* That these stored numbers satisfy these relations up to the tolerance used. Nothing more.
3. *What does a pass not prove?* That the rank was found; that any column is an eigenvector; that an iteration converged; that the same code works on the next matrix.
4. *Why relative?* An error of `1e-8` is large for a matrix of size `1e-10` and tiny for one of size `1e6`. Dividing by `||A||F` removes the scale. When `A` is the zero matrix the division is not defined, and an absolute defect has to be reported in its place.
5. *What tolerance?* Double-precision floats carry about 16 significant digits. Defects around `1e-15` times a modest factor are what correct code produces on small matrices. The snippets here test against `1e-13` or `1e-10`, which allow the rounding observed in these small examples. A pass bounds the measured defects; it cannot exclude a smaller implementation error. For example, `A = Q = I_2` and `R = diag(1 + 10^−14, 1)` are not an exact factorization, yet their relative reconstruction defect is `10^−14/sqrt(2) ≈ 7.07 × 10^−15`, below both tolerances. The orthogonality and lower-triangular defects are zero.

**By hand, every step.** The original text's formula for a reflector built from a vector that is not exactly unit length. Take `ŵ = 1.001·(0.6, 0.8)`.

1. The vector `(0.6, 0.8)` has squared length `0.36 + 0.64 = 1`.
2. Scaling a vector by 1.001 scales its squared length by `1.001² = 1.002001`. So `ŵ*ŵ = 1.002001`.
3. `eta = 1.002001 − 1 = 0.002001`.
4. The original text's defect: `4|eta|(1 + eta) = 4·0.002001·1.002001`.
5. `4·0.002001 = 0.008004`. `0.008004·1.002001 = 0.008004 + 0.008004·0.002001 = 0.008004 + 0.000016016004 = 0.008020016004`.
6. So `H̃*H̃` differs from the identity by about `0.00802` in the 2-norm: an error of one part in a thousand in the length of `ŵ` gives an error of eight parts in a thousand in unitarity. The amplification factor is about 8 relative to the length error `0.001`, or about 4 relative to the squared-length error `eta = 0.002001`.

Where the formula comes from, in one line: `H̃*H̃ = (I − 2ŵŵ*)² = I − 4ŵŵ* + 4ŵ(ŵ*ŵ)ŵ* = I + 4(ŵ*ŵ − 1)ŵŵ* = I + 4·eta·ŵŵ*`, and the matrix `ŵŵ*` has 2-norm `ŵ*ŵ = 1 + eta`. To see the norm step, apply it to `ŵ`: `(ŵŵ*)ŵ = ŵ(ŵ*ŵ)`. Apply it to a vector `y` perpendicular to `ŵ`: `(ŵŵ*)y = ŵ·0 = 0`. In an orthonormal basis starting along nonzero `ŵ`, the matrix is diagonal with entries `ŵ*ŵ, 0, …, 0`. Its largest stretch is therefore `ŵ*ŵ`.

**In Python, line by line.** NumPy, floats.

<!-- run:077-18 -->
```python
import numpy as np

# Part 1: a reflector built from a vector that is not exactly unit length.
w_hat = np.array([0.6, 0.8]) * 1.001                # length 1.001, not 1
eta = float(w_hat @ w_hat) - 1.0
H_tilde = np.eye(2) - 2.0 * np.outer(w_hat, w_hat)
defect = H_tilde.T @ H_tilde - np.eye(2)
print(f"eta = w*w - 1 = {eta:.6f}")
print(f"2-norm of H*H - I: {np.linalg.norm(defect, 2):.6f}    formula 4|eta|(1 + eta): {4 * abs(eta) * (1 + eta):.6f}")

# Part 2: the three diagnostics for a computed QR of a random complex 6 by 4 matrix.
rng = np.random.default_rng(7)
A = rng.standard_normal((6, 4)) + 1j * rng.standard_normal((6, 4))
Q, R = np.linalg.qr(A, mode="reduced")
reconstruction = np.linalg.norm(A - Q @ R) / np.linalg.norm(A)
orthogonality = np.linalg.norm(Q.conj().T @ Q - np.eye(4))
below_diagonal = np.linalg.norm(np.tril(R, -1))
print("relative reconstruction defect below 1e-13:", bool(reconstruction < 1e-13), "  and exactly zero:", bool(reconstruction == 0.0))
print("thin orthogonality defect |Q*Q - I_4| below 1e-13:", bool(orthogonality < 1e-13))
print("|Q Q* - I_6| (not expected to be small for a thin Q):", round(float(np.linalg.norm(Q @ Q.conj().T - np.eye(6))), 6))
print("entries of R below the diagonal:", below_diagonal)

# Part 3: perfect reconstruction does not make a Schur column an eigenvector.
Qs = np.array([[0.6, 0.8j], [0.8j, 0.6]])
T = np.array([[1.0, 2.0], [0.0, 3.0]])
As = Qs @ T @ Qs.conj().T
q2 = Qs[:, 1]
print("Schur reconstruction defect below 1e-13:", bool(np.linalg.norm(As - Qs @ T @ Qs.conj().T) < 1e-13),
      "   eigenpair residual of the second Schur column:", round(float(np.linalg.norm(As @ q2 - 3.0 * q2)), 6))
```
<!-- out:077-18 -->
```text
eta = w*w - 1 = 0.002001
2-norm of H*H - I: 0.008020    formula 4|eta|(1 + eta): 0.008020
relative reconstruction defect below 1e-13: True   and exactly zero: False
thin orthogonality defect |Q*Q - I_4| below 1e-13: True
|Q Q* - I_6| (not expected to be small for a thin Q): 1.414214
entries of R below the diagonal: 0.0
Schur reconstruction defect below 1e-13: True    eigenpair residual of the second Schur column: 2.0
```

Line by line. Part 1 builds `H̃` from the scaled vector and prints the measured 2-norm of `H̃*H̃ − I` next to the formula: both `0.008020`. Part 2 takes NumPy's QR of a random complex 6 by 4 matrix. The reconstruction defect is below `1e-13`, and it is not exactly zero: rounding is present and small. `Q*Q` is the 4 by 4 identity to the same accuracy. `QQ*` is not the 6 by 6 identity; its distance from it is `sqrt(2) ≈ 1.414214`, because `QQ*` is a projector onto 4 of 6 dimensions and `I − QQ*` projects onto the other 2. The entries of `R` below the diagonal are exactly zero. Part 3 is the original text's last sentence as a run: the worked Schur example reconstructs to rounding, and the eigenpair residual of its second Schur column is 2.

**Picture.** The three-grid QR figure in the QR part is the shape check drawn: hatched cells are the entries that must be zero. For a Schur form, the third grid of the four-panel Schur figure is the same check.

**Common mistake.** Testing a thin `Q` with `Q @ Q.conj().T` and concluding that the routine is broken when the result is not the identity. For a tall thin `Q` the right test is `Q.conj().T @ Q` against the small identity `I_k`. The output above shows the wrong test giving `1.414214` for a correct factorization.

**Common mistake.** Comparing floats with `==`. `A == Q @ R` is false for almost every correct floating-point factorization. For a normwise diagnostic, compute a norm of the difference and compare it with a stated tolerance. `np.allclose(a, b)` instead checks each entry: `abs(a_ij − b_ij) <= atol + rtol*abs(b_ij)` (source 14). Setting only `atol=1e-12` leaves the default `rtol=1e-5`: even `np.allclose([1 + 1e-6], [1], atol=1e-12)` returns `True`. Set `rtol=0.0` for a purely absolute entrywise check, as in snippet 077-06.

**Why a researcher cares.** Experiments that use a factorization inside a training loop (orthogonal weight constraints, whitening, low-rank updates) fail quietly when the factorization degrades: the loss goes on falling and the claimed constraint no longer holds. Logging the orthogonality defect of the constrained weight once per evaluation costs one small matrix product and shows the failure at the step where it starts.

## An exact check of three provided hand factorizations

The following self-contained standard-library example uses pairs of fractions for Gaussian-rational arithmetic. It checks the fixed 2-by-2 matrices already derived above. It does not discover QR factors, run a Schur iteration, import a numerical library or call a solver. The norm and phase branches were proved before the check; arithmetic assertions do not replace those general proofs.

```python
from fractions import Fraction as F

def z(real=0, imag=0):
    return F(real), F(imag)

def add(a, b):
    return a[0] + b[0], a[1] + b[1]

def mul(a, b):
    return a[0]*b[0] - a[1]*b[1], a[0]*b[1] + a[1]*b[0]

def conj(a):
    return a[0], -a[1]

def adj(a):
    return [[conj(a[j][i]) for j in range(2)] for i in range(2)]

def product(a, b):
    return [[add(mul(a[i][0], b[0][j]), mul(a[i][1], b[1][j]))
             for j in range(2)] for i in range(2)]

identity = [[z(1), z()], [z(), z(1)]]
h1 = [[z(F(-3,5)), z(0,F(-4,5))],
      [z(0,F(4,5)), z(F(3,5))]]
x = [z(0,3), z(4)]
hx = [add(mul(h1[i][0], x[0]), mul(h1[i][1], x[1])) for i in range(2)]
assert adj(h1) == h1 and product(h1, h1) == identity
assert hx == [z(0,-5), z()]
print("reflector identity: True")

a = [[z(0,3), z(0,4)], [z(4), z(-3)]]
h2 = [[z(1), z()], [z(), z(-1)]]
q = product(h1, h2)
r = [[z(0,-5), z()], [z(), z(5)]]
d = [[z(0,-1), z()], [z(), z(1)]]
assert product(q, r) == a and product(adj(q), q) == identity
assert product(product(q, d), product(adj(d), r)) == a
assert product(adj(d), r) == [[z(5), z()], [z(), z(5)]]
assert product(product(h2, h1), r) != a
print("QR identity: True")

qs = [[z(F(3,5)), z(0,F(4,5))],
      [z(0,F(4,5)), z(F(3,5))]]
t = [[z(1), z(2)], [z(), z(3)]]
known_a = [[z(F(57,25),F(-24,25)), z(F(18,25),F(24,25))],
           [z(F(32,25),F(-24,25)), z(F(43,25),F(24,25))]]
assert product(adj(qs), qs) == identity
assert product(product(qs, t), adj(qs)) == known_a
assert product(product(adj(qs), known_a), qs) == t
print("Schur identity: True")
```

Expected output:

```text
reflector identity: True
QR identity: True
Schur identity: True
```

### Step by step: reading the exact-check program one line at a time

The program in the original section uses no complex-number type. It stores a complex number as a pair of fractions `(real part, imaginary part)` and writes the arithmetic rules out. That makes every check exact.

**Say it aloud.** Read `z(0, 3)` as "the pair zero, three": the number `3i`. Read `mul(a, b)` as "the product of the pairs a and b". Read `adj(a)` as "the adjoint of the 2 by 2 matrix a". Read `assert X == Y` as "stop with an error unless X equals Y": if the program reaches its last line, every asserted equality held.

**How to think about it.**

1. *Why pairs of fractions?* Python's own `complex` type is built from floats, and floats round: `0.1 + 0.2` is not `0.3`. A `Fraction` never rounds. A pair of them is an exact complex number with rational parts (the original text calls these Gaussian rationals).
2. *Where is `i² = −1` in the program?* In `mul`. `(a0 + a1 i)(b0 + b1 i) = a0 b0 + a0 b1 i + a1 b0 i + a1 b1 i²`. Replace `i²` by `−1` and collect: real part `a0 b0 − a1 b1`, imaginary part `a0 b1 + a1 b0`. Those are the two expressions returned.
3. *What does the program prove?* That three particular sets of 2 by 2 matrices satisfy the stated identities exactly. It does not find the factors; they are typed in.

**By hand, every step.** The first asserted product, `hx`, first entry: `h1[0][0]·x[0] + h1[0][1]·x[1]` with `h1[0][0] = −3/5`, `x[0] = 3i`, `h1[0][1] = −4i/5`, `x[1] = 4`.

1. `(−3/5)·(3i)` as pairs: `a = (−3/5, 0)`, `b = (0, 3)`. Real part: `(−3/5)·0 − 0·3 = 0`. Imaginary part: `(−3/5)·3 + 0·0 = −9/5`. Result `(0, −9/5)`, which is `−9i/5`.
2. `(−4i/5)·4`: `a = (0, −4/5)`, `b = (4, 0)`. Real: `0·4 − (−4/5)·0 = 0`. Imaginary: `0·0 + (−4/5)·4 = −16/5`. Result `(0, −16/5)`.
3. Add the pairs entry by entry: `(0 + 0, −9/5 − 16/5) = (0, −25/5) = (0, −5)`, which is `−5i`.
4. The program asserts `hx == [z(0, -5), z()]`: first entry `−5i`, second entry `0`. The first agrees with step 3.

**In Python, line by line.** The same three products, printed, so that you can see the pairs.

<!-- run:077-19 -->
```python
from fractions import Fraction as F


def z(real=0, imag=0):
    """A complex number with rational parts, stored as the pair (real part, imaginary part)."""
    return F(real), F(imag)


def mul(a, b):
    # (a0 + a1 i)(b0 + b1 i) = (a0 b0 - a1 b1) + (a0 b1 + a1 b0) i, because i*i = -1
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def conj(a):
    return a[0], -a[1]


i = z(0, 1)
print("i * i =", mul(i, i), " which is the pair for -1")
print("(3i) * (-3/5) =", mul(z(0, 3), z(F(-3, 5))), " which is -9i/5")
print("(-4i/5) * 4 =", mul(z(0, F(-4, 5)), z(4)), " which is -16i/5")
first = (mul(z(F(-3, 5)), z(0, 3))[0] + mul(z(0, F(-4, 5)), z(4))[0],
         mul(z(F(-3, 5)), z(0, 3))[1] + mul(z(0, F(-4, 5)), z(4))[1])
print("first entry of H x:", first, " which is -5i")
w = z(3, 4)
print("conj(3 + 4i) * (3 + 4i) =", mul(conj(w), w), " the squared modulus 25, with imaginary part 0")
print("Python's own complex type gives", (3 - 4j) * (3 + 4j), "and", 0.1 + 0.2, "shows why floats are not used for an exact check")
```
<!-- out:077-19 -->
```text
i * i = (Fraction(-1, 1), Fraction(0, 1))  which is the pair for -1
(3i) * (-3/5) = (Fraction(0, 1), Fraction(-9, 5))  which is -9i/5
(-4i/5) * 4 = (Fraction(0, 1), Fraction(-16, 5))  which is -16i/5
first entry of H x: (Fraction(0, 1), Fraction(-5, 1))  which is -5i
conj(3 + 4i) * (3 + 4i) = (Fraction(25, 1), Fraction(0, 1))  the squared modulus 25, with imaginary part 0
Python's own complex type gives (25+0j) and 0.30000000000000004 shows why floats are not used for an exact check
```

Line by line. `z(0, 1)` is the pair for `i`, and `mul(i, i)` returns `(−1, 0)`: the rule `i² = −1` comes out of the two formulas in `mul`. The next two lines are steps 1 and 2 of the hand work, and `first` adds them. `conj(w)` changes the sign of the second member of the pair, and `conj(w)·w` is `(25, 0)`: the squared modulus, with imaginary part exactly zero. The last line shows Python's float-based `complex` giving the same 25 here, and the float sum `0.1 + 0.2` printing `0.30000000000000004`: the reason the original program avoids floats for an exact check.

Reading the rest of the original program: `adj` builds the adjoint by swapping the indices (`a[j][i]`) and conjugating. `product` is the 2 by 2 matrix product written out. The first block asserts `h1* = h1`, `h1·h1 = I` and `h1·x = (−5i, 0)`. The second asserts `QR = A`, `Q*Q = I`, that the rephased pair gives `A`, that the rephased `R` is `5I`, and, with `!=`, that the reversed accumulator does *not* give `A`. The third asserts `Q*Q = I`, `QTQ* = A` and `Q*AQ = T` for the worked Schur example.

**Common mistake.** Taking three printed `True` lines as evidence about a general algorithm. The program checks typed-in answers for three matrices. A test like this guards the worked examples against arithmetic slips; it says nothing about other inputs. The original section says so in its first paragraph.

**Why a researcher cares.** An exact check on a tiny case is the cheapest way to find out whether a discrepancy is a bug or rounding. If a float implementation disagrees with a hand result in the third digit, an exact rational version of the same formula settles which one is wrong, with no tolerance to argue about.

## Desktop explorations

The six exact explorations cover the complex reflector, cancellation identities, accumulated QR factors and matched phases, full/thin/empty shapes, known Schur flags and coupling, and the bridge from real invariant planes to complex eigenlines. Every control changes an explicit mathematical relationship whose prediction you can make. They use bounded analytical fixture families, with no hidden eigensolver or decomposition engine.

First predict the target for x=(3i,4), then compare the displayed products Hx and H*H with the proof. Compare the real-target mistake for x=i. Next predict why H_1H_2 is the QR accumulator, and test the reversed order against reconstruction. Apply the matched phase D to Q and R and watch A stay fixed. Finally vary the coupling K in a given upper triangular Schur form: q_1 remains an eigenvector, each leading flag remains invariant, and q_2's eigenpair residual has length |K|. K=0 removes that coupling. Phase controls alter coordinates while preserving the flags.

The explorations evaluate these fixed exact relationships. They do not factor arbitrary matrices, measure floating-point cancellation or run a numerical Schur iteration. Use them to compare the products with the proofs and explain which assumptions matter.

### Step by step: the explorations as predictions you can check in the notebook

The original section describes six explorations by what they show. The companion notebook (linked in the Notebook section below) has an editable cell for each idea. Write each prediction down before you run the cell.

**Say it aloud.** A prediction is said as a full sentence with a number in it: "For x equals three i, four, the target is minus five i." Not "it should come out right."

**How to think about it.** For each exploration ask three things: which number do I change, which number do I expect to change with it, and which number must not change at all. The third is the invariant, and it is the point of the exploration.

**By hand, every step.** The predictions, each derived in an earlier part of this lesson.

1. Target for `x = (3i, 4)`: `rho = 5`, `p = i`, so `alpha = −5i`. Must not change: the length, 5.
2. Wrong real target for `x = (i)`: the formula gives `H = −1` and `Hx = −i`, not `−1`. Must not change: `H` stays unitary.
3. Accumulator: `Q = H_1 Ĥ_2` reconstructs `A`; `Ĥ_2 H_1` does not. Must not change under either order: unitarity. So unitarity cannot detect the error; reconstruction can.
4. Matched phases: `Q → QD` and `R → D*R` together leave `QR` fixed. Changing only `R` changes the product.
5. Coupling `K` in `T = [[1, K], [0, 2]]`: the residual of `q_2` is `|K|`. Must not change: `q_1` is an eigenvector, the diagonal is `(1, 2)`, the Schur vectors are perpendicular.
6. Phases `D` on a Schur form: the coupling's phase changes; its modulus and the diagonal do not.

**Common mistake.** Changing a control, watching the display, and moving on without having predicted anything. An exploration run that way confirms nothing, because any outcome would have looked plausible.

**Why a researcher cares.** The same habit, written prediction first and the invariant named, is what separates an experiment from a demonstration. The investigation in the "Thinking like a researcher" section below is laid out this way.

## Exercises

Work in exact arithmetic unless an exercise explicitly describes represented data. Show the conjugations, dimensions and relevant zero branches.

1. For x=(3i,4), derive p, alpha, v, v*v, H and Hx. Verify H*=H and H²=I entry by entry.
2. Construct the reflector for x=(0,3i,4). Derive v and its denominator, and give Hx without multiplying all nine entries. Explain how a different unit phase at x_1=0 changes the target but not the proof.
3. Explain why H=I is the right declared branch for x=0. For a nonzero scalar x=a+ib, derive H and alpha. Show why no scalar Hermitian unitary transformation maps i to 1.
4. For x=(i,it) with real t≠0, compare the leading entry of the correct v with the entry obtained from the opposite target alpha_bad=+i sqrt(1+t²). Rationalize the latter and derive its order as t tends to zero. Does the cancellation-prone choice fail algebraically in exact arithmetic?
5. Let v=(1,i). Compare v*v and vᵀv. Construct H using the correct denominator, identify its action on v and on (i,1), and explain why a transpose-based formula is not even defined here.
6. Starting from a nonzero arbitrary x, prove the two scalar identities for v*x and v*v. Then derive Hx, H*=H and H²=I without assuming x_1 real.
7. For the worked two-column A, derive H_1 A, H_2, R, Q and the positive-diagonal factors. Calculate one entry that shows the reversed Q accumulator fails reconstruction.
8. Prove by induction both the factorization invariant and preservation of already eliminated entries in rectangular QR. Explain what happens when the active vector is zero at an intermediate stage.
9. Give the dimensions of full and thin factors for a 5-by-3 matrix, a 2-by-4 matrix and a 4-by-0 matrix. Derive the correct identity for the thin Q and explain why QQ*=I is generally wrong for the 5-by-3 case.
10. Apply the declared QR construction to a zero 3-by-2 matrix. Compare rank(A), number of thin Q columns and col(A) with col(Q_t). Explain what “thin” counts.
11. Give an exact nonzero square matrix whose QR diagonal is entirely zero under this unpivoted construction. Compute its rank and explain why counting nonzero diagonal entries is wrong.
12. For R with diagonal (2i,0,−3), give the diagonal D that makes D*R have nonnegative real diagonal. State the matching Q transformation. Why does changing only R fail when the original QR is valid?
13. In Schur induction derive all four blocks of Q_1*A Q_1. Explain why the lower-left block is zero and why the upper-right block generally is not. State the dimensions and the second unitary accumulator.
14. For T=[[1,K],[0,2]] with complex K, find both eigenlines. Identify the leading invariant flag and decide precisely when e_2 is an eigenvector.
15. For N=[[0,K],[0,0]], K≠0, compute its characteristic polynomial, nullspace, square and normality defect. Reconcile two repeated eigenvalues, only one eigenline and a full Schur basis.
16. Verify the worked complex Q and A against T=[[1,2],[0,3]]. Derive Aq_2−3q_2 and its norm; find a vector on the eigenline for 3. Show directly why q_1's orthogonal complement is not invariant.
17. Prove that the eigenvalues on a Schur diagonal have the characteristic polynomial's algebraic multiplicities. Explain why off-diagonal entries can change eigenvectors without changing this polynomial.
18. Prove every leading Schur subspace invariant. Give an example where a trailing Schur subspace is not invariant, despite orthogonality of all the columns.
19. Prove a normal upper triangular matrix diagonal using its first row and column, including the induction step. Contrast a normal non-Hermitian diagonal with a Hermitian diagonal.
20. For a real A and a nonreal eigenpair (a+ib,u+iv), derive the invariant real plane and prove u,v independent. Derive its matrix in [u,v], trace and determinant. Explain why orthonormalizing the plane need not preserve that displayed matrix.
21. Verify J's two complex normalized eigenvectors and contrast its real and complex Schur forms. Show why B=[[0,−2],[1/2,0]] with the same eigenvalues cannot be orthogonally similar to J.
22. Let D=diag(i,−1) and T=[[1,2],[0,3]]. Derive D*T D and its leading flag. Then distinguish four claims: exact Schur verification, computed small reconstruction, q_2 being an eigenvector, and convergence of a future numerical Schur iteration.

## Worked solutions

1. rho=sqrt(9+16)=5 and p=i, so alpha=−5i and v=(8i,4). The conjugated self-product is 64+16=80. The outer product is [[64,32i],[-32i,16]], so H=[[-3/5,−4i/5],[4i/5,3/5]]. Conjugating after transposition restores the same matrix. Squaring gives diagonal entries 9/25+16/25=1 and off-diagonals (12i/25)−(12i/25)=0 and their conjugates. Hx has first entry −9i/5−16i/5=−5i and second −12/5+12/5=0. Every step uses conjugated products, not a bilinear squared length.

2. rho=5, p=1, alpha=−5 and v=(5,3i,4). Its self-product is 25+9+16=50. Also v*x=0+9+16=25, so 2(v*x)/(v*v)=1 and Hx=x−v=(−5,0,0). For another declared unit phase p, v=(5p,3i,4), v*v remains 50 and v*x remains 25. The result is (−5p,0,0). The target's phase changes, but v is still nonzero and all reflector identities hold.

3. For x=0 the desired target is 0; I0=0 and I*=I=I^−1. The nonzero-vector formula would divide by v*v=0, so it is excluded. For a nonzero scalar, rho=|x|, p=x/|x|, alpha=−x and v=2x. The scalar projector |v|²/|v|²=1 yields H=−1. A scalar Hermitian h is real, and unitarity says |h|=1, so h=±1. Its products with i are ±i, not 1. A general unitary scalar −i could map i to 1, but it is not Hermitian; that is a phase adjustment.

4. With rho=sqrt(1+t²), p=i, the correct leading entry is i(1+rho), of modulus 1+rho≥2. The opposite target gives i(1−rho)=−it²/(1+rho). Thus its magnitude divided by t² tends to 1/2, while the correct magnitude tends to 2. Computing 1−rho can subtract nearly equal numbers. For t≠0 the bad vector is nonzero. Its self-product is 2rho(rho−1) and its inner product with x is rho(rho−1), so the exact ratio is still one and annihilation still works. The issue is cancellation and a degeneracy at t=0, where v_bad=0 and the formula is undefined. It is not an exact-arithmetic failure for every nonzero t.

5. v*v=1+1=2, but vᵀv=1+i²=0. The correct outer product is [[1,−i],[i,1]], hence H=[[0,i],[-i,0]]. It sends v to −v: (i·i,−i)=(−1,−i). The column y=(i,1) has v*y=i−i=0, so Hy=y; direct multiplication gives (i,1). Replacing the denominator with vᵀv divides by zero for a nonzero v and loses positive-definite geometry.

6. Since x_1=p|x_1| and alpha=−p rho, conjugate(alpha)x_1=−rho|x_1| is real, even when x_1=0. Therefore v*x=rho²+rho|x_1| and v*v=rho²+rho²+2rho|x_1|. Their ratio gives 2(v*x)/(v*v)=1. The positive real denominator makes P*=P, and P²=P follows from the scalar middle v*v. Hence H*=H, H²=I−4P+4P²=I and Hx=x−v=alpha e_1. No ordered sign or real-entry hypothesis was used.

7. The first column of H_1 A is (−5i,0), as above. The second is (−12i/5+12i/5,−16/5−9/5)=(0,−5). The remaining scalar −5 gives H_2=−1, embedded as diag(1,−1). Thus R=diag(−5i,5) and Q=H_1 H_2=[[-3/5,4i/5],[4i/5,−3/5]]. The reversed Q_bad=H_2H_1=[[-3/5,−4i/5],[-4i/5,−3/5]]. Its product with the same R has (2,1) entry (−4i/5)(−5i)=−4, while A_21=4, so it fails. D=diag(−i,1) gives R'=5I and Q'=A/5. Each matching phase pair cancels in Q'D*R=QR; more directly Q'R'=A.

8. At stage zero Q^(0)A^(0)=A. If it holds at j−1, the new product equals Q^(j−1)Ĥ_jĤ_jA^(j−1)=A, since Ĥ_j²=I. Products of unitary reflectors keep Q^(j) unitary. For a previously processed column l<j, rows j,...,m are already zero because each exceeds l. The embedded trailing block mixes only these zeros, and its identity leading block leaves all other entries unchanged. The new active column has zeros below row j by annihilation. Induction gives the upper trapezoidal pattern at the end. A zero active vector uses Ĥ_j=I and alpha_j=0; it preserves both invariants without a division or rank assumption.

9. For 5×3, k=3: full Q is 5×5, full R is 5×3, thin Q is 5×3 and thin R is 3×3. For 2×4, k=2: full and thin Q are 2×2 and R is 2×4. For 4×0, k=0: full Q=I_4, full R is 4×0, thin Q is 4×0 and thin R is 0×0. The thin identity is Q_t*Q_t=I_k. In the 5×3 case, QQ* projects onto a three-dimensional column space, with a two-dimensional orthogonal complement. It cannot be I_5: its rank is 3, or it sends a nonzero complementary vector to zero.

10. Every active vector is zero, so Q_f=I_3 and R_f=0_(3×2). Thin Q has the first two coordinate columns and R_t=0_(2×2). Rank(A)=0, but Q_t has two independent columns. Col(A)={0} and col(Q_t)=span(e_1,e_2). Their inclusion is proper. Thin width is min(3,2)=2; a rank-compact factorization would be a different construction with width zero.

11. Use A=[[0,1],[0,0]]. Stage 1 has active x=(0,0); stage 2 has scalar x=0. Both reflectors are identities, so Q=I and R=A. The diagonal is (0,0). Its second column e_1 is nonzero and its first column zero, so rank(A)=1. Counting nonzero diagonal entries would give zero incorrectly. A nonzero diagonal product does certify nonsingularity for a square triangular matrix, but its converse as a general count is false: off-diagonal entries can carry rank when diagonal entries vanish.

12. D=diag(i,1,−1), with the zero entry using the declared phase 1. Then conjugate(i)(2i)=2, 1·0=0 and (−1)(−3)=3. Transform Q to QD and R to D*R, preserving QR because DD*=I. If only R changes, the new product is QD*R rather than QR. For the simple case Q=I and R=diag(2i,0,−3), these matrices already differ. Unitarity of D does not make a one-sided change invisible.

13. With unit eigenvector q and W*W=I_(n−1), q*W=0, the leading entry is q*Aq=lambda. The lower-left column W*Aq=lambda W*q=0. The upper-right row h=q*AW has shape 1×(n−1) and need not be zero; the lower-right B=W*AW is (n−1)×(n−1). A general complement vector Wz maps to qhz+WBz, so complement invariance would require h=0. After V*BV=S, use Q=Q_1 diag(1,V). Its adjoint on the left gives [[lambda,hV],[0,S]], with unitary Q and upper triangular S. Reversing this accumulator would not implement the displayed block change of coordinates.

14. For lambda=1, (T−I)x=(Kx_2,x_2), so x_2=0 and the eigenline is span(e_1). For lambda=2, (T−2I)x=(−x_1+Kx_2,0), so the eigenline is span((K,1)). This includes e_2 when K=0. In all cases F_1=span(e_1) and F_2=C² are invariant. The column e_2 is an eigenvector precisely when K=0, because Te_2−2e_2=K e_1. Its orthogonal complement to F_1 is generally not invariant.

15. χ_N(t)=t², N²=0 and ker(N)=span(e_1) because K≠0. NN*−N*N=diag(|K|²,−|K|²) is nonzero, proving nonnormality. There are two algebraic occurrences of eigenvalue zero but its eigenspace has dimension one. A Schur basis I is not an eigenbasis: Ne_1=0, Ne_2=K e_1. The leading line is invariant, and the whole space is invariant, so Schur's flag requirement is satisfied.

16. The two Q columns have squared norm (9+16)/25=1 and inner product (12i−12i)/25=0. Expanding QTQ* gives the stated A entries. Since AQ=QT, Aq_1=q_1 and Aq_2=2q_1+3q_2. Thus the residual for (3,q_2) is 2q_1, of norm 2. The vector q_1+q_2 is on the eigenline for 3 because T(1,1)=(3,3). It has squared norm 2 and could be normalized by sqrt(2). The orthogonal complement of q_1 is span(q_2); its image contains 2q_1, so it is not invariant. Trace(A)=100/25=4 and det(A)=3 follow either by direct expansion or determinant invariance of QTQ*.

17. Similarity gives det(tI−A)=det(tI−T), since det(Q*)det(Q)=1. A triangular determinant is the product of diagonal entries, giving Π(t−t_jj). Polynomial root multiplicity therefore equals the number of appearances on this diagonal, including repetitions. For T=[[0,K],[0,0]], that polynomial is t² for all K. At K=0 the eigenspace is C²; at K≠0 it is one-dimensional. The polynomial fixes eigenvalue multiplicities without fixing eigenvector geometry.

18. For each l≤j, upper triangularity yields Aq_l=Σ_(i≤l)q_i t_il, all in F_j. Linearity then makes every vector of F_j map into F_j. For the trailing line span(e_2) in T=[[1,1],[0,2]], Te_2=e_1+2e_2 does not remain in that line. Q=I is orthonormal, so orthogonality alone does not imply invariance of a trailing subspace. Invariance of orthogonal complements needs an appropriate adjoint condition, such as the normal eigenvector argument in 075.

19. For triangular normal T, the first column has only t_11 nonzero, so (T*T)_11=|t_11|². The first row has (TT*)_11=|t_11|²+Σ_(j>1)|t_1j|². Equality forces every term in that nonnegative sum to vanish. The first row and column therefore separate as a scalar direct block. Normality of the remaining block follows by reading the lower-right part of the identity, and induction ends in scalar blocks. Diag(i,2) is normal but not Hermitian. A Hermitian diagonal must equal its conjugate entrywise, so its diagonal entries are real; diag(1,2) is an example. For n=1, the off-diagonal sum is empty and the normal statement is immediate.

20. Expanding (a+ib)(u+iv) produces real part au−bv and imaginary part bu+av, yielding the two displayed actions. If u=0, Au=−bv forces v=0, contradicting the eigenvector. If v=c u, use Av=c Au to obtain c(a−bc)=b+ac, hence c²=−1, impossible for real c. Their span is a real two-dimensional invariant plane. Relative to [u,v], the columns of the map are (a,−b) and (b,a), so its matrix is [[a,b],[-b,a]], with trace 2a and determinant a²+b². Orthonormalization is an invertible basis change within the same plane, so the new block is similar and has these invariants. It is not necessarily the same matrix, since similarity by a nonorthogonal change need not preserve the original entry pattern.

21. J(1,−i)=(i,1)=i(1,−i); J(1,i)=(−i,1)=−i(1,i). Each vector has norm sqrt(2), and their conjugated inner product is 1+i²=0, proving orthonormality after normalization. Complex Schur is diag(i,−i), while real Schur can keep J as a real 2×2 block. For B, BᵀB=diag(1/4,4) and BBᵀ=diag(4,1/4), so B is nonnormal. J is normal because JᵀJ=JJᵀ=I. If B=OJOᵀ with O orthogonal, multiplication would make BᵀB=BBᵀ, a contradiction. Matching eigenvalues do not imply orthogonal similarity.

22. D*T D keeps diagonal (1,3). Its upper-right entry is conjugate(i)·2·(−1)=2i; the lower-left remains zero. In coordinates Q'=QD the first flag is unchanged because span(iq_1)=span(q_1). Exact multiplication can verify Q'*Q'=I and A=Q'T'Q'*. A small computed reconstruction is only an observed defect for stored numbers under a declared evaluation. The second Schur column has residual length |2i|=2, so it is not an eigenvector even though exact reconstruction succeeds. No such verification proves that a future finite iteration converges or meets a cap: an algorithm, its stopping conditions and its convergence claims need their own proof and evidence.

## Checkpoint

Before moving on, derive the nonzero reflector's denominator and target without replacing an adjoint by a transpose; explain the identity zero branch; write the opposite accumulator orders for A and Q; give full and thin shapes for a wide and a rank-deficient tall input; rephase Q and R together; and prove a leading Schur flag invariant without assuming every Schur vector an eigenvector. Then derive the first-row normality argument and explain why a real conjugate pair needs an invariant plane. If any answer relies on a hidden eigensolver, a diagonal rank count or an assumed invariant perpendicular complement for a general matrix, return to the corresponding derivation.

## Thinking like a researcher

### Questions to ask every time

When a unitary factorization (QR, Schur, or one built on them) appears in a paper, a library call or your own code, ask:

1. **What are the shapes?** Is `Q` square (full) or does it have `min(m, n)` columns (thin)? Which identity holds: `Q*Q = I_k` only, or also `QQ* = I_m`?
2. **Adjoint or transpose?** Is any matrix here complex? If yes, every `.T` in the code is a possible error.
3. **Which order?** Factors applied to the data accumulate on the left; the accumulated `Q` is their product in the opposite order. Does `Q R` (or `Z T Z*`) multiply back to the input?
4. **What is free?** Phases or signs of the columns of `Q`; the order of the Schur diagonal. Does the result I care about depend on a free choice?
5. **What does the diagonal claim?** For QR, the count of nonzero diagonal entries gives a lower bound on exact rank: the principal submatrix at those positions is triangular with nonzero determinant. For square `R`, all diagonal entries are nonzero exactly when `A` has full rank. The count need not equal rank when zeros occur: `[[0, 1], [0, 0]]` has rank 1 despite its zero diagonal. A threshold on rounded entries is a separate numerical policy. For complex Schur, the eigenvalues. For real Schur, the eigenvalues only where no 2 by 2 block sits.
6. **Is the matrix normal?** If yes, eigenvalues describe it fully. If no, how large is the coupling above the Schur diagonal compared with the diagonal?
7. **Exact or stored?** Is a statement a theorem about exact numbers, or an observed defect with a tolerance? Which tolerance, and why that one?
8. **Which column is an eigenvector?** In a Schur form: the first, and no other unless its couplings are zero.

### Where this lives in real systems

- **QR in libraries.** NumPy's `numpy.linalg.qr` calls LAPACK and can return stored Householder transformation data in raw mode (source 2). For complex inputs these use `U = I − tau ww*`, generally with complex `tau`, and elimination applies `U*` to reach a real target. These unitary transformations need not be Hermitian; this lesson's Hermitian reflector is a different valid convention (source 17 and snippet 077-25).
- **Orthogonal initialisation.** `torch.nn.init.orthogonal_` fills a tensor "with a (semi) orthogonal matrix" and cites Saxe, McClelland and Ganguli (sources 6 and 8). Reading its source in the PyTorch 2.15.0 installed here shows the steps: fill a matrix with standard normal numbers, call `torch.linalg.qr`, then multiply each column of `Q` by the sign of the matching diagonal entry of `R`. The last step is this lesson's rephasing; a comment in that source gives the reason as making `Q` uniform and points to Mezzadri's paper (source 9).
- **Orthogonal and unitary weights during training.** In PyTorch 2.15, `torch.nn.utils.parametrizations.orthogonal` offers `"householder"` for real tensors. Complex tensors use `"matrix_exp"` by default or can use `"cayley"`; the `"householder"` map rejects them (sources 5 and 18).
- **Schur form in libraries.** `scipy.linalg.schur` returns `T` and `Z` with `A = Z T Z^H`, real or complex on request (source 1).
- **Schur form as a model design.** Kerg and co-authors parametrise a recurrent weight matrix through its Schur form, split into a normal and a non-normal part (source 7).
- **In this repository.** `code/11_linear_algebra_lora.py` uses `torch.linalg.qr` to get orthonormal bases of the column spaces of attention weight matrices, explained in [Linear algebra, deeper](../../../tutorial/17_linear_algebra_deeper.md). [Neural network foundations, part 2](../../../tutorial/00_nn_foundations_2_architectures.md), section 9, uses the non-normal growth shown in this lesson when it discusses gradients through time. [Mathematical foundations, part 2](../../../tutorial/00_math_foundations_2_linear_algebra.md), item 18, has the real Householder formula `H = I − 2wwᵀ`.

### A small investigation

**Question.** For `W = [[r, K], [0, r]]` with `r = 0.9`, how does the largest value of `||W^k||₂` over all integers `k ≥ 0` depend on the coupling `K`?

**Prediction, written before running.** `W = rI + N` with `N = [[0, K], [0, 0]]` and `N² = 0`. For integer `k ≥ 1`, `rI` commutes with `N`, so the binomial theorem gives `W^k = Σ_(j=0)^k binom(k,j) r^(k−j) N^j`. The `j = 0` term is `r^k I`; the `j = 1` term is `k r^(k−1) N`. Each `j ≥ 2` term vanishes because `N^j = N² N^(j−2) = 0`. Thus `W^k = r^k I + k r^(k−1) N`. At `k = 0`, use `W^0 = I` separately. So `W^k = [[r^k, k r^(k−1) K], [0, r^k]]`. For large `K` the norm is close to the modulus of the top-right entry, `k r^(k−1) K`. The sequence `k r^(k−1)` grows while `(k+1) r / k > 1`, that is while `k < r/(1 − r) = 9`, and `9·0.9^8 = 10·0.9^9 = 3.87420489 ≈ 3.8742`. Prediction: the peak is at `k = 9` or `k = 10`, and it is close to `3.8742·K`: proportional to `K`.

**Method.** For `K = 1, 5, 20, 100`, multiply by `W` one hundred times, record the 2-norm of each power, and report the largest and where it occurs.

**Why a finite scan covers the question.** The scan needs a bound on every later power, as well as a check of `k = 0`.

1. Write `a = r^k > 0`, `b = Kk r^(k−1) ≥ 0` for `k ≥ 1`. Then `W^k = M = [[a, b], [0, a]]` and `MᵀM = [[a², ab], [ab, a² + b²]]`.
2. The trace of `MᵀM` is `2a² + b²`, and its determinant is `a⁴`. The quadratic formula gives its larger eigenvalue as `(2a² + b² + b sqrt(b² + 4a²))/2`. This is the square of `(sqrt(b² + 4a²) + b)/2`. Taking the positive square root gives `||W^k||₂ = (sqrt(b² + 4a²) + b)/2`. This expression increases with each nonnegative argument, and increases strictly with positive `a`.
3. From `k` to `k + 1`, `a` is multiplied by `r = 0.9 < 1`. For these positive `K`, `b` is multiplied by `0.9(k + 1)/k`. That ratio equals 1 at `k = 9` and is below 1 for every integer `k ≥ 10`. Thus the norm strictly decreases from `k = 9` onward: `a` decreases and `b` never increases. No power beyond the scan can exceed its maximum.
4. At `k = 0`, the norm is `||I_2||₂ = 1`. Each tested `K ≥ 1` gives `||W||₂ ≥ ||We_2||₂ = sqrt(r² + K²) > 1`, so this omitted initial value cannot win. The scan therefore contains the global maximum for these four inputs. The argument is about exact powers; the printed norms approximate them in floating point.

**Criterion, decided before running.** Confirmed if, for all four `K`, the peak is at `k = 9` or `10` and `peak/K` is within 2% of `3.8742`. Refuted if the peak does not scale with `K` or sits elsewhere.

<!-- run:077-20 -->
```python
import numpy as np

r = 0.9
print("predicted peak of k r^(k-1): k = 9 gives", round(9 * r ** 8, 4), " k = 10 gives", round(10 * r ** 9, 4))
W = np.array([[r, 1.0], [0.0, r]])
formula = np.array([[r ** 3, 3 * r ** 2], [0.0, r ** 3]])
print("formula W^k = [[r^k, k r^(k-1) K], [0, r^k]] checked for k = 3, K = 1:", np.allclose(W @ W @ W, formula))
print("    K    measured peak of |W^k|   at k   peak / K")
for K in (1.0, 5.0, 20.0, 100.0):
    W = np.array([[r, K],
                  [0.0, r]])
    power = np.eye(2)
    best, best_k = 0.0, 0
    for k in range(1, 101):
        power = power @ W
        size = np.linalg.norm(power, 2)
        if size > best:
            best, best_k = size, k
    print(f"{K:6.1f}   {best:20.4f}   {best_k:4d}   {best / K:8.4f}")
```
<!-- out:077-20 -->
```text
predicted peak of k r^(k-1): k = 9 gives 3.8742  k = 10 gives 3.8742
formula W^k = [[r^k, k r^(k-1) K], [0, r^k]] checked for k = 3, K = 1: True
    K    measured peak of |W^k|   at k   peak / K
   1.0                 3.9126      9     3.9126
   5.0                19.3788      9     3.8758
  20.0                77.4860      9     3.8743
 100.0               387.4209      9     3.8742
```

**Result.** The formula for `W^3` checks. The peak is at `k = 9` for all four values of `K`. The ratio `peak/K` is 3.9126, 3.8758, 3.8743 and 3.8742: within 1% of the prediction at `K = 1`, and equal to it to four decimals at `K = 100`. Confirmed.

**What would have changed my mind.** A peak that grew like `K²`, or a peak position that moved with `K`, would have refuted the two-term formula. The small excess at `K = 1` (3.9126 against 3.8742) is expected: the diagonal entries `0.9^9 ≈ 0.387` also contribute to the norm, and matter when `K` is small. What the investigation does not show: this is one 2 by 2 family with a repeated eigenvalue. With distinct eigenvalues, or more dimensions, the peak depends on all the couplings and on the gaps between eigenvalues, and no single formula this short applies. It also says nothing about a nonlinear network, where the matrix changes at each step.

### Say it in one minute

"A Householder reflector is a matrix that reverses one direction and leaves everything perpendicular to it alone. Aim it so that a chosen column lands on the first coordinate axis, and all entries below the first become zero. For complex vectors, lengths use conjugates, and the landing point has the opposite phase to the leading entry, not a sign. Doing this column by column gives QR: A equals Q R, with Q unitary and R zero below the diagonal. The reflectors multiply A on the left, newest first, so Q is their product in the other order. Schur's theorem says every square complex matrix, with no exceptions, becomes upper triangular in some orthonormal coordinate system: A equals Q T Q star. The diagonal of T holds the eigenvalues. The first column of Q is always an eigenvector; later columns are too when their above-diagonal couplings vanish; the entries above the diagonal say how each later direction feeds the earlier ones. For normal matrices those entries are all zero. For real matrices that must stay real, a conjugate pair of eigenvalues takes a two by two block. And whatever a library returns, I multiply it back and check that Q star Q is the identity before I use it."

## More practice, fully worked

Seven problems, from routine to hard. Try each before you read its solution.

### Problem 1 (routine, by hand)

Build the reflector for `x = (12, 5i)`. Give `rho`, `p`, `alpha`, `v`, `v*v`, `v*x`, `H` and `Hx`.

**Worked solution.**

1. `x*x = conj(12)·12 + conj(5i)·5i = 144 + (−5i)(5i) = 144 + 25 = 169`. `rho = 13`.
2. The leading entry 12 is a positive real number: `p = 12/12 = 1`.
3. `alpha = −p·rho = −13`. (A real target, because the leading entry is real. The second entry being imaginary does not matter.)
4. `v = (12 − (−13), 5i) = (25, 5i)`.
5. `v*v = 25·25 + (−5i)(5i) = 625 + 25 = 650`. Check: `2 rho(rho + |x_1|) = 2·13·25 = 650`.
6. `v*x = 25·12 + (−5i)(5i) = 300 + 25 = 325`. Check: `rho(rho + |x_1|) = 13·25 = 325`.
7. `2(v*x)/(v*v) = 650/650 = 1`, so `Hx = x − v = (12 − 25, 5i − 5i) = (−13, 0)`.
8. `vv* = [[25·25, 25·conj(5i)], [5i·25, 5i·conj(5i)]] = [[625, −125i], [125i, 25]]`.
9. `2vv*/650 = vv*/325 = [[25/13, −5i/13], [5i/13, 1/13]]`.
10. `H = [[1 − 25/13, 5i/13], [−5i/13, 1 − 1/13]] = [[−12/13, 5i/13], [−5i/13, 12/13]]`.
11. Check the first entry of `Hx`: `(−12/13)·12 + (5i/13)(5i) = −144/13 − 25/13 = −169/13 = −13`.

### Problem 2 (by hand, a 2 by 2 Schur factorization)

Find a Schur factorization of `M = [[1, 4], [1, 1]]` with the larger eigenvalue first. Check it with the trace, the determinant and the sum of squared entries.

**Worked solution.**

1. Trace 2, determinant `1 − 4 = −3`. `t² − 2t − 3 = (t − 3)(t + 1)`. Eigenvalues 3 and −1.
2. `M − 3I = [[−2, 4], [1, −2]]`. First row: `−2x_1 + 4x_2 = 0`, so `x_1 = 2x_2`. Eigenvector `(2, 1)`. Check: `M(2, 1) = (2 + 4, 2 + 1) = (6, 3) = 3·(2, 1)`.
3. `q_1 = (2, 1)/sqrt(5)`. Perpendicular unit vector: `q_2 = (−1, 2)/sqrt(5)`.
4. `M q_2 = (−1 + 8, −1 + 2)/sqrt(5) = (7, 1)/sqrt(5)`.
5. `t_12 = q_1*(M q_2) = (2·7 + 1·1)/5 = 15/5 = 3`.
6. `t_22 = q_2*(M q_2) = (−1·7 + 2·1)/5 = −5/5 = −1`.
7. `t_11 = 3`, `t_21 = 0`. `T = [[3, 3], [0, −1]]`.
8. Checks: trace `3 − 1 = 2`; determinant `3·(−1) = −3`; squared entries of `M`: `1 + 16 + 1 + 1 = 19`; of `T`: `9 + 9 + 0 + 1 = 19`.
9. `M` is not normal: the coupling 3 is not zero.

SymPy confirms problems 1 and 2.

<!-- run:077-21 -->
```python
import sympy as sp

I = sp.I

# Problem 1: the reflector for x = (12, 5i).
x = sp.Matrix([12, 5 * I])
rho = sp.sqrt((x.H * x)[0])
p = x[0] / sp.Abs(x[0])
alpha = -p * rho
v = x - alpha * sp.Matrix([1, 0])
vv, vx = (v.H * v)[0], (v.H * x)[0]
H = sp.eye(2) - 2 * v * v.H / vv
print("rho =", rho, "  p =", p, "  alpha =", alpha, "  v =", list(v))
print("v*v =", vv, "  v*x =", vx, "  2 (v*x)/(v*v) =", 2 * vx / vv)
print("H =", H.tolist())
print("H x =", list(H * x), "  H* == H:", H.H == H, "  H H == I:", H * H == sp.eye(2))

# Problem 2: a Schur form of M = [[1, 4], [1, 1]] with the eigenvalue 3 first.
M = sp.Matrix([[1, 4], [1, 1]])
q1 = sp.Matrix([2, 1]) / sp.sqrt(5)
q2 = sp.Matrix([-1, 2]) / sp.sqrt(5)
Q = q1.row_join(q2)
T = sp.simplify(Q.T * M * Q)
print("M (2, 1) =", list(M * sp.Matrix([2, 1])), "  T =", T.tolist(), "  Q T Q^T == M:", sp.simplify(Q * T * Q.T) == M)
print("squared entries: M", sum(e ** 2 for e in M), "  T", sum(e ** 2 for e in T))
```
<!-- out:077-21 -->
```text
rho = 13   p = 1   alpha = -13   v = [25, 5*I]
v*v = 650   v*x = 325   2 (v*x)/(v*v) = 1
H = [[-12/13, 5*I/13], [-5*I/13, 12/13]]
H x = [-13, 0]   H* == H: True   H H == I: True
M (2, 1) = [6, 3]   T = [[3, 3], [0, -1]]   Q T Q^T == M: True
squared entries: M 19   T 19
```

### Problem 3 (find and repair the error)

A colleague's reflector "works on all my real tests" and fails on complex input. The function `reflector_broken` below is theirs. Find every error and repair it.

**Worked solution.** There are three complex-arithmetic errors and two missing zero branches.

1. `np.sign(x[0].real)` uses the sign of the real part as the target's direction. The target must have the opposite *phase* to `x_1`: `−(x_1/|x_1|)·rho`.
2. `np.outer(v, v)` is `vvᵀ`. The reflector needs `vv*`: `np.outer(v, v.conj())`.
3. `v @ v` is `vᵀv`, which can be zero or nonreal for a complex `v`. The denominator must be `v*v`: `np.vdot(v, v)`.

4. When `x_1 = 0` but `x ≠ 0`, the phase must use the declared value `p = 1`; `np.sign(0) = 0` gives the wrong target. For `x = (0, 1)`, the broken code gives `H = diag(1, −1)` and `Hx = (0, −1)`: it does not clear the second entry.
5. The zero vector needs the identity branch. Otherwise `v @ v = 0`, and the formula divides by zero.

For real input the conjugation errors disappear, and the sign rule works when the leading entry is nonzero. Those real tests can pass while the two zero cases still fail. The repaired function handles both branches.

<!-- run:077-22 -->
```python
import numpy as np


def reflector_broken(x):
    x = np.asarray(x, dtype=complex)
    alpha = -np.sign(x[0].real) * np.linalg.norm(x)        # error 1: a real sign rule
    v = x.copy()
    v[0] = v[0] - alpha
    return np.eye(len(x)) - 2.0 * np.outer(v, v) / (v @ v)  # errors 2 and 3: no conjugates


def reflector_repaired(x):
    x = np.asarray(x, dtype=complex)
    rho = np.linalg.norm(x)
    if rho == 0.0:
        return np.eye(len(x), dtype=complex)
    p = x[0] / abs(x[0]) if x[0] != 0 else 1.0             # repair 1: the phase
    v = x.copy()
    v[0] = v[0] + p * rho
    return np.eye(len(x)) - 2.0 * np.outer(v, v.conj()) / np.vdot(v, v)   # repairs 2 and 3


x = np.array([1 + 1j, 1j])
for name, build in (("broken", reflector_broken), ("repaired", reflector_repaired)):
    H = build(x)
    Hx = H @ x
    unitary = np.allclose(H.conj().T @ H, np.eye(2))
    print(f"{name:9s} H x = {np.round(Hx, 6) + 0.0}   second entry zero: {bool(abs(Hx[1]) < 1e-12)}   H unitary: {unitary}")

for values in ([0.0, 1.0], [0.0, 0.0]):
    x = np.asarray(values, dtype=complex)
    print("real boundary input:", values)
    for name, build in (("broken", reflector_broken), ("repaired", reflector_repaired)):
        with np.errstate(divide="ignore", invalid="ignore"):
            H = build(x)
            Hx = H @ x
        print(f"  {name:8s} finite: {bool(np.isfinite(H).all())}   H x = {np.round(Hx, 6) + 0.0}")
```
<!-- out:077-22 -->
```text
broken    H x = [-0.683013-1.316987j  0.549038+0.183013j]   second entry zero: False   H unitary: False
repaired  H x = [-1.224745-1.224745j  0.      +0.j      ]   second entry zero: True   H unitary: True
real boundary input: [0.0, 1.0]
  broken   finite: True   H x = [ 0.+0.j -1.+0.j]
  repaired finite: True   H x = [-1.+0.j  0.+0.j]
real boundary input: [0.0, 0.0]
  broken   finite: False   H x = [nan+nanj nan+nanj]
  repaired finite: True   H x = [0.+0.j 0.+0.j]

```

The broken version returns a matrix that is not unitary and does not clear the second entry. The repaired one sends `x = (1 + i, i)` to `(−1.224745 − 1.224745i, 0)`. Check by hand: `rho = sqrt(|1 + i|² + |i|²) = sqrt(2 + 1) = sqrt(3)`; `p = (1 + i)/sqrt(2)`; `alpha = −sqrt(3)(1 + i)/sqrt(2) ≈ −1.224745·(1 + i)`.

### Problem 4 (explain aloud)

Say, in under a minute and without symbols on paper, why the second column of `Q` in a Schur factorization is usually not an eigenvector, and when it is one.

**Model answer.** "The first column of Q is an eigenvector, by construction. The second column has unit length, is perpendicular to the first, and must make their span invariant. In dimensions above two, the induction obtains it from an eigenvector of the remaining compressed matrix. When I apply A to the second column, I get a combination of the first and the second: the second times the eigenvalue on the diagonal, plus the first times the entry above the diagonal. An eigenvector would give back only itself, so the second column is an eigenvector exactly when that entry above the diagonal is zero. An eigenvector for the second eigenvalue can be chosen in that plane. With distinct diagonal entries, its tilt depends on the coupling divided by their gap; with a repeated defective eigenvalue it can lie on the first line; I get it by solving a small triangular system, not by reading a column of Q. What is always true is weaker and still useful: the first column spans an invariant line, the first two span an invariant plane, and so on. If A is normal, every entry above the diagonal is zero, and then all the columns are eigenvectors."

### Problem 5 (coding)

Write a function that takes `A`, `Z`, `T` and reports whether `A = Z T Z*` is a valid complex Schur factorization: relative reconstruction defect, orthogonality defect, and the size of the part of `T` below the diagonal. Handle `A = 0`. Use it on `scipy.linalg.schur` output, and show that it catches a swapped return pair.

**Worked solution.** NumPy and SciPy, floats.

<!-- run:077-23 -->
```python
import numpy as np
from scipy.linalg import schur


def check_schur(A, Z, T, tol=1e-10):
    """Return the three diagnostics of a claimed Schur factorization A = Z T Z*, and whether all pass."""
    A = np.asarray(A)
    n = A.shape[0]
    scale = np.linalg.norm(A)
    reconstruction = np.linalg.norm(A - Z @ T @ Z.conj().T)
    reconstruction = reconstruction / scale if scale > 0 else reconstruction   # absolute defect for A = 0
    orthogonality = np.linalg.norm(Z.conj().T @ Z - np.eye(n))
    lower = np.linalg.norm(np.tril(T, -1))
    return reconstruction, orthogonality, lower, bool(max(reconstruction, orthogonality, lower) < tol)


rng = np.random.default_rng(11)
A = rng.standard_normal((5, 5))
T, Z = schur(A, output="complex")
print("SciPy's complex Schur form passes:", check_schur(A, Z, T)[3])

T_real, Z_real = schur(A, output="real")
r, o, low, ok = check_schur(A, Z_real, T_real)
print("SciPy's real Schur form: reconstruction and orthogonality pass:", bool(max(r, o) < 1e-10),
      "  strictly lower part is zero:", bool(low < 1e-10), "  size of the lower part:", round(float(low), 4))

print("wrong order of the returned pair (Z, T swapped) passes:", check_schur(A, T, Z)[3])
print("plain transpose in place of the adjoint reconstructs A:",
      bool(np.linalg.norm(A - Z @ T @ Z.T) / np.linalg.norm(A) < 1e-10))
print("zero matrix passes without dividing by zero:", check_schur(np.zeros((2, 2)), np.eye(2), np.zeros((2, 2)))[3])

residuals = [np.linalg.norm(A @ Z[:, j] - T[j, j] * Z[:, j]) for j in range(5)]
print("eigenpair residuals of the five Schur columns:", np.round(residuals, 4))
```
<!-- out:077-23 -->
```text
SciPy's complex Schur form passes: True
SciPy's real Schur form: reconstruction and orthogonality pass: True   strictly lower part is zero: False   size of the lower part: 0.7943
wrong order of the returned pair (Z, T swapped) passes: False
plain transpose in place of the adjoint reconstructs A: False
zero matrix passes without dividing by zero: True
eigenpair residuals of the five Schur columns: [0.     0.5881 0.6871 1.6576 1.5591]
```

Line by line. `check_schur` computes the three diagnostics of the section on diagnostics; when `A` is the zero matrix it reports the absolute defect, so nothing is divided by zero. SciPy's complex form passes. Its real form passes reconstruction and orthogonality and fails the triangular test, with lower part of size 0.7943: this 5 by 5 real matrix has nonreal eigenvalues, so the real form has a 2 by 2 block. Passing `(T, Z)` in the wrong order fails. Multiplying back with the plain transpose fails. The last line prints the eigenpair residual of each Schur column with its diagonal entry: zero for the first column, between 0.59 and 1.66 for the others. A valid Schur factorization, and four of its five columns are not eigenvectors.

### Problem 6 (connects to machine learning)

PyTorch's orthogonal initialiser draws a matrix of normal random numbers, takes its QR factorization, and multiplies each column of `Q` by the sign of the matching diagonal entry of `R`. (a) Do the same in NumPy for a 4 by 4 matrix and check that the corrected pair still multiplies to the input. (b) Call `torch.nn.init.orthogonal_` on a 3 by 5 tensor: which of `W Wᵀ = I_3` and `Wᵀ W = I_5` holds, and why? (c) What does that mean for the length of `W x`?

**Worked solution.**

(a) This is the rephasing of the QR section with real numbers: `d_j = sign(r_jj)`, `Q' = QD`, `R' = DR` (for real signs `D* = D`). The product is unchanged because `D·D = I`, and the diagonal of `R'` is `|r_jj| > 0`.

(b) A 3 by 5 matrix has 3 rows in 5 dimensions. Three rows can be orthonormal in five dimensions, so `W Wᵀ = I_3` can hold. Five columns in three dimensions cannot be orthonormal (at most three can), so `Wᵀ W = I_5` cannot hold. This is the thin-QR statement "`Q_t*Q_t = I_k`, and `Q_t Q_t*` is not the identity", applied to `Wᵀ`. It is what the documentation's word "semi" in "(semi) orthogonal" refers to.

(c) `W` keeps the length of the part of `x` that lies in the span of its rows, and sends the part perpendicular to that span to zero. So `||W x|| ≤ ||x||`, with equality only for `x` in the row space.

<!-- run:077-24 -->
```python
import numpy as np
import torch

rng = np.random.default_rng(0)
G = rng.standard_normal((4, 4))                     # a matrix of independent standard normal entries

Q, R = np.linalg.qr(G)
print("signs of the diagonal of R from np.linalg.qr:", np.sign(np.diag(R)).astype(int))
signs = np.sign(np.diag(R))
Q_fixed = Q * signs                                 # multiply column j of Q by the sign of r_jj
R_fixed = signs[:, None] * R                        # and row j of R by the same sign
print("Q_fixed R_fixed = G:", np.allclose(Q_fixed @ R_fixed, G), "   diagonal of R_fixed positive:", bool(np.all(np.diag(R_fixed) > 0)))
print("Q_fixed^T Q_fixed = I:", np.allclose(Q_fixed.T @ Q_fixed, np.eye(4)))
print("singular values of Q_fixed:", np.round(np.linalg.svd(Q_fixed, compute_uv=False), 6))

torch.manual_seed(0)
W = torch.empty(3, 5, dtype=torch.float64)
torch.nn.init.orthogonal_(W)                        # PyTorch's orthogonal initialiser: 3 rows, 5 columns
print("PyTorch: W W^T = I_3:", bool(torch.allclose(W @ W.T, torch.eye(3, dtype=torch.float64), atol=1e-12)),
      "   W^T W = I_5:", bool(torch.allclose(W.T @ W, torch.eye(5, dtype=torch.float64), atol=1e-12)))
x = torch.randn(5, dtype=torch.float64)
row_space_part = W.T @ (W @ x)
print("length of W x equals length of the part of x in the row space of W:",
      bool(torch.isclose((W @ x).norm(), row_space_part.norm())))
```
<!-- out:077-24 -->
```text
signs of the diagonal of R from np.linalg.qr: [-1 -1 -1 -1]
Q_fixed R_fixed = G: True    diagonal of R_fixed positive: True
Q_fixed^T Q_fixed = I: True
singular values of Q_fixed: [1. 1. 1. 1.]
PyTorch: W W^T = I_3: True    W^T W = I_5: False
length of W x equals length of the part of x in the row space of W: True
```

Line by line. `np.sign(np.diag(R))` are the signs `d_j`; here NumPy's QR happened to return four negative diagonal entries. `Q * signs` multiplies column j by `signs[j]`; `signs[:, None] * R` multiplies row j. The product is still `G`, the diagonal is now positive, `Q_fixed` is still orthogonal, and all its singular values are 1: it stretches no direction. For the 3 by 5 PyTorch tensor, `W Wᵀ = I_3` is true and `Wᵀ W = I_5` is false. `W.T @ (W @ x)` is the part of `x` in the row space of `W`, and its length equals the length of `W x`. Why this matters for training: a square orthogonal weight matrix keeps the length of every signal passed forward and of every gradient passed back, and the abstract of the paper cited by the PyTorch documentation (source 8) says that random orthogonal initial conditions "lead to faithful propagation of gradients".

### Problem 7 (hard: read a real Schur block)

A real Schur form contains the diagonal block `[[1, 4], [−1, 1]]`. (a) Find its eigenvalues by hand. (b) Is the block normal? (c) What 2-norm growth can one application of the block produce, compared with the modulus of its eigenvalues?

**Worked solution.**

1. (a) Trace `1 + 1 = 2`, so `a = 1`. Determinant `1·1 − 4·(−1) = 5`. `b² = 5 − a² = 4`, so `b = 2`. Eigenvalues `1 ± 2i`, each of modulus `sqrt(1 + 4) = sqrt(5) ≈ 2.236`.
2. (b) Call the block `G`. `GᵀG`: the columns of `G` are `(1, −1)` and `(4, 1)`; their squared lengths are 2 and 17, and their inner product is `4 − 1 = 3`. So `GᵀG = [[2, 3], [3, 17]]`. `GGᵀ`: the rows are `(1, 4)` and `(−1, 1)`; squared lengths 17 and 2, inner product `−1 + 4 = 3`. So `GGᵀ = [[17, 3], [3, 2]]`. The two differ: not normal.
3. (c) `G` applied to the unit vector `(0, 1)` gives `(4, 1)`, of length `sqrt(17) ≈ 4.123`. So the 2-norm of `G` is at least 4.123, well above the eigenvalue modulus 2.236. One application can stretch a vector by more than the eigenvalues suggest.
4. Departure from normality by the Frobenius split: squared entries `1 + 16 + 1 + 1 = 19`; eigenvalue part `|1 + 2i|² + |1 − 2i|² = 5 + 5 = 10`; coupling part `19 − 10 = 9`, so a complex Schur form of this block has a coupling of modulus 3.
5. This is the block used in the 4 by 4 example of the real Schur part, and the conclusion repeats the original text's warning: a 2 by 2 block with a conjugate pair is not automatically a scaled rotation.

## Notebook

The companion notebook is [pq077_complex_householder_qr_and_schur_factorization.ipynb](../../../notebooks/prereq_steps/pq077_complex_householder_qr_and_schur_factorization.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the vector to reflect, the matrix to factor by QR, the 2 by 2 matrix and the eigenvalue order of the hand Schur factorization, the coupling `K`, and the matrix `W` whose powers are plotted. It draws this lesson's figures live from your numbers and ends with five "Try it" exercises with worked answers. It uses NumPy, SymPy and Matplotlib only; where this lesson calls `scipy.linalg.schur`, the notebook uses the induction program from the general Schur part, so the comparison with SciPy is in this lesson's snippets and not in the notebook.

## Sources

The source entries retain their earlier access records. For the second review, sources 2 and 5 were reopened and sources 17–19 were checked; their evidence is recorded with the review date 2026-12-08. Earlier paper entries refer to their abstract pages, not the full papers.

**Primary sources**

1. SciPy documentation (v1.18.0 manual; SciPy 1.18.1 is installed here), "scipy.linalg.schur", <https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.schur.html>, accessed 2026-12-08. "Compute Schur decomposition of a matrix"; the decomposition is `A = Z T Z^H` with `Z` unitary; `output` selects "the real or complex Schur decomposition" for a real input; `sort` "Specifies whether the upper eigenvalues should be sorted"; `T` is returned first, then `Z`; example values are marked "may vary". Used in snippets 077-10, 077-11, 077-16, 077-17 and 077-23.
2. NumPy Developers, "numpy.linalg.qr", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.qr.html>, accessed 2026-12-08. "Factor the matrix a as qr, where q is orthonormal and r is upper-triangular"; mode `'reduced'` returns shapes (M, K) and (K, N), `'complete'` returns (M, M) and (M, N); it is "an interface to the LAPACK routines dgeqrf, zgeqrf, dorgqr, and zungqr"; the raw mode's array holds "the Householder reflectors that generate q along with r". The page makes no statement about the sign or phase of the diagonal of `r`. Used in snippets 077-06, 077-07, 077-18 and 077-24.
3. NumPy Developers, "numpy.linalg.eig" and "numpy.linalg.eigvals", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html> and <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvals.html>, accessed 2026-12-08. Eigenvalues are "not necessarily ordered"; `eig` returns "normalized (unit 'length') eigenvectors, such that the column eigenvectors[:,i] is the eigenvector corresponding to the eigenvalue eigenvalues[i]". Used in snippets 077-10 and 077-11 and in the figure script.
4. NumPy Developers, "numpy.linalg.matrix_rank", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html>, accessed 2026-12-08. "Rank of the array is the number of singular values of the array that are greater than tol." Used in snippet 077-07.
5. PyTorch documentation (version 2.15), "torch.nn.utils.parametrizations.orthogonal", <https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.parametrizations.orthogonal.html>, accessed 2026-12-08. "Apply an orthogonal or unitary parametrization to a matrix or a batch of matrices"; `orthogonal_map` is one of `"matrix_exp"`, `"cayley"`, `"householder"`, with default `"matrix_exp"` "if the matrix is square or complex, "householder" otherwise". Used in "Why a researcher cares" of the reflector part.
6. PyTorch documentation (version 2.15), "torch.nn.init", <https://docs.pytorch.org/docs/2.15/nn.init.html>, accessed 2026-12-08. `orthogonal_`: "Fill the input Tensor with a (semi) orthogonal matrix", described in the paper of source 8. The steps (normal draw, `torch.linalg.qr`, multiplication of `q` by the signs of the diagonal of `r`) were read in the source code of the PyTorch 2.15.0 installed here with `inspect.getsource`. Used in problem 6 (snippet 077-24).
7. Giancarlo Kerg, Kyle Goyette, Maximilian Puelma Touzel, Gauthier Gidel, Eugene Vorontsov, Yoshua Bengio and Guillaume Lajoie, "Non-normal Recurrent Neural Network (nnRNN): learning long time dependencies while improving expressivity with transient dynamics", arXiv:1905.12080, <https://arxiv.org/abs/1905.12080>, accessed 2026-12-08. The abstract proposes a connectivity structure "based on the Schur decomposition and a splitting of the Schur form into normal and non-normal parts". Only the abstract was read.
8. Andrew M. Saxe, James L. McClelland and Surya Ganguli, "Exact solutions to the nonlinear dynamics of learning in deep linear neural networks", arXiv:1312.6120, <https://arxiv.org/abs/1312.6120>, accessed 2026-12-08. The abstract introduces "a new class of random orthogonal initial conditions on weights" and says they "lead to faithful propagation of gradients". Only the abstract was read.
9. Francesco Mezzadri, "How to generate random matrices from the classical compact groups", arXiv:math-ph/0609050, <https://arxiv.org/abs/math-ph/0609050>, accessed 2026-12-08 (also *Notices of the AMS* 54 (2007), 592–604, as stated on that page). The abstract describes generating random unitary matrices distributed by "the respective invariant measures" with an algorithm "straightforward to implement using standard linear algebra packages". The abstract does not name QR; the link between this paper and the sign correction is the comment in the PyTorch source. Only the abstract was read.
10. NumPy Developers, "numpy.vdot" and "numpy.linalg.norm", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.vdot.html> and <https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html>, accessed 2026-12-08. `vdot`: "if the first argument is complex, it is replaced by its complex conjugate in the dot product calculation". `norm` with the default `ord=None` is the 2-norm for a vector and the Frobenius norm for a matrix. Used in every NumPy snippet.
11. SymPy Development Team, "Matrices (linear algebra)", SymPy 1.14.0 documentation, <https://docs.sympy.org/latest/modules/matrices/matrices.html>, accessed 2026-12-08. The property `H`: "Return Hermite conjugate."; `T`: "Matrix transposition". Used in snippets 077-03, 077-05, 077-08, 077-09, 077-12, 077-13 and 077-21.
12. Python Software Foundation, "Built-in Types", Python 3.13 documentation, <https://docs.python.org/3.13/library/stdtypes.html>, accessed 2026-12-08. "Appending 'j' or 'J' to a numeric literal yields an imaginary number"; `c.conjugate()` is the "conjugate of the complex number c"; `abs(x)` is the "absolute value or magnitude of x". Used in snippet 077-02.
13. Python Software Foundation, "fractions — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. "The fractions module provides support for rational number arithmetic." Used in snippets 077-01 and 077-19 and in the original text's program.

14. NumPy Developers, "numpy.allclose", NumPy v2.5 Manual, <https://numpy.org/doc/2.5/reference/generated/numpy.allclose.html>, opened 2026-12-08. "element-wise equal within a tolerance"; the Notes give `absolute(a - b) <= (atol + rtol * absolute(b))`, and the signature defaults to `rtol=1e-05`. Used in the QR and diagnostics explanations.
15. NumPy Developers, "numpy.sign", NumPy v2.5 Manual, <https://numpy.org/doc/2.5/reference/generated/numpy.sign.html>, opened 2026-12-08. For complex inputs it returns "x / abs(x)" and "0 if x==0". Used in the reflector's common-mistake block.
16. NumPy Developers, "Broadcasting", NumPy v2.5 Manual, <https://numpy.org/doc/2.5/user/basics.broadcasting.html>, opened 2026-12-08. Shape comparison "starts with the trailing (i.e. rightmost) dimension". Used in the rephasing explanation.

17. LAPACK 3.12.1 documentation, "ZLARFG", <https://netlib.org/lapack/explore-html/d8/d0d/group__larfg_gad96b19d25ca0cd3fc34292a8bfaf6e4c.html>, checked for the second review dated 2026-12-08. It specifies adjoint application to reach a target "with beta real" and states "Note that H is not hermitian." Its stored coefficient is complex. Used to distinguish LAPACK's convention from this lesson's Hermitian reflector, including snippet 077-25. NumPy's LAPACK interface was rechecked at <https://numpy.org/doc/2.5/reference/generated/numpy.linalg.qr.html>.
18. PyTorch Contributors, `torch/nn/utils/parametrizations.py`, release v2.15.0, <https://raw.githubusercontent.com/pytorch/pytorch/v2.15.0/torch/nn/utils/parametrizations.py>, checked for the second review dated 2026-12-08. The complex `householder` branch raises "The householder parametrization does not support complex tensors." The `matrix_exp` and `cayley` branches use the skew-Hermitian matrix `X − X.mH`. Source 5's complex default was also rechecked. Used in both discussions of orthogonal or unitary weights during training.
19. NumPy Developers, "numpy.diag", NumPy v2.5 Manual, <https://numpy.org/doc/2.5/reference/generated/numpy.diag.html>, checked for the second review dated 2026-12-08. "Extract a diagonal or construct a diagonal array." Its example `np.diag(np.diag(x))` builds a square diagonal matrix from a square input's extracted diagonal. Used in the normality common-mistake block.

**Secondary sources to expand with**

- Wikipedia, "Schur decomposition", <https://en.wikipedia.org/wiki/Schur_decomposition>: the statement that a complex square matrix is "unitarily similar to an upper triangular matrix"; "its eigenvalues are the diagonal entries of U"; the decomposition is "not unique"; for a normal matrix the triangular factor is diagonal; the real form is quasi-triangular with 1 by 1 and 2 by 2 blocks; the Frobenius norm of the strictly upper part "is uniquely determined by A"; and "The Schur decomposition of a given matrix is numerically computed by the QR algorithm or its variants."
- Wikipedia, "Householder transformation", <https://en.wikipedia.org/wiki/Householder_transformation>: the matrix `P = I − 2vv*`, Hermitian, unitary and its own inverse, with determinant −1; the complex choice of the target's phase from the argument of `x_1`; and the attribution to Alston S. Householder's 1958 paper "Unitary Triangularization of a Nonsymmetric Matrix" in the *Journal of the ACM*. The 1958 paper itself was not opened.
- Lloyd N. Trefethen and David Bau III, *Numerical Linear Algebra*, SIAM, 1997 (book page: <https://people.maths.ox.ac.uk/trefethen/text.html>): the standard graduate text for Householder QR and the Schur factorization. Only the book's web page was opened, not the chapters.

**Unverified**

- The name "departure from normality" for the size of the part of a Schur form above the diagonal is given from general knowledge of the field; the Wikipedia page above confirms that this size is determined by the matrix, and does not use the name.
- The statement that dense eigenvalue routines in libraries work toward a Schur form is supported here only by the Wikipedia sentence quoted above; the LAPACK documentation page tried on 2026-12-08 returned "not found" and was not read. NumPy's page says only that `eigvals` uses the "_geev LAPACK routines".
- The original text's links to earlier lessons were left as they are and were not re-audited.
