# 076 Power, inverse, and Rayleigh quotient iteration

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. The added parts use one small real matrix, `A = [[2, 1], [1, 2]]`, from the first page to the last, so that every statement of the original text can be checked with whole numbers and fractions.

## Prerequisites and current scope

[075 complex geometry, normal spectra and residuals](075_complex_inner_products_normal_spectra_and_eigenpair_residuals.md) proves
the unitary eigenbasis used throughout this chapter, and explains phase, line
projectors and residual backward error. Its independent mathematical acceptance (not included in public edition)
records the proof gate; the linked prerequisite is its accepted canonical chapter. [018 complex arithmetic](../../lessons/02_algebra/018_complex_numbers_and_rotations.md)
supplies modulus and phase; [037 sequences](../../lessons/05_calculus/037_real_numbers_sequences_and_completeness.md)
supplies convergence; [027 orthogonality and least squares](../../lessons/03_linear_algebra/027_orthogonality_least_squares_and_qr.md)
and [067 numerical QR](../../lessons/08_deeper_linear_algebra/067_numerical_orthogonality_householder_qr_and_least_squares.md)
explain the exact solve geometry. [063 rounding](../../lessons/07_scientific_python/063_floating_point_rounding_and_error.md),
[064 representation contracts](../../lessons/07_scientific_python/064_numpy_dtypes_ownership_and_numerical_contracts.md)
and [069 uncertainty-aware spectral claims](../../lessons/08_deeper_linear_algebra/069_singular_value_perturbations_and_uncertainty_aware_rank.md)
explain why a computed small number is not automatically a theorem certificate.

This chapter supplies exact teaching and a bounded exact analytic desktop panel.
The panel evaluates declared closed laws and does not perform a numerical linear
solve. All project-derived numerical records are explicitly unavailable. The
exact inverse and Rayleigh quotient proofs assume exact invertible linear solves;
those proofs do not certify a finite computed solve or a numerical study.

### Step by step: what you must have in hand before the first formula

The original section lists earlier lessons. This part turns that list into four ideas, each done once by hand on the matrix that the rest of the added text uses. If any of the four is new, stop here and work it until you can do it without looking.

A note on the words of the scope paragraph. "Exact teaching" means that every result in the original text is a proved statement about exact numbers. "Exact invertible linear solves" means: the proofs assume that an equation `M y = x` is solved with no rounding at all. A computer does not do that. The added parts keep the two apart: `fractions.Fraction` gives exact arithmetic, and floats (Python `float`, NumPy `float64`) give rounded arithmetic. Each snippet says which one it uses.

A note on four words from [lesson 075](075_complex_inner_products_normal_spectra_and_eigenpair_residuals.md) that the original text uses on every page.

- **Hermitian.** A matrix that equals its own conjugate transpose, `A = A*`. For a matrix of real numbers this is the same as **symmetric**: the entry in row i, column j equals the entry in row j, column i. The running example `[[2, 1], [1, 2]]` is real and symmetric, so it is Hermitian.
- **Normal.** A matrix with `A*A = AA*`. Every Hermitian matrix is normal. A normal matrix has an orthonormal set of eigenvectors that spans the whole space (lesson 075 proves this). That set is the "unitary eigenbasis".
- **Unitary.** A square matrix `Q` with `Q*Q = I`: its columns have length one and are perpendicular to each other. For real numbers the word is **orthogonal**.
- **Eigenline.** The set of all multiples of one eigenvector. A line through the origin. The vectors `(1, 1)`, `(-1, -1)` and `(5, 5)` are three different vectors on one eigenline.

#### Idea 1: an eigenvector keeps its line; the eigenvalue is the stretch factor

**Say it aloud.** Read `A q = lambda q` as "A times q equals lambda times q". By meaning: "multiplying the vector q by the matrix A gives back the same vector, scaled by the number lambda." The vector `q` is an **eigenvector**; the number `lambda` is its **eigenvalue**. Do not say "A equals lambda". A matrix is not a number. The equation holds for this one vector `q`, not for every vector.

**How to think about it.**

1. *What kind of object is each symbol?* `A` is a square matrix (a table of numbers). `q` is a nonzero vector (a column of numbers). `lambda` is one number.
2. *What is fixed and what varies?* The matrix is fixed. A real 2 by 2 symmetric matrix has two perpendicular unit eigenvectors forming a basis. With distinct eigenvalues these give exactly two eigenlines. With a repeated eigenvalue the matrix is `lambda I`, and every nonzero vector is an eigenvector: `2I (1, t) = 2(1, t)` for every real `t`.
3. *What would break it?* The zero vector satisfies `A 0 = lambda 0` for every `lambda`, so it tells nothing. An eigenvector is nonzero by definition.
4. *What is the smallest example?* The one below.
5. *What is it not saying?* It does not say `q` is unique. Any nonzero multiple of an eigenvector is an eigenvector with the same eigenvalue. That is why the lesson talks about lines.

**By hand, every step.** Take `A = [[2, 1], [1, 2]]` and test the vector `(1, 1)`.

1. First entry of `A (1, 1)`: row one of `A` is `(2, 1)`. Multiply entry by entry and add: `2·1 + 1·1 = 3`. (Definition of matrix times vector.)
2. Second entry: row two is `(1, 2)`: `1·1 + 2·1 = 3`. (Same definition.)
3. So `A (1, 1) = (3, 3)`.
4. Factor out 3: `(3, 3) = 3·(1, 1)`. (Scalar multiple of a vector.)
5. Conclusion: `(1, 1)` is an eigenvector of `A` with eigenvalue 3.

Now test `(1, -1)`.

1. First entry: `2·1 + 1·(-1) = 1`.
2. Second entry: `1·1 + 2·(-1) = -1`.
3. So `A (1, -1) = (1, -1) = 1·(1, -1)`.
4. Conclusion: `(1, -1)` is an eigenvector with eigenvalue 1.

Check by a different route. The sum of the eigenvalues must equal the sum of the diagonal entries (the trace): `3 + 1 = 4` and `2 + 2 = 4`. The product of the eigenvalues must equal the determinant: `3·1 = 3` and `2·2 − 1·1 = 3`. Both agree. ([Lesson 026](../03_linear_algebra/026_determinants_and_eigenvalues.md) derives these two facts.)

#### Idea 2: length, unit vector, and "normalise"

**Say it aloud.** Read `||x||` as "the norm of x" or "the length of x". By meaning: "the square root of the sum of squared moduli, `sqrt(Σ_j |x_j|²)`. For real entries these are ordinary squares." Read `x / ||x||` as "x divided by its length", or "x normalised". By meaning: "the vector that points the same way as x and has length one."

**How to think about it.** Length is a number that is zero only for the zero vector. To **normalise** is to divide every entry by the length. Ask before dividing: is the length zero? If it is, there is no direction to keep, and the operation is not defined. The original text says this as "a zero vector cannot be normalized".

**By hand, every step.** Normalise `(2, 1)`.

1. Square each entry: `2² = 4`, `1² = 1`.
2. Add: `4 + 1 = 5`.
3. Take the square root: `||(2, 1)|| = sqrt(5)`, about 2.236.
4. Divide each entry: `(2/sqrt(5), 1/sqrt(5))`, about `(0.894, 0.447)`.

Check: the new vector must have length one. `(2/sqrt(5))² + (1/sqrt(5))² = 4/5 + 1/5 = 1`.

#### Idea 3: coordinates along the eigenvectors

**Say it aloud.** Read `x_0 = c_1 q_1 + c_2 q_2` as "x zero equals c one times q one plus c two times q two". By meaning: "the start vector is built from so much of the first eigenvector and so much of the second." The numbers `c_1` and `c_2` are the **coordinates of the start in the eigenbasis**. The original text calls them "components", "coefficients" and "coordinates"; all three words mean these numbers.

**How to think about it.** The two eigen-directions `(1, 1)` and `(1, -1)` are perpendicular: `1·1 + 1·(-1) = 0`. Two perpendicular directions in the plane can build every vector of the plane. The coordinates answer the question "how much of each direction?" The whole lesson is done in these coordinates, because the matrix acts on each coordinate separately: it multiplies `c_1` by 3 and `c_2` by 1.

**By hand, every step.** Write `x_0 = (1, 0)` as `a·(1, 1) + b·(1, -1)`.

1. First entries: `a + b = 1`.
2. Second entries: `a − b = 0`.
3. Add the two equations: `2a = 1`, so `a = 1/2`. (Adding equals to equals.)
4. Subtract the second from the first: `2b = 1`, so `b = 1/2`.
5. So `(1, 0) = (1/2)(1, 1) + (1/2)(1, -1)`.

Check: `(1/2 + 1/2, 1/2 − 1/2) = (1, 0)`.

The unit eigenvectors are `q_1 = (1, 1)/sqrt(2)` and `q_2 = (1, -1)/sqrt(2)`. With unit vectors the coordinate is a dot product: `c_1 = q_1 · x_0 = 1/sqrt(2)` and `c_2 = q_2 · x_0 = 1/sqrt(2)`. The check `c_1² + c_2² = 1/2 + 1/2 = 1` is the original text's `Σ|c_j|² = 1` for a unit start.

#### Idea 4: the angle to a line, measured by its tangent

**Say it aloud.** Read `t = tan(theta)` as "t equals tan theta". By meaning: "the size of the unwanted part of the vector divided by the size of the wanted part." In the eigen-coordinates of a vector, the wanted part is the coordinate along the target eigenvector, and the unwanted part is everything else.

**How to think about it.** The angle `theta` between a vector and a line is between 0 and 90 degrees. It does not change when the vector is multiplied by a nonzero number, so `x` and `−x` and `5x` have the same angle to the line. That is the property the lesson needs: an error measure that ignores length and sign. `t = 0` means the vector is on the line. A large `t` means the vector is nearly perpendicular to the line. If the wanted coordinate is zero, the tangent is not defined (division by zero); the angle is then 90 degrees.

**By hand, every step.** For the running example, a vector `(a, b)` has coordinate `(a + b)/sqrt(2)` along `q_1` and `(a − b)/sqrt(2)` along `q_2`. The tangent of its angle to the line through `(1, 1)` is

`t = |a − b| / |a + b|`

(the two `sqrt(2)` cancel). For `(2, 1)`:

1. Unwanted size: `|2 − 1| = 1`.
2. Wanted size: `|2 + 1| = 3`.
3. `t = 1/3`.

Check with angles: `(2, 1)` points at `atan(1/2) ≈ 26.57` degrees, and the line through `(1, 1)` is at 45 degrees. The difference is 18.43 degrees, and `tan(18.43°) ≈ 0.3333`.

**In Python, line by line.** Plain Python with exact fractions. No NumPy.

<!-- run:076-01 -->
```python
from fractions import Fraction

A = [[Fraction(2), Fraction(1)],
     [Fraction(1), Fraction(2)]]


def matvec(M, x):
    """Matrix times vector: entry i is row i of M dotted with x."""
    return [M[0][0] * x[0] + M[0][1] * x[1],
            M[1][0] * x[0] + M[1][1] * x[1]]


def dot(x, y):
    return x[0] * y[0] + x[1] * y[1]


q1_raw = [Fraction(1), Fraction(1)]     # not yet unit length
q2_raw = [Fraction(1), Fraction(-1)]

print("A times (1, 1)  =", [str(v) for v in matvec(A, q1_raw)], " which is 3 times (1, 1)")
print("A times (1, -1) =", [str(v) for v in matvec(A, q2_raw)], "which is 1 times (1, -1)")
print("(1, 1) dot (1, -1) =", dot(q1_raw, q2_raw), " so the two directions are perpendicular")
print("squared length of (1, 1):", dot(q1_raw, q1_raw), " so its length is the square root of 2")

x0 = [Fraction(1), Fraction(0)]
a = dot(q1_raw, x0) / dot(q1_raw, q1_raw)
b = dot(q2_raw, x0) / dot(q2_raw, q2_raw)
print("x0 = a (1, 1) + b (1, -1) with a =", a, "and b =", b)
rebuilt = [a * q1_raw[0] + b * q2_raw[0], a * q1_raw[1] + b * q2_raw[1]]
print("rebuilt x0:", [str(v) for v in rebuilt])
```
<!-- out:076-01 -->
```text
A times (1, 1)  = ['3', '3']  which is 3 times (1, 1)
A times (1, -1) = ['1', '-1'] which is 1 times (1, -1)
(1, 1) dot (1, -1) = 0  so the two directions are perpendicular
squared length of (1, 1): 2  so its length is the square root of 2
x0 = a (1, 1) + b (1, -1) with a = 1/2 and b = 1/2
rebuilt x0: ['1', '0']
```

Line by line:

- `from fractions import Fraction` loads the exact rational number type. Say: "from fractions import Fraction".
- `A = [[Fraction(2), Fraction(1)], ...]` holds the matrix as a list of two rows. `A[0][1]` is row 0, column 1, the value 1.
- `def matvec(M, x):` defines matrix times vector for 2 by 2. Each returned entry is one row dotted with `x`. Say: "matvec of M and x returns row zero dot x, then row one dot x".
- `def dot(x, y):` returns `x[0]*y[0] + x[1]*y[1]`, one number.
- `q1_raw` and `q2_raw` hold `(1, 1)` and `(1, -1)`. "Raw" means "not divided by its length".
- The first two prints show `A q` for each: `(3, 3)` and `(1, -1)`. `str(v)` turns each `Fraction` into text like `3` so the list prints cleanly.
- `dot(q1_raw, q2_raw)` prints 0: the directions are perpendicular.
- `a = dot(q1_raw, x0) / dot(q1_raw, q1_raw)` is the coordinate of `x0` along `(1, 1)`. The division by `dot(q1_raw, q1_raw)`, which is 2, is needed because `(1, 1)` is not a unit vector. `a` holds `1/2`.
- `rebuilt` adds the two parts back together and prints `['1', '0']`: the start vector.

**Common mistake.** Treating `(1, 1)` as a unit vector. Its length is `sqrt(2)`, not 1. A coordinate computed as the plain dot product `(1, 1) · (1, 0) = 1` is twice the true coefficient `1/2` of the raw vector. Notice it by rebuilding: `1·(1, 1) + 1·(1, -1) = (2, 0)`, not `(1, 0)`. The repair is to divide by the squared length, as the snippet does, or to normalise the eigenvectors first.

## Learning goals and mental model

### Learning goals

Explain why repeated multiplication amplifies a spectral component **relative
to** other components. Prove convergence of a line or a declared subspace,
including its starting-component and spectral-gap premises. Separate that
convergence from the phase of a displayed vector. Use a fixed shifted solve to
turn a closest eigenvalue into a dominant inverse mode. Derive the relative
condition number and the absolute inverse norm of that solve. Prove quadratic
Rayleigh-value accuracy and local cubic Hermitian Rayleigh quotient iteration,
including the singular steps that can interrupt it.

### Mental model

An iteration does not create a missing coordinate in exact diagonal coordinates.
If the desired component starts at zero, multiplication by a diagonal scalar
keeps it zero. A moving shift can accelerate relative amplification, but also
changes the equation being solved. Faster exact convergence does not by itself
establish accuracy of the rounded solve or success within a finite budget.

### Step by step: the mental model in two coordinates

The mental model of the original text is one sentence: "An iteration does not create a missing coordinate in exact diagonal coordinates." This part makes "diagonal coordinates", "amplify" and "relative to" concrete.

**Say it aloud.** Read `A^k x_0 = lambda_1^k c_1 q_1 + lambda_2^k c_2 q_2` as "A to the k, times x zero, equals lambda one to the k times c one times q one, plus lambda two to the k times c two times q two". By meaning: "after k multiplications by A, each eigen-coordinate of the start has been multiplied k times by its own eigenvalue." The words **spectral component** mean one of these terms: the part of a vector along one eigenvector. ("Spectral" refers to the spectrum, the set of eigenvalues.)

**How to think about it.**

1. *What kind of object is it?* A vector, written as a sum of two vectors, one on each eigenline.
2. *What is fixed?* The directions `q_1`, `q_2` and the start coordinates `c_1`, `c_2`. *What varies?* Only the step number `k`, and through it the two multipliers `lambda_1^k` and `lambda_2^k`.
3. *What does "amplify relative to" mean?* Form the quotient of the two terms' sizes: `|lambda_1^k c_1| / |lambda_2^k c_2| = (|lambda_1|/|lambda_2|)^k · |c_1|/|c_2|`. If `|lambda_1| > |lambda_2|` this quotient grows without bound. The wanted term wins by a factor `|lambda_1|/|lambda_2|` at every step.
4. *What is it not saying?* It does not say the wanted term grows. With eigenvalues `1/2` and `1/10` both terms shrink toward zero. The quotient still grows by the factor 5 per step, so the direction still turns to the first eigenline. Only the ratio matters; normalisation removes the common size.
5. *What would break it?* `c_1 = 0`. Then the wanted term is `lambda_1^k · 0 = 0` at every step. Nothing was there to amplify. That is the "missing coordinate" of the mental model.
6. *What changes with a shift?* The mental model's second sentence: a shift replaces the multipliers `lambda_j` by `1/(lambda_j − sigma)`. The directions stay. The equation being solved is a different one at each new shift.

**By hand, every step.** Running example: `x_0 = (1, 0) = (1/2)(1, 1) + (1/2)(1, -1)`, eigenvalues 3 and 1.

1. One multiplication: `A x_0 = (1/2)·3·(1, 1) + (1/2)·1·(1, -1)`. (`A` is linear, and each part is an eigenvector.)
2. Compute the first part: `(3/2, 3/2)`.
3. Compute the second part: `(1/2, -1/2)`.
4. Add: `(3/2 + 1/2, 3/2 − 1/2) = (2, 1)`.
5. Check directly: `A (1, 0)` is the first column of `A`, which is `(2, 1)`. Agreed.
6. Two multiplications: `(1/2)·9·(1, 1) + (1/2)·1·(1, -1) = (9/2 + 1/2, 9/2 − 1/2) = (5, 4)`.
7. Check directly: `A (2, 1) = (2·2 + 1·1, 1·2 + 2·1) = (5, 4)`. Agreed.
8. The quotient wanted/unwanted is `(1/2·3^k)/(1/2·1^k) = 3^k`: 1, 3, 9, 27. Its reciprocal is the tangent of Idea 4: 1, 1/3, 1/9, 1/27.

**In Python, line by line.** Plain Python, exact fractions.

<!-- run:076-02 -->
```python
from fractions import Fraction

a = Fraction(1, 2)      # how much of the direction (1, 1) the start contains
b = Fraction(1, 2)      # how much of the direction (1, -1) the start contains
lam1, lam2 = 3, 1       # the eigenvalues that go with those directions

print(" k   a * 3^k   b * 1^k   wanted/unwanted   vector A^k x0")
for k in range(6):
    wanted = a * lam1 ** k
    unwanted = b * lam2 ** k
    vector = (wanted + unwanted, wanted - unwanted)
    print(f"{k:2d}  {str(wanted):>8}  {str(unwanted):>8}  {str(wanted / unwanted):>15}   ({vector[0]}, {vector[1]})")

print()
print("a start with a = 0 keeps a = 0:", [str(0 * lam1 ** k) for k in range(4)])
```
<!-- out:076-02 -->
```text
 k   a * 3^k   b * 1^k   wanted/unwanted   vector A^k x0
 0       1/2       1/2                1   (1, 0)
 1       3/2       1/2                3   (2, 1)
 2       9/2       1/2                9   (5, 4)
 3      27/2       1/2               27   (14, 13)
 4      81/2       1/2               81   (41, 40)
 5     243/2       1/2              243   (122, 121)

a start with a = 0 keeps a = 0: ['0', '0', '0', '0']
```

Line by line:

- `a` and `b` hold the start's coordinates, both `1/2`.
- `lam1, lam2 = 3, 1` assigns the two eigenvalues in one line.
- Inside the loop, `wanted = a * lam1 ** k` is `1/2 · 3^k`; `**` is Python's power operator. `unwanted = b * lam2 ** k` stays `1/2` because `1^k = 1`.
- `vector = (wanted + unwanted, wanted - unwanted)` rebuilds the ordinary entries from the two coordinates, because `(1, 1)` contributes equally to both entries and `(1, -1)` contributes with opposite signs.
- The f-string formats one row. `{k:2d}` prints `k` as a whole number two characters wide; `{str(wanted):>8}` right-aligns the fraction's text in eight characters.
- The last line multiplies `0` by `3^k` for four values of `k` and prints four zeros.

Read the column `wanted/unwanted`: 1, 3, 9, 27, 81, 243. Read the last column: the vectors `(2, 1)`, `(5, 4)`, `(14, 13)`, `(41, 40)`, `(122, 121)`. Their two entries get closer to each other in proportion, which means the vector gets closer to the line through `(1, 1)`.

**Common mistake.** Saying "power iteration works because the top component grows". Test the claim on `A/10 = [[0.2, 0.1], [0.1, 0.2]]`, whose eigenvalues are 0.3 and 0.1. Every component shrinks: `(0.3)^k` goes to zero. The iterates still turn to the line through `(1, 1)` at the same rate, because the ratio `0.1/0.3 = 1/3` is the same. The repair is the phrase the original text prints in bold: amplification **relative to** the other components.

## Speaking the language

| Notation | Spoken reading | Meaning |
| --- | --- | --- |
| A=Q diag(lambda_j) Q\* | “A equals Q diagonal lambda Q star” | Unitary eigenbasis for a normal matrix |
| q_j, c_j=q_j\*x | “q sub j”, “c sub j” | Unit eigenvector and its complex coordinate |
| x_k, y_k | “x sub k”, “y sub k” | Normalized iterate and an intermediate unnormalized vector |
| theta_k | “theta sub k” | Angle to a declared complex eigenline, in [0,pi/2] |
| t_k=tan(theta_k) | “t sub k” | Outside-coordinate norm divided by target-coordinate modulus |
| P_S | “projector onto S” | Orthogonal projector onto a declared invariant subspace |
| gamma_k | “gamma sub k” | Unit-modulus phase used to compare vectors on the same line |
| q, eta | “q”, “eta” | Contraction ratio and a declared relative solve-residual allowance |
| rho(x)=x\*Ax/(x\*x) | “Rayleigh quotient of x” | Scale-invariant proposed eigenvalue for nonzero x |
| sigma | “sigma” | A chosen shift; here it is a scalar, not a singular value |
| M_sigma=A−sigma I | “M sub sigma” | Shifted matrix whose inverse action is requested |
| d, L, kappa_2 | “d”, “L”, “kappa two” | Minimum shifted eigenvalue distance, maximum distance, and relative condition number |
| g, D, R | “g”, “D”, “R” | Target spectral gap, largest target difference, and an explicit local radius |
| r=Ax−rho x | “r” | Eigenpair residual, with this sign convention |
| s=M_sigma y_hat−x | “s” | Solve residual, distinct from an eigenpair residual |
| epsilon, alpha, pi | “epsilon”, “alpha”, “pi” | A starting coordinate, a requested error/angle parameter, and the circle constant where introduced |

The letters q_j are vectors; the un-subscripted q is a nonnegative ratio.
The symbol log denotes a natural logarithm; ceil(u) is the least integer at
least u, used when a real step-count bound must become an integer.
“Closest” means smallest complex modulus |lambda_j−sigma|. It does not mean
smallest real part. “Cubic convergence” below is a local inequality on line
error, under stated exact-step premises. It is not a global runtime promise.

Unless stated otherwise, n≥1, A is square over C, and a starting vector is
nonzero. Norms are Euclidean vector or induced matrix two norms. Normalize the
start to unit length. The empty space has no unit iterate; a zero vector cannot
be normalized. Formulae with a nonempty set of other modes explicitly require
n≥2 or a proper target subspace.

## Translation practice

Translating a convergence statement means identifying its objects, quantifiers,
premises and conclusion. Translating a diagnostic means identifying the equation
whose error it measures. Read the following four statements in both directions:
from symbols to words, and from words back to the exact mathematical claim.

### Worked translation 1: a rotating vector and a converging line

The power theorem concludes `t_k≤t_0 q^k→0` for `0<q<1` under normality, a
nonzero starting target coefficient `c_1`, and a nonzero target eigenvalue
strictly larger in modulus than every other eigenvalue. At `k=0`, the bound
reads `t_0≤t_0`. If `q=0`, then `t_k=0` for every `k≥1`; no convention for
`0^0` is needed. Read the geometric inequality as: “At iteration k,
the tangent of the angle to the target line is at most the starting tangent
times the contraction ratio raised to k.” The tangent measures unwanted
coordinates relative to the target coordinate; it is not the phase of that
coordinate.

The corresponding projector convergence says: “For every requested positive
error epsilon, there is an index K after which every line projector is within
epsilon of the target projector.” In symbols,

`for every epsilon>0, there exists K such that for every k≥K,`
`||x_k x_k*−q_1 q_1*||F<epsilon`.

The order of those quantifiers matters: K may depend on epsilon and the fixed
problem, but must work for all later indices. It does not say that a chosen
finite budget is enough for every requested error. Nor does it conclude raw
vector convergence. The phase-aligned comparison uses a possibly different
unit phase `gamma_k` at each step: `conjugate(gamma_k)x_k→q_1`. For the already
worked `diag(2i,1)` example, the dominant phase cycles while the line converges.

Translate the premise `c_1≠0` as “The start contains the target eigenvector
component.” It is not a conclusion produced by iteration. If that component
is absent, exact diagonal-coordinate multiplication keeps it absent; the
dominant-modulus premise alone cannot supply this theorem's conclusion.

### Worked translation 2: closest means complex distance, with an inverse

For a normal matrix and a simple target, the fixed inverse-iteration premise is

`0<|lambda_1−sigma|<min_(j≥2)|lambda_j−sigma|`, together with `c_1≠0`.

Read it as: “The shift is not the target eigenvalue, and the target is uniquely
closer to the shift in complex modulus than every other mode; the start has a
nonzero target component.” Here the other-mode minimum presupposes a nonempty
other-mode set. The separately stated scalar and whole-eigenspace branches do
not introduce an empty minimum. The shift must lie outside the entire spectrum
so that `M_sigma=A−sigma I` is invertible.

Translate “relative unwanted amplification shrinks geometrically” back to
`tan(theta_k)≤tan(theta_0) q_sigma^k`, where
`q_sigma=|lambda_1−sigma|/min_(j≥2)|lambda_j−sigma|<1`.
This is about exact solves followed by normalization. It is not an instruction
to form an explicit inverse or a claim about an arbitrary rounded solve.

In the existing hand example `A=diag(1+i,4−i)` and `sigma=i`, the shifted entries
are `1` and `4−2i`. Their moduli are `1` and `sqrt(20)`, so the first mode is
uniquely closest and the ratio is `1/sqrt(20)`. Comparing only real parts, or
dropping the imaginary part of sigma, changes the mathematical problem. If a
shift hits an eigenvalue, the invertible fixed-step premise is unavailable.

### Worked translation 3: quadratic value accuracy versus a local cubic step

For a Hermitian matrix and a unit vector, the Rayleigh statement
`|rho(x)−lambda_1|≤D sin²(theta)` says: “The error in the proposed eigenvalue
is bounded by a spectral difference scale times the square of the outside
length.” It is quadratic in that length. It does not say that this error is
the eigenpair residual, or that an exactly correct Rayleigh value forces the
vector to be an eigenvector; differently signed contributions can cancel.

The cubic statement has a different left side and additional premises:
`t_new≤C t³`, with `t=tan(theta)`, `C=2D/g` and
`t≤R=min(1/2,sqrt(g/(4D)))`. Read it as: “Inside this explicit neighborhood
of a simple Hermitian target, a nonsingular exact Rayleigh-shifted solve
reduces the next line tangent to at most C times the cube of the current
tangent.” The gap `g>0`, nonzero target coefficient and nonsingular step are
premises. An exact zero eigenpair residual stops before solving; a nonzero
residual with a singular shift is a refused step.

Here `g=min_(j≥2)|lambda_j−lambda_1|` is the positive distance to the nearest
other eigenvalue, and `D=max_(j≥2)|lambda_j−lambda_1|` is the largest such
distance. Both definitions require other modes; the scalar and repeated
whole-eigenspace cases are treated separately rather than assigning an empty
minimum or a positive gap to them.

In words-to-symbols translation, “every later exact step remains available”
must remain an assumption when using the iterated local conclusion. Closeness
alone does not supply it for an interior target. The existing real-a example
`diag(−1,0,1)` with start proportional to `(a,1,a)`, `a≠0`, has Rayleigh value
zero and nonzero residual, but its shifted equation is singular even for
arbitrarily small a. This does not contradict the conditional cubic theorem.

### Worked translation 4: two residuals and an exact-premise bound

The solve residual `s=M_sigma y_hat−x` means: “Substitute the proposed
unnormalized solution into the shifted linear equation and subtract its
right-hand side.” The eigenpair residual `r=A z−rho z` means: “Apply A to
a proposed eigenvector and subtract the proposed eigenvalue times that
vector.” They concern different equations and generally different vectors.
One cannot rename a small solve residual as a small eigenpair residual.

For an invertible represented M, interpret its stored entries as exact
mathematical numbers. Let `y=M^−1x`, with `x≠0`. The existing sensitivity
statement translates to

`||y_hat−y||/||y||≤kappa_2(M) ||s||/||x||`.

Read it as: “The exact relative solution error is bounded by the exact relative
solve residual multiplied by the exact condition number.” If the right side
is less than one, the proposed solution is nonzero and normalization exists.
With `z=y/||y||` and `z_hat=y_hat/||y_hat||`, the corresponding bound is
`||z_hat−z||≤2 kappa_2(M) ||s||/||x||`.

A rounded displayed residual and an estimated condition number are observed
diagnostics, not these exact upper-bound premises. To use the inequality as
a certificate, their evaluation errors and the distinction between represented
and intended inputs must be accounted for. In particular, shift formation and
normalization are separate parts of a computed contract. The inequality by
itself does not certify rounded cubic iteration.

### Four short translation prompts with complete answers

1. A normal power problem has a strict dominant modulus, but `q_1*x_0=0`.
   Translate that equality, identify the missing premise, and say whether
   the theorem now guarantees convergence to the first line.

   **Answer.** The equality says that the start is orthogonal to the target
   eigenvector, so its target coefficient `c_1` is zero. The nonzero-target
   premise fails. Exact normal eigenbasis multiplication preserves that
   absence; the theorem does not guarantee the claimed line convergence.
   A modulus gap cannot replace a starting component. The convergence claim,
   when its premises do hold, uses “for every epsilon, eventually for every
   later k,” not merely the existence of one favorable iterate.

2. For `A=diag(1+i,4−i)` and `sigma=i`, translate the closest-mode comparison
   into complex moduli and its contraction ratio. What changes if sigma is
   replaced by `1+i`?

   **Answer.** The distances are `|1+i−i|=1` and
   `|4−i−i|=|4−2i|=sqrt(20)`. Thus the first mode is uniquely closest,
   `q_sigma=1/sqrt(20)<1`, and the exact line theorem additionally requires
   a nonzero first starting component. With sigma=`1+i`, the first shifted
   diagonal is zero, so the shifted matrix is singular. The fixed inverse
   step and its nonsingularity premise are unavailable; no ratio theorem
   grants an inverse action there.

3. Translate “quadratic Rayleigh-value accuracy” and “local cubic line
   convergence” into their two inequalities. Explain why rho equal to an
   interior target is insufficient for taking the next RQI step.

   **Answer.** The value inequality is `|rho−lambda_1|≤D sin²(theta)`;
   the local step inequality is `t_new≤(2D/g)t³` for
   `t≤min(1/2,sqrt(g/(4D)))`, under the exact nonsingular-step and simple
   Hermitian-target premises. Their left sides are eigenvalue error and
   next line tangent, respectively. At an interior target, positive and
   negative weighted differences can cancel, giving rho equal to the
   target while the eigenpair residual is nonzero. The shifted matrix is
   then singular; the existing cancellation example has no solution for
   its nonzero middle right-hand-side coordinate. An exact zero residual
   would instead accept an eigenpair before requesting that solve.

4. A report displays a small number called “residual.” State the two
   equations that the label might mean and the additional information
   needed to invoke the normalized-solve sensitivity bound.

   **Answer.** It might mean `M_sigma y_hat−x`, a solve residual, or
   `A z−rho z`, an eigenpair residual. The report must identify the equation,
   vector, shift, norm and represented inputs. The normalized-solve bound
   requires invertible M, nonzero x, an exact or certified upper bound for
   `||M y_hat−x||/||x||`, and exact or certified conditioning information.
   A bound on their product below one ensures `y_hat≠0`; the normalized
   difference is then at most twice that product. A rounded display alone
   does not furnish these bounds or certify the exact RQI premises.

## Construct power iteration before claiming convergence

The exact step is

`y_(k+1)=A x_k; if y_(k+1)≠0, x_(k+1)=y_(k+1)/||y_(k+1)||`.

Normalization divides by a **positive real length**. Induction gives

`x_k=A^k x_0/||A^k x_0||`

whenever all steps exist: if x_k is the displayed normalized power, multiplying
by A introduces a positive denominator that cancels in the next normalization.
This identity is exact. Directly forming large powers is unnecessary and may
overflow in a finite implementation.

Let A be normal. Use the proved unitary eigenbasis from 075 and write
`x_0=Σ_j c_j q_j`, with Σ|c_j|²=1. Then

`A^k x_0=Σ_j lambda_j^k c_j q_j`.

Suppose n≥2 and the target eigenvalue is simple with

`|lambda_1|>max_(j≥2)|lambda_j|`, `lambda_1≠0`, `c_1≠0`.

The strict inequality already implies simplicity of the dominant value and
excludes another direction with the same modulus. The nonzero target component
implies A^k x_0≠0 at every k. Let `q=max_(j≥2)|lambda_j|/|lambda_1|<1`.
The coordinate definition of the line angle gives

`tan(theta_k)=sqrt(Σ_(j≥2)|lambda_j|^(2k)|c_j|²)/(|lambda_1|^k|c_1|)`.

Therefore

`t_k≤(||c_tail||/|c_1|) q^k=t_0 q^k`.

At k=0 this says t_0≤t_0. If q=0, all unwanted coordinates vanish after one
step; no convention about 0^0 is needed. If 0<q<1, write 1/q=1+a with a>0.
Induction gives (1+a)^k≥1+ka, so q^k≤1/(1+ka)→0. Thus t_k→0 and the
line angle tends to zero. The theorem contains both spectral and starting-vector
conditions; a small q alone is insufficient.

### A line can converge while a vector keeps rotating

The dominant coefficient of x_k has phase

`gamma_k=(lambda_1/|lambda_1|)^k c_1/|c_1|`.

Its modulus is cos(theta_k). Hence the phase-aligned vector
conjugate(gamma_k)x_k has target coefficient cos(theta_k), real and nonnegative,
and its orthogonal tail has length sin(theta_k). Pythagoras gives

`||conjugate(gamma_k)x_k−q_1||²=2(1−cos(theta_k))≤2sin²(theta_k)`.

The inequality uses 1−c≤1−c² for c∈[0,1]. Phase-aligned vectors converge to
q_1. Also, the phase-free line projector obeys

`||x_k x_k*−q_1 q_1*||F=sqrt(2)sin(theta_k)`.

To verify this identity, expand the squared Frobenius norm: the two unit
rank-one projectors each contribute one, and the two cross terms contribute
2|q_1\*x_k|². This is meaningful even when the raw normalized vectors do not
converge because gamma_k cycles or rotates forever. Choosing a display phase
changes neither the line nor a residual norm.

### Worked power phases: 2i and −2

For `A=diag(2i,1)` and `x_0=(1,1)/sqrt(2)`,

`x_k=((2i)^k,1)/sqrt(4^k+1)`, `t_k=2^(−k)`.

The first coordinate's phase cycles 1,i,−1,−i. The distance between consecutive
dominant limiting phases does not tend to zero, so the raw x_k cannot converge.
Nevertheless its projector tends to diag(1,0), and its outside length is
1/sqrt(4^k+1). The Rayleigh value is `(2i 4^k+1)/(4^k+1)`, a complex weighted
mean of the two eigenvalues, not necessarily a real number.

For Hermitian `A=diag(−2,1)` and `x_0=(3,4)/5`,

`x_k=(3(−2)^k,4)/sqrt(9·4^k+16)`,
`t_k=(4/3)2^(−k)`.

Here the target sign alternates. The line still converges. The initial Rayleigh
value is −2/25, even though the modulus-dominant eigenvalue is −2. At step k,
the error from that target value is `48/(9·4^k+16)`. Early Rayleigh values need
not already resemble the eventual dominant eigenvalue.

### Step by step: power iteration, built and measured

#### Idea 1: one step is "multiply, then normalise"

**Say it aloud.** Read `y_(k+1) = A x_k` as "y sub k plus one equals A times x sub k". Read `x_(k+1) = y_(k+1)/||y_(k+1)||` as "x sub k plus one equals y sub k plus one divided by its norm". By meaning: "multiply the current unit vector by the matrix; then rescale the result to length one." The condition `if y_(k+1) ≠ 0` reads "provided the product is not the zero vector". Do not read `x_k` as "x to the k"; the `k` is an index (a counter), not a power. `A^k` is a power: `A` multiplied by itself `k` times.

**How to think about it.**

1. *What kind of objects?* `x_k` is a unit vector. `y_(k+1)` is a vector of any length. `||y_(k+1)||` is a positive number.
2. *What is the input and what is the output of one step?* Input: a unit vector. Output: a unit vector. The matrix is fixed.
3. *Why normalise at all?* The direction does not need it: `A(5x) = 5 A x`, so a rescaled input gives a rescaled output on the same line. A computer needs it: without it the entries grow like `3^k` and overflow, or shrink and underflow. (More practice, Problem 3, produces the overflow.)
4. *What would break a step?* `A x_k = 0`. The zero vector has no direction. This happens when `x_k` lies in the nullspace of `A` (the set of vectors that `A` sends to zero, also called the kernel; [lesson 025](../03_linear_algebra/025_spaces_bases_rank_and_nullspace.md)).
5. *What is the smallest example?* The four steps below.

**By hand, every step.** `A = [[2, 1], [1, 2]]`, start `x_0 = (1, 0)`, which already has length one. Four steps. Each step has three parts: multiply, normalise, and the **Rayleigh quotient** `rho(x) = x·(A x)/(x·x)`, which the lesson defines later as the eigenvalue estimate that goes with a vector. For a unit vector the denominator is one.

Step 0 (the start). `x_0 = (1, 0)`.

1. Rayleigh quotient of the start: `A x_0 = (2, 1)`. Dot with `x_0`: `1·2 + 0·1 = 2`. So `rho_0 = 2`.

Step 1.

1. Multiply: `y_1 = A x_0 = (2·1 + 1·0, 1·1 + 2·0) = (2, 1)`.
2. Length: `||y_1|| = sqrt(2² + 1²) = sqrt(5)`.
3. Normalise: `x_1 = (2, 1)/sqrt(5)`.
4. Rayleigh quotient: `A (2, 1) = (5, 4)`. Dot with `(2, 1)`: `2·5 + 1·4 = 14`. Divide by `(2, 1)·(2, 1) = 5`: `rho_1 = 14/5 = 2.8`. Why can we use the raw vector? Put `u = (2, 1)` and `x_1 = u/sqrt(5)`. The numerator is `x_1ᵀ A x_1 = (uᵀ A u)/5 = 14/5`. The denominator is `x_1ᵀ x_1 = (uᵀu)/5 = 1`. The common factor `1/5` cancels, so the quotient is also `(uᵀ A u)/(uᵀu)`.

Step 2.

1. Multiply: `y_2 = A x_1 = A (2, 1)/sqrt(5) = (5, 4)/sqrt(5)`. (A number can be moved outside a matrix product.)
2. Length: `||y_2|| = sqrt(5² + 4²)/sqrt(5) = sqrt(41)/sqrt(5)`.
3. Normalise: `x_2 = [(5, 4)/sqrt(5)] / [sqrt(41)/sqrt(5)] = (5, 4)/sqrt(41)`. The `sqrt(5)` cancels.
4. Rayleigh quotient: `A (5, 4) = (14, 13)`. Dot with `(5, 4)`: `5·14 + 4·13 = 70 + 52 = 122`. Divide by `41`: `rho_2 = 122/41 ≈ 2.9756`.

Step 3.

1. Multiply: `y_3 = A (5, 4)/sqrt(41) = (14, 13)/sqrt(41)`.
2. Length: `sqrt(14² + 13²)/sqrt(41) = sqrt(196 + 169)/sqrt(41) = sqrt(365)/sqrt(41)`.
3. Normalise: `x_3 = (14, 13)/sqrt(365)`.
4. Rayleigh quotient: `A (14, 13) = (41, 40)`. Dot: `14·41 + 13·40 = 574 + 520 = 1094`. Divide by 365: `rho_3 = 1094/365 ≈ 2.9973`.

Step 4.

1. Multiply: `y_4 = (41, 40)/sqrt(365)`.
2. Length: `sqrt(41² + 40²)/sqrt(365) = sqrt(1681 + 1600)/sqrt(365) = sqrt(3281)/sqrt(365)`.
3. Normalise: `x_4 = (41, 40)/sqrt(3281)`.
4. Rayleigh quotient: `A (41, 40) = (122, 121)`. Dot: `41·122 + 40·121 = 5002 + 4840 = 9842`. Divide by 3281: `rho_4 = 9842/3281 ≈ 2.9997`.

Collect the results.

| k | direction of `x_k` | length² of that direction | Rayleigh quotient | 3 − quotient | tangent to `(1, 1)` |
| ---: | --- | ---: | --- | ---: | ---: |
| 0 | (1, 0) | 1 | 2 | 1 | 1 |
| 1 | (2, 1) | 5 | 14/5 = 2.8 | 1/5 | 1/3 |
| 2 | (5, 4) | 41 | 122/41 ≈ 2.9756 | 1/41 | 1/9 |
| 3 | (14, 13) | 365 | 1094/365 ≈ 2.9973 | 1/365 | 1/27 |
| 4 | (41, 40) | 3281 | 9842/3281 ≈ 2.9997 | 1/3281 | 1/81 |

Check by a different route. Idea 3 of the mental-model part gave `A^k x_0 = (1/2)3^k (1, 1) + (1/2)(1, -1)`. For `k = 4`: `(81/2 + 1/2, 81/2 − 1/2) = (41, 40)`. Agreed. The tangent column is `|a − b|/|a + b|`: `|41 − 40|/|41 + 40| = 1/81 = (1/3)^4`. Agreed.

Three things to read off the table. The direction's entries come closer together. The Rayleigh quotient climbs to the top eigenvalue 3. The tangent is divided by exactly 3 at every step, and 3 is the ratio of the two eigenvalues, `3/1`. The approximate fractions in the table are rounded to four decimal places; the program output below uses six. The same numbers appear in the main tutorial's [Math Foundations 2, item 20](../../../tutorial/00_math_foundations_2_linear_algebra.md#eigen), which ends at `(41, 40)/sqrt(3281)` and `9842/3281`.

**In Python, line by line.** First in plain Python with exact numbers. The program keeps only the whole-number direction and never divides by a length, because the Rayleigh quotient and the tangent do not depend on length.

<!-- run:076-03 -->
```python
from fractions import Fraction

A = [[2, 1],
     [1, 2]]


def matvec(M, x):
    return [M[0][0] * x[0] + M[0][1] * x[1],
            M[1][0] * x[0] + M[1][1] * x[1]]


def dot(x, y):
    return x[0] * y[0] + x[1] * y[1]


x = [1, 0]                       # the start: whole numbers, direction only
print(" k  direction    x.x   x.(Ax)   Rayleigh quotient      3 - quotient   tangent")
for k in range(5):
    Ax = matvec(A, x)
    length_squared = dot(x, x)
    rho = Fraction(dot(x, Ax), length_squared)
    tangent = Fraction(abs(x[0] - x[1]), x[0] + x[1])
    print(f"{k:2d}  {str(tuple(x)):<11} {length_squared:5d}  {dot(x, Ax):7d}   "
          f"{str(rho):>9} ≈ {float(rho):.6f}   {str(3 - rho):>8}     {tangent}")
    x = Ax                       # the next direction; dividing by a length would not turn it
```
<!-- out:076-03 -->
```text
 k  direction    x.x   x.(Ax)   Rayleigh quotient      3 - quotient   tangent
 0  (1, 0)          1        2           2 ≈ 2.000000          1     1
 1  (2, 1)          5       14        14/5 ≈ 2.800000        1/5     1/3
 2  (5, 4)         41      122      122/41 ≈ 2.975610       1/41     1/9
 3  (14, 13)      365     1094    1094/365 ≈ 2.997260      1/365     1/27
 4  (41, 40)     3281     9842   9842/3281 ≈ 2.999695     1/3281     1/81
```

Line by line:

- `A = [[2, 1], [1, 2]]` is a list of two rows of Python integers. Integers are exact.
- `matvec` and `dot` are the same helpers as before.
- `x = [1, 0]` is the start direction.
- `for k in range(5):` runs the body with `k = 0, 1, 2, 3, 4`.
- `Ax = matvec(A, x)` holds the product. For `k = 1` it holds `[5, 4]`.
- `length_squared = dot(x, x)` holds `x·x`: 1, 5, 41, 365, 3281.
- `rho = Fraction(dot(x, Ax), length_squared)` is the Rayleigh quotient as an exact fraction. `Fraction(14, 5)` prints as `14/5`. Say: "rho is x dot A x, over x dot x".
- `tangent = Fraction(abs(x[0] - x[1]), x[0] + x[1])` is `|a − b|/|a + b|` from Idea 4 of the first part.
- `float(rho)` converts the fraction to a rounded decimal for display only.
- `x = Ax` makes the product the next direction. The comment says why no division is needed here.

Now the same computation the way it is written in practice: NumPy, floats, and a real division by the length. This is NumPy code; `@` is NumPy's matrix product.

<!-- run:076-04 -->
```python
import math

import numpy as np

A = np.array([[2.0, 1.0],
              [1.0, 2.0]])
x = np.array([1.0, 0.0])                 # a unit vector already
q1 = np.array([1.0, 1.0]) / math.sqrt(2.0)

print(" k   x_k (unit length)        angle of x_k   Rayleigh    angle to q1")
for k in range(5):
    rho = x @ A @ x                      # x has length 1, so no division is needed
    angle = math.degrees(math.atan2(x[1], x[0]))
    to_q1 = math.degrees(math.acos(min(1.0, abs(q1 @ x))))
    print(f"{k:2d}   ({x[0]:.6f}, {x[1]:.6f})   {angle:8.4f} deg   {rho:.6f}   {to_q1:8.4f} deg")
    y = A @ x                            # multiply
    x = y / np.linalg.norm(y)            # normalise: divide by the length

direct = np.linalg.matrix_power(A, 4) @ np.array([1.0, 0.0])
print("A^4 x0 =", direct, " length squared:", direct @ direct)
print("A^4 x0 / length:", np.round(direct / np.linalg.norm(direct), 6))
```
<!-- out:076-04 -->
```text
 k   x_k (unit length)        angle of x_k   Rayleigh    angle to q1
 0   (1.000000, 0.000000)     0.0000 deg   2.000000    45.0000 deg
 1   (0.894427, 0.447214)    26.5651 deg   2.800000    18.4349 deg
 2   (0.780869, 0.624695)    38.6598 deg   2.975610     6.3402 deg
 3   (0.732793, 0.680451)    42.8789 deg   2.997260     2.1211 deg
 4   (0.715782, 0.698324)    44.2927 deg   2.999695     0.7073 deg
A^4 x0 = [41. 40.]  length squared: 3281.0
A^4 x0 / length: [0.715782 0.698324]
```

Line by line:

- `import math` and `import numpy as np` load the standard mathematics module and NumPy.
- `A = np.array([[2.0, 1.0], [1.0, 2.0]])` is a NumPy array of shape `(2, 2)` holding floats.
- `x = np.array([1.0, 0.0])` has shape `(2,)`.
- `q1` holds `(1, 1)/sqrt(2)`, about `(0.7071, 0.7071)`.
- `rho = x @ A @ x` computes `x·(A x)`. Because `x` has length one, this is the Rayleigh quotient with no division.
- `math.atan2(x[1], x[0])` is the angle of the vector from the first axis, in radians; `math.degrees` converts it.
- `to_q1` is the angle between `x` and the line through `q1`: the arccosine of `|q1·x|`. The `abs` makes the answer the same for `x` and `−x`. The `min(1.0, ...)` guards against a rounded value like `1.0000000000000002`, for which `math.acos` raises `ValueError`.
- `y = A @ x` is the multiply. `x = y / np.linalg.norm(y)` is the normalise; `np.linalg.norm` returns the Euclidean length of a vector.
- After the loop, `np.linalg.matrix_power(A, 4) @ ...` forms `A^4 x_0` directly: `[41. 40.]`, with squared length 3281. Dividing by the length gives `(0.715782, 0.698324)`, the same unit vector as the last row of the loop. That is the identity of Idea 2 below, checked for `k = 4`.

Compare the two outputs: `2.800000`, `2.975610`, `2.997260`, `2.999695` appear in both. The angle to `q1` goes 45, 18.43, 6.34, 2.12, 0.71 degrees.

**Picture.** Look first at the five arrows from the origin. Each is one unit vector `x_k`; the label `k=0` to `k=4` is beside its tip, and the legend gives each angle. The grey dashed line is the top eigen-direction (eigenvalue 3); the grey dotted line is the other eigen-direction (eigenvalue 1). The grey arc is the unit circle, on which every arrow tip lies. The arrows differ in line style as well as colour. Conclude: the arrows turn toward the dashed line and never pass it, and each remaining gap is about a third of the one before (45, 18.4, 6.3, 2.1, 0.7 degrees; the tangents are exactly 1, 1/3, 1/9, 1/27, 1/81).

![Five unit vectors of power iteration drawn as arrows from the origin, turning from the horizontal axis toward the dashed diagonal line of the top eigenvector](../../figures/076_power_directions.png)

**Moving picture.** [Multiply, normalise, and turn toward an eigenvector](../../viz/pages/076_power_iteration.html) It applies A = [[2, 1], [1, 2]] to the start (1, 0), then divides by the length. The four steps reach (41, 40)/√3281, while a start along (1, −1) stays on the eigenline for 1. Open the file in a browser (double-click it; it needs no server and no internet). It has 7 steps with a line to say aloud at each, sliders for the starting angle and the iteration count, 2 questions to answer before you look, and a Python program that prints the same numbers. First multiply A by (1, 0), find the product’s length, and compute its Rayleigh quotient.

#### Idea 2: the normalised iterate is the normalised power, `x_k = A^k x_0/||A^k x_0||`

**Say it aloud.** "x sub k equals A to the k times x zero, divided by the norm of A to the k times x zero." By meaning: "normalising at every step gives the same unit vector as multiplying k times without normalising and then normalising once at the end."

**How to think about it.** This is a claim about every `k`, so it needs a proof by induction ([lesson 015](../02_algebra/015_sequences_sums_and_recurrences.md) teaches induction): show it for `k = 0`, then show that if it holds at one `k` it holds at `k + 1`. The fact that makes it work: dividing a vector by a **positive** number does not change its direction, and a positive number passes through the matrix product.

**By hand, every step.** The proof, slowed down.

*To show:* for every `k ≥ 0` for which the steps exist, `x_k = A^k x_0/||A^k x_0||`.

*May assume:* `x_0` has length one; each product is nonzero.

1. Base case `k = 0`. `A^0` is the identity matrix, so `A^0 x_0 = x_0`. Its norm is 1 because the start is a unit vector. So the right side is `x_0/1 = x_0`. The claim holds.
2. Induction hypothesis: for one particular `k`, `x_k = A^k x_0/N_k`, where `N_k = ||A^k x_0||` is a positive number.
3. Multiply both sides by `A`: `A x_k = A(A^k x_0)/N_k = A^(k+1) x_0/N_k`. (A number passes through a matrix product; `A·A^k = A^(k+1)`.)
4. Take norms: `||A x_k|| = ||A^(k+1) x_0||/N_k = N_(k+1)/N_k`. (The norm of a positive multiple is that multiple of the norm. Here the hypothesis "positive" is used.)
5. Normalise: `x_(k+1) = A x_k/||A x_k|| = [A^(k+1) x_0/N_k]·[N_k/N_(k+1)] = A^(k+1) x_0/N_(k+1)`. The `N_k` cancels. (Here "the product is nonzero" is used, so that the division is allowed.)
6. That is the claim at `k + 1`. By induction it holds for all `k`.

Check with numbers: the hand calculation above produced `x_2 = (5, 4)/sqrt(41)` with the `sqrt(5)` cancelling in step 2.3. `A^2 x_0 = (5, 4)` and its norm is `sqrt(41)`. Agreed. The NumPy snippet checked `k = 4`.

The original text adds: "Directly forming large powers is unnecessary and may overflow in a finite implementation." The identity is a tool for proofs. The algorithm normalises at each step.

#### Idea 3: the tangent shrinks by the ratio of the two largest eigenvalue sizes

**Say it aloud.** Read `|lambda_1| > max_(j≥2) |lambda_j|` as "the modulus of lambda one is greater than the largest modulus among the other eigenvalues". ("Modulus" is the size of a number: the absolute value for a real number, the distance from zero for a complex number.) By meaning: "one eigenvalue is strictly the largest in size." Read `q = max_(j≥2)|lambda_j|/|lambda_1|` as "q equals the largest other modulus over the modulus of lambda one". By meaning: "the size of the runner-up divided by the size of the winner", a number below 1. Read `t_k ≤ t_0 q^k` as "t sub k is at most t zero times q to the k". By meaning: "after k steps the tangent of the error angle has shrunk by at least the factor q, k times over."

A warning about letters, which the original text also gives: `q_1, q_2, ...` with a subscript are eigenvectors. `q` with no subscript is this ratio. They are unrelated.

**How to think about it.**

1. *What kind of statement is it?* An inequality that holds at every step, under three hypotheses: the matrix is normal; one eigenvalue is strictly largest in size and is not zero; the start has a nonzero coordinate `c_1` along its eigenvector.
2. *Where is each hypothesis used?* Normal: gives perpendicular unit eigenvectors, so that the tangent is a quotient of coordinate sizes. Strictly largest: gives `q < 1`. `lambda_1 ≠ 0` and `c_1 ≠ 0`: the denominator `|lambda_1|^k |c_1|` is not zero, so the tangent exists and no product is the zero vector.
3. *What is it not saying?* It does not say how large `t_0` is. If `c_1` is tiny, `t_0 = ||c_tail||/|c_1|` is huge, and many steps pass before `t_0 q^k` is small. Exercise 4 of the original text computes that delay.
4. *What does `q` near 1 mean?* Slow. `q = 0.99` needs about 230 steps per factor of ten (the investigation at the end measures this).

**By hand, every step.** First the 2 by 2 example, then the general proof.

For `A = [[2, 1], [1, 2]]` and `x_0 = (1, 0)`: `lambda_1 = 3`, `lambda_2 = 1`, `c_1 = c_2 = 1/sqrt(2)`.

1. After `k` multiplications the coordinates are `3^k/sqrt(2)` and `1^k/sqrt(2)`. (Each coordinate is multiplied by its eigenvalue, `k` times.)
2. Tangent: `t_k = (1/sqrt(2))/(3^k/sqrt(2)) = 1/3^k`. (Unwanted size over wanted size.)
3. Ratio: `q = 1/3`. Start value: `t_0 = 1`. Bound: `t_k ≤ 1·(1/3)^k`. With only one other eigenvalue the bound is an equality.

The general proof, slowed down.

*To show:* `t_k ≤ t_0 q^k`.

1. Write the start in the eigenbasis: `x_0 = Σ_j c_j q_j`.
2. Apply `A` `k` times: `A^k x_0 = Σ_j lambda_j^k c_j q_j`. (Each `q_j` is an eigenvector.)
3. The wanted coordinate has size `|lambda_1|^k |c_1|`.
4. The unwanted part has squared length `Σ_(j≥2) |lambda_j|^(2k) |c_j|²`. (Pythagoras, because the `q_j` are perpendicular unit vectors. This is where "normal" is used.)
5. So `t_k = sqrt(Σ_(j≥2)|lambda_j|^(2k)|c_j|²)/(|lambda_1|^k |c_1|)`. Normalising does not change this quotient, because it divides the numerator and the denominator by the same positive number.
6. Bound each `|lambda_j|` with `j ≥ 2` by the largest of them, `q|lambda_1|`: the numerator is at most `(q|lambda_1|)^k sqrt(Σ_(j≥2)|c_j|²) = q^k |lambda_1|^k ||c_tail||`.
7. Divide: `t_k ≤ q^k ||c_tail||/|c_1| = q^k t_0`. The factor `|lambda_1|^k` cancels.

Why `q^k` tends to zero, also slowed down (the original text does this in one line).

1. Because `0 < q < 1`, the number `1/q` is greater than 1. Write `1/q = 1 + a` with `a > 0`.
2. Claim: `(1 + a)^k ≥ 1 + ka` for every `k ≥ 0`. Base case: `(1 + a)^0 = 1 ≥ 1 + 0`. Step: if `(1 + a)^k ≥ 1 + ka`, multiply both sides by the positive number `1 + a`: `(1 + a)^(k+1) ≥ (1 + ka)(1 + a) = 1 + (k + 1)a + ka² ≥ 1 + (k + 1)a`, because `ka² ≥ 0`.
3. Take reciprocals of positive numbers, which reverses the inequality: `q^k = 1/(1 + a)^k ≤ 1/(1 + ka)`.
4. As `k` grows, `1 + ka` grows without bound, so `1/(1 + ka)` tends to zero, and `q^k` with it.

For `q = 1/3`: `a = 2`, and the claim reads `3^k ≥ 1 + 2k`. At `k = 4`: `81 ≥ 9`. True, and far from tight; the inequality is used only to prove the limit, not to estimate speed.

**In Python, line by line.** A 3 by 3 symmetric matrix with eigenvalues 5, 3 and 1, so that there are two unwanted coordinates and the bound is no longer an equality. Plain Python, exact fractions for the vectors; `math.sqrt` (a float) only for the final tangent.

<!-- run:076-05 -->
```python
from fractions import Fraction
import math

# A symmetric 3 by 3 matrix with eigenvalues 5, 3 and 1 (checked below).
A = [[Fraction(11, 3), Fraction(0), Fraction(4, 3)],
     [Fraction(0), Fraction(7, 3), Fraction(4, 3)],
     [Fraction(4, 3), Fraction(4, 3), Fraction(3)]]
q = [[Fraction(2, 3), Fraction(1, 3), Fraction(2, 3)],     # unit eigenvector for 5
     [Fraction(-2, 3), Fraction(2, 3), Fraction(1, 3)],    # unit eigenvector for 3
     [Fraction(1, 3), Fraction(2, 3), Fraction(-2, 3)]]    # unit eigenvector for 1


def matvec(M, x):
    return [sum(M[i][j] * x[j] for j in range(3)) for i in range(3)]


def dot(x, y):
    return sum(x[i] * y[i] for i in range(3))


for vector, value in zip(q, (5, 3, 1)):
    print("A q =", [str(v) for v in matvec(A, vector)], "=", value, "times", [str(v) for v in vector])

x = [Fraction(1), Fraction(0), Fraction(0)]
previous = None
print(" k   tangent t_k   t_k / t_(k-1)   bound t_0 (3/5)^k")
for k in range(9):
    c = [dot(vector, x) for vector in q]                  # coordinates along q1, q2, q3
    tangent = math.sqrt(c[1] ** 2 + c[2] ** 2) / abs(c[0])
    if k == 0:
        t0 = tangent
    ratio = "      -" if previous is None else f"{tangent / previous:.5f}"
    print(f"{k:2d}   {tangent:.7f}     {ratio}        {t0 * 0.6 ** k:.7f}")
    previous = tangent
    x = matvec(A, x)                                      # exact; direction only
```
<!-- out:076-05 -->
```text
A q = ['10/3', '5/3', '10/3'] = 5 times ['2/3', '1/3', '2/3']
A q = ['-2', '2', '1'] = 3 times ['-2/3', '2/3', '1/3']
A q = ['1/3', '2/3', '-2/3'] = 1 times ['1/3', '2/3', '-2/3']
 k   tangent t_k   t_k / t_(k-1)   bound t_0 (3/5)^k
 0   1.1180340           -        1.1180340
 1   0.6082763     0.54406        0.6708204
 2   0.3605551     0.59275        0.4024922
 3   0.2160370     0.59918        0.2414953
 4   0.1296025     0.59991        0.1448972
 5   0.0777602     0.59999        0.0869383
 6   0.0466560     0.60000        0.0521630
 7   0.0279936     0.60000        0.0312978
 8   0.0167962     0.60000        0.0187787
```

Line by line:

- `A` is a list of three rows of fractions. It is symmetric: row i, column j equals row j, column i.
- `q` is a list of three unit eigenvectors. The first loop multiplies each by `A` and prints the result beside "eigenvalue times vector": `(10/3, 5/3, 10/3)` is `5·(2/3, 1/3, 2/3)`. This checks the eigenpairs before they are used.
- `x = [1, 0, 0]` is the start.
- `c = [dot(vector, x) for vector in q]` holds the three eigen-coordinates of the current `x`. This is a list comprehension: "the dot product of each eigenvector with x".
- `tangent = math.sqrt(c[1] ** 2 + c[2] ** 2) / abs(c[0])` is the unwanted size over the wanted size.
- `ratio` is the measured shrink factor `t_k/t_(k−1)`.
- `t0 * 0.6 ** k` is the bound `t_0 (3/5)^k`.
- `x = matvec(A, x)` multiplies exactly. No normalisation is needed for exact fractions.

Read the output. `t_0 = 1.1180340` is `sqrt(5)/2`. The measured ratio starts at 0.544, below `3/5`, because the coordinate with eigenvalue 1 shrinks faster (by `1/5` per step) than the bound assumes. After a few steps that coordinate is negligible and the ratio is `0.60000`. Every measured tangent is below its bound.

**Picture.** Two panels; both have the step number `k` on the horizontal axis and the tangent of the error angle on a vertical **logarithmic** axis. On a log axis, equal vertical distances mean equal factors, so "multiplied by the same number each step" is a straight line. Left panel: the blue circles are the measured tangents of the 2 by 2 example, and the grey line is the prediction `(1/3)^k`; every circle is on the line. Right panel: the red squares are the measured tangents of the 3 by 3 example, and the grey line is the bound `t_0 (3/5)^k`; the squares start on the line, drop below it in the first steps, and then run parallel to it. Conclude: if `t_k = t_0 q^k`, then `log10(t_k) = log10(t_0) + k log10(q)`. The base-10 log slope is `log10(q)`, about −0.477121 for `q = 1/3` and −0.221849 for `q = 3/5`, and the bound is an upper limit, not always the exact value.

![Two log-scale plots of the tangent of the error angle against the step: measured points on the predicted straight line for a 2 by 2 matrix, and below a parallel bound line for a 3 by 3 matrix](../../figures/076_error_ratio_log.png)

#### Idea 4: a line can converge while the vector does not

**Say it aloud.** Read `gamma_k` as "gamma sub k": a number of modulus one, the **phase** of the wanted coordinate. For real vectors a phase is `+1` or `−1`: a sign. Read `||x_k x_k* − q_1 q_1*||F = sqrt(2) sin(theta_k)` as "the Frobenius norm of x k x k star minus q one q one star equals root two times sine theta k". By meaning: "the distance between the two projectors, which does not depend on the sign or phase of either vector, is root two times the sine of the angle between the two lines."

Two words. The **projector onto the line** through a unit vector `x` is the matrix `x x*` (for real vectors, `x xᵀ`, the outer product). It sends any vector to its shadow on that line. It is the same matrix for `x` and for `−x`, because `(−x)(−x)ᵀ = x xᵀ`. The **Frobenius norm** of a matrix `B` is `sqrt(Σ_ij |B_ij|²)`: square each entry's modulus, sum, then take the square root. For real entries these are ordinary squares. For complex entries they need not be: `(1, i)/sqrt(2)` has norm one even though its ordinary entry squares sum to zero.

**How to think about it.** Ask: "what object is converging?" There are three candidates. The raw vectors `x_k` need not converge: if the top eigenvalue is negative, the sign flips at every step. The lines converge. The projectors converge. So an error measure must be chosen that is blind to sign and phase: the angle, the tangent, or the projector distance. Ask of any stopping test: "would this test pass if I replaced `x` by `−x`?" If not, the test measures the wrong object.

**By hand, every step.** The identity `||x x* − q q*||F² = 2 sin²(theta)` for real unit vectors, slowed down.

1. The squared Frobenius norm of a matrix `B` is the sum of its squared entries, which equals `trace(Bᵀ B)`.
2. Expand `(x xᵀ − q qᵀ)ᵀ (x xᵀ − q qᵀ)` into four terms: `x xᵀ x xᵀ − x xᵀ q qᵀ − q qᵀ x xᵀ + q qᵀ q qᵀ`. (Distributive law; each projector is symmetric.)
3. First term: `xᵀ x = 1`, so it is `x xᵀ`, with trace `xᵀ x = 1`. (The trace of an outer product `u vᵀ` is `vᵀ u`.)
4. Fourth term: the same with `q`: trace 1.
5. Second term: `x (xᵀ q) qᵀ` is the number `xᵀ q` times `x qᵀ`, with trace `(xᵀ q)(qᵀ x) = (qᵀ x)²`.
6. Third term: the same value, `(qᵀ x)²`.
7. Total: `1 + 1 − 2(qᵀ x)² = 2(1 − cos²(theta)) = 2 sin²(theta)`, because `|qᵀ x| = cos(theta)` for unit vectors.
8. Take the square root: `sqrt(2) sin(theta)`.

Check with numbers for `x_1 = (2, 1)/sqrt(5)` and `q_1 = (1, 1)/sqrt(2)`. `q_1·x_1 = 3/sqrt(10)`, so `cos² = 9/10`, `sin² = 1/10`, and the distance is `sqrt(2/10) = sqrt(1/5) ≈ 0.447214`. The snippet below prints `0.447214` for both sides at `k = 1`.

**In Python, line by line.** NumPy, floats. The matrix is `−A`, with eigenvalues −3 and −1, so the top eigenvalue is negative.

<!-- run:076-06 -->
```python
import math

import numpy as np

A = np.array([[-2.0, -1.0],
              [-1.0, -2.0]])            # eigenvalues -3 and -1; the top direction is still (1, 1)
q1 = np.array([1.0, 1.0]) / math.sqrt(2.0)
target = np.outer(q1, q1)               # the projector onto the line through q1
x = np.array([1.0, 0.0])

print(" k   x_k                      |x_k - x_(k-1)|   projector error   sqrt(2) sin(theta)")
previous = x
for k in range(1, 8):
    y = A @ x
    x = y / np.linalg.norm(y)
    step_change = np.linalg.norm(x - previous)
    projector_error = np.linalg.norm(np.outer(x, x) - target)        # Frobenius norm
    cos_theta = abs(q1 @ x)
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta ** 2))
    print(f"{k:2d}   ({x[0]:+.6f}, {x[1]:+.6f})   {step_change:.6f}          "
          f"{projector_error:.6f}          {math.sqrt(2.0) * sin_theta:.6f}")
    previous = x
```
<!-- out:076-06 -->
```text
 k   x_k                      |x_k - x_(k-1)|   projector error   sqrt(2) sin(theta)
 1   (-0.894427, -0.447214)   1.946498          0.447214          0.447214
 2   (+0.780869, +0.624695)   1.988870          0.156174          0.156174
 3   (-0.732793, -0.680451)   1.998645          0.052342          0.052342
 4   (+0.715782, +0.698324)   1.999848          0.017458          0.017458
 5   (-0.710011, -0.704191)   1.999983          0.005820          0.005820
 6   (+0.708076, +0.706136)   1.999998          0.001940          0.001940
 7   (-0.707430, -0.706783)   2.000000          0.000647          0.000647
```

Line by line:

- `A` holds `[[-2, -1], [-1, -2]]`. Its eigenvectors are the same as before; its eigenvalues are −3 and −1.
- `target = np.outer(q1, q1)` is the 2 by 2 projector onto the line through `q1`: every entry is `1/2`.
- `previous = x` remembers the last iterate.
- `step_change = np.linalg.norm(x - previous)` is the distance between consecutive raw vectors.
- `projector_error = np.linalg.norm(np.outer(x, x) - target)`: for a matrix argument, `np.linalg.norm` returns the Frobenius norm by default.
- `cos_theta = abs(q1 @ x)` and `sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta ** 2))`. The `max(0.0, ...)` guards against a tiny negative number from rounding, for which `math.sqrt` raises `ValueError`.
- The f-string uses `{x[0]:+.6f}`: the `+` forces a sign to be printed, so the flips are visible.

Read the output. The signs of `x_k` alternate: `(−, −)`, `(+, +)`, `(−, −)`. The column `|x_k − x_(k−1)|` goes to 2, not to 0: consecutive vectors are almost opposite. The projector error goes to 0 by a factor of about 3 per step, and the last two columns agree to six decimals, as the identity says.

**Common mistake.** Stopping when `||x_(k+1) − x_k||` is small. On the matrix above this test never passes: the real output shows the value rising to `2.000000` while the line has converged to three decimal places. A program with this test runs to its step limit and reports "did not converge" on a problem that converged. Notice it by trying a matrix with a negative top eigenvalue. Use the residual `||A x − rho x||` of a unit vector to check approximate eigenpair validity. Rayleigh-quotient change and `1 − |x_(k+1)* x_k|` can diagnose progress, but neither alone certifies the eigenpair tolerance. For `diag(1, −1)` from `(1, 1)/sqrt(2)`, successive lines are perpendicular and both quotients are zero; the residual remains one. Even a nearly unchanged line needs the residual check.

#### Idea 5: the two worked phase examples, checked

The original text gives two examples. Check the second by hand: `A = diag(−2, 1)`, `x_0 = (3, 4)/5`.

1. Start Rayleigh quotient: the weights are the squared coordinates, `9/25` and `16/25`. `rho_0 = (−2)(9/25) + (1)(16/25) = −18/25 + 16/25 = −2/25`. This matches the text.
2. Distance from the top eigenvalue −2: `−2/25 − (−2) = −2/25 + 50/25 = 48/25`. The text's formula `48/(9·4^k + 16)` at `k = 0` gives `48/25`. Agreed.
3. Tangent at step `k`: unwanted size `4·1^k = 4`; wanted size `3·2^k`. So `t_k = 4/(3·2^k) = (4/3)2^(−k)`. Agreed.
4. Why "early Rayleigh values need not resemble the dominant eigenvalue": `rho_0 = −0.08` is closer to the other eigenvalue, 1, than to −2. The start had more weight (`16/25`) on the second coordinate.

The first example, `A = diag(2i, 1)`, has a complex top eigenvalue `2i`, of modulus 2. Multiplying by `i` turns a complex number a quarter turn, so the first coordinate's phase cycles through `1, i, −1, −i`. It is the complex version of the sign flip above: the vector never settles, and the line does.

**Why a researcher cares.** Power iteration needs one operation from the matrix: "multiply a vector by it". It never needs the entries. That is why it is the standard tool for the two measurements below, on matrices that are too large to store.

*The largest curvature of a loss.* The **Hessian** `H` of a loss is the square matrix of its second derivatives with respect to the parameters ([lesson 047](../05_calculus/047_hessians_extrema_and_the_spectral_theorem.md)). A network with a million parameters has a Hessian with 10^12 entries; it is never built. Its product with a vector, `H v`, can be computed at about the cost of a gradient: differentiate the loss once to get the gradient `g`, form the number `g·v`, and differentiate that number again. This is a **Hessian–vector product**. LeCun, Simard and Pearlmutter (1993) combined exactly these two ideas, a Hessian–vector product and "the power method", to estimate the largest Hessian eigenvalue of a network, and wrote that "a good estimate of the eigenvalue can be obtained with a very small number of iterations (typically about 10)" (source 1). Pearlmutter (1994) gave the exact product by differentiating twice (source 2). The top eigenvalue matters because of the stability rule in the main tutorial, [chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md): along a direction with curvature `lambda`, one gradient step multiplies the coordinate by `1 − eta·lambda`, and "SGD is stable only if `eta·lambda < 2` for every direction, so the steepest direction caps the learning rate". For a positive-definite quadratic, every direction contracts exactly when `0 < eta < 2/lambda_max`. At the upper boundary the top coordinate does not shrink. For an indefinite Hessian this bound only controls positive-curvature directions: a negative eigenvalue gives `1 − eta lambda > 1` for every positive `eta`. A zero eigenvalue leaves its coordinate unchanged. Power iteration targets largest modulus, which need not be the largest positive eigenvalue. Cohen and co-authors (2021) report that in full-batch training this top eigenvalue "hovers just above" `2/eta` (source 4). The same rule is run with numbers in [code/nn/nn1.py](../../../code/nn/nn1.py), lines 582 to 585: a Hessian `diag(1, 10)` and the two learning rates 0.05 and 0.21, one below and one above `2/10`.

The snippet does both things for real. Part 1: a quadratic loss whose Hessian is the running matrix. Part 2: a network with 13 parameters. This snippet uses PyTorch (`torch`), which is not NumPy; the notebook repeats the idea with NumPy only.

**The function used below.** The hyperbolic tangent is `tanh(z) = (exp(z) − exp(−z))/(exp(z) + exp(−z))`. It maps real inputs into `(−1, 1)` and is applied separately to every entry of the hidden-layer array. For example, `tanh(0) = 0` and `tanh(1) ≈ 0.761594`. Autograd differentiates the composed loss; this snippet does not require you to derive the network's full Hessian by hand.

<!-- run:076-07 -->
```python
import torch

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)

# Part 1: a quadratic loss f(w) = 1/2 w^T H w with a known Hessian.
H = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
w = torch.tensor([0.3, -0.7], requires_grad=True)

def loss_quadratic(w):
    return 0.5 * w @ (H @ w)

def hvp(loss_fn, params, v):
    """Hessian-vector product by differentiating twice. The Hessian is never built."""
    loss = loss_fn(params)
    (grad,) = torch.autograd.grad(loss, params, create_graph=True)
    (hv,) = torch.autograd.grad(grad @ v, params)
    return hv

v = torch.tensor([1.0, 0.0])
for k in range(5):
    hv = hvp(loss_quadratic, w, v)
    rho = (v @ hv).item()
    print(f"quadratic step {k}: Rayleigh quotient {rho:.6f}")
    v = hv / hv.norm()

# Part 2: a tiny network. 2 inputs, 3 tanh units, 1 output: 13 parameters in one flat vector.
X = torch.randn(20, 2)
y = torch.sin(X[:, :1] * 2.0) + 0.5 * X[:, 1:]
theta = (0.5 * torch.randn(13)).requires_grad_(True)

def loss_network(theta):
    W1 = theta[0:6].reshape(3, 2)
    b1 = theta[6:9]
    W2 = theta[9:12].reshape(1, 3)
    b2 = theta[12:13]
    hidden = torch.tanh(X @ W1.T + b1)
    prediction = hidden @ W2.T + b2
    return ((prediction - y) ** 2).mean()

v = torch.randn(13)
v = v / v.norm()
for k in range(1, 21):
    hv = hvp(loss_network, theta, v)
    rho = (v @ hv).item()
    residual = (hv - rho * v).norm().item()
    if k in (1, 2, 5, 10, 15, 20):
        print(f"network Hv product {k:3d}: Rayleigh quotient {rho:.6f}  residual norm {residual:.2e}")
    v = hv / hv.norm()

full = torch.autograd.functional.hessian(loss_network, theta.detach())
eigs = torch.linalg.eigvalsh(full)
print("full 13 by 13 Hessian, eigenvalues by size:", [round(e, 4) for e in sorted(eigs.tolist(), key=abs, reverse=True)[:3]])
print(f"positive-curvature contraction bound (strict), 2 / lambda_max: {2 / eigs.max().item():.4f}")
print("positive step contracting every direction exists:", bool(torch.all(eigs > 0)))
```
<!-- out:076-07 -->
```text
quadratic step 0: Rayleigh quotient 2.000000
quadratic step 1: Rayleigh quotient 2.800000
quadratic step 2: Rayleigh quotient 2.975610
quadratic step 3: Rayleigh quotient 2.997260
quadratic step 4: Rayleigh quotient 2.999695
network Hv product   1: Rayleigh quotient 0.649058  residual norm 1.04e+00
network Hv product   2: Rayleigh quotient 1.401866  residual norm 1.18e+00
network Hv product   5: Rayleigh quotient 5.343578  residual norm 7.93e-01
network Hv product  10: Rayleigh quotient 5.509177  residual norm 2.61e-03
network Hv product  15: Rayleigh quotient 5.509179  residual norm 8.61e-06
network Hv product  20: Rayleigh quotient 5.509179  residual norm 2.86e-08
full 13 by 13 Hessian, eigenvalues by size: [5.5092, 1.7598, -1.4232]
positive-curvature contraction bound (strict), 2 / lambda_max: 0.3630
positive step contracting every direction exists: False
```

Line by line:

- `torch.manual_seed(0)` fixes the random numbers. `torch.set_default_dtype(torch.float64)` sets the default floating-point dtype to float64. Integer inputs still infer an integer dtype, and an explicit `dtype=` still takes precedence (source 16).
- `H` is the running matrix as a tensor. `w` is a point in parameter space; `requires_grad=True` tells PyTorch to record operations on it so that derivatives can be taken.
- `loss_quadratic(w)` returns `1/2 · w·(H w)`. Its gradient is `H w` and its Hessian is `H`.
- `hvp(loss_fn, params, v)` is the Hessian–vector product. `torch.autograd.grad(loss, params, create_graph=True)` returns the gradient and, because of `create_graph=True`, records how the gradient itself was computed, so that it can be differentiated again (source 6). `grad @ v` is one number, the dot product of the gradient with `v`. The second `torch.autograd.grad` differentiates that number with respect to the parameters; the result is `H v`. The `(grad,) = ...` form unpacks a tuple of one element.
- The first loop is power iteration: `hv = hvp(...)`, the Rayleigh quotient `v @ hv` (`v` has length one), then `v = hv / hv.norm()`. `.item()` turns a one-element tensor into a Python float.
- `X` is 20 random inputs with 2 features; `y` is a target made from them. `theta` is one flat vector of 13 parameters.
- `loss_network(theta)` cuts `theta` into a 3 by 2 weight matrix, 3 biases, a 1 by 3 weight matrix and 1 bias; computes `tanh` hidden units and a prediction; and returns the mean squared error.
- The second loop is the same power iteration on the network's Hessian at `theta`. `residual = (hv - rho * v).norm()` is the eigenpair residual `||H v − rho v||`.
- `torch.autograd.functional.hessian` builds the full 13 by 13 Hessian. This is possible only because the network is tiny; it is here to check the answer. `torch.linalg.eigvalsh` returns its eigenvalues.

Read the output. Part 1 prints `2.000000, 2.800000, 2.975610, 2.997260, 2.999695`: the hand table above, reproduced by differentiating a loss twice, with no matrix product by `H` written in the loop. Part 2: after 10 Hessian–vector products the estimate is `5.509177`; the full Hessian's largest eigenvalue is `5.5092`. The residual falls by about a factor of 3 per product, which matches the ratio of the two largest sizes, `1.7598/5.5092 ≈ 0.32`. Note the third eigenvalue, `−1.4232`: away from a minimum a Hessian can have negative eigenvalues. Power iteration finds the eigenvalue that is largest **in size**, whatever its sign. LeCun and co-authors say the same in a footnote: "largest in absolute value, not largest algebraically". The last lines give the positive-curvature contraction bound `2/lambda_max ≈ 0.3630` and report that this Hessian is not positive definite. Along the displayed negative eigenvalue, the multiplier is about `1 + 1.4232 eta`, so no positive step contracts every direction. For example, `eta = 0.1` gives about `1.14232`, which exceeds one. These multipliers describe the quadratic model with this Hessian held fixed at `theta`; the network loss itself can change its Hessian as `theta` changes.

What goes wrong in research when this is misunderstood: a reported "sharpness" computed with too few products on a problem with a small gap is an underestimate, because the Rayleigh quotient approaches the top eigenvalue from the inside; and a Hessian whose largest-size eigenvalue is negative gives a "top eigenvalue" that is not a curvature that limits the learning rate.

*The spectral norm of a weight matrix.* The **spectral norm** of a matrix `W` is its largest singular value, `sigma_1(W)`: the largest factor by which `W` can stretch a vector ([lesson 028](../03_linear_algebra/028_symmetric_matrices_and_svd.md)). The singular values of `W` are the square roots of the eigenvalues of the symmetric matrix `WᵀW`. So power iteration on `WᵀW` finds `sigma_1²`, and it needs only products with `W` and with `Wᵀ`. Miyato and co-authors (2018) use this in spectral normalisation: "we can use the power iteration method to estimate" the spectral norm, with the update `v ← Wᵀu/||Wᵀu||`, `u ← W v/||W v||` (source 3, section 2.1 and appendix A). PyTorch's `torch.nn.utils.parametrizations.spectral_norm` does the same: its documentation describes power updates on weight access in training mode, with the count controlled by `n_power_iterations` (source 5). The main tutorial reads spectral norms from a full singular value decomposition instead, in [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py), lines 293 to 296, which is affordable for one 768-wide matrix.

<!-- run:076-08 -->
```python
import numpy as np

rng = np.random.default_rng(0)
W = rng.standard_normal((6, 4))          # a weight matrix: 6 outputs, 4 inputs

v = rng.standard_normal(4)
v = v / np.linalg.norm(v)
print(" k   estimate of the largest singular value")
for k in range(1, 31):
    u = W @ v                            # shape (6,)
    u = u / np.linalg.norm(u)
    v = W.T @ u                          # shape (4,): one step of power iteration on W^T W
    sigma = np.linalg.norm(v)
    v = v / sigma
    if k in (1, 2, 5, 10, 20, 30):
        print(f"{k:2d}   {sigma:.8f}")

singular_values = np.linalg.svd(W, compute_uv=False)
print("singular values from np.linalg.svd:", np.round(singular_values, 8))
print("ratio that sets the speed, (sigma_2 / sigma_1)^2:", round((singular_values[1] / singular_values[0]) ** 2, 4))
```
<!-- out:076-08 -->
```text
 k   estimate of the largest singular value
 1   2.02361917
 2   2.03256123
 5   2.49215485
10   3.03568008
20   3.03607305
30   3.03607305
singular values from np.linalg.svd: [3.03607305 2.03353978 1.85632649 0.8953714 ]
ratio that sets the speed, (sigma_2 / sigma_1)^2: 0.4486
```

Line by line:

- `rng = np.random.default_rng(0)` creates a random generator with a fixed seed. `W` has shape `(6, 4)`.
- `v` is a random unit vector of shape `(4,)`.
- `u = W @ v` has shape `(6,)`; it is normalised.
- `v = W.T @ u` has shape `(4,)`. The two products together are one multiplication by `WᵀW`, up to scaling.
- `sigma = np.linalg.norm(v)` is the estimate. When `u` and `v` have converged to the top singular vectors, `||Wᵀu|| = sigma_1`.
- `np.linalg.svd(W, compute_uv=False)` returns all singular values, largest first, for the check.

Read the output: the estimate rises from `2.0236` to `3.03607305`, which equals the first singular value from `np.linalg.svd` to eight decimals. The speed is set by `(sigma_2/sigma_1)² ≈ 0.4486`, the ratio of the two largest eigenvalues of `WᵀW`. PyTorch performs `n_power_iterations` updates whenever the parametrized weight is accessed in training mode; the default is one (source 5). Several uncached accesses can occur within one optimizer step. Keeping the previous singular-vector estimates can make one iteration a useful approximation when the weights change little. Accuracy still depends on the inherited vector error, target overlap, spectral gap and requested tolerance. For the unchanged matrix `W = diag(3, 1)` and a unit start proportional to `(1e-12, 1)`, the two updates in this snippet give an estimate that prints as `1.0`, although the spectral norm is 3. Unchanged weights alone do not imply an accurate inherited vector.

## Missing coordinates, equal moduli and subspace targets

If c_1=0, the target coordinate remains zero forever. For diag(3,1), start e_2:
every normalized power remains e_2. An exact zero residual at eigenvalue one
certifies that eigenpair; it does not certify that it is the modulus-dominant
eigenpair. Floating rounding may introduce a missing component in practice,
but that is not the exact theorem's starting premise or a reproducible guarantee.

If moduli tie, the strict-ratio proof does not apply. For diag(1,−1), start
(1,1)/sqrt(2). The iterates alternate between (1,1)/sqrt(2) and (1,−1)/sqrt(2).
They are different lines: their inner product is zero, and their projectors
alternate. Removing one global sign cannot make them converge to one eigenline.

There is a useful **subspace** theorem. Let S be spanned by all eigenvectors
whose eigenvalues have common largest modulus a>0. Suppose S is proper,
`b=max_outside|lambda_j|<a`, and P_S x_0≠0. The norm of the in-S part of
A^k x_0 is a^k||P_S x_0||; the outside part is at most b^k||(I−P_S)x_0||.
Thus the outside/in-S ratio is at most its initial ratio times (b/a)^k.
The outside projection of the normalized iterate tends to zero. Different
phases of different in-S eigenvalues can keep the direction rotating **within**
S. This theorem asserts convergence to a subspace, not a preferred basis vector.

If every eigenvalue within S is the same lambda_star, its projection is
lambda_star^k P_S x_0. After phase alignment, the limiting unit direction is
P_S x_0/||P_S x_0||. It depends on the starting projection. For diag(2,2,1)
and raw start (1,i,1), this direction is (1,i,0)/sqrt(2), with outside length
`1/sqrt(2·4^k+1)`. No arbitrary member of the repeated eigenspace is singled out
by the matrix.

If S is the whole space, the outside projection is already zero. Do not take
a maximum over an empty outside set or attach an artificial contraction ratio.
If P_S x_0=0, this subspace theorem fails for the same missing-component reason.
If A=0, any nonzero vector is already an eigenvector with eigenvalue zero,
but the next power product is zero and cannot be normalized. An exact eigenpair
stop can precede that product; a forced normalized step fails. For n=1 there
is only one line: a nonzero scalar multiplication changes phase but not that
line, and the zero scalar uses this same zero-product branch.

### Step by step: the failure cases, produced for real

The theorem of the previous section has two kinds of hypothesis: one about the start (`c_1 ≠ 0`) and one about the eigenvalues (one strictly largest in size). This part removes each in turn and runs what happens.

#### Idea 1: a start with no component along the top direction

**Say it aloud.** Read `c_1 = 0` as "c one equals zero". By meaning: "the start vector is perpendicular to the top eigenvector; it contains none of it." Read "the target coordinate remains zero forever" with its reason: "zero times any eigenvalue is zero."

**How to think about it.**

1. *What kind of statement is it?* A statement about exact arithmetic. In exact arithmetic, `lambda_1^k · 0 = 0` for every `k`.
2. *What does the iteration do instead?* It runs power iteration on the remaining coordinates. If the occupied modes have one eigenvalue with strictly largest nonzero modulus, their iterates converge to its eigenline. The displayed vectors can still change sign or phase. For `diag(5, −3, 2)` from `(0, 1, 1)`, the powers are `(0, (−3)^k, 2^k)`; the ratio `(2/3)^k` tends to zero, so the line for −3 wins. Tied occupied moduli need the separate subspace argument below.
3. *What does the result look like from outside?* A perfect eigenpair: the residual is zero. Nothing in the output says "this is the wrong one". The original text: "An exact zero residual at eigenvalue one certifies that eigenpair; it does not certify that it is the modulus-dominant eigenpair."
4. *What do floats change?* Rounding can introduce a target component on some problems, as the next run shows. Its direction and size depend on the matrix, the represented inputs and the operations. It can also preserve a missing component while other entries round: on `diag(3, 0.7, 0.2)` from a vector proportional to `(0, 1, 1)`, the first product entry remains `3·0 + 0·x_2 + 0·x_3 = 0`. Normalisation preserves that zero; after 100 float steps it is still zero. The exact eigenvalue ratio predicts ideal amplification of a seeded component. Later rounded steps need separate error analysis. As the original text says, rounding "is not the exact theorem's starting premise or a reproducible guarantee."

**By hand, every step.** `A = [[2, 1], [1, 2]]`, start `(1, -1)`.

1. Coordinates of the start: along `(1, 1)`: `(1 + (−1))/2 = 0`. Along `(1, -1)`: `(1 − (−1))/2 = 1`.
2. Multiply: `A (1, -1) = (2 − 1, 1 − 2) = (1, -1)`. The vector is unchanged; its eigenvalue is 1.
3. Rayleigh quotient: `(1, -1)·(1, -1)/((1, -1)·(1, -1)) = 2/2 = 1`.
4. Residual: `A x − 1·x = (0, 0)`. Exactly zero.
5. Every later step repeats step 2. The iteration reports the eigenvalue 1 for ever. The top eigenvalue is 3.

An ideal amplification estimate, by hand. Suppose one rounding error plants a top component of size `2e-15` relative to the rest, and subsequent steps are exact, multiplying the ratio by 3. The component reaches size 1 when `2e-15 · 3^k ≈ 1`, that is `k ≈ log(5e14)/log(3) ≈ 33.9/1.0986 ≈ 31` steps later. The rounded run below shows a jump between steps 32 and 36; this ideal estimate does not predict its rounding errors.

**In Python, line by line.** Plain Python. Part 1 uses exact fractions; Part 2 uses floats (`math` only, no NumPy), on a matrix with the same eigenvalues 3 and 1 whose eigenvectors are turned by 0.3 radians, so that its entries are not exact binary numbers.

<!-- run:076-09 -->
```python
import math
from fractions import Fraction

# Part 1: exact arithmetic. A = [[2, 1], [1, 2]], start along (1, -1): no part along (1, 1).
x = [Fraction(1), Fraction(-1)]
for k in range(1000):
    x = [2 * x[0] + x[1], x[0] + 2 * x[1]]
print("exact, after 1000 multiplications:", [str(v) for v in x], " part along (1, 1):", x[0] + x[1])

# Part 2: floats. The same eigenvalues 3 and 1, with the eigenvectors turned by 0.3 radians,
# so that the entries of the matrix and of the start are not exact in binary.
c, s = math.cos(0.3), math.sin(0.3)
B = [[3 * c * c + s * s, 2 * c * s],
     [2 * c * s, 3 * s * s + c * c]]
top = [c, s]                      # the eigenvector for 3
x = [-s, c]                       # the eigenvector for 1: perpendicular to top
print("float start: part along the top direction:", x[0] * top[0] + x[1] * top[1])
print("  k   Rayleigh quotient   part along the top direction")
for k in range(57):
    y = [B[0][0] * x[0] + B[0][1] * x[1], B[1][0] * x[0] + B[1][1] * x[1]]
    rho = (x[0] * y[0] + x[1] * y[1]) / (x[0] * x[0] + x[1] * x[1])
    along = x[0] * top[0] + x[1] * top[1]
    if k % 8 == 0 or k in (34, 36):
        print(f"{k:3d}   {rho:.6f}            {abs(along):.1e}")
    length = math.hypot(y[0], y[1])
    x = [y[0] / length, y[1] / length]
```
<!-- out:076-09 -->
```text
exact, after 1000 multiplications: ['1', '-1']  part along (1, 1): 0
float start: part along the top direction: 0.0
  k   Rayleigh quotient   part along the top direction
  0   1.000000            0.0e+00
  8   1.000000            1.9e-13
 16   1.000000            1.2e-09
 24   1.000000            8.0e-06
 32   1.005540            5.3e-02
 34   1.367339            4.3e-01
 36   2.895966            9.7e-01
 40   2.999983            1.0e+00
 48   3.000000            1.0e+00
 56   3.000000            1.0e+00
```

Line by line:

- Part 1: `x = [Fraction(1), Fraction(-1)]` is the start. The loop applies `A` one thousand times with exact arithmetic. The print shows `['1', '-1']` and a top component `x[0] + x[1]` of exactly 0.
- Part 2: `c, s = math.cos(0.3), math.sin(0.3)` are two floats. `B` is the matrix `3·(top)(top)ᵀ + 1·(other)(other)ᵀ` written out entry by entry, where `top = (c, s)` and `other = (−s, c)`.
- `x = [-s, c]` is the eigenvector for eigenvalue 1. The print shows its top component computed in floats: `0.0`.
- In the loop, `y` is `B x`, `rho` is the Rayleigh quotient, and `along` is the dot product of `x` with the top direction.
- `if k % 8 == 0 or k in (34, 36):` prints every eighth step and two extra steps near the jump. `%` is the remainder operator.
- `{abs(along):.1e}` prints the size in scientific notation with one decimal: `1.9e-13` means `1.9 × 10^−13`.
- `math.hypot(y[0], y[1])` is the length `sqrt(y[0]² + y[1]²)`.

Read the output. Exact arithmetic: no change after 1000 steps. Floats: the top component is `0.0` at the start, `1.9e-13` at step 8, `1.2e-09` at step 16, `8.0e-06` at step 24. Each 8 steps multiply it by about `3^8 = 6561`. The Rayleigh quotient prints `1.000000` for 24 steps, then moves through `1.37` and `2.90`, and is `3.000000` from step 48 on. A reader who stopped at step 20 would have a residual below `1e-6` and the wrong eigenvalue.

#### Idea 2: two eigenvalues of equal size

**Say it aloud.** Read "moduli tie" as "two eigenvalues have the same size". Examples: 1 and −1 (both of size 1); `i` and `−i` (both of size 1). By meaning: "no eigenvalue is strictly largest in size, so no component is amplified relative to the other."

**How to think about it.** The ratio `q` of the theorem would be exactly 1, and `q^k = 1` does not shrink. Ask what the quotient of the two coordinates does: its size stays constant, and its sign or phase changes at every step. For distinct tied eigenvalues with both components occupied, the iterate can keep moving between different lines. Repeated equal eigenvalues instead multiply their whole eigenspace by one common scalar; a start on just one eigenline also stays there. Removing a sign cannot help, because the iterates are on **different lines**, not on one line with different signs.

**By hand, every step.** `A = diag(1, −1)`, start `(1, 1)/sqrt(2)`.

1. Multiply: `A (1, 1) = (1·1, (−1)·1) = (1, −1)`. Length `sqrt(2)`. So `x_1 = (1, −1)/sqrt(2)`.
2. Multiply: `A (1, −1) = (1, 1)`. So `x_2 = (1, 1)/sqrt(2) = x_0`.
3. The sequence alternates between two vectors. Their dot product is `(1·1 + 1·(−1))/2 = 0`: they are perpendicular, the largest possible disagreement between two lines.
4. Rayleigh quotient of either: `(1·1² + (−1)·1²)/2 = 0`. It is the midpoint of the eigenvalues 1 and −1, and it is not an eigenvalue.
5. Residual of `x_0`: `A x_0 − 0·x_0 = (1, −1)/sqrt(2)`, of length 1. The residual never shrinks.

**In Python, line by line.** NumPy, floats. Three matrices: the tie above; a quarter-turn rotation, whose eigenvalues are the complex pair `i` and `−i`; and `diag(1, −0.9)`, where the tie is broken by a small gap.

<!-- run:076-10 -->
```python
import math

import numpy as np


def run(name, A, x, steps):
    print(name)
    for k in range(steps + 1):
        rho = round(float(x @ A @ x), 4) + 0.0      # adding 0.0 turns a negative zero into zero
        angle = math.degrees(math.atan2(x[1], x[0]))
        print(f"  k={k}  x = ({x[0]:+.4f}, {x[1]:+.4f})  angle {angle:+8.2f} deg  Rayleigh {rho:+.4f}")
        y = A @ x
        x = y / np.linalg.norm(y)


s = 1.0 / math.sqrt(2.0)
run("diag(1, -1), start (1, 1)/sqrt(2): eigenvalues 1 and -1, equal in size",
    np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([s, s]), 4)
run("quarter turn [[0, -1], [1, 0]], start (1, 0): eigenvalues i and -i, equal in size",
    np.array([[0.0, -1.0], [1.0, 0.0]]), np.array([1.0, 0.0]), 4)
run("diag(1, -0.9), start (1, 1)/sqrt(2): sizes 1 and 0.9, a small gap",
    np.array([[1.0, 0.0], [0.0, -0.9]]), np.array([s, s]), 4)
```
<!-- out:076-10 -->
```text
diag(1, -1), start (1, 1)/sqrt(2): eigenvalues 1 and -1, equal in size
  k=0  x = (+0.7071, +0.7071)  angle   +45.00 deg  Rayleigh +0.0000
  k=1  x = (+0.7071, -0.7071)  angle   -45.00 deg  Rayleigh +0.0000
  k=2  x = (+0.7071, +0.7071)  angle   +45.00 deg  Rayleigh +0.0000
  k=3  x = (+0.7071, -0.7071)  angle   -45.00 deg  Rayleigh +0.0000
  k=4  x = (+0.7071, +0.7071)  angle   +45.00 deg  Rayleigh +0.0000
quarter turn [[0, -1], [1, 0]], start (1, 0): eigenvalues i and -i, equal in size
  k=0  x = (+1.0000, +0.0000)  angle    +0.00 deg  Rayleigh +0.0000
  k=1  x = (+0.0000, +1.0000)  angle   +90.00 deg  Rayleigh +0.0000
  k=2  x = (-1.0000, +0.0000)  angle  +180.00 deg  Rayleigh +0.0000
  k=3  x = (+0.0000, -1.0000)  angle   -90.00 deg  Rayleigh +0.0000
  k=4  x = (+1.0000, +0.0000)  angle    +0.00 deg  Rayleigh +0.0000
diag(1, -0.9), start (1, 1)/sqrt(2): sizes 1 and 0.9, a small gap
  k=0  x = (+0.7071, +0.7071)  angle   +45.00 deg  Rayleigh +0.0500
  k=1  x = (+0.7433, -0.6690)  angle   -41.99 deg  Rayleigh +0.1497
  k=2  x = (+0.7771, +0.6294)  angle   +39.01 deg  Rayleigh +0.2473
  k=3  x = (+0.8081, -0.5891)  angle   -36.09 deg  Rayleigh +0.3407
  k=4  x = (+0.8361, +0.5486)  angle   +33.27 deg  Rayleigh +0.4282
```

Line by line:

- `def run(name, A, x, steps):` prints one table for one matrix.
- `rho = round(float(x @ A @ x), 4) + 0.0` rounds the Rayleigh quotient to four decimals. Adding `0.0` turns the float "negative zero" into ordinary zero, so that the print shows `+0.0000` and not `-0.0000`.
- `{angle:+8.2f}` prints the angle with a sign, eight characters wide, two decimals.
- `s = 1.0 / math.sqrt(2.0)` is about 0.7071.

Read the output. First table: the angle alternates `+45, −45, +45, −45` and the Rayleigh quotient stays at 0. Second table: the rotation matrix turns the vector by 90 degrees each step; it visits four directions and never settles; its eigenvalues are not real, and a real vector cannot converge to a complex eigenvector. Third table: with sizes 1 and 0.9 the angle still alternates in sign, and its size shrinks slowly: 45, 41.99, 39.01, 36.09, 33.27 degrees. The tangent is multiplied by 0.9 per step. A tie is the limit of slower and slower convergence.

**Picture.** Three panels. Left: the Rayleigh quotient against the step for the start with no top component. The blue dashed line is exact arithmetic: it stays at 1. The red line with dots is the float run: it sits at 1 for about 30 steps, then rises to 3 within about 6 steps. Middle: the same float run, showing the size of the top component on a log axis; the dots lie on the grey line "growth by the factor 3 per step", starting near `1e-16`. Right: the angle of the iterate against the step for `diag(1, −1)` (red circles, alternating between +45 and −45 for ever) and for `diag(1, −0.9)` (blue squares, an alternation that dies out). Conclude: exact arithmetic preserves a missing component; rounding introduced one in this run, but need not do so; a tie in size removes the strict-dominance guarantee, but does not forbid convergence. For `diag(2, 2, 1)` from `(1, 1, 1)`, the powers `(2^k, 2^k, 1)` approach the line through `(1, 1, 0)`.

![Three panels: a Rayleigh quotient that stays at 1 in exact arithmetic and jumps to 3 after about 30 float steps; the top component growing by 3 per step on a log axis; and iterate angles alternating for equal eigenvalue sizes](../../figures/076_failure_cases.png)

#### Idea 3: when several top eigenvalues tie, the target is a subspace

**Say it aloud.** Read `P_S` as "P sub S", "the projector onto S". By meaning: "the operation that keeps the part of a vector that lies in the subspace S and discards the rest." Read `b = max_outside |lambda_j| < a` as "b, the largest modulus among the eigenvalues outside S, is less than a". By meaning: "every eigenvalue that does not belong to the top group is strictly smaller in size than the top group."

**How to think about it.** Group the coordinates in two sets: those with the top size `a` (inside `S`), and the others (outside). The proof of the line theorem goes through with "the wanted coordinate" replaced by "the wanted group": the outside-to-inside length ratio is multiplied by at most `b/a` per step. What the theorem can no longer promise is one direction inside `S`. If the top eigenvalues are 1 and −1, the direction keeps moving inside `S` (the tie example above has `S` = the whole plane). If they are equal as numbers, as in `diag(2, 2, 1)`, the inside part is multiplied by one common number, so its direction stays where the start put it.

**By hand, every step.** `A = diag(2, 2, 1)`, raw start `(1, i, 1)`. Here `S` is spanned by the first two coordinate vectors.

1. After `k` multiplications: `(2^k, i·2^k, 1)`. (Each entry is multiplied by its diagonal value `k` times.)
2. Squared length: `|2^k|² + |i·2^k|² + 1² = 4^k + 4^k + 1 = 2·4^k + 1`. (The modulus of `i·2^k` is `2^k`.)
3. Outside part of the unit vector: the third entry, `1/sqrt(2·4^k + 1)`. This is the text's "outside length".
4. Inside part: `(2^k, i·2^k)/sqrt(2·4^k + 1)`. Its direction is `(1, i)/sqrt(2)` at every `k`: the factor `2^k` is common to both entries.
5. As `k` grows, the outside length tends to 0 like `2^(−k)/sqrt(2)`, and the unit vector tends to `(1, i, 0)/sqrt(2)`.

Check at `k = 1`: `2·4 + 1 = 9`, outside length `1/3`.

**In Python, line by line.** Plain Python with its built-in complex numbers; `1j` is Python's spelling of `i`.

<!-- run:076-11 -->
```python
import math

A = [2, 2, 1]                     # the diagonal of diag(2, 2, 1)
x = [1 + 0j, 1j, 1 + 0j]          # the raw start (1, i, 1); 1j is Python's spelling of i

print(" k   outside length          formula 1/sqrt(2*4^k+1)   in-S direction (first two entries, rescaled)")
for k in range(5):
    length = math.sqrt(sum(abs(v) ** 2 for v in x))
    unit = [v / length for v in x]
    outside = abs(unit[2])                                  # the part outside S = span(e1, e2)
    inside_length = math.sqrt(abs(unit[0]) ** 2 + abs(unit[1]) ** 2)
    direction = [unit[0] / inside_length, unit[1] / inside_length]
    formula = 1 / math.sqrt(2 * 4 ** k + 1)
    print(f"{k:2d}   {outside:.12f}          {formula:.12f}            "
          f"({direction[0].real:.6f}{direction[0].imag:+.6f}j, {direction[1].real:.6f}{direction[1].imag:+.6f}j)")
    x = [A[j] * x[j] for j in range(3)]                     # multiply by the diagonal matrix
print("1/sqrt(2) ≈", round(1 / math.sqrt(2), 6))
```
<!-- out:076-11 -->
```text
 k   outside length          formula 1/sqrt(2*4^k+1)   in-S direction (first two entries, rescaled)
 0   0.577350269190          0.577350269190            (0.707107+0.000000j, 0.000000+0.707107j)
 1   0.123456789005          0.123456789005            (0.707107+0.000000j, 0.000000+0.707107j)
 2   0.174077655956          0.174077655956            (0.707107+0.000000j, 0.000000+0.707107j)
 3   0.088045090633          0.088045090633            (0.707107+0.000000j, 0.000000+0.707107j)
 4   0.044151078569          0.044151078569            (0.707107+0.000000j, 0.000000+0.707107j)
1/sqrt(2) ≈ 0.707107
```

Line by line:

- `A = [2, 2, 1]` stores only the diagonal.
- `x = [1 + 0j, 1j, 1 + 0j]` is a list of three complex numbers.
- `abs(v)` of a complex number is its modulus. `length` is the Euclidean length.
- `outside = abs(unit[2])` is the size of the third entry.
- `direction` rescales the first two entries to length one. `.real` and `.imag` are the real and imaginary parts of a complex number.
- `x = [A[j] * x[j] for j in range(3)]` multiplies by the diagonal matrix.

Read the output: the two length columns agree to twelve decimals (`0.123456789005` at `k = 1`), and the in-S direction is `(0.707107, 0.707107j)` in every row: `(1, i)/sqrt(2)`.

**Common mistake.** Reading a zero residual as "the top eigenpair was found". Run on `diag(3, 1)` with start `(0, 1)`, a correct power iteration stops at step 0 with eigenvalue 1 and residual `0.0e+00` (the status snippet near the end of this lesson prints exactly that line). The residual certifies **an** eigenpair. An absolutely continuous random start has a nonzero target component with probability one. Under the normal-matrix and strict-gap premises, this gives asymptotic line convergence. It does not certify that a finite residual stop found the top eigenvalue. On `diag(3, 1)`, a unit vector proportional to `(1e-12, 1)` has a nonzero top component, yet snippet 076-22 accepts at step zero near eigenvalue 1 with residual about `2e-12`. Agreement between several starts is useful evidence, but is not a certificate either. A verified spectral bound or a full decomposition can identify which eigenvalue was found.

**Why a researcher cares.** Hessians of real networks have groups of eigenvalues of nearly equal size, and near a symmetric point they can have a positive and a negative eigenvalue of nearly equal size. Then the ratio `q` is near 1, and a "top eigenvalue" estimate from a fixed small number of Hessian–vector products has not converged. The symptom is the one in the third table above: a Rayleigh quotient that is still drifting. The defence is to report the residual `||H v − rho v||` beside the estimate, and to rerun from a second random start. Spectral normalisation (source 3) states the same two hypotheses for its own use: "If there is no multiplicity in the dominant singular values and if u is not orthogonal to the first left singular vectors".

## The Rayleigh quotient has squared line error

For nonzero x define `rho(x)=x*Ax/(x*x)`. Multiplying x by any nonzero complex
scalar leaves rho unchanged, because numerator and denominator acquire the same
modulus squared. Let A be Hermitian and x unit. Its eigenvalues are real and

`rho(x)=Σ_j lambda_j |c_j|²`.

Relative to a target eigenvector q_1, subtract lambda_1 and use Σ|c_j|²=1:

`rho−lambda_1=Σ_(j≥2)(lambda_j−lambda_1)|c_j|²`.

If there are other modes, put `D=max_(j≥2)|lambda_j−lambda_1|`. Then

`|rho−lambda_1|≤D sin²(theta)`.

This is quadratic in the outside length. It is a one-way bound: contributions
with opposite signs can cancel, giving an exact Rayleigh value at a vector with
nonzero outside components. It does not imply the vector is an eigenvector.
For the negative-power example D=3 and sin²(theta_k)=16/(9·4^k+16), giving
exact error 48/(9·4^k+16), as stated above.

The Hermitian Rayleigh residual r=Ax−rho x is orthogonal to x because x\*r=0.
In spectral coordinates,

`||r||²=Σ_j(lambda_j−rho)²|c_j|²=Σ_j lambda_j²|c_j|²−rho²`.

The last equality follows by expanding the square and using the weighted mean
rho. This is a weighted variance. Zero variance means all occupied coordinates
have the same eigenvalue, hence x is an eigenvector. Small variance can occur
near different eigenvalues or inside clustered eigenspaces; interpreting it
requires the target and separation conditions of 075. For A=lambda I,
every vector has the exact same Rayleigh value and zero residual. In dimension
one the other-mode set is empty and D is unnecessary; in a larger scalar
matrix every eigenvalue difference is zero instead.

### Step by step: the Rayleigh quotient as a weighted mean, and why its error is squared

#### Idea 1: the Rayleigh quotient is a weighted mean of the eigenvalues

**Say it aloud.** Read `rho(x) = x*Ax/(x*x)` as "rho of x equals x star A x, over x star x". By meaning: "the stretch factor that A applies to x, measured along x itself." Read `rho(x) = Σ_j lambda_j |c_j|²` as "rho of x equals the sum over j of lambda j times the squared modulus of c j". By meaning: "a weighted mean of the eigenvalues; the weight of each eigenvalue is the squared size of the vector's coordinate along that eigenvector." Do not call `rho` "the eigenvalue of x". A vector that is not an eigenvector has no eigenvalue; it has a Rayleigh quotient.

**How to think about it.**

1. *What kind of object?* One number, computed from a matrix and a nonzero vector. For a Hermitian matrix it is a real number.
2. *What does it not depend on?* The length and the sign (or phase) of `x`: both `x*Ax` and `x*x` are multiplied by the same positive number when `x` is rescaled.
3. *Where must it lie?* A weighted mean with nonnegative weights that add to 1 lies between the smallest and the largest value ([lesson 005](../01_foundations/005_ratios_percentages_and_units.md)). So `rho` lies between the smallest and the largest eigenvalue.
4. *When is it exactly an eigenvalue?* When all the weight is on one eigenvalue (the vector is an eigenvector), and also, by accident, when weights on both sides balance. The second case is the cancellation below.

**By hand, every step.** `A = [[2, 1], [1, 2]]`, `x = (2, 1)`.

1. Direct route. `A x = (5, 4)`. `x·(A x) = 2·5 + 1·4 = 14`. `x·x = 5`. `rho = 14/5`.
2. Weighted-mean route. Unit vector `x/sqrt(5)`. Coordinate along `q_1 = (1, 1)/sqrt(2)`: `(2 + 1)/(sqrt(2) sqrt(5)) = 3/sqrt(10)`. Weight: `9/10`.
3. Coordinate along `q_2 = (1, −1)/sqrt(2)`: `(2 − 1)/sqrt(10) = 1/sqrt(10)`. Weight: `1/10`.
4. The weights add to 1: `9/10 + 1/10 = 1`.
5. Weighted mean: `3·(9/10) + 1·(1/10) = 27/10 + 1/10 = 28/10 = 14/5`. The two routes agree.

**The general weighted mean, one operation at a time.** Let `x = Σ_j c_j q_j` be a unit vector in the orthonormal eigenbasis of a Hermitian matrix.

1. Apply the matrix: `Ax = Σ_j lambda_j c_j q_j`. Each basis vector satisfies `Aq_j = lambda_j q_j`.
2. Take the conjugate transpose of the sum for `x`: `x* = Σ_i conjugate(c_i) q_i*`. Conjugation acts on each coefficient.
3. Distribute the product: `x*Ax = Σ_i Σ_j conjugate(c_i) lambda_j c_j (q_i* q_j)`.
4. Orthonormality says `q_i* q_j = 0` when `i ≠ j`, and `q_j* q_j = 1`. All cross terms vanish.
5. The surviving terms are `Σ_j lambda_j conjugate(c_j)c_j = Σ_j lambda_j |c_j|²`, by the definition of modulus squared.
6. Apply the same expansion to `x*x`: it is `Σ_j |c_j|² = 1`, since `x` is unit. Dividing by it gives the stated Rayleigh quotient. For a nonunit vector, divide by the sum of squared moduli instead.

**Say it aloud.** “q i star q j is zero for different indices and one for equal indices.” By meaning: perpendicular basis directions remove the cross terms, leaving squared coordinate sizes as weights. The two-coordinate calculation above checks the result by an independent matrix product.

#### Idea 2: the eigenvalue error is the square of the direction error

**Say it aloud.** Read `|rho − lambda_1| ≤ D sin²(theta)` as "the absolute value of rho minus lambda one is at most D times sine squared theta". By meaning: "the error of the eigenvalue estimate is at most a constant times the **square** of the size of the unwanted part of the vector." `D` is the largest distance from `lambda_1` to another eigenvalue.

**How to think about it.** Why squared, in one sentence: the weights in the weighted mean are **squares** of coordinates. If the unwanted coordinate has size 0.01, the weight that the wrong eigenvalue gets is 0.0001. So the eigenvalue estimate is far more accurate than the vector. Ask also what the inequality does not say: it is one-way. A small eigenvalue error does not prove a small direction error.

**By hand, every step.** The derivation, slowed down, for a Hermitian `A` and a unit vector `x`.

1. `rho = Σ_j lambda_j |c_j|²`. (Idea 1.)
2. `lambda_1 = lambda_1 · 1 = lambda_1 Σ_j |c_j|² = Σ_j lambda_1 |c_j|²`. (The weights add to 1. This is where "unit vector" is used.)
3. Subtract: `rho − lambda_1 = Σ_j (lambda_j − lambda_1)|c_j|²`.
4. The term with `j = 1` is `(lambda_1 − lambda_1)|c_1|² = 0`. Drop it: `rho − lambda_1 = Σ_(j≥2) (lambda_j − lambda_1)|c_j|²`.
5. Take absolute values and use the triangle inequality: `|rho − lambda_1| ≤ Σ_(j≥2) |lambda_j − lambda_1| |c_j|²`.
6. Bound each distance by the largest, `D`: `≤ D Σ_(j≥2) |c_j|²`.
7. `Σ_(j≥2)|c_j|²` is the squared length of the unwanted part of a unit vector, which is `sin²(theta)`. So `|rho − lambda_1| ≤ D sin²(theta)`.

With numbers, for the running example: `lambda_1 = 3`, the only other eigenvalue is 1, so `D = 2`, and with one other eigenvalue step 5 and step 6 are equalities: `3 − rho = 2 sin²(theta)`. In terms of the tangent `t`: `sin² = t²/(1 + t²)`. At `k = 1`, `t = 1/3`: `sin² = (1/9)/(10/9) = 1/10`, and `2·(1/10) = 1/5`. The hand table of the power section has `3 − rho_1 = 1/5`. Agreed. At `k = 2`, `t = 1/9`: `sin² = (1/81)/(82/81) = 1/82`, `2/82 = 1/41`. The table has `1/41`. Agreed.

So while the direction error goes `1, 1/3, 1/9, 1/27, 1/81`, the eigenvalue error goes `1, 1/5, 1/41, 1/365, 1/3281`: roughly `2/9^k`. One falls by 3 per step, the other by 9.

#### Idea 3: the residual is a weighted spread, and a correct value can hide a wrong vector

**Say it aloud.** Read `r = A x − rho x` as "r equals A x minus rho x". By meaning: "how far A x is from being a multiple of x; zero exactly when x is an eigenvector with eigenvalue rho." Read `||r||² = Σ_j (lambda_j − rho)²|c_j|²` as "the squared norm of r equals the sum of squared distances from each eigenvalue to rho, weighted by the squared coordinates". By meaning: "the weighted **variance** of the eigenvalues around their weighted mean."

**How to think about it.** Two numbers summarise a vector's relation to the matrix: `rho`, a weighted mean, and `||r||`, the weighted standard deviation around it. A mean can sit exactly on a value while the data are spread out on both sides of it. That is the cancellation case: `rho` equals an eigenvalue, and the vector is not an eigenvector. The residual detects it; the Rayleigh quotient alone does not.

**By hand, every step.** Residual at `k = 1` of the running example, unit vector `x = (2, 1)/sqrt(5)`, `rho = 14/5`.

1. Variance route: `Σ lambda_j² |c_j|² − rho² = 9·(9/10) + 1·(1/10) − (14/5)² = 82/10 − 196/25 = 205/25 − 196/25 = 9/25`.
2. Direct route: name the raw vector `u = (2, 1)`, so `x = u/sqrt(5)`. Its raw residual is `A u − (14/5)u = (5 − 28/5, 4 − 14/5) = (−3/5, 6/5)`. Its squared length is `9/25 + 36/25 = 45/25`. The unit-vector residual is the raw residual divided by `sqrt(5)`, so its squared length is `(45/25)/5 = 9/25`. Here `u·u = 5`, whereas `x·x = 1`.
3. Both routes give `||r||² = 9/25`, so `||r|| = 3/5`.

**One expansion used again in worked solution 8.** For `A = diag(−2, 1)`, write the coordinate magnitudes of a unit vector as `a, b ≥ 0`, with `a² + b² = 1`. Then `rho = −2a² + b² = −2 + 3b²`. The residual coordinates have magnitudes `3ab²` and `3a²b`: subtract `rho` from each eigenvalue and multiply by its coordinate. Thus `||r||² = 9a²b⁴ + 9a⁴b² = 9a²b²(a² + b²) = 9a²b²`, so `||r|| = 3ab`. Signs or complex phases do not change these squared magnitudes.

The cancellation, by hand. `A = diag(−1, 0, 1)`, `x = (1, 1, 1)/sqrt(3)`.

1. Weights: `1/3` each.
2. `rho = (−1)(1/3) + 0·(1/3) + 1·(1/3) = 0`. This is exactly the middle eigenvalue.
3. Variance: `(−1 − 0)²(1/3) + 0 + (1 − 0)²(1/3) = 2/3`. The residual norm is `sqrt(2/3) ≈ 0.816`. The vector is far from an eigenvector.

**In Python, line by line.** Plain Python, exact fractions.

<!-- run:076-12 -->
```python
from fractions import Fraction

A = [[2, 1],
     [1, 2]]


def matvec(M, x):
    return [M[0][0] * x[0] + M[0][1] * x[1],
            M[1][0] * x[0] + M[1][1] * x[1]]


def dot(x, y):
    return x[0] * y[0] + x[1] * y[1]


x = [1, 0]
print(" k   tangent t   sin^2 = t^2/(1+t^2)   3 - rho   2 sin^2   squared residual   variance formula")
for k in range(5):
    Ax = matvec(A, x)
    n2 = dot(x, x)
    rho = Fraction(dot(x, Ax), n2)
    t = Fraction(abs(x[0] - x[1]), x[0] + x[1])
    sin2 = t * t / (1 + t * t)
    r = [Fraction(Ax[0]) - rho * x[0], Fraction(Ax[1]) - rho * x[1]]     # residual of the raw vector
    r_norm2 = dot(r, r) / n2                                          # squared residual of the unit vector
    variance = Fraction(dot(Ax, Ax), n2) - rho * rho                  # sum lambda^2 |c|^2  -  rho^2
    print(f"{k:2d}   {str(t):>9}   {str(sin2):>19}   {str(3 - rho):>7}   {str(2 * sin2):>7}   "
          f"{str(r_norm2):>16}   {str(variance):>16}")
    x = Ax

print()
print("cancellation: A = diag(-1, 0, 1), x = (1, 1, 1)")
weights = [Fraction(1, 3)] * 3
values = [-1, 0, 1]
rho = sum(w * v for w, v in zip(weights, values))
variance = sum(w * (v - rho) ** 2 for w, v in zip(weights, values))
print("Rayleigh quotient:", rho, " squared residual norm:", variance)
```
<!-- out:076-12 -->
```text
 k   tangent t   sin^2 = t^2/(1+t^2)   3 - rho   2 sin^2   squared residual   variance formula
 0           1                   1/2         1         1                  1                  1
 1         1/3                  1/10       1/5       1/5               9/25               9/25
 2         1/9                  1/82      1/41      1/41            81/1681            81/1681
 3        1/27                 1/730     1/365     1/365         729/133225         729/133225
 4        1/81                1/6562    1/3281    1/3281      6561/10764961      6561/10764961

cancellation: A = diag(-1, 0, 1), x = (1, 1, 1)
Rayleigh quotient: 0  squared residual norm: 2/3
```

Line by line:

- The helpers and the loop are the power iteration of snippet 076-03, with whole-number directions.
- `sin2 = t * t / (1 + t * t)` is `sin²(theta)` from the tangent.
- `r = [Fraction(Ax[0]) - rho * x[0], ...]` is the residual of the raw (not normalised) vector.
- `r_norm2 = dot(r, r) / n2` divides by `x·x` to get the squared residual norm of the unit vector.
- `variance = Fraction(dot(Ax, Ax), n2) - rho * rho` is `Σ lambda_j²|c_j|² − rho²`, using `||A x||² = Σ lambda_j²|c_j|²` for a unit vector.
- The second block computes the weighted mean and the weighted variance for the cancellation example with a `zip` over weights and eigenvalues.

Read the output. The columns `3 - rho` and `2 sin^2` are identical in every row. The columns `squared residual` and `variance formula` are identical in every row. The last line shows a Rayleigh quotient of exactly 0, an eigenvalue of the matrix, with squared residual `2/3`.

**Picture.** One plot, log vertical axis, step `k` on the horizontal axis. Blue circles on a solid line: the direction error `t_k = (1/3)^k`. Red squares on a dashed line: the eigenvalue error `3 − rho_k`. Grey dotted line: `2 t_k²`. Look at the slopes: the red line falls twice as steeply as the blue one. At `k = 8` the direction error is about `1.5e-4` and the eigenvalue error is about `5e-8`. The dotted line stays above the red squares at every finite plotted step and becomes visually indistinguishable from them as the tangent gets small. Here `3 − rho_k = 2t_k²/(1 + t_k²) < 2t_k²`, since `t_k = 3^(−k) > 0`. At `k = 1` the bound is `2/9`, the error is `1/5`, and the gap is `1/45`. Conclude: the Rayleigh quotient gives roughly twice as many correct digits as the vector it was computed from.

![Log-scale plot of two errors against the step: the direction error falling by 3 per step and the Rayleigh quotient error falling by 9 per step, with the dotted bound two t squared above the second and approaching it](../../figures/076_rayleigh_squared.png)

**Common mistake.** Two errors in code, both run below. First: computing `x @ A @ x` for a vector that is not unit length and calling it the Rayleigh quotient. Second: for a complex vector, writing `z @ H @ z`, which uses the plain transpose and not the conjugate transpose `z*`.

<!-- run:076-13 -->
```python
import numpy as np

A = np.array([[2.0, 1.0],
              [1.0, 2.0]])
x = np.array([41.0, 40.0])                       # not unit length

print("wrong, no division by x.x :", x @ A @ x)
print("right, divided by x.x     :", (x @ A @ x) / (x @ x))

H = np.array([[1.0, 0.0],
              [0.0, 4.0]])
z = np.array([3 / 5, 4j / 5])                    # a complex unit vector: (3/5, 4i/5)
print("wrong, z.T without the conjugate:", np.round(z @ H @ z, 6))   # rounded: only the value near -2.2 matters
print("right, np.vdot conjugates z     :", np.vdot(z, H @ z))
print("length squared, wrong and right :", z @ z, np.vdot(z, z))
```
<!-- out:076-13 -->
```text
wrong, no division by x.x : 9842.0
right, divided by x.x     : 2.999695214873514
wrong, z.T without the conjugate: (-2.2+0j)
right, np.vdot conjugates z     : (2.9200000000000004+0j)
length squared, wrong and right : (-0.28000000000000014+0j) (1+0j)
```

The first wrong value is `9842.0`: the numerator alone, 3281 times too large. Notice it because a Rayleigh quotient must lie between the smallest and largest eigenvalue, here between 1 and 3. The repair is to divide by `x @ x`. The second wrong value is `−2.2`, which is outside the range `[1, 4]` of the eigenvalues of `diag(1, 4)`; the wrong "length squared" is `−0.28`, and a squared length cannot be negative. The repair is `np.vdot`, which conjugates its first argument (source 8): it gives `2.92 = 73/25`, the value in the original text's solution 7, and length squared 1. (The trailing digits `2.9200000000000004` are float rounding.) The wrong value is printed through `np.round(..., 6)`, which rounds the real and the imaginary part to six decimals: unrounded, it printed `(-2.2000000000000006+0j)` on one machine (x86_64) and `(-2.2+0j)` on another (aarch64), because the last bit of a sum of rounded products came out differently on the two processors (the exact cause was not traced). The point, a value outside `[1, 4]`, does not depend on that bit, so the line shows only the digits that do not change.

**Why a researcher cares.** This section explains the remark of LeCun and co-authors that about ten power iterations give "a good estimate of the eigenvalue" although the procedure "is slow if good accuracy is required" (source 1): the eigenvalue estimate is accurate to the square of the vector's error. If a paper needs the top Hessian **eigenvalue** (for the stability cap `2/lambda_max` of [chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md)), a rough vector is enough. If it needs the top **eigenvector** (to project gradients on it, or to plot the loss along it), the same number of products gives only half as many digits. Quoting the eigenvalue's accuracy for the eigenvector is a real and common overstatement.

## Fixed-shift inverse iteration: derive the amplification

Choose sigma∈C **outside** the spectrum and define M=A−sigma I. The exact step
is solve `M y_(k+1)=x_k`, then normalize y_(k+1). Because M is invertible and
x_k≠0, y_(k+1)≠0. We do not explicitly form an inverse as the definition of
the algorithm; the notation M^−1 describes the exact linear map computed by a
solve.

If A=Q diag(lambda_j)Q\* is normal, then

`M^−1=Q diag(1/(lambda_j−sigma))Q*`.

Multiplying both expressions verifies the identity. It also shows the inverse
is normal. Suppose a simple target lambda_1 is uniquely closest to sigma,

`0<|lambda_1−sigma|<min_(j≥2)|lambda_j−sigma|`, `c_1≠0`.

Apply the power proof to the inverse eigenvalues. With
`q_sigma=|lambda_1−sigma|/min_(j≥2)|lambda_j−sigma|<1`,

`tan(theta_k)≤tan(theta_0) q_sigma^k`.

The normalized vector may keep changing phase according to
`(1/(lambda_1−sigma))/|1/(lambda_1−sigma)|`; line/projector comparison is
still necessary. A fixed shift does not create a missing target component.
Tied closest distances can prevent one-line convergence. A repeated closest
eigenvalue instead gives a natural eigenspace target with a strict outside gap.
If that target is the whole space, every starting line is already an eigenline
for a scalar matrix and there is no other-distance minimum.

### Worked nonreal shift

Let `A=diag(1+i,4−i)`, sigma=i and raw start (1,1). Then

`M=diag(1,4−2i)`, `M^−1=diag(1,(2+i)/10)`.

The exact first solve returns raw y=(1,(2+i)/10), which can be checked by
multiplication: (4−2i)(2+i)/10=1. Its second coordinate has modulus
1/sqrt(20). The normalized first vector is that raw y divided by sqrt(21/20).
At k steps, the tangent to the first line is `(1/sqrt(20))^k`. Dropping the
imaginary shift would give a different matrix, different factors and a different
ratio. This is a hand verification of an exact equation, not execution of a
numerical solver.

### Step by step: inverse iteration with a fixed shift

#### Idea 1: shifting and inverting changes the multipliers and keeps the directions

**Say it aloud.** Read `M = A − sigma I` as "M equals A minus sigma times the identity". By meaning: "subtract the number sigma from every diagonal entry of A." Read `M y_(k+1) = x_k` as "M times y sub k plus one equals x sub k". By meaning: "find the vector y that M sends to the current iterate." Read `M^−1 = Q diag(1/(lambda_j − sigma)) Q*` as "M inverse equals Q times the diagonal matrix of one over lambda j minus sigma, times Q star". By meaning: "the inverse of the shifted matrix has the same eigenvectors as A; each eigenvalue lambda j is replaced by one divided by the complex difference `lambda_j − sigma`. Its modulus is the reciprocal distance, and its phase is the negative of that difference's phase." Do not say "divide by M". Matrices are not divided; an equation is solved.

**How to think about it.**

1. *What is the idea?* Power iteration finds the eigenvalue of largest size. To find a different eigenvalue, change the matrix so that the wanted eigenvalue becomes the largest. The matrix `(A − sigma I)^−1` has eigenvalues `1/(lambda_j − sigma)`. The largest of these belongs to the `lambda_j` **closest** to `sigma`.
2. *What is chosen by the user?* The shift `sigma`. It must not be an eigenvalue, or `M` has no inverse.
3. *What is the new ratio?* The theorem of the power section, applied to `M^−1`: `q_sigma = (distance from sigma to the closest eigenvalue)/(distance from sigma to the second closest)`.
4. *What does "closest" mean for complex numbers?* Smallest modulus of the difference. Not smallest real part.
5. *What does a step cost?* One linear solve, instead of one matrix–vector product. A Hessian–vector-product interface does not supply a direct factorisation. An iterative linear solver can use these products to approximate a shifted solve: `(H − sigma I)v = Hv − sigma v`. Its cost and solve error need separate control. Plain power iteration avoids this inner solve (source 13).

**By hand, every step.** Why the eigenvalues of `M^−1` are `1/(lambda_j − sigma)`.

1. `A q_j = lambda_j q_j`. (Eigenpair.)
2. `(A − sigma I) q_j = A q_j − sigma q_j = (lambda_j − sigma) q_j`. (Distributive law; `I q_j = q_j`.)
3. So `q_j` is an eigenvector of `M` with eigenvalue `lambda_j − sigma`.
4. Apply `M^−1` to both sides of `M q_j = (lambda_j − sigma) q_j`: `q_j = (lambda_j − sigma) M^−1 q_j`.
5. Divide by the nonzero number `lambda_j − sigma`: `M^−1 q_j = q_j/(lambda_j − sigma)`. (Here "sigma is not an eigenvalue" is used.)

One full step by hand: `A = [[2, 1], [1, 2]]`, shift `sigma = 11/4`, start `x_0 = (1, 0)`.

1. Shifted matrix: `M = [[2 − 11/4, 1], [1, 2 − 11/4]] = [[−3/4, 1], [1, −3/4]]`.
2. The equation `M y = (1, 0)` is two equations: `−(3/4)y_1 + y_2 = 1` and `y_1 − (3/4)y_2 = 0`.
3. From the second: `y_1 = (3/4) y_2`.
4. Substitute into the first: `−(3/4)(3/4) y_2 + y_2 = 1`, that is `(1 − 9/16) y_2 = 1`, that is `(7/16) y_2 = 1`.
5. Solve: `y_2 = 16/7`.
6. Back-substitute: `y_1 = (3/4)(16/7) = 12/7`.
7. So `y = (12/7, 16/7)`, a multiple of `(3, 4)`. Normalised: `(3, 4)/5 = (0.6, 0.8)`.
8. Tangent to the line through `(1, 1)`: `|3 − 4|/|3 + 4| = 1/7`.

Check by a different route, in eigen-coordinates. Distances from `sigma = 11/4` to the eigenvalues: `|3 − 11/4| = 1/4` and `|1 − 11/4| = 7/4`. Ratio: `(1/4)/(7/4) = 1/7`. The start has tangent 1, so after one step the tangent is `1/7`. Agreed. Compare with plain power iteration from the same start: `1/3` after one step.

Also check the solve by multiplying back: `M y = (−(3/4)(12/7) + 16/7, 12/7 − (3/4)(16/7)) = (−9/7 + 16/7, 12/7 − 12/7) = (1, 0)`.

**In Python, line by line.** Plain Python, exact fractions. The 2 by 2 solve uses Cramer's rule: for `[[a, b], [c, d]] y = (p, r)`, the determinant is `ad − bc`, and `y = ((d p − b r)/det, (−c p + a r)/det)`.

**Why those solve formulas work.** Write the equations as `a y_1 + b y_2 = p` and `c y_1 + d y_2 = r`. Multiply the first by `d` and subtract `b` times the second: `(ad − bc)y_1 = dp − br`. Multiply the second by `a` and subtract `c` times the first: `(ad − bc)y_2 = ar − cp`. When `det = ad − bc` is nonzero, division gives both formulas. When it is zero, neither division is allowed.

<!-- run:076-14 -->
```python
from fractions import Fraction

A = [[Fraction(2), Fraction(1)],
     [Fraction(1), Fraction(2)]]
sigma = Fraction(11, 4)
M = [[A[0][0] - sigma, A[0][1]],
     [A[1][0], A[1][1] - sigma]]
print("M = A - sigma I:", [[str(v) for v in row] for row in M])


def solve2(M, x):
    """Solve the 2 by 2 system M y = x exactly by Cramer's rule."""
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    if det == 0:
        raise ZeroDivisionError("the shifted matrix is singular: no unique solution")
    return [(M[1][1] * x[0] - M[0][1] * x[1]) / det,
            (-M[1][0] * x[0] + M[0][0] * x[1]) / det]


x = [Fraction(1), Fraction(0)]
print(" k   solution y of M y = x        check M y              tangent of y")
for k in range(1, 4):
    y = solve2(M, x)
    check = [M[0][0] * y[0] + M[0][1] * y[1], M[1][0] * y[0] + M[1][1] * y[1]]
    tangent = abs(y[0] - y[1]) / abs(y[0] + y[1])
    print(f"{k:2d}   ({str(y[0]):>9}, {str(y[1]):>9})   ({str(check[0]):>7}, {str(check[1]):>7})   {tangent}")
    x = y                                  # exact arithmetic: keep the raw solution as the next right side

print("distance from sigma to 3:", abs(3 - sigma), " to 1:", abs(1 - sigma),
      " ratio:", abs(3 - sigma) / abs(1 - sigma))
```
<!-- out:076-14 -->
```text
M = A - sigma I: [['-3/4', '1'], ['1', '-3/4']]
 k   solution y of M y = x        check M y              tangent of y
 1   (     12/7,      16/7)   (      1,       0)   1/7
 2   (   400/49,    384/49)   (   12/7,    16/7)   1/49
 3   (10944/343, 11008/343)   ( 400/49,  384/49)   1/343
distance from sigma to 3: 1/4  to 1: 7/4  ratio: 1/7
```

Line by line:

- `sigma = Fraction(11, 4)` is the shift; `M` is built by subtracting it from the two diagonal entries.
- `solve2(M, x)` computes the determinant; if it is zero it raises `ZeroDivisionError` with a message, because a singular system has no unique solution; otherwise it returns the two entries of the solution.
- In the loop, `check` multiplies `M` by the solution; the printed check equals the right-hand side `x` of that step.
- `tangent = abs(y[0] - y[1]) / abs(y[0] + y[1])` is exact.
- `x = y` keeps the raw solution as the next right-hand side. With exact arithmetic no normalisation is needed.

Read the output: tangents `1/7`, `1/49`, `1/343`. The check column reproduces each right-hand side: `(1, 0)`, then `(12/7, 16/7)`, then `(400/49, 384/49)`.

Now with NumPy and floats, the way it is written in practice, followed by the original text's nonreal shift and by the failure when the shift is an eigenvalue.

<!-- run:076-15 -->
```python
import numpy as np

A = np.array([[2.0, 1.0],
              [1.0, 2.0]])
I = np.eye(2)
sigma = 2.75
x = np.array([1.0, 0.0])
print("real shift 2.75")
for k in range(1, 5):
    y = np.linalg.solve(A - sigma * I, x)        # solve (A - sigma I) y = x; no inverse is formed
    x = y / np.linalg.norm(y)
    tangent = abs(x[0] - x[1]) / abs(x[0] + x[1])
    print(f"  k={k}  x = ({x[0]:+.6f}, {x[1]:+.6f})  tangent {tangent:.6f}  (1/7)^k ≈ {(1 / 7) ** k:.6f}")

print("the lesson's nonreal shift: A = diag(1+i, 4-i), sigma = i, start (1, 1)")
D = np.array([[1 + 1j, 0], [0, 4 - 1j]])
y = np.linalg.solve(D - 1j * I, np.array([1.0, 1.0]))
print("  y =", y, " |y_2| =", round(abs(y[1]), 6), " 1/sqrt(20) ≈", round(1 / np.sqrt(20), 6))
print("  (4-2i) * y_2 =", (4 - 2j) * y[1])

print("a shift equal to an eigenvalue")
try:
    np.linalg.solve(A - 3.0 * I, np.array([1.0, 0.0]))
except np.linalg.LinAlgError as e:
    print(" ", type(e).__name__ + ":", e)
```
<!-- out:076-15 -->
```text
real shift 2.75
  k=1  x = (+0.600000, +0.800000)  tangent 0.142857  (1/7)^k ≈ 0.142857
  k=2  x = (+0.721387, +0.692532)  tangent 0.020408  (1/7)^k ≈ 0.020408
  k=3  x = (+0.705042, +0.709165)  tangent 0.002915  (1/7)^k ≈ 0.002915
  k=4  x = (+0.707401, +0.706812)  tangent 0.000416  (1/7)^k ≈ 0.000416
the lesson's nonreal shift: A = diag(1+i, 4-i), sigma = i, start (1, 1)
  y = [1. +0.j  0.2+0.1j]  |y_2| = 0.223607  1/sqrt(20) ≈ 0.223607
  (4-2i) * y_2 = (1+0j)
a shift equal to an eigenvalue
  LinAlgError: Singular matrix
```

Line by line:

- `I = np.eye(2)` is the 2 by 2 identity matrix.
- `np.linalg.solve(A - sigma * I, x)` solves the linear system. The NumPy documentation says it computes the solution of a full-rank square system and raises `LinAlgError` "if a is singular or not square" (source 7). No inverse matrix is formed.
- `x = y / np.linalg.norm(y)` normalises.
- `D = np.array([[1 + 1j, 0], [0, 4 - 1j]])` is the text's `diag(1+i, 4−i)`; NumPy makes it a complex array. `D - 1j * I` subtracts the shift `i`.
- `abs(y[1])` is the modulus of the second entry.
- The `try`/`except` block catches the error so that the program can print its type and message and exit normally.

Read the output. The tangents match `(1/7)^k` to six decimals, and the first iterate is `(0.6, 0.8)`, the hand result. The nonreal example returns `y = (1, 0.2+0.1j)`, which is the text's `(1, (2+i)/10)`, with `|y_2| = 1/sqrt(20) ≈ 0.223607`, and `(4−2i)·y_2 = 1`. The last line is the real error message for a shift equal to the eigenvalue 3: `LinAlgError: Singular matrix`.

**Common mistake.** Choosing the shift equal to the best current guess of the eigenvalue and expecting a faster answer. With `sigma = 3` exactly, `A − 3I = [[−1, 1], [1, −1]]` has determinant `1 − 1 = 0`, and the solve fails with the message above. The original text: "If a shift hits an eigenvalue, the invertible fixed-step premise is unavailable." Notice it from the error, or beforehand from a determinant near zero. The repair is a shift that is close to the target and not equal to it; the next section measures what "close" costs.

**Why a researcher cares.** Shift-and-invert is how a standard library reaches eigenvalues near a chosen number: SciPy's sparse symmetric eigenvalue routine documents its `sigma` argument as "Find eigenvalues near sigma using shift-invert mode", and says that this mode needs a solve with `A − sigma·M` (source 13). A network's Hessian–vector products can also drive an iterative shifted solve. SciPy documents this option for a general linear operator, which supplies products without storing the matrix (source 13). Such a solve may require many products and has its own tolerance. A cheaper operation per outer step is power iteration on `H − s I` (a shift **without** the inverse). Its eigenvalues are `lambda_j − s`. With `s = lambda_max`, the eigenvalue of largest size of `H − s I` is the one farthest below `lambda_max`, which is the most negative eigenvalue of `H`. Example by hand: eigenvalues `5, 2, −1`; shift by 5 to get `0, −3, −6`; the largest in size is −6, which is `−1 − 5`. Two runs of power iteration, with Hessian–vector products only, give both ends of the Hessian spectrum. The lesson's rule decides the speed in both runs: the ratio of the two largest sizes.

## Conditioning of the shifted solve: two different quantities

For normal M use its unitary coordinates. For any unit z,

`||Mz||²=Σ_j |lambda_j−sigma|² |(Q*z)_j|²`.

This is at most L² where L=max_j|lambda_j−sigma|, with equality at an
eigenvector attaining the maximum. Thus ||M||₂=L. Similarly the inverse
norm is 1/d where d=min_j|lambda_j−sigma|>0. Hence

`||(A−sigma I)^−1||₂=1/d`,
`kappa_2(A−sigma I)=L/d`.

The inverse norm measures absolute amplification of a right-hand-side change.
The condition number describes a relative sensitivity scale. For one nonzero
shifted scalar they are 1/|lambda−sigma| and one respectively. A very large
inverse magnitude need not imply a large relative condition number.

There is a precise **local limit**, rather than a blanket monotonic rule.
Let sigma→a simple target lambda_1, with other eigenvalues a positive distance
away. Eventually sigma is uniquely closest to lambda_1. The inverse-iteration
ratio tends to zero and the inverse norm tends to infinity. When n≥2 and another
distinct eigenvalue exists, L tends to a positive maximum distance, so kappa_2
also tends to infinity. In a scalar problem or A=lambda_1 I, kappa_2 stays one;
the statement about another distinct mode is essential.

Merely moving closer to the target need not improve the ratio or monotonically
worsen conditioning. For A=diag(0,10), target zero, compare:

| Shift | Target distance | Other distance | Ratio | Inverse norm | kappa_2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| −1 | 1 | 11 | 1/11 | 1 | 11 |
| 9/10 | 9/10 | 91/10 | 9/91 | 10/9 | 91/9 |

The second target distance is smaller, but 9/91>1/11, so its relative
amplification is slower. Its relative condition number is smaller and its
absolute inverse norm is larger. A tradeoff is meaningful only with its exact
quantity, comparison path and assumptions stated.

### Step by step: two different numbers that describe a shifted solve

**Say it aloud.** Read `||(A − sigma I)^−1||₂ = 1/d` as "the two-norm of the inverse of A minus sigma I equals one over d". By meaning: "the largest factor by which the solve can magnify a change in the right-hand side is one over the distance from the shift to the nearest eigenvalue." Read `kappa_2(A − sigma I) = L/d` as "kappa two of A minus sigma I equals L over d". By meaning: "the **condition number** of the shifted matrix is the largest distance from the shift to an eigenvalue divided by the smallest such distance." The condition number `kappa_2(M) = ||M||₂ ||M^−1||₂` measures how much a **relative** error can be magnified by solving with `M` ([lesson 029](../03_linear_algebra/029_pca_conditioning_and_numerical_rank.md)).

**How to think about it.**

1. *What kind of objects?* Two nonnegative numbers computed from a matrix and a shift. `1/d` answers an absolute question: "if the right-hand side changes by a vector of length `e`, by how much at most does the solution change?" Answer: `e/d`. `L/d` answers a relative question: "if the right-hand side changes by 1 percent, by what percent at most does the solution change?" Answer: `L/d` percent.
2. *Why are they different?* A 1 by 1 "matrix" `M = (0.001)` has `1/d = 1000` and `L/d = 1`. Dividing by 0.001 makes everything 1000 times larger, the solution and its error alike; relative accuracy is untouched.
3. *What happens as the shift approaches the target eigenvalue?* `d → 0`. The ratio `q_sigma → 0`: faster convergence. `1/d → ∞` and, if there is another eigenvalue, `L/d → ∞`: a worse-conditioned solve. That is the tradeoff of this section.
4. *What is it not saying?* It is not a monotonic rule. "Closer shift, faster convergence" is false in general, as the table shows. The ratio depends on the **second** closest eigenvalue too.

**By hand, every step.** The table of the original text, entry by entry. `A = diag(0, 10)`, target eigenvalue 0.

Shift `sigma = −1`:

1. Target distance: `|0 − (−1)| = 1`.
2. Other distance: `|10 − (−1)| = 11`.
3. Ratio: `1/11`.
4. `d` is the smaller distance, 1; inverse norm `1/d = 1`.
5. `L` is the larger distance, 11; `kappa_2 = L/d = 11`.

Shift `sigma = 9/10`:

1. Target distance: `|0 − 9/10| = 9/10`.
2. Other distance: `|10 − 9/10| = 91/10`.
3. Ratio: `(9/10)/(91/10) = 9/91`.
4. Inverse norm: `1/(9/10) = 10/9`.
5. `kappa_2 = (91/10)/(9/10) = 91/9`.

Compare the two ratios by cross-multiplying (both denominators are positive): `9/91 > 1/11` exactly when `9·11 > 91·1`, that is `99 > 91`. True. So the second shift is closer to the target (`9/10 < 1`) and converges **more slowly** (`9/91 ≈ 0.0989` against `1/11 ≈ 0.0909`). The reason: moving the shift from −1 to 0.9 moved it toward the other eigenvalue, 10, as well.

Why `||M||₂ = L`, slowed down, for a normal `M` with unit eigenvectors `q_j` and eigenvalues `mu_j = lambda_j − sigma`.

1. Write a unit vector as `z = Σ_j a_j q_j` with `Σ|a_j|² = 1`.
2. `M z = Σ_j mu_j a_j q_j`. Squared length: `Σ_j |mu_j|² |a_j|²`. (Pythagoras; perpendicular unit eigenvectors.)
3. This is a weighted mean of the numbers `|mu_j|²`, so it is at most the largest of them, `L²`, and it equals `L²` when all the weight is on the eigenvector that attains `L`.
4. So the largest possible length of `M z` over unit vectors `z`, which is the definition of `||M||₂`, is `L`.
5. The same argument for `M^−1`, whose eigenvalues are `1/mu_j`: the largest `|1/mu_j|` is `1/d`.
6. Multiply: `kappa_2 = L·(1/d) = L/d`.

**In Python, line by line.** The first half is plain Python with exact fractions; the second half is NumPy with floats.

<!-- run:076-16 -->
```python
from fractions import Fraction

import numpy as np

print("A = diag(0, 10), target eigenvalue 0")
print("shift    target dist   other dist   ratio    inverse norm   kappa_2")
for sigma in (Fraction(-1), Fraction(9, 10)):
    d_target = abs(0 - sigma)
    d_other = abs(10 - sigma)
    d, L = min(d_target, d_other), max(d_target, d_other)
    print(f"{str(sigma):>5}    {str(d_target):>11}   {str(d_other):>10}   {str(d_target / d_other):>5}    "
          f"{str(1 / d):>12}   {L / d}")
print("is 9/91 > 1/11 ?", Fraction(9, 91) > Fraction(1, 11), "  because 9 * 11 =", 9 * 11, "and 91 * 1 =", 91)

print()
print("A = [[2, 1], [1, 2]]: eigenvalues 3 and 1; the shift moves toward 3")
A = np.array([[2.0, 1.0], [1.0, 2.0]])
q1 = np.array([1.0, 1.0]) / np.sqrt(2.0)
x = np.array([1.0, 0.0])
print("shift            L/d by hand   np.linalg.cond   length of y   tangent of y to q1")
for gap in (1e-1, 1e-4, 1e-8, 1e-12):
    sigma = 3.0 - gap
    M = A - sigma * np.eye(2)
    d, L = abs(3.0 - sigma), abs(1.0 - sigma)
    y = np.linalg.solve(M, x)
    tangent = abs(y[0] - y[1]) / abs(y[0] + y[1])
    print(f"3 - {gap:.0e}     {L / d:11.3e}   {np.linalg.cond(M):14.3e}   {np.linalg.norm(y):11.3e}   {tangent:.1e}")
```
<!-- out:076-16 -->
```text
A = diag(0, 10), target eigenvalue 0
shift    target dist   other dist   ratio    inverse norm   kappa_2
   -1              1           11    1/11               1   11
 9/10           9/10        91/10    9/91            10/9   91/9
is 9/91 > 1/11 ? True   because 9 * 11 = 99 and 91 * 1 = 91

A = [[2, 1], [1, 2]]: eigenvalues 3 and 1; the shift moves toward 3
shift            L/d by hand   np.linalg.cond   length of y   tangent of y to q1
3 - 1e-01       1.900e+01        1.900e+01     7.081e+00   5.3e-02
3 - 1e-04       2.000e+04        2.000e+04     7.071e+03   5.0e-05
3 - 1e-08       2.000e+08        2.000e+08     7.071e+07   5.0e-09
3 - 1e-12       2.000e+12        2.000e+12     7.070e+11   5.0e-13
```

Line by line:

- The first loop computes the two distances for each shift; `d, L = min(...), max(...)` picks the smaller and the larger.
- `Fraction(9, 91) > Fraction(1, 11)` compares the two ratios exactly and prints `True`.
- In the second loop, `gap` is the distance from the shift to the eigenvalue 3: `1e-1` means 0.1.
- `np.linalg.cond(M)` is NumPy's condition number in the 2-norm, for comparison with `L/d` computed from the distances.
- `y = np.linalg.solve(M, x)` is one inverse-iteration solve. `np.linalg.norm(y)` is its length; `tangent` is the direction error of the solution.

Read the output. The first table matches the original text's table entry for entry. In the second table, `L/d` and `np.linalg.cond` agree: `1.9e+01`, `2.0e+04`, `2.0e+08`, `2.0e+12`. The length of the solution grows like `1/d`, to `7.07e+11`. The last column is the surprise: the direction error of that huge solution **shrinks**, to `5.0e-13`. A condition number of `2e12` means the solution's length may be wrong in many digits. It does not mean its direction is wrong. The reason is in the eigen-coordinates: the solution is `c_1/(3 − sigma)·q_1 + c_2/(1 − sigma)·q_2`. The first term is huge, and any error that the solve makes is magnified most along `q_1` as well, which is the direction that is wanted. The original text keeps this case inside careful limits ("the bound is conservative"); the run shows one instance and proves nothing in general.

**Common mistake.** Reading a large condition number as "this result is garbage" and moving the shift away from the eigenvalue to "fix" it. In the run above the best direction came from the worst-conditioned matrix. Notice the error by measuring what matters, the angle or the residual of the **normalised** vector, not the size of `y`. The opposite mistake is also real: assuming a closer shift is always faster; the exact comparison `9/91 > 1/11` printed above refutes it.

## Solve residuals and normalization: an exact conditional sensitivity bound

Fix an invertible stored shifted matrix M and nonzero x. Let the exact solution
be y=M^−1x. For a proposed y_hat define the **exact** solve residual
`s=M y_hat−x`. Then y_hat−y=M^−1s, and

`||y_hat−y||≤||M^−1|| ||s||`.

Since ||x||=||My||≤||M|| ||y||, division gives

`||y_hat−y||/||y||≤kappa_2(M) ||s||/||x||`.

If the right side is less than one, y_hat cannot be zero: otherwise its relative
error would be one. Let z=y/||y|| and z_hat=y_hat/||y_hat||. Decompose their
difference using the intermediate y_hat/||y|| and apply the reverse triangle
inequality to the two lengths. This yields

`||z_hat−z||≤2||y_hat−y||/||y||≤2 kappa_2(M) ||s||/||x||`.

This bound is conservative and conditional on an exact residual and exact
conditioning information. A displayed rounded residual is not that premise.
One must account separately for shift formation, matrix-vector evaluation,
normalization and stored-versus-intended inputs before turning it into a certified
bound. Small measured solve residual alone does not validate the exact cubic
iteration theorem. A fixed nonzero solve-error allowance can dominate a rapidly
shrinking ideal step.

The intended computed design uses the accepted real QR backend through paired
realification. Writing M=P+iQ and y=u+iv gives

`[[P,−Q],[Q,P]] [u;v]=[Re x;Im x]`.

Both halves are copied into ordinary owned real storage. Real and complex
Euclidean residual norms agree in exact arithmetic; their induced condition
numbers agree by the bijection of unit vectors. A single complex line becomes
a real two-dimensional plane, so this solve representation does not supply a
unique real power mode. The textbook helper computes bounded exact-family
values; project-derived numerical results remain unavailable in this lesson.
No complex arithmetic error constants are inferred from the real backend, and
its diagonal rank heuristic is not an exact rank certificate.

### Step by step: from a solve residual to an error bound

**Say it aloud.** Read `s = M y_hat − x` as "s equals M times y hat, minus x". By meaning: "put the proposed solution into the equation and see how far the left side is from the right side." `y_hat` ("y hat") is a **proposed** solution; `y` is the exact one. Read `||y_hat − y||/||y|| ≤ kappa_2(M) ||s||/||x||` as "the norm of y hat minus y, over the norm of y, is at most kappa two of M times the norm of s over the norm of x". By meaning: "the relative error of the proposed solution is at most the condition number times the relative size of the solve residual."

Keep two residuals apart, as the original text insists. The **solve residual** `s = M y_hat − x` belongs to a linear equation. The **eigenpair residual** `r = A x − rho x` belongs to an eigenvalue problem. They are different vectors measuring different things.

**How to think about it.**

1. *What is known and what is unknown?* The residual `s` can be computed: it needs only `M`, `y_hat` and `x`. The error `y_hat − y` cannot be computed directly, because `y` is unknown. The inequality turns the computable quantity into a bound on the unknown one.
2. *What is the price?* The factor `kappa_2(M)`. A small residual with a large condition number proves little.
3. *Where is each hypothesis used?* `M` invertible: so that `y` exists and `M^−1 s` makes sense. `x ≠ 0`: so that `||x||` can be divided by, and `y ≠ 0`.
4. *What is it not saying?* It is a statement about exact quantities. A residual computed in floats is itself rounded. The original text: "A displayed rounded residual is not that premise."

**By hand, every step.** The derivation, slowed down.

1. `M y = x` (the exact solution) and `M y_hat = x + s` (definition of `s`, rearranged).
2. Subtract: `M (y_hat − y) = s`. (Linearity.)
3. Apply `M^−1`: `y_hat − y = M^−1 s`.
4. Take norms: `||y_hat − y|| ≤ ||M^−1|| ||s||`. (Definition of the induced matrix norm: `||B v|| ≤ ||B|| ||v||`.)
5. Separately: `||x|| = ||M y|| ≤ ||M|| ||y||`, so `1/||y|| ≤ ||M||/||x||`. (Same definition; then divide by the positive numbers `||y||` and `||x||`.)
6. Multiply the inequalities of steps 4 and 5: `||y_hat − y||/||y|| ≤ ||M|| ||M^−1|| ||s||/||x|| = kappa_2(M) ||s||/||x||`.

With numbers. `M = [[−3/4, 1], [1, −3/4]]` (the shifted matrix of the last section), `x = (1, 0)`, exact solution `y = (12/7, 16/7)`. Propose the rounded solution `y_hat = (1.7, 2.3)`.

1. `M y_hat`: first entry `−(3/4)(17/10) + 23/10 = −51/40 + 92/40 = 41/40`. Second entry `17/10 − (3/4)(23/10) = 68/40 − 69/40 = −1/40`.
2. Solve residual: `s = (41/40 − 1, −1/40 − 0) = (1/40, −1/40)`.
3. Error: `y_hat − y = (17/10 − 12/7, 23/10 − 16/7) = (119/70 − 120/70, 161/70 − 160/70) = (−1/70, 1/70)`.
4. Check step 2 of the derivation: `M (−1/70, 1/70) = (3/280 + 4/280, −4/280 − 3/280) = (7/280, −7/280) = (1/40, −1/40) = s`. Agreed.
5. Condition number: the distances from `11/4` to the eigenvalues are `1/4` and `7/4`, so `kappa_2 = 7`.
6. The bound says: relative error `≤ 7 · ||s||/||x||`. The snippet evaluates both sides.

The normalised bound has a factor 2. Slowed down: with `z = y/||y||` and `z_hat = y_hat/||y_hat||`,

1. `z_hat − z = (y_hat/||y_hat|| − y_hat/||y||) + (y_hat/||y|| − y/||y||)`. (Add and subtract the intermediate vector `y_hat/||y||`.)
2. The second bracket has length `||y_hat − y||/||y||`.
3. The first bracket is `y_hat` times the number `(1/||y_hat|| − 1/||y||)`; its length is `| ||y|| − ||y_hat|| |/||y||`.
4. Reverse triangle inequality: `| ||y|| − ||y_hat|| | ≤ ||y − y_hat||`. So the first bracket also has length at most `||y_hat − y||/||y||`.
5. Triangle inequality: `||z_hat − z|| ≤ 2 ||y_hat − y||/||y||`.

The realification paragraph, in the smallest case. One complex equation `(3 + 4i)(u + iv) = 1` is two real equations. Multiply out: `(3u − 4v) + i(4u + 3v) = 1 + 0i`. Real parts: `3u − 4v = 1`. Imaginary parts: `4u + 3v = 0`. In matrix form, `[[3, −4], [4, 3]] [u; v] = [1; 0]`, which is the text's `[[P, −Q], [Q, P]]` with `P = 3`, `Q = 4`. Solve: from the second, `v = −4u/3`; into the first, `3u + 16u/3 = 1`, so `u = 3/25` and `v = −4/25`. Check: `1/(3 + 4i) = (3 − 4i)/25`. Agreed.

**In Python, line by line.** Plain Python: exact fractions for the vectors, `math.sqrt` for the norms.

<!-- run:076-17 -->
```python
from fractions import Fraction
import math

M = [[Fraction(-3, 4), Fraction(1)],
     [Fraction(1), Fraction(-3, 4)]]          # A - (11/4) I for A = [[2, 1], [1, 2]]
x = [Fraction(1), Fraction(0)]
y = [Fraction(12, 7), Fraction(16, 7)]        # the exact solution of M y = x
y_hat = [Fraction(17, 10), Fraction(23, 10)]  # a proposed solution, rounded to one decimal


def matvec(M, v):
    return [M[0][0] * v[0] + M[0][1] * v[1], M[1][0] * v[0] + M[1][1] * v[1]]


def norm(v):
    return math.sqrt(float(v[0] * v[0] + v[1] * v[1]))


s = [a - b for a, b in zip(matvec(M, y_hat), x)]          # solve residual s = M y_hat - x
error = [a - b for a, b in zip(y_hat, y)]
kappa = Fraction(7, 4) / Fraction(1, 4)                   # L / d with distances 7/4 and 1/4
print("solve residual s:", [str(v) for v in s])
print("error y_hat - y :", [str(v) for v in error])
print("M times the error:", [str(v) for v in matvec(M, error)], "(equals s)")
left = norm(error) / norm(y)
right = float(kappa) * norm(s) / norm(x)
print(f"relative error {left:.6f}  <=  kappa * |s|/|x| ≈ {float(kappa)} * {norm(s) / norm(x):.6f} ≈ {right:.6f}")
z = [v / norm(y) for v in map(float, y)]
z_hat = [v / norm(y_hat) for v in map(float, y_hat)]
gap = math.hypot(z_hat[0] - z[0], z_hat[1] - z[1])
print(f"normalised difference {gap:.6f}  <=  2 * relative error ≈ {2 * left:.6f}  <=  {2 * right:.6f}")
```
<!-- out:076-17 -->
```text
solve residual s: ['1/40', '-1/40']
error y_hat - y : ['-1/70', '1/70']
M times the error: ['1/40', '-1/40'] (equals s)
relative error 0.007071  <=  kappa * |s|/|x| ≈ 7.0 * 0.035355 ≈ 0.247487
normalised difference 0.006993  <=  2 * relative error ≈ 0.014142  <=  0.494975
```

Line by line:

- `M`, `x`, `y` and `y_hat` are the four objects of the hand calculation.
- `s = [a - b for a, b in zip(matvec(M, y_hat), x)]` subtracts entry by entry: `M y_hat − x`.
- `error` is `y_hat − y`. The third print multiplies `M` by the error and shows it equals `s`.
- `kappa = Fraction(7, 4) / Fraction(1, 4)` is 7.
- `left` is the true relative error; `right` is the bound.
- `z` and `z_hat` are the two normalised vectors as floats; `gap` is the distance between them.

Read the output. The relative error is `0.007071`; the bound is `0.247487`. The bound holds, and it is 35 times larger than the truth. The normalised difference `0.006993` is below twice the relative error, `0.014142`, which is below `0.494975`. "Conservative" in the original text means this: the bound is safe, and often far from tight.

**Common mistake.** Renaming a small solve residual as a small eigenpair residual. Take the near-singular solve of the last section: its solve residual can be at rounding level while the eigenpair residual of the vector that went **in**, `(1, 0)`, has length 1 (`A x − 2x = (0, 1)`). They concern different equations. Notice it by asking, for any number called "residual": which equation, which vector, which shift? The repair is to compute and label both.

## Rayleigh quotient iteration: define the changing equation

For Hermitian A and a unit iterate x_k, compute the exact real shift
`rho_k=x_k*Ax_k`. First consider the exact residual r_k=Ax_k−rho_k x_k.
If r_k=0, this is an eigenpair and there is no need to solve a singular shifted
system. Otherwise request

`(A−rho_k I)y_(k+1)=x_k`, then normalize y_(k+1).

This is **Rayleigh quotient iteration**, abbreviated RQI. Its shift changes
with the current vector. If A−rho_k I is singular and r_k≠0, the inverse step
is unavailable. Replacing it with a pseudoinverse or an arbitrary singular solve
changes the algorithm and the proof. The local theorem below retains this
failure explicitly.

### Prove a local cubic line bound with an explicit neighborhood

Assume n≥2, A Hermitian, and lambda_1 a simple target. Put

`g=min_(j≥2)|lambda_j−lambda_1|>0`,
`D=max_(j≥2)|lambda_j−lambda_1|≥g`,
`C=2D/g`, `R=min(1/2,sqrt(g/(4D)))>0`.

Let unit x have target coefficient c_1≠0, with `t=tan(theta)≤R`. Its Rayleigh
error delta=rho−lambda_1 satisfies

`|delta|≤D sin²(theta)=D t²/(1+t²)≤D t²≤g/4`.

For every other eigenvalue, the reverse triangle inequality gives

`|lambda_j−rho|≥|lambda_j−lambda_1|−|delta|≥3g/4≥g/2`.

Therefore no other eigenvalue can cause a singular shift in this neighborhood.
The target shift can still be singular when delta=0. Assume this step is
nonsingular. In eigenbasis the unnormalized solve has coordinates
`c_j/(lambda_j−rho)`. Dividing the outside-coordinate norm by the target
coordinate modulus gives

`t_new≤(|lambda_1−rho|/min_(j≥2)|lambda_j−rho|) t`
`≤(2D/g) sin²(theta) t≤C t³`.

Finally C R²≤1/2, so t_new≤t/2≤R. The same neighborhood is preserved, rather
than merely assumed at the next step. If every subsequent non-eigenpair step
is nonsingular, induction gives t_k≤t_0/2^k and at every such step
`t_(k+1)≤C t_k³`. Thus the line converges locally with a cubic error inequality.
The corresponding projector error also tends to zero. A changing global phase
does not invalidate the line result. This proof supplies neither global convergence
from arbitrary starts nor a finite-precision success guarantee.

If the simple target is the least or greatest eigenvalue, all nonzero terms in
delta have the same sign. For t>0, delta≠0. Together with the other-distance
bound, this ensures nonsingular exact steps throughout this neighborhood until
an exact eigenpair is reached. For an interior eigenvalue, signs can cancel;
the nonsingular-step premise cannot be removed.

### Worked two-mode cubic step

For A=diag(1,3) and raw x=(3,1), the unit vector is x/sqrt(10), t=1/3,
rho=(9+3)/10=6/5 and residual norm 3/5. Using the raw right-hand side changes
only an overall positive scale of the solution, so its normalized direction is
the same. The shifted equation has diagonal (−1/5,9/5); its hand solution is
raw y=(−15,5/9), since multiplication returns (3,1). Normalize to

`x_new=(−27,1)/sqrt(730)`.

Its line tangent is 1/27=(1/3)³. Its Rayleigh value is
`(729+3)/730=366/365=1+1/365`. The first coordinate sign changed; its line
did not jump to a different target. In a two-mode Hermitian problem, with target
lambda_1 and other lambda_2, the exact weighted shift gives

`|lambda_1−rho|/|lambda_2−rho|=tan²(theta)`

for 0<theta<pi/2. Hence t_new=t³ exactly whenever the solve exists. Here g=D=2,
C=2 and R=1/2, so the proved neighborhood contains t=1/3. Its general bound
is looser than this exact two-mode identity. Subsequent exact tangents are
`(1/3)^(3^k)`; this is an exact diagonal-coordinate calculation, not a rounded
solver experiment.

### An arbitrarily close start with a singular interior shift

Let A=diag(−1,0,1), target lambda_1=0 with eigenvector e_2. For any real a≠0 take
raw x=(a,1,a) and normalize by sqrt(1+2a²). The two outer weighted eigenvalues
cancel, so rho=0. Yet

`r=(−a,0,a)/sqrt(1+2a²)≠0`,
`tan(theta)=sqrt(2)|a|`.

Choose |a| as small as desired, even inside the proved radius. The shifted
matrix A−rho I is singular. Its middle equation would read 0 times y_2 equal
the nonzero middle coordinate of x, so no solution exists. Exact residual
acceptance is unavailable because the residual is nonzero. Local closeness and
an exactly correct Rayleigh value do not remove the inverse-step failure.
For a=0 the residual is zero and the exact eigenpair is accepted before a solve.

In dimension one, or for A=lambda I, every normalized vector already has the
exact Rayleigh pair and residual zero. The first exact branch stops without
forming a singular system. There is no positive gap for the cubic theorem:
the other-mode set is empty for n=1, and the differences are zero for a larger
scalar matrix. A zero start is invalid even for a scalar matrix.

### Step by step: Rayleigh quotient iteration, one step by hand and three methods on one plot

#### Idea 1: use the current Rayleigh quotient as the shift, and change it every step

**Say it aloud.** Read `rho_k = x_k* A x_k` as "rho sub k equals x k star, A, x k". By meaning: "the Rayleigh quotient of the current unit vector." Read `(A − rho_k I) y_(k+1) = x_k` as "A minus rho k times the identity, times y k plus one, equals x k". By meaning: "one inverse-iteration step whose shift is the current eigenvalue estimate." The abbreviation RQI is said letter by letter: "R Q I".

**How to think about it.**

1. *What is new compared with the last section?* The shift is no longer chosen once. It is recomputed from the vector at every step. A better vector gives a better shift; a better shift gives a much better vector.
2. *What is the order of operations in one step?* (a) Compute `rho`. (b) Compute the eigenpair residual `r = A x − rho x`. (c) If `r` is zero, stop: the pair is exact, and the next solve would be singular. (d) Otherwise solve `(A − rho I) y = x`. (e) Normalise `y`.
3. *What would break it?* A singular matrix `A − rho I` with a nonzero residual. Then step (d) has no unique solution: it can be inconsistent or have infinitely many solutions. For `diag(−1, 0, 1)` and `x = (1, 0, 1)/sqrt(2)`, the quotient is zero and the eigenpair residual has norm one, yet every `y = (−1/sqrt(2), b, 1/sqrt(2))` solves `A y = x`. For the `(a, 1, a)` example below, the nonzero middle right-hand side instead makes the system inconsistent. The original text calls this "a refused step".
4. *Which eigenvalue does it find?* The one near the start. Not the largest. RQI is a local method: it sharpens a guess.
5. *What does a step cost?* A solve with a shifted matrix. A fixed shift permits reuse of one factorisation. Whenever RQI changes the shift, the old factors no longer factor the new matrix.

**By hand, every step: what is reused.** For a nonsingular square matrix `M = A − sigma I`, a QR factorisation writes `M = QR`, with `Q*Q = I` and `R` upper triangular (zero entries below its diagonal).

1. Substitute into the solve: `QRy = x`.
2. Multiply by `Q*`: `Q*QRy = Q*x`.
3. Use `Q*Q = I`: `Ry = Q*x`. Read it as “R times y equals Q star times x”: transform the right-hand side, then solve a triangular system from its last row upward.
4. For the running shift `sigma = 11/4`, take `Q = [[−3, 4], [4, 3]]/5` and `R = [[5/4, −6/5], [0, 7/20]]`. Multiplication checks `QR = [[−3/4, 1], [1, −3/4]] = M` and `Q*Q = I`.
5. For `x = (1, 0)`, the transformed right-hand side is `Q*x = (−3/5, 4/5)`. The last row gives `(7/20)y_2 = 4/5`, so `y_2 = 16/7`.
6. The first row gives `(5/4)y_1 − (6/5)(16/7) = −3/5`. Add `96/35` to both sides: `(5/4)y_1 = 15/7`. Multiply by `4/5`: `y_1 = 12/7`. This agrees with the earlier elimination solve.
7. At the next fixed-shift step, only `x` changes; the same `Q` and `R` still satisfy `M = QR`. If the shift changes, `A − sigma I` changes, so these factors cannot be reused unchanged for that new matrix.

**By hand, every step.** `A = [[2, 1], [1, 2]]`, raw start `x = (3, 1)`. (A raw right-hand side changes the solution only by a positive scale, as the original text notes, so the unit vector is not needed for the direction.)

1. Tangent of the start to the line through `(1, 1)`: `|3 − 1|/|3 + 1| = 2/4 = 1/2`.
2. `A x = (2·3 + 1·1, 1·3 + 2·1) = (7, 5)`.
3. `x·(A x) = 3·7 + 1·5 = 26`. `x·x = 9 + 1 = 10`. Shift: `rho = 26/10 = 13/5`.
4. Residual of the raw vector: `A x − rho x = (7 − 39/5, 5 − 13/5) = (−4/5, 12/5)`. Not zero, so a solve is requested.
5. Shifted matrix: `A − (13/5) I = [[2 − 13/5, 1], [1, 2 − 13/5]] = [[−3/5, 1], [1, −3/5]]`.
6. The system: `−(3/5) y_1 + y_2 = 3` and `y_1 − (3/5) y_2 = 1`.
7. From the second: `y_1 = 1 + (3/5) y_2`.
8. Substitute in the first: `−3/5 − (9/25) y_2 + y_2 = 3`, so `(16/25) y_2 = 18/5`.
9. Solve: `y_2 = (18/5)(25/16) = 450/80 = 45/8`.
10. Back-substitute: `y_1 = 1 + (3/5)(45/8) = 1 + 27/8 = 35/8`.
11. `y = (35/8, 45/8)`, a multiple of `(7, 9)`. New tangent: `|7 − 9|/|7 + 9| = 2/16 = 1/8`.
12. `1/8 = (1/2)³`. The tangent was cubed in one step.

Check by a different route, the two-mode identity of the original text: `|lambda_1 − rho|/|lambda_2 − rho| = tan²(theta)`. Here `|3 − 13/5|/|1 − 13/5| = (2/5)/(8/5) = 1/4 = (1/2)²`. The new tangent is that ratio times the old tangent: `(1/4)(1/2) = 1/8`. Agreed. Check the solve: `−(3/5)(35/8) + 45/8 = −21/8 + 45/8 = 24/8 = 3` and `35/8 − (3/5)(45/8) = 35/8 − 27/8 = 1`. Agreed.

Where the cube comes from, in words: the shift's error is the **square** of the vector's error (the Rayleigh section). Inverse iteration multiplies the vector's error by a ratio proportional to the shift's error. Square times one more factor is a cube.

**In Python, line by line.** Plain Python, exact fractions, so that the error can be followed far below the precision of floats.

<!-- run:076-18 -->
```python
from fractions import Fraction
import math

A = [[Fraction(2), Fraction(1)],
     [Fraction(1), Fraction(2)]]


def matvec(M, x):
    return [M[0][0] * x[0] + M[0][1] * x[1],
            M[1][0] * x[0] + M[1][1] * x[1]]


def dot(x, y):
    return x[0] * y[0] + x[1] * y[1]


def solve2(M, x):
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    if det == 0:
        raise ZeroDivisionError("singular shifted matrix")
    return [(M[1][1] * x[0] - M[0][1] * x[1]) / det,
            (-M[1][0] * x[0] + M[0][0] * x[1]) / det]


x = [Fraction(3), Fraction(1)]
for k in range(5):
    rho = dot(x, matvec(A, x)) / dot(x, x)                 # the Rayleigh quotient: the new shift
    tangent = abs(x[0] - x[1]) / abs(x[0] + x[1])
    print(f"k={k}  direction ({x[0]}, {x[1]})")
    print(f"     shift rho = {rho} ≈ {float(rho):.15f}   3 - rho ≈ {float(3 - rho):.3e}")
    print(f"     tangent = {tangent} ≈ {float(tangent):.3e}")
    if k == 4:
        break
    M = [[A[0][0] - rho, A[0][1]], [A[1][0], A[1][1] - rho]]
    y = solve2(M, x)                                       # solve (A - rho I) y = x exactly
    scale = math.lcm(y[0].denominator, y[1].denominator)   # clear the denominators:
    whole = [int(y[0] * scale), int(y[1] * scale)]         # same line, whole-number entries
    common = math.gcd(whole[0], whole[1])
    x = [Fraction(abs(whole[0]) // common), Fraction(abs(whole[1]) // common)]
```
<!-- out:076-18 -->
```text
k=0  direction (3, 1)
     shift rho = 13/5 ≈ 2.600000000000000   3 - rho ≈ 4.000e-01
     tangent = 1/2 ≈ 5.000e-01
k=1  direction (7, 9)
     shift rho = 193/65 ≈ 2.969230769230769   3 - rho ≈ 3.077e-02
     tangent = 1/8 ≈ 1.250e-01
k=2  direction (513, 511)
     shift rho = 786433/262145 ≈ 2.999992370634573   3 - rho ≈ 7.629e-06
     tangent = 1/512 ≈ 1.953e-03
k=3  direction (134217727, 134217729)
     shift rho = 54043195528445953/18014398509481985 ≈ 3.000000000000000   3 - rho ≈ 1.110e-16
     tangent = 1/134217728 ≈ 7.451e-09
k=4  direction (2417851639229258349412353, 2417851639229258349412351)
     shift rho = 17538019647970835018444217992595396235871190515713/5846006549323611672814739330865132078623730171905 ≈ 3.000000000000000   3 - rho ≈ 3.421e-49
     tangent = 1/2417851639229258349412352 ≈ 4.136e-25
```

Line by line:

- `x = [Fraction(3), Fraction(1)]` is the raw start.
- `rho = dot(x, matvec(A, x)) / dot(x, x)` is the Rayleigh quotient, an exact fraction.
- The three prints show the direction, the shift as a fraction and as a decimal with 15 places, the error `3 − rho` in scientific notation, and the tangent.
- `if k == 4: break` leaves the loop after printing the fifth state.
- `M` is the shifted matrix; `solve2` is Cramer's rule, as before.
- `scale = math.lcm(y[0].denominator, y[1].denominator)` is the least common multiple of the two denominators. Multiplying by it turns the solution into whole numbers on the same line. `math.gcd` then removes any common factor, and `abs` chooses the sign that makes both entries positive. This is exact rescaling for display; it replaces normalisation.

Read the output. Tangents: `1/2`, `1/8`, `1/512`, `1/134217728`, `1/2417851639229258349412352`. Each is the cube of the one before: `8 = 2³`, `512 = 8³`, `134217728 = 512³`. In decimals: `5e-1, 1.25e-1, 1.95e-3, 7.45e-9, 4.14e-25`. The number of correct digits roughly triples at each step. The eigenvalue error `3 − rho` goes `4e-1, 3.1e-2, 7.6e-6, 1.1e-16, 3.4e-49`. After three steps the shift is correct to the last digit a 64-bit float can hold.

#### Idea 2: the local cubic bound, read slowly

**Say it aloud.** Read `g = min_(j≥2) |lambda_j − lambda_1|` as "g equals the smallest distance from lambda one to another eigenvalue": the **gap**. Read `D = max_(j≥2) |lambda_j − lambda_1|` as "D equals the largest such distance". Read `t_new ≤ C t³` with `C = 2D/g` as "the new tangent is at most C times the old tangent cubed". Read `t ≤ R` with `R = min(1/2, sqrt(g/(4D)))` as "provided the old tangent is at most the radius R". By meaning: "inside a stated neighbourhood of the target line, one exact step with a nonsingular shifted matrix cubes the error, up to a constant."

**How to think about it.** This is a **local** and **conditional** statement. Local: it speaks only about starts with `t ≤ R`. Conditional: it assumes the step can be taken (the shifted matrix is nonsingular). List what it does not promise: convergence from a far start; that every step exists; anything about rounded solves.

**By hand, every step.** The proof in the original text, one move at a time, with the running numbers beside each move (`lambda_1 = 3`, other eigenvalue 1, so `g = D = 2`, `C = 2`, `R = min(1/2, sqrt(2/8)) = 1/2`; start `t = 1/2`).

1. Shift error: `|delta| = |rho − lambda_1| ≤ D sin²(theta)`. (The Rayleigh bound.) Numbers: `sin² = t²/(1 + t²) = (1/4)/(5/4) = 1/5`; bound `2/5`; true `|13/5 − 3| = 2/5`.
2. `sin² = t²/(1 + t²) ≤ t²`. So `|delta| ≤ D t²`. Numbers: `2·(1/4) = 1/2 ≥ 2/5`.
3. Because `t ≤ R ≤ sqrt(g/(4D))`: `D t² ≤ D·g/(4D) = g/4`. So `|delta| ≤ g/4`. (This is where the radius is used.) Numbers: `g/4 = 1/2`.
4. Every other eigenvalue stays far from the shift: `|lambda_j − rho| ≥ |lambda_j − lambda_1| − |lambda_1 − rho| ≥ g − g/4 = 3g/4 ≥ g/2`. (Reverse triangle inequality; the gap hypothesis `g > 0` is used.) Numbers: `|1 − 13/5| = 8/5 ≥ 1`.
5. Assume the step is nonsingular. In the eigenbasis, solving `(A − rho I) y = x` divides each coordinate `c_j` by `lambda_j − rho`. (Each eigen-coordinate is solved separately.)
6. New tangent: unwanted size over wanted size, `t_new = sqrt(Σ_(j≥2) |c_j|²/|lambda_j − rho|²) / (|c_1|/|lambda_1 − rho|)`.
7. Bound every `1/|lambda_j − rho|` in the numerator by the largest, `1/min_(j≥2)|lambda_j − rho|`: `t_new ≤ (|lambda_1 − rho|/min_(j≥2)|lambda_j − rho|)·t`.
8. Use step 1 for the numerator and step 4 for the denominator: `t_new ≤ (D sin²(theta)/(g/2))·t = (2D/g) sin²(theta)·t ≤ C t³`. Numbers: `2·(1/8) = 1/4`; the true new tangent is `1/8 ≤ 1/4`.
9. Stay inside: `C R² = (2D/g)·R² ≤ (2D/g)·g/(4D) = 1/2`, so `t_new ≤ C t²·t ≤ t/2 ≤ R`. The next step starts inside the same neighbourhood.

Where each hypothesis was used: Hermitian (real eigenvalues, perpendicular eigenvectors, the Rayleigh bound) in steps 1 and 5; simple target and `g > 0` in step 4; `t ≤ R` in steps 3 and 9; nonsingular step in step 5; `c_1 ≠ 0` in step 6.

#### Idea 3: three ways the step can fail

**How to think about it.** Ask of each failure: which hypothesis of the theorem is missing?

- *An interior target with cancelling weights.* `A = diag(−1, 0, 1)`, `x` proportional to `(a, 1, a)`. The Rayleigh quotient is exactly the middle eigenvalue 0 while the residual is not zero. The shifted matrix is singular. Missing hypothesis: "the step is nonsingular". The start can be as close to the target as desired.
- *A far start.* `A = [[2, 1], [1, 2]]`, `x = (1, 0)`: tangent 1, outside the radius `R = 1/2`. Missing hypothesis: `t ≤ R`. By hand: `rho = 2`; `A − 2I = [[0, 1], [1, 0]]`, which swaps the two entries; solving `[[0, 1], [1, 0]] y = (1, 0)` gives `y = (0, 1)`. Again `rho = 2`, and the next solve gives `(1, 0)`. The iteration cycles for ever between two vectors that are both at 45 degrees from both eigenvectors. In the two-mode identity, `t_new = t³`, and `t = 1` is a fixed point: `1³ = 1`.
- *The exact answer.* If `x` is already an eigenvector, `A − rho I` is singular. This is not a failure of the method if the residual is tested first: residual zero, stop.

**In Python, line by line.** Part 1 and Part 3 are exact (plain Python, fractions). Part 2 is NumPy with floats, with the residual test before the solve.

<!-- run:076-19 -->
```python
from fractions import Fraction

import numpy as np

# Part 1: exact arithmetic. A = diag(-1, 0, 1), x = (a, 1, a) with a small.
a = Fraction(1, 1000)
x = [a, Fraction(1), a]
diagonal = [Fraction(-1), Fraction(0), Fraction(1)]
n2 = sum(v * v for v in x)
rho = sum(d * v * v for d, v in zip(diagonal, x)) / n2
residual = [d * v - rho * v for d, v in zip(diagonal, x)]
print("Rayleigh quotient:", rho)
print("residual of the raw vector:", [str(v) for v in residual], " (not zero)")
print("tangent to e2: sqrt(2) * a =", round(2 ** 0.5 * float(a), 6))
print("shifted diagonal:", [str(d - rho) for d in diagonal])
try:
    y = [v / (d - rho) for d, v in zip(diagonal, x)]       # a diagonal solve: divide entry by entry
except ZeroDivisionError as e:
    print("exact solve fails:", type(e).__name__ + ":", e)

# Part 2: floats, with the residual test before the solve.
A = np.array([[2.0, 1.0], [1.0, 2.0]])
x = np.array([3.0, 1.0]) / np.sqrt(10.0)
for k in range(6):
    rho = x @ A @ x
    r = A @ x - rho * x
    print(f"k={k}  rho = {rho:.16f}  residual norm = {np.linalg.norm(r):.1e}")
    if np.linalg.norm(r) <= 1e-14:
        print("     residual gate met: stop before solving with a nearly singular matrix")
        break
    try:
        y = np.linalg.solve(A - rho * np.eye(2), x)
    except np.linalg.LinAlgError as e:
        print("    ", type(e).__name__ + ":", e)
        break
    x = y / np.linalg.norm(y)

# Part 3: exact Rayleigh quotient iteration from the start (1, 0), which is far from both eigenvectors.
x = [Fraction(1), Fraction(0)]
for k in range(4):
    rho = (x[0] * (2 * x[0] + x[1]) + x[1] * (x[0] + 2 * x[1])) / (x[0] * x[0] + x[1] * x[1])
    a, b = 2 - rho, Fraction(1)                # the shifted matrix is [[a, b], [b, a]]
    det = a * a - b * b
    y = [(a * x[0] - b * x[1]) / det, (-b * x[0] + a * x[1]) / det]
    print(f"far start, k={k}: x = ({x[0]}, {x[1]})  rho = {rho}  next direction = ({y[0]}, {y[1]})")
    x = y
```
<!-- out:076-19 -->
```text
Rayleigh quotient: 0
residual of the raw vector: ['-1/1000', '0', '1/1000']  (not zero)
tangent to e2: sqrt(2) * a = 0.001414
shifted diagonal: ['-1', '0', '1']
exact solve fails: ZeroDivisionError: Fraction(1, 0)
k=0  rho = 2.6000000000000001  residual norm = 8.0e-01
k=1  rho = 2.9692307692307693  residual norm = 2.5e-01
k=2  rho = 2.9999923706345726  residual norm = 3.9e-03
k=3  rho = 3.0000000000000004  residual norm = 1.5e-08
k=4  rho = 3.0000000000000004  residual norm = 0.0e+00
     residual gate met: stop before solving with a nearly singular matrix
far start, k=0: x = (1, 0)  rho = 2  next direction = (0, 1)
far start, k=1: x = (0, 1)  rho = 2  next direction = (1, 0)
far start, k=2: x = (1, 0)  rho = 2  next direction = (0, 1)
far start, k=3: x = (0, 1)  rho = 2  next direction = (1, 0)
```

Line by line:

- Part 1: `a = Fraction(1, 1000)`; `x = [a, 1, a]`. `diagonal` holds the eigenvalues of the diagonal matrix. `rho` is the weighted mean; `residual` is `A x − rho x` entry by entry.
- `y = [v / (d - rho) for d, v in zip(diagonal, x)]` solves the diagonal system by dividing each entry of `x` by the matching shifted diagonal entry. The middle one is zero, and dividing a `Fraction` by zero raises `ZeroDivisionError`. The `try`/`except` prints the type and the message.
- Part 2: `x` is `(3, 1)/sqrt(10)` in floats. Each pass prints `rho` with 16 decimals and the residual norm. `if np.linalg.norm(r) <= 1e-14:` is the residual gate; `break` leaves the loop before a solve.
- The inner `try`/`except` would catch a `LinAlgError` if the shifted matrix were exactly singular in floats.
- Part 3: exact RQI from `(1, 0)`. `a, b = 2 - rho, Fraction(1)` are the diagonal and off-diagonal entries of the shifted matrix.

Read the output. Part 1: `rho = 0`, the residual is `(−1/1000, 0, 1/1000)`, the tangent to the target is `0.001414`, and the exact solve fails with `ZeroDivisionError`. Part 2: the residual norm goes `8.0e-01, 2.5e-01, 3.9e-03, 1.5e-08, 0.0e+00`, and the gate stops the loop at `k = 4`. Note `rho = 3.0000000000000004` at `k = 3`: the solve at that step used a matrix whose eigenvalue of smallest modulus is `−4.440892098500626e−16` (the other is `−2.0000000000000004`), and it still returned a vector with residual zero. That is the effect measured in the conditioning section. Part 3: the far start alternates `(1, 0)`, `(0, 1)`, `(1, 0)`, `(0, 1)` with `rho = 2` every time.

**On another machine.** Three lines of Part 2 belong to the machine that printed this output: an x86_64 processor (the 64-bit Intel and AMD family), on 2026-12-08. On the same day an aarch64 machine (the 64-bit ARM family, which includes Apple's M-series processors) ran the same program with the same NumPy version. The record is spark_head_prereq_23_snippets_after_a71ed439.txt (local/historical artifact omitted). Where the output above has the three lines `k=2`, `k=3`, `k=4` and the line `residual gate met`, it printed these three:

```text
k=2  rho = 2.9999923706345717  residual norm = 3.9e-03
k=3  rho = 3.0000000000000000  residual norm = 1.5e-08
     LinAlgError: Singular matrix
```

Every other line was the same, so that output has 14 lines where this one has 15. Read the difference one step at a time.

1. At `k = 2` the two values of `rho` agree in their first 15 digits and differ in the last two printed (`…726` here, `…717` there). The vector `x` came out of `np.linalg.solve`, which is a compiled library routine, and the two machines' routines rounded one intermediate result differently. The cause was not investigated further than that.
2. At `k = 3` this machine has `rho = 3.0000000000000004`, the float just above 3, and the other machine has `rho = 3.0000000000000000`, which is the float 3 itself (the floats next to 3 print as `2.9999999999999996` and `3.0000000000000004`, so sixteen zeros can only be 3). Both residual norms are `1.5e-08`, larger than the gate's `1e-14`, so on both machines the loop goes on to the solve.
3. Here the shifted matrix is `A − rho I` with a `rho` that is not exactly 3, so the solve succeeds, and at `k = 4` the residual is zero and the gate stops the loop. There the shifted matrix is `A − 3 I = [[-1, 1], [1, -1]]` exactly. Its second row is minus its first, elimination meets a pivot that is exactly zero, and `np.linalg.solve` raises `LinAlgError: Singular matrix`. (Checked on this machine too: `np.linalg.solve(np.array([[-1.0, 1.0], [1.0, -1.0]]), x)` raises the same error.) The inner `except` prints it and `break` ends the loop.

What is the same on both machines: Parts 1 and 3, the first two lines of Part 2 (`k=0` and `k=1`), the four printed residual norms `8.0e-01, 2.5e-01, 3.9e-03, 1.5e-08`, and a program that ends normally. What is not: which of the two exits ends the loop. This is the reason the program has both a residual gate and a `try`/`except`. The closer RQI gets to the eigenvalue, the closer the shifted matrix is to singular, and whether the last solve meets a tiny pivot or a zero pivot is decided by one rounding.

#### Idea 4: the three methods compared

**In Python, line by line.** NumPy, floats. The same matrix and the same start `(3, 1)/sqrt(10)` for power iteration, inverse iteration with the fixed shift 2.75, and RQI.

<!-- run:076-20 -->
```python
import numpy as np

A = np.array([[2.0, 1.0], [1.0, 2.0]])
I = np.eye(2)


def tangent(x):
    """Tangent of the angle between x and the line through (1, 1)."""
    return abs(x[0] - x[1]) / abs(x[0] + x[1])


def unit(y):
    return y / np.linalg.norm(y)


start = unit(np.array([3.0, 1.0]))
power, inverse, rqi = start.copy(), start.copy(), start.copy()
rqi_status = "running"
print(" k   power (ratio 1/3)   inverse, shift 2.75 (ratio 1/7)   Rayleigh quotient iteration")
for k in range(9):
    print(f"{k:2d}   {tangent(power):.3e}           {tangent(inverse):.3e}                         {tangent(rqi):.3e}")
    power = unit(A @ power)
    inverse = unit(np.linalg.solve(A - 2.75 * I, inverse))
    if rqi_status == "running":
        rho = rqi @ A @ rqi
        if np.linalg.norm(A @ rqi - rho * rqi) <= 1e-14:
            rqi_status = "accepted: residual gate met"
        else:
            try:
                rqi = unit(np.linalg.solve(A - rho * I, rqi))
            except np.linalg.LinAlgError:        # A - rho I is exactly singular in floats:
                rqi_status = "unresolved: singular shifted solve"
rho_final = rqi @ A @ rqi
residual_final = np.linalg.norm(A @ rqi - rho_final * rqi)
print(f"RQI status: {rqi_status}; evaluated residual {residual_final:.1e}")
```
<!-- out:076-20 -->
```text
 k   power (ratio 1/3)   inverse, shift 2.75 (ratio 1/7)   Rayleigh quotient iteration
 0   5.000e-01           5.000e-01                         5.000e-01
 1   1.667e-01           7.143e-02                         1.250e-01
 2   5.556e-02           1.020e-02                         1.953e-03
 3   1.852e-02           1.458e-03                         7.451e-09
 4   6.173e-03           2.082e-04                         0.000e+00
 5   2.058e-03           2.975e-05                         0.000e+00
 6   6.859e-04           4.250e-06                         0.000e+00
 7   2.286e-04           6.071e-07                         0.000e+00
 8   7.621e-05           8.673e-08                         0.000e+00
RQI status: accepted: residual gate met; evaluated residual 0.0e+00
```

Line by line:

- `tangent(x)` and `unit(y)` are two small helper functions.
- `start.copy()` gives each method its own copy of the start vector, so that changing one does not change the others. (Assigning `power = start` would make two names for one array.)
- `rqi_status` records whether RQI is running, accepted by its residual gate, or unresolved after a singular solve. Both stop states prevent further solves.
- Each pass prints the three tangents and advances power and fixed-shift inverse iteration. It attempts another RQI solve only while `rqi_status` is `"running"` and the residual gate has not been met. A failed solve keeps the current RQI vector.
- `try:` followed by the indented solve says: "attempt this solve". If `np.linalg.solve` finds the shifted matrix exactly singular, it raises `np.linalg.LinAlgError` instead of returning, and Python jumps to the `except` line. Say the two lines aloud as "try to solve A minus rho I, y equals rqi; if NumPy reports the matrix singular, stop".
- `except np.linalg.LinAlgError:` catches only that error. Any other error still stops the program, so a real mistake is not hidden.
- The `except` branch keeps the current vector and sets `rqi_status = "unresolved: singular shifted solve"`. It does not accept the failed residual gate. The final line reports the status and evaluated residual. On this x86_64 run the branch does not fire; the gate is met after four updates. On the aarch64 run of 2026-12-08 the branch fires after three updates: rows 4 to 8 retain tangent `7.451e-09`, and the final evaluated residual is `1.5e-08`. That run remains unresolved; it was not accepted by the gate `1e-14`.

Read the output. Power: `5.0e-01` to `7.6e-05` in 8 steps (a factor 3 per step). Inverse with shift 2.75: `5.0e-01` to `8.7e-08` (a factor 7 per step). Those two columns print identically on both machines. RQI prints the same tangents through row 3: `5.000e-01, 1.250e-01, 1.953e-03, 7.451e-09`. On the x86_64 recording machine, the stored vector has equal coordinates after four updates, so rows 4 to 8 print `0.000e+00` and the evaluated residual is zero. On aarch64, a singular shifted solve prevents the fourth update; rows 4 to 8 print `7.451e-09` and the residual stays above the gate. Idea 5 explains this difference. The exact value `4.1e-25` of the fraction run is below what a float can represent next to 1; that exact-arithmetic step does not establish acceptance on either processor.

**Picture.** One plot; step `k` on the horizontal axis; tangent of the error angle on a log vertical axis from `1` down to `1e-30`. Blue circles, solid line: power iteration, a straight line (factor `1/3` per step). Orange squares, dashed line: inverse iteration with the fixed shift 2.75, a steeper straight line (factor `1/7`). Red triangles, dash-dot line: Rayleigh quotient iteration, computed with exact fractions, a line that **curves downward**: each step triples the distance below the top of the plot. The grey dotted horizontal line marks machine epsilon near 1, about `2.2e-16`; it is a scale reference, not a lower bound on direction error. The last red triangle, near `4e-25`, comes from exact fractions. Small errors can be representable in other coordinates, and a float run can also land on an exact eigenline. Conclude: a fixed ratio gives a straight line on a log axis (linear convergence, a fixed number of new digits per step); cubing gives a curve (the number of correct digits triples per step).

![Log-scale plot of the error against the step for three methods: two straight lines for power iteration and fixed-shift inverse iteration, and a steeply curving line for Rayleigh quotient iteration that passes below the machine-epsilon reference](../../figures/076_three_methods.png)

**Common mistake.** Solving first and testing afterwards. A loop that calls `np.linalg.solve(A - rho * I, x)` before looking at the residual will, on some inputs, ask for a solve with an exactly singular matrix at the very moment it has the exact answer, and stop with `LinAlgError: Singular matrix` (the message printed in the inverse-iteration section). Notice it by testing the loop on a start that is already an eigenvector. The repair is the order in the original text: compute the residual; if it meets the gate, return; only otherwise solve. In floats that order is necessary but not enough: the solve must also be wrapped in `try`/`except np.linalg.LinAlgError`, as snippet 076-20 now does, because rounding can make the shift exactly equal to the eigenvalue while the residual is still above the gate. Idea 5 shows how.

**Why a researcher cares.** The same idea returns in [lesson 078](078_qr_eigenvalue_iteration_convergence_deflation_and_limits.md), where the shift of the QR eigenvalue iteration is the Rayleigh quotient of a coordinate vector. On a network, its shifted solve can be approximated with Hessian–vector products, but that adds an inner iteration with a separate cost and error tolerance. The exact cubic theorem does not certify those approximate solves. What a researcher takes from it is the vocabulary for reading convergence plots: a straight line on a log axis is linear convergence, and its base-10 log slope is the logarithm of a contraction ratio predicted from the spectrum; a line that curves downward is superlinear. Optimisers are classified in the same words: gradient descent on a quadratic is linear with absolute-coordinate ratio `|1 − eta·lambda| < 1` in each contracting direction ([chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md)), and Newton's method is quadratic near a solution ([lesson 079](079_polynomial_root_residuals_conditioning_and_newton_methods.md)).

#### Idea 5: when rounding puts the shift exactly on the eigenvalue

**On another machine.** On 2026-12-08 the present program of snippet 076-20 ran on an aarch64 machine (the 64-bit ARM processor family). The record is spark_head_prereq_23_snippets_after_a71ed439.txt (local/historical artifact omitted), made from commit `a71ed439`. These are all six lines that differed from the x86_64 recording machine (the 64-bit Intel and AMD processor family):

```text
 4   6.173e-03           2.082e-04                         7.451e-09
 5   2.058e-03           2.975e-05                         7.451e-09
 6   6.859e-04           4.250e-06                         7.451e-09
 7   2.286e-04           6.071e-07                         7.451e-09
 8   7.621e-05           8.673e-08                         7.451e-09
RQI status: unresolved: singular shifted solve; evaluated residual 1.5e-08
```

Every unlisted line was identical. The recording machine prints `0.000e+00` in the last column of rows 4 to 8 and ends with `RQI status: accepted: residual gate met; evaluated residual 0.0e+00`. On aarch64 the guard keeps the last vector after the failed solve and reports unresolved. A singular shift alone does not validate that vector. The residual test cannot prevent every singular solve.

The **earlier program**, before its `try`/`except` guard was added, ran to the end on x86_64 but stopped on aarch64 on 2026-12-08 with `numpy.linalg.LinAlgError: Singular matrix`. That earlier observation explains why the guard is needed. The present program handles the failure and records it without claiming convergence. The steps below and snippet 076-21 demonstrate how rounding a shift to exactly 3 can cause this failure while the residual is still above the gate.

**Say it aloud.** Read "`A − rho I` is singular in floating point" by meaning: "after rounding, the shift is exactly equal to an eigenvalue, so the shifted matrix sends a nonzero vector to zero and the equation has no unique solution." `LinAlgError` is said "lin alg error", short for "linear algebra error"; it is the exception NumPy raises when `np.linalg.solve` is given a singular matrix (source 7). Read the guard as "try to solve; if NumPy reports the matrix singular after the gate failed, keep the current vector and its residual, report unresolved, and stop solving".

**How to think about it.**

1. *Why is the shifted matrix exactly singular, not merely nearly singular?* If the float `rho` equals `3.0`, then `A − rho I = [[2 − 3, 1], [1, 2 − 3]] = [[−1, 1], [1, −1]]`. Every entry is a small whole number, stored exactly; the second row is minus the first; the determinant is `(−1)(−1) − 1·1 = 0` with no rounding anywhere. Nothing in the solve can rescue it. A **nearly** singular matrix is different: in snippet 076-19, at `k = 3`, the shift `3.0000000000000004` gave a matrix with an eigenvalue of size about `4e-16`, and the solve returned a good vector. Only the exactly singular case raised in these runs.
2. *How can the float `rho` be exactly `3.0`?* The Rayleigh error is proportional to the **square** of the direction error (the Rayleigh section: here `3 − rho = 2 sin²(theta)`). After three RQI steps from `(3, 1)` the tangent is `1/134217728 ≈ 7.45e-9`, so the exact `3 − rho` is about `1.1e-16` (snippet 076-18, `k = 3`). Floats between 2 and 4 are `2^-51 ≈ 4.44e-16` apart. The exact Rayleigh quotient sits a quarter of one spacing below 3, so the float nearest to it **is** `3.0`. A program does not compute the exact quotient of the exact vector: it rounds the vector and every product and sum. The result lands on `3.0` or on a neighbouring float, such as `3.0000000000000004` (snippet 076-19 on the x86_64 machine). Which neighbour depends on the last bit of each operation, and that can differ between processors.
3. *What does a singular shift establish?* It identifies a noninvertible shifted matrix, not an acceptable eigenvector. The current residual has already failed the gate. Return the current vector and its evaluated residual with status `unresolved: singular shifted solve`. The exact-eigenpair rule in the original text applies only after the residual is zero.
4. *How good is the retained vector?* For a Hermitian matrix and a simple largest eigenvalue, `lambda_max − rho_exact ≥ g sin²(theta)`. If the exact quotient of the stored vector is within one float spacing of 3, then with `g = 2` the sine is at most about `1.5e-8`. A stored shift equal to 3 alone does not establish that exact premise. Here the tangent is about `7.45e-9` but the residual is about `1.5e-8`, above the gate `1e-14`. For an interior eigenvalue, cancellation can even make the exact quotient equal an eigenvalue with residual about `0.816497`, as Part 3 below checks.
5. *Why does the residual test not fire first?* The residual is **linear** in the direction error: for this two-mode problem with `rho = 3` it is `2 sin(theta) ≈ 1.5e-8`. The shift error is **quadratic**: about `1e-16`. The shift runs out of float digits while the residual is still a million times above the gate `1e-14`. No smaller gate can help, because the gate is tested on the residual, and the residual is still at `1.5e-8` at the moment the shift becomes exact.
6. *What does the guard change in the printed table?* In the present aarch64 run, the singular branch fires after row 3. Rows 4 to 8 keep the retained vector's tangent `7.451e-09`, and the final line reports `unresolved: singular shifted solve` with evaluated residual `1.5e-08`. These repeated rows are no further RQI steps. On x86_64, rows 4 to 8 instead print `0.000e+00`, and the final status is `accepted: residual gate met`. The guard distinguishes a failed solve from acceptance on the two machines.

**By hand, every step.** The vector after three RQI steps from `(3, 1)`: raw direction `x = (134217727, 134217729)` (snippet 076-18). Both entries are below `2^53`, so a float stores them exactly.

1. Exact Rayleigh quotient: `rho = 54043195528445953/18014398509481985` (snippet 076-18, `k = 3`).
2. `3 · 18014398509481985 = 54043195528445955`. (Multiplication.)
3. `3 − rho = (54043195528445955 − 54043195528445953)/18014398509481985 = 2/18014398509481985`. (Common denominator.)
4. `18014398509481985 = 2^54 + 1`, so `3 − rho = 2/(2^54 + 1) < 2/2^54 = 2^-53`. (A larger denominator gives a smaller fraction.)
5. Float spacing just below 3: `2^1 · 2^-52 = 2^-51` ([lesson 063](../07_scientific_python/063_floating_point_rounding_and_error.md)). So `3 − rho < 2^-53 = (1/4) · 2^-51`: less than a quarter of a spacing.
6. The two floats around `rho` are `3 − 2^-51` and `3`. The distance to `3` is under a quarter spacing; the distance to `3 − 2^-51` is over three quarters. Round to nearest: `3.0`.
7. `A − 3I = [[−1, 1], [1, −1]]`. Determinant: `(−1)(−1) − (1)(1) = 1 − 1 = 0`. (2 by 2 determinant `ad − bc`.) Singular.
8. Residual with `rho = 3`: `A x = (2·134217727 + 134217729, 134217727 + 2·134217729) = (402653183, 402653185)`; `3x = (402653181, 402653187)`; `A x − 3x = (2, −2)`. (Entry by entry.)
9. `||(2, −2)|| = 2√2 ≈ 2.828`; `||x|| ≈ 1.898e8`; relative residual `≈ 2.828/1.898e8 ≈ 1.49e-8`. (Divide by the length to get the residual of the unit vector.)

Check by a different route: the tangent is `|134217727 − 134217729|/|134217727 + 134217729| = 2/268435456 ≈ 7.45e-9`, and for a unit vector with `rho = 3` the residual is `|1 − 3| sin(theta) = 2 sin(theta) ≈ 2 · 7.45e-9 = 1.49e-8`. Agreed.

**In Python, line by line.** NumPy with floats, and `fractions.Fraction` to compute the exact Rayleigh quotient of the stored vector. Part 1 shows the unguarded solve raising; Part 2 shows that the correctly rounded shift is exactly `3.0` while the residual is far above the gate; Part 3 runs a guarded step that reports unresolved, then checks a cancellation example and an exact eigenpair. The snippet uses exact integer and fraction operations where possible: the whole-number and fraction arithmetic is exact, `float()` of a fraction is the nearest float, and the displayed NumPy residuals are rounded diagnostics. They are not exact residual certificates.

<!-- run:076-21 -->
```python
from fractions import Fraction
import math

import numpy as np

A = np.array([[2.0, 1.0], [1.0, 2.0]])
I = np.eye(2)

# Part 1: the shift equal to the eigenvalue 3 makes the shifted matrix exactly singular.
M = A - 3.0 * I
print("A - 3I =", M.tolist())
print("determinant by hand: (-1)(-1) - (1)(1) =", (-1) * (-1) - 1 * 1)
try:
    np.linalg.solve(M, np.array([1.0, 0.0]))
except np.linalg.LinAlgError as e:
    print("unguarded solve:", type(e).__name__ + ":", e)

# Part 2: the RQI direction after three steps from (3, 1); both entries are stored exactly.
x = np.array([134217727.0, 134217729.0])
xf = [Fraction(v) for v in x]                      # the same two numbers as exact fractions
Ax = [2 * xf[0] + xf[1], xf[0] + 2 * xf[1]]
rho_exact = (xf[0] * Ax[0] + xf[1] * Ax[1]) / (xf[0] ** 2 + xf[1] ** 2)
print("exact 3 - rho:", float(3 - rho_exact), "  float spacing just below 3:", 3.0 - np.nextafter(3.0, 0.0))
rho = float(rho_exact)                             # the float nearest to the exact quotient
print("nearest float to rho:", rho, "  equal to 3.0:", rho == 3.0)
residual = np.linalg.norm(A @ x - rho * x) / np.linalg.norm(x)
print(f"relative residual |A x - rho x| / |x| = {residual:.1e}   gate 1e-14 met: {residual <= 1e-14}")


# Part 3: a failed solve after a failed gate remains unresolved.
def rqi_step(A, x, rho, tolerance=1e-14):
    """One real RQI step; rejected inputs retain x, valid returns have a unit vector."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    if (not np.all(np.isfinite(A)) or not np.all(np.isfinite(x))
            or not np.isfinite(rho) or not np.any(x)):
        return x, "rejected: nonfinite input or zero start", float("nan")

    def unit(v):
        u = v / np.max(np.abs(v))
        return u / np.linalg.norm(u)

    x = unit(x)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        r = A @ x - rho * x
    residual = math.hypot(*r)
    if not np.all(np.isfinite(r)) or not math.isfinite(residual):
        return x, "unresolved: arithmetic range", residual
    if residual <= tolerance:
        return x, "accepted: residual gate met", residual
    with np.errstate(over="ignore", invalid="ignore"):
        shifted = A - rho * np.eye(len(x))
    if not np.all(np.isfinite(shifted)):
        return x, "unresolved: arithmetic range", residual
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            y = np.linalg.solve(shifted, x)
    except np.linalg.LinAlgError:
        return x, "unresolved: singular shifted solve", residual
    if not np.all(np.isfinite(y)) or not np.any(y):
        return x, "unresolved: invalid solve output", residual
    x_new = unit(y)
    with np.errstate(over="ignore", invalid="ignore"):
        r_new = A @ x_new - rho * x_new
    residual_new = math.hypot(*r_new)
    if not np.all(np.isfinite(r_new)) or not math.isfinite(residual_new):
        return x, "unresolved: arithmetic range", residual
    return x_new, "stepped", residual_new


x_new, status, residual = rqi_step(A, x, rho)
print("guarded step:", status)
print(f"retained vector: tangent {abs(x_new[0] - x_new[1]) / abs(x_new[0] + x_new[1]):.3e}; residual {residual:.1e}")
D = np.diag([-1.0, 0.0, 1.0])
for name, start in (("cancellation", np.ones(3)), ("exact eigenpair", np.array([0.0, 1.0, 0.0]))):
    current, status, residual = rqi_step(D, start, 0.0)
    print(f"{name}: {status}; residual {residual:.6f}")
```
<!-- out:076-21 -->
```text
A - 3I = [[-1.0, 1.0], [1.0, -1.0]]
determinant by hand: (-1)(-1) - (1)(1) = 0
unguarded solve: LinAlgError: Singular matrix
exact 3 - rho: 1.1102230246251565e-16   float spacing just below 3: 4.440892098500626e-16
nearest float to rho: 3.0   equal to 3.0: True
relative residual |A x - rho x| / |x| = 1.5e-08   gate 1e-14 met: False
guarded step: unresolved: singular shifted solve
retained vector: tangent 7.451e-09; residual 1.5e-08
cancellation: unresolved: singular shifted solve; residual 0.816497
exact eigenpair: accepted: residual gate met; residual 0.000000
```

Line by line:

- `M = A - 3.0 * I` forms the shifted matrix for the shift 3. `M.tolist()` turns the array into a plain nested list for printing.
- The `try`/`except` around `np.linalg.solve(M, ...)` catches the error and prints its type and message, so that the snippet can show the error and still exit normally. The same call, on a shifted matrix that rounding had made exactly singular, stopped the earlier program of snippet 076-20 on the aarch64 machine with this message. The present program catches that failure and reports unresolved.
- `x = np.array([134217727.0, 134217729.0])` is the raw RQI direction after three steps. Both numbers are whole and below `2^53`, so the floats hold them exactly.
- `xf = [Fraction(v) for v in x]` converts each float to the exact fraction it stores. `Ax` and `rho_exact` repeat the Rayleigh quotient with no rounding: `rho_exact` is the fraction of step 1 of the hand calculation.
- `float(3 - rho_exact)` rounds the exact error `3 − rho` to a float for decimal display. `np.nextafter(3.0, 0.0)` is the next float below 3 in the direction of 0, so `3.0 - np.nextafter(3.0, 0.0)` is the float spacing there.
- `rho = float(rho_exact)` rounds the exact quotient to the nearest float. Say it as "rho is the correctly rounded Rayleigh quotient". `rho == 3.0` tests for exact equality.
- `residual` is `||A x − rho x||/||x||`, the residual of the unit vector along `x`. The f-string prints it with two significant digits and whether it meets the gate.
- `def rqi_step(A, x, rho, tolerance=1e-14):` is one guarded RQI step. For the real square matrices and matching vectors used here, it rejects nonfinite inputs or a zero start, scales before normalising `x`, then tests the residual gate and tries the solve. Nonfinite arithmetic and invalid solve outputs stay unresolved. Snippet 076-22 explains the scaling and range checks. `except np.linalg.LinAlgError:` returns the **current** unit vector with a status that says why. Only if the solve succeeds does it return the new normalised vector with status `"stepped"`.
- `x_new, status, residual = rqi_step(A, x, rho)` unpacks the returned vector, status and its evaluated residual with the supplied shift. A successful step is not labelled accepted; the next iteration computes its new quotient and tests the gate. The final loop checks cancellation and an exact eigenpair separately.

Read the output. Part 1: `A − 3I` is `[[-1.0, 1.0], [1.0, -1.0]]`, its determinant is `0`, and the unguarded solve raises `LinAlgError: Singular matrix`. Part 2: the exact error `3 − rho` is about `1.11e-16`, just under a quarter of the spacing (about `4.44e-16`), so the nearest float to the Rayleigh quotient is `3.0` exactly (hand steps 4 to 6), while the residual is `1.5e-08` and the gate `1e-14` is not met (hand steps 8 and 9). The shift has finished converging; the residual has not. Part 3 returns `unresolved: singular shifted solve` with tangent `7.451e-09` and residual `1.5e-08`. The cancellation case also returns unresolved, with residual `0.816497` printed to six decimals. Only the exact eigenpair passes the gate and is accepted.

Where this sits in the three-methods plot above: the fourth red triangle, near `7.45e-9`, precedes the exact-fraction step below the machine-epsilon reference. That reference is not a universal error floor. Snippet 076-20 reaches zero evaluated residual on the x86_64 recording machine. Its aarch64 run remains unresolved at tangent `7.451e-09` and residual `1.5e-08`, as does the deliberately singular step in snippet 076-21.

## What a finite implementation must report

The mathematical argmin/quotient/equation refers to exact represented data.
A finite implementation must state owned dtypes, accepted shapes, operation
order, shift formation, range guards, normalization, residual evaluation,
tolerances, budget and return status. It must preserve rejected and unresolved
states instead of consuming their factors as converged eigenpairs.

A maximum step count is a resource bound. Reaching it cannot logically establish
a residual or convergence condition. At cap zero, an initial vector may already
satisfy a declared observed residual gate; if it does not, the outcome is unresolved
without a step. Distinguish zero vector, zero power product, singular/policy-rejected
solve, range rejection, evaluated residual gate and step cap. A heuristic backend
rank rejection can occur for an invertible shifted equation. That status records
the computed policy, not an exact spectral proof.

An observed zero or small eigenpair residual concerns the stored input and the
evaluation performed. It does not select a requested eigenvalue unless a separate
target/gap argument applies. An intended matrix with formation uncertainty needs
that uncertainty added as in 075. Arbitrary nonnormal matrices are outside the
unitary-coordinate rate, distance and conditioning proofs here. A nonnormal
small residual must retain its unstructured complex backward interpretation;
it cannot inherit the normal forward-distance conclusion.

The desktop panel compares phase-free line/subspace error, Rayleigh error,
eigenpair residual and solve sensitivity on bounded analytically declared
normal families. It includes missing components, equal moduli, scalar/zero
branches and the interior singular RQI example. Exact expressions are authoritative;
rounded displays do not set theorem premises or stops. Its separate record selector
exposes only unavailable recipe metadata, with no observed state, attempt or outcome.
A numerical adapter, authorized project study and actual records require separate gates.

### Step by step: a small implementation that reports why it stopped

**Say it aloud.** "A maximum step count is a resource bound" reads, by meaning: "the limit on the number of steps says how much work was allowed. It says nothing about whether the answer is right." "Return status" means: a value that the function returns, beside the numbers, that names the reason it stopped.

**How to think about it.** Before writing an iterative function, list every way the loop can end, and give each its own name. For the function below, valid finite inputs and finite intermediate arithmetic have three reachable outcomes: zero-start rejection, residual-gate acceptance, and step-cap exhaustion. If a power product is zero, its quotient and residual are both zero, so the residual gate accepts a zero-eigenvalue pair before any division. Nonfinite inputs and arithmetic range failures have separate rejection or unresolved statuses. Then ask of each: "what may the caller conclude?" Only "residual gate met" supports a claim about an eigenpair, and even that claim is "an eigenpair of the stored matrix, to this evaluated residual", not "the top eigenpair".

**In Python, line by line.** NumPy, float64, and a `dataclass` (a small record type from the standard library) for the result. Supply a real symmetric square matrix and a matching nonempty vector; the symmetry premise remains the caller's responsibility. The tolerance must be finite and nonnegative, and the update cap a nonnegative integer.

**Normalisation needs a range guard too.** Squaring `1e200` to compute a norm overflows in float64. Dividing `(1e200, 0)` by that infinite norm gives the zero vector, which would falsely pass an eigenpair residual test for any quotient. Instead divide a finite nonzero vector by its largest entry magnitude first: `u = v/scale`. At least one entry of `u` has magnitude one, so its norm neither vanishes through squaring tiny entries nor overflows for these array sizes. Then divide `u` by its norm. This also handles `(1e-200, 0)`. Both starts represent the line of `(1, 0)`, whose initial quotient is 2 and residual norm is 1 for the running matrix. Products and residual calculations still need their own nonfinite checks. An evaluated small residual remains a diagnostic, not an exact certificate.

<!-- run:076-22 -->
```python
from dataclasses import dataclass
import math

import numpy as np


@dataclass
class PowerResult:
    status: str          # why the loop stopped: acceptance, rejection, range failure, or step cap
    steps: int           # normalized updates; after input checks, steps + 1 products are attempted
    rho: float           # the last Rayleigh quotient
    residual: float      # the last evaluated residual norm |A x - rho x|


def unit(v):
    """Scaled normalisation of a finite, nonzero real vector."""
    u = v / np.max(np.abs(v))
    return u / np.linalg.norm(u)


def power_iteration(A, x0, tolerance=1e-10, max_steps=200):
    """Power iteration for real symmetric A, with observed residual and range checks."""
    if not np.isrealobj(A) or not np.isrealobj(x0):
        raise ValueError("A and x0 must be real")
    A = np.array(A, dtype=np.float64, copy=True)
    x0 = np.array(x0, dtype=np.float64, copy=True)
    if x0.ndim != 1 or x0.size == 0 or A.shape != (x0.size, x0.size):
        raise ValueError("expected a square matrix and a matching nonempty vector")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    if not isinstance(max_steps, int) or max_steps < 0:
        raise ValueError("max_steps must be a nonnegative integer")
    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(x0)):
        return PowerResult("rejected: nonfinite input", 0, float("nan"), float("nan"))
    if not np.any(x0):
        return PowerResult("rejected: zero start vector", 0, float("nan"), float("nan"))
    x = unit(x0)
    for step in range(max_steps + 1):
        with np.errstate(over="ignore", invalid="ignore"):
            y = A @ x
            rho = float(x @ y)
            r = y - rho * x
        # Suppressed warnings become an explicit unresolved status, never acceptance.
        if not np.all(np.isfinite(y)) or not np.isfinite(rho) or not np.all(np.isfinite(r)):
            return PowerResult("unresolved: arithmetic range", step, float("nan"), float("nan"))
        residual = math.hypot(*r)       # avoids squaring tiny or huge entries directly
        if not math.isfinite(residual):
            return PowerResult("unresolved: arithmetic range", step, rho, residual)
        if residual <= tolerance:
            return PowerResult("residual gate met", step, rho, residual)
        if step == max_steps:
            return PowerResult("step cap reached: unresolved", step, rho, residual)
        x = unit(y)                    # a zero y already passed the residual gate


cases = [
    ("gap 3 to 1, start (1, 0)", np.array([[2.0, 1.0], [1.0, 2.0]]), np.array([1.0, 0.0])),
    ("equal sizes 1 and -1", np.array([[1.0, 0.0], [0.0, -1.0]]), np.array([1.0, 1.0])),
    ("start with no top component", np.array([[3.0, 0.0], [0.0, 1.0]]), np.array([0.0, 1.0])),
    ("tiny nonzero top component", np.diag([3.0, 1.0]), np.array([1e-12, 1.0])),
    ("zero matrix", np.zeros((2, 2)), np.array([1.0, 0.0])),
    ("zero start", np.array([[2.0, 1.0], [1.0, 2.0]]), np.array([0.0, 0.0])),
    ("nonfinite start", np.eye(2), np.array([np.inf, 0.0])),
    ("product overflow", np.full((2, 2), 1.7e308), np.ones(2)),
    ("gap 1 to 0.999, cap 200", np.array([[1.0, 0.0], [0.0, 0.999]]), np.array([1.0, 1.0])),
]
for name, A, x0 in cases:
    result = power_iteration(A, x0)
    print(f"{name:28s} -> {result.status:30s} steps={result.steps:3d}  rho={result.rho:.6f}  residual={result.residual:.1e}")

for scale in (1e200, 1e-200):
    result = power_iteration(np.array([[2.0, 1.0], [1.0, 2.0]]),
                             np.array([scale, 0.0]), max_steps=0)
    print(f"start scale {scale:.0e}, cap 0 -> {result.status}; rho={result.rho:.1f}; residual={result.residual:.1f}")
```
<!-- out:076-22 -->
```text
gap 3 to 1, start (1, 0)     -> residual gate met              steps= 22  rho=3.000000  residual=6.4e-11
equal sizes 1 and -1         -> step cap reached: unresolved   steps=200  rho=-0.000000  residual=1.0e+00
start with no top component  -> residual gate met              steps=  0  rho=1.000000  residual=0.0e+00
tiny nonzero top component   -> residual gate met              steps=  0  rho=1.000000  residual=2.0e-12
zero matrix                  -> residual gate met              steps=  0  rho=0.000000  residual=0.0e+00
zero start                   -> rejected: zero start vector    steps=  0  rho=nan  residual=nan
nonfinite start              -> rejected: nonfinite input      steps=  0  rho=nan  residual=nan
product overflow             -> unresolved: arithmetic range   steps=  0  rho=nan  residual=nan
gap 1 to 0.999, cap 200      -> step cap reached: unresolved   steps=200  rho=0.999599  residual=4.9e-04
start scale 1e+200, cap 0 -> step cap reached: unresolved; rho=2.0; residual=1.0
start scale 1e-200, cap 0 -> step cap reached: unresolved; rho=2.0; residual=1.0
```

Line by line:

- `@dataclass` above `class PowerResult:` makes a record with four named fields: `status`, `steps`, `rho`, `residual`. The text after each colon is the field's type.
- The input checks require real arrays with compatible shapes, copy them into float64, and reject nonfinite entries. `unit(v)` divides by the largest magnitude before taking a norm.
- `if not np.any(x0):` is true when every entry of the start is zero. The function returns at once with the status "rejected: zero start vector"; `float("nan")` ("not a number") marks values that do not exist.
- `for step in range(max_steps + 1):` allows `max_steps` normalized updates plus a final product for residual evaluation. After input checks, a return uses `steps + 1` attempted matrix-vector products: 23 for `steps=22`, 1 for `steps=0`, and 201 for `steps=200`.
- `rho = float(x @ y)` is the Rayleigh quotient (`x` has length one, `y = A x`). `residual` is `||A x − rho x||`.
- Nonfinite arithmetic is checked before the residual gate. `math.hypot(*r)` computes the residual length without directly squaring its entries. The residual gate precedes the cap. A zero product gives `rho = 0` and residual 0, so it passes the gate and is never normalised.
- `cases` contains ordinary starts, a tie, a missing component, a zero matrix, a zero start, a nonfinite start, an overflowing product and a small gap. The final loop tests huge and tiny start scales at cap zero.

Read the output, one line at a time.

1. Gap 3 to 1: "residual gate met" after 22 steps, `rho = 3.000000`.
2. Eigenvalues 1 and −1: "step cap reached: unresolved" after 200 steps, with residual `1.0e+00`. The function did not claim convergence.
3. Start `(0, 1)` on `diag(3, 1)`: "residual gate met" at step 0 with `rho = 1.000000` and residual `0.0e+00`. A true eigenpair, and not the top one. The status is correct; the claim "this is the largest eigenvalue" would not be.
4. Tiny nonzero top component: the gate passes at step zero near eigenvalue 1, with residual about `2e-12`. Nonzero target overlap does not certify a finite top-eigenvalue result.
5. Zero matrix: the residual gate accepts eigenvalue zero at step zero. There is no separate zero-product stop.
6. Zero start: rejected, no steps, `nan`.
7. Nonfinite start: rejected before a product. The overflowing-product example returns unresolved before the residual gate.
8. Eigenvalues 1 and 0.999: "step cap reached: unresolved" after 200 steps, `rho = 0.999599`, residual `4.9e-04`. The estimate looks plausible and is still wrong in the fourth decimal.
9. Both extreme start scales at cap zero retain quotient 2 and residual 1. They report unresolved; neither becomes a false zero-eigenvalue acceptance.

**Common mistake.** Returning the last iterate without a status, so that the caller treats "ran out of steps" as "converged". Line 2 above would then report its near-zero quotient as an eigenvalue for a matrix whose eigenvalues are 1 and −1. Notice it by running the function on a tie. The repair is the status field, checked by the caller.

**Why a researcher cares.** A "top Hessian eigenvalue" in a paper or a training log is the output of a loop like this one, usually with a fixed number of Hessian–vector products. Ask for the three things the original text lists: the residual that was evaluated, the budget, and the status. A curve of sharpness against training step that was computed with 20 products each time, with no residual reported, cannot distinguish "the curvature rose" from "the gap closed and the estimate stopped converging".

## Exercises

1. Prove normalized exact power steps equal normalized A^k x_0, and identify
   the premise needed to perform every normalization.
2. For A=diag(4,−2,1), raw start (1,2,2), derive an exact expression for t_k
   to the first line and the simple geometric upper bound.
3. For A=diag(2i,1), raw start (1,1), calculate k=0,1,2 target phases and
   explain which vector/line/projector claims converge.
4. For A=diag(5,2), compare starts (0,1) and (epsilon,1), epsilon≠0. Explain
   the time needed for a tiny but nonzero target component to dominate.
5. Show that diag(1,−1), start (1,1), has two alternating projectors. Why does
   a global phase convention fail to fix the problem?
6. For diag(2,2,1), start (1,i,1), derive the outside length and its limiting
   direction within the repeated dominant eigenspace.
7. Derive the Hermitian Rayleigh error bound, then attain it for diag(1,4)
   with x=(3/5,4i/5).
8. For the negative-power worked example, compute the exact Rayleigh error
   and residual norm at general k and compare their decay orders.
9. For normal A=diag(i,3), fixed sigma=0 and raw start (1,1), derive inverse
   iterates, line rate and target phase.
10. For A=diag(1+i,4−i), sigma=i, verify the exact first inverse step, norm,
    ratio and shifted condition number.
11. Prove normal shifted inverse norm and relative condition formulae. Explain
    the scalar branch as sigma approaches its eigenvalue.
12. Verify every entry of the two-shift comparison for diag(0,10). Give the
    exact inequality showing that closer did not improve the line ratio.
13. Prove the conditional relative solve-error and normalized-vector bounds
    from an exact solve residual. State when the proposed vector is nonzero.
14. Derive the local cubic constant and radius, including preservation of the
    neighborhood. Do not omit the nonsingular-step premise.
15. Trace the diag(1,3), raw (3,1) RQI step: shift, raw solve, normalized line,
    next Rayleigh value and cubic ratio.
16. For diag(−1,0,1), raw (a,1,a) with real a≠0, show that arbitrarily small
    line error can coexist with a singular, inconsistent RQI equation.
17. Explain why a simple extremal Hermitian target avoids that particular
    cancellation within the stated neighborhood. Address t=0 separately.
18. Classify n=1, A=0, A=2I, zero start, missing target and cap-zero cases.
    Separate exact mathematics from a computed status policy.
19. For diag(1,3), exact x=(1,1)/sqrt(2), fixed shift sigma=1, show that a
    target eigenvalue shift is not a valid inverse step even though it names
    the desired eigenvalue. Contrast exact RQI eigenpair acceptance.
20. Construct a fixed-error normalized output that prevents convergence to
    e_1 even while the ideal RQI line converges cubically. Explain the theorem
    premise that it violates.

## Full worked solutions

1. At k=0 the unit start is its own normalized zeroth power. If x_k=A^k x_0/N_k
   with N_k>0, then Ax_k=A^(k+1)x_0/N_k. Its length is N_(k+1)/N_k, and division
   gives the claimed formula. It requires A^(k+1)x_0≠0. Under normal strict
   dominance with lambda_1≠0 and c_1≠0, the first coordinate lambda_1^(k+1)c_1
   ensures nonvanishing. A start in ker A instead fails at the first product.
2. Normalizing the initial raw vector does not affect ratios. The target
   coefficient after k powers is 4^k; the other coefficients are 2(−2)^k and
   2. Thus `t_k=sqrt(4·4^k+4)/4^k`. Initially t_0=sqrt(8)=2sqrt(2).
   The largest other modulus is two, so `t_k≤2sqrt(2)(1/2)^k`.
   Equality holds at k=0; for k>0 the third coordinate decays faster than the
   second. The negative second eigenvalue changes its phase, not this length.
3. The unit vectors are (1,1)/sqrt(2), (2i,1)/sqrt(5), and (−4,1)/sqrt(17).
   Target phases are 1,i,−1 and continue periodically. Their outside lengths
   are 1/sqrt(4^k+1), tending to zero. Raw vectors have multiple distinct
   phase limits; phase-aligned vectors and the projectors converge to the first
   line. Projector error is sqrt(2)/sqrt(4^k+1).
4. The zero target coefficient stays zero, so the first start remains e_2
   with eigenvalue two. The second has tangent `t_k=(2/5)^k/|epsilon|`.
   To achieve t_k≤alpha for alpha>0, require `(2/5)^k≤alpha|epsilon|`.
   If alpha|epsilon|<1, taking logarithms gives
   `k≥log(1/(alpha|epsilon|))/log(5/2)`, rounded up to an integer.
   If alpha|epsilon|≥1, k=0 already suffices. This dependence on the start
   is absent from a claim based only on spectral ratio; rounded creation of a
   coefficient does not replace the given exact premise.
5. The two unit directions have projectors
   `[[1,1],[1,1]]/2` and `[[1,−1],[−1,1]]/2`. Multiplying a vector by a unit
   phase leaves its projector unchanged, so the distinct alternating projectors
   cannot be made into one limiting line. Both eigenvalues have modulus one:
   no strict relative amplification occurs.
6. Powers of the raw start are (2^k,i2^k,1), length sqrt(2·4^k+1). The outside
   length is 1/sqrt(2·4^k+1); the outside/in-S ratio is (1/sqrt(2))2^(−k).
   The in-S direction is always (1,i,0)/sqrt(2). It is the normalized starting
   projection, not a designated coordinate eigenvector. Other starts can select
   different directions in the same repeated eigenspace.
7. Subtract lambda_1 from the weighted Rayleigh sum to obtain only other-mode
   differences. Bound each modulus by D and sum the other weights, sin²theta.
   For the hand vector, theta has sine 4/5, D=3 and
   rho=(9/25)·1+(16/25)·4=73/25. Error rho−1=48/25 equals
   3·16/25 exactly. The imaginary phase of the second coordinate does not
   change its squared weight.
8. Put N²=9·4^k+16. The target and other coordinate moduli are
   a=3·2^k/N and b=4/N. Rayleigh error is 3b²=48/N². For two modes with
   gap three, direct expansion of the residual variance gives ||r||=3ab,
   hence `36·2^k/(9·4^k+16)`. As k grows the error is proportional to 4^(−k)
   while the residual and line error are proportional to 2^(−k). These are
   statements about these exact diagonal coordinates, not universal rounded rates.
9. The inverse has diagonal (−i,1/3). Raw powers are ((−i)^k,3^(−k)),
   normalized by sqrt(1+9^(−k)). The target is the first line because i is
   nearer zero than three. Its tangent is 3^(−k); its dominant phase is
   (−i)^k. The ratio is one third, inverse norm one, condition number three.
   The raw vector cycles phase while the projector converges.
10. The shifted diagonal is (1,4−2i). Since (4−2i)(2+i)=10, the raw solution
    is (1,(2+i)/10). Its squared norm is 1+5/100=21/20. The two shifted
    distances are one and sqrt(20), so the tangent rate is 1/sqrt(20), inverse
    norm one and condition number sqrt(20). Multiplication verifies both
    equations; omitting the imaginary shift would invalidate this answer.
11. In unitary coordinates the squared output length is a weighted sum of
    squared shifted distances, bounded by their maximum with equality on an
    attaining eigenvector. The inverse uses their reciprocals, giving maximum
    reciprocal 1/d. Multiply the norms to get L/d. In dimension one L=d,
    so the condition number is one for every nonsingular shift, even as 1/d
    diverges. The target shift itself is singular; the finite formula no longer applies.
12. At sigma=−1 the distances are 1,11, yielding ratio 1/11, inverse norm 1,
    kappa 11. At sigma=9/10 they are 9/10,91/10, yielding ratio 9/91,
    inverse norm 10/9, kappa 91/9. The target distance decreases, but
    `9/91>1/11` because 99>91. Also 91/9<11 because 91<99. Thus the
    rate worsens and relative conditioning improves along this comparison,
    while absolute inverse sensitivity grows. This does not contradict the
    local limiting theorem as sigma tends all the way to zero.
13. Subtract My=x from M y_hat=x+s to obtain error M^−1s. Apply the induced
    norm and use ||x||≤||M||||y|| to get relative error≤kappa·||s||/||x||.
    If this is below one then y_hat≠0. Splitting normalized differences at
    y_hat/||y|| gives a term | ||y_hat||−||y|| |/||y|| plus error/||y||.
    Reverse triangle bounds the first by the second, proving the factor two.
    A rounded displayed residual without evaluation bounds does not supply the
    exact s premise; the theorem does not certify a measured runtime value.
14. The weighted quotient gives |delta|≤Dt². With
    R=min(1/2,sqrt(g/(4D))), t≤R implies |delta|≤g/4. Other shifted
    distances are at least 3g/4 and hence at least g/2. For a nonsingular shift,
    divide inverse coefficients to get t_new≤(2/g)|delta|t≤(2D/g)t³.
    Since (2D/g)R²≤1/2, t_new≤t/2≤R. Induction preserves the neighborhood
    and proves convergence provided every required step is nonsingular. An
    interior cancellation delta=0 is still permitted by the error bound, so
    invertibility cannot be silently inferred.
15. Squared coordinate weights are 9/10 and 1/10, so rho=6/5. The shifted
    entries are −1/5 and 9/5; multiplying (−15,5/9) by them gives (3,1).
    Rescale that vector to (−27,1)/sqrt(730), tangent 1/27. Its quotient is
    (729+3)/730=366/365, and its error is 1/365. The old tangent 1/3 is cubed.
    General two-mode weights yield target distance |lambda_2−lambda_1|t²/(1+t²)
    and other distance |lambda_2−lambda_1|/(1+t²), proving exact ratio t²
    and hence t_new=t³. A sign or complex phase does not affect this tangent.
16. For real a≠0, the normalized outer weights are both a²/(1+2a²), so their −1 and+1
    contributions cancel and rho=0. Residual norm is sqrt(2)|a|/sqrt(1+2a²)>0,
    while tangent to e_2 is sqrt(2)|a|, arbitrarily small. The middle equation
    is 0·y_2=1/sqrt(1+2a²), impossible. At a=0 it is instead an exact
    eigenpair, so the residual-zero branch stops without a solve.
17. For a simple least eigenvalue, every other lambda_j−lambda_1 is positive;
    if t>0 at least one other coordinate is nonzero, so delta>0. For a simple
    greatest eigenvalue every such term is negative and delta<0. The neighborhood
    already excludes all other singular shifts, and delta≠0 excludes the target
    singularity. At t=0 the residual is zero and the exact branch accepts the
    eigenpair; it does not solve A−lambda_1 I. These arguments require Hermitian
    ordered real eigenvalues and simplicity of the target.
18. In n=1 every nonzero iterate occupies the only line; if the scalar is zero,
    a forced power product is zero but the exact pair is already available.
    For A=0 any nonzero start is an exact zero-eigenvalue vector; for 2I every
    line is an exact eigenline at two. A zero start is never a valid iterate.
    A missing target can converge to another eigenpair or fail on a zero product,
    and an exact residual gate does not name the intended target. Cap zero can
    accept an already-satisfied declared gate, otherwise it is unresolved without
    a step. Rounded residual gates and backend policy failures are observed
    statuses; they are not substituted for exact spectral premises.
19. The shifted matrix is diag(0,2). Its first equation would be
    0·y_1=1/sqrt(2), so the inverse step does not exist. Naming an eigenvalue
    exactly makes its inverse singular. In contrast, if the current vector were
    e_1 and RQI formed rho=1, the exact residual would be zero and acceptance
    would occur before any solve. The given mixed vector has nonzero residual;
    the two branches are distinct.
20. Let ideal normalized RQI outputs approach e_1. For a fixed alpha∈(0,pi/2),
    instead return z_hat=(cos(alpha),sin(alpha)) at every step. Its outside
    length sin(alpha)>0 never shrinks; its projector stays a fixed positive
    distance from the target. These are not the exact normalized solutions of
    each changing shifted equation, so the exact solve premise fails. A bounded
    fixed error, even if small, is insufficient for cubic convergence to zero.
    A numerical theorem would need quantitatively shrinking solve/formation/
    normalization errors or a different final accuracy claim.

<!-- steps: none needed --> The twenty solutions above are already worked. The step-by-step parts of the content sections redo the main ones with numbers (exercises 1, 5, 6, 10, 12, 13, 14 and 16), and the section "More practice, fully worked" near the end adds new problems with every step shown.

## Checkpoint

State every premise of the power, fixed-inverse and local RQI theorems without
looking. Derive their ratios from spectral coordinates. Explain which errors
are phase-free, why an exact Rayleigh value can still give an inconsistent
interior solve, and why a cap or a rounded small residual cannot replace a
theorem premise. Predict the scalar, zero, missing-component and repeated-mode
branches before inspecting a plot or a future implementation.

## Thinking like a researcher

### Questions to ask every time

Use this list, in this order, whenever an eigenvalue or a singular value is computed by an iteration: in a paper, in a library call, or in your own code.

1. **Which matrix, and can I only multiply by it?** Products `A v` support power iteration and can also drive iterative linear solves. A shifted product is `A v − sigma v`. Shift-and-invert additionally needs a solve, either from a factorisation or an inner iterative method with its own budget and error control.
2. **Which eigenvalue is wanted: largest in size, largest algebraically, closest to a number?** Power iteration gives the largest in size. A negative eigenvalue of large size wins over a smaller positive one.
3. **Is the matrix symmetric (Hermitian), or at least normal?** The rates and bounds of this lesson are proved for normal matrices. For other matrices they do not apply as stated.
4. **What is the ratio?** For power iteration: second largest size over largest size. For a fixed shift: closest distance over second closest distance. For `0 < q < 1` and initial tangent `t_0 > tau > 0`, a sufficient count is `ceil(log(tau/t_0)/log(q))`. If `t_0 ≤ tau`, zero steps suffice. If `q = 0` and the power theorem's premises hold, one update suffices. With `t_0 = 10^6`, `q = 2/5`, `tau = 10^−3`, the count is 23; setting `t_0 = 1` instead gives 8.
5. **Does the start contain the target direction?** A start drawn from an absolutely continuous distribution does with probability one. This supports the asymptotic theorem, not identification of the top eigenvalue at a finite stop. A structured start (all ones, a coordinate vector, the previous gradient) may not.
6. **What is being compared: vectors, or lines?** Use a sign-blind and phase-blind error: the angle, the tangent, the projector distance, or a residual.
7. **Which residual is reported, for which equation?** Eigenpair residual `A x − rho x`, or solve residual `M y − x`. A Rayleigh quotient with no residual is an estimate with no error bar.
8. **Is the claim about the eigenvalue or the eigenvector?** The eigenvalue has roughly twice as many correct digits.
9. **Why did the loop stop?** Residual gate, step cap, zero product, singular solve. Only the first supports a claim.
10. **Does a second route agree?** A second random start is a useful diagnostic, not a certificate. A full eigendecomposition on a small copy of the problem, or trace and determinant checks for a 2 by 2, supplies independent spectral information.

### Where this lives in real systems

Each pointer below was checked by opening the file.

- **The same worked numbers, shorter.** [Math Foundations 2, item 20](../../../tutorial/00_math_foundations_2_linear_algebra.md#eigen) runs power iteration on `[[2, 1], [1, 2]]` from `(1, 0)` and ends at `9842/3281`; this lesson's hand table is that calculation with every step shown.
- **Power iteration with a residual, as an algorithm.** [CS Foundations 2, item 20](../../../tutorial/00_cs_foundations_2_algorithms.md#item-power) states the iteration, its Rayleigh quotient and the eigenpair residual.
- **Curvature caps the learning rate.** [Chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md): "SGD is stable only if `ηλ<2` for *every* direction, so the steepest direction caps the learning rate". For a positive-definite quadratic, every direction contracts when `0 < eta < 2/lambda_max`. For an indefinite Hessian, negative-curvature directions expand for every positive step. Power iteration estimates largest modulus; a separate argument must identify the largest positive eigenvalue.
- **The cap with two numbers.** [code/nn/nn1.py](../../../code/nn/nn1.py), lines 582 to 585: Hessian `diag(1, 10)`, learning rates 0.05 and 0.21. The cap is `2/10 = 0.2`.
- **Spectral norms read from a full decomposition.** [code/11_linear_algebra_lora.py](../../../code/11_linear_algebra_lora.py), lines 293 to 296, prints the spectral norm of a GPT-2 weight matrix as its first singular value; [chapter 17](../../../tutorial/17_linear_algebra_deeper.md) explains the numbers. Power iteration on `WᵀW` computes the same number from products alone (snippet 076-08).
- **The Hessian and its eigenvalues, defined.** [Lesson 047](../05_calculus/047_hessians_extrema_and_the_spectral_theorem.md) of this course.

### A small investigation

**Question.** How does the number of power-iteration steps (for a Hessian: the number of Hessian–vector products) depend on the ratio `q` of the two largest eigenvalue sizes?

**Prediction, written before running.** The tangent after `k` steps is `t_0 q^k`. With two eigenvalues and `t_0 = 1`, the tangent is at most `1e-6` when `q^k ≤ 1e-6`, that is when `k ≥ log(1e-6)/log(q)`. So the step count should be the ceiling of that number: 20 for `q = 0.5`, 132 for `q = 0.9`, 1375 for `q = 0.99`, 13809 for `q = 0.999`. Each time the gap `1 − q` shrinks by a factor of ten, the count should grow by about a factor of ten.

**Method.** Run power iteration on `diag(1, q)` from `(1, 1)/sqrt(2)` in floats, and count the steps until the tangent `|x_2|/|x_1|` is at most `1e-6`.

**Criterion, decided before running.** The prediction is confirmed if the measured count equals the predicted count for all four values of `q`, allowing a difference of one step for rounding. A larger difference refutes it.

<!-- run:076-23 -->
```python
import math

import numpy as np


def steps_needed(q, tolerance=1e-6, cap=100000):
    """Power iteration on diag(1, q) from (1, 1): steps until the tangent is at most the tolerance."""
    A = np.array([[1.0, 0.0], [0.0, q]])
    x = np.array([1.0, 1.0]) / math.sqrt(2.0)
    for k in range(cap + 1):
        if abs(x[1]) / abs(x[0]) <= tolerance:
            return k
        y = A @ x
        x = y / np.linalg.norm(y)
    return None


print("   q       predicted steps   measured steps   Hessian-vector products per digit, 1/log10(1/q)")
for q in (0.5, 0.9, 0.99, 0.999):
    predicted = math.ceil(math.log(1e-6) / math.log(q))
    measured = steps_needed(q)
    print(f"{q:6.3f}   {predicted:15d}   {measured:14d}   {1 / math.log10(1 / q):10.1f}")
```
<!-- out:076-23 -->
```text
   q       predicted steps   measured steps   Hessian-vector products per digit, 1/log10(1/q)
 0.500                20               20          3.3
 0.900               132              132         21.9
 0.990              1375             1375        229.1
 0.999             13809            13809       2301.4
```

**Result.** The measured counts equal the predicted counts in all four rows: 20, 132, 1375, 13809. The last column restates the cost per correct decimal digit: 3.3 products at `q = 0.5`, 2301 at `q = 0.999`.

**What would have changed my mind.** A threshold-crossing count outside the declared allowance would refute this prediction. The four measured counts agree with the exact predictions; this does not measure or exclude rounding errors in the iterates. For example, at steps 19 and 20 the exact tangents for `q = 1/2` are about `1.90735e−6` and `9.53674e−7`. Multiplying both by `1.01` leaves the first above `1e−6` and the second below it, so even a one-percent error can leave the count unchanged. Real Hessians have many eigenvalues, so the theorem gives an upper bound on the count rather than this two-mode equality. Methods that reuse previous products, such as Lanczos and Arnoldi iterations, lie outside this lesson.

### Say it in one minute

"Power iteration repeatedly multiplies by a matrix and normalises. For a normal matrix, one strictly dominant nonzero eigenvalue and a nonzero target component give convergence to its eigenline. Each new error tangent is at most q times the previous one, where q is the largest other modulus divided by the target modulus. Equality holds in the two-mode example. A tie removes that guarantee; repeated equal eigenvalues can still give a limiting line. A missing component stays missing in exact arithmetic, and rounding is not a reliable repair. I compare lines because signs or phases can keep changing. The Rayleigh quotient is a weighted mean; its error is bounded by a constant times the squared direction error. A small residual checks an eigenpair, but does not identify it as the top pair. Fixed-shift inverse iteration favours the eigenvalue closest to the shift. Rayleigh quotient iteration updates that shift and converges cubically near a simple Hermitian eigenpair when its steps exist. A failed solve after a failed residual gate remains unresolved. For a positive-definite quadratic, the top Hessian eigenvalue sets the strict contraction bound two over lambda max. Negative curvature prevents contraction in every direction at any positive step. I report the residual, work budget and reason for stopping."

## More practice, fully worked

Work each problem on paper before reading its solution.

### Problem 1 (routine, by hand)

`A = [[3, 1], [1, 3]]`. (a) Show that `(1, 1)` and `(1, −1)` are eigenvectors and find their eigenvalues. (b) From the start `(1, 0)` do two steps of power iteration. At each step give the direction, the Rayleigh quotient and the tangent to the line through `(1, 1)`. (c) Predict the tangent after 10 steps.

**Worked solution.**

1. `A (1, 1) = (3 + 1, 1 + 3) = (4, 4) = 4·(1, 1)`. Eigenvalue 4.
2. `A (1, −1) = (3 − 1, 1 − 3) = (2, −2) = 2·(1, −1)`. Eigenvalue 2.
3. Check: trace `3 + 3 = 6 = 4 + 2`; determinant `9 − 1 = 8 = 4·2`.
4. Step 0: direction `(1, 0)`. `A (1, 0) = (3, 1)`. Rayleigh quotient `(1·3 + 0·1)/1 = 3`. Tangent `|1 − 0|/|1 + 0| = 1`.
5. Step 1: direction `(3, 1)`. `A (3, 1) = (9 + 1, 3 + 3) = (10, 6)`. Rayleigh quotient `(3·10 + 1·6)/(9 + 1) = 36/10 = 18/5 = 3.6`. Tangent `|3 − 1|/|3 + 1| = 1/2`.
6. Step 2: direction `(10, 6)`. `A (10, 6) = (30 + 6, 10 + 18) = (36, 28)`. Rayleigh quotient `(10·36 + 6·28)/(100 + 36) = (360 + 168)/136 = 528/136 = 66/17 ≈ 3.882`. Tangent `|10 − 6|/|10 + 6| = 4/16 = 1/4`.
7. The ratio is `2/4 = 1/2`, and the tangents `1, 1/2, 1/4` confirm it. After 10 steps: `(1/2)^10 = 1/1024`.
8. Check the eigenvalue error against the Rayleigh bound with `D = |2 − 4| = 2`: at step 2, `sin² = t²/(1 + t²) = (1/16)/(17/16) = 1/17`, so `4 − rho = 2/17`, and `4 − 66/17 = 2/17`. Agreed.

A program confirms the table and extends it:

<!-- run:076-24 -->
```python
from fractions import Fraction

A = [[3, 1],
     [1, 3]]
x = [1, 0]
print(" k  direction      Rayleigh quotient   4 - quotient   tangent to (1, 1)")
for k in range(5):
    Ax = [A[0][0] * x[0] + A[0][1] * x[1], A[1][0] * x[0] + A[1][1] * x[1]]
    rho = Fraction(x[0] * Ax[0] + x[1] * Ax[1], x[0] * x[0] + x[1] * x[1])
    tangent = Fraction(abs(x[0] - x[1]), x[0] + x[1])
    print(f"{k:2d}  {str(tuple(x)):<13}  {str(rho):>17}   {str(4 - rho):>12}   {tangent}")
    x = Ax
```
<!-- out:076-24 -->
```text
 k  direction      Rayleigh quotient   4 - quotient   tangent to (1, 1)
 0  (1, 0)                         3              1   1
 1  (3, 1)                      18/5            2/5   1/2
 2  (10, 6)                    66/17           2/17   1/4
 3  (36, 28)                  258/65           2/65   1/8
 4  (136, 120)              1026/257          2/257   1/16
```

### Problem 2 (by hand, one shifted solve)

For the same `A = [[3, 1], [1, 3]]` and the start `(1, 0)`, do one step of inverse iteration with the shift `sigma = 7/2`. Give the solution, its tangent to the line through `(1, 1)`, and check the tangent against the predicted ratio.

**Worked solution.**

1. `M = A − (7/2) I = [[3 − 7/2, 1], [1, 3 − 7/2]] = [[−1/2, 1], [1, −1/2]]`.
2. Equations: `−(1/2) y_1 + y_2 = 1` and `y_1 − (1/2) y_2 = 0`.
3. From the second: `y_1 = y_2/2`.
4. Substitute: `−y_2/4 + y_2 = 1`, so `(3/4) y_2 = 1`, so `y_2 = 4/3`.
5. `y_1 = 2/3`. Solution `(2/3, 4/3)`, a multiple of `(1, 2)`.
6. Check: `−(1/2)(2/3) + 4/3 = −1/3 + 4/3 = 1` and `2/3 − (1/2)(4/3) = 0`.
7. Tangent: `|1 − 2|/|1 + 2| = 1/3`.
8. Predicted ratio: distance from `7/2` to 4 is `1/2`; to 2 is `3/2`; ratio `1/3`. The start's tangent is 1, so one step gives `1/3`. Agreed.
9. Compare: one power step gave `1/2`. The shift improved the ratio from `1/2` to `1/3`.

### Problem 3 (find and repair the error)

A student writes power iteration as `for k in range(700): x = A @ x` and then computes the Rayleigh quotient. The program prints `nan`. Find the error, explain the output, and repair it.

**Worked solution.** The loop never normalises. For `A = [[2, 1], [1, 2]]` the entries grow like `3^k`. The largest 64-bit float is about `1.8e308`, and `3^700` has 334 digits, so the entries overflow to `inf` ("infinity"). The Rayleigh quotient is then `inf/inf`, which is `nan` ("not a number").

<!-- run:076-25 -->
```python
import numpy as np

A = np.array([[2.0, 1.0],
              [1.0, 2.0]])

x = np.array([1.0, 0.0])
with np.errstate(over="ignore", invalid="ignore"):       # keep NumPy's overflow warnings off the screen
    for k in range(700):
        x = A @ x                                        # the error: no normalisation
    rho = (x @ A @ x) / (x @ x)
print("without normalising, after 700 steps: x =", x, " Rayleigh quotient =", rho)

x = np.array([1.0, 0.0])
for k in range(700):
    y = A @ x
    x = y / np.linalg.norm(y)                            # the repair: divide by the length every step
rho = (x @ A @ x) / (x @ x)
print("with normalising, after 700 steps:    x =", np.round(x, 6), " Rayleigh quotient =", round(float(rho), 12))
print("3^700 as an exact integer has", len(str(3 ** 700)), "digits; the largest float is about 1.8e308")
```
<!-- out:076-25 -->
```text
without normalising, after 700 steps: x = [inf inf]  Rayleigh quotient = nan
with normalising, after 700 steps:    x = [0.707107 0.707107]  Rayleigh quotient = 3.0
3^700 as an exact integer has 334 digits; the largest float is about 1.8e308
```

1. The first line shows `x = [inf inf]` and a quotient of `nan`.
2. The repair is to divide by the length at every step, shown in the second loop: the vector is `(0.707107, 0.707107)` and the quotient is `3.0`.
3. The third line gives the size of the exact integer: 334 digits, beyond the float range of about 308 digits.
4. `np.errstate(over="ignore", invalid="ignore")` is used only to keep NumPy's two warnings ("overflow encountered", "invalid value encountered") off the screen; in ordinary use those warnings are the first sign of this error.
5. How to notice it without the warnings: a Rayleigh quotient of a symmetric matrix must lie between its smallest and largest eigenvalue. `nan` does not.

### Problem 4 (explain aloud)

Explain to a colleague, in under a minute and without writing, why Rayleigh quotient iteration can fail when the current vector is as close to the target eigenvector as you like.

**Model answer.** "The Rayleigh quotient is a weighted mean of all the eigenvalues, with the squared coordinates as weights. If my target is in the middle of the spectrum, a little weight on an eigenvalue above it and a little weight on one below it can cancel exactly. Then the Rayleigh quotient equals the target eigenvalue exactly, while my vector is still not an eigenvector: its residual is not zero. Now the method asks me to solve with A minus that shift, and that matrix is singular, because the shift is an eigenvalue. There is no unique solution; in the following example there is no solution at all. The example is the diagonal matrix minus one, zero, one, with the vector a, one, a: the weights on minus one and plus one are equal, the quotient is zero for every a, and the middle equation reads zero times y equals a nonzero number. Making a smaller does not help. The cubic theorem is still true, because it assumes the step can be taken. For the smallest or the largest eigenvalue this cannot happen, because all the other eigenvalues are on one side and nothing can cancel."

Points the answer must contain: weighted mean; cancellation needs eigenvalues on both sides; the shift equals an eigenvalue so the matrix is singular; the residual is not zero so the pair cannot be accepted; the theorem's nonsingular-step hypothesis.

### Problem 5 (coding)

Write a function that estimates the largest eigenvalue of the Hessian of a logistic-regression loss using only Hessian–vector products, without building the Hessian. Check it against the eigenvalues of the full matrix on a problem small enough to build it.

**Background, derived step by step.** A binary label is `y_i` equal to 0 or 1. Put `z_i = x_i·w` and predict probability `p_i = 1/(1 + exp(−z_i))`. The probability assigned to the observed label is `p_i^y_i (1 − p_i)^(1 − y_i)`: it equals `p_i` for label 1 and `1 − p_i` for label 0. Its negative logarithm is `ell_i = −y_i log(p_i) − (1 − y_i)log(1 − p_i)`, by the product and power laws for logarithms.

1. Multiply the sigmoid's numerator and denominator by `exp(z_i)`: `p_i = exp(z_i)/(1 + exp(z_i))`.
2. Subtract from 1: `1 − p_i = 1/(1 + exp(z_i))`.
3. Take logarithms: `log(p_i) = z_i − log(1 + exp(z_i))` and `log(1 − p_i) = −log(1 + exp(z_i))`.
4. Substitute in the negative log probability: `ell_i = −y_i[z_i − log(1 + exp(z_i))] + (1 − y_i)log(1 + exp(z_i))`.
5. Distribute and collect the logarithm's coefficients: `ell_i = −y_i z_i + [y_i + (1 − y_i)]log(1 + exp(z_i)) = log(1 + exp(z_i)) − y_i z_i`.

**Say it aloud.** “Negative y log p minus one minus y times log one minus p.” By meaning: take the negative logarithm of the probability assigned to the label that occurred. For finite real `z_i`, both probabilities are positive, so these logarithms exist.

Differentiate with respect to `z_i`: `d ell_i/d z_i = exp(z_i)/(1 + exp(z_i)) − y_i = p_i − y_i`. Differentiate again: `d² ell_i/d z_i² = exp(z_i)/(1 + exp(z_i))² = p_i(1 − p_i)`. Since `z_i = x_i·w` is linear, the chain rule gives gradient `(p_i − y_i)x_i` and Hessian `p_i(1 − p_i)x_i x_iᵀ`, with `x_i` viewed as a column here. Average over the `n` observations: `H = (1/n)Σ_i p_i(1 − p_i)x_i x_iᵀ = Xᵀ D X/n`.

For inputs `X` (shape `n` by `d`), weights `w` and predicted probabilities `p_i = 1/(1 + exp(−x_i·w))`, the Hessian of the mean logistic loss is `H = Xᵀ D X / n`, where `D` is the diagonal matrix with entries `p_i(1 − p_i)`. The product `H v` can be computed from right to left as `Xᵀ (D (X v)) / n`: three cheap operations, and no `d` by `d` matrix.

**Worked solution.** NumPy, floats.

<!-- run:076-26 -->
```python
import numpy as np

rng = np.random.default_rng(1)
n, d = 200, 5
X = rng.standard_normal((n, d)) * np.array([3.0, 2.0, 1.0, 0.5, 0.2])   # features on different scales
w = rng.standard_normal(d) * 0.1
p = 1.0 / (1.0 + np.exp(-(X @ w)))            # predicted probabilities, shape (n,)
weights = p * (1.0 - p)                       # the diagonal of D, shape (n,)


def hessian_vector_product(v):
    """H v for the mean logistic loss, H = X^T D X / n, without building H."""
    Xv = X @ v                                # shape (n,)
    return X.T @ (weights * Xv) / n           # shape (d,)


v = rng.standard_normal(d)
v = v / np.linalg.norm(v)
products = 0
for k in range(1, 21):
    Hv = hessian_vector_product(v)
    products += 1
    rho = float(v @ Hv)
    residual = float(np.linalg.norm(Hv - rho * v))
    if k in (1, 2, 5, 10, 15, 20):
        print(f"product {k:2d}: Rayleigh quotient {rho:.8f}   residual norm {residual:.1e}")
    v = Hv / np.linalg.norm(Hv)

H = X.T @ (weights[:, None] * X) / n          # the full matrix, built only to check the answer
eigenvalues = np.linalg.eigvalsh(H)           # ascending order
print("eigenvalues of the full Hessian:", np.round(eigenvalues[::-1], 6))
print("ratio of the two largest:", round(float(eigenvalues[-2] / eigenvalues[-1]), 4))
print("strict contraction bound for the quadratic model with H fixed at w, 2 / lambda_max:", round(2 / float(eigenvalues[-1]), 4))
```
<!-- out:076-26 -->
```text
product  1: Rayleigh quotient 0.92407776   residual norm 8.0e-01
product  2: Rayleigh quotient 2.03213427   residual norm 6.1e-01
product  5: Rayleigh quotient 2.31621077   residual norm 2.4e-02
product 10: Rayleigh quotient 2.31657037   residual norm 8.3e-05
product 15: Rayleigh quotient 2.31657038   residual norm 2.9e-07
product 20: Rayleigh quotient 2.31657038   residual norm 1.0e-09
eigenvalues of the full Hessian: [2.31657  0.747838 0.264467 0.063504 0.009375]
ratio of the two largest: 0.3228
strict contraction bound for the quadratic model with H fixed at w, 2 / lambda_max: 0.8633
```

1. `X` has 200 rows and 5 columns; multiplying by `np.array([3.0, 2.0, 1.0, 0.5, 0.2])` scales each column differently (NumPy broadcasting: the vector of 5 numbers is applied to every row).
2. `weights = p * (1.0 - p)` is the diagonal of `D`, stored as a vector of shape `(200,)`.
3. `hessian_vector_product(v)` computes `X @ v` (shape `(200,)`), multiplies entry by entry by `weights`, and applies `X.T`, of shape `(5, 200)`, to that length-200 vector, producing shape `(5,)`, then divides by `n`. The matrix `H` is never formed.
4. The loop is power iteration: product, Rayleigh quotient, residual, normalise.
5. `H = X.T @ (weights[:, None] * X) / n` builds the full matrix for the check. `weights[:, None]` reshapes the vector to shape `(200, 1)` so that it scales the rows of `X`.
6. `np.linalg.eigvalsh(H)` returns the eigenvalues in ascending order (source 9); `[::-1]` reverses them for printing.
7. The final bound concerns a quadratic model with the displayed `H(w)` held fixed. Logistic loss itself is not quadratic: changing `w` changes `p`, `D` and generally `H`. This one measurement is not a global contraction bound for logistic training.
8. Read the output: after 10 products the estimate is `2.31657037`; the full Hessian's largest eigenvalue is `2.31657`. The residual falls by about a factor of 3 per product, and the printed ratio of the two largest eigenvalues is `0.3228`.

### Problem 6 (connects to machine learning)

A loss is `f(w) = (1/2) wᵀ H w` with `H = [[2, 1], [1, 2]]`. (a) Estimate the top eigenvalue of `H` by power iteration. (b) State the strict contraction interval for the learning rate and its upper boundary. (c) Run gradient descent from `w = (1, 0.5)` at 0.9, 1.0, 1.05 and 1.5 times that rate for 40 steps and explain each result.

**Worked solution.**

1. The gradient of `f` is `H w`. One gradient step is `w ← w − eta H w = (I − eta H) w`.
2. In eigen-coordinates the step multiplies the coordinate along an eigenvector with eigenvalue `lambda` by `1 − eta·lambda`. (This is the rule of [chapter 18, section 18.2](../../../tutorial/18_optimization_deep_dive.md).)
3. The coordinate shrinks when `|1 − eta·lambda| < 1`, that is when `0 < eta·lambda < 2`.
4. Both eigenvalues here are positive, so the condition can hold in every direction. The largest eigenvalue gives the smallest cap: `eta < 2/lambda_max = 2/3`.
5. Gradient descent is itself a power iteration, with the matrix `I − eta H`. When `eta` is above the cap, the multiplier of largest size is `1 − 3 eta < −1`, and the iterates grow along the top eigenvector of `H`, with alternating sign.

<!-- run:076-27 -->
```python
import numpy as np

H = np.array([[2.0, 1.0],
              [1.0, 2.0]])                    # Hessian of f(w) = 1/2 w^T H w; eigenvalues 3 and 1

# Use 12 normalized updates plus one final product for the Rayleigh quotient: 13 products.
v = np.array([1.0, 0.0])
for k in range(12):
    Hv = H @ v
    v = Hv / np.linalg.norm(Hv)
lam_max = float(v @ H @ v)
print(f"estimated top eigenvalue: {lam_max:.8f}   strict contraction bound 2/lambda_max: {2 / lam_max:.6f}")


def loss_after(learning_rate, steps=40):
    w = np.array([1.0, 0.5])
    for k in range(steps):
        w = w - learning_rate * (H @ w)       # gradient of f is H w
    return 0.5 * float(w @ H @ w)


print(f"start loss: {0.5 * float(np.array([1.0, 0.5]) @ H @ np.array([1.0, 0.5])):.4f}")
for factor in (0.9, 1.0, 1.05, 1.5):
    lr = factor * 2 / 3
    print(f"learning rate {lr:.4f} ≈ {factor:4.2f} * 2/3: loss after 40 steps {loss_after(lr):.6e}"
          f"   top multiplier 1 - 3*lr = {1 - 3 * lr:+.3f}")
```
<!-- out:076-27 -->
```text
estimated top eigenvalue: 3.00000000   strict contraction bound 2/lambda_max: 0.666667
start loss: 1.7500
learning rate 0.6000 ≈ 0.90 * 2/3: loss after 40 steps 2.981554e-08   top multiplier 1 - 3*lr = -0.800
learning rate 0.6667 ≈ 1.00 * 2/3: loss after 40 steps 1.687500e+00   top multiplier 1 - 3*lr = -1.000
learning rate 0.7000 ≈ 1.05 * 2/3: loss after 40 steps 3.456675e+03   top multiplier 1 - 3*lr = -1.100
learning rate 1.0000 ≈ 1.50 * 2/3: loss after 40 steps 2.040062e+24   top multiplier 1 - 3*lr = -2.000
```

6. Read the output. Twelve normalised updates and one final Hessian product give the displayed estimate `lambda_max = 3.00000000`: thirteen products in total. The cap prints as `0.666667`.
7. At 0.9 of the cap (`eta = 0.6`) the top multiplier is `−0.8`: the loss falls from `1.75` to `3.0e-08`.
8. At the cap the top multiplier is exactly `−1`: the top coordinate flips sign for ever and never shrinks; the other coordinate (multiplier `1 − 2/3 = 1/3`) dies out. The loss stalls at `1.6875`, which is the loss of the top coordinate alone: the start's top coordinate is `(1 + 0.5)/sqrt(2)`, and `(1/2)·3·(1.5²/2) = 1.6875`.
9. At 1.05 of the cap the multiplier is `−1.1`: the loss grows to `3.5e+03`. At 1.5 of the cap it is `−2`: the loss is `2.0e+24`.

**Picture.** Three curves of loss against gradient step on a log axis: 0.9 of the cap (blue circles, falling in a straight line), exactly the cap (orange squares, flat), 1.05 of the cap (red triangles, rising in a straight line). Conclude: for this positive-definite quadratic, the top Hessian eigenvalue decides between the three behaviours. A negative eigenvalue would produce an expanding direction at every positive learning rate.

![Loss against gradient-descent step on a log axis for three learning rates: falling below the cap two over lambda max, flat at the cap, and rising above it](../../figures/076_lr_stability.png)

### Problem 7 (hard: a tiny starting component)

`A = diag(5, 2)`. The start is `(epsilon, 1)` with `epsilon = 10^−6`. How many power-iteration steps are needed before the tangent to the first eigenline is at most `10^−3`? Compare with the start `(1, 1)`.

**Worked solution.**

1. After `k` multiplications the vector is `(5^k epsilon, 2^k)`. (Diagonal matrix: each entry is multiplied by its own diagonal value.)
2. Tangent to the first line: unwanted over wanted, `t_k = 2^k/(5^k epsilon) = (2/5)^k/epsilon`.
3. Requirement: `(2/5)^k/epsilon ≤ 10^−3`, that is `(2/5)^k ≤ 10^−3·10^−6 = 10^−9`.
4. Take natural logarithms. Because `log(2/5)` is negative, dividing by it reverses the inequality: `k ≥ log(10^−9)/log(2/5) ≈ (−20.723)/(−0.9163) ≈ 22.62`.
5. `k` is a whole number: `k = 23`.
6. Check: `(0.4)^22 ≈ 1.76·10^−9`, which is above `10^−9` (not enough); `(0.4)^23 ≈ 7.04·10^−10`, which is below (enough).
7. For the start `(1, 1)`: `(2/5)^k ≤ 10^−3` gives `k ≥ 6.908/0.9163 ≈ 7.54`, so `k = 8`.
8. The two stopping counts differ by `23 − 8 = 15` steps. Their unrounded thresholds differ by `log(10^6)/log(5/2) ≈ 15.07765`. This is a different question from amplifying `10^−6` to at least 1: that takes `ceil(15.07765) = 16` steps. Exact fraction arithmetic gives `10^−6 (5/2)^15 ≈ 0.931323 < 1` and `10^−6 (5/2)^16 ≈ 2.328306 > 1`.
9. The lesson's point: the ratio `2/5` alone does not give the step count. The start matters, through `t_0 = 1/epsilon`. This is exercise 4 of the original text with numbers, and it is the exact-arithmetic version of the float run in the failure-cases part, where rounding supplied an `epsilon` near `10^−16`.

## Notebook

The companion notebook is [pq076_power_inverse_and_rayleigh_quotient_iteration.ipynb](../../../notebooks/prereq_steps/pq076_power_inverse_and_rayleigh_quotient_iteration.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the 2 by 2 matrix and the start of the hand table, the number of steps, the eigenvalues of the tie and near-tie examples, the fixed shift, the start of Rayleigh quotient iteration, and the learning-rate factors. It draws this lesson's figures live from your numbers, adds a plot of error against step that you can change, and repeats the Hessian–vector-product idea with NumPy only. It ends with five "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq076_power_inverse_and_rayleigh_quotient_iteration.py`.

## Sources

The source list records the original checks dated 2026-12-08. This second repair reopened sources 5 and 13 for the claims it changed; its disposition records the supporting phrases. The other source checks below remain historical records.

**Primary sources**

1. Yann LeCun, Patrice Y. Simard and Barak Pearlmutter, "Automatic Learning Rate Maximization by On-Line Estimation of the Hessian's Eigenvectors", *Advances in Neural Information Processing Systems 5* (NIPS 1992), pages 156–163, <https://proceedings.neurips.cc/paper/1992/hash/30bb3825e8f631cc6075c0f87bb4978c-Abstract.html>, accessed 2026-12-08. Section 4 names "the Taylor expansion", "the power method" and "the running average"; gives the product of the Hessian with a vector from a difference of two gradients; states that the power method "is slow if good accuracy is required, but a good estimate of the eigenvalue can be obtained with a very small number of iterations (typically about 10)"; and has the footnote "largest in absolute value, not largest algebraically". Used in "Why a researcher cares" of the power section and of the Rayleigh section.
2. Barak A. Pearlmutter, "Fast Exact Multiplication by the Hessian", to appear in *Neural Computation* (manuscript dated June 9, 1993), <https://www.bcl.hamilton.ie/~barak/papers/nc-hessian.pdf>, accessed 2026-12-08. The abstract derives "an exact and numerically stable procedure" for the product of the Hessian with a vector "which takes about as much computation, and is about as local, as a gradient evaluation"; section 5.1 lists finding the largest eigenvalues and eigenvectors with "variants of the power method" as an application. Used for the Hessian–vector product in snippet 076-07.
3. Takeru Miyato, Toshiki Kataoka, Masanori Koyama and Yuichi Yoshida, "Spectral Normalization for Generative Adversarial Networks", ICLR 2018, arXiv:1802.05957, <https://arxiv.org/abs/1802.05957>, accessed 2026-12-08. Section 2.1: "we can use the power iteration method to estimate" the spectral norm; appendix A gives the update of the two vectors (equation 18), the estimate (equation 19) and the hypotheses "no multiplicity in the dominant singular values" and a start "not orthogonal to the first left singular vectors". Used in the power section (snippet 076-08) and in the failure-cases part.
4. Jeremy M. Cohen, Simran Kaur, Yuanzhi Li, J. Zico Kolter and Ameet Talwalkar, "Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability", arXiv:2103.00065, <https://arxiv.org/abs/2103.00065>, accessed 2026-12-08. The abstract states that in this regime "the maximum eigenvalue of the training loss Hessian hovers just above" the value 2 divided by the step size. Used in "Why a researcher cares" of the power section. (Only the abstract was read; how that paper computes the eigenvalue is not claimed here.)
5. PyTorch documentation (version 2.15), "torch.nn.utils.parametrizations.spectral_norm", <https://docs.pytorch.org/docs/2.15/generated/torch.nn.utils.parametrizations.spectral_norm.html>, accessed 2026-12-08. The training-mode note says updates occur “whenever the tensor is accessed with the module on training mode”; `n_power_iterations` defaults to 1. Reopened for this second repair, dated 2026-12-08. Used in the power section.
6. PyTorch documentation (version 2.15), "torch.autograd.grad", <https://docs.pytorch.org/docs/2.15/generated/torch.autograd.grad.html>, accessed 2026-12-08. `create_graph`: "If True, graph of the derivative will be constructed, allowing to compute higher order derivative products." Used in snippet 076-07. PyTorch 2.15.0 is the version installed here.
7. NumPy Developers, "numpy.linalg.solve", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.solve.html>, accessed 2026-12-08. Computes the solution of a full-rank square linear system; raises `LinAlgError` "If a is singular or not square". Used in snippets 076-15, 076-16, 076-19, 076-20 and 076-21.
8. NumPy Developers, "numpy.vdot", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.vdot.html>, accessed 2026-12-08. "if the first argument is complex, it is replaced by its complex conjugate in the dot product calculation." Used in snippet 076-13.
9. NumPy Developers, "numpy.linalg.eigvalsh" and "numpy.linalg.eigh", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html> and <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html>, accessed 2026-12-08. Both return "The eigenvalues in ascending order, each repeated according to its multiplicity." Used in snippet 076-26 and in the figure script.
10. NumPy Developers, "numpy.linalg.norm", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html>, accessed 2026-12-08. With the default `ord=None` the result is the 2-norm for a vector and the Frobenius norm for a matrix. Used in snippet 076-06 and wherever a vector is normalised.
11. NumPy Developers, "numpy.linalg.cond", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.cond.html>, accessed 2026-12-08. The default `p=None` is the "2-norm, computed directly using the SVD". Used in snippet 076-16.
12. NumPy Developers, "numpy.linalg.svd", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html>, accessed 2026-12-08. The singular values are returned "sorted in descending order". Used in snippet 076-08.
13. SciPy documentation (v1.18.0 manual; SciPy 1.18.1 is installed here), "scipy.sparse.linalg.eigsh", <https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.eigsh.html>, accessed 2026-12-08. `sigma` requests eigenvalues near the shift. The shifted solve may run “via an iterative solver if either A or M is a general linear operator.” Reopened for this second repair, dated 2026-12-08. Used in the inverse-iteration cost discussion and research checklist.
14. Python Software Foundation, "fractions — Rational numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/fractions.html>, accessed 2026-12-08. `Fraction(numerator, denominator)`: "If denominator is zero, it raises a ZeroDivisionError." Used in every exact snippet and for the error in snippet 076-19.
15. Python Software Foundation, "math — Mathematical functions", Python 3.13 documentation, <https://docs.python.org/3.13/library/math.html>, accessed 2026-12-08. `math.hypot` ("Return the Euclidean norm"), `math.atan2`, `math.acos`, and the note that the implementation raises `ValueError` "for invalid operations like sqrt(-1.0)". Used in snippets 076-04, 076-06 and 076-09. That `math.acos(1.0000000000000002)` raises `ValueError` was confirmed by running it here.

16. PyTorch documentation (version 2.15), "torch.set_default_dtype", <https://docs.pytorch.org/docs/2.15/generated/torch.set_default_dtype.html>, opened 2026-12-08 in this repair. "Sets the default floating point dtype to d." Used for the dtype explanation of snippet 076-07.

**Secondary sources to expand with**

- Lloyd N. Trefethen and David Bau III, *Numerical Linear Algebra*, SIAM, 1997 (book page: <https://people.maths.ox.ac.uk/trefethen/text.html>): the standard graduate text for this lesson's three iterations and for the Lanczos and Arnoldi iterations named in the investigation. Only the book's web page was opened, not the chapters.
- Wikipedia, "Power iteration", <https://en.wikipedia.org/wiki/Power_iteration>: states the two hypotheses (a dominant eigenvalue "strictly greater in magnitude", a start with a nonzero component), the geometric rate with the ratio of the two largest sizes, and the use for PageRank.
- Wikipedia, "Inverse iteration", <https://en.wikipedia.org/wiki/Inverse_iteration>: the shifted step and its rate in terms of the closest and second closest eigenvalue.
- Wikipedia, "Rayleigh quotient iteration", <https://en.wikipedia.org/wiki/Rayleigh_quotient_iteration>: the algorithm and the statement that it "converges cubically for Hermitian or symmetric matrices" near an eigenvector.
- Zhewei Yao, Amir Gholami, Kurt Keutzer and Michael Mahoney, "PyHessian: Neural Networks Through the Lens of the Hessian", arXiv:1912.07145, <https://arxiv.org/abs/1912.07145>: a software framework whose abstract says it "enables fast computations of the top Hessian eigenvalues"; a place to see these measurements on real networks. Only the abstract was read.

**Unverified**

- The statement that Lanczos and Arnoldi iterations are the usual choice when the ratio is near 1 is given as a pointer for further reading, from general knowledge of the field; no page stating it was opened today.
- The original text's links to the staging acceptance record and to earlier lessons were left as they are and were not re-audited.
