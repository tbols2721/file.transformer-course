# 066 Complex roots, factorization, and eigenvalues

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each content section is followed by a "Step by step" part that slows it down: how to say each formula, how to think about it, the arithmetic by hand with no step skipped, the same thing in Python line by line, and a picture. Run every snippet yourself. Each snippet is a complete program: paste it into a new file, run it, and compare your output with the output printed under it. The added parts start complex numbers again from zero (a point in the plane, addition as arrows, multiplication as "multiply the lengths, add the angles"), so [lesson 018](../02_algebra/018_complex_numbers_and_rotations.md) is a help and not a requirement for them. One polynomial, `p(z) = 2z³ − 7z + 4`, is carried through the existence proof. A quadratic and two cubics are factored completely by hand. The last added parts find the eigenvalues of a rotation matrix by hand and show, by iterating and plotting, why complex eigenvalues of a real recurrence mean oscillation.

## Prerequisites

Read [018 on complex numbers](../02_algebra/018_complex_numbers_and_rotations.md), [025 on bases and nullspaces](../03_linear_algebra/025_spaces_bases_rank_and_nullspace.md), [026 on eigenvalues](../03_linear_algebra/026_determinants_and_eigenvalues.md), [037 on completeness and subsequences](../05_calculus/037_real_numbers_sequences_and_completeness.md), [038 on continuity](../05_calculus/038_limits_and_continuity.md), [047 on finite-dimensional subsequences](../05_calculus/047_hessians_extrema_and_the_spectral_theorem.md), and [065 on determinants](065_determinants_from_multilinearity.md). The code uses finite lists, loops, functions, permutations, and exact `Fraction` arithmetic from the Python sequence.

We assume the real-number completeness axiom already used in analysis. We use the sine/cosine and polar representation established earlier. We do not assume that a general complex polynomial has a root, that every matrix diagonalizes, or that a numerical root finder succeeds. Those are different claims, and the first is what we must now prove.

## Learning goals

Prove that every nonconstant complex polynomial has a complex root. Deduce complete factorization with multiplicities and the uniqueness of its root multiset. Prove conjugate pairing for real coefficients. Apply these results to the characteristic polynomial to justify eigenvalue existence, the trace sum, and the determinant product, including for matrices that cannot be diagonalized. Explain what a small polynomial residual establishes and what information is still needed to interpret it.

## Mental model

Think of a polynomial as taking each point of the complex plane to another point. The real number `|p(z)|` measures the output's distance from zero. Far enough from the origin, the highest power forces this distance to grow. Somewhere in the remaining bounded region it attains a smallest value. We then show that a positive smallest value is impossible: an appropriately chosen small input displacement makes the output distance smaller.

This picture supplies a proof strategy, not an optimization algorithm. A finite grid can miss the minimizing point; a local iteration can fail; and a flat-looking numerical plot cannot decide whether an exact value is zero. The proof needs a precise growth estimate, an attained minimum, and a strict local decrease with an explicit remainder bound.

The logical order is:

```text
complex arithmetic + real completeness
  → growth outside a disk + minimum attained within a disk
  → a nonzero value cannot be a local minimum of polynomial modulus
  → a root exists
  → division by a linear factor → full factorization
  → characteristic-polynomial roots → eigenvalue identities.
```

## Speaking the language

| Term or notation | Spoken reading | Meaning here |
| --- | --- | --- |
| `p(z)=Σ_(j=0)^n a_j z^j` | “p of z is the sum of a sub j times z to j” | A finite polynomial; `a_n≠0` when its degree is n. |
| leading coefficient | “coefficient of the highest nonzero power” | The scalar a_n; a polynomial is monic when a_n=1. |
| root or zero | “alpha is a root of p” | `p(alpha)=0` exactly. |
| `|p(z)|` | “the modulus of p of z” | A nonnegative real output distance, not an order comparison between complex values. |
| multiplicity m | “alpha is a root of multiplicity m” | `p(z)=(z−alpha)^m q(z)`, where `q(alpha)≠0`. |
| multiset | “a collection retaining repetitions” | Roots counted with their multiplicities rather than only distinct values. |
| `χ_A(t)` | “chi sub A of t” | Our characteristic-polynomial convention is `det(tI−A)`. |
| `tr(A)` | “trace of A” | The sum of diagonal entries. |
| algebraic multiplicity | “multiplicity as a root” | Multiplicity in χ_A. |
| geometric multiplicity | “dimension of the eigenspace” | The dimension of `ker(A−lambda I)` over the chosen scalar field. |

**Read the notation.** The kernel, also called the nullspace, is `ker(B) = {v : Bv = 0}`. Thus `ker(A − λI)` contains exactly the vectors satisfying `Av = λv`, including zero. Its dimension counts independent eigenvector directions, as in lesson 025.

The **zero polynomial** has every coefficient zero and vanishes everywhere. It has no degree under our convention and is excluded from finite root counts. A nonzero constant has degree zero and has no roots. Both cases must be separated from a positive-degree polynomial.

## Complex size and continuity supply the estimates

Identify `z=x+iy` with `(x,y)`. Complex multiplication and addition are finite real coordinate expressions, so they are continuous by the limit laws. The modulus satisfies `|uv|=|u||v|`, the triangle inequality `|u+v|≤|u|+|v|`, and the reverse triangle inequality `||u|−|v||≤|u−v|`. The triangle inequality is the Euclidean one in two real coordinates, proved from Cauchy–Schwarz; the reverse inequality follows by applying it to `u=(u−v)+v` and interchanging u,v.

A polynomial is a finite sum of finite products, so p is continuous. The reverse triangle inequality then makes `|p|` continuous. This argument uses no differentiability with respect to a complex variable.

We also need only a very special root construction before proving the general theorem. For any nonzero b and positive integer k, a unit complex number u can be chosen so that `b u^k=−|b|`. Write `b=|b| cis(theta)`, with `cis(theta)=cos(theta)+i sin(theta)`. Set `u=cis((pi−theta)/k)`. The angle-addition law gives `u^k=cis(pi−theta)`, so the required product is `|b| cis(pi)=−|b|`. This constructs one direction; it does not assume general polynomial factorization.

### Step by step: complex numbers from zero, drawn, computed by hand and in Python

The section above uses complex numbers as a finished tool. This part builds the tool again from nothing, one idea at a time, because every later step of the lesson (the growth bound, the direction of decrease, the factorization, the eigenvalues of a rotation) is an application of four facts:

1. a complex number is a point in a plane;
2. adding two of them places arrows tip to tail;
3. multiplying two of them multiplies their lengths and adds their angles;
4. the length of a sum is at most the sum of the lengths (the triangle inequality).

#### Idea 1: why a new kind of number is needed, and what it is

**How to think about it.** Start with a question that real numbers cannot answer. Which number x has `x² = −1`? A positive number times itself is positive. A negative number times itself is positive. Zero times zero is zero. So no real number has square −1. The real number line has no room for the answer.

The repair is to add a second direction. A **complex number** is a pair of real numbers `(a, b)`, written `a + bi`. The first number a is the **real part**. The second number b is the **imaginary part** (the word is historical; b is an ordinary real number). The symbol `i` stands for the pair `(0, 1)`: zero steps along the old number line and one step in the new direction. Arithmetic follows two rules:

- add and subtract part by part: `(a + bi) + (c + di) = (a + c) + (b + d)i`;
- multiply with the ordinary distributive law, and replace `i²` by `−1` every time it appears.

Nothing else is added. Every real number a is the complex number `a + 0i`, so the reals are still there, as the horizontal axis.

The set of all complex numbers is written `C`. The set of real numbers is written `R`.

**Say it aloud.**

- `a + bi`: "a plus b i".
- `z = 3 + 2i`: "z equals three plus two i".
- `Re(z)` and `Im(z)`: "the real part of z" and "the imaginary part of z". For `z = 3 + 2i` the imaginary part is the real number 2, not `2i`.
- `i² = −1`: "i squared equals minus one".
- `z ∈ C`: "z is in C" or "z is a complex number".

Python writes `i` as `j` (an engineering habit, because `i` often means electric current). `3 + 2j` in Python is the number `3 + 2i` on paper. Say "three plus two j" when reading code and "three plus two i" when reading mathematics; they are the same number.

**By hand, every step.** Take `z = 3 + 2i` and `w = 1 − 4i`.

1. Sum, real parts: `3 + 1 = 4`.
2. Sum, imaginary parts: `2 + (−4) = −2`.
3. So `z + w = 4 − 2i`.
4. Difference, real parts: `3 − 1 = 2`.
5. Difference, imaginary parts: `2 − (−4) = 6`.
6. So `z − w = 2 + 6i`.

Now a product. Take `z = 1 + 2i` and `w = 3 + i` (these two are used in the picture below).

1. Distribute: `(1 + 2i)(3 + i) = 1 × 3 + 1 × i + 2i × 3 + 2i × i`.
2. Compute each of the four pieces: `3`, `i`, `6i`, `2i²`.
3. Replace `i²` by `−1` in the last piece: `2i² = 2 × (−1) = −2`.
4. Collect the pieces with no `i`: `3 + (−2) = 1`.
5. Collect the pieces with `i`: `i + 6i = 7i`.
6. So `(1 + 2i)(3 + i) = 1 + 7i`.

Check by a second route, the general formula `(a + bi)(c + di) = (ac − bd) + (ad + bc)i`: `ac − bd = 1 × 3 − 2 × 1 = 1`, and `ad + bc = 1 × 1 + 2 × 3 = 7`. The same `1 + 7i`.

Finally the square of `i` itself, as a product of pairs: `i × i = (0 + 1i)(0 + 1i) = (0 × 0 − 1 × 1) + (0 × 1 + 1 × 0)i = −1 + 0i = −1`. The number with square −1 now exists, and it is the point `(0, 1)`.

#### Idea 2: conjugate and modulus

**How to think about it.** Two more operations appear in every estimate of this lesson.

The **conjugate** of `z = a + bi` is `a − bi`: the same real part, the imaginary part with its sign flipped. In the plane this is the mirror image in the horizontal axis. The lesson writes it `conj(z)`; many books write a bar over z.

The **modulus** of `z = a + bi` is `|z| = √(a² + b²)`. It is the distance from the point `(a, b)` to the origin, by the Pythagorean theorem. It is a nonnegative real number. It is zero only for `z = 0`.

The two are tied together by one multiplication:

```text
z × conj(z) = (a + bi)(a − bi) = a² − abi + abi − b²i² = a² + b² = |z|².
```

The two middle terms cancel, and `−b²i²` becomes `+b²`. So a complex number times its conjugate is a nonnegative real number, the square of the modulus.

**Say it aloud.**

- `conj(z)`: "the conjugate of z" or "z conjugate" or "z bar".
- `|z|`: "the modulus of z". "The absolute value of z" and "the size of z" are also used. For a real number it agrees with the ordinary absolute value: `|−5 + 0i| = √25 = 5`.
- `|z|² = z conj(z)`: "the modulus of z squared equals z times z conjugate".

A warning that the lesson's vocabulary table also gives: there is no "greater than" between two complex numbers. `3 + 2i < 1 − 4i` has no meaning. Only their moduli, which are real, can be compared. When this lesson says a polynomial value is "small", it always means its modulus is small.

**By hand, every step.** For `z = 3 + 2i`:

1. Conjugate: flip the sign of the imaginary part: `conj(z) = 3 − 2i`.
2. Modulus squared: `3² + 2² = 9 + 4 = 13`.
3. Modulus: `√13 ≈ 3.6056`.
4. Check with the product: `(3 + 2i)(3 − 2i) = 9 − 6i + 6i − 4i² = 9 + 4 = 13`. The same 13.

For `3 − 4i`: `3² + (−4)² = 9 + 16 = 25`, so the modulus is exactly 5.

**In Python, line by line.** Python has complex numbers built in. The type is `complex`, and it stores two floats.

<!-- run:066-01 -->
```python
z = 3 + 2j
w = 1 - 4j
print("z =", z, "  real part", z.real, "  imaginary part", z.imag)
print("w =", w, "  real part", w.real, "  imaginary part", w.imag)
total = z + w
print("z + w =", total)
print("by coordinates:", (z.real + w.real, z.imag + w.imag))
print("z - w =", z - w)
print("conjugate of z:", z.conjugate())
print("modulus of z:", abs(z), "  squared:", z.real ** 2 + z.imag ** 2, "  z times its conjugate:", z * z.conjugate())
print("modulus of 3 - 4j:", abs(3 - 4j))
print("type of z:", type(z).__name__)
```
<!-- out:066-01 -->
```text
z = (3+2j)   real part 3.0   imaginary part 2.0
w = (1-4j)   real part 1.0   imaginary part -4.0
z + w = (4-2j)
by coordinates: (4.0, -2.0)
z - w = (2+6j)
conjugate of z: (3-2j)
modulus of z: 3.605551275463989   squared: 13.0   z times its conjugate: (13+0j)
modulus of 3 - 4j: 5.0
type of z: complex
```

- Line 1: `3 + 2j` is a complex literal. `2j` alone is the number `2i`. There must be a digit before the `j`: write `1j` for i, because a bare `j` would be read as a variable name.
- Line 3: `.real` and `.imag` are the two stored parts. Both are floats (`3.0`, `2.0`) even though the literal used integers.
- Lines 5 to 7: `+` adds part by part. The printed pair `(4.0, -2.0)` is the same sum done on the coordinates by hand.
- Line 9: `.conjugate()` is a method call, so it needs the parentheses.
- Line 10: the built-in `abs` gives the modulus. `abs(z)` printed `3.605551275463989`, which is √13. The product `z * z.conjugate()` printed `(13+0j)`: a complex number whose imaginary part is zero. Python does not turn it back into a float on its own.
- Line 12: `type(z).__name__` printed `complex`.

**Common mistake.** Writing `|a + bi| = a + b`, or `√(a² − b²)`, or `√(a² + (bi)²)`. The modulus uses the two real numbers a and b and adds their squares: `|3 + 4i| = √(9 + 16) = 5`, not 7 and not `√(9 − 16)`. A second frequent slip: squaring a complex number to get its size. `z² = (3 + 2i)² = 9 + 12i − 4 = 5 + 12i` is another complex number. The size squared is `z × conj(z) = 13`.

#### Idea 3: the picture, and addition as arrows

**Picture.** Draw two perpendicular axes. The horizontal one is the real axis; the vertical one is the imaginary axis. The number `a + bi` is the point a units to the right and b units up. Draw an arrow from the origin to that point. This drawing is called the **complex plane**.

![Two panels. Left: arrows from the origin for z = 1 + 2i and w = 3 + i, a copy of each placed at the tip of the other, and the sum 4 + 3i as the diagonal of the parallelogram. Right: the same z and w with their angles marked, and the product 1 + 7i, whose length is the product of the two lengths and whose angle is the sum of the two angles.](../../figures/066_complex_plane.png)

What to look at in the left panel. The solid arrow is `z = 1 + 2i`: one unit right, two up. The dashed arrow is `w = 3 + i`: three right, one up. The thin dashed arrow is a copy of w moved so that it starts at the tip of z. It ends at `(1 + 3, 2 + 1) = (4, 3)`. The thin solid arrow is a copy of z started at the tip of w; it ends at the same point. The dash-dot arrow from the origin to that common end is the sum `z + w = 4 + 3i`. Addition of complex numbers is the tip-to-tail addition of arrows, the same picture as vector addition in the plane. The right panel is explained under Idea 4.

**How to think about it.** Because addition is tip-to-tail, three arrows `u`, `v` and `u + v` form a triangle. One side of a triangle is never longer than the other two sides together. That single geometric sentence is the **triangle inequality**:

```text
|u + v| ≤ |u| + |v|.
```

The lesson's proof of the growth bound and its proof of the strict decrease both consist of applying this inequality to a sum and keeping track of which terms are large.

The **reverse triangle inequality** is the same fact read from another side: one side of a triangle is at least the difference of the other two. In symbols, `||u| − |v|| ≤ |u − v|`. The section above derives it in one line; here is that line slowly. Write `u = (u − v) + v`. Apply the triangle inequality to this sum: `|u| ≤ |u − v| + |v|`. Subtract `|v|`: `|u| − |v| ≤ |u − v|`. Do the same with the roles of u and v exchanged: `|v| − |u| ≤ |v − u| = |u − v|`. The left sides are a number and its negative, and both are at most `|u − v|`, so the absolute value `||u| − |v||` is at most `|u − v|`.

The form of the reverse inequality that the lesson uses for sums is obtained by replacing v with −v: `|u + v| ≥ |u| − |v|`. Read it as "a sum is at least as long as the big arrow minus the small arrow". The worst case is when the small arrow points exactly backwards along the big one.

**Say it aloud.**

- `|u + v| ≤ |u| + |v|`: "the modulus of u plus v is at most the modulus of u plus the modulus of v". By meaning: "going directly is no longer than going by a detour."
- `|u + v| ≥ |u| − |v|`: "the modulus of u plus v is at least the modulus of u minus the modulus of v". By meaning: "adding a short arrow cannot shorten a long arrow by more than the short arrow's length."
- `|uv| = |u||v|`: "the modulus of a product is the product of the moduli".

**By hand, every step.** Take `u = 3 + 4i` and `v = 1 − 2i`.

1. `|u| = √(9 + 16) = 5`.
2. `|v| = √(1 + 4) = √5 ≈ 2.2361`.
3. `u + v = 4 + 2i`, so `|u + v| = √(16 + 4) = √20 ≈ 4.4721`.
4. Triangle inequality: is `4.4721 ≤ 5 + 2.2361 = 7.2361`? Yes.
5. Reverse form: is `4.4721 ≥ 5 − 2.2361 = 2.7639`? Yes.
6. Product rule: `uv = (3 + 4i)(1 − 2i) = 3 − 6i + 4i − 8i² = 11 − 2i`, so `|uv| = √(121 + 4) = √125 ≈ 11.1803`. And `|u||v| = 5 × √5 = √125`. Equal.

When does the triangle inequality become an equality? When the two nonzero arrows point the same way, or either arrow is zero. For `u = 3 + 4i` and `v = 6 + 8i = 2u`: `|u + v| = |9 + 12i| = 15 = 5 + 10`. When does the reverse form become an equality? For nonzero arrows, when they point in opposite directions **and** `|u| ≥ |v|`; it also holds when `v = 0`. For example, `u = 3 + 4i`, `v = −3 − 4i` gives `|u + v| = 0 = 5 − 5`. If instead `v = −6 − 8i`, the left side is 5 and the right side is −5: the inequality holds, but equality fails. In the symmetric form `|u + v| ≥ ||u| − |v||`, opposite nonzero directions give equality whichever arrow is longer; either zero arrow also gives equality.

**In Python, line by line.**

<!-- run:066-03 -->
```python
pairs = [(3 + 4j, 1 - 2j), (3 + 4j, 6 + 8j), (3 + 4j, -3 - 4j), (1j, 1)]
for u, v in pairs:
    left = abs(u + v)
    right = abs(u) + abs(v)
    gap = abs(abs(u) - abs(v))
    print(f"u = {u}, v = {v}: |u+v| = {left:.4f}, |u|+|v| = {right:.4f}, ||u|-|v|| = {gap:.4f}, "
          f"{gap:.4f} <= {left:.4f} <= {right:.4f}: {gap <= left + 1e-12 and left <= right + 1e-12}")
u, v = 3 + 4j, 1 - 2j
print("|u v| =", round(abs(u * v), 6), "  |u| |v| =", round(abs(u) * abs(v), 6))
```
<!-- out:066-03 -->
```text
u = (3+4j), v = (1-2j): |u+v| = 4.4721, |u|+|v| = 7.2361, ||u|-|v|| = 2.7639, 2.7639 <= 4.4721 <= 7.2361: True
u = (3+4j), v = (6+8j): |u+v| = 15.0000, |u|+|v| = 15.0000, ||u|-|v|| = 5.0000, 5.0000 <= 15.0000 <= 15.0000: True
u = (3+4j), v = (-3-4j): |u+v| = 0.0000, |u|+|v| = 10.0000, ||u|-|v|| = 0.0000, 0.0000 <= 0.0000 <= 10.0000: True
u = 1j, v = 1: |u+v| = 1.4142, |u|+|v| = 2.0000, ||u|-|v|| = 0.0000, 0.0000 <= 1.4142 <= 2.0000: True
|u v| = 11.18034   |u| |v| = 11.18034
```

- Line 1 lists four pairs: a generic pair, a pair pointing the same way, a pair pointing in opposite directions, and the perpendicular pair `i` and `1`.
- Lines 3 to 5 compute the three real numbers: the length of the sum, the sum of the lengths, and the absolute difference of the lengths.
- The `1e-12` in the comparison allows for the rounding of floats. Without it, the second line could report `False` if `15.000000000000002` had been produced on one side. A comparison of floats for "less than or equal" in a check like this should always leave such room.
- The second line of output shows equality on the right (`15.0000 <= 15.0000`), the third shows equality on the left (`0.0000 <= 0.0000`).
- The last line confirms `|uv| = |u||v|` for the pair worked by hand: `11.18034` both ways.

#### Idea 4: multiplication multiplies lengths and adds angles

**How to think about it.** A point in the plane can be described by "how far right, how far up" (a and b) or by "how far from the origin, in which direction" (a length r and an angle θ). The second description is the **polar form**. The angle is measured from the positive real axis, counterclockwise. It is called the **argument** or the **phase** of z. From [lesson 017](../02_algebra/017_trigonometry_and_radians.md): a point at distance r and angle θ has coordinates `(r cos θ, r sin θ)`. So

```text
z = r (cos θ + i sin θ) = r cis(θ),     r = |z|.
```

`cis(θ)` is the lesson's abbreviation for `cos θ + i sin θ`: the point on the circle of radius 1 at angle θ. Many texts write the same number as `e^(iθ)`; we use the `cis` form first and prove the angle-addition law next. The DFT part also places the equivalent exponential form beside it, using [lesson 018’s bridge](../02_algebra/018_complex_numbers_and_rotations.md#step-by-step-from-cisθ-to-eiθ).

Multiply two numbers of modulus 1:

```text
cis(α) × cis(β) = (cos α + i sin α)(cos β + i sin β)
                = (cos α cos β − sin α sin β) + i (cos α sin β + sin α cos β)
                = cos(α + β) + i sin(α + β)
                = cis(α + β).
```

The second line is the product rule from Idea 1. The third line is the pair of angle-addition formulas for cosine and sine from lesson 017. So multiplying two points on the unit circle adds their angles. For general numbers the lengths come along as ordinary positive factors:

```text
(r cis α)(s cis β) = (r s) cis(α + β).
```

**Multiply the lengths, add the angles.** That is the whole geometric content of complex multiplication.

Three consequences are used again and again.

- **Multiplying by i is a quarter turn.** `i = cis(90°)` has length 1 and angle 90°. So `i z` has the same length as z and an angle 90° larger. Two quarter turns make a half turn, which is multiplication by −1. That is the geometric reason for `i² = −1`.
- **Powers.** `(r cis θ)^k = r^k cis(kθ)`: the length is raised to the power, the angle is multiplied by k. (Apply the product rule k − 1 times. This is De Moivre's formula from lesson 018.)
- **Multiplying by a number of modulus 1 is a pure rotation.** Lengths are multiplied by 1. This is why the lesson's direction u is always chosen with `|u| = 1`.

**Say it aloud.**

- `z = r cis(θ)`: "z equals r cis theta", where "cis" is pronounced "sis". By meaning: "z is at distance r from zero, in the direction theta."
- `arg(z)`: "the argument of z" or "the angle of z" or "the phase of z".
- `(r cis α)(s cis β) = rs cis(α + β)`: "the product has modulus r s and angle alpha plus beta". The spoken shortcut is "multiply the lengths, add the angles".
- `u^k = cis(kθ)` for `u = cis(θ)`: "u to the k is at k times the angle".

**By hand, every step.** Take the two numbers of the picture, `z = 1 + 2i` and `w = 3 + i`. Their product was found above by distributing: `1 + 7i`. Now find it a second way, through lengths and angles.

1. `|z| = √(1 + 4) = √5 ≈ 2.2361`.
2. Angle of z: the point is 1 right and 2 up, so `tan θ = 2/1` and θ is in the first quadrant: `θ ≈ 63.4349°`.
3. `|w| = √(9 + 1) = √10 ≈ 3.1623`.
4. Angle of w: 3 right and 1 up, `tan = 1/3`, first quadrant: `≈ 18.4349°`.
5. Multiply the lengths: `√5 × √10 = √50 ≈ 7.0711`.
6. Add the unrounded angles, then round the result to four decimal places: `arg(z) + arg(w) ≈ 81.8699°`. Adding the already rounded inputs instead gives `63.4349° + 18.4349° = 81.8698°`. Rounding first changes the last digit.
7. Convert back: real part `7.0711 × cos(81.8699°) ≈ 7.0711 × 0.14142 ≈ 1.0000`; imaginary part `7.0711 × sin(81.8699°) ≈ 7.0711 × 0.98995 ≈ 7.0000`.
8. The product is `1 + 7i`, the same as before. Direct check of the length: `|1 + 7i| = √(1 + 49) = √50`. Equal.

Now multiply `z = 1 + 2i` by `i`.

1. By distributing: `i(1 + 2i) = i + 2i² = −2 + i`.
2. Length: `|−2 + i| = √(4 + 1) = √5`. Unchanged.
3. Angle: the point is 2 left and 1 up (second quadrant). Its angle is `180° − 26.5651° = 153.4349°`, which is `63.4349° + 90°`. A quarter turn.

Go back to the right panel of the picture. The three arcs near the origin are the three angles: 63.4° for z, 18.4° for w, and 81.9° for the product. The title of the panel carries the two computations: the product length (about 7.071, three decimal places) and the sum of the angles (about 81.9°, one decimal place), computed before rounding the inputs.

**In Python, line by line.** The module `cmath` ("complex math") in the standard library converts between the two descriptions.

<!-- run:066-02 -->
```python
import cmath
import math

z = 1 + 2j
w = 3 + 1j
product = z * w
print("z * w =", product)

r_z, angle_z = cmath.polar(z)
r_w, angle_w = cmath.polar(w)
r_p, angle_p = cmath.polar(product)
print("moduli:", round(r_z, 6), round(r_w, 6), " their product:", round(r_z * r_w, 6), " modulus of z*w:", round(r_p, 6))
print("angles in degrees:", round(math.degrees(angle_z), 4), round(math.degrees(angle_w), 4),
      " their sum:", round(math.degrees(angle_z + angle_w), 4), " angle of z*w:", round(math.degrees(angle_p), 4))
rebuilt = cmath.rect(r_z * r_w, angle_z + angle_w)
print("rebuilt from product of moduli and sum of angles:", complex(round(rebuilt.real, 9), round(rebuilt.imag, 9)))

print("multiplying by i:", 1j * z, " modulus", round(abs(1j * z), 6), " angle", round(math.degrees(cmath.phase(1j * z)), 4))
print("i squared:", 1j * 1j)
```
<!-- out:066-02 -->
```text
z * w = (1+7j)
moduli: 2.236068 3.162278  their product: 7.071068  modulus of z*w: 7.071068
angles in degrees: 63.4349 18.4349  their sum: 81.8699  angle of z*w: 81.8699
rebuilt from product of moduli and sum of angles: (1+7j)
multiplying by i: (-2+1j)  modulus 2.236068  angle 153.4349
i squared: (-1+0j)
```

- Line 1: `import cmath`. The module `math` handles only real numbers; `cmath` is its complex counterpart.
- Line 6: `z * w` uses the product rule. It printed `(1+7j)`.
- Lines 9 to 11: `cmath.polar(z)` returns a pair `(r, angle)`: the modulus and the angle in **radians**. The two names on the left unpack the pair.
- Line 12: the moduli. `√5 × √10 = √50 ≈ 7.071068` (six decimal places), equal to the modulus of the product before rounding. Multiplying the displayed rounded inputs gives `2.236068 × 3.162278 = 7.071068642904` instead.
- Lines 13 and 14: `math.degrees` converts radians to degrees for printing. The unrounded angles add to the angle of the product; the sum prints as `81.8699` degrees. The displayed rounded angles add to `81.8698` degrees instead.
- Line 15: `cmath.rect(r, angle)` goes the other way, from a length and an angle to a complex number. Rebuilding from "product of moduli, sum of angles" gives `(1+7j)` after rounding away the float noise.
- Line 18: multiplying by `1j` printed `(-2+1j)` with the same modulus `2.236068` and the angle `153.4349 = 63.4349 + 90`.
- Line 19: `1j * 1j` printed `(-1+0j)`.

`cmath.phase(z)` returns the angle alone. It always returns a value in the range from −π to π, so a point below the real axis gets a negative angle: the angle of `−i` is reported as −90°, not 270°. Both describe the same direction.

**Common mistake.** Adding the lengths and multiplying the angles (the rule reversed), or applying "multiply lengths, add angles" to a sum. For a **product**: lengths multiply, angles add. For a **sum**: neither lengths nor angles combine by a formula; go back to real and imaginary parts and add those. A related slip with units: `cmath.polar`, `cmath.phase`, `cmath.rect`, `math.cos` and `math.sin` all use radians. `cmath.rect(1, 90)` is not i; `cmath.rect(1, math.pi / 2)` is (up to float rounding).

#### Idea 5: roots of unity and other n-th roots, drawn

**How to think about it.** Turn the multiplication rule around. Which numbers z have `z^n = 1`? Write `z = r cis(θ)`. Then `z^n = r^n cis(nθ)`. For this to equal 1, which has length 1 and angle 0:

- the length must satisfy `r^n = 1`, and r is a nonnegative real number, so `r = 1`;
- the angle must satisfy "n times θ is a whole number of full turns": `nθ = 360° × k`, so `θ = 360° × k / n`.

The values `k = 0, 1, ..., n − 1` give n different directions. `k = n` gives a full turn, the same direction as `k = 0`. So there are exactly n solutions, equally spaced around the unit circle, starting at the number 1. They are the **n-th roots of unity** ("unity" is an old word for the number one).

The same reasoning finds the n-th roots of any nonzero number `b = |b| cis(φ)`: the length must be the positive real n-th root of `|b|`, and the angle must be `(φ + 360° × k) / n`. Again n solutions, equally spaced on one circle; the first is at angle `φ / n`.

This is all the "root finding" the existence proof is allowed to use, and the section above is careful to say so. Solving `z^n = b` needs only the polar form and positive real roots. It does not need the theorem being proved.

**Picture.**

![Three panels. Left: the three cube roots of 1 on the unit circle at 0, 120 and 240 degrees. Middle: the six sixth roots of 1 at multiples of 60 degrees. Right: the three cube roots of minus 8 on the circle of radius 2 at 60, 180 and 300 degrees, with the point minus 8 marked on the real axis.](../../figures/066_roots_of_unity.png)

What to look at. In the left panel the three markers are the solutions of `z³ = 1`. One of them is the real number 1; the other two are not real. In the middle panel the six solutions of `z⁶ = 1` include the three from the left panel (at 0°, 120°, 240°), because a cube root of 1 raised to the sixth power is `1² = 1`. In the right panel the circle has radius 2 because `2³ = 8`, and the first angle is `180° / 3 = 60°` because −8 sits at angle 180°. Exactly one of the three cube roots of −8 is real: the square marker at −2.

**By hand, every step.** The cube roots of −8 (this is exercise 3 of the lesson, done here with every step).

1. Polar form of −8: length 8, angle 180°. So `−8 = 8 cis(180°)`.
2. Length of each root: the positive real number with cube 8, which is 2.
3. Angles: `(180° + 360° k) / 3` for k = 0, 1, 2: `60°`, `180°`, `300°`.
4. Root for 60°: `2 (cos 60° + i sin 60°) = 2 (1/2 + i √3/2) = 1 + √3 i ≈ 1 + 1.7321i`.
5. Root for 180°: `2 (cos 180° + i sin 180°) = 2 (−1 + 0i) = −2`.
6. Root for 300°: `2 (cos 300° + i sin 300°) = 2 (1/2 − i √3/2) = 1 − √3 i`.
7. Check the first one by cubing with the product rule. `(1 + √3 i)² = 1 + 2√3 i + 3i² = −2 + 2√3 i`. Then `(−2 + 2√3 i)(1 + √3 i) = −2 − 2√3 i + 2√3 i + 2 × 3 × i² = −2 − 6 = −8`. Correct.

Now the direction u that the proof needs. The section above states: for nonzero b and a positive integer k there is a unit number u with `b u^k = −|b|`. Take `b = 2i` and `k = 2` (this pair returns in worked example 1).

1. Polar form of b: `2i` is 2 units up, so `|b| = 2` and `θ = 90°`.
2. The target `−|b| = −2` is at angle 180°.
3. Multiplying b by `u^k` adds k times the angle of u to 90°. To land on 180° the angle of `u^k` must be `180° − 90° = 90°`.
4. So the angle of u is `90° / 2 = 45°`. This is the formula `(π − θ)/k` with `π = 180°`.
5. `u = cis(45°) = √2/2 + (√2/2) i ≈ 0.7071 + 0.7071i`. Its length is 1.
6. Check: `u² = cis(90°) = i`, and `b u² = 2i × i = 2i² = −2 = −|b|`. Correct.

**In Python, line by line.**

<!-- run:066-04 -->
```python
import cmath
import math

def cis(theta):
    return cmath.rect(1.0, theta)

def tidy(z):
    return complex(round(z.real, 6) + 0.0, round(z.imag, 6) + 0.0)

n = 6
roots = [cis(2 * math.pi * k / n) for k in range(n)]
for k, root in enumerate(roots):
    print(f"k = {k}: angle {360 * k // n:3d} degrees, root {tidy(root)}, root**{n} = {tidy(root ** n)}")
print("sum of the six roots:", tidy(sum(roots)))

print("cube roots of -8:")
for k in range(3):
    root = cmath.rect(2.0, (math.pi + 2 * math.pi * k) / 3)
    print(f"  k = {k}: {tidy(root)}, cubed = {tidy(root ** 3)}")

b, k = 2j, 2
theta = cmath.phase(b)
u = cis((math.pi - theta) / k)
print("direction u for b = 2i, k = 2:", tidy(u), "  |u| =", round(abs(u), 6), "  b * u**k =", tidy(b * u ** k))
```
<!-- out:066-04 -->
```text
k = 0: angle   0 degrees, root (1+0j), root**6 = (1+0j)
k = 1: angle  60 degrees, root (0.5+0.866025j), root**6 = (1+0j)
k = 2: angle 120 degrees, root (-0.5+0.866025j), root**6 = (1+0j)
k = 3: angle 180 degrees, root (-1+0j), root**6 = (1+0j)
k = 4: angle 240 degrees, root (-0.5-0.866025j), root**6 = (1+0j)
k = 5: angle 300 degrees, root (0.5-0.866025j), root**6 = (1+0j)
sum of the six roots: 0j
cube roots of -8:
  k = 0: (1+1.732051j), cubed = (-8+0j)
  k = 1: (-2+0j), cubed = (-8+0j)
  k = 2: (1-1.732051j), cubed = (-8+0j)
direction u for b = 2i, k = 2: (0.707107+0.707107j)   |u| = 1.0   b * u**k = (-2+0j)
```

- Lines 4 and 5: `cis(theta)` is one call to `cmath.rect` with length 1.
- Lines 7 and 8: `tidy` rounds both parts to six decimals. The `+ 0.0` turns a float `-0.0` into `0.0`, so the printout does not show a minus sign in front of a zero.
- Lines 10 to 13: the six sixth roots of 1. Every `root**6` printed `(1+0j)`.
- Line 14: the six roots add up to `0j`. The six arrows, placed tip to tail, close up into a regular hexagon and return to the start.
- Lines 16 to 19: the three cube roots of −8. The printed values `(1+1.732051j)`, `(-2+0j)`, `(1-1.732051j)` are the three found by hand, and each cube is `(-8+0j)`.
- Lines 21 to 24: the direction u for `b = 2i`, `k = 2`. `cmath.phase(b)` gave the angle of b; the formula gave `u = (0.707107+0.707107j)` with modulus 1 and `b * u**k = (-2+0j)`.

Python has one more root tool, and it is worth seeing exactly what it returns.

<!-- run:066-05 -->
```python
import cmath
import math

try:
    print(math.sqrt(-9))
except ValueError as e:
    print("math.sqrt(-9):", type(e).__name__, "-", e)
print("cmath.sqrt(-9):", cmath.sqrt(-9))
print("the other square root: -3j, and (-3j) ** 2 =", (-3j) ** 2)

cube = (-8) ** (1 / 3)
print("(-8) ** (1/3):", complex(round(cube.real, 6), round(cube.imag, 6)))
print("the real cube root of -8 is -2: (-2) ** 3 =", (-2) ** 3)

left = cmath.sqrt(-4) * cmath.sqrt(-9)
right = cmath.sqrt((-4) * (-9))
print("sqrt(-4) * sqrt(-9) =", left, "  sqrt((-4) * (-9)) =", right)
```
<!-- out:066-05 -->
```text
math.sqrt(-9): ValueError - math domain error
cmath.sqrt(-9): 3j
the other square root: -3j, and (-3j) ** 2 = (-9+0j)
(-8) ** (1/3): (1+1.732051j)
the real cube root of -8 is -2: (-2) ** 3 = -8
sqrt(-4) * sqrt(-9) = (-6+0j)   sqrt((-4) * (-9)) = (6+0j)
```

- `math.sqrt(-9)` raises `ValueError: math domain error`: the real square root function refuses a negative input.
- `cmath.sqrt(-9)` returns `3j`. There are two square roots, `3j` and `-3j`; `cmath.sqrt` chooses the principal root. Nonnegative real part alone does not distinguish these two roots: both have real part zero. For the input `-9`, the imaginary part is treated as positive zero, so its phase is π and the root has phase π/2: `3j`. With an explicitly negative zero, `cmath.sqrt(complex(-9, -0.0))` instead returns `-3j`. The [Python 3.13 documentation](https://docs.python.org/3.13/library/cmath.html), opened 2026-12-08, says it uses “the sign of zero to distinguish one side of the branch cut from the other”. Here the branch cut is the negative real axis.
- `(-8) ** (1/3)` printed `(1+1.732051j)`, not −2. The power operator with a negative base and a fractional exponent returns the principal complex root: the one at the smallest angle, 60° in the right panel of the picture. The real cube root −2 is a different one of the three.
- The last line is a trap for algebra habits: `√(−4) × √(−9) = 2i × 3i = −6`, but `√((−4)(−9)) = √36 = 6`. The rule `√a √b = √(ab)` is a rule for nonnegative real numbers. It fails for negative and complex inputs because a "principal" choice was made in each square root.

**Common mistake.** Reporting one n-th root and stopping. "The cube root of −8 is −2" names one of three. A degree-three equation `z³ = −8` has three solutions in C, and the factorization part of this lesson needs all of them. The opposite slip is to trust `(-8) ** (1/3)` in Python to return −2.

**Why a researcher cares.** Position information in several current Transformer models is a multiplication by a unit complex number. Rotary position embedding (RoPE) takes two coordinates of a query or key vector, reads them as one complex number, and multiplies it by `cis(mθ)`, where m is the token position. The RoFormer paper writes the two-coordinate case in exactly this complex form before turning it into a rotation matrix. "Multiply the lengths, add the angles" then says two things at once: the length of the pair is unchanged (the modulus of `cis(mθ)` is 1), and a product of one rotated vector with the conjugate of another depends only on the difference of the two positions, because the angles subtract. The repository's own implementation is `apply_rope` in `code/lab_gpt/my_gpt.py`; its two lines `y1 = x1 * cos - x2 * sin` and `y2 = x1 * sin + x2 * cos` are the real and imaginary parts of `(x1 + i x2) × (cos + i sin)`, the product rule of Idea 1. [Chapter 17, section 17.4](../../../tutorial/17_linear_algebra_deeper.md) derives the property; the complex-number reading is the shortest way to remember it.

## The leading term controls large inputs

Let n≥1, a_n≠0, and put `S=Σ_(j=0)^(n−1)|a_j|`. For r=|z|≥1, every lower power satisfies `r^j≤r^(n−1)`. Thus

```text
|p(z)| ≥ |a_n| r^n − Σ_(j=0)^(n−1) |a_j| r^j
       ≥ |a_n| r^n − S r^(n−1)
       = r^n (|a_n|−S/r).
```

For `r≥max(1,2S/|a_n|)`, the final quantity is at least `(|a_n|/2)r^n`. If S=0, the same estimate holds already for r≥1. In either case the bound grows without limit as r grows. This is the precise meaning of `|p(z)|→infinity as |z|→infinity`.

Choose a positive radius R large enough that this lower bound is greater than `|p(0)|` whenever |z|≥R. Then any global minimum, if one exists, can be sought inside the closed disk `D={z:|z|≤R}`. It remains to prove that a minimum is attained there; boundedness alone would not prove attainment.

### Step by step: why the highest power wins far from the origin

The section above proves one inequality and draws one conclusion from it: far enough from 0, `|p(z)|` is large, so a smallest value of `|p|` can only be found near 0. This part takes the inequality apart, one "≥" at a time, for the polynomial that is carried through the proof:

```text
p(z) = 2z³ − 7z + 4.
```

Its degree is `n = 3`. Its coefficients are `a_3 = 2`, `a_2 = 0`, `a_1 = −7`, `a_0 = 4`. Its leading coefficient is `a_n = 2`.

**Say it aloud.**

- `S = Σ_(j=0)^(n−1) |a_j|`: "S is the sum, for j from zero to n minus one, of the modulus of a sub j". By meaning: "add up the sizes of every coefficient except the leading one." Here `S = |4| + |−7| + |0| = 11`.
- `r = |z|`: "r is the modulus of z", the distance of the input from 0. All inputs with the same r lie on one circle.
- `|p(z)| ≥ r^n (|a_n| − S/r)`: "the modulus of p of z is at least r to the n, times the quantity modulus of a n minus S over r". By meaning: "the leading term has size `|a_n| r^n`; everything else together can cancel at most `S r^(n−1)` of it."
- `|p(z)| → ∞ as |z| → ∞`: "the modulus of p of z goes to infinity as the modulus of z goes to infinity". By meaning: "for every height you name, there is a radius beyond which `|p|` stays above that height."

**How to think about it.** Split the polynomial into two pieces: the leading term and the rest.

```text
p(z) = a_n z^n + (a_(n−1) z^(n−1) + ... + a_1 z + a_0)
     =   big    +              rest.
```

Three steps turn this into the bound.

*Step A: a sum is at least "big minus rest".* This is the reverse triangle inequality from the previous part: `|big + rest| ≥ |big| − |rest|`. The worst that the rest can do is point exactly against the big arrow.

*Step B: the size of the big piece is known exactly.* `|a_n z^n| = |a_n| |z|^n = |a_n| r^n`, because the modulus of a product is the product of the moduli.

*Step C: the size of the rest is at most a sum of sizes.* By the triangle inequality, `|rest| ≤ |a_(n−1)| r^(n−1) + ... + |a_1| r + |a_0|`. When `r ≥ 1`, a lower power of r is never larger than a higher one: `1 ≤ r ≤ r² ≤ ... ≤ r^(n−1)`. (Multiply `1 ≤ r` by the positive number r repeatedly.) So every term is at most its coefficient size times `r^(n−1)`, and the whole rest is at most `S r^(n−1)`.

Put A, B and C together: `|p(z)| ≥ |a_n| r^n − S r^(n−1)`. Factor out `r^n`: `r^n (|a_n| − S/r)`.

Now read the bracket `|a_n| − S/r`. As r grows, `S/r` shrinks toward 0, so the bracket rises toward `|a_n|`. Once `S/r ≤ |a_n|/2`, the bracket is at least `|a_n|/2`. Solve `S/r ≤ |a_n|/2` for r: `r ≥ 2S/|a_n|`. That is where the threshold `max(1, 2S/|a_n|)` comes from: the "1" is needed for step C, and the `2S/|a_n|` for the bracket.

Why does the proof need the condition `r ≥ 1` at all? For `r < 1` the powers go the other way: `r² < r`. The bound of step C would be false. Try `r = 1/2` with the rest `−7z + 4`: its size can be as large as `7/2 + 4 = 7.5`, but `S r^(n−1) = 11 × 1/4 = 2.75`.

**By hand, every step.** For `p(z) = 2z³ − 7z + 4`.

1. Leading coefficient: `|a_n| = 2`.
2. `S = |a_0| + |a_1| + |a_2| = 4 + 7 + 0 = 11`.
3. Threshold: `max(1, 2S/|a_n|) = max(1, 22/2) = 11`.
4. The bound at a general radius: `|p(z)| ≥ r³ (2 − 11/r) = 2r³ − 11r²`.
5. At `r = 12`: `2 − 11/12 = 13/12`, and `12³ = 1728`, so the bound is `1728 × 13/12 = 144 × 13 = 1872`.
6. The weaker, simpler bound `(|a_n|/2) r^n = 1 × 1728 = 1728`. And `1872 ≥ 1728`, as promised for `r ≥ 11`.
7. Compare with `|p(0)| = |4| = 4`. Since `1728 > 4`, every z with `|z| ≥ 12` has `|p(z)| > |p(0)|`. (This is exercise 4 of the lesson.)
8. Check one actual value on the circle of radius 12. At `z = −12`: `2 × (−1728) − 7 × (−12) + 4 = −3456 + 84 + 4 = −3368`, so `|p(−12)| = 3368`. The bound said "at least 1872". True, with room to spare: at `z = −12` the term `−7z = +84` cancels only a small part of the leading term.
9. Check a second value. At `z = 12`: `3456 − 84 + 4 = 3376`. Also above 1872.

What happens at a radius below the threshold? At `r = 2` the bound is `8 × (2 − 5.5) = −28`. A negative lower bound for a modulus is true and says nothing. And indeed `p(−2) = −16 + 14 + 4 = 2`, smaller than `|p(0)| = 4`. Inside the disk the leading term does not dominate; that is where the roots are.

So the radius `R = 12` works for the section's last paragraph: outside the closed disk `D = {z : |z| ≤ 12}` every value of `|p|` exceeds `|p(0)|`. The radius is sufficient, not optimal. `R = 11` works too, since the bound there is `1331 × (2 − 1) = 1331 > 4`.

**In Python, line by line.** The program samples 3600 points on each of seven circles and compares the smallest `|p|` found on the circle with the bound.

<!-- run:066-06 -->
```python
import cmath
import math

def p(z):
    return 2 * z ** 3 - 7 * z + 4

leading, S = 2, abs(-7) + abs(4) + abs(0)
print("|a_n| =", leading, "  S =", S, "  threshold max(1, 2S/|a_n|) =", max(1, 2 * S / leading), "  |p(0)| =", abs(p(0)))
for r in [1, 2, 6, 11, 12, 24, 48]:
    values = [abs(p(cmath.rect(r, 2 * math.pi * k / 3600))) for k in range(3600)]
    bound = r ** 3 * (leading - S / r)
    half = leading / 2 * r ** 3
    print(f"r = {r:2d}: smallest |p| on the circle {min(values):12.3f}   bound r^3(2 - 11/r) {bound:12.3f}   "
          f"(|a_n|/2) r^3 {half:10.1f}   bound holds: {min(values) >= bound - 1e-9}")
```
<!-- out:066-06 -->
```text
|a_n| = 2   S = 11   threshold max(1, 2S/|a_n|) = 11.0   |p(0)| = 4
r =  1: smallest |p| on the circle        1.000   bound r^3(2 - 11/r)       -9.000   (|a_n|/2) r^3        1.0   bound holds: True
r =  2: smallest |p| on the circle        2.000   bound r^3(2 - 11/r)      -28.000   (|a_n|/2) r^3        8.0   bound holds: True
r =  6: smallest |p| on the circle      386.000   bound r^3(2 - 11/r)       36.000   (|a_n|/2) r^3      216.0   bound holds: True
r = 11: smallest |p| on the circle     2581.000   bound r^3(2 - 11/r)     1331.000   (|a_n|/2) r^3     1331.0   bound holds: True
r = 12: smallest |p| on the circle     3368.000   bound r^3(2 - 11/r)     1872.000   (|a_n|/2) r^3     1728.0   bound holds: True
r = 24: smallest |p| on the circle    27476.000   bound r^3(2 - 11/r)    21312.000   (|a_n|/2) r^3    13824.0   bound holds: True
r = 48: smallest |p| on the circle   220844.000   bound r^3(2 - 11/r)   195840.000   (|a_n|/2) r^3   110592.0   bound holds: True
```

- Lines 4 and 5 define p. The same function accepts a complex input, because `**`, `*`, `-` and `+` all work on `complex`.
- Line 7: the leading size and S. `abs(0)` is written out to show that the missing `z²` term contributes 0.
- Line 10: `cmath.rect(r, angle)` is the point at distance r and the given angle. The list holds `|p|` at 3600 equally spaced points of the circle.
- Line 11: the bound `r^3 (2 − 11/r)`.
- Line 12: the simpler bound `(|a_n|/2) r^3`.
- The output. For `r = 1` and `r = 2` the bound is negative (`-9.000`, `-28.000`): true and useless. At `r = 11`, the threshold, the two bounds agree (`1331.000` and `1331.0`). From there on the first bound is the larger of the two, and the sampled minimum stays above both.
- The sampled minima at `r = 1` and `r = 2` are `1.000` and `2.000`. By hand: `p(1) = 2 − 7 + 4 = −1` and `p(−2) = 2`. Those are below `|p(0)| = 4`, which is possible only because these radii are below the threshold.

A sampled minimum is not a proof: 3600 points are not every point of the circle. The inequality is the proof. The program shows what the inequality looks like, and it would expose an arithmetic slip in S or in the threshold.

**Picture.**

![Two panels for p(z) = 2z^3 - 7z + 4. Left: a map of the size of p over the square from -3 to 3, with labelled contour lines and three marked roots on the real axis. Right: on logarithmic axes, the smallest size of p on each circle of radius r, the lower bound r^3 (2 - 11/r), and the line (1) r^3, with the threshold radius 11 marked.](../../figures/066_modulus_landscape.png)

What to look at. The left panel is a map of the height `|p(z)|` over the plane. Dark is low. The white lines are contour lines, labelled with the height. Three crosses mark the places where the height is 0. They lie on the real axis for this polynomial. The white dot is `z = 0`, where the height is 4. Moving outward in any direction, the contour labels rise: 8, 16, 32, 64. The right panel plots, against the radius r, the smallest height found on the circle of radius r (solid line), the lower bound from the proof (dashed, drawn only where it is positive), and the simpler bound `(|a_n|/2) r^n` (dash-dot). The vertical dotted line is the threshold `r = 11`. To its right the solid line is above both bounds. To its left the solid line dips below the horizontal line `|p(0)| = 4` near `r = 1.46` and near `r = 2.11`, the moduli of two of the roots. The plot starts at `r = 1`, so the third root, of modulus about 0.65, is to the left of the plotted range.

**Common mistake.** Reading the growth bound as a statement about every z. It is a statement about z with `|z| ≥ max(1, 2S/|a_n|)`. Inside that radius the polynomial can be small, and it has to be somewhere: that is where its roots are. A second slip is to forget the absolute values in S and compute `4 − 7 + 0 = −3`. S adds sizes; it is never negative.

**Why a researcher cares.** "Find the dominant term, bound everything else by a fraction of it, and state the range where the bound holds" is the standard shape of an estimate in numerical analysis and in learning theory. For a quadratic loss, gradient descent multiplies the error in an eigenvector direction by `1 − ηλ` each step. In a direction with curvature `λ > 0`, every nonzero error shrinks exactly when `|1 − ηλ| < 1`. Expand this absolute-value inequality: `−1 < 1 − ηλ < 1`, hence `0 < ηλ < 2`. Divide by positive λ to obtain `0 < η < 2/λ`. For a positive-definite quadratic, all curvatures are positive, so every direction shrinks exactly when `0 < η < 2/λ_max` ([Classical machine learning foundations, the quadratic convergence condition](../../../tutorial/00_classical_ml_foundations.md)). The positivity matters: with Hessian `diag(1, 0)` and `η = 1/2`, the update is `diag(1/2, 1)`, so a flat-direction error stays fixed. With Hessian `diag(1, −1)` the update is `diag(1/2, 3/2)`, so a negative-curvature component grows. State the hypotheses as well as the range.

## Construct an attained minimum

The disk is nonempty, since 0 belongs to it. The set of its `|p|` values is bounded below by zero. Real completeness supplies its infimum m, meaning its greatest lower bound. For each positive integer j choose z_j in D such that

```text
m ≤ |p(z_j)| < m+1/j.
```

The real and imaginary coordinates of these points are bounded by R. Extract a convergent subsequence of real coordinates, then within it a convergent subsequence of imaginary coordinates. The first coordinate still converges along the second subsequence. Thus a subsequence converges to some z_* in the complex plane. Continuity of modulus gives `|z_*|≤R`, so the limit remains in D.

Continuity of `|p|` now gives `|p(z_*)|=m`, by the displayed bounds. Outside D all values exceed `|p(0)|`, while m≤|p(0)| because 0 is in D. Therefore z_* is a global minimizer over the whole complex plane.

There are two distinct ingredients: extracting a convergent subsequence and keeping its limit in the allowed set. For example, x on the interval (0,1) has infimum zero but no minimizing point there. The closed boundary of D prevents that failure.

### Step by step: infimum, minimum, and why the closed disk matters

The section above turns "the values of `|p|` are bounded below" into "some point z_* has the smallest value". Those are different statements, and the gap between them is where the completeness of the real numbers is used. This part separates the words first and then walks through the construction.

**How to think about it.** Four words, in order of strength.

- A **lower bound** of a set of real numbers is a number that is less than or equal to every member. The set of all `|p(z)|` has the lower bound 0, because a modulus is never negative. It also has the lower bounds −1 and −100.
- The **infimum** is the greatest of the lower bounds. Completeness of the real numbers ([lesson 037](../05_calculus/037_real_numbers_sequences_and_completeness.md)) says that every nonempty set of real numbers with a lower bound has one.
- The infimum is **attained** when some member of the set equals it.
- A **minimum** is an attained infimum. A **minimizer** is an input at which it is attained.

An infimum always exists (for a nonempty set bounded below). A minimum may not. The set `{1, 1/2, 1/3, 1/4, ...}` has infimum 0, and 0 is not a member. No member is the smallest: whichever one you name, the next is smaller.

The construction in the section has three moves.

1. *Approach the infimum.* Because m is the greatest lower bound, `m + 1/j` is not a lower bound. So some value of `|p|` on the disk is below `m + 1/j`. Pick a point `z_j` of the disk with such a value. Do this for j = 1, 2, 3, .... The values `|p(z_j)|` are squeezed between m and `m + 1/j`, so they converge to m.
2. *Make the points converge.* The points `z_j` themselves have no reason to converge; they can jump around the disk. But they are trapped in a bounded region, and a bounded sequence of real numbers has a convergent subsequence (the Bolzano–Weierstrass theorem of lesson 037). Apply it to the real parts, then, along the subsequence found, to the imaginary parts. The points with the surviving indices converge to a limit point z_*.
3. *Pass to the limit.* The disk is closed: the limit of points with `|z| ≤ R` also has `|z| ≤ R`. So z_* is in the disk and p can be evaluated there. `|p|` is continuous, so `|p(z_j)|` along the subsequence converges to `|p(z_*)|`. It also converges to m. A sequence has one limit, so `|p(z_*)| = m`.

Move 2 uses boundedness. Move 3 uses closedness and continuity. Remove any one of the three properties and the conclusion can fail.

**Say it aloud.**

- `m = inf {|p(z)| : z ∈ D}`: "m is the infimum of the modulus of p of z over z in D". By meaning: "m is the greatest number that no value of `|p|` on the disk goes below."
- `m ≤ |p(z_j)| < m + 1/j`: "the modulus of p at z sub j is at least m and less than m plus one over j". By meaning: "the j-th point comes within one over j of the infimum."
- `z_*`: "z star". It is the limit of the chosen subsequence.
- `D = {z : |z| ≤ R}`: "D is the set of z whose modulus is at most R", the closed disk of radius R. "Closed" means the boundary circle `|z| = R` is included.

Say "the infimum is attained at z star" for the conclusion. Do not say "the infimum exists, so there is a minimum": the first half is true for every nonempty set bounded below and the second half is what had to be proved.

**By hand, every step.** First the failure, on an open interval (exercise 5 of the lesson).

1. The function is `f(x) = x`. The allowed inputs are the open interval `(0, 1)`: all x with `0 < x < 1`. The endpoints are not allowed.
2. Every value is positive, so 0 is a lower bound.
3. Is any positive number c a lower bound? If `0 < c < 1`, take `x = c/2`: it lies in `(0, 1)` and `f(x) = c/2 < c`. If `c ≥ 1`, take `x = 1/2`: it also lies in `(0, 1)` and `f(x) = 1/2 < c`. Every positive c fails, so 0 is the greatest lower bound: the infimum is 0.
4. Approach it: `x_j = 1/(j + 1)` gives `1/2, 1/3, 1/4, ...`, all inside `(0, 1)`, with `f(x_j) < 0 + 1/j`.
5. The sequence converges to 0. But 0 is not in `(0, 1)`. Move 3 fails: the limit left the allowed set.
6. So no allowed x has `f(x) = 0`, and no allowed x is a minimizer.
7. Repair: use the closed interval `[0, 1]`. Now 0 is allowed, `f(0) = 0`, and the infimum is attained.

Second, the extraction of a subsequence, on a sequence in the plane that does not converge.

1. Let `z_j = (−1)^j + i/j`. The first six terms: `−1 + i`, `1 + i/2`, `−1 + i/3`, `1 + i/4`, `−1 + i/5`, `1 + i/6`.
2. The real parts are `−1, 1, −1, 1, ...`. They do not converge.
3. They are bounded, so some subsequence of them converges. Keep the even indices j = 2, 4, 6, ...: the real parts are all 1.
4. Along the kept indices the imaginary parts are `1/2, 1/4, 1/6, ...`, which converge to 0. (Here no second extraction is needed. In general one more is, and it keeps the first coordinate convergent, because a subsequence of a convergent sequence converges to the same limit.)
5. So the subsequence `z_2, z_4, z_6, ...` converges to `1 + 0i = 1`.

Third, the carried polynomial `p(z) = 2z³ − 7z + 4` on the disk of radius 12.

1. The disk contains 0, and `|p(0)| = 4`. So the infimum m is at most 4.
2. Try a few points by hand. `p(1) = 2 − 7 + 4 = −1`, size 1. `p(0.6) = 2 × 0.216 − 4.2 + 4 = 0.432 − 0.2 = 0.232`, size 0.232. `p(0.7) = 2 × 0.343 − 4.9 + 4 = −0.214`, size 0.214.
3. Each trial lowers the best value seen: 4, then 1, then 0.232, then 0.214. The infimum is at most 0.214.
4. No finite list of trials shows what the infimum is. The construction above says only that it is attained somewhere in the disk. The next section shows that an attained positive value is impossible, so the attained value must be 0.

(For this particular real cubic there is a shortcut: `p(0.6) > 0` and `p(0.7) < 0`, so the intermediate value theorem of [lesson 038](../05_calculus/038_limits_and_continuity.md) gives a real root between them. The proof in the lesson cannot use that shortcut, because a general complex polynomial has no "sign" to change.)

**In Python, line by line.** A grid search is the numerical shadow of this construction. It also shows what the lesson's mental model warns about: a finite grid can miss the minimizing point.

<!-- run:066-07 -->
```python
import numpy as np

values = [1 / (j + 1) for j in range(1, 6)]
print("x on the open interval (0, 1): values 1/(j+1):", [round(v, 4) for v in values], "-> infimum 0, never attained")

def p(z):
    return 2 * z ** 3 - 7 * z + 4

for points in [11, 101, 1001]:
    axis = np.linspace(-3.0, 3.0, points)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    z = x + 1j * y
    size = np.abs(p(z))
    best = np.unravel_index(np.argmin(size), size.shape)
    print(f"grid {points:4d} x {points:4d}: smallest |p| found {size[best]:.6f} at z = {z[best]:.3f}")

roots = np.roots([2, 0, -7, 4])
for root in sorted(roots, key=lambda value: value.real):
    print(f"a root from numpy.roots: {root:.6f}   |p(root)| = {abs(p(root)):.2e}")
```
<!-- out:066-07 -->
```text
x on the open interval (0, 1): values 1/(j+1): [0.5, 0.3333, 0.25, 0.2, 0.1667] -> infimum 0, never attained
grid   11 x   11: smallest |p| found 0.232000 at z = 0.600+0.000j
grid  101 x  101: smallest |p| found 0.045008 at z = 0.660+0.000j
grid 1001 x 1001: smallest |p| found 0.007272 at z = 1.458+0.000j
a root from numpy.roots: -2.109093   |p(root)| = 5.33e-15
a root from numpy.roots: 0.649832   |p(root)| = 8.88e-16
a root from numpy.roots: 1.459261   |p(root)| = 8.88e-16
```

- Lines 3 and 4: the sequence `1/(j + 1)` for the open-interval example. The values approach 0 and never reach it.
- Line 10: `np.linspace(-3.0, 3.0, points)` is a list of equally spaced real numbers from −3 to 3.
- Lines 11 and 12: `np.meshgrid` makes two tables, one holding the real part of every grid point and one the imaginary part. `x + 1j * y` is the table of complex grid points.
- Line 13: `np.abs` of a complex array is the modulus of each entry.
- Line 14: `np.argmin` gives the position of the smallest entry, counted along the flattened table; `np.unravel_index` converts that count back to a (row, column) pair.
- The output. With 11 points per side the best grid value is `0.232000` at `z = 0.600`, the value computed by hand. With 101 points it is `0.045008` at `0.660`. With 1001 points it is `0.007272` at `1.458`: a **different** place. The polynomial has three roots, and which one a grid point happens to fall nearest depends on the spacing.
- None of the three grids found the value 0. `numpy.roots` (a different algorithm, described in the factorization part) reports three real roots near `−2.109093`, `0.649832` and `1.459261`, where `|p|` is about `1e-15`: not exactly zero either, because the roots are irrational and floats are not.

What to take from the numbers: every finer grid lowers the best value (0.232, 0.045, 0.0073), which is what "approaching an infimum" looks like. No grid can certify that the infimum is attained or that it is 0. That takes the argument.

**Common mistake.** Using "minimum" for an infimum that is not attained, as in "the minimum of x on (0, 1) is 0". There is no minimum there. In reports and code the same slip appears as "the loss converges to its minimum" when the loss is approaching a value that no parameter setting attains; cross-entropy on perfectly separable data is the standard case, with infimum 0 and no minimizer. Say "infimum" when attainment has not been shown.

**Why a researcher cares.** Existence of a minimizer is an assumption in many optimization statements, and it can be false in ordinary models. When it fails, an optimizer's parameters can grow without bound while the loss keeps falling. A hard norm constraint `‖θ‖ ≤ R` restricts the allowed parameters to a closed bounded ball. A continuous loss attains its minimum there by the same subsequence argument used above.

A positive L2 penalty works differently: every parameter remains allowed. Suppose L is continuous on a finite-dimensional real parameter space and bounded below by a number b. Penalize every parameter coordinate and define `F(θ) = L(θ) + (γ/2)‖θ‖²`, with `γ > 0`. The **sublevel set** at height h is the set of parameters with `F(θ) ≤ h`. For any member, `b + (γ/2)‖θ‖² ≤ F(θ) ≤ h`, so `‖θ‖² ≤ 2(h − b)/γ`. Thus each nonempty sublevel set is bounded. It is closed because F is continuous. Choose `h = F(0)` to obtain a nonempty closed bounded set; outside it F exceeds an already available value. The subsequence argument gives a global minimizer inside it. This proves existence, not that an optimizer stays in that set or converges. The lower bound on L is essential: adding `θ²` to `L(θ) = −θ⁴` still gives `−θ⁴ + θ²`, which falls without bound as `|θ|` grows.

## A positive minimum leads to a contradiction

Suppose `a=p(z_*)≠0`. Translate the input by w and divide the output by a. Finite binomial expansions give

```text
q(w)=p(z_*+w)/a = 1+b_k w^k+b_(k+1)w^(k+1)+...+b_n w^n,
```

where k≥1 is the smallest positive index with b_k≠0. Such an index exists: translation does not change the leading coefficient a_n, and division by nonzero a cannot make it zero. All missing lower positive powers have zero coefficients. Since z_* globally minimizes |p|, this normalized polynomial must satisfy `|q(w)|≥1` for every w.

Set c=|b_k|>0 and choose the unit u above so that `b_k u^k=−c`. Take w=ru for a positive real r. Let `K=Σ_(j=k+1)^n |b_j|`; an empty sum is zero. For 0<r≤1, the higher-power remainder E obeys

```text
q(ru)=1−c r^k+E,
|E| ≤ K r^(k+1).
```

Choose r small enough that `c r^k≤1/2` and, when K>0, `Kr≤c/2`. Such a positive r exists, for example any positive r at most the minimum of `1`, `(1/(2c))^(1/k)`, and `c/(2K)` when that last term is applicable. Positive real kth roots exist by continuity and monotonicity of `x↦x^k` on nonnegative reals, using the intermediate value theorem.

The expression `1−cr^k` is then nonnegative. Triangle inequality gives

```text
|q(ru)| ≤ 1−cr^k+K r^(k+1)
        ≤ 1−(c/2)r^k
        < 1.
```

If K=0 the remainder is zero and the same final strict inequality follows directly. This contradicts global minimality. Therefore p(z_*)=0.

We have proved the **fundamental theorem of algebra** in its root-existence form: every complex polynomial of positive degree has at least one complex root. The argument used elementary complex geometry and real completeness. It did not prove convergence of Newton's method or provide a finite root-search procedure.

### Step by step: from any nonzero value there is a way down

This is the heart of the proof. The claim: if `p(z_*)` is not zero, then some nearby input has a strictly smaller `|p|`. So a nonzero value can never be the minimum. The minimum exists (previous section), so it must be zero, and a point where `|p|` is zero is a root.

The section does this in four moves. Each is carried out below on small examples before the lesson's own example.

**How to think about it.**

*Move 1: re-centre and rescale.* Put the origin of the input at z_* by writing `z = z_* + w`; the new variable w is the displacement from z_*. Divide the output by the value `a = p(z_*)`. The result is a polynomial q in w with `q(0) = 1`. Nothing about minimality has changed: `|p|` has its minimum at z_* exactly when `|q|` has its minimum, the value 1, at `w = 0`.

Why does the translation keep the degree? Expand each term as `a_j(z_* + w)^j = a_j Σ_(l=0)^j binom(j,l) z_*^(j−l) w^l`, where `binom(j,l)` counts the choices of l factors that supply w. Its highest power is `a_j w^j`, obtained by taking w from every factor. For `j < n` no term reaches `w^n`. Only `a_n(z_* + w)^n` supplies that power, with coefficient `a_n ≠ 0`. Dividing by `a ≠ 0` leaves coefficient `b_n = a_n/a ≠ 0`. For example, `2(z_* + w)³` contributes `2w³`; the translated terms `−7(z_* + w) + 4` have degree at most one and cannot cancel it.

*Move 2: find the first term that moves.* Write q in powers of w: `q(w) = 1 + b_k w^k + (higher powers)`. The index k is the lowest positive power with a nonzero coefficient. For a very small displacement, `w^k` is much larger than `w^(k+1)`, `w^(k+2)`, .... So close to 0 the polynomial behaves like `1 + b_k w^k`.

*Move 3: aim that term straight at the origin.* The number 1 is an arrow of length 1 pointing right. To shorten `1 + b_k w^k`, make the added arrow `b_k w^k` point left, exactly against it. Write `w = r u` with `r > 0` a small length and u a direction of modulus 1. Then `b_k w^k = r^k (b_k u^k)`. The first part of this lesson built a unit u with `b_k u^k = −|b_k| = −c`. With that u, the added arrow is `−c r^k`: a negative real number. So `1 + b_k w^k = 1 − c r^k`, shorter than 1.

*Move 4: check that the neglected terms cannot undo the gain.* The higher powers together form `E = Σ_(j=k+1)^n b_j (ru)^j`. The bound comes in three steps.

1. By the triangle inequality and `|u| = 1`, `|E| ≤ Σ_(j=k+1)^n |b_j| r^j`.
2. For `0 < r ≤ 1` and `j ≥ k + 1`, write `r^j = r^(k+1) r^(j−k−1) ≤ r^(k+1)`: the extra power is at most 1. This is why the proof requires `r ≤ 1`.
3. Sum the bounds: `|E| ≤ (Σ_(j=k+1)^n |b_j|) r^(k+1) = K r^(k+1)`. When `k = n` both the sum and E are zero.

The gain is `c r^k`. The ratio of the possible damage to the gain is `K r^(k+1) / (c r^k) = K r / c`, which shrinks with r. Take r small enough that the damage is at most half of the gain, and half of the gain is left: `|q(ru)| ≤ 1 − (c/2) r^k < 1`.

Complex numbers are essential in move 3. Over the real numbers the only directions are `u = 1` and `u = −1`. For `q(w) = 1 + w²` neither works: `u² = 1` both ways, and `1 + r²` is larger than 1 in both directions. That is why `x² + 1` has no real root and why the theorem is false over R. In the complex plane there is a full circle of directions, and one of them (here `u = i`) always points the added arrow at the origin.

**Say it aloud.**

- `q(w) = p(z_* + w)/a`: "q of w is p of z star plus w, divided by a". By meaning: "p, seen from z star, with its value there rescaled to one."
- `q(w) = 1 + b_k w^k + ...`: "q of w is one plus b sub k times w to the k plus higher powers".
- `c = |b_k|`: "c is the modulus of b sub k".
- `K = Σ_(j=k+1)^n |b_j|`: "K is the sum of the moduli of the coefficients above the k-th".
- `|q(ru)| ≤ 1 − c r^k + K r^(k+1)`: "the modulus of q at r u is at most one, minus c r to the k, plus K r to the k plus one". By meaning: "one, minus the gain, plus the worst possible damage."
- `|q(ru)| ≤ 1 − (c/2) r^k < 1`: "at most one minus half of c r to the k, which is strictly less than one".

**By hand, every step.** Three examples, from short to long.

*Example A: a made-up claim about `p(z) = z² + 1`.* Suppose someone claims that `|p|` is smallest at `z_* = 1`.

1. Value there: `a = p(1) = 1 + 1 = 2`. Not zero, so the argument applies.
2. Translate: `p(1 + w) = (1 + w)² + 1 = 1 + 2w + w² + 1 = 2 + 2w + w²`.
3. Divide by `a = 2`: `q(w) = 1 + w + (1/2) w²`.
4. First power with a nonzero coefficient: `k = 1`, with `b_1 = 1`. So `c = |b_1| = 1`.
5. Remaining coefficients: `b_2 = 1/2`, so `K = 1/2`.
6. Direction: need `b_1 u = −c`, that is `1 × u = −1`. So `u = −1`: move left along the real axis.
7. Step length: need `c r^k ≤ 1/2`, so `r ≤ 1/2`; and `K r ≤ c/2`, so `r ≤ 1`. Also `r ≤ 1`. Take `r = 1/2`.
8. Evaluate: `q(ru) = q(−1/2) = 1 − 1/2 + (1/2)(1/4) = 5/8`.
9. The proof's bound: `1 − (c/2) r^k = 1 − 1/4 = 3/4`. And `5/8 ≤ 3/4 < 1`. A strict decrease.
10. Back in terms of p: `|p(1 − 1/2)| = 2 × 5/8 = 5/4`. Check directly: `p(1/2) = 1/4 + 1 = 5/4`. So `|p(1/2)| = 1.25 < 2 = |p(1)|`, and the claim that 1 is a minimizer is refuted.

*Example B: the carried polynomial at `z_* = 0`.* `p(z) = 2z³ − 7z + 4` has `p(0) = 4 ≠ 0`.

1. `a = 4`. No translation is needed, since `z_* = 0`.
2. `q(w) = p(w)/4 = 1 − (7/4) w + (1/2) w³`.
3. `k = 1`, `b_1 = −7/4`, `c = 7/4`. The coefficient of `w²` is 0 and `b_3 = 1/2`, so `K = 0 + 1/2 = 1/2`.
4. Direction: `b_1 u = −c` means `−(7/4) u = −7/4`, so `u = 1`: move right.
5. Step length: `c r ≤ 1/2` gives `r ≤ 2/7`; `K r ≤ c/2` gives `r ≤ 7/4`; and `r ≤ 1`. Take `r = 2/7`.
6. `q(2/7) = 1 − (7/4)(2/7) + (1/2)(8/343) = 1 − 1/2 + 4/343 = 351/686 ≈ 0.5117`.
7. Bound: `1 − (c/2) r = 1 − (7/8)(2/7) = 3/4`. And `0.5117 ≤ 0.75 < 1`.
8. In terms of p: `|p(2/7)| = 4 × 351/686 ≈ 2.047 < 4`.

*Example C: the lesson's worked example 1, `q(w) = 1 + 2i w² + 3w³`.* Here the first moving term has a coefficient that is not real, and the direction is not along an axis.

1. `q(0) = 1`. Already normalized.
2. There is no `w` term. The first nonzero coefficient is `b_2 = 2i`, so `k = 2`.
3. `c = |2i| = 2`.
4. Higher coefficients: `b_3 = 3`. So `K = 3`.
5. Direction: need `2i × u² = −2`. From the first part of this lesson: `2i` is at angle 90°, the target −2 is at 180°, so `u²` must be at 90° and u at 45°. `u = cis(45°)`. Then `u² = i` and `2i × i = −2`.
6. Step length: `c r² ≤ 1/2` means `r² ≤ 1/4`, so `r ≤ 1/2`. `K r ≤ c/2` means `3r ≤ 1`, so `r ≤ 1/3`. Take `r = 1/4`, which satisfies both.
7. The main part: `1 + 2i (ru)² = 1 + r² (2i u²) = 1 − 2r² = 1 − 2/16 = 7/8`.
8. The remainder: `E = 3 (ru)³`. Its size is `3 r³ |u|³ = 3 r³ = 3/64`, because `|u| = 1`.
9. Triangle inequality: `|q(ru)| ≤ 7/8 + 3/64 = 56/64 + 3/64 = 59/64`.
10. `59/64 ≈ 0.9219 < 1`. The value at `w = 0` was not a minimum. (This is exercise 6.)
11. The simpler bound of the proof: `1 − (c/2) r² = 1 − 1/16 = 15/16 = 60/64`. Indeed `59/64 ≤ 60/64`.

What the calculation does **not** say: it does not say that `ru` is a root, or close to one. `59/64` is an upper bound for `|q(ru)|`, and it is far from 0. The proof needs only "smaller than 1".

**In Python, line by line.**

<!-- run:066-08 -->
```python
import cmath
import math
from fractions import Fraction

def q(w):
    return 1 + 2j * w ** 2 + 3 * w ** 3

u = cmath.rect(1.0, math.pi / 4)
print("u =", complex(round(u.real, 6), round(u.imag, 6)), "  2i * u**2 =", complex(round((2j * u ** 2).real, 6), round((2j * u ** 2).imag, 6)))

r = Fraction(1, 4)
bound = 1 - 2 * r ** 2 + 3 * r ** 3
print("bound 1 - c r^k + K r^(k+1) at r = 1/4:", bound, "=", float(bound))
print("actual |q(r u)| at r = 1/4:", round(abs(q(float(r) * u)), 6))

print("  r      along u    along 1    along i   bound 1 - (c/2) r^2")
for r in [0.4, 0.3, 0.25, 0.2, 0.1, 0.05]:
    along_u = abs(q(r * u))
    along_one = abs(q(r * 1))
    along_i = abs(q(r * 1j))
    print(f"{r:5.2f}   {along_u:8.6f}   {along_one:8.6f}   {along_i:8.6f}   {1 - r ** 2:8.6f}")
```
<!-- out:066-08 -->
```text
u = (0.707107+0.707107j)   2i * u**2 = (-2+0j)
bound 1 - c r^k + K r^(k+1) at r = 1/4: 59/64 = 0.921875
actual |q(r u)| at r = 1/4: 0.842507
  r      along u    along 1    along i   bound 1 - (c/2) r^2
 0.40   0.560914   1.234206   1.123452   0.840000
 0.30   0.764872   1.095884   1.033499   0.910000
 0.25   0.842507   1.054311   1.014663   0.937500
 0.20   0.903189   1.027120   1.005393   0.960000
 0.10   0.977881   1.003199   1.000264   0.990000
 0.05   0.994735   1.000387   1.000014   0.997500
```

- Lines 5 and 6: q as a Python function of a complex input.
- Line 8: `u = cmath.rect(1.0, math.pi / 4)`, the unit number at 45°.
- Line 9: prints u and `2i u²`. The output `(-2+0j)` confirms that the chosen direction turns the first moving term into a negative real number.
- Lines 11 to 13: the bound `1 − c r^k + K r^(k+1)` at `r = 1/4`, in exact fractions: `59/64`, which is `0.921875`.
- Line 14: the actual modulus `|q(ru)|` at the same r: `0.842507`. The actual value is lower than the bound. A bound from the triangle inequality assumes the remainder points in the worst direction; here it does not.
- Lines 16 to 21: a table. For six step lengths it prints `|q|` along the chosen direction u, along the real direction 1, along the direction i, and the proof's bound `1 − (c/2) r²`.
- Read the table by columns. Along u every value is below 1 and below the last column. Along 1 and along i every value is **above** 1: those directions go uphill. The direction matters.

The first row, `r = 0.40`, lies outside the proof's guaranteed range `0 < r ≤ 1/3`: `Kr = 3 × 0.40 = 1.2 > c/2 = 1`. The triangle-inequality bound still applies there because `1 − 2r²` is nonnegative, but it gives `1 − 2r² + 3r³ = 0.872`, which exceeds the last column's `1 − r² = 0.84`. The actual value rounds to `0.560914`, below both. That observed success does not extend the proof's guaranteed range. Every other printed row satisfies its conditions.

**Picture.**

![One panel. Four curves of the size of q(r u) against the step length r for q(w) = 1 + 2i w^2 + 3 w^3: along the chosen direction at 45 degrees the curve falls below 1; along 0, 90 and 135 degrees the curves rise above 1. A thin curve shows the proof's upper bound, and a marked point at r = 1/4 shows the value 0.8425.](../../figures/066_descent_direction.png)

What to look at. All four curves start at height 1 when `r = 0`: that is `|q(0)|`. The thick solid curve is the chosen direction `u = cis(45°)`; it falls. The dashed curve (direction 1), the dash-dot curve (direction i) and the dotted curve (direction `cis(135°)`, for which `2i u² = +2`) all rise. The thin solid curve is `1 − (c/2) r²`, guaranteed as an upper bound by this proof only for `0 < r ≤ 1/3`, as its legend says. The thick curve stays under it throughout the plotted interval, including beyond that guarantee. The marked point is `r = 1/4`, where `|q| ≈ 0.8425`, below the hand bound `59/64 ≈ 0.9219` (both rounded to four decimal places).

**Common mistake.** Concluding too much from the decrease. Three wrong readings: "so `ru` is a root" (no: only smaller); "so repeating the step converges to a root" (not proved here; the lesson says the argument is not an algorithm); "so `|p|` has no local minimum except at roots, therefore gradient descent on `|p|` finds a root" (the first half is what was shown; the second half is a claim about an algorithm and needs its own proof). The other frequent error is choosing r before checking both conditions: `r = 1/2` satisfies `c r² ≤ 1/2` in Example C but not `K r ≤ c/2`, so the proof's chain of inequalities does not apply at `r = 1/2`.

**Why a researcher cares.** The argument is a template for showing that a point is not a local minimum: expand around the point, find the lowest-order term that changes the value, choose a direction that makes that term negative, and bound the higher-order terms by a fraction of it. At an interior point of a differentiable real loss, a nonzero gradient gives a direction of decrease: move against the gradient. For a twice continuously differentiable loss, a stationary point (zero gradient) with a negative Hessian eigenvalue is not a local minimum. It is a saddle if the Hessian also has a positive eigenvalue: arbitrarily small displacements give both lower and higher values ([lesson 047](../05_calculus/047_hessians_extrema_and_the_spectral_theorem.md)). Negative curvature alone also permits a maximum. For `f(x,y) = −x² − y²`, the gradient is `(−2x, −2y)` and the Hessian is `−2I`. At the origin the gradient is zero, but every nonzero displacement gives `f(x,y) < 0 = f(0,0)`: a strict maximum. The explicit remainder bound separates a proof from an unsupported claim that a low-order term dominates.

## Division turns one root into complete factorization

For any complex alpha and positive integer j, telescoping multiplication proves

```text
z^j−alpha^j = (z−alpha)(z^(j−1)+z^(j−2)alpha+...+alpha^(j−1)).
```

Multiply this identity by a_j and sum. It gives

```text
p(z)=(z−alpha)q(z)+p(alpha),
```

where q has degree n−1 and leading coefficient a_n. This is division by a monic linear factor. In particular, alpha is a root exactly when z−alpha is a factor. The argument works at alpha=0 and does not divide by alpha.

For positive degree, choose a root, divide out its factor, and apply the existence theorem to the remaining polynomial if its degree is still positive. Induction on degree yields

```text
p(z)=a_n (z−r_1)(z−r_2)...(z−r_n).
```

The values r_j need not be different. Any root alpha of this product must equal at least one r_j, because a product of nonzero complex numbers is nonzero. Thus a degree-n polynomial has at most n distinct roots and exactly n roots counted with repetition in this factorization.

The root multiset is unique. Given two such factorizations, evaluate one at a root in the other. One factor must vanish, so the two lists share that root. Cancel the common linear factor as a polynomial and continue by induction. Polynomial cancellation is justified because the product of two nonzero polynomials has nonzero leading coefficient and hence cannot be the zero polynomial. It follows that the number of occurrences of each root is independent of the order in which factors were removed.

This number is its multiplicity m: all its m factors can be removed, leaving q(alpha)≠0. Do not count the repeated root twice in the set of distinct solutions, but do count it twice in coefficient identities that use multiplicity.

### Step by step: dividing out a root, and factoring a quadratic and two cubics completely by hand

The existence theorem gives one root. This section's contribution is the bookkeeping that turns one root into all of them: each root found is divided out, and the theorem is applied again to what is left. This part does the division by hand in full, then factors three polynomials completely over the complex numbers.

#### Idea 1: the identity behind the division

**How to think about it.** The section starts from `z^j − α^j = (z − α)(z^(j−1) + z^(j−2) α + ... + α^(j−1))`. This is a statement that `z − α` always divides a difference of equal powers. "Telescoping" describes how the proof goes: multiply out the right side and almost everything cancels in neighbouring pairs, like the sections of a collapsing telescope.

**By hand, every step.** The case `j = 3`.

1. Right side: `(z − α)(z² + zα + α²)`.
2. Multiply the bracket by z: `z³ + z²α + zα²`.
3. Multiply the bracket by `−α`: `−z²α − zα² − α³`.
4. Add the two lines. `z²α` cancels `−z²α`. `zα²` cancels `−zα²`.
5. What is left: `z³ − α³`. That is the left side.

With numbers, `z = 5` and `α = 2`: left side `125 − 8 = 117`. Right side `(5 − 2)(25 + 10 + 4) = 3 × 39 = 117`.

From the identity to the division statement, slowly. Take `p(z) = a_n z^n + ... + a_1 z + a_0` and subtract the number `p(α) = a_n α^n + ... + a_1 α + a_0`:

```text
p(z) − p(α) = a_n (z^n − α^n) + ... + a_2 (z² − α²) + a_1 (z − α).
```

The constants `a_0` cancelled. Every bracket on the right has the factor `z − α` by the identity. Pull it out; what remains is a polynomial `q(z)`. Its highest power comes from the first bracket: `a_n z^(n−1)`. So `p(z) − p(α) = (z − α) q(z)`, which is the displayed formula `p(z) = (z − α) q(z) + p(α)`.

**Say it aloud.**

- `p(z) = (z − α) q(z) + p(α)`: "p of z equals z minus alpha, times q of z, plus p of alpha". By meaning: "divide p by z minus alpha; the quotient is q and the remainder is the number p of alpha."
- "alpha is a root exactly when z minus alpha is a factor": both directions. If `p(α) = 0` the remainder vanishes and `p = (z − α) q`. If `p = (z − α) q` then `p(α) = 0 × q(α) = 0`.
- `q`: "the quotient". `p(α)`: "the remainder".

This two-way statement is often called the **factor theorem**; the statement "the remainder is `p(α)`" is the **remainder theorem**.

#### Idea 2: carrying out the division (synthetic division)

**How to think about it.** There is a short recipe for the coefficients of q. It is the recurrence described in worked example 2 of the lesson. Write the coefficients of p in a row, highest power first, **including a 0 for every missing power**. Then:

1. bring down the first coefficient;
2. multiply the number most recently written by α and add the next coefficient of p; write the result;
3. repeat step 2 until the coefficients of p are used up.

All the numbers written except the last are the coefficients of q, highest power first. The last number is the remainder `p(α)`.

Why it works: compare coefficients in `p(z) = (z − α) q(z) + r`. If `q = q_2 z² + q_1 z + q_0` and p has degree 3, then `(z − α) q = q_2 z³ + (q_1 − α q_2) z² + (q_0 − α q_1) z − α q_0`. Matching with `a_3 z³ + a_2 z² + a_1 z + a_0` gives `q_2 = a_3`, then `q_1 = a_2 + α q_2`, then `q_0 = a_1 + α q_1`, then `r = a_0 + α q_0`. Each line is "next coefficient plus α times the previous result".

The same recipe is also the fastest way to evaluate a polynomial (it is called Horner's rule): the final number is `p(α)`.

**By hand, every step.** Divide `p(z) = z³ − 3z² + 4z − 2` by `z − 1`. So `α = 1`. Coefficient row: `1, −3, 4, −2`.

1. Bring down `1`.
2. `−3 + 1 × 1 = −2`.
3. `4 + 1 × (−2) = 2`.
4. `−2 + 1 × 2 = 0`.

The numbers written: `1, −2, 2, 0`. Quotient: `z² − 2z + 2`. Remainder: `0`. So `z = 1` is a root and

```text
z³ − 3z² + 4z − 2 = (z − 1)(z² − 2z + 2).
```

Check by multiplying out: `z × (z² − 2z + 2) = z³ − 2z² + 2z`, and `−1 × (z² − 2z + 2) = −z² + 2z − 2`. Sum: `z³ − 3z² + 4z − 2`. Correct.

Now divide the same p by `z − 2`, which is not a factor. `α = 2`.

1. Bring down `1`.
2. `−3 + 2 × 1 = −1`.
3. `4 + 2 × (−1) = 2`.
4. `−2 + 2 × 2 = 2`.

Quotient `z² − z + 2`, remainder `2`. Check the remainder against the remainder theorem: `p(2) = 8 − 12 + 8 − 2 = 2`. Equal. Division by `z − α` works for every α; only the remainder tells whether α is a root.

#### Idea 3: a quadratic factored completely

**How to think about it.** For a quadratic `a z² + b z + c` no existence theorem is needed: the quadratic formula produces the roots,

```text
z = (−b ± √(b² − 4ac)) / (2a).
```

The number `b² − 4ac` is the **discriminant**. Over the real numbers a negative discriminant means "no real solution". Over the complex numbers it means "the square root is a multiple of i", and the formula carries on. For a negative real number `−d` (with `d > 0`), the two square roots are `±√d i`, since `(√d i)² = d i² = −d`.

**By hand, every step.** Factor `z² − 2z + 5`.

1. `a = 1`, `b = −2`, `c = 5`.
2. Discriminant: `b² − 4ac = 4 − 20 = −16`.
3. Square roots of −16: `±4i`, because `(4i)² = 16 i² = −16`.
4. Roots: `(2 ± 4i)/2 = 1 ± 2i`.
5. Factored form: `z² − 2z + 5 = (z − (1 + 2i))(z − (1 − 2i))`.
6. Check by multiplying. Write the factors as `((z − 1) − 2i)((z − 1) + 2i)`. This is a difference of squares: `(z − 1)² − (2i)² = (z − 1)² + 4 = z² − 2z + 1 + 4 = z² − 2z + 5`. Correct.
7. Check one root by substitution. `(1 + 2i)² = 1 + 4i + 4i² = −3 + 4i`. Then `(−3 + 4i) − 2(1 + 2i) + 5 = −3 + 4i − 2 − 4i + 5 = 0`. Correct.

Over the real numbers this quadratic cannot be factored at all. Over the complex numbers it splits into two factors of degree one.

#### Idea 4: two cubics factored completely

**By hand, every step.** *First cubic: `p(z) = z³ − 3z² + 4z − 2`.*

1. Find one root. For a polynomial with integer coefficients and leading coefficient 1, an integer root must divide the constant term. (If r is an integer root, then `r³ − 3r² + 4r = 2`, and the left side is a multiple of r.) The divisors of −2 are `1, −1, 2, −2`. Try them: `p(1) = 1 − 3 + 4 − 2 = 0`. Found: `r_1 = 1`.
2. Divide by `z − 1`. Done above: the quotient is `z² − 2z + 2`.
3. Solve the quotient. Discriminant `(−2)² − 4 × 1 × 2 = 4 − 8 = −4`. Square roots of −4: `±2i`. Roots `(2 ± 2i)/2 = 1 ± i`.
4. Complete factorization:

```text
z³ − 3z² + 4z − 2 = (z − 1)(z − (1 + i))(z − (1 − i)).
```

5. Check. `(z − (1 + i))(z − (1 − i)) = (z − 1)² − i² = (z − 1)² + 1 = z² − 2z + 2`. Times `(z − 1)` gives the cubic, as checked in Idea 2.
6. Check the count: degree 3, three roots: `1`, `1 + i`, `1 − i`.
7. Check the sum of the roots: `1 + (1 + i) + (1 − i) = 3`. The coefficient of `z²` is −3. For a monic polynomial the coefficient of `z^(n−1)` is minus the sum of the roots (expand the product and collect the terms with one root in them). `−3 = −(3)`. Correct.
8. Check the product of the roots: `1 × (1 + i)(1 − i) = 1 × (1 − i²) = 2`. The constant term is `(−1)³ × 2 = −2`. Correct.

*Second cubic: `z³ + 8`.* Its coefficient row is `1, 0, 0, 8`: the two zeros stand for the missing `z²` and `z` terms.

1. One root: `(−2)³ = −8`, so `z = −2` is a root.
2. Divide by `z − (−2) = z + 2`. Here `α = −2`. Bring down `1`. `0 + (−2) × 1 = −2`. `0 + (−2) × (−2) = 4`. `8 + (−2) × 4 = 0`. Quotient `z² − 2z + 4`, remainder 0.
3. Solve the quotient. Discriminant `4 − 16 = −12`. Square roots of −12: `±√12 i = ±2√3 i`. Roots `(2 ± 2√3 i)/2 = 1 ± √3 i`.
4. Complete factorization: `z³ + 8 = (z + 2)(z − (1 + √3 i))(z − (1 − √3 i))`.
5. Compare with the first part of this lesson: the three cube roots of −8 found from the polar form were `1 + √3 i`, `−2` and `1 − √3 i`. The same three numbers, by a different route. They are the three markers in the right panel of the roots picture above.

**In Python, line by line.** The program repeats the first cubic: the division by `z − 1`, the quadratic formula with a complex square root, and a second division by the complex root.

<!-- run:066-09 -->
```python
import cmath

def divide_by_linear(coefficients, alpha):
    """Divide a polynomial (highest power first) by z - alpha. Return the quotient and the remainder."""
    carried = coefficients[0]
    quotient = [carried]
    print(f"  bring down {carried}")
    for coefficient in coefficients[1:]:
        new = coefficient + alpha * carried
        print(f"  {coefficient} + ({alpha}) * ({carried}) = {new}")
        carried = new
        quotient.append(carried)
    remainder = quotient.pop()
    return quotient, remainder

p = [1, -3, 4, -2]
print("divide z^3 - 3z^2 + 4z - 2 by z - 1:")
quotient, remainder = divide_by_linear(p, 1)
print("quotient", quotient, " remainder", remainder)

a, b, c = quotient
discriminant = b * b - 4 * a * c
root_plus = (-b + cmath.sqrt(discriminant)) / (2 * a)
root_minus = (-b - cmath.sqrt(discriminant)) / (2 * a)
print("discriminant", discriminant, " roots of the quotient:", root_plus, root_minus)

print("divide the quotient by z - (1+1j):")
last, remainder = divide_by_linear(quotient, root_plus)
print("quotient", last, " remainder", remainder)

def evaluate(coefficients, z):
    value = 0
    for coefficient in coefficients:
        value = value * z + coefficient
    return value

for z in [2, -1, 0.5 + 2j]:
    print(f"z = {z}: p(z) = {evaluate(p, z)},  (z-1)(z-(1+i))(z-(1-i)) = {(z - 1) * (z - root_plus) * (z - root_minus)}")
```
<!-- out:066-09 -->
```text
divide z^3 - 3z^2 + 4z - 2 by z - 1:
  bring down 1
  -3 + (1) * (1) = -2
  4 + (1) * (-2) = 2
  -2 + (1) * (2) = 0
quotient [1, -2, 2]  remainder 0
discriminant -4  roots of the quotient: (1+1j) (1-1j)
divide the quotient by z - (1+1j):
  bring down 1
  -2 + ((1+1j)) * (1) = (-1+1j)
  2 + ((1+1j)) * ((-1+1j)) = 0j
quotient [1, (-1+1j)]  remainder 0j
z = 2: p(z) = 2,  (z-1)(z-(1+i))(z-(1-i)) = (2+0j)
z = -1: p(z) = -10,  (z-1)(z-(1+i))(z-(1-i)) = (-10+0j)
z = (0.5+2j): p(z) = (5.375-4.5j),  (z-1)(z-(1+i))(z-(1-i)) = (5.375-4.5j)
```

- Lines 3 to 14: `divide_by_linear`. `carried` holds the number most recently written. Line 9 is the recipe: next coefficient plus α times the carried number. Line 13: `quotient.pop()` removes the last number from the list and returns it; that number is the remainder.
- Lines 16 to 19: the division by `z − 1`. The printed steps are the four lines done by hand: `1`, `−2`, `2`, `0`.
- Lines 21 to 25: `a, b, c = quotient` unpacks the three coefficients. `cmath.sqrt(discriminant)` accepts the negative number −4 and returns `2j`. The roots print as `(1+1j)` and `(1-1j)`.
- Lines 27 to 29: the same function divides the quotient by `z − (1 + i)`. Nothing in the function needed changing: Python's `+` and `*` work on complex numbers. The step `2 + ((1+1j)) * ((-1+1j)) = 0j` is, by hand, `(1 + i)(−1 + i) = −1 + i − i + i² = −2`, and `2 + (−2) = 0`. What is left is `[1, (-1+1j)]`, the polynomial `z − (1 − i)`.
- Lines 31 to 38: `evaluate` is Horner's rule. The last three lines compare the expanded cubic with the product of three linear factors at three inputs, one of them complex. The pairs agree: `2` and `(2+0j)`, `-10` and `(-10+0j)`, `(5.375-4.5j)` twice.

Agreement at three inputs is not a proof of an identity between polynomials. Here it is a check on arithmetic already justified by hand. (For the record: two polynomials of degree at most 3 that agree at four different inputs are equal, because their difference would have four roots and degree at most three. Three inputs are one short.)

NumPy has a root finder for polynomials given by their coefficients.

<!-- run:066-10 -->
```python
import numpy as np

examples = {
    "z^2 - 2z + 5": [1, -2, 5],
    "z^3 - 3z^2 + 4z - 2": [1, -3, 4, -2],
    "z^3 + 8": [1, 0, 0, 8],
    "(z - 2)(z^2 + 1)^2": [1, -2, 2, -4, 1, -2],
}
for name, coefficients in examples.items():
    roots = np.roots(coefficients)
    ordered = sorted(roots, key=lambda value: (round(value.real, 6), round(value.imag, 6)))
    shown = ", ".join(f"{round(root.real, 4) + 0.0:.4f}{round(root.imag, 4) + 0.0:+.4f}j" for root in ordered)
    print(f"{name}: degree {len(coefficients) - 1}, {len(roots)} roots: {shown}")
    print(f"    sum of roots {complex(round(roots.sum().real, 6) + 0.0, round(roots.sum().imag, 6) + 0.0)}, "
          f"-(second coefficient) = {-coefficients[1]}")
```
<!-- out:066-10 -->
```text
z^2 - 2z + 5: degree 2, 2 roots: 1.0000-2.0000j, 1.0000+2.0000j
    sum of roots (2+0j), -(second coefficient) = 2
z^3 - 3z^2 + 4z - 2: degree 3, 3 roots: 1.0000-1.0000j, 1.0000+0.0000j, 1.0000+1.0000j
    sum of roots (3+0j), -(second coefficient) = 3
z^3 + 8: degree 3, 3 roots: -2.0000+0.0000j, 1.0000-1.7321j, 1.0000+1.7321j
    sum of roots 0j, -(second coefficient) = 0
(z - 2)(z^2 + 1)^2: degree 5, 5 roots: 0.0000-1.0000j, 0.0000-1.0000j, 0.0000+1.0000j, 0.0000+1.0000j, 2.0000+0.0000j
    sum of roots (2+0j), -(second coefficient) = 2
```

- Lines 3 to 8: four coefficient lists, highest power first. This is the order `numpy.roots` expects.
- Line 10: `np.roots(coefficients)` returns an array with one entry per root, counted with multiplicity: 2 entries for the quadratic, 3 for each cubic, 5 for the degree-five polynomial of worked example 2.
- Lines 11 and 12: the roots come back in no promised order, so the program sorts them before printing, and rounds to four decimals.
- The output reproduces the hand results: `1 ± 2i`; `1`, `1 ± i`; `−2`, `1 ± 1.7321i`.
- For `(z − 2)(z² + 1)²` the root `i` is listed twice and `−i` twice. The list has five entries, as the degree requires.
- Lines 14 and 15: the sum of the roots equals minus the second coefficient in every case (`2`, `3`, `0`, `2`).

According to the NumPy documentation, `numpy.roots` computes the eigenvalues of a "companion matrix" built from the coefficients. So this function does not use the factorization theorem to find roots; it uses the connection of the next sections in reverse (roots of a polynomial are eigenvalues of a matrix) and a numerical eigenvalue algorithm. Its output is an approximation in floating point.

**Common mistake.** A sign error in α. Dividing by `z + 2` means `α = −2`, because `z + 2 = z − (−2)`. Using `α = 2` divides by `z − 2` instead. The second common error is leaving out the zeros: writing the row of `z³ + 8` as `1, 8` divides the polynomial `z + 8`. The third is about counting: "the roots of `(z − 2)(z² + 1)²` are 2, i and −i, so it has three roots". It has three **distinct** roots and five roots counted with multiplicity; the lesson's last paragraph of this section says which count to use where.

**Why a researcher cares.** Counting with multiplicity is what makes the identities of the next sections true: the trace is the sum of the eigenvalues only when a repeated eigenvalue is added as many times as it is repeated. And the factor theorem is the reason a characteristic polynomial "knows" the eigenvalues at all. In numerical work the direction of the connection is the opposite of the classroom one: nobody finds eigenvalues of a large matrix by forming a polynomial and factoring it, because the coefficients of a high-degree polynomial determine its roots very badly (a later lesson of this module, [079](079_polynomial_root_residuals_conditioning_and_newton_methods.md), measures this). Worked example 4 and its step-by-step part below show the effect on a degree-eight example.

## Real coefficients produce conjugate pairs

Conjugation preserves addition and multiplication. If all a_j are real, then `p(conj(z))=conj(p(z))`. Consequently, a root alpha brings with it the root conj(alpha).

The multiplicities also agree. Conjugating the coefficients of a factorization `p(z)=(z−alpha)^m q(z)` gives `p(z)=(z−conj(alpha))^m q_bar(z)`, where q_bar means conjugating every coefficient of q. At conj(alpha), its remaining factor is `conj(q(alpha))≠0`. Thus the maximal exponent is the same m.

For nonreal alpha=a+bi, its pair contributes the real quadratic

```text
(z−alpha)(z−conj(alpha)) = z^2−2a z+(a^2+b^2).
```

Its discriminant is −4b²<0. Pairing nonreal factors shows that every nonzero real polynomial is its leading constant times a product of real linear factors and real quadratics with no real root, including repetitions. For a nonzero constant the product is empty and equals one. It also shows that every odd-degree real polynomial has a real root: all nonreal roots occupy pairs, with equal multiplicities, leaving an odd count impossible unless some root is real.

### Step by step: why nonreal roots of a real polynomial come in mirror pairs

Look back at the three polynomials factored by hand in the previous part. Their coefficients were real, and their nonreal roots were `1 ± 2i`, `1 ± i` and `1 ± √3 i`: each time a number and its conjugate. This section proves that this always happens. The proof is one property of conjugation, used n times.

**How to think about it.** Conjugation is the mirror reflection in the real axis: `a + bi` goes to `a − bi`. Three facts.

1. *A real number is its own conjugate.* `conj(a + 0i) = a − 0i = a`. Real numbers lie on the mirror.
2. *The conjugate of a sum is the sum of the conjugates.* Flipping the sign of the imaginary part before or after adding gives the same result.
3. *The conjugate of a product is the product of the conjugates.* From "multiply the lengths, add the angles": conjugation keeps the length and negates the angle. Negating two angles and adding them gives the negative of their sum.

A polynomial is built from its input and its coefficients using only sums and products. So conjugating the output is the same as conjugating the input **and** every coefficient. When the coefficients are real, conjugating them changes nothing. That is the identity `p(conj(z)) = conj(p(z))`.

Now let α be a root: `p(α) = 0`. Then `p(conj(α)) = conj(p(α)) = conj(0) = 0`. So `conj(α)` is a root as well. When α is real this says nothing new (`conj(α) = α`). When α is not real, the two roots are different and form a pair.

In a picture: the roots of a polynomial with real coefficients, marked in the complex plane, are symmetric under reflection in the real axis. The right panel of the roots picture above (the cube roots of −8) shows it: one root on the axis, two mirror images off it.

**Say it aloud.**

- `p(conj(z)) = conj(p(z))`: "p of z conjugate equals the conjugate of p of z". Always add the condition: "when the coefficients of p are real."
- "alpha and alpha bar are a conjugate pair."
- `(z − α)(z − conj(α)) = z² − 2a z + (a² + b²)` for `α = a + bi`: "z minus alpha, times z minus alpha conjugate, equals z squared minus two a z plus a squared plus b squared". By meaning: "a conjugate pair of linear factors multiplies out to a quadratic with real coefficients."
- "real quadratic with no real root": some texts say "irreducible real quadratic".

**By hand, every step.** First the product rule for conjugates, on the two numbers from the first part, `z = 1 + 2i` and `w = 3 + i`.

1. `zw = 1 + 7i` (computed before). Its conjugate is `1 − 7i`.
2. `conj(z) = 1 − 2i` and `conj(w) = 3 − i`.
3. `conj(z) conj(w) = (1 − 2i)(3 − i) = 3 − i − 6i + 2i² = 3 − 7i − 2 = 1 − 7i`.
4. The two results agree.

Next the identity `p(conj(z)) = conj(p(z))` for `p(z) = z³ − 3z² + 4z − 2` at `z = 2 + 3i`.

1. `z² = (2 + 3i)² = 4 + 12i + 9i² = −5 + 12i`.
2. `z³ = z² × z = (−5 + 12i)(2 + 3i) = −10 − 15i + 24i + 36i² = −46 + 9i`.
3. `p(z) = (−46 + 9i) − 3(−5 + 12i) + 4(2 + 3i) − 2`.
4. Real parts: `−46 + 15 + 8 − 2 = −25`. Imaginary parts: `9 − 36 + 12 = −15`. So `p(2 + 3i) = −25 − 15i`.
5. Its conjugate: `−25 + 15i`.
6. Now the other side. `conj(z) = 2 − 3i`. Repeat steps 1 to 4 with every `i` replaced by `−i`: `z² = −5 − 12i`, `z³ = −46 − 9i`, `p = −25 + 15i`.
7. The same number as in step 5.

Step 6 is the proof in miniature: the whole calculation for `conj(z)` is the calculation for z with the sign of i flipped throughout, and the real coefficients `1, −3, 4, −2` are not affected by the flip.

Then the pair quadratic for `α = 1 + 2i`, where `a = 1` and `b = 2`.

1. Sum of the pair: `α + conj(α) = (1 + 2i) + (1 − 2i) = 2 = 2a`. Real.
2. Product of the pair: `α conj(α) = |α|² = 1 + 4 = 5 = a² + b²`. Real.
3. `(z − α)(z − conj(α)) = z² − (α + conj(α)) z + α conj(α) = z² − 2z + 5`.
4. Discriminant: `(−2)² − 4 × 5 = −16 = −4b²`. Negative, so no real root.

This is the quadratic factored in the previous part, now built from its roots instead of solved for them.

Finally a counterexample showing that the condition "real coefficients" is needed. `p(z) = z − i` has the nonreal coefficient `−i`. Its only root is `i`. At the conjugate, `p(−i) = −i − i = −2i ≠ 0`. A polynomial with nonreal coefficients owes nothing to the mirror.

**How to think about it.** The last paragraph of the section draws two conclusions about real polynomials. Here is each, slowly.

*Every real polynomial is a product of real factors of degree one and two.* Take the complete complex factorization. Each real root contributes a real factor `z − r`. The nonreal roots come in conjugate pairs with equal multiplicities, and each pair of factors multiplies to a real quadratic with negative discriminant. So after pairing, every factor has real coefficients. Example: `z³ − 3z² + 4z − 2 = (z − 1)(z² − 2z + 2)`, and `z² − 2z + 2` has discriminant −4.

*Every real polynomial of odd degree has a real root.* Count the roots with multiplicity: the total is the degree, an odd number. The nonreal roots can be grouped in pairs, so their count is even. Odd minus even is odd, and an odd number is not zero. So at least one root is real. Both cubics above show it: one real root each (1 and −2) and one conjugate pair.

**In Python, line by line.**

<!-- run:066-11 -->
```python
def evaluate(coefficients, z):
    value = 0
    for coefficient in coefficients:
        value = value * z + coefficient
    return value

real_p = [1, -3, 4, -2]
z = 2 + 3j
print("real coefficients:  p(conj z) =", evaluate(real_p, z.conjugate()), "  conj(p(z)) =", evaluate(real_p, z).conjugate())
print("root 1+i:", evaluate(real_p, 1 + 1j), "  its conjugate 1-i:", evaluate(real_p, 1 - 1j))

complex_p = [1, -1j]
print("complex coefficients, p(z) = z - i:  p(i) =", evaluate(complex_p, 1j), "  p(-i) =", evaluate(complex_p, -1j))

alpha = 1 + 2j
pair = [1, -(alpha + alpha.conjugate()), alpha * alpha.conjugate()]
print("(z - alpha)(z - conj alpha) has coefficients", [complex(c).real for c in pair], " imaginary parts:", [complex(c).imag + 0.0 for c in pair])
a, b = alpha.real, alpha.imag
print("formula z^2 - 2a z + (a^2 + b^2):", [1, -2 * a, a * a + b * b], "  discriminant -4 b^2 =", -4 * b * b)
```
<!-- out:066-11 -->
```text
real coefficients:  p(conj z) = (-25+15j)   conj(p(z)) = (-25+15j)
root 1+i: 0j   its conjugate 1-i: 0j
complex coefficients, p(z) = z - i:  p(i) = 0j   p(-i) = -2j
(z - alpha)(z - conj alpha) has coefficients [1.0, -2.0, 5.0]  imaginary parts: [0.0, 0.0, 0.0]
formula z^2 - 2a z + (a^2 + b^2): [1, -2.0, 5.0]   discriminant -4 b^2 = -16.0
```

- Lines 1 to 5: `evaluate` is Horner's rule again.
- Line 9: the two sides of `p(conj(z)) = conj(p(z))` at `z = 2 + 3i`. Both print `(-25+15j)`, the number found by hand.
- Line 10: the root `1 + i` and its conjugate both give `0j`.
- Lines 12 and 13: the counterexample `z − i`. `p(i)` is `0j`; `p(−i)` is `-2j`.
- Lines 15 to 17: the pair quadratic for `α = 1 + 2i`. The three coefficients are `1.0, -2.0, 5.0` and their imaginary parts are all `0.0`.
- Lines 18 and 19: the formula `z² − 2a z + (a² + b²)` gives the same three coefficients, and the discriminant `−4b²` is `-16.0`.

**Common mistake.** Applying the pairing rule to a polynomial whose coefficients are not all real, or to the eigenvalues of a matrix whose entries are not all real. The rule needs real coefficients. The reverse slip also occurs: "the roots are `2 + i` and `3 − i`, so they are conjugates". Conjugates have the **same** real part and opposite imaginary parts: the conjugate of `2 + i` is `2 − i`.

**Why a researcher cares.** Weight matrices, Jacobians and recurrence matrices in machine learning have real entries, so their characteristic polynomials have real coefficients, and their nonreal eigenvalues come in conjugate pairs. The NumPy documentation for `numpy.linalg.eig` states the same fact as a property of its output: for a real input the eigenvalues are real or occur in conjugate pairs. Two practical consequences. First, a plot of the eigenvalues of a real matrix in the complex plane is symmetric about the real axis; an asymmetric plot signals a bug or a matrix that is not real. Second, a conjugate pair `ρ cis(±φ)` is one two-dimensional real behaviour, not two separate ones: a rotation by φ combined with a scaling by ρ in a suitable real basis, which need not preserve lengths and angles in the original coordinates. The parts below on rotation matrices and on recurrences make that precise.

## Eigenvalue existence now has a proof

Fix n≥1 and an n-by-n complex matrix A. Define `χ_A(t)=det(tI−A)`. The signed permutation formula from 065 makes this a polynomial in t. Its leading term is t^n: the identity permutation can choose t from every diagonal entry, while any other permutation uses an off-diagonal entry somewhere and cannot supply n such factors. Thus χ_A is monic of degree n.

The determinant criterion already proved in 065 gives

```text
χ_A(lambda)=0
  ⇔ lambda I−A is singular
  ⇔ (lambda I−A)v=0 for some v≠0
  ⇔ Av=lambda v for some v≠0.
```

Factorization supplies n eigenvalues counted with algebraic multiplicity. A real matrix can be regarded as acting on complex coordinate vectors by using the same entries; it therefore has complex eigenvalues, but need not have any real ones. A quarter-turn in the real plane is an example.

### Step by step: the characteristic polynomial, and the eigenvalues of a rotation found by hand

The section above connects the two halves of the lesson. Eigenvalues are roots of a polynomial; every polynomial of positive degree has a complex root; so every square matrix has a complex eigenvalue. This part computes characteristic polynomials by hand and then treats in full the example the section ends on: a rotation of the real plane, whose eigenvalues are not real.

#### Idea 1: the characteristic polynomial of a 2-by-2 matrix

**How to think about it.** An **eigenvector** of a square matrix A is a nonzero vector v that A sends to a multiple of itself: `A v = λ v`. The multiple λ is the **eigenvalue**. ([Lesson 026](../03_linear_algebra/026_determinants_and_eigenvalues.md) introduced both.) Rewrite the equation as `(λI − A) v = 0`. A nonzero v solving it exists exactly when the matrix `λI − A` is singular, and by lesson 065 that is exactly when `det(λI − A) = 0`. So the eigenvalues are the numbers λ at which the function `χ_A(t) = det(tI − A)` is zero.

For a 2-by-2 matrix the function can be written out completely.

**By hand, every step.** Let `A = [[a, b], [c, d]]`.

1. `tI = [[t, 0], [0, t]]`.
2. `tI − A = [[t − a, −b], [−c, t − d]]`.
3. Determinant of a 2-by-2 matrix: product of the diagonal minus product of the off-diagonal: `(t − a)(t − d) − (−b)(−c)`.
4. Expand the first product: `t² − d t − a t + a d = t² − (a + d) t + a d`.
5. The second product: `(−b)(−c) = b c`.
6. So `χ_A(t) = t² − (a + d) t + (a d − b c)`.

Read off the two coefficients: `a + d` is the trace of A, and `a d − b c` is its determinant. For every 2-by-2 matrix,

```text
χ_A(t) = t² − tr(A) t + det(A).
```

The polynomial is monic (the coefficient of `t²` is 1) and of degree 2, as the section says for general n. The next section proves the trace and determinant pattern for every size.

With numbers: `A = [[1, −2], [1, 3]]`.

1. Trace: `1 + 3 = 4`.
2. Determinant: `1 × 3 − (−2) × 1 = 3 + 2 = 5`.
3. `χ_A(t) = t² − 4t + 5`.
4. Discriminant: `16 − 20 = −4`. Square roots: `±2i`.
5. Eigenvalues: `(4 ± 2i)/2 = 2 ± i`.

A matrix with four real entries, and neither eigenvalue is real. They are a conjugate pair, as the previous section requires for a polynomial with real coefficients.

**Say it aloud.**

- `χ_A(t) = det(tI − A)`: "chi sub A of t is the determinant of t I minus A". "Chi" is pronounced "kye", to rhyme with "sky".
- `A v = λ v`: "A v equals lambda v". By meaning: "A sends v to a multiple of itself; lambda is the multiple."
- "lambda is an eigenvalue of A exactly when chi sub A of lambda is zero."
- "Over the complex numbers" or "over C": the entries of eigenvectors and the eigenvalues are allowed to be complex. "Over the reals": they are required to be real. Always say which one is meant when a matrix is said to "have" or "not have" eigenvalues.

#### Idea 2: the quarter turn

**How to think about it.** The matrix `Q = [[0, −1], [1, 0]]` turns every vector of the real plane a quarter turn counterclockwise: `Q (1, 0) = (0, 1)` and `Q (0, 1) = (−1, 0)`. An eigenvector would be a nonzero vector that stays on its own line through the origin. A quarter turn moves every nonzero vector to a perpendicular one. So there is no real eigenvector, and geometry alone predicts that the eigenvalues cannot be real.

**By hand, every step.**

1. Trace of Q: `0 + 0 = 0`. Determinant: `0 × 0 − (−1) × 1 = 1`.
2. `χ_Q(t) = t² − 0 t + 1 = t² + 1`.
3. Roots: `t² = −1`, so `t = i` or `t = −i`.
4. Eigenvector for `λ = i`: solve `(Q − iI) v = 0`. The matrix is `[[−i, −1], [1, −i]]`.
5. First row: `−i v_1 − v_2 = 0`, so `v_2 = −i v_1`.
6. Second row: `v_1 − i v_2 = 0`. Substitute `v_2 = −i v_1`: `v_1 − i(−i v_1) = v_1 + i² v_1 = v_1 − v_1 = 0`. The second row adds no new condition. (It had to be so: the matrix is singular, so its rows are dependent.)
7. Choose `v_1 = 1`: `v = (1, −i)`.
8. Check: `Q v = (0 × 1 + (−1)(−i), 1 × 1 + 0 × (−i)) = (i, 1)`. And `i v = (i, −i²) = (i, 1)`. Equal.
9. Eigenvector for `λ = −i`: by the same steps with i replaced by −i, `v = (1, i)`. Check: `Q (1, i) = (−i, 1)` and `−i (1, i) = (−i, −i²) = (−i, 1)`. Equal.

(This is exercise 11.) The two eigenvectors are conjugates of each other, entry by entry, as are the two eigenvalues. For a real matrix this always happens: conjugate the equation `Q v = λ v` and use that Q is real.

#### Idea 3: rotation by any angle

**How to think about it.** The rotation of the plane by the angle θ, counterclockwise, has the matrix

```text
R(θ) = [[cos θ, −sin θ],
        [sin θ,  cos θ]].
```

(Its columns are the images of `(1, 0)` and `(0, 1)`: the first lands on `(cos θ, sin θ)`, the second on `(−sin θ, cos θ)`.) The quarter turn is `R(90°)`.

**By hand, every step.** General θ, writing `c = cos θ` and `s = sin θ`.

1. Trace: `c + c = 2c`.
2. Determinant: `c × c − (−s) × s = c² + s² = 1`.
3. `χ_R(t) = t² − 2c t + 1`.
4. Discriminant: `4c² − 4 = −4(1 − c²) = −4s²`.
5. Its square roots: `±2s i`.
6. Eigenvalues: `(2c ± 2s i)/2 = c ± s i = cos θ ± i sin θ`.

In the notation of this lesson: the eigenvalues of the rotation by θ are `cis(θ)` and `cis(−θ)`. Their modulus is `√(c² + s²) = 1`. Their angles are θ and −θ.

7. Eigenvector for `λ = c + s i`: `R − λI = [[−s i, −s], [s, −s i]]`. First row: `−s i v_1 − s v_2 = 0`. If `s ≠ 0`, divide by −s: `i v_1 + v_2 = 0`, so `v_2 = −i v_1`. Take `v = (1, −i)`.
8. Check the first entry of `R v`: `c × 1 + (−s)(−i) = c + s i`. That is `λ × 1`. Check the second: `s × 1 + c × (−i) = s − c i`. And `λ × (−i) = −c i − s i² = s − c i`. Equal.

The eigenvector `(1, −i)` does not depend on θ. Every rotation of the plane has the same two complex eigenvectors, `(1, −i)` and `(1, i)`; only the eigenvalues change with the angle.

With the specific angle `θ = 60°`: `c = 1/2`, `s = √3/2 ≈ 0.866025`. Trace 1, determinant 1, `χ(t) = t² − t + 1`, discriminant −3, eigenvalues `1/2 ± (√3/2) i ≈ 0.5 ± 0.866025i`.

**How to think about it.** What the complex eigenvalues of a rotation mean geometrically. Four statements, each with its reason.

1. *No real direction is kept.* For a real vector `x = (x_1, x_2)`, the determinant of the 2-by-2 matrix with columns x and `R x` is `x_1 (s x_1 + c x_2) − x_2 (c x_1 − s x_2) = s (x_1² + x_2²)`. By lesson 065 that determinant is zero exactly when x and `R x` are dependent, that is, on one line. It equals `sin θ` times the squared length of x. So unless `sin θ = 0`, no nonzero real x stays on its line. A real eigenvalue would need a real eigenvector; there is none; the eigenvalues must be nonreal.
2. *The exceptions are θ = 0° and θ = 180°.* There `sin θ = 0` and the eigenvalues `cos θ ± 0i` are real: 1 (the identity keeps every vector) and −1 (the half turn reverses every vector, which keeps every line).
3. *Modulus 1 means no stretching.* A real eigenvalue 3 stretches its direction by 3. A rotation changes no lengths, and its eigenvalues have modulus 1.
4. *The angle of the eigenvalue is the angle of rotation.* Read the plane as the complex plane: the vector `(x, y)` is the number `x + iy`. Then `cis(θ) × (x + iy) = (c x − s y) + i (s x + c y)`, and the pair `(c x − s y, s x + c y)` is exactly `R(θ) (x, y)`. So the rotation matrix **is** multiplication by the complex number `cis(θ)`, written in real coordinates. Its eigenvalue `cis(θ)` is that multiplier.

A real 2-by-2 matrix with nonreal eigenvalues `cis(±θ)` acts as a rotation in a suitable real basis. That basis need not be orthonormal, so this does **not** promise a Euclidean rotation in the original coordinates. For example, `M = [[1, −1], [1, 0]]` has characteristic polynomial `t² − t + 1` and eigenvalues `cis(±60°)`, but sends `(1, 0)` to `(1, 1)`: its length changes from 1 to √2. An orthogonal matrix does preserve Euclidean lengths. More generally, a nonreal conjugate pair describes an invariant real plane (a plane mapped into itself) with rotation and scaling in suitable coordinates; a real eigenvalue gives a kept line. These blocks span the whole space when the matrix is diagonalizable over C. Defective matrices need additional couplings: `[[2, 1], [0, 2]]` has only one eigenvector direction and sends `(x, y)` to `(2x + y, 2y)`, with a shear term y in the first coordinate.

What does the complex eigenvector mean? Split `v = (1, −i)` into real and imaginary parts: `v = (1, 0) + i (0, −1)`. Call them `a = (1, 0)` and `b = (0, −1)`. Separating real and imaginary parts in `R (a + i b) = (c + s i)(a + i b)` gives two real equations: `R a = c a − s b` and `R b = s a + c b`. The two real vectors a and b span the plane, and the equations say how they turn into each other. For a general real matrix with nonreal eigenvalue `c + si`, the same equations hold. The vectors a and b are independent: if they lay on one real line, v would be a nonzero complex multiple of a real vector d, forcing `Md = (c + si)d`, impossible for real Md and nonzero real d when `s ≠ 0`. In the basis `(a, −b)` the matrix is `[[c, −s], [s, c]]`. This proves the rotation-and-scaling statement in suitable coordinates; only an orthonormal basis transfers its lengths and angles unchanged to the original coordinates. Check the first: `R (1, 0) = (c, s)` and `c (1, 0) − s (0, −1) = (c, s)`. Equal.

**Picture.**

![Two panels of unit vectors and where a matrix moves them. Left: for the symmetric matrix with rows (2.5, 0.5) and (0.5, 2.5), four of the eight vectors are moved along their own line (thick solid arrows) and four are moved off it (dashed arrows). Right: for the rotation by 60 degrees, every one of twelve unit vectors is moved off its own line by the same angle.](../../figures/066_rotation_eigen.png)

What to look at. Each grey arrow is a unit vector x. The arrow starting at its tip shows where the matrix moves it: from x to M x. In the left panel, the matrix is symmetric. Along the two diagonals the moving arrow continues in the same line as the grey arrow (thick solid arrows): those x are eigenvectors, with eigenvalues 3 (the long ones, direction (1, 1)) and 2 (direction (1, −1)). The other four vectors are pushed off their lines (dashed). In the right panel, the matrix is the rotation by 60°. Every moving arrow is a chord of the circle making the same angle with its grey arrow. None continues along its grey arrow. No real eigenvector exists, and the picture shows why.

**In Python, line by line.**

<!-- run:066-12 -->
```python
import cmath
import math

import numpy as np

theta = math.pi / 3
c, s = math.cos(theta), math.sin(theta)
R = np.array([[c, -s], [s, c]])
print("R =", np.round(R, 6).tolist())
print("trace =", round(2 * c, 6), "  determinant =", round(c * c + s * s, 6))
discriminant = (2 * c) ** 2 - 4
print("discriminant of t^2 - (trace) t + det:", round(discriminant, 6))
by_hand = [(2 * c + cmath.sqrt(discriminant)) / 2, (2 * c - cmath.sqrt(discriminant)) / 2]
print("eigenvalues by the quadratic formula:", [complex(round(v.real, 6), round(v.imag, 6)) for v in by_hand])
print("cos(theta) + i sin(theta):", complex(round(c, 6), round(s, 6)))
for value in by_hand:
    print("  modulus", round(abs(value), 6), " angle in degrees", round(math.degrees(cmath.phase(value)), 4))

values, vectors = np.linalg.eig(R)
print("numpy.linalg.eig:", [complex(round(v.real, 6), round(v.imag, 6)) for v in values])

v = np.array([1, -1j])
print("R v for v = (1, -i):", np.round(R @ v, 6).tolist())
print("cis(theta) times v: ", np.round(by_hand[0] * v, 6).tolist())

areas = []
for k in range(360):
    x = np.array([math.cos(math.radians(k)), math.sin(math.radians(k))])
    y = R @ x
    area = x[0] * y[1] - x[1] * y[0]
    areas.append(area)
    assert abs(area - s) < 1e-12
print("360 unit directions: min det", round(min(areas), 6), "max det", round(max(areas), 6))
print("every sampled determinant agrees with sin(theta) within 1e-12:", all(abs(area - s) < 1e-12 for area in areas))
```
<!-- out:066-12 -->
```text
R = [[0.5, -0.866025], [0.866025, 0.5]]
trace = 1.0   determinant = 1.0
discriminant of t^2 - (trace) t + det: -3.0
eigenvalues by the quadratic formula: [(0.5+0.866025j), (0.5-0.866025j)]
cos(theta) + i sin(theta): (0.5+0.866025j)
  modulus 1.0  angle in degrees 60.0
  modulus 1.0  angle in degrees -60.0
numpy.linalg.eig: [(0.5+0.866025j), (0.5-0.866025j)]
R v for v = (1, -i): [(0.5+0.866025j), (0.866025-0.5j)]
cis(theta) times v:  [(0.5+0.866025j), (0.866025-0.5j)]
360 unit directions: min det 0.866025 max det 0.866025
every sampled determinant agrees with sin(theta) within 1e-12: True

```

- Lines 6 to 8: the rotation matrix for 60° (`math.pi / 3` radians).
- Line 10: trace `1.0` and determinant `1.0`.
- Lines 11 and 12: the discriminant of `t² − (trace) t + det`, which is `-3.0`.
- Lines 13 and 14: the quadratic formula with `cmath.sqrt`. The eigenvalues print as `(0.5+0.866025j)` and `(0.5-0.866025j)`.
- Line 15: `cos θ + i sin θ` is the same number as the first eigenvalue.
- Lines 16 and 17: both have modulus `1.0`; the angles are `60.0` and `-60.0` degrees.
- Lines 19 and 20: `np.linalg.eig(R)` returns a pair: the array of eigenvalues and a matrix whose columns are eigenvectors. For this real input the eigenvalues come back as complex numbers, the same pair.
- Lines 22 to 24: the hand eigenvector `(1, −i)`. `R @ v` and `cis(θ) v` print the same two entries.
- Lines 26 to 34: collect the determinants for 360 real unit directions. Both extrema round to `0.866025` (six decimal places), and the assertion checks each value against `sin 60°` within `1e-12`. This tests the sampled directions; the earlier identity `det(x, Rx) = sin θ · ‖x‖²` proves the statement for every real direction.

The next program shows a mistake that produces a wrong answer without any error message.

<!-- run:066-15 -->
```python
import numpy as np

Q = np.array([[0.0, -1.0], [1.0, 0.0]])
print("eig (general matrices):   ", np.linalg.eigvals(Q).tolist())
print("eigvalsh (symmetric only):", np.linalg.eigvalsh(Q).tolist())
symmetric_copy = np.array([[0.0, 1.0], [1.0, 0.0]])
print("eigenvalues of [[0, 1], [1, 0]]:", np.linalg.eigvals(symmetric_copy).tolist())
v = np.array([1.0, 1.0])
print("Q times (1, 1) =", (Q @ v).tolist(), " which is not a multiple of (1, 1)")
```
<!-- out:066-15 -->
```text
eig (general matrices):    [1j, -1j]
eigvalsh (symmetric only): [-1.0, 1.0]
eigenvalues of [[0, 1], [1, 0]]: [(1+0j), (-1+0j)]
Q times (1, 1) = [-1.0, 1.0]  which is not a multiple of (1, 1)
```

- Line 4: `np.linalg.eigvals` on the quarter turn returns `[1j, -1j]`. Correct.
- Line 5: `np.linalg.eigvalsh` returns `[-1.0, 1.0]`. Wrong for this matrix. The "h" stands for **Hermitian**: `A = conj(A)ᵀ`, meaning transpose and conjugate each entry. For real matrices this reduces to symmetry, `A = Aᵀ`. All inputs in this snippet are real, which is the scope of its printed label "symmetric only". The function uses one triangle under this contract. Here it read the lower triangle, treated the matrix as `[[0, 1], [1, 0]]`, and returned that matrix's eigenvalues.
- Line 7 confirms it: the eigenvalues of `[[0, 1], [1, 0]]` are 1 and −1.
- Line 9: a direct check that 1 is not an eigenvalue of Q with the eigenvector `(1, 1)` that the symmetric matrix has: `Q (1, 1) = (−1, 1)`.

**Common mistake.** Saying "a rotation matrix has no eigenvalues". Over the real numbers it has none (unless the angle is 0° or 180°). Over the complex numbers it has two, and this section proves that every square matrix has at least one. State the field. Another mistake is using `eigvalsh` or `eigh` outside their real-symmetric or complex-Hermitian contract. The real quarter turn above shows that the result can look plausible and still be wrong. Ordinary symmetry is not the test for complex inputs: `H = [[0, −i], [i, 0]]` satisfies `Hᵀ = −H ≠ H` but `conj(H)ᵀ = H`. Its characteristic polynomial is `t² − 1`, with roots −1 and 1; `np.linalg.eigvalsh(H)` returns those values. The [eigvalsh documentation](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html) says “complex Hermitian or real symmetric matrix”; [eigh](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html) has the same contract (both opened for this review, dated 2026-12-08).

**Why a researcher cares.** The main tutorial's linear algebra foundations make this exact point with the quarter turn: "Not every real matrix has real eigenvectors" ([section 20, "Eigenvalues and power iteration"](../../../tutorial/00_math_foundations_2_linear_algebra.md)), and cite this lesson for the existence proof. It matters in practice whenever a real matrix is not symmetric: the Jacobian of a recurrent update, the transition matrix of a linear state-space model, the matrix of an optimizer with momentum. Their eigenvalues can be complex, and the method that assumes otherwise (power iteration for a real dominant eigenvalue, `eigh`, a real "spectrum" plot) gives output that looks plausible and is wrong. In rotary position embeddings the matrix applied to each pair of coordinates is `R(mθ)`; its eigenvalues `cis(±mθ)` have modulus 1, which is the eigenvalue form of the statement in the RoFormer paper that the rotary matrix is orthogonal and so preserves the length of the vector it encodes ([Chapter 17, section 17.4](../../../tutorial/17_linear_algebra_deeper.md)).

### Step by step: the discrete Fourier transform, from the eigenvectors of a cyclic shift

A rotation keeps a complex eigenvector's direction and multiplies it by a unit complex number. A cyclic shift does the same thing to a list. Its eigenvectors give us the **discrete Fourier transform**, or **DFT**: a way to describe a finite list by how much of each rotating pattern it contains. We will build that description from a matrix, rather than begin with a transform command.

We use `cis(θ) = cos θ + i sin θ` first. The equivalent notation is `e^(iθ)`. [Lesson 018, “from cis(θ) to e^(iθ)”](../02_algebra/018_complex_numbers_and_rotations.md#step-by-step-from-cisθ-to-eiθ) explains that bridge. All angles below are in radians. The arguments here use its angle-addition law; they need no new fact about infinite series.

#### 1. Write a cyclic shift as a matrix

**Say it aloud.** “Cyclic” means that the end wraps around to the beginning. Read `Sx` as “S times the column vector x”: move each entry one place to the right in the displayed list, with the last entry returning to the first slot. Do not say “add one to every entry.” We change positions, not values.

**How to think about it.** The input is a list of `N` real or complex numbers, treated as a column vector. Here `N` is a positive integer. We number slots `0, ..., N−1`, as Python does. Each entry is one **sample**, a value at one position. Samples can have physical units; the matrix entries are dimensionless. We assume equally spaced positions when interpreting frequency. The shift and the number of slots stay fixed; the list varies. No entry is discarded or replaced by zero.

For `N = 4`, take `x = (1, 2, 3, 4)`. The desired output is `(4, 1, 2, 3)`. The matrix has one 1 in each row, selecting the input for that output slot:

```text
    [0 0 0 1]       [x_0]     [x_3]
S = [1 0 0 0],  x = [x_1], Sx=[x_0].
    [0 1 0 0]       [x_2]     [x_1]
    [0 0 1 0]       [x_3]     [x_2]
```

**By hand, every step.** Use the row-times-column rule.

1. Row 0 gives `0·1 + 0·2 + 0·3 + 1·4`. (Matrix multiplication.)
2. The four products are `0, 0, 0, 4`. (Multiply.)
3. Their sum is `4`. (Add.)
4. Row 1 gives `1·1 + 0·2 + 0·3 + 0·4`. (Matrix multiplication.)
5. The products are `1, 0, 0, 0`. (Multiply.)
6. Their sum is `1`. (Add.)
7. Row 2 gives `0·1 + 1·2 + 0·3 + 0·4`. (Matrix multiplication.)
8. The products are `0, 2, 0, 0`. (Multiply.)
9. Their sum is `2`. (Add.)
10. Row 3 gives `0·1 + 0·2 + 1·3 + 0·4`. (Matrix multiplication.)
11. The products are `0, 0, 3, 0`. (Multiply.)
12. Their sum is `3`. (Add.)
13. Check by moving the list directly: take its last entry, 4, then append the first three entries, 1, 2, 3. The two routes give `(4, 1, 2, 3)`.

For general `N`, define `S_(n,m) = 1` when `m = (n−1) mod N`, and 0 otherwise. The notation “mod N” means the remainder after division by `N`, chosen in `0, ..., N−1`; in particular `(−1) mod N = N−1`. Thus `(Sx)_n = x_((n−1) mod N)`. Say “output slot n takes input slot n minus one, wrapping around.” This specifies an `N × N` matrix. It also fixes the direction; reversing the shift will reverse the eigenvalue angles.

#### 2. Find and check all four eigenvectors

**Say it aloud.** Read `ω = cis(2π/4) = e^(2πi/4) = i` as “omega is the unit number at one quarter turn, which is i.” Read `v_k = (1, ω^k, ω^(2k), ω^(3k))` as “v sub k has entries one, omega to k, omega to twice k, omega to three times k.” By meaning: successive entries advance by the same angle. `k` labels a whole vector; it is not a coordinate of that vector.

**How to think about it.** An eigenvector must satisfy `Sv = λv`, with v nonzero. Find its entries from that equation before checking the candidates.

First define the reciprocal powers we will need. For nonzero z, `z^(−1) = 1/z` is its multiplicative inverse: multiplying it by z gives 1. For a positive integer m, define `z^(−m) = (1/z)^m`; also `z^0 = 1`. Zero has no reciprocal. For a unit number `u = cis(θ)`, the angle-addition rule gives

```text
cis(θ) cis(−θ) = cis(θ−θ) = cis(0) = 1.
```

Thus `u^(−1) = cis(−θ) = conj(u)`, and `u^(−m) = cis(−mθ)`. Say “u to minus m is the m-th power of its reciprocal,” not “minus u to m.” For i, `i(−i) = −i² = 1`, so `i^(−1) = −i`, `i^(−2) = (−i)² = −1`, and `i^(−3) = (−i)³ = i`. The reciprocal equals the conjugate here because the modulus is 1; it need not do so for other nonzero complex numbers.

**By hand, every step.** Write `v = (v_0,v_1,v_2,v_3)` temporarily, with subscripts naming its entries rather than different eigenvectors.

1. The four rows of `Sv = λv` give `v_3 = λv_0`, `v_0 = λv_1`, `v_1 = λv_2`, and `v_2 = λv_3`. (Matrix multiplication.)
2. If λ were zero, these equations would make every entry zero. Thus `λ ≠ 0`. (An eigenvector is nonzero.)
3. Divide the second row by λ: `v_1 = λ^(−1)v_0`.
4. Divide the third row by λ: `v_2 = λ^(−1)v_1 = λ^(−2)v_0`. (Substitution.)
5. Divide the fourth row by λ: `v_3 = λ^(−1)v_2 = λ^(−3)v_0`.
6. If `v_0 = 0`, steps 3–5 make all entries zero. Therefore `v_0 ≠ 0`; divide the whole vector by `v_0` to choose its first entry as 1. (Scaling preserves the eigenvector equation.)
7. The first row now says `λ^(−3) = λ`. Multiply by `λ³` to get `1 = λ⁴`. (The wraparound row.)
8. Choose each fourth root as `λ_k = ω^(−k)`, where `ω = i` and `k = 0,1,2,3`. Its reciprocal is `ω^k`, so the successive entries are `1, ω^k, ω^(2k), ω^(3k)`.

Return to `v_k` as the name of the whole k-th vector. Each starts with 1, so none is zero. We know `i² = −1`, then `i³ = −i`, then `i⁴ = 1`. Powers repeat after four steps. Substituting `k = 0, 1, 2, 3` gives

```text
v_0 = (1,  1,  1,  1)
v_1 = (1,  i, −1, −i)
v_2 = (1, −1,  1, −1)
v_3 = (1, −i, −1,  i).
```

**By hand, every step.** Check each candidate with one full matrix-vector product. In each row below the first equality applies S's rows; the second removes zero terms. The comparison on the next line multiplies the candidate by a scalar independently.

```text
S v_0 = (0·1+0·1+0·1+1·1,
         1·1+0·1+0·1+0·1,
         0·1+1·1+0·1+0·1,
         0·1+0·1+1·1+0·1)
      = (1, 1, 1, 1).
1 v_0 = (1, 1, 1, 1).                         λ_0 = 1

S v_1 = (0·1+0·i+0·(−1)+1·(−i),
         1·1+0·i+0·(−1)+0·(−i),
         0·1+1·i+0·(−1)+0·(−i),
         0·1+0·i+1·(−1)+0·(−i))
      = (−i, 1, i, −1).
(−i)v_1 = (−i, −i², i, i²)
        = (−i, 1, i, −1).                     λ_1 = −i

S v_2 = (0·1+0·(−1)+0·1+1·(−1),
         1·1+0·(−1)+0·1+0·(−1),
         0·1+1·(−1)+0·1+0·(−1),
         0·1+0·(−1)+1·1+0·(−1))
      = (−1, 1, −1, 1).
(−1)v_2 = (−1, 1, −1, 1).                     λ_2 = −1

S v_3 = (0·1+0·(−i)+0·(−1)+1·i,
         1·1+0·(−i)+0·(−1)+0·i,
         0·1+1·(−i)+0·(−1)+0·i,
         0·1+0·(−i)+1·(−1)+0·i)
      = (i, 1, −i, −1).
i v_3 = (i, −i², −i, i²)
      = (i, 1, −i, −1).                       λ_3 = i
```

Each pair agrees after using `i² = −1`. Notice the sign: the entries of `v_1` advance counterclockwise, but a rightward shift multiplies the whole vector by `−i`, a clockwise quarter turn.

Why roots of unity? Shift the four-number example repeatedly:

```text
(1, 2, 3, 4) → (4, 1, 2, 3) → (3, 4, 1, 2)
             → (2, 3, 4, 1) → (1, 2, 3, 4).
```

Every slot returns after four shifts, whatever its value. For general `N`, `S^N = I`: shifting `N` times is the identity map. Here is the eigenvalue consequence, with each assumption used.

1. Assume `Sv = λv` with `v ≠ 0`. (Eigenvector definition.)
2. Apply S again: `S²v = S(λv)`. (Substitute once.)
3. Move the scalar outside: `S²v = λSv`. (Linearity.)
4. Substitute `Sv = λv`: `S²v = λ²v`.
5. Starting from step 1, apply S another `N−1` times in total to get `S^Nv = λ^Nv`. Each application raises both exponents by one, as steps 2–4 show. For `N = 1`, step 1 already gives the result. (Induction.)
6. Replace `S^N` by I: `v = λ^Nv`. (Cyclic shift property.)
7. Choose a nonzero coordinate of v and divide by it: `λ^N = 1`. (The assumption `v ≠ 0` permits this.)

This proves that every eigenvalue must be an `N`-th root of unity. It does not yet prove that every root occurs. Construct the vectors to prove that part: set `ω = cis(2π/N) = e^(2πi/N)` and `(v_k)_n = ω^(nk)` for `n,k = 0, ..., N−1`. In every slot `n = 1, ..., N−1`, no wrap is needed: `(Sv_k)_n = ω^((n−1)k) = ω^(−k)ω^(nk)`. In slot 0, the wrapped entry is `ω^((N−1)k) = ω^(Nk)ω^(−k) = ω^(−k)`, since `ω^N = 1`. Thus every slot satisfies `Sv_k = ω^(−k)v_k`. All `N` roots occur as the eigenvalues `λ_k = cis(−2πk/N) = e^(−2πik/N)`. The four matrix-vector products are independent checks of this general argument at `N = 4`.

#### 3. Turn the eigenvectors into coordinates: the DFT and its inverse

**Say it aloud.** Read

```text
X_k = Σ_(n=0)^(N−1) x_n · cis(−2πkn/N)
    = Σ_(n=0)^(N−1) x_n · e^(−2πikn/N)
```

as “capital X sub k is the sum, over n from zero through N minus one, of x sub n times cis of minus two pi k n divided by N.” By meaning: compare the list with the k-th rotating pattern and add the matches. Do not read `X_k` as “x to the k”: it is a coefficient with an index. Lowercase x holds the samples; uppercase X holds their DFT.

**How to think about it.** Coordinates require a basis and a scale for each basis vector. We use this lesson's `conj` notation to define the **complex inner product**:

```text
⟨u, v⟩ = Σ_(n=0)^(N−1) conj(u_n) v_n.
```

Say “the inner product of u and v: conjugate each entry of u, multiply by the matching entry of v, and sum.” The first argument is conjugated. This makes `⟨u,u⟩ = Σ|u_n|²`, a nonnegative squared length. Without that conjugate, even the nonzero vector `(1,i)` would give `1 + i² = 0`. This extends the real dot product; it does not use a later theorem about complex matrices. Vectors are **orthogonal** here when this inner product is zero.

Because `conj(cis θ) = cis(−θ)`, our definition says `X_k = ⟨v_k,x⟩`. A **bin** is one output slot k, together with its pattern. Calling the DFT “the coordinates of x in that eigenvector basis” requires one scaling detail. The vectors `v_k` above have squared length N, not 1. Their expansion coefficients are `X_k/N`. Equivalently, X itself is the coordinate list in the scaled eigenvector basis `b_k = v_k/N`:

```text
x = Σ_k (X_k/N) v_k = Σ_k X_k b_k.
```

Scaling a nonzero eigenvector by `1/N` preserves its eigenvalue. We will keep the visible vectors `v_k` and write the scale in the inverse:

```text
x_n = (1/N) Σ_(k=0)^(N−1) X_k · cis(2πkn/N)
    = (1/N) Σ_(k=0)^(N−1) X_k · e^(2πikn/N).
```

Say “recover sample n by adding all pattern contributions with the plus sign in the angle `2πkn/N`, then divide by N.” The angle is zero when k or n is zero; the sign describes the formula, not a strictly positive value. Do not say “change the sign and stop.” The factor `1/N` is part of this convention.

**By hand, every step.** First check orthogonality for the four concrete vectors. For example, for `v_1` and `v_3`:

1. Conjugate the first vector: `conj(v_1) = (1, −i, −1, i)`. (Definition.)
2. Write the products: `⟨v_1,v_3⟩ = 1·1 + (−i)(−i) + (−1)(−1) + i·i`. (Inner product.)
3. Evaluate the products: `1 + (−1) + 1 + (−1)`. (Use `i² = −1`.)
4. Add: `⟨v_1,v_3⟩ = 0`. (Orthogonality.)
5. Check by the pattern ratio: `v_3` advances two extra quarter turns per slot relative to `v_1`, so the products alternate `1, −1, 1, −1`. Their sum is again zero.

Check every remaining unordered pair, not only this one. Each row lists all four conjugate products, then their sum:

| Pair | Products `conj((v_j)_n) (v_k)_n`, in slot order | Sum |
| --- | --- | --- |
| `v_0, v_1` | `1, i, −1, −i` | `0` |
| `v_0, v_2` | `1, −1, 1, −1` | `0` |
| `v_0, v_3` | `1, −i, −1, i` | `0` |
| `v_1, v_2` | `1, i, −1, −i` | `0` |
| `v_1, v_3` | `1, −1, 1, −1` | `0` |
| `v_2, v_3` | `1, i, −1, −i` | `0` |

Every diagonal pair gives products `1, 1, 1, 1`, summing to 4. Reversing a pair conjugates its sum, so the reverse pairs also give zero. This checks all entries of the **Gram matrix**, the table of pairwise inner products: it is `4I`.

Now prove the statement for any positive integer N. No infinite sum is needed.

1. Substitute the vector entries: `⟨v_j,v_k⟩ = Σ_n conj(ω^(nj)) ω^(nk)`. (Inner product definition.)
2. Conjugate each unit number: `⟨v_j,v_k⟩ = Σ_n ω^(−nj)ω^(nk)`. (Reverse its angle.)
3. Combine powers: `⟨v_j,v_k⟩ = Σ_n ω^(n(k−j))`. (Exponent addition.)
4. If `j = k`, every term is 1, so the sum is N. (N terms.)
5. If `j ≠ k`, put `r = ω^(k−j)`. Then `r ≠ 1`, since the distinct indices differ by less than N; also `r^N = 1`. (Distinct roots of unity.)
6. Write `T = 1 + r + ... + r^(N−1)`. (Name the finite sum.)
7. Multiply by r: `rT = r + r² + ... + r^N`. (Distributive law.)
8. Subtract: `(1−r)T = 1−r^N`. (Intermediate terms cancel.)
9. Use `r^N = 1`: `(1−r)T = 0`.
10. Divide by nonzero `1−r`: `T = 0`.

The cyclic-shift case is the starting point of [MIT lecture 31 on the Fourier matrix](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/resources/lecture-31-eigenvectors-of-circulant-matrices-fourier-matrix/index.html). Here is the remaining basis argument. Our inner product is **linear in its second argument**: sums distribute and scalars come out unchanged there. From the definition,

```text
⟨u, Σ_k a_k v_k⟩ = Σ_n conj(u_n) (Σ_k a_k (v_k)_n)
                 = Σ_k a_k (Σ_n conj(u_n) (v_k)_n)
                 = Σ_k a_k ⟨u,v_k⟩.
```

The middle step distributes products and reorders finite sums. In the first argument a scalar comes out conjugated: `⟨a u,v⟩ = conj(a)⟨u,v⟩`, since `conj(a u_n) = conj(a)conj(u_n)`.

Suppose `Σ_k a_k v_k = 0`, with complex scalars a_k. Fix any j and keep v_j in the first argument:

```text
0 = ⟨v_j,0⟩ = ⟨v_j,Σ_k a_k v_k⟩
  = Σ_k a_k ⟨v_j,v_k⟩
  = N a_j.
```

The last step uses the inner products proved above: zero for `k ≠ j`, N for `k = j`. Divide by positive N to get `a_j = 0`. Since j was arbitrary, every coefficient is zero. Thus the N vectors are independent in C^N and form a basis, by the finite-dimensional basis argument of lesson 025. It applies over C with the same elimination steps. Write `x = Σ_k a_k v_k` and repeat the inner product: `X_j = ⟨v_j,x⟩ = N a_j`. Division by positive N gives `a_j = X_j/N`, which proves the inverse above.

As a check by another route, substitute the definition of X into the inverse. Keep n fixed as the slot to recover. Rename the forward sum's index to m: it visits the input slots independently of n. Each sum below runs from 0 through `N−1`.

```text
X_k = Σ_m x_m cis(−2πkm/N).
```

1. Substitute this expression into the inverse sum: `(1/N)Σ_k [Σ_m x_m cis(−2πkm/N)] cis(2πkn/N)`.
2. Distribute the final factor into the inner sum: `(1/N)Σ_k Σ_m x_m cis(−2πkm/N) cis(2πkn/N)`.
3. Add the angles in each product: `(1/N)Σ_k Σ_m x_m cis(2πk(n−m)/N)`.
4. Exchange the two finite sums and take x_m outside the k sum: `Σ_m x_m [(1/N)Σ_k cis(2πk(n−m)/N)]`.

The bracket is the coefficient multiplying input `x_m`. The same finite-sum calculation makes it 1 when `m = n` and 0 otherwise. The reconstructed slot is exactly `x_n`. For `N = 1`, there are no distinct pairs; both transforms return the single input unchanged. An empty list has no `1/N` and is outside this definition.

#### 4. Transform four integers, with every product shown, then undo it

**Say it aloud.** “For each bin, multiply the four samples by that bin's four conjugated pattern entries, then add.” The order matters: `n` visits samples inside one sum; `k` selects which sum. Do not call the result a list of four frequencies: it is four complex coefficients at four fixed frequencies.

**How to think about it.** Take `x = (1, 2, 3, 4)`. With `ω = i`, the forward factors for bin k are `1, i^(−k), i^(−2k), i^(−3k)`. The minus sign comes from conjugation. We reuse the power cycle, so this example needs no decimal approximation to π.

**By hand, every step.** Each numbered line performs one kind of operation. First the forward transform.

1. Bin 0, substitute its factors: `X_0 = 1·1 + 2·1 + 3·1 + 4·1`.
2. Multiply: `X_0 = 1 + 2 + 3 + 4`.
3. Add: `X_0 = 10`.
4. Bin 1, substitute: `X_1 = 1·1 + 2·(−i) + 3·(−1) + 4·i`.
5. Multiply: `X_1 = 1 − 2i − 3 + 4i`.
6. Group real and imaginary terms: `X_1 = (1−3) + (−2+4)i`.
7. Add: `X_1 = −2 + 2i`.
8. Bin 2, substitute: `X_2 = 1·1 + 2·(−1) + 3·1 + 4·(−1)`.
9. Multiply: `X_2 = 1 − 2 + 3 − 4`.
10. Add: `X_2 = −2`.
11. Bin 3, substitute: `X_3 = 1·1 + 2·i + 3·(−1) + 4·(−i)`.
12. Multiply: `X_3 = 1 + 2i − 3 − 4i`.
13. Group real and imaginary terms: `X_3 = (1−3) + (2−4)i`.
14. Add: `X_3 = −2 − 2i`.

So `X = (10, −2+2i, −2, −2−2i)`. Now check by reconstructing every input. The inverse uses the nonnegative powers of i.

1. Slot 0: `4x_0 = 10·1 + (−2+2i)·1 + (−2)·1 + (−2−2i)·1`. (Substitution.)
2. Multiply: `4x_0 = 10 + (−2+2i) − 2 + (−2−2i)`.
3. Group terms: `4x_0 = (10−2−2−2) + (2−2)i`.
4. Add: `4x_0 = 4`.
5. Divide by 4: `x_0 = 1`.
6. Slot 1: `4x_1 = 10·1 + (−2+2i)·i + (−2)·(−1) + (−2−2i)·(−i)`. (Substitution.)
7. Distribute the complex products: `4x_1 = 10 + (−2i+2i²) + 2 + (2i+2i²)`.
8. Replace `i²` by −1: `4x_1 = 10 + (−2−2i) + 2 + (−2+2i)`.
9. Group terms: `4x_1 = (10−2+2−2) + (−2+2)i`.
10. Add: `4x_1 = 8`.
11. Divide by 4: `x_1 = 2`.
12. Slot 2: `4x_2 = 10·1 + (−2+2i)·(−1) + (−2)·1 + (−2−2i)·(−1)`. (Substitution.)
13. Multiply: `4x_2 = 10 + (2−2i) − 2 + (2+2i)`.
14. Group terms: `4x_2 = (10+2−2+2) + (−2+2)i`.
15. Add: `4x_2 = 12`.
16. Divide by 4: `x_2 = 3`.
17. Slot 3: `4x_3 = 10·1 + (−2+2i)·(−i) + (−2)·(−1) + (−2−2i)·i`. (Substitution.)
18. Distribute the complex products: `4x_3 = 10 + (2i−2i²) + 2 + (−2i−2i²)`.
19. Replace `i²` by −1: `4x_3 = 10 + (2+2i) + 2 + (2−2i)`.
20. Group terms: `4x_3 = (10+2+2+2) + (2−2)i`.
21. Add: `4x_3 = 16`.
22. Divide by 4: `x_3 = 4`.

Every recovered entry agrees with the original list. A further check is available without complex products: the constant contribution is `X_0/4 = 5/2`, the mean of the list, since `(1+2+3+4)/4 = 5/2`.

#### 5. Run the same transform three ways

**In Python, line by line.** [run here] All new snippets below were run alone. Their pasted output is from the local CPU. There is no random simulation. Exact algebra uses integers or SymPy; floating-point checks print comparisons against bounds, not processor-dependent rounding residues.

First check the hand calculations with exact symbolic arithmetic. **SymPy** is a Python library that can keep numbers and algebraic expressions exact. Here we give it integers and its exact imaginary unit `sp.I`, rather than floating-point `1j`. `import sympy as sp` gives the library the short name `sp`. `sp.Matrix` builds a matrix; `sp.eye(4)` builds the four-by-four identity. See the [SymPy introduction](https://docs.sympy.org/latest/tutorials/intro-tutorial/intro.html) and [matrix tutorial](https://docs.sympy.org/latest/tutorials/intro-tutorial/matrices.html).

<!-- run:066-24 -->
```python
import sympy as sp

S = sp.Matrix([[0, 0, 0, 1], [1, 0, 0, 0],
               [0, 1, 0, 0], [0, 0, 1, 0]])
V = sp.Matrix(4, 4, lambda n, k: sp.I ** (n * k))
print("S^4 = I:", S ** 4 == sp.eye(4))
for k in range(4):
    v = V[:, k]
    lam = sp.I ** (-k)
    print("k =", k, "eigenvalue", lam, "S v = lambda v:", S * v == lam * v)
print("conjugate Gram matrix:", (V.conjugate().T * V).tolist())
x = sp.Matrix([1, 2, 3, 4])
X = V.conjugate().T * x
print("exact DFT:", list(X))
print("exact inverse:", list((V * X / 4).applyfunc(sp.expand)))
```
<!-- out:066-24 -->
```text
S^4 = I: True
k = 0 eigenvalue 1 S v = lambda v: True
k = 1 eigenvalue -I S v = lambda v: True
k = 2 eigenvalue -1 S v = lambda v: True
k = 3 eigenvalue I S v = lambda v: True
conjugate Gram matrix: [[4, 0, 0, 0], [0, 4, 0, 0], [0, 0, 4, 0], [0, 0, 0, 4]]
exact DFT: [10, -2 + 2*I, -2, -2 - 2*I]
exact inverse: [1, 2, 3, 4]
```

- `S = sp.Matrix(...)` stores the four rows of the shift matrix.
- `V = sp.Matrix(4, 4, lambda n, k: ...)` constructs a table with row n and column k equal to `i^(nk)`. The short function after `lambda` supplies each entry; each column is one `v_k`.
- `S ** 4 == sp.eye(4)` compares the fourth matrix power with the identity. Say “four applications of S restore every vector.”
- Each loop selects column k with `V[:, k]`, sets its scalar eigenvalue to `i^(−k)`, and compares the matrix-vector product `S * v` with the scaled vector `lam * v`. SymPy prints its imaginary unit as `I`.
- `V.conjugate().T` conjugates each entry and transposes the table. Multiplying it by V forms the Gram matrix, printed as `4I`.
- `X = V.conjugate().T * x` calculates the four sums exactly. In SymPy `*` between matrices means matrix multiplication; NumPy uses `@` for that operation.
- `(V * X / 4).applyfunc(sp.expand)` applies `sp.expand` to each reconstructed entry. Expansion distributes products over sums. For example, `I*(-2 + 2*I)` becomes `-2 - 2*I`, because `I² = −1`. SymPy can leave such products unexpanded; expanding lets the cancelling terms combine so the four original integers print directly. It does not change their mathematical values. This checks the four-dimensional arithmetic without a tolerance; the general argument above proves the all-N claims.

**Route A: plain loops and `cmath`.** This route implements the sums directly. [Python's `cmath` documentation](https://docs.python.org/3.13/library/cmath.html#cmath.rect) defines `rect(r, phi)` using cosine and sine. Thus `cmath.rect(1.0, angle)` implements `cis(angle)`, equivalently `e^(i·angle)`.

<!-- run:066-25 -->
```python
import cmath
import math

x = [1, 2, 3, 4]
N = len(x)
X = []
for k in range(N):
    total = 0j
    for n in range(N):
        angle = -2 * math.pi * k * n / N
        pattern = cmath.rect(1.0, angle)
        total += x[n] * pattern
    X.append(total)
back = []
for n in range(N):
    total = 0j
    for k in range(N):
        angle = 2 * math.pi * k * n / N
        total += X[k] * cmath.rect(1.0, angle)
    back.append(total / N)
expected = [10, -2 + 2j, -2, -2 - 2j]
bound = 1e-12
print("loops vs hand, max error < 1e-12:", max(abs(a - b) for a, b in zip(X, expected)) < bound)
print("inverse vs input, max error < 1e-12:", max(abs(a - b) for a, b in zip(back, x)) < bound)
```
<!-- out:066-25 -->
```text
loops vs hand, max error < 1e-12: True
inverse vs input, max error < 1e-12: True
```

- The two imports provide complex polar coordinates and π. `x` holds four samples; `N = len(x)` stores their count.
- `X = []` starts an empty output list. `for k in range(N)` visits bins 0 through 3.
- `total = 0j` resets the sum for each bin. The inner `for n` visits every sample.
- `angle` holds `−2πkn/N`. `pattern` holds the unit complex number at that angle. Say “build the conjugated pattern entry for this bin and sample.”
- `total += x[n] * pattern` adds one product. `X.append(total)` stores the completed bin after the inner loop finishes.
- `back = []` starts the recovered list. The next outer loop fixes a sample n; its inner loop adds contributions from all bins k with the plus sign in `2πkn/N`.
- `back.append(total / N)` divides the completed sum by N exactly once.
- `expected` contains the independently computed hand answer. The bound `1e-12` is an absolute bound on each complex error for these small values; it is not a general error theorem for every N or input scale.
- Each `zip` pairs corresponding entries. `abs(a-b)` measures their complex distance. `max(...) < bound` asks whether the largest distance is below that declared bound. Both comparisons passed.

**Route B: a NumPy matrix product.** Let V contain the eigenvectors as columns. Write `V*` for its **conjugate transpose**; here the star does not mean a Python multiplication operator. Set `F = V*`. Then `X = Fx`, and `x = VX/N`. For our example,

```text
    [1   1   1   1]
F = [1  −i  −1   i].
    [1  −1   1  −1]
    [1   i  −1  −i]
```

Say “F's row k contains the conjugated entries of v sub k.” Do not say “V transpose” and omit the conjugation. [NumPy's matrix product documentation](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html) specifies the `@` operation.

<!-- run:066-26 -->
```python
import cmath
import math
import numpy as np

x = np.array([1, 2, 3, 4], dtype=np.complex128)
N = len(x)
V = np.array([[cmath.rect(1.0, 2 * math.pi * n * k / N)
               for k in range(N)] for n in range(N)])
F = V.conjugate().T
X = F @ x
back = V @ X / N
loop = np.array([sum(x[n] * cmath.rect(1.0, -2 * math.pi * k * n / N)
                     for n in range(N)) for k in range(N)])
expected = np.array([10, -2 + 2j, -2, -2 - 2j])
bound = 1e-12
print("matrix shape:", F.shape, "input/output shapes:", x.shape, X.shape)
print("matrix vs hand < 1e-12:", bool(np.max(np.abs(X - expected)) < bound))
print("matrix vs loops < 1e-12:", bool(np.max(np.abs(X - loop)) < bound))
print("inverse vs input < 1e-12:", bool(np.max(np.abs(back - x)) < bound))
print("V* V vs N I < 1e-12:", bool(np.max(np.abs(F @ V - N * np.eye(N))) < bound))
print("inner product <v1, v3> < 1e-12:", bool(abs(np.vdot(V[:, 1], V[:, 3])) < bound))
```
<!-- out:066-26 -->
```text
matrix shape: (4, 4) input/output shapes: (4,) (4,)
matrix vs hand < 1e-12: True
matrix vs loops < 1e-12: True
inverse vs input < 1e-12: True
V* V vs N I < 1e-12: True
inner product <v1, v3> < 1e-12: True
```

- `np.array(..., dtype=np.complex128)` stores x as a vector of complex floating-point values. Its shape `(4,)` is NumPy's one-dimensional representation of our column vector.
- The nested list builds V: the outer loop chooses row n; the inner loop fills columns k. Its shape is `(4, 4)`.
- `F = V.conjugate().T` performs the two operations required by the inner product. `X = F @ x` produces shape `(4,)`, one sum for each row.
- `back = V @ X / N` implements the inverse. Matrix multiplication happens before division.
- `loop` rebuilds the direct sum independently of F, using the minus sign in the angle. The hand vector remains a separate reference.
- `np.abs` takes each entry's modulus; `np.max` selects the largest. `bool` converts NumPy's truth value to the displayed Python Boolean. The comparisons cover the hand answer, the loop answer, and the recovered input.
- `F @ V` checks every inner product at once against `N * np.eye(N)`. The diagonal should be N; the other entries should be zero.
- `np.vdot(V[:, 1], V[:, 3])` checks one off-diagonal inner product separately. [Its documentation](https://numpy.org/doc/stable/reference/generated/numpy.vdot.html) specifies conjugation of the first argument, matching our definition.

**Route C: `numpy.fft.fft`.** FFT means **fast Fourier transform**, an algorithm for computing the DFT. It computes the same mathematical transform. We do not derive the faster algorithm here.

[from docs] NumPy's [DFT documentation, “Implementation details” and “Normalization”](https://numpy.org/doc/stable/reference/routines.fft.html) uses a minus sign in the forward exponential angle and a plus sign in the inverse angle. Its default is `norm="backward"`; the relevant words are “direct (forward) transforms unscaled” and “inverse (backward) transforms scaled by” `1/n`. These are exactly the signs and scales above. The name `backward` identifies which direction is scaled; it does not make `fft` run the inverse.

<!-- run:066-27 -->
```python
import cmath
import math
import numpy as np

x = np.array([1, 2, 3, 4], dtype=np.complex128)
N = len(x)
loop = np.array([sum(x[n] * cmath.rect(1.0, -2 * math.pi * k * n / N)
                     for n in range(N)) for k in range(N)])
F = np.array([[cmath.rect(1.0, -2 * math.pi * k * n / N)
               for n in range(N)] for k in range(N)])
fast = np.fft.fft(x, norm="backward")
bound = 1e-12
print("fft vs loops < 1e-12:", bool(np.max(np.abs(fast - loop)) < bound))
print("fft vs matrix < 1e-12:", bool(np.max(np.abs(fast - F @ x)) < bound))
print("fft vs hand < 1e-12:", bool(np.max(np.abs(fast - [10, -2 + 2j, -2, -2 - 2j])) < bound))
print("ifft vs input < 1e-12:", bool(np.max(np.abs(np.fft.ifft(fast, norm="backward") - x)) < bound))
```
<!-- out:066-27 -->
```text
fft vs loops < 1e-12: True
fft vs matrix < 1e-12: True
fft vs hand < 1e-12: True
ifft vs input < 1e-12: True
```

- The imports and data make this snippet independent. `loop` computes the direct sums; F holds the same factors as a table.
- `np.fft.fft(x, norm="backward")` computes the unscaled forward DFT and assigns it to `fast`.
- The first three prints compare it with the loop, matrix, and hand answers using the same absolute bound `1e-12`.
- `np.fft.ifft(fast, norm="backward")` changes the sign and includes `1/N`. The last line compares the entire recovered vector with x, including any imaginary part. It does not discard an error by taking `.real` before checking.

**Picture.**

![Four panels show the real and imaginary entries of the four eigenvectors for a right cyclic shift, with the eigenvalue of each panel stated in its title.](../../figures/066_dft_basis.png)

**Moving picture.** [Wind samples into Fourier coefficients](../../viz/pages/066_dft_winding.html) Watch the products for x = (1, 2, 3, 4) join tip to tail to give X = (10, −2+2i, −2, −2−2i). Then test the cosine with 3 cycles in 16 samples and build its magnitude spectrum. Open the file in a browser (double-click it; it needs no server and no internet). It has 8 steps with a line to say aloud at each, a test-bin slider and a signal choice, 2 questions to answer before you look, and a Python program that prints the same numbers. Compute X₀ and X₁ for the four integers by hand first.

Read the horizontal axis as sample slot n, not as time in seconds. The vertical axis is the real or imaginary value of that entry. Blue circles with solid lines show real parts; orange squares with dashed lines show imaginary parts. Lines join discrete samples only to help the eye. Start at `v_0`, which is constant. Then compare `v_1` and `v_3`: their real parts match, and their imaginary parts have opposite signs. Their shift eigenvalues also have opposite angles. These are complex vectors of length four, not four arrows in one two-dimensional plane.

#### 6. Read a coefficient as the amount of a pattern

**Say it aloud.** Read `X_0 = Σ_n x_n` as “bin zero is the sum of the samples.” Read `|X_k|` as “the modulus of coefficient k,” not “its real part.” It measures how much of that rotating pattern is present, with the convention's scale: the multiplier of `v_k` has magnitude `|X_k|/N`. The coefficient's angle, or phase, tells where the pattern starts in its cycle.

**How to think about it.** A pattern `cis(2πkn/N) = e^(2πikn/N)` advances by `2πk/N` per sample. Over N sample intervals it turns k times. Thus bin k refers to k cycles per record of N samples, or k/N cycles per sample, subject to the negative-frequency interpretation below. The sampled pattern can repeat sooner when k and N share a divisor. “k cycles” describes its angle advance, not necessarily its shortest sample period.

At k = 0 every factor in the forward sum is 1. Hence X_0 is the sum, and X_0/N is the mean. For our four integers these are 10 and `5/2`. The **spectrum** is the list of coefficients indexed by frequency; a magnitude spectrum plots their moduli. A coefficient is not a probability and need not lie between zero and one.

**By hand, every step.** For a real input, prove the **conjugate symmetry** `X_(N−k) = conj(X_k)` for `1 ≤ k ≤ N−1`.

1. Substitute the index: `X_(N−k) = Σ_n x_n cis(−2π(N−k)n/N)`. (DFT definition.)
2. Expand the angle: `−2π(N−k)n/N = −2πn + 2πkn/N`. (Distributive law.)
3. Remove the n full turns: `X_(N−k) = Σ_n x_n cis(2πkn/N)`. (Periodicity.)
4. Replace `cis(2πkn/N)` by `conj(cis(−2πkn/N))`. (Conjugate reverses angle.)
5. Use `conj(x_n) = x_n` to obtain `X_(N−k) = conj(Σ_n x_n cis(−2πkn/N))`. (Real input and conjugation of sums/products.)
6. Recognize the sum: `X_(N−k) = conj(X_k)`.
7. Check the four-number example: `X_3 = −2−2i = conj(−2+2i) = conj(X_1)`. Bin 0 is its own partner; bin 2 is too. Both are real here.

The general partner index is `(−k) mod N`. Bin 0 pairs with itself, not with a nonexistent output slot N. For even N, bin N/2 also pairs with itself. Complex input need not have this symmetry: step 5 would fail.

Now make a pure cosine with three cycles in sixteen samples:

```text
x_n = cos(2π·3n/16),     n = 0, ..., 15.
```

Say “sample the cosine after increments of three sixteenths of a full turn.” Do not include n = 16 as a seventeenth sample; it is the start of the next record. The result's two nonzero coefficients can be derived without calculating sixteen cosines individually.

1. Add the two unit numbers: `cis θ + cis(−θ) = (cos θ+i sin θ) + (cos θ−i sin θ)`. (Definition.)
2. Cancel imaginary parts: `cis θ + cis(−θ) = 2 cos θ`.
3. Divide by 2: `cos θ = (cis θ + cis(−θ))/2`. The exponential form is `(e^(iθ)+e^(−iθ))/2`.
4. Substitute `θ = 2π·3n/16`: `x_n = (v_3)_n/2 + (v_13)_n/2`. (The −3 and 13 patterns agree at integer samples, since their indices differ by 16.)
5. Read off the expansion coefficients: `a_3 = a_13 = 1/2`; every other a_k is zero. (Uniqueness of basis coordinates.)
6. Multiply by N = 16: `X_3 = X_13 = 8`. (Our DFT normalization.)
7. Check by the inverse: `x_n = (8 cis θ + 8 cis(−θ))/16`.
8. Factor `8/16`: `x_n = (cis θ + cis(−θ))/2`.
9. Use step 3: the recovered sample is `cos θ`.

A real cosine at an integer bin away from 0 and N/2 needs two complex rotating patterns, one in each direction. For `x_n = A cos(2πkn/N)` with real scale A, each of the pair has magnitude `N|A|/2`. Thus its amplitude `|A|` is `2|X_k|/N` in this case.

At k = 0, or k = N/2 when N is even, the partners coincide. The two halves then add into one pattern: `A(v_k + v_k)/2 = A v_k`. Its single coefficient is `X_k = NA`, so `|X_k| = N|A|` and `|A| = |X_k|/N`. Do not multiply by two at these bins. For example, with N = 16 and A = 3, the constant samples have `X_0 = 48`; the alternating samples `3(−1)^n` have `X_8 = 48`. Both give `48/16 = 3`. These statements concern the displayed cosine with no added phase. A complex exponential alone also needs only one bin.

**In Python, line by line.** Predict the active bins before running. The absolute bound is `1e-10`, used both for near-zero coefficients and for agreement with the exact prediction.

<!-- run:066-28 -->
```python
import numpy as np

N = 16
n = np.arange(N)
x = np.cos(2 * np.pi * 3 * n / N)
X = np.fft.fft(x, norm="backward")
bound = 1e-10
expected = np.zeros(N, dtype=np.complex128)
expected[3] = expected[13] = 8
partners = (-np.arange(N)) % N
print("bins with magnitude > 1e-10:", np.flatnonzero(np.abs(X) > bound).tolist())
print("X3 and X13 equal 8 within 1e-10:", bool(np.max(np.abs(X[[3, 13]] - 8)) < bound))
print("all bins match prediction within 1e-10:", bool(np.max(np.abs(X - expected)) < bound))
print("X0 equals sum within 1e-10:", bool(abs(X[0] - x.sum()) < bound))
print("conjugate pairs within 1e-10:", bool(np.max(np.abs(X[partners] - X.conjugate())) < bound))
print("reconstructed cosine within 1e-10:", bool(np.max(np.abs(np.fft.ifft(expected) - x)) < bound))
```
<!-- out:066-28 -->
```text
bins with magnitude > 1e-10: [3, 13]
X3 and X13 equal 8 within 1e-10: True
all bins match prediction within 1e-10: True
X0 equals sum within 1e-10: True
conjugate pairs within 1e-10: True
reconstructed cosine within 1e-10: True
```

- `n = np.arange(N)` makes sample indices 0 through 15. `x` stores the sixteen cosine values, calculated in floating point.
- `X` is their DFT. `expected` starts with sixteen complex zeros; setting slots 3 and 13 to 8 encodes the independent algebraic prediction.
- `partners = (-np.arange(N)) % N` constructs the conjugate-partner indices, including 0 mapping to 0.
- `np.flatnonzero(np.abs(X) > bound)` returns the bin indices whose magnitudes exceed the bound. It prints `[3, 13]`.
- The next two lines test those coefficients against 8 and the entire vector against the prediction. The following two test the sum identity and all conjugate partners.
- The final line inverts the predicted coefficients and checks every cosine sample. These are finite numerical checks of identities proved above, not evidence that arbitrary frequencies must lie in two bins.

#### 7. Check the total squared size: Parseval's identity

**Say it aloud.** Read

```text
Σ_(n=0)^(N−1) |x_n|² = (1/N) Σ_(k=0)^(N−1) |X_k|²
```

as “the sum of squared sample moduli equals one over N times the sum of squared coefficient moduli.” By meaning: the two descriptions account for the same total squared size. This is **Parseval's identity** for our normalization. Do not say “sum the coefficients and then square”: the squares occur before the sum.

**How to think about it.** We call this sum **energy** in the finite-vector sense. It is a sum of squared values, not automatically physical energy in joules. If samples have units U, both sides have units U². The factor `1/N` is required because the eigenvectors have squared length N. The [MIT text's Parseval statement](https://visionbook.mit.edu/image_processing_fourier.html#parsevals-theorem) uses this scaling in two dimensions; taking its second dimension to have length one gives this identity. Here we prove the one-dimensional case directly.

**By hand, every step.** First our four-number list.

1. Square each input: `1² = 1`, `2² = 4`, `3² = 9`, `4² = 16`. (Real squared modulus.)
2. Add: `1 + 4 + 9 + 16 = 30`.
3. Square the first coefficient's modulus: `|10|² = 100`.
4. Square the second's modulus: `|−2+2i|² = (−2)² + 2² = 8`. (Sum of squared real and imaginary parts.)
5. The third gives `|−2|² = 4`.
6. The fourth gives `|−2−2i|² = (−2)² + (−2)² = 8`.
7. Add coefficient energies: `100 + 8 + 4 + 8 = 120`.
8. Divide by N: `120/4 = 30`. The two descriptions agree.

For the general proof, let `a_k = X_k/N`, so `x = Σ_k a_k v_k`.

1. Substitute the expansion in both arguments: `⟨x,x⟩ = ⟨Σ_j a_jv_j, Σ_k a_kv_k⟩`.
2. Distribute the finite sums: `⟨x,x⟩ = Σ_j Σ_k conj(a_j)a_k⟨v_j,v_k⟩`. (Conjugate the scalar in the first argument.)
3. Remove terms with `j ≠ k`: `⟨x,x⟩ = Σ_k |a_k|² N`. (Orthogonality and squared length N.)
4. Substitute `a_k = X_k/N`: `⟨x,x⟩ = Σ_k |X_k/N|² N`.
5. Bring out the positive real scale: `⟨x,x⟩ = (N/N²)Σ_k |X_k|²`.
6. Cancel one N: `⟨x,x⟩ = (1/N)Σ_k |X_k|²`.
7. Replace the left side by `Σ_n |x_n|²`. (Inner product definition.) This proves the identity for every finite complex list and positive integer N.

An independent check for the cosine uses its two coefficients: `(8² + 8²)/16 = 8`. Squaring the sixteen samples and adding must give the same value. The following code checks both examples.

**In Python, line by line.**

<!-- run:066-29 -->
```python
from fractions import Fraction
import numpy as np

x = [1, 2, 3, 4]
parts = [(10, 0), (-2, 2), (-2, 0), (-2, -2)]
input_energy = sum(value ** 2 for value in x)
bin_energy = [real ** 2 + imag ** 2 for real, imag in parts]
print("input squares:", [value ** 2 for value in x])
print("coefficient squared moduli:", bin_energy)
print("exact energies:", input_energy, Fraction(sum(bin_energy), len(x)))
for name, values, predicted_energy in [("four integers", np.array(x), 30),
                                      ("cosine", np.cos(2 * np.pi * 3 * np.arange(16) / 16), 8)]:
    X = np.fft.fft(values)
    left = np.sum(np.abs(values) ** 2)
    right = np.sum(np.abs(X) ** 2) / len(values)
    print(name, "Parseval difference < 1e-10:", bool(abs(left - right) < 1e-10))
    print(name, "sample energy equals", predicted_energy, "within 1e-10:",
          bool(abs(left - predicted_energy) < 1e-10))
```
<!-- out:066-29 -->
```text
input squares: [1, 4, 9, 16]
coefficient squared moduli: [100, 8, 4, 8]
exact energies: 30 30
four integers Parseval difference < 1e-10: True
four integers sample energy equals 30 within 1e-10: True
cosine Parseval difference < 1e-10: True
cosine sample energy equals 8 within 1e-10: True
```

- `parts` stores the exact real and imaginary parts of the hand coefficients as integer pairs. This avoids computing their sizes through floating-point square roots.
- `input_energy` sums integer squares. `bin_energy` sums the two integer squares for each complex coefficient.
- `Fraction(sum(bin_energy), len(x))` divides exactly; the two energies print as `30 30`.
- The loop then tests the four integers and the cosine using NumPy. `left` sums sample squared moduli; `right` sums coefficient squared moduli and divides by the sample count. `predicted_energy` holds the independent hand result, 30 or 8.
- The first print in the loop compares the two energies against the absolute bound `1e-10`. The second checks the sample energy against its hand prediction, including 8 for the cosine. These check implementation and rounding for these inputs. The symbolic argument supplies the universal identity.

#### 8. Diagnose scaling, negative frequencies, and leakage

**Picture.**

![A cosine with three cycles in sixteen samples has coefficient magnitude only at bins 3 and 13. A cosine with three and a half cycles has magnitudes spread across the integer bins. Sample curves and their periodic joins appear above the two spectra.](../../figures/066_dft_leakage.png)

Read the top panels first. The horizontal axis is sample index; the vertical axis is sample value. Blue circles mark the sixteen observed values. Orange crosses show the next value required by repeating the record; a dotted line joins that repeated value to the last observation. A grey dashed continuation marks what the original cosine would do next. For three cycles they meet; for three and a half they disagree. Below, bars show `|X_k|` against bin k. The left spectrum has two occupied bins. The right spectrum spreads across the bins. The two colors are also distinguished by markers and line styles.

**Common mistake.** Three errors have different repairs.

**Forgetting the inverse's `1/N`.** With our four coefficients, the sum with a plus sign in the angle alone returns `(4, 8, 12, 16)`. That is four times the input. Repair it by dividing the completed sum by 4. If a library already scales its inverse, dividing again is also wrong. An independent known-answer check catches this even when a forward and inverse implementation share compensating scale errors.

**Reading every large bin index as a high positive frequency.** At integer sample n,

```text
cis(2π(k−N)n/N) = cis(2πkn/N − 2πn) = cis(2πkn/N).
```

The exponential forms `e^(2πi(k−N)n/N)` and `e^(2πikn/N)` also agree. Say “frequencies that differ by a whole number of cycles per sample give identical samples.” Thus bins `k > N/2` are conventionally read as `k−N` cycles per record: negative frequencies, meaning rotation in the opposite direction. For N = 16, bin 13 means −3 cycles, not a new high-frequency partner unrelated to bin 3. For even N, the patterns at +N/2 and −N/2 cycles per record give the same sample sequence: `cis(πn) = cis(−πn) = (−1)^n` for integer n. The entries alternate between +1 and −1; it is the two sequences that agree, not those two values. Bin N/2 is called the **Nyquist bin**. NumPy labels it negative in `fftfreq`. That convention does not add another independent bin. With sample spacing Δt, divide the signed cycle count by `NΔt` to obtain cycles per time unit; with Δt = 1, units are cycles per sample. [NumPy documents both even and odd ordering](https://numpy.org/doc/stable/reference/generated/numpy.fft.fftfreq.html).

**Expecting one bin for a noninteger number of cycles.** A real cosine at an ordinary integer bin already needs a pair. A cosine with 3.5 cycles across 16 samples does not match a pair of DFT basis patterns. DFT patterns all return to their starting phase after 16 steps; this cosine reaches the opposite phase. To represent the sixteen samples as one repeating record, the DFT uses many integer bins. This spreading is called **spectral leakage**. It can occur for a noiseless cosine; it is not evidence of many independent physical oscillators. Nor does it prevent exact reconstruction of the finite list. We show it for this input, rather than claim a theorem about every possible waveform.

**In Python, line by line.** Run the wrong inverse and the missing-conjugate calculation explicitly, then inspect signed bins and leakage.

<!-- run:066-30 -->
```python
import sympy as sp
import numpy as np

V = sp.Matrix(4, 4, lambda n, k: sp.I ** (n * k))
X = sp.Matrix([10, -2 + 2 * sp.I, -2, -2 - 2 * sp.I])
print("inverse without 1/N:", list((V * X).applyfunc(sp.expand)))
print("after dividing by 4:", list((V * X / 4).applyfunc(sp.expand)))
v1 = V[:, 1]
print("wrong squared length without conjugation:", (v1.T * v1)[0])
print("correct squared length:", (v1.conjugate().T * v1)[0])
N = 16
n = np.arange(N)
signed_cycles = (N * np.fft.fftfreq(N)).astype(int)
print("signed cycles per record:", signed_cycles.tolist())
print("bin 13 means cycles:", int(signed_cycles[13]))
for cycles in [3.0, 3.5]:
    values = np.cos(2 * np.pi * cycles * n / N)
    X = np.fft.fft(values)
    active = np.flatnonzero(np.abs(X) > 1e-10).tolist()
    outside = [k for k in range(N) if k not in (3, 13)]
    outside_energy = np.sum(np.abs(X[outside]) ** 2) / N
    print("cycles", cycles, "bins > 1e-10:", active)
    print("energy outside bins 3, 13 > 1:", bool(outside_energy > 1))
```
<!-- out:066-30 -->
```text
inverse without 1/N: [4, 8, 12, 16]
after dividing by 4: [1, 2, 3, 4]
wrong squared length without conjugation: 0
correct squared length: 4
signed cycles per record: [0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1]
bin 13 means cycles: -3
cycles 3.0 bins > 1e-10: [3, 13]
energy outside bins 3, 13 > 1: False
cycles 3.5 bins > 1e-10: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
energy outside bins 3, 13 > 1: True
```

- V and X are exact SymPy matrices. The first print omits `/4` and gives the wrong inverse. The next print repairs it.
- `v1.T * v1` also demonstrates a specific wrong operation: it gives 0 for a nonzero vector's supposed squared length. `v1.conjugate().T * v1` gives 4. This is why the orthogonality proof used a conjugate.
- `N * np.fft.fftfreq(N)` converts cycles per sample to signed cycles per record. For this N they are exact integers in floating point, so `.astype(int)` is a display conversion, not a rounding rule for arbitrary frequencies.
- The loop makes cosines with 3 and 3.5 cycles. Its Boolean magnitude test uses the stated bound `1e-10`; it prints occupied bin indices instead of tiny residual values.
- `outside` selects all bins except 3 and 13. Their squared moduli divided by N measure energy outside that pair, by Parseval. The test `> 1` asks whether that energy exceeds one squared sample unit. It is false for three cycles and true for 3.5. All sixteen bins exceed the magnitude bound for the latter input.
- Changing the bound is an experimental choice, not a change to the DFT definition. The plotted spectrum and these tests establish leakage in this specific sampled cosine. We have not implemented a windowing remedy or inferred the frequency of an unknown signal.

#### 9. Connect the patterns to position encodings

**Why a researcher cares.** A sinusoid is a sine or cosine pattern. The original Transformer's positional encoding uses pairs of sinusoids across token positions. [“Attention Is All You Need”, §3.5](https://arxiv.org/html/1706.03762v7#S3.SS5) specifies their frequencies. They are the real and imaginary components of `cis(pθ) = e^(ipθ)`, with token position p and angular increment θ. In this repository, [Chapter 7, §7.4](../../../tutorial/07_transformer_architecture.md#74-step-2-positional-encoding-35) explains the pairs, and [PositionalEncoding](../../../code/transformer.py) at lines 225–239 computes `sin(pos * div)` and `cos(pos * div)`. The code stores sine first and cosine second; the complex-number order “real, imaginary” is cosine first and sine second. Keep that coordinate ordering explicit.

Rotary position embedding, **RoPE**, instead treats a pair `(a,b)` of query or key coordinates as `z = a+ib` and multiplies it by `cis(pθ) = e^(ipθ)`. [RoFormer, §3.2.1, equations 12–13](https://arxiv.org/html/2104.09864v5#S3.SS2.SSS1) gives this form. The product expands to real part `a cos(pθ) − b sin(pθ)` and imaginary part `a sin(pθ) + b cos(pθ)`. [Chapter 17, §17.4](../../../tutorial/17_linear_algebra_deeper.md#174-orthogonal-matrices-rotations-and-why-rope-works) derives the relative-position property. In [my_gpt.py](../../../code/lab_gpt/my_gpt.py), `rope_cache` at line 31 builds the angles; `apply_rope` at line 40 implements those two products.

Our complex inner product explains the relative phase without changing conventions. For pairs z and w at positions p and q, respectively,

```text
conj(z cis(pθ)) · w cis(qθ)
  = conj(z) w cis(−pθ) cis(qθ)
  = conj(z) w cis((q−p)θ)
  = conj(z) w e^(i(q−p)θ).
```

The first step conjugates the first factor; the second adds angles. Say “the shared position shift cancels; the relative phase remains.” To see why the real part is a dot product, write the rotated pairs as `u = z cis(pθ) = u_1 + i u_2` and `v = w cis(qθ) = v_1 + i v_2`, with real coordinates. Then expand:

```text
conj(u) v = (u_1 − i u_2)(v_1 + i v_2)
          = u_1 v_1 + i u_1 v_2 − i u_2 v_1 − i² u_2 v_2
          = (u_1 v_1 + u_2 v_2) + i(u_1 v_2 − u_2 v_1).
```

The middle line distributes the product. The last uses `i² = −1` and groups the real and imaginary terms. Thus `Re(conj(u) v) = u_1 v_1 + u_2 v_2`, the real two-coordinate dot product. Conjugating the first factor supplies the plus sign on `u_2 v_2`. At `p = q` the relative phase is zero and the original dot product returns, an independent boundary check. RoFormer's displayed complex expression conjugates the other factor and therefore writes `p−q`; taking the real part gives the same real dot product. Do not swap one sign without also swapping the conjugation convention.

This connection does not make positional encoding a DFT. A DFT uses the complete grid `θ_k = 2πk/N` and computes coefficients of the input list. The cited position encodings use their own frequency schedule, which need not complete whole cycles in a chosen sequence length. They construct or apply position-dependent patterns. Orthogonality on an N-sample DFT grid therefore does not automatically apply to those encodings. In research, state the sampling interval, frequency grid, phase convention, and scaling before interpreting a spectrum. A reversed shift changes phases; missing normalization changes amplitudes; leakage can turn one underlying oscillation into many visible bins.

What we established here is specific. The finite arguments prove the cyclic-shift eigenvectors, their orthogonality, the inverse, conjugate symmetry for real lists, and Parseval's identity. Exact calculations check the four-dimensional example. Floating-point runs check the stated examples against explicit bounds. The position-encoding connection is supported by the opened papers and code. The FFT algorithm's speed and general numerical-error bounds are only stated as topics for later study; neither is proved by agreement between these three implementations.

## Trace and determinant do not require diagonalization

We determine two coefficients of χ_A directly from its determinant expansion.

For the coefficient of t^(n−1), the identity-permutation term is `∏_(j=1)^n(t−a_jj)`, whose coefficient is `−Σ_j a_jj=−tr(A)`. A nonidentity permutation cannot move exactly one position: if it moves j to k, bijectivity forces another position to move. It therefore has at least two off-diagonal factors, and its term has degree at most n−2. For n=1 no nonidentity term exists. Hence the coefficient is always −tr(A).

The constant coefficient is `χ_A(0)=det(−A)=(−1)^n det(A)`, by scaling all n columns. On the other hand, the root factorization gives

```text
χ_A(t)=∏_(j=1)^n(t−lambda_j),
coefficient of t^(n−1) = −Σ_j lambda_j,
constant coefficient = (−1)^n ∏_j lambda_j.
```

Comparing coefficients proves

```text
tr(A)=Σ_j lambda_j,        det(A)=∏_j lambda_j,
```

with algebraic multiplicities. These equalities hold even if A has too few eigenvectors to form a basis.

For completeness, geometric multiplicity cannot exceed algebraic multiplicity. Take a basis of the eigenspace for lambda, of size d, and extend it to a basis of the whole space. In that basis A has block form `[[lambda I_d,B],[0,C]]`. Similarity preserves χ_A, because

```text
det(tI−P^(-1)AP)=det(P^(-1)(tI−A)P)=det(tI−A).
```

The determinant of a block upper triangular matrix is the product of the diagonal-block determinants. In the permutation formula, a nonzero term must assign all lower rows to right-block columns because the lower-left block is zero; they exhaust those columns, leaving all upper rows assigned to left-block columns. The surviving permutations separate into one in each block, and their signs multiply, since there are no inversions between the two ordered blocks. Thus

```text
χ_A(t)=(t−lambda)^d det(tI−C).
```

When d=n, C is the empty 0-by-0 matrix and its determinant is one by the convention in 065. The algebraic multiplicity is at least d in this boundary case as well. Equality need not hold; the next examples make the difference explicit.

### Step by step: trace, determinant, multiplicities, and why complex eigenvalues mean oscillation

The section above proves two identities, `tr(A) = sum of the eigenvalues` and `det(A) = product of the eigenvalues`, by comparing coefficients of one polynomial written in two ways. This part does the comparison by hand, separates the two kinds of multiplicity on a matrix that cannot be diagonalized, and then uses the two identities for the application the lesson has been heading toward: reading the behaviour of a linear recurrence from the eigenvalues of its matrix.

#### Idea 1: one polynomial, two descriptions

**How to think about it.** The characteristic polynomial can be written from the matrix entries (expand the determinant) or from its roots (the factorization theorem). Both are the same polynomial, so the coefficients must agree, power by power. Comparing the coefficient of `t^(n−1)` gives the trace identity. Comparing the constant term gives the determinant identity.

For n = 2 both descriptions fit on one line each:

```text
from the entries:   χ(t) = t² − (a + d) t + (ad − bc)        (previous part)
from the roots:     χ(t) = (t − λ_1)(t − λ_2) = t² − (λ_1 + λ_2) t + λ_1 λ_2.
```

Coefficient of t: `a + d = λ_1 + λ_2`. Constant term: `ad − bc = λ_1 λ_2`.

Nowhere in this comparison is there an eigenvector. That is the point of the section's title: the identities need the roots of a polynomial and nothing else.

**Say it aloud.**

- `tr(A) = Σ_j λ_j`: "the trace of A equals the sum of its eigenvalues". Always add: "counted with algebraic multiplicity."
- `det(A) = ∏_j λ_j`: "the determinant of A equals the product of its eigenvalues", with the same addition. The symbol `∏` is a capital pi and reads "the product of".
- "algebraic multiplicity": how many times `(t − λ)` appears as a factor of the characteristic polynomial.
- "geometric multiplicity": how many independent eigenvectors the eigenvalue has; the dimension of its eigenspace.
- "defective matrix": a matrix with fewer independent eigenvectors than its size. Such a matrix is not diagonalizable.

**By hand, every step.** First the complex 2-by-2 example of the previous part, `A = [[1, −2], [1, 3]]`, with eigenvalues `2 + i` and `2 − i`.

1. Trace from the entries: `1 + 3 = 4`.
2. Sum of the eigenvalues: `(2 + i) + (2 − i) = 4`. Equal. The imaginary parts cancelled.
3. Determinant from the entries: `1 × 3 − (−2) × 1 = 5`.
4. Product of the eigenvalues: `(2 + i)(2 − i) = 4 − i² = 5`. Equal. The product of a conjugate pair is the squared modulus.

Next the lesson's 3-by-3 matrix `A = [[2, 1, 0], [0, 2, 0], [0, 0, −1]]` (worked example 3 and exercise 10).

1. `tI − A = [[t − 2, −1, 0], [0, t − 2, 0], [0, 0, t + 1]]`.
2. This matrix is upper triangular (every entry below the diagonal is 0). By lesson 065 its determinant is the product of the diagonal entries: `(t − 2)(t − 2)(t + 1)`.
3. Expand `(t − 2)² = t² − 4t + 4`.
4. Multiply by `(t + 1)`: `t³ − 4t² + 4t + t² − 4t + 4 = t³ − 3t² + 0t + 4`.
5. So `χ_A(t) = t³ − 3t² + 4`, with roots 2, 2 and −1.
6. Coefficient of `t²`: −3. Minus the trace: `−(2 + 2 − 1) = −3`. Equal.
7. Constant term: 4. `(−1)^3 det(A) = −det(A)`. The determinant of the triangular matrix A is `2 × 2 × (−1) = −4`, and `−(−4) = 4`. Equal.
8. Sum of the eigenvalues with multiplicity: `2 + 2 + (−1) = 3`, the trace.
9. Product with multiplicity: `2 × 2 × (−1) = −4`, the determinant.
10. The wrong versions, counting the eigenvalue 2 once: sum `2 + (−1) = 1`, product `2 × (−1) = −2`. Neither matches.

Now the eigenvectors of the same A.

1. For `λ = 2`: `A − 2I = [[0, 1, 0], [0, 0, 0], [0, 0, −3]]`.
2. `(A − 2I) v = (v_2, 0, −3 v_3)`. This is the zero vector exactly when `v_2 = 0` and `v_3 = 0`.
3. `v_1` is free. The eigenvectors for 2 are the nonzero multiples of `(1, 0, 0)`. One independent direction.
4. So for `λ = 2`: algebraic multiplicity 2 (it is a double root), geometric multiplicity 1.
5. For `λ = −1`: `A + I = [[3, 1, 0], [0, 3, 0], [0, 0, 0]]`. `(A + I) v = (3v_1 + v_2, 3v_2, 0)`. Zero exactly when `v_2 = 0` and then `v_1 = 0`. `v_3` is free: multiples of `(0, 0, 1)`. Both multiplicities are 1.
6. Total independent eigenvectors: `1 + 1 = 2`. The space has dimension 3. A is defective.

The identities of this section held anyway (steps 8 and 9). Here is the section's block-matrix argument for geometric multiplicity at most algebraic multiplicity, with the basis change made explicit.

1. Choose a basis `v_1, ..., v_d` of `ker(A − λI)` and extend it to `v_1, ..., v_n`. Let P have these basis vectors as its columns. It is invertible because its columns form a basis.
2. P converts coordinates in this basis into original coordinates. Thus `P^(-1)AP` describes the same map in the new basis: convert by P, apply A, convert back by `P^(-1)`. Matrices related this way are called **similar**.
3. For `j ≤ d`, `Av_j = λv_j`. The j-th column of `P^(-1)AP` is therefore `P^(-1)Av_j = λP^(-1)v_j = λe_j`. These columns give `λI_d` above a zero block. The other columns give blocks B and C, so the matrix is `[[λI_d, B], [0, C]]`.
4. Since `tI − P^(-1)AP = P^(-1)(tI − A)P`, determinant multiplicativity from lesson 065 gives `det(P^(-1)) det(tI − A) det(P)`. Also `det(P^(-1)) det(P) = det(I) = 1`, so this equals `χ_A(t)`.
5. The block determinant argument above now gives `χ_A(t) = (t − λ)^d det(tI − C)`. Thus at least d copies of the factor `t − λ` occur. This is precisely geometric multiplicity at most algebraic multiplicity. If `d = n`, the remaining determinant is 1 by the empty-matrix convention.

**In Python, line by line.**

<!-- run:066-13 -->
```python
from fractions import Fraction

import numpy as np

def det3(m):
    return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))

A = [[2, 1, 0], [0, 2, 0], [0, 0, -1]]
for t in [Fraction(0), Fraction(1), Fraction(3), Fraction(-5, 2)]:
    shifted = [[(t if i == j else 0) - A[i][j] for j in range(3)] for i in range(3)]
    print(f"t = {str(t):>4}: det(tI - A) = {str(det3(shifted)):>7}   t^3 - 3t^2 + 4 = {str(t ** 3 - 3 * t ** 2 + 4):>7}"
          f"   (t-2)^2 (t+1) = {str((t - 2) ** 2 * (t + 1)):>7}")
trace = A[0][0] + A[1][1] + A[2][2]
print("trace", trace, " = 2 + 2 + (-1);  determinant", det3(A), "= 2 * 2 * (-1)")
print("with the repeated eigenvalue counted once: sum", 2 + (-1), " product", 2 * (-1))

values = np.linalg.eigvals(np.array(A, dtype=float))
print("numpy eigenvalues:", sorted(round(float(v.real), 6) for v in values), " largest imaginary part:", float(np.abs(values.imag).max()))
kernel = np.array(A, dtype=float) - 2 * np.eye(3)
print("rank of A - 2I:", int(np.linalg.matrix_rank(kernel)), " so the eigenspace for 2 has dimension", 3 - int(np.linalg.matrix_rank(kernel)))

Q = [[0, -1], [1, 0]]
print("quarter turn: trace", Q[0][0] + Q[1][1], "= i + (-i);  determinant", Q[0][0] * Q[1][1] - Q[0][1] * Q[1][0], "= i * (-i) =", (1j * -1j).real)
```
<!-- out:066-13 -->
```text
t =    0: det(tI - A) =       4   t^3 - 3t^2 + 4 =       4   (t-2)^2 (t+1) =       4
t =    1: det(tI - A) =       2   t^3 - 3t^2 + 4 =       2   (t-2)^2 (t+1) =       2
t =    3: det(tI - A) =       4   t^3 - 3t^2 + 4 =       4   (t-2)^2 (t+1) =       4
t = -5/2: det(tI - A) =  -243/8   t^3 - 3t^2 + 4 =  -243/8   (t-2)^2 (t+1) =  -243/8
trace 3  = 2 + 2 + (-1);  determinant -4 = 2 * 2 * (-1)
with the repeated eigenvalue counted once: sum 1  product -2
numpy eigenvalues: [-1.0, 2.0, 2.0]  largest imaginary part: 0.0
rank of A - 2I: 2  so the eigenspace for 2 has dimension 1
quarter turn: trace 0 = i + (-i);  determinant 1 = i * (-i) = 1.0
```

- Lines 5 to 8: `det3` is the cofactor expansion of a 3-by-3 determinant along the first row, from lesson 065.
- Lines 11 to 14: for four exact values of t the program builds `tI − A` and prints its determinant beside the two closed forms `t³ − 3t² + 4` and `(t − 2)²(t + 1)`. The three columns agree in every row: `4, 4, 4`; `2, 2, 2`; `4, 4, 4`; `-243/8` three times. (Four agreeing inputs settle the identity for polynomials of degree 3: a nonzero polynomial of degree at most 3 cannot vanish at four different points.)
- Lines 15 and 16: trace `3` and determinant `-4`.
- Line 17: the sum and product with the repetition forgotten, `1` and `-2`. Wrong, as computed by hand.
- Lines 19 and 20: `np.linalg.eigvals` returns three eigenvalues, with 2 listed twice: `[-1.0, 2.0, 2.0]`. NumPy counts with algebraic multiplicity.
- Lines 21 and 22: the rank of `A − 2I` is 2, so its nullspace (the eigenspace for 2) has dimension `3 − 2 = 1`.
- Lines 24 and 25: the quarter turn. Trace 0 is `i + (−i)`; determinant 1 is `i × (−i) = −i² = 1`.

#### Idea 2: reading a 2-by-2 real matrix from its trace and determinant

**How to think about it.** For a real 2-by-2 matrix M, the two identities give everything about a complex pair of eigenvalues without solving for eigenvectors. The characteristic polynomial is `t² − tr(M) t + det(M)`, with discriminant `tr(M)² − 4 det(M)`.

- If `tr(M)² ≥ 4 det(M)`: two real eigenvalues (equal when the discriminant is 0).
- If `tr(M)² < 4 det(M)`: a conjugate pair `ρ cis(φ)` and `ρ cis(−φ)`.

In the second case, apply the identities to the pair.

```text
det(M) = product = ρ cis(φ) × ρ cis(−φ) = ρ²           (lengths multiply, angles cancel)
tr(M)  = sum     = ρ (cis(φ) + cis(−φ)) = 2ρ cos φ      (imaginary parts cancel)
```

So `ρ = √det(M)` and `cos φ = tr(M) / (2 √det(M))`. The modulus comes from the determinant alone. The angle comes from the trace and the determinant together.

#### Idea 3: a linear recurrence, and what powers of a complex number do

**How to think about it.** A **linear recurrence** produces a sequence of vectors by applying one fixed matrix again and again:

```text
x_(k+1) = M x_k,      so      x_k = M^k x_0.
```

([Lesson 015](../02_algebra/015_sequences_sums_and_recurrences.md) introduced recurrences for sequences of numbers.) Start with the simplest case, in which `x_0` is an eigenvector v with eigenvalue λ. Then `M v = λ v`, `M² v = λ² v`, and in general `M^k v = λ^k v`. Everything is decided by the powers of one number.

- If λ is real and positive, `λ^k` keeps its sign: steady growth (`λ > 1`) or steady decay (`λ < 1`). No oscillation.
- If λ is real and negative, `λ^k` flips sign every step: the fastest possible oscillation, period 2.
- If `λ = ρ cis(φ)` is not real, then by "multiply the lengths, add the angles" `λ^k = ρ^k cis(kφ)`. The length is multiplied by ρ each step. The angle advances by φ each step. The point `λ^k` walks around the origin, moving in (if `ρ < 1`), out (if `ρ > 1`) or on a circle (if `ρ = 1`).

A real matrix applied to a real starting vector gives real vectors forever, so where does the walking around show up? For a real 2-by-2 M with a nonreal conjugate pair, every real `x_0` is a combination of that pair. Here is why the coefficients are conjugates.

1. Eigenvectors v and `conj(v)` for distinct eigenvalues λ and `conj(λ)` are independent. Indeed, applying `M − conj(λ)I` to `αv + δ conj(v) = 0` gives `α(λ − conj(λ))v = 0`, so `α = 0`; then `δ = 0`.
2. Two independent vectors form a basis of C², so `x_0 = αv + δ conj(v)` has unique coefficients.
3. Conjugate the equality. Since `x_0` is real, `x_0 = conj(δ)v + conj(α)conj(v)`. Uniqueness gives `δ = conj(α)`. Write `γ = α` to obtain `x_0 = γv + conj(γ)conj(v)`.

In a larger matrix this argument describes starting states in this pair's invariant plane; other components need their own modes. Then

```text
x_k = γ λ^k v + conj(γ λ^k v) = 2 × (real part of γ λ^k v).
```

The second term is the conjugate of the first, so the imaginary parts cancel and the sum is twice the real part. For coordinate j, write `γv_j = a_j + ib_j` with real `a_j, b_j`. Multiply out: `(a_j + ib_j)(cos(kφ) + i sin(kφ))` has real part `a_j cos(kφ) − b_j sin(kφ)`. Twice that real part gives `A = 2a_j` and `B = −2b_j`. So every coordinate of `x_k` has the form

```text
ρ^k × (A cos(kφ) + B sin(kφ))       with real constants A and B.
```

Define `C = √(A² + B²)`. Cauchy–Schwarz gives `|A cos t + B sin t| ≤ √(A² + B²) √(cos²t + sin²t) = C`. Thus this coordinate stays between `−Cρ^k` and `Cρ^k`; C depends on the starting state and the chosen coordinate. If `C > 0`, choose a phase δ with `cos δ = A/C` and `sin δ = B/C`. The angle-subtraction identity gives `A cos(kφ) + B sin(kφ) = C cos(kφ − δ)`. If `C = 0`, the coordinate is zero at every step.

This is the whole statement for a nonreal pair in the two-dimensional recurrence: **each coordinate is `Cρ^k cos(kφ − δ)`, with envelope `±Cρ^k`.** The angle of the eigenvalue sets the rhythm: one full phase turn spans `360°/φ` steps when φ is in degrees, or `2π/φ` when it is in radians. This is an oscillation scale. Exact repetition at integer steps requires an integer N with `Nφ` a whole number of turns; an envelope with `ρ ≠ 1` also prevents a nonzero state from repeating. The modulus sets growth or decay. Real eigenvalues have `φ = 0°` (no rhythm) or `φ = 180°` (sign flip each step).

**Say it aloud.**

- `x_(k+1) = M x_k`: "x sub k plus one equals M times x sub k". By meaning: "the next state is the matrix applied to the current state."
- `λ^k = ρ^k cis(kφ)`: "lambda to the k has modulus rho to the k and angle k phi".
- "The spectral radius is rho": the largest modulus among the eigenvalues. For a conjugate pair it is their common modulus.
- "The phase advances by phi each step: a full turn spans three hundred sixty degrees divided by phi, or two pi divided by phi in radians. The amplitude scales like rho to the k: it decays for rho below one, stays constant for rho equal to one, and grows for rho above one."

**By hand, every step.** *First recurrence: `s_(k+1) = s_k − s_(k−1)` with `s_0 = 1`, `s_1 = 1`.*

1. `s_2 = s_1 − s_0 = 1 − 1 = 0`.
2. `s_3 = s_2 − s_1 = 0 − 1 = −1`.
3. `s_4 = s_3 − s_2 = −1 − 0 = −1`.
4. `s_5 = s_4 − s_3 = −1 − (−1) = 0`.
5. `s_6 = s_5 − s_4 = 0 − (−1) = 1`.
6. `s_7 = s_6 − s_5 = 1 − 0 = 1`.
7. The pair `(s_6, s_7) = (1, 1)` equals the starting pair `(s_0, s_1)`, so the sequence repeats from here: `1, 1, 0, −1, −1, 0, 1, 1, 0, −1, −1, 0, ...`. Period 6. It neither grows nor decays.

Now predict that from eigenvalues. Write the state as the pair `x_k = (s_k, s_(k−1))`. Then `x_(k+1) = (s_k − s_(k−1), s_k) = M x_k` with `M = [[1, −1], [1, 0]]`.

8. Trace: `1 + 0 = 1`. Determinant: `1 × 0 − (−1) × 1 = 1`.
9. Discriminant: `1 − 4 = −3 < 0`. A complex pair.
10. `ρ = √det = 1`. No growth, no decay.
11. `cos φ = trace / (2ρ) = 1/2`, so `φ = 60°`.
12. Period: `360°/60° = 6` steps. That is what the sequence did.

The eigenvalues are `cis(±60°) = 1/2 ± (√3/2) i`: two of the sixth roots of unity from the first part of this lesson. Their sixth power is 1, which is the eigenvalue way of saying "after six steps everything is back where it started".

Compare with the recurrence that differs by one sign, `s_(k+1) = s_k + s_(k−1)` (the Fibonacci recurrence): `1, 1, 2, 3, 5, 8, 13, ...`. Its matrix `[[1, 1], [1, 0]]` has trace 1 and determinant −1, discriminant `1 + 4 = 5 > 0`: two real eigenvalues, `(1 ± √5)/2 ≈ 1.618` and `−0.618`. The sequence grows steadily, by a factor approaching 1.618, with no cycle.

*Second recurrence: gradient descent with momentum on a one-dimensional quadratic.* Assume `λ > 0`. The loss is `L(θ) = (λ/2) θ²`, with gradient `λθ` and unique minimum at `θ = 0`. The update keeps a velocity v:

```text
v_(k+1) = β v_k + λ θ_k            (new velocity: β times the old one, plus the gradient)
θ_(k+1) = θ_k − η v_(k+1)          (step against the velocity)
```

Here η is the step size and β is the momentum coefficient (this is the heavy-ball update `v_t = β v_(t−1) + g_t`, `θ_t = θ_(t−1) − η v_t` of [Chapter 18, section 18.3](../../../tutorial/18_optimization_deep_dive.md)). Substitute the first line into the second: `θ_(k+1) = θ_k − η(β v_k + λ θ_k) = (1 − ηλ) θ_k − ηβ v_k`. In matrix form, with the state `(θ_k, v_k)`:

```text
M = [[1 − ηλ, −ηβ],
     [λ,       β ]].
```

1. Trace: `(1 − ηλ) + β`.
2. Determinant: `(1 − ηλ) β − (−ηβ) λ = β − ηλβ + ηλβ = β`. The step size cancels: the determinant is the momentum coefficient, whatever η and λ are.
3. So whenever the eigenvalues are complex, their modulus is `ρ = √β`, by Idea 2. For `0 < β < 1` this is decay; for `β = 1` the envelope is constant; for `β > 1` it grows. The scaling factor is set by β alone in this complex-pair regime.

To remove the velocity and obtain a recurrence for θ alone:

1. The previous parameter update is `θ_k = θ_(k−1) − ηv_k`. Rearrange: `ηv_k = θ_(k−1) − θ_k`.
2. Substitute into `θ_(k+1) = (1 − ηλ)θ_k − β(ηv_k)`. This gives `(1 − ηλ)θ_k − β(θ_(k−1) − θ_k)`.
3. Collect terms: `θ_(k+1) = (1 − ηλ + β)θ_k − βθ_(k−1) = tr(M)θ_k − det(M)θ_(k−1)`.
4. Start the sequence with `θ_0 = 1`, `v_0 = 0`. The first update gives `θ_1 = (1 − ηλ)θ_0 − ηβv_0 = 1 − ηλ`. The two-term recurrence then applies for `k ≥ 1`.

Now with numbers: `η = 0.5`, `λ = 1`, `β = 0.9`, start at `θ_0 = 1`, `v_0 = 0`.

4. `M = [[0.5, −0.45], [1, 0.9]]`.
5. Trace `1.4`. Determinant `0.5 × 0.9 − (−0.45) × 1 = 0.45 + 0.45 = 0.9`.
6. Discriminant `1.4² − 4 × 0.9 = 1.96 − 3.6 = −1.64 < 0`. A complex pair.
7. Eigenvalues: `(1.4 ± √1.64 i)/2 ≈ 0.7 ± 0.6403i`.
8. `ρ = √0.9 ≈ 0.9487`. Check using the exact parts: `(7/10)² + (√41/10)² = 49/100 + 41/100 = 9/10`. The rounded value `0.6403` should not be squared as if exact.
9. `cos φ = 1.4 / (2√0.9) ≈ 0.7379` (four decimal places), so `φ ≈ 42.45°`.
10. Predicted phase-cycle length: `360/42.45 ≈ 8.48` steps. Predicted envelope decay: a factor approximately 0.9487 per step. This is not an exact integer period of the sequence.
11. Iterate by hand. Step 1: `θ_1 = 0.5 × 1 − 0.45 × 0 = 0.5`, `v_1 = 1 × 1 + 0.9 × 0 = 1`.
12. Step 2: `θ_2 = 0.5 × 0.5 − 0.45 × 1 = −0.2`, `v_2 = 0.5 + 0.9 × 1 = 1.4`.
13. Step 3: `θ_3 = 0.5 × (−0.2) − 0.45 × 1.4 = −0.1 − 0.63 = −0.73`, `v_3 = −0.2 + 0.9 × 1.4 = 1.06`.
14. Step 4: `θ_4 = 0.5 × (−0.73) − 0.45 × 1.06 = −0.365 − 0.477 = −0.842`, `v_4 = −0.73 + 0.9 × 1.06 = 0.224`.

After two steps the parameter has gone past the minimum at 0 to the negative side, and it keeps going to −0.842 before turning. With no momentum (`β = 0`) the same step size would give `θ_(k+1) = (1 − 0.5) θ_k`: `1, 0.5, 0.25, 0.125`, never crossing 0. The overshoot is the oscillation that the complex eigenvalues predicted.

**In Python, line by line.** First the two integer recurrences and the quarter turn.

<!-- run:066-23 -->
```python
import cmath
import math

def iterate(c1, c0, s0, s1, steps):
    """s_(k+1) = c1 * s_k + c0 * s_(k-1), from the two starting values s0 and s1."""
    values = [s0, s1]
    for _ in range(steps):
        values.append(c1 * values[-1] + c0 * values[-2])
    return values

for name, c1, c0 in [("s_(k+1) = s_k - s_(k-1)", 1, -1), ("s_(k+1) = s_k + s_(k-1)  (Fibonacci)", 1, 1)]:
    discriminant = c1 * c1 + 4 * c0
    root = (c1 + cmath.sqrt(discriminant)) / 2
    other = (c1 - cmath.sqrt(discriminant)) / 2
    print(name)
    print("   characteristic polynomial t^2 - (%d) t - (%d), discriminant %d" % (c1, c0, discriminant))
    print("   roots:", complex(round(root.real, 6), round(root.imag, 6)), complex(round(other.real, 6), round(other.imag, 6)),
          " modulus", round(abs(root), 6), " angle", round(math.degrees(cmath.phase(root)), 4), "degrees")
    print("   first 14 values:", iterate(c1, c0, 1, 1, 12))

quarter = [[0, -1], [1, 0]]
x = (1, 0)
path = [x]
for _ in range(8):
    x = (quarter[0][0] * x[0] + quarter[0][1] * x[1], quarter[1][0] * x[0] + quarter[1][1] * x[1])
    path.append(x)
print("quarter turn applied 8 times to (1, 0):", path)
print("powers of i:", [complex(round((1j ** k).real) + 0.0, round((1j ** k).imag) + 0.0) for k in range(9)])
```
<!-- out:066-23 -->
```text
s_(k+1) = s_k - s_(k-1)
   characteristic polynomial t^2 - (1) t - (-1), discriminant -3
   roots: (0.5+0.866025j) (0.5-0.866025j)  modulus 1.0  angle 60.0 degrees
   first 14 values: [1, 1, 0, -1, -1, 0, 1, 1, 0, -1, -1, 0, 1, 1]
s_(k+1) = s_k + s_(k-1)  (Fibonacci)
   characteristic polynomial t^2 - (1) t - (1), discriminant 5
   roots: (1.618034+0j) (-0.618034+0j)  modulus 1.618034  angle 0.0 degrees
   first 14 values: [1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377]
quarter turn applied 8 times to (1, 0): [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 0)]
powers of i: [(1+0j), 1j, (-1+0j), -1j, (1+0j), 1j, (-1+0j), -1j, (1+0j)]
```

- Lines 4 to 9: `iterate` produces the sequence from two starting values and the two coefficients.
- Lines 11 to 19: for each recurrence the program prints the discriminant, the two roots of the characteristic polynomial, the modulus and angle of the first root (`root`) only, and the first 14 values.
- First recurrence: discriminant `-3`, roots `0.5 ± 0.866025j`, modulus `1.0`, angle `60.0` degrees, and the values `1, 1, 0, -1, -1, 0` repeating: period 6, as found by hand.
- Fibonacci: discriminant `5`, real roots approximately `1.618034` and `−0.618034`. The printed modulus `1.618034` and angle `0.0°` describe the positive root only. The negative root has modulus approximately `0.618034` and angle `180°`; its contribution alternates and shrinks. With these starting values the total sequence grows steadily.
- Lines 21 to 28: the quarter turn applied eight times to `(1, 0)`. The path `(1, 0), (0, 1), (−1, 0), (0, −1)` repeats with period 4. The last line prints the powers of i: `1, i, −1, −i, 1, ...`, the same cycle of four. The eigenvalue i has angle 90°, and `360/90 = 4`.

Then the momentum recurrence.

<!-- run:066-14 -->
```python
import cmath
import math

eta, lam, beta = 0.5, 1.0, 0.9
M = [[1 - eta * lam, -eta * beta], [lam, beta]]
trace = M[0][0] + M[1][1]
det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
discriminant = trace ** 2 - 4 * det
print("M =", M)
print("trace =", round(trace, 6), "  determinant =", round(det, 6), "  discriminant trace^2 - 4 det =", round(discriminant, 6))
eigenvalue = (trace + cmath.sqrt(discriminant)) / 2
rho, phi = abs(eigenvalue), cmath.phase(eigenvalue)
print("eigenvalues:", complex(round(eigenvalue.real, 6), round(eigenvalue.imag, 6)), "and its conjugate")
print("modulus rho =", round(rho, 6), "  sqrt(beta) =", round(math.sqrt(beta), 6), "  angle phi =", round(math.degrees(phi), 4), "degrees")
print("steps per full turn 360/phi =", round(360 / math.degrees(phi), 4))

theta, v = 1.0, 0.0
print(" k    theta_k    rho^k     theta_k / rho^k")
for k in range(13):
    print(f"{k:2d}  {theta:9.5f}  {rho ** k:7.5f}  {theta / rho ** k:9.5f}")
    theta, v = M[0][0] * theta + M[0][1] * v, M[1][0] * theta + M[1][1] * v

a = 1.0
b = (M[0][0] - rho * math.cos(phi)) / (rho * math.sin(phi))
theta, v = 1.0, 0.0
largest = 0.0
for k in range(200):
    formula = rho ** k * (a * math.cos(k * phi) + b * math.sin(k * phi))
    largest = max(largest, abs(theta - formula))
    theta, v = M[0][0] * theta + M[0][1] * v, M[1][0] * theta + M[1][1] * v
print("largest difference between the iteration and rho^k (cos(k phi) + b sin(k phi)) over 200 steps:", f"{largest:.1e}")
```
<!-- out:066-14 -->
```text
M = [[0.5, -0.45], [1.0, 0.9]]
trace = 1.4   determinant = 0.9   discriminant trace^2 - 4 det = -1.64
eigenvalues: (0.7+0.640312j) and its conjugate
modulus rho = 0.948683   sqrt(beta) = 0.948683   angle phi = 42.4502 degrees
steps per full turn 360/phi = 8.4805
 k    theta_k    rho^k     theta_k / rho^k
 0    1.00000  1.00000    1.00000
 1    0.50000  0.94868    0.52705
 2   -0.20000  0.90000   -0.22222
 3   -0.73000  0.85381   -0.85499
 4   -0.84200  0.81000   -1.03951
 5   -0.52180  0.76843   -0.67904
 6    0.02728  0.72900    0.03742
 7    0.50781  0.69159    0.73427
 8    0.68638  0.65610    1.04616
 9    0.50391  0.62243    0.80958
10    0.08772  0.59049    0.14856
11   -0.33070  0.56019   -0.59034
12   -0.54194  0.53144   -1.01975
largest difference between the iteration and rho^k (cos(k phi) + b sin(k phi)) over 200 steps: 7.8e-16
```

- Lines 4 and 5: the three numbers and the matrix.
- Lines 6 to 10: trace `1.4`, determinant `0.9`, discriminant `-1.64`.
- Lines 11 to 15: one eigenvalue from the quadratic formula, `(0.7+0.640312j)`; its modulus `0.948683` equals `sqrt(beta)`; its angle is `42.4502` degrees; a full turn takes `8.4805` steps.
- Lines 17 to 21: the iteration. Line 21 updates both numbers at once: the right side is computed completely from the old `theta` and `v` before either name is rebound. Writing the two assignments on separate lines would use the new `theta` in the second one, which is a different recurrence.
- The table. The column `theta_k` reproduces the hand values `1, 0.5, −0.2, −0.73, −0.842`. Its sign changes between k = 1 and 2, between 5 and 6, and between 10 and 11: every 4 steps or so, half of the predicted 8.48. The last column divides out the decay factor `rho^k`; what is left swings between about −1.04 and 1.05 without shrinking. That is the cosine/sine combination, whose amplitude C need not equal one.
- Lines 23 to 31: the closed form `ρ^k (cos(kφ) + b sin(kφ))`, with constants from the starting values, compared with 200 iterated values. At `k = 0`, `θ_0 = a = 1`. At `k = 1`, `θ_1 = M[0][0] = ρ(cos φ + b sin φ)`. Subtract `ρ cos φ` and divide by nonzero `ρ sin φ` to get `b = (M[0][0] − ρ cos φ)/(ρ sin φ)`, the code formula. The largest difference is `7.8e-16`: rounding level.

**By hand, every step.** Find the envelope constant for this run. The code's `a, b` are the constants A, B above.

1. At `k = 0`, `A = θ_0 = 1`.
2. The exact eigenvalue is `7/10 + (√41/10)i`, so `ρ cos φ = 7/10` and `ρ sin φ = √41/10`.
3. At `k = 1`, `1/2 = 7/10 + B√41/10`. Subtract `7/10` and divide by `√41/10`: `B = −2/√41`.
4. Hence `C = √(1 + 4/41) = √(45/41) ≈ 1.047645` (six decimal places).
5. At `k = 4`, `ρ^4 = (9/10)² = 0.81`, so `Cρ^4 ≈ 0.848593` (six decimal places). The iterated value has `|θ_4| = 0.842`: below this bound but above `ρ^4` alone. The multiplier C cannot be dropped.

**Picture.**

![Two panels. Left: the path of the state (theta, v) of the momentum recurrence with eta times lambda = 0.5 and beta = 0.9, a spiral turning into the origin, with the first few steps labelled. Right: theta against the step number k for the same recurrence, oscillating inside a decaying envelope, together with a second recurrence whose eigenvalues are real and which decays without changing sign.](../../figures/066_recurrence_oscillation.png)

What to look at. Left panel: each dot is one state `(θ_k, v_k)`, joined in order. The path starts at `(1, 0)` on the right, and the labelled points k = 1, 2, 3, 4 are the hand values. It is a spiral: the state turns around the fixed point `(0, 0)` and moves inward. In coordinates from the eigenvector pair, the angle advances by the eigenvalue angle and lengths scale by its modulus. In these plotted `(θ, v)` coordinates the angle between successive states need not be constant, and their Euclidean distance need not shrink on every step. The envelope decays because the modulus is below 1. Right panel: the first coordinate alone, against k. The solid line with round markers oscillates. The dashed curves are the envelope `±Cρ^k` with `C = √(45/41)` and `ρ = √0.9 ≈ 0.9487`; the sampled oscillation approaches them and stays inside. The double arrow at the bottom marks one full phase turn, about 8.48 steps. The line with square markers is a second run with `ηλ = 0.05` and `β = 0.5`, for which the discriminant is positive and both eigenvalues are real (approximately 0.565 and 0.885): it decays and never changes sign.

**Common mistake.** Three, all about this part.

- *"Complex eigenvalues make the iterates complex."* No. A real matrix times a real vector is real. The complex eigenvalues come in a conjugate pair, and the two contributions are conjugates whose imaginary parts cancel. What remains is a real cosine.
- *"Oscillation means instability."* No. For this nonreal pair, the angle sets the phase increment and the modulus sets the envelope's growth or decay. In the example the iterates oscillate and converge, because `ρ = √0.9 < 1`.
- *Summing or multiplying distinct eigenvalues.* The trace is the sum **with** algebraic multiplicity. For the 3-by-3 example the sum of the distinct eigenvalues is 1 and the trace is 3.

**Why a researcher cares.** In this fixed two-dimensional recurrence, a nonreal eigenvalue pair gives a parameter envelope proportional to `ρ^k`. For heavy-ball momentum on the positive-curvature quadratic, `ρ = √β` whenever `(1 − ηλ + β)² < 4β`. Chapter 18, section 18.2 reports this parameter-amplitude factor in its oscillating regime; for `β = 0.9` it is approximately 0.949. A small φ gives a slow parameter oscillation. Within this nonreal-pair regime, raising β toward 1 from below slows the envelope's decay. A growing nonzero envelope here means `ρ > 1`. It is not a criterion for every recurrence or for an arbitrary training curve. Nor does decreasing the step size alone always restore convergence: if `β > 1`, the eigenvalue product stays β, so at least one modulus exceeds 1 for every step size.

**A boundary case: growth at modulus one.** Set `λ = 1`, `η = 4`, `β = 1`. Then `M = [[−3, −4], [1, 1]]` has trace −2, determinant 1, and characteristic polynomial `t² + 2t + 1 = (t + 1)²`. Its only eigenvalue is −1, with modulus 1. The rows of `M + I = [[−2, −4], [1, 2]]` are dependent and nonzero, so its kernel has dimension one: M is defective. From `(θ_0,v_0) = (1,0)`, the parameter values are `1, −3, 5, −7, 9, ...`. The two-term recurrence is `θ_(k+1) = −2θ_k − θ_(k−1)`. Substitution verifies `θ_k = (−1)^k(2k + 1)`: `−2(−1)^k(2k+1) − (−1)^(k−1)(2k−1) = (−1)^(k+1)(2k+3)`. It also gives the correct starting values. The amplitude grows linearly, although no eigenvalue has modulus above 1. The nonreal-pair formula does not cover this repeated real eigenvalue.

**From parameters to loss.** Return to the nonreal-pair regime with `λ > 0`. For `θ_k = Cρ^k cos(kφ − δ)`, square before interpreting a loss curve:

1. Substitute into the quadratic: `L_k = (λC²/2)ρ^(2k) cos²(kφ − δ)`.
2. Use `cos²t = (1 + cos(2t))/2` to obtain `L_k = (λC²/4)ρ^(2k)[1 + cos(2kφ − 2δ)]`.
3. The bracket lies between 0 and 2. Thus `0 ≤ L_k ≤ (λC²/2)ρ^(2k)`. The loss envelope scales by `ρ² = β` per step, while the parameter envelope scales by `ρ = √β`.

The cosine's phase increment doubles in the loss formula. Because k is an integer, phases differing by a full turn produce the same samples; this does not promise an observed period exactly half the parameter's period. A loss curve also discards the sign of θ. [Lesson 050](../05_calculus/050_differential_equations_and_euler_error.md) gives the real-eigenvalue example: a negative update factor flips the parameter's sign each step, but squaring removes that alternating sign. These formulas concern the stated fixed quadratic recurrence, not changing curvatures during training.

## Worked examples

### 1. A strict decrease with no root-solving algorithm

Consider `q(w)=1+2i w²+3w³` at w=0. Here k=2, c=2, K=3. Choose `u=cis(pi/4)`, so `2i u²=−2`, and r=1/4. Then

```text
|q(ru)| ≤ 1−2(1/4)^2+3(1/4)^3 = 59/64 < 1=|q(0)|.
```

This disproves minimality at zero. It does not claim that ru is a root; the proof needs only an improvement.

### 2. Repetition is visible in exact division

Take `p(z)=(z−2)(z²+1)²=z^5−2z^4+2z^3−4z²+z−2`. Its distinct roots are 2,i,−i, with multiplicities 1,2,2. The degree and total multiplicity are five.

The following program uses coefficients in descending power order. In division by z−alpha, bring down the leading coefficient, then repeatedly multiply the last quotient coefficient by alpha and add the next input coefficient. Matching coefficients in `p=(z−alpha)q+r` derives this recurrence. The final addition gives r=p(alpha), not another quotient coefficient.

`Fraction` keeps these rational inputs exact. This helper requires a nonconstant list of integers or Fractions with nonzero leading coefficient and an integer or Fraction alpha. It deliberately does not promise general symbolic complex arithmetic. A tuple returned by `div_linear` contains the quotient list and remainder; unpacking binds them to q,r.

```python
from fractions import Fraction

def div_linear(coefficients, alpha):
    if (not isinstance(coefficients, list) or len(coefficients) < 2
            or any(type(x) not in (int, Fraction) for x in coefficients)
            or type(alpha) not in (int, Fraction)):
        raise ValueError("use a nonconstant rational coefficient list and rational alpha")
    if coefficients[0] == 0:
        raise ValueError("leading coefficient must be nonzero")
    a = Fraction(alpha)
    q = [Fraction(coefficients[0])]
    for coefficient in coefficients[1:-1]:
        q.append(Fraction(coefficient) + a * q[-1])
    remainder = Fraction(coefficients[-1]) + a * q[-1]
    return q, remainder

def evaluate(coefficients, z):
    value = Fraction(0)
    for coefficient in coefficients:
        value = value * z + coefficient
    return value

p = [1, -2, 2, -4, 1, -2]
for alpha in (2, 0):
    q, r = div_linear(p, alpha)
    assert r == evaluate(p, alpha)
    for z in (Fraction(-3, 2), Fraction(0), Fraction(7, 3)):
        assert evaluate(p, z) == (z - alpha) * evaluate(q, z) + r
    print("alpha", alpha, "quotient", [str(x) for x in q], "remainder", r)
print("input preserved", p == [1, -2, 2, -4, 1, -2])
```

Expected output:

```text
alpha 2 quotient ['1', '0', '2', '0', '1'] remainder 0
alpha 0 quotient ['1', '-2', '2', '-4', '1'] remainder -2
input preserved True
```

These finite checks illustrate the previously proved identity. The second case shows that division still works at a nonroot; its remainder simply does not vanish.

### 3. Eigenvalues without an eigenvector basis

For `A=[[2,1,0],[0,2,0],[0,0,−1]]`, the triangular determinant gives `χ_A(t)=(t−2)²(t+1)=t³−3t²+4`. Eigenvalue 2 has algebraic multiplicity two, but solving `(A−2I)v=0` gives v₂=v₃=0, so its eigenspace is one-dimensional. Eigenvalue −1 has eigenspace spanned by the third coordinate vector. There are only two independent eigenvectors altogether, so A is not diagonalizable.

Nevertheless, trace is `2+2−1=3`, and determinant is `2*2*(−1)=−4`. Forgetting the repetition of 2 gives wrong values. For comparison, `[[0,−1],[1,0]]` has characteristic polynomial t²+1, eigenvalues i and −i, trace zero, determinant one, and no real eigenvectors.

### 4. A small residual needs scale and multiplicity

The **residual** at an approximate root z is |p(z)|. It measures how well the polynomial equation is satisfied at that input. The distance to a root is a different quantity.

Let `p(z)=(z−1)^8` and `z=1+2^(-10)`. The root distance is 2^(-10), while the residual is 2^(-80). Both calculations are exact; no floating-point cancellation is needed to produce a much smaller residual. Separately, `p(z)=epsilon(z−10)` at z=0 has residual 10epsilon but root distance ten, for any epsilon>0.

Factorization gives a useful qualified bound. If `d=min_j|z−r_j|`, then every factor has magnitude at least d, so

```text
|p(z)| = |a_n| ∏_j |z−r_j| ≥ |a_n| d^n,
therefore d ≤ (|p(z)|/|a_n|)^(1/n).
```

This bounds distance to at least one complex root when degree, leading coefficient, and exact residual are known. It does not identify which root, certify a floating-point residual as exact, or give a small linear error bound near a multiple root. In the eighth-power example equality holds.

```python
from fractions import Fraction

distance = Fraction(1, 1024)
residual = distance ** 8
print("repeated-root distance", distance)
print("repeated-root residual", residual)
epsilon = Fraction(1, 10**20)
print("scaled-linear residual", 10 * epsilon)
print("scaled-linear root distance", 10)
print("normalized linear residual", (10 * epsilon) / epsilon)
```

Expected output:

```text
repeated-root distance 1/1024
repeated-root residual 1/1208925819614629174706176
scaled-linear residual 1/10000000000000000000
scaled-linear root distance 10
normalized linear residual 10
```

### Step by step: the worked examples, with every division and every residual computed

Worked example 1 (the strict decrease for `q(w) = 1 + 2i w² + 3w³`) was done line by line as Example C of the step-by-step part on the contradiction, with its picture. Worked example 3 (the defective 3-by-3 matrix) was done in the part on trace and determinant. This part slows down the other two: example 2, where repeated roots are removed one factor at a time, and example 4, where a tiny residual is shown to say little about the distance to a root.

#### Worked example 2, slowly: removing five factors one at a time

**Say it aloud.**

- `p(z) = (z − 2)(z² + 1)²`: "p of z is z minus two, times the square of z squared plus one".
- "i is a root of multiplicity two": the factor `(z − i)` can be divided out twice and not a third time.
- "five roots counted with multiplicity, three distinct roots."
- In the program, `div_linear(p, alpha)` reads "divide p by z minus alpha", and the pair it returns reads "quotient and remainder".

**How to think about it.** Since `z² + 1 = (z − i)(z + i)`, the full factorization is `p(z) = (z − 2)(z − i)²(z + i)²`. The division recipe from the factorization part can find this without knowing it in advance: divide by `z − 2`; divide the quotient by `z − i` as often as the remainder stays 0; then by `z + i`. Each successful division lowers the degree by one. After five of them a constant is left, and it is the leading coefficient.

The lesson's program does the first division with exact `Fraction` arithmetic and deliberately accepts only rational α. The steps below go further by hand, with `α = i`, using the same recipe. The only new skill needed is `i × i = −1`.

**By hand, every step.** Coefficient row of p: `1, −2, 2, −4, 1, −2`.

*Division 1, by `z − 2` (α = 2).*

1. Bring down `1`.
2. `−2 + 2 × 1 = 0`.
3. `2 + 2 × 0 = 2`.
4. `−4 + 2 × 2 = 0`.
5. `1 + 2 × 0 = 1`.
6. `−2 + 2 × 1 = 0`. This last number is the remainder.

Quotient row `1, 0, 2, 0, 1`: the polynomial `z⁴ + 2z² + 1`. That is `(z² + 1)²`, since `(z² + 1)² = z⁴ + 2z² + 1`. The lesson's program prints this row as `['1', '0', '2', '0', '1']` with remainder `0`.

*The lesson's second case, α = 0 (not a root).*

1. Bring down `1`. Every later step adds `0 ×` something, so the row is copied: `−2`, `2`, `−4`, `1`, and finally `−2`.
2. Quotient row `1, −2, 2, −4, 1`, remainder `−2`. And `p(0) = −2`: the remainder is the value at α. Division by `z − 0 = z` drops the constant term and lowers every other power by one.

*Division 2, the quotient `1, 0, 2, 0, 1` by `z − i` (α = i).*

1. Bring down `1`.
2. `0 + i × 1 = i`.
3. `2 + i × i = 2 − 1 = 1`.
4. `0 + i × 1 = i`.
5. `1 + i × i = 1 − 1 = 0`. Remainder 0: i is a root.

Quotient row `1, i, 1, i`: the polynomial `z³ + i z² + z + i`.

*Division 3, that quotient by `z − i` again.*

1. Bring down `1`.
2. `i + i × 1 = 2i`.
3. `1 + i × 2i = 1 + 2i² = 1 − 2 = −1`.
4. `i + i × (−1) = i − i = 0`. Remainder 0: i is a root a second time.

Quotient row `1, 2i, −1`: the polynomial `z² + 2i z − 1`. Check: `(z + i)² = z² + 2i z + i² = z² + 2i z − 1`. So what is left is `(z + i)²`.

*A third division by `z − i`, to see it fail.*

1. Bring down `1`.
2. `2i + i × 1 = 3i`.
3. `−1 + i × 3i = −1 − 3 = −4`. Remainder −4, not 0.

So `(z − i)` divides exactly twice: the multiplicity of the root i is 2. (The remainder is the value of `z² + 2iz − 1` at `z = i`: `−1 − 2 − 1 = −4`.)

*Divisions 4 and 5, by `z + i` (α = −i).* From the row `1, 2i, −1`:

1. Bring down `1`.
2. `2i + (−i) × 1 = i`.
3. `−1 + (−i) × i = −1 − i² = −1 + 1 = 0`. Remainder 0. Quotient row `1, i`: the polynomial `z + i`.
4. Divide `1, i` by `z + i`: bring down `1`; `i + (−i) × 1 = 0`. Remainder 0. Quotient row `1`.

Five divisions with remainder 0, and the constant 1 is left. So `p(z) = 1 × (z − 2)(z − i)(z − i)(z + i)(z + i)`, with root multiset `{2, i, i, −i, −i}`.

Check with the coefficient identities (exercise 8). Sum with multiplicity: `2 + i + i − i − i = 2`; the coefficient of `z⁴` in p is −2, minus the sum. Product with multiplicity: `2 × i × i × (−i) × (−i) = 2 × i² × i² = 2 × (−1)(−1) = 2`; the constant term of p is −2, which is `(−1)^5 × 2`.

**In Python, line by line.** The same five divisions, with Python's built-in complex numbers. (The lesson's own program stays in exact rational arithmetic; this one trades exactness for the ability to divide by `z − i`. Here every intermediate number has integer real and imaginary parts, so the float results are exact.)

<!-- run:066-16 -->
```python
def divide_by_linear(coefficients, alpha):
    """Coefficients are highest power first. Return (quotient, remainder) of division by z - alpha."""
    row = [coefficients[0]]
    for coefficient in coefficients[1:]:
        row.append(coefficient + alpha * row[-1])
    return row[:-1], row[-1]

def show(values):
    return "[" + ", ".join(str(int(v.real)) if v.imag == 0 else str(v) for v in map(complex, values)) + "]"

p = [1, -2, 2, -4, 1, -2]
print("p                 ", show(p))
q1, r1 = divide_by_linear(p, 2)
print("divide by z - 2:  ", show(q1), " remainder", r1)
q2, r2 = divide_by_linear(q1, 1j)
print("divide by z - i:  ", show(q2), " remainder", r2)
q3, r3 = divide_by_linear(q2, 1j)
print("divide by z - i:  ", show(q3), " remainder", r3)
q4, r4 = divide_by_linear(q3, 1j)
print("a third time:     ", show(q4), " remainder", r4, " (not zero: i has multiplicity exactly 2)")
q5, r5 = divide_by_linear(q3, -1j)
print("divide by z + i:  ", show(q5), " remainder", r5)
q6, r6 = divide_by_linear(q5, -1j)
print("divide by z + i:  ", show(q6), " remainder", r6)
print("what is left is the constant", show(q6), "= the leading coefficient; 5 factors were removed")
```
<!-- out:066-16 -->
```text
p                  [1, -2, 2, -4, 1, -2]
divide by z - 2:   [1, 0, 2, 0, 1]  remainder 0
divide by z - i:   [1, 1j, 1, 1j]  remainder 0j
divide by z - i:   [1, 2j, -1]  remainder 0j
a third time:      [1, 3j]  remainder (-4+0j)  (not zero: i has multiplicity exactly 2)
divide by z + i:   [1, 1j]  remainder 0j
divide by z + i:   [1]  remainder 0j
what is left is the constant [1] = the leading coefficient; 5 factors were removed
```

- Lines 1 to 6: the division recipe in four lines. `row[-1]` is the number most recently written. The function returns everything but the last number as the quotient, and the last number as the remainder.
- Lines 8 and 9: `show` prints a list of numbers, writing a complex number with zero imaginary part as an integer so that the rows are readable.
- Lines 13 and 14: division by `z − 2`. Output `[1, 0, 2, 0, 1]`, remainder `0`.
- Lines 15 to 18: two divisions by `z − i`. The rows are `[1, 1j, 1, 1j]` and `[1, 2j, -1]`, the two found by hand, both with remainder `0j`.
- Lines 19 and 20: the third attempt. Remainder `(-4+0j)`: not zero.
- Lines 21 to 24: two divisions by `z + i`, ending with the row `[1]`.

#### Worked example 4, slowly: residual, distance, and what one says about the other

**How to think about it.** Suppose a program returns a number z and claims "this is approximately a root of p". There are two different ways to measure how good z is.

- The **residual** `|p(z)|` asks: how nearly does z satisfy the equation? It can be computed from z and p alone.
- The **error** or **root distance** `min_j |z − r_j|` asks: how far is z from an actual root? It cannot be computed without knowing the roots.

People compute the first and want the second. The example shows two ways the residual misleads.

*A repeated root makes the residual far smaller than the distance.* Near a root of multiplicity m, the polynomial behaves like `(distance)^m`. A distance of one thousandth with `m = 8` gives a residual near `10^(−24)`.

*A small leading coefficient makes the residual small everywhere.* `p(z) = ε(z − 10)` is small at every z of moderate size when ε is tiny, although its only root is at 10. A residual has units: it is measured on the scale of the coefficients. It has to be compared with that scale before it means anything.

The bound at the end of the example repairs both, in a qualified way. Write `p(z) = a_n (z − r_1)...(z − r_n)`. Let d be the distance from z to the nearest root. Every factor `|z − r_j|` is at least d. So `|p(z)| ≥ |a_n| d^n`, which rearranges to `d ≤ (|p(z)|/|a_n|)^(1/n)`. Dividing by `|a_n|` removes the scale problem. Taking the n-th root accounts for the worst case, in which all n roots sit together.

**Say it aloud.**

- "the residual at z": `|p(z)|`. "The residual is ten to the minus twelve."
- "the root distance" or "the error": the distance from z to the nearest root.
- `d ≤ (|p(z)|/|a_n|)^(1/n)`: "d is at most the n-th root of the quotient: residual divided by the modulus of the leading coefficient".
- Say "a small residual" and "a small error" as two different things. "The residual is small" does not license "the root is accurate".

**By hand, every step.** *The eighth-power example.* `p(z) = (z − 1)^8`, `z = 1 + 2^(−10)`.

1. Root distance: `|z − 1| = 2^(−10) = 1/1024 ≈ 0.000977`. About one thousandth.
2. Residual: `(2^(−10))^8 = 2^(−80)`. Since `2^10 = 1024 ≈ 10³`, `2^(−80) ≈ 10^(−24)`; more exactly `8.27 × 10^(−25)`.
3. The bound: `n = 8`, `a_n = 1`, so `d ≤ (2^(−80))^(1/8) = 2^(−10)`. The bound gives exactly the true distance. This is the case of equality, because all eight roots are at the same place.
4. The naive reading "residual `10^(−24)`, so the root is right to 24 digits" is wrong by 21 digits.

*The scaled linear example.* `p(z) = ε(z − 10)` with `ε = 10^(−20)`, at `z = 0`.

1. Residual: `|ε(0 − 10)| = 10ε = 10^(−19)`.
2. Root distance: `|0 − 10| = 10`.
3. The bound: `n = 1`, `a_n = ε`: `d ≤ (10ε/ε)^(1/1) = 10`. Again exactly the true distance. Dividing by the leading coefficient undid the scaling.

*The degree-four case of exercise 13.* A monic polynomial of degree 4 with residual at most `10^(−12)`.

1. `d ≤ (10^(−12))^(1/4) = 10^(−3)`.
2. So some root lies within one thousandth. Not within `10^(−12)`.
3. The bound cannot be improved in general: `p(z) = z⁴` at `z = 10^(−3)` has residual exactly `10^(−12)` and root distance exactly `10^(−3)`.

**In Python, line by line.** The lesson's program computes the exact numbers above with `Fraction`. The program below asks a floating-point root finder for the roots of the same eighth-power polynomial, given by its expanded coefficients.

<!-- run:066-17 -->
```python
from fractions import Fraction

import numpy as np

distance = Fraction(1, 1024)
print("exact: distance to the root", distance, "  residual (distance)**8 =", float(distance ** 8))

coefficients = [1, -8, 28, -56, 70, -56, 28, -8, 1]
roots = np.roots(coefficients)
errors = np.abs(roots - 1.0)
residuals = np.abs(np.polyval(coefficients, roots))
print("numpy.roots on the expanded (z - 1)^8: every exact root is 1")
print("  largest distance of a computed root from 1:", f"{errors.max():.3f}")
print("  smallest distance of a computed root from 1:", f"{errors.min():.3f}")
print("  largest residual |p(root)|:", f"{residuals.max():.1e}")
print("  bound from the residual, (residual)**(1/8):", f"{residuals.max() ** (1 / 8):.3f}")

simple = np.roots([1, -6, 11, -6])
print("numpy.roots on (z-1)(z-2)(z-3): largest error", f"{np.abs(np.sort(simple.real) - np.array([1.0, 2.0, 3.0])).max():.1e}")
```
<!-- out:066-17 -->
```text
exact: distance to the root 1/1024   residual (distance)**8 = 8.271806125530277e-25
numpy.roots on the expanded (z - 1)^8: every exact root is 1
  largest distance of a computed root from 1: 0.022
  smallest distance of a computed root from 1: 0.021
  largest residual |p(root)|: 4.9e-14
  bound from the residual, (residual)**(1/8): 0.022
numpy.roots on (z-1)(z-2)(z-3): largest error 2.0e-15
```

- Lines 5 and 6: the exact distance `1/1024` and the residual `8.271806125530277e-25`.
- Line 8: the coefficients of `(z − 1)^8` expanded: the binomial coefficients `1, 8, 28, 56, 70, 56, 28, 8, 1` with alternating signs.
- Line 9: `np.roots` returns eight computed roots. Every exact root is 1.
- Lines 10 to 14: the distance of each computed root from 1. The largest is `0.022` and the smallest `0.021`. Every one of the eight computed roots is wrong in the second decimal place, in arithmetic that carries about sixteen digits.
- Lines 11 and 15: the residual at the computed roots, at most `4.9e-14`. Tiny.
- Line 16: the bound from that residual, `(4.9e-14)^(1/8) ≈ 0.022` (three decimal places). The exact-residual theorem would give a bound; this floating-point estimate has a scale comparable to the measured error. (A caution about this line: a residual of order `1e-14` computed in floating point is itself mostly rounding error, so the agreement to three digits should not be over-read. The lesson's statement of the bound requires the exact residual.)
- Lines 18 and 19: the same function on `(z − 1)(z − 2)(z − 3)`, whose roots are simple. The largest error is `2.0e-15`. The root finder is not at fault; the repeated root is.

So the eight-fold root turned rounding errors of size about `10^(−16)` in the calculation into errors of size about `10^(−2)` in the roots: the eighth root of `10^(−16)` is `10^(−2)`.

**Common mistake.** Reporting a residual as if it were an accuracy: "the solver's residual is 1e-14, so the roots are correct to 14 digits". For a simple, well-separated root and a sensibly scaled polynomial the two are often close. Near a repeated root, or with a tiny leading coefficient, they are not. The repair is to state three things with any residual: the degree, the leading coefficient (or another scale), and whether repeated or clustered roots are possible.

**Why a researcher cares.** The same gap between "the equation is nearly satisfied" and "the answer is nearly right" appears with every stopping rule based on a residual: a small gradient norm does not by itself mean the parameters are near a minimizer, and a small training loss does not by itself mean the weights are near the weights you wanted. How much a small residual says about the error is governed by conditioning, and a flat direction (here: a repeated root, where `p` and several of its derivatives vanish together) is the standard way for conditioning to be bad. [Lesson 029](../03_linear_algebra/029_pca_conditioning_and_numerical_rank.md) introduced the condition number for linear systems, and lesson [079](079_polynomial_root_residuals_conditioning_and_newton_methods.md) of this module develops it for polynomial roots.

## Translation practice

Translate “a degree-five complex polynomial has five roots counting multiplicity” into `p(z)=a_5∏_(j=1)^5(z−r_j)`, with a_5≠0 and repeated r_j allowed. It does not assert five different answers.

Translate “this matrix has a complex eigenvalue” into the quantified statement: there exist lambda in C and v in C^n with v≠0 and Av=lambda v. The vector field matters even when the entries of A happen to be real.

Repair “trace is the sum of distinct eigenvalues”: it is the sum with algebraic multiplicity. Repair “a residual of 10^(-20) means twenty accurate digits in the root”: residual, coefficient scale, multiplicity, and input/output arithmetic must be distinguished. In Python, `p == 0` compares values actually represented; it does not prove that an approximate mathematical input is an exact root.

## Exercises

1. State the root sets of the zero polynomial, the constant seven, and z^4. Which root-count statements apply to each?
2. Derive division by z−alpha from the identity for z^j−alpha^j. Explain why alpha=0 requires no exception.
3. List all cube roots of −8 using polar form, without using the general root-existence theorem.
4. For `p(z)=2z³−7z+4`, show that |z|≥12 implies `|p(z)|>|p(0)|`. Identify the leading coefficient and S in the proof.
5. Explain why an infimum does not automatically provide a minimizer. Give an example on an open interval and identify the step that fails.
6. For `q(w)=1+2iw²+3w³`, verify the bound 59/64 at the displacement in worked example 1. Why is the conclusion a decrease rather than a root?
7. Explain why the least positive index k exists in the normalized polynomial. Explain separately why it would fail for a nonzero constant polynomial.
8. For `(z−2)(z²+1)²`, give the degree, distinct roots, each multiplicity, sum of roots with multiplicity, and product of roots with multiplicity.
9. Prove that nonreal roots of a real polynomial have equal multiplicities in conjugate pairs. Deduce a real root exists in odd degree.
10. Find the eigenvalues and their algebraic and geometric multiplicities for `[[2,1,0],[0,2,0],[0,0,−1]]`. Check trace and determinant using all repetitions.
11. For the quarter-turn matrix `[[0,−1],[1,0]]`, find one nonzero complex eigenvector for each eigenvalue. Explain why no real eigenvector exists.
12. Explain why a nonidentity permutation cannot contribute to the t^(n−1) coefficient of det(tI−A). Include the case n=1.
13. If a monic degree-four polynomial has exact residual at most 10^(-12) at z, what root-distance bound follows? Is distance at most 10^(-12) justified?
14. Does the existence theorem establish convergence of Newton's iteration from every starting point? Identify which required algorithmic claim is absent from the proof.
15. Give a matrix with a repeated eigenvalue that is diagonalizable, and one with the same repeated eigenvalue that is not. Explain the distinguishing eigenspace dimensions.
16. Derive the inequality “geometric multiplicity ≤ algebraic multiplicity” using a basis beginning with eigenspace vectors. State exactly where the block determinant argument is used.

## Worked solutions

1. The zero polynomial vanishes at every complex input and has no degree here. Seven never vanishes; its degree is zero. The polynomial z^4 has the single distinct root zero with multiplicity four. The positive-degree existence theorem and the count of four with repetition apply to z^4, not to seven or the zero polynomial.
2. Subtract p(alpha) from p(z), cancel the constant terms, and write each remaining difference as `a_j(z^j−alpha^j)`. Factor out z−alpha using the finite telescoping sum. The highest remaining power is z^(n−1) with coefficient a_n. The sum uses multiplication and addition by alpha, never 1/alpha, so alpha=0 is valid; the remainder is always p(alpha).
3. Write −8 as `8 cis(pi)`. The three arguments are pi/3, pi, and 5pi/3, and the radius is two. The roots are `1+i√3`, `−2`, and `1−i√3`. Cubing uses the angle-addition law. These are distinct, and any cube root must have that radius and one of those angles modulo a full turn.
4. Here a_n=2 and S=|4|+|−7|+|0|=11. For r≥12, `|p(z)|≥2r³−11r²=r³(2−11/r)≥r³≥1728>4=|p(0)|`. The radius is sufficient; it is not claimed to be the smallest possible.
5. On (0,1), f(x)=x has infimum zero but f(x)>0 everywhere. The approximating sequence 1/(j+1) converges to zero, outside the allowed interval. The closed-disk proof explicitly keeps the limit in the domain and can therefore evaluate p there.
6. With u=cis(pi/4), u²=i, so `2i(ru)²=−2r²`. The modulus of the last term is 3r³ because |u|=1. At r=1/4, triangle inequality gives `1−1/8+3/64=59/64`. This is a positive upper bound strictly below one, not an equation setting q to zero. It disproves that zero minimizes |q|.
7. Translation of a degree-n polynomial preserves its nonzero leading coefficient; dividing by nonzero a also preserves degree. Among the finite positive indices with nonzero coefficients there is a smallest. A nonzero constant normalizes to q=1, with no such index, and indeed has positive constant modulus without a root. The n≥1 hypothesis is essential.
8. Degree five; distinct roots 2,i,−i; multiplicities 1,2,2. The sum is `2+i+i−i−i=2`; the product is `2*i²*(−i)²=2`. The expanded constant coefficient is −2, consistent with `(-1)^5` times the root product for this monic polynomial.
9. For real coefficients, conjugating a factorization about alpha produces a factorization about conj(alpha). The leftover factor evaluated at conj(alpha) is the conjugate of a nonzero value, so it remains nonzero, establishing the same maximal exponent. Nonreal factors therefore occupy even total multiplicity. Odd total degree leaves at least one real root.
10. The characteristic polynomial is `(t−2)²(t+1)`. At lambda=2, `(A−2I)v=(v₂,0,−3v₃)` vanishes exactly when v₂=v₃=0; dimensions are algebraic two, geometric one. At lambda=−1, the first two equations force v₁=v₂=0 while v₃ is free; both multiplicities are one. Trace is three and determinant −4. The two available eigenvector directions cannot span three dimensions.
11. At lambda=i, v=(1,−i) satisfies Av=(i,1)=iv. At lambda=−i, v=(1,i) satisfies Av=(−i,1)=−iv. A real eigenvalue would be a real root of t²+1, which has none; a nonzero real eigenvector for a real matrix would force its corresponding eigenvalue to be real by comparing any nonzero coordinate of v with Av.
12. Moving a position j to another value uses the image that the formerly fixed position would have occupied, so at least one other position must move. Every moved position selects an off-diagonal factor with no t. Therefore a nonidentity term has at most n−2 t factors. At n=1 there is only the identity permutation, and χ_A(t)=t−a_11 has constant coefficient −tr(A) directly.
13. Degree n=4 and leading coefficient one give distance to some complex root at most `(10^(-12))^(1/4)=10^(-3)`. The much tighter 10^(-12) distance is unjustified. For p(z)=z^4 at z=10^(-3), the residual is exactly 10^(-12) and nearest-root distance is exactly 10^(-3), so the general bound cannot be tightened that way.
14. No. The proof constructs a global minimizer using a convergent subsequence and derives a contradiction if its value is nonzero. It gives no Newton iterates, no claim that a Newton denominator stays nonzero, and no convergence basin or error estimate for that iteration. Existence is not an algorithmic guarantee.
15. The matrix 2I in dimension two has χ(t)=(t−2)² and eigenspace dimension two, so it already is diagonal. The matrix `[[2,1],[0,2]]` has the same χ but eigenspace spanned only by (1,0), so it lacks an eigenvector basis. Repetition alone does not determine diagonalizability.
16. Let d independent eigenvectors for lambda begin a basis and let P be its basis matrix. The first d columns of `P^(-1)AP` have lambda on their corresponding diagonal and zeros elsewhere. This gives the block matrix `[[lambda I_d,B],[0,C]]`. Similarity preserves χ by determinant multiplication; the block determinant formula gives χ(t)=(t−lambda)^d det(tI−C). Hence its root multiplicity is at least d. The block formula is the step converting d preserved eigenvector directions into d polynomial factors.

## Checkpoint

Without consulting the proof, reconstruct the three essential steps: a leading-term lower bound outside a disk, an attained minimum via a subsequence inside the disk, and a direction producing a strict decrease if the value is nonzero. State where completeness enters and why solving a pure-power equation for a direction is not circular use of the general theorem.

Then explain why root existence plus linear division gives every factor with multiplicity, and derive trace and determinant identities from characteristic-polynomial coefficients. Use a defective matrix to demonstrate that this reasoning does not assume an eigenvector basis. Finally, explain both residual examples and the hypotheses of the root-distance bound.

This closes the complex polynomial root-existence/factorization obligation behind the eigenvalue identities in lesson 026. It does not deliver numerical eigenvalue/root-finding algorithms, a proof of a general radical formula, complex integration, or a complete complex spectral theory. Stable numerical matrix algorithms remain a separate course obligation.

For another university presentation of the existence theorem, see Lankham, Nachtergaele, and Schilling's [UC Davis notes](https://www.math.ucdavis.edu/~anne/WQ2007/mat67-Ld-FTA.pdf), checked 2026-10-04. The exercises, exact examples, and connections between the local course obligations are authored here; that reading is optional reinforcement rather than a prerequisite substituted for the proof.

[Previous lesson](065_determinants_from_multilinearity.md) · [Next lesson: numerical orthogonality and Householder QR](067_numerical_orthogonality_householder_qr_and_least_squares.md) · [Course map](../../COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

Use this list whenever a complex number, a polynomial root, an eigenvalue or a statement "this matrix has (no) eigenvalues" appears in a paper, a log or your own code.

1. **Over which numbers?** Real or complex? "No eigenvalues", "cannot be factored" and "no solution" usually mean "none over the reals". Over the complex numbers a polynomial of degree n has exactly n roots counted with multiplicity.
2. **Is this a statement about existence or about an algorithm?** The fundamental theorem says a root exists. It gives no procedure, no convergence guarantee and no error bound.
3. **Counted how?** With multiplicity (degree, trace, determinant) or distinct (the set of solutions)? Algebraic multiplicity or geometric multiplicity?
4. **For a complex number: what are its modulus and its angle?** The modulus answers "does it grow or shrink"; the angle answers "does it turn, and how fast". Ask for both before interpreting an eigenvalue.
5. **Are the coefficients or the matrix entries real?** Then nonreal roots and eigenvalues come in conjugate pairs. If a pair is missing its partner, something is wrong.
6. **Does the matrix meet the solver's contract?** For real inputs, `eigh` and `eigvalsh` require symmetry, `A = Aᵀ`. For complex inputs they require Hermitian symmetry, `A = conj(A)ᵀ`. Without that property, these tools are inappropriate; real eigenvalues and a full eigenvector basis are not guaranteed.
7. **Is that a residual or an error?** A small `|p(z)|` or a small `|Av − λv|` says the equation is nearly satisfied. How close z is to a true root depends on scale and on multiplicity.
8. **Where does the bound hold?** Every estimate in this lesson has a range: `r ≥ max(1, 2S/|a_n|)` for growth, `r` small enough for the decrease. State the range with the bound.
9. **Can an independent route check it?** Trace against the sum of eigenvalues, determinant against their product, a root against substitution, a factorization against multiplying out.

### Where this lives in real systems

- **Rotary position embeddings.** RoPE rotates each pair of coordinates of a query or key by an angle proportional to the token position. The RoFormer paper states the two-dimensional case with complex numbers (the encoded vector is the original times `e^(imθ)`) and then as a 2-by-2 rotation matrix. In this repository: `rope_cache` and `apply_rope` in `code/lab_gpt/my_gpt.py`; [Chapter 12, section 12.6](../../../tutorial/12_after_the_paper.md); [Chapter 17, section 17.4](../../../tutorial/17_linear_algebra_deeper.md); [Chapter 19, Step 2](../../../tutorial/19_build_a_modern_gpt.md).
- **Momentum.** The heavy-ball update on a quadratic direction is a 2-by-2 linear recurrence. Its eigenvalues are complex over a wide range of step sizes, with modulus `√β`. In this repository: [Chapter 18, sections 18.2 and 18.3](../../../tutorial/18_optimization_deep_dive.md), which cite Goh's article for the stability range.
- **Eigenvalues of non-symmetric matrices.** [Section 20 of the linear algebra foundations](../../../tutorial/00_math_foundations_2_linear_algebra.md) uses the quarter turn as its example of a real matrix without real eigenvectors and cites this lesson. [Chapter 17, section 17.5](../../../tutorial/17_linear_algebra_deeper.md) treats eigenvalues briefly and moves to the singular value decomposition. Every real or complex matrix has an SVD. Its singular values are real and nonnegative; its singular-vector factors can be complex. For a real matrix those factors can be chosen real. For the one-by-one matrix `[i]`, an SVD is `[i] = [i][1][1]`: the singular value is 1, but entirely real factors could not produce i. Singular values describe stretching even when eigenvalues are nonreal. The [NumPy SVD documentation](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html), opened for this review dated 2026-12-08, accepts “A real or complex array” and demonstrates reconstruction of complex inputs.
- **Root finders.** `numpy.roots` computes the eigenvalues of a companion matrix; `numpy.linalg.eig` calls LAPACK's general eigenvalue routine. Both return floating-point approximations, in no promised order. Later lessons of this module ([076](076_power_inverse_and_rayleigh_quotient_iteration.md), [078](078_qr_eigenvalue_iteration_convergence_deflation_and_limits.md), [079](079_polynomial_root_residuals_conditioning_and_newton_methods.md)) build such algorithms.
- **Gradient descent on a quadratic.** Without momentum the recurrence matrix is symmetric and every eigenvalue `1 − ηλ` is real ([Classical machine learning foundations](../../../tutorial/00_classical_ml_foundations.md)). The only possible oscillation is a sign flip every step. Complex eigenvalues, and with them oscillations of longer period, enter only when the update keeps extra state such as a velocity.

### A small investigation

**Question.** The step-by-step part on trace and determinant claims that, for the momentum recurrence, the angle of the eigenvalue predicts how often the parameter changes sign and the modulus predicts how fast the oscillation dies out. Does a simulation agree with both predictions, over several settings, including one with real eigenvalues?

**Prediction, written before running.** Four settings of (β, ηλ): (0.5, 0.05), (0.9, 0.05), (0.9, 0.5), (0.9, 2.0). The discriminant `(1 − ηλ + β)² − 4β` is `2.1025 − 2 > 0` for the first and negative for the other three. So I predict: (1) the first run never changes sign; (2) in each of the other three, the number of sign changes of `θ_k` over 300 steps is `300 φ / 180°`, to within one, where φ is the angle of the eigenvalue, because a cosine changes sign once per half turn; (3) the three complex runs all decay at the same rate, `log √0.9 = −0.05268` per step, although their step sizes differ by a factor of 40; (4) the real run decays at the rate of its larger eigenvalue.

**Method.** Simulate the recurrence in its two-term form `θ_(k+1) = (trace) θ_k − (det) θ_(k−1)` for 300 steps from `θ_0 = 1`, `v_0 = 0`. Count sign changes between consecutive values. Measure the decay as the logarithm of the ratio of two peak sizes 200 steps apart (the largest `|θ|` in a window of one period at the start and in a window of one period starting at step 200), divided by 200.

**Criterion, decided before running.** Prediction (1): zero sign changes. Prediction (2): counted value within 1 of the predicted value. Predictions (3) and (4): measured rate within 5% of the predicted rate. Any miss refutes that prediction.

<!-- run:066-18 -->
```python
import cmath
import math

def run(eta_lam, beta, steps=300):
    """Heavy-ball momentum on L = (lam/2) theta^2, written as a two-term recurrence for theta."""
    trace, det = 1 - eta_lam + beta, beta
    theta_prev, theta = 1.0, 1.0 - eta_lam
    history = [theta_prev, theta]
    for _ in range(steps - 1):
        theta_prev, theta = theta, trace * theta - det * theta_prev
        history.append(theta)
    return trace, det, history

print("beta  eta*lam  eigenvalues  predicted sign changes  counted  predicted log-decay  measured")
for beta, eta_lam in [(0.5, 0.05), (0.9, 0.05), (0.9, 0.5), (0.9, 2.0)]:
    trace, det, history = run(eta_lam, beta)
    steps = len(history) - 1
    discriminant = trace ** 2 - 4 * det
    counted = sum(history[k] * history[k + 1] < 0 for k in range(steps))
    if discriminant < 0:
        eigenvalue = (trace + cmath.sqrt(discriminant)) / 2
        rho, phi = abs(eigenvalue), cmath.phase(eigenvalue)
        kind = f"complex, angle {math.degrees(phi):6.2f}"
        predicted = f"{steps * phi / math.pi:6.1f}"
        window = int(round(2 * math.pi / phi)) + 1
    else:
        rho = (trace + math.sqrt(discriminant)) / 2
        kind = f"real {rho:.4f}, {(trace - math.sqrt(discriminant)) / 2:.4f}"
        predicted = "   0.0"
        window = 5
    first = max(abs(x) for x in history[:window])
    last = max(abs(x) for x in history[200:200 + window])
    measured = math.log(last / first) / 200
    print(f"{beta:4.1f}  {eta_lam:7.2f}  {kind:22s}  {predicted:>8s}  {counted:7d}  {math.log(rho):19.5f}  {measured:8.5f}")
```
<!-- out:066-18 -->
```text
beta  eta*lam  eigenvalues  predicted sign changes  counted  predicted log-decay  measured
 0.5     0.05  real 0.8851, 0.5649          0.0        0             -0.12208  -0.12116
 0.9     0.05  complex, angle  12.83       21.4       21             -0.05268  -0.05391
 0.9     0.50  complex, angle  42.45       70.8       71             -0.05268  -0.05326
 0.9     2.00  complex, angle  93.02      155.0      155             -0.05268  -0.05159
```

**Result.** All four predictions are confirmed. The real case has 0 sign changes. The three complex cases have 21, 71 and 155 sign changes against predictions of 21.4, 70.8 and 155.0. The measured decay rates of the complex cases are −0.05391, −0.05326 and −0.05159 against the single predicted value −0.05268: within 2.4%, 1.1% and 2.1%. The real case decays at −0.12116 against a predicted −0.12208, within 0.8%. The complex cases with `β = 0.9` decay **more slowly** than the real case with `β = 0.5`: about 5% per step against about 11%.

**What would have changed my mind.** If the three complex runs had decayed at visibly different rates, the claim "the determinant is β, so the modulus is √β whatever the step size" would be wrong, and I would look for an algebra error in the matrix. If the sign-change counts had been off by a factor of two, I would suspect that I had confused a full turn with a half turn. The measured rates differ from the prediction in the third digit; that is expected, because the peak in a window of whole steps does not land exactly on the envelope, and it is why the criterion allowed 5%. What the experiment does not show: anything about losses that are not quadratic, or about several directions with different curvatures at once.

### Say it in one minute

"A complex number is a point in the plane. Adding two of them puts arrows tip to tail; multiplying them multiplies the lengths and adds the angles, so multiplying by i is a quarter turn. The fundamental theorem of algebra says every polynomial of positive degree has a complex root. The proof has three steps. Far from the origin the leading term dominates, so the size of p is large outside some disk. Inside the closed disk the size of p attains a minimum, by completeness and continuity. And a nonzero value cannot be that minimum, because there is always a direction in the complex plane along which the first changing term points straight back at zero and the remaining terms are too small to cancel it. Dividing out one root at a time gives n linear factors, counted with multiplicity; with real coefficients the nonreal roots come in conjugate pairs. Applied to the characteristic polynomial, this says every square matrix has n complex eigenvalues, whose sum is the trace and whose product is the determinant, whether or not there are enough eigenvectors. A rotation has eigenvalues cos theta plus or minus i sin theta: modulus one, angle theta. So in a linear recurrence, a complex pair of eigenvalues gives a real invariant plane where, in a suitable basis, the state turns by the angle each step and scales by the modulus: an oscillation inside a growing or shrinking envelope."

## More practice, fully worked

### Problem 1 (routine, by hand)

(a) Compute `(2 − 3i)(1 + 4i)` and check the result with the rule for moduli. (b) Find all fourth roots of −16 and draw them.

**Solution.**

(a)

1. Distribute: `2 × 1 + 2 × 4i − 3i × 1 − 3i × 4i = 2 + 8i − 3i − 12i²`.
2. Replace `i²` by −1: `−12i² = 12`.
3. Collect: real part `2 + 12 = 14`, imaginary part `8 − 3 = 5`. Result `14 + 5i`.
4. Check with moduli. `|2 − 3i|² = 4 + 9 = 13`. `|1 + 4i|² = 1 + 16 = 17`. Product `13 × 17 = 221`. And `|14 + 5i|² = 196 + 25 = 221`. Equal, as `|zw| = |z||w|` requires.

(b)

1. Polar form: −16 has modulus 16 and angle 180°.
2. Modulus of each root: the positive real number with fourth power 16, which is 2.
3. Angles: `(180° + 360° k)/4` for k = 0, 1, 2, 3: 45°, 135°, 225°, 315°.
4. `cos 45° = sin 45° = √2/2`, so the root at 45° is `2(√2/2 + i√2/2) = √2 + √2 i`.
5. The others by symmetry: `−√2 + √2 i`, `−√2 − √2 i`, `√2 − √2 i`.
6. Check the first: `(√2 + √2 i)² = 2 + 4i + 2i² = 4i`, and `(4i)² = 16i² = −16`. Correct.
7. Drawing: four points on the circle of radius 2, at the corners of a square whose sides are parallel to the axes. None is real, which agrees with the fact that no real number has a negative fourth power. They form two conjugate pairs, as the real polynomial `z⁴ + 16` requires.

<!-- run:066-19 -->
```python
import cmath
import math

product = (2 - 3j) * (1 + 4j)
print("(2 - 3i)(1 + 4i) =", product, "  |.|^2 =", product.real ** 2 + product.imag ** 2,
      "  |2-3i|^2 * |1+4i|^2 =", (4 + 9) * (1 + 16))
print("fourth roots of -16:")
for k in range(4):
    root = cmath.rect(2.0, (math.pi + 2 * math.pi * k) / 4)
    shown = complex(round(root.real, 6), round(root.imag, 6))
    fourth = root ** 4
    print(f"  k = {k}: angle {45 + 90 * k} degrees, root {shown}, fourth power {complex(round(fourth.real, 6), round(fourth.imag, 6) + 0.0)}")
print("sqrt(2) =", round(math.sqrt(2), 6))
```
<!-- out:066-19 -->
```text
(2 - 3i)(1 + 4i) = (14+5j)   |.|^2 = 221.0   |2-3i|^2 * |1+4i|^2 = 221
fourth roots of -16:
  k = 0: angle 45 degrees, root (1.414214+1.414214j), fourth power (-16+0j)
  k = 1: angle 135 degrees, root (-1.414214+1.414214j), fourth power (-16+0j)
  k = 2: angle 225 degrees, root (-1.414214-1.414214j), fourth power (-16+0j)
  k = 3: angle 315 degrees, root (1.414214-1.414214j), fourth power (-16+0j)
sqrt(2) = 1.414214
```

The program confirms `14 + 5i`, the value 221 both ways, and the four roots `±1.414214 ± 1.414214i` with fourth power −16.

### Problem 2 (by hand: factor a cubic completely)

Factor `p(z) = z³ − z² + 2` into linear factors over the complex numbers. Then write it as a product of real factors of degree one and two.

**Solution.**

1. Coefficient row, with a 0 for the missing z term: `1, −1, 0, 2`.
2. Look for an integer root among the divisors of 2: `1, −1, 2, −2`. `p(1) = 1 − 1 + 2 = 2`. Not a root. `p(−1) = −1 − 1 + 2 = 0`. A root.
3. Divide by `z + 1`, so `α = −1`. Bring down `1`. `−1 + (−1) × 1 = −2`. `0 + (−1) × (−2) = 2`. `2 + (−1) × 2 = 0`.
4. Quotient `z² − 2z + 2`, remainder 0.
5. Quadratic formula: discriminant `4 − 8 = −4`, square roots `±2i`, roots `(2 ± 2i)/2 = 1 ± i`.
6. Complex factorization: `p(z) = (z + 1)(z − (1 + i))(z − (1 − i))`.
7. Real factorization: `p(z) = (z + 1)(z² − 2z + 2)`. The quadratic has negative discriminant, so it has no real root and cannot be split further over the reals.
8. Check the sum of the roots: `−1 + (1 + i) + (1 − i) = 1`, and minus the coefficient of `z²` is `−(−1) = 1`. Equal.
9. Check the product: `(−1)(1 + i)(1 − i) = (−1)(2) = −2`, and `(−1)³ × (constant term) = −2`. Equal.
10. Check by multiplying out: `(z + 1)(z² − 2z + 2) = z³ − 2z² + 2z + z² − 2z + 2 = z³ − z² + 2`. Correct.

The polynomial has odd degree and real coefficients, and it has exactly one real root and one conjugate pair, the pattern the lesson proved.

### Problem 3 (find and repair the error)

A notebook contains this argument about `A = [[0, −2], [2, 0]]`:

"`tI − A = [[t, −2], [2, t]]`, so the characteristic polynomial is `t² − 4` and the eigenvalues are 2 and −2. So A stretches one direction by 2 and reverses and stretches another by 2."

Find the error without redoing the whole calculation first. Then repair it.

**Solution.**

1. A fast independent check: the product of the eigenvalues must be the determinant. The claimed product is `2 × (−2) = −4`. The determinant of A is `0 × 0 − (−2) × 2 = 4`. They disagree, so the eigenvalues are wrong. (The trace check passes: `2 + (−2) = 0`, the trace. One check passing does not clear a result.)
2. Locate the error. `tI − A` subtracts every entry of A. The off-diagonal entries of A are −2 (top right) and 2 (bottom left), so the off-diagonal entries of `tI − A` are `+2` and `−2`: `tI − A = [[t, 2], [−2, t]]`. The notebook copied the entries of A without changing their signs. It also made a separate determinant-sign error: even its wrong matrix has determinant `t × t − (−2) × 2 = t² + 4`, not `t² − 4`. Negating both off-diagonal entries leaves their product unchanged, so the first error cannot explain the wrong polynomial by itself.
3. Repair. Determinant: `t × t − 2 × (−2) = t² + 4`.
4. Roots: `t² = −4`, so `t = 2i` or `t = −2i`.
5. Check: product `2i × (−2i) = −4i² = 4 = det(A)`. Sum `0 = tr(A)`. Both pass.
6. Repair the interpretation. The eigenvalues have modulus 2 and angles ±90°. A is 2 times the quarter turn `[[0, −1], [1, 0]]`: it rotates every vector by 90° and doubles its length. No real direction is kept, so "stretches one direction" is false. Check on a vector: `A (1, 0) = (0, 2)`, perpendicular to `(1, 0)` and twice as long.

(For this matrix the wrong sign pattern gives a matrix with both the same trace and the same determinant. For the 2-by-2 formula `t² − tr(A) t + det(A)` no sign bookkeeping is needed at all: trace 0, determinant 4, polynomial `t² + 4`.)

### Problem 4 (explain aloud)

Explain to a colleague, in about a minute and without writing, why a real 2-by-2 matrix with a nonreal conjugate pair of eigenvalues makes the iterates of `x_(k+1) = M x_k` oscillate, and why the iterates are nevertheless real numbers.

**Model answer.** "Take an eigenvector v with eigenvalue lambda. Applying M k times multiplies v by lambda to the k. Write lambda in polar form, with modulus rho and angle phi. Multiplying complex numbers multiplies lengths and adds angles, so lambda to the k has modulus rho to the k and angle k times phi: each step it turns by phi and scales by rho. Now, M is real, so its complex eigenvalues come as a conjugate pair with conjugate eigenvectors, and a real starting vector is a combination of the two with conjugate weights. After k steps the two contributions are still conjugates of each other, so their imaginary parts cancel and their sum is twice the real part of one of them. The real part of something with angle k phi is a cosine of k phi. For this two-dimensional nonreal pair, each coordinate is C times rho to the k times a shifted cosine; C and the shift come from the starting state. The cosine advances by phi per step: an oscillation with a phase cycle of three hundred sixty degrees divided by phi when phi is in degrees, or two pi divided by phi in radians, inside an envelope proportional to rho to the k. This cycle length need not be an integer period of the sampled sequence. If rho is below one it dies out, if rho is above one it grows. A rotation matrix is the pure case: rho is one and phi is the rotation angle."

Points a listener should be able to check in the answer: polar form of the eigenvalue; "lengths multiply, angles add"; conjugate pair because M is real; cancellation of imaginary parts; the phase-cycle length; the envelope constant C and the role of the modulus.

### Problem 5 (coding)

Write a function that factors a cubic with real coefficients completely: find one real root by bisection (a real cubic always has one), divide it out with the division recipe, and solve the remaining quadratic with the quadratic formula using `cmath.sqrt`. Test it on `z³ − 3z² + 4z − 2`, on `z³ + 8` and on the lesson's `2z³ − 7z + 4`, and check each factorization at a complex test point.

**Solution.**

<!-- run:066-20 -->
```python
import cmath

def evaluate(coefficients, z):
    value = 0
    for coefficient in coefficients:
        value = value * z + coefficient
    return value

def real_root_by_bisection(coefficients, lo=-100.0, hi=100.0):
    """These cubics change sign on this interval; attempt at most 200 halvings."""
    if evaluate(coefficients, lo) * evaluate(coefficients, hi) > 0:
        raise ValueError("no sign change on the interval")
    for _ in range(200):
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            break
        if evaluate(coefficients, lo) * evaluate(coefficients, mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2

def divide_by_linear(coefficients, alpha):
    row = [coefficients[0]]
    for coefficient in coefficients[1:]:
        row.append(coefficient + alpha * row[-1])
    return row[:-1], row[-1]

def factor_real_cubic(coefficients):
    r1 = real_root_by_bisection(coefficients)
    (a, b, c), remainder = divide_by_linear(coefficients, r1)
    root_of_discriminant = cmath.sqrt(b * b - 4 * a * c)
    return [r1, (-b + root_of_discriminant) / (2 * a), (-b - root_of_discriminant) / (2 * a)], remainder

for name, p in [("z^3 - 3z^2 + 4z - 2", [1, -3, 4, -2]), ("z^3 + 8", [1, 0, 0, 8]), ("2z^3 - 7z + 4", [2, 0, -7, 4])]:
    roots, remainder = factor_real_cubic(p)
    shown = [complex(round(complex(r).real, 6) + 0.0, round(complex(r).imag, 6) + 0.0) for r in roots]
    test = 0.3 - 1.1j
    rebuilt = p[0] * (test - roots[0]) * (test - roots[1]) * (test - roots[2])
    print(f"{name}: roots {shown}")
    print(f"    remainder of the division below 1e-9: {abs(remainder) < 1e-9}; at z = {test}: p(z) = {evaluate(p, test):.6f}, "
          f"product form = {rebuilt:.6f}")
```
<!-- out:066-20 -->
```text
z^3 - 3z^2 + 4z - 2: roots [(1+0j), (1+1j), (1-1j)]
    remainder of the division below 1e-9: True; at z = (0.3-1.1j): p(z) = 1.498000-1.386000j, product form = 1.498000-1.386000j
z^3 + 8: roots [(-2+0j), (1+1.732051j), (1-1.732051j)]
    remainder of the division below 1e-9: True; at z = (0.3-1.1j): p(z) = 6.938000+1.034000j, product form = 6.938000+1.034000j
2z^3 - 7z + 4: roots [(-2.109093+0j), (1.459261+0j), (0.649832+0j)]
    remainder of the division below 1e-9: True; at z = (0.3-1.1j): p(z) = -0.224000+9.768000j, product form = -0.224000+9.768000j
```

- `real_root_by_bisection` starts with opposite signs at −100 and 100 for these examples. In exact arithmetic, retaining a sign change or a zero endpoint keeps a root in the interval by the intermediate value theorem. The program attempts at most 200 halvings. Once the midpoint rounds to an endpoint, `mid == lo or mid == hi` stops the loop: no smaller bracket was obtained. For the first cubic this happens on attempt 61, with endpoints `0.9999999999999999` and `1.0`, separated by exactly `2^(−53)`. For the other two it happens on attempt 60, with width `2^(−51)`. The original loop would keep repeating this unchanged bracket. The much smaller width `200/2^200 ≈ 1.2446 × 10^(−58)` describes exact arithmetic, not this floating-point run. Polynomial evaluations also round, so this code does not certify an exact-root bracket from its computed signs alone.
- `divide_by_linear` is the recipe from the factorization part.
- `factor_real_cubic` unpacks the quadratic quotient into a, b, c and applies the quadratic formula. `cmath.sqrt` returns a complex number whether the discriminant is negative or not.
- Output: the first two cubics give the roots found by hand (`1, 1 ± i` and `−2, 1 ± 1.732051i`). The third, `2z³ − 7z + 4`, has three real roots: `−2.109093`, `1.459261`, `0.649832`. These are the three crosses in the picture of `|p|` in the growth part.
- The last column evaluates the cubic and the product form `a_3 (z − r_1)(z − r_2)(z − r_3)` at `z = 0.3 − 1.1i`. They agree to the six printed decimals. The leading coefficient 2 of the third cubic must be included in the product form.

This function is not a general root finder. It relies on the cubic being real (for the sign change) and on a root lying between −100 and 100.

### Problem 6 (connects to machine learning)

A quadratic direction of a loss has positive curvature `λ > 0`. You run heavy-ball momentum with positive step size η and momentum coefficient β, where `ηλ = 1` and `β = 0.5`. (a) By hand, find the eigenvalues of the 2-by-2 recurrence matrix, their modulus and their angle. (b) Predict the phase-cycle length of the oscillation and the envelope's decay per step. (c) Compare with plain gradient descent at the same `ηλ`. What does the comparison say about adding momentum to a direction that gradient descent already handles well?

**Solution.**

1. From the step-by-step part: trace `= 1 − ηλ + β = 1 − 1 + 0.5 = 0.5`; determinant `= β = 0.5`.
2. Discriminant: `0.5² − 4 × 0.5 = 0.25 − 2 = −1.75 < 0`. A complex pair.
3. Eigenvalues: `(0.5 ± √1.75 i)/2 ≈ 0.25 ± 0.6614i` (four decimal places).
4. Modulus: `√det = √0.5 ≈ 0.7071`. Check with exact parts: `(1/4)² + (√7/4)² = 1/16 + 7/16 = 1/2`.
5. Angle: `cos φ = trace/(2ρ) = 1/(2√2) ≈ 0.3536` (four decimal places), so `φ ≈ 69.3°`.
6. Phase-cycle length: `360/69.3 ≈ 5.2` steps, not an exact integer period. Envelope decay: a factor approximately 0.7071 per step.
7. First values by hand, using `θ_(k+1) = 0.5 θ_k − 0.5 θ_(k−1)` with `θ_0 = 1` and `θ_1 = 1 − ηλ = 0`: `θ_2 = 0 − 0.5 = −0.5`; `θ_3 = −0.25 − 0 = −0.25`; `θ_4 = −0.125 + 0.25 = 0.125`; `θ_5 = 0.0625 + 0.125 = 0.1875`.
8. Plain gradient descent multiplies θ by `1 − ηλ = 0` each step: it reaches the minimum exactly in one step and stays there.
9. Comparison: on this direction momentum is worse. It replaces "done in one step" with an oscillation whose envelope shrinks by about 29% per step. Momentum pays off on directions with small `ηλ`, where plain gradient descent shrinks the error by the factor `1 − ηλ` close to 1; on a direction that is already well tuned it adds an oscillation. Since one step size serves all directions at once, the gain on the slow directions is bought with a wobble on the fast ones. Chapter 18, section 18.2 of the main tutorial observes the same trade in its two-dimensional experiment.

<!-- run:066-21 -->
```python
import cmath
import math

eta_lam, beta = 1.0, 0.5
trace = 1 - eta_lam + beta
det = beta
discriminant = trace ** 2 - 4 * det
eigenvalue = (trace + cmath.sqrt(discriminant)) / 2
print("trace", trace, " det", det, " discriminant", discriminant)
print("eigenvalue", complex(round(eigenvalue.real, 6), round(eigenvalue.imag, 6)), " modulus", round(abs(eigenvalue), 6),
      " angle", round(math.degrees(cmath.phase(eigenvalue)), 4), "degrees")
print("steps per full turn:", round(360 / math.degrees(cmath.phase(eigenvalue)), 4))
theta_prev, theta = 1.0, 1.0 - eta_lam
values = [theta_prev, theta]
for _ in range(10):
    theta_prev, theta = theta, trace * theta - det * theta_prev
    values.append(theta)
print("theta_0 .. theta_11:", [round(x, 5) for x in values])
print("plain gradient descent with the same eta*lam multiplies theta by", 1 - eta_lam, "each step")
```
<!-- out:066-21 -->
```text
trace 0.5  det 0.5  discriminant -1.75
eigenvalue (0.25+0.661438j)  modulus 0.707107  angle 69.2952 degrees
steps per full turn: 5.1952
theta_0 .. theta_11: [1.0, 0.0, -0.5, -0.25, 0.125, 0.1875, 0.03125, -0.07812, -0.05469, 0.01172, 0.0332, 0.01074]
plain gradient descent with the same eta*lam multiplies theta by 0.0 each step
```

The program confirms the trace, determinant and discriminant, the eigenvalue `0.25 + 0.661438i` with modulus `0.707107` and angle `69.2952` degrees, the phase-cycle length `5.1952` steps (rounded), and the hand values `1, 0, −0.5, −0.25, 0.125, 0.1875`.

### Problem 7 (harder: roots of unity as eigenvalues)

The matrix `P = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]` sends `(x_1, x_2, x_3)` to `(x_3, x_1, x_2)`: it shifts the coordinates cyclically. (a) Compute its characteristic polynomial by hand. (b) Find its eigenvalues and one eigenvector for a nonreal eigenvalue. (c) Check the trace and determinant identities. (d) Explain the result without computing, from the fact that `P³ = I`.

**Solution.**

(a)

1. `tI − P = [[t, 0, −1], [−1, t, 0], [0, −1, t]]`.
2. Cofactor expansion along the first row (lesson 065): `t × det[[t, 0], [−1, t]] − 0 × (...) + (−1) × det[[−1, t], [0, −1]]`.
3. First minor: `t × t − 0 × (−1) = t²`. Contribution `t × t² = t³`.
4. Third minor: `(−1)(−1) − t × 0 = 1`. Contribution `(−1) × 1 = −1`.
5. `χ_P(t) = t³ − 1`.

(b)

6. The eigenvalues are the solutions of `t³ = 1`: the three cube roots of unity `1`, `ω = cis(120°) = −1/2 + (√3/2) i`, and `ω² = cis(240°) = −1/2 − (√3/2) i`. They are the three markers in the left panel of the roots-of-unity picture.
7. Solve `Pv = ωv` row by row: `v_3 = ωv_1`, `v_1 = ωv_2`, `v_2 = ωv_3`. If `v_1 = 0`, all entries vanish, so choose `v_1 = 1` to set the scale. The first row gives `v_3 = ω`; the second gives `v_2 = 1/ω = ω²`, since `ω³ = 1`. The third row then holds: `ω² = ω·ω`. Thus `v = (1, ω², ω)`. Check: `P v = (v_3, v_1, v_2) = (ω, 1, ω²)`. And `ω v = (ω, ω³, ω²) = (ω, 1, ω²)`, using `ω³ = 1`. Equal, so v is an eigenvector with eigenvalue ω.
8. For the eigenvalue 1 the eigenvector is `(1, 1, 1)`: a shift does not change a constant vector.

(c)

9. Trace of P: `0 + 0 + 0 = 0`. Sum of the eigenvalues: `1 + ω + ω² = 1 − 1/2 − 1/2 + (√3/2 − √3/2) i = 0`. Equal. (Three unit arrows at 0°, 120° and 240° placed tip to tail close up into a triangle.)
10. Determinant: P is a permutation matrix for a 3-cycle, an even permutation, so `det(P) = +1` by lesson 065. Product of the eigenvalues: `1 × ω × ω² = ω³ = 1`. Equal.

(d)

11. If `P v = λ v` then `P³ v = λ³ v`. But `P³ = I` (three shifts restore the order), so `λ³ v = v`, and since `v ≠ 0`, `λ³ = 1`. Every eigenvalue of P must be a cube root of unity before any determinant is computed. The same argument shows that the eigenvalues of any permutation matrix are roots of unity.

<!-- run:066-22 -->
```python
import numpy as np

P = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
values = np.linalg.eigvals(P)
ordered = sorted(values, key=lambda value: round(float(np.angle(value)), 6))
print("eigenvalues:", [complex(round(v.real, 6) + 0.0, round(v.imag, 6) + 0.0) for v in ordered])
print("their cubes:", [complex(round((v ** 3).real, 6) + 0.0, round((v ** 3).imag, 6) + 0.0) for v in ordered])
print("sum:", complex(round(values.sum().real, 6) + 0.0, round(values.sum().imag, 6) + 0.0), "  trace:", float(np.trace(P)))
print("product:", complex(round(np.prod(values).real, 6) + 0.0, round(np.prod(values).imag, 6) + 0.0), "  determinant:", round(float(np.linalg.det(P)), 6))
omega = complex(-0.5, 3 ** 0.5 / 2)
v = np.array([1, omega ** 2, omega])
print("P v:", np.round(P @ v, 6).tolist())
print("omega v:", np.round(omega * v, 6).tolist())
```
<!-- out:066-22 -->
```text
eigenvalues: [(-0.5-0.866025j), (1+0j), (-0.5+0.866025j)]
their cubes: [(1+0j), (1+0j), (1+0j)]
sum: 0j   trace: 0.0
product: (1+0j)   determinant: 1.0
P v: [(-0.5+0.866025j), (1+0j), (-0.5-0.866025j)]
omega v: [(-0.5+0.866025j), (1+0j), (-0.5-0.866025j)]
```

The program confirms the three eigenvalues, that each cubes to 1, the sum 0 against the trace 0, the product 1 against the determinant 1, and `P v = ω v` for the hand eigenvector.

Why this matters beyond the exercise: the eigenvectors of a cyclic shift, `(1, ω^(2), ω)` here and their analogues for n coordinates, are the building blocks of the [discrete Fourier transform, derived step by step above](#step-by-step-the-discrete-fourier-transform-from-the-eigenvectors-of-a-cyclic-shift). A cyclic shift of a sequence multiplies each Fourier component by a root of unity, which is the same "position becomes an angle" idea that sinusoidal and rotary position encodings use.

### Problem 8 (by hand: one displaced sample and its DFT)

Transform `x = (0, 1, 0, 0)` with the convention of the new DFT part. Recover every sample with the inverse, and check Parseval. Predict whether all coefficient magnitudes will be the same before reading the solution.

**Worked solution, every step.** The only nonzero sample is at slot 1. Each forward sum still has four products; do not move that 1 to slot 0.

1. Substitute the bin-0 factors: `X_0 = 0·1 + 1·1 + 0·1 + 0·1`.
2. Multiply: `X_0 = 0 + 1 + 0 + 0`.
3. Add: `X_0 = 1`.
4. Substitute the bin-1 factors: `X_1 = 0·1 + 1·(−i) + 0·(−1) + 0·i`.
5. Multiply: `X_1 = 0 − i + 0 + 0`.
6. Add: `X_1 = −i`.
7. Substitute the bin-2 factors: `X_2 = 0·1 + 1·(−1) + 0·1 + 0·(−1)`.
8. Multiply: `X_2 = 0 − 1 + 0 + 0`.
9. Add: `X_2 = −1`.
10. Substitute the bin-3 factors: `X_3 = 0·1 + 1·i + 0·(−1) + 0·(−i)`.
11. Multiply: `X_3 = 0 + i + 0 + 0`.
12. Add: `X_3 = i`.

Each modulus is 1. A short sample pulse can require every frequency pattern. It is not a single-frequency oscillation.

Now apply the inverse as an independent check. Multiply first, add second, divide by 4 last.

1. Slot 0: `4x_0 = 1·1 + (−i)·1 + (−1)·1 + i·1`. (Inverse definition.)
2. Multiply: `4x_0 = 1 − i − 1 + i`.
3. Add: `4x_0 = 0`.
4. Divide: `x_0 = 0`.
5. Slot 1: `4x_1 = 1·1 + (−i)·i + (−1)·(−1) + i·(−i)`.
6. Multiply: `4x_1 = 1 − i² + 1 − i²`.
7. Replace `i²` by −1: `4x_1 = 1 + 1 + 1 + 1`.
8. Add: `4x_1 = 4`.
9. Divide: `x_1 = 1`.
10. Slot 2: `4x_2 = 1·1 + (−i)·(−1) + (−1)·1 + i·(−1)`.
11. Multiply: `4x_2 = 1 + i − 1 − i`.
12. Add: `4x_2 = 0`.
13. Divide: `x_2 = 0`.
14. Slot 3: `4x_3 = 1·1 + (−i)·(−i) + (−1)·(−1) + i·i`.
15. Multiply: `4x_3 = 1 + i² + 1 + i²`.
16. Replace `i²` by −1: `4x_3 = 1 − 1 + 1 − 1`.
17. Add: `4x_3 = 0`.
18. Divide: `x_3 = 0`.

For Parseval, square the input entries to get `0, 1, 0, 0`; add to get 1. Each coefficient has squared modulus 1, so their sum is 4. Divide by N = 4 to get 1 again. Say “unit total squared size in either description.” Do not say “four units of energy” without applying the DFT normalization.

### Problem 9 (coding: test what a right shift does to Fourier coefficients)

Write a direct DFT with `cmath`, then test the one-sample pulse, a constant list, and an alternating list. For each list, check the DFT against NumPy, its inverse, and Parseval. Finally, shift the list one slot right. Predict how its coefficients change, with an absolute bound of `1e-10` fixed before running.

**Worked solution.** First derive the prediction. Write `x = Σ_k (X_k/N)v_k`, the expansion already proved.

1. Apply S: `Sx = S(Σ_k (X_k/N)v_k)`. (Substitution.)
2. Move S through the finite sum: `Sx = Σ_k (X_k/N)Sv_k`. (Linearity.)
3. Substitute the eigenvector equation: `Sx = Σ_k (X_k/N)ω^(−k)v_k`.
4. Compare coordinates in the same basis: the new coefficient is `Y_k = ω^(−k)X_k`. (Uniqueness of coordinates.)
5. Write its angle: `Y_k = cis(−2πk/N)X_k = e^(−2πik/N)X_k`. Say “a right shift changes the phase of bin k by minus two pi k over N.” It does not move the bin to k + 1.
6. Take moduli: `|Y_k| = |X_k|`, since the multiplying unit number has modulus 1. This predicts an unchanged magnitude spectrum.

For an independent concrete check, the DFT of `(1,0,0,0)` is `(1,1,1,1)`: every bin sum selects its first factor, 1. A right shift gives the pulse from Problem 8. Multiplying the four coefficients by `(1,−i,−1,i)` gives exactly that problem's answer.

**In Python, line by line.**

<!-- run:066-31 -->
```python
import cmath
import math
import numpy as np

def direct_dft(values):
    N = len(values)
    return np.array([sum(values[n] * cmath.rect(1.0, -2 * math.pi * k * n / N)
                         for n in range(N)) for k in range(N)])

bound = 1e-10
for values in [[0, 1, 0, 0], [2, 2, 2, 2], [1, -1, 1, -1]]:
    x = np.array(values, dtype=np.complex128)
    N = len(x)
    X = direct_dft(x)
    shifted = np.array([x[-1], *x[:-1]])
    phases = np.array([cmath.rect(1.0, -2 * math.pi * k / N) for k in range(N)])
    print("input", values)
    print("  direct vs fft < 1e-10:", bool(np.max(np.abs(X - np.fft.fft(x))) < bound))
    print("  shift theorem < 1e-10:", bool(np.max(np.abs(direct_dft(shifted) - phases * X)) < bound))
    print("  inverse < 1e-10:", bool(np.max(np.abs(np.fft.ifft(X) - x)) < bound))
    print("  Parseval < 1e-10:", bool(abs(np.sum(np.abs(x)**2) - np.sum(np.abs(X)**2)/N) < bound))
```
<!-- out:066-31 -->
```text
input [0, 1, 0, 0]
  direct vs fft < 1e-10: True
  shift theorem < 1e-10: True
  inverse < 1e-10: True
  Parseval < 1e-10: True
input [2, 2, 2, 2]
  direct vs fft < 1e-10: True
  shift theorem < 1e-10: True
  inverse < 1e-10: True
  Parseval < 1e-10: True
input [1, -1, 1, -1]
  direct vs fft < 1e-10: True
  shift theorem < 1e-10: True
  inverse < 1e-10: True
  Parseval < 1e-10: True
```

- `direct_dft` names the procedure. Its input `values` is a nonempty list or vector. `N = len(values)` fixes the number of samples and bins.
- The outer list comprehension visits k; its inner sum visits n. Each summand multiplies a sample by `cis(−2πkn/N)`. The returned NumPy vector contains those sums; the function never calls an FFT.
- The loop supplies three different patterns. `dtype=np.complex128` makes the numeric type explicit even though these inputs are real.
- `shifted` places the old last sample first, followed by all earlier samples. `x[-1]` selects the last entry; `x[:-1]` selects every entry before it. Inside a list, `*x[:-1]` unpacks those entries into separate slots. For `x = [1,2,3,4]`, `[x[-1], *x[:-1]]` gives `[4,1,2,3]`; omitting the star gives `[4,[1,2,3]]`, with a list nested in its second slot. Say “last entry, then each earlier entry.” `np.array(...)` converts the flat list to an array. This is the right shift used in the proof.
- `phases` makes one unit multiplier for each bin. Multiplication `phases * X` is entrywise multiplication, since both arrays have shape `(N,)`.
- The first print compares two implementations. The second compares a directly transformed shifted list with the prediction from the eigenvalue proof. The third checks reconstruction. The fourth checks total squared size.
- Each comparison tests the whole result against the bound stated before the experiment. All pass for these three inputs. These runs test implementations; the finite-sum and eigenvector proofs supply the general statements.

**Try one change.** Replace the first input by `(1,0,0,0)` and predict the coefficients before running. Then replace the right shift by a left shift, `np.array([*x[1:], x[0]])`. The correct phase multiplier for the left shift has the plus sign. Keep the old minus-sign prediction once to see the test reject it on `(1,0,0,0)`. The displaced pulse `(0,1,0,0)` also exposes the error if you keep that input. Neither the constant list nor the alternating list distinguishes the two signs: their only nonzero coefficients are at bin 0 or bin 2, where the two phase multipliers agree. Use a pulse to test the sign, then repair the prediction.

## Notebook

The companion notebook is [pq066_complex_roots_factorization_and_eigenvalues.ipynb](../../../notebooks/prereq_steps/pq066_complex_roots_factorization_and_eigenvalues.ipynb). It follows this lesson in order. Each code cell is preceded by what it does, a "Say it aloud" line and a "Predict first" prompt, and is followed by "What to notice". Values you can change are marked `# <- edit me`: the two complex numbers that are added and multiplied, the number whose n-th roots are drawn, the coefficients of the polynomial whose size is mapped, the cubic that is factored, the rotation angle, the DFT input list and cosine cycle count, and the step size and momentum coefficient of the recurrence. The notebook draws this lesson's figures live from your numbers, adds one plot that this page does not have (the eigenvalues of the momentum recurrence moving in the complex plane as the step size changes), and ends with six "Try it" exercises with worked answers that run. Its source of truth is the paired file `notebooks/prereq_steps/pq066_complex_roots_factorization_and_eigenvalues.py`.

## Sources

Every URL below was opened on 2026-12-08, and the cited statement was read on the page. The mathematics of this lesson (the existence of a root, the factorization, the eigenvalue identities, the oscillation formula) is proved or derived in the lesson itself and rests on no external source; the sources below support the statements about machine learning practice and about the behaviour of Python and NumPy.

**Primary sources**

1. Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen and Yunfeng Liu, "RoFormer: Enhanced Transformer with Rotary Position Embedding", arXiv:2104.09864 (submitted 20 April 2021), <https://arxiv.org/abs/2104.09864>, accessed 2026-12-08. Section 3.2.1 "A 2D case", equation (12): `f_q(x_m, m) = (W_q x_m) e^(imθ)`, with the inner product given as the real part of a product with a conjugate and the factor `e^(i(m−n)θ)`; equation (13): the same map written with the rotation matrix `[[cos mθ, −sin mθ], [sin mθ, cos mθ]]`; section 3.2.2: "Note that R^d_Θ is an orthogonal matrix, which ensures stability during the process of encoding position information." Used in the "Why a researcher cares" paragraphs on complex multiplication and on rotation eigenvalues.
2. Gabriel Goh, "Why Momentum Really Works", Distill, 4 April 2017, <https://distill.pub/2017/momentum/>, accessed 2026-12-08. Analyses momentum on a quadratic through a 2-by-2 matrix R per eigen-direction with eigenvalues σ_1 and σ_2, gives the convergence range `0 < αλ_i < 2 + 2β`, and describes the oscillating regime. Used in the part on recurrences. The modulus `√β` stated in this lesson is derived here from `det = β`, not quoted from the article.
3. Python Software Foundation, "`cmath` — Mathematical functions for complex numbers", Python 3.13 documentation, <https://docs.python.org/3.13/library/cmath.html>, accessed 2026-12-08. `phase(z)` "is equivalent to `math.atan2(z.imag, z.real)`. The result lies in the range [-π, π]"; `polar(z)` "Returns a pair `(r, phi)` where r is the modulus of z and phi is the phase of z"; `rect(r, phi)` is "Equivalent to `complex(r * math.cos(phi), r * math.sin(phi))`"; `sqrt(z)`: "Return the square root of z." Used in snippets 066-02, 066-04, 066-05 and later ones. The `rect` entry was reopened on 2026-12-08 for the new DFT loops in snippets 066-25 through 066-27 and 066-31.
4. Python Software Foundation, "Expressions", section "The power operator", Python 3.13 language reference, <https://docs.python.org/3.13/reference/expressions.html>, accessed 2026-12-08. "Raising a negative number to a fractional power results in a `complex` number." Used for `(-8) ** (1/3)` in snippet 066-05.
5. NumPy Developers, "`numpy.linalg.eig`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html>, accessed 2026-12-08. The eigenvalues are returned "each repeated according to its multiplicity", "are not necessarily ordered", and "When a is real the resulting eigenvalues will be real (0 imaginary part) or occur in conjugate pairs". Used in snippets 066-12, 066-13, 066-15 and 066-22.
6. NumPy Developers, "`numpy.linalg.eigvalsh`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html>, accessed 2026-12-08. "Compute the eigenvalues of a complex Hermitian or real symmetric matrix"; the parameter `UPLO` "Specifies whether the calculation is done with the lower triangular part of a ('L', default) or the upper triangular part ('U')". Used in snippet 066-15.
7. NumPy Developers, "`numpy.roots`", NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.roots.html>, accessed 2026-12-08. The coefficients are given highest power first (`p[0] * x**n + p[1] * x**(n-1) + ... + p[n]`), and "The algorithm relies on computing the eigenvalues of the companion matrix". Used in snippets 066-07, 066-10 and 066-17.

8. NumPy Developers, “Discrete Fourier Transform (`numpy.fft`)”, NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/routines.fft.html>, opened 2026-12-08. “Implementation details” defines the forward sum with a minus sign in the angle and the inverse with a plus sign and division by n. “Normalization” says “direct (forward) transforms unscaled” and “inverse (backward) transforms scaled by” `1/n` for the default `backward` convention. The real-input section describes conjugate symmetry. Supports DFT parts 3, 5–8 and snippets 066-27 through 066-31; the finite proofs appear in the lesson.
9. NumPy Developers, “`numpy.vdot`”, NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.vdot.html>, opened 2026-12-08. The first argument is conjugated before multiplication, and multidimensional inputs are flattened. We use one-dimensional vectors, so no flattening changes their interpretation. Supports the complex inner product in part 3 and snippet 066-26.
10. NumPy Developers, “`numpy.matmul`”, NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.matmul.html>, opened 2026-12-08. The documentation identifies `@` with this operation, describes conventional matrix multiplication for two-dimensional arrays, and describes the vector case. Supports the shapes and matrix route in part 5, snippet 066-26.
11. NumPy Developers, “`numpy.fft.fftfreq`”, NumPy v2.5 Manual, <https://numpy.org/doc/stable/reference/generated/numpy.fft.fftfreq.html>, opened 2026-12-08. For even n the frequency labels are `[0, 1, ..., n/2−1, −n/2, ..., −1]/(d*n)`, in cycles per sample-spacing unit; the page also supplies the odd-n formula. Supports signed bins in part 8 and snippet 066-30.
12. Antonio Torralba, Phillip Isola and William T. Freeman, *Foundations of Computer Vision*, chapter 16, §16.7.3 “Parseval's theorem”, <https://visionbook.mit.edu/image_processing_fourier.html#parsevals-theorem>, opened 2026-12-08. Its finite two-dimensional identity divides the sum of squared transform moduli by `NM`. A second dimension of length one gives the `1/N` factor used here. Supports part 7; our one-dimensional proof and hand check are supplied in full.
13. Ashish Vaswani and coauthors, “Attention Is All You Need”, §3.5 “Positional Encoding”, <https://arxiv.org/html/1706.03762v7#S3.SS5>, opened 2026-12-08. The displayed sine and cosine formulas use position divided by powers of 10000; the section describes the wavelengths as a geometric progression. Supports the sinusoidal position-encoding connection in part 9. It does not claim that these frequencies are an N-point DFT grid.
14. Jianlin Su and coauthors, “RoFormer: Enhanced Transformer with Rotary Position Embedding”, §3.2.1, equations 12–13, <https://arxiv.org/html/2104.09864v5#S3.SS2.SSS1>, opened 2026-12-08 for the DFT addition. Equation 12 multiplies projected query and key pairs by position-dependent complex exponentials. Its real-part product contains a conjugate and a relative-position phase; equation 13 writes the real rotation matrix. Supports part 9, including the explanation of the two conjugation conventions. This new check supplements source 1's earlier PDF reading.
15. Gilbert Strang, MIT OpenCourseWare 18.065, lecture 31, “Eigenvectors of Circulant Matrices: Fourier Matrix”, <https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/resources/lecture-31-eigenvectors-of-circulant-matrices-fourier-matrix/index.html>, opened 2026-12-08. The page's summary identifies the columns of the Fourier matrix as eigenvectors shared by circulant matrices. We use the cyclic-shift case and prove it directly in parts 1–3; we do not rely on viewing the lecture video.

16. SymPy Development Team, SymPy 1.14.0 documentation: [Introduction](https://docs.sympy.org/latest/tutorials/intro-tutorial/intro.html), [Matrices](https://docs.sympy.org/latest/tutorials/intro-tutorial/matrices.html), and [MatrixBase.applyfunc](https://docs.sympy.org/latest/modules/matrices/matrices.html#sympy.matrices.matrixbase.MatrixBase.applyfunc), opened 2026-12-08. The introduction explains exact symbolic objects and expansion; the matrix tutorial shows matrix construction, multiplication, and `eye(n)`; `applyfunc` applies a function to each entry. Supports the SymPy explanation in DFT part 5 and snippets 066-24 and 066-30. The installed version is 1.14.0.
17. Python Software Foundation, [Expressions, §6.15 “Expression lists”](https://docs.python.org/3.13/reference/expressions.html#expression-lists), Python 3.13 reference, opened 2026-12-08. An asterisk unpacks an iterable into the surrounding list, tuple, or set. Supports `[x[-1], *x[:-1]]` and the left-shift variant in Problem 9.

**Secondary sources to expand with**

- Isaiah Lankham, Bruno Nachtergaele and Anne Schilling, "The Fundamental Theorem of Algebra", notes for MAT 67, University of California, Davis, 13 February 2007, <https://www.math.ucdavis.edu/~anne/WQ2007/mat67-Ld-FTA.pdf> (the notes the original text links): another presentation of the existence theorem at the same level, with the same minimum-modulus strategy.
- Grant Sanderson (3Blue1Brown), "e^(iπ) in 3.14 minutes, using dynamics", <https://www.3blue1brown.com/lessons/eulers-formula-dynamically>: an animated account of why "multiplying by i has the effect of rotating numbers 90-degrees", and of how that leads to motion around a circle. Watch it for another account of the `e^(iθ)` notation linked to `cis(θ)` in the DFT part.
- The article by Goh listed above is also the best next reading on momentum: its interactive figures show the eigenvalues of the 2-by-2 matrix moving as the step size and momentum change, which is the extra plot of this lesson's notebook.

**Unverified**

- The RoFormer paper was read on its abstract page and on pages 4 and 5 of its PDF (the two pages with equations 12 to 16). The rest of the paper, including its experiments, was not read, and nothing here rests on it.
- Goh's article was read through a tool that converts the page to text; its interactive figures were not operated. A machine summary of the page gave a convergence-rate expression that this lesson does not use.
- The original text's link to the UC Davis notes was opened and its first page (the statement of the theorem) was read; the proof in those notes was not compared line by line with the proof in this lesson.
